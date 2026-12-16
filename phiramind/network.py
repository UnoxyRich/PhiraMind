"""Causal vision policy, training-time objectives and export to a CPU runtime."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .spec import ASPECT, CHANNELS, GRID_H, GRID_W, HEIGHT, HOLD, SUSTAIN, WIDTH


def conv(a, b, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride, k // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)
    )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(conv(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.net(x))


class PulseNet(nn.Module):
    """Predict localized touch intent and continuous motion from three BGR frames."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(conv(9, 24, 5, 2), conv(24, 32, 3, 2), Residual(32))
        self.motion = nn.Sequential(conv(32, 48, 3, 2), Residual(48), Residual(48))
        self.context = nn.Sequential(conv(48, 72, 3, 2), Residual(72), Residual(72), conv(72, 40, 1))
        self.fuse = nn.Sequential(conv(88, 48), conv(48, 32, 1))
        self.head = nn.Sequential(conv(64, 48), conv(48, 32), nn.Conv2d(32, CHANNELS, 1))
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].bias[0] = -3.7

    def forward(self, x):
        # Channel order is oldest to newest, BGR per time step, 0..255.
        local = self.local(x * (1 / 127.5) - 0.5)
        step = self.motion(local)
        scene = self.context(step)
        mid = self.fuse(torch.cat((step, F.interpolate(scene, scale_factor=2, mode="nearest")), dim=1))
        return self.head(torch.cat((local, F.interpolate(mid, scale_factor=2, mode="nearest")), dim=1))


def encode(labels):
    """Sparse center targets plus a narrow don't-care region for subpixel ambiguity."""
    u, v, kind, eta, end, hx, hy, angle, _ = labels.transpose(2, 0, 1)
    mask = (kind >= 0) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    col = np.clip(u * GRID_W, 0, GRID_W - 1e-4)
    row = np.clip(v * GRID_H, 0, GRID_H - 1e-4)
    x, y = col.astype(np.int32), row.astype(np.int32)
    idx = y * GRID_W + x
    neg = np.full((len(labels), GRID_H + 2, GRID_W + 2), 255, dtype=np.uint8)
    b, n = mask.nonzero()
    cy, cx = y[b, n] + 1, x[b, n] + 1
    for dy, dx in ((1, 1), (-1, 1), (-1, -1), (1, -1), (0, 1), (0, -1), (-1, 0), (1, 0), (0, 0)):
        neg[b, cy + dy, cx + dx] = 0 if dx == dy == 0 else (110 if dx * dy else 35)
    # Label -2 marks a real screenshot where an early accepted hit can
    # remove the sprite. Ignore local negatives without suppressing positives.
    b, n = (kind == -2).nonzero()
    if len(b):
        cy, cx = y[b, n] + 1, x[b, n] + 1
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neg[b, cy + dy, cx + dx] = 0
    hold = (kind == HOLD) | (kind == SUSTAIN)
    eta = np.where(kind == SUSTAIN, 0, eta)
    near = np.abs(eta - 0.035) < 0.17
    ready = np.clip((0.088 - eta) / 0.045, 0, 1) * np.clip((eta + 0.09) / 0.05, 0, 1)
    landing_valid = (np.abs(hx - u) < 0.45) & (np.abs(hy - v) < 0.8)
    targets = np.stack(
        (
            idx,
            mask,
            kind.clip(0),
            col - x - 0.5,
            row - y - 0.5,
            eta.clip(-0.14, 0.55) / 0.2,
            end.clip(-0.1, 0.55) / 0.2,
            ((hx - u) / 0.12).clip(-3, 3),
            ((hy - v) / (0.12 * ASPECT)).clip(-3, 3),
            np.sin(angle),
            np.cos(angle),
            ready,
            hold,
            near,
            landing_valid,
        ),
        axis=-1,
    ).astype(np.float32)
    return targets, np.ascontiguousarray(neg[:, 1:-1, 1:-1].reshape(len(labels), -1))


def loss_terms(output, targets, neg):
    logits = output.flatten(2).transpose(1, 2).float()
    heat = logits[:, :, 0]
    pred = torch.gather(logits, 1, targets[:, :, :1].long().expand(-1, -1, CHANNELS))
    mask = targets[:, :, 1]
    denom = mask.sum().clamp(min=1.0)
    # Focal center loss. Negatives cover the whole playfield even in silent windows.
    pos = (F.softplus(-pred[:, :, 0]) * torch.sigmoid(-pred[:, :, 0]).square() * mask).sum()
    bg = (F.softplus(heat) * torch.sigmoid(heat).square() * (neg.float() / 255.0)).sum()
    det = (pos + bg) / denom
    cls = F.cross_entropy(pred[:, :, 1:6].transpose(1, 2), targets[:, :, 2].long(), reduction="none")
    cls = (cls * mask).sum() / denom
    # Predict an offset within the cell, contact time, release time, landing and motion normal.
    error = F.smooth_l1_loss(pred[:, :, 6:14], targets[:, :, 3:11], beta=0.1, reduction="none")
    near = 0.25 + 0.75 * targets[:, :, 13]
    loc = (error[:, :, :2].sum(-1) * mask).sum() / denom
    eta = (error[:, :, 2] * mask * near).sum() / denom
    tail = (error[:, :, 3] * mask * targets[:, :, 12]).sum() / denom
    land = (error[:, :, 4:6].sum(-1) * mask * near * targets[:, :, 14]).sum() / denom
    direction = (error[:, :, 6:8].sum(-1) * mask).sum() / denom
    ready = (
        F.binary_cross_entropy_with_logits(pred[:, :, 14], targets[:, :, 11], reduction="none") * mask
    ).sum() / denom
    return torch.stack((det, cls, loc, eta, tail, land, direction, ready))


def objective(output, targets, neg):
    terms = loss_terms(output, targets, neg)
    weights = terms.new_tensor([1.0, 1.0, 1.0, 2.4, 1.5, 0.7, 0.27, 0.65])
    return (terms * weights).sum(), terms.detach()


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = PulseNet()
    model.load_state_dict(state["model"])
    return model.eval()


def export(path, out):
    model = load_model(path)
    x = torch.zeros(1, 9, HEIGHT, WIDTH)
    torch.onnx.export(
        model,
        x,
        str(out),
        input_names=["frames"],
        output_names=["policy"],
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
