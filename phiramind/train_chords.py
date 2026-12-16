"""Train a second visual head to recognize simultaneous hold and flick notes."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .chords import SIDE
from .train import get_device


def block(n, m):
    return nn.Sequential(nn.Conv2d(n, m, 3, 2, 1, bias=False), nn.BatchNorm2d(m), nn.SiLU())


class ChordNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            block(3, 16),
            block(16, 24),
            block(24, 32),
            block(32, 48),
            nn.Flatten(),
            nn.Linear(3 * 3 * 48, 48),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        return self.net(x / 127.5 - 0.5).flatten()


def read(directory, split):
    with np.load(directory / f"{split}.npz", allow_pickle=False) as f:
        if str(f["split"]) != split or split not in ("train", "val"):
            raise ValueError("Expected a training or validation partition")
        images, index = f["images"], f["index"]
        if images.shape != (len(index), SIDE, SIDE, 3) or set(np.unique(index[:, 0])) != {0, 1}:
            raise ValueError("Need 48-pixel color patches and both classes")
        return images, index[:, 0].astype("f"), set(index[:, 1].tolist())


def metrics(labels, prob, threshold):
    yes = prob >= threshold
    hits = int((yes & (labels == 1)).sum())
    fp = int((yes & (labels == 0)).sum())
    total = int(labels.sum())
    return dict(
        threshold=threshold,
        correct_positive=hits,
        false_positive=fp,
        positive=total,
        recall=round(hits / max(1, total), 6),
        precision=round(hits / max(1, hits + fp), 6),
        f_half=round(1.25 * hits / max(0.25, 0.25 * total + hits + fp), 6),
    )


def export(path, out):
    model = ChordNet()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
    classifier = nn.Sequential(model, nn.Sigmoid()).eval()
    x = torch.zeros(1, 3, SIDE, SIDE)
    torch.onnx.export(
        classifier,
        x,
        str(out),
        input_names=["patch"],
        output_names=["overlap"],
        dynamic_axes={"patch": {0: "batch"}, "overlap": {0: "batch"}},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    return classifier


def fit(args):
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    x, y, train_ids = read(args.data, "train")
    vx, vy, val_ids = read(args.data, "val")
    if train_ids & val_ids:
        raise ValueError("Overlapping charts")
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    model = ChordNet().to(args.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    def batch(a):
        return torch.from_numpy(a).to(args.device).permute(0, 3, 1, 2).float()

    best = -1.0
    start = time.monotonic()
    size = args.batch
    with (out / "history.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(len(y))
            losses = []
            for k in range(0, len(y), size):
                idx = order[k : k + size]
                inputs = batch(x[idx])
                labels = torch.from_numpy(y[idx]).to(args.device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(inputs), labels)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            schedule.step()
            model.eval()
            with torch.inference_mode():
                output = torch.cat([model(batch(vx[j : j + size])) for j in range(0, len(vy), size)])
                val = float(loss_fn(output, torch.from_numpy(vy).to(args.device)))
                pred = output.sigmoid().cpu().numpy()
            perf = metrics(vy, pred, 0.90)
            item = dict(
                epoch=epoch, loss=round(float(torch.stack(losses).mean()), 6), val=round(val, 6), **perf
            )
            print(json.dumps(item), file=log, flush=True)
            print(item, flush=True)
            if perf["f_half"] > best:
                best = perf["f_half"]
                summary = dict(
                    best_epoch=epoch,
                    validation=[metrics(vy, pred, t) for t in (0.5, 0.75, 0.90, 0.95, 0.975, 0.99)],
                )
                torch.save(
                    dict(epoch=epoch, model={k: v.cpu() for k, v in model.state_dict().items()}),
                    out / "best.pt",
                )
    policy = out / "chords.onnx"
    net = export(out / "best.pt", policy)
    from .chords import Chords

    saved = Chords(policy)
    probe = torch.from_numpy(vx[:9]).permute(0, 3, 1, 2).float()
    with torch.inference_mode():
        truth = net(probe).numpy()
    predicted = saved.net.run(["overlap"], {"patch": probe.numpy()})[0]
    np.testing.assert_allclose(truth, predicted, atol=2e-5, rtol=2e-5)
    summary.update(
        seed=args.seed,
        epochs=args.epochs,
        batch=size,
        device=args.device,
        parameters=sum(p.numel() for p in model.parameters()),
        train_charts=len(train_ids),
        validation_charts=len(val_ids),
        elapsed_s=round(time.monotonic() - start, 2),
        pt_sha256=hashlib.sha256((out / "best.pt").read_bytes()).hexdigest(),
        onnx_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
    )
    (out / "fit.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default=get_device())
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--seed", type=int, default=730)
    fit(p.parse_args())
