"""Train the visual policy on fixed offline examples and pick by validation loss."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .network import PulseNet, encode, export, objective
from .windows import arrays, blend


def minibatch(data, encoded, indices, device):
    images, _, _ = data
    targets, neg = encoded
    x = torch.from_numpy(images[indices]).to(device).permute(0, 3, 1, 2).float()
    y = torch.from_numpy(targets[indices]).to(device)
    w = torch.from_numpy(neg[indices]).to(device)
    return x, y, w


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def validate(model, data, encoded, device, batch, limit=0):
    model.eval()
    losses = []
    indices = np.arange(len(data[0]))
    if limit:
        indices = indices[:limit]
    for i in range(0, len(indices), batch):
        x, y, w = minibatch(data, encoded, indices[i : i + batch], device)
        loss, terms = objective(model(x), y, w)
        losses.append(torch.cat((loss[None], terms)))
    return torch.stack(losses).mean(0).cpu().tolist()


def train(a):
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(exist_ok=True, parents=True)
    tr = arrays(a.data / "train")
    va = arrays(a.data / ("train" if a.smoke else "val"))
    if getattr(a, "experience", None):
        if a.smoke or set(np.unique(tr[2][:, 0])) & set(np.unique(va[2][:, 0])):
            raise ValueError("Transfer needs disjoint training and validation windows")
        tr = blend(tr, arrays(a.experience / "train"))
        va = blend(va, arrays(a.experience / "val"))
    print("inputs", len(tr[0]), "validation", len(va[0]), "device", a.device, flush=True)
    tr_enc = encode(tr[1])
    va_enc = encode(va[1])
    model = PulseNet()
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True)["model"])
    model = model.to(a.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.001)
    steps = len(tr[0]) // a.batch
    if a.steps:
        steps = min(steps, a.steps)
    if steps < 1:
        raise ValueError("Batch size exceeds training set")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=a.lr,
        epochs=a.epochs,
        steps_per_epoch=steps,
        pct_start=0.10,
        div_factor=12,
        final_div_factor=50,
    )
    report = a.out / "history.jsonl"
    (a.out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2))
    best = float("inf")
    started = time.monotonic()
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(len(tr[0]))
        model.train()
        totals = []
        before = time.monotonic()
        for i in range(steps):
            idx = order[i * a.batch : (i + 1) * a.batch]
            x, y, w = minibatch(tr, tr_enc, idx, a.device)
            opt.zero_grad(set_to_none=True)
            loss, terms = objective(model(x), y, w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            schedule.step()
            totals.append(torch.cat((loss.detach()[None], terms)))
            if (i + 1) % a.log_every == 0 or i in (0, 9) or i + 1 == steps:
                summary = torch.stack(totals[-a.log_every :]).mean(0).cpu().numpy()
                if not np.isfinite(summary).all():
                    raise FloatingPointError("Non-finite loss")
                print(
                    epoch,
                    i + 1,
                    steps,
                    "loss",
                    round(float(summary[0]), 4),
                    "terms",
                    np.round(summary[1:], 3),
                    "samples/s",
                    round((i + 1) * a.batch / (time.monotonic() - before)),
                    flush=True,
                )
        train_means = torch.stack(totals).mean(0).cpu().tolist()
        val_means = validate(model, va, va_enc, a.device, a.batch, limit=256 if a.smoke else 0)
        result = {
            "epoch": epoch,
            "train": train_means,
            "validation": val_means,
            "elapsed": round(time.monotonic() - started, 2),
        }
        print(json.dumps(result), flush=True)
        with report.open("a") as f:
            print(json.dumps(result), file=f)
        state = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "epoch": epoch,
            "val": val_means,
        }
        torch.save(state, a.out / "last.pt.tmp")
        (a.out / "last.pt.tmp").replace(a.out / "last.pt")
        if val_means[0] < best:
            best = val_means[0]
            torch.save(state, a.out / "best.pt.tmp")
            (a.out / "best.pt.tmp").replace(a.out / "best.pt")
    export(a.out / "best.pt", a.out / "policy.onnx")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--init", type=Path)
    p.add_argument("--experience", type=Path, help="Mix in aligned training and validation recordings")
    p.add_argument("--device", default=get_device())
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=27)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--smoke", action="store_true", help="Throughput check only, uses train as validation")
    train(p.parse_args())
