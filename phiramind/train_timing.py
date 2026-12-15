"""Fitted Q iteration on short offline, vision-only stopping trajectories.

Commit is terminal and the reward is known. The target for wait bootstraps
from the previous iteration on the same track, with zero value after track loss.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .controller import Tuning
from .timing import FEATURES, Timing


def read_data(path, split):
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["split"]) != split:
            raise ValueError(f"Expected {split} data")
        x, r, j, g = [torch.from_numpy(archive[k]) for k in ("states", "reward", "successor", "discount")]
        ids, digest = set(archive["ids"].tolist()), str(archive["vision"])
    if x.shape != (len(r), FEATURES) or not len(x) or not torch.isfinite(x).all():
        raise ValueError("Invalid timing state matrix")
    if not (((j > torch.arange(len(j))) & (j < len(j))) | ((j == -1) & (g == 0))).all():
        raise ValueError("Expected strictly causal transitions")
    return (x, r, j, g), ids, digest


@torch.no_grad()
def bellman(data, predictions):
    _, reward, nxt, discount = data
    value = torch.amax(predictions, dim=1).clamp(0, 1)
    wait = value[nxt.clamp_min(0)] * discount
    return torch.stack([wait, reward], dim=1)


def evaluate(data, choose):
    """Realized discounted return per track, scoring the first commit only."""
    _, rewards, nxt, discount = data
    rewards, nxt, discount = rewards.numpy(), nxt.numpy(), discount.numpy()
    starts = np.ones(len(rewards), dtype=bool)
    starts[nxt[nxt >= 0]] = False
    indices = np.flatnonzero(starts)
    factors = np.ones(len(indices))
    total, positive, negative = 0.0, 0, 0
    while len(indices):
        hit = choose[indices]
        score = rewards[indices[hit]]
        total += float(np.sum(score * factors[hit]))
        positive += int((score > 0).sum())
        negative += int((score <= 0).sum())
        keep = (~hit) & (nxt[indices] >= 0)
        factors = factors[keep] * discount[indices[keep]]
        indices = nxt[indices[keep]]
    return dict(
        tracks=int(starts.sum()),
        positive=positive,
        nonpositive=negative,
        mean_return=round(total / max(1, int(starts.sum())), 6),
    )


def save(net, path):
    values = {}
    for i, layer in enumerate(net[::2]):
        values[f"w{i}"] = layer.weight.detach().numpy().T.copy()
        values[f"b{i}"] = layer.bias.detach().numpy()
    with path.with_suffix(".tmp").open("wb") as out:
        np.savez(out, **values)
    path.with_suffix(".tmp").replace(path)


def baseline(data):
    cfg = Tuning()
    x = data[0].numpy()
    lead = cfg.lead + x[:, 2] * 0.027 + x[:, 3] * 0.018
    eta, ready = x[:, 7] * 0.1, x[:, 6]
    within = (eta <= lead) | ((ready > 0.76) & (eta < lead + 0.03))
    within &= (ready >= cfg.readiness) | (eta <= 0.02) | (x[:, 2] + x[:, 3] > 0.5)
    confident = (x[:, 4] >= cfg.threshold) & ((x[:, 9] >= 0.3) | (x[:, 4] >= 0.63))
    return evaluate(data, within & confident & (eta >= -0.115))


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    train, ids, digest = read_data(args.train, "train")
    val, valid, other = read_data(args.val, "val")
    if ids.intersection(valid) or digest != other:
        raise ValueError("Expect disjoint charts from the same vision model")
    start = time.monotonic()
    run = args.out
    run.mkdir(exist_ok=True, parents=True)
    config = dict(
        vision=digest,
        train_charts=len(ids),
        validation_charts=len(valid),
        train_states=len(train[0]),
        val_states=len(val[0]),
        batch=args.batch,
        epochs=args.epochs,
        seed=args.seed,
        baseline_threshold=Tuning().threshold,
        baseline_lead_ms=round(1000 * Tuning().lead),
        train_tracks=int((train[2] < 0).sum()),
        baseline=baseline(val),
    )
    print(config, flush=True)
    (run / "history.jsonl").write_text("")
    net = nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0003)
    previous = torch.zeros(len(train[0]), 2)
    best = -float("inf")
    for epoch in range(args.epochs):
        if epoch in (args.epochs * 2 // 3, args.epochs * 5 // 6):
            opt.param_groups[0]["lr"] *= 0.3
        targets = bellman(train, previous)
        for idx in torch.randperm(len(train[0])).split(args.batch):
            error = (net(train[0][idx]) - targets[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        with torch.no_grad():
            previous = torch.cat([net(x) for x in train[0].split(16384)])
            values = net(val[0])
            error = (values - bellman(val, values)).square().mean().item()
            score = evaluate(val, (values[:, 1] > values[:, 0].clamp_min(0)).numpy())
        entry = dict(epoch=epoch + 1, validation_mse=round(error, 6), **score)
        print(entry, flush=True)
        with (run / "history.jsonl").open("a") as f:
            print(json.dumps(entry), file=f)
        if score["mean_return"] > best:
            best = score["mean_return"]
            config["best"] = entry
            save(net, run / "timing.npz")
            deployed = Timing(run / "timing.npz")
            np.testing.assert_allclose(deployed.values(val[0][:32].numpy()), values[:32].numpy(), atol=5e-6)
    config["elapsed_s"] = round(time.monotonic() - start, 2)
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("val", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--seed", type=int, default=128)
    fit(p.parse_args())
