"""Sample continuous visual observations from training or validation charts.

Only network outputs and their frame numbers are stored. There is no access to
the test split, the phone or the game. These are offline counterfactual rollouts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import hashlib
import json
import multiprocessing
import time
from dataclasses import astuple
from pathlib import Path

import cv2
import numpy as np

from . import motion as m
from . import samples as s
from .vision import Intent, Perception


@functools.lru_cache(maxsize=1)
def model(path):
    return Perception(path, threshold=0.22)


def clip(chart, root, atlas, network, dest, length, seed, decorations=False):
    cv2.setNumThreads(1)
    policy = model(network)
    rng = np.random.default_rng(seed + chart * 1009)
    a = np.load(root / "motion" / f"{chart}.npy", mmap_mode="r")
    frames = np.ascontiguousarray(a[:, m.FRAME], dtype=np.int32)
    centers = a[m.label_frame(a), m.FRAME].astype(int)
    start = int(np.clip(rng.choice(centers) - length // 2, 0, max(0, centers[-1] - length + 24)))
    pack, fx = s.load_pack(atlas), s.load_flashes(atlas)
    schedule = s.flash_schedule(a)
    palette = [(245, 245, 245), (145, 227, 250), (250, 235, 200)]
    style = (
        palette[rng.integers(3)],
        rng.uniform(0.94, 1.07),
        rng.random(),
        int(rng.integers(990000)),
        int(rng.integers(500)),
        rng.uniform(-0.06, 0.023),
        rng.random() < 0.93,
        rng.random() < 0.94,
    )
    bg = s.backdrop(rng) * rng.uniform(0.3, 0.85) + rng.uniform(0, 32)
    if decorations and rng.random() < 0.55:
        bg = s.decorate(bg, rng)
    sigma = rng.uniform(0.15, 0.56)
    buf, observations, processed = [], [], []
    for tick in range(start - 6, start + length):
        image, _ = s.render(
            s.window(a, frames, tick), pack, bg, style, tick, False, s.flash_at(schedule, tick), fx
        )
        buf.append(cv2.GaussianBlur(image, (3, 3), sigma))
        if len(buf) > 7:
            buf.pop(0)
        if tick < start or rng.random() < 0.053:
            continue
        stack = np.concatenate([buf[0], buf[3], buf[6]], axis=2)
        processed.append(tick)
        observations.extend((tick, *astuple(o)) for o in policy.predict(stack))
    path = dest / f"{chart}.npz"
    with path.with_suffix(".part").open("wb") as fp:
        np.savez_compressed(
            fp,
            frames=np.array(processed, dtype=np.int32),
            intents=np.asarray(observations, dtype=np.float32).reshape(-1, 12),
        )
    path.with_suffix(".part").replace(path)
    return len(processed), len(observations)


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        ticks, items = archive["frames"], archive["intents"]
    positions = np.searchsorted(items[:, 0], np.append(ticks, ticks[-1] + 1))
    for tick, lo, hi in zip(ticks, positions[:-1], positions[1:], strict=True):
        yield int(tick), [Intent(x, y, int(k), *r) for _, x, y, k, *r in items[lo:hi].tolist()]


def generate(args):
    dest = args.out / args.split
    dest.mkdir(parents=True, exist_ok=True)
    rows = m.manifest(args.manifest, args.split)
    if args.limit:
        rows = rows[: args.limit]
    config = dict(
        split=args.split,
        ids=[r["id"] for r in rows],
        frames=args.frames,
        seed=args.seed,
        decorations=args.decorations,
        sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
    )
    lock = dest / "config.json"
    if lock.exists() and json.loads(lock.read_text()) != config:
        raise ValueError("Use a new directory when changing the rollout dataset or model")
    lock.write_text(json.dumps(config, indent=2))
    (dest / "complete").unlink(missing_ok=True)
    ids = [i for i in config["ids"] if not (dest / f"{i}.npz").is_file()]
    t = time.monotonic()
    processed = 0
    with concurrent.futures.ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        tasks = [
            pool.submit(
                clip,
                chart,
                args.root,
                args.atlas,
                args.model,
                dest,
                args.frames,
                args.seed,
                args.decorations,
            )
            for chart in ids
        ]
        for n, job in enumerate(concurrent.futures.as_completed(tasks), 1):
            processed += job.result()[0]
            if n % 20 == 0 or n == len(ids):
                print(
                    n,
                    "/",
                    len(ids),
                    "episodes",
                    round(processed / (time.monotonic() - t), 1),
                    "frames/s",
                    flush=True,
                )
    (dest / "complete").write_text(f"{len(rows)}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--atlas", type=Path, default=Path("build/phira/assets/respack"))
    p.add_argument("--manifest", type=Path, default=Path("experiments/manifest.jsonl"))
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=371)
    p.add_argument("--decorations", action="store_true")
    generate(p.parse_args())
