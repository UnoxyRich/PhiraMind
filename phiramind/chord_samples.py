"""Sample real chart combinations and single-note controls for the local patch classifier."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
from pathlib import Path

import cv2
import numpy as np

from . import motion as m
from . import samples as s
from .chords import crop
from .spec import ASPECT, FLICK, HEIGHT, HOLD, WIDTH


def pairs(a):
    """Find co-located playable flicks and holds starting on the same tick."""
    h = a[m.label_frame(a)]
    flick = h[h[:, m.KIND] == FLICK]
    heads = h[h[:, m.KIND] == HOLD]
    ft = flick[:, m.FRAME] / m.FPS + flick[:, m.ETA]
    # Same tick does not imply the same fractional onset time.
    order = np.argsort(ft, kind="stable")
    flick, ft = flick[order], ft[order]
    out = {}
    for row in heads:
        t = row[m.FRAME] / m.FPS + row[m.ETA]
        lo, hi = ft.searchsorted([t - 0.008, t + 0.008])
        if lo == hi:
            continue
        other = flick[lo:hi]
        err = np.hypot(other[:, m.HX] - row[m.HX], (other[:, m.HY] - row[m.HY]) / ASPECT)
        j = err.argmin()
        if err[j] <= 0.045:
            out[int(row[m.UID])] = int(other[j, m.UID])
    return out


def examples(a, rng):
    links = pairs(a)
    visible = (
        (a[:, m.ETA] >= 0.022)
        & (a[:, m.ETA] < 0.215)
        & (a[:, m.ALPHA] > 0.35)
        & (a[:, m.SCALE] > 0.40)
        & (a[:, m.X] > 0.005)
        & (a[:, m.X] < 0.995)
        & (a[:, m.Y] > 0.005)
        & (a[:, m.Y] < 0.995)
        & (a[:, m.KIND] >= 0)
        & (a[:, m.FAKE] == 0)
    )
    available = np.flatnonzero(visible)
    uids = a[available, m.UID].astype(int)
    kinds = a[available, m.KIND]
    paired = np.isin(uids, list(links) + list(links.values()))
    neg = []
    for group, size in [
        (kinds == HOLD, 16),
        (kinds == FLICK, 12),
        ((kinds != FLICK) & (kinds != HOLD), 12),
    ]:
        pool = available[group & ~paired]
        neg.extend(rng.choice(pool, min(len(pool), size), replace=False))
    # Keep positives whose visible heads actually overlap in this frame.
    pos = []
    if links:
        lookup = {(int(a[i, m.FRAME]), int(a[i, m.UID])): i for i in available[paired]}
        for (frame, uid), i in lookup.items():
            if uid not in links:
                continue
            j = lookup.get((frame, links[uid]))
            if j is None:
                continue
            if np.hypot(a[i, m.X] - a[j, m.X], (a[i, m.Y] - a[j, m.Y]) / ASPECT) < 0.025:
                pos.append(i if rng.random() < 0.5 else j)
        if len(pos) > 64:
            pos = rng.choice(pos, 64, replace=False)
    return [(int(i), 0) for i in neg] + [(int(i), 1) for i in pos]


def produce(task):
    chart, root, atlas, seed = task
    cv2.setNumThreads(1)
    a = np.load(root / "motion" / f"{chart}.npy", mmap_mode="r")
    frames = np.ascontiguousarray(a[:, m.FRAME], dtype=np.int32)
    rng = np.random.default_rng(seed + chart * 1009)
    pack = s.load_pack(atlas)
    schedule, fx = s.flash_schedule(a), s.load_flashes(atlas)
    patches = []
    for i, value in examples(a, rng):
        note = a[i]
        tick = int(note[m.FRAME])
        rows = s.window(a, frames, tick)
        # The opaque head of a flick is visible over the hold body.
        rows = rows[np.argsort(rows[:, m.KIND] != HOLD, kind="stable")]
        bg = s.backdrop(rng) * rng.uniform(0.2, 1) + rng.uniform(0, 40)
        if rng.random() < 0.45:
            bg = s.decorate(bg, rng)
        style = (
            [135, 222, 254] if rng.random() < 0.5 else [250, 250, 250],
            rng.uniform(0.9, 1.1),
            rng.random(),
            int(rng.integers(0, 1000000)),
            int(rng.integers(0, 300)),
            rng.uniform(-0.04, 0.014),
            rng.random() < 0.90,
            rng.random() < 0.95,
        )
        image, _ = s.render(rows, pack, bg, style, tick, False, s.flash_at(schedule, tick), fx)
        image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.1, 0.58))
        image = s.contrast(s.optics([image], rng), rng)[0]
        dx, dy = rng.normal(0, 1.25, 2)
        angle = note[m.ANGLE] + rng.normal(0, 0.092)
        patch = crop(image, note[m.X] + dx / WIDTH, note[m.Y] + dy / HEIGHT, angle)
        patches.append((patch, value, chart, tick, int(note[m.UID])))
    return patches


def build(root, atlas, lock, dest, split, seed, workers, limit=None):
    if split not in ("train", "val"):
        raise ValueError("Patch fitting is restricted to training and validation")
    rows = m.manifest(lock, split)[:limit]
    tasks = [(r["id"], root, atlas, seed) for r in rows]
    result = []
    with concurrent.futures.ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for n, group in enumerate(pool.map(produce, tasks), 1):
            result.extend(group)
            if n % 100 == 0:
                print(split, n, len(rows), "charts", len(result), "patches", flush=True)
    images = np.asarray([r[0] for r in result], dtype=np.uint8)
    index = np.asarray([r[1:] for r in result], dtype=np.int32)
    dest.mkdir(exist_ok=True, parents=True)
    np.savez(dest / (split + ".npz"), images=images, index=index, split=split)
    report = dict(
        split=split,
        seed=seed,
        charts=len(np.unique(index[:, 1])),
        patches=len(index),
        positive=int(index[:, 0].sum()),
        index_sha256=hashlib.sha256(index).hexdigest(),
        images_sha256=hashlib.sha256(images).hexdigest(),
    )
    print(report, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--atlas", type=Path, default=Path("build/phira/assets/respack"))
    p.add_argument("--manifest", type=Path, default=Path("experiments/manifest.jsonl"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=3171)
    a = p.parse_args()
    reports = [
        build(a.root, a.atlas, a.manifest, a.out, split, a.seed, a.workers, a.limit)
        for split in ("val", "train")
    ]
    (a.out / "examples.json").write_text(json.dumps(reports, indent=2) + "\n")
