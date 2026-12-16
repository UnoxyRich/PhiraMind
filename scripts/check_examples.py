"""Reproduce training and validation sampling and record the visible label counts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from phiramind import motion as m
from phiramind import samples as s


def check(
    root,
    atlas,
    manifest,
    cache,
    split,
    seed,
    count,
    effects,
    decorations,
    limit=None,
    shaders=False,
    fades=False,
    playable_only=False,
):
    if split not in {"train", "val"}:
        raise ValueError("Only training and validation samples belong in this check")
    images, labels, sources = s.arrays(cache / split)
    rows = m.manifest(manifest, split)[:limit]
    if not len(rows) or len(sources) != len(rows) * count:
        raise ValueError("Unexpected chart or sample count")
    if not np.isfinite(labels).all():
        raise ValueError("Labels must be finite")
    pack = s.load_pack(atlas)
    fx = s.load_flashes(atlas) if effects else None
    verified = []
    for i, row in enumerate(rows):
        chart = row["id"]
        a = np.load(root / "motion" / f"{chart}.npy", mmap_mode="r")
        rng = np.random.default_rng(seed + chart * 1009)
        times = s.sample_ticks(a, count, rng, include_decoys=playable_only and split == "train")
        pts = sources[i * count : (i + 1) * count]
        if not np.all(pts[:, 0] == chart) or not np.array_equal(pts[:, 1], times):
            raise ValueError(f"Unexpected chart ID or time for {chart}")
        if i not in (0, len(rows) // 2, len(rows) - 1):
            continue
        frames = np.ascontiguousarray(a[:, m.FRAME], dtype=np.int32)
        flashes = s.flash_schedule(a) if effects else None
        for k, tick in enumerate(times[:3]):
            image, y = s.example(
                a,
                frames,
                tick,
                rng,
                pack,
                flashes,
                fx,
                decorations,
                shaders,
                fades,
                playable_only=playable_only,
            )
            n = i * count + k
            if not np.array_equal(images[n], image) or not np.array_equal(labels[n], y):
                raise ValueError(f"Could not reproduce {chart} frame {tick}")
            verified.append(n)
    labeled = labels[:, :, 2] >= 0
    negative = set(sources[:, 0]) - set(sources[labeled.any(axis=1), 0])
    return dict(
        split=split,
        seed=seed,
        examples=len(sources),
        charts=len(rows),
        count_per_chart=count,
        visible_labels=int(labeled.sum()),
        negative_only_charts=sorted(map(int, negative)),
        sources_sha256=hashlib.sha256(sources).hexdigest(),
        labels_sha256=hashlib.sha256(labels).hexdigest(),
        reproduced_windows=verified,
        effects=effects,
        decorations=decorations,
        shaders=shaders,
        fades=fades,
        playable_only=playable_only,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--atlas", type=Path, default=Path("build/phira/assets/respack"))
    p.add_argument("--manifest", type=Path, default=Path("experiments/manifest.jsonl"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--val-count", type=int, default=48)
    p.add_argument("--limit", type=int)
    p.add_argument("--effects", action="store_true")
    p.add_argument("--decorations", action="store_true")
    p.add_argument("--shaders", action="store_true")
    p.add_argument("--fades", action="store_true")
    p.add_argument("--playable-only", action="store_true")
    a = p.parse_args()
    report = [
        check(
            a.root,
            a.atlas,
            a.manifest,
            a.cache,
            split,
            a.seed,
            count,
            a.effects,
            a.decorations,
            a.limit,
            a.shaders,
            a.fades,
            a.playable_only,
        )
        for split, count in (("train", 96), ("val", a.val_count))
    ]
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(a.output, report[0]["charts"], "training charts verified")


if __name__ == "__main__":
    main()
