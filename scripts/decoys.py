"""Measure fake-note detections in matched validation windows, independently of live judgments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from phiramind.evaluate import match
from phiramind.samples import arrays
from phiramind.vision import Perception


def partition(all_visible, playable):
    """Split the visual targets by ID, retaining the same cap on crowded windows."""
    real = {row[-1] for row in playable if row[2] >= 0}
    visible = [row for row in all_visible if row[2] >= 0]
    return [row for row in visible if row[-1] in real], [row for row in visible if row[-1] not in real]


def detections(intents, real, fake):
    """A contact near both a real and a fake note is credited to the real note first."""
    remaining = [p for p, index, _ in match(intents, real) if index is None]
    return len(intents) - len(remaining), sum(index is not None for _, index, _ in match(remaining, fake))


def measure(model, visible, playable, thresholds):
    if visible.name != "val" or playable.name != "val":
        raise ValueError("Use paired validation windows")
    frames, targets, sources = arrays(visible)
    masked, positives, sources2 = arrays(playable)
    if not np.array_equal(sources, sources2):
        raise ValueError("Expected the same chart and time in every window")
    net = Perception(model, threshold=min(thresholds))
    totals = {t: [0, 0] for t in thresholds}
    n_real = n_fake = windows = 0
    charts = set()
    for i, (a, b) in enumerate(zip(targets, positives, strict=True)):
        if not np.array_equal(frames[i], masked[i]):
            raise ValueError(f"Images differ at window {i}")
        real, fake = partition(a.tolist(), b.tolist())
        if not fake:
            continue
        windows += 1
        charts.add(int(sources[i, 0]))
        n_real += len(real)
        n_fake += len(fake)
        observations = net.predict(frames[i])
        for threshold, counts in totals.items():
            hits, errors = detections([o for o in observations if o.score >= threshold], real, fake)
            counts[0] += hits
            counts[1] += errors
    if not n_fake or not n_real:
        raise ValueError("Need validation windows containing real notes and decoys")
    return dict(
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        sources_sha256=hashlib.sha256(sources).hexdigest(),
        split="val",
        charts_with_decoys=len(charts),
        windows_with_decoys=windows,
        real_labels=n_real,
        fake_labels=n_fake,
        reports=[
            dict(
                threshold=t,
                matched_real=hits,
                matched_fake=errors,
                recall=round(hits / n_real, 5),
                fake_detection_rate=round(errors / n_fake, 5),
            )
            for t, (hits, errors) in totals.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("visible", type=Path, help="Validation cache with every visible note labeled")
    p.add_argument("playable", type=Path, help="Same windows rendered using --playable-only")
    p.add_argument("out", type=Path)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.22, 0.32, 0.42, 0.48, 0.52, 0.60])
    a = p.parse_args()
    report = measure(a.model, a.visible, a.playable, a.thresholds)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
