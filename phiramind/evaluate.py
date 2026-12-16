"""Evaluate a frozen checkpoint on independent visual windows.

These are detection and timing metrics. They are not game scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .spec import ASPECT, NAMES, SUSTAIN
from .vision import Perception
from .windows import arrays


def match(predicted, labels, radius=0.03):
    """Greedy one-to-one matching in descending confidence order, with a strict type match."""
    used = set()
    result = []
    for pred in sorted(predicted, key=lambda p: p.score, reverse=True):
        candidates = [
            (float(np.hypot(x - pred.x, (y - pred.y) / ASPECT)), j)
            for j, (x, y, k, *_) in enumerate(labels)
            if j not in used and k == pred.kind
        ]
        d, j = min(candidates, default=(float("inf"), -1))
        if d <= radius:
            used.add(j)
            result.append((pred, j, d))
        else:
            result.append((pred, None, None))
    return result


def gather(model, source, threshold=0.2, limit=0):
    vision = Perception(model, threshold=threshold)
    samples, labels, ids = arrays(source)
    reference = np.zeros(len(NAMES), np.int64)
    due = np.zeros(len(NAMES), np.int64)
    predictions = []
    n = limit or len(samples)
    for i in range(min(len(samples), n)):
        targets = labels[i][labels[i, :, 2] >= 0].tolist()
        for row in targets:
            reference[int(row[2])] += 1
            if -0.04 <= row[3] <= 0.15 and row[2] != SUSTAIN:
                due[int(row[2])] += 1
        uncertain = labels[i][labels[i, :, 2] == -2].tolist()
        for pred, j, _ in match(vision.predict(samples[i]), targets):
            if j is None and any(
                np.hypot(x - pred.x, (y - pred.y) / ASPECT) <= 0.03 for x, y, *_ in uncertain
            ):
                continue
            good = j is not None
            eta_err = landing_err = None
            if good and -0.04 <= targets[j][3] <= 0.15 and pred.kind != SUSTAIN:
                t = targets[j]
                eta_err = abs(t[3] - pred.eta) * 1000
                landing_err = 100 * float(np.hypot(pred.landing_x - t[5], (pred.landing_y - t[6]) / ASPECT))
            predictions.append([pred.score, pred.kind, int(good), eta_err, landing_err])
    return (
        np.array(predictions, dtype=float).reshape(-1, 5),
        reference,
        due,
        len(np.unique(ids[:n, 0])),
        min(len(samples), n),
    )


def summarize(found, reference, due, threshold):
    keep = found[found[:, 0] >= threshold]
    notes = keep[keep[:, 2] == 1]
    near = notes[np.isfinite(notes[:, 3])]

    def scores(x, n, r):
        return {
            "correct": x,
            "predicted": n,
            "labeled": r,
            "precision": round(x / max(1, n), 5),
            "recall": round(x / max(1, r), 5),
            "f1": round(2 * x / max(1, n + r), 5),
        }

    def stats(values):
        if not values.size:
            return None
        return dict(
            mean=round(float(values.mean()), 4),
            median=round(float(np.median(values)), 4),
            p90=round(float(np.percentile(values, 90)), 4),
        )

    return {
        "threshold": threshold,
        "all": scores(len(notes), len(keep), int(reference.sum())),
        "by_type": {
            name: scores(int((notes[:, 1] == i).sum()), int((keep[:, 1] == i).sum()), int(reference[i]))
            for i, name in enumerate(NAMES)
        },
        "near_contact": {
            "labeled": int(due.sum()),
            "matched": len(near),
            "recall": round(len(near) / max(1, int(due.sum())), 5),
            "abs_time_error_ms": stats(near[:, 3]),
            "landing_error_pct_width": stats(near[:, 4]),
        },
    }


def evaluate(model, source, thresholds, out, limit=0):
    observations, ref, due, charts, examples = gather(model, source, min(thresholds), limit)
    results = {
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "split": source.name,
        "charts": charts,
        "examples": examples,
        "radius_width": 0.03,
        "reports": [summarize(observations, ref, due, t) for t in thresholds],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    for r in results["reports"]:
        print(r["threshold"], r["all"], r["near_contact"])
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.32, 0.42, 0.52, 0.6, 0.68])
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    evaluate(args.model, args.source, args.thresholds, args.output, args.limit)
