"""Offline-only comparison of recorded gestures and chart labels.

This diagnostic never connects to Android. It approximates temporal alignment from
detections, so the game's own result screen is authoritative for actual judgments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import motion as m
from .spec import ASPECT, NAMES, SUSTAIN


def read_trace(trace):
    gestures, observed, events = [], [], []
    origin = None
    with Path(trace).open() as f:
        for line in f:
            r = json.loads(line)
            if origin is None:
                origin = r["pts"]
            t = r["pts"] - origin
            gestures.extend([[t, *g] for g in r["gestures"]])
            events.extend([[t, *e] for e in r["events"]])
            if r["seq"] % 2:
                observed.extend(
                    [
                        [t, *o]
                        for o in r.get("intents", [])
                        if o[9] > 0.62 and o[2] != SUSTAIN and 0.075 < o[3] < 0.42
                    ]
                )
    if not observed:
        raise ValueError("Record with --details to align from visible motion")
    return np.asarray(gestures).reshape(-1, 7), np.asarray(observed), np.asarray(events).reshape(-1, 5)


def align(motion, observations, span=4.0):
    # Soft temporal voting. Each confident detection votes for plausible offsets
    # independent of the action eventually chosen by the policy.
    a = motion[m.label_frame(motion)]
    times = a[:, m.FRAME] / 60 + a[:, m.ETA]
    order = times.argsort()
    a, times = a[order], times[order]
    binwidth = 0.01
    bins = np.arange(-span, span + binwidth, binwidth)
    votes = np.zeros(len(bins), dtype=float)
    for t, _, _, k, eta, _, x, y, *_ in observations[:: max(1, len(observations) // 2000)]:
        lo, hi = np.searchsorted(times, [t + eta - span, t + eta + span])
        q = a[lo:hi]
        err = (q[:, m.HX] - x) ** 2 + ((q[:, m.HY] - y) / ASPECT) ** 2
        w = (q[:, m.KIND] == k) * np.exp(-err / 0.004)
        slots = np.rint((times[lo:hi] - t - eta + span) / binwidth).astype(int).clip(0, len(votes) - 1)
        np.add.at(votes, slots, w)
    rough = bins[np.argmax(np.convolve(votes, np.array([1, 2, 3, 4, 3, 2, 1]), mode="same"))]
    # Refine by comparing observed, pre-contact positions in the raw frames.
    frames = motion[:, m.FRAME].astype(int)
    candidates = rough + np.arange(-8, 9) / 60
    summed = np.zeros(len(candidates))
    samples = observations[:: max(1, len(observations) // 800)]
    for t, x, y, k, *_ in samples:
        probes = np.rint((t + candidates) * 60).astype(int)
        edges = np.searchsorted(frames, np.append(probes, probes[-1] + 1))
        q = motion[edges[0] : edges[-1]]
        diff = (x - q[:, m.X]) ** 2 + ((y - q[:, m.Y]) / ASPECT) ** 2
        weights = (q[:, m.KIND] == k) * np.exp(-diff / 0.00023)
        if len(q):
            np.add.at(summed, q[:, m.FRAME].astype(int) - probes[0], weights)
    return float(candidates[summed.argmax()]), float(summed.max() / len(samples))


def match_events(motion, gestures, shift):
    """Pair an issued gesture with at most one note of the same kind."""
    a = motion[m.label_frame(motion)]
    order = np.argsort(a[:, m.FRAME])
    a = a[order]
    times = a[:, m.FRAME] / 60 + a[:, m.ETA]
    pairs = []
    for i, (ts, kind, _, x, y, *_) in enumerate(gestures):
        ts += shift
        lo, hi = np.searchsorted(times, [ts - 0.135, ts + 0.19])
        ref = a[lo:hi]
        diff = ts - times[lo:hi]
        dist = np.hypot(x - ref[:, m.HX], (y - ref[:, m.HY]) / ASPECT)
        ok = np.flatnonzero((ref[:, m.KIND] == kind) & (dist < 0.117))
        for j in ok:
            pairs.append((abs(diff[j] + 0.04) + dist[j] * 1.4, i, lo + j, float(diff[j]), float(dist[j])))
    assigned = set()
    hits = {}
    for _, i, j, dt, d in sorted(pairs):
        if i in assigned or j in hits:
            continue
        assigned.add(i)
        hits[j] = (i, dt, d)
    return a, hits, assigned


def describe(motion, trace):
    gestures, observed, events = read_trace(trace)
    shift, agreement = align(motion, observed)
    labels, matched, assigned = match_events(motion, gestures, shift)
    results = {
        "visual_shift_s": round(shift, 4),
        "motion_agreement": round(agreement, 4),
        "labels": len(labels),
        "gestures": len(gestures),
        "matched": len(matched),
        "unmatched_gestures": len(gestures) - len(assigned),
        "unpaired_labels": len(labels) - len(matched),
        "by_type": {},
    }
    for k in range(4):
        mask = labels[:, m.KIND] == k
        rows = np.asarray([v for j, v in matched.items() if mask[j]])
        results["by_type"][NAMES[k]] = {
            "ref": int(mask.sum()),
            "gestures": int((gestures[:, 1] == k).sum()),
            "matched": len(rows),
        }
        if len(rows):
            results["by_type"][NAMES[k]].update(
                lead_ms=np.round(np.percentile(-rows[:, 1] * 1000, [10, 50, 90]), 1).tolist(),
                position_pct_width=np.round(np.percentile(rows[:, 2] * 100, [50, 90]), 2).tolist(),
            )
    phases = events[:, 1]
    results["touches"] = {
        "down": int((phases == 0).sum()),
        "move": int((phases == 2).sum()),
        "up": int((phases == 1).sum()),
    }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("motion", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = describe(np.load(args.motion), args.trace)
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
