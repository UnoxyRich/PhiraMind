"""Check that a trace is a physically coherent sequence of multitouch contacts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .android import Phase
from .controller import distance
from .screen import Viewport


def describe(rows, viewport=None):
    active, lifts = {}, {}
    counts = Counter()
    taps = Counter()
    peak = 0
    flight, travel, duration, motion = [], [], [], []
    last_t = None
    for row in rows:
        t = row["pts"]
        if last_t is not None and t < last_t:
            raise ValueError("Frame time went backwards")
        last_t = t
        for phase, finger, x, y in row["events"]:
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= finger < 10):
                raise ValueError("Invalid contact")
            if viewport and viewport.left:
                # Convert back to playfield widths. The live trace deliberately
                # retains full-display coordinates for video replay.
                x = (x * (viewport.width - 1) - viewport.left) / (viewport.width - 2 * viewport.left - 1)
            counts[Phase(phase).name] += 1
            if phase == Phase.DOWN:
                if finger in active:
                    raise ValueError("Finger already down")
                taps[finger] += 1
                if finger in lifts:
                    at, u, v = lifts[finger]
                    d = distance(x, y, u, v)
                    travel.append(d)
                    # At this sample rate same-frame lifts and presses have unknown
                    # sub-frame timestamps. Bound the estimate to one frame.
                    flight.append(d / max(t - at, 1 / 60))
                active[finger] = t, t, x, y
                peak = max(peak, len(active))
            else:
                if finger not in active:
                    raise ValueError("Touch without a preceding down")
                down, prev, u, v = active[finger]
                if phase == Phase.UP:
                    lifts[finger] = t, x, y
                    duration.append((t - down) * 1000)
                    del active[finger]
                else:
                    motion.append(distance(x, y, u, v) / max(t - prev, 1 / 60))
                    active[finger] = down, t, x, y
    if active:
        raise ValueError("Trace ends with a finger still down")

    def percentiles(items):
        if items:
            return dict(
                zip(
                    ("p50", "p95", "p99"),
                    np.round(np.percentile(items, [50, 95, 99]), 3).tolist(),
                    strict=True,
                )
            )
        return None

    return {
        "events": dict(counts),
        "touches_by_finger": {str(f): count for f, count in taps.items()},
        "peak_contacts": peak,
        "duration_ms": percentiles(duration),
        "motion_widths_per_s": percentiles(motion),
        "between_contacts_widths": round(sum(travel), 3),
        "between_contacts_widths_per_s": percentiles(flight),
        "reaches_over_4_widths_per_s": sum(s > 4 for s in flight),
    }


def measure(trace):
    trace = Path(trace)
    viewport = None
    summary = trace.with_name("summary.json")
    if summary.is_file() and trace.name == "trace.jsonl":
        info = json.loads(summary.read_text())
        if "stream_size" in info:
            viewport = Viewport(*info["stream_size"])
    with trace.open() as source:
        return describe(map(json.loads, source), viewport)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    print(json.dumps(measure(p.parse_args().trace), indent=2))
