"""Compare simulated hand layouts on exactly the same recorded visual detections."""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from pathlib import Path

from . import poses
from .benchmark import save_json
from .results import load


def compare(reports):
    sources = None
    seen = set()
    cases = []
    for path in reports:
        rows = load(path)["charts"]
        traces = {str(r["id"]): r["trace_sha256"] for r in rows}
        if not traces or len(rows) != len(traces) or (sources is not None and traces != sources):
            raise ValueError("Compare each source recording exactly once in every layout")
        sources = traces
        profiles = {
            (
                r["playfield_mm"],
                r["fingers_available"],
                r["anticipate"],
                r.get("smooth_landings", False),
                r.get("linked_fingers", False),
            )
            for r in rows
        }
        if len(profiles) != 1 or profiles & seen:
            raise ValueError("Each file must represent one distinct hand layout")
        seen.update(profiles)
        width, fingers, anticipate, smooth, linked = profiles.pop()
        counts, labels, problems = Counter(), Counter(), Counter()
        distances = []
        for r in rows:
            counts.update(r["counts"])
            problems.update(r["checks"])
            labels.update(r["fingers"])
            if r["flight_distance_mm"]:
                distances.append(r["flight_distance_mm"]["median"])
        summary = {}
        if all("poses" in r for r in rows):
            summary.update(poses=poses.combine(rows), linked_fingers=linked)
        if all("approach" in r for r in rows):
            forecasts = [r["approach"] for r in rows]
            summary["approach"] = {
                key: sum(x[key] for x in forecasts)
                for key in ("with_prior_plan", "without_prior_plan", "above_speed_limit")
            }
            dist = [x["step_mm"]["p95"] for x in forecasts if x["step_mm"]]
            summary["approach"]["mean_chart_p95_mm"] = round(statistics.mean(dist), 3) if dist else None
        cases.append(
            dict(
                width_mm=width,
                fingers=fingers,
                anticipate=anticipate,
                smooth_landings=smooth,
                **summary,
                counts=dict(sorted(counts.items())),
                presses_by_finger=dict(sorted(labels.items())),
                checks=dict(sorted(problems.items())),
                mean_chart_median_travel_mm=round(statistics.mean(distances), 3) if distances else None,
                alternation_pct=round(
                    100 * counts["alternated_repeats"] / max(1, counts["quick_repeats"]), 3
                ),
                by_chart=[
                    dict(
                        id=r["id"],
                        presses=r["counts"].get("presses", 0),
                        decisions=r["decisions"],
                        issues=sum(r["checks"].values()),
                    )
                    for r in sorted(rows, key=lambda r: r["id"])
                ],
            )
        )
    if len(cases) < 2:
        raise ValueError("Supply at least two layouts")
    return dict(
        clock="frame-pts",
        scope="Simulated decisions on identical validation detections. No new game judgments.",
        trace_sha256=dict(sorted(sources.items(), key=lambda item: int(item[0]))),
        profiles=sorted(
            cases,
            key=lambda r: (
                r["width_mm"],
                r["fingers"],
                r["anticipate"],
                r["smooth_landings"],
                r.get("linked_fingers", False),
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    save_json(opts.out, compare(opts.reports))
