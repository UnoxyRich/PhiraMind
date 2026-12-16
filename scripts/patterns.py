"""Apply the training capture strata to a completed scorecard, without changing the player."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import save_json
from .catalog import LOCK, entries
from .results import digest, load, tally

FLAT_FRACTION = 0.75
RATE = 5.4


def category(row):
    return 2 * (row["flat"] < FLAT_FRACTION) + (row["notes"] / row["duration"] > RATE)


def summarize(report, charts):
    groups = [[] for _ in range(4)]
    for trial in report["charts"]:
        chart = charts[trial["id"]]
        if chart["split"] != report["settings"]["split"] or chart["notes"] != trial["expected"]:
            raise ValueError("Mismatched chart group or expected note count")
        groups[category(chart)].append(trial)
    rows = []
    for i, trials in enumerate(groups):
        result = tally(trials)
        rows.append(
            dict(
                category=i,
                angle="mostly horizontal" if i < 2 else "more tilted",
                density="lower" if i % 2 == 0 else "higher",
                ids=sorted(r["id"] for r in trials),
                summary=result,
            )
        )
    return dict(
        flat_fraction=FLAT_FRACTION,
        higher_rate_above=RATE,
        groups=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report = load(args.report)
    if report["manifest_sha256"] != digest(LOCK) or report["summary"] != tally(report["charts"]):
        raise ValueError("Scorecard does not match the locked manifest or individual trials")
    breakdown = summarize(report, entries())
    save_json(args.out, dict(report_sha256=digest(args.report), **breakdown))
    for group in breakdown["groups"]:
        summary = group["summary"]
        print(group["angle"], group["density"], summary["completed"], summary.get("mean_accuracy_pct"))
