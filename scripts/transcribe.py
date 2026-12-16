"""Bind typed readings from the result screens to their recorded image hashes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .benchmark import save_json
from .results import load
from .scores import FIELDS, transcribed

NAMES = ("id", *FIELDS, "max_combo", "error_ms")


def add(report, previous, lines):
    images = {r["id"]: r["screenshot_sha256"] for r in report["charts"] if "screenshot_sha256" in r}
    totals = {r["id"]: r.get("expected") for r in report["charts"]}
    out = {r["id"]: r for r in previous}
    if len(out) != len(previous) or any(images.get(k) != v["screenshot_sha256"] for k, v in out.items()):
        raise ValueError("Duplicate reading or screenshot has changed")
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        names = NAMES if len(parts) == len(NAMES) else (*NAMES, "displayed_notes", "accuracy_bp")
        row = dict(zip(names, map(int, parts), strict=True))
        key = row["id"]
        if key in out or key not in images:
            raise ValueError(f"Already read or missing screenshot for {key}")
        game = transcribed(row, totals[key])
        if row["max_combo"] != game["max_combo"] or row["error_ms"] < 0:
            raise ValueError(f"Recheck the combo, timing and judgments for {key}")
        out[key] = dict(**row, screenshot_sha256=images[key])
    return [out[k] for k in sorted(out)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="One row per line on stdin, in order of "
        + " ".join(NAMES)
        + ". For inconsistent counts only, append the printed note total and accuracy in basis points.",
    )
    p.add_argument("report", type=Path)
    p.add_argument("readings", type=Path)
    args = p.parse_args()
    prior = load(args.readings) if args.readings.exists() else []
    combined = add(load(args.report), prior, sys.stdin)
    save_json(args.readings, combined)
    print(len(combined), "visual transcriptions")
