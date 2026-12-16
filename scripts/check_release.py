"""Recompute the published game and contact statistics, optionally checking local media."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from phiramind import frame_log
from phiramind.motion import manifest

from . import presses, protocol, reference
from .catalog import entries
from .interrupted import evidence
from .patterns import summarize
from .pixel_check import positions, verify
from .results import digest, load, tally, verify_readings
from .scores import FIELDS, values


def check_games(plan, report, readings):
    protocol.verify_report(plan, report)
    locked = {r["id"]: r for r in manifest(protocol.LOCK, plan["settings"]["split"])}
    for row in report["charts"]:
        key = row["id"]
        source = locked[key]
        if row["expected"] != source["notes"] or row["group"] != source["group"]:
            raise ValueError(f"Source metadata changed for {key}")
        if row["status"] in ("failed_started", "failed_opening"):
            if "game" in row:
                raise ValueError(f"Game assigned to a failed trial for {key}")
            continue
        if row["status"] != "recorded":
            raise ValueError(f"Unhandled outcome for {key}")
        game = row["game"]
        if values(*(game[k] for k in FIELDS)) != game:
            raise ValueError(f"Score, accuracy or combo mismatch on {key}")
        if game["notes"] != source["notes"] and not (row["source"] == "manual" and row.get("reason")):
            raise ValueError(f"Unexplained judgment count for {key}")
        perf, events = row["performance"], row["movement"]["events"]
        if (
            not perf["touch"]
            or events.get("UP", 0) != events.get("DOWN", 0)
            or perf["downs"] != events.get("DOWN", 0)
        ):
            raise ValueError(f"Touch count mismatch on {key}")
    if tally(report["charts"]) != report["summary"]:
        raise ValueError("Summary changed")
    if verify_readings(deepcopy(report), readings) != report:
        raise ValueError("Displayed timing differs from the result screen transcription")


def check_pixels(folder, index, pixels, media=None):
    """Verify the pixel experiment log against the archive. Rerun inference with pixel_check."""
    if pixels["index_sha256"] != digest(folder / "index.json"):
        raise ValueError("Pixel experiment was run on a different archive")
    verified = []
    for item in index["charts"]:
        key = item["id"]
        steps = folder / f"{key}.steps"
        if digest(steps) != item["steps_sha256"]:
            raise ValueError(f"Schedule changed for {key}")
        frame_log.check(steps.read_bytes(), item["frames"], item["controller_frames"])
        raw = (folder / f"{key}.bin").read_bytes()
        sent = (folder / f"{key}.sent").read_bytes()
        air = (folder / f"{key}.air").read_bytes()
        verified.append(dict(id=key, **verify(raw, air, positions(sent), item, sent)))
        if media:
            for suffix, field in (("mp4", "movie_sha256"), ("png", "screenshot_sha256")):
                path = media / f"{key}.{suffix}"
                if not path.is_file() or digest(path) != item[field]:
                    raise ValueError(f"Missing or changed {path.name}")
    totals = {
        key: sum(item[key] for item in verified)
        for key in ("frames", "controller_frames", "events", "presses")
    }
    if verified != pixels["charts"] or totals != pixels["summary"]:
        raise ValueError("Pixel replay accounting mismatch")
    return totals


def check(directory, media=None):
    plan = load(directory / "protocol.json")
    reference.verify(plan)
    report = load(directory / "results.json")
    check_games(plan, report, load(directory / "readings.json"))
    interrupted = directory / "interrupted"
    stopped = {str(row["id"]): row for row in report["charts"] if row["status"] == "failed_started"}
    if {p.name for p in interrupted.glob("*") if p.is_dir()} != set(stopped):
        raise ValueError("Interrupted trial coverage mismatch")
    for key, row in stopped.items():
        evidence(interrupted / key, row, report["settings"], tuning=plan["tuning"], media=media)
    patterns = load(directory / "patterns.json")
    expected = dict(report_sha256=digest(directory / "results.json"), **summarize(report, entries()))
    if patterns != expected:
        raise ValueError("Chart pattern groups or metrics changed")
    contacts = directory / "contacts"
    index = load(contacts / "index.json")
    if index.get("adapt_light", False) or index["tuning"] != plan["tuning"] or index["threads"] != 1:
        raise ValueError("Archived policy differs from protocol")
    total = check_pixels(contacts, index, load(directory / "pixels.json"), media)
    with TemporaryDirectory() as work:
        out = Path(work) / "approaches.json"
        audit = presses.inspect(directory, approaches=out)
        if load(out) != load(directory / "approaches.json"):
            raise ValueError("Approach audit mismatch")
    if total["presses"] != audit["counts"]["presses"]:
        raise ValueError("Pixel replay and host send log disagree on the number of presses")
    if total["controller_frames"] != report["summary"]["frames"]:
        raise ValueError("Trial and replay frame counts differ")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=protocol.PROTOCOL.parent)
    parser.add_argument("--media", type=Path, help="Folder of original silent videos and score screens")
    args = parser.parse_args()
    print(check(args.directory, args.media))
