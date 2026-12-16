"""Pair validation trials with one independent repeat after a low controller frame rate."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

from . import protocol
from .benchmark import save_json
from .compare import VAL, combine
from .offline_device import launch
from .results import digest, load, read_design

PLAN = VAL / "load-plan.json"
PREFIX = {"phone-panel": "load-phone", "additional": "load-tablet"}


def rate(row):
    p = row["performance"]
    if p["elapsed_s"] <= 0 or p["frames"] <= 0:
        raise ValueError("Invalid measurement")
    return p["frames"] / p["elapsed_s"]


def eligible(rows, limit):
    return sorted(r["id"] for r in rows if r["status"] == "recorded" and rate(r) < limit)


def collect(directory, name, limit, previous=()):
    originals = directory / name
    settings, parts = read_design(originals)
    if settings["split"] != "val" or settings["timing"] is not None:
        raise ValueError("Use fixed timing validation recordings only")
    allowed = {i for part in parts for i in part["ids"]}
    rows = [load(p) for p in originals.glob("*/trial.json")]
    if any(r["id"] not in allowed or r["split"] != "val" for r in rows):
        raise ValueError("Unexpected validation recording")
    selected = eligible(rows, limit)
    excluded = {int(p.parent.name) for folder in previous for p in folder.glob("*/trial.json")}
    if not excluded.issubset(selected):
        raise ValueError("A previous batch included an ineligible song")
    return settings, [key for key in selected if key not in excluded]


def run(args):
    from .extra_validation import PLAN as EXTRA
    from .extra_validation import design
    from .reference import materialize

    plan = load(PLAN)
    schedules = {}
    for name in plan["panels"]:
        old = sorted(args.captures.glob(PREFIX[name] + "*"))
        settings, ids = collect(args.captures, name, plan["threshold_hz"], old)
        if ids:
            out = args.captures / (PREFIX[name] + (f"-{len(old) + 1}" if old else ""))
            schedules[name] = (settings, ids, out)
    if not schedules:
        print("No new qualifying songs")
        return
    if design() != load(EXTRA):
        raise ValueError("Release sources differ from the validation plan")
    with TemporaryDirectory() as temp:
        original = Path(temp) / "original"
        materialize(original)
        with launch(args.work.resolve(), args.port, args.apk) as serial:
            protocol.check_device(serial)
            for name, (settings, ids, out) in schedules.items():
                tree = original if name == "phone-panel" else protocol.ROOT
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "scripts.benchmark",
                        str(args.data.resolve()),
                        str(out.resolve()),
                        "--serial",
                        serial,
                        "--fixed",
                        "--details",
                        "--hands",
                        "--width-mm",
                        str(settings["width_mm"]),
                        "--fingers",
                        str(settings["fingers"]),
                        "--ids",
                        *map(str, ids),
                    ],
                    cwd=tree,
                    env=dict(os.environ, ANDROID_SERIAL=serial),
                    check=True,
                )
                actual, _ = read_design(out)
                if actual != dict(settings, shards=1):
                    raise ValueError("Player settings changed in the follow-up")


def match(original, repeats, threshold):
    ids = eligible(original.values(), threshold)
    if sorted(repeats) != ids:
        raise ValueError("Repeat coverage differs from the low-rate selection")
    out = []
    for key in ids:
        a, b = original[key], repeats[key]
        if a["id"] != b["id"] or a["group"] != b["group"] or a["expected"] != b["expected"]:
            raise ValueError("Chart mismatch")
        item = dict(
            id=key,
            rate_hz=round(rate(a), 3),
            accuracy_pct=a["game"]["accuracy_pct"],
            repeat_status=b["status"],
        )
        if b["status"] == "recorded":
            item.update(repeat_rate_hz=round(rate(b), 3), repeat_accuracy_pct=b["game"]["accuracy_pct"])
        out.append(item)
    return out


def compare(folder):
    plan = load(PLAN)
    sources = {}
    pairs = []
    for name in plan["panels"]:
        source = "extended/results.json" if name == "additional" else f"{name}.json"
        baseline, stamp, original = combine([folder / source])
        sources[source] = stamp[Path(source).name]
        paths = [
            p
            for p in sorted(folder.glob(PREFIX[name] + "*.json"))
            if not p.stem.endswith(("-readings", "-reviewed", "-host"))
        ]
        if not paths:
            if eligible(original.values(), plan["threshold_hz"]):
                raise ValueError("Missing repeat scorecard")
            continue
        opts, stamp, repeats = combine(paths)
        if opts != baseline:
            raise ValueError("Settings differ from the original panel")
        sources.update(stamp)
        pairs.extend(dict(panel=name, **row) for row in match(original, repeats, plan["threshold_hz"]))
    complete = [row for row in pairs if row["repeat_status"] == "recorded"]
    summary = dict(selected=len(pairs), completed=len(complete))
    if complete:
        for prefix in ("", "repeat_"):
            summary[prefix + "mean_accuracy_pct"] = round(
                fmean(r[prefix + "accuracy_pct"] for r in complete), 5
            )
            summary[prefix + "median_rate_hz"] = round(median(r[prefix + "rate_hz"] for r in complete), 3)
    return dict(plan_sha256=digest(PLAN), sources=sources, summary=summary, charts=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("data", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("--work", type=Path, default=Path("build/load-study"))
    p.add_argument("--port", type=int, default=5588)
    p.add_argument("--apk", type=Path)
    p = commands.add_parser("compare")
    p.add_argument("--directory", type=Path, default=VAL)
    p.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    if opt.command == "run":
        run(opt)
    else:
        result = compare(opt.directory)
        save_json(opt.out, result)
        print(result["summary"])
