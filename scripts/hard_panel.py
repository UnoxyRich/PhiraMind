"""Lock, capture and score the >=16 numeric difficulty slice of the published corpus.

The caller imports the selected chart through the offline menu. Only the video
stream goes to the player. Selection, labels and scoring stay in this process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

from phiramind.body import MODEL as HAND
from phiramind.motion import manifest
from phiramind.play import add_policy_options, policy_args

from .benchmark import benchmark, save_json
from .demo import offline_shelf
from .menus import Menus
from .offline_device import APK, SHA, launch
from .protocol import LOCK, ROOT
from .results import digest, load, scorecard, tally

PLAN = ROOT / "experiments/hard16/plan.json"
SPLITS = ("train", "val", "test")
PROTECTED = {
    "hands": True,
    "anatomical": True,
    "fingers": 8,
    "width_mm": 210.0,
    "reach_limit": 3.8,
    "linked_fingers": True,
    "anticipate": True,
    "smooth_landings": True,
}


def hard_rows(rows):
    """Keep the original group assignments even for arrangements of the same music."""
    selected = []
    seen = set()
    splits = {}
    for row in rows:
        key, group, split = row["id"], row["group"], row["split"]
        if key in seen or split not in SPLITS:
            raise ValueError("Duplicate chart or unknown split")
        seen.add(key)
        if splits.setdefault(group, split) != split:
            raise ValueError("Song group spans multiple splits")
        if row["difficulty"] >= 16:
            selected.append(row)
    return selected


def subset(manifest_path=LOCK):
    hard_rows(manifest(manifest_path))
    return b"".join(
        line
        for line in manifest_path.read_bytes().splitlines(keepends=True)
        if json.loads(line)["difficulty"] >= 16
    )


def design():
    dataset = subset()
    rows = [json.loads(line) for line in dataset.splitlines()]
    partitions = {}
    for split in SPLITS:
        section = [r for r in rows if r["split"] == split]
        partitions[split] = dict(
            ids=sorted(r["id"] for r in section),
            charts=len(section),
            groups=len({r["group"] for r in section}),
            notes=sum(r["notes"] for r in section),
            level16=sum(16 <= r["difficulty"] < 17 for r in section),
            level17_plus=sum(r["difficulty"] >= 17 for r in section),
        )
    return dict(
        schema=1,
        parent_sha256=digest(LOCK),
        manifest_sha256=hashlib.sha256(dataset).hexdigest(),
        profile=PROTECTED,
        hand_sha256=digest(HAND),
        apk_sha256=SHA,
        rules=[
            "Include every numeric difficulty >=16 in the published manifest and retain its group split.",
            "Only train supplies updates. Choose checkpoints and settings on val. Freeze before test.",
            "Test is a previously benchmarked reserved slice. One offline guest attempt per chart and policy.",
            "Keep every failed or unreadable trial in the denominator for coverage. No best-of retries.",
            "Report equal-chart mean and pooled Phira accuracy, coverage and count >=99% in both bands.",
            "A mean target pass requires full coverage and an unrounded equal-chart mean >=99%.",
            "Also report whether every chart reaches 99%.",
            "Only screen pixels and capture timestamps may enter the controller.",
        ],
        partitions=partitions,
    )


def verified_plan():
    plan = load(PLAN)
    if plan != design():
        raise ValueError("Manifest, hand model or panel differs from the recorded plan")
    return plan


def check_profile(settings):
    if any(settings.get(k) != v for k, v in PROTECTED.items()):
        raise ValueError("Use the original physical eight-finger profile on the 210 mm field")


def capture(args):
    plan = verified_plan()
    check_profile(vars(args))
    args.manifest = LOCK
    args.details = True
    args.ids = plan["partitions"][args.split]["ids"]
    if args.split == "test" and args.shards != 1:
        raise ValueError("Use a single isolated device for the reserved comparison")
    if not 1 <= args.shard <= args.shards <= len(args.ids):
        raise ValueError("Invalid panel shard")
    with launch(args.work, args.port, args.apk or args.work / APK, True) as serial:
        args.serial = serial
        time.sleep(2)
        menus = Menus(serial)
        menus.wait("home", timeout=28)
        offline_shelf(menus)
        benchmark(args)


def statistics(rows):
    summary = tally(rows)
    complete = summary["scheduled"] == summary["completed"] and bool(rows)
    # Test the exact counts, including borderline cases that round up in the game's UI.
    acc = [
        (100 * r["game"]["perfect"] + 65 * r["game"]["good"]) / r["game"]["notes"]
        for r in rows
        if r["status"] == "recorded"
    ]
    summary["accuracy_at_least_99"] = sum(a >= 99 for a in acc)
    summary["mean_target_met"] = complete and sum(acc) >= 99 * len(rows)
    summary["each_target_met"] = complete and all(a >= 99 for a in acc)
    return summary


def report(directory, reviewed=None):
    plan = verified_plan()
    with tempfile.TemporaryDirectory() as folder:
        lock = Path(folder) / "hard.jsonl"
        lock.write_bytes(subset())
        result = scorecard(directory, lock, ROOT / "experiments/reader.npz", reviewed, audit=True)
    settings = result["settings"]
    check_profile(settings)
    if settings.get("hand") != plan["hand_sha256"]:
        raise ValueError("Solver hash mismatch")
    expected = plan["partitions"][settings["split"]]["ids"]
    if sorted(r["id"] for r in result["charts"]) != expected:
        raise ValueError("Scheduled trials must cover the complete split")
    records = {r["id"]: r for r in manifest(LOCK)}
    for row in result["charts"]:
        ref = records[row["id"]]
        row.update({key: ref[key] for key in ("level", "name", "difficulty")})
    rows = result["charts"]
    result["summary"] = statistics(rows)
    result["bands"] = {
        "16": statistics([r for r in rows if r["difficulty"] < 17]),
        "17+": statistics([r for r in rows if r["difficulty"] >= 17]),
    }
    result["plan_sha256"] = digest(PLAN)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("manifest")
    export.add_argument("out", type=Path)
    scoring = sub.add_parser("score")
    scoring.add_argument("directory", type=Path)
    scoring.add_argument("out", type=Path)
    scoring.add_argument("--reviewed", type=Path)
    play = sub.add_parser("capture")
    play.add_argument("root", type=Path)
    play.add_argument("out", type=Path)
    play.add_argument("--work", type=Path, default=Path("build/hard"))
    play.add_argument("--port", type=int, default=5592)
    play.add_argument("--apk", type=Path)
    play.add_argument("--split", choices=SPLITS, required=True)
    play.add_argument("--shard", type=int, default=1)
    play.add_argument("--shards", type=int, default=1)
    add_policy_options(play)
    args = parser.parse_args()
    if args.command == "capture":
        capture(policy_args(parser))
    elif args.command == "manifest":
        verified_plan()
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_bytes(subset())
    else:
        result = report(args.directory, args.reviewed)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        save_json(args.out, result)
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
