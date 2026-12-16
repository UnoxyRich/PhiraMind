"""Freeze or reproduce the full reserved test run. This is outside the player process."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

from phiramind.android import APP, VERSION, adb, find_server
from phiramind.body import MODEL as HAND_MODEL
from phiramind.chords import MODEL as CHORD_MODEL
from phiramind.motion import manifest
from phiramind.play import DEFAULT_MODEL, DEFAULT_TIMING, FIXED, LEARNED

from .benchmark import benchmark, save_json, tasks
from .demo import SERVER_SHA
from .menus import verify_device
from .offline_device import SHA, URL
from .results import digest, load

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "experiments/manifest.jsonl"
PROTOCOL = ROOT / "experiments/holdout/protocol.json"
RUNTIME = (
    "__init__",
    "anatomical",
    "android",
    "body",
    "chords",
    "controller",
    "dispatch",
    "frame_log",
    "hands",
    "play",
    "screen",
    "spec",
    "timing",
    "vision",
)
LAUNCHER = ("benchmark", "menus", "protocol", "offline_device")


def design(shards=2, learned=DEFAULT_TIMING is not None, threshold=None):
    rows = manifest(LOCK, "test")
    if not 1 <= shards <= len(rows):
        raise ValueError("Invalid number of shards")
    tuning = LEARNED if learned else FIXED
    if threshold is not None:
        tuning = replace(tuning, threshold=threshold)
    q = DEFAULT_MODEL.with_name("timing.npz")
    settings = dict(
        split="test",
        shards=shards,
        model=digest(DEFAULT_MODEL),
        hand=digest(HAND_MODEL) if tuning.anatomical else None,
        timing=digest(q) if learned else None,
        chords=digest(CHORD_MODEL) if tuning.merge_flicks else None,
        threshold=tuning.threshold,
        lead_ms=round(1000 * tuning.lead, 6),
        repeat_ms=round(1000 * tuning.refractory, 6),
        q_margin=tuning.q_margin,
        confirm_holds=tuning.confirm_holds,
        fingers=tuning.fingers,
        reach_limit=tuning.reach_limit,
        hands=tuning.hands,
        anticipate=tuning.anticipate,
        smooth_landings=tuning.smooth_landings,
        linked_fingers=tuning.linked_fingers,
        anatomical=tuning.anatomical,
        timing_history=tuning.timing_history,
        width_mm=tuning.width_mm,
        drag_confidence=tuning.drag_confidence,
        merge_flicks=tuning.merge_flicks,
    )
    schedule = [
        dict(shard=i, ids=[r["id"] for r in tasks(rows, None, i, shards)]) for i in range(1, shards + 1)
    ]
    return dict(
        schema=1,
        rules=[
            "All charts in the locked test split, one play per chart in offline Guest mode.",
            "Game accuracy averaged equally over completed charts is the primary metric.",
            "Report coverage and failures, pooled judgments, per-chart scores, and contact statistics.",
            "No retry of a started trial. Retain evidence of any interruption.",
            "Check result screens against chart totals and the score formula. Mark manual readings.",
            "No chart, audio, or teacher input to the player. No tuning on test results.",
        ],
        platform=dict(
            game_url=URL,
            apk_sha256=SHA,
            android="15",
            size=[960, 540],
            scrcpy=VERSION,
            server_sha256=SERVER_SHA,
        ),
        manifest_sha256=digest(LOCK),
        reader_sha256=digest(ROOT / "experiments/reader.npz"),
        runtime_sha256={f"{name}.py": digest(ROOT / "phiramind" / (name + ".py")) for name in RUNTIME},
        launcher_sha256={f"{name}.py": digest(ROOT / "scripts" / (name + ".py")) for name in LAUNCHER},
        settings=settings,
        tuning=asdict(tuning),
        shards=schedule,
        expected_charts=len(rows),
        expected_notes=sum(r["notes"] for r in rows),
    )


def check_device(serial):
    verify_device(serial)
    path = adb(serial, "shell", "pm", "path", APP).removeprefix("package:")
    if not re.fullmatch(r"/data/app/[A-Za-z0-9._~+/=-]+/base\.apk", path):
        raise ValueError("Expected a standard Android APK")
    if adb(serial, "shell", "sha256sum", path).split()[0] != SHA:
        raise ValueError("Phira release checksum mismatch")
    if adb(serial, "shell", "getprop", "ro.build.version.release") != "15":
        raise ValueError("Expected Android 15")
    if adb(serial, "shell", "wm", "size").splitlines() != ["Physical size: 540x960"]:
        raise ValueError("Expected the standard 960 by 540 guest without an override")
    if digest(find_server()) != SERVER_SHA:
        raise ValueError("Unexpected scrcpy server binary")


def verify_report(plan, report, *, complete=True):
    for field in ("manifest_sha256", "reader_sha256", "settings", "shards"):
        if plan[field] != report[field]:
            raise ValueError(f"Scorecard differs from locked {field}")
    ids = sorted(i for s in plan["shards"] for i in s["ids"])
    if [c["id"] for c in report["charts"]] != ids:
        raise ValueError("Chart schedule mismatch")
    if complete and any(
        c["status"] in ("review", "started", "opening", "pending") for c in report["charts"]
    ):
        raise ValueError("Unresolved result or outstanding chart")


def check_lock(plan):
    """Each song uses a fresh Python process, which might load changed files."""
    cfg = plan["settings"]
    if plan != design(cfg["shards"], cfg["timing"] is not None, cfg["threshold"]):
        raise ValueError("Protocol and current model, code or data do not agree")


def run(plan, serial, shard, data, out):
    cfg = plan["settings"]
    check_lock(plan)
    if not 1 <= shard <= cfg["shards"]:
        raise ValueError("Invalid shard")
    check_device(serial)
    opts = dict(cfg, root=data, out=out, serial=serial, manifest=LOCK, ids=None, shard=shard, details=True)
    opts["model"] = DEFAULT_MODEL
    opts["timing"] = DEFAULT_MODEL.with_name("timing.npz") if cfg["timing"] else None
    opts["before_trial"] = lambda: check_lock(plan)
    benchmark(argparse.Namespace(**opts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    commands = parser.add_subparsers(required=True, dest="command")
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--shards", type=int, default=2)
    freeze.add_argument(
        "--learned", action=argparse.BooleanOptionalAction, default=DEFAULT_TIMING is not None
    )
    freeze.add_argument("--threshold", type=float)
    play = commands.add_parser("run")
    play.add_argument("data", type=Path)
    play.add_argument("out", type=Path)
    play.add_argument("--serial", required=True)
    play.add_argument("--shard", required=True, type=int)
    compare = commands.add_parser("verify")
    compare.add_argument("report", type=Path)
    compare.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        if args.protocol.exists():
            raise FileExistsError("Choose a new protocol path to keep the published schedule intact")
        plan = design(args.shards, args.learned, args.threshold)
        args.protocol.parent.mkdir(exist_ok=True, parents=True)
        save_json(args.protocol, plan)
        print(args.protocol, digest(args.protocol))
    elif args.command == "run":
        run(load(args.protocol), args.serial, args.shard, args.data, args.out)
    else:
        report = load(args.report)
        verify_report(load(args.protocol), report, complete=not args.partial)
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
