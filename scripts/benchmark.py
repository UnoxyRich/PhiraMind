"""Play isolated, offline full-song trials in a managed 960×540 Android emulator.

The launcher verifies and opens the local archive. It then starts a separate
player process with only device, policy and logging options. A partial run is
recorded as such and never silently retried.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from phiramind.body import MODEL as HAND_MODEL
from phiramind.chords import MODEL as CHORD_MODEL
from phiramind.collect import verify_package
from phiramind.kinematics import measure
from phiramind.motion import manifest
from phiramind.play import (
    DEFAULT_DURATION,
    DEFAULT_TIMING,
    DEFAULTS,
    FIXED,
    LEARNED,
    add_policy_options,
    policy_args,
)

from .menus import Menus, verify_device


def stamp():
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def tasks(rows, ids, shard, shards):
    if not 1 <= shard <= shards:
        raise ValueError("Shard numbers start at one")
    table = {r["id"]: r for r in rows}
    if ids:
        if len(set(ids)) != len(ids) or not set(ids).issubset(table):
            raise ValueError("Every requested ID must be distinct and in the requested split")
        rows = [table[i] for i in ids]
    groups = [[] for _ in range(shards)]
    loads = [0.0] * shards
    for row in sorted(rows, key=lambda r: (-r["duration"], r["id"])):
        target = min(range(shards), key=loads.__getitem__)
        groups[target].append(row)
        loads[target] += row["duration"] + 20
    return sorted(groups[shard - 1], key=lambda r: r["id"])


def verify_player(cfg, play):
    if not play["touch"] or not play["record"] or play["start"] != "play":
        raise ValueError("Expected recorded touch play")
    if cfg["model"] != play["model_sha256"] or cfg["timing"] != play.get("timing_sha256"):
        raise ValueError("Player weights differ from the schedule")
    if cfg.get("anatomical") and (not cfg.get("hand") or cfg["hand"] != play.get("hand_sha256")):
        raise ValueError("Articulated hand solver differs from the schedule")
    if cfg.get("chords") != play.get("chords_sha256") or bool(cfg.get("chords")) != cfg.get(
        "merge_flicks", False
    ):
        raise ValueError("Overlap classifier differs from the schedule")
    for key, default in (
        ("confirm_holds", False),
        ("reach_limit", 0),
        ("hands", False),
        ("anticipate", False),
        ("smooth_landings", False),
        ("linked_fingers", False),
        ("anatomical", False),
        ("timing_history", False),
        ("width_mm", 210.0),
        ("drag_confidence", 0),
        ("merge_flicks", False),
        ("fingers", 6),
        ("threshold", 0.48),
        ("lead_ms", 45),
        ("repeat_ms", 79),
        ("q_margin", 0),
    ):
        if cfg.get(key, default) != play.get(key, default):
            raise ValueError(f"Player setting does not match schedule: {key}")


def play_command(
    serial,
    out,
    model,
    *,
    timing=DEFAULT_TIMING,
    threshold=None,
    lead=1000 * DEFAULTS.lead,
    repeat=None,
    margin=None,
    details=False,
    start="play",
    confirm_holds=DEFAULTS.confirm_holds,
    fingers=DEFAULTS.fingers,
    reach_limit=DEFAULTS.reach_limit,
    hands=DEFAULTS.hands,
    anticipate=DEFAULTS.anticipate,
    smooth_landings=DEFAULTS.smooth_landings,
    linked_fingers=DEFAULTS.linked_fingers,
    anatomical=DEFAULTS.anatomical,
    timing_history=DEFAULTS.timing_history,
    width_mm=DEFAULTS.width_mm,
    drag_confidence=DEFAULTS.drag_confidence,
    merge_flicks=DEFAULTS.merge_flicks,
):
    profile = LEARNED if timing else FIXED
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "phiramind.play",
        "--serial",
        serial,
        "--out",
        str(out),
        "--model",
        str(model),
        "--start",
        start,
        "--record",
        "--touch",
        "--duration",
        str(DEFAULT_DURATION),
        "--threshold",
        str(profile.threshold if threshold is None else threshold),
        "--lead-ms",
        str(lead),
        "--repeat-ms",
        str(1000 * profile.refractory if repeat is None else repeat),
        "--q-margin",
        str(profile.q_margin if margin is None else margin),
        "--fingers",
        str(fingers),
        "--reach-limit",
        str(reach_limit),
        "--hands" if hands else "--no-hands",
        "--anticipate" if anticipate else "--no-anticipate",
        "--smooth-landings" if smooth_landings else "--no-smooth-landings",
        "--linked-fingers" if linked_fingers else "--no-linked-fingers",
        "--anatomical" if anatomical and hands else "--no-anatomical",
        "--timing-history" if timing_history else "--no-timing-history",
        "--width-mm",
        str(width_mm),
        "--drag-confidence",
        str(drag_confidence),
        "--merge-flicks" if merge_flicks else "--no-merge-flicks",
    ]
    if timing:
        cmd += ["--timing", str(timing)]
    else:
        cmd.append("--fixed")
    if details:
        cmd += ["--details"]
    cmd.append("--confirm-holds" if confirm_holds else "--no-confirm-holds")
    return cmd


def trial(device, row, args, first):
    path = args.root / "packages" / f"{row['id']}.pez"
    verify_package(path, row)
    dest = args.out / str(row["id"])
    state = dest / "trial.json"
    if state.exists():
        prev = json.loads(state.read_text())
        print("Retaining", row["id"], prev["status"], flush=True)
        return prev
    dest.mkdir(exist_ok=False, parents=True)
    result = dict(id=row["id"], split=row["split"], started=stamp(), status="opening")
    save_json(state, result)
    try:
        song = device.load(path, check_offline=first)
        Image.fromarray(song[:, :, ::-1]).save(dest / "entry.png")
        result["status"] = "started"
        save_json(state, result)
        cmd = play_command(
            args.serial,
            dest / "play",
            args.model,
            timing=args.timing,
            threshold=args.threshold,
            lead=args.lead_ms,
            repeat=args.repeat_ms,
            margin=args.q_margin,
            details=args.details,
            confirm_holds=args.confirm_holds,
            fingers=args.fingers,
            reach_limit=args.reach_limit,
            hands=args.hands,
            anticipate=args.anticipate,
            smooth_landings=args.smooth_landings,
            linked_fingers=args.linked_fingers,
            anatomical=args.anatomical,
            timing_history=args.timing_history,
            width_mm=args.width_mm,
            drag_confidence=args.drag_confidence,
            merge_flicks=args.merge_flicks,
        )
        verify_device(args.serial)
        with (dest / "play.log").open("w") as log:
            subprocess.run(
                cmd, check=True, timeout=DEFAULT_DURATION + 30, stdout=log, stderr=subprocess.STDOUT
            )
        result["performance"] = json.loads((dest / "play/summary.json").read_text())
        result["movement"] = measure(dest / "play/trace.jsonl")
        image = device.settled_result()
        Image.fromarray(image[:, :, ::-1]).save(dest / "result.png")
        result["screenshot_sha256"] = hashlib.sha256((dest / "result.png").read_bytes()).hexdigest()
        result["status"] = "recorded"
    except Exception as exc:
        result["status"] = "failed_" + result["status"]
        result["reason"] = f"{type(exc).__name__}: {exc}"
        try:
            Image.fromarray(device.snapshot()[:, :, ::-1]).save(dest / "interruption.png")
        except Exception as capture_exc:
            result["capture_error"] = type(capture_exc).__name__
    result["finished"] = stamp()
    save_json(state, result)
    return result


def benchmark(args):
    entries = tasks(manifest(args.manifest, args.split), args.ids, args.shard, args.shards)
    if not entries:
        raise ValueError("No charts to run")
    args.out.mkdir(exist_ok=True, parents=True)
    config = dict(
        split=args.split,
        ids=[r["id"] for r in entries],
        shard=args.shard,
        shards=args.shards,
        model=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        hand=hashlib.sha256(HAND_MODEL.read_bytes()).hexdigest() if args.anatomical else None,
        timing=hashlib.sha256(args.timing.read_bytes()).hexdigest() if args.timing else None,
        chords=hashlib.sha256(CHORD_MODEL.read_bytes()).hexdigest() if args.merge_flicks else None,
        threshold=args.threshold,
        lead_ms=args.lead_ms,
        repeat_ms=args.repeat_ms,
        q_margin=args.q_margin,
        confirm_holds=args.confirm_holds,
        fingers=args.fingers,
        reach_limit=args.reach_limit,
        hands=args.hands,
        anticipate=args.anticipate,
        smooth_landings=args.smooth_landings,
        linked_fingers=args.linked_fingers,
        anatomical=args.anatomical,
        timing_history=args.timing_history,
        width_mm=args.width_mm,
        drag_confidence=args.drag_confidence,
        merge_flicks=args.merge_flicks,
    )
    lock = args.out / f"shard-{args.shard}.json"
    if lock.exists() and json.loads(lock.read_text()) != config:
        raise ValueError("Output belongs to a different benchmark configuration")
    save_json(lock, config)
    device = Menus(args.serial)
    errors = 0
    first = True
    for index, row in enumerate(entries, 1):
        if (args.out / "STOP").exists():
            break
        print(stamp(), index, "/", len(entries), row["id"], row["name"][:60], flush=True)
        previous = (args.out / str(row["id"]) / "trial.json").exists()
        if not previous and getattr(args, "before_trial", None):
            args.before_trial()
        outcome = trial(device, row, args, first)
        if outcome["status"] == "recorded":
            verify_player(config, json.loads((args.out / str(row["id"]) / "play/config.json").read_text()))
        if previous:
            continue
        print(stamp(), row["id"], outcome["status"], outcome.get("reason", ""), flush=True)
        if outcome["status"] != "recorded":
            errors += 1
            if errors >= 2:
                raise RuntimeError("Check the guest device before proceeding after consecutive failures")
            device.restart_app()
            first = True
        else:
            errors = 0
            first = False


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--serial", required=True)
    p.add_argument("--manifest", type=Path, default=Path("experiments/manifest.jsonl"))
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--shard", type=int, default=1)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--details", action="store_true")
    add_policy_options(p)
    benchmark(policy_args(p))
