"""Choose real Android experience only from song groups already assigned to training."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from phiramind.motion import manifest
from phiramind.play import DEFAULT_MODEL, FITTED_TIMING

from .benchmark import benchmark, save_json, tasks
from .protocol import LOCK, check_device
from .results import digest, load

PLAN = LOCK.parent / "experience" / "plan.json"


def select(rows, per_bin=18):
    """Stratify short songs by playfield motion and note rate, one per group."""
    pools = [[] for _ in range(4)]
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Only training charts can contribute experience")
        if not 40 <= row["duration"] <= 135 or row["notes"] < 150:
            continue
        index = 2 * (row["flat"] < 0.75) + (row["notes"] / row["duration"] > 5.4)
        pools[index].append(row)

    def key(row):
        return hashlib.sha256(f"capture-v1-{row['id']}".encode()).digest()

    groups, picked = set(), []
    for pool in sorted(pools, key=len):
        n = 0
        for row in sorted(pool, key=key):
            if row["group"] in groups:
                continue
            picked.append(row)
            groups.add(row["group"])
            n += 1
            if n == per_bin:
                break
        if n != per_bin:
            raise ValueError("Insufficient distinct training groups in one of the strata")
    return sorted(picked, key=lambda r: r["id"])


def design(shards=4):
    rows = select(manifest(LOCK, "train"))
    return dict(
        manifest_sha256=digest(LOCK),
        vision=digest(DEFAULT_MODEL),
        timing=digest(FITTED_TIMING),
        settings=dict(
            threshold=0.30,
            lead_ms=45.0,
            repeat_ms=65.0,
            q_margin=-0.025,
            confirm_holds=True,
            fingers=8,
            reach_limit=3.8,
            drag_confidence=0.77,
            merge_flicks=True,
        ),
        ids=[r["id"] for r in rows],
        expected_notes=sum(r["notes"] for r in rows),
        shards=[
            dict(shard=i, ids=[r["id"] for r in tasks(rows, None, i, shards)]) for i in range(1, shards + 1)
        ],
    )


def capture(plan, serial, shard, data, destination, model, timing):
    if (
        plan["manifest_sha256"] != digest(LOCK)
        or plan["vision"] != digest(model)
        or plan["timing"] != digest(timing)
    ):
        raise ValueError("Capture manifest or weights do not match the training plan")
    rows = select(manifest(LOCK, "train"))
    shards = len(plan["shards"])
    if plan["ids"] != [r["id"] for r in rows] or not 1 <= shard <= shards:
        raise ValueError("Training IDs or shard differ from the plan")
    expected = [r["id"] for r in tasks(rows, None, shard, shards)]
    if plan["shards"][shard - 1] != dict(shard=shard, ids=expected):
        raise ValueError("Mismatched capture schedule")
    check_device(serial)
    opts = argparse.Namespace(
        **plan["settings"],
        hands=False,
        width_mm=210.0,
        split="train",
        root=data,
        out=destination,
        serial=serial,
        manifest=LOCK,
        ids=plan["ids"],
        shard=shard,
        shards=shards,
        details=True,
        model=model,
        timing=timing,
    )
    benchmark(opts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=PLAN)
    commands = p.add_subparsers(required=True, dest="command")
    commands.add_parser("design")
    play = commands.add_parser("run")
    play.add_argument("data", type=Path)
    play.add_argument("destination", type=Path)
    play.add_argument("--serial", required=True)
    play.add_argument("--shard", required=True, type=int)
    play.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    play.add_argument("--timing", type=Path, default=FITTED_TIMING)
    args = p.parse_args()
    if args.command == "design":
        if args.plan.exists():
            raise FileExistsError(args.plan)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.plan, design())
    else:
        capture(
            load(args.plan), args.serial, args.shard, args.data, args.destination, args.model, args.timing
        )
