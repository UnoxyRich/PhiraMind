"""Replay saved visual predictions through a hand planner without connecting to Android.

This isolates changes in motion on identical observations. Only an actual new
game can measure score because the recorded frames reflect previous actions.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from pathlib import Path
from time import perf_counter

from phiramind.controller import Controller, Tuning
from phiramind.timing import Timing
from phiramind.vision import Intent

from .benchmark import save_json
from .hand_audit import Audit, stats
from .results import digest, load


def simulate(controller, rows, *, exact=False):
    last = None
    for row in rows:
        last = row
        t = row["pts"]
        intents = [Intent(*o) for o in row.get("intents", ())]
        start = perf_counter()
        if row.get("cleanup"):
            events = controller.reset(t)
        else:
            events = controller.update(t, intents, overlaps=row.get("overlaps", ()))
        elapsed = 1000 * (perf_counter() - start)
        next_events = [list(astuple(e)) for e in events]
        if exact and next_events != row["events"]:
            raise ValueError(f"Action differs at frame {row['seq']}")
        yield dict(
            seq=row["seq"],
            pts=t,
            ms=elapsed,
            events=next_events,
            gestures=list(controller.debug),
            hold_flicks=[f for f, c in controller.active.items() if c.start == t and c.sweep],
        )

    if last is not None and controller.active:
        if exact:
            raise ValueError("Missing cleanup")
        # The original run wrote a cleanup row only when it had contacts
        # at shutdown. A different fingering can still have pending lifts.
        events = controller.reset(last["pts"])
        yield dict(
            pts=last["pts"],
            seq=last["seq"],
            events=[list(astuple(e)) for e in events],
            ms=0.0,
            gestures=[],
            hold_flicks=[],
            cleanup=True,
        )


def play_one(job):
    src, opt = job
    key = src.parent.name
    meta = load(src)
    if meta["split"] not in ("train", "val"):
        raise ValueError("Only training and validation recordings can be rehearsed")
    if meta["performance"]["playfield_left_px"] != 0:
        raise ValueError("Use a 16:9 capture")
    play = src.parent / "play"
    config = load(play / "config.json")
    if not config["details"]:
        raise ValueError("Record with --details to save the visual predictions")
    tuning = dict(config["tuning"])
    if not opt.exact:
        tuning["hands"] = True
        if opt.anticipate is not None:
            tuning["anticipate"] = opt.anticipate
        if opt.fingers is not None:
            tuning["fingers"] = opt.fingers
        if opt.width_mm:
            tuning["width_mm"] = opt.width_mm
    timing = None
    if config.get("timing_sha256"):
        path = opt.timing or Path(config["timing"])
        if digest(path) != config["timing_sha256"]:
            raise ValueError("Timing weights have changed")
        timing = Timing(path)
    controller = Controller(Tuning(**tuning), timing=timing)
    with (play / "trace.jsonl").open() as source:
        rows = list(simulate(controller, map(json.loads, source), exact=opt.exact))
    record = Audit()
    record.add(rows, controller.cfg.width_mm)
    if opt.traces:
        with (opt.traces / f"{key}.jsonl").open("w") as out:
            for row in rows:
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
    before = meta["performance"]["decisions"]
    count = sum(len(row["gestures"]) for row in rows)
    return dict(
        id=int(key),
        trace_sha256=digest(play / "trace.jsonl"),
        fingers_available=tuning["fingers"],
        playfield_mm=tuning.get("width_mm", 210.0),
        anticipate=tuning.get("anticipate", False),
        original=before,
        decisions=count,
        controller_ms=stats([r["ms"] for r in rows]),
        **record.result(),
    )


def run(opt):
    if opt.exact and any(v is not None for v in (opt.anticipate, opt.fingers, opt.width_mm)):
        raise ValueError("Exact replay must use the original controller settings")
    trials = [
        src
        for root in opt.sources
        for src in sorted(root.glob("*/trial.json"))
        if load(src)["status"] == "recorded" and (not opt.ids or int(src.parent.name) in opt.ids)
    ]
    ids = [int(t.parent.name) for t in trials]
    if not ids or len(ids) != len(set(ids)) or (opt.ids and set(ids) != set(opt.ids)):
        raise ValueError("Missing or duplicate recordings")
    if opt.traces:
        opt.traces.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        output = list(pool.map(play_one, [(trial, opt) for trial in trials]))
    for r in output:
        c = r["counts"]
        print(
            r["id"],
            f"{r['decisions']}/{r['original']} gestures",
            c["presses"],
            "presses",
            r["repeat_alternation_pct"],
            "% alt",
            r["controller_ms"]["p95"],
            "ms p95",
            *(
                c.get(k, 0)
                for k in (
                    "short_flights",
                    "crowded_pairs",
                    "inverted_pairs",
                    "overspan_pairs",
                    "crossed_pairs",
                )
            ),
        )
    if opt.out:
        save_json(opt.out, dict(charts=output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--timing", type=Path)
    p.add_argument("--exact", action="store_true", help="Verify saved actions with the original tuning")
    p.add_argument("--width-mm", type=float)
    p.add_argument("--fingers", type=int, choices=range(1, 11))
    p.add_argument("--anticipate", action=argparse.BooleanOptionalAction)
    p.add_argument("--ids", nargs="+", type=int)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--traces", type=Path)
    p.add_argument("--out", type=Path)
    run(p.parse_args())
