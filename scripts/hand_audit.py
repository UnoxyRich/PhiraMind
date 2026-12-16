"""Audit real DOWN/MOVE/UP sequences against the two-hand posture and timing model."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from phiramind.android import Phase, Touch
from phiramind.dispatch import field_position
from phiramind.hands import PAD, TABLET_MM, flight_time, inversion, label, separation, span, switch_excess
from phiramind.screen import Viewport
from phiramind.spec import ASPECT, DRAG, FLICK, HOLD, TAP

from .benchmark import save_json
from .results import digest, load


def stats(xs):
    if not xs:
        return None
    return dict(
        zip(
            ("min", "p05", "median", "p95", "max"),
            np.percentile(xs, [0, 5, 50, 95, 100]).round(3).tolist(),
            strict=True,
        )
    )


def pass_distance(start, end, other, width):
    """Project a stationary pad center onto a moving segment in physical units."""
    x, y = start
    dx, dy = end[0] - x, (end[1] - y) / ASPECT
    u, v = other[0] - x, (other[1] - y) / ASPECT
    d2 = dx * dx + dy * dy
    frac = max(0, min(1, (u * dx + v * dy) / d2)) if d2 else 0
    return width * math.hypot(u - frac * dx, v - frac * dy)


@dataclass
class Audit:
    counts: Counter = field(default_factory=Counter)
    fingers: Counter = field(default_factory=Counter)
    reaches: list = field(default_factory=list)
    intervals: list = field(default_factory=list)
    taps: list = field(default_factory=list)
    peak_speed: list = field(default_factory=list)
    simultaneous: list = field(default_factory=list)
    cross: list = field(default_factory=list)
    speed: list = field(default_factory=list)
    spans: list = field(default_factory=list)
    passages: list = field(default_factory=list)
    travel: list = field(default_factory=list)

    def add(self, rows, width=TABLET_MM, *, dispatch=None):
        active, lifts = {}, {}
        first_bad = set()
        recent = []
        c = self.counts
        c["songs"] += 1
        last = -float("inf")
        sent = -1
        for row in rows:
            t = row["pts"]
            if t < last:
                raise ValueError("Non-monotonic trace")
            last = t
            decisions = {finger: kind for kind, finger, *_ in row.get("gestures", [])}
            for f, k in decisions.items():
                if k == DRAG:
                    c["drag_targets"] += 1
                    c["continued_drag_targets"] += int(f in active and active[f][4] == DRAG)
                    c["drags_under_holds"] += int(f in active and active[f][4] == HOLD)
            c["combined_flick_holds"] += len(row.get("hold_flicks", []))
            stamps = row.get("sent_us", [])
            if dispatch and len(stamps) != len(row["events"]):
                raise ValueError("Missing send time or duplicate host stamp")
            for index, (phase, f, x, y) in enumerate(row["events"]):
                prior = None
                if dispatch:
                    at = stamps[index]
                    if not isinstance(at, int) or at < 0 or at < sent:
                        raise ValueError("Expected ordered host times in microseconds")
                    sent = at
                    t = at / 1e6
                    x, y = field_position(Touch(phase, f, x, y), dispatch)
                if phase == Phase.DOWN:
                    if f in active:
                        raise ValueError("Press without lift")
                    k = decisions.get(f, TAP)
                    c["presses"] += 1
                    c["index_middle"] += int(f < 4)
                    self.fingers[label(f)] += 1
                    c["left"] += int(f % 2 == 0)
                    c["opposite_half"] += int((x - 0.5) * (-1 if f % 2 == 0 else 1) < -0.025)
                    c["unreachable_hand_switches"] += int(
                        any(
                            switch_excess(f, x, y, g, u, v, t - at, width) > 1e-6
                            for g, (at, u, v) in lifts.items()
                            if g not in active
                        )
                    )
                    if f in lifts:
                        at, u, v = lifts[f]
                        gap = t - at
                        d = separation(x, y, u, v, width)
                        self.reaches.append(d)
                        self.intervals.append(1000 * gap)
                        self.peak_speed.append(1.875 * d / max(gap, 0.000001))
                        c["short_flights"] += int(gap + 0.000001 < flight_time(d))
                        c["lift_under_38ms"] += int(gap < 0.037999)
                    if k == TAP:
                        recent = [a for a in recent if t - a[0] <= 0.157]
                        for at, g, u, v in reversed(recent):
                            if 0.05 <= t - at and separation(x, y, u, v, width) < 13:
                                c["quick_repeats"] += 1
                                c["alternated_repeats"] += int(g != f)
                                c["opposite_hand_repeats"] += int(g % 2 != f % 2)
                                break
                        recent.append((t, f, x, y))
                    if any(mark[4] == HOLD for mark in active.values()):
                        c["other_presses_during_hold"] += 1
                        c["flicks_during_hold"] += int(k == FLICK)
                    active[f] = (t, t, x, y, k)
                elif phase in (Phase.MOVE, Phase.UP) and f in active:
                    down, at, u, v, k = active[f]
                    if phase == Phase.UP:
                        if k == TAP:
                            self.taps.append(1000 * (t - down))
                        lifts[f] = t, x, y
                        del active[f]
                        continue
                    prior = (u, v)
                    step = separation(x, y, u, v, width)
                    self.travel.append(step)
                    self.speed.append(step / max(0.000001, t - at))
                    active[f] = (down, t, x, y, k)
                else:
                    raise ValueError("Unpaired motion")
                for g, (started, _, u, v, _) in active.items():
                    if g == f:
                        continue
                    pair = tuple(sorted([(f, active[f][0]), (g, started)]))
                    d = separation(x, y, u, v, width)
                    # Endpoints alone miss a quick stroke passing over another
                    # pad between samples. Check in touchscreen packet order.
                    if prior is not None:
                        self.passages.append(pass_distance(prior, (x, y), (u, v), width))
                    rev = inversion(f, x, g, u, width)
                    same = f % 2 == g % 2
                    if phase == Phase.DOWN:
                        c["contact_pairs"] += 1
                        self.simultaneous.append(d)
                        if same:
                            self.spans.append(d)
                        else:
                            self.cross.append(max(rev, 0))
                    for key, issue in (
                        ("crowded_pairs", d < PAD - 1e-6),
                        ("overspan_pairs", same and d > span(f, g) + 1e-6),
                        ("inverted_pairs", same and rev > 10),
                        ("crossed_pairs", not same and rev > 14),
                    ):
                        if issue and (key, pair) not in first_bad:
                            first_bad.add((key, pair))
                            c[key] += 1
        if active:
            raise ValueError("Missing lifts")

    def result(self):
        c = self.counts
        issues = (
            "short_flights",
            "unreachable_hand_switches",
            "crowded_pairs",
            "overspan_pairs",
            "inverted_pairs",
            "crossed_pairs",
        )
        return dict(
            checks={name: c[name] for name in issues},
            counts=dict(sorted(c.items())),
            fingers=dict(sorted(self.fingers.items())),
            index_middle_pct=round(100 * c["index_middle"] / max(1, c["presses"]), 3),
            repeat_alternation_pct=round(100 * c["alternated_repeats"] / max(1, c["quick_repeats"]), 3),
            tap_ms=stats(self.taps),
            flight_ms=stats(self.intervals),
            flight_distance_mm=stats(self.reaches),
            estimated_peak_flight_mm_s=stats(self.peak_speed),
            contact_speed_mm_s=stats(self.speed),
            straight_line_reach_total_mm=round(math.fsum(self.reaches), 3),
            on_glass_total_mm=round(math.fsum(self.travel), 3),
            stroke_clearance=dict(
                move_pairs=len(self.passages),
                below_pad_spacing=sum(d < PAD - 1e-6 for d in self.passages),
                center_distance_mm=stats(self.passages),
            ),
            pair_distance_at_press_mm=stats(self.simultaneous),
            same_hand_span_at_press_mm=stats(self.spans),
            cross_at_press_mm=stats(self.cross),
        )


def session(directory):
    """Audit one standalone phone capture using the actual streamed pixel grid."""
    config = load(directory / "config.json")
    stats = load(directory / "summary.json")
    tuning = config["tuning"]
    if not config["touch"] or not tuning["hands"] or "dispatch" not in stats:
        raise ValueError("Use a completed session with --touch and --hands")
    display = Viewport(*stats["stream_size"])
    if stats["playfield_left_px"] != display.left:
        raise ValueError("Recorded viewport differs from the screen size")
    check = Audit()
    trace = directory / "trace.jsonl"
    with trace.open() as rows:
        check.add(map(json.loads, rows), tuning["width_mm"], dispatch=display)
    if check.counts["presses"] != stats["downs"]:
        raise ValueError("Press count differs from recorded session")
    return dict(
        clock="host-send",
        stream_size=stats["stream_size"],
        playfield_left_px=display.left,
        width_mm=tuning["width_mm"],
        fingers=tuning["fingers"],
        sha256=digest(trace),
        summary=check.result(),
    )


def audit(folders, *, dispatch=False):
    agg = Audit()
    records = []
    for root in folders:
        for trial in sorted(root.glob("*/trial.json")):
            row = load(trial)
            if row["status"] != "recorded":
                continue
            ident = int(trial.parent.name)
            play = trial.parent / "play"
            trace = play / "trace.jsonl"
            summary = load(play / "summary.json")
            if summary["playfield_left_px"] != 0 or summary["stream_size"] != [960, 540]:
                raise ValueError("Expected 960 by 540 viewport")
            width = load(play / "config.json")["tuning"].get("width_mm", TABLET_MM)
            one = Audit()
            with trace.open() as source:
                one.add(map(json.loads, source), width, dispatch=Viewport(960, 540) if dispatch else None)
            if one.counts["presses"] != row["performance"]["downs"]:
                raise ValueError("Press count differs")
            for key in vars(agg):
                target = getattr(agg, key)
                if isinstance(target, Counter):
                    target.update(getattr(one, key))
                else:
                    target.extend(getattr(one, key))
            records.append(dict(id=ident, width_mm=width, sha256=digest(trace), **one.result()))
    if not records or len(set(r["id"] for r in records)) != len(records):
        raise ValueError("No recorded trials or duplicate chart")
    return dict(
        clock="host-send" if dispatch else "frame-pts",
        summary=agg.result(),
        charts=sorted(records, key=lambda r: r["id"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument("--session", action="store_true", help="Use host times from one standalone player run")
    p.add_argument(
        "--dispatch", action="store_true", help="Use rounded packet positions and host send times"
    )
    args = p.parse_args()
    if args.session and len(args.sources) != 1:
        p.error("--session requires one player output folder")
    result = session(args.sources[0]) if args.session else audit(args.sources, dispatch=args.dispatch)
    if args.out:
        save_json(args.out, result)
    print(json.dumps(result["summary"], indent=2))
