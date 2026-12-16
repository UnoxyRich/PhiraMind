"""Audit full hand trajectories, finger recovery and the pixels written to Android."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from phiramind.android import Phase, Touch
from phiramind.body import CYCLE, RADII, Body, travel_time
from phiramind.hands import flight_time, label, separation

from .contact_log import ACTION, POSE, SEND, check_sent
from .pixel_check import read_bundle, viewport


def pixels(body, f, view):
    a = view.contact(Touch(Phase.DOWN, f, *body.tip(f)))
    return round(a.x * (view.width - 1)), round(a.y * (view.height - 1))


def audit(tape, actions, sent, view, width, fingers):
    """One pose per observation. No resampling or use of future gestures."""
    check_sent(actions, sent, view)
    if len(tape) % POSE.size or not tape:
        raise ValueError("Invalid articulated trajectory")
    by_frame = defaultdict(list)
    for (at, bits, _, _), msg in zip(ACTION.iter_unpack(actions), SEND.iter_unpack(sent), strict=True):
        f = (bits >> 2) & 15
        if f >= min(fingers, 8):
            raise ValueError("Unassigned finger touched the screen")
        phase = bits & 3
        by_frame[at].append((Phase.DOWN if phase == 3 else Phase(phase), f, *msg))

    b = Body(width)
    previous_state = previous_at = previous_send = sent_pose = None
    active = {}
    starts, lifts, pressed, rises = {}, {}, {}, {}
    stats = defaultdict(int)
    fastest = fastest_wrist = max_error = 0
    min_gap = math.inf
    peak = onsets = 0
    closest = None
    minimum_lift = minimum_cycle = minimum_dwell = math.inf
    for at, *pose in POSE.iter_unpack(tape):
        if previous_at is not None and at <= previous_at:
            raise ValueError("Unordered hand positions")
        b.pose[:] = pose
        gap = b.check()
        if gap < min_gap:
            min_gap = gap
            closest = [label(int(f)) for f in b.metrics[2:4]]
        state = b.motion_state()
        if previous_state is not None:
            dt = (at - previous_at) / 1e6
            if travel_time(previous_state, state) > dt + 1e-6:
                raise ValueError(f"Hand moved faster than allowed at {at}")
            fastest = max(fastest, float(np.linalg.norm(state[2] - previous_state[2], axis=1).max()) / dt)
            fastest_wrist = max(
                fastest_wrist, float(np.linalg.norm(state[1] - previous_state[1], axis=1).max()) / dt
            )
        previous_at, previous_state = at, state

        batch = by_frame.pop(at, [])
        if batch:
            first = batch[0][2]
            if sent_pose is not None and travel_time(sent_pose, state) > (first - previous_send + 1) / 1e6:
                raise ValueError("Whole-hand speed exceeded on the socket clock")
            sent_pose, previous_send = state, first
        for phase, f, stamp, x, y in batch:
            if pixels(b, f, view) != (x, y) or abs(b.pads[f, 2] - RADII[f // 2]) > 1e-5:
                raise ValueError(f"Unreached touch at {at} on finger {f}")
            pt = ((x - view.left) / (view.width - 2 * view.left - 1), y / (view.height - 1))
            max_error = max(max_error, separation(*b.tip(f), *pt, width))
            if phase == Phase.DOWN:
                if f in active:
                    raise ValueError("Duplicate press")
                if f in starts:
                    delta = stamp - starts[f]
                    minimum_cycle = min(minimum_cycle, delta)
                    minimum_lift = min(minimum_lift, rises[f])
                    if delta + 1 < CYCLE[f // 2] * 1e6 or rises[f] < 2.35 - 1e-6:
                        raise ValueError("Finger repeated without recovering")
                    up, u, v = lifts[f]
                    if stamp - up + 1 < flight_time(separation(*pt, u, v, width)) * 1e6:
                        raise ValueError("Finger could not finish the reach")
                active[f] = pt
                pressed[f] = stamp
                starts[f] = stamp
                stats[label(f)] += 1
                peak = max(peak, len(active))
                onsets += 1
            elif f not in active:
                raise ValueError("Action without active fingertip")
            elif phase == Phase.UP:
                dwell = stamp - starts[f]
                if dwell < 34000 or pt != active[f]:
                    raise ValueError("Incomplete contact or displaced release")
                minimum_dwell = min(minimum_dwell, dwell)
                del active[f]
                lifts[f] = (stamp, *pt)
                rises[f] = 0
            else:
                distance = separation(*active[f], *pt, width)
                if distance > (stamp - pressed[f] + 1) * min(3.6 * width, 850) / 1e6:
                    raise ValueError("Slide too fast for real dispatch")
                pressed[f] = stamp
                active[f] = pt
        for f in range(8):
            height = b.pads[f, 2] - RADII[f // 2]
            if f in active:
                x, y = pixels(b, f, view)
                actual = ((x - view.left) / (view.width - 2 * view.left - 1), y / (view.height - 1))
                if abs(height) > 1e-5 or active[f] != actual:
                    raise ValueError("A planted pad drifted away from its last packet")
            elif f in lifts:
                rises[f] = max(rises[f], float(height))
    if active or by_frame:
        raise ValueError("Missing release or packet without a recorded pose")

    def number(x, scale=1):
        return round(x * scale, 5) if math.isfinite(x) else None

    return dict(
        poses=len(tape) // POSE.size,
        packets=len(actions) // ACTION.size,
        presses=onsets,
        per_finger=dict(sorted(stats.items())),
        peak_contacts=peak,
        minimum_clearance_mm=number(min_gap),
        closest_pair=closest,
        max_rounding_mm=number(max_error),
        peak_tip_mm_s=number(fastest),
        peak_wrist_mm_s=number(fastest_wrist),
        minimum_cycle_ms=number(minimum_cycle, 0.001),
        minimum_dwell_ms=number(minimum_dwell, 0.001),
        minimum_repeat_lift_mm=number(minimum_lift),
    )


def bundle(folder):
    doc = read_bundle(folder)
    t = doc["tuning"]
    if not t.get("anatomical"):
        raise ValueError("Choose a recorded physical-hand performance")
    result = audit(
        (folder / "hands.pose").read_bytes(),
        (folder / "touch.bin").read_bytes(),
        (folder / "touch.sent").read_bytes(),
        viewport(doc["item"]),
        t["width_mm"],
        t["fingers"],
    )
    if result["poses"] < doc["item"]["controller_frames"]:
        raise ValueError("Missing controller poses")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="+", type=Path)
    args = p.parse_args()
    for folder in args.folder:
        print(folder.name, json.dumps(bundle(folder), ensure_ascii=False))
