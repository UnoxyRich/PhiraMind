"""Match the app's MotionEvent history against host contact packets, by pointer lifetime."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from phiramind.android import Phase

from .benchmark import save_json
from .catalog import ROOT
from .demo import SERVER_SHA
from .hand_audit import stats
from .receiver import SOURCE, inputs, profiles
from .results import digest, load

# android.view.MotionEvent, android.view.InputDevice
DOWN, UP, MOVE, POINTER_DOWN, POINTER_UP = 0, 1, 2, 5, 6
TOUCHSCREEN, FINGER = 0x1002, 1


def append(path, xy):
    if not path or path[-1] != xy:
        path.append(xy)


def strokes(schedule, times):
    if (
        len(times) != len(schedule)
        or any(type(t) is not int or t < 0 for t in times)
        or times != sorted(times)
    ):
        raise ValueError("Invalid replay send timestamps")
    active, edges = {}, []
    for (source, touch), sent in zip(schedule, times, strict=True):
        if touch.phase == Phase.DOWN:
            active[touch.finger] = dict(planned=[], received=[], source=source, sent=sent, moves=[])
        item = active[touch.finger]
        point = (round(touch.x * 959), round(touch.y * 539))
        if touch.phase == Phase.MOVE and point != item["planned"][-1]:
            item["moves"].append(point)
        append(item["planned"], point)
        if touch.phase != Phase.MOVE:
            edges.append((touch.phase, touch.finger, item))
        if touch.phase == Phase.UP:
            item["host_ms"] = (sent - item["sent"]) / 1000
            item["source_ms"] = (source - item["source"]) / 1000
            del active[touch.finger]
    if active or not edges:
        raise ValueError("Incomplete host contact stream")
    return edges


def in_order(moves, received, tolerance):
    """Allow extra Android samples but never reuse an earlier position."""
    rest = iter(received[1:])
    return all(any(math.dist(p, q) <= tolerance for q in rest) for p in moves)


def measure(schedule, times, samples):
    expected = strokes(schedule, times)
    active, completed, counts = {}, [], Counter()
    i = peak = 0
    last = high = -1
    previous_move = None
    duplicate_rewinds = []
    for t, action, index, historical, source, *pointers in samples:
        if type(t) is not int or t < 0 or (last == -1 and t != 0):
            raise ValueError("Invalid Android time")
        # A batch can repeat the preceding MOVE with an earlier timestamp.
        # Require identical pointer order, values and index. Keep the raw
        # callback order and report every regression. Never change edge times.
        move = (index, pointers) if action == MOVE else None
        if t < high:
            if move is None or move != previous_move:
                raise ValueError("Invalid Android time on a changed sample")
            if t < last:
                duplicate_rewinds.append(last - t)
        previous_move = move
        last, high = t, max(high, t)
        if source != TOUCHSCREEN or any(p[4] != FINGER for p in pointers):
            raise ValueError("Expected touchscreen finger events")
        if not 0 <= index < len(pointers) or (historical and action != MOVE):
            raise ValueError("Invalid action index or history")
        ids = {p[0] for p in pointers}
        if len(ids) != len(pointers) or any(type(n) is not int or not 0 <= n <= 31 for n in ids):
            raise ValueError("Invalid or duplicate pointer ID")
        native = pointers[index][0]
        counts["history" if historical else "callbacks"] += 1
        if action != MOVE:
            if i == len(expected):
                raise ValueError("Unexpected Android edge")
            phase, finger, item = expected[i]
            i += 1
            if phase == Phase.DOWN:
                if action != (POINTER_DOWN if active else DOWN) or native in active:
                    raise ValueError("Expected an independent Android press")
                item["start"] = t
                active[native] = (finger, item)
                counts["secondary"] += int(action == POINTER_DOWN)
            elif action != (POINTER_UP if len(active) > 1 else UP) or active.get(native) != (finger, item):
                raise ValueError("Wrong finger lifted or unexpected action")
        if ids != active.keys():
            raise ValueError("Received pointer set differs from fingers down")
        peak = max(peak, len(active))
        for key, x, y, pressure, _ in pointers:
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("Invalid native contact coordinates")
            lifting = key == native and action in (UP, POINTER_UP)
            if pressure != (0 if lifting else 1):
                raise ValueError("Unexpected contact pressure")
            append(active[key][1]["received"], (x, y))
        if action in (UP, POINTER_UP):
            _, released = active.pop(native)
            released["duration"] = t - released["start"]
            completed.append(released)
    if active or i != len(expected):
        raise ValueError("Incomplete Android contact stream")
    starts, ends, host, original, deviations = [], [], [], [], []
    moving = observed = exact = within = 0
    for stroke in completed:
        path, actual = stroke["planned"], stroke["received"]
        starts.append(math.dist(path[0], actual[0]))
        ends.append(math.dist(path[-1], actual[-1]))
        host.append(abs(stroke["duration"] - stroke["host_ms"]))
        original.append(abs(stroke["duration"] - stroke["source_ms"]))
        if not stroke["moves"]:
            continue
        moving += 1
        observed += len(actual) > 1
        exact += in_order(stroke["moves"], actual, 0)
        within += in_order(stroke["moves"], actual, 1)
        for point in stroke["moves"]:
            deviations.append(min(math.dist(point, q) for q in actual))
    result = dict(
        packets=len(schedule),
        schedule_lateness_us=stats(
            [t - (s[0] - schedule[0][0]) for t, s in zip(times, schedule, strict=True)]
        ),
        callbacks=counts["callbacks"],
        history_samples=counts["history"],
        presses=len(starts),
        releases=len(ends),
        secondary_presses=counts["secondary"],
        peak_contacts=peak,
        moving_strokes=moving,
        observed_moving_strokes=observed,
        all_moves_in_order_exact=exact,
        all_moves_in_order_within_one_px=within,
        landing_error_px=stats(starts),
        lift_error_px=stats(ends),
        distinct_move_steps=len(deviations),
        nearest_sample_error_px=stats(deviations),
        within_one_px=sum(error <= 1 for error in deviations),
        absolute_dwell_error_ms=stats(host),
        absolute_dwell_change_from_original_ms=stats(original),
    )
    if duplicate_rewinds:
        result["repeated_move_timestamp_regressions_ms"] = duplicate_rewinds
    return result


def validate(directory, profile):
    schedule, item = inputs(profile)
    path = directory / (profile + ".jsonl")
    host = directory / (profile + "-host.json")
    meta = load(host)
    if (
        meta["profile"] != profile
        or meta["source_sha256"] != item["sha256"]
        or meta["send_sha256"] != item["send_sha256"]
        or meta["display"] != [960, 540]
        or meta["android"] != "15"
        or meta["receiver_sha256"] != digest(SOURCE / "Receiver.java")
        or meta["server_sha256"] != SERVER_SHA
    ):
        raise ValueError("Unexpected replay fixture")
    checks = measure(schedule, meta["sent_us"], map(json.loads, path.read_text().splitlines()))
    return dict(
        scheduler=meta.get("scheduler", "single"),
        native_sha256=digest(path),
        replay_sha256=digest(host),
        **checks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT / "experiments/calibration/native")
    p.add_argument("--out", type=Path)
    p.add_argument("--chart", type=int, help="Verify the native delivery log of a complete test chart")
    args = p.parse_args()
    report = {profile: validate(args.folder, profile) for profile in profiles(args.chart)}
    if args.out:
        save_json(args.out, report)
    print(json.dumps(report, indent=2))
