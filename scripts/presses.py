"""Recheck archived touchscreen packets and export one human-readable row per press."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from phiramind.android import Phase
from phiramind.hands import MAX_SPEED, flight_time, label, separation
from phiramind.screen import Viewport
from phiramind.spec import ASPECT, NAMES, TAP

from . import poses
from .benchmark import save_json
from .contact_log import ACTION, AIR, CLEAR, REFERENCE, SEND, check_sent, event_counts
from .hand_audit import Audit, stats
from .results import digest, load


@dataclass
class Press:
    chart_id: int | None
    number: int
    video_us: int
    sent_us: int
    finger: str
    kind: str
    down_x_px: int
    down_y_px: int
    down_x_mm: float
    down_y_mm: float
    down_together: int
    chord: bool = False
    roll_from: str = ""
    anchored_by: str = ""
    reach_mm: float | None = None
    flight_ms: float | None = None
    minimum_flight_ms: float | None = None
    up_x_px: int = 0
    up_y_px: int = 0
    lift_us: int = 0
    contact_ms: float = 0
    slide_mm: float = 0
    peak_slide_mm_s: float = 0
    moves: int = 0
    planned_step_ms: float | None = None
    planned_step_mm: float | None = None
    planned_step_mm_s: float | None = None


def field(display, x, y):
    """Map a pixel, including a fractional forecast, to the central field."""
    return (x - display.left) / (display.width - 2 * display.left - 1), y / (display.height - 1)


def attach_approaches(hits, air, width, display=REFERENCE):
    """Match a forecast from the preceding frame to the recorded DOWN pixel.

    The forecast clock is the video clock. Fingers without a visible approach
    keep empty fields, even if an older forecast exists for the same digit.
    """
    if len(air) % AIR.size:
        raise ValueError("Truncated approach data")
    entries = iter(AIR.iter_unpack(air))
    item = next(entries, None)
    last = -1
    seen = {}
    for hit in [*hits, None]:
        while item is not None and (hit is None or item[0] < hit.video_us):
            at, bits = item
            if at < last:
                raise ValueError("Approach clock moved backwards")
            if at != last or bits == CLEAR:
                seen.clear()
            if bits != CLEAR:
                finger = bits >> 28
                if finger >= 10 or label(finger) in seen:
                    raise ValueError("Invalid predicted finger")
                seen[label(finger)] = ((bits >> 14 & 16383) / 16383, (bits & 16383) / 16383)
            last = at
            item = next(entries, None)
        if hit is None or hit.finger not in seen:
            continue
        x, y = seen[hit.finger]
        start = field(display, x * (display.width - 1), y * (display.height - 1))
        hit.planned_step_mm = separation(*start, *field(display, hit.down_x_px, hit.down_y_px), width)
        hit.planned_step_ms = (hit.video_us - last) / 1000
        hit.planned_step_mm_s = 1000 * hit.planned_step_mm / hit.planned_step_ms


def approach_metrics(hits):
    planned = [x for x in hits if x.planned_step_mm_s is not None]
    return dict(
        presses=len(hits),
        with_prior_plan=len(planned),
        without_prior_plan=len(hits) - len(planned),
        above_speed_limit=sum(x.planned_step_mm_s > MAX_SPEED for x in planned),
        step_ms=stats([x.planned_step_ms for x in planned]),
        step_mm=stats([x.planned_step_mm for x in planned]),
        step_mm_s=stats([x.planned_step_mm_s for x in planned]),
    )


def packets(raw, sent, display=REFERENCE):
    check_sent(raw, sent, display)
    event_counts(raw)
    for (video_us, flags, _, _), (sent_us, x, y) in zip(
        ACTION.iter_unpack(raw), SEND.iter_unpack(sent), strict=True
    ):
        f, kind, action = (flags >> 2) & 15, flags >> 6, flags & 3
        yield video_us, sent_us, f, kind, action, x, y


def as_trace(raw, sent, display=REFERENCE):
    """Rebuild contact-only audit input from the two compact packet streams."""
    for t, at, f, kind, action, x, y in packets(raw, sent, display):
        phase = Phase.DOWN if action == 3 else action
        yield dict(
            pts=t / 1e6,
            sent_us=[at],
            events=[(phase, f, x / (display.width - 1), y / (display.height - 1))],
            gestures=[(kind, f)] if phase == Phase.DOWN else [],
            hold_flicks=[f] if action == 3 else [],
        )


def presses(key, raw, sent, width, reach_limit, display=REFERENCE):
    """Distances use exact screen pixels. All intervals use the host clock."""
    active, latest, prior = {}, {}, {}
    result = []
    for t, at, f, kind, action, x, y in packets(raw, sent, display):
        pos = field(display, x, y)
        if action in (Phase.DOWN, 3):
            hit = Press(
                key,
                len(result) + 1,
                t,
                at,
                label(f),
                "hold+flick" if action == 3 else NAMES[kind],
                x,
                y,
                pos[0] * width,
                pos[1] * width / ASPECT,
                len(active) + 1,
            )
            if f in prior:
                last = prior[f]
                d = separation(*field(display, last.up_x_px, last.up_y_px), *pos, width)
                hit.reach_mm = d
                hit.flight_ms = (at - last.lift_us) / 1000
                budget = flight_time(d)
                if reach_limit:
                    budget = max(budget, d / (reach_limit * width))
                hit.minimum_flight_ms = budget * 1000
            for earlier in reversed(result):
                interval = at - earlier.sent_us
                if interval > 157000:
                    break
                if interval <= 35000:
                    earlier.chord = hit.chord = True
                if interval >= 50000 and kind == TAP and earlier.kind == NAMES[TAP]:
                    if separation(*pos, *field(display, earlier.down_x_px, earlier.down_y_px), width) < 13:
                        if earlier.finger != hit.finger:
                            hit.roll_from = earlier.finger
                        break
            for other in active.values():
                if other.kind.startswith("hold") and at - other.sent_us > 55000:
                    hit.anchored_by = other.finger
                    break
            result.append(hit)
            active[f] = hit
        else:
            hit = active[f]
            prev, u, v = latest[f]
            step = separation(*pos, *field(display, u, v), width)
            hit.slide_mm += step
            if step > 0:
                if at <= prev:
                    raise ValueError("Movement with zero elapsed time")
                hit.peak_slide_mm_s = max(hit.peak_slide_mm_s, step * 1e6 / (at - prev))
            if action == Phase.UP:
                hit.up_x_px, hit.up_y_px = x, y
                hit.lift_us = at
                hit.contact_ms = (at - hit.sent_us) / 1000
                prior[f] = active.pop(f)
            else:
                hit.moves += 1
        latest[f] = at, x, y
    return result


def write_csv(sink, rows):
    writer = csv.DictWriter(sink, fieldnames=[f.name for f in fields(Press)])
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(row).items()})


def techniques(hits):
    """Count matching presses, including both members of a close chord.

    These are the six packet-based filters in the interactive player. A
    press can match more than one. Neither the audio nor note labels enter.
    """
    return {
        "rolls": sum(bool(h.roll_from) for h in hits),
        "chords": sum(h.chord for h in hits),
        "anchors": sum(bool(h.anchored_by) for h in hits),
        "sweeps": sum(h.kind == "hold+flick" for h in hits),
        "slides": sum(h.kind == "drag" and h.slide_mm >= 24 for h in hits),
        "reaches": sum(h.reach_mm is not None and h.reach_mm >= 50 for h in hits),
    }


def physical_metrics(report):
    """Visual drag decisions can occur without a new packet, so omit those counters."""
    metrics = dict(report)
    metrics["counts"] = {
        k: v
        for k, v in report["counts"].items()
        if k not in {"drag_targets", "continued_drag_targets", "drags_under_holds"}
    }
    return metrics


def inspect(directory, csv_path=None, approaches=None):
    archive = directory / "contacts"
    index = load(archive / "index.json")
    if index["version"] != 1 or digest(directory / "results.json") != index["report_sha256"]:
        raise ValueError("Contact archive and result set differ")
    report = load(directory / "results.json")
    cfg = report["settings"]
    hands = load(directory / "hands.json")
    if hands["clock"] != "host-send" or not cfg["hands"]:
        raise ValueError("Require paced touchscreen input with host timestamps")
    original = {item["id"]: item for item in hands["charts"]}
    expected = {row["id"]: row for row in report["charts"] if row["status"] == "recorded"}
    if sorted(expected) != sorted(r["id"] for r in index["charts"]) or sorted(expected) != sorted(
        r["id"] for r in hands["charts"]
    ):
        raise ValueError("Incomplete or duplicate contact archive")
    combined = Audit()
    width = cfg["width_mm"]
    display = Viewport(960, 540)
    rows = []
    per_chart = []
    for item in sorted(index["charts"], key=lambda r: r["id"]):
        key = int(item["id"])
        action, sent = archive / f"{key}.bin", archive / f"{key}.sent"
        if (
            digest(action) != item["sha256"]
            or digest(sent) != item["send_sha256"]
            or original[key]["sha256"] != item["trace_sha256"]
            or expected[key]["screenshot_sha256"] != item["screenshot_sha256"]
            or original[key]["width_mm"] != width
        ):
            raise ValueError(f"Contact evidence differs for chart {key}")
        blob, stamps = action.read_bytes(), sent.read_bytes()
        if (
            event_counts(blob) != expected[key]["movement"]["events"]
            or len(blob) != item["events"] * ACTION.size
        ):
            raise ValueError(f"Event counts differ for chart {key}")
        before = combined.counts["presses"]
        combined.add(as_trace(blob, stamps), width, dispatch=display)
        if combined.counts["presses"] - before != original[key]["counts"]["presses"]:
            raise ValueError(f"Press counts differ for chart {key}")
        if csv_path or approaches:
            hits = presses(key, blob, stamps, width, cfg["reach_limit"])
            air = archive / f"{key}.air"
            if digest(air) != item["hover_sha256"]:
                raise ValueError(f"Approach evidence differs for chart {key}")
            forecasts = air.read_bytes()
            attach_approaches(hits, forecasts, width)
            posture = poses.measure(poses.from_archive(packets(blob, stamps), forecasts), width)
            per_chart.append(
                dict(id=key, poses=posture, techniques=techniques(hits), **approach_metrics(hits))
            )
            rows.extend(hits)
    result = combined.result()
    if physical_metrics(result) != physical_metrics(hands["summary"]):
        raise ValueError("Host metrics differ from the compact contact evidence")
    if approaches:
        save_json(
            approaches,
            dict(
                clock="frame-pts",
                description="Estimated last airborne step to the rounded DOWN position. Covers only digits with a preceding forecast.",
                speed_limit_mm_s=MAX_SPEED,
                index_sha256=digest(archive / "index.json"),
                summary=approach_metrics(rows),
                techniques=techniques(rows),
                poses=poses.combine(per_chart),
                charts=per_chart,
            ),
        )
    if csv_path:
        with csv_path.open("w", newline="") as sink:
            write_csv(sink, rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--approaches", type=Path, help="Check free fingertip estimates separately on the frame clock"
    )
    opts = parser.parse_args()
    audit = inspect(opts.directory, opts.csv, opts.approaches)
    print(audit["counts"]["presses"], "presses across", audit["counts"]["songs"], "charts")
    print(audit["checks"])
