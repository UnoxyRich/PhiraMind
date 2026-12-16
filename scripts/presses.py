"""Recheck archived touchscreen packets and export one human-readable row per press."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from phiramind.android import Phase
from phiramind.hands import flight_time, label, separation
from phiramind.screen import Viewport
from phiramind.spec import ASPECT, NAMES, TAP

from .contact_log import ACTION, SEND, check_sent, event_counts
from .hand_audit import Audit
from .results import digest, load


@dataclass
class Press:
    chart_id: int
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


def packets(raw, sent):
    check_sent(raw, sent)
    event_counts(raw)
    for (video_us, flags, _, _), (sent_us, x, y) in zip(
        ACTION.iter_unpack(raw), SEND.iter_unpack(sent), strict=True
    ):
        f, kind, action = (flags >> 2) & 15, flags >> 6, flags & 3
        yield video_us, sent_us, f, kind, action, x, y


def as_trace(raw, sent):
    """Rebuild contact-only audit input from the two compact packet streams."""
    for t, at, f, kind, action, x, y in packets(raw, sent):
        phase = Phase.DOWN if action == 3 else action
        yield dict(
            pts=t / 1e6,
            sent_us=[at],
            events=[(phase, f, x / 959, y / 539)],
            gestures=[(kind, f)] if phase == Phase.DOWN else [],
            hold_flicks=[f] if action == 3 else [],
        )


def presses(key, raw, sent, width, reach_limit):
    """Distances use exact screen pixels. All intervals use the host clock."""
    active, latest, prior = {}, {}, {}
    result = []
    for t, at, f, kind, action, x, y in packets(raw, sent):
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
                x * width / 959,
                y * width / (539 * ASPECT),
                len(active) + 1,
            )
            if f in prior:
                last = prior[f]
                d = separation(last.up_x_px / 959, last.up_y_px / 539, x / 959, y / 539, width)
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
                    if (
                        separation(
                            x / 959, y / 539, earlier.down_x_px / 959, earlier.down_y_px / 539, width
                        )
                        < 13
                    ):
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
            step = separation(x / 959, y / 539, u / 959, v / 539, width)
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


def physical_metrics(report):
    """Visual drag decisions can occur without a new packet, so omit those counters."""
    metrics = dict(report)
    metrics["counts"] = {
        k: v
        for k, v in report["counts"].items()
        if k not in {"drag_targets", "continued_drag_targets", "drags_under_holds"}
    }
    return metrics


def inspect(directory, csv_path=None):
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
        if csv_path:
            rows.extend(presses(key, blob, stamps, width, cfg["reach_limit"]))
    result = combined.result()
    if physical_metrics(result) != physical_metrics(hands["summary"]):
        raise ValueError("Host metrics differ from the compact contact evidence")
    if csv_path:
        with csv_path.open("w", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=[f.name for f in fields(Press)])
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(row).items()}
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--csv", type=Path)
    opts = parser.parse_args()
    audit = inspect(opts.directory, opts.csv)
    print(audit["counts"]["presses"], "presses across", audit["counts"]["songs"], "charts")
    print(audit["checks"])
