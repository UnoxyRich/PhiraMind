"""Make an interactive finger study from a recorded landscape Android run."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from .benchmark import save_json
from .contact_log import (
    check_sent,
    encode,
    encode_air,
    encode_poses,
    encode_sent,
    event_counts,
    recorded_viewport,
    remux,
    times,
)
from .hand_audit import Audit
from .presses import attach_approaches, presses, write_csv
from .report import WEB, json_for_html
from .results import digest, load


def compact(trace):
    with trace.open() as file:
        for line in file:
            row = json.loads(line)
            yield {
                k: row[k]
                for k in ("pts", "events", "gestures", "hold_flicks", "sent_us", "hover", "pose")
                if k in row
            }


def prepare(run, title, movie):
    config = load(run / "config.json")
    result = load(run / "report.json") if (run / "report.json").exists() else {}
    stats = load(run / "summary.json")
    tuning = config["tuning"]
    if not (
        config["touch"]
        and config["record"]
        and tuning["hands"]
        and config["details"]
        and "dispatch" in stats
    ):
        raise ValueError("Record a complete touch session with hand planning and details")
    display = recorded_viewport(stats)
    origin, ticks = times(run / "screen.pts")
    trace = run / "trace.jsonl"
    rows = list(compact(trace))
    raw = encode(rows, origin)
    sent = encode_sent(rows, display)
    check_sent(raw, sent, display)
    if result and event_counts(raw) != result["movement"]["events"]:
        raise ValueError("The trace differs from the recorded result")
    audit = Audit()
    audit.add(rows, tuning["width_mm"], dispatch=display)
    if stats["downs"] != audit.counts["presses"]:
        raise ValueError("Press count differs from the live run")
    air = encode_air(rows, origin)
    hits = presses(None, raw, sent, tuning["width_mm"], tuning["reach_limit"], display)
    attach_approaches(hits, air, tuning["width_mm"], display)
    sheet = io.StringIO(newline="")
    write_csv(sheet, hits)
    info = dict(
        duration=int(ticks[-1]) / 1e6,
        width_mm=tuning["width_mm"],
        stream_size=stats["stream_size"],
        playfield_left_px=display.left,
        fingers=tuning["fingers"],
        reach_limit=tuning["reach_limit"],
        events=base64.b64encode(raw).decode("ascii"),
        sent=base64.b64encode(sent).decode("ascii"),
        air=base64.b64encode(air).decode("ascii"),
    )
    if tuning.get("anatomical"):
        info["pose"] = base64.b64encode(encode_poses(rows, origin)).decode("ascii")
        info["hand_sha256"] = config["hand_sha256"]
    movie.parent.mkdir(exist_ok=True, parents=True)
    remux(run / "screen.h264", ticks, movie)
    return dict(
        title=title,
        press_csv=sheet.getvalue(),
        replay=info,
        game=result.get("result"),
        audit=audit.result(),
        max_fingers=tuning["fingers"],
        peak=stats["peak_contacts"],
        dispatch=stats["dispatch"],
        trace_sha256=digest(trace),
        movie_sha256=digest(movie),
        model_sha256=config["model_sha256"],
        timing_sha256=config.get("timing_sha256"),
        chords_sha256=config.get("chords_sha256"),
    )


def local(run, title):
    data = prepare(run, title, run / "capture.mp4")
    save_json(run / "study.json", data)


def build(run, title, path):
    if path.suffix.lower() != ".html":
        raise ValueError("Choose an HTML destination")
    relative = Path("Evidence") / (path.stem + ".mp4")
    data = prepare(run, title, path.parent / relative)
    page = (WEB / "study.html").read_text()
    for key, filename in (
        ("__STYLES__", "benchmark.css"),
        ("__MARK__", "brand.svg"),
        ("__PLAYER__", "contacts.js"),
        ("__STUDY__", "study.js"),
    ):
        page = page.replace(key, (WEB / filename).read_text())
    content = json_for_html(dict(session=data, clip=relative.as_posix()))
    path.write_text(page.replace("__INFO__", content))
    print("Saved", path, "and", relative)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--title", default="Local session")
    a = p.parse_args()
    build(a.run, a.title, a.path)
