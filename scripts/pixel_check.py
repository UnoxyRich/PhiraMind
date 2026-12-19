"""Repeat a recorded inference run from silent video and frame scheduling flags.

The frame log contains no touch positions, network outputs, note times or chart
data. It preserves the capture thread's frame drops and visual gating decisions.
Contact evidence is compared only after the policy finishes the entire video.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av

from phiramind import frame_log
from phiramind.android import Phase, Touch
from phiramind.body import MODEL as HAND_MODEL
from phiramind.chords import MODEL as CHORD_MODEL
from phiramind.chords import Chords
from phiramind.controller import Tuning
from phiramind.judgment import controller_for
from phiramind.play import DEFAULT_MODEL, FITTED_TIMING
from phiramind.timing import Timing
from phiramind.vision import Perception

from .benchmark import save_json
from .contact_log import (
    REFERENCE,
    SEND,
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
from .results import digest, load


def infer(movie, steps, origin_us, vision, chords, controller, display=REFERENCE):
    """Feed original presentation times and decoded pixels through the live Python models."""
    rows = []
    previous = -1
    n = 0
    with av.open(str(movie)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        for n, frame in enumerate(video.decode(video=0), 1):
            if frame.width != display.width or frame.height != display.height or frame.pts is None:
                raise ValueError("Expected timed frames matching the recorded Android screen size")
            tick = round(frame.pts * frame.time_base * 1_000_000)
            if tick <= previous or (n == 1 and tick != 0):
                raise ValueError("Unexpected video clock")
            previous = tick
            if n > len(steps) or not steps[n - 1]:
                continue
            step = steps[n - 1]
            ts = (origin_us + tick) / 1_000_000
            observations = None
            if step & frame_log.OBSERVE:
                observations = vision.observe(display.crop(frame.to_ndarray(format="bgr24")), ts)
            if step & frame_log.CLEAR:
                vision.reset()
            if step & frame_log.ACT:
                if observations is None or step & frame_log.CLEAR:
                    raise ValueError("No current observation")
                marks = chords.scores(vision.frames[-1][1], observations) if chords and observations else ()
                events = controller.update(ts, observations, overlaps=marks)
                hover = controller.hands.hovering(ts, controller.active) if controller.hands else []
                rows.append(
                    dict(
                        pts=ts,
                        events=[dataclasses.astuple(display.contact(e)) for e in events],
                        gestures=controller.debug.copy(),
                        hover=[
                            [f, round(display.contact(Touch(Phase.DOWN, f, x, y)).x, 6), round(y, 6)]
                            for f, x, y in hover
                        ],
                        hold_flicks=[f for f, c in controller.active.items() if c.sweep and c.start == ts],
                    )
                )
                if controller.cfg.anatomical:
                    rows[-1]["pose"] = controller.hands.body.snapshot()
            if step & frame_log.RELEASE:
                rows.append(
                    dict(
                        pts=ts,
                        events=[dataclasses.astuple(display.contact(e)) for e in controller.reset(ts)],
                    )
                )
                if controller.cfg.anatomical:
                    rows[-1]["pose"] = controller.hands.body.snapshot()
    if controller.active or n < len(steps):
        raise ValueError("Video ended before the final release")
    return n, rows


def hash_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def positions(sent):
    return [(x, y) for _, x, y in SEND.iter_unpack(sent)]


def viewport(item):
    # The original calibration and scheduled benchmark use the reference grid.
    if "stream_size" not in item and "playfield_left_px" not in item:
        return REFERENCE
    return recorded_viewport(item)


def reproduce(movie, log, item, runtime, agent):
    steps = log.read_bytes()
    if digest(movie) != item["movie_sha256"] or hash_bytes(steps) != item["steps_sha256"]:
        raise ValueError("Movie or frame log has changed")
    frame_log.check(steps, item["frames"], item["controller_frames"])
    first = item["first_frame_us"]
    vision, chords, timing = agent
    vision.reset()
    controller = controller_for(vision, Tuning(**runtime["tuning"]), timing=timing)
    display = viewport(item)
    n, rows = infer(movie, steps, first, vision, chords, controller, display)
    if n != item["frames"]:
        raise ValueError("Frame count differs")
    raw = encode(rows, first / 1e6)
    air = encode_air(rows, first / 1e6)
    if "pose_sha256" in item and hash_bytes(encode_poses(rows, first / 1e6)) != item["pose_sha256"]:
        raise ValueError("Recomputed articulated poses differ")
    xy = [
        (round(x * (display.width - 1)), round(y * (display.height - 1)))
        for row in rows
        for _, _, x, y in row["events"]
    ]
    return raw, air, xy


def verify(raw, air, xy, item, sent):
    if hash_bytes(raw) != item["sha256"]:
        raise ValueError("Recomputed contact actions differ")
    if "hover_sha256" in item and hash_bytes(air) != item["hover_sha256"]:
        raise ValueError("Recomputed approach estimates differ")
    if (
        hash_bytes(sent) != item["send_sha256"]
        or xy != positions(sent)
        or item.get("events", len(xy)) != len(xy)
    ):
        raise ValueError("Rounded touch coordinates differ")
    return dict(
        frames=item["frames"],
        controller_frames=item["controller_frames"],
        events=len(xy),
        presses=event_counts(raw).get("DOWN", 0),
        actions_sha256=hash_bytes(raw),
        hover_sha256=hash_bytes(air),
        movie_sha256=item["movie_sha256"],
        steps_sha256=item["steps_sha256"],
        packet_pixels_match=True,
    )


def create(runtime, settings, model, timing):
    if runtime["tuning"].get("anatomical") and digest(HAND_MODEL) != settings.get("hand"):
        raise ValueError("Use the recorded hand solver")
    if digest(model) != settings["model"]:
        raise ValueError("Use the original vision weights")
    if settings["chords"] and digest(CHORD_MODEL) != settings["chords"]:
        raise ValueError("Use the original chord weights")
    if settings["timing"] and digest(timing) != settings["timing"]:
        raise ValueError("Use the original timing weights")
    options = {"adapt_light": True} if runtime.get("adapt_light") or settings.get("adapt_light") else {}
    return (
        Perception(
            model,
            threads=runtime["threads"],
            threshold=min(0.22, runtime["tuning"]["threshold"]),
            **options,
        ),
        Chords() if settings["chords"] else None,
        Timing(timing) if settings["timing"] else None,
    )


def single(run, model, timing, bundle=None):
    cfg = load(run / "config.json")
    stats = load(run / "summary.json")
    if not cfg.get("details") or "dispatch" not in stats or not cfg.get("record"):
        raise ValueError("Record with --record --details --hands and --touch")
    display = recorded_viewport(stats)
    first, ticks = times(run / "screen.pts")
    movie = run / "capture.mp4"
    if not movie.exists():
        remux(run / "screen.h264", ticks, movie)
    log = run / "screen.steps"
    item = dict(
        stream_size=stats["stream_size"],
        playfield_left_px=display.left,
        movie_sha256=digest(movie),
        steps_sha256=digest(log),
        first_frame_us=round(first * 1e6),
        frames=len(ticks),
        controller_frames=stats["frames"],
    )
    settings = dict(
        model=cfg["model_sha256"], chords=cfg.get("chords_sha256"), timing=cfg.get("timing_sha256")
    )
    if cfg.get("adapt_light"):
        settings["adapt_light"] = True
    with (run / "trace.jsonl").open() as source:
        reference = list(map(json.loads, source))
    pose = None
    if cfg["tuning"].get("anatomical"):
        settings["hand"] = cfg["hand_sha256"]
        pose = encode_poses(reference, first)
        item["pose_sha256"] = hash_bytes(pose)
        item["duration_us"] = int(ticks[-1])
    agent = create(cfg, settings, model, timing)
    raw, air, xy = reproduce(movie, log, item, cfg, agent)
    sent = encode_sent(reference, display)
    item.update(
        sha256=hash_bytes(encode(reference, first)),
        hover_sha256=hash_bytes(encode_air(reference, first)),
        send_sha256=hash_bytes(sent),
    )
    result = verify(raw, air, xy, item, sent)
    if bundle is not None:
        report = load(run / "report.json") if (run / "report.json").exists() else {}
        if report and report["movement"]["events"] != event_counts(raw):
            raise ValueError("Calibration report and trace disagree")
        # Exclude device IDs, absolute paths, video, art and chart packages.
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / "screen.steps").write_bytes(log.read_bytes())
        (bundle / "touch.bin").write_bytes(raw)
        (bundle / "touch.sent").write_bytes(sent)
        (bundle / "touch.air").write_bytes(air)
        if pose is not None:
            (bundle / "hands.pose").write_bytes(pose)
        save_json(
            bundle / "session.json",
            dict(
                settings=settings,
                tuning=cfg["tuning"],
                threads=cfg["threads"],
                item=item,
                game=report.get("result"),
                screenshot_sha256=digest(run / "result.png") if (run / "result.png").exists() else None,
                trace_sha256=digest(run / "trace.jsonl"),
                verification=result,
            ),
        )
    return result


def read_bundle(folder):
    """Check the portable evidence, even on a machine without the private movie."""
    doc = load(folder / "session.json")
    item = doc["item"]
    frame_log.check((folder / "screen.steps").read_bytes(), item["frames"], item["controller_frames"])
    if digest(folder / "screen.steps") != item["steps_sha256"]:
        raise ValueError("Frame schedule has changed")
    raw = (folder / "touch.bin").read_bytes()
    sent = (folder / "touch.sent").read_bytes()
    air = (folder / "touch.air").read_bytes()
    if doc["tuning"].get("anatomical"):
        if digest(folder / "hands.pose") != item.get("pose_sha256"):
            raise ValueError("Recorded hand poses changed")
        if digest(HAND_MODEL) != doc["settings"].get("hand"):
            raise ValueError("Hand solver differs from the recording")
    check_sent(raw, sent, viewport(item))
    if verify(raw, air, positions(sent), item, sent) != doc["verification"]:
        raise ValueError("Inconsistent session evidence")
    return doc


def check_clip(folder, movie, model, timing):
    doc = read_bundle(folder)
    agent = create(doc, doc["settings"], model, timing)
    raw, air, xy = reproduce(movie, folder / "screen.steps", doc["item"], doc, agent)
    return verify(raw, air, xy, doc["item"], (folder / "touch.sent").read_bytes())


def repeat_one(args):
    item, movies, folder, runtime, settings, model, timing = args
    key = int(item["id"])
    agent = create(runtime, settings, model, timing)
    raw, air, xy = reproduce(movies / f"{key}.mp4", folder / f"{key}.steps", item, runtime, agent)
    sent = (folder / f"{key}.sent").read_bytes()
    result = verify(raw, air, xy, item, sent)
    if (
        digest(folder / f"{key}.bin") != result["actions_sha256"]
        or digest(folder / f"{key}.air") != result["hover_sha256"]
    ):
        raise ValueError(f"Archive mismatch for {key}")
    return dict(id=key, **result)


def read_archive(directory):
    folder = directory / "contacts"
    index = load(folder / "index.json")
    report = load(directory / "results.json")
    expected = sorted(r["id"] for r in report["charts"] if r["status"] == "recorded")
    if (
        not expected
        or len(expected) != len(set(expected))
        or expected != sorted(r["id"] for r in index["charts"])
        or index["report_sha256"] != digest(directory / "results.json")
    ):
        raise ValueError("Expected a complete, matching report")
    return index, report["settings"]


def archive(directory, movies, model, timing, workers):
    folder = directory / "contacts"
    index, settings = read_archive(directory)
    runtime = {k: index[k] for k in ("tuning", "threads")}
    if index.get("adapt_light"):
        runtime["adapt_light"] = True
    jobs = [(row, movies, folder, runtime, settings, model, timing) for row in index["charts"]]
    output = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, item in enumerate(pool.map(repeat_one, jobs), 1):
            output.append(item)
            print(n, "/", len(jobs), item["id"], item["events"], "touch events match", flush=True)
    return summary(folder, output)


def summary(folder, output):
    return dict(
        index_sha256=digest(folder / "index.json"),
        description="Silent screen pixels with recorded frame selection and controller boundaries.",
        summary={
            k: sum(r[k] for r in output) for k in ("frames", "controller_frames", "events", "presses")
        },
        charts=output,
    )


def combine(directory, parts):
    """Attach independent pixel replays to the audited report in its original order."""
    from .check_release import check_pixels

    target, settings = read_archive(directory)
    expected = {row["id"]: row for row in target["charts"]}
    collected = {}
    for part in parts:
        index, opts = read_archive(part)
        for field in ("version", "tuning", "threads", "adapt_light"):
            if index.get(field) != target.get(field):
                raise ValueError(f"Different replay configuration for {field}")
        if opts != settings:
            raise ValueError("Different player settings")
        pixels = load(part / "pixels.json")
        check_pixels(part / "contacts", index, pixels)
        for entry, result in zip(index["charts"], pixels["charts"], strict=True):
            key = entry["id"]
            if expected.get(key) != entry or key in collected:
                raise ValueError(f"Changed or duplicate recording for {key}")
            collected[key] = result
    if expected.keys() != collected.keys():
        raise ValueError("Incomplete pixel replay coverage")
    folder = directory / "contacts"
    output = summary(folder, [collected[key] for key in expected])
    check_pixels(folder, target, output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--movies", type=Path, help="Use the per-chart MP4s for an exported scorecard")
    mode.add_argument("--combine", type=Path, nargs="+", help="Validate and join disjoint replay batches")
    mode.add_argument("--bundle", type=Path, help="Export a verified calibration log without images")
    mode.add_argument("--clip", type=Path, help="Recheck an exported calibration log with its original MP4")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--timing", type=Path, default=FITTED_TIMING)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.movies:
        result = archive(args.directory, args.movies, args.model, args.timing, args.workers)
    elif args.combine:
        result = combine(args.directory, args.combine)
    elif args.clip:
        result = check_clip(args.directory, args.clip, args.model, args.timing)
    else:
        result = single(args.directory, args.model, args.timing, args.bundle)
    if args.out:
        save_json(args.out, result)
    print(json.dumps(result.get("summary", result), indent=2))
