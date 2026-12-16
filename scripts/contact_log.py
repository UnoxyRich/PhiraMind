"""Export compact model actions and optionally remux the local, silent screen capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import numpy as np

from phiramind import frame_log
from phiramind.android import Phase
from phiramind.kinematics import measure
from phiramind.screen import Viewport
from phiramind.spec import HOLD, TAP

from .benchmark import save_json
from .results import digest, load

# Microseconds from the first video frame, flags, normalized x and y.
# Flags carry two kind bits, a four-bit finger ID, and two phase bits.
# Phase 3 is a combined flick-and-hold DOWN.
ACTION = struct.Struct("<IBHH")
# Host monotonic microseconds from dispatcher creation and actual packet pixels.
# Each send corresponds to exactly one frame-indexed ACTION, in order.
SEND = struct.Struct("<IHH")
# Frame time and a four-bit ID with two 14-bit positions. ID 15 clears
# previous estimates. Air samples are separate from real touchscreen events.
AIR = struct.Struct("<II")
# One complete actuator state per decision, including frames with no
# touches. Keep double precision so a pose at a joint limit stays there.
POSE = struct.Struct("<I32d")
CLEAR = 15 << 28
TIME_BASE = Fraction(1, 1_000_000)


def encode_poses(rows, origin):
    result = bytearray()
    previous = -1
    for row in rows:
        at = round((row["pts"] - origin) * 1_000_000)
        pose = row.get("pose", ())
        if len(pose) != 32 or not np.isfinite(pose).all():
            raise ValueError("Missing or invalid articulated hand pose")
        if at < previous or not 0 <= at < 2**32:
            raise ValueError("Pose time outside video clock")
        packet = POSE.pack(at, *pose)
        if previous == at:
            if packet != result[-POSE.size :]:
                raise ValueError("Two different hand poses at one time")
            continue
        previous = at
        result.extend(packet)
    return bytes(result)


def encode(rows, origin):
    result = bytearray()
    active = {}
    previous = 0
    for row in rows:
        at = round((row["pts"] - origin) * 1_000_000)
        if at < previous or at >= 2**32:
            raise ValueError("Contact time outside video clock")
        previous = at
        gestures = {finger: kind for kind, finger, *_ in row.get("gestures", [])}
        for phase, finger, x, y in row["events"]:
            if not isinstance(finger, int) or not 0 <= finger < 10 or not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Invalid fingertip coordinates")
            if phase == Phase.DOWN:
                if finger in active:
                    raise ValueError("Finger is already down")
                active[finger] = gestures.get(finger, TAP)
                if finger in row.get("hold_flicks", []):
                    phase = 3
                    active[finger] = HOLD
            elif phase not in (Phase.UP, Phase.MOVE) or finger not in active:
                raise ValueError("Contact without a down event")
            kind = active[finger]
            if kind not in range(4):
                raise ValueError("Unknown contact gesture")
            flags = (kind << 6) | (finger << 2) | phase
            result.extend(ACTION.pack(at, flags, round(x * 65535), round(y * 65535)))
            if phase == Phase.UP:
                del active[finger]
    if active:
        raise ValueError("Missing lift")
    return bytes(result)


def encode_air(rows, origin):
    result = bytearray()
    previous = 0
    shown = False
    for row in rows:
        at = round((row["pts"] - origin) * 1000000)
        if not previous <= at < 2**32:
            raise ValueError("Invalid hover clock")
        previous = at
        hover = row.get("hover", [])
        if "pose" in row:
            # A physical hand can lift beyond the bezel. Preserve it in
            # the 3D trace and omit it from the screen-only 2D overlay.
            hover = [
                (f, x, y) for f, x, y in hover if not (x < 0 or x > 1 or y < 0 or y > 1)
            ]
        used = set()
        for f, x, y in hover:
            if f in used or not isinstance(f, int) or not 0 <= f < 10 or not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Invalid hover pose")
            used.add(f)
            bits = (f << 28) | (round(x * 16383) << 14) | round(y * 16383)
            result.extend(AIR.pack(at, bits))
        if shown and not hover:
            result.extend(AIR.pack(at, CLEAR))
        shown = bool(hover)
    return bytes(result)


REFERENCE = Viewport(960, 540)


def recorded_viewport(stats):
    """Recover the same display and center crop used during live play."""
    width, height = stats["stream_size"]
    if not all(type(n) is int and 1 < n < 65536 for n in (width, height)) or width < height:
        raise ValueError("Expected a landscape Android stream")
    display = Viewport(width, height)
    if stats["playfield_left_px"] != display.left:
        raise ValueError("Recorded viewport differs from the screen size")
    return display


def encode_sent(rows, display=REFERENCE):
    result = bytearray()
    before = 0
    for row in rows:
        for at, (_, _, x, y) in zip(row.get("sent_us", []), row["events"], strict=True):
            if not isinstance(at, int) or not before <= at < 2**32 or not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Invalid host timestamp or packet position")
            before = at
            result.extend(SEND.pack(at, round(x * (display.width - 1)), round(y * (display.height - 1))))
    return bytes(result)


def check_sent(blob, sent, display=REFERENCE):
    if len(sent) % SEND.size or len(blob) % ACTION.size:
        raise ValueError("Truncated packet trace")
    before = 0
    # Integer pixel rounding plus half a normalized uint16 step.
    xmax, ymax = display.width - 1, display.height - 1
    for (_, _, u, v), (at, x, y) in zip(ACTION.iter_unpack(blob), SEND.iter_unpack(sent), strict=True):
        if (
            at < before
            or x > xmax
            or y > ymax
            or 2 * abs(u * xmax - x * 65535) > 65535 + xmax
            or 2 * abs(v * ymax - y * 65535) > 65535 + ymax
        ):
            raise ValueError("Dispatch is inconsistent with the controller trace")
        before = at


def event_counts(blob):
    counts = {"DOWN": 0, "MOVE": 0, "UP": 0}
    if len(blob) % ACTION.size:
        raise ValueError("Truncated action stream")
    active = {}
    previous = 0
    for at, flags, _, _ in ACTION.iter_unpack(blob):
        phase, finger, kind = flags & 3, (flags >> 2) & 15, flags >> 6
        if at < previous or finger >= 10 or (phase == 3 and kind != HOLD):
            raise ValueError("Invalid action stream")
        previous = at
        if phase in (Phase.DOWN, 3):
            if finger in active:
                raise ValueError("Repeated down")
            active[finger] = kind
        elif active.get(finger) != kind:
            raise ValueError("Inconsistent finger or gesture")
        if phase == Phase.UP:
            del active[finger]
        counts["DOWN" if phase == 3 else Phase(phase).name] += 1
    if active:
        raise ValueError("Missing lift")
    return {k: v for k, v in counts.items() if v}


def times(path):
    seq, pts, _ = np.loadtxt(path, ndmin=2).T
    if len(pts) < 2 or not np.isfinite(pts).all() or not np.all(seq == np.arange(1, len(pts) + 1)):
        raise ValueError("Expected consecutive screen frames")
    ticks = np.rint((pts - pts[0]) * 1_000_000).astype(np.int64)
    if (np.diff(ticks) <= 0).any():
        raise ValueError("Screen timestamps are not increasing")
    return float(pts[0]), ticks


def remux(source, ticks, target):
    """Keep every H.264 access unit and the original variable frame rate. No audio."""
    import av

    # Export and pixel verification may both need this movie. They must
    # never mux concurrently to the same partial file.
    tmp = target.with_suffix(f".{uuid4().hex}.partial.mp4")
    step = int(np.median(np.diff(ticks)))
    try:
        with (
            av.open(str(source)) as video,
            av.open(str(tmp), mode="w", options={"movflags": "+faststart"}) as out,
        ):
            stream = video.streams.video[0]
            if stream.codec_context.has_b_frames:
                raise ValueError("Expected a low-latency scrcpy recording")
            dest = out.add_stream_from_template(stream)
            dest.time_base = TIME_BASE
            n = 0
            for packet in video.demux(video=0):
                if not packet.size:
                    continue
                if n >= len(ticks):
                    break
                packet.time_base = TIME_BASE
                packet.pts = packet.dts = int(ticks[n])
                packet.duration = int(ticks[n + 1] - ticks[n]) if n + 1 < len(ticks) else step
                packet.stream = dest
                out.mux(packet)
                n += 1
            if n != len(ticks):
                raise ValueError("Missing video samples")
        with av.open(str(tmp)) as video:
            check = [
                round(packet.pts * packet.time_base * 1_000_000)
                for packet in video.demux(video=0)
                if packet.size
            ]
            if not np.array_equal(check, ticks):
                raise ValueError("Video timestamp mismatch")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def export(captures, report, folder, movies=None):
    source = load(report)
    folder.mkdir(exist_ok=True, parents=True)
    if movies:
        movies.mkdir(exist_ok=True, parents=True)
    items = []
    runtime = {}
    for row in source["charts"]:
        if row["status"] != "recorded":
            continue
        key = int(row["id"])
        run = captures / str(key)
        play = run / "play"
        trace = play / "trace.jsonl"
        if digest(run / "result.png") != row["screenshot_sha256"] or measure(trace) != row["movement"]:
            raise ValueError(f"Capture evidence differs for chart {key}")
        origin, ticks = times(play / "screen.pts")
        with trace.open() as log:
            blob = encode(map(json.loads, log), origin)
        if event_counts(blob) != row["movement"]["events"]:
            raise ValueError(f"Contact totals differ for chart {key}")
        (folder / f"{key}.bin").write_bytes(blob)
        item = dict(
            id=key,
            duration_us=int(ticks[-1]),
            frames=len(ticks),
            events=len(blob) // ACTION.size,
            sha256=hashlib.sha256(blob).hexdigest(),
            trace_sha256=digest(trace),
            screenshot_sha256=row["screenshot_sha256"],
        )
        if (play / "screen.steps").exists():
            log = (play / "screen.steps").read_bytes()
            frame_log.check(log, len(ticks), row["performance"]["frames"])
            cfg = load(play / "config.json")
            tuning = {
                "smooth_landings": False,
                "linked_fingers": False,
                "timing_history": False,
                **cfg["tuning"],
            }
            parameters = {"tuning": tuning, "threads": cfg["threads"]}
            if cfg.get("adapt_light"):
                parameters["adapt_light"] = True
            if runtime and runtime != parameters:
                raise ValueError("Trial controllers differ")
            runtime = parameters
            (folder / f"{key}.steps").write_bytes(log)
            item.update(
                first_frame_us=round(origin * 1e6),
                steps_sha256=hashlib.sha256(log).hexdigest(),
                controller_frames=row["performance"]["frames"],
                observed_frames=sum(bool(step & frame_log.OBSERVE) for step in log),
            )
        if source["settings"].get("hands"):
            with trace.open() as log:
                air = encode_air(map(json.loads, log), origin)
            (folder / f"{key}.air").write_bytes(air)
            item.update(hover_sha256=hashlib.sha256(air).hexdigest(), hover_samples=len(air) // AIR.size)
        if "dispatch" in row["performance"]:
            if (
                row["performance"]["stream_size"] != [960, 540]
                or row["performance"]["playfield_left_px"] != 0
            ):
                raise ValueError("Expected full 960 by 540 viewport")
            with trace.open() as log:
                sent = encode_sent(map(json.loads, log))
            check_sent(blob, sent)
            (folder / f"{key}.sent").write_bytes(sent)
            item["send_sha256"] = hashlib.sha256(sent).hexdigest()
        if movies:
            movie = movies / f"{key}.mp4"
            remux(play / "screen.h264", ticks, movie)
            item.update(movie_bytes=movie.stat().st_size, movie_sha256=digest(movie))
        items.append(item)
        print(key, item["events"], "events", item["frames"], "frames", flush=True)
    save_json(folder / "index.json", dict(version=1, report_sha256=digest(report), charts=items, **runtime))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--movies", type=Path)
    a = p.parse_args()
    export(a.captures, a.report, a.folder, a.movies)
