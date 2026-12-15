"""Run continuous offline play on one selected Android device. Dry run by default."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, astuple
from pathlib import Path

import numpy as np
from PIL import Image

from .android import Bridge, Phase, Touch, in_game_app
from .controller import Controller, Tuning
from .screen import Viewport, results_visible, song_visible, start_point
from .timing import Timing
from .vision import Perception

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "policy.onnx"
FITTED_TIMING = DEFAULT_MODEL.with_name("timing.npz")
DEFAULT_TIMING = None


def hud_visible(bgr, continuity=False):
    """Conservative gameplay gate based on the on-screen pause bars and score."""
    h, w = bgr.shape[:2]
    if w < h or w < 320:
        return False
    strip = bgr[round(0.039 * h) : round(0.073 * h)]

    def average(left, right):
        return strip[:, round(left * w) : round(right * w)].mean(axis=(0, 1))

    left, right = average(0.020, 0.025), average(0.034, 0.040)
    center = average(0.028, 0.032)
    # Shaders can tint both HUD elements. Look for the two separated bars and
    # thin high-contrast digits on a shared channel rather than requiring white.
    bars = np.minimum(left, right)
    usable = (bars >= 190) & (bars - center >= 42) & (np.abs(left - right) < 34)
    if continuity:
        # During a red-to-blue fade both channels can dip below the initial
        # brightness threshold. Require flat, symmetric bars and matching digits.
        for channel in np.flatnonzero(
            (bars >= 118) & (bars - center >= 68) & (np.abs(left - right) < 12) & ~usable
        ):
            a = strip[:, round(0.020 * w) : round(0.025 * w), channel]
            b = strip[:, round(0.034 * w) : round(0.040 * w), channel]
            if a.std() < 15 and b.std() < 15:
                usable[channel] = True
    if not np.any(usable):
        return False
    score = bgr[round(0.024 * h) : round(0.074 * h), round(0.829 * w) : round(0.989 * w)]
    for channel in np.argsort(center - bars):
        if usable[channel]:
            gray = score[:, :, channel]
            cutoff = min(196, bars[channel] * 0.83) if continuity else 196
            bright = (gray > cutoff).mean()
            if 0.049 < bright < 0.80 and gray.std() > 26:
                return True
    return False


def preview_start(link, which):
    """A single requested tap in an already open local song or results view."""
    check = {"play": song_visible, "retry": results_visible}[which]
    if not check(link.latest.bgr):
        raise ValueError(f"Cannot confirm the {which} button. Start the song manually and omit --start.")
    x, y = start_point(*link.shape, which)
    link.send(Touch(Phase.DOWN, 0, x, y))
    time.sleep(0.065)
    link.send(Touch(Phase.UP, 0, x, y))


def run(a):
    vision = Perception(a.model, threads=a.threads, threshold=min(0.22, a.threshold))
    controller = Controller(
        Tuning(
            lead=a.lead_ms / 1000.0,
            threshold=a.threshold,
            q_margin=a.q_margin,
            fingers=a.fingers,
            reach_limit=a.reach_limit,
            confirm_holds=a.confirm_holds,
        ),
        timing=Timing(a.timing) if a.timing else None,
    )
    if a.start and not a.touch:
        raise ValueError("Automated start requires --touch")
    a.out.mkdir(exist_ok=False, parents=True)
    meta = vars(a).copy()
    meta.pop("serial", None)
    meta["model_sha256"] = hashlib.sha256(a.model.read_bytes()).hexdigest()
    if a.timing:
        meta["timing_sha256"] = hashlib.sha256(a.timing.read_bytes()).hexdigest()
    meta["tuning"] = asdict(controller.cfg)
    (a.out / "config.json").write_text(json.dumps(meta, default=str, indent=2))
    recording = a.out / "screen.h264" if a.record else None
    start = time.monotonic()
    interruptions = 0
    last_hud = None
    frames, decisions, downs, max_fingers = 0, 0, 0, 0
    times = []
    last_check = 0.0
    seq = 0
    active = False
    with (
        (a.out / "trace.jsonl").open("w", buffering=1) as trace,
        Bridge(a.serial, server=a.server, control=a.touch, record=recording, size=a.size) as link,
    ):

        def release(f):
            events = controller.reset()
            if a.touch:
                link.release_all()
            if events:
                print(
                    json.dumps(
                        {
                            "seq": f.seq,
                            "pts": f.pts,
                            "ms": 0.0,
                            "events": [astuple(viewport.contact(e)) for e in events],
                            "gestures": [],
                            "cleanup": True,
                        }
                    ),
                    file=trace,
                )

        first = link.next(timeout=10.0)
        viewport = Viewport(*link.shape)
        if a.start:
            if hud_visible(first.bgr):
                raise ValueError("Already in gameplay. Omit --start")
            preview_start(link, a.start)
        while time.monotonic() - start < a.duration:
            f = link.next(seq)
            seq = f.seq
            now = time.monotonic()
            if now - last_check > 1.0:
                if not in_game_app(a.serial):
                    raise RuntimeError("Phira lost foreground")
                last_check = now
            if time.monotonic() - f.received > 0.07:
                continue
            field = viewport.crop(f.bgr)
            valid = hud_visible(field, continuity=last_hud is not None and f.pts - last_hud < 0.5)
            if valid:
                last_hud = f.pts
            if last_hud is None:
                if f.pts - first.pts > a.wait:
                    raise TimeoutError(
                        "No gameplay HUD detected. Open a local song and check the aspect ratio."
                    )
                continue
            if not valid and f.pts - last_hud > 0.12:
                if active:
                    release(f)
                    vision.reset()
                    active = False
                if f.pts - last_hud > 5.7 and (
                    results_visible(f.bgr) or song_visible(f.bgr) or f.pts - last_hud > 20
                ):
                    break
                continue
            if frames and not active:
                interruptions += 1
            active = True
            now = time.monotonic()
            intents = vision.observe(field, f.pts)
            events = [viewport.contact(e) for e in controller.update(f.pts, intents)]
            if a.touch:
                for e in events:
                    link.send(e)
            elapsed = 1000 * (time.monotonic() - now)
            frames += 1
            times.append(elapsed)
            decisions += len(controller.debug)
            downs += sum(e.phase == Phase.DOWN for e in events)
            max_fingers = max(max_fingers, len(controller.active))
            row = {
                "seq": seq,
                "pts": f.pts,
                "ms": round(elapsed, 3),
                "gestures": controller.debug,
                "events": [astuple(e) for e in events],
            }
            if a.details:
                row["intents"] = [astuple(o) for o in intents]
            print(json.dumps(row, separators=(",", ":")), file=trace)
            if frames % 600 == 1:
                print(
                    f"{frames} frames, {decisions} decisions, {downs} downs, {max_fingers} fingers, {np.median(times):.2f} ms median",
                    flush=True,
                )
        release(link.latest)
        summary = {
            "stream_size": list(link.shape),
            "playfield_left_px": viewport.left,
            "interruptions": interruptions,
            "frames": frames,
            "decisions": decisions,
            "downs": downs,
            "peak_contacts": max_fingers,
            "latency_ms": np.round(np.percentile(times, [50, 95, 99]), 3).tolist() if times else [],
            "elapsed_s": round(time.monotonic() - start, 3),
            "touch": a.touch,
        }
        print(json.dumps(summary), flush=True)
        (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
        if a.record:
            Image.fromarray(link.latest.bgr[:, :, ::-1]).save(a.out / "last.png")
    return summary


def add_policy_options(p):
    """One set of model and control options across the player, demo and benchmark."""
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    timing = p.add_mutually_exclusive_group()
    timing.add_argument(
        "--timing",
        nargs="?",
        const=FITTED_TIMING,
        type=Path,
        help="Use learned wait/touch decisions, optionally specifying a .npz file",
    )
    timing.add_argument(
        "--fixed", dest="timing", action="store_const", const=None, help="Use a fixed lead time"
    )
    p.set_defaults(timing=DEFAULT_TIMING)
    p.add_argument(
        "--q-margin",
        type=float,
        default=Tuning().q_margin,
        help="Increase for more conservative learned timing",
    )
    p.add_argument(
        "--confirm-holds",
        action=argparse.BooleanOptionalAction,
        default=Tuning().confirm_holds,
        help="Confirm a hold head before starting a sustained contact",
    )
    p.add_argument(
        "--reach-limit",
        type=float,
        default=Tuning().reach_limit,
        help="Limit fingertip travel between contacts in screen widths/s, zero disables the limit",
    )
    p.add_argument("--fingers", type=int, choices=range(1, 11), default=Tuning().fingers)
    p.add_argument(
        "--lead-ms", type=float, default=1000 * Tuning().lead, help="Lead for fixed timing, in ms"
    )
    p.add_argument(
        "--threshold",
        type=float,
        help="Minimum vision confidence, defaults to 0.48 for fixed or 0.22 for learned timing",
    )


def policy_args(parser, argv=None):
    args = parser.parse_args(argv)
    if args.threshold is None:
        args.threshold = 0.22 if args.timing else Tuning().threshold
    if not 0 < args.threshold < 1 or not 0 <= args.lead_ms <= 150:
        parser.error("Use a confidence between zero and one, and a lead from 0 to 150 ms")
    if not np.isfinite(args.q_margin) or not np.isfinite(args.reach_limit) or args.reach_limit < 0:
        parser.error("Use a finite margin and nonnegative reach limit")
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", required=True)
    p.add_argument("--server", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--touch", action="store_true", help="Send real multi-finger screen contacts")
    p.add_argument(
        "--start", choices=("play", "retry"), help="Press Play on an open local song or Retry on results"
    )
    p.add_argument("--record", action="store_true", help="Store screen stream locally in this run")
    p.add_argument("--details", action="store_true", help="Include model outputs for offline diagnostics")
    p.add_argument("--duration", type=float, default=360.0)
    p.add_argument("--wait", type=float, default=45.0)
    p.add_argument("--size", type=int, default=960)
    p.add_argument("--threads", type=int, default=1)
    add_policy_options(p)
    run(policy_args(p))


if __name__ == "__main__":
    main()
