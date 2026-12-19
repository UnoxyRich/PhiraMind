"""Run continuous offline play on one selected Android device. Dry run by default."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, astuple, replace
from pathlib import Path

import numpy as np
from PIL import Image

from . import frame_log
from .android import Bridge, Phase, Touch, in_game_app
from .chords import MODEL as CHORD_MODEL
from .chords import Chords
from .controller import Tuning, distance
from .dispatch import Dispatch
from .judgment import controller_for
from .screen import (
    ExitProgress,
    MotionGate,
    ProgressGate,
    Viewport,
    bright_playhead,
    departing_hud,
    paused_visible,
    results_visible,
    song_visible,
    start_point,
)
from .spec import HOLD, SUSTAIN
from .timing import Timing
from .vision import Perception

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "policy.onnx"
FITTED_TIMING = DEFAULT_MODEL.with_name("timing.npz")
DEFAULT_TIMING = None
# Keep the original Tuning defaults for old trace files and controlled ablations.
# All user-facing launchers use this pair of validated two-hand configurations.
FIXED = Tuning(
    hands=True,
    anatomical=True,
    anticipate=True,
    smooth_landings=True,
    linked_fingers=True,
    timing_history=True,
    merge_flicks=True,
    drag_confidence=0.77,
)
LEARNED = replace(FIXED, threshold=0.30, q_margin=-0.025, refractory=0.065)
DEFAULTS = LEARNED if DEFAULT_TIMING else FIXED

# One wall-clock limit for every chart, including extended arrangements.
DEFAULT_DURATION = 900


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
    # An attached UI can independently fade the pause bars down to 20%
    # while leaving all score digits bright. Require two flat, isolated
    # strokes. Never accept a dim score and a dim icon together.
    dim = (bars >= 36) & (bars < 118) & (bars - center > 26) & (np.abs(left - right) < 9)
    if np.any(dim) and not np.any(usable):
        surround = np.maximum(average(0.011, 0.015), average(0.044, 0.048))
        for channel in np.flatnonzero(dim & (bars - surround > 22)):
            a = strip[:, round(0.020 * w) : round(0.025 * w), channel]
            b = strip[:, round(0.034 * w) : round(0.040 * w), channel]
            if max(a.std(), b.std()) < 9:
                usable[channel] = True
    if not np.any(usable):
        return False
    score = bgr[round(0.024 * h) : round(0.074 * h), round(0.829 * w) : round(0.989 * w)]
    for channel in np.argsort(center - bars):
        if usable[channel]:
            gray = score[:, :, channel]
            cutoff = min(196, bars[channel] * 0.83) if continuity and not dim[channel] else 196
            bright = (gray > cutoff).mean()
            if 0.049 < bright < 0.80 and gray.std() > 26:
                return True
    return False


def inset_hud_visible(field, motion):
    """Confirm the narrow HUD only inside an acquired moving playfield.

    A blue illustration and a white line can resemble both results buttons.
    Require the current playhead at its learned margin plus the matching
    pause bars and score. Never rescale the pixels passed to the policy.
    """
    if not motion.active or not motion.inset:
        return False
    left = motion.inset
    if not hud_visible(field[:, left:-left]):
        return False
    bar = bright_playhead(field)
    return bar is not None and abs(bar[0] - left) <= 1


class MotionEvidence:
    """Bridge a brief hidden HUD using the time course of a confident moving note.

    This can only extend a previously confirmed gameplay session. A single frame
    or a static lookalike on a menu cannot activate it.
    """

    def __init__(self):
        self.recent = []
        self.last_match = None

    def clear(self):
        self.recent.clear()
        self.last_match = None

    def supported(self, now):
        # Allow a short rest between moving notes or a stationary hold. This
        # grace interval never overrides a detected menu or a paused game.
        return self.last_match is not None and 0 <= now - self.last_match <= 0.45

    def update(self, now, intents):
        self.recent = [(t, items) for t, items in self.recent if 0 < now - t <= 0.096]
        current = [o for o in intents if o.score >= 0.58 and o.certainty >= 0.75 and -0.08 < o.eta < 0.48]
        found = False
        for t, items in self.recent:
            dt = now - t
            if dt < 0.026:
                continue
            for a in items:
                for b in current:
                    if (
                        a.kind == b.kind
                        and 0.33 * dt <= a.eta - b.eta <= 2.3 * dt + 0.012
                        and 0.005 < distance(a.x, a.y, b.x, b.y) < 0.205
                        and distance(a.landing_x, a.landing_y, b.landing_x, b.landing_y) < 0.075
                    ):
                        found = True
                        break
                if found:
                    break
            if found:
                break
        self.recent.append((now, current))
        if found:
            self.last_match = now
        return found


def tracking_body(intents, active):
    """Continue a previously acquired hold if its body is visible without a HUD."""
    return any(
        o.kind == SUSTAIN
        and o.score >= 0.6
        and o.certainty >= 0.78
        and any(c.kind == HOLD and distance(o.x, o.y, c.x, c.y) < 0.085 for c in active.values())
        for o in intents
    )


def quiet_exit(field, elapsed, since_hud, motion, active, *, unfinished=False):
    """A chart can move the same HUD elements in the middle of a song."""
    return (
        elapsed > 1.5
        and not motion
        and not active
        and departing_hud(field, require_progress=unfinished or since_hud >= 0.60)
    )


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
    vision = Perception(
        a.model, threads=a.threads, threshold=min(0.22, a.threshold), adapt_light=a.adapt_light
    )
    chords = Chords() if a.merge_flicks else None
    controller = controller_for(
        vision,
        Tuning(
            lead=a.lead_ms / 1000.0,
            refractory=a.repeat_ms / 1000.0,
            threshold=a.threshold,
            q_margin=a.q_margin,
            fingers=a.fingers,
            reach_limit=a.reach_limit,
            hands=a.hands,
            anticipate=a.anticipate,
            smooth_landings=a.smooth_landings,
            linked_fingers=a.linked_fingers,
            anatomical=a.anatomical,
            timing_history=a.timing_history,
            width_mm=a.width_mm,
            drag_confidence=a.drag_confidence,
            merge_flicks=a.merge_flicks,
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
    if chords:
        meta["chords_sha256"] = hashlib.sha256(CHORD_MODEL.read_bytes()).hexdigest()
    meta["tuning"] = asdict(controller.cfg)
    if controller.cfg.anatomical:
        from .body import MODEL as HAND_MODEL

        meta["hand_sha256"] = hashlib.sha256(HAND_MODEL.read_bytes()).hexdigest()
    (a.out / "config.json").write_text(json.dumps(meta, default=str, indent=2))
    recording = a.out / "screen.h264" if a.record else None
    start = time.monotonic()
    interruptions = 0
    first_hud = None
    last_hud = None
    last_play = None
    evidence = MotionEvidence()
    exit_progress = ExitProgress()
    progress = ProgressGate()
    if getattr(a, "lower_meter", False):
        from .lower_meter import LowerMotionGate

        meter_motion = LowerMotionGate()
    else:
        meter_motion = MotionGate()
    meter_frames = 0
    blocked = False
    motion_only_frames = 0
    frames, decisions, downs, max_fingers = 0, 0, 0, 0
    times = []
    last_check = 0.0
    seq = 0
    active = False
    steps = frame_log.FrameLog(a.record and a.details)
    with (
        (a.out / "trace.jsonl").open("w", buffering=1) as trace,
        Bridge(a.serial, server=a.server, control=a.touch, record=recording, size=a.size) as link,
    ):

        def release(f, *, emergency=True):
            steps.mark(f.seq, frame_log.RELEASE)
            events = controller.reset(f.pts)
            events = [viewport.contact(e) for e in events]
            sent = {}
            if dispatch:
                # A short gap in the HUD is still part of the performance.
                # Only a real pause, menu transition or shutdown needs an
                # immediate safety lift that bypasses ordinary dwell pacing.
                body = controller.hands.body if controller.cfg.anatomical else None
                sent["sent_us"] = dispatch.send(link, events, cleanup=emergency, body=body)
            elif a.touch:
                link.release_all()
            if a.details and controller.cfg.anatomical:
                sent["pose"] = controller.hands.body.snapshot()
            # Resetting even an empty hand clears visual tracks and changes
            # the next movement step. Keep the boundary for exact playback.
            if events or a.details:
                print(
                    json.dumps(
                        {
                            "seq": f.seq,
                            "pts": f.pts,
                            "ms": 0.0,
                            "events": [astuple(e) for e in events],
                            **sent,
                            "gestures": [],
                            "cleanup": True,
                        }
                    ),
                    file=trace,
                )

        first = link.next(timeout=10.0)
        viewport = Viewport(*link.shape)
        dispatch = Dispatch(viewport, controller.cfg) if a.touch and controller.hands else None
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
            paused = paused_visible(field)
            if not valid and not blocked and not paused:
                valid = inset_hud_visible(field, meter_motion)
            if (
                a.start
                and not valid
                and not paused
                and not blocked
                and (last_hud is None or progress.active)
                and f.pts - first.pts > 1.5
                and progress.update(field, f.pts)
                and not song_visible(f.bgr)
                and not results_visible(f.bgr)
            ):
                valid = True
                meter_frames += 1
            preview = None
            preview_start_time = time.monotonic()
            if (
                a.start
                and not valid
                and not paused
                and not blocked
                and (last_hud is None or meter_motion.active)
                and f.pts - first.pts > 1.5
                and meter_motion.update(field, f.pts)
                and not song_visible(f.bgr)
                and not results_visible(f.bgr)
            ):
                if not meter_motion.active:
                    steps.mark(f.seq, frame_log.OBSERVE)
                    preview = vision.observe(field, f.pts)
                    if evidence.update(f.pts, preview):
                        meter_motion.confirm()
                if meter_motion.active:
                    valid = True
                    meter_frames += 1
            if valid and not paused:
                exit_progress.update(field, f.pts)
                if first_hud is None:
                    first_hud = f.pts
                last_hud = last_play = f.pts
                blocked = False
            if last_hud is None:
                if f.pts - first.pts > a.wait:
                    raise TimeoutError(
                        "No gameplay HUD detected. Open a local song and check the aspect ratio."
                    )
                continue
            exiting = (
                not valid
                and not blocked
                and quiet_exit(
                    field,
                    f.pts - first_hud,
                    f.pts - last_hud,
                    evidence.supported(f.pts),
                    controller.active,
                    unfinished=exit_progress.unfinished(f.pts),
                )
            )
            if paused or exiting or (not valid and (results_visible(f.bgr) or song_visible(f.bgr))):
                if not blocked:
                    steps.mark(f.seq, frame_log.CLEAR)
                    vision.reset()
                    evidence.clear()
                blocked = True
            now = time.monotonic() if preview is None else preview_start_time
            intents = []
            if not blocked and f.pts - last_play <= 20:
                steps.mark(f.seq, frame_log.OBSERVE)
                intents = preview if preview is not None else vision.observe(field, f.pts)
                if (
                    preview is not None
                    or evidence.update(f.pts, intents)
                    or (not valid and tracking_body(intents, controller.active))
                ):
                    last_play = f.pts
            if blocked or (f.pts - last_play > 0.12 and not evidence.supported(f.pts)):
                if active:
                    release(f, emergency=blocked)
                    active = False
                if f.pts - last_play > 5.7 and (
                    results_visible(f.bgr) or song_visible(f.bgr) or f.pts - last_play > 20
                ):
                    break
                continue
            if frames and not active:
                interruptions += 1
            active = True
            motion_only_frames += int(f.pts - last_hud > 0.12)
            marks = chords.scores(vision.frames[-1][1], intents) if chords and intents else ()
            steps.mark(f.seq, frame_log.ACT)
            events = [viewport.contact(e) for e in controller.update(f.pts, intents, overlaps=marks)]
            sent = {}
            if dispatch and events:
                body = controller.hands.body if controller.cfg.anatomical else None
                sent["sent_us"] = dispatch.send(link, events, body=body)
            elif a.touch:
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
                **sent,
                "events": [astuple(e) for e in events],
            }
            if a.details:
                row["intents"] = [astuple(o) for o in intents]
                if controller.cfg.anatomical:
                    row["pose"] = controller.hands.body.snapshot()
                if controller.hands:
                    hovering = controller.hands.hovering(f.pts, controller.active)
                    if hovering:
                        row["hover"] = [
                            [i, round(viewport.contact(Touch(Phase.DOWN, i, x, y)).x, 6), round(y, 6)]
                            for i, x, y in hovering
                        ]
                if marks:
                    row["overlaps"] = marks
                sweeps = [key for key, c in controller.active.items() if c.sweep and c.start == f.pts]
                if sweeps:
                    row["hold_flicks"] = sweeps
            print(json.dumps(row, separators=(",", ":")), file=trace)
            if frames % 600 == 1:
                print(
                    f"{frames} frames, {decisions} decisions, {downs} downs, {max_fingers} fingers, {np.median(times):.2f} ms median",
                    flush=True,
                )
        release(link.latest)
        steps.save(a.out)
        summary = {
            "stream_size": list(link.shape),
            "playfield_left_px": viewport.left,
            "interruptions": interruptions,
            "motion_only_frames": motion_only_frames,
            "meter_frames": meter_frames,
            "frames": frames,
            "decisions": decisions,
            "downs": downs,
            "peak_contacts": max_fingers,
            "latency_ms": np.round(np.percentile(times, [50, 95, 99]), 3).tolist() if times else [],
            "elapsed_s": round(time.monotonic() - start, 3),
            "touch": a.touch,
        }
        if meter_motion.active:
            summary["content_inset_px"] = meter_motion.inset
        if dispatch:
            summary["dispatch"] = dispatch.stats()
        if controller.cfg.anatomical:
            summary["anatomical"] = dict(controller.hands.stats)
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
        help="Increase for more conservative learned timing",
    )
    p.add_argument(
        "--confirm-holds",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.confirm_holds,
        help="Confirm a hold head before starting a sustained contact",
    )
    p.add_argument(
        "--reach-limit",
        type=float,
        default=DEFAULTS.reach_limit,
        help="Limit fingertip travel between contacts in screen widths/s, zero disables the limit",
    )
    p.add_argument(
        "--anticipate",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.anticipate,
        help="Keep a finger available for the next visible notes when planning two hands",
    )
    p.add_argument(
        "--smooth-landings",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.smooth_landings,
        help="Limit the last approach step using fingertip speed, heading and pad radius",
    )
    p.add_argument(
        "--timing-history",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.timing_history,
        help="Use motion history for cue timing and overlapping holds and flicks",
    )
    p.add_argument(
        "--linked-fingers",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.linked_fingers,
        help="Keep airborne fingers on the same hand within reach of one another",
    )
    p.add_argument(
        "--anatomical",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.anatomical,
        help="Require a reachable articulated pose before making each touch",
    )
    p.add_argument(
        "--hands",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.hands,
        help="Plan two hands with travel, lift, ordering and span constraints",
    )
    p.add_argument(
        "--width-mm",
        type=float,
        default=DEFAULTS.width_mm,
        help="Physical width of the active landscape playfield in mm, for two-hand planning",
    )
    p.add_argument(
        "--merge-flicks",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.merge_flicks,
        help="Use one continuous stroke for overlapping flick and press cues",
    )
    p.add_argument(
        "--drag-confidence",
        type=float,
        default=DEFAULTS.drag_confidence,
        help="Require motion evidence or a nearby drag below this peak confidence",
    )
    p.add_argument(
        "--repeat-ms",
        type=float,
        help="Minimum gap between gestures at the same location in milliseconds",
    )
    p.add_argument("--fingers", type=int, choices=range(1, 11), default=DEFAULTS.fingers)
    p.add_argument(
        "--lead-ms", type=float, default=1000 * DEFAULTS.lead, help="Lead for fixed timing, in ms"
    )
    p.add_argument(
        "--threshold",
        type=float,
        help="Minimum vision confidence, defaults to 0.48 for fixed or 0.30 for learned timing",
    )


def policy_args(parser, argv=None):
    args = parser.parse_args(argv)
    args.anatomical = args.anatomical and args.hands
    if args.anatomical and args.fingers > 8:
        parser.error("The tabletop profile uses up to eight fingers. Thumbs remain off the glass.")
    profile = LEARNED if args.timing else FIXED
    if args.threshold is None:
        args.threshold = profile.threshold
    if args.q_margin is None:
        args.q_margin = profile.q_margin
    if args.repeat_ms is None:
        args.repeat_ms = 1000 * profile.refractory
    if not 0 < args.threshold < 1 or not 0 <= args.lead_ms <= 150:
        parser.error("Use a confidence between zero and one, and a lead from 0 to 150 ms")
    if not 110 <= args.width_mm <= 360:
        parser.error("Playfield width must be between 110 and 360 mm")
    if not 0 <= args.drag_confidence <= 1:
        parser.error("Use a drag confidence between zero and one")
    if not 0 <= args.repeat_ms <= 250:
        parser.error("Use a repeat interval from 0 to 250 ms")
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
    p.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION,
        help="Session limit in seconds, including loading",
    )
    p.add_argument(
        "--adapt-light",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize bright, low-contrast fields before estimating contacts",
    )
    p.add_argument(
        "--lower-meter",
        action="store_true",
        help="Look for a bottom playhead with score digits when the pause icon is hidden",
    )
    p.add_argument("--wait", type=float, default=45.0)
    p.add_argument("--size", type=int, default=960)
    p.add_argument("--threads", type=int, default=1)
    add_policy_options(p)
    run(policy_args(p))


if __name__ == "__main__":
    main()
