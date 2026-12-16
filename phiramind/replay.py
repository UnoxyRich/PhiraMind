"""Render an annotated replay from a local --touch --record run.

The compositor is offline. Its overlay never enters the policy's observation.
Requires ffmpeg for H.264 output. A soundtrack can be supplied separately.
"""

from __future__ import annotations

import argparse
import functools
import json
import shutil
import subprocess
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .android import Phase
from .hands import label as finger_name
from .kinematics import describe
from .spec import NAMES

INK = (10, 18, 26)
WHITE = (240, 247, 251)
MUTED = (147, 168, 185)
RULE = (38, 57, 70)
MINT = (90, 233, 194)
COLORS = [(115, 197, 255), (94, 231, 193), (255, 122, 122), (255, 211, 107)]
W, H, LEFT, TOP = 1280, 720, 28, 78


@functools.lru_cache
def font(size, style="body"):
    apple = Path("/System/Library/Fonts")
    if style == "mono":
        options = [(apple / "Menlo.ttc", 0), ("DejaVuSansMono.ttf", 0), ("consola.ttf", 0)]
    else:
        index = {"body": 5, "bold": 0, "medium": 2}[style]
        options = [
            (apple / "Avenir Next.ttc", index),
            ("DejaVuSans-Bold.ttf" if style == "bold" else "DejaVuSans.ttf", 0),
            ("Arial.ttf", 0),
        ]
    for path, index in options:
        try:
            return ImageFont.truetype(str(path), size, index=index)
        except OSError:
            pass
    return ImageFont.load_default(size)


def label(draw, x, y, text, size=15, color=WHITE, style="body", right=False):
    draw.text((x, y), str(text), font=font(size, style), fill=color, anchor="rm" if right else "lm")


def template(title, subtitle, show_hover=False):
    image = Image.new("RGB", (W, H), INK)
    d = ImageDraw.Draw(image)
    for i, h in enumerate([10, 22, 35, 17, 27]):
        x = LEFT + 8 * i
        d.rounded_rectangle((x, 38 - h / 2, x + 4, 38 + h / 2), 2, fill=MINT)
    label(d, 80, 39, "PhiraMind", 28, WHITE, "bold")
    label(d, 265, 40, title, 20, WHITE, "medium")
    label(d, 980, 40, subtitle, 14, MUTED, "mono", True)
    label(d, 1020, 40, "TOUCH TELEMETRY", 14, MINT, "mono")
    d.line((1004, 78, 1004, 618), RULE, 1)
    d.rectangle((27, 77, 988, 618), outline=RULE)
    label(d, 1020, 97, "GESTURES", 14, MUTED, "mono")
    for i in range(4):
        y = 210 + 48 * i
        d.rounded_rectangle((1020, y - 6, 1032, y + 6), 3, fill=COLORS[i])
        label(d, 1047, y, NAMES[i].capitalize(), 19, WHITE, "medium")
    d.line((1020, 391, 1252, 391), RULE, 1)
    label(d, 1020, 420, "CONTACTS", 14, MUTED, "mono")
    label(d, 1020, 524, "MODEL + CONTROL", 14, MUTED, "mono")
    label(d, 1020, 600, "Median over 60 frames", 14, MUTED)
    label(d, LEFT, 651, "Touch history", 17, WHITE, "medium")
    label(d, LEFT, 679, "Last 4 seconds", 14, MUTED)
    label(
        d, 1020, 651, "Solid rings show touches" if show_hover else "Recorded inputs", 16, WHITE, "medium"
    )
    label(d, 1020, 679, "Dashed rings show plans" if show_hover else "Overlay added after play", 14, MUTED)
    return image


@dataclass
class Stroke:
    finger: int
    kind: int
    start: float
    end: float | None = None
    points: deque = field(default_factory=deque)
    combined: bool = False


def fitted_region(size):
    """Letterbox the full display inside the replay panel, preserving its aspect ratio."""
    w, h = size
    scale = min(960 / w, 540 / h)
    width, height = round(w * scale), round(h * scale)
    return LEFT + (960 - width) // 2, TOP + (540 - height) // 2, width, height


class Overlay:
    def __init__(self, rows, base):
        self.base = base
        self.region = fitted_region((960, 540))
        self.pending = deque(rows)
        self.contacts = {}
        self.strokes = deque()
        self.latency = deque(maxlen=60)
        self.counts = [0] * 4
        self.spark = [-10.0] * 4
        self.peak = 0
        self.slots = sorted(
            {e[1] for r in rows for e in r["events"]}, key=lambda f: f + 1 if f % 2 else -1 - f
        )
        self.hover = []
        self.last_update = -float("inf")

    def update(self, t):
        while self.pending and self.pending[0]["pts"] <= t:
            row = self.pending.popleft()
            ts = self.last_update = row["pts"]
            self.hover = row.get("hover", [])
            if not row.get("cleanup"):
                self.latency.append(row["ms"])
            kinds = {}
            for k, f, *_ in row["gestures"]:
                self.counts[k] += 1
                self.spark[k] = ts
                kinds[f] = k
            for phase, f, x, y in row["events"]:
                if phase == Phase.DOWN:
                    s = Stroke(f, kinds[f], ts, combined=f in row.get("hold_flicks", ()))
                    self.contacts[f] = s
                    self.strokes.append(s)
                s = self.contacts[f]
                left, top, width, height = self.region
                s.points.append((ts, left + round(x * (width - 1)), top + round(y * (height - 1))))
                if phase == Phase.UP:
                    s.end = ts
                    del self.contacts[f]
                self.peak = max(self.peak, len(self.contacts))
        while self.strokes and self.strokes[0].end is not None and self.strokes[0].end < t - 4:
            self.strokes.popleft()

    def paint(self, frame, t):
        self.region = fitted_region(frame.size)
        self.update(t)
        canvas = self.base.copy()
        left, top, width, height = self.region
        if frame.size != (width, height):
            frame = frame.resize((width, height), Image.Resampling.LANCZOS)
        canvas.paste(frame, (left, top))
        d = ImageDraw.Draw(canvas, "RGBA")
        label(d, 1018, 153, sum(self.counts), 54, WHITE, "bold")
        for i in range(4):
            bright = t - self.spark[i] < 0.15
            label(
                d,
                1249,
                210 + 48 * i,
                f"{self.counts[i]:03}",
                21,
                COLORS[i] if bright else WHITE,
                "mono",
                True,
            )
        label(d, 1020, 463, f"{len(self.contacts)} down", 24, WHITE, "medium")
        label(d, 1251, 463, f"{self.peak} peak", 15, MUTED, "mono", True)
        label(
            d,
            1020,
            566,
            (f"{np.median(self.latency):.2f} ms" if self.latency else "—"),
            25,
            WHITE,
            "medium",
        )
        step = min(14, 56 / max(1, len(self.slots)))
        for i, f in enumerate(self.slots):
            y = round(666 + (i - (len(self.slots) - 1) * 0.5) * step)
            d.line((202, y, 986, y), RULE, 2)
            label(d, 165, y, finger_name(f), 11 if step >= 11 else 8, MUTED, "mono")
        # Display plans only while current. Never look ahead to a future press.
        if t - self.last_update < 0.07:
            for f, u, v in self.hover:
                x, y = left + round(u * (width - 1)), top + round(v * (height - 1))
                box = (x - 16, y - 16, x + 16, y + 16)
                d.ellipse(box, fill=(*INK, 85))
                for angle in range(0, 360, 36):
                    d.arc(box, angle, angle + 20, fill=(*WHITE, 208), width=2)
                d.text((x, y), finger_name(f), font=font(12, "mono"), fill=(*WHITE, 235), anchor="mm")
        for s in self.strokes:
            y = round(666 + (self.slots.index(s.finger) - (len(self.slots) - 1) * 0.5) * step)
            color = COLORS[s.kind]
            t1 = s.end if s.end is not None else t
            if t1 < t - 4:
                continue
            left = max(202, 986 - round((t - s.start) * 196))
            right = 986 - round((t - t1) * 196)
            d.line((left, y, max(left + 1, right), y), color, max(2, round(step * 0.48)))
            if t - t1 > 0.16:
                continue
            while len(s.points) > 1 and s.points[1][0] < t - 0.19:
                s.points.popleft()
            opacity = max(0, 1 - (t - t1) / 0.16)
            last = None
            for when, x, y in s.points:
                if last:
                    a = round(205 * opacity * max(0, 1 - (t - when) / 0.22))
                    d.line((*last, x, y), (*INK, a), 8)
                    d.line((*last, x, y), (*color, a), 5)
                last = x, y
            x, y = last
            radius = 17 + round(11 * (1 - opacity))
            box = (x - radius, y - radius, x + radius, y + radius)
            d.ellipse(box, fill=(*INK, round(216 * opacity)), outline=(*INK, round(210 * opacity)), width=5)
            d.ellipse(box, outline=(*color, round(250 * opacity)), width=3)
            if s.combined:
                r = radius + 5
                d.ellipse((x - r, y - r, x + r, y + r), outline=(*COLORS[2], round(240 * opacity)), width=2)
            d.text(
                (x, y),
                finger_name(s.finger),
                font=font(14, "mono"),
                fill=(*WHITE, round(255 * opacity)),
                anchor="mm",
            )
        return canvas


def timestamps(directory):
    seq, pts, _ = np.loadtxt(directory / "screen.pts", ndmin=2).T
    if not len(pts) or np.any(np.diff(pts) < 0) or np.any(np.diff(seq) != 1):
        raise ValueError("Recording must have continuous frame numbers and increasing timestamps")
    return pts


def recording(path, pts, times):
    """Sample the most recent actual frame at the specified presentation times."""
    with av.open(str(path / "screen.h264")) as video:
        stream = video.decode(video=0)
        frame = None
        index = -1
        for target in times:
            desired = max(0, int(pts.searchsorted(target, side="right")) - 1)
            if desired > index:
                while index < desired:
                    raw = next(stream, None)
                    if raw is None:
                        raise ValueError("Truncated H.264 stream")
                    index += 1
                frame = raw.to_image()
            yield target, frame


def render(a):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Replay rendering needs ffmpeg on PATH")
    summary = json.loads((a.run / "summary.json").read_text())
    if not summary.get("touch"):
        raise ValueError("Use a completed --touch --record session")
    with (a.run / "trace.jsonl").open() as source:
        rows = list(map(json.loads, source))
    if not rows:
        raise ValueError("Empty run")
    describe(rows)
    show_hover = not a.hide_approach and any(r.get("hover") for r in rows)
    if not show_hover:
        for r in rows:
            r.pop("hover", None)
    overlay = Overlay(rows, template(a.title, a.subtitle, show_hover))
    pts = timestamps(a.run)
    start = max(pts[0], rows[0]["pts"] - 1)
    end = pts[-1] + a.freeze
    times = np.arange(start, end, 1 / 60)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        "60",
        "-i",
        "pipe:0",
    ]
    if a.audio:
        delay = rows[0]["pts"] - start + a.audio_lag
        cmd += [
            "-itsoffset",
            str(delay),
            "-i",
            str(a.audio),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-af",
            "apad",
            "-shortest",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
        ]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(a.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            for i, (t, frame) in enumerate(recording(a.run, pts, times)):
                process.stdin.write(overlay.paint(frame, t).tobytes())
                if i % 600 == 0:
                    print(i, "/", len(times), flush=True)
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("Video export failed. Check the output path and ffmpeg installation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", default="Offline play")
    parser.add_argument(
        "--hide-approach", action="store_true", help="Show only contacts received by Android"
    )
    parser.add_argument("--subtitle", default="Android  /  screen capture")
    parser.add_argument("--audio", type=Path, help="Optional original audio to synchronize in post")
    parser.add_argument(
        "--audio-lag",
        type=float,
        default=0.0,
        help="Audio start relative to the first gameplay frame (seconds)",
    )
    parser.add_argument(
        "--freeze", type=float, default=2.0, help="Seconds to hold the final recorded frame"
    )
    render(parser.parse_args())
