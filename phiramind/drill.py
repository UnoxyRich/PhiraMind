"""Make a self-contained original offline calibration chart and synthesized soundtrack."""

from __future__ import annotations

import argparse
import io
import json
import math
import wave
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import yaml

BPM = 120
BEAT = 60 / BPM
UNIT = 32 / BEAT
KINDS = {"tap": 1, "hold": 3, "drag": 2, "flick": 4}


def event(t, u, a, b, c=0, d=0):
    return {
        "startTime": round(t * UNIT),
        "endTime": round(u * UNIT),
        "start": a,
        "end": b,
        "start2": c,
        "end2": d,
    }


def pattern(variant="mixed"):
    rng = np.random.default_rng(299)
    seq = []

    def add(t, x, kind="tap", length=0, below=False):
        seq.append((t, x, kind, length, below))

    for i in range(16):
        add(2 + i * 0.5, [0.24, 0.43, 0.62, 0.80, 0.56, 0.30, 0.7, 0.36][i % 8])
    for i in range(8):
        add(10 + i * 0.5, 0.22 + i * 0.02)
        add(10 + i * 0.5, 0.78 - i * 0.02)
    for i in range(4):
        add(14 + i * 1.5, 0.28 if i % 2 == 0 else 0.72, "hold", 1.15)
        add(14 + i * 1.5 + 0.5, 0.72 if i % 2 == 0 else 0.28)
    for i in range(8):
        add(20 + i * 0.5, 0.24 + 0.5 * (i % 2), "flick")
    for i in range(32):
        add(24 + i * 0.125, 0.5 - 0.28 * math.cos(i * math.pi / 8), "drag")
    if variant == "mixed":
        for i in range(48):
            t = 28 + i * 0.25
            add(
                t,
                rng.uniform(0.18, 0.4) if i % 2 == 0 else rng.uniform(0.6, 0.82),
                "flick" if i % 7 == 5 else "tap",
                below=(i // 12) % 2 == 1,
            )
        for i in range(8):
            t = 40 + i * 1.5
            left = bool(i % 2)
            add(t, 0.24 if left else 0.76, "hold", 1.25)
            for j in range(4):
                add(
                    t + 0.25 * j,
                    0.68 + 0.06 * math.sin(j) if left else 0.32 - 0.06 * math.sin(j),
                    ["tap", "tap", "drag", "flick"][j],
                    below=i % 3 == 0,
                )
    return seq


def chart(seq, mixed):
    duration = 55 if mixed else 31
    poses = (
        [
            (0, 0.75, 0),
            (27, 0.75, 0),
            (28, 0.55, 0),
            (31, 0.52, 19),
            (34, 0.45, -18),
            (37, 0.51, 22),
            (40, 0.51, 0),
            (43, 0.57, -23),
            (46, 0.55, 26),
            (49, 0.47, -12),
            (52, 0.7, 0),
            (60, 0.7, 0),
        ]
        if mixed
        else [(0, 0.75, 0), (60, 0.75, 0)]
    )
    above, below = [], []
    for t, x, kind, length, down in seq:
        (below if down else above).append(
            {
                "time": round(t * UNIT),
                "type": KINDS[kind],
                "holdTime": round(length * UNIT),
                "positionX": (x - 0.5) * 160 / 9,
                "speed": 1,
                "floorPosition": t * 2.15,
            }
        )
    line = {
        "bpm": BPM,
        "notesAbove": above,
        "notesBelow": below,
        "judgeLineMoveEvents": [
            event(t, u, 0.5, 0.5, 1 - y, 1 - z)
            for (t, y, _), (u, z, _) in zip(poses, poses[1:], strict=False)
        ],
        "judgeLineRotateEvents": [
            event(t, u, a, b) for (t, _, a), (u, _, b) in zip(poses, poses[1:], strict=False)
        ],
        "judgeLineDisappearEvents": [event(0, 60, 1, 1)],
        "speedEvents": [{"startTime": 0, "endTime": 60 * UNIT, "value": 2.15, "floorPosition": 0}],
    }
    return {"formatVersion": 3, "offset": 0, "judgeLineList": [line]}, duration


def music(seq, duration):
    rate = 44100
    song = np.zeros(rate * duration, dtype=np.float64)
    rng = np.random.default_rng(731)

    def tone(t, seconds, freq, gain, decay):
        at = round(t * rate)
        clock = np.arange(min(round(rate * seconds), len(song) - at)) / rate
        phase = 2 * np.pi * clock * freq
        env = np.minimum(1, clock * 400) * np.exp(-clock * decay)
        song[at : at + len(clock)] += (
            gain * env * (np.sin(phase) + 0.23 * np.sin(phase * 2.01) + 0.09 * np.sin(phase * 3))
        )

    for i in range((duration - 2) * 2):
        t = i * BEAT
        root = [45, 41, 48, 43][(i // 8) % 4]
        tone(t, 0.45, 440 * 2 ** ((root - 69) / 12), 0.21, 5)
        if i % 4 in (0, 2):
            tt = np.arange(9000) / rate
            song[round(t * rate) : round(t * rate) + len(tt)] += (
                0.42 * np.exp(-20 * tt) * np.sin(2 * np.pi * (51 * tt + 2.1 * (1 - np.exp(-60 * tt))))
            )
        noise = rng.normal(size=2800)
        at = round((t + 0.25) * rate)
        song[at : at + len(noise)] += 0.052 * noise * np.exp(-np.arange(len(noise)) / 500)
    for t, x, kind, hold, _ in seq:
        key = [69, 72, 74, 76, 79, 81, 84][min(6, int(x * 7))]
        tone(
            t,
            0.65 + hold,
            440 * 2 ** ((key - 69) / 12),
            0.16 if kind != "drag" else 0.085,
            6 / (1 + hold * 3),
        )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.tanh(song) * 29000).astype("<i2").tobytes())
    return buf.getvalue()


def cover(mixed):
    from PIL import Image

    x, y = np.meshgrid(np.linspace(-1.6, 1.6, 960), np.linspace(-0.9, 0.9, 540))
    r = np.sqrt((x - 0.42) ** 2 + (y + 0.15) ** 2)
    col = np.array([161, 211, 118] if mixed else [224, 154, 65])
    base = np.array([50, 29, 16]) + ((np.exp(-r * r * 1.8) * 0.68 + 0.1) * np.ones_like(x))[..., None] * col
    for i in range(10):
        a = i * 0.085 + 0.19
        wavefront = np.abs(r - a - (0.035 * np.sin(4 * np.arctan2(y + 0.15, x - 0.42) + i * 0.45)))
        base += np.exp(-wavefront * 310)[..., None] * np.array([80, 80, 85])
    buffer = io.BytesIO()
    Image.fromarray(np.clip(base[:, :, ::-1], 0, 255).astype("uint8")).save(buffer, format="PNG")
    return buffer.getvalue()


def build(path: Path, variant="mixed"):
    seq = pattern(variant)
    mixed = variant == "mixed"
    raw, duration = chart(seq, mixed)
    info = {
        "name": "Slipstream" if mixed else "Stillwater",
        "level": "PM 02" if mixed else "PM 01",
        "difficulty": 7 if mixed else 3,
        "charter": "PhiraMind",
        "composer": "PhiraMind",
        "illustrator": "PhiraMind",
        "chart": "notes.json",
        "music": "pulse.wav",
        "illustration": "cover.png",
        "format": "pgr",
        "backgroundDim": 0.72,
        "previewStart": 2.0,
        "previewEnd": 15.0,
        "intro": "Offline visual timing and multi-touch calibration.",
    }
    path.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr("info.yml", yaml.safe_dump(info))
        zf.writestr("notes.json", json.dumps(raw))
        zf.writestr("pulse.wav", music(seq, duration))
        zf.writestr("cover.png", cover(mixed))
    return len(seq)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--variant", choices=["mixed", "flat"], default="mixed")
    args = p.parse_args()
    print(build(args.output, args.variant), "notes")
