"""Render a multi-camera film locally with the same WebGL scene and capture PTS as the viewer."""

import argparse
import base64
import math
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from .hand_export import TOOLS, select
from .hand_view import ASSETS, SCRIPTS, WEB, json_for_html, runtime


def shot(key, name, start, duration, rate, a, b, mode="solid"):
    return dict(key=key, name=name, start=start, duration=duration, rate=rate, a=a, b=b, mode=mode)


SHOTS = [
    shot("live-six", "Alternating taps", 17.90, 4, 1, [-19, 66, 0.93, 0, -4], [-5, 79, 0.98, 0, -5]),
    shot("live-six", "Tap during a hold", 19.38, 4, 0.25, [155, 32, 1.14, 0, -3], [181, 23, 1.13, 0, -10]),
    shot("live-two", "Index glide", 28.36, 4, 1, [0, 89.8, 0.97, 0, 0], [14, 76, 0.99, 0, 0]),
    shot("live-phone", "Hold and flick", 22.60, 3, 0.5, [124, 27, 1.04, 0, 0], [148, 40, 1.12, 0, -5]),
    shot("live-relay", "Four steady holds", 53.94, 3, 0.75, [-20, 59, 0.97, 0, 0], [4, 73, 1.05, 0, 0]),
    shot(
        "live-eight", "Eight on the glass", 78.60, 5, 0.125, [155, 44, 1.04, 0, -2], [181, 29, 1.16, 0, -8]
    ),
    shot(
        "live-eight",
        "Inside the chord",
        78.59,
        3,
        0.2,
        [-35, 43, 0.99, 0, -7],
        [15, 57, 1.04, 0, -7],
        "xray",
    ),
    shot("live-six", "Back to full speed", 90.66, 4, 1, [17, 57, 0.98, 0, -5], [-10, 72, 0.96, 0, -4]),
]


def build(path):
    data = {}
    for key in dict.fromkeys(i["key"] for i in SHOTS):
        row, movie = select(key)
        if not movie:
            raise ValueError(f"The film needs the matching local video for {key}")
        data[key] = dict(row, clip=movie.resolve().as_uri())
    js = runtime().decode() + "\n" + "\n".join((WEB / name).read_text() for name in SCRIPTS[:-1])
    template = (TOOLS / "film.html").read_text()
    template = template.replace("__MARK__", (WEB / "brand.svg").read_text())
    template = template.replace("__MESH__", base64.b64encode((ASSETS / "hand.glb").read_bytes()).decode())
    template = template.replace("__RUNTIME__", js).replace("__DATA__", json_for_html(data))
    path.write_text(template)


def tapping(path, hits, seconds):
    """Soft, synthesized finger sounds. Panning follows the hand that touched."""
    hz = 48000
    buf = np.zeros((round(seconds * hz), 2))
    rng = np.random.default_rng(1112)
    x = np.arange(round(hz * 0.095)) / hz
    for sec, finger, kind in hits:
        hz0 = rng.uniform(284, 345) - 11 * (finger // 2)
        click = rng.normal(size=x.size)
        tap = 0.4 * np.sin(2 * math.pi * hz0 * x) * np.exp(-125 * x)
        tap += 0.22 * np.sin(2 * math.pi * hz0 * 2.39 * x) * np.exp(-151 * x)
        tap += 0.16 * click * np.exp(-490 * x)
        tap += 0.14 * np.sin(2 * math.pi * 127 * x) * np.exp(-75 * x)
        tap *= np.minimum(1, x * 2500) * rng.uniform(0.5, 0.78)
        if kind == 3:
            tap *= 0.68
        i = round(sec * hz)
        buf[i : i + len(tap)] += tap[: len(buf) - i, None] * ([0.62, 1.0] if finger % 2 else [1.0, 0.62])
    with wave.open(str(path), "wb") as file:
        file.setparams((2, 2, hz, 0, "NONE", "raw"))
        file.writeframes((np.clip(buf, -0.98, 0.98) * 30000).astype("<i2").tobytes())


def render(dest, tmp, fps, preview):
    from playwright.sync_api import sync_playwright

    html = tmp / "film.html"
    build(html)
    duration = sum(q["duration"] for q in SHOTS)
    count = 0
    hits = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport=dict(width=1920, height=1080))
        page.on("pageerror", lambda e: print(e, flush=True))
        page.goto(html.as_uri())
        for k, scene in enumerate(SHOTS):
            packets = page.evaluate("q=>loadShot(q)", scene)
            hits.extend(((t - scene["start"]) / scene["rate"] + count / fps, f, a) for t, f, a in packets)
            frames = round(scene["duration"] * fps)
            print(k + 1, scene["name"], frames, len(packets), flush=True)
            for i in [frames * 2 // 3] if preview else range(frames):
                page.evaluate(
                    "params=>renderFrame(params)", [scene, i, frames, (count + i + 1) / (duration * fps)]
                )
                page.screenshot(path=str(tmp / f"{count + i:05d}.jpg"), type="jpeg", quality=95)
                if preview:
                    shutil.copyfile(tmp / f"{count + i:05d}.jpg", dest.with_name(f"shot-{k}.jpg"))
                elif i % 60 == 59:
                    print(count + i + 1, flush=True)
            count += frames
        browser.close()
    if preview:
        return
    audio = tmp / "touch.wav"
    tapping(audio, hits, duration)
    out = tmp / "replay.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(tmp / "%05d.jpg"),
            "-i",
            str(audio),
            "-vf",
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
            "-c:v",
            "libx264",
            "-threads",
            "8",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )
    out.replace(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--fps", type=int, choices=(30, 60), default=60)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--work", type=Path)
    args = ap.parse_args()
    if args.output.suffix.lower() != ".mp4":
        ap.error("Choose an MP4 filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
        render(args.output, args.work, args.fps, args.preview)
    else:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
            render(args.output, Path(folder), args.fps, args.preview)


if __name__ == "__main__":
    main()
