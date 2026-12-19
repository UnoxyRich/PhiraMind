"""Launch an isolated Android guest and watch the trained agent play a local song."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import requests
from PIL import Image

from phiramind.android import find_server
from phiramind.collect import verify_package
from phiramind.drill import build
from phiramind.kinematics import measure
from phiramind.play import add_policy_options, policy_args

from .benchmark import play_command
from .catalog import library_folders, media_issue
from .live_audio import live_audio
from .menus import Menus
from .offline_device import launch
from .scores import read

SERVER = "scrcpy-server-v4.1"
SERVER_SHA = "deacb991ed2509715160ffdc7907e47b4160eb30d1566217e9047fd5b8850cae"
ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def video_server(work):
    try:
        installed = find_server()
        if sha256(installed) == SERVER_SHA:
            return installed
    except FileNotFoundError:
        pass
    dst = work / SERVER
    if not dst.exists():
        url = f"https://github.com/Genymobile/scrcpy/releases/download/v4.1/{SERVER}"
        with requests.get(url, timeout=(10, 50)) as r:
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != SERVER_SHA:
                raise ValueError("Unexpected video server download")
            dst.write_bytes(r.content)
    if sha256(dst) != SERVER_SHA:
        raise ValueError("Expected the official scrcpy 4.1 server")
    return dst


def offline_shelf(device):
    """Recover a cold-start menu transition once, before any song is selected."""
    try:
        return device.library(check_offline=True)
    except RuntimeError as exc:
        # A new guest sometimes stalls on the way back from Settings. Device
        # and offline checks must still succeed, including on the second pass.
        if str(exc) != "Expected ('home',), found unknown":
            raise
        device.restart_app()
        return device.library(check_offline=True)


def open_song(device, chart, cache, *, prepared=False):
    state = cache / "selection.json"
    key = sha256(chart)
    shelf = device.wait("library") if prepared else offline_shelf(device)

    def fingerprint(image):
        return np.asarray(Image.fromarray(image[94:195, 360:531]).resize((10, 6)), dtype=float)

    if state.exists():
        prev = json.loads(state.read_text())
        if prev["sha256"] == key and np.abs(fingerprint(shelf) - prev["shelf"]).mean() < 4:
            device.tap(430, 138, 1.25)
            song = device.wait("song")
            header = song[18:63, 57:641]
            if np.mean(np.abs(header.astype(float) - np.asarray(prev["header"]))) < 8:
                return
            device.library()
    song = device.load(chart)
    # Record the local menu appearance to reuse this chart on the next launch.
    header = song[18:63, 57:641]
    device.tap(34, 37, 1.2)
    shelf = device.wait("library")
    pending = state.with_suffix(".tmp")
    pending.write_text(
        json.dumps(dict(sha256=key, shelf=fingerprint(shelf).tolist(), header=header.tolist()))
    )
    pending.replace(state)
    device.tap(432, 137, 1.22)
    device.wait("song")


def library_song(chart_id, directory=None, lock=ROOT / "experiments/manifest.jsonl"):
    """Resolve and verify in the launcher. The live process never gets the path or ID."""
    with lock.open() as source:
        row = next((r for r in map(json.loads, source) if r["id"] == chart_id), None)
    if row is None:
        raise ValueError(f"Chart {chart_id} is outside this project's playable library")
    for folder in library_folders(directory):
        path = folder / "packages" / f"{chart_id}.pez"
        if path.is_file():
            verify_package(path, row)
            print(f"Selected {row['name']}  ·  {row['composer']}  ·  Chart {chart_id}")
            return path
    raise FileNotFoundError(
        f"Missing {chart_id}.pez. Point --library at the directory containing packages/"
    )


def demo(args):
    cache = args.work.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if args.chart_id is not None:
        args.chart = library_song(args.chart_id, args.library)
    title = "Relay" if args.relay else "Slipstream"
    chart = args.chart or cache / (title + ".pez")
    if not args.chart and not chart.exists():
        build(chart, "relay" if args.relay else "mixed")
    if not chart.is_file() or chart.suffix.lower() != ".pez":
        raise FileNotFoundError("Choose a local .pez chart")
    if issue := media_issue(chart):
        raise ValueError(issue)
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a fresh run directory, already exists: {out}")
    if args.threshold is not None and not 0 < args.threshold < 1:
        raise ValueError("Use a threshold between 0 and 1")
    server = video_server(cache)
    prepared = getattr(args, "prepared", False)
    guest = (
        contextlib.nullcontext(f"emulator-{args.port}")
        if prepared
        else launch(cache, args.port, args.apk, headless=args.headless)
    )
    with guest as serial:
        if not prepared:
            time.sleep(2)
        device = Menus(serial)
        if not prepared:
            device.wait("home", timeout=25)
        open_song(device, chart, cache, prepared=prepared)
        print("Starting live play on", serial, flush=True)
        cmd = play_command(
            serial,
            out,
            args.model,
            timing=args.timing,
            threshold=args.threshold,
            lead=args.lead_ms,
            repeat=args.repeat_ms,
            margin=args.q_margin,
            details=True,
            confirm_holds=args.confirm_holds,
            fingers=args.fingers,
            reach_limit=args.reach_limit,
            hands=args.hands,
            anticipate=args.anticipate,
            smooth_landings=args.smooth_landings,
            linked_fingers=args.linked_fingers,
            anatomical=args.anatomical,
            timing_history=args.timing_history,
            width_mm=args.width_mm,
            drag_confidence=args.drag_confidence,
            merge_flicks=args.merge_flicks,
        )
        cmd.extend(["--server", str(server)])
        if getattr(args, "lower_meter", False):
            cmd.append("--lower-meter")
        with live_audio(serial, server) if args.audio else contextlib.nullcontext():
            subprocess.run(cmd, check=True)
        image = device.settled_result()
        path = out / "result.png"
        Image.fromarray(image[:, :, ::-1]).save(path)
        print("Result screenshot", path, flush=True)
        if not args.headless:
            time.sleep(4)
    metrics = {"movement": measure(out / "trace.jsonl")}
    performance = json.loads((out / "summary.json").read_text())
    if performance["elapsed_s"] > 0:
        metrics["controller_hz"] = round(performance["frames"] / performance["elapsed_s"], 3)
    weights = ROOT / "experiments/reader.npz"
    if weights.exists():
        try:
            with np.load(weights, allow_pickle=False) as f:
                metrics["result"] = read(path, f["reader"])
            print("Game judgments", json.dumps(metrics["result"]), flush=True)
        except ValueError:
            print("Review the screenshot manually. Automatic reading was inconclusive.")
    (out / "report.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if not args.no_replay and not getattr(args, "study_only", False) and shutil.which("ffmpeg"):
        cmd = [
            sys.executable,
            "-m",
            "phiramind.replay",
            str(out),
            str(out / "replay.mp4"),
            "--title",
            ("Local session" if args.chart else title),
            "--subtitle",
            "Guest   /   Android 15",
        ]
        if not args.chart:
            with ZipFile(chart) as package:
                (out / "track.wav").write_bytes(package.read("pulse.wav"))
            cmd += ["--audio", str(out / "track.wav"), "--audio-lag", "0.23"]
        subprocess.run(cmd, check=True)
        print("Annotated replay", out / "replay.mp4")
    if args.hands and not args.no_replay:
        from .study import local

        local(out, "Local session" if args.chart else title)
        print("Interactive finger study", out / "study.json")
    print("Session saved to", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("build/demo"))
    p.add_argument("--apk", type=Path)
    p.add_argument("--port", type=int, default=5584)
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--lower-meter", action="store_true", help="Acquire a moving bottom progress line and score digits"
    )
    songs = p.add_mutually_exclusive_group()
    songs.add_argument("--chart", type=Path)
    songs.add_argument("--relay", action="store_true", help="Play the original finger technique chart")
    songs.add_argument("--chart-id", type=int, help="Play this ID from the local corpus")
    p.add_argument(
        "--library", type=Path, help="Directory containing packages/ (overrides automatic chart lookup)"
    )
    p.add_argument("--out", type=Path, default=Path("runs") / time.strftime("demo-%Y%m%d-%H%M%S"))
    p.add_argument("--no-replay", action="store_true")
    p.add_argument(
        "--study-only",
        action="store_true",
        help="Save the original screen and 3D replay without transcoding",
    )
    p.add_argument("--prepared", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--audio", action="store_true", help="Play Phira audio through the Mac")
    add_policy_options(p)
    demo(policy_args(p))
