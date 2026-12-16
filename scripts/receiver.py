"""Check a recorded touch sequence on a separate, permission-free Android test surface.

The receiver has its own package and is installed only on a new managed guest.
The application under test is never Phira. No chart or media is needed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phiramind import android
from phiramind.android import Phase, Touch, adb

from .benchmark import save_json
from .catalog import ROOT
from .contact_log import check_sent
from .demo import video_server
from .hand_view import LIVE, PHYSICAL
from .offline_device import launch
from .pixel_check import read_bundle, viewport
from .presses import packets
from .results import digest, load

PACKAGE = "org.phiramind.touchcheck"
SOURCE = ROOT / "scripts/android/receiver"
PROFILES = ("relay", "phone")
# The test activity received a fixed panel. Adding new games to the viewer
# must not change which dispatch schedules this fresh-guest check uses.
DELIVERY_RUNS = ("live-eight", "live-six", "live-two", "live-relay", "live-phone")


def profiles(chart=None, *, physical=False):
    if physical:
        if chart is not None:
            raise ValueError("Pick one source of recorded touches")
        return DELIVERY_RUNS
    if chart is None:
        return PROFILES
    if not isinstance(chart, int) or not 0 < chart < 1_000_000_000:
        raise ValueError("Expected a positive chart ID")
    return (f"chart-{chart}",)


def inputs(profile):
    if profile in PROFILES or profile in LIVE:
        folder = (PHYSICAL if profile in LIVE else ROOT / "experiments/calibration") / profile
        item = read_bundle(folder)["item"]
        display = viewport(item)
        if (display.width, display.height) != (960, 540):
            raise ValueError("Unexpected calibration display")
        path = folder / "touch"
    elif profile.startswith("chart-") and profile[6:].isdigit():
        key = int(profile[6:])
        folder = ROOT / "experiments/holdout/contacts"
        matches = [r for r in load(folder / "index.json")["charts"] if r["id"] == key]
        if len(matches) != 1:
            raise ValueError("Expected a single completed test chart")
        item, path = matches[0], folder / str(key)
    else:
        raise ValueError("Unknown touch profile")
    trace, host = path.with_suffix(".bin"), path.with_suffix(".sent")
    if digest(trace) != item["sha256"] or digest(host) != item["send_sha256"]:
        raise ValueError("Unexpected touch schedule")
    raw, sent = trace.read_bytes(), host.read_bytes()
    check_sent(raw, sent)
    schedule = []
    for _, us, f, _, action, x, y in packets(raw, sent):
        phase = Phase.DOWN if action == 3 else Phase(action)
        schedule.append((us, Touch(phase, f, x / 959, y / 539)))
    return schedule, item


def monitor(serial, stop, failed):
    while not stop.wait(0.4):
        try:
            if android.in_game_app(serial):
                continue
        except subprocess.SubprocessError:
            pass
        failed.set()
        return


def wait_until(target, simple):
    """Aim for an absolute deadline without accumulating earlier sleep errors."""
    while (remaining := target - time.perf_counter_ns()) > 0:
        if simple:
            time.sleep(remaining / 1e9)
            return
        # Mac timers can coalesce long sleeps. Recheck the deadline after each
        # partial wait. Only the final 150 microseconds can spin.
        if remaining > 150_000:
            time.sleep(0.75 * (remaining - 150_000) / 1e9)


def deliver(serial, server, schedule, simple):
    # This is a test process with a fixed receiver package. Retain the
    # production foreground check and transport for the entire fixture.
    stop, failed = threading.Event(), threading.Event()
    with patch.object(android, "APP", PACKAGE), android.Bridge(serial, server=server, control=True) as link:
        frame = link.next(timeout=8)
        if frame.bgr.shape != (540, 960, 3) or not android.in_game_app(serial):
            raise RuntimeError("Expected the foreground 960 × 540 test surface")
        watcher = threading.Thread(target=monitor, args=(serial, stop, failed), daemon=True)
        watcher.start()
        try:
            offsets = []
            begin = time.perf_counter_ns()
            for us, touch in schedule:
                target = begin + 1000 * (us - schedule[0][0])
                wait_until(target, simple)
                if failed.is_set() or link.error:
                    raise RuntimeError("Test receiver lost focus or stream") from link.error
                link.send(touch)
                offsets.append((time.perf_counter_ns() - begin) // 1000)
            if link.active:
                raise ValueError("The test ended with fingers down")
        finally:
            stop.set()
            watcher.join(timeout=4)
    return offsets


def run(dest, work, port, apk, simple=False, chart=None, *, physical=False):
    if dest.exists():
        raise FileExistsError("Use a fresh destination for Android evidence")
    fixtures = {name: inputs(name) for name in profiles(chart, physical=physical)}
    work.mkdir(parents=True, exist_ok=True)
    server = video_server(work)
    with TemporaryDirectory(dir=work) as temp:
        local = Path(temp)
        receiver = local / "test.apk"
        subprocess.run(["bash", SOURCE / "build.sh", receiver.resolve()], check=True)
        # A fresh AVD has no other apps or recordings from earlier tests.
        with launch(local, port, apk) as serial:
            adb(serial, "shell", "am", "force-stop", "org.flos.phira")
            if "Success" not in adb(serial, "install", str(receiver), timeout=35):
                raise RuntimeError("Could not install the test receiver")
            dest.mkdir(parents=True)
            for profile, (schedule, item) in fixtures.items():
                print("Checking native delivery", profile, flush=True)
                adb(serial, "shell", "am", "start", "-S", "-W", "-n", PACKAGE + "/.Receiver")
                time.sleep(1)
                stamps = deliver(serial, server, schedule, simple)
                time.sleep(0.4)
                raw = adb(serial, "shell", "run-as", PACKAGE, "cat", "files/events.jsonl")
                samples = [json.loads(line) for line in raw.splitlines()]
                (dest / (profile + ".jsonl")).write_text(raw + "\n")
                save_json(
                    dest / (profile + "-host.json"),
                    dict(
                        profile=profile,
                        scheduler="single" if simple else "paced",
                        display=[960, 540],
                        android=adb(serial, "shell", "getprop", "ro.build.version.release"),
                        source_sha256=item["sha256"],
                        send_sha256=item["send_sha256"],
                        receiver_sha256=digest(SOURCE / "Receiver.java"),
                        server_sha256=digest(server),
                        sent_us=stamps,
                    ),
                )
                print(profile, len(schedule), "host packets,", len(samples), "native samples", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--work", type=Path, default=ROOT / "build/receiver")
    parser.add_argument("--port", type=int, default=5588)
    parser.add_argument("--single-sleep", action="store_true", help="Repeat the initial timer comparison")
    parser.add_argument("--apk", type=Path, help="Optional cached official Phira APK for the managed guest")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--chart", type=int, help="Replay a complete test chart on the native receiver")
    source.add_argument(
        "--physical", action="store_true", help="Replay the five articulated calibration performances"
    )
    args = parser.parse_args()
    run(
        args.destination,
        args.work,
        args.port,
        args.apk,
        args.single_sleep,
        args.chart,
        physical=args.physical,
    )
