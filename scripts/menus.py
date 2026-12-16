"""Enter local songs in a dedicated 960x540 offline PhiraMind emulator.

The menu driver and the chart importer stop before the policy process is started.
It is deliberately unavailable for physical devices or other emulator profiles.
"""

from __future__ import annotations

import io
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from phiramind.android import APP, adb, in_game_app
from phiramind.screen import bright_fraction, results_visible, song_visible

from .import_chart import import_file


def menu(bgr):
    if bgr.shape != (540, 960, 3):
        return "unknown"

    def white(*box):
        return bright_fraction(bgr, box)

    if results_visible(bgr):
        return "results"
    if song_visible(bgr):
        return "song"
    if white(28, 85, 124, 128) > 0.75 and white(19, 20, 210, 59) > 0.11:
        if white(798, 238, 919, 276) > 0.75 and white(845, 23, 887, 57) < 0.03:
            return "settings"
        if white(845, 23, 887, 57) > 0.045 and white(903, 22, 945, 58) > 0.035:
            return "library"
    # The acknowledgement for a chart using attached UI has one white button.
    if (
        white(255, 368, 698, 405) > 0.90
        and white(19, 20, 210, 59) < 0.015
        and white(257, 136, 379, 169) > 0.05
        and white(350, 310, 619, 351) < 0.05
    ):
        return "attached-ui"
    if (
        white(19, 20, 210, 59) > 0.105
        and 0.07 < white(830, 422, 881, 469) < 0.34
        and white(28, 85, 124, 128) < 0.15
    ):
        return "home"
    return "unknown"


def verify_device(serial):
    match = re.fullmatch(r"emulator-([0-9]+)", serial)
    if not match:
        raise ValueError("Only a dedicated PhiraMind emulator can use scripted menus")
    if adb(serial, "shell", "getprop", "ro.kernel.qemu") != "1":
        raise RuntimeError("Expected an emulator")
    name = adb(serial, "shell", "getprop", "ro.boot.qemu.avd_name")
    if name not in ("PhiraMind", f"PhiraMind{match[1]}"):
        raise RuntimeError("Unexpected emulator profile")
    if adb(serial, "shell", "settings", "get", "global", "airplane_mode_on") != "1":
        raise RuntimeError("Run in airplane mode")
    if not in_game_app(serial):
        raise RuntimeError("Phira needs to be in the foreground")


class Menus:
    def __init__(self, serial):
        self.serial = serial
        verify_device(serial)

    def snapshot(self):
        png = subprocess.check_output(["adb", "-s", self.serial, "exec-out", "screencap", "-p"], timeout=8)
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))[:, :, ::-1]

    def tap(self, x, y, delay=1.0):
        if not in_game_app(self.serial):
            raise RuntimeError("Phira lost foreground in menus")
        adb(self.serial, "shell", "input", "tap", str(x), str(y))
        time.sleep(delay)

    def wait(self, *states, timeout=7):
        deadline = time.monotonic() + timeout
        while True:
            image = self.snapshot()
            state = menu(image)
            if state in states:
                return image
            if time.monotonic() > deadline:
                raise RuntimeError(f"Expected {states}, found {state}")
            time.sleep(0.22)

    def settled_result(self, timeout=12):
        """Wait for the score reels after the buttons have become visible."""
        self.wait("results", timeout=timeout)
        time.sleep(2.6)
        previous = None
        for _ in range(7):
            image = self.snapshot()
            if menu(image) != "results":
                raise RuntimeError("Phira left the result screen")
            digits = image[100:152, 395:690].astype(np.int16)
            if previous is not None and np.abs(previous - digits).mean() < 0.5:
                return image
            previous = digits
            time.sleep(0.24)
        raise RuntimeError("The result score did not settle")

    def library(self, check_offline=False):
        verify_device(self.serial)
        current = menu(self.wait("results", "song", "library", "home", "settings"))
        if current == "results":
            self.tap(882, 493, 1.25)
            current = menu(self.wait("song", "library"))
        if current == "song":
            self.tap(34, 37, 1.12)
            current = menu(self.wait("library"))
        if check_offline and current == "library":
            self.tap(34, 37)
            current = menu(self.wait("home"))
        if current == "home":
            self.tap(852, 451)
            current = menu(self.wait("settings"))
        if current == "settings":
            option = (802, 166, 835, 204)
            if bright_fraction(self.wait("settings"), option) < 0.8:
                self.tap(855, 183, 0.66)
                if bright_fraction(self.wait("settings"), option) < 0.8:
                    raise RuntimeError("Could not confirm offline mode")
            self.tap(34, 37, 1.25)
            self.wait("home")
            self.tap(640, 208, 1.35)
        return self.wait("library")

    def load(self, path: Path, *, check_offline=False):
        before = self.library(check_offline)
        result = import_file(self.serial, path)
        if "Error" in result or APP not in result:
            raise RuntimeError("Android file import failed")
        time.sleep(0.65)
        imported = False
        for _ in range(24):
            after = self.snapshot()
            state = menu(after)
            if state == "attached-ui":
                self.tap(475, 388, 0.65)
                continue
            if state == "library":
                b, g, r = after[16:54, 680:926].astype(np.int16).transpose(2, 0, 1)
                toast = ((g - r > 38) & (g - b > 25) & (g > 130)).mean() > 0.35
                change = np.abs(before[87:211, 357:534].astype(np.int16) - after[87:211, 357:534]).mean()
                if toast or change > 12:
                    imported = True
                    break
            time.sleep(0.23)
        if not imported:
            raise RuntimeError("Could not verify a new local library entry")
        time.sleep(0.9)
        for _ in range(2):
            self.wait("library")
            self.tap(432, 137, 1.18)
            image = self.wait("attached-ui", "song")
            if menu(image) == "song":
                return image
            self.tap(475, 388, 0.6)
        raise RuntimeError("No playable local song")

    def restart_app(self):
        """Recover a local menu after a stalled run without replaying its song."""
        verify_device(self.serial)
        adb(self.serial, "shell", "am", "force-stop", APP)
        adb(self.serial, "shell", "am", "start", "-W", "-n", APP + "/.MainActivity", timeout=30)
        time.sleep(2)
        self.wait("home", timeout=30)
