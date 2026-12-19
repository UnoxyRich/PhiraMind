"""Launch one dedicated, disconnected Android 15 emulator for offline Phira play.

Designed for Apple silicon with the Google APIs arm64 system image installed.
The device lives below --work. This tool never adopts an already running device.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path

import requests

APK = "Phira-android-arm64-v8a-v0.8.3.apk"
URL = f"https://github.com/TeamFlos/phira/releases/download/v0.8.3/{APK}"
SHA = "20f40f0ba7193f0033fcb3403e9ae75a85250036d21a04af45a9a802f317b283"
IMAGE = "system-images/android-35/google_apis/arm64-v8a"
APP = "org.flos.phira"


def game_apk(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        try:
            with requests.get(URL, stream=True, timeout=(15, 90)) as response, part.open("wb") as f:
                response.raise_for_status()
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
            if hashlib.sha256(part.read_bytes()).hexdigest() != SHA:
                raise ValueError("Incorrect Phira APK download")
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the official 0.8.3 ARM64 release")
    return path


def device_config(work, port):
    if port % 2 or not 5554 <= port <= 5682:
        raise ValueError("Use an even emulator console port from 5554 to 5682")
    name = f"PhiraMind{port}"
    home = work.resolve() / "avd"
    directory = home / (name + ".avd")
    marker = directory / ".phiramind-managed"
    ini = home / (name + ".ini")
    if directory.exists() or ini.exists():
        if (
            not marker.is_file()
            or marker.read_text() != name
            or not ini.exists()
            or f"path={directory}" not in ini.read_text().splitlines()
        ):
            raise ValueError("Refusing to use an unmanaged AVD")
    else:
        directory.mkdir(parents=True)
        ini.write_text(f"avd.ini.encoding=UTF-8\npath={directory}\ntarget=android-35\n")
        profile = (Path(__file__).parent / "android/arm64.ini").read_text().format(name=name)
        (directory / "config.ini").write_text(profile)
        marker.write_text(name)
    return home, name


def restore_size(adb):
    """Menu coordinates assume the original 960×540 profile across cold starts."""
    lines = adb("shell", "wm", "size").splitlines()
    if not lines or lines[0] != "Physical size: 540x960":
        raise RuntimeError("Unexpected emulator display profile")
    if any(line.startswith("Override size:") for line in lines):
        adb("shell", "wm", "size", "reset")
        if adb("shell", "wm", "size") != "Physical size: 540x960":
            raise RuntimeError("Could not restore the managed display")


def listed(serial):
    devices = subprocess.check_output(["adb", "devices"], text=True, timeout=3)
    return any(row.split()[0] == serial for row in devices.splitlines() if row.strip())


def wait_for_removal(serial):
    # The emulator process can finish before adb removes its offline entry.
    # A following run should still refuse an occupied port. Never disconnect
    # another device or restart the user's adb server to clear the entry.
    with contextlib.suppress(subprocess.SubprocessError, OSError):
        end = time.monotonic() + 3
        while time.monotonic() < end and listed(serial):
            time.sleep(0.1)


@contextlib.contextmanager
def launch(work, port, apk=None, headless=True, *, audio=False):
    sdk = Path(
        os.getenv("ANDROID_HOME") or os.getenv("ANDROID_SDK_ROOT") or Path.home() / "Library/Android/sdk"
    )
    emulator = sdk / "emulator/emulator"
    if not emulator.is_file() or not (sdk / IMAGE / "system.img").is_file():
        raise FileNotFoundError(
            'Install the Android SDK emulator and "system-images;android-35;google_apis;arm64-v8a"'
        )
    if not shutil.which("adb"):
        raise FileNotFoundError("Add Android SDK platform-tools to PATH")
    serial = f"emulator-{port}"
    if listed(serial):
        raise RuntimeError(f"{serial} already exists. Use a free port.")
    package = game_apk(apk or (work / APK))
    home, name = device_config(work, port)
    env = dict(os.environ, ANDROID_HOME=str(sdk), ANDROID_AVD_HOME=str(home))
    args = [
        str(emulator),
        "-avd",
        name,
        "-no-snapshot",
        "-no-boot-anim",
        "-gpu",
        "host",
        "-port",
        str(port),
        "-no-metrics",
    ]
    if not audio:
        args += ["-no-audio"]
    if headless:
        args += ["-no-window"]

    def adb(*cmd, timeout=20):
        return subprocess.check_output(
            ["adb", "-s", serial, *cmd], text=True, stderr=subprocess.STDOUT, timeout=timeout
        ).strip()

    log = work / f"{name}.log"
    with log.open("w") as output:
        proc = subprocess.Popen(args, env=env, stdout=output, stderr=subprocess.STDOUT)
    owned = False
    try:
        end = time.monotonic() + 120
        while time.monotonic() < end:
            if proc.poll() is not None:
                raise RuntimeError(f"Emulator exited. Inspect {log}")
            try:
                if adb("shell", "getprop", "sys.boot_completed", timeout=4) == "1":
                    break
            except subprocess.SubprocessError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError(f"Emulator boot timed out. Inspect {log}")
        if (
            adb("shell", "getprop", "ro.boot.qemu.avd_name") != name
            or adb("shell", "getprop", "ro.kernel.qemu") != "1"
        ):
            raise RuntimeError("AVD identity mismatch")
        owned = True
        adb("shell", "svc", "wifi", "disable")
        adb("shell", "svc", "data", "disable")
        adb("shell", "cmd", "connectivity", "airplane-mode", "enable")
        adb("shell", "settings", "put", "secure", "immersive_mode_confirmations", "confirmed")
        adb("shell", "settings", "put", "system", "screen_off_timeout", "1800000")
        if adb("shell", "settings", "get", "global", "airplane_mode_on") != "1":
            raise RuntimeError("Airplane mode was not activated")
        restore_size(adb)
        result = adb("install", "-r", str(package), timeout=100)
        if "Success" not in result:
            raise RuntimeError(result)
        adb("shell", "am", "start", "-W", "-n", APP + "/.MainActivity")
        print("Offline emulator ready", serial, flush=True)
        yield serial
    finally:
        if owned and proc.poll() is None:
            with contextlib.suppress(subprocess.SubprocessError):
                if adb("shell", "getprop", "ro.boot.qemu.avd_name") == name:
                    adb("emu", "kill")
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
        if owned:
            wait_for_removal(serial)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("build/android"))
    p.add_argument("--apk", type=Path)
    p.add_argument("--port", type=int, default=5580)
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    try:
        with launch(a.work, a.port, a.apk, not a.show) as device:
            while subprocess.run(["adb", "-s", device, "get-state"], capture_output=True).returncode == 0:
                time.sleep(3)
    except KeyboardInterrupt:
        pass
