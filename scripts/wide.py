"""Play an offline calibration exercise in a managed 20:9 Android guest."""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from PIL import Image

from phiramind.android import adb
from phiramind.drill import build
from phiramind.play import DEFAULT_MODEL

from .benchmark import play_command, save_json
from .demo import open_song, video_server
from .hand_audit import session
from .menus import Menus
from .offline_device import launch


def exercise(out, work, *, relay=False):
    """150 mm across the whole display gives a 120 mm active field."""
    if out.exists():
        raise FileExistsError("Choose a fresh output folder")
    work.mkdir(parents=True, exist_ok=True)
    archive = work / ("Relay.pez" if relay else "Slipstream.pez")
    if not archive.exists():
        build(archive, "relay" if relay else "mixed")
    server = video_server(work)
    with launch(work, 5584, headless=True) as serial:
        ui = Menus(serial)
        ui.wait("home", timeout=25)
        open_song(ui, archive, work)
        try:
            # Change the managed guest only after leaving all scripted menus.
            adb(serial, "shell", "wm", "size", "540x1200")
            time.sleep(2.1)
            if ui.snapshot().shape[:2] != (540, 1200):
                raise ValueError("Expected a landscape 20:9 guest")
            command = play_command(serial, out, DEFAULT_MODEL, details=True, fingers=4, width_mm=120)
            subprocess.run([*command, "--server", str(server)], check=True, timeout=135)
            time.sleep(2.0)
            Image.fromarray(ui.snapshot()[:, :, ::-1]).save(out / "result.png")
        finally:
            adb(serial, "shell", "wm", "size", "reset")
    audit = session(out)
    if audit["stream_size"] != [960, 432] or audit["playfield_left_px"] != 96:
        raise ValueError("The center field did not match the expected phone layout")
    save_json(out / "hands.json", audit)
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("build/demo"))
    p.add_argument("--relay", action="store_true")
    a = p.parse_args()
    result = exercise(a.out, a.work.resolve(), relay=a.relay)
    print(result["summary"]["checks"])
