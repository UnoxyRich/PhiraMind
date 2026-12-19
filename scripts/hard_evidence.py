"""Reproduce hard-chart touch decisions from captured pixels, then audit the solved poses."""

from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from phiramind.motion import manifest

from . import pixel_check, pose_audit
from .benchmark import save_json
from .contact_log import ACTION
from .hand_view import page
from .hard_panel import LOCK, PLAN, ROOT, verified_plan
from .results import digest, load
from .scores import read

MODEL = ROOT / "phiramind/models/hard16.onnx"
FREEZE = PLAN.with_name("freeze.json")


def check_frozen():
    plan = verified_plan()
    frozen = load(FREEZE)
    if (digest(PLAN), digest(MODEL), plan["hand_sha256"]) != (
        frozen["plan"],
        frozen["model"],
        frozen["hand"],
    ):
        raise ValueError("Frozen panel, model or actuator mismatch")
    for name, checksum in frozen["software"].items():
        if digest(ROOT / name) != checksum:
            if name in ("phiramind/play.py", "phiramind/anatomical.py"):
                # Check the archived launcher and original finger costs in isolation.
                # This does not touch the working copy or the live controller.
                with tempfile.TemporaryDirectory() as folder:
                    original = Path(folder) / name
                    original.parent.mkdir()
                    shutil.copyfile(ROOT / name, original)
                    subprocess.run(
                        [
                            "git",
                            "apply",
                            "--no-index",
                            str(FREEZE.with_name(f"frozen-{original.stem}.patch")),
                        ],
                        cwd=folder,
                        check=True,
                    )
                    if digest(original) == checksum:
                        continue
            raise ValueError(f"Playback implementation differs from the frozen version in {name}")
    return frozen


def verify(trial, output):
    """Only recorded trials with a checked screenshot and exact replay get a bundle."""
    frozen = check_frozen()
    meta = load(trial / "trial.json")
    key = meta["id"]
    if meta["status"] != "recorded":
        raise ValueError("Wait for the Phira result screen")
    chart = next(r for r in manifest(LOCK) if r["id"] == key)
    if meta["split"] != chart["split"] or chart["difficulty"] < 16:
        raise ValueError("Trial outside the difficulty panel")
    cfg = load(trial / "play/config.json")
    if cfg["model_sha256"] != frozen["model"] or cfg["tuning"] != frozen["settings"]:
        raise ValueError("Recorded controller differs from the frozen configuration")
    if not (cfg["touch"] and cfg["record"] and cfg["details"] and cfg["start"] == "play"):
        raise ValueError("Expected a recorded touchscreen session")
    image = trial / "result.png"
    if digest(image) != meta["screenshot_sha256"]:
        raise ValueError("Result screen changed")
    with np.load(ROOT / "experiments/reader.npz") as reader:
        game = read(image, reader["reader"], chart["notes"])
    directory = output / "Evidence" / str(key)
    directory.mkdir(exist_ok=True, parents=True)
    pixel_check.single(trial / "play", MODEL, None, directory)
    doc = pixel_check.read_bundle(directory)
    doc.update(game=game, screenshot_sha256=meta["screenshot_sha256"], chart_id=key, split=chart["split"])
    save_json(directory / "session.json", doc)
    motion = pose_audit.bundle(directory)
    save_json(directory / "movement.json", motion)
    shutil.copyfile(image, directory / "result.png")
    shutil.copyfile(trial / "play/capture.mp4", directory / "capture.mp4")
    if digest(directory / "capture.mp4") != doc["item"]["movie_sha256"]:
        raise ValueError("Copied video hash mismatch")
    save_json(
        directory / "verified.json",
        dict(
            chart=key,
            split=chart["split"],
            session_sha256=digest(directory / "session.json"),
            movement_sha256=digest(directory / "movement.json"),
            verified=doc["verification"],
        ),
    )
    return motion


def start_at(actions):
    """Open near the busiest short passage, including some preparation time."""
    times = np.array([at / 1e6 for at, bits, _, _ in ACTION.iter_unpack(actions) if (bits & 3) in (0, 3)])
    if not len(times):
        raise ValueError("Empty play")
    count = times.searchsorted(times + 3.0) - np.arange(len(times))
    return max(0.1, float(times[count.argmax()]) - 0.55)


def replay_record(directory, chart):
    key = chart["id"]
    doc = pixel_check.read_bundle(directory)
    item = doc["item"]
    if doc.get("chart_id") != key or digest(directory / "result.png") != doc["screenshot_sha256"]:
        raise ValueError("Wrong recording or changed screenshot")
    if digest(directory / "capture.mp4") != item["movie_sha256"]:
        raise ValueError("Missing or changed recording")
    files = dict(events="touch.bin", sent="touch.sent", air="touch.air", pose="hands.pose")
    replay = {
        name: base64.b64encode((directory / file).read_bytes()).decode("ascii")
        for name, file in files.items()
    }
    replay.update(
        width_mm=doc["tuning"]["width_mm"],
        fingers=doc["tuning"]["fingers"],
        stream_size=item["stream_size"],
        playfield_left_px=item["playfield_left_px"],
        duration=item["duration_us"] / 1e6,
        hand_sha256=doc["settings"]["hand"],
    )
    return dict(
        key=f"hard-{key}",
        title=f"{chart['name']} · {chart['difficulty']:.1f}",
        start=start_at((directory / "touch.bin").read_bytes()),
        clip=f"Evidence/{key}/capture.mp4",
        replay=replay,
        game=doc["game"],
    )


def build(output):
    charts = {r["id"]: r for r in manifest(LOCK)}
    paths = [path.parent for path in (output / "Evidence").glob("*/verified.json")]
    featured = {72828: 0, 50347: 1}
    paths.sort(
        key=lambda p: (featured.get(int(p.name), 2), charts[int(p.name)]["split"] != "test", int(p.name))
    )
    records = [replay_record(path, charts[int(path.name)]) for path in paths]
    if not records:
        raise ValueError("Verify a run first")
    dest = output / "Hands in 3D.html"
    dest.write_text(page(records), encoding="utf-8")
    return [r["key"] for r in records]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trial", type=Path)
    args = parser.parse_args()
    if args.trial:
        print(verify(args.trial, args.output))
    else:
        print(build(args.output))
