"""Bake a two-hand replay into an animated glTF, optionally with a local Blender movie."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from .catalog import ROOT
from .hand_view import STUDIES, calibration, sessions, source
from .report import movie
from .results import digest

TOOLS = ROOT / "tools/hands"


def select(key="live-six", run=None):
    """Resolve a session without trusting filenames embedded in JSON."""
    if run is not None:
        study = json.loads((run / "study.json").read_text())
        clip = run / "capture.mp4"
        if not clip.is_file() or clip.is_symlink():
            clip = None
        elif digest(clip) != study.get("movie_sha256"):
            raise ValueError("The capture does not match the study")
        return dict(key="current", title=study["title"], replay=study["replay"]), clip
    if key in STUDIES:
        return calibration(key), source(key)
    for item in sessions():
        if item["key"] == key:
            clip = movie(key) if item["clip"] else None
            if clip:
                index = json.loads((ROOT / "experiments/holdout/contacts/index.json").read_text())
                expected = next(r for r in index["charts"] if str(r["id"]) == key)
                if digest(clip) != expected["movie_sha256"]:
                    raise ValueError("Archive movie checksum mismatch")
            return item, clip
    raise ValueError(f"Unknown session {key!r}")


def screen_video(clip, path, meta):
    """Make frame zero match the first baked pose, resampling variable PTS."""
    frames = math.ceil(meta["seconds"] * meta["fps"] - 1e-7)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-ss",
            str(meta["start"]),
            "-i",
            str(clip),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"fps={meta['fps']}:start_time=0,tpad=stop_mode=clone:stop=-1",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-threads",
            "7",
            "-movflags",
            "+faststart",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def export(
    path, *, key="live-six", run=None, fps=60, start=None, seconds=None, contacts=True, screen=False
):
    if path.suffix.lower() != ".glb":
        raise ValueError("Choose a .glb destination")
    if path.resolve() == (ROOT / "scripts/assets/hand.glb").resolve():
        raise ValueError("Choose a different filename from the source mesh")
    if type(fps) is not int or not 1 <= fps <= 240:
        raise ValueError("Choose a frame rate from 1 to 240")
    for value, field in ((start, "start"), (seconds, "seconds")):
        if value is not None and (
            not math.isfinite(value) or value < 0 or (field == "seconds" and not value)
        ):
            raise ValueError(f"Invalid {field}")
    item, clip = select(key, run)
    if screen and not clip:
        raise ValueError("No verified screen recording here. Omit --screen for a motion-only model.")
    if not shutil.which("node"):
        raise ValueError("Install Node.js 20 or later to bake the motion")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        glb = Path(tmp) / path.name
        options = dict(fps=fps, start=start, seconds=seconds, contacts=contacts)
        proc = subprocess.run(
            ["node", str(TOOLS / "export.mjs"), str(glb), json.dumps(options)],
            text=True,
            input=json.dumps(item),
            stdout=subprocess.PIPE,
            check=True,
        )
        meta = json.loads(proc.stdout)
        if screen:
            video = glb.with_name(glb.stem + "-screen.mp4")
            screen_video(clip, video, meta)
            video.replace(path.parent / video.name)
        glb.replace(path)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination .glb file")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--session", default="live-six", help=", ".join(STUDIES) + " or a benchmark ID"
    )
    source_group.add_argument("--run", type=Path, help="Studio run folder containing study.json")
    parser.add_argument(
        "--fps", type=int, default=60, help="Base sample rate. Exact touch times are included too."
    )
    parser.add_argument("--start", type=float, help="Seconds from the beginning of the recording")
    parser.add_argument("--seconds", type=float, help="Limit the length of the animation")
    parser.add_argument("--no-contacts", action="store_true", help="Omit the colored touch rings")
    parser.add_argument(
        "--screen", action="store_true", help="Write a synchronized -screen.mp4 next to the GLB"
    )
    args = parser.parse_args()
    try:
        info = export(
            args.output,
            key=args.session,
            run=args.run,
            fps=args.fps,
            start=args.start,
            seconds=args.seconds,
            contacts=not args.no_contacts,
            screen=args.screen,
        )
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
