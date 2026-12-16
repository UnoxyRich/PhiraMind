"""Recheck the recorded runs with the articulated player and optional local pixels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from phiramind.play import DEFAULT_MODEL, FITTED_TIMING

from .hand_view import LIVE, PHYSICAL
from .pixel_check import check_clip, read_bundle
from .pose_audit import bundle
from .results import digest


def performance(job):
    key, media = job
    name, stem, _ = LIVE[key]
    folder = PHYSICAL / key
    doc = read_bundle(folder)
    if media:
        if digest(media / (stem + ".png")) != doc["screenshot_sha256"]:
            raise ValueError("Score image has changed")
        recomputed = check_clip(folder, media / (stem + ".mp4"), DEFAULT_MODEL, FITTED_TIMING)
        if recomputed != doc["verification"]:
            raise ValueError("Unexpected replay or model settings")
    movement = bundle(folder)
    game = doc["game"]
    if not game or sum(game[k] for k in ("perfect", "good", "bad", "miss")) != game["notes"]:
        raise ValueError("No complete game judgment breakdown")
    return dict(
        session=key,
        chart=name,
        width_mm=doc["tuning"]["width_mm"],
        available_fingers=doc["tuning"]["fingers"],
        game=game,
        video_frames=doc["item"]["frames"],
        controller_frames=doc["item"]["controller_frames"],
        **movement,
    )


def report(media=None, workers=1):
    jobs = [(key, media) for key in LIVE]
    if workers == 1:
        runs = list(map(performance, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(performance, jobs))
    counts = ("video_frames", "controller_frames", "poses", "packets", "presses")
    return dict(
        platform="Offline Android 15 emulator",
        totals={k: sum(r[k] for r in runs) for k in counts},
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path, help="Evidence directory. Re-run vision on the local movies.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = report(args.media, args.workers)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text, end="")
