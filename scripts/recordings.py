"""Preserve or check just the inputs needed to reproduce Android transfer training.

Recordings stay local. The expected hashes are in the published training logs.
This tool accepts only the two splits used for development.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .benchmark import save_json, verify_player
from .prepare_experience import inputs
from .protocol import LOCK
from .results import digest, load

LOGS = LOCK.parent / "experience"
TRACKS = {"screen.h264": "video_sha256", "trace.jsonl": "trace_sha256"}


def compact_trial(path, key, split):
    trial = load(path / "trial.json")
    if (trial["id"], trial["split"]) != (key, split) or trial["status"] not in (
        "recorded",
        "failed_started",
        "failed_opening",
    ):
        raise ValueError("Wrong recording ID, split or status")
    record = {"id": key, "split": split, "status": trial["status"]}
    if trial["status"] == "recorded":
        record["performance"] = {
            k: trial["performance"][k]
            for k in ("stream_size", "content_inset_px")
            if k in trial["performance"]
        }
    return record


def compact_config(play, cfg):
    config = load(play / "config.json")
    # Leave out host output paths, the server, device identifiers and filenames.
    keep = set(cfg) - {"model", "timing", "chords", "shards", "split"}
    keep.update(("touch", "record", "start", "details", "model_sha256", "timing_sha256", "chords_sha256"))
    result = {k: config[k] for k in sorted(keep) if k in config}
    verify_player(cfg, result)
    if not result["details"]:
        raise ValueError("Need detailed detections for alignment")
    return result


def collect(source, split, destination=None):
    if split not in ("train", "val"):
        raise ValueError("Use only the original development recordings")
    records = load(LOGS / f"{split}.json")
    captures = inputs(source, split)
    if records["manifest_sha256"] != digest(LOCK) or sorted(captures) != [
        r["id"] for r in records["checks"]
    ]:
        raise ValueError("Training sources differ from the published schedule")
    config = next(iter(captures.values()))[1]
    if any(setting != config for _, setting in captures.values()):
        raise ValueError("Expected the same capture profile throughout each split")
    if destination:
        destination.mkdir()
        # All examples are looked up by chart ID. A single list suffices for
        # repacking sources that were collected on several separate emulators.
        save_json(destination / "shard-1.json", dict(config, shard=1, shards=1, ids=sorted(captures)))
    total = usable = 0
    for row in records["checks"]:
        key = row["id"]
        original, cfg = captures[key]
        trial = compact_trial(original, key, split)
        if (trial["status"] == "recorded") != row["usable"] or (
            not row["usable"] and row.get("reason") != trial["status"]
        ):
            raise ValueError(f"Unexpected recording status for {key}")
        recovered = original.parent.name == "recovery"
        if row["usable"] and recovered != row.get("recovered", False):
            raise ValueError(f"Unexpected recovery for {key}")
        if destination:
            out = destination / str(key)
            out.mkdir()
            if recovered:
                save_json(out / "trial.json", compact_trial(original.parent.parent / str(key), key, split))
                out = destination / "recovery" / str(key)
                out.mkdir(parents=True)
            save_json(out / "trial.json", trial)
        if not row["usable"]:
            continue
        perf = trial["performance"]
        if perf["stream_size"] != [960, 540] or perf.get("content_inset_px", 0) != row.get(
            "content_inset_px", 0
        ):
            raise ValueError(f"Viewport changed for {key}")
        play = original / "play"
        small = compact_config(play, cfg)
        if destination:
            (out / "play").mkdir()
            save_json(out / "play/config.json", small)
        for name, field in TRACKS.items():
            path = play / name
            if destination:
                path = Path(shutil.copyfile(path, out / "play" / name))
            if digest(path) != row[field]:
                raise ValueError(f"Changed {name} for {key}")
            total += path.stat().st_size
        usable += 1
    if usable != records["charts"]:
        raise ValueError("Unexpected capture count")
    return dict(scheduled=len(captures), usable=usable, bytes=total)


def archive(target, training, validation):
    if target.exists():
        raise FileExistsError("Use a new destination")
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp) / "recordings"
        folder.mkdir()
        for split, dirs in (("train", [training]), ("val", validation)):
            print(split, collect(dirs, split, folder / split), flush=True)
        folder.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest="action")
    pack = commands.add_parser("pack")
    pack.add_argument("destination", type=Path)
    pack.add_argument("training", type=Path)
    pack.add_argument("validation", nargs="+", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("destination", type=Path)
    args = p.parse_args()
    if args.action == "pack":
        archive(args.destination, args.training, args.validation)
    else:
        for split in ("train", "val"):
            print(split, collect([args.destination / split], split), flush=True)
