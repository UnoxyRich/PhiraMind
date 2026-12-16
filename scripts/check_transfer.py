"""Verify the chart membership and bytes of cached Android windows before fitting."""

import argparse
from pathlib import Path

import numpy as np

from phiramind.windows import arrays

from .benchmark import save_json
from .prepare_experience import inputs
from .protocol import LOCK
from .results import digest, load


def check(root, split, directories):
    sessions = inputs(directories, split)
    folder = root / "experience" / split
    report = load(folder / "summary.json")
    if report["split"] != split or report["manifest_sha256"] != digest(LOCK):
        raise ValueError("Mismatched manifest or split")
    records = report["checks"]
    if sorted(sessions) != [r["id"] for r in records]:
        raise ValueError("Capture schedule differs")
    ids = [r["id"] for r in records if r["usable"]]
    if not ids or report["charts"] != len(ids) or [r["id"] for r in report["samples"]] != ids:
        raise ValueError("Window metadata differs from usable captures")
    for record in records:
        if not record["usable"]:
            continue
        play = sessions[record["id"]][0] / "play"
        if (
            digest(play / "trace.jsonl") != record["trace_sha256"]
            or digest(play / "screen.h264") != record["video_sha256"]
        ):
            raise ValueError("Source capture changed since alignment")
    for key, path in (("images", "frames.u8"), ("labels", "labels.f32"), ("sources", "sources.i32")):
        if digest(folder / path) != report[key + "_sha256"]:
            raise ValueError(f"Changed Android cache file {path}")
    images, labels, sources = arrays(folder)
    if not np.array_equal(sources[:, 0], np.repeat(ids, report["count_per_chart"])):
        raise ValueError("Unexpected Android chart or window count")
    if len(images) != report["examples"] or not np.isfinite(labels).all():
        raise ValueError("Invalid window count or non-finite label")
    if report["visible_labels"] != int((labels[:, :, 2] >= 0).sum()) or report["ambiguous"] != int(
        (labels[:, :, 2] == -2).sum()
    ):
        raise ValueError("Cached label counts do not match")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("val", nargs="+", type=Path)
    args = parser.parse_args()
    for split, directories in [("train", [args.train]), ("val", args.val)]:
        report = check(args.root, split, directories)
        save_json(args.out / (split + "-android.json"), report)
        print(split, report["charts"], "Android charts verified")
