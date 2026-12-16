"""Align and subsample real Android recordings for visual transfer learning."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import multiprocessing
from pathlib import Path

import numpy as np

from phiramind import experience as ex
from phiramind import motion as m
from phiramind.windows import allocate, writable

from .benchmark import save_json
from .capture_training import PLAN
from .protocol import LOCK
from .results import digest, load, read_design, verify_player


def recording_path(directory, key, split):
    original = directory / str(key)
    recovered = directory / "recovery" / str(key)
    if not recovered.exists() or split != "train":
        return original
    first = load(original / "trial.json")
    if (
        first.get("split") != "train"
        or first.get("id") != key
        or first.get("status") not in ("failed_opening", "failed_started")
    ):
        raise ValueError("Unexpected recovery for a non-failed training chart")
    return recovered


def inputs(directories, split):
    if split not in ("train", "val"):
        raise ValueError("Only training or validation may be aligned")
    allowed = {r["id"] for r in m.manifest(LOCK, split)}
    out = {}
    for directory in directories:
        cfg, schedule = read_design(directory)
        ids = [key for part in schedule for key in part["ids"]]
        if cfg["split"] != split or not set(ids) <= allowed or set(ids) & set(out):
            raise ValueError("Duplicate entry or wrong split for raw observations")
        for key in ids:
            out[key] = (recording_path(directory, key, split), cfg)
    if split == "train":
        plan = load(PLAN)
        if digest(LOCK) != plan["manifest_sha256"] or sorted(out) != plan["ids"]:
            raise ValueError("Training capture schedule differs from the plan")
        if any(
            cfg["model"] != plan["vision"] or cfg["timing"] != plan["timing"] for _, cfg in out.values()
        ):
            raise ValueError("Use recordings from the planned capture policy")
    return out


def inspect(task):
    key, root, directory, cfg = task
    trial = load(directory / "trial.json")
    if trial["id"] != key or trial["split"] != cfg["split"]:
        raise ValueError("Mismatched chart capture")
    if trial["status"] != "recorded":
        if trial["status"] not in ("failed_opening", "failed_started"):
            raise ValueError("Wait for the capture to finish")
        return dict(id=key, usable=False, reason=trial["status"])
    play = directory / "play"
    config = load(play / "config.json")
    verify_player(cfg, config)
    if not config["details"] or trial["performance"]["stream_size"] != [960, 540]:
        raise ValueError("Training needs detailed 960x540 observations")
    trace = play / "trace.jsonl"
    inset = trial["performance"].get("content_inset_px", 0)
    data = ex.recorded_motion(root, key, inset)
    return dict(
        **({"content_inset_px": inset} if inset else {}),
        id=key,
        **ex.alignment(data, trace),
        **({"recovered": True} if directory.parent.name == "recovery" else {}),
        trace_sha256=digest(trace),
        video_sha256=digest(play / "screen.h264"),
    )


def write(task):
    root, directory, dest, total, offset, count, seed, item = task
    key = item["id"]
    play = directory / "play"
    seq, pts = ex.frame_times(play / "trace.jsonl")
    times = pts + item["shift_s"]
    data = ex.recorded_motion(root, key, item.get("content_inset_px", 0))
    ticks = np.ascontiguousarray(data[:, m.FRAME], dtype=np.int32)
    rng = np.random.default_rng(seed + 1009 * key)
    ends = ex.sample_ends(data, times, rng, count)
    chosen = seq[ex.history_indices(times, ends)]
    frames, labels, indices = writable(dest, total)
    part = slice(offset, offset + count)
    indices[part] = np.stack((np.full(len(ends), key), seq[ends]), axis=1)
    labels[part] = np.asarray([ex.targets_at(data, ticks, t) for t in times[ends]])
    ex.extract(play / "screen.h264", chosen, frames[part])
    positives = int((labels[part, :, 2] >= 0).sum())
    ignored = int((labels[part, :, 2] == -2).sum())
    return dict(
        id=key, positive=positives, ambiguous=ignored, sequence_sha256=hashlib.sha256(chosen).hexdigest()
    )


def prepare(root, directories, out, split, count, workers, seed):
    schedules = inputs(directories, split)
    prepare_windows(root, schedules, out, split, count, workers, seed)


def prepare_windows(root, schedules, out, split, count, workers, seed):
    """Build causal windows from an already verified training or development schedule."""
    if split not in ("train", "val") or not schedules or count < 1:
        raise ValueError("Only nonempty training and validation data can supply examples")
    allowed = {r["id"] for r in m.manifest(LOCK, split)}
    if not set(schedules) <= allowed or any(cfg["split"] != split for _, cfg in schedules.values()):
        raise ValueError("Recording outside the requested split")
    dest = out / split
    if dest.exists():
        raise FileExistsError("Choose a fresh destination for this split")
    tasks = [(k, root, *schedules[k]) for k in sorted(schedules)]
    with concurrent.futures.ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        checks = list(pool.map(inspect, tasks))
        ok = [row for row in checks if row["usable"]]
        print(len(ok), "/", len(checks), "aligned", flush=True)
        total = len(ok) * count
        if total <= 0:
            raise ValueError("No reliable windows")
        allocate(dest, total)
        tasks = [
            (root, schedules[row["id"]][0], dest, total, i * count, count, seed, row)
            for i, row in enumerate(ok)
        ]
        results = []
        for row in pool.map(write, tasks):
            results.append(row)
            print(len(results), "/", len(tasks), row["id"], row["positive"], "visible labels", flush=True)
    report = dict(
        split=split,
        manifest_sha256=digest(LOCK),
        checks=checks,
        samples=results,
        charts=len(ok),
        examples=total,
        count_per_chart=count,
        seed=seed,
        visible_labels=sum(r["positive"] for r in results),
        ambiguous=sum(r["ambiguous"] for r in results),
        labels_sha256=digest(dest / "labels.f32"),
        sources_sha256=digest(dest / "sources.i32"),
        images_sha256=digest(dest / "frames.u8"),
    )
    save_json(dest / "summary.json", report)
    (dest / "complete").write_text(f"{total}\n")
    print(split, len(ok), "charts", report["visible_labels"], "labels", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("captures", nargs="+", type=Path)
    p.add_argument("--split", choices=("train", "val"), required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--count", type=int)
    p.add_argument("--seed", type=int, default=2953)
    args = p.parse_args()
    prepare(
        args.data,
        args.captures,
        args.out,
        args.split,
        args.count or (640 if args.split == "train" else 384),
        args.workers,
        args.seed,
    )
