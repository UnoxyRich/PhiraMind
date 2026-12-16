"""Build optimal-stopping trajectories from a new vision model on real Android captures."""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import multiprocessing
from pathlib import Path

import numpy as np

from phiramind import experience as ex
from phiramind import motion as m
from phiramind.rewards import from_observations
from phiramind.vision import Perception

from .benchmark import save_json
from .prepare_experience import inputs
from .protocol import LOCK
from .results import digest, load


@functools.lru_cache(maxsize=1)
def model(path):
    return Perception(path, threshold=0.22)


def stream(play, net, shift, seed, seconds, stage):
    import av

    seq, pts = ex.frame_times(play / "trace.jsonl")
    # Use a contiguous interval selected independently of scores and actions.
    start = np.random.default_rng(seed).uniform(0, max(0, pts[-1] - seconds))
    lo, hi = np.searchsorted(pts, [max(0, start - 0.18), start + seconds])
    clock = dict(zip(seq[lo:hi].tolist(), pts[lo:hi].tolist(), strict=True))
    stage.update(start=round(float(start), 6), frames=0)
    net.reset()
    with av.open(str(play / "screen.h264")) as video:
        for i, frame in enumerate(video.decode(video=0), 1):
            if i not in clock:
                continue
            t = clock.pop(i)
            observed = net.observe(frame.to_ndarray(format="bgr24"), t)
            if t >= start:
                stage["frames"] += 1
                yield (t + shift) * m.FPS, observed
            if not clock:
                break
    if clock:
        raise ValueError("Recording ended before its frame index")


def process(task):
    directory, data, vision, checks, seed, seconds = task
    key = checks["id"]
    play = directory / "play"
    if (
        digest(play / "screen.h264") != checks["video_sha256"]
        or digest(play / "trace.jsonl") != checks["trace_sha256"]
    ):
        raise ValueError(f"Recording changed after alignment for {key}")
    motion = ex.recorded_motion(data, key, checks.get("content_inset_px", 0))
    report = dict(id=key)
    observations = stream(play, model(vision), checks["shift_s"], seed + key * 1009, seconds, report)
    group = from_observations(motion, observations)
    report.update(states=len(group[1]), tracks=int((group[2] < 0).sum()))
    return group, report


def join(groups):
    groups = list(groups)
    if not groups:
        raise ValueError("No timing experience")
    packed = []
    offset = 0
    for x, r, j, g in groups:
        # Preserve tracks across file concatenation without linking two trajectories.
        if not (len(x) == len(r) == len(j) == len(g)) or (j >= len(x)).any():
            raise ValueError("Invalid timing trajectory")
        packed.append((x, r, np.where(j >= 0, j + offset, -1), g))
        offset += len(x)
    return tuple(np.concatenate(col) for col in zip(*packed, strict=True))


def save(path, group, split, vision, ids):
    x, r, j, g = group
    with path.with_suffix(".part").open("wb") as out:
        np.savez(out, states=x, reward=r, successor=j, discount=g, split=split, vision=vision, ids=ids)
    path.with_suffix(".part").replace(path)


def combined(base, group, split, vision, ids):
    with np.load(base, allow_pickle=False) as data:
        if (
            str(data["split"]) != split
            or str(data["vision"]) != vision
            or not set(ids) <= set(data["ids"].tolist())
        ):
            raise ValueError("Rendered and recorded trajectories must share a model and partition")
        source = tuple(data[k] for k in ("states", "reward", "successor", "discount"))
        return join([source, group]), data["ids"].tolist()


def build(args):
    check = load(args.experience / args.split / "summary.json")
    if check["split"] != args.split or check["manifest_sha256"] != digest(LOCK):
        raise ValueError("Unexpected alignment data")
    sessions = inputs(args.captures, args.split)
    if sorted(sessions) != sorted(row["id"] for row in check["checks"]):
        raise ValueError("Different capture schedule")
    args.out.mkdir(parents=True, exist_ok=True)
    plan = [
        (sessions[r["id"]][0], args.data, args.model, r, args.seed, args.seconds)
        for r in check["checks"]
        if r["usable"]
    ]
    groups = []
    history = []
    with concurrent.futures.ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for group, item in pool.map(process, plan):
            groups.append(group)
            history.append(item)
            print(len(history), "/", len(plan), item["id"], item["states"], "states", flush=True)
    result = join(groups)
    ids = [i["id"] for i in history]
    vision = digest(args.model)
    observed = args.out / f"{args.split}-android.npz"
    save(observed, result, args.split, vision, ids)
    summary = dict(
        split=args.split,
        seconds=args.seconds,
        seed=args.seed,
        vision=vision,
        charts=history,
        android_states=len(result[1]),
        android_tracks=int((result[2] < 0).sum()),
        android_sha256=digest(observed),
    )
    if args.rendered:
        mixed, all_ids = combined(args.rendered, result, args.split, vision, ids)
        path = args.out / f"{args.split}.npz"
        save(path, mixed, args.split, vision, all_ids)
        summary.update(
            rendered_sha256=digest(args.rendered),
            mixed_sha256=digest(path),
            mixed_states=len(mixed[1]),
            mixed_tracks=int((mixed[2] < 0).sum()),
        )
    save_json(args.out / f"{args.split}-sources.json", summary)
    print(args.split, len(result[1]), "recorded states", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("experience", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("captures", type=Path, nargs="+")
    p.add_argument("--split", choices=["train", "val"], required=True)
    p.add_argument("--rendered", type=Path)
    p.add_argument("--seconds", type=int, default=48)
    p.add_argument("--seed", type=int, default=1660)
    p.add_argument("--workers", type=int, default=4)
    build(p.parse_args())
