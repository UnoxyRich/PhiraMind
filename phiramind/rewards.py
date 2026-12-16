"""Offline optimal-stopping environment over visual note tracks.

Each detection offers two actions. A touch ends its track and receives timing,
location and identity reward. Waiting observes the next detection on the same
track, or ends with zero return if it disappears. Other fingers are exogenous.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
from pathlib import Path

import numpy as np

from . import motion as m
from .controller import Controller, distance
from .spec import DRAG, FLICK, SUSTAIN
from .timing import FEATURES, features

# The desired visual lead includes transport, actuator and frame quantization delay.
AIM = (0.042, 0.042, 0.069, 0.063)
GAMMA = 0.963


def commit_reward(note, point, now, targets):
    """Continuous proxy. A correct, well-timed contact approaches +1. An extra costs 0.85."""
    x, y = point
    reward = -0.85
    for time, kind, u, v in targets:
        if kind != note.kind:
            continue
        delta = abs(time - now - AIM[kind])
        d = distance(u, v, x, y)
        # Reward is zero near the edge of the useful window. Favor central contact
        # on moving targets without rewarding a repeated button press.
        width = 0.110 if kind in (FLICK, DRAG) else 0.084
        err = (delta / width) ** 2 + (d / 0.080) ** 2
        reward = max(reward, 1.85 * math.exp(-0.82 * err) - 0.85)
    return reward


def transitions(data, clip_path):
    from .episodes import read

    motion = np.load(data / "motion" / f"{clip_path.stem}.npy", mmap_mode="r")
    return from_observations(motion, read(clip_path))


def from_observations(motion, observations):
    """The time coordinate is in teacher ticks and may be fractional on Android."""
    hits = motion[m.label_frame(motion)]
    times = hits[:, m.FRAME].astype(float) / m.FPS + hits[:, m.ETA]
    targets = [
        (t, int(k), float(x), float(y))
        for t, (k, x, y) in zip(times, hits[:, [m.KIND, m.HX, m.HY]], strict=True)
    ]
    tracks = Controller()
    states, rewards, next_id, discount = [], [], [], []
    last = {}
    for tick, obs in observations:
        now = tick / m.FPS
        tracks._associate(now, obs)
        lo, hi = np.searchsorted(times, (now - 0.21, now + 0.30))
        nearby = targets[lo:hi]
        # Keep the object reference when keying by id, so IDs cannot be recycled.
        last = {id(tr): last[id(tr)] for tr in tracks.tracks if id(tr) in last}
        for tr in tracks.tracks:
            o = tr.last
            if tr.t != now or o.kind == SUSTAIN or not -0.13 < o.eta < 0.24:
                continue
            index = len(states)
            states.append(features(tr))
            rewards.append(commit_reward(o, tracks._land(o), now, nearby))
            next_id.append(-1)
            discount.append(0.0)
            if id(tr) in last:
                old, t, _ = last[id(tr)]
                if tick - t <= 5:
                    next_id[old] = index
                    discount[old] = GAMMA ** (tick - t)
            last[id(tr)] = index, tick, tr
    return (
        np.asarray(states, dtype="f").reshape(-1, FEATURES),
        np.array(rewards, dtype="f"),
        np.array(next_id, dtype=np.int64),
        np.array(discount, dtype="f"),
    )


def build(data, directory, out, workers):
    conf = json.loads((directory / "config.json").read_text())
    if conf["split"] not in ("train", "val") or len(conf["ids"]) != int(
        (directory / "complete").read_text()
    ):
        raise ValueError("Use completed training or validation episodes")
    paths = [directory / f"{i}.npz" for i in conf["ids"]]
    groups = []
    offset = 0
    with concurrent.futures.ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for n, group in enumerate(pool.map(transitions, [data] * len(paths), paths), 1):
            idx = group[2]
            idx[idx >= 0] += offset
            groups.append(group)
            offset += len(group[0])
            if n % 100 == 0 or n == len(paths):
                print(n, "charts", offset, "states", flush=True)
    x, r, j, g = [np.concatenate(col) for col in zip(*groups, strict=True)]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        states=x,
        reward=r,
        successor=j,
        discount=g,
        split=conf["split"],
        ids=conf["ids"],
        vision=conf["sha256"],
    )
    print(f"{len(r)} decisions, {(j < 0).sum()} terminal, {(r > 0).sum()} positive")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("episodes", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    build(args.root, args.episodes, args.output, args.workers)
