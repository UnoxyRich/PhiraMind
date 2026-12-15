"""Small, optional optimal-stopping policy for tracked visual detections.

Only present/past model observations are available here. The two action values are
estimated return from waiting one more observation and committing a touch now.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .spec import ASPECT

FEATURES = 24


def features(track):
    o = track.last
    vx, vy = track.vx, track.vy / ASPECT
    c, s = math.cos(o.angle), math.sin(o.angle)
    dx, dy = o.landing_x - o.x, (o.landing_y - o.y) / ASPECT
    return (
        float(o.kind == 0),
        float(o.kind == 1),
        float(o.kind == 2),
        float(o.kind == 3),
        o.score,
        o.certainty,
        o.ready,
        max(-1.5, min(2.0, o.eta * 10)),
        max(-1.0, min(1.0, o.tail * 3)),
        min(1.0, track.hits / 6),
        track.peak,
        track.score_mean,
        track.certainty_mean,
        min(1.0, track.same_kind / 4),
        min(1.0, track.age * 5),
        max(-1.0, min(1.0, track.eta_rate * 0.5)),
        min(2.0, math.hypot(vx, vy)),
        max(-2.0, min(2.0, -vx * s + vy * c)),
        min(2.0, abs(vx * c + vy * s)),
        max(-2.0, min(2.0, (-dx * s + dy * c) * 16)),
        min(2.0, abs(dx * c + dy * s) * 16),
        abs(s),
        min(1.0, 10 * min(o.x, 1 - o.x, o.y, 1 - o.y)),
        min(1.0, abs(track.eta_rate + 1.0)),
    )


class Timing:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as archive:
            self.layers = [(archive[f"w{i}"], archive[f"b{i}"]) for i in range(3)]
        width = FEATURES
        for w, b in self.layers:
            if (
                w.shape != (width, b.size)
                or b.ndim != 1
                or not np.isfinite(w).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError("Invalid timing policy")
            width = b.size
        if width != 2:
            raise ValueError("Expected two actions")

    def values(self, x):
        x = np.asarray(x, dtype=np.float32)
        for w, b in self.layers[:-1]:
            x = np.maximum(x @ w + b, 0)
        w, b = self.layers[-1]
        return x @ w + b

    def advantage(self, track):
        wait, hit = self.values(features(track))
        return float(hit - max(0.0, wait))
