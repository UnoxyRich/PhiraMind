"""Online perception. Inputs are timestamped BGR screens, with no chart or audio access."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

from . import spec as s


@dataclass(frozen=True, slots=True)
class Intent:
    x: float
    y: float
    kind: int
    eta: float
    tail: float
    landing_x: float
    landing_y: float
    angle: float
    ready: float
    score: float
    certainty: float


def sigmoid(z):
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, z))))


def decode(prediction, threshold=0.28):
    """Local maxima of a learned spatial field. Coordinates are normalized to the viewport."""
    heat = prediction[0]
    mask = (heat > math.log(threshold / (1 - threshold))) & (
        heat == cv2.dilate(heat, np.ones((3, 3), np.uint8))
    )
    v, u = np.nonzero(mask)
    if len(u) > 32:
        order = np.argsort(heat[v, u])[-32:]
        v, u = v[order], u[order]
    out = []
    for row, col in zip(v.tolist(), u.tolist(), strict=True):
        z = prediction[:, row, col].tolist()
        kind = max(range(5), key=lambda k: z[k + 1])
        confidence = 1 / sum(math.exp(max(-60, t - z[kind + 1])) for t in z[1:6])
        x = (col + 0.5 + z[s.DX]) / s.GRID_W
        y = (row + 0.5 + z[s.DY]) / s.GRID_H
        if not (0 <= x <= 1 and 0 <= y <= 1):
            continue
        out.append(
            Intent(
                x,
                y,
                kind,
                z[s.TIME] * 0.2,
                z[s.TAIL] * 0.2,
                x + 0.12 * z[s.LAND_X],
                y + 0.12 * s.ASPECT * z[s.LAND_Y],
                math.atan2(z[s.SINE], z[s.COSINE]),
                sigmoid(z[s.READY]),
                sigmoid(z[0]),
                confidence,
            )
        )
    return out


class Perception:
    """A temporal window uses the nearest past frame to each lag, never a future frame."""

    def __init__(self, model, *, threads=1, threshold=0.28):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
        self.threshold = threshold
        self.frames = deque(maxlen=50)

    def reset(self):
        self.frames.clear()

    def predict(self, stack):
        inputs = stack.transpose(2, 0, 1)[None].astype(np.float32)
        field = self.session.run(["policy"], {"frames": inputs})[0][0]
        return decode(field, self.threshold)

    def observe(self, bgr, ts):
        if self.frames and (ts < self.frames[-1][0] or ts - self.frames[-1][0] > 0.22):
            self.reset()
        small = cv2.resize(bgr, (s.WIDTH, s.HEIGHT), interpolation=cv2.INTER_AREA)
        self.frames.append((ts, small))
        while self.frames and self.frames[0][0] < ts - 0.18:
            self.frames.popleft()
        observations = [min(self.frames, key=lambda item: abs(item[0] - ts - lag))[1] for lag in s.HISTORY]
        return self.predict(np.concatenate(observations, axis=-1))
