"""Online perception. Inputs are timestamped BGR screens, with no chart or audio access."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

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
    if not (0 < threshold < 1):
        raise ValueError("Expected a confidence threshold strictly between 0 and 1")
    # A separable 3x3 maximum filter with clipped boundaries.
    peaks = heat.copy()
    np.maximum(peaks[:, 1:], heat[:, :-1], out=peaks[:, 1:])
    np.maximum(peaks[:, :-1], heat[:, 1:], out=peaks[:, :-1])
    across = peaks.copy()
    np.maximum(peaks[1:], across[:-1], out=peaks[1:])
    np.maximum(peaks[:-1], across[1:], out=peaks[:-1])
    mask = (heat > math.log(threshold / (1 - threshold))) & (heat == peaks)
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


def adaptive_contrast(image):
    """Darken a broad pale wash while retaining whites and saturated note colors.

    Work on the small image. Leave ordinary playfields byte-identical, and
    decide from one frame so a cut needn't wait for an exposure estimate.
    """
    sample = image[::8, ::8]
    # The minimum channel excludes saturated blue, yellow and red notes.
    low = sample.min(axis=2)
    if ((low > 165) & (low < 232) & (sample.max(axis=2) - low < 45)).mean() < 0.72:
        return image
    b, g, r = image.astype(np.int16).transpose(2, 0, 1)
    gray = np.minimum(np.minimum(b, g), r)
    high = np.maximum(np.maximum(b, g), r)
    # Preserve narrow white outlines, even when the center is almost gray.
    darken = np.minimum(np.clip(gray - 80, 0, 140), (250 - high) * 3)
    darken = np.maximum(darken - 2 * (high - gray), 0)
    return (image - darken[:, :, None]).astype(np.uint8)


class Perception:
    """A temporal window uses the nearest past frame to each lag, never a future frame."""

    def __init__(self, model, *, threads=1, threshold=0.28, adapt_light=False):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
        self.threshold = threshold
        self.adapt_light = adapt_light
        self.frames = deque(maxlen=50)
        self.scaler = None

    def reset(self):
        self.frames.clear()

    def predict(self, stack):
        inputs = stack.transpose(2, 0, 1)[None].astype(np.float32)
        field = self.session.run(["policy"], {"frames": inputs})[0][0]
        return decode(field, self.threshold)

    def observe(self, bgr, ts):
        import av

        if self.scaler is None:
            self.scaler = av.video.reformatter.VideoReformatter()
        if self.frames and (ts < self.frames[-1][0] or ts - self.frames[-1][0] > 0.22):
            self.reset()
        # Preserve BGR chroma through resampling. Scaling the original YUV420
        # planes directly blurs the colored edges of small, closely spaced notes.
        small = self.scaler.reformat(
            av.VideoFrame.from_ndarray(bgr, format="bgr24"),
            width=s.WIDTH,
            height=s.HEIGHT,
            format="bgr24",
            interpolation="AREA",
        ).to_ndarray(format="bgr24")
        if self.adapt_light:
            small = adaptive_contrast(small)
        self.frames.append((ts, small))
        while self.frames and self.frames[0][0] < ts - 0.18:
            self.frames.popleft()
        observations = [min(self.frames, key=lambda item: abs(item[0] - ts - lag))[1] for lag in s.HISTORY]
        return self.predict(np.concatenate(observations, axis=-1))
