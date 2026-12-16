"""A small image classifier for visually superimposed hold and flick heads."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .spec import HEIGHT, SUSTAIN, WIDTH

SIDE = 48
MODEL = Path(__file__).with_name("models") / "chords.onnx"
V, U = np.mgrid[:SIDE, :SIDE].astype("f") - (SIDE - 1) / 2


def crop(image, x, y, angle):
    """Rotate a 48-pixel patch so the predicted head is horizontal."""
    s, c = math.sin(angle), math.cos(angle)
    col = np.rint(x * WIDTH - 0.5 + c * U - s * V).astype(np.int32)
    row = np.rint(y * HEIGHT - 0.5 + s * U + c * V).astype(np.int32)
    return image[row.clip(0, HEIGHT - 1), col.clip(0, WIDTH - 1)]


class Chords:
    def __init__(self, path=MODEL):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def scores(self, image, intents):
        selected = [
            (i, o)
            for i, o in enumerate(intents)
            if o.kind != SUSTAIN and o.score >= 0.30 and -0.025 < o.eta < 0.245
        ]
        if not selected:
            return []
        inputs = (
            np.stack([crop(image, o.x, o.y, o.angle) for _, o in selected])
            .transpose(0, 3, 1, 2)
            .astype("f")
        )
        scores = self.net.run(["overlap"], {"patch": inputs})[0].reshape(-1)
        return [(i, float(v)) for (i, _), v in zip(selected, scores, strict=True)]
