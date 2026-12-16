"""Articulated two-hand actuator used before touch dispatch and during playback.

The import-free WASM module is built from tools/biomechanics/hand.cpp. A store
belongs to one player and the sole input is an array of eight timed goals.
Coordinates are millimetres relative to screen centre. X is right and Y up.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import wasmtime

from .spec import ASPECT

MODEL = Path(__file__).resolve().parent / "models/hand.wasm"
REST, AIM, PLANT, SLIDE, RELEASE, INTENT = range(6)
RADII = (5.55, 5.8, 5.35, 4.86)
# Per-digit minimum inter-onset intervals for the modeled skilled player.
CYCLE = (0.130, 0.134, 0.152, 0.160)
# Millimetres/s for palms, wrist pivots and airborne fingertips. Angles
# are in radians/s in the order splay, MCP, PIP and DIP.
PALM_SPEED, WRIST_SPEED, AIR_SPEED, YAW_SPEED = 550, 625, 1075, 3.1
JOINT_SPEED = np.array([11, 15, 18, 13])


def travel_time(previous, current):
    """Minimum time between two physical poses, including the non-playing fingers."""
    a, b, c, d = previous
    palm, wrist, tips, angles = current
    return max(
        float(np.linalg.norm(palm[:, :3] - a[:, :3], axis=1).max()) / PALM_SPEED,
        float(np.abs(palm[:, 3] - a[:, 3]).max()) / YAW_SPEED,
        float(np.linalg.norm(wrist - b, axis=1).max()) / WRIST_SPEED,
        float(np.linalg.norm(tips - c, axis=1).max()) / AIR_SPEED,
        float((np.abs(angles - d) / JOINT_SPEED).max()),
    )


@functools.lru_cache(maxsize=1)
def kernel():
    engine = wasmtime.Engine()
    mod = wasmtime.Module.from_file(engine, str(MODEL))
    if mod.imports:
        raise RuntimeError("The hand actuator must be self-contained")
    return engine, mod


class Body:
    """32 pose values define the two wrists and eight controlled pads.

    In each 12-number bone frame the position comes first, followed by
    the columns of a right-handed rotation matrix. Left frames have a
    reflected local X coordinate, matching the rig used by the renderer.
    """

    def __init__(self, width):
        if not 110 <= width <= 360:
            raise ValueError("Expected a 110 to 360 mm playfield")
        self.width = float(width)
        self.height = self.width / ASPECT
        engine, mod = kernel()
        self.store = store = wasmtime.Store(engine)
        obj = wasmtime.Instance(store, mod, []).exports(store)
        obj["_initialize"](store)
        offset = obj["address"](store)
        self._memory = obj["memory"]
        # The module never grows its linear memory. Keep both the store and
        # its memory alive for the lifetime of these views.
        data = self._memory.get_buffer_ptr(store, 648 * 8, offset)
        self._data = arr = np.frombuffer(data, dtype="<f8", count=648)
        self.pose = arr[:32]
        self.palms = arr[:8].reshape(2, 4)
        self.pads = arr[8:32].reshape(8, 3)
        self.goals = arr[32:72].reshape(8, 5)
        self.bones = arr[72:600].reshape(2, 22, 12)
        self.angles = arr[600:632].reshape(8, 4)
        self.metrics = arr[632:648]
        self._step = obj["step"]
        self._press = obj["press"]
        self._inspect = obj["inspect"]
        self._begin = obj["begin"]
        self.reset()

    def reset(self):
        if self._begin(self.store, self.width):
            raise ArithmeticError("Invalid resting hand pose")

    def target(self, f, mode, x, y, eta=0.0, confidence=1.0):
        self.goals[f] = (mode, (x - 0.5) * self.width, (0.5 - y) * self.height, eta, confidence)

    def tip(self, f):
        return 0.5 + float(self.pads[f, 0]) / self.width, 0.5 - float(self.pads[f, 1]) / self.height

    def step(self, seconds):
        if not math.isfinite(seconds) or self._step(self.store, float(seconds)):
            raise ValueError("Invalid goal or time step")

    def press(self, f, *, commit=False):
        return bool(self._press(self.store, int(f), int(commit)))

    def check(self):
        mask = self._inspect(self.store)
        if mask or not np.isfinite(self._data).all() or self.metrics[7] > 0.001:
            raise ArithmeticError(f"Invalid pose, finger mask {mask}, residual {self.metrics[7]:.6f}")
        return float(self.metrics[1])

    def snapshot(self):
        # Avoid rounding a maximally bent finger across an active constraint.
        return self.pose.tolist()

    def motion_state(self):
        return self.palms.copy(), self.bones[:, 0, :3].copy(), self.pads.copy(), self.angles.copy()
