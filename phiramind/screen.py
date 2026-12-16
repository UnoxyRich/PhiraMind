"""Pixel guards and coordinate transforms for the standard Phira layout."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .spec import ASPECT


@dataclass(frozen=True)
class Viewport:
    """Phira centers the normal playfield on displays wider than 16:9."""

    width: int
    height: int

    @property
    def left(self):
        return max(0, (self.width - round(self.height * ASPECT)) // 2)

    def crop(self, bgr):
        return bgr[:, self.left : self.width - self.left]

    def contact(self, touch):
        if not self.left:
            return touch
        x = (self.left + touch.x * (self.width - 2 * self.left - 1)) / (self.width - 1)
        return replace(touch, x=x)


def normalized_patch(bgr, x0, y0, x1, y1, *, bottom=False):
    h, w = bgr.shape[:2]
    if bottom:
        # Phira's menu coordinates are scaled by width and anchored to the
        # bottom edge. Gameplay instead uses the central 16:9 viewport.
        top = h + round((y0 - 540) * w / 960)
        end = h + round((y1 - 540) * w / 960)
        return bgr[top:end, round(w * x0 / 960) : round(w * x1 / 960)]
    return bgr[round(h * y0 / 540) : round(h * y1 / 540), round(w * x0 / 960) : round(w * x1 / 960)]


def bright_fraction(bgr, box, threshold=215, *, bottom=False):
    patch = normalized_patch(bgr, *box, bottom=bottom)
    return float((np.min(patch, axis=2) > threshold).mean()) if patch.size else 0.0


def song_visible(bgr):
    """Check the filled Play triangle, including the negative space around it."""
    h, w = bgr.shape[:2]
    if not ASPECT - 0.03 <= w / h <= 2.42:
        return False
    bright = [(840, 417, 848, 459), (850, 430, 864, 449), (864, 435, 876, 443)]
    dark = [(860, 400, 883, 415), (860, 463, 883, 478), (814, 423, 829, 449)]
    return (
        min(bright_fraction(bgr, b, bottom=True) for b in bright) > 0.80
        and max(bright_fraction(bgr, b, bottom=True) for b in dark) < 0.18
    )


def results_visible(bgr):
    """Check both result buttons before permitting a retry."""
    h, w = bgr.shape[:2]
    if not ASPECT - 0.03 <= w / h <= 2.42:
        return False
    retry = normalized_patch(bgr, 692, 475, 809, 519, bottom=True).mean((0, 1))
    proceed = normalized_patch(bgr, 825, 475, 938, 519, bottom=True).mean((0, 1))
    return bool(
        retry[0] > 118
        and retry[0] > retry[2] + 10
        and proceed[0] > 125
        and proceed[0] > proceed[2] + 60
        and bright_fraction(bgr, (707, 484, 796, 512), 189, bottom=True) > 0.06
        and bright_fraction(bgr, (834, 484, 932, 512), 189, bottom=True) > 0.06
    )


def start_point(width, height, which):
    x, y = {"play": (0.892, 0.815), "retry": (0.781, 0.919)}[which]
    return x, 1.0 - (1.0 - y) * width / (ASPECT * height)


def paused_visible(bgr):
    """The game pause layer has a central reload icon between Back and Resume."""
    h, w = bgr.shape[:2]
    if w < 320 or h < 180:
        return False

    def bright(box):
        return bright_fraction(bgr, box, threshold=182)

    if bright((466, 262, 493, 278)) > 0.15 or bright((547, 262, 555, 278)) < 0.55:
        return False
    return (
        bright((454, 243, 507, 297)) > 0.20
        and bright((383, 246, 414, 294)) > 0.18
        and bright((545, 248, 580, 292)) > 0.28
        and bright((430, 245, 448, 295)) < 0.12
    )


def departing_hud(bgr, *, require_progress=False):
    """Recognize a departing pause icon with either score digits or a full progress bar.

    The results illustration can sweep in before its buttons are visible.
    In that interval, a moving pattern alone must never reactivate play.
    """
    h, w = bgr.shape[:2]
    if w < 320 or h < 180:
        return False

    def mean(x0, x1):
        return normalized_patch(bgr, x0, 6, x1, 15).mean((0, 1))

    left, right = mean(19, 24), mean(33, 38)
    gap = np.maximum(np.maximum(mean(26, 31), mean(11, 16)), mean(42, 47))
    below = normalized_patch(bgr, 18, 32, 40, 40).mean((0, 1))
    bars = np.minimum(left, right)
    valid = (bars > 94) & (bars - gap > 54) & (bars - below > 30) & (np.abs(left - right) < 32)
    if not np.any(valid):
        return False
    # Some charts hide the score completely in their closing seconds.
    # Check the horizontal edge of the progress bar all the way to its tip.
    progress = normalized_patch(bgr, 0, 0, 960, 4).mean((0, 2))
    lower = normalized_patch(bgr, 0, 7, 960, 11).mean((0, 2))
    full = (progress > 88) & (progress - lower > 45)
    if full.mean() > 0.90 and full[-max(1, w // 80) :].mean() > 0.85:
        return True
    if require_progress:
        return False
    for channel in np.flatnonzero(valid):
        digits = normalized_patch(bgr, 796, 3, 949, 21)[:, :, channel]
        if digits.std() >= 28 and 0.032 <= (digits > 151).mean() <= 0.68:
            return True
    return False
