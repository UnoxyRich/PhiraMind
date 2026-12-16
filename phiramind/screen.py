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


def meter_position(bgr):
    """Read the moving top edge only when a pair of isolated pause bars is present."""
    h, w = bgr.shape[:2]
    if w < 320 or h < 180:
        return None
    strip = normalized_patch(bgr, 0, 21, 48, 39)

    def average(x0, x1):
        return strip[:, round(x0 * w / 960) : round(x1 * w / 960)].mean((0, 1))

    a, b = average(19, 24), average(33, 38)
    gap = np.maximum(average(27, 31), np.maximum(average(11, 16), average(42, 47)))
    bars = np.minimum(a, b)
    channels = np.flatnonzero((bars > 82) & (bars - gap > 38) & (np.abs(a - b) < 18))
    if not len(channels):
        return None
    # Reject text, grain and long vertical stripes at these coordinates.
    top = normalized_patch(bgr, 19, 10, 38, 14).mean((0, 1))
    bottom = normalized_patch(bgr, 19, 46, 38, 50).mean((0, 1))
    flat = False
    for c in channels:
        if bars[c] - max(top[c], bottom[c]) < 28:
            continue
        if (
            max(strip[:, round(u * w / 960) : round(v * w / 960), c].std() for u, v in [(19, 24), (33, 38)])
            < 13
        ):
            flat = True
            break
    if not flat:
        return None
    edge = normalized_patch(bgr, 0, 0, 960, 4).mean((0, 2))
    lower = normalized_patch(bgr, 0, 7, 960, 11).mean((0, 2))
    marks = (edge > 88) & (edge - lower > 45)
    tip = int(np.argmin(marks))
    size = max(1, round(w / 960))
    if tip < 2 * size or tip + 5 * size > w:
        return None
    if edge[tip - 2 * size : tip].mean() < 215 or marks[tip : tip + 5 * size].any():
        return None
    return tip / w


class ProgressGate:
    """An alternate HUD for charts hiding the score, after a confirmed launch tap.

    Require a stable pause icon, a bright playhead and a growing progress bar
    over several frames. A still image or unaided note predictions cannot start play.
    """

    def __init__(self):
        self.samples = []
        self.active = False

    def update(self, bgr, now):
        tip = meter_position(bgr)
        if tip is None:
            return False
        if self.samples:
            last, pos = self.samples[-1]
            if not 0 < now - last <= 0.45 or tip < pos - 0.001 or tip > pos + 0.004 + 0.12 * (now - last):
                self.samples.clear()
        self.samples = [p for p in self.samples if now - p[0] < 2.8]
        self.samples.append((now, tip))
        start, x = self.samples[0]
        confirmed = (
            len(self.samples) >= 5
            and now - start >= 0.095
            and 0.002 <= tip - x <= 0.12 * (now - start) + 0.002
            and len({p for _, p in self.samples}) >= 3
        )
        if confirmed:
            self.active = True
        return confirmed


class ExitProgress:
    """Remember a growing, unfinished meter when the whole HUD slides away.

    Can veto one ambiguous end animation. Never starts or resumes play, and
    does not override pause, song picker or result screen recognition.
    """

    def __init__(self):
        self.meter = ProgressGate()
        self.checked = -float("inf")
        self.partial = -float("inf")

    def update(self, bgr, now):
        if now - self.checked < 0.08:
            return
        self.checked = now
        if self.meter.update(bgr, now):
            self.partial = now if self.meter.samples[-1][1] < 0.90 else -float("inf")

    def unfinished(self, now):
        return 0 <= now - self.partial < 0.95


def pale_playhead(bgr, edge, lower, unit):
    """Read the white bar on a bright field, where the ordinary contrast test fails.

    Phira composites the bar at 60% opacity and uses an opaque leading cap.
    Require that profile across the top edge, a flat gap beyond the cap,
    and light digits in the seven score cells. MotionGate still requires
    monotonic growth and independent moving notes after a confirmed start.
    """
    remaining = 255 - lower
    marks = edge - lower > np.maximum(12, remaining * 0.30)
    stop = int(np.argmin(marks))
    if not 8 * unit < stop < len(edge) - 5 * unit:
        return None
    tip = edge[stop - 2 * unit : stop]
    gap = slice(stop, stop + 5 * unit)
    if tip.min() < 230 or np.max(np.abs(edge[gap] - lower[gap])) > 12:
        return None
    body = slice(0, stop - 4 * unit)
    expected = lower[body] + 0.6 * remaining[body]
    if tip.mean() < edge[body].mean() + 8 or (np.abs(edge[body] - expected) < 12).mean() < 0.9:
        return None
    score = normalized_patch(bgr, 804, 14, 944, 38).mean(axis=2)
    cells = np.array_split(score, 7, axis=1)
    if sum(cell.max() > 225 and 0.05 < (cell > cell.min() + 18).mean() < 0.85 for cell in cells) < 6:
        return None
    return 0, stop


def bright_playhead(bgr):
    """A growing bar can begin inside a narrower, centered playfield."""
    h, w = bgr.shape[:2]
    if w < 320 or h < 180:
        return None
    edge = normalized_patch(bgr, 0, 0, 960, 4).mean((0, 2))
    lower = normalized_patch(bgr, 0, 7, 960, 11).mean((0, 2))
    marks = (edge > 88) & (edge - lower > 45)
    unit = max(1, round(w / 960))
    if not marks[0] and lower[0] > 140 and edge[0] > lower[0] + 12:
        pale = pale_playhead(bgr, edge, lower, unit)
        if pale is not None:
            return pale
    start = int(np.argmax(marks))
    if start > w * 0.29:
        return None
    stop = start + int(np.argmin(marks[start:]))
    if not start + 6 * unit < stop < w - start - 5 * unit:
        return None
    tip = edge[stop - 2 * unit : stop]
    if min(tip) < 207 or tip.mean() < 219 or marks[stop : stop + 5 * unit].any():
        return None
    # The white leading cap is distinctly brighter than the body of the bar.
    body = edge[start : stop - 4 * unit]
    if body.mean() > tip.mean() - 18 or np.percentile(body, 10) < 99:
        return None
    return start, stop


class MotionGate:
    """Require a moving playhead AND independent moving note evidence to start.

    Some charts hide the pause icon entirely. Only consider this after a
    confirmed Play or Retry, and never change the screen coordinate system.
    """

    def __init__(self):
        self.samples = []
        self.inset = None
        self.active = False
        self.last_confirmed_bar = -float("inf")

    def update(self, bgr, now):
        visible = self._growing(bgr, now)
        if self.active:
            return visible
        if visible:
            self.last_confirmed_bar = now
            self.inset = int(np.median([s[1] for s in self.samples]))
        # A cinematic intro may fade everything to black before notes
        # appear. Keep observing, with touch disabled until motion confirms.
        return 0 <= now - self.last_confirmed_bar <= 15

    def _growing(self, bgr, now):
        result = bright_playhead(bgr)
        if result is None:
            return False
        start, stop = result
        width = bgr.shape[1] - 2 * start
        if self.active and abs(start - self.inset) > 1:
            return False
        if self.samples:
            at, pos, tip = self.samples[-1]
            if (
                not 0 < now - at <= 0.50
                or abs(pos - start) > 1
                or stop < tip
                or stop > tip + 2 + width * 0.08 * (now - at)
            ):
                self.samples.clear()
        self.samples = [s for s in self.samples if now - s[0] <= 3.8]
        self.samples.append((now, start, stop))
        elapsed = now - self.samples[0][0]
        change = stop - self.samples[0][2]
        return (
            len(self.samples) >= 8
            and elapsed >= 0.18
            and 3 <= change <= 1 + 0.08 * width * elapsed
            and len({p[2] for p in self.samples}) >= 4
        )

    def confirm(self):
        if self.inset is None:
            raise ValueError("Cannot confirm a missing playhead")
        self.active = True
