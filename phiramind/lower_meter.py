"""Optional acquisition for skins with a bottom progress line and no pause bars.

This gate can be used only after a user-requested Play or Retry. It also
needs the existing independent evidence of moving notes before any strike.
"""

from __future__ import annotations

import numpy as np

from .screen import MotionGate


def lower_playhead(bgr):
    """Find a flat bright strip with a sharp right edge on the final rows."""
    h, w = bgr.shape[:2]
    if h < 180 or w < 320:
        return None
    n = max(1, round(h / 180))
    edge = bgr[-n:].mean((0, 2))
    behind = bgr[-3 * n : -2 * n].mean((0, 2))
    marks = (edge >= 139) & (edge > behind + 48)
    starts = np.flatnonzero(marks & ~np.r_[False, marks[:-1]])
    if not len(starts):
        return None
    start = int(starts[0])
    if start > w * 0.29:
        return None
    ends = np.flatnonzero(~marks[start:])
    if not len(ends) or ends[0] < max(6, w / 140):
        return None
    stop = start + int(ends[0])
    if stop > w - start - 5 or edge[stop - 1] - edge[stop : stop + 4].mean() < 55:
        return None
    if np.percentile(edge[start:stop], 90) - np.percentile(edge[start:stop], 10) > 43:
        return None
    # Require fine bright strokes in the seven score cells of the inner field.
    width = w - 2 * start
    digits = bgr[
        round(h * 0.011) : round(h * 0.041), start + round(0.88 * width) : start + round(0.985 * width)
    ]
    cells = np.array_split(digits.max(axis=2), 7, axis=1)
    if sum(cell.max() > 170 and cell.std() > 26 for cell in cells) < 6:
        return None
    return start, stop


class LowerMotionGate(MotionGate):
    """Require one second of consistent growth and corroboration by moving notes."""

    def _growing(self, bgr, now):
        reading = lower_playhead(bgr)
        if reading is None:
            return False
        start, stop = reading
        if self.active and abs(self.inset - start) > 1:
            return False
        width = bgr.shape[1] - 2 * start
        if self.samples:
            last, margin, tip = self.samples[-1]
            dt = now - last
            if (
                not 0 < dt <= 0.75
                or abs(margin - start) > 1
                or stop < tip
                or stop > tip + 2 + width * 0.08 * dt
            ):
                self.samples.clear()
        self.samples = [s for s in self.samples if now - s[0] <= 4.5]
        self.samples.append((now, start, stop))
        elapsed = now - self.samples[0][0]
        delta = stop - self.samples[0][2]
        return (
            len(self.samples) >= 12
            and elapsed >= 1
            and 3 <= delta <= 1 + 0.08 * width * elapsed
            and len({s[2] for s in self.samples}) >= 4
        )
