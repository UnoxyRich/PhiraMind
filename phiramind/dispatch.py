"""Pace finger events on the host clock even when decoded frames arrive in bursts."""

from __future__ import annotations

import math
import time

from .android import Phase
from .hands import WRIST_SPEED, flight_time, separation, switch_excess


def field_position(event, viewport):
    """The packet rounds to pixels. Convert those pixels back to field coordinates."""
    left = viewport.left
    x = round((viewport.width - 1) * event.x)
    y = round((viewport.height - 1) * event.y)
    return (x - left) / (viewport.width - 2 * left - 1), y / (viewport.height - 1)


def microseconds():
    return time.monotonic_ns() // 1000


class Dispatch:
    """Add only the delay needed by earlier contacts, never stagger independent chords."""

    def __init__(self, viewport, tuning):
        self.viewport = viewport
        self.width = tuning.width_mm
        self.speed = min(850, 3.6 * self.width)
        self.reach = tuning.reach_limit * self.width
        self.anatomical = tuning.anatomical
        self.onsets = {}
        self.start = microseconds()
        self.active = {}
        self.lifts = {}
        self.waited = 0
        self.delay = 0
        self.longest = 0

    def earliest(self, phase, f, x, y):
        if phase == Phase.UP:
            return self.active[f][0] + 34000
        if phase == Phase.MOVE:
            _, time_us, u, v = self.active[f]
            return time_us + math.ceil(1e6 * separation(x, y, u, v, self.width) / self.speed)
        earliest = 0
        if self.anatomical and f in self.onsets:
            from .body import CYCLE

            earliest = self.onsets[f] + math.ceil(CYCLE[f // 2] * 1e6)
        for g, (time_us, u, v) in self.lifts.items():
            if g in self.active:
                continue
            if f == g:
                travel = separation(x, y, u, v, self.width)
                seconds = flight_time(travel)
                if self.reach:
                    seconds = max(seconds, travel / self.reach)
            else:
                seconds = switch_excess(f, x, y, g, u, v, 0, self.width) / WRIST_SPEED
            earliest = max(earliest, time_us + math.ceil(seconds * 1e6))
        return earliest

    def send(self, link, events, *, cleanup=False):
        """Record host send times relative to stream startup, independent of frame PTS.

        Releases on shutdown or loss of gameplay bypass all waits. The observation
        timestamp remains unchanged and continues to drive the visual controller.
        """
        stamps = []
        for event in events:
            phase, f = event.phase, event.finger
            x, y = field_position(event, self.viewport)
            earliest = 0 if cleanup else self.earliest(phase, f, x, y)
            now = microseconds()
            if earliest > now:
                before = now
                while earliest > now:
                    time.sleep((earliest - now) / 1e6)
                    now = microseconds()
                self.waited += 1
                self.delay += now - before
                self.longest = max(self.longest, now - before)
            link.send(event)
            stamps.append(now - self.start)
            # Anchor the next constraint *after* the socket write. This also
            # covers a scheduler interruption while the packet was being sent.
            after = microseconds()
            if phase == Phase.UP:
                self.lifts[f] = after, x, y
                del self.active[f]
            else:
                if self.anatomical and phase == Phase.DOWN:
                    self.onsets[f] = after
                down = after if phase == Phase.DOWN else self.active[f][0]
                self.active[f] = down, after, x, y
        return stamps

    def stats(self):
        return dict(paced_events=self.waited, total_wait_us=self.delay, max_wait_us=self.longest)
