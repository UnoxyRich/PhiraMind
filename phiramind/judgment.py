"""Judgment-line centered touch planning with the original articulated actuator."""

from __future__ import annotations

import math

from .anatomical import PhysicalHands
from .controller import Controller, clip, constrain
from .expert import METADATA, LaneController
from .expert import controller_for as legacy_controller
from .spec import ASPECT, SUSTAIN

TECHNIQUE = "judgment-line-v1"
NORMAL_LIMIT_MM = 5.0


def controller_for(vision, tuning, *, timing=None):
    session = getattr(vision, "session", None)
    tag = session.get_modelmeta().custom_metadata_map.get(METADATA) if session else None
    if tag == TECHNIQUE:
        return JudgmentController(tuning, timing=timing)
    return legacy_controller(vision, tuning, timing=timing)


def normal_error(x, y, u, v, angle, width):
    """Perpendicular distance between a finger pad and the estimated judgment line."""
    return abs(((v - y) / ASPECT) * math.cos(angle) - (u - x) * math.sin(angle)) * width


class JudgmentHands(PhysicalHands):
    # Favor the inner pair during approach. At touchdown, a substantially
    # better aligned outer pad can still win after all physical checks.
    reservation_cost = (0, 2, 29, 43)
    strike_cost = (0, 0.5, 8, 11)

    def _reserve(self, now, targets, active, lifts):
        booked = super()._reserve(now, targets, active, lifts)
        # Start the final descent early enough to reach the visible landing.
        return {f: (eta - 0.025, x, y, kind) for f, (eta, x, y, kind) in booked.items()}

    def choose(self, now, x, y, angle, kind, available, active, lifts, limit, constrain):
        eligible = [
            f
            for f in available
            if normal_error(x, y, self.tips[f].x, self.tips[f].y, angle, self.width) <= NORMAL_LIMIT_MM
        ]
        # The original body solver additionally checks reach, recovery,
        # lateral accuracy, velocity, collisions and physical touchdown.
        return super().choose(now, x, y, angle, kind, eligible, active, lifts, limit, constrain)


class JudgmentController(LaneController):
    """Aim at the predicted visible hit point and follow the actual sustain head."""

    def _hands(self):
        return JudgmentHands(self.cfg.fingers, self.cfg.width_mm)

    def _preview(self, now):
        for track in self.tracks:
            if not track.fired and track.landing is not None and track.t == now:
                deadline, _, _ = track.landing
                track.landing = deadline, *self._land(track.last)
        return Controller._preview(self, now)

    def _land(self, o):
        x, y = (o.x, o.y) if o.kind == SUSTAIN else (o.landing_x, o.landing_y)
        return constrain(x, y, o.angle)

    def _begin(self, tr, x, y, now, events):
        previous = tr.landing
        o = tr.last
        if tr.t == now and previous is None and o.kind != SUSTAIN:
            # A clipped offscreen target must not become a strike well away
            # from the estimated judgment line.
            if normal_error(o.landing_x, o.landing_y, x, y, o.angle, self.cfg.width_mm) > NORMAL_LIMIT_MM:
                return
        Controller._begin(self, tr, x, y, now, events)
        if not tr.fired and tr.landing is not None and previous is None:
            tr.landing = now + clip(o.eta + 0.081, 0.034, 0.158), x, y

    def _follow_holds(self, now):
        Controller._follow_holds(self, now)
