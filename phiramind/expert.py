"""Causal lane planning for dense patterns on the original articulated hands.

A note defines a line normal along which the player can choose a comfortable
strike point. The target guides the approach. Only a physically reached pad
can create a contact. The controller has no chart, music or schedule input.
"""

from __future__ import annotations

import math
from dataclasses import replace

from .anatomical import PhysicalHands
from .body import CYCLE
from .controller import Controller, clip, constrain, distance
from .hands import flight_time, separation
from .spec import ASPECT, DRAG, HOLD, SUSTAIN

TECHNIQUE = "lane-v1"
METADATA = "phiramind.technique"


def controller_for(vision, tuning, *, timing=None):
    """Use the same technique in the live session and pixel-by-pixel verification."""
    session = getattr(vision, "session", None)
    tag = session.get_modelmeta().custom_metadata_map.get(METADATA) if session else None
    if tag is None:
        return Controller(tuning, timing=timing)
    if tag != TECHNIQUE:
        raise ValueError(f"Unknown movement technique {tag}")
    return LaneController(tuning, timing=timing)


class LaneHands(PhysicalHands):
    """Reserve an approach for each active finger relative to its resting arc."""

    def __init__(self, count, width, lead):
        super().__init__(count, width)
        self.lead = lead
        self.neutral = [(tip.x, tip.y - 0.01) for tip in self.tips]
        self.angles = {}
        self.cues = {}

    def station(self, f, x, y, cs, sn):
        """Project the finger's relaxed position into the visible lane.

        A small fraction of the current position damps movement during runs.
        Allow at most 4.4% of the field laterally when choosing where to aim.
        The separate contact check below uses the pad's actual position.
        """
        tip = self.tips[f]
        hx, hy = self.neutral[f]
        dx = hx + (tip.x - hx) * 0.16 - x
        dy = (hy + (tip.y - hy) * 0.16 - y) / ASPECT
        depth = (cs * dy - sn * dx) * 0.97
        lane = clip(0.8 * (cs * dx + sn * dy), -0.044, 0.044)
        return constrain(x - sn * depth + cs * lane, y + ASPECT * (cs * depth + sn * lane))

    def _reserve(self, now, targets, active, lifts):
        w = self.width
        booked, cues, seen = {}, {}, []
        free = [f for f in range(len(self.tips)) if f not in active]
        for cue in targets:
            if not free:
                break
            eta, x, y, kind = cue
            if any(separation(x, y, u, v, w) < 7.5 and abs(eta - t) < 0.043 for t, u, v in seen):
                continue
            seen.append((eta, x, y))
            angle = self.angles[cue]
            cs, sn = math.cos(angle), math.sin(angle)
            if kind == DRAG and any(
                abs((c.x - x) * cs + (c.y - y) * sn / ASPECT) < 0.06 and c.until > now + max(0, eta - 0.145)
                for c in active.values()
            ):
                continue
            when = now + max(0, eta - self.lead)
            options = []
            for f in free:
                tip, rank = self.tips[f], f // 2
                u, v = self.station(f, x, y, cs, sn)
                offset = abs((x - u) * cs + (y - v) * sn / ASPECT)
                cost = (
                    0.80 * separation(u, v, tip.x, tip.y, w)
                    + 0.54 * separation(u, v, *self.neutral[f], w)
                    + 0.6 * offset * w
                    + 2 * rank
                )
                if f in lifts:
                    t, a, b = lifts[f]
                    ready = max(t + flight_time(separation(u, v, a, b, w)), self.started[f] + CYCLE[rank])
                    cost += 1000 * max(0, ready - when) + max(0, 0.054 - (now - t)) * 62
                if now - tip.seen < 0.065:
                    # Keep a committed finger when the head jitters a few pixels.
                    delta = separation(u, v, tip.tx, tip.ty, w)
                    cost -= 12 * max(0, 1 - max(0, delta - 4) / 9)
                for g, (e, a, b, _) in booked.items():
                    gap = abs(e - eta)
                    if gap < 0.18:
                        cost += self._pair(f, u, v, g, a, b) * max(0.18, 1 - gap * 5)
                for g, c in active.items():
                    if c.until > when - 0.04:
                        cost += self._pair(f, u, v, g, c.x, c.y)
                options.append((cost, f, u, v))
            _, f, u, v = min(options)
            # Start braking and descending earlier. This does not advance the clock.
            booked[f] = (eta - 0.028, u, v, kind)
            cues[f] = cue
            free.remove(f)
        self.cues = cues
        return booked

    def choose(self, now, x, y, angle, kind, available, active, lifts, limit, constrain):
        cs, sn = math.cos(angle), math.sin(angle)
        options = []
        for f in available:
            tip = self.tips[f]
            lane = abs((tip.x - x) * cs + (tip.y - y) * sn / ASPECT)
            if lane > 0.082:
                continue
            aim = self.station(f, x, y, cs, sn)
            gap = distance(*aim, tip.x, tip.y)
            if gap > 0.132:
                continue
            priority = (lane + 0.4 * gap) * self.width + f // 2
            if f in self.cues:
                eta, a, b, _ = self.cues[f]
                if distance(a, b, x, y) < 0.065:
                    priority -= 6
                elif eta < 0.16:
                    priority += 4
            options.append((priority, f, aim))
        # The original actuator still checks every candidate, including flight,
        # recovery, velocities, finger ordering, posture and final descent.
        for _, f, (u, v) in sorted(options):
            hit = super().choose(now, u, v, angle, kind, (f,), active, lifts, limit, constrain)
            if hit:
                return hit
        return None


class LaneController(Controller):
    """Keep individual cues separate from the physical stations of held pads."""

    def __init__(self, tuning, *, timing=None):
        if not (tuning.hands and tuning.anatomical and tuning.linked_fingers and tuning.anticipate):
            raise ValueError("The lane model requires articulated, linked hands with anticipation")
        self.follow = {}
        super().__init__(
            replace(tuning, tap_duration=0.035, flick_duration=0.057, flick_distance=0.072, drag_gap=0.106),
            timing=timing,
        )

    def _hands(self):
        return LaneHands(self.cfg.fingers, self.cfg.width_mm, self.cfg.lead)

    def reset(self, released_at=None):
        self.follow.clear()
        return super().reset(released_at)

    def _preview(self, now):
        targets = []
        self.hands.angles = {}
        for tr in self.tracks:
            if tr.fired:
                continue
            o = tr.last
            if tr.landing is not None:
                deadline, x, y = tr.landing
                if now > deadline:
                    continue
                eta = -0.12 + (deadline - now) * 0.45
            else:
                if (
                    tr.t != now
                    or o.kind == SUSTAIN
                    or not -0.11 <= o.eta <= 0.31
                    or o.score < 0.30
                    or (tr.hits == 1 and o.score < 0.56)
                ):
                    continue
                x, y = constrain(o.landing_x, o.landing_y, o.angle)
                eta = o.eta
            cue = (eta, x, y, o.kind)
            targets.append(cue)
            self.hands.angles[cue] = o.angle
        return sorted(targets, key=lambda q: q[0] + (0.025 if q[3] == DRAG else 0))[: self.cfg.fingers]

    def _begin(self, tr, x, y, now, events):
        previous = tr.landing
        o = tr.last
        if o.kind == DRAG:
            cs, sn = math.cos(o.angle), math.sin(o.angle)
            for c in self.active.values():
                if now > c.start and abs((c.x - x) * cs + (c.y - y) * sn / ASPECT) < 0.06:
                    tr.fired = True
                    tr.finger = c.finger
                    self.debug.append((DRAG, c.finger, c.x, c.y, o.eta, o.score))
                    if c.kind == DRAG:
                        c.until = max(c.until, now + 0.075)
                    return
        super()._begin(tr, x, y, now, events)
        if not tr.fired and tr.landing is not None and previous is None:
            # One bounded grace period lets an already prepared strike finish.
            tr.landing = now + clip(o.eta + 0.081, 0.034, 0.158), x, y
        if tr.fired and tr.finger in self.active:
            c = self.active[tr.finger]
            if c.kind == HOLD and c.start == now:
                self.follow[c.finger] = (x, y)

    def _follow_holds(self, now):
        candidates = []
        for index, tr in enumerate(self.tracks):
            o = tr.last
            if tr.t != now or o.kind not in (HOLD, SUSTAIN) or (o.kind == HOLD and o.eta > 0.038):
                continue
            for f, c in self.active.items():
                if c.kind != HOLD:
                    continue
                if o.kind == HOLD and now - c.start > 0.13 and tr.finger != f:
                    continue
                if o.score < 0.36 or (tr.finger != f and o.score < 0.48):
                    continue
                x, y = self.follow.get(f, (c.x, c.y))
                gap = distance(x, y, o.x, o.y)
                lane = abs((c.x - o.x) * math.cos(o.angle) + (c.y - o.y) * math.sin(o.angle) / ASPECT)
                if gap < 0.125 or (lane < 0.046 and gap < 0.25):
                    cost = gap + 0.55 * lane - (0.045 if tr.finger == f else 0)
                    candidates.append((cost, index, f))
        used, seen = set(), set()
        for _, index, f in sorted(candidates):
            if f in used or index in seen:
                continue
            c, tr = self.active[f], self.tracks[index]
            o = tr.last
            tr.fired, tr.finger = True, f
            self.follow[f] = (o.x, o.y)
            cs, sn = math.cos(o.angle), math.sin(o.angle)
            # Keep the planted finger quiet until the lane moves under it.
            delta = (o.x + tr.vx * 0.033 - c.x) * cs + (o.y + tr.vy * 0.033 - c.y) * sn / ASPECT
            delta = math.copysign(max(0, abs(delta) - 0.025), delta)
            c.tx, c.ty = constrain(c.x + delta * cs, c.y + delta * sn * ASPECT)
            c.until = now + clip(o.tail + 0.022, 0.072, self.cfg.hold_grace)
            used.add(f)
            seen.add(index)
