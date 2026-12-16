"""Interpret the spatial policy as time-consistent, bounded multi-finger gestures."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .android import Phase, Touch
from .spec import ASPECT, DRAG, FLICK, HOLD, SUSTAIN, TAP
from .vision import Intent


@dataclass(frozen=True, slots=True)
class Tuning:
    lead: float = 0.045
    threshold: float = 0.48
    q_margin: float = 0.0
    confirm_holds: bool = True
    readiness: float = 0.42
    refractory: float = 0.079
    tap_duration: float = 0.043
    hold_grace: float = 0.134
    merge_flicks: bool = False
    drag_confidence: float = 0.0
    drag_gap: float = 0.156
    drag_range: float = 0.195
    flick_duration: float = 0.071
    flick_distance: float = 0.113
    fingers: int = 8
    reach_limit: float = 3.8


def distance(x, y, u, v):
    return math.hypot(x - u, (y - v) / ASPECT)


def clip(v, lo, hi):
    return min(hi, max(lo, v))


def constrain(x, y, angle=None):
    """Keep gestures away from Android edge swipes and the pause area.

    For oblique lines compensate along the other axis to preserve note position.
    Bound the compensation so a nearly horizontal note never jumps vertically.
    """
    u, v = clip(x, 0.065, 0.935), clip(y, 0.12, 0.88)
    if angle is not None and (u != x or v != y):
        c, s = math.cos(angle), math.sin(angle)
        if u != x and abs(s) > 0.45:
            v = clip(v + clip((x - u) * ASPECT * c / s, -0.09, 0.09), 0.12, 0.88)
        elif v != y and abs(c) > 0.45:
            u = clip(u + clip((y - v) * s / (ASPECT * c), -0.055, 0.055), 0.065, 0.935)
    if u < 0.093 and v < 0.16:
        v = 0.16
    return u, v


@dataclass(slots=True)
class Track:
    last: Intent
    t: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    fired: bool = False
    finger: int | None = None
    peak: float = 0.0
    score_mean: float = 0.0
    certainty_mean: float = 0.0
    eta_rate: float = 0.0
    age: float = 0.0
    same_kind: int = 1
    head_at: float = -math.inf

    def __post_init__(self):
        self.peak = self.score_mean = self.last.score
        self.certainty_mean = self.last.certainty
        if self.last.kind == HOLD and self.last.score >= 0.46:
            self.head_at = self.t

    def cost(self, obs, now):
        dt = now - self.t
        if dt <= 0 or dt > 0.087:
            return 1.0
        old = self.last
        position = distance(old.x + self.vx * dt, old.y + self.vy * dt, obs.x, obs.y)
        when = abs(old.eta - dt - obs.eta)
        related = old.kind == obs.kind or {old.kind, obs.kind} == {HOLD, SUSTAIN}
        if when > 0.15 and not (old.kind == SUSTAIN or obs.kind == SUSTAIN):
            return 1.0
        return position + 0.16 * min(when, 0.2) + (0 if related else 0.023)

    def see(self, obs, t):
        dt = t - self.t
        factor = 0.8 if self.hits == 1 else 0.45
        self.vx += (clip((obs.x - self.last.x) / dt, -4, 4) - self.vx) * factor
        self.vy += (clip((obs.y - self.last.y) / dt, -6, 6) - self.vy) * factor
        self.peak = max(self.peak, obs.score)
        self.score_mean += (obs.score - self.score_mean) * 0.30
        self.certainty_mean += (obs.certainty - self.certainty_mean) * 0.30
        self.eta_rate += (clip((obs.eta - self.last.eta) / dt, -4, 4) - self.eta_rate) * factor
        self.age += dt
        self.same_kind = self.same_kind + 1 if self.last.kind == obs.kind else 1
        if obs.kind == HOLD and obs.score >= 0.46:
            self.head_at = t
        self.last, self.t = obs, t
        self.hits += 1


@dataclass(slots=True)
class Contact:
    finger: int
    kind: int
    x: float
    y: float
    start: float
    until: float
    tx: float
    ty: float
    ox: float
    oy: float
    moves: int = 0
    sweep: tuple[float, float] | None = None


class Controller:
    def __init__(self, tuning=Tuning(), *, timing=None):
        if not 1 <= tuning.fingers <= 10:
            raise ValueError("Use between one and ten fingers")
        if not (0 < tuning.threshold < 1) or not (0 <= tuning.lead <= 0.15):
            raise ValueError("Expected 0 < threshold < 1 and a lead between 0 and 150 ms")
        if not math.isfinite(tuning.reach_limit) or tuning.reach_limit < 0:
            raise ValueError("Use a nonnegative reach speed")
        if not 0 <= tuning.drag_confidence <= 1:
            raise ValueError("Drag confidence must be in [0, 1]")
        self.cfg = tuning
        self.timing = timing
        self.tracks = []
        self.active = {}
        self.lifted = {}
        self.recent = []
        self.approaches = []
        self.last_time = None
        self.debug = []

    def reset(self, released_at=None):
        """End every contact. Within a session keep the last lift for each finger."""
        events = [Touch(Phase.UP, f.finger, f.x, f.y) for f in self.active.values()]
        if released_at is None:
            self.lifted.clear()
        else:
            for contact in self.active.values():
                self.lifted[contact.finger] = released_at, contact.x, contact.y
        self.active.clear()
        self.tracks.clear()
        self.recent.clear()
        self.approaches.clear()
        self.last_time = None
        self.debug.clear()
        return events

    def _associate(self, now, intents):
        self.tracks = [tr for tr in self.tracks if now - tr.t < 0.087]
        options = []
        for i, tr in enumerate(self.tracks):
            for j, o in enumerate(intents):
                cost = tr.cost(o, now)
                if cost < 0.069 + min(0.05, (now - tr.t) * 0.7):
                    options.append((cost, i, j))
        used = set()
        linked = set()
        for _, i, j in sorted(options):
            if i not in linked and j not in used:
                self.tracks[i].see(intents[j], now)
                used.add(j)
                linked.add(i)
        self.tracks.extend(Track(o, now) for j, o in enumerate(intents) if j not in used)

    def _land(self, o):
        dx = clip(o.landing_x - o.x, -0.092, 0.092)
        dy = clip(o.landing_y - o.y, -0.16, 0.16)
        return constrain(o.x + 0.86 * dx, o.y + 0.86 * dy, o.angle)

    def _follow_holds(self, now):
        candidates = []
        for j, tr in enumerate(self.tracks):
            if tr.t != now or tr.last.kind not in (SUSTAIN, HOLD):
                continue
            o = tr.last
            if o.kind == HOLD and o.eta > 0.038:
                continue
            for finger, c in self.active.items():
                if c.kind == HOLD:
                    d = distance(c.x, c.y, o.x, o.y)
                    if self.cfg.confirm_holds:
                        # A new approaching head belongs to a new gesture. Decorative
                        # marks near the old tail cannot keep its finger alive.
                        if o.kind == HOLD and now - c.start > 0.13 and tr.finger != finger:
                            continue
                        if o.score < 0.38 or (tr.finger != finger and (o.score < 0.50 or d > 0.085)):
                            continue
                    if d < 0.14:
                        candidates.append((d - (0.025 if tr.finger == finger else 0), finger, j))
        used, seen = set(), set()
        for _, finger, j in sorted(candidates):
            if finger in used or j in seen:
                continue
            used.add(finger)
            seen.add(j)
            c = self.active[finger]
            tr = self.tracks[j]
            o = tr.last
            tr.fired = True
            tr.finger = finger
            c.tx, c.ty = constrain(o.x + tr.vx * 0.025, o.y + tr.vy * 0.025, o.angle)
            c.until = now + clip(o.tail + 0.022, 0.072, self.cfg.hold_grace)

    def _recover(self, tr, now):
        # A sustain is normally an instruction to move an existing contact.
        # Starting a new one needs evidence of an approaching hold or a stable
        # high-confidence body. Leave fingers free for independently arriving notes.
        o = tr.last
        if now - tr.head_at < 0.14 and o.score >= 0.5:
            return True
        if tr.same_kind < 3 or o.score < 0.80 or tr.score_mean < 0.64 or o.certainty < 0.85:
            return False
        holds = [c for c in self.active.values() if c.kind == HOLD]
        return len(holds) < 2 and not any(distance(c.x, c.y, o.x, o.y) < 0.12 for c in holds)

    def _select(self, now):
        for tr in sorted(self.tracks, key=lambda tr: tr.last.score, reverse=True):
            o = tr.last
            if tr.fired or tr.t != now or o.score < self.cfg.threshold:
                continue
            if not -0.115 <= o.eta <= 0.18:
                continue
            if self.timing is not None and o.kind != SUSTAIN:
                if self.timing.advantage(tr) <= self.cfg.q_margin:
                    continue
            else:
                if tr.hits == 1 and o.score < 0.63:
                    continue
                if o.kind == SUSTAIN and (tr.hits < 2 or o.score < 0.46):
                    continue
                if o.kind == SUSTAIN and self.cfg.confirm_holds and not self._recover(tr, now):
                    continue
                lead = self.cfg.lead + (0.027 if o.kind == FLICK else 0.018 if o.kind == DRAG else 0)
                if o.eta > lead and not (o.ready > 0.76 and o.eta < lead + 0.03):
                    continue
                if o.eta > 0.02 and o.ready < self.cfg.readiness and o.kind not in (DRAG, FLICK):
                    continue
            x, y = self._land(o)
            if any(
                distance(x, y, u, v) < 0.047 and now - t < self.cfg.refractory for t, u, v in self.recent
            ):
                continue
            yield tr, x, y

    def _reachable(self, finger, x, y, now):
        """Leave one fingertip time to lift and move before reassigning it."""
        if not self.cfg.reach_limit or finger not in self.lifted:
            return True
        t, u, v = self.lifted[finger]
        return now - t >= max(0.012, distance(u, v, x, y) / self.cfg.reach_limit)

    def _reach(self, finger, x, y, now):
        """Penalize abrupt repositioning between touches and crossing the other hand."""
        side = finger % 2
        rank = finger // 2
        left_home = max(0.08, 0.36 - 0.13 * rank)
        home = 1 - left_home if side else left_home
        effort = 0.060 * rank + 0.40 * abs(x - home)
        if side != int(x >= 0.5):
            effort += 0.055 + 0.45 * abs(x - 0.5)
        if finger in self.lifted:
            t, u, v = self.lifted[finger]
            gap = max(0.0, now - t)
            d = distance(x, y, u, v)
            # Prefer a rested finger to an instantaneous jump after an UP.
            effort += 0.85 * d * math.exp(-gap / 0.46)
            effort += 2.6 * max(0.0, d - 2.8 * gap)
            effort += max(0.0, 0.041 - gap) * 7
        for c in self.active.values():
            if c.finger % 2 != side:
                effort += 0.8 * max(0, c.x - x if side else x - c.x)
        return effort

    def _valid_drag(self, tr, x, y):
        """Demand evidence of approach before starting a faint isolated drag.

        Glowing particle trails can look like ready drag notes. A descending ETA
        and consistent motion support a real target even as its contrast fades.
        An established chain is also evidence for its next point.
        """
        if tr.peak >= self.cfg.drag_confidence:
            return True
        if tr.same_kind >= 3 and -2.1 < tr.eta_rate < -0.38 and math.hypot(tr.vx, tr.vy / ASPECT) >= 0.12:
            return True
        return any(c.kind == DRAG and distance(x, y, c.x, c.y) < 0.152 for c in self.active.values())

    def _remember(self, now, intents, overlaps):
        # An isolated crop can contain another, unrelated note crossing this
        # lane. Vote once per frame at the projected landing time and location.
        self.approaches = [a for a in self.approaches if 0 < now - a[0] < 0.215]
        for index, probability in overlaps:
            o = intents[index]
            if probability >= 0.90 and o.kind != SUSTAIN:
                self.approaches.append((now, now + o.eta, *self._land(o)))

    def _overlap(self, now, o, x, y):
        support = {
            seen
            for seen, when, u, v in self.approaches
            if abs(now + o.eta - when) <= 0.062 and distance(x, y, u, v) < 0.068
        }
        return len(support) >= 5

    @staticmethod
    def _flick_endpoint(x, y, angle, length):
        dx = length * math.sin(angle)
        dy = -length * ASPECT * math.cos(angle)
        if not (0.065 < x + dx < 0.935 and 0.12 < y + dy < 0.88) or (x + dx < 0.093 and y + dy < 0.16):
            dx, dy = -dx, -dy
        return constrain(x + dx, y + dy)

    def _begin(self, tr, x, y, now, events):
        o = tr.last
        kind = HOLD if o.kind == SUSTAIN else o.kind
        sweep = None
        angle, tail = o.angle, o.tail
        if self.cfg.merge_flicks and o.kind != SUSTAIN and self._overlap(now, o, x, y):
            # A single fingertip presses the hold, strokes normal to the
            # line, then glides back to follow the moving sustain.
            kind = HOLD
            tail = max(0.16, tail)
            u, v = self._flick_endpoint(x, y, angle, 0.080)
            sweep = u - x, v - y
        if kind == DRAG:
            if not self._valid_drag(tr, x, y):
                return
            near = [
                c
                for c in self.active.values()
                if c.kind == DRAG
                and now > c.until - self.cfg.drag_gap + 0.012
                and distance(x, y, c.x, c.y) < self.cfg.drag_range
            ]
            if near:
                c = min(near, key=lambda c: distance(c.x, c.y, x, y))
                c.tx, c.ty = x, y
                c.until = now + self.cfg.drag_gap
                tr.fired = True
                tr.finger = c.finger
                self.recent.append((now, x, y))
                self.debug.append((kind, c.finger, x, y, o.eta, o.score))
                return
        free = [
            k for k in range(self.cfg.fingers) if k not in self.active and self._reachable(k, x, y, now)
        ]
        if not free:
            return
        finger = min(free, key=lambda k: self._reach(k, x, y, now))
        duration = self.cfg.tap_duration
        tx, ty = x, y
        if kind == FLICK:
            tx, ty = self._flick_endpoint(x, y, angle, self.cfg.flick_distance)
            duration = self.cfg.flick_duration + 0.032
        elif kind == HOLD:
            duration = clip(tail + 0.015, 0.12, 0.31)
        elif kind == DRAG:
            duration = self.cfg.drag_gap
        c = Contact(finger, kind, x, y, now, now + duration, tx, ty, x, y, sweep=sweep)
        self.active[finger] = c
        self.recent.append((now, x, y))
        self.debug.append((kind, finger, x, y, o.eta, o.score))
        tr.fired = True
        tr.finger = finger
        events.append(Touch(Phase.DOWN, finger, x, y))

    def _advance(self, now, dt, events):
        for f, c in list(self.active.items()):
            if now <= c.start:
                continue
            if now >= c.until and (c.kind != FLICK or c.moves >= 2 or now - c.start > 0.2):
                events.append(Touch(Phase.UP, f, c.x, c.y))
                self.lifted[f] = now, c.x, c.y
                del self.active[f]
                continue
            if c.kind == TAP:
                continue
            if c.kind == FLICK:
                a = min(1.0, (now - c.start) / self.cfg.flick_duration)
                if c.moves == 0:
                    a = min(a, 0.43)
                a = a * a * (3 - 2 * a)
                nx, ny = c.ox + a * (c.tx - c.ox), c.oy + a * (c.ty - c.oy)
            else:
                tx, ty = c.tx, c.ty
                if c.sweep:
                    phase = (now - c.start) / 0.128
                    if phase < 1:
                        lift = math.sin(math.pi * phase) ** 2
                        tx, ty = constrain(tx + c.sweep[0] * lift, ty + c.sweep[1] * lift)
                    else:
                        c.sweep = None
                d = distance(c.x, c.y, tx, ty)
                rate = 3.6 if c.kind == DRAG else 2.7
                a = min(1 - math.exp(-dt / 0.013), rate * dt / max(1e-5, d))
                nx, ny = c.x + (tx - c.x) * a, c.y + (ty - c.y) * a
            if distance(c.x, c.y, nx, ny) > 0.0018:
                c.x, c.y = constrain(nx, ny)
                c.moves += 1
                events.append(Touch(Phase.MOVE, f, c.x, c.y))

    def update(self, ts: float, intents: list[Intent], *, overlaps=()) -> list[Touch]:
        events = []
        if self.last_time is not None and (ts - self.last_time > 0.22 or ts < self.last_time):
            events = self.reset(ts if ts >= self.last_time else None)
        if self.last_time == ts:
            return events
        self.debug.clear()
        dt = ts - self.last_time if self.last_time is not None else 1 / 60
        self.last_time = ts
        self.recent = [p for p in self.recent if ts - p[0] < self.cfg.refractory]
        self._associate(ts, intents)
        if self.cfg.merge_flicks:
            self._remember(ts, intents, overlaps)
        self._follow_holds(ts)
        self._advance(ts, dt, events)
        for tr, x, y in self._select(ts):
            self._begin(tr, x, y, ts, events)
        return events
