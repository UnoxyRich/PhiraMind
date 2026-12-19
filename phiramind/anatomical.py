"""Causal fingertip reservations for the articulated tabletop player.

We move the whole rig toward visible cues before testing the strike. A strike
uses the pad's *current* horizontal location. Missing the lane is allowed,
snapping the fingertip to the requested target is not.
"""

from __future__ import annotations

import math
from collections import Counter

from .android import Phase, Touch
from .body import AIM, CYCLE, PLANT, RELEASE, SLIDE, Body
from .hands import Hands, flight_time, inversion, posture, separation, span, switch_excess
from .spec import ASPECT, DRAG, FLICK, HOLD


class PhysicalHands(Hands):
    reservation_cost = (0, 4, 11, 18)
    strike_cost = (0, 1, 2, 3)

    def __init__(self, count, width):
        if count > 8:
            raise ValueError("The tabletop hand profile supports up to eight playing fingers")
        super().__init__(count, width, True, True, True)
        self.body = Body(width)
        for f, tip in enumerate(self.tips):
            tip.pin(*self.body.tip(f))
        self.reservations = {}
        self.stats = Counter()
        self.started = [-math.inf] * count
        self.forecasts = []

    def anticipated(self, tr, now):
        # A head can change detector cell, split, or momentarily pass behind
        # a sustain. Preserve its preparation time only if the previous
        # forecast independently agreed on both lane and beat.
        if tr.age >= 0.083:
            return True
        o = tr.last
        return any(
            now - t >= 0.083
            and kind == o.kind
            and abs(due - now - o.eta) <= 0.065
            and separation(o.landing_x, o.landing_y, x, y, self.width) < 9.5
            for t, due, x, y, kind in self.forecasts
        )

    def _pair(self, f, x, y, g, u, v):
        w = self.width
        gap = separation(x, y, u, v, w)
        same = f % 2 == g % 2
        wrong = inversion(f, x, g, u, w)
        # Prefer an open fan. A reversal with a held finger is particularly
        # expensive because the hand has to wait for that anchor to lift.
        cost = 2.8 * max(0, wrong + 13) + 1.75 * max(0, 14 - gap)
        if same:
            cost += 0.36 * abs(gap - 21 * abs(f // 2 - g // 2)) + 1.4 * max(0, gap - span(f, g) + 4)
        return cost

    def _reserve(self, now, targets, active, lifts):
        w = self.width
        booked = {}
        free = [f for f in range(len(self.tips)) if f not in active]
        for eta, x, y, kind in targets:
            if any(
                separation(x, y, a, b, w) < 8 and abs(eta - t) < 0.048 for t, a, b, _ in booked.values()
            ):
                continue
            when = now + max(0, eta - 0.045)
            best = None
            for f in free:
                tip = self.tips[f]
                hx, hy = self.homes[f]
                rank = f // 2
                d = separation(x, y, tip.x, tip.y, w)
                score = 0.84 * d + 0.24 * separation(x, y, hx, hy, w) + self.reservation_cost[rank]
                score += max(0, abs(0.5 - x) * w - 4) * 0.87 if (x > 0.5) != (f % 2 == 1) else 0
                # The index is usually worth keeping free inside a long hold.
                if kind in (HOLD, DRAG) and rank == 0:
                    score += min(18, max(0, abs(x - 0.5) * w - 26) * 0.72)
                if f in lifts:
                    t, u, v = lifts[f]
                    cost = (
                        max(t + flight_time(separation(x, y, u, v, w)), self.started[f] + CYCLE[rank])
                        - when
                    )
                    score += 570 * max(0, cost)
                    if now - t < 0.05:
                        score += 6
                if now - tip.seen < 0.065:
                    delta = separation(x, y, tip.tx, tip.ty, w)
                    score += -16 if delta < 11 else 3
                for g, (e, a, b, _) in booked.items():
                    if abs(e - eta) < 0.135:
                        score += self._pair(f, x, y, g, a, b) * max(0.2, 1 - abs(e - eta) * 5)
                for g, c in active.items():
                    if c.until > when - 0.035:
                        score += self._pair(f, x, y, g, c.x, c.y)
                if best is None or score < best[0]:
                    best = (score, f)
            if best is None:
                break
            f = best[1]
            booked[f] = (eta, x, y, kind)
            free.remove(f)
        return booked

    def prepare(self, now, dt, targets, active, lifts):
        self.hits = [a for a in self.hits if now - a[0] < 0.22]
        self.now = now
        self.forecasts = [r for r in self.forecasts if now - r[0] < 0.31]
        self.forecasts.extend((now, now + e, x, y, k) for e, x, y, k in targets if e > 0.085)
        b = self.body
        booked = self._reserve(now, targets, active, lifts)
        b.goals[:] = 0
        for f, tip in enumerate(self.tips):
            if f in active:
                c = active[f]
                moving = separation(*b.tip(f), c.x, c.y, self.width) > 0.00001
                b.target(f, SLIDE if moving else PLANT, c.x, c.y)
            elif f in lifts and lifts[f][0] == now:
                b.target(f, RELEASE, *b.tip(f))
            elif f in booked:
                eta, x, y, _ = booked[f]
                tip.tx, tip.ty, tip.seen = x, y, now
                # Leave room to finish braking inside the permitted glass.
                # Clipping a final packet would detach it from the pad.
                mx, my = 2.35 / self.width, 3.0 * ASPECT / self.width
                u = max(0.065 + mx, min(0.935 - mx, x))
                v = max((0.16 if u < 0.093 + mx else 0.12) + my, min(0.88 - my, y))
                b.target(f, AIM, u, v, eta)
            elif 0 <= now - tip.seen < 0.056:
                b.target(f, AIM, tip.tx, tip.ty, 0.07, 0.46)
        self.reservations = booked
        b.step(dt)
        for f, tip in enumerate(self.tips):
            x, y = b.tip(f)
            tip.vx = (x - tip.x) * self.width / dt
            tip.vy = (y - tip.y) * self.width / (ASPECT * dt)
            tip.x, tip.y = x, y
            if f in active:
                c = active[f]
                if separation(x, y, c.x, c.y, self.width) > 0.45:
                    self.stats["limited_moves"] += 1
                c.x, c.y = x, y
                tip.seen = -math.inf

    def actuate(self, events):
        # The controller requested these slides. The socket gets only the
        # bounded locations that the articulated actuator actually reached.
        for i, e in enumerate(events):
            if e.phase == Phase.MOVE:
                events[i] = Touch(Phase.MOVE, e.finger, *self.body.tip(e.finger))

    def choose(self, now, x, y, angle, kind, available, active, lifts, limit, constrain):
        cs, sn = math.cos(angle), math.sin(angle)
        w = self.width
        options = []
        for f in available:
            rank = f // 2
            if now - self.started[f] < CYCLE[rank]:
                continue
            tip = self.tips[f]
            u, v = tip.x, tip.y
            if constrain(u, v) != (u, v):
                continue
            dx, dy = (u - x) * w, (v - y) * w / ASPECT
            lane, depth = abs(dx * cs + dy * sn), abs(dy * cs - dx * sn)
            if lane > min(9, w * 0.048) or depth > min(23, w * 0.116):
                continue
            if f in lifts:
                t, a, b = lifts[f]
                d = separation(u, v, a, b, w)
                if now - t < flight_time(d) or (limit and d > (now - t) * limit * w):
                    continue
            if any(not math.isfinite(posture(f, u, v, g, c.x, c.y, w)) for g, c in active.items()):
                continue
            if any(
                g not in (f, *active) and now - t < 0.34 and switch_excess(f, u, v, g, a, b, now - t, w) > 0
                for g, (t, a, b) in lifts.items()
            ):
                continue
            # An ordinary tap needs a controlled landing. A flick can start
            # while the pad still has some tangential velocity.
            velocity = math.hypot(tip.vx, tip.vy)
            if velocity > (730 if kind in (FLICK, DRAG) else 535):
                continue
            if not self.body.press(f):
                continue
            cost = 2.5 * lane + 0.88 * depth + velocity * 0.008 + self.strike_cost[rank]
            if f in self.reservations:
                _, a, b, _ = self.reservations[f]
                if separation(x, y, a, b, w) < 11:
                    cost -= 4
            options.append((cost, f, u, v))
        if not options:
            self.stats["wait_frames"] += 1
            return None
        _, f, u, v = min(options)
        if not self.body.press(f, commit=True):
            raise ArithmeticError("A valid landing changed before dispatch")
        tip = self.tips[f]
        self.hits.append((now, f, x, y))
        tip.rapid = now - self.last_press < 0.135 or now - self.started[f] < 0.235
        tip.last_down = self.last_press = self.started[f] = now
        tip.pin(u, v)
        self.stats["presses"] += 1
        return f, u, v
