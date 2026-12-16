"""A two-hand, tabletop posture. Geometry uses millimetres in a landscape playfield."""

from __future__ import annotations

import math
from itertools import combinations

from .spec import ASPECT, DRAG, FLICK, HOLD

# These are adjustable engineering assumptions for the controller. No biometric
# measurements or human key logs enter the model.
TABLET_MM = 210.0
MIN_LIFT = 0.038
MAX_SPEED = 1150.0  # mm/s at the fastest part of an unsupported movement
MAX_ACCEL = 19000.0  # mm/s²
PAD = 9.5
# Two independent nearest-pixel roundings can reduce the separation by
# sqrt(2) pixels. Reserve that margin even at 360 mm per 960-pixel field.
PIXEL_MARGIN = 0.56
WRIST_SPEED = 700.0
# Index, middle, ring, little, optional thumb. Each pair is left then right.
NAMES = ("index", "middle", "ring", "little", "thumb")


def label(finger):
    return ("L" if finger % 2 == 0 else "R") + str(1 + finger // 2)


def separation(x, y, u, v, width=TABLET_MM):
    return width * math.hypot(x - u, (y - v) / ASPECT)


def order(finger):
    return -1 if finger // 2 == 4 else finger // 2


def span(finger, other):
    apart = abs(order(finger) - order(other))
    if max(finger, other) >= 8:
        return 74 + 20 * apart
    return (0, 51, 76, 98)[apart]


def flight_time(d):
    """Time budget for a zero-velocity, zero-acceleration lift and landing.

    The minimum-jerk curve 10t³-15t⁴+6t⁵ has peak velocity 15/8 and
    peak absolute acceleration 10/sqrt(3) in normalized time.
    """
    return max(MIN_LIFT, 1.875 * d / MAX_SPEED, math.sqrt(10 / math.sqrt(3) * d / MAX_ACCEL))


def inversion(finger, x, other, u, width=TABLET_MM):
    """Horizontal distance from the expected left-to-right ordering, in mm."""
    if finger % 2 != other % 2:
        left = finger % 2 == 0
    else:
        left = (order(finger) > order(other)) == (finger % 2 == 0)
    return width * (x - u if left else u - x)


def home(f, width):
    """Relaxed position, with middle and ring above index and pinky."""
    side = 1 if f % 2 else -1
    i = f // 2
    dx = (0, 21, 41, 58, -30)[i] / width
    dy = (0, -6, -3, 7, 26)[i] * ASPECT / width
    return max(0.06, min(0.94, 0.5 + side * (0.119 + dx))), min(0.88, 0.72 + dy)


def posture(f, x, y, g, u, v, width):
    """Hard contact limits and a soft cost for a strained hand."""
    d = separation(x, y, u, v, width)
    if d < PAD + PIXEL_MARGIN:
        return math.inf
    rev = inversion(f, x, g, u, width)
    if f % 2 != g % 2:
        if rev > 14 - PIXEL_MARGIN:
            return math.inf
        return 1.4 * max(0, rev + 6)
    if rev > 10 - PIXEL_MARGIN or d > span(f, g) - PIXEL_MARGIN:
        return math.inf
    natural = (21 if max(f, g) < 8 else 27) * abs(order(f) - order(g))
    return 0.37 * abs(d - natural) + 1.2 * max(0, rev + 4) + 0.35 * max(0, abs(y - v) * width / ASPECT - 22)


def switch_excess(f, x, y, g, u, v, gap, width):
    """A hand cannot reappear elsewhere just because a different finger was lifted."""
    if f == g:
        return 0.0
    same = f % 2 == g % 2
    over = inversion(f, x, g, u, width) - (10 if same else 14)
    if same:
        over = max(over, separation(x, y, u, v, width) - span(f, g))
    return max(0.0, over - gap * WRIST_SPEED)


def limit_move(f, x, y, tx, ty, others, width):
    """Clip a segment against fingertip pads, hand spread and ordering.

    For each pad, preserve the half-plane tangent to its near side. The full
    movement then clears that pad, even on frames that would skip across it.
    """
    u, v = (tx - x) * width, (ty - y) * width / ASPECT
    step_sq = u * u + v * v
    if step_sq < 1e-10:
        return x, y
    a = 1.0
    for g, other in others.items():
        if f == g:
            continue
        dx, dy = (x - other.x) * width, (y - other.y) * width / ASPECT
        squared = dx * dx + dy * dy
        dot = dx * u + dy * v
        if dot < 0:
            a = min(a, (squared - (PAD + PIXEL_MARGIN) * math.sqrt(squared)) / -dot)
        same = f % 2 == g % 2
        if same:
            delta = (span(f, g) - PIXEL_MARGIN) ** 2 - squared
            if step_sq + 2 * dot > delta:
                a = min(a, (math.sqrt(max(0, dot * dot + step_sq * delta)) - dot) / step_sq)
        rev = inversion(f, x, g, other.x, width)
        end = inversion(f, tx, g, other.x, width)
        bound = (10 if same else 14) - PIXEL_MARGIN
        if end > bound and end > rev:
            a = min(a, (bound - rev) / (end - rev))
    a = 1 if a >= 1 else max(0, a - 0.00001)
    return x + (tx - x) * a, y + (ty - y) * a


class Tip:
    """Estimate a free fingertip over the glass. Only DOWN and subsequent moves are sent."""

    __slots__ = ("x", "y", "vx", "vy", "tx", "ty", "seen", "last_down", "rapid")

    def __init__(self, x, y):
        self.x = self.tx = x
        self.y = self.ty = y
        self.vx = self.vy = 0.0
        self.seen = self.last_down = -math.inf
        self.rapid = False

    def move(self, tx, ty, dt, time_left, width):
        dx, dy = (tx - self.x) * width, (ty - self.y) * width / ASPECT
        d = math.hypot(dx, dy)
        # Brake before arrival. Use the remaining forecast horizon to avoid
        # rushing toward a distant cue that may still be moving.
        desired = min(MAX_SPEED, math.sqrt(1.55 * MAX_ACCEL * d), d / max(dt, time_left))
        n = desired / max(d, 0.00001)
        ax, ay = n * dx - self.vx, n * dy - self.vy
        a = min(1, MAX_ACCEL * dt / max(0.00001, math.hypot(ax, ay)))
        self.vx += a * ax
        self.vy += a * ay
        self.x += self.vx * dt / width
        self.y += self.vy * dt * ASPECT / width
        self.x = max(0, min(1, self.x))
        self.y = max(0, min(1, self.y))

    def pin(self, x, y):
        self.x = self.tx = x
        self.y = self.ty = y
        self.vx = self.vy = 0.0
        self.seen = -math.inf


class Hands:
    """Reserve approaching cues, then choose a feasible landing for each press."""

    def __init__(self, count, width, anticipate=False, smooth_landings=False, linked_fingers=False):
        self.width = width
        self.anticipate = anticipate
        self.smooth_landings = smooth_landings
        self.linked_fingers = linked_fingers
        ordered = sorted(range(count), key=lambda f: (f % 2, order(f) if f % 2 else -order(f)))
        self.links = [(f, g, span(f, g) if f % 2 == g % 2 else None) for f, g in combinations(ordered, 2)]
        self.approach = []
        self.step = 0.0
        self.cues = ()
        self.free = ()
        self.now = 0.0
        self.planning = False
        self.homes = [home(f, width) for f in range(count)]
        self.tips = [Tip(*p) for p in self.homes]
        self.hits = []
        self.last_press = -math.inf

    def followup(self, f, x, y, when, kind):
        """Keep an affordable route to the next visible notes while this digit is busy.

        A ring finger may be farther away, but putting it on an outer hold can
        keep the index free for an inside tap. Score only the next few cues.
        The 16 mm dead zone also excludes the candidate's own moving image.
        """
        window = {HOLD: 0.238, DRAG: 0.137, FLICK: 0.095}.get(kind, 0.062)
        cost = 0.0
        for eta, u, v, _ in self.cues:
            delay = eta - 0.045 - (when - self.now)
            if delay > window:
                break
            if (self.planning and delay < -0.045) or separation(x, y, u, v, self.width) < 16:
                continue
            best = 48.0
            for g in self.free:
                if g == f:
                    continue
                strain = posture(f, x, y, g, u, v, self.width)
                if strain >= best:
                    continue
                tip = self.tips[g]
                # A late reservation outside the relaxed landing area is
                # unlikely to make the note. Actual presses still have to
                # pass every lift, reach, wrist and spacing constraint.
                d = separation(u, v, tip.x, tip.y, self.width)
                if d > 17 + 430 * max(0, eta - 0.05):
                    continue
                best = strain
                if not best:
                    break
            cost += best
        return cost * (0.6 if self.planning else 1.0)

    def cost(self, f, x, y, now, lifts, kind):
        side = f % 2
        rank = f // 2
        hx, hy = self.homes[f]
        tip = self.tips[f]
        w = self.width
        travel = separation(tip.x, tip.y, x, y, w)
        # Favour the first two digits, with ring and little fingers for
        # wider chords or when another digit is occupied.
        effort = (0, 5, 28, 47, 57)[rank] + 0.34 * separation(x, y, hx, hy, w) + 0.64 * travel
        if kind in (HOLD, DRAG):
            # Leave an index finger on the inside of a planted outer note.
            outer = abs(0.5 - x) * w
            if rank == 0:
                effort += min(38, max(0, outer - 22) * 1.32)
            elif rank == 1:
                effort += min(26, max(0, outer - 56) * 1.3)
            elif rank == 2:
                effort -= min(12, max(0, outer - 47) * 0.6)
        if side != int(x >= 0.5):
            effort += 2 + max(0, abs(x - 0.5) * w - 6) * 0.58
        if f in lifts:
            t, u, v = lifts[f]
            d = separation(x, y, u, v, w)
            gap = now - t
            effort += 0.24 * math.exp(-max(0, gap) / 0.35) * d
            effort += 180 * max(0, 0.074 - gap)
        # A rapid repeated hit should roll to a neighbour or the other hand.
        for t, g, u, v in reversed(self.hits):
            if now - t > 0.165:
                break
            if now - t > 0.045 and separation(x, y, u, v, w) < 14:
                if g == f:
                    effort += 56
                elif g % 2 == f % 2:
                    effort += 5
                break
        return effort + self.followup(f, x, y, now, kind) if self.cues else effort

    def prepare(self, now, dt, targets, active, lifts):
        """Advance free tips using only cues already visible on screen."""
        if self.smooth_landings or self.linked_fingers:
            # Preserve the previous frame *before* advancing any predictions.
            # Do not grant another full time step after moving to a forecast.
            self.approach = [(t.x, t.y, t.vx, t.vy) for t in self.tips]
            self.step = min(0.032, dt)
        self.hits = [a for a in self.hits if now - a[0] < 0.18]
        w = self.width
        reserved = {}
        if self.anticipate:
            self.cues = targets[:4]
            self.now = now
            self.free = [f for f in range(len(self.tips)) if f not in active]
            self.planning = True
        for f, c in active.items():
            self.tips[f].pin(c.x, c.y)
        # An upcoming chord can reserve multiple digits. A disappearing cue
        # retains its estimate briefly instead of dragging a hand back home.
        for eta, x, y, kind in targets:
            if any(separation(x, y, u, v, w) < 8 for u, v, _ in reserved.values()):
                continue
            best = None
            for f, tip in enumerate(self.tips):
                if f in active or f in reserved:
                    continue
                when = now + max(0, eta - 0.045)
                cost = self.cost(f, x, y, when, lifts, kind)
                if now - tip.seen < 0.065 and separation(x, y, tip.tx, tip.ty, w) < 12:
                    cost -= 13
                if f in lifts:
                    t, u, v = lifts[f]
                    cost += 350 * max(0, t + flight_time(separation(x, y, u, v, w)) - when)
                for g, (u, v, e) in reserved.items():
                    if abs(e - eta) < 0.055:
                        cost += min(60, posture(f, x, y, g, u, v, w))
                for g, (t, u, v) in lifts.items():
                    if g not in active and when - t < 0.16:
                        cost += min(42, switch_excess(f, x, y, g, u, v, when - t, w) * 2)
                for g, c in active.items():
                    if c.until > when:
                        cost += min(60, posture(f, x, y, g, c.x, c.y, w))
                    elif when - c.until < 0.12:
                        cost += min(42, switch_excess(f, x, y, g, c.x, c.y, when - c.until, w) * 2)
                if best is None or cost < best[0]:
                    best = cost, f
            if best is None:
                break
            reserved[best[1]] = x, y, eta
        self.planning = False
        # Non-playing digits drift with the centre of their own hand.
        offsets = [[], []]
        for f, (hx, hy) in enumerate(self.homes):
            if f in active:
                x, y = active[f].x, active[f].y
            elif f in reserved:
                x, y, _ = reserved[f]
            else:
                continue
            offsets[f % 2].append((x - hx, y - hy))
        for f, tip in enumerate(self.tips):
            if f in active or (f in lifts and lifts[f][0] == now):
                continue
            if f in reserved:
                tip.tx, tip.ty, eta = reserved[f]
                tip.seen = now
                horizon = max(0, eta - 0.096)
            elif now - tip.seen < 0.08:
                horizon = 0.035
            else:
                palm = offsets[f % 2]
                hx, hy = self.homes[f]
                tip.tx = hx + 0.84 * sum(z[0] for z in palm) / max(1, len(palm))
                tip.ty = hy + 0.88 * sum(z[1] for z in palm) / max(1, len(palm))
                horizon = 0.077
            tip.move(tip.tx, tip.ty, min(0.032, max(0.0001, dt)), horizon, w)
        if self.linked_fingers:
            self.settle(now, active)

    def settle(self, now, active):
        """Keep free digits within reach of the rest of their hand.

        Project pairs in anatomical order. A finger already touching the glass
        is fixed. Allow a resting finger to yield more than one aiming at a cue.
        Iterate against the original frame's speed budget, including when a
        new contact requires a second pass. Corrected velocities carry forward.
        """
        w, h = self.width, self.width / ASPECT
        xs = [t.x * w for t in self.tips]
        ys = [t.y * h for t in self.tips]
        old = [(x * w, y * h) for x, y, _, _ in self.approach]
        travel = max(0, self.step * MAX_SPEED - 0.035)
        weight = [
            0 if f in active else 0.14 if now - tip.seen < 0.055 else 1 for f, tip in enumerate(self.tips)
        ]
        pairs = [
            (f, g, spread, weight[f] / (weight[f] + weight[g]))
            for f, g, spread in self.links
            if weight[f] or weight[g]
        ]
        # Leave 1 mm of slack for solver convergence, logging and rounding.
        # Raised fingers may pass over a planted pad during a roll. Prefer
        # 7.5 mm projected clearance for visible tips, with lower priority
        # than a feasible span, ordering and speed.
        for iteration in range(15):
            changed = False
            for f, g, spread, share in pairs:
                u, v = xs[f] - xs[g], ys[f] - ys[g]
                d2 = u * u + v * v
                dx = dy = 0.0
                if spread and d2 > (spread - 1) ** 2:
                    scale = (spread - 1.025) / math.sqrt(d2) - 1
                    dx, dy = u * scale, v * scale
                elif iteration < 3 and max(weight[f], weight[g]) < 1 and d2 < 7.5**2:
                    if d2 > 1e-10:
                        scale = 7.5 / math.sqrt(d2) - 1
                        dx, dy = u * scale, v * scale
                    else:
                        dx = -7.5
                bound = 9 if spread else 13
                if u + dx > bound:
                    dx = bound - 0.025 - u
                if dx or dy:
                    xs[f] += dx * share
                    ys[f] += dy * share
                    xs[g] -= dx * (1 - share)
                    ys[g] -= dy * (1 - share)
                    changed = True
            for f, (x, y) in enumerate(old):
                if not weight[f]:
                    continue
                u, v = xs[f] - x, ys[f] - y
                if u * u + v * v > travel * travel:
                    scale = travel / math.hypot(u, v)
                    xs[f], ys[f] = x + u * scale, y + v * scale
                    changed = True
                xs[f], ys[f] = min(w, max(0, xs[f])), min(h, max(0, ys[f]))
            if not changed:
                break
        for f, tip in enumerate(self.tips):
            if not weight[f] or abs(tip.x * w - xs[f]) + abs(tip.y * h - ys[f]) < 1e-5:
                continue
            if self.step > 0:
                tip.vx = (xs[f] - old[f][0]) / self.step
                tip.vy = (ys[f] - old[f][1]) / self.step
            tip.x, tip.y = xs[f] / w, ys[f] / h

    def landing(self, f, u, v, constrain):
        """Project a press into the last free frame's reachable area.

        Continue the estimated velocity, allow the same acceleration as Tip.move,
        and let the point of contact differ from the fingertip axis by one pad
        radius. The speed budget includes that offset and reserves pixel rounding.
        """
        x, y, vx, vy = self.approach[f]
        w, dt = self.width, self.step
        travel = MAX_SPEED * dt - PIXEL_MARGIN
        if travel <= 0:
            return None
        dx, dy = (u - x) * w, (v - y) * w / ASPECT
        ex, ey = vx * dt, vy * dt
        ax, ay = dx - ex, dy - ey
        radius = MAX_ACCEL * dt**2 + PAD / 2
        correction = math.hypot(ax, ay)
        if correction > radius:
            dx, dy = ex + ax * radius / correction, ey + ay * radius / correction
        elif math.hypot(dx, dy) <= travel:
            return u, v
        scale = min(1, travel / max(1e-8, math.hypot(dx, dy)))
        u, v = constrain(x + dx * scale / w, y + dy * scale * ASPECT / w)
        # Clipping against the pause area or display edge can force a contact
        # back outside the reach envelope. Try another location or digit.
        dx, dy = (u - x) * w, (v - y) * w / ASPECT
        if math.hypot(dx, dy) > travel + 1e-6 or math.hypot(dx - ex, dy - ey) > radius + 1e-6:
            return None
        return u, v

    def choose(self, now, x, y, angle, kind, available, active, lifts, limit, constrain):
        """Search along the note normal to fit close pads without changing the lane."""
        w = self.width
        if self.anticipate:
            # Earlier members of a chord may already have landed this frame.
            self.free = available
        cs, sn = math.cos(angle), math.sin(angle)
        best = None
        recent = [
            (g, now - t, u, v) for g, (t, u, v) in lifts.items() if now - t < 0.55 and g not in active
        ]
        # Prefer the lane centre. The pad can also touch a few mm either
        # side of the centre to complete a stretch or close vertical chord.
        for shift in (0, -4.5, 4.5, -9, 9):
            if best and shift and best[0] < 36:
                break
            for offset in (0, -5.5, 5.5, -11.5, 11.5, -18, 18, -24, 24):
                penalty = 1.15 * abs(offset) + 2.2 * abs(shift)
                if best and penalty >= best[0]:
                    break
                target = constrain(
                    x + (shift * cs - offset * sn) / w, y + (offset * cs + shift * sn) * ASPECT / w, angle
                )
                for f in available:
                    tip = self.tips[f]
                    u, v = target
                    if separation(u, v, tip.x, tip.y, w) > 17.5:
                        continue
                    cost = penalty
                    if self.smooth_landings:
                        pos = self.landing(f, u, v, constrain)
                        if pos is None:
                            continue
                        u, v = pos
                        dx, dy = (u - x) * w, (v - y) * w / ASPECT
                        lane, normal = abs(dx * cs + dy * sn), abs(dy * cs - dx * sn)
                        if lane > 9.0001 or normal > 24.0001:
                            continue
                        cost = max(cost, 2.2 * lane + 1.15 * normal)
                    if f in lifts:
                        t, a, b = lifts[f]
                        travel = separation(u, v, a, b, w)
                        if now - t < flight_time(travel) or (limit and travel > (now - t) * w * limit):
                            continue
                    effort = self.cost(f, u, v, now, lifts, kind) + cost
                    if best and effort >= best[0]:
                        continue
                    for g, c in active.items():
                        effort += posture(f, u, v, g, c.x, c.y, w)
                    if not math.isfinite(effort) or (best and effort >= best[0]):
                        continue
                    if any(switch_excess(f, u, v, g, a, b, gap, w) > 1e-6 for g, gap, a, b in recent):
                        continue
                    best = effort, f, u, v
        if not best:
            return None
        _, f, u, v = best
        tip = self.tips[f]
        self.hits.append((now, f, x, y))
        tip.rapid = now - self.last_press < 0.143 or now - tip.last_down < 0.195
        tip.last_down = self.last_press = now
        tip.pin(u, v)
        if self.anticipate:
            self.cues = [cue for cue in self.cues if separation(x, y, cue[1], cue[2], w) >= 12]
        return f, u, v

    def hovering(self, now, active):
        """Estimated positions for visible cues. These never become Android moves."""
        return [
            (f, tip.x, tip.y)
            for f, tip in enumerate(self.tips)
            if f not in active and 0 <= now - tip.seen < 0.055
        ]

    def dwell(self, f, x, base):
        # A rolling burst has less time on the glass than a relaxed accent.
        return max(
            0.034,
            min(
                0.081,
                base + (0.000 if self.tips[f].rapid else 0.016) + 0.003 * (f // 2) + 0.012 * abs(x - 0.5),
            ),
        )
