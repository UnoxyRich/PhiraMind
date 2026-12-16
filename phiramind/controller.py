"""Interpret the spatial policy as time-consistent, bounded multi-finger gestures."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .android import Phase, Touch
from .hands import TABLET_MM, Hands, limit_move, posture, separation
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
    hands: bool = False
    anticipate: bool = False
    smooth_landings: bool = False
    linked_fingers: bool = False
    timing_history: bool = False
    width_mm: float = TABLET_MM
    anatomical: bool = False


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
    paired: bool = False
    beats: tuple[tuple[float, float], ...] = ()
    landing: tuple[float, float, float] | None = None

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
        # A paired stroke can be followed by an abrupt ETA correction as
        # its head crosses the line. Keep that moving head on the fired track.
        if (
            self.paired
            and self.fired
            and dt <= 0.036
            and old.kind == obs.kind
            and math.cos(obs.angle - old.angle) > 0.947
            and position < 0.022
        ):
            return position
        when = abs(old.eta - dt - obs.eta)
        related = old.kind == obs.kind or {old.kind, obs.kind} == {HOLD, SUSTAIN}
        if when > 0.15 and not (old.kind == SUSTAIN or obs.kind == SUSTAIN):
            return 1.0
        return position + 0.16 * min(when, 0.2) + (0 if related else 0.023)

    def see(self, obs, t):
        dt = t - self.t
        if self.landing is not None and (
            (obs.kind != self.last.kind and {obs.kind, self.last.kind} != {HOLD, SUSTAIN}) or obs.eta > 0.11
        ):
            self.landing = None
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
    combined_eta: float = -math.inf
    handed_off: bool = False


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
        if not 110 <= tuning.width_mm <= 360:
            raise ValueError("Playfield width must be between 110 and 360 mm")
        self.cfg = tuning
        self.timing = timing
        self.hands = self._hands() if tuning.hands else None
        self.tracks = []
        self.active = {}
        self.lifted = {}
        self.recent = []
        self.approaches = []
        self.last_time = None
        self.debug = []

    def _hands(self):
        if self.cfg.anatomical:
            from .anatomical import PhysicalHands

            return PhysicalHands(self.cfg.fingers, self.cfg.width_mm)
        return Hands(
            self.cfg.fingers,
            self.cfg.width_mm,
            self.cfg.anticipate,
            self.cfg.smooth_landings,
            self.cfg.linked_fingers,
        )

    def reset(self, released_at=None):
        """End every contact. Within a session keep the last lift for each finger."""
        events = [Touch(Phase.UP, f.finger, f.x, f.y) for f in self.active.values()]
        if self.hands:
            if released_at is None:
                self.hands = self._hands()
            else:
                if self.cfg.anatomical:
                    self.hands.forecasts.clear()
                for c in self.active.values():
                    self.hands.tips[c.finger].pin(c.x, c.y)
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
                # A second tap in a roll can be close to the previous head on
                # screen. Distinct landings AND a fresh beat separate the two.
                old = tr.last
                if (
                    self.hands
                    and self.cfg.anticipate
                    and tr.fired
                    and old.kind == o.kind == TAP
                    and o.eta > 0.055
                    and o.eta - old.eta + (now - tr.t) > 0.065
                    and distance(o.landing_x, o.landing_y, old.landing_x, old.landing_y) > 0.055
                ):
                    continue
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
        if self.cfg.timing_history or (self.hands and self.cfg.anticipate):
            for tr in self.tracks:
                o = tr.last
                if (
                    tr.t == now
                    and not tr.fired
                    and (o.kind == TAP or (self.cfg.smooth_landings and o.kind == FLICK))
                    and o.score >= 0.56
                    and 0.05 < o.eta < 0.28
                ):
                    tr.beats = (*tr.beats[-14:], (now, now + o.eta))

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

    def _early_stroke(self, tr, now, lead):
        """Allow extra approach time only with evidence from a moving track."""
        o = tr.last
        if not self.cfg.timing_history or tr.same_kind < 5 or o.eta > lead + 0.036:
            return False
        if o.kind == TAP:
            # A line turn can push ETA a frame back across the threshold.
            return (
                o.eta <= lead + 0.017
                and o.ready >= 0.53
                and tr.score_mean >= 0.56
                and sum(0.024 <= now - seen <= 0.17 and -0.025 < due - now < lead for seen, due in tr.beats)
                >= 2
            )
        if not -2.25 < tr.eta_rate < -0.35:
            return False
        if o.kind == DRAG:
            # The head can leave the viewport before the next usable frame.
            outside = not (0.065 <= o.x <= 0.935 and 0.12 <= o.y <= 0.88)
            return outside and math.hypot(tr.vx, tr.vy / ASPECT) >= 0.25
        if o.kind != FLICK or tr.same_kind < 6 or tr.score_mean < 0.72:
            return False
        # A sweep needs several moves after DOWN. Begin a confident, isolated
        # flick sooner. Preserve the common timing of a chord or a hold head.
        if any(
            now - seen < 0.12 and distance(x, y, o.landing_x, o.landing_y) < 0.08
            for seen, _, x, y in self.approaches
        ):
            return False
        return not any(
            r is not tr
            and r.t == now
            and r.last.kind != SUSTAIN
            and -0.06 < r.last.eta < 0.20
            and r.last.score > 0.51
            for r in self.tracks
        )

    def _select(self, now):
        partners = []
        for tr in sorted(self.tracks, key=lambda tr: tr.last.score, reverse=True):
            o = tr.last
            if not tr.fired and tr.landing is not None:
                # A confirmed head can disappear behind a flash before the
                # pad has descended. Keep one short, non-renewable deadline.
                deadline, x, y = tr.landing
                if now <= deadline and not any(distance(x, y, u, v) < 0.047 for _, u, v in self.recent):
                    yield tr, x, y
                continue
            if tr.fired or tr.t != now or o.score < self.cfg.threshold:
                continue
            if not -0.115 <= o.eta <= 0.18:
                continue
            if self.hands and self.cfg.anatomical and not self.hands.anticipated(tr, now):
                continue
            if self.hands and self.cfg.anticipate and o.kind in (FLICK, DRAG):
                # Some lateral jumps momentarily collapse the predicted ETA.
                # Wait while the head is still far from the predicted line.
                gap = (o.y - o.landing_y) * math.cos(o.angle) / ASPECT - (o.x - o.landing_x) * math.sin(
                    o.angle
                )
                if abs(gap) > 0.109:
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
                if (
                    o.eta > lead
                    and not (o.ready > 0.76 and o.eta < lead + 0.03)
                    and not self._early_stroke(tr, now, lead)
                ):
                    continue
                if o.eta > 0.02 and o.ready < self.cfg.readiness and o.kind not in (DRAG, FLICK):
                    continue
            x, y = self._land(o)
            if any(
                distance(x, y, u, v) < 0.047 and now - t < self.cfg.refractory for t, u, v in self.recent
            ):
                continue
            yield tr, x, y
            if (
                self.hands
                and self.cfg.anticipate
                and tr.fired
                and (o.kind == TAP or (self.cfg.smooth_landings and o.kind == FLICK))
                and 0 < o.eta < 0.075
                and tr.score_mean > 0.64
                and tr.hits >= 4
            ):
                partners.append((tr, x, y))
        if partners:
            yield from self._opposed_pairs(now, partners)

    def _converging(self, anchor, other):
        """A pair moving toward a common line can share its clearer timing estimate.

        Project both velocities onto the normal of the better timed target.
        Require opposite approaches, compatible speed, and a closing time
        consistent with the selected gesture. Parallel streams can be staggered.
        """
        a, b = anchor.last, other.last
        angle = a.angle - b.angle
        if a.kind != b.kind or math.cos(angle) > 0 or abs(math.sin(angle)) > 0.21:
            return False
        sn, cs = math.sin(a.angle), math.cos(a.angle)

        def normal(dx, dy):
            return dy * cs / ASPECT - dx * sn

        # A wider search is safe only if both final pad placements must
        # pass the one-frame travel check. Neither hand can jump to its cue.
        gap = 0.057 if self.cfg.smooth_landings else 0.041
        if abs(normal(b.landing_x - a.landing_x, b.landing_y - a.landing_y)) > gap:
            return False
        va, vb = normal(anchor.vx, anchor.vy), normal(other.vx, other.vy)
        if min(va, -vb) < 0.13 or abs(va + vb) > max(0.22, va * 0.52):
            return False
        closing = normal(b.x - a.x, b.y - a.y) / (va - vb)
        if not 0.003 < closing < 0.10 or abs(closing - a.eta) > 0.054:
            return False
        # A staggered pair can also approach from opposite sides. Require
        # independent earlier frames to have predicted this very beat.
        minimum_age = 0.010 if a.kind == FLICK else 0.04
        return (
            sum(
                minimum_age <= anchor.t - seen <= 0.20 and abs(due - anchor.t - a.eta) < 0.046
                for seen, due in other.beats
            )
            >= 2
        )

    def _opposed_pairs(self, now, partners):
        for tr in self.tracks:
            o = tr.last
            horizon, slack = (0.211, 0.158) if self.cfg.smooth_landings else (0.166, 0.119)
            if self.cfg.smooth_landings and o.kind == FLICK:
                horizon, slack = 0.155, 0.078
            elif o.kind != TAP:
                continue
            if (
                tr.t != now
                or tr.fired
                or (self.cfg.anatomical and (not self.hands.anticipated(tr, now) or tr.landing is not None))
                or not 0.049 < o.eta < horizon
                or tr.same_kind < 5
                or o.score < max(self.cfg.threshold, 0.67)
                or tr.score_mean < 0.68
            ):
                continue
            x, y = self._land(o)
            if any(distance(x, y, u, v) < 0.065 for _, u, v in self.recent):
                continue
            for anchor, u, v in partners:
                if distance(x, y, u, v) < 0.10 or o.eta > anchor.last.eta + slack:
                    continue
                if self._converging(anchor, tr):
                    tr.paired = self.cfg.smooth_landings
                    yield tr, x, y
                    break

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
        if len(support) >= 5:
            return True
        # Strong evidence on the way in can survive a timing correction on
        # the last frame. Nearby notes still need at least three close votes.
        if self.cfg.timing_history and o.kind in (HOLD, FLICK) and len(support) >= 3:
            wider = {
                seen
                for seen, when, u, v in self.approaches
                if abs(now + o.eta - when) < 0.092 and distance(x, y, u, v) < 0.068
            }
            return len(wider) >= 7
        return False

    @staticmethod
    def _flick_endpoint(x, y, angle, length):
        dx = length * math.sin(angle)
        dy = -length * ASPECT * math.cos(angle)
        if not (0.065 < x + dx < 0.935 and 0.12 < y + dy < 0.88) or (x + dx < 0.093 and y + dy < 0.16):
            dx, dy = -dx, -dy
        return constrain(x + dx, y + dy)

    def _handoff(self, c, x, y, now):
        # A first pass across the middle is fine. Pass the chain to the
        # other hand when the next approaching cue needs this hand back.
        if not self.hands or self.cfg.fingers < 2:
            return False
        f = c.finger
        if any(
            not math.isfinite(posture(f, x, y, g, a.x, a.y, self.cfg.width_mm))
            for g, a in self.active.items()
            if f != g and a.until > now + 0.05
        ):
            return True
        direction = 1 if f % 2 else -1
        if (x - 0.5) * direction > -0.018:
            return False
        return any(
            r.t == now
            and not r.fired
            and r.last.kind not in (DRAG, SUSTAIN)
            and r.last.score > 0.36
            and -0.06 < r.last.eta < 0.29
            and (r.last.landing_x - x) * direction > 0.11
            for r in self.tracks
        )

    def _preview(self, now):
        candidates = []
        for track in self.tracks:
            o = track.last
            if track.landing is not None:
                deadline, x, y = track.landing
                if not track.fired and now <= deadline:
                    candidates.append((-0.12, x, y, o.kind))
                continue
            if (
                track.fired
                or track.t != now
                or o.kind == SUSTAIN
                or not -0.11 <= o.eta <= 0.31
                or o.score < 0.30
                or (track.hits == 1 and o.score < 0.56)
            ):
                continue
            # Aim the free fingertip at the forecast landing. Chasing a fast
            # head toward the line leaves the pad short of the eventual tap.
            x, y = constrain(o.landing_x, o.landing_y, o.angle) if self.cfg.anticipate else self._land(o)
            if o.kind == DRAG and any(
                c.kind == DRAG
                and not c.handed_off
                and distance(x, y, c.x, c.y) < self.cfg.drag_range
                and not self._handoff(c, x, y, now)
                for c in self.active.values()
            ):
                continue
            candidates.append((o.eta, x, y, o.kind))
        return sorted(candidates)[: self.cfg.fingers]

    def _extend_drag(self, c, tr, now, x, y):
        c.tx, c.ty = x, y
        c.until = now + self.cfg.drag_gap
        tr.fired = True
        tr.finger = c.finger
        self.recent.append((now, x, y))
        self.debug.append((DRAG, c.finger, x, y, tr.last.eta, tr.last.score))

    def _begin(self, tr, x, y, now, events):
        o = tr.last
        kind = HOLD if o.kind == SUSTAIN else o.kind
        sweep = None
        angle, tail = o.angle, o.tail
        aim = x, y
        pass_from = None
        if self.cfg.merge_flicks and o.kind != SUSTAIN and self._overlap(now, o, x, y):
            # A single fingertip presses the hold, strokes normal to the
            # line, then glides back to follow the moving sustain.
            if self.hands and any(
                now - c.start < 0.215
                and abs(now + o.eta - c.combined_eta) < 0.075
                and distance(x, y, c.ox, c.oy) < 0.068
                for c in self.active.values()
            ):
                tr.fired = True
                return
            kind = HOLD
            tail = max(0.16, tail)
            u, v = self._flick_endpoint(x, y, angle, 0.080)
            sweep = u - x, v - y
        if kind == DRAG:
            if not self._valid_drag(tr, x, y):
                return
            if self.hands:
                # A planted hold can collect a drag that passes under the pad.
                for c in self.active.values():
                    if (
                        c.kind == HOLD
                        and c.start < now
                        and c.until > now + 0.035
                        and separation(x, y, c.x, c.y, self.cfg.width_mm) < 12
                    ):
                        tr.fired = True
                        tr.finger = c.finger
                        self.recent.append((now, x, y))
                        self.debug.append((kind, c.finger, x, y, o.eta, o.score))
                        return
            near = [
                c
                for c in self.active.values()
                if c.kind == DRAG
                and not c.handed_off
                and now > c.until - self.cfg.drag_gap + 0.012
                and distance(x, y, c.x, c.y) < self.cfg.drag_range
            ]
            if near:
                c = min(near, key=lambda c: distance(c.x, c.y, x, y))
                if self._handoff(c, x, y, now):
                    pass_from = c
                else:
                    self._extend_drag(c, tr, now, x, y)
                    return
        free = [k for k in range(self.cfg.fingers) if k not in self.active]
        duration = self.cfg.tap_duration
        if self.hands:
            strike = self.hands.choose(
                now, x, y, angle, kind, free, self.active, self.lifted, self.cfg.reach_limit, constrain
            )
            if not strike:
                if pass_from:
                    self._extend_drag(pass_from, tr, now, x, y)
                elif self.cfg.anatomical and tr.landing is None:
                    tr.landing = now + clip(o.eta + 0.032, 0.022, 0.074), x, y
                return
            if pass_from:
                pass_from.handed_off = True
                pass_from.until = min(pass_from.until, max(now + 0.023, pass_from.start + 0.053))
            finger, x, y = strike
            duration = self.hands.dwell(finger, x, duration)
            if sweep:
                u, v = self._flick_endpoint(x, y, angle, 0.080)
                sweep = u - x, v - y
        else:
            free = [k for k in free if self._reachable(k, x, y, now)]
            if not free:
                return
            finger = min(free, key=lambda k: self._reach(k, x, y, now))
        tx, ty = x, y
        if kind == FLICK:
            tx, ty = self._flick_endpoint(x, y, angle, self.cfg.flick_distance)
            duration = self.cfg.flick_duration + 0.032
        elif kind == HOLD:
            duration = clip(tail + 0.015, 0.12, 0.31)
        elif kind == DRAG:
            duration = self.cfg.drag_gap
        c = Contact(finger, kind, x, y, now, now + duration, tx, ty, x, y, sweep=sweep)
        if sweep:
            c.combined_eta = now + o.eta
        self.active[finger] = c
        self.recent.append((now, *aim))
        self.debug.append((kind, finger, x, y, o.eta, o.score))
        tr.fired = True
        tr.finger = finger
        events.append(Touch(Phase.DOWN, finger, x, y))

    def _leave_slide(self, c, now):
        """Free the hand for a nearby strike unless another drag needs the pad."""
        if c.handed_off or now < c.until - self.cfg.drag_gap + 0.091:
            return False
        strike = False
        for tr in self.tracks:
            o = tr.last
            if tr.t != now or tr.fired or o.kind == SUSTAIN or not -0.08 < o.eta < 0.158 or o.score < 0.32:
                continue
            x, y = constrain(o.landing_x, o.landing_y, o.angle)
            gap = separation(x, y, c.x, c.y, self.cfg.width_mm)
            if o.kind == DRAG:
                if gap < 47:
                    return False
            elif gap < 65 and o.eta < 0.135:
                strike = True
        return strike

    def _advance(self, now, dt, events):
        for f, c in list(self.active.items()):
            if now <= c.start:
                continue
            if self.hands and self.cfg.anticipate and c.kind == DRAG and self._leave_slide(c, now):
                c.until = now
            if now >= c.until and (c.kind != FLICK or c.moves >= 2 or now - c.start > 0.2):
                events.append(Touch(Phase.UP, f, c.x, c.y))
                self.lifted[f] = now, c.x, c.y
                if self.hands:
                    self.hands.tips[f].pin(c.x, c.y)
                del self.active[f]
                continue
            if c.kind == TAP:
                continue
            if c.kind == FLICK:
                a = min(1.0, (now - c.start) / self.cfg.flick_duration)
                if c.moves == 0:
                    a = min(a, 0.43)
                a = a * a * (3 - 2 * a)
                dx, dy = c.tx - c.ox, c.ty - c.oy
                nx, ny = c.ox + a * dx, c.oy + a * dy
                if self.hands:
                    # A shallow arc from the metacarpal joint of either hand.
                    bend = (1 if f % 2 else -1) * 0.35 * a * (1 - a)
                    nx, ny = constrain(nx - bend * dy / ASPECT, ny + bend * dx * ASPECT)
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
                smooth = 0.030 if self.hands and c.kind == HOLD and not c.sweep else 0.013
                a = min(1 - math.exp(-dt / smooth), rate * dt / max(1e-5, d))
                nx, ny = c.x + (tx - c.x) * a, c.y + (ty - c.y) * a
            if self.hands:
                nx, ny = constrain(nx, ny)
                # A late first flick frame must not dump the remaining stroke
                # into a second frame just a millisecond later.
                speed = min(3.6, 850 / self.cfg.width_mm)
                step = min(1, speed * dt / max(1e-6, distance(c.x, c.y, nx, ny)))
                nx, ny = c.x + (nx - c.x) * step, c.y + (ny - c.y) * step
                nx, ny = limit_move(f, c.x, c.y, nx, ny, self.active, self.cfg.width_mm)
                if nx < 0.093 and ny < 0.16:
                    continue
            deadband = 0.0032 if self.hands and c.kind == HOLD and not c.sweep else 0.0018
            if distance(c.x, c.y, nx, ny) > deadband:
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
        if self.hands:
            self.hands.prepare(ts, dt, self._preview(ts), self.active, self.lifted)
            if self.cfg.anatomical:
                self.hands.actuate(events)
        for tr, x, y in self._select(ts):
            self._begin(tr, x, y, ts, events)
        if (
            self.hands
            and self.cfg.linked_fingers
            and not self.cfg.anatomical
            and any(e.phase == Phase.DOWN for e in events)
        ):
            self.hands.settle(ts, self.active)
        return events
