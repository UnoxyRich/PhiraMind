"""Check simultaneous fingertip forecasts against each other and against sent contacts.

All measurements are screen projections. The vertical clearance above the
display is unknown. The 6 mm counter is descriptive, not a contact collision.
"""

from collections import Counter
from itertools import combinations, groupby

from phiramind.android import Phase
from phiramind.hands import MAX_SPEED, inversion, separation, span

from .contact_log import AIR, CLEAR


def from_archive(packets, air):
    """Yield the pose after applying all packets associated with each video frame."""
    actions = iter(packets)
    event = next(actions, None)
    active = {}
    for tick, group in groupby(AIR.iter_unpack(air), key=lambda q: q[0]):
        while event is not None and event[0] <= tick:
            _, _, f, _, phase, x, y = event
            if phase == Phase.UP:
                del active[f]
            else:
                active[f] = x / 959, y / 539
            event = next(actions, None)
        hover = {}
        for _, bits in group:
            if bits == CLEAR:
                hover.clear()
            else:
                hover[bits >> 28] = ((bits >> 14 & 16383) / 16383, (bits & 16383) / 16383)
        yield tick, active.copy(), hover


def from_rehearsal(rows):
    """Use the same pixel rounding and 14-bit forecasts as the archive."""
    active = {}

    def quantize(value):
        return round(round(value, 6) * 16383) / 16383

    for row in rows:
        for p, f, x, y in row["events"]:
            if p == Phase.UP:
                del active[f]
            else:
                active[f] = round(x * 959) / 959, round(y * 539) / 539
        hover = {f: (quantize(x), quantize(y)) for f, x, y in row.get("hover", ())}
        yield round(row["pts"] * 1e6), active.copy(), hover


def measure(poses, width):
    counts = Counter(
        forecasts=0,
        steps=0,
        fast_steps=0,
        same_hand_pairs=0,
        opposite_hand_pairs=0,
        overspan=0,
        inverted=0,
        crossed=0,
        projected_within_6mm=0,
    )
    previous, last = {}, -1
    for tick, active, hover in poses:
        if tick < last or active.keys() & hover.keys():
            raise ValueError("Inconsistent contact and forecast times or finger IDs")
        counts["forecasts"] += len(hover)
        for f in previous.keys() & hover.keys():
            if tick == last:
                raise ValueError("Repeated timestamp for a moving finger")
            d = separation(*previous[f], *hover[f], width)
            counts["steps"] += 1
            counts["fast_steps"] += d * 1e6 > MAX_SPEED * (tick - last)
        previous, last = hover, tick
        if not hover:
            continue
        points = active | hover
        for f, g in combinations(points, 2):
            if f in active and g in active:
                continue
            x, y = points[f]
            u, v = points[g]
            d = separation(x, y, u, v, width)
            rev = inversion(f, x, g, u, width)
            counts["projected_within_6mm"] += d < 6
            if f % 2 == g % 2:
                counts["same_hand_pairs"] += 1
                counts["overspan"] += d > span(f, g)
                counts["inverted"] += rev > 10
            else:
                counts["opposite_hand_pairs"] += 1
                counts["crossed"] += rev > 14
    return dict(counts)


def combine(rows):
    total = Counter()
    for row in rows:
        total.update(row["poses"])
    return dict(total)
