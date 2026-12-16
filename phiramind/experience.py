"""Offline alignment and supervision for real Android screen recordings.

Only the capture session clock and high-confidence pre-contact observations are
used to estimate a single shift. The teacher labels come from chart motion.
These operations are deliberately separate from live inference.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import audit
from . import motion as m
from .spec import ASPECT, FLICK, HEIGHT, HISTORY, HOLD, SUSTAIN, TAP, WIDTH
from .windows import MAX_NOTES, TARGET_SHAPE


def recorded_motion(root, key, inset=0):
    """Regenerate labels at an observed aspect ratio, leaving the locked cache intact.

    The visual model still sees the whole screen. Recompute the teacher's line
    rotations at the inner aspect before mapping x coordinates to the full width.
    """
    path = root / "motion" / f"{key}.npy"
    if not inset:
        return np.load(path, mmap_mode="r")
    if not isinstance(inset, int) or not 0 < inset <= 278:
        raise ValueError("Invalid inset in 960-pixel recording")
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["id"] != key or meta.get("split") == "test":
        raise ValueError("Unexpected chart identity")
    package = root / "packages" / f"{key}.pez"
    raw = m.read_chart(package)
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("Chart digest mismatch")
    modern, _ = m.package_info(package)
    teacher = Path(
        os.environ.get("PHIRAMIND_TEACHER", "build/phira/target/release/examples/phiramind_motion")
    )
    data = m.teacher_labels(teacher, raw, modern, (960 - 2 * inset) / 540)
    if int(m.label_frame(data).sum()) != meta["notes"]:
        raise ValueError("Projected teacher changed the note count")
    for column in (m.X, m.TX, m.HX):
        data[:, column] = (inset + (960 - 2 * inset) * data[:, column]) / 960
    return data


def refine(motion, observed, rough):
    """Project small pre-contact residuals onto the local note velocity."""
    ticks = np.ascontiguousarray(motion[:, m.FRAME], dtype=np.int32)
    rows = observed[(observed[:, 10] > 0.72) & (observed[:, 4] < 0.31)]
    times = []
    for t, x, y, k, eta, *_ in rows[:: max(1, len(rows) // 3000)]:
        center = round((t + rough) * m.FPS)
        lo, hi = ticks.searchsorted((center - 6, center + 7))
        area = motion[lo:hi]
        area = area[
            (area[:, m.KIND] == k) & (area[:, m.FAKE] == 0) & (np.abs(area[:, m.ETA] - eta) < 0.125)
        ]
        if not len(area):
            continue
        dist = np.hypot(x - area[:, m.X], (y - area[:, m.Y]) / ASPECT)
        j = dist.argmin()
        if dist[j] > 0.010:
            continue
        tip = area[j]
        neighborhood = area[area[:, m.UID] == tip[m.UID]]
        if len(neighborhood) < 4:
            continue
        a, b = neighborhood[0], neighborhood[-1]
        velocity = (b[[m.X, m.Y]] - a[[m.X, m.Y]]) / (b[m.FRAME] - a[m.FRAME])
        velocity[1] /= ASPECT
        if velocity @ velocity < 0.006**2:
            continue
        err = np.array([x - tip[m.X], (y - tip[m.Y]) / ASPECT])
        part = min(0.6, max(-0.6, float(err @ velocity / (velocity @ velocity))))
        times.append((float(tip[m.FRAME]) + part) / m.FPS - t)
    if not times:
        return None, 0, None
    median = float(np.median(times))
    mad = float(np.median(np.abs(np.asarray(times) - median)))
    return median, len(times), mad


def alignment(motion, trace):
    try:
        _, observed, _ = audit.read_trace(trace)
    except ValueError:
        return dict(usable=False, reason="No reliable observations")
    offset, strength = audit.align(motion, observed)
    # Some charts present a long introduction with the score and pause icon
    # hidden. In those cases the trace starts many seconds into the chart.
    if strength < 0.38:
        other, match = audit.align(motion, observed, span=30.0)
        if match > strength:
            offset, strength = other, match
    shift, n, mad = refine(motion, observed, offset)
    usable = n >= 80 and strength >= 0.38 and mad is not None and mad <= 0.008
    return dict(
        usable=usable,
        votes=n,
        agreement=round(strength, 5),
        rough_s=round(offset, 6),
        shift_s=round(shift, 7) if shift is not None else None,
        mad_ms=round(mad * 1000, 4) if mad is not None else None,
    )


def frame_times(trace):
    seen = []
    with Path(trace).open() as source:
        for line in source:
            row = json.loads(line)
            if "intents" in row and not row.get("cleanup"):
                seen.append((row["seq"], row["pts"]))
    if not seen:
        raise ValueError("Need a recorded session with --details")
    seq, pts = np.asarray(seen).T
    if np.any(np.diff(seq) <= 0) or np.any(np.diff(pts) <= 0):
        raise ValueError("Expected a strictly increasing frame sequence")
    return seq.astype(np.int32), pts - pts[0]


def sample_ends(motion, times, rng, count):
    """Select frames preceding real events plus a uniform sample for quiet passages."""
    h = motion[m.label_frame(motion)]
    t = h[:, m.FRAME].astype(float) / m.FPS + h[:, m.ETA]
    earliest = np.searchsorted(times, times - 0.12)
    valid = (times - times[earliest] >= 0.097) & (times >= 0) & (times <= t.max() + 0.3)
    available = np.flatnonzero(valid)
    if not len(available):
        raise ValueError("No complete observation windows")
    event_times = t[rng.permutation(len(t))[:count]]
    desired = event_times - rng.uniform(0.025, 0.165, size=len(event_times))
    near = np.minimum(times.searchsorted(desired), len(times) - 1)
    near = near[valid[near] & (np.abs(times[near] - desired) < 0.03)]
    chosen = np.unique(near, return_index=True)[1]
    selected = near[np.sort(chosen)[: count // 2]]
    other = np.setdiff1d(available, selected)
    extra = count - len(selected)
    if extra and not len(other):
        other = available
    return np.sort(np.r_[selected, rng.choice(other, size=extra, replace=len(other) < extra)])


def history_indices(times, ends):
    window = times[ends, None] + np.asarray(HISTORY)[None, :]
    right = np.minimum(times.searchsorted(window), ends[:, None])
    left = np.maximum(right - 1, 0)
    result = np.where(abs(times[left] - window) <= abs(times[right] - window), left, right)
    if np.any(times[ends, None] - times[result] > 0.126) or np.any(result > ends[:, None]):
        raise ValueError("Incomplete causal window")
    return result


def targets_at(motion, ticks, time):
    """Interpolate visible centers and leave ambiguous early hit effects unlabelled."""
    frame = round(time * m.FPS)
    first, start, stop, end = ticks.searchsorted([frame - 1, frame, frame + 1, frame + 2])
    fraction = time * m.FPS - frame
    adjacent = motion[stop:end] if fraction >= 0 else motion[first:start]
    side = {int(r[m.UID]): r for r in adjacent if r[m.KIND] >= 0}
    labels = []
    for row in motion[start:stop]:
        kind = int(row[m.KIND])
        if kind < 0 or row[m.FAKE] or row[m.ALPHA] < 0.22 or row[m.SCALE] < 0.30:
            continue
        uid = int(row[m.UID])
        eta = float(row[m.ETA]) - fraction / m.FPS
        tail = float(row[m.END]) - fraction / m.FPS
        x, y, angle, hx, hy = row[[m.X, m.Y, m.ANGLE, m.HX, m.HY]].astype(float)
        if kind == HOLD:
            if tail <= 0 or row[m.LENGTH] < 0:
                continue
            if eta <= 0:
                kind = SUSTAIN
                hx, hy = row[m.TX], row[m.TY]
        else:
            if eta < (-0.070 if kind == FLICK else -0.040):
                continue
            # Accepted taps vanish slightly early. A late flick can persist.
            # A -2 target excludes a small area from background supervision.
            if eta < (0.026 if kind == TAP else 0.010):
                kind = -2
        if uid in side:
            other = side[uid]
            dx, dy = other[m.X] - x, other[m.Y] - y
            if dx * dx + (dy / ASPECT) ** 2 < 0.12**2:
                x += dx * abs(fraction)
                y += dy * abs(fraction)
        if 0.008 < x < 0.992 and 0.006 < y < 0.994:
            labels.append((x, y, kind, eta, tail, hx, hy, angle, uid))
    labels.sort(key=lambda r: abs(r[3]) if r[2] != SUSTAIN else 0.025)
    out = np.zeros(TARGET_SHAPE, dtype=np.float32)
    out[:, 2] = -1
    if labels:
        out[: min(MAX_NOTES, len(labels))] = labels[:MAX_NOTES]
    return out


def extract(video, seq, output):
    """Decode exactly the selected scrcpy frame numbers and use the live BGR resampler."""
    import av

    positions = {}
    for row, indices in enumerate(seq):
        for col, index in enumerate(indices):
            positions.setdefault(int(index), []).append((row, col))
    scaler = av.video.reformatter.VideoReformatter()
    with av.open(str(video)) as stream:
        for i, raw in enumerate(stream.decode(video=0), 1):
            if i not in positions:
                continue
            if (raw.width, raw.height) != (960, 540):
                raise ValueError("Expected the training guest's 16:9 screen")
            small = scaler.reformat(
                av.VideoFrame.from_ndarray(raw.to_ndarray(format="bgr24"), format="bgr24"),
                width=WIDTH,
                height=HEIGHT,
                format="bgr24",
                interpolation="AREA",
            ).to_ndarray(format="bgr24")
            for row, col in positions.pop(i):
                output[row, :, :, col * 3 : col * 3 + 3] = small
            if not positions:
                return
    raise ValueError("Missing frames in recording")
