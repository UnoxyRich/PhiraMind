"""Construct short, causal visual demonstrations using offline motion samples.

The pack is read from a local Phira checkout. Nothing is downloaded at inference.
No artwork or song files are included in checkpoints or published datasets.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import math
import multiprocessing
import time
from pathlib import Path

import cv2
import numpy as np

from . import motion as m
from .augment import contrast, decorate, optics
from .spec import HEIGHT, HOLD, SUSTAIN, WIDTH

SS = 2
W, H = WIDTH * SS, HEIGHT * SS
MAX_NOTES = 24
# x, y, class, seconds until arrival, remaining time, touchdown x/y, angle, id
LABELS = 9
IMAGE_SHAPE = (HEIGHT, WIDTH, 9)
TARGET_SHAPE = (MAX_NOTES, LABELS)
NOTE_WIDTH = 0.13175016


@functools.lru_cache(maxsize=2)
def load_pack(directory):
    """Pre-filter locally installed sprites for antialiasing at the observation scale."""
    pack = {}
    for hint in (False, True):
        for kind, name in enumerate(("click", "hold", "flick", "drag")):
            path = Path(directory) / (name + ("_mh" if hint else "") + ".png")
            rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.shape[2] != 4:
                raise FileNotFoundError(f"Need the default RGBA resource pack at {path}")
            h, w = rgba.shape[:2]
            width = NOTE_WIDTH * W * (1148 / 998 if hint else 1)
            rgba = rgba.astype(np.float32)
            rgba[:, :, 3] /= 255
            rgba[:, :, :3] *= rgba[:, :, 3:]
            parts = [rgba]
            if kind == HOLD:
                cap = 130 if hint else 50
                parts = [rgba[h - cap :], rgba[cap : h - cap], rgba[:cap]]
            for i, p in enumerate(parts):
                height = width * len(p) / w
                target = (int(round(width * 1.2)), max(3, int(round(height * 1.2))))
                pack[kind, hint, i] = (cv2.resize(p, target, interpolation=cv2.INTER_AREA), width, height)
    return pack


def stamp(dst, sprite, x, y, angle, scale, opacity, length=None):
    """Project a premultiplied visual example into its clipped pixel bounding box."""
    texture, w, h = sprite
    w *= scale
    if length is not None:
        h = length
    if not (0.3 < w < W * 6 and 0.2 < h < H * 80):
        return
    s, c = math.sin(angle), math.cos(angle)
    hw = (abs(c) * w + abs(s) * h) * 0.5 + 1
    hh = (abs(s) * w + abs(c) * h) * 0.5 + 1
    x0, y0 = max(0, int(x - hw)), max(0, int(y - hh))
    x1, y1 = min(W, int(x + hw + 1)), min(H, int(y + hh + 1))
    if x1 <= x0 or y1 <= y0:
        return
    th, tw = texture.shape[:2]
    ax, ay = c * w / tw, s * w / tw
    bx, by = -s * h / th, c * h / th
    matrix = np.array(
        [
            [ax, bx, x - x0 - 0.5 - ax * (tw - 1) / 2 - bx * (th - 1) / 2],
            [ay, by, y - y0 - 0.5 - ay * (tw - 1) / 2 - by * (th - 1) / 2],
        ]
    )
    fg = cv2.warpAffine(texture, matrix, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    bg = dst[y0:y1, x0:x1]
    # All four channels use the same opacity. Keep the destination float until downsampling.
    bg *= 1 - fg[:, :, 3:] * opacity
    bg += fg[:, :, :3] * opacity


def backdrop(rng):
    cells = rng.integers(2, 8)
    colors = rng.random((cells, 2 * cells, 3), dtype=np.float32) * rng.uniform(20, 95)
    colors += rng.uniform(0, 28, 3).astype("f")
    return np.clip(cv2.resize(colors, (W, H), interpolation=cv2.INTER_CUBIC), 0, 160)


def hud(image, progress, score, combo):
    white = (253, 253, 253)
    cv2.line(image, (0, 0), (int(W * progress), 0), (159, 159, 159), 4)
    for x in (10, 17):
        cv2.rectangle(image, (x, 10), (x + 3, 22), white, -1)
    cv2.putText(image, f"{score:07d}", (W - 86, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.56, white, 1)
    cv2.putText(image, "ARCHIVE", (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, white, 1)
    cv2.putText(image, "PM 15", (W - 42, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, white, 1)
    if combo:
        cv2.putText(image, str(combo), (W // 2 - 17, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 2)
        cv2.putText(image, "COMBO", (W // 2 - 14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.24, white, 1)


def line_segment(image, r, color):
    x, y = r[m.X] * W, r[m.Y] * H
    angle = r[m.ANGLE]
    half = min(r[m.LENGTH] * W, 10 * W)
    ax, ay = math.cos(angle) * half, math.sin(angle) * half
    if abs(x) > W * 12 or abs(y) > H * 12:
        return
    weight = max(0.2, min(float(r[m.SCALE]), 6))
    value = min(1.0, float(r[m.ALPHA]))
    col = tuple(40.0 + (z - 40.0) * value for z in color)
    cv2.line(
        image,
        (round((x - ax) * 16), round((y - ay) * 16)),
        (round((x + ax) * 16), round((y + ay) * 16)),
        col,
        max(1, round(1.65 * weight)),
        shift=4,
    )


def effect(image, x, y, age, uid):
    # Particles vary with elapsed time so the model sees both clear and obscured hit locations.
    k = 1.0 - age / 0.22
    if k <= 0:
        return
    size = round(1 + 3 * k)
    for i in range(5):
        a = uid * 1.8 + i * 1.257
        u = round(x + math.cos(a) * (12 + age * 120))
        v = round(y + math.sin(a) * (12 + age * 120))
        cv2.rectangle(
            image,
            (u - size, v - size),
            (u + size, v + size),
            (113 * k + 50, 199 * k + 45, 210 * k + 45),
            -1,
        )
    cv2.circle(
        image, (round(x), round(y)), round(7 + age * 90), (116 * k + 50, 212 * k + 35, 226 * k + 29), 2
    )


@functools.lru_cache(maxsize=2)
def load_flashes(directory):
    """Local effects atlas. A judged note must not become a new touch target."""
    path = Path(directory) / "hit_fx.png"
    texture = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if texture is None or texture.shape[2] != 4:
        raise FileNotFoundError(path)
    height, width = texture.shape[:2]
    atlas = (
        texture.reshape(7, height // 7, 8, width // 8, 4)
        .transpose(0, 2, 1, 3, 4)
        .reshape(56, height // 7, width // 8, 4)
    )
    atlas = atlas.astype("f")
    atlas[:, :, :, 3] /= 255.0
    atlas[:, :, :, :3] *= atlas[:, :, :, 3:]
    result = []
    for bgr in [(159, 236, 255), (255, 225, 180)]:
        colored = atlas.copy()
        colored[:, :, :, :3] *= np.array(bgr, dtype="f") / 255.0
        result.append([(tile, 0.18 * W, 0.18 * W) for tile in colored])
    return result


def flash_schedule(a):
    # An initial burst on each note, repeated on long holds. Positions come from
    # the moving line at emission time. A burst keeps its world position after that.
    arrival = m.label_frame(a)
    held = (a[:, m.KIND] == HOLD) & (a[:, m.FAKE] == 0) & (a[:, m.ETA] < -0.14) & (a[:, m.END] > 0.0)
    sustain = held & (np.abs(a[:, m.ETA] * m.FPS - np.rint(a[:, m.ETA] * m.FPS / 9) * 9) <= 0.5)
    burst = a[arrival | sustain]
    return np.ascontiguousarray(burst[:, [m.FRAME, m.TX, m.TY, m.UID]])


def flash_at(schedule, frame):
    times = schedule[:, 0]
    return schedule[times.searchsorted(frame - 30) : times.searchsorted(frame + 1)]


def game_fx(image, flashes, atlas, frame, scale):
    for birth, u, v, uid in flashes.tolist():
        age = (frame - birth) / 60.0
        if not 0 <= age < 0.5 or not (-0.3 < u < 1.3 and -0.4 < v < 1.4):
            continue
        x, y = u * W, v * H
        gold = int(uid) % 13 != 0
        color = (159, 236, 255) if gold else (255, 225, 180)
        alpha = 0.89 * (1.0 - age * 1.2 if age < 0.25 else 1.4 - 2.8 * age)
        tile = atlas[0 if gold else 1][min(55, int(age * 112))]
        stamp(image, tile, x, y, 0.0, scale, alpha, tile[2] * scale)
        for j in range(4):
            angle = uid * 2.3 + birth * 0.123 + j * 1.737
            # Scattered square particles, tinted and fading as they move.
            d = W * scale * min(0.24, 1.10 * age - 1.35 * age**2)
            radius = round(0.0092 * W * scale)
            px = round(x + math.cos(angle) * d)
            py = round(y + math.sin(angle) * d)
            patch = image[
                max(0, py - radius) : max(0, py + radius), max(0, px - radius) : max(0, px + radius)
            ]
            if patch.size:
                patch *= 1.0 - alpha
                patch += np.asarray(color, dtype="f") * alpha


def render(
    rows, pack, bg, style, frame, with_labels=True, flashes=None, fx_pack=None, *, playable_only=False
):
    image = bg.astype(np.uint8)
    line_color, note_scale, progress, score, combo, hit_cutoff, show_fx, mult = style
    hud(image, progress, score, combo)
    image = image.astype(np.float32)
    labels = np.zeros(TARGET_SHAPE, dtype=np.float32)
    labels[:, 2] = -1
    for row in rows:
        if row[m.KIND] < 0:
            line_segment(image, row, line_color)
    candidates = []
    effects = []
    for row in rows:
        if row[m.KIND] < 0 or row[m.ALPHA] < 0.05:
            continue
        _, uid, eta, end, kind, u, v, angle, tx, ty, length, scale, alpha, _, hint, fake, _, hx, hy, _ = (
            row.tolist()
        )
        kind = int(kind)
        hint = bool(hint) and mult
        x, y = u * W, v * H
        length = length * W
        scale = scale * note_scale
        if not (0.03 < scale < 5.0) or not (-6 * W < x < W * 7 and -6 * H < y < H * 7):
            continue
        active = kind == HOLD and eta <= 0
        if flashes is None and eta < 0 and show_fx and not fake and -1 < tx < 2 and -1 < ty < 2:
            age = (-eta) % 0.15 if active and end >= 0 else -eta
            if age < 0.2:
                effects.append((tx * W, ty * H, age, int(uid)))
        if kind == HOLD:
            if end <= 0 or length < 0:
                continue
        elif eta < hit_cutoff or (fake and eta < 0):
            continue
        elif eta < 0:
            alpha *= max(0.0, 1 + eta / 0.16)
        alpha = min(alpha, 1.0)
        if kind == HOLD:
            s, c = math.sin(angle), math.cos(angle)
            parts = [pack[kind, hint, j] for j in range(3)]
            stamp(image, parts[1], x + s * length * 0.5, y - c * length * 0.5, angle, scale, alpha, length)
            for part, dist in ((parts[0], -parts[0][2] * 0.5), (parts[2], length + parts[2][2] * 0.5)):
                if active and dist < 0:
                    continue
                stamp(image, part, x + s * dist, y - c * dist, angle, scale, alpha)
        else:
            stamp(image, pack[kind, hint, 0], x, y, angle, scale, alpha)
        # Earlier stages learn every visible note. During final fine-tuning
        # a decoy stays in the pixels but is no longer a positive action label.
        if playable_only and fake:
            continue
        if with_labels and 0.008 < u < 0.992 and 0.006 < v < 0.994 and alpha > 0.22 and scale > 0.3:
            # Active holds track the moving contact point, not the initial hit location.
            if active:
                kind = SUSTAIN
                hx, hy = tx, ty
            candidates.append([u, v, kind, eta, end, hx, hy, angle, uid])
    if with_labels:
        candidates.sort(key=lambda c: abs(c[3]) if c[2] != SUSTAIN else 0.025)
        for i, candidate in enumerate(candidates[:MAX_NOTES]):
            labels[i] = candidate
    for fx in effects:
        effect(image, *fx)
    if flashes is not None and show_fx:
        game_fx(image, flashes, fx_pack, frame, note_scale)
    out = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return np.clip(out, 0, 255).astype(np.uint8), labels


def window(rows, frames, tick):
    return rows[frames.searchsorted(tick) : frames.searchsorted(tick + 1)]


def example(
    a,
    frames,
    tick,
    rng,
    pack,
    schedule=None,
    fx_pack=None,
    decorations=False,
    shaders=False,
    fades=False,
    *,
    playable_only=False,
):
    bg = backdrop(rng)
    style = (
        rng.choice(
            [(255.0, 255.0, 255.0), (138.0, 224.0, 255.0), (255.0, 238.0, 189.0), (250.0, 250.0, 250.0)]
        ).tolist(),
        rng.uniform(0.91, 1.1),
        rng.random(),
        int(rng.integers(0, 999999)),
        int(rng.integers(4, 600)) if rng.random() < 0.68 else 0,
        rng.uniform(-0.15, -0.01),
        rng.random() < 0.6,
        rng.random() < 0.92,
    )
    if schedule is not None:
        # Dark stages and pale illustrations have different contrast after background dimming.
        if rng.random() < 0.68:
            bg = bg * rng.uniform(0.15, 0.76) + rng.uniform(0, 62)
        cutoff = rng.uniform(-0.035, 0.032) if rng.random() < 0.85 else rng.uniform(-0.135, -0.025)
        style = (*style[:5], cutoff, rng.random() < 0.9, style[-1])
    if decorations:
        if rng.random() < 0.62:
            bg = decorate(bg, rng)
        if rng.random() < 0.23:
            # Vary line colors independently from note appearance.
            accent = rng.choice([[245, 182, 70], [0, 0, 253], [249, 113, 190], [181, 251, 120]]).tolist()
            style = (accent, *style[1:])
    sequence = []
    lag1 = rng.choice([2, 3, 3, 3, 4])
    lag2 = rng.choice([5, 6, 6, 6, 7])
    for offset in (-lag2, -lag1, 0):
        image, labels = render(
            window(a, frames, tick + offset),
            pack,
            bg,
            style,
            tick + offset,
            offset == 0,
            None if schedule is None else flash_at(schedule, tick + offset),
            fx_pack,
            playable_only=playable_only,
        )
        sequence.append(image)
    if rng.random() < 0.7:
        # Model video chroma subsampling and display filtering.
        sigma = rng.uniform(0.15, 0.6)
        sequence = [cv2.GaussianBlur(im, (3, 3), sigma) for im in sequence]
    if shaders:
        sequence = optics(sequence, rng)
    if fades:
        sequence = contrast(sequence, rng)
    return np.concatenate(sequence, axis=-1), labels


def sample_ticks(a, count, rng, *, include_decoys=False):
    h = a[m.label_frame(a)]
    if not len(h):
        raise ValueError("no labels")
    # Balance rare gestures and ordinary dense patterns, with some empty frames.
    kinds = h[:, m.KIND].astype(int)
    weights = 1 / np.sqrt(np.bincount(kinds)[kinds])
    p = weights / weights.sum()
    anchors = h[rng.choice(len(h), size=count, p=p)]
    offsets = rng.uniform(-0.1, 0.30, size=count)
    offsets[: count // 2] = rng.uniform(0.0, 0.13, size=count // 2)
    times = anchors[:, m.FRAME] / 60 + anchors[:, m.ETA] - offsets
    n = max(1, count // 9)
    times[-n:] = rng.uniform(0, max(1, h[:, m.FRAME].max() / 60), size=n)
    ticks = np.rint(times * 60).astype(int)
    if include_decoys and count >= 8:
        # Mine real fake-note sequences from the training split. Keep all
        # near-contact anchors and uniformly sampled rests in their original slots.
        fake = a[(a[:, m.FAKE] != 0) & (a[:, m.KIND] >= 0)]
        life = np.where(fake[:, m.KIND] == HOLD, fake[:, m.END], fake[:, m.ETA])
        on_screen = (
            (life > 0)
            & (fake[:, m.ETA] <= 0.30)
            & (fake[:, m.ALPHA] > 0.22)
            & (fake[:, m.SCALE] > 0.30)
            & (fake[:, m.X] > 0.008)
            & (fake[:, m.X] < 0.992)
            & (fake[:, m.Y] > 0.006)
            & (fake[:, m.Y] < 0.994)
        )
        options = np.unique(fake[on_screen, m.FRAME].astype(int))
        size = min(count // 8, (len(options) + 8) // 9)
        if size:
            ticks[count - n - size : count - n] = rng.choice(options, size, replace=False)
    return ticks


def _worker(task):
    (
        chart,
        root,
        atlas,
        dest,
        start,
        count,
        total,
        seed,
        effects,
        decorations,
        shaders,
        fades,
        playable_only,
        split,
    ) = task
    cv2.setNumThreads(1)
    pack = load_pack(atlas)
    images = np.memmap(dest / "frames.u8", dtype="uint8", mode="r+", shape=(total, *IMAGE_SHAPE))
    targets = np.memmap(dest / "labels.f32", dtype="float32", mode="r+", shape=(total, *TARGET_SHAPE))
    ids = np.memmap(dest / "sources.i32", dtype="int32", mode="r+", shape=(total, 2))
    a = np.load(root / "motion" / f"{chart}.npy", mmap_mode="r")
    frames = np.ascontiguousarray(a[:, m.FRAME], dtype=np.int32)
    rng = np.random.default_rng(seed + chart * 1009)
    ticks = sample_ticks(a, count, rng, include_decoys=playable_only and split == "train")
    schedule = flash_schedule(a) if effects else None
    fx_pack = load_flashes(atlas) if effects else None
    for i, tick in enumerate(ticks, start=start):
        images[i], targets[i] = example(
            a,
            frames,
            tick,
            rng,
            pack,
            schedule,
            fx_pack,
            decorations,
            shaders,
            fades,
            playable_only=playable_only,
        )
        ids[i] = [chart, tick]
    return chart


def allocate(dest, total):
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "complete").unlink(missing_ok=True)
    for name, dtype, shape in (
        ("frames.u8", "uint8", IMAGE_SHAPE),
        ("labels.f32", "float32", TARGET_SHAPE),
        ("sources.i32", "int32", (2,)),
    ):
        with (dest / name).open("wb") as f:
            f.truncate(total * int(np.prod(shape)) * np.dtype(dtype).itemsize)


def make_data(
    root,
    atlas,
    path,
    dest,
    split,
    count,
    seed,
    workers,
    limit=None,
    effects=False,
    decorations=False,
    shaders=False,
    fades=False,
    playable_only=False,
):
    records = m.manifest(path, split)
    if limit:
        records = records[:limit]
    total = len(records) * count
    if total == 0:
        raise ValueError("empty split")
    dest = dest / split
    allocate(dest, total)
    tasks = [
        (
            r["id"],
            root,
            atlas,
            dest,
            i * count,
            count,
            total,
            seed,
            effects,
            decorations,
            shaders,
            fades,
            playable_only,
            split,
        )
        for i, r in enumerate(records)
    ]
    begin = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for done, _ in enumerate(pool.map(_worker, tasks), 1):
            if done % 20 == 0 or done == len(tasks):
                print(
                    split,
                    done,
                    len(tasks),
                    round(done * count / (time.monotonic() - begin), 1),
                    "examples/sec",
                    flush=True,
                )
    (dest / "complete").write_text(f"{total}\n")


def arrays(dest):
    total = int((dest / "complete").read_text())
    return (
        np.memmap(dest / "frames.u8", dtype="uint8", mode="r", shape=(total, *IMAGE_SHAPE)),
        np.memmap(dest / "labels.f32", dtype="float32", mode="r", shape=(total, *TARGET_SHAPE)),
        np.memmap(dest / "sources.i32", dtype="int32", mode="r", shape=(total, 2)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--atlas", type=Path, default=Path("build/phira/assets/respack"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--dest", type=Path)
    p.add_argument("--split", choices=("train", "val", "test"), default="train")
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=905)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--effects", action="store_true", help="Include gameplay hit flashes and repeated hold feedback"
    )
    p.add_argument(
        "--decorations", action="store_true", help="Overlay procedural stage art and color shifts"
    )
    p.add_argument(
        "--shaders", action="store_true", help="Vary radial blur, color separation, lighting and saturation"
    )
    p.add_argument(
        "--fades", action="store_true", help="Simulate monochrome passages, halos and stage fades"
    )
    p.add_argument(
        "--playable-only",
        action="store_true",
        help="Leave fake notes visible as negatives and sample extra decoy frames in training",
    )
    args = p.parse_args()
    make_data(
        args.root,
        args.atlas,
        args.manifest or args.root / "manifest.jsonl",
        args.dest or args.root / "samples",
        args.split,
        args.count,
        args.seed,
        args.workers,
        args.limit,
        args.effects,
        args.decorations,
        args.shaders,
        args.fades,
        args.playable_only,
    )
