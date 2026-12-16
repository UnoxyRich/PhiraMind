"""Procedural distractors for chart decorations, confined to offline synthesis."""

from __future__ import annotations

import math

import cv2
import numpy as np


def shape(image, rng, x, y, radius, color, form, thickness):
    # Draw generic radial patterns, rings and outlined glyphs. These are
    # background negatives and must never contribute to the note label set.
    if form == 0:
        rotation = rng.uniform(-0.5, 0.5)
        n = int(rng.integers(3, 6)) * 2
        for theta in np.arange(n) * (2 * math.pi / n) + rotation:
            c, s = math.cos(theta) * radius, math.sin(theta) * radius
            cv2.line(image, (x, y), (round(x + c), round(y + s)), color, thickness, cv2.LINE_AA)
            for offset in (0.4, 0.68):
                point = round(x + c * offset), round(y + s * offset)
                for sign in (-1, 1):
                    branch = (
                        round(point[0] + 0.19 * c + 0.19 * s * sign),
                        round(point[1] + 0.19 * s - 0.19 * c * sign),
                    )
                    cv2.line(image, point, branch, color, thickness, cv2.LINE_AA)
    elif form == 1:
        sides = int(rng.integers(3, 10))
        angle = rng.uniform(0, math.pi)
        vertices = [
            (round(x + radius * math.cos(t)), round(y + radius * math.sin(t)))
            for t in angle + np.arange(sides) * 2 * math.pi / sides
        ]
        cv2.polylines(image, [np.array(vertices, np.int32)], True, color, thickness, cv2.LINE_AA)
        cv2.circle(image, (x, y), round(radius * 0.6), color, thickness, cv2.LINE_AA)
    elif form == 2:
        text = "".join(
            rng.choice(list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ[]{}"), size=int(rng.integers(1, 6)))
        )
        cv2.putText(
            image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, radius / 25, color, thickness, cv2.LINE_AA
        )
    else:
        # Repeated narrow stage beams and major axis lines.
        phi = rng.uniform(0, math.pi)
        dx, dy = round(radius * math.cos(phi)), round(radius * math.sin(phi))
        for k in (-1, 0, 1):
            a, b = x + round(k * dy * 0.14), y - round(k * dx * 0.14)
            cv2.line(image, (a - dx, b - dy), (a + dx, b + dy), color, thickness, cv2.LINE_AA)


def decorate(background, rng):
    base = background.astype(np.uint8)
    height, width = base.shape[:2]
    palette = [
        [236, 224, 204],
        [244, 166, 47],
        [79, 215, 246],
        [246, 248, 250],
        [129, 100, 211],
        [55, 73, 254],
    ]
    for _ in range(int(rng.integers(1, 4))):
        form = int(rng.choice([0, 0, 1, 2, 2, 3]))
        count = int(rng.integers(2, 11)) if form == 0 else int(rng.integers(1, 4))
        color = palette[rng.integers(len(palette))]
        radius = width * rng.uniform(0.02, 0.12)
        thickness = int(rng.choice([1, 2, 3, 4, 5, 6]))
        opacity = rng.uniform(0.25, 0.94)
        canvas = base.copy()
        band = rng.choice([-1, 0, 1])
        for i in range(count):
            if band and count > 2:
                x = round(width * (i + rng.uniform(0.1, 0.9)) / count)
                y = round(height * (rng.uniform(0.02, 0.23) if band == 1 else rng.uniform(0.75, 1.04)))
            else:
                x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
            shape(canvas, rng, x, y, radius * rng.uniform(0.65, 1.4), color, form, thickness)
        base = cv2.addWeighted(canvas, opacity, base, 1 - opacity, 0)
    return base


def zoom(image, factor):
    """Resample about the playfield center, reflecting pixels beyond the image."""
    h, w = image.shape[:2]
    mat = np.array(
        [[factor, 0, (1 - factor) * (w - 1) / 2], [0, factor, (1 - factor) * (h - 1) / 2]], np.float32
    )
    return cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def optics(sequence, rng):
    """Apply related postprocessing to the three observations in a window.

    The central image stays in place. Displaced copies simulate light streaks
    while leaving the landing targets in the game's logical coordinate frame.
    """
    if rng.random() >= 0.52:
        return sequence
    h, w = sequence[0].shape[:2]
    drift = rng.uniform(-0.26, 0.26)
    blur = rng.uniform(0.012, 0.085) if rng.random() < 0.59 else 0.0
    split = rng.uniform(0.004, 0.029) if rng.random() < 0.42 else 0.0
    desaturation = rng.uniform(0.28, 0.93) if rng.random() < 0.24 else 0.0
    tint = None
    if rng.random() < 0.48:
        u = np.linspace(-1, 1, w, dtype="f")
        v = np.linspace(-1, 1, h, dtype="f")[:, None]
        weight = np.clip((u**2 + v**2) * rng.uniform(0.21, 0.55), 0, 0.82)[:, :, None]
        color = rng.choice([[2, 3, 6], [34, 15, 163], [12, 64, 214], [112, 50, 15], [0, 0, 18]]).astype("f")
        tint = weight, color
    exposure = rng.uniform(0.77, 1.06)
    noise = rng.uniform(1, 8) if rng.random() < 0.25 else 0.0
    output = []
    for idx, original in enumerate(sequence):
        gain = 1 + drift * (idx - 1)
        image = original
        if blur:
            # A sharply focused center plus a symmetric point spread.
            streak = (
                zoom(image, 1 - blur * gain).astype("f")
                + zoom(image, 1 + blur * gain)
                + zoom(image, 1 - 0.45 * blur * gain)
                + zoom(image, 1 + 0.45 * blur * gain)
            ) * 0.25
            image = cv2.addWeighted(image, 0.48, streak.astype("uint8"), 0.52, 0)
        if split:
            left = zoom(image, 1 - split * gain)
            right = zoom(image, 1 + split * gain)
            image = cv2.merge((left[:, :, 0], image[:, :, 1], right[:, :, 2]))
        if desaturation:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image = cv2.addWeighted(
                image, 1 - desaturation, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), desaturation, 0
            )
        image = image.astype("f") * exposure
        if tint is not None:
            weight, color = tint
            image = image * (1 - weight) + color * weight
        if noise:
            image += rng.standard_normal((h, w, 1), dtype="f") * noise
        output.append(np.clip(image, 0, 255).astype(np.uint8))
    return output


def contrast(sequence, rng):
    """Apply one coherent stage fade, color filter or bright halo across a window.

    Chart postprocessing can remove nearly all color cues from a note. Change
    contrast after the foreground and background have already been composited.
    """
    if rng.random() >= 0.36:
        return sequence
    h, w = sequence[0].shape[:2]
    saturation = rng.choice([0.0, 0.0, 0.12, 0.40, 0.88, 1.0])
    exposure = rng.uniform(0.48, 1.14)
    gamma = rng.uniform(0.83, 1.28)
    fade = rng.uniform(-0.08, 0.08)
    glow = rng.uniform(0.05, 0.36) if rng.random() < 0.35 else 0
    tint = rng.uniform(0.58, 1.12, size=3).astype("f") if rng.random() < 0.37 else np.ones(3, "f")
    shade = 1.0
    if rng.random() < 0.55:
        u = np.linspace(-1, 1, w, dtype="f")
        v = np.linspace(-1, 1, h, dtype="f")[:, None]
        shade = np.clip(1.2 - (u**2 + v**2) * rng.uniform(0.33, 0.69), 0.25, 1)[:, :, None]
    curve = (np.arange(256, dtype="f") / 255) ** gamma * 255
    result = []
    for i, image in enumerate(sequence):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        filtered = cv2.addWeighted(
            cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 1 - saturation, image, saturation, 0
        )
        out = cv2.LUT(filtered, curve)
        if glow:
            out += cv2.GaussianBlur(out, (9, 9), 1.9) * glow
        out *= tint * (exposure + fade * (i - 1)) * shade
        result.append(np.clip(out, 0, 255).astype("uint8"))
    return result
