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
