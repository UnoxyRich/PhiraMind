"""Read offline 960×540 result captures and cross-check the displayed judgments.

Read-only, after play. Score and all four judgment counts are read separately.
The combo inferred from the published scoring formula is checked against the
note count. Uncertain results are rejected for review instead of being imputed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from phiramind.motion import manifest

FIELDS = ("score", "perfect", "good", "bad", "miss")
BOXES = (
    (398, 102, 690, 151),
    (493, 274, 551, 296),
    (488, 307, 548, 329),
    (480, 340, 540, 362),
    (474, 373, 532, 395),
)


def values(score, perfect, good, bad, miss, expected=None):
    """Apply the same rounding as prpr/src/judge.rs. Require consistency."""
    notes = perfect + good + bad + miss
    if not notes or min(score, perfect, good, bad, miss) < 0 or score > 1_000_000:
        raise ValueError("Invalid totals")
    if expected is not None and notes != expected:
        raise ValueError(f"Read {notes} judgments but expected {expected}")
    return _game(score, perfect, good, bad, miss, notes)


def transcribed(row, expected=None):
    """Preserve all four counters even if the game's displayed total differs.

    This exceptional path is manual only. The printed denominator must agree
    with the manifest, combo, accuracy and score on the same screen.
    """
    raw = [row[k] for k in FIELDS]
    if "displayed_notes" not in row:
        return values(*raw)
    notes = row["displayed_notes"]
    if (
        type(notes) is not int
        or notes != expected
        or notes <= 0
        or sum(raw[1:]) == notes
        or min(raw) < 0
        or raw[1] + raw[2] > notes
        or raw[0] > 1_000_000
    ):
        raise ValueError("Invalid displayed note total")
    game = _game(*raw, notes)
    if (
        game["max_combo"] != row["max_combo"]
        or type(row["accuracy_bp"]) is not int
        or abs(game["accuracy_pct"] * 100 - row["accuracy_bp"]) > 0.501
    ):
        raise ValueError("Displayed accuracy or combo disagrees with the chart total")
    return game


def _game(score, perfect, good, bad, miss, notes):
    acc = (perfect + 0.65 * good) / notes
    combo = round((score - 900_000 * acc) * notes / 100_000)
    check = math.floor(0.5 + 1_000_000 * (0.9 * acc + 0.1 * combo / notes))
    if not 0 <= combo <= perfect + good or abs(check - score) > 1 or (bad + miss == 0 and combo != notes):
        raise ValueError("Score, combo and judgments disagree")
    return dict(
        score=score,
        accuracy_pct=round(100 * acc, 5),
        perfect=perfect,
        good=good,
        bad=bad,
        miss=miss,
        notes=notes,
        max_combo=combo,
    )


def crop_features(image, box, threshold=202):
    """Separate monospace digits and measure stroke density in a spatial grid."""
    x0, y0, x1, y1 = box
    gray = image[y0:y1, x0:x1]
    columns = (gray > threshold).any(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, columns, False].astype(np.int16)))
    features = []
    for left, right in edges.reshape(-1, 2):
        if right - left < 3:
            continue
        digit = gray[:, left:right]
        present = np.flatnonzero((digit > threshold).any(axis=1))
        if len(present) < 9:
            continue
        digit = digit[present[0] : present[-1] + 1]
        width = 10
        height = 14
        pixels = np.asarray(
            Image.fromarray(digit).resize((width, height), Image.Resampling.BILINEAR), dtype="f"
        )
        pixels = np.clip((pixels - 130) / 110, 0, 1)
        features.append(np.r_[pixels.ravel(), 4 * digit.shape[1] / digit.shape[0], 1.0])
    if not features:
        raise ValueError(f"No digits in {box}")
    return np.asarray(features, dtype="f")


def grayscale(path):
    with Image.open(path) as source:
        if source.size != (960, 540):
            raise ValueError("Expected the 960×540 Android capture")
        return np.min(np.asarray(source.convert("RGB")), axis=2)


def calibrate(examples, output):
    """Fit a regularized linear readout from manually transcribed validation screens."""
    inputs = [[], []]
    labels = [[], []]
    for path, actual in examples:
        gray = grayscale(path)
        for i, box in enumerate(BOXES):
            text = str(actual[i]).zfill(7 if i == 0 else 1)
            group = min(i, 1)
            for threshold in (171, 186, 196, 202, 209, 218, 225, 231):
                try:
                    digits = crop_features(gray, box, threshold)
                except ValueError:
                    continue
                if len(text) != len(digits):
                    continue
                inputs[group].extend(digits)
                labels[group].extend(int(ch) for ch in text)
    weights = []
    for x, y in zip(inputs, labels, strict=True):
        x = np.asarray(x, dtype=np.float64)
        if len(set(y)) != 10:
            raise ValueError("Calibration examples must cover every digit")
        coef = np.linalg.solve(x.T @ x + 0.3 * np.eye(x.shape[1]), x.T @ np.eye(10)[y])
        weights.append(coef)
    np.savez(output, reader=np.array(weights, dtype="f"))


def digits(gray, w, threshold):
    result = []
    for i, box in enumerate(BOXES):
        x = crop_features(gray, box, threshold)
        y = x @ w[min(1, i)]
        if (i == 0 and len(y) != 7) or (i and len(y) > 4):
            raise ValueError("Invalid field width")
        result.append(int("".join(map(str, np.argmax(y, axis=1)))))
    return tuple(result)


def read(path, weights, expected=None):
    gray = grayscale(path)
    evidence = Counter()
    for threshold in (202, 186, 214, 195, 225):
        try:
            raw = digits(gray, weights, threshold)
            values(*raw, expected=expected)
            evidence[raw] += 1
        except ValueError:
            continue
    if not evidence or evidence.most_common(1)[0][1] < 2 or len(evidence) > 1:
        raise ValueError(f"Review {path}, no unique consistent result")
    return values(*evidence.most_common(1)[0][0], expected=expected)


def collect(root, table, weights):
    result = []
    for p in sorted(root.glob("*/trial.json"), key=lambda a: int(a.parent.name)):
        r = json.loads(p.read_text())
        chart = table[r["id"]]
        row = {"id": r["id"], "status": r["status"], "expected": chart["notes"]}
        if r["status"] == "recorded":
            try:
                row.update(read(p.with_name("result.png"), weights, chart["notes"]))
            except ValueError:
                row["status"] = "review"
        result.append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/manifest.jsonl"))
    parser.add_argument("--weights", type=Path, default=Path("experiments/reader.npz"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with np.load(args.weights, allow_pickle=False) as data:
        table = {r["id"]: r for r in manifest(args.manifest)}
        report = collect(args.directory, table, data["reader"])
    for row in report:
        print(row)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
