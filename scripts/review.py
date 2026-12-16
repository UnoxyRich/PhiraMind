"""Prepare local contact sheets for visual double-checking of Phira results."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from phiramind.replay import font

from .results import digest, load
from .scores import BOXES

ROW = 86
WIDTH = 1056
INK = "#101821"
MUTED = "#b8c5cd"


def sheets(root, report, output, per_sheet=13, *, blind=False, reviewed=()):
    """Show unscaled Android pixels next to independently computed numbers."""
    done = {r["id"]: r["screenshot_sha256"] for r in reviewed}
    entries = [
        r
        for r in report["charts"]
        if "screenshot_sha256" in r and done.get(r["id"]) != r["screenshot_sha256"]
    ]
    width = 904 if blind else WIDTH
    output.mkdir(exist_ok=True, parents=True)
    for page, idx in enumerate(range(0, len(entries), per_sheet), 1):
        group = entries[idx : idx + per_sheet]
        sheet = Image.new("RGB", (width, 50 + ROW * len(group)), INK)
        draw = ImageDraw.Draw(sheet)
        titles = [
            (16, "ID"),
            (91, "Phira score and timing"),
            (392, "Perfect"),
            (463, "Good"),
            (530, "Bad"),
            (599, "Miss"),
            (674, "Max combo"),
        ]
        if not blind:
            titles.append((903, "Status"))
        for x, title in titles:
            draw.text((x, 13), title, font=font(15, "medium"), fill=MUTED)
        for i, row in enumerate(group):
            top = 43 + i * ROW
            path = root / str(row["id"]) / "result.png"
            if digest(path) != row["screenshot_sha256"]:
                raise ValueError(f"Screenshot changed for {row['id']}")
            with Image.open(path) as source:
                image = source.convert("RGB")
            draw.line((12, top - 2, width - 10, top - 2), fill="#3c4852")
            draw.text((14, top + 25), str(row["id"]), font=font(16, "mono"), fill="white")
            sheet.paste(image.crop((395, 100, 690, 182)), (87, top))
            sheet.paste(image.crop((690, 271, 912, 298)), (669, top + 7))
            for j, box in enumerate(BOXES[1:]):
                sheet.paste(image.crop(box), (392 + 68 * j, top + 9))
            if blind:
                continue
            if not row.get("game"):
                draw.text((902, top + 23), "CHECK", font=font(16, "mono"), fill="#ff9d75")
                continue
            score = row["game"]
            for j, k in enumerate(("perfect", "good", "bad", "miss")):
                draw.text((405 + 68 * j, top + 42), str(score[k]), font=font(15, "mono"), fill="#81edd2")
            draw.text(
                (707, top + 42),
                f"{score['max_combo']} / {score['notes']}",
                font=font(15, "mono"),
                fill="#81edd2",
            )
            draw.text((903, top + 9), f"{score['score']:07}", font=font(16, "mono"), fill="#81edd2")
            draw.text(
                (903, top + 32), f"{score['accuracy_pct']:.2f}%", font=font(16, "mono"), fill="#81edd2"
            )
            draw.text((903, top + 55), row["source"], font=font(12, "mono"), fill=MUTED)
        name = "blind" if blind else "review"
        sheet.save(output / f"{name}-{page:02}.png")
    return len(entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--blind", action="store_true", help="Show only the original pixels and chart ID")
    p.add_argument("--omit", type=Path, help="Exclude previously transcribed, unchanged screenshots")
    a = p.parse_args()
    total = sheets(
        a.directory, load(a.report), a.output, blind=a.blind, reviewed=load(a.omit) if a.omit else []
    )
    print(total, "result screens")
