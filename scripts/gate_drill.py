"""Build original calibration songs for a bright or inset playfield."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import yaml
from PIL import Image

from phiramind.drill import BEAT, BPM, build, music, pattern


def timing(t):
    step = round(1000 * t / BEAT)
    return [step // 1000, step % 1000, 1000]


def constant(value):
    return [dict(start=value, end=value, startTime=timing(0), endTime=timing(60))]


def line(seq, *, pause=False):
    layer = dict(
        speedEvents=constant(6),
        alphaEvents=constant(0 if pause else 255),
        moveXEvents=constant(0),
        moveYEvents=constant(0 if pause else -210),
        rotateEvents=constant(0),
    )
    kinds = {"tap": 1, "hold": 2, "flick": 3, "drag": 4}
    notes = [
        dict(
            type=kinds[kind],
            startTime=timing(t),
            endTime=timing(t + length),
            positionX=(x - 0.5) * 1350,
            above=2 if below else 1,
            yOffset=0,
            alpha=255,
            size=1,
            speed=1,
            isFake=0,
            visibleTime=999,
        )
        for t, x, kind, length, below in seq
    ]
    return dict(
        Name="Hidden pause" if pause else "Landing",
        Texture="line.png",
        isCover=1,
        eventLayers=[layer],
        notes=notes,
        attachUI="pause" if pause else None,
    )


def daylight(path):
    seq = [note for note in pattern() if note[0] < 24]
    backdrop = line([])
    backdrop["Name"] = "Wash"
    backdrop["zOrder"] = -10

    backdrop["eventLayers"][0]["moveYEvents"] = constant(0)
    backdrop["extended"] = dict(
        scaleXEvents=constant(2), scaleYEvents=constant(250), colorEvents=constant([196, 202, 208])
    )
    raw = dict(
        META=dict(offset=0, RPEVersion=160),
        BPMList=[dict(bpm=BPM, startTime=timing(0))],
        judgeLineList=[backdrop, line(seq), line([], pause=True)],
    )
    info = dict(
        name="Daylight",
        level="PM 02",
        difficulty=6,
        charter="PhiraMind",
        composer="PhiraMind",
        illustrator="PhiraMind",
        chart="notes.json",
        music="pulse.wav",
        illustration="cover.png",
        format="rpe",
        backgroundDim=0.12,
        previewStart=2.0,
        previewEnd=15.0,
        intro="Low contrast progress bar and hidden pause icon.",
    )
    cover = io.BytesIO()
    Image.new("RGB", (960, 540), (220, 225, 235)).save(cover, format="PNG")
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("info.yml", yaml.safe_dump(info))
        z.writestr("notes.json", json.dumps(raw))
        z.writestr("pulse.wav", music(seq, 27))
        z.writestr("cover.png", cover.getvalue())
    return len(seq)


def inset(path):
    # Relay retains the same audio and note sequence at a different aspect ratio.
    with TemporaryDirectory() as temp:
        file = Path(temp) / "Relay.pez"
        n = build(file, "relay")
        with ZipFile(file) as src, ZipFile(path, "w", compression=ZIP_DEFLATED) as dest:
            for name in src.namelist():
                data = src.read(name)
                if name == "info.yml":
                    data = yaml.safe_dump(
                        dict(
                            yaml.safe_load(data), name="Inset Relay", aspectRatio=1.5, forceAspectRatio=True
                        )
                    )
                dest.writestr(name, data)
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("chart", choices=("daylight", "inset"))
    p.add_argument("path", type=Path)
    a = p.parse_args()
    a.path.parent.mkdir(exist_ok=True, parents=True)
    print((inset if a.chart == "inset" else daylight)(a.path), "notes")
