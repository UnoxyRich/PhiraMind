"""Build an offline guide to finger choices using the reserved touchscreen archives."""

from __future__ import annotations

import argparse
from pathlib import Path

from .presses import presses
from .receipt import validate
from .report import RESULTS, WEB, json_for_html, with_contacts
from .results import digest, load

# Press numbers are 1-based, in host dispatch order. Fail closed if the
# archived events change and no longer tell the same story.
MOMENTS = (
    (
        24135,
        112,
        "Tap under a hold",
        "Keep the right middle finger down. The left index travels 75.2 mm from its previous lift to tap the other note.",
    ),
    (
        50300,
        28,
        "Alternate both hands",
        "Both index fingers have just tapped. The two middle fingers take the next chord, each less than a millimeter from its own last lift.",
    ),
    (
        40870,
        160,
        "Follow a long drag",
        "The right index stays down for 602 ms and travels 100.5 mm across the glass. Watch the trail bend as the next notes arrive.",
    ),
    (
        50338,
        450,
        "Sustain four contacts",
        "The right index joins three other fingertips. It holds for 950 ms while the other fingers can release independently.",
    ),
    (
        44539,
        47,
        "Play with eight fingers",
        "The left little finger flicks while seven others are down. Its 20.3 mm approach takes 79 ms at minimum. The previous lift left 613 ms.",
    ),
    (
        44539,
        1506,
        "Combine a hold and flick",
        "The left little finger stays down for 415 ms. It sweeps out and back along a 42.6 mm path without lifting between the gestures.",
    ),
)


def verify_moments(hits):
    first, second, third, fourth, fifth, sixth = hits
    if not (
        first.finger == "L1"
        and first.anchored_by == "R2"
        and round(first.reach_mm, 1) == 75.2
        and second.roll_from == "L1"
        and second.finger == "L2"
        and second.chord
        and second.reach_mm < 1
        and third.finger == "R1"
        and third.kind == "drag"
        and round(third.contact_ms) == 602
        and round(third.slide_mm, 1) == 100.5
        and fourth.finger == "R1"
        and fourth.kind == "hold"
        and fourth.down_together == 4
        and round(fourth.contact_ms) == 950
        and fifth.finger == "L4"
        and fifth.kind == "flick"
        and fifth.down_together == 8
        and round(fifth.reach_mm, 1) == 20.3
        and round(fifth.minimum_flight_ms) == 79
        and round(fifth.flight_ms) == 613
        and sixth.finger == "L4"
        and sixth.kind == "hold+flick"
        and round(sixth.slide_mm, 1) == 42.6
        and round(sixth.contact_ms) == 415
    ):
        raise ValueError("The recorded touches no longer match the lesson descriptions")


def tour(folder):
    media = folder / "Evidence/test"
    data = with_contacts(RESULTS, media)
    config = data["settings"]
    log = RESULTS.parent / "contacts"
    items = {item["id"]: item for item in load(log / "index.json")["charts"]}
    songs = {}
    traces = {}
    for row in data["charts"]:
        key = row["id"]
        if key not in {m[0] for m in MOMENTS}:
            continue
        if row["replay"]["video"] and digest(media / f"{key}.mp4") != items[key]["movie_sha256"]:
            raise ValueError("Mismatched recording")
        songs[key] = dict(
            name=row["name"],
            composer=row["composer"],
            game=row["trial"]["game"],
            proof=row["proof"],
            replay=row["replay"],
        )
        traces[key] = presses(
            key,
            (log / f"{key}.bin").read_bytes(),
            (log / f"{key}.sent").read_bytes(),
            config["width_mm"],
            config["reach_limit"],
        )
    hits = [traces[key][index - 1] for key, index, *_ in MOMENTS]
    verify_moments(hits)
    right = traces[50300][28]
    if not (
        right.video_us == hits[1].video_us
        and right.finger == "R2"
        and right.roll_from == "R1"
        and right.reach_mm < 1
    ):
        raise ValueError("Expected double alternation")
    clips = [
        dict(
            id=key,
            number=index,
            title=title,
            detail=detail,
            second=hit.video_us / 1e6,
            finger=hit.finger,
            alternative=alternative,
        )
        for (key, index, title, detail), hit, alternative in zip(
            MOMENTS, hits, (1, 3, 3, 0, 4, 7), strict=True
        )
    ]
    native = RESULTS.parents[1] / "calibration/native/quiet"
    records = []
    if validate(native, "chart-44539", records=records) != load(native / "summary.json")["chart-44539"]:
        raise ValueError("The native delivery log changed")
    for clip in clips:
        if clip["id"] == 44539:
            row = records[clip["number"] - 1]
            if row["finger"] != clip["finger"] or row["landing_error_px"] or not row["exact_in_order"]:
                raise ValueError("Unexpected Android landing or stroke")
            clip["received"] = row
    companions = (
        "Hands in 3D.html",
        "3D/Hands-in-motion.mp4",
        "Results.html",
        "Compare-songs.html",
        "Compare-hands.html",
        "Finger-study.html",
        "Two-finger-study.html",
        "Phone-study.html",
        "Six-finger-study.html",
        "Lay-Down.mp4",
        "Relay-demo.mp4",
        "Evidence/Additional/Results.html",
        "Evidence/Android-quiet.csv",
    )
    extra = load(RESULTS.parents[1] / "validation/extended/results.json")["summary"]
    return dict(
        songs=songs,
        clips=clips,
        summary=data["summary"],
        validation={k: extra[k] for k in ("completed", "scheduled", "mean_accuracy_pct")},
        available=[name for name in companions if (folder / name).is_file()],
    )


def build(output):
    result = tour(output.parent)
    template = (WEB / "tour.html").read_text()
    for key, name in (
        ("BASE", "benchmark.css"),
        ("STYLE", "tour.css"),
        ("BRAND", "brand.svg"),
        ("PLAYER", "contacts.js"),
        ("GUIDE", "tour.js"),
    ):
        template = template.replace(f"__{key}__", (WEB / name).read_text())
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace("__DATA__", json_for_html(result)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    result = build(p.parse_args().output)
    print(len(result["clips"]), "examples from", len(result["songs"]), "recorded songs")
