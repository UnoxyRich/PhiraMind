"""Pair related presses from two perfect Relay games, using only recorded contacts."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from phiramind.android import Phase
from phiramind.hands import label

from .catalog import ROOT
from .pixel_check import read_bundle
from .presses import packets, presses
from .report import WEB, json_for_html
from .results import digest

CALIBRATION = ROOT / "experiments/calibration"
TIME_US = 50_000
SPACE_PX = 0.04 * 960


def match(tablet, phone):
    """Pair time and position, not pointer IDs or the order inside a chord."""
    if not tablet or not phone:
        raise ValueError("Need two contact traces")
    pairs, seen = [], set()
    for a in tablet:
        if a.kind == "drag":
            continue
        candidates = [
            b
            for b in phone
            if a.kind == b.kind
            and abs((a.video_us - tablet[0].video_us) - (b.video_us - phone[0].video_us)) <= TIME_US
            and math.hypot(b.down_x_px - a.down_x_px, b.down_y_px - a.down_y_px) <= SPACE_PX
        ]
        if len(candidates) != 1 or candidates[0].number in seen:
            raise ValueError(f"Non-unique or missing press for tablet contact {a.number}")
        seen.add(candidates[0].number)
        pairs.append((a, candidates[0]))
    if not pairs or len(pairs) != sum(b.kind != "drag" for b in phone):
        raise ValueError("Unpaired phone presses")
    return pairs


def trajectories(raw, sent):
    paths, active, prior = [], {}, {}
    for _, _, f, _, action, x, y in packets(raw, sent):
        if action in (Phase.DOWN, 3):
            path = dict(
                previous=prior.get(f),
                others=[[label(k), *v["points"][-1]] for k, v in active.items()],
                points=[],
            )
            active[f] = path
            paths.append(path)
        points = active[f]["points"]
        if not points or points[-1] != [x, y]:
            points.append([x, y])
        if action == Phase.UP:
            prior[f] = points[-1]
            del active[f]
    return paths


def captured(profile, output, stem):
    folder = CALIBRATION / profile
    data = read_bundle(folder)
    t = data["tuning"]
    if data["game"]["perfect"] != data["game"]["notes"] or data["game"]["notes"] != 270:
        raise ValueError("Expected a perfect Relay calibration")
    raw, sent = (folder / "touch.bin").read_bytes(), (folder / "touch.sent").read_bytes()
    hits = presses(None, raw, sent, t["width_mm"], t["reach_limit"])
    paths = trajectories(raw, sent)
    clip = Path("Evidence") / (stem + ".mp4")
    if (output / clip).exists() and digest(output / clip) != data["item"]["movie_sha256"]:
        raise ValueError(f"The local {stem} footage is from a different recording")
    study = stem + ".html"
    meta = dict(
        width=t["width_mm"],
        fingers=t["fingers"],
        movie=clip.as_posix() if (output / clip).is_file() else None,
        study=study if (output / study).is_file() else None,
        drags=sum(h.kind == "drag" for h in hits),
    )
    return meta, hits, paths


def describe(hit, paths):
    def rounded(n):
        return None if n is None else round(n, 3)

    return dict(
        number=hit.number,
        time=hit.video_us / 1e6,
        finger=hit.finger,
        reach=rounded(hit.reach_mm),
        gap=rounded(hit.flight_ms),
        minimum=rounded(hit.minimum_flight_ms),
        contact=rounded(hit.contact_ms),
        travel=rounded(hit.slide_mm),
        anchor=hit.anchored_by,
        chord=hit.chord,
        roll=hit.roll_from,
        **paths[hit.number - 1],
    )


def compare(output):
    large, tablet, tablet_paths = captured("relay", output, "Finger-study")
    small, phone, phone_paths = captured("phone", output, "Phone-study")
    rows = []
    for p, q in match(tablet, phone):
        rows.append(
            dict(
                kind=p.kind,
                changed=p.finger != q.finger,
                tablet=describe(p, tablet_paths),
                phone=describe(q, phone_paths),
            )
        )
    return dict(tablet=large, phone=small, rows=rows)


def page(info=None):
    """For Studio, use its origin policy and load the data in a separate request."""
    doc = (WEB / "pairs.html").read_text()
    for key, filename in (
        ("__BASE__", "benchmark.css"),
        ("__STYLE__", "pairs.css"),
        ("__MARK__", "brand.svg"),
    ):
        doc = doc.replace(key, (WEB / filename).read_text())
    if info is None:
        return (
            doc.replace("__POLICY__", '<link rel="icon" href="brand.svg" type="image/svg+xml">')
            .replace("__ENTRY__", '<script src="pairs.js" data-source="comparison-data"></script>')
            .replace(
                '<main class="compare">',
                '<p id="pending" role="status">Matching finger positions…</p><main class="compare" hidden>',
            )
        )
    policy = "default-src 'none'; media-src 'self' file:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'"
    entry = (
        "<script>"
        + (WEB / "pairs.js").read_text()
        + "</script>\n<script>showPairs("
        + json_for_html(info)
        + ");</script>"
    )
    return doc.replace(
        "__POLICY__", f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
    ).replace("__ENTRY__", entry)


def render(output, info):
    if output.suffix.lower() != ".html":
        raise ValueError("Choose an HTML destination")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(page(info))
    return info


def build(output):
    return render(output, compare(output.parent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = build(args.output)
    print(len(report["rows"]), "matched presses,", sum(r["changed"] for r in report["rows"]), "changes")
