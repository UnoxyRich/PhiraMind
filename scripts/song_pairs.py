"""Match unambiguous tablet and phone contacts on the same validation songs."""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median

from .benchmark import save_json
from .catalog import entries, evidence_folder
from .compare import VAL, combine, matched_results
from .contact_log import check_sent
from .pairs import SPACE_PX, TIME_US, describe, render, trajectories
from .presses import presses
from .results import digest, load

MATCHED = VAL / "matched"
NAMES = {"tablet": "transfer-linked", "phone": "phone-panel"}
MOVIES = evidence_folder("matched")


def align(tablet, phone):
    """Estimate one offset from position and gesture consensus, without finger IDs.

    A different first hit or an additional drag handoff must not shift the whole
    song. Restrict candidates to one second and estimate a robust time shift
    prior to rejecting any ambiguous match in either direction.
    """
    stamps = [hit.video_us for hit in phone]
    if stamps != sorted(stamps):
        raise ValueError("Phone presses out of order")
    nearby = []
    for a in tablet:
        if a.kind == "drag":
            continue
        start = bisect_left(stamps, a.video_us - 1_000_000)
        end = bisect_right(stamps, a.video_us + 1_000_000)
        for b in phone[start:end]:
            if (
                a.kind == b.kind
                and math.hypot(a.down_x_px - b.down_x_px, a.down_y_px - b.down_y_px) <= SPACE_PX
            ):
                nearby.append((b.video_us - a.video_us, a, b))
    if not nearby:
        return None, []
    shifts = sorted(dt for dt, _, _ in nearby)
    # Maximize support in a 50 ms interval. Resolve ties in favor of less shift.
    centers = range(-1_000_000, 1_000_001, 5000)

    def support(t):
        return bisect_right(shifts, t + 25_000) - bisect_left(shifts, t - 25_000), -abs(t)

    center = max(centers, key=support)
    offset = round(median(t for t in shifts if abs(t - center) <= 25_000))
    close = [(a, b) for dt, a, b in nearby if abs(dt - offset) <= TIME_US]
    left = Counter(a.number for a, b in close)
    right = Counter(b.number for a, b in close)
    pairs = [(a, b) for a, b in close if left[a.number] == right[b.number] == 1]
    return offset, pairs


def archived(folder, source):
    index = load(folder / "index.json")
    if index["report_sha256"] != digest(source) or index["version"] != 1:
        raise ValueError("Contact archive and scorecard differ")
    report = load(source)
    completed = {r["id"]: r for r in report["charts"] if r["status"] == "recorded"}
    if sorted(completed) != sorted(item["id"] for item in index["charts"]):
        raise ValueError("Contact archive incomplete")
    return {i["id"]: i for i in index["charts"]}, completed


def capture(profile, folder, output, item, cfg, trial):
    key = item["id"]
    raw = folder / f"{key}.bin"
    sent = folder / f"{key}.sent"
    if (
        digest(raw) != item["sha256"]
        or digest(sent) != item["send_sha256"]
        or item["screenshot_sha256"] != trial["screenshot_sha256"]
    ):
        raise ValueError(f"Unexpected {profile} inputs on {key}")
    data, clock = raw.read_bytes(), sent.read_bytes()
    check_sent(data, clock)
    hits = presses(key, data, clock, cfg["width_mm"], cfg["reach_limit"])
    if len(hits) != trial["performance"]["downs"]:
        raise ValueError("Different number of presses")
    clip = Path("Evidence/matched") / profile / f"{key}.mp4"
    video = output is not None and (output / clip).is_file()
    if video and digest(output / clip) != item["movie_sha256"]:
        raise ValueError("Unexpected recording")
    info = dict(
        width=cfg["width_mm"],
        fingers=cfg["fingers"],
        movie=clip.as_posix() if video else None,
        accuracy=trial["game"]["accuracy_pct"],
        presses=len(hits),
        drags=sum(t.kind == "drag" for t in hits),
    )
    return info, hits, trajectories(data, clock)


def pair_song(chart, tablet, phone):
    large, a, paths = tablet
    small, b, other = phone
    offset, paired = align(a, b)
    non_drags = [sum(hit.kind != "drag" for hit in group) for group in (a, b)]
    # Sparse coincidences cannot support song-wide synchronization.
    usable = len(paired) >= max(12, min(non_drags) * 0.5)
    rows = (
        [
            dict(
                kind=p.kind,
                changed=p.finger != q.finger,
                tablet=describe(p, paths),
                phone=describe(q, other),
            )
            for p, q in paired
        ]
        if usable
        else []
    )
    stats = dict(
        id=chart["id"],
        offset_us=offset,
        eligible=non_drags,
        matched=len(rows),
        changed=sum(r["changed"] for r in rows),
        usable=usable,
    )
    return dict(**stats, name=chart["name"], tablet=large, phone=small, rows=rows), stats


def overview(output, folder=MATCHED, validation=VAL):
    data = {}
    records = {}
    sources = {}
    for profile, name in NAMES.items():
        source = validation / (name + ".json")
        cfg, stamp, table = combine([source])
        records[profile] = table
        path = folder / profile
        items, completed = archived(path, source)
        sources[profile] = dict(report=stamp, archive=digest(path / "index.json"))
        data[profile] = (path, items, completed, cfg)
    a, b = data["tablet"][-1], data["phone"][-1]
    if {k for k in set(a) | set(b) if a.get(k) != b.get(k)} != {"width_mm", "fingers"}:
        raise ValueError("Expected identical policies except for hand geometry")
    score = matched_results(records["phone"], records["tablet"])
    charts = entries()
    songs = []
    stats = []
    for key in sorted(set(data["tablet"][1]) & set(data["phone"][1])):
        captures = [
            capture(label, d, output, items[key], cfg, games[key])
            for label, (d, items, games, cfg) in data.items()
        ]
        song, checks = pair_song(charts[key], *captures)
        stats.append(checks)
        if song["usable"]:
            songs.append(song)
    if not songs:
        raise ValueError("No reliably aligned songs")
    summary = dict(
        sources=sources,
        phone_minus_tablet=score,
        aligned_songs=len(songs),
        matched=sum(s["matched"] for s in stats),
        changed=sum(s["changed"] for s in stats),
        charts=stats,
    )
    return dict(songs=songs, summary=summary)


@lru_cache(maxsize=1)
def studio_data():
    """Cache JSON only. A request for a specific clip verifies the movie bytes."""
    data = overview(None)
    if data["summary"] != load(MATCHED / "summary.json"):
        raise ValueError("Mismatched comparison summary")
    for song in data["songs"]:
        for profile in NAMES:
            filename = f"{profile}/{song['id']}.mp4"
            if (MOVIES / filename).is_file():
                song[profile]["movie"] = "paired/" + filename
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()


@lru_cache(maxsize=64)
def _checked(path, stamp, expected):
    return digest(path) == expected


def movie(profile, key, media=MOVIES, archive=MATCHED):
    if profile not in NAMES or type(key) is not int:
        return None
    path = media / profile / f"{key}.mp4"
    if not path.is_file() or path.is_symlink() or path.parent.is_symlink():
        return None
    index = load(archive / profile / "index.json")
    item = next((r for r in index["charts"] if r["id"] == key), None)
    if item is None:
        return None
    info = path.stat()
    stamp = (info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)
    return path if _checked(path, stamp, item["movie_sha256"]) else None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    result = overview(args.output.parent)
    render(args.output, result)
    if args.summary:
        save_json(args.summary, result["summary"])
    print(result["summary"]["matched"], "paired presses in", len(result["songs"]), "songs")
