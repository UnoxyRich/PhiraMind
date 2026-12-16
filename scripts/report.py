"""Build an offline results explorer from the audited Phira scorecard."""

from __future__ import annotations

import argparse
import base64
import csv
import functools
import io
import json
import shutil
from pathlib import Path

from .catalog import LOCK, ROOT, entries, evidence_folder, public
from .contact_log import AIR, check_sent, event_counts
from .interrupted import partial
from .patterns import category, summarize
from .results import digest, load, tally

WEB = ROOT / "scripts/web"
RESULTS = ROOT / "experiments/holdout/results.json"
EVIDENCE = evidence_folder("test")
TECHNIQUES = {
    "rolls": "Alternating repeats",
    "chords": "Chord presses",
    "anchors": "Presses during a hold",
    "sweeps": "Combined holds and flicks",
    "slides": "Drag paths of 24 mm or more",
    "reaches": "Reaches of 50 mm or more",
}


def technique_index(path, index, expected):
    """Only attach counts from the exact movie and packet index being viewed."""
    report = load(path)
    if report["index_sha256"] != digest(index):
        raise ValueError("Technique counts belong to a different packet archive")
    rows = {row["id"]: row for row in report["charts"]}
    if rows.keys() != expected or len(rows) != len(report["charts"]):
        raise ValueError("Technique counts do not cover the completed charts")
    if "techniques" not in report:
        return {}
    for row in rows.values():
        counts = row["techniques"]
        if counts.keys() != TECHNIQUES.keys() or any(
            type(n) is not int or not 0 <= n <= row["presses"] for n in counts.values()
        ):
            raise ValueError("Invalid technique totals")
    totals = {k: sum(row["techniques"][k] for row in rows.values()) for k in TECHNIQUES}
    if totals != report["techniques"]:
        raise ValueError("Technique totals differ from the individual games")
    return rows


def screen(key, folder=EVIDENCE):
    path = folder / f"{int(key)}.png"
    if path.is_file() and not path.is_symlink():
        return path
    return None


def movie(key, folder=EVIDENCE):
    path = folder / f"{int(key)}.mp4"
    return path if path.is_file() and not path.is_symlink() else None


def with_contacts(source, folder=EVIDENCE, *, verify_movies=False):
    data = merge(load(source), folder=folder)
    for row in data["charts"]:
        stopped = source.parent / "interrupted" / str(int(row["id"]))
        if row["trial"]["status"] == "failed_started" and stopped.exists():
            row["interrupted"] = partial(
                stopped, row["trial"], data["settings"], movie(row["id"], folder), verify_movies
            )
    contacts = source.parent / "contacts"
    index = contacts / "index.json"
    if not index.is_file():
        return data
    info = load(index)
    if info["version"] != 1 or info["report_sha256"] != digest(source):
        raise ValueError("Unexpected touch archive or scorecard")
    entries = {r["id"]: r for r in info["charts"]}
    expected = {r["id"] for r in data["charts"] if r["trial"]["status"] == "recorded"}
    if set(entries) != expected or len(entries) != len(info["charts"]):
        raise ValueError("Touch archive coverage mismatch")
    postures = {}
    approaches = source.parent / "approaches.json"
    techniques = technique_index(approaches, index, expected) if approaches.is_file() else {}
    hand_report = source.parent / "hands.json"
    if hand_report.is_file() and data["settings"].get("hands"):
        metrics = load(hand_report)
        postures = {item["id"]: item for item in metrics["charts"]}
        if set(postures) != expected or len(postures) != len(metrics["charts"]):
            raise ValueError("Hand audit coverage mismatch")
        data["hands"] = metrics["summary"]
        data["hand_clock"] = metrics.get("clock", "frame-pts")
    for row in data["charts"]:
        key, trial = row["id"], row["trial"]
        if key not in entries:
            continue
        item = entries[key]
        path = contacts / f"{int(key)}.bin"
        if digest(path) != item["sha256"] or item["screenshot_sha256"] != trial["screenshot_sha256"]:
            raise ValueError("Unexpected touch trace or screenshot")
        blob = path.read_bytes()
        if event_counts(blob) != trial["movement"]["events"]:
            raise ValueError("Unexpected event totals")
        if key in techniques:
            detail = techniques[key]
            if "send_sha256" not in item or detail["presses"] != trial["movement"]["events"].get("DOWN", 0):
                raise ValueError("Technique counts and sent presses disagree")
            row["techniques"] = detail["techniques"]
        mp4 = movie(key, folder)
        video = bool(mp4 and item.get("movie_bytes") == mp4.stat().st_size)
        if verify_movies and video and digest(mp4) != item["movie_sha256"]:
            raise ValueError("Screen recording checksum mismatch")
        row["replay"] = dict(
            duration=item["duration_us"] / 1_000_000,
            events=base64.b64encode(blob).decode("ascii"),
            video=video,
        )
        if "send_sha256" in item:
            sent = contacts / f"{int(key)}.sent"
            if digest(sent) != item["send_sha256"]:
                raise ValueError("Unexpected send log")
            packets = sent.read_bytes()
            check_sent(blob, packets)
            row["replay"]["sent"] = base64.b64encode(packets).decode("ascii")
        elif data.get("hand_clock") == "host-send":
            raise ValueError("Missing send log for host-time audit")
        row["replay"]["width_mm"] = data["settings"].get("width_mm", 210.0)
        if data["settings"].get("hands"):
            row["replay"]["fingers"] = data["settings"]["fingers"]
            row["replay"]["reach_limit"] = data["settings"]["reach_limit"]
        if "hover_sha256" in item:
            air = contacts / f"{int(key)}.air"
            if (
                digest(air) != item["hover_sha256"]
                or air.stat().st_size != AIR.size * item["hover_samples"]
            ):
                raise ValueError("Unexpected hover archive")
            row["replay"]["air"] = base64.b64encode(air.read_bytes()).decode("ascii")
        if key in postures:
            metrics = postures[key]
            if (
                metrics["sha256"] != item["trace_sha256"]
                or metrics["counts"]["presses"] != trial["performance"]["downs"]
                or metrics["width_mm"] != data["settings"]["width_mm"]
            ):
                raise ValueError("Hand audit does not describe these contacts")
            row["hands"] = metrics
    return data


def merge(report, lock=LOCK, folder=EVIDENCE):
    rows = entries(lock)
    if report["manifest_sha256"] != digest(lock):
        raise ValueError("This scorecard belongs to a different chart collection.")
    if report["summary"] != tally(report["charts"]):
        raise ValueError("Scorecard totals differ from the individual games.")
    enriched = []
    for row in report["charts"]:
        key = row["id"]
        if rows[key]["split"] != report["settings"]["split"]:
            raise ValueError("Unexpected split")
        image = screen(key, folder)
        proof = bool(image and row.get("screenshot_sha256") == digest(image))
        chart = rows[key]
        enriched.append(
            dict(
                **public(chart),
                flat=chart["flat"],
                rate=round(chart["notes"] / chart["duration"], 5),
                category=category(chart),
                trial=row,
                proof=proof,
            )
        )
    return {**report, "charts": enriched, "patterns": summarize(report, rows)}


@functools.lru_cache(maxsize=1)
def saved(path, stamp):
    return with_contacts(path)


def dataset():
    return saved(RESULTS, RESULTS.stat().st_mtime_ns) if RESULTS.exists() else None


def json_for_html(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def csv_table(data):
    sink = io.StringIO(newline="")
    writer = csv.writer(sink)
    writer.writerow(
        [
            "Chart ID",
            "Title",
            "Composer",
            "Charter",
            "Level",
            "Difficulty",
            "Status",
            "Score",
            "Accuracy (%)",
            "Perfect",
            "Good",
            "Bad",
            "Miss",
            "Max combo",
            "Notes",
            "Displayed timing error (ms)",
            "Peak contacts",
            "Frames",
            "Median processing (ms)",
            "Reaches >4 widths/s",
            "Readout",
            "Result SHA-256",
            "Notes per second",
            "Near-horizontal notes (%)",
            *TECHNIQUES.values(),
            "Controller frames/s",
        ]
    )
    for row in data["charts"]:
        trial = row["trial"]
        game = trial.get("game", {})
        perf = trial.get("performance", {})
        movement = trial.get("movement", {})
        line = [
            *(row[k] for k in ("id", "name", "composer", "charter", "level", "difficulty")),
            trial["status"],
            *(
                game.get(k)
                for k in ("score", "accuracy_pct", "perfect", "good", "bad", "miss", "max_combo", "notes")
            ),
            trial.get("display_error_ms"),
            perf.get("peak_contacts"),
            perf.get("frames"),
            (perf.get("latency_ms") or [None])[0],
            movement.get("reaches_over_4_widths_per_s"),
            trial.get("source"),
            trial.get("screenshot_sha256"),
            row["rate"],
            round(row["flat"] * 100, 2),
            *(row.get("techniques", {}).get(key) for key in TECHNIQUES),
            round(perf["frames"] / perf["elapsed_s"], 3) if perf.get("elapsed_s") else None,
        ]
        writer.writerow(
            [
                "'" + s if isinstance(s, str) and s.lstrip().startswith(("=", "+", "-", "@")) else s
                for s in line
            ]
        )
    return sink.getvalue()


def build(source, output, captures=None):
    report = load(source)
    folder = output / "Evidence/test"
    if captures is not None:
        folder.mkdir(parents=True, exist_ok=True)
        for row in report["charts"]:
            if "screenshot_sha256" not in row:
                continue
            shot = captures / str(int(row["id"])) / "result.png"
            if digest(shot) != row["screenshot_sha256"]:
                raise ValueError(f"Evidence mismatch for {row['id']}")
            shutil.copyfile(shot, folder / (str(row["id"]) + ".png"))
    data = with_contacts(source, folder, verify_movies=True)
    template = (WEB / "results.html").read_text()
    for marker, name in (
        ("__STYLES__", "benchmark.css"),
        ("__SCRIPT__", "benchmark.js"),
        ("__PLAYER__", "contacts.js"),
        ("__MARK__", "brand.svg"),
    ):
        template = template.replace(marker, (WEB / name).read_text())
    html = template.replace("__DATA__", json_for_html(data))
    output.mkdir(parents=True, exist_ok=True)
    (output / "Results.html").write_text(html)
    (output / "Results.csv").write_text(csv_table(data), encoding="utf-8-sig")
    print("Saved", output / "Results.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--report", type=Path, default=RESULTS)
    p.add_argument("--captures", type=Path)
    a = p.parse_args()
    build(a.report, a.output, a.captures)
