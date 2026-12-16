"""Build an offline results explorer from the audited Phira scorecard."""

from __future__ import annotations

import argparse
import csv
import functools
import io
import json
import shutil
from pathlib import Path

from .catalog import LOCK, ROOT, entries, public
from .results import digest, load, tally

WEB = ROOT / "scripts/web"
RESULTS = ROOT / "experiments/holdout/results.json"
EVIDENCE = ROOT.parent / "Evidence/test"


def screen(key, folder=EVIDENCE):
    path = folder / f"{int(key)}.png"
    if path.is_file() and not path.is_symlink():
        return path
    return None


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
        enriched.append(dict(**public(rows[key]), trial=row, proof=proof))
    return {**report, "charts": enriched}


@functools.lru_cache(maxsize=1)
def saved(path, stamp):
    return merge(load(path))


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
    data = merge(report, folder=folder)
    template = (WEB / "results.html").read_text()
    for marker, name in (
        ("__STYLES__", "benchmark.css"),
        ("__SCRIPT__", "benchmark.js"),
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
