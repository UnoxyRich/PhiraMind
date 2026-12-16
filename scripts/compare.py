"""Compare full-song validation trials on the same charts, with paired group uncertainty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import save_json
from .results import digest, load, tally, verify_readings

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "experiments/validation"


def combine(files):
    settings = None
    merged = {}
    sources = {}
    for path in files:
        report = load(path)
        current = {
            "repeat_ms": 79.0,
            "drag_confidence": 0.0,
            "merge_flicks": False,
            "hands": False,
            "width_mm": 210.0,
            "chords": None,
            **report["settings"],
        }
        current.pop("shards")
        if current["split"] != "val" or (settings is not None and settings != current):
            raise ValueError("Compare only consistent validation settings within a candidate")
        settings = current
        if report["manifest_sha256"] != digest(VAL.parent / "manifest.jsonl"):
            raise ValueError("Manifest differs from the locked validation corpus")
        checked = load(path.with_name(path.stem + "-readings.json"))
        verify_readings(report, checked)
        sources[path.name] = digest(path)
        for row in report["charts"]:
            i = row["id"]
            if row["status"] not in ("recorded", "failed_started", "failed_opening") or i in merged:
                raise ValueError("Expected one completed or explicitly failed trial per validation chart")
            merged[i] = row
    if not merged:
        raise ValueError("No validation charts")
    return settings, sources, merged


def paired(rows, reference):
    """Bootstrap song groups, preserving matched pairs and chart weighting."""
    if set(rows) != set(reference) or any(rows[i]["group"] != reference[i]["group"] for i in rows):
        raise ValueError("Candidates must use the same validation charts and groups")
    clusters = {}
    diffs = []
    for i in sorted(rows):
        a, b = rows[i]["game"], reference[i]["game"]
        if a["notes"] != b["notes"]:
            raise ValueError("Conflicting note counts for a chart")
        delta = 100 * (a["perfect"] - b["perfect"] + 0.65 * (a["good"] - b["good"])) / a["notes"]
        clusters.setdefault(rows[i]["group"], []).append(delta)
        diffs.append(delta)
    groups = list(clusters.values())
    ids = np.random.default_rng(1108).integers(len(groups), size=(10000, len(groups)))
    sums = np.array([sum(g) for g in groups])[ids].sum(axis=1)
    counts = np.array([len(g) for g in groups])[ids].sum(axis=1)
    return dict(
        mean_change_pp=round(float(np.mean(diffs)), 5),
        bootstrap_95_pp=np.percentile(sums / counts, [2.5, 97.5]).round(5).tolist(),
        higher=sum(v > 0 for v in diffs),
        tied=sum(v == 0 for v in diffs),
        lower=sum(v < 0 for v in diffs),
    )


def matched_results(data, reference):
    """Retain all scheduled songs and name every unavailable pair."""
    if set(data) != set(reference) or any(data[i]["group"] != reference[i]["group"] for i in data):
        raise ValueError("Schedules must contain the same validation charts")
    keep = sorted(i for i in data if data[i]["status"] == reference[i]["status"] == "recorded")
    if not keep:
        raise ValueError("No common completed trials")
    result = paired({i: data[i] for i in keep}, {i: reference[i] for i in keep})
    return dict(pairs=len(keep), unavailable_ids=sorted(set(data) - set(keep)), **result)


def compare(design, directory=VAL):
    if len(design) < 2:
        raise ValueError("At least two candidates are required")
    base = None
    reports = {}
    for name, inputs in design.items():
        settings, sources, data = combine([directory / (s + ".json") for s in inputs])
        if base is None:
            base = data
        info = tally(list(data.values()))
        matched = matched_results(data, base)
        completed = [r for r in data.values() if r["status"] == "recorded"]
        reports[name] = dict(
            settings=settings,
            sources=sources,
            summary=info,
            gestures_per_100_notes=round(
                100 * sum(r["performance"]["decisions"] for r in completed) / info["notes"], 3
            ),
            versus_first=matched,
            accuracy_by_chart={str(i): data[i].get("game", {}).get("accuracy_pct") for i in sorted(data)},
        )
    return dict(schema=1, reference=next(iter(design)), candidates=reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("design", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = compare(load(args.design))
    save_json(args.output, data)
    for name, record in data["candidates"].items():
        print(name, record["summary"]["mean_accuracy_pct"], json.dumps(record["versus_first"]))
