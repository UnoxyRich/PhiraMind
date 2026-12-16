"""Build a verifiable full-song scorecard from isolated Android trials.

Count each requested chart once. Preserve nonstarts, failures and any readings
that require manual review. Only aggregate completed, checked Phira judgments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from phiramind.kinematics import measure
from phiramind.motion import manifest

from .benchmark import save_json
from .scores import FIELDS, read, values


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def read_design(directory):
    config = None
    expected = set()
    seen = set()
    parts = []
    for path in sorted(directory.glob("shard-*.json")):
        part = load(path)
        index = part.pop("shard")
        ids = part.pop("ids")
        if not 1 <= index <= part["shards"] or index in seen or index != int(path.stem.split("-")[1]):
            raise ValueError("Invalid shard assignment")
        if len(ids) != len(set(ids)) or expected.intersection(ids):
            raise ValueError("Duplicate chart in schedule")
        seen.add(index)
        expected.update(ids)
        if config is None:
            config = part
        if config != part:
            raise ValueError("Shard settings differ")
        parts.append({"shard": index, "ids": ids})
    if not config or len(seen) != config["shards"] or not expected:
        raise ValueError("Incomplete schedule")
    return config, parts


def verify_player(cfg, play):
    if not play["touch"] or not play["record"] or play["start"] != "play":
        raise ValueError("Expected recorded touch play")
    if cfg["model"] != play["model_sha256"] or cfg["timing"] != play.get("timing_sha256"):
        raise ValueError("Player weights differ from the schedule")
    if cfg.get("chords") != play.get("chords_sha256") or bool(cfg.get("chords")) != cfg.get(
        "merge_flicks", False
    ):
        raise ValueError("Overlap classifier differs from the schedule")
    for key, default in (
        ("confirm_holds", False),
        ("reach_limit", 0),
        ("hands", False),
        ("anticipate", False),
        ("smooth_landings", False),
        ("linked_fingers", False),
        ("timing_history", False),
        ("width_mm", 210.0),
        ("drag_confidence", 0),
        ("merge_flicks", False),
        ("fingers", 6),
        ("threshold", 0.48),
        ("lead_ms", 45),
        ("repeat_ms", 79),
        ("q_margin", 0),
    ):
        if cfg.get(key, default) != play.get(key, default):
            raise ValueError(f"Player setting does not match schedule: {key}")


def tally(rows):
    outcomes = Counter(r["status"] for r in rows)
    completed = [r for r in rows if r["status"] == "recorded"]
    result = dict(
        scheduled=len(rows), completed=len(completed), status_counts=dict(sorted(outcomes.items()))
    )
    if not completed:
        return result
    totals = {k: sum(r["game"][k] for r in completed) for k in (*FIELDS[1:], "notes")}
    acc = [100 * (r["game"]["perfect"] + 0.65 * r["game"]["good"]) / r["game"]["notes"] for r in completed]
    score = [r["game"]["score"] for r in completed]
    # Bootstrap whole song groups so related arrangements stay together.
    groups = defaultdict(list)
    for row, value in zip(completed, acc, strict=True):
        groups[row["group"]].append(value)
    groups = [groups[group] for group in sorted(groups)]
    index = np.random.default_rng(4802).integers(len(groups), size=(10000, len(groups)))
    boot = np.array([sum(g) for g in groups])[index].sum(axis=1) / np.array([len(g) for g in groups])[
        index
    ].sum(axis=1)
    result.update(
        **totals,
        groups=len(groups),
        mean_accuracy_pct=round(float(np.mean(acc)), 5),
        median_accuracy_pct=round(float(np.median(acc)), 5),
        mean_accuracy_bootstrap_95_pct=np.percentile(boot, [2.5, 97.5]).round(5).tolist(),
        pooled_accuracy_pct=round(100 * (totals["perfect"] + 0.65 * totals["good"]) / totals["notes"], 5),
        perfect_pct=round(100 * totals["perfect"] / totals["notes"], 5),
        mean_score=round(float(np.mean(score)), 2),
        min_score=min(score),
        max_score=max(score),
        all_perfect=sum(r["game"]["perfect"] == r["game"]["notes"] for r in completed),
        full_combo=sum(r["game"]["max_combo"] == r["game"]["notes"] for r in completed),
        accuracy_at_least_95=sum(a >= 95 for a in acc),
        accuracy_at_least_99=sum(a >= 99 for a in acc),
        frames=sum(r["performance"]["frames"] for r in completed),
        controller_seconds=round(sum(r["performance"]["elapsed_s"] for r in completed), 3),
        median_chart_latency_ms=np.median([r["performance"]["latency_ms"] for r in completed], axis=0)
        .round(3)
        .tolist(),
        interruptions=sum(r["performance"]["interruptions"] for r in completed),
        peak_contacts=max(r["performance"]["peak_contacts"] for r in completed),
        events={
            phase: sum(r["movement"]["events"].get(phase, 0) for r in completed)
            for phase in ("DOWN", "MOVE", "UP")
        },
        reaches_over_4_widths_per_s=sum(r["movement"]["reaches_over_4_widths_per_s"] for r in completed),
    )
    verified = [row["display_error_ms"] for row in completed if "display_error_ms" in row]
    if verified:
        result["visually_checked"] = len(verified)
        result["median_display_error_ms"] = float(np.median(verified))
    return result


def verify_readings(report, readings):
    """Compare an independent transcription with the scorecard, retaining Phira's own Error field."""
    rows = {r["id"]: r for r in report["charts"] if "game" in r}
    if len(readings) != len(rows) or set(rows) != {r["id"] for r in readings}:
        raise ValueError("Expected one transcription per completed song")
    for transcription in readings:
        key = transcription["id"]
        row = rows[key]
        if transcription["screenshot_sha256"] != row["screenshot_sha256"]:
            raise ValueError(f"Transcription checksum mismatch for {key}")
        for field in (*FIELDS, "max_combo"):
            if transcription[field] != row["game"][field]:
                raise ValueError(f"Transcribed {field} differs for {key}")
        ms = transcription["error_ms"]
        if type(ms) is not int or ms < 0:
            raise ValueError(f"Invalid timing readout for {key}")
        row["display_error_ms"] = ms
    report["summary"] = tally(report["charts"])
    return report


def record(directory, cfg, chart, weights, reviewed, audit=False):
    key = chart["id"]
    path = directory / str(key)
    row = dict(id=key, group=chart["group"], expected=chart["notes"], status="pending")
    state = path / "trial.json"
    if not state.exists():
        return row
    trial = load(state)
    if (trial["id"], trial["split"]) != (key, cfg["split"]):
        raise ValueError("Unmatched trial or split")
    for k in ("status", "started", "finished"):
        if k in trial:
            row[k] = trial[k]
    if trial["status"] != "recorded":
        if "reason" in trial:
            row["error_type"] = trial["reason"].split(":")[0]
        return row
    image = path / "result.png"
    sha = digest(image)
    if sha != trial["screenshot_sha256"]:
        raise ValueError(f"Screenshot checksum mismatch for {key}")
    play = path / "play"
    verify_player(cfg, load(play / "config.json"))
    if load(play / "summary.json") != trial["performance"]:
        raise ValueError(f"Player log differs from trial for {key}")
    if audit and measure(play / "trace.jsonl") != trial["movement"]:
        raise ValueError(f"Movement log differs from trial for {key}")
    movements = trial["movement"]
    if movements["events"].get("DOWN", 0) != movements["events"].get("UP", 0):
        raise ValueError(f"Unreleased contacts for {key}")
    row.update(screenshot_sha256=sha, performance=trial["performance"], movement=movements)
    if key in reviewed:
        correction = reviewed[key]
        if correction["screenshot_sha256"] != sha:
            raise ValueError("Manual reading was for a different result")
        result = values(*(correction[k] for k in FIELDS))
        if result["notes"] != chart["notes"] and not correction.get("reason"):
            raise ValueError("Explain the note count difference")
        row["source"] = "manual"
        if correction.get("reason"):
            row["reason"] = correction["reason"]
    else:
        try:
            result = read(image, weights, chart["notes"])
        except ValueError:
            row["status"] = "review"
            return row
        row["source"] = "automatic"
    row["game"] = result
    return row


def scorecard(directory, lock, weights, reviewed=None, audit=False):
    cfg, parts = read_design(directory)
    scheduled = sorted(i for part in parts for i in part["ids"])
    records = {r["id"]: r for r in manifest(lock, cfg["split"])}
    if not set(scheduled).issubset(records):
        raise ValueError("Unexpected chart IDs for split")
    if cfg["split"] == "test" and set(scheduled) != set(records):
        raise ValueError("The release scorecard includes every reserved test chart")
    extras = {int(path.parent.name) for path in directory.glob("*/trial.json")} - set(scheduled)
    if extras:
        raise ValueError(f"Trials outside schedule: {sorted(extras)}")
    manual = load(reviewed) if reviewed else []
    overrides = {r["id"]: r for r in manual}
    if len(overrides) != len(manual) or not set(overrides).issubset(scheduled):
        raise ValueError("Invalid manual readings")
    with np.load(weights, allow_pickle=False) as w:
        reader = w["reader"]
    rows = [record(directory, cfg, records[key], reader, overrides, audit) for key in scheduled]
    return dict(
        schema=1,
        manifest_sha256=digest(lock),
        reader_sha256=digest(weights),
        settings=cfg,
        shards=parts,
        summary=tally(rows),
        charts=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--manifest", type=Path, default=Path("experiments/manifest.jsonl"))
    p.add_argument("--weights", type=Path, default=Path("experiments/reader.npz"))
    p.add_argument("--reviewed", type=Path)
    p.add_argument("--readings", type=Path, help="Check all results against visual transcriptions")
    p.add_argument("--audit", action="store_true", help="Recheck every contact from the raw traces")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    report = scorecard(a.directory, a.manifest, a.weights, a.reviewed, a.audit)
    if a.readings:
        verify_readings(report, load(a.readings))
    print(json.dumps(report["summary"], indent=2))
    if a.out:
        a.out.parent.mkdir(exist_ok=True, parents=True)
        save_json(a.out, report)
