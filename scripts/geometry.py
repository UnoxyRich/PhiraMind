"""Change hand geometry on identical validation observations. No game or chart access."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from phiramind.android import Phase
from phiramind.controller import Controller, Tuning
from phiramind.hands import separation

from .benchmark import save_json
from .compare import VAL
from .contact_log import encode, encode_air
from .hand_audit import Audit, stats
from .rehearse import simulate
from .results import digest, load

HOST = VAL / "transfer-linked-host.json"
LAYOUTS = ((210, 8), (148, 8), (210, 4), (148, 4))
COMPARISONS = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3))
INPUTS = ("seq", "pts", "intents", "overlaps", "cleanup")


def compact(root, dest):
    """Keep only controller inputs. No decisions, scores, paths or device metadata."""
    dest.mkdir(parents=True, exist_ok=True)
    for rec in load(HOST)["charts"]:
        key = rec["id"]
        path = root / str(key)
        config = load(path / "play/config.json")
        trial = load(path / "trial.json")
        if trial["split"] != "val" or config["timing"] or trial["id"] != key:
            raise ValueError("Expected a fixed-lead validation trial")
        source = path / "play/trace.jsonl"
        if digest(source) != rec["sha256"]:
            raise ValueError("Unexpected source observations")
        with source.open() as src, (dest / f"{key}.jsonl.gz").open("wb") as stream:
            with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=4) as out:
                out.write(json.dumps(config["tuning"], sort_keys=True).encode() + b"\n")
                for line in src:
                    row = json.loads(line)
                    data = {k: row[k] for k in INPUTS if k in row}
                    out.write(json.dumps(data, separators=(",", ":")).encode() + b"\n")


def landings(rows, width):
    """Use the video frame, gesture and position to pair independently of finger IDs."""
    lifted, groups = {}, {}
    for row in rows:
        kinds = {finger: kind for kind, finger, *_ in row["gestures"]}
        for action, finger, x, y in row["events"]:
            if action == Phase.UP:
                lifted[finger] = (x, y)
            if action != Phase.DOWN:
                continue
            kind = 4 if finger in row["hold_flicks"] else kinds[finger]
            distance = None
            if finger in lifted:
                distance = separation(x, y, *lifted[finger], width)
            groups.setdefault((row["seq"], kind), []).append((finger, x, y, distance))
    return groups


def pair_changes(a, b):
    """Only pair unambiguous landings on the very same frame within 4% of width."""
    counts = Counter()
    deltas = []
    for key in a:
        if key not in b:
            continue
        pairs = [(u, v) for u in a[key] for v in b[key] if separation(*u[1:3], *v[1:3], 1) <= 0.04]
        left = Counter(u[0] for u, v in pairs)
        right = Counter(v[0] for u, v in pairs)
        for (f, _, _, d), (g, _, _, e) in pairs:
            if left[f] != 1 or right[g] != 1:
                continue
            counts["paired"] += 1
            counts["changed_finger"] += int(f != g)
            counts["changed_hand"] += int(f % 2 != g % 2)
            if d is not None and e is not None:
                counts["with_prior_lifts"] += 1
                deltas.append(e - d)
    return counts, deltas


def variant(index):
    width, fingers = LAYOUTS[index]
    return f"{width}mm-{fingers}f"


def trial(job):
    folder, item = job
    key = item["id"]
    src = folder / f"{key}.jsonl.gz"
    with gzip.open(src, "rt") as stream:
        tuning = json.loads(next(stream))
        rows = list(map(json.loads, stream))
    if (tuning["width_mm"], tuning["fingers"]) != LAYOUTS[0]:
        raise ValueError("Reference setup must be the tablet layout")
    if any(set(row) - set(INPUTS) for row in rows):
        raise ValueError("Unexpected fields in visual inputs")
    counts = []
    groups = []
    summaries = []
    origin = item["first_frame_us"] / 1e6
    for index, (width, fingers) in enumerate(LAYOUTS):
        agent = Controller(Tuning(**dict(tuning, width_mm=width, fingers=fingers)))
        output = list(simulate(agent, rows))
        stream = encode(output, origin)
        if index == 0:
            if sha256(stream).hexdigest() != item["sha256"]:
                raise ValueError(f"Reference contact mismatch for {key}")
            for row in output:
                row["hover"] = [[f, round(x, 6), round(y, 6)] for f, x, y in row["hover"]]
            if sha256(encode_air(output, origin)).hexdigest() != item["hover_sha256"]:
                raise ValueError(f"Reference hover mismatch for {key}")
        audit = Audit()
        audit.add(output, width)
        counts.append(audit)
        groups.append(landings(output, width))
        summaries.append(dict(presses=audit.counts["presses"], contact_sha256=sha256(stream).hexdigest()))
    differences = [pair_changes(groups[i], groups[j]) for i, j in COMPARISONS]
    result = dict(
        id=key,
        observations_sha256=digest(src),
        frames=len(rows),
        runs=summaries,
        paired=[dict(c) for c, d in differences],
    )
    return result, counts, differences


def compare(folder, reference, workers):
    entries = load(reference / "index.json")["charts"]
    expected = {r["id"]: r["sha256"] for r in load(HOST)["charts"]}
    if len(entries) != len(expected) or {r["id"]: r["trace_sha256"] for r in entries} != expected:
        raise ValueError("Use the complete validation tablet archive")
    aggregate = [Audit() for _ in LAYOUTS]
    totals = [(Counter(), []) for _ in COMPARISONS]
    charts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chart, audits, differences in pool.map(trial, [(folder, r) for r in entries]):
            print(chart["id"], [a.counts["presses"] for a in audits], flush=True)
            charts.append(chart)
            for agg, one in zip(aggregate, audits, strict=True):
                for name, value in vars(one).items():
                    target = getattr(agg, name)
                    if isinstance(target, Counter):
                        target.update(value)
                    else:
                        target.extend(value)
            for (c, d), (counts, deltas) in zip(totals, differences, strict=True):
                c.update(counts)
                d.extend(deltas)
    return dict(
        clock="frame-pts",
        reference_sha256=digest(reference / "index.json"),
        layouts=[
            dict(name=variant(i), width_mm=w, available_fingers=f, **aggregate[i].result())
            for i, (w, f) in enumerate(LAYOUTS)
        ],
        comparisons=[
            dict(first=variant(i), second=variant(j), **c, distance_change_mm=stats(d))
            for (i, j), (c, d) in zip(COMPARISONS, totals, strict=True)
        ],
        charts=charts,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("--extract", type=Path, help="Create reduced inputs from saved validation runs")
    p.add_argument("--reference", type=Path, default=VAL / "matched/tablet")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.extract:
        compact(args.extract, args.observations)
    save_json(args.out, compare(args.observations, args.reference, args.workers))
