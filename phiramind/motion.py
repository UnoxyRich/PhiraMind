"""Offline expert labels. The player never imports this module.

One float32 record per note per 60 Hz tick. Coordinates have top-left origin.
For lines (kind = -1), LENGTH is half the segment in units of canvas width.
For holds it is the remaining visible body length in the same units.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import unicodedata
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml

from .collect import read_chart

(
    FRAME,
    UID,
    ETA,
    END,
    KIND,
    X,
    Y,
    ANGLE,
    TX,
    TY,
    LENGTH,
    SCALE,
    ALPHA,
    LINE_ALPHA,
    MULTI,
    FAKE,
    LINE,
    HX,
    HY,
    OFFSET,
) = range(20)
FPS = 60
CATEGORIES = ("tap", "hold", "flick", "drag")


def label_frame(a):
    """Select exactly one demonstration per playable note, including ties at half-frames."""
    return (a[:, KIND] >= 0) & (a[:, FAKE] == 0) & (a[:, ETA] >= -0.5 / FPS) & (a[:, ETA] < 0.5 / FPS)


def normalize(name):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", name).casefold())


def split_groups(records: list[dict]) -> None:
    """Components share a normalized title, identical music bytes or the same note sequence."""
    parents = list(range(len(records)))

    def top(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    links = {}
    for i, r in enumerate(records):
        for key, val in (("title", normalize(r["name"])), ("audio", r["audio"]), ("events", r["events"])):
            if val:
                j = links.setdefault((key, val), i)
                a, b = top(i), top(j)
                parents[max(a, b)] = min(a, b)
    for i, r in enumerate(records):
        base = records[top(i)]
        token = normalize(base["name"]) or str(base["id"])
        group = hashlib.sha256(("phiramind:song:v1:" + token).encode()).hexdigest()[:16]
        bucket = int(group, 16) % 100
        r.update(group=group, split="test" if bucket < 8 else "val" if bucket < 16 else "train")


def package_info(path):
    audio = None
    modern = False
    with ZipFile(path) as zf:
        music = [
            i
            for i in zf.infolist()
            if i.filename.lower().endswith((".ogg", ".mp3", ".wav", ".flac", ".m4a"))
        ]
        if music:
            m = max(music, key=lambda i: i.file_size)
            if m.file_size <= 80 << 20:
                with zf.open(m) as f:
                    audio = hashlib.file_digest(f, "sha256").hexdigest()
        for i in zf.infolist():
            if Path(i.filename).name.lower() in ("info.yml", "info.yaml") and i.file_size < 65536:
                info = yaml.safe_load(zf.read(i).decode("utf-8-sig"))
                if isinstance(info, dict):
                    modern = bool(info.get("useRpe170Speed"))
                break
    return modern, audio


def teacher_labels(teacher, raw, modern, aspect=None):
    command = [teacher, "modern" if modern else "legacy"]
    if aspect is not None:
        command.append(str(aspect))
    res = subprocess.run(command, input=raw, capture_output=True, timeout=30)
    if res.returncode:
        raise ValueError("parse error " + res.stderr.decode(errors="replace")[:100])
    a = np.frombuffer(res.stdout, dtype="<f4").reshape(-1, 20)
    return a[a[:, FRAME].argsort(kind="stable")]


def prepare_one(root, teacher, item):
    chart_id = item["id"]
    cache = root / "motion" / f"{chart_id}.npy"
    meta = cache.with_suffix(".json")
    if meta.exists() and cache.exists():
        old = json.loads(meta.read_text())
        if old["sha256"] == item["sha256"]:
            return old
    path = root / "packages" / f"{chart_id}.pez"
    raw = read_chart(path)
    if hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError("mismatched chart hash")
    modern, audio = package_info(path)
    a = teacher_labels(teacher, raw, modern)
    h = a[label_frame(a)]
    if len(h) < 24 or len(h) > 14_000:
        raise ValueError("insufficient or excessive labels")
    times = h[:, FRAME] / FPS + h[:, ETA]
    seq = (
        np.stack((times * 1000, h[:, KIND], h[:, HX] * 100, h[:, HY] * 100), axis=-1).round().astype("<i4")
    )
    order = np.lexsort(seq.T[::-1])
    signature = hashlib.sha256(seq[order].tobytes()).hexdigest()
    result = dict(
        item,
        audio=audio,
        events=signature,
        counts=np.bincount(h[:, KIND].astype(int), minlength=4).tolist(),
        notes=len(h),
        duration=round(float((h[:, FRAME] / FPS + h[:, END]).max()), 3),
        flat=round(float((np.abs(np.sin(h[:, ANGLE])) < 0.05).mean()), 4),
        centered=round(
            float(((h[:, HX] > 0) & (h[:, HX] < 1) & (h[:, HY] > 0) & (h[:, HY] < 1)).mean()), 4
        ),
    )
    np.save(cache, a)
    meta.write_text(json.dumps(result, ensure_ascii=False))
    return result


def prepare(root, teacher, workers, output):
    (root / "motion").mkdir(exist_ok=True, parents=True)
    records = []
    with (root / "downloads.jsonl").open() as f:
        downloads = sorted([json.loads(line) for line in f if line.strip()], key=lambda r: r["id"])
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(prepare_one, root, teacher, r): r["id"] for r in downloads}
        for future in concurrent.futures.as_completed(jobs):
            try:
                records.append(future.result())
            except (ValueError, OSError, subprocess.TimeoutExpired, yaml.YAMLError) as exc:
                print("skip", jobs[future], str(exc)[:120], flush=True)
            if len(records) % 50 == 0:
                print("processed", len(records), flush=True)
    records.sort(key=lambda r: r["id"])
    split_groups(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records))
    for split in ("train", "val", "test"):
        subset = [r for r in records if r["split"] == split]
        print(
            split,
            len(subset),
            "charts",
            len({r["group"] for r in subset}),
            "groups",
            sum(r["notes"] for r in subset),
            "notes",
        )


def manifest(path, split=None):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return [r for r in rows if split is None or r["split"] == split]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--teacher", type=Path, default=Path("build/phira/target/release/examples/phiramind_motion")
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    prepare(args.root, args.teacher, args.workers, args.out or args.root / "manifest.jsonl")
