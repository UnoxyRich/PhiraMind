"""Reproduce the hard-chart visual curriculum and package the opt-in lane policy."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from phiramind.expert import METADATA, TECHNIQUE
from phiramind.windows import allocate, arrays, writable

from .hard_panel import ROOT, check_profile, subset, verified_plan
from .prepare_experience import prepare_windows
from .results import digest, read_design

REAL = {"train": (1086, 10203, 12271, 15075, 16272), "val": (2613, 10176, 13160, 20400)}
INIT = ROOT / "experiments/visual/transfer.pt"


def recordings(source, split, root, output, workers):
    if split not in REAL:
        raise ValueError("Reserved charts must never supply transfer examples")
    folder = source / split
    cfg, parts = read_design(folder)
    plan = verified_plan()
    check_profile(cfg)
    ids = sorted(key for part in parts for key in part["ids"])
    if cfg["split"] != split or ids != plan["partitions"][split]["ids"]:
        raise ValueError("Use the baseline hard-panel capture schedule")
    if cfg["model"] != digest(ROOT / "phiramind/models/policy.onnx") or cfg["hand"] != plan["hand_sha256"]:
        raise ValueError("Wrong capture model")
    selected = {key: (folder / str(key), cfg) for key in REAL[split]}
    prepare_windows(root, selected, output, split, 768 if split == "train" else 384, workers, 16019)


def reduce_rendered(source, target):
    """Retain an evenly spaced tenth of each chart for the transfer stage."""
    src = arrays(source / "train")
    n = len(src[0]) // 10
    if len(src[0]) % 10 or not n:
        raise ValueError("Expected 320 rendered examples per chart")
    dest = target / "train"
    allocate(dest, n)
    for original, reduced in zip(src, writable(dest, n), strict=True):
        reduced[:] = original[::10]
        reduced.flush()
    (dest / "complete").write_text(f"{n}\n")
    (target / "val").symlink_to((source / "val").resolve(), target_is_directory=True)


def package(adapted, output):
    import onnx
    import torch

    from phiramind.network import export

    base = torch.load(INIT, map_location="cpu", weights_only=True)["model"]
    tuned = torch.load(adapted, map_location="cpu", weights_only=True)["model"]
    params = {k: torch.lerp(v, tuned[k], 0.5) if torch.is_floating_point(v) else v for k, v in base.items()}
    checkpoint = output / "hard16.pt"
    model = output / "hard16.onnx"
    torch.save(dict(model=params), checkpoint)
    export(checkpoint, model)
    graph = onnx.load(model)
    tag = graph.metadata_props.add()
    tag.key, tag.value = METADATA, TECHNIQUE
    onnx.checker.check_model(graph)
    onnx.save(graph, model)


def command(module, *options):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, options)], check=True)


def train(data, captures, atlas, out, workers):
    verified_plan()
    out.mkdir(parents=True, exist_ok=False)
    lock = out / "hard.jsonl"
    lock.write_bytes(subset())
    for split, n in (("val", 160), ("train", 320)):
        command(
            "phiramind.samples",
            data,
            "--manifest",
            lock,
            "--dest",
            out / "render",
            "--atlas",
            atlas,
            "--workers",
            workers,
            "--seed",
            16017,
            "--split",
            split,
            "--count",
            n,
            "--effects",
            "--decorations",
            "--shaders",
            "--fades",
            "--playable-only",
        )
    command(
        "phiramind.train",
        out / "render",
        out / "fit0",
        "--init",
        INIT,
        "--batch",
        96,
        "--epochs",
        5,
        "--lr",
        0.00009,
        "--seed",
        16018,
        "--log-every",
        80,
    )
    for split in ("val", "train"):
        recordings(captures, split, data, out / "experience", workers)
    reduce_rendered(out / "render", out / "trim")
    command(
        "phiramind.train",
        out / "trim",
        out / "fit1",
        "--experience",
        out / "experience",
        "--init",
        out / "fit0/best.pt",
        "--batch",
        96,
        "--epochs",
        4,
        "--lr",
        0.000085,
        "--seed",
        16020,
        "--log-every",
        40,
    )
    package(out / "fit1/best.pt", out)
    for name in ("experience", "render"):
        command(
            "phiramind.evaluate",
            out / "hard16.onnx",
            out / name / "val",
            out / f"{name}-val.json",
            "--thresholds",
            0.18,
            0.24,
            0.30,
            0.36,
            0.42,
            0.48,
            0.56,
            0.64,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="Prepared offline motion cache and packages")
    p.add_argument("captures", type=Path, help="Baseline capture folders under train and val")
    p.add_argument("out", type=Path)
    p.add_argument("--atlas", type=Path, default=Path("build/phira/assets/respack"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    train(args.data, args.captures, args.atlas, args.out, args.workers)
