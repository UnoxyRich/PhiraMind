"""Compare inset gameplay detection on one diagnostic validation song."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .extra_validation import PANEL, PLAN
from .offline_device import launch
from .protocol import check_device
from .results import digest, load, read_design


def check_source(tree, hashes, variant):
    for directory, keys in (
        ("phiramind", hashes["runtime_sha256"]),
        ("scripts", hashes["launcher_sha256"]),
    ):
        for name, expected in keys.items():
            if digest(tree / directory / name) != (variant if name == "play.py" else expected):
                raise ValueError(f"Unexpected source {name}")


def compare(args):
    plan = load(PANEL / "bright/plan.json")
    cfg = load(PLAN)
    chart = str(plan["id"])
    if plan["id"] not in cfg["ids"] or cfg["settings"]["split"] != "val":
        raise ValueError("Diagnostic chart must be in the additional validation split")
    pairs = (("reference", args.reference), ("candidate", args.candidate))
    for name, tree in pairs:
        check_source(tree, cfg, plan[name])
        if (args.captures / f"bright-{name}").exists():
            raise FileExistsError("Use a fresh directory for the paired comparison")
    with launch(args.work.resolve(), args.port, args.apk) as serial:
        check_device(serial)
        for name, tree in pairs:
            out = args.captures.resolve() / f"bright-{name}"
            print("Running", name, plan[name], flush=True)
            check_source(tree, cfg, plan[name])
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.benchmark",
                    str(args.data.resolve()),
                    str(out),
                    "--serial",
                    serial,
                    "--fixed",
                    "--details",
                    "--hands",
                    "--width-mm",
                    "210",
                    "--fingers",
                    "8",
                    "--ids",
                    chart,
                ],
                cwd=tree,
                env=dict(os.environ, ANDROID_SERIAL=serial),
                check=True,
            )
            settings, shards = read_design(out)
            if settings != dict(cfg["settings"], shards=1) or [s["ids"] for s in shards] != [[plan["id"]]]:
                raise ValueError("Different diagnostic settings")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "captures", "reference", "candidate"):
        p.add_argument(key, type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--port", type=int, default=5588)
    p.add_argument("--apk", type=Path)
    compare(p.parse_args())
