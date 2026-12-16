"""Reconstruct the frozen Android experiment in a new directory without a checkout change."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import protocol
from .results import load

PATCH = protocol.PROTOCOL.with_name("reference.patch")
BEFORE_HANDS = protocol.PROTOCOL.with_name("before-hands.patch")
RESTORE = ("play.py", "screen.py", "vision.py")
PREVIOUS = (
    "phiramind/controller.py",
    "phiramind/dispatch.py",
    "phiramind/play.py",
    "scripts/protocol.py",
    "scripts/benchmark.py",
    "scripts/demo.py",
    "scripts/extra_validation.py",
    "scripts/offline_device.py",
)


def materialize(dest, *, patch=PATCH, validation=False):
    """Prepare a separate source tree, then require the original in-process lock."""
    dest = dest.resolve()
    if dest.exists():
        raise FileExistsError("Choose a new directory for the reference player")
    root = protocol.ROOT
    if any((root / name) in dest.parents for name in ("scripts", "phiramind")):
        raise ValueError("Choose a destination outside both source packages")
    with TemporaryDirectory() as temp:
        tree = Path(temp) / "reference"
        for name in ("phiramind", "scripts"):
            shutil.copytree(root / name, tree / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        panel = root / "experiments/validation"
        for file in (
            protocol.LOCK,
            protocol.PROTOCOL,
            root / "experiments/reader.npz",
            panel / "additional-plan.json",
            panel / "transfer-linked.json",
        ):
            dst = tree / file.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dst)
        # Restore the exact player that made the published validation
        # recordings. The earlier holdout also needs its own original patch.
        subprocess.run(
            ["git", "apply", "--no-index", *(f"--include={p}" for p in PREVIOUS), str(BEFORE_HANDS)],
            cwd=tree,
            check=True,
        )
        if not validation:
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--no-index",
                    *(f"--include=phiramind/{name}" for name in RESTORE),
                    str(patch.resolve()),
                ],
                cwd=tree,
                check=True,
            )
        plan = load(panel / "additional-plan.json" if validation else protocol.PROTOCOL)
        for folder, key in (("phiramind", "runtime_sha256"), ("scripts", "launcher_sha256")):
            for name, sha in plan[key].items():
                if protocol.digest(tree / folder / name) != sha:
                    raise ValueError(f"Unexpected reference source for {name}")
        test = (
            "import sys; from scripts.extra_validation import design,load,PLAN; "
            "sys.exit(0 if design() == load(PLAN) else 1)"
            if validation
            else "from scripts.protocol import check_lock,load,PROTOCOL; check_lock(load(PROTOCOL))"
        )
        subprocess.run(
            [sys.executable, "-c", test],
            cwd=tree,
            check=True,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tree, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def verify(plan):
    if plan != load(protocol.PROTOCOL) or not PATCH.is_file():
        protocol.check_lock(plan)
        return
    with TemporaryDirectory() as temp:
        materialize(Path(temp) / "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--validation", action="store_true", help="Restore the later validation player")
    args = parser.parse_args()
    materialize(args.destination, validation=args.validation)
    print("Verified frozen player", args.destination)
