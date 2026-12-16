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
RESTORE = ("play.py", "screen.py", "vision.py")


def materialize(dest, *, patch=PATCH):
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
        for file in (protocol.LOCK, protocol.PROTOCOL, root / "experiments/reader.npz"):
            dst = tree / file.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dst)
        # Apply just the three tracked source files. The caller's working copy
        # and index are never targets of this command.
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
        plan = load(protocol.PROTOCOL)
        for name, sha in plan["runtime_sha256"].items():
            if protocol.digest(tree / "phiramind" / name) != sha:
                raise ValueError(f"Unexpected reference source for {name}")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from scripts.protocol import check_lock,load,PROTOCOL; check_lock(load(PROTOCOL))",
            ],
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
    args = parser.parse_args()
    materialize(args.destination)
    print("Verified frozen player", args.destination)
