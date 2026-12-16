"""Open our Blender export and check all rendered bone poses against its glTF."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .baked_audit import transforms, verify_skin
from .hand_export import TOOLS
from .surface_audit import build, evaluate, geometry, glb


def from_blender(doc, sample):
    data, names = sample["data"], sample["names"].tolist()
    # Swap the subject's left and right into the collision checker's
    # convention, undoing the reflection before applying its mirrored skin.
    out = np.empty((len(data), 2, 22, 12))
    for side, sign in enumerate((-1, 1)):
        basis = np.diag([sign, 1, 1])
        for i, idx in enumerate(doc["skins"][1 - side]["joints"]):
            name = doc["nodes"][idx]["name"]
            row = data[:, names.index(name)]
            out[:, side, i, :3] = (row[:, :, 3] @ basis.T) * 1000
            out[:, side, i, 3:] = (basis @ row[:, :, :3] @ basis.T).transpose(0, 2, 1).reshape(-1, 9)
    return out


def audit(path, blender):
    doc, read = glb(path.with_suffix(".glb"))
    verify_skin(doc, read)
    meta = doc["extras"]["phiramind"]
    clock, ref, peak, _ = transforms(doc, read, False)
    with TemporaryDirectory() as tmp:
        destination = Path(tmp) / "scene.npz"
        subprocess.run(
            [
                str(blender),
                "-b",
                "--disable-autoexec",
                str(path.resolve()),
                "--python-exit-code",
                "1",
                "--python",
                str(TOOLS / "sample_blender.py"),
                "--",
                str(destination),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        with np.load(destination) as sample:
            out = from_blender(doc, sample)
            if not (
                sample["fps"] == meta["fps"] and len(out) == math.ceil(meta["seconds"] * meta["fps"] - 1e-7)
            ):
                raise ValueError("Blender and glTF frame clocks disagree")
            movie = bool(sample["has_movie"])
        fixed = np.arange(len(out)) / meta["fps"]
        k = np.minimum(np.searchsorted(clock, fixed), len(clock) - 1)
        k = np.where(abs(clock[k] - fixed) < abs(clock[k - 1] - fixed), k, k - 1)
        if np.max(np.abs(clock[k] - fixed)) > 2e-5 or not np.isfinite(out).all():
            raise ValueError("Missing or invalid frame in source rig")
        delta = np.linalg.norm(out[:, :, :, :3] - ref[k, :, :, :3], axis=3)
        angular = np.linalg.norm(out[:, :, :, 3:] - ref[k, :, :, 3:], axis=3)
        report = evaluate(out, geometry(), build(Path(tmp)))
    return dict(
        scene=path.name,
        frames=len(out),
        bones=44,
        relative_movie=movie,
        peak_contacts=peak,
        intersections=int(np.count_nonzero(report[:, 0])),
        min_skin_z_mm=round(float(report[:, 1:].min()), 6),
        max_bone_error_mm=round(float(delta.max()), 7),
        max_rotation_matrix_error=round(float(angular.max()), 8),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--blender", default="blender")
    args = p.parse_args()
    result = audit(args.path, args.blender)
    print(json.dumps(result, indent=2))
    if (
        result["intersections"]
        or result["min_skin_z_mm"] < -0.05
        or result["max_bone_error_mm"] > 0.05
        or result["max_rotation_matrix_error"] > 0.001
    ):
        raise SystemExit("Inconsistent saved rig")
