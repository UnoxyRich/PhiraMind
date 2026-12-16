"""Validate the animated glTF after export, including between rotation keys.

This path deliberately has no dependency on the controller, the JavaScript
pose evaluator or the original touch log. It reads the baked local transforms
and composes both skeletons with the interpolation specified by glTF.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .hand_view import ASSETS
from .results import digest
from .surface_audit import build, evaluate, geometry, glb, pad_height


def verify_skin(doc, read):
    """Require the same right skin and its exact X reflection on the left."""
    source, reference = glb(ASSETS / "hand.glb")
    for h, sign in enumerate((1, -1)):
        skin = doc["skins"][h]
        if skin["name"] != ("Right", "Left")[h] or len(skin["joints"]) != 22:
            raise ValueError("Unknown skeleton")
        base = reference(source["skins"][0]["inverseBindMatrices"]).copy()
        base[:, 12] *= sign
        if not np.array_equal(read(skin["inverseBindMatrices"]), base):
            raise ValueError("Bind matrices differ from hand mesh")
        for p, q in zip(doc["meshes"][h]["primitives"], source["meshes"][0]["primitives"], strict=True):
            for key in ("POSITION", "JOINTS_0", "WEIGHTS_0"):
                value = reference(q["attributes"][key]).copy()
                if key == "POSITION":
                    value[:, 0] *= sign
                if not np.array_equal(value, read(p["attributes"][key])):
                    raise ValueError("Unexpected skin or vertex weights")
            tri = reference(q["indices"]).reshape(-1, 3)
            if h:
                tri = tri[:, [0, 2, 1]]
            if not np.array_equal(tri, read(p["indices"]).reshape(-1, 3)):
                raise ValueError("Unexpected triangle winding")


def matrices(q):
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.column_stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ]
    ).reshape(-1, 3, 3)


def interpolate(sampler, read, clock, rotation):
    keys = read(sampler["input"]).ravel().astype(float)
    values = read(sampler["output"]).astype(float)
    if len(keys) != len(values) or np.any(np.diff(keys) <= 0):
        raise ValueError("Invalid time series")
    before = np.clip(np.searchsorted(keys, clock, side="right") - 1, 0, len(keys) - 1)
    if sampler["interpolation"] == "STEP" or len(keys) == 1:
        return values[before]
    if sampler["interpolation"] != "LINEAR":
        raise ValueError("Unsupported interpolation")
    a = np.minimum(before, len(keys) - 2)
    f = np.clip((clock - keys[a]) / (keys[a + 1] - keys[a]), 0, 1)[:, None]
    u, v = values[a], values[a + 1]
    if not rotation:
        return u + f * (v - u)
    # Shortest-arc spherical interpolation of local quaternions.
    dot = (u * v).sum(axis=1, keepdims=True)
    v = np.where(dot < 0, -v, v)
    angle = np.arccos(np.clip(np.abs(dot), 0, 1))
    return (1 - f) * np.sinc((1 - f) * angle / np.pi) * u + f * np.sinc(f * angle / np.pi) * v


def transforms(doc, read, midpoints=True):
    (animation,) = doc["animations"]
    nodes = doc["nodes"]
    keys = read(animation["samplers"][0]["input"]).ravel().astype(float)
    clock = np.sort(np.r_[keys, (keys[:-1] + keys[1:]) / 2]) if midpoints else keys
    parents = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    curves = {}
    for channel in animation["channels"]:
        target = channel["target"]
        sampler = animation["samplers"][channel["sampler"]]
        field = target["path"]
        curves[target["node"], field] = interpolate(sampler, read, clock, field == "rotation")

    def value(index, field, default):
        if (index, field) in curves:
            return curves[index, field]
        static = nodes[index].get(field, default)
        return np.broadcast_to(static, (len(clock), len(static)))

    world = {}

    def resolve(index):
        if index in world:
            return world[index]
        if not np.all(value(index, "scale", [1, 1, 1]) == 1) or "matrix" in nodes[index]:
            raise ValueError("Bone lengths would change")
        pos = value(index, "translation", [0, 0, 0])
        orient = matrices(value(index, "rotation", [0, 0, 0, 1]))
        if index in parents:
            pp, pr = resolve(parents[index])
            pos = pp + np.einsum("nij,nj->ni", pr, pos)
            orient = pr @ orient
        world[index] = pos, orient
        return pos, orient

    out = np.empty((len(clock), 2, 22, 12), dtype="<f8")
    errors = []
    active = np.zeros(len(clock), dtype=int)
    names = {n["name"]: i for i, n in enumerate(nodes)}
    for h, sign in enumerate((-1, 1)):
        basis = np.array([[sign, 0, 0], [0, 0, -1], [0, 1, 0]])
        side = ("Left", "Right")[h]
        for i, index in enumerate(doc["skins"][1 - h]["joints"]):
            pos, rot = resolve(index)
            out[:, h, i, :3] = (pos @ basis.T) * 1000
            out[:, h, i, 3:] = (basis @ rot @ basis.T).transpose(0, 2, 1).reshape(-1, 9)
            if i not in (5, 9, 13, 17):
                continue
            finger = nodes[index]["name"].split(".")[0]
            marker = names.get(f"{side} {finger} contact")
            if marker is None:
                continue
            down = value(marker, "scale", [1, 1, 1])[:, 0] > 0.5
            active += down
            ring = value(marker, "translation", [0, 0, 0])
            delta = (pos[down] - ring[down])[:, [0, 2]]
            errors.extend(np.linalg.norm(delta, axis=1) * 1000)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite bone matrix")
    return clock, out, int(active.max()), max(errors, default=0.0)


def audit(path, *, midpoints=True):
    doc, read = glb(path)
    verify_skin(doc, read)
    clock, bones, peak, error = transforms(doc, read, midpoints)
    with TemporaryDirectory() as tmp:
        result = evaluate(bones, geometry(), build(Path(tmp)))
    bad = np.flatnonzero(result[:, 0])
    return dict(
        file=path.name,
        sha256=digest(path),
        samples=len(clock),
        midpoints=midpoints,
        peak_contacts=peak,
        max_marker_error_mm=round(float(error), 6),
        min_skin_z_mm=round(float(result[:, 1:].min()), 6),
        max_planted_skin_distance_mm=pad_height(bones, result),
        intersections=len(bad),
        examples=[dict(seconds=round(float(clock[i]), 6), pair=int(result[i, 0])) for i in bad[:8]],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("glb", type=Path)
    p.add_argument("--keys-only", action="store_true")
    args = p.parse_args()
    report = audit(args.glb, midpoints=not args.keys_only)
    print(json.dumps(report, indent=2))
    if (
        report["intersections"]
        or report["min_skin_z_mm"] < -0.05
        or report["max_marker_error_mm"] > 0.05
        or report["max_planted_skin_distance_mm"] > 0.08
    ):
        raise SystemExit("Inconsistent exported motion")
