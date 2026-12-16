"""Skin the actual GLB. Look for intersecting triangles across both hands and separate fingers."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phiramind.body import MODEL, RADII

from .hand_view import ASSETS, sessions
from .results import digest

TOOLS = ASSETS.parents[1] / "tools/biomechanics"


def glb(path):
    """Read tightly packed accessors written by our sculptor and motion exporter."""
    raw = path.read_bytes()
    if struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
        raise ValueError("Unexpected binary glTF header")
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + n])

    def read(i):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        dtype = {5126: "<f4", 5123: "<u2", 5121: "u1", 5125: "<u4"}[a["componentType"]]
        return np.frombuffer(
            raw,
            dtype,
            count=width * a["count"],
            offset=28 + n + view.get("byteOffset", 0) + a.get("byteOffset", 0),
        ).reshape(-1, width)

    return doc, read


def geometry(path=ASSETS / "hand.glb"):
    doc, read = glb(path)
    origin = np.array([r[2] for r in doc["extras"]["nodes"]], dtype="d")
    vertices = []
    faces = []
    joints = []
    weights = []
    for p in doc["meshes"][0]["primitives"]:
        a = p["attributes"]
        pts = read(a["POSITION"])[:, [0, 2, 1]].astype("d") * [1000, -1000, 1000]
        idx = read(a["JOINTS_0"]).astype("i")
        wt = read(a["WEIGHTS_0"]).astype("d")
        tri = read(p["indices"]).astype("i").reshape(-1, 3)
        if (
            origin.shape != (22, 3)
            or idx.shape != wt.shape
            or idx.shape != (len(pts), 4)
            or idx.max() >= len(origin)
            or tri.max() >= len(pts)
            or tri.min() < 0
            or not np.allclose(wt.sum(axis=1), 1)
            or np.any(np.diff(wt, axis=1) > 0)
            or not np.all(np.isfinite(pts))
        ):
            raise ValueError("Invalid skin weights or indices")
        zone = np.zeros(len(pts), dtype=int)
        for d in range(5):
            first = 2 + d * 4
            group = np.sum(wt * ((idx >= first) & (idx < first + 4)), axis=1)
            # One continuous membrane across the palm and the very base
            # of each finger. Include the entire free skin beyond it.
            y = origin[first, 1] + 12 if d < 4 else -25
            zone[(group > 0.90) & (pts[:, 1] > y)] = d + 1
        z = zone[tri]
        classes = np.where(z.min(1) == z.max(1), z[:, 0], 0)
        faces.append(np.column_stack([tri + sum(map(len, vertices)), classes]).astype("i"))
        vertices.append(pts)
        joints.append(idx)
        weights.append(wt)
    return [
        np.ascontiguousarray(a)
        for a in (np.vstack(vertices), np.vstack(faces), np.vstack(joints), np.vstack(weights), origin)
    ]


def evaluate(bones, geom, lib):
    m, n = map(len, geom[:2])
    out = np.zeros((len(bones), 13))
    lib.check(m, n, len(bones), *[ctypes.c_void_p(a.ctypes.data) for a in [*geom, bones, out]])
    return out


def pad_height(bones, report):
    """Distance from the glass to the lowest skin vertex on each planted digit."""
    centers = bones.reshape(-1, 2, 22, 12)[:, :, [5, 9, 13, 17], 2]
    on_glass = np.abs(centers - RADII) < 1e-5
    skin = report[:, 1:].reshape(-1, 2, 6)[:, :, 1:5]
    return round(float(np.max(np.abs(skin[on_glass]), initial=0.0)), 6)


def build(tmp):
    name = tmp / "surface.so"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(TOOLS / "surface.cpp"),
            "-o",
            str(name),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(name))
    lib.check.restype = None
    lib.check.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 7
    return lib


def inspect(record, geom, lib, tmp, options):
    key = record["key"]
    path = tmp / (key + ".raw")
    try:
        subprocess.run(
            ["node", str(TOOLS / "sample.mjs"), str(path), json.dumps(options)],
            input=json.dumps(record),
            text=True,
            check=True,
        )
        frames = np.fromfile(path, dtype=np.float64).reshape(-1, 531)
    finally:
        path.unlink(missing_ok=True)
    if not len(frames) or not np.isfinite(frames).all():
        raise ValueError("Invalid rig frames")
    bones = np.ascontiguousarray(frames[:, 3:])
    check = evaluate(bones, geom, lib)
    results = np.flatnonzero(check[:, 0])
    examples = [dict(t=round(float(frames[i, 0]), 6), pair=int(check[i, 0])) for i in results[:8]]
    return dict(
        key=key,
        recorded=bool(record["replay"].get("pose")),
        frames=len(check),
        intersections=len(results),
        examples=examples,
        min_skin_z_mm=round(float(check[:, 1:].min()), 5),
        max_planted_skin_distance_mm=pad_height(bones, check),
        min_capsule_gap_mm=round(float(frames[:, 1].min()), 5),
        adjusted_interpolations=int(frames[:, 2].sum()),
    )


def audit(records, *, fps=60, start=None, seconds=None, workers=1):
    if not records:
        raise ValueError("No sessions selected")
    opts = dict(fps=fps, start=start, seconds=seconds)
    mesh = geometry()
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        lib = build(tmp)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            reports = list(executor.map(lambda r: inspect(r, mesh, lib, tmp, opts), records))
    return dict(
        sampling=opts,
        mesh_sha256=digest(ASSETS / "hand.glb"),
        kernel_sha256=digest(MODEL),
        triangles_per_hand=len(mesh[1]),
        frames=sum(r["frames"] for r in reports),
        intersections=sum(r["intersections"] for r in reports),
        runs=reports,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", nargs="+")
    parser.add_argument("--all", action="store_true", help="Include all archived benchmark replays")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--start", type=float)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    records = sessions(featured=not args.all and not args.sessions)
    if args.sessions:
        by_key = {r["key"]: r for r in records}
        records = [by_key[k] for k in args.sessions]
    result = audit(records, fps=args.fps, start=args.start, seconds=args.seconds, workers=args.workers)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text, end="")
    if any(
        r["intersections"] or r["min_skin_z_mm"] < -0.05 or r["max_planted_skin_distance_mm"] > 0.08
        for r in result["runs"]
    ):
        raise SystemExit("Detected a skin crossing or a pad below the glass tolerance")


if __name__ == "__main__":
    main()
