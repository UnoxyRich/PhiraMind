"""Generate an original skinned right hand. Measurements below are in millimeters.

The volume is a smooth union of an asymmetric palm, forearm, pads and four
tapered fingers. Nails are curved over the actual distal surfaces. This script
runs only when changing the sculpture. Runtime viewers read the resulting GLB.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates
from skimage.measure import marching_cubes

WRIST = [0, -68, 0]
# MCP position, phalanx lengths to the center of the distal pad, pad radius.
DIGITS = [
    ("Index", [-24.1, -1.3, 0.2], [36, 22.7, 15.6], 5.55),
    ("Middle", [-7.1, 1.6, 0.8], [39.8, 25.9, 16.3], 5.8),
    ("Ring", [9.2, -1, 0], [37.3, 24.3, 15.8], 5.35),
    ("Little", [23.8, -8, -2.5], [30, 17, 13.4], 4.86),
]
THUMB = np.array([[-18, -54, -4], [-37.5, -32, -10], [-43, -8, -13], [-43, 11, -13]])
ORIGIN = np.array([-58, -247, -38])
EXTENT = np.array([48, 98, 38])
OUT = Path(__file__).resolve().parents[2] / "scripts/assets/hand.glb"


def ease(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bell(x, scale):
    return np.exp(-((x / scale) ** 2))


def vessels(x, y):
    # Shallow, tapered branches on the back of the hand. A wider colour
    # falloff surrounds the narrow ridge. All coordinates stay in bind space.
    line = 2.6 + 3.2 * np.sin((y + 19) * 0.075) + 1.1 * np.sin(y * 0.157)
    branch = line - 13.5 * ease(-48, -3, y) + 1.6 * np.sin((y + 48) * 0.14)
    lateral = line + 17 * ease(-60, -18, y) + 1.3 * np.sin((y + 60) * 0.183)
    return (
        bell(x - line, 1.65) * bell(y + 68, 43)
        + 0.84 * bell(x - branch, 1.31) * bell(y + 33, 21)
        + 0.75 * bell(x - lateral, 1.23) * bell(y + 39, 18)
        + 0.61 * bell(x + 11 + 3.25 * np.sin(0.08 * y), 1.43) * bell(y + 86, 28)
    )


def creases(lateral, t, a, b, rank):
    # Small nonparallel arcs at the two bending joints and over the MCP.
    u = lateral / 7.0
    p = t + 0.81 * u * u - 0.28 * np.sin(u * 2.5 + t * 0.4 + rank)
    return (
        0.94 * bell(p - a + 1.9, 0.57)
        + 0.75 * bell(p - a - 0.36, 0.49)
        + 0.46 * bell(p - a - 2.2, 0.48)
        + 0.87 * bell(p - a - b + 0.51, 0.59)
        + 0.52 * bell(p - a - b - 1.4, 0.54)
        + 0.45 * bell(p - 2.75, 0.88)
    ) * bell(u, 0.86)


def union(a, b, k):
    blend = np.maximum(k - np.abs(a - b), 0)
    return np.minimum(a, b) - blend * blend / (4 * k)


def profile(t, *knots):
    x, y = zip(*knots, strict=True)
    return PchipInterpolator(x, y)(np.clip(t, x[0], x[-1])).astype("f")


def ellipsoid(x, y, z, center, size):
    a, b, c = size
    return (
        np.sqrt(((x - center[0]) / a) ** 2 + ((y - center[1]) / b) ** 2 + ((z - center[2]) / c) ** 2) - 1
    ) * min(size)


def volume(step):
    # Taper the palm in both planes and subtly rotate the ulnar edge inward.
    x, y, z = np.ogrid[tuple(slice(a, b, step) for a, b in zip(ORIGIN, EXTENT, strict=True))]
    x, y, z = (v.astype("f") for v in (x, y, z))
    side = profile(
        y,
        (-235, 37),
        (-174, 33),
        (-108, 26.2),
        (-75, 24),
        (-62, 25.8),
        (-45, 28.5),
        (-26, 31.7),
        (-8, 32.9),
        (1, 31.5),
        (9, 26),
        (15, 14),
    )
    thick = profile(
        y,
        (-235, 31),
        (-189, 27),
        (-108, 17),
        (-70, 14.2),
        (-48, 14),
        (-26, 12.5),
        (-9, 11.3),
        (3, 9),
        (14, 5.3),
    )
    shape = 2 + 0.52 * ease(-80, -12, y)
    X = (x - 1.35 * bell(y + 35, 30) + 0.95 * bell(y, 18)) / side
    top = profile(y, (-235, 0), (-110, 1.4), (-70, 0), (-42, -1.1), (-18, -1), (9, -1.8))
    arch = -(2.3 * X**2 + 1.25 * X) * ease(-82, -6, y)
    # Extensor tendons converge as they approach the wrist.
    relief = np.zeros((len(x), y.shape[1], 1), dtype="f")
    for i, (_, base, _, _) in enumerate(DIGITS):
        target = base[0] * (0.40 + 0.60 * ease(-93, 1, y)) + 0.64 * np.cos(0.064 * y + i * 2)
        relief += 1.11 * bell(x - target, 2.29) * bell(y + 32, 35)
        relief += 1.74 * bell(x - target, 5.23) * bell(y - base[1] + 1.6, 7.9)
    relief += 1.35 * bell(x - 18, 4) * bell(y + 71, 6) + 0.75 * bell(x + 18, 5) * bell(y + 76, 8)
    relief += 0.49 * vessels(x, y)
    relief += 0.48 * bell(x + 7.1, 4) * bell(y + 85, 28)
    # Break the dorsal wrist fold around the extensor tendons. A single
    # straight groove all the way across looks like a separate glove cuff.
    fold = y + 67 + 0.006 * x * x - 0.53 * np.sin(x * 0.19)
    relief -= 0.115 * bell(fold, 1.52) * bell(x - 7, 12)
    relief -= 0.082 * bell(fold + 2.2 + 0.13 * x, 1.26) * bell(x + 10, 9)
    Z = (z - top - arch - relief * ease(1, 8, z)) / thick
    edge = np.minimum(y + 237, 11.7 - y - 0.0075 * (x + 5) ** 2)
    field = ((np.abs(X) ** shape + np.abs(Z) ** shape) ** (1 / shape) - 1) * thick
    # Round the distal web and close the cut end of the forearm.
    field = -union(-field, edge, 5.9)
    for center, size, k in [
        ((-15, -40, -9), (16.8, 28, 9.1), 7.8),
        ((16, -38, -8), (13.4, 26.5, 8.4), 7.3),
        ((-9, -6, -7), (23, 13, 6), 5.5),
        ((-19, -15, -3), (12.5, 23, 10), 6),
        ((20, -10, -4), (11.9, 15, 9.8), 6),
    ]:
        field = union(field, ellipsoid(x, y, z, center, size), k)
    for rank, (_, base, lengths, pad) in enumerate(DIGITS):
        a, b, c = lengths
        h = a + b + c
        t = y - base[1]
        f = pad / 5.55
        # A side crease at each interphalangeal joint and a fuller finger pad.
        r = (
            profile(
                t,
                (-14, 9.0),
                (0, 8.0),
                (8, 7.46),
                (14, 7.03),
                (0.61 * a, 6.85),
                (a - 4, 6.97),
                (a, 7.22),
                (a + 5, 6.59),
                (a + b - 4, 5.79),
                (a + b, 5.98),
                (a + b + 3.6, 5.47),
                (h - 4, 5.53),
                (h, 5.55),
            )
            * f
        )
        r -= 0.16 * bell(t - a - 1, 0.78) + 0.12 * bell(t - a + 2, 0.82) + 0.14 * bell(t - a - b, 0.94)
        axial = np.maximum(np.maximum(-t - 6, t - h), 0)
        # Round the distal pads around the very same sphere that lands on
        # the glass. Keep the fullness of the pulp just behind the tip.
        pulp = 1 - ease(h - 7, h - 1.2, t)
        mid = base[2] + 0.44 * bell(t - a, 5) - 0.37 * bell(t - h + 6, 4.5) * pulp
        ratio = 1 + pulp * (0.045 + 0.077 * bell(t - a, 6) + 0.11 * bell(t - h + 6, 5))
        lateral = x - base[0] - (0.39 - 0.21 * rank) * bell(t - a + 5, 12)
        bend = 0.31 * creases(lateral, t, a, b, rank)
        cross = (z - mid + bend * ease(0, 4, z)) / ratio
        taper = 1 + 0.022 * bell(t - a, 5) + 0.008 * bell(t - 24, 10)
        shaft = np.sqrt((lateral / taper) ** 2 + cross**2 + axial**2) - r
        field = union(field, shaft, 0.33 + 3.94 * (1 - ease(3, 15, t)))
    # Oblique thumb and the first web between it and the index finger.
    for i, (a, b) in enumerate(zip(THUMB[:-1], THUMB[1:], strict=True)):
        axis = b - a
        dx, dy, dz = x - a[0], y - a[1], z - a[2]
        u = np.clip((dx * axis[0] + dy * axis[1] + dz * axis[2]) / float(axis @ axis), 0, 1).astype("f")
        radii = [12.2, 9.6, 7.48, 6.68]
        radius = radii[i] + u * (radii[i + 1] - radii[i])
        if i == 2:
            radius = radius - 0.6 * bell(u - 0.34, 0.19) + 0.22 * bell(u - 0.77, 0.11)
        thumb = (
            np.sqrt((dx - u * axis[0]) ** 2 + (dy - u * axis[1]) ** 2 + (dz - u * axis[2]) ** 2) - radius
        )
        field = union(field, thumb, [8, 4, 1.25][i])
    return field.astype("f")


def skeleton():
    # All bind frames have identical axes. Translations encode the bone lengths.
    nodes = [("Palm", -1, WRIST), ("Forearm", 0, WRIST)]
    for name, base, lengths, _ in DIGITS:
        x, y, z = base
        for j, (label, offset) in enumerate(
            zip(["MCP", "PIP", "DIP", "Pad"], [0, *np.cumsum(lengths)], strict=True)
        ):
            nodes.append((name + "." + label, len(nodes) - 1 if j else 0, [x, y + float(offset), z]))
    for j, (label, base) in enumerate(zip(["CMC", "MCP", "IP", "Pad"], THUMB, strict=True)):
        nodes.append(("Thumb." + label, len(nodes) - 1 if j else 0, base.tolist()))
    return nodes


def weights(points):
    x, y, z = points.T
    w = np.zeros((len(x), len(skeleton())))
    arm = 1 - ease(-90, -48, y)
    # A spatial separation plane keeps the web flexible at the thumb root.
    thumb = (1 - ease(-34, -22, x + 0.32 * (z + 3) - np.maximum(-y - 23, 0) * 0.35)) * ease(-61, -37, y)
    thumb = np.maximum(thumb, 1 - ease(7.42, 13.8, np.hypot(x + 43, z + 13))) * ease(-62, -34, y)
    # At the open first web, keep the edge of the index independent of an
    # opposing thumb. Distance to its phalanx separates the two skin islands.
    thumb_zone = 1 - ease(8.0, 11.6, np.hypot(x + 43, z + 13))
    thumb += ease(-28, -10, y) * (thumb_zone - thumb)
    thumb *= 1 - ease(18, 24, y)
    pip = ease(-41, -23, y)
    end = ease(-15, -1, y)
    w[:, 18] = thumb * (1 - pip)
    w[:, 19] = thumb * (pip - end)
    w[:, 20] = thumb * end
    w[:, 1] = arm
    q = (1 - thumb - arm).clip(0, 1)
    # Blend across the palm but keep adjacent distal bones independent.
    # Otherwise even a small cross-weight stretches the side of a knuckle.
    breadth = 7.6 - 6.95 * ease(-3, 19, y)
    distances = np.array([(x - d[1][0]) ** 2 for d in DIGITS])
    dist = np.exp(-(distances - distances.min(axis=0)) / breadth**2)
    dist /= dist.sum(axis=0)
    for i, (_, base, (a, b, _), _) in enumerate(DIGITS):
        t = y - base[1]
        amt = q * dist[i] * ease(-12, 14, t)
        pip = ease(a - 8, a + 8, t)
        dip = ease(a + b - 6.8, a + b + 6.8, t)
        w[:, 2 + 4 * i] = amt * (1 - pip)
        w[:, 3 + 4 * i] = amt * (pip - dip)
        w[:, 4 + 4 * i] = amt * dip
    w[:, 0] = (1 - w.sum(axis=1)).clip(0, 1)
    pick = w.argsort(axis=1)[:, -4:][:, ::-1]
    amount = np.take_along_axis(w, pick, axis=1)
    # Truncate the Gaussian tails before encoding joint IDs. Tiny doubles
    # underflow to zero in float32 and must point at the zero joint in glTF.
    amount[amount < 1e-7] = 0
    return pick.astype("u1"), amount / amount.sum(axis=1)[:, None]


def colors(verts, normals):
    """Diffuse albedo with warmer pads and creases, in linear display RGB."""
    x, y, z = verts.T
    rose = np.zeros_like(x)
    folds = np.zeros_like(x)
    for rank, (_, base, (a, b, c), _) in enumerate(DIGITS):
        t = y - base[1]
        side = bell(x - base[0], 9)
        rose += side * (
            0.53 * bell(t, 10)
            + 0.75 * bell(t - a, 7)
            + 0.62 * bell(t - a - b, 5)
            + 0.87 * bell(t - a - b - c, 8)
        )
        folds += creases(x - base[0], t, a, b, rank) * ease(-3, 1, z)
    rose += 0.4 * bell(x + 43, 9) * bell(y, 15)
    rose += 0.22 * np.clip(-normals[:, 2], 0, 1)
    col = np.array([231, 173, 141], float) - rose[:, None] * [1, 25, 14]
    col -= folds[:, None] * np.array([18, 22, 18])
    col += (vessels(x, y) * ease(3, 11, z))[:, None] * [-13.2, 0.81, 4.7]
    col -= (bell(y - 8, 10) * (1 - np.abs(normals[:, 2])) ** 2)[:, None] * [21, 24, 23]
    blotch = np.sin(x * 0.36 + z * 0.2) * np.cos(0.45 * y + np.sin(0.73 * x))
    col += blotch[:, None] * [1.4, 2.2, 1.8]
    col += 4.5 * bell(x + 9, 9)[:, None] * bell(y + 87, 60)[:, None] * [-0.78, 0.35, 0.56]
    col += np.sin(x * 0.86 + y * 0.47 + z)[:, None] * 0.82
    return (np.clip(col / 255, 0, 1) ** 2.2).astype("f")


def plate(u, v, ring, field, step, base, r, across, outward):
    t = (v * 1.01 - 0.68 + 0.042 * u * u) * r
    slide = u * r * (0.739 + 0.054 * v)
    offset = base + np.outer(slide, across) + np.outer(t, [0, 1, 0])
    lo = np.zeros_like(t)
    hi = lo + 1.9 * r
    for _ in range(12):
        mid = (lo + hi) * 0.5
        p = offset + np.outer(mid, outward)
        f = map_coordinates(field, ((p - ORIGIN) / step).T, order=1)
        lo = np.where(f < 0, mid, lo)
        hi = np.where(f >= 0, mid, hi)
    depth = lo + 0.12 + 0.34 * (1 - ring**2) - 0.25 * ease(0.94, 1, ring)
    pos = offset + np.outer(depth, outward)
    srgb = np.tile([243.0, 175.0, 161.0], (len(t), 1))
    srgb += np.outer((1 - ease(-0.78, -0.57, v - 0.29 * u * u)) * bell(u, 0.75), [6, 42, 40])
    srgb -= np.outer(ring**4, [8, 15, 14])
    tip = ease(0.72, 0.82, v + 0.095 * u * u)
    srgb += np.outer(tip, [9, 51, 44])
    return pos, np.clip(srgb / 255, 0, 1) ** 2.2


def nails(field, step):
    plates = []
    # The thumb nail faces to the side instead of sharing the fingernail plane.
    tips = [(np.array(b) + [0, sum(lengths), 0], r, 0.0) for _, b, lengths, r in DIGITS]
    tips.append((THUMB[-1].astype(float), 6.68, -1.10))
    for i, (base, r, rot) in enumerate(tips):
        outward = np.array([np.sin(rot), 0, np.cos(rot)])
        across = np.array([np.cos(rot), 0, -np.sin(rot)])

        steps = 48
        theta = np.arange(steps) * (2 * np.pi / steps)
        ring = np.repeat([0.08, 0.24, 0.4, 0.55, 0.65, 0.75, 0.82, 0.885, 0.94, 0.96, 0.98, 1.0], steps)
        a = np.tile(theta, len(ring) // steps)
        u = ring * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.67
        v = ring * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.76
        p, c = plate(u, v, ring, field, step, base, r, across, outward)
        faces = []
        for j in range(1, steps - 1):
            faces.append([0, j, j + 1])
        for j in range(len(ring) - steps):
            n = j + 1 if (j + 1) % steps else j - steps + 1
            faces.extend(((j, j + steps, n + steps), (j, n + steps, n)))
        plate_geo = trimesh.Trimesh(p, faces, process=False)
        ids = np.zeros((len(p), 4), "u1")
        ids[:, 0] = 4 + 4 * i
        ws = np.zeros_like(ids, dtype="f")
        ws[:, 0] = 1
        plates.append((p, plate_geo.vertex_normals, c, ids, ws, np.array(faces)))
    n = 0
    indices = []
    for v, *_, tri in plates:
        indices.append(tri + n)
        n += len(v)
    return [np.concatenate(values) for values in list(zip(*plates, strict=True))[:5]] + [
        np.concatenate(indices)
    ]


def surface(field, step, target):
    verts, faces, _, _ = marching_cubes(field, level=0, spacing=(step,) * 3, allow_degenerate=False)
    verts = verts + ORIGIN
    verts, faces = fast_simplification.simplify(verts, faces, target_count=target, agg=5)
    geo = trimesh.Trimesh(verts, faces, process=True)
    if geo.volume < 0:
        geo.invert()
    geo.update_faces(geo.nondegenerate_faces())
    geo.remove_unreferenced_vertices()
    trimesh.smoothing.filter_taubin(geo, lamb=0.53, nu=0.45, iterations=6)
    verts = np.asarray(geo.vertices)
    normals = geo.vertex_normals
    ids, ws = weights(verts)
    print(f"Skin: {len(verts):,} vertices, {len(geo.faces):,} triangles. Closed: {geo.is_watertight}")
    return verts, normals, colors(verts, normals), ids, ws, geo.faces


def gltf_xyz(v):
    return np.stack((v[..., 0], v[..., 2], -v[..., 1]), axis=-1)


class Model:
    def __init__(self):
        self.data = bytearray()
        self.doc = dict(
            asset={"version": "2.0", "generator": "PhiraMind · procedural hand"},
            scene=0,
            scenes=[{"nodes": [0, 1]}],
            nodes=[],
            meshes=[],
            materials=[],
            skins=[],
            buffers=[{}],
            bufferViews=[],
            accessors=[],
        )

    def add(self, v, kind, dtype, target=None, bounds=False, normalized=False):
        v = np.asarray(v, dtype=dtype)
        view = dict(buffer=0, byteOffset=len(self.data), byteLength=v.nbytes)
        if target:
            view["target"] = target
        self.data.extend(v.tobytes())
        self.data.extend(b"\0" * (-len(self.data) % 4))
        self.doc["bufferViews"].append(view)
        item = dict(
            bufferView=len(self.doc["bufferViews"]) - 1,
            type=kind,
            count=len(v),
            componentType={"<f4": 5126, "<u2": 5123, "u1": 5121, "<u4": 5125}[dtype],
        )
        if bounds:
            item.update(min=v.min(axis=0).tolist(), max=v.max(axis=0).tolist())
        if normalized:
            item["normalized"] = True
        self.doc["accessors"].append(item)
        return len(self.doc["accessors"]) - 1

    def build(self, skin, nail):
        doc = self.doc
        nodes = skeleton()
        rig = []
        inv = []
        for index, (name, parent, pt) in enumerate(nodes):
            base = np.array(pt, dtype=float)
            position = gltf_xyz(base) * 0.001
            local = base - nodes[parent][2] if parent >= 0 else base
            bone = dict(name=name, translation=(gltf_xyz(local) * 0.001).tolist())
            kids = [j + 1 for j, joint in enumerate(nodes) if joint[1] == index]
            if kids:
                bone["children"] = kids
            rig.append(bone)
            matrix = np.eye(4)
            matrix[:3, 3] = -position
            inv.append(matrix.T.flatten())
        doc["nodes"] = [dict(name="Right hand", mesh=0, skin=0), *rig]
        doc["skins"] = [
            dict(
                name="Right",
                skeleton=1,
                joints=list(range(1, 1 + len(nodes))),
                inverseBindMatrices=self.add(inv, "MAT4", "<f4"),
            )
        ]
        doc["extras"] = {"nodes": nodes, "digits": DIGITS, "thumb": THUMB.tolist()}
        primitives = []
        for i, (pos, norm, col, joints, weights, idx) in enumerate([skin, nail]):
            attrs = dict(
                POSITION=self.add(gltf_xyz(pos) * 0.001, "VEC3", "<f4", 34962, True),
                NORMAL=self.add(gltf_xyz(norm), "VEC3", "<f4", 34962),
                COLOR_0=self.add(
                    np.rint(np.column_stack((col, np.ones(len(col)))) * 255),
                    "VEC4",
                    "u1",
                    34962,
                    normalized=True,
                ),
                JOINTS_0=self.add(np.where(weights > 0, joints, 0), "VEC4", "u1", 34962),
                WEIGHTS_0=self.add(weights, "VEC4", "<f4", 34962),
            )
            indices = self.add(idx.flatten(), "SCALAR", "<u2" if len(pos) < 65535 else "<u4", 34963)
            primitives.append(dict(attributes=attrs, indices=indices, material=i))
            doc["materials"].append(
                dict(
                    name=("Skin", "Nails")[i],
                    doubleSided=bool(i),
                    pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=(0.54, 0.34)[i]),
                )
            )
        doc["meshes"] = [dict(name="Articulated hand", primitives=primitives)]

    def write(self, file):
        self.doc["buffers"][0]["byteLength"] = len(self.data)
        js = json.dumps(self.doc, allow_nan=False, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        file.parent.mkdir(exist_ok=True, parents=True)
        with file.open("wb") as stream:
            stream.write(
                struct.pack("<4s4I", b"glTF", 2, 28 + len(js) + len(self.data), len(js), 0x4E4F534A)
            )
            stream.write(js)
            stream.write(struct.pack("<2I", len(self.data), 0x004E4942))
            stream.write(self.data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--step", type=float, default=0.43)
    p.add_argument("--faces", type=int, default=64700)
    args = p.parse_args()
    f = volume(args.step)
    m = Model()
    m.build(surface(f, args.step, args.faces), nails(f, args.step))
    m.write(args.out)
    print(args.out.name, args.out.stat().st_size)


if __name__ == "__main__":
    main()
