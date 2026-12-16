// Bake our live hand solver into ordinary, editable glTF animations.
// Model coordinates are mm, +Z up. glTF is metres, +Y up. Both skins have
// positive determinants, including the reflected left hand, for DCC import.
import { readFileSync, writeFileSync } from "node:fs";
import { T, file, hand, compile } from "./engine.mjs";
const [destination, options] = process.argv.slice(2);
const { start, seconds, fps, contacts = true } = JSON.parse(options);
const record = JSON.parse(readFileSync(0, "utf8"));
const motion = compile(record);
const begin = start ?? Math.max(0, motion.gestures[0].time - 0.6);
const stop = Math.min(motion.duration, seconds == null ? motion.gestures.at(-1).end + 0.6 : begin + seconds);
if (!(begin >= 0 && stop > begin && Number.isInteger(fps) && fps >= 1 && fps <= 240))
  throw Error("Choose a valid time span within the replay and an integer 1–240 fps.");

const jsonEnd = 20 + file.readUInt32LE(12);
const doc = JSON.parse(file.subarray(20, jsonEnd));
const binary = file.subarray(jsonEnd + 8);
const parts = [binary];
let length = binary.length;
const round4 = (n) => (n + 3) & ~3;
const sizes = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const types = new Map([
  [Float32Array, 5126],
  [Uint16Array, 5123],
  [Uint32Array, 5125],
]);
const targetVertex = 34962,
  targetIndices = 34963;
const read = (index) => {
  const a = doc.accessors[index];
  const v = doc.bufferViews[a.bufferView];
  const buffer = binary.subarray(v.byteOffset, v.byteOffset + v.byteLength);
  const Ctor = [...types].find(([, id]) => id === a.componentType)[0];
  return new Ctor(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + v.byteLength));
};
function add(data, type, target, bounds = false) {
  const stride = sizes[type];
  const view = { buffer: 0, byteOffset: length, byteLength: data.byteLength };
  if (target) view.target = target;
  const componentType = types.get(data.constructor);
  if (!componentType || !stride || !data.length || data.length % stride) throw Error("Invalid GLB accessor");
  const a = { type, componentType, count: data.length / stride, bufferView: doc.bufferViews.push(view) - 1 };
  if (bounds) {
    a.min = Array(stride).fill(Infinity);
    a.max = Array(stride).fill(-Infinity);
    for (let i = 0; i < data.length; i++) {
      const k = i % stride;
      a.min[k] = Math.min(a.min[k], data[i]);
      a.max[k] = Math.max(a.max[k], data[i]);
    }
  }
  parts.push(Buffer.from(data.buffer, data.byteOffset, data.byteLength));
  const padded = round4(data.byteLength);
  if (padded !== data.byteLength) parts.push(Buffer.alloc(padded - data.byteLength));
  length += padded;
  return doc.accessors.push(a) - 1;
}
const xyz = (x, y, z) => [x * 0.001, z * 0.001, -y * 0.001];
const scene = doc.scenes[0];
scene.name = "PhiraMind · " + record.title;
const anim = { name: scene.name, channels: [], samplers: [] };
doc.animations = [anim];
doc.asset.generator = "PhiraMind · " + doc.asset.generator;
const meta = {
  title: record.title,
  session: record.key || "current",
  motion_source: motion.live ? "recorded" : "reconstructed",
  solver_sha256: record.replay.hand_sha256 ?? null,
  fps,
  start: begin,
  seconds: stop - begin,
  display_mm: motion.display,
  height_mm: motion.height,
  active_width_mm: motion.width,
  presses: motion.gestures.filter((g) => g.time < stop && g.end >= begin).length,
  fingers: record.replay.fingers,
};
doc.extras = { phiramind: meta };
function reflect() {
  const offset = doc.nodes.length;
  const left = structuredClone(doc.meshes[0]);
  left.name = "Left hand";
  for (const p of left.primitives) {
    for (const name of ["POSITION", "NORMAL"]) {
      const a = read(p.attributes[name]);
      for (let i = 0; i < a.length; i += 3) a[i] *= -1;
      p.attributes[name] = add(a, "VEC3", targetVertex, name === "POSITION");
    }
    const a = read(p.indices);
    for (let i = 0; i < a.length; i += 3) [a[i + 1], a[i + 2]] = [a[i + 2], a[i + 1]];
    p.indices = add(a, "SCALAR", targetIndices);
  }
  const skin = structuredClone(doc.skins[0]);
  const ibm = read(skin.inverseBindMatrices);
  for (let i = 12; i < ibm.length; i += 16) ibm[i] *= -1;
  skin.inverseBindMatrices = add(ibm, "MAT4");
  skin.joints = skin.joints.map((i) => offset + i);
  skin.skeleton += offset;
  skin.name = "Left";
  const nodes = structuredClone(doc.nodes);
  nodes[0] = { name: left.name, skin: doc.skins.push(skin) - 1, mesh: doc.meshes.push(left) - 1 };
  for (let i = 1; i < offset; i++) {
    doc.nodes[i].name += ".R";
    const n = nodes[i];
    n.name += ".L";
    n.translation[0] *= -1;
    if (n.children) n.children = n.children.map((c) => offset + c);
  }
  doc.nodes.push(...nodes);
  scene.nodes.push(offset, offset + 1);
  return offset;
}
const offsets = [reflect() + 1, 1];

function material(name, color, roughness = 0.5, metallic = 0, glow) {
  const item = {
    name,
    pbrMetallicRoughness: {
      baseColorFactor: [...color, 1],
      metallicFactor: metallic,
      roughnessFactor: roughness,
    },
  };
  if (glow) item.emissiveFactor = glow;
  return doc.materials.push(item) - 1;
}
function mesh(name, geo, mat, uv = false) {
  const { position: p, normal: n } = geo.attributes;
  const vertices = new Float32Array(p.count * 3),
    normals = new Float32Array(vertices.length);
  const tex = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) {
    vertices.set(xyz(p.getX(i), p.getY(i), p.getZ(i)), i * 3);
    normals.set([n.getX(i), n.getZ(i), -n.getY(i)], i * 3);
    if (uv) tex.set([0.5 + p.getX(i) / motion.display, 0.5 - p.getY(i) / motion.height], i * 2);
  }
  const attributes = {
    POSITION: add(vertices, "VEC3", targetVertex, true),
    NORMAL: add(normals, "VEC3", targetVertex),
  };
  if (uv) attributes.TEXCOORD_0 = add(tex, "VEC2", targetVertex);
  const primitive = { attributes, material: mat };
  if (geo.index) primitive.indices = add(geo.index.array, "SCALAR", targetIndices);
  geo.dispose();
  return doc.meshes.push({ name, primitives: [primitive] }) - 1;
}
function node(name, meshId, x = 0, y = 0, z = 0) {
  const index = doc.nodes.push({ name, mesh: meshId, translation: xyz(x, y, z) }) - 1;
  scene.nodes.push(index);
  return index;
}
function rounded(w, h, r) {
  const shape = new T.Shape(),
    a = w / 2,
    b = h / 2;
  shape.moveTo(-a + r, -b);
  let i = 0;
  for (const [x, y] of [
    [a - r, -b + r],
    [a - r, b - r],
    [-a + r, b - r],
    [-a + r, -b + r],
  ]) {
    const step = Math.PI * 0.5;
    shape.absarc(x, y, r, (i - 1) * step, i * step, false);
    i++;
  }
  shape.closePath();
  return shape;
}
function tablet() {
  const w = motion.display,
    h = motion.height;
  const metal = material("Titanium", [0.22, 0.246, 0.31], 0.32, 0.86);
  const ink = material("Obsidian", [0.007, 0.009, 0.017], 0.31, 0.34);
  const bezel = material("Bezel", [0.0018, 0.002, 0.006], 0.24, 0.13);
  const lens = material("Lens", [0.017, 0.038, 0.088], 0.18, 0.36);
  const glass = material("Screen", [0.005, 0.009, 0.018], 0.49, 0.05, [0.009, 0.014, 0.029]);
  function body(name, extra, r, base, depth, bevel, mat) {
    const path = rounded(w + extra - bevel * 2, h + extra - bevel * 2, r - bevel);
    const geo = new T.ExtrudeGeometry(path, {
      curveSegments: 10,
      depth: depth - bevel * 2,
      bevelEnabled: true,
      bevelSize: bevel,
      bevelThickness: bevel,
      bevelSegments: 3,
    });
    node(name, mesh(name, geo, mat), 0, 0, base + bevel);
  }
  body("Chassis", 11.7, 9.9, -7.7, 6.73, 0.91, metal);
  body("Antenna band", 11.64, 9.86, -2.8, 1.58, 0.23, ink);
  body("Gasket", 11.38, 9.76, -1.43, 1.06, 0.32, metal);
  body("Black glass", 10.9, 9.48, -1.06, 0.99, 0.35, bezel);
  node("Display", mesh("Display", new T.ShapeGeometry(rounded(w, h, 4.4), 16), glass, true));
  node("Camera", mesh("Camera", new T.CircleGeometry(1.17, 32), ink), 0, h / 2 + 2.7, -0.036);
  node("Lens", mesh("Lens", new T.CircleGeometry(0.64, 32), lens), 0, h / 2 + 2.7, -0.012);
  const key = mesh("Volume", new T.RoundedBoxGeometry(11.2, 1.18, 2.26, 3, 0.55), metal);
  for (let i = 0; i < 2; i++)
    node("Volume " + (i ? "up" : "down"), key, -w * 0.38 + i * 12.85, h / 2 + 5.95, -4.43);
  node(
    "Power",
    mesh("Power", new T.RoundedBoxGeometry(1.18, 12.6, 2.26, 3, 0.55), metal),
    w / 2 + 5.95,
    h * 0.25,
    -4.43,
  );
}
tablet();

// Uniform sampling captures free travel. Add the original contact times so a
// short tap, lift or change of direction can survive a low output frame rate.
const stamps = new Map();
function stamp(t) {
  if (t >= begin && t <= stop) stamps.set(Math.fround(t - begin), t);
}
for (let k = 0; k <= (stop - begin) * fps; k++) stamp(begin + k / fps);
stamp(stop);
for (const t of motion.times) stamp(t);
for (const g of motion.gestures) for (const [t] of g.points) stamp(t);

// Interpolating local joint rotations along an arc can push a planted pad
// through the screen, even if both endpoints are perfect. Compose glTF's
// interpolated skeleton at the midpoint, compare against the player, and
// split only the intervals that would visibly depart from the solved pose.
const offsetsFromParent = hand.rig.nodes.map(([, parent, point]) => {
  if (parent < 0) return null;
  return new T.Vector3(...point).sub(new T.Vector3(...hand.rig.nodes[parent][2]));
});
function localRotation(s, i, parent) {
  return parent < 0 ? s.rot[i].clone() : s.rot[parent].clone().invert().multiply(s.rot[i]);
}
function drifts(a, b, mid) {
  const positions = [],
    rotations = [];
  for (const [i, [, parent]] of hand.rig.nodes.entries()) {
    const q = localRotation(a, i, parent).slerp(localRotation(b, i, parent), 0.5);
    const p =
      parent < 0
        ? a.pos[i].clone().lerp(b.pos[i], 0.5)
        : offsetsFromParent[i].clone().applyQuaternion(rotations[parent]).add(positions[parent]);
    if (parent >= 0) q.premultiply(rotations[parent]);
    if (p.distanceToSquared(mid.pos[i]) > 0.015 ** 2 || Math.abs(q.dot(mid.rot[i])) < 0.9999995) return true;
    positions.push(p);
    rotations.push(q);
  }
  return false;
}
function refine(start, a, end, b, depth = 0) {
  if (end - start < 0.00025 || depth >= 7) return;
  const middle = (start + end) * 0.5,
    mid = motion.pose(middle);
  if (!mid.some((state, i) => drifts(a[i], b[i], state))) return;
  stamp(middle);
  refine(start, a, middle, mid, depth + 1);
  refine(middle, mid, end, b, depth + 1);
}
const initial = [...stamps.values()].sort((a, b) => a - b);
let previous = motion.pose(initial[0]);
for (let i = 1; i < initial.length; i++) {
  const next = motion.pose(initial[i]);
  refine(initial[i - 1], previous, initial[i], next);
  previous = next;
}
meta.refined_samples = stamps.size - initial.length;
const timeline = [...stamps].sort((a, b) => a[0] - b[0]);
const times = Float32Array.from(timeline, ([t]) => t);
const input = add(times, "SCALAR", undefined, true);
function channel(node, path, values, clock = input, interpolation = "LINEAR") {
  const type = path === "rotation" ? "VEC4" : "VEC3";
  doc.nodes[node][path] = Array.from(values.slice(0, sizes[type]));
  const output = add(Float32Array.from(values), type);
  const sampler = anim.samplers.push({ input: clock, output, interpolation }) - 1;
  anim.channels.push({ sampler, target: { node, path } });
}
const tracks = offsets.map((root) => ({
  root,
  positions: [],
  rotations: hand.rig.nodes.map(([name]) => (name.endsWith(".Pad") ? null : [])),
}));
const touches = Array.from({ length: 8 }, () => ({ positions: [], scales: [], when: [], visible: null }));
for (const [t, absolute] of timeline) {
  const states = motion.pose(absolute);
  for (const [i, s] of states.entries()) {
    const track = tracks[i];
    const wrist = s.pos[0];
    track.positions.push(...xyz(wrist.x * s.sign, wrist.y, wrist.z));
    for (const [j, keys] of track.rotations.entries()) {
      if (!keys) continue;
      const parent = hand.rig.nodes[j][1];
      const q = parent < 0 ? s.rot[j] : s.rot[parent].clone().invert().multiply(s.rot[j]);
      // Rotations are axial vectors. A reflected X axis negates Y and Z.
      const a = [q.x, q.z * s.sign, -q.y * s.sign, q.w];
      if (keys.length && a.reduce((v, k, n) => v + k * keys[keys.length - 4 + n], 0) < 0)
        for (let z = 0; z < 4; z++) a[z] *= -1;
      keys.push(...a);
    }
    if (contacts)
      for (const [k, pad] of s.pads.entries()) {
        const entry = touches[i + 2 * k];
        // An old controller could demand an unreachable contact. Never
        // light the glass under a digit that could not reach its target.
        const visible = !!pad.down && !pad.limited;
        const a = visible ? 1 : 0;
        if (visible !== entry.visible) {
          entry.when.push(t);
          entry.scales.push(a, a, a);
          entry.visible = visible;
        }
        entry.positions.push(...xyz(pad.point.x * s.sign, pad.point.y, 0.18));
      }
  }
}
for (const { root, positions, rotations } of tracks) {
  channel(root, "translation", positions);
  for (const [i, a] of rotations.entries()) if (a) channel(root + i, "rotation", a);
}
const rings = [];
if (contacts)
  for (const [index, touch] of touches.entries()) {
    if (!touch.scales.includes(1)) continue;
    const side = index % 2;
    const label = side ? "Right" : "Left";
    if (!rings[side]) {
      const hue = side ? [0.05, 0.91, 0.58] : [0.56, 0.39, 1];
      const mat = material(label + " touch", hue, 0.5, 0, hue);
      rings[side] = mesh(label + " contact", new T.RingGeometry(7.8, 8.65, 56), mat);
    }
    const finger = hand.rig.nodes[2 + 4 * (index >> 1)][0].split(".")[0];
    const n = node(label + " " + finger + " contact", rings[side]);
    channel(n, "translation", touch.positions);
    channel(n, "scale", touch.scales, add(Float32Array.from(touch.when), "SCALAR", undefined, true), "STEP");
  }
doc.buffers[0].byteLength = length;
const json = Buffer.from(JSON.stringify(doc));
const padded = round4(json.length);
const header = Buffer.alloc(20),
  bin = Buffer.alloc(8);
header.write("glTF");
header.writeUInt32LE(2, 4);
header.writeUInt32LE(28 + padded + length, 8);
header.writeUInt32LE(padded, 12);
header.write("JSON", 16);
bin.writeUInt32LE(length);
bin.write("BIN", 4);
writeFileSync(
  destination,
  Buffer.concat([header, json, Buffer.alloc(padded - json.length, 32), bin, ...parts]),
);
console.log(JSON.stringify({ ...meta, samples: times.length, channels: anim.channels.length }));
