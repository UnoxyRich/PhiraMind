// Evaluate the very same world transforms applied by the browser, including
// interpolation at arbitrary display times. The independent skin checker
// receives only bone transforms and GLB geometry, never the IK constraints.
import { closeSync, openSync, readFileSync, writeFileSync } from "node:fs";
import { T, compile } from "../hands/engine.mjs";

const [destination, options] = process.argv.slice(2);
const { fps, start, seconds } = JSON.parse(options);
const record = JSON.parse(readFileSync(0, "utf8"));
const motion = compile(record);
const begin = start ?? Math.max(0, motion.gestures[0].time - 0.6);
const end = seconds == null ? motion.duration : Math.min(motion.duration, begin + seconds);
if (begin < 0 || !(end > begin) || !Number.isInteger(fps) || fps < 1 || fps > 240)
  throw Error("Invalid sample times");
const times = new Set([begin, end]);
const stamp = (t) => {
  if (begin <= t && t <= end) times.add(t);
};
for (let i = 1; begin + i / fps < end; i++) stamp(begin + i / fps);
for (const t of motion.times) stamp(t);
for (const g of motion.gestures) for (const [t] of g.points) stamp(t);
const fd = openSync(destination, "wx");
const frame = new Float64Array(3 + 44 * 12);
const mat = new T.Matrix4();
try {
  for (const t of Array.from(times).sort((a, b) => a - b)) {
    const states = motion.pose(t);
    frame[0] = t;
    frame[1] = motion.clearance;
    frame[2] = motion.constrained ? 1 : 0;
    for (const [h, s] of states.entries()) {
      for (let i = 0; i < 22; i++) {
        const offset = 3 + (h * 22 + i) * 12;
        s.pos[i].toArray(frame, offset);
        const r = mat.makeRotationFromQuaternion(s.rot[i]).elements;
        for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) frame[offset + 3 + 3 * a + b] = r[4 * a + b];
      }
    }
    writeFileSync(fd, frame);
  }
} finally {
  closeSync(fd);
}
