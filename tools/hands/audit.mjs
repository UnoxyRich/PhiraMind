// Test the actual renderer math on controller traces. This measures the
// geometric fit of the articulated pad centers, not human hand motion.
import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import { compile, hand } from "./engine.mjs";

export function audit(record) {
  const motion = compile(record);
  const info = record.replay,
    [width, height] = info.stream_size || [960, 540];
  let anchors = 0,
    maxError = 0,
    targetError = 0,
    limited = 0,
    minimumGap = Infinity,
    maxLengthError = 0,
    nearest = Infinity,
    peak = 0;
  const validate = (states, t) => {
    assert.ok(motion.clearance >= 0.08999, `Overlapping digits at ${record.key} ${t}s`);
    assert.ok(motion.residual < 1e-5, `Invalid IK at ${record.key} ${t}s`);
    minimumGap = Math.min(minimumGap, motion.clearance);
    const down = [];
    for (const s of states) {
      assert.equal(s.pos.length, 22);
      for (let digit = 0; digit < 4; digit++) {
        const pip = s.pos[3 + digit * 4],
          dip = s.pos[4 + digit * 4];
        assert.ok(pip.z >= 7.2 && dip.z >= 6, `Joint crossed the glass at ${record.key} ${t}s`);
      }
      for (const [i, p] of s.pos.entries()) {
        assert.ok(Number.isFinite(p.lengthSq()));
        assert.ok(Math.abs(s.rot[i].length() - 1) < 0.00001);
        const [, parent, rest] = hand.rig.nodes[i];
        if (parent >= 0) {
          const start = hand.rig.nodes[parent][2];
          const nominal = Math.hypot(...start.map((x, j) => x - rest[j]));
          const error = Math.abs(p.distanceTo(s.pos[parent]) - nominal);
          maxLengthError = Math.max(maxLengthError, error);
          assert.ok(error < 1e-5, `Bone length changed at ${t} s`);
        }
      }
      for (const pad of s.pads)
        if (pad.down) {
          const p = pad.point.clone();
          p.x *= s.sign;
          for (const q of down) nearest = Math.min(nearest, q.distanceTo(p));
          down.push(p);
        }
    }
    peak = Math.max(peak, down.length);
  };
  const times = new Map();
  for (const g of motion.gestures) {
    for (const [t, x, y] of g.points.slice(0, -1)) {
      if (!times.has(t)) times.set(t, []);
      times.get(t).push({ x, y, g });
    }
  }
  for (const [t, active] of times) {
    const states = motion.pose(t);
    validate(states, t);
    for (const { x, y, g } of active) {
      const state = states[g.finger % 2],
        pad = state.pads[g.finger >> 1];
      assert.equal(pad.down, g);
      const px = (x / (width - 1) - 0.5) * motion.display;
      const py = (0.5 - y / (height - 1)) * motion.height;
      targetError = Math.max(targetError, Math.hypot(state.sign * pad.goal.x - px, pad.goal.y - py));
      assert.ok(targetError < 1e-5, "The displayed target differs from the packet");
      maxError = Math.max(
        maxError,
        Math.hypot(state.sign * pad.point.x - px, pad.point.y - py, pad.point.z - pad.r),
      );
      if (pad.limited) limited++;
      if (motion.live) {
        const { point } = pad;
        assert.equal(Math.round(((state.sign * point.x) / motion.display + 0.5) * (width - 1)), x);
        assert.equal(Math.round((0.5 - point.y / motion.height) * (height - 1)), y);
        assert.ok(Math.abs(point.z - pad.r) < 1e-5, "Contact above glass");
        const halfPixel = Math.hypot(motion.display / (width - 1), motion.height / (height - 1)) / 2;
        assert.ok(maxError <= halfPixel + 1e-5, "Contact error larger than pixel quantisation");
      }
      anchors++;
    }
  }
  // Scrub in reverse and verify that playback history cannot move a joint.
  const snap = (t) => JSON.stringify(motion.pose(t).map((s) => [s.pos, s.rot]));
  const t = motion.gestures[0].time + 0.001;
  const a = snap(t);
  for (let i = 12; i >= 0; i--) validate(motion.pose((motion.duration * i) / 12), (motion.duration * i) / 12);
  assert.equal(snap(t), a);
  return {
    key: record.key,
    recorded: motion.live,
    limited_targets: limited,
    min_capsule_gap_mm: +minimumGap.toFixed(6),
    max_target_error_mm: +targetError.toFixed(6),
    presses: motion.gestures.length,
    anchors,
    poses_at_contacts: times.size,
    peak,
    max_error_mm: +maxError.toFixed(6),
    bone_error_mm: +maxLengthError.toFixed(8),
    min_contact_distance_mm: Number.isFinite(nearest) ? +nearest.toFixed(4) : null,
  };
}

const records = JSON.parse(readFileSync(0, "utf8"));
const runs = records.map(audit);
const summary = {
  sessions: runs.length,
  presses: runs.reduce((n, x) => n + x.presses, 0),
  down_and_move_packets: runs.reduce((n, x) => n + x.anchors, 0),
  poses_at_contacts: runs.reduce((n, x) => n + x.poses_at_contacts, 0),
  max_recorded_error_mm: Math.max(0, ...runs.filter((x) => x.recorded).map((x) => x.max_error_mm)),
  max_target_error_mm: Math.max(...runs.map((x) => x.max_target_error_mm)),
  max_bone_error_mm: Math.max(...runs.map((x) => x.bone_error_mm)),
  runs,
};
console.log(JSON.stringify(summary, null, 2));
