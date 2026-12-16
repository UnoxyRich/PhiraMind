"use strict";
// A live trace contains the actual wrist and pad state that produced the
// packets. Older recordings contain only targets, so their motions must be
// reconstructed. Neither path is allowed to stretch a bone to hit a marker.
globalThis.HandMotion = (() => {
  const { Vector3: V, Matrix4: M, Quaternion: Q } = globalThis.PM3;
  let module;
  const bytes = (raw) => Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
  const mix = (x, y, f) => x + (y - x) * f;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  function kernel(width) {
    module ??= new WebAssembly.Module(bytes(globalThis.HandKernel));
    const w = new WebAssembly.Instance(module).exports;
    w._initialize();
    if (w.begin(width)) throw Error("Invalid hand dimensions");
    const memory = new Float64Array(w.memory.buffer, w.address(), 648);
    return {
      w,
      pose: memory.subarray(0, 32),
      commands: memory.subarray(32, 72),
      bones: memory.subarray(72, 600),
      angles: memory.subarray(600, 632),
      health: memory.subarray(632, 648),
    };
  }

  function before(list, t, key) {
    let lo = 0,
      hi = list.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if ((key == null ? list[mid] : list[mid][key]) <= t) lo = mid + 1;
      else hi = mid;
    }
    return lo - 1;
  }
  function neighbor(list, t) {
    const i = before(list, t, "time");
    const last = list[i];
    return { last, next: list[i + 1], down: last && last.end > t ? last : null };
  }
  function stroke(g, t) {
    const p = g.mm;
    const i = Math.max(0, before(p, t, 0)),
      a = p[i],
      b = p[i + 1];
    if (!b || b[0] === a[0]) return [a[1], a[2]];
    const f = clamp((t - a[0]) / (b[0] - a[0]), 0, 1);
    return [mix(a[1], b[1], f), mix(a[2], b[2], f)];
  }
  function recorded(raw) {
    const input = new DataView(bytes(raw).buffer),
      stride = 4 + 32 * 8;
    const n = input.byteLength / stride;
    if (!Number.isInteger(n) || n < 1) throw Error("Invalid motion trace");
    const times = new Float64Array(n),
      poses = new Float64Array(n * 32);
    for (let i = 0; i < n; i++) {
      const offset = i * stride;
      times[i] = input.getUint32(offset, true) / 1e6;
      if (i && times[i] <= times[i - 1]) throw Error("Out-of-order hand pose");
      for (let j = 0; j < 32; j++) {
        const v = input.getFloat64(offset + 4 + 8 * j, true);
        if (!Number.isFinite(v)) throw Error("Invalid hand coordinate");
        poses[i * 32 + j] = v;
      }
    }
    return { times, poses };
  }

  // Only for archives made before the articulated controller existed.
  // Run forward once in time order, retaining the original finger assignments.
  // Forecast the next *recorded* press offline. A blocked pad can arrive late
  // or miss entirely. The viewer keeps the requested target visible in amber.
  function reconstruct(actor, lists, duration) {
    const { w, pose, commands } = actor;
    const hz = 60,
      grid = new Set([0, duration]);
    for (let k = 1; k < hz * duration; k++) grid.add(k / hz);
    for (const list of lists)
      for (const g of list) {
        // A drag can reverse between two display frames. Preserve its
        // intermediate Android timestamps, including very short strokes.
        for (const [t] of g.mm) grid.add(t);
      }
    const times = Float64Array.from(grid).sort(),
      poses = new Float64Array(times.length * 32);
    const plantedAt = Array(8).fill(null);
    poses.set(pose);
    for (let i = 1; i < times.length; i++) {
      const t = times[i],
        dt = t - times[i - 1];
      const offered = [];
      commands.fill(0);
      for (let f = 0; f < 8; f++) {
        const { next, down } = neighbor(lists[f], t);
        const j = 5 * f,
          s = f % 2 ? 1 : -1,
          h = 8 + 3 * f;
        if (plantedAt[f] && plantedAt[f] !== down) {
          plantedAt[f] = null;
          commands[j] = 4;
          continue;
        }
        const g = down || next;
        if (!g || g.time - t > 0.268) continue;
        // The archived path is known. Aim five milliseconds into a slide
        // to compensate for braking, only once a pad is on the screen.
        const [x, y] = stroke(g, t + (plantedAt[f] ? 0.005 : 0));
        const dx = x * s - pose[h],
          dy = y - pose[h + 1];
        const planted = plantedAt[f] && plantedAt[f] === down;
        commands[j] = planted ? (dx * dx + dy * dy < 0.001 ? 2 : 3) : 1;
        commands[j + 1] = x * s;
        commands[j + 2] = y;
        commands[j + 3] = Math.max(0, g.time - t + 0.048);
        commands[j + 4] = 1;
        if (down && !planted) offered.push([f, down]);
      }
      if (w.step(dt)) throw Error("Invalid replay motion");
      for (const [f, g] of offered) {
        const j = 5 * f,
          h = 8 + 3 * f;
        const error = Math.hypot(commands[j + 1] - pose[h], commands[j + 2] - pose[h + 1]);
        if (error < 5.5 && w.press(f, 1)) plantedAt[f] = g;
      }
      poses.set(pose, i * 32);
    }
    return { times, poses };
  }

  function sample(actor, track, t) {
    const { w, pose } = actor;
    const { times, poses } = track;
    const i = Math.max(0, before(times, t)),
      j = Math.min(i + 1, times.length - 1);
    const amount = i === j ? 0 : clamp((t - times[i]) / (times[j] - times[i]), 0, 1);
    const place = (u) => {
      for (let k = 0; k < 32; k++) pose[k] = mix(poses[i * 32 + k], poses[j * 32 + k], u);
      return w.inspect() === 0;
    };
    if (place(amount)) return false;
    // The set of collision-free poses is not convex. Never display an
    // invalid in-between frame when orbiting, scrubbing or baking a GLB.
    let safe = amount <= 0.5 ? 0 : 1,
      outside = amount;
    if (!place(safe)) throw Error("Unsafe recorded hand pose at " + t.toFixed(3) + " s");
    for (let n = 0; n < 12; n++) {
      const u = (safe + outside) * 0.5;
      if (place(u)) safe = u;
      else outside = u;
    }
    place(safe);
    return true;
  }

  function surface(actor, h, lists, rig, t, live, planted = null) {
    const { bones } = actor;
    const sign = h ? 1 : -1,
      pos = [],
      rot = [],
      pads = [];
    const mat = new M(),
      x = new V(),
      y = new V(),
      z = new V();
    for (let j = 0; j < 22; j++) {
      const k = (22 * h + j) * 12;
      pos.push(new V().fromArray(bones, k));
      mat.makeBasis(x.fromArray(bones, k + 3), y.fromArray(bones, k + 6), z.fromArray(bones, k + 9));
      rot.push(new Q().setFromRotationMatrix(mat).normalize());
    }
    for (let j = 0; j < 4; j++) {
      const f = h + 2 * j;
      const down = planted ? planted.get(f) : neighbor(lists[f], t).down;
      const point = pos[5 + 4 * j],
        r = rig.digits[j][3];
      const goal = down && !planted ? new V(...stroke(down, t), r) : point;
      const error = down ? point.distanceTo(goal) : 0;
      const limited = !!down && !live && (error > 1 || point.z - r > 0.1);
      const bend = (actor.angles[f * 4 + 2] * 180) / Math.PI;
      pads.push({ point, goal, down, r, error, limited, bend });
    }
    return { sign, pos, rot, pads };
  }

  function compile(info, rig) {
    const decoded = readPresses(info, false);
    const { gestures, width, spanX, columns, rows } = decoded;
    if (!gestures.length || gestures.some((g) => g.finger > 7))
      throw Error("Choose a recorded two- to eight-finger performance.");
    const height = (width * 9) / 16,
      display = (width * (columns - 1)) / spanX;
    const duration = gestures.reduce((d, g) => Math.max(d, g.end), info.duration || 0);
    if (!Number.isFinite(duration) || duration <= 0 || duration > 4300 || width < 110 || width > 360)
      throw Error("Invalid hand replay");
    const lists = Array.from({ length: 8 }, () => []);
    for (const [i, g] of gestures.entries()) {
      g.number = i + 1;
      g.mm = g.points.map(([t, x, y]) => [
        t,
        (g.finger % 2 ? 1 : -1) * (x / (columns - 1) - 0.5) * display,
        (0.5 - y / (rows - 1)) * height,
      ]);
      lists[g.finger].push(g);
    }
    const actor = kernel(width),
      live = Boolean(info.pose);
    const track = live ? recorded(info.pose) : reconstruct(actor, lists, duration);
    const motion = {
      width,
      height,
      display,
      duration,
      gestures,
      hand: decoded.hand,
      live,
      times: track.times,
      current(t) {
        return before(gestures, t, "time");
      },
      speed(t, f) {
        // 3D travel per recorded interval, including airborne motion.
        const { times, poses } = track;
        let i = before(times, t);
        if (times[i] === t) i--;
        if (i < 0 || i + 1 >= times.length) return 0;
        const k = 32 * i + 8 + 3 * f;
        return (
          Math.hypot(poses[k + 32] - poses[k], poses[k + 33] - poses[k + 1], poses[k + 34] - poses[k + 2]) /
          (times[i + 1] - times[i])
        );
      },
      pose(t) {
        motion.constrained = sample(actor, track, clamp(t, 0, duration));
        motion.clearance = actor.health[1];
        motion.nearest = [actor.health[2], actor.health[3]];
        motion.residual = actor.health[7];
        return [0, 1].map((h) => surface(actor, h, lists, rig, t, live));
      },
    };
    return motion;
  }
  // The Studio preview receives the most recent completed actuator state.
  // Never step the solver, predict a new target or feed an observation back.
  function monitor(width, rig) {
    const actor = kernel(width);
    return {
      display: width,
      height: (width * 9) / 16,
      read({ pose, planted, elapsed }) {
        if (pose?.length !== 32 || !pose.every(Number.isFinite)) throw Error("Incomplete hand state");
        actor.pose.set(pose);
        if (actor.w.inspect()) throw Error("Invalid hand state");
        const current = new Map(planted.map(([f, time]) => [f, { time }]));
        return [0, 1].map((h) => surface(actor, h, null, rig, elapsed, true, current));
      },
    };
  }
  return { compile, monitor };
})();
