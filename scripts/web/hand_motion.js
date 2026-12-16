"use strict";

// Retrospective pose fit. No gesture, game decision or Android packet is
// changed here. All locations below are millimeters from the screen center.
globalThis.HandMotion = (() => {
  const { Vector3: V, Matrix4: M, Quaternion: Q, Euler: E } = globalThis.PM3;
  const PI = Math.PI,
    deg = PI / 180,
    hz = 60;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const mix = (x, y, f) => x + (y - x) * f;
  const ease = (x) => {
    x = clamp(x, 0, 1);
    return x * x * (3 - 2 * x);
  };
  const move = (x) => {
    x = clamp(x, 0, 1);
    return x * x * x * (10 + x * (-15 + 6 * x));
  };
  const up = new V(0, 0, 1);
  const v = (a) => new V().fromArray(a);
  const xyz = (pt, q, anchor) => v(pt).applyQuaternion(q).add(anchor);
  // Offset of a relaxed distal pad, from the center of the MCP row.
  const home = [
    [-27, 51],
    [-7, 58],
    [13, 49],
    [31, 32],
    [-40, 3],
  ];

  function before(list, t) {
    let lo = 0,
      hi = list.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (list[mid].time <= t) lo = mid + 1;
      else hi = mid;
    }
    return lo - 1;
  }

  function stroke(g, t) {
    const p = g.mm;
    let i = 0,
      j = p.length;
    while (i < j) {
      const k = (i + j) >>> 1;
      if (p[k][0] <= t) i = k + 1;
      else j = k;
    }
    const a = p[Math.max(0, i - 1)],
      b = p[i] || a;
    const f = a === b ? 0 : clamp((t - a[0]) / (b[0] - a[0]), 0, 1);
    return [mix(a[1], b[1], f), mix(a[2], b[2], f)];
  }

  function neighbor(list, t) {
    const i = before(list, t),
      last = list[i],
      next = list[i + 1];
    return { last, next, down: last && last.end > t ? last : null };
  }

  function plans(info, field) {
    const frames = Array.from({ length: 10 }, () => []);
    const raw = new DataView(Uint8Array.from(atob(info.air || ""), (c) => c.charCodeAt(0)).buffer);
    for (let b = 0; b < raw.byteLength; b += 8) {
      const time = raw.getUint32(b, true) * 1e-6,
        bits = raw.getUint32(b + 4, true);
      const f = bits >>> 28;
      if (f === 15) continue;
      const x = (((bits >>> 14) & 16383) / 16383 - 0.5) * field.display;
      const y = (0.5 - (bits & 16383) / 16383) * field.height;
      frames[f].push({ time, x: f % 2 ? x : -x, y });
    }
    return frames;
  }

  // Buffered hover predictions steer free fingers, with a fade at discontinuities.
  // Contact constraints override these estimates on approach and at release.
  function forecast(samples, t) {
    const i = before(samples, t);
    let sx = 0,
      sy = 0,
      w = 0;
    for (let j = Math.max(0, i - 4); j < Math.min(samples.length, i + 6); j++) {
      const p = samples[j],
        f = 1 - Math.abs(p.time - t) / 0.066;
      if (f <= 0) continue;
      const a = f * f;
      sx += p.x * a;
      sy += p.y * a;
      w += a;
    }
    return w > 0 ? [sx / w, sy / w, Math.min(1, w * 0.68)] : null;
  }

  // Fit a smooth center and hand yaw from a window of real touch samples. The
  // hand turns inward near the screen center and opens toward outside notes.
  function guess(lists, t, width) {
    const active = [];
    const restX = width * 0.12 + 37,
      restY = -width * 0.143 - 48;
    let near = 0;
    for (let j = 0; j < lists.length; j++) {
      const { last, next, down } = neighbor(lists[j], t);
      if (down) {
        active.push([j, ...stroke(down, t), 1.24]);
        near += 1;
        continue;
      }
      for (const g of [last, next]) {
        if (!g) continue;
        const d = Math.max(0, g === last ? t - g.end : g.time - t);
        if (d > 0.76) continue;
        const p = g === last ? g.mm.at(-1) : g.mm[0];
        const w = Math.exp(-0.5 * (d / 0.163) ** 2);
        active.push([j, p[1], p[2], w]);
        near += w;
      }
    }
    let x = restX,
      y = restY,
      yaw = 0.21;
    for (let it = 0; it < 2; it++) {
      const cos = Math.cos(yaw),
        sin = Math.sin(yaw);
      let sx = restX * 0.054,
        sy = restY * 0.054,
        total = 0.054;
      for (const [j, u, v, w] of active) {
        const [a, b] = home[j];
        sx += w * (u - cos * a + sin * b);
        sy += w * (v - sin * a - cos * b);
        total += w;
      }
      x = sx / total;
      y = sy / total;
      let cross = 0,
        dot = 0;
      const aim = clamp(0.21 + (restX - x) * 0.005, 0.025, 0.45);
      for (let k = 0; k < active.length; k++) {
        const [j, u, v, w] = active[k];
        for (let h = k + 1; h < active.length; h++) {
          const [j2, u2, v2, b] = active[h];
          if (j === j2) continue;
          const ax = home[j][0] - home[j2][0],
            ay = home[j][1] - home[j2][1];
          cross += (ax * (v - v2) - ay * (u - u2)) * w * b;
          dot += (ax * (u - u2) + ay * (v - v2)) * w * b;
        }
      }
      yaw = clamp(Math.atan2(cross + 2800 * Math.sin(aim), dot + 2800 * Math.cos(aim)), -0.25, 0.54);
    }
    return [x, y, yaw, 42 - 4 * clamp(near, 0, 1)];
  }

  function palmAxes(p) {
    // A modest wrist extension and pronation. The little knuckle sits lower.
    return new Q().setFromEuler(new E(clamp((p[3] - 23) / 73, 0.01, 0.205), 0.082, p[2], "ZYX"));
  }

  function lengths(rig) {
    return rig.digits.map(([name, base, segments, r]) => ({
      name,
      base,
      segments,
      r,
      total: segments.reduce((a, b) => a + b, 0),
    }));
  }

  // A contacted fingertip takes priority over the filtered rest position.
  // Translate the palm toward the intersection of reachable volumes.
  function fit(p, locks, digits, margin) {
    const q = palmAxes(p);
    // Retreat toward the player before a close note. Without this constraint
    // a pad can reach the target by folding its last joint under the glass.
    const sin = Math.sin(p[2]),
      cos = Math.cos(p[2]);
    let retreat = 0;
    for (const [j, x, y, w] of locks) {
      const digit = digits[j],
        root = v(digit.base).applyQuaternion(q);
      const depth = (y - p[1] - root.y) * cos - (x - p[0] - root.x) * sin;
      retreat = Math.max(retreat, w * (digit.total * 0.395 - depth));
    }
    if (margin > 1) {
      p[0] += sin * retreat;
      p[1] -= cos * retreat;
    }
    for (const [j, x, y, w] of locks) {
      const digit = digits[j],
        root = v(digit.base).applyQuaternion(q);
      const dx = x - p[0] - root.x,
        dy = y - p[1] - root.y,
        dz = digit.r - p[3] - root.z;
      const dist = Math.hypot(dx, dy, dz);
      // Raise a folded knuckle slightly if a note falls directly below it.
      const curl = digit.total * 0.343;
      if (dist < curl) p[3] += w * (curl - dist);
      const extra = dist - (digit.total - margin);
      if (extra > 0) {
        const f = (w * extra) / (dist || 1);
        p[0] += dx * f * 1.18;
        p[1] += dy * f * 1.18;
        p[3] = Math.max(28, p[3] + dz * f * 0.58);
      }
    }
  }

  function anchors(lists, t) {
    const samples = [];
    for (let j = 0; j < 4; j++) {
      const { last, next, down } = neighbor(lists[j], t);
      if (down) samples.push([j, ...stroke(down, t), 1]);
      else
        for (const g of [last, next]) {
          if (!g) continue;
          const dt = g === last ? t - g.end : g.time - t;
          if (dt > 0.12) continue;
          const p = g === last ? g.mm.at(-1) : g.mm[0];
          samples.push([j, p[1], p[2], ease(1 - dt / 0.12) * 0.76]);
        }
    }
    return samples;
  }

  function separate(a, b) {
    // Keep the base of the palms apart. Both sides use right-hand local X.
    const gap = Math.abs(a[1] - b[1]),
      dx = a[0] + b[0];
    const min = 78 * Math.sqrt(Math.max(0, 1 - (gap / 110) ** 2));
    if (dx < min) {
      const d = (min - dx) * 0.5;
      a[0] += d;
      b[0] += d;
    }
  }

  function palms(lists, digits, field) {
    const n = Math.ceil(field.duration * hz) + 1;
    const timeline = lists.map((hand) => Array.from({ length: n }, (_, k) => guess(hand, k / hz, field.width)));
    const locks = lists.map((hand) => Array.from({ length: n }, (_, k) => anchors(hand, k / hz)));
    for (let pass = 0; pass < 6; pass++) {
      for (let k = 0; k < n; k++) {
        const a = timeline[0][k],
          b = timeline[1][k];
        separate(a, b);
        fit(a, locks[0][k], digits, 4);
        fit(b, locks[1][k], digits, 4);
      }
      for (const track of timeline) {
        const tmp = track.map((p, i) => {
          const f = pass < 3 ? 0.82 : 0.54;
          const a = track[Math.max(0, i - 2)],
            b = track[Math.min(n - 1, i + 2)];
          return p.map((x, j) => mix(x, (a[j] + b[j]) * 0.5, f));
        });
        for (let i = 0; i < n; i++) track[i] = tmp[i];
      }
    }
    return timeline;
  }

  function sample(track, t) {
    const k = clamp(t * hz, 0, track.length - 1),
      i = Math.floor(k),
      u = k - i;
    const a = track[i - 1] || track[i],
      b = track[i],
      c = track[i + 1] || b,
      d = track[i + 2] || c;
    return b.map(
      (x, j) =>
        x +
        0.5 * u * (c[j] - a[j] + u * (2 * a[j] - 5 * x + 4 * c[j] - d[j] + u * (3 * (x - c[j]) + d[j] - a[j]))),
    );
  }

  function tip(j, t, q, base, links, air, r) {
    const { last, next, down } = links;
    if (down) {
      const [x, y] = stroke(down, t);
      return { point: new V(x, y, r), down, mobility: 0 };
    }
    const prev = last?.mm.at(-1),
      after = next?.mm[0];
    const away = last ? t - last.end : 1e3,
      until = next ? next.time - t : 1e3;
    const gap = away + until;
    const [dx, dy] = home[j];
    const pt = xyz([dx, dy, 0], q, base);
    const planned = forecast(air, t);
    if (planned && until < 0.39) {
      const f = planned[2] * 0.82 * ease((0.39 - until) / 0.17);
      pt.x = mix(pt.x, planned[0], f);
      pt.y = mix(pt.y, planned[1], f);
    }

    if (gap < 0.3) {
      const a = move(away / gap);
      const f = 1 - ease((gap - 0.15) / 0.15) * Math.sin(a * PI);
      pt.x = mix(pt.x, mix(prev[1], after[1], a), f);
      pt.y = mix(pt.y, mix(prev[2], after[2], a), f);
    } else {
      for (const [p, elapsed] of [
        [prev, away],
        [after, until],
      ]) {
        if (!p || elapsed > 0.31) continue;
        const duration = clamp(
          0.138 + Math.hypot(p[1] - pt.x, p[2] - pt.y) * 0.002,
          0.14,
          Math.min(0.3, gap * 0.5),
        );
        const f = 1 - move(elapsed / duration);
        pt.x = mix(pt.x, p[1], f);
        pt.y = mix(pt.y, p[2], f);
      }
    }
    // Faster repeats clear the glass by less. Unused fingers follow the hand.
    const lift = clamp(gap * 74, 4.0, 14.5);
    const h = lift * ease(away / Math.min(0.079, gap * 0.52)) * ease(until / Math.min(0.073, gap * 0.52));
    pt.z = r + h * (1 + 0.08 * j) + 0.5 * Math.min(1, h / 6) * Math.sin(4 * t + j);
    return { point: pt, down: null, mobility: ease(Math.min(away, until) / 0.077) };
  }

  function avoid(hands, digits) {
    // Enforce separation in the plane, without displacing a tip into the
    // glass. The mobility of a free digit falls smoothly to zero at a press.
    for (let pass = 0; pass < 6; pass++)
      for (let i = 0; i < 8; i++) {
        const side = i >> 2,
          a = hands[side][i % 4];
        for (let j = i + 1; j < 8; j++) {
          const b = hands[j >> 2][j % 4];
          if (a.down && b.down) continue;
          const mirror = side === j >> 2 ? 1 : -1;
          const dx = mirror * b.point.x - a.point.x;
          const dy = b.point.y - a.point.y;
          const dz = b.point.z - a.point.z;
          const safe = digits[i % 4].r + digits[j % 4].r + 3.3;
          const minDist = Math.sqrt(Math.max(0, safe * safe - dy * dy - dz * dz * 0.64));
          const required = mirror === 1 ? Math.max(12.8, minDist) : -Math.max(10.8, minDist);
          const order = mirror === 1 ? 1 : -1;
          const push = Math.max(0, (required - dx) * order);
          if (!push) continue;
          const gain = 0.83 / Math.max(0.73, a.mobility + b.mobility);
          a.point.x -= push * order * a.mobility * gain;
          b.point.x += push * order * b.mobility * gain * mirror;
        }
      }
  }

  // Given a fingertip and an MCP, choose a coupled PIP/DIP bend. Since the
  // hand is reconstructed from a single point per finger, this is one of
  // many possible poses. A forward bias stabilizes the plane under the palm.
  function articulate(state, idx, root, target, digit, q, tracked) {
    const [a, b, c] = digit.segments;
    const u = target.clone().sub(root);
    const dist = u.length(),
      far = digit.total - 0.02;
    u.normalize();
    const fwd = new V(0, 1, 0).applyQuaternion(q);
    const bow = up.clone().addScaledVector(fwd, 0.43);
    bow.addScaledVector(u, -u.dot(bow)).normalize();
    const lateral = new V().crossVectors(u, bow).normalize();
    // Under deep flexion let the distal joint relax. A constant coupling
    // can make a tightly folded pad point back up through the tablet.
    const ratio = 0.64 * ease((dist / digit.total - 0.39) / 0.24);
    function length2(beta) {
      return (
        a * a +
        b * b +
        c * c +
        2 * (a * b * Math.cos(beta) + b * c * Math.cos(ratio * beta) + a * c * Math.cos((1 + ratio) * beta))
      );
    }
    let lo = 0,
      hi = 148 * deg;
    const closest = Math.sqrt(length2(hi));
    const len = clamp(dist, closest, far);
    for (let i = 0; i < 19; i++) {
      const mid = (lo + hi) * 0.5;
      if (length2(mid) > len * len) lo = mid;
      else hi = mid;
    }
    const bend = (lo + hi) * 0.5,
      curl = bend * ratio;
    const alpha = Math.atan2(
      b * Math.sin(bend) + c * Math.sin(bend + curl),
      a + b * Math.cos(bend) + c * Math.cos(bend + curl),
    );
    // Keep PIP joints in a relaxed fan even if two pads share the same X.
    // Turning the plane around the MCP-to-pad axis preserves every length.
    const right = new V(1, 0, 0).applyQuaternion(q);
    const x = bow.dot(right),
      y = lateral.dot(right);
    const wish = ((0.17 * dist - a * Math.cos(alpha)) * u.dot(right)) / (a * Math.sin(alpha) + 0.1);
    const turn = clamp(
      Math.asin(clamp(wish / Math.max(0.001, Math.hypot(x, y)), -0.87, 0.87)) - Math.atan2(x, y),
      -0.92,
      0.92,
    );
    bow.applyAxisAngle(u, turn * 0.93);
    lateral.crossVectors(u, bow).normalize();
    const j = 2 + idx * 4;
    let point = root;
    for (let i = 0; i < 3; i++) {
      const angle = [alpha, alpha - bend, alpha - bend - curl][i];
      const forward = u.clone().multiplyScalar(Math.cos(angle)).addScaledVector(bow, Math.sin(angle));
      const normal = new V().crossVectors(lateral, forward).normalize();
      state.pos[j + i] = point;
      state.rot[j + i] = new Q().setFromRotationMatrix(new M().makeBasis(lateral, forward, normal));
      point = point.clone().addScaledVector(forward, digit.segments[i]);
    }
    state.pos[j + 3] = point;
    state.rot[j + 3] = state.rot[j + 2];
    const error = point.distanceTo(target);
    state.pads.push({ point, goal: target, down: tracked, error, r: digit.r });
  }

  function makeHand(t, p, lists, forecasts, digits, rig, sign) {
    const links = lists.map((list) => neighbor(list, t));
    const locked = [];
    for (let j = 0; j < 4; j++) if (links[j].down) locked.push([j, ...stroke(links[j].down, t), 1]);
    for (let i = 0; i < 9; i++) fit(p, locked, digits, 0.18);
    const q = palmAxes(p),
      base = new V(p[0], p[1], p[3]);
    const state = { pos: [], rot: [], pads: [], sign };
    const wrist = xyz(rig.nodes[0][2], q, base);
    state.pos[0] = wrist;
    state.rot[0] = q;
    state.pos[1] = wrist;
    // Forearms fan out toward the player, with less roll than the palms.
    state.rot[1] = new Q().setFromEuler(
      new E(-0.096, 0.05, clamp(0.205 + (84 - wrist.x) * 0.004, 0.04, 0.42), "ZYX"),
    );
    const points = digits.map((d, j) => tip(j, t, q, base, links[j], forecasts[j], d.r));
    return { points, state, base, q };
  }

  function finish({ points, state, base, q }, digits, rig) {
    for (let j = 0; j < 4; j++) {
      const d = digits[j];
      const joint = xyz(d.base, q, base);
      if (!points[j].down) {
        const end = points[j].point;
        const y = new V(0, 1, 0).applyQuaternion(q);
        y.z = 0;
        y.normalize();
        const reach = end.clone().sub(joint).dot(y);
        const add = Math.max(0, d.total * 0.49 - reach) * points[j].mobility;
        end.addScaledVector(y, add);
      }
      articulate(state, j, joint, points[j].point, d, q, points[j].down);
    }
    // The tabletop profiles assign no taps to thumbs. Opposition changes
    // slightly with arm yaw, avoiding the other hand in the middle.
    setThumb(state, q, base, rig, 0);
    return state;
  }

  function setThumb(state, q, base, rig, tuck) {
    let pt = xyz(rig.thumb[0], q, base);
    const tension = ease((57 - base.x) / 25);
    for (let i = 0; i < 3; i++) {
      const theta = [0.16, -0.046, -0.16][i] - tension * [0.18, 0.23, 0.24][i] - tuck * [0.79, 0.68, 0.54][i];
      const thumb = q
        .clone()
        .multiply(new Q().setFromEuler(new E([-0.09, -0.16, 0.1][i] - 0.1 * tuck, -0.055, theta, "ZYX")));
      state.pos[18 + i] = pt;
      state.rot[18 + i] = thumb;
      pt = v(rig.thumb[i + 1])
        .sub(v(rig.thumb[i]))
        .applyQuaternion(thumb)
        .add(pt);
    }
    state.pos[21] = pt;
    state.rot[21] = state.rot[20];
  }

  function oppose(arms, hands, rig) {
    const [a, b] = hands;
    const spacings = [17.4, 15.7, 14.9];
    let amount = 0;
    for (let pass = 0; pass < 5; pass++) {
      let short = 0;
      for (let j = 19; j <= 21; j++)
        for (let i = 19; i <= 21; i++) {
          const r = a.pos[j],
            s = b.pos[i];
          const y = r.y - s.y,
            z = r.z - s.z,
            d = 0.5 * (spacings[i - 19] + spacings[j - 19]);
          if (y * y + z * z >= d * d) continue;
          short = Math.max(short, Math.sqrt(d * d - y * y - z * z) - s.x - r.x);
        }
      if (short < 0.05) break;
      amount = clamp(amount + short / 68, 0, 0.95);
      for (let i = 0; i < 2; i++) setThumb(hands[i], arms[i].q, arms[i].base, rig, amount);
    }
  }

  // The unmeasured swivel around an MCP-to-tip ray is a remaining degree
  // of freedom. Repel nearby phalanges in that direction, never moving the
  // glass anchors. The projections are solved independently of scrub order.
  function spread(hands) {
    const chain = [];
    for (const s of hands)
      for (let j = 0; j < 4; j++) {
        const k = 2 + 4 * j;
        const base = s.pos[k];
        const axis = s.pos[k + 3].clone().sub(base).normalize();
        chain.push({ s, k, axis, base, sign: s.sign, angle: 0, delta: 0 });
      }
    const radii = [7.7, 7.4, 7.04, 6.67, 6.35, 5.98, 5.68, 5.43, 5.18];
    const point = new V(),
      diff = new V();
    function samples(c) {
      const { s, k, base, axis, sign } = c;
      let lo = Infinity,
        hi = -Infinity;
      const list = [];
      for (let j = 1; j <= 9; j++) {
        const n = k + Math.floor(j / 3);
        const p = s.pos[n].clone();
        if (j % 3) p.lerp(s.pos[n + 1], (j % 3) / 3);
        const deriv = new V().crossVectors(axis, point.copy(p).sub(base));
        p.x *= sign;
        deriv.x *= sign;
        lo = Math.min(lo, p.x);
        hi = Math.max(hi, p.x);
        list.push({ p, deriv, r: (radii[j - 1] * s.pads[(k - 2) / 4].r) / 5.55 });
      }
      c.lo = lo;
      c.hi = hi;
      c.list = list;
    }
    function separatePair(a, b) {
      if (b.lo - a.hi > 16 || a.lo - b.hi > 16) return;
      const order = a.sign === b.sign ? a.sign : 1;
      let hit = 0,
        xa = 0,
        xb = 0;
      for (const f of a.list)
        for (const g of b.list) {
          const min = f.r + g.r;
          if (Math.abs(f.p.x - g.p.x) > min) continue;
          diff.subVectors(g.p, f.p);
          if (diff.lengthSq() > min * min) continue;
          const d = diff.length();
          const depth = min - d;
          if (depth <= hit) continue;
          // When the two center lines cross, push them back toward the
          // original order of their knuckles rather than tightening the cross.
          diff.x = order * Math.max(order * diff.x, 0.48 * min);
          diff.normalize();
          const x = -diff.dot(f.deriv),
            y = diff.dot(g.deriv);
          const denom = x * x + y * y;
          if (denom < 4) continue;
          hit = depth;
          xa = (x * depth) / (denom + 7);
          xb = (y * depth) / (denom + 7);
        }
      if (hit > 0) {
        a.delta += xa;
        b.delta += xb;
      }
    }
    for (let it = 0; it < 5; it++) {
      for (const c of chain) if (!c.list) samples(c);
      for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) separatePair(chain[i], chain[j]);
      let changed = false;
      for (const c of chain) {
        const theta = clamp(c.angle + clamp(c.delta * 0.83, -0.28, 0.28), -0.68, 0.68) - c.angle;
        c.delta = 0;
        if (Math.abs(theta) < 0.001) continue;
        changed = true;
        c.angle += theta;
        c.list = null;
        const turn = new Q().setFromAxisAngle(c.axis, theta);
        for (let i = c.k; i < c.k + 3; i++) {
          if (i !== c.k) c.s.pos[i].sub(c.base).applyQuaternion(turn).add(c.base);
          c.s.rot[i].premultiply(turn);
        }
      }
      if (!changed) break;
    }
    // In a wide cross the separation swivel can lower an inner joint.
    // Its height is A + B cos(theta) + C sin(theta) on the same circle.
    // Pick the nearest angle clearing the glass without sliding either end.
    for (const { s, k, axis, base } of chain) {
      for (const [offset, floor] of [
        [1, 8.0],
        [2, 7.0],
      ]) {
        if (s.pos[k + offset].z >= floor) continue;
        const delta = s.pos[k + offset].clone().sub(base);
        const axial = axis.z * axis.dot(delta);
        const b = delta.z - axial,
          c = axis.x * delta.y - axis.y * delta.x;
        const phase = Math.atan2(c, b);
        const limit = Math.acos(clamp((floor - base.z - axial) / Math.max(1e-8, Math.hypot(b, c)), -1, 1));
        const turn = new Q().setFromAxisAngle(axis, phase - Math.sign(phase) * limit);
        for (let i = k; i < k + 3; i++) {
          if (i !== k) s.pos[i].sub(base).applyQuaternion(turn).add(base);
          s.rot[i].premultiply(turn);
        }
      }
    }
    return hands;
  }

  function compile(info, rig) {
    const decoded = readPresses(info, false);
    const { gestures, width, spanX, columns, rows } = decoded;
    if (!gestures.length || gestures.some((g) => g.finger > 7))
      throw Error("Choose a recorded two- to eight-finger performance.");
    const height = (width * 9) / 16,
      display = (width * (columns - 1)) / spanX;
    const duration = Math.max(info.duration || 0, ...gestures.map((g) => g.end));
    const field = { width, height, display, duration },
      digits = lengths(rig);
    const lists = [[], []],
      air = [[], []];
    const observations = plans(info, field);
    for (let f = 0; f < 8; f++) {
      lists[f % 2].push([]);
      air[f % 2].push(observations[f]);
    }
    for (const [i, g] of gestures.entries()) {
      g.number = i + 1;
      g.mm = g.points.map(([t, x, y]) => [
        t,
        (g.finger % 2 ? 1 : -1) * (x / (columns - 1) - 0.5) * display,
        (0.5 - y / (rows - 1)) * height,
      ]);
      lists[g.finger % 2][g.finger >> 1].push(g);
    }
    const timeline = palms(lists, digits, field);
    return {
      ...field,
      gestures,
      hand: decoded.hand,
      current(t) {
        return before(gestures, t);
      },
      pose(t) {
        const coords = timeline.map((track) => sample(track, t));
        separate(...coords);
        const arms = lists.map((hand, i) => makeHand(t, coords[i], hand, air[i], digits, rig, i ? 1 : -1));
        avoid(
          arms.map((arm) => arm.points),
          digits,
        );
        const hands = arms.map((arm) => finish(arm, digits, rig));
        oppose(arms, hands, rig);
        return spread(hands);
      },
    };
  }
  return { compile };
})();
