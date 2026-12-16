"use strict";
(async function handReplay() {
  const el = (id) => document.getElementById(id);
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const label = ["Index", "Middle", "Ring", "Little", "Thumb"];
  const kind = ["Tap", "Hold", "Flick", "Drag"];
  const palette = ["#baa5ff", "#68ebc5"];
  const pressName = (g) => (g.finger % 2 ? "Right " : "Left ") + label[g.finger >> 1].toLowerCase();
  const shortDigit = (f) => (f % 2 ? "R " : "L ") + label[f >> 1].toLowerCase();
  const action = (g) => (g.dual ? "Hold + flick" : kind[g.kind]);
  const film = el("film"),
    archive = el("archive"),
    menu = el("session"),
    seek = el("seek");
  const embedded = Boolean(archive);
  const setPressed = (b, on) => b.setAttribute("aria-pressed", String(on));
  const pressed = (b) => b.getAttribute("aria-pressed") === "true";
  const asClock = (t, fine = false) => {
    const ms = Math.max(0, Math.round(t * 1000));
    return (
      Math.floor(ms / 60000) +
      ":" +
      String(Math.floor(ms / 1000) % 60).padStart(2, "0") +
      (fine ? "." + String(ms % 1000).padStart(3, "0") : "")
    );
  };
  const showError = (msg) => {
    el("loading").hidden = false;
    el("loading").textContent = msg;
  };
  let stage, records, model;
  async function get(p, bin = false) {
    const response = await fetch(p);
    if (!response.ok) throw Error("Can't open " + p);
    return bin ? response.arrayBuffer() : response.json();
  }
  try {
    if (embedded) {
      records = JSON.parse(archive.textContent);
      model = HandModel.decode(Uint8Array.from(atob(el("mesh").textContent), (c) => c.charCodeAt(0)));
      archive.remove();
      el("mesh").remove();
    } else {
      const [bank, glb] = await Promise.all([get("hand-data"), get("hand.glb", true)]);
      records = bank;
      model = HandModel.decode(glb);
      const run = new URLSearchParams(location.search).get("run");
      if (run && /^[a-z0-9-]+$/.test(run)) {
        const path = "run/" + run + "/";
        try {
          const { title, replay, game } = await get(path + "study.json");
          records.unshift({ key: "current", title, replay, game, clip: path + "capture.mp4" });
        } catch {
          el("notice").textContent = "That session is no longer open. Showing saved performances.";
          el("notice").hidden = false;
        }
      }
    }
    stage = new HandStage(el("stage"), el("glass"), model);
  } catch (e) {
    console.error(e);
    showError(
      "The 3D view needs WebGL 2. Open this file in Chrome or Safari with hardware acceleration enabled.",
    );
    return;
  }
  let motion,
    session,
    cursor = -1,
    selected = -1,
    t = 0,
    playing = false,
    video = false;
  let frameId = 0,
    loop = null,
    speed = 0.5,
    started = 0,
    origin = 0,
    lead = 0,
    stop = 0;
  let capture = 0,
    lastMark = -1,
    stale = false,
    wasPlaying = false;
  const ids = [],
    times = el("moments");
  let pinned = -1;
  function pin(f) {
    pinned = pinned === f ? -1 : f;
    ids.forEach(({ row }, i) => setPressed(row, i === pinned));
    if (!pressed(el("bones"))) el("bones").click();
    else frame(t, selected < 0 ? null : selected);
  }
  const prefersReduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const opt = (text, key) => new Option(text, key);
  const groups = ["Recorded motion", "Reconstructed studies", "Reconstructed benchmark"];
  const buckets = groups.map((name) => {
    const group = document.createElement("optgroup");
    group.label = name;
    menu.append(group);
    return group;
  });
  for (const s of records) {
    const f = s.replay.fingers;
    const title = s.title + " · " + f + " fingers · " + s.replay.width_mm + " mm";
    buckets[s.replay.pose ? 0 : s.start == null && s.key !== "current" ? 2 : 1].append(opt(title, s.key));
  }
  for (const g of buckets) if (!g.children.length) g.remove();

  function menuForSession() {
    menu.value = session.key;
    el("songName").textContent = session.title;
    const badge = el("sourceMode");
    el("sourceBadge").classList.toggle("live", motion.live);
    const jumpLink = el("recordedRun");
    const counterpart = {
      44539: "live-eight",
      10875: "live-six",
      24135: "live-lay-down",
      six: "live-six",
      two: "live-two",
      phone: "live-phone",
      relay: "live-relay",
      wide: "live-two",
    }[session.key];
    jumpLink.hidden = !counterpart || !records.some((s) => s.key === counterpart);
    if (jumpLink.hidden) jumpLink.removeAttribute("href");
    else jumpLink.href = "#" + counterpart;
    const partner = {
      "live-phone": "live-relay",
      "live-relay": "live-phone",
      "live-frog-tablet": "live-frog-phone",
      "live-frog-phone": "live-frog-tablet",
    }[session.key];
    const other = records.find((s) => s.key === partner);
    const compare = el("compareSize");
    compare.hidden = el("comparisonNote").hidden = !other;
    compare.onclick = null;
    if (other) {
      compare.textContent = "Switch to " + other.replay.width_mm + " mm";
      compare.onclick = () => {
        if (stale) return;
        // The first actual down is the reference for each independent take.
        const ms = Math.round(1000 * (t - motion.gestures[0].time));
        history.replaceState(null, "", "#" + partner + "/after/" + ms);
        openSession(partner, null, playing, ms).catch(reportFailure);
      };
    }
    badge.textContent = motion.live ? "Recorded motion" : "Reconstructed";
    badge.title = motion.live ? "Joint poses from the Android run" : "Modeled from archived touches";
    document.title = session.title + " · PhiraMind in 3D";
    el("facts").textContent =
      motion.gestures.length.toLocaleString("en-US") +
      " presses  ·  " +
      session.replay.fingers +
      " fingers  ·  " +
      motion.width +
      " mm" +
      (motion.live && Number.isFinite(session.game?.accuracy_pct)
        ? "  ·  " + session.game.accuracy_pct.toFixed(2) + "% accuracy"
        : "");
    el("archiveNote").textContent =
      records.length +
      " sessions available. The player can show a grid when a recording is missing. The game recordings are silent.";
    for (const name of ["left", "right"]) el(name).replaceChildren();
    ids.length = 0;
    pinned = -1;
    for (let f = 0; f < session.replay.fingers; f++) {
      const row = document.createElement("button"),
        text = document.createElement("b"),
        indicator = document.createElement("i"),
        note = document.createElement("small");
      text.textContent = label[f >> 1];
      row.title = "Inspect " + pressName({ finger: f }).toLowerCase();
      row.setAttribute("aria-label", row.title);
      setPressed(row, false);
      row.onclick = () => pin(f);
      row.append(indicator, text, note);
      el(f % 2 ? "right" : "left").append(row);
      ids.push({ row, note });
    }
    const list = motion.gestures;
    times.length = 1;
    const add = (name, g) => {
      if (!g) return;
      const note = opt(name + "  ·  " + asClock(g.time), String(g.number));
      times.add(note);
    };
    const live = new Set();
    let peak = 0,
      peakG;
    for (const g of list) {
      for (const q of live) if (q.end <= g.time) live.delete(q);
      live.add(g);
      if (live.size > peak) {
        peak = live.size;
        peakG = g;
      }
    }
    const maxBy = (items, metric) =>
      items.reduce((acc, g) => (!acc || metric(g) > metric(acc) ? g : acc), null);
    if (peak > 1) add(peak + " fingers down", peakG);
    add(
      "Rapid alternation",
      list.find((g) => g.roll),
    );
    add(
      "Tap during a hold",
      list.find((g) => g.kind === 0 && g.anchor),
    );
    add(
      "Longest hold",
      maxBy(
        list.filter((g) => g.kind === 1),
        (g) => g.end - g.time,
      ),
    );
    add(
      "Longest drag",
      maxBy(
        list.filter((g) => g.kind === 3),
        (g) => g.path,
      ),
    );
    add(
      "Flick",
      list.find((g) => g.kind === 2),
    );
    add(
      "Hold and flick",
      list.find((g) => g.dual),
    );
    add(
      "Widest reach",
      maxBy(list, (g) => g.reach || 0),
    );
    el("duration").textContent = asClock(motion.duration);
    seek.max = motion.duration;
  }

  function track() {
    if (!motion) return;
    const chart = el("roll"),
      w = chart.clientWidth,
      h = chart.clientHeight;
    if (!w || !h) return;
    const dpr = Math.min(2, devicePixelRatio);
    chart.width = Math.round(w * dpr);
    chart.height = Math.round(h * dpr);
    const c = chart.getContext("2d");
    c.scale(dpr, dpr);
    const cols = Math.max(12, Math.floor(w / 3));
    const n = [new Float32Array(cols), new Float32Array(cols)];
    for (const g of motion.gestures) {
      const lane = n[g.finger % 2];
      const a = Math.min(cols - 1, Math.floor((cols * g.time) / motion.duration));
      const b = Math.min(cols - 1, Math.floor((cols * g.end) / motion.duration));
      lane[a] += 1;
      for (let k = a + 1; k <= b; k++) lane[k] += 0.52;
    }
    const peak = Math.max(2, ...n[0], ...n[1]);
    const mid = h / 2;
    c.fillStyle = "#ffffff1a";
    c.fillRect(0, mid - 0.5, w, 1);
    for (const [i, side] of n.entries()) {
      c.fillStyle = palette[i];
      for (let k = 0; k < side.length; k++) {
        const amt = side[k];
        if (!amt) continue;
        const size = 3 + (mid - 5) * Math.pow(amt / peak, 0.75);
        c.globalAlpha = 0.48 + 0.5 * Math.sqrt(amt / peak);
        c.fillRect((k * w) / cols, mid + (i ? 1 : -1 - size), (w / cols) * 0.68, size);
      }
    }
    c.globalAlpha = 1;
    if (loop) {
      const a = (w * loop[0]) / motion.duration,
        b = (w * loop[1]) / motion.duration;
      c.fillStyle = "#0b0c18a2";
      c.fillRect(0, 0, a, h);
      c.fillRect(b, 0, w - b, h);
      c.fillStyle = "#c8b2ff";
      c.fillRect(a, 0, 1.5, h);
      c.fillRect(b, 0, 1.5, h);
      c.fillStyle = "#b59dff2b";
      c.fillRect(a, 0, b - a, h);
    }
  }

  function diagram(states) {
    const canvas = el("field"),
      ctx = canvas.getContext("2d");
    const w = canvas.width,
      h = canvas.height;
    ctx.fillStyle = "#141d31";
    ctx.fillRect(0, 0, w, h);
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#a2cfff15";
    ctx.beginPath();
    const scale = w / motion.display;
    for (let k = -12; k <= 12; k++) {
      const a = k * scale * 10;
      ctx.moveTo(w / 2 + a, 0);
      ctx.lineTo(w / 2 + a, h);
      ctx.moveTo(0, h / 2 + a);
      ctx.lineTo(w, h / 2 + a);
    }
    ctx.stroke();
    ctx.fillStyle = "#a5b7d3";
    ctx.font = "500 21px system-ui";
    ctx.fillText("Touch trace", 28, 40);
    for (const g of motion.gestures) {
      if (g.time > t + 0.4) break;
      if (g.end < t - 0.34) continue;
      const x = (g.points[0][1] * w) / (session.replay.stream_size?.[0] - 1 || 959);
      const y = (g.points[0][2] * h) / (session.replay.stream_size?.[1] - 1 || 539);
      ctx.globalAlpha = clamp(1 - Math.max(t - g.end, g.time - t) / 0.39, 0, 1);
      ctx.strokeStyle = palette[g.finger % 2];
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(x, y, 10 + 50 * Math.max(0, g.time - t), 0, Math.PI * 2);
      ctx.stroke();
      if (g.time < t) {
        ctx.lineWidth = 6;
        ctx.beginPath();
        for (const p of g.mm) {
          if (p[0] > t) break;
          ctx.lineTo(w / 2 + p[1] * scale * (g.finger % 2 ? 1 : -1), h / 2 - p[2] * scale);
        }
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }
  function frame(at, focus = null) {
    if (!motion) return;
    t = clamp(at, 0, motion.duration);
    cursor = motion.current(t);
    const hit = focus ?? cursor;
    const g = motion.gestures[hit];
    const finger = pinned < 0 ? (g?.finger ?? 0) : pinned;
    stage.focus = finger;
    const states = stage.frame(t);
    if (!video) diagram(states);
    if (g) {
      if (hit !== lastMark) {
        el("gesture").textContent = pressName(g) + "  ·  " + action(g) + "  ·  #" + g.number;
      }
    } else el("gesture").textContent = "Waiting for the first press";
    lastMark = hit;
    for (let f = 0; f < ids.length; f++) {
      const pad = states[f % 2].pads[f >> 1];
      const down = pad.down;
      ids[f].row.classList.toggle("down", !!down);
      ids[f].row.classList.toggle("limited", pad.limited);
      const name = pad.limited ? pad.error.toFixed(1) + " mm off" : down ? action(down) : "";
      if (ids[f].note.textContent !== name) ids[f].note.textContent = name;
    }
    if (pressed(el("bones"))) {
      const pad = states[finger % 2].pads[finger >> 1];
      el("digit").textContent = pressName({ finger });
      el("bend").textContent = "  " + Math.round(pad.bend) + "°";
      el("lift").textContent = Math.max(0, pad.point.z - pad.r).toFixed(1) + " mm";
      el("velocity").textContent = Math.round(motion.speed(t, finger)) + " mm/s";
      el("gap").textContent = motion.clearance.toFixed(2) + " mm";
      el("pair").textContent = " · " + motion.nearest.map(shortDigit).join(" / ");
    }
    el("clock").textContent = asClock(t, true);
    seek.value = t;
    seek.setAttribute("aria-valuetext", asClock(t, true));
    el("needle").style.left = (t / motion.duration) * 100 + "%";
  }
  function jump(next, focus = null) {
    selected = focus ?? -1;
    t = clamp(next, 0, motion.duration);
    if (video && film.readyState >= 1) film.currentTime = Math.min(t, film.duration - 0.001);
    started = performance.now();
    origin = t;
    frame(t, focus);
  }
  function setLoop(bounds) {
    loop = bounds;
    setPressed(el("loop"), !!loop);
    track();
  }
  function draw(now) {
    if (!playing) return;
    const time = video ? film.currentTime : origin + ((now - started) * speed) / 1000;
    if (loop && (time >= loop[1] || time < loop[0] - 0.08)) {
      jump(loop[0]);
    } else if (time >= stop || (video && film.ended)) {
      if (!loop) {
        pause();
        jump(Math.min(time, motion.duration));
        return;
      }
      jump(loop[0]);
    } else frame(time);
    if (playing) frameId = requestAnimationFrame(draw);
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(frameId);
    film.pause();
    el("toggle").setAttribute("aria-label", "Play");
  }
  function play() {
    if (!motion || playing || stale) return;
    if (!loop && t >= stop - 0.012) jump(lead);
    selected = -1;
    origin = t;
    started = performance.now();
    playing = true;
    el("toggle").setAttribute("aria-label", "Pause");
    if (video) {
      film.playbackRate = speed;
      film.play().catch((e) => {
        if (playing && e.name !== "AbortError") pause();
      });
    }
    frameId = requestAnimationFrame(draw);
  }
  function switchCamera(name) {
    stage.view(name);
    for (const b of document.querySelectorAll("[data-angle]")) setPressed(b, b.dataset.angle === name);
  }
  function step(delta) {
    if (!motion) return;
    pause();
    setLoop(null);
    const from =
      selected === -1 ? cursor + (delta < 0 && motion.gestures[cursor]?.time < t - 0.008 ? 1 : 0) : selected;
    const index = clamp(from + delta, 0, motion.gestures.length - 1);
    jump(motion.gestures[index].time, index);
  }

  async function openSession(key, press = null, autoplay = true, afterMs = null) {
    const item = records.find((s) => s.key === key) || records[0];
    pause();
    stale = true;
    const token = ++capture;
    session = item;
    el("loading").textContent = "Preparing " + item.title + "…";
    el("loading").hidden = false;
    await new Promise((r) => requestAnimationFrame(r));
    if (token !== capture) return;
    motion = HandMotion.compile(item.replay, model.rig);
    stage.load(motion);
    const first = motion.gestures[0],
      last = motion.gestures.at(-1);
    lead = Math.max(0, first.time - 0.83);
    stop = Math.min(motion.duration, last.end + 0.8);
    const focus = Number.isInteger(press) && press > 0 && press <= motion.gestures.length ? press - 1 : null;
    let start = focus !== null ? motion.gestures[focus].time : (item.start ?? lead);
    if (Number.isSafeInteger(afterMs)) start = clamp(first.time + afterMs / 1000, 0, stop);
    selected = -1;
    lastMark = -1;
    menuForSession();
    setLoop(null);
    const init = (withVideo) => {
      if (token !== capture) return;
      video = withVideo;
      stale = false;
      film.hidden = !video;
      el("field").hidden = video;
      el("field").height = Math.round((960 * motion.height) / motion.display);
      if (video) {
        stop = Math.min(stop, film.duration - 0.001);
        film.playbackRate = speed;
      }
      jump(start, focus);
      el("loading").hidden = true;
      if (autoplay && !prefersReduced && focus === null) play();
    };
    film.onloadedmetadata = null;
    film.onerror = null;
    film.pause();
    film.removeAttribute("src");
    film.load();
    if (item.clip) {
      film.onerror = () => {
        if (token !== capture) return;
        if (stale) init(false);
        else {
          const time = t;
          video = false;
          film.hidden = true;
          el("field").hidden = false;
          jump(time);
        }
      };
      film.onloadedmetadata = () => init(Number.isFinite(film.duration) && film.duration > start);
      film.src = item.clip;
      film.load();
    } else init(false);
  }

  for (const b of document.querySelectorAll("[data-angle]")) b.onclick = () => switchCamera(b.dataset.angle);
  stage.onOrbit = () => document.querySelectorAll("[data-angle]").forEach((b) => setPressed(b, false));
  stage.onReset = () => switchCamera("player");
  el("reset").onclick = stage.onReset;
  el("out").onclick = () => stage.adjust(1 / 1.18);
  el("in").onclick = () => stage.adjust(1.18);
  el("bones").onclick = () => {
    const x = !pressed(el("bones"));
    if (!x) {
      pinned = -1;
      ids.forEach(({ row }) => setPressed(row, false));
    }
    setPressed(el("bones"), x);
    setPressed(el("hideHands"), false);
    stage.mode(x ? "xray" : "solid");
    el("mechanics").hidden = !x;
    frame(t, selected < 0 ? null : selected);
  };
  el("hideHands").onclick = () => {
    const hidden = !pressed(el("hideHands"));
    setPressed(el("hideHands"), hidden);
    setPressed(el("bones"), false);
    pinned = -1;
    ids.forEach(({ row }) => setPressed(row, false));
    stage.mode(hidden ? "off" : "solid");
    el("mechanics").hidden = true;
  };
  el("touches").onclick = () => {
    stage.show = !stage.show;
    setPressed(el("touches"), stage.show);
    frame(t, selected < 0 ? null : selected);
  };
  el("toggle").onclick = () => (playing ? pause() : play());
  el("begin").onclick = () => {
    if (!motion) return;
    setLoop(null);
    jump(lead);
    play();
  };
  el("next").onclick = () => step(1);
  el("back").onclick = () => step(-1);
  el("loop").onclick = () => {
    if (!motion) return;
    if (loop) {
      setLoop(null);
      return;
    }
    const a = clamp(t - 2, 0, Math.max(0, stop - 4));
    setLoop([a, Math.min(stop, a + 4)]);
    jump(a);
    play();
  };
  const rate = el("speed");
  rate.onchange = () => {
    speed = Number(rate.value);
    if (video) film.playbackRate = speed;
    origin = t;
    started = performance.now();
    el("rateValue").textContent = speed + "×";
  };
  menu.onchange = () => {
    history.replaceState(null, "", "#" + menu.value);
    openSession(menu.value).catch(reportFailure);
  };
  times.onchange = () => {
    const n = Number(times.value);
    if (!n) return;
    const hit = motion.gestures[n - 1];
    times.selectedIndex = 0;
    pause();
    setLoop(null);
    jump(hit.time, n - 1);
    history.replaceState(null, "", "#" + session.key + "/press/" + n);
  };
  seek.onpointerdown = () => {
    wasPlaying = playing;
    pause();
  };
  seek.oninput = () => {
    const dest = Number(seek.value);
    if (loop && (dest < loop[0] || dest > loop[1])) setLoop(null);
    jump(dest);
  };
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"])
    seek.addEventListener(type, () => {
      if (wasPlaying) play();
      wasPlaying = false;
    });
  const tool = el("previewTime");
  seek.onpointermove = (e) => {
    const rect = seek.getBoundingClientRect();
    const dx = clamp(e.clientX - rect.left, 0, rect.width);
    tool.textContent = asClock((dx / rect.width) * motion.duration, true);
    tool.style.left = clamp(dx, 15, rect.width - 20) + "px";
    tool.hidden = false;
  };
  seek.onpointerleave = () => {
    tool.hidden = true;
  };
  el("about").onclick = () => {
    pause();
    el("guide").showModal();
  };
  el("full").onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await el("player").requestFullscreen();
    } catch {
      el("notice").textContent = "This browser does not support full screen.";
      el("notice").hidden = false;
      setTimeout(() => {
        el("notice").hidden = true;
      }, 2800);
    }
  };
  if (!document.fullscreenEnabled) el("full").hidden = true;
  document.addEventListener("fullscreenchange", () => {
    const msg = document.fullscreenElement ? "Exit full screen" : "Full screen";
    el("full").setAttribute("aria-label", msg);
    el("full").title = msg + " (F)";
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  const keys = {
    " ": "toggle",
    k: "toggle",
    arrowleft: "back",
    arrowright: "next",
    x: "bones",
    r: "reset",
    t: "touches",
    h: "hideHands",
    l: "loop",
    f: "full",
    "-": "out",
    "=": "in",
    "+": "in",
    "?": "about",
    home: "begin",
  };
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || el("guide").open || stale) return;
    if (e.target.matches("select") && ![" ", "ArrowLeft", "ArrowRight"].includes(e.key)) return;
    if (e.target.matches("button") && e.key === " ") return;
    if (e.key >= "1" && e.key <= "4" && e.key.length === 1) {
      switchCamera(["player", "overhead", "profile", "front"][Number(e.key) - 1]);
      return;
    }
    const key = keys[e.key.toLowerCase()];
    if (key) {
      e.preventDefault();
      el(key).click();
    }
  });
  function reportFailure(e) {
    console.error(e);
    showError("This performance could not be opened. Choose another recording above.");
  }
  el("stage").addEventListener("webglcontextlost", () => {
    pause();
    showError("Graphics were interrupted. Reload this page to restore the view.");
  });
  new ResizeObserver(() => {
    stage.resize();
    track();
  }).observe(el("viewport"));
  function go() {
    const parts = location.hash.slice(1).split("/");
    const focus = parts[1] === "press" ? Number(parts[2]) : null;
    const ms = parts[1] === "after" ? Number(parts[2]) : null;
    openSession(parts[0] || records[0].key, focus, ms === null, ms).catch(reportFailure);
  }
  window.addEventListener("hashchange", go);
  go();
})();
