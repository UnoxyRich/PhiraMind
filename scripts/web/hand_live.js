"use strict";
// Optional, read-only Studio preview. Load the renderer on request. Failure
// never reaches the polling loop or the process that makes touch decisions.
globalThis.HandPreview = (() => {
  let assets;
  function script(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = reject;
      document.head.append(s);
    });
  }
  async function load() {
    const mesh = fetch("hand.glb").then((r) => {
      if (!r.ok) throw Error("Hand asset unavailable");
      return r.arrayBuffer();
    });
    const renderer = script("hand-3d.js").then(() =>
      Promise.all(["hand_model.js", "hand_motion.js", "hand_scene.js"].map(script)),
    );
    const [raw] = await Promise.all([mesh, renderer]);
    return HandModel.decode(new Uint8Array(raw));
  }

  return function preview(onError) {
    const el = (id) => document.getElementById(id);
    const toggle = el("live3d"),
      box = el("spatial"),
      canvas = el("liveStage"),
      image = el("liveGlass");
    const bones = el("liveBones");
    let stage,
      model,
      stream,
      latest,
      width,
      epoch = 0;
    let automatic = false, attempted = false;
    let active = false,
      xray = false,
      touches = true;

    function layout() {
      toggle.setAttribute("aria-pressed", String(active));
      bones.setAttribute("aria-pressed", String(xray));
      bones.hidden = !active;
      el("hoverToggle").hidden = active;
      box.hidden = !active;
    }
    function disable() {
      epoch++;
      active = false;
      xray = false;
      toggle.disabled = false;
      toggle.textContent = "3D hands";
      image.removeAttribute("src");
      layout();
    }
    function failed() {
      disable();
      onError("The 3D preview needs WebGL 2. The player and 2D touch preview are still running.");
    }
    function paint() {
      if (!active || !latest?.pose) return;
      try {
        const hands = stream.read(latest);
        stage.show = touches;
        stage.frame(latest.elapsed, hands);
        image.src = el("screen").src;
      } catch {
        failed();
      }
    }
    toggle.onclick = async () => {
      if (active) {
        disable();
        return;
      }
      if (!latest?.pose) return;
      const token = ++epoch;
      toggle.textContent = "Opening…";
      toggle.disabled = true;
      try {
        assets ??= load();
        model = await assets;
        if (token !== epoch) return;
        if (!stage) {
          stage = new HandStage(canvas, image, model);
          stage.onReset = () => stage.view("player");
          new ResizeObserver(() => {
            if (active) stage.resize();
          }).observe(box);
          canvas.addEventListener("webglcontextlost", () => {
            if (active) failed();
          });
        }
        stream = HandMotion.monitor(width, model.rig);
        active = true;
        layout();
        stage.load(stream);
        stage.mode("solid");
        stage.view("player");
        paint();
      } catch {
        assets = null;
        if (token === epoch) failed();
      } finally {
        if (token === epoch) {
          toggle.disabled = false;
          toggle.textContent = "3D hands";
        }
      }
    };
    bones.onclick = () => {
      if (!active) return;
      xray = !xray;
      layout();
      stage.mode(xray ? "xray" : "solid");
      paint();
    };
    return {
      auto(value) { automatic = !!value; },
      reset() {
        attempted = false;
        latest = null;
        toggle.hidden = true;
        disable();
      },
      update(frame, mm, markers) {
        if (active && (width !== mm || !frame.pose)) disable();
        latest = frame;
        width = mm;
        touches = markers;
        toggle.hidden = !frame.pose;
        if (automatic && frame.pose && !attempted) { attempted = true; toggle.onclick(); }
        paint();
      },
      markers(enabled) {
        touches = enabled;
        paint();
      },
    };
  };
})();
