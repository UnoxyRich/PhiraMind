"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const show = (id, visible) => { $(id).toggleAttribute("hidden", !visible); };
  const text = (id, value) => { $(id).textContent = value; };
  const fmt = n => Number(n).toLocaleString("en-US");
  const time = seconds => Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
  const node = (kind, content, cls) => {
    const e = document.createElement(kind);
    if (content !== undefined) e.textContent = content;
    if (cls) e.className = cls;
    return e;
  };
  const modes = {
    boot: ["Preparing Android", "The first launch can take a minute."],
    load: ["Opening chart", "Phira is running in offline guest mode."],
    start: ["Starting live play", "The agent watches for the gameplay screen."],
    save: ["Reading results", "Checking the judgment counts and touch log."],
    stopping: ["Stopping play", "Ending the current session."]
  };
  const palette = ["#4782eb", "#16ac91", "#e35470", "#e5a024"];
  const trails = ["#84caff", "#6bf5cd", "#ff838a", "#ffdf77"];
  const fingerName = f => (f%2?"R":"L")+String(1+Math.floor(f/2));
  const keys = [];
  const fingerTypes = ["index","middle","ring","little"];
  let approach = false;
  for (const f of [6,4,2,0,1,3,5,7]) {
    const key=node("span",fingerName(f));
    key.title=(f%2?"Right ":"Left ")+fingerTypes[Math.floor(f/2)]+" finger";
    key.style.setProperty("--height", [29,34,31,24][Math.floor(f/2)]+"px");
    $("fingerKeys").append(key);
    keys[f]=key;
  }
  function updateKeys(frame) {
    const glow = new Map((frame?.hover || []).map(([f])=>[f,true]));
    const pressed = new Map();
    for (const [f,k,a] of frame?.pointers || []) if(a>0.5) pressed.set(f,k);
    keys.forEach((key,f)=>{
      key.classList.toggle("unavailable", f>=Number($("digits").value));
      key.classList.toggle("ready",glow.has(f));
      key.classList.toggle("playing",pressed.has(f));
      key.style.setProperty("--color",trails[pressed.get(f)] || "transparent");
    });
  }
  $("digits").onchange=()=>updateKeys(null);
  // Width refers to the central playfield, not the device's entire glass.
  const widthPicker = $("width"), measure = $("measureDialog");
  let fieldWidth = Number(widthPicker.value), measured = null, lastMeasurement = null;
  function selectWidth(mm) {
    const value = String(mm);
    if (!Array.from(widthPicker.options).some(o=>o.value===value)) {
      measured?.remove();
      measured = new Option("Custom · "+value+" mm",value);
      widthPicker.add(measured,widthPicker.options.length-1);
    }
    fieldWidth = mm;
    widthPicker.value = value;
  }
  function previewWidth() {
    const width = $("panelWidth").valueAsNumber;
    const input = $("panelHeight");
    const height = input.value ? input.valueAsNumber : width*9/16;
    const ratio = width/height;
    const active = Math.min(width,height*16/9);
    const mm = Math.round(active);
    let problem = "";
    if (!$("panelWidth").validity.valid)
      problem = "Enter the display width in millimeters.";
    else if (!input.validity.valid || !Number.isFinite(ratio))
      problem = "Enter the display height in millimeters or leave it blank.";
    else if (ratio < 16/9-.03 || ratio > 2.42)
      problem = "Use a landscape display from 16∶9 to 2.42∶1, or enter only the active field width.";
    else if (mm<110 || mm>360)
      problem = "The playfield must be between 110 and 360 mm wide.";
    $("measureApply").disabled = !!problem;
    $("panelSummary").classList.toggle("issue",!!problem);
    $("panelPreview").classList.toggle("issue",!!problem);
    if (problem) {
      text("panelSummary",problem);
      return null;
    }
    const field = $("panelField");
    field.style.width = (100*active/width)+"%";
    field.style.setProperty("--gap", (5000/active)+"%");
    field.style.setProperty("--grid", (1000/active)+"%");
    $("panelPreview").style.aspectRatio = String(ratio);
    const margin = (width-active)/2;
    text("panelSummary",mm+" mm playfield" + (margin>=.05 ?
      " · "+Number(margin.toFixed(1))+" mm on each side" : " · Full width"));
    return mm;
  }
  widthPicker.onchange=()=>{
    if (widthPicker.value !== "measure") return selectWidth(Number(widthPicker.value));
    widthPicker.value = String(fieldWidth);
    const saved = fieldWidth === lastMeasurement?.mm ? lastMeasurement : null;
    $("panelWidth").value = saved?.width ?? String(fieldWidth);
    $("panelHeight").value = saved?.height ?? "";
    previewWidth();
    measure.showModal();
    $("panelWidth").select();
  };
  $("measureForm").oninput = previewWidth;
  $("measureCancel").onclick = ()=>measure.close();
  $("measureForm").onsubmit=e=>{
    e.preventDefault();
    const mm = previewWidth();
    if (mm===null || widthPicker.disabled) return;
    selectWidth(mm);
    lastMeasurement = {mm,width:$("panelWidth").value,height:$("panelHeight").value};
    measure.close();
  };
  const glyphs = [
    '<circle cx="11" cy="11" r="6" fill="none" stroke-width="3"/>',
    '<rect x="7.5" y="2" width="7" height="18" rx="3.5" transform="rotate(27 11 11)"/>',
    '<path d="m3 15 8-9 8 9" fill="none" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round"/>',
    '<path d="m11 3 8 8-8 8-8-8z"/>'
  ];
  const counts = [];
  ["Tap", "Hold", "Flick", "Drag"].forEach((name,i) => {
    const item = node("div");
    item.innerHTML = '<svg aria-hidden="true" viewBox="0 0 22 22" stroke="' + palette[i] + '" fill="' + palette[i] + '">' + glyphs[i] + "</svg>";
    counts[i] = node("b", "0");
    item.append(node("span", name), counts[i]);
    $("types").appendChild(item);
  });
  let songs = [], visible = [], listed = 0, selected, last = -1, phase = "", run = null;
  let busy = false, pending = false, overlay = true, quit = false, timer, benchLoaded = false;
  let lastFrame, failures = 0, desktop = false;
  const preview3D = HandPreview(note=>message(note,true));
  const lanes = $("timeline").getContext("2d"), hands = $("hands").getContext("2d");
  const idle = p => ["ready", "done", "failed", "stopped"].includes(p);
  const message = (str, issue=false) => {
    text("message", str || "");
    $("message").className = issue ? "issue" : "";
    show("message", Boolean(str));
  };

  async function command(name, data={}) {
    const res = await fetch(name, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
    const result = await res.json();
    if (!res.ok) throw new Error(result.error || "Cannot start this run.");
  }
  function drawCounts(values) {
    counts.forEach((item,i) => { item.textContent = fmt(values[i]); });
  }
  function showMix(song) {
    show("mix",true);
    show("roll",false);
    text("statsTitle","Chart notes");
    text("statsLabel", song.notes === null ? "Available after play" : fmt(song.notes) + " notes");
    drawCounts(song.counts);
    const density = $("mix");
    density.replaceChildren();
    song.counts.forEach((n,i) => {
      if (!n) return;
      const strip = node("i");
      strip.style.flex = String(n);
      strip.style.backgroundColor = palette[i];
      density.appendChild(strip);
    });
    text("finePrint", desktop ? "Live Phira audio · Judgment-line 3D hands" : "Only the game screen goes to the model. Audio stays off during play.");
  }
  function drawHands(frame) {
    updateKeys(frame);
    hands.clearRect(0, 0, 960, 540);
    if (!overlay || !frame) return;
    const ctx = hands;
    ctx.save();
    if (approach) window.drawHover(ctx,frame.hover || []);
    for (const [finger,kind,alpha,path] of frame.pointers) {
      const color = trails[kind];
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = color;
      ctx.lineWidth = 6;
      for (let i = 1; i < path.length; i++) {
        ctx.beginPath();
        ctx.globalAlpha = alpha * i / path.length;
        ctx.moveTo(path[i-1][0]*959, path[i-1][1]*539);
        ctx.lineTo(path[i][0]*959, path[i][1]*539);
        ctx.stroke();
      }
      const [u,v] = path[path.length-1], x = u*959, y = v*539;
      ctx.globalAlpha = alpha;
      ctx.fillStyle = color;
      ctx.strokeStyle = "#172039";
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(x,y,17,0,Math.PI*2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#0b2337";
      ctx.font = 'bold 14px "Helvetica Neue",sans-serif';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(fingerName(finger),x,y+0.5);
    }
    ctx.restore();
  }
  function roll(frame) {
    const w = 960, h = 76;
    lanes.clearRect(0,0,w,h);
    for(let i=0;i<8;i++) {
      lanes.fillStyle = "#cbd3df";
      lanes.fillRect(0, 4+i*9.5, w, 1);
    }
    for(const [finger,kind,a,b] of frame.bars) {
      lanes.fillStyle = palette[kind];
      const x = w*(1-a/6);
      lanes.fillRect(x,1+finger*9.5, Math.max(5,w*(a-b)/6),7);
    }
    lanes.fillStyle = "#1a2337";
    lanes.fillRect(w-2,0,2,h);
  }
  function frame(data) {
    lastFrame = data;
    last = data.seq;
    $("screen").src = "data:image/jpeg;base64," + data.image;
    preview3D.update(data,Number($("width").value),overlay);
    drawHands(data);
    show("screen",true);
    show("tools",true);
    show("intro",false);
    show("roll",true);
    show("mix",false);
    text("statsTitle", "Finger activity");
    text("statsLabel", data.contacts + " down  /  " + data.peak + " peak");
    text("liveTag", "Live  " + time(data.elapsed));
    const hz=data.controller_hz;
    const pace=Number.isFinite(hz) ? " · "+hz.toFixed(1)+" controller frames/s" : "";
    const hint=Number.isFinite(hz) && hz<40 ? " Low frame rate can delay taps. Close other emulators or heavy apps." : "";
    text("finePrint", "Last 6 seconds · " + fmt(data.downs) + " presses so far" + pace +
      (data.latency == null ? "" : " · " + data.latency.toFixed(2) + " ms median processing") + hint);
    drawCounts(data.counts);
    roll(data);
  }
  function level(song) {
    if (song.split === "demo") return song.level;
    const kind = song.level.match(/^(EZ|HD|IN|AT|SP|EX|Legacy)\b/i);
    const value = Number(song.difficulty).toFixed(1).replace(/\.0$/, "");
    return (kind ? kind[0] + " " : "Lv. ") + value;
  }
  function controls() {
    show("archivedRun", Boolean(!desktop && selected?.benchmark && !busy && !pending));
    $("action").disabled = !selected || (!busy && !!selected.issue) || pending || phase === "stopping" || phase === "save";
    $("action").classList.toggle("stop", busy);
    $("action").querySelector("span").textContent = busy ? (phase === "save" ? "Saving…" : "Stop") : (phase === "done" ? "Play again" : "Play with AI");
    show("playIcon",!busy); show("stopIcon",busy);
    $("quit").disabled = pending || busy;
    $("importChart").disabled = pending || busy;
    $("width").disabled = $("digits").disabled = pending || busy;
    document.querySelectorAll(".song").forEach(item => {
      item.disabled = busy || pending;
      item.setAttribute("aria-pressed", String(Number(item.dataset.key) === selected?.id));
    });
  }
  function choose(song) {
    preview3D.reset();
    selected = song;
    $("archivedRun").href = "#replay-" + song.id;
    $("compareHands").href = song.split==="val" ? "compare#song-"+song.id : "compare";
    const recording = ({0:"live-two","-1":"live-phone",10875:"live-six",44539:"live-eight",24135:"live-lay-down",37329:"live-frog-tablet"})[song.id] || (song.benchmark?song.id:null);
    $("hands3d").href=recording?"hands#"+recording:"hands";
    const welcome = song.id === 0, relay = song.id === -1;
    const cover = $("cover");
    const next = new Image();
    const thumb = document.querySelector('.song[data-key="' + song.id + '"] img');
    if (thumb?.complete && song.id) cover.src = thumb.src;
    next.onload = () => { if (selected.id === song.id) cover.src = next.src; };
    next.src = "art/" + song.id;
    text("headline",song.name);
    $("headline").classList.toggle("long",Array.from(song.name).reduce((n,c) => n+(c.codePointAt(0)>255?1.7:1),0) > 18);
    text("stageTag", welcome ? "Original calibration chart" : relay ? "Original finger exercise" : song.split === "imported" ? "Imported chart" : "Chart " + song.id);
    text("artist", song.composer);
    text("title",welcome ? "Calibration run" : song.name);
    text("subline",level(song) + "   /   " + time(song.duration) + "   /   " + (welcome ? "All four gestures" : relay ? "Rolls, chords and handoffs" : "Chart by " + song.charter));
    show("cover",true); show("intro",true); show("tools",false);
    show("screen",false); show("loading",false); show("downloads",false);
    drawHands(null); showMix(song); message(song.issue || "", Boolean(song.issue));
    lastFrame = null;
    phase = "ready";
    controls();
  }
  function addRows() {
    $("more")?.remove();
    for (const song of visible.slice(listed,listed+32)) {
      const row = node("div");
      row.setAttribute("role","listitem");
      const button = node("button",undefined,"song");
      button.dataset.key = song.id;
      button.title = song.name + " — " + song.composer + (song.id > 0 ? " (#" + song.id + ")" : "");
      button.setAttribute("aria-pressed",String(song.id === selected?.id));
      button.disabled = busy || pending;
      const art = node("img");
      art.width=art.height=49; art.loading="lazy"; art.alt="";
      art.src = "thumb/" + song.id;
      const track = node("div",undefined,"track");
      track.append(node("span", song.name),node("small",song.issue ? "Missing media" : song.composer || song.charter));
      const meta = node("div",level(song),"level");
      meta.appendChild(node("small",time(song.duration)));
      button.append(art,track,meta);
      button.addEventListener("click", () => {
        if (busy || pending) return;
        choose(song);
        if (desktop && !song.issue) $("action").onclick();
        if (innerWidth <= 870) $("stage").scrollIntoView({block:"nearest"});
      });
      row.appendChild(button);
      $("songs").appendChild(row);
      listed++;
    }
    if (listed < visible.length) {
      const more = node("button","Show more songs");
      more.id = "more";
      more.onclick=addRows; $("songs").append(more);
    }
  }
  function filter() {
    const q = $("find").value.toLocaleLowerCase().trim();
    const band = $("levels").value;
    visible = songs.filter(s => {
      const d = s.difficulty;
      if (band !== "all" && (d<8?"easy":d<13?"middle":d<16?"hard":"expert") !== band) return false;
      return !q || [s.id,s.name,s.charter,s.composer,s.level].join(" ").toLocaleLowerCase().includes(q);
    });
    const order = $("sort").value;
    if(order === "title") visible.sort((a,b) => a.name.localeCompare(b.name));
    if(order === "level") visible.sort((a,b) => a.difficulty-b.difficulty);
    if(order === "length") visible.sort((a,b) => a.duration-b.duration);
    if(order === "notes") visible.sort((a,b) => b.notes-a.notes);
    if(order === "featured") {
      const picks = [0,-1,3591,11286,13160,30647,51450];
      const rank = s => picks.includes(s.id) ? picks.indexOf(s.id) : picks.length;
      visible.sort((a,b) => rank(a)-rank(b));
    }
    text("libraryTotal", fmt(visible.length) + (visible.length===1?" chart":" charts"));
    listed=0;
    $("songs").replaceChildren(); $("songs").scrollTop = 0; addRows();
    if(!visible.length) $("songs").append(node("p","No matches. Try another title or level.","empty"));
    else if(songs.length===2) $("songs").append(node("p","Two original charts are installed. Add local packages to data/packages for more songs.","empty"));
  }
  let disposeStudy;
  $("studyDialog").onclose=()=>{
    if (disposeStudy) disposeStudy();
    disposeStudy=null;
    $("studyPage").replaceChildren();
  };
  $("studyOpen").onclick=async()=>{
    const id=run, base="run/"+id+"/";
    $("studyOpen").disabled=true;
    try {
      const response=await fetch(base+"study.json");
      if (!response.ok) throw new Error("No replay file");
      const data=await response.json();
      if (id!==run || phase!=="done") return;
      const chosen=songs.find(song=>song.id===selected?.id);
      if (chosen) data.title=chosen.name;
      disposeStudy=window.showStudy($("studyPage"),data,base+"capture.mp4");
      $("studyDialog").showModal();
      $("studyDialog").scrollTop=0;
    } catch {
      message("The finger study could not load. You can still open the replay and touch log.");
    } finally {
      $("studyOpen").disabled=false;
    }
  };
  function complete(s) {
    const outcome=s.report?.result;
    const base = "run/" + s.run + "/";
    $("run3d").href="hands?run="+encodeURIComponent(s.run)+"#current";
    show("run3d",s.study && !desktop);
    $("sheet").href = base+"result.png"; $("watch").href=base+"replay.mp4";
    $("log").href=base+"trace.jsonl"; $("log").download=s.run+".jsonl";
    show("studyOpen",s.study && !desktop); show("sheet",s.result); show("watch", s.replay); show("downloads",true);
    if (s.result) {
      $("screen").src=base+"result.png";
      show("screen",true); show("intro",false);
    }
    drawHands(null);
    const mv = s.report?.movement;
    if(mv) text("statsLabel", fmt(mv.events.DOWN || 0)+" presses  /  "+mv.peak_contacts+" peak");
    const hz=s.report?.controller_hz;
    if(lastFrame) text("finePrint", (Number.isFinite(hz) ? hz.toFixed(1)+" controller frames/s on average. " : "") +
      (Number.isFinite(hz) && hz<40 ? "Low frame rate can delay taps. Close other emulators or heavy apps before replaying." :
        "The timeline shows the final six seconds."));
    message(outcome ? fmt(outcome.score) + " points, " + outcome.accuracy_pct.toFixed(2) + "% accuracy. " +
      fmt(outcome.perfect)+" Perfect, "+fmt(outcome.good)+" Good, "+fmt(outcome.bad)+" Bad, "+fmt(outcome.miss)+" Miss." :
      "Playback complete. Check the judgment counts on the result screen.");
  }
  function sync(s) {
    if (s.run !== run) {
      run = s.run; last = -1;
      if (s.width) {
        if (measure.open) measure.close();
        selectWidth(s.width);
      }
      if (s.fingers) $("digits").value=String(s.fingers);
      choose(songs.find(x=>x.id===s.id) || songs[0]);
    } else if (!busy && idle(s.phase) && phase === "ready" && !pending) {
      return;
    }
    if(s.frame && s.frame.seq > last) frame(s.frame);
    if (phase === s.phase) return;
    phase=s.phase; busy=!idle(phase);
    if (phase !== "playing") preview3D.reset();
    controls();
    show("loading",Boolean(modes[phase])); show("tools",phase==="playing" && Boolean(lastFrame));
    if(modes[phase]) {
      const [heading,body] = modes[phase];
      text("loadTitle",heading); text("loadCaption",body);
    }
    if(phase === "done") complete(s);
    if(phase === "failed" || phase === "stopped") {
      choose(selected);
      message(s.error || "Playback stopped. The emulator has closed.", Boolean(s.error));
    }
    if (s.warning) message(s.warning,true);
  }
  let currentPoll;
  async function poll() {
    clearTimeout(timer);
    if (quit) return;
    const request = currentPoll = new AbortController();
    try {
      const res = await fetch("state?"+Math.max(last,0), {signal: request.signal});
      if(!res.ok) throw new Error("Server unavailable");
      const state = await res.json();
      if (request.signal.aborted) return;
      if(!pending) sync(state);
      if (failures) {text("connection","Offline guest"); $("connection").classList.remove("lost");}
      failures = 0;
    } catch (err) {
      if (request.signal.aborted) return;
      if (++failures>2) {
        text("connection","Disconnected"); $("connection").classList.add("lost");
        message("Studio disconnected. Reopen PhiraMind Studio.command if its terminal has closed.", true);
      }
    }
    if (quit) return;
    // During play the server holds the request until a fresh frame arrives.
    if (!failures && phase === "playing" && lastFrame) return void poll();
    timer = setTimeout(poll, failures ? 2000 : busy ? 100 : 1650);
  }
  $("action").onclick = async () => {
    if (pending || !selected) return;
    pending=true; controls(); message(""); clearTimeout(timer);
    currentPoll?.abort();
    try {
      await command(busy?"stop":"play",{id:selected.id,width:Number($("width").value),fingers:Number($("digits").value)});
    } catch (err) { message(err.message,true); }
    finally {pending=false;controls();poll();}
  };
  $("hoverToggle").onclick=()=>{
    approach=!approach;
    $("hoverToggle").setAttribute("aria-pressed",String(approach));
    text("hoverToggle",approach?"Approach on":"Approach off");
    drawHands(lastFrame);
  };
  $("overlayToggle").onclick=()=>{
    overlay=!overlay; $("hoverToggle").disabled=!overlay; drawHands(lastFrame);
    preview3D.markers(overlay);
    $("overlayToggle").setAttribute("aria-pressed",String(overlay));
    text("overlayToggle",overlay?"Touches on":"Touches off");
  };
  $("quit").onclick=async ()=>{
    try {
      await command("quit"); quit=true; clearTimeout(timer);
      document.querySelector(".app-head").hidden = true;
      show("closed",true);show("resultsPage",false);show("playPage",false);
    } catch(err) {message(err.message,true);}
  };
  $("find").oninput=filter;
  $("levels").onchange=$("sort").onchange=filter;
  $("songs").addEventListener("scroll",()=>{
    const scroller=$("songs");
    if(listed<visible.length && scroller.scrollTop+scroller.clientHeight>scroller.scrollHeight-100) addRows();
  });
  window.addEventListener("keydown", e=>{
    if ($("studyDialog").open || measure.open) return;
    if(e.key==="/" && !e.ctrlKey && !e.metaKey && !e.altKey && !$("playPage").hidden &&
       !e.target.matches("input, textarea, select")) { e.preventDefault();$("find").focus(); }
  });
  async function page(){
    if(quit) return;
    const results = location.hash==="#results" || /^#replay-[1-9]\d*(?:-[1-9]\d*)?$/.test(location.hash);
    show("playPage",!results); show("resultsPage",results);
    $(results?"navPlay":"navResults").removeAttribute("aria-current");
    $(results?"navResults":"navPlay").setAttribute("aria-current","page");
    if(results && !benchLoaded) {
      try {
        const data=await (await fetch("benchmark")).json();
        if(data) {
          window.renderBenchmark($("resultsPage"),data,"proof/","");
          benchLoaded=true;
        } else text("resultsPage","The benchmark will appear here once the held-out run has been audited.");
      } catch { text("resultsPage","Could not load the benchmark. Reopen the tab to try again."); }
    }
  }
  window.addEventListener("hashchange",page);
  async function imported(song) {
    if (!song || typeof song.id !== "number") throw new Error("The chart could not be imported.");
    if (busy) throw new Error("Stop the current performance before playing another chart.");
    songs = songs.filter(row => row.id !== song.id);
    songs.unshift(song);
    $("find").value = "";
    $("levels").value = "all";
    choose(song);
    filter();
    location.hash = "#play";
    pending = false;
    controls();
    await $("action").onclick();
  }
  window.phiraImported = song => imported(song).catch(err => message(err.message, true));
  async function importFile(file) {
    if (!desktop || !file || busy || pending) return;
    if (!/\.(pez|zip)$/i.test(file.name)) { message("Choose a .pez or .zip chart package.", true); return; }
    pending = true; controls(); message("Importing " + file.name + "…");
    try {
      const response = await fetch("import", {method:"POST",headers:{"Content-Type":"application/octet-stream"},body:file});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Import failed.");
      await imported(data);
    } catch (err) { message(err.message,true); }
    finally { pending = false; controls(); }
  }
  $("importChart").onclick = () => $("chartFile").click();
  $("chartFile").onchange = () => { const file=$("chartFile").files[0]; $("chartFile").value=""; importFile(file); };
  window.addEventListener("dragover", e => {
    if (!desktop || !Array.from(e.dataTransfer.types).includes("Files")) return;
    e.preventDefault();
    e.dataTransfer.dropEffect=busy || pending ? "none" : "copy";
    $("importChart").classList.toggle("dragging",!busy && !pending);
  });
  window.addEventListener("dragleave", e=>{ if(!e.relatedTarget) $("importChart").classList.remove("dragging"); });
  window.addEventListener("drop", e => {
    if (!desktop || !e.dataTransfer.files.length) return;
    e.preventDefault(); $("importChart").classList.remove("dragging");
    if (e.dataTransfer.files.length !== 1) return message("Drop one Phira chart at a time.",true);
    importFile(e.dataTransfer.files[0]);
  });
  async function init() {
    try {
      desktop=(await (await fetch("settings")).json()).desktop;
      show("importChart",desktop);
      if (desktop) { show("hands3d",false); show("compareHands",false); show("navResults",false); }
      preview3D.auto(desktop);
      songs=await (await fetch("library")).json();
      choose(songs[0]); filter(); page(); poll();
    } catch(err) {message("Cannot load the local library. " + err.message,true);}
  }
  init();
})();
