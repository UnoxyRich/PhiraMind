"use strict";

window.renderBenchmark = function(root, data, imagePrefix, imageSuffix) {
  const $ = selector => root.querySelector(selector);
  const signed = data.settings.split === "test";
  const rows = data.charts;
  const summary = data.summary;
  const fmt = value => Number(value).toLocaleString("en-US");
  const pct = value => Number(value).toFixed(2) + "%";
  const name = (tag, value, cls) => {
    const node = document.createElement(tag);
    if (value !== undefined) node.textContent = value;
    if (cls) node.className = cls;
    return node;
  };
  const result = row => row.trial.game;
  const done = rows.filter(row => result(row));
  const badge = row => !result(row) ? "Incomplete" :
      result(row).perfect === result(row).notes ? "All Perfect" :
      result(row).max_combo === result(row).notes ? "Full combo" : null;
  const grade = value => value >= 99 ? "top" : value >= 95 ? "high" : "low";
  const title = signed ? "Held-out charts" : "Validation charts";
  const bt = (label, value) => {
    const box = name("div");
    box.append(name("dt",label), name("dd",value));
    return box;
  };
  if (!done.length) {
    root.replaceChildren(name("h1",title),name("p","No completed songs have been verified yet."));
    return;
  }

  root.innerHTML = '<div class="report-title"><h1></h1><p></p></div>' +
    '<div class="report-overview"><div class="primary">' +
    '<h2>Mean accuracy</h2><strong></strong><p></p><small></small></div>' +
    '<div class="graph"><div class="plot-title"><h2>Accuracy by song</h2><span></span></div>' +
    '<div class="chart"><div class="scale"></div><div class="bar-field"></div></div>' +
    '<div class="chart-key"><span class="top">99% and up</span><span class="high">95 to 99%</span><span class="low">Below 95%</span></div></div></div>' +
    '<dl class="result-stats"></dl>' +
    '<details class="group-panel pattern-panel" hidden><summary>Compare note angles and density</summary>' +
    '<div class="group-grid pattern-grid"></div><p></p></details>' +
    '<details class="group-panel technique-panel" hidden><summary>Find finger techniques</summary>' +
    '<div class="group-grid technique-grid"></div><p aria-live="polite"></p></details>' +
    '<details class="group-panel placement-panel" hidden><summary>Where fingers landed</summary>' +
    '<div class="placement-view"><div class="placement-plot">' +
    '<canvas width="960" height="540" tabindex="0" aria-label="Press density across the playfield" aria-describedby="area-help"></canvas>' +
    '<div class="placement-key"><span>Left hand</span><span>Right hand</span><small></small></div></div>' +
    '<div class="placement-info"><div><select aria-label="Map by hand or finger"></select>' +
    '<button type="button" class="reset-area">Clear area</button></div>' +
    '<strong aria-live="polite"></strong><dl></dl><small class="nearby"></small>' +
    '<button type="button" class="open-area">Replay nearest press</button></div></div>' +
    '<p id="area-help">Brighter cells contain more presses. The map follows the song and technique filters. Select an area or use the arrow keys to inspect a 10 mm radius. Press Enter to replay the nearest press and Escape to clear the area.</p></details>' +
    '<section class="logbook"><div class="ledger-head"><h2>Song results</h2><span class="found"></span>' +
    '<label class="search"><svg viewBox="0 0 24 24"><circle cx="10" cy="10" r="6.8"/><path d="m15 15 6 6"/></svg>' +
    '<input type="search" aria-label="Find a result" placeholder="Title, artist or ID"></label>' +
    '<select aria-label="Filter results" class="filter-outcomes"><option value="all">All results</option>' +
    '<option value="ap">All Perfect</option><option value="fc">Full combo</option><option value="low">Under 95%</option>' +
    '<option value="incomplete">Incomplete</option></select>' +
    '<select class="sort-results" aria-label="Sort results"><option value="lowest">Lowest accuracy</option>' +
    '<option value="highest">Highest accuracy</option><option value="score">Highest score</option>' +
    '<option value="level">Hardest first</option><option value="notes">Most notes</option><option value="id">Chart ID</option></select></div>' +
    '<div class="result-table"><table><thead><tr><th>Song</th><th>Level</th><th>Notes</th>' +
    '<th>Perfect</th><th>Miss</th><th>Score</th><th>Accuracy</th><th><span class="visually-hidden">Details</span></th>' +
    '</tr></thead><tbody></tbody></table></div><p class="no-matches" hidden>No results match those filters.</p></section>' +
    '<section class="method"><h2>How to read the results</h2></section>' +
    '<dialog class="proof"><form method="dialog"><button aria-label="Close details" class="close-proof">×</button></form>' +
    '<div class="proof-content"></div></dialog>';

  $(".report-title h1").textContent = title;
  $(".report-title p").textContent = "Phira on Android 15. The agent saw screen frames and sent multitouch events.";
  $(".primary strong").textContent = pct(summary.mean_accuracy_pct);
  $(".primary p").textContent = fmt(done.length) + " of " + fmt(rows.length) + " charts completed";
  $(".primary small").textContent = "95% interval " + summary.mean_accuracy_bootstrap_95_pct.map(pct).join(" to ");
  const stats = $(".result-stats");
  stats.append(
    bt("Notes judged",fmt(summary.notes)),bt("Perfect notes",pct(summary.perfect_pct)),
    bt("Full combos",fmt(summary.full_combo)),bt("All Perfect",fmt(summary.all_perfect)),
    bt("Peak touches",fmt(summary.peak_contacts)),bt("Processing",summary.median_chart_latency_ms[0].toFixed(2)+" ms")
  );
  const dialog = $(".proof");
  const details = $(".proof-content");
  const level = row => String(Number(row.difficulty).toFixed(1));
  let technique=null;
  const matches=row=>technique ? row.techniques?.[technique.key] || 0 : 0;
  let disposeTrace = null;
  function clearTrace() {
    if (disposeTrace) disposeTrace();
    disposeTrace = null;
  }
  dialog.addEventListener("close", clearTrace);
  function inspect(row, index) {
    clearTrace();
    const tr = row.trial, game = result(row);
    details.replaceChildren();
    const head=name("div",undefined,"proof-heading");
    head.append(name("h2",row.name),name("p",row.composer+"   /   Chart "+row.id+"   /   "+row.level));
    details.append(head);
    if (game) {
      const grid=name("dl",undefined,"proof-numbers");
      grid.append(bt("Score",fmt(game.score)),bt("Accuracy",pct(game.accuracy_pct)),bt("Max combo",fmt(game.max_combo)),
        ...["Perfect","Good","Bad","Miss"].map(k => bt(k,fmt(game[k.toLowerCase()]))));
      details.append(grid);
      const visual = name("div",undefined,"journey");
      function screenshot() {
        clearTrace();
        visual.replaceChildren();
        if (!row.proof) return;
        const picture = name("img");
        picture.alt="Phira result screen for "+row.name;
        picture.addEventListener("error",() => {
          picture.replaceWith(name("p","Keep the Evidence folder beside the report to see this result screen.","proof-note"));
        });
        picture.src=imagePrefix+row.id+imageSuffix;
        visual.append(picture);
      }
      function replay() {
        clearTrace();
        const clip = !row.replay.video ? null : imageSuffix ? imagePrefix+row.id+".mp4" : "movie/"+row.id;
        const category = matches(row) ? technique.category : 0;
        disposeTrace = window.renderContacts(visual, row.replay, clip, {index, category});
      }
      if (row.replay && row.proof) {
        const tabs=name("div",undefined,"view-switch");
        const score=name("button","Result screen"), touches=name("button","Touch replay");
        function change(show) {
          score.setAttribute("aria-pressed",String(!show));
          touches.setAttribute("aria-pressed",String(show));
          if (show) replay(); else screenshot();
        }
        score.onclick=()=>change(false);
        touches.onclick=()=>change(true);
        tabs.append(score,touches);
        details.append(tabs);
        change(index!=null || Boolean(matches(row)));
      } else if (row.replay) replay();
      else screenshot();
      details.append(visual);
      const post = name("p",fmt(tr.performance.frames)+" gameplay frames, "+fmt(tr.movement.events.DOWN||0)+
        " presses, "+fmt(tr.movement.events.MOVE||0)+" moves and "+fmt(tr.movement.events.UP||0)+" releases. " +
        "Peak simultaneous touches reached "+tr.performance.peak_contacts+".","proof-note");
      details.append(post);
      if (row.hands) {
        const audit=row.hands, text=[];
        if (audit.counts.quick_repeats) text.push(fmt(audit.counts.alternated_repeats)+" of "+fmt(audit.counts.quick_repeats)+" quick repeat taps changed fingers.");
        if (audit.tap_ms) text.push("Median tap duration was "+Math.round(audit.tap_ms.median)+" ms.");
        if (audit.flight_distance_mm) text.push("Median travel between lifts and new presses was "+audit.flight_distance_mm.median.toFixed(1)+" mm.");
        if (audit.stroke_clearance?.move_pairs) {
          const clearance=audit.stroke_clearance;
          text.push("During slides, the closest two contact centers came was "+clearance.center_distance_mm.min.toFixed(1)+" mm, assuming straight travel between packets.");
        }
        details.append(name("p",text.join(" "),"proof-note"));
      }
      if(Number.isInteger(tr.display_error_ms)) {
        details.append(name("p","Phira displayed a timing error of ±" + tr.display_error_ms + " ms.","proof-note"));
      }
      const hz=tr.performance.frames/tr.performance.elapsed_s;
      if (Number.isFinite(hz)) {
        details.append(name("p","The controller processed "+hz.toFixed(1)+" frames/s on average, including interruptions."+
          (hz<40?" A low input rate can delay touches.":""),"proof-note"));
      }
      details.append(name("p","Median processing took "+tr.performance.latency_ms[0].toFixed(2)+" ms. "+
        (tr.source==="manual"?"Manually reviewed result. ":"Automatic score readout. ")+(tr.reason || ""),"proof-note"));
      if (Number.isFinite(row.rate)) {
        details.append(name("p",row.rate.toFixed(2)+" notes per second · "+pct(100*row.flat)+" of notes near horizontal at contact.","proof-note"));
      }
    } else if (row.interrupted) {
      const stop=row.interrupted, visual=name("div",undefined,"journey");
      details.append(name("p","Stopped at "+stop.at.toFixed(2)+" s · "+fmt(stop.presses)+" presses. "+
        stop.reason,"proof-note"));
      const hint=stop.replay?"The replay opens on the last press. ":"";
      details.append(visual,name("p",hint+"This attempt counts toward coverage. It has no score and is "+
        "excluded from the accuracy and movement summaries.","proof-note"));
      const src=imageSuffix ? imagePrefix+row.id+".mp4" : "movie/"+row.id;
      if (stop.replay) {
        disposeTrace = window.renderContacts(visual,stop.replay,stop.replay.video?src:null,{index:stop.presses-1});
      } else if (stop.video) {
        const raw=name("video");
        raw.controls=true;
        raw.muted=true;
        raw.playsInline=true;
        raw.src=src;
        raw.setAttribute("aria-label","Unscored attempt on "+row.name);
        raw.style.width="100%";
        visual.append(raw);
        disposeTrace=()=>{raw.pause(); raw.removeAttribute("src"); raw.load();};
      }
    } else {
      details.append(name("p","No verified result. The trial was recorded as "+tr.status.replaceAll("_"," ")+".","proof-note"));
    }
    if(tr.screenshot_sha256) {
      const check=name("details");
      check.append(name("summary","Screenshot SHA-256"),name("code",tr.screenshot_sha256));
      details.append(check);
    }
    if(!dialog.open) dialog.showModal();
    dialog.scrollTop=0;
  }
  dialog.addEventListener("click",e=>{
    if(e.target!==dialog)return;
    const box=dialog.getBoundingClientRect();
    if(e.clientX<box.left||e.clientX>=box.right||e.clientY<box.top||e.clientY>=box.bottom) dialog.close();
  });
  const plot=$(".bar-field"), scale=$(".scale"), pick=$(".plot-title span");
  const ordered=done.slice().sort((a,b)=>result(a).accuracy_pct-result(b).accuracy_pct);
  const floor = Math.max(0, Math.min(90,Math.floor((result(ordered[0]).accuracy_pct-1)/10)*10));
  const median = "Median " + pct(summary.median_accuracy_pct);
  pick.textContent=median;
  [100,(floor+100)/2,floor].forEach(tick=>scale.append(name("span",tick+"%")));
  ordered.forEach((row,index) => {
    const acc = result(row).accuracy_pct;
    const bar=name("button",undefined,grade(acc));
    bar.type="button";
    bar.setAttribute("aria-label",row.name+", "+pct(acc));
    bar.title=row.name+"   "+pct(acc);
    const fill=name("i");
    fill.style.height=Math.max(2,100*(acc-floor)/(100-floor))+"%";
    bar.append(fill);
    bar.tabIndex=index === 0 ? 0 : -1;
    bar.onclick=()=>inspect(row);
    bar.onmouseenter=bar.onfocus=()=>{ pick.textContent=bar.title; };
    bar.onmouseleave=bar.onblur=()=>{ pick.textContent=median; };
    bar.onkeydown=e=>{
      if(!["ArrowRight","ArrowLeft","Home","End"].includes(e.key))return;
      e.preventDefault();
      const target=e.key==="Home"?plot.firstChild:e.key==="End"?plot.lastChild:
        e.key==="ArrowRight"?bar.nextSibling:bar.previousSibling;
      if(target) {bar.tabIndex=-1;target.tabIndex=0;target.focus();}
    };
    plot.append(bar);
  });

  const search=$(".ledger-head input"), sort=$(".sort-results"), filter=$(".filter-outcomes");
  const panel=$(".pattern-panel"), grid=$(".pattern-grid");
  let selectedGroup=null;
  if(data.patterns) {
    const info=data.patterns;
    panel.hidden=false;
    panel.querySelector("p").textContent="Choose a group to filter the song list and highlight its bars. Choose it again to clear. Mostly horizontal means at least "+
      fmt(100*info.flat_fraction)+"% of note heads land within about 2.9° of horizontal. Higher density means over "+
      info.higher_rate_above+" notes per second. Accuracy weights each completed chart equally. These groups describe the songs and cannot isolate the effect of one feature.";
    for(const group of info.groups) {
      const s=group.summary;
      const button=name("button");
      button.type="button";
      button.setAttribute("aria-pressed","false");
      button.disabled=!s.scheduled;
      const angle=group.category<2 ? "Mostly horizontal" : "More tilted";
      const density=group.category%2 ? "Higher density" : "Lower density";
      let sample=fmt(s.completed)+" of "+fmt(s.scheduled)+" completed";
      if(s.visually_checked)sample+=" · ±"+s.median_display_error_ms+" ms median";
      button.append(name("span",angle+" · "+density),name("strong",s.completed?pct(s.mean_accuracy_pct):"—"),name("small",sample));
      button.onclick=()=>{
        selectedGroup=selectedGroup===group.category ? null : group.category;
        for(const other of grid.children)other.setAttribute("aria-pressed",String(other===button && selectedGroup!==null));
        draw();
      };
      grid.append(button);
    }
    panel.ontoggle=()=>{
      if(!panel.open && selectedGroup!==null)grid.querySelector('[aria-pressed="true"]').click();
    };
  }
  if (done.some(row=>row.techniques)) {
    const picker=$(".technique-panel"), buttons=$(".technique-grid");
    const explanation=picker.querySelector("p");
    const hint="Choose a technique to list songs by matching presses. Open a song to jump to the first example. Presses can count toward several techniques.";
    const examples=new Option("Most examples","examples");
    examples.hidden=examples.disabled=true;
    sort.add(examples);
    let oldOrder=sort.value;
    picker.hidden=false;
    explanation.textContent=hint;
    const options=[
      ["rolls","Finger rolls","A different finger tapped within 13 mm of an earlier tap, 50–157 ms later."],
      ["chords","Chords","These presses came within 35 ms of another press. Each finger counts separately."],
      ["anchors","Anchored holds","Another finger was already holding for more than 55 ms."],
      ["sweeps","Hold + flick","One finger swept across the line and returned to the hold without lifting."],
      ["slides","Long slides","A drag traced at least 24 mm on the glass."],
      ["reaches","Wide reaches","A finger landed at least 50 mm from its previous lift."],
    ];
    for (const [i,[key,title,description]] of options.entries()) {
      const games=done.filter(row=>row.techniques?.[key]>0);
      const total=games.reduce((sum,row)=>sum+row.techniques[key],0);
      const button=name("button");
      button.type="button";
      button.disabled=!total;
      button.setAttribute("aria-pressed","false");
      button.append(name("span",title), name("strong",fmt(total)),name("small","presses in "+fmt(games.length)+(games.length===1?" song":" songs")));
      button.onclick=()=>{
        if (sort.value!=="examples") oldOrder=sort.value;
        technique=technique?.key===key ? null : {key,category:i+1};
        examples.hidden=examples.disabled=!technique;
        sort.value=technique?"examples":oldOrder;
        explanation.textContent=technique?description+" Open a listed song to step through examples.":hint;
        for (const other of buttons.children) other.setAttribute("aria-pressed",String(other===button && Boolean(technique)));
        draw();
      };
      buttons.append(button);
    }
    picker.ontoggle=()=>{
      if (!picker.open && technique) buttons.querySelector('[aria-pressed="true"]').click();
    };
  }
  const mapPanel = $(".placement-panel");
  const mapEnabled = data.settings.hands && data.settings.width_mm>=110 && data.settings.width_mm<=360 &&
    done.every(row => row.replay?.sent && row.replay.width_mm===data.settings.width_mm);
  const landingView = mapEnabled && placementView(mapPanel, data.settings, inspect, bt);
  mapPanel.hidden = !mapEnabled;
  function draw() {
    const q=search.value.trim().toLocaleLowerCase();
    const include=row=>(selectedGroup===null || row.category===selectedGroup) && (!technique || matches(row)>0);
    ordered.forEach((row,i)=>plot.children[i].classList.toggle("muted-bar",!include(row)));
    const view=rows.filter(row=>{
      if (!include(row))return false;
      const g=result(row);
      if(filter.value==="ap" && badge(row)!=="All Perfect")return false;
      if(filter.value==="fc" && (!g||g.max_combo!==g.notes))return false;
      if(filter.value==="low" && (!g||g.accuracy_pct>=95))return false;
      if(filter.value==="incomplete" && g)return false;
      return !q || [row.id,row.name,row.composer,row.charter].join(" ").toLocaleLowerCase().includes(q);
    });
    view.sort((a,b)=>{
      const x=result(a),y=result(b);
      if(sort.value==="examples")return matches(b)-matches(a) || a.id-b.id;
      if(sort.value==="id")return a.id-b.id;
      if(sort.value==="level")return b.difficulty-a.difficulty;
      if(sort.value==="notes")return b.notes-a.notes;
      if(!x||!y)return Number(!x)-Number(!y);
      if(sort.value==="score")return y.score-x.score;
      return (x.accuracy_pct-y.accuracy_pct)*(sort.value==="lowest"?1:-1);
    });
    $(".found").textContent=fmt(view.length)+" of "+fmt(rows.length);
    if (landingView) landingView(view.filter(result),technique?.category);
    $(".no-matches").hidden=Boolean(view.length);
    const table=$(".logbook tbody");
    table.replaceChildren();
    for(const row of view) {
      const g=result(row), flag=badge(row);
      const tr=name("tr");
      const start=name("td"), button=name("button",row.name);
      button.title=row.name;
      button.setAttribute("aria-label","Open "+row.name+" results");
      const subtitle=name("div",row.composer+"   /   #"+row.id);
      if (technique) {
        const n=matches(row);
        subtitle.prepend(name("span",fmt(n)+(n===1?" match":" matches")+" · ","technique-matches"));
      }
      start.append(button,subtitle);
      tr.append(start,name("td",level(row)),name("td",fmt(g?.notes || row.notes)),
        name("td",g?fmt(g.perfect):"—"),name("td",g?fmt(g.miss):"—"),
        name("td",g?fmt(g.score):"—"));
      const value=name("td",g?pct(g.accuracy_pct):"—",g?grade(g.accuracy_pct):"low");
      if(flag) value.append(name("small",flag));
      tr.append(value,name("td","›","chevron"));
      tr.onclick=()=>inspect(row);
      table.append(tr);
    }
  }
  search.oninput=draw;
  sort.onchange=filter.onchange=draw;
  draw();

  const note=$(".method");
  const settings = data.settings;
  if(rows.some(row=>row.replay)) {
    note.append(name("p","Open a song to inspect its touch replay. Markers show contacts at the frame that prompted them. Their timing excludes device input latency."));
  }
  if (data.hands) {
    const h=data.hands, c=h.counts;
    if (data.hand_clock==="host-send") {
      note.append(name("p","Use Step through inside a replay to jump between techniques or follow one finger. Reach is the straight-line distance from its last lift. On glass is the distance traced while touching. Durations use the host send clock. Android can add more delay."));
    }
    note.append(name("p","The hand model assumes a "+settings.width_mm+" mm playfield. Solid rings show Android inputs. Dashed rings show planned positions before contact. These are engineering estimates. The agent has no human hand recordings."));
    note.append(name("p",fmt(c.alternated_repeats)+" of "+fmt(c.quick_repeats)+" repeat taps switched fingers. A repeat is a tap within 13 mm of an earlier tap 50 to 157 ms ago. "+fmt(c.continued_drag_targets)+" drag cues continued an existing slide, and "+fmt(c.drags_under_holds)+" passed under a held finger."));
    if (h.stroke_clearance?.move_pairs) {
      const check=h.stroke_clearance;
      note.append(name("p","Across all fingers, straight distances from lift to next press totalled "+
        (h.straight_line_reach_total_mm/1000).toFixed(1)+" m. Traced movement on the glass totalled "+
        (h.on_glass_total_mm/1000).toFixed(1)+" m. Following each move in packet order, "+
        fmt(check.below_pad_spacing)+" of "+fmt(check.move_pairs)+" straight paths past another contact came within 9.5 mm of its center."));
    }
  }
  if(summary.visually_checked) {
    note.append(name("p", "Each of the "+fmt(summary.visually_checked)+" verified result screens was read back against its score, combo and four judgments. The median of Phira’s displayed timing errors was ±"+summary.median_display_error_ms+" ms."));
  }
  note.append(name("p","Each completed chart carries equal weight. Phira counts a Perfect as 1 and a Good as 0.65. A Bad or Miss contributes 0. The result is divided by the number of notes. Pooling all "+fmt(summary.notes)+" notes instead gives "+pct(summary.pooled_accuracy_pct)+"."));
  note.append(name("p","The interval comes from 10,000 bootstrap samples of "+summary.groups+" song groups. Full combos include All Perfect runs. Incomplete trials are listed separately and excluded from averages."));
  note.append(name("p","The processing figure is the median of each chart’s median frame processing time. It excludes video transport and Android display delay. The trace contains "+fmt(summary.events.DOWN)+" presses, "+fmt(summary.events.MOVE)+" moves and "+fmt(summary.events.UP)+" releases. "+fmt(summary.reaches_over_4_widths_per_s)+" finger reassignments exceeded four screen widths per second."));
  note.append(name("p",(signed?"The model and controller were frozen before these songs were played. Each song was scheduled once. ":"Validation songs were used for model selection. ")+
    "The controller used "+(settings.timing?"learned timing":"fixed gesture lead times")+" and up to "+settings.fingers+" fingers. The model was trained on 1,087 charts."));
  const check=name("details");
  check.append(name("summary","Model checksums"),name("p","Vision"),name("code",settings.model));
  if(settings.chords)check.append(name("p","Overlap classifier"),name("code",settings.chords));
  if(settings.timing)check.append(name("p","Timing"),name("code",settings.timing));
  note.append(check);

  // Local links may identify an archived chart and a 1-based press.
  // They cannot supply a file path or initiate a game on the device.
  function openArchived() {
    const target=/^#replay-([1-9]\d*)(?:-([1-9]\d*))?$/.exec(location.hash);
    if (!target) {
      if (dialog.open) dialog.close();
      return;
    }
    const row=rows.find(item=>item.id===Number(target[1]));
    if (!row) return;
    const press=Number(target[2] || 1);
    if (press>1 && !(press<=row.trial.movement?.events?.DOWN)) return;
    if (technique) $('.technique-panel button[aria-pressed="true"]').click();
    inspect(row,press-1);
  }
  dialog.addEventListener("close",()=>{
    if (location.hash.startsWith("#replay-")) {
      history.replaceState(null,"",imageSuffix ? "#benchmark" : "#results");
    }
  });
  window.addEventListener("hashchange",openArchived);
  openArchived();
};

// Decode once, only on demand. The density map and single-song player share
// the packet order, finger IDs, technique definitions and host send clock.
function placementView(panel, settings, inspect, metric) {
  const find=s=>panel.querySelector(s), canvas=find("canvas");
  const ctx=canvas.getContext("2d"), scale=canvas.width/settings.width_mm;
  const cache=new Map(), picker=find("select"), clear=find(".reset-area"), replay=find(".open-area");
  const pretty=n=>n.toLocaleString("en-US"), hand=f=>(f%2?"R":"L")+(1+(f>>1));
  const digits=["index","middle","ring","little","thumb"];
  picker.add(new Option("Both hands","all"));
  for (const [side,word] of ["Left","Right"].entries()) {
    picker.add(new Option(word+" hand",side?"R":"L"));
    for (let f=side;f<settings.fingers;f+=2) {
      picker.add(new Option(hand(f)+" · "+word+" "+digits[f>>1],hand(f)));
    }
  }
  find(".placement-key small").textContent=settings.width_mm+" mm wide";
  let songs=[], category=null, series=[], center=null, nearest=null;
  const heat=document.createElement("canvas");
  heat.width=canvas.width; heat.height=canvas.height;
  const bg=heat.getContext("2d");
  function density() {
    if (!panel.open) return;
    const mask=category ? 1<<(category-1) : 0;
    const filter=picker.value;
    series=[];
    // One pair of counts for each 8 × 8 pixel cell. Blend the hand colors
    // before drawing, so swapping song order cannot obscure one hand.
    const nx=120, ny=68, cells=new Uint32Array(nx*ny*2);
    let peak=1;
    for (const row of songs) {
      if (!cache.has(row.id)) cache.set(row.id,window.pressPositions(row.replay));
      for (const p of cache.get(row.id)) {
        if (mask && !(p.mask&mask)) continue;
        if (filter!=="all" && !p.label.startsWith(filter)) continue;
        p.row=row;
        series.push(p);
        const x=Math.max(0,Math.min(nx-1,Math.floor(nx*p.x)));
        const y=Math.max(0,Math.min(ny-1,Math.floor(ny*p.y)));
        const i=2*(y*nx+x);
        cells[i+p.finger%2]++;
        peak=Math.max(peak,cells[i]+cells[i+1]);
      }
    }
    bg.fillStyle="#14213b";
    bg.fillRect(0,0,960,540);
    bg.fillStyle="#324059";
    for (let x=480;x<960;x+=20*scale) {
      bg.fillRect(x,0,1,540); bg.fillRect(960-x,0,1,540);
    }
    for (let y=270;y<540;y+=20*scale) {
      bg.fillRect(0,y,960,1); bg.fillRect(0,540-y,960,1);
    }
    const unit=Math.log1p(peak);
    for (let i=0;i<cells.length;i+=2) {
      const n=cells[i]+cells[i+1];
      if (!n) continue;
      const right=cells[i+1]/n;
      bg.fillStyle="rgb("+Math.round(184-98*right)+","+Math.round(161+73*right)+","+Math.round(255-56*right)+")";
      bg.globalAlpha=.30+.70*Math.log1p(n)/unit;
      bg.fillRect((i/2%nx)*8,Math.floor(i/2/nx)*540/ny,8,540/ny+.1);
    }
    bg.globalAlpha=1;
    update();
  }
  function update() {
    ctx.drawImage(heat,0,0);
    nearest=null;
    let best=Infinity;
    const hits=center ? series.filter(p=>{
      const gap=Math.hypot(960*p.x-center.x,540*p.y-center.y);
      if (gap>10*scale) return false;
      if (gap<best) { best=gap; nearest=p; }
      return true;
    }) : series;
    if (center) {
      ctx.beginPath();
      ctx.arc(center.x,center.y,scale*10,0,Math.PI*2);
      ctx.strokeStyle="#fff";
      ctx.lineWidth=3;
      ctx.stroke();
      if (nearest) {
        ctx.beginPath();
        ctx.arc(960*nearest.x,540*nearest.y,6,0,Math.PI*2);
        ctx.fillStyle="#fff"; ctx.fill();
        ctx.strokeStyle="#152744"; ctx.lineWidth=2; ctx.stroke();
      }
    }
    const distance=hits.map(p=>p.reach).filter(Number.isFinite).sort((a,b)=>a-b);
    const quantile=q=>{
      if (!distance.length) return "—";
      const t=q*(distance.length-1), a=Math.floor(t), b=Math.ceil(t);
      return (distance[a]+(t-a)*(distance[b]-distance[a])).toFixed(1)+" mm";
    };
    const left=hits.reduce((n,p)=>n+Number(p.finger%2===0),0);
    const tracks=new Set(hits.map(p=>p.row.id)).size;
    const title=pretty(hits.length)+(hits.length===1?" press":" presses")+" in "+pretty(tracks)+(tracks===1?" song":" songs");
    const area=center ? " · ("+Math.round(center.x/scale)+", "+Math.round(center.y/scale)+") mm" : "";
    find(".placement-info strong").textContent=title+area;
    find("dl").replaceChildren(metric("Left hand",pretty(left)),metric("Right hand",pretty(hits.length-left)),
      metric("Median reach",quantile(.5)),metric("95th percentile",quantile(.95)));
    clear.disabled=!center;
    replay.disabled=!nearest;
    const note=find(".nearby");
    if (nearest) {
      note.textContent=nearest.label+" · "+nearest.row.name+" · "+nearest.time.toFixed(2)+" s · "+
        (Number.isFinite(nearest.reach) ? nearest.reach.toFixed(1)+" mm reach · " : "")+
        Math.round(nearest.dwell)+" ms down · "+nearest.path.toFixed(1)+" mm on glass";
    } else {
      note.textContent=center ? "No presses within 10 mm. Try another position." :
        "Reach is the straight distance from a finger’s previous lift. First presses have no reach measurement.";
    }
  }
  function point(x,y) {
    center={x:Math.max(0,Math.min(x,960)),y:Math.max(0,Math.min(y,540))};
    update();
  }
  canvas.onclick=e=>{
    const b=canvas.getBoundingClientRect();
    point((e.clientX-b.left)*960/b.width,(e.clientY-b.top)*540/b.height);
  };
  canvas.onkeydown=e=>{
    if (e.key==="Escape") { e.preventDefault(); clear.click();return; }
    if (e.key==="Enter") { e.preventDefault(); replay.click();return; }
    const dir={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if (!dir) return;
    e.preventDefault();
    const step=5*scale;
    point((center?.x??480)+dir[0]*step,(center?.y??270)+dir[1]*step);
  };
  clear.onclick=()=>{center=null;update();};
  replay.onclick=()=>{if (nearest) inspect(nearest.row,nearest.index);};
  picker.onchange=panel.ontoggle=density;
  return (view,selected)=>{songs=view;category=selected;density();};
}
