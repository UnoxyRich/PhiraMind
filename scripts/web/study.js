"use strict";

window.showStudy=function(root,session,clip,start={}) {
  const {audit,game,replay}=session;
  const counts=audit.counts, fmt=n=>Number(n||0).toLocaleString("en-US");
  const make=(tag, text, name)=>{
    const node=document.createElement(tag);
    if (text!==undefined) node.textContent=text;
    if (name) node.className=name;
    return node;
  };
  const heading=make("div",undefined,"study-heading"), field=make("div",undefined,"study-field");
  const side=make("aside",undefined,"study-rail"), body=make("div",undefined,"study-body");
  const sub=game ? fmt(game.perfect)+" of "+fmt(game.notes)+" Perfect · "+game.accuracy_pct.toFixed(2)+"% accuracy" : "Offline play";
  heading.append(make("h1",session.title+" · Finger study"),make("p",sub));
  root.replaceChildren(heading,body);
  body.append(field,side);
  const dispose=window.renderContacts(field,replay,clip,start);
  const selector=field.querySelector(".technique select");
  function section(name) {
    const s=make("section");
    s.append(make("h2",name));
    side.append(s);
    return s;
  }
  const balance=section("Finger use");
  const summary=make("p",fmt(counts.presses)+" presses · "+session.peak+" down at once");
  const grid=make("div",undefined,"hand-chart");
  const high=Math.max(1,...Object.values(audit.fingers));
  const ids=Array.from({length:session.max_fingers},(_,i)=>i);
  ids.sort((a,b)=>(a%2?a+1:-a)-(b%2?b+1:-b));
  const names=["index","middle","ring","little","thumb"];
  function step(category) {
    selector.value=String(category);
    selector.dispatchEvent(new Event("change"));
    mark();
  }
  for (const f of ids) {
    const index=Math.floor(f/2), hand=f%2?"R":"L", id=hand+(index+1);
    const n=audit.fingers[id]||0;
    const btn=make("button",undefined,hand==="L"?"on-left":"on-right");
    btn.type="button";
    btn.title=(hand==="L"?"Left ":"Right ")+names[index]+" · "+fmt(n)+" presses";
    btn.setAttribute("aria-label",btn.title);
    btn.disabled=!n;
    const bar=make("span");
    bar.style.height=String(Math.max(2,Math.round(n/high*68)))+"px";
    btn.append(make("small",fmt(n)),bar,make("b",id));
    const item=[...selector.options].find(o=>o.textContent.startsWith(id+" ·"));
    if (item) {
      btn.dataset.category=item.value;
      btn.onclick=()=>step(item.value);
    }
    grid.append(btn);
  }
  balance.append(summary,grid,make("p",replay.width_mm+" mm playfield · Choose a finger to follow it."));
  if (audit.stroke_clearance?.move_pairs) {
    const gap=audit.stroke_clearance.center_distance_mm.min;
    balance.append(make("p",(audit.on_glass_total_mm/1000).toFixed(2)+" m traced on glass across both hands. Closest pass during a stroke was "+gap.toFixed(1)+" mm between contact centers.","study-travel"));
  }
  let download;
  if (session.press_csv) {
    download=URL.createObjectURL(new Blob([session.press_csv],{type:"text/csv;charset=utf-8"}));
    const link=make("a","Download presses (CSV)","study-export");
    link.href=download;
    link.download="PhiraMind-presses.csv";
    balance.append(link);
  }
  const tools=section("Techniques");
  const highlights=[
    [1,"Finger rolls","Alternate on nearby taps 50–157 ms apart."],
    [2,"Chords","Press several notes within 35 ms."],
    [3,"Anchored holds","Keep a finger down while another plays."],
    [4,"Hold + flick","Sweep and return in a single contact."],
    [5,"Long slides","Follow a drag for at least 24 mm."],
    [6,"Wide reaches","Move at least 50 mm after lifting."],
    [7,"Approaches","Trace a planned reach of 24 mm or more in the last 175 ms."],
  ];
  const buttons=make("div",undefined,"study-picks");
  for (const [code,title,description] of highlights) {
    if (![...selector.options].some(o=>o.value===String(code))) continue;
    const button=make("button");
    button.type="button";
    button.dataset.category=String(code);
    button.append(make("strong",title),make("span",description));
    button.onclick=()=>step(code);
    buttons.append(button);
  }
  function mark() {
    side.querySelectorAll("[data-category]").forEach(n=>{
      n.setAttribute("aria-pressed",String(n.dataset.category===selector.value));
    });
  }
  selector.addEventListener("change",mark);
  tools.append(buttons);
  tools.hidden=!buttons.childElementCount;
  mark();
  const guide=make("section",undefined,"study-guide");
  guide.append(
    make("h2","Read the replay"),
    make("p","Choose a technique, then use ‹ and › to step between matching presses. Solid rings show sent contacts. Dashed rings and trails show the estimated approach. The last planned step uses video time."),
    make("p","Reach measures straight from the previous lift. On glass counts movement during contact. Lift and contact times come from the host send clock. Finger limits are estimates, without human recordings.")
  );
  root.append(guide);
  return ()=>{
    if (download) URL.revokeObjectURL(download);
    dispose();
  };
};
