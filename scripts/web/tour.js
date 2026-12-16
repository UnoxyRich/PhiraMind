"use strict";
function guide({songs, clips, summary, validation, available}) {
  const el=id=>document.getElementById(id);
  const format=x=>x.toLocaleString("en-US");
  const pad=n=>String(n).padStart(2,"0");
  const stamp=s=>Math.floor(s/60)+":"+pad(Math.floor(s%60));
  let dispose, active;
  for (const a of document.querySelectorAll("a[href]")) {
    if (!a.href.startsWith("https:") && !available.includes(a.getAttribute("href"))) a.remove();
  }
  if (!document.querySelector(".more div:first-child a")) {
    document.querySelector(".more p").textContent="Use the arrows below the player to move between presses. Reach measures the distance from that finger’s previous release. Lift to press shows the time it had to get there.";
  }
  el("launch").onclick=()=>el("instructions").showModal();
  const buttons=clips.map((clip,i)=>{
    const button=document.createElement("button");
    button.type="button";
    for (const [j,text] of [pad(i+1),clip.title,stamp(clip.second)].entries()) {
      const part=document.createElement(j===1?"strong":"span");
      part.textContent=text;
      button.append(part);
    }
    el("steps").append(button);
    el("choose").add(new Option(pad(i+1)+"  "+clip.title,String(i)));
    button.onclick=()=>select(i);
    return button;
  });
  function select(i) {
    if (active===i || !clips[i]) return;
    if (dispose) dispose();
    const c=clips[i], song=songs[c.id];
    active=i;
    el("choose").value=String(i);
    buttons.forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));
    el("position").textContent="Technique "+pad(i+1)+" / "+pad(clips.length);
    el("digit").textContent=c.finger+" · Press "+format(c.number);
    if(el("orbit"))el("orbit").href="Hands in 3D.html#"+c.id+"/press/"+c.number;
    el("title").textContent=c.title;
    el("detail").textContent=c.detail;
    const log=readPresses(song.replay,true), f=c.alternative;
    const fit=fitAtLanding(log.gestures[c.number-1],f,log,song.replay.reach_limit);
    el("alternate").open=false;
    const side=f%2?"right":"left", finger=["index","middle","ring","little"][Math.floor(f/2)];
    el("which").textContent="Could the "+side+" "+finger+" play it?";
    el("constraint").textContent=fit.detail;
    const r=c.received;
    el("native").hidden=!r;
    if (r) {
      el("received").textContent="In a separate Android test window, "+r.finger+" landed at pixel ("+
        r.android_x+", "+r.android_y+") with "+r.contacts_at_press+" fingers on the glass. Android received all "+
        r.planned_moves+" moves in order and measured "+r.android_dwell_ms+" ms from press to lift. The host recorded "+
        r.host_dwell_ms.toFixed(1)+" ms.";
    }
    el("name").textContent=song.name;
    el("artist").textContent=song.composer+" · Chart "+c.id;
    const link=song.proof ? "Evidence/test/"+c.id+".png" :
      available.includes("Results.html") ? "Results.html#replay-"+c.id+"-"+c.number : null;
    if (link) el("score").href=link;
    else el("score").removeAttribute("href");
    el("score").textContent=(song.game.perfect===song.game.notes ? "All Perfect" : song.game.accuracy_pct.toFixed(2)+"%")+" · "+format(song.game.score)+(link?" ↗":"");
    const src=song.replay.video?"Evidence/test/"+c.id+".mp4":null;
    dispose=window.renderContacts(el("view"),song.replay,src,{
      index:c.number-1,preview:el("preview"),inspect:el("inspect"),alternative:f
    });
  }
  el("choose").onchange=()=>select(Number(el("choose").value));
  const request=/^#move-([1-6])$/.exec(location.hash);
  select(request ? Number(request[1])-1 : 0);
  for (const [key,value] of [
    ["Completed",summary.completed+" / "+summary.scheduled],
    ["Mean accuracy",summary.mean_accuracy_pct.toFixed(2)+"%"],
    ["Perfect judgments",format(summary.perfect)],
    ["All Perfect runs",summary.all_perfect],
    ["Peak contacts",summary.peak_contacts],
  ]) {
    const fact=document.createElement("div");
    for(const [tag,text] of [["dt",key],["dd",value]]) {
      const cell=document.createElement(tag);
      cell.textContent=text;
      fact.append(cell);
    }
    el("facts").append(fact);
  }
  el("note").textContent="Accuracy averages completed songs equally. Two songs never triggered play and one stopped early. The recordings come from an Android emulator. Finger positions above the glass are estimates from the planner.";
  el("otherPanel").textContent="On a separate validation set, the updated player finished "+validation.completed+
    " of "+validation.scheduled+" songs at "+validation.mean_accuracy_pct.toFixed(2)+"% mean accuracy. Heavy load delayed some taps.";
}
