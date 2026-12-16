"use strict";

// Playback runs entirely in the browser, after a session has ended.
function readPresses(info, compare) {
  const data = new DataView(Uint8Array.from(atob(info.events), c=>c.charCodeAt(0)).buffer);
  const sent = new DataView(Uint8Array.from(atob(info.sent || ""), c=>c.charCodeAt(0)).buffer);
  const width = info.width_mm || 210;
  // Packets and the raw film cover the whole display. Millimeters start
  // at the edge of the active field, excluding Android's two side margins.
  const [columns,rows] = info.stream_size || [960,540];
  const left = info.playfield_left_px || 0;
  const spanX = columns-1-2*left, spanY = rows-1;
  const hand = f=>(f%2 ? "R" : "L") + String(1 + Math.floor(f/2));
  const length = (p,q)=>width*Math.hypot((p[1]-q[1])/spanX,(p[2]-q[2])*9/(16*spanY));
  const gestures=[], current=new Map(), prior=new Map();
  for (let b=0;b<data.byteLength;b+=9) {
    const time = data.getUint32(b,true)/1e6, bits=data.getUint8(b+4);
    const packet=(b/9)*8, us=sent.byteLength ? sent.getUint32(packet,true) : Math.round(1e6*time);
    const xy=sent.byteLength ? [time,sent.getUint16(packet+4,true),sent.getUint16(packet+6,true)] :
      [time,data.getUint16(b+5,true)*(columns-1)/65535,data.getUint16(b+7,true)*spanY/65535];
    const phase=bits&3, finger=(bits>>2)&15;
    if (phase===0 || phase===3) {
      const gesture={time,us,end:info.duration,points:[xy],finger,kind:bits>>6,dual:phase===3,path:0};
      // A snapshot of the packet order just before DOWN. A chord can contain
      // several DOWNs at the same timestamp, so comparing times alone can
      // mistake an occupied finger for one that has already lifted.
      if (compare && info.fingers && sent.byteLength) {
        gesture.before=Array.from({length:info.fingers},(_,f)=>current.has(f) ? "down" : prior.get(f));
        // Freeze the most recent coordinates, not the eventual lift of an
        // active stroke. A different finger can move before this one lands.
        gesture.occupied=Array.from(current,([f,q])=>[f,q.points.at(-1)]);
      }
      const old=prior.get(finger);
      if (old) {
        gesture.gap=(us-old.lift)/1000;
        gesture.origin=old.points.at(-1);
        gesture.reach=length(xy,old.points.at(-1));
      }
      for (let i=gestures.length-1; i>=0; i--) {
        const earlier=gestures[i], diff=us-earlier.us;
        if (diff>157000) break;
        if (diff<=35000) gesture.chord=earlier.chord=true;
        if (gesture.kind===0 && earlier.kind===0 && diff>=50000 && length(xy,earlier.points[0])<13) {
          if (earlier.finger!==finger) gesture.roll=hand(earlier.finger);
          break;
        }
      }
      gesture.anchor=Array.from(current.values()).find(q=>q.kind===1 && us-q.us>55000);
      current.set(finger,gesture);
      gestures.push(gesture);
    } else {
      const gesture=current.get(finger);
      gesture.path+=length(xy,gesture.points.at(-1));
      gesture.points.push(xy);
      if (phase===1) {
        gesture.end=time;
        gesture.lift=us;
        prior.set(finger,gesture);
        current.delete(finger);
      }
    }
  }
  return {gestures,hand,length,width,columns,rows,left,spanX,spanY,sent};
}

// Apply the host audit's spacing, ordering and wrist checks at the sent
// pixel. This is a retrospective comparison, not a trace of policy scores.
function fitAtLanding(g,f,{hand,width,spanX,length},limit) {
  const old=g.before[f], target=g.points[0];
  const name=hand(f), mm=d=>d.toFixed(1)+" mm", ms=t=>t.toFixed(1)+" ms";
  const order=x=>x>=8?-1:Math.floor(x/2);
  const check=(other,point)=>{
    const same=f%2===other%2, apart=Math.abs(order(f)-order(other));
    const span=Math.max(f,other)>=8 ? 74+20*apart : [0,51,76,98][apart];
    const left=same ? (order(f)>order(other))===(f%2===0) : f%2===0;
    const over=width*(target[1]-point[1])*(left?1:-1)/spanX;
    return {same,span,over,allow:same?10:14,d:length(target,point),other:hand(other)};
  };
  if (old==="down") {
    const p=g.occupied.find(([i])=>i===f)[1];
    return {state:"On glass",blocked:true,detail:name+" is already down, "+mm(length(target,p))+
      " from this landing. A new press needs a lift first."};
  }
  const row={state:"No lift yet",blocked:false};
  const reasons=[];
  if (old) {
    const d=length(target,old.points.at(-1)), elapsed=(g.us-old.lift)/1000;
    const min=1000*Math.max(.038,1.875*d/1150,Math.sqrt(10*d/(Math.sqrt(3)*19000)),limit?d/(limit*width):0);
    row.reach=mm(d);
    row.available=ms(elapsed);
    row.need=ms(min);
    row.state=elapsed+.001>=min?"In time":"Too soon";
    if (row.state==="Too soon") reasons.push(name+" needs "+ms(min-elapsed)+" more to cover "+mm(d)+".");
  }
  let nearest;
  for (const [i,p] of g.occupied) {
    const a=check(i,p);
    if (!nearest || nearest.d>a.d) nearest=a;
    if (a.d<9.5-1e-6) reasons.push(name+" would be only "+mm(a.d)+" from "+a.other+". Pads need 9.5 mm.");
    else if (a.same && a.d>a.span+1e-6) reasons.push(name+" would stretch "+mm(a.d)+" from "+a.other+
      ". Their span limit is "+a.span+" mm.");
    else if (a.over>a.allow) reasons.push(name+" would cross "+a.other+" by "+mm(a.over)+
      ". The limit is "+a.allow+" mm.");
  }
  for (const [i,q] of g.before.entries()) {
    if (!q || q==="down" || i===f) continue;
    const gap=(g.us-q.lift)/1e6;
    if (gap>.55) continue;
    const a=check(i,q.points.at(-1));
    const short=Math.max(a.over-a.allow,a.same?a.d-a.span:0)-700*gap;
    if (short>1e-6) reasons.push("Since "+a.other+" lifted, the wrist is "+mm(short)+" short of reaching this position.");
  }
  row.blocked=!!reasons.length;
  row.detail=reasons[0] || name+(old?" has enough travel time.":" has no previous lift to time.")+
    (nearest?" Nearest contact is "+nearest.other+", "+mm(nearest.d)+" away.":" No other finger is down.");
  return row;
}

function pressCategories(hand) {
  const categories = [
    ["All presses", () => true],
    ["Finger rolls", g=>g.roll],
    ["Chords", g=>g.chord],
    ["During a hold", g=>g.anchor],
    ["Hold + flick", g=>g.dual],
    ["Long slides", g=>g.kind===3 && g.path>=24],
    ["Wide reaches", g=>g.reach>=50],
    ["Approaches", g=>g.approaching],
  ];
  const digits=["index","middle","ring","little","thumb"];
  for (const f of [0,2,4,6,8,1,3,5,7,9]) {
    categories.push([hand(f)+" · "+(f%2?"Right ":"Left ")+digits[f>>1],g=>g.finger===f]);
  }
  return categories;
}

// Flatten each press without retaining its trail, chord partners or movie.
// Positions are relative to the central playfield in landscape.
window.pressPositions = function(info) {
  const {gestures,hand,spanX,spanY,left}=readPresses(info,false);
  const tests=pressCategories(hand).slice(1,7);
  return gestures.map((g,index)=>({
    index, finger:g.finger, label:hand(g.finger), reach:g.reach, time:g.time,
    x:(g.points[0][1]-left)/spanX, y:g.points[0][2]/spanY,
    dwell:(g.lift-g.us)/1000, path:g.path,
    mask:tests.reduce((mask,[,test],bit)=>test(g) ? mask|(1<<bit) : mask,0)
  }));
};

window.renderContacts = function(root, info, clip, start={}) {
  const {gestures,hand,length,width,columns,rows,left,spanX,spanY,sent}=readPresses(info,true);
  let selected=[], lastGesture, pinned=null;
  const palette = ["#84caff", "#6bf5cd", "#ff838a", "#ffdf77"];
  const air = new DataView(Uint8Array.from(atob(info.air || ""), c=>c.charCodeAt(0)).buffer);
  function plansAt(limit) {
    let lo=0,hi=air.byteLength/8;
    while (lo<hi) {
      const mid=(lo+hi)>>>1;
      if (air.getUint32(mid*8,true)<=limit) lo=mid+1;
      else hi=mid;
    }
    if (!lo) return {points:[]};
    const pts=air.getUint32((lo-1)*8,true), points=[];
    if (limit-pts>70000) return {points};
    for (let i=(lo-1)*8; i>=0 && air.getUint32(i,true)===pts; i-=8) {
      const value=air.getUint32(i+4,true);
      if (value>>>28===15) break;
      points.push([value>>>28,((value>>>14)&16383)/16383,(value&16383)/16383]);
    }
    return {pts,points};
  }
  // Follow consecutive estimates for this digit backwards, starting strictly
  // before DOWN. Never connect a gap, a cleared plan, or a different finger.
  function approach(g) {
    const end=Math.round(g.time*1e6), trail=[];
    let before=end;
    while (end-before<175000) {
      const {pts,points}=plansAt(before-1);
      const point=points.find(([f])=>f===g.finger);
      if (!point || end-pts>175000 || before-pts>70000) break;
      trail.push([pts/1e6,point[1]*(columns-1),point[2]*spanY]);
      before=pts;
    }
    return trail;
  }
  root.innerHTML = '<div class="touch-view">' +
    '<div class="trace-surface"><video muted playsinline preload="metadata" hidden></video>' +
    '<canvas width="960" height="540" aria-label="Recorded finger positions"></canvas>' +
    '<span class="trace-label"></span><span class="trace-count"></span></div>' +
    '<div class="trace-controls"><div class="trace-slider"><canvas width="920" height="26" aria-hidden="true"></canvas>' +
    '<input type="range" min="0" step=".001" aria-label="Replay position"></div>' +
    '<div class="trace-actions"><button class="trace-play" type="button">Play</button>' +
    '<button class="trace-prev" title="Previous press" aria-label="Previous press">‹</button>' +
    '<button class="trace-next" title="Next press" aria-label="Next press">›</button>' +
    '<output class="trace-clock"></output><select aria-label="Playback speed">' +
    '<option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>' +
    '<button class="trace-air" aria-pressed="true" type="button" title="Dashed rings show planned positions in the air">Plans on</button>'+
    '<button class="trace-toggle" aria-pressed="true" type="button">Touches on</button></div>' +
    '<div class="technique" hidden><label>Step through<select aria-label="Step through technique"></select></label>' +
    '<div class="stroke"><small>Finger</small><strong></strong></div>' +
    '<div class="touch-reach"><small>Reach</small><strong></strong></div>' +
    '<div class="touch-flight"><small>Lift to press</small><strong></strong></div>' +
    '<div class="touch-dwell"><small>Contact</small><strong></strong></div>' +
    '<div class="touch-slide"><small>On glass</small><strong></strong></div></div>' +
    '<div class="trace-placement" hidden><span></span><span></span></div>' +
    '<details class="trace-map" hidden><summary>Explore landing positions</summary>'+
    '<div class="map-body"><canvas width="1008" height="588" tabindex="0" role="group" aria-label="Landing map. Use the left and right arrow keys to step through presses."></canvas>'+
    '<div class="map-legend"><strong></strong><div class="map-hands"><span></span><span></span></div>'+
    '<p class="map-selected"></p><p class="map-scale"></p>'+
    '<p>Choose a dot to jump to a press. The dashed line measures reach from the last lift. The solid line follows the stroke on glass.</p></div></div></details>'+
    '<details class="trace-budget" hidden><summary>Compare finger travel</summary>'+
    '<p>Select a finger to test the same landing.</p>'+
    '<table><thead><tr><th>Finger</th><th>Reach</th><th>Time off</th><th>Needed</th><th>At press</th></tr></thead>'+
    '<tbody></tbody></table><p class="fit-detail"></p><p>Time off starts at the last lift. The table uses host send times. The selected finger also gets a spacing and wrist check. The live planner also considers upcoming notes and where free fingers are moving.</p></details>' +
    '<div class="trace-key"><span>Tap</span><span>Hold</span><span>Flick</span><span>Drag</span>' +
    '<span>L / R · 1 index, 2 middle, 3 ring, 4 little</span></div></div></div>';
  const find = selector=>root.querySelector(selector);
  const overlay=find(".trace-surface canvas"), ctx=overlay.getContext("2d");
  overlay.width=columns;
  overlay.height=rows;
  find(".trace-surface").style.aspectRatio=columns+" / "+rows;
  const media=find("video"), button=find(".trace-play"), seek=find('input'), rate=find("select");
  const status=find(".trace-label"), count=find(".trace-count"), clock=find(".trace-clock");
  const toggle=find(".trace-toggle"), plans=find(".trace-air"), duration=info.duration;
  let showPlans=Boolean(air.byteLength);
  plans.hidden=!showPlans;
  const pretty=t=>Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");
  let frame=null, showing=true, playing=false, last=performance.now(), disposed=false;
  let position=0;
  let video=false;
  const panel=find(".technique"), filter=panel.querySelector("select");
  const placement=find(".trace-placement"), [landing,step]=placement.children;
  const budget=find(".trace-budget"), table=budget.querySelector("tbody");
  const explanation=budget.querySelector(".fit-detail");
  let inspectFinger;
  const map=landingMap(find(".trace-map"),{width,left,spanX,spanY,hand,goTo,previous,next});
  function compareTravel(g) {
    budget.hidden=!g?.before;
    if (budget.hidden || !budget.open) return;
    table.replaceChildren();
    const inspect=inspectFinger ?? g.finger;
    const options=[];
    function highlight(f) {
      for (const [i,{button}] of options.entries()) button.setAttribute("aria-pressed",String(i===f));
      const {fit}=options[f];
      explanation.textContent=fit.detail;
      explanation.classList.toggle("blocked",fit.blocked);
    }
    for (const f of g.before.keys()) {
      const row=table.insertRow(), chosen=f===g.finger;
      row.classList.toggle("chosen",chosen);
      const fit=fitAtLanding(g,f,{hand,width,spanX,length},info.reach_limit);
      const {reach="—",available="—",need="—",state}=fit;
      const title=document.createElement("th");
      title.scope="row";
      const button=document.createElement("button");
      button.type="button";
      button.textContent=hand(f);
      button.setAttribute("aria-label","Check "+hand(f)+" at this landing");
      button.onclick=()=>{
        inspectFinger=chosen?undefined:f;
        highlight(f);
      };
      options.push({button,fit});
      title.append(button);
      row.append(title);
      for (const text of [reach,available,need,chosen?"Played":state]) row.insertCell().textContent=text;
    }
    highlight(inspect);
  }
  budget.ontoggle=()=>compareTravel(lastGesture);
  if (air.byteLength) {
    for (const g of gestures) {
      g.approaching=approach(g).some(q=>length(q,g.points[0])>=24);
    }
  }
  const categories = pressCategories(hand);
  const bands=find(".trace-slider canvas").getContext("2d");
  seek.max=String(duration);
  const lanes=1+gestures.reduce((n,g)=>Math.max(n,g.finger),1);
  for (const [index,[text,choose]] of categories.entries()) {
    const amount=gestures.filter(choose).length;
    if (amount) filter.add(new Option(text+" ("+amount+")", String(index)));
  }
  panel.hidden=!sent.byteLength || !gestures.length;
  function chooseCategory() {
    const keep=categories[Number(filter.value)][1];
    selected=gestures.filter(keep);
    map.set(panel.hidden ? [] : selected);
    bands.clearRect(0,0,920,26);
    for (const g of gestures) {
      const include=keep(g);
      bands.fillStyle=palette[g.kind];
      bands.globalAlpha=include?1:.14;
      bands.fillRect(920*g.time/duration,g.finger*26/lanes,Math.max(1.6,920*(g.end-g.time)/duration),Math.max(1,26/lanes-.6));
    }
    lastGesture=undefined;
  }
  let trail=[];
  function detail(g) {
    if (panel.hidden || lastGesture===g) return;
    lastGesture=g;
    compareTravel(g);
    map.focus(g);
    const values=["—","—","—","—","—"];
    placement.hidden=!g;
    trail=[];
    if (g) {
      let name=g.dual ? "Hold + flick" : ["Tap","Hold","Flick","Drag"][g.kind];
      if (g.roll) name=g.roll+" → "+hand(g.finger);
      values[0]=g.roll ? name : hand(g.finger)+" · "+name;
      values[1]=g.reach===undefined?"First press":g.reach.toFixed(1)+" mm";
      values[2]=g.gap===undefined?"—":Math.round(g.gap)+" ms";
      values[3]=Math.round((g.lift-g.us)/1000)+" ms";
      values[4]=g.path.toFixed(1)+" mm";
      const p=g.points[0];
      const x=(width*(p[1]-left)/spanX).toFixed(1), y=(width*9*p[2]/(16*spanY)).toFixed(1);
      landing.textContent=hand(g.finger)+" landed "+x+" mm from left · "+y+" mm from top";
      if (air.byteLength) {
        trail=approach(g);
        const q=trail[0];
        step.textContent=q ? "Last planned step · "+length(p,q).toFixed(1)+" mm in "+
          Math.round((p[0]-q[0])*1000)+" ms" : "No visible plan before contact";
      }
    }
    panel.querySelectorAll("strong").forEach((s,k)=>s.textContent=values[k]);
    panel.querySelector(".stroke strong").style.color=g?palette[g.kind]:"white";
  }
  if (start.category && filter.querySelector('option[value="'+start.category+'"]')) {
    filter.value=String(start.category);
  }
  chooseCategory();
  const target=gestures[start.index];
  let excerptEnd=null;
  if (start.inspect && target) {
    start.inspect.onclick=()=>{
      filter.value="0";
      chooseCategory();
      inspectFinger=start.alternative;
      goTo(target);
      budget.open=true;
      compareTravel(target);
      const check=table.querySelector('button[aria-pressed="true"]');
      check.focus({preventScroll:true});
      budget.scrollIntoView({block:"center"});
    };
  }
  if (start.preview && target) {
    rate.value=".5";
    start.preview.onclick=()=>{
      pause();
      jump(target.time-0.75);
      excerptEnd=Math.min(duration,target.time+1.15);
      play();
    };
  }
  pinned=target && selected.includes(target) ? target : selected[0]||null;
  position=Math.min(duration,pinned ? pinned.time+.006 : 0);
  filter.onchange=()=>{
    pause();
    chooseCategory();
    if (categories[Number(filter.value)][0]==="Approaches") {
      if (!showing) toggle.click();
      if (!showPlans) plans.click();
    }
    goTo(selected[0]);
  };
  const labels=find(".trace-key").children;
  palette.forEach((c,k)=>labels[k].style.setProperty("--pen",c));
  function draw(t) {
    seek.value=String(t);
    clock.textContent=pretty(t)+"."+Math.floor(t*10%10)+" / "+pretty(duration);
    ctx.clearRect(0,0,columns,rows);
    if (!video) {
      ctx.strokeStyle="#ffffff13";
      ctx.lineWidth=1;
      ctx.beginPath();
      for(let x=60;x<columns;x+=60) {ctx.moveTo(x,0);ctx.lineTo(x,rows);}
      for(let y=60;y<rows;y+=60) {ctx.moveTo(0,y);ctx.lineTo(columns,y);}
      ctx.stroke();
    }
    const focused=pinned || selected.findLast(g=>g.time<=t);
    detail(focused || null);
    step.hidden=!(showing && showPlans);
    if (showing && showPlans) {
      if (trail.length && t-focused.time<.175) {
        ctx.save();
        ctx.globalAlpha=.9*(1-(t-focused.time)/.175);
        ctx.lineWidth=3;
        ctx.lineCap="round";
        ctx.setLineDash([4,6]);
        ctx.strokeStyle=palette[focused.kind];
        ctx.beginPath();
        ctx.moveTo(focused.points[0][1],focused.points[0][2]);
        for (const [,x,y] of trail) ctx.lineTo(x,y);
        ctx.stroke();
        ctx.restore();
      }
      window.drawHover(ctx,plansAt(Math.round(t*1e6)).points);
    }
    let n=0;
    for (const g of gestures) {
      if (t<g.time) break;
      if (t>g.end+.14) continue;
      if (t<g.end) n++;
      if (!showing) continue;
      const color=palette[g.kind];
      ctx.save();
      ctx.globalAlpha=Math.min(1,(g.end+.14-t)/.14);
      ctx.shadowBlur=7;
      ctx.shadowColor="#050f28";
      ctx.lineCap="round";
      ctx.lineJoin="round";
      let x,y;
      ctx.beginPath();
      for (const [at,u,v] of g.points) {
        if (at>t) break;
        x=u;y=v;
        if (at>=t-.175) ctx.lineTo(x,y);
      }
      ctx.lineWidth=6;
      ctx.strokeStyle=color;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x,y,16,0,Math.PI*2);
      ctx.fillStyle="#10172bdf";
      ctx.fill();
      ctx.strokeStyle=color;
      ctx.lineWidth=3;
      ctx.stroke();
      if (g.dual) {
        ctx.beginPath();
        ctx.arc(x,y,21,0,Math.PI*2);
        ctx.strokeStyle=palette[2];
        ctx.stroke();
      }
      ctx.shadowBlur=0;
      ctx.font='bold 15px system-ui';
      ctx.textAlign="center";
      ctx.textBaseline="middle";
      ctx.fillStyle="white";
      ctx.fillText(hand(g.finger),x,y);
      ctx.restore();
    }
    count.textContent=n+(n===1?" finger":" fingers");
  }
  function loop(now) {
    if (!playing || disposed) return;
    position=video ? media.currentTime : Math.min(duration,position+(now-last)*Number(rate.value)/1000);
    if (excerptEnd!==null && position>=excerptEnd) {
      goTo(target);
      return;
    }
    last=now;
    draw(position);
    if (position>=duration) pause();
    else frame=requestAnimationFrame(loop);
  }
  function pause() {
    excerptEnd=null;
    playing=false;
    media.pause();
    button.textContent="Play";
    cancelAnimationFrame(frame);
  }
  function jump(t,chosen=null) {
    pinned=chosen;
    position=Math.max(0,Math.min(duration,t));
    if (video) media.currentTime=position;
    last=performance.now();
    draw(position);
  }
  // Chord members can share a video timestamp. Stepping preserves the
  // individual packet the viewer chose, even after the video metadata loads.
  function goTo(g) {
    pause();
    jump(g ? g.time+.006 : 0,g||null);
  }
  function previous() {
    const g=pinned ? selected[selected.indexOf(pinned)-1] : selected.findLast(a=>a.time<position-.025);
    goTo(g);
  }
  function next() {
    const g=pinned ? selected[selected.indexOf(pinned)+1] : selected.find(a=>a.time>position+.001);
    if (g) goTo(g);
    else {pause();jump(duration);}
  }
  function play() {
    if (disposed) return;
    pinned=null;
    if (position>=duration-.003) jump(0);
    last=performance.now();
    playing=true;
    button.textContent="Pause";
    if (video) media.play().catch(()=>{if (!disposed && media.paused) pause();});
    cancelAnimationFrame(frame);
    frame=requestAnimationFrame(loop);
  }
  function traceOnly() {
    video=false;
    media.hidden=true;
    status.textContent=clip?"Touch log · Video unavailable":"Touch log";
    showing=true;
    toggle.hidden=true; plans.disabled=false;
    last=performance.now();
    draw(position);
  }
  button.onclick=()=>playing ? pause() : play();
  find(".trace-prev").onclick=previous;
  find(".trace-next").onclick=next;
  seek.oninput=()=>{excerptEnd=null;jump(Number(seek.value));};
  rate.onchange=()=>{ media.playbackRate=Number(rate.value); };
  plans.onclick=()=>{
    showPlans=!showPlans;
    plans.setAttribute("aria-pressed",String(showPlans));
    plans.textContent=showPlans?"Plans on":"Plans off";
    draw(position);
  };
  toggle.onclick=()=>{
    showing=!showing;
    plans.disabled=!showing;
    toggle.setAttribute("aria-pressed",String(showing));
    toggle.textContent=showing ? "Touches on" : "Touches off";
    draw(position);
  };
  if (clip) {
    status.textContent="Loading video";
    media.muted=true;
    media.onloadedmetadata=()=>{
      if (disposed) return;
      video=true;
      media.hidden=false;
      status.textContent="Recorded · Silent";
      media.playbackRate=Number(rate.value);
      jump(position,pinned);
      if (playing) play();
    };
    media.onended=()=>{pause();jump(duration);};
    media.onerror=()=>{ if(!disposed) traceOnly(); };
    media.src=clip;
  } else traceOnly();
  draw(position);
  return function dispose() {
    disposed=true;
    if (start.preview) start.preview.onclick=null;
    if (start.inspect) start.inspect.onclick=null;
    pause();
    media.onended=media.onerror=media.onloadedmetadata=null;
    media.removeAttribute("src");
    media.load();
  };
};

// Dashed markers are planner estimates for fingers in the air.
window.drawHover = function(ctx, points) {
  ctx.save();
  ctx.setLineDash([5,4]);
  ctx.textAlign="center";
  ctx.textBaseline="middle";
  ctx.font='bold 13px system-ui';
  for (const [f,x,y] of points) {
    const u=x*(ctx.canvas.width-1),v=y*(ctx.canvas.height-1);
    ctx.beginPath();
    ctx.arc(u,v,16,0,2*Math.PI);
    ctx.fillStyle="#0b182947";
    ctx.fill();
    ctx.strokeStyle="#f8fbffd9";
    ctx.lineWidth=2;
    ctx.stroke();
    ctx.fillStyle="#f8fbffd9";
    ctx.fillText((f%2?"R":"L")+String(1+Math.floor(f/2)),u,v);
  }
  ctx.restore();
};

// All dots are recorded DOWN pixels in the active field. Draw the selected
// finger's path on top of a cached map to avoid rescanning the whole song.
function landingMap(root,{width,left,spanX,spanY,hand,goTo,previous,next}) {
  const screen=root.querySelector("canvas"), ctx=screen.getContext("2d");
  const base=document.createElement("canvas");
  base.width=screen.width; base.height=screen.height;
  const bg=base.getContext("2d");
  const color=g=>g.finger%2?"#6bf5cd":"#afa5ff";
  const location=p=>[24+960*(p[1]-left)/spanX,24+540*p[2]/spanY];
  const dot=(c,point,r,fill)=>{
    c.beginPath();c.arc(...location(point),r,0,Math.PI*2);
    c.fillStyle=fill;c.fill();
  };
  const [leftLabel,rightLabel]=root.querySelectorAll(".map-hands span");
  const readout=root.querySelector(".map-selected");
  const fmt=n=>n.toLocaleString("en-US");
  root.querySelector(".map-scale").textContent=width+" × "+Number((width*9/16).toFixed(1))+" mm · 20 mm grid";
  let hits=[], current=null, dirty=true;
  function background() {
    dirty=false;
    bg.fillStyle="#091220";
    bg.fillRect(0,0,base.width,base.height);
    const unit=960/width;
    bg.beginPath();
    for (let x=24+20*unit;x<984;x+=20*unit) {bg.moveTo(x,24);bg.lineTo(x,564);}
    for (let y=24+20*unit;y<564;y+=20*unit) {bg.moveTo(24,y);bg.lineTo(984,y);}
    bg.strokeStyle="#1d3049";bg.lineWidth=1.5;bg.stroke();
    bg.strokeStyle="#405675";bg.strokeRect(24,24,960,540);
    bg.globalAlpha=hits.length>500 ? .46 : .72;
    for (const g of hits) dot(bg,g.points[0],hits.length>750?5:8,color(g));
    bg.globalAlpha=1;
    const right=hits.filter(g=>g.finger%2).length;
    root.querySelector("strong").textContent=fmt(hits.length)+(hits.length===1?" landing":" landings");
    leftLabel.textContent="Left "+fmt(hits.length-right);
    rightLabel.textContent="Right "+fmt(right);
  }
  function paint() {
    if (!root.open || root.hidden) return;
    if (dirty) background();
    ctx.drawImage(base,0,0);
    const g=current;
    if (!g) {readout.textContent="Before the first press";return;}
    const p=g.points[0];
    readout.textContent=hand(g.finger)+" · "+fmt(hits.indexOf(g)+1)+" of "+fmt(hits.length)+" · "+
      (g.origin?g.reach.toFixed(1)+" mm reach":"First press");
    ctx.save();
    ctx.lineCap=ctx.lineJoin="round";
    if (g.origin) {
      ctx.setLineDash([9,10]);
      ctx.beginPath();ctx.moveTo(...location(g.origin));ctx.lineTo(...location(p));
      ctx.lineWidth=4;ctx.strokeStyle="#f2f6ff";ctx.stroke();ctx.setLineDash([]);
      dot(ctx,g.origin,9,"#091220");ctx.lineWidth=3;ctx.stroke();
    }
    ctx.beginPath();
    for (const point of g.points) ctx.lineTo(...location(point));
    ctx.strokeStyle="#ffc968";ctx.lineWidth=9;ctx.stroke();
    dot(ctx,p,15,color(g));ctx.lineWidth=6;ctx.strokeStyle="#091220";ctx.stroke();
    dot(ctx,p,12,color(g));ctx.lineWidth=4;ctx.strokeStyle="white";ctx.stroke();
    ctx.restore();
  }
  screen.onclick=e=>{
    const box=screen.getBoundingClientRect();
    const x=(e.clientX-box.left)*screen.width/box.width;
    const y=(e.clientY-box.top)*screen.height/box.height;
    // When two presses coincide, another click cycles through them in order.
    const start=hits.indexOf(current)+1;
    let best=16*screen.width/box.width, pick;
    for (let i=0;i<hits.length;i++) {
      const g=hits[(i+start)%hits.length], [u,v]=location(g.points[0]);
      const distance=Math.hypot(x-u,y-v);
      if (distance<best) {best=distance;pick=g;}
    }
    if (pick) goTo(pick);
  };
  screen.onkeydown=e=>{
    const actions=new Map([["ArrowLeft",previous],["ArrowRight",next],
      ["Home",()=>goTo(hits[0])],["End",()=>goTo(hits.at(-1))]]);
    if (actions.has(e.key)) {e.preventDefault();e.stopPropagation();actions.get(e.key)();}
  };
  root.ontoggle=paint;
  return {
    set(rows) {hits=rows;current=null;dirty=true;root.hidden=!hits.length;},
    focus(g) {current=g;paint();},
  };
}
