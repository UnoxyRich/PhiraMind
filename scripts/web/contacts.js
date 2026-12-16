"use strict";

// Playback runs entirely in the browser, after a session has ended.
window.renderContacts = function(root, info, clip) {
  const palette = ["#84caff", "#6bf5cd", "#ff838a", "#ffdf77"];
  const data = new DataView(Uint8Array.from(atob(info.events), c=>c.charCodeAt(0)).buffer);
  const air = new DataView(Uint8Array.from(atob(info.air || ""), c=>c.charCodeAt(0)).buffer);
  function plansAt(t) {
    const limit=t*1e6;
    let lo=0,hi=air.byteLength/8;
    while (lo<hi) {
      const mid=(lo+hi)>>>1;
      if (air.getUint32(mid*8,true)<=limit) lo=mid+1;
      else hi=mid;
    }
    if (!lo) return [];
    const pts=air.getUint32((lo-1)*8,true), points=[];
    if (limit-pts>70000) return points;
    for (let i=(lo-1)*8; i>=0 && air.getUint32(i,true)===pts; i-=8) {
      const value=air.getUint32(i+4,true);
      if (value>>>28===15) break;
      points.push([value>>>28,((value>>>14)&16383)/16383,(value&16383)/16383]);
    }
    return points;
  }
  const gestures = [], current = new Map(), starts = [];
  for (let b=0;b<data.byteLength;b+=9) {
    const time = data.getUint32(b,true)/1e6, bits=data.getUint8(b+4);
    const xy = [time, data.getUint16(b+5,true)*960/65535, data.getUint16(b+7,true)*540/65535];
    const phase=bits&3, finger=(bits>>2)&15;
    if (phase===0 || phase===3) {
      const gesture={time,end:info.duration,points:[xy],finger,kind:bits>>6,dual:phase===3};
      current.set(finger,gesture);
      gestures.push(gesture);
      if (!starts.length || time-starts.at(-1)>.035) starts.push(time);
    } else {
      const gesture=current.get(finger);
      gesture.points.push(xy);
      if (phase===1) {
        gesture.end=time;
        current.delete(finger);
      }
    }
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
    '<div class="trace-key"><span>Tap</span><span>Hold</span><span>Flick</span><span>Drag</span>' +
    '<span>L / R · 1 index, 2 middle, 3 ring, 4 little</span></div></div></div>';
  const find = selector=>root.querySelector(selector);
  const overlay=find(".trace-surface canvas"), ctx=overlay.getContext("2d");
  const media=find("video"), button=find(".trace-play"), seek=find('input'), rate=find("select");
  const status=find(".trace-label"), count=find(".trace-count"), clock=find(".trace-clock");
  const toggle=find(".trace-toggle"), plans=find(".trace-air"), duration=info.duration;
  let showPlans=Boolean(air.byteLength);
  plans.hidden=!showPlans;
  const pretty=t=>Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");
  let frame=null, showing=true, playing=false, last=performance.now(), disposed=false;
  let position=Math.min(duration,starts.length ? starts[0]+.006 : 0);
  let video=false;
  const bands=find(".trace-slider canvas").getContext("2d");
  seek.max=String(duration);
  const lanes=1+gestures.reduce((n,g)=>Math.max(n,g.finger),1);
  for (const g of gestures) {
    bands.fillStyle=palette[g.kind];
    bands.fillRect(920*g.time/duration,g.finger*26/lanes,Math.max(1.6,920*(g.end-g.time)/duration),Math.max(1,26/lanes-.6));
  }
  const labels=find(".trace-key").children;
  palette.forEach((c,k)=>labels[k].style.setProperty("--pen",c));
  function draw(t) {
    seek.value=String(t);
    clock.textContent=pretty(t)+"."+Math.floor(t*10%10)+" / "+pretty(duration);
    ctx.clearRect(0,0,960,540);
    if (!video) {
      ctx.strokeStyle="#ffffff13";
      ctx.lineWidth=1;
      ctx.beginPath();
      for(let x=60;x<960;x+=60) {ctx.moveTo(x,0);ctx.lineTo(x,540);}
      for(let y=60;y<540;y+=60) {ctx.moveTo(0,y);ctx.lineTo(960,y);}
      ctx.stroke();
    }
    if (showing && showPlans) window.drawHover(ctx,plansAt(t));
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
      ctx.fillText((g.finger%2?"R":"L")+String(1+Math.floor(g.finger/2)),x,y);
      ctx.restore();
    }
    count.textContent=n+(n===1?" finger":" fingers");
  }
  function loop(now) {
    if (!playing || disposed) return;
    position=video ? media.currentTime : Math.min(duration,position+(now-last)*Number(rate.value)/1000);
    last=now;
    draw(position);
    if (position>=duration) pause();
    else frame=requestAnimationFrame(loop);
  }
  function pause() {
    playing=false;
    media.pause();
    button.textContent="Play";
    cancelAnimationFrame(frame);
  }
  function jump(t) {
    position=Math.max(0,Math.min(duration,t));
    if (video) media.currentTime=position;
    last=performance.now();
    draw(position);
  }
  function previous() {
    pause();
    const t=starts.findLast(a=>a<position-.025);
    jump(t===undefined ? 0 : t+.006);
  }
  function next() {
    pause();
    const t=starts.find(a=>a>position+.001);
    jump(t===undefined ? duration : t+.006);
  }
  function play() {
    if (disposed) return;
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
  seek.oninput=()=>jump(Number(seek.value));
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
      jump(position);
      if (playing) play();
    };
    media.onended=()=>{pause();jump(duration);};
    media.onerror=()=>{ if(!disposed) traceOnly(); };
    media.src=clip;
  } else traceOnly();
  draw(position);
  return function dispose() {
    disposed=true;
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
    const u=x*959,v=y*539;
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
