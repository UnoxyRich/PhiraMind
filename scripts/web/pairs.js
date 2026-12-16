"use strict";
function showPairs(input) {
  const byId=id=>document.getElementById(id);
  if (!input.songs) return showSong(input);
  const songs=input.songs, summary=input.summary, menu=byId("song");
  const fmt=n=>n.toLocaleString("en-US");
  document.querySelector(".connection").textContent="Validation · Offline guest";
  document.querySelector(".intro h1").textContent="Finger choices across songs";
  byId("relay-method").hidden=byId("full-study-hint").hidden=true;
  byId("song-method").hidden=byId("song-selector").hidden=false;
  byId("takeaway").textContent="The profiles chose different fingers on "+fmt(summary.changed)+" of "+
    fmt(summary.matched)+" matched presses across "+songs.length+" songs.";
  for (const [i,song] of songs.entries()) {
    menu.add(new Option(song.name+"  ·  #"+song.id,String(i)));
  }
  const requested=/^#song-([1-9]\d*)$/.exec(location.hash);
  if(requested) {
    const i=songs.findIndex(song=>song.id===Number(requested[1]));
    if (i>=0) menu.value=String(i);
  }
  function choose() {
    const song=songs[Number(menu.value)];
    const cards=document.querySelector(".examples");
    for (const movie of cards.querySelectorAll("video")) {
      movie.onloadedmetadata=movie.onseeked=movie.onerror=null;
      movie.removeAttribute("src");
      movie.load();
    }
    cards.replaceChildren();
    byId("song-detail").textContent=fmt(song.changed)+" of "+fmt(song.matched)+" changed  ·  "+
      "Tablet "+song.tablet.accuracy.toFixed(2)+"% / Phone "+song.phone.accuracy.toFixed(2)+"%";
    showSong(song);
  }
  menu.onchange=choose;
  choose();
}

function showSong(data) {
  const $=id=>document.getElementById(id), rows=data.rows;
  const changed=rows.filter(r=>r.changed).length;
  if (!data.id) $("takeaway").textContent="Both runs earned 270 Perfect judgments. The finger changed on "+changed+" of "+rows.length+" matched presses.";
  $("scope").querySelector('[value="changed"]').disabled=!changed;
  $("scope").querySelector('[value="same"]').disabled=changed===rows.length;
  const type={tap:"Tap",flick:"Flick",hold:"Hold","hold+flick":"Hold + flick"};
  const ms=v=>v==null?"—":Math.round(v)+" ms";
  const mm=v=>v==null?"First press":v.toFixed(1)+" mm";
  const groups=[
    ["All gestures",()=>true],
    ["Taps",r=>r.kind==="tap"],
    ["Flicks",r=>r.kind==="flick"],
    ["Holds",r=>r.kind==="hold"],
    ["Hold + flick",r=>r.kind==="hold+flick"],
    ["Chords",r=>r.tablet.chord && r.phone.chord],
    ["Finger rolls",r=>r.tablet.roll && r.phone.roll],
    ["During a hold",r=>r.tablet.anchor && r.phone.anchor],
  ];
  function annotate(ctx,h,width,grid) {
    ctx.clearRect(0,0,960,540);
    if (grid) {
      ctx.fillStyle="#273650";
      const step=960*20/width;
      for (let x=0;x<960;x+=step) ctx.fillRect(x,0,1,540);
      for (let y=0;y<540;y+=step) ctx.fillRect(0,y,960,1);
    }
    const [x,y]=h.points[0], radius=960*4.75/width;
    const color=h.finger[0]==="L"?"#ad9aff":"#6bf5cd";
    const dot=(x,y,r,c)=>{
      ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fillStyle=c;ctx.fill();
    };
    const line=(path,stroke,w)=>{
      ctx.strokeStyle=stroke;ctx.lineWidth=w;ctx.beginPath();
      for (const [u,v] of path) ctx.lineTo(u,v);
      ctx.stroke();
    };
    ctx.lineCap=ctx.lineJoin="round";
    ctx.font="bold 19px system-ui";ctx.textAlign="center";ctx.textBaseline="middle";
    for (const [f,u,v] of h.others) {
      dot(u,v,radius,"#1d2b43db");ctx.strokeStyle="#a1b1c7";ctx.lineWidth=3;ctx.stroke();
      ctx.fillStyle="#edf3ff";ctx.fillText(f,u,v);
    }
    if (h.previous) {
      ctx.setLineDash([8,10]);
      const reach=[h.previous,[x,y]];
      line(reach,"#0b1626ae",7);line(reach,"#e9eefb",3);
      ctx.setLineDash([]);
      dot(...h.previous,7,"#d5e2f4");
    }
    dot(x,y,radius,color+"4c");
    ctx.strokeStyle="#182236";ctx.lineWidth=10;ctx.stroke();
    ctx.strokeStyle=color;ctx.lineWidth=5;ctx.stroke();
    if (h.points.length>1) {
      line(h.points,"#141826bc",9);line(h.points,"#ffce65",5);
      dot(...h.points.at(-1),6,"#ffce65");
    }
    dot(x,y,6,"white");
    // Keep the tag out of the actual stroke, its lift segment and other pads.
    const obstacles=[...h.points,...h.others.map(([,u,v])=>[u,v])];
    if (h.previous) {
      const [u,v]=h.previous;
      for(let k=1;k<=8;k++) obstacles.push([x+k*(u-x)/8,y+k*(v-y)/8]);
    }
    const options=[[0,-1],[1,0],[-1,0],[0,1]].map(([dx,dy])=>{
      const u=x+dx*(radius+34), v=y+dy*(radius+28);
      const room=Math.min(u-22,938-u,v-16,524-v, ...obstacles.map(([a,b])=>Math.hypot((a-u)*.8,b-v)));
      return {u,v,room};
    });
    const {u:center,v:cy}=options.sort((a,b)=>b.room-a.room)[0];
    ctx.beginPath();ctx.roundRect(center-23,cy-16,46,32,10);
    ctx.fillStyle=color;ctx.fill();
    ctx.fillStyle="#111e35";ctx.fillText(h.finger,center,cy);
  }
  function card(profile,label) {
    const info=data[profile];
    const root=$("card").content.firstElementChild.cloneNode(true);
    document.querySelector(".examples").append(root);
    const find=s=>root.querySelector(s);
    find("h2").textContent=label;
    find(".label span").textContent=info.width+" mm · "+info.fingers+" fingers available";
    const movie=find("video"), canvas=find("canvas"), fallback=find("small");
    const ctx=canvas.getContext("2d");
    let requested, available=!!info.movie;
    const render=()=>{
      const ready=available && movie.readyState>=2 && !movie.seeking && Math.abs(movie.currentTime-requested.time)<.03;
      movie.style.visibility=ready?"visible":"hidden";
      fallback.hidden=available;
      annotate(ctx,requested,info.width,!ready);
    };
    const seek=()=>{
      if (available && movie.readyState>=1) movie.currentTime=requested.time;
      render();
    };
    movie.onloadedmetadata=()=>{if (requested) seek();};
    movie.onseeked=()=>{if (requested) render();};
    movie.onerror=()=>{available=false;if (requested) render();};
    if (available) movie.src=info.movie;
    const names=["index","middle","ring","little"];
    return row=>{
      const h=requested=row[profile], left=h.finger[0]==="L";
      const digit=(left?"Left ":"Right ")+names[Number(h.finger[1])-1];
      const tag=find("b");
      tag.textContent=h.finger;
      tag.className=left?"left":"right";
      find("strong").textContent=digit;
      canvas.setAttribute("aria-label",digit+" at pixel "+h.points[0].join(", ")+" on a "+info.width+" mm field");
      const link=find("a");
      if (info.study) {
        link.hidden=false;
        link.href=info.study+"#press="+h.number;
        link.setAttribute("aria-label","Open "+label.toLowerCase()+" study at press "+h.number);
      }
      const dl=find("dl");
      dl.replaceChildren();
      for (const [title,value] of [["Reach",mm(h.reach)],["Time available",ms(h.gap)],["Minimum time",ms(h.minimum)],["Contact",ms(h.contact)]]) {
        const box=document.createElement("div"),key=document.createElement("dt"),val=document.createElement("dd");
        key.textContent=title;val.textContent=value;box.append(key,val);dl.append(box);
      }
      seek();
    };
  }
  const panels=[card("tablet","Tablet"),card("phone","Phone")];
  let series=[], focus;
  function display(i) {
    i=Math.max(0,Math.min(i,series.length-1));
    const row=focus=series[i];
    $("prev").disabled=i===0;
    $("next").disabled=i===series.length-1;
    $("position").value=String(i+1);
    $("current").textContent=(i+1)+" / "+series.length;
    const extra=groups.slice(5).filter(([,test])=>test(row)).map(([name])=>name);
    const when=data.id ? "Tablet "+row.tablet.time.toFixed(2)+" s / Phone "+row.phone.time.toFixed(2)+" s" :
      (row.tablet.time-rows[0].tablet.time).toFixed(2)+" s after first press";
    $("context").textContent=[type[row.kind],...extra,when,row.tablet.finger+" → "+row.phone.finger].join(" · ");
    for (const draw of panels) draw(row);
  }
  function apply(prefer) {
    const mode=$("scope").value;
    const keep=rows.filter(r=>mode==="every" || (mode==="changed")===r.changed);
    const old=Number($("tech").value);
    $("tech").replaceChildren();
    for (const [i,[title,test]] of groups.entries()) {
      const n=keep.filter(test).length;
      if (n) $("tech").add(new Option(title+" ("+n+")",String(i)));
    }
    const index=keep.some(groups[old][1])?old:0;
    $("tech").value=String(index);
    series=keep.filter(groups[index][1]);
    $("position").max=String(series.length);
    display(Math.max(0,series.indexOf(prefer)));
  }
  function largest() {
    const distance=r=>Math.abs(r.tablet.reach-r.phone.reach);
    const valid=rows.filter(r=>(!changed || r.changed) && r.tablet.reach!=null && r.phone.reach!=null);
    $("scope").value=changed?"changed":"every";
    $("tech").value="0";
    apply(valid.sort((a,b)=>distance(b)-distance(a))[0]);
  }
  $("scope").onchange=$("tech").onchange=()=>apply(focus);
  $("position").oninput=e=>display(Number(e.target.value)-1);
  $("prev").onclick=()=>display(series.indexOf(focus)-1);
  $("next").onclick=()=>display(series.indexOf(focus)+1);
  $("big").onclick=largest;
  document.onkeydown=e=>{
    if(e.ctrlKey||e.metaKey||e.altKey||e.target.matches("input,select")) return;
    const dir={ArrowLeft:-1,ArrowRight:1}[e.key];
    if (dir) {e.preventDefault();display(series.indexOf(focus)+dir);}
  };
  largest();
}

if (document.currentScript?.dataset.source) {
  const pending = document.getElementById("pending");
  fetch(document.currentScript.dataset.source)
    .then(response => {
      if (!response.ok) throw new Error("Unavailable");
      return response.json();
    })
    .then(data => {
      showPairs(data);
      document.querySelector(".compare").hidden = false;
      pending.remove();
    })
    .catch(() => {
      pending.textContent = "The comparison archive could not be verified. Return to Studio and check the local data.";
    });
}
