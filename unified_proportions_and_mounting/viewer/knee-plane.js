/* The rays already include the V2 mounting. Rotating the view or changing the
   time range never changes a direction or estimates a second plane. */
window.createKneePlanes = function (host, seek, follow) {
  'use strict';
  host.innerHTML = `
    <style>
      #knPlanes {min-width:0; color:var(--text); font-size:12px; container-type:inline-size}
      #knPlanes .kp-controls, #knPlanes .kp-key, #knPlanes .kp-title {
        display:flex; flex-wrap:wrap; align-items:center; gap:6px 12px
      }
      #knPlanes .kp-controls {margin:8px 0}
      #knPlanes .kp-controls h3 {font-size:14px; margin-right:auto}
      #knPlanes [role=group] {display:flex; gap:4px}
      #knPlanes button {height:28px; padding:0 9px}
      #knPlanes .kp-help {margin:6px 0; color:var(--muted); line-height:1.55}
      #knPlanes .kp-key {color:var(--muted); margin:7px 0 10px}
      #knPlanes .kp-key span {display:inline-flex; align-items:center; gap:6px}
      #knPlanes .kp-key span::before {content:""; width:7px; height:7px;
        border:1.5px solid var(--text); border-radius:50%}
      #knPlanes .kp-key span:first-child::before {background:var(--text)}
      #knPlanes .kp-key small {margin-left:auto; font-size:inherit}
      #knPlanes .kp-pair {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:var(--gutter)}
      #knPlanes article {background:var(--card); border:1px solid var(--line); border-radius:9px; overflow:hidden}
      #knPlanes .kp-title {padding:8px 11px; background:var(--quiet); border-bottom:1px solid var(--line)}
      #knPlanes .kp-title b {font-weight:600; font-size:13px}
      #knPlanes .kp-title span {margin-left:auto; color:var(--muted)}
      #knPlanes .kp-stage {position:relative; height:clamp(256px,32cqw,430px)}
      #knPlanes canvas {position:absolute; inset:0; width:100%; height:100%; touch-action:none; cursor:grab}
      #knPlanes canvas:active {cursor:grabbing}
      #knPlanes canvas + canvas {pointer-events:none}
      #knPlanes .kp-value {border-top:1px solid var(--line); padding:7px 10px; min-height:31px;
        color:var(--muted); font-variant-numeric:tabular-nums}
      @container (max-width:640px) {
        #knPlanes .kp-controls h3 {flex-basis:100%}
        #knPlanes .kp-key small {margin-left:0}
        #knPlanes .kp-title, #knPlanes .kp-value {font-size:11px; padding:6px 8px}
        #knPlanes button {padding:0 6px}
      }
    </style>
    <div class="kp-controls">
      <h3>Fitted bend planes</h3>
      <div role="group" aria-label="Fixed segment">
        <button type="button" data-fixed="thigh">Thigh fixed</button>
        <button type="button" data-fixed="ankle">Ankle fixed</button>
      </div>
      <div role="group" aria-label="View both planes">
        <button type="button" data-view="3d">3D</button>
        <button type="button" data-view="face">Face-on</button>
        <button type="button" data-view="edge">Edge-on</button>
      </div>
    </div>
    <p class="kp-help"></p>
    <div class="kp-key">
      <span>Positive plane weight</span><span>Zero plane weight</span>
      <small>Drag to rotate both views · Hover to seek</small>
    </div>
    <div class="kp-pair"></div>`;
  const pair = host.querySelector('.kp-pair');
  const help = host.querySelector('.kp-help');
  const rows = ['L', 'R'].map(side => {
    const name = side === 'L' ? 'Left' : 'Right';
    const card = document.createElement('article');
    card.innerHTML = `<div class="kp-title"><b>${name} knee</b><span></span></div>
      <div class="kp-stage">
        <canvas aria-label="${name} knee, directions relative to the fitted bend plane"></canvas>
        <canvas aria-hidden="true"></canvas>
      </div>
      <div class="kp-value"></div>`;
    pair.append(card);
    const [base, marker] = card.querySelectorAll('canvas');
    return {side, base, marker, count:card.querySelector('span'), value:card.querySelector('.kp-value')};
  });
  const rad = Math.PI / 180;
  const presets = {'3d':[-28, 38], face:[0, 0], edge:[0, 90]};
  let [az, tilt] = presets['3d'];
  let reverse = false, view = '3d', rec, palette, colors, first, last, cursor, drag, pending;

  function controls() {
    for (const b of host.querySelectorAll('button')) {
      const on = b.dataset.view ? b.dataset.view === view : b.dataset.fixed === (reverse ? 'ankle' : 'thigh');
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    }
    help.textContent = (reverse
      ? 'Each dot points from the knee toward the hip in the ankle frame. Ankle twist rotates this plane.'
      : 'Each dot points from the knee toward the ankle in the thigh frame. Twisting the lower leg about its length leaves that direction unchanged.') +
      ' All rays have unit length. The fitted plane appears as a line edge-on.';
  }
  for (const button of host.querySelectorAll('button')) {
    button.onkeydown = e => { if (e.code === 'Space') e.stopPropagation(); };
    button.onclick = () => {
      if (button.dataset.view) {
        view = button.dataset.view;
        [az, tilt] = presets[view];
      } else reverse = button.dataset.fixed === 'ankle';
      controls();
      paint();
    };
  }
  controls();

  // The coordinates are local to the fixed segment. The exporter mirrors
  // the two legs so the same positive coordinate always means inward.
  function project(back, up, inward) {
    const a = az * rad, b = tilt * rad;
    return [back * Math.cos(a) + inward * Math.sin(a),
      up * Math.cos(b) + (inward * Math.cos(a) - back * Math.sin(a)) * Math.sin(b)];
  }
  function arc(deg, r = 1) {
    return project(r * Math.sin(deg * rad), (reverse ? 1 : -1) * r * Math.cos(deg * rad), 0);
  }
  function setup(canvas, w, h) {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }
  function line(g, a, b, color, width = 1) {
    g.beginPath(); g.moveTo(...a); g.lineTo(...b);
    g.strokeStyle = color; g.lineWidth = width; g.stroke();
  }
  function dot(g, xy, r, color, hollow = false) {
    g.beginPath(); g.arc(...xy, r, 0, Math.PI * 2);
    if (hollow) { g.strokeStyle = color; g.lineWidth = 1.15; g.stroke(); }
    else { g.fillStyle = color; g.fill(); }
  }

  // Draw the reference at a fixed radius in the plane inward = 0. Edge view
  // has an angular scale perpendicular to it since inward = sin(departure).
  function guides(g, xy, w, h) {
    const {label, accent, grid, text, card} = palette;
    const knee = xy(project(0, 0, 0));
    const boxes = [];
    function caption(pos, msg, ink = label) {
      const half = g.measureText(msg).width / 2 + 3;
      const x = Math.max(half + 1, Math.min(w - half - 1, pos[0]));
      const y = Math.max(10, Math.min(h - 10, pos[1]));
      if (boxes.some(q => Math.abs(q.x-x) < q.half+half && Math.abs(q.y-y) < 15)) return;
      boxes.push({x,y,half});
      g.strokeStyle = card; g.lineWidth = 3; g.strokeText(msg, x, y);
      g.fillStyle = ink; g.fillText(msg, x, y);
    }
    g.font = '11px "Segoe UI", sans-serif';
    g.textAlign = 'center'; g.textBaseline = 'middle';
    if (view === 'edge') {
      for (const d of [-30,-15,-10,-5,5,10,15,30]) {
        const y = xy(project(0,0,Math.sin(d*rad)))[1];
        if (y < 25 || y > h-25) continue;
        line(g,[34,y],[w-9,y],grid);
        caption([16,y], (d > 0 ? '+' : '−') + Math.abs(d) + '°');
      }
      line(g,[34,knee[1]],[w-9,knee[1]],accent,1.7);
      caption([16,knee[1]],'0°',accent);
      caption([w/2,12],'+ Inward',text);
      caption([w/2,h-12],'− Outward',text);
      caption([w-25,knee[1]-13],'Back');
    } else {
      g.beginPath(); g.moveTo(...knee);
      for (let d=-15; d<=125; d++) g.lineTo(...xy(arc(d,1.045)));
      g.closePath();
      g.globalAlpha = .095; g.fillStyle = accent; g.fill();
      g.globalAlpha = .46; g.strokeStyle = accent; g.lineWidth = 1; g.stroke();
      g.globalAlpha = 1;
      for (let d=0; d<=120; d+=30) line(g,knee,xy(arc(d)),grid);
      for (const r of [.5,1]) {
        g.beginPath();
        for (let d=-15; d<=125; d++) g.lineTo(...xy(arc(d,r)));
        g.lineWidth = r===1 ? 1.6 : 1;
        g.strokeStyle = r===1 ? accent : grid;
        g.stroke();
      }
      const axes = [['Back',1.14,0,0],['Up',0,.52,0],['+ Inward',0,0,.49]];
      for (const [name,x,y,z] of axes) {
        const tip = xy(project(x,y,z));
        const dx = tip[0]-knee[0], dy = tip[1]-knee[1], len = Math.hypot(dx,dy);
        if (len < 26) continue;
        g.setLineDash(z ? [4,3] : []);
        line(g,knee,tip,z ? accent : label);
        g.setLineDash([]);
        caption([tip[0]+dx/len*13,tip[1]+dy/len*13],name,z ? accent : label);
      }
      if (view === 'face') {
        for (const d of [0,30,60,120]) caption(xy(arc(d,1.14)),d+'°');
      }
    }
    caption([knee[0]-19,knee[1]+(reverse ? 12 : -12)], 'Knee',text);
    dot(g,knee,5,card); dot(g,knee,3.3,text);
  }

  function paint() {
    if (!rec) return;
    const w = Math.min(...rows.map(r => r.base.clientWidth));
    const h = Math.min(...rows.map(r => r.base.clientHeight));
    if (w<80 || h<80) return;
    // Use both legs and the full recording to keep the camera fixed under zoom.
    let x0=0, x1=0, y0=0, y1=0;
    function include([x,y]) {
      x0=Math.min(x0,x); x1=Math.max(x1,x);
      y0=Math.min(y0,y); y1=Math.max(y1,y);
    }
    for (let d=-15; d<=125; d++) include(arc(d,1.14));
    include(project(0,.52,0));
    include(project(0,0,.49));
    include(project(0,0,-.49));
    for (const row of rows) {
      const f = row.fit;
      if (!f) continue;
      const back = reverse ? f.reverseBack : f.back;
      const inward = reverse ? f.reverseInward : f.inward;
      row.inward = inward;
      row.points = new Array(rec.t.length);
      for (let i=0; i<rec.t.length; i++) {
        if (!Number.isFinite(back[i]) || !Number.isFinite(inward[i]) || !Number.isFinite(f.up[i])) continue;
        const pt = project(back[i], reverse ? -f.up[i] : f.up[i], inward[i]);
        include(pt);
        if (i>=first && i<=last) row.points[i] = pt;
      }
    }
    const scale = Math.min((w-68)/(x1-x0), (h-44)/(y1-y0));
    const xy = ([x,y]) => [w/2 + scale*(x-(x0+x1)/2), h/2 - scale*(y-(y0+y1)/2)];
    for (const row of rows) {
      const g = setup(row.base,w,h);
      row.overlay = setup(row.marker,w,h);
      row.knee = xy([0,0]);
      row.normal = xy(project(0,0,1)).map((v,j) => v-row.knee[j]);
      const f = row.fit;
      if (!f) {
        row.count.textContent = '';
        row.value.textContent = 'This recording has no fitted plane data.';
        row.value.title = '';
        continue;
      }
      guides(g,xy,w,h);
      let used = 0, paired = 0;
      const radius = last-first>4000 ? 1.8 : 2.4;
      for (const filled of [false,true]) {
        g.globalAlpha = filled ? .86 : .52;
        for (let i=first; i<=last; i++) {
          const pt = row.points[i];
          if (!pt || (f.planeWeight[i]>0) !== filled) continue;
          paired++;
          if (filled) used++;
          row.points[i] = xy(pt);
          dot(g,row.points[i],filled ? radius : radius+.75,colors[i],!filled);
        }
      }
      row.count.textContent = paired ? used.toLocaleString()+' of '+paired.toLocaleString()+' weighted' : 'No paired samples';
    }
    display(cursor);
  }

  function display(index) {
    cursor = index;
    if (!rec || !Number.isInteger(index)) return;
    for (const row of rows) {
      if (!row.fit || !row.overlay || !row.points) continue;
      const g = row.overlay;
      g.clearRect(0,0,row.marker.width,row.marker.height);
      // The timeline is 100 Hz. Hold one real 50 Hz sample across the
      // intervening tick and label it with its own time. Never span a gap.
      const i = row.points[index] ? index : index-1;
      const pt = row.points[i];
      if (!pt || index<first || index>last) {
        row.value.textContent = 'No paired sample at this time';
        row.value.title = '';
        continue;
      }
      const color = colors[i], f = row.fit;
      line(g,row.knee,pt,palette.card,4);
      line(g,row.knee,pt,palette.text,1.65);
      // The shortest path from the measured tip to the reference plane.
      const foot = pt.map((v,j) => v-row.normal[j]*row.inward[i]);
      if (Math.hypot(pt[0]-foot[0],pt[1]-foot[1]) > 9) {
        g.setLineDash([3,3]);
        line(g,foot,pt,palette.accent,1.6);
        g.setLineDash([]);
        dot(g,foot,2.7,palette.accent);
      }
      dot(g,row.knee,3.3,palette.text);
      dot(g,pt,7,palette.card);
      dot(g,pt,6,palette.text,true);
      dot(g,pt,3.6,color,!(f.planeWeight[i]>0));
      const angle = Math.asin(Math.max(-1,Math.min(1,row.inward[i]))) / rad;
      const sense = Math.abs(angle)<.05 ? 'in plane' : angle>0 ? 'inward' : 'outward';
      row.value.textContent = rec.t[i].toFixed(2)+' s · '+Math.abs(angle).toFixed(1)+'° '+sense+
        (f.planeWeight[i]>0 ? ' · Weighted' : ' · Zero plane weight');
      row.value.title = 'Input weights before robust fitting · Plane '+f.planeWeight[i].toPrecision(3)+
        ' · Angular axis '+f.axisWeight[i].toPrecision(3);
    }
  }

  function pick(row,e) {
    if (!row.fit || !row.points) return;
    const rect = row.base.getBoundingClientRect();
    const x = e.clientX-rect.left, y = e.clientY-rect.top;
    let best=12*12, chosen=-1;
    for (let i=first; i<=last; i++) {
      const pt=row.points[i];
      if (!pt) continue;
      const d=(pt[0]-x)**2+(pt[1]-y)**2;
      if (d<best) { best=d; chosen=i; }
    }
    if (chosen>=0) seek(chosen);
  }
  for (const row of rows) {
    const c = row.base;
    c.onpointerenter = () => { if (!drag && row.fit) follow(row.side); };
    c.onpointerdown = e => {
      if (e.button!==0 || drag || !row.fit) return;
      drag={id:e.pointerId,x:e.clientX,y:e.clientY,az,tilt};
      c.setPointerCapture(e.pointerId);
    };
    c.onpointermove = e => {
      if (!drag) { pick(row,e); return; }
      if (e.pointerId!==drag.id) return;
      const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
      if (!drag.moved && dx*dx+dy*dy<9) return;
      drag.moved=true;
      az=drag.az+dx*.5;
      tilt=Math.max(-90,Math.min(90,drag.tilt-dy*.5));
      if (view!=='3d') { view='3d'; controls(); }
      if (!pending) pending=requestAnimationFrame(() => { pending=null; paint(); });
    };
    c.onpointerup = e => {
      if (drag?.id!==e.pointerId) return;
      if (!drag.moved) pick(row,e);
      drag=null;
    };
    c.onpointercancel = c.onlostpointercapture = e => {
      if (drag?.id===e.pointerId) drag=null;
    };
  }
  function draw(record,packet,lo,hi,p,swatches) {
    if (rec!==record) { cursor=undefined; drag=null; }
    rec=record; first=lo; last=hi; palette=p; colors=swatches;
    for (const row of rows) {
      const f=packet?.[row.side]?.planeFit;
      const fields=['back','up','inward','reverseBack','reverseInward','planeWeight','axisWeight'];
      row.fit = f && fields.every(k => ArrayBuffer.isView(f[k]) && f[k].length===rec.t.length) ? f : null;
      row.points=null;
    }
    paint();
  }
  return {draw,display};
};
