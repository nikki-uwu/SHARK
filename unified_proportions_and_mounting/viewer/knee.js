/* A recording has one fit. Selecting a time range only changes which points we draw. */
window.createKneeView = function (offsets, repaint, focusSensor, seek) {
  'use strict';
  const $ = id => document.getElementById(id);
  const panel=$('kneeAnalysis'), state=$('knState'), charts=$('knCharts');
  const planePanel=$('knPlanes'), jump=$('knShowPlane');
  const columns=['L','R'].map(side=>{
    const col=$('knColumn').content.firstElementChild.cloneNode(true);
    charts.insertBefore(col,planePanel);
    const leg=side==='L'?'Left':'Right';
    const [radial,twist,plane]=Array.from(col.querySelectorAll('section'), card=>({
      side, canvas:card.querySelector('canvas'), mark:card.querySelector('i'),
      heading:card.querySelector('h3'), output:card.querySelector('output'), coords:null
    }));
    twist.heading.textContent=leg+' · Axial twist';
    plane.heading.textContent=leg+' · Out of plane';
    twist.canvas.setAttribute('aria-label',leg+' lower leg twist versus knee bend, inward positive');
    plane.canvas.setAttribute('aria-label',leg+' ankle departure from the bend plane versus knee bend, inward positive');
    return {side,leg,radial,twist,plane,count:col.querySelector('.kn-count'),guide:col.querySelector('.kn-guide')};
  });
  const plots=columns.flatMap(c=>[c.radial,c.twist,c.plane]);
  let rec, packet, part='ankle', mode='movement', band='10', start=0, stop=-1, pending=false, version=0;
  let focus='L', colors, colorPalette;
  const bandData=a=>(a.bands&&a.bands[band])||a;
  const bandLabel=()=>band==='full'?'Full (100 Hz)':band+' Hz';
  const planes=window.createKneePlanes(planePanel,seek,follow);
  jump.onclick=()=>{
    panel.scrollTop+=planePanel.getBoundingClientRect().top-panel.getBoundingClientRect().top;
  };
  jump.onkeydown=e=>{if(e.code==='Space')e.stopPropagation()};
  const radius=side=>Math.hypot(...packet[side][part==='ankle'?'lowerLever_m':'upperLever_m']);
  const distance=side=>(100*radius(side)).toFixed(1)+' cm';
  const fmt=(v,n=2)=>Number.isFinite(v)?v.toFixed(n):'—';
  function follow(side) {
    focus=side;
    focusSensor(side+(part==='ankle'?'_SH':'_TH'));
  }
  function refresh() {
    for(const c of columns) {
      c.radial.heading.textContent=c.leg+' '+part;
      c.radial.canvas.setAttribute('aria-label',c.leg+' '+part+' inward acceleration versus signed angular speed');
      c.guide.textContent=packet?distance(c.side)+' to knee':'';
    }
    $('knExplanation').textContent='Knee motion comes from the '+(part==='ankle'?'thigh':'ankle')+
      '. The dashed curve shows the expected inward pull for a rigid connection.';
    $('knColorHelp').textContent=mode==='time'?
      'The gradient below the timeline runs from the start to the end of the recording. Zoom keeps the same colors.':
      'Point colors match the movements on the timeline.';
    $('knTimeScale').hidden=panel.hidden||mode!=='time';
    if(!panel.hidden)follow(focus);
  }
  for(const button of $('kneeTools').querySelectorAll('button[data-color],button[data-part],button[data-band]')) {
    button.onclick=()=>{
      if(button.dataset.color){mode=button.dataset.color;colors=null}
      else if(button.dataset.band)band=button.dataset.band;
      else part=button.dataset.part;
      for(const b of button.parentNode.children) {
        b.setAttribute('aria-pressed',String(b===button));
        b.classList.toggle('active',b===button);
      }
      refresh();repaint();
    };
  }
  // Compute one color per recording tick and reuse it across both legs,
  // both quantities, and all subsequent time selections.
  function pointColors(p) {
    if(mode==='movement') {
      let j=0;
      const segments=rec.segments;
      return Array.from(rec.t,t=>{
        while(j+1<segments.length && t+1e-6>=segments[j].end)j++;
        return p.movement(segments[j]?.label);
      });
    }
    const stops=p.time.map(hex=>hex.slice(1).match(/../g).map(s=>parseInt(s,16)));
    const ramp=Array.from({length:601},(_,i)=>{
      const u=i*(stops.length-1)/600;
      const k=Math.min(Math.floor(u),stops.length-2);
      const rgb=stops[k].map((v,c)=>Math.round(v+(stops[k+1][c]-v)*(u-k)));
      return 'rgb('+rgb.join(',')+')';
    });
    const first=rec.t[0], duration=rec.t.at(-1)-first;
    return Array.from(rec.t,t=>ramp[Math.round((t-first)/duration*600)]);
  }
  function bind(record) {
    version++;rec=record;packet=null;pending=false;
    state.hidden=false;state.textContent='Loading knee data…';charts.hidden=true;jump.disabled=true;
    colors=null;
    refresh();
    if(!panel.hidden)open();
  }
  async function open() {
    refresh();
    if(!rec||packet||pending)return;
    const token=version;
    pending=true;
    try {
      const row=await offsets.read(rec.id);
      if(token!==version)return;
      if(row.n!==rec.t.length||rec.t.some((t,i)=>Math.abs(t-row.t0-i*row.dt)>1e-5))
        throw Error('Knee data and recording clocks differ.');
      for(const key of ['L','R']) {
        const {analysis,planeFit}=row[key];
        if(!analysis)throw Error('Knee plots are missing from this recording. Reload the updated viewer.');
        for(const data of [analysis,planeFit]) {
          if(!data)continue;
          for(const [name,value] of Object.entries(data))
            if(typeof value==='string')data[name]=offsets.decode(value,Float32Array,row.n);
        }
        if(analysis.bands) {
          for(const b of Object.values(analysis.bands)) {
            if(!b)continue;
            for(const [name,value] of Object.entries(b))
              if(typeof value==='string')b[name]=offsets.decode(value,Float32Array,row.n);
          }
        }
      }
      packet=row;state.hidden=true;charts.hidden=false;
      jump.disabled=!row.L.planeFit&&!row.R.planeFit;
      refresh();repaint();
    } catch(error) {
      if(token===version)state.textContent=error.message;
    } finally {if(token===version)pending=false}
  }

  // The axes are fitted to the visible measurements. Include zero and the
  // ideal curve, so a nearly stationary bend can still be inspected.
  function scale(lo,hi,ticks,symmetric) {
    const span=Math.max(.001,hi-lo);
    const target=span/ticks, base=10**Math.floor(Math.log10(target));
    const step=base*([1,2,2.5,5,10].find(v=>v*base>=target)||10);
    const min=Math.floor((lo-.045*span)/step), max=Math.ceil((hi+.045*span)/step);
    const bound=Math.max(-min,max);
    return {min:symmetric?-bound:min,max:symmetric?bound:max,step};
  }
  // Compute one set of limits for both parabolas and a second set for
  // all four angle plots, even when one side has no samples in view.
  function drawGroup(radial,p) {
    let x0=0,x1=0,y0=0,y1=0;
    const rows=columns.flatMap(c=>{
      const a=packet[c.side].analysis;
      const bd=bandData(a);
      const bend=bd.bend||a.bend, twist=bd.twist||a.twist, plane=bd.plane||a.plane;
      return radial?[{plot:c.radial,x:bd[part+'Speed'],y:bd[part+'Inward'],label:'Toward knee (m/s²)',counter:c.count}]:[
        {plot:c.twist,x:bend,y:twist,label:'Axial twist (°)'},
        {plot:c.plane,x:bend,y:plane,label:'Out of plane (°)'}
      ];
    });
    for(const row of rows) {
      const {x,y}=row;
      let count=0;
      for(let i=start;i<=stop;i++) {
        if(!Number.isFinite(x[i])||!Number.isFinite(y[i]))continue;
        count++;
        x0=Math.min(x0,x[i]);x1=Math.max(x1,x[i]);
        y0=Math.min(y0,y[i]);y1=Math.max(y1,y[i]);
      }
      if(row.counter)row.counter.textContent=count.toLocaleString()+' samples';
      row.count=count;
    }
    if(radial) {
      x1=Math.max(-x0,x1);x0=-x1;
      y1=Math.max(y1,radius('L')*x1*x1,radius('R')*x1*x1);
    }
    const w=Math.min(...rows.map(r=>r.plot.canvas.clientWidth));
    const h=Math.min(...rows.map(r=>r.plot.canvas.clientHeight));
    const X=scale(x0,x1,Math.max(3,Math.floor((w-74)/56)),radial);
    const Y=scale(y0,y1,Math.max(3,Math.floor((h-58)/33)),false);
    for(const row of rows)paint(row,X,Y,p,radial);
  }
  function paint({plot,x,y,label,count},X,Y,p,radial) {
    const c=plot.canvas, w=c.clientWidth,h=c.clientHeight;
    const dpr=window.devicePixelRatio||1;
    c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);
    const g=c.getContext('2d');
    g.setTransform(dpr,0,0,dpr,0,0);
    const left=58,right=w-19,top=13,bottom=h-43;
    plot.coords=null;
    if(right<=left||bottom<=top)return;
    g.font='12px "Segoe UI",sans-serif';g.textAlign='center';g.fillStyle=p.muted;
    if(!count){g.fillText('No usable knee samples in this interval',w/2,h/2,w-15);return}
    const r=radius(plot.side);
    const sx=v=>left+(right-left)*(v/X.step-X.min)/(X.max-X.min);
    const sy=v=>bottom-(bottom-top)*(v/Y.step-Y.min)/(Y.max-Y.min);
    g.font='11px "Segoe UI",sans-serif';g.textBaseline='middle';
    for(const axis of [X,Y]) {
      const horiz=axis===X;
      for(let j=axis.min;j<=axis.max;j++) {
        const v=axis.step*j, px=horiz?sx(v):sy(v);
        g.fillStyle=j?p.grid:p.label;
        if(horiz)g.fillRect(Math.round(px),top,1,bottom-top);
        else g.fillRect(left,Math.round(px),right-left,1);
        g.fillStyle=p.label;g.textAlign=horiz?'center':'right';
        g.fillText(String(+v.toPrecision(5)),horiz?px:left-7,horiz?bottom+12:px,51);
      }
    }
    g.font='600 12px "Segoe UI",sans-serif';g.fillStyle=p.muted;g.textAlign='center';
    g.fillText(radial?'Knee-to-'+part+' angular speed in room (rad/s)':'Knee bend (°)',(left+right)/2,h-12,right-left);
    g.save();g.translate(14,(top+bottom)/2);g.rotate(-Math.PI/2);
    g.fillText(label,0,0,h-10);g.restore();

    g.save();g.beginPath();g.rect(left,top,right-left,bottom-top);g.clip();
    if(radial) {
      g.strokeStyle=p.muted;g.lineWidth=1.8;g.setLineDash([6,5]);g.beginPath();
      for(let j=0;j<=300;j++) {
        const v=X.step*(X.min+j*(X.max-X.min)/300);
        g.lineTo(sx(v),sy(r*v*v));
      }
      g.stroke();g.setLineDash([]);
    }
    const size=count>3000?1.55:count>800?1.9:2.35;
    g.globalAlpha=count>2000 ? 0.62 : 0.83;
    plot.coords={x,y,sx,sy};
    for(let i=start;i<=stop;i++) {
      if(!Number.isFinite(x[i])||!Number.isFinite(y[i]))continue;
      g.beginPath();
      g.fillStyle=colors[i];
      g.arc(sx(x[i]),sy(y[i]),size,0,2*Math.PI);g.fill();
    }
    g.restore();
  }
  function draw(first,last,palette) {
    if(!packet||panel.hidden)return;
    start=first;stop=last;
    if(!colors||colorPalette!==palette) {
      colors=pointColors(palette);colorPalette=palette;
    }
    drawGroup(true,palette);
    drawGroup(false,palette);
    planes.draw(rec,packet,first,last,palette,colors);
  }
  function readout(side,i) {
    const a=packet[side].analysis;
    const bd=bandData(a);
    const bendArr=bd.bend||a.bend, twistArr=bd.twist||a.twist, planeArr=bd.plane||a.plane;
    const t=rec.t[i].toFixed(2)+' s   ·   ';
    if(!Number.isFinite(bendArr[i]))return [t+'No paired sample',t+'No paired sample',t+'No paired sample'];
    const bend='Bend '+fmt(bendArr[i],1)+'°   ·   ';
    const signed=v=>(v>=.05?'+':'')+fmt(v,1)+'°';
    return [
      t+fmt(bd[part+'Speed'][i])+' rad/s   ·   '+fmt(bd[part+'Inward'][i],3)+' m/s²',
      bend+'Axial twist '+signed(twistArr[i]),
      bend+'Out of plane '+signed(planeArr[i])
    ];
  }
  function display(i) {
    if(!packet||panel.hidden)return;
    for(const {mark,coords:s} of plots){
      mark.hidden=!s||i<start||i>stop||!Number.isFinite(s.x[i])||!Number.isFinite(s.y[i]);
      if(!mark.hidden){mark.style.left=s.sx(s.x[i])+'px';mark.style.top=s.sy(s.y[i])+'px'}
    }
    for(const c of columns) {
      const [radial,twist,plane]=readout(c.side,i);
      c.radial.output.textContent=radial;
      c.twist.output.textContent=twist;
      c.plane.output.textContent=plane;
    }
    planes.display(i);
  }
  for(const plot of plots)plot.canvas.onpointermove=e=>{
    if(!packet||!plot.coords)return;
    if(focus!==plot.side)follow(plot.side);
    let best=12*12, index=-1;
    const {x,y,sx,sy}=plot.coords;
    for(let i=start;i<=stop;i++) {
      const d=(sx(x[i])-e.offsetX)**2+(sy(y[i])-e.offsetY)**2;
      if(d<best){best=d;index=i}
    }
    if(index>=0)seek(index);
  };
  function summary(i) {
    if(!packet)return state.textContent;
    return columns.flatMap(c=>[c.leg+' '+part+' · '+bandLabel()+' · full recording fit '+distance(c.side),
      ...readout(c.side,i)]).join('\n');
  }
  return {bind,open,draw,display,summary,controls:[]};
};
