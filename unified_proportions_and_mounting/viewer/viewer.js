/* SHARK Microscope. Coordinates, clocks and masks are prepared by export_signals.py. */
(() => {
  'use strict';
  const $ = sel => document.querySelector(sel);
  const $$ = sel => Array.from(document.querySelectorAll(sel));
  const channels = {
    HEAD:'Headset',L_CTRL:'Left controller',R_CTRL:'Right controller',
    CHEST:'Chest',WAIST:'Waist',HIP:'Hip',
    L_UA:'Left upper arm',R_UA:'Right upper arm',
    L_TH:'Left upper leg',R_TH:'Right upper leg',L_SH:'Left ankle',R_SH:'Right ankle'
  };
  const displayOrder = ['HEAD','CHEST','L_CTRL','R_CTRL','WAIST','HIP','L_UA','R_UA','L_TH','R_TH','L_SH','R_SH'];
  const names = {pos:'Position \xb7 m',rot:'Rotation \xb7 \xb0',speed:'Speed \xb7 m/s',omega:'Angular speed \xb7 \xb0/s',acc:'Acceleration \xb7 m/s\xb2'};
  const compact = {pos:'Position \xb7 m',rot:'Rotation \xb7 \xb0',speed:'Speed \xb7 m/s',omega:'Angular \xb7 \xb0/s',acc:'Accel \xb7 m/s\xb2'};
  const nativeClock = {pos:'tp',rot:'tr',speed:'ts',omega:'to',acc:'ta'};
  // The timeline and knee plots share the exact same movement swatches.
  // Each pair gives the ink for a dark and a light background respectively.
  const stages = {
    Stand:['#abb7ca','#566279'], Head:['#56d8ff','#006b91'],
    Turn:['#ffda62','#905800'], Bend:['#45dfae','#007552'],
    Arms:['#c29aff','#743db9'], 'Hip circles':['#ff9b59','#b24809'],
    Walk:['#ff6685','#bc174a'], 'Turn CW':['#70a6ff','#2252c5'],
    'Turn CCW':['#f497ed','#a22a91'], Reposition:['#c0df64','#586e04'],
    Finish:['#899ac8','#465681'], Unannotated:['#a4a7b3','#626477']
  };
  const related = {'Hip shifts':'Hip circles','Bent turns':'Turn',Rise:'Bend',
    'Weight shifts':'Reposition',Raises:'Arms',Steps:'Walk',Dip:'Bend'};
  const statuses = ['Observed', 'Bridged', 'Discarded', 'Derivative unsafe'];
  const statusStyles = ['ok','bridge','drop','caution'];
  const statusTitles = ['Observed and safe for derivatives','Estimated in SHARK v4.0 to support filtering. Excluded from derivative observations.','Excluded in this signal copy','Observed, excluded for derivatives'];
  const bandNames = {geom:'100 Hz',body:'Body 3.5 Hz',arm:'Arms 1.5 Hz',strap:'Strap 4.2 Hz'};
  const v = $('#viewport'), plots = $('#plots'), slider = $('#slider'), marker = $('#marker');
  const el = (tag, cls, parent, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  };
  const bound = (x,lo,hi) => Math.min(hi,Math.max(lo,x));
  const formatT = s => s.toFixed(2) + ' s';
  let rec, band = 'geom', index = 0, first = 0, last = 0, end = 0, native = true, compensateBias = true;
  const chosen = new Set(displayOrder);
  let cards = [], order = 0;
  let hover = '', playback = false, startedAt, origin, playFrame;
  let repaint = null, drawFrame = null, drag = null, loaded = false;
  const movement = window.createMovementView(repaintAll);
  const evidence = window.createEvidenceView(repaintAll,hoverSlot);
  const offsets = window.createOffsetsView(repaintAll,hoverSlot);
  const accelBias = window.createAccelBiasView(repaintAll,hoverSlot);
  const knee = window.createKneeView(offsets,repaintAll,hoverSlot,i=>{if(loaded&&!playback&&!drag)seek(i)});
  let analysis = null;
  let palette;
  function theme() {
    const st = getComputedStyle(document.documentElement);
    const color = x => st.getPropertyValue('--'+x).trim();
    palette = Object.fromEntries(['grid','text','muted','label','accent','x','y','z','single','bridge','drop','caution','card'].map(k => [k,color(k)]));
    palette.rawAxes = ['raw-x','raw-y','raw-z'].map(color);
    palette.nativeAxes = ['native-x','native-y','native-z'].map(color);
    palette.speed = color('speed');
    palette.nativeSpeed = color('native-speed');
    const light=document.documentElement.dataset.theme==='light';
    palette.movement=label=>(stages[label] || stages[related[label]] || stages.Unannotated)[light?1:0];
    palette.time=light ?
      ['#6633c0','#1659d4','#00849f','#008452','#919000','#d36600','#cf1640'] :
      ['#b490ff','#5599ff','#37d4fa','#36e1a1','#d4e954','#ffab42','#ff5574'];
    $('#knTimeScale').style.background='linear-gradient(to right,'+palette.time.join(',')+')';
    for(const node of $$('#segments .segment'))node.style.backgroundColor=palette.movement(node.dataset.label);
  }
  theme();
  $('#theme').onclick = () => {
    const root = document.documentElement;
    const dark = root.dataset.theme === 'light';
    root.dataset.theme = dark ? 'dark' : 'light';
    $('#theme').title = 'Switch to ' + (dark?'light':'dark') + ' mode';
    $('#theme').setAttribute('aria-label',$('#theme').title);
    theme();
    repaintAll();
    window.skeleton?.refresh();
  };
  function active(root, prop, key) {
    $$(root+' button').forEach(b => {
      const match = b.dataset[prop] === key;
      b.classList.toggle('active',match);
      b.setAttribute('aria-pressed',String(match));
    });
  }
  [
    ['HEAD','L_CTRL','R_CTRL'], ['CHEST','WAIST','HIP'], ['L_UA','R_UA'], ['L_TH','R_TH','L_SH','R_SH']
  ].forEach(group => {
    const wrap = el('div','sensorGroup',$('#sensorList'));
    group.forEach(slot => {
      const label = el('label','',wrap);
      const input = el('input','',label);
      input.type='checkbox'; input.value=slot; input.checked=true;
      label.append(channels[slot]);
      input.onchange = () => {
        if (input.checked) chosen.add(slot);
        else chosen.delete(slot);
        createCharts();
      };
    });
  });
  // Keep the user's selections for absent boards when changing recordings.
  function showRecordedSensors() {
    for (const group of $$('#sensorList .sensorGroup')) {
      for (const c of group.querySelectorAll('input')) {
        c.parentElement.hidden = c.disabled = !!rec.missingSensors?.includes(c.value);
        c.checked = chosen.has(c.value);
      }
      group.hidden = !group.querySelector('input:enabled');
    }
  }
  function visibleSensors() {
    return displayOrder.filter(slot => chosen.has(slot) && !rec.missingSensors?.includes(slot));
  }
  function selectAll(all) {
    for (const c of $$('#sensorList input:enabled')) {
      c.checked = all;
      if (all) chosen.add(c.value);
      else chosen.delete(c.value);
    }
    createCharts();
  }
  $('#selectAll').onclick = () => selectAll(true);
  $('#clearAll').onclick = () => selectAll(false);
  $('#native').onchange = e => { native = e.target.checked; repaintAll(); };
  $('#compensateBias').onchange = e => {
    compensateBias = e.target.checked;
    offsets.setCompensateBias(compensateBias);
    repaintAll();
  };
  offsets.setCompensateBias(compensateBias);
  function yBiasFor(slot) {
    if (!compensateBias || !rec) return 0;
    const v = window.SHARK_ACCEL_BIAS?.[rec.id]?.[slot]?.applied_y;
    return Number.isFinite(v) ? v : 0;
  }
  $$('#bands button').forEach(b => b.onclick = () => {
    band = b.dataset.band;
    active('#bands','band',band);
    repaintAll();
  });
  active('#bands','band',band);
  const tabs=$$('#analysisTabs button');
  function showTab(tab) {
    const motionMode=tab.id==='motionTab', evidenceMode=tab.id==='evidenceTab', offsetsMode=tab.id==='offsetsTab', accelBiasMode=tab.id==='accelBiasTab';
    const kneeMode=tab.id==='kneeTab';
    analysis=motionMode?movement:evidenceMode?evidence:offsetsMode?offsets:accelBiasMode?accelBias:kneeMode?knee:null;
    for (const id of ['#bands','.native','#rawLegend','.channels','#viewport']) $(id).hidden=tab.id!=='rawTab';
    $('#biasToggleWrap').hidden=tab.id!=='rawTab' && tab.id!=='offsetsTab';
    for (const id of ['#motionLegend','#movement','#motionDisplay']) $(id).hidden=!motionMode;
    for (const id of ['#evidence','#evidenceLegend','#evidenceTools','#evidenceVersion']) $(id).hidden=!evidenceMode;
    for (const id of ['#offsets','#offsetsLegend','#offsetsTools']) $(id).hidden=!offsetsMode;
    for (const id of ['#accelBias','#accelBiasLegend','#accelBiasTools']) $(id).hidden=!accelBiasMode;
    for (const id of ['#kneeAnalysis','#kneeLegend','#kneeTools']) $(id).hidden=!kneeMode;
    if(!kneeMode)$('#knTimeScale').hidden=true;
    $('#standInfo').hidden=!motionMode || !movement.ready();
    for(const b of tabs){
      const selected=b===tab;
      b.setAttribute('aria-selected',String(selected));b.tabIndex=selected?0:-1;
    }
    $('#copy').title=kneeMode?'Copy knee measurements for the current time':
      accelBiasMode?'Copy accel bias histogram summary':
      offsetsMode?'Copy recording, interval, knee, fit weight and acceleration values':
      evidenceMode?'Copy recording, interval, sample weights and reasons':
      motionMode?'Copy recording, interval, cursor and movement scores':'Copy recording, interval, cursor, filter and visible sensors';
    analysis?.open?.();
    resize();
  }
  for(const tab of tabs)tab.onclick=e=>{
    showTab(tab);
    if(e.detail>0)document.getElementById(tab.getAttribute('aria-controls')).focus({preventScroll:true});
  };
  $('#analysisTabs').onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;
    e.stopPropagation();e.preventDefault();
    const i=tabs.indexOf(e.target), n=tabs.length;
    const next=e.key==='Home'?0:e.key==='End'?n-1:(i+n+(e.key==='ArrowRight'?1:-1))%n;
    showTab(tabs[next]);tabs[next].focus();
  };
  const statusAt = (s,i) => s.discarded[i]?2:s.bridged[i]?1:s.deriv[i]?0:3;
  const atIndex = sec => bound(Math.round((sec-rec.t[0])*100),0,end);
  function timeFromPlot(e,c) {
    const x = e.clientX-c.plot.getBoundingClientRect().left;
    return bound(Math.round(first+(x-c.left)/c.width*(last-first)),first,last);
  }
  const timeFromStrip = e => {
    const box = $('#overview').getBoundingClientRect();
    return bound(Math.round((e.clientX-box.left)/box.width*end),0,end);
  };
  function hoverSlot(slot) {
    if (hover===slot) return;
    hover=slot;
    window.skeleton?.focusSensor?.(slot);
  }
  function showDrag(a,b) {
    const l=Math.min(a,b), r=Math.max(a,b);
    const controls=analysis ? (analysis.controls || [analysis.control]) : cards;
    for(const c of controls) {
      c.selection.hidden=r-l<2;
      if(c.selection.hidden) continue;
      c.selection.style.left = (c.left+(l-first)*c.width/(last-first))+'px';
      c.selection.style.width = ((r-l)*c.width/(last-first))+'px';
    }
  }
  function interact(elem,c) {
    const at = e => c?timeFromPlot(e,c):timeFromStrip(e);
    elem.onpointerdown = e => {
      if (e.button!==0 || !loaded || (c&&!c.width)) return;
      e.preventDefault();
      pause();
      elem.setPointerCapture(e.pointerId);
      drag={element:elem,x:e.clientX,i:at(e)};
      if(c?.slot) hoverSlot(c.slot);
      c?.pick?.(e);
    };
    elem.onpointermove = e => {
      if (!loaded || (c&&!c.width) || (drag && drag.element!==elem)) return;
      const i = at(e);
      if (c?.slot) hoverSlot(c.slot);
      if (drag) {
        if(c) showDrag(drag.i,i);
        highlight(Math.min(drag.i,i),Math.max(drag.i,i));
      }
      if (!playback && c) seek(i);
    };
    elem.onpointerup = e => {
      if(drag?.element!==elem)return;
      const a=drag.i, b=at(e), big=Math.abs(e.clientX-drag.x)>=4;
      drag=null;
      showDrag(0,0);
      if (big && Math.abs(a-b)>=2) {
        setRange(Math.min(a,b),Math.max(a,b),Math.min(a,b));
      } else {
        if (b<first || b>last) setRange(0,end,b);
        else { highlight(first,last); seek(b); }
      }
    };
    elem.onpointercancel = () => {
      drag=null; showDrag(0,0); highlight(first,last);
    };
    elem.ondblclick = () => setRange(0,end,index);
    if(!c) return;
    elem.addEventListener('wheel',e => {
      if(!c.width || !(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      pause();
      const f=at(e);
      const len=bound(Math.round((last-first)*Math.exp(e.deltaY*.0025)),8,end);
      const a=bound(Math.round(f-len*(f-first)/(last-first)),0,end-len);
      setRange(a,a+len,f);
    }, {passive:false});
  }
  function createCharts() {
    if(!rec)return;
    const currentScroll = v.scrollTop;
    plots.replaceChildren();
    cards=[];
    const visible=visibleSensors();
    $('#empty').hidden = visible.length!==0;
    for(const slot of visible) {
      const card=el('section','sensor-card',plots);
      card.dataset.slot=slot;
      const title=el('div','sensor-title',card);
      el('h3','',title,channels[slot]);
      const status=el('span','status',title);
      const plot=el('div','plot',card);
      const canvas=el('canvas','trace',plot);
      canvas.setAttribute('role','img');
      canvas.setAttribute('aria-label',channels[slot]+' signals');
      const readouts=el('div','readouts',plot);
      const selection=el('div','selection',plot); selection.hidden=true;
      const cursor=el('div','playhead',plot);
      const keys = rec.sensors[slot].native.pos ? ['pos','rot','speed','omega'] : ['rot','acc'];
      const fields=keys.map(k=>{
        const row=el('div','values',readouts);
        return {key:k,row,values:rec.sensors[slot][band][k].map((_,i)=>el('b',(['speed','omega'].includes(k)?'scalar':['x','y','z'][i]),row))};
      });
      const c={slot,card,status,plot,canvas,selection,cursor,keys,fields};
      cards.push(c);
      interact(plot,c);
    }
    resize(); v.scrollTop=currentScroll;
  }
  function resize() {
    if (!rec) return;
    $$('.segment span').forEach(label=>label.classList.toggle('hide',label.scrollWidth>label.parentElement.clientWidth+1 || label.parentElement.clientWidth<28));
    if(analysis){repaintAll();return}
    const gap=parseFloat(getComputedStyle(plots).rowGap);
    const rows=Math.max(1,Math.min(3,Math.ceil(cards.length/2)));
    const fit=Math.floor((v.clientHeight-(rows-1)*gap)/rows);
    let st='';
    for(let i=0;i<cards.length;i+=2) {
      const optical=cards[i].keys.length===4 || cards[i+1]?.keys.length===4;
      const minimum=optical ? 295 : 195;
      st+=Math.max(minimum,fit)+'px ';
    }
    plots.style.gridTemplateRows=st;
    repaintAll();
  }
  new ResizeObserver(resize).observe(v);
  new ResizeObserver(resize).observe($('#movement'));
  new ResizeObserver(resize).observe(evidence.control.plot);
  new ResizeObserver(resize).observe($('#accelBias'));
  new ResizeObserver(resize).observe($('#kneeAnalysis'));
  const offsetsObserver = new ResizeObserver(resize);
  for(const c of offsets.controls)offsetsObserver.observe(c.plot);
  function repaintAll() {
    if(!rec)return;
    if(repaint)cancelAnimationFrame(repaint);
    repaint=requestAnimationFrame(()=>{
      repaint=null;
      if(analysis)analysis.draw(first,last,palette);
      else for(const c of cards) render(c);
      display();
    });
  }
  function idxGe(t,value) {
    let a=0,b=t.length;
    while(a<b) {
      const m=(a+b)>>>1;
      if(t[m]<value)a=m+1; else b=m;
    }
    return a;
  }
  const axisNum = (n,span) => {
    if(Math.abs(n)<1e-8)return '0';
    if(Math.abs(n)>=10000)return n.toExponential(0);
    const dp = span>=40?0:span>=4?1:span>=.4?2:span>=.04?3:4;
    return n.toFixed(dp);
  };
  function render(c) {
    const s=rec.sensors[c.slot][band], raw=rec.sensors[c.slot].native;
    const w=c.plot.clientWidth,h=c.plot.clientHeight;
    if(!w||!h)return;
    const ratio=window.devicePixelRatio || 1;
    const canvas=c.canvas;
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    const g=canvas.getContext('2d');
    g.setTransform(ratio,0,0,ratio,0,0);
    const left=46, right=w-12, width=right-left;
    c.left=left;c.width=width;
    const t0=rec.t[first], t1=rec.t[last], timeWidth=width/(t1-t0);
    const toX = t => left+(t-t0)*timeWidth;
    const step = width/(last-first);
    const fx = i => left+(i-first)*step;
    const fieldHeight=(h-20)/c.keys.length;
    c.cursor.style.setProperty('--lane',fieldHeight+'px');
    const gridN=Math.max(2,Math.min(8,Math.floor(width/85)));
    const font = '11px "Segoe UI",sans-serif';
    const short=w<355;
    const overlays=[];
    for(let i=first;i<=last;) {
      const status=statusAt(s,i);
      if(!status){i++;continue}
      const begin=i;
      while(i<=last&&statusAt(s,i)===status)i++;
      overlays.push({status,x:Math.max(left,fx(begin)-step/2),x2:Math.min(right,fx(i)-step/2)});
    }
    function drawTrace(times,data,start,stop,asNative,toY,color,yShift) {
      // Preserve every vertex, including extrema sharing the same display
      // pixel. The four captures use R2's 45 ms native interruption threshold.
      const dy=yShift||0;
      g.strokeStyle=color;
      g.lineWidth=asNative ? (step<1 ? 2.25 : 3.1) : 1.65;
      g.globalAlpha=asNative ? (step<1 ? .75 : .88) : 1;
      g.lineJoin='round';
      g.beginPath();
      let previous=NaN;
      for(let i=start;i<=stop;i++) {
        const val=data[i], t=times[i];
        if(!Number.isFinite(val)) {previous=NaN; continue}
        const x=toX(t), y=toY(val+dy);
        if(!Number.isFinite(previous) || (asNative && t-previous>.045))
          g.moveTo(x,y);
        else g.lineTo(x,y);
        previous=t;
      }
      g.stroke();
      g.globalAlpha=1;
    }
    function nativeDots(times,data,start,stop,toY,color) {
      // Dots are an overlay on the solid native trace, at arrival times only.
      const radius=Math.min(2.55,1.65+step*.1);
      g.fillStyle=color;
      g.beginPath();
      for(let i=start;i<=stop;i++){
        if(!Number.isFinite(data[i]))continue;
        const x=toX(times[i]), y=toY(data[i]);
        g.moveTo(x+radius,y);
        g.arc(x,y,radius,0,Math.PI*2);
      }
      g.fill();
    }
    for(let lane=0;lane<c.fields.length;lane++) {
      const f=c.fields[lane], key=f.key;
      const measured=s[key], reference=raw[key], rt=raw[nativeClock[key]];
      const accShift=key==='acc'?-yBiasFor(c.slot):0;
      const shiftOf=i=>(i===1?accShift:0);
      const rawFirst=Math.max(0,idxGe(rt,t0)-1),rawLast=Math.min(rt.length-1,idxGe(rt,t1));
      const base=lane*fieldHeight;
      f.row.style.top=(base+3)+'px';
      const top=base+22, bottom=base+fieldHeight-4;
      let lo=Infinity,hi=-Infinity;
      function extent(data,start,stop,useShift) {
        data.forEach((y,ch)=>{
          const dy=useShift?shiftOf(ch):0;
          for(let i=start;i<=stop;i++){
            const a=y[i]; if(!Number.isFinite(a))continue;
            const v=a+dy;
            if(v<lo)lo=v;if(v>hi)hi=v;
          }
        });
      }
      extent(measured,first,last,true);
      if(native)extent(reference,rawFirst,rawLast,false);
      if(!Number.isFinite(lo)){lo=0;hi=1;}
      const margin=Math.max((hi-lo)*.085,key==='pos'?.0001:.001);
      hi+=margin; lo-=margin;
      if(measured.length===1)lo=0;
      const span=hi-lo;
      const toY = value => bottom-(value-lo)/span*(bottom-top);
      g.fillStyle=palette.text;
      g.font='600 '+(short?'11px':'12px')+' "Segoe UI", sans-serif';
      g.textAlign='left';g.textBaseline='middle';
      const label=(short?compact:names)[key];
      g.fillText(label,10,base+11);
      if(native && measured.length===1) {
        const start=24+g.measureText(label).width, y=base+11;
        g.font=font;
        if(start+137 < w-62) {
          g.fillStyle=palette.nativeSpeed;
          g.fillRect(start-5,y-1.5,12,3);
          g.fillText('Native',start+11,y);
          g.fillStyle=palette.speed;
          g.fillRect(start+53,y-1,12,2);
          g.fillText('Processed',start+70,y);
        }
      }
      g.font=font;
      g.strokeStyle=palette.grid;g.lineWidth=.85;
      g.beginPath();
      for(let x=0;x<=gridN;x++){
        const xx=left+width*x/gridN;
        g.moveTo(xx,top);g.lineTo(xx,bottom);
      }
      const horizontal=(bottom-top)>68?4:2;
      for(let k=0;k<=horizontal;k++) {
        const yy=top+(bottom-top)*k/horizontal;
        g.moveTo(left,yy);g.lineTo(right,yy);
        if(k===0 || k===horizontal || bottom-top>53) {
          g.textAlign='right';g.fillStyle=palette.label;
          g.fillText(axisNum(hi-span*k/horizontal,span),left-5,yy,40);
        }
      }
      g.stroke();
      g.save();
      g.beginPath();g.rect(left,top,width,bottom-top);g.clip();
      for(const o of overlays){
        g.fillStyle=palette[statusStyles[o.status]];
        g.globalAlpha=o.x2-o.x<1.4?.72:.22;
        g.fillRect(o.x,top,Math.max(1.2,o.x2-o.x),bottom-top);
      }
      g.globalAlpha=1;
      if(lo<0&&hi>0) {
        g.strokeStyle=palette.label;g.lineWidth=.6;g.globalAlpha=.42;
        g.beginPath();g.moveTo(left,toY(0));g.lineTo(right,toY(0));g.stroke();g.globalAlpha=1;
      }
      const colors=measured.length===1?[palette.speed]:palette.rawAxes;
      const nativeColors=measured.length===1?[palette.nativeSpeed]:palette.nativeAxes;
      if(native)reference.forEach((y,i)=>drawTrace(rt,y,rawFirst,rawLast,true,toY,nativeColors[i],0));
      if(native && step>=2)reference.forEach((y,i)=>nativeDots(rt,y,rawFirst,rawLast,toY,nativeColors[i]));
      measured.forEach((y,i)=>drawTrace(rec.t,y,first,last,false,toY,colors[i],shiftOf(i)));
      if(last-first<100) {
        measured.forEach((y,i)=>{
          const dy=shiftOf(i);
          g.fillStyle=colors[i];
          // A bridge supports a continuous filter line, never an observation dot.
          for(let j=first;j<=last;j++)if(s.observed[j] && Number.isFinite(y[j])){
            g.beginPath();g.arc(fx(j),toY(y[j]+dy),1.85,0,Math.PI*2);g.fill();
          }
        });
      }
      g.restore();
    }
    g.font=font;g.fillStyle=palette.label;
    for(let x=0;x<=gridN;x++){
      g.textAlign=x===0?'left':x===gridN?'right':'center';
      const t=t0+(t1-t0)*x/gridN;
      g.fillText(t.toFixed((t1-t0)<12?2:1)+(x===gridN?' s':''),left+width*x/gridN,h-10);
    }
  }
  function selectedSegment() {
    return rec.segments.find(s=> rec.t[index]+1e-6>=s.start && rec.t[index]<s.end-1e-6) || rec.segments.at(-1);
  }
  function display() {
    if(!rec)return;
    const frac=(index-first)/(last-first);
    if(analysis)analysis.display(index,frac);
    else for(const c of cards) {
      if(!c.width) continue;
      const s=rec.sensors[c.slot][band];
      const status = statusAt(s,index);
      if(c.currentStatus!==status) {
        c.status.textContent=statuses[status];
        c.status.className='status '+statusStyles[status];
        c.status.title=statusTitles[status];
        c.currentStatus=status;
      }
      c.cursor.style.transform='translateX('+(c.left+frac*c.width)+'px)';
      for(const field of c.fields) {
        const accShift=field.key==='acc'?-yBiasFor(c.slot):0;
        field.values.forEach((value,k)=>{
          const rawVal=s[field.key][k][index];
          const n=Number.isFinite(rawVal)?rawVal+(k===1?accShift:0):rawVal;
          const digits=field.key==='pos' || field.key==='speed'?3:2;
          const text=(field.values.length===1?'':'XYZ'[k]+' ')+(Number.isFinite(n)?n.toFixed(digits):'\u2013');
          if(value.textContent!==text)value.textContent=text;
        });
      }
    }
    marker.style.left=bound(index/end*100,.09,99.91)+'%';
    slider.value=index;
    slider.setAttribute('aria-valuetext',formatT(rec.t[index]));
    $('#timestamp').textContent=formatT(rec.t[index]);
    $('#phase').textContent=selectedSegment().label;
    if(loaded) window.skeleton?.seek(rec.t[index],rec.t[first],rec.t[last]);
  }
  function seek(i) {
    index=bound(Math.round(i),first,last);
    if(drawFrame===null) drawFrame=requestAnimationFrame(()=>{drawFrame=null;display()});
  }
  function highlight(a,b) {
    const area = $('#highlight');
    area.hidden=a===0&&b===end;
    area.style.left=100*a/end+'%'; area.style.width=100*(b-a)/end+'%';
    $('#interval').textContent=rec.t[a].toFixed(2)+' \u2013 '+formatT(rec.t[b]);
  }
  function setRange(a,b,i) {
    pause();
    a=bound(a,0,end-1);b=bound(b,a+1,end);
    first=a;last=b;index=bound(i??index,a,b);
    slider.min=first;slider.max=last;
    highlight(first,last);
    $$('#presets button').forEach(button=>{
      const selected=first===+button.dataset.first && last===+button.dataset.last;
      button.classList.toggle('active',selected);
      button.setAttribute('aria-pressed',String(selected));
    });
    repaintAll();
  }
  function preset(text,a,b,note='') {
    const button=el('button','',$('#presets'),text);
    button.dataset.first=a;button.dataset.last=b;
    button.onclick=()=>setRange(a,b,a===0&&b===end?index:a);
    button.title=rec.t[a].toFixed(2)+' \u2013 '+formatT(rec.t[b])+note;
  }
  function makeTimeline() {
    const strip=$('#segments'); strip.replaceChildren();
    $('#presets').replaceChildren();
    preset(rec.sourceStart==null?'Full recording':'Full clip',0,end);
    const counts={};
    rec.segments.forEach(s=>counts[s.label]=(counts[s.label]||0)+1);
    const seen={};
    rec.segments.forEach(s=>{
      const node=el('div','segment',strip);
      const a=atIndex(s.start),b=atIndex(s.end);
      node.style.width=(b-a)/end*100+'%';
      node.dataset.label=s.label;
      node.style.backgroundColor=palette.movement(s.label);
      seen[s.label]=(seen[s.label]||0)+1;
      const base=rec.id==='042708'?s.label.replace('Turn ','Walk '):s.label;
      const text=base+(counts[s.label]>1&&s.label!=='Stand'?' '+seen[s.label]:'');
      const note=rec.id==='060210' && s.label==='Bend' && seen.Bend===2?
        ' \xb7 Follow-up reaches after a partial rise, within the same squat sequence.':'';
      node.title=text+'  \xb7  '+rec.t[a].toFixed(2)+' \u2013 '+formatT(rec.t[b])+note+'  \xb7  Drag to zoom';
      el('span','',node,text);
      if(['Bend','Walk','Turn CW','Turn CCW','Arms','Hip circles'].includes(s.label))preset(text,a,b,note);
    });
  }
  function pause() {
    playback=false;cancelAnimationFrame(playFrame);
    $('#play').classList.remove('playing');$('#playText').textContent='Play';
  }
  function toggle() {
    if(!loaded)return;
    if(playback){pause();return}
    if(index>=last)index=first;
    startedAt=performance.now(); origin=index;playback=true;
    $('#play').classList.add('playing');$('#playText').textContent='Pause';
    const tick=now=>{
      if(!playback)return;
      index=bound(origin+Math.round((now-startedAt)/10),first,last);
      display();
      if(index===last)pause();
      else playFrame=requestAnimationFrame(tick);
    };
    playFrame=requestAnimationFrame(tick);
  }
  interact($('#overview'),null);
  interact(movement.control.plot,movement.control);
  interact(evidence.control.plot,evidence.control);
  for(const c of offsets.controls)interact(c.plot,c);
  slider.oninput = () => { pause();seek(+slider.value); };
  $('#play').onclick=toggle;
  window.addEventListener('keydown',e=>{
    if(!loaded||e.ctrlKey||e.altKey||e.metaKey||e.target.matches('select,textarea,input[type=checkbox],[role=tab],#skeleton button'))return;
    if(e.code==='Space' && !e.repeat) {e.preventDefault();toggle();}
    if(['ArrowRight','ArrowLeft'].includes(e.key)) {
      pause();e.preventDefault();seek(index+(e.key==='ArrowRight'?1:-1)*(e.shiftKey?10:1));
    }
    if(e.key==='Escape')setRange(0,end,index);
  });
  let copyTimer;
  $('#copy').onclick=async () => {
    if(!rec)return;
    const detail=analysis?analysis.summary(index):visibleSensors().map(slot=>channels[slot]+' ('+statuses[statusAt(rec.sensors[slot][band],index)]+')').join(', ');
    const view=analysis===knee?'Knee analysis':analysis===accelBias?'Accel bias histograms':analysis===offsets?'Offsets \xb7 R8 Pass 1':analysis===evidence?'Used samples \xb7 '+$('#evidenceVersion').textContent:
      analysis===movement?'Movement \xb7 R5':bandNames[band]+' \xb7 accel bias '+(compensateBias?'compensated':'uncompensated');
    const interval=start=>formatT(start+rec.t[first])+' \u2013 '+formatT(start+rec.t[last]);
    const timing=rec.sourceStart==null?interval(0)+'\n'+formatT(rec.t[index]):
      'Clip '+interval(0)+' \xb7 cursor '+formatT(rec.t[index])+'\nSource '+interval(rec.sourceStart)+' \xb7 cursor '+formatT(rec.sourceStart+rec.t[index]);
    const text='SHARK Microscope \xb7 '+rec.recording+'\n'+view+' \xb7 '+timing+' \xb7 '+selectedSegment().label+'\n'+detail;
    let ok=false;
    try { await navigator.clipboard.writeText(text);ok=true; }
    catch {
      const area=el('textarea','',document.body);
      area.style.position='fixed'; area.value=text; area.select();
      ok=document.execCommand('copy'); area.remove();
    }
    const b=$('#copy');
    b.querySelector('span').textContent=ok?'Copied':'Copy failed';
    b.classList.toggle('active',ok);
    clearTimeout(copyTimer);copyTimer=setTimeout(()=>{b.querySelector('span').textContent='Copy to agent';b.classList.remove('active')},1400);
  };
  async function load(id) {
    if(id===rec?.id&&loaded)return;
    const seq=++order;
    pause();drag=null;
    loaded=false;
    const busy=$('#loading');
    busy.hidden=false;busy.textContent='Opening recording\u2026';
    active('#recordings','id',id);
    const option = Array.from(otherSetups.options).find(o => o.value === id);
    otherSetups.value = option ? id : '';
    otherSetups.classList.toggle('picked', Boolean(option));
    try {
      if(option && !option.dataset.cached) busy.textContent='Calculating Setup ' + id + ' with unified_proportions_and_mounting...';
      await window.prepareRecording(id);
      if(seq!==order)return;
      if(option) markCached(option);
      const [data]=await Promise.all([window.loadSignals(id),window.skeleton.load(id)]);
      if(seq!==order)return;
      rec=data;
      hover='';
      showRecordedSensors();
      movement.bind(rec);
      evidence.bind(rec);
      offsets.bind(rec);
      knee.bind(rec);
      accelBias.bind(rec);
      first=0;last=end=rec.t.length-1;index=0;
      makeTimeline();setRange(0,end,0);
      v.scrollTop=0;createCharts();
      loaded=true;busy.hidden=true;
      document.title='SHARK Microscope \xb7 '+id;
      window.skeleton.refresh();
      display();
    } catch (e) {
      if(seq!==order)return;
      busy.textContent='Could not open '+id+'. '+e.message;
      const retry=el('button','',busy,'Retry');
      retry.onclick=()=>load(id);
      console.error(e);
    }
  }
  const otherSetups=$('#otherSetups');
  function markCached(option) {
    option.dataset.cached='true';
    option.textContent=option.dataset.label+' (cached)';
  }
  window.sharkLibrary.then(entries=>{
    for(const entry of entries) {
      if(entry.default || entry.mode!=='setup') continue;
      const date=new Date(entry.date+'T00:00:00').toLocaleDateString('en-GB',{month:'short',day:'numeric'});
      const label=date+' '+entry.id;
      const option=new Option(label,entry.id);
      option.dataset.label=label;
      if(entry.cached)markCached(option);
      otherSetups.add(option);
    }
    $('#extraLibrary').hidden=otherSetups.options.length===1;
  });
  otherSetups.onchange=()=>{if(otherSetups.value) load(otherSetups.value)};
  $$('#recordings button').forEach(b=>b.onclick=()=>load(b.dataset.id));
  showTab($('#motionTab'));
  load('042358');
})();
