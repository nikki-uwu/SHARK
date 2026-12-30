/* Display-only knee comparison from the last R8 Pass 1 of the final solve.
   All displayed vectors are in the selected ankle's Y-up navigation frame. */
window.createOffsetsView = function (repaint,focusSensor) {
  'use strict';
  const $=s=>document.querySelector(s);
  const panel=$('#offsets'), tools=$('#offsetsTools'), legend=$('#offsetsLegend');
  const cache=new Map();
  let rec=null, data=null, side='L', axis=1, seq=0, pending=false, compensateBias=true;
  let srcCacheKey='', srcCache=null;
  const sides={L:'Left knee',R:'Right knee'};
  const axes=['X','Y','Z'];
  const keys={
    native:['Native','native',3.3], grid:['100 Hz','grid',2.3],
    body:['Body \xb7 3.5 Hz','measured',2.2], anklePred:['Prediction','predicted',1.45],
    kneeLowerAnkle:['From ankle','measured',2.25], kneeUpperAnkle:['From upper leg','predicted',1.5],
    residual:['Body \u2212 prediction','difference',1.75]
  };
  function add(host,tag,cls,label) {
    const n=document.createElement(tag);
    if(cls)n.className=cls;
    if(label!==undefined)n.textContent=label;
    host.append(n);return n;
  }
  function options(title,items,init,change) {
    add(tools,'h2','',title);
    const group=add(tools,'div','of-choices');
    group.setAttribute('role','group');group.setAttribute('aria-label',title);
    const mark=n=>{
      for(const b of group.children) {
        b.classList.toggle('active',b===n);b.setAttribute('aria-pressed',String(b===n));
      }
    };
    for(const [key,text] of Object.entries(items)) {
      const b=add(group,'button','',text);b.type='button';
      b.onclick=()=>{mark(b);change(key)};
    }
    mark(group.children[init]);return group;
  }
  options('Knee',sides,0,k=>{side=k;refreshSide();repaint()});
  options('Component',axes,axis,k=>{axis=Number(k);repaint()}).classList.add('of-component');
  add(tools,'p','','Ankle frame \xb7 Y up').title='All plots use the horizontal axes of the selected ankle recording. Y is vertical.';
  add(tools,'p','','Acceleration \xb7 m/s\xb2');
  const fits=add(tools,'div','of-fits');
  add(fits,'h2','','Fitted distances to knee');
  fits.title='Lengths of the fitted sensor-to-knee vectors in Pass 1.';
  const distances=['Upper leg','Ankle'].map(name=>add(add(fits,'p','',name),'output','','\u2014'));
  const joint=add(legend,'b','');
  add(legend,'span','','R8 \xb7 Pass 1');
  const metric=add(legend,'span');
  add(metric,'i','of-blue');metric.append('1 cm sensitivity');
  metric.title='RMS change in predicted 3D acceleration when each of the six sensor-to-knee offset components is changed separately by 1 cm. Heading and drift stay fixed.';
  for(const [title,cls] of [['Zero weight','of-zero'],['Excluded','of-out']]) {
    const chip=add(legend,'span');add(chip,'i',cls);chip.append(title);
  }
  add(legend,'span','guide','Drag to zoom \xb7 Double-click to reset');
  const state=add(panel,'div','empty','Loading knee fit\u2026');
  state.setAttribute('role','status');
  const stack=add(panel,'div','of-stack');stack.hidden=true;
  const controls=[];
  function lane(title,fields) {
    const card=add(stack,'section','of-card');
    const header=add(card,'div','of-heading');
    const label=add(header,'h3','',title);
    if(fields.length)add(label,'small','','m/s\xb2');
    const values={};
    if(fields.length) {
      const labels=add(header,'div','of-keys');
      for(const key of fields) {
        const [label,color,thickness]=keys[key];
        const node=add(labels,'span','of-key',label);
        node.style.color='var(--of-'+color+')';
        node.style.setProperty('--stroke',thickness+'px');
        values[key]=add(node,'output','','\u2014');
      }
    }
    const plot=add(card,'div','plot');
    const canvas=add(plot,'canvas','trace');
    canvas.setAttribute('role','img');canvas.setAttribute('aria-label',title+' in m/s\xb2');
    const selection=add(plot,'div','selection');selection.hidden=true;
    const cursor=add(plot,'div','of-cursor');
    const c={card,header,plot,canvas,selection,cursor,values,fields,left:47,width:0,slot:'L_SH'};
    controls.push(c);return c;
  }
  const blue=lane('Predicted acceleration change for a 1 cm offset change',[]);
  blue.card.classList.add('of-sensitivity');
  blue.header.querySelector('h3').title=metric.title;
  const effect=add(blue.header,'output'),reason=add(blue.header,'span','of-state');
  const at=add(blue.header,'time','of-at'),mark=add(blue.cursor,'i');
  const ankle=lane('Ankle \xb7 measured and predicted',['native','grid','body','anklePred']);
  ankle.values.native.parentNode.title='The closest actual packet within 5 ms of the cursor. Dots show arrival times when zoomed.';
  ankle.values.grid.parentNode.title='Synchronized 100 Hz samples before the body filter.';
  ankle.values.body.parentNode.title='R8 fits the 3.5 Hz filtered acceleration on the 100 Hz grid.';
  ankle.values.anklePred.parentNode.title='From upper-leg acceleration and both tracker rotations, using the fitted distances and directions.';
  lane('Knee \xb7 two estimates',['kneeLowerAnkle','kneeUpperAnkle']);
  const difference=lane('Ankle \xb7 difference',['residual']);
  function refreshSide() {
    joint.textContent=sides[side];
    for(const c of controls)c.slot=side+'_SH';
    for(const [i,name] of ['upperLever_m','lowerLever_m'].entries()){
      const v=data?.[side][name];
      distances[i].textContent=v?(100*Math.hypot(...v)).toFixed(1)+' cm':'\u2014';
    }
    if(rec&&!panel.hidden)focusSensor(side+'_SH');
  }
  refreshSide();
  function decode(encoded,Type,n) {
    const bytes=Uint8Array.fromBase64?Uint8Array.fromBase64(encoded):Uint8Array.from(atob(encoded),ch=>ch.charCodeAt(0));
    const a=new Type(bytes.buffer);
    if(a.length!==n)throw Error('Knee trace length mismatch.');
    return a;
  }
  function read(id) {
    if(cache.has(id))return cache.get(id);
    const task=new Promise((resolve,reject)=>{
      const script=document.createElement('script');
      script.src=window.sharkAsset(id,'data/'+id+'.offsets.js');
      script.onload=()=>{
        script.remove();
        try {
          const packet=window.SHARK_OFFSETS?.[id];
          if(!packet)throw Error('Missing knee data for '+id+'.');
          for(const k of ['L','R']) {
            const row=packet[k];
            row.w=decode(row.w,Float32Array,packet.n);
            row.sensitivity=decode(row.sensitivity,Float32Array,packet.n);
            row.why=decode(row.why,Uint8Array,packet.n);
            for(const name of ['anklePred','residual','kneeUpperAnkle','kneeLowerAnkle'])
              row[name]=row[name].map(s=>decode(s,Float32Array,packet.n));
          }
          resolve(packet);
        } catch(e){reject(e)}
      };
      script.onerror=()=>{script.remove();reject(Error('Cannot read data/'+id+'.offsets.js.'))};
      document.head.appendChild(script);
    }).catch(e=>{cache.delete(id);throw e});
    cache.set(id,task);
    return task;
  }
  function bind(record) {
    seq++;rec=record;data=null;pending=false;srcCacheKey='';srcCache=null;
    for(const c of controls){c.width=0;c.selection.hidden=true}
    state.hidden=false;state.textContent='Loading knee fit\u2026';stack.hidden=true;
    refreshSide();
    if(!panel.hidden)open();
  }
  function setCompensateBias(on) {
    const next=Boolean(on);
    if(next===compensateBias)return;
    compensateBias=next;
    srcCacheKey='';srcCache=null;
  }
  function biasFor(slot) {
    if(data) {
      const p=data[side];
      if(slot===side+'_SH' && Number.isFinite(p?.lowerYBias_mps2))return p.lowerYBias_mps2;
      if(slot===side+'_TH' && Number.isFinite(p?.upperYBias_mps2))return p.upperYBias_mps2;
    }
    const v=rec?window.SHARK_ACCEL_BIAS?.[rec.id]?.[slot]?.applied_y:0;
    return Number.isFinite(v)?v:0;
  }
  function shiftCopy(arr,delta) {
    if(!delta)return arr;
    const out=new Float32Array(arr.length);
    for(let i=0;i<arr.length;i++)out[i]=arr[i]+delta;
    return out;
  }
  async function open() {
    if(!rec)return;
    refreshSide();
    if(data||pending)return;
    const tag=++seq;pending=true;
    try {
      const packet=await read(rec.id);
      if(tag!==seq)return;
      if(packet.n!==rec.t.length || !(packet.dt>0) ||
         rec.t.some((t,i)=>Math.abs(t-(packet.t0+packet.dt*i))>.00001))
        throw Error('Knee fit and recording clocks differ.');
      data=packet;state.hidden=true;stack.hidden=false;
      legend.title='unified_proportions_and_mounting \xb7 '+data.source_id;
      refreshSide();repaint();
    } catch(e){
      if(tag===seq)state.textContent='Could not open this knee fit. '+e.message;
    } finally {if(tag===seq)pending=false}
  }
  function source() {
    const key=rec.id+'|'+side+'|'+axis+'|'+(compensateBias?1:0)+'|'+(data?1:0);
    if(key===srcCacheKey&&srcCache)return srcCache;
    const a=rec.sensors[side+'_SH'],p=data[side];
    const isY=axis===1;
    const bySh=isY?biasFor(side+'_SH'):0;
    const byTh=isY?biasFor(side+'_TH'):0;
    // signals/ stores uncompensated 100 Hz and 3.5 Hz traces; export_evidence_offsets.py
    // exports Y-bias-compensated anklePred, knee estimates, and residual.
    const gridShift=compensateBias?-bySh:0;
    const predShift=compensateBias?0:bySh;
    const thShift=compensateBias?0:byTh;
    srcCacheKey=key;
    srcCache={
      ta:a.native.ta,
      native:a.native.acc[axis],
      grid:shiftCopy(a.geom.acc[axis],gridShift),
      body:shiftCopy(a.body.acc[axis],gridShift),
      anklePred:shiftCopy(p.anklePred[axis],thShift),
      residual:shiftCopy(p.residual[axis],predShift-thShift),
      kneeUpperAnkle:shiftCopy(p.kneeUpperAnkle[axis],thShift),
      kneeLowerAnkle:shiftCopy(p.kneeLowerAnkle[axis],predShift)
    };
    return srcCache;
  }
  function lowerBound(times,t) {
    let a=0,b=times.length;
    while(a<b) {
      const m=(a+b)>>>1;
      if(times[m]<t)a=m+1;else b=m;
    }
    return a;
  }
  function nearest(times,t) {
    const i=lowerBound(times,t);
    const k=i===times.length || (i>0&&t-times[i-1]<times[i]-t)?i-1:i;
    return k>=0&&Math.abs(times[k]-t)<=.005000001?k:-1;
  }
  function drawLine(g,t,arr,start,stop,toX,toY,key,color,spacing) {
    const native=key==='native';
    g.lineWidth=keys[key][2];g.strokeStyle=color;g.lineJoin='round';
    g.globalAlpha=native ? .82 : 1;
    g.beginPath();
    let prev=NaN;
    for(let i=start;i<=stop;i++) {
      if(!Number.isFinite(arr[i])){prev=NaN;continue}
      const x=toX(t[i]),y=toY(arr[i]);
      if(!Number.isFinite(prev)||native&&t[i]-prev>.045)g.moveTo(x,y);
      else g.lineTo(x,y);
      prev=t[i];
    }
    g.stroke();g.globalAlpha=1;
    if(native&&spacing>=2) {
      g.fillStyle=color;
      const r=Math.min(2.8,1.85+spacing*.1);
      g.beginPath();
      for(let i=start;i<=stop;i++) {
        if(!Number.isFinite(arr[i]))continue;
        const x=toX(t[i]),y=toY(arr[i]);
        g.moveTo(x+r,y);g.arc(x,y,r,0,Math.PI*2);
      }
      g.fill();
    }
  }
  // Match gpt_knee_transfer_20261228/plot.py. This scalar already describes
  // all three axes and does not change with the X/Y/Z component below.
  function drawSensitivity(g,first,last,sx,top,bottom,color) {
    const {sensitivity,why}=data[side],toY=blue.toY;
    for(let i=first;i<=last;) {
      const code=why[i],start=i++;
      if(!code)continue;
      while(i<=last&&why[i]===code)i++;
      const x=Math.max(blue.left,sx(start-.5)),end=Math.min(blue.left+blue.width,sx(i-.5));
      g.fillStyle=color(code<32?'heat-out':'heat-zero');
      g.globalAlpha=.24;g.fillRect(x,top,Math.max(1,end-x),bottom-top);
      g.globalAlpha=.95;g.fillRect(x,bottom-1,Math.max(1,end-x),3);
    }
    const ink=color('of-blue');
    g.lineWidth=1.6;g.strokeStyle=ink;g.fillStyle=ink;g.lineJoin='round';
    for(let i=first;i<=last;) {
      if(!Number.isFinite(sensitivity[i])){i++;continue}
      const begin=i;
      g.beginPath();g.moveTo(sx(i),toY(sensitivity[i]));i++;
      while(i<=last&&Number.isFinite(sensitivity[i])) {
        g.lineTo(sx(i),toY(sensitivity[i]));i++;
      }
      g.globalAlpha=1;
      if(i-begin===1) {
        g.beginPath();g.arc(sx(begin),toY(sensitivity[begin]),2,0,Math.PI*2);g.fill();
      }else{
        g.stroke();g.lineTo(sx(i-1),bottom);g.lineTo(sx(begin),bottom);g.closePath();
        g.globalAlpha=.27;g.fill();
      }
    }
    g.globalAlpha=1;
  }
  function draw(first,last,palette) {
    if(!data||panel.hidden||last<=first)return;
    const css=getComputedStyle(panel);
    const color=s=>css.getPropertyValue('--'+s).trim();
    const traces=source(),t=rec.t,t0=t[first],t1=t[last],ta=traces.ta,ratio=window.devicePixelRatio||1;
    const loNative=Math.max(0,lowerBound(ta,t0)-1),hiNative=Math.min(ta.length-1,lowerBound(ta,t1));
    for(const c of controls) {
      const width=c.plot.clientWidth,height=c.plot.clientHeight;
      if(width<70 || height<12)continue;
      c.width=width-c.left-13;
      const right=c.left+c.width, step=c.width/(last-first);
      const sx=i=>c.left+(i-first)*step, toX=t=>c.left+c.width*(t-t0)/(t1-t0);
      c.canvas.width=Math.round(width*ratio);c.canvas.height=Math.round(height*ratio);
      const g=c.canvas.getContext('2d');
      g.setTransform(ratio,0,0,ratio,0,0);
      const isBlue=c===blue;
      const top=9,bottom=height-(c===difference?23:9);
      let min=0,max=0;
      if(isBlue) {
        const a=data[side].sensitivity;
        for(let i=first;i<=last;i++)if(a[i]>max&&Number.isFinite(a[i]))max=a[i];
      }
      for(const field of c.fields) {
        const src=traces[field], native=field==='native';
        const start=native?loNative:first,stop=native?hiNative:last;
        for(let i=start;i<=stop;i++) {
          const v=src[i];
          if(!Number.isFinite(v))continue;
          if(v<min)min=v;
          if(v>max)max=v;
        }
      }
      const extent=Math.max(.01,Math.abs(min),Math.abs(max));
      const bound=isBlue?Math.max(.0001,max*1.1):extent*1.05;
      const toY=isBlue?y=>bottom-(bottom-top)*y/bound:y=>top+(bottom-top)*(.5-y/(2*bound));
      if(isBlue)c.toY=toY;
      const ticks=Math.max(2,Math.min(12,Math.floor(c.width/84)));
      g.font='11px "Segoe UI",sans-serif';g.textBaseline='middle';
      for(let j=0;j<=ticks;j++) {
        const x=c.left+c.width*j/ticks;
        g.fillStyle=palette.grid;g.fillRect(Math.round(x),top,1,bottom-top);
        if(c===difference) {
          g.fillStyle=palette.label;g.textAlign=j===0?'left':j===ticks?'right':'center';
          const sec=t0+(t1-t0)*j/ticks;
          g.fillText(sec.toFixed(t1-t0<12?2:1)+(j===ticks?' s':''),x,height-10);
        }
      }
      const count=isBlue?(bottom-top>=65?3:2):(bottom-top>=88?2:1);
      g.textAlign='right';
      for(let j=isBlue?0:-count;j<=count;j++) {
        const v=bound*j/count,y=toY(v);
        g.fillStyle=j?palette.grid:palette.label;
        g.globalAlpha=j?1:.6;
        g.fillRect(c.left,Math.round(y),c.width,1);g.globalAlpha=1;
        g.fillStyle=palette.label;
        g.fillText(j?isBlue?String(+v.toPrecision(2)):v.toFixed(bound>=10?1:bound>=1?2:3):'0',c.left-6,y);
      }
      g.save();g.beginPath();g.rect(c.left,top-3,right-c.left,bottom-top+6);g.clip();
      if(isBlue)drawSensitivity(g,first,last,sx,top,bottom,color);
      for(const field of c.fields) {
        const native=field==='native';
        drawLine(g,native?ta:t,traces[field],native?loNative:first,native?hiNative:last,
          toX,toY,field,color('of-'+keys[field][1]),step);
      }
      g.restore();
    }
  }
  const format=x=>Number.isFinite(x)?x.toFixed(3):'\u2014';
  const exact=x=>Number.isFinite(x)?String(+x.toPrecision(8)):'\u2014';
  function why(i) {
    const code=data[side].why[i];
    return code?data.reasons[code]:'Used \xb7 both trackers valid for joint acceleration';
  }
  function display(i,frac) {
    if(!data||!blue.width||!blue.toY)return;
    const row=data[side], code=row.why[i], trace=source();
    blue.card.dataset.use=!code?'on':code<32?'excluded':'zero';
    at.textContent=rec.t[i].toFixed(2)+' s';
    const v=row.sensitivity[i],valid=Number.isFinite(v);
    effect.textContent=(valid?String(+v.toPrecision(4)):'\u2014')+' m/s\xb2';
    effect.title=blue.plot.title=metric.title+' Fit weight \xb7 '+exact(row.w[i]);
    reason.textContent=code?why(i):'Used';
    reason.title=why(i)+' \xb7 Fit weight '+exact(row.w[i]);
    mark.hidden=!valid;
    if(valid)mark.style.top=(blue.toY(v)-4)+'px';
    const j=nearest(trace.ta,rec.t[i]);
    for(const c of controls) {
      c.cursor.style.transform='translateX('+(c.left+frac*c.width-.5)+'px)';
      for(const field of c.fields) {
        const value=c.values[field], raw=field==='native', idx=raw?j:i;
        const text=format(trace[field][idx]);
        if(value.textContent!==text)value.textContent=text;
        if(raw)value.title=j<0?'No packet within 5 ms':'Native packet \xb7 '+trace.ta[j].toFixed(5)+' s';
      }
    }
  }
  function summary(i) {
    if(!data)return 'Knee fit unavailable.';
    const trace=source(), j=nearest(trace.ta,rec.t[i]);
    const lines=[
      sides[side]+' \xb7 R8 Pass 1 \xb7 '+axes[axis]+' in ankle axes \xb7 m/s\xb2 \xb7 accel bias '+(compensateBias?'compensated':'uncompensated')+' \xb7 '+data.source_id,
      'Y bias \xb7 upper leg '+exact(biasFor(side+'_TH'))+' \xb7 ankle '+exact(biasFor(side+'_SH'))+' m/s\xb2',
      '1 cm offset sensitivity \xb7 3D RMS '+exact(data[side].sensitivity[i])+' m/s\xb2',
      'Weight '+exact(data[side].w[i])+' \xb7 '+why(i),
      'Sensor to knee \xb7 upper leg '+distances[0].textContent+' \xb7 ankle '+distances[1].textContent
    ];
    for(const c of controls.slice(1))lines.push(c.fields.map(key=>
      keys[key][0]+' '+exact(trace[key][key==='native'?j:i])+
      (key==='native'&&j>=0?' at '+trace.ta[j].toFixed(5)+' s':'')).join(' \xb7 '));
    return lines.join('\n');
  }
  return {controls,bind,open,draw,display,summary,setCompensateBias,read,decode};
};
