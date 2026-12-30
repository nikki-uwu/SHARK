/* Offline evidence only. Keep the candidate's actual weights and exclusion reasons separate from R5 movement scores. */
window.createEvidenceView = function(repaint,focusSensor) {
  'use strict';
  const $=s=>document.querySelector(s);
  const panel=$('#evidence'), plot=$('#evMap .plot'), canvas=plot.querySelector('canvas');
  const map=$('#evMap'), labels=$('#evLabels'), nav=$('#evidenceGroups');
  const pointer=$('#evPointer'), cursor=$('#evCursor'), state=$('#evState'), chart=$('#evChart');
  const rowTypes={weight:'Weight',score:'Score',mask:'Eligibility'};
  const version=$('#evidenceVersion'), standTime=$('#evStandTime');
  const readout={time:$('#evTime'),name:$('#evName'),kind:$('#evKind'),value:$('#evValue'),reason:$('#evReason'),purpose:$('#evPurpose')};
  const control={plot,selection:plot.querySelector('.selection'),left:0,width:0,pick};
  const cache=new Map(), selections=new Map();
  const axis=25;
  let record=null,data=null,group=null,chosen='dynamics',selected=0,lastIndex=0,request=0,pending=false;
  let height=0,barHeight=0,rows=[],ramp=[];
  function unpack(s,Type,n) {
    const bytes=Uint8Array.fromBase64?Uint8Array.fromBase64(s):Uint8Array.from(atob(s),c=>c.charCodeAt(0));
    const a=new Type(bytes.buffer);
    if(a.length!==n)throw Error('Sample count does not match the recording.');
    return a;
  }
  function load(id) {
    if(cache.has(id))return cache.get(id);
    const task=new Promise((resolve,reject)=>{
      const script=document.createElement('script');
      script.src=window.sharkAsset(id,'data/'+id+'.evidence.js');
      script.onload=()=>{
        script.remove();
        try {
          const packet=window.SHARK_EVIDENCE?.[id];
          if(!packet?.groups?.length)throw Error('Missing evidence for '+id+'.');
          for(const g of packet.groups)for(const r of g.rows) {
            r.w=unpack(r.w,Float32Array,packet.n);
            r.why=unpack(r.why,Uint8Array,packet.n);
          }
          resolve(packet);
        } catch(e) {reject(e)}
      };
      script.onerror=()=>{script.remove(); reject(Error('Cannot read data/'+id+'.evidence.js.'))};
      document.head.appendChild(script);
    }).catch(e=>{cache.delete(id);throw e});
    cache.set(id,task);
    return task;
  }
  function bind(rec) {
    request++;
    record=rec; data=null; group=null; rows=[]; pending=false;
    nav.replaceChildren();labels.replaceChildren();
    control.width=0; control.selection.hidden=true;
    state.hidden=false;chart.hidden=true;$('#evidenceFront').hidden=true;
    state.textContent='Loading sample weights\u2026';
    standTime.textContent='Standing reference';
    if(!panel.hidden)open();
  }
  async function open() {
    if(!record || pending || data)return;
    const seq=++request;
    pending=true;
    try {
      const loaded=await load(record.id);
      if(seq!==request)return;
      if(loaded.n!==record.t.length || !(loaded.dt>0) ||
         record.t.some((t,i)=>Math.abs(t-(loaded.t0+i*loaded.dt))>.00001))
        throw Error('Recording and evidence clocks differ.');
      data=loaded;
      version.title=data.source+' \xb7 '+data.source_id;
      standTime.textContent='Stand \xb7 '+Number(data.stand.t0_s).toFixed(2)+' s';
      const front=data.front;
      if(front) {
        $('#evidenceFront').hidden=false;
        const bend=front.source==='corroborated_bend';
        $('#frontSource').textContent=(bend?'Forward bend':'Quiet gaze \xb7 weak')+
          (Number.isFinite(front.angle_deg)?' \xb7 '+front.angle_deg.toFixed(1)+'\xb0':'');
        $('#frontDetail').textContent=bend?'Chest and both upper legs agree on '+front.n_shared+' samples.':'No reliable shared bend. This is a starting estimate.';
      }
      for(const g of data.groups){
        const button=document.createElement('button');
        const parts=g.title.split(' \xb7 ');
        button.type='button';
        button.dataset.group=g.id;
        button.title=g.title;
        const stage=document.createElement('b'), title=document.createElement('span');
        stage.textContent=parts.length>1?parts[0]:'';
        title.textContent=g.id==='reference'?'Standing':parts.length>1?parts[1]:g.title;
        button.append(stage,title);
        button.onclick=()=>choose(g);
        nav.append(button);
      }
      choose(data.groups.find(g=>g.id===chosen)||data.groups[0]);
      state.hidden=true;chart.hidden=false;
      repaint();
    } catch(e) {
      if(seq!==request)return;
      data=null;state.textContent='Could not load sample weights. '+e.message;
    } finally {if(seq===request)pending=false}
  }
  function choose(g) {
    group=g;chosen=g.id;
    selected=Math.min(g.rows.length-1,selections.get(chosen)||0);
    for(const button of nav.children) {
      const match=button.dataset.group===chosen;
      button.classList.toggle('active',match);
      button.setAttribute('aria-pressed',String(match));
    }
    $('#evGroup').textContent=g.title;
    canvas.setAttribute('aria-label',g.title+' over time. Focus a row for sample details.');
    map.style.setProperty('--ev-rows',g.rows.length);
    labels.replaceChildren();cursor.replaceChildren();
    rows=g.rows.map((r,j)=>{
      const button=document.createElement('button'), title=document.createElement('b'), value=document.createElement('output');
      button.type='button';title.textContent=r.title;
      button.title=r.purpose;
      button.append(title,value);
      button.setAttribute('aria-pressed',String(j===selected));
      button.onclick=button.onpointerenter=()=>select(j);
      labels.append(button);
      const dot=document.createElement('i');cursor.append(dot);
      return {r,button,value,dot};
    });
    $('#evScroll').scrollTop=0;control.width=0;
    repaint();
  }
  function select(j) {
    if(!rows[j])return;
    if(rows[j].r.slot)focusSensor(rows[j].r.slot);
    if(j===selected)return;
    rows[selected]?.button.setAttribute('aria-pressed','false');
    selected=j;selections.set(chosen,j);
    rows[selected].button.setAttribute('aria-pressed','true');
    detail(lastIndex);
  }
  function pick(e) {
    if(!height||!group)return;
    const y=e.clientY-plot.getBoundingClientRect().top;
    select(Math.floor(y*rows.length/height));
  }
  const time=i=>record.t[i].toFixed(2)+' s';
  const kind=r=>r.units==='selected'?'Selected':r.units==='share'?'Share':r.units==='precision'?'Precision':rowTypes[r.kind] || 'Weight';
  function status(code) {return code===0?'on':code===1?'skip':code<32?'out':'zero'}
  const full=(r,i)=>r.why[i]===1 || !Number.isFinite(r.w[i])?'\u2014':String(+r.w[i].toPrecision(8));
  function compact(r,i) {
    const x=r.w[i];
    if(r.why[i]===1||!Number.isFinite(x))return '\u2014';
    if(r.kind==='mask')return x>0?'Yes':'No';
    if(!x)return '0';
    if(x<.001||x>=1000)return x.toExponential(1);
    return String(+x.toPrecision(3));
  }
  function reason(r,i) {
    const code=r.why[i];
    if(code===0) {
      if(r.id==='front_gaze'&&data.front?.source==='corroborated_bend')return 'Alternate direction only. The bend supplied the initial front.';
      if(r.id==='stand_tick')return 'This instant supplies the standing reference.';
      if(r.id==='front_bend')return 'This sample contributes to the initial body front.';
      if(r.kind==='mask')return 'Eligible at this instant. No weight is implied.';
      if(r.kind==='score')return 'Positive score at this instant.';
      if(r.id.startsWith('pose_'))return 'Eligible after pose balancing. Each later fit applies its own checks.';
      if(r.id.startsWith('yaw_'))return 'Contributes to this pair\u2019s heading comparison.';
      if(/^(dyn|fit|arm|offset)_/.test(r.id))return 'Used \xb7 average across the residual components after outlier weighting.';
      return 'Positive input to this fit.';
    }
    return data.reasons[code]||'Not evaluated at this tick.';
  }
  function detail(i) {
    if(!rows[selected]||!control.width)return;
    const {r}=rows[selected], code=r.why[i];
    pointer.style.top=((selected+.5)*height/rows.length-barHeight/2)+'px';
    readout.time.textContent=time(i);readout.name.textContent=r.title;
    readout.kind.textContent=kind(r)+(r.hz?' \xb7 '+r.hz+' Hz':'');
    readout.value.textContent=r.kind==='mask'?compact(r,i):full(r,i);
    readout.value.dataset.state=status(code);
    readout.reason.textContent=reason(r,i);
    readout.purpose.textContent=r.purpose;
  }
  function display(i,frac) {
    lastIndex=i;
    if(!group||!control.width)return;
    cursor.style.transform='translateX('+(control.left+control.width*frac-1)+'px)';
    for(const {r,value,dot} of rows) {
      const v=compact(r,i),state=status(r.why[i]);
      dot.style.backgroundColor=state==='on'?ramp[Math.min(256,Math.round(256*r.w[i]/(r.max||1)))]:state==='skip'?'var(--heat-skip)':state==='zero'?'var(--heat-zero)':'var(--heat-out)';
      if(value.textContent!==v)value.textContent=v;
      if(value.dataset.state!==state)value.dataset.state=state;
    }
    detail(i);
  }
  function summary(i) {
    if(!group)return 'Sample evidence is unavailable.';
    const describe=r=>r.title+' \xb7 '+kind(r)+' '+full(r,i)+' \xb7 '+reason(r,i);
    return group.title+' \xb7 '+version.title+'\nSelected: '+describe(rows[selected].r)+'\n'+
      rows[selected].r.purpose+'\n'+rows.filter((r,j)=>j!==selected).map(({r})=>describe(r)).join('\n')+
      '\n'+standTime.textContent+' \xb7 Initial front '+$('#frontSource').textContent+' '+$('#frontDetail').textContent;
  }
  function draw(first,last,palette) {
    if(!group || plot.clientWidth<32 || plot.clientHeight<=axis)return;
    const w=plot.clientWidth,h=plot.clientHeight, dpr=window.devicePixelRatio || 1;
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    const g=canvas.getContext('2d');
    g.setTransform(dpr,0,0,dpr,0,0);
    const styles=getComputedStyle(panel);
    const css=k=>styles.getPropertyValue('--heat-'+k).trim();
    const stops=['low','mid','high'].map(k=>css(k).slice(1).match(/../g).map(s=>parseInt(s,16)));
    ramp=Array.from({length:257},(_,i)=>{
      const segment=i<128?0:1, t=i/128-segment;
      return 'rgb('+stops[segment].map((c,k)=>Math.round(c+(stops[segment+1][k]-c)*t)).join(',')+')';
    });
    const skip=css('skip'),out=css('out'),zero=css('zero');
    const left=8,width=w-2*left,span=last-first;
    control.left=left;control.width=width;
    height=h-axis;
    const dy=height/rows.length;
    barHeight=Math.min(88,Math.round(dy*.74));
    pointer.style.left=left+'px';pointer.style.width=width+'px';
    pointer.style.height=barHeight+'px';
    $('#evScope').textContent=span>width?'Peak per pixel \xb7 Zoom for individual samples':'One tick every 10 ms';
    const sx=i=>left+width*(i-first)/span;
    // At overview, keep the strongest sample in each pixel and mark any
    // excluded or zero ticks below it. Never average across an unsampled tick.
    const bins=[];
    for(let i=first;i<=last;) {
      const col=Math.round(sx(i)),start=i++;
      while(i<=last&&Math.round(sx(i))===col)i++;
      const x=span>width?col:Math.max(left,Math.round(sx(start-.5)));
      const end=span>width?col+1:Math.min(left+width,Math.round(sx(i-.5)));
      bins.push({start,i,x,size:end-x});
    }
    const ticks=Math.max(2,Math.min(12,Math.floor(width/85)));
    g.font='11px "Segoe UI",sans-serif';
    g.textBaseline='middle';
    g.fillStyle=palette.label;
    for(let n=0;n<=ticks;n++) {
      const x=left+n*width/ticks;
      const t=record.t[first]+n/ticks*(record.t[last]-record.t[first]);
      g.fillStyle=palette.grid;g.fillRect(Math.round(x),0,1,height);
      g.fillStyle=palette.label;g.textAlign=n===0?'left':n===ticks?'right':'center';
      g.fillText(t.toFixed(span<1200?2:1)+(n===ticks?' s':''),x,height+axis/2);
    }
    rows.forEach(({r,dot},j)=>{
      dot.style.top=(j+.5)*dy+'px';
      const top=Math.round((j+.5)*dy-barHeight/2);
      const peak=r.max>0?r.max:1;
      const isAlternate=r.id==='front_gaze'&&data.front?.source==='corroborated_bend';
      for(const b of bins) {
        let v=0,bad=false,off=false;
        for(let k=b.start;k<b.i;k++){
          const why=r.why[k];
          if(why===0) v=Math.max(v,r.w[k]);
          else if(why>=32)off=true;
          else if(why>1)bad=true;
        }
        g.fillStyle=v>0?ramp[Math.min(256,Math.round(256*v/peak))]:bad?out:off?zero:skip;
        g.fillRect(b.x,top,b.size,barHeight);
        if(v>0&&(bad||off)){
          g.fillStyle=bad?out:zero;
          g.fillRect(b.x,top+barHeight-3,b.size,3);
        }
      }
      if(isAlternate) {
        g.save();
        g.beginPath();g.rect(left,top,width,barHeight);g.clip();
        g.beginPath();
        for(let x=left-barHeight;x<w;x+=9){g.moveTo(x,top);g.lineTo(x+barHeight,top+barHeight)}
        g.strokeStyle=palette.card;g.globalAlpha=.55;g.lineWidth=3;g.stroke();g.restore();
      }
      g.fillStyle=palette.grid;g.fillRect(0,Math.round((j+1)*dy)-1,w,1);
    });
    const anchor=data.stand.i0;
    if(anchor>=first&&anchor<=last) {
      const x=sx(anchor);
      g.setLineDash([4,4]);
      g.beginPath();g.moveTo(x,0);g.lineTo(x,height);
      g.strokeStyle=palette.card;g.lineWidth=3;g.stroke();
      g.strokeStyle=palette.text;g.lineWidth=1.5;g.stroke();
    }
  }
  return {control,bind,open,display,draw,summary};
};

