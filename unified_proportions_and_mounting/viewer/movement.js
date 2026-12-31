/* Display only. All scores, including the stand selection, are supplied by R5. */
window.createMovementView = function (repaint) {
  'use strict';
  const $ = sel => document.querySelector(sel);
  const plot = $('#waterfall .plot'), canvas = $('#waterfall canvas');
  const cursor = $('#motionCursor'), labels = $('#motionLabels');
  const context = [
    ['anchor_score_ts','Reference score','Calm, level stance','accent','Suitability of each instant as the standing reference. The dashed line marks the one chosen by R5.'],
    ['non_seated_w','Non-seated','High if not sitting','single','Confidence that this posture is not seated.'],
    ['planted_L_w','L · Ankle weight','Treat as fixed','x','How strongly the solver treats the left ankle as a fixed point.'],
    ['planted_R_w','R · Ankle weight','Treat as fixed','y','How strongly the solver treats the right ankle as a fixed point.'],
    ['body_still_w','Body stillness','Low motion','z','Evidence of low body rotation and acceleration.'],
    ['quiet_stand_w','Quiet standing','Still and upright','accent','Stillness combined with standing height, headset tilt and yaw stability.'],
    ['walk_swing_w','Walk / swing','Locomotion','single','Evidence from horizontal headset motion, alternating foot support and lower-leg swing.'],
    ['bend_exc_w','Bend strength','Drop or lean','y','Headset height loss or torso lean, weighted by non-seated posture.'],
    ['chest_sag_guard_w','Turn guard','Low in bent turns','z','High keeps evidence for a forward bend. A low score limits it when leaning and turning together.']
  ];
  const menu=$('#motionDisplay');
  const footNotes=$('#footNotes');
  const disagreeNote=document.createElement('p');
  disagreeNote.id='disagreeNote';
  disagreeNote.hidden=true;
  disagreeNote.style.color='#e0a43b';
  footNotes.appendChild(disagreeNote);
  const standDl=document.querySelector('#standInfo dl');
  const standCleanRow=document.createElement('div');
  standCleanRow.id='standCleanRow';
  standCleanRow.hidden=true;
  const standCleanDt=document.createElement('dt');
  standCleanDt.textContent='Clean ref';
  const standCleanDd=document.createElement('dd');
  standCleanRow.append(standCleanDt,standCleanDd);
  if(standDl)standDl.appendChild(standCleanRow);
  let tracks=[];
  function geoCoverage(data){
    if(!data)return null;
    const n=data.t.length||1;
    let l=0,r=0,d=0;
    const gl=data.geo_support_L_w,gr=data.geo_support_R_w,shd=data.shared_height_disagreement;
    for(let i=0;i<n;i++){
      if(gl&&Number.isFinite(gl[i]))l++;
      if(gr&&Number.isFinite(gr[i]))r++;
      if(shd&&shd[i]>0.5)d++;
    }
    return {pctL:100*l/n,pctR:100*r/n,disagreeTicks:d,disagreeSec:d/(data.t.length>1?((data.t.length-1)/(data.t[data.t.length-1]-data.t[0])):100)};
  }
  function updateFootHelp(){
    const view=menu.value,original=view==='context',shank=view==='shank_';
    $('#footNotes').hidden=original;
    if(original)return;
    const cov=geoCoverage(active);
    let txt='';
    if(view==='stance_'||view==='geo_'){
      if(cov){
        if(cov.pctL===0&&cov.pctR===0){
          txt='Geometry unavailable for entire recording - first pass only.';
        }else{
          txt='Geometry active ('+cov.pctL.toFixed(1)+'% L / '+cov.pctR.toFixed(1)+'% R). ';
          txt+=view==='stance_'?
            'Dashed spans use ankle signals and posture where geometry is unavailable.':
            'The free ankle endpoint is checked against the estimated floor. A seated foot may also be near the floor.';
        }
        if(cov.disagreeTicks>0){
          txt+=' Shared-height disagreement spans ('+cov.disagreeTicks+' ticks, '+cov.disagreeSec.toFixed(2)+' s) are shaded amber.';
        }
      }else{
        txt=view==='stance_'?
          'Standing and stepping support. Dashed spans use ankle signals and posture where the geometry check is unavailable.':
          'The free ankle endpoint is checked against the estimated floor. A seated foot may also be near the floor.';
      }
    }else if(shank){
      txt='Estimates from lower-leg motion. Ankle weight shows how strongly the solver treats each ankle as fixed.';
    }else{
      txt='First pass from the ankle signal and posture. A quiet foot held in the air can look supported.';
    }
    $('#footHelp').textContent=txt;
  }
  function makeTracks(){
    const view=menu.value,original=view==='context',shank=view==='shank_';
    const rows=[];
    const fields=shank?[
      ['foot_contact','Foot contact','Shank pendulum','Monotonic Gaussian shank-pendulum likelihood for foot on floor (no EM, no bend hack).'],
      ['ankle_still','Ankle still','Stable ankle','A stricter motion check for a nearly stationary ankle.'],
      ['support_with_motion','Support in motion','Ankle moving','Estimated foot support minus ankle stillness. The ankle can move while the foot supports the body.'],
      ['shank_still','Lower leg still','Tracker motion','Uses measured acceleration and rotation rate. The lower leg can rotate over a planted foot.'],
      ['planted','Ankle weight','Treat as fixed','How strongly the solver treats this ankle as a fixed point.']
    ]:[
      ['support',view==='geo_'?'Near floor':'Stance','Likely support','Slow near-floor motion suggests possible support. Neither estimate measures pressure.'],
      ['pivot_fixed','Ankle still','Stable ankle','Stricter evidence that the ankle stays nearly fixed.'],
      ['rolling','Support in motion','Ankle moving','The foot may still support the body while the ankle moves. Actual ground contact is unknown.'],
      ['shank_still','Lower leg still','Tracker motion','Uses measured acceleration and rotation rate. The lower leg can rotate over a planted foot.'],
      ['planted','Ankle weight','Treat as fixed','How strongly the solver treats this ankle as a fixed point.']
    ];
    for(const [k,name,caption,tip] of fields)for(const side of ['L','R']){
      const pref=(shank||k==='shank_still'||k==='planted')?'':view;
      rows.push([pref+k+'_'+side+'_w',side+' · '+name,caption,side==='L'?'x':'y',tip]);
    }
    rows.push(['walk_motion_w','Walk','Leg motion gate','single','Upright locomotion with no fixed minimum from headset speed. The original walking weight remains in Body · original R5.']);
    updateFootHelp();
    labels.replaceChildren();cursor.replaceChildren();
    labels.style.setProperty('--tracks',String(original?context.length:rows.length));
    tracks=(original?context:rows).map(([key,title,caption,color,tip])=>{
    const row=document.createElement('div');
    row.className='scoreRow';
    row.title=tip;
    row.style.setProperty('--row','var(--'+color+')');
    const name=document.createElement('div'), label=document.createElement('span');
    label.className='scoreName'; label.textContent=title;
    const desc=document.createElement('small'); desc.textContent=caption;
    const value=document.createElement('output');
    value.setAttribute('aria-label',title);
    name.append(label,desc);row.append(name,value);labels.appendChild(row);
    const dot=document.createElement('b');
    dot.style.setProperty('--row','var(--'+color+')');
    cursor.appendChild(dot);
    const fallback=view==='stance_'&&key.startsWith('stance_')?'source_'+key.split('_').at(-2):null;
    return {key,title,color,value,dot,fallback};
    });
  }
  function bindTracks(data){
    for(const row of tracks){
      row.samples=(row.key==='anchor_score_ts'?data.stand_anchor:data)[row.key];
      if(row.samples?.length!==data.t.length)throw Error('Missing '+row.title+' scores.');
    }
  }
  let active=null, request=0;
  makeTracks();
  menu.onchange=()=>{
    makeTracks();
    if(active)bindTracks(active);
    control.width=0;
    repaint();
  };
  const control={plot,selection:plot.querySelector('.selection'),left:20,width:0};
  const format=(x,n,suffix='')=>Number.isFinite(x)?x.toFixed(n)+suffix:'–';
  async function bind(rec) {
    const current=++request;
    active=null;
    control.width=0;
    $('#movementState').hidden=false;
    $('#movementState').textContent='Loading movement scores…';
    $('#waterfall').hidden=true;
    $('#standInfo').hidden=true;
    try {
      const data=await window.loadMovement(rec.id);
      if(current!==request)return;
      const anchor=data.stand_anchor;
      if(data.t.length!==rec.t.length || data.t.some((t,i)=>Math.abs(t-rec.t[i])>1e-6))throw Error('The movement and sensor clocks differ.');
      bindTracks(data);
      $('#standTime').textContent=format(anchor.t0_s,2,' s')+(anchor.used_fallback?' (fallback)':'');
      $('#standTime').title='Legacy calibration standing reference';
      const cleanAnchor=data.stand_anchor_clean;
      if(cleanAnchor&&Math.abs(cleanAnchor.t0_s-anchor.t0_s)>0.05){
        standCleanDd.textContent=format(cleanAnchor.t0_s,2,' s')+(cleanAnchor.used_fallback?' (fallback)':'');
        standCleanDd.title='Sustained-upright diagnostic reference (does not alter legacy calibration)';
        standCleanRow.hidden=false;
      }else{
        standCleanRow.hidden=true;
      }
      $('#standHeight').textContent=format(anchor.y_stand_hmd_m,3,' m');
      $('#standYaw').textContent=format(anchor.hmd_yaw_stand_deg,1,'°');
      $('#standScore').textContent=format(anchor.anchor_score,3);
      const identity=data.auto_id;
      $('#identity').hidden=!identity;
      if(identity) {
        $('#identityResult').textContent=identity.identified?
          identity.n_exact_match+' of '+identity.n_active+' match the recorded labels.':'Inconclusive';
        $('#identityResult').title='Diagnostic only. R5 does not reassign the recorded trackers.';
      }
      active=data;
      updateFootHelp();
      $('#movementState').hidden=true;
      $('#waterfall').hidden=false;
      $('#standInfo').hidden=$('#movement').hidden;
      repaint();
    } catch (e) {
      if(current===request)$('#movementState').textContent='Could not load movement scores. '+e.message;
    }
  }
  function draw(first,last,palette) {
    if(!active)return;
    const width=plot.clientWidth,height=plot.clientHeight;
    if(!width||height<=25)return;
    const g=canvas.getContext('2d'),dpr=window.devicePixelRatio || 1;
    canvas.width=Math.round(width*dpr);
    canvas.height=Math.round(height*dpr);
    g.setTransform(dpr,0,0,dpr,0,0);
    const left=control.left,right=width-13;
    control.width=right-left;
    const x=i=>left+control.width*(i-first)/(last-first);
    const baseline=height-25,lane=baseline/tracks.length;
    const ticks=Math.min(last-first,Math.max(2,Math.min(14,Math.floor(control.width/80))));
    g.strokeStyle=palette.grid;g.lineWidth=1;
    g.font='11px "Segoe UI",sans-serif';g.textBaseline='middle';
    g.fillStyle=palette.label;
    g.beginPath();
    for(let i=0;i<=ticks;i++){
      const n=first+Math.round(i*(last-first)/ticks),xx=x(n);
      g.moveTo(xx,0);g.lineTo(xx,baseline);
      g.textAlign=i===0?'left':i===ticks?'right':'center';
      g.fillText(format(active.t[n],(last-first)/ticks<1?2:1,i===ticks?' s':''),xx,height-12);
    }
    g.stroke();
    const view=menu.value;
    const shd=active.shared_height_disagreement;
    if(shd&&(view==='stance_'||view==='geo_')){
      g.fillStyle='rgba(224,164,59,0.20)';
      for(let i=first;i<=last;){
        if(!(shd[i]>0.5)){i++;continue;}
        const begin=i;
        while(i<=last&&shd[i]>0.5)i++;
        const x1=x(begin),x2=x(i-1);
        g.fillRect(x1,0,Math.max(2,x2-x1),baseline);
      }
    }
    g.textAlign='right';
    tracks.forEach((row,k)=>{
      const top=k*lane+9,bot=(k+1)*lane-9,mid=(top+bot)/2;
      row.y = a=>bot-(bot-top)*a;
      g.fillStyle=palette.label;
      g.fillText('1',left-6,top);g.fillText('0',left-6,bot);
      g.strokeStyle=palette.grid;g.lineWidth=1;
      g.beginPath();g.moveTo(0,(k+1)*lane);g.lineTo(width,(k+1)*lane);g.stroke();
      g.setLineDash([2,4]);g.beginPath();g.moveTo(left,mid);g.lineTo(right,mid);g.stroke();g.setLineDash([]);
      const state=i=>!Number.isFinite(row.samples[i])?0:row.fallback&&active[row.fallback][i]===1?1:2;
      for(let i=first;i<=last;){
        const mode=state(i),begin=i;
        while(i<=last&&state(i)===mode)i++;
        const x1=x(begin),x2=x(i-1);
        if(mode!==2){
          g.fillStyle=palette.grid;g.globalAlpha=.5;
          g.fillRect(x1,top,Math.max(1.5,x2-x1),bot-top);g.globalAlpha=1;
        }
        if(!mode)continue;
        const path=new Path2D();
        path.moveTo(x1,row.y(row.samples[begin]));
        for(let j=begin+1;j<i;j++)path.lineTo(x(j),row.y(row.samples[j]));
        if(i===begin+1)path.lineTo(x1+1,row.y(row.samples[begin]));
        if(mode===1)g.setLineDash([4,3]);
        g.lineWidth=1.5;g.strokeStyle=palette[row.color];
        g.stroke(path);g.setLineDash([]);
        if(mode===1)continue;
        path.lineTo(x2,bot);path.lineTo(x1,bot);path.closePath();
        const fill=g.createLinearGradient(0,top,0,bot);
        fill.addColorStop(0,palette[row.color]+'50');fill.addColorStop(1,palette[row.color]+'0b');
        g.fillStyle=fill;g.fill(path);
      }
    });
    const cleanRef=active.stand_anchor_clean?.i0;
    const ref=Number.isFinite(cleanRef)?cleanRef:active.stand_anchor.i0;
    if(ref>=first && ref<=last) {
      const xx=x(ref);
      g.strokeStyle=palette.accent;g.fillStyle=palette.accent;
      g.lineWidth=1.5;g.setLineDash([5,4]);
      g.beginPath();g.moveTo(xx,0);g.lineTo(xx,baseline);g.stroke();g.setLineDash([]);
      g.beginPath();g.moveTo(xx-5,0);g.lineTo(xx+5,0);g.lineTo(xx,7);g.closePath();g.fill();
    }
  }
  function display(index,frac) {
    if(!active || !control.width)return;
    cursor.style.transform='translateX('+(control.left+frac*control.width)+'px)';
    for(const row of tracks) {
      const val=row.samples[index],local=row.fallback&&active[row.fallback][index]===1;
      const label=(local?'~':'')+format(val,3);
      row.value.title=local?'First pass only':Number.isFinite(val)?'':'No evidence';
      row.dot.hidden=!Number.isFinite(val);
      if(row.value.textContent!==label)row.value.textContent=label;
      row.dot.style.transform='translateY('+row.y(val)+'px)';
    }
    const view=menu.value;
    const shd=active.shared_height_disagreement;
    const inDisagree=!!(shd&&shd[index]>0.5&&(view==='stance_'||view==='geo_'));
    if(inDisagree){
      disagreeNote.textContent='Shared height disagreement at this instant: both feet appear supported locally, but geometry heights share a common offset. Floor is not moved.';
      disagreeNote.hidden=false;
    }else{
      disagreeNote.hidden=true;
    }
  }
  const summary=i=>{
    if(!active)return '';
    const view=menu.value;
    const shd=active.shared_height_disagreement;
    const note=(shd&&shd[i]>0.5&&(view==='stance_'||view==='geo_'))?' · shared height disagreement':'';
    return menu.selectedOptions[0].textContent+' · '+tracks.map(row=>row.title+' '+format(row.samples[i],3)+(row.fallback&&active[row.fallback][i]===1?' (first pass)':'')).join(', ')+note;
  };
  return {control,bind,draw,display,summary,ready:()=>!!active};
};
