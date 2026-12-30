;(()=>{
"use strict";
// The camera and canvas renderer originate in scope17/physicalbook/body/viewer.js.
const panel=document.getElementById("skeleton");
panel.innerHTML=`
 <div class="pose-heading"><strong>Skeleton</strong><span class="pose-lock"></span></div>
 <div class="pose-switches">
  <div role="group" aria-label="Skeleton proportions">
   <button id="poseCanonical" aria-pressed="true" class="active" title="The wearer's saved canonical dimensions">Canonical</button>
   <button id="poseEstimated" aria-pressed="false" disabled>Estimated</button>
  </div>
  <div role="group" aria-label="Foot display">
   <button id="poseRaw" aria-pressed="true" class="active" title="Forward kinematics without a display fit. Toe direction is inferred.">Raw FK</button>
   <button id="posePin" aria-pressed="false" disabled>Foot pin</button>
  </div>
 </div>
 <div id="poseComparison" aria-live="polite"></div>
 <div class="pose-view" role="group" aria-label="Model camera">
   <button data-k="orbit" aria-pressed="true" class="active">3D</button>
   <button data-k="front" aria-pressed="false">Front</button>
   <button data-k="side" aria-pressed="false">Side</button>
   <button data-k="top" aria-pressed="false">Top</button>
   <div class="pose-zoom">
    <button data-k="minus" aria-label="Zoom out">-</button>
    <button data-k="plus" aria-label="Zoom in">+</button>
    <button data-k="fit" title="Reset zoom and pan">Fit</button>
   </div>
 </div>
 <div class="pose-modes" role="group" aria-label="Model tools">
   <button data-k="poses" title="Show poses across the selected interval" aria-pressed="false">Poses</button>
   <button data-k="trail" title="Draw the selected sensor's path" aria-pressed="false">Trail</button>
   <button data-k="focus" title="Follow the selected sensor closely" aria-pressed="false">Focus</button>
   <select aria-label="Trail and focus sensor"><option value="-1">Follow plot</option></select>
 </div>
 <div class="pose-stage"><canvas tabindex="0" aria-label="3D skeleton. Drag to orbit, Shift and drag to pan, scroll to zoom, double click to fit."></canvas></div>`;
const cv=panel.querySelector("canvas"),ctx=cv.getContext("2d"),
 PI=Math.PI, clamp=(x,a,b)=>Math.max(a,Math.min(x,b)),add=(p,q)=>[p[0]+q[0],p[1]+q[1],p[2]+q[2]],
 sub=(p,q)=>[p[0]-q[0],p[1]-q[1],p[2]-q[2]], mul=(p,k)=>[p[0]*k,p[1]*k,p[2]*k],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],
 lens=["Hip","Waist","Chest","Left upper leg","Right upper leg","Left ankle","Right ankle","Left upper arm","Right upper arm","Headset","Left controller","Right controller"],
 ids=Array.from({length:9},(_,i)=>'T'+i).concat(['head','controllerL','controllerR']),
 edges=[['waist','hip'],['chest','waist'],['neck','chest'],['hipL','kneeL'],['hipR','kneeR'],['kneeL','pivotL'],['kneeR','pivotR'],['shoulderL','elbowL'],['shoulderR','elbowR']],
 views={orbit:[.96,.14],front:[0,0],side:[PI/2,0],top:[PI,PI/2]},
 flags={poses:false,trail:false,focus:false}, buttons=[...panel.querySelectorAll('button[data-k]')],
 pointers=new Map();
let detail=null,model,az=.96,el=.14,zoom=1,pan=[0,0],preset='orbit',W=0,H=0,t=0,lo=0,hi=0,slot=2,hover=-1,hotspots=[],cursor=null,queued=false,cache=null,gesture=null;
const canonical=panel.querySelector('#poseCanonical'),estimated=panel.querySelector('#poseEstimated'),
      raw=panel.querySelector('#poseRaw'),pin=panel.querySelector('#posePin'),
      comparison=panel.querySelector('#poseComparison');
let recording=null, wantEstimated=false, wantPin=false;
function setup(src){
 let buf;
 if(Uint8Array.fromBase64)buf=Uint8Array.fromBase64(src.data);
 else{
  const bytes=atob(src.data);
  buf=new Uint8Array(bytes.length);
  for(let i=0;i<bytes.length;i++)buf[i]=bytes.charCodeAt(i);
 }
 const a=new Int16Array(buf.buffer,buf.byteOffset,buf.byteLength/2),factor=src.scale||10000;
 const p=Object.fromEntries(src.p.map((s,i)=>[s,3*i])),start=src.p.length*3,
 q=Object.fromEntries(src.q.map((s,i)=>[s,start+4*i])),flag=start+4*src.q.length;
 const n=src.n,rate=src.hz||src.fps||50,stride=src.stride;
 if(a.length!==stride*n)throw Error('Unexpected avatar frame length');
 const pos=(i,k)=>{if(p[k]==null)return null;const j=i*stride+p[k];return a[j]===-32768?null:[a[j]/factor,a[j+1]/factor,a[j+2]/factor]};
 function axes(i,k){
  const j=i*stride+q[k],s=1/(Math.hypot(a[j],a[j+1],a[j+2],a[j+3])||1);
  const x=a[j]*s,y=a[j+1]*s,z=a[j+2]*s,w=a[j+3]*s;
  return [[1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)],[2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],[2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)]];
 }
 return {src,pos,axes,masked:(i,k)=>flag<stride&&!!(a[i*stride+flag]&(1<<k)),n,rate,
  at:s=>clamp(Math.round(s*rate),0,n-1),bones:src.bones.map((b,i)=>[b[0],b[1],src.colors?.[i]||colour(b[0],b[1])])};
}
function colour(a,b){
 if(b==='head'||b==='headPivot')return '#ffd700';
 if(b==='neck')return '#c0c0c0';
 if(b==='upperChest'||b.startsWith('knee'))return '#7fff00';
 if(b==='chest')return '#c65ad1';
 if(b==='waist'||b.startsWith('wrist'))return '#ff4b54';
 if(b==='hip')return '#ffa500';
 if(b.startsWith('hip'))return '#ffc0cb';
 if(b.startsWith('pivot'))return '#15b2ac';
 if(b.startsWith('ankle'))return '#e5b455';
 if(b.startsWith('foot'))return '#ffd700';
 if(b.startsWith('shoulder'))return '#00ffff';
 if(b.startsWith('elbow'))return '#e56c6c';
 return '#ff49e8';
}
function line(a,b,c,width,dash=[]){
 ctx.beginPath();ctx.setLineDash(dash);ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.strokeStyle=c;ctx.lineWidth=width;ctx.stroke();ctx.setLineDash([]);
}
function circle(at,r,fill,border,sw=1){
 ctx.beginPath();ctx.arc(at[0],at[1],r,0,2*PI);
 if(fill){ctx.fillStyle=fill;ctx.fill()}
 if(border){ctx.lineWidth=sw;ctx.strokeStyle=border;ctx.stroke()}
}
function txt(str,x,y,c='#f5fbff',size=12,align='left'){
 ctx.fillStyle=c;ctx.font='600 '+size+'px "Segoe UI",sans-serif';ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillText(str,x,y)
}
function local(p,A,x,y,z){return add(add(add(p,mul(A[0],x)),mul(A[1],y)),mul(A[2],z))}
function hull(points,fill,edge,sw){
 ctx.beginPath();for(let i=0;i<points.length;i++){const p=points[i];if(i)ctx.lineTo(p[0],p[1]);else ctx.moveTo(p[0],p[1])}
 ctx.closePath();ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=edge;ctx.lineWidth=sw;ctx.stroke()
}
function nearer(p,u,v){
 if(!u||!v)return null;
 const d=sub(v,u);
 return add(u,mul(d,clamp(dot(sub(p,u),d)/(dot(d,d)||1),0,1)));
}
function draw(){
 if(!model||!cv.isConnected)return;
 const ink='#d3def6',fine='#2c2c6b',major='#414580';
 const w=cv.clientWidth,h=cv.clientHeight;if(!w||!h)return;
 const dpr=clamp(window.devicePixelRatio||1,1,3);
 if(cv.width!==Math.round(w*dpr)||cv.height!==Math.round(h*dpr)){cv.width=Math.round(w*dpr);cv.height=Math.round(h*dpr)}
 W=w;H=h;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);ctx.lineCap='round';ctx.lineJoin='round';
 const {pos,axes,at,masked,bones}=model,f=at(t),l=at(lo),r=at(hi);
 // Presets are relative to the calibrated standing heading. The camera looks
 // back at the wearer from local -Z in Front, with no change to the pose.
 const angle=az-(model.src.yaw??0);
 const a=Math.sin(angle),b=Math.cos(angle),c=Math.cos(el),s=Math.sin(el);
 const rt=[-b,0,-a],up=[-a*s,c,b*s],eye=[a*c,s,-b*c];
 function centreAt(i){
  // Use one camera for both proportions. Pin windows anchor the camera only,
  // even in raw FK, so actual foot travel remains visible against the grid.
  const hip=recording.canonical.raw.pos(i,'hip'),y=.84+recording.floor;
  for(const [a,z,site] of recording.cameraLocks){
   // Match the 0.4 s transition used by the constrained display pose.
   const w=clamp(1-Math.max(0,a-i,i-z+1)/(.4*model.rate),0,1);
   if(w>0){
    const k=w*w*(3-2*w);
    return [hip[0]+k*(site[0]-hip[0]),y,hip[2]+k*(site[2]-hip[2])];
   }
  }
  return [hip[0],y,hip[2]];
 }
 let ctr=centreAt(f);
 let scale=Math.min((H-44)/1.98,(W-34)/1.70);
 if(flags.focus){
  ctr=pos(f,ids[slot])||ctr;
  if((slot===7||slot===8)&&detail?.armMode){
   ctr=mul(add(ctr,pos(f,slot===7?'controllerL':'controllerR')),0.5);scale*=1.98
  }else scale*=2.6
 }
 else if(flags.poses||flags.trail){
  const key=[l,r,az,el,W,H].join('/');
  if(!cache||cache.key!==key){
   let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
   const every=Math.max(1,Math.floor((r-l)/80));
   for(let j=l;j<=r;j+=every){
    for(const k of ['head','hip','kneeL','kneeR','footL','footR','controllerL','controllerR','elbowL','elbowR']){
     const p=pos(j,k);if(!p)continue;
     const x=dot(p,rt),y=dot(p,up);
     x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)
    }
   }
   cache={key,ctr:add(mul(rt,(x0+x1)/2),mul(up,(y0+y1)/2)),scale:Math.min((W-50)/Math.max(x1-x0,.82),(H-58)/Math.max(y1-y0,.82))}
  }
  ctr=cache.ctr;scale=cache.scale
 }else {
  // Keep one camera scale as the wearer moves. Per-frame autozoom shifted
  // the planted feet on screen whenever the arms moved or the torso bent.
  const key=['body',angle,el,W,H].join('/');
  if(cache?.key!==key){
   let rx=.48, ry=preset==='top' ? .48 : .93;
   const parts=['head','hip','kneeL','kneeR','footL','footR','ankleL','ankleR',
                'elbowL','elbowR','wristL','wristR','controllerL','controllerR'];
   for(let i=0;i<model.n;i+=5){
    const origin=centreAt(i);
    for(const k of parts){
     if((k==='controllerL'&&masked(i,10))||(k==='controllerR'&&masked(i,11)))continue;
     const p=pos(i,k);if(!p)continue;
     const d=sub(p,origin);
     rx=Math.max(rx,Math.abs(dot(d,rt)));
     ry=Math.max(ry,Math.abs(dot(d,up)));
    }
   }
   cache={key,scale:Math.min((W-24)/(2*rx+.10),(H-58)/(2*ry+.14))};
  }
  scale=cache.scale;
 }
 scale*=zoom;
 const project=p=>{const d=sub(p,ctr);return [W*.5+pan[0]+scale*dot(d,rt),H*.51+pan[1]-scale*dot(d,up),dot(d,eye)]};
 const XY=(x,y,z)=>project([x,y+(detail?.floor||0),z]);
 // Floor grid at the GUI's 20 cm spacing, world-locked as the camera follows.
 if(Math.abs(s)>.008){
  const span=Math.min(9,Math.max(3,Math.max(W,H)/scale+1));
  const gx=Math.round(ctr[0]*5),gz=Math.round(ctr[2]*5),count=Math.ceil(span*5);
  for(let i=-count;i<=count;i++){
   const ix=i+gx,iz=i+gz;
   line(XY(ix*.2,0,gz*.2-span),XY(ix*.2,0,gz*.2+span),ix%5?fine:major,ix%5?.7:1.05);
   line(XY(gx*.2-span,0,iz*.2),XY(gx*.2+span,0,iz*.2),iz%5?fine:major,iz%5?.7:1.05);
  }
 }
 if(Math.abs(s)<=.008){
  // In elevation views the grid projects to a single ground line.
  const floorY=XY(0,0,0)[1];
  line([0,floorY],[W,floorY],major,1.3);
 }
 if(flags.poses&&r-l>3){
  for(let j=0;j<=5;j++){
   const i=Math.round(l+(r-l)*j/5);if(Math.abs(i-f)<2)continue;
   ctx.globalAlpha=.16;
   for(const [x,y,col] of bones){
    const u=pos(i,x),v=pos(i,y);if(u&&v)line(project(u),project(v),col,y.startsWith('ankle')?1.2:2.7);
   }
   ctx.globalAlpha=1;
  }
 }
 if(flags.trail){
  const idx=ids[slot],step=Math.max(1,Math.floor((r-l)/700));
  let prev=null;
  for(let j=l;j<=r+step-1;j+=step){
   let i=Math.min(j,r);const p=pos(i,idx);if(!p||masked(i,slot)){prev=null;continue}
   const z=project(p);if(prev)line(prev,z,i<=f?'#f8cb73':'#d9b67777',i<=f?2.3:1.55);
   if(i===l||i===r)circle(z,3.8,'#ffd77d','#121b31',1.25);prev=z
  }
 }

 if(detail?.pinned)for(const side of ['L','R']){
  const ankle=pos(f,'ankle'+side),toe=pos(f,'foot'+side);
  if(!ankle||!toe)continue;
  const mid=mul(add(ankle,toe),.5),p=project(mid);
  ctx.save();ctx.translate(p[0],p[1]);ctx.beginPath();
  ctx.ellipse(0,0,Math.max(11,scale*.075),Math.max(3,scale*.075*Math.abs(s)),0,0,2*PI);
  ctx.fillStyle='#22eaac3a';ctx.fill();ctx.strokeStyle='#7bf4c9';ctx.lineWidth=1.5;ctx.stroke();ctx.restore()
  circle(project(ankle),3.3,'#67f5bc','#14573d',1.0)
 }
 // Depth order is evaluated in camera space. Short subsegments preserve crossings.
 const queue=[],put=(dep,fn)=>queue.push([dep,fn]);
 function rod(u,v,col,width,outline=false){
  if(!u||!v)return;
  const p=project(u),q=project(v),steps=Math.min(10,Math.max(1,Math.ceil(Math.abs(p[2]-q[2])/.05)));
  let start=p;
  for(let i=1;i<=steps;i++){
   const end=add(p,mul(sub(q,p),i/steps)),seg=start;
   put((seg[2]+end[2])/2,()=>{if(outline)line(seg,end,'#10152c',width+1.5);line(seg,end,col,width)});
   start=end;
  }
 }
 const boneWidth=clamp(4*Math.sqrt(zoom),3,8);
 for(const [x,y,col] of bones){
  if(y.startsWith('ankle')){
   // The short projection to the heel is a contact guide. The lower leg
   // ends at the fitted pivot, and the sole remains a separate gold rod.
   const a=project(pos(f,x)),b=project(pos(f,y));
   put((a[2]+b[2])/2,()=>line(a,b,col,1.6,[3,2]));
   put(a[2]+.01,()=>circle(a,2.7,'#15b2ac','#8de6da',.85));
  }else rod(pos(f,x),pos(f,y),col,boneWidth);
 }
 hotspots=[];
 function cuboid(O,A,dim,colors,edge,width=.75){
  const pts=[];
  for(let v=0;v<8;v++)pts.push(project(local(O,A,(v&1?.5:-.5)*dim[0],(v&2?.5:-.5)*dim[1],(v&4?.5:-.5)*dim[2])));
  [[0,2,6,4],[0,4,5,1],[0,1,3,2]].forEach((face,i)=>{
   const a=dot(A[i],eye);if(Math.abs(a)<1e-6)return;
   const verts=face.map(k=>pts[k+(a>0?1<<i:0)]);
   const front=colors[2*i+(a>0?1:0)];
   put(verts.reduce((u,v)=>u+v[2],0)/4,()=>hull(verts,front,edge,width));
  })
 }
 function loop(P,A,rx,rz,col,width){
  let p=local(P,A,rx,0,0);
  for(let j=1;j<=20;j++){
   const theta=j*PI/10,q=local(P,A,rx*Math.cos(theta),0,rz*Math.sin(theta));
   rod(p,q,col,width);p=q
  }
 }
 for(let i=0;i<ids.length;i++){
  const id=ids[i],P=pos(f,id);if(!P)continue;
  const A=axes(f,id),p=project(P),sel=i===slot,muted=masked(f,i);
  hotspots.push({i,p,masked:muted});
  if(i<9){
   const [u,v]=edges[i],anchor=nearer(P,pos(f,u),pos(f,v));
   const rim=muted?'#94a3b8':'#50e897';
   if(anchor)rod(anchor,P,muted?'#94a3b8a0':'#50e8979a',1.25);
   const casing=muted?['#29334b','#35435c','#323d50','#475268','#283348','#334155']:['#133d4b','#21485b','#102335','#386276','#142d40','#183446'];
   cuboid(P,A,[.036,.052,.016],casing,rim,clamp(.004*scale,.9,1.55));
   cuboid(local(P,A,0,0,.0086),A,[.024,.036,.003],new Array(6).fill(rim),rim,.35);
   if(sel||i===hover){
    const tip=project(add(P,mul(A[2],.067)));
    line(p,tip,rim,1.5);circle(tip,2.1,rim);
   }
  }else if(i>9){
   const hand=i===10?'L':'R';
   const col=muted?'#94a3b8':'#f5f8ff';
   const grip=local(P,A,0,-.011,.054);
   rod(P,grip,'#202640',6.6);rod(P,grip,col,4);
   loop(P,A,.035,.038,col,2.25);
   put(p[2]+.01,()=>circle(p,3.8,muted?'#94a3b8':'#f8cb73','#2e334d',1));
   if(!sel&&i!==hover)put(p[2]+.03,()=>{
    const shift=p[0]<W/2?-1:1, x=p[0]+shift*clamp(scale*.052+5,14,30);
    ctx.save();ctx.shadowColor='#080c22';ctx.shadowBlur=3;txt(hand,x,p[1]-8,col,12,'center');ctx.restore();
   })
  }
 }
 queue.sort((a,b)=>a[0]-b[0]);for(const [,drawPart] of queue)drawPart();
 for(const side of ['L','R']){
  const pred=pos(f,'pred'+side), measured=pos(f,'controller'+side),tip=pos(f,'hand'+side);
  if(!pred||!measured)continue;
  const u=project(pred),v=project(measured),m=masked(f,side==='L'?10:11);
  const wrist=pos(f,'wrist'+side);if(!wrist)continue;
  const a=project(wrist);
  line(a,u,'#ff73e3',3);circle(a,3,'#f596ee','#31143e',.9);
  line(u,v,'#12182e',4);line(u,v,m?'#9caec2':'#ffb554',2.2,[3,2]);
  circle(u,4.6,'#171c36',m?'#94a3b8':'#87e6fe',1.85);
  circle(v,3.8,m?'#94a3b8':'#ffcd56','#261d2c',1);
 }
 // Match the optical XYZ convention of the plots. Positive Z points back.
 const origin=[36,36];
 for(const [v,col,name] of [[[1,0,0],'#ff8b89','X'],[[0,1,0],'#97e6a9','Y'],[[0,0,1],'#8bc5ff','Z']]){
  const dir=[dot(v,rt),-dot(v,up)],dist=Math.hypot(...dir);
  if(dist<.24)continue;
  const end=[origin[0]+dir[0]*21,origin[1]+dir[1]*21];
  line(origin,end,col,1.65);circle(end,2.5,col);
  txt(name,end[0]+dir[0]*10/dist,end[1]+dir[1]*10/dist,col,11,'center');
 }
 circle(origin,2,ink);
 const scaleLen=[.01,.02,.05,.1,.2,.5,1,2].filter(v=>scale*v<68).pop()||.01;
 const stop=W-14,start=stop-scaleLen*scale;
 line([start,H-14],[stop,H-14],ink,1.3);
 for(let x of [start,stop])line([x,H-17],[x,H-11],ink,1.2);
 txt(Math.round(scaleLen*100)+' cm',stop,H-28,ink,11,'right');
 txt((f/model.rate).toFixed(2)+' s',W-13,18,ink,12,'right');
 if(flags.poses||flags.trail)txt('Window',W-13,35,ink,11,'right');
 if(flags.trail)txt('Trail',12,H-17,'#ffd77d',11);
 const active=hotspots.find(o=>o.i===(hover>=0?hover:slot));
 if(active){
  const {p,i,masked:dim}=active;
  const color=dim?'#f7ba84':i<9?'#83efba':'#ffd78b';
  const radius=clamp(scale*(i===9?.105:i>=10?.049:.044),10,60);
  circle(p,radius,null,color,1.6);
  // The independent pivot study exists only for the four original clips.
  // Other recordings show only the actual R12 knee-relative lever.
  const alt=i===5||i===6?pos(f,i===5?'kneeFitL':'kneeFitR'):null;
  const fit=alt?project(alt):null;
  const title=lens[i]+(fit?' - pivot fit':'')+(dim?' - masked':'');
  if(fit){
   const stroke='#ffb56f';
   line(p,fit,stroke,1.6,[4,3]);
   circle(fit,5,'#10142cbb',stroke,2);
  }
  ctx.font='600 12px "Segoe UI",sans-serif';
  const bw=Math.max(Math.ceil(ctx.measureText(title).width)+19,fit?139:0),bh=fit?43:25;
  let X=0,Y=0,cost=Infinity;
  for(const sign of [p[0]<W*.5?-1:1,p[0]<W*.5?1:-1]){
   for(const dy of [-16,21,-45,49,0]){
    const x=clamp(p[0]+sign*(radius+17)-(sign<0?bw:0),7,W-bw-7),y0=clamp(p[1]+dy-bh/2,6,H-bh-7);
    let loss=Math.abs(dy)*.1+Math.abs(p[0]-clamp(p[0],x,x+bw))*.018;
    const inside=(at,pad)=>at[0]>=x-pad&&at[0]<=x+bw+pad&&at[1]>=y0-pad&&at[1]<=y0+bh+pad;
    if(inside(p,radius+4))loss+=500;
    if(fit&&inside(fit,9))loss+=480;
    if(x<85&&y0<78||x+bw>W-86&&(y0<42||y0+bh>H-42))loss+=100;
    for(const obj of hotspots)if(inside(obj.p,11))loss+=25;
    for(const [a,b] of bones)if(pos(f,b)&&inside(project(pos(f,b)),5))loss+=10;
    if(loss<cost){cost=loss;X=x;Y=y0}
   }
  }
  const end=[clamp(p[0],X,X+bw),clamp(p[1],Y,Y+bh)],len=Math.hypot(end[0]-p[0],end[1]-p[1]);
  if(len>radius+1)line([p[0]+(end[0]-p[0])*radius/len,p[1]+(end[1]-p[1])*radius/len],end,color,1);
  ctx.beginPath();ctx.roundRect(X,Y,bw,bh,5);ctx.fillStyle='#0c152df5';ctx.fill();ctx.strokeStyle=color;ctx.lineWidth=1;ctx.stroke();
  txt(title,X+bw/2,Y+12.5,color,12,'center');
  if(fit){
   circle([X+14,Y+30],4,null,'#ffb56f',1.8);
   txt('R12 - knee fit',X+25,Y+30,'#ffb56f',12);
  }
 }
}

function schedule(){
 if(!queued){queued=true;requestAnimationFrame(()=>{queued=false;draw()})}
}
function sync(){
 for(const b of buttons){
  if(!b.hasAttribute('aria-pressed'))continue;
  const k=b.dataset.k;
  const enabled=k in flags?!!flags[k]:preset===k;
  b.setAttribute('aria-pressed',String(enabled));b.classList.toggle('active',enabled);
 }
}
function home(){zoom=1;pan=[0,0];flags.focus=false}
function reset(){home();sync();schedule()}
function magnify(factor,x=W*.5,y=H*.51){
 const old=zoom;zoom=clamp(zoom*factor,.4,9);
 const z=zoom/old;
 pan=[(x-W*.5)*(1-z)+pan[0]*z,(y-H*.51)*(1-z)+pan[1]*z];schedule()
}
function orbit(dx,dy){
 az+=dx*.012;el=clamp(el+dy*.01,-PI/2,PI/2);preset='';sync();schedule()
}
for(const btn of buttons)btn.addEventListener('click',()=>{
 const key=btn.dataset.k;
 if(key in views){[az,el]=views[key];preset=key;home()}
 else if(key in flags){flags[key]=!flags[key];zoom=1;pan=[0,0];if(key!=='focus')flags.focus=false}
 else if(key==='plus')magnify(1.3);
 else if(key==='minus')magnify(1/1.3);
 else home();
 hover=-1;sync();schedule()
});
const localPoint=e=>{const r=cv.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]};
function nearest(pt){
 let h=-1,best=Infinity;
 for(const {p,i} of hotspots){
  const n=Math.hypot(p[0]-pt[0],p[1]-pt[1]);
  if(n<=(i===9?21:15)&&n<best){h=i;best=n}
 }
 return h
}
function pinch(){
 const [a,b]=[...pointers.values()];
 return {x:(a[0]+b[0])/2,y:(a[1]+b[1])/2,length:Math.max(1,Math.hypot(a[0]-b[0],a[1]-b[1]))}
}
cv.addEventListener('wheel',e=>{
 e.preventDefault();e.stopPropagation();
 const pt=localPoint(e);magnify(Math.exp(-clamp(e.deltaY*(e.deltaMode===1?18:1),-180,180)*.0017),...pt)
},{passive:false});
cv.addEventListener('pointerdown',e=>{
 if(e.button!==0&&e.button!==1)return;
 cv.setPointerCapture(e.pointerId);const p=localPoint(e);pointers.set(e.pointerId,p);
 cursor={x:p[0],y:p[1],tap:pointers.size===1,pan:e.shiftKey||e.button===1};
 if(pointers.size===2)gesture=pinch();
 cv.style.cursor='grabbing';hover=-1;schedule();
});
cv.addEventListener('pointermove',e=>{
 const pt=localPoint(e),old=pointers.get(e.pointerId);
 if(!old){if(e.pointerType==='mouse'){const h=nearest(pt);if(h!==hover){hover=h;schedule()}}return}
 pointers.set(e.pointerId,pt);
 if(pointers.size>=2&&gesture){
  let g=pinch();pan[0]+=g.x-gesture.x;pan[1]+=g.y-gesture.y;magnify(g.length/gesture.length,g.x,g.y);gesture=g;return
 }
 if(cursor&&Math.hypot(pt[0]-cursor.x,pt[1]-cursor.y)>3)cursor.tap=false;
 if(cursor?.tap)return;
 const dx=pt[0]-old[0],dy=pt[1]-old[1];
 if(cursor?.pan||e.shiftKey){pan[0]+=dx;pan[1]+=dy;schedule()}else orbit(dx,dy)
});
function release(e){
 if(!pointers.has(e.pointerId))return;
 if(cursor?.tap&&e.type==='pointerup')hover=nearest(localPoint(e));
 pointers.delete(e.pointerId);
 if(pointers.size<2)gesture=null;
 if(pointers.size===0){cursor=null;cv.style.cursor='grab'}
 schedule()
}
for(const name of ['pointerup','pointercancel','lostpointercapture'])cv.addEventListener(name,release);
cv.addEventListener('pointerleave',e=>{if(e.pointerType==='mouse'){hover=-1;schedule()}});
cv.addEventListener('dblclick',reset);
cv.addEventListener('keydown',e=>{
 switch(e.key){
  case 'ArrowLeft': orbit(-8,0);break; case 'ArrowRight':orbit(8,0);break;
  case 'ArrowUp':orbit(0,10);break; case 'ArrowDown':orbit(0,-10);break;
  case '+':case '=':magnify(1.25);break;case '-':magnify(.8);break;
  case 'Home':reset();break;default:return;
 }
 e.preventDefault();e.stopPropagation()
});
new ResizeObserver(schedule).observe(cv);
const lockLabel=panel.querySelector('.pose-lock'),follow=panel.querySelector('select');
const slots=['HIP','WAIST','CHEST','L_TH','R_TH','L_SH','R_SH','L_UA','R_UA','HEAD','L_CTRL','R_CTRL'];
lens.forEach((v,i)=>follow.add(new Option(v,String(i))));
let plotSlot=2;
function refocus(){
 const selected=Number(follow.value);
 slot=selected<0?plotSlot:selected;
 if(follow.options[slot+1]?.disabled)slot=9;
 hover=-1;schedule();
}
follow.onchange=refocus;
window.sharkPoses=Object.create(null);
const tasks=new Map();
function unpack(pack){
 const decode=variant=>({raw:setup(variant.raw),pin:variant.pin?setup(variant.pin):null});
 const canonical=decode(pack.variants.canonical);
 const estimated=pack.variants.estimated?decode(pack.variants.estimated):null;
  return {canonical,estimated,dimensions:pack.dimensions,pinSource:pack.pinSource,sixBoard:!!pack.sixBoard,
         floor:pack.floor,cameraLocks:canonical.pin?.src.locks||estimated?.pin?.src.locks||[]};
}
function read(id){
 if(!/^[0-9]{6}$/.test(id))throw Error('Unknown recording');
 if(!tasks.has(id)){
  tasks.set(id,new Promise((resolve,reject)=>{
   const script=document.createElement('script');
   script.src=window.sharkAsset(id,'models/pose-'+id+'.js');
   script.onload=()=>{
    try{
     resolve(unpack(window.sharkPoses[id]));
    }catch(error){tasks.delete(id);reject(error)}
    finally{script.remove()}
   };
   script.onerror=()=>{tasks.delete(id);script.remove();reject(Error('Missing pose cache for '+id))};
   document.head.appendChild(script);
  }));
 }
 return tasks.get(id);
}
function press(button,on){
 button.setAttribute('aria-pressed',String(on));
 button.classList.toggle('active',on);
}
const measures=[
 ['Shoulders','shouldersWidth'],['Hips','hipsWidth'],['Thigh','upperLegLength'],['Lower leg','lowerLegLength'],
 ['Upper arm','upperArmLength'],['Forearm','lowerArmLength'],['Drop','shouldersDistance'],['Neck','neckLength'],
 ['Head shift','headShift'],['Chest','upperChestLength','chestLength'],['Waist','waistLength'],['Pelvis','hipLength']
];
function renderComparison(active){
 const data=recording.dimensions;
 const shown=measures.filter(([,k])=>!recording.sixBoard||Number.isFinite(data.estimated[k]));
 const main=shown.slice(0,recording.sixBoard?3:4);
 const table=document.createElement('table');
 table.setAttribute('aria-label','Body dimensions in centimetres');
 const head=table.createTHead().insertRow();
 function cell(row,tag,value){
  const node=document.createElement(tag);node.textContent=value;row.appendChild(node);
  return node;
 }
 cell(head,'th','cm');
 for(const [name] of main)cell(head,'th',name);
 const body=table.createTBody();
 const cm=(b,keys)=>(100*keys.reduce((total,k)=>total+b[k],0)).toFixed(1);
 for(const key of ['canonical','estimated']){
  const b=data[key];if(!b)continue;
  const row=body.insertRow();
  if(key===active)row.classList.add('current');
  cell(row,'th',key==='canonical'?'Canonical':'Estimated').scope='row';
  for(const [,k] of main)cell(row,'td',cm(b,[k]));
 }
 comparison.replaceChildren(table);
 if(!data.estimated||recording.sixBoard){
  const note=document.createElement('div');
  note.className='pose-am';
  note.textContent=recording.sixBoard?'6 trackers · Waist inferred · Arms untracked':'Auto-Mount - no proportions estimated';
  comparison.appendChild(note);
 }
 comparison.title='Dimensions in cm - '+(data.estimated?'Canonical / Estimated':'Canonical')+'\n'+
  shown.map(([name,...keys])=>name+'  '+cm(data.canonical,keys)+(data.estimated?' / '+cm(data.estimated,keys):'')).join('\n');
}
function selectVariant(){
 if(!recording)return;
 const useEstimated=wantEstimated&&!!recording.estimated;
 const key=useEstimated?'estimated':'canonical', set=recording[key];
 const usePin=wantPin&&!!set.pin;
 model=usePin?set.pin:set.raw;
 press(canonical,!useEstimated);press(estimated,useEstimated);
 press(raw,!usePin);press(pin,usePin);
 estimated.disabled=!recording.estimated;
 estimated.title=recording.estimated?'Free proportions from this Setup, with the same calibration':
  'Auto-Mount does not estimate proportions';
 pin.disabled=!set.pin;
 pin.title=set.pin?'Display only - adjusts pose rotations and headset position to hold both pivots. Source: '+recording.pinSource:
  recording.sixBoard?'Six-tracker recordings use unpinned forward kinematics':'No usable planted intervals for the display fit';
 pin.textContent=usePin?'Pin ON':'Foot pin';
 pin.setAttribute('aria-label',usePin?'Foot pin ON':'Foot pin');
 renderComparison(key);
 hover=-1;
 seek(poseTimes.now,poseTimes.from,poseTimes.to);
}
canonical.onclick=()=>{wantEstimated=false;selectVariant()};
estimated.onclick=()=>{wantEstimated=true;selectVariant()};
raw.onclick=()=>{wantPin=false;selectVariant()};
pin.onclick=()=>{wantPin=true;selectVariant()};
let current='',poseTimes={};
function seek(now,from=0,to=Infinity){
 poseTimes={now,from,to};
 if(!model)return;
 const end=(model.n-1)/model.rate;
 lo=clamp(Number(from)||0,0,end);hi=clamp(Number.isFinite(to)?to:end,lo,end);
 t=clamp(Number(now)||0,0,end);
 const frame=model.at(t),fixed=model.src.locks.find(([a,z])=>frame>=a&&frame<z);
 const label=fixed?'Pinned for display':model.src.locks.length?'Outside pin window':'Unpinned';
 lockLabel.title='Floor '+(100*model.src.floor).toFixed(1)+' cm - '+
   (model.src.locks.length?pin.title:'V2 estimated floor. No foot constraints.');
 if(lockLabel.textContent!==label){
  lockLabel.textContent=label;
  lockLabel.classList.toggle('fixed',!!fixed);
 }
 detail={pinned:!!fixed,floor:model.src.floor};
 schedule();
}
window.skeleton={
 async load(id){
  current=String(id);poseTimes={now:0};recording=null;model=null;cache=null;hover=-1;
  comparison.replaceChildren();estimated.disabled=true;pin.disabled=true;
  ctx.clearRect(0,0,cv.width,cv.height);lockLabel.textContent='';lockLabel.classList.remove('fixed');
  const data=await read(String(id));
  if(current!==String(id))return;
  recording=data;zoom=1;pan=[0,0];
  ids.forEach((key,i)=>{
   const option=follow.options[i+1];
   option.hidden=option.disabled=!recording.canonical.raw.src.p.includes(key);
  });
  if(follow.selectedOptions[0]?.disabled)follow.value='-1';
  refocus();
  selectVariant();
 },
 seek, refresh:schedule,
 focusSensor(name){
  const next=slots.indexOf(String(name).replace('_HAND','_CTRL'));
  if(next>=0&&next!==plotSlot){plotSlot=next;if(follow.value==='-1')refocus()}
 }
};
})();
