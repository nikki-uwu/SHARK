"""Causal relative arm-heading observations from native controller and upper arm poses."""
from collections import deque
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

def wrap(x):
    return (np.asarray(x)+180.)%360.-180.

def rot(q):
    good=np.isfinite(q).all(axis=1)&(np.linalg.norm(q,axis=1)>.9)
    q=q.copy()
    q[~good]=[0.,0.,0.,1.]
    return Rotation.from_quat(q).as_matrix(),good

def about_y(a):
    return Rotation.from_rotvec(np.column_stack((0.*a,np.radians(a),0.*a))).as_matrix()

class RelativeArmObservations:
    """Emit at most one difference per arm and completed 8 s block.

    Each source/target block can participate in only one emitted factor on its
    arm within the 10 min bank; neither old nor new arm heading is an input.
    """
    def __init__(self, records, bones):
        self.raw=records
        self.clock=self.raw["nano_time"]
        self.origin=int(self.clock[0])
        self.bones=bones
        self.epoch=None
        self.last_frame=-1
        self.next_block=0
        self.bank=[deque(maxlen=75),deque(maxlen=75)]
        self.used=[set(),set()]
        self.stats=[{},{}]
        self.side_generation=[0,0]
        self.side_valid=[False,False]
        self.side_floor=[-1.,-1.]
        self.last_changed_ns=[self.origin,self.origin]
        self.last_fresh_ns=[self.origin,self.origin]
        self.side_fresh=[False,False]
        self.health_frame=-1

    def count(self,side,key):
        row=self.stats[side]
        row[key]=row.get(key,0)+1

    def reset(self):
        for bank in self.bank:bank.clear()
        for ids in self.used:ids.clear()

    def invalidate_side(self,side,at_s):
        self.bank[side].clear()
        self.used[side].clear()
        self.side_generation[side]+=1
        self.side_valid[side]=False
        self.side_floor[side]=float(at_s)

    def advance_health(self,through):
        if through<=self.health_frame:return
        lo=self.health_frame+1
        idx=np.arange(lo,through+1,dtype=np.intp)
        prev=np.maximum(0,idx-1)
        fresh=self.raw[lo:through+1]
        previous=self.raw[max(0,lo-1):through]
        if lo==0:previous=np.concatenate((fresh[:1],previous))
        tt=fresh["nano_time"];dt=(tt-previous["nano_time"])*1.e-9
        flags=fresh["flags"]
        for side in range(2):
            hand=1+side;arm=7+side
            current=fresh["native"][:,hand];before=previous["native"][:,hand]
            changed=np.any(current["pos"]!=before["pos"],axis=1)|np.any(current["rot"]!=before["rot"],axis=1)
            latest=np.maximum.accumulate(np.where(changed,tt,self.last_changed_ns[side]))
            self.last_changed_ns[side]=int(latest[-1])
            ok=((flags&(1<<(12+hand)))!=0)&((flags&(1<<(15+arm)))!=0)&((flags&(1<<12))!=0)&((flags&(1<<17))!=0)&((flags&(1<<25))==0)
            recent=ok.copy()
            for age in [current["age_ms"],fresh["native"]["age_ms"][:,0],fresh["imu"]["age_ms"][:,arm],fresh["imu"]["age_ms"][:,2]]:
                # Connected hardware ages can be a few ms negative from recorder
                # scheduling; connection flags distinguish absent devices.
                recent &= np.isfinite(age)&(age>=-10)&(age<=50)
            latest_fresh=np.maximum.accumulate(np.where(recent,tt,self.last_fresh_ns[side]))
            self.last_fresh_ns[side]=int(latest_fresh[-1])
            self.side_fresh[side]=bool(recent[-1])
            ok &= (tt-latest_fresh<=400000000)&(tt-latest<=400000000)&np.isfinite(current["pos"]).all(axis=1)
            jumps=(np.linalg.norm(current["pos"]-before["pos"],axis=1)>np.maximum(.08,4.5*dt))|(dt>.25)|(fresh["reset_counter"]!=previous["reset_counter"])
            prior=np.r_[self.side_valid[side],ok[:-1]]
            for a in np.flatnonzero((ok!=prior)|jumps):
                when=float(tt[a]-self.origin)*1.e-9
                if prior[a] and (not ok[a] or jumps[a]):self.invalidate_side(side,when)
                if ok[a] and (not prior[a] or jumps[a]):self.side_floor[side]=when
            self.side_valid[side]=bool(ok[-1])
        self.health_frame=through

    def poll(self,through_frame,epoch_key,sample_chest_yaw):
        frame=int(through_frame)
        if frame<0:return []
        if frame>=len(self.raw):raise ValueError("through_frame exceeds recording")
        if frame<self.last_frame:raise ValueError("source frames must be monotonic")
        now=float(self.clock[frame]-self.origin)*1.e-9
        epoch=tuple(int(v) for v in epoch_key)
        if self.epoch!=epoch:
            # First call in a changed gauge identifies the first safe frame.
            self.reset()
            if self.epoch is not None:
                self.next_block=int(np.ceil(now/8.))
                for side in range(2):self.invalidate_side(side,now)
            self.epoch=epoch
        result=[]
        for block in range(self.next_block,int(np.floor((now+1.e-9)/8.))):
            start=8.*block
            end_ns=self.origin+int(round((start+8.)*1e9))
            end_frame=int(np.searchsorted(self.clock[:frame+1],end_ns,side="right")-1)
            self.advance_health(end_frame)
            grid=np.arange(-5,40,dtype=np.int64)*200000000+int(round(start*1e9))
            idx=np.searchsorted(self.clock[:frame+1],grid+self.origin,side='right')-1
            idx=np.maximum(0,idx)
            rt=(self.clock[idx]-self.origin)*1e-9
            rr=self.raw[idx]
            if np.ptp(rr["reset_counter"][5:]) or np.any(np.diff(rt[5:])<=0):
                self.reset();continue
            yaw=np.asarray(sample_chest_yaw(idx),float)
            if yaw.shape!=(len(idx),):raise ValueError("sample_chest_yaw requires one value per source index")
            by_side=self.features(rr,rt,yaw,block)
            for side,data in enumerate(by_side):
                self.count(side,"blocks")
                if data is None or not self.side_valid[side] or self.side_floor[side]>start:
                    self.count(side,"optical_or_imu_gap")
                    # An unobserved controller can be replaced, handed over or
                    # recentered. Avoid claiming continuity of the old history.
                    continue
                answer,reason=self.choose(data,side)
                self.count(side,reason)
                if answer is not None:
                    answer["epoch"]=epoch
                    answer["generation"]=self.side_generation[side]
                    answer["quality"]["generation"]=self.side_generation[side]
                    answer["available_s"]=start+8.
                    answer["unique_id"]=(epoch,side,answer["quality"]["source_block"],block,"revisit")
                    self.used[side].update([answer["quality"]["source_block"],block])
                    result.append(answer)
                self.bank[side].append(data)
                alive={v["block"] for v in self.bank[side]}
                self.used[side].intersection_update(alive)
        self.next_block=max(self.next_block,int(np.floor((now+1.e-9)/8.)))
        self.advance_health(frame)
        self.last_frame=frame
        return result

    def features(self,rows,t,yaw,block):
        imu,nat=rows["imu"],rows["native"]
        C,vc=rot(imu["adj_rot"][:,2]);C=about_y(np.where(np.isfinite(yaw),yaw,0.))@C
        H,vh=rot(nat["rot"][:,0])
        neck=nat["pos"][:,0]+self.bones["headShift"]*H[:,:,2]-self.bones["neckLength"]*H[:,:,1]
        heading=np.degrees(np.arctan2(C[:,0,2],C[:,2,2]))
        flags=rows["flags"];rc=rows["reset_counter"]
        bodyok=vc&vh&np.isfinite(yaw)&((flags&(1<<12))!=0)&((flags&(1<<17))!=0)&((flags&(1<<25))==0)
        bodyok&=(nat['age_ms'][:,0]>=-10)&(nat['age_ms'][:,0]<=50)&(imu['age_ms'][:,2]>=-10)&(imu['age_ms'][:,2]<=50)
        out=[]
        for side in range(2):
            k=7+side;n=1+side;uu,va=rot(imu["adj_rot"][:,k]);ctrl,vo=rot(nat["rot"][:,n])
            hand=nat["pos"][:,n];pos=np.einsum("nji,nj->ni",C,hand-neck)
            pos-=np.array([(1 if side else -1)*self.bones['shouldersWidth']/2.,-self.bones['shouldersDistance'],0.])
            range_m=np.linalg.norm(pos,axis=1)
            valid=bodyok&va&vo&((flags&(1<<(12+n)))!=0)&((flags&(1<<(15+k)))!=0)
            valid&=(imu['age_ms'][:,k]>=-10)&(imu['age_ms'][:,k]<=50)&(nat['age_ms'][:,n]>=-10)&(nat['age_ms'][:,n]<=50)
            valid&=np.isfinite(pos).all(axis=1)&(range_m>.10)&(range_m<self.bones['upperArmLength']+self.bones['lowerArmLength']+.20)
            same=np.r_[False,(np.diff(hand,axis=0)==0).all(axis=1)&(np.diff(nat['rot'][:,n],axis=0)==0).all(axis=1)]
            since=t-t[np.maximum.accumulate(np.where(~same,np.arange(len(t)),0))]
            valid&=(since<.4)
            # Refuse continuity across a single 8 s block with >1 s of bad source frames.
            bad=np.flatnonzero(valid[5:])
            if not len(bad) or np.max(np.diff(np.r_[-1,bad,40]))>6:out.append(None);continue
            prev=valid[:-5]&(rc[:-5]==rc[5:])
            ok=valid[5:]&prev
            cur=pos[5:];cq=Rotation.from_matrix(C.transpose(0,2,1)@ctrl).as_quat()
            out.append(dict(block=block,rc=int(rc[-1]),t=t[5:],valid=ok,pos=cur,cq=cq[5:],grav=uu[5:,1,:],
                            chestup=C[5:,1,:],height=nat['pos'][5:,0,1],travel=cur-pos[:-5],
                            body=about_y(-heading[5:])@uu[5:],room=hand[5:]))
        return out

    def choose(self,current,side):
        unused=[s for s in self.bank[side] if s["block"] not in self.used[side]
                and 3<=current["block"]-s["block"]<=75 and s['rc']==current['rc']]
        if not unused:return None,"no_unused_history"
        # Query only earlier completed blocks using yaw-invariant optical position,
        # controller attitude, gravity, previous hand path and body orientation.
        old={k:np.concatenate([s[k] for s in unused]) for k in ('pos','valid','cq','grav','chestup','height','travel','body','t')}
        good=np.flatnonzero(old['valid']);test=np.flatnonzero(current['valid'])
        if len(good)<3 or len(test)<3:return None,"few_valid_samples"
        tree=cKDTree(old['pos'][good]);best={}
        for i,nn in zip(test,tree.query_ball_point(current['pos'][test],.04)):
            j=good[nn]
            if not len(j):continue
            dot_g=old['grav'][j]@current['grav'][i];dot_q=abs(old['cq'][j]@current['cq'][i])
            path=np.linalg.norm(old['travel'][j]-current['travel'][i],axis=1)
            keep=((dot_g>=np.cos(np.deg2rad(5)))&(dot_q>=np.cos(np.deg2rad(6)))&
                  ((old['chestup'][j]@current['chestup'][i])>=np.cos(np.deg2rad(5)))&
                  (abs(old['height'][j]-current['height'][i])<=.10)&(path<=.04))
            j=j[keep]
            if not len(j):continue
            s=np.square(np.linalg.norm(old['pos'][j]-current['pos'][i],axis=1)/.04)
            s+=(np.rad2deg(np.arccos(np.clip(dot_g[keep],-1,1)))/5.)**2
            s+=(2*np.rad2deg(np.arccos(np.clip(dot_q[keep],-1,1)))/12.)**2+(path[keep]/.04)**2
            for b in np.unique(j//40):
                wh=np.flatnonzero(j//40==b);p=wh[np.argmin(s[wh])]
                best.setdefault(int(b),[]).append((i,int(j[p]),float(s[p])))
        options=[]
        for b,pairs in best.items():
            if len(pairs)<3:continue
            ii,jj,cost=np.array(pairs).T;ii=ii.astype(int);jj=jj.astype(int)
            if len(np.unique(jj))<3:continue
            rel=old['body'][jj]@current['body'][ii].transpose(0,2,1)
            angle=np.degrees(np.arctan2(rel[:,0,2]-rel[:,2,0],rel[:,0,0]+rel[:,2,2]))
            center=angle[0];angle=center+wrap(angle-center)
            value=float(np.median(angle));scatter=float(1.4826*np.median(abs(angle-value)))
            if np.percentile(angle,90)-np.percentile(angle,10)>10.:continue
            source_block=unused[b]['block']
            # Rank by the match geometry and distribution of independent samples,
            # never by the estimated correction magnitude or its sign.
            coverage=min(len(np.unique(ii)),len(np.unique(jj)))
            geom=float(np.median(cost))
            rank=geom+1./np.sqrt(coverage)
            st,et=old['t'][jj],current['t'][ii]
            variance=5.**2*(1.+geom)+scatter**2
            options.append((rank,dict(side=side,source="recurrent_optical_pose",start_s=float(np.median(st)),
                 end_s=float(np.median(et)),signed_required_delta_deg=float(wrap(value)),variance_deg2=float(variance),
                 quality=dict(source_block=source_block,target_block=current["block"],start_span_s=[float(st.min()),float(st.max())],
                 end_span_s=[float(et.min()),float(et.max())],n_pairs=coverage,geometry_cost=geom,within_pair_mad_deg=scatter,
                 block_ids=[source_block,current['block']]))))
        if not options:return None,"no_consistent_pose_match"
        return min(options,key=lambda o:o[0])[1],"emitted"
