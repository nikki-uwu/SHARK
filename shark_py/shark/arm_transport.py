"""Bridge causal per-arm measurements into the normal background-heading actuator."""
import json
import math
import os
from typing import NamedTuple
import numpy as np
from numba import njit
from shark_py.shark import bg_reference_estimator as bgref
from shark_py.shark.arm_track import ArmTrack


class TransportArrays(NamedTuple):
    epoch: np.ndarray
    active: np.ndarray
    targets: np.ndarray
    variance: np.ndarray
    expiry: np.ndarray
    yaw: np.ndarray
    precision: np.ndarray
    frames: np.ndarray
    chest: np.ndarray
    frame_epochs: np.ndarray
    motion: np.ndarray
    chest_anchor: np.ndarray


@njit(cache=True, nogil=True)
def record_chest(history, bg, frame, yaw):
    index = frame % history.frames.size
    history.frames[index] = frame
    history.chest[index] = yaw
    for j,key in enumerate((bgref.BG_I_CURRENT_RC,bgref.BG_I_CURRENT_MOUNT_EPOCH,
                            bgref.BG_I_SOLVE_EPOCH,bgref.BG_I_RECENTER_EPOCH)):
        history.frame_epochs[index,j] = bg.ingest_i64[key]


@njit(cache=True,nogil=True)
def arm_inputs(history,bg,native_yaw,now,live_chest):
    mask=int(bg.pub_i64[bgref.BG_PI_ARM_MASK])
    if not (history.active[0] or history.active[1]):
        return native_yaw,bg.pub_lsp,mask,0,0
    for j,key in enumerate((bgref.BG_I_CURRENT_RC,bgref.BG_I_CURRENT_MOUNT_EPOCH,
                            bgref.BG_I_SOLVE_EPOCH,bgref.BG_I_RECENTER_EPOCH)):
        if history.epoch[j]!=bg.ingest_i64[key]:
            return native_yaw,bg.pub_lsp,mask,0,0
    seq=int(bg.ingest_i64[bgref.BG_I_WRITE_COMMIT_SEQ])
    if seq<=0:
        return native_yaw,bg.pub_lsp,mask,0,0
    ix=(seq-1)&bgref.RING_MASK
    flags=int(bg.ring_flags[ix])
    common=bgref.RFLAG_NAT_OK | (1<<2)
    if (flags&common)!=common or flags&(bgref.RFLAG_PAUSE|bgref.RFLAG_BAD_BASE|bgref.RFLAG_DISCONT):
        return native_yaw,bg.pub_lsp,mask,0,0
    history.yaw[:]=native_yaw
    history.precision[:]=bg.pub_lsp
    selected=0
    tracked_gap=0
    for side in range(2):
        slot=7+side
        need=(1<<slot)|(bgref.RFLAG_LHAND_OK|bgref.RFLAG_HAS_L_ARM if side==0 else bgref.RFLAG_RHAND_OK|bgref.RFLAG_HAS_R_ARM)
        frozen=bgref.RFLAG_LHAND_FROZEN if side==0 else bgref.RFLAG_RHAND_FROZEN
        if (flags&need)!=need or flags&frozen:
            history.active[side]=0
            continue
        if not history.active[side] or now>history.expiry[side]:
            continue
        selected |= 1<<side
        history.yaw[slot]=history.targets[side]
        history.precision[10*slot]=1./(max(1.e-6,history.variance[side])*(math.pi/180.)**2)
        if not (mask & (1<<side)) and bg.pub_obs[2]==bgref.OBS_UNOBSERVABLE:
            anchor_t,anchor_y,anchor_var=history.chest_anchor
            age=now-anchor_t
            if 0.<=age<=bgref.WINDOW_S:
                propagated=math.sqrt(anchor_var+0.70**2*age)
                disagreement=abs((anchor_y-live_chest+180.)%360.-180.)
                if propagated<=15. and disagreement+1.6448536269514722*propagated<=35.:
                    tracked_gap|=1<<side
    return history.yaw,history.precision,mask|selected,selected,tracked_gap


def bg_epoch(bg):
    return tuple(int(bg.ingest_i64[i]) for i in (bgref.BG_I_CURRENT_RC,bgref.BG_I_CURRENT_MOUNT_EPOCH,
          bgref.BG_I_SOLVE_EPOCH,bgref.BG_I_RECENTER_EPOCH))


class ArmTransport:
    def __init__(self, observer):
        self.observer=observer
        self.tracks=[ArmTrack(),ArmTrack()]
        self.generations=[None,None]
        self.native=[False,False]
        self.chest_history=[]
        self.force=[False,False]
        self.arrays=TransportArrays(np.full(4,-1,np.int64),np.zeros(2,np.uint8),np.zeros(2),np.ones(2),
                                   np.zeros(2),np.zeros(9),np.zeros(81),np.full(8192,-1,np.int64),
                                   np.zeros(8192),np.full((8192,4),-1,np.int64),np.zeros((2,4)),np.array([-np.inf,0.,np.inf]))
        self.last_frame=-1
        self.trace=os.environ.get("SHARK_ARM_TRACE")
        self.records=0

    def log(self,kind,**data):
        if self.trace:
            with open(self.trace,"a",encoding="utf-8") as file:
                file.write(json.dumps(dict(event=kind,**data),allow_nan=False)+"\n")

    def sync(self,bg,applied,frame,now,sim_now,published=None):
        history=self.arrays
        epoch=bg_epoch(bg)
        history.active[:]=0
        if not np.array_equal(history.epoch,epoch):
            self.chest_history.clear()
            history.chest_anchor[:]=[-np.inf,0.,np.inf]
        history.epoch[:]=epoch
        if published is not None and bg.pub_obs[2]!=bgref.OBS_UNOBSERVABLE and 0.<bg.pub_sig[2]<=15.:
            et=now-(sim_now-float(bg.pub_f64[bgref.BG_PF_T_PUB_SEC]))
            if math.isfinite(et+float(bg.pub_psi[2])) and et<=now and (not self.chest_history or et>self.chest_history[-1][0]):
                item=(et,float(bg.pub_psi[2]),float(bg.pub_sig[2])**2)
                self.chest_history.append(item)
                self.chest_history=[h for h in self.chest_history if h[0]>=now-1200.]
                history.chest_anchor[:]=item
        def chest(frames):
            ix=frames%history.frames.size
            ok=(history.frames[ix]==frames)&np.all(history.frame_epochs[ix]==epoch,axis=1)
            return np.where(ok,history.chest[ix],np.nan)

        reports=[]
        if frame>=0 and frame>=self.last_frame:
            reports=self.observer.poll(frame,epoch,chest)
            self.last_frame=frame
        for side,track in enumerate(self.tracks):
            generation=self.observer.side_generation[side]
            if track.epoch!=epoch or self.generations[side]!=generation or self.observer.side_floor[side]>track.since+1.e-6:
                track.reset(epoch,max(0.,self.observer.side_floor[side]))
                self.generations[side]=generation
                self.native[side]=False
                self.force[side]=False
                self.log("invalidate",t=now,side=side,epoch=epoch,generation=generation)
        for record in reports:
            side=record["side"]
            track=self.tracks[side]
            start,end=record["start_s"],record["end_s"]
            def uncertainty(t):
                prior=next((c for c in reversed(self.chest_history) if c[0]<=t),None)
                return (prior[2]+.70**2*(t-prior[0])) if prior is not None and t-prior[0]<=bgref.WINDOW_S else math.inf
            # A room-optical reference uses chest tilt but cancels yaw in both retrieval
            # and the angular measurement. Chest yaw propagation does not enter its
            # measurement variance. Absolute/gap actuation still checks chest authority.
            uses_chest_yaw = record["source"] != "optical_ray_recurrence"
            chest_var = min(.70**2*(end-start),uncertainty(start)+uncertainty(end)) if uses_chest_yaw else 0.
            variance_raw=record["variance_deg2"]
            adjusted=dict(record,variance_deg2=variance_raw+chest_var)
            if uses_chest_yaw and (uncertainty(end)>15.**2 or uncertainty(start)>15.**2):
                reason="chest_endpoint_unqualified"
            elif record["generation"]!=self.generations[side]:
                reason="generation"
            else:
                reason=track.observe(adjusted,now)
            self.records+=reason=="accepted"
            self.log("relative",t=now,reason=reason,chest_change_variance=chest_var,used_variance=adjusted["variance_deg2"],**record)
        for side,track in enumerate(self.tracks):
            k=7+side
            if published is not None:
                seq=int(bg.pub_i64[bgref.BG_PI_SOLVE_SEQ])
                rawmask=int(bg.pub_i64[bgref.BG_PI_ARM_MASK])
                was_native=self.native[side]
                valid=bool(published&(1<<side))
                eff=now-(sim_now-float(bg.pub_f64[bgref.BG_PF_T_PUB_SEC]))
                sigma=float(bg.pub_sig[k])
                if valid and self.observer.side_valid[side] and int(bg.pub_obs[k]) in (bgref.OBS_OBSERVED,bgref.OBS_BRIDGED):
                    result=track.absolute(epoch,seq,eff,now,float(bg.pub_psi[k]),sigma)
                    valid=result=="accepted"
                else:
                    result="source_unqualified" if valid else ("guard_hold" if rawmask&(1<<side) else "no_arm_publication")
                    valid=False
                if result=="obsolete":
                    self.force[side]=True
                    valid=self.native[side]
                else:
                    self.force[side]=False
                    self.native[side]=valid
                if not valid and result!="obsolete":
                    if rawmask&(1<<side):
                        # A veto or an unusable newly published level cannot authorize supplementation.
                        track.reset(epoch,max(now,self.observer.side_floor[side]))
                    elif was_native:
                        track.start_gap(now,float(applied[k]))
                self.log("absolute",t=now,side=side,epoch=epoch,generation=self.generations[side],
                         seq=seq,effective=eff,reason=result,raw=float(bg.pub_psi[k]),sigma=sigma,
                         applied=float(applied[k]),native_mask=rawmask,
                         gap_motion=history.motion[side].tolist())
            if not self.observer.side_valid[side] or not self.observer.side_fresh[side]:
                continue
            result=track.estimate(now,self.native[side])
            if result is None and self.force[side] and self.native[side] and track.anchor is not None:
                at,level,var=track.anchor
                result=dict(target=level,change=0.,absolute_variance=var,origin=at,mode="reject_older_absolute")
            if result is None:
                continue
            if self.native[side] and abs(result["change"])<1.e-6 and not self.force[side]:
                continue
            history.active[side]=1
            history.targets[side]=result["target"]
            history.variance[side]=result["absolute_variance"]
            history.expiry[side]=now+4.0 if self.native[side] else min(now+4.,track.last_available+11.5)
            self.log("target",t=now,side=side,epoch=epoch,generation=self.generations[side],chest_anchor=list(history.chest_anchor),
                     applied=float(applied[k]),native_mask=int(bg.pub_i64[bgref.BG_PI_ARM_MASK]),
                     gap_motion=history.motion[side].tolist(),**result)
