"""Export Raw FK and display-only foot pinning from the same V2 calibration.

Both dimension sets share a single calibration. Only the optional display fit
changes poses. It never writes into the pipeline, recordings, or profile.
"""
import base64
import json
from pathlib import Path
import sys

from viewer_pipeline import DEFAULT_IDS, FINAL, HERE, PROJECT, RECORDINGS, USER_IDS, solve, solver_id
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from contact_fit import chain, fit, lp, rot
import pipeline_r1_r12 as _p12
import r8_body_legs_solve as _r8
import r9_arms_solve as _r9
import r12_strap_offsets_obs as _r12
for _mod in (_p12, _r8, _r9, _r12):
    assert Path(_mod.__file__).resolve().parent == FINAL.resolve(), f"Unexpected module path: {_mod}"
from pipeline_r1_r12 import load_canonical_bones_m
from r8_body_legs_solve import compute_body_fk, _rot_y_mat_batch, _curved_spine_deltas_rad
from r9_arms_solve import _apply_ksta_lag_batch, _eval_scurve_delta
from r12_strap_offsets_obs import _get_slot_world_transform

SLOTS = ('HIP','WAIST','CHEST','L_TH','R_TH','L_SH','R_SH','L_UA','R_UA')
OPT = ('HEAD','L_CTRL','R_CTRL')
norm = lambda x: np.linalg.norm(x, axis=-1)
apply_rot = lambda r, p: np.einsum('...ij,...j->...i',r,p)
T = lambda a: a.swapaxes(-1,-2)
def unit(v):
    return v / np.maximum(norm(v)[...,None], 1e-10)

def collect(pipe, six=False):
    # The server shares this same solve with all other tab exporters.
    # Interpolate unsupported rows on a private display copy only.
    t = pipe['t_grid_s']
    assert np.allclose(t, np.arange(len(t))/100, atol=1e-6)
    r8, r9, r12 = pipe['r8_final'],pipe['r9_final'],pipe['r12']
    geom = {k:dict(v) for k,v in pipe['copies']['geom'].items()}
    pipe = {**pipe, 'copies':{**pipe['copies'], 'geom':geom}}
    # Keep fixed bit positions for the viewer even when a board is absent.
    valid = np.zeros((len(t), len(SLOTS + OPT)), dtype=bool)
    support = np.zeros_like(valid)
    for j,s in enumerate(SLOTS + OPT):
        if six and (s not in geom or s in ('WAIST','L_UA','R_UA')):
            continue
        g = geom[s]
        valid[:,j] = g['observed_mask']
        support[:,j] = valid[:,j] | g['bridged_mask']
        mask = support[:,j]
        if six and s in OPT[1:] and not mask.any():
            continue
        if np.all(mask):
            continue
        g['R_so3'] = g['R_so3'].copy()
        if s in OPT:
            g['pos_xyz_m'] = g['pos_xyz_m'].copy()
        tv = t[mask]
        missing = np.clip(t[~mask], tv[0], tv[-1])
        g['R_so3'][~mask] = Slerp(tv,Rotation.from_matrix(g['R_so3'][mask]))(missing).as_matrix()
        if s in OPT:
            for a in range(3):
                g['pos_xyz_m'][~mask,a] = np.interp(missing,tv,g['pos_xyz_m'][mask,a])
    if six:
        return dict(t=t, pipe=pipe, valid=valid, floor=float(r8['y_floor_m']),
                    yaw=float(r8['psi_body0_rad']), sections=([],None,None))
    fk = compute_body_fk(pipe, r8)
    imu, board, acc = [], [], []
    for s in SLOTS:
        right, ang, stand = _get_slot_world_transform(pipe,r8,r9,s)
        physical = _rot_y_mat_batch(ang, geom[s]['R_so3'])
        board.append(physical)
        imu.append(physical @ stand.T @ right)
        acc.append(_rot_y_mat_batch(ang,geom[s]['lin_acc'][:,:,None])[:,:,0])
    R = np.stack(imu,axis=1)
    for j,s in enumerate(SLOTS[:7]):
        assert np.allclose(R[:,j], fk['R_world'][s])
    optR = np.stack([geom[s]['R_so3'] for s in OPT],axis=1)
    optP = np.stack([geom[s]['pos_xyz_m'] for s in OPT],axis=1)
    _,_,lumbar = _curved_spine_deltas_rad(optR[:,0],R[:,0],R[:,1],R[:,2])
    # R12 gives chest-to-waist lever coordinates measured at the chest/waist
    # junction. Preserve these across length changes, not a neck-relative offset.
    straps = r12['straps']
    offsets = np.stack([-straps[e]['u_c_m'] for e in ('WAIST_HIP','CHEST_WAIST')]
         + [-straps['CHEST_WAIST']['u_p_m']]
         + [-straps[e]['u_c_m'] for e in ('HIP_L_TH','HIP_R_TH','L_TH_L_SH','R_TH_R_SH','CHEST_L_UA','CHEST_R_UA')])
    return dict(t=t, R=R, board=np.stack(board,axis=1),acc=np.stack(acc,axis=1),
                optR=optR, optP=optP, valid=valid, support=support, lumbar=lumbar,
                offsets=offsets, floor=float(r8['y_floor_m']), yaw=float(r8['psi_body0_rad']),
                bow=float(r8.get('coronal_bow_rad',0.0)), arms=r9, pipe=pipe)


def sections(id, d):
    """Reuse annotated planted windows. Else display only sustained bilateral R5 support."""
    path = PROJECT/'etalon/timelines'/(RECORDINGS[id].stem+'.timeline.json')
    segments = json.loads(path.read_text(encoding='utf-8-sig'))['segments'] if path.exists() else []
    t = d['t']
    active = np.zeros(len(t),bool)
    still = np.zeros_like(active)
    for seg in segments:
        name = seg['label']
        part = (t >= seg['t0_s']) & (t < seg['t1_s'])
        if any(s in name for s in ('stand_', 'ski_squat', 'hip_circles', 'head_', 'arm_elbow_bends', 'arm_curls')):
            active |= part
        if 'stand_' in name:
            still |= part
    windows = np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)
    if len(windows) and all(still[a:b].any() for a,b in windows):
        return windows, still, "Timeline"
    # No reliable planted annotations. This criterion applies to visualization only.
    r5 = d['pipe']['r5']
    active = (r5['pivot_fixed_L_w'] > .5) & (r5['pivot_fixed_R_w'] > .5)
    still = active & (r5['quiet_stand_w'] > .5)
    windows = np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)
    # Allow enough time for a 0.4 s transition on each side.
    keep = [(a,b) for a,b in windows if b-a >= 80 and still[a:b].any()]
    return keep, still, "R5 bilateral support"


def anchors(d,b,pinned):
    t=d['t']; n=len(t)
    h=b['hipLength']; w=b['waistLength']; c=b['upperChestLength']+b['chestLength']
    # Segment positions follow the calibrated SHARK v4.0 centerline, including lumbar bend.
    rawR=d['R'].copy()
    rawR[:,1] = rawR[:,1] @ Rotation.from_rotvec(d['lumbar'][:,None]*[1.,0.,0.]).as_matrix()
    head=d['optP'][:,0].copy()
    C=np.zeros((9,8,3))
    C[:,7]=[0,-b['neckLength'],b['headShift']]
    C[:,2,1]=-c; C[:,1,1]=-w; C[:,0,1]=-h
    off=d['offsets']
    C[0,0]=off[0]
    C[1,0]=0; C[1,1]=off[1]
    C[2,:3]=0; C[2,2]=off[2]-[0,c,0]
    for j in (0,1):
        ids=[3+j,5+j,7+j]
        C[ids,0,0]=(j-.5)*b['hipsWidth']
        C[3+j,3+j]=off[3+j]
        C[[5+j,7+j],3+j,1]=-b['upperLegLength']
        C[5+j,5+j]=off[5+j]
        C[7+j,5+j,1]=-d['l_ti']*np.cos(d['bow'])
        C[7+j,5+j,0]=(2*j-1)*d['l_ti']*np.sin(d['bow'])
    M=np.concatenate([rawR[:,:7],d['optR'][:,:1]],axis=1)
    if not pinned:
        return head,M,M,chain(head,M,C),d['floor'],[],np.zeros(n),M[:,5:7,:,2]
    windows,still,_ = d['sections']
    # Match the scope17 multi-body fit. Exclude invalid IMU rows from the
    # acceleration comparison. Interpolate through gaps only for filter input.
    acc=d['acc'].copy()
    for j in range(7):
        good=np.isfinite(acc[:,j]).all(1)&d['support'][:,j]
        for k in range(3):acc[~good,j,k]=np.interp(t[~good],t[good],acc[good,j,k])
    cfg={'R':rawR,'optR':d['optR'],'head':head,'stand':still,'valid':d['valid'][:,:9],
         'optvalid':d['valid'][:,9:],'meas':lp(acc[:,:7])}
    pivots=chain(head, M, C)[:,7:]
    floor=float(np.median(pivots[still,:,1])-d['h_ank'])
    blendM=M.copy(); blendH=head.copy(); w_pin=np.zeros(n)
    shoedir=M[:,5:7,:,2].copy()
    for index,(a,z) in enumerate(windows):
        active=(np.arange(n)>=a)&(np.arange(n)<z)
        cfg.update(active=active,contact=active)
        fitted,site,logs,dh=fit(cfg,C,floor+d['h_ank'])
        if not np.isfinite(logs[-1][1]) or logs[-1][1] >= .00004:
            raise ValueError(f'Foot fit did not converge at {t[a]:.2f}s')
        delta=Rotation.from_matrix((T(M[active])@fitted).reshape(-1,3,3)).as_rotvec().reshape(-1,8,3)
        idx=np.clip(np.arange(n)-a,0,z-a-1)
        w0=np.clip(1.-np.maximum(a-np.arange(n),np.arange(n)-z+1)/40,0,1)
        # Do not let the release tail of a fit move an adjacent planted window.
        if index:
            w0[:windows[index-1][1]]=0
        if index+1<len(windows):
            w0[windows[index+1][0]:]=0
        weight=w0*w0*(3-2*w0)
        blendM=blendM@rot(delta[idx]*weight[:,None,None])
        blendH+=dh[idx]*weight[:,None]
        w_pin+=weight
        zdir=M[still&active,5:7,:,2].mean(0); zdir[:,1]=0
        shoedir=unit(shoedir*(1-weight[:,None,None])+unit(zdir)*weight[:,None,None])
    return blendH,blendM,M,chain(blendH,blendM,C),floor,windows,w_pin,shoedir

def place_trackers(id, d, pos, p, q):
    """Keep each complete signed lever in its original frame and at its own joint."""
    # These are the solved board locations used by the constrained viewer fit.
    # T0 starts at waist (WAIST_HIP); do not substitute a height from HIP_TH.
    for j in range(5):
        p['T'+str(j)] = pos[:,j]

    # fit.py:109-113 fits sensor acceleration = R_board'' @ pivot_to_board
    # plus a constant bias during a planted bend. Its vectors are in PCB axes.
    # The two Dec 27 clips are inside one wear. Dec 26 AM has a separate fit.
    wear={'042358':'042342','042708':'042342','223204':'223130','225949':'225949'}.get(id)
    evidence=PROJECT/'to_delete/microscope_recovery_20261227/solve/legs/direct.json'
    fitted=json.loads(evidence.read_text(encoding='utf-8')).get(wear) if wear and evidence.exists() else None
    sources={'pivotWear':wear,'pivotToBoardLocal_m':{},'kneeToBoardSegment_m':{},
             'independentPivotLengths_m':{},'pivotLength_m':float(d['l_ti'])}
    for j,side in enumerate('LR'):
        arm_key='T'+str(j+7)
        if 'shoulder'+side in p:
            p[arm_key]=p['shoulder'+side]+apply_rot(d['R'][:,7+j],d['offsets'][7+j])
        ankle_key='T'+str(j+5)
        if not fitted:
            # There is no independent bend study for this wear. Only draw R12.
            p[ankle_key]=pos[:,5+j]
            continue
        local=np.asarray(fitted[side]['vectors_cm'][12:15],dtype=float)/100.
        if local.shape != (3,) or not np.isfinite(local).all():
            raise ValueError(f'Missing fitted {side} pivot offset for wear {wear}')
        p[ankle_key]=p['pivot'+side]+apply_rot(q[ankle_key],local)
        # Retain both estimates. Only R12's knee lever enters the constraint fit.
        p['kneeFit'+side]=pos[:,5+j]
        sources['independentPivotLengths_m'][side]=float(fitted[side]['lengths_cm'][1])/100.
        sources['pivotToBoardLocal_m'][side]=local.tolist()
        sources['kneeToBoardSegment_m'][side]=d['offsets'][5+j].tolist()
    return sources

def pose(id,d,b,pinned):
    H,M,ref,pos,floor,windows,w,shoedir=anchors(d,b,pinned)
    n=len(H)
    # Take raw FK straight from V2, swapping only the dimension parameters.
    # Pinning, when requested, is a separate fit in a display-only stream.
    if not pinned:
        r8 = dict(d['pipe']['r8_final'],bones_m=b,h_ank_m=d['h_ank'],
                  l_ti_m=d['l_ti'],foot_shift_m=b['footShift'])
        fk = compute_body_fk(d['pipe'],r8)['joints_m']
    p={'head':H,'headPivot':H+b['headShift']*M[:,7,:,2]}
    p['neck']=p['headPivot']-b['neckLength']*M[:,7,:,1]
    p['upperChest']=p['neck']-b['upperChestLength']*M[:,2,:,1]
    p['chest']=p['upperChest']-b['chestLength']*M[:,2,:,1]
    p['waist']=p['chest']-b['waistLength']*M[:,1,:,1]
    p['hip']=p['waist']-b['hipLength']*M[:,0,:,1]
    bones=[('head','headPivot'),('headPivot','neck'),('neck','upperChest'),('upperChest','chest'),('chest','waist'),('waist','hip')]
    q={'head':d['optR'][:,0], 'controllerL':d['optR'][:,1], 'controllerR':d['optR'][:,2]}
    for j in range(9):
        key='T'+str(j)
        if j<7:
            q[key]=M[:,j]@T(ref[:,j])@d['board'][:,j]
        else:
            q[key]=d['board'][:,j]
    records=[]
    for a,z in windows:
        pivots=pos[a:z,7:]
        assert np.ptp(pivots,axis=0).max()<.0001
        records.append([int(a),int(z),pivots.mean((0,1)).tolist()])
    for j,s in enumerate('LR'):
        p['hip'+s]=p['hip']+(j-.5)*b['hipsWidth']*M[:,0,:,0]
        p['knee'+s]=p['hip'+s]-b['upperLegLength']*M[:,3+j,:,1]
        p['pivot'+s]=pos[:,7+j]
        assert np.max(abs(norm(p['knee'+s]-p['pivot'+s])-d['l_ti']))<1e-6
        # The sole marker follows the V2 sole (pivot height minus h_ank).
        # Without foot trackers the toe direction is an illustrative projection.
        sole=p['pivot'+s]-b['footShift']*shoedir[:,j]
        sole[:,1]=p['pivot'+s][:,1]-d['h_ank']
        if not pinned:
            np.testing.assert_allclose(p['hip'],fk['hip'],atol=1.e-7)
            np.testing.assert_allclose(p['knee'+s],fk['knee_'+s],atol=1.e-7)
            np.testing.assert_allclose(sole,fk['sole_'+s],atol=1.e-7)
            sole=fk['sole_'+s]
        p['ankle'+s]=sole
        p['foot'+s]=sole-b['footLength']*unit(shoedir[:,j]*[1.,0.,1.])
        for a,z in windows:
            for tag in ('foot','ankle'):
                foot=p[tag+s][a:z]
                assert np.ptp(foot,axis=0).max()<.0001
                assert np.max(abs(foot[:,1]-floor)) < .0001
                # Exactly one packed location per fixed foot to avoid rounding chatter.
                foot[:]=foot.mean(0)
            p['pivot'+s][a:z]=p['pivot'+s][a:z].mean(0)
        p['controller'+s]=d['optP'][:,j+1]
        bones.extend([('hip','hip'+s),('hip'+s,'knee'+s),('knee'+s,'pivot'+s),
                      ('pivot'+s,'ankle'+s),('ankle'+s,'foot'+s)])
        arm=d['arms'].get(s) if isinstance(d.get('arms'),dict) else None
        if isinstance(arm,dict) and arm.get('solved'):
            chest=M[:,2]
            k_sta=arm.get('k_sta')
            axis=_apply_ksta_lag_batch(d['R'][:,7+j],chest[:,:,1],float(0.0 if k_sta is None else k_sta))
            ctx=dict(sign=2*j-1,u_ch_x_G=chest[:,:,0],u_ch_y_G=chest[:,:,1],u_ch_z_G=chest[:,:,2])
            scurve=arm.get('scurve_m')
            motion=_eval_scurve_delta(ctx,axis,**scurve) if isinstance(scurve,dict) and scurve else 0.0
            sh_z=arm.get('shoulders_z_m')
            sh_z_val=0.0 if sh_z is None else float(sh_z)
            p['shoulder'+s]=(p['neck']+(j-.5)*b['shouldersWidth']*chest[:,:,0]
                             -b['shouldersDistance']*chest[:,:,1]+sh_z_val*chest[:,:,2]+motion)
            p['elbow'+s]=p['shoulder'+s]-b['upperArmLength']*axis
            g_el=arm.get('g_ctrl_to_el_m')
            g_el_vec=np.zeros(3,dtype=float) if g_el is None else np.asarray(g_el,dtype=float)
            grip_vec=apply_rot(q['controller'+s],-g_el_vec)
            p['pred'+s]=p['elbow'+s]+grip_vec
            p['wrist'+s]=p['elbow'+s]+b['lowerArmLength']*unit(grip_vec)
            bones.extend([('neck','shoulder'+s),('shoulder'+s,'elbow'+s),('elbow'+s,'wrist'+s)])
    return pack_pose(d,p,q,bones,floor,records,place_trackers(id,d,pos,p,q))


def pack_pose(d,p,q,bones,floor,records,ankle_sources):
    n=len(d['t'])
    pts=np.column_stack(list(p.values()))
    quat=Rotation.from_matrix(np.stack(list(q.values()),axis=1).reshape(-1,3,3)).as_quat().reshape(n,-1)
    assert np.isfinite(pts).all() and np.isfinite(quat).all()
    flag=(~d['valid']).astype(int)@(1<<np.arange(12))
    scale=min(10000,int(32766/max(np.max(abs(pts)),1.0)))
    assert np.max(abs(pts))*scale<32767
    codes=np.column_stack([np.rint(pts*scale),np.rint(quat*32767),flag]).astype('<i2')
    pack=dict(p=list(p),q=list(q),n=n,hz=100,scale=scale,bones=bones,stride=codes.shape[1],floor=floor,locks=records,yaw=float(d['yaw']),
              ankleSources=ankle_sources, data=base64.b64encode(codes.tobytes()).decode())
    return pack


def six_pose(d,b):
    """Unpinned six-board FK. The waist joint comes from V2's WAIST_EFF."""
    pipe=d['pipe']
    r8=dict(pipe['r8_final'],bones_m=b,h_ank_m=d['h_ank'],
            l_ti_m=d['l_ti'],foot_shift_m=b['footShift'])
    geom=pipe['copies']['geom']
    fk=compute_body_fk(pipe,r8)
    joints,R=fk['joints_m'],fk['R_world']
    p={k:joints[k] for k in ('head','neck','chest','waist','hip')}
    q={'head':fk['R_hmd']}
    p['headPivot']=p['head']+b['headShift']*q['head'][:,:,2]
    p['upperChest']=p['neck']-b['upperChestLength']*R['CHEST'][:,:,1]
    spine=['head','headPivot','neck','upperChest','chest','waist','hip']
    bones=list(zip(spine,spine[1:]))
    straps=pipe['r12']['straps']

    def board(slot, position):
        idx=SLOTS.index(slot)
        if not d['valid'][:,idx].any() or not np.isfinite(position).all():
            return
        key='T'+str(idx)
        _,yaw,_=_get_slot_world_transform(pipe,r8,None,slot)
        p[key]=position
        q[key]=_rot_y_mat_batch(yaw,geom[slot]['R_so3'])

    # Use known FK joints as anchors. CHEST_HIP alone does not locate a
    # unique anatomical junction across the untracked waist.
    neck=r8['u_edges_m'].get(('HEAD','CHEST'))
    if neck is not None:
        board('CHEST',p['neck']-apply_rot(R['CHEST'],neck[1]))
    hip_sites=[]
    for j,s in enumerate('LR'):
        th,sh=s+'_TH',s+'_SH'
        hip,knee=joints['hip_'+s],joints['knee_'+s]
        shoe=R[sh][:,:,2]
        p['hip'+s],p['knee'+s]=hip,knee
        p['pivot'+s]=joints['ankle_'+s]+b['footShift']*shoe
        p['ankle'+s]=joints['sole_'+s]
        p['foot'+s]=p['ankle'+s]-b['footLength']*unit(shoe*[1.,0.,1.])
        leg=['hip','hip'+s,'knee'+s,'pivot'+s,'ankle'+s,'foot'+s]
        bones.extend(zip(leg,leg[1:]))
        if d['valid'][:,10+j].any():
            ctrl=geom[s+'_CTRL']
            p['controller'+s],q['controller'+s]=ctrl['pos_xyz_m'],ctrl['R_so3']
        upper=straps.get('HIP_'+th)
        if upper is not None:
            hip_sites.append(hip-apply_rot(R['HIP'],upper['u_p_m']))
            board(th,hip-apply_rot(R[th],upper['u_c_m']))
        lower=straps.get(th+'_'+sh)
        if lower is not None:
            board(sh,knee-apply_rot(R[sh],lower['u_c_m']))
    if hip_sites:
        board('HIP',np.mean(hip_sites,axis=0))
    return pack_pose(d,p,q,bones,d['floor'],[],{})


def export_for_viewer(id, pipe, out_dir):
    six=id in USER_IDS
    d=collect(pipe,six)
    if not six:
        d['sections']=sections(id,d)
    r8=pipe['r8_final']
    canonical=load_canonical_bones_m(USER_IDS.get(id,'nikki'))
    setup=six or RECORDINGS[id].name.startswith('autocalib_setup_')
    if setup != (r8['mode']=='fts'):
        raise ValueError(f'{id} calibration mode does not match the recording')
    estimated=pipe['bones_m'] if setup else None
    if six:
        # R8 supplies fallback arm ratios even when no arm tracker was worn.
        estimated={k:estimated[k] for k in ('headShift','neckLength','upperChestLength',
                   'chestLength','waistLength','hipLength','hipsWidth','upperLegLength',
                   'lowerLegLength','footShift','footLength')}
    dimensions={'canonical':canonical,'estimated':estimated}
    variants={}
    for name,b in dimensions.items():
        if b is None:
            continue
        h_ank=(_r8._DEFAULT_H_ANK_RATIO*b['lowerLegLength']
               if name=='canonical' else float(r8['h_ank_m']))
        length=b['lowerLegLength']-h_ank if name=='canonical' else float(r8['l_ti_m'])
        geometry=dict(d,h_ank=h_ank,l_ti=length)
        variants[name]={'raw':six_pose(geometry,b) if six else pose(id,geometry,b,False)}
        if len(d['sections'][0]):
            try:
                variants[name]['pin']=pose(id,geometry,b,True)
            except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError) as error:
                print(f'{id} {name} - pin unavailable: {error}',flush=True)
    pack=dict(source='unified_proportions_and_mounting',solver=solver_id(),dimensions=dimensions,
              pinSource=d['sections'][2],floor=d['floor'],variants=variants)
    if six:
        pack['sixBoard']=True
    target=Path(out_dir)/'models'/('pose-'+id+'.js')
    target.parent.mkdir(exist_ok=True,parents=True)
    pending=target.with_suffix('.pending')
    pending.write_text('window.sharkPoses["'+id+'"]='+json.dumps(pack,separators=(',',':'),allow_nan=False)+';\n',encoding='ascii')
    pending.replace(target)
    print(id,'model frames',len(d['t']),'locks',len(d['sections'][0]),'bytes',target.stat().st_size,flush=True)


def _build(key):
    export_for_viewer(key,solve(key),HERE)


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    keys = sys.argv[1:] or DEFAULT_IDS
    if len(keys)==1:
        _build(keys[0])
    else:
        with ProcessPoolExecutor(max_workers=len(keys)) as pool:
            list(pool.map(_build,keys))
