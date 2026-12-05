"""Room-optical yaw gauge for recurring arm poses; no chest yaw enters the feature frame."""
import numpy as np
if __package__:
    from .relative_observations import RelativeArmObservations,rot,wrap
    from .shared_donor import SharedDonorObservations
else:
    from relative_observations import RelativeArmObservations,rot,wrap
    from shared_donor import SharedDonorObservations

class OpticalRayGauge:
    # Frozen matcher tolerances are 4 cm location and 12 deg controller attitude.
    # An optical ray shorter than this does not meet that angular resolution.
    min_horizontal_ray=.04/np.tan(np.deg2rad(12.))

    def features(self,rows,t,yaw,block):
        native=rows['native'];imu=rows['imu']
        head,_=rot(native['rot'][:,0])
        neck=native['pos'][:,0]+self.bones['headShift']*head[:,:,2]-self.bones['neckLength']*head[:,:,1]
        chest,_=rot(imu['adj_rot'][:,2])
        chest_heading=np.degrees(np.arctan2(chest[:,0,2],chest[:,2,2]))
        sides=[]
        for side in range(2):
            ray=native['pos'][:,1+side]-neck
            radius=np.linalg.norm(ray[:,[0,2]],axis=1)
            bearing=np.degrees(np.arctan2(ray[:,0],ray[:,2]))
            # First cancel world yaw of the measured chest. Its gravity-relative
            # tilt remains observable. Then orient this local frame with an
            # actually measured optical direction. No current/past arm angle,
            # native chest correction, or head gaze supplies room heading.
            lifted=wrap(bearing-chest_heading)
            d=super().features(rows,t,lifted,block)[side]
            if d is not None:
                d['valid'] &= (radius[5:]>=self.min_horizontal_ray)&(radius[:-5]>=self.min_horizontal_ray)
                d['ray_radius']=radius[5:]
                other=native['pos'][:,2-side]-neck
                d['other_radius']=np.linalg.norm(other[:,[0,2]],axis=1)[5:]
                d['other_vs_ray']=wrap(np.degrees(np.arctan2(other[:,0],other[:,2]))-bearing)[5:]
                d['other_height']=other[5:,1]
                of=native['age_ms'][:,2-side]
                d['other_ok']=((rows['flags'][5:]&(1<<(14-side)))!=0)&(of[5:]>=-10)&(of[5:]<=50)&(d['other_radius']>=self.min_horizontal_ray)
            sides.append(d)
        return sides

    def choose(self,current,side):
        result,reason=super().choose(current,side)
        if result is None:return result,reason
        q=result['quality'];old=next(v for v in self.bank[side] if v['block']==q['source_block'])
        def limits(d,rng):
            sel=(d['t']>=rng[0])&(d['t']<=rng[1])&d['valid']
            return sel
        a=limits(old,q['start_span_s']);b=limits(current,q['end_span_s'])
        L=min(float(np.median(old['ray_radius'][a])),float(np.median(current['ray_radius'][b])))
        U=self.bones['upperArmLength']*min(float(np.median(np.sqrt(np.maximum(0,1-s['grav'][m,1]**2)))) for s,m in ((old,a),(current,b)))
        rayfloor=float(np.rad2deg(np.arctan2(.04,L)))
        armfloor=float(np.rad2deg(np.arctan2(.03,U)))
        base=result['variance_deg2'];result['variance_deg2']=max(base,rayfloor**2,armfloor**2)
        q.update(optical_ray_m=L,source_horizontal_arm_lever_m=self.bones['upperArmLength']*float(np.median(np.sqrt(np.maximum(0,1-old['grav'][a,1]**2)))),
                 target_horizontal_arm_lever_m=self.bones['upperArmLength']*float(np.median(np.sqrt(np.maximum(0,1-current['grav'][b,1]**2)))),
                 ray_floor_deg=rayfloor,arm_floor_deg=armfloor,original_variance_deg2=base,adjusted_variance_deg2=result['variance_deg2'])
        # Independent second-hand agreement is reported when that hand's own
        # radius/height also repeat. No ordinary one-hand observation requires it.
        ao=a&old['other_ok'];bo=b&current['other_ok']
        q['second_hand_comparable']=False
        if ao.sum()>=3 and bo.sum()>=3:
            dlen=abs(np.median(old['other_radius'][ao])-np.median(current['other_radius'][bo]))
            dh=abs(np.median(old['other_height'][ao])-np.median(current['other_height'][bo]))
            if dlen<=.04 and dh<=.04:
                q['second_hand_comparable']=True
                def cm(v):
                    pivot=v[0]
                    return pivot+np.median(wrap(v-pivot))
                q['second_hand_disagreement_deg']=float(wrap(cm(current['other_vs_ray'][bo])-cm(old['other_vs_ray'][ao])))
        result['source']='optical_ray_recurrence'
        return result,reason

class OpticalRayArmObservations(OpticalRayGauge,RelativeArmObservations):
    """Use each source and target block at most once per side."""

class OpticalRaySharedObservations(OpticalRayGauge,SharedDonorObservations):
    """Preserve donor-family replacement semantics, entirely in the optical gauge."""
