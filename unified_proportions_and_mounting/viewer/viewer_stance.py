# Viewer copy of the R5 desktop/Spark checks from gpt_r5_final_042358/python/
# pivot_motion.py and stance.py. compute_body_fk comes from unified_proportions_and_mounting.
"""Independent kinematic check of the free ankle-endpoint motion after R8.

Offline only. No display constraints or activity labels. No read of R5 weights.
The calibration itself can depend on R5. Scores express physical compatibility,
not contact force or a probability of weight bearing.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from r8_body_legs_solve import compute_body_fk


def _evidence(speed, height, vertical):
    """Speeds in m/s, vertical distance from estimated floor in meters."""
    # The soft fixed-pivot scale is 2 cm in 200 ms. Allow motion over a
    # low supporting foot but require little vertical travel. Empirical scales.
    low = 1.0 / (1.0 + (height / .050) ** 4)
    mobile = low / (1.0 + (speed / .35) ** 4 + (vertical / .22) ** 4)
    fixed = mobile / (1.0 + (speed / .10) ** 4)
    return fixed, mobile, mobile - fixed


def _motion(p, ok, hz):
    """Short forward and backward displacements avoid cancellation at reversals."""
    half = max(1, round(.08 * hz))
    blur = max(1, round(.02 * hz))
    radius = half + blur
    valid = minimum_filter1d(ok, 2 * radius + 1, mode="constant", cval=0).astype(bool)
    x = uniform_filter1d(np.where(ok[:, None], p, 0.), 2 * blur + 1,
                         axis=0, mode="nearest")
    v_prev = (x - np.roll(x, half, axis=0)) * (hz / half)
    v_next = (np.roll(x, -half, axis=0) - x) * (hz / half)
    speed = .5 * (np.linalg.norm(v_prev, axis=1) + np.linalg.norm(v_next, axis=1))
    vertical = .5 * (np.abs(v_prev[:, 1]) + np.abs(v_next[:, 1]))
    return valid, x[:, 1], speed, vertical


def run_pivot_motion(pipe, r8_out):
    """Return scores and validity at the input timestamps; zero on unknown rows.

    The geometric support point is R8's unpinned endpoint, including its
    horizontal foot offset. Its height uses the solver's effective ankle
    allowance and the fitted floor in the current room.
    """
    t = np.asarray(pipe['t_grid_s'])
    n = len(t)
    hz = float(pipe['meta']['grid_hz'])
    out = {'diagnostics': {}}
    for side in 'LR':
        out['pivot_valid_'+side] = np.zeros(n, bool)
        for key in ('support_'+side+'_w', 'pivot_fixed_'+side+'_w', 'rolling_'+side+'_w',
                    'pivot_speed_'+side+'_mps', 'pivot_height_'+side+'_m'):
            out[key] = np.zeros(n)
        out['diagnostics'][side] = {'reason': 'no_geometry', 'valid_count': 0}

    def unavailable(reason):
        for side in 'LR':
            out['diagnostics'][side]['reason'] = reason
        return out

    if not r8_out or n < max(3, round(.2*hz)+1):
        return unavailable('no_geometry')
    r7 = pipe.get('r7') or {}
    r10 = pipe.get('r10') or {}
    r11 = pipe.get('r11') or {}
    r12 = pipe.get('r12') or {}
    yaw = r7.get('global_room_yaw_obs', {}).get('observable', False)
    if not r12.get('global_room_yaw_obs', yaw) or r12.get('global_heading_status') == 'PROVISIONAL_HOLD':
        return unavailable('weak_heading')
    floor = r8_out.get('y_floor_m')
    if (floor is None or not np.isfinite(floor) or
            r8_out.get('floor_status') not in ('FLOOR_OK','FREE_FLOOR_AM')):
        return unavailable('weak_floor')
    if not all(np.isfinite(r8_out.get(k, np.nan)) and r8_out[k] > 0
               for k in ('h_ank_m', 'l_ti_m')):
        return unavailable('bad_leg_lengths')
    active = set(r8_out.get('active_imus', ()))
    geom = pipe['copies']['geom']
    if not {'CHEST','HIP'} <= active or not (active | {'HEAD'}) <= set(geom):
        return unavailable('missing_chain')
    joints = compute_body_fk(pipe, r8_out)['joints_m']
    masks = r10.get('segment_mask') or {}
    stale = r10.get('attachment_stale_at_end') or {}
    ambiguous = set(r11.get('z2_ambiguous_slots') or [])
    mounts = r12.get('local_mounts_verified') or {}
    local = r7.get('local_s2s_obs', {}).get('node_ok', {})
    for side in 'LR':
        d = out['diagnostics'][side]
        leg = (side+'_TH', side+'_SH')
        if not set(leg) <= active or 'sole_'+side not in joints:
            d['reason'] = 'missing_leg'
            continue
        required = ('HEAD','CHEST','HIP') + leg + (('WAIST',) if 'WAIST' in active else ())
        if any(stale.get(k, False) or k in ambiguous or
               pipe.get('polarity', {}).get(k, {}).get('quarantined', False)
               for k in required):
            d['reason'] = 'untrusted_tracker'
            continue
        # The waist contributes tilt to the chain even when independent
        # waist yaw cannot be verified. No waist slot is needed on 6T.
        if not all(mounts.get(k, {}).get('local_s2s_obs', local.get(k, False))
                   for k in ('HIP',) + leg):
            d['reason'] = 'weak_leg_alignment'
            continue
        p = joints['sole_'+side].copy()
        p[:, 1] -= floor
        ok = np.isfinite(p).all(axis=1)
        for k in required:
            ok &= geom[k]['observed_mask']
        # Rejections of an acceleration-only equation do not erase a valid pose.
        checks = required + tuple('REFERENCE_'+k for k in required) + (
            'LEG_'+side, 'KNEE_'+side, 'R2_LEG_'+side, 'R3_FLOOR_'+side)
        for k in checks:
            if k in masks:
                ok &= np.asarray(masks[k], dtype=bool)
        valid, height, speed, vertical = _motion(p, ok, hz)
        fixed, support, rolling = _evidence(speed, height, vertical)
        out['pivot_valid_'+side] = valid
        for key, x in (('support_'+side+'_w',support), ('pivot_fixed_'+side+'_w',fixed),
                       ('rolling_'+side+'_w',rolling), ('pivot_speed_'+side+'_mps',speed),
                       ('pivot_height_'+side+'_m',height)):
            out[key] = np.where(valid, x, 0.)
        d.update(reason='ok' if valid.any() else 'no_clean_window',
                 valid_count=int(valid.sum()), floor_m=float(floor),
                 vertical_speed_mps=np.where(valid, vertical, 0.))
    return out


def combine_stance(pipe):
    """Source codes are 0 unknown, 1 local motion, 2 geometry.

    Standing/stepping evidence cannot exceed posture evidence. The unmodified
    near-floor geometry remains available in pipe["r5_motion"]. A foot may
    rest on the ground while sitting. Neither route observes load.
    """
    r5 = pipe['r5']
    geo = pipe['r5_motion']
    posture = r5['stance_posture_w']
    r10 = pipe.get('r10') or {}
    bad = r10.get('segment_mask') or {}
    stale = r10.get('attachment_stale_at_end') or {}
    out = {"walk_motion_w": r5["walk_motion_w"],
           "walk_motion_valid": r5["walk_motion_valid"],
           "stance_posture_w": posture}
    for side in 'LR':
        ankle = side+'_SH'
        local_ok = r5['pivot_valid_'+side].copy()
        if stale.get(ankle, False):
            local_ok[:] = False
        for key in (ankle, 'REFERENCE_'+ankle, 'LEG_'+side):
            if key in bad:
                local_ok &= np.asarray(bad[key], bool)
        ok = geo['pivot_valid_'+side]
        out['source_'+side] = np.where(ok, 2, local_ok).astype(np.uint8)
        out['valid_'+side] = ok | local_ok
        for prefix in ('support_', 'pivot_fixed_'):
            key = prefix+side+'_w'
            out[key] = np.where(ok, np.minimum(geo[key], posture),
                                np.where(local_ok, r5[key], 0.0))
        out['rolling_'+side+'_w'] = np.where(
            ok, out['support_'+side+'_w']-out['pivot_fixed_'+side+'_w'],
            np.where(local_ok, r5['rolling_'+side+'_w'], 0.0))
    # A joint height disagreement is informative, not permission to move
    # the floor, invent a contact or overwrite either route.
    out['shared_height_disagreement'] = shared_height_disagreement(r5, geo)
    return out


def shared_height_disagreement(r5,geo):
    """Estimate whether a shared vertical discrepancy could account for low FK support.

    Report only when both sides support locally, both endpoints are slow
    and the common same-sign height offset dominates the side difference.
    The returned flag is NOT evidence to move the floor.
    """
    ok=np.ones(len(r5['non_seated_w']),bool)
    for s in 'LR':
        ok &= r5['pivot_valid_'+s] & geo['pivot_valid_'+s]
        ok &= r5['support_'+s+'_w']>.5
        ok &= geo['pivot_speed_'+s+'_mps']<.10
    l=geo['pivot_height_L_m']
    r=geo['pivot_height_R_m']
    ok &= (l*r>0)&(np.minimum(abs(l),abs(r))>=abs(l-r))
    return ok & (np.minimum(geo['support_L_w'],geo['support_R_w'])<.5)
