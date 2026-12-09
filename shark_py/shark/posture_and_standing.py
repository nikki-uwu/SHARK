"""Shared 200 Hz yaw-invariant posture and standing-height state (Batch 2 B2.3).

Pure leaf module (imports ZERO seamed SHARK modules -> 0 import cycles, 0 @cfunc ABI leaks).
Unifies the 4 previously duplicated y_stand + 2.5 s Guardian step-reanchor trackers across
OTPE, AutoHeadingRecovery, OnlineMountingEstimator, and AnalyticalSmoothSpine onto one
yaw-invariant 200 Hz state (zero per-tick heap allocations).

All inputs (p_hmd, q_hmd, body slot world +Y projections r_up_y[0..6], mean_cos_knee)
are strictly invariant to world-Y heading yaw R_y(psi), preserving the ONE-WAY FIREWALL
(CHECKLIST.md L1.6) for both pre-heading and downstream consumers.

Consumer-specific hysteresis/blends remain inside each consumer:
  - OTPE: pre-lock non-upright E0 bootstrap (e0_disturb_cooldown_s)
  - AHR: 5 Hz upright_frac, PAUSED_POSTURE HOLD, post-sit rings, last_hmd_off_head
  - OME: last_upright_sec (<= 5.0 s, max_om < 60 deg/s, reset_cooldown_s <= 0)
  - Spine: FloorDamper asymmetric 0.15 s / 0.55 s EMA, g_not_lying, chair_suppress
  - K9: exp(-(a_torso_k9 / 4.5)^2) + 0.20 s LP1
  - LegTweaks: is_non_standing_posture() + 0.25 s standing_blend (SHARK=OFF safe)
"""
from __future__ import annotations

import math
import time
from typing import Any, NamedTuple, Optional

import numpy as np
from numba import njit

from shark_py.slimevr.math_quat import RAD_TO_DEG as _RAD_TO_DEG, clamp as _clamp, qangle_r_s, qto_mat3_s

NUM_BODY_SLOTS: int = 7
Y_STAND_TAU_S: float = 15.0
Y_STEP_FRAC: float = 0.12
Y_STEP_CLUSTER_M: float = 0.12
Y_STEP_DWELL_S: float = 2.5
Y_STEP_MIN_MOVES: int = 2
VERY_UPRIGHT_THRESH: float = 0.93

# f64 (16,) indices
PS_F_Y_STAND: int = 0
PS_F_EXP_EYE_H: int = 1
PS_F_HMD_Y_DROP: int = 2
PS_F_HMD_H_RATIO: int = 3
PS_F_MOVE_CLK: int = 4
PS_F_LAST_MOVE_CLK: int = 5
PS_F_HMD_SPD: int = 6
PS_F_HMD_ROT_DPS: int = 7
PS_F_MEAN_COS_KNEE: int = 8
PS_F_P_LYING_ORIENT: int = 9
PS_F_VEL_ANC_CLK: int = 10
PS_F_YSTEP_DWELL: int = 11
PS_F_YSTEP_FROZEN: int = 12
PS_F_YSTEP_SUM_Y: int = 13
PS_F_OH_5HZ_ACC: int = 14
PS_F_OH_25HZ_ACC: int = 15
PS_F_LEN: int = 16

# i64 (8,) indices
PS_I_Y_STAND_N: int = 0
PS_I_LAST_NS: int = 1
PS_I_STEP_SEQ: int = 2
PS_I_YSTEP_CNT: int = 3
PS_I_YSTEP_MOVES: int = 4
PS_I_OH_5HZ_W: int = 5
PS_I_OH_25HZ_W: int = 6
PS_I_LEN: int = 8

OH_5HZ_CAP: int = 75
OH_25HZ_CAP: int = 375
OH_5HZ_DT_S: float = 0.195
OH_25HZ_DT_S: float = 0.039

# u8 (12,) indices
PS_U_Y_STAND_VALID: int = 0
PS_U_HMD_LIVE: int = 1
PS_U_HMD_MOVING_NOW: int = 2
PS_U_HMD_MOVED_REC: int = 3
PS_U_HMD_OFF_HEAD: int = 4
PS_U_STRICT_UPRIGHT: int = 5
PS_U_VERY_UPRIGHT: int = 6
PS_U_UPRIGHT_OTPE: int = 7
PS_U_UPRIGHT_AHR: int = 8
PS_U_HAS_ANC: int = 9
PS_U_HAS_VEL_ANC: int = 10
PS_U_LEN: int = 12


class PostureState(NamedTuple):
    """Pre-allocated C-contiguous SoA state for PostureAndStandingState (zero Python objects)."""
    f64: np.ndarray            # (16,) float64
    i64: np.ndarray            # (8,) int64
    u8: np.ndarray             # (12,) uint8
    r_up_y: np.ndarray         # (7,) float64 [hip, waist, chest, l_th, r_th, l_sh, r_sh]
    hmd_anc_pos: np.ndarray    # (3,) float64
    hmd_anc_q: np.ndarray      # (4,) float64 [w, x, y, z]
    hmd_vanc_pos: np.ndarray   # (3,) float64
    hmd_vanc_q: np.ndarray     # (4,) float64 [w, x, y, z]
    r_scratch: np.ndarray      # (36,) float64
    oh_5hz_p: np.ndarray       # (75, 3) float64
    oh_5hz_qh: np.ndarray      # (75, 4) float64
    oh_5hz_rb: np.ndarray      # (75, 4, 9) float64 [HIP, CHEST, L_TH, R_TH]
    oh_25hz_a2: np.ndarray     # (375, 2) float64 [||a_f_ch||^2, ||ah_f||^2]


@njit(nogil=True, cache=True)
def smoothstep_s(t: float) -> float:
    c = _clamp(t, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


@njit(nogil=True, cache=True)
def compute_p_lying_orient_s(r_hip_y: float, r_ch_y: float, r_lth_y: float, r_rth_y: float) -> float:
    hp_y = abs(r_hip_y)
    ch_y = abs(r_ch_y)
    th_y = 0.5 * (abs(r_lth_y) + abs(r_rth_y))
    h_hip = smoothstep_s((0.55 - hp_y) / 0.25)
    h_ch = smoothstep_s((0.80 - ch_y) / 0.35)
    h_legs = smoothstep_s((0.68 - th_y) / 0.28)
    up_veto = smoothstep_s((hp_y - 0.65) / 0.15) * smoothstep_s((th_y - 0.65) / 0.15)
    v = h_hip * max(h_ch, 0.85 * h_legs) * (1.0 - up_veto)
    return _clamp(v, 0.0, 1.0)


@njit(nogil=True, cache=True)
def expected_eye_height_from_offsets_njit(offsets21: np.ndarray) -> float:
    upper_leg = max(0.10, float(offsets21[9]))
    lower_leg = max(0.10, float(offsets21[10]))
    hip = max(0.02, float(offsets21[6]))
    waist = max(0.05, float(offsets21[5]))
    chest = max(0.05, float(offsets21[3]))
    upper_chest = max(0.0, float(offsets21[2]))
    neck = _clamp(float(offsets21[1]), 0.0, 0.25)
    return _clamp(upper_leg + lower_leg + hip + waist + chest + upper_chest + neck + 0.02, 1.10, 2.20)


@njit(nogil=True, cache=True)
def _quat_up_y_s(qw: float, qx: float, qy: float, qz: float) -> float:
    n2 = qw * qw + qx * qx + qy * qy + qz * qz
    if (not math.isfinite(n2)) or n2 <= 1e-24:
        return 1.0
    inv = 1.0 / n2
    return 1.0 - 2.0 * (qx * qx + qz * qz) * inv


@njit(nogil=True, cache=True)
def _reset_y_step_candidate_njit(ps: PostureState) -> None:
    ps.f64[PS_F_YSTEP_DWELL] = 0.0
    ps.f64[PS_F_YSTEP_FROZEN] = 0.0
    ps.f64[PS_F_YSTEP_SUM_Y] = 0.0
    ps.i64[PS_I_YSTEP_CNT] = 0
    ps.i64[PS_I_YSTEP_MOVES] = 0


@njit(nogil=True, cache=True)
def posture_set_expected_eye_h_njit(ps: PostureState, eye_h: float) -> None:
    if math.isfinite(eye_h) and eye_h > 0.5:
        ps.f64[PS_F_EXP_EYE_H] = _clamp(eye_h, 1.10, 2.20)


@njit(nogil=True, cache=True)
def posture_set_hmd_off_head_njit(ps: PostureState, off_head: bool) -> None:
    ps.u8[PS_U_HMD_OFF_HEAD] = np.uint8(1 if off_head else 0)


@njit(nogil=True, cache=True)
def posture_on_pause_or_recenter_njit(ps: PostureState) -> None:
    ps.i64[PS_I_LAST_NS] = 0
    ps.f64[PS_F_LAST_MOVE_CLK] = -1e9
    ps.u8[PS_U_HMD_MOVING_NOW] = np.uint8(0)
    ps.u8[PS_U_HMD_MOVED_REC] = np.uint8(0)
    ps.u8[PS_U_HAS_ANC] = np.uint8(0)
    ps.u8[PS_U_HAS_VEL_ANC] = np.uint8(0)
    ps.f64[PS_F_HMD_SPD] = 0.0
    ps.f64[PS_F_HMD_ROT_DPS] = 0.0
    ps.f64[PS_F_OH_5HZ_ACC] = 0.0
    ps.f64[PS_F_OH_25HZ_ACC] = 0.0
    ps.i64[PS_I_OH_5HZ_W] = 0
    ps.i64[PS_I_OH_25HZ_W] = 0
    ps.u8[PS_U_HMD_LIVE] = np.uint8(0)
    ps.u8[PS_U_HMD_OFF_HEAD] = np.uint8(0)
    _reset_y_step_candidate_njit(ps)


@njit(nogil=True, cache=True)
def posture_reset_njit(ps: PostureState) -> None:
    eye = ps.f64[PS_F_EXP_EYE_H]
    if (not math.isfinite(eye)) or eye <= 0.5:
        eye = 1.60
    posture_on_pause_or_recenter_njit(ps)
    ps.f64[:] = 0.0
    ps.f64[PS_F_Y_STAND] = eye
    ps.f64[PS_F_EXP_EYE_H] = eye
    ps.f64[PS_F_HMD_H_RATIO] = 1.0
    ps.f64[PS_F_LAST_MOVE_CLK] = -1e9
    ps.f64[PS_F_MEAN_COS_KNEE] = 1.0
    ps.i64[:] = 0
    ps.u8[:] = np.uint8(0)
    ps.r_up_y[:] = 1.0
    ps.hmd_anc_pos[:] = 0.0
    ps.hmd_anc_q[0] = 1.0; ps.hmd_anc_q[1] = 0.0; ps.hmd_anc_q[2] = 0.0; ps.hmd_anc_q[3] = 0.0
    ps.hmd_vanc_pos[:] = 0.0
    ps.hmd_vanc_q[0] = 1.0; ps.hmd_vanc_q[1] = 0.0; ps.hmd_vanc_q[2] = 0.0; ps.hmd_vanc_q[3] = 0.0


@njit(nogil=True, cache=True)
def _set_vel_anchor_njit(
    ps: PostureState,
    phx: float,
    phy: float,
    phz: float,
    q_valid: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
) -> None:
    ps.hmd_vanc_pos[0] = phx
    ps.hmd_vanc_pos[1] = phy
    ps.hmd_vanc_pos[2] = phz
    if q_valid:
        ps.hmd_vanc_q[0] = qw
        ps.hmd_vanc_q[1] = qx
        ps.hmd_vanc_q[2] = qy
        ps.hmd_vanc_q[3] = qz
    else:
        ps.hmd_vanc_q[0] = 1.0
        ps.hmd_vanc_q[1] = 0.0
        ps.hmd_vanc_q[2] = 0.0
        ps.hmd_vanc_q[3] = 0.0
    ps.f64[PS_F_VEL_ANC_CLK] = ps.f64[PS_F_MOVE_CLK]
    ps.u8[PS_U_HAS_VEL_ANC] = np.uint8(1)


@njit(nogil=True, cache=True)
def posture_step_direct_njit(
    ps: PostureState,
    dt_s: float,
    phx: float,
    phy: float,
    phz: float,
    has_q: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hmd_age_ok: bool,
    r_hip_y: float,
    r_waist_y: float,
    r_ch_y: float,
    r_lth_y: float,
    r_rth_y: float,
    r_lsh_y: float,
    r_rsh_y: float,
    mean_cos_knee_in: float,
    hmd_off_head_in: bool,
) -> None:
    """Deterministic yaw-invariant 200 Hz posture & standing-height step (1-to-1 with Kotlin)."""
    f64 = ps.f64
    i64 = ps.i64
    u8 = ps.u8
    ru = ps.r_up_y

    u8[PS_U_HMD_OFF_HEAD] = np.uint8(1 if hmd_off_head_in else 0)
    ru[0] = r_hip_y if math.isfinite(r_hip_y) else 0.0
    ru[1] = r_waist_y if math.isfinite(r_waist_y) else ru[0]
    ru[2] = r_ch_y if math.isfinite(r_ch_y) else 0.0
    ru[3] = r_lth_y if math.isfinite(r_lth_y) else 0.0
    ru[4] = r_rth_y if math.isfinite(r_rth_y) else 0.0
    ru[5] = r_lsh_y if math.isfinite(r_lsh_y) else 0.0
    ru[6] = r_rsh_y if math.isfinite(r_rsh_y) else 0.0
    f64[PS_F_MEAN_COS_KNEE] = _clamp(mean_cos_knee_in, -1.0, 1.0) if math.isfinite(mean_cos_knee_in) else 1.0

    dt = _clamp(dt_s, 0.0, 0.5) if math.isfinite(dt_s) else 0.0
    f64[PS_F_MOVE_CLK] += dt

    qn2 = qw * qw + qx * qx + qy * qy + qz * qz
    q_valid = (
        has_q
        and math.isfinite(qw)
        and math.isfinite(qx)
        and math.isfinite(qy)
        and math.isfinite(qz)
        and math.isfinite(qn2)
        and qn2 > 1e-12
    )
    p_finite = math.isfinite(phx) and math.isfinite(phy) and math.isfinite(phz)

    anchor_moved = False
    if p_finite and hmd_age_ok:
        if u8[PS_U_HAS_ANC] == 0:
            ps.hmd_anc_pos[0] = phx
            ps.hmd_anc_pos[1] = phy
            ps.hmd_anc_pos[2] = phz
            if q_valid:
                ps.hmd_anc_q[0] = qw; ps.hmd_anc_q[1] = qx; ps.hmd_anc_q[2] = qy; ps.hmd_anc_q[3] = qz
            else:
                ps.hmd_anc_q[0] = 1.0; ps.hmd_anc_q[1] = 0.0; ps.hmd_anc_q[2] = 0.0; ps.hmd_anc_q[3] = 0.0
            u8[PS_U_HAS_ANC] = np.uint8(1)
        else:
            dx = phx - ps.hmd_anc_pos[0]
            dy = phy - ps.hmd_anc_pos[1]
            dz = phz - ps.hmd_anc_pos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            ang_deg = (
                qangle_r_s(
                    qw, qx, qy, qz,
                    ps.hmd_anc_q[0], ps.hmd_anc_q[1], ps.hmd_anc_q[2], ps.hmd_anc_q[3],
                ) * _RAD_TO_DEG
                if q_valid
                else 0.0
            )
            if dist > 0.002 or ang_deg > 0.5:
                ps.hmd_anc_pos[0] = phx
                ps.hmd_anc_pos[1] = phy
                ps.hmd_anc_pos[2] = phz
                if q_valid:
                    ps.hmd_anc_q[0] = qw; ps.hmd_anc_q[1] = qx; ps.hmd_anc_q[2] = qy; ps.hmd_anc_q[3] = qz
                f64[PS_F_LAST_MOVE_CLK] = f64[PS_F_MOVE_CLK]
                anchor_moved = True

        if u8[PS_U_HAS_VEL_ANC] == 0:
            _set_vel_anchor_njit(ps, phx, phy, phz, q_valid, qw, qx, qy, qz)
            f64[PS_F_HMD_SPD] = 0.0
            f64[PS_F_HMD_ROT_DPS] = 0.0
        else:
            d_win = f64[PS_F_MOVE_CLK] - f64[PS_F_VEL_ANC_CLK]
            if d_win >= 0.20:
                dx = phx - ps.hmd_vanc_pos[0]
                dy = phy - ps.hmd_vanc_pos[1]
                dz = phz - ps.hmd_vanc_pos[2]
                f64[PS_F_HMD_SPD] = math.sqrt(dx * dx + dy * dy + dz * dz) / d_win
                f64[PS_F_HMD_ROT_DPS] = (
                    (
                        qangle_r_s(
                            qw, qx, qy, qz,
                            ps.hmd_vanc_q[0], ps.hmd_vanc_q[1], ps.hmd_vanc_q[2], ps.hmd_vanc_q[3],
                        ) * _RAD_TO_DEG
                    ) / d_win
                    if q_valid
                    else 0.0
                )
                _set_vel_anchor_njit(ps, phx, phy, phz, q_valid, qw, qx, qy, qz)

    since_move = f64[PS_F_MOVE_CLK] - f64[PS_F_LAST_MOVE_CLK]
    moved_rec = since_move <= 2.0
    moving_now = since_move <= 0.60
    hmd_live = hmd_age_ok and (f64[PS_F_HMD_ROT_DPS] > 0.8 or f64[PS_F_HMD_SPD] > 0.015)
    u8[PS_U_HMD_MOVED_REC] = np.uint8(1 if moved_rec else 0)
    u8[PS_U_HMD_MOVING_NOW] = np.uint8(1 if moving_now else 0)
    u8[PS_U_HMD_LIVE] = np.uint8(1 if hmd_live else 0)

    hmd_pos_valid = (
        p_finite
        and (phx * phx + phy * phy + phz * phz > 1e-6)
        and (phy > 0.8 or moved_rec or hmd_live)
    )

    rh, rc, rlt, rrt, rls, rrs = ru[0], ru[2], ru[3], ru[4], ru[5], ru[6]
    strict_up = (rh > 0.90 and rc > 0.90 and rlt > 0.88 and rrt > 0.88 and rls > 0.80 and rrs > 0.80)
    very_up = (
        rh > VERY_UPRIGHT_THRESH
        and rc > VERY_UPRIGHT_THRESH
        and rlt > VERY_UPRIGHT_THRESH
        and rrt > VERY_UPRIGHT_THRESH
        and rls > 0.85
        and rrs > 0.85
    )
    u8[PS_U_STRICT_UPRIGHT] = np.uint8(1 if strict_up else 0)
    u8[PS_U_VERY_UPRIGHT] = np.uint8(1 if very_up else 0)
    f64[PS_F_P_LYING_ORIENT] = compute_p_lying_orient_s(rh, rc, rlt, rrt)

    eye = f64[PS_F_EXP_EYE_H]
    step_band = Y_STEP_FRAC * eye
    off_h = u8[PS_U_HMD_OFF_HEAD] != 0

    # Unified tau = 15 s standing height EMA (cold start + steady adaptation)
    if hmd_age_ok and hmd_pos_valid and (not off_h) and very_up:
        n_samp = i64[PS_I_Y_STAND_N]
        if n_samp < 50:
            if (n_samp < 5 and phy > 0.25) or moved_rec or hmd_live:
                f64[PS_F_Y_STAND] = phy if n_samp == 0 else (0.9 * f64[PS_F_Y_STAND] + 0.1 * phy)
                i64[PS_I_Y_STAND_N] = n_samp + 1
        elif (moved_rec or hmd_live) and phy >= f64[PS_F_Y_STAND] - step_band:
            alpha = _clamp(1.0 - math.exp(-dt / Y_STAND_TAU_S), 0.0, 0.05)
            f64[PS_F_Y_STAND] += alpha * (phy - f64[PS_F_Y_STAND])

    # Unified Guardian-floor step-reanchor (tightest AHR guard: 2.5 s dwell + distinct_moves >= 2)
    if i64[PS_I_Y_STAND_N] >= 5:
        if (not hmd_age_ok) or (not hmd_pos_valid) or (not strict_up) or off_h or abs(phy - f64[PS_F_Y_STAND]) <= step_band:
            _reset_y_step_candidate_njit(ps)
        elif not moving_now:
            f64[PS_F_YSTEP_FROZEN] += dt
            if f64[PS_F_YSTEP_FROZEN] > 1.0:
                _reset_y_step_candidate_njit(ps)
        else:
            f64[PS_F_YSTEP_FROZEN] = 0.0
            if very_up:
                cnt = i64[PS_I_YSTEP_CNT]
                if cnt > 0 and abs(phy - f64[PS_F_YSTEP_SUM_Y] / float(cnt)) > Y_STEP_CLUSTER_M:
                    f64[PS_F_YSTEP_DWELL] = dt
                    f64[PS_F_YSTEP_SUM_Y] = phy
                    i64[PS_I_YSTEP_CNT] = 1
                    i64[PS_I_YSTEP_MOVES] = 1 if anchor_moved else 0
                else:
                    f64[PS_F_YSTEP_DWELL] += dt
                    f64[PS_F_YSTEP_SUM_Y] += phy
                    i64[PS_I_YSTEP_CNT] = cnt + 1
                    if anchor_moved:
                        i64[PS_I_YSTEP_MOVES] += 1
                if (
                    f64[PS_F_YSTEP_DWELL] >= Y_STEP_DWELL_S
                    and i64[PS_I_YSTEP_CNT] > 0
                    and i64[PS_I_YSTEP_MOVES] >= Y_STEP_MIN_MOVES
                ):
                    f64[PS_F_Y_STAND] = f64[PS_F_YSTEP_SUM_Y] / float(i64[PS_I_YSTEP_CNT])
                    if i64[PS_I_Y_STAND_N] < 50:
                        i64[PS_I_Y_STAND_N] = 50
                    _reset_y_step_candidate_njit(ps)
    else:
        _reset_y_step_candidate_njit(ps)

    y_valid = i64[PS_I_Y_STAND_N] >= 5
    u8[PS_U_Y_STAND_VALID] = np.uint8(1 if y_valid else 0)
    y_st = f64[PS_F_Y_STAND]
    f64[PS_F_HMD_Y_DROP] = (y_st - phy) if p_finite else 0.0
    f64[PS_F_HMD_H_RATIO] = (1.0 - (y_st - phy) / eye) if (y_valid and p_finite) else 1.0

    # Consumer upright predicates
    otpe_h_ok = (not y_valid) or (p_finite and phy >= y_st - 0.16 * eye)
    min_up = min(min(rh, rc), min(rlt, rrt))
    max_sh = max(rls, rrs)
    u8[PS_U_UPRIGHT_OTPE] = np.uint8(1 if (otpe_h_ok and min_up >= 0.65 and max_sh >= 0.45) else 0)

    ahr_base = p_finite and (phy >= y_st - 0.22 * eye) and rc >= 0.78 and rh >= 0.78
    both_legs = (min(rlt, rrt) >= 0.65) and (max(rls, rrs) >= 0.45)
    one_leg = (
        p_finite
        and (phy >= y_st - 0.12 * eye)
        and ((rlt >= 0.80 and rls >= 0.65) or (rrt >= 0.80 and rrs >= 0.65))
    )
    u8[PS_U_UPRIGHT_AHR] = np.uint8(1 if (ahr_base and (both_legs or one_leg)) else 0)

    i64[PS_I_STEP_SEQ] += 1


@njit(nogil=True, cache=True)
def _rot3_ang_deg_s(a: np.ndarray, b: np.ndarray) -> float:
    tr = (
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
        + a[6] * b[6] + a[7] * b[7] + a[8] * b[8]
    )
    c = _clamp(0.5 * (tr - 1.0), -1.0, 1.0)
    return math.acos(c) * _RAD_TO_DEG


@njit(nogil=True, cache=True)
def posture_step_off_head_njit(
    ps: PostureState,
    dt_s: float,
    phx: float,
    phy: float,
    phz: float,
    has_q: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hmd_age_ok: bool,
    r_adj81: np.ndarray,
    a_f27: np.ndarray,
    ah_f3: np.ndarray,
    ch_usable: bool,
    hmd_usable: bool,
) -> bool:
    """Native front-end HMD off-head detector (5 Hz pose + 25 Hz bus SVF4 -> 1 Hz eval)."""
    f64 = ps.f64
    i64 = ps.i64
    u8 = ps.u8
    if (not math.isfinite(dt_s)) or dt_s < 0.0 or dt_s > 0.5:
        f64[PS_F_OH_5HZ_ACC] = 0.0
        f64[PS_F_OH_25HZ_ACC] = 0.0
        i64[PS_I_OH_5HZ_W] = 0
        i64[PS_I_OH_25HZ_W] = 0
        u8[PS_U_HMD_OFF_HEAD] = np.uint8(0)
        return False
    dt = _clamp(dt_s, 0.0, 0.5)
    f64[PS_F_OH_5HZ_ACC] += dt
    f64[PS_F_OH_25HZ_ACC] += dt

    if ch_usable and hmd_usable:
        w25 = int(i64[PS_I_OH_25HZ_W])
        if w25 == 0 or f64[PS_F_OH_25HZ_ACC] >= OH_25HZ_DT_S:
            cx, cy, cz = a_f27[6], a_f27[7], a_f27[8]
            hx, hy, hz = ah_f3[0], ah_f3[1], ah_f3[2]
            if math.isfinite(cx + cy + cz + hx + hy + hz):
                f64[PS_F_OH_25HZ_ACC] = 0.0
                sl25 = w25 % OH_25HZ_CAP
                ps.oh_25hz_a2[sl25, 0] = cx * cx + cy * cy + cz * cz
                ps.oh_25hz_a2[sl25, 1] = hx * hx + hy * hy + hz * hz
                i64[PS_I_OH_25HZ_W] = w25 + 1

    qn2 = qw * qw + qx * qx + qy * qy + qz * qz
    hmd_ok = (
        hmd_age_ok
        and has_q
        and math.isfinite(phx + phy + phz + qw + qx + qy + qz)
        and math.isfinite(qn2)
        and qn2 > 1e-12
    )
    if hmd_ok:
        w5 = int(i64[PS_I_OH_5HZ_W])
        if w5 == 0 or f64[PS_F_OH_5HZ_ACC] >= OH_5HZ_DT_S:
            r_ok = True
            for bi in range(4):
                sl_b = 0 if bi == 0 else (bi + 1)
                ro = sl_b * 9
                s2 = 0.0
                for m in range(9):
                    v = r_adj81[ro + m]
                    if not math.isfinite(v):
                        r_ok = False
                        break
                    s2 += v * v
                if (not r_ok) or s2 < 1.0:
                    r_ok = False
                    break
            if r_ok:
                f64[PS_F_OH_5HZ_ACC] = 0.0
                sl5 = w5 % OH_5HZ_CAP
                ps.oh_5hz_p[sl5, 0] = phx
                ps.oh_5hz_p[sl5, 1] = phy
                ps.oh_5hz_p[sl5, 2] = phz
                invq = 1.0 / math.sqrt(qn2)
                ps.oh_5hz_qh[sl5, 0] = qw * invq
                ps.oh_5hz_qh[sl5, 1] = qx * invq
                ps.oh_5hz_qh[sl5, 2] = qy * invq
                ps.oh_5hz_qh[sl5, 3] = qz * invq
                for bi in range(4):
                    sl_b = 0 if bi == 0 else (bi + 1)
                    ro = sl_b * 9
                    for m in range(9):
                        ps.oh_5hz_rb[sl5, bi, m] = r_adj81[ro + m]
                w5_next = w5 + 1
                i64[PS_I_OH_5HZ_W] = w5_next
                if w5_next >= 25 and (w5_next % 5) == 0:
                    n5 = w5_next if w5_next < OH_5HZ_CAP else OH_5HZ_CAP
                    r0 = (w5_next - n5) % OH_5HZ_CAP
                    px0, py0, pz0 = ps.oh_5hz_p[r0, 0], ps.oh_5hz_p[r0, 1], ps.oh_5hz_p[r0, 2]
                    qh0w, qh0x, qh0y, qh0z = ps.oh_5hz_qh[r0, 0], ps.oh_5hz_qh[r0, 1], ps.oh_5hz_qh[r0, 2], ps.oh_5hz_qh[r0, 3]
                    hd = 0.0
                    hr = 0.0
                    br = 0.0
                    for i in range(1, n5):
                        r = r0 + i
                        if r >= OH_5HZ_CAP:
                            r -= OH_5HZ_CAP
                        dx = ps.oh_5hz_p[r, 0] - px0
                        dy = ps.oh_5hz_p[r, 1] - py0
                        dz = ps.oh_5hz_p[r, 2] - pz0
                        d_h = math.sqrt(dx * dx + dy * dy + dz * dz)
                        if d_h > hd:
                            hd = d_h
                        a_h = qangle_r_s(qh0w, qh0x, qh0y, qh0z, ps.oh_5hz_qh[r, 0], ps.oh_5hz_qh[r, 1], ps.oh_5hz_qh[r, 2], ps.oh_5hz_qh[r, 3]) * _RAD_TO_DEG
                        if a_h > hr:
                            hr = a_h
                        for bi in range(4):
                            a_b = _rot3_ang_deg_s(ps.oh_5hz_rb[r0, bi], ps.oh_5hz_rb[r, bi])
                            if a_b > br:
                                br = a_b
                    w25_tot = int(i64[PS_I_OH_25HZ_W])
                    n25 = w25_tot if w25_tot < OH_25HZ_CAP else OH_25HZ_CAP
                    if n25 >= 25:
                        s25 = (w25_tot - n25) % OH_25HZ_CAP
                        sc_sq = 0.0
                        sa_sq = 0.0
                        for j in range(n25):
                            rj = s25 + j
                            if rj >= OH_25HZ_CAP:
                                rj -= OH_25HZ_CAP
                            sc_sq += ps.oh_25hz_a2[rj, 0]
                            sa_sq += ps.oh_25hz_a2[rj, 1]
                        c_rms = math.sqrt(sc_sq / float(n25))
                        a_rms = math.sqrt(sa_sq / float(n25))
                    else:
                        c_rms = 0.0
                        a_rms = 0.0
                    off_h = (hd < 0.03 and hr < 2.0 and (c_rms >= 0.18 or br > 12.0)) or (n25 >= 25 and c_rms >= 0.25 and a_rms < 0.04)
                    u8[PS_U_HMD_OFF_HEAD] = np.uint8(1 if off_h else 0)
    return u8[PS_U_HMD_OFF_HEAD] != 0


@njit(nogil=True, cache=True)
def posture_step_from_r_adj_bus_njit(
    ps: PostureState,
    dt_s: float,
    phx: float,
    phy: float,
    phz: float,
    has_q: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hmd_age_ok: bool,
    r_adj81: np.ndarray,
    has_waist: bool,
    a_f27: np.ndarray,
    ah_f3: np.ndarray,
    ch_usable: bool,
    hmd_usable: bool,
) -> None:
    """Acyclic front-end posture step computing hmd_off_head from FrontEndSignalBus + R_adj."""
    off_h = posture_step_off_head_njit(
        ps, dt_s, phx, phy, phz, has_q, qw, qx, qy, qz, hmd_age_ok,
        r_adj81, a_f27, ah_f3, ch_usable, hmd_usable,
    )
    posture_step_from_r_adj_njit(
        ps, dt_s, phx, phy, phz, has_q, qw, qx, qy, qz, hmd_age_ok,
        r_adj81, has_waist, off_h,
    )


@njit(nogil=True, cache=True)
def posture_step_from_r_adj_njit(
    ps: PostureState,
    dt_s: float,
    phx: float,
    phy: float,
    phz: float,
    has_q: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hmd_age_ok: bool,
    r_adj81: np.ndarray,
    has_waist: bool,
    hmd_off_head_in: bool,
) -> None:
    """Fast zero-alloc compiled entry point reading r_up_y[0..6] and mean_cos_knee from r_adj81."""
    r_hip_y = r_adj81[4]
    r_waist_y = r_adj81[13] if has_waist else r_hip_y
    r_ch_y = r_adj81[22]
    r_lth_y = r_adj81[31]
    r_rth_y = r_adj81[40]
    r_lsh_y = r_adj81[49]
    r_rsh_y = r_adj81[58]
    cos_l = r_adj81[28] * r_adj81[46] + r_adj81[31] * r_adj81[49] + r_adj81[34] * r_adj81[52]
    cos_r = r_adj81[37] * r_adj81[55] + r_adj81[40] * r_adj81[58] + r_adj81[43] * r_adj81[61]
    posture_step_direct_njit(
        ps, dt_s, phx, phy, phz, has_q, qw, qx, qy, qz, hmd_age_ok,
        r_hip_y, r_waist_y, r_ch_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y,
        0.5 * (cos_l + cos_r), hmd_off_head_in,
    )


def make_posture_state() -> PostureState:
    """Allocate and initialize a clean C-contiguous PostureState."""
    ps = PostureState(
        f64=np.zeros(PS_F_LEN, dtype=np.float64),
        i64=np.zeros(PS_I_LEN, dtype=np.int64),
        u8=np.zeros(PS_U_LEN, dtype=np.uint8),
        r_up_y=np.ones(NUM_BODY_SLOTS, dtype=np.float64),
        hmd_anc_pos=np.zeros(3, dtype=np.float64),
        hmd_anc_q=np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64),
        hmd_vanc_pos=np.zeros(3, dtype=np.float64),
        hmd_vanc_q=np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64),
        r_scratch=np.zeros(36, dtype=np.float64),
        oh_5hz_p=np.zeros((OH_5HZ_CAP, 3), dtype=np.float64),
        oh_5hz_qh=np.zeros((OH_5HZ_CAP, 4), dtype=np.float64),
        oh_5hz_rb=np.zeros((OH_5HZ_CAP, 4, 9), dtype=np.float64),
        oh_25hz_a2=np.zeros((OH_25HZ_CAP, 2), dtype=np.float64),
    )
    ps.f64[PS_F_EXP_EYE_H] = 1.60
    posture_reset_njit(ps)
    return ps


class PostureAndStandingState:
    """Thin Python facade around PostureState (1-to-1 mirror of PostureAndStandingState.kt)."""

    __slots__ = ("state", "_tmp_q4")

    def __init__(self) -> None:
        self.state = make_posture_state()
        self._tmp_q4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)

    @property
    def y_stand_m(self) -> float: return float(self.state.f64[PS_F_Y_STAND])
    @property
    def expected_eye_h_m(self) -> float: return float(self.state.f64[PS_F_EXP_EYE_H])
    @property
    def y_stand_samples(self) -> int: return int(self.state.i64[PS_I_Y_STAND_N])
    @property
    def y_stand_valid(self) -> bool: return bool(self.state.u8[PS_U_Y_STAND_VALID] != 0)
    @property
    def hmd_y_drop_m(self) -> float: return float(self.state.f64[PS_F_HMD_Y_DROP])
    @property
    def hmd_height_ratio(self) -> float: return float(self.state.f64[PS_F_HMD_H_RATIO])
    @property
    def hmd_live(self) -> bool: return bool(self.state.u8[PS_U_HMD_LIVE] != 0)
    @property
    def hmd_moving_now(self) -> bool: return bool(self.state.u8[PS_U_HMD_MOVING_NOW] != 0)
    @property
    def hmd_moved_recently(self) -> bool: return bool(self.state.u8[PS_U_HMD_MOVED_REC] != 0)
    @property
    def hmd_off_head(self) -> bool: return bool(self.state.u8[PS_U_HMD_OFF_HEAD] != 0)
    @property
    def r_up_y(self) -> np.ndarray: return self.state.r_up_y
    @property
    def mean_cos_knee(self) -> float: return float(self.state.f64[PS_F_MEAN_COS_KNEE])
    @property
    def strict_upright(self) -> bool: return bool(self.state.u8[PS_U_STRICT_UPRIGHT] != 0)
    @property
    def very_upright(self) -> bool: return bool(self.state.u8[PS_U_VERY_UPRIGHT] != 0)
    @property
    def upright_otpe(self) -> bool: return bool(self.state.u8[PS_U_UPRIGHT_OTPE] != 0)
    @property
    def upright_ahr(self) -> bool: return bool(self.state.u8[PS_U_UPRIGHT_AHR] != 0)
    @property
    def p_lying_orient(self) -> float: return float(self.state.f64[PS_F_P_LYING_ORIENT])
    @property
    def step_seq(self) -> int: return int(self.state.i64[PS_I_STEP_SEQ])

    def set_expected_eye_height_m(self, eye_h: float) -> None:
        posture_set_expected_eye_h_njit(self.state, float(eye_h))

    def set_hmd_off_head(self, off_head: bool) -> None:
        posture_set_hmd_off_head_njit(self.state, bool(off_head))

    def on_pause_or_recenter(self) -> None:
        posture_on_pause_or_recenter_njit(self.state)

    def reset(self) -> None:
        posture_reset_njit(self.state)

    def step_direct(
        self,
        dt_s: float,
        phx: float,
        phy: float,
        phz: float,
        has_q: bool,
        qw: float,
        qx: float,
        qy: float,
        qz: float,
        hmd_age_ok: bool,
        r_hip_y: float,
        r_waist_y: float,
        r_ch_y: float,
        r_lth_y: float,
        r_rth_y: float,
        r_lsh_y: float,
        r_rsh_y: float,
        mean_cos_knee_in: float = 1.0,
        hmd_off_head_in: Optional[bool] = None,
    ) -> None:
        off_h = self.hmd_off_head if hmd_off_head_in is None else bool(hmd_off_head_in)
        posture_step_direct_njit(
            self.state, float(dt_s), float(phx), float(phy), float(phz),
            bool(has_q), float(qw), float(qx), float(qy), float(qz), bool(hmd_age_ok),
            float(r_hip_y), float(r_waist_y), float(r_ch_y),
            float(r_lth_y), float(r_rth_y), float(r_lsh_y), float(r_rsh_y),
            float(mean_cos_knee_in), off_h,
        )

    def update_from_skeleton(
        self,
        skeleton: Any,
        now_ns: Optional[int] = None,
        hmd_off_head: Optional[bool] = None,
        shared_bus: Optional[Any] = None,
    ) -> bool:
        if skeleton.pause_tracking:
            return False
        st = self.state
        offs = skeleton.offsets
        posture_set_expected_eye_h_njit(st, float(expected_eye_height_from_offsets_njit(offs)))
        off_h = self.hmd_off_head if hmd_off_head is None else bool(hmd_off_head)
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        lns = int(st.i64[PS_I_LAST_NS])
        if lns == 0:
            st.i64[PS_I_LAST_NS] = t_ns
            dt = 0.0
        else:
            dt = (t_ns - lns) * 1e-9
            st.i64[PS_I_LAST_NS] = t_ns
        if (not math.isfinite(dt)) or dt < 0.0 or dt > 0.5:
            posture_on_pause_or_recenter_njit(st)
            st.i64[PS_I_LAST_NS] = t_ns
            return False

        phx = phy = phz = 0.0
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        has_q = False
        hmd_age_ok = False
        if shared_bus is not None and int(shared_bus.step_seq) > 0:
            phx = float(shared_bus.p_hmd[0])
            phy = float(shared_bus.p_hmd[1])
            phz = float(shared_bus.p_hmd[2])
            has_q = bool(shared_bus.has_q_hmd)
            if has_q:
                qw = float(shared_bus.q_hmd[0])
                qx = float(shared_bus.q_hmd[1])
                qy = float(shared_bus.q_hmd[2])
                qz = float(shared_bus.q_hmd[3])
            hmd_age_ok = bool(shared_bus.hmd_fresh)
        else:
            head = skeleton.head_tracker
            if head is not None and head.send_data and head.has_pos and head.has_rot:
                ldt = int(head.last_data_tick_ns)
                age_ms = max(0.0, (t_ns - ldt) * 1e-6) if ldt > 0 else 0.0
                ph = head.pos
                qh = head.get_adjusted_rot(self._tmp_q4)
                px0, py0, pz0 = float(ph[0]), float(ph[1]), float(ph[2])
                w0, x0, y0, z0 = float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3])
                qn2 = w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0
                if math.isfinite(px0 + py0 + pz0) and math.isfinite(w0 + x0 + y0 + z0) and qn2 > 1e-24:
                    phx, phy, phz = px0, py0, pz0
                    qw, qx, qy, qz = w0, x0, y0, z0
                    has_q = True
                    hmd_age_ok = age_ms <= float(head.hard_packet_age_ms())

        pt = skeleton.pos_trackers
        hip, waist = pt[6], pt[5]
        hip_l = hip if (hip is not None and hip.send_data) else None
        waist_l = waist if (waist is not None and waist.send_data) else None
        pelvis = hip_l or waist_l or hip or waist
        waist_eff = waist_l if hip_l is not None else None
        chest = pt[4] or pt[3]
        l_th, r_th, l_sh, r_sh = pt[7], pt[8], pt[9], pt[10]
        if any(x is None for x in (pelvis, chest, l_th, r_th, l_sh, r_sh)):
            return False

        def _up_y(tr: Any) -> float:
            q = tr.get_physics_rot(self._tmp_q4)
            return float(_quat_up_y_s(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

        def _cos_knee() -> float:
            rs = st.r_scratch
            for off_r, tr_k in ((0, l_th), (9, r_th), (18, l_sh), (27, r_sh)):
                q = tr_k.get_physics_rot(self._tmp_q4)
                qto_mat3_s(float(q[0]), float(q[1]), float(q[2]), float(q[3]), rs, off_r)
            cl = rs[1] * rs[19] + rs[4] * rs[22] + rs[7] * rs[25]
            cr = rs[10] * rs[28] + rs[13] * rs[31] + rs[16] * rs[34]
            return 0.5 * (float(cl) + float(cr))

        use_bus_r = shared_bus is not None and int(shared_bus.step_seq) > 0
        if use_bus_r:
            ra = shared_bus.r_adj_latest
            hip_ok = (ra[4] != 0.0) or (ra[1] != 0.0) or (ra[7] != 0.0)
            ch_ok = (ra[22] != 0.0) or (ra[19] != 0.0) or (ra[25] != 0.0)
            lth_ok = (ra[31] != 0.0) or (ra[28] != 0.0) or (ra[34] != 0.0)
            rth_ok = (ra[40] != 0.0) or (ra[37] != 0.0) or (ra[43] != 0.0)
            lsh_ok = (ra[49] != 0.0) or (ra[46] != 0.0) or (ra[52] != 0.0)
            rsh_ok = (ra[58] != 0.0) or (ra[55] != 0.0) or (ra[61] != 0.0)
            r_hip_y = float(ra[4]) if hip_ok else _up_y(pelvis)
            if waist_eff is not None:
                w_ok = (ra[13] != 0.0) or (ra[10] != 0.0) or (ra[16] != 0.0)
                r_waist_y = float(ra[13]) if w_ok else _up_y(waist_eff)
            else:
                r_waist_y = r_hip_y
            r_ch_y = float(ra[22]) if ch_ok else _up_y(chest)
            r_lth_y = float(ra[31]) if lth_ok else _up_y(l_th)
            r_rth_y = float(ra[40]) if rth_ok else _up_y(r_th)
            r_lsh_y = float(ra[49]) if lsh_ok else _up_y(l_sh)
            r_rsh_y = float(ra[58]) if rsh_ok else _up_y(r_sh)
            if lth_ok and rth_ok and lsh_ok and rsh_ok:
                cl = float(ra[28] * ra[46] + ra[31] * ra[49] + ra[34] * ra[52])
                cr = float(ra[37] * ra[55] + ra[40] * ra[58] + ra[43] * ra[61])
                cos_k = 0.5 * (cl + cr)
            else:
                cos_k = _cos_knee()
        else:
            r_hip_y = _up_y(pelvis)
            r_waist_y = _up_y(waist_eff) if waist_eff is not None else r_hip_y
            r_ch_y = _up_y(chest)
            r_lth_y = _up_y(l_th)
            r_rth_y = _up_y(r_th)
            r_lsh_y = _up_y(l_sh)
            r_rsh_y = _up_y(r_sh)
            cos_k = _cos_knee()

        if hmd_off_head is None and use_bus_r:
            off_h = bool(posture_step_off_head_njit(
                st, dt, phx, phy, phz, has_q, qw, qx, qy, qz, hmd_age_ok,
                shared_bus.r_adj_latest, shared_bus.a_f, shared_bus.ah_f,
                bool(shared_bus.slot_usable[2]), bool(shared_bus.hmd_svf_usable),
            ))
        posture_step_direct_njit(
            st, dt, phx, phy, phz, has_q, qw, qx, qy, qz, hmd_age_ok,
            r_hip_y, r_waist_y, r_ch_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y,
            cos_k, off_h,
        )
        return True


__all__ = [
    "NUM_BODY_SLOTS",
    "OH_25HZ_CAP",
    "OH_25HZ_DT_S",
    "OH_5HZ_CAP",
    "OH_5HZ_DT_S",
    "PS_F_EXP_EYE_H",
    "PS_F_HMD_H_RATIO",
    "PS_F_HMD_ROT_DPS",
    "PS_F_HMD_SPD",
    "PS_F_HMD_Y_DROP",
    "PS_F_LAST_MOVE_CLK",
    "PS_F_LEN",
    "PS_F_MEAN_COS_KNEE",
    "PS_F_MOVE_CLK",
    "PS_F_OH_25HZ_ACC",
    "PS_F_OH_5HZ_ACC",
    "PS_F_P_LYING_ORIENT",
    "PS_F_VEL_ANC_CLK",
    "PS_F_YSTEP_DWELL",
    "PS_F_YSTEP_FROZEN",
    "PS_F_YSTEP_SUM_Y",
    "PS_F_Y_STAND",
    "PS_I_LAST_NS",
    "PS_I_LEN",
    "PS_I_OH_25HZ_W",
    "PS_I_OH_5HZ_W",
    "PS_I_STEP_SEQ",
    "PS_I_YSTEP_CNT",
    "PS_I_YSTEP_MOVES",
    "PS_I_Y_STAND_N",
    "PS_U_HAS_ANC",
    "PS_U_HAS_VEL_ANC",
    "PS_U_HMD_LIVE",
    "PS_U_HMD_MOVED_REC",
    "PS_U_HMD_MOVING_NOW",
    "PS_U_HMD_OFF_HEAD",
    "PS_U_LEN",
    "PS_U_STRICT_UPRIGHT",
    "PS_U_UPRIGHT_AHR",
    "PS_U_UPRIGHT_OTPE",
    "PS_U_VERY_UPRIGHT",
    "PS_U_Y_STAND_VALID",
    "PostureAndStandingState",
    "PostureState",
    "VERY_UPRIGHT_THRESH",
    "Y_STAND_TAU_S",
    "Y_STEP_CLUSTER_M",
    "Y_STEP_DWELL_S",
    "Y_STEP_FRAC",
    "Y_STEP_MIN_MOVES",
    "compute_p_lying_orient_s",
    "expected_eye_height_from_offsets_njit",
    "make_posture_state",
    "posture_on_pause_or_recenter_njit",
    "posture_reset_njit",
    "posture_set_expected_eye_h_njit",
    "posture_set_hmd_off_head_njit",
    "posture_step_direct_njit",
    "posture_step_from_r_adj_bus_njit",
    "posture_step_from_r_adj_njit",
    "posture_step_off_head_njit",
    "smoothstep_s",
]
