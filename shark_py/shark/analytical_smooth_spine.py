"""Closed-form 3D Constant-Arc-Length Cosserat Spine (M2c), FloorDamper & Sig28 (SlimeVR @ 0b6adc1a4)."""
from __future__ import annotations

import math
import struct
import time
from typing import Any, Callable, NamedTuple, Optional, Sequence

import numpy as np
from numba import njit

from shark_py.slimevr.bone import (
    SPINE_LOWER_BONES_12,
    fk_update_njit,
    restore_local_rots_njit,
    set_bone_rot_njit,
    set_bone_rot_raw_njit,
    sync_upper_chest_arms_restore_njit,
)
from shark_py.slimevr.math_quat import (
    DEG_TO_RAD,
    RAD_TO_DEG,
    Quaternion,
    clamp,
    qinv_s,
    qmul_s,
    qnorm_s,
    qto_mat3_s,
)

SPINE_OUT_DIM = OUT_DIM = 12
SLERP_TAU_S, INV_SQRT3 = 0.020, 0.5773502691896257
DEFAULT_BONE_LENGTHS_5 = (0.07949, 0.19991, 0.19991, 0.18464, 0.041122817)

# SpineState scalar index constants (buf[:28] = fs)
SP_BUF_W_SM: int = 0
SP_BUF_STANDING_Y: int = 1
SP_BUF_FLOOR_GAIN: int = 2
SP_BUF_MCK: int = 3
SP_BUF_VEL_PX: int = 4
SP_BUF_VEL_PY: int = 5
SP_BUF_VEL_PZ: int = 6
SP_BUF_VEL_RH_BASE: int = 7
SP_BUF_VEL_RH_END: int = 16
SP_BUF_VEL_T0: int = 16
SP_BUF_VEL_CLK: int = 17
SP_BUF_LIN_SPD: int = 18
SP_BUF_ANG_SPD: int = 19
SP_BUF_EXP_H: int = 20
SP_BUF_CLK: int = 21
SP_BUF_LAST_MOV_T: int = 22
SP_BUF_STEP_DWELL_S: int = 23
SP_BUF_STEP_STILL_S: int = 24
SP_BUF_STEP_SUM_Y: int = 25

# Packed 7-slot 3x3 rotation buffer (rsl, 7*9) Y-axis (up) column indices
_RSL_HIP_UP_Y: int = 4
_RSL_CHEST_UP_Y: int = 22
_RSL_LTH_UP_Y: int = 31
_RSL_RTH_UP_Y: int = 40
_RSL_LSH_UP_Y: int = 49
_RSL_RSH_UP_Y: int = 58

SP_F64_LAST_STEP_MS: int = 0

SP_IST_STAND_N: int = 0
SP_IST_VEL_INIT: int = 1
SP_IST_OFF_HEAD: int = 2
SP_IST_STEP_N: int = 3
SP_IST_LAST_NS: int = 4

SP_U8_ENABLED: int = 0
SP_U8_PAUSED_AUTO_BONE: int = 1
SP_U8_IS_ACTIVE: int = 2
SP_U8_DID_MODIFY_BONES: int = 3


class SpineState(NamedTuple):
    buf: np.ndarray           # (100,) float64: 0:28 fs, 28:37 rh, 37:100 rsl
    deltas: np.ndarray        # (12,) float32: latest solved deltas rad (FP32)
    deltas_f64: np.ndarray    # (12,) float64: latest solved deltas rad (FP64)
    bone_lens: np.ndarray     # (5,) float64: spine bone lengths [neck, uc, ch, wa, hi]
    solved_quats: np.ndarray  # (4, 4) float64: last solved spine quats [w, x, y, z]
    input_quats: np.ndarray   # (7, 4) replay input staging
    solve_work: np.ndarray    # (8, 4, 3) anchors, output, two branches, slopes, tangents, vectors, distances
    q_scratch: np.ndarray     # (8, 4) float64: 0:4 q_base, 4:8 q_tmp
    f64: np.ndarray           # (2,) float64: [LAST_STEP_MS, reserved]
    ist: np.ndarray           # (6,) int64: [STAND_N, VEL_INIT, OFF_HEAD, STEP_N, LAST_NS, reserved]
    u8: np.ndarray            # (4,) uint8: [ENABLED, PAUSED_AUTO_BONE, IS_ACTIVE, DID_MODIFY_BONES]


def make_spine_state(enabled: bool = True) -> SpineState:
    buf = np.zeros(100, dtype=np.float64)
    buf[SP_BUF_FLOOR_GAIN] = 1.0
    buf[SP_BUF_MCK] = 1.0
    buf[SP_BUF_EXP_H] = 1.60
    buf[SP_BUF_LAST_MOV_T] = -1e9
    deltas = np.zeros(OUT_DIM, dtype=np.float32)
    deltas_f64 = np.zeros(OUT_DIM, dtype=np.float64)
    bone_lens = np.array(DEFAULT_BONE_LENGTHS_5, dtype=np.float64)
    solved_quats = np.zeros((4, 4), dtype=np.float64)
    q_scratch = np.zeros((8, 4), dtype=np.float64)
    f64 = np.zeros(2, dtype=np.float64)
    ist = np.zeros(6, dtype=np.int64)
    u8 = np.zeros(4, dtype=np.uint8)
    u8[SP_U8_ENABLED] = 1 if enabled else 0
    return SpineState(buf, deltas, deltas_f64, bone_lens, solved_quats,
                      np.empty((7, 4)), np.empty((8, 4, 3)), q_scratch, f64, ist, u8)


@njit(nogil=True, cache=True)
def smoothstep(u: float) -> float:
    return 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u * u * (3.0 - 2.0 * u))


@njit(nogil=True, cache=True)
def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-clamp(x, -40.0, 40.0)))


@njit(nogil=True, cache=True)
def softplus(x: float) -> float:
    return math.log(1.0 + math.exp(-abs(x))) + (x if x > 0.0 else 0.0)


def x_axis_quat(angle_rad: float) -> Quaternion:
    h = 0.5 * float(angle_rad)
    return Quaternion(math.cos(h), math.sin(h), 0.0, 0.0)


@njit(nogil=True, cache=True)
def _slerp_s(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float, t: float):
    dot = aw * bw + ax * bx + ay * by + az * bz
    if dot < 0.0:
        bw, bx, by, bz, dot = -bw, -bx, -by, -bz, -dot
    if dot > 0.9999995:
        s0, s1 = 1.0 - t, t
    else:
        th = math.acos(clamp(dot, -1.0, 1.0))
        st = math.sqrt(max(1.0 - dot * dot, 1e-24))
        s0, s1 = math.sin((1.0 - t) * th) / st, math.sin(t * th) / st
    ow, ox, oy, oz = s0 * aw + s1 * bw, s0 * ax + s1 * bx, s0 * ay + s1 * by, s0 * az + s1 * bz
    inv = 1.0 / max(math.sqrt(ow * ow + ox * ox + oy * oy + oz * oz), 1e-12)
    return ow * inv, ox * inv, oy * inv, oz * inv


@njit(nogil=True, cache=True)
def compute_raw_deltas_rad_njit(rh: np.ndarray, rs: np.ndarray, out4: np.ndarray) -> None:
    ft = math.atan2(-(rs[11] * rs[19] + rs[14] * rs[22] + rs[17] * rs[25]), rs[10] * rs[19] + rs[13] * rs[22] + rs[16] * rs[25]) * RAD_TO_DEG
    fl = math.atan2(-(rs[2] * rs[10] + rs[5] * rs[13] + rs[8] * rs[16]), rs[1] * rs[10] + rs[4] * rs[13] + rs[7] * rs[16]) * RAD_TO_DEG
    ec = math.atan2(rs[20] * rh[1] + rs[23] * rh[4] + rs[26] * rh[7], rs[19] * rh[1] + rs[22] * rh[4] + rs[25] * rh[7]) * RAD_TO_DEG
    tot, th_ch, th_wa, th_h = ft + fl, math.atan2(rs[23], rs[22]) * RAD_TO_DEG, math.atan2(rs[14], rs[13]) * RAD_TO_DEG, math.atan2(rh[5], rh[4]) * RAD_TO_DEG
    g_fwd, g_wa, wr, eff = smoothstep((th_ch - 24.0) / 36.0), smoothstep((th_wa - 22.0) / 36.0), sigmoid((tot - 28.0) / 7.5), softplus((tot - 8.0) / 3.0) * 3.0
    d_ch = 14.5 * math.tanh((g_fwd * (0.09 * eff * (1.0 - wr) + wr * 0.27 * eff)) / 14.5) * DEG_TO_RAD
    d_wa = 5.0 * math.tanh((g_wa * (0.04 * softplus((fl - 10.0) / 3.0) * 3.0 + 0.05 * wr * softplus((fl - 15.0) / 3.0) * 3.0)) / 5.0) * DEG_TO_RAD
    d_nk = 14.0 * math.tanh((smoothstep((th_ch - 55.0) / 45.0) * wr * (0.10 * softplus(ec / 4.0) * 4.0 + 0.14 * softplus((th_h - 30.0) / 4.0) * 4.0)) / 14.0) * DEG_TO_RAD
    out4[0], out4[1], out4[2], out4[3] = d_nk, d_ch, d_ch, d_wa


@njit(nogil=True, cache=True)
def _sig28_batch_njit(rh: np.ndarray, rs: np.ndarray, out: np.ndarray) -> None:
    for i in range(rh.shape[0]):
        compute_raw_deltas_rad_njit(rh[i], rs[i], out[i])


def compute_raw_deltas_rad(r_hmd: Sequence[float] | np.ndarray, r_sl: Sequence[float] | np.ndarray, out4: Optional[np.ndarray] = None) -> np.ndarray:
    dst = np.empty(4, dtype=np.float64) if out4 is None else out4
    compute_raw_deltas_rad_njit(np.asarray(r_hmd, dtype=np.float64).ravel(), np.asarray(r_sl, dtype=np.float64).ravel(), dst)
    return dst


def compute_raw_deltas_rad_batch(r_hmd: np.ndarray, r_sl: np.ndarray) -> np.ndarray:
    rh, rs = np.ascontiguousarray(r_hmd, dtype=np.float64), np.ascontiguousarray(r_sl, dtype=np.float64)
    out = np.empty((rh.shape[0], 4), dtype=np.float64)
    _sig28_batch_njit(rh.reshape(rh.shape[0], 9), rs.reshape(rs.shape[0], -1), out)
    return out


@njit(nogil=True, cache=True)
def step_floor_damper_njit(
    phx: float, phy: float, phz: float, rh: np.ndarray, rsl: np.ndarray,
    dt_s: float, fallback_y: float, fs: np.ndarray, ist: np.ndarray,
    use_shared_stand: bool = False, shared_y_stand: float = 0.0, shared_y_valid: bool = False,
) -> float:
    r_hp = rsl[_RSL_HIP_UP_Y]
    r_ch = rsl[_RSL_CHEST_UP_Y]
    r_lt = rsl[_RSL_LTH_UP_Y]
    r_rt = rsl[_RSL_RTH_UP_Y]
    mck = 0.5 * (
        rsl[28] * rsl[46] + r_lt * rsl[_RSL_LSH_UP_Y] + rsl[34] * rsl[52]
        + rsl[37] * rsl[55] + r_rt * rsl[_RSL_RSH_UP_Y] + rsl[43] * rsl[61]
    )
    fs[SP_BUF_MCK] = mck
    exp_h = fs[SP_BUF_EXP_H]
    if use_shared_stand:
        if shared_y_valid and math.isfinite(shared_y_stand):
            fs[SP_BUF_STANDING_Y] = shared_y_stand
            if ist[SP_IST_STAND_N] < 5:
                ist[SP_IST_STAND_N] = 5
            ref_y = shared_y_stand
            has_ref = True
        else:
            ref_y = fallback_y
            has_ref = math.isfinite(fallback_y) and fallback_y > 0.25
    else:
        fs[SP_BUF_VEL_CLK] += dt_s
        fs[SP_BUF_CLK] += dt_s
        if ist[SP_IST_VEL_INIT] == 0:
            fs[SP_BUF_VEL_PX] = phx
            fs[SP_BUF_VEL_PY] = phy
            fs[SP_BUF_VEL_PZ] = phz
            fs[SP_BUF_VEL_RH_BASE:SP_BUF_VEL_RH_END] = rh[:9]
            fs[SP_BUF_VEL_T0] = fs[SP_BUF_VEL_CLK]
            ist[SP_IST_VEL_INIT] = 1
            fs[SP_BUF_LIN_SPD] = 0.0
            fs[SP_BUF_ANG_SPD] = 0.0
        elif fs[SP_BUF_VEL_CLK] - fs[SP_BUF_VEL_T0] >= 0.18:
            dta = fs[SP_BUF_VEL_CLK] - fs[SP_BUF_VEL_T0]
            fs[SP_BUF_LIN_SPD] = math.sqrt(
                (phx - fs[SP_BUF_VEL_PX]) ** 2
                + (phy - fs[SP_BUF_VEL_PY]) ** 2
                + (phz - fs[SP_BUF_VEL_PZ]) ** 2
            ) / dta
            tr = float(np.dot(fs[SP_BUF_VEL_RH_BASE:SP_BUF_VEL_RH_END], rh[:9]))
            fs[SP_BUF_ANG_SPD] = math.acos(clamp((tr - 1.0) * 0.5, -1.0, 1.0)) / dta
            fs[SP_BUF_VEL_PX] = phx
            fs[SP_BUF_VEL_PY] = phy
            fs[SP_BUF_VEL_PZ] = phz
            fs[SP_BUF_VEL_RH_BASE:SP_BUF_VEL_RH_END] = rh[:9]
            fs[SP_BUF_VEL_T0] = fs[SP_BUF_VEL_CLK]
        mov = (fs[SP_BUF_LIN_SPD] > 0.015) or (fs[SP_BUF_ANG_SPD] > 0.04)
        if mov:
            fs[SP_BUF_LAST_MOV_T] = fs[SP_BUF_CLK]
        mov_rec = (fs[SP_BUF_CLK] - fs[SP_BUF_LAST_MOV_T]) <= 0.60
        phy_ok = math.isfinite(phy) and (phx * phx + phy * phy + phz * phz > 1e-6)
        off_hd = ist[SP_IST_OFF_HEAD] != 0
        if phy_ok and (phy > 0.25 or mov) and r_ch > 0.90 and r_hp > 0.90 and r_lt > 0.90 and r_rt > 0.90 and mck > 0.85:
            if ist[SP_IST_STAND_N] < 40:
                if ist[SP_IST_STAND_N] < 5 or (mov and (not off_hd) and phy >= fs[SP_BUF_STANDING_Y] - 0.12 * exp_h):
                    fs[SP_BUF_STANDING_Y] = phy if ist[SP_IST_STAND_N] == 0 else (0.9 * fs[SP_BUF_STANDING_Y] + 0.1 * phy)
                    ist[SP_IST_STAND_N] += 1
            elif mov and (not off_hd) and phy >= fs[SP_BUF_STANDING_Y] - 0.12 * exp_h:
                fs[SP_BUF_STANDING_Y] += clamp(1.0 - math.exp(-(dt_s / 4.0)), 0.0005, 0.02) * (phy - fs[SP_BUF_STANDING_Y])
        reset_step = True
        if ist[SP_IST_STAND_N] >= 5 and abs(phy - fs[SP_BUF_STANDING_Y]) > 0.12 * exp_h and phy_ok and (not off_hd):
            r_ls = rsl[_RSL_LSH_UP_Y]
            r_rs = rsl[_RSL_RSH_UP_Y]
            if r_ch > 0.88 and r_hp > 0.88 and r_lt > 0.85 and r_rt > 0.85 and r_ls > 0.78 and r_rs > 0.78 and mck > 0.80:
                if not mov_rec:
                    fs[SP_BUF_STEP_STILL_S] += dt_s
                    reset_step = fs[SP_BUF_STEP_STILL_S] > 1.0
                else:
                    fs[SP_BUF_STEP_STILL_S] = 0.0
                    reset_step = False
                    if r_ch > 0.90 and r_hp > 0.90 and r_lt > 0.90 and r_rt > 0.90 and r_ls > 0.85 and r_rs > 0.85 and mck > 0.85:
                        if ist[SP_IST_STEP_N] > 0 and abs(phy - fs[SP_BUF_STEP_SUM_Y] / ist[SP_IST_STEP_N]) <= 0.12:
                            fs[SP_BUF_STEP_SUM_Y] += phy
                            ist[SP_IST_STEP_N] += 1
                            fs[SP_BUF_STEP_DWELL_S] += dt_s
                        else:
                            fs[SP_BUF_STEP_SUM_Y] = phy
                            ist[SP_IST_STEP_N] = 1
                            fs[SP_BUF_STEP_DWELL_S] = dt_s
                        if fs[SP_BUF_STEP_DWELL_S] >= 2.5 and ist[SP_IST_STEP_N] > 0:
                            fs[SP_BUF_STANDING_Y] = fs[SP_BUF_STEP_SUM_Y] / ist[SP_IST_STEP_N]
                            ist[SP_IST_STAND_N] = max(ist[SP_IST_STAND_N], 40)
                            reset_step = True
        if reset_step:
            fs[SP_BUF_STEP_DWELL_S] = 0.0
            fs[SP_BUF_STEP_STILL_S] = 0.0
            fs[SP_BUF_STEP_SUM_Y] = 0.0
            ist[SP_IST_STEP_N] = 0
        ref_y = fs[SP_BUF_STANDING_Y] if ist[SP_IST_STAND_N] >= 5 else fallback_y
        has_ref = (ist[SP_IST_STAND_N] >= 5) or (math.isfinite(fallback_y) and fallback_y > 0.25)
    tgt = 0.25 if (has_ref and (ref_y - phy) > clamp(0.305 * exp_h, 0.42, 0.58) and mck < 0.72) else 1.0
    fs[SP_BUF_FLOOR_GAIN] += clamp(
        1.0 - math.exp(-(dt_s / (0.15 if tgt < fs[SP_BUF_FLOOR_GAIN] else 0.55))), 0.005, 1.0
    ) * (tgt - fs[SP_BUF_FLOOR_GAIN])
    return fs[SP_BUF_FLOOR_GAIN]


@njit(nogil=True, cache=True)
def step_gate_and_damper_njit(
    phx: float, phy: float, phz: float, rh: np.ndarray, rsl: np.ndarray,
    dt_s: float, apply_damper: bool, apply_smooth: bool, fallback_y: float,
    fs: np.ndarray, ist: np.ndarray,
    use_shared_stand: bool = False, shared_y_stand: float = 0.0, shared_y_valid: bool = False,
) -> float:
    uhx, uhy, uhz, ucx, ucy, ucz, upx, upy, upz = rh[1], rh[4], rh[7], rsl[19], rsl[_RSL_CHEST_UP_Y], rsl[25], rsl[1], rsl[_RSL_HIP_UP_Y], rsl[7]
    ih, ic = 1.0 / max(math.hypot(uhx, uhz), 1e-12), 1.0 / max(math.hypot(ucx, ucz), 1e-12)
    w_c = smoothstep(((ucy - uhy) * smoothstep(((uhx * ih) * (ucx * ic) + (uhz * ih) * (ucz * ic) + 0.1) / 0.5) - 0.03) / 0.12)
    raw_d = step_floor_damper_njit(
        phx, phy, phz, rh, rsl, dt_s, fallback_y, fs, ist,
        use_shared_stand, shared_y_stand, shared_y_valid,
    ) if apply_damper else 1.0
    g_nl = smoothstep((upy - 0.35) / 0.22) * smoothstep((0.5 * (rsl[_RSL_LSH_UP_Y] + rsl[_RSL_RSH_UP_Y]) - 0.30) / 0.35)
    g_act, tilt_ch = 0.0, 0.0
    if g_nl > 0.0:
        tilt_ch, tilt_hd, tilt_hp = math.acos(clamp(ucy, -1.0, 1.0)) * RAD_TO_DEG, math.acos(clamp(uhy, -1.0, 1.0)) * RAD_TO_DEG, math.acos(clamp(upy, -1.0, 1.0)) * RAD_TO_DEG
        ang_ch, ang_hc = math.acos(clamp(ucx * upx + ucy * upy + ucz * upz, -1.0, 1.0)) * RAD_TO_DEG, math.acos(clamp(uhx * ucx + uhy * ucy + uhz * ucz, -1.0, 1.0)) * RAD_TO_DEG
        sleg = smoothstep((0.5 * (rsl[_RSL_LTH_UP_Y] + rsl[_RSL_RTH_UP_Y]) - 0.65) / 0.20)
        csup = 1.0 - (1.0 - sleg) * (1.0 - smoothstep((tilt_ch - 45.0) / 18.0))
        g_t, g_b = smoothstep((tilt_ch + 0.35 * w_c * max(tilt_hd - tilt_ch, 0.0) - 20.0) / 14.0), smoothstep(((ang_ch + 0.45 * ang_hc) - 18.0) / 22.0)
        g_act = g_nl * csup * max(g_t * g_b, sleg * smoothstep((tilt_hp - 12.0) / 16.0) * smoothstep((ang_ch - 12.0) / 14.0))
    if g_act > 0.0:
        df = smoothstep((tilt_ch - 76.0) / 16.0)
        w_eff = g_act * (min(raw_d + (1.0 - raw_d) * df, 1.0 - 0.75 * smoothstep((0.68 - fs[SP_BUF_MCK]) / 0.30) * (1.0 - df)) if apply_damper else 1.0)
    else:
        w_eff = 0.0
    fs[SP_BUF_W_SM] += (clamp(1.0 - math.exp(-(clamp(dt_s, 0.0005, 0.1) / SLERP_TAU_S)), 0.01, 1.0) if apply_smooth else 1.0) * (w_eff - fs[SP_BUF_W_SM])
    return w_c


@njit(nogil=True, cache=True)
def _s2sig(s: float, sbr: np.ndarray, sigbr: np.ndarray, cseg: np.ndarray) -> float:
    for k in range(5):
        if s <= sbr[k + 1] or k == 4:
            return sigbr[k] + cseg[k] * (s - sbr[k])
    return sigbr[5]


@njit(nogil=True, cache=True)
def _eval_branch(bl: np.ndarray, ua: np.ndarray, c0: float, c1: float, c2: float, c3: float, sch: float, swa: float, nkeep: float, ckeep: float, pchip: bool, out: np.ndarray, work: np.ndarray) -> None:
    l0, l1, l2, l3, l4 = bl[0], bl[1], bl[2], bl[3], bl[4]
    sbr = (0.0, l0, l0 + l1, l0 + l1 + l2, l0 + l1 + l2 + l3, l0 + l1 + l2 + l3 + l4)
    cseg = (c0, c1, c2, c3, c3)
    sigbr = work[7].ravel()
    sigbr[0] = 0.0
    for k in range(5):
        sigbr[k + 1] = sigbr[k] + cseg[k] * (sbr[k + 1] - sbr[k])
    sa = (_s2sig(0.0, sbr, sigbr, cseg), _s2sig(l0 + sch * l1, sbr, sigbr, cseg), _s2sig(l0 + l1 + l2 + swa * l3, sbr, sigbr, cseg), _s2sig(l0 + l1 + l2 + l3 + 0.5 * l4, sbr, sigbr, cseg))
    h, sl, m = work[6, 0], work[4], work[5]
    for k in range(3):
        h[k] = max(sa[k + 1] - sa[k], 1e-6)
        for d in range(3):
            sl[k, d] = (ua[k + 1, d] - ua[k, d]) / h[k]
    m[0], m[3] = sl[0], sl[2]
    for k in (1, 2):
        h0, h1 = h[k - 1], h[k]
        w1, w2 = 2.0 * h1 + h0, h1 + 2.0 * h0
        for d in range(3):
            s0, s1 = sl[k - 1, d], sl[k, d]
            if not pchip:
                m[k, d] = (h1 * s0 + h0 * s1) / (h0 + h1)
            elif s0 * s1 <= 0.0:
                m[k, d] = 0.0
            else:
                den = w1 * (s1 if abs(s1) > 1e-12 else 1e-12) + w2 * (s0 if abs(s0) > 1e-12 else 1e-12)
                m[k, d] = ((w1 + w2) * s0 * s1 / den) if abs(den) > 1e-12 else 0.0
    for b in range(4):
        mid, half, svec = 0.5 * (sbr[b] + sbr[b + 1]), 0.5 * (sbr[b + 1] - sbr[b]) * INV_SQRT3, work[6, 1]
        svec.fill(0.0)
        for gp in (-1.0, 1.0):
            sg = _s2sig(mid + gp * half, sbr, sigbr, cseg)
            idx = 2 if sg >= sa[2] else (1 if sg >= sa[1] else 0)
            hk = h[idx]
            tau = (sg - sa[idx]) / hk
            t2, t3 = tau * tau, tau * tau * tau
            p = work[6, 2]
            for d in range(3):
                p[d] = (2.0 * t3 - 3.0 * t2 + 1.0) * ua[idx, d] + ((t3 - 2.0 * t2 + tau) * hk) * m[idx, d] + (-2.0 * t3 + 3.0 * t2) * ua[idx + 1, d] + ((t3 - t2) * hk) * m[idx + 1, d]
            norm = max(math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]), 1e-12)
            for d in range(3):
                svec[d] += p[d] / norm
        norm = max(math.sqrt(svec[0] * svec[0] + svec[1] * svec[1] + svec[2] * svec[2]), 1e-12)
        for d in range(3):
            out[b, d] = svec[d] / norm
    for b, keep, ai in ((0, nkeep, 0), (2, ckeep, 1)):
        if keep > 0.0:
            v = work[6, 2]
            for d in range(3):
                v[d] = (1.0 - keep) * out[b, d] + keep * ua[ai, d]
            norm = max(math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), 1e-12)
            for d in range(3):
                out[b, d] = v[d] / norm


@njit(nogil=True, cache=True)
def _anat_limit(ub: np.ndarray, b: int, ref: np.ndarray, soft: float, span: float, k: np.ndarray) -> None:
    dot = clamp(float(np.dot(ub[b], ref)), -1.0, 1.0)
    th = math.acos(dot) * RAD_TO_DEG
    if th <= soft:
        return
    for d in range(3):
        k[d] = ub[b, d] - dot * ref[d]
    kn = math.sqrt(float(np.dot(k, k)))
    if kn <= 1e-9:
        return
    lim = (soft + span * math.tanh((th - soft) / span)) * DEG_TO_RAD
    c, s = math.cos(lim), math.sin(lim) / kn
    for d in range(3):
        k[d] = c * ref[d] + s * k[d]
    norm = max(math.sqrt(float(np.dot(k, k))), 1e-12)
    for d in range(3):
        ub[b, d] = k[d] / norm


@njit(nogil=True, cache=True)
def _solve_bone(q0: np.ndarray, qk: np.ndarray, t3: np.ndarray, alpha: float, out_q: np.ndarray, out_d: np.ndarray, doff: int) -> None:
    qw, qx, qy, qz = qk[0], qk[1], qk[2], qk[3]
    ax, ay, az = 2.0 * (qx * qy - qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qx * qw)
    tx, ty, tz = t3[0], t3[1], t3[2]
    c = clamp(ax * tx + ay * ty + az * tz, -1.0, 1.0)
    if c < -0.9999:
        rx, ry = (1.0, 0.0) if abs(ax) < 0.8 else (0.0, 1.0)
        ox, oy, oz = -az * ry, az * rx, ax * ry - ay * rx
        io = 1.0 / max(math.sqrt(ox * ox + oy * oy + oz * oz), 1e-12)
        fw, fx, fy, fz = 0.0, ox * io, oy * io, oz * io
    else:
        kx, ky, kz, rw = ay * tz - az * ty, az * tx - ax * tz, ax * ty - ay * tx, 1.0 + c
        ir = 1.0 / max(math.sqrt(rw * rw + kx * kx + ky * ky + kz * kz), 1e-12)
        fw, fx, fy, fz = rw * ir, kx * ir, ky * ir, kz * ir
    cw, cx, cy, cz = qmul_s(fw, fx, fy, fz, qw, qx, qy, qz)
    ic = 1.0 / max(math.sqrt(cw * cw + cx * cx + cy * cy + cz * cz), 1e-12)
    ow, ox, oy, oz = _slerp_s(q0[0], q0[1], q0[2], q0[3], cw * ic, cx * ic, cy * ic, cz * ic, alpha)
    out_q[0], out_q[1], out_q[2], out_q[3] = ow, ox, oy, oz
    dw, dx, dy, dz = qmul_s(q0[0], -q0[1], -q0[2], -q0[3], ow, ox, oy, oz)
    if dw < 0.0:
        dw, dx, dy, dz = -dw, -dx, -dy, -dz
    vn = math.sqrt(dx * dx + dy * dy + dz * dz)
    sc = (2.0 * math.atan2(vn, dw) / vn) if vn > 1e-12 else 0.0
    out_d[doff], out_d[doff + 1], out_d[doff + 2] = dx * sc, dy * sc, dz * sc


@njit(nogil=True, cache=True)
def solve_m2c_cosserat_njit(rh: np.ndarray, rsl: np.ndarray, bl5: np.ndarray, w_c: float, w_sm: float, q_base: np.ndarray, q_wak: np.ndarray, ded_nk: bool, ded_uc: bool, out_q: np.ndarray, out_d: np.ndarray, work=None) -> None:
    if work is None:
        work = np.empty((8, 4, 3))
    ua, ub = work[0], work[1]
    w, x, y, z = q_wak[0], q_wak[1], q_wak[2], q_wak[3]
    for k, vx, vy, vz in ((0, rh[1], rh[4], rh[7]), (1, rsl[19], rsl[22], rsl[25]), (2, 2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)), (3, rsl[1], rsl[4], rsl[7])):
        iv = 1.0 / max(math.sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
        ua[k, 0], ua[k, 1], ua[k, 2] = vx * iv, vy * iv, vz * iv
    if w_c <= 0.0:
        _eval_branch(bl5, ua, 1.0, 1.0, 1.3, 1.2, 0.80, 0.25, 0.85, 0.0, True, ub, work)
    elif w_c >= 1.0:
        _eval_branch(bl5, ua, 1.0, 1.5, 0.35, 1.5, 1.15, 0.50, 0.90, 0.65, False, ub, work)
    else:
        us, uc = work[2], work[3]
        _eval_branch(bl5, ua, 1.0, 1.0, 1.3, 1.2, 0.80, 0.25, 0.85, 0.0, True, us, work)
        _eval_branch(bl5, ua, 1.0, 1.5, 0.35, 1.5, 1.15, 0.50, 0.90, 0.65, False, uc, work)
        for b in range(4):
            v = work[6, 2]
            for d in range(3):
                v[d] = (1.0 - w_c) * us[b, d] + w_c * uc[b, d]
            norm = max(math.sqrt(float(np.dot(v, v))), 1e-12)
            for d in range(3):
                ub[b, d] = v[d] / norm
    _anat_limit(ub, 3, ua[3], 42.0, 16.0, work[6, 2])
    _anat_limit(ub, 2, ub[3], 28.0, 14.0, work[6, 2])
    _anat_limit(ub, 1, ub[2], 26.0, 14.0, work[6, 2])
    _anat_limit(ub, 0, ub[1], 52.0, 20.0, work[6, 2])
    if not ded_nk:
        _solve_bone(q_base[0], q_base[0], ub[0], w_sm, out_q[0], out_d, 0)
    else:
        out_d[0:3] = 0.0
    if not ded_uc:
        _solve_bone(q_base[1], q_base[1], ub[1], w_sm, out_q[1], out_d, 3)
    else:
        out_d[3:6] = 0.0
    _solve_bone(q_base[2], q_base[2], ub[2], w_sm, out_q[2], out_d, 6)
    _solve_bone(q_base[3], q_wak, ub[3], w_sm, out_q[3], out_d, 9)


@njit(nogil=True, cache=True)
def step_direct_njit(ph: np.ndarray, qh: np.ndarray, qi: np.ndarray, bl5: np.ndarray, has_bl: bool, dt_s: float, apply_damper: bool, apply_smooth: bool, fb_y: float, mode_6t: bool, fs: np.ndarray, ist: np.ndarray, rh: np.ndarray, rsl: np.ndarray, out_q: np.ndarray, out_d: np.ndarray, work=None, q_scratch=None) -> None:
    qto_mat3_s(qh[0], qh[1], qh[2], qh[3], rh, 0)
    for j in range(7):
        qto_mat3_s(qi[j, 0], qi[j, 1], qi[j, 2], qi[j, 3], rsl, j * 9)
    q_hp, q_ch = qnorm_s(qi[0, 0], qi[0, 1], qi[0, 2], qi[0, 3]), qnorm_s(qi[2, 0], qi[2, 1], qi[2, 2], qi[2, 3])
    q_wa0 = _slerp_s(*q_ch, *q_hp, 0.30) if mode_6t else qnorm_s(qi[1, 0], qi[1, 1], qi[1, 2], qi[1, 3])
    fs[SP_BUF_EXP_H] = clamp((float(bl5.sum()) / 0.66) * 1.60, 1.10, 2.20) if has_bl else 1.60
    ist[SP_IST_OFF_HEAD] = 0
    w_c = step_gate_and_damper_njit(ph[0], ph[1], ph[2], rh, rsl, dt_s, apply_damper, apply_smooth, fb_y, fs, ist)
    q_hk = qnorm_s(qh[0], qh[1], qh[2], qh[3])
    if q_hk[0] == 0.0 and q_hk[1] == 0.0 and q_hk[2] == 0.0 and q_hk[3] == 0.0:
        q_hk = (1.0, 0.0, 0.0, 0.0)
    if fs[SP_BUF_W_SM] < 1e-6:
        out_d[:] = 0.0
        for c in range(4):
            out_q[0, c], out_q[1, c], out_q[2, c], out_q[3, c] = q_hk[c], q_ch[c], q_ch[c], q_wa0[c]
        return
    if q_scratch is None:
        q_scratch = np.empty((5, 4))
    qb, qwk, q_wak = q_scratch[:4], q_scratch[4], (_slerp_s(*q_ch, *q_hp, 0.06 + 0.35 * w_c) if mode_6t else q_wa0)
    for c in range(4):
        qb[0, c], qb[1, c], qb[2, c], qb[3, c], qwk[c] = q_hk[c], q_ch[c], q_ch[c], q_wa0[c], q_wak[c]
    solve_m2c_cosserat_njit(rh, rsl, bl5, w_c, fs[SP_BUF_W_SM], qb, qwk, False, False, out_q, out_d, work)


@njit(nogil=True, cache=True)
def spine_reset_njit(sp: SpineState) -> None:
    sy = sp.buf[SP_BUF_STANDING_Y]
    ns = sp.ist[SP_IST_STAND_N]
    for i in range(28):
        sp.buf[i] = 0.0
    for i in range(6):
        sp.ist[i] = 0
    sp.buf[SP_BUF_STANDING_Y] = sy
    sp.ist[SP_IST_STAND_N] = ns
    sp.buf[SP_BUF_FLOOR_GAIN] = 1.0
    sp.buf[SP_BUF_MCK] = 1.0
    sp.buf[SP_BUF_EXP_H] = 1.60
    sp.buf[SP_BUF_LAST_MOV_T] = -1e9
    for i in range(OUT_DIM):
        sp.deltas_f64[i] = 0.0
        sp.deltas[i] = np.float32(0.0)
    for r in range(4):
        for c in range(4):
            sp.solved_quats[r, c] = 0.0
    sp.u8[SP_U8_IS_ACTIVE] = 0
    sp.u8[SP_U8_DID_MODIFY_BONES] = 0


@njit(nogil=True, cache=True)
def spine_reset_all_njit(sp: SpineState) -> None:
    sp.buf[SP_BUF_STANDING_Y] = 0.0
    sp.ist[SP_IST_STAND_N] = 0
    spine_reset_njit(sp)


@njit(nogil=True, cache=True)
def spine_hold_inactive_njit(sp: SpineState) -> None:
    if (
        sp.u8[SP_U8_IS_ACTIVE] != 0
        or sp.buf[SP_BUF_W_SM] != 0.0
        or sp.ist[SP_IST_LAST_NS] != 0
        or sp.ist[SP_IST_VEL_INIT] != 0
    ):
        spine_reset_njit(sp)
    else:
        sp.u8[SP_U8_IS_ACTIVE] = 0
        sp.u8[SP_U8_DID_MODIFY_BONES] = 0


@njit(nogil=True, cache=True)
def spine_update_njit(
    sp: SpineState,
    now_ns: int,
    pause_tracking: bool,
    is_hmd_lost: bool,
    has_required: bool,
    has_hip_t: bool,
    has_waist_t: bool,
    ded_nk: bool,
    ded_uc: bool,
    p_hmd3: np.ndarray,
    q_hmd4: np.ndarray,
    q_body7: np.ndarray,
    k9_damped_mask: int,
    k9_eff_q: np.ndarray,
    ah_yaw_rad: np.ndarray,
    ah_off_head: bool,
    ah_fallback_y: float,
    bone_len: np.ndarray,
    bone_local_rot: np.ndarray,
    bone_rot_offset: np.ndarray,
    bone_global_rot: np.ndarray,
    bone_head_pos: np.ndarray,
    bone_tail_pos: np.ndarray,
    bone_local_pos: np.ndarray,
    bone_order: np.ndarray,
    n_head_bones: int,
    bone_parent: np.ndarray,
    bone_attach: np.ndarray,
    pre_spine_rot: np.ndarray,
    pre_arm_rot: np.ndarray,
    enforce_c: bool,
    pre_spine_saved: bool,
    pre_arm_mask: int,
    arm_trk_mask: int,
    use_shared_stand: bool = False,
    shared_y_stand: float = 0.0,
    shared_y_valid: bool = False,
) -> bool:
    sp.u8[SP_U8_DID_MODIFY_BONES] = 0
    if sp.u8[SP_U8_ENABLED] == 0 or sp.u8[SP_U8_PAUSED_AUTO_BONE] != 0 or pause_tracking:
        sp.u8[SP_U8_IS_ACTIVE] = 0
        return False
    if is_hmd_lost or (not has_required):
        spine_hold_inactive_njit(sp)
        return False
    ph0, ph1, ph2 = p_hmd3[0], p_hmd3[1], p_hmd3[2]
    qh0, qh1, qh2, qh3 = q_hmd4[0], q_hmd4[1], q_hmd4[2], q_hmd4[3]
    qhn2 = qh0 * qh0 + qh1 * qh1 + qh2 * qh2 + qh3 * qh3
    if (not math.isfinite(ph0 + ph1 + ph2)) or (not math.isfinite(qhn2)) or qhn2 <= 1e-24:
        sp.u8[SP_U8_IS_ACTIVE] = 0
        for i in range(OUT_DIM):
            sp.deltas_f64[i] = 0.0
            sp.deltas[i] = np.float32(0.0)
        return False
    fs = sp.buf[:28]
    rh = sp.buf[28:37]
    rsl = sp.buf[37:100]
    bl5 = sp.bone_lens
    qb = sp.q_scratch[:4]
    qt = sp.q_scratch[4:]
    qto_mat3_s(qh0, qh1, qh2, qh3, rh, 0)
    w_slot = 1 if (has_hip_t and has_waist_t) else 0
    for idx in range(7):
        slot = 0 if idx == 0 else (w_slot if idx == 1 else idx)
        if (k9_damped_mask & (1 << slot)) != 0:
            w, x, y, z = k9_eff_q[slot, 0], k9_eff_q[slot, 1], k9_eff_q[slot, 2], k9_eff_q[slot, 3]
        else:
            w, x, y, z = q_body7[idx, 0], q_body7[idx, 1], q_body7[idx, 2], q_body7[idx, 3]
            yr = ah_yaw_rad[slot]
            if not math.isfinite(yr):
                sp.u8[SP_U8_IS_ACTIVE] = 0
                for i in range(OUT_DIM):
                    sp.deltas_f64[i] = 0.0
                    sp.deltas[i] = np.float32(0.0)
                return False
            if yr != 0.0:
                cw, sy = math.cos(0.5 * yr), math.sin(0.5 * yr)
                w, x, y, z = cw * w - sy * y, cw * x + sy * z, cw * y + sy * w, cw * z - sy * x
        n2 = w * w + x * x + y * y + z * z
        if (not math.isfinite(n2)) or n2 <= 1e-24:
            sp.u8[SP_U8_IS_ACTIVE] = 0
            for i in range(OUT_DIM):
                sp.deltas_f64[i] = 0.0
                sp.deltas[i] = np.float32(0.0)
            return False
        inv = 1.0 / math.sqrt(n2)
        w, x, y, z = w * inv, x * inv, y * inv, z * inv
        qto_mat3_s(w, x, y, z, rsl, idx * 9)
        if idx == 0:
            qt[0, 0], qt[0, 1], qt[0, 2], qt[0, 3] = w, x, y, z
        elif idx == 2:
            qt[1, 0], qt[1, 1], qt[1, 2], qt[1, 3] = w, x, y, z
    if sp.ist[SP_IST_LAST_NS] == 0:
        dt_s = 0.005
    else:
        d = (now_ns - sp.ist[SP_IST_LAST_NS]) * 1e-9
        if d > 0.25:
            spine_reset_njit(sp)
            dt_s = 0.005
        else:
            dt_s = clamp(d, 0.0005, 0.10)
    sp.ist[SP_IST_LAST_NS] = now_ns
    sp_l = bone_len[2] + bone_len[3] + bone_len[5] + bone_len[6] + bone_len[7]
    lg_l = bone_len[11] + bone_len[15]
    fs[SP_BUF_EXP_H] = clamp(sp_l + lg_l + 0.02, 1.10, 2.20) if lg_l > 0.2 else clamp((sp_l / 0.66) * 1.60, 1.10, 2.20)
    sp.ist[SP_IST_OFF_HEAD] = 1 if ah_off_head else 0
    w_c = step_gate_and_damper_njit(
        ph0, ph1, ph2, rh, rsl, dt_s, True, True, ah_fallback_y, fs, sp.ist,
        use_shared_stand, shared_y_stand, shared_y_valid,
    )
    if fs[SP_BUF_W_SM] < 1e-6:
        for i in range(OUT_DIM):
            sp.deltas_f64[i] = 0.0
            sp.deltas[i] = np.float32(0.0)
        sp.u8[SP_U8_IS_ACTIVE] = 1
        return False
    bl5[0] = max(bone_len[2], 1e-4)
    bl5[1] = max(bone_len[3], 1e-4)
    bl5[2] = max(bone_len[5], 1e-4)
    bl5[3] = max(bone_len[6], 1e-4)
    bl5[4] = max(bone_len[7], 1e-4)
    use_pre = enforce_c and pre_spine_saved
    for c in range(4):
        qb[0, c] = bone_local_rot[2, c]
        qb[1, c] = pre_spine_rot[0, c] if use_pre else bone_local_rot[3, c]
        qb[2, c] = pre_spine_rot[1, c] if use_pre else bone_local_rot[5, c]
        qb[3, c] = pre_spine_rot[2, c] if use_pre else bone_local_rot[6, c]
    for k in range(4):
        n2 = qb[k, 0] * qb[k, 0] + qb[k, 1] * qb[k, 1] + qb[k, 2] * qb[k, 2] + qb[k, 3] * qb[k, 3]
        if (not math.isfinite(n2)) or n2 <= 1e-24:
            sp.u8[SP_U8_IS_ACTIVE] = 0
            for i in range(OUT_DIM):
                sp.deltas_f64[i] = 0.0
                sp.deltas[i] = np.float32(0.0)
            return False
    if has_hip_t and has_waist_t:
        w2, x2, y2, z2 = qnorm_s(qb[3, 0], qb[3, 1], qb[3, 2], qb[3, 3])
    else:
        w2, x2, y2, z2 = _slerp_s(qt[1, 0], qt[1, 1], qt[1, 2], qt[1, 3], qt[0, 0], qt[0, 1], qt[0, 2], qt[0, 3], 0.06 + 0.35 * w_c)
    qt[2, 0], qt[2, 1], qt[2, 2], qt[2, 3] = w2, x2, y2, z2
    solve_m2c_cosserat_njit(rh, rsl, bl5, w_c, fs[SP_BUF_W_SM], qb, qt[2], ded_nk, ded_uc, sp.solved_quats, sp.deltas_f64, sp.solve_work)
    for i in range(OUT_DIM):
        sp.deltas[i] = np.float32(sp.deltas_f64[i])
    if not ded_nk:
        set_bone_rot_raw_njit(bone_local_rot, 2, sp.solved_quats[0, 0], sp.solved_quats[0, 1], sp.solved_quats[0, 2], sp.solved_quats[0, 3])
    if not ded_uc:
        set_bone_rot_raw_njit(bone_local_rot, 3, sp.solved_quats[1, 0], sp.solved_quats[1, 1], sp.solved_quats[1, 2], sp.solved_quats[1, 3])
    elif use_pre:
        for c in range(4):
            bone_local_rot[3, c] = pre_spine_rot[0, c]
    rmask = pre_arm_mask if (enforce_c and pre_arm_mask != 0) else 0
    arm_pres_mask = (
        ((1 << 19) if (arm_trk_mask & (1 << 0)) != 0 else 0)
        | ((1 << 15) if (arm_trk_mask & (1 << 1)) != 0 else 0)
        | ((1 << 13) if (arm_trk_mask & (1 << 2)) != 0 else 0)
        | ((1 << 17) if (arm_trk_mask & (1 << 3)) != 0 else 0)
        | ((1 << 20) if (arm_trk_mask & (1 << 4)) != 0 else 0)
        | ((1 << 16) if (arm_trk_mask & (1 << 5)) != 0 else 0)
        | ((1 << 14) if (arm_trk_mask & (1 << 6)) != 0 else 0)
        | ((1 << 18) if (arm_trk_mask & (1 << 7)) != 0 else 0)
    )
    sync_upper_chest_arms_restore_njit(
        bone_local_rot, bone_rot_offset, pre_arm_rot, rmask, arm_pres_mask,
        (arm_trk_mask & 256) != 0, (arm_trk_mask & 512) != 0,
    )
    set_bone_rot_raw_njit(bone_local_rot, 5, sp.solved_quats[2, 0], sp.solved_quats[2, 1], sp.solved_quats[2, 2], sp.solved_quats[2, 3])
    if not ded_uc:
        co0, co1, co2, co3 = bone_rot_offset[5, 0], bone_rot_offset[5, 1], bone_rot_offset[5, 2], bone_rot_offset[5, 3]
        cs0, cs1, cs2, cs3 = sp.solved_quats[2, 0], sp.solved_quats[2, 1], sp.solved_quats[2, 2], sp.solved_quats[2, 3]
        if co0 == 1.0 and co1 == 0.0 and co2 == 0.0 and co3 == 0.0:
            r0, r1, r2, r3 = cs0, cs1, cs2, cs3
        else:
            iw, ix, iy, iz = qinv_s(co0, co1, co2, co3)
            mw, mx, my, mz = qmul_s(cs0, cs1, cs2, cs3, iw, ix, iy, iz)
            r0, r1, r2, r3 = qnorm_s(mw, mx, my, mz)
        set_bone_rot_njit(bone_local_rot, bone_rot_offset, 4, r0, r1, r2, r3)
    set_bone_rot_raw_njit(bone_local_rot, 6, sp.solved_quats[3, 0], sp.solved_quats[3, 1], sp.solved_quats[3, 2], sp.solved_quats[3, 3])
    if use_pre:
        restore_local_rots_njit(bone_local_rot, SPINE_LOWER_BONES_12, pre_spine_rot, 3)
    fk_update_njit(
        bone_order, 0, n_head_bones, bone_parent, bone_attach,
        bone_local_rot, bone_global_rot, bone_head_pos, bone_tail_pos, bone_local_pos, bone_len,
    )
    sp.u8[SP_U8_IS_ACTIVE] = 1
    sp.u8[SP_U8_DID_MODIFY_BONES] = 1
    return True


class Sig28:
    smoothstep = staticmethod(smoothstep)
    sigmoid = staticmethod(sigmoid)
    softplus = staticmethod(softplus)
    x_axis_quat = xAxisQuat = staticmethod(x_axis_quat)
    compute_raw_deltas_rad = computeRawDeltasRad = staticmethod(compute_raw_deltas_rad)
    compute_raw_deltas_rad_batch = computeRawDeltasRadBatch = staticmethod(compute_raw_deltas_rad_batch)


class AnalyticalSmoothSpine:
    """Thin facade owning SpineState and delegating hot ticks to spine_update_njit."""

    __slots__ = (
        "skeleton",
        "auto_heading_provider",
        "disturbance_filter_provider",
        "online_mounting_provider",
        "state",
        "_qb7",
        "_k9q7",
        "_ahy7",
        "_qh4",
    )

    OUT_DIM = SPINE_OUT_DIM = OUT_DIM
    SLERP_TAU_S = SLERP_TAU_S
    DEFAULT_BONE_LENGTHS_5 = DEFAULT_BONE_LENGTHS_5
    compute_raw_deltas_rad = computeRawDeltasRad = staticmethod(compute_raw_deltas_rad)
    compute_raw_deltas_rad_batch = computeRawDeltasRadBatch = staticmethod(compute_raw_deltas_rad_batch)

    def __init__(
        self,
        skeleton: Optional[Any] = None,
        auto_heading_provider: Optional[Callable[[], Any]] = None,
        disturbance_filter_provider: Optional[Callable[[], Any]] = None,
        online_mounting_provider: Optional[Callable[[], Any]] = None,
        enabled: bool = True,
        paused_for_auto_bone: bool = False,
    ) -> None:
        self.skeleton = skeleton
        self.auto_heading_provider = auto_heading_provider
        self.disturbance_filter_provider = disturbance_filter_provider
        self.online_mounting_provider = online_mounting_provider
        self.state: SpineState = make_spine_state(enabled=enabled)
        self.state.u8[SP_U8_PAUSED_AUTO_BONE] = 1 if paused_for_auto_bone else 0
        self._qb7 = np.zeros((7, 4), dtype=np.float64)
        self._k9q7 = np.zeros((7, 4), dtype=np.float64)
        self._ahy7 = np.zeros(7, dtype=np.float64)
        self._qh4 = np.zeros(4, dtype=np.float64)

    @property
    def enabled(self) -> bool:
        return bool(self.state.u8[SP_U8_ENABLED])

    @enabled.setter
    def enabled(self, v: bool) -> None:
        self.state.u8[SP_U8_ENABLED] = 1 if v else 0

    @property
    def paused_for_auto_bone(self) -> bool:
        return bool(self.state.u8[SP_U8_PAUSED_AUTO_BONE])

    @paused_for_auto_bone.setter
    def paused_for_auto_bone(self, v: bool) -> None:
        self.state.u8[SP_U8_PAUSED_AUTO_BONE] = 1 if v else 0

    @property
    def is_active(self) -> bool:
        return bool(self.state.u8[SP_U8_IS_ACTIVE])

    @is_active.setter
    def is_active(self, v: bool) -> None:
        self.state.u8[SP_U8_IS_ACTIVE] = 1 if v else 0

    @property
    def did_modify_bones(self) -> bool:
        return bool(self.state.u8[SP_U8_DID_MODIFY_BONES])

    @did_modify_bones.setter
    def did_modify_bones(self, v: bool) -> None:
        self.state.u8[SP_U8_DID_MODIFY_BONES] = 1 if v else 0

    @property
    def last_step_ms(self) -> float:
        return float(self.state.f64[SP_F64_LAST_STEP_MS])

    @last_step_ms.setter
    def last_step_ms(self, v: float) -> None:
        self.state.f64[SP_F64_LAST_STEP_MS] = float(v)

    @property
    def latest_deltas_rad(self) -> np.ndarray:
        return self.state.deltas_f64

    @property
    def last_solved_quats(self) -> np.ndarray:
        return self.state.solved_quats

    @property
    def _buf(self) -> np.ndarray:
        return self.state.buf

    @property
    def _ist(self) -> np.ndarray:
        return self.state.ist

    @property
    def _q(self) -> np.ndarray:
        return self.state.q_scratch

    @property
    def floor_transition_gain(self) -> float:
        return float(self.state.buf[SP_BUF_FLOOR_GAIN])

    @property
    def standing_hmd_y(self) -> float:
        return float(self.state.buf[SP_BUF_STANDING_Y])

    @property
    def w_sm(self) -> float:
        return float(self.state.buf[SP_BUF_W_SM])

    def did_spine_ik_modify_bones(self) -> bool:
        return bool(self.state.u8[SP_U8_DID_MODIFY_BONES])

    def reset(self) -> None:
        spine_reset_njit(self.state)

    def reset_all_including_standing_height(self) -> None:
        spine_reset_all_njit(self.state)

    on_full_reset = on_yaw_reset = on_recenter_shift = reset

    def set_paused_for_tracking(self, paused: bool) -> None:
        self.state.u8[SP_U8_PAUSED_AUTO_BONE] = 1 if paused else 0

    def copy_latest_deltas(self, dst: Any) -> None:
        dst[:OUT_DIM] = self.state.deltas_f64

    def write_solved_deltas_to(self, buf: Any) -> None:
        d = self.state.deltas_f64
        if hasattr(buf, "putFloat"):
            for i in range(OUT_DIM):
                buf.putFloat(float(d[i]))
        else:
            p = struct.pack("<12f", *d)
            buf.write(p) if hasattr(buf, "write") else buf.extend(p)

    def step_floor_damper(self, phx: float, phy: float, phz: float, r_hmd: np.ndarray, r_sl: np.ndarray, dt_s: float, fallback_stand_y: float = 0.0) -> float:
        return float(step_floor_damper_njit(phx, phy, phz, np.asarray(r_hmd, dtype=np.float64).ravel(), np.asarray(r_sl, dtype=np.float64).ravel(), float(dt_s), float(fallback_stand_y), self.state.buf[:28], self.state.ist))

    def step_direct(self, p_hmd: Any, q_hmd: Any, q_imu7: Sequence[Any], dt_s: float = 0.02, apply_damper: bool = True, apply_smooth: bool = True, fallback_stand_y: float = 0.0, mode_6t: bool = False, bone_lengths5: Optional[Sequence[float]] = None) -> np.ndarray:
        sp = self.state
        bl5 = sp.bone_lens
        lens = DEFAULT_BONE_LENGTHS_5 if bone_lengths5 is None else bone_lengths5
        for k in range(5):
            bl5[k] = max(float(lens[k]), 1e-4)
        step_direct_njit(
            np.asarray(p_hmd, dtype=np.float64).ravel(),
            np.asarray(q_hmd, dtype=np.float64).ravel(),
            np.asarray(q_imu7, dtype=np.float64).reshape(7, 4),
            bl5, bone_lengths5 is not None, float(dt_s), apply_damper, apply_smooth,
            float(fallback_stand_y), mode_6t, sp.buf[:28], sp.ist, sp.buf[28:37], sp.buf[37:100],
            sp.solved_quats, sp.deltas_f64, sp.solve_work, sp.q_scratch,
        )
        sp.deltas[:] = sp.deltas_f64.astype(np.float32)
        return sp.deltas_f64

    def update(self, now_ns: Optional[int] = None, shared_posture: Optional[Any] = None) -> bool:
        sp = self.state
        sp.u8[SP_U8_DID_MODIFY_BONES] = 0
        skel = self.skeleton
        if skel is None:
            return False
        rg = getattr(skel.ik_heading_manager, "hmd_recenter_guard", None) if skel.ik_heading_manager is not None else None
        is_lost = rg is not None and bool(rg.is_hmd_lost)
        is_stab = rg is not None and bool(getattr(rg, "is_stabilizing", getattr(rg, "isStabilizing", False)))
        if sp.u8[SP_U8_ENABLED] == 0 or sp.u8[SP_U8_PAUSED_AUTO_BONE] != 0 or skel.pause_tracking:
            sp.u8[SP_U8_IS_ACTIVE] = 0
            return False
        if is_lost or is_stab:
            spine_hold_inactive_njit(sp)
            return False
        pt = skel.pos_trackers
        _live = lambda t: t if (t is not None and bool(t.send_data)) else None
        hd, hi, wa_t, ch_t, uch_t, nk_t = _live(pt[1]), _live(pt[6]), _live(pt[5]), _live(pt[4]), _live(pt[3]), _live(pt[2])
        pelvis, waist, chest = (hi or wa_t), (wa_t or hi), (ch_t or uch_t)
        l_th, r_th, l_sh, r_sh = _live(pt[7]), _live(pt[8]), _live(pt[9]), _live(pt[10])
        has_req = (
            hd is not None and hd.has_pos and hd.has_rot
            and pelvis is not None and waist is not None and chest is not None
            and l_th is not None and r_th is not None and l_sh is not None and r_sh is not None
        )
        if not has_req:
            spine_hold_inactive_njit(sp)
            return False
        ah = self.auto_heading_provider() if self.auto_heading_provider is not None else None
        pg = self.disturbance_filter_provider() if self.disturbance_filter_provider is not None else None
        om = (
            self.online_mounting_provider()
            if self.online_mounting_provider is not None
            else (getattr(skel.ik_heading_manager, "online_mounting", None) if skel.ik_heading_manager is not None else None)
        )
        ph = hd.pos
        qh = hd.get_adjusted_rot(self._qh4)
        w_slot = 1 if (hi is not None and wa_t is not None) else 0
        fn_d = (getattr(pg, "is_slot_damped", None) or getattr(pg, "isSlotDamped", None)) if pg is not None else None
        fn_c = (getattr(pg, "copy_effective_slot_quat_wxyz", None) or getattr(pg, "copyEffectiveSlotQuatWxyz", None)) if pg is not None else None
        fn_y = (getattr(ah, "get_applied_yaw_rad", None) or getattr(ah, "getAppliedYawRad", None)) if ah is not None else None
        fn_yc = (getattr(om, "get_yaw_comp_rad", None) or getattr(om, "getYawCompRad", None)) if om is not None else None
        k9_mask = 0
        qb7, k9q7, ahy7 = self._qb7, self._k9q7, self._ahy7
        for idx, (tr, slot) in enumerate(((pelvis, 0), (waist, w_slot), (chest, 2), (l_th, 3), (r_th, 4), (l_sh, 5), (r_sh, 6))):
            if fn_d is not None and fn_d(slot):
                k9_mask |= 1 << slot
                fn_c(slot, k9q7[slot])
            else:
                tr.get_adjusted_rot(qb7[idx])
                ahy7[slot] = (float(fn_y(slot)) if fn_y is not None else 0.0) + (float(fn_yc(slot)) if fn_yc is not None else 0.0)
        use_sp = shared_posture is not None and int(getattr(shared_posture, "step_seq", 0)) > 0
        if use_sp:
            off_head = bool(getattr(shared_posture, "hmd_off_head", False))
        else:
            fn_oh = (getattr(ah, "is_hmd_off_head_latest", None) or getattr(ah, "isHmdOffHeadLatest", None)) if ah is not None else None
            off_head = bool(fn_oh()) if fn_oh is not None else False
        snap = (getattr(ah, "last_snapshot", None) or getattr(ah, "lastSnapshot", None)) if ah is not None else None
        fb_y = float(getattr(snap, "standing_hmd_y", getattr(snap, "standingHmdY", 0.0)) or 0.0) if snap is not None else 0.0
        arm_mask = (
            (1 if pt[19] is not None else 0)
            | (2 if pt[15] is not None else 0)
            | (4 if pt[13] is not None else 0)
            | (8 if pt[17] is not None else 0)
            | (16 if pt[20] is not None else 0)
            | (32 if pt[16] is not None else 0)
            | (64 if pt[14] is not None else 0)
            | (128 if pt[18] is not None else 0)
            | (256 if skel.is_tracking_left_arm_from_controller else 0)
            | (512 if skel.is_tracking_right_arm_from_controller else 0)
        )
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        t0 = time.perf_counter_ns()
        enforce_c = bool(skel.toggles[10])
        sp_y = float(shared_posture.y_stand_m) if use_sp else 0.0
        sp_ok = bool(shared_posture.y_stand_valid) if use_sp else False
        modified = bool(spine_update_njit(
            sp, t_ns, bool(skel.pause_tracking), False, True,
            hi is not None, wa_t is not None, nk_t is not None, (uch_t is not None and ch_t is not None),
            ph, qh, qb7, k9_mask, k9q7, ahy7, off_head, fb_y,
            skel.bone_len, skel.bone_local_rot, skel.bone_rot_offset, skel.bone_global_rot,
            skel.bone_head_pos, skel.bone_tail_pos, skel.bone_local_pos,
            skel.bone_order, int(skel.n_head_bones), skel.bone_parent, skel.bone_attach,
            skel.pre_spine_rot, skel.pre_arm_rot, enforce_c,
            bool(skel.pre_spine_saved), int(skel.pre_arm_mask), arm_mask,
            use_sp, sp_y, sp_ok,
        ))
        sp.f64[SP_F64_LAST_STEP_MS] = (time.perf_counter_ns() - t0) * 1e-6
        if modified and enforce_c:
            skel.pre_spine_saved = False
            skel.pre_arm_mask = 0
        return modified


FloorDamper = AnalyticalSmoothSpine
__all__ = [
    "AnalyticalSmoothSpine",
    "DEFAULT_BONE_LENGTHS_5",
    "FloorDamper",
    "OUT_DIM",
    "SLERP_TAU_S",
    "SPINE_OUT_DIM",
    "SP_BUF_EXP_H",
    "SP_BUF_FLOOR_GAIN",
    "SP_BUF_LAST_MOV_T",
    "SP_BUF_MCK",
    "SP_BUF_STANDING_Y",
    "SP_BUF_W_SM",
    "SP_F64_LAST_STEP_MS",
    "SP_IST_LAST_NS",
    "SP_IST_OFF_HEAD",
    "SP_IST_STAND_N",
    "SP_IST_STEP_N",
    "SP_IST_VEL_INIT",
    "SP_U8_DID_MODIFY_BONES",
    "SP_U8_ENABLED",
    "SP_U8_IS_ACTIVE",
    "SP_U8_PAUSED_AUTO_BONE",
    "Sig28",
    "SpineState",
    "compute_raw_deltas_rad",
    "compute_raw_deltas_rad_batch",
    "make_spine_state",
    "sigmoid",
    "smoothstep",
    "softplus",
    "solve_m2c_cosserat_njit",
    "spine_hold_inactive_njit",
    "spine_reset_all_njit",
    "spine_reset_njit",
    "spine_update_njit",
    "step_direct_njit",
    "step_floor_damper_njit",
    "step_gate_and_damper_njit",
    "x_axis_quat",
]
