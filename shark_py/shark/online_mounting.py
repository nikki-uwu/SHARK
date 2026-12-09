"""Strictly causal online mounting-angle adaptation for 7 lower-body/torso slots (0b6adc1a4 parity)."""
from __future__ import annotations

from dataclasses import make_dataclass
import math
import time
from typing import Any, Callable, NamedTuple, Optional, Sequence

import numpy as np
from numba import njit
from numba.extending import register_jitable

from shark_py.shark.ik_math import (
    DEG_TO_RAD,
    RAD_TO_DEG,
    hmd_yaw_rad_from_mat3,
    vertical_yaw_rad_from_mat3,
)
from shark_py.shark.posture_and_standing import (
    PS_F_Y_STAND as _PS_F_Y_STAND,
    PS_U_Y_STAND_VALID as _PS_U_Y_STAND_VALID,
)
from shark_py.slimevr.bone import set_bone_rot_njit, sync_upper_chest_arms_njit as _sync_upper_chest_arms_njit
from shark_py.slimevr.math_quat import (
    Quaternion,
    clamp,
    qinv_s,
    qmul_s,
    qnorm_s,
    qto_mat3_s,
    wrap_deg,
    wrap_rad,
)
from shark_py.slimevr.tracker import Tracker, TrackerDataType

NUM_SLOTS = 7
DT_STEP_MIN_S = 0.019
DT_TARGET_S = 0.020
DT_GAP_RESET_S = 0.25
DT_UPDATE_S = 0.20
MAX_OFFSET_DEG = 30.0
MAX_OFFSET_RAD = 30.0 * DEG_TO_RAD
LAG_CAP = 64
WIN_A_CAP = 160
WIN_TW_CAP = 128
WIN_B_CAP = 192
COS_HIP_BEND = math.cos(28.0 * DEG_TO_RAD)
COS_WA = math.cos(25.0 * DEG_TO_RAD)
COS_CH = math.cos(25.0 * DEG_TO_RAD)
COS_16 = math.cos(16.0 * DEG_TO_RAD)
COS_82 = math.cos(82.0 * DEG_TO_RAD)
INIT_VAR = (20.0 * DEG_TO_RAD) ** 2
SLIP_VAR = (12.0 * DEG_TO_RAD) ** 2
PLAN_OM_MIN = math.sqrt(4.5)

# sf (7, 17) float64 column indices
OM_SF_M_EST = 0
OM_SF_VAR = 1
OM_SF_M_ON = 2
OM_SF_M_HAT = 3
OM_SF_EV_S = 4
OM_SF_SLIP_ACC = 5
OM_SF_SLIP_DIR = 6
OM_SF_POKE_CD = 7
OM_SF_MAX_AGE = 8
OM_SF_LAST_PERS = 9
OM_SF_CACHE_RAD = 10
OM_SF_CACHE_W = 11
OM_SF_CACHE_Y = 12
OM_SF_YAW_COMP = 13
OM_SF_COMP_CACHE_RAD = 14
OM_SF_COMP_CACHE_W = 15
OM_SF_COMP_CACHE_Y = 16

# si (7, 5) int8 column indices
OM_SI_ACT = 0
OM_SI_BG_APP = 1
OM_SI_SLIP = 2
OM_SI_OPT = 3
OM_SI_ACC_T = 4

# gf (22,) float64 indices
OM_GF_ACC_S = 0
OM_GF_ACT_ST_S = 1
OM_GF_LAST_ST = 2
OM_GF_Y_STAND = 3
OM_GF_EXP_H = 4
OM_GF_ANC_T = 5
OM_GF_ANC_X = 6
OM_GF_ANC_Y = 7
OM_GF_ANC_Z = 8
OM_GF_LAST_MV = 9
OM_GF_YS_DW = 10
OM_GF_YS_FR = 11
OM_GF_YS_SUM = 12
OM_GF_LAST_UP = 13
OM_GF_RST_CD = 14
OM_GF_T_DT = 15
OM_GF_AC_EMA = 16
OM_GF_W_TW_S = 17
OM_GF_W_S0 = 18
OM_GF_K9_LY = 20
OM_GF_PERS_T = 21

# gi (18,) int64 indices
OM_GI_MOUNT_EPOCH = 0
OM_GI_HAS_BG = 1
OM_GI_HAS_ST = 2
OM_GI_HAS_STAND_Y = 3
OM_GI_STAND_INIT = 4
OM_GI_HAS_ANC = 5
OM_GI_YS_CNT = 6
OM_GI_HAS_PREV_RI = 7
OM_GI_HAS_SVF_ACC = 8
OM_GI_HAS_SVF_HMD = 9
OM_GI_LAG_PTR = 10
OM_GI_LAG_CNT = 11
OM_GI_WA_PTR = 12
OM_GI_WA_CNT = 13
OM_GI_WTW_PTR = 14
OM_GI_WTW_CNT = 15
OM_GI_WB_PTR = 16
OM_GI_WB_CNT = 17

# cf (8,) int8 coupling flag indices
OM_CF_AH_ON = 0
OM_CF_CAL_LOCK = 1
OM_CF_SVF_OK = 2
OM_CF_PAUSED_POSTURE = 3
OM_CF_SIDEWAYS_GAZE = 4
OM_CF_HMD_OFF_HEAD = 5
OM_CF_K9_ON = 6
OM_CF_OTPE_ON = 7

# u8 (2,) uint8 config flag indices
OM_U8_ENABLED = 0
OM_U8_BG_FUSION_EN = 1


class OmState(NamedTuple):
    sf: np.ndarray           # (7, 17) float64
    si: np.ndarray           # (7, 5) int8
    gf: np.ndarray           # (22,) float64
    gi: np.ndarray           # (18,) int64
    cf: np.ndarray           # (8,) int8
    offsets_deg: np.ndarray  # (7,) float64
    u8: np.ndarray           # (2,) uint8
    ah_yaw: np.ndarray       # (9,) float64
    ah_svf: np.ndarray       # (9,) float64
    ah_info: np.ndarray      # (9,) float64
    k9_dist: np.ndarray      # (9,) bool_
    str_ed: np.ndarray       # (9,) bool_
    prev_ri: np.ndarray      # (7, 9) float64
    cur_ri: np.ndarray       # (7, 9) float64
    cur_rh: np.ndarray       # (9,) float64
    hmd_anc_r: np.ndarray    # (9,) float64
    om_ema: np.ndarray       # (7, 3) float64
    svf_st: np.ndarray       # (4, 6) float64
    svf_out: np.ndarray      # (2, 3) float64
    lag_f: np.ndarray        # (64, 6) float64
    wa_t: np.ndarray         # (160,) float64
    wa_f: np.ndarray         # (160, 3, 3) float64
    wa_v: np.ndarray         # (160, 3) bool_
    wtw_t: np.ndarray        # (128, 2) float64
    wtw_r: np.ndarray        # (128, 3) float64
    wtw_v: np.ndarray        # (128, 3) bool_
    wb_t: np.ndarray         # (192, 2) float64
    wb_f: np.ndarray         # (192, 4, 9) float64
    wb_omx: np.ndarray       # (192, 2) float64
    wb_v: np.ndarray         # (192, 4) bool_
    tw_buf: np.ndarray       # (128,) float64
    s_hp: np.ndarray         # (3,) float64
    s_hr: np.ndarray         # (4,) float64
    s_br: np.ndarray         # (36,) float64
    s_ba: np.ndarray         # (27,) float64
    s_bag: np.ndarray        # (9,) float64
    s_bv: np.ndarray         # (9,) bool_
    s_opt: np.ndarray        # (7,) int8
    s_acc_t: np.ndarray      # (7,) int8
    s_max_age: np.ndarray    # (7,) float64
    window_values: np.ndarray  # b_val, b_sig, zw_ang
    window_ok: np.ndarray  # b_ok, zw_ok
    tick_omega: np.ndarray  # om_loc, om_w
    tick_vectors: np.ndarray  # oy, ry, ux_w, uz_w, vox, voz, om_mag, om_hf, ed_diff
    tick_ok: np.ndarray  # tk_ok


def make_om_state(enabled: bool = True, bg_mount_fusion_enabled: bool = False) -> OmState:
    sf = np.zeros((NUM_SLOTS, 17), dtype=np.float64)
    sf[:, OM_SF_VAR] = INIT_VAR
    sf[:, OM_SF_MAX_AGE] = 50.0
    sf[:, OM_SF_CACHE_RAD] = math.nan
    sf[:, OM_SF_CACHE_W] = 1.0
    sf[:, OM_SF_COMP_CACHE_RAD] = math.nan
    sf[:, OM_SF_COMP_CACHE_W] = 1.0
    si = np.zeros((NUM_SLOTS, 5), dtype=np.int8)
    si[:, OM_SI_ACC_T] = 1
    gf = np.zeros(22, dtype=np.float64)
    gf[OM_GF_EXP_H] = 1.60
    gf[OM_GF_LAST_MV] = -1e9
    gf[OM_GF_LAST_UP] = -1e9
    gf[OM_GF_PERS_T] = -math.inf
    gi = np.zeros(18, dtype=np.int64)
    cf = np.zeros(8, dtype=np.int8)
    offsets_deg = np.zeros(NUM_SLOTS, dtype=np.float64)
    u8 = np.zeros(2, dtype=np.uint8)
    u8[OM_U8_ENABLED] = 1 if enabled else 0
    u8[OM_U8_BG_FUSION_EN] = 1 if bg_mount_fusion_enabled else 0
    s_hr = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
    s_acc_t = np.ones(NUM_SLOTS, dtype=np.int8)
    s_max_age = np.full(NUM_SLOTS, 50.0, dtype=np.float64)
    return OmState(
        sf=sf,
        si=si,
        gf=gf,
        gi=gi,
        cf=cf,
        offsets_deg=offsets_deg,
        u8=u8,
        ah_yaw=np.zeros(9, dtype=np.float64),
        ah_svf=np.zeros(9, dtype=np.float64),
        ah_info=np.zeros(9, dtype=np.float64),
        k9_dist=np.zeros(9, dtype=np.bool_),
        str_ed=np.zeros(9, dtype=np.bool_),
        prev_ri=np.zeros((NUM_SLOTS, 9), dtype=np.float64),
        cur_ri=np.zeros((NUM_SLOTS, 9), dtype=np.float64),
        cur_rh=np.zeros(9, dtype=np.float64),
        hmd_anc_r=np.zeros(9, dtype=np.float64),
        om_ema=np.zeros((NUM_SLOTS, 3), dtype=np.float64),
        svf_st=np.zeros((4, 6), dtype=np.float64),
        svf_out=np.zeros((2, 3), dtype=np.float64),
        lag_f=np.zeros((LAG_CAP, 6), dtype=np.float64),
        wa_t=np.zeros(WIN_A_CAP, dtype=np.float64),
        wa_f=np.zeros((WIN_A_CAP, 3, 3), dtype=np.float64),
        wa_v=np.zeros((WIN_A_CAP, 3), dtype=np.bool_),
        wtw_t=np.zeros((WIN_TW_CAP, 2), dtype=np.float64),
        wtw_r=np.zeros((WIN_TW_CAP, 3), dtype=np.float64),
        wtw_v=np.zeros((WIN_TW_CAP, 3), dtype=np.bool_),
        wb_t=np.zeros((WIN_B_CAP, 2), dtype=np.float64),
        wb_f=np.zeros((WIN_B_CAP, 4, 9), dtype=np.float64),
        wb_omx=np.zeros((WIN_B_CAP, 2), dtype=np.float64),
        wb_v=np.zeros((WIN_B_CAP, 4), dtype=np.bool_),
        tw_buf=np.zeros(WIN_TW_CAP, dtype=np.float64),
        s_hp=np.zeros(3, dtype=np.float64),
        s_hr=s_hr,
        s_br=np.zeros(36, dtype=np.float64),
        s_ba=np.zeros(27, dtype=np.float64),
        s_bag=np.zeros(9, dtype=np.float64),
        s_bv=np.zeros(9, dtype=np.bool_),
        s_opt=np.zeros(NUM_SLOTS, dtype=np.int8),
        s_acc_t=s_acc_t,
        s_max_age=s_max_age,
        window_values=np.empty((3, 7), dtype=np.float64),
        window_ok=np.empty((2, 7), dtype=np.bool_),
        tick_omega=np.empty((2, 7, 3), dtype=np.float64),
        tick_vectors=np.empty((9, 7), dtype=np.float64),
        tick_ok=np.empty((7,), dtype=np.bool_),
    )


OnlineMountingSnapshot = make_dataclass(
    "OnlineMountingSnapshot",
    (
        ("enabled", bool),
        ("active", bool),
        ("acceptedSec", float),
        ("activeStandingSec", float),
        ("maxOffsetDeg", float),
        ("currentMountEpoch", int),
        ("bgMountFusionEnabled", bool),
        ("hasBgMountActive", bool),
        ("offsetsDeg", tuple),
    ),
    frozen=True,
    slots=True,
)


@njit(nogil=True, cache=True)
def _svd_2x2_axis(sxx: float, sxz: float, szz: float):
    tr = sxx + szz
    disc = math.hypot(0.5 * (sxx - szz), sxz)
    l1 = 0.5 * tr + disc
    l2 = max(1e-12, 0.5 * tr - disc)
    vx, vz = 1.0, 0.0
    if abs(sxz) > 1e-12 or abs(sxx - l1) > 1e-12:
        nrm = math.hypot(sxz, l1 - sxx)
        if nrm > 1e-12:
            vx, vz = sxz / nrm, (l1 - sxx) / nrm
    return vx, vz, (math.sqrt(max(0.0, l1) / l2) if l1 > 1e-12 else 0.0), l1


@njit(nogil=True, cache=True)
def _ramp_db(m_raw: float, db_deg: float, width_deg: float) -> float:
    a = abs(m_raw * RAD_TO_DEG)
    if db_deg <= 0.0 or a >= db_deg + width_deg:
        return m_raw
    if a <= db_deg:
        return 0.0
    mag = (a * ((a - db_deg) / width_deg)) * DEG_TO_RAD
    return mag if m_raw >= 0.0 else -mag


@njit(nogil=True, cache=True)
def _svf4_vec3(
    x0: float, x1: float, x2: float, dt_raw: float, fc: float, s1: np.ndarray, s2: np.ndarray, out3: np.ndarray
) -> None:
    dt = clamp(dt_raw, 1e-3, 0.05)
    g = math.tan(math.pi * min(fc, 0.4 / dt) * dt)
    y0, y1, y2 = x0, x1, x2
    for st in range(2):
        q_val = 0.54119610 if st == 0 else 1.30656296
        a1 = 1.0 / (1.0 + g * (g + (1.0 / q_val)))
        a2 = g * a1
        a3 = g * g * a1
        o = st * 3

        s1c, s2c = s1[o], s2[o]
        v3 = y0 - s2c
        v1, v2 = a1 * s1c + a2 * v3, s2c + a2 * s1c + a3 * v3
        s1[o], s2[o], y0 = 2.0 * v1 - s1c, 2.0 * v2 - s2c, v2

        s1c, s2c = s1[o + 1], s2[o + 1]
        v3 = y1 - s2c
        v1, v2 = a1 * s1c + a2 * v3, s2c + a2 * s1c + a3 * v3
        s1[o + 1], s2[o + 1], y1 = 2.0 * v1 - s1c, 2.0 * v2 - s2c, v2

        s1c, s2c = s1[o + 2], s2[o + 2]
        v3 = y2 - s2c
        v1, v2 = a1 * s1c + a2 * v3, s2c + a2 * s1c + a3 * v3
        s1[o + 2], s2[o + 2], y2 = 2.0 * v1 - s1c, 2.0 * v2 - s2c, v2

    out3[0], out3[1], out3[2] = y0, y1, y2


@njit(nogil=True, cache=True)
def _rot_bone_lr_y_impl(
    lrot: np.ndarray, roff: np.ndarray, b: int, lw: float, ly: float, rw: float, ry: float
) -> None:
    has_l = lw != 1.0 or ly != 0.0
    has_r = rw != 1.0 or ry != 0.0
    if (not has_l) and (not has_r):
        return
    lw0, lx0, ly0, lz0 = lrot[b, 0], lrot[b, 1], lrot[b, 2], lrot[b, 3]
    if not has_r:
        cw0, cx0, cy0, cz0 = qmul_s(lw, 0.0, ly, 0.0, lw0, lx0, ly0, lz0)
        cw, cx, cy, cz = qnorm_s(cw0, cx0, cy0, cz0)
        lrot[b, 0], lrot[b, 1], lrot[b, 2], lrot[b, 3] = cw, cx, cy, cz
        return
    ow, ox, oy, oz = roff[b, 0], roff[b, 1], roff[b, 2], roff[b, 3]
    is_id = ow == 1.0 and ox == 0.0 and oy == 0.0 and oz == 0.0
    if is_id:
        ww, wx, wy, wz = lw0, lx0, ly0, lz0
    else:
        iw, ix, iy, iz = qinv_s(ow, ox, oy, oz)
        mw0, mx0, my0, mz0 = qmul_s(lw0, lx0, ly0, lz0, iw, ix, iy, iz)
        ww, wx, wy, wz = qnorm_s(mw0, mx0, my0, mz0)
    cw0, cx0, cy0, cz0 = qmul_s(ww, wx, wy, wz, rw, 0.0, ry, 0.0)
    cw, cx, cy, cz = qnorm_s(cw0, cx0, cy0, cz0)
    if has_l:
        cw2, cx2, cy2, cz2 = qmul_s(lw, 0.0, ly, 0.0, cw, cx, cy, cz)
        cw, cx, cy, cz = qnorm_s(cw2, cx2, cy2, cz2)
    if not is_id:
        cw1, cx1, cy1, cz1 = qmul_s(cw, cx, cy, cz, ow, ox, oy, oz)
        cw, cx, cy, cz = qnorm_s(cw1, cx1, cy1, cz1)
    lrot[b, 0], lrot[b, 1], lrot[b, 2], lrot[b, 3] = cw, cx, cy, cz


@register_jitable
def _rot_bone_lr_y_njit(
    lrot: np.ndarray, roff: np.ndarray, b: int, lw: float, ly: float, rw: float, ry: float
) -> None:
    _rot_bone_lr_y_impl(lrot, roff, int(b), lw, ly, rw, ry)


@njit(nogil=True, cache=True)
def _qxyzw_to_m3(qx: float, qy: float, qz: float, qw: float, out9: np.ndarray) -> None:
    if qx * qx + qy * qy + qz * qz + qw * qw > 1e-24:
        qto_mat3_s(qw, qx, qy, qz, out9, 0)
    else:
        for i in range(9):
            out9[i] = 0.0
        out9[0] = 1.0
        out9[4] = 1.0
        out9[8] = 1.0


@njit(nogil=True, cache=True)
def _sync_offsets_deg_njit(om: OmState) -> None:
    for k in range(NUM_SLOTS):
        om.offsets_deg[k] = om.sf[k, OM_SF_M_HAT] * RAD_TO_DEG


@njit(nogil=True, cache=True)
def _slot_wy_impl(om: OmState, s: int) -> tuple[float, float]:
    if om.u8[OM_U8_ENABLED] == 0 or s < 0 or s >= NUM_SLOTS or om.si[s, OM_SI_OPT] != 0 or abs(om.sf[s, OM_SF_M_HAT]) <= 1e-5:
        return 1.0, 0.0
    rad = -om.sf[s, OM_SF_M_HAT]
    if rad != om.sf[s, OM_SF_CACHE_RAD]:
        om.sf[s, OM_SF_CACHE_RAD] = rad
        om.sf[s, OM_SF_CACHE_W] = math.cos(0.5 * rad)
        om.sf[s, OM_SF_CACHE_Y] = math.sin(0.5 * rad)
    return om.sf[s, OM_SF_CACHE_W], om.sf[s, OM_SF_CACHE_Y]


@register_jitable
def _slot_wy_njit(om: OmState, s: int) -> tuple[float, float]:
    return _slot_wy_impl(om, int(s))


@njit(nogil=True, cache=True)
def _slot_comp_wy_impl(om: OmState, s: int) -> tuple[float, float]:
    if om.u8[OM_U8_ENABLED] == 0 or s < 0 or s >= NUM_SLOTS or om.si[s, OM_SI_OPT] != 0 or abs(om.sf[s, OM_SF_YAW_COMP]) <= 1e-5:
        return 1.0, 0.0
    rad = om.sf[s, OM_SF_YAW_COMP]
    if rad != om.sf[s, OM_SF_COMP_CACHE_RAD]:
        om.sf[s, OM_SF_COMP_CACHE_RAD] = rad
        om.sf[s, OM_SF_COMP_CACHE_W] = math.cos(0.5 * rad)
        om.sf[s, OM_SF_COMP_CACHE_Y] = math.sin(0.5 * rad)
    return om.sf[s, OM_SF_COMP_CACHE_W], om.sf[s, OM_SF_COMP_CACHE_Y]


@register_jitable
def _slot_comp_wy_njit(om: OmState, s: int) -> tuple[float, float]:
    return _slot_comp_wy_impl(om, int(s))


@njit(nogil=True, cache=True)
def om_copy_mount_sin_cos7_njit(om: OmState, out_w7: np.ndarray, out_y7: np.ndarray) -> int:
    mask = 0
    for s in range(NUM_SLOTS):
        w, y = _slot_wy_njit(om, s)
        out_w7[s] = w
        out_y7[s] = y
        if w != 1.0 or y != 0.0:
            mask |= 1 << s
    return mask


@njit(nogil=True, cache=True)
def om_copy_yaw_comp_rad7_njit(om: OmState, out_rad7: np.ndarray) -> int:
    mask = 0
    en = om.u8[OM_U8_ENABLED] != 0
    for s in range(NUM_SLOTS):
        if en and om.si[s, OM_SI_OPT] == 0 and abs(om.sf[s, OM_SF_YAW_COMP]) > 1e-5:
            out_rad7[s] = om.sf[s, OM_SF_YAW_COMP]
            mask |= 1 << s
        else:
            out_rad7[s] = 0.0
    return mask


@njit(nogil=True, cache=True)
def om_clear_buffers_njit(om: OmState) -> None:
    for i in range(5, 18):
        om.gi[i] = 0
    for i in range(5, 13):
        om.gf[i] = 0.0
    om.gf[OM_GF_LAST_MV] = -1e9
    for i in range(16, 20):
        om.gf[i] = 0.0
    for i in range(9):
        om.hmd_anc_r[i] = 0.0
    for r in range(4):
        for c in range(6):
            om.svf_st[r, c] = 0.0
    for r in range(2):
        for c in range(3):
            om.svf_out[r, c] = 0.0
    for k in range(NUM_SLOTS):
        om.om_ema[k, 0] = 0.0
        om.om_ema[k, 1] = 0.0
        om.om_ema[k, 2] = 0.0
        om.si[k, OM_SI_ACT] = 0
    for i in range(WIN_A_CAP):
        for j in range(3):
            om.wa_v[i, j] = False
    for i in range(WIN_TW_CAP):
        for j in range(3):
            om.wtw_v[i, j] = False
    for i in range(WIN_B_CAP):
        for j in range(4):
            om.wb_v[i, j] = False


@njit(nogil=True, cache=True)
def om_pause_njit(om: OmState) -> None:
    om.gf[OM_GF_RST_CD] = 0.8
    om.gf[OM_GF_YS_DW] = 0.0
    om.gf[OM_GF_YS_FR] = 0.0
    om.gf[OM_GF_YS_SUM] = 0.0
    om.gi[OM_GI_YS_CNT] = 0
    om_clear_buffers_njit(om)


@njit(nogil=True, cache=True)
def om_reset_yaw_njit(om: OmState, latch_yaw_comp: bool = True) -> None:
    om_pause_njit(om)
    en = om.u8[OM_U8_ENABLED] != 0
    for k in range(NUM_SLOTS):
        mh = om.sf[k, OM_SF_M_HAT]
        if latch_yaw_comp and en and om.si[k, OM_SI_OPT] == 0 and abs(mh) > 1e-5:
            om.sf[k, OM_SF_YAW_COMP] = mh
        else:
            om.sf[k, OM_SF_YAW_COMP] = 0.0
        om.sf[k, OM_SF_COMP_CACHE_RAD] = math.nan
        om.sf[k, OM_SF_COMP_CACHE_W] = 1.0
        om.sf[k, OM_SF_COMP_CACHE_Y] = 0.0


@njit(nogil=True, cache=True)
def om_reset_full_njit(om: OmState) -> None:
    om.gi[OM_GI_MOUNT_EPOCH] += 1
    for i in range(1, 5):
        om.gi[i] = 0
    for k in range(NUM_SLOTS):
        for j in range(17):
            om.sf[k, j] = 0.0
        om.sf[k, OM_SF_VAR] = INIT_VAR
        om.sf[k, OM_SF_MAX_AGE] = 50.0
        om.sf[k, OM_SF_CACHE_RAD] = math.nan
        om.sf[k, OM_SF_CACHE_W] = 1.0
        om.sf[k, OM_SF_COMP_CACHE_RAD] = math.nan
        om.sf[k, OM_SF_COMP_CACHE_W] = 1.0
        om.si[k, 0] = 0
        om.si[k, 1] = 0
        om.si[k, 2] = 0
        om.offsets_deg[k] = 0.0
    for i in range(22):
        om.gf[i] = 0.0
    om.gf[OM_GF_EXP_H] = 1.60
    om.gf[OM_GF_LAST_MV] = -1e9
    om.gf[OM_GF_LAST_UP] = -1e9
    om.gf[OM_GF_PERS_T] = -math.inf
    om_clear_buffers_njit(om)
    for i in range(8):
        om.cf[i] = 0
    for i in range(9):
        om.ah_yaw[i] = 0.0
        om.ah_svf[i] = 0.0
        om.ah_info[i] = 0.0
        om.k9_dist[i] = False
        om.str_ed[i] = False


@njit(nogil=True, cache=True)
def om_reset_mounting_njit(om: OmState) -> None:
    om_reset_full_njit(om)


@njit(nogil=True, cache=True)
def om_clear_background_njit(om: OmState) -> None:
    om.gi[OM_GI_HAS_BG] = 0
    for k in range(NUM_SLOTS):
        om.si[k, OM_SI_ACT] = 0
        om.si[k, OM_SI_BG_APP] = 0
        om.sf[k, OM_SF_M_HAT] = om.sf[k, OM_SF_M_ON]
        om.sf[k, OM_SF_CACHE_RAD] = math.nan
        om.offsets_deg[k] = om.sf[k, OM_SF_M_HAT] * RAD_TO_DEG


@njit(nogil=True, cache=True)
def om_load_saved_offsets_njit(om: OmState, deg7: np.ndarray) -> bool:
    if deg7.shape[0] != NUM_SLOTS:
        return False
    for k in range(NUM_SLOTS):
        v = np.float64(deg7[k])
        if (not math.isfinite(v)) or abs(v) > MAX_OFFSET_DEG + 1e-6:
            return False
    for k in range(NUM_SLOTS):
        c = clamp(np.float64(deg7[k]), -MAX_OFFSET_DEG, MAX_OFFSET_DEG)
        r = c * DEG_TO_RAD
        om.sf[k, OM_SF_M_EST] = r
        om.sf[k, OM_SF_M_ON] = r
        om.sf[k, OM_SF_M_HAT] = r
        om.sf[k, OM_SF_EV_S] = 1.0 if abs(c) > 1e-3 else 0.0
        om.sf[k, OM_SF_LAST_PERS] = c
        om.sf[k, OM_SF_CACHE_RAD] = math.nan
        om.sf[k, OM_SF_CACHE_W] = 1.0
        om.sf[k, OM_SF_CACHE_Y] = 0.0
        om.sf[k, OM_SF_YAW_COMP] = 0.0
        om.sf[k, OM_SF_COMP_CACHE_RAD] = math.nan
        om.sf[k, OM_SF_COMP_CACHE_W] = 1.0
        om.sf[k, OM_SF_COMP_CACHE_Y] = 0.0
        om.si[k, OM_SI_BG_APP] = 0
        om.offsets_deg[k] = r * RAD_TO_DEG
    om.gi[OM_GI_HAS_BG] = 0
    om.gf[OM_GF_PERS_T] = -math.inf
    om_clear_buffers_njit(om)
    return True


@njit(nogil=True, cache=True)
def om_sync_coupling_njit(
    om: OmState,
    exp_eye_h: float,
    ah_on: bool,
    ah_cal_locked: bool,
    ah_svf_ok: bool,
    ah_paused_posture: bool,
    ah_sideways_gaze: bool,
    ah_off_head: bool,
    ah_yaw9: np.ndarray,
    ah_svf9: np.ndarray,
    ah_info9: np.ndarray,
    k9_on: bool,
    k9_lying_prob: float,
    k9_dist9: np.ndarray,
    otpe_on: bool,
    otpe_edge_solved9: np.ndarray,
) -> None:
    if math.isfinite(exp_eye_h) and exp_eye_h >= 0.6:
        om.gf[OM_GF_EXP_H] = exp_eye_h
    if ah_on:
        om.cf[OM_CF_AH_ON] = 1
        om.cf[OM_CF_CAL_LOCK] = 1 if ah_cal_locked else 0
        om.cf[OM_CF_SVF_OK] = 1 if ah_svf_ok else 0
        om.cf[OM_CF_PAUSED_POSTURE] = 1 if ah_paused_posture else 0
        om.cf[OM_CF_SIDEWAYS_GAZE] = 1 if ah_sideways_gaze else 0
        for k in range(9):
            om.ah_yaw[k] = np.float64(ah_yaw9[k])
            om.ah_svf[k] = np.float64(ah_svf9[k])
            om.ah_info[k] = np.float64(ah_info9[k])
    else:
        for i in range(5):
            om.cf[i] = 0
        for k in range(9):
            om.ah_yaw[k] = 0.0
            om.ah_svf[k] = 0.0
            om.ah_info[k] = 0.0
    om.cf[OM_CF_HMD_OFF_HEAD] = 1 if ah_off_head else 0
    if k9_on:
        om.cf[OM_CF_K9_ON] = 1
        om.gf[OM_GF_K9_LY] = k9_lying_prob
        for k in range(9):
            om.k9_dist[k] = bool(k9_dist9[k])
    else:
        om.cf[OM_CF_K9_ON] = 0
        om.gf[OM_GF_K9_LY] = 0.0
        for k in range(9):
            om.k9_dist[k] = False
    if otpe_on:
        om.cf[OM_CF_OTPE_ON] = 1
        for k in range(9):
            om.str_ed[k] = bool(otpe_edge_solved9[k])
    else:
        om.cf[OM_CF_OTPE_ON] = 0
        for k in range(9):
            om.str_ed[k] = False


@njit(nogil=True, cache=True)
def _run_window_update(
    t_cur: float, dt_upd: float, lat_a: int, lat_tw: int, wdir: float, is6t: bool, om: OmState
) -> None:
    sf, si, gf, gi, cf = om.sf, om.si, om.gf, om.gi, om.cf
    str_ed = om.str_ed
    wa_t, wa_f, wa_v = om.wa_t, om.wa_f, om.wa_v
    wtw_t, wtw_r, wtw_v = om.wtw_t, om.wtw_r, om.wtw_v
    wb_t, wb_f, wb_omx, wb_v = om.wb_t, om.wb_f, om.wb_omx, om.wb_v
    tw_buf = om.tw_buf

    b_ok = om.window_ok[0]
    b_ok.fill(False)
    b_val = om.window_values[0]
    b_val.fill(0.0)
    b_sig = om.window_values[1]
    b_sig.fill(0.0)
    zw_ok = om.window_ok[1]
    zw_ok.fill(False)
    zw_ang = om.window_values[2]
    zw_ang.fill(0.0)
    b_cnt, b_ptr = int(gi[OM_GI_WB_CNT]), int(gi[OM_GI_WB_PTR])

    for z in range(2):
        th_k, sh_k, b_th, b_sh = (3, 5, 0, 2) if z == 0 else (4, 6, 1, 3)
        if gf[OM_GF_W_S0 + z] < 0.58:
            continue
        n_th, dur_th, rev, nzc, psgn = 0, 0.0, 0, 0, 0
        for ai in range(b_cnt):
            sl = (b_ptr - 1 - ai + WIN_B_CAP) % WIN_B_CAP
            if t_cur - wb_t[sl, 0] > 3.02:
                break
            if wb_v[sl, b_th]:
                n_th += 1
                dur_th += wb_t[sl, 1]
            v = wb_omx[sl, z]
            if abs(v) >= 0.35:
                sgn = 1 if v > 0.0 else -1
                if nzc > 0 and sgn != psgn:
                    rev += 1
                psgn = sgn
                nzc += 1
        if dur_th < 0.65 or n_th < 14 or nzc < 3 or rev < 1:
            continue
        for pi in range(2):
            k, bi = (th_k, b_th) if pi == 0 else (sh_k, b_sh)
            if sf[k, OM_SF_POKE_CD] > 0.0:
                continue
            nv, dur_v = 0, 0.0
            sm0 = sm1 = sm2 = sm3 = sm4 = sm5 = sm6 = sm7 = sm8 = 0.0
            for ai in range(b_cnt):
                sl = (b_ptr - 1 - ai + WIN_B_CAP) % WIN_B_CAP
                if t_cur - wb_t[sl, 0] > 3.02:
                    break
                if wb_v[sl, bi]:
                    nv += 1
                    dur_v += wb_t[sl, 1]
                    sm0 += wb_f[sl, bi, 0]
                    sm1 += wb_f[sl, bi, 1]
                    sm2 += wb_f[sl, bi, 2]
                    sm3 += wb_f[sl, bi, 3]
                    sm4 += wb_f[sl, bi, 4]
                    sm5 += wb_f[sl, bi, 5]
                    sm6 += wb_f[sl, bi, 6]
                    sm7 += wb_f[sl, bi, 7]
                    sm8 += wb_f[sl, bi, 8]
            if dur_v < 0.65 or nv < 14:
                continue
            inv_n = 1.0 / nv
            vxp, vzp, p_om, l1_om = _svd_2x2_axis(sm2 * inv_n, sm3 * inv_n, sm4 * inv_n)
            l1s = math.sqrt(max(0.0, l1_om))
            if vxp < 0.0:
                vxp, vzp = -vxp, -vzp
            if (
                p_om < PLAN_OM_MIN
                or l1s < (1.00 if k == th_k else 1.35)
                or math.sqrt(max(0.0, sm5 * inv_n)) / max(1e-6, l1s) > (1.35 if k == th_k else 0.55)
            ):
                continue
            ang_om = math.atan2(vzp, vxp)
            mvx, mvz = sm0 * inv_n, sm1 * inv_n
            vsxx = vsxz = vszz = 0.0
            for ai in range(b_cnt):
                sl = (b_ptr - 1 - ai + WIN_B_CAP) % WIN_B_CAP
                if t_cur - wb_t[sl, 0] > 3.02:
                    break
                if wb_v[sl, bi]:
                    dx = wb_f[sl, bi, 0] - mvx
                    dz = wb_f[sl, bi, 1] - mvz
                    vsxx += dx * dx
                    vsxz += dx * dz
                    vszz += dz * dz
            ux, uz, p_v, _ = _svd_2x2_axis(vsxx, vsxz, vszz)
            if ux * math.sin(ang_om) - uz * math.cos(ang_om) < 0.0:
                ux, uz = -ux, -uz
            ang_v = math.atan2(ux, -uz)
            m_raw = wrap_rad(0.70 * ang_om + 0.30 * ang_v)
            if p_v < 2.2 or abs(wrap_rad(ang_v - ang_om) * RAD_TO_DEG) > 12.0 or abs(m_raw) > 40.0 * DEG_TO_RAD:
                continue
            wvx, wvz, _, _ = _svd_2x2_axis(sm6 * inv_n, sm7 * inv_n, sm8 * inv_n)
            if wvx * math.cos(wdir) - wvz * math.sin(wdir) < 0.0:
                wvx, wvz = -wvx, -wvz
            zw_ang[k] = math.atan2(wvz, wvx)
            zw_ok[k] = True
            b_val[k] = _ramp_db(m_raw, 5.5 if k == th_k else 10.0, 4.0)
            b_sig[k] = (3.8 * DEG_TO_RAD) * math.sqrt(6.0 / min(25.0, p_om * p_om))
            b_ok[k] = True
        if b_ok[sh_k] and ((not zw_ok[th_k]) or (not zw_ok[sh_k]) or abs(wrap_rad(zw_ang[sh_k] - zw_ang[th_k]) * RAD_TO_DEG) > 18.0):
            b_ok[sh_k] = False

    a_cnt, a_ptr = int(gi[OM_GI_WA_CNT]), int(gi[OM_GI_WA_PTR])
    tw_cnt, tw_ptr = int(gi[OM_GI_WTW_CNT]), int(gi[OM_GI_WTW_PTR])

    for k in range(NUM_SLOTS):
        if is6t and k == 1:
            continue
        if si[k, OM_SI_OPT] != 0:
            sf[k, OM_SF_M_EST] = 0.0
            sf[k, OM_SF_M_ON] = 0.0
            sf[k, OM_SF_M_HAT] = 0.0
            sf[k, OM_SF_EV_S] = 0.0
            sf[k, OM_SF_CACHE_RAD] = math.nan
            sf[k, OM_SF_YAW_COMP] = 0.0
            sf[k, OM_SF_COMP_CACHE_RAD] = math.nan
            sf[k, OM_SF_COMP_CACHE_W] = 1.0
            sf[k, OM_SF_COMP_CACHE_Y] = 0.0
            continue
        if si[k, OM_SI_ACC_T] == 0:
            continue
        has_o, m_obs, sig_r, any_a, slew_d, min_ev = False, 0.0, 0.0, False, 3.0, 0.55
        if k < 3:
            if wa_v[lat_a, k]:
                na, sxx, sxz, szz, sx, sz, ssin = 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                for ai in range(a_cnt):
                    sl = (a_ptr - 1 - ai + WIN_A_CAP) % WIN_A_CAP
                    if t_cur - wa_t[sl] > 2.52:
                        break
                    if wa_v[sl, k]:
                        any_a = True
                        ax, az = wa_f[sl, k, 0], wa_f[sl, k, 1]
                        na += 1
                        sxx += ax * ax
                        sxz += ax * az
                        szz += az * az
                        sx += ax
                        sz += az
                        ssin += wa_f[sl, k, 2]
                if na >= 4:
                    vxa, vza, pa, _ = _svd_2x2_axis(sxx, sxz, szz)
                    mxa, mza = sx / na, sz / na
                    if mxa * vxa + mza * vza < 0.0:
                        vxa, vza = -vxa, -vza
                    ma = math.atan2(vxa, -vza)
                    if pa >= 2.5 and math.hypot(mxa, mza) >= 0.20 and abs(ma) <= 40.0 * DEG_TO_RAD:
                        ms = ssin / na
                        m_obs = ma
                        sig_r = ((2.0 if ms >= 0.5 else 3.0) * DEG_TO_RAD) / max(0.40, ms)
                        has_o = True
                        slew_d = 3.0
                        min_ev = 0.60
            elif wtw_v[lat_tw, k]:
                ntw, dtw = 0, 0.0
                for ai in range(tw_cnt):
                    sl = (tw_ptr - 1 - ai + WIN_TW_CAP) % WIN_TW_CAP
                    if t_cur - wtw_t[sl, 0] > 2.52:
                        break
                    if wtw_v[sl, k]:
                        tw_buf[ntw] = wtw_r[sl, k]
                        ntw += 1
                        dtw += wtw_t[sl, 1]
                if ntw >= 20 and dtw >= 0.70:
                    tw_buf[:ntw].sort()
                    med = tw_buf[ntw // 2]
                    iqr = (tw_buf[(3 * ntw) // 4] - tw_buf[ntw // 4]) * RAD_TO_DEG
                    if iqr <= 5.5 and abs(med) <= 32.0 * DEG_TO_RAD:
                        m_obs = _ramp_db(med, 2.2, 3.0)
                        sig_r = (3.2 + 0.4 * iqr) * DEG_TO_RAD
                        has_o = True
                        min_ev = 0.55
                        if cf[OM_CF_OTPE_ON] == 0:
                            fast_ok = True
                        elif is6t:
                            fast_ok = bool(str_ed[8])
                        elif k == 0:
                            fast_ok = bool(str_ed[0] or str_ed[8])
                        elif k == 1:
                            fast_ok = bool(str_ed[0] and str_ed[1])
                        else:
                            fast_ok = bool(str_ed[1] or str_ed[8])
                        slew_d = 1.5 if fast_ok else 1.0
        elif b_ok[k]:
            m_obs = b_val[k]
            sig_r = b_sig[k]
            has_o = True

        if not has_o:
            sf[k, OM_SF_SLIP_ACC] = max(0.0, sf[k, OM_SF_SLIP_ACC] - 0.5 * dt_upd)
            if si[k, OM_SI_SLIP] != 0 and abs(wrap_rad(sf[k, OM_SF_M_EST] - sf[k, OM_SF_M_ON])) < 1.5 * DEG_TO_RAD:
                si[k, OM_SI_SLIP] = 0
            continue

        innov = wrap_rad(m_obs - sf[k, OM_SF_M_EST])
        if abs(innov) > 6.0 * DEG_TO_RAD and sf[k, OM_SF_EV_S] >= 1.0:
            sgn = 1.0 if innov > 0.0 else -1.0
            sf[k, OM_SF_SLIP_ACC] = (sf[k, OM_SF_SLIP_ACC] + dt_upd) if sgn * sf[k, OM_SF_SLIP_DIR] >= 0.0 else dt_upd
            sf[k, OM_SF_SLIP_DIR] = sgn
            if sf[k, OM_SF_SLIP_ACC] >= 1.8:
                si[k, OM_SI_SLIP] = 1
                sf[k, OM_SF_VAR] = max(sf[k, OM_SF_VAR], SLIP_VAR)
        else:
            sf[k, OM_SF_SLIP_ACC] = max(0.0, sf[k, OM_SF_SLIP_ACC] - dt_upd)

        rat = innov / ((35.0 if si[k, OM_SI_SLIP] != 0 else 10.0) * DEG_TO_RAD)
        p_pred = sf[k, OM_SF_VAR] + ((0.6 * DEG_TO_RAD) ** 2) * dt_upd
        kg = p_pred / (p_pred + (sig_r * sig_r) / max(0.05, 1.0 / (1.0 + rat * rat)))
        sf[k, OM_SF_M_EST] = clamp(wrap_rad(sf[k, OM_SF_M_EST] + kg * innov), -MAX_OFFSET_RAD, MAX_OFFSET_RAD)
        sf[k, OM_SF_VAR] = (1.0 - kg) * p_pred
        sf[k, OM_SF_EV_S] += dt_upd
        if sf[k, OM_SF_EV_S] >= (0.60 if (k < 3 and any_a) else min_ev):
            slim = (max(slew_d, 6.0) if si[k, OM_SI_SLIP] != 0 else slew_d) * DEG_TO_RAD * dt_upd
            es = wrap_rad(sf[k, OM_SF_M_EST] - sf[k, OM_SF_M_ON])
            sf[k, OM_SF_M_ON] = clamp(
                sf[k, OM_SF_M_EST] if abs(es) <= slim else sf[k, OM_SF_M_ON] + slim * (1.0 if es > 0.0 else -1.0),
                -MAX_OFFSET_RAD,
                MAX_OFFSET_RAD,
            )
            if si[k, OM_SI_BG_APP] == 0:
                sf[k, OM_SF_M_HAT] = sf[k, OM_SF_M_ON]
            if si[k, OM_SI_SLIP] != 0 and abs(wrap_rad(sf[k, OM_SF_M_EST] - sf[k, OM_SF_M_ON])) < 1.5 * DEG_TO_RAD:
                si[k, OM_SI_SLIP] = 0
                sf[k, OM_SF_SLIP_ACC] = 0.0


@njit(nogil=True, cache=True)
def _step_50hz_njit(
    t_cur: float,
    dt: float,
    hp: np.ndarray,
    hr: np.ndarray,
    hmd_v: bool,
    brots: np.ndarray,
    baccs: np.ndarray,
    bages: np.ndarray,
    bval: np.ndarray,
    is6t: bool,
    om: OmState,
    use_posture: bool,
    ps_f64: np.ndarray,
    ps_u8: np.ndarray,
) -> bool:
    sf, si, gf, gi, cf = om.sf, om.si, om.gf, om.gi, om.cf
    ah_yaw, ah_svf, ah_info, k9_dist = om.ah_yaw, om.ah_svf, om.ah_info, om.k9_dist
    prev_ri, cur_ri, cur_rh, hmd_anc_r = om.prev_ri, om.cur_ri, om.cur_rh, om.hmd_anc_r
    om_ema, svf_st, svf_out, lag_f = om.om_ema, om.svf_st, om.svf_out, om.lag_f
    wa_t, wa_f, wa_v = om.wa_t, om.wa_f, om.wa_v
    wtw_t, wtw_r, wtw_v = om.wtw_t, om.wtw_r, om.wtw_v
    wb_t, wb_f, wb_omx, wb_v = om.wb_t, om.wb_f, om.wb_omx, om.wb_v

    if gf[OM_GF_RST_CD] > 0.0:
        gf[OM_GF_RST_CD] = max(0.0, gf[OM_GF_RST_CD] - dt)
    hp0, hp1, hp2 = np.float64(hp[0]), np.float64(hp[1]), np.float64(hp[2])
    hr0, hr1, hr2, hr3 = np.float64(hr[0]), np.float64(hr[1]), np.float64(hr[2]), np.float64(hr[3])
    hmd_ok = hmd_v and math.isfinite(hp0 + hp1 + hp2 + hr0 + hr1 + hr2 + hr3)
    hy = 0.0
    if hmd_ok:
        _qxyzw_to_m3(hr0, hr1, hr2, hr3, cur_rh)
        hy = hmd_yaw_rad_from_mat3(cur_rh, 0)

    tk_ok = om.tick_ok
    tk_ok.fill(False)
    oy = om.tick_vectors[0]
    oy.fill(0.0)
    ry = om.tick_vectors[1]
    ry.fill(0.0)
    ux_w = om.tick_vectors[2]
    ux_w.fill(0.0)
    uz_w = om.tick_vectors[3]
    uz_w.fill(0.0)
    vox = om.tick_vectors[4]
    vox.fill(0.0)
    voz = om.tick_vectors[5]
    voz.fill(0.0)
    for k in range(NUM_SLOTS):
        qo = k * 4
        qx = np.float64(brots[qo])
        qy = np.float64(brots[qo + 1])
        qz = np.float64(brots[qo + 2])
        qw = np.float64(brots[qo + 3])
        qf = (not (is6t and k == 1)) and math.isfinite(qx + qy + qz + qw)
        age_k = np.float64(bages[k])
        tk_ok[k] = bool(bval[k]) and (0.0 <= age_k <= sf[k, OM_SF_MAX_AGE]) and qf
        if qf:
            _qxyzw_to_m3(qx, qy, qz, qw, cur_ri[k])
        elif gi[OM_GI_HAS_PREV_RI] != 0:
            for m in range(9):
                cur_ri[k, m] = prev_ri[k, m]
        else:
            for m in range(9):
                cur_ri[k, m] = 0.0
            cur_ri[k, 0] = 1.0
            cur_ri[k, 4] = 1.0
            cur_ri[k, 8] = 1.0
        oyk = vertical_yaw_rad_from_mat3(cur_ri[k], 0)
        oy[k] = oyk
        ry[k] = cur_ri[k, 4]
        ux_w[k] = cur_ri[k, 1]
        uz_w[k] = cur_ri[k, 7]
        co, so = math.cos(-oyk), math.sin(-oyk)
        vox[k] = co * ux_w[k] + so * uz_w[k]
        voz[k] = -so * ux_w[k] + co * uz_w[k]

    if si[2, OM_SI_OPT] == 0 and si[2, OM_SI_ACC_T] != 0:
        acc_sl = 2 if tk_ok[2] else -1
    elif (not is6t) and tk_ok[1] and si[1, OM_SI_OPT] == 0 and si[1, OM_SI_ACC_T] != 0:
        acc_sl = 1
    elif tk_ok[0] and si[0, OM_SI_OPT] == 0 and si[0, OM_SI_ACC_T] != 0:
        acc_sl = 0
    else:
        acc_sl = -1

    ch_ax = ch_ay = ch_az = 0.0
    if acc_sl >= 0:
        a0 = acc_sl * 3
        v0, v1, v2 = np.float64(baccs[a0]), np.float64(baccs[a0 + 1]), np.float64(baccs[a0 + 2])
        if math.isfinite(v0):
            ch_ax = v0
        if math.isfinite(v1):
            ch_ay = v1
        if math.isfinite(v2):
            ch_az = v2
    phx, phy, phz = (hp0, hp1, hp2) if hmd_ok else (0.0, 0.0, 0.0)

    if gi[OM_GI_HAS_SVF_ACC] == 0:
        gi[OM_GI_HAS_SVF_ACC] = 1
        svf_out[0, 0], svf_out[0, 1], svf_out[0, 2] = ch_ax, ch_ay, ch_az
        for r in range(2):
            for c in range(6):
                svf_st[r, c] = 0.0
        gf[OM_GF_AC_EMA] = math.hypot(ch_ax, ch_az)
    else:
        _svf4_vec3(ch_ax, ch_ay, ch_az, dt, 4.2, svf_st[0], svf_st[1], svf_out[0])
        gf[OM_GF_AC_EMA] += (1.0 - math.exp(-dt / 0.50)) * (math.hypot(svf_out[0, 0], svf_out[0, 2]) - gf[OM_GF_AC_EMA])

    if not hmd_ok:
        gi[OM_GI_HAS_SVF_HMD] = 0
        gi[OM_GI_LAG_PTR] = 0
        gi[OM_GI_LAG_CNT] = 0
        gi[OM_GI_HAS_ANC] = 0
    else:
        if gi[OM_GI_HAS_SVF_HMD] == 0:
            gi[OM_GI_HAS_SVF_HMD] = 1
            svf_out[1, 0], svf_out[1, 1], svf_out[1, 2] = phx, phy, phz
            for c in range(6):
                svf_st[2, c] = 0.0
            svf_st[3, 0], svf_st[3, 1], svf_st[3, 2] = phx, phy, phz
            svf_st[3, 3], svf_st[3, 4], svf_st[3, 5] = phx, phy, phz
        else:
            _svf4_vec3(phx, phy, phz, dt, 3.0, svf_st[2], svf_st[3], svf_out[1])
        if gi[OM_GI_HAS_ANC] == 0 or t_cur - gf[OM_GF_ANC_T] >= 0.18:
            if gi[OM_GI_HAS_ANC] != 0:
                dx = svf_out[1, 0] - gf[OM_GF_ANC_X]
                dy = svf_out[1, 1] - gf[OM_GF_ANC_Y]
                dz = svf_out[1, 2] - gf[OM_GF_ANC_Z]
                tr_dot = 0.0
                for m in range(9):
                    tr_dot += hmd_anc_r[m] * cur_rh[m]
                if (
                    math.sqrt(dx * dx + dy * dy + dz * dz) > 0.002
                    or math.acos(clamp((tr_dot - 1.0) * 0.5, -1.0, 1.0)) * RAD_TO_DEG > 0.5
                ):
                    gf[OM_GF_LAST_MV] = t_cur
            gi[OM_GI_HAS_ANC] = 1
            gf[OM_GF_ANC_T] = t_cur
            gf[OM_GF_ANC_X] = svf_out[1, 0]
            gf[OM_GF_ANC_Y] = svf_out[1, 1]
            gf[OM_GF_ANC_Z] = svf_out[1, 2]
            for m in range(9):
                hmd_anc_r[m] = cur_rh[m]

    hmd_mv = gi[OM_GI_HAS_ANC] != 0 and (t_cur - gf[OM_GF_LAST_MV]) <= 0.60
    ac_cy = abs(svf_out[0, 1])
    ac_cm = math.sqrt(svf_out[0, 0] ** 2 + svf_out[0, 1] ** 2 + svf_out[0, 2] ** 2)

    om_loc = om.tick_omega[0]
    om_loc.fill(0.0)
    om_w = om.tick_omega[1]
    om_w.fill(0.0)
    om_mag = om.tick_vectors[6]
    om_mag.fill(0.0)
    om_hf = om.tick_vectors[7]
    om_hf.fill(0.0)
    ed_diff = om.tick_vectors[8]
    ed_diff.fill(0.0)
    if gi[OM_GI_HAS_PREV_RI] == 0:
        gi[OM_GI_HAS_PREV_RI] = 1
        for k in range(NUM_SLOTS):
            for m in range(9):
                prev_ri[k, m] = cur_ri[k, m]
            om_ema[k, 0] = 0.0
            om_ema[k, 1] = 0.0
            om_ema[k, 2] = 0.0
    else:
        idt = 1.0 / dt
        a_om = 1.0 - math.exp(-dt / 0.12)
        for k in range(NUM_SLOTS):
            p, c = prev_ri[k], cur_ri[k]
            wxl = 0.5 * ((p[2] * c[1] + p[5] * c[4] + p[8] * c[7]) - (p[1] * c[2] + p[4] * c[5] + p[7] * c[8])) * idt
            wyl = 0.5 * ((p[0] * c[2] + p[3] * c[5] + p[6] * c[8]) - (p[2] * c[0] + p[5] * c[3] + p[8] * c[6])) * idt
            wzl = 0.5 * ((p[1] * c[0] + p[4] * c[3] + p[7] * c[6]) - (p[0] * c[1] + p[3] * c[4] + p[6] * c[7])) * idt
            om_loc[k, 0], om_loc[k, 1], om_loc[k, 2] = wxl, wyl, wzl
            om_mag[k] = math.sqrt(wxl * wxl + wyl * wyl + wzl * wzl) * RAD_TO_DEG
            om_w[k, 0] = p[0] * wxl + p[1] * wyl + p[2] * wzl
            om_w[k, 1] = p[3] * wxl + p[4] * wyl + p[5] * wzl
            om_w[k, 2] = p[6] * wxl + p[7] * wyl + p[8] * wzl
            om_ema[k, 0] += a_om * (wxl - om_ema[k, 0])
            om_ema[k, 1] += a_om * (wyl - om_ema[k, 1])
            om_ema[k, 2] += a_om * (wzl - om_ema[k, 2])
            om_hf[k] = (
                math.sqrt((wxl - om_ema[k, 0]) ** 2 + (wyl - om_ema[k, 1]) ** 2 + (wzl - om_ema[k, 2]) ** 2)
                * RAD_TO_DEG
            )
            for m in range(9):
                prev_ri[k, m] = cur_ri[k, m]
        nbrs = (
            (2 if is6t else 1, 3, 4),
            (0, 2, -1),
            (0 if is6t else 1, -1, -1),
            (0, 5, -1),
            (0, 6, -1),
            (3, -1, -1),
            (4, -1, -1),
        )
        for k in range(NUM_SLOTS):
            md = 1e30
            for ni in range(3):
                nb = nbrs[k][ni]
                if nb < 0:
                    break
                dv = (
                    math.sqrt(
                        (om_w[k, 0] - om_w[nb, 0]) ** 2
                        + (om_w[k, 1] - om_w[nb, 1]) ** 2
                        + (om_w[k, 2] - om_w[nb, 2]) ** 2
                    )
                    * RAD_TO_DEG
                )
                if dv < md:
                    md = dv
            ed_diff[k] = 0.0 if md > 1e29 else md

    vx = vyh = vz = why = whp = 0.0
    if hmd_ok:
        lc, lp, fi = int(gi[OM_GI_LAG_CNT]), int(gi[OM_GI_LAG_PTR]), -1
        for bk in range(lc):
            idx = (lp - 1 - bk + LAG_CAP) % LAG_CAP
            dtl = t_cur - lag_f[idx, 0]
            if dtl >= 0.39:
                fi = idx if dtl <= 1.0 else -1
                break
        if fi >= 0:
            dl = max(1e-3, t_cur - lag_f[fi, 0])
            vx = (svf_out[1, 0] - lag_f[fi, 1]) / dl
            vyh = (svf_out[1, 1] - lag_f[fi, 2]) / dl
            vz = (svf_out[1, 2] - lag_f[fi, 3]) / dl
            why = wrap_rad(hy - lag_f[fi, 4]) * RAD_TO_DEG / dl
            whp = wrap_rad(oy[0] - lag_f[fi, 5]) * RAD_TO_DEG / dl
        lag_f[lp, 0] = t_cur
        lag_f[lp, 1] = svf_out[1, 0]
        lag_f[lp, 2] = svf_out[1, 1]
        lag_f[lp, 3] = svf_out[1, 2]
        lag_f[lp, 4] = hy
        lag_f[lp, 5] = oy[0]
        gi[OM_GI_LAG_PTR] = (lp + 1) % LAG_CAP
        gi[OM_GI_LAG_CNT] = min(LAG_CAP, lc + 1)

    spd = math.hypot(vx, vz)
    wdir = math.atan2(-vx, -vz)
    core_ok = True
    min_ry = 1.0
    max_om = 0.0
    for k in range(NUM_SLOTS):
        if is6t and k == 1:
            sf[k, OM_SF_POKE_CD] = 0.0
            continue
        if (
            (not tk_ok[k])
            or (cf[OM_CF_K9_ON] != 0 and k9_dist[k])
            or om_mag[k] > (175.0 if k < 3 else 520.0)
            or ed_diff[k] > (60.0 if k < 3 else 550.0)
            or om_hf[k] > (30.0 if k < 3 else 350.0)
        ):
            sf[k, OM_SF_POKE_CD] = 0.6
        elif sf[k, OM_SF_POKE_CD] > 0.0:
            sf[k, OM_SF_POKE_CD] = max(0.0, sf[k, OM_SF_POKE_CD] - dt)
        if not tk_ok[k]:
            core_ok = False
        elif core_ok:
            if ry[k] < min_ry:
                min_ry = ry[k]
            if om_mag[k] > max_om:
                max_om = om_mag[k]

    ph_nz = math.isfinite(phy) and (phx * phx + phy * phy + phz * phz > 1e-6)
    if use_posture:
        if ps_u8[_PS_U_Y_STAND_VALID] != 0:
            gf[OM_GF_Y_STAND] = ps_f64[_PS_F_Y_STAND]
            gi[OM_GI_HAS_STAND_Y] = 1
            if gi[OM_GI_STAND_INIT] < 5:
                gi[OM_GI_STAND_INIT] = 5
        else:
            gi[OM_GI_HAS_STAND_Y] = 0
        if (
            hmd_ok
            and gf[OM_GF_RST_CD] <= 0.0
            and core_ok
            and min_ry > 0.86
            and max_om < 60.0
            and gi[OM_GI_HAS_STAND_Y] != 0
            and phy >= gf[OM_GF_Y_STAND] - 0.18 * gf[OM_GF_EXP_H]
            and cf[OM_CF_HMD_OFF_HEAD] == 0
        ):
            gf[OM_GF_LAST_UP] = t_cur
    else:
        if hmd_ok and gf[OM_GF_RST_CD] <= 0.0 and core_ok and min_ry > 0.86 and max_om < 60.0:
            if gi[OM_GI_HAS_STAND_Y] == 0:
                if ph_nz and (phy > 0.25 or hmd_mv):
                    gf[OM_GF_Y_STAND] = phy
                    gi[OM_GI_HAS_STAND_Y] = 1
                    gi[OM_GI_STAND_INIT] = 1
                    gf[OM_GF_LAST_UP] = t_cur
            elif phy >= gf[OM_GF_Y_STAND] - 0.18 * gf[OM_GF_EXP_H]:
                if cf[OM_CF_HMD_OFF_HEAD] == 0:
                    gf[OM_GF_LAST_UP] = t_cur
                if gi[OM_GI_STAND_INIT] < 5 or (hmd_mv and cf[OM_CF_HMD_OFF_HEAD] == 0):
                    gf[OM_GF_Y_STAND] += (1.0 - math.exp(-dt / (5.0 if phy > gf[OM_GF_Y_STAND] else 30.0))) * (
                        phy - gf[OM_GF_Y_STAND]
                    )
                    gi[OM_GI_STAND_INIT] = min(1000, int(gi[OM_GI_STAND_INIT]) + 1)

        clr_ys = True
        if (
            gi[OM_GI_HAS_STAND_Y] != 0
            and abs(phy - gf[OM_GF_Y_STAND]) > 0.18 * gf[OM_GF_EXP_H]
            and hmd_ok
            and cf[OM_CF_HMD_OFF_HEAD] == 0
            and gf[OM_GF_RST_CD] <= 0.0
            and ph_nz
            and core_ok
            and ry[0] > 0.88
            and ry[2] > 0.88
            and ry[3] > 0.85
            and ry[4] > 0.85
            and ry[5] > 0.78
            and ry[6] > 0.78
        ):
            if not hmd_mv:
                gf[OM_GF_YS_FR] += dt
                clr_ys = gf[OM_GF_YS_FR] > 1.0
            else:
                gf[OM_GF_YS_FR] = 0.0
                clr_ys = False
                if (
                    ry[0] > 0.90
                    and ry[2] > 0.90
                    and (is6t or ry[1] > 0.90)
                    and ry[3] > 0.90
                    and ry[4] > 0.90
                    and ry[5] > 0.85
                    and ry[6] > 0.85
                    and max_om < 60.0
                ):
                    if gi[OM_GI_YS_CNT] > 0 and abs(phy - gf[OM_GF_YS_SUM] / gi[OM_GI_YS_CNT]) <= 0.12:
                        gf[OM_GF_YS_SUM] += phy
                        gi[OM_GI_YS_CNT] += 1
                        gf[OM_GF_YS_DW] += dt
                    else:
                        gf[OM_GF_YS_SUM] = phy
                        gi[OM_GI_YS_CNT] = 1
                        gf[OM_GF_YS_DW] = dt
                    if gf[OM_GF_YS_DW] >= 2.5 and gi[OM_GI_YS_CNT] > 0:
                        gf[OM_GF_Y_STAND] = gf[OM_GF_YS_SUM] / gi[OM_GI_YS_CNT]
                        gi[OM_GI_STAND_INIT] = max(int(gi[OM_GI_STAND_INIT]), 10)
                        gf[OM_GF_LAST_UP] = t_cur
                        clr_ys = True
        if clr_ys:
            gf[OM_GF_YS_DW] = 0.0
            gf[OM_GF_YS_FR] = 0.0
            gf[OM_GF_YS_SUM] = 0.0
            gi[OM_GI_YS_CNT] = 0

    h_rat = (1.0 - (gf[OM_GF_Y_STAND] - phy) / gf[OM_GF_EXP_H]) if gi[OM_GI_HAS_STAND_Y] != 0 else 0.0
    min_ry_t = (
        min(ry[0], min(ry[2], min(ry[3], ry[4])))
        if is6t
        else min(ry[0], min(ry[1], min(ry[2], min(ry[3], ry[4]))))
    )
    if hmd_ok and gi[OM_GI_HAS_STAND_Y] != 0 and h_rat >= 0.55 and ry[5] > 0.70 and ry[6] > 0.70 and (spd > 0.25 or min_ry_t < COS_16):
        gf[OM_GF_ACT_ST_S] += dt

    wha, whpa = abs(why), abs(whp)
    ap = int(gi[OM_GI_WA_PTR])
    wa_t[ap] = t_cur
    wa_v[ap, 0] = False
    wa_v[ap, 1] = False
    wa_v[ap, 2] = False
    t_ok = (
        hmd_ok
        and gi[OM_GI_HAS_STAND_Y] != 0
        and (t_cur - gf[OM_GF_LAST_UP] <= 5.0)
        and tk_ok[5]
        and tk_ok[6]
        and ry[5] > 0.84
        and ry[6] > 0.84
        and tk_ok[3]
        and tk_ok[4]
        and ry[3] > 0.45
        and ry[4] > 0.45
        and gf[OM_GF_K9_LY] < 0.15
        and gf[OM_GF_RST_CD] <= 0.0
        and wha <= 30.0
        and whpa <= 35.0
        and 0.52 <= h_rat <= 0.87
        and tk_ok[0]
        and tk_ok[2]
    )
    if t_ok and ry[0] < COS_HIP_BEND and (is6t or (tk_ok[1] and ry[1] < COS_WA)) and ry[2] < COS_CH:
        az_c = wrap_rad(math.atan2(-ux_w[2], -uz_w[2]) + ah_yaw[2] * DEG_TO_RAD + sf[2, OM_SF_YAW_COMP])
        az_h = wrap_rad(math.atan2(-ux_w[0], -uz_w[0]) + ah_yaw[0] * DEG_TO_RAD + sf[0, OM_SF_YAW_COMP])
        if (
            abs(wrap_rad(az_c - az_h) * RAD_TO_DEG) <= 12.0
            and abs(wrap_rad(az_c - hy) * RAD_TO_DEG) <= 12.0
            and abs(wrap_rad(az_h - hy) * RAD_TO_DEG) <= 12.0
        ):
            for k in range(3):
                if (
                    (not (is6t and k == 1))
                    and si[k, OM_SI_OPT] == 0
                    and si[k, OM_SI_ACC_T] != 0
                    and tk_ok[k]
                    and sf[k, OM_SF_POKE_CD] <= 0.0
                    and om_mag[k] <= 150.0
                    and ed_diff[k] <= 55.0
                    and COS_82 < ry[k] < (COS_HIP_BEND if k == 0 else (COS_WA if k == 1 else COS_CH))
                ):
                    if abs(wrap_rad(wrap_rad(math.atan2(-ux_w[k], -uz_w[k]) + ah_yaw[k] * DEG_TO_RAD + sf[k, OM_SF_YAW_COMP]) - hy) * RAD_TO_DEG) <= (
                        20.0 if k == 1 else 12.0
                    ):
                        wa_f[ap, k, 0] = vox[k]
                        wa_f[ap, k, 1] = voz[k]
                        wa_f[ap, k, 2] = math.sqrt(max(1e-4, 1.0 - ry[k] * ry[k]))
                        wa_v[ap, k] = True
    gi[OM_GI_WA_PTR] = (ap + 1) % WIN_A_CAP
    gi[OM_GI_WA_CNT] = min(WIN_A_CAP, int(gi[OM_GI_WA_CNT]) + 1)

    dw_f = abs(wrap_rad(wdir - hy) * RAD_TO_DEG)
    dw_m = min(dw_f, abs(wrap_rad(wdir - (hy + math.pi)) * RAD_TO_DEG))
    wt_base = (
        hmd_ok
        and gi[OM_GI_HAS_STAND_Y] != 0
        and gf[OM_GF_RST_CD] <= 0.0
        and gf[OM_GF_K9_LY] < 0.15
        and cf[OM_CF_PAUSED_POSTURE] == 0
        and cf[OM_CF_SIDEWAYS_GAZE] == 0
        and h_rat >= 0.82
        and -0.15 <= vyh <= 0.20
        and spd >= 0.30
        and dw_m <= 18.0
        and wha <= 30.0
        and whpa <= 30.0
        and tk_ok[0]
        and tk_ok[2]
        and (is6t or tk_ok[1])
        and ry[0] >= 0.86
        and ry[2] >= 0.86
        and (is6t or ry[1] >= 0.86)
    )
    gf[OM_GF_W_TW_S] = (gf[OM_GF_W_TW_S] + dt) if wt_base else max(0.0, gf[OM_GF_W_TW_S] - 2.0 * dt)
    twp = int(gi[OM_GI_WTW_PTR])
    wtw_t[twp, 0] = t_cur
    wtw_t[twp, 1] = dt
    for k in range(3):
        wtw_v[twp, k] = False
        if (
            (not (is6t and k == 1))
            and si[k, OM_SI_OPT] == 0
            and si[k, OM_SI_ACC_T] != 0
            and wt_base
            and gf[OM_GF_W_TW_S] >= 0.45
            and sf[k, OM_SF_POKE_CD] <= 0.0
            and cf[OM_CF_AH_ON] != 0
            and cf[OM_CF_CAL_LOCK] != 0
            and cf[OM_CF_SVF_OK] != 0
            and ah_info[k] >= (90.0 if k == 2 else 180.0)
            and abs(wrap_deg(ah_svf[k] - ah_yaw[k])) <= 3.5
        ):
            ra = wrap_rad(oy[k] + ah_yaw[k] * DEG_TO_RAD + sf[k, OM_SF_YAW_COMP] - hy)
            rs = wrap_rad(oy[k] + ah_svf[k] * DEG_TO_RAD + sf[k, OM_SF_YAW_COMP] - hy)
            if abs(ra) <= 35.0 * DEG_TO_RAD and abs(rs) <= 35.0 * DEG_TO_RAD:
                wtw_r[twp, k] = (min(abs(ra), abs(rs)) * (1.0 if ra >= 0.0 else -1.0)) if ra * rs > 0.0 else 0.0
                wtw_v[twp, k] = True
    gi[OM_GI_WTW_PTR] = (twp + 1) % WIN_TW_CAP
    gi[OM_GI_WTW_CNT] = min(WIN_TW_CAP, int(gi[OM_GI_WTW_CNT]) + 1)

    sh_wk = (
        hmd_ok
        and gi[OM_GI_HAS_STAND_Y] != 0
        and gf[OM_GF_RST_CD] <= 0.0
        and gf[OM_GF_K9_LY] < 0.15
        and cf[OM_CF_PAUSED_POSTURE] == 0
        and h_rat >= 0.80
        and -0.12 <= vyh <= 0.20
        and 0.12 <= gf[OM_GF_AC_EMA] <= 1.35
        and ac_cy <= 2.8
        and ac_cm <= 3.5
        and tk_ok[0]
        and tk_ok[2]
        and ry[0] >= 0.82
        and ry[2] >= 0.80
        and spd >= 0.48
        and dw_f <= 16.0
        and wha <= 24.0
        and whpa <= 28.0
    )
    bp = int(gi[OM_GI_WB_PTR])
    wb_t[bp, 0] = t_cur
    wb_t[bp, 1] = dt
    for z in range(2):
        th_k, sh_k, b_th, b_sh = (3, 5, 0, 2) if z == 0 else (4, 6, 1, 3)
        th_ok = sh_wk and tk_ok[th_k] and sf[th_k, OM_SF_POKE_CD] <= 0.0 and ry[th_k] >= 0.58
        if th_ok:
            gf[OM_GF_W_S0 + z] += dt
        elif wha <= 26.0 and dw_f <= 18.0 and spd >= 0.36:
            gf[OM_GF_W_S0 + z] = max(0.0, gf[OM_GF_W_S0 + z] - 2.0 * dt)
        else:
            gf[OM_GF_W_S0 + z] = 0.0
        wb_omx[bp, z] = om_loc[th_k, 0] if th_ok else 0.0
        for pi in range(2):
            k, bi = (th_k, b_th) if pi == 0 else (sh_k, b_sh)
            if th_ok and tk_ok[k] and si[k, OM_SI_OPT] == 0 and si[k, OM_SI_ACC_T] != 0 and sf[k, OM_SF_POKE_CD] <= 0.0 and (pi == 0 or ry[k] >= 0.65):
                wx, wy_l, wz = om_loc[k, 0], om_loc[k, 1], om_loc[k, 2]
                wwx, wwz = om_w[k, 0], om_w[k, 2]
                wb_f[bp, bi, 0] = vox[k]
                wb_f[bp, bi, 1] = voz[k]
                wb_f[bp, bi, 2] = wx * wx
                wb_f[bp, bi, 3] = wx * wz
                wb_f[bp, bi, 4] = wz * wz
                wb_f[bp, bi, 5] = wy_l * wy_l
                wb_f[bp, bi, 6] = wwx * wwx
                wb_f[bp, bi, 7] = wwx * wwz
                wb_f[bp, bi, 8] = wwz * wwz
                wb_v[bp, bi] = True
            else:
                wb_v[bp, bi] = False

    gi[OM_GI_WB_PTR] = (bp + 1) % WIN_B_CAP
    gi[OM_GI_WB_CNT] = min(WIN_B_CAP, int(gi[OM_GI_WB_CNT]) + 1)
    wt_act = wt_base and gf[OM_GF_W_TW_S] >= 0.45
    any_acc = False
    for k in range(3):
        si[k, OM_SI_ACT] = (
            1
            if (not (is6t and k == 1) and si[k, OM_SI_OPT] == 0 and si[k, OM_SI_ACC_T] != 0 and (wa_v[ap, k] or wtw_v[twp, k] or (wt_act and sf[k, OM_SF_POKE_CD] <= 0.0)))
            else 0
        )
        any_acc = any_acc or bool(wa_v[ap, k]) or bool(wtw_v[twp, k])
    for bi in range(4):
        si[3 + bi, OM_SI_ACT] = 1 if wb_v[bp, bi] else 0
        any_acc = any_acc or bool(wb_v[bp, bi])
    if any_acc:
        gf[OM_GF_ACC_S] += dt
    gf[OM_GF_T_DT] += dt
    if gf[OM_GF_T_DT] < DT_UPDATE_S - 1e-6:
        return False
    du = gf[OM_GF_T_DT]
    gf[OM_GF_T_DT] = 0.0
    _run_window_update(t_cur, du, ap, twp, wdir, is6t, om)
    return True


@njit(nogil=True, cache=True)
def _om_ingest_core_njit(
    om: OmState,
    now_s: float,
    hp3: np.ndarray,
    hr_xyzw4: np.ndarray,
    hmd_v: bool,
    brots_xyzw36: np.ndarray,
    baccs27: np.ndarray,
    bages9: np.ndarray,
    bval9: np.ndarray,
    is6t: bool,
    slot_opt7: np.ndarray,
    slot_acc_t7: np.ndarray,
    slot_max_age7: np.ndarray,
    use_posture: bool,
    ps_f64: np.ndarray,
    ps_u8: np.ndarray,
) -> bool:
    """50 Hz causal online mounting ingest kernel. Returns True when 5 Hz window update ran."""
    if om.u8[OM_U8_ENABLED] == 0 or (not math.isfinite(now_s)):
        return False
    if om.gi[OM_GI_HAS_ST] == 0:
        om.gi[OM_GI_HAS_ST] = 1
        om.gf[OM_GF_LAST_ST] = now_s
        dt = DT_TARGET_S
    else:
        rdt = now_s - om.gf[OM_GF_LAST_ST]
        if rdt < -0.5 or rdt > DT_GAP_RESET_S:
            om_clear_buffers_njit(om)
            om.gf[OM_GF_LAST_ST] = now_s
            dt = DT_TARGET_S
        elif rdt < DT_STEP_MIN_S:
            return False
        else:
            om.gf[OM_GF_LAST_ST] = now_s
            dt = rdt if rdt > 1e-3 else 1e-3

    for s in range(NUM_SLOTS):
        opt = 1 if slot_opt7[s] != 0 else 0
        om.si[s, OM_SI_OPT] = opt
        om.si[s, OM_SI_ACC_T] = 1 if slot_acc_t7[s] != 0 else 0
        om.sf[s, OM_SF_MAX_AGE] = np.float64(slot_max_age7[s])
        if opt != 0:
            om.sf[s, OM_SF_M_EST] = 0.0
            om.sf[s, OM_SF_M_ON] = 0.0
            om.sf[s, OM_SF_M_HAT] = 0.0
            om.sf[s, OM_SF_EV_S] = 0.0
            om.sf[s, OM_SF_CACHE_RAD] = math.nan
            om.sf[s, OM_SF_YAW_COMP] = 0.0
            om.sf[s, OM_SF_COMP_CACHE_RAD] = math.nan
            om.sf[s, OM_SF_COMP_CACHE_W] = 1.0
            om.sf[s, OM_SF_COMP_CACHE_Y] = 0.0
            om.offsets_deg[s] = 0.0

    ran = _step_50hz_njit(
        now_s, dt, hp3, hr_xyzw4, hmd_v, brots_xyzw36, baccs27, bages9, bval9, is6t, om,
        use_posture, ps_f64, ps_u8,
    )
    _sync_offsets_deg_njit(om)
    return ran


@njit(nogil=True, cache=True)
def om_ingest_njit(
    om: OmState,
    now_s: float,
    hp3: np.ndarray,
    hr_xyzw4: np.ndarray,
    hmd_v: bool,
    brots_xyzw36: np.ndarray,
    baccs27: np.ndarray,
    bages9: np.ndarray,
    bval9: np.ndarray,
    is6t: bool,
    slot_opt7: np.ndarray,
    slot_acc_t7: np.ndarray,
    slot_max_age7: np.ndarray,
) -> bool:
    return _om_ingest_core_njit(
        om, now_s, hp3, hr_xyzw4, hmd_v, brots_xyzw36, baccs27, bages9, bval9, is6t,
        slot_opt7, slot_acc_t7, slot_max_age7, False, om.gf, om.u8,
    )


@njit(nogil=True, cache=True)
def om_apply_bgref_njit(
    om: OmState,
    dt_s: float,
    gate_on_active_motion: bool,
    bg_valid: bool,
    bg_mount_epoch: int,
    mount_fisher7: np.ndarray,
    m_bg_deg7: np.ndarray,
) -> bool:
    """Fuse background reference mounting estimate into OmState with slew-rate limit."""
    if om.u8[OM_U8_ENABLED] == 0 or om.u8[OM_U8_BG_FUSION_EN] == 0 or (not math.isfinite(dt_s)) or dt_s <= 0.0:
        return False
    if (not bg_valid) or bg_mount_epoch != om.gi[OM_GI_MOUNT_EPOCH]:
        om.gi[OM_GI_HAS_BG] = 0
        return False
    sf, si, gf, gi, cf = om.sf, om.si, om.gf, om.gi, om.cf
    if gate_on_active_motion and (
        cf[OM_CF_PAUSED_POSTURE] != 0 or cf[OM_CF_HMD_OFF_HEAD] != 0 or gf[OM_GF_RST_CD] > 0.0 or gf[OM_GF_K9_LY] >= 0.15
    ):
        return False
    slim = DEG_TO_RAD * clamp(dt_s, 0.0, 0.25)
    any_f = False
    for k in range(NUM_SLOTS):
        if si[k, OM_SI_OPT] != 0:
            sf[k, OM_SF_M_EST] = 0.0
            sf[k, OM_SF_M_ON] = 0.0
            sf[k, OM_SF_M_HAT] = 0.0
            sf[k, OM_SF_CACHE_RAD] = math.nan
            sf[k, OM_SF_YAW_COMP] = 0.0
            sf[k, OM_SF_COMP_CACHE_RAD] = math.nan
            sf[k, OM_SF_COMP_CACHE_W] = 1.0
            sf[k, OM_SF_COMP_CACHE_Y] = 0.0
            continue
        if si[k, OM_SI_ACC_T] == 0 or (gate_on_active_motion and si[k, OM_SI_ACT] == 0):
            continue
        fb = np.float64(mount_fisher7[k])
        mb = np.float64(m_bg_deg7[k])
        mon = sf[k, OM_SF_M_ON]
        pos_f = math.isfinite(fb + mb) and fb > 0.0
        if pos_f:
            any_f = True
            mbr = clamp(mb, -MAX_OFFSET_DEG, MAX_OFFSET_DEG) * DEG_TO_RAD
            fl = 4000.0 if (abs(mon * RAD_TO_DEG) > 0.05 or sf[k, OM_SF_EV_S] >= 0.55) else 1000.0
            num = fl * math.sin(mon) + fb * math.sin(mbr)
            den = fl * math.cos(mon) + fb * math.cos(mbr)
            mt = clamp(math.atan2(num, den), -MAX_OFFSET_RAD, MAX_OFFSET_RAD) if (num * num + den * den > 1e-12) else mon
        elif si[k, OM_SI_BG_APP] != 0 or abs(sf[k, OM_SF_M_HAT] - mon) <= 1e-12:
            continue
        else:
            mt = mon
        err = wrap_rad(mt - sf[k, OM_SF_M_HAT])
        sf[k, OM_SF_M_HAT] = clamp(
            mt if abs(err) <= slim else sf[k, OM_SF_M_HAT] + slim * (1.0 if err > 0.0 else -1.0),
            -MAX_OFFSET_RAD,
            MAX_OFFSET_RAD,
        )
        if pos_f:
            si[k, OM_SI_BG_APP] = 1
    if any_f:
        gi[OM_GI_HAS_BG] = 1
    _sync_offsets_deg_njit(om)
    return any_f


@njit(nogil=True, cache=True)
def om_apply_downstream_njit(
    om: OmState,
    bone_local_rot: np.ndarray,
    bone_rot_offset: np.ndarray,
    pause_tracking: bool,
    extended_knee: bool,
    pres_mask: int,
    opt_mask: int,
    l_arm_from_ctrl: bool,
    r_arm_from_ctrl: bool,
    has_sep_w: bool = True,
) -> bool:
    """Apply active mounting offsets directly to skeleton bone_local_rot in-place."""
    if om.u8[OM_U8_ENABLED] == 0 or pause_tracking:
        return False
    any_nz = False
    for k in range(NUM_SLOTS):
        if om.si[k, OM_SI_OPT] == 0 and (abs(om.sf[k, OM_SF_M_HAT]) > 1e-5 or abs(om.sf[k, OM_SF_YAW_COMP]) > 1e-5):
            any_nz = True
            break
    if not any_nz:
        return False

    has_uch = (pres_mask & (1 << 3)) != 0
    has_ch = (pres_mask & (1 << 4)) != 0
    has_wa = (pres_mask & (1 << 5)) != 0
    has_hi = (pres_mask & (1 << 6)) != 0
    has_lth = (pres_mask & (1 << 7)) != 0
    has_rth = (pres_mask & (1 << 8)) != 0
    has_lsh = (pres_mask & (1 << 9)) != 0
    has_rsh = (pres_mask & (1 << 10)) != 0
    has_lf = (pres_mask & (1 << 11)) != 0
    has_rf = (pres_mask & (1 << 12)) != 0

    opt_uch = (opt_mask & (1 << 3)) != 0
    opt_ch = (opt_mask & (1 << 4)) != 0
    opt_wa = (opt_mask & (1 << 5)) != 0
    opt_hi = (opt_mask & (1 << 6)) != 0
    opt_lth = (opt_mask & (1 << 7)) != 0
    opt_rth = (opt_mask & (1 << 8)) != 0
    opt_lsh = (opt_mask & (1 << 9)) != 0
    opt_rsh = (opt_mask & (1 << 10)) != 0

    # Pelvis / hip bones (7, 8, 9, 10)
    hip_slot = -1
    hip_opt = True
    if has_hi:
        hip_slot, hip_opt = 0, opt_hi
    elif has_wa:
        hip_slot, hip_opt = 0, opt_wa
    elif has_ch:
        hip_slot, hip_opt = 2, opt_ch
    elif has_uch:
        hip_slot, hip_opt = 2, opt_uch
    if hip_slot >= 0 and (not hip_opt):
        rw, ry = _slot_wy_njit(om, hip_slot)
        lw, ly = _slot_comp_wy_njit(om, hip_slot)
        if lw != 1.0 or ly != 0.0 or rw != 1.0 or ry != 0.0:
            _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 7, lw, ly, rw, ry)
            _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 8, lw, ly, rw, ry)
            _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 9, lw, ly, rw, ry)
            _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 10, lw, ly, rw, ry)

    # Waist bone (6)
    wa_slot = -1
    wa_opt = True
    if has_sep_w and has_wa and has_hi:
        wa_slot, wa_opt = 1, opt_wa
    elif has_wa:
        wa_slot = 0
        wa_opt = opt_hi if has_hi else opt_wa
    elif has_ch:
        wa_slot, wa_opt = 2, opt_ch
    elif has_hi:
        wa_slot, wa_opt = 0, opt_hi
    elif has_uch:
        wa_slot, wa_opt = 2, opt_uch
    if wa_slot >= 0 and (not wa_opt):
        rw, ry = _slot_wy_njit(om, wa_slot)
        lw, ly = _slot_comp_wy_njit(om, wa_slot)
        if lw != 1.0 or ly != 0.0 or rw != 1.0 or ry != 0.0:
            _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 6, lw, ly, rw, ry)

    # Chest bone (5) and optional upper chest (3, 4) + derived arm sync
    if has_ch or has_uch:
        ch_opt = opt_ch if has_ch else opt_uch
        if not ch_opt:
            rw, ry = _slot_wy_njit(om, 2)
            lw, ly = _slot_comp_wy_njit(om, 2)
            if lw != 1.0 or ly != 0.0 or rw != 1.0 or ry != 0.0:
                _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 5, lw, ly, rw, ry)
                if (not has_uch) or (not has_ch):
                    _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 3, lw, ly, rw, ry)
                    _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 4, lw, ly, rw, ry)
                    _sync_upper_chest_arms_njit(
                        bone_local_rot, bone_rot_offset, pres_mask, l_arm_from_ctrl, r_arm_from_ctrl
                    )

    # Left thigh (11, optional 13)
    if has_lth and (not opt_lth):
        rw, ry = _slot_wy_njit(om, 3)
        lw, ly = _slot_comp_wy_njit(om, 3)
        if lw != 1.0 or ly != 0.0 or rw != 1.0 or ry != 0.0:
            _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 11, lw, ly, rw, ry)
            if not (extended_knee and has_lsh):
                _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 13, lw, ly, rw, ry)

    # Right thigh (12, optional 14)
    if has_rth and (not opt_rth):
        rw, ry = _slot_wy_njit(om, 4)
        lw, ly = _slot_comp_wy_njit(om, 4)
        if lw != 1.0 or ly != 0.0 or rw != 1.0 or ry != 0.0:
            _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 12, lw, ly, rw, ry)
            if not (extended_knee and has_rsh):
                _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 14, lw, ly, rw, ry)

    # Left shin (15, optional 17, 19)
    if has_lsh and (not opt_lsh):
        rw, ry = _slot_wy_njit(om, 5)
        lw, ly = _slot_comp_wy_njit(om, 5)
        if lw != 1.0 or ly != 0.0 or rw != 1.0 or ry != 0.0:
            _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 15, lw, ly, rw, ry)
            if not has_lf:
                _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 17, lw, ly, rw, ry)
                _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 19, lw, ly, rw, ry)

    # Right shin (16, optional 18, 20)
    if has_rsh and (not opt_rsh):
        rw, ry = _slot_wy_njit(om, 6)
        lw, ly = _slot_comp_wy_njit(om, 6)
        if lw != 1.0 or ly != 0.0 or rw != 1.0 or ry != 0.0:
            _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 16, lw, ly, rw, ry)
            if not has_rf:
                _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 18, lw, ly, rw, ry)
                _rot_bone_lr_y_njit(bone_local_rot, bone_rot_offset, 20, lw, ly, rw, ry)

    return True


def _f64(src, buf: np.ndarray, n: int) -> np.ndarray:
    if isinstance(src, np.ndarray) and src.dtype == np.float64 and src.ndim == 1 and src.shape[0] >= n and src.flags.c_contiguous:
        return src
    for i in range(n):
        buf[i] = float(src[i])
    return buf


def _call(obj: Any, s: str, c: str, *args: Any, default: Any = 0.0) -> Any:
    fn = getattr(obj, s, None) or getattr(obj, c, None)
    return fn(*args) if fn is not None else default


class OnlineMountingEstimator:
    """Thin Python facade over OmState (0b6adc1a4 parity)."""

    NUM_SLOTS, MAX_OFFSET_DEG, MAX_OFFSET_RAD = NUM_SLOTS, MAX_OFFSET_DEG, MAX_OFFSET_RAD

    def __init__(self) -> None:
        self.state: OmState = make_om_state(enabled=True, bg_mount_fusion_enabled=False)
        self._persist_cb: Optional[Callable[[list[float]], None]] = None
        # Zero-copy aliases into self.state (single source of truth)
        self._sf = self.state.sf
        self._si = self.state.si
        self._gf = self.state.gf
        self._gi = self.state.gi
        self._cf = self.state.cf
        self._ahAppliedYawDeg9 = self.state.ah_yaw
        self._ah_svf = self.state.ah_svf
        self._ah_info = self.state.ah_info
        self._k9_dist = self.state.k9_dist
        self._str_ed = self.state.str_ed
        self._s_q4 = np.zeros(4, dtype=np.float64)
        self._s_a3 = np.zeros(3, dtype=np.float64)
        self._s_bg = (np.zeros(7, dtype=np.float64), np.zeros(7, dtype=np.float64))
        self._c_yaw9 = np.zeros(9, dtype=np.float64)
        self._c_svf9 = np.zeros(9, dtype=np.float64)
        self._c_info9 = np.zeros(9, dtype=np.float64)
        self._c_k9d9 = np.zeros(9, dtype=np.bool_)
        self._c_stred9 = np.zeros(9, dtype=np.bool_)
        self._s_w7 = np.ones(7, dtype=np.float64)
        self._s_y7 = np.zeros(7, dtype=np.float64)

    @property
    def enabled(self) -> bool:
        return self.state.u8[OM_U8_ENABLED] != 0

    @enabled.setter
    def enabled(self, v: bool) -> None:
        self.state.u8[OM_U8_ENABLED] = 1 if v else 0

    @property
    def bgMountFusionEnabled(self) -> bool:
        return self.state.u8[OM_U8_BG_FUSION_EN] != 0

    @bgMountFusionEnabled.setter
    def bgMountFusionEnabled(self, v: bool) -> None:
        self.state.u8[OM_U8_BG_FUSION_EN] = 1 if v else 0

    acceptedSec = property(lambda s: float(s.state.gf[OM_GF_ACC_S]))
    activeStandingSec = property(lambda s: float(s.state.gf[OM_GF_ACT_ST_S]))
    currentMountEpoch = property(lambda s: int(s.state.gi[OM_GI_MOUNT_EPOCH]))
    offsetsDeg = property(lambda s: (s.state.sf[:, OM_SF_M_HAT] * RAD_TO_DEG).tolist())
    _yStandEma = property(
        lambda s: float(s.state.gf[OM_GF_Y_STAND]),
        lambda s, v: s.state.gf.__setitem__(OM_GF_Y_STAND, float(v)),
    )
    _hasStandY = property(
        lambda s: s.state.gi[OM_GI_HAS_STAND_Y] != 0,
        lambda s, v: s.state.gi.__setitem__(OM_GI_HAS_STAND_Y, 1 if v else 0),
    )
    _standInitSamples = property(
        lambda s: int(s.state.gi[OM_GI_STAND_INIT]),
        lambda s, v: s.state.gi.__setitem__(OM_GI_STAND_INIT, int(v)),
    )

    def copy_offsets_deg(self, dst: Any) -> None:
        n = min(NUM_SLOTS, len(dst))
        dst[:n] = (self.state.sf[:n, OM_SF_M_HAT] * RAD_TO_DEG).tolist()

    def max_offset_deg(self) -> float:
        return float(np.max(np.abs(self.state.sf[:, OM_SF_M_HAT]))) * RAD_TO_DEG

    def get_applied_mount_offset_deg(self, slot: int) -> float:
        st = self.state
        if st.u8[OM_U8_ENABLED] != 0 and 0 <= slot < NUM_SLOTS and st.si[slot, OM_SI_OPT] == 0:
            return float(st.sf[slot, OM_SF_M_HAT] * RAD_TO_DEG)
        return 0.0

    def get_online_mount_offset_deg(self, slot: int) -> float:
        st = self.state
        if st.u8[OM_U8_ENABLED] != 0 and 0 <= slot < NUM_SLOTS and st.si[slot, OM_SI_OPT] == 0:
            return float(st.sf[slot, OM_SF_M_ON] * RAD_TO_DEG)
        return 0.0

    def get_yaw_comp_rad(self, slot: int) -> float:
        st = self.state
        if st.u8[OM_U8_ENABLED] != 0 and 0 <= slot < NUM_SLOTS and st.si[slot, OM_SI_OPT] == 0:
            yc = float(st.sf[slot, OM_SF_YAW_COMP])
            return yc if abs(yc) > 1e-5 else 0.0
        return 0.0

    def set_persist_callback(self, cb: Optional[Callable[[list[float]], None]]) -> None:
        self._persist_cb = cb

    def get_snapshot(self) -> OnlineMountingSnapshot:
        st = self.state
        offs = tuple(float(v) for v in (st.sf[:, OM_SF_M_HAT] * RAD_TO_DEG))
        mx = max((abs(v) for v in offs), default=0.0)
        en = st.u8[OM_U8_ENABLED] != 0
        return OnlineMountingSnapshot(
            en,
            en and mx > 0.05,
            float(st.gf[OM_GF_ACC_S]),
            float(st.gf[OM_GF_ACT_ST_S]),
            mx,
            int(st.gi[OM_GI_MOUNT_EPOCH]),
            st.u8[OM_U8_BG_FUSION_EN] != 0,
            st.gi[OM_GI_HAS_BG] != 0,
            offs,
        )

    def load_saved_offsets_deg(self, deg_list: Sequence[float]) -> bool:
        if len(deg_list) != NUM_SLOTS:
            return False
        arr = np.ascontiguousarray([float(v) for v in deg_list], dtype=np.float64)
        return bool(om_load_saved_offsets_njit(self.state, arr))

    def on_full_reset(self) -> None:
        om_reset_full_njit(self.state)

    def on_mounting_reset(self, yaw_reset_included: bool = False) -> None:
        om_reset_mounting_njit(self.state)

    def on_yaw_reset(self, latch_yaw_comp: bool = True) -> None:
        om_reset_yaw_njit(self.state, bool(latch_yaw_comp))

    def on_yaw_or_recenter_pause(self) -> None:
        om_pause_njit(self.state)

    def set_paused_for_tracking(self, paused: bool) -> None:
        if paused:
            om_pause_njit(self.state)

    def clear_background_state(self) -> None:
        om_clear_background_njit(self.state)

    def sync_coupling(
        self,
        ah: Optional[Any],
        df: Optional[Any],
        otpe: Optional[Any],
        shared_posture: Optional[Any] = None,
    ) -> None:
        def _on(o: Any) -> bool:
            return (
                o is not None
                and bool(getattr(o, "enabled", False))
                and not bool(getattr(o, "paused_for_calibration", getattr(o, "pausedForCalibration", False)))
            )

        eh = float(_call(otpe, "get_expected_eye_height_m", "getExpectedEyeHeightM", default=math.nan)) if otpe is not None else math.nan
        use_sp = shared_posture is not None and int(getattr(shared_posture, "step_seq", 0)) > 0
        ah_on = _on(ah)
        ah_oh = (
            bool(getattr(shared_posture, "hmd_off_head", False))
            if use_sp
            else (bool(_call(ah, "is_hmd_off_head_latest", "isHmdOffHeadLatest", default=False)) if ah_on else False)
        )
        if ah_on:
            ah_cal = bool(_call(ah, "is_cal_locked", "isCalLocked", default=False))
            ah_svf_ok = bool(_call(ah, "is_svf_band_ok", "isSvfBandOk", default=False))
            ah_pp = bool(_call(ah, "is_paused_posture", "isPausedPosture", default=False))
            ah_sg = bool(_call(ah, "is_sideways_gaze", "isSidewaysGaze", default=False))
            for dst, s, c in (
                (self._c_yaw9, "get_online_applied_yaw_deg", "getOnlineAppliedYawDeg"),
                (self._c_svf9, "get_svf_obs_deg", "getSvfObsDeg"),
                (self._c_info9, "get_svf_node_info", "getSvfNodeInfo"),
            ):
                fn = getattr(ah, s, None) or getattr(ah, c, None)
                if fn is not None:
                    for k in range(9):
                        dst[k] = float(fn(k))
                else:
                    dst[:] = 0.0
        else:
            ah_cal = ah_svf_ok = ah_pp = ah_sg = False
            self._c_yaw9[:] = 0.0
            self._c_svf9[:] = 0.0
            self._c_info9[:] = 0.0

        k9_on = _on(df)
        if k9_on:
            k9_ly = float(_call(df, "get_lying_prob", "getLyingProb", default=0.0))
            fn = getattr(df, "is_slot_disturbed", None) or getattr(df, "isSlotDisturbed", None)
            if fn is not None:
                for k in range(9):
                    self._c_k9d9[k] = bool(fn(k))
            else:
                self._c_k9d9[:] = False
        else:
            k9_ly = 0.0
            self._c_k9d9[:] = False

        otpe_on = otpe is not None and bool(getattr(otpe, "enabled", False))
        if otpe_on:
            fn = getattr(otpe, "is_edge_solved", None) or getattr(otpe, "isEdgeSolved", None)
            if fn is not None:
                for e in range(9):
                    self._c_stred9[e] = bool(fn(e))
            else:
                self._c_stred9[:] = False
        else:
            self._c_stred9[:] = False

        om_sync_coupling_njit(
            self.state, eh, ah_on, ah_cal, ah_svf_ok, ah_pp, ah_sg, ah_oh,
            self._c_yaw9, self._c_svf9, self._c_info9, k9_on, k9_ly, self._c_k9d9, otpe_on, self._c_stred9,
        )

    def _pack_slot(self, slot: int, tr: Tracker, now_ns: int) -> None:
        st = self.state
        phys = (
            (not tr.is_internal)
            and (not tr.is_hmd)
            and (not tr.is_computed)
            and (not tr.has_pos)
            and tr.has_rot
            and tr.data_type == TrackerDataType.ROTATION
        )
        opt = tr.is_external_6dof or (not phys)
        acc_t = (not opt) and phys and tr.has_acc and bool(tr.accel_polarity_trusted)
        st.s_opt[slot] = 1 if opt else 0
        st.s_acc_t[slot] = 1 if acc_t else 0
        ma = tr.hard_packet_age_ms()
        ldt = tr.last_data_tick_ns
        age = (now_ns - ldt) * 1e-6 if (ldt > 0 and now_ns > ldt) else 0.0
        st.s_max_age[slot] = ma
        st.s_bv[slot] = tr.status.send_data and tr.has_rot and age <= ma
        st.s_bag[slot] = age
        q = tr.get_physics_rot(self._s_q4)
        st.s_br[slot * 4 : slot * 4 + 4] = (q[1], q[2], q[3], q[0])
        if acc_t:
            tr.get_world_adjusted_accel(self._s_a3)
            st.s_ba[slot * 3 : slot * 3 + 3] = self._s_a3
        else:
            st.s_ba[slot * 3 : slot * 3 + 3] = 0.0

    def _maybe_persist(self, now_s: float) -> None:
        st = self.state
        if self._persist_cb is not None and (now_s - st.gf[OM_GF_PERS_T]) >= 5.0:
            deg = st.sf[:, OM_SF_M_HAT] * RAD_TO_DEG
            if float(np.max(np.abs(deg))) >= 0.5 and float(np.max(np.abs(deg - st.sf[:, OM_SF_LAST_PERS]))) >= 0.5:
                st.sf[:, OM_SF_LAST_PERS] = deg
                st.gf[OM_GF_PERS_T] = now_s
                self._persist_cb(deg.tolist())

    def ingest(
        self,
        skeleton: Any,
        nowNs: Optional[int] = None,
        autoHeading: Optional[Any] = None,
        disturbanceFilter: Optional[Any] = None,
        trackerPositionEstimator: Optional[Any] = None,
        shared_posture: Optional[Any] = None,
    ) -> None:
        st = self.state
        if st.u8[OM_U8_ENABLED] == 0:
            return
        if skeleton.pause_tracking:
            om_pause_njit(st)
            return

        def _lv(t: Optional[Tracker]) -> Optional[Tracker]:
            return t if (t is not None and t.status.send_data) else None

        pt, head = skeleton.pos_trackers, _lv(skeleton.head_tracker)
        if head is None:
            return
        lhi, lwa, ch = _lv(pt[6]), _lv(pt[5]), _lv(pt[4]) or _lv(pt[3])
        lth, rth, lsh, rsh = pt[7], pt[8], pt[9], pt[10]
        pelv = lhi or lwa
        if pelv is None or ch is None or any(_lv(t) is None for t in (lth, rth, lsh, rsh)):
            return
        has_w = lhi is not None and lwa is not None
        check_list = (pelv, lwa, ch, lth, rth, lsh, rsh) if has_w else (pelv, ch, lth, rth, lsh, rsh)
        if any((not t.is_external_6dof) and t.needs_reset for t in check_list if t is not None):
            om_pause_njit(st)
            return

        t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        now_s = t_ns * 1e-9
        if (not math.isfinite(now_s)) or (st.gi[OM_GI_HAS_ST] != 0 and -0.5 <= (now_s - st.gf[OM_GF_LAST_ST]) < DT_STEP_MIN_S):
            return
        hv = head.has_pos and head.has_rot and (head.last_data_tick_ns <= 0 or (t_ns - head.last_data_tick_ns) * 1e-6 <= head.hard_packet_age_ms())
        st.s_hp[:] = head.pos
        hq = head.get_adjusted_rot(self._s_q4)
        st.s_hr[:] = (hq[1], hq[2], hq[3], hq[0])
        self._pack_slot(0, pelv, t_ns)
        if has_w and lwa is not None:
            self._pack_slot(1, lwa, t_ns)
        else:
            st.s_opt[1] = 0
            st.s_acc_t[1] = 1
            st.s_max_age[1] = 50.0
            st.s_bv[1] = False
            st.s_bag[1] = 1e9
            st.s_br[4:8] = (0.0, 0.0, 0.0, 1.0)
            st.s_ba[3:6] = 0.0
        for s, t in ((2, ch), (3, lth), (4, rth), (5, lsh), (6, rsh)):
            self._pack_slot(s, t, t_ns)
        self.sync_coupling(autoHeading, disturbanceFilter, trackerPositionEstimator, shared_posture=shared_posture)
        use_ps = shared_posture is not None and int(getattr(shared_posture, "step_seq", 0)) > 0
        ps_st = (shared_posture.state if hasattr(shared_posture, "state") else shared_posture) if use_ps else None
        ran = _om_ingest_core_njit(
            st, now_s, st.s_hp, st.s_hr, hv, st.s_br, st.s_ba, st.s_bag, st.s_bv,
            not has_w, st.s_opt, st.s_acc_t, st.s_max_age,
            use_ps, ps_st.f64 if ps_st is not None else st.gf, ps_st.u8 if ps_st is not None else st.u8,
        )
        if ran:
            self._maybe_persist(now_s)

    def ingest_pre_heading(
        self,
        nowSec: float,
        hmdPos: Sequence[float],
        hmdRot: Sequence[float],
        hmdValid: bool,
        bodyRots9: Sequence[float],
        bodyAccs9: Sequence[float],
        bodyAgesMs9: Sequence[float],
        bodyValid9: Sequence[bool],
        is6T: bool,
        autoHeading: Optional[Any] = None,
        disturbanceFilter: Optional[Any] = None,
        trackerPositionEstimator: Optional[Any] = None,
        shared_posture: Optional[Any] = None,
    ) -> None:
        st = self.state
        self.sync_coupling(autoHeading, disturbanceFilter, trackerPositionEstimator, shared_posture=shared_posture)
        st.s_opt[:] = 0
        st.s_acc_t[:] = 1
        st.s_max_age[:] = 50.0
        if isinstance(bodyValid9, np.ndarray) and bodyValid9.dtype == np.bool_ and bodyValid9.shape[0] >= 9 and bodyValid9.flags.c_contiguous:
            bv_a = bodyValid9
        else:
            for i in range(9):
                st.s_bv[i] = bool(bodyValid9[i])
            bv_a = st.s_bv
        now_s = float(nowSec)
        use_ps = shared_posture is not None and int(getattr(shared_posture, "step_seq", 0)) > 0
        ps_st = (shared_posture.state if hasattr(shared_posture, "state") else shared_posture) if use_ps else None
        ran = _om_ingest_core_njit(
            st,
            now_s,
            _f64(hmdPos, st.s_hp, 3),
            _f64(hmdRot, st.s_hr, 4),
            bool(hmdValid),
            _f64(bodyRots9, st.s_br, 36),
            _f64(bodyAccs9, st.s_ba, 27),
            _f64(bodyAgesMs9, st.s_bag, 9),
            bv_a,
            bool(is6T),
            st.s_opt,
            st.s_acc_t,
            st.s_max_age,
            use_ps,
            ps_st.f64 if ps_st is not None else st.gf,
            ps_st.u8 if ps_st is not None else st.u8,
        )
        if ran:
            self._maybe_persist(now_s)

    def apply_background_mount_estimate(self, bgRes: Optional[Any], dtS: float, gateOnActiveMotion: bool = False) -> bool:
        if bgRes is None:
            return bool(
                om_apply_bgref_njit(
                    self.state, float(dtS), bool(gateOnActiveMotion), False, -1, self._s_bg[0], self._s_bg[1]
                )
            )
        return bool(
            om_apply_bgref_njit(
                self.state,
                float(dtS),
                bool(gateOnActiveMotion),
                bool(bgRes.valid),
                int(bgRes.mountEpoch),
                _f64(bgRes.mountFisher, self._s_bg[0], NUM_SLOTS),
                _f64(bgRes.mBgDeg, self._s_bg[1], NUM_SLOTS),
            )
        )

    def get_mount_quat(self, slot: int) -> Quaternion:
        w, y = _slot_wy_njit(self.state, int(slot))
        return Quaternion(w, 0.0, y, 0.0) if (w != 1.0 or y != 0.0) else Quaternion.IDENTITY

    def copy_mount_sin_cos7(self, outW7: Any, outY7: Any) -> int:
        if (
            isinstance(outW7, np.ndarray)
            and outW7.dtype == np.float64
            and outW7.flags.c_contiguous
            and isinstance(outY7, np.ndarray)
            and outY7.dtype == np.float64
            and outY7.flags.c_contiguous
        ):
            return int(om_copy_mount_sin_cos7_njit(self.state, outW7, outY7))
        mask = int(om_copy_mount_sin_cos7_njit(self.state, self._s_w7, self._s_y7))
        for s in range(NUM_SLOTS):
            outW7[s] = float(self._s_w7[s])
            outY7[s] = float(self._s_y7[s])
        return mask

    def copy_yaw_comp_rad7(self, outRad7: Any) -> int:
        if isinstance(outRad7, np.ndarray) and outRad7.dtype == np.float64 and outRad7.flags.c_contiguous:
            return int(om_copy_yaw_comp_rad7_njit(self.state, outRad7))
        mask = int(om_copy_yaw_comp_rad7_njit(self.state, self._s_y7))
        for s in range(NUM_SLOTS):
            outRad7[s] = float(self._s_y7[s])
        return mask

    def apply_downstream_to_bones(self, skeleton: Any) -> bool:
        pt = skeleton.pos_trackers
        pres_mask = 0
        opt_mask = 0
        for tp in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20):
            tr = pt[tp]
            if tr is not None:
                bit = 1 << tp
                pres_mask |= bit
                if tp <= 10 and tr.is_external_6dof:
                    opt_mask |= bit
        hi, wa = pt[6], pt[5]
        has_sep_w = (hi is not None and hi.send_data) and (wa is not None and wa.send_data)
        return bool(
            om_apply_downstream_njit(
                self.state,
                skeleton.bone_local_rot,
                skeleton.bone_rot_offset,
                bool(skeleton.pause_tracking),
                bool(skeleton.toggles[2]),
                pres_mask,
                opt_mask,
                bool(skeleton.is_tracking_left_arm_from_controller),
                bool(skeleton.is_tracking_right_arm_from_controller),
                has_sep_w,
            )
        )

    def get_y_stand_ema_for_test(self) -> float:
        return float(self.state.gf[OM_GF_Y_STAND])

    def set_offsets_deg_for_test(self, deg7: Sequence[float]) -> None:
        st = self.state
        n = min(NUM_SLOTS, len(deg7))
        r = np.clip(np.asarray(deg7[:n], dtype=np.float64) * DEG_TO_RAD, -MAX_OFFSET_RAD, MAX_OFFSET_RAD)
        st.sf[:n, OM_SF_M_EST] = r
        st.sf[:n, OM_SF_M_ON] = r
        st.sf[:n, OM_SF_M_HAT] = r
        st.sf[:n, OM_SF_CACHE_RAD] = math.nan
        st.sf[:n, OM_SF_YAW_COMP] = 0.0
        st.sf[:n, OM_SF_COMP_CACHE_RAD] = math.nan
        st.sf[:n, OM_SF_COMP_CACHE_W] = 1.0
        st.sf[:n, OM_SF_COMP_CACHE_Y] = 0.0
        st.offsets_deg[:n] = r * RAD_TO_DEG

    def set_bg_active_gate_for_test(
        self, active7: Sequence[bool], pausedPosture: bool = False, lyingProb: float = 0.0, offHead: bool = False
    ) -> None:
        st = self.state
        st.si[:, OM_SI_ACT] = [1 if (k < len(active7) and bool(active7[k])) else 0 for k in range(NUM_SLOTS)]
        st.cf[OM_CF_PAUSED_POSTURE] = int(bool(pausedPosture))
        st.gf[OM_GF_K9_LY] = float(lyingProb)
        st.cf[OM_CF_HMD_OFF_HEAD] = int(bool(offHead))

    @staticmethod
    def hmdYawRadFromMat3(r: Any) -> float:
        arr = r if (isinstance(r, np.ndarray) and r.dtype == np.float64 and r.flags.c_contiguous) else np.ascontiguousarray(r, dtype=np.float64)
        return float(hmd_yaw_rad_from_mat3(arr, 0))

    on_recenter_shift = on_yaw_or_recenter_pause
    on_unpause_tracking = on_yaw_or_recenter_pause
    onYawOrRecenterPause = on_yaw_or_recenter_pause
    onYawReset = on_yaw_reset
    onRecenterShift = on_yaw_or_recenter_pause
    onUnpauseTracking = on_yaw_or_recenter_pause
    getYawCompRad = get_yaw_comp_rad
    copyYawCompRad7 = copy_yaw_comp_rad7
    reset = on_full_reset
    onFullReset = on_full_reset
    onMountingReset = on_mounting_reset
    setPausedForTrackingState = set_paused_for_tracking
    ingest_pre_heading_coupled = ingest_pre_heading
    ingestPreHeading = ingest_pre_heading
    ingestPreHeadingCoupled = ingest_pre_heading
    copyOffsetsDeg = copy_offsets_deg
    maxOffsetDeg = max_offset_deg
    getAppliedMountOffsetDeg = get_applied_mount_offset_deg
    getOnlineMountOffsetDeg = get_online_mount_offset_deg
    getSnapshot = get_snapshot
    setPersistCallback = set_persist_callback
    loadSavedOffsetsDeg = load_saved_offsets_deg
    loadSavedMountingOffsetsDeg = load_saved_offsets_deg
    syncCouplingFromModules = sync_coupling
    ingestFromSkeleton = ingest
    clearBackgroundState = clear_background_state
    applyBackgroundMountEstimate = apply_background_mount_estimate
    getMountQuat = get_mount_quat
    copyMountSinCos7 = copy_mount_sin_cos7
    applyDownstreamToBones = apply_downstream_to_bones
    getYStandEmaForTest = get_y_stand_ema_for_test
    setOffsetsDegForTest = set_offsets_deg_for_test
    setBgActiveGateForTest = set_bg_active_gate_for_test


__all__ = [
    "NUM_SLOTS",
    "MAX_OFFSET_DEG",
    "MAX_OFFSET_RAD",
    "OM_SF_M_EST",
    "OM_SF_VAR",
    "OM_SF_M_ON",
    "OM_SF_M_HAT",
    "OM_SF_EV_S",
    "OM_SF_SLIP_ACC",
    "OM_SF_SLIP_DIR",
    "OM_SF_POKE_CD",
    "OM_SF_MAX_AGE",
    "OM_SF_LAST_PERS",
    "OM_SF_CACHE_RAD",
    "OM_SF_CACHE_W",
    "OM_SF_CACHE_Y",
    "OM_SF_YAW_COMP",
    "OM_SF_COMP_CACHE_RAD",
    "OM_SF_COMP_CACHE_W",
    "OM_SF_COMP_CACHE_Y",
    "OM_SI_ACT",
    "OM_SI_BG_APP",
    "OM_SI_SLIP",
    "OM_SI_OPT",
    "OM_SI_ACC_T",
    "OM_GF_ACC_S",
    "OM_GF_ACT_ST_S",
    "OM_GF_LAST_ST",
    "OM_GF_Y_STAND",
    "OM_GF_EXP_H",
    "OM_GF_ANC_T",
    "OM_GF_ANC_X",
    "OM_GF_ANC_Y",
    "OM_GF_ANC_Z",
    "OM_GF_LAST_MV",
    "OM_GF_YS_DW",
    "OM_GF_YS_FR",
    "OM_GF_YS_SUM",
    "OM_GF_LAST_UP",
    "OM_GF_RST_CD",
    "OM_GF_T_DT",
    "OM_GF_AC_EMA",
    "OM_GF_W_TW_S",
    "OM_GF_W_S0",
    "OM_GF_K9_LY",
    "OM_GF_PERS_T",
    "OM_GI_MOUNT_EPOCH",
    "OM_GI_HAS_BG",
    "OM_GI_HAS_ST",
    "OM_GI_HAS_STAND_Y",
    "OM_GI_STAND_INIT",
    "OM_GI_HAS_ANC",
    "OM_GI_YS_CNT",
    "OM_GI_HAS_PREV_RI",
    "OM_GI_HAS_SVF_ACC",
    "OM_GI_HAS_SVF_HMD",
    "OM_GI_LAG_PTR",
    "OM_GI_LAG_CNT",
    "OM_GI_WA_PTR",
    "OM_GI_WA_CNT",
    "OM_GI_WTW_PTR",
    "OM_GI_WTW_CNT",
    "OM_GI_WB_PTR",
    "OM_GI_WB_CNT",
    "OM_CF_AH_ON",
    "OM_CF_CAL_LOCK",
    "OM_CF_SVF_OK",
    "OM_CF_PAUSED_POSTURE",
    "OM_CF_SIDEWAYS_GAZE",
    "OM_CF_HMD_OFF_HEAD",
    "OM_CF_K9_ON",
    "OM_CF_OTPE_ON",
    "OM_U8_ENABLED",
    "OM_U8_BG_FUSION_EN",
    "OmState",
    "make_om_state",
    "om_sync_coupling_njit",
    "om_ingest_njit",
    "om_apply_bgref_njit",
    "om_copy_mount_sin_cos7_njit",
    "om_copy_yaw_comp_rad7_njit",
    "om_apply_downstream_njit",
    "om_clear_buffers_njit",
    "om_pause_njit",
    "om_reset_full_njit",
    "om_reset_yaw_njit",
    "om_reset_mounting_njit",
    "om_clear_background_njit",
    "om_load_saved_offsets_njit",
    "OnlineMountingEstimator",
    "OnlineMountingSnapshot",
    "get_om_cfunc_addr",
]


# ---------------------------------------------------------------------------
# Lazy @cfunc(cache=True) C-ABI seam (zero eager compile at import time)
# ---------------------------------------------------------------------------

import threading as _seam_threading
from numba import carray as _seam_carray
from shark_py.shark.seam_abi import (
    OM_OP_APPLY_BGREF as _OM_OP_APPLY_BGREF,
    OM_OP_APPLY_DOWNSTREAM as _OM_OP_APPLY_DOWN,
    OM_OP_COPY_SC7 as _OM_OP_COPY_SC7,
    OM_OP_PAUSE as _OM_OP_PAUSE,
    OM_OP_SYNC_AND_INGEST as _OM_OP_SYNC_INGEST,
    OM_PTR_AHR_ONLINE as _OM_P_AHR_ONLINE,
    OM_PTR_AHR_SVF_NI as _OM_P_AHR_SVF_NI,
    OM_PTR_AHR_SVF_OBS as _OM_P_AHR_SVF_OBS,
    OM_PTR_BG_PUB_MOUNT as _OM_P_BG_MOUNT,
    OM_PTR_K9_OM_WY as _OM_P_K9_WY,
    OM_PTR_PS_F64 as _OM_P_PS_F64,
    OM_PTR_PS_U8 as _OM_P_PS_U8,
    OM_PTR_SKEL_LROT as _OM_P_LROT,
    OM_PTR_SKEL_OM_W7 as _OM_P_SK_W7,
    OM_PTR_SKEL_OM_Y7 as _OM_P_SK_Y7,
    OM_PTR_SKEL_ROFF as _OM_P_ROFF,
    SEAM_N_BONES as _OM_N_BONES,
    SIG_SEAM as _OM_SIG_SEAM,
    int_to_voidptr as _seam_i2p,
)


def _om_cfunc_entry(ptrs, iargs, fargs):
    om = OmState(
        _seam_carray(_seam_i2p(ptrs[0]), (7, 17), np.float64),
        _seam_carray(_seam_i2p(ptrs[1]), (7, 5), np.int8),
        _seam_carray(_seam_i2p(ptrs[2]), (22,), np.float64),
        _seam_carray(_seam_i2p(ptrs[3]), (18,), np.int64),
        _seam_carray(_seam_i2p(ptrs[4]), (8,), np.int8),
        _seam_carray(_seam_i2p(ptrs[5]), (7,), np.float64),
        _seam_carray(_seam_i2p(ptrs[6]), (2,), np.uint8),
        _seam_carray(_seam_i2p(ptrs[7]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[8]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[9]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[10]), (9,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[11]), (9,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[12]), (7, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[13]), (7, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[14]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[15]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[16]), (7, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[17]), (4, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[18]), (2, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[19]), (64, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[20]), (160,), np.float64),
        _seam_carray(_seam_i2p(ptrs[21]), (160, 3, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[22]), (160, 3), np.bool_),
        _seam_carray(_seam_i2p(ptrs[23]), (128, 2), np.float64),
        _seam_carray(_seam_i2p(ptrs[24]), (128, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[25]), (128, 3), np.bool_),
        _seam_carray(_seam_i2p(ptrs[26]), (192, 2), np.float64),
        _seam_carray(_seam_i2p(ptrs[27]), (192, 4, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[28]), (192, 2), np.float64),
        _seam_carray(_seam_i2p(ptrs[29]), (192, 4), np.bool_),
        _seam_carray(_seam_i2p(ptrs[30]), (128,), np.float64),
        _seam_carray(_seam_i2p(ptrs[31]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[32]), (4,), np.float64),
        _seam_carray(_seam_i2p(ptrs[33]), (36,), np.float64),
        _seam_carray(_seam_i2p(ptrs[34]), (27,), np.float64),
        _seam_carray(_seam_i2p(ptrs[35]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[36]), (9,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[37]), (7,), np.int8),
        _seam_carray(_seam_i2p(ptrs[38]), (7,), np.int8),
        _seam_carray(_seam_i2p(ptrs[39]), (7,), np.float64),
        _seam_carray(_seam_i2p(ptrs[40]), (3, 7), np.float64),
        _seam_carray(_seam_i2p(ptrs[41]), (2, 7), np.bool_),
        _seam_carray(_seam_i2p(ptrs[42]), (2, 7, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[43]), (9, 7), np.float64),
        _seam_carray(_seam_i2p(ptrs[44]), (7,), np.bool_),
    )
    op = iargs[0]
    if op == _OM_OP_SYNC_INGEST:
        bm = iargs[1]
        online_deg = _seam_carray(_seam_i2p(ptrs[_OM_P_AHR_ONLINE]), (9,), np.float64)
        svf_obs = _seam_carray(_seam_i2p(ptrs[_OM_P_AHR_SVF_OBS]), (9,), np.float64)
        svf_ni = _seam_carray(_seam_i2p(ptrs[_OM_P_AHR_SVF_NI]), (9,), np.float64)
        om_sync_coupling_njit(
            om, fargs[0],
            (bm & 1) != 0, (bm & 2) != 0, (bm & 4) != 0, (bm & 8) != 0, (bm & 16) != 0, (bm & 32) != 0,
            online_deg, svf_obs, svf_ni,
            (bm & 64) != 0, fargs[1], om.k9_dist, (bm & 128) != 0, om.str_ed,
        )
        ps_f64 = _seam_carray(_seam_i2p(ptrs[_OM_P_PS_F64]), (16,), np.float64)
        ps_u8 = _seam_carray(_seam_i2p(ptrs[_OM_P_PS_U8]), (12,), np.uint8)
        _om_ingest_core_njit(
            om, fargs[2], om.s_hp, om.s_hr, (bm & 256) != 0,
            om.s_br, om.s_ba, om.s_bag, om.s_bv, (bm & 512) != 0,
            om.s_opt, om.s_acc_t, om.s_max_age,
            (bm & 1024) != 0, ps_f64, ps_u8,
        )
        return 0
    if op == _OM_OP_APPLY_BGREF:
        bm = iargs[1]
        pub_m = _seam_carray(_seam_i2p(ptrs[_OM_P_BG_MOUNT]), (2, 7), np.float64)
        om_apply_bgref_njit(om, fargs[0], (bm & 1) != 0, (bm & 2) != 0, iargs[2], pub_m[1], pub_m[0])
        return 0
    if op == _OM_OP_APPLY_DOWN:
        bm = iargs[1]
        lrot = _seam_carray(_seam_i2p(ptrs[_OM_P_LROT]), (_OM_N_BONES, 4), np.float64)
        roff = _seam_carray(_seam_i2p(ptrs[_OM_P_ROFF]), (_OM_N_BONES, 4), np.float64)
        has_sep_w = ((bm & 16) != 0) if ((bm & 32) != 0) else (((iargs[2] & (1 << 5)) != 0) and ((iargs[2] & (1 << 6)) != 0))
        ok = om_apply_downstream_njit(
            om, lrot, roff, (bm & 1) != 0, (bm & 2) != 0, iargs[2], iargs[3], (bm & 4) != 0, (bm & 8) != 0, has_sep_w,
        )
        return 1 if ok else 0
    if op == _OM_OP_PAUSE:
        om_pause_njit(om)
        return 0
    if op == _OM_OP_COPY_SC7:
        if iargs[1] == 0:
            kwy = _seam_carray(_seam_i2p(ptrs[_OM_P_K9_WY]), (2, 7), np.float64)
            return int(om_copy_mount_sin_cos7_njit(om, kwy[0], kwy[1]))
        sw7 = _seam_carray(_seam_i2p(ptrs[_OM_P_SK_W7]), (7,), np.float64)
        sy7 = _seam_carray(_seam_i2p(ptrs[_OM_P_SK_Y7]), (7,), np.float64)
        return int(om_copy_mount_sin_cos7_njit(om, sw7, sy7))
    return -1


_OM_CFUNC = None
_OM_CFUNC_LOCK = _seam_threading.Lock()


def get_om_cfunc_addr() -> int:
    """Lazily compile/load the OnlineMountingEstimator @cfunc seam."""
    global _OM_CFUNC
    from numba.core import config as _nb_config
    if _nb_config.DISABLE_JIT:
        return 0
    cf = _OM_CFUNC
    if cf is None:
        with _OM_CFUNC_LOCK:
            cf = _OM_CFUNC
            if cf is None:
                from numba import cfunc as _nb_cfunc
                cf = _nb_cfunc(_OM_SIG_SEAM, nopython=True, cache=True)(_om_cfunc_entry)
                _OM_CFUNC = cf
    return int(cf.address)
