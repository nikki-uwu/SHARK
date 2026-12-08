"""Causal 0 ms-lag dual-band multi-body SO(3) DOB-KF disturbance filter (SlimeVR @ 0b6adc1a4)."""
from __future__ import annotations

import math
import time
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np
from numba import njit
from numba.extending import register_jitable

from shark_py.shark.ik_math import safe_so3_log_vec
from shark_py.shark.posture_and_standing import compute_p_lying_orient_s
from shark_py.slimevr.bone import set_bone_rot_njit, sync_upper_chest_arms_njit
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import (
    FTZ,
    Quaternion,
    Vector3,
    clamp,
    mat3_to_q_s,
    qfrom_rotvec_s,
    qinterp_r_s,
    qinv_s,
    qmul_s,
    qnorm_s,
    qto_mat3_s,
)
from shark_py.slimevr.tracker import Tracker

NUM_NODES, NUM_KIN_EDGES, NUM_VEL_EDGES, EDGE_HIP_CHEST_DIRECT, NUM_OM_SLOTS = 9, 9, 10, 8, 7
DEFAULT_POSE_DISAGREEMENT_GUARD_ENABLED, DENORMAL_FLUSH_THRESH = False, FTZ
DEG_TO_RAD, RAD_TO_DEG = math.pi / 180.0, 180.0 / math.pi
GAP_RESET_S, MAX_PACKET_AGE_MS, MUTE_S, WARMUP_S, C_ISO = 0.15, 20.0, 0.065, 0.360, 0.14
W0_OSC, ZETA_OSC = 2.0 * math.pi * 6.2, 0.38
ALP_OSC, WD_OSC, W0_OSC2 = ZETA_OSC * W0_OSC, W0_OSC * math.sqrt(1.0 - ZETA_OSC * ZETA_OSC), W0_OSC * W0_OSC
Q_TRUE, P1_MIN, P1_MAX, P2_MAX, K_TRUE_MIN, Q_OSC0, Q_HOLD0, R_EPS = 1.60, 0.015, 0.45, 8.0, 0.025, 24.0, 18.0, 1e-5
ALPHA_R, RHO_MAX, TAU_ATT, TAU_REL_OSC, TAU_REL_HOLD, TAU_HOLD_UP = 26.0, 4.20, 0.008, 0.160, 0.280, 2.40
OMEGA_REC, SIGMA_ST, NU_ST, INV_SIG2 = 85.0 * DEG_TO_RAD, 0.045, 3.0, 1.0 / (0.045 * 0.045)
DEADZONE = np.array(
    (
        (0.115, 0.115, 0.115, 0.115, 0.115, 0.175, 0.175, 0.185, 0.185),
        (0.130, 0.115, 0.115, 0.100, 0.100, 0.145, 0.145, 0.170, 0.170),
        (1.050, 1.050, 1.150, 1.050, 1.050, 1.250, 1.250, 1.600, 1.600),
    ),
    dtype=np.float64,
)
EDGE_P = np.array((0, 1, 0, 0, 3, 4, 2, 2, 0), dtype=np.int32)
EDGE_C = np.array((1, 2, 3, 4, 5, 6, 7, 8, 2), dtype=np.int32)
EDGE_SCALE = np.array((1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.75, 1.75, 1.0), dtype=np.float64)
EDGE_W_DIFF = np.array((8.0, 8.0, 0.40, 0.40, 0.04, 0.04, 0.03, 0.03, 6.5), dtype=np.float64)
LAM_PRIOR = np.array((0.25, 0.25, 0.25, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20), dtype=np.float64)
TREE_TOPO_9T = np.array((0, 1, 2, 7, 8, 3, 5, 4, 6), dtype=np.int32)
TREE_PAR_9T = np.array((-1, 0, 1, 0, 0, 3, 4, 2, 2), dtype=np.int32)
TREE_EDGE_9T = np.array((-1, 0, 1, 2, 3, 4, 5, 6, 7), dtype=np.int32)
TREE_TOPO_6T = np.array((0, 2, 7, 8, 3, 5, 4, 6), dtype=np.int32)
TREE_PAR_6T = np.array((-1, -1, 0, 0, 0, 3, 4, 2, 2), dtype=np.int32)
TREE_EDGE_6T = np.array((-1, -1, 8, 2, 3, 4, 5, 6, 7), dtype=np.int32)
DEF_PROPS_12 = np.array(
    (0.14266, 0.07949, 0.19991, 0.19991, 0.18464, 0.041122817, 0.26, 0.35, 0.10, 0.41781, 0.50828, 0.31701),
    dtype=np.float64,
)
_C2_OFF = np.array((0, 27, 108, 111, 138, 219, 222), dtype=np.int32)
_C2_N = np.array((27, 81, 3, 27, 81, 3, 27), dtype=np.int32)
_C2_FC = np.array((14.0, 14.0, 14.0, 8.0, 8.0, 8.0, 2.2), dtype=np.float64)
_C2_WN = 2.0 * math.pi * _C2_FC
_C2_BOOT = np.array((0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.06), dtype=np.float64)
_C2_ZERO = np.array((1, 0, 0, 1, 0, 0, 0), dtype=np.int8)
_S4_OFF = np.array((0, 27, 108), dtype=np.int32)
_S4_N = np.array((27, 81, 3), dtype=np.int32)
_S4_WN = 2.0 * math.pi * np.array((3.0, 3.0, 3.0), dtype=np.float64)
_S4_BOOT = np.array((0.05, 0.05, 0.05), dtype=np.float64)
_S4_ZERO = np.array((1, 0, 0), dtype=np.int8)
_LP_OFF = np.array((0, 81, 84, 165, 168, 195, 204, 231, 232, 241), dtype=np.int32)
_LP_N = np.array((81, 3, 81, 3, 27, 9, 27, 1, 9, 1), dtype=np.int32)
_LP_TAU = np.array((0.060, 0.060, 0.300, 0.300, 0.035, 0.140, 0.140, 0.20, 0.08, 0.08), dtype=np.float64)
_LP_BOOT = np.array((0.14, 0.14, 0.14, 0.14, 0.06, 0.06, 0.06, 0.05, 0.05, 0.05), dtype=np.float64)
_LI_OFF = np.array((0, 27), dtype=np.int32)
_LI_N = np.array((27, 27), dtype=np.int32)
_LI_TAU = np.array((0.060, 0.300), dtype=np.float64)
_LI_BOOT = np.array((0.14, 0.14), dtype=np.float64)
_SM_CAP, _SM_MASK = 512, 511

# Named props12 & filter-bank channel offsets (exact mirror of _C2_OFF / _S4_OFF / _LP_OFF)
_P12_HEAD_SHIFT = 0
_P12_NECK_LEN = 1
_P12_UPPER_CHEST = 2
_P12_CHEST = 3
_P12_WAIST = 4
_P12_HIP = 5
_P12_HIPS_WIDTH = 6
_P12_SHOULDERS_WIDTH = 7
_P12_UPPER_LEG = 9
_P12_LOWER_LEG = 10
_P12_UPPER_ARM = 11

_C2_FAST_R_OFF = 27
_C2_OMLF_OFF = 222
_S4_R_OFF = 27
_S4_CHEST_R_OFF = 45
_S4_PC7_OFF = 108
_LP_OM14_OFF = 168
_LP_ARC14_OFF = 195
_LP_NET14_OFF = 204
_LP_PLIE_OFF = 231
_LP_ACC_OFF = 232
_LP_VYT_OFF = 241
_SM_SVF_ACC_BASE = 40
_SM_SVF_HMD_CH = 49
_SM_HOLD = np.array(([0.140] * 20) + ([0.300] * 20) + ([0.140] * 10), dtype=np.float64)
_PK_TAU = np.array((0.35, 1.20), dtype=np.float64)
_EYE9 = np.tile(np.array((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), dtype=np.float64), 9)

# Array row indices
R_CUR, R_PREV, R_TRUE, R_EST = 0, 1, 2, 3
Q_MEAS, Q_EST, Q_DISP = 0, 1, 2
D_OM, D_PH, D_PO, D_VO, D_PLP, D_P11, D_P12, D_P22, D_RO, D_RH, D_WST, D_UA = range(12)
N_BAD, N_SF, N_SM, N_SA, N_CM, N_DF, N_DM, N_DA, N_PJ, N_OSC, N_TAP_SUPPRESS = range(11)
B_FRESH, B_OPT, B_UNTR, B_DISP, B_MUTE, B_DZ, B_QACT, B_DAMP = range(8)

# Scalar bank indices for K9State.f64 (8,), K9State.i64 (4,), K9State.u8 (14,)
K9_F_CLK, K9_F_LRST, K9_F_PPHY, K9_F_PLIE, K9_F_TLIE, K9_F_MINW, K9_F_DT_NOM, K9_F_IMU_DT = range(8)
K9_F_COUNT = 8

K9_I_LAST_NS, K9_I_LAST_RC, K9_I_DAMPED_COUNT, K9_I_DAMPED_SLOT = range(4)
K9_I_COUNT = 4

(
    K9_U_ENABLED,
    K9_U_PAUSED_CAL,
    K9_U_PAUSED_TRK,
    K9_U_ACTIVE,
    K9_U_INIT,
    K9_U_PENDING_RC,
    K9_U_HAS_RC,
    K9_U_LAST_SW,
    K9_U_SW,
    K9_U_HAS_LA,
    K9_U_HAS_RA,
    K9_U_HMD_FRESH,
    K9_U_INC_INIT,
    K9_U_INC_SW,
) = range(14)
K9_U_COUNT = 14

# Input slot_flags (7, 9) bool_ row indices for k9_step_njit
(
    K9_SF_PRESENT,
    K9_SF_SEND,
    K9_SF_OPT,
    K9_SF_EXT6,
    K9_SF_NEED_RST,
    K9_SF_ACC_TRUST,
    K9_SF_HAS_DISP,
) = range(7)
K9_SF_COUNT = 7


class K9State(NamedTuple):
    """Pre-allocated C-contiguous SoA state for HighDisturbanceTrackerFilter (zero Python objects)."""
    props12: np.ndarray     # (12,) float64
    ue: np.ndarray          # (9, 6) float64
    hmd_v: np.ndarray       # (3, 9) float64
    icnt: np.ndarray        # (9,) int32
    ien: np.ndarray         # (9, 4, 2) int32
    iu: np.ndarray          # (9, 4, 3) float64
    caw: np.ndarray         # (27,) float64
    rmat: np.ndarray        # (4, 81) float64
    qbuf: np.ndarray        # (3, 9, 4) float64
    eff_q: np.ndarray       # (9, 4) float64 canonical [w, x, y, z]
    weights: np.ndarray     # (9,) float64
    age2: np.ndarray        # (2, 9) float64
    c2_f: np.ndarray        # (6, 249) float64
    c2_m: np.ndarray        # (7, 4) float64
    s4_f: np.ndarray        # (8, 111) float64
    s4_m: np.ndarray        # (3, 4) float64
    lp_f: np.ndarray        # (2, 242) float64
    lp_t0: np.ndarray       # (10,) float64
    li_f: np.ndarray        # (2, 54) float64
    li_t0: np.ndarray       # (2,) float64
    sm_t: np.ndarray        # (50, 512) float64
    sm_v: np.ndarray        # (50, 512) float64
    sm_idx: np.ndarray      # (50, 3) int32
    sm_out: np.ndarray      # (50,) float64
    pk_cur: np.ndarray      # (2, 9) float64
    dob_v: np.ndarray       # (12, 27) float64
    ns: np.ndarray          # (11, 9) float64
    nb: np.ndarray          # (8, 9) bool_
    oke: np.ndarray         # (10,) bool_
    pvc7: np.ndarray        # (2, 3) float64
    f64: np.ndarray         # (6,) float64
    i64: np.ndarray         # (4,) int64
    u8: np.ndarray          # (14,) uint8
    in_q: np.ndarray        # (2, 9, 4) float64 staging scratch [0=phys/qin, 1=adj]
    in_acc: np.ndarray      # (27,) float64 staging scratch
    in_f9: np.ndarray       # (3, 9) float64 staging scratch [0=soft_age/agin, 1=hard_age, 2=ah_yaw]
    in_flags: np.ndarray    # (7, 9) bool_ staging scratch [0=present/fin, ...]
    in_last_ns: np.ndarray  # (9,) int64 staging scratch
    in_est_u: np.ndarray    # (9, 6) float64 staging scratch
    in_head: np.ndarray     # (11,) float64 staging scratch [0:3=pos, 3:7=hrot, 7:11=nrot]
    om_wy: np.ndarray       # (2, 7) float64 staging scratch [0=om_w7, 1=om_y7]
    work1: np.ndarray  # tick scratch rows: pb, vb1
    work3: np.ndarray  # tick scratch rows: v3a, v3b, vc7
    work5: np.ndarray  # tick scratch rows: wv, ww
    work9: np.ndarray  # tick scratch rows: m3a, m3b, m3c, arc14, abuf, pjr, svfr, sn, wsum, ewe, tlam, sb9
    work10: np.ndarray  # tick scratch rows: dm_f, et_f, sh_f, dm_m, et_m, sh_m, et_a
    work27: np.ndarray  # tick scratch rows: om14, am, qon, qhn, pop, vop, php, p11m, p12m, p22m, ktr, sb, sz, sx, z27
    work30: np.ndarray  # tick scratch rows: rm_f, rm_m
    work81: np.ndarray  # tick scratch rows: rtp, rtg, sa, sm, dr


# --- Low-level @njit(nogil=True, cache=True) Math & Filter-Bank Kernels ---
@njit(nogil=True, cache=True)
def flush_denormal(v: float) -> float:
    return 0.0 if abs(v) < DENORMAL_FLUSH_THRESH else v


@njit(nogil=True, cache=True)
def _ss(u: float) -> float:
    return 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u * u * (3.0 - 2.0 * u))


@njit(nogil=True, cache=True)
def _hnn(a: float, b: float) -> float:
    return b if a <= 0.0 else (a if b <= 0.0 else math.sqrt(a * a + b * b))


@njit(nogil=True, cache=True)
def _n3(a: np.ndarray, o: int) -> float:
    return math.sqrt(a[o] * a[o] + a[o + 1] * a[o + 1] + a[o + 2] * a[o + 2])


@njit(nogil=True, cache=True)
def _exp_m3(vx: float, vy: float, vz: float, out: np.ndarray) -> None:
    w, x, y, z = qfrom_rotvec_s(vx, vy, vz)
    qto_mat3_s(w, x, y, z, out, 0)


@njit(nogil=True, cache=True)
def _mm3_impl(a: np.ndarray, ao: int, b: np.ndarray, bo: int, out: np.ndarray, oo: int, mode: int) -> None:
    for r in range(3):
        ro = oo + r * 3
        a0, a1, a2 = (
            (a[ao + r], a[ao + 3 + r], a[ao + 6 + r])
            if mode == 2
            else (a[ao + r * 3], a[ao + r * 3 + 1], a[ao + r * 3 + 2])
        )
        if mode == 1:
            out[ro] = a0 * b[bo] + a1 * b[bo + 1] + a2 * b[bo + 2]
            out[ro + 1] = a0 * b[bo + 3] + a1 * b[bo + 4] + a2 * b[bo + 5]
            out[ro + 2] = a0 * b[bo + 6] + a1 * b[bo + 7] + a2 * b[bo + 8]
        else:
            out[ro] = a0 * b[bo] + a1 * b[bo + 3] + a2 * b[bo + 6]
            out[ro + 1] = a0 * b[bo + 1] + a1 * b[bo + 4] + a2 * b[bo + 7]
            out[ro + 2] = a0 * b[bo + 2] + a1 * b[bo + 5] + a2 * b[bo + 8]


@register_jitable
def _mm3(a: np.ndarray, ao: int, b: np.ndarray, bo: int, out: np.ndarray, oo: int, mode: int) -> None:
    _mm3_impl(a, int(ao), b, int(bo), out, int(oo), int(mode))


@njit(nogil=True, cache=True)
def _rot_diag(r: np.ndarray, ro: int, g0: float, g1: float, g2: float, out: np.ndarray) -> None:
    r00, r01, r02 = r[ro], r[ro + 1], r[ro + 2]
    r10, r11, r12 = r[ro + 3], r[ro + 4], r[ro + 5]
    r20, r21, r22 = r[ro + 6], r[ro + 7], r[ro + 8]
    m01 = g0 * r00 * r10 + g1 * r01 * r11 + g2 * r02 * r12
    m02 = g0 * r00 * r20 + g1 * r01 * r21 + g2 * r02 * r22
    m12 = g0 * r10 * r20 + g1 * r11 * r21 + g2 * r12 * r22
    out[0] = g0 * r00 * r00 + g1 * r01 * r01 + g2 * r02 * r02
    out[1], out[2], out[3] = m01, m02, m01
    out[4] = g0 * r10 * r10 + g1 * r11 * r11 + g2 * r12 * r12
    out[5], out[6], out[7] = m12, m02, m12
    out[8] = g0 * r20 * r20 + g1 * r21 * r21 + g2 * r22 * r22


@njit(nogil=True, cache=True)
def _store_ortho_q(k: int, m3b: np.ndarray, rmat: np.ndarray, qbuf: np.ndarray) -> None:
    mo = k * 9
    qw, qx, qy, qz = mat3_to_q_s(m3b, 0)
    qto_mat3_s(qw, qx, qy, qz, rmat[R_TRUE], mo)
    rmat[R_EST, mo : mo + 9] = rmat[R_TRUE, mo : mo + 9]
    if qw * qbuf[Q_MEAS, k, 0] + qx * qbuf[Q_MEAS, k, 1] + qy * qbuf[Q_MEAS, k, 2] + qz * qbuf[Q_MEAS, k, 3] < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    qbuf[Q_EST, k, 0], qbuf[Q_EST, k, 1], qbuf[Q_EST, k, 2], qbuf[Q_EST, k, 3] = qw, qx, qy, qz


@njit(nogil=True, cache=True)
def _eff_q_wxyz(k: int, qbuf: np.ndarray, has_disp: np.ndarray):
    ew, ex, ey, ez = qbuf[Q_EST, k, 0], qbuf[Q_EST, k, 1], qbuf[Q_EST, k, 2], qbuf[Q_EST, k, 3]
    en2 = ew * ew + ex * ex + ey * ey + ez * ez
    if en2 > 1e-24:
        inv_e = 1.0 / math.sqrt(en2)
        ew, ex, ey, ez = ew * inv_e, ex * inv_e, ey * inv_e, ez * inv_e
    else:
        ew, ex, ey, ez = 1.0, 0.0, 0.0, 0.0
    if not has_disp[k]:
        return ew, ex, ey, ez
    dw, dx, dy, dz = qmul_s(ew, ex, ey, ez, qbuf[Q_MEAS, k, 0], -qbuf[Q_MEAS, k, 1], -qbuf[Q_MEAS, k, 2], -qbuf[Q_MEAS, k, 3])
    fw, fx, fy, fz = qbuf[Q_DISP, k, 0], qbuf[Q_DISP, k, 1], qbuf[Q_DISP, k, 2], qbuf[Q_DISP, k, 3]
    ow, ox, oy, oz = qmul_s(dw, dx, dy, dz, fw, fx, fy, fz)
    on2 = ow * ow + ox * ox + oy * oy + oz * oz
    if on2 > 1e-24:
        inv = (-1.0 if ow * fw + ox * fx + oy * fy + oz * fz < 0.0 else 1.0) / math.sqrt(on2)
        return ow * inv, ox * inv, oy * inv, oz * inv
    s = -1.0 if ew * fw + ex * fx + ey * fy + ez * fz < 0.0 else 1.0
    return ew * s, ex * s, ey * s, ez * s


@njit(nogil=True, cache=True)
def _sync_eff_q_njit(qbuf: np.ndarray, has_disp: np.ndarray, eff_q: np.ndarray) -> None:
    for k in range(9):
        w, x, y, z = _eff_q_wxyz(k, qbuf, has_disp)
        eff_q[k, 0], eff_q[k, 1], eff_q[k, 2], eff_q[k, 3] = w, x, y, z


# --- Span-Boot Filter Banks ---
@njit(nogil=True, cache=True)
def _cs_reset(is_s4: bool, bi: int, x: np.ndarray, xo: int, t_s: float, f: np.ndarray, m: np.ndarray) -> None:
    o, n, zm = (_S4_OFF[bi], _S4_N[bi], _S4_ZERO[bi]) if is_s4 else (_C2_OFF[bi], _C2_N[bi], _C2_ZERO[bi])
    for c in range(n):
        v = x[xo + c]
        i = o + c
        y0 = 0.0 if zm != 0 else v
        f[0, i] = f[1, i] = v
        f[3, i] = y0
        f[4, i] = 0.0
        f[5, i] = y0 if is_s4 else 0.0
        if is_s4:
            f[6, i] = f[7, i] = 0.0
    m[bi, 0] = m[bi, 1] = t_s
    m[bi, 2] = 0.0
    m[bi, 3] = 1.0


@njit(nogil=True, cache=True)
def k9_effective_crit2_fc_hz(fc_hz: float, dt_eff_s: float) -> float:
    if dt_eff_s > 0.0 and fc_hz * dt_eff_s > 0.22:
        v = 0.22 / dt_eff_s
        return 4.0 if v < 4.0 else v
    return fc_hz


@njit(nogil=True, cache=True)
def _cs_step(
    is_s4: bool,
    bi: int,
    x: np.ndarray,
    xo: int,
    t_s: float,
    dt_s: float,
    f: np.ndarray,
    m: np.ndarray,
    dt_eff_s: float = 0.0,
) -> None:
    o, n, wn, boot, zm = (
        (_S4_OFF[bi], _S4_N[bi], _S4_WN[bi], _S4_BOOT[bi], _S4_ZERO[bi])
        if is_s4
        else (_C2_OFF[bi], _C2_N[bi], _C2_WN[bi], _C2_BOOT[bi], _C2_ZERO[bi])
    )
    if (not is_s4) and bi < 6 and dt_eff_s > 0.0 and _C2_FC[bi] * dt_eff_s > 0.22:
        fc_eff = 0.22 / dt_eff_s
        if fc_eff < 4.0:
            fc_eff = 4.0
        wn = 2.0 * math.pi * fc_eff
    ds = t_s - m[bi, 0]
    if m[bi, 3] > 0.5:
        if m[bi, 2] < 0.5 and ds >= 0.5 * boot:
            for c in range(n):
                f[2, o + c] = x[xo + c]
            m[bi, 1], m[bi, 2] = t_s, 1.0
        if ds >= boot and m[bi, 2] > 0.5:
            if zm != 0:
                for c in range(n):
                    i = o + c
                    f[3, i] = f[4, i] = 0.0
                    if is_s4:
                        f[5, i] = f[6, i] = 0.0
            else:
                dt1, dt2 = max(m[bi, 1] - m[bi, 0], 1e-4), max(t_s - m[bi, 1], 1e-4)
                inv1, inv2 = 1.0 / dt1, 1.0 / dt2
                ext, lag = (0.5 * dt2) / max(0.5 * (dt1 + dt2), 1e-4), 2.0 / wn
                for c in range(n):
                    i = o + c
                    xc, xm = x[xo + c], f[2, i]
                    vm1, vm2 = (xm - f[1, i]) * inv1, (xc - xm) * inv2
                    ve = vm2 + (vm2 - vm1) * ext
                    f[3, i], f[4, i] = xc - lag * ve, ve
                    if is_s4:
                        f[5, i], f[6, i] = xc - 2.0 * lag * ve, ve
            ar = 7 if is_s4 else 5
            for c in range(n):
                f[ar, o + c], f[0, o + c] = 0.0, x[xo + c]
            m[bi, 3] = 0.0
            return
        if zm != 0:
            for c in range(n):
                f[0, o + c] = x[xo + c]
            return
    dtc = clamp(dt_s, 1e-6, GAP_RESET_S)
    wn2, wdt = wn * wn, wn * dtc
    ex = math.exp(-wdt)
    cee, cev, cve, cvv, twn = ex * (1.0 + wdt), ex * dtc, ex * (-wn2 * dtc), ex * (1.0 - wdt), 2.0 * wn
    for c in range(n):
        i = o + c
        xn = x[xo + c]
        u1 = 0.5 * (f[0, i] + xn)
        f[0, i] = xn
        y1p = f[3, i]
        e1, v1c = y1p - u1, f[4, i]
        y1n, v1n = flush_denormal(u1 + cee * e1 + cev * v1c), flush_denormal(cve * e1 + cvv * v1c)
        f[3, i], f[4, i] = y1n, v1n
        if is_s4:
            u2 = 0.5 * (y1p + y1n)
            e2, v2c = f[5, i] - u2, f[6, i]
            y2n, v2n = flush_denormal(u2 + cee * e2 + cev * v2c), flush_denormal(cve * e2 + cvv * v2c)
            f[5, i], f[6, i], f[7, i] = y2n, v2n, flush_denormal(wn2 * (y1n - y2n) - twn * v2n)
        else:
            f[5, i] = flush_denormal(wn2 * (u1 - y1n) - twn * v1n)


@njit(nogil=True, cache=True)
def _lpli_reset_impl(is_li: bool, bi: int, x: np.ndarray, xo: int, t_s: float, f: np.ndarray, t0: np.ndarray) -> None:
    o, n = (_LI_OFF[bi], _LI_N[bi]) if is_li else (_LP_OFF[bi], _LP_N[bi])
    for c in range(n):
        v = x[xo + c]
        f[0, o + c], f[1, o + c] = v, (0.0 if is_li else v)
    t0[bi] = t_s


@register_jitable
def _lpli_reset(is_li: bool, bi: int, x: np.ndarray, xo: int, t_s: float, f: np.ndarray, t0: np.ndarray) -> None:
    _lpli_reset_impl(bool(is_li), int(bi), x, int(xo), t_s, f, t0)


@njit(nogil=True, cache=True)
def _lpli_step_impl(is_li: bool, bi: int, x: np.ndarray, xo: int, t_s: float, dt_s: float, f: np.ndarray, t0: np.ndarray) -> None:
    o, n, tau, boot = (
        (_LI_OFF[bi], _LI_N[bi], _LI_TAU[bi], _LI_BOOT[bi])
        if is_li
        else (_LP_OFF[bi], _LP_N[bi], _LP_TAU[bi], _LP_BOOT[bi])
    )
    if (t_s - t0[bi]) <= boot:
        for c in range(n):
            v = x[xo + c]
            f[0, o + c], f[1, o + c] = v, (0.0 if is_li else v)
        return
    dtc = clamp(dt_s, 1e-6, GAP_RESET_S)
    dec, gain, al = (
        (math.exp(-dtc / tau), (-math.expm1(-dtc / tau)) * tau, 0.0)
        if is_li
        else (0.0, 0.0, 1.0 - math.exp(-dtc / max(tau, 1e-4)))
    )
    for c in range(n):
        i = o + c
        xn = x[xo + c]
        mid = 0.5 * (f[0, i] + xn)
        f[0, i] = xn
        f[1, i] = flush_denormal((dec * f[1, i] + gain * mid) if is_li else (f[1, i] + al * (mid - f[1, i])))


@register_jitable
def _lpli_step(is_li: bool, bi: int, x: np.ndarray, xo: int, t_s: float, dt_s: float, f: np.ndarray, t0: np.ndarray) -> None:
    _lpli_step_impl(bool(is_li), int(bi), x, int(xo), t_s, dt_s, f, t0)


@njit(nogil=True, cache=True)
def _sm_push(ch: int, t_s: float, v: float, sm_t: np.ndarray, sm_v: np.ndarray, sm_idx: np.ndarray, sm_out: np.ndarray) -> None:
    h, tl, cnt = sm_idx[ch, 0], sm_idx[ch, 1], sm_idx[ch, 2]
    while cnt > 0 and sm_v[ch, (tl - 1) & _SM_MASK] <= v:
        tl = (tl - 1) & _SM_MASK
        cnt -= 1
    if cnt == _SM_CAP:
        h = (h + 1) & _SM_MASK
        cnt -= 1
    sm_t[ch, tl], sm_v[ch, tl], tl, cnt, cut = t_s, v, (tl + 1) & _SM_MASK, cnt + 1, t_s - _SM_HOLD[ch]
    while cnt > 0 and sm_t[ch, h] < cut:
        h = (h + 1) & _SM_MASK
        cnt -= 1
    sm_idx[ch, 0], sm_idx[ch, 1], sm_idx[ch, 2], sm_out[ch] = h, tl, cnt, (sm_v[ch, h] if cnt > 0 else v)


@njit(nogil=True, cache=True)
def _pk_step(bi: int, x: np.ndarray, dt_s: float, pk_cur: np.ndarray) -> None:
    if dt_s >= 0.14:
        pk_cur[bi, :] = x
        return
    dec = math.exp(-clamp(dt_s, 1e-4, 0.15) / max(_PK_TAU[bi], 1e-4))
    for c in range(9):
        v, d = x[c], pk_cur[bi, c] * dec
        pk_cur[bi, c] = flush_denormal(v if v >= d else d)


# --- Frontend, Star-Graph L1 CD, & 3x3 SPD Tree DOB-KF ---
@njit(nogil=True, cache=True)
def _add_inc(k: int, ei: int, nb: int, ux: float, uy: float, uz: float, icnt: np.ndarray, ien: np.ndarray, iu: np.ndarray) -> None:
    idx = icnt[k]
    inv = 1.0 / max(math.sqrt(ux * ux + uy * uy + uz * uz), 0.08)
    ien[k, idx, 0], ien[k, idx, 1] = ei, nb
    iu[k, idx, 0], iu[k, idx, 1], iu[k, idx, 2] = ux * inv, uy * inv, uz * inv
    icnt[k] = idx + 1


@njit(nogil=True, cache=True)
def _rebuild_inc_njit(sep_w: bool, ue: np.ndarray, uct: np.ndarray, icnt: np.ndarray, ien: np.ndarray, iu: np.ndarray) -> None:
    icnt[:] = 0
    for ei in range(9):
        if (not sep_w) and (ei == 0 or ei == 1):
            continue
        p, c = EDGE_P[ei], EDGE_C[ei]
        if p != 2 or (ei != 6 and ei != 7):
            _add_inc(p, ei, c, ue[ei, 0], ue[ei, 1], ue[ei, 2], icnt, ien, iu)
        _add_inc(c, ei, p, -ue[ei, 3], -ue[ei, 4], -ue[ei, 5], icnt, ien, iu)
    _add_inc(2, 9, -1, uct[0], uct[1], uct[2], icnt, ien, iu)


@njit(nogil=True, cache=True)
def _load_levers_njit(k9: K9State, sep_w: bool, has_est: bool, est_u9x6: np.ndarray, est_e8_green: bool) -> None:
    p, ue = k9.props12, k9.ue
    l_ch = p[_P12_UPPER_CHEST] + p[_P12_CHEST]
    wh = 0.5 * p[_P12_HIPS_WIDTH]
    ws = 0.5 * p[_P12_SHOULDERS_WIDTH]
    l_wa = p[_P12_WAIST]
    l_hp = p[_P12_HIP]
    l_ul = p[_P12_UPPER_LEG]
    l_ll = p[_P12_LOWER_LEG]
    l_ua = p[_P12_UPPER_ARM]
    chg = (k9.u8[K9_U_INC_INIT] == 0) or ((k9.u8[K9_U_INC_SW] != 0) != sep_w)
    if has_est:
        for e in range(8):
            diff = False
            for j in range(6):
                if ue[e, j] != est_u9x6[e, j]:
                    ue[e, j] = est_u9x6[e, j]
                    diff = True
            if diff:
                chg = True
        if (not sep_w) or est_e8_green:
            for j in range(6):
                if ue[8, j] != est_u9x6[8, j]:
                    ue[8, j] = est_u9x6[8, j]
                    chg = True
        else:
            v80, v81, v82 = ue[0, 0], ue[0, 1] + 0.5 * l_wa, ue[0, 2]
            v83, v84, v85 = ue[1, 3], ue[1, 4] - 0.5 * l_wa, ue[1, 5]
            if (
                ue[8, 0] != v80
                or ue[8, 1] != v81
                or ue[8, 2] != v82
                or ue[8, 3] != v83
                or ue[8, 4] != v84
                or ue[8, 5] != v85
            ):
                ue[8, 0], ue[8, 1], ue[8, 2] = v80, v81, v82
                ue[8, 3], ue[8, 4], ue[8, 5] = v83, v84, v85
                chg = True
    else:
        ue[0, 0], ue[0, 1], ue[0, 2], ue[0, 3], ue[0, 4], ue[0, 5] = 0.0, 0.5 * l_hp, 0.0, 0.0, -0.5 * l_wa, 0.0
        ue[1, 0], ue[1, 1], ue[1, 2], ue[1, 3], ue[1, 4], ue[1, 5] = 0.0, 0.5 * l_wa, 0.0, 0.0, -0.5 * l_ch, 0.0
        ue[2, 0], ue[2, 1], ue[2, 2], ue[2, 3], ue[2, 4], ue[2, 5] = -wh, -0.5 * l_hp, 0.0, 0.0, 0.5 * l_ul, 0.0
        ue[3, 0], ue[3, 1], ue[3, 2], ue[3, 3], ue[3, 4], ue[3, 5] = wh, -0.5 * l_hp, 0.0, 0.0, 0.5 * l_ul, 0.0
        ue[4, 0], ue[4, 1], ue[4, 2], ue[4, 3], ue[4, 4], ue[4, 5] = 0.0, -0.5 * l_ul, 0.0, 0.0, 0.5 * l_ll, 0.0
        ue[5, 0], ue[5, 1], ue[5, 2], ue[5, 3], ue[5, 4], ue[5, 5] = 0.0, -0.5 * l_ul, 0.0, 0.0, 0.5 * l_ll, 0.0
        ue[6, 0], ue[6, 1], ue[6, 2], ue[6, 3], ue[6, 4], ue[6, 5] = -ws, 0.25 * l_ch, 0.0, 0.0, 0.5 * l_ua, 0.0
        ue[7, 0], ue[7, 1], ue[7, 2], ue[7, 3], ue[7, 4], ue[7, 5] = ws, 0.25 * l_ch, 0.0, 0.0, 0.5 * l_ua, 0.0
        ue[8, 0], ue[8, 1], ue[8, 2] = 0.0, min(0.40, 0.5 * (l_hp + l_wa)), 0.0
        ue[8, 3], ue[8, 4], ue[8, 5] = 0.0, -min(0.40, 0.5 * (l_wa + l_ch)), 0.0
        chg = True
    if sep_w:
        t0, t1, t2 = ue[1, 3], l_ch + ue[1, 4], ue[1, 5]
    else:
        t0 = ue[8, 3]
        t1 = l_ch + ue[8, 4] + max(0.0, min(0.40, 0.5 * (l_wa + l_ch)) - 0.5 * l_ch)
        t2 = ue[8, 5]
    if k9.hmd_v[0, 6] != t0 or k9.hmd_v[0, 7] != t1 or k9.hmd_v[0, 8] != t2:
        k9.hmd_v[0, 6], k9.hmd_v[0, 7], k9.hmd_v[0, 8] = t0, t1, t2
        chg = True
    if chg:
        _rebuild_inc_njit(sep_w, ue, k9.hmd_v[0, 6:9], k9.icnt, k9.ien, k9.iu)
        k9.u8[K9_U_INC_SW] = np.uint8(1 if sep_w else 0)
        k9.u8[K9_U_INC_INIT] = np.uint8(1)


@njit(nogil=True, cache=True)
def _update_mute_njit(t_s: float, lrst: float, sep_w: bool, hmd_fr: bool, age2: np.ndarray, nb: np.ndarray, ns: np.ndarray, oke: np.ndarray) -> None:
    for k in range(9):
        if not ((not nb[B_OPT, k]) and (not nb[B_UNTR, k]) and nb[B_FRESH, k] and -0.5 <= age2[0, k] <= age2[1, k]):
            ns[N_BAD, k] = t_s
    warm = (t_s - lrst) >= WARMUP_S
    for k in range(9):
        nb[B_MUTE, k] = warm and ((t_s - ns[N_BAD, k]) > MUTE_S)
    for ei in range(9):
        if (not sep_w) and (ei == 0 or ei == 1):
            oke[ei] = False
        elif sep_w and ei == 8:
            oke[ei] = nb[B_MUTE, 0] and nb[B_MUTE, 1] and nb[B_MUTE, 2]
        else:
            oke[ei] = nb[B_MUTE, EDGE_P[ei]] and nb[B_MUTE, EDGE_C[ei]]
    oke[9] = nb[B_MUTE, 2] and hmd_fr


@njit(nogil=True, cache=True)
def _raw_lying(rm: np.ndarray, svf_y2: np.ndarray, zero_a: bool) -> float:
    r = (0.0 if zero_a else 0.5 * (_n3(svf_y2, 0) + _n3(svf_y2, 6))) / 4.5
    return compute_p_lying_orient_s(rm[4], rm[22], rm[31], rm[40]) * math.exp(-(r * r))


@njit(nogil=True, cache=True)
def _step_vel_band(
    b: int,
    t_s: float,
    dt_s: float,
    caw: np.ndarray,
    crm: np.ndarray,
    pc7: np.ndarray,
    ue: np.ndarray,
    uct: np.ndarray,
    oke: np.ndarray,
    c2_f: np.ndarray,
    c2_m: np.ndarray,
    lp_f: np.ndarray,
    lp_t0: np.ndarray,
    li_f: np.ndarray,
    li_t0: np.ndarray,
    sm_t: np.ndarray,
    sm_v: np.ndarray,
    sm_idx: np.ndarray,
    sm_out: np.ndarray,
    pvc7: np.ndarray,
    rmom: np.ndarray,
    dmin: np.ndarray,
    eta: np.ndarray,
    sh: np.ndarray,
    dr: np.ndarray,
    vc7: np.ndarray,
    dt_eff_s: float,
) -> None:
    b0, lp0, sm0, vi0 = b * 3, b * 2, b * 20, b * 27
    aw_o, r_o, c7_o, dr_o, vc_o = _C2_OFF[b0], _C2_OFF[b0 + 1], _C2_OFF[b0 + 2], _LP_OFF[lp0], _LP_OFF[lp0 + 1]
    _cs_step(False, b0, caw, 0, t_s, dt_s, c2_f, c2_m, dt_eff_s)
    _lpli_step(True, b, c2_f[3], aw_o, t_s, dt_s, li_f, li_t0)
    _cs_step(False, b0 + 1, crm, 0, t_s, dt_s, c2_f, c2_m, dt_eff_s)
    _lpli_step(False, lp0, c2_f[4], r_o, t_s, dt_s, lp_f, lp_t0)
    np.subtract(c2_f[4, r_o : r_o + 81], lp_f[1, dr_o : dr_o + 81], dr)
    _cs_step(False, b0 + 2, pc7, 0, t_s, dt_s, c2_f, c2_m, dt_eff_s)
    _lpli_step(False, lp0 + 1, c2_f[4], c7_o, t_s, dt_s, lp_f, lp_t0)
    np.subtract(c2_f[4, c7_o : c7_o + 3], lp_f[1, vc_o : vc_o + 3], vc7)
    for k in range(9):
        _sm_push(sm0 + k, t_s, _n3(c2_f[3], aw_o + k * 3), sm_t, sm_v, sm_idx, sm_out)
        _sm_push(sm0 + 9 + k, t_s, _n3(li_f[1], vi0 + k * 3), sm_t, sm_v, sm_idx, sm_out)
    _sm_push(sm0 + 18, t_s, _n3(vc7, 0), sm_t, sm_v, sm_idx, sm_out)
    ac7 = (
        min(
            40.0,
            math.sqrt(
                (c2_f[4, c7_o] - pvc7[b, 0]) ** 2
                + (c2_f[4, c7_o + 1] - pvc7[b, 1]) ** 2
                + (c2_f[4, c7_o + 2] - pvc7[b, 2]) ** 2
            )
            / dt_s,
        )
        if 1e-4 < dt_s < GAP_RESET_S
        else 0.0
    )
    pvc7[b, :] = c2_f[4, c7_o : c7_o + 3]
    _sm_push(sm0 + 19, t_s, ac7, sm_t, sm_v, sm_idx, sm_out)
    vi = li_f[1]
    for ei in range(9):
        p, c = EDGE_P[ei], EDGE_C[ei]
        rpo, rco, vpo, vco, isc = p * 9, c * 9, vi0 + p * 3, vi0 + c * 3, 1.0 / EDGE_SCALE[ei]
        up0, up1, up2, uc0, uc1, uc2 = ue[ei, 0], ue[ei, 1], ue[ei, 2], ue[ei, 3], ue[ei, 4], ue[ei, 5]
        vrpx = dr[rpo] * up0 + dr[rpo + 1] * up1 + dr[rpo + 2] * up2
        vrpy = dr[rpo + 3] * up0 + dr[rpo + 4] * up1 + dr[rpo + 5] * up2
        vrpz = dr[rpo + 6] * up0 + dr[rpo + 7] * up1 + dr[rpo + 8] * up2
        vrcx = dr[rco] * uc0 + dr[rco + 1] * uc1 + dr[rco + 2] * uc2
        vrcy = dr[rco + 3] * uc0 + dr[rco + 4] * uc1 + dr[rco + 5] * uc2
        vrcz = dr[rco + 6] * uc0 + dr[rco + 7] * uc1 + dr[rco + 8] * uc2
        dvx = ((vrpx - vrcx) - (vi[vco] - vi[vpo])) * isc
        dvy = ((vrpy - vrcy) - (vi[vco + 1] - vi[vpo + 1])) * isc
        dvz = ((vrpz - vrcz) - (vi[vco + 2] - vi[vpo + 2])) * isc
        dm = 1.0 + 0.45 * min(sm_out[sm0 + p], sm_out[sm0 + c]) + 3.0 * min(sm_out[sm0 + 9 + p], sm_out[sm0 + 9 + c])
        ro = ei * 3
        rmom[ro], rmom[ro + 1], rmom[ro + 2], dmin[ei] = dvx, dvy, dvz, dm
        eta[ei] = (math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz) / dm) if oke[ei] else 0.0
        np2 = vrpx * vrpx + vrpy * vrpy + vrpz * vrpz + 1e-4
        nc2 = vrcx * vrcx + vrcy * vrcy + vrcz * vrcz + 1e-4
        sh[ei] = np2 / (np2 + nc2)
    dv9x = (vi[vi0 + 6] + dr[18] * uct[0] + dr[19] * uct[1] + dr[20] * uct[2]) - vc7[0]
    dv9y = (vi[vi0 + 7] + dr[21] * uct[0] + dr[22] * uct[1] + dr[23] * uct[2]) - vc7[1]
    dv9z = (vi[vi0 + 8] + dr[24] * uct[0] + dr[25] * uct[1] + dr[26] * uct[2]) - vc7[2]
    dm9 = 1.0 + 0.45 * min(sm_out[sm0 + 2], sm_out[sm0 + 19]) + 3.0 * min(sm_out[sm0 + 11], sm_out[sm0 + 18])
    rmom[27], rmom[28], rmom[29], dmin[9], sh[9] = dv9x, dv9y, dv9z, dm9, 0.0
    eta[9] = (math.sqrt(dv9x * dv9x + dv9y * dv9y + dv9z * dv9z) / dm9) if oke[9] else 0.0


@njit(nogil=True, cache=True)
def _wmed(v: np.ndarray, w: np.ndarray, n: int) -> float:
    for i in range(1, n):
        kv, kw, j = v[i], w[i], i - 1
        while j >= 0 and v[j] > kv:
            v[j + 1], w[j + 1], j = v[j], w[j], j - 1
        v[j + 1], w[j + 1] = kv, kw
    tot = 0.0
    for i in range(n):
        tot += w[i]
    half, cw = 0.5 * tot, 0.0
    for i in range(n):
        cw += w[i]
        if cw >= half:
            return v[i]
    return v[n - 1]


@njit(nogil=True, cache=True)
def _star_cd(er: np.ndarray, sh: np.ndarray, lt: float, sw: bool, ok: np.ndarray, so: np.ndarray, wv: np.ndarray, ww: np.ndarray) -> None:
    so[:] = 0.0
    w0, w1, w2, w3 = (1.0 if ok[0] else 0.01), (1.0 if ok[1] else 0.01), (0.9 if ok[2] else 0.01), (0.9 if ok[3] else 0.01)
    w4, w5 = (1.0 if ok[4] else 0.01), (1.0 if ok[5] else 0.01)
    w8, w9 = ((1.0 if not sw else 0.9) if ok[8] else 0.01), (1.0 if ok[9] else 0.01)
    for _ in range(3):
        if sw:
            wv[0], ww[0], wv[1], ww[1], wv[2], ww[2], wv[3], ww[3] = 0.0, 0.85, max(0.0, er[1] - so[1]), w1, max(0.0, er[8] - so[0]), w8, er[9], w9
            so[2] = _wmed(wv, ww, 4)
            wv[0], ww[0], wv[1], ww[1], wv[2], ww[2] = 0.0, 0.85, max(0.0, er[0] - so[0]), w0, max(0.0, er[1] - so[2]), w1
            so[1] = _wmed(wv, ww, 3)
            wv[0], ww[0], wv[1], ww[1], wv[2], ww[2], wv[3], ww[3], wv[4], ww[4] = 0.0, 0.85, max(0.0, er[0] - so[1]), w0, max(0.0, er[2] - so[3]), w2, max(0.0, er[3] - so[4]), w3, max(0.0, er[8] - so[2]), w8
            so[0] = _wmed(wv, ww, 5)
        else:
            wv[0], ww[0], wv[1], ww[1], wv[2], ww[2] = 0.0, 0.85, max(0.0, er[8] - so[0]), w8, er[9], w9
            so[2] = _wmed(wv, ww, 3)
            so[1] = 0.0
            wv[0], ww[0], wv[1], ww[1], wv[2], ww[2], wv[3], ww[3] = 0.0, 1.05, max(0.0, er[2] - so[3]), w2, max(0.0, er[3] - so[4]), w3, max(0.0, er[8] - so[2]), w8
            so[0] = _wmed(wv, ww, 4)
        wv[0], ww[0], wv[1], ww[1], wv[2], ww[2] = 0.0, 0.85, max(0.0, er[2] - so[0]), w2, max(0.0, er[4] - so[5]), w4
        so[3] = _wmed(wv, ww, 3)
        wv[0], ww[0], wv[1], ww[1], wv[2], ww[2] = 0.0, 0.85, max(0.0, er[3] - so[0]), w3, max(0.0, er[5] - so[6]), w5
        so[4] = _wmed(wv, ww, 3)
        g5 = clamp(1.0 - so[3] / max(er[4], 1e-3), 0.0, 1.0) * (1.0 - sh[4]) if so[3] > lt else 1.0
        g6 = clamp(1.0 - so[4] / max(er[5], 1e-3), 0.0, 1.0) * (1.0 - sh[5]) if so[4] > lt else 1.0
        so[5] = max(0.0, er[4] - so[3]) * clamp(1.3 * (1.0 - sh[4]), 0.15, 1.0) * g5 if ok[4] else 0.0
        so[6] = max(0.0, er[5] - so[4]) * clamp(1.3 * (1.0 - sh[5]), 0.15, 1.0) * g6 if ok[5] else 0.0
    so[7] = max(0.0, er[6] - 0.5 * so[2]) if ok[6] else 0.0
    so[8] = max(0.0, er[7] - 0.5 * so[2]) if ok[7] else 0.0


@njit(nogil=True, cache=True)
def _spd3(sa: np.ndarray, sb: np.ndarray, ov: np.ndarray, sm: np.ndarray, node: int, we: float, do_m: bool) -> None:
    ao, bo = node * 9, node * 3
    i00 = 1.0 / math.sqrt(max(sa[ao], 1e-9))
    l10, l20 = sa[ao + 3] * i00, sa[ao + 6] * i00
    i11 = 1.0 / math.sqrt(max(sa[ao + 4] - l10 * l10, 1e-9))
    l21 = (sa[ao + 7] - l20 * l10) * i11
    i22 = 1.0 / math.sqrt(max(sa[ao + 8] - l20 * l20 - l21 * l21, 1e-9))
    y0 = sb[bo] * i00
    y1 = (sb[bo + 1] - l10 * y0) * i11
    y2 = (sb[bo + 2] - l20 * y0 - l21 * y1) * i22
    z2 = y2 * i22
    z1 = (y1 - l21 * z2) * i11
    ov[bo], ov[bo + 1], ov[bo + 2] = (y0 - l10 * z1 - l20 * z2) * i00, z1, z2
    if do_m:
        for col in range(3):
            yc0 = (we if col == 0 else 0.0) * i00
            yc1 = ((we if col == 1 else 0.0) - l10 * yc0) * i11
            yc2 = ((we if col == 2 else 0.0) - l20 * yc0 - l21 * yc1) * i22
            m2 = yc2 * i22
            m1 = (yc1 - l21 * m2) * i11
            sm[ao + col], sm[ao + 3 + col], sm[ao + 6 + col] = (yc0 - l10 * m1 - l20 * m2) * i00, m1, m2


@njit(nogil=True, cache=True)
def _set_clean(k: int, rmat: np.ndarray, qbuf: np.ndarray, dv: np.ndarray, weights: np.ndarray, nb: np.ndarray, lp_f: np.ndarray, mode: int) -> None:
    mo, o = k * 9, k * 3
    rmat[R_TRUE, mo : mo + 9] = rmat[R_EST, mo : mo + 9] = rmat[R_CUR, mo : mo + 9]
    qbuf[Q_EST, k, :] = qbuf[Q_MEAS, k, :]
    if mode >= 1:
        dv[D_OM, o : o + 3] = lp_f[1, 168 + o : 168 + o + 3]
    if mode == 2:
        dv[D_PH:D_P11, o : o + 3] = 0.0
        nb[B_DZ, k] = True
    elif mode == 0:
        dv[D_PH:D_UA, o : o + 3] = 0.0
        nb[B_DZ, k] = True
    dv[D_P11, o : o + 3], dv[D_P12, o : o + 3], dv[D_P22, o : o + 3], dv[D_WST, o : o + 3] = P1_MIN, 0.0, 0.0, 1.0
    weights[k] = 1.0
    nb[B_DAMP, k] = False


@njit(nogil=True, cache=True)
def _v6t_waist(qbuf: np.ndarray, rmat: np.ndarray, weights: np.ndarray, nb: np.ndarray) -> None:
    qw, qx, qy, qz = qinterp_r_s(
        qbuf[Q_EST, 2, 0], qbuf[Q_EST, 2, 1], qbuf[Q_EST, 2, 2], qbuf[Q_EST, 2, 3],
        qbuf[Q_EST, 0, 0], qbuf[Q_EST, 0, 1], qbuf[Q_EST, 0, 2], qbuf[Q_EST, 0, 3],
        0.30,
    )
    qbuf[Q_EST, 1, 0], qbuf[Q_EST, 1, 1], qbuf[Q_EST, 1, 2], qbuf[Q_EST, 1, 3] = qw, qx, qy, qz
    qto_mat3_s(qw, qx, qy, qz, rmat[R_EST], 9)
    weights[1] = min(weights[2], weights[0])
    nb[B_DAMP, 1] = False


@njit(nogil=True, cache=True)
def _pack_direct_njit(
    qin: np.ndarray,
    awin: np.ndarray,
    fin: np.ndarray,
    agin: np.ndarray,
    sw: bool,
    hla: bool,
    hra: bool,
    finit: bool,
    qbuf: np.ndarray,
    rmat: np.ndarray,
    caw: np.ndarray,
    age2: np.ndarray,
    nb: np.ndarray,
) -> None:
    age2[1, :] = MAX_PACKET_AGE_MS
    nb[B_OPT:B_MUTE, :] = False
    for k in range(9):
        qw, qx, qy, qz = qin[k, 0], qin[k, 1], qin[k, 2], qin[k, 3]
        nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        vq = math.isfinite(qw) and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz) and math.isfinite(nrm) and nrm > 1e-12
        if vq:
            inv = 1.0 / nrm
            qbuf[Q_MEAS, k, 0], qbuf[Q_MEAS, k, 1], qbuf[Q_MEAS, k, 2], qbuf[Q_MEAS, k, 3] = qw * inv, qx * inv, qy * inv, qz * inv
            qto_mat3_s(qw * inv, qx * inv, qy * inv, qz * inv, rmat[R_CUR], k * 9)
        elif not finit:
            qbuf[Q_MEAS, k, 0], qbuf[Q_MEAS, k, 1], qbuf[Q_MEAS, k, 2], qbuf[Q_MEAS, k, 3] = 1.0, 0.0, 0.0, 0.0
            qto_mat3_s(1.0, 0.0, 0.0, 0.0, rmat[R_CUR], k * 9)
        act, ao = (sw if k == 1 else (hla if k == 7 else (hra if k == 8 else True))), k * 3
        a0, a1, a2 = awin[ao], awin[ao + 1], awin[ao + 2]
        va = math.isfinite(a0) and math.isfinite(a1) and math.isfinite(a2)
        ok = act and fin[k] and vq and va
        nb[B_FRESH, k] = ok
        age2[0, k] = agin[k] if (act and vq and va and math.isfinite(agin[k])) else 1e9
        caw[ao], caw[ao + 1], caw[ao + 2] = (a0, a1, a2) if ok else (0.0, 0.0, 0.0)
    if not sw:
        qbuf[Q_MEAS, 1, :] = qbuf[Q_MEAS, 0, :]
        rmat[R_CUR, 9:18] = rmat[R_CUR, 0:9]
        caw[3:6] = caw[0:3]
        nb[B_FRESH, 1] = False
        age2[0, 1] = 1e9
    if not hla:
        qbuf[Q_MEAS, 7, :] = qbuf[Q_MEAS, 2, :]
        rmat[R_CUR, 63:72] = rmat[R_CUR, 18:27]
        caw[21:24] = 0.0
        nb[B_FRESH, 7] = False
        age2[0, 7] = 1e9
    if not hra:
        qbuf[Q_MEAS, 8, :] = qbuf[Q_MEAS, 2, :]
        rmat[R_CUR, 72:81] = rmat[R_CUR, 18:27]
        caw[24:27] = 0.0
        nb[B_FRESH, 8] = False
        age2[0, 8] = 1e9


@njit(nogil=True, cache=True)
def _pack_tracker_slot_njit(
    k9: K9State,
    slot: int,
    t_ns: int,
    slot_flags: np.ndarray,
    slot_last_ns: np.ndarray,
    slot_soft_age_ms: np.ndarray,
    slot_hard_age_ms: np.ndarray,
    slot_phys_rot: np.ndarray,
    slot_adj_rot: np.ndarray,
    slot_world_acc: np.ndarray,
    ah_live: bool,
    ah_yaw_rad9: np.ndarray,
) -> None:
    ao = slot * 3
    k9.nb[B_DISP, slot] = False
    is_opt = bool(slot_flags[K9_SF_OPT, slot])
    atr = bool(slot_flags[K9_SF_ACC_TRUST, slot])
    send_d = bool(slot_flags[K9_SF_SEND, slot])
    k9.nb[B_OPT, slot] = is_opt
    k9.nb[B_UNTR, slot] = not atr
    k9.age2[1, slot] = slot_soft_age_ms[slot]
    lns = slot_last_ns[slot]
    age = 0.0 if lns <= 0 else max(0.0, (t_ns - lns) * 1e-6)
    f = send_d and (not is_opt) and atr and age <= slot_hard_age_ms[slot]
    bw, bx, by, bz = slot_phys_rot[slot, 0], slot_phys_rot[slot, 1], slot_phys_rot[slot, 2], slot_phys_rot[slot, 3]
    yr = ah_yaw_rad9[slot] if ah_live else 0.0
    n2 = bw * bw + bx * bx + by * by + bz * bz
    if (not math.isfinite(yr)) or (not math.isfinite(n2)) or n2 <= 1e-24:
        k9.nb[B_FRESH, slot] = False
        k9.age2[0, slot] = 1e9
        k9.caw[ao], k9.caw[ao + 1], k9.caw[ao + 2] = 0.0, 0.0, 0.0
        if k9.u8[K9_U_INIT] == 0:
            k9.qbuf[Q_MEAS, slot, 0], k9.qbuf[Q_MEAS, slot, 1], k9.qbuf[Q_MEAS, slot, 2], k9.qbuf[Q_MEAS, slot, 3] = 1.0, 0.0, 0.0, 0.0
            qto_mat3_s(1.0, 0.0, 0.0, 0.0, k9.rmat[R_CUR], slot * 9)
        return
    hy = abs(yr) > 1e-5
    cw, sy = (math.cos(0.5 * yr), math.sin(0.5 * yr)) if hy else (1.0, 0.0)
    if hy:
        qw, qx, qy, qz = qmul_s(cw, 0.0, sy, 0.0, bw, bx, by, bz)
    else:
        qw, qx, qy, qz = bw, bx, by, bz
    inv = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    k9.nb[B_FRESH, slot] = f
    k9.age2[0, slot] = age if (send_d and (not is_opt) and atr) else 1e9
    k9.qbuf[Q_MEAS, slot, 0], k9.qbuf[Q_MEAS, slot, 1], k9.qbuf[Q_MEAS, slot, 2], k9.qbuf[Q_MEAS, slot, 3] = qw * inv, qx * inv, qy * inv, qz * inv
    qto_mat3_s(qw * inv, qx * inv, qy * inv, qz * inv, k9.rmat[R_CUR], slot * 9)
    if (not is_opt) and bool(slot_flags[K9_SF_HAS_DISP, slot]):
        aw0, aw1, aw2, aw3 = slot_adj_rot[slot, 0], slot_adj_rot[slot, 1], slot_adj_rot[slot, 2], slot_adj_rot[slot, 3]
        if hy:
            dw, dx, dy, dz = qmul_s(cw, 0.0, sy, 0.0, aw0, aw1, aw2, aw3)
        else:
            dw, dx, dy, dz = aw0, aw1, aw2, aw3
        dn = math.sqrt(dw * dw + dx * dx + dy * dy + dz * dz)
        if math.isfinite(dn) and dn > 1e-12:
            inv_d = 1.0 / dn
            k9.qbuf[Q_DISP, slot, 0], k9.qbuf[Q_DISP, slot, 1], k9.qbuf[Q_DISP, slot, 2], k9.qbuf[Q_DISP, slot, 3] = dw * inv_d, dx * inv_d, dy * inv_d, dz * inv_d
            k9.nb[B_DISP, slot] = True
    if f:
        ax, ay, az = slot_world_acc[ao], slot_world_acc[ao + 1], slot_world_acc[ao + 2]
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
            k9.nb[B_FRESH, slot] = False
            k9.age2[0, slot] = 1e9
            k9.caw[ao], k9.caw[ao + 1], k9.caw[ao + 2] = 0.0, 0.0, 0.0
        else:
            if hy:
                c, sn = math.cos(yr), math.sin(yr)
                k9.caw[ao], k9.caw[ao + 1], k9.caw[ao + 2] = c * ax + sn * az, ay, -sn * ax + c * az
            else:
                k9.caw[ao], k9.caw[ao + 1], k9.caw[ao + 2] = ax, ay, az
    else:
        k9.caw[ao], k9.caw[ao + 1], k9.caw[ao + 2] = 0.0, 0.0, 0.0


@njit(nogil=True, cache=True)
def _copy_slot_njit(k9: K9State, dst: int, src: int, absent: bool) -> None:
    k9.qbuf[Q_MEAS, dst, :] = k9.qbuf[Q_MEAS, src, :]
    k9.rmat[R_CUR, dst * 9 : dst * 9 + 9] = k9.rmat[R_CUR, src * 9 : src * 9 + 9]
    k9.nb[B_FRESH, dst] = False
    k9.age2[0, dst] = 1e9
    if absent:
        k9.age2[1, dst] = MAX_PACKET_AGE_MS
        k9.nb[B_OPT:B_MUTE, dst] = False
        k9.caw[dst * 3 : dst * 3 + 3] = 0.0
    else:
        k9.age2[1, dst] = k9.age2[1, src]
        k9.nb[B_OPT:B_MUTE, dst] = k9.nb[B_OPT:B_MUTE, src]
        k9.qbuf[Q_DISP, dst, :] = k9.qbuf[Q_DISP, src, :]
        k9.caw[dst * 3 : dst * 3 + 3] = k9.caw[src * 3 : src * 3 + 3]


@njit(nogil=True, cache=True)
def _step_core_njit(dt_s: float, is_gap: bool, is_rc: bool, k9: K9State) -> None:
    sw = k9.u8[K9_U_SW] != 0
    hla = k9.u8[K9_U_HAS_LA] != 0
    hra = k9.u8[K9_U_HAS_RA] != 0
    hfr = k9.u8[K9_U_HMD_FRESH] != 0
    p12, ue, hv = k9.props12, k9.ue, k9.hmd_v
    icnt, ien, iu = k9.icnt, k9.ien, k9.iu
    caw, rmat, qbuf, eff_q, weights, age2 = k9.caw, k9.rmat, k9.qbuf, k9.eff_q, k9.weights, k9.age2
    c2_f, c2_m, s4_f, s4_m = k9.c2_f, k9.c2_m, k9.s4_f, k9.s4_m
    lp_f, lp_t0, li_f, li_t0 = k9.lp_f, k9.lp_t0, k9.li_f, k9.li_t0
    sm_t, sm_v, sm_idx, sm_out, pk = k9.sm_t, k9.sm_v, k9.sm_idx, k9.sm_out, k9.pk_cur
    dv, ns, nb, oke, pvc7 = k9.dob_v, k9.ns, k9.nb, k9.oke, k9.pvc7
    f64, i64, u8 = k9.f64, k9.i64, k9.u8

    ph, pc7, uct, rh, rnk = hv[0, 0:3], hv[0, 3:6], hv[0, 6:9], hv[1], hv[2]
    hs, nl, t_s, crm = p12[_P12_HEAD_SHIFT], p12[_P12_NECK_LEN], f64[K9_F_CLK], rmat[R_CUR]
    pc7[0] = ph[0] + rh[2] * hs - rnk[1] * nl
    pc7[1] = ph[1] + rh[5] * hs - rnk[4] * nl
    pc7[2] = ph[2] + rh[8] * hs - rnk[7] * nl
    m3a, m3b, m3c, v3a, v3b = k9.work9[0], k9.work9[1], k9.work9[2], k9.work3[0], k9.work3[1]

    if is_gap or is_rc:
        was_i = u8[K9_U_INIT] == 0
        u8[K9_U_INIT] = np.uint8(1)
        f64[K9_F_LRST] = t_s
        ns[N_BAD, :] = -1e9 if was_i else t_s
        _update_mute_njit(t_s, t_s, sw, hfr, age2, nb, ns, oke)
        for b in range(2):
            b0, lp0, awo, ro, c7o = b * 3, b * 2, _C2_OFF[b * 3], _C2_OFF[b * 3 + 1], _C2_OFF[b * 3 + 2]
            _cs_reset(False, b0, caw, 0, t_s, c2_f, c2_m)
            _lpli_reset(True, b, c2_f[3], awo, t_s, li_f, li_t0)
            _cs_reset(False, b0 + 1, crm, 0, t_s, c2_f, c2_m)
            _lpli_reset(False, lp0, c2_f[4], ro, t_s, lp_f, lp_t0)
            _cs_reset(False, b0 + 2, pc7, 0, t_s, c2_f, c2_m)
            _lpli_reset(False, lp0 + 1, c2_f[4], c7o, t_s, lp_f, lp_t0)
            pvc7[b, :] = c2_f[4, c7o : c7o + 3]
        _cs_reset(True, 0, caw, 0, t_s, s4_f, s4_m)
        _cs_reset(True, 1, crm, 0, t_s, s4_f, s4_m)
        _cs_reset(True, 2, pc7, 0, t_s, s4_f, s4_m)
        sm_idx[:, :] = 0
        sm_out[:] = 0.0
        for ch in range(50):
            _sm_push(ch, t_s, 0.0, sm_t, sm_v, sm_idx, sm_out)
        z27, sb9, vb1 = k9.work27[14], k9.work9[11], k9.work1[1]
        z27.fill(0.0)
        sb9.fill(0.0)
        vb1.fill(0.0)
        _cs_reset(False, 6, z27, 0, t_s, c2_f, c2_m)
        for bi in (4, 5, 6):
            _lpli_reset(False, bi, z27, 0, t_s, lp_f, lp_t0)
        sb9[0] = _raw_lying(crm, s4_f[5], True)
        _lpli_reset(False, 7, sb9, 0, t_s, lp_f, lp_t0)
        pl = clamp(lp_f[1, _LP_PLIE_OFF], 0.0, 1.0)
        f64[K9_F_PLIE], f64[K9_F_TLIE] = pl, 1.0 / (1.0 + 14.0 * _ss((pl - 0.35) / 0.30))
        for k in range(9):
            sb9[k] = _n3(caw, k * 3)
        _lpli_reset(False, 8, sb9, 0, t_s, lp_f, lp_t0)
        if (not is_gap) and 0.0 < dt_s <= 0.14:
            vb1[0] = abs(ph[1] - f64[K9_F_PPHY]) / clamp(dt_s, 1e-4, 0.15)
        _lpli_reset(False, 9, vb1, 0, t_s, lp_f, lp_t0)
        vyt = (lp_f[1, _LP_VYT_OFF] - 0.35) / 0.50
        ns[N_SF:N_TAP_SUPPRESS, :] = 0.0
        dv[D_UA, :] = 0.0
        for k in range(9):
            pk[0, k], pk[1, k] = clamp(max((lp_f[1, _LP_ACC_OFF + k] - 1.5) / 2.5, vyt), 0.0, 1.0), 0.0
        if is_gap:
            dv[D_OM:D_UA, :] = 0.0
            dv[D_P11, :] = P1_MIN
            dv[D_WST, :] = 1.0
            nb[B_DZ, :] = True
            nb[B_DAMP, :] = False
            weights[:] = 1.0
            rmat[R_TRUE, :] = rmat[R_EST, :] = crm
            qbuf[Q_EST, :, :] = qbuf[Q_MEAS, :, :]
            f64[K9_F_MINW] = 1.0
            i64[K9_I_DAMPED_COUNT] = 0
            i64[K9_I_DAMPED_SLOT] = -1
        else:
            topo = TREE_TOPO_9T if sw else TREE_TOPO_6T
            dc, ws, mp = 0, -1, 0.0
            for ti in range(topo.shape[0]):
                k = topo[ti]
                mo, o = k * 9, k * 3
                if (not nb[B_OPT, k]) and (not nb[B_DZ, k]) and f64[K9_F_PLIE] < 0.50:
                    _mm3(crm, mo, rmat[R_PREV], mo, m3a, 0, 1)
                    _mm3(m3a, 0, rmat[R_TRUE], mo, m3b, 0, 0)
                    _store_ortho_q(k, m3b, rmat, qbuf)
                    nb[B_DAMP, k] = True
                    dc += 1
                    for a in range(3):
                        dv[D_RO, o + a], dv[D_RH, o + a] = min(dv[D_RO, o + a], 1.5), min(dv[D_RH, o + a], 1.5)
                    pn = _n3(dv[D_PH], o) + _n3(dv[D_PO], o)
                    if pn > mp:
                        mp, ws = pn, k
                else:
                    _set_clean(k, rmat, qbuf, dv, weights, nb, lp_f, 0)
                dv[D_OM, o : o + 3] = 0.0
                weights[k] = 1.0
            f64[K9_F_MINW] = 1.0
            i64[K9_I_DAMPED_COUNT] = dc
            i64[K9_I_DAMPED_SLOT] = ws if dc > 0 else -1
        if not sw:
            _v6t_waist(qbuf, rmat, weights, nb)
        _sync_eff_q_njit(qbuf, nb[B_DISP], eff_q)
        rmat[R_PREV, :] = crm
        f64[K9_F_PPHY] = ph[1]
        return

    _update_mute_njit(t_s, f64[K9_F_LRST], sw, hfr, age2, nb, ns, oke)
    dtc = clamp(dt_s, 1e-4, GAP_RESET_S)
    dt_nom_s = f64[K9_F_DT_NOM]
    if 0.0005 <= dt_s <= 0.10:
        if dt_nom_s <= 0.0:
            dt_nom_s = dt_s
        else:
            al_nom = 1.0 - math.exp(-dtc / 0.50)
            dt_nom_s = clamp(dt_nom_s + al_nom * (dt_s - dt_nom_s), 0.001, 0.05)
        f64[K9_F_DT_NOM] = dt_nom_s
    dt_eff_s = max(dt_nom_s, f64[K9_F_IMU_DT])
    rm_f, dm_f, et_f, sh_f = k9.work30[0], k9.work10[0], k9.work10[1], k9.work10[2]
    rm_m, dm_m, et_m, sh_m = k9.work30[1], k9.work10[3], k9.work10[4], k9.work10[5]
    _step_vel_band(0, t_s, dt_s, caw, crm, pc7, ue, uct, oke, c2_f, c2_m, lp_f, lp_t0, li_f, li_t0, sm_t, sm_v, sm_idx, sm_out, pvc7, rm_f, dm_f, et_f, sh_f, k9.work81[4], k9.work3[2], dt_eff_s)
    om14, arc14 = k9.work27[0], k9.work9[3]
    for k in range(9):
        mo, o, fo = k * 9, k * 3, _C2_FAST_R_OFF + k * 9
        om14[o] = c2_f[4, fo + 6] * crm[mo + 3] + c2_f[4, fo + 7] * crm[mo + 4] + c2_f[4, fo + 8] * crm[mo + 5]
        om14[o + 1] = c2_f[4, fo] * crm[mo + 6] + c2_f[4, fo + 1] * crm[mo + 7] + c2_f[4, fo + 2] * crm[mo + 8]
        om14[o + 2] = c2_f[4, fo + 3] * crm[mo] + c2_f[4, fo + 4] * crm[mo + 1] + c2_f[4, fo + 5] * crm[mo + 2]
        arc14[k] = _n3(om14, o)
    _lpli_step(False, 4, om14, 0, t_s, dt_s, lp_f, lp_t0)
    _cs_step(False, 6, om14, 0, t_s, dt_s, c2_f, c2_m)
    _lpli_step(False, 5, arc14, 0, t_s, dt_s, lp_f, lp_t0)
    _lpli_step(False, 6, om14, 0, t_s, dt_s, lp_f, lp_t0)
    for k in range(9):
        arc, net = lp_f[1, _LP_ARC14_OFF + k], _n3(lp_f[1], _LP_NET14_OFF + k * 3)
        ns[N_OSC, k] = clamp(clamp((arc - 1.15 * net) / (net + 0.50), 0.0, 1.0) * _ss((arc - 1.20) / 1.00), 0.0, 1.0)
    _step_vel_band(1, t_s, dt_s, caw, crm, pc7, ue, uct, oke, c2_f, c2_m, lp_f, lp_t0, li_f, li_t0, sm_t, sm_v, sm_idx, sm_out, pvc7, rm_m, dm_m, et_m, sh_m, k9.work81[4], k9.work3[2], dt_eff_s)
    _cs_step(True, 0, caw, 0, t_s, dt_s, s4_f, s4_m)
    _cs_step(True, 1, crm, 0, t_s, dt_s, s4_f, s4_m)
    _cs_step(True, 2, pc7, 0, t_s, dt_s, s4_f, s4_m)
    for k in range(9):
        _sm_push(_SM_SVF_ACC_BASE + k, t_s, _n3(s4_f[5], k * 3), sm_t, sm_v, sm_idx, sm_out)
    _sm_push(_SM_SVF_HMD_CH, t_s, min(40.0, _n3(s4_f[7], _S4_PC7_OFF)), sm_t, sm_v, sm_idx, sm_out)
    et_a = k9.work10[6]
    et_a.fill(0.0)
    for ei in range(9):
        if not oke[ei]:
            continue
        p, c = EDGE_P[ei], EDGE_C[ei]
        apo, aco, kpo, kco, es2 = p * 3, c * 3, _S4_R_OFF + p * 9, _S4_R_OFF + c * 9, 0.0
        for row in range(3):
            krp, krc = kpo + row * 3, kco + row * 3
            d = (
                s4_f[5, aco + row] + s4_f[7, krc] * ue[ei, 3] + s4_f[7, krc + 1] * ue[ei, 4] + s4_f[7, krc + 2] * ue[ei, 5]
            ) - (
                s4_f[5, apo + row] + s4_f[7, krp] * ue[ei, 0] + s4_f[7, krp + 1] * ue[ei, 1] + s4_f[7, krp + 2] * ue[ei, 2]
            )
            es2 += d * d
        et_a[ei] = (math.sqrt(es2) / EDGE_SCALE[ei]) / (1.0 + 0.15 * min(sm_out[_SM_SVF_ACC_BASE + p], sm_out[_SM_SVF_ACC_BASE + c]))
    if oke[9]:
        es2 = 0.0
        for row in range(3):
            kr = _S4_CHEST_R_OFF + row * 3
            d = (s4_f[5, 6 + row] + s4_f[7, kr] * uct[0] + s4_f[7, kr + 1] * uct[1] + s4_f[7, kr + 2] * uct[2]) - s4_f[7, _S4_PC7_OFF + row]
            es2 += d * d
        et_a[9] = math.sqrt(es2) / (1.0 + 0.15 * min(sm_out[_SM_SVF_ACC_BASE + 2], sm_out[_SM_SVF_HMD_CH]))

    wv, ww, pb = k9.work5[0], k9.work5[1], k9.work1[0]
    _star_cd(et_f, sh_f, 0.05, sw, oke, ns[N_SF], wv, ww)
    _star_cd(et_m, sh_m, 0.05, sw, oke, ns[N_SM], wv, ww)
    _star_cd(et_a, sh_f, 0.25, sw, oke, ns[N_SA], wv, ww)
    pb[0] = _raw_lying(crm, s4_f[5], False)
    _lpli_step(False, 7, pb, 0, t_s, dt_s, lp_f, lp_t0)
    pl = clamp(lp_f[1, _LP_PLIE_OFF], 0.0, 1.0)
    f64[K9_F_PLIE], f64[K9_F_TLIE] = pl, 1.0 / (1.0 + 14.0 * _ss((pl - 0.35) / 0.30))
    glt, llm, u_ws = 1.0 - _ss((pl - 0.50) / 0.22), 1.0 + 1.8 * _ss((pl - 0.45) / 0.30), 0.0
    if (
        sw
        and nb[B_MUTE, 0]
        and nb[B_MUTE, 1]
        and nb[B_MUTE, 2]
        and arc14[1] * RAD_TO_DEG > max(arc14[0], arc14[2]) * RAD_TO_DEG + 60.0
        and et_f[0] > 0.04
        and et_f[1] > 0.04
        and (ns[N_SF, 0] / DEADZONE[0, 0]) < 1.0
        and (ns[N_SF, 2] / DEADZONE[0, 2]) < 1.0
    ):
        u_ws = (
            max(
                0.0,
                math.sqrt(
                    (om14[3] - 0.5 * (om14[0] + om14[6])) ** 2
                    + (om14[4] - 0.5 * (om14[1] + om14[7])) ** 2
                    + (om14[5] - 0.5 * (om14[2] + om14[8])) ** 2
                )
                * RAD_TO_DEG
                - (145.0 + 100.0 * pl),
            )
            / 55.0
        )
    dec_c = math.exp(-dt_s / 0.35)
    for k in range(9):
        if nb[B_OPT, k] or nb[B_UNTR, k]:
            ns[N_CM:N_PJ, k] = 0.0
            continue
        dfk, dmk, dak = ns[N_SF, k] / DEADZONE[0, k], ns[N_SM, k] / DEADZONE[1, k], ns[N_SA, k] / DEADZONE[2, k]
        ck = clamp(dec_c * ns[N_CM, k] + (dmk - 0.78) * dt_s / 0.18, 0.0, 2.5)
        ns[N_CM, k] = ck
        ld = llm if k >= 3 else 1.0
        ns[N_DF, k], ns[N_DM, k], ns[N_DA, k] = dfk / ld, max(dmk, ck) / ld, dak / ld
    am = k9.work27[1]
    am.fill(1.0)
    for k in range(9):
        if (not sw) and k == 1:
            continue
        rm, dm, et, su = (rm_f, dm_f, et_f, ns[N_SF]) if (ns[N_SF, k] >= 0.85 * ns[N_SM, k]) else (rm_m, dm_m, et_m, ns[N_SM])
        gx = gy = gz = es = 0.0
        mo = k * 9
        for idx in range(icnt[k]):
            ei = ien[k, idx, 0]
            if (not oke[ei]) or et[ei] <= 1e-4:
                continue
            nbi = ien[k, idx, 1]
            wie = clamp((et[ei] - (su[nbi] if nbi >= 0 else 0.0)) / max(et[ei], 1e-4), 0.0, 1.0)
            if wie <= 0.0:
                continue
            idm, eo = 1.0 / max(dm[ei], 1e-4), ei * 3
            rx, ry, rz = rm[eo] * idm, rm[eo + 1] * idm, rm[eo + 2] * idm
            rbx = crm[mo] * rx + crm[mo + 3] * ry + crm[mo + 6] * rz
            rby = crm[mo + 1] * rx + crm[mo + 4] * ry + crm[mo + 7] * rz
            rbz = crm[mo + 2] * rx + crm[mo + 5] * ry + crm[mo + 8] * rz
            ux, uy, uz = iu[k, idx, 0], iu[k, idx, 1], iu[k, idx, 2]
            gx += wie * (uy * rbz - uz * rby)
            gy += wie * (uz * rbx - ux * rbz)
            gz += wie * (ux * rby - uy * rbx)
            es += wie * et[ei]
        gm = math.sqrt(gx * gx + gy * gy + gz * gz)
        ig, obs = 1.0 / max(gm, 1e-6), clamp(gm / max(es, 1e-4), 0.0, 1.0)
        omo, ao = 1.0 - obs, k * 3
        am[ao] = obs * max(abs(gx) * ig, C_ISO) + omo
        am[ao + 1] = obs * max(abs(gy) * ig, C_ISO) + omo
        am[ao + 2] = obs * max(abs(gz) * ig, C_ISO) + omo
    if sw and u_ws > max(_hnn(max(0.0, (ns[N_DF, 1] - 1.0) / 0.45), max(0.0, (ns[N_DA, 1] - 1.0) / 0.45)), max(0.0, ns[N_DM, 1] - 1.0) / 0.38):
        am[3:6] = 1.0
    for k in range(9):
        gp, o, dfk, dmk, dak = (glt if k < 3 else 1.0), k * 3, ns[N_DF, k], ns[N_DM, k], ns[N_DA, k]
        for a in range(3):
            ama = am[o + a]
            ua = _hnn(_hnn(max(0.0, (dfk * ama - 1.0) / 0.45), max(0.0, (dak * (0.35 + 0.65 * ama) - 1.0) / 0.45)), max(0.0, dmk * ama - 1.0) / 0.38)
            dv[D_UA, o + a] = (_hnn(ua, u_ws) if (k == 1 and sw) else ua) * gp
    abuf, pjr, svfr = k9.work9[4], k9.work9[5], k9.work9[6]
    for k in range(9):
        abuf[k] = _n3(caw, k * 3)
    _lpli_step(False, 8, abuf, 0, t_s, dt_s, lp_f, lp_t0)
    pb[0] = (abs(ph[1] - f64[K9_F_PPHY]) / dtc) if dt_s <= 0.14 else 0.0
    _lpli_step(False, 9, pb, 0, t_s, dt_s, lp_f, lp_t0)
    vyt = (lp_f[1, _LP_VYT_OFF] - 0.35) / 0.50
    for k in range(9):
        pjr[k] = clamp(max((lp_f[1, _LP_ACC_OFF + k] - 1.5) / 2.5, vyt), 0.0, 1.0)
        svfr[k] = clamp(((ns[N_SA, k] / DEADZONE[2, k]) - 1.30) / 0.45, 0.0, 1.0)
    _pk_step(0, pjr, dt_s, pk)
    _pk_step(1, svfr, dt_s, pk)
    pjg = clamp((max(pk[0, 0], pk[0, 2]) - 0.40) / 0.25, 0.0, 1.0)
    for k in range(9):
        ns[N_PJ, k] = pk[0, k] * (1.0 - pk[1, k]) * pjg

    # Coupled SO(3) DOB-KF
    topo, pm, em = (TREE_TOPO_9T, TREE_PAR_9T, TREE_EDGE_9T) if sw else (TREE_TOPO_6T, TREE_PAR_6T, TREE_EDGE_6T)
    tlen, datt, tlie = topo.shape[0], math.exp(-dt_s / TAU_ATT), f64[K9_F_TLIE]
    trob, trhb = max(0.05, TAU_REL_OSC * tlie), max(0.06, TAU_REL_HOLD * tlie)
    drob, drhb = math.exp(-dt_s / trob), math.exp(-dt_s / trhb)
    qon, qhn, sn, all_c = k9.work27[2], k9.work27[3], k9.work9[7], True
    qon.fill(0.0)
    qhn.fill(0.0)
    sn.fill(1.0)
    for ti in range(tlen):
        k = topo[ti]
        o, ok_v = k * 3, ns[N_OSC, k]
        if t_s < ns[N_TAP_SUPPRESS, k]:
            for a in range(3):
                ia = o + a
                dv[D_RO, ia] = 0.0
                dv[D_RH, ia] = 0.0
                dv[D_PH, ia] = 0.0
                dv[D_PO, ia] = 0.0
                dv[D_VO, ia] = 0.0
                dv[D_PLP, ia] = 0.0
                qon[ia] = 0.0
                qhn[ia] = 0.0
            sn[k] = 1.0
            if not nb[B_DZ, k]:
                all_c = False
            continue
        if k >= 3:
            s_arc = 1.0 + 7.0 * _ss((lp_f[1, _LP_ARC14_OFF + k] - 3.8) / 2.2)
            drok = math.exp(-dt_s / max(0.012, trob / s_arc))
            drhk = math.exp(-dt_s / max(0.018, trhb / s_arc))
        else:
            drok, drhk = drob, drhb
        hw, rmk = 1.0 - _ss((ok_v - 0.15) / 0.45), 0.0
        for a in range(3):
            ia = o + a
            ua = dv[D_UA, ia]
            rt = min(RHO_MAX, math.log1p(ALPHA_R * ua * ua))
            rto, rth, pro, prh = ok_v * rt, hw * rt, dv[D_RO, ia], dv[D_RH, ia]
            ro = rto + (pro - rto) * (datt if rto > pro else drok)
            rh_v = rth + (prh - rth) * (datt if rth > prh else drhk)
            if ro < 1e-4 and rto == 0.0:
                ro = 0.0
            if rh_v < 1e-4 and rth == 0.0:
                rh_v = 0.0
            dv[D_RO, ia], dv[D_RH, ia] = ro, rh_v
            qon[ia] = Q_OSC0 * math.expm1(ro) if ro > 0.0 else 0.0
            qhn[ia] = Q_HOLD0 * math.expm1(rh_v) if rh_v > 0.0 else 0.0
            rmk = max(rmk, max(ro, rh_v))
        sn[k] = math.exp(-rmk)
        if not (nb[B_DZ, k] and rmk == 0.0):
            all_c = False
    if all_c:
        for ti in range(tlen):
            _set_clean(topo[ti], rmat, qbuf, dv, weights, nb, lp_f, 1)
        if not sw:
            _v6t_waist(qbuf, rmat, weights, nb)
        _sync_eff_q_njit(qbuf, nb[B_DISP], eff_q)
        f64[K9_F_MINW] = 1.0
        i64[K9_I_DAMPED_COUNT] = 0
        i64[K9_I_DAMPED_SLOT] = -1
        rmat[R_PREV, :] = crm
        f64[K9_F_PPHY] = ph[1]
        return

    edo = math.exp(-ALP_OSC * dt_s)
    cso, sno = math.cos(WD_OSC * dt_s), math.sin(WD_OSC * dt_s)
    cpp = edo * (cso + (ALP_OSC / WD_OSC) * sno)
    cpv = edo * (sno / WD_OSC)
    cvp = edo * (-(W0_OSC2 / WD_OSC) * sno)
    cvv = edo * (cso - (ALP_OSC / WD_OSC) * sno)
    btr, blb, mhs = math.exp(-dt_s / 0.025), math.exp(-dt_s / 0.065), OMEGA_REC * dt_s
    dpof, dvof, lbcd = math.exp(-dt_s / 0.030), math.exp(-dt_s / 0.020), math.exp(-dt_s / 0.025)
    wsum, ewe = k9.work9[8], k9.work9[9]
    wsum.fill(0.0)
    ewe.fill(0.0)
    for ti in range(1, tlen):
        c = topo[ti]
        p, ei = pm[c], em[c]
        wb = 0.0 if ((ei == 6 and not hla) or (ei == 7 and not hra)) else EDGE_W_DIFF[ei]
        we = wb * (0.20 + 0.80 * max(sn[p], sn[c])) if (ei == 0 or ei == 1 or ei == 8) else wb
        ewe[c] = we
        wsum[p] += we
        wsum[c] += we
    rtp, rtg = k9.work81[0], k9.work81[1]
    pop, vop, php = k9.work27[4], k9.work27[5], k9.work27[6]
    p11m, p12m, p22m, ktr = k9.work27[7], k9.work27[8], k9.work27[9], k9.work27[10]
    sa, sb, tlam = k9.work81[2], k9.work27[11], k9.work9[10]
    sa.fill(0.0)
    sb.fill(0.0)
    for ti in range(tlen):
        k = topo[ti]
        o, mo = k * 3, k * 9
        hq = (qon[o] + qon[o + 1] + qon[o + 2] + qhn[o] + qhn[o + 1] + qhn[o + 2]) > 0.0
        nb[B_QACT, k] = hq
        os2 = om14[o] ** 2 + om14[o + 1] ** 2 + om14[o + 2] ** 2
        ospd = math.sqrt(os2)
        if k < 3:
            bv = btr
            if nb[B_DZ, k]:
                ox, oy, oz = lp_f[1, _LP_OM14_OFF + o], lp_f[1, _LP_OM14_OFF + o + 1], lp_f[1, _LP_OM14_OFF + o + 2]
            else:
                ox, oy, oz = dv[D_OM, o], dv[D_OM, o + 1], dv[D_OM, o + 2]
        else:
            bv, sk = blb, sn[k]
            if nb[B_DZ, k]:
                ox, oy, oz = sk * lp_f[1, _LP_OM14_OFF + o], sk * lp_f[1, _LP_OM14_OFF + o + 1], sk * lp_f[1, _LP_OM14_OFF + o + 2]
            else:
                oms = 1.0 - sk
                ox = oms * dv[D_OM, o] + sk * lp_f[1, _LP_OM14_OFF + o]
                oy = oms * dv[D_OM, o + 1] + sk * lp_f[1, _LP_OM14_OFF + o + 1]
                oz = oms * dv[D_OM, o + 2] + sk * lp_f[1, _LP_OM14_OFF + o + 2]
            bl = (
                ns[N_PJ, k]
                * ns[N_OSC, k]
                * _ss((max(dv[D_RO, o], max(dv[D_RO, o + 1], dv[D_RO, o + 2])) - 0.90) / 0.80)
                * (1.0 - _ss((max(ospd, lp_f[1, _LP_ARC14_OFF + k]) - 5.5) / 2.2))
            )
            if bl > 0.01:
                oml = 1.0 - bl
                ox = oml * ox + bl * c2_f[3, _C2_OMLF_OFF + o]
                oy = oml * oy + bl * c2_f[3, _C2_OMLF_OFF + o + 1]
                oz = oml * oz + bl * c2_f[3, _C2_OMLF_OFF + o + 2]
        dpx, dpy, dpz = bv * ox * dt_s, bv * oy * dt_s, bv * oz * dt_s
        _exp_m3(dpx, dpy, dpz, m3a)
        _mm3(m3a, 0, rmat[R_TRUE], mo, rtp, mo, 0)
        for a in range(3):
            ia = o + a
            po, vo = dv[D_PO, ia], dv[D_VO, ia]
            if qon[ia] > 0.5 and dv[D_UA, ia] > 1e-6:
                pop[ia], vop[ia] = cpp * po + cpv * vo, cvp * po + cvv * vo
            else:
                pop[ia], vop[ia] = dpof * po, dvof * vo
        phx, phy, phz = dv[D_PH, o], dv[D_PH, o + 1], dv[D_PH, o + 2]
        bhu = 0.22 + (TAU_HOLD_UP - 0.22) * _ss((math.sqrt(phx * phx + phy * phy + phz * phz) - 0.12) / 0.12)
        ah = math.exp(
            -dt_s
            / max(
                0.08,
                bhu
                * tlie
                * (0.16 + 0.84 * math.exp(-os2 / (0.55 * 0.55)) * (1.0 - 0.85 * ns[N_OSC, k]))
                * (1.0 - 0.82 * ns[N_PJ, k]),
            )
        )
        px, py, pz = ah * phx, ah * phy, ah * phz
        if not hq:
            dhn = math.sqrt((px - phx) ** 2 + (py - phy) ** 2 + (pz - phz) ** 2)
            if dhn > mhs:
                sch = mhs / dhn
                px, py, pz = phx + sch * (px - phx), phy + sch * (py - phy), phz + sch * (pz - phz)
        php[o], php[o + 1], php[o + 2] = px, py, pz
        _exp_m3(-(pop[o] + px), -(pop[o + 1] + py), -(pop[o + 2] + pz), m3a)
        _mm3(crm, mo, m3a, 0, rtg, mo, 0)
        _mm3(rtg, mo, rmat[R_TRUE], mo, m3b, 0, 1)
        safe_so3_log_vec(m3b, 0, v3a)
        aeff = 0.6 * ah + 0.4 * edo
        aeff2 = aeff * aeff
        qtr = (Q_TRUE + 10.0 * ns[N_PJ, k] + 0.80 * (max(0.0, max(ospd, lp_f[1, _LP_ARC14_OFF + k]) - 4.2) ** 2)) if k >= 3 else Q_TRUE
        lpk = 1.0e4 if (nb[B_DZ, k] and not hq) else LAM_PRIOR[k]
        ltot = lpk + wsum[k]
        for a in range(3):
            ia = o + a
            qda = qon[ia] + qhn[ia]
            p11a = clamp(dv[D_P11, ia] + qtr * dt_s, P1_MIN, P1_MAX)
            p22a = clamp(
                (dv[D_P22, ia] * lbcd)
                if (k >= 3 and dv[D_UA, ia] <= 1e-6 and lp_f[1, _LP_ARC14_OFF + k] > 3.8 and dv[D_RH, ia] < 0.8)
                else (aeff2 * dv[D_P22, ia] + qda * dt_s),
                0.0,
                P2_MAX,
            )
            l12 = 0.85 * min(p11a, p22a)
            p12a = clamp(aeff * dv[D_P12, ia], -l12, l12)
            p11m[ia], p12m[ia], p22m[ia] = p11a, p12a, p22a
            if nb[B_DZ, k] and not hq:
                v3b[a], ktr[ia] = 1.0e6 * dt_s, 1.0
            elif qda == 0.0:
                v3b[a], ktr[ia] = max(450.0 * dt_s, 18.0 * ltot), 1.0
            else:
                kta = clamp((p11a + p12a) / (p11a + 2.0 * p12a + p22a + R_EPS), K_TRUE_MIN, 1.0)
                ktr[ia], v3b[a] = kta, max(0.35 * dt_s, (kta / max(1.0 - kta, 1e-4)) * ltot * dv[D_WST, ia])
        _rot_diag(rtp, mo, v3b[0], v3b[1], v3b[2], tlam)
        sa[mo : mo + 9] = tlam
        sa[mo] += lpk
        sa[mo + 4] += lpk
        sa[mo + 8] += lpk
        sb[o] = lpk * dpx + tlam[0] * v3a[0] + tlam[1] * v3a[1] + tlam[2] * v3a[2]
        sb[o + 1] = lpk * dpy + tlam[3] * v3a[0] + tlam[4] * v3a[1] + tlam[5] * v3a[2]
        sb[o + 2] = lpk * dpz + tlam[6] * v3a[0] + tlam[7] * v3a[1] + tlam[8] * v3a[2]

    for ti in range(1, tlen):
        c = topo[ti]
        p, we = pm[c], ewe[c]
        apo, aco = p * 9, c * 9
        sa[apo] += we
        sa[apo + 4] += we
        sa[apo + 8] += we
        sa[aco] += we
        sa[aco + 4] += we
        sa[aco + 8] += we
    sz, sm, sx = k9.work27[12], k9.work81[3], k9.work27[13]
    for ti in range(tlen - 1, 0, -1):
        c = topo[ti]
        p, we = pm[c], ewe[c]
        _spd3(sa, sb, sz, sm, c, we, True)
        apo, bpo, mco, zco = p * 9, p * 3, c * 9, c * 3
        sb[bpo] += we * sz[zco]
        sb[bpo + 1] += we * sz[zco + 1]
        sb[bpo + 2] += we * sz[zco + 2]
        for j in range(9):
            sa[apo + j] -= we * sm[mco + j]
    _spd3(sa, sb, sx, sm, topo[0], 0.0, False)
    for ti in range(1, tlen):
        c = topo[ti]
        p = pm[c]
        xpo, mco, zco, xco = p * 3, c * 9, c * 3, c * 3
        xp0, xp1, xp2 = sx[xpo], sx[xpo + 1], sx[xpo + 2]
        sx[xco] = sz[zco] + sm[mco] * xp0 + sm[mco + 1] * xp1 + sm[mco + 2] * xp2
        sx[xco + 1] = sz[zco + 1] + sm[mco + 3] * xp0 + sm[mco + 4] * xp1 + sm[mco + 5] * xp2
        sx[xco + 2] = sz[zco + 2] + sm[mco + 6] * xp0 + sm[mco + 7] * xp1 + sm[mco + 8] * xp2
    idt, alh, cd = 1.0 / max(dt_s, 1e-4), 1.0 - math.exp(-dt_s / 0.22), math.exp(-dt_s / 0.15)
    mw, dc, wws, wps, mp2 = 1.0, 0, -1, -1, 0.0
    for ti in range(tlen):
        k = topo[ti]
        o, mo, hq = k * 3, k * 9, nb[B_QACT, k]
        act = sw if k == 1 else (hla if k == 7 else (hra if k == 8 else True))
        tap_sup = t_s < ns[N_TAP_SUPPRESS, k]
        if nb[B_OPT, k] or tap_sup or (nb[B_DZ, k] and not hq):
            _set_clean(k, rmat, qbuf, dv, weights, nb, lp_f, 2 if (nb[B_OPT, k] or tap_sup) else 1)
            if nb[B_OPT, k] or tap_sup:
                nb[B_QACT, k] = False
            continue
        os0, os1, os2 = sx[o] * idt, sx[o + 1] * idt, sx[o + 2] * idt
        tv = 0.014 * (1.0 - _ss((sn[k] - 0.85) / 0.15))
        if tv > 1e-4 and not nb[B_DZ, k]:
            alv = 1.0 - math.exp(-dt_s / tv)
            ou0 = dv[D_OM, o] + alv * (os0 - dv[D_OM, o])
            ou1 = dv[D_OM, o + 1] + alv * (os1 - dv[D_OM, o + 1])
            ou2 = dv[D_OM, o + 2] + alv * (os2 - dv[D_OM, o + 2])
        else:
            ou0, ou1, ou2 = os0, os1, os2
        _exp_m3(ou0 * dt_s, ou1 * dt_s, ou2 * dt_s, m3a)
        _mm3(m3a, 0, rmat[R_TRUE], mo, m3b, 0, 0)
        _mm3(m3b, 0, crm, mo, m3c, 0, 2)
        safe_so3_log_vec(m3c, 0, v3a)
        ob = max(ns[N_PJ, k] * ns[N_OSC, k], _ss((ns[N_OSC, k] - 0.50) / 0.35))
        for a in range(3):
            dv[D_PLP, o + a] += alh * (v3a[a] - dv[D_PLP, o + a])
        if ob > 0.10 and hq:
            bg = ob * (0.25 if k < 3 else 0.16)
            b0, b1, b2 = bg * dv[D_PLP, o], bg * dv[D_PLP, o + 1], bg * dv[D_PLP, o + 2]
            dv[D_PLP, o] -= b0
            dv[D_PLP, o + 1] -= b1
            dv[D_PLP, o + 2] -= b2
            _exp_m3(b0, b1, b2, m3a)
            _mm3(m3b, 0, m3a, 0, m3c, 0, 0)
            m3b[:] = m3c
            _mm3(m3b, 0, crm, mo, m3c, 0, 2)
            safe_so3_log_vec(m3c, 0, v3a)
        _mm3(m3b, 0, rtg, mo, m3c, 0, 2)
        safe_so3_log_vec(m3c, 0, v3b)
        wmn, vo2 = 1.0, 0.0
        for a in range(3):
            ia = o + a
            qo, qh_v = qon[ia], qhn[ia]
            qda, pha, pa, va, ha = qo + qh_v, v3a[a], pop[ia], vop[ia], php[ia]
            if qda > 0.0:
                eo = qo / max(qda, 1e-12)
                dp = pha - (pa + ha)
                pon, von = pa + eo * dp, va + (W0_OSC * 0.45) * eo * dp
                phn, kt = pha - pon, ktr[ia]
                kd = 1.0 - kt
                core = kd * kd * p11m[ia] - 2.0 * kt * kd * p12m[ia] + kt * kt * p22m[ia]
                p11n = clamp(core + kt * kt * R_EPS, P1_MIN, P1_MAX)
                p22n = clamp(core + kd * kd * R_EPS, 0.0, P2_MAX)
                ln = 0.85 * min(p11n, p22n)
                dv[D_P11, ia], dv[D_P22, ia], dv[D_P12, ia] = p11n, p22n, clamp(-core + kt * kd * R_EPS, -ln, ln)
                wmn = min(wmn, kt)
            else:
                tp = pa + ha
                pon = pha * clamp(pa / tp, 0.0, 1.0) if (abs(tp) > 1e-9 and abs(pa) > 1e-9) else 0.0
                von, phn = va * 0.5, pha - pon
                p11n, p22n = clamp(p11m[ia] * cd, P1_MIN, P1_MAX), p22m[ia]
                ln = 0.85 * min(p11n, p22n)
                dv[D_P11, ia], dv[D_P22, ia], dv[D_P12, ia] = p11n, p22n, clamp(p12m[ia], -ln, ln)
            dv[D_PH, ia], dv[D_PO, ia], dv[D_VO, ia] = phn, pon, von
            vo2 += von * von
            dv[D_WST, ia] = (
                1.0
                if (k >= 3 and dv[D_UA, ia] <= 1e-6 and dv[D_RH, ia] < 0.8)
                else (NU_ST + 1.0) / (NU_ST + v3b[a] * v3b[a] * INV_SIG2)
            )
        p2 = v3a[0] ** 2 + v3a[1] ** 2 + v3a[2] ** 2
        if (not hq) and p2 < 1.2e-5 and vo2 < 1e-4:
            _set_clean(k, rmat, qbuf, dv, weights, nb, lp_f, 2)
        else:
            _store_ortho_q(k, m3b, rmat, qbuf)
            dv[D_OM, o], dv[D_OM, o + 1], dv[D_OM, o + 2], nb[B_DZ, k] = ou0, ou1, ou2, False
            if act:
                weights[k], nb[B_DAMP, k], dc = wmn, True, dc + 1
                if wmn < mw:
                    mw, wws = wmn, k
                if p2 > mp2:
                    mp2, wps = p2, k
            else:
                weights[k], nb[B_DAMP, k] = 1.0, False
    if not sw:
        _v6t_waist(qbuf, rmat, weights, nb)
    _sync_eff_q_njit(qbuf, nb[B_DISP], eff_q)
    f64[K9_F_MINW] = mw
    i64[K9_I_DAMPED_COUNT] = dc
    i64[K9_I_DAMPED_SLOT] = -1 if dc == 0 else (wws if mw < 0.999 else wps)
    rmat[R_PREV, :] = crm
    f64[K9_F_PPHY] = ph[1]


# --- Public Exported @njit(nogil=True, cache=True) K9 Kernels ---
@njit(nogil=True, cache=True)
def k9_reset_njit(k9: K9State) -> None:
    k9.i64[K9_I_LAST_NS] = 0
    k9.i64[K9_I_LAST_RC] = 0
    k9.i64[K9_I_DAMPED_COUNT] = 0
    k9.i64[K9_I_DAMPED_SLOT] = -1
    k9.u8[K9_U_HAS_RC] = np.uint8(0)
    k9.u8[K9_U_PENDING_RC] = np.uint8(0)
    k9.u8[K9_U_INC_INIT] = np.uint8(0)
    k9.u8[K9_U_ACTIVE] = np.uint8(0)
    k9.u8[K9_U_INIT] = np.uint8(0)
    clk = k9.f64[K9_F_CLK]
    k9.f64[K9_F_LRST] = clk
    k9.f64[K9_F_PPHY] = 0.0
    k9.f64[K9_F_PLIE] = 0.0
    k9.f64[K9_F_TLIE] = 1.0
    k9.f64[K9_F_MINW] = 1.0
    k9.f64[K9_F_DT_NOM] = 0.0
    k9.f64[K9_F_IMU_DT] = 0.0
    k9.ns[:, :] = 0.0
    k9.ns[N_BAD, :] = -1e9
    k9.ns[N_TAP_SUPPRESS, :] = -1e9
    k9.weights[:] = 1.0
    k9.age2[1, :] = MAX_PACKET_AGE_MS
    k9.nb[:, :] = False
    k9.nb[B_DZ, :] = True
    k9.qbuf[:, :, 0] = 1.0
    k9.qbuf[:, :, 1:] = 0.0
    k9.eff_q[:, 0] = 1.0
    k9.eff_q[:, 1:] = 0.0
    for r in range(4):
        k9.rmat[r, :] = _EYE9
    k9.oke[:] = False
    k9.pvc7[:, :] = 0.0
    k9.sm_idx[:, :] = 0
    k9.sm_out[:] = 0.0
    k9.dob_v[:, :] = 0.0
    k9.dob_v[D_P11, :] = P1_MIN
    k9.dob_v[D_WST, :] = 1.0


@njit(nogil=True, cache=True)
def k9_clear_damped_njit(k9: K9State) -> None:
    k9.dob_v[D_OM:D_UA, :] = 0.0
    k9.dob_v[D_P11, :] = P1_MIN
    k9.dob_v[D_WST, :] = 1.0
    k9.nb[B_DZ, :] = True
    k9.nb[B_DAMP, :] = False
    k9.weights[:] = 1.0
    k9.qbuf[Q_EST, :, :] = k9.qbuf[Q_MEAS, :, :]
    k9.rmat[R_EST, :] = k9.rmat[R_CUR, :]
    k9.rmat[R_TRUE, :] = k9.rmat[R_CUR, :]
    _sync_eff_q_njit(k9.qbuf, k9.nb[B_DISP], k9.eff_q)
    k9.u8[K9_U_ACTIVE] = np.uint8(0)
    k9.f64[K9_F_MINW] = 1.0
    k9.i64[K9_I_DAMPED_COUNT] = 0
    k9.i64[K9_I_DAMPED_SLOT] = -1


@njit(nogil=True, cache=True)
def k9_reset_yaw_or_recenter_njit(k9: K9State) -> None:
    k9_clear_damped_njit(k9)
    if k9.u8[K9_U_INIT] != 0:
        k9.u8[K9_U_PENDING_RC] = np.uint8(1)
    else:
        k9_reset_njit(k9)


@njit(nogil=True, cache=True)
def k9_reset_full_njit(k9: K9State) -> None:
    k9_reset_njit(k9)


@njit(nogil=True, cache=True)
def k9_reset_mounting_njit(k9: K9State, yaw_reset_included: bool = False) -> None:
    k9_reset_njit(k9)


@njit(nogil=True, cache=True)
def k9_set_paused_tracking_njit(k9: K9State, paused: bool) -> None:
    k9.u8[K9_U_PAUSED_TRK] = np.uint8(1 if paused else 0)
    if paused:
        k9_reset_njit(k9)


@njit(nogil=True, cache=True)
def k9_on_unpause_tracking_njit(k9: K9State) -> None:
    k9.u8[K9_U_PAUSED_TRK] = np.uint8(0)
    k9_reset_njit(k9)


@njit(nogil=True, cache=True)
def k9_clear_slot_njit(k9: K9State, slot: int) -> None:
    if not (0 <= slot < 9):
        return
    o, mo = slot * 3, slot * 9
    k9.dob_v[:, o : o + 3] = 0.0
    k9.dob_v[D_P11, o : o + 3] = P1_MIN
    k9.dob_v[D_WST, o : o + 3] = 1.0
    k9.nb[B_DZ, slot] = True
    k9.nb[B_DAMP, slot] = False
    k9.nb[B_QACT, slot] = False
    k9.nb[B_MUTE, slot] = False
    k9.ns[N_SF:N_TAP_SUPPRESS, slot] = 0.0
    k9.weights[slot] = 1.0
    k9.ns[N_BAD, slot] = k9.f64[K9_F_CLK]
    k9.qbuf[Q_EST, slot, :] = k9.qbuf[Q_MEAS, slot, :]
    k9.rmat[R_EST, mo : mo + 9] = k9.rmat[R_CUR, mo : mo + 9]
    k9.rmat[R_TRUE, mo : mo + 9] = k9.rmat[R_CUR, mo : mo + 9]
    w, x, y, z = _eff_q_wxyz(slot, k9.qbuf, k9.nb[B_DISP])
    k9.eff_q[slot, 0], k9.eff_q[slot, 1], k9.eff_q[slot, 2], k9.eff_q[slot, 3] = w, x, y, z
    dc, ws, mp, mw = 0, -1, 0.0, k9.weights[0]
    for k in range(9):
        if k9.weights[k] < mw:
            mw = k9.weights[k]
        if k9.nb[B_DAMP, k]:
            dc += 1
            pn = _n3(k9.dob_v[D_PH], k * 3) + _n3(k9.dob_v[D_PO], k * 3)
            if ws < 0 or pn > mp:
                mp, ws = pn, k
    k9.f64[K9_F_MINW] = mw
    k9.i64[K9_I_DAMPED_COUNT] = dc
    k9.i64[K9_I_DAMPED_SLOT] = ws if dc > 0 else -1


@njit(nogil=True, cache=True)
def k9_on_tap_impulse_njit(k9: K9State, slot: int, hold_s: float = 1.5) -> None:
    """Clear any damped hold on a tapped tracker slot and suppress phiHold latching during tap-reset."""
    if not (0 <= slot < 9):
        return
    k9_clear_slot_njit(k9, slot)
    if not math.isfinite(hold_s):
        return
    until_s = k9.f64[K9_F_CLK] + min(10.0, max(0.0, hold_s))
    if until_s > k9.ns[N_TAP_SUPPRESS, slot]:
        k9.ns[N_TAP_SUPPRESS, slot] = until_s


@njit(nogil=True, cache=True)
def k9_is_slot_damped_njit(k9: K9State, slot: int) -> bool:
    return (k9.u8[K9_U_ENABLED] != 0) and (k9.u8[K9_U_PAUSED_CAL] == 0) and 0 <= slot < 9 and bool(k9.nb[B_DAMP, slot])


@njit(nogil=True, cache=True)
def k9_get_slot_weight_njit(k9: K9State, slot: int) -> float:
    return k9.weights[slot] if 0 <= slot < 9 else 1.0


@njit(nogil=True, cache=True)
def k9_get_lying_prob_njit(k9: K9State) -> float:
    return k9.f64[K9_F_PLIE] if ((k9.u8[K9_U_ENABLED] != 0) and (k9.u8[K9_U_PAUSED_CAL] == 0)) else 0.0


@njit(nogil=True, cache=True)
def k9_is_slot_disturbed_njit(k9: K9State, slot: int) -> bool:
    return (
        (k9.u8[K9_U_ENABLED] != 0)
        and (k9.u8[K9_U_PAUSED_CAL] == 0)
        and 0 <= slot < 9
        and (
            bool(k9.nb[B_DAMP, slot])
            or bool(k9.nb[B_QACT, slot])
            or k9.weights[slot] < 0.85
            or max(k9.ns[N_DF, slot], k9.ns[N_DM, slot]) > 1.0
        )
    )


@njit(nogil=True, cache=True)
def k9_get_slot_disturbance_score_njit(k9: K9State, slot: int) -> float:
    return max(k9.ns[N_DF, slot], k9.ns[N_DM, slot]) if ((k9.u8[K9_U_ENABLED] != 0) and (k9.u8[K9_U_PAUSED_CAL] == 0) and 0 <= slot < 9) else 0.0


@njit(nogil=True, cache=True)
def _write_bone_impl(
    eff_q: np.ndarray,
    bone_local_rot: np.ndarray,
    bone_rot_offset: np.ndarray,
    bi: int,
    slot: int,
    om_mask: int,
    om_w7: np.ndarray,
    om_y7: np.ndarray,
) -> None:
    ew, ex, ey, ez = eff_q[slot, 0], eff_q[slot, 1], eff_q[slot, 2], eff_q[slot, 3]
    if slot < 7 and (om_mask & (1 << slot)) != 0:
        tw, tx, ty, tz = qmul_s(ew, ex, ey, ez, om_w7[slot], 0.0, om_y7[slot], 0.0)
        tn2 = tw * tw + tx * tx + ty * ty + tz * tz
        inv = (1.0 / math.sqrt(tn2)) if tn2 > 1e-24 else 1.0
        ew, ex, ey, ez = tw * inv, tx * inv, ty * inv, tz * inv
    rw, rx, ry, rz = qmul_s(ew, ex, ey, ez, bone_rot_offset[bi, 0], bone_rot_offset[bi, 1], bone_rot_offset[bi, 2], bone_rot_offset[bi, 3])
    rn2 = rw * rw + rx * rx + ry * ry + rz * rz
    inv = (1.0 / math.sqrt(rn2)) if rn2 > 1e-24 else 1.0
    bone_local_rot[bi, 0], bone_local_rot[bi, 1], bone_local_rot[bi, 2], bone_local_rot[bi, 3] = rw * inv, rx * inv, ry * inv, rz * inv


@register_jitable
def _write_bone_njit(
    eff_q: np.ndarray,
    bone_local_rot: np.ndarray,
    bone_rot_offset: np.ndarray,
    bi: int,
    slot: int,
    om_mask: int,
    om_w7: np.ndarray,
    om_y7: np.ndarray,
) -> None:
    _write_bone_impl(eff_q, bone_local_rot, bone_rot_offset, int(bi), int(slot), int(om_mask), om_w7, om_y7)


@njit(nogil=True, cache=True)
def k9_apply_to_skeleton_njit(
    k9: K9State,
    bone_local_rot: np.ndarray,
    bone_rot_offset: np.ndarray,
    skel_pos_mask: int,
    extended_knee: bool,
    from_ctrl_l: bool,
    from_ctrl_r: bool,
    om_mask: int,
    om_w7: np.ndarray,
    om_y7: np.ndarray,
) -> None:
    if k9.i64[K9_I_DAMPED_COUNT] == 0:
        return
    sd, opt, eq = k9.nb[B_DAMP], k9.nb[B_OPT], k9.eff_q
    sw = k9.u8[K9_U_SW] != 0
    has_uch = (skel_pos_mask & (1 << 3)) != 0
    has_ch = (skel_pos_mask & (1 << 4)) != 0
    has_wa = (skel_pos_mask & (1 << 5)) != 0
    has_hip = (skel_pos_mask & (1 << 6)) != 0
    hs = 0 if (has_hip or has_wa) else (2 if (has_ch or has_uch) else -1)
    if hs >= 0 and sd[hs] and (not opt[hs]):
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 7, hs, om_mask, om_w7, om_y7)
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 8, hs, om_mask, om_w7, om_y7)
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 9, hs, om_mask, om_w7, om_y7)
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 10, hs, om_mask, om_w7, om_y7)
    ws = (1 if sw else 0) if has_wa else (2 if has_ch else (0 if has_hip else (2 if has_uch else -1)))
    if ws >= 0 and sd[ws] and (not opt[ws]):
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 6, ws, om_mask, om_w7, om_y7)
    if (has_ch or has_uch) and sd[2] and (not opt[2]):
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 5, 2, om_mask, om_w7, om_y7)
        if (not has_uch) or (not has_ch):
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 3, 2, om_mask, om_w7, om_y7)
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 4, 2, om_mask, om_w7, om_y7)
            sync_upper_chest_arms_njit(bone_local_rot, bone_rot_offset, skel_pos_mask, from_ctrl_l, from_ctrl_r)
    # Left leg (slot 3 upper, 5 lower)
    has_lu = (skel_pos_mask & (1 << 7)) != 0
    has_ll = (skel_pos_mask & (1 << 9)) != 0
    has_lf = (skel_pos_mask & (1 << 11)) != 0
    if sd[3] and (not opt[3]) and has_lu:
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 11, 3, om_mask, om_w7, om_y7)
        if not (extended_knee and has_ll):
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 13, 3, om_mask, om_w7, om_y7)
    if sd[5] and (not opt[5]) and has_ll:
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 15, 5, om_mask, om_w7, om_y7)
        if not has_lf:
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 17, 5, om_mask, om_w7, om_y7)
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 19, 5, om_mask, om_w7, om_y7)
    # Right leg (slot 4 upper, 6 lower)
    has_ru = (skel_pos_mask & (1 << 8)) != 0
    has_rl = (skel_pos_mask & (1 << 10)) != 0
    has_rf = (skel_pos_mask & (1 << 12)) != 0
    if sd[4] and (not opt[4]) and has_ru:
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 12, 4, om_mask, om_w7, om_y7)
        if not (extended_knee and has_rl):
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 14, 4, om_mask, om_w7, om_y7)
    if sd[6] and (not opt[6]) and has_rl:
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 16, 6, om_mask, om_w7, om_y7)
        if not has_rf:
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 18, 6, om_mask, om_w7, om_y7)
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 20, 6, om_mask, om_w7, om_y7)
    # Left arm (slot 7)
    if sd[7] and (not opt[7]) and ((skel_pos_mask & (1 << 15)) != 0):
        if not from_ctrl_l:
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 25, 7, 0, om_w7, om_y7)
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 23, 7, 0, om_w7, om_y7)
        if (skel_pos_mask & (1 << 13)) == 0:
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 21, 7, 0, om_w7, om_y7)
            if (not from_ctrl_l) and ((skel_pos_mask & (1 << 17)) == 0):
                _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 31, 7, 0, om_w7, om_y7)
                _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 33, 7, 0, om_w7, om_y7)
    # Right arm (slot 8)
    if sd[8] and (not opt[8]) and ((skel_pos_mask & (1 << 16)) != 0):
        if not from_ctrl_r:
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 26, 8, 0, om_w7, om_y7)
        _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 24, 8, 0, om_w7, om_y7)
        if (skel_pos_mask & (1 << 14)) == 0:
            _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 22, 8, 0, om_w7, om_y7)
            if (not from_ctrl_r) and ((skel_pos_mask & (1 << 18)) == 0):
                _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 32, 8, 0, om_w7, om_y7)
                _write_bone_njit(eq, bone_local_rot, bone_rot_offset, 34, 8, 0, om_w7, om_y7)


@njit(nogil=True, cache=True)
def k9_step_direct_njit(
    k9: K9State,
    dt_s: float,
    px: float,
    py: float,
    pz: float,
    hw: float,
    hx: float,
    hy: float,
    hz: float,
    qin: np.ndarray,
    awin: np.ndarray,
    fin: np.ndarray,
    agin: np.ndarray,
    hmd_fresh: bool,
    sep_waist: bool,
    has_left_arm: bool,
    has_right_arm: bool,
    has_est: bool,
    est_u9x6: np.ndarray,
    est_e8_green: bool,
    has_props12: bool,
    props12_in: np.ndarray,
    has_rc: bool,
    rc_val: int,
) -> None:
    if (k9.u8[K9_U_ENABLED] == 0) or (k9.u8[K9_U_PAUSED_CAL] != 0):
        k9_clear_damped_njit(k9)
        return
    hn2 = hw * hw + hx * hx + hy * hy + hz * hz
    if not (math.isfinite(dt_s) and math.isfinite(px) and math.isfinite(py) and math.isfinite(pz) and math.isfinite(hn2) and hn2 > 1e-24):
        return
    if has_props12:
        for i in range(12):
            k9.props12[i] = props12_in[i]
    finit = k9.u8[K9_U_INIT] != 0
    lsw = k9.u8[K9_U_LAST_SW] != 0
    is_gap = (not finit) or dt_s <= 0.0 or dt_s > GAP_RESET_S or (finit and lsw != sep_waist)
    rc_j = False
    if has_rc:
        rc_j = (k9.u8[K9_U_HAS_RC] != 0) and (rc_val != k9.i64[K9_I_LAST_RC])
        k9.i64[K9_I_LAST_RC] = rc_val
        k9.u8[K9_U_HAS_RC] = np.uint8(1)
    is_rc = (not is_gap) and ((k9.u8[K9_U_PENDING_RC] != 0) or rc_j)
    k9.u8[K9_U_PENDING_RC] = np.uint8(0)
    sw_u = np.uint8(1 if sep_waist else 0)
    k9.u8[K9_U_SW] = sw_u
    k9.u8[K9_U_LAST_SW] = sw_u
    k9.u8[K9_U_HAS_LA] = np.uint8(1 if has_left_arm else 0)
    k9.u8[K9_U_HAS_RA] = np.uint8(1 if has_right_arm else 0)
    _load_levers_njit(k9, sep_waist, has_est, est_u9x6, est_e8_green)
    k9.f64[K9_F_CLK] += dt_s if (not is_gap) else ((dt_s if dt_s > 0.0 else 1.0) if finit else 0.0)
    k9.hmd_v[0, 0], k9.hmd_v[0, 1], k9.hmd_v[0, 2] = px, py, pz
    qto_mat3_s(hw, hx, hy, hz, k9.hmd_v[1], 0)
    k9.hmd_v[2, :] = k9.hmd_v[1, :]
    k9.u8[K9_U_HMD_FRESH] = np.uint8(1 if hmd_fresh else 0)
    _pack_direct_njit(qin, awin, fin, agin, sep_waist, has_left_arm, has_right_arm, finit, k9.qbuf, k9.rmat, k9.caw, k9.age2, k9.nb)
    k9.f64[K9_F_IMU_DT] = 0.0
    _step_core_njit(0.0 if is_gap else dt_s, is_gap, is_rc, k9)
    k9.u8[K9_U_ACTIVE] = np.uint8(1)


@njit(nogil=True, cache=True)
def k9_step_njit(
    k9: K9State,
    now_ns: int,
    pause_tracking: bool,
    head_valid: bool,
    head_fresh: bool,
    head_pos: np.ndarray,
    head_rot: np.ndarray,
    has_neck: bool,
    neck_rot: np.ndarray,
    slot_flags: np.ndarray,
    slot_last_ns: np.ndarray,
    slot_soft_age_ms: np.ndarray,
    slot_hard_age_ms: np.ndarray,
    slot_phys_rot: np.ndarray,
    slot_adj_rot: np.ndarray,
    slot_world_acc: np.ndarray,
    ah_live: bool,
    ah_yaw_rad9: np.ndarray,
    has_est: bool,
    est_u9x6: np.ndarray,
    est_e8_green: bool,
    skel_offsets: np.ndarray,
    bone_local_rot: np.ndarray,
    bone_rot_offset: np.ndarray,
    skel_pos_mask: int,
    extended_knee: bool,
    from_ctrl_l: bool,
    from_ctrl_r: bool,
    om_mask: int,
    om_w7: np.ndarray,
    om_y7: np.ndarray,
) -> None:
    if (k9.u8[K9_U_ENABLED] == 0) or (k9.u8[K9_U_PAUSED_CAL] != 0) or (k9.u8[K9_U_PAUSED_TRK] != 0) or pause_tracking:
        k9_clear_damped_njit(k9)
        return
    all_core_p = (
        bool(slot_flags[K9_SF_PRESENT, 0])
        and bool(slot_flags[K9_SF_PRESENT, 2])
        and bool(slot_flags[K9_SF_PRESENT, 3])
        and bool(slot_flags[K9_SF_PRESENT, 4])
        and bool(slot_flags[K9_SF_PRESENT, 5])
        and bool(slot_flags[K9_SF_PRESENT, 6])
    )
    any_core_s = (
        bool(slot_flags[K9_SF_SEND, 0])
        or bool(slot_flags[K9_SF_SEND, 2])
        or bool(slot_flags[K9_SF_SEND, 3])
        or bool(slot_flags[K9_SF_SEND, 4])
        or bool(slot_flags[K9_SF_SEND, 5])
        or bool(slot_flags[K9_SF_SEND, 6])
    )
    if (not head_valid) or (not all_core_p) or (not any_core_s):
        if k9.u8[K9_U_INIT] != 0:
            k9_reset_njit(k9)
        return
    sw = bool(slot_flags[K9_SF_PRESENT, 1])
    need_rst = False
    for k in (0, 2, 3, 4, 5, 6):
        if bool(slot_flags[K9_SF_SEND, k]) and (not bool(slot_flags[K9_SF_EXT6, k])) and bool(slot_flags[K9_SF_NEED_RST, k]):
            need_rst = True
            break
    if (not need_rst) and sw and (not bool(slot_flags[K9_SF_EXT6, 1])) and bool(slot_flags[K9_SF_NEED_RST, 1]):
        need_rst = True
    if need_rst:
        if k9.u8[K9_U_INIT] != 0:
            k9_reset_njit(k9)
        return
    px, py, pz = head_pos[0], head_pos[1], head_pos[2]
    hw, hx, hy, hz = head_rot[0], head_rot[1], head_rot[2], head_rot[3]
    hn2 = hw * hw + hx * hx + hy * hy + hz * hz
    if not (
        math.isfinite(px)
        and math.isfinite(py)
        and math.isfinite(pz)
        and math.isfinite(hw)
        and math.isfinite(hx)
        and math.isfinite(hy)
        and math.isfinite(hz)
        and math.isfinite(hn2)
        and hn2 > 1e-24
    ):
        return
    lns = k9.i64[K9_I_LAST_NS]
    if lns == 0:
        k9.i64[K9_I_LAST_NS] = now_ns
        dt_s = 0.0
    else:
        rdt = (now_ns - lns) * 1e-9
        if rdt < 0.0:
            k9.i64[K9_I_LAST_NS] = now_ns
            dt_s = 0.0
            k9.f64[K9_F_CLK] += 1.0
        elif rdt < 1e-6:
            k9_apply_to_skeleton_njit(k9, bone_local_rot, bone_rot_offset, skel_pos_mask, extended_knee, from_ctrl_l, from_ctrl_r, om_mask, om_w7, om_y7)
            return
        else:
            k9.i64[K9_I_LAST_NS] = now_ns
            dt_s = rdt
            k9.f64[K9_F_CLK] += rdt
    finit = k9.u8[K9_U_INIT] != 0
    lsw = k9.u8[K9_U_LAST_SW] != 0
    is_gap = (not finit) or dt_s <= 0.0 or dt_s > GAP_RESET_S or (finit and lsw != sw)
    is_rc = (not is_gap) and (k9.u8[K9_U_PENDING_RC] != 0)
    k9.u8[K9_U_PENDING_RC] = np.uint8(0)
    sw_u = np.uint8(1 if sw else 0)
    k9.u8[K9_U_SW] = sw_u
    k9.u8[K9_U_LAST_SW] = sw_u
    hla = bool(slot_flags[K9_SF_PRESENT, 7])
    hra = bool(slot_flags[K9_SF_PRESENT, 8])
    k9.u8[K9_U_HAS_LA] = np.uint8(1 if hla else 0)
    k9.u8[K9_U_HAS_RA] = np.uint8(1 if hra else 0)
    k9.props12[0] = max(0.0, skel_offsets[0])
    k9.props12[1] = max(0.0, skel_offsets[1])
    k9.props12[2] = max(0.02, skel_offsets[2])
    k9.props12[3] = max(0.02, skel_offsets[3])
    k9.props12[4] = max(0.02, skel_offsets[5])
    k9.props12[5] = max(0.01, skel_offsets[6])
    k9.props12[6] = max(0.05, skel_offsets[8])
    k9.props12[7] = max(0.05, skel_offsets[15])
    k9.props12[8] = skel_offsets[14]
    k9.props12[9] = max(0.10, skel_offsets[9])
    k9.props12[10] = max(0.10, skel_offsets[10])
    k9.props12[11] = max(0.10, skel_offsets[16])
    _load_levers_njit(k9, sw, has_est, est_u9x6, est_e8_green)
    k9.hmd_v[0, 0], k9.hmd_v[0, 1], k9.hmd_v[0, 2] = px, py, pz
    qto_mat3_s(hw, hx, hy, hz, k9.hmd_v[1], 0)
    if has_neck:
        nw, nx, ny, nz = neck_rot[0], neck_rot[1], neck_rot[2], neck_rot[3]
        nn2 = nw * nw + nx * nx + ny * ny + nz * nz
        if math.isfinite(nw) and math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz) and math.isfinite(nn2) and nn2 > 1e-24:
            qto_mat3_s(nw, nx, ny, nz, k9.hmd_v[2], 0)
        else:
            k9.hmd_v[2, :] = k9.hmd_v[1, :]
    else:
        k9.hmd_v[2, :] = k9.hmd_v[1, :]
    k9.u8[K9_U_HMD_FRESH] = np.uint8(1 if head_fresh else 0)

    _pack_tracker_slot_njit(k9, 0, now_ns, slot_flags, slot_last_ns, slot_soft_age_ms, slot_hard_age_ms, slot_phys_rot, slot_adj_rot, slot_world_acc, ah_live, ah_yaw_rad9)
    if sw:
        _pack_tracker_slot_njit(k9, 1, now_ns, slot_flags, slot_last_ns, slot_soft_age_ms, slot_hard_age_ms, slot_phys_rot, slot_adj_rot, slot_world_acc, ah_live, ah_yaw_rad9)
    else:
        _copy_slot_njit(k9, 1, 0, False)
    for sl in (2, 3, 4, 5, 6):
        _pack_tracker_slot_njit(k9, sl, now_ns, slot_flags, slot_last_ns, slot_soft_age_ms, slot_hard_age_ms, slot_phys_rot, slot_adj_rot, slot_world_acc, ah_live, ah_yaw_rad9)
    if hla:
        _pack_tracker_slot_njit(k9, 7, now_ns, slot_flags, slot_last_ns, slot_soft_age_ms, slot_hard_age_ms, slot_phys_rot, slot_adj_rot, slot_world_acc, ah_live, ah_yaw_rad9)
    else:
        _copy_slot_njit(k9, 7, 2, True)
    if hra:
        _pack_tracker_slot_njit(k9, 8, now_ns, slot_flags, slot_last_ns, slot_soft_age_ms, slot_hard_age_ms, slot_phys_rot, slot_adj_rot, slot_world_acc, ah_live, ah_yaw_rad9)
    else:
        _copy_slot_njit(k9, 8, 2, True)

    _step_core_njit(0.0 if is_gap else dt_s, is_gap, is_rc, k9)
    k9.u8[K9_U_ACTIVE] = np.uint8(1)
    k9_apply_to_skeleton_njit(k9, bone_local_rot, bone_rot_offset, skel_pos_mask, extended_knee, from_ctrl_l, from_ctrl_r, om_mask, om_w7, om_y7)


def make_k9_state(enabled: bool = False) -> K9State:
    """Allocate and initialize a clean C-contiguous K9State."""
    u8 = np.zeros(K9_U_COUNT, dtype=np.uint8)
    u8[K9_U_ENABLED] = np.uint8(1 if enabled else 0)
    u8[K9_U_LAST_SW] = np.uint8(1)
    u8[K9_U_SW] = np.uint8(1)
    u8[K9_U_HAS_LA] = np.uint8(1)
    u8[K9_U_HAS_RA] = np.uint8(1)
    u8[K9_U_HMD_FRESH] = np.uint8(1)
    om_wy = np.zeros((2, 7), dtype=np.float64)
    om_wy[0, :] = 1.0
    in_head = np.zeros(11, dtype=np.float64)
    in_head[3] = 1.0
    in_head[7] = 1.0
    k9 = K9State(
        props12=DEF_PROPS_12.copy(),
        ue=np.zeros((9, 6), dtype=np.float64),
        hmd_v=np.zeros((3, 9), dtype=np.float64),
        icnt=np.zeros(9, dtype=np.int32),
        ien=np.zeros((9, 4, 2), dtype=np.int32),
        iu=np.zeros((9, 4, 3), dtype=np.float64),
        caw=np.zeros(27, dtype=np.float64),
        rmat=np.zeros((4, 81), dtype=np.float64),
        qbuf=np.zeros((3, 9, 4), dtype=np.float64),
        eff_q=np.zeros((9, 4), dtype=np.float64),
        weights=np.ones(9, dtype=np.float64),
        age2=np.zeros((2, 9), dtype=np.float64),
        c2_f=np.zeros((6, 249), dtype=np.float64),
        c2_m=np.zeros((7, 4), dtype=np.float64),
        s4_f=np.zeros((8, 111), dtype=np.float64),
        s4_m=np.zeros((3, 4), dtype=np.float64),
        lp_f=np.zeros((2, 242), dtype=np.float64),
        lp_t0=np.zeros(10, dtype=np.float64),
        li_f=np.zeros((2, 54), dtype=np.float64),
        li_t0=np.zeros(2, dtype=np.float64),
        sm_t=np.zeros((50, _SM_CAP), dtype=np.float64),
        sm_v=np.zeros((50, _SM_CAP), dtype=np.float64),
        sm_idx=np.zeros((50, 3), dtype=np.int32),
        sm_out=np.zeros(50, dtype=np.float64),
        pk_cur=np.zeros((2, 9), dtype=np.float64),
        dob_v=np.zeros((12, 27), dtype=np.float64),
        ns=np.zeros((11, 9), dtype=np.float64),
        nb=np.zeros((8, 9), dtype=np.bool_),
        oke=np.zeros(10, dtype=np.bool_),
        pvc7=np.zeros((2, 3), dtype=np.float64),
        f64=np.zeros(K9_F_COUNT, dtype=np.float64),
        i64=np.zeros(K9_I_COUNT, dtype=np.int64),
        u8=u8,
        in_q=np.zeros((2, 9, 4), dtype=np.float64),
        in_acc=np.zeros(27, dtype=np.float64),
        in_f9=np.zeros((3, 9), dtype=np.float64),
        in_flags=np.zeros((K9_SF_COUNT, 9), dtype=np.bool_),
        in_last_ns=np.zeros(9, dtype=np.int64),
        in_est_u=np.zeros((9, 6), dtype=np.float64),
        in_head=in_head,
        om_wy=om_wy,
        work1=np.empty((2, 1), dtype=np.float64),
        work3=np.empty((3, 3), dtype=np.float64),
        work5=np.empty((2, 5), dtype=np.float64),
        work9=np.empty((12, 9), dtype=np.float64),
        work10=np.empty((7, 10), dtype=np.float64),
        work27=np.empty((15, 27), dtype=np.float64),
        work30=np.empty((2, 30), dtype=np.float64),
        work81=np.empty((5, 81), dtype=np.float64),
    )
    k9_reset_njit(k9)
    return k9


# --- Thin Python Facade (Single Source of Truth: self.state: K9State) ---
def _extract_est_levers(est: Optional[Any], dst9x6: np.ndarray) -> tuple[bool, bool]:
    if est is None:
        return False, False
    cp = getattr(est, "copy_edge_u_for_disturbance_filter", None) or est.copyEdgeUForDisturbanceFilter
    ig = getattr(est, "is_edge_green", None) or est.isEdgeGreen
    for e in range(9):
        cp(e, dst9x6[e])
    return True, bool(ig(8))


class HighDisturbanceTrackerFilter:
    """Strictly causal 0 ms-lag dual-band multi-body SO(3) DOB-KF disturbance filter."""

    __slots__ = ("state",)

    def __init__(self, enabled: bool = False) -> None:
        self.state: K9State = make_k9_state(enabled=bool(enabled))

    def _get_en(self) -> bool:
        return bool(self.state.u8[K9_U_ENABLED] != 0)

    def _set_en(self, val: bool) -> None:
        v = bool(val)
        cur = bool(self.state.u8[K9_U_ENABLED] != 0)
        if cur != v:
            self.state.u8[K9_U_ENABLED] = np.uint8(1 if v else 0)
            if not v:
                k9_reset_njit(self.state)

    def _get_pcal(self) -> bool:
        return bool(self.state.u8[K9_U_PAUSED_CAL] != 0)

    def _set_pcal(self, val: bool) -> None:
        v = bool(val)
        cur = bool(self.state.u8[K9_U_PAUSED_CAL] != 0)
        if cur != v:
            self.state.u8[K9_U_PAUSED_CAL] = np.uint8(1 if v else 0)
            if v:
                k9_reset_njit(self.state)

    enabled = property(_get_en, _set_en)
    paused_for_calibration = pausedForCalibration = property(_get_pcal, _set_pcal)
    is_active = isActive = property(lambda self: bool(self.state.u8[K9_U_ACTIVE] != 0))
    latest_min_w = latestMinW = property(lambda self: float(self.state.f64[K9_F_MINW]))
    latest_damped_count = latestDampedCount = property(lambda self: int(self.state.i64[K9_I_DAMPED_COUNT]))
    latest_damped_slot = latestDampedSlot = property(lambda self: int(self.state.i64[K9_I_DAMPED_SLOT]))

    def reset(self) -> None:
        k9_reset_njit(self.state)

    def clear_damped_state(self) -> None:
        k9_clear_damped_njit(self.state)

    def on_yaw_or_recenter_reset(self) -> None:
        k9_reset_yaw_or_recenter_njit(self.state)

    def on_full_reset(self) -> None:
        k9_reset_full_njit(self.state)

    def on_yaw_reset(self) -> None:
        k9_reset_yaw_or_recenter_njit(self.state)

    def on_mounting_reset(self, yaw_reset_included: bool = False) -> None:
        k9_reset_mounting_njit(self.state, bool(yaw_reset_included))

    def on_recenter_shift(self) -> None:
        k9_reset_yaw_or_recenter_njit(self.state)

    def set_paused_for_tracking(self, paused: bool) -> None:
        k9_set_paused_tracking_njit(self.state, bool(paused))

    def on_unpause_tracking(self) -> None:
        k9_on_unpause_tracking_njit(self.state)

    def clear_slot_state(self, slot: int) -> None:
        k9_clear_slot_njit(self.state, int(slot))

    def on_tap_impulse(self, slot: int, hold_s: float = 1.5) -> None:
        k9_on_tap_impulse_njit(self.state, int(slot), float(hold_s))

    onTapImpulse = on_tap_impulse

    def is_slot_damped(self, slot: int) -> bool:
        return bool(k9_is_slot_damped_njit(self.state, int(slot)))

    def get_slot_weight(self, slot: int) -> float:
        return float(k9_get_slot_weight_njit(self.state, int(slot)))

    def get_lying_prob(self) -> float:
        return float(k9_get_lying_prob_njit(self.state))

    def is_slot_disturbed(self, slot: int) -> bool:
        return bool(k9_is_slot_disturbed_njit(self.state, int(slot)))

    def get_slot_disturbance_score(self, slot: int) -> float:
        return float(k9_get_slot_disturbance_score_njit(self.state, int(slot)))

    def _cp9(self, dst9: Any, src: Any) -> None:
        for k in range(min(9, len(dst9))):
            dst9[k] = float(src[k])

    def copy_weights(self, dst9: Any) -> None:
        self._cp9(dst9, self.state.weights)

    def copy_d_nodes(self, dst9: Any) -> None:
        self._cp9(dst9, np.maximum(self.state.ns[N_DF], self.state.ns[N_DM]))

    def copy_r_accs(self, dst9: Any) -> None:
        self._cp9(dst9, self.state.ns[N_SA])

    def copy_disturbance_scores(self, dst9: Any) -> None:
        k9 = self.state
        if (k9.u8[K9_U_ENABLED] != 0) and (k9.u8[K9_U_PAUSED_CAL] == 0):
            self._cp9(dst9, np.maximum(k9.ns[N_DF], k9.ns[N_DM]))
        else:
            for k in range(min(9, len(dst9))):
                dst9[k] = 0.0

    def copy_effective_slot_quat_wxyz(self, slot: int, out4: Any) -> None:
        if 0 <= slot < 9:
            eq = self.state.eff_q[slot]
            out4[0], out4[1], out4[2], out4[3] = float(eq[0]), float(eq[1]), float(eq[2]), float(eq[3])
        else:
            out4[0], out4[1], out4[2], out4[3] = 1.0, 0.0, 0.0, 0.0

    def get_effective_slot_quat(self, slot: int) -> Quaternion:
        if 0 <= slot < 9:
            eq = self.state.eff_q[slot]
            return Quaternion(float(eq[0]), float(eq[1]), float(eq[2]), float(eq[3]))
        return Quaternion.IDENTITY

    def get_resolved_slot_rotation(self, slot: int, fallback_tracker: Optional[Tracker], ah: Optional[Any] = None) -> Quaternion:
        if 0 <= slot < 9 and self.is_slot_damped(slot):
            return self.get_effective_slot_quat(slot)
        if fallback_tracker is None:
            return Quaternion.IDENTITY
        q = fallback_tracker.get_adjusted_rot(self.state.in_head[3:7])
        base = Quaternion(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        fn = (getattr(ah, "get_applied_yaw_rad", None) or getattr(ah, "getAppliedYawRad", None)) if ah is not None else None
        sw = bool(self.state.u8[K9_U_SW] != 0)
        yr = float(fn(0 if (slot == 1 and not sw) else slot)) if fn is not None else 0.0
        return (Quaternion(math.cos(0.5 * yr), 0.0, math.sin(0.5 * yr), 0.0) * base).unit() if abs(yr) > 1e-5 else base

    clearDampedState, onYawOrRecenterReset, clearSlotState = clear_damped_state, on_yaw_or_recenter_reset, clear_slot_state
    isSlotDamped, getSlotWeight, getLyingProb, isSlotDisturbed = is_slot_damped, get_slot_weight, get_lying_prob, is_slot_disturbed
    getSlotDisturbanceScore, copyWeights, copyDNodes, copyRAccs = get_slot_disturbance_score, copy_weights, copy_d_nodes, copy_r_accs
    copyDisturbanceScores, copyEffectiveSlotQuatWxyz, getEffectiveSlotQuat, getResolvedSlotRotation = (
        copy_disturbance_scores,
        copy_effective_slot_quat_wxyz,
        get_effective_slot_quat,
        get_resolved_slot_rotation,
    )

    def stepDirect(
        self,
        dtS: float,
        pHmd: Vector3,
        qHmd: Quaternion,
        qImu9: Sequence[Quaternion],
        aWorld9x3: Any,
        fresh9: Optional[Sequence[bool]] = None,
        hmdFresh: bool = True,
        hasSeparateWaistFlag: bool = True,
        hasLeftArmFlag: bool = True,
        hasRightArmFlag: bool = True,
        trackerPositionEstimator: Optional[Any] = None,
        proportions12: Optional[Sequence[float]] = None,
        ageMs9: Optional[Sequence[float]] = None,
        resetCounter: Optional[int] = None,
    ) -> None:
        k9 = self.state
        if (k9.u8[K9_U_ENABLED] == 0) or (k9.u8[K9_U_PAUSED_CAL] != 0):
            k9_clear_damped_njit(k9)
            return
        px, py, pz = (float(pHmd.x), float(pHmd.y), float(pHmd.z)) if hasattr(pHmd, "x") else (float(pHmd[0]), float(pHmd[1]), float(pHmd[2]))
        hw, hx, hy, hz = (float(qHmd.w), float(qHmd.x), float(qHmd.y), float(qHmd.z)) if hasattr(qHmd, "w") else (float(qHmd[0]), float(qHmd[1]), float(qHmd[2]), float(qHmd[3]))
        qin, awin, fin, agin = k9.in_q[0], k9.in_acc, k9.in_flags[0], k9.in_f9[0]
        if isinstance(qImu9, np.ndarray) and qImu9.shape == (9, 4):
            qin[:] = qImu9
        else:
            for k in range(9):
                qk = qImu9[k]
                if hasattr(qk, "w"):
                    qin[k, 0], qin[k, 1], qin[k, 2], qin[k, 3] = qk.w, qk.x, qk.y, qk.z
                else:
                    qin[k, 0], qin[k, 1], qin[k, 2], qin[k, 3] = qk[0], qk[1], qk[2], qk[3]
        if isinstance(aWorld9x3, np.ndarray):
            awin[:] = aWorld9x3.ravel()[:27]
        elif len(aWorld9x3) == 9:
            for k in range(9):
                r = aWorld9x3[k]
                awin[k * 3], awin[k * 3 + 1], awin[k * 3 + 2] = r[0], r[1], r[2]
        else:
            awin[:] = aWorld9x3[:27]
        fin[:] = True if fresh9 is None else fresh9[:9]
        agin[:] = 0.0 if ageMs9 is None else ageMs9[:9]
        has_est, e8_green = _extract_est_levers(trackerPositionEstimator, k9.in_est_u)
        has_props = proportions12 is not None and len(proportions12) >= 12
        props_in = np.asarray(proportions12[:12], dtype=np.float64) if has_props else k9.props12
        has_rc = resetCounter is not None
        rc_val = int(resetCounter) if has_rc else 0
        k9_step_direct_njit(
            k9,
            float(dtS),
            px,
            py,
            pz,
            hw,
            hx,
            hy,
            hz,
            qin,
            awin,
            fin,
            agin,
            bool(hmdFresh),
            bool(hasSeparateWaistFlag),
            bool(hasLeftArmFlag),
            bool(hasRightArmFlag),
            has_est,
            k9.in_est_u,
            e8_green,
            has_props,
            props_in,
            has_rc,
            rc_val,
        )

    step_direct = stepDirect

    def step(
        self,
        skeleton: HumanSkeleton,
        tracker_position_estimator: Optional[Any] = None,
        auto_heading: Optional[Any] = None,
        now_ns: Optional[int] = None,
        online_mounting: Optional[Any] = None,
    ) -> None:
        k9 = self.state
        if (k9.u8[K9_U_ENABLED] == 0) or (k9.u8[K9_U_PAUSED_CAL] != 0) or (k9.u8[K9_U_PAUSED_TRK] != 0) or skeleton.pause_tracking:
            k9_clear_damped_njit(k9)
            return
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        pt = skeleton.pos_trackers

        def _lv(t: Optional[Tracker]) -> Optional[Tracker]:
            return t if (t is not None and t.send_data) else None

        head, l_hip, l_wa, l_ch, l_uch = _lv(pt[1]), _lv(pt[6]), _lv(pt[5]), _lv(pt[4]), _lv(pt[3])
        pelvis = l_hip or l_wa or pt[6] or pt[5]
        chest = l_ch or l_uch or pt[4] or pt[3]
        l_th, r_th, l_sh, r_sh = pt[7], pt[8], pt[9], pt[10]
        sw = l_hip is not None and l_wa is not None
        fc_l = bool(skeleton.is_tracking_left_arm_from_controller)
        fc_r = bool(skeleton.is_tracking_right_arm_from_controller)
        l_ua = pt[15] if ((not fc_l) and pt[15] is not None and pt[15].send_data and (not pt[15].needs_reset)) else None
        r_ua = pt[16] if ((not fc_r) and pt[16] is not None and pt[16].send_data and (not pt[16].needs_reset)) else None

        head_valid = head is not None and head.has_pos and head.has_rot
        head_fresh = False
        if head_valid:
            k9.in_head[0:3] = head.pos
            head.get_adjusted_rot(k9.in_head[3:7])
            head_fresh = bool(head.send_data and (head.last_data_tick_ns <= 0 or (t_ns - head.last_data_tick_ns) * 1e-6 <= head.hard_packet_age_ms()))
        nk = pt[2]
        has_neck = bool(
            nk is not None
            and nk.send_data
            and (nk.last_data_tick_ns <= 0 or (t_ns - nk.last_data_tick_ns) * 1e-6 <= nk.hard_packet_age_ms())
        )
        if has_neck:
            nk.get_adjusted_rot(k9.in_head[7:11])

        s_flags, s_lns, s_f9 = k9.in_flags, k9.in_last_ns, k9.in_f9
        s_phys, s_adj, s_acc = k9.in_q[0], k9.in_q[1], k9.in_acc
        s_flags[:, :] = False
        slots = (pelvis, l_wa if sw else None, chest, l_th, r_th, l_sh, r_sh, l_ua, r_ua)
        imu_max_nom_dt = 0.0
        for sl in range(9):
            tr = slots[sl]
            if tr is None:
                continue
            s_flags[K9_SF_PRESENT, sl] = True
            s_flags[K9_SF_SEND, sl] = bool(tr.send_data)
            is_opt = bool(tr.is_external_6dof or not (tr.is_imu and tr.has_acc and (not tr.is_internal) and (not tr.is_computed) and (not tr.is_hmd)))
            atr = bool(tr.accel_polarity_trusted)
            s_flags[K9_SF_OPT, sl] = is_opt
            s_flags[K9_SF_EXT6, sl] = bool(tr.is_external_6dof)
            s_flags[K9_SF_NEED_RST, sl] = bool(tr.needs_reset)
            s_flags[K9_SF_ACC_TRUST, sl] = atr
            s_lns[sl] = int(tr.last_data_tick_ns)
            s_f9[0, sl] = float(tr.soft_packet_age_ms())
            s_f9[1, sl] = float(tr.hard_packet_age_ms())
            if sl < 7 and (sl != 1 or sw) and tr.send_data and (not is_opt):
                ndt_ms = float(getattr(tr, "nominal_data_interval_ms", 0.0))
                if ndt_ms <= 0.0:
                    tps_v = float(getattr(tr, "tps", 0.0))
                    if tps_v > 1.0:
                        ndt_ms = 1000.0 / tps_v
                if ndt_ms > 0.0:
                    ndt_s = ndt_ms * 1e-3
                    if ndt_s > imu_max_nom_dt:
                        imu_max_nom_dt = ndt_s
            tr.get_physics_rot(s_phys[sl])
            sa = tr.stay_aligned
            has_disp = (not is_opt) and sa is not None and (not getattr(sa, "hide_correction", True)) and getattr(sa, "yaw_correction_rad", 0.0) != 0.0
            s_flags[K9_SF_HAS_DISP, sl] = has_disp
            if has_disp:
                tr.get_adjusted_rot(s_adj[sl])
            if tr.send_data and (not is_opt) and atr:
                tr.get_world_adjusted_accel(s_acc[sl * 3 : sl * 3 + 3])
            else:
                s_acc[sl * 3 : sl * 3 + 3] = 0.0

        s_f9[2, :] = 0.0
        ah_live = False
        if auto_heading is not None:
            ah_live = bool((getattr(auto_heading, "is_applying_live", None) or getattr(auto_heading, "isApplyingLive", lambda: False))())
            if ah_live:
                fn_y = getattr(auto_heading, "get_applied_yaw_rad", None) or getattr(auto_heading, "getAppliedYawRad", lambda _: 0.0)
                for sl in range(9):
                    s_f9[2, sl] = float(fn_y(sl))
        om_yc_nz = False
        if online_mounting is not None:
            fn_yc = getattr(online_mounting, "get_yaw_comp_rad", None) or getattr(online_mounting, "getYawCompRad", None)
            if fn_yc is not None:
                for sl in range(7):
                    yc = float(fn_yc(sl))
                    if abs(yc) > 1e-5:
                        s_f9[2, sl] += yc
                        om_yc_nz = True
        eff_yaw_live = ah_live or om_yc_nz
        has_est, e8_green = _extract_est_levers(tracker_position_estimator, k9.in_est_u)
        om_mask = (
            int((getattr(online_mounting, "copy_mount_sin_cos7", None) or online_mounting.copyMountSinCos7)(k9.om_wy[0], k9.om_wy[1]))
            if online_mounting is not None
            else 0
        )
        pos_mask = 0
        for tp in range(3, 21):
            if pt[tp] is not None:
                pos_mask |= 1 << tp

        k9.f64[K9_F_IMU_DT] = imu_max_nom_dt
        k9_step_njit(
            k9,
            t_ns,
            bool(skeleton.pause_tracking),
            head_valid,
            head_fresh,
            k9.in_head[0:3],
            k9.in_head[3:7],
            has_neck,
            k9.in_head[7:11],
            s_flags,
            s_lns,
            s_f9[0],
            s_f9[1],
            s_phys,
            s_adj,
            s_acc,
            eff_yaw_live,
            s_f9[2],
            has_est,
            k9.in_est_u,
            e8_green,
            skeleton.offsets,
            skeleton.bone_local_rot,
            skeleton.bone_rot_offset,
            pos_mask,
            bool(skeleton.toggles[2]),
            fc_l,
            fc_r,
            om_mask,
            k9.om_wy[0],
            k9.om_wy[1],
        )

    def update(
        self,
        skeleton: HumanSkeleton,
        trackerPositionEstimator: Optional[Any] = None,
        autoHeading: Optional[Any] = None,
        nowNs: Optional[int] = None,
        onlineMounting: Optional[Any] = None,
    ) -> None:
        self.step(skeleton, trackerPositionEstimator, autoHeading, nowNs, onlineMounting)


__all__ = [
    "NUM_NODES",
    "NUM_KIN_EDGES",
    "NUM_VEL_EDGES",
    "DENORMAL_FLUSH_THRESH",
    "DEFAULT_POSE_DISAGREEMENT_GUARD_ENABLED",
    "R_CUR",
    "R_PREV",
    "R_TRUE",
    "R_EST",
    "Q_MEAS",
    "Q_EST",
    "Q_DISP",
    "N_BAD",
    "N_SF",
    "N_SM",
    "N_SA",
    "N_CM",
    "N_DF",
    "N_DM",
    "N_DA",
    "N_PJ",
    "N_OSC",
    "B_FRESH",
    "B_OPT",
    "B_UNTR",
    "B_DISP",
    "B_MUTE",
    "B_DZ",
    "B_QACT",
    "B_DAMP",
    "K9_F_CLK",
    "K9_F_LRST",
    "K9_F_PPHY",
    "K9_F_PLIE",
    "K9_F_TLIE",
    "K9_F_MINW",
    "K9_F_DT_NOM",
    "K9_F_IMU_DT",
    "K9_F_COUNT",
    "K9_I_LAST_NS",
    "K9_I_LAST_RC",
    "K9_I_DAMPED_COUNT",
    "K9_I_DAMPED_SLOT",
    "K9_I_COUNT",
    "K9_U_ENABLED",
    "K9_U_PAUSED_CAL",
    "K9_U_PAUSED_TRK",
    "K9_U_ACTIVE",
    "K9_U_INIT",
    "K9_U_PENDING_RC",
    "K9_U_HAS_RC",
    "K9_U_LAST_SW",
    "K9_U_SW",
    "K9_U_HAS_LA",
    "K9_U_HAS_RA",
    "K9_U_HMD_FRESH",
    "K9_U_INC_INIT",
    "K9_U_INC_SW",
    "K9_U_COUNT",
    "K9_SF_PRESENT",
    "K9_SF_SEND",
    "K9_SF_OPT",
    "K9_SF_EXT6",
    "K9_SF_NEED_RST",
    "K9_SF_ACC_TRUST",
    "K9_SF_HAS_DISP",
    "K9_SF_COUNT",
    "K9State",
    "make_k9_state",
    "flush_denormal",
    "k9_effective_crit2_fc_hz",
    "k9_step_njit",
    "k9_step_direct_njit",
    "k9_apply_to_skeleton_njit",
    "k9_clear_damped_njit",
    "k9_reset_njit",
    "k9_reset_full_njit",
    "k9_reset_yaw_or_recenter_njit",
    "k9_reset_mounting_njit",
    "k9_set_paused_tracking_njit",
    "k9_on_unpause_tracking_njit",
    "k9_clear_slot_njit",
    "k9_on_tap_impulse_njit",
    "k9_is_slot_damped_njit",
    "k9_is_slot_disturbed_njit",
    "k9_get_lying_prob_njit",
    "k9_get_slot_weight_njit",
    "k9_get_slot_disturbance_score_njit",
    "HighDisturbanceTrackerFilter",
    "get_k9_cfunc_addr",
]


# ---------------------------------------------------------------------------
# Lazy @cfunc(cache=True) C-ABI seam (zero eager compile at import time)
# ---------------------------------------------------------------------------

import threading as _seam_threading
from numba import carray as _seam_carray
from shark_py.shark.seam_abi import (
    K9_OP_CLEAR_DAMPED as _K9_OP_CLEAR_DAMPED,
    K9_OP_ON_RECENTER as _K9_OP_ON_RECENTER,
    K9_OP_STEP as _K9_OP_STEP,
    K9_PTR_OTPE_UHAT as _K9_P_UHAT,
    K9_PTR_SKEL_LROT as _K9_P_LROT,
    K9_PTR_SKEL_OFFSETS as _K9_P_OFFS,
    K9_PTR_SKEL_ROFF as _K9_P_ROFF,
    K9_PTR_TRK_POS as _K9_P_TRK_POS,
    K9_PTR_TRK_ROT as _K9_P_TRK_ROT,
    SEAM_MIN_TRK_SLOTS as _K9_MIN_TRK,
    SEAM_N_BONES as _K9_N_BONES,
    SEAM_N_OFFSETS as _K9_N_OFFS,
    SEAM_SL_HEAD as _K9_SL_HEAD,
    SIG_SEAM as _K9_SIG_SEAM,
    int_to_voidptr as _seam_i2p,
)

_K9_SEAM_ID_Q4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)


def _k9_cfunc_entry(ptrs, iargs, fargs):
    k9 = K9State(
        _seam_carray(_seam_i2p(ptrs[0]), (12,), np.float64),
        _seam_carray(_seam_i2p(ptrs[1]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[2]), (3, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[3]), (9,), np.int32),
        _seam_carray(_seam_i2p(ptrs[4]), (9, 4, 2), np.int32),
        _seam_carray(_seam_i2p(ptrs[5]), (9, 4, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[6]), (27,), np.float64),
        _seam_carray(_seam_i2p(ptrs[7]), (4, 81), np.float64),
        _seam_carray(_seam_i2p(ptrs[8]), (3, 9, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[9]), (9, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[10]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[11]), (2, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[12]), (6, 249), np.float64),
        _seam_carray(_seam_i2p(ptrs[13]), (7, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[14]), (8, 111), np.float64),
        _seam_carray(_seam_i2p(ptrs[15]), (3, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[16]), (2, 242), np.float64),
        _seam_carray(_seam_i2p(ptrs[17]), (10,), np.float64),
        _seam_carray(_seam_i2p(ptrs[18]), (2, 54), np.float64),
        _seam_carray(_seam_i2p(ptrs[19]), (2,), np.float64),
        _seam_carray(_seam_i2p(ptrs[20]), (50, 512), np.float64),
        _seam_carray(_seam_i2p(ptrs[21]), (50, 512), np.float64),
        _seam_carray(_seam_i2p(ptrs[22]), (50, 3), np.int32),
        _seam_carray(_seam_i2p(ptrs[23]), (50,), np.float64),
        _seam_carray(_seam_i2p(ptrs[24]), (2, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[25]), (12, 27), np.float64),
        _seam_carray(_seam_i2p(ptrs[26]), (11, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[27]), (8, 9), np.bool_),
        _seam_carray(_seam_i2p(ptrs[28]), (10,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[29]), (2, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[30]), (8,), np.float64),
        _seam_carray(_seam_i2p(ptrs[31]), (4,), np.int64),
        _seam_carray(_seam_i2p(ptrs[32]), (14,), np.uint8),
        _seam_carray(_seam_i2p(ptrs[33]), (2, 9, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[34]), (27,), np.float64),
        _seam_carray(_seam_i2p(ptrs[35]), (3, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[36]), (7, 9), np.bool_),
        _seam_carray(_seam_i2p(ptrs[37]), (9,), np.int64),
        _seam_carray(_seam_i2p(ptrs[38]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[39]), (11,), np.float64),
        _seam_carray(_seam_i2p(ptrs[40]), (2, 7), np.float64),
        _seam_carray(_seam_i2p(ptrs[41]), (2, 1), np.float64),
        _seam_carray(_seam_i2p(ptrs[42]), (3, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[43]), (2, 5), np.float64),
        _seam_carray(_seam_i2p(ptrs[44]), (12, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[45]), (7, 10), np.float64),
        _seam_carray(_seam_i2p(ptrs[46]), (15, 27), np.float64),
        _seam_carray(_seam_i2p(ptrs[47]), (2, 30), np.float64),
        _seam_carray(_seam_i2p(ptrs[48]), (5, 81), np.float64),
    )
    op = iargs[0]
    if op == _K9_OP_STEP:
        bm = iargs[2]
        trk_pos = _seam_carray(_seam_i2p(ptrs[_K9_P_TRK_POS]), (_K9_MIN_TRK, 3), np.float64)
        trk_rot = _seam_carray(_seam_i2p(ptrs[_K9_P_TRK_ROT]), (_K9_MIN_TRK, 4), np.float64)
        u_hat = _seam_carray(_seam_i2p(ptrs[_K9_P_UHAT]), (9, 6), np.float64)
        offs = _seam_carray(_seam_i2p(ptrs[_K9_P_OFFS]), (_K9_N_OFFS,), np.float64)
        lrot = _seam_carray(_seam_i2p(ptrs[_K9_P_LROT]), (_K9_N_BONES, 4), np.float64)
        roff = _seam_carray(_seam_i2p(ptrs[_K9_P_ROFF]), (_K9_N_BONES, 4), np.float64)
        k9_step_njit(
            k9, iargs[1], (bm & 1) != 0, (bm & 2) != 0, (bm & 4) != 0,
            trk_pos[_K9_SL_HEAD], trk_rot[_K9_SL_HEAD],
            False, _K9_SEAM_ID_Q4, k9.in_flags, k9.in_last_ns, k9.in_f9[0], k9.in_f9[1],
            k9.in_q[0], k9.in_q[1], k9.in_acc, (bm & 8) != 0, k9.in_f9[2],
            (bm & 16) != 0, u_hat, (bm & 32) != 0,
            offs, lrot, roff,
            iargs[3], (bm & 64) != 0, (bm & 128) != 0, (bm & 256) != 0,
            iargs[4], k9.om_wy[0], k9.om_wy[1],
        )
        return 0
    if op == _K9_OP_CLEAR_DAMPED:
        k9_clear_damped_njit(k9)
        return 0
    if op == _K9_OP_ON_RECENTER:
        k9_reset_yaw_or_recenter_njit(k9)
        return 0
    return -1


_K9_CFUNC = None
_K9_CFUNC_LOCK = _seam_threading.Lock()


def get_k9_cfunc_addr() -> int:
    """Lazily compile/load the K9 HighDisturbanceTrackerFilter @cfunc seam."""
    global _K9_CFUNC
    from numba.core import config as _nb_config
    if _nb_config.DISABLE_JIT:
        return 0
    cf = _K9_CFUNC
    if cf is None:
        with _K9_CFUNC_LOCK:
            cf = _K9_CFUNC
            if cf is None:
                from numba import cfunc as _nb_cfunc
                cf = _nb_cfunc(_K9_SIG_SEAM, nopython=True, cache=True)(_k9_cfunc_entry)
                _K9_CFUNC = cf
    return int(cf.address)
