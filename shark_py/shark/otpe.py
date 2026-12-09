"""Causal online 3D tracker strap offset estimator (SlimeVR OTPE @ 0b6adc1a4).

Compiled NamedTuple Architecture:
- OtpeState(NamedTuple): C-contiguous NumPy arrays only (zero Python objects).
- All hot kernels exported as @njit(nogil=True, cache=True).
- OnlineTrackerPositionEstimator is a thin Python facade owning self.state.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence

import numpy as np
from numba import njit

from . import ik_math
from .front_end_signal_bus import (
    FEB_F_W_HMD_EMA as _FEB_F_W_HMD_EMA,
    FEB_I_HMD_USABLE as _FEB_I_HMD_USABLE,
    compute_hmd_neck_pivot_njit as _bus_hmd_neck_njit,
    step_svf4_channel_range_njit as _bus_svf4_njit,
)
from .posture_and_standing import (
    PS_F_HMD_ROT_DPS as _PS_F_HMD_ROT_DPS,
    PS_F_HMD_SPD as _PS_F_HMD_SPD,
    PS_F_Y_STAND as _PS_F_Y_STAND,
    PS_I_STEP_SEQ as _PS_I_STEP_SEQ,
    PS_I_Y_STAND_N as _PS_I_Y_STAND_N,
    PS_U_HMD_LIVE as _PS_U_HMD_LIVE,
    PS_U_UPRIGHT_OTPE as _PS_U_UPRIGHT_OTPE,
)
from ..slimevr.human_skeleton import HumanSkeleton
from ..slimevr.math_quat import RAD_TO_DEG as _RAD_TO_DEG, clamp as _clamp_s, qangle_r_s, qmul_s, qto_mat3_s
from ..slimevr.tracker import Tracker, TrackerDataType

_LOG = logging.getLogger(__name__)

NUM_TRACKERS = 9
NUM_EDGES = 8
EDGE_HIP_CHEST_DIRECT = 8
TOTAL_EDGE_SLOTS = 9
CHANNELS_PER_TRACKER = 12

MAX_SAVED_LEVER_NORM_M = 0.45
MAX_SAVED_RADIAL_M = 0.30
MAX_LEVER_M = 0.45
MAX_AGE_MS = 50.0
MAX_DT_S = 0.15
FC_HZ = 3.0
COM_LP_FC_HZ = 0.90
COM_HP_FC_HZ = 0.25
COM_WARMUP_S = 2.0
WC = 2.0 * math.pi * FC_HZ
COM_LP_WC = 2.0 * math.pi * COM_LP_FC_HZ
COM_HP_WC = 2.0 * math.pi * COM_HP_FC_HZ
WC2 = WC * WC
COM_LP_WC2 = COM_LP_WC * COM_LP_WC
_MAX_ACC_SQ = 35.0 ** 2
_MAX_K_FROB_SQ = 250.0 ** 2
_VERIFY_MIN_Y_SQ = 0.20 ** 2
FTZ_THRESH = 1e-20

AUX_E8_POST_LOCK_GRACE_S = 5.0
E0_DISTURB_COOLDOWN_S = 0.60
E0_NON_UPRIGHT_WEIGHT = 0.25
RESET_WARMUP_S = 1.5
STALE_RECOVERY_WARMUP_S = 0.25

MIN_EDGE_K_FROB = 4.0
TORSO_K_FROB_MIN = 1.2
TORSO_CO_MOVE_K_MIN = 0.85
TORSO_K_FROB_FULL = 2.8

CAUCHY_FLOOR_MPS2 = 0.30
CAUCHY_EDGE_LEN_COEFF = 0.85
CAUCHY_Y_ALPHA = 0.25
ANAT_AXIAL_FRAC = 0.15
COLD_LAMBDA = 20.0
WARM_LAMBDA = 150.0

SIGMA_MIN_THRESH = 40.0
TORSO_SIGMA_MIN_THRESH = 16.0
TORSO_EIG1_MIN_THRESH = 22.0
TORSO_EIG3_MIN_THRESH = 80.0
STAB_THRESH_M = 0.008
STAB_WINDOW_S = 10.0
HIST_CAP = 16

BCLS_QUIET_K_FROB_MAX = 0.8
BCLS_MIN_QUIET_DT_S = 2.0
BCLS_DEFAULT_SIGMA_K = 0.045
BCLS_RAW_FLOOR_FRAC = 0.35
MOUNT_ROT_APPLY_MIN_DEG = 0.5
MOUNT_ROT_INVALIDATE_DEG = 75.0
STRAP_GAMMA_OVERWRITE_THRESH = 0.65

_BATCH_MIN_K_FROB = 2.0
_BATCH_WEAK_EIG_REF = 25.0
_BATCH_WEAK_EIG_POW = 1.5
_BATCH_BCLS_RAW_MIN = 12.0
_BATCH_BCLS_NOISE_MULT = 2.5

VERIFY_MIN_EXC_S = 3.0
VERIFY_MIN_Y2 = 1.5
VERIFY_MIN_EIG = 12.0
VERIFY_MAX_REL_RMS = 0.95
VERIFY_MAX_DU_M = 0.065
VERIFY_REL_DU_GATE_M = 0.055

SLIP_BOUT_EXC_S = 3.0
SLIP_BOUT_MIN_Y2 = 1.5
SLIP_BOUT_SEP_S = 10.0
SLIP_MAX_REL_RMS = 0.65
SLIP_MIN_REL_RMS_FOR_DU = 0.30
SLIP_MAX_DU_M = 0.090
SLIP_CONSECUTIVE_BOUTS = 2
M4A_EDGE_COUNT = 6  # E0..E5 only (E6/E7 arms & E8 excluded)
M4A_SHIFT_THRESH_M = 0.050
M4A_DISJOINT_SEP_S = 300.0
M4A_DISJOINT_TOL_S = 0.05
M4A_COS_THRESH = 0.70

# Scalar array indices for OtpeState.f64 (length 21)
(
    F_WARMUP,
    F_COM_WARMUP,
    F_STALE_HOLD,
    F_AUX_E8_REM,
    F_ELAPSED,
    F_NEXT_SOLVE,
    F_T_ACCUM,
    F_HMD_MAX_AGE,
    F_HMD_STALE,
    F_HMD_WARMUP,
    F_COM_STALE,
    F_HMD_ANC_CLK,
    F_HMD_SPD,
    F_HMD_ROT_DEG_S,
    F_HMD_INST_OMEGA,
    F_Y_STAND,
    F_Y_STEP_DWELL,
    F_Y_STEP_FROZEN,
    F_Y_STEP_SUM,
    F_E0_COOLDOWN,
    F_LAMBDA_PRIOR,
) = range(21)
OTPE_F64_LEN = 21

# Scalar array indices for OtpeState.i64 (length 27)
(
    I_N_UPDATES,
    I_USABLE_MASK,
    I_Y_STAND_N,
    I_Y_STEP_N,
    I_HIST_WRITE,
    I_HIST_COUNT,
    I_SVF_VALID,
    I_COM_VALID,
    I_SVF_INIT,
    I_HMD_INIT,
    I_COM_INIT,
    I_HAS_ANC,
    I_HAS_PREV_OMG,
    I_LOCKED_GREEN,
    I_PERSISTED,
    I_LOGGED_REJ,
    I_BG_HAS_CACHE,
    I_BG_EPOCH,
    I_MOUNT_EPOCH,
    I_LAST_BG_SEQ,
    I_MIN_BG_SEQ,
    I_LAST_TICK_NS,
    I_ONLINE_STRAP_VER,
    I_LAST_M4A_SEQ,
    I_PENDING_BG_REANCHOR_MASK,
    I_M4A_REANCHOR_COUNT,
    I_AUTOCAL_VERIFIED_MASK,
) = range(27)
OTPE_I64_LEN = 27

# Scalar array indices for OtpeState.u8 (length 9)
(
    U_ENABLED,
    U_WARM_STARTED,
    U_HAS_CLEAN_RESET,
    U_HAS_WAIST,
    U_HAS_LEFT_ARM,
    U_HAS_RIGHT_ARM,
    U_LAST_USE_ANAT,
    U_EXT_HMD_OFF_HEAD,
    U_EXT_E0_DISTURBED,
) = range(9)
OTPE_U8_LEN = 9

# Per-slot row indices for OtpeState.slot_f (5, 9) and slot_b (4, 9)
SF_STALE, SF_WARM, SF_MAX_AGE, SF_KFROB, SF_QDT = range(5)
SB_INIT, SB_FRESH, SB_USABLE, SB_EXCL = range(4)

# Per-edge row indices for OtpeState.edge_f (15, 9) and edge_b (6, 9)
# Note: edge_min_eig is a dedicated (9,) float64 array in OtpeState.
(
    EF_WDT,
    EF_LAM,
    EF_CLEN,
    EF_ONEIG,
    EF_STAB,
    EF_VY2,
    EF_VEXC,
    EF_VNEXT,
    EF_VRMS,
    EF_VDU,
    EF_VEIG,
    EF_SY2,
    EF_SEXC,
    EF_SCLK,
    EF_SNAP_MEIG,
) = range(15)
EB_GREEN, EB_VER, EB_VLOCK, EB_WARM, EB_SLIP, EB_CYAW = range(6)


class EdgeDef(NamedTuple):
    index: int
    parent: int
    child: int
    name: str


@dataclass(slots=True)
class EdgeStatusSnapshot:
    name: str
    green: bool
    min_eig: float
    stab_cm: float
    up: np.ndarray
    uc: np.ndarray


EdgeSnapshot = EdgeStatusSnapshot


@dataclass(slots=True)
class StrapSnapshot:
    enabled: bool
    warm_started: bool
    waiting_for_reset: bool
    all_green: bool
    n_green: int
    t_accum_s: float
    warmup_remaining_s: float
    edges: list[EdgeStatusSnapshot]
    suspected_slip_edges: list[str] = field(default_factory=list)


ROLE_NAMES = ("HIP", "WAIST", "CHEST", "L_THIGH", "R_THIGH", "L_SHIN", "R_SHIN", "L_UA", "R_UA")
EDGES = (
    EdgeDef(0, 0, 1, "HIP->WAIST"),
    EdgeDef(1, 1, 2, "WAIST->CHEST"),
    EdgeDef(2, 0, 3, "HIP->L_TH"),
    EdgeDef(3, 0, 4, "HIP->R_TH"),
    EdgeDef(4, 3, 5, "L_TH->L_SH"),
    EdgeDef(5, 4, 6, "R_TH->R_SH"),
    EdgeDef(6, 2, 7, "CH->L_UA"),
    EdgeDef(7, 2, 8, "CH->R_UA"),
)
EDGE_HIP_CHEST = EdgeDef(8, 0, 2, "HIP->CHEST")
ALL_EDGES = EDGES + (EDGE_HIP_CHEST,)
_EDGES_BY_NAME = {ed.name: ed for ed in ALL_EDGES}
EDGE_PARENT = np.array([ed.parent for ed in ALL_EDGES], dtype=np.int32)
EDGE_CHILD = np.array([ed.child for ed in ALL_EDGES], dtype=np.int32)


class OtpeState(NamedTuple):
    """Compiled C-contiguous state container for OTPE (zero Python objects)."""
    f64: np.ndarray           # (21,) float64 - F_* scalar fields
    i64: np.ndarray           # (27,) int64   - I_* scalar fields
    u8: np.ndarray            # (9,)  uint8   - U_* boolean/flag fields
    a_f: np.ndarray           # (27,) float64 - 9x3 filtered world accel
    k_f: np.ndarray           # (81,) float64 - 9x9 filtered d2R/dt2
    ah_f: np.ndarray          # (3,)  float64 - filtered HMD neck accel
    r_adj: np.ndarray         # (81,) float64 - 9x9 latest adjusted R
    p_hmd: np.ndarray         # (3,)  float64 - latest HMD position
    a_com_ch: np.ndarray      # (3,)  float64 - COM bandpass chest accel
    ah_com: np.ndarray        # (3,)  float64 - COM bandpass HMD accel
    k_com_ch: np.ndarray      # (9,)  float64 - COM bandpass chest K
    svf: np.ndarray           # (6, 108) float64 - causal 4th-order SVF state
    ph_svf: np.ndarray        # (6, 3)   float64 - HMD neck pos SVF state
    com: np.ndarray           # (8, 15)  float64 - COM LP+HP filter state
    slot_f: np.ndarray        # (5, 9) float64 - SF_* per-slot floats
    slot_b: np.ndarray        # (4, 9) bool_   - SB_* per-slot flags
    age_scr: np.ndarray       # (9,)   float64 - packet age scratch
    q_ktk: np.ndarray         # (9, 9) float64 - quiet K^T K accumulator
    sig_k: np.ndarray         # (9, 9) float64 - quiet K noise covariance
    gram: np.ndarray          # (9, 36) float64 - edge 6x6 Gram matrices
    rhs: np.ndarray           # (9, 6)  float64 - edge 6D RHS vectors
    u_nominal: np.ndarray     # (9, 6)  float64 - anatomical/minimax nominal
    u_minimax: np.ndarray     # (9, 6)  float64 - zero-radial minimax prior
    u_prior: np.ndarray       # (9, 6)  float64 - active MAP prior
    u_online_hat: np.ndarray  # (9, 6)  float64 - online-only estimate
    u_hat: np.ndarray         # (9, 6)  float64 - fused strap estimate
    u_arm_online: np.ndarray  # (2, 6)  float64 - cold heading arm online
    u_arm: np.ndarray         # (2, 6)  float64 - cold heading arm estimate
    arm_gr: np.ndarray        # (2, 43) float64 - cold arm Gram(36)+RHS(6)+wdt(1)
    edge_f: np.ndarray        # (15, 9) float64 - EF_* per-edge floats
    edge_min_eig: np.ndarray  # (9,)    float64 - fused per-edge min eigenvalue
    edge_b: np.ndarray        # (6, 9)  bool_   - EB_* per-edge flags
    slip_bad: np.ndarray      # (9,)    int32   - consecutive bad slip bouts
    b_stats: np.ndarray       # (9, 5, 16) float64 - bout 4x4 sufficient stats
    yaw_al: np.ndarray        # (9, 6)  float64 - online yaw alignment state
    bg_f: np.ndarray          # (9, 55) float64 - cached BgRef strap data
    bg_b: np.ndarray          # (9, 3)  bool_   - cached BgRef strap flags
    gram_ch: np.ndarray       # (9,)    float64 - chest-HMD 3x3 Gram
    rhs_ch: np.ndarray        # (3,)    float64 - chest-HMD 3D RHS
    u_ch_prior: np.ndarray    # (3,)    float64 - chest-HMD lever prior
    u_ch_hat: np.ndarray      # (3,)    float64 - chest-HMD lever estimate
    snap_e: np.ndarray        # (9, 6)  float64 - published heading edges
    snap_ch: np.ndarray       # (3,)    float64 - published heading chest lever
    last_mnt_q4: np.ndarray   # (9, 4)  float64 - last mount_fix*tpose_fix wxyz
    has_mnt: np.ndarray       # (9,)    bool_   - has captured mount quat
    mnt_dm9: np.ndarray       # (9, 9)  float64 - mount delta rot mat3
    mnt_ddeg: np.ndarray      # (9,)    float64 - mount delta angle deg
    mnt_dok: np.ndarray       # (9,)    bool_   - mount delta valid flag
    hist_t: np.ndarray        # (16,)       float64 - stability history times
    hist_u: np.ndarray        # (16, 9, 6)  float64 - stability history u_hat
    hmd_anc: np.ndarray       # (7,)        float64 - HMD live guard anchor
    prev_omg: np.ndarray      # (4,)        float64 - prev HMD quat for omega
    bones: np.ndarray         # (8,)        float64 - bone lengths + head/neck
    scratch: np.ndarray       # (54,)       float64 - rm(9)+ae(18)+ye(3)+bxp(12)+bxc(12)
    m4a_has_pending: np.ndarray  # (6,)     bool_   - Wave 4B M4a pending shift per edge
    m4a_pending_t1: np.ndarray   # (6,)     float64 - Wave 4B M4a first-window end time (s)
    m4a_pending_dv: np.ndarray   # (6, 6)   float64 - Wave 4B M4a first-window 3D shift vector


def _attr(obj: Any, s: str, c: str, d: Any = None) -> Any:
    return getattr(obj, c, d) if (v := getattr(obj, s, None)) is None else v


@njit(nogil=True, cache=True)
def _ftz(x: float) -> float:
    return 0.0 if abs(x) < FTZ_THRESH else x


@njit(nogil=True, cache=True)
def _g_eig(e: int) -> float:
    return TORSO_SIGMA_MIN_THRESH if (e == 0 or e == 1 or e == 8) else SIGMA_MIN_THRESH


@njit(nogil=True, cache=True)
def _e_act(e: int, hw: bool, hla: bool, hra: bool) -> bool:
    return hw if e < 2 else (True if e < 6 else (hla if e == 6 else (hra if e == 7 else (not hw))))


@njit(nogil=True, cache=True)
def otpe_is_edge_active_njit(otpe: OtpeState, e: int) -> bool:
    return _e_act(e, otpe.u8[U_HAS_WAIST] != 0, otpe.u8[U_HAS_LEFT_ARM] != 0, otpe.u8[U_HAS_RIGHT_ARM] != 0)


@njit(nogil=True, cache=True)
def otpe_is_edge_solved_njit(otpe: OtpeState, e: int) -> bool:
    return e == 8 or otpe_is_edge_active_njit(otpe, e)


@njit(nogil=True, cache=True)
def otpe_is_torso_leg_all_green_njit(otpe: OtpeState) -> bool:
    eb = otpe.edge_b
    hw = otpe.u8[U_HAS_WAIST] != 0
    return bool(
        (eb[EB_GREEN, 2] and not eb[EB_VER, 2])
        and (eb[EB_GREEN, 3] and not eb[EB_VER, 3])
        and (eb[EB_GREEN, 4] and not eb[EB_VER, 4])
        and (eb[EB_GREEN, 5] and not eb[EB_VER, 5])
        and ((eb[EB_GREEN, 0] and not eb[EB_VER, 0] and eb[EB_GREEN, 1] and not eb[EB_VER, 1]) if hw else (eb[EB_GREEN, 8] and not eb[EB_VER, 8]))
    )


@njit(nogil=True, cache=True)
def _topo_locked(eb: np.ndarray, hw: bool, hla: bool, hra: bool, sci: np.ndarray) -> bool:
    ag = (
        eb[EB_GREEN, 2]
        and eb[EB_GREEN, 3]
        and eb[EB_GREEN, 4]
        and eb[EB_GREEN, 5]
        and ((eb[EB_GREEN, 0] and eb[EB_GREEN, 1]) if hw else eb[EB_GREEN, 8])
        and ((not hla) or eb[EB_GREEN, 6])
        and ((not hra) or eb[EB_GREEN, 7])
    )
    av = (
        eb[EB_VER, 2]
        or eb[EB_VER, 3]
        or eb[EB_VER, 4]
        or eb[EB_VER, 5]
        or ((eb[EB_VER, 0] or eb[EB_VER, 1]) if hw else eb[EB_VER, 8])
        or (hla and eb[EB_VER, 6])
        or (hra and eb[EB_VER, 7])
    )
    return sci[I_LOCKED_GREEN] != 0 and ag and (not av)


@njit(nogil=True, cache=True)
def otpe_is_locked_green_njit(otpe: OtpeState) -> bool:
    return _topo_locked(
        otpe.edge_b,
        otpe.u8[U_HAS_WAIST] != 0,
        otpe.u8[U_HAS_LEFT_ARM] != 0,
        otpe.u8[U_HAS_RIGHT_ARM] != 0,
        otpe.i64,
    )


@njit(nogil=True, cache=True)
def otpe_get_expected_eye_height_njit(otpe: OtpeState) -> float:
    b = otpe.bones
    return _clamp_s(b[3] + b[4] + b[0] + b[2] + b[1] + b[7] + 0.02, 1.10, 2.20)


@njit(nogil=True, cache=True)
def otpe_copy_edge_u_for_disturbance_filter_njit(otpe: OtpeState, e: int, dst6: np.ndarray) -> None:
    if otpe.edge_b[EB_GREEN, e] or otpe.edge_b[EB_WARM, e]:
        for i in range(6):
            dst6[i] = otpe.u_hat[e, i]
        return
    if otpe.u8[U_HAS_CLEAN_RESET] == 0:
        al = 0.0
    else:
        al = min(
            _clamp_s((otpe.edge_min_eig[e] - 2.0) / 8.0, 0.0, 1.0),
            _clamp_s((otpe.edge_f[EF_WDT, e] - 1.0) / 2.0, 0.0, 1.0),
        )
    if al <= 0.0:
        for i in range(6):
            dst6[i] = otpe.u_minimax[e, i]
    elif al >= 1.0:
        for i in range(6):
            dst6[i] = otpe.u_hat[e, i]
    else:
        oma = 1.0 - al
        for i in range(6):
            dst6[i] = oma * otpe.u_minimax[e, i] + al * otpe.u_hat[e, i]


@njit(nogil=True, cache=True)
def otpe_copy_heading_snapshot_njit(otpe: OtpeState, dst_edges_9x6: np.ndarray, dst_u_ch3: np.ndarray) -> None:
    n_e = min(dst_edges_9x6.shape[0], 9)
    for e in range(n_e):
        for i in range(6):
            dst_edges_9x6[e, i] = otpe.snap_e[e, i]
    n_c = min(dst_u_ch3.shape[0], 3)
    for i in range(n_c):
        dst_u_ch3[i] = otpe.snap_ch[i]


@njit(nogil=True, cache=True)
def _clamp_v3(v: np.ndarray, off: int, mn: float) -> None:
    x, y, z = v[off], v[off + 1], v[off + 2]
    n = math.sqrt(x * x + y * y + z * z)
    if n > mn and n > 1e-12:
        s = mn / n
        v[off], v[off + 1], v[off + 2] = x * s, y * s, z * s


@njit(nogil=True, cache=True)
def _clamp_anat(e: int, u: np.ndarray, b: np.ndarray) -> None:
    if e == 0:
        u[1], u[4] = _clamp_s(u[1], -0.02, b[0]), min(u[4], 0.02)
    elif e == 1 or e == 8:
        u[1], u[4] = max(u[1], -0.02), min(u[4], -ANAT_AXIAL_FRAC * b[1])
    elif e == 4 or e == 5:
        u[1], u[4] = min(u[1], -ANAT_AXIAL_FRAC * b[3]), max(u[4], ANAT_AXIAL_FRAC * b[4])
    elif e == 2 or e == 3 or e == 6 or e == 7:
        u[4] = max(u[4], ANAT_AXIAL_FRAC * (b[3] if e < 4 else b[5]))
    _clamp_v3(u, 0, MAX_LEVER_M)
    _clamp_v3(u, 3, MAX_LEVER_M)


@njit(nogil=True, cache=True)
def _valid_geom(e: int, v0: float, v1: float, v2: float, v3: float, v4: float, v5: float) -> bool:
    if (
        (not math.isfinite(v0 + v1 + v2 + v3 + v4 + v5))
        or math.sqrt(v0 * v0 + v1 * v1 + v2 * v2) > MAX_SAVED_LEVER_NORM_M
        or math.sqrt(v3 * v3 + v4 * v4 + v5 * v5) > MAX_SAVED_LEVER_NORM_M
        or math.hypot(v0, v2) > MAX_SAVED_RADIAL_M
        or math.hypot(v3, v5) > MAX_SAVED_RADIAL_M
    ):
        return False
    if e == 1 or e == 8:
        return v4 < 0.0
    if e == 2 or e == 3 or e == 6 or e == 7:
        return v4 > 0.0
    if e == 4 or e == 5:
        return v1 < 0.0 and v4 > 0.0
    return True


@njit(nogil=True, cache=True)
def _within_nom_njit(
    u_nom: np.ndarray,
    bones: np.ndarray,
    e: int,
    v0: float,
    v1: float,
    v2: float,
    v3: float,
    v4: float,
    v5: float,
) -> bool:
    n0, n1, n2 = u_nom[e, 0], u_nom[e, 1], u_nom[e, 2]
    n3, n4, n5 = u_nom[e, 3], u_nom[e, 4], u_nom[e, 5]
    # Check radial (XZ) and axial (Y) deviations separately so realistic straps anywhere along
    # [0.10*L, 0.95*L] are accepted while radial YAML outliers are still rejected.
    drad_p = math.hypot(v0 - n0, v2 - n2)
    drad_c = math.hypot(v3 - n3, v5 - n5)
    dax_p = abs(v1 - n1)
    dax_c = abs(v4 - n4)
    max_rad_p = MAX_SAVED_RADIAL_M if (e == 6 or e == 7) else 0.16
    max_rad_c = 0.24 if (e == 1 or e == 8) else 0.16
    if e == 4 or e == 5:
        max_ax_p = max(0.24, 0.65 * bones[3])
        max_ax_c = max(0.24, 0.65 * bones[4])
    elif e == 2 or e == 3:
        max_ax_p = 0.24
        max_ax_c = max(0.24, 0.65 * bones[3])
    elif e == 6 or e == 7:
        max_ax_p = max(0.24, 0.65 * bones[1])
        max_ax_c = max(0.24, 0.65 * bones[5])
    elif e == 1 or e == 8:
        max_ax_p = 0.24
        max_ax_c = max(0.26, 0.65 * bones[1])
    else:
        max_ax_p = 0.24
        max_ax_c = 0.24
    return (
        drad_p <= max_rad_p
        and drad_c <= max_rad_c
        and dax_p <= max_ax_p
        and dax_c <= max_ax_c
    )


@njit(nogil=True, cache=True)
def _valid_saved_active_njit(otpe: OtpeState) -> bool:
    hw = otpe.u8[U_HAS_WAIST] != 0
    hla = otpe.u8[U_HAS_LEFT_ARM] != 0
    hra = otpe.u8[U_HAS_RIGHT_ARM] != 0
    uh = otpe.u_hat
    for e in range(9):
        if _e_act(e, hw, hla, hra):
            if not _valid_geom(e, uh[e, 0], uh[e, 1], uh[e, 2], uh[e, 3], uh[e, 4], uh[e, 5]):
                return False
    return True


@njit(nogil=True, cache=True)
def _fill_priors_njit(
    dst: np.ndarray,
    uc: float,
    ch: float,
    wa: float,
    hp: float,
    ul: float,
    ll: float,
    ua: float,
    hw: float,
    sw: float,
    anat: bool,
) -> None:
    wh, ws = 0.5 * hw, 0.5 * sw
    if not anat:
        lc = uc + ch
        dst[0, 0], dst[0, 1], dst[0, 2], dst[0, 3], dst[0, 4], dst[0, 5] = 0.0, 0.5 * hp, 0.0, 0.0, -0.5 * wa, 0.0
        dst[1, 0], dst[1, 1], dst[1, 2], dst[1, 3], dst[1, 4], dst[1, 5] = 0.0, 0.5 * wa, 0.0, 0.0, -0.5 * lc, 0.0
        dst[2, 0], dst[2, 1], dst[2, 2], dst[2, 3], dst[2, 4], dst[2, 5] = -wh, -0.5 * hp, 0.0, 0.0, 0.5 * ul, 0.0
        dst[3, 0], dst[3, 1], dst[3, 2], dst[3, 3], dst[3, 4], dst[3, 5] = wh, -0.5 * hp, 0.0, 0.0, 0.5 * ul, 0.0
        dst[4, 0], dst[4, 1], dst[4, 2], dst[4, 3], dst[4, 4], dst[4, 5] = 0.0, -0.5 * ul, 0.0, 0.0, 0.5 * ll, 0.0
        dst[5, 0], dst[5, 1], dst[5, 2], dst[5, 3], dst[5, 4], dst[5, 5] = 0.0, -0.5 * ul, 0.0, 0.0, 0.5 * ll, 0.0
        dst[6, 0], dst[6, 1], dst[6, 2], dst[6, 3], dst[6, 4], dst[6, 5] = -ws, 0.25 * lc, 0.0, 0.0, 0.5 * ua, 0.0
        dst[7, 0], dst[7, 1], dst[7, 2], dst[7, 3], dst[7, 4], dst[7, 5] = ws, 0.25 * lc, 0.0, 0.0, 0.5 * ua, 0.0
        dst[8, 0], dst[8, 1], dst[8, 2], dst[8, 3], dst[8, 4], dst[8, 5] = (
            0.0,
            min(0.40, 0.5 * (hp + wa)),
            0.0,
            0.0,
            -min(0.40, 0.5 * (wa + lc)),
            0.0,
        )
    else:
        lc = max(0.10, uc + ch)
        lw = max(0.05, wa)
        lh = max(0.02, hp)
        lt = max(0.10, ul)
        ls = max(0.10, ll)
        lu = max(0.10, ua)
        dst[0, 0], dst[0, 1], dst[0, 2], dst[0, 3], dst[0, 4], dst[0, 5] = 0.0, 0.032, -0.032, 0.0, -0.062, -0.025
        dst[1, 0], dst[1, 1], dst[1, 2], dst[1, 3], dst[1, 4], dst[1, 5] = 0.0, 0.5 * lw, -0.055, 0.0, -0.5 * lc, 0.115
        dst[2, 0], dst[2, 1], dst[2, 2], dst[2, 3], dst[2, 4], dst[2, 5] = -0.9 * wh, -0.065, -0.105, -0.015, 0.65 * lt, 0.040
        dst[3, 0], dst[3, 1], dst[3, 2], dst[3, 3], dst[3, 4], dst[3, 5] = 0.9 * wh, -0.065, -0.105, 0.015, 0.65 * lt, 0.040
        dst[4, 0], dst[4, 1], dst[4, 2], dst[4, 3], dst[4, 4], dst[4, 5] = -0.015, -0.26 * lt, 0.055, 0.0, 0.70 * ls, -0.045
        dst[5, 0], dst[5, 1], dst[5, 2], dst[5, 3], dst[5, 4], dst[5, 5] = 0.015, -0.26 * lt, 0.055, 0.0, 0.70 * ls, -0.045
        dst[6, 0], dst[6, 1], dst[6, 2], dst[6, 3], dst[6, 4], dst[6, 5] = -0.9 * ws, 0.22 * lc, 0.130, 0.055, 0.48 * lu, -0.025
        dst[7, 0], dst[7, 1], dst[7, 2], dst[7, 3], dst[7, 4], dst[7, 5] = 0.9 * ws, 0.22 * lc, 0.130, -0.055, 0.48 * lu, -0.025
        dst[8, 0], dst[8, 1], dst[8, 2], dst[8, 3], dst[8, 4], dst[8, 5] = (
            0.0,
            min(0.40, 0.5 * (lh + lw)),
            -0.080,
            0.0,
            -min(0.40, 0.62 * lc),
            0.100,
        )


def build_anat_cold_priors(
    upper_chest_len: float = 0.16,
    chest_len: float = 0.16,
    waist_len: float = 0.20,
    hip_len: float = 0.04,
    upper_leg_len: float = 0.42,
    lower_leg_len: float = 0.50,
    upper_arm_len: float = 0.26,
    hips_width: float = 0.26,
    shoulders_width: float = 0.35,
) -> np.ndarray:
    out = np.zeros((9, 6), np.float64)
    _fill_priors_njit(
        out,
        float(upper_chest_len),
        float(chest_len),
        float(waist_len),
        float(hip_len),
        float(upper_leg_len),
        float(lower_leg_len),
        float(upper_arm_len),
        float(hips_width),
        float(shoulders_width),
        True,
    )
    return out


def is_valid_saved_strap_offsets(offsets: Optional[Mapping[str, Sequence[float]]]) -> bool:
    if (
        not offsets
        or any(k not in _EDGES_BY_NAME for k in offsets)
        or not all(EDGES[i].name in offsets for i in (2, 3, 4, 5))
        or not ((EDGES[0].name in offsets and EDGES[1].name in offsets) or EDGE_HIP_CHEST.name in offsets)
    ):
        return False
    return all(
        len(v) == 6 and _valid_geom(_EDGES_BY_NAME[k].index, *(float(v[i]) for i in range(6)))
        for k, v in offsets.items()
    )


@njit(nogil=True, cache=True)
def _sync_snap_meig(otpe: OtpeState) -> None:
    """Mirror Kotlin OnlineTrackerPositionEstimator.lastSnapshot.edges[*].minEig."""
    for e in range(9):
        otpe.edge_f[EF_SNAP_MEIG, e] = otpe.edge_min_eig[e]


@njit(nogil=True, cache=True)
def _pub_snap(otpe: OtpeState) -> None:
    eb = otpe.edge_b
    for e in range(9):
        if (e == 6 or e == 7) and (not eb[EB_WARM, e]):
            ai = e - 6
            for i in range(6):
                otpe.snap_e[e, i] = otpe.u_arm[ai, i]
        else:
            for i in range(6):
                otpe.snap_e[e, i] = otpe.u_hat[e, i]
    for i in range(3):
        otpe.snap_ch[i] = otpe.u_ch_hat[i]


@njit(nogil=True, cache=True)
def _clear_m4a_state_njit(otpe: OtpeState) -> None:
    otpe.i64[I_LAST_M4A_SEQ] = -1
    otpe.m4a_has_pending[:] = False
    otpe.m4a_pending_t1[:] = 0.0
    otpe.m4a_pending_dv[:, :] = 0.0
    otpe.i64[I_PENDING_BG_REANCHOR_MASK] = 0


@njit(nogil=True, cache=True)
def _clear_m4a_state_for_edge_njit(otpe: OtpeState, e: int) -> None:
    if 0 <= e < M4A_EDGE_COUNT:
        otpe.m4a_has_pending[e] = False
        otpe.m4a_pending_t1[e] = 0.0
        otpe.m4a_pending_dv[e, :] = 0.0
        otpe.i64[I_PENDING_BG_REANCHOR_MASK] &= ~(1 << e)


@njit(nogil=True, cache=True)
def _clear_bout_yaw_njit(otpe: OtpeState, e: int) -> None:
    ef = otpe.edge_f
    ef[EF_VY2, e] = 0.0
    ef[EF_VEXC, e] = 0.0
    ef[EF_VNEXT, e] = 0.0
    ef[EF_VRMS, e] = math.nan
    ef[EF_VDU, e] = math.nan
    ef[EF_VEIG, e] = math.nan
    ef[EF_SY2, e] = 0.0
    ef[EF_SEXC, e] = 0.0
    ef[EF_SCLK, e] = -1e9
    otpe.slip_bad[e] = 0
    otpe.edge_b[EB_SLIP, e] = False
    otpe.edge_b[EB_CYAW, e] = False
    otpe.b_stats[e, :, :] = 0.0
    otpe.yaw_al[e, 0] = 1.0
    otpe.yaw_al[e, 1] = 0.0
    otpe.yaw_al[e, 2] = 0.0
    otpe.yaw_al[e, 3] = 0.0
    otpe.yaw_al[e, 4] = 0.0
    otpe.yaw_al[e, 5] = 0.0


@njit(nogil=True, cache=True)
def _reset_edge_njit(otpe: OtpeState, e: int) -> None:
    otpe.gram[e, :] = 0.0
    otpe.rhs[e, :] = 0.0
    otpe.edge_f[EF_WDT, e] = 0.0
    otpe.edge_f[EF_LAM, e] = COLD_LAMBDA
    otpe.edge_b[:, e] = False
    otpe.edge_f[EF_ONEIG, e] = 0.0
    otpe.edge_min_eig[e] = 0.0
    otpe.edge_f[EF_STAB, e] = 999.0
    otpe.bg_b[e, :] = False
    otpe.bg_f[e, 54] = 0.0
    _clear_m4a_state_for_edge_njit(otpe, e)
    _clear_bout_yaw_njit(otpe, e)
    for i in range(6):
        v = otpe.u_nominal[e, i]
        otpe.u_prior[e, i] = v
        otpe.u_online_hat[e, i] = v
        otpe.u_hat[e, i] = v
    if e == 6 or e == 7:
        ai = e - 6
        otpe.arm_gr[ai, :] = 0.0
        for i in range(6):
            vm = otpe.u_minimax[e, i]
            otpe.u_arm_online[ai, i] = vm
            otpe.u_arm[ai, i] = vm


@njit(nogil=True, cache=True)
def _bout_gr(bs: np.ndarray, c: float, s: float, g6: np.ndarray, r6: np.ndarray, wr: bool) -> None:
    b0 = bs[0].reshape((4, 4))
    b1 = bs[1].reshape((4, 4))
    m = (bs[2] + c * bs[3] + s * bs[4]).reshape((4, 4))
    g = g6.reshape((6, 6))
    g[:3, :3] = b0[1:, 1:]
    g[3:, 3:] = b1[1:, 1:]
    g[:3, 3:] = -m[1:, 1:]
    g[3:, :3] = -m[1:, 1:].T
    if wr:
        r6[:3] = m[1:, 0] - b0[1:, 0]
        r6[3:] = m[0, 1:] - b1[0, 1:]


@njit(nogil=True, cache=True)
def _bout_r2(bs: np.ndarray, c: float, s: float, u: np.ndarray) -> float:
    vp = np.empty(4, np.float64)
    vc = np.empty(4, np.float64)
    vp[0], vp[1], vp[2], vp[3] = 1.0, u[0], u[1], u[2]
    vc[0], vc[1], vc[2], vc[3] = 1.0, u[3], u[4], u[5]
    return max(
        0.0,
        float(
            vp @ bs[0].reshape((4, 4)) @ vp
            + vc @ bs[1].reshape((4, 4)) @ vc
            - 2.0 * (vp @ (bs[2] + c * bs[3] + s * bs[4]).reshape((4, 4)) @ vc)
        ),
    )


@njit(nogil=True, cache=True)
def _bout_innov(
    e: int,
    min_y2: float,
    bs: np.ndarray,
    u_nom: np.ndarray,
    u_cur: np.ndarray,
    bones: np.ndarray,
    g_e: np.ndarray,
    r_e: np.ndarray,
    ef: np.ndarray,
) -> tuple[bool, float, float, float, float, float]:
    g6 = np.empty(36, np.float64)
    r6 = np.empty(6, np.float64)
    m6 = np.empty(36, np.float64)
    l6 = np.empty(36, np.float64)
    wk = np.empty(36, np.float64)
    eigs = np.empty(6, np.float64)
    rhs6 = np.empty(6, np.float64)
    x6 = np.empty(6, np.float64)
    bu6 = np.empty(6, np.float64)
    vp = np.empty(4, np.float64)
    vc = np.empty(4, np.float64)
    b3 = bs[3].reshape((4, 4))
    b4 = bs[4].reshape((4, 4))
    bo, bc, bs_v = math.inf, 1.0, 0.0
    for sd in range(2):
        us = u_nom if sd == 0 else u_cur
        vp[0], vp[1], vp[2], vp[3] = 1.0, us[0], us[1], us[2]
        vc[0], vc[1], vc[2], vc[3] = 1.0, us[3], us[4], us[5]
        a0, b0 = float(vp @ b3 @ vc), float(vp @ b4 @ vc)
        n0 = math.hypot(a0, b0)
        c, s = (a0 / n0, b0 / n0) if n0 > 1e-9 else (1.0, 0.0)
        for _ in range(4):
            _bout_gr(bs, c, s, g6, r6, True)
            m6[:] = g6
            m6[0::7] += COLD_LAMBDA
            rhs6[:] = r6 + COLD_LAMBDA * u_nom
            if ik_math.solve_spd_cholesky(6, m6, rhs6, x6, l6, 1e-12):
                bu6[:] = x6
            else:
                bu6[:] = u_nom
            _clamp_anat(e, bu6, bones)
            vp[1], vp[2], vp[3] = bu6[0], bu6[1], bu6[2]
            vc[1], vc[2], vc[3] = bu6[3], bu6[4], bu6[5]
            a1, b1 = float(vp @ b3 @ vc), float(vp @ b4 @ vc)
            n1 = math.hypot(a1, b1)
            if n1 > 1e-9:
                c, s = a1 / n1, b1 / n1
        obj = _bout_r2(bs, c, s, bu6) + COLD_LAMBDA * float(np.sum((bu6 - u_nom) ** 2))
        if obj < bo:
            bo, bc, bs_v = obj, c, s
    th = math.atan2(bs_v, bc)
    ch, sh = math.cos(th), math.sin(th)
    ay2 = max(0.0, bs[0, 0] + bs[1, 0] - 2.0 * (bs[2, 0] + ch * bs[3, 0] + sh * bs[4, 0]))
    if ay2 < min_y2:
        return False, 0.0, 0.0, 0.0, 1.0, 0.0
    _bout_gr(bs, ch, sh, g6, r6, False)
    me = max(0.0, eigs[0]) if ik_math.cyclic_jacobi_symmetric(6, g6, 0, eigs, wk, None, True, 20) != 0 else 0.0
    if me < VERIFY_MIN_EIG:
        return False, 0.0, 0.0, 0.0, 1.0, 0.0
    rrms = math.sqrt(_bout_r2(bs, ch, sh, u_cur) / ay2)
    _bout_gr(bs, ch, sh, g6, r6, True)
    m6[:] = g6
    m6[0::7] += COLD_LAMBDA
    rhs6[:] = r6 - g6.reshape((6, 6)) @ u_cur
    ik_math.solve_spd_cholesky(6, m6, rhs6, x6, l6, 1e-12)
    du = max(
        math.sqrt(x6[0] * x6[0] + x6[1] * x6[1] + x6[2] * x6[2]),
        math.sqrt(x6[3] * x6[3] + x6[4] * x6[4] + x6[5] * x6[5]),
    )
    m6[:] = g6
    m6[0::7] += COLD_LAMBDA
    rhs6[:] = r6 + COLD_LAMBDA * u_nom
    rr_bu = 999.0
    if ik_math.solve_spd_cholesky(6, m6, rhs6, bu6, l6, 1e-12) and np.all(np.isfinite(bu6)):
        _clamp_anat(e, bu6, bones)
        rr_bu = math.sqrt(_bout_r2(bs, ch, sh, bu6) / ay2)
    bs[:, :] = 0.0
    if rr_bu <= VERIFY_MAX_REL_RMS:
        sc_g = min(1.0, VERIFY_MIN_EIG / max(me, VERIFY_MIN_EIG))
        g_e[:], r_e[:], ef[EF_WDT, e] = sc_g * g6, sc_g * r6, VERIFY_MIN_EXC_S
    else:
        g_e[:], r_e[:], ef[EF_WDT, e] = 0.0, 0.0, 0.0
    return True, rrms, du, me, ch, sh


@njit(nogil=True, cache=True)
def _bcls(p: int, c: int, g36: np.ndarray, w: float, sk: np.ndarray, out: np.ndarray, mat: bool) -> None:
    wk = np.empty(36, np.float64)
    eigs = np.empty(6, np.float64)
    if w <= 1e-6:
        if mat:
            out[:] = g36
        elif ik_math.cyclic_jacobi_symmetric(6, g36, 0, eigs, wk, None, True, 20) != 0:
            out[:6] = np.maximum(0.0, eigs)
        else:
            out[:6] = 0.0
        return
    bias = np.zeros(36, np.float64)
    b6 = bias.reshape((6, 6))
    b6[:3, :3] = w * sk[p].reshape((3, 3))
    b6[3:, 3:] = w * sk[c].reshape((3, 3))
    if mat:
        mr = eigs[0] if ik_math.cyclic_jacobi_symmetric(6, g36, 0, eigs, wk, None, True, 20) != 0 else 0.0
        mb = eigs[5] if ik_math.cyclic_jacobi_symmetric(6, bias, 0, eigs, wk, None, True, 20) != 0 else 0.0
        if mr <= 2.0 * mb:
            out[:] = g36
            return
    v36 = np.empty(36, np.float64)
    if ik_math.cyclic_jacobi_symmetric(6, g36 - bias, 0, eigs, wk, v36, True, 20) == 0:
        if mat:
            out[:] = g36
        else:
            out[:6] = 0.0
        return
    vm = v36.reshape((6, 6))
    rd = np.maximum(0.0, np.sum(vm * (g36.reshape((6, 6)) @ vm), axis=0))
    if mat:
        m = (vm * np.maximum(eigs, BCLS_RAW_FLOOR_FRAC * rd)) @ vm.T
        out[:] = (0.5 * (m + m.T)).ravel()
    else:
        out[:6] = np.minimum(np.maximum(eigs, 0.0), rd)
        out[:6].sort()


@njit(nogil=True, cache=True)
def _fuse_bg(otpe: OtpeState, e: int) -> None:
    ep = otpe.i64[I_MOUNT_EPOCH]
    sci = otpe.i64
    bgf = otpe.bg_f
    bgb = otpe.bg_b
    ef = otpe.edge_f
    eb = otpe.edge_b
    if not (
        e != 6
        and e != 7
        and sci[I_BG_HAS_CACHE] != 0
        and sci[I_BG_EPOCH] == ep
        and bgb[e, 0]
        and bgf[e, 54] >= _g_eig(e)
        and (not eb[EB_SLIP, e])
        and (not eb[EB_VER, e])
    ):
        for i in range(6):
            otpe.u_hat[e, i] = otpe.u_online_hat[e, i]
        otpe.edge_min_eig[e] = ef[EF_ONEIG, e]
        if (e == 6 or e == 7) and (not eb[EB_WARM, e]):
            ai = e - 6
            for i in range(6):
                otpe.u_arm[ai, i] = otpe.u_arm_online[ai, i]
        return
    elv = max(0.0, ef[EF_ONEIG, e])
    ur = bool(eb[EB_WARM, e] and bgb[e, 1])
    leg = 2 <= e <= 5
    bsc = 1.0
    won = max(elv, WARM_LAMBDA) if ur else (max(elv, 15.0) if e == 0 else (max(elv, 20.0) if leg else elv))
    if leg and elv >= SIGMA_MIN_THRESH:
        md = bgf[e, 54]
        for i in range(6):
            d = bgf[e, 6 + i * 7]
            if math.isfinite(d) and d > md:
                md = d
        if md > 0.5 * elv:
            bsc = (0.5 * elv) / md
    gb = bgf[e, 6:42].reshape((6, 6))
    gs = 0.5 * (gb + gb.T) * bsc
    m6 = gs.ravel().copy()
    m6[0::7] += won + 1e-4
    r6 = won * otpe.u_online_hat[e] + (bgf[e, 42:48] * bsc if ur else gs @ bgf[e, 0:6])
    s6 = np.empty(6, np.float64)
    l6 = np.empty(36, np.float64)
    if ik_math.solve_spd_cholesky(6, m6, r6, s6, l6, 1e-12) and np.all(np.isfinite(s6)):
        _clamp_anat(e, s6, otpe.bones)
        for i in range(6):
            otpe.u_hat[e, i] = s6[i]
        otpe.edge_min_eig[e] = elv + bgf[e, 54] * bsc
    else:
        for i in range(6):
            otpe.u_hat[e, i] = otpe.u_online_hat[e, i]
        otpe.edge_min_eig[e] = ef[EF_ONEIG, e]


@njit(nogil=True, cache=True)
def _relearn(otpe: OtpeState, e: int, ch: float, sh: float) -> None:
    eb = otpe.edge_b
    ef = otpe.edge_f
    eb[EB_VER, e] = False
    eb[EB_VLOCK, e] = False
    eb[EB_GREEN, e] = False
    eb[EB_WARM, e] = False
    eb[EB_CYAW, e] = True
    ef[EF_ONEIG, e], otpe.edge_min_eig[e], ef[EF_STAB, e], ef[EF_LAM, e] = 0.0, 0.0, 999.0, COLD_LAMBDA
    otpe.bg_b[e, :], otpe.bg_f[e, 54] = False, 0.0
    _clear_m4a_state_for_edge_njit(otpe, e)
    otpe.u_prior[e, :] = otpe.u_nominal[e, :]
    otpe.u_online_hat[e, :] = otpe.u_nominal[e, :]
    otpe.u_hat[e, :] = otpe.u_nominal[e, :]
    if ef[EF_WDT, e] > 0.0:
        m6 = otpe.gram[e].copy()
        m6[0::7] += COLD_LAMBDA
        s6, l6 = np.empty(6, np.float64), np.empty(36, np.float64)
        if ik_math.solve_spd_cholesky(6, m6, otpe.rhs[e] + COLD_LAMBDA * otpe.u_nominal[e], s6, l6, 1e-12) and np.all(np.isfinite(s6)):
            _clamp_anat(e, s6, otpe.bones)
            otpe.u_online_hat[e, :] = s6
            otpe.u_hat[e, :] = s6
        else:
            otpe.gram[e, :], otpe.rhs[e, :], ef[EF_WDT, e] = 0.0, 0.0, 0.0
    if e == 6 or e == 7:
        ai = e - 6
        for i in range(6):
            vm = otpe.u_minimax[e, i]
            otpe.u_arm_online[ai, i] = vm
            otpe.u_arm[ai, i] = vm
        otpe.arm_gr[ai, :] = 0.0
    if ch < 0.97815:
        otpe.yaw_al[e, 0] = ch
        otpe.yaw_al[e, 1] = sh
        otpe.yaw_al[e, 2] = 4.0 * ch
        otpe.yaw_al[e, 3] = 4.0 * sh
        otpe.yaw_al[e, 4] = 4.0
        otpe.yaw_al[e, 5] = 4.0
    else:
        otpe.yaw_al[e, 0] = 1.0
        otpe.yaw_al[e, 1] = 0.0
        otpe.yaw_al[e, 2] = 0.0
        otpe.yaw_al[e, 3] = 0.0
        otpe.yaw_al[e, 4] = 0.0
        otpe.yaw_al[e, 5] = 0.0
    otpe.i64[I_ONLINE_STRAP_VER] += 1
    _pub_snap(otpe)


@njit(nogil=True, cache=True)
def _svf4(svf: np.ndarray, i0: int, i1: int, a: float, e: float) -> None:
    _bus_svf4_njit(svf, i0, i1, a, e)


@njit(nogil=True, cache=True)
def _hmd_neck(hq: bool, qw: float, qx: float, qy: float, qz: float, ph: np.ndarray, bn: np.ndarray, rm: np.ndarray, out: np.ndarray) -> None:
    _bus_hmd_neck_njit(hq, qw, qx, qy, qz, ph, bn[6], bn[7], rm, out)


@njit(nogil=True, cache=True)
def _seed_com(otpe: OtpeState, pack: bool) -> None:
    svf = otpe.svf
    phs = otpe.ph_svf
    com = otpe.com
    if pack:
        for i in range(3):
            v = svf[0, 24 + i]
            com[0, i] = v if math.isfinite(v) else 0.0
            com[0, 3 + i] = phs[0, i]
        for i in range(9):
            com[0, 6 + i] = svf[0, 27 + i]
    for r in range(1, 6):
        for i in range(15):
            com[r, i] = com[0, i]
    for i in range(3):
        com[6, i] = com[0, i]
    for i in range(3, 15):
        com[6, i] = 0.0
    com[7, :] = 0.0
    otpe.a_com_ch[:] = 0.0
    otpe.ah_com[:] = 0.0
    otpe.k_com_ch[:] = 0.0
    otpe.i64[I_COM_INIT] = 1
    otpe.i64[I_COM_VALID] = 0
    otpe.f64[F_COM_STALE] = 0.0
    otpe.f64[F_COM_WARMUP] = COM_WARMUP_S


@njit(nogil=True, cache=True)
def _reset_filt(otpe: OtpeState, ws: float) -> None:
    sci = otpe.i64
    scf = otpe.f64
    sci[I_SVF_INIT] = 0
    sci[I_SVF_VALID] = 0
    sci[I_USABLE_MASK] = 0
    sci[I_COM_VALID] = 0
    sci[I_COM_INIT] = 0
    sci[I_HMD_INIT] = 0
    sci[I_HAS_ANC] = 0
    sci[I_HAS_PREV_OMG] = 0
    sci[I_Y_STEP_N] = 0
    scf[F_COM_STALE] = 0.0
    scf[F_STALE_HOLD] = 0.0
    scf[F_HMD_STALE] = 0.0
    scf[F_HMD_WARMUP] = 0.0
    scf[F_HMD_SPD] = 0.0
    scf[F_HMD_ROT_DEG_S] = 0.0
    scf[F_HMD_INST_OMEGA] = 0.0
    scf[F_Y_STEP_DWELL] = 0.0
    scf[F_Y_STEP_FROZEN] = 0.0
    scf[F_Y_STEP_SUM] = 0.0
    scf[F_WARMUP] = ws
    scf[F_COM_WARMUP] = COM_WARMUP_S
    otpe.slot_f[SF_STALE, :] = 0.0
    otpe.slot_f[SF_WARM, :] = 0.0
    otpe.slot_b[SB_INIT, :] = False
    otpe.slot_b[SB_EXCL, :] = False
    otpe.r_adj[:] = 0.0
    otpe.a_com_ch[:] = 0.0
    otpe.ah_com[:] = 0.0
    otpe.k_com_ch[:] = 0.0


@njit(nogil=True, cache=True)
def _accum_g6(ae: np.ndarray, ye: np.ndarray, u: np.ndarray, dsc: float, sdt: float, g: np.ndarray, r: np.ndarray) -> float:
    d0 = ye[0] - (ae[0] * u[0] + ae[1] * u[1] + ae[2] * u[2] + ae[3] * u[3] + ae[4] * u[4] + ae[5] * u[5])
    d1 = ye[1] - (ae[6] * u[0] + ae[7] * u[1] + ae[8] * u[2] + ae[9] * u[3] + ae[10] * u[4] + ae[11] * u[5])
    d2 = ye[2] - (ae[12] * u[0] + ae[13] * u[1] + ae[14] * u[2] + ae[15] * u[3] + ae[16] * u[4] + ae[17] * u[5])
    rsq = (d0 * d0 + d1 * d1 + d2 * d2) / (dsc * dsc)
    w = sdt / (1.0 + rsq * rsq)
    wy0, wy1, wy2 = w * ye[0], w * ye[1], w * ye[2]
    for i in range(6):
        a0, a1, a2 = ae[i], ae[6 + i], ae[12 + i]
        r[i] += a0 * wy0 + a1 * wy1 + a2 * wy2
        w0, w1, w2 = w * a0, w * a1, w * a2
        g[i * 6 + i] += w0 * a0 + w1 * a1 + w2 * a2
        for j in range(i + 1, 6):
            v = w0 * ae[j] + w1 * ae[6 + j] + w2 * ae[12 + j]
            g[i * 6 + j] += v
            g[j * 6 + i] += v
    return w


@njit(nogil=True, cache=True)
def _eval_guard(
    otpe: OtpeState, dt: float, hq: bool, qw: float, qx: float, qy: float, qz: float, hage: float,
    use_posture: bool, ps_f64: np.ndarray, ps_i64: np.ndarray, ps_u8: np.ndarray,
) -> int:
    ph = otpe.p_hmd
    rl = otpe.r_adj
    anc = otpe.hmd_anc
    b = otpe.bones
    scf = otpe.f64
    sci = otpe.i64
    hw = otpe.u8[U_HAS_WAIST] != 0
    hla = otpe.u8[U_HAS_LEFT_ARM] != 0
    hra = otpe.u8[U_HAS_RIGHT_ARM] != 0
    off_h = otpe.u8[U_EXT_HMD_OFF_HEAD] != 0
    e0d = otpe.u8[U_EXT_E0_DISTURBED] != 0
    eb = otpe.edge_b
    rh, rch, rlth, rrth, rlsh, rrsh = rl[4], rl[22], rl[31], rl[40], rl[49], rl[58]
    scf[F_E0_COOLDOWN] = E0_DISTURB_COOLDOWN_S if e0d else max(0.0, scf[F_E0_COOLDOWN] - dt)

    if use_posture and ps_i64[_PS_I_STEP_SEQ] > 0:
        scf[F_Y_STAND] = ps_f64[_PS_F_Y_STAND]
        sci[I_Y_STAND_N] = ps_i64[_PS_I_Y_STAND_N]
        scf[F_HMD_SPD] = ps_f64[_PS_F_HMD_SPD]
        scf[F_HMD_ROT_DEG_S] = ps_f64[_PS_F_HMD_ROT_DPS]
        if ps_u8[_PS_U_HMD_LIVE] == 0:
            return 0
        if ps_u8[_PS_U_UPRIGHT_OTPE] != 0:
            return 2
    else:
        if sci[I_HAS_ANC] == 0 or (scf[F_ELAPSED] - scf[F_HMD_ANC_CLK]) >= 0.20:
            if sci[I_HAS_ANC] == 0:
                scf[F_HMD_SPD] = 0.0
                scf[F_HMD_ROT_DEG_S] = 0.0
            else:
                dw = scf[F_ELAPSED] - scf[F_HMD_ANC_CLK]
                scf[F_HMD_SPD] = math.sqrt((ph[0] - anc[0]) ** 2 + (ph[1] - anc[1]) ** 2 + (ph[2] - anc[2]) ** 2) / dw
                scf[F_HMD_ROT_DEG_S] = (qangle_r_s(qw, qx, qy, qz, anc[3], anc[4], anc[5], anc[6]) * _RAD_TO_DEG / dw) if hq else 0.0
            anc[0], anc[1], anc[2] = ph[0], ph[1], ph[2]
            n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) if hq else 1.0
            inv = (1.0 / n) if (hq and n > 1e-8) else 1.0
            if hq:
                anc[3], anc[4], anc[5], anc[6] = qw * inv, qx * inv, qy * inv, qz * inv
            else:
                anc[3], anc[4], anc[5], anc[6] = 1.0, 0.0, 0.0, 0.0
            scf[F_HMD_ANC_CLK] = scf[F_ELAPSED]
            sci[I_HAS_ANC] = 1
        hl = (hage <= scf[F_HMD_MAX_AGE]) and (scf[F_HMD_ROT_DEG_S] > 0.8 or scf[F_HMD_SPD] > 0.015)
        eye = _clamp_s(b[3] + b[4] + b[0] + b[2] + b[1] + b[7] + 0.02, 1.10, 2.20)
        py = ph[1]
        pok = math.isfinite(py) and (ph[0] * ph[0] + py * py + ph[2] * ph[2] > 1e-6) and (py > 0.25 or hl)
        sup = rh > 0.90 and rch > 0.90 and rlth > 0.88 and rrth > 0.88 and rlsh > 0.80 and rrsh > 0.80
        vup = rh > 0.92 and rch > 0.92 and rlth > 0.92 and rrth > 0.92 and rlsh > 0.85 and rrsh > 0.85
        if hl and (not off_h) and pok and vup:
            if sci[I_Y_STAND_N] < 50:
                scf[F_Y_STAND] = py if sci[I_Y_STAND_N] == 0 else (0.9 * scf[F_Y_STAND] + 0.1 * py)
                sci[I_Y_STAND_N] += 1
            elif py >= scf[F_Y_STAND] - 0.12 * eye:
                scf[F_Y_STAND] += _clamp_s(1.0 - math.exp(-dt / 15.0), 0.0, 0.05) * (py - scf[F_Y_STAND])
        rst = not (sci[I_Y_STAND_N] >= 5 and pok and sup and (not off_h) and abs(py - scf[F_Y_STAND]) > 0.12 * eye)
        if not rst:
            if not hl:
                scf[F_Y_STEP_FROZEN] += dt
                rst = scf[F_Y_STEP_FROZEN] > 1.0
            else:
                scf[F_Y_STEP_FROZEN] = 0.0
                if vup:
                    if sci[I_Y_STEP_N] > 0 and abs(py - scf[F_Y_STEP_SUM] / sci[I_Y_STEP_N]) > 0.12:
                        scf[F_Y_STEP_DWELL] = dt
                        scf[F_Y_STEP_SUM] = py
                        sci[I_Y_STEP_N] = 1
                    else:
                        scf[F_Y_STEP_DWELL] += dt
                        scf[F_Y_STEP_SUM] += py
                        sci[I_Y_STEP_N] += 1
                    if scf[F_Y_STEP_DWELL] >= 2.5 and sci[I_Y_STEP_N] > 0:
                        scf[F_Y_STAND] = scf[F_Y_STEP_SUM] / sci[I_Y_STEP_N]
                        if sci[I_Y_STAND_N] < 50:
                            sci[I_Y_STAND_N] = 50
                        rst = True
        if rst:
            scf[F_Y_STEP_DWELL] = 0.0
            scf[F_Y_STEP_FROZEN] = 0.0
            scf[F_Y_STEP_SUM] = 0.0
            sci[I_Y_STEP_N] = 0
        if not hl:
            return 0
        if (sci[I_Y_STAND_N] < 5 or py >= scf[F_Y_STAND] - 0.16 * eye) and min(min(rh, rch), min(rlth, rrth)) >= 0.65 and max(rlsh, rrsh) >= 0.45:
            return 2
    if (
        _e_act(0, hw, hla, hra)
        and (not eb[EB_VER, 0])
        and (not eb[EB_GREEN, 0])
        and (not off_h)
        and (not e0d)
        and scf[F_E0_COOLDOWN] <= 0.0
        and rh >= 0.40
        and rl[13] >= 0.35
        and rch >= 0.50
        and (max(rlth, rrth) >= 0.65 or min(rlth, rrth) >= 0.35)
    ):
        return 1
    return 0


@njit(nogil=True, cache=True)
def otpe_solve_green_njit(otpe: OtpeState, t_now_s: float) -> int:
    """Solve edge MAP estimates + BCLS + BgRef fusion + stability/GREEN check.

    Returns bitmask:
      bit 0 (1): all_green
      bit 1 (2): any_verifying
      bit 2 (4): newly persisted (caller may invoke persist callback)
      bit 3 (8): newly rejected (caller may log warning)
    """
    hw = otpe.u8[U_HAS_WAIST] != 0
    hla = otpe.u8[U_HAS_LEFT_ARM] != 0
    hra = otpe.u8[U_HAS_RIGHT_ARM] != 0
    sf = otpe.slot_f
    qktk = otpe.q_ktk
    sk = otpe.sig_k
    gram = otpe.gram
    rhs = otpe.rhs
    ef = otpe.edge_f
    eb = otpe.edge_b
    sci = otpe.i64
    bn = otpe.bones
    alck = _topo_locked(eb, hw, hla, hra, sci)
    any_online_chg = False

    for t in range(9):
        if sf[SF_QDT, t] >= BCLS_MIN_QUIET_DT_S:
            inv_q = 1.0 / sf[SF_QDT, t]
            for j in range(9):
                sk[t, j] = qktk[t, j] * inv_q
        else:
            sk[t, :] = 0.0
            sk[t, 0] = BCLS_DEFAULT_SIGMA_K
            sk[t, 4] = BCLS_DEFAULT_SIGMA_K
            sk[t, 8] = BCLS_DEFAULT_SIGMA_K

    bg6 = np.empty(36, np.float64)
    m6 = np.empty(36, np.float64)
    r6 = np.empty(6, np.float64)
    x6 = np.empty(6, np.float64)
    l6 = np.empty(36, np.float64)
    bev = np.empty(6, np.float64)

    for e in range(9):
        if (e != 8 and not _e_act(e, hw, hla, hra)) or eb[EB_VER, e] or (eb[EB_GREEN, e] and (eb[EB_VLOCK, e] or alck)):
            continue
        p = int(EDGE_PARENT[e])
        c = int(EDGE_CHILD[e])
        lam = ef[EF_LAM, e]
        _bcls(p, c, gram[e], ef[EF_WDT, e], sk, bg6, True)
        m6[:] = bg6
        m6[0::7] += lam
        r6[:] = rhs[e] + lam * otpe.u_prior[e]
        if ik_math.solve_spd_cholesky(6, m6, r6, x6, l6, 1e-12):
            otpe.u_online_hat[e, :] = x6
        else:
            otpe.u_online_hat[e, :] = otpe.u_prior[e, :]
        _clamp_anat(e, otpe.u_online_hat[e], bn)
        any_online_chg = True
        if (e == 6 or e == 7) and (not eb[EB_WARM, e]):
            ai = e - 6
            _bcls(p, c, otpe.arm_gr[ai, :36], otpe.arm_gr[ai, 42], sk, bg6, True)
            m6[:] = bg6
            m6[0::7] += COLD_LAMBDA
            r6[:] = otpe.arm_gr[ai, 36:42] + COLD_LAMBDA * otpe.u_minimax[e]
            if ik_math.solve_spd_cholesky(6, m6, r6, x6, l6, 1e-12):
                otpe.u_arm_online[ai, :] = x6
            else:
                otpe.u_arm_online[ai, :] = otpe.u_minimax[e, :]
            _clamp_anat(e, otpe.u_arm_online[ai], bn)
        _fuse_bg(otpe, e)

    if not alck:
        m3 = otpe.gram_ch.copy()
        m3[0::4] += COLD_LAMBDA
        r3 = otpe.rhs_ch + COLD_LAMBDA * otpe.u_ch_prior
        x3 = np.empty(3, np.float64)
        l3 = np.empty(9, np.float64)
        if ik_math.solve_spd_cholesky(3, m3, r3, x3, l3, 1e-12):
            otpe.u_ch_hat[:] = x3
        else:
            otpe.u_ch_hat[:] = otpe.u_ch_prior[:]
        _clamp_v3(otpe.u_ch_hat, 0, 0.55)

    _pub_snap(otpe)
    sl = int(sci[I_HIST_WRITE] % HIST_CAP)
    otpe.hist_t[sl] = t_now_s
    otpe.hist_u[sl, :, :] = otpe.u_hat[:, :]
    sci[I_HIST_WRITE] += 1
    sci[I_HIST_COUNT] = min(HIST_CAP, sci[I_HIST_COUNT] + 1)
    ps = -1
    for bk in range(1, int(sci[I_HIST_COUNT])):
        idx = int((sci[I_HIST_WRITE] - 1 - bk + HIST_CAP * 16) % HIST_CAP)
        if t_now_s - otpe.hist_t[idx] >= STAB_WINDOW_S - 0.5:
            ps = idx
            break

    all_g = True
    any_v = False
    for e in range(9):
        ir = _e_act(e, hw, hla, hra)
        if e != 8 and not ir:
            continue
        if eb[EB_VER, e]:
            any_v = any_v or ir
            continue
        if eb[EB_GREEN, e] and (eb[EB_VLOCK, e] or alck):
            continue
        _bcls(int(EDGE_PARENT[e]), int(EDGE_CHILD[e]), gram[e], ef[EF_WDT, e], sk, bev, False)
        ef[EF_ONEIG, e] = max(0.0, bev[0])
        _fuse_bg(otpe, e)
        if ps < 0:
            dmax = 9.99
        else:
            dp2 = (
                (otpe.u_hat[e, 0] - otpe.hist_u[ps, e, 0]) ** 2
                + (otpe.u_hat[e, 1] - otpe.hist_u[ps, e, 1]) ** 2
                + (otpe.u_hat[e, 2] - otpe.hist_u[ps, e, 2]) ** 2
            )
            dc2 = (
                (otpe.u_hat[e, 3] - otpe.hist_u[ps, e, 3]) ** 2
                + (otpe.u_hat[e, 4] - otpe.hist_u[ps, e, 4]) ** 2
                + (otpe.u_hat[e, 5] - otpe.hist_u[ps, e, 5]) ** 2
            )
            dmax = max(math.sqrt(dp2), math.sqrt(dc2))
        ef[EF_STAB, e] = dmax * 100.0
        cond = (
            (bev[0] >= TORSO_SIGMA_MIN_THRESH and bev[1] >= TORSO_EIG1_MIN_THRESH and bev[3] >= TORSO_EIG3_MIN_THRESH)
            if (e == 0 or e == 1 or e == 8)
            else (bev[0] >= SIGMA_MIN_THRESH)
        )
        if (not eb[EB_GREEN, e]) and cond and dmax < STAB_THRESH_M:
            eb[EB_GREEN, e] = True
            eb[EB_SLIP, e] = False
            any_online_chg = True
        if ir and (not eb[EB_GREEN, e]):
            all_g = False

    if all_g and (not any_v):
        if sci[I_LOCKED_GREEN] == 0:
            any_online_chg = True
        sci[I_LOCKED_GREEN] = 1
        if sci[I_PERSISTED] == 0:
            if _valid_saved_active_njit(otpe):
                sci[I_PERSISTED] = 1
                sci[I_LOGGED_REJ] = 0
                flags_extra = 4
            elif sci[I_LOGGED_REJ] == 0:
                sci[I_LOGGED_REJ] = 1
                flags_extra = 8
            else:
                flags_extra = 0
        else:
            flags_extra = 0
    else:
        flags_extra = 0
    if any_online_chg:
        sci[I_ONLINE_STRAP_VER] += 1

    if sci[I_BG_HAS_CACHE] != 0 and sci[I_BG_EPOCH] == sci[I_MOUNT_EPOCH]:
        _pub_snap(otpe)
    _sync_snap_meig(otpe)

    flags = (1 if all_g else 0) | (2 if any_v else 0) | flags_extra
    return flags


@njit(nogil=True, cache=True)
def _otpe_step_packed_core_njit(
    otpe: OtpeState,
    dt: float,
    ages: np.ndarray,
    enf_g: bool,
    hq: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hage: float,
    phmd: bool,
    hinv: bool,
    pval: bool,
    use_bus: bool,
    bus_f64: np.ndarray,
    bus_i64: np.ndarray,
    bus_af: np.ndarray,
    bus_kf: np.ndarray,
    bus_ahf: np.ndarray,
    bus_pneck: np.ndarray,
    bus_susable: np.ndarray,
    bus_sfresh: np.ndarray,
    use_posture: bool,
    ps_f64: np.ndarray,
    ps_i64: np.ndarray,
    ps_u8: np.ndarray,
) -> int:
    """Core causal OTPE step with optional shared FrontEndSignalBus + PostureAndStandingState."""
    scf = otpe.f64
    sci = otpe.i64
    sf = otpe.slot_f
    sb = otpe.slot_b
    svf = otpe.svf
    phs = otpe.ph_svf
    com = otpe.com
    af = otpe.a_f
    kf = otpe.k_f
    ahf = otpe.ah_f
    ph = otpe.p_hmd
    bn = otpe.bones
    en = otpe.u8[U_ENABLED] != 0
    hw = otpe.u8[U_HAS_WAIST] != 0
    hla = otpe.u8[U_HAS_LEFT_ARM] != 0
    hra = otpe.u8[U_HAS_RIGHT_ARM] != 0

    if (not math.isfinite(dt)) or dt < 0.0:
        _reset_filt(otpe, RESET_WARMUP_S)
        return 0

    acf = False
    acs = False
    for t in range(9):
        fr = (t < 7 or (t == 7 and hla) or (t == 8 and hra)) and (np.float64(ages[t]) <= sf[SF_MAX_AGE, t])
        if fr and (not pval):
            for i in range(t * 12, t * 12 + 12):
                if not math.isfinite(svf[0, i]):
                    fr = False
                    break
        sb[SB_FRESH, t] = fr
        if t < 7 and (hw or t != 1):
            if fr:
                acf = True
            elif not sb[SB_EXCL, t]:
                acs = True

    hf = (
        ((not enf_g) or (not phmd) or (hage <= scf[F_HMD_MAX_AGE]))
        and math.isfinite(ph[0] + ph[1] + ph[2])
        and ((not hq) or (math.isfinite(qw + qx + qy + qz) and qw * qw + qx * qx + qy * qy + qz * qz > 1e-24))
    )
    if hinv or (not acf) or acs or (enf_g and phmd and not hf):
        if sci[I_SVF_INIT] != 0 and dt > 0.0:
            scf[F_STALE_HOLD] = min(MAX_DT_S + 1.0, scf[F_STALE_HOLD] + dt)
        sci[I_SVF_VALID] = 0
        sci[I_COM_VALID] = 0
        sci[I_USABLE_MASK] = 0
        return 0

    sdt = (dt + scf[F_STALE_HOLD]) if sci[I_SVF_INIT] != 0 else dt
    sgap = sci[I_SVF_INIT] != 0 and 0.0 < dt <= MAX_DT_S and sdt > MAX_DT_S
    scf[F_STALE_HOLD] = 0.0
    rm = otpe.scratch[0:9]

    if sci[I_SVF_INIT] == 0 or dt <= 0.0 or sdt <= 0.0 or sdt > MAX_DT_S:
        for t in range(9):
            sb[SB_INIT, t] = sb[SB_FRESH, t]
            sf[SF_STALE, t] = 0.0
            sf[SF_WARM, t] = 0.0
            if (not use_bus) and sb[SB_FRESH, t]:
                svf[1:6, t * 12 : t * 12 + 12] = svf[0, t * 12 : t * 12 + 12]
        if hf:
            if use_bus:
                phs[0, 0] = bus_pneck[0]
                phs[0, 1] = bus_pneck[1]
                phs[0, 2] = bus_pneck[2]
            else:
                _hmd_neck(hq, qw, qx, qy, qz, ph, bn, rm, phs[0])
            phs[1:6, :] = phs[0, :]
            ahf[:] = 0.0
            sci[I_HMD_INIT] = 1
            if hq:
                otpe.prev_omg[0], otpe.prev_omg[1], otpe.prev_omg[2], otpe.prev_omg[3] = qw, qx, qy, qz
                sci[I_HAS_PREV_OMG] = 1
            else:
                sci[I_HAS_PREV_OMG] = 0
        else:
            sci[I_HAS_PREV_OMG] = 0
            sci[I_HMD_INIT] = 0
        scf[F_HMD_INST_OMEGA] = 0.0
        scf[F_HMD_STALE] = 0.0
        scf[F_HMD_WARMUP] = 0.0
        if hf and sb[SB_FRESH, 2]:
            _seed_com(otpe, True)
        else:
            sci[I_COM_INIT] = 0
            sci[I_COM_VALID] = 0
            scf[F_COM_STALE] = 0.0
            scf[F_COM_WARMUP] = COM_WARMUP_S
            otpe.a_com_ch[:] = 0.0
            otpe.ah_com[:] = 0.0
            otpe.k_com_ch[:] = 0.0
        sci[I_SVF_INIT] = 1
        sci[I_SVF_VALID] = 0
        sci[I_USABLE_MASK] = 0
        sci[I_HAS_ANC] = 0
        scf[F_HMD_SPD] = 0.0
        scf[F_HMD_ROT_DEG_S] = 0.0
        scf[F_WARMUP] = STALE_RECOVERY_WARMUP_S if sgap else RESET_WARMUP_S
        return 0

    if use_bus:
        smask = 0
        for t in range(9):
            us = bool(sb[SB_FRESH, t] and bus_susable[t])
            if sf[SF_WARM, t] > 0.0:
                if sb[SB_FRESH, t]:
                    sf[SF_WARM, t] = max(0.0, sf[SF_WARM, t] - sdt)
                if sf[SF_WARM, t] > 0.0:
                    us = False
            sb[SB_USABLE, t] = us
            ao = t * 3
            ko = t * 9
            if us:
                smask |= 1 << t
                af[ao] = bus_af[ao]
                af[ao + 1] = bus_af[ao + 1]
                af[ao + 2] = bus_af[ao + 2]
                for m in range(9):
                    kf[ko + m] = bus_kf[ko + m]
            else:
                af[ao : ao + 3] = 0.0
                kf[ko : ko + 9] = 0.0
        scf[F_HMD_INST_OMEGA] = bus_f64[_FEB_F_W_HMD_EMA]
        if hf:
            phs[0, 0] = bus_pneck[0]
            phs[0, 1] = bus_pneck[1]
            phs[0, 2] = bus_pneck[2]
        hus = hf and (bus_i64[_FEB_I_HMD_USABLE] != 0)
        if hus:
            ahf[0] = bus_ahf[0]
            ahf[1] = bus_ahf[1]
            ahf[2] = bus_ahf[2]
        else:
            ahf[0] = 0.0
            ahf[1] = 0.0
            ahf[2] = 0.0
    else:
        a = WC * sdt
        ee0 = math.exp(-a)
        smask = 0
        for t in range(9):
            b_i = t * 12
            ei = b_i + 12
            if not sb[SB_FRESH, t]:
                if sb[SB_INIT, t]:
                    sf[SF_STALE, t] = min(MAX_DT_S + 1.0, sf[SF_STALE, t] + sdt)
            else:
                hdt = sf[SF_STALE, t]
                sf[SF_STALE, t] = 0.0
                tdt = (sdt + hdt) if hdt > 0.0 else sdt
                if (not sb[SB_INIT, t]) or (hdt > 0.0 and tdt > MAX_DT_S):
                    svf[1:6, b_i:ei] = svf[0, b_i:ei]
                    sb[SB_INIT, t] = True
                    sf[SF_WARM, t] = STALE_RECOVERY_WARMUP_S
                else:
                    aa = WC * tdt if hdt > 0.0 else a
                    _svf4(svf, b_i, ei, aa, math.exp(-aa) if hdt > 0.0 else ee0)
                    if sf[SF_WARM, t] > 0.0:
                        sf[SF_WARM, t] = max(0.0, sf[SF_WARM, t] - sdt)
            us = bool(sb[SB_FRESH, t] and sb[SB_INIT, t] and sf[SF_WARM, t] <= 0.0)
            sb[SB_USABLE, t] = us
            ao = t * 3
            ko = t * 9
            if us:
                smask |= 1 << t
                af[ao] = svf[5, b_i]
                af[ao + 1] = svf[5, b_i + 1]
                af[ao + 2] = svf[5, b_i + 2]
                for m in range(9):
                    ci = b_i + 3 + m
                    kf[ko + m] = WC2 * (svf[3, ci] - 2.0 * svf[4, ci] + svf[5, ci])
            else:
                af[ao : ao + 3] = 0.0
                kf[ko : ko + 9] = 0.0

        pomg = otpe.prev_omg
        if not hf:
            if sci[I_HMD_INIT] != 0:
                scf[F_HMD_STALE] = min(MAX_DT_S + 1.0, scf[F_HMD_STALE] + sdt)
        else:
            _hmd_neck(hq, qw, qx, qy, qz, ph, bn, rm, phs[0])
            hdt = scf[F_HMD_STALE]
            scf[F_HMD_STALE] = 0.0
            hdt_t = (sdt + hdt) if hdt > 0.0 else sdt
            nsd = (sci[I_HMD_INIT] == 0) or (hdt > 0.0 and hdt_t > MAX_DT_S)
            if not hq:
                sci[I_HAS_PREV_OMG] = 0
                scf[F_HMD_INST_OMEGA] = 0.0
            elif nsd or sci[I_HAS_PREV_OMG] == 0:
                pomg[0], pomg[1], pomg[2], pomg[3] = qw, qx, qy, qz
                sci[I_HAS_PREV_OMG] = 1
                scf[F_HMD_INST_OMEGA] = 0.0
            elif hdt_t > 1e-4:
                inst = min(2000.0, qangle_r_s(qw, qx, qy, qz, pomg[0], pomg[1], pomg[2], pomg[3]) * _RAD_TO_DEG / hdt_t)
                pomg[0], pomg[1], pomg[2], pomg[3] = qw, qx, qy, qz
                scf[F_HMD_INST_OMEGA] = _ftz(scf[F_HMD_INST_OMEGA] + (hdt_t / (0.04 + hdt_t)) * (inst - scf[F_HMD_INST_OMEGA]))
            if nsd:
                phs[1:6, :] = phs[0, :]
                ahf[:] = 0.0
                sci[I_HMD_INIT] = 1
                scf[F_HMD_WARMUP] = STALE_RECOVERY_WARMUP_S
            else:
                aa = WC * hdt_t if hdt > 0.0 else a
                _svf4(phs, 0, 3, aa, math.exp(-aa) if hdt > 0.0 else ee0)
                for i in range(3):
                    ahf[i] = WC2 * (phs[3, i] - 2.0 * phs[4, i] + phs[5, i])
                if scf[F_HMD_WARMUP] > 0.0:
                    scf[F_HMD_WARMUP] = max(0.0, scf[F_HMD_WARMUP] - sdt)

        hus = hf and sci[I_HMD_INIT] != 0 and scf[F_HMD_WARMUP] <= 0.0
    if not (sb[SB_USABLE, 2] and hus):
        if sci[I_COM_INIT] != 0:
            scf[F_COM_STALE] = min(MAX_DT_S + 1.0, scf[F_COM_STALE] + sdt)
        sci[I_COM_VALID] = 0
    else:
        for i in range(3):
            v = svf[0, 24 + i]
            com[0, i] = v if math.isfinite(v) else 0.0
            com[0, 3 + i] = phs[0, i]
        for i in range(9):
            com[0, 6 + i] = svf[0, 27 + i]
        hdt = scf[F_COM_STALE]
        scf[F_COM_STALE] = 0.0
        cdt = (sdt + hdt) if hdt > 0.0 else sdt
        if sci[I_COM_INIT] == 0 or (hdt > 0.0 and cdt > MAX_DT_S):
            _seed_com(otpe, False)
        else:
            ac = COM_LP_WC * cdt
            _svf4(com, 0, 15, ac, math.exp(-ac))
            eh = math.exp(-COM_HP_WC * cdt)
            ome = 1.0 - eh
            for i in range(15):
                hi = com[5, i] if i < 3 else COM_LP_WC2 * (com[3, i] - 2.0 * com[4, i] + com[5, i])
                hp1 = _ftz(eh * com[6, i] + ome * hi)
                h1 = hi - hp1
                hp2 = _ftz(eh * com[7, i] + ome * h1)
                com[6, i] = hp1
                com[7, i] = hp2
                val = h1 - hp2
                if i < 3:
                    otpe.a_com_ch[i] = val
                elif i < 6:
                    otpe.ah_com[i - 3] = val
                else:
                    otpe.k_com_ch[i - 6] = val
            if scf[F_COM_WARMUP] > 0.0:
                scf[F_COM_WARMUP] = max(0.0, scf[F_COM_WARMUP] - sdt)
            sci[I_COM_VALID] = 1 if scf[F_COM_WARMUP] <= 0.0 else 0

    umask = smask | ((1 << 9) if hus else 0)
    scf[F_ELAPSED] += sdt
    if scf[F_WARMUP] > 0.0:
        scf[F_WARMUP] = max(0.0, scf[F_WARMUP] - sdt)
        if scf[F_WARMUP] > 0.0:
            sci[I_SVF_VALID] = 0
            sci[I_USABLE_MASK] = 0
            return 0
    sci[I_USABLE_MASK] = umask
    sci[I_SVF_VALID] = 1 if (umask & 0x1FF) != 0 else 0
    if not en:
        return 1

    eb = otpe.edge_b
    ef = otpe.edge_f
    all_lck = _topo_locked(eb, hw, hla, hra, sci)
    up_ok = True
    if enf_g:
        gm = _eval_guard(otpe, sdt, hq, qw, qx, qy, qz, hage, use_posture, ps_f64, ps_i64, ps_u8)
        if gm == 0:
            return 1
        up_ok = gm == 2

    qktk = otpe.q_ktk
    for t in range(9):
        if not sb[SB_USABLE, t]:
            sf[SF_KFROB, t] = 0.0
            continue
        ao = t * 3
        ko = t * 9
        asq = af[ao] * af[ao] + af[ao + 1] * af[ao + 1] + af[ao + 2] * af[ao + 2]
        ksq = 0.0
        for m in range(9):
            km = kf[ko + m]
            ksq += km * km
        if (not math.isfinite(asq + ksq)) or asq > _MAX_ACC_SQ or ksq > _MAX_K_FROB_SQ:
            sb[SB_USABLE, t] = False
            sf[SF_KFROB, t] = 0.0
            sci[I_USABLE_MASK] &= ~(1 << t)
        else:
            sf[SF_KFROB, t] = math.sqrt(ksq)
            if up_ok and (not all_lck) and sf[SF_KFROB, t] < BCLS_QUIET_K_FROB_MAX:
                sf[SF_QDT, t] += sdt
                for r in range(3):
                    for cj in range(r, 3):
                        v = sdt * (
                            kf[ko + r] * kf[ko + cj]
                            + kf[ko + 3 + r] * kf[ko + 3 + cj]
                            + kf[ko + 6 + r] * kf[ko + 6 + cj]
                        )
                        qktk[t, r * 3 + cj] += v
                        if cj != r:
                            qktk[t, cj * 3 + r] += v

    ret = 1
    ae = otpe.scratch[9:27]
    ye = otpe.scratch[27:30]
    bxp = otpe.scratch[30:42]
    bxc = otpe.scratch[42:54]
    gram = otpe.gram
    rhs = otpe.rhs
    bs = otpe.b_stats
    ya = otpe.yaw_al
    sbad = otpe.slip_bad

    for e in range(9):
        is_rep = _e_act(e, hw, hla, hra)
        p = int(EDGE_PARENT[e])
        c = int(EDGE_CHILD[e])
        if (
            ((not up_ok) and e != 0)
            or (e != 8 and not is_rep)
            or (not sb[SB_USABLE, p])
            or (not sb[SB_USABLE, c])
            or ((not is_rep) and all_lck and scf[F_AUX_E8_REM] <= 0.0)
        ):
            continue
        lck_e = bool(eb[EB_GREEN, e] and (eb[EB_VLOCK, e] or all_lck))
        kp, kc = sf[SF_KFROB, p], sf[SF_KFROB, c]
        kmx, kmn = (kp, kc) if kp >= kc else (kc, kp)
        if (not lck_e) and (not eb[EB_VER, e]) and (e == 0 or e == 1 or e == 8):
            if kmn < TORSO_CO_MOVE_K_MIN or kmx < TORSO_K_FROB_MIN:
                continue
            snr_w = _clamp_s((kmx - TORSO_K_FROB_MIN) / (TORSO_K_FROB_FULL - TORSO_K_FROB_MIN), 0.0, 1.0) ** 2
        elif (not lck_e) and eb[EB_VER, e] and (e == 0 or e == 1 or e == 8):
            if kmn < TORSO_CO_MOVE_K_MIN or kmx < _BATCH_MIN_K_FROB:
                continue
            snr_w = 1.0
        else:
            if kmx < MIN_EDGE_K_FROB or (2 <= e <= 5 and kc < MIN_EDGE_K_FROB):
                continue
            snr_w = 1.0
        po, co, apo, aco = p * 9, c * 9, p * 3, c * 3
        if lck_e or eb[EB_VER, e]:
            ysqr = (af[aco] - af[apo]) ** 2 + (af[aco + 1] - af[apo + 1]) ** 2 + (af[aco + 2] - af[apo + 2]) ** 2
            if (lck_e and (not is_rep)) or ysqr < _VERIFY_MIN_Y_SQ or (lck_e and (scf[F_ELAPSED] - ef[EF_SCLK, e]) < SLIP_BOUT_SEP_S):
                continue
            if lck_e:
                ey, ex, min_e, min_y = EF_SY2, EF_SEXC, SLIP_BOUT_EXC_S, SLIP_BOUT_MIN_Y2
            else:
                ey, ex, min_e, min_y = EF_VY2, EF_VEXC, VERIFY_MIN_EXC_S, VERIFY_MIN_Y2
            if ef[ex, e] == 0.0:
                bs[e, :, :] = 0.0
            for row in range(3):
                ro = row * 4
                bxp[ro] = af[apo + row]
                bxp[ro + 1] = kf[po + row * 3]
                bxp[ro + 2] = kf[po + row * 3 + 1]
                bxp[ro + 3] = kf[po + row * 3 + 2]
                bxc[ro] = af[aco + row]
                bxc[ro + 1] = kf[co + row * 3]
                bxc[ro + 2] = kf[co + row * 3 + 1]
                bxc[ro + 3] = kf[co + row * 3 + 2]
            for i in range(4):
                px0, py0, pz0 = bxp[i], bxp[4 + i], bxp[8 + i]
                cx0, cy0, cz0 = bxc[i], bxc[4 + i], bxc[8 + i]
                for j in range(i, 4):
                    vpp = sdt * (px0 * bxp[j] + py0 * bxp[4 + j] + pz0 * bxp[8 + j])
                    vcc = sdt * (cx0 * bxc[j] + cy0 * bxc[4 + j] + cz0 * bxc[8 + j])
                    bs[e, 0, i * 4 + j] += vpp
                    bs[e, 1, i * 4 + j] += vcc
                    if j != i:
                        bs[e, 0, j * 4 + i] += vpp
                        bs[e, 1, j * 4 + i] += vcc
                for j in range(4):
                    idx = i * 4 + j
                    bs[e, 2, idx] += sdt * (py0 * bxc[4 + j])
                    bs[e, 3, idx] += sdt * (px0 * bxc[j] + pz0 * bxc[8 + j])
                    bs[e, 4, idx] += sdt * (px0 * bxc[8 + j] - pz0 * bxc[j])
            ef[ey, e] += sdt * ysqr
            ef[ex, e] += sdt
            if ef[ex, e] >= min_e and ef[ey, e] >= min_y and scf[F_ELAPSED] >= ef[EF_VNEXT, e]:
                ef[EF_VNEXT, e] = scf[F_ELAPSED] + 1.0
                okb, rr, du, ve, cb, sbv = _bout_innov(e, min_y, bs[e], otpe.u_nominal[e], otpe.u_hat[e], bn, gram[e], rhs[e], ef)
                if okb:
                    ef[ey, e], ef[ex, e], relearned = 0.0, 0.0, False
                    if lck_e:
                        ef[EF_SCLK, e] = scf[F_ELAPSED]
                        if (rr >= SLIP_MIN_REL_RMS_FOR_DU and du > SLIP_MAX_DU_M) or (rr > SLIP_MAX_REL_RMS and du > VERIFY_MAX_DU_M):
                            sbad[e] += 1
                            if sbad[e] >= SLIP_CONSECUTIVE_BOUTS:
                                eb[EB_SLIP, e], sci[I_LOCKED_GREEN], sci[I_PERSISTED], sbad[e], relearned = True, 0, 0, 0, True
                                _relearn(otpe, e, cb, sbv)
                                scf[F_NEXT_SOLVE] = scf[F_ELAPSED] + 1.0
                                _sync_snap_meig(otpe)
                                ret |= 4
                        else:
                            sbad[e] = 0
                    else:
                        ef[EF_VRMS, e], ef[EF_VDU, e], ef[EF_VEIG, e] = rr, du, ve
                        if du <= VERIFY_MAX_DU_M and rr <= VERIFY_MAX_REL_RMS and not (rr > SLIP_MAX_REL_RMS and du > VERIFY_REL_DU_GATE_M):
                            eb[EB_VER, e], eb[EB_SLIP, e], eb[EB_VLOCK, e], eb[EB_GREEN, e] = False, False, True, True
                            otpe.edge_min_eig[e] = max(otpe.edge_min_eig[e], _g_eig(e))
                            ef[EF_STAB, e] = 0.0
                            sci[I_ONLINE_STRAP_VER] += 1
                        else:
                            relearned = True
                            _relearn(otpe, e, cb, sbv)
                        if is_rep:
                            _sync_snap_meig(otpe)
                            ret |= 4
                    if not relearned:
                        gram[e, :], rhs[e, :], ef[EF_WDT, e] = 0.0, 0.0, 0.0
            continue

        if eb[EB_CYAW, e]:
            u0, u1, u2 = otpe.u_hat[e, 0], otpe.u_hat[e, 1], otpe.u_hat[e, 2]
            u3, u4, u5 = otpe.u_hat[e, 3], otpe.u_hat[e, 4], otpe.u_hat[e, 5]
            vp0 = af[apo] + kf[po] * u0 + kf[po + 1] * u1 + kf[po + 2] * u2
            vp1 = af[apo + 1] + kf[po + 3] * u0 + kf[po + 4] * u1 + kf[po + 5] * u2
            vp2 = af[apo + 2] + kf[po + 6] * u0 + kf[po + 7] * u1 + kf[po + 8] * u2
            vc0 = af[aco] + kf[co] * u3 + kf[co + 1] * u4 + kf[co + 2] * u5
            vc1 = af[aco + 1] + kf[co + 3] * u3 + kf[co + 4] * u4 + kf[co + 5] * u5
            vc2 = af[aco + 2] + kf[co + 6] * u3 + kf[co + 7] * u4 + kf[co + 8] * u5
            pxz, cxz = vp0 * vp0 + vp2 * vp2, vc0 * vc0 + vc2 * vc2
            if pxz >= 0.16 and cxz >= 0.16:
                vpm, vcm = math.sqrt(pxz + vp1 * vp1), math.sqrt(cxz + vc1 * vc1)
                rmv = abs(vpm - vcm) / (max(CAUCHY_FLOOR_MPS2, CAUCHY_EDGE_LEN_COEFF * ef[EF_CLEN, e]) + CAUCHY_Y_ALPHA * 0.5 * (vpm + vcm))
                if rmv <= 1.5:
                    wy = sdt / (1.0 + (rmv * rmv) ** 2)
                    dec = math.exp(-wy * (pxz + cxz) / 36.0)
                    ac = _ftz(dec * ya[e, 2] + wy * (vp0 * vc0 + vp2 * vc2))
                    as_ = _ftz(dec * ya[e, 3] + wy * (vp0 * vc2 - vp2 * vc0))
                    epp = _ftz(dec * ya[e, 4] + wy * pxz)
                    ecc = _ftz(dec * ya[e, 5] + wy * cxz)
                    ya[e, 2], ya[e, 3], ya[e, 4], ya[e, 5] = ac, as_, epp, ecc
                    den, num = math.sqrt(epp * ecc), math.hypot(ac, as_)
                    if den >= 1.2 and num > 1e-6 and (num / den) >= 0.80:
                        rc, rs = ac / num, as_ / num
                        iz = ya[e, 0] == 1.0 and ya[e, 1] == 0.0
                        if (not iz) or rc < 0.97815:
                            if (not iz) and rc > 0.99452:
                                ya[e, 0], ya[e, 1] = 1.0, 0.0
                            else:
                                ya[e, 0], ya[e, 1] = rc, rs

        ce, se_v = ya[e, 0], ya[e, 1]
        ae[0], ae[1], ae[2] = kf[po], kf[po + 1], kf[po + 2]
        ae[6], ae[7], ae[8] = kf[po + 3], kf[po + 4], kf[po + 5]
        ae[12], ae[13], ae[14] = kf[po + 6], kf[po + 7], kf[po + 8]
        for j in range(3):
            ae[3 + j] = -(ce * kf[co + j] + se_v * kf[co + 6 + j])
            ae[9 + j] = -kf[co + 3 + j]
            ae[15 + j] = se_v * kf[co + j] - ce * kf[co + 6 + j]
        ac0, ac2 = af[aco], af[aco + 2]
        ye[0] = (ce * ac0 + se_v * ac2) - af[apo]
        ye[1] = af[aco + 1] - af[apo + 1]
        ye[2] = (-se_v * ac0 + ce * ac2) - af[apo + 2]
        dsc = max(CAUCHY_FLOOR_MPS2, CAUCHY_EDGE_LEN_COEFF * ef[EF_CLEN, e]) + CAUCHY_Y_ALPHA * math.sqrt(
            ye[0] * ye[0] + ye[1] * ye[1] + ye[2] * ye[2]
        )
        s_dt = sdt * snr_w * (1.0 if up_ok else E0_NON_UPRIGHT_WEIGHT)
        ef[EF_WDT, e] += _accum_g6(ae, ye, otpe.u_hat[e], dsc, s_dt, gram[e], rhs[e])
        if (e == 6 or e == 7) and (not eb[EB_WARM, e]):
            ai = e - 6
            otpe.arm_gr[ai, 42] += _accum_g6(ae, ye, otpe.u_arm[ai], dsc, s_dt, otpe.arm_gr[ai, :36], otpe.arm_gr[ai, 36:42])

    if not up_ok:
        return ret
    if all_lck:
        if scf[F_AUX_E8_REM] > 0.0:
            scf[F_AUX_E8_REM] = max(0.0, scf[F_AUX_E8_REM] - sdt)
        if not ((not _e_act(8, hw, hla, hra)) and ((not eb[EB_GREEN, 8]) or eb[EB_VER, 8]) and scf[F_AUX_E8_REM] > 0.0):
            return ret
    else:
        if sb[SB_USABLE, 2] and hus:
            y0, y1, y2 = ahf[0] - af[6], ahf[1] - af[7], ahf[2] - af[8]
            if scf[F_HMD_INST_OMEGA] <= 180.0 and math.isfinite(y0 + y1 + y2) and (y0 * y0 + y1 * y1 + y2 * y2) < _MAX_ACC_SQ:
                for i in range(3):
                    k0, k1, k2 = kf[18 + i], kf[21 + i], kf[24 + i]
                    otpe.rhs_ch[i] += sdt * (k0 * y0 + k1 * y1 + k2 * y2)
                    for j in range(i, 3):
                        v = sdt * (k0 * kf[18 + j] + k1 * kf[21 + j] + k2 * kf[24 + j])
                        otpe.gram_ch[i * 3 + j] += v
                        if j != i:
                            otpe.gram_ch[j * 3 + i] += v
        scf[F_T_ACCUM] += sdt
        sci[I_N_UPDATES] += 1

    if scf[F_ELAPSED] >= scf[F_NEXT_SOLVE]:
        s_flags = otpe_solve_green_njit(otpe, scf[F_ELAPSED])
        scf[F_NEXT_SOLVE] = scf[F_ELAPSED] + 1.0
        ret |= 2 | 4
        if s_flags & 4:
            ret |= 8
        if s_flags & 8:
            ret |= 16
    return ret


@njit(nogil=True, cache=True)
def rate_adaptive_hard_age_ms(dt_s: float) -> float:
    if (not math.isfinite(dt_s)) or dt_s <= 0.0 or dt_s > MAX_DT_S:
        return MAX_AGE_MS
    v = 3.0 * (dt_s * 1000.0) + 20.0
    if v < 50.0:
        return 50.0
    return 120.0 if v > 120.0 else v


@njit(nogil=True, cache=True)
def otpe_step_packed_njit(
    otpe: OtpeState,
    dt: float,
    ages: np.ndarray,
    enf_g: bool,
    hq: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hage: float,
    phmd: bool,
    hinv: bool,
    pval: bool,
) -> int:
    """Run one causal OTPE step from packed svf[0]/r_adj/p_hmd buffers (standalone fallback)."""
    return _otpe_step_packed_core_njit(
        otpe, dt, ages, enf_g, hq, qw, qx, qy, qz, hage, phmd, hinv, pval,
        False, otpe.f64, otpe.i64, otpe.a_f, otpe.k_f, otpe.ah_f, otpe.p_hmd,
        otpe.slot_b[SB_USABLE], otpe.slot_b[SB_FRESH],
        False, otpe.f64, otpe.i64, otpe.u8,
    )


@njit(nogil=True, cache=True)
def _otpe_step_direct_core_njit(
    otpe: OtpeState,
    dt: float,
    a27: np.ndarray,
    r81: np.ndarray,
    px: float,
    py: float,
    pz: float,
    guarded: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hmd_age_ms: float,
    has_ages: bool,
    age_ms_9: np.ndarray,
    has_max_ages: bool,
    hmd_max_age_ms: float,
    slot_max_age_9: np.ndarray,
    use_bus: bool,
    bus_f64: np.ndarray,
    bus_i64: np.ndarray,
    bus_af: np.ndarray,
    bus_kf: np.ndarray,
    bus_ahf: np.ndarray,
    bus_pneck: np.ndarray,
    bus_susable: np.ndarray,
    bus_sfresh: np.ndarray,
    use_posture: bool,
    ps_f64: np.ndarray,
    ps_i64: np.ndarray,
    ps_u8: np.ndarray,
    ext_hmd_off_head: bool,
    ext_e0_disturbed: bool,
) -> int:
    """Direct array-fed OTPE step (un-guarded or live-guarded) with rate-adaptive MAX_AGE_MS."""
    otpe.u8[U_EXT_HMD_OFF_HEAD] = 1 if ext_hmd_off_head else 0
    otpe.u8[U_EXT_E0_DISTURBED] = 1 if ext_e0_disturbed else 0
    eff_max_age = rate_adaptive_hard_age_ms(dt)
    if has_max_ages and math.isfinite(hmd_max_age_ms) and hmd_max_age_ms > eff_max_age:
        otpe.f64[F_HMD_MAX_AGE] = hmd_max_age_ms
    else:
        otpe.f64[F_HMD_MAX_AGE] = eff_max_age
    for k in range(9):
        if has_max_ages:
            sv = np.float64(slot_max_age_9[k])
            otpe.slot_f[SF_MAX_AGE, k] = sv if (math.isfinite(sv) and sv > eff_max_age) else eff_max_age
        else:
            otpe.slot_f[SF_MAX_AGE, k] = eff_max_age
    otpe.slot_b[SB_EXCL, :] = False

    ok = math.isfinite(px + py + pz) and (
        (not guarded) or (math.isfinite(qw + qx + qy + qz) and qw * qw + qx * qx + qy * qy + qz * qz > 1e-24)
    )
    if ok:
        for i in range(81):
            if not math.isfinite(np.float64(r81[i])):
                ok = False
                break
            if i < 27 and not math.isfinite(np.float64(a27[i])):
                ok = False
                break
    if not ok:
        otpe.r_adj[:] = 0.0
        ha0 = 1e9 if guarded else 0.0
        return _otpe_step_packed_core_njit(
            otpe, dt, otpe.age_scr, guarded, False, 1.0, 0.0, 0.0, 0.0, ha0, guarded, True, False,
            use_bus, bus_f64, bus_i64, bus_af, bus_kf, bus_ahf, bus_pneck, bus_susable, bus_sfresh,
            use_posture, ps_f64, ps_i64, ps_u8,
        )

    for k in range(9):
        b_i, ao, ro = k * 12, k * 3, k * 9
        age = np.float64(age_ms_9[k]) if has_ages else 0.0
        otpe.age_scr[k] = age
        otpe.svf[0, b_i] = np.float64(a27[ao])
        otpe.svf[0, b_i + 1] = np.float64(a27[ao + 1])
        otpe.svf[0, b_i + 2] = np.float64(a27[ao + 2])
        lim = otpe.slot_f[SF_MAX_AGE, k]
        for m in range(9):
            rv = np.float64(r81[ro + m])
            otpe.svf[0, b_i + 3 + m] = rv
            otpe.r_adj[ro + m] = rv if age <= lim else 0.0
    otpe.p_hmd[0] = px
    otpe.p_hmd[1] = py
    otpe.p_hmd[2] = pz
    return _otpe_step_packed_core_njit(
        otpe, dt, otpe.age_scr, guarded, guarded, qw, qx, qy, qz, hmd_age_ms, guarded, False, True,
        use_bus, bus_f64, bus_i64, bus_af, bus_kf, bus_ahf, bus_pneck, bus_susable, bus_sfresh,
        use_posture, ps_f64, ps_i64, ps_u8,
    )


@njit(nogil=True, cache=True)
def otpe_step_direct_njit(
    otpe: OtpeState,
    dt: float,
    a27: np.ndarray,
    r81: np.ndarray,
    px: float,
    py: float,
    pz: float,
    guarded: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hmd_age_ms: float,
    has_ages: bool,
    age_ms_9: np.ndarray,
) -> int:
    """Direct array-fed OTPE step (un-guarded or live-guarded)."""
    return _otpe_step_direct_core_njit(
        otpe, dt, a27, r81, px, py, pz, guarded, qw, qx, qy, qz, hmd_age_ms, has_ages, age_ms_9,
        False, MAX_AGE_MS, otpe.age_scr,
        False, otpe.f64, otpe.i64, otpe.a_f, otpe.k_f, otpe.ah_f, otpe.p_hmd,
        otpe.slot_b[SB_USABLE], otpe.slot_b[SB_FRESH],
        False, otpe.f64, otpe.i64, otpe.u8,
        False, False,
    )


@njit(nogil=True, cache=True)
def _capture_slot_mnt_njit(otpe: OtpeState, slot: int, q4: np.ndarray) -> None:
    w = np.float64(q4[0])
    x = np.float64(q4[1])
    y = np.float64(q4[2])
    z = np.float64(q4[3])
    n2 = w * w + x * x + y * y + z * z
    if (not math.isfinite(n2)) or n2 < 1e-12:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    else:
        inv = 1.0 / math.sqrt(n2)
        w, x, y, z = w * inv, x * inv, y * inv, z * inv
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    otpe.last_mnt_q4[slot, 0] = w
    otpe.last_mnt_q4[slot, 1] = x
    otpe.last_mnt_q4[slot, 2] = y
    otpe.last_mnt_q4[slot, 3] = z
    otpe.has_mnt[slot] = True


@njit(nogil=True, cache=True)
def otpe_capture_mount_rot_fix_njit(otpe: OtpeState, slot_has: np.ndarray, slot_eff_mnt_q: np.ndarray) -> None:
    for k in range(9):
        if slot_has[k] != 0:
            _capture_slot_mnt_njit(otpe, k, slot_eff_mnt_q[k])
        else:
            otpe.has_mnt[k] = False
            otpe.last_mnt_q4[k, 0] = 1.0
            otpe.last_mnt_q4[k, 1] = 0.0
            otpe.last_mnt_q4[k, 2] = 0.0
            otpe.last_mnt_q4[k, 3] = 0.0


@njit(nogil=True, cache=True)
def otpe_compute_mount_deltas_njit(otpe: OtpeState, slot_has: np.ndarray, slot_eff_mnt_q: np.ndarray) -> None:
    otpe.mnt_ddeg[:] = 0.0
    otpe.mnt_dok[:] = False
    for k in range(9):
        if (not otpe.has_mnt[k]) or slot_has[k] == 0:
            continue
        nw = np.float64(slot_eff_mnt_q[k, 0])
        nx = np.float64(slot_eff_mnt_q[k, 1])
        ny = np.float64(slot_eff_mnt_q[k, 2])
        nz = np.float64(slot_eff_mnt_q[k, 3])
        n2 = nw * nw + nx * nx + ny * ny + nz * nz
        if (not math.isfinite(n2)) or n2 < 1e-12:
            nw, nx, ny, nz = 1.0, 0.0, 0.0, 0.0
        else:
            inv = 1.0 / math.sqrt(n2)
            nw, nx, ny, nz = nw * inv, nx * inv, ny * inv, nz * inv
        dw, dx, dy, dz = qmul_s(
            nw, -nx, -ny, -nz,
            otpe.last_mnt_q4[k, 0], otpe.last_mnt_q4[k, 1], otpe.last_mnt_q4[k, 2], otpe.last_mnt_q4[k, 3],
        )
        dn = math.sqrt(dw * dw + dx * dx + dy * dy + dz * dz)
        if dn > 1e-12:
            dw, dx, dy, dz = dw / dn, dx / dn, dy / dn, dz / dn
        else:
            dw, dx, dy, dz = 1.0, 0.0, 0.0, 0.0
        if dw < 0.0:
            dw, dx, dy, dz = -dw, -dx, -dy, -dz
        otpe.mnt_ddeg[k] = 2.0 * math.atan2(math.sqrt(dx * dx + dy * dy + dz * dz), dw) * _RAD_TO_DEG
        otpe.mnt_dok[k] = True
        qto_mat3_s(dw, dx, dy, dz, otpe.mnt_dm9[k], 0)


@njit(nogil=True, cache=True)
def _otpe_update_from_arrays_core_njit(
    otpe: OtpeState,
    now_ns: int,
    pause_tracking: bool,
    sep_waist: bool,
    slot_present: np.ndarray,
    slot_send_data: np.ndarray,
    slot_needs_reset: np.ndarray,
    slot_hard_age_ms: np.ndarray,
    slot_last_ns: np.ndarray,
    slot_eligible: np.ndarray,
    slot_phys_q: np.ndarray,
    slot_world_acc: np.ndarray,
    slot_eff_mnt_q: np.ndarray,
    has_head: bool,
    hmd_pos_ok: bool,
    hmd_hard_age_ms: float,
    hmd_last_ns: int,
    hmd_pos3: np.ndarray,
    hmd_adj_q4: np.ndarray,
    ext_hmd_off_head: bool,
    ext_e0_disturbed: bool,
    use_bus: bool,
    bus_f64: np.ndarray,
    bus_i64: np.ndarray,
    bus_af: np.ndarray,
    bus_kf: np.ndarray,
    bus_ahf: np.ndarray,
    bus_pneck: np.ndarray,
    bus_susable: np.ndarray,
    bus_sfresh: np.ndarray,
    use_posture: bool,
    ps_f64: np.ndarray,
    ps_i64: np.ndarray,
    ps_u8: np.ndarray,
) -> int:
    """Full compiled equivalent of OnlineTrackerPositionEstimator.update(skeleton, now_ns).

    All 9-slot arrays are indexed in OTPE role order:
      0=pelvis(hip|waist), 1=waist(if sep_waist else pelvis), 2=chest(chest|upper_chest),
      3=L_THIGH, 4=R_THIGH, 5=L_SHIN, 6=R_SHIN, 7=L_UA, 8=R_UA.
    Quaternions are canonical [w, x, y, z].
    Returns bitmask from otpe_step_packed_njit (0 if skipped).
    """
    if pause_tracking:
        return 0
    if (
        slot_present[0] == 0
        or slot_present[2] == 0
        or slot_present[3] == 0
        or slot_present[4] == 0
        or slot_present[5] == 0
        or slot_present[6] == 0
    ):
        return 0

    l_ok = (slot_present[7] != 0) and (slot_needs_reset[7] == 0) and (slot_send_data[7] != 0)
    r_ok = (slot_present[8] != 0) and (slot_needs_reset[8] == 0) and (slot_send_data[8] != 0)
    otpe.u8[U_HAS_WAIST] = 1 if sep_waist else 0
    otpe.u8[U_HAS_LEFT_ARM] = 1 if l_ok else 0
    otpe.u8[U_HAS_RIGHT_ARM] = 1 if r_ok else 0

    if otpe.u8[U_HAS_CLEAN_RESET] == 0:
        return 0
    for req_i in range(7):
        if req_i == 1 and (not sep_waist):
            continue
        if slot_present[req_i] != 0 and slot_send_data[req_i] != 0 and slot_needs_reset[req_i] != 0:
            return 0

    last_ns = otpe.i64[I_LAST_TICK_NS]
    dt = 0.0 if last_ns == 0 else (now_ns - last_ns) * 1e-9
    otpe.i64[I_LAST_TICK_NS] = now_ns

    for idx in range(9):
        b_i = idx * 12
        ro = idx * 9
        if idx == 1 and (not sep_waist):
            src = 0
            has_tr = True
        elif idx == 7:
            src = 7
            has_tr = l_ok
        elif idx == 8:
            src = 8
            has_tr = r_ok
        else:
            src = idx
            has_tr = slot_present[idx] != 0

        if not has_tr:
            otpe.svf[0, b_i : b_i + 12] = 0.0
            otpe.svf[0, b_i + 3] = 1.0
            otpe.svf[0, b_i + 7] = 1.0
            otpe.svf[0, b_i + 11] = 1.0
            otpe.r_adj[ro : ro + 9] = 0.0
            otpe.r_adj[ro] = 1.0
            otpe.r_adj[ro + 4] = 1.0
            otpe.r_adj[ro + 8] = 1.0
            otpe.slot_f[SF_MAX_AGE, idx] = MAX_AGE_MS
            otpe.slot_b[SB_EXCL, idx] = True
            otpe.age_scr[idx] = 0.0
            continue

        ma = np.float64(slot_hard_age_ms[src])
        otpe.slot_f[SF_MAX_AGE, idx] = ma
        if slot_send_data[src] == 0:
            otpe.slot_b[SB_EXCL, idx] = True
            otpe.r_adj[ro : ro + 9] = 0.0
            otpe.age_scr[idx] = 1e9
            continue

        excl = slot_eligible[src] == 0
        otpe.slot_b[SB_EXCL, idx] = excl
        if not otpe.has_mnt[idx]:
            _capture_slot_mnt_njit(otpe, idx, slot_eff_mnt_q[src])

        qw = np.float64(slot_phys_q[src, 0])
        qx = np.float64(slot_phys_q[src, 1])
        qy = np.float64(slot_phys_q[src, 2])
        qz = np.float64(slot_phys_q[src, 3])
        if (not math.isfinite(qw + qx + qy + qz)) or (qw * qw + qx * qx + qy * qy + qz * qz <= 1e-24):
            otpe.r_adj[ro : ro + 9] = 0.0
            otpe.age_scr[idx] = 1e9
            continue

        lns = slot_last_ns[src]
        age = max(0.0, (now_ns - lns) * 1e-6) if lns > 0 else 0.0
        if excl:
            if age <= ma:
                qto_mat3_s(qw, qx, qy, qz, otpe.r_adj, ro)
            else:
                otpe.r_adj[ro : ro + 9] = 0.0
            otpe.age_scr[idx] = 1e9
            continue

        ax = np.float64(slot_world_acc[src, 0])
        ay = np.float64(slot_world_acc[src, 1])
        az = np.float64(slot_world_acc[src, 2])
        if not math.isfinite(ax + ay + az):
            otpe.r_adj[ro : ro + 9] = 0.0
            otpe.age_scr[idx] = 1e9
            continue

        otpe.age_scr[idx] = age
        if age > ma:
            otpe.r_adj[ro : ro + 9] = 0.0
            continue

        otpe.svf[0, b_i] = ax
        otpe.svf[0, b_i + 1] = ay
        otpe.svf[0, b_i + 2] = az
        qto_mat3_s(qw, qx, qy, qz, otpe.svf[0], b_i + 3)
        for m in range(9):
            otpe.r_adj[ro + m] = otpe.svf[0, b_i + 3 + m]

    otpe.f64[F_HMD_MAX_AGE] = hmd_hard_age_ms if has_head else MAX_AGE_MS
    pos_hmd = has_head and hmd_pos_ok
    h_age = (max(0.0, (now_ns - hmd_last_ns) * 1e-6) if hmd_last_ns > 0 else 0.0) if pos_hmd else 1e9
    has_q = False
    hqw, hqx, hqy, hqz = 1.0, 0.0, 0.0, 0.0
    has_inv = False
    if has_head:
        hpx = np.float64(hmd_pos3[0])
        hpy = np.float64(hmd_pos3[1])
        hpz = np.float64(hmd_pos3[2])
        hqw = np.float64(hmd_adj_q4[0])
        hqx = np.float64(hmd_adj_q4[1])
        hqy = np.float64(hmd_adj_q4[2])
        hqz = np.float64(hmd_adj_q4[3])
        has_q = math.isfinite(hqw + hqx + hqy + hqz) and (hqw * hqw + hqx * hqx + hqy * hqy + hqz * hqz > 1e-24)
        if (not math.isfinite(hpx + hpy + hpz)) or (not has_q):
            has_inv = True
            if pos_hmd:
                h_age = 1e9
        else:
            otpe.p_hmd[0] = hpx
            otpe.p_hmd[1] = hpy
            otpe.p_hmd[2] = hpz
    else:
        otpe.p_hmd[0] = 0.0
        otpe.p_hmd[1] = 0.0
        otpe.p_hmd[2] = 0.0

    otpe.u8[U_EXT_HMD_OFF_HEAD] = 1 if ext_hmd_off_head else 0
    otpe.u8[U_EXT_E0_DISTURBED] = 1 if ext_e0_disturbed else 0
    return _otpe_step_packed_core_njit(
        otpe, dt, otpe.age_scr, True, has_q, hqw, hqx, hqy, hqz, h_age, pos_hmd, has_inv, not has_inv,
        use_bus, bus_f64, bus_i64, bus_af, bus_kf, bus_ahf, bus_pneck, bus_susable, bus_sfresh,
        use_posture, ps_f64, ps_i64, ps_u8,
    )


@njit(nogil=True, cache=True)
def otpe_update_from_arrays_njit(
    otpe: OtpeState,
    now_ns: int,
    pause_tracking: bool,
    sep_waist: bool,
    slot_present: np.ndarray,
    slot_send_data: np.ndarray,
    slot_needs_reset: np.ndarray,
    slot_hard_age_ms: np.ndarray,
    slot_last_ns: np.ndarray,
    slot_eligible: np.ndarray,
    slot_phys_q: np.ndarray,
    slot_world_acc: np.ndarray,
    slot_eff_mnt_q: np.ndarray,
    has_head: bool,
    hmd_pos_ok: bool,
    hmd_hard_age_ms: float,
    hmd_last_ns: int,
    hmd_pos3: np.ndarray,
    hmd_adj_q4: np.ndarray,
    ext_hmd_off_head: bool,
    ext_e0_disturbed: bool,
) -> int:
    return _otpe_update_from_arrays_core_njit(
        otpe, now_ns, pause_tracking, sep_waist,
        slot_present, slot_send_data, slot_needs_reset, slot_hard_age_ms, slot_last_ns,
        slot_eligible, slot_phys_q, slot_world_acc, slot_eff_mnt_q,
        has_head, hmd_pos_ok, hmd_hard_age_ms, hmd_last_ns, hmd_pos3, hmd_adj_q4,
        ext_hmd_off_head, ext_e0_disturbed,
        False, otpe.f64, otpe.i64, otpe.a_f, otpe.k_f, otpe.ah_f, otpe.p_hmd,
        otpe.slot_b[SB_USABLE], otpe.slot_b[SB_FRESH],
        False, otpe.f64, otpe.i64, otpe.u8,
    )


@njit(nogil=True, cache=True)
def otpe_evaluate_m4a_reanchor_njit(
    otpe: OtpeState,
    solve_seq: int,
    window_end_t_sec: float,
    t_solve_sec: float,
    window_strap_clean: np.ndarray,
    u_win_bg: np.ndarray,
) -> bool:
    """Wave 4B M4a: 2-window disjoint pure-window strap re-anchor (E0..E5 only)."""
    sci = otpe.i64
    if solve_seq == sci[I_LAST_M4A_SEQ]:
        return False
    sci[I_LAST_M4A_SEQ] = solve_seq
    t_end = window_end_t_sec if window_end_t_sec > 0.0 else t_solve_sec
    if not math.isfinite(t_end):
        return False
    all_locked_now = otpe_is_locked_green_njit(otpe)
    eb = otpe.edge_b
    ef = otpe.edge_f
    any_reanchored = False

    for e in range(M4A_EDGE_COUNT):
        if not otpe_is_edge_solved_njit(otpe, e):
            _clear_m4a_state_for_edge_njit(otpe, e)
            continue
        locked_edge = eb[EB_GREEN, e] and (not eb[EB_VER, e]) and (eb[EB_VLOCK, e] or all_locked_now)
        if not locked_edge:
            _clear_m4a_state_for_edge_njit(otpe, e)
            continue
        if not bool(window_strap_clean[e]):
            continue
        finite_win = True
        for i in range(6):
            if not math.isfinite(np.float64(u_win_bg[e, i])):
                finite_win = False
                break
        if not finite_win:
            continue

        u_on = otpe.u_online_hat[e]
        dvp0 = np.float64(u_win_bg[e, 0]) - u_on[0]
        dvp1 = np.float64(u_win_bg[e, 1]) - u_on[1]
        dvp2 = np.float64(u_win_bg[e, 2]) - u_on[2]
        dvc0 = np.float64(u_win_bg[e, 3]) - u_on[3]
        dvc1 = np.float64(u_win_bg[e, 4]) - u_on[4]
        dvc2 = np.float64(u_win_bg[e, 5]) - u_on[5]
        norm_p2 = math.sqrt(dvp0 * dvp0 + dvp1 * dvp1 + dvp2 * dvp2)
        norm_c2 = math.sqrt(dvc0 * dvc0 + dvc1 * dvc1 + dvc2 * dvc2)
        mag2 = max(norm_p2, norm_c2)

        if mag2 < M4A_SHIFT_THRESH_M:
            otpe.m4a_has_pending[e] = False
            continue
        if (not otpe.m4a_has_pending[e]) or (t_end < otpe.m4a_pending_t1[e]):
            otpe.m4a_pending_dv[e, 0] = dvp0
            otpe.m4a_pending_dv[e, 1] = dvp1
            otpe.m4a_pending_dv[e, 2] = dvp2
            otpe.m4a_pending_dv[e, 3] = dvc0
            otpe.m4a_pending_dv[e, 4] = dvc1
            otpe.m4a_pending_dv[e, 5] = dvc2
            otpe.m4a_pending_t1[e] = t_end
            otpe.m4a_has_pending[e] = True
            continue
        if (t_end - otpe.m4a_pending_t1[e]) < (M4A_DISJOINT_SEP_S - M4A_DISJOINT_TOL_S):
            continue

        prev0 = otpe.m4a_pending_dv[e, 0]
        prev1 = otpe.m4a_pending_dv[e, 1]
        prev2 = otpe.m4a_pending_dv[e, 2]
        prev3 = otpe.m4a_pending_dv[e, 3]
        prev4 = otpe.m4a_pending_dv[e, 4]
        prev5 = otpe.m4a_pending_dv[e, 5]
        norm_p1 = math.sqrt(prev0 * prev0 + prev1 * prev1 + prev2 * prev2)
        norm_c1 = math.sqrt(prev3 * prev3 + prev4 * prev4 + prev5 * prev5)
        parent_ok = (
            (norm_p1 >= M4A_SHIFT_THRESH_M)
            and (norm_p2 >= M4A_SHIFT_THRESH_M)
            and (((prev0 * dvp0 + prev1 * dvp1 + prev2 * dvp2) / max(norm_p1 * norm_p2, 1e-12)) >= M4A_COS_THRESH)
        )
        child_ok = (
            (norm_c1 >= M4A_SHIFT_THRESH_M)
            and (norm_c2 >= M4A_SHIFT_THRESH_M)
            and (((prev3 * dvc0 + prev4 * dvc1 + prev5 * dvc2) / max(norm_c1 * norm_c2, 1e-12)) >= M4A_COS_THRESH)
        )

        if parent_ok or child_ok:
            for i in range(6):
                u_on[i] = np.float64(u_win_bg[e, i])
            _clamp_anat(e, u_on, otpe.bones)
            for i in range(6):
                otpe.u_prior[e, i] = u_on[i]
            otpe.gram[e, :] = 0.0
            otpe.rhs[e, :] = 0.0
            ef[EF_WDT, e] = 0.0
            ef[EF_LAM, e] = WARM_LAMBDA
            eb[EB_VLOCK, e] = True
            otpe.b_stats[e, :, :] = 0.0
            if ef[EF_ONEIG, e] < SIGMA_MIN_THRESH:
                ef[EF_ONEIG, e] = SIGMA_MIN_THRESH
            eb[EB_SLIP, e] = False
            otpe.slip_bad[e] = 0
            ef[EF_SEXC, e] = 0.0
            ef[EF_SY2, e] = 0.0
            otpe.m4a_has_pending[e] = False
            otpe.bg_b[e, :] = False
            otpe.bg_f[e, 54] = 0.0
            _fuse_bg(otpe, e)
            sci[I_PENDING_BG_REANCHOR_MASK] |= 1 << e
            sci[I_M4A_REANCHOR_COUNT] += 1
            sci[I_ONLINE_STRAP_VER] += 1
            any_reanchored = True
        else:
            otpe.m4a_pending_dv[e, 0] = dvp0
            otpe.m4a_pending_dv[e, 1] = dvp1
            otpe.m4a_pending_dv[e, 2] = dvp2
            otpe.m4a_pending_dv[e, 3] = dvc0
            otpe.m4a_pending_dv[e, 4] = dvc1
            otpe.m4a_pending_dv[e, 5] = dvc2
            otpe.m4a_pending_t1[e] = t_end

    return any_reanchored


@njit(nogil=True, cache=True)
def otpe_get_online_strap_version_njit(otpe: OtpeState) -> int:
    return int(otpe.i64[I_ONLINE_STRAP_VER])


@njit(nogil=True, cache=True)
def otpe_copy_online_strap_snapshot_njit(otpe: OtpeState, dst54: np.ndarray) -> int:
    all_locked = otpe_is_locked_green_njit(otpe)
    eb = otpe.edge_b
    locked_mask = 0
    n = min(9, dst54.size // 6)
    for e in range(n):
        base = e * 6
        for i in range(6):
            dst54[base + i] = otpe.u_online_hat[e, i]
        if otpe_is_edge_solved_njit(otpe, e) and eb[EB_GREEN, e] and (not eb[EB_VER, e]) and (eb[EB_VLOCK, e] or all_locked):
            locked_mask |= 1 << e
    return locked_mask


@njit(nogil=True, cache=True)
def otpe_consume_pending_bg_reanchor_mask_njit(otpe: OtpeState) -> int:
    m = int(otpe.i64[I_PENDING_BG_REANCHOR_MASK])
    otpe.i64[I_PENDING_BG_REANCHOR_MASK] = 0
    return m


@njit(nogil=True, cache=True)
def otpe_apply_bgref_njit(
    otpe: OtpeState,
    valid: bool,
    mount_epoch: int,
    solve_seq: int,
    min_eig_bg: np.ndarray,
    u_bg: np.ndarray,
    g_bg: np.ndarray,
    slip_clean_bg: np.ndarray,
    has_rhs_bg: np.ndarray,
    rhs_bg: np.ndarray,
    window_end_t_sec: float,
    t_solve_sec: float,
    window_strap_clean: np.ndarray,
    u_win_bg: np.ndarray,
) -> bool:
    """Apply published BgRef strap estimate arrays into OtpeState."""
    if not valid:
        return False
    sci = otpe.i64
    if mount_epoch != sci[I_MOUNT_EPOCH] or solve_seq < sci[I_MIN_BG_SEQ] or solve_seq == sci[I_LAST_BG_SEQ]:
        return False
    sci[I_LAST_BG_SEQ] = solve_seq
    sci[I_BG_HAS_CACHE] = 1
    sci[I_BG_EPOCH] = mount_epoch
    any_u = False
    eb = otpe.edge_b
    bgf = otpe.bg_f
    bgb = otpe.bg_b

    for e in range(9):
        if not otpe_is_edge_solved_njit(otpe, e):
            continue
        mev = np.float64(min_eig_bg[e])
        ok_bg = (
            e != 6
            and e != 7
            and bool(slip_clean_bg[e])
            and math.isfinite(mev)
            and mev >= _g_eig(e)
            and (not eb[EB_SLIP, e])
            and (not eb[EB_VER, e])
        )
        if ok_bg:
            for i in range(6):
                if not math.isfinite(np.float64(u_bg[e, i])):
                    ok_bg = False
                    break
        if ok_bg:
            for i in range(36):
                if not math.isfinite(np.float64(g_bg[e, i])):
                    ok_bg = False
                    break
        if ok_bg:
            if bgb[e, 2]:
                dp2 = (
                    (np.float64(u_bg[e, 0]) - bgf[e, 48]) ** 2
                    + (np.float64(u_bg[e, 1]) - bgf[e, 49]) ** 2
                    + (np.float64(u_bg[e, 2]) - bgf[e, 50]) ** 2
                )
                dc2 = (
                    (np.float64(u_bg[e, 3]) - bgf[e, 51]) ** 2
                    + (np.float64(u_bg[e, 4]) - bgf[e, 52]) ** 2
                    + (np.float64(u_bg[e, 5]) - bgf[e, 53]) ** 2
                )
                du = max(math.sqrt(dp2), math.sqrt(dc2))
            else:
                du = 9.99
            for i in range(6):
                bgf[e, i] = np.float64(u_bg[e, i])
            for i in range(36):
                bgf[e, 6 + i] = np.float64(g_bg[e, i])
            bgf[e, 54] = mev
            rok = bool(has_rhs_bg[e])
            if rok:
                for i in range(6):
                    if not math.isfinite(np.float64(rhs_bg[e, i])):
                        rok = False
                        break
            if rok:
                for i in range(6):
                    bgf[e, 42 + i] = np.float64(rhs_bg[e, i])
            bgb[e, 0] = True
            bgb[e, 1] = rok
            _fuse_bg(otpe, e)
            if (not eb[EB_GREEN, e]) and bgb[e, 2] and du < STAB_THRESH_M and mev >= _g_eig(e):
                eb[EB_GREEN, e] = True
                eb[EB_SLIP, e] = False
                if du * 100.0 < otpe.edge_f[EF_STAB, e]:
                    otpe.edge_f[EF_STAB, e] = du * 100.0
                sci[I_ONLINE_STRAP_VER] += 1
            for i in range(6):
                bgf[e, 48 + i] = np.float64(u_bg[e, i])
            bgb[e, 2] = True
            any_u = True
        else:
            bgb[e, 0] = False
            bgb[e, 1] = False
            bgf[e, 54] = 0.0
            if not eb[EB_VER, e]:
                _fuse_bg(otpe, e)
    if otpe_evaluate_m4a_reanchor_njit(otpe, solve_seq, window_end_t_sec, t_solve_sec, window_strap_clean, u_win_bg):
        any_u = True
    _pub_snap(otpe)
    if any_u:
        _sync_snap_meig(otpe)
    return any_u


@njit(nogil=True, cache=True)
def otpe_clear_bgref_njit(otpe: OtpeState) -> None:
    otpe.i64[I_LAST_BG_SEQ] = -1
    otpe.i64[I_BG_HAS_CACHE] = 0
    otpe.i64[I_BG_EPOCH] = -1
    otpe.bg_b[:, :] = False
    otpe.bg_f[:, 54] = 0.0
    _clear_m4a_state_njit(otpe)
    for e in range(9):
        if otpe_is_edge_solved_njit(otpe, e) and (not otpe.edge_b[EB_VER, e]):
            _fuse_bg(otpe, e)
    _pub_snap(otpe)
    _sync_snap_meig(otpe)


@njit(nogil=True, cache=True)
def otpe_reset_filter_njit(otpe: OtpeState, warmup_s: float) -> None:
    otpe.i64[I_LAST_TICK_NS] = 0
    _reset_filt(otpe, warmup_s)


@njit(nogil=True, cache=True)
def otpe_reset_yaw_njit(otpe: OtpeState, warmup_s: float = RESET_WARMUP_S) -> None:
    otpe_reset_filter_njit(otpe, warmup_s)
    otpe.u8[U_EXT_HMD_OFF_HEAD] = 0
    otpe.u8[U_EXT_E0_DISTURBED] = 0
    otpe.f64[F_E0_COOLDOWN] = 0.0
    eb = otpe.edge_b
    ef = otpe.edge_f
    for e in range(9):
        eb[EB_CYAW, e] = False
        otpe.yaw_al[e, 0] = 1.0
        otpe.yaw_al[e, 1] = 0.0
        otpe.yaw_al[e, 2] = 0.0
        otpe.yaw_al[e, 3] = 0.0
        otpe.yaw_al[e, 4] = 0.0
        otpe.yaw_al[e, 5] = 0.0
        if eb[EB_GREEN, e] and (not eb[EB_VER, e]):
            ef[EF_SY2, e] = 0.0
            ef[EF_SEXC, e] = 0.0
            ef[EF_VNEXT, e] = 0.0
            otpe.b_stats[e, :, :] = 0.0


@njit(nogil=True, cache=True)
def otpe_set_head_neck_offsets_njit(otpe: OtpeState, head_shift: float, neck_len: float) -> None:
    otpe.bones[6] = max(0.0, head_shift)
    otpe.bones[7] = max(0.0, neck_len)


@njit(nogil=True, cache=True)
def otpe_set_active_topology_njit(otpe: OtpeState, has_waist: bool, has_left_arm: bool, has_right_arm: bool) -> None:
    otpe.u8[U_HAS_WAIST] = 1 if has_waist else 0
    otpe.u8[U_HAS_LEFT_ARM] = 1 if has_left_arm else 0
    otpe.u8[U_HAS_RIGHT_ARM] = 1 if has_right_arm else 0


@njit(nogil=True, cache=True)
def otpe_set_nominal_priors_njit(
    otpe: OtpeState,
    upper_chest_len: float,
    chest_len: float,
    waist_len: float,
    hip_len: float,
    upper_leg_len: float,
    lower_leg_len: float,
    upper_arm_len: float,
    hips_width: float,
    shoulders_width: float,
    use_anatomical_cold_priors: bool,
) -> bool:
    b = otpe.bones
    b[0] = max(0.02, hip_len)
    b[1] = max(0.10, upper_chest_len + chest_len)
    b[2] = max(0.05, waist_len)
    b[3] = max(0.10, upper_leg_len)
    b[4] = max(0.10, lower_leg_len)
    b[5] = max(0.10, upper_arm_len)
    ef = otpe.edge_f
    ef[EF_CLEN, 0] = 0.5 * (b[0] + b[2])
    ef[EF_CLEN, 1] = 0.5 * (b[2] + b[1])
    ef[EF_CLEN, 2] = b[3]
    ef[EF_CLEN, 3] = b[3]
    ef[EF_CLEN, 4] = 0.5 * (b[3] + b[4])
    ef[EF_CLEN, 5] = 0.5 * (b[3] + b[4])
    ef[EF_CLEN, 6] = b[5]
    ef[EF_CLEN, 7] = b[5]
    ef[EF_CLEN, 8] = 0.5 * (b[0] + b[2] + b[1])

    otpe.u8[U_LAST_USE_ANAT] = 1 if use_anatomical_cold_priors else 0
    _fill_priors_njit(
        otpe.u_minimax,
        upper_chest_len, chest_len, waist_len, hip_len,
        upper_leg_len, lower_leg_len, upper_arm_len, hips_width, shoulders_width,
        False,
    )
    if use_anatomical_cold_priors:
        _fill_priors_njit(
            otpe.u_nominal,
            upper_chest_len, chest_len, waist_len, hip_len,
            upper_leg_len, lower_leg_len, upper_arm_len, hips_width, shoulders_width,
            True,
        )
    else:
        otpe.u_nominal[:, :] = otpe.u_minimax[:, :]

    otpe.u_ch_prior[0] = 0.0
    otpe.u_ch_prior[1] = max(0.14, b[1] * 0.45)
    otpe.u_ch_prior[2] = 0.0
    ws = otpe.u8[U_WARM_STARTED] != 0
    eb = otpe.edge_b
    upd = False
    for e in range(9):
        if not (ws or eb[EB_GREEN, e] or eb[EB_VER, e] or eb[EB_VLOCK, e]):
            for i in range(6):
                v = otpe.u_nominal[e, i]
                otpe.u_prior[e, i] = v
                otpe.u_online_hat[e, i] = v
                otpe.u_hat[e, i] = v
            upd = True
            if e == 6 or e == 7:
                ai = e - 6
                for i in range(6):
                    vm = otpe.u_minimax[e, i]
                    otpe.u_arm_online[ai, i] = vm
                    otpe.u_arm[ai, i] = vm
    if not ws:
        otpe.u_ch_hat[:] = otpe.u_ch_prior[:]
    _pub_snap(otpe)
    if upd:
        otpe.i64[I_ONLINE_STRAP_VER] += 1
        _sync_snap_meig(otpe)
    return upd


@njit(nogil=True, cache=True)
def _rot6_njit(dm9: np.ndarray, v: np.ndarray, dp: float, dc: float, ps: int, cs: int, out6: np.ndarray) -> None:
    if dp > MOUNT_ROT_APPLY_MIN_DEG:
        mp = dm9[ps]
        v0, v1, v2 = v[0], v[1], v[2]
        out6[0] = mp[0] * v0 + mp[1] * v1 + mp[2] * v2
        out6[1] = mp[3] * v0 + mp[4] * v1 + mp[5] * v2
        out6[2] = mp[6] * v0 + mp[7] * v1 + mp[8] * v2
    else:
        out6[0], out6[1], out6[2] = v[0], v[1], v[2]
    if dc > MOUNT_ROT_APPLY_MIN_DEG:
        mc = dm9[cs]
        v3, v4, v5 = v[3], v[4], v[5]
        out6[3] = mc[0] * v3 + mc[1] * v4 + mc[2] * v5
        out6[4] = mc[3] * v3 + mc[4] * v4 + mc[5] * v5
        out6[5] = mc[6] * v3 + mc[7] * v4 + mc[8] * v5
    else:
        out6[3], out6[4], out6[5] = v[3], v[4], v[5]


@njit(nogil=True, cache=True)
def otpe_reset_mounting_or_full_njit(
    otpe: OtpeState,
    has_skel: bool,
    skel_offsets21: np.ndarray,
    has_core_topo: bool,
    sep_waist: bool,
    has_left_arm: bool,
    has_right_arm: bool,
    slot_has: np.ndarray,
    slot_eff_mnt_q: np.ndarray,
) -> None:
    """Compiled equivalent of on_mounting_or_full_reset / on_mounting_reset / on_full_reset."""
    had_c = otpe.u8[U_HAS_CLEAN_RESET] != 0
    otpe.u8[U_HAS_CLEAN_RESET] = 1
    sci = otpe.i64
    vmask = int(sci[I_AUTOCAL_VERIFIED_MASK])
    sci[I_AUTOCAL_VERIFIED_MASK] = 0
    sci[I_MOUNT_EPOCH] += 1
    sci[I_LAST_BG_SEQ] = -1
    sci[I_BG_HAS_CACHE] = 0
    sci[I_HIST_COUNT] = 0
    sci[I_HIST_WRITE] = 0
    sci[I_LOCKED_GREEN] = 0
    sci[I_PERSISTED] = 0
    sci[I_LOGGED_REJ] = 0
    sci[I_BG_EPOCH] = -1
    otpe.bg_b[:, :] = False
    otpe.bg_f[:, 54] = 0.0
    _clear_m4a_state_njit(otpe)

    otpe_reset_filter_njit(otpe, RESET_WARMUP_S)
    otpe.u8[U_EXT_HMD_OFF_HEAD] = 0
    otpe.u8[U_EXT_E0_DISTURBED] = 0
    otpe.f64[F_E0_COOLDOWN] = 0.0
    otpe.f64[F_AUX_E8_REM] = AUX_E8_POST_LOCK_GRACE_S

    if has_skel:
        otpe_set_head_neck_offsets_njit(otpe, np.float64(skel_offsets21[0]), np.float64(skel_offsets21[1]))
        if has_core_topo:
            otpe.u8[U_HAS_WAIST] = 1 if sep_waist else 0
            otpe.u8[U_HAS_LEFT_ARM] = 1 if has_left_arm else 0
            otpe.u8[U_HAS_RIGHT_ARM] = 1 if has_right_arm else 0
        otpe_set_nominal_priors_njit(
            otpe,
            np.float64(skel_offsets21[2]),
            np.float64(skel_offsets21[3]),
            np.float64(skel_offsets21[5]),
            np.float64(skel_offsets21[6]),
            np.float64(skel_offsets21[9]),
            np.float64(skel_offsets21[10]),
            np.float64(skel_offsets21[16]),
            np.float64(skel_offsets21[8]),
            np.float64(skel_offsets21[15]),
            otpe.u8[U_LAST_USE_ANAT] != 0,
        )
        otpe_compute_mount_deltas_njit(otpe, slot_has, slot_eff_mnt_q)
    else:
        otpe.mnt_ddeg[:] = 0.0
        otpe.mnt_dok[:] = False

    eb = otpe.edge_b
    ef = otpe.edge_f
    t6 = np.empty(6, np.float64)
    a6 = np.empty(6, np.float64)
    any_tr = False

    for e in range(9):
        tr_ok = bool(eb[EB_WARM, e] or (had_c and eb[EB_GREEN, e] and ef[EF_ONEIG, e] >= _g_eig(e)))
        ps = int(EDGE_PARENT[e])
        cs = int(EDGE_CHILD[e])
        dp = otpe.mnt_ddeg[ps] if otpe.mnt_dok[ps] else 0.0
        dc = otpe.mnt_ddeg[cs] if otpe.mnt_dok[cs] else 0.0
        if tr_ok and max(dp, dc) > MOUNT_ROT_APPLY_MIN_DEG:
            if max(dp, dc) <= MOUNT_ROT_INVALIDATE_DEG:
                _rot6_njit(otpe.mnt_dm9, otpe.u_hat[e], dp, dc, ps, cs, t6)
                ok_t6 = _valid_geom(e, t6[0], t6[1], t6[2], t6[3], t6[4], t6[5]) and _within_nom_njit(
                    otpe.u_nominal, otpe.bones, e, t6[0], t6[1], t6[2], t6[3], t6[4], t6[5]
                )
            else:
                ok_t6 = False
            if ok_t6:
                otpe.u_hat[e, :] = t6[:]
                if e == 6 or e == 7:
                    ai = e - 6
                    if eb[EB_WARM, e]:
                        otpe.u_arm_online[ai, :] = t6[:]
                        otpe.u_arm[ai, :] = t6[:]
                    else:
                        _rot6_njit(otpe.mnt_dm9, otpe.u_arm[ai], dp, dc, ps, cs, a6)
                        if _valid_geom(e, a6[0], a6[1], a6[2], a6[3], a6[4], a6[5]) and _within_nom_njit(
                            otpe.u_nominal, otpe.bones, e, a6[0], a6[1], a6[2], a6[3], a6[4], a6[5]
                        ):
                            otpe.u_arm_online[ai, :] = a6[:]
                            otpe.u_arm[ai, :] = a6[:]
                        else:
                            otpe.u_arm_online[ai, :] = otpe.u_minimax[e, :]
                            otpe.u_arm[ai, :] = otpe.u_minimax[e, :]
            else:
                tr_ok = False
                eb[EB_WARM, e] = False

        if tr_ok:
            any_tr = any_tr or otpe_is_edge_active_njit(otpe, e)
            otpe.gram[e, :] = 0.0
            otpe.rhs[e, :] = 0.0
            ef[EF_WDT, e] = 0.0
            _clear_bout_yaw_njit(otpe, e)
            if e == 6 or e == 7:
                otpe.arm_gr[e - 6, :] = 0.0
            for i in range(6):
                v = otpe.u_hat[e, i]
                otpe.u_prior[e, i] = v
                otpe.u_online_hat[e, i] = v
            ef[EF_LAM, e] = WARM_LAMBDA
            eb[EB_GREEN, e] = True
            ver_edge = ((vmask & (1 << e)) != 0) and (max(dp, dc) <= MOUNT_ROT_APPLY_MIN_DEG)
            if ver_edge:
                eb[EB_VER, e] = False
                eb[EB_VLOCK, e] = True
                eb[EB_SLIP, e] = False
                otpe.slip_bad[e] = 0
                ef[EF_SCLK, e] = -SLIP_BOUT_SEP_S
            else:
                eb[EB_VLOCK, e] = False
                eb[EB_VER, e] = True
            me_val = max(ef[EF_ONEIG, e], _g_eig(e))
            ef[EF_ONEIG, e] = me_val
            otpe.edge_min_eig[e] = me_val
            ef[EF_STAB, e] = 0.0
        else:
            _reset_edge_njit(otpe, e)

    if vmask != 0:
        all_ver_lck = True
        any_act = False
        for e in range(9):
            if otpe_is_edge_active_njit(otpe, e):
                any_act = True
                if not (eb[EB_GREEN, e] and (not eb[EB_VER, e]) and eb[EB_VLOCK, e]):
                    all_ver_lck = False
                    break
        if any_act and all_ver_lck:
            sci[I_LOCKED_GREEN] = 1

    ch_d = otpe.mnt_ddeg[2] if otpe.mnt_dok[2] else 0.0
    if any_tr:
        if ch_d > MOUNT_ROT_APPLY_MIN_DEG:
            otpe.gram_ch[:] = 0.0
            otpe.rhs_ch[:] = 0.0
            m2 = otpe.mnt_dm9[2]
            c0, c1, c2 = otpe.u_ch_hat[0], otpe.u_ch_hat[1], otpe.u_ch_hat[2]
            t3_0 = m2[0] * c0 + m2[1] * c1 + m2[2] * c2
            t3_1 = m2[3] * c0 + m2[4] * c1 + m2[5] * c2
            t3_2 = m2[6] * c0 + m2[7] * c1 + m2[8] * c2
            cn = math.sqrt(t3_0 * t3_0 + t3_1 * t3_1 + t3_2 * t3_2)
            if ch_d <= MOUNT_ROT_INVALIDATE_DEG and math.isfinite(cn) and cn <= MAX_LEVER_M and t3_1 >= 0.05:
                otpe.u_ch_hat[0], otpe.u_ch_hat[1], otpe.u_ch_hat[2] = t3_0, t3_1, t3_2
            else:
                otpe.u_ch_hat[:] = otpe.u_ch_prior[:]
        else:
            otpe.gram_ch[:] *= 0.25
            otpe.rhs_ch[:] *= 0.25
        otpe.f64[F_NEXT_SOLVE] = otpe.f64[F_ELAPSED] + 1.0
    else:
        otpe.f64[F_T_ACCUM] = 0.0
        otpe.f64[F_ELAPSED] = 0.0
        otpe.f64[F_NEXT_SOLVE] = 1.0
        sci[I_N_UPDATES] = 0
        otpe.gram_ch[:] = 0.0
        otpe.rhs_ch[:] = 0.0
        otpe.f64[F_LAMBDA_PRIOR] = COLD_LAMBDA
        otpe.u_ch_hat[:] = otpe.u_ch_prior[:]

    if has_skel:
        otpe_capture_mount_rot_fix_njit(otpe, slot_has, slot_eff_mnt_q)
    sci[I_ONLINE_STRAP_VER] += 1
    _pub_snap(otpe)
    _sync_snap_meig(otpe)


@njit(nogil=True, cache=True)
def otpe_reset_cold_njit(
    otpe: OtpeState,
    has_skel: bool,
    skel_offsets21: np.ndarray,
    has_core_topo: bool,
    sep_waist: bool,
    has_left_arm: bool,
    has_right_arm: bool,
    slot_has: np.ndarray,
    slot_eff_mnt_q: np.ndarray,
) -> None:
    """Compiled equivalent of reset_cold."""
    otpe_reset_filter_njit(otpe, RESET_WARMUP_S)
    scf = otpe.f64
    sci = otpe.i64
    scf[F_Y_STAND] = 0.0
    scf[F_E0_COOLDOWN] = 0.0
    scf[F_T_ACCUM] = 0.0
    scf[F_ELAPSED] = 0.0
    scf[F_AUX_E8_REM] = AUX_E8_POST_LOCK_GRACE_S
    scf[F_NEXT_SOLVE] = 1.0
    sci[I_Y_STAND_N] = 0
    sci[I_N_UPDATES] = 0
    sci[I_HIST_COUNT] = 0
    sci[I_HIST_WRITE] = 0
    sci[I_LOCKED_GREEN] = 0
    sci[I_AUTOCAL_VERIFIED_MASK] = 0
    sci[I_PERSISTED] = 0
    sci[I_LOGGED_REJ] = 0
    sci[I_BG_HAS_CACHE] = 0
    sci[I_BG_EPOCH] = -1
    otpe.u8[U_EXT_HMD_OFF_HEAD] = 0
    otpe.u8[U_EXT_E0_DISTURBED] = 0
    otpe.u8[U_WARM_STARTED] = 0
    scf[F_LAMBDA_PRIOR] = COLD_LAMBDA
    otpe.slot_f[SF_QDT, :] = 0.0
    otpe.q_ktk[:, :] = 0.0
    otpe.gram_ch[:] = 0.0
    otpe.rhs_ch[:] = 0.0
    if sci[I_LAST_BG_SEQ] >= 0:
        nxt = sci[I_LAST_BG_SEQ] + 1
        if nxt > sci[I_MIN_BG_SEQ]:
            sci[I_MIN_BG_SEQ] = nxt
    for e in range(9):
        _reset_edge_njit(otpe, e)
    _clear_m4a_state_njit(otpe)
    if has_skel:
        otpe_set_head_neck_offsets_njit(otpe, np.float64(skel_offsets21[0]), np.float64(skel_offsets21[1]))
        if has_core_topo:
            otpe.u8[U_HAS_WAIST] = 1 if sep_waist else 0
            otpe.u8[U_HAS_LEFT_ARM] = 1 if has_left_arm else 0
            otpe.u8[U_HAS_RIGHT_ARM] = 1 if has_right_arm else 0
        otpe_set_nominal_priors_njit(
            otpe,
            np.float64(skel_offsets21[2]),
            np.float64(skel_offsets21[3]),
            np.float64(skel_offsets21[5]),
            np.float64(skel_offsets21[6]),
            np.float64(skel_offsets21[9]),
            np.float64(skel_offsets21[10]),
            np.float64(skel_offsets21[16]),
            np.float64(skel_offsets21[8]),
            np.float64(skel_offsets21[15]),
            otpe.u8[U_LAST_USE_ANAT] != 0,
        )
        otpe_capture_mount_rot_fix_njit(otpe, slot_has, slot_eff_mnt_q)
    else:
        otpe.u_ch_hat[:] = otpe.u_ch_prior[:]
    sci[I_ONLINE_STRAP_VER] += 1
    _pub_snap(otpe)
    _sync_snap_meig(otpe)


@njit(nogil=True, cache=True)
def otpe_reset_edges_touching_slot_njit(otpe: OtpeState, slot: int, preserve_prior: bool = False) -> None:
    if slot < 0 or slot >= 9:
        return
    otpe.slot_b[SB_INIT, slot] = False
    otpe.slot_f[SF_STALE, slot] = 0.0
    otpe.slot_f[SF_QDT, slot] = 0.0
    otpe.slot_f[SF_WARM, slot] = STALE_RECOVERY_WARMUP_S
    otpe.i64[I_USABLE_MASK] &= ~(1 << slot)
    otpe.a_f[slot * 3 : slot * 3 + 3] = 0.0
    otpe.k_f[slot * 9 : slot * 9 + 9] = 0.0
    otpe.q_ktk[slot, :] = 0.0
    eb, ef, had_c = otpe.edge_b, otpe.edge_f, otpe.u8[U_HAS_CLEAN_RESET] != 0
    for e in range(9):
        if int(EDGE_PARENT[e]) != slot and int(EDGE_CHILD[e]) != slot:
            continue
        u_s = otpe.u_prior[e] if (eb[EB_VER, e] or (eb[EB_WARM, e] and not eb[EB_VLOCK, e])) else otpe.u_hat[e]
        if (
            preserve_prior
            and (eb[EB_WARM, e] or (had_c and eb[EB_GREEN, e] and (eb[EB_VLOCK, e] or eb[EB_VER, e]) and ef[EF_ONEIG, e] >= _g_eig(e)))
            and _valid_geom(e, u_s[0], u_s[1], u_s[2], u_s[3], u_s[4], u_s[5])
            and _within_nom_njit(otpe.u_nominal, otpe.bones, e, u_s[0], u_s[1], u_s[2], u_s[3], u_s[4], u_s[5])
        ):
            otpe.gram[e, :], otpe.rhs[e, :], ef[EF_WDT, e] = 0.0, 0.0, 0.0
            otpe.bg_b[e, :], otpe.bg_f[e, 54] = False, 0.0
            _clear_m4a_state_for_edge_njit(otpe, e)
            _clear_bout_yaw_njit(otpe, e)
            if e == 6 or e == 7:
                otpe.arm_gr[e - 6, :] = 0.0
            otpe.u_prior[e, :], otpe.u_online_hat[e, :], otpe.u_hat[e, :] = u_s, u_s, u_s
            ef[EF_LAM, e], ef[EF_STAB, e] = WARM_LAMBDA, 0.0
            eb[EB_GREEN, e], eb[EB_VER, e], eb[EB_VLOCK, e], eb[EB_SLIP, e] = True, True, False, False
            me_val = max(ef[EF_ONEIG, e], _g_eig(e))
            ef[EF_ONEIG, e], otpe.edge_min_eig[e] = me_val, me_val
        else:
            _reset_edge_njit(otpe, e)
    if slot == 2:
        otpe.gram_ch[:], otpe.rhs_ch[:] = 0.0, 0.0
        c0, c1, c2 = otpe.u_ch_hat[0], otpe.u_ch_hat[1], otpe.u_ch_hat[2]
        cn = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
        if not (preserve_prior and otpe.u8[U_WARM_STARTED] != 0 and math.isfinite(cn) and cn <= MAX_LEVER_M and c1 >= 0.05):
            otpe.u_ch_hat[:] = otpe.u_ch_prior[:]
        otpe.i64[I_COM_INIT] = 0
        otpe.i64[I_COM_VALID] = 0
        otpe.f64[F_COM_STALE] = 0.0
        otpe.f64[F_COM_WARMUP] = COM_WARMUP_S
        otpe.a_com_ch[:] = 0.0
        otpe.ah_com[:] = 0.0
        otpe.k_com_ch[:] = 0.0
    otpe.i64[I_LOCKED_GREEN] = 0
    otpe.i64[I_PERSISTED] = 0
    otpe.i64[I_ONLINE_STRAP_VER] += 1
    _pub_snap(otpe)
    _sync_snap_meig(otpe)


@njit(nogil=True, cache=True)
def otpe_bump_mount_epoch_njit(otpe: OtpeState) -> None:
    otpe.i64[I_MOUNT_EPOCH] += 1
    otpe.i64[I_LAST_BG_SEQ] = -1
    otpe.i64[I_BG_HAS_CACHE] = 0
    otpe.i64[I_BG_EPOCH] = -1


@njit(nogil=True, cache=True)
def otpe_seed_locked_green_njit(
    otpe: OtpeState,
    u_hat_9x6: np.ndarray,
    min_eig_9: np.ndarray,
    u_ch_3: np.ndarray,
    stand_hmd_y: float,
) -> None:
    otpe_clear_bgref_njit(otpe)
    eb = otpe.edge_b
    ef = otpe.edge_f
    for e in range(9):
        if not otpe_is_edge_solved_njit(otpe, e):
            continue
        eig = _clamp_s(np.float64(min_eig_9[e]), 45.0, 200.0)
        otpe.gram[e, :] = 0.0
        for i in range(6):
            u_i = np.float64(u_hat_9x6[e, i])
            otpe.u_prior[e, i] = u_i
            otpe.u_hat[e, i] = u_i
            otpe.u_online_hat[e, i] = u_i
            otpe.gram[e, i * 7] = eig
            otpe.rhs[e, i] = eig * u_i
        if e == 6 or e == 7:
            ai = e - 6
            for i in range(6):
                otpe.u_arm[ai, i] = otpe.u_hat[e, i]
                otpe.u_arm_online[ai, i] = otpe.u_hat[e, i]
        ef[EF_LAM, e] = WARM_LAMBDA
        otpe.edge_min_eig[e] = eig
        ef[EF_ONEIG, e] = eig
        ef[EF_STAB, e] = 0.0
        eb[EB_GREEN, e] = True
        eb[EB_VLOCK, e] = True
        eb[EB_WARM, e] = True
        eb[EB_VER, e] = False
        eb[EB_SLIP, e] = False
    otpe.gram_ch[:] = 0.0
    for i in range(3):
        uc_i = np.float64(u_ch_3[i])
        otpe.u_ch_prior[i] = uc_i
        otpe.u_ch_hat[i] = uc_i
        otpe.gram_ch[i * 4] = 60.0
        otpe.rhs_ch[i] = 60.0 * uc_i
    otpe.i64[I_LOCKED_GREEN] = 1
    otpe.i64[I_PERSISTED] = 1
    otpe.u8[U_WARM_STARTED] = 1
    otpe.u8[U_HAS_CLEAN_RESET] = 1
    otpe.f64[F_Y_STAND] = stand_hmd_y
    otpe.i64[I_Y_STAND_N] = 100
    otpe.i64[I_ONLINE_STRAP_VER] += 1
    _pub_snap(otpe)
    _sync_snap_meig(otpe)
    _pub_snap(otpe)


def make_otpe_state() -> OtpeState:
    """Allocate and initialize a fresh C-contiguous OtpeState."""
    f64 = np.zeros(OTPE_F64_LEN, dtype=np.float64)
    f64[F_WARMUP] = RESET_WARMUP_S
    f64[F_COM_WARMUP] = COM_WARMUP_S
    f64[F_AUX_E8_REM] = AUX_E8_POST_LOCK_GRACE_S
    f64[F_NEXT_SOLVE] = 1.0
    f64[F_HMD_MAX_AGE] = MAX_AGE_MS
    f64[F_LAMBDA_PRIOR] = COLD_LAMBDA

    i64 = np.zeros(OTPE_I64_LEN, dtype=np.int64)
    i64[I_BG_EPOCH] = -1
    i64[I_LAST_BG_SEQ] = -1
    i64[I_ONLINE_STRAP_VER] = 1
    i64[I_LAST_M4A_SEQ] = -1

    u8 = np.zeros(OTPE_U8_LEN, dtype=np.uint8)
    u8[U_ENABLED] = 1
    u8[U_HAS_WAIST] = 1
    u8[U_HAS_LEFT_ARM] = 1
    u8[U_HAS_RIGHT_ARM] = 1
    u8[U_LAST_USE_ANAT] = 1

    slot_f = np.zeros((5, 9), dtype=np.float64)
    slot_f[SF_MAX_AGE, :] = MAX_AGE_MS

    edge_f = np.zeros((15, 9), dtype=np.float64)
    edge_f[EF_CLEN, :] = (0.11, 0.29, 0.42, 0.42, 0.46, 0.46, 0.30, 0.30, 0.31)
    edge_f[EF_LAM, :] = COLD_LAMBDA
    edge_f[EF_STAB, :] = 999.0
    edge_f[EF_SCLK, :] = -1e9
    edge_f[EF_VRMS : EF_VEIG + 1, :] = np.nan

    yaw_al = np.zeros((9, 6), dtype=np.float64)
    yaw_al[:, 0] = 1.0

    u_ch_prior = np.array([0.0, 0.329, 0.0], dtype=np.float64)
    u_ch_hat = np.array([0.0, 0.329, 0.0], dtype=np.float64)
    snap_ch = np.array([0.0, 0.329, 0.0], dtype=np.float64)

    last_mnt_q4 = np.zeros((9, 4), dtype=np.float64)
    last_mnt_q4[:, 0] = 1.0

    st = OtpeState(
        f64=f64,
        i64=i64,
        u8=u8,
        a_f=np.zeros(27, dtype=np.float64),
        k_f=np.zeros(81, dtype=np.float64),
        ah_f=np.zeros(3, dtype=np.float64),
        r_adj=np.zeros(81, dtype=np.float64),
        p_hmd=np.zeros(3, dtype=np.float64),
        a_com_ch=np.zeros(3, dtype=np.float64),
        ah_com=np.zeros(3, dtype=np.float64),
        k_com_ch=np.zeros(9, dtype=np.float64),
        svf=np.zeros((6, 108), dtype=np.float64),
        ph_svf=np.zeros((6, 3), dtype=np.float64),
        com=np.zeros((8, 15), dtype=np.float64),
        slot_f=slot_f,
        slot_b=np.zeros((4, 9), dtype=np.bool_),
        age_scr=np.zeros(9, dtype=np.float64),
        q_ktk=np.zeros((9, 9), dtype=np.float64),
        sig_k=np.zeros((9, 9), dtype=np.float64),
        gram=np.zeros((9, 36), dtype=np.float64),
        rhs=np.zeros((9, 6), dtype=np.float64),
        u_nominal=np.zeros((9, 6), dtype=np.float64),
        u_minimax=np.zeros((9, 6), dtype=np.float64),
        u_prior=np.zeros((9, 6), dtype=np.float64),
        u_online_hat=np.zeros((9, 6), dtype=np.float64),
        u_hat=np.zeros((9, 6), dtype=np.float64),
        u_arm_online=np.zeros((2, 6), dtype=np.float64),
        u_arm=np.zeros((2, 6), dtype=np.float64),
        arm_gr=np.zeros((2, 43), dtype=np.float64),
        edge_f=edge_f,
        edge_min_eig=np.zeros(9, dtype=np.float64),
        edge_b=np.zeros((6, 9), dtype=np.bool_),
        slip_bad=np.zeros(9, dtype=np.int32),
        b_stats=np.zeros((9, 5, 16), dtype=np.float64),
        yaw_al=yaw_al,
        bg_f=np.zeros((9, 55), dtype=np.float64),
        bg_b=np.zeros((9, 3), dtype=np.bool_),
        gram_ch=np.zeros(9, dtype=np.float64),
        rhs_ch=np.zeros(3, dtype=np.float64),
        u_ch_prior=u_ch_prior,
        u_ch_hat=u_ch_hat,
        snap_e=np.zeros((9, 6), dtype=np.float64),
        snap_ch=snap_ch,
        last_mnt_q4=last_mnt_q4,
        has_mnt=np.zeros(9, dtype=np.bool_),
        mnt_dm9=np.zeros((9, 9), dtype=np.float64),
        mnt_ddeg=np.zeros(9, dtype=np.float64),
        mnt_dok=np.zeros(9, dtype=np.bool_),
        hist_t=np.full(HIST_CAP, -1e9, dtype=np.float64),
        hist_u=np.zeros((HIST_CAP, 9, 6), dtype=np.float64),
        hmd_anc=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        prev_omg=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        bones=np.array([0.04, 0.40, 0.18, 0.42, 0.50, 0.30, 0.10, 0.10], dtype=np.float64),
        scratch=np.zeros(54, dtype=np.float64),
        m4a_has_pending=np.zeros(M4A_EDGE_COUNT, dtype=np.bool_),
        m4a_pending_t1=np.zeros(M4A_EDGE_COUNT, dtype=np.float64),
        m4a_pending_dv=np.zeros((M4A_EDGE_COUNT, 6), dtype=np.float64),
    )
    otpe_set_nominal_priors_njit(st, 0.16, 0.16, 0.20, 0.04, 0.42, 0.50, 0.26, 0.26, 0.35, False)
    return st


def _clamp_warm(v: np.ndarray, off: int, nom: np.ndarray, mr: float, md: float) -> None:
    for it in range(2):
        if (rad := math.hypot(v[off], v[off + 2])) > mr and rad > 1e-12:
            v[off] *= mr / rad
            v[off + 2] *= mr / rad
        _clamp_v3(v, off, 0.445)
        if it == 0 and (dn := float(np.linalg.norm(d := v[off : off + 3] - nom[off : off + 3]))) > md and dn > 1e-12:
            v[off : off + 3] = nom[off : off + 3] + d * (md / dn)


def solve_batch_zp_svf4_warm_start(
    n: int,
    t_sec: Any,
    r_aligned: Any,
    a_world: Any,
    fresh_mask: Any,
    has_waist: bool,
    has_left_arm: bool,
    has_right_arm: bool,
    upper_chest_len: float,
    chest_len: float,
    waist_len: float,
    hip_len: float,
    upper_leg_len: float,
    lower_leg_len: float,
    upper_arm_len: float,
    hips_width: float,
    shoulders_width: float,
    u_priors: Optional[Sequence[Sequence[float]]] = None,
) -> dict[str, np.ndarray]:
    n_i = int(n)
    ta = np.asarray(t_sec, np.float64).ravel()
    ra = np.asarray(r_aligned, np.float64).ravel()
    aa = np.asarray(a_world, np.float64).ravel()
    fa = np.asarray(fresh_mask, np.int64).ravel()
    args = (
        has_waist, has_left_arm, has_right_arm,
        upper_chest_len, chest_len, waist_len, hip_len,
        upper_leg_len, lower_leg_len, upper_arm_len, hips_width, shoulders_width, u_priors,
    )
    if n_i < 25 or ta.size < n_i or ra.size < n_i * 81 or aa.size < n_i * 27 or fa.size < n_i:
        return solve_batch_zp_svf4_warm_start_streaming(0, ta, fa, lambda _k, _r, _a, _f: None, *args)
    rv, av, fv = ra[: n_i * 81].reshape((n_i, 9, 9)), aa[: n_i * 27].reshape((n_i, 9, 3)), fa[:n_i]

    def _ext(k: int, or9: np.ndarray, oa3: np.ndarray, of: np.ndarray) -> None:
        ok = ((fv & (1 << k)) != 0) & np.all(np.isfinite(av[:, k]), axis=1) & np.all(np.isfinite(rv[:, k]), axis=1)
        of[:n_i] = ok
        oa, or_ = oa3[: n_i * 3].reshape((n_i, 3)), or9[: n_i * 9].reshape((n_i, 9))
        oa[:] = 0.0
        oa[ok] = av[ok, k]
        or_[:] = 0.0
        or_[:, 0] = or_[:, 4] = or_[:, 8] = 1.0
        or_[ok] = rv[ok, k]

    return solve_batch_zp_svf4_warm_start_streaming(n_i, ta, fa, _ext, *args)


def solve_batch_zp_svf4_warm_start_streaming(
    n: int,
    t_sec: Any,
    fresh_mask: Any,
    extract_tracker: Callable[[int, np.ndarray, np.ndarray, np.ndarray], None],
    has_waist: bool,
    has_left_arm: bool,
    has_right_arm: bool,
    upper_chest_len: float,
    chest_len: float,
    waist_len: float,
    hip_len: float,
    upper_leg_len: float,
    lower_leg_len: float,
    upper_arm_len: float,
    hips_width: float,
    shoulders_width: float,
    u_priors: Optional[Sequence[Sequence[float]]] = None,
) -> dict[str, np.ndarray]:
    n_i = int(n)
    anat = build_anat_cold_priors(
        upper_chest_len, chest_len, waist_len, hip_len,
        upper_leg_len, lower_leg_len, upper_arm_len, hips_width, shoulders_width,
    )
    priors = u_priors if (u_priors is not None and len(u_priors) >= 9) else anat
    active = (
        ([EDGES[0], EDGES[1]] if has_waist else [EDGE_HIP_CHEST])
        + list(EDGES[2:6])
        + ([EDGES[6]] if has_left_arm else [])
        + ([EDGES[7]] if has_right_arm else [])
    )
    out = {ed.name: anat[ed.index].copy() for ed in active}
    ta, fa = np.asarray(t_sec, np.float64).ravel(), np.asarray(fresh_mask, np.int64).ravel()
    if n_i < 25 or ta.size < n_i or fa.size < n_i:
        return out
    ts = np.ascontiguousarray(ta[:n_i])
    bn = np.array([
        max(0.02, hip_len), max(0.10, upper_chest_len + chest_len), max(0.05, waist_len),
        max(0.10, upper_leg_len), max(0.10, lower_leg_len), max(0.10, upper_arm_len), 0.10, 0.10,
    ])
    dt_v = np.zeros(n_i)
    dt0 = float(ts[1] - ts[0]) if n_i >= 2 else 0.006
    dt_v[0] = _clamp_s(dt0, 0.0, MAX_DT_S) if math.isfinite(dt0) else 0.0
    df = np.diff(ts)
    dt_v[1:] = np.where(np.isfinite(df), np.clip(df, 0.0, MAX_DT_S), 0.0)
    intr = (ts >= ts[0] + 0.35) & (ts <= ts[-1] - 0.35)
    intr[:] = True if int(np.count_nonzero(intr)) < 30 else intr
    rb, ab, sig_k = np.zeros(n_i * 9), np.zeros(n_i * 3), np.zeros((9, 3, 3))
    slots = [(np.zeros(n_i * 3, np.float32), np.zeros(n_i * 9, np.float32), np.zeros(n_i, bool)) for _ in range(3)]
    clens = (0.24, 0.32, 0.42, 0.42, 0.46, 0.46, 0.30, 0.30, 0.56)
    mr_p = (0.13, 0.14, 0.295, 0.295, 0.13, 0.13, 0.295, 0.295, 0.14)
    mr_c = (0.13, 0.22, 0.13, 0.13, 0.11, 0.11, 0.13, 0.13, 0.22)
    wk, v6, e6, l6, s6 = np.empty(36), np.empty(36), np.empty(6), np.empty(36), np.empty(6)

    def _prep(k: int, si: int) -> None:
        af32, kf32, fr = slots[si]
        extract_tracker(k, rb, ab, fr)
        ik_math.zp_svf4_and_accel(ab, n_i, 3, ts, 4.5, MAX_DT_S, ab, None)
        ik_math.zp_svf4_and_accel(rb, n_i, 9, ts, 4.5, MAX_DT_S, None, rb)
        k3 = rb.reshape((n_i, 3, 3))
        ksq = np.einsum("nij,nij->n", k3, k3)
        qm = intr & fr & np.isfinite(ksq) & (ksq < BCLS_QUIET_K_FROB_MAX ** 2) & (dt_v > 0.0)
        qdt = float(np.sum(dt_v[qm]))
        sig_k[k] = (
            (0.5 * ((sm := np.einsum("n,nri,nrj->ij", dt_v[qm], k3[qm], k3[qm]) / qdt) + sm.T))
            if qdt >= BCLS_MIN_QUIET_DT_S
            else (np.eye(3) * BCLS_DEFAULT_SIGMA_K)
        )
        af32[:] = ab.astype(np.float32)
        kf32[:] = rb.astype(np.float32)

    def _solve(ed: EdgeDef, ps: int, cs: int) -> None:
        e, p, c, nom = ed.index, ed.parent, ed.child, anat[ed.index]
        p_af, p_kf, p_fr = slots[ps]
        c_af, c_kf, c_fr = slots[cs]
        bv = intr & p_fr & c_fr
        if int(np.count_nonzero(bv)) < 25:
            out[ed.name] = nom.copy()
            return
        u_pr = np.array(priors[e] if len(priors[e]) == 6 else nom, np.float64)
        u_cur = u_pr.copy()
        pa = p_af.reshape((n_i, 3)).astype(np.float64)
        ca = c_af.reshape((n_i, 3)).astype(np.float64)
        pk = p_kf.reshape((n_i, 3, 3)).astype(np.float64)
        ck = c_kf.reshape((n_i, 3, 3)).astype(np.float64)
        ap2 = np.einsum("ni,ni->n", pa, pa)
        ac2 = np.einsum("ni,ni->n", ca, ca)
        kp2 = np.einsum("nij,nij->n", pk, pk)
        kc2 = np.einsum("nij,nij->n", ck, ck)
        ok = (
            bv
            & (dt_v > 0.0)
            & np.isfinite(ap2 + ac2 + kp2 + kc2)
            & (ap2 <= _MAX_ACC_SQ)
            & (ac2 <= _MAX_ACC_SQ)
            & (kp2 <= _MAX_K_FROB_SQ)
            & (kc2 <= _MAX_K_FROB_SQ)
        )
        kp, kc = np.sqrt(np.where(ok, kp2, 0.0)), np.sqrt(np.where(ok, kc2, 0.0))
        ok &= (np.maximum(kp, kc) >= _BATCH_MIN_K_FROB) & ((kc >= _BATCH_MIN_K_FROB) if 2 <= e <= 5 else True)
        ym = ca[ok] - pa[ok]
        y2 = np.einsum("mi,mi->m", ym, ym)
        fy = np.isfinite(y2)
        if not bool(np.all(fy)):
            ok[np.flatnonzero(ok)[~fy]] = False
            ym, y2 = ym[fy], y2[fy]
        mc = int(ym.shape[0])
        am = np.empty((mc, 3, 6))
        if mc > 0:
            am[:, :, :3], am[:, :, 3:] = pk[ok], -ck[ok]
        dtm = dt_v[ok]
        dsc2 = (max(CAUCHY_FLOOR_MPS2, CAUCHY_EDGE_LEN_COEFF * clens[e]) + CAUCHY_Y_ALPHA * np.sqrt(y2)) ** 2
        g_raw, bias6 = np.zeros((6, 6)), np.zeros((6, 6))
        for _ in range(4):
            if mc > 0:
                dfm = ym - np.einsum("mij,j->mi", am, u_cur)
                r2 = np.einsum("mi,mi->m", dfm, dfm)
                frm = np.isfinite(r2)
                dtc = np.where(frm, dtm / (1.0 + np.where(frm, r2 / dsc2, 0.0) ** 2), 0.0)
                wdt = float(np.sum(dtc))
                rhse = np.einsum("m,mij,mi->j", dtc, am, ym)
                g_raw = 0.5 * ((gt := np.einsum("m,mij,mik->jk", dtc, am, am)) + gt.T)
            else:
                wdt, rhse = 0.0, np.zeros(6)
                g_raw.fill(0.0)
            bias6.fill(0.0)
            bias6[:3, :3], bias6[3:, 3:] = wdt * sig_k[p], wdt * sig_k[c]
            if ik_math.cyclic_jacobi_symmetric(6, g_raw.ravel(), 0, e6, wk, v6, False, 20) == 0:
                u_cur[:] = nom
                break
            vm, rd = v6.reshape((6, 6)), np.maximum(0.0, e6)
            bp = np.maximum(0.0, np.einsum("rk,rc,ck->k", vm, bias6, vm))
            eb = np.where(
                (wdt > 1e-6) & (rd > _BATCH_BCLS_NOISE_MULT * bp) & (rd >= _BATCH_BCLS_RAW_MIN),
                np.maximum(rd - bp, BCLS_RAW_FLOOR_FRAC * rd),
                rd,
            )
            lm = np.where(
                eb < _BATCH_WEAK_EIG_REF,
                np.minimum(COLD_LAMBDA * 100.0, COLD_LAMBDA * np.power(_BATCH_WEAK_EIG_REF / np.maximum(eb, 0.5), _BATCH_WEAK_EIG_POW)),
                COLD_LAMBDA,
            )
            md = 0.5 * ((tmp := (vm * (eb + lm)) @ vm.T) + tmp.T)
            u_cur[:] = s6 if ik_math.solve_spd_cholesky(6, md.ravel(), rhse + ((vm * lm) @ vm.T) @ u_pr, s6, l6, 1e-12) else u_pr
            _clamp_anat(e, u_cur, bn)
        me = (
            float(np.min(np.clip(e6, 0.0, np.maximum(0.0, np.einsum("rk,rc,ck->k", v6.reshape((6, 6)), g_raw, v6.reshape((6, 6)))))))
            if ik_math.cyclic_jacobi_symmetric(6, (g_raw - bias6).ravel(), 0, e6, wk, v6, True, 20) != 0
            else math.nan
        )
        if (not math.isfinite(me)) or me < 2.0 or (not bool(np.all(np.isfinite(u_cur)))):
            u_cur[:] = nom
        _clamp_warm(u_cur, 0, nom, mr_p[e], 0.28 if e in (6, 7) else 0.15)
        _clamp_warm(u_cur, 3, nom, mr_c[e], 0.23 if e in (1, 8) else 0.15)
        out[ed.name] = u_cur.copy() if _valid_geom(e, *u_cur) else nom.copy()

    _prep(0, 0)
    _prep(3, 1)
    _solve(EDGES[2], 0, 1)
    _prep(5, 2)
    _solve(EDGES[4], 1, 2)
    _prep(4, 1)
    _solve(EDGES[3], 0, 1)
    _prep(6, 2)
    _solve(EDGES[5], 1, 2)
    if has_waist:
        _prep(1, 1)
        _solve(EDGES[0], 0, 1)
        _prep(2, 2)
        _solve(EDGES[1], 1, 2)
    else:
        _prep(2, 2)
        _solve(EDGE_HIP_CHEST, 0, 2)
    if has_left_arm:
        _prep(7, 1)
        _solve(EDGES[6], 2, 1)
    if has_right_arm:
        _prep(8, 1)
        _solve(EDGES[7], 2, 1)
    return out


class OnlineTrackerPositionEstimator:
    """Thin Python facade owning OtpeState and delegating all hot ticks to @njit kernels."""

    EdgeDef = EdgeDef
    EdgeStatusSnapshot = EdgeStatusSnapshot
    EdgeSnapshot = EdgeStatusSnapshot
    StrapSnapshot = StrapSnapshot
    NUM_TRACKERS = NUM_TRACKERS
    NUM_EDGES = NUM_EDGES
    EDGE_HIP_CHEST_DIRECT = EDGE_HIP_CHEST_DIRECT
    TOTAL_EDGE_SLOTS = TOTAL_EDGE_SLOTS
    CHANNELS_PER_TRACKER = CHANNELS_PER_TRACKER
    RESET_WARMUP_S = RESET_WARMUP_S
    COLD_LAMBDA = COLD_LAMBDA
    WARM_LAMBDA = WARM_LAMBDA
    MAX_AGE_MS = MAX_AGE_MS
    MAX_DT_S = MAX_DT_S
    MAX_LEVER_M = MAX_LEVER_M
    ROLE_NAMES = ROLE_NAMES
    EDGES = EDGES
    EDGE_HIP_CHEST = EDGE_HIP_CHEST
    ALL_EDGES = ALL_EDGES
    build_anat_cold_priors = staticmethod(build_anat_cold_priors)
    is_valid_saved_strap_offsets = staticmethod(is_valid_saved_strap_offsets)
    solve_batch_zp_svf4_warm_start = staticmethod(solve_batch_zp_svf4_warm_start)
    solve_batch_zp_svf4_warm_start_streaming = staticmethod(solve_batch_zp_svf4_warm_start_streaming)

    def __init__(self, on_all_green_persist: Optional[Callable[[dict[str, list[float]]], None]] = None) -> None:
        self._on_all_green_persist = on_all_green_persist
        s = make_otpe_state()
        self.state: OtpeState = s

        # Direct zero-copy array bindings to self.state (single source of truth)
        self.sc_f = s.f64
        self.sc_i = s.i64
        self.a_f = s.a_f
        self.k_f = s.k_f
        self.r_adj_latest = s.r_adj
        self.ah_f = s.ah_f
        self.p_hmd_latest = s.p_hmd
        self.a_com_ch = s.a_com_ch
        self.ah_com = s.ah_com
        self.k_com_ch = s.k_com_ch
        self._svf = s.svf
        self._ph_svf = s.ph_svf
        self._com = s.com
        self._slot_f = s.slot_f
        self._slot_b = s.slot_b
        self._age_scr = s.age_scr
        self._q_ktk = s.q_ktk
        self._sig_k = s.sig_k
        self.gram = s.gram
        self.rhs = s.rhs
        self.u_nominal = s.u_nominal
        self.u_minimax = s.u_minimax
        self.u_prior = s.u_prior
        self.u_online_hat = s.u_online_hat
        self.u_hat = s.u_hat
        self.u_heading_arm_online = s.u_arm_online
        self.u_heading_arm = s.u_arm
        self._arm_gr = s.arm_gr
        self._edge_f = s.edge_f
        self._edge_b = s.edge_b
        self.edge_wdt = s.edge_f[EF_WDT]
        self.edge_lambda = s.edge_f[EF_LAM]
        self.edge_online_min_eig = s.edge_f[EF_ONEIG]
        self.edge_min_eig = s.edge_min_eig
        self.edge_stab_cm = s.edge_f[EF_STAB]
        self.edge_green = s.edge_b[EB_GREEN]
        self.edge_verifying = s.edge_b[EB_VER]
        self.edge_verified_lock = s.edge_b[EB_VLOCK]
        self.edge_warm_trusted = s.edge_b[EB_WARM]
        self.edge_suspected_slip = s.edge_b[EB_SLIP]
        self._slip_bad = s.slip_bad
        self._b_stats = s.b_stats
        self._yaw_al = s.yaw_al
        self._bg_f = s.bg_f
        self._bg_b = s.bg_b
        self.gram_ch = s.gram_ch
        self.rhs_ch = s.rhs_ch
        self.u_ch_prior = s.u_ch_prior
        self.u_ch_hat = s.u_ch_hat
        self._snap_e = s.snap_e
        self._snap_ch = s.snap_ch
        self._last_mnt_q4 = s.last_mnt_q4
        self._has_mnt = s.has_mnt
        self._mnt_dm9 = s.mnt_dm9
        self._mnt_ddeg = s.mnt_ddeg
        self._mnt_dok = s.mnt_dok
        self._hist_t = s.hist_t
        self._hist_u = s.hist_u
        self._hmd_anc = s.hmd_anc
        self._prev_omg = s.prev_omg
        self._bones = s.bones

        # Pre-allocated facade extraction buffers (zero per-frame heap churn)
        self._tmp_q4 = np.zeros(4, dtype=np.float64)
        self._tmp_v3 = np.zeros(3, dtype=np.float64)
        self._tmp_a9 = np.zeros(9, dtype=np.float64)
        self._upd_present = np.zeros(9, dtype=np.uint8)
        self._upd_send = np.zeros(9, dtype=np.uint8)
        self._upd_nrst = np.zeros(9, dtype=np.uint8)
        self._upd_hage = np.zeros(9, dtype=np.float64)
        self._upd_lns = np.zeros(9, dtype=np.int64)
        self._upd_elig = np.zeros(9, dtype=np.uint8)
        self._upd_pq = np.zeros((9, 4), dtype=np.float64)
        self._upd_wacc = np.zeros((9, 3), dtype=np.float64)
        self._upd_emnt = np.zeros((9, 4), dtype=np.float64)
        self._upd_hpos = np.zeros(3, dtype=np.float64)
        self._upd_hq = np.zeros(4, dtype=np.float64)
        self._upd_off21 = np.zeros(21, dtype=np.float64)
        self._bg_me = np.zeros(9, dtype=np.float64)
        self._bg_u = np.zeros((9, 6), dtype=np.float64)
        self._bg_g = np.zeros((9, 36), dtype=np.float64)
        self._bg_sc = np.zeros(9, dtype=np.bool_)
        self._bg_hr = np.zeros(9, dtype=np.bool_)
        self._bg_wclean = np.zeros(9, dtype=np.bool_)
        self._bg_uwin = np.zeros((9, 6), dtype=np.float64)
        self._bg_r = np.zeros((9, 6), dtype=np.float64)

        self.last_snapshot: StrapSnapshot = self._build_snapshot()

    # Scalar properties backed directly by self.state (single source of truth)
    @property
    def enabled(self) -> bool:
        return bool(self.state.u8[U_ENABLED])

    @enabled.setter
    def enabled(self, v: bool) -> None:
        self.state.u8[U_ENABLED] = 1 if v else 0

    @property
    def warm_started(self) -> bool:
        return bool(self.state.u8[U_WARM_STARTED])

    @warm_started.setter
    def warm_started(self, v: bool) -> None:
        self.state.u8[U_WARM_STARTED] = 1 if v else 0

    @property
    def has_clean_reset(self) -> bool:
        return bool(self.state.u8[U_HAS_CLEAN_RESET])

    @has_clean_reset.setter
    def has_clean_reset(self, v: bool) -> None:
        self.state.u8[U_HAS_CLEAN_RESET] = 1 if v else 0

    @property
    def has_waist(self) -> bool:
        return bool(self.state.u8[U_HAS_WAIST])

    @has_waist.setter
    def has_waist(self, v: bool) -> None:
        self.state.u8[U_HAS_WAIST] = 1 if v else 0

    @property
    def has_left_arm(self) -> bool:
        return bool(self.state.u8[U_HAS_LEFT_ARM])

    @has_left_arm.setter
    def has_left_arm(self, v: bool) -> None:
        self.state.u8[U_HAS_LEFT_ARM] = 1 if v else 0

    @property
    def has_right_arm(self) -> bool:
        return bool(self.state.u8[U_HAS_RIGHT_ARM])

    @has_right_arm.setter
    def has_right_arm(self, v: bool) -> None:
        self.state.u8[U_HAS_RIGHT_ARM] = 1 if v else 0

    @property
    def current_mount_epoch(self) -> int:
        return int(self.state.i64[I_MOUNT_EPOCH])

    @current_mount_epoch.setter
    def current_mount_epoch(self, v: int) -> None:
        self.state.i64[I_MOUNT_EPOCH] = int(v)

    @property
    def _lambda_prior(self) -> float:
        return float(self.state.f64[F_LAMBDA_PRIOR])

    @_lambda_prior.setter
    def _lambda_prior(self, v: float) -> None:
        self.state.f64[F_LAMBDA_PRIOR] = float(v)

    @property
    def _last_use_anat(self) -> bool:
        return bool(self.state.u8[U_LAST_USE_ANAT])

    @_last_use_anat.setter
    def _last_use_anat(self, v: bool) -> None:
        self.state.u8[U_LAST_USE_ANAT] = 1 if v else 0

    @property
    def _last_tick_ns(self) -> int:
        return int(self.state.i64[I_LAST_TICK_NS])

    @_last_tick_ns.setter
    def _last_tick_ns(self, v: int) -> None:
        self.state.i64[I_LAST_TICK_NS] = int(v)

    @property
    def _ext_hmd_off_head(self) -> bool:
        return bool(self.state.u8[U_EXT_HMD_OFF_HEAD])

    @_ext_hmd_off_head.setter
    def _ext_hmd_off_head(self, v: bool) -> None:
        self.state.u8[U_EXT_HMD_OFF_HEAD] = 1 if v else 0

    @property
    def _ext_e0_disturbed(self) -> bool:
        return bool(self.state.u8[U_EXT_E0_DISTURBED])

    @_ext_e0_disturbed.setter
    def _ext_e0_disturbed(self, v: bool) -> None:
        self.state.u8[U_EXT_E0_DISTURBED] = 1 if v else 0

    @property
    def _last_applied_bg_seq(self) -> int:
        return int(self.state.i64[I_LAST_BG_SEQ])

    @_last_applied_bg_seq.setter
    def _last_applied_bg_seq(self, v: int) -> None:
        self.state.i64[I_LAST_BG_SEQ] = int(v)

    @property
    def _min_allowed_bg_seq(self) -> int:
        return int(self.state.i64[I_MIN_BG_SEQ])

    @_min_allowed_bg_seq.setter
    def _min_allowed_bg_seq(self, v: int) -> None:
        self.state.i64[I_MIN_BG_SEQ] = int(v)

    # Read-only status properties
    svf_valid = property(lambda s: bool(s.state.i64[I_SVF_VALID]))
    com_valid = property(lambda s: bool(s.state.i64[I_COM_VALID]))
    svf_usable_slot_mask = property(lambda s: int(s.state.i64[I_USABLE_MASK]))
    n_updates = property(lambda s: int(s.state.i64[I_N_UPDATES]))
    hmd_inst_omega_deg_s = property(lambda s: float(s.state.f64[F_HMD_INST_OMEGA]))
    t_accum_s = property(lambda s: float(s.state.f64[F_T_ACCUM]))
    y_stand_ref = property(lambda s: float(s.state.f64[F_Y_STAND]))

    def is_edge_green(self, e: int) -> bool:
        return bool(self.state.edge_b[EB_GREEN, e])

    def is_edge_warm_trusted(self, e: int) -> bool:
        return bool(self.state.edge_b[EB_WARM, e])

    def is_edge_verifying(self, e: int) -> bool:
        return bool(self.state.edge_b[EB_VER, e])

    def is_edge_suspected_slip(self, e: int) -> bool:
        return bool(self.state.edge_b[EB_SLIP, e])

    def get_last_verify_rel_rms(self, e: int) -> float:
        return float(self.state.edge_f[EF_VRMS, e])

    def get_last_verify_du_m(self, e: int) -> float:
        return float(self.state.edge_f[EF_VDU, e])

    def get_last_verify_min_eig(self, e: int) -> float:
        return float(self.state.edge_f[EF_VEIG, e])

    def is_edge_active(self, e: int) -> bool:
        return bool(otpe_is_edge_active_njit(self.state, e))

    def is_edge_solved(self, e: int) -> bool:
        return bool(otpe_is_edge_solved_njit(self.state, e))

    def any_active_edge_verifying(self) -> bool:
        return any(bool(self.state.edge_b[EB_VER, e]) for e in range(9) if self.is_edge_active(e))

    def active_edge_count(self) -> int:
        return (6 if self.has_waist else 5) + int(self.has_left_arm) + int(self.has_right_arm)

    def n_green_edges(self) -> int:
        return sum(1 for e in range(9) if self.is_edge_active(e) and self.state.edge_b[EB_GREEN, e])

    def is_all_green(self) -> bool:
        return all(bool(self.state.edge_b[EB_GREEN, e]) for e in range(9) if self.is_edge_active(e))

    def is_torso_leg_all_green(self) -> bool:
        return bool(otpe_is_torso_leg_all_green_njit(self.state))

    def is_locked_green(self) -> bool:
        return bool(otpe_is_locked_green_njit(self.state))

    def get_expected_eye_height_m(self) -> float:
        return float(otpe_get_expected_eye_height_njit(self.state))

    def refresh_snapshot(self) -> StrapSnapshot:
        self.last_snapshot = self._build_snapshot()
        return self.last_snapshot

    def set_persist_callback(self, cb: Optional[Callable[[dict[str, list[float]]], None]]) -> None:
        self._on_all_green_persist = cb

    def set_head_neck_offsets(self, hs: float, nl: float) -> None:
        otpe_set_head_neck_offsets_njit(self.state, float(hs), float(nl))

    def set_active_topology(self, waist: bool, left_arm: bool, right_arm: bool) -> None:
        otpe_set_active_topology_njit(self.state, bool(waist), bool(left_arm), bool(right_arm))
        self.last_snapshot = self._build_snapshot()

    def set_nominal_priors_from_skeleton(self, skeleton: HumanSkeleton, use_anatomical_cold_priors: bool = True) -> None:
        o, pt = skeleton.offsets, skeleton.pos_trackers
        self.set_head_neck_offsets(float(o[0]), float(o[1]))
        hip_l = pt[6] if (pt[6] is not None and pt[6].send_data) else None
        waist_l = pt[5] if (pt[5] is not None and pt[5].send_data) else None
        if (pt[6] or pt[5]) and (pt[4] or pt[3]) and all(pt[i] is not None for i in (7, 8, 9, 10)):
            otpe_set_active_topology_njit(
                self.state,
                (hip_l is not None and waist_l is not None),
                pt[15] is not None,
                pt[16] is not None,
            )
        self.set_nominal_priors(
            float(o[2]), float(o[3]), float(o[5]), float(o[6]),
            float(o[9]), float(o[10]), float(o[16]), float(o[8]), float(o[15]),
            use_anatomical_cold_priors,
        )

    def set_nominal_priors(
        self,
        upper_chest_len: float,
        chest_len: float,
        waist_len: float,
        hip_len: float,
        upper_leg_len: float,
        lower_leg_len: float,
        upper_arm_len: float,
        hips_width: float,
        shoulders_width: float,
        use_anatomical_cold_priors: bool = False,
    ) -> None:
        upd = otpe_set_nominal_priors_njit(
            self.state,
            float(upper_chest_len),
            float(chest_len),
            float(waist_len),
            float(hip_len),
            float(upper_leg_len),
            float(lower_leg_len),
            float(upper_arm_len),
            float(hips_width),
            float(shoulders_width),
            bool(use_anatomical_cold_priors),
        )
        if upd:
            self.last_snapshot = self._build_snapshot()

    def _within_nom(self, e: int, v: Sequence[float]) -> bool:
        return bool(_within_nom_njit(self.state.u_nominal, self.state.bones, e, float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]), float(v[5])))

    def _apply_warm(self, saved: Mapping[str, Sequence[float]], ok: list[bool], cnt: int) -> None:
        s = self.state
        s.edge_b[EB_WARM, :] = False
        for ed in ALL_EDGES:
            e = ed.index
            vals = saved.get(ed.name) if ok[e] else None
            use_v = vals is not None and len(vals) == 6
            if use_v:
                v6 = np.array([float(vals[i]) for i in range(6)], dtype=np.float64)
                s.u_prior[e] = s.u_online_hat[e] = s.u_hat[e] = v6
                s.edge_f[EF_LAM, e] = WARM_LAMBDA
                s.edge_b[EB_WARM, e] = True
            else:
                s.u_prior[e] = s.u_online_hat[e] = s.u_hat[e] = s.u_nominal[e]
                s.edge_f[EF_LAM, e] = COLD_LAMBDA
                s.edge_b[EB_WARM, e] = False
            if e in (6, 7):
                ai = e - 6
                s.u_arm_online[ai] = s.u_arm[ai] = s.u_hat[e] if use_v else s.u_minimax[e]
                s.arm_gr[ai, :] = 0.0
            s.edge_b[EB_GREEN, e] = False
            s.edge_b[EB_VER, e] = False
            s.edge_b[EB_VLOCK, e] = False
            _clear_bout_yaw_njit(s, e)
        self.warm_started = cnt > 0
        self._lambda_prior = WARM_LAMBDA if cnt > 0 else COLD_LAMBDA
        s.i64[I_LOCKED_GREEN] = 0
        s.i64[I_AUTOCAL_VERIFIED_MASK] = 0
        _clear_m4a_state_njit(s)
        s.i64[I_ONLINE_STRAP_VER] += 1
        _pub_snap(s)
        self.last_snapshot = self._build_snapshot()

    def load_warm_start(self, saved: Mapping[str, Sequence[float]]) -> bool:
        if not is_valid_saved_strap_offsets(saved):
            return False
        ok = [bool(saved.get(ed.name) is not None and self._within_nom(ed.index, [float(x) for x in saved[ed.name]])) for ed in ALL_EDGES]
        cnt = sum(ok)
        if cnt > 0:
            self._apply_warm(saved, ok, cnt)
        return cnt > 0

    def load_warm_start_per_edge_guarded(
        self,
        saved: Optional[Mapping[str, Sequence[float]]],
        *,
        strap_gamma: Optional[Sequence[float]] = None,
        skeleton: Optional[HumanSkeleton] = None,
        allow_keep_mask: Optional[Sequence[bool]] = None,
        verified_mask: int = 0,
        shifted_mask: int = 0,
    ) -> int:
        """Load per-edge guarded warm-start offsets, optionally gated by Wave 3 strap_gamma & Rao fit masks.

        When strap_gamma is provided:
        - Edges in shifted_mask (and not in verified_mask) reject stale priors and reset cold.
        - Edges in verified_mask load u_resolved (or transported trusted prior), lock GREEN with
          EB_VER=False / EB_VLOCK=True, and latch into I_AUTOCAL_VERIFIED_MASK for one-shot preservation
          across the immediately following on_mounting_reset().
        - Other trusted edges with strap_gamma[e] < STRAP_GAMMA_OVERWRITE_THRESH (0.65) keep their
          existing learned strap (transported by R_new^-1 * R_old when skeleton has mounted R_right)
          and arm edgeVerifying instead of being overwritten by a weak Auto-Mount solve.
        """
        saved_map = saved if saved is not None else {}
        v_mask_in = int(verified_mask)
        s_mask_in = int(shifted_mask)
        if strap_gamma is None and v_mask_in == 0 and s_mask_in == 0:
            ok = [
                bool(
                    (v := saved_map.get(ed.name)) is not None
                    and len(v) == 6
                    and _valid_geom(ed.index, *(fv := [float(v[i]) for i in range(6)]))
                    and self._within_nom(ed.index, fv)
                )
                for ed in ALL_EDGES
            ]
            cnt = sum(ok)
            self._apply_warm(saved_map, ok, cnt)
            return cnt

        s = self.state
        eb = s.edge_b
        ef = s.edge_f
        if skeleton is not None:
            self.compute_mount_rot_fix_deltas(skeleton)
        else:
            s.mnt_ddeg[:] = 0.0
            s.mnt_dok[:] = False

        t6 = np.empty(6, dtype=np.float64)
        a6 = np.empty(6, dtype=np.float64)
        cnt = 0
        any_kept = False
        latched_vmask = 0

        for ed in ALL_EDGES:
            e = ed.index
            ps = int(EDGE_PARENT[e])
            cs = int(EDGE_CHILD[e])
            was_trusted = bool(eb[EB_GREEN, e] or eb[EB_WARM, e])
            can_keep = bool(allow_keep_mask[e]) if (allow_keep_mask is not None and e < len(allow_keep_mask)) else True
            gam_e = (
                float(strap_gamma[e])
                if (strap_gamma is not None and e < len(strap_gamma) and math.isfinite(float(strap_gamma[e])))
                else 0.0
            )
            is_ver = bool(v_mask_in & (1 << e))
            is_shf = bool(s_mask_in & (1 << e)) and (not is_ver)

            if is_shf:
                _reset_edge_njit(s, e)
                continue

            if is_ver:
                v_cand = saved_map.get(ed.name)
                ok_ver = False
                if v_cand is not None and len(v_cand) == 6:
                    fv_v = [float(v_cand[i]) for i in range(6)]
                    if _valid_geom(e, *fv_v) and self._within_nom(e, fv_v):
                        t6[:] = fv_v
                        ok_ver = True
                if (not ok_ver) and was_trusted and can_keep:
                    dp = float(s.mnt_ddeg[ps]) if (skeleton is not None and s.mnt_dok[ps]) else 0.0
                    dc = float(s.mnt_ddeg[cs]) if (skeleton is not None and s.mnt_dok[cs]) else 0.0
                    if max(dp, dc) <= MOUNT_ROT_APPLY_MIN_DEG:
                        t6[:] = s.u_hat[e, :]
                        ok_ver = bool(_valid_geom(e, float(t6[0]), float(t6[1]), float(t6[2]), float(t6[3]), float(t6[4]), float(t6[5])))
                    elif max(dp, dc) <= MOUNT_ROT_INVALIDATE_DEG:
                        _rot6_njit(s.mnt_dm9, s.u_hat[e], dp, dc, ps, cs, t6)
                        ok_ver = bool(
                            _valid_geom(e, float(t6[0]), float(t6[1]), float(t6[2]), float(t6[3]), float(t6[4]), float(t6[5]))
                            and self._within_nom(e, t6)
                        )
                if ok_ver:
                    any_kept = True
                    cnt += 1
                    latched_vmask |= 1 << e
                    s.u_prior[e, :] = s.u_online_hat[e, :] = s.u_hat[e, :] = t6[:]
                    if e in (6, 7):
                        ai = e - 6
                        s.u_arm_online[ai, :] = s.u_arm[ai, :] = t6[:]
                        s.arm_gr[ai, :] = 0.0
                    s.gram[e, :] = 0.0
                    s.rhs[e, :] = 0.0
                    ef[EF_WDT, e] = 0.0
                    ef[EF_LAM, e] = WARM_LAMBDA
                    ef[EF_STAB, e] = 0.0
                    me_val = max(float(ef[EF_ONEIG, e]), _g_eig(e))
                    ef[EF_ONEIG, e] = me_val
                    s.edge_min_eig[e] = me_val
                    eb[EB_WARM, e] = True
                    eb[EB_GREEN, e] = True
                    eb[EB_VER, e] = False
                    eb[EB_VLOCK, e] = True
                    eb[EB_SLIP, e] = False
                    s.slip_bad[e] = 0
                    ef[EF_SCLK, e] = -SLIP_BOUT_SEP_S
                    _clear_bout_yaw_njit(s, e)
                    continue

            kept = False
            if was_trusted and can_keep and gam_e < STRAP_GAMMA_OVERWRITE_THRESH:
                dp = float(s.mnt_ddeg[ps]) if (skeleton is not None and s.mnt_dok[ps]) else 0.0
                dc = float(s.mnt_ddeg[cs]) if (skeleton is not None and s.mnt_dok[cs]) else 0.0
                if max(dp, dc) <= MOUNT_ROT_APPLY_MIN_DEG:
                    t6[:] = s.u_hat[e, :]
                    ok_keep = bool(_valid_geom(e, float(t6[0]), float(t6[1]), float(t6[2]), float(t6[3]), float(t6[4]), float(t6[5])))
                elif max(dp, dc) <= MOUNT_ROT_INVALIDATE_DEG:
                    _rot6_njit(s.mnt_dm9, s.u_hat[e], dp, dc, ps, cs, t6)
                    ok_keep = bool(
                        _valid_geom(e, float(t6[0]), float(t6[1]), float(t6[2]), float(t6[3]), float(t6[4]), float(t6[5]))
                        and self._within_nom(e, t6)
                    )
                else:
                    ok_keep = False

                if ok_keep:
                    kept = True
                    any_kept = True
                    cnt += 1
                    s.u_prior[e, :] = s.u_online_hat[e, :] = s.u_hat[e, :] = t6[:]
                    if e in (6, 7):
                        ai = e - 6
                        if eb[EB_WARM, e] or max(dp, dc) <= MOUNT_ROT_APPLY_MIN_DEG:
                            s.u_arm_online[ai, :] = s.u_arm[ai, :] = t6[:]
                        else:
                            _rot6_njit(s.mnt_dm9, s.u_arm[ai], dp, dc, ps, cs, a6)
                            if _valid_geom(e, float(a6[0]), float(a6[1]), float(a6[2]), float(a6[3]), float(a6[4]), float(a6[5])) and self._within_nom(e, a6):
                                s.u_arm_online[ai, :] = s.u_arm[ai, :] = a6[:]
                            else:
                                s.u_arm_online[ai, :] = s.u_arm[ai, :] = s.u_minimax[e, :]
                        s.arm_gr[ai, :] = 0.0
                    s.gram[e, :] = 0.0
                    s.rhs[e, :] = 0.0
                    ef[EF_WDT, e] = 0.0
                    ef[EF_LAM, e] = WARM_LAMBDA
                    ef[EF_STAB, e] = 0.0
                    me_val = max(float(ef[EF_ONEIG, e]), _g_eig(e))
                    ef[EF_ONEIG, e] = me_val
                    s.edge_min_eig[e] = me_val
                    eb[EB_WARM, e] = True
                    eb[EB_GREEN, e] = True
                    eb[EB_VER, e] = True
                    eb[EB_VLOCK, e] = False
                    _clear_bout_yaw_njit(s, e)

            if kept:
                continue

            v = saved_map.get(ed.name)
            use_v = False
            if v is not None and len(v) == 6:
                fv = [float(v[i]) for i in range(6)]
                use_v = bool(_valid_geom(e, *fv) and self._within_nom(e, fv))
            if use_v:
                v6 = np.array(fv, dtype=np.float64)
                s.u_prior[e, :] = s.u_online_hat[e, :] = s.u_hat[e, :] = v6
                ef[EF_LAM, e] = WARM_LAMBDA
                eb[EB_WARM, e] = True
                cnt += 1
            else:
                s.u_prior[e, :] = s.u_online_hat[e, :] = s.u_hat[e, :] = s.u_nominal[e, :]
                ef[EF_LAM, e] = COLD_LAMBDA
                eb[EB_WARM, e] = False
            if e in (6, 7):
                ai = e - 6
                s.u_arm_online[ai, :] = s.u_arm[ai, :] = s.u_hat[e, :] if use_v else s.u_minimax[e, :]
                s.arm_gr[ai, :] = 0.0
            s.gram[e, :] = 0.0
            s.rhs[e, :] = 0.0
            ef[EF_WDT, e] = 0.0
            eb[EB_GREEN, e] = False
            eb[EB_VER, e] = False
            eb[EB_VLOCK, e] = False
            _clear_bout_yaw_njit(s, e)

        s.i64[I_AUTOCAL_VERIFIED_MASK] = latched_vmask
        if latched_vmask != 0:
            all_ver_lck = True
            any_act = False
            for e in range(9):
                if otpe_is_edge_active_njit(s, e):
                    any_act = True
                    if not (eb[EB_GREEN, e] and (not eb[EB_VER, e]) and eb[EB_VLOCK, e]):
                        all_ver_lck = False
                        break
            s.i64[I_LOCKED_GREEN] = 1 if (any_act and all_ver_lck) else 0
        else:
            s.i64[I_LOCKED_GREEN] = 0

        if skeleton is not None:
            ch_d = float(s.mnt_ddeg[2]) if s.mnt_dok[2] else 0.0
            if any_kept and ch_d > MOUNT_ROT_APPLY_MIN_DEG:
                s.gram_ch[:] = 0.0
                s.rhs_ch[:] = 0.0
                m2 = s.mnt_dm9[2]
                c0, c1, c2 = float(s.u_ch_hat[0]), float(s.u_ch_hat[1]), float(s.u_ch_hat[2])
                t3_0 = m2[0] * c0 + m2[1] * c1 + m2[2] * c2
                t3_1 = m2[3] * c0 + m2[4] * c1 + m2[5] * c2
                t3_2 = m2[6] * c0 + m2[7] * c1 + m2[8] * c2
                cn = math.sqrt(t3_0 * t3_0 + t3_1 * t3_1 + t3_2 * t3_2)
                if ch_d <= MOUNT_ROT_INVALIDATE_DEG and math.isfinite(cn) and cn <= MAX_LEVER_M and t3_1 >= 0.05:
                    s.u_ch_hat[0], s.u_ch_hat[1], s.u_ch_hat[2] = t3_0, t3_1, t3_2
                else:
                    s.u_ch_hat[:] = s.u_ch_prior[:]
            self.capture_current_mount_rot_fix(skeleton)

        self.warm_started = cnt > 0
        self._lambda_prior = WARM_LAMBDA if cnt > 0 else COLD_LAMBDA
        _clear_m4a_state_njit(s)
        s.i64[I_ONLINE_STRAP_VER] += 1
        _pub_snap(s)
        _sync_snap_meig(s)
        self.last_snapshot = self._build_snapshot()
        return cnt

    merge_warm_start_per_edge_guarded = load_warm_start_per_edge_guarded
    mergeWarmStartPerEdgeGuarded = load_warm_start_per_edge_guarded

    def export_offsets_map(self) -> dict[str, list[float]]:
        return {ed.name: self.state.u_hat[ed.index].tolist() for ed in ALL_EDGES if self.is_edge_active(ed.index)}

    def _publish_heading_snapshot(self) -> None:
        _pub_snap(self.state)

    def copy_edge_u(self, e: int, dst6: Any) -> None:
        dst6[:6] = self.state.u_hat[e]

    def copy_edge_prior(self, e: int, dst6: Any) -> None:
        dst6[:6] = self.state.u_prior[e]

    def copy_edge_u_for_heading(self, e: int, dst6: Any) -> None:
        if (e == 6 or e == 7) and (not self.state.edge_b[EB_WARM, e]):
            dst6[:6] = self.state.u_arm[e - 6]
        else:
            dst6[:6] = self.state.u_hat[e]

    def copy_edge_u_for_disturbance_filter(self, e: int, dst6: Any) -> None:
        if isinstance(dst6, np.ndarray) and dst6.dtype == np.float64 and dst6.flags.c_contiguous and dst6.size >= 6:
            otpe_copy_edge_u_for_disturbance_filter_njit(self.state, e, dst6)
            return
        tmp = np.empty(6, dtype=np.float64)
        otpe_copy_edge_u_for_disturbance_filter_njit(self.state, e, tmp)
        dst6[:6] = tmp

    def copy_heading_snapshot(self, dst_edges: Any, dst_u_ch3: Any) -> None:
        for e in range(min(len(dst_edges), 9)):
            dst_edges[e][:6] = self.state.snap_e[e]
        n = min(len(dst_u_ch3), 3)
        dst_u_ch3[:n] = self.state.snap_ch[:n]

    def _reset_filter_state(self, ws: float) -> None:
        otpe_reset_filter_njit(self.state, float(ws))

    def on_yaw_reset(self, warmup_s: float = RESET_WARMUP_S) -> None:
        otpe_reset_yaw_njit(self.state, float(warmup_s))

    on_recenter_shift = on_yaw_reset
    on_unpause_tracking = on_yaw_reset

    def set_paused_for_tracking(self, paused: bool) -> None:
        if paused:
            self.on_yaw_reset()

    def on_mounting_reset(
        self,
        skeleton_or_yaw: Any = None,
        *,
        yaw_reset_included: bool = False,
        skeleton: Optional[HumanSkeleton] = None,
    ) -> None:
        self.on_mounting_or_full_reset(
            skeleton if skeleton is not None else (skeleton_or_yaw if not isinstance(skeleton_or_yaw, bool) else None)
        )

    @staticmethod
    def _rslot(sk: HumanSkeleton, s: int) -> Optional[Tracker]:
        pt = sk.pos_trackers
        if s == 0:
            hip_l = pt[6] if (pt[6] is not None and pt[6].send_data) else None
            waist_l = pt[5] if (pt[5] is not None and pt[5].send_data) else None
            return hip_l or waist_l or pt[6] or pt[5]
        if s == 1:
            hip_l = pt[6] if (pt[6] is not None and pt[6].send_data) else None
            waist_l = pt[5] if (pt[5] is not None and pt[5].send_data) else None
            return waist_l if (hip_l is not None and waist_l is not None) else (hip_l or waist_l or pt[6] or pt[5])
        if s == 2:
            return pt[4] or pt[3]
        if 3 <= s <= 8:
            return pt[(7, 8, 9, 10, 15, 16)[s - 3]]
        return None

    @staticmethod
    def _eff_mq(tr: Tracker) -> tuple[float, float, float, float]:
        """Full right-side sensor-to-bone frame R_right = mount_ori * attach_fix * mount_fix * tpose_fix."""
        if hasattr(tr, "get_right_mount_rot"):
            q = tr.get_right_mount_rot()
            w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        else:
            w, x, y, z = qmul_s(*tr.mounting_orientation, *tr.attachment_fix)
            w, x, y, z = qmul_s(w, x, y, z, *tr.mount_rot_fix)
            w, x, y, z = qmul_s(w, x, y, z, *tr.tpose_down_fix)
        n2 = w * w + x * x + y * y + z * z
        if (not math.isfinite(n2)) or n2 < 1e-12:
            return (1.0, 0.0, 0.0, 0.0)
        inv = 1.0 / math.sqrt(n2)
        return (w * inv, x * inv, y * inv, z * inv)

    def _extract_skel_mount_info(self, skeleton: HumanSkeleton) -> tuple[bool, bool, bool, bool]:
        self._upd_off21[:] = np.asarray(skeleton.offsets, dtype=np.float64)[:21]
        pt = skeleton.pos_trackers
        hip_l = pt[6] if (pt[6] is not None and pt[6].send_data) else None
        waist_l = pt[5] if (pt[5] is not None and pt[5].send_data) else None
        has_core = bool((pt[6] or pt[5]) and (pt[4] or pt[3]) and all(pt[i] is not None for i in (7, 8, 9, 10)))
        sep_w = bool(hip_l is not None and waist_l is not None)
        has_la = pt[15] is not None
        has_ra = pt[16] is not None
        for k in range(9):
            tr = self._rslot(skeleton, k)
            if tr is not None:
                self._upd_present[k] = 1
                self._upd_emnt[k, :] = self._eff_mq(tr)
            else:
                self._upd_present[k] = 0
                self._upd_emnt[k, :] = (1.0, 0.0, 0.0, 0.0)
        return has_core, sep_w, has_la, has_ra

    def _mask_unmounted_slots(self, skeleton: HumanSkeleton) -> None:
        has_clean = bool(self.state.u8[U_HAS_CLEAN_RESET] != 0)
        for k in range(9):
            if self._upd_present[k] != 0:
                tr = self._rslot(skeleton, k)
                if tr is None or ((not has_clean) and (not bool(getattr(tr, "has_reset_applied", False)))):
                    self._upd_present[k] = 0
                    self._upd_emnt[k, :] = (1.0, 0.0, 0.0, 0.0)

    def capture_slot_mount_rot_fix(self, slot: int, tr: Tracker) -> None:
        self._tmp_q4[:] = self._eff_mq(tr)
        _capture_slot_mnt_njit(self.state, slot, self._tmp_q4)

    def capture_current_mount_rot_fix(self, skeleton: HumanSkeleton) -> None:
        self._extract_skel_mount_info(skeleton)
        self._mask_unmounted_slots(skeleton)
        otpe_capture_mount_rot_fix_njit(self.state, self._upd_present, self._upd_emnt)

    def compute_mount_rot_fix_deltas(self, skeleton: HumanSkeleton) -> None:
        self._extract_skel_mount_info(skeleton)
        otpe_compute_mount_deltas_njit(self.state, self._upd_present, self._upd_emnt)

    def on_mounting_or_full_reset(self, skeleton: Optional[HumanSkeleton] = None) -> None:
        if skeleton is not None:
            has_core, sep_w, has_la, has_ra = self._extract_skel_mount_info(skeleton)
            otpe_reset_mounting_or_full_njit(
                self.state, True, self._upd_off21, has_core, sep_w, has_la, has_ra, self._upd_present, self._upd_emnt
            )
        else:
            otpe_reset_mounting_or_full_njit(
                self.state, False, self._upd_off21, False, False, False, False, self._upd_present, self._upd_emnt
            )
        self.last_snapshot = self._build_snapshot()

    on_full_reset = on_mounting_or_full_reset

    def reset_cold(self, skeleton: Optional[HumanSkeleton] = None) -> None:
        if skeleton is not None:
            has_core, sep_w, has_la, has_ra = self._extract_skel_mount_info(skeleton)
            self._mask_unmounted_slots(skeleton)
            otpe_reset_cold_njit(
                self.state, True, self._upd_off21, has_core, sep_w, has_la, has_ra, self._upd_present, self._upd_emnt
            )
        else:
            otpe_reset_cold_njit(
                self.state, False, self._upd_off21, False, False, False, False, self._upd_present, self._upd_emnt
            )
        self.last_snapshot = self._build_snapshot()

    def reset_edges_touching_slot(self, slot: int, preserve_prior: bool = False) -> None:
        otpe_reset_edges_touching_slot_njit(self.state, int(slot), bool(preserve_prior))
        self.last_snapshot = self._build_snapshot()

    def bump_mount_epoch_for_polarity_fix(self) -> None:
        otpe_bump_mount_epoch_njit(self.state)

    def _post_step_flags(self, flags: int) -> bool:
        if (flags & 8) and self._on_all_green_persist is not None:
            self._on_all_green_persist(self.export_offsets_map())
        if flags & 16:
            _LOG.warning("[OTPE] All edges GREEN, but saved strap offset validation rejected persistence")
        if flags & 4:
            self.last_snapshot = self._build_snapshot()
        return (flags & 1) != 0

    def update(
        self,
        skeleton: HumanSkeleton,
        now_ns: Optional[int] = None,
        shared_bus: Optional[Any] = None,
        shared_posture: Optional[Any] = None,
    ) -> bool:
        if skeleton.pause_tracking:
            return False
        pt = skeleton.pos_trackers
        hip, waist, chest = pt[6], pt[5], (pt[4] or pt[3])
        l_th, r_th, l_sh, r_sh, l_ua, r_ua = pt[7], pt[8], pt[9], pt[10], pt[15], pt[16]
        head = skeleton.head_tracker
        hip_l = hip if (hip is not None and hip.send_data) else None
        waist_l = waist if (waist is not None and waist.send_data) else None
        pelvis = hip_l or waist_l or hip or waist
        if any(x is None for x in (pelvis, chest, l_th, r_th, l_sh, r_sh)):
            return False
        sep_w = (hip_l is not None) and (waist_l is not None)
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        trs = (pelvis, waist_l if sep_w else pelvis, chest, l_th, r_th, l_sh, r_sh, l_ua, r_ua)
        for idx, tr in enumerate(trs):
            if tr is None:
                self._upd_present[idx] = 0
                self._upd_send[idx] = 0
                self._upd_nrst[idx] = 0
                self._upd_hage[idx] = MAX_AGE_MS
                self._upd_lns[idx] = 0
                self._upd_elig[idx] = 0
                continue
            self._upd_present[idx] = 1
            self._upd_send[idx] = 1 if tr.send_data else 0
            self._upd_nrst[idx] = 1 if tr.needs_reset else 0
            self._upd_hage[idx] = float(tr.hard_packet_age_ms())
            self._upd_lns[idx] = int(tr.last_data_tick_ns)
            elig = (
                (not tr.is_internal)
                and (not tr.is_hmd)
                and (not tr.is_computed)
                and (not tr.has_pos)
                and tr.has_rot
                and tr.has_acc
                and tr.data_type == TrackerDataType.ROTATION
                and tr.accel_polarity_trusted
            )
            self._upd_elig[idx] = 1 if elig else 0
            if tr.send_data:
                if not self.state.has_mnt[idx]:
                    self._upd_emnt[idx, :] = self._eff_mq(tr)
                q = tr.get_physics_rot(self._tmp_q4)
                self._upd_pq[idx, 0] = float(q[0])
                self._upd_pq[idx, 1] = float(q[1])
                self._upd_pq[idx, 2] = float(q[2])
                self._upd_pq[idx, 3] = float(q[3])
                if elig:
                    aw = tr.get_world_adjusted_accel(self._tmp_v3)
                    self._upd_wacc[idx, 0] = float(aw[0])
                    self._upd_wacc[idx, 1] = float(aw[1])
                    self._upd_wacc[idx, 2] = float(aw[2])

        has_head = head is not None
        hmd_pos_ok = bool(has_head and head.send_data and head.has_pos and head.has_rot)
        hmd_hard_age = float(head.hard_packet_age_ms()) if has_head else MAX_AGE_MS
        hmd_lns = int(head.last_data_tick_ns) if has_head else 0
        if has_head:
            ph = head.pos
            qh = head.get_adjusted_rot(self._tmp_q4)
            self._upd_hpos[0], self._upd_hpos[1], self._upd_hpos[2] = float(ph[0]), float(ph[1]), float(ph[2])
            self._upd_hq[0], self._upd_hq[1], self._upd_hq[2], self._upd_hq[3] = float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3])
        else:
            self._upd_hpos[:] = 0.0
            self._upd_hq[:] = (1.0, 0.0, 0.0, 0.0)

        use_bus = shared_bus is not None and int(getattr(shared_bus, "step_seq", 0)) > 0
        bus_st = (shared_bus.state if hasattr(shared_bus, "state") else shared_bus) if use_bus else None
        use_ps = shared_posture is not None and int(getattr(shared_posture, "step_seq", 0)) > 0
        ext_off_h = bool(shared_posture.hmd_off_head) if use_ps else False
        ext_e0_d = False
        if (ik := skeleton.ik_heading_manager) is not None:
            if not use_ps:
                ah = _attr(ik, "auto_heading", "autoHeading")
                if ah is not None and (fn := _attr(ah, "is_hmd_off_head_latest", "isHmdOffHeadLatest")) is not None:
                    ext_off_h = bool(fn())
            hd = _attr(ik, "high_disturbance_filter", "highDisturbanceFilter")
            if hd is not None and hd.enabled and (not _attr(hd, "paused_for_calibration", "pausedForCalibration", False)):
                is_d = _attr(hd, "is_slot_disturbed", "isSlotDisturbed")
                gw = _attr(hd, "get_slot_weight", "getSlotWeight")
                gl = _attr(hd, "get_lying_prob", "getLyingProb")
                ext_e0_d = bool(is_d(0) or is_d(1) or gw(0) < 0.95 or gw(1) < 0.95 or gl() >= 0.15)
        ps_st = (shared_posture.state if hasattr(shared_posture, "state") else shared_posture) if use_ps else None
        if use_bus or use_ps:
            st = self.state
            flags = _otpe_update_from_arrays_core_njit(
                st,
                t_ns,
                False,
                sep_w,
                self._upd_present,
                self._upd_send,
                self._upd_nrst,
                self._upd_hage,
                self._upd_lns,
                self._upd_elig,
                self._upd_pq,
                self._upd_wacc,
                self._upd_emnt,
                has_head,
                hmd_pos_ok,
                hmd_hard_age,
                hmd_lns,
                self._upd_hpos,
                self._upd_hq,
                ext_off_h,
                ext_e0_d,
                use_bus,
                bus_st.f64 if bus_st is not None else st.f64,
                bus_st.i64 if bus_st is not None else st.i64,
                bus_st.a_f if bus_st is not None else st.a_f,
                bus_st.k_f if bus_st is not None else st.k_f,
                bus_st.ah_f if bus_st is not None else st.ah_f,
                bus_st.p_neck if bus_st is not None else st.p_hmd,
                bus_st.slot_usable if bus_st is not None else st.slot_b[SB_USABLE],
                bus_st.slot_fresh if bus_st is not None else st.slot_b[SB_FRESH],
                use_ps,
                ps_st.f64 if ps_st is not None else st.f64,
                ps_st.i64 if ps_st is not None else st.i64,
                ps_st.u8 if ps_st is not None else st.u8,
            )
        else:
            flags = otpe_update_from_arrays_njit(
                self.state,
                t_ns,
                False,
                sep_w,
                self._upd_present,
                self._upd_send,
                self._upd_nrst,
                self._upd_hage,
                self._upd_lns,
                self._upd_elig,
                self._upd_pq,
                self._upd_wacc,
                self._upd_emnt,
                has_head,
                hmd_pos_ok,
                hmd_hard_age,
                hmd_lns,
                self._upd_hpos,
                self._upd_hq,
                ext_off_h,
                ext_e0_d,
            )
        return self._post_step_flags(flags)

    update_from_skeleton = update

    def _step_direct(self, dt: float, a: Any, r: Any, p: Any, q: Any, guarded: bool, h_age: float, ag: Any) -> bool:
        a27 = np.ascontiguousarray(a, dtype=np.float64).ravel()
        r81 = np.ascontiguousarray(r, dtype=np.float64).ravel()
        ag9 = np.ascontiguousarray(ag, dtype=np.float64).ravel() if ag is not None else self._tmp_a9
        px, py, pz = (float(p[0]), float(p[1]), float(p[2])) if p is not None else (0.0, 0.0, 0.0)
        qw, qx, qy, qz = (float(q[0]), float(q[1]), float(q[2]), float(q[3])) if guarded else (1.0, 0.0, 0.0, 0.0)
        flags = otpe_step_direct_njit(
            self.state, float(dt), a27, r81, px, py, pz, guarded, qw, qx, qy, qz, float(h_age), ag is not None, ag9
        )
        return self._post_step_flags(flags)

    def step_direct(self, dt: float, a_world_9x3: Any, r_adj_9x9: Any, p_hmd_3: Any = None, age_ms_9: Any = None) -> bool:
        return self._step_direct(dt, a_world_9x3, r_adj_9x9, p_hmd_3, None, False, 0.0, age_ms_9)

    def step_direct_guarded(
        self,
        dt: float,
        a_world_9x3: Any,
        r_adj_9x9: Any,
        p_hmd_3: Any,
        q_hmd: Any,
        hmd_age_ms: float = 0.0,
        age_ms_9: Any = None,
    ) -> bool:
        return self._step_direct(dt, a_world_9x3, r_adj_9x9, p_hmd_3, q_hmd, True, hmd_age_ms, age_ms_9)

    def step_packed(
        self,
        dt: float,
        ages_ms: np.ndarray,
        enforce_live_guard: bool,
        has_q_hmd: bool,
        qh_w: float,
        qh_x: float,
        qh_y: float,
        qh_z: float,
        hmd_age_ms: float,
        has_positional_hmd: Optional[bool] = None,
        has_invalid_input: bool = False,
        inputs_prevalidated: bool = False,
    ) -> bool:
        ages_c = np.ascontiguousarray(ages_ms, dtype=np.float64).ravel()
        flags = otpe_step_packed_njit(
            self.state,
            float(dt),
            ages_c,
            bool(enforce_live_guard),
            bool(has_q_hmd),
            float(qh_w),
            float(qh_x),
            float(qh_y),
            float(qh_z),
            float(hmd_age_ms),
            bool(has_q_hmd if has_positional_hmd is None else has_positional_hmd),
            bool(has_invalid_input),
            bool(inputs_prevalidated),
        )
        return self._post_step_flags(flags)

    def solve_and_check_green(self, t_now_s: Optional[float] = None) -> StrapSnapshot:
        t_val = float(self.state.f64[F_ELAPSED]) if t_now_s is None else float(t_now_s)
        s_flags = otpe_solve_green_njit(self.state, t_val)
        if (s_flags & 4) and self._on_all_green_persist is not None:
            self._on_all_green_persist(self.export_offsets_map())
        if s_flags & 8:
            _LOG.warning("[OTPE] All edges GREEN, but saved strap offset validation rejected persistence")
        self.last_snapshot = self._build_snapshot()
        return self.last_snapshot

    def apply_background_strap_estimate(self, bg_res: Any) -> bool:
        if bg_res is None or (not bool(bg_res.valid)):
            return False
        me = int(_attr(bg_res, "mount_epoch", "mountEpoch", -1))
        seq = int(_attr(bg_res, "solve_seq", "solveSeq", -1))
        me_a, u_a, g_a, sc_a, hr_a, r_a = (
            _attr(bg_res, s, c)
            for s, c in (
                ("min_eig_bg", "minEigBg"),
                ("u_bg", "uBg"),
                ("g_bg", "gBg"),
                ("slip_clean_bg", "slipCleanBg"),
                ("has_rhs_bg", "hasRhsBg"),
                ("rhs_bg", "rhsBg"),
            )
        )
        for e in range(9):
            self._bg_me[e] = float(me_a[e])
            us = np.asarray(u_a[e], np.float64).ravel() if u_a[e] is not None else None
            gs = np.asarray(g_a[e], np.float64).ravel() if g_a[e] is not None else None
            if us is not None and us.size >= 6 and gs is not None and gs.size >= 36:
                self._bg_u[e, :] = us[:6]
                self._bg_g[e, :] = gs[:36]
                self._bg_sc[e] = bool(sc_a[e])
            else:
                self._bg_u[e, :] = 0.0
                self._bg_g[e, :] = 0.0
                self._bg_sc[e] = False
            rs = np.asarray(r_a[e], np.float64).ravel() if (bool(hr_a[e]) and r_a[e] is not None) else None
            if rs is not None and rs.size >= 6:
                self._bg_hr[e] = True
                self._bg_r[e, :] = rs[:6]
            else:
                self._bg_hr[e] = False
                self._bg_r[e, :] = 0.0
        w_end = float(_attr(bg_res, "window_end_t_sec", "windowEndTSec", 0.0))
        t_sol = float(_attr(bg_res, "t_solve_sec", "tSolveSec", 0.0))
        w_clean = _attr(bg_res, "window_strap_clean", "windowStrapClean", None)
        u_win = _attr(bg_res, "u_win_bg", "uWinBg", None)
        self._bg_wclean[:] = False
        self._bg_uwin[:, :] = 0.0
        if w_clean is not None and u_win is not None:
            wc_arr = np.asarray(w_clean, dtype=np.bool_).ravel()
            uw_arr = np.asarray(u_win, dtype=np.float64).ravel()
            for e in range(min(9, wc_arr.size)):
                self._bg_wclean[e] = bool(wc_arr[e])
            if uw_arr.size >= 54:
                self._bg_uwin[:, :] = uw_arr[:54].reshape((9, 6))
        any_u = bool(
            otpe_apply_bgref_njit(
                self.state, True, me, seq, self._bg_me, self._bg_u, self._bg_g, self._bg_sc, self._bg_hr, self._bg_r,
                w_end, t_sol, self._bg_wclean, self._bg_uwin,
            )
        )
        if any_u:
            self.last_snapshot = self._build_snapshot()
        return any_u

    @property
    def m4a_reanchor_count(self) -> int:
        return int(self.state.i64[I_M4A_REANCHOR_COUNT])

    def get_online_strap_version(self) -> int:
        return int(otpe_get_online_strap_version_njit(self.state))

    def copy_online_strap_snapshot(self, dst54: np.ndarray) -> int:
        return int(otpe_copy_online_strap_snapshot_njit(self.state, dst54))

    def consume_pending_bg_prior_reanchor_mask(self) -> int:
        return int(otpe_consume_pending_bg_reanchor_mask_njit(self.state))

    def is_m4a_pending_for_test(self, edge_index: int) -> bool:
        return 0 <= edge_index < M4A_EDGE_COUNT and bool(self.state.m4a_has_pending[edge_index])

    def clear_background_state(self) -> None:
        otpe_clear_bgref_njit(self.state)
        self.last_snapshot = self._build_snapshot()

    def seed_locked_green(self, u_hat_9x6: np.ndarray, min_eig_9: np.ndarray, u_ch_3: np.ndarray, stand_hmd_y: float) -> None:
        uh = np.ascontiguousarray(u_hat_9x6, dtype=np.float64).reshape((9, 6))
        me = np.ascontiguousarray(min_eig_9, dtype=np.float64).ravel()[:9]
        uc = np.ascontiguousarray(u_ch_3, dtype=np.float64).ravel()[:3]
        otpe_seed_locked_green_njit(self.state, uh, me, uc, float(stand_hmd_y))
        self.last_snapshot = self._build_snapshot()

    def _build_snapshot(self) -> StrapSnapshot:
        edges = [
            EdgeStatusSnapshot(
                ed.name,
                bool(self.state.edge_b[EB_GREEN, ed.index]),
                float(self.state.edge_min_eig[ed.index]),
                float(self.state.edge_f[EF_STAB, ed.index]),
                self.state.u_hat[ed.index, :3].copy(),
                self.state.u_hat[ed.index, 3:].copy(),
            )
            for ed in ALL_EDGES
            if self.is_edge_active(ed.index)
        ]
        slip = [
            ed.name
            for ed in ALL_EDGES
            if self.is_edge_active(ed.index) and self.state.edge_b[EB_SLIP, ed.index]
        ]
        ng = sum(1 for es in edges if es.green)
        return StrapSnapshot(
            self.enabled,
            self.warm_started,
            not self.has_clean_reset,
            len(edges) > 0 and ng == len(edges),
            ng,
            float(self.state.f64[F_T_ACCUM]),
            float(self.state.f64[F_WARMUP]),
            edges,
            slip,
        )


__all__ = [
    "ALL_EDGES",
    "ANAT_AXIAL_FRAC",
    "AUX_E8_POST_LOCK_GRACE_S",
    "BCLS_DEFAULT_SIGMA_K",
    "BCLS_MIN_QUIET_DT_S",
    "BCLS_QUIET_K_FROB_MAX",
    "BCLS_RAW_FLOOR_FRAC",
    "CAUCHY_EDGE_LEN_COEFF",
    "CAUCHY_FLOOR_MPS2",
    "CAUCHY_Y_ALPHA",
    "CHANNELS_PER_TRACKER",
    "COLD_LAMBDA",
    "COM_HP_FC_HZ",
    "COM_HP_WC",
    "COM_LP_FC_HZ",
    "COM_LP_WC",
    "COM_LP_WC2",
    "COM_WARMUP_S",
    "E0_DISTURB_COOLDOWN_S",
    "E0_NON_UPRIGHT_WEIGHT",
    "EB_CYAW",
    "EB_GREEN",
    "EB_SLIP",
    "EB_VER",
    "EB_VLOCK",
    "EB_WARM",
    "EDGES",
    "EDGE_CHILD",
    "EDGE_HIP_CHEST",
    "EDGE_HIP_CHEST_DIRECT",
    "EDGE_PARENT",
    "EF_CLEN",
    "EF_LAM",
    "EF_ONEIG",
    "EF_SCLK",
    "EF_SNAP_MEIG",
    "EF_SEXC",
    "EF_STAB",
    "EF_SY2",
    "EF_VDU",
    "EF_VEIG",
    "EF_VEXC",
    "EF_VNEXT",
    "EF_VRMS",
    "EF_VY2",
    "EF_WDT",
    "EdgeDef",
    "EdgeSnapshot",
    "EdgeStatusSnapshot",
    "FC_HZ",
    "FTZ_THRESH",
    "F_AUX_E8_REM",
    "F_COM_STALE",
    "F_COM_WARMUP",
    "F_E0_COOLDOWN",
    "F_ELAPSED",
    "F_HMD_ANC_CLK",
    "F_HMD_INST_OMEGA",
    "F_HMD_MAX_AGE",
    "F_HMD_ROT_DEG_S",
    "F_HMD_SPD",
    "F_HMD_STALE",
    "F_HMD_WARMUP",
    "F_LAMBDA_PRIOR",
    "F_NEXT_SOLVE",
    "F_STALE_HOLD",
    "F_T_ACCUM",
    "F_WARMUP",
    "F_Y_STAND",
    "F_Y_STEP_DWELL",
    "F_Y_STEP_FROZEN",
    "F_Y_STEP_SUM",
    "HIST_CAP",
    "I_BG_EPOCH",
    "I_BG_HAS_CACHE",
    "I_COM_INIT",
    "I_COM_VALID",
    "I_HAS_ANC",
    "I_HAS_PREV_OMG",
    "I_AUTOCAL_VERIFIED_MASK",
    "I_HIST_COUNT",
    "I_HIST_WRITE",
    "I_HMD_INIT",
    "I_LAST_BG_SEQ",
    "I_LAST_TICK_NS",
    "I_LOCKED_GREEN",
    "I_LOGGED_REJ",
    "I_MIN_BG_SEQ",
    "I_MOUNT_EPOCH",
    "I_N_UPDATES",
    "I_PERSISTED",
    "I_SVF_INIT",
    "I_SVF_VALID",
    "I_USABLE_MASK",
    "I_Y_STAND_N",
    "I_Y_STEP_N",
    "MAX_AGE_MS",
    "MAX_DT_S",
    "MAX_LEVER_M",
    "MAX_SAVED_LEVER_NORM_M",
    "MAX_SAVED_RADIAL_M",
    "MIN_EDGE_K_FROB",
    "MOUNT_ROT_APPLY_MIN_DEG",
    "MOUNT_ROT_INVALIDATE_DEG",
    "NUM_EDGES",
    "NUM_TRACKERS",
    "OTPE_F64_LEN",
    "OTPE_I64_LEN",
    "OTPE_U8_LEN",
    "OnlineTrackerPositionEstimator",
    "OtpeState",
    "RESET_WARMUP_S",
    "ROLE_NAMES",
    "SB_EXCL",
    "SB_FRESH",
    "SB_INIT",
    "SB_USABLE",
    "SF_KFROB",
    "SF_MAX_AGE",
    "SF_QDT",
    "SF_STALE",
    "SF_WARM",
    "SIGMA_MIN_THRESH",
    "SLIP_BOUT_EXC_S",
    "SLIP_BOUT_MIN_Y2",
    "SLIP_BOUT_SEP_S",
    "SLIP_CONSECUTIVE_BOUTS",
    "SLIP_MAX_DU_M",
    "SLIP_MAX_REL_RMS",
    "SLIP_MIN_REL_RMS_FOR_DU",
    "STAB_THRESH_M",
    "STAB_WINDOW_S",
    "STALE_RECOVERY_WARMUP_S",
    "STRAP_GAMMA_OVERWRITE_THRESH",
    "StrapSnapshot",
    "TORSO_CO_MOVE_K_MIN",
    "TORSO_EIG1_MIN_THRESH",
    "TORSO_EIG3_MIN_THRESH",
    "TORSO_K_FROB_FULL",
    "TORSO_K_FROB_MIN",
    "TORSO_SIGMA_MIN_THRESH",
    "TOTAL_EDGE_SLOTS",
    "U_ENABLED",
    "U_EXT_E0_DISTURBED",
    "U_EXT_HMD_OFF_HEAD",
    "U_HAS_CLEAN_RESET",
    "U_HAS_LEFT_ARM",
    "U_HAS_RIGHT_ARM",
    "U_HAS_WAIST",
    "U_LAST_USE_ANAT",
    "U_WARM_STARTED",
    "VERIFY_MAX_DU_M",
    "VERIFY_MAX_REL_RMS",
    "VERIFY_MIN_EIG",
    "VERIFY_MIN_EXC_S",
    "VERIFY_MIN_Y2",
    "VERIFY_REL_DU_GATE_M",
    "WARM_LAMBDA",
    "WC",
    "WC2",
    "build_anat_cold_priors",
    "is_valid_saved_strap_offsets",
    "make_otpe_state",
    "otpe_apply_bgref_njit",
    "otpe_bump_mount_epoch_njit",
    "otpe_capture_mount_rot_fix_njit",
    "otpe_clear_bgref_njit",
    "otpe_compute_mount_deltas_njit",
    "otpe_consume_pending_bg_reanchor_mask_njit",
    "otpe_copy_edge_u_for_disturbance_filter_njit",
    "otpe_copy_heading_snapshot_njit",
    "otpe_copy_online_strap_snapshot_njit",
    "otpe_evaluate_m4a_reanchor_njit",
    "otpe_get_expected_eye_height_njit",
    "otpe_get_online_strap_version_njit",
    "otpe_is_edge_active_njit",
    "otpe_is_edge_solved_njit",
    "otpe_is_locked_green_njit",
    "otpe_is_torso_leg_all_green_njit",
    "otpe_reset_cold_njit",
    "otpe_reset_edges_touching_slot_njit",
    "otpe_reset_filter_njit",
    "otpe_reset_mounting_or_full_njit",
    "otpe_reset_yaw_njit",
    "otpe_seed_locked_green_njit",
    "otpe_set_active_topology_njit",
    "otpe_set_head_neck_offsets_njit",
    "otpe_set_nominal_priors_njit",
    "otpe_solve_green_njit",
    "otpe_step_direct_njit",
    "rate_adaptive_hard_age_ms",
    "otpe_step_packed_njit",
    "otpe_update_from_arrays_njit",
    "solve_batch_zp_svf4_warm_start",
    "solve_batch_zp_svf4_warm_start_streaming",
    "get_otpe_cfunc_addr",
]


# ---------------------------------------------------------------------------
# Lazy @cfunc(cache=True) C-ABI seam (zero eager compile at import time)
# ---------------------------------------------------------------------------

import threading as _seam_threading
from numba import carray as _seam_carray
from shark_py.shark.seam_abi import (
    OTPE_OP_APPLY_BGREF as _OTPE_OP_APPLY_BGREF,
    OTPE_OP_RESET_YAW as _OTPE_OP_RESET_YAW,
    OTPE_OP_STEP_DIRECT as _OTPE_OP_STEP_DIRECT,
    OTPE_PTR_BG_PUB_EDGE_B as _OTPE_P_EDGE_B,
    OTPE_PTR_BG_PUB_G_BG as _OTPE_P_G_BG,
    OTPE_PTR_BG_PUB_ME as _OTPE_P_ME,
    OTPE_PTR_BG_PUB_RHS_BG as _OTPE_P_RHS_BG,
    OTPE_PTR_BG_PUB_U_BG as _OTPE_P_U_BG,
    OTPE_PTR_BG_PUB_U_WIN_BG as _OTPE_P_U_WIN_BG,
    OTPE_PTR_DYN_AGE9 as _OTPE_P_AGE9,
    OTPE_PTR_DYN_AWORLD as _OTPE_P_AWORLD,
    OTPE_PTR_DYN_MAXAGE9 as _OTPE_P_MAXAGE9,
    OTPE_PTR_DYN_RADJ as _OTPE_P_RADJ,
    OTPE_PTR_FEB_AF as _OTPE_P_FEB_AF,
    OTPE_PTR_FEB_AHF as _OTPE_P_FEB_AHF,
    OTPE_PTR_FEB_F64 as _OTPE_P_FEB_F64,
    OTPE_PTR_FEB_I64 as _OTPE_P_FEB_I64,
    OTPE_PTR_FEB_KF as _OTPE_P_FEB_KF,
    OTPE_PTR_FEB_PNECK as _OTPE_P_FEB_PNECK,
    OTPE_PTR_FEB_SFRESH as _OTPE_P_FEB_SFRESH,
    OTPE_PTR_FEB_SUSABLE as _OTPE_P_FEB_SUSABLE,
    OTPE_PTR_PS_F64 as _OTPE_P_PS_F64,
    OTPE_PTR_PS_I64 as _OTPE_P_PS_I64,
    OTPE_PTR_PS_U8 as _OTPE_P_PS_U8,
    SIG_SEAM as _OTPE_SIG_SEAM,
    int_to_voidptr as _seam_i2p,
)


def _otpe_cfunc_entry(ptrs, iargs, fargs):
    otpe = OtpeState(
        _seam_carray(_seam_i2p(ptrs[0]), (21,), np.float64),
        _seam_carray(_seam_i2p(ptrs[1]), (27,), np.int64),
        _seam_carray(_seam_i2p(ptrs[2]), (9,), np.uint8),
        _seam_carray(_seam_i2p(ptrs[3]), (27,), np.float64),
        _seam_carray(_seam_i2p(ptrs[4]), (81,), np.float64),
        _seam_carray(_seam_i2p(ptrs[5]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[6]), (81,), np.float64),
        _seam_carray(_seam_i2p(ptrs[7]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[8]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[9]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[10]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[11]), (6, 108), np.float64),
        _seam_carray(_seam_i2p(ptrs[12]), (6, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[13]), (8, 15), np.float64),
        _seam_carray(_seam_i2p(ptrs[14]), (5, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[15]), (4, 9), np.bool_),
        _seam_carray(_seam_i2p(ptrs[16]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[17]), (9, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[18]), (9, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[19]), (9, 36), np.float64),
        _seam_carray(_seam_i2p(ptrs[20]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[21]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[22]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[23]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[24]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[25]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[26]), (2, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[27]), (2, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[28]), (2, 43), np.float64),
        _seam_carray(_seam_i2p(ptrs[29]), (15, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[30]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[31]), (6, 9), np.bool_),
        _seam_carray(_seam_i2p(ptrs[32]), (9,), np.int32),
        _seam_carray(_seam_i2p(ptrs[33]), (9, 5, 16), np.float64),
        _seam_carray(_seam_i2p(ptrs[34]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[35]), (9, 55), np.float64),
        _seam_carray(_seam_i2p(ptrs[36]), (9, 3), np.bool_),
        _seam_carray(_seam_i2p(ptrs[37]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[38]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[39]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[40]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[41]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[42]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[43]), (9, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[44]), (9,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[45]), (9, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[46]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[47]), (9,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[48]), (16,), np.float64),
        _seam_carray(_seam_i2p(ptrs[49]), (16, 9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[50]), (7,), np.float64),
        _seam_carray(_seam_i2p(ptrs[51]), (4,), np.float64),
        _seam_carray(_seam_i2p(ptrs[52]), (8,), np.float64),
        _seam_carray(_seam_i2p(ptrs[53]), (54,), np.float64),
        _seam_carray(_seam_i2p(ptrs[54]), (6,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[55]), (6,), np.float64),
        _seam_carray(_seam_i2p(ptrs[56]), (6, 6), np.float64),
    )
    op = iargs[0]
    if op == _OTPE_OP_STEP_DIRECT:
        a_world = _seam_carray(_seam_i2p(ptrs[_OTPE_P_AWORLD]), (27,), np.float64)
        r_adj = _seam_carray(_seam_i2p(ptrs[_OTPE_P_RADJ]), (81,), np.float64)
        age9 = _seam_carray(_seam_i2p(ptrs[_OTPE_P_AGE9]), (9,), np.float64)
        has_ma = iargs[3] != 0
        use_bus = iargs[4] != 0
        use_ps = iargs[5] != 0
        ma9 = _seam_carray(_seam_i2p(ptrs[_OTPE_P_MAXAGE9]), (9,), np.float64) if has_ma else otpe.age_scr
        bus_f64 = _seam_carray(_seam_i2p(ptrs[_OTPE_P_FEB_F64]), (16,), np.float64)
        bus_i64 = _seam_carray(_seam_i2p(ptrs[_OTPE_P_FEB_I64]), (16,), np.int64)
        bus_af = _seam_carray(_seam_i2p(ptrs[_OTPE_P_FEB_AF]), (27,), np.float64)
        bus_kf = _seam_carray(_seam_i2p(ptrs[_OTPE_P_FEB_KF]), (81,), np.float64)
        bus_ahf = _seam_carray(_seam_i2p(ptrs[_OTPE_P_FEB_AHF]), (3,), np.float64)
        bus_pneck = _seam_carray(_seam_i2p(ptrs[_OTPE_P_FEB_PNECK]), (3,), np.float64)
        bus_susable = _seam_carray(_seam_i2p(ptrs[_OTPE_P_FEB_SUSABLE]), (9,), np.bool_)
        bus_sfresh = _seam_carray(_seam_i2p(ptrs[_OTPE_P_FEB_SFRESH]), (9,), np.bool_)
        ps_f64 = _seam_carray(_seam_i2p(ptrs[_OTPE_P_PS_F64]), (16,), np.float64)
        ps_i64 = _seam_carray(_seam_i2p(ptrs[_OTPE_P_PS_I64]), (8,), np.int64)
        ps_u8 = _seam_carray(_seam_i2p(ptrs[_OTPE_P_PS_U8]), (12,), np.uint8)
        grd = iargs[1] != 0
        hag = iargs[2] != 0
        hma = fargs[9] if has_ma else MAX_AGE_MS
        _otpe_step_direct_core_njit(
            otpe, fargs[0], a_world, r_adj,
            fargs[1], fargs[2], fargs[3], grd,
            fargs[4], fargs[5], fargs[6], fargs[7],
            fargs[8], hag, age9,
            has_ma, hma, ma9,
            use_bus, bus_f64, bus_i64, bus_af, bus_kf, bus_ahf, bus_pneck, bus_susable, bus_sfresh,
            use_ps, ps_f64, ps_i64, ps_u8,
            iargs[6] != 0, iargs[7] != 0,
        )
        return 0
    if op == _OTPE_OP_APPLY_BGREF:
        pub_me = _seam_carray(_seam_i2p(ptrs[_OTPE_P_ME]), (9,), np.float64)
        pub_u_bg = _seam_carray(_seam_i2p(ptrs[_OTPE_P_U_BG]), (9, 6), np.float64)
        pub_g_bg = _seam_carray(_seam_i2p(ptrs[_OTPE_P_G_BG]), (9, 36), np.float64)
        pub_edge_b = _seam_carray(_seam_i2p(ptrs[_OTPE_P_EDGE_B]), (3, 9), np.bool_)
        pub_rhs_bg = _seam_carray(_seam_i2p(ptrs[_OTPE_P_RHS_BG]), (9, 6), np.float64)
        pub_u_win_bg = _seam_carray(_seam_i2p(ptrs[_OTPE_P_U_WIN_BG]), (9, 6), np.float64)
        otpe_apply_bgref_njit(
            otpe, iargs[1] != 0, iargs[2], iargs[3],
            pub_me, pub_u_bg, pub_g_bg, pub_edge_b[1], pub_edge_b[0], pub_rhs_bg,
            fargs[0], fargs[1], pub_edge_b[2], pub_u_win_bg,
        )
        return int(otpe_consume_pending_bg_reanchor_mask_njit(otpe))
    if op == _OTPE_OP_RESET_YAW:
        otpe_reset_yaw_njit(otpe, fargs[0])
        return 0
    return -1


_OTPE_CFUNC = None
_OTPE_CFUNC_LOCK = _seam_threading.Lock()


def get_otpe_cfunc_addr() -> int:
    """Lazily compile/load the OTPE @cfunc seam and return its native C address."""
    global _OTPE_CFUNC
    from numba.core import config as _nb_config
    if _nb_config.DISABLE_JIT:
        return 0
    cf = _OTPE_CFUNC
    if cf is None:
        with _OTPE_CFUNC_LOCK:
            cf = _OTPE_CFUNC
            if cf is None:
                from numba import cfunc as _nb_cfunc
                cf = _nb_cfunc(_OTPE_SIG_SEAM, nopython=True, cache=True)(_otpe_cfunc_entry)
                _OTPE_CFUNC = cf
    return int(cf.address)
