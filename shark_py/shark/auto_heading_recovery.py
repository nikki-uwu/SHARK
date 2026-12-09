"""Fused Auto-Heading Recovery (SlimeVR AutoHeadingRecovery.kt @ 0b6adc1a4, non-feedback S^1 factor graph)."""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np
from numba import njit

from shark_py.shark.ik_math import huber_2d_yaw_align, solve_spd_cholesky
from shark_py.shark.posture_and_standing import (
    PS_F_Y_STAND as _PS_F_Y_STAND,
    PS_I_STEP_SEQ as _PS_I_STEP_SEQ,
    PS_I_Y_STAND_N as _PS_I_Y_STAND_N,
    PS_U_UPRIGHT_AHR as _PS_U_UPRIGHT_AHR,
)
from shark_py.shark.seated_lying_drift import SeatedDriftTelemetry, SeatedLyingDriftEstimator
from shark_py.shark.tiny_ori import AutoHeadingOriKotlinNet, InferenceResult
from shark_py.slimevr.math_quat import DEG_TO_RAD, RAD_TO_DEG, Quaternion

logger = logging.getLogger(__name__)

NUM_IMUS, NUM_EDGES, EDGE_HIP_CHEST_DIRECT, TOTAL_EDGE_SLOTS = 9, 8, 8, 9
OBS_UNOBSERVABLE, OBS_BRIDGED, OBS_OBSERVED = 0, 1, 2
GREEN_MIN_EIG_BG = 12.0
BG_STRAP_ME_LO = 3.0
_UNSET = object()

RING_5HZ_CAP, MIN_5HZ_FRAMES, SAMPLE_DT_5 = 600, 100, 0.2
RING_25HZ_CAP, SAMPLE_DT_25, CAL_WINDOW_MAX_S = 750, 0.04, 60.0
MAX_SLEW_DEG_PER_S, MIN_EDGE_INFO, UPRIGHT_FRAC_MIN = 0.5, 180.0, 0.45
BG_GAZE_THRESH_DEG, BG_GAZE_HOLD_S = 18.0, 0.40
BG_Q_PROP_VAR_PER_S = (0.70 * DEG_TO_RAD) ** 2
BG_L_CAP = 1.0 / ((6.0 * DEG_TO_RAD) ** 2)
BG_L_FLOOR = 1.0 / ((15.0 * DEG_TO_RAD) ** 2)
# Continuous arm target persistence & confidence-scaled slew (Subsystem 1)
ARM_PERSIST_Q_DEG_SQRT_S = 0.70  # Matches _step_bg_solve_njit Woodbury arm diffusion
ARM_PERSIST_SIG_HALF_DEG = 12.0  # Continuous diffusion deceleration scale
ARM_SLEW_BOOST_MAX = 2.5         # Smooth continuous boost up to 1.75 deg/s on tight high-z errors
ARM_SLEW_SIG_LO_DEG = 4.5        # Full slew-boost confidence floor
ARM_SLEW_SIG_HI_DEG = 10.0       # Zero slew-boost confidence ceiling (matches G8 ceiling)
ARM_SLEW_Z_LO = 2.0              # Innovation z-score ramp start
ARM_SLEW_Z_HI = 5.0              # Innovation z-score ramp saturation

# -- AhrState typed 1D scalar & row index constants -------------------------
AHR_F_BG_FUSE_ACCUM_DT = 0
AHR_F_LIVE_GAZE_HOLD = 1
AHR_F_BG_GAZE_HOLD = 2
AHR_F_NON_UP_ACCUM_S = 3
AHR_F_LAST_NON_UP_DUR_S = 4
AHR_F_CAL_CH_YAW = 5
AHR_F_CAL_CH_INFO = 6
AHR_F_CAL_AC_RMS = 7
AHR_F_ELAPSED_SINCE_RESET_S = 8
AHR_F_LAST_INFER_MS = 9
AHR_F_LAST_UP_FRAC = 10
AHR_F_BODY_NON_UP_S = 11
AHR_F_PENDING_SEATED_SYNC = 12
AHR_F_LAST_HMD_YAW = 13
AHR_F_LAST_CH_RAW_YAW = 14
AHR_F_STAND_SEEN_CLK = 15
AHR_F_PREP_UP_F = 16
AHR_F_PREP_T_UP = 17
AHR_F_PREP_NOW_S = 18
AHR_F_SVF_CH_INFO = 19
AHR_F_INGEST_DT_S = 20
AHR_F_ARM_TGT_TPUB_L = 21
AHR_F_ARM_TGT_TPUB_R = 22
AHR_F_ARM_TGT_VAR0_L = 23
AHR_F_ARM_TGT_VAR0_R = 24
AHR_F64_LEN = 25

AHR_I_CURRENT_RC = 0
AHR_I_OPTICAL_6DOF_MASK = 1
AHR_I_RING5_W = 2
AHR_I_RING5_N = 3
AHR_I_RING5_GEN = 4
AHR_I_MONO_5HZ = 5
AHR_I_RING25_W = 6
AHR_I_RING25_N = 7
AHR_I_CAL_N25_LOCKED = 8
AHR_I_LAST_BG_ARM_MASK = 9
AHR_I_LAST_BG_SEQ = 10
AHR_I_LAST_5HZ_NS = 11
AHR_I_LAST_25HZ_NS = 12
AHR_I_LAST_MHE_NS = 13
AHR_I_LAST_STAND_NS = 14
AHR_I_LAST_SEATED_NS = 15
AHR_I_RESET_EPOCH = 16
AHR_I_RECENTER_EPOCH = 17
AHR_I_EQ_EPOCH = 18
AHR_I_RING5_FIRST_F = 19
AHR_I_RING5_LAST_F = 20
AHR_I_PREP_EFF_T = 21
AHR_I_PREP_EN25 = 22
AHR_I_PREP_DMASK_BITS = 23
AHR_I_PREP_WS_CRC64 = 24
AHR_I64_LEN = 25

AHR_U_ENABLED = 0
AHR_U_SEATED_DRIFT_ENABLED = 1
AHR_U_HAS_WAIST = 2
AHR_U_HAS_LEFT_ARM = 3
AHR_U_HAS_RIGHT_ARM = 4
AHR_U_MOTION_SINCE_INFER = 5
AHR_U_PAUSED_CALIB = 6
AHR_U_PAUSED_TRACK = 7
AHR_U_HMD_STABILIZING = 8
AHR_U_CAL_LOCKED_MOUNT_ONLY = 9
AHR_U_LIVE_UPRIGHT_NOW = 10
AHR_U_BG_FUSION_ACTIVE = 11
AHR_U_HAS_BG_TARGET = 12
AHR_U_LAST_BG_BODY_OK = 13
AHR_U_LIVE_GAZE_ACT = 14
AHR_U_BG_GAZE_ACT = 15
AHR_U_LAST_HMD_OFF_HEAD = 16
AHR_U_HAD_NON_UP = 17
AHR_U_RING25_READY = 18
AHR_U_CAL_CH_LOCKED = 19
AHR_U_CAL_LOCKED = 20
AHR_U_LAST_SVF_BAND_OK = 21
AHR_U_RECENT_POSTURE_HOLD = 22
AHR_U_WAS_SEATED = 23
AHR_U_HAS_EVAL = 24
AHR_U_HAS_PREV_5HZ = 25
AHR_U_HAS_NET = 26
AHR_U_COUP_SVF_BAND_OK = 27
AHR_U_COUP_CAL_LOCKED = 28
AHR_U_COUP_PAUSED_POSTURE = 29
AHR_U_COUP_SIDEWAYS_GAZE = 30
AHR_U_CALIBRATED_MOUNTING_MODE = 31
AHR_U8_LEN = 32

# Row indices in AhrState.b9 (8, 9) bool_
AHR_B_BURST = 0
AHR_B_CTRL_BURST = 1
AHR_B_BG_ANCHORED = 2
AHR_B_CAL_EDGE_LOCKED = 3
AHR_B_SVF_MASK = 4
AHR_B_FRESH_IN9 = 5
AHR_B_PRES9 = 6
AHR_B_SD_FRESH = 7
AHR_B9_ROWS = 8

# Row indices in AhrState.scratch_sd (9, 9) float64
AHR_SD_QX = 0
AHR_SD_QY = 1
AHR_SD_QZ = 2
AHR_SD_QW = 3
AHR_SD_ACC = 4
AHR_SD_YAW = 5
AHR_SD_UPY = 6
AHR_SD_CUR = 7
AHR_SD_DELTA = 8
AHR_SD_ROWS = 9

# meta_i64 indices populated by ahr_prepare_infer_njit
AHR_META_EFF_T = 0
AHR_META_DROP_MASK_BITS = 1
AHR_META_RESET_EPOCH = 2
AHR_META_RECENTER_EPOCH = 3
AHR_META_EQ_EPOCH = 4
AHR_META_WS_CRC64 = 5
AHR_META_LEN = 6

# Bitmask flags returned by ahr_ingest_pre_seated_njit
AHR_INGEST_CONTINUE = 1
AHR_INGEST_RUN_SEATED = 2
AHR_INGEST_IN_SEATED = 4
AHR_INGEST_OPT_CHG = 8
AHR_INGEST_DO5 = 16
AHR_INGEST_HMD_OK_ALL_F = 32


class AhrState(NamedTuple):
    ring_q5: np.ndarray            # (600, 36) float32 [xyzw]
    ring_v5: np.ndarray            # (600, 21) float32 [pos3, xyzw] x 3
    ring5_fidx: np.ndarray         # (600,) int64
    prev_5hz_q: np.ndarray         # (36,) float32
    prev_5hz_hmd: np.ndarray       # (3,) float64
    ring_af: np.ndarray            # (750, 27) float64
    ring_kf: np.ndarray            # (750, 81) float64
    ring_fwd: np.ndarray           # (750, 4) float64
    ring_ahf: np.ndarray           # (750, 3) float64
    ring_acom: np.ndarray          # (750, 3) float64
    ring_kcom: np.ndarray          # (750, 9) float64
    ring_ahcom: np.ndarray         # (750, 3) float64
    ring_up: np.ndarray            # (750,) bool_
    ring_wh: np.ndarray            # (750,) float64
    ring_com_ok: np.ndarray        # (750,) bool_
    ring_sm: np.ndarray            # (750,) int32
    online_deg: np.ndarray         # (9,) float64
    applied_deg: np.ndarray        # (9,) float64
    applied_rad: np.ndarray        # (9,) float64
    target_deg: np.ndarray         # (9,) float64
    ctrl_target_deg: np.ndarray    # (9,) float64
    comb_tgt_deg: np.ndarray       # (9,) float64
    bg_delta: np.ndarray           # (9,) float64
    bg_delta_tgt: np.ndarray       # (9,) float64
    last_step: np.ndarray          # (9,) float64
    cal_edge_yaw: np.ndarray       # (9,) float64
    cal_edge_info: np.ndarray      # (9,) float64
    ori_obs: np.ndarray            # (9,) float64
    svf_obs: np.ndarray            # (9,) float64
    svf_ni: np.ndarray             # (9,) float64
    svf_tni: np.ndarray            # (9,) float64
    veto_clk: np.ndarray           # (9,) float64
    cached_rad: np.ndarray         # (9,) float64
    w: np.ndarray                  # (9,) float64
    y: np.ndarray                  # (9,) float64
    down_w7: np.ndarray            # (7,) float64
    down_y7: np.ndarray            # (7,) float64
    stand_st: np.ndarray           # (16,) float64
    b9: np.ndarray                 # (8, 9) bool_
    arm_ctrl_anchored: np.ndarray  # (2,) bool_
    bg_vectors: np.ndarray         # (6, 9) prior diagonal, process noise, sqrt noise, residual, RHS, solution
    bg_matrices: np.ndarray        # (7, 9, 9) input, prediction, symmetric input, process matrix, factor, forward solve, product
    scratch_sd: np.ndarray         # (9, 9) float64
    phys_q9: np.ndarray            # (9, 4) float64 [wxyz]
    raw_q9: np.ndarray             # (9, 4) float64 [wxyz]
    acc9: np.ndarray               # (9, 3) float64
    nat_pq: np.ndarray             # (3, 7) float64 [px,py,pz,qw,qx,qy,qz]
    f64: np.ndarray                # (25,) float64
    i64: np.ndarray                # (25,) int64
    u8: np.ndarray                 # (32,) uint8


def make_ahr_state(has_net: bool = False) -> AhrState:
    stand_st = np.zeros(16, dtype=np.float64)
    stand_st[0], stand_st[11] = 1.60, -1e9
    scratch_sd = np.zeros((AHR_SD_ROWS, 9), dtype=np.float64)
    scratch_sd[AHR_SD_QW, :] = 1.0
    scratch_sd[AHR_SD_UPY, :] = 1.0
    nat_pq = np.zeros((3, 7), dtype=np.float64)
    nat_pq[:, 3] = 1.0
    f64 = np.zeros(AHR_F64_LEN, dtype=np.float64)
    f64[AHR_F_LAST_HMD_YAW] = math.nan
    f64[AHR_F_LAST_CH_RAW_YAW] = math.nan
    f64[AHR_F_STAND_SEEN_CLK] = math.nan
    f64[AHR_F_ARM_TGT_TPUB_L] = math.nan
    f64[AHR_F_ARM_TGT_TPUB_R] = math.nan
    f64[AHR_F_ARM_TGT_VAR0_L] = math.nan
    f64[AHR_F_ARM_TGT_VAR0_R] = math.nan
    i64 = np.zeros(AHR_I64_LEN, dtype=np.int64)
    i64[AHR_I_LAST_BG_SEQ] = -1
    i64[AHR_I_RING5_FIRST_F] = -1
    i64[AHR_I_RING5_LAST_F] = -1
    u8 = np.zeros(AHR_U8_LEN, dtype=np.uint8)
    u8[AHR_U_ENABLED] = 1
    u8[AHR_U_SEATED_DRIFT_ENABLED] = 1
    u8[AHR_U_HAS_WAIST] = 1
    u8[AHR_U_HAS_LEFT_ARM] = 1
    u8[AHR_U_HAS_RIGHT_ARM] = 1
    u8[AHR_U_MOTION_SINCE_INFER] = 1
    u8[AHR_U_HAS_NET] = 1 if has_net else 0
    return AhrState(
        ring_q5=np.zeros((RING_5HZ_CAP, 36), dtype=np.float32),
        ring_v5=np.zeros((RING_5HZ_CAP, 21), dtype=np.float32),
        ring5_fidx=np.full(RING_5HZ_CAP, -1, dtype=np.int64),
        prev_5hz_q=np.zeros(36, dtype=np.float32),
        prev_5hz_hmd=np.zeros(3, dtype=np.float64),
        ring_af=np.zeros((RING_25HZ_CAP, 27), dtype=np.float64),
        ring_kf=np.zeros((RING_25HZ_CAP, 81), dtype=np.float64),
        ring_fwd=np.zeros((RING_25HZ_CAP, 4), dtype=np.float64),
        ring_ahf=np.zeros((RING_25HZ_CAP, 3), dtype=np.float64),
        ring_acom=np.zeros((RING_25HZ_CAP, 3), dtype=np.float64),
        ring_kcom=np.zeros((RING_25HZ_CAP, 9), dtype=np.float64),
        ring_ahcom=np.zeros((RING_25HZ_CAP, 3), dtype=np.float64),
        ring_up=np.zeros(RING_25HZ_CAP, dtype=np.bool_),
        ring_wh=np.zeros(RING_25HZ_CAP, dtype=np.float64),
        ring_com_ok=np.zeros(RING_25HZ_CAP, dtype=np.bool_),
        ring_sm=np.full(RING_25HZ_CAP, 0x3FF, dtype=np.int32),
        online_deg=np.zeros(9, dtype=np.float64),
        applied_deg=np.zeros(9, dtype=np.float64),
        applied_rad=np.zeros(9, dtype=np.float64),
        target_deg=np.zeros(9, dtype=np.float64),
        ctrl_target_deg=np.zeros(9, dtype=np.float64),
        comb_tgt_deg=np.zeros(9, dtype=np.float64),
        bg_delta=np.zeros(9, dtype=np.float64),
        bg_delta_tgt=np.zeros(9, dtype=np.float64),
        last_step=np.zeros(9, dtype=np.float64),
        cal_edge_yaw=np.zeros(9, dtype=np.float64),
        cal_edge_info=np.zeros(9, dtype=np.float64),
        ori_obs=np.zeros(9, dtype=np.float64),
        svf_obs=np.zeros(9, dtype=np.float64),
        svf_ni=np.zeros(9, dtype=np.float64),
        svf_tni=np.zeros(9, dtype=np.float64),
        veto_clk=np.full(9, -1e9, dtype=np.float64),
        cached_rad=np.zeros(9, dtype=np.float64),
        w=np.ones(9, dtype=np.float64),
        y=np.zeros(9, dtype=np.float64),
        down_w7=np.ones(7, dtype=np.float64),
        down_y7=np.zeros(7, dtype=np.float64),
        stand_st=stand_st,
        b9=np.zeros((AHR_B9_ROWS, 9), dtype=np.bool_),
        arm_ctrl_anchored=np.zeros(2, dtype=np.bool_),
        scratch_sd=scratch_sd,
        bg_vectors=np.empty((6, 9)),
        bg_matrices=np.empty((7, 9, 9)),
        phys_q9=np.zeros((9, 4), dtype=np.float64),
        raw_q9=np.zeros((9, 4), dtype=np.float64),
        acc9=np.zeros((9, 3), dtype=np.float64),
        nat_pq=nat_pq,
        f64=f64,
        i64=i64,
        u8=u8,
    )


class _EdgeDef(NamedTuple):
    index: int
    parent: int
    child: int
    name: str


ALL_EDGES: tuple[_EdgeDef, ...] = (
    _EdgeDef(0, 0, 1, "HIP->WAIST"),
    _EdgeDef(1, 1, 2, "WAIST->CHEST"),
    _EdgeDef(2, 0, 3, "HIP->L_TH"),
    _EdgeDef(3, 0, 4, "HIP->R_TH"),
    _EdgeDef(4, 3, 5, "L_TH->L_SH"),
    _EdgeDef(5, 4, 6, "R_TH->R_SH"),
    _EdgeDef(6, 2, 7, "CH->L_UA"),
    _EdgeDef(7, 2, 8, "CH->R_UA"),
    _EdgeDef(8, 0, 2, "HIP->CHEST"),
)
_E_PAR = np.array([e.parent for e in ALL_EDGES], dtype=np.int32)
_E_CHI = np.array([e.child for e in ALL_EDGES], dtype=np.int32)


def _z9() -> np.ndarray:
    return np.zeros(9, dtype=np.float64)


def _zb9() -> np.ndarray:
    return np.zeros(9, dtype=np.bool_)


@dataclass(slots=True)
class Svf4HeadingResult:
    cor_obs_deg: np.ndarray
    mask_obs: np.ndarray
    node_info: np.ndarray
    ch_info: float
    upright_frac: float
    mean_edge_r: float
    tst_ac_rms: float
    test_node_info: np.ndarray = field(default_factory=_z9)
    edge_ok: np.ndarray = field(default_factory=_zb9)
    d_net_rad: np.ndarray = field(default_factory=_z9)
    edge_cal_info: np.ndarray = field(default_factory=_z9)
    edge_tst_info: np.ndarray = field(default_factory=_z9)
    edge_r: np.ndarray = field(default_factory=_z9)
    cal_ch_info: float = 0.0
    graph_solved: bool = False
    ch_com_ok: bool = False
    ch_com_yaw_deg: float = 0.0
    ch_com_info: float = 0.0
    ch_com_r: float = 0.0


@dataclass(slots=True)
class FusedHeadingResult:
    fus_obs_deg: np.ndarray
    fus_safe_deg: np.ndarray
    mask_safe: np.ndarray
    svf_band_ok: bool


@dataclass(slots=True)
class HeadingSnapshot:
    enabled: bool
    active: bool
    state: str
    upright_frac: float
    svf_band_ok: bool
    buffer_fill_sec: float
    last_infer_ms: float
    max_applied_deg: float
    applied_yaw_deg: np.ndarray
    target_safe_deg: np.ndarray
    ori_obs_deg: np.ndarray
    svf_obs_deg: np.ndarray
    standing_hmd_y: float


@dataclass(slots=True)
class ControlTarget:
    target_safe_deg: np.ndarray
    post_sit_burst: np.ndarray


@dataclass(slots=True)
class CouplingState:
    svf_obs_deg: np.ndarray = field(default_factory=_z9)
    svf_node_info: np.ndarray = field(default_factory=_z9)
    svf_test_node_info: np.ndarray = field(default_factory=_z9)
    svf_band_ok: bool = False
    cal_locked: bool = False
    paused_posture: bool = False
    sideways_gaze: bool = False


LiveControl, LiveCoupling = ControlTarget, CouplingState


# -- Core @njit(nogil=True, cache=True) scalar, math & Woodbury kernels -----
@njit(nogil=True, cache=True)
def _wd(d: float) -> float:
    return (((d + 180.0) % 360.0) - 180.0) if math.isfinite(d) else 0.0


@njit(nogil=True, cache=True)
def _wr(r: float) -> float:
    return (((r + math.pi) % (2.0 * math.pi)) - math.pi) if math.isfinite(r) else 0.0


@njit(nogil=True, cache=True)
def _cl(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


@njit(nogil=True, cache=True)
def _f0(v: float) -> float:
    return v if math.isfinite(v) else 0.0


@njit(nogil=True, cache=True)
def _finq4(q0: float, q1: float, q2: float, q3: float) -> bool:
    n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
    return math.isfinite(q0 + q1 + q2 + q3 + n2) and n2 > 1e-12


@njit(nogil=True, cache=True)
def _finv3(v0: float, v1: float, v2: float) -> bool:
    return math.isfinite(v0 + v1 + v2)


@njit(nogil=True, cache=True)
def _eact(e: int, dw: bool, dl: bool, dr: bool) -> bool:
    return (not dw) if e <= 1 else (True if (e <= 5 or e == 8) else ((not dl) if e == 6 else ((not dr) if e == 7 else False)))


@njit(nogil=True, cache=True)
def _soft_ramp_deg(yaw: float) -> float:
    m = abs(yaw)
    if m <= 3.2:
        return 0.0
    rl = min(1.0, (m - 3.2) / 4.5)
    yl = (m - 2.4 * (1.0 - 0.5 * rl)) * rl
    th = _cl((m - 13.5) / 7.0, 0.0, 1.0)
    return (1.0 if yaw > 0.0 else -1.0) * (yl + th * th * (3.0 - 2.0 * th) * (m - yl))


@njit(nogil=True, cache=True)
def _soft_ramp_hc_deg(yaw: float) -> float:
    m = abs(yaw)
    t = _cl((m - 3.0) / 3.0, 0.0, 1.0)
    return 0.0 if m <= 3.0 else (1.0 if yaw > 0.0 else -1.0) * (m * t * t * (3.0 - 2.0 * t))


@njit(nogil=True, cache=True)
def _soft_ramp_blend(yaw: float, sc: float) -> float:
    r = _soft_ramp_deg(yaw)
    return r if sc <= 1e-6 else r + _cl(sc, 0.0, 1.0) * (_soft_ramp_hc_deg(yaw) - r)


@njit(nogil=True, cache=True)
def _ramp_or_hold(yaw: float, hold: float, az: bool, sc: float) -> float:
    r = _soft_ramp_blend(yaw, sc)
    return hold if (abs(r) < 0.35 and abs(hold) > 0.25 and not az) else r


@njit(nogil=True, cache=True)
def _is_upright(phy: float, ys: float, eh: float, rch: float, rhip: float, rlth: float, rrth: float, rlsh: float, rrsh: float, check_h: bool) -> bool:
    if rch < 0.78 or rhip < 0.78 or (check_h and ((not math.isfinite(phy + rch + rhip)) or phy < ys - 0.22 * eh)):
        return False
    return (min(rlth, rrth) >= 0.65 and max(rlsh, rrsh) >= 0.45) or (
        ((not check_h) or phy >= ys - 0.12 * eh)
        and ((rlth >= 0.80 and rlsh >= 0.65) or (rrth >= 0.80 and rrsh >= 0.65))
    )


@njit(nogil=True, cache=True)
def _is_applying_live_njit(ahr: AhrState) -> bool:
    return (ahr.u8[AHR_U_ENABLED] != 0) and (ahr.u8[AHR_U_PAUSED_CALIB] == 0) and (ahr.u8[AHR_U_HAS_NET] != 0)


@njit(nogil=True, cache=True)
def fnv1a64_ws_njit(ws_q: np.ndarray, ws_v: np.ndarray, eff_t: int) -> np.uint64:
    """Exact FNV-1a 64-bit hash over raw float32 bytes of ws_q[:eff_t*36] and ws_v[:eff_t*21]."""
    h = np.uint64(14695981039346656037)
    prime = np.uint64(1099511628211)
    if eff_t <= 0:
        return h
    bq = ws_q[: eff_t * 36].view(np.uint8)
    for i in range(bq.size):
        h = (h ^ np.uint64(bq[i])) * prime
    bv = ws_v[: eff_t * 21].view(np.uint8)
    for i in range(bv.size):
        h = (h ^ np.uint64(bv[i])) * prime
    return h


@njit(nogil=True, cache=True)
def woodbury_info_predict_9x9(l_post81: np.ndarray, q_diag9: np.ndarray, out_l_pred81: np.ndarray) -> None:
    _woodbury_predict(l_post81, q_diag9, out_l_pred81, np.empty(9), np.empty((5, 9, 9)))


@njit(nogil=True, cache=True)
def _woodbury_predict(l_post81, q_diag9, out_l_pred81, d, work):
    lm0 = l_post81[:81].reshape((9, 9))
    nonzero = False
    for i in range(81):
        if not abs(l_post81[i]) < 1e-12:
            nonzero = True
            break
    if not nonzero:
        out_l_pred81[:81] = 0.0
        return
    ls, mm, lm, ym, product = work[0], work[1], work[2], work[3], work[4]
    for i in range(9):
        d[i] = math.sqrt(np.maximum(0.0, q_diag9[i]))
    for i in range(9):
        for j in range(9):
            ls[i, j] = 0.5 * (lm0[i, j] + lm0[j, i])
            ym[i, j] = d[i] * ls[i, j]
            mm[i, j] = (1.0 if i == j else 0.0) + ym[i, j] * d[j]
    for i in range(9):
        lm[i, i] = math.sqrt(max(1e-12, mm[i, i] - np.dot(lm[i, :i], lm[i, :i])))
        inv = 1.0 / lm[i, i]
        for j in range(i + 1, 9):
            lm[j, i] = ((0.5 * (mm[j, i] + mm[i, j])) - np.dot(lm[j, :i], lm[i, :i])) * inv
    for col in range(9):
        for i in range(9):
            s = ym[i, col]
            for k in range(i):
                s -= lm[i, k] * ym[k, col]
            ym[i, col] = s / lm[i, i]
    np.dot(ym.T, ym, product)
    for i in range(9):
        for j in range(9):
            out_l_pred81[9 * i + j] = 0.5 * ((ls[i, j] - product[i, j]) + (ls[j, i] - product[j, i]))


# -- SVF4 Factor Graph & Unified Cauchy-IRLS Fusion @njit kernels -----------
@njit(nogil=True, cache=True)
def solve_svf4_factor_graph_njit(
    d_tst, inf_tst, r_tst, ne: int, d_ch_tst: float, inf_ch_tst: float,
    cal_locked: bool, cal_el, cal_ey, cal_ei, cal_ch_locked: bool, cal_ch_yaw: float, cal_ch_info: float,
    up_f: float, tst_ac: float, dw: bool, dl: bool, dr: bool,
    d_com: float, inf_com: float, r_com: float, com_ok: bool,
    in_cal_window: bool = False,
):
    d_net, iharm, wb = np.zeros(ne), np.zeros(ne), np.zeros(ne)
    edge_ok = np.zeros(ne, dtype=np.bool_)
    ecal_cp, etst_cp, er_cp = np.zeros(9), np.zeros(9), np.zeros(9)
    ncy, nci, ncl = cal_ey.size, cal_ei.size, cal_el.size
    drop = np.array([False, dw, False, False, False, False, False, dl, dr], dtype=np.bool_)
    for e in range(ne):
        dt, it, rt = d_tst[e], inf_tst[e], r_tst[e]
        cy = cal_ey[e] if e < ncy else 0.0
        ci = cal_ei[e] if e < nci else 0.0
        if e < 9:
            etst_cp[e], er_cp[e], ecal_cp[e] = _f0(it), _f0(rt), (_f0(ci) if e < nci else 0.0)
        is_arm_edge = (e == 6) or (e == 7)
        has_locked_cal_e = (e < ncl) and cal_el[e] and math.isfinite(cy + ci) and (ci >= MIN_EDGE_INFO)
        cal_ok_e = (not cal_locked) or has_locked_cal_e or ((not is_arm_edge) and (not in_cal_window))
        if _eact(e, dw, dl, dr) and math.isfinite(dt + it + rt) and it >= MIN_EDGE_INFO and cal_ok_e:
            use_cal_e = cal_locked and has_locked_cal_e
            eff_cal_yaw_e = cy if use_cal_e else 0.0
            d_net[e] = _wr(dt - eff_cal_yaw_e)
            edge_ok[e] = True
            ic = ci if use_cal_e else it
            iharm[e] = 2.0 * it * ic / max(1.0, it + ic)
            qr = max(0.10, (_cl(rt, 0.5, 0.999) - 0.50) / 0.50)
            wb[e] = _cl(iharm[e] / 500.0, 0.10, 3.0) * qr * qr
    ed_ch = _f0(d_ch_tst)
    ei_ch = inf_ch_tst if math.isfinite(d_ch_tst + inf_ch_tst) else 0.0
    cfin = math.isfinite(d_com + inf_com + r_com)
    cdeg = _wd(d_com * RAD_TO_DEG) if cfin else 0.0
    if com_ok and cfin and inf_com >= 80.0 and r_com >= 0.92:
        wl = inf_com * 2.0
        if ei_ch >= 90.0:
            dd = _wd((d_com - ed_ch) * RAD_TO_DEG)
            if abs(dd) <= 10.0:
                ed_ch = _wr(ed_ch + (wl / (ei_ch + wl)) * (dd * DEG_TO_RAD))
                ei_ch = ei_ch + wl
        elif r_com >= 0.95 and inf_com >= 120.0:
            ed_ch, ei_ch = d_com, wl
    ccfin = math.isfinite(cal_ch_yaw + cal_ch_info)
    ch_ok = (cal_ch_locked and ccfin and ei_ch >= 90.0 and cal_ch_info >= 90.0) if cal_locked else (ei_ch >= 90.0)
    rr, ni, tni = np.zeros(9), np.zeros(9), np.zeros(9)
    rok = np.zeros(9, dtype=np.bool_)
    if ch_ok:
        bb, vis, ne9 = np.zeros(9), np.zeros(9, dtype=np.bool_), min(ne, 9)
        rok[2], rr[2], bb[2] = True, (_wr(ed_ch - cal_ch_yaw) if cal_locked else _wr(ed_ch)), ei_ch
        for _ in range(9):
            bu, bv = -1, 0.0
            for k in range(9):
                if (not vis[k]) and (not drop[k]) and bb[k] > bv:
                    bv, bu = bb[k], k
            if bu < 0:
                break
            vis[bu] = True
            for e in range(ne9):
                p, c = _E_PAR[e], _E_CHI[e]
                if edge_ok[e] and (not drop[p]) and (not drop[c]):
                    cb = min(bv, iharm[e])
                    if bu == p and (not vis[c]) and cb > bb[c]:
                        bb[c], rr[c], rok[c] = cb, _wr(rr[p] + d_net[e]), True
                    elif bu == c and (not vis[p]) and cb > bb[p]:
                        bb[p], rr[p], rok[p] = cb, _wr(rr[c] - d_net[e]), True
        hm, lm, rhs, dx = np.zeros(81), np.zeros(81), np.zeros(9), np.zeros(9)
        dc, isf = 6.0 * DEG_TO_RAD, rok & (~drop)
        isf[2] = False
        for _ in range(8):
            hm[:] = 0.0
            rhs[:] = 0.0
            for k in range(9):
                hm[k * 9 + k] = 0.0 if isf[k] else 1.0
            for e in range(ne9):
                p, c = _E_PAR[e], _E_CHI[e]
                if edge_ok[e] and rok[p] and rok[c] and (not drop[p]) and (not drop[c]):
                    res = _wr(rr[c] - rr[p] - d_net[e])
                    w = wb[e] / (1.0 + (res / dc) ** 2)
                    if isf[c]:
                        rhs[c] -= w * res
                        hm[c * 9 + c] += w
                    if isf[p]:
                        rhs[p] += w * res
                        hm[p * 9 + p] += w
                    if isf[p] and isf[c]:
                        hm[p * 9 + c] -= w
                        hm[c * 9 + p] -= w
            if not solve_spd_cholesky(9, hm, rhs, dx, lm, 1e-9):
                break
            ms = 0.0
            for k in range(9):
                if isf[k]:
                    d = _cl(dx[k], -0.35, 0.35)
                    rr[k] = _wr(rr[k] + d)
                    ms = max(ms, abs(d))
            if ms < 1e-7:
                break
        ni[2] = tni[2] = ei_ch
        hdir = 8 < ne and edge_ok[8]
        if dw and rok[0] and hdir:
            ni[0] = tni[0] = ni[1] = tni[1] = inf_tst[8]
            rok[1], rr[1] = True, rr[0]
        elif not dw:
            th = min(inf_tst[0], inf_tst[1]) if (ne >= 2 and edge_ok[0] and edge_ok[1]) else 0.0
            dh = inf_tst[8] if hdir else 0.0
            if rok[0]:
                ni[0] = tni[0] = (max(dh, th) + 0.5 * min(dh, th)) if (dh > 0.0 and th > 0.0) else max(dh, th)
            if rok[1]:
                ni[1] = tni[1] = (
                    inf_tst[1]
                    if (ne > 1 and edge_ok[1] and inf_tst[1] > 0.0)
                    else (min(inf_tst[0], inf_tst[8]) if (ne > 0 and edge_ok[0] and hdir) else 0.0)
                )
        for ak, ea in ((7, 6), (8, 7)):
            if (not drop[ak]) and rok[ak] and ne > ea and edge_ok[ea]:
                ni[ak] = tni[ak] = min(inf_tst[ea], ni[2])
        for tk, sk, et, es in ((3, 5, 2, 4), (4, 6, 3, 5)):
            if rok[0] and rok[tk] and ne > et and edge_ok[et]:
                ni[tk] = tni[tk] = inf_tst[et]
                if rok[sk] and ne > es and edge_ok[es]:
                    ni[sk] = tni[sk] = inf_tst[es]
    cor, mr, ac = np.zeros(9), 0.0, 0
    for k in range(9):
        if rok[k] and math.isfinite(rr[k]):
            cor[k] = _wd(rr[k] * RAD_TO_DEG)
        else:
            rok[k] = False
    for e in range(ne):
        if (dw if e == 8 else _eact(e, dw, dl, dr)) and math.isfinite(r_tst[e]):
            mr += r_tst[e]
            ac += 1
    cok_out = com_ok and cfin
    return (
        cor, rok, ni,
        ei_ch if (rok[0] and math.isfinite(ei_ch)) else 0.0,
        _f0(up_f),
        _f0(mr / ac if ac > 0 else 0.0),
        _f0(tst_ac),
        tni, edge_ok, d_net, ecal_cp, etst_cp, er_cp,
        (_f0(cal_ch_info) if ccfin else 0.0) if cal_locked else ei_ch,
        cok_out,
        cdeg if cok_out else 0.0,
        inf_com if cfin else 0.0,
        r_com if cfin else 0.0,
    )


@njit(nogil=True, cache=True)
def _compute_ori_fallback_safe(
    k: int,
    hold_yaw: float,
    room_uncorr: bool,
    quiet_standing: bool,
    vetoed_k: bool,
    direct_svf_oppose: bool,
    chest_zf_oppose: bool,
    sideways_gaze_active: bool,
    svf_strong_corroborated: bool,
    svf_room_med: float,
    ori_yaw_k: float,
    ori_zero_firm_k: float,
    ori_zero_firm_mask_k: bool,
    ori_median_zero_firm_deg: float,
    ori_finite_k: bool,
    svf_valid_k: bool,
    svf_band_ok: bool,
    node_edge_info_k: float,
    svf_yaw_k: float,
) -> float:
    if k >= 7:
        return hold_yaw
    # Leg slots (3..6) lack an external world anchor and carry large natural
    # stance/crouch/leg-crossing yaw DOF; hold when acceleration observability
    # (!sev[k]) is absent rather than letting uncorroborated TinyOri drag legs.
    if 3 <= k <= 6:
        return hold_yaw
    if room_uncorr:
        if quiet_standing or vetoed_k or direct_svf_oppose or (k == 2 and sideways_gaze_active):
            return hold_yaw
        base_room = svf_room_med if svf_strong_corroborated else 0.0
        if k == 2 and abs(base_room) < 1e-9:
            return hold_yaw
        rel_only = _wd(ori_zero_firm_k - ori_median_zero_firm_deg)
        raw_cand = _wd(base_room + rel_only) if abs(rel_only) > 0.25 else base_room
        if base_room == 0.0:
            if ori_zero_firm_mask_k and ori_finite_k and (raw_cand * ori_zero_firm_k > 0.0) and (raw_cand * ori_yaw_k > 0.0):
                cap_mag = min(abs(ori_zero_firm_k), abs(ori_yaw_k))
                if abs(raw_cand) > cap_mag:
                    sgn_rc = 1.0 if raw_cand > 0.0 else (-1.0 if raw_cand < 0.0 else 0.0)
                    cand = sgn_rc * cap_mag
                else:
                    cand = raw_cand
            else:
                cand = 0.0
        else:
            cand = raw_cand
        chest_cand_oppose = (
            (k == 2)
            and svf_valid_k
            and svf_band_ok
            and (node_edge_info_k >= 60.0)
            and (abs(_wd(svf_yaw_k - cand)) > 8.0)
        )
        accept_cand = (
            (not chest_cand_oppose)
            and (abs(cand) > 0.25)
            and ((abs(rel_only) > 0.25) or (abs(base_room) >= 3.2))
            and (not ((base_room == 0.0) and (abs(cand) <= 2.5)))
        )
        anti_unwind = (abs(hold_yaw) > 0.25) and ((cand * hold_yaw <= 0.0) or (abs(cand) < abs(hold_yaw)))
        return cand if (accept_cand and (not anti_unwind)) else hold_yaw
    if ori_zero_firm_mask_k and (not vetoed_k) and (not direct_svf_oppose) and (not chest_zf_oppose):
        cand_zf = ori_zero_firm_k
        zf_unwind = (abs(hold_yaw) > 0.25) and ((cand_zf * hold_yaw <= 0.0) or (abs(cand_zf) < abs(hold_yaw)))
        if not zf_unwind:
            return cand_zf
        ori_same_sign = ori_finite_k and (ori_yaw_k * hold_yaw > 0.0)
        ori_supports_hold = ori_same_sign and (abs(ori_yaw_k) >= abs(hold_yaw) - 3.0)
        svf_supports_hold = (
            svf_band_ok
            and svf_valid_k
            and (node_edge_info_k >= 60.0)
            and (svf_yaw_k * hold_yaw > 0.0)
            and (abs(svf_yaw_k) >= abs(hold_yaw) - 3.0)
        )
        if ori_supports_hold or svf_supports_hold:
            return hold_yaw
        if ori_same_sign and (abs(cand_zf) < abs(ori_yaw_k) - 1.5):
            sgn_h = 1.0 if hold_yaw > 0.0 else (-1.0 if hold_yaw < 0.0 else 0.0)
            return sgn_h * min(abs(hold_yaw), abs(ori_yaw_k))
        return cand_zf
    return hold_yaw


@njit(nogil=True, cache=True)
def fuse_unified_factor_graph_njit(
    svf_cor, svf_mask, svf_ni, svf_tni,
    svf_ch_info: float, svf_cal_ch_info: float, svf_mean_r: float, svf_graph_solved: bool,
    svf_eok, svf_dnet, svf_ecal, svf_etst, svf_er, svf_cok: bool, svf_cr: float,
    ori_obs, ori_zf, ori_mzf, ori_rsig, ori_rooms: float, ori_act,
    up_f: float, cal_ac: float, tst_ac: float, cal_locked: bool, rec_veto,
    t_up: float, eopp, dw: bool, dl: bool, dr: bool, app_yaw, gaze: bool, green: bool,
):
    fo, fs, ms = np.zeros(9), np.zeros(9), np.zeros(9, dtype=np.bool_)
    if (not math.isfinite(up_f + tst_ac + cal_ac)) or up_f < UPRIGHT_FRAC_MIN:
        for k in range(9):
            fs[k] = 0.0 if ((dl and k == 7) or (dr and k == 8)) else _f0(app_yaw[0] if (dw and k == 1) else app_yaw[k])
            ms[k] = abs(fs[k]) > 0.25
        return fo, fs, ms, False
    drop = np.array([False, dw, False, False, False, False, False, dl, dr], dtype=np.bool_)
    sy, sn, stn, oy, ozf = np.zeros(9), np.zeros(9), np.zeros(9), np.zeros(9), np.zeros(9)
    osig, nei, nti, ad = np.empty(9), np.zeros(9), np.zeros(9), np.zeros(9)
    sv, ozm, ofin = np.zeros(9, dtype=np.bool_), np.zeros(9, dtype=np.bool_), np.zeros(9, dtype=np.bool_)
    sact, sev, ss = np.zeros(9, dtype=np.bool_), np.zeros(9, dtype=np.bool_), np.zeros(9, dtype=np.bool_)
    rs_s = ori_rooms if (math.isfinite(ori_rooms) and ori_rooms > 0.0) else 120.0
    mr_s, chi_s, cchi_s, cr_s = _f0(svf_mean_r), _f0(svf_ch_info), _f0(svf_cal_ch_info), _f0(svf_cr)
    osig[0] = rs_s
    band = (0.20 <= cal_ac <= 1.25) and (0.20 <= tst_ac <= 1.25) and (mr_s >= 0.85)
    asvf, aori, nsvf, nori = np.zeros(9), np.zeros(9), 0, 0
    for k in range(9):
        sy[k], sn[k], stn[k] = _f0(svf_cor[k]), _f0(svf_ni[k]), _f0(svf_tni[k])
        sv[k] = svf_mask[k] and math.isfinite(svf_cor[k] + svf_ni[k])
        ofin[k] = math.isfinite(ori_obs[k])
        oy[k] = ori_obs[k] if ofin[k] else 0.0
        ozf[k] = _f0(ori_zf[k])
        ozm[k] = ori_mzf[k] and ofin[k] and math.isfinite(ori_zf[k])
        if k > 0:
            osig[k] = ori_rsig[k - 1] if (math.isfinite(ori_rsig[k - 1]) and ori_rsig[k - 1] > 0.0) else 120.0
        nei[k] = max(sn[k], chi_s) if k == 2 else sn[k]
        nti[k] = max(stn[k], chi_s) if k == 2 else stn[k]
        sev[k] = sv[k] and band and nei[k] >= MIN_EDGE_INFO and (k != 0 or chi_s >= 90.0)
        ad[k] = abs(_wd(sy[k] - oy[k]))
        ss[k] = (sy[k] * oy[k]) > 0.0
        sact[k] = (not drop[k]) and ori_act[k]
        if sact[k]:
            aori[nori] = ozf[k]
            nori += 1
            if sv[k] and band and nei[k] >= MIN_EDGE_INFO and 0.50 * _cl((nei[k] - MIN_EDGE_INFO) / 500.0, 0.0, 1.0) >= 0.18:
                asvf[nsvf] = sy[k]
                nsvf += 1
    hsr = (nsvf >= 2) or (sv[2] and band and nei[2] >= 90.0)
    srm = float(np.median(asvf[:nsvf])) if nsvf > 0 else sy[2]
    omz = float(np.median(aori[:nori])) if nori > 0 else 0.0
    qs = (not band) and tst_ac < 0.20
    ssc = band and nsvf >= 2 and abs(srm) >= 12.0 and (srm * ozf[0] > 0.0)
    runc = (not band) or (not hsr) or abs(_wd(ozf[0] - srm)) > 8.0
    if not svf_graph_solved:
        for k in range(9):
            if drop[k]:
                continue
            hold, sevk = _f0(app_yaw[k]), sev[k]
            sw = 0.80 * _cl(((nei[k] * 1.45 if (k == 0 or k == 2) else nei[k]) - MIN_EDGE_INFO) / 450.0, 0.0, 1.0) if sevk else 0.0
            bl = sy[k] if (sevk and abs(sy[k]) >= 18.0 and osig[k] > 14.0) else _wd(oy[k] + sw * _wd(sy[k] - oy[k]))
            fo[k] = sy[k] if (sevk and sw >= 0.18 and ad[k] > 8.0 and ss[k] and abs(oy[k]) > abs(sy[k])) else bl
            dopp = (sevk and ad[k] > 8.0) or (k == 2 and sv[k] and band and nei[k] >= 60.0 and ad[k] > 8.0) or eopp[k]
            if sevk and sw >= 0.18:
                if (ad[k] <= 8.0 and (ozm[k] or abs(sy[k]) >= 3.2)) or (ss[k] and min(abs(sy[k]), abs(oy[k])) >= 4.0):
                    r = _soft_ramp_deg(fo[k])
                    fs[k] = hold if (abs(r) < 1e-6 and abs(hold) > 0.25 and not (abs(sy[k]) <= 2.5 and abs(oy[k]) <= 2.5)) else r
                elif (abs(sy[k]) >= 18.0 and (osig[k] > 12.0 or abs(oy[k]) > 12.0)) or (cal_locked and t_up <= 60.0 and nti[k] >= 340.0 and abs(sy[k]) >= 15.0):
                    fs[k] = sy[k]
                elif ozm[k] and (sy[k] * ozf[k] > 0.0) and abs(sy[k]) >= 3.2:
                    rmp = _soft_ramp_deg(sy[k] if abs(ozf[k]) > abs(sy[k]) else ozf[k])
                    fs[k] = hold if (abs(rmp) < 1e-6 and abs(hold) > 0.25) else rmp
                else:
                    fs[k] = hold
            else:
                ch_zf_opp = (k == 2) and sv[k] and band and (nei[k] >= 60.0) and (abs(_wd(sy[k] - ozf[k])) > 8.0)
                fs[k] = _compute_ori_fallback_safe(
                    k, hold, runc, qs, rec_veto[k], dopp, ch_zf_opp, gaze, ssc, srm,
                    oy[k], ozf[k], ozm[k], omz, ofin[k], sv[k], band, nei[k], sy[k],
                )
    else:
        neok, necal, ner = svf_eok.size, svf_ecal.size, svf_er.size
        e8ok, e0ok, e1ok = (8 < neok and svf_eok[8]), (0 < neok and svf_eok[0]), (1 < neok and svf_eok[1])
        c8 = _f0(svf_ecal[8]) if 8 < necal else 0.0
        c0 = _f0(svf_ecal[0]) if 0 < necal else 0.0
        c1 = _f0(svf_ecal[1]) if 1 < necal else 0.0
        r8 = _f0(svf_er[8]) if 8 < ner else 0.0
        r0 = _f0(svf_er[0]) if 0 < ner else 0.0
        r1 = _f0(svf_er[1]) if 1 < ner else 0.0
        sc, orw, ort, zpw = np.zeros(9), np.zeros(9), np.zeros(9), np.full(9, 1e-4)
        rse, nors = max(rs_s, 2.5), 0
        ss4, oag, psr = np.zeros(9, dtype=np.bool_), np.zeros(9, dtype=np.bool_), np.zeros(9, dtype=np.bool_)
        for k in range(9):
            if k <= 6 and sev[k] and cal_locked:
                teff = min(nti[k], chi_s) if k == 0 else nti[k]
                if k == 2:
                    ci, rd = chi_s, (r8 if e8ok else mr_s)
                    rn = max(rd, cr_s) if (svf_cok and cr_s >= 0.92) else rd
                elif k == 0:
                    ci = max(c8 if e8ok else 0.0, min(c0, c1) if (e0ok and e1ok) else 0.0)
                    rn = max(r8 if e8ok else 0.0, min(r0, r1) if (e0ok and e1ok) else 0.0)
                elif k == 1:
                    ci = c1 if e1ok else (min(c0, c8) if (e0ok and e8ok) else 0.0)
                    rn = r1 if e1ok else (min(r0, r8) if (e0ok and e8ok) else 0.0)
                else:
                    ci = _f0(svf_ecal[k - 1]) if k - 1 < necal else 0.0
                    rn = _f0(svf_er[k - 1]) if k - 1 < ner else 0.0
                hi = teff if k == 2 else (2.0 * teff * ci / max(1.0, teff + ci) if ci > 0.0 else 0.0)
                sc[k] = _cl((hi - 190.0) / 140.0, 0.0, 1.0) * _cl((tst_ac - 0.23) / 0.14, 0.0, 1.0) * _cl((rn - 0.85) / 0.05, 0.0, 1.0)
            ss4[k] = ss[k] and min(abs(sy[k]), abs(oy[k])) >= 4.0
            oag[k] = ofin[k] and ((ad[k] <= 8.0 and (ozm[k] or abs(sy[k]) >= 3.2)) or (ss[k] and min(abs(sy[k]), abs(oy[k])) >= 4.0))
            psr[k] = (not oag[k]) and cal_locked and sev[k] and t_up <= 60.0 and nti[k] >= 340.0 and abs(sy[k]) >= 15.0
            if not sact[k]:
                zpw[k] = 1.0
                continue
            if sev[k]:
                tz = oag[k] and abs(oy[k]) < abs(sy[k]) and ((not green) or gaze or sc[k] < 0.50)
                if ofin[k] and not ((rec_veto[k] or eopp[k]) and not tz) and (not psr[k]) and not (abs(sy[k]) >= 18.0 and osig[k] > 14.0) and (
                    oag[k] or (ss[k] and min(abs(sy[k]), abs(oy[k])) >= 3.0 and abs(oy[k]) <= abs(sy[k]) + 2.0)
                ):
                    se = max(osig[k], 2.5)
                    ef = _cl((8.0 - ad[k]) / 2.0, 0.0, 1.0) if ((not ss4[k]) and ad[k] > 6.0) else 1.0
                    orw[k] = _cl((7.5 if k >= 7 else 5.5) / (se * se), 0.10, 0.95) * ef / (1.0 + (0.15 if (k >= 7 and ss4[k]) else 0.50) * (ad[k] / 8.0) ** 2)
                    ort[k] = oy[k]
                    nors += 1
            elif (not qs) and (not rec_veto[k]) and (not eopp[k]):
                if k >= 7:
                    zpw[k] = 1.0
                elif (not runc) and ozm[k]:
                    se = max(osig[k], 2.5)
                    orw[k], ort[k] = _cl(4.5 / (se * se), 0.15, 0.70), ozf[k]
                elif ssc:
                    orw[k], ort[k] = 0.70, srm
                elif (not band) and tst_ac > 1.25 and ozm[k]:
                    orw[k], ort[k] = 1.0, ozf[k]
                elif not (k == 2 and band and sv[k] and sn[k] >= 90.0 and oag[k]):
                    zpw[k] = 0.80
            else:
                zpw[k] = 1.0
        ch_act, ne = band and sv[2] and sn[2] >= 90.0, min(neok, 9)
        sew, sed = np.zeros(ne), np.zeros(ne)
        ch_w = _cl(((2.0 * sn[2] * cchi_s / max(1.0, sn[2] + cchi_s)) if (cal_locked and cchi_s > 0.0) else sn[2]) / 240.0, 0.35, 3.0) if ch_act else 0.0
        if band:
            nd, net = svf_dnet.size, svf_etst.size
            for e in range(ne):
                if svf_eok[e] and _eact(e, dw, dl, dr) and e < nd and math.isfinite(svf_dnet[e]):
                    tie = svf_etst[e] if (e < net and math.isfinite(svf_etst[e]) and svf_etst[e] > 0.0) else 500.0
                    cie = svf_ecal[e] if (e < necal and math.isfinite(svf_ecal[e]) and svf_ecal[e] > 0.0) else tie
                    ih = (2.0 * tie * cie / max(1.0, tie + cie)) if cal_locked else tie
                    qr = _cl((_cl(svf_er[e] if (e < ner and math.isfinite(svf_er[e]) and svf_er[e] > 0.0) else 0.90, 0.5, 0.999) - 0.50) / 0.45, 0.35, 1.0)
                    sew[e] = (_cl(ih / 620.0, 0.20, 0.90) if 6 <= e <= 7 else _cl(ih / 220.0, 0.45, 3.2 if (e == 4 or e == 5) else 3.8)) * qr
                    sed[e] = _wd(svf_dnet[e] * RAD_TO_DEG)
        if nors > 0:
            m7 = sev[:7] & (orw[:7] > 0.0)
            stl, mtl = np.sum(np.where(m7, orw[:7], 0.0)), _cl(3.6 / (rse * rse), 0.10, 0.55)
            if stl > mtl and stl > 1e-9:
                orw[:7] = np.where(m7, orw[:7] * (mtl / stl), orw[:7])
            if ch_act and sev[2] and orw[2] > 0.0 and oag[2]:
                orw[2] = max(orw[2], _cl(0.19 * ch_w * (1.0 - (0.70 * sc[2] if (green and not gaze and ad[2] < 30.0) else 0.60 * sc[2] * _cl((abs(sy[2]) - 14.5) / 6.0, 0.0, 1.0))), 0.0, 0.55))
            marm = 0.5 * _cl(max(1.10, 7.0 / (rse * rse)), 1.10, 1.80)
            for k in (7, 8):
                if sev[k] and orw[k] > 0.0:
                    wea = sew[k - 1] if (k - 1) < ne else 0.0
                    sfr = 0.80 * _cl((nei[k] - MIN_EDGE_INFO) / 450.0, 0.0, 1.0)
                    if ss4[k] and wea > 0.0 and sfr > 1e-3:
                        orw[k] = max(orw[k], _cl(wea * _cl((1.0 - sfr) / sfr, 0.25, 1.25), 0.15, 1.15))
                    orw[k] = min(orw[k], marm)
            for k in range(7):
                if sev[k] and sc[k] > 0.0 and orw[k] > 0.0:
                    orw[k] *= (1.0 - 0.75 * sc[k]) if (green and k <= 4 and not gaze and ad[k] < 30.0) else (1.0 - 0.65 * sc[k] * _cl((abs(sy[k]) - 14.5) / 6.0, 0.0, 1.0))
        orlw, orlt, srw = np.zeros(9), np.zeros(9), 0.0
        if not qs:
            for j in range(1, 9):
                if (not sact[j]) or rec_veto[j] or rec_veto[0] or eopp[j] or psr[j] or psr[0] or (not ofin[j]) or (not ofin[0]):
                    continue
                if j >= 7 and (not sev[j]):
                    continue
                ro, sr = _wd(oy[j] - oy[0]), max(osig[j], 2.5)
                if band:
                    rd = abs(_wd(ro - _wd(sy[j] - sy[0])))
                    if sv[j] and sv[0] and nei[j] >= MIN_EDGE_INFO and rd <= 8.0 and (ozm[j] or abs(sy[j]) >= 3.2):
                        wr = _cl(2.0 / (sr * sr), 0.03, 0.25) / (1.0 + 0.5 * (rd / 8.0) ** 2)
                        orlw[j], orlt[j], srw = wr, ro, srw + wr
                elif tst_ac > 1.25 and (ozm[j] or ozm[0]):
                    orlw[j], orlt[j] = _cl(3.5 / (sr * sr), 0.06, 0.55), _wd(ozf[j] - ozf[0])
            if band and srw > 1e-9:
                mtr = _cl(3.0 / (rse * rse), 0.08, 0.45)
                orlw[1:] *= (mtr / srw) if srw > mtr else 1.0
                for j in range(1, 7):
                    if orlw[j] > 0.0:
                        orlw[j] *= (1.0 - 0.70 * min(sc[j], sc[0])) if (green and j <= 4 and not gaze and ad[j] < 30.0 and ad[0] < 30.0) else (1.0 - 0.65 * min(sc[j], sc[0]) * _cl((max(abs(sy[j]), abs(sy[0])) - 14.5) / 6.0, 0.0, 1.0))
        th = np.array([(sy[k] if (band and svf_mask[k]) else (ort[k] if orw[k] > 0.0 else 0.0)) if sact[k] else 0.0 for k in range(9)])
        hm, lm, rhs, dx = np.zeros(81), np.zeros(81), np.zeros(9), np.zeros(9)
        for _ in range(6):
            hm[:] = 0.0
            rhs[:] = 0.0
            for k in range(9):
                if not sact[k]:
                    hm[k * 9 + k] = 1.0
                else:
                    hm[k * 9 + k] += zpw[k]
                    rhs[k] -= zpw[k] * _wd(th[k])
                    if orw[k] > 0.0:
                        r = _wd(th[k] - ort[k])
                        w = orw[k] / (1.0 + (r / (16.0 if ((k == 2 or k >= 7) and oag[k]) else 8.0)) ** 2)
                        hm[k * 9 + k] += w
                        rhs[k] -= w * r
            if ch_act:
                r = _wd(th[2] - sy[2])
                w = ch_w / (1.0 + (r / 8.0) ** 2)
                hm[20] += w
                rhs[2] -= w * r
            for e in range(ne):
                p, c = _E_PAR[e], _E_CHI[e]
                if sew[e] > 0.0 and sact[p] and sact[c] and sv[p] and sv[c]:
                    r = _wd(th[c] - th[p] - sed[e])
                    w = sew[e] / (1.0 + (r / 6.0) ** 2)
                    hm[c * 9 + c] += w
                    hm[p * 9 + p] += w
                    hm[p * 9 + c] -= w
                    hm[c * 9 + p] -= w
                    rhs[c] -= w * r
                    rhs[p] += w * r
            for j in range(1, 9):
                if orlw[j] > 0.0 and sact[j] and sact[0]:
                    r = _wd(th[j] - th[0] - orlt[j])
                    w = orlw[j] / (1.0 + (r / 6.0) ** 2)
                    hm[j * 9 + j] += w
                    hm[0] += w
                    hm[j] -= w
                    hm[j * 9] -= w
                    rhs[j] -= w * r
                    rhs[0] += w * r
            if not solve_spd_cholesky(9, hm, rhs, dx, lm, 1e-9):
                break
            mst = 0.0
            for k in range(9):
                if sact[k]:
                    d = _cl(dx[k], -20.0, 20.0)
                    th[k] = _wd(th[k] + d)
                    mst = max(mst, abs(d))
            if mst < 1e-4:
                break
        if dw:
            th[1] = th[0]
        fo[:] = th
        for k in range(9):
            if drop[k]:
                continue
            hold = _f0(app_yaw[k])
            ch60 = k == 2 and sv[k] and band and nei[k] >= 60.0
            dopp = (sev[k] and ad[k] > 8.0) or (ch60 and ad[k] > 8.0) or eopp[k]
            ch_zf_opp = ch60 and (abs(_wd(sy[k] - ozf[k])) > 8.0)
            ofb = _compute_ori_fallback_safe(
                k, hold, runc, qs, rec_veto[k], dopp, ch_zf_opp, gaze, ssc, srm,
                oy[k], ozf[k], ozm[k], omz, ofin[k], sv[k], band, nei[k], sy[k],
            )
            if not sev[k]:
                fs[k] = ofb
                continue
            bsc = _cl(((nei[k] * 1.45 if (k == 0 or k == 2) else nei[k]) - MIN_EDGE_INFO) / 101.25, 0.0, 1.0)
            sconf = bsc if k <= 6 else bsc * bsc * bsc
            sk = sc[k]
            cand = sy[k] if (ad[k] > 8.0 and ss[k] and abs(fo[k]) > abs(sy[k])) else fo[k]
            ptz = abs(hold) > 3.0 and (abs(cand) < abs(hold) or cand * hold <= 0.0)
            sok = green or k == 2
            rc = _cl((sk - 0.45) / 0.55, 0.0, 1.0) if (sok and k <= 4 and (not gaze) and (not ptz) and sk >= 0.45 and nti[k] >= 600.0) else 0.0
            scz = sk >= 0.35 and (abs(sy[k]) <= 2.5 or (hold * sy[k] <= 0.0 and abs(sy[k]) <= 3.2))
            onz = abs(oy[k]) <= 2.5 and ((not ozm[k]) or abs(ozf[k]) <= 2.5)
            ows = ss[k] and abs(oy[k]) <= abs(sy[k]) + 2.0 and ((not ozm[k]) or sy[k] * ozf[k] > 0.0 or abs(ozf[k]) <= 2.5)
            if oag[k] or (k <= 6 and sk >= 0.50 and nti[k] >= 1500.0 and t_up > 60.0 and abs(sy[k]) >= 10.0 and onz) or (k == 2 and (not gaze) and (not ptz) and sk >= 0.60 and nti[k] >= 650.0 and t_up > 60.0 and abs(sy[k]) >= 5.5 and ad[k] < 30.0 and (onz or ows)):
                ssk = _ramp_or_hold(cand, hold, scz, rc)
            elif psr[k] and sconf >= 0.99:
                ssk = cand
            elif sconf >= 0.99 and abs(sy[k]) >= 18.0 and (osig[k] > 12.0 or abs(oy[k]) > 12.0):
                ssk = sy[k]
            elif ss[k] and min(abs(sy[k]), abs(oy[k])) >= 3.0:
                rmp = _soft_ramp_blend(cand, rc)
                ssk = hold if (abs(rmp) < 0.35 and not scz) else (hold + _cl(min(abs(sy[k]), abs(oy[k])) - 3.0, 0.0, 1.0) * (rmp - hold))
            elif ozm[k] and (sy[k] * ozf[k] > 0.0) and abs(sy[k]) >= 3.2:
                cap = sy[k] if abs(ozf[k]) > abs(sy[k]) else ozf[k]
                r = _ramp_or_hold((cap + sk * (cand - cap)) if (sok and k <= 4 and (not gaze) and (not ptz) and ad[k] < 30.0 and sk >= 0.45) else cap, hold, scz, rc)
                ssk = hold if (abs(hold) > 0.25 and (not scz) and (hold * sy[k] > 0.0) and abs(sy[k]) >= abs(hold) and abs(r) < abs(hold)) else r
            else:
                ssk = 0.0 if scz else hold
            fs[k] = (1.0 - sconf) * ofb + sconf * ssk
    if dw:
        fo[1], fs[1] = fo[0], fs[0]
    for k in range(9):
        fo[k] = _f0(fo[k])
        fs[k] = fs[k] if math.isfinite(fs[k]) else _f0(app_yaw[k])
        ms[k] = abs(fs[k]) > 0.25
    return fo, fs, ms, band


# -- 25 Hz / 5 Hz Window Analysis @njit(nogil=True, cache=True) kernels -----
@njit(nogil=True, cache=True)
def _count_ring_bool_tail(arr: np.ndarray, w: int, n: int, cap: int) -> int:
    s = (w - n) % cap
    cnt = 0
    for i in range(n):
        idx = s + i
        if idx >= cap:
            idx -= cap
        if arr[idx]:
            cnt += 1
    return cnt


@njit(nogil=True, cache=True)
def _smoothstep_njit(e0: float, e1: float, x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if e1 == e0:
        return 1.0 if x >= e1 else 0.0
    t = (x - e0) / (e1 - e0)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@njit(nogil=True, cache=True)
def _upright_ema_ring25_njit(ring_up: np.ndarray, head25: int, n25: int) -> float:
    m = n25 if n25 < 150 else 150
    if m <= 0:
        return 0.0
    decay = math.exp(-0.04 / 1.5)
    w = 1.0
    num = 0.0
    den = 0.0
    for k in range(m):
        idx = (head25 - 1 - k) % RING_25HZ_CAP
        if ring_up[idx]:
            num += w
        den += w
        w *= decay
    return (num / den) if den > 0.0 else 0.0


@njit(nogil=True, cache=True)
def _live_motion_ok_ring25_njit(ring_af: np.ndarray, ring_up: np.ndarray, head25: int, n25: int) -> bool:
    m = n25 if n25 < 50 else 50
    if m < 12:
        return False
    nu = 0
    s_sq = 0.0
    for k in range(m):
        idx = (head25 - 1 - k) % RING_25HZ_CAP
        if ring_up[idx]:
            ax = ring_af[idx, 6]
            az = ring_af[idx, 8]
            v = ax * ax + az * az
            if math.isfinite(v):
                s_sq += v
                nu += 1
    if nu < 12:
        return False
    rms_acc = math.sqrt(s_sq / float(nu))
    return (0.20 <= rms_acc) and (rms_acc <= 1.50)


@njit(nogil=True, cache=True)
def _burst_trimmed_mask_ring_njit(n25: int, s25: int, af: np.ndarray, up: np.ndarray, out_mb: np.ndarray):
    if n25 < 25:
        nu = 0
        raw_s = 0.0
        for i in range(n25):
            r = s25 + i
            if r >= RING_25HZ_CAP:
                r -= RING_25HZ_CAP
            if up[r]:
                v = af[r, 6] * af[r, 6] + af[r, 8] * af[r, 8]
                nu += 1
                raw_s += math.sqrt(v)
        return ((raw_s / float(nu)) if nu > 0 else 0.0), False
    ac2 = np.empty(n25, dtype=np.float64)
    nu = 0
    raw_s = 0.0
    for i in range(n25):
        r = s25 + i
        if r >= RING_25HZ_CAP:
            r -= RING_25HZ_CAP
        v = af[r, 6] * af[r, 6] + af[r, 8] * af[r, 8]
        ac2[i] = v
        if up[r]:
            nu += 1
            raw_s += math.sqrt(v)
    raw = (raw_s / float(nu)) if nu > 0 else 0.0
    if raw <= 0.95:
        return raw, False
    mc, ms = 0, 0.0
    for i in range(n25):
        r = s25 + i
        if r >= RING_25HZ_CAP:
            r -= RING_25HZ_CAP
        lo = 0 if i < 12 else i - 12
        hi = n25 if i + 13 > n25 else i + 13
        s_ac2 = 0.0
        for j in range(lo, hi):
            s_ac2 += ac2[j]
        ok = up[r] and math.sqrt(max(0.0, s_ac2 / 25.0)) <= 1.35
        out_mb[i] = ok
        if ok:
            mc += 1
            ms += math.sqrt(ac2[i])
    return (ms / float(mc), True) if mc >= 150 else (raw, False)


@njit(nogil=True, cache=True)
def _compute_raw_chest_com_yaw_ring_njit(n25: int, s25: int, up: np.ndarray, use_mb: bool, mb: np.ndarray, cok: np.ndarray, wh: np.ndarray, sm: np.ndarray, ac: np.ndarray, kc: np.ndarray, ahc: np.ndarray, uch: np.ndarray):
    if n25 < 75:
        return False, 0.0, 0.0, 0.0
    apx, apz, acx, acz = np.empty(n25), np.empty(n25), np.empty(n25), np.empty(n25)
    u0, u1, u2, k = uch[0], uch[1], uch[2], 0
    sp2, sc2 = 0.0, 0.0
    for i in range(n25):
        r = s25 + i
        if r >= RING_25HZ_CAP:
            r -= RING_25HZ_CAP
        u_ok = mb[i] if use_mb else up[r]
        if u_ok and cok[r] and wh[r] <= 180.0 and (sm[r] & 516) == 516:
            px, pz = ahc[r, 0], ahc[r, 2]
            cx = ac[r, 0] + kc[r, 0] * u0 + kc[r, 1] * u1 + kc[r, 2] * u2
            cz = ac[r, 2] + kc[r, 6] * u0 + kc[r, 7] * u1 + kc[r, 8] * u2
            apx[k], apz[k], acx[k], acz[k] = px, pz, cx, cz
            sp2 += px * px + pz * pz
            sc2 += cx * cx + cz * cz
            k += 1
    if k < 75 or math.sqrt(sp2 / float(k)) < 0.15 or math.sqrt(sc2 / float(k)) < 0.12:
        return False, 0.0, 0.0, 0.0
    out2 = np.zeros(2)
    huber_2d_yaw_align(apx, apz, acx, acz, k, np.empty(k, dtype=np.int64), np.empty(k), 0.15, 6, 0.10, out2)
    th, inf = out2[0], out2[1]
    ct, st, num, na2, nb2 = math.cos(th), math.sin(th), 0.0, 0.0, 0.0
    for m in range(k):
        rx, rz = ct * acx[m] + st * acz[m], -st * acx[m] + ct * acz[m]
        if math.isfinite(apx[m] + apz[m] + rx + rz):
            num += apx[m] * rx + apz[m] * rz
            na2 += apx[m] * apx[m] + apz[m] * apz[m]
            nb2 += rx * rx + rz * rz
    r_val = _f0(num / (math.sqrt(na2) * math.sqrt(nb2) + 1e-12))
    return (inf >= 80.0 and r_val >= 0.92), th, inf, r_val


@njit(nogil=True, cache=True)
def _compute_raw_edge_yaws_ring_njit(n25: int, s25: int, af: np.ndarray, kf: np.ndarray, ahf: np.ndarray, up: np.ndarray, use_mb: bool, mb: np.ndarray, wh: np.ndarray, fwd: np.ndarray, sm: np.ndarray, eu6: np.ndarray, uch: np.ndarray, dw: bool, dl: bool, dr: bool):
    de, ie, re = np.zeros(9), np.zeros(9), np.zeros(9)
    nu = 0
    for i in range(n25):
        r = s25 + i
        if r >= RING_25HZ_CAP:
            r -= RING_25HZ_CAP
        if mb[i] if use_mb else up[r]:
            nu += 1
    if nu < 25:
        return de, ie, re, 0.0, 0.0
    p3, c3 = np.empty((3, n25)), np.empty((3, n25))
    idx, ai, hw, out2 = np.empty(n25, dtype=np.int64), np.empty(n25, dtype=np.int64), np.empty(n25), np.zeros(2)
    for e in range(9):
        if not _eact(e, dw, dl, dr):
            continue
        p, c = _E_PAR[e], _E_CHI[e]
        bits, k = (1 << p) | (1 << c), 0
        po3, co3, po9, co9 = p * 3, c * 3, p * 9, c * 9
        up0, up1, up2, uc0, uc1, uc2 = eu6[e, 0], eu6[e, 1], eu6[e, 2], eu6[e, 3], eu6[e, 4], eu6[e, 5]
        for i in range(n25):
            r = s25 + i
            if r >= RING_25HZ_CAP:
                r -= RING_25HZ_CAP
            if (mb[i] if use_mb else up[r]) and ((sm[r] & bits) == bits):
                idx[k] = r
                for a in range(3):
                    p3[a, k] = af[r, po3 + a] + kf[r, po9 + a * 3] * up0 + kf[r, po9 + a * 3 + 1] * up1 + kf[r, po9 + a * 3 + 2] * up2
                    c3[a, k] = af[r, co3 + a] + kf[r, co9 + a * 3] * uc0 + kf[r, co9 + a * 3 + 1] * uc1 + kf[r, co9 + a * 3 + 2] * uc2
                k += 1
        if k < 25:
            continue
        huber_2d_yaw_align(p3[0], p3[2], c3[0], c3[2], k, ai, hw, 0.5, 6, 0.25, out2)
        th, inf = out2[0], out2[1]
        de[e] = th
        ct, st, num, np2, nc2, sfwd, slat = math.cos(th), math.sin(th), 0.0, 0.0, 0.0, 0.0, 0.0
        dfwd, ts = inf > 0.0 and (e == 4 or e == 5), p - 3
        for m in range(k):
            pxm, pym, pzm, cxm, cym, czm = p3[0, m], p3[1, m], p3[2, m], c3[0, m], c3[1, m], c3[2, m]
            rxm, rzm = ct * cxm + st * czm, -st * cxm + ct * czm
            num += pxm * rxm + pym * cym + pzm * rzm
            np2 += pxm * pxm + pym * pym + pzm * pzm
            nc2 += rxm * rxm + cym * cym + rzm * rzm
            if dfwd and (pxm * pxm + pzm * pzm + cxm * cxm + czm * czm) > 0.0625:
                whm = 1.0 / max(0.5, math.hypot(rxm - pxm, rzm - pzm))
                mx, mz, fi = 0.5 * (pxm + rxm), 0.5 * (pzm + rzm), idx[m]
                fx, fz = fwd[fi, ts * 2], fwd[fi, ts * 2 + 1]
                sfwd += whm * (mx * fx + mz * fz) ** 2
                slat += whm * (-mx * fz + mz * fx) ** 2
        if dfwd:
            tr = sfwd + slat
            tf = _cl((sfwd / tr - 0.10) / 0.16, 0.0, 1.0) if tr > 1e-12 else 0.0
            inf *= tf * tf * (3.0 - 2.0 * tf)
        ie[e], re[e] = inf, _f0(num / (math.sqrt(np2) * math.sqrt(nc2) + 1e-12))
    u0, u1, u2, k = uch[0], uch[1], uch[2], 0
    for i in range(n25):
        r = s25 + i
        if r >= RING_25HZ_CAP:
            r -= RING_25HZ_CAP
        if (mb[i] if use_mb else up[r]) and wh[r] <= 180.0 and (sm[r] & 516) == 516:
            p3[0, k], p3[2, k] = ahf[r, 0], ahf[r, 2]
            c3[0, k] = af[r, 6] + kf[r, 18] * u0 + kf[r, 19] * u1 + kf[r, 20] * u2
            c3[2, k] = af[r, 8] + kf[r, 24] * u0 + kf[r, 25] * u1 + kf[r, 26] * u2
            k += 1
    if k < 25:
        return de, ie, re, 0.0, 0.0
    huber_2d_yaw_align(p3[0], p3[2], c3[0], c3[2], k, ai, hw, 0.5, 6, 0.25, out2)
    return de, ie, re, out2[0], out2[1]


@njit(nogil=True, cache=True)
def _qang_xyzw(a: np.ndarray, oa: int, b: np.ndarray, ob: int) -> float:
    ax, ay, az, aw = np.float64(a[oa]), np.float64(a[oa + 1]), np.float64(a[oa + 2]), np.float64(a[oa + 3])
    bx, by, bz, bw = np.float64(b[ob]), np.float64(b[ob + 1]), np.float64(b[ob + 2]), np.float64(b[ob + 3])
    na = math.sqrt(ax * ax + ay * ay + az * az + aw * aw)
    nb = math.sqrt(bx * bx + by * by + bz * bz + bw * bw)
    if (not math.isfinite(na + nb)) or na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return _f0(2.0 * math.acos(_cl(abs((ax * bx + ay * by + az * bz + aw * bw) / (na * nb)), 0.0, 1.0)) * RAD_TO_DEG)


@njit(nogil=True, cache=True)
def _has_sideways_gaze_njit(q5: np.ndarray, v5: np.ndarray, t_len: int, ch_app: float) -> bool:
    vc, sc, lg = 0, 0, 0.0
    i_start = 0 if t_len < 125 else t_len - 125
    for i in range(i_start, t_len):
        ho, co = i * 21 + 3, (i * 9 + 2) * 4
        hx, hy, hz, hw = np.float64(v5[ho]), np.float64(v5[ho + 1]), np.float64(v5[ho + 2]), np.float64(v5[ho + 3])
        cx, cy, cz, cw = np.float64(q5[co]), np.float64(q5[co + 1]), np.float64(q5[co + 2]), np.float64(q5[co + 3])
        hfx, hfz = -2.0 * (hx * hz + hw * hy), -(1.0 - 2.0 * (hx * hx + hy * hy))
        cfx, cfz = -2.0 * (cx * cz + cw * cy), -(1.0 - 2.0 * (cx * cx + cy * cy))
        if hfx * hfx + hfz * hfz >= 0.03 and cfx * cfx + cfz * cfz >= 0.03:
            lg = abs(_wd(math.atan2(-hfx, -hfz) * RAD_TO_DEG - (math.atan2(-cfx, -cfz) * RAD_TO_DEG + ch_app)))
            vc += 1
            if lg > 25.0:
                sc += 1
    return vc > 0 and (lg > 25.0 or (sc / float(vc)) >= 0.15)


@njit(nogil=True, cache=True)
def _is_hmd_off_head_ring_njit(ring_q5: np.ndarray, ring_v5: np.ndarray, s5: int, t_len: int, af: np.ndarray, ahf: np.ndarray, s25: int, en25: int) -> bool:
    w5 = t_len if t_len < 75 else 75
    if w5 < 25:
        return False
    i0 = t_len - w5
    r0 = s5 + i0
    if r0 >= RING_5HZ_CAP:
        r0 -= RING_5HZ_CAP
    px0, py0, pz0 = np.float64(ring_v5[r0, 0]), np.float64(ring_v5[r0, 1]), np.float64(ring_v5[r0, 2])
    hd, hr, br = 0.0, 0.0, 0.0
    for i in range(i0 + 1, t_len):
        r = s5 + i
        if r >= RING_5HZ_CAP:
            r -= RING_5HZ_CAP
        dx = np.float64(ring_v5[r, 0]) - px0
        dy = np.float64(ring_v5[r, 1]) - py0
        dz = np.float64(ring_v5[r, 2]) - pz0
        hd = max(hd, math.sqrt(dx * dx + dy * dy + dz * dz))
        hr = max(hr, _qang_xyzw(ring_v5[r0], 3, ring_v5[r], 3))
        for b in (0, 2, 3, 4):
            br = max(br, _qang_xyzw(ring_q5[r0], b * 4, ring_q5[r], b * 4))
    w25 = en25 if en25 < 375 else 375
    if w25 >= 25:
        sc_sq, sa_sq = 0.0, 0.0
        off0 = en25 - w25
        for j in range(w25):
            r = s25 + off0 + j
            if r >= RING_25HZ_CAP:
                r -= RING_25HZ_CAP
            sc_sq += af[r, 6] * af[r, 6] + af[r, 7] * af[r, 7] + af[r, 8] * af[r, 8]
            sa_sq += ahf[r, 0] * ahf[r, 0] + ahf[r, 1] * ahf[r, 1] + ahf[r, 2] * ahf[r, 2]
        c_rms = math.sqrt(sc_sq / float(w25))
        a_rms = math.sqrt(sa_sq / float(w25))
    else:
        c_rms, a_rms = 0.0, 0.0
    return (hd < 0.03 and hr < 2.0 and (c_rms >= 0.18 or br > 12.0)) or (w25 >= 25 and c_rms >= 0.25 and a_rms < 0.04)


@njit(nogil=True, cache=True)
def _estimate_upright_5hz_njit(ring_q5: np.ndarray, ring_v5: np.ndarray, s5: int, t_len: int, ys: float, eh: float) -> float:
    if t_len <= 0:
        return 0.0
    up, r11 = 0, np.empty(7)
    for t in range(t_len):
        r = s5 + t
        if r >= RING_5HZ_CAP:
            r -= RING_5HZ_CAP
        for j in (0, 2, 3, 4, 5, 6):
            o = j * 4
            x, y, z, w = np.float64(ring_q5[r, o]), np.float64(ring_q5[r, o + 1]), np.float64(ring_q5[r, o + 2]), np.float64(ring_q5[r, o + 3])
            n2 = x * x + y * y + z * z + w * w
            r11[j] = 1.0 - 2.0 * (x * x + z * z) * ((1.0 / n2) if n2 > 1e-12 else 1.0)
        if _is_upright(np.float64(ring_v5[r, 1]), ys, eh, r11[2], r11[0], r11[3], r11[4], r11[5], r11[6], True):
            up += 1
    return up / float(t_len)


@njit(nogil=True, cache=True)
def _update_veto_and_oppose_njit(band: bool, cor, mask, ni, ch: float, eok, dnet, ori, gaze: bool, dw: bool, dl: bool, dr: bool, now_s: float, vclk, eopp) -> None:
    eopp[:] = False
    if not band:
        return
    for k in range(9):
        if mask[k] and (max(ni[k], ch) if k == 2 else ni[k]) >= MIN_EDGE_INFO:
            gd = abs(_wd(ori[k] - cor[k]))
            if gd <= 8.0:
                vclk[k] = -1e9
            elif (not gaze) or gd > 25.0 or ((ori[k] * cor[k] < 0.0) and gd > 16.0):
                vclk[k] = now_s
    for e in range(9):
        if _eact(e, dw, dl, dr) and (not (e == 8 and (not dw) and eok[0])) and e < eok.size and eok[e]:
            on = 0 if e == 8 else (1 if e == 1 else _E_CHI[e])
            ro = _wd(ori[_E_CHI[e]] - ori[_E_PAR[e]])
            rs = _wd(dnet[e] * RAD_TO_DEG)
            rg = abs(_wd(ro - rs))
            if rg > 8.0:
                eopp[on] = True
                if (not gaze) or rg > 25.0 or ((ro * rs < 0.0) and rg > 16.0):
                    vclk[on] = now_s
            elif (not mask[on]) and abs(ori[on]) <= 8.0:
                vclk[on] = -1e9


# -- 200 Hz Hot-Path @njit(nogil=True, cache=True) kernels ------------------
@njit(nogil=True, cache=True)
def _pack_seated_slots_njit(raw_q, phys_q, acc, fin, pres, r_adj, use_r: bool, qx, qy, qz, qw, acc_n, sfr, syaw, supy) -> None:
    for s in range(9):
        if not pres[s]:
            sfr[s] = False
            qx[s] = qy[s] = qz[s] = acc_n[s] = syaw[s] = 0.0
            qw[s] = supy[s] = 1.0
            continue
        rw, rx, ry, rz = raw_q[s, 0], raw_q[s, 1], raw_q[s, 2], raw_q[s, 3]
        rn2 = rw * rw + rx * rx + ry * ry + rz * rz
        qok = math.isfinite(rw + rx + ry + rz + rn2) and rn2 > 1e-12
        sfr[s] = fin[s] and qok
        qx[s], qy[s], qz[s], qw[s] = (rx if qok else 0.0), (ry if qok else 0.0), (rz if qok else 0.0), (rw if qok else 1.0)
        ax, ay, az = acc[s, 0], acc[s, 1], acc[s, 2]
        acc_n[s] = _f0(math.sqrt(ax * ax + ay * ay + az * az)) if math.isfinite(ax + ay + az) else 0.0
        ro, ok_y = s * 9, False
        r2, r5, r8 = r_adj[ro + 2], r_adj[ro + 5], r_adj[ro + 8]
        uy, sv, cv = 1.0, 0.0, 1.0
        if use_r and math.isfinite(r2 + r5 + r8) and (r2 != 0.0 or r5 != 0.0 or r8 != 0.0):
            uy, sv, cv, ok_y = r_adj[ro + 4], r2 - r_adj[ro + 6], r_adj[ro] + r8, True
        else:
            aw, axq, ayq, azq = phys_q[s, 0], phys_q[s, 1], phys_q[s, 2], phys_q[s, 3]
            an2 = aw * aw + axq * axq + ayq * ayq + azq * azq
            if math.isfinite(aw + axq + ayq + azq + an2) and an2 > 1e-12:
                ia = 1.0 / math.sqrt(an2)
                nw, nx, ny, nz = aw * ia, axq * ia, ayq * ia, azq * ia
                uy = 1.0 - 2.0 * (nx * nx + nz * nz)
                sv = 4.0 * ny * nw
                cv = 2.0 - 2.0 * (nx * nx + 2.0 * ny * ny + nz * nz)
                ok_y = True
        yd = (0.0 if (sv * sv + cv * cv < 1e-12) else math.atan2(sv, cv) * RAD_TO_DEG) if ok_y else math.nan
        if ok_y and math.isfinite(uy + yd):
            supy[s], syaw[s] = uy, yd
        else:
            supy[s], syaw[s], sfr[s] = 1.0, 0.0, False


@njit(nogil=True, cache=True)
def _update_standing_hmd_y_njit(phx: float, phy: float, phz: float, qhx: float, qhy: float, qhz: float, qhw: float, rhip: float, rch: float, rlth: float, rrth: float, rlsh: float, rrsh: float, dt_s: float, eh: float, off_h: bool, st) -> None:
    qn2 = qhx * qhx + qhy * qhy + qhz * qhz + qhw * qhw
    if not (math.isfinite(phx + phy + phz + qhx + qhy + qhz + qhw + qn2 + dt_s) and qn2 > 1e-12):
        return
    dt = _cl(dt_s, 0.0, 0.5)
    st[10] += dt
    moved = False
    if st[2] == 0.0:
        st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[2] = phx, phy, phz, qhx, qhy, qhz, qhw, 1.0
    else:
        n0 = math.sqrt(qn2)
        n1 = math.sqrt(st[6] * st[6] + st[7] * st[7] + st[8] * st[8] + st[9] * st[9])
        dot = _cl(abs((qhx * st[6] + qhy * st[7] + qhz * st[8] + qhw * st[9]) * ((1.0 / (n0 * n1)) if (n0 > 1e-8 and n1 > 1e-8) else 1.0)), 0.0, 1.0)
        if math.sqrt((phx - st[3]) ** 2 + (phy - st[4]) ** 2 + (phz - st[5]) ** 2) > 0.002 or 2.0 * math.acos(dot) * RAD_TO_DEG > 0.5:
            st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[11], moved = phx, phy, phz, qhx, qhy, qhz, qhw, st[10], True
    mr = (st[10] - st[11]) <= 2.0
    mn = (st[10] - st[11]) <= 0.60
    pok = math.isfinite(phy) and (phx * phx + phy * phy + phz * phz > 1e-6) and (phy > 0.8 or mr)
    sup = rch > 0.90 and rhip > 0.90 and rlth > 0.88 and rrth > 0.88 and rlsh > 0.80 and rrsh > 0.80
    vup = rch > 0.94 and rhip > 0.94 and rlth > 0.94 and rrth > 0.94 and rlsh > 0.85 and rrsh > 0.85
    if pok and (not off_h) and vup:
        if st[1] < 50.0 and ((st[1] < 5.0 and phy > 0.8) or mr):
            st[0] = phy if st[1] == 0.0 else (0.9 * st[0] + 0.1 * phy)
            st[1] += 1.0
        elif st[1] >= 50.0 and mr and phy >= st[0] - 0.12 * eh:
            st[0] += _cl(1.0 - math.exp(-dt / 15.0), 0.0, 0.05) * (phy - st[0])
    if st[1] >= 5.0 and pok and sup and (not off_h) and abs(phy - st[0]) > 0.12 * eh:
        if (not mn) and st[10] - st[11] > 1.0:
            st[12:16] = 0.0
        elif mn and vup:
            if st[14] > 0.0 and abs(phy - st[13] / st[14]) > 0.12:
                st[12], st[13], st[14], st[15] = dt, phy, 1.0, (1.0 if moved else 0.0)
            else:
                st[12] += dt
                st[13] += phy
                st[14] += 1.0
                if moved:
                    st[15] += 1.0
            if st[12] >= 2.5 and st[15] >= 2.0 and st[14] > 0.0:
                st[0], st[1] = st[13] / st[14], max(st[1], 50.0)
                st[12:16] = 0.0
    else:
        st[12:16] = 0.0


@njit(nogil=True, cache=True)
def _push_5hz_frame_njit(q9, nat_pq, rq, rv, slot: int, has_p: bool, mot: bool, pq, ph_p) -> bool:
    for i in range(9):
        o = i * 4
        rq[slot, o] = np.float32(q9[i, 1])
        rq[slot, o + 1] = np.float32(q9[i, 2])
        rq[slot, o + 2] = np.float32(q9[i, 3])
        rq[slot, o + 3] = np.float32(q9[i, 0])
    for r_idx in range(3):
        off = r_idx * 7
        rv[slot, off] = np.float32(nat_pq[r_idx, 0])
        rv[slot, off + 1] = np.float32(nat_pq[r_idx, 1])
        rv[slot, off + 2] = np.float32(nat_pq[r_idx, 2])
        rv[slot, off + 3] = np.float32(nat_pq[r_idx, 4])
        rv[slot, off + 4] = np.float32(nat_pq[r_idx, 5])
        rv[slot, off + 5] = np.float32(nat_pq[r_idx, 6])
        rv[slot, off + 6] = np.float32(nat_pq[r_idx, 3])
    if (not has_p) or (
        (not mot)
        and (
            abs(nat_pq[0, 0] - ph_p[0]) > 0.005
            or abs(nat_pq[0, 1] - ph_p[1]) > 0.005
            or abs(nat_pq[0, 2] - ph_p[2]) > 0.005
        )
    ):
        mot = True
    elif not mot:
        for i in range(9):
            o = i * 4
            dot = (
                np.float64(rq[slot, o]) * np.float64(pq[o])
                + np.float64(rq[slot, o + 1]) * np.float64(pq[o + 1])
                + np.float64(rq[slot, o + 2]) * np.float64(pq[o + 2])
                + np.float64(rq[slot, o + 3]) * np.float64(pq[o + 3])
            )
            if 1.0 - abs(dot) > 1.4e-5:
                mot = True
                break
    for k in range(36):
        pq[k] = rq[slot, k]
    ph_p[0], ph_p[1], ph_p[2] = nat_pq[0, 0], nat_pq[0, 1], nat_pq[0, 2]
    return mot


@njit(nogil=True, cache=True)
def _comb_tgt_slot(
    i: int, ti: float, oi: float, bi: float, bti: float, app_i: float,
    bg_g: bool, has_bg_tgt: bool, bg_a: bool, bst: bool, arm_a,
) -> float:
    bgs = bg_g and bg_a and math.isfinite(bti)
    if bgs:
        comb = _wd(oi + bti)
    elif i >= 7 and arm_a[i - 7]:
        comb = bi
    else:
        don = _wd(ti - oi)
        comb = _wd(ti + (_wd(bi - (min(don, bi) if don > 0.0 else max(don, bi))) if (bi != 0.0 and don * bi > 0.0) else bi))
    if not math.isfinite(comb):
        return bi if (i >= 7 and arm_a[i - 7]) else ti
    return (
        (0.15 if _f0(app_i) >= 0.0 else -0.15)
        if (i < 7 and (bgs or has_bg_tgt or abs(bi) > 1e-6) and abs(_f0(app_i)) > 1.5 and abs(comb) < 0.15)
        else comb
    )


@njit(nogil=True, cache=True)
def _recompute_combined_njit(
    on, stp, bg, bgt, bga, arma, adeg, arad, ctgt, tgt, bst,
    opt: int, hl: bool, hr: bool, bg_g: bool, has_bg_tgt: bool,
) -> None:
    for i in range(9):
        if ((opt & (1 << i)) != 0) or (i == 7 and not hl) or (i == 8 and not hr):
            on[i] = stp[i] = bg[i] = bgt[i] = adeg[i] = arad[i] = ctgt[i] = 0.0
            bga[i] = False
            if i >= 7:
                arma[i - 7] = False
        else:
            oi, bi = _f0(on[i]), _f0(bg[i])
            safe = _wd(oi + bi)
            adeg[i], arad[i] = safe, np.float64(np.float32(safe * DEG_TO_RAD))
            ctgt[i] = _comb_tgt_slot(i, _f0(tgt[i]), oi, bi, bgt[i], safe, bg_g, has_bg_tgt, bga[i], bst[i], arma)


@njit(nogil=True, cache=True)
def ahr_comb_tgt_slot_njit(ahr: AhrState, k: int) -> float:
    """Compute live combined target yaw for slot k matching AutoHeadingRecovery.kt:4855."""
    opt = int(ahr.i64[AHR_I_OPTICAL_6DOF_MASK])
    if ((opt & (1 << k)) != 0) or (k == 7 and ahr.u8[AHR_U_HAS_LEFT_ARM] == 0) or (k == 8 and ahr.u8[AHR_U_HAS_RIGHT_ARM] == 0):
        return 0.0
    has_bg_tgt = ahr.u8[AHR_U_HAS_BG_TARGET] != 0
    bg_g = (ahr.u8[AHR_U_BG_FUSION_ACTIVE] != 0) and has_bg_tgt
    return _comb_tgt_slot(
        k,
        _f0(ahr.ctrl_target_deg[k]),
        _f0(ahr.online_deg[k]),
        _f0(ahr.bg_delta[k]),
        ahr.bg_delta_tgt[k],
        ahr.applied_deg[k],
        bg_g,
        has_bg_tgt,
        ahr.b9[AHR_B_BG_ANCHORED, k],
        ahr.b9[AHR_B_CTRL_BURST, k],
        ahr.arm_ctrl_anchored,
    )


@njit(nogil=True, cache=True)
def _recomp_state_njit(ahr: AhrState) -> None:
    has_bg_tgt = ahr.u8[AHR_U_HAS_BG_TARGET] != 0
    _recompute_combined_njit(
        ahr.online_deg, ahr.last_step, ahr.bg_delta, ahr.bg_delta_tgt,
        ahr.b9[AHR_B_BG_ANCHORED], ahr.arm_ctrl_anchored,
        ahr.applied_deg, ahr.applied_rad, ahr.comb_tgt_deg,
        ahr.ctrl_target_deg, ahr.b9[AHR_B_CTRL_BURST],
        int(ahr.i64[AHR_I_OPTICAL_6DOF_MASK]),
        ahr.u8[AHR_U_HAS_LEFT_ARM] != 0,
        ahr.u8[AHR_U_HAS_RIGHT_ARM] != 0,
        (ahr.u8[AHR_U_BG_FUSION_ACTIVE] != 0) and has_bg_tgt,
        has_bg_tgt,
    )


@njit(nogil=True, cache=True)
def _pub_ctrl_njit(ahr: AhrState, clear_burst: bool) -> None:
    if clear_burst:
        ahr.b9[AHR_B_BURST, :] = False
    for i in range(9):
        ahr.ctrl_target_deg[i] = ahr.target_deg[i]
        ahr.b9[AHR_B_CTRL_BURST, i] = ahr.b9[AHR_B_BURST, i]
    _recomp_state_njit(ahr)


@njit(nogil=True, cache=True)
def _pub_coup_flags_njit(ahr: AhrState, band: bool, cal: bool, paused: bool, gaze: bool, keep_ni: bool) -> None:
    ahr.u8[AHR_U_COUP_SVF_BAND_OK] = 1 if band else 0
    ahr.u8[AHR_U_COUP_CAL_LOCKED] = 1 if cal else 0
    ahr.u8[AHR_U_COUP_PAUSED_POSTURE] = 1 if paused else 0
    ahr.u8[AHR_U_COUP_SIDEWAYS_GAZE] = 1 if gaze else 0
    if not keep_ni:
        ahr.svf_ni[:] = 0.0
        ahr.svf_tni[:] = 0.0


@njit(nogil=True, cache=True)
def _clear_gaze_njit(ahr: AhrState, rings: bool, rec: bool, bg: bool, stand: bool) -> None:
    if rings:
        ahr.i64[AHR_I_RING5_W] = 0
        ahr.i64[AHR_I_RING5_N] = 0
        ahr.i64[AHR_I_RING25_W] = 0
        ahr.i64[AHR_I_RING25_N] = 0
        ahr.i64[AHR_I_RING5_GEN] += 1
        ahr.i64[AHR_I_RING5_FIRST_F] = -1
        ahr.i64[AHR_I_RING5_LAST_F] = -1
        ahr.u8[AHR_U_RING25_READY] = 0
        ahr.u8[AHR_U_MOTION_SINCE_INFER] = 1
    if rec:
        ahr.u8[AHR_U_RECENT_POSTURE_HOLD] = 0
    if bg:
        ahr.u8[AHR_U_BG_FUSION_ACTIVE] = 0
    ahr.u8[AHR_U_LIVE_UPRIGHT_NOW] = 0
    ahr.u8[AHR_U_LIVE_GAZE_ACT] = 0
    ahr.u8[AHR_U_BG_GAZE_ACT] = 0
    ahr.f64[AHR_F_LIVE_GAZE_HOLD] = 0.0
    ahr.f64[AHR_F_BG_GAZE_HOLD] = 0.0
    ahr.f64[AHR_F_LAST_HMD_YAW] = math.nan
    ahr.f64[AHR_F_LAST_CH_RAW_YAW] = math.nan
    if stand:
        ahr.u8[AHR_U_HAS_PREV_5HZ] = 0
        ahr.u8[AHR_U_LAST_HMD_OFF_HEAD] = 0
        ahr.stand_st[2] = 0.0
        ahr.stand_st[11] = -1e9
        ahr.stand_st[12:16] = 0.0


@njit(nogil=True, cache=True)
def _clear_arm_persist_njit(ahr: AhrState, clear_l: bool, clear_r: bool) -> None:
    if clear_l:
        ahr.f64[AHR_F_ARM_TGT_TPUB_L] = math.nan
        ahr.f64[AHR_F_ARM_TGT_VAR0_L] = math.nan
    if clear_r:
        ahr.f64[AHR_F_ARM_TGT_TPUB_R] = math.nan
        ahr.f64[AHR_F_ARM_TGT_VAR0_R] = math.nan


@njit(nogil=True, cache=True)
def _clear_bg_njit(ahr: AhrState) -> None:
    ahr.bg_delta[:] = 0.0
    ahr.bg_delta_tgt[:] = 0.0
    ahr.last_step[:] = 0.0
    ahr.b9[AHR_B_BG_ANCHORED, :] = False
    ahr.arm_ctrl_anchored[:] = False
    ahr.u8[AHR_U_HAS_BG_TARGET] = 0
    ahr.u8[AHR_U_BG_FUSION_ACTIVE] = 0
    ahr.u8[AHR_U_LAST_BG_BODY_OK] = 0
    ahr.i64[AHR_I_LAST_BG_ARM_MASK] = 0
    ahr.i64[AHR_I_LAST_BG_SEQ] = -1
    ahr.f64[AHR_F_BG_FUSE_ACCUM_DT] = 0.0
    _clear_arm_persist_njit(ahr, True, True)


@njit(nogil=True, cache=True)
def _zero_applied_njit(ahr: AhrState) -> None:
    ahr.target_deg[:] = 0.0
    ahr.online_deg[:] = 0.0
    ahr.applied_deg[:] = 0.0
    ahr.applied_rad[:] = 0.0
    ahr.comb_tgt_deg[:] = 0.0
    _clear_bg_njit(ahr)


@njit(nogil=True, cache=True)
def _lock_calibrated_body_edges_zero_njit(ahr: AhrState) -> None:
    ahr.cal_edge_yaw[:] = 0.0
    ahr.cal_edge_info[:] = 0.0
    ahr.b9[AHR_B_CAL_EDGE_LOCKED, :] = False
    for e in (0, 1, 2, 3, 4, 5, 8):
        ahr.cal_edge_info[e] = 1000.0
        ahr.b9[AHR_B_CAL_EDGE_LOCKED, e] = True
    ahr.f64[AHR_F_CAL_CH_YAW] = 0.0
    ahr.f64[AHR_F_CAL_CH_INFO] = 1000.0
    ahr.u8[AHR_U_CAL_CH_LOCKED] = 1
    ahr.f64[AHR_F_CAL_AC_RMS] = 0.50
    ahr.u8[AHR_U_CAL_LOCKED] = 1


@njit(nogil=True, cache=True)
def ahr_set_calibrated_mounting_mode_njit(ahr: AhrState, calibrated: bool) -> bool:
    cur = ahr.u8[AHR_U_CALIBRATED_MOUNTING_MODE] != 0
    if cur == calibrated:
        return False
    ahr.u8[AHR_U_CALIBRATED_MOUNTING_MODE] = 1 if calibrated else 0
    if calibrated and (ahr.u8[AHR_U_ENABLED] != 0):
        _lock_calibrated_body_edges_zero_njit(ahr)
        _pub_coup_flags_njit(
            ahr,
            ahr.u8[AHR_U_LAST_SVF_BAND_OK] != 0,
            ahr.u8[AHR_U_CAL_LOCKED] != 0,
            (ahr.u8[AHR_U_PAUSED_CALIB] != 0)
            or (ahr.u8[AHR_U_RECENT_POSTURE_HOLD] != 0)
            or (ahr.f64[AHR_F_LAST_UP_FRAC] < UPRIGHT_FRAC_MIN),
            ahr.u8[AHR_U_COUP_SIDEWAYS_GAZE] != 0,
            True,
        )
    return True


@njit(nogil=True, cache=True)
def _clear_core_njit(ahr: AhrState, apply_calibrated_mode: bool = True) -> None:
    ahr.i64[AHR_I_MONO_5HZ] = 0
    ahr.i64[AHR_I_CAL_N25_LOCKED] = 0
    ahr.u8[AHR_U_CAL_LOCKED] = 0
    ahr.u8[AHR_U_CAL_CH_LOCKED] = 0
    ahr.u8[AHR_U_CAL_LOCKED_MOUNT_ONLY] = 0
    ahr.u8[AHR_U_LAST_SVF_BAND_OK] = 0
    ahr.u8[AHR_U_HAS_EVAL] = 0
    ahr.u8[AHR_U_HAD_NON_UP] = 0
    ahr.b9[AHR_B_CAL_EDGE_LOCKED, :] = False
    ahr.cal_edge_yaw[:] = 0.0
    ahr.cal_edge_info[:] = 0.0
    ahr.ori_obs[:] = 0.0
    ahr.svf_obs[:] = 0.0
    ahr.veto_clk[:] = -1e9
    ahr.f64[AHR_F_STAND_SEEN_CLK] = math.nan
    ahr.f64[AHR_F_CAL_CH_YAW] = 0.0
    ahr.f64[AHR_F_CAL_CH_INFO] = 0.0
    ahr.f64[AHR_F_CAL_AC_RMS] = 0.0
    ahr.f64[AHR_F_ELAPSED_SINCE_RESET_S] = 0.0
    ahr.f64[AHR_F_LAST_UP_FRAC] = 0.0
    ahr.f64[AHR_F_NON_UP_ACCUM_S] = 0.0
    ahr.f64[AHR_F_LAST_NON_UP_DUR_S] = 0.0
    _zero_applied_njit(ahr)
    _clear_gaze_njit(ahr, True, True, True, True)
    if apply_calibrated_mode and (ahr.u8[AHR_U_CALIBRATED_MOUNTING_MODE] != 0):
        _lock_calibrated_body_edges_zero_njit(ahr)
    _pub_ctrl_njit(ahr, True)
    _pub_coup_flags_njit(ahr, False, ahr.u8[AHR_U_CAL_LOCKED] != 0, False, False, False)


@njit(nogil=True, cache=True)
def _clear_clocks_njit(ahr: AhrState, stand: bool, seated_flag: bool) -> None:
    ahr.i64[AHR_I_LAST_5HZ_NS] = 0
    ahr.i64[AHR_I_LAST_25HZ_NS] = 0
    ahr.i64[AHR_I_LAST_MHE_NS] = 0
    ahr.i64[AHR_I_LAST_SEATED_NS] = 0
    ahr.f64[AHR_F_BODY_NON_UP_S] = 0.0
    ahr.f64[AHR_F_PENDING_SEATED_SYNC] = 0.0
    if stand:
        ahr.i64[AHR_I_LAST_STAND_NS] = 0
    if seated_flag:
        ahr.u8[AHR_U_WAS_SEATED] = 0


@njit(nogil=True, cache=True)
def _hold_rings_and_ctrl_njit(ahr: AhrState) -> None:
    _clear_gaze_njit(ahr, True, True, True, True)
    ahr.last_step[:] = 0.0
    ahr.target_deg[:] = ahr.online_deg
    _pub_ctrl_njit(ahr, True)
    _pub_coup_flags_njit(ahr, False, ahr.u8[AHR_U_CAL_LOCKED] != 0, False, False, False)


@njit(nogil=True, cache=True)
def _deact_bg_njit(ahr: AhrState) -> None:
    ahr.u8[AHR_U_LAST_BG_BODY_OK] = 0
    ahr.i64[AHR_I_LAST_BG_ARM_MASK] = 0
    ahr.last_step[:] = 0.0
    if ahr.u8[AHR_U_BG_FUSION_ACTIVE] != 0:
        ahr.u8[AHR_U_BG_FUSION_ACTIVE] = 0
        _recomp_state_njit(ahr)


@njit(nogil=True, cache=True)
def ahr_reset_full_njit(ahr: AhrState) -> None:
    ahr.i64[AHR_I_CURRENT_RC] += 1
    ahr.i64[AHR_I_RESET_EPOCH] += 1
    _clear_core_njit(ahr)
    _clear_clocks_njit(ahr, True, True)


@njit(nogil=True, cache=True)
def ahr_reset_yaw_njit(ahr: AhrState) -> None:
    ahr_reset_full_njit(ahr)


@njit(nogil=True, cache=True)
def ahr_reset_mounting_njit(ahr: AhrState, yaw_reset_included: bool) -> None:
    if yaw_reset_included:
        ahr_reset_full_njit(ahr)
        return
    ahr.i64[AHR_I_CURRENT_RC] += 1
    ahr.i64[AHR_I_RESET_EPOCH] += 1
    ahr.u8[AHR_U_CAL_LOCKED_MOUNT_ONLY] = 1
    _lock_calibrated_body_edges_zero_njit(ahr)
    ahr.f64[AHR_F_LAST_UP_FRAC] = 1.0
    _clear_gaze_njit(ahr, True, True, True, True)
    for i in range(9):
        v = ahr.applied_deg[i] if math.isfinite(ahr.applied_deg[i]) else 0.0
        ahr.online_deg[i] = v
        ahr.target_deg[i] = v
        ahr.comb_tgt_deg[i] = v
    _clear_bg_njit(ahr)
    _recomp_state_njit(ahr)
    _pub_ctrl_njit(ahr, True)
    _pub_coup_flags_njit(ahr, False, ahr.u8[AHR_U_CAL_LOCKED] != 0, False, False, False)
    _clear_clocks_njit(ahr, False, True)


@njit(nogil=True, cache=True)
def ahr_on_recenter_shift_njit(ahr: AhrState) -> None:
    ahr.i64[AHR_I_RECENTER_EPOCH] += 1
    _hold_rings_and_ctrl_njit(ahr)
    _clear_arm_persist_njit(ahr, True, True)
    ahr.i64[AHR_I_LAST_5HZ_NS] = 0
    ahr.i64[AHR_I_LAST_25HZ_NS] = 0
    ahr.i64[AHR_I_LAST_SEATED_NS] = 0


@njit(nogil=True, cache=True)
def ahr_on_hmd_stabilizing_njit(ahr: AhrState, is_stabilizing: bool) -> None:
    if (ahr.u8[AHR_U_HMD_STABILIZING] != 0) != is_stabilizing:
        ahr.u8[AHR_U_HMD_STABILIZING] = 1 if is_stabilizing else 0
        ahr.i64[AHR_I_LAST_MHE_NS] = 0
        if is_stabilizing:
            ahr.i64[AHR_I_RECENTER_EPOCH] += 1
            ahr.i64[AHR_I_LAST_5HZ_NS] = 0
            ahr.i64[AHR_I_LAST_25HZ_NS] = 0
            _clear_gaze_njit(ahr, False, False, True, False)
            _clear_arm_persist_njit(ahr, True, True)
            ahr.last_step[:] = 0.0


@njit(nogil=True, cache=True)
def ahr_set_paused_for_calibration_njit(ahr: AhrState, paused: bool) -> bool:
    if (ahr.u8[AHR_U_PAUSED_CALIB] != 0) == paused:
        return False
    ahr.u8[AHR_U_PAUSED_CALIB] = 1 if paused else 0
    if paused:
        ahr.i64[AHR_I_RING5_GEN] += 1
        ahr.i64[AHR_I_RECENTER_EPOCH] += 1
        _clear_gaze_njit(ahr, False, True, False, False)
        ahr.u8[AHR_U_WAS_SEATED] = 0
        ahr.f64[AHR_F_PENDING_SEATED_SYNC] = 0.0
        ahr.i64[AHR_I_LAST_SEATED_NS] = 0
        _zero_applied_njit(ahr)
        _pub_ctrl_njit(ahr, True)
        _pub_coup_flags_njit(ahr, False, ahr.u8[AHR_U_CAL_LOCKED] != 0, True, False, False)
    else:
        _pub_coup_flags_njit(
            ahr,
            ahr.u8[AHR_U_LAST_SVF_BAND_OK] != 0,
            ahr.u8[AHR_U_CAL_LOCKED] != 0,
            (ahr.u8[AHR_U_RECENT_POSTURE_HOLD] != 0) or (ahr.f64[AHR_F_LAST_UP_FRAC] < UPRIGHT_FRAC_MIN),
            False,
            True,
        )
    return True


@njit(nogil=True, cache=True)
def ahr_set_paused_for_tracking_njit(ahr: AhrState, paused: bool) -> bool:
    if (ahr.u8[AHR_U_PAUSED_TRACK] != 0) == paused:
        return False
    ahr.u8[AHR_U_PAUSED_TRACK] = 1 if paused else 0
    if paused:
        ahr.i64[AHR_I_RING5_GEN] += 1
        ahr.i64[AHR_I_RECENTER_EPOCH] += 1
        _clear_gaze_njit(ahr, False, True, True, False)
        _clear_arm_persist_njit(ahr, True, True)
        ahr.u8[AHR_U_MOTION_SINCE_INFER] = 0
        ahr.last_step[:] = 0.0
        ahr.target_deg[:] = ahr.online_deg
        _pub_ctrl_njit(ahr, True)
        _pub_coup_flags_njit(ahr, ahr.u8[AHR_U_LAST_SVF_BAND_OK] != 0, ahr.u8[AHR_U_CAL_LOCKED] != 0, True, False, True)
        _clear_clocks_njit(ahr, True, False)
    return True


@njit(nogil=True, cache=True)
def ahr_on_unpause_tracking_njit(ahr: AhrState) -> None:
    prev_off = ahr.u8[AHR_U_LAST_HMD_OFF_HEAD]
    ahr.u8[AHR_U_PAUSED_TRACK] = 0
    ahr.i64[AHR_I_RECENTER_EPOCH] += 1
    _clear_arm_persist_njit(ahr, True, True)
    _hold_rings_and_ctrl_njit(ahr)
    ahr.u8[AHR_U_LAST_HMD_OFF_HEAD] = prev_off
    _clear_clocks_njit(ahr, True, False)


@njit(nogil=True, cache=True)
def ahr_clear_background_delta_njit(ahr: AhrState) -> None:
    _clear_bg_njit(ahr)
    ahr.u8[AHR_U_BG_GAZE_ACT] = 0
    ahr.f64[AHR_F_BG_GAZE_HOLD] = 0.0
    _recomp_state_njit(ahr)


@njit(nogil=True, cache=True)
def ahr_bump_eq_epoch_njit(ahr: AhrState) -> None:
    ahr.i64[AHR_I_EQ_EPOCH] += 1


@njit(nogil=True, cache=True)
def ahr_update_topology_njit(ahr: AhrState, hw: bool, hl: bool, hr: bool, opt_chg: bool) -> None:
    ahr.u8[AHR_U_HAS_WAIST] = 1 if hw else 0
    ahr.u8[AHR_U_HAS_LEFT_ARM] = 1 if hl else 0
    ahr.u8[AHR_U_HAS_RIGHT_ARM] = 1 if hr else 0
    if not (opt_chg or (not hw) or (not hl) or (not hr)):
        return
    clr = False
    if not hw:
        if ahr.target_deg[1] != ahr.target_deg[0] or ahr.ctrl_target_deg[1] != ahr.ctrl_target_deg[0]:
            clr = True
        ahr.target_deg[1] = ahr.target_deg[0]
        ahr.online_deg[1] = ahr.online_deg[0]
        ahr.last_step[1] = ahr.last_step[0]
        ahr.bg_delta[1] = ahr.bg_delta[0]
        ahr.bg_delta_tgt[1] = ahr.bg_delta_tgt[0]
        ahr.b9[AHR_B_BG_ANCHORED, 1] = ahr.b9[AHR_B_BG_ANCHORED, 0]
    for s, ok in ((7, hl), (8, hr)):
        if not ok:
            if ahr.target_deg[s] != 0.0 or ahr.ctrl_target_deg[s] != 0.0:
                clr = True
            ahr.target_deg[s] = 0.0
            ahr.online_deg[s] = 0.0
            ahr.last_step[s] = 0.0
            ahr.bg_delta[s] = 0.0
            ahr.bg_delta_tgt[s] = 0.0
            ahr.arm_ctrl_anchored[s - 7] = False
            ahr.b9[AHR_B_BG_ANCHORED, s] = False
            _clear_arm_persist_njit(ahr, s == 7, s == 8)
    if clr:
        _pub_ctrl_njit(ahr, True)
    _recomp_state_njit(ahr)


@njit(nogil=True, cache=True)
def _step_mhe_dt_njit(
    dt_s: float, tgt, bst, on, stp, bg, bgt, bga, arma, adeg, arad, ctgt,
    svf_ni, svf_tni, svf_ch_info: float, hw: bool,
    gaze: bool, opt: int, hl: bool, hr: bool, bg_g: bool, has_bg_tgt: bool,
) -> None:
    mhe_dt = 0.12 * dt_s
    for i in range(9):
        if i >= 7 and arma[i - 7]:
            oi = _f0(on[i])
            if oi != 0.0:
                bg[i] = _wd(_f0(bg[i]) + oi)
                on[i] = 0.0
                if math.isfinite(bgt[i]):
                    bgt[i] = _wd(bgt[i] + oi)
            stp[i] = 0.0
            continue
        cs, ti = _f0(on[i]), tgt[i]
        if not math.isfinite(ti):
            on[i], stp[i] = cs, 0.0
            continue
        diff = _wd(ti - cs)
        if (not gaze) and bst[i]:
            ks = 0 if (i == 1 and not hw) else i
            ni_i = max(_f0(svf_ni[ks]), svf_ch_info) if ks == 2 else _f0(svf_ni[ks])
            tni_i = max(_f0(svf_tni[ks]), svf_ch_info) if ks == 2 else _f0(svf_tni[ks])
            conf_i = _smoothstep_njit(300.0, 440.0, ni_i) * _smoothstep_njit(280.0, 420.0, tni_i)
            mag_i = _smoothstep_njit(8.0, 15.0, abs(diff)) * _smoothstep_njit(10.0, 15.0, abs(ti))
            rate_i = MAX_SLEW_DEG_PER_S + 1.00 * conf_i * mag_i
        else:
            rate_i = MAX_SLEW_DEG_PER_S
        ms = rate_i * dt_s
        step = _cl(mhe_dt * diff, -ms, ms)
        nxt = _wd(cs + step)
        if not math.isfinite(nxt):
            on[i], stp[i] = cs, 0.0
            continue
        sz = abs(ti) <= 1e-6 and abs(nxt) < 0.05
        on[i] = 0.0 if sz else nxt
        ast = _wd(-cs) if sz else step
        cb = _f0(bg[i])
        if cb != 0.0 and ast * cb > 0.0:
            ho = min(ast, cb) if ast > 0.0 else max(ast, cb)
            bg[i] = _wd(cb - ho)
            stp[i] = ast - ho
            if math.isfinite(bgt[i]):
                bgt[i] = _wd(bgt[i] - ho)
        else:
            stp[i] = ast
    _recompute_combined_njit(on, stp, bg, bgt, bga, arma, adeg, arad, ctgt, tgt, bst, opt, hl, hr, bg_g, has_bg_tgt)


@njit(nogil=True, cache=True)
def ahr_step_mhe_dt_njit(ahr: AhrState, dt_s: float) -> None:
    if (ahr.u8[AHR_U_PAUSED_TRACK] != 0) or ((ahr.u8[AHR_U_WAS_SEATED] != 0) and (ahr.u8[AHR_U_SEATED_DRIFT_ENABLED] != 0)) or (ahr.f64[AHR_F_BODY_NON_UP_S] >= 0.15):
        ahr.last_step[:] = 0.0
        return
    if not _is_applying_live_njit(ahr):
        _zero_applied_njit(ahr)
        return
    if (not math.isfinite(dt_s)) or dt_s <= 0.0:
        ahr.last_step[:] = 0.0
        return
    has_bg_tgt = ahr.u8[AHR_U_HAS_BG_TARGET] != 0
    _step_mhe_dt_njit(
        dt_s, ahr.ctrl_target_deg, ahr.b9[AHR_B_CTRL_BURST],
        ahr.online_deg, ahr.last_step, ahr.bg_delta, ahr.bg_delta_tgt,
        ahr.b9[AHR_B_BG_ANCHORED], ahr.arm_ctrl_anchored,
        ahr.applied_deg, ahr.applied_rad, ahr.comb_tgt_deg,
        ahr.svf_ni, ahr.svf_tni, _f0(ahr.f64[AHR_F_SVF_CH_INFO]),
        ahr.u8[AHR_U_HAS_WAIST] != 0,
        ahr.u8[AHR_U_LIVE_GAZE_ACT] != 0,
        int(ahr.i64[AHR_I_OPTICAL_6DOF_MASK]),
        ahr.u8[AHR_U_HAS_LEFT_ARM] != 0,
        ahr.u8[AHR_U_HAS_RIGHT_ARM] != 0,
        (ahr.u8[AHR_U_BG_FUSION_ACTIVE] != 0) and has_bg_tgt,
        has_bg_tgt,
    )


@njit(nogil=True, cache=True)
def _update_gaze_live_njit(ahr: AhrState, hmd_live: bool, ch_f: bool, cfx: float, cfz: float, dt_s: float) -> None:
    if hmd_live and ch_f:
        qw, qx, qy, qz = ahr.nat_pq[0, 3], ahr.nat_pq[0, 4], ahr.nat_pq[0, 5], ahr.nat_pq[0, 6]
        hfx = -2.0 * (qx * qz + qw * qy)
        hfz = -(1.0 - 2.0 * (qx * qx + qy * qy))
        if hfx * hfx + hfz * hfz >= 0.03 and cfx * cfx + cfz * cfz >= 0.03:
            hy = math.atan2(-hfx, -hfz) * RAD_TO_DEG
            cy = math.atan2(-cfx, -cfz) * RAD_TO_DEG
            ac = ahr.applied_rad[2] * RAD_TO_DEG
            oc = ahr.online_deg[2] if math.isfinite(ahr.online_deg[2]) else ac
            ahr.f64[AHR_F_LAST_HMD_YAW] = hy
            ahr.f64[AHR_F_LAST_CH_RAW_YAW] = cy
            gaze = abs(_wd(hy - (cy + ac))) > BG_GAZE_THRESH_DEG or abs(_wd(hy - (cy + oc))) > BG_GAZE_THRESH_DEG
        else:
            ahr.f64[AHR_F_LAST_HMD_YAW] = math.nan
            ahr.f64[AHR_F_LAST_CH_RAW_YAW] = math.nan
            gaze = True
        hold = BG_GAZE_HOLD_S if gaze else max(0.0, ahr.f64[AHR_F_LIVE_GAZE_HOLD] - dt_s)
        ahr.f64[AHR_F_LIVE_GAZE_HOLD] = hold
        ahr.u8[AHR_U_LIVE_GAZE_ACT] = 1 if hold > 0.0 else 0
    elif not hmd_live:
        ahr.f64[AHR_F_LAST_HMD_YAW] = math.nan
        ahr.f64[AHR_F_LAST_CH_RAW_YAW] = math.nan
        ahr.f64[AHR_F_LIVE_GAZE_HOLD] = 0.0
        ahr.f64[AHR_F_BG_GAZE_HOLD] = 0.0
        ahr.u8[AHR_U_LIVE_GAZE_ACT] = 0
        ahr.u8[AHR_U_BG_GAZE_ACT] = 0


@njit(nogil=True, cache=True)
def _push_5hz_commit_njit(ahr: AhrState, frame_idx: int) -> None:
    for s in range(9):
        if not _finq4(ahr.phys_q9[s, 0], ahr.phys_q9[s, 1], ahr.phys_q9[s, 2], ahr.phys_q9[s, 3]):
            return
    w = int(ahr.i64[AHR_I_RING5_W])
    slot = w % RING_5HZ_CAP
    mot = _push_5hz_frame_njit(
        ahr.phys_q9, ahr.nat_pq, ahr.ring_q5, ahr.ring_v5, slot,
        ahr.u8[AHR_U_HAS_PREV_5HZ] != 0,
        ahr.u8[AHR_U_MOTION_SINCE_INFER] != 0,
        ahr.prev_5hz_q, ahr.prev_5hz_hmd,
    )
    ahr.ring5_fidx[slot] = frame_idx
    w_next = w + 1
    n_next = int(ahr.i64[AHR_I_RING5_N]) + 1
    if n_next > RING_5HZ_CAP:
        n_next = RING_5HZ_CAP
    ahr.u8[AHR_U_MOTION_SINCE_INFER] = 1 if mot else 0
    ahr.u8[AHR_U_HAS_PREV_5HZ] = 1
    ahr.i64[AHR_I_RING5_W] = w_next
    ahr.i64[AHR_I_MONO_5HZ] += 1
    ahr.i64[AHR_I_RING5_N] = n_next
    ahr.i64[AHR_I_RING5_LAST_F] = frame_idx
    first_slot = (w_next - n_next) % RING_5HZ_CAP
    ahr.i64[AHR_I_RING5_FIRST_F] = ahr.ring5_fidx[first_slot]
    if n_next >= 25 and (w_next % 5) == 0:
        n25 = int(ahr.i64[AHR_I_RING25_N])
        w25 = int(ahr.i64[AHR_I_RING25_W])
        s25 = (w25 - n25) % RING_25HZ_CAP
        off_h = _is_hmd_off_head_ring_njit(
            ahr.ring_q5, ahr.ring_v5, first_slot, n_next,
            ahr.ring_af, ahr.ring_ahf, s25, n25,
        )
        ahr.u8[AHR_U_LAST_HMD_OFF_HEAD] = 1 if off_h else 0


@njit(nogil=True, cache=True)
def _push_25hz_frame_njit(
    ahr: AhrState,
    af27: np.ndarray, kf81: np.ndarray, ahf3: np.ndarray, r_adj81: np.ndarray,
    a_com3: np.ndarray, k_com9: np.ndarray, ah_com3: np.ndarray, com_valid: bool,
    upright: bool, omega: float, sm: int,
) -> int:
    for i in range(27):
        if not math.isfinite(af27[i]):
            return 0
    for i in range(81):
        if not math.isfinite(kf81[i]):
            return 0
    for i in range(3):
        if not math.isfinite(ahf3[i]):
            return 0
    w = int(ahr.i64[AHR_I_RING25_W])
    s = w % RING_25HZ_CAP
    for i in range(27):
        ahr.ring_af[s, i] = af27[i]
    for i in range(81):
        ahr.ring_kf[s, i] = kf81[i]
    for i in range(3):
        ahr.ring_ahf[s, i] = ahf3[i]
    for ti in range(2):
        fx = -r_adj81[(3 + ti) * 9 + 2]
        fz = -r_adj81[(3 + ti) * 9 + 8]
        fn = math.hypot(fx, fz)
        if math.isfinite(fn) and fn > 1e-4:
            ahr.ring_fwd[s, ti * 2] = fx / fn
            ahr.ring_fwd[s, ti * 2 + 1] = fz / fn
        else:
            ahr.ring_fwd[s, ti * 2] = 0.0
            ahr.ring_fwd[s, ti * 2 + 1] = -1.0
    for i in range(3):
        ahr.ring_acom[s, i] = a_com3[i]
        ahr.ring_ahcom[s, i] = ah_com3[i]
    for i in range(9):
        ahr.ring_kcom[s, i] = k_com9[i]
    ahr.ring_up[s] = upright
    ahr.ring_wh[s] = _f0(omega)
    ahr.ring_com_ok[s] = com_valid
    ahr.ring_sm[s] = np.int32(sm)
    w_next = w + 1
    n_next = int(ahr.i64[AHR_I_RING25_N]) + 1
    if n_next > RING_25HZ_CAP:
        n_next = RING_25HZ_CAP
    ahr.i64[AHR_I_RING25_W] = w_next
    ahr.i64[AHR_I_RING25_N] = n_next
    if n_next >= 50:
        ahr.u8[AHR_U_RING25_READY] = 1
    if w_next % 12 != 0:
        return 0
    entered = 0
    if n_next >= 50:
        u_ema = _upright_ema_ring25_njit(ahr.ring_up, w_next, n_next)
        ahr.f64[AHR_F_LAST_UP_FRAC] = u_ema
        if u_ema < UPRIGHT_FRAC_MIN:
            if (ahr.u8[AHR_U_RECENT_POSTURE_HOLD] == 0) and (ahr.u8[AHR_U_PAUSED_CALIB] == 0):
                ahr.f64[AHR_F_LAST_INFER_MS] = 0.0
                entered = 1
            ahr.u8[AHR_U_RECENT_POSTURE_HOLD] = 1
            ahr.u8[AHR_U_LAST_SVF_BAND_OK] = 0
            if ahr.u8[AHR_U_PAUSED_CALIB] == 0:
                ahr.target_deg[:] = ahr.online_deg
                _pub_ctrl_njit(ahr, True)
        else:
            ahr.u8[AHR_U_RECENT_POSTURE_HOLD] = 0
        _pub_coup_flags_njit(
            ahr,
            ahr.u8[AHR_U_LAST_SVF_BAND_OK] != 0,
            ahr.u8[AHR_U_CAL_LOCKED] != 0,
            (ahr.u8[AHR_U_PAUSED_CALIB] != 0) or (ahr.u8[AHR_U_RECENT_POSTURE_HOLD] != 0) or (u_ema < UPRIGHT_FRAC_MIN),
            ahr.u8[AHR_U_COUP_SIDEWAYS_GAZE] != 0,
            u_ema >= UPRIGHT_FRAC_MIN,
        )
    if n_next >= 75:
        f3 = _count_ring_bool_tail(ahr.ring_up, w_next, 75, RING_25HZ_CAP) / 75.0
        if f3 < 0.20:
            ahr.f64[AHR_F_NON_UP_ACCUM_S] += 12.0 * SAMPLE_DT_25
            if ahr.f64[AHR_F_NON_UP_ACCUM_S] >= 15.0:
                ahr.u8[AHR_U_HAD_NON_UP] = 1
                ahr.f64[AHR_F_LAST_NON_UP_DUR_S] = ahr.f64[AHR_F_NON_UP_ACCUM_S]
                ahr.f64[AHR_F_STAND_SEEN_CLK] = math.nan
                _pub_ctrl_njit(ahr, True)
        elif f3 >= 0.80:
            ahr.f64[AHR_F_NON_UP_ACCUM_S] = 0.0
            if (ahr.u8[AHR_U_HAD_NON_UP] != 0) and math.isnan(ahr.f64[AHR_F_STAND_SEEN_CLK]):
                ahr.f64[AHR_F_STAND_SEEN_CLK] = float(ahr.i64[AHR_I_MONO_5HZ]) * SAMPLE_DT_5
    return entered


@njit(nogil=True, cache=True)
def _apply_seated_delta_njit(ahr: AhrState, in_s: bool, hw: bool, hl: bool, hr: bool) -> None:
    opt = int(ahr.i64[AHR_I_OPTICAL_6DOF_MASK])
    if in_s and _is_applying_live_njit(ahr):
        md = 0.0
        for k in range(9):
            d = ahr.scratch_sd[AHR_SD_DELTA, k]
            if ((opt & (1 << k)) == 0) and (hw or k != 1) and (hl or k != 7) and (hr or k != 8) and math.isfinite(d) and d != 0.0:
                nxt = _wd(_f0(ahr.online_deg[k]) + d)
                if math.isfinite(nxt):
                    ahr.online_deg[k] = nxt
                    md = max(md, abs(d))
        if not hw:
            ahr.online_deg[1] = ahr.online_deg[0]
            ahr.bg_delta[1] = ahr.bg_delta[0]
        for s, ok in ((7, hl), (8, hr)):
            if not ok:
                ahr.online_deg[s] = 0.0
                ahr.bg_delta[s] = 0.0
                ahr.bg_delta_tgt[s] = 0.0
                ahr.b9[AHR_B_BG_ANCHORED, s] = False
                ahr.arm_ctrl_anchored[s - 7] = False
        _recomp_state_njit(ahr)
        ahr.f64[AHR_F_PENDING_SEATED_SYNC] += md
    if ((ahr.u8[AHR_U_WAS_SEATED] != 0) and (not in_s)) or (in_s and ahr.f64[AHR_F_PENDING_SEATED_SYNC] >= 0.1):
        ahr.target_deg[:] = ahr.online_deg
        _pub_ctrl_njit(ahr, True)
        ahr.f64[AHR_F_PENDING_SEATED_SYNC] = 0.0
    ahr.u8[AHR_U_WAS_SEATED] = 1 if in_s else 0


@njit(nogil=True, cache=True)
def _ingest_tail_njit(
    ahr: AhrState,
    dt_el: float, dt_st: float, all_f: bool, do5: bool, do25: bool,
    expected_eye_height_m: float,
    otpe_a_f: np.ndarray, otpe_k_f: np.ndarray, otpe_ah_f: np.ndarray, otpe_r_adj: np.ndarray,
    otpe_a_com_ch: np.ndarray, otpe_k_com_ch: np.ndarray, otpe_ah_com: np.ndarray,
    otpe_com_valid: bool, otpe_hmd_omega_deg_s: float, otpe_svf_usable_mask: int,
    drop_mask: int, frame_idx: int,
    use_posture: bool, ps_f64: np.ndarray, ps_i64: np.ndarray, ps_u8: np.ndarray,
) -> int:
    if ahr.u8[AHR_U_PAUSED_CALIB] == 0:
        ahr.f64[AHR_F_ELAPSED_SINCE_RESET_S] += dt_el
    uy = ahr.scratch_sd[AHR_SD_UPY]
    if use_posture and ps_i64[_PS_I_STEP_SEQ] > 0:
        ahr.stand_st[0] = ps_f64[_PS_F_Y_STAND]
        ahr.stand_st[1] = float(ps_i64[_PS_I_Y_STAND_N])
        up_now = ps_u8[_PS_U_UPRIGHT_AHR] != 0
    else:
        _update_standing_hmd_y_njit(
            ahr.nat_pq[0, 0], ahr.nat_pq[0, 1], ahr.nat_pq[0, 2],
            ahr.nat_pq[0, 4], ahr.nat_pq[0, 5], ahr.nat_pq[0, 6], ahr.nat_pq[0, 3],
            uy[0], uy[2], uy[3], uy[4], uy[5], uy[6],
            dt_st, expected_eye_height_m, ahr.u8[AHR_U_LAST_HMD_OFF_HEAD] != 0, ahr.stand_st,
        )
        up_now = _is_upright(ahr.nat_pq[0, 1], ahr.stand_st[0], expected_eye_height_m, uy[2], uy[0], uy[3], uy[4], uy[5], uy[6], True)
    ahr.u8[AHR_U_LIVE_UPRIGHT_NOW] = 1 if (all_f and up_now) else 0
    if do5:
        _push_5hz_commit_njit(ahr, frame_idx)
    if do25:
        acx, acy, acz = otpe_a_f[6], otpe_a_f[7], otpe_a_f[8]
        if math.isfinite(acx + acy + acz):
            up25 = up_now and math.sqrt(acx * acx + acy * acy + acz * acz) <= 3.2 and abs(acy) <= 2.8
            return _push_25hz_frame_njit(
                ahr, otpe_a_f, otpe_k_f, otpe_ah_f, otpe_r_adj,
                otpe_a_com_ch, otpe_k_com_ch, otpe_ah_com, otpe_com_valid,
                up25, otpe_hmd_omega_deg_s, otpe_svf_usable_mask & (~drop_mask),
            )
    return 0


@njit(nogil=True, cache=True)
def ahr_ingest_pre_seated_njit(
    ahr: AhrState,
    skel_pause_tracking: bool,
    has_req6: bool,
    hw: bool, hl: bool, hr: bool,
    opt_mask: int,
    otpe_has_clean_reset: bool,
    any_body_needs_reset: bool,
    head_present: bool,
    head_valid: bool,
    otpe_r_adj81: np.ndarray,
    now_ns: int,
) -> int:
    """Phase 1 of 200 Hz ingest (before SeatedLyingDrift.step_tick).

    Expects caller to have written:
    - ahr.nat_pq[0, :] (head pos + adj rot wxyz) when head_valid
    - ahr.raw_q9, ahr.phys_q9, ahr.acc9, ahr.b9[AHR_B_FRESH_IN9], ahr.b9[AHR_B_PRES9]
    Returns bitmask of AHR_INGEST_* flags (0 means early exit).
    """
    if (ahr.u8[AHR_U_ENABLED] == 0) or (ahr.u8[AHR_U_PAUSED_TRACK] != 0) or skel_pause_tracking:
        ahr.u8[AHR_U_LIVE_UPRIGHT_NOW] = 0
        ahr.u8[AHR_U_BG_FUSION_ACTIVE] = 0
        ahr.i64[AHR_I_LAST_MHE_NS] = 0
        ahr.i64[AHR_I_LAST_SEATED_NS] = 0
        return 0
    if not has_req6:
        return 0
    opt_chg = int(ahr.i64[AHR_I_OPTICAL_6DOF_MASK]) != opt_mask
    if opt_chg:
        ahr.i64[AHR_I_OPTICAL_6DOF_MASK] = opt_mask
    hmd_ok = head_valid and _finv3(ahr.nat_pq[0, 0], ahr.nat_pq[0, 1], ahr.nat_pq[0, 2]) and _finq4(ahr.nat_pq[0, 3], ahr.nat_pq[0, 4], ahr.nat_pq[0, 5], ahr.nat_pq[0, 6])
    hmd_live = hmd_ok and (ahr.u8[AHR_U_HMD_STABILIZING] == 0)
    use_r = hmd_live and math.isfinite(otpe_r_adj81[2] + otpe_r_adj81[5] + otpe_r_adj81[8]) and (otpe_r_adj81[2] != 0.0 or otpe_r_adj81[5] != 0.0 or otpe_r_adj81[8] != 0.0)
    _pack_seated_slots_njit(
        ahr.raw_q9, ahr.phys_q9, ahr.acc9,
        ahr.b9[AHR_B_FRESH_IN9], ahr.b9[AHR_B_PRES9],
        otpe_r_adj81, use_r,
        ahr.scratch_sd[AHR_SD_QX], ahr.scratch_sd[AHR_SD_QY], ahr.scratch_sd[AHR_SD_QZ], ahr.scratch_sd[AHR_SD_QW],
        ahr.scratch_sd[AHR_SD_ACC], ahr.b9[AHR_B_SD_FRESH], ahr.scratch_sd[AHR_SD_YAW], ahr.scratch_sd[AHR_SD_UPY],
    )
    uy = ahr.scratch_sd[AHR_SD_UPY]
    bup = _is_upright(0.0, 0.0, 0.0, uy[2], uy[0], uy[3], uy[4], uy[5], uy[6], False)
    hold_pp = (not bup) and (
        (ahr.u8[AHR_U_COUP_PAUSED_POSTURE] != 0)
        or (ahr.u8[AHR_U_RECENT_POSTURE_HOLD] != 0)
        or (ahr.u8[AHR_U_WAS_SEATED] != 0)
    )
    eff_hw = True if ((not hw) and (ahr.u8[AHR_U_HAS_WAIST] != 0) and hold_pp and (abs(_wd(ahr.applied_deg[1] - ahr.applied_deg[0])) > 1e-6)) else hw
    if opt_chg or ((ahr.u8[AHR_U_HAS_WAIST] != 0) != eff_hw) or ((ahr.u8[AHR_U_HAS_LEFT_ARM] != 0) != hl) or ((ahr.u8[AHR_U_HAS_RIGHT_ARM] != 0) != hr):
        ahr_update_topology_njit(ahr, eff_hw, hl, hr, opt_chg)
    if (not otpe_has_clean_reset) or any_body_needs_reset:
        ahr.u8[AHR_U_LIVE_UPRIGHT_NOW] = 0
        ahr.u8[AHR_U_BG_FUSION_ACTIVE] = 0
        ahr.last_step[:] = 0.0
        ahr.i64[AHR_I_LAST_MHE_NS] = 0
        ahr.i64[AHR_I_LAST_SEATED_NS] = 0
        return AHR_INGEST_OPT_CHG if opt_chg else 0
    prev_sd_ns = int(ahr.i64[AHR_I_LAST_SEATED_NS])
    dt_s = 0.0 if prev_sd_ns == 0 else _cl((now_ns - prev_sd_ns) * 1e-9, 0.0, 0.25)
    ahr.i64[AHR_I_LAST_SEATED_NS] = now_ns
    ahr.f64[AHR_F_INGEST_DT_S] = dt_s
    last_5hz = int(ahr.i64[AHR_I_LAST_5HZ_NS])
    do5 = hmd_live and (last_5hz == 0 or (now_ns - last_5hz) >= 195_000_000)
    if hmd_live and ahr.b9[AHR_B_SD_FRESH, 2]:
        if use_r and math.isfinite(otpe_r_adj81[20] + otpe_r_adj81[23] + otpe_r_adj81[26]) and (otpe_r_adj81[20] != 0.0 or otpe_r_adj81[23] != 0.0 or otpe_r_adj81[26] != 0.0):
            cfx, cfz = -otpe_r_adj81[20], -otpe_r_adj81[26]
        else:
            cw, cx, cy, cz = ahr.phys_q9[2, 0], ahr.phys_q9[2, 1], ahr.phys_q9[2, 2], ahr.phys_q9[2, 3]
            cfx, cfz = -2.0 * (cx * cz + cw * cy), -(1.0 - 2.0 * (cx * cx + cy * cy))
        _update_gaze_live_njit(ahr, True, True, cfx, cfz, dt_s)
    elif not hmd_live:
        _update_gaze_live_njit(ahr, False, False, 0.0, 0.0, dt_s)
    sf = ahr.b9[AHR_B_SD_FRESH]
    any_f = bool(sf[0] or (eff_hw and sf[1]) or sf[2] or sf[3] or sf[4] or sf[5] or sf[6] or (hl and sf[7]) or (hr and sf[8]))
    all_f = bool(sf[0] and ((not eff_hw) or sf[1]) and sf[2] and sf[3] and sf[4] and sf[5] and sf[6])
    if any_f and dt_s > 0.0:
        ahr.f64[AHR_F_BODY_NON_UP_S] = 0.0 if bup else min(10.0, ahr.f64[AHR_F_BODY_NON_UP_S] + dt_s)
    sr25 = ((ahr.u8[AHR_U_RING25_READY] != 0) and (ahr.u8[AHR_U_RECENT_POSTURE_HOLD] != 0)) or ((ahr.u8[AHR_U_HAS_EVAL] != 0) and (ahr.f64[AHR_F_LAST_UP_FRAC] < UPRIGHT_FRAC_MIN))
    in_s = (ahr.u8[AHR_U_PAUSED_CALIB] == 0) and (sr25 if hmd_live else (ahr.f64[AHR_F_BODY_NON_UP_S] >= 2.0 or (sr25 and (not bup))))
    act = (ahr.u8[AHR_U_ENABLED] != 0) and (ahr.u8[AHR_U_SEATED_DRIFT_ENABLED] != 0)
    run_sd = act and any_f and math.isfinite(dt_s) and dt_s > 0.0
    if not act:
        ahr.u8[AHR_U_WAS_SEATED] = 0
        ahr.f64[AHR_F_PENDING_SEATED_SYNC] = 0.0
    elif run_sd:
        for k in range(9):
            ahr.scratch_sd[AHR_SD_CUR, k] = ahr.online_deg[k]
            ahr.scratch_sd[AHR_SD_DELTA, k] = 0.0
    flags = AHR_INGEST_CONTINUE
    if opt_chg:
        flags |= AHR_INGEST_OPT_CHG
    if run_sd:
        flags |= AHR_INGEST_RUN_SEATED
    if in_s:
        flags |= AHR_INGEST_IN_SEATED
    if head_present and hmd_live and all_f:
        flags |= AHR_INGEST_HMD_OK_ALL_F
        if do5:
            flags |= AHR_INGEST_DO5
    return flags


@njit(nogil=True, cache=True)
def _ahr_ingest_post_seated_core_njit(
    ahr: AhrState,
    flags: int,
    hw: bool, hl: bool, hr: bool,
    l_hand_pos_ok: bool, l_hand_rot_ok: bool,
    r_hand_pos_ok: bool, r_hand_rot_ok: bool,
    otpe_svf_valid: bool,
    otpe_a_f: np.ndarray, otpe_k_f: np.ndarray, otpe_ah_f: np.ndarray, otpe_r_adj81: np.ndarray,
    otpe_a_com_ch: np.ndarray, otpe_k_com_ch: np.ndarray, otpe_ah_com: np.ndarray,
    otpe_com_valid: bool, otpe_hmd_omega_deg_s: float, otpe_svf_usable_mask: int,
    otpe_expected_eye_height_m: float,
    untrusted_pol_mask: int,
    now_ns: int,
    frame_idx: int,
    use_posture: bool, ps_f64: np.ndarray, ps_i64: np.ndarray, ps_u8: np.ndarray,
) -> int:
    """Phase 2 of 200 Hz ingest (after SeatedLyingDrift.step_tick populates scratch_sd[AHR_SD_DELTA]).

    Returns 1 if entered_posture_hold (caller may refresh_snapshot), else 0.
    """
    if (flags & AHR_INGEST_RUN_SEATED) != 0:
        eff_hw = ahr.u8[AHR_U_HAS_WAIST] != 0
        _apply_seated_delta_njit(ahr, (flags & AHR_INGEST_IN_SEATED) != 0, eff_hw, hl, hr)
    if (flags & AHR_INGEST_HMD_OK_ALL_F) == 0:
        ahr.u8[AHR_U_LIVE_UPRIGHT_NOW] = 0
        ahr.u8[AHR_U_BG_FUSION_ACTIVE] = 0
        ahr.last_step[:] = 0.0
        ahr.i64[AHR_I_LAST_MHE_NS] = 0
        return 0
    last_mhe = int(ahr.i64[AHR_I_LAST_MHE_NS])
    if last_mhe == 0:
        ahr.i64[AHR_I_LAST_MHE_NS] = now_ns
        ahr.last_step[:] = 0.0
    else:
        dm = _cl((now_ns - last_mhe) * 1e-9, 0.0, 0.25)
        ahr.i64[AHR_I_LAST_MHE_NS] = now_ns
        ahr_step_mhe_dt_njit(ahr, dm)
    last_stand = int(ahr.i64[AHR_I_LAST_STAND_NS])
    dt_st = 0.005 if last_stand == 0 else _cl((now_ns - last_stand) * 1e-9, 0.0, 0.25)
    ahr.i64[AHR_I_LAST_STAND_NS] = now_ns
    do5 = (flags & AHR_INGEST_DO5) != 0
    if do5:
        ahr.i64[AHR_I_LAST_5HZ_NS] = now_ns
        if not hw:
            for j in range(4):
                ahr.phys_q9[1, j] = ahr.phys_q9[0, j]
        for s, ok in ((7, hl), (8, hr)):
            if not (ok and _finq4(ahr.phys_q9[s, 0], ahr.phys_q9[s, 1], ahr.phys_q9[s, 2], ahr.phys_q9[s, 3])):
                ahr.phys_q9[s, 0], ahr.phys_q9[s, 1], ahr.phys_q9[s, 2], ahr.phys_q9[s, 3] = 1.0, 0.0, 0.0, 0.0
        for row, pok, rok in ((1, l_hand_pos_ok, l_hand_rot_ok), (2, r_hand_pos_ok, r_hand_rot_ok)):
            if not (pok and _finv3(ahr.nat_pq[row, 0], ahr.nat_pq[row, 1], ahr.nat_pq[row, 2])):
                ahr.nat_pq[row, 0], ahr.nat_pq[row, 1], ahr.nat_pq[row, 2] = ahr.nat_pq[0, 0], ahr.nat_pq[0, 1], ahr.nat_pq[0, 2]
            if not (pok and rok and _finq4(ahr.nat_pq[row, 3], ahr.nat_pq[row, 4], ahr.nat_pq[row, 5], ahr.nat_pq[row, 6])):
                ahr.nat_pq[row, 3], ahr.nat_pq[row, 4], ahr.nat_pq[row, 5], ahr.nat_pq[row, 6] = 1.0, 0.0, 0.0, 0.0
    last_25 = int(ahr.i64[AHR_I_LAST_25HZ_NS])
    do25 = otpe_svf_valid and (last_25 == 0 or (now_ns - last_25) >= 39_000_000)
    if do25:
        ahr.i64[AHR_I_LAST_25HZ_NS] = now_ns
    drop_mask = int(ahr.i64[AHR_I_OPTICAL_6DOF_MASK]) | (untrusted_pol_mask if do25 else 0)
    return _ingest_tail_njit(
        ahr, dt_st, dt_st, True, do5, do25,
        otpe_expected_eye_height_m,
        otpe_a_f, otpe_k_f, otpe_ah_f, otpe_r_adj81,
        otpe_a_com_ch, otpe_k_com_ch, otpe_ah_com,
        otpe_com_valid, otpe_hmd_omega_deg_s, otpe_svf_usable_mask,
        drop_mask, frame_idx,
        use_posture, ps_f64, ps_i64, ps_u8,
    )


@njit(nogil=True, cache=True)
def ahr_ingest_post_seated_njit(
    ahr: AhrState,
    flags: int,
    hw: bool, hl: bool, hr: bool,
    l_hand_pos_ok: bool, l_hand_rot_ok: bool,
    r_hand_pos_ok: bool, r_hand_rot_ok: bool,
    otpe_svf_valid: bool,
    otpe_a_f: np.ndarray, otpe_k_f: np.ndarray, otpe_ah_f: np.ndarray, otpe_r_adj81: np.ndarray,
    otpe_a_com_ch: np.ndarray, otpe_k_com_ch: np.ndarray, otpe_ah_com: np.ndarray,
    otpe_com_valid: bool, otpe_hmd_omega_deg_s: float, otpe_svf_usable_mask: int,
    otpe_expected_eye_height_m: float,
    untrusted_pol_mask: int,
    now_ns: int,
    frame_idx: int,
) -> int:
    return _ahr_ingest_post_seated_core_njit(
        ahr, flags, hw, hl, hr, l_hand_pos_ok, l_hand_rot_ok, r_hand_pos_ok, r_hand_rot_ok,
        otpe_svf_valid, otpe_a_f, otpe_k_f, otpe_ah_f, otpe_r_adj81,
        otpe_a_com_ch, otpe_k_com_ch, otpe_ah_com,
        otpe_com_valid, otpe_hmd_omega_deg_s, otpe_svf_usable_mask,
        otpe_expected_eye_height_m, untrusted_pol_mask, now_ns, frame_idx,
        False, ahr.f64, ahr.i64, ahr.u8,
    )


# -- Inference Prepare & Finish @njit(nogil=True, cache=True) kernels -------
@njit(nogil=True, cache=True)
def ahr_prepare_infer_njit(
    ahr: AhrState,
    expected_eye_height_m: float,
    allow_stationary_skip: bool,
    ws_q: np.ndarray,
    ws_v: np.ndarray,
    meta_i64: np.ndarray,
) -> int:
    """Prepare TinyOri 5 Hz workspace, apply exact posture/off-head/stationary gates, compute FNV-1a64.

    Populates meta_i64[0..5] = (eff_t, drop_mask_bits, reset_epoch, recenter_epoch, eq_epoch, ws_crc64_i64).
    Returns 1 if inference is needed, 0 if skipped or paused.
    """
    meta_i64[AHR_META_EFF_T] = 0
    if (
        (ahr.u8[AHR_U_ENABLED] == 0)
        or (ahr.u8[AHR_U_PAUSED_CALIB] != 0)
        or (ahr.u8[AHR_U_PAUSED_TRACK] != 0)
        or (ahr.u8[AHR_U_HMD_STABILIZING] != 0)
        or (int(ahr.i64[AHR_I_RING5_N]) < MIN_5HZ_FRAMES)
    ):
        return 0
    t_len = int(ahr.i64[AHR_I_RING5_N])
    w5 = int(ahr.i64[AHR_I_RING5_W])
    n25 = int(ahr.i64[AHR_I_RING25_N])
    w25 = int(ahr.i64[AHR_I_RING25_W])
    s5 = (w5 - t_len) % RING_5HZ_CAP
    now_s = float(ahr.i64[AHR_I_MONO_5HZ]) * SAMPLE_DT_5
    dw = ahr.u8[AHR_U_HAS_WAIST] == 0
    dl = ahr.u8[AHR_U_HAS_LEFT_ARM] == 0
    dr = ahr.u8[AHR_U_HAS_RIGHT_ARM] == 0
    stand_clk = ahr.f64[AHR_F_STAND_SEEN_CLK]
    t_up = max(0.0, now_s - stand_clk) if (not math.isnan(stand_clk)) else 999.0
    if n25 >= 25:
        up_f = _upright_ema_ring25_njit(ahr.ring_up, w25, n25)
    else:
        up_f = _estimate_upright_5hz_njit(ahr.ring_q5, ahr.ring_v5, s5, t_len, ahr.stand_st[0], expected_eye_height_m)
    en25 = n25
    if (not math.isnan(stand_clk)) and t_up <= 30.0 and n25 >= 150:
        p25 = int((t_up + 2.0) * 25.0)
        if p25 > n25:
            p25 = n25
        if 150 <= p25 < n25:
            tu = _count_ring_bool_tail(ahr.ring_up, w25, p25, RING_25HZ_CAP) / float(p25)
            if tu >= 0.70:
                en25 = p25
    s25 = (w25 - en25) % RING_25HZ_CAP
    off_h = _is_hmd_off_head_ring_njit(ahr.ring_q5, ahr.ring_v5, s5, t_len, ahr.ring_af, ahr.ring_ahf, s25, en25)
    if up_f < UPRIGHT_FRAC_MIN or off_h:
        ahr.u8[AHR_U_LAST_HMD_OFF_HEAD] = 1 if off_h else 0
        ahr.f64[AHR_F_LAST_UP_FRAC] = 0.0 if off_h else up_f
        ahr.u8[AHR_U_LAST_SVF_BAND_OK] = 0
        ahr.f64[AHR_F_LAST_INFER_MS] = 0.0
        ahr.target_deg[:] = ahr.online_deg
        _pub_ctrl_njit(ahr, True)
        _pub_coup_flags_njit(ahr, False, ahr.u8[AHR_U_CAL_LOCKED] != 0, True, False, False)
        return 0
    if allow_stationary_skip and (ahr.u8[AHR_U_HAS_EVAL] != 0) and (ahr.u8[AHR_U_MOTION_SINCE_INFER] == 0):
        ahr.u8[AHR_U_LAST_HMD_OFF_HEAD] = 0
        ahr.f64[AHR_F_LAST_UP_FRAC] = up_f
        ahr.f64[AHR_F_LAST_INFER_MS] = 0.0
        ahr.target_deg[:] = ahr.online_deg
        _pub_ctrl_njit(ahr, True)
        _pub_coup_flags_njit(
            ahr,
            ahr.u8[AHR_U_LAST_SVF_BAND_OK] != 0,
            ahr.u8[AHR_U_CAL_LOCKED] != 0,
            (ahr.u8[AHR_U_RECENT_POSTURE_HOLD] != 0) or (up_f < UPRIGHT_FRAC_MIN),
            ahr.u8[AHR_U_COUP_SIDEWAYS_GAZE] != 0,
            True,
        )
        return 0
    eff_t = t_len
    o5 = 0
    if (not math.isnan(stand_clk)) and ahr.f64[AHR_F_LAST_NON_UP_DUR_S] >= 75.0 and t_up < RING_5HZ_CAP * SAMPLE_DT_5:
        p5 = int((t_up + 2.0) * 5.0)
        if p5 > t_len:
            p5 = t_len
        if 30 <= p5 < t_len:
            o5 = t_len - p5
            eff_t = p5
    s5_eff = s5 + o5
    if s5_eff >= RING_5HZ_CAP:
        s5_eff -= RING_5HZ_CAP
    for i in range(eff_t):
        r = s5_eff + i
        if r >= RING_5HZ_CAP:
            r -= RING_5HZ_CAP
        qo = i * 36
        for j in range(36):
            ws_q[qo + j] = ahr.ring_q5[r, j]
        vo = i * 21
        for j in range(21):
            ws_v[vo + j] = ahr.ring_v5[r, j]
    drop_mask_bits = (2 if dw else 0) | (128 if dl else 0) | (256 if dr else 0)
    crc64_u = fnv1a64_ws_njit(ws_q, ws_v, eff_t)
    crc64_i = np.int64(crc64_u)
    meta_i64[AHR_META_EFF_T] = eff_t
    meta_i64[AHR_META_DROP_MASK_BITS] = drop_mask_bits
    meta_i64[AHR_META_RESET_EPOCH] = ahr.i64[AHR_I_RESET_EPOCH]
    meta_i64[AHR_META_RECENTER_EPOCH] = ahr.i64[AHR_I_RECENTER_EPOCH]
    meta_i64[AHR_META_EQ_EPOCH] = ahr.i64[AHR_I_EQ_EPOCH]
    meta_i64[AHR_META_WS_CRC64] = crc64_i
    ahr.i64[AHR_I_PREP_EFF_T] = eff_t
    ahr.i64[AHR_I_PREP_EN25] = en25
    ahr.i64[AHR_I_PREP_DMASK_BITS] = drop_mask_bits
    ahr.i64[AHR_I_PREP_WS_CRC64] = crc64_i
    ahr.f64[AHR_F_PREP_UP_F] = up_f
    ahr.f64[AHR_F_PREP_T_UP] = t_up
    ahr.f64[AHR_F_PREP_NOW_S] = now_s
    return 1


@njit(nogil=True, cache=True)
def _ahr_finish_infer_core_njit(
    ahr: AhrState,
    otpe_eu6: np.ndarray,
    otpe_uch3: np.ndarray,
    otpe_all_green: bool,
    ori_obs9: np.ndarray,
    ori_zf9: np.ndarray,
    ori_mzf9: np.ndarray,
    ori_rsig8: np.ndarray,
    ori_rooms: float,
    ori_act9: np.ndarray,
    ws_q: np.ndarray,
    ws_v: np.ndarray,
    eff_t: int,
    en25: int,
    up_f: float,
    t_up: float,
    now_s: float,
    infer_ms: float,
    has_yc: bool,
    om_yc_rad7: np.ndarray,
) -> bool:
    """Finish TinyOri + SVF4 factor graph fusion cycle and publish control/coupling state.

    When ``has_yc`` is True, shifts raw SVF4/CoM observations into the post-``om_yaw_comp``
    residual frame (``d_ch - yc[2]``, ``d_e - (yc[c] - yc[p])``) so downstream
    ``eff_yaw = ahr.applied + yc`` never double-counts ``om_yaw_comp``.

    Returns True if caller should invoke seated_drift_feed_svf using
    (ahr.svf_obs, ahr.b9[AHR_B_SVF_MASK], ahr.svf_ni, ahr.f64[AHR_F_SVF_CH_INFO]).
    """
    ahr.u8[AHR_U_LAST_HMD_OFF_HEAD] = 0
    if ahr.u8[AHR_U_RECENT_POSTURE_HOLD] != 0:
        return False
    dw = ahr.u8[AHR_U_HAS_WAIST] == 0
    dl = ahr.u8[AHR_U_HAS_LEFT_ARM] == 0
    dr = ahr.u8[AHR_U_HAS_RIGHT_ARM] == 0
    opt = int(ahr.i64[AHR_I_OPTICAL_6DOF_MASK])
    w25 = int(ahr.i64[AHR_I_RING25_W])
    s25 = (w25 - en25) % RING_25HZ_CAP
    if en25 >= 25:
        mb = np.zeros(en25, dtype=np.bool_)
        tst_ac, umb = _burst_trimmed_mask_ring_njit(en25, s25, ahr.ring_af, ahr.ring_up, mb)
        de, ie, re_, dch, ich = _compute_raw_edge_yaws_ring_njit(
            en25, s25, ahr.ring_af, ahr.ring_kf, ahr.ring_ahf,
            ahr.ring_up, umb, mb, ahr.ring_wh, ahr.ring_fwd, ahr.ring_sm,
            otpe_eu6, otpe_uch3, dw, dl, dr,
        )
        cok, cth, cinf, cr = _compute_raw_chest_com_yaw_ring_njit(
            en25, s25, ahr.ring_up, umb, mb, ahr.ring_com_ok, ahr.ring_wh, ahr.ring_sm,
            ahr.ring_acom, ahr.ring_kcom, ahr.ring_ahcom, otpe_uch3,
        )
        has_raw = True
        if has_yc:
            yc2 = om_yc_rad7[2]
            if math.isfinite(yc2) and yc2 != 0.0:
                dch = _wr(dch - yc2)
                if cok:
                    cth = _wr(cth - yc2)
            for e in range(9):
                p, c = _E_PAR[e], _E_CHI[e]
                yp = om_yc_rad7[p] if (p < 7 and math.isfinite(om_yc_rad7[p])) else 0.0
                yc_ = om_yc_rad7[c] if (c < 7 and math.isfinite(om_yc_rad7[c])) else 0.0
                dyc = yc_ - yp
                if dyc != 0.0:
                    de[e] = _wr(de[e] - dyc)
    else:
        de, ie, re_ = np.zeros(9), np.zeros(9), np.zeros(9)
        tst_ac = cth = cinf = cr = dch = ich = 0.0
        has_raw = cok = False
    in_cal = (
        (ahr.u8[AHR_U_CAL_LOCKED_MOUNT_ONLY] == 0)
        and (ahr.u8[AHR_U_CALIBRATED_MOUNTING_MODE] == 0)
        and (ahr.f64[AHR_F_ELAPSED_SINCE_RESET_S] <= CAL_WINDOW_MAX_S)
    )
    cal_locked = ahr.u8[AHR_U_CAL_LOCKED] != 0
    cal_ch_locked = ahr.u8[AHR_U_CAL_CH_LOCKED] != 0
    cal_el = ahr.b9[AHR_B_CAL_EDGE_LOCKED]
    if in_cal and has_raw and (0.20 <= tst_ac <= 1.25):
        cal_n25 = int(ahr.i64[AHR_I_CAL_N25_LOCKED])
        init_c = (not cal_locked) and en25 >= 250 and up_f >= UPRIGHT_FRAC_MIN
        cref = cal_locked and cal_n25 < 650 and en25 >= cal_n25 + 100
        need_miss = False
        if cal_locked:
            if not cal_ch_locked:
                need_miss = True
            else:
                for e in range(9):
                    if _eact(e, dw, dl, dr) and (not cal_el[e]):
                        need_miss = True
                        break
        if init_c or cref or need_miss:
            for e in range(9):
                if _eact(e, dw, dl, dr) and (init_c or cref or (not cal_el[e])) and ie[e] >= MIN_EDGE_INFO:
                    ahr.cal_edge_yaw[e] = de[e]
                    ahr.cal_edge_info[e] = ie[e]
                    cal_el[e] = True
            if (init_c or cref or (not cal_ch_locked)) and ich >= 90.0:
                ahr.f64[AHR_F_CAL_CH_YAW] = 0.0
                ahr.f64[AHR_F_CAL_CH_INFO] = ich
                ahr.u8[AHR_U_CAL_CH_LOCKED] = 1
                cal_ch_locked = True
            if init_c or cref:
                ahr.f64[AHR_F_CAL_AC_RMS] = tst_ac
                ahr.u8[AHR_U_CAL_LOCKED] = 1
                ahr.i64[AHR_I_CAL_N25_LOCKED] = en25
                cal_locked = True
    elif not in_cal:
        for e in (0, 1, 2, 3, 4, 5, 8):
            if not cal_el[e]:
                ahr.cal_edge_yaw[e] = 0.0
                ahr.cal_edge_info[e] = 1000.0
                cal_el[e] = True
        if not cal_ch_locked:
            ahr.f64[AHR_F_CAL_CH_YAW] = 0.0
            ahr.f64[AHR_F_CAL_CH_INFO] = 1000.0
            ahr.u8[AHR_U_CAL_CH_LOCKED] = 1
            cal_ch_locked = True
        if not cal_locked:
            ahr.f64[AHR_F_CAL_AC_RMS] = 0.50
            ahr.u8[AHR_U_CAL_LOCKED] = 1
            cal_locked = True
    if has_raw:
        (
            svf_cor, svf_mask, svf_ni, svf_ch_info, _svf_up, svf_mean_r, svf_tst_ac,
            svf_tni, svf_eok, svf_dnet, svf_ecal, svf_etst, svf_er, svf_cal_ch_info,
            svf_cok, _svf_cdeg, _svf_cinf, svf_cr,
        ) = solve_svf4_factor_graph_njit(
            de, ie, re_, 9, dch, ich,
            cal_locked, cal_el, ahr.cal_edge_yaw, ahr.cal_edge_info,
            cal_ch_locked, ahr.f64[AHR_F_CAL_CH_YAW], ahr.f64[AHR_F_CAL_CH_INFO],
            up_f, tst_ac, dw, dl, dr, cth, cinf, cr, cok,
            in_cal,
        )
        svf_graph_solved = True
    else:
        svf_cor, svf_mask, svf_ni, svf_tni = np.zeros(9), np.zeros(9, dtype=np.bool_), np.zeros(9), np.zeros(9)
        svf_eok = np.zeros(9, dtype=np.bool_)
        svf_dnet, svf_ecal, svf_etst, svf_er = np.zeros(9), np.zeros(9), np.zeros(9), np.zeros(9)
        svf_ch_info = svf_mean_r = svf_tst_ac = svf_cal_ch_info = svf_cr = 0.0
        svf_cok = svf_graph_solved = False
    gaze_w = _has_sideways_gaze_njit(ws_q, ws_v, eff_t, ahr.online_deg[2])
    eff_cal = ahr.f64[AHR_F_CAL_AC_RMS] if cal_locked else svf_tst_ac
    band_act = (0.20 <= eff_cal <= 1.25) and (0.20 <= svf_tst_ac <= 1.25) and (svf_mean_r >= 0.85)
    eopp = np.zeros(9, dtype=np.bool_)
    _update_veto_and_oppose_njit(
        band_act, svf_cor, svf_mask, svf_ni, svf_ch_info, svf_eok, svf_dnet,
        ori_obs9, gaze_w, dw, dl, dr, now_s, ahr.veto_clk, eopp,
    )
    rec_veto = np.empty(9, dtype=np.bool_)
    for k in range(9):
        rec_veto[k] = (now_s - ahr.veto_clk[k]) <= 90.0
    _fo, fus_safe, _ms, svf_band_ok = fuse_unified_factor_graph_njit(
        svf_cor, svf_mask, svf_ni, svf_tni, svf_ch_info, svf_cal_ch_info, svf_mean_r, svf_graph_solved,
        svf_eok, svf_dnet, svf_ecal, svf_etst, svf_er, svf_cok, svf_cr,
        ori_obs9, ori_zf9, ori_mzf9, ori_rsig8, ori_rooms, ori_act9,
        up_f, eff_cal, svf_tst_ac, cal_locked, rec_veto, t_up, eopp,
        dw, dl, dr, ahr.online_deg, gaze_w, otpe_all_green,
    )
    if dl:
        fus_safe[7] = 0.0
    if dr:
        fus_safe[8] = 0.0
    if dw:
        fus_safe[1] = fus_safe[0]
    if opt != 0:
        for k in range(9):
            if (opt & (1 << k)) != 0:
                fus_safe[k] = 0.0
    burst = ahr.b9[AHR_B_BURST]
    burst[:] = False
    if cal_locked and svf_band_ok:
        for k in range(9):
            ni_k = max(svf_ni[k], svf_ch_info) if k == 2 else svf_ni[k]
            tni_k = max(svf_tni[k], svf_ch_info) if k == 2 else svf_tni[k]
            conf_svf = _smoothstep_njit(300.0, 440.0, ni_k) * _smoothstep_njit(280.0, 420.0, tni_k)
            burst[k] = ((opt & (1 << k)) == 0) and svf_mask[k] and (conf_svf > 0.0)
        if dw:
            burst[1] = burst[0]
        if dl:
            burst[7] = False
        if dr:
            burst[8] = False
        if opt != 0:
            for k in range(9):
                if (opt & (1 << k)) != 0:
                    burst[k] = False
    for k in range(9):
        ahr.ori_obs[k] = ori_obs9[k]
        ahr.svf_obs[k] = svf_cor[k]
        ahr.b9[AHR_B_SVF_MASK, k] = svf_mask[k]
        ahr.svf_ni[k] = svf_ni[k]
        ahr.svf_tni[k] = svf_tni[k]
        ahr.target_deg[k] = fus_safe[k]
    _pub_ctrl_njit(ahr, False)
    ahr.f64[AHR_F_LAST_UP_FRAC] = up_f
    ahr.u8[AHR_U_LAST_SVF_BAND_OK] = 1 if svf_band_ok else 0
    ahr.f64[AHR_F_LAST_INFER_MS] = infer_ms
    ahr.u8[AHR_U_HAS_EVAL] = 1
    ahr.u8[AHR_U_MOTION_SINCE_INFER] = 0
    ahr.f64[AHR_F_SVF_CH_INFO] = svf_ch_info
    _pub_coup_flags_njit(
        ahr, svf_band_ok, cal_locked,
        (ahr.u8[AHR_U_RECENT_POSTURE_HOLD] != 0) or (up_f < UPRIGHT_FRAC_MIN),
        gaze_w, True,
    )
    return (
        (ahr.u8[AHR_U_SEATED_DRIFT_ENABLED] != 0)
        and (ahr.u8[AHR_U_HMD_STABILIZING] == 0)
        and cal_locked
        and svf_band_ok
        and svf_graph_solved
        and (up_f >= UPRIGHT_FRAC_MIN)
    )


@njit(nogil=True, cache=True)
def ahr_finish_infer_njit(
    ahr: AhrState,
    otpe_eu6: np.ndarray,
    otpe_uch3: np.ndarray,
    otpe_all_green: bool,
    ori_obs9: np.ndarray,
    ori_zf9: np.ndarray,
    ori_mzf9: np.ndarray,
    ori_rsig8: np.ndarray,
    ori_rooms: float,
    ori_act9: np.ndarray,
    ws_q: np.ndarray,
    ws_v: np.ndarray,
    eff_t: int,
    en25: int,
    up_f: float,
    t_up: float,
    now_s: float,
    infer_ms: float,
) -> bool:
    return _ahr_finish_infer_core_njit(
        ahr, otpe_eu6, otpe_uch3, otpe_all_green,
        ori_obs9, ori_zf9, ori_mzf9, ori_rsig8, ori_rooms, ori_act9,
        ws_q, ws_v, eff_t, en25, up_f, t_up, now_s, infer_ms,
        False, ahr.down_y7,
    )


@njit(nogil=True, cache=True)
def ahr_finish_infer_yc_njit(
    ahr: AhrState,
    otpe_eu6: np.ndarray,
    otpe_uch3: np.ndarray,
    otpe_all_green: bool,
    ori_obs9: np.ndarray,
    ori_zf9: np.ndarray,
    ori_mzf9: np.ndarray,
    ori_rsig8: np.ndarray,
    ori_rooms: float,
    ori_act9: np.ndarray,
    ws_q: np.ndarray,
    ws_v: np.ndarray,
    eff_t: int,
    en25: int,
    up_f: float,
    t_up: float,
    now_s: float,
    infer_ms: float,
    om_yc_rad7: np.ndarray,
) -> bool:
    return _ahr_finish_infer_core_njit(
        ahr, otpe_eu6, otpe_uch3, otpe_all_green,
        ori_obs9, ori_zf9, ori_mzf9, ori_rsig8, ori_rooms, ori_act9,
        ws_q, ws_v, eff_t, en25, up_f, t_up, now_s, infer_ms,
        True, om_yc_rad7,
    )


# -- BgRef Fusion & Downstream Apply @njit(nogil=True, cache=True) kernels --
@njit(nogil=True, cache=True)
def _step_bg_solve_njit(psi, obs, sig, me, ot_me, lsp, sni, tpub: float, now: float, bok: bool, al: bool, ar: bool, hw: bool, opt: int, on, stp, bg, bgt, bga, arma, adeg, vectors, matrices, has_yc: bool, om_yc_rad7) -> int:
    eff_me = np.empty(9, dtype=np.float64)
    aeig = False
    for k in range(9):
        bm = me[k] if math.isfinite(me[k]) else 0.0
        om = ot_me[k] if math.isfinite(ot_me[k]) else 0.0
        ev = bm if bm >= om else om
        eff_me[k] = ev
        if bok and ev > 1e-6:
            aeig = True
    tem = max(eff_me[0], max(eff_me[1], eff_me[8]))
    w_strap = np.ones(9, dtype=np.float64)
    any_a = False
    for k in range(9):
        if (opt & (1 << k)) != 0:
            ok = False
        elif k < 7:
            if aeig:
                node_me = tem if k <= 2 else (eff_me[k - 1] if k <= 4 else min(eff_me[k - 3], eff_me[k - 1]))
                w_strap[k] = _smoothstep_njit(BG_STRAP_ME_LO, GREEN_MIN_EIG_BG, node_me)
            wk = w_strap[k]
            obs_ok = (obs[k] == OBS_OBSERVED) or (wk >= 1.0 and obs[k] == OBS_BRIDGED and math.isfinite(sig[k]) and sig[k] <= 12.0)
            ok = bok and (k != 1 or hw) and (wk > 1e-6) and math.isfinite(psi[k]) and obs_ok
        else:
            ok = al if k == 7 else ar
        bga[k] = ok
        any_a = any_a or ok
    if not any_a:
        return 0
    ld, q_diag, sqrt_q, res, rhs, sol = vectors[0], vectors[1], vectors[2], vectors[3], vectors[4], vectors[5]
    lsm2, lpr2 = matrices[0], matrices[1]
    lsm2.fill(0.0)
    lsp2 = lsp[:81].reshape((9, 9))
    for k in range(9):
        lr = BG_L_FLOOR + 0.15 * max(0.0, _f0(sni[k]))
        ld[k] = (0.0 if bga[k] else BG_L_FLOOR) if k >= 7 else ((BG_L_CAP * lr) / (BG_L_CAP + lr))
        sk = math.sqrt(w_strap[k]) if bga[k] else 0.0
        for j in range(9):
            if bga[k] and bga[j] and (k == j or (k < 7 and j < 7)) and math.isfinite(lsp2[k, j] + lsp2[j, k]):
                lsm2[k, j] = sk * math.sqrt(w_strap[j]) * 0.5 * (lsp2[k, j] + lsp2[j, k])
    dts = max(0.0, now - tpub) if math.isfinite(tpub) else 0.0
    if dts <= 1e-9:
        lpr2[:, :] = lsm2
    else:
        q_diag.fill(BG_Q_PROP_VAR_PER_S * dts)
        _woodbury_predict(lsm2.ravel(), q_diag, lpr2.ravel(), sqrt_q, matrices[2:])
    for i in range(9):
        for j in range(9):
            if (not bga[i]) or (not bga[j]) or ((i >= 7 or j >= 7) and i != j):
                lpr2[i, j] = 0.0
    for k in (7, 8):
        if bga[k] and ((not math.isfinite(lpr2[k, k])) or lpr2[k, k] <= 1e-9):
            bga[k], ld[k], lpr2[k, k] = False, BG_L_FLOOR, 0.0
        if bga[k]:
            arma[k - 7] = True
            okv = _f0(on[k])
            if okv != 0.0:
                bg[k] = _wd(_f0(bg[k]) + okv)
                on[k] = 0.0
                stp[k] = 0.0
                if math.isfinite(bgt[k]):
                    bgt[k] = _wd(bgt[k] + okv)
    # The Woodbury scratch is free once lpr2 holds the prediction.
    lsym, lm = matrices[2], matrices[4]
    for i in range(9):
        if bga[i]:
            psi_i = psi[i]
            if has_yc and i < 7 and math.isfinite(om_yc_rad7[i]) and om_yc_rad7[i] != 0.0:
                psi_i = _wd(psi_i - om_yc_rad7[i] * RAD_TO_DEG)
            res[i] = _wr((psi_i - _f0(on[i])) * DEG_TO_RAD)
        else:
            res[i] = 0.0
        for j in range(9):
            lsym[i, j] = 0.5 * (lpr2[i, j] + lpr2[j, i])
    np.dot(lsym, res, rhs)
    for i in range(9):
        lsym[i, i] += ld[i]
    # The Cholesky solve overwrites lm and sol, including its non-finite fallback.
    if not solve_spd_cholesky(9, lsym.ravel(), rhs, sol, lm.ravel(), 1e-12):
        return -1
    for k in range(9):
        if bga[k] and math.isfinite(sol[k]):
            rdt, okv, ca = _wd(sol[k] * RAD_TO_DEG), _f0(on[k]), _f0(adeg[k])
            if k < 7 and abs(ca) > 1.5 and abs(_wd(okv + rdt)) < 0.15:
                bgt[k] = _f0(bg[k]) if (w_strap[k] < 1.0 or obs[k] != OBS_OBSERVED or (not math.isfinite(sig[k])) or sig[k] > 4.0) else _wd((0.15 if ca >= 0.0 else -0.15) - okv)
            else:
                bgt[k] = rdt
    return 1


@njit(nogil=True, cache=True)
def _step_bg_slew_njit(
    dt_c: float, on, stp, bg, bgt, bga, arma, adeg, arad, ctgt, tgt, bst,
    bg_obs, bg_sig, gaze_act: bool, opt: int, hw: bool, hl: bool, hr: bool,
    sig_arm_l: float, sig_arm_r: float,
    w_pers_l: float, w_pers_r: float,
) -> None:
    alpha = 1.0 - math.exp(-dt_c / 2.0)
    inv_sig_span = 1.0 / (ARM_SLEW_SIG_HI_DEG - ARM_SLEW_SIG_LO_DEG)
    inv_z_span = 1.0 / (ARM_SLEW_Z_HI - ARM_SLEW_Z_LO)
    for k in range(9):
        so, stp[k] = _f0(stp[k]), 0.0
        if bga[k] and math.isfinite(bgt[k]):
            cur = _f0(bg[k])
            if k >= 7:
                sig_now = sig_arm_l if k == 7 else sig_arm_r
                w_pers = w_pers_l if k == 7 else w_pers_r
                if math.isfinite(sig_now + w_pers):
                    err = _wd(bgt[k] - cur)
                    aerr = abs(err)
                    ts = _cl((ARM_SLEW_SIG_HI_DEG - sig_now) * inv_sig_span, 0.0, 1.0)
                    c_sig = ts * ts * (3.0 - 2.0 * ts)
                    z = aerr / max(sig_now, 3.5)
                    tz = _cl((z - ARM_SLEW_Z_LO) * inv_z_span, 0.0, 1.0)
                    c_z = tz * tz * (3.0 - 2.0 * tz)
                    gain = w_pers + ARM_SLEW_BOOST_MAX * c_sig * c_z
                    slew_rate = 0.5 * gain
                    tau_slew = 2.0 / max(1.0, gain)
                    alpha_arm = 1.0 - math.exp(-dt_c / tau_slew)
                    arm_lim = slew_rate * dt_c
                    step_arm = _cl(alpha_arm * err, -arm_lim, arm_lim)
                    step_arm = _cl(step_arm, min(0.0, -arm_lim - so), max(0.0, arm_lim - so))
                    nxt = _wd(cur + step_arm)
                    if math.isfinite(nxt):
                        bg[k] = nxt
                    continue
            err_k = abs(_wd(bgt[k] - cur))
            if (not gaze_act) and (int(bg_obs[k]) == OBS_OBSERVED) and math.isfinite(bg_sig[k]):
                conf_k = _smoothstep_njit(5.0, 2.5, bg_sig[k])
                mag_k = _smoothstep_njit(4.0, 10.0, err_k)
                z_k = _smoothstep_njit(2.0, 4.0, err_k / max(bg_sig[k], 1.0))
                rate_k = MAX_SLEW_DEG_PER_S + 1.25 * conf_k * mag_k * z_k
            else:
                rate_k = MAX_SLEW_DEG_PER_S
            lim = rate_k * dt_c
            nlim = rate_k * dt_c
            nxt = _wd(cur + _cl(_cl(_wd(bgt[k] - cur) * alpha, -lim, lim), min(0.0, -nlim - so), max(0.0, nlim - so)))
            if math.isfinite(nxt):
                bg[k] = nxt
    if not hw:
        bg[1] = bg[0]
    if not hl:
        bg[7] = bgt[7] = 0.0
        bga[7] = arma[0] = False
    if not hr:
        bg[8] = bgt[8] = 0.0
        bga[8] = arma[1] = False
    _recompute_combined_njit(on, stp, bg, bgt, bga, arma, adeg, arad, ctgt, tgt, bst, opt, hl, hr, True, True)


@njit(nogil=True, cache=True)
def _ahr_step_bg_fusion_core_njit(
    ahr: AhrState,
    bg_valid: bool,
    bg_rc: int,
    bg_seq: int,
    bg_arm_mask: int,
    bg_tpub_sec: float,
    bg_psi9: np.ndarray,
    bg_obs9: np.ndarray,
    bg_sig9: np.ndarray,
    bg_me9: np.ndarray,
    ot_me9: np.ndarray,
    bg_lsp81: np.ndarray,
    now_sec: float,
    dt_s: float,
    expected_rc: int,
    has_yc: bool,
    om_yc_rad7: np.ndarray,
) -> bool:
    cur_rc = int(ahr.i64[AHR_I_CURRENT_RC])
    if (not bg_valid) or bg_rc != cur_rc or bg_rc != expected_rc:
        _clear_arm_persist_njit(ahr, True, True)
        _deact_bg_njit(ahr)
        return False
    if (not math.isfinite(now_sec + dt_s)) or dt_s <= 0.0:
        _deact_bg_njit(ahr)
        return False
    dt_c = _cl(dt_s, 0.0, 0.25)
    psi_ch = bg_psi9[2]
    yc2_deg = (om_yc_rad7[2] * RAD_TO_DEG) if (has_yc and math.isfinite(om_yc_rad7[2])) else 0.0
    psi_ch_eff = _wd(psi_ch - yc2_deg) if yc2_deg != 0.0 else psi_ch
    lhy = ahr.f64[AHR_F_LAST_HMD_YAW]
    lcy = ahr.f64[AHR_F_LAST_CH_RAW_YAW]
    if bg_obs9[2] > OBS_UNOBSERVABLE and math.isfinite(psi_ch_eff + lhy + lcy):
        bg_gaze = abs(_wd(lhy - (lcy + psi_ch_eff))) > BG_GAZE_THRESH_DEG
    else:
        bg_gaze = ahr.u8[AHR_U_LIVE_GAZE_ACT] != 0
    bg_hold = BG_GAZE_HOLD_S if bg_gaze else max(0.0, ahr.f64[AHR_F_BG_GAZE_HOLD] - dt_c)
    ahr.f64[AHR_F_BG_GAZE_HOLD] = bg_hold
    bg_gaze_act = bg_hold > 0.0
    ahr.u8[AHR_U_BG_GAZE_ACT] = 1 if bg_gaze_act else 0
    base_ok = (
        _is_applying_live_njit(ahr)
        and (ahr.u8[AHR_U_PAUSED_TRACK] == 0)
        and (ahr.u8[AHR_U_PAUSED_CALIB] == 0)
        and (ahr.u8[AHR_U_WAS_SEATED] == 0)
        and (ahr.u8[AHR_U_HMD_STABILIZING] == 0)
        and (ahr.u8[AHR_U_LAST_HMD_OFF_HEAD] == 0)
        and (ahr.u8[AHR_U_LIVE_UPRIGHT_NOW] != 0)
        and (ahr.f64[AHR_F_BODY_NON_UP_S] == 0.0)
        and (ahr.u8[AHR_U_RECENT_POSTURE_HOLD] == 0)
        and (ahr.u8[AHR_U_COUP_PAUSED_POSTURE] == 0)
    )
    svf_or_prewarm_mot = (ahr.u8[AHR_U_LAST_SVF_BAND_OK] != 0) or (
        (int(ahr.i64[AHR_I_RING5_N]) < MIN_5HZ_FRAMES)
        and _live_motion_ok_ring25_njit(
            ahr.ring_af, ahr.ring_up,
            int(ahr.i64[AHR_I_RING25_W]), int(ahr.i64[AHR_I_RING25_N]),
        )
    )
    bok = (
        base_ok
        and (not bg_gaze_act)
        and (ahr.f64[AHR_F_LAST_UP_FRAC] >= UPRIGHT_FRAC_MIN)
        and svf_or_prewarm_mot
    )
    aok = (
        base_ok
        and (bg_obs9[2] != OBS_UNOBSERVABLE)
        and math.isfinite(psi_ch + bg_sig9[2])
        and (bg_sig9[2] <= 15.0)
        and (abs(_wd(psi_ch_eff - ahr.applied_deg[2])) <= 35.0)
    )
    chest_lost = (
        (not math.isfinite(bg_sig9[2]))
        or (bg_sig9[2] > 15.0)
        or (
            (bg_obs9[2] != OBS_UNOBSERVABLE)
            and math.isfinite(psi_ch_eff)
            and (abs(_wd(psi_ch_eff - ahr.applied_deg[2])) > 35.0)
        )
    )
    persist_ok = base_ok and (not chest_lost)
    hl = ahr.u8[AHR_U_HAS_LEFT_ARM] != 0
    hr = ahr.u8[AHR_U_HAS_RIGHT_ARM] != 0
    hw = ahr.u8[AHR_U_HAS_WAIST] != 0
    opt = int(ahr.i64[AHR_I_OPTICAL_6DOF_MASK])

    l_elig = aok and hl and ((opt & (1 << 7)) == 0)
    r_elig = aok and hr and ((opt & (1 << 8)) == 0)
    l_pers_elig = persist_ok and hl and ((opt & (1 << 7)) == 0)
    r_pers_elig = persist_ok and hr and ((opt & (1 << 8)) == 0)
    if (not l_pers_elig) or (not r_pers_elig):
        _clear_arm_persist_njit(ahr, not l_pers_elig, not r_pers_elig)

    al = l_elig and ((bg_arm_mask & 1) != 0) and math.isfinite(bg_psi9[7] + bg_lsp81[70]) and (bg_lsp81[70] > 1e-6)
    ar = r_elig and ((bg_arm_mask & 2) != 0) and math.isfinite(bg_psi9[8] + bg_lsp81[80]) and (bg_lsp81[80] > 1e-6)

    tp_l = ahr.f64[AHR_F_ARM_TGT_TPUB_L]
    v0_l = ahr.f64[AHR_F_ARM_TGT_VAR0_L]
    pl = (
        (not al)
        and l_pers_elig
        and ahr.arm_ctrl_anchored[0]
        and math.isfinite(ahr.bg_delta_tgt[7] + tp_l + v0_l)
        and ((tp_l - now_sec) <= 5.0)
    )
    tp_r = ahr.f64[AHR_F_ARM_TGT_TPUB_R]
    v0_r = ahr.f64[AHR_F_ARM_TGT_VAR0_R]
    pr = (
        (not ar)
        and r_pers_elig
        and ahr.arm_ctrl_anchored[1]
        and math.isfinite(ahr.bg_delta_tgt[8] + tp_r + v0_r)
        and ((tp_r - now_sec) <= 5.0)
    )
    amask = (1 if al else 0) | (2 if ar else 0)
    pmask = (1 if pl else 0) | (2 if pr else 0)
    if (not bok) and amask == 0 and pmask == 0:
        _deact_bg_njit(ahr)
        return False

    if bok or amask != 0:
        ahr.f64[AHR_F_BG_FUSE_ACCUM_DT] += dt_c
        need_solve = (
            (ahr.u8[AHR_U_HAS_BG_TARGET] == 0)
            or (bg_seq != int(ahr.i64[AHR_I_LAST_BG_SEQ]))
            or (ahr.f64[AHR_F_BG_FUSE_ACCUM_DT] >= 0.019)
            or (bok != (ahr.u8[AHR_U_LAST_BG_BODY_OK] != 0))
            or (amask != int(ahr.i64[AHR_I_LAST_BG_ARM_MASK]))
        )
        if need_solve:
            ahr.f64[AHR_F_BG_FUSE_ACCUM_DT] = 0.0
            rc_s = _step_bg_solve_njit(
                bg_psi9, bg_obs9, bg_sig9, bg_me9, ot_me9, bg_lsp81, ahr.svf_ni,
                bg_tpub_sec, now_sec, bok, al, ar, hw, opt,
                ahr.online_deg, ahr.last_step, ahr.bg_delta, ahr.bg_delta_tgt,
                ahr.b9[AHR_B_BG_ANCHORED], ahr.arm_ctrl_anchored, ahr.applied_deg,
                ahr.bg_vectors, ahr.bg_matrices, has_yc, om_yc_rad7,
            )
            if rc_s <= 0:
                if pmask == 0:
                    if rc_s == 0:
                        ahr.u8[AHR_U_HAS_BG_TARGET] = 0
                        ahr.i64[AHR_I_LAST_BG_SEQ] = bg_seq
                    _clear_arm_persist_njit(ahr, True, True)
                    _deact_bg_njit(ahr)
                    return False
                ahr.b9[AHR_B_BG_ANCHORED, :] = False
                ahr.u8[AHR_U_LAST_BG_BODY_OK] = 0
                ahr.i64[AHR_I_LAST_BG_ARM_MASK] = 0
            else:
                ahr.u8[AHR_U_HAS_BG_TARGET] = 1
                ahr.i64[AHR_I_LAST_BG_SEQ] = bg_seq
                ahr.u8[AHR_U_LAST_BG_BODY_OK] = 1 if bok else 0
                ahr.i64[AHR_I_LAST_BG_ARM_MASK] = amask
                if al and ahr.b9[AHR_B_BG_ANCHORED, 7] and ahr.arm_ctrl_anchored[0] and math.isfinite(ahr.bg_delta_tgt[7]):
                    s0_l = bg_sig9[7] if (math.isfinite(bg_sig9[7]) and bg_sig9[7] > 3.5) else 3.5
                    ahr.f64[AHR_F_ARM_TGT_TPUB_L] = now_sec
                    ahr.f64[AHR_F_ARM_TGT_VAR0_L] = s0_l * s0_l
                if ar and ahr.b9[AHR_B_BG_ANCHORED, 8] and ahr.arm_ctrl_anchored[1] and math.isfinite(ahr.bg_delta_tgt[8]):
                    s0_r = bg_sig9[8] if (math.isfinite(bg_sig9[8]) and bg_sig9[8] > 3.5) else 3.5
                    ahr.f64[AHR_F_ARM_TGT_TPUB_R] = now_sec
                    ahr.f64[AHR_F_ARM_TGT_VAR0_R] = s0_r * s0_r
        else:
            if al and ahr.b9[AHR_B_BG_ANCHORED, 7] and ahr.arm_ctrl_anchored[0] and math.isfinite(ahr.bg_delta_tgt[7]):
                ahr.f64[AHR_F_ARM_TGT_TPUB_L] = now_sec
            if ar and ahr.b9[AHR_B_BG_ANCHORED, 8] and ahr.arm_ctrl_anchored[1] and math.isfinite(ahr.bg_delta_tgt[8]):
                ahr.f64[AHR_F_ARM_TGT_TPUB_R] = now_sec
    else:
        ahr.b9[AHR_B_BG_ANCHORED, 0:7] = False
        ahr.u8[AHR_U_LAST_BG_BODY_OK] = 0
        ahr.i64[AHR_I_LAST_BG_ARM_MASK] = 0
        ahr.f64[AHR_F_BG_FUSE_ACCUM_DT] = 0.0

    if pl:
        ahr.b9[AHR_B_BG_ANCHORED, 7] = True
    elif not al:
        ahr.b9[AHR_B_BG_ANCHORED, 7] = False
    if pr:
        ahr.b9[AHR_B_BG_ANCHORED, 8] = True
    elif not ar:
        ahr.b9[AHR_B_BG_ANCHORED, 8] = False

    if ahr.u8[AHR_U_HAS_BG_TARGET] == 0 and pmask == 0:
        _deact_bg_njit(ahr)
        return False

    sh2 = ARM_PERSIST_SIG_HALF_DEG * ARM_PERSIST_SIG_HALF_DEG
    q2_pers = ARM_PERSIST_Q_DEG_SQRT_S * ARM_PERSIST_Q_DEG_SQRT_S
    sig_arm_l = math.nan
    w_pers_l = 1.0
    if al or pl:
        tp_cur = ahr.f64[AHR_F_ARM_TGT_TPUB_L]
        v0_cur = ahr.f64[AHR_F_ARM_TGT_VAR0_L]
        if math.isfinite(tp_cur + v0_cur):
            dt_coast = 0.0 if al else max(0.0, now_sec - tp_cur)
            var_diff = q2_pers * dt_coast
            sig_arm_l = math.sqrt(max(0.0, v0_cur + var_diff))
            w_pers_l = sh2 / (sh2 + var_diff)
    sig_arm_r = math.nan
    w_pers_r = 1.0
    if ar or pr:
        tp_cur = ahr.f64[AHR_F_ARM_TGT_TPUB_R]
        v0_cur = ahr.f64[AHR_F_ARM_TGT_VAR0_R]
        if math.isfinite(tp_cur + v0_cur):
            dt_coast = 0.0 if ar else max(0.0, now_sec - tp_cur)
            var_diff = q2_pers * dt_coast
            sig_arm_r = math.sqrt(max(0.0, v0_cur + var_diff))
            w_pers_r = sh2 / (sh2 + var_diff)

    gaze_act = bg_gaze_act or (ahr.u8[AHR_U_LIVE_GAZE_ACT] != 0)
    _step_bg_slew_njit(
        dt_c, ahr.online_deg, ahr.last_step, ahr.bg_delta, ahr.bg_delta_tgt,
        ahr.b9[AHR_B_BG_ANCHORED], ahr.arm_ctrl_anchored,
        ahr.applied_deg, ahr.applied_rad, ahr.comb_tgt_deg,
        ahr.ctrl_target_deg, ahr.b9[AHR_B_CTRL_BURST],
        bg_obs9, bg_sig9, gaze_act,
        opt, hw, hl, hr,
        sig_arm_l, sig_arm_r, w_pers_l, w_pers_r,
    )
    ahr.u8[AHR_U_BG_FUSION_ACTIVE] = 1
    return True


@njit(nogil=True, cache=True)
def ahr_step_bg_fusion_njit(
    ahr: AhrState,
    bg_valid: bool,
    bg_rc: int,
    bg_seq: int,
    bg_arm_mask: int,
    bg_tpub_sec: float,
    bg_psi9: np.ndarray,
    bg_obs9: np.ndarray,
    bg_sig9: np.ndarray,
    bg_me9: np.ndarray,
    ot_me9: np.ndarray,
    bg_lsp81: np.ndarray,
    now_sec: float,
    dt_s: float,
    expected_rc: int,
) -> bool:
    return _ahr_step_bg_fusion_core_njit(
        ahr, bg_valid, bg_rc, bg_seq, bg_arm_mask, bg_tpub_sec,
        bg_psi9, bg_obs9, bg_sig9, bg_me9, ot_me9, bg_lsp81, now_sec, dt_s, expected_rc,
        False, ahr.down_y7,
    )


@njit(nogil=True, cache=True)
def ahr_step_bg_fusion_yc_njit(
    ahr: AhrState,
    bg_valid: bool,
    bg_rc: int,
    bg_seq: int,
    bg_arm_mask: int,
    bg_tpub_sec: float,
    bg_psi9: np.ndarray,
    bg_obs9: np.ndarray,
    bg_sig9: np.ndarray,
    bg_me9: np.ndarray,
    ot_me9: np.ndarray,
    bg_lsp81: np.ndarray,
    now_sec: float,
    dt_s: float,
    expected_rc: int,
    om_yc_rad7: np.ndarray,
) -> bool:
    return _ahr_step_bg_fusion_core_njit(
        ahr, bg_valid, bg_rc, bg_seq, bg_arm_mask, bg_tpub_sec,
        bg_psi9, bg_obs9, bg_sig9, bg_me9, ot_me9, bg_lsp81, now_sec, dt_s, expected_rc,
        True, om_yc_rad7,
    )


@njit(nogil=True, cache=True)
def _rot_bone(lr, b: int, s: int, arad, cr, cw, cy, opt: int) -> None:
    if (opt & (1 << s)) != 0 or abs(arad[s]) <= 1e-5:
        return
    if arad[s] != cr[s]:
        cr[s], cw[s], cy[s] = arad[s], math.cos(0.5 * arad[s]), math.sin(0.5 * arad[s])
    yw, yy = cw[s], cy[s]
    bw, bx, by, bz = lr[b, 0], lr[b, 1], lr[b, 2], lr[b, 3]
    tw, tx, ty, tz = yw * bw - yy * by, yw * bx + yy * bz, yw * by + yy * bw, yw * bz - yy * bx
    n2 = tw * tw + tx * tx + ty * ty + tz * tz
    inv = (1.0 / math.sqrt(n2)) if n2 > 1e-24 else 1.0
    lr[b, 0], lr[b, 1], lr[b, 2], lr[b, 3] = tw * inv, tx * inv, ty * inv, tz * inv


@njit(nogil=True, cache=True)
def _apply_downstream_bones_njit(lr, arad, cr, cw, cy, opt: int, hs: int, ws: int, dc: bool, duc: bool, lts: int, ekl: bool, rts: int, ekr: bool, lss: int, lnf: bool, rss: int, rnf: bool, lam: int, ram: int) -> None:
    for b, s, en in (
        (7, hs, True), (8, hs, True), (9, hs, True), (10, hs, True),
        (6, ws, True), (5, 2, dc), (3, 2, duc), (4, 2, duc),
        (11, lts, True), (12, rts, True), (13, lts, not ekl), (14, rts, not ekr),
        (15, lss, True), (16, rss, True),
        (17, lss, lnf), (19, lss, lnf), (18, rss, rnf), (20, rss, rnf),
    ):
        if en:
            _rot_bone(lr, b, s, arad, cr, cw, cy, opt)
    for m, s, ua, el, la, ha, ht in ((lam, 7, 25, 23, 21, 31, 33), (ram, 8, 26, 24, 22, 32, 34)):
        if m <= 0:
            continue
        if m <= 3:
            _rot_bone(lr, ua, s, arad, cr, cw, cy, opt)
        _rot_bone(lr, el, s, arad, cr, cw, cy, opt)
        if m == 1 or m == 2 or m == 4:
            _rot_bone(lr, la, s, arad, cr, cw, cy, opt)
        if m == 1:
            _rot_bone(lr, ha, s, arad, cr, cw, cy, opt)
            _rot_bone(lr, ht, s, arad, cr, cw, cy, opt)


@njit(nogil=True, cache=True)
def _copy_yaw_sincos7_njit(hw: bool, arad, cr, cw, cy, ow, oy) -> None:
    for i in range(7):
        s = 0 if (i == 1 and not hw) else i
        if arad[s] != cr[s]:
            cr[s], cw[s], cy[s] = arad[s], math.cos(0.5 * arad[s]), math.sin(0.5 * arad[s])
        ow[i], oy[i] = cw[s], cy[s]


@njit(nogil=True, cache=True)
def ahr_copy_yaw_sincos7_njit(ahr: AhrState, hw: bool, ow: np.ndarray, oy: np.ndarray) -> None:
    _copy_yaw_sincos7_njit(hw, ahr.applied_rad, ahr.cached_rad, ahr.w, ahr.y, ow, oy)


@njit(nogil=True, cache=True)
def ahr_apply_downstream_njit(
    ahr: AhrState,
    bone_local_rot: np.ndarray,
    skel_pause_tracking: bool,
    has_separate_waist: bool,
    has_uch: bool, has_ch: bool, has_wa: bool, has_hi: bool,
    has_lt: bool, has_rt: bool, has_ls: bool, has_rs: bool,
    has_lf: bool, has_rf: bool,
    ext_knee_enabled: bool,
    l_ua_present: bool, l_ua_needs_reset: bool, l_arm_from_ctrl: bool, has_lla: bool, has_lha: bool,
    r_ua_present: bool, r_ua_needs_reset: bool, r_arm_from_ctrl: bool, has_rla: bool, has_rha: bool,
) -> int:
    """Apply downstream auto-heading yaw rotations directly to bone_local_rot (65, 4) and update down_w7/down_y7.

    Returns 0 if no bones modified, 1 if modified (no upper-chest arm sync needed),
    2 if modified AND caller must run sync_upper_chest_derived_arm_bones().
    """
    if (not _is_applying_live_njit(ahr)) or skel_pause_tracking:
        return 0
    opt = int(ahr.i64[AHR_I_OPTICAL_6DOF_MASK])
    any_act = False
    for i in range(9):
        if (opt & (1 << i)) == 0 and abs(ahr.applied_rad[i]) > 1e-5:
            any_act = True
            break
    if not any_act:
        return 0
    hs = 0 if (has_hi or has_wa) else (2 if (has_ch or has_uch) else 0)
    ws = (1 if has_separate_waist else 0) if has_wa else (2 if has_ch else (0 if has_hi else (2 if has_uch else 0)))
    dc = (has_ch or has_uch) and ((opt & 4) == 0) and (abs(ahr.applied_rad[2]) > 1e-5)
    duc = dc and ((not has_uch) or (not has_ch))
    lts = 3 if has_lt else hs
    rts = 4 if has_rt else hs
    lss = 5 if has_ls else lts
    rss = 6 if has_rs else rts
    hl = ahr.u8[AHR_U_HAS_LEFT_ARM] != 0
    hr = ahr.u8[AHR_U_HAS_RIGHT_ARM] != 0
    lam = 0 if ((not l_ua_present) or (not hl) or l_ua_needs_reset) else ((4 if (not has_lla) else 5) if l_arm_from_ctrl else ((1 if (not has_lha) else 2) if (not has_lla) else 3))
    ram = 0 if ((not r_ua_present) or (not hr) or r_ua_needs_reset) else ((4 if (not has_rla) else 5) if r_arm_from_ctrl else ((1 if (not has_rha) else 2) if (not has_rla) else 3))
    _apply_downstream_bones_njit(
        bone_local_rot, ahr.applied_rad, ahr.cached_rad, ahr.w, ahr.y,
        opt, hs, ws, dc, duc,
        lts, ext_knee_enabled and has_lt and has_ls,
        rts, ext_knee_enabled and has_rt and has_rs,
        lss, not has_lf, rss, not has_rf,
        lam, ram,
    )
    _copy_yaw_sincos7_njit(has_separate_waist, ahr.applied_rad, ahr.cached_rad, ahr.w, ahr.y, ahr.down_w7, ahr.down_y7)
    return 2 if duc else 1


# -- Cross-module helpers ---------------------------------------------------
def _ga(o: Any, a: str, b: str, d: Any = None) -> Any:
    v = getattr(o, a, _UNSET)
    return v if v is not _UNSET else getattr(o, b, d)


def _call(o: Any, a: str, b: str, *args: Any, **kw: Any) -> Any:
    return (getattr(o, a, None) or getattr(o, b))(*args, **kw)


def _pad(s: Any, n: int, dt: Any, fill: Any) -> np.ndarray:
    o = np.full(n, fill, dtype=dt)
    a = np.empty(0, dt) if s is None else np.asarray(s, dtype=dt).ravel()
    m = min(n, a.size)
    o[:m] = a[:m]
    return o


def _f64p(s: Any, n: int, fill: float = 0.0) -> np.ndarray:
    return _pad(s, n, np.float64, fill)


def _bp(s: Any, n: int, fill: bool = False) -> np.ndarray:
    return _pad(s, n, np.bool_, fill)


def _unpack_ori(ori: Any):
    am = _ga(ori, "active_mask", "activeMask", None)
    act = np.array([(int(am) & (1 << i)) != 0 for i in range(9)], dtype=np.bool_) if isinstance(am, (int, np.integer)) else _bp(am, 9, True)
    return (
        _f64p(_ga(ori, "cor_obs_deg", "corObsDeg"), 9, math.nan),
        _f64p(_ga(ori, "cor_zfirm_deg", "corZfirmDeg"), 9, math.nan),
        _bp(_ga(ori, "mask_zfirm", "maskZfirm"), 9),
        _f64p(_ga(ori, "rel_sig_deg", "relSigDeg"), 8, 120.0),
        float(_ga(ori, "room_sig_deg", "roomSigDeg", 120.0)),
        act,
    )


def _qwxyz(q: Any, out: np.ndarray, row: int = -1) -> None:
    v = q[:4] if isinstance(q, np.ndarray) else (float(q.w), float(q.x), float(q.y), float(q.z))
    if row < 0:
        out[:] = v
    else:
        out[row, :] = v


def _v3a(v: Any, out: np.ndarray) -> None:
    out[:] = v[:3] if isinstance(v, np.ndarray) else (float(v.x), float(v.y), float(v.z))


def _as_f64_c(arr: Any, n: int, fallback: np.ndarray) -> np.ndarray:
    if arr is None:
        return fallback
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size >= n and a.flags.c_contiguous:
        return a[:n]
    out = np.zeros(n, dtype=np.float64)
    m = min(n, a.size)
    out[:m] = a[:m]
    return out


_ZERO3 = np.zeros(3, dtype=np.float64)
_ZERO9 = np.zeros(9, dtype=np.float64)
_ZERO27 = np.zeros(27, dtype=np.float64)
_ZERO81 = np.zeros(81, dtype=np.float64)


class AutoHeadingRecovery:
    """Thin Python facade over AhrState + @njit(nogil=True, cache=True) kernels (0b6adc1a4 parity)."""

    Svf4HeadingResult, FusedHeadingResult, HeadingSnapshot = Svf4HeadingResult, FusedHeadingResult, HeadingSnapshot
    ControlTarget, LiveControl, CouplingState, LiveCoupling = ControlTarget, ControlTarget, CouplingState, CouplingState
    NUM_IMUS, NUM_EDGES, CAL_WINDOW_MAX_S, MIN_EDGE_INFO = NUM_IMUS, NUM_EDGES, CAL_WINDOW_MAX_S, MIN_EDGE_INFO
    UPRIGHT_FRAC_MIN, DEG_TO_RAD, RAD_TO_DEG = UPRIGHT_FRAC_MIN, DEG_TO_RAD, RAD_TO_DEG

    @staticmethod
    def load_net_safely() -> Optional[AutoHeadingOriKotlinNet]:
        try:
            return AutoHeadingOriKotlinNet.load_from_classpath()
        except Exception as exc:
            logger.error("[AutoHeading] Failed to load weights: %s", exc)
            return None

    @staticmethod
    def build_factor_graph_svf4_result(
        d_tst, inf_tst, r_tst, d_ch_tst, inf_ch_tst, cal_locked, cal_edge_locked, cal_edge_yaw, cal_edge_info,
        cal_ch_locked, cal_ch_yaw, cal_ch_info, up_frac, tst_ac_rms,
        drop_waist: bool = False, drop_left_arm: bool = False, drop_right_arm: bool = False,
        d_ch_com_rad: float = 0.0, inf_ch_com: float = 0.0, r_ch_com: float = 0.0, ch_com_ok: bool = False,
        in_cal_window: bool = False,
    ) -> Svf4HeadingResult:
        dt = np.asarray(d_tst, dtype=np.float64).ravel()
        r = solve_svf4_factor_graph_njit(
            dt, np.asarray(inf_tst, dtype=np.float64).ravel(), np.asarray(r_tst, dtype=np.float64).ravel(),
            dt.size, float(d_ch_tst), float(inf_ch_tst), bool(cal_locked),
            np.asarray(cal_edge_locked, dtype=np.bool_).ravel(),
            np.asarray(cal_edge_yaw, dtype=np.float64).ravel(),
            np.asarray(cal_edge_info, dtype=np.float64).ravel(),
            bool(cal_ch_locked), float(cal_ch_yaw), float(cal_ch_info),
            float(up_frac), float(tst_ac_rms), bool(drop_waist), bool(drop_left_arm), bool(drop_right_arm),
            float(d_ch_com_rad), float(inf_ch_com), float(r_ch_com), bool(ch_com_ok),
            bool(in_cal_window),
        )
        return Svf4HeadingResult(
            r[0], r[1], r[2], float(r[3]), float(r[4]), float(r[5]), float(r[6]),
            r[7], r[8], r[9], r[10], r[11], r[12], float(r[13]), True,
            bool(r[14]), float(r[15]), float(r[16]), float(r[17]),
        )

    @staticmethod
    def fuse_svf4_and_tiny_ori(
        svf: Svf4HeadingResult, ori: InferenceResult, up_frac: float, cal_ac_rms: float, tst_ac_rms: float,
        cal_locked: bool = False, recent_svf_veto=None, time_since_upright_s: float = 999.0,
        edge_local_oppose=None, drop_waist: bool = False, drop_left_arm: bool = False, drop_right_arm: bool = False,
        applied_yaw_deg=None, sideways_gaze_active: bool = False, strap_all_green: bool = True,
    ) -> FusedHeadingResult:
        obs, zf, mzf, rsig, rooms, act = _unpack_ori(ori)
        fo, fs, ms, bok = fuse_unified_factor_graph_njit(
            _f64p(svf.cor_obs_deg, 9, math.nan), _bp(svf.mask_obs, 9),
            _f64p(svf.node_info, 9, math.nan), _f64p(svf.test_node_info, 9),
            float(svf.ch_info), float(svf.cal_ch_info), float(svf.mean_edge_r), bool(svf.graph_solved),
            np.asarray(svf.edge_ok, dtype=np.bool_).ravel(), np.asarray(svf.d_net_rad, dtype=np.float64).ravel(),
            np.asarray(svf.edge_cal_info, dtype=np.float64).ravel(), np.asarray(svf.edge_tst_info, dtype=np.float64).ravel(),
            np.asarray(svf.edge_r, dtype=np.float64).ravel(), bool(svf.ch_com_ok), float(svf.ch_com_r),
            obs, zf, mzf, rsig, rooms, act, float(up_frac), float(cal_ac_rms), float(tst_ac_rms),
            bool(cal_locked), _bp(recent_svf_veto, 9), float(time_since_upright_s), _bp(edge_local_oppose, 9),
            bool(drop_waist), bool(drop_left_arm), bool(drop_right_arm), _f64p(applied_yaw_deg, 9),
            bool(sideways_gaze_active), bool(strap_all_green),
        )
        return FusedHeadingResult(fo, fs, ms, bool(bok))

    def __init__(self, tracker_position_estimator: Any, net: Any = _UNSET) -> None:
        self._tpe = tracker_position_estimator
        self._net_obj = self.load_net_safely() if net is _UNSET else net
        self.seated_lying_drift = SeatedLyingDriftEstimator(True)
        self.state: AhrState = make_ahr_state(has_net=(self._net_obj is not None))
        st = self.state
        self.live_control = ControlTarget(st.ctrl_target_deg, st.b9[AHR_B_CTRL_BURST])
        self._stand_st = st.stand_st
        self._ws_q = np.zeros(RING_5HZ_CAP * 36, dtype=np.float32)
        self._ws_v = np.zeros(RING_5HZ_CAP * 21, dtype=np.float32)
        self._ws_meta = np.zeros(AHR_META_LEN, dtype=np.int64)
        self._ws_edges_u6 = [[0.0] * 6 for _ in range(9)]
        self._ws_uch3 = [0.0, 0.0, 0.0]
        self._ws_eu6_arr = np.zeros((9, 6), dtype=np.float64)
        self._ws_uch3_arr = np.zeros(3, dtype=np.float64)
        self._ws_ot_me9 = np.zeros(9, dtype=np.float64)
        self._om_yc_rad7 = np.zeros(7, dtype=np.float64)
        self._has_om_yc = False
        self.last_snapshot: HeadingSnapshot = self._build_snapshot()

    # -- Properties backed directly by self.state (single source of truth) --
    @property
    def _net(self) -> Any:
        return self._net_obj

    @_net.setter
    def _net(self, val: Any) -> None:
        self._net_obj = val
        self.state.u8[AHR_U_HAS_NET] = 1 if val is not None else 0

    @property
    def enabled(self) -> bool:
        return bool(self.state.u8[AHR_U_ENABLED])

    @enabled.setter
    def enabled(self, v: bool) -> None:
        self.state.u8[AHR_U_ENABLED] = 1 if v else 0

    @property
    def seated_drift_enabled(self) -> bool:
        return bool(self.state.u8[AHR_U_SEATED_DRIFT_ENABLED])

    @seated_drift_enabled.setter
    def seated_drift_enabled(self, v: bool) -> None:
        self.state.u8[AHR_U_SEATED_DRIFT_ENABLED] = 1 if v else 0

    @property
    def has_waist(self) -> bool:
        return bool(self.state.u8[AHR_U_HAS_WAIST])

    @has_waist.setter
    def has_waist(self, v: bool) -> None:
        self.state.u8[AHR_U_HAS_WAIST] = 1 if v else 0

    @property
    def has_left_arm(self) -> bool:
        return bool(self.state.u8[AHR_U_HAS_LEFT_ARM])

    @has_left_arm.setter
    def has_left_arm(self, v: bool) -> None:
        self.state.u8[AHR_U_HAS_LEFT_ARM] = 1 if v else 0

    @property
    def has_right_arm(self) -> bool:
        return bool(self.state.u8[AHR_U_HAS_RIGHT_ARM])

    @has_right_arm.setter
    def has_right_arm(self, v: bool) -> None:
        self.state.u8[AHR_U_HAS_RIGHT_ARM] = 1 if v else 0

    @property
    def paused_for_calibration(self) -> bool:
        return bool(self.state.u8[AHR_U_PAUSED_CALIB])

    @paused_for_calibration.setter
    def paused_for_calibration(self, v: bool) -> None:
        self.state.u8[AHR_U_PAUSED_CALIB] = 1 if v else 0

    @property
    def paused_for_tracking(self) -> bool:
        return bool(self.state.u8[AHR_U_PAUSED_TRACK])

    @paused_for_tracking.setter
    def paused_for_tracking(self, v: bool) -> None:
        self.state.u8[AHR_U_PAUSED_TRACK] = 1 if v else 0

    @property
    def hmd_stabilizing(self) -> bool:
        return bool(self.state.u8[AHR_U_HMD_STABILIZING])

    @hmd_stabilizing.setter
    def hmd_stabilizing(self, v: bool) -> None:
        self.state.u8[AHR_U_HMD_STABILIZING] = 1 if v else 0

    @property
    def cal_locked_by_mount_only(self) -> bool:
        return bool(self.state.u8[AHR_U_CAL_LOCKED_MOUNT_ONLY])

    @cal_locked_by_mount_only.setter
    def cal_locked_by_mount_only(self, v: bool) -> None:
        self.state.u8[AHR_U_CAL_LOCKED_MOUNT_ONLY] = 1 if v else 0

    @property
    def current_rc(self) -> int:
        return int(self.state.i64[AHR_I_CURRENT_RC])

    @current_rc.setter
    def current_rc(self, v: int) -> None:
        self.state.i64[AHR_I_CURRENT_RC] = int(v)

    @property
    def optical_6dof_mask(self) -> int:
        return int(self.state.i64[AHR_I_OPTICAL_6DOF_MASK])

    @optical_6dof_mask.setter
    def optical_6dof_mask(self, v: int) -> None:
        self.state.i64[AHR_I_OPTICAL_6DOF_MASK] = int(v)

    @property
    def _cal_locked(self) -> bool:
        return bool(self.state.u8[AHR_U_CAL_LOCKED])

    @_cal_locked.setter
    def _cal_locked(self, v: bool) -> None:
        self.state.u8[AHR_U_CAL_LOCKED] = 1 if v else 0

    @property
    def _cal_ch_locked(self) -> bool:
        return bool(self.state.u8[AHR_U_CAL_CH_LOCKED])

    @_cal_ch_locked.setter
    def _cal_ch_locked(self, v: bool) -> None:
        self.state.u8[AHR_U_CAL_CH_LOCKED] = 1 if v else 0

    @property
    def _last_up_frac(self) -> float:
        return float(self.state.f64[AHR_F_LAST_UP_FRAC])

    @_last_up_frac.setter
    def _last_up_frac(self, v: float) -> None:
        self.state.f64[AHR_F_LAST_UP_FRAC] = float(v)

    @property
    def live_coupling(self) -> CouplingState:
        st = self.state
        return CouplingState(
            st.svf_obs, st.svf_ni, st.svf_tni,
            bool(st.u8[AHR_U_COUP_SVF_BAND_OK]),
            bool(st.u8[AHR_U_COUP_CAL_LOCKED]),
            bool(st.u8[AHR_U_COUP_PAUSED_POSTURE]),
            bool(st.u8[AHR_U_COUP_SIDEWAYS_GAZE]),
        )

    # -- Queries ------------------------------------------------------------
    def is_applying_live(self) -> bool:
        st = self.state
        return bool(st.u8[AHR_U_ENABLED]) and (not bool(st.u8[AHR_U_PAUSED_CALIB])) and (self._net_obj is not None)

    def has_required_trackers(self, skeleton: Any) -> bool:
        pt = skeleton.pos_trackers
        lv = lambda t: t if (t is not None and t.send_data) else None
        h = lv(pt[1])
        core = (lv(pt[6]) or lv(pt[5]), lv(pt[4]) or lv(pt[3]), lv(pt[7]), lv(pt[8]), lv(pt[9]), lv(pt[10]))
        return h is not None and h.has_pos and h.has_rot and (not any(t is None or (not t.has_rot) for t in core)) and (not all(t.is_external_6dof for t in core))

    def is_operational(self, skeleton: Any) -> bool:
        return self.is_applying_live() and self.has_required_trackers(skeleton)

    def get_applied_yaw_rad(self, s: int) -> float:
        return float(self.state.applied_rad[s]) if (self.is_applying_live() and 0 <= s < 9) else 0.0

    def get_applied_yaw_deg(self, s: int) -> float:
        return float(self.state.applied_deg[s]) if (self.is_applying_live() and 0 <= s < 9) else 0.0

    def get_online_applied_yaw_deg(self, s: int) -> float:
        return float(self.state.online_deg[s]) if (self.is_applying_live() and 0 <= s < 9) else 0.0

    def get_svf_obs_deg(self, s: int) -> float:
        return float(self.state.svf_obs[s]) if (self.enabled and (not self.paused_for_calibration) and 0 <= s < 9) else 0.0

    def get_svf_node_info(self, s: int) -> float:
        return float(self.state.svf_ni[s]) if (self.enabled and (not self.paused_for_calibration) and 0 <= s < 9) else 0.0

    def get_svf_test_node_info(self, s: int) -> float:
        return float(self.state.svf_tni[s]) if (self.enabled and (not self.paused_for_calibration) and 0 <= s < 9) else 0.0

    def is_svf_band_ok(self) -> bool:
        st = self.state
        return bool(st.u8[AHR_U_ENABLED]) and (not bool(st.u8[AHR_U_PAUSED_CALIB])) and bool(st.u8[AHR_U_COUP_SVF_BAND_OK])

    def is_cal_locked(self) -> bool:
        st = self.state
        return bool(st.u8[AHR_U_ENABLED]) and (not bool(st.u8[AHR_U_PAUSED_CALIB])) and bool(st.u8[AHR_U_COUP_CAL_LOCKED])

    def is_paused_posture(self) -> bool:
        st = self.state
        return (not bool(st.u8[AHR_U_ENABLED])) or bool(st.u8[AHR_U_PAUSED_CALIB]) or bool(st.u8[AHR_U_PAUSED_TRACK]) or bool(st.u8[AHR_U_RECENT_POSTURE_HOLD]) or bool(st.u8[AHR_U_COUP_PAUSED_POSTURE])

    def is_sideways_gaze(self) -> bool:
        st = self.state
        return bool(st.u8[AHR_U_ENABLED]) and (not bool(st.u8[AHR_U_PAUSED_CALIB])) and bool(st.u8[AHR_U_COUP_SIDEWAYS_GAZE])

    def is_hmd_off_head_latest(self) -> bool:
        return bool(self.state.u8[AHR_U_LAST_HMD_OFF_HEAD])

    def get_applied_yaw_deg_copy(self) -> list[float]:
        return self.state.applied_deg.tolist()

    def get_bg_delta_deg_copy(self) -> list[float]:
        return self.state.bg_delta.tolist()

    def get_online_applied_yaw_deg_copy(self) -> list[float]:
        return self.state.online_deg.tolist()

    def get_seated_drift_telemetry(self) -> SeatedDriftTelemetry:
        return self.seated_lying_drift.get_telemetry()

    def get_latest_seated_drift_telemetry(self) -> SeatedDriftTelemetry:
        return self.seated_lying_drift.latest_telemetry

    def get_combined_target_yaw_deg_copy(self) -> list[float]:
        st = self.state
        has_bg_tgt = bool(st.u8[AHR_U_HAS_BG_TARGET])
        bg_g = bool(st.u8[AHR_U_BG_FUSION_ACTIVE]) and has_bg_tgt
        tgt, bst = st.ctrl_target_deg, st.b9[AHR_B_CTRL_BURST]
        return [
            float(_comb_tgt_slot(
                i, _f0(float(tgt[i])), _f0(float(st.online_deg[i])), _f0(float(st.bg_delta[i])),
                float(st.bg_delta_tgt[i]), float(st.applied_deg[i]), bg_g, has_bg_tgt,
                bool(st.b9[AHR_B_BG_ANCHORED, i]), bool(bst[i]), st.arm_ctrl_anchored,
            ))
            for i in range(9)
        ]

    def is_calibrated_mounting_mode(self) -> bool:
        return bool(self.state.u8[AHR_U_CALIBRATED_MOUNTING_MODE])

    def set_calibrated_mounting_mode(self, calibrated: bool) -> None:
        if ahr_set_calibrated_mounting_mode_njit(self.state, bool(calibrated)):
            self.refresh_snapshot()

    def set_om_yaw_comp_rad7(self, yc7: Optional[Sequence[float]]) -> None:
        if yc7 is None:
            self._om_yc_rad7.fill(0.0)
            self._has_om_yc = False
            return
        any_nz = False
        for k in range(7):
            v = float(yc7[k]) if k < len(yc7) else 0.0
            if not math.isfinite(v) or abs(v) <= 1e-9:
                v = 0.0
            else:
                any_nz = True
            self._om_yc_rad7[k] = v
        self._has_om_yc = any_nz

    # -- Unified Reset & Control Hooks (delegate to @njit) ------------------
    def on_full_reset(self) -> None:
        self._om_yc_rad7.fill(0.0)
        self._has_om_yc = False
        ahr_reset_full_njit(self.state)
        self.seated_lying_drift.on_full_reset()
        self.refresh_snapshot()

    def on_yaw_reset(self) -> None:
        self._om_yc_rad7.fill(0.0)
        self._has_om_yc = False
        ahr_reset_yaw_njit(self.state)
        self.seated_lying_drift.on_yaw_reset()
        self.refresh_snapshot()

    def on_mounting_reset(self, yaw_reset_included: bool = False) -> None:
        self._om_yc_rad7.fill(0.0)
        self._has_om_yc = False
        ahr_reset_mounting_njit(self.state, bool(yaw_reset_included))
        if yaw_reset_included:
            self.seated_lying_drift.on_mounting_reset()
        else:
            self.seated_lying_drift.on_recenter_shift()
        self.refresh_snapshot()

    def on_recenter_shift(self) -> None:
        ahr_on_recenter_shift_njit(self.state)
        self.seated_lying_drift.on_recenter_shift()

    def set_enabled(self, enable: bool) -> None:
        en = bool(enable)
        chg = self.enabled != en
        self.enabled = en
        self.seated_lying_drift.enabled = en and self.seated_drift_enabled
        if not chg:
            return
        if not en:
            _clear_core_njit(self.state, False)
            self.state.f64[AHR_F_LAST_INFER_MS] = 0.0
            self.seated_lying_drift.on_full_reset()
            _clear_clocks_njit(self.state, True, True)
        else:
            self.state.u8[AHR_U_MOTION_SINCE_INFER] = 1
            self.state.u8[AHR_U_HAS_EVAL] = 0
            if self.state.u8[AHR_U_CALIBRATED_MOUNTING_MODE] != 0:
                _lock_calibrated_body_edges_zero_njit(self.state)
                _pub_coup_flags_njit(self.state, False, True, False, False, False)
        self.refresh_snapshot()

    def set_seated_drift_enabled(self, enable: bool) -> None:
        en = bool(enable)
        self.seated_drift_enabled = en
        self.seated_lying_drift.enabled = self.enabled and en
        if not en:
            self.state.u8[AHR_U_WAS_SEATED] = 0
            self.state.f64[AHR_F_PENDING_SEATED_SYNC] = 0.0

    def set_paused_for_calibration(self, paused: bool) -> None:
        p = bool(paused)
        if not ahr_set_paused_for_calibration_njit(self.state, p):
            return
        self.seated_lying_drift.set_paused_for_calibration(p)
        self.refresh_snapshot()

    def set_paused_for_tracking(self, paused: bool) -> None:
        p = bool(paused)
        chg = ahr_set_paused_for_tracking_njit(self.state, p)
        self.seated_lying_drift.set_paused_for_tracking(p)
        if chg:
            self.refresh_snapshot()

    def on_unpause_tracking(self) -> None:
        ahr_on_unpause_tracking_njit(self.state)
        self.seated_lying_drift.on_unpause_tracking()
        self.refresh_snapshot()

    def on_hmd_stabilizing(self, is_stabilizing: bool) -> None:
        ahr_on_hmd_stabilizing_njit(self.state, bool(is_stabilizing))

    def clear_background_delta(self) -> None:
        ahr_clear_background_delta_njit(self.state)

    # -- 200 Hz Ingest (delegates to @njit) ---------------------------------
    def ingest_pre_heading(
        self,
        skeleton: Any,
        now_ns: Optional[int] = None,
        frame_idx: int = -1,
        shared_posture: Optional[Any] = None,
    ) -> None:
        t_ns = time.perf_counter_ns() if now_ns is None else int(now_ns)
        st = self.state
        if (st.u8[AHR_U_ENABLED] == 0) or (st.u8[AHR_U_PAUSED_TRACK] != 0) or skeleton.pause_tracking:
            st.u8[AHR_U_LIVE_UPRIGHT_NOW] = 0
            st.u8[AHR_U_BG_FUSION_ACTIVE] = 0
            st.i64[AHR_I_LAST_MHE_NS] = 0
            st.i64[AHR_I_LAST_SEATED_NS] = 0
            return
        pt = skeleton.pos_trackers
        hip, waist = pt[6], pt[5]
        hip_l = hip if (hip is not None and hip.send_data) else None
        waist_l = waist if (waist is not None and waist.send_data) else None
        pelvis = hip_l or waist_l or hip or waist
        chest = pt[4] if pt[4] is not None else pt[3]
        l_th, r_th, l_sh, r_sh = pt[7], pt[8], pt[9], pt[10]
        l_ua, r_ua, head, l_hand, r_hand = pt[15], pt[16], pt[1], pt[17], pt[18]
        if None in (pelvis, chest, l_th, r_th, l_sh, r_sh):
            return
        hw = (hip_l is not None) and (waist_l is not None)
        hl = l_ua is not None and (not l_ua.needs_reset) and l_ua.send_data
        hr = r_ua is not None and (not r_ua.needs_reset) and r_ua.send_data
        slots = (pelvis, waist_l if hw else pelvis, chest, l_th, r_th, l_sh, r_sh, l_ua if hl else None, r_ua if hr else None)
        opt = sum((1 << s) for s, tr in enumerate(slots) if tr is not None and tr.is_external_6dof)
        tpe = self._tpe
        has_clean = bool(_ga(tpe, "has_clean_reset", "hasCleanReset", False))
        any_rst = any(s < 7 and tr is not None and (s != 1 or hw) and tr.send_data and (not tr.is_external_6dof) and tr.needs_reset for s, tr in enumerate(slots))
        fr = lambda tr: tr.last_data_tick_ns <= 0 or (t_ns - tr.last_data_tick_ns) * 1e-6 <= tr.hard_packet_age_ms()
        head_valid = head is not None and head.has_pos and head.has_rot and head.send_data and fr(head)
        if head_valid:
            st.nat_pq[0, :3] = head.pos
            head.get_adjusted_rot(st.nat_pq[0, 3:7])
        rl = _as_f64_c(_ga(tpe, "r_adj_latest", "rAdjLatest"), 81, _ZERO81)
        last_5hz = int(st.i64[AHR_I_LAST_5HZ_NS])
        do5_hint = head_valid and (st.u8[AHR_U_HMD_STABILIZING] == 0) and (last_5hz == 0 or (t_ns - last_5hz) >= 195_000_000)
        use_r_hint = head_valid and (st.u8[AHR_U_HMD_STABILIZING] == 0) and math.isfinite(float(rl[2] + rl[5] + rl[8])) and (rl[2] != 0.0 or rl[5] != 0.0 or rl[8] != 0.0)
        for s, tr in enumerate(slots):
            if tr is None:
                st.b9[AHR_B_PRES9, s] = False
                continue
            st.b9[AHR_B_PRES9, s] = True
            st.raw_q9[s] = tr.raw_rot
            st.acc9[s] = tr.acc
            st.b9[AHR_B_FRESH_IN9, s] = tr.send_data and fr(tr)
            if do5_hint or (not use_r_hint) or (rl[s * 9 + 2] == 0.0 and rl[s * 9 + 5] == 0.0 and rl[s * 9 + 8] == 0.0):
                tr.get_physics_rot(st.phys_q9[s])
        flags = ahr_ingest_pre_seated_njit(
            st, bool(skeleton.pause_tracking), True, hw, hl, hr, opt,
            has_clean, any_rst, head is not None, head_valid, rl, t_ns,
        )
        if (flags & AHR_INGEST_OPT_CHG) != 0:
            self.seated_lying_drift.set_optical_slot_mask(opt)
        if (flags & AHR_INGEST_CONTINUE) == 0:
            return
        self.seated_lying_drift.enabled = bool(st.u8[AHR_U_ENABLED]) and bool(st.u8[AHR_U_SEATED_DRIFT_ENABLED])
        if (flags & AHR_INGEST_RUN_SEATED) != 0:
            self.seated_lying_drift.step_tick(
                float(st.f64[AHR_F_INGEST_DT_S]), (flags & AHR_INGEST_IN_SEATED) != 0,
                bool(st.u8[AHR_U_HAS_WAIST]), hl, hr,
                st.scratch_sd[AHR_SD_QX], st.scratch_sd[AHR_SD_QY], st.scratch_sd[AHR_SD_QZ], st.scratch_sd[AHR_SD_QW],
                st.scratch_sd[AHR_SD_ACC], st.b9[AHR_B_SD_FRESH], st.scratch_sd[AHR_SD_YAW], st.scratch_sd[AHR_SD_UPY],
                st.scratch_sd[AHR_SD_CUR], st.scratch_sd[AHR_SD_DELTA], opt,
            )
        lh_pok = lh_rok = rh_pok = rh_rok = False
        if (flags & AHR_INGEST_DO5) != 0:
            if l_hand is not None and l_hand.send_data and l_hand.has_pos and fr(l_hand):
                lh_pok = True
                st.nat_pq[1, :3] = l_hand.pos
                if l_hand.has_rot:
                    lh_rok = True
                    l_hand.get_adjusted_rot(st.nat_pq[1, 3:7])
            if r_hand is not None and r_hand.send_data and r_hand.has_pos and fr(r_hand):
                rh_pok = True
                st.nat_pq[2, :3] = r_hand.pos
                if r_hand.has_rot:
                    rh_rok = True
                    r_hand.get_adjusted_rot(st.nat_pq[2, 3:7])
        svf_valid = bool(_ga(tpe, "svf_valid", "svfValid", False))
        last_25 = int(st.i64[AHR_I_LAST_25HZ_NS])
        do25_hint = svf_valid and (last_25 == 0 or (t_ns - last_25) >= 39_000_000)
        untrusted_pol = sum((1 << s) for s, tr in enumerate(slots) if tr is not None and (not tr.accel_polarity_trusted)) if do25_hint else 0
        aft = _ga(tpe, "a_f", "aF") if do25_hint else None
        use_ps = shared_posture is not None and int(getattr(shared_posture, "step_seq", 0)) > 0
        ps_st = (shared_posture.state if hasattr(shared_posture, "state") else shared_posture) if use_ps else None
        entered = _ahr_ingest_post_seated_core_njit(
            st, flags, hw, hl, hr, lh_pok, lh_rok, rh_pok, rh_rok,
            svf_valid and (aft is not None),
            _as_f64_c(aft, 27, _ZERO27),
            _as_f64_c(_ga(tpe, "k_f", "kF") if do25_hint else None, 81, _ZERO81),
            _as_f64_c(_ga(tpe, "ah_f", "ahF") if do25_hint else None, 3, _ZERO3),
            rl,
            _as_f64_c(_ga(tpe, "a_com_ch", "aComCh") if do25_hint else None, 3, _ZERO3),
            _as_f64_c(_ga(tpe, "k_com_ch", "kComCh") if do25_hint else None, 9, _ZERO9),
            _as_f64_c(_ga(tpe, "ah_com", "ahCom") if do25_hint else None, 3, _ZERO3),
            bool(_ga(tpe, "com_valid", "comValid", False)) if do25_hint else False,
            float(_ga(tpe, "hmd_inst_omega_deg_s", "hmdInstOmegaDegS", 0.0)) if do25_hint else 0.0,
            int(_ga(tpe, "svf_usable_slot_mask", "svfUsableSlotMask", 0x3FF)) if do25_hint else 0x3FF,
            float(_call(tpe, "get_expected_eye_height_m", "getExpectedEyeHeightM")),
            untrusted_pol, t_ns, int(frame_idx),
            use_ps,
            ps_st.f64 if ps_st is not None else st.f64,
            ps_st.i64 if ps_st is not None else st.i64,
            ps_st.u8 if ps_st is not None else st.u8,
        )
        if entered != 0:
            self.refresh_snapshot()

    def ingest_direct(
        self, q_imu9: Any, p_hmd: Any, q_hmd: Any, p_lhand: Any, q_lhand: Any, p_rhand: Any, q_rhand: Any,
        push_5hz: bool, push_25hz: bool, dt_s: float, q_raw9: Any = None, a_world27: Any = None,
        hmd_fresh: bool = True, body_fresh9: Optional[Sequence[bool]] = None, frame_idx: int = -1,
    ) -> None:
        st, tpe = self.state, self._tpe
        rl = _as_f64_c(_ga(tpe, "r_adj_latest", "rAdjLatest"), 81, _ZERO81)
        has_r = math.isfinite(float(rl[2] + rl[5] + rl[8])) and (rl[2] != 0.0 or rl[5] != 0.0 or rl[8] != 0.0)
        rsrc = q_raw9 if q_raw9 is not None else q_imu9
        svf_ok = bool(_ga(tpe, "svf_valid", "svfValid", False))
        aft = _ga(tpe, "a_f", "aF") if svf_ok else None
        src_a = a_world27 if a_world27 is not None else aft
        for k in range(9):
            st.b9[AHR_B_PRES9, k] = True
            _qwxyz(rsrc[k], st.raw_q9, k)
            _qwxyz(q_imu9[k], st.phys_q9, k)
            st.b9[AHR_B_FRESH_IN9, k] = (body_fresh9 is None or bool(body_fresh9[k])) and _finq4(
                float(st.raw_q9[k, 0]), float(st.raw_q9[k, 1]), float(st.raw_q9[k, 2]), float(st.raw_q9[k, 3])
            ) and _finq4(
                float(st.phys_q9[k, 0]), float(st.phys_q9[k, 1]), float(st.phys_q9[k, 2]), float(st.phys_q9[k, 3])
            )
            if src_a is not None:
                st.acc9[k] = (float(src_a[k * 3]), float(src_a[k * 3 + 1]), float(src_a[k * 3 + 2]))
            else:
                st.acc9[k] = (0.0, 0.0, 0.0)
        _pack_seated_slots_njit(
            st.raw_q9, st.phys_q9, st.acc9, st.b9[AHR_B_FRESH_IN9], st.b9[AHR_B_PRES9], rl, has_r,
            st.scratch_sd[AHR_SD_QX], st.scratch_sd[AHR_SD_QY], st.scratch_sd[AHR_SD_QZ], st.scratch_sd[AHR_SD_QW],
            st.scratch_sd[AHR_SD_ACC], st.b9[AHR_B_SD_FRESH], st.scratch_sd[AHR_SD_YAW], st.scratch_sd[AHR_SD_UPY],
        )
        _v3a(p_hmd, st.nat_pq[0, :3])
        _qwxyz(q_hmd, st.nat_pq[0, 3:7])
        hmd_live = bool(hmd_fresh) and (not self.hmd_stabilizing) and _finv3(
            float(st.nat_pq[0, 0]), float(st.nat_pq[0, 1]), float(st.nat_pq[0, 2])
        ) and _finq4(
            float(st.nat_pq[0, 3]), float(st.nat_pq[0, 4]), float(st.nat_pq[0, 5]), float(st.nat_pq[0, 6])
        )
        sdt = _cl(float(dt_s), 0.0, 0.25) if math.isfinite(float(dt_s)) else 0.0
        cq = st.phys_q9[2]
        _update_gaze_live_njit(
            st, hmd_live, bool(st.b9[AHR_B_SD_FRESH, 2]),
            -2.0 * float(cq[1] * cq[3] + cq[0] * cq[2]),
            -(1.0 - 2.0 * float(cq[1] * cq[1] + cq[2] * cq[2])),
            sdt,
        )
        hw, hl, hr = self.has_waist, self.has_left_arm, self.has_right_arm
        sf, uy = st.b9[AHR_B_SD_FRESH], st.scratch_sd[AHR_SD_UPY]
        any_f = bool(sf[0] or (hw and sf[1]) or sf[2] or sf[3] or sf[4] or sf[5] or sf[6] or (hl and sf[7]) or (hr and sf[8]))
        all_f = bool(sf[0] and ((not hw) or sf[1]) and sf[2] and sf[3] and sf[4] and sf[5] and sf[6])
        bup = _is_upright(0.0, 0.0, 0.0, float(uy[2]), float(uy[0]), float(uy[3]), float(uy[4]), float(uy[5]), float(uy[6]), False)
        if any_f and sdt > 0.0:
            st.f64[AHR_F_BODY_NON_UP_S] = 0.0 if bup else min(10.0, float(st.f64[AHR_F_BODY_NON_UP_S]) + sdt)
        sr25 = (bool(st.u8[AHR_U_RING25_READY]) and bool(st.u8[AHR_U_RECENT_POSTURE_HOLD])) or (bool(st.u8[AHR_U_HAS_EVAL]) and float(st.f64[AHR_F_LAST_UP_FRAC]) < UPRIGHT_FRAC_MIN)
        in_s = (not self.paused_for_calibration) and (sr25 if hmd_live else (float(st.f64[AHR_F_BODY_NON_UP_S]) >= 2.0 or (sr25 and not bup)))
        act = self.enabled and self.seated_drift_enabled
        self.seated_lying_drift.enabled = act
        if (not act) or (not any_f) or (not math.isfinite(sdt)) or sdt <= 0.0:
            if not act:
                st.u8[AHR_U_WAS_SEATED] = 0
                st.f64[AHR_F_PENDING_SEATED_SYNC] = 0.0
        else:
            st.scratch_sd[AHR_SD_CUR, :] = st.online_deg
            st.scratch_sd[AHR_SD_DELTA, :] = 0.0
            self.seated_lying_drift.step_tick(
                sdt, in_s, hw, hl, hr,
                st.scratch_sd[AHR_SD_QX], st.scratch_sd[AHR_SD_QY], st.scratch_sd[AHR_SD_QZ], st.scratch_sd[AHR_SD_QW],
                st.scratch_sd[AHR_SD_ACC], st.b9[AHR_B_SD_FRESH], st.scratch_sd[AHR_SD_YAW], st.scratch_sd[AHR_SD_UPY],
                st.scratch_sd[AHR_SD_CUR], st.scratch_sd[AHR_SD_DELTA], self.optical_6dof_mask,
            )
            _apply_seated_delta_njit(st, in_s, hw, hl, hr)
        if (not hmd_live) or (not math.isfinite(float(dt_s))):
            st.u8[AHR_U_LIVE_UPRIGHT_NOW] = 0
            st.u8[AHR_U_BG_FUSION_ACTIVE] = 0
            st.last_step[:] = 0.0
            return
        if push_5hz:
            for s in (7, 8):
                if not _finq4(float(st.phys_q9[s, 0]), float(st.phys_q9[s, 1]), float(st.phys_q9[s, 2]), float(st.phys_q9[s, 3])):
                    st.phys_q9[s] = (1.0, 0.0, 0.0, 0.0)
            for pv, qv, row in ((p_lhand, q_lhand, 1), (p_rhand, q_rhand, 2)):
                _v3a(pv, st.nat_pq[row, :3])
                _qwxyz(qv, st.nat_pq[row, 3:7])
                if not _finv3(float(st.nat_pq[row, 0]), float(st.nat_pq[row, 1]), float(st.nat_pq[row, 2])):
                    st.nat_pq[row, :3] = st.nat_pq[0, :3]
                if not _finq4(float(st.nat_pq[row, 3]), float(st.nat_pq[row, 4]), float(st.nat_pq[row, 5]), float(st.nat_pq[row, 6])):
                    st.nat_pq[row, 3:7] = (1.0, 0.0, 0.0, 0.0)
        do25 = bool(push_25hz) and svf_ok and (aft is not None)
        entered = _ingest_tail_njit(
            st, sdt, float(dt_s), all_f, bool(push_5hz), do25,
            float(_call(tpe, "get_expected_eye_height_m", "getExpectedEyeHeightM")),
            _as_f64_c(aft, 27, _ZERO27),
            _as_f64_c(_ga(tpe, "k_f", "kF") if do25 else None, 81, _ZERO81),
            _as_f64_c(_ga(tpe, "ah_f", "ahF") if do25 else None, 3, _ZERO3),
            rl,
            _as_f64_c(_ga(tpe, "a_com_ch", "aComCh") if do25 else None, 3, _ZERO3),
            _as_f64_c(_ga(tpe, "k_com_ch", "kComCh") if do25 else None, 9, _ZERO9),
            _as_f64_c(_ga(tpe, "ah_com", "ahCom") if do25 else None, 3, _ZERO3),
            bool(_ga(tpe, "com_valid", "comValid", False)) if do25 else False,
            float(_ga(tpe, "hmd_inst_omega_deg_s", "hmdInstOmegaDegS", 0.0)) if do25 else 0.0,
            int(_ga(tpe, "svf_usable_slot_mask", "svfUsableSlotMask", 0x3FF)) if do25 else 0x3FF,
            self.optical_6dof_mask, int(frame_idx),
            False, st.f64, st.i64, st.u8,
        )
        ahr_step_mhe_dt_njit(st, float(dt_s))
        if entered != 0:
            self.refresh_snapshot()

    # -- Synchronous Inference & SVF4 Fusion Cycle (delegates to @njit) -----
    def run_inference_cycle(self, allow_stationary_skip: bool = False) -> HeadingSnapshot:
        model = self._net_obj
        if model is None:
            return self.last_snapshot
        st = self.state
        eh = float(_call(self._tpe, "get_expected_eye_height_m", "getExpectedEyeHeightM"))
        need = ahr_prepare_infer_njit(st, eh, bool(allow_stationary_skip), self._ws_q, self._ws_v, self._ws_meta)
        if need == 0:
            return self.refresh_snapshot()
        eff_t = int(st.i64[AHR_I_PREP_EFF_T])
        en25 = int(st.i64[AHR_I_PREP_EN25])
        up_f = float(st.f64[AHR_F_PREP_UP_F])
        t_up = float(st.f64[AHR_F_PREP_T_UP])
        now_s = float(st.f64[AHR_F_PREP_NOW_S])
        dw, dl, dr = (not self.has_waist), (not self.has_left_arm), (not self.has_right_arm)
        dmask = np.array([False, False, False, False, False, False, False, dl, dr], dtype=np.bool_) if (dl or dr) else None
        t0 = time.perf_counter_ns()
        try:
            ori = model.infer(self._ws_q, self._ws_v, eff_t, False, 0, None, dmask, dw)
        except TypeError:
            ori = model.infer(self._ws_q, self._ws_v, eff_t, imu_drop_mask=dmask, drop_waist=dw)
        if en25 >= 25:
            _call(self._tpe, "copy_heading_snapshot", "copyHeadingSnapshot", self._ws_edges_u6, self._ws_uch3)
            self._ws_eu6_arr[:] = self._ws_edges_u6
            self._ws_uch3_arr[:] = self._ws_uch3
        infer_ms = (time.perf_counter_ns() - t0) * 1e-6
        obs9, zf9, mzf9, rsig8, rooms, act9 = _unpack_ori(ori)
        all_green = bool(_call(self._tpe, "is_torso_leg_all_green", "isTorsoLegAllGreen"))
        prev_hold = bool(st.u8[AHR_U_RECENT_POSTURE_HOLD])
        should_feed_svf = (
            ahr_finish_infer_yc_njit(
                st, self._ws_eu6_arr, self._ws_uch3_arr, all_green,
                obs9, zf9, mzf9, rsig8, rooms, act9,
                self._ws_q, self._ws_v, eff_t, en25, up_f, t_up, now_s, infer_ms,
                self._om_yc_rad7,
            )
            if self._has_om_yc
            else ahr_finish_infer_njit(
                st, self._ws_eu6_arr, self._ws_uch3_arr, all_green,
                obs9, zf9, mzf9, rsig8, rooms, act9,
                self._ws_q, self._ws_v, eff_t, en25, up_f, t_up, now_s, infer_ms,
            )
        )
        if prev_hold:
            return self.last_snapshot
        if should_feed_svf:
            self.seated_lying_drift.feed_svf_anchors(
                st.svf_obs, st.b9[AHR_B_SVF_MASK], st.svf_ni, float(st.f64[AHR_F_SVF_CH_INFO]),
                MIN_EDGE_INFO, dw, dl, dr, self.optical_6dof_mask,
            )
        return self.refresh_snapshot()

    # -- MHE, BgRef Live Fusion, Downstream Apply & Snapshots ---------------
    def step_mhe_dt(self, dt_s: float) -> None:
        ahr_step_mhe_dt_njit(self.state, float(dt_s))

    def step_background_heading_fusion(
        self, bg_res: Any, now_sec: float, dt_s: float, expected_rc: Optional[int] = None,
        om_yc_rad7: Optional[Sequence[float]] = None,
    ) -> bool:
        exp_rc = self.current_rc if expected_rc is None else int(expected_rc)
        if bg_res is None or (not bg_res.valid):
            _clear_arm_persist_njit(self.state, True, True)
            _deact_bg_njit(self.state)
            return False
        psi = _as_f64_c(_ga(bg_res, "psi_bg_deg", "psiBgDeg"), 9, _ZERO9)
        obs = np.ascontiguousarray(np.asarray(_ga(bg_res, "obs_state", "obsState"), dtype=np.int32).ravel()[:9])
        sig = _as_f64_c(_ga(bg_res, "sigma_bg_deg", "sigmaBgDeg"), 9, _ZERO9)
        me = _as_f64_c(_ga(bg_res, "min_eig_bg", "minEigBg"), 9, _ZERO9)
        lsp = _as_f64_c(_ga(bg_res, "ls_pub_9x9", "lsPub9x9"), 81, _ZERO81)
        seq = int(_ga(bg_res, "solve_seq", "solveSeq", -1))
        arm_in = int(_ga(bg_res, "arm_ctrl_active_mask", "armCtrlActiveMask", 0))
        tpub = float(_ga(bg_res, "t_pub_sec", "tPubSec", math.nan))
        tpe_st = getattr(self._tpe, "state", None) if self._tpe is not None else None
        if tpe_st is not None and getattr(tpe_st, "edge_f", None) is not None and getattr(tpe_st, "edge_b", None) is not None:
            ef, eb = tpe_st.edge_f, tpe_st.edge_b
            ot_me = self._ws_ot_me9
            for e in range(9):
                ot_me[e] = float(ef[_OT_EF_SNAP_MEIG, e]) if (bool(eb[_OT_EB_GREEN, e]) and (not bool(eb[_OT_EB_SLIP, e]))) else 0.0
        else:
            ot_me = _ZERO9
        if om_yc_rad7 is not None:
            yc_arr = _as_f64_c(om_yc_rad7, 7, self._om_yc_rad7)
            return bool(ahr_step_bg_fusion_yc_njit(
                self.state, bool(bg_res.valid), int(bg_res.rc), seq, arm_in, tpub,
                psi, obs, sig, me, ot_me, lsp, float(now_sec), float(dt_s), exp_rc, yc_arr,
            ))
        if self._has_om_yc:
            return bool(ahr_step_bg_fusion_yc_njit(
                self.state, bool(bg_res.valid), int(bg_res.rc), seq, arm_in, tpub,
                psi, obs, sig, me, ot_me, lsp, float(now_sec), float(dt_s), exp_rc, self._om_yc_rad7,
            ))
        return bool(ahr_step_bg_fusion_njit(
            self.state, bool(bg_res.valid), int(bg_res.rc), seq, arm_in, tpub,
            psi, obs, sig, me, ot_me, lsp, float(now_sec), float(dt_s), exp_rc,
        ))

    def copy_yaw_sin_cos7(self, hw: bool, ow: np.ndarray, oy: np.ndarray) -> None:
        ahr_copy_yaw_sincos7_njit(self.state, bool(hw), ow, oy)

    def get_yaw_quat(self, s: int) -> Quaternion:
        st = self.state
        r = float(st.applied_rad[s])
        if r != st.cached_rad[s]:
            st.cached_rad[s], st.w[s], st.y[s] = r, math.cos(0.5 * r), math.sin(0.5 * r)
        return Quaternion(float(st.w[s]), 0.0, float(st.y[s]), 0.0)

    def apply_downstream_bones_only(self, skeleton: Any) -> bool:
        pt = skeleton.pos_trackers
        uch, ch, wa, hi = pt[3], pt[4], pt[5], pt[6]
        lt, rt, ls, rs, lf, rf = pt[7], pt[8], pt[9], pt[10], pt[11], pt[12]
        lua, rua = pt[15], pt[16]
        hw = (hi is not None and hi.send_data) and (wa is not None and wa.send_data)
        rc = ahr_apply_downstream_njit(
            self.state, skeleton.bone_local_rot,
            bool(skeleton.pause_tracking), hw,
            uch is not None, ch is not None, wa is not None, hi is not None,
            lt is not None, rt is not None, ls is not None, rs is not None,
            lf is not None, rf is not None,
            bool(skeleton.toggles[2]),
            lua is not None, bool(lua.needs_reset) if lua is not None else False,
            bool(skeleton.is_tracking_left_arm_from_controller), pt[13] is not None, pt[17] is not None,
            rua is not None, bool(rua.needs_reset) if rua is not None else False,
            bool(skeleton.is_tracking_right_arm_from_controller), pt[14] is not None, pt[18] is not None,
        )
        if rc == 2:
            skeleton.sync_upper_chest_derived_arm_bones()
        return rc > 0

    def apply_downstream_to_skeleton(self, skeleton: Any) -> None:
        if self.apply_downstream_bones_only(skeleton):
            st = self.state
            skeleton.recompute_extended_models_post_auto_heading(True, st.down_w7, st.down_y7)

    def apply_downstream(
        self, skeleton: Any, disturbance_filter: Any = None, tracker_position_estimator: Any = None,
        now_ns: Optional[int] = None, run_disturbance_filter: bool = True, online_mounting: Any = None,
    ) -> None:
        if skeleton.pause_tracking:
            return
        t_ns = time.perf_counter_ns() if now_ns is None else int(now_ns)
        ah_ok = self.apply_downstream_bones_only(skeleton)
        om_ok = bool(_call(online_mounting, "apply_downstream_to_bones", "applyDownstreamToBones", skeleton)) if online_mounting is not None else False
        damped = False
        if disturbance_filter is not None:
            if run_disturbance_filter:
                disturbance_filter.update(skeleton, tracker_position_estimator, self, t_ns, online_mounting)
            elif _ga(disturbance_filter, "latest_damped_count", "latestDampedCount", 0) > 0 or _ga(disturbance_filter, "is_active", "isActive", False):
                _call(disturbance_filter, "clear_damped_state", "clearDampedState")
            damped = _ga(disturbance_filter, "latest_damped_count", "latestDampedCount", 0) > 0
        if ah_ok or om_ok or damped:
            use_ah = ah_ok and self.is_applying_live()
            st = self.state
            pt = skeleton.pos_trackers
            hw = (pt[6] is not None and pt[6].send_data) and (pt[5] is not None and pt[5].send_data)
            fn_yc = (
                (getattr(online_mounting, "get_yaw_comp_rad", None) or getattr(online_mounting, "getYawCompRad", None))
                if online_mounting is not None
                else None
            )
            om_yc_nz = False
            if use_ah or fn_yc is not None:
                for i in range(7):
                    s = 0 if (i == 1 and not hw) else i
                    rad = float(st.applied_rad[s]) if use_ah else 0.0
                    if fn_yc is not None:
                        yc = float(fn_yc(s))
                        if abs(yc) > 1e-5:
                            rad += yc
                            om_yc_nz = True
                    if rad != 0.0:
                        st.down_w7[i] = math.cos(0.5 * rad)
                        st.down_y7[i] = math.sin(0.5 * rad)
                    else:
                        st.down_w7[i] = 1.0
                        st.down_y7[i] = 0.0
            skeleton.recompute_extended_models_post_auto_heading(
                use_ah or om_yc_nz, st.down_w7, st.down_y7, disturbance_filter if damped else None, online_mounting if om_ok else None
            )

    def _build_snapshot(self) -> HeadingSnapshot:
        st = self.state
        fs = int(st.i64[AHR_I_RING5_N]) * SAMPLE_DT_5
        app = st.applied_deg.copy()
        tgt = np.array(self.get_combined_target_yaw_deg_copy(), dtype=np.float64)
        ma, mt = float(np.max(np.abs(app))), float(np.max(np.abs(tgt)))
        up_f = float(st.f64[AHR_F_LAST_UP_FRAC])
        state_str = (
            "OFF" if not self.enabled else
            "PAUSED_CALIB" if self.paused_for_calibration else
            "PAUSED_TRACKING" if self.paused_for_tracking else
            "UNAVAILABLE" if self._net_obj is None else
            "WARMING" if fs < MIN_5HZ_FRAMES * SAMPLE_DT_5 else
            "PAUSED_POSTURE" if up_f < UPRIGHT_FRAC_MIN else
            "CORRECTING" if (ma > 0.5 or mt > 0.5) else
            "MONITORING"
        )
        return HeadingSnapshot(
            self.enabled, self.is_applying_live(), state_str, up_f,
            bool(st.u8[AHR_U_LAST_SVF_BAND_OK]), fs, float(st.f64[AHR_F_LAST_INFER_MS]),
            ma, app, tgt, st.ori_obs.copy(), st.svf_obs.copy(), float(st.stand_st[0]),
        )

    def refresh_snapshot(self) -> HeadingSnapshot:
        self.last_snapshot = self._build_snapshot()
        return self.last_snapshot

    def set_active_topology(self, w: bool, l: bool, r: bool) -> None:
        ahr_update_topology_njit(self.state, bool(w), bool(l), bool(r), False)
        _call(self._tpe, "set_active_topology", "setActiveTopology", w, l, r)

    def set_applied_yaw_deg(self, deg9: Sequence[float] | np.ndarray) -> None:
        st = self.state
        for i in range(min(9, len(deg9))):
            v = float(deg9[i])
            if math.isfinite(v):
                st.online_deg[i] = st.applied_deg[i] = st.comb_tgt_deg[i] = v
                st.bg_delta[i] = 0.0
                st.applied_rad[i] = v * DEG_TO_RAD

    def set_target_safe_deg(self, deg9: Sequence[float] | np.ndarray) -> None:
        st = self.state
        n = min(9, len(deg9))
        st.target_deg[:n] = [float(x) for x in deg9[:n]]
        _pub_ctrl_njit(st, False)

    def set_post_sit_burst(self, burst9: Sequence[bool] | np.ndarray) -> None:
        st = self.state
        st.b9[AHR_B_BURST, :] = _bp(burst9, 9)
        _pub_ctrl_njit(st, False)

    def set_coupling_for_bg_test(
        self, svf_band_ok: bool, paused_posture: bool, svf_node_info9=None, upright_frac=None,
        seated: bool = False, hmd_off_head: bool = False, sideways_gaze: bool = False, live_sideways_gaze=None,
    ) -> None:
        st = self.state
        up_f = (0.0 if paused_posture else 1.0) if upright_frac is None else float(upright_frac)
        lg = sideways_gaze if live_sideways_gaze is None else bool(live_sideways_gaze)
        st.u8[AHR_U_LAST_SVF_BAND_OK] = 1 if svf_band_ok else 0
        st.f64[AHR_F_LAST_UP_FRAC] = up_f
        st.u8[AHR_U_RECENT_POSTURE_HOLD] = 1 if paused_posture else 0
        st.u8[AHR_U_LIVE_UPRIGHT_NOW] = 0 if paused_posture else 1
        st.u8[AHR_U_BG_FUSION_ACTIVE] = 0
        st.u8[AHR_U_WAS_SEATED] = 1 if seated else 0
        st.u8[AHR_U_LAST_HMD_OFF_HEAD] = 1 if hmd_off_head else 0
        st.u8[AHR_U_LIVE_GAZE_ACT] = 1 if lg else 0
        st.u8[AHR_U_BG_GAZE_ACT] = 1 if lg else 0
        st.f64[AHR_F_LIVE_GAZE_HOLD] = BG_GAZE_HOLD_S if lg else 0.0
        st.f64[AHR_F_BG_GAZE_HOLD] = BG_GAZE_HOLD_S if lg else 0.0
        st.f64[AHR_F_LAST_HMD_YAW] = math.nan
        st.f64[AHR_F_LAST_CH_RAW_YAW] = math.nan
        st.last_step[:] = 0.0
        st.svf_obs[:] = 0.0
        sni = _f64p(svf_node_info9, 9)
        st.svf_ni[:] = sni
        st.svf_tni[:] = sni
        _pub_coup_flags_njit(st, bool(svf_band_ok), True, bool(paused_posture), bool(sideways_gaze), True)

    def reset(self) -> None:
        self.on_full_reset()

    def start_worker(self) -> None:
        pass

    def stop_worker(self) -> None:
        pass

    ingest_pre_heading_from_skeleton = ingest_pre_heading
    run_inference_cycle_once = run_inference_cycle
    apply_downstream_with_disturbance_filter = apply_downstream
    on_playspace_yaw_shift = on_recenter_shift
    is_edge_active_for_topology = staticmethod(_eact)
    soft_ramp_deg = staticmethod(_soft_ramp_deg)
    soft_ramp_high_conf_deg = staticmethod(_soft_ramp_hc_deg)
    soft_ramp_blend_deg = staticmethod(_soft_ramp_blend)
    ramp_or_hold = staticmethod(_ramp_or_hold)


woodburyInfoPredict9x9 = woodbury_info_predict_9x9

__all__ = [
    "AHR_B9_ROWS",
    "AHR_B_BG_ANCHORED",
    "AHR_B_BURST",
    "AHR_B_CAL_EDGE_LOCKED",
    "AHR_B_CTRL_BURST",
    "AHR_B_FRESH_IN9",
    "AHR_B_PRES9",
    "AHR_B_SD_FRESH",
    "AHR_B_SVF_MASK",
    "AHR_F64_LEN",
    "AHR_F_ARM_TGT_TPUB_L",
    "AHR_F_ARM_TGT_TPUB_R",
    "AHR_F_ARM_TGT_VAR0_L",
    "AHR_F_ARM_TGT_VAR0_R",
    "ARM_PERSIST_Q_DEG_SQRT_S",
    "ARM_PERSIST_SIG_HALF_DEG",
    "ARM_SLEW_BOOST_MAX",
    "ARM_SLEW_SIG_HI_DEG",
    "ARM_SLEW_SIG_LO_DEG",
    "ARM_SLEW_Z_HI",
    "ARM_SLEW_Z_LO",
    "AHR_F_BG_FUSE_ACCUM_DT",
    "AHR_F_BG_GAZE_HOLD",
    "AHR_F_BODY_NON_UP_S",
    "AHR_F_CAL_AC_RMS",
    "AHR_F_CAL_CH_INFO",
    "AHR_F_CAL_CH_YAW",
    "AHR_F_ELAPSED_SINCE_RESET_S",
    "AHR_F_INGEST_DT_S",
    "AHR_F_LAST_CH_RAW_YAW",
    "AHR_F_LAST_HMD_YAW",
    "AHR_F_LAST_INFER_MS",
    "AHR_F_LAST_NON_UP_DUR_S",
    "AHR_F_LAST_UP_FRAC",
    "AHR_F_LIVE_GAZE_HOLD",
    "AHR_F_NON_UP_ACCUM_S",
    "AHR_F_PENDING_SEATED_SYNC",
    "AHR_F_PREP_NOW_S",
    "AHR_F_PREP_T_UP",
    "AHR_F_PREP_UP_F",
    "AHR_F_STAND_SEEN_CLK",
    "AHR_F_SVF_CH_INFO",
    "AHR_I64_LEN",
    "AHR_INGEST_CONTINUE",
    "AHR_INGEST_DO5",
    "AHR_INGEST_HMD_OK_ALL_F",
    "AHR_INGEST_IN_SEATED",
    "AHR_INGEST_OPT_CHG",
    "AHR_INGEST_RUN_SEATED",
    "AHR_I_CAL_N25_LOCKED",
    "AHR_I_CURRENT_RC",
    "AHR_I_EQ_EPOCH",
    "AHR_I_LAST_25HZ_NS",
    "AHR_I_LAST_5HZ_NS",
    "AHR_I_LAST_BG_ARM_MASK",
    "AHR_I_LAST_BG_SEQ",
    "AHR_I_LAST_MHE_NS",
    "AHR_I_LAST_SEATED_NS",
    "AHR_I_LAST_STAND_NS",
    "AHR_I_MONO_5HZ",
    "AHR_I_OPTICAL_6DOF_MASK",
    "AHR_I_PREP_DMASK_BITS",
    "AHR_I_PREP_EFF_T",
    "AHR_I_PREP_EN25",
    "AHR_I_PREP_WS_CRC64",
    "AHR_I_RECENTER_EPOCH",
    "AHR_I_RESET_EPOCH",
    "AHR_I_RING25_N",
    "AHR_I_RING25_W",
    "AHR_I_RING5_FIRST_F",
    "AHR_I_RING5_GEN",
    "AHR_I_RING5_LAST_F",
    "AHR_I_RING5_N",
    "AHR_I_RING5_W",
    "AHR_META_DROP_MASK_BITS",
    "AHR_META_EFF_T",
    "AHR_META_EQ_EPOCH",
    "AHR_META_LEN",
    "AHR_META_RECENTER_EPOCH",
    "AHR_META_RESET_EPOCH",
    "AHR_META_WS_CRC64",
    "AHR_SD_ACC",
    "AHR_SD_CUR",
    "AHR_SD_DELTA",
    "AHR_SD_QW",
    "AHR_SD_QX",
    "AHR_SD_QY",
    "AHR_SD_QZ",
    "AHR_SD_ROWS",
    "AHR_SD_UPY",
    "AHR_SD_YAW",
    "AHR_U8_LEN",
    "AHR_U_BG_FUSION_ACTIVE",
    "AHR_U_BG_GAZE_ACT",
    "AHR_U_CAL_CH_LOCKED",
    "AHR_U_CALIBRATED_MOUNTING_MODE",
    "AHR_U_CAL_LOCKED",
    "AHR_U_CAL_LOCKED_MOUNT_ONLY",
    "AHR_U_COUP_CAL_LOCKED",
    "AHR_U_COUP_PAUSED_POSTURE",
    "AHR_U_COUP_SIDEWAYS_GAZE",
    "AHR_U_COUP_SVF_BAND_OK",
    "AHR_U_ENABLED",
    "AHR_U_HAD_NON_UP",
    "AHR_U_HAS_BG_TARGET",
    "AHR_U_HAS_EVAL",
    "AHR_U_HAS_LEFT_ARM",
    "AHR_U_HAS_NET",
    "AHR_U_HAS_PREV_5HZ",
    "AHR_U_HAS_RIGHT_ARM",
    "AHR_U_HAS_WAIST",
    "AHR_U_HMD_STABILIZING",
    "AHR_U_LAST_BG_BODY_OK",
    "AHR_U_LAST_HMD_OFF_HEAD",
    "AHR_U_LAST_SVF_BAND_OK",
    "AHR_U_LIVE_GAZE_ACT",
    "AHR_U_LIVE_UPRIGHT_NOW",
    "AHR_U_MOTION_SINCE_INFER",
    "AHR_U_PAUSED_CALIB",
    "AHR_U_PAUSED_TRACK",
    "AHR_U_RECENT_POSTURE_HOLD",
    "AHR_U_RING25_READY",
    "AHR_U_SEATED_DRIFT_ENABLED",
    "AHR_U_WAS_SEATED",
    "ALL_EDGES",
    "AhrState",
    "AutoHeadingRecovery",
    "ControlTarget",
    "CouplingState",
    "FusedHeadingResult",
    "GREEN_MIN_EIG_BG",
    "HeadingSnapshot",
    "LiveControl",
    "LiveCoupling",
    "OBS_BRIDGED",
    "OBS_OBSERVED",
    "OBS_UNOBSERVABLE",
    "Svf4HeadingResult",
    "ahr_apply_downstream_njit",
    "ahr_bump_eq_epoch_njit",
    "ahr_clear_background_delta_njit",
    "ahr_comb_tgt_slot_njit",
    "ahr_copy_yaw_sincos7_njit",
    "ahr_finish_infer_njit",
    "ahr_finish_infer_yc_njit",
    "ahr_ingest_post_seated_njit",
    "ahr_ingest_pre_seated_njit",
    "ahr_on_hmd_stabilizing_njit",
    "ahr_on_recenter_shift_njit",
    "ahr_on_unpause_tracking_njit",
    "ahr_prepare_infer_njit",
    "ahr_reset_full_njit",
    "ahr_reset_mounting_njit",
    "ahr_reset_yaw_njit",
    "ahr_set_calibrated_mounting_mode_njit",
    "ahr_set_paused_for_calibration_njit",
    "ahr_set_paused_for_tracking_njit",
    "ahr_step_bg_fusion_njit",
    "ahr_step_bg_fusion_yc_njit",
    "ahr_step_mhe_dt_njit",
    "ahr_update_topology_njit",
    "fnv1a64_ws_njit",
    "fuse_unified_factor_graph_njit",
    "make_ahr_state",
    "solve_svf4_factor_graph_njit",
    "woodburyInfoPredict9x9",
    "woodbury_info_predict_9x9",
    "get_ahr_cfunc_addr",
]


# ---------------------------------------------------------------------------
# Lazy @cfunc(cache=True) C-ABI seam (zero eager compile at import time)
# ---------------------------------------------------------------------------

import threading as _seam_threading
from numba import carray as _seam_carray
from shark_py.shark.seam_abi import (
    ABI_OT_EB_GREEN as _OT_EB_GREEN,
    ABI_OT_EB_SLIP as _OT_EB_SLIP,
    ABI_OT_EF_SNAP_MEIG as _OT_EF_SNAP_MEIG,
    AHR_OP_APPLY_DOWNSTREAM as _AHR_OP_APPLY_DOWN,
    AHR_OP_COMB_TGT_9 as _AHR_OP_COMB_TGT_9,
    AHR_OP_INGEST_POST as _AHR_OP_INGEST_POST,
    AHR_OP_INGEST_PRE as _AHR_OP_INGEST_PRE,
    AHR_OP_ON_RECENTER as _AHR_OP_ON_RECENTER,
    AHR_OP_STEP_BG_FUSION as _AHR_OP_STEP_BG_FUSION,
    AHR_PTR_BG_PUB_LSP as _AHR_P_BG_LSP,
    AHR_PTR_BG_PUB_ME as _AHR_P_BG_ME,
    AHR_PTR_BG_PUB_OBS as _AHR_P_BG_OBS,
    AHR_PTR_BG_PUB_SIG as _AHR_P_BG_SIG,
    AHR_PTR_DYN_YAW_FOR_HDG as _AHR_P_YAW_HDG,
    AHR_PTR_OTPE_ACOM as _AHR_P_OT_ACOM,
    AHR_PTR_OTPE_AF as _AHR_P_OT_AF,
    AHR_PTR_OTPE_AHCOM as _AHR_P_OT_AHCOM,
    AHR_PTR_OTPE_AHF as _AHR_P_OT_AHF,
    AHR_PTR_OTPE_KCOM as _AHR_P_OT_KCOM,
    AHR_PTR_OTPE_KF as _AHR_P_OT_KF,
    AHR_PTR_OTPE_RADJ as _AHR_P_OT_RADJ,
    AHR_PTR_PS_F64 as _AHR_P_PS_F64,
    AHR_PTR_PS_I64 as _AHR_P_PS_I64,
    AHR_PTR_PS_U8 as _AHR_P_PS_U8,
    AHR_PTR_SKEL_LROT as _AHR_P_SKEL_LROT,
    SEAM_N_BONES as _AHR_N_BONES,
    SIG_SEAM as _AHR_SIG_SEAM,
    int_to_voidptr as _seam_i2p,
)


def _ahr_cfunc_entry(ptrs, iargs, fargs):
    ahr = AhrState(
        _seam_carray(_seam_i2p(ptrs[0]), (600, 36), np.float32),
        _seam_carray(_seam_i2p(ptrs[1]), (600, 21), np.float32),
        _seam_carray(_seam_i2p(ptrs[2]), (600,), np.int64),
        _seam_carray(_seam_i2p(ptrs[3]), (36,), np.float32),
        _seam_carray(_seam_i2p(ptrs[4]), (3,), np.float64),
        _seam_carray(_seam_i2p(ptrs[5]), (750, 27), np.float64),
        _seam_carray(_seam_i2p(ptrs[6]), (750, 81), np.float64),
        _seam_carray(_seam_i2p(ptrs[7]), (750, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[8]), (750, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[9]), (750, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[10]), (750, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[11]), (750, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[12]), (750,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[13]), (750,), np.float64),
        _seam_carray(_seam_i2p(ptrs[14]), (750,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[15]), (750,), np.int32),
        _seam_carray(_seam_i2p(ptrs[16]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[17]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[18]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[19]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[20]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[21]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[22]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[23]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[24]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[25]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[26]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[27]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[28]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[29]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[30]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[31]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[32]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[33]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[34]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[35]), (7,), np.float64),
        _seam_carray(_seam_i2p(ptrs[36]), (7,), np.float64),
        _seam_carray(_seam_i2p(ptrs[37]), (16,), np.float64),
        _seam_carray(_seam_i2p(ptrs[38]), (8, 9), np.bool_),
        _seam_carray(_seam_i2p(ptrs[39]), (2,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[40]), (6, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[41]), (7, 9, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[42]), (9, 9), np.float64),
        _seam_carray(_seam_i2p(ptrs[43]), (9, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[44]), (9, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[45]), (9, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[46]), (3, 7), np.float64),
        _seam_carray(_seam_i2p(ptrs[47]), (25,), np.float64),
        _seam_carray(_seam_i2p(ptrs[48]), (25,), np.int64),
        _seam_carray(_seam_i2p(ptrs[49]), (32,), np.uint8),
    )
    op = iargs[0]
    if op == _AHR_OP_INGEST_PRE:
        bm = iargs[1]
        rl = _seam_carray(_seam_i2p(ptrs[_AHR_P_OT_RADJ]), (81,), np.float64)
        return int(ahr_ingest_pre_seated_njit(
            ahr,
            (bm & 1) != 0,
            (bm & 2) != 0,
            (bm & 4) != 0,
            (bm & 8) != 0,
            (bm & 16) != 0,
            iargs[2],
            (bm & 32) != 0,
            (bm & 64) != 0,
            (bm & 128) != 0,
            (bm & 256) != 0,
            rl,
            iargs[3],
        ))
    if op == _AHR_OP_INGEST_POST:
        fl = iargs[1]
        bm = iargs[2]
        rl = _seam_carray(_seam_i2p(ptrs[_AHR_P_OT_RADJ]), (81,), np.float64)
        a_f = _seam_carray(_seam_i2p(ptrs[_AHR_P_OT_AF]), (27,), np.float64)
        k_f = _seam_carray(_seam_i2p(ptrs[_AHR_P_OT_KF]), (81,), np.float64)
        ah_f = _seam_carray(_seam_i2p(ptrs[_AHR_P_OT_AHF]), (3,), np.float64)
        a_com = _seam_carray(_seam_i2p(ptrs[_AHR_P_OT_ACOM]), (3,), np.float64)
        k_com = _seam_carray(_seam_i2p(ptrs[_AHR_P_OT_KCOM]), (9,), np.float64)
        ah_com = _seam_carray(_seam_i2p(ptrs[_AHR_P_OT_AHCOM]), (3,), np.float64)
        ps_f64 = _seam_carray(_seam_i2p(ptrs[_AHR_P_PS_F64]), (16,), np.float64)
        ps_i64 = _seam_carray(_seam_i2p(ptrs[_AHR_P_PS_I64]), (8,), np.int64)
        ps_u8 = _seam_carray(_seam_i2p(ptrs[_AHR_P_PS_U8]), (12,), np.uint8)
        entered = int(_ahr_ingest_post_seated_core_njit(
            ahr, fl,
            (bm & 1) != 0, (bm & 2) != 0, (bm & 4) != 0,
            (bm & 8) != 0, (bm & 16) != 0, (bm & 32) != 0, (bm & 64) != 0,
            (bm & 128) != 0,
            a_f, k_f, ah_f, rl,
            a_com, k_com, ah_com, (bm & 256) != 0,
            fargs[0], iargs[3], fargs[1], iargs[4], iargs[5], iargs[6],
            (bm & 512) != 0, ps_f64, ps_i64, ps_u8,
        ))
        if entered != 0:
            if ahr.u8[AHR_U_ENABLED] == 0 or ahr.u8[AHR_U_PAUSED_CALIB] != 0 or ahr.u8[AHR_U_PAUSED_TRACK] != 0 or ahr.u8[AHR_U_HAS_NET] == 0:
                sc = -1
            elif float(ahr.i64[AHR_I_RING5_N]) * SAMPLE_DT_5 < float(MIN_5HZ_FRAMES) * SAMPLE_DT_5:
                sc = 0
            elif ahr.f64[AHR_F_LAST_UP_FRAC] < UPRIGHT_FRAC_MIN:
                sc = 3
            else:
                ma = 0.0
                mt = 0.0
                for k in range(9):
                    va = abs(ahr.applied_deg[k])
                    vt = abs(ahr_comb_tgt_slot_njit(ahr, k))
                    if va > ma:
                        ma = va
                    if vt > mt:
                        mt = vt
                sc = 1 if (ma > 0.5 or mt > 0.5) else 2
            iargs[7] = sc
        return entered
    if op == _AHR_OP_STEP_BG_FUSION:
        yaw_hdg = _seam_carray(_seam_i2p(ptrs[_AHR_P_YAW_HDG]), (9,), np.float64)
        pub_obs = _seam_carray(_seam_i2p(ptrs[_AHR_P_BG_OBS]), (9,), np.int32)
        pub_sig = _seam_carray(_seam_i2p(ptrs[_AHR_P_BG_SIG]), (9,), np.float64)
        pub_me = _seam_carray(_seam_i2p(ptrs[_AHR_P_BG_ME]), (9,), np.float64)
        pub_lsp = _seam_carray(_seam_i2p(ptrs[_AHR_P_BG_LSP]), (81,), np.float64)
        fa19 = _seam_carray(fargs, (19,), np.float64)
        ot_me = fa19[3:12]
        if iargs[6] != 0:
            _ahr_step_bg_fusion_core_njit(
                ahr, iargs[1] != 0, iargs[2], iargs[3], iargs[4], fargs[0],
                yaw_hdg, pub_obs, pub_sig, pub_me, ot_me, pub_lsp,
                fargs[1], fargs[2], iargs[5], True, fa19[12:19],
            )
        else:
            _ahr_step_bg_fusion_core_njit(
                ahr, iargs[1] != 0, iargs[2], iargs[3], iargs[4], fargs[0],
                yaw_hdg, pub_obs, pub_sig, pub_me, ot_me, pub_lsp,
                fargs[1], fargs[2], iargs[5], False, ahr.down_y7,
            )
        return 0
    if op == _AHR_OP_APPLY_DOWN:
        bm = iargs[1]
        lrot = _seam_carray(_seam_i2p(ptrs[_AHR_P_SKEL_LROT]), (_AHR_N_BONES, 4), np.float64)
        return int(ahr_apply_downstream_njit(
            ahr, lrot,
            (bm & (1 << 0)) != 0,
            (bm & (1 << 1)) != 0,
            (bm & (1 << 2)) != 0,
            (bm & (1 << 3)) != 0,
            (bm & (1 << 4)) != 0,
            (bm & (1 << 5)) != 0,
            (bm & (1 << 6)) != 0,
            (bm & (1 << 7)) != 0,
            (bm & (1 << 8)) != 0,
            (bm & (1 << 9)) != 0,
            (bm & (1 << 10)) != 0,
            (bm & (1 << 11)) != 0,
            (bm & (1 << 12)) != 0,
            (bm & (1 << 13)) != 0,
            (bm & (1 << 14)) != 0,
            (bm & (1 << 15)) != 0,
            (bm & (1 << 16)) != 0,
            (bm & (1 << 17)) != 0,
            (bm & (1 << 18)) != 0,
            (bm & (1 << 19)) != 0,
            (bm & (1 << 20)) != 0,
            (bm & (1 << 21)) != 0,
            (bm & (1 << 22)) != 0,
        ))
    if op == _AHR_OP_ON_RECENTER:
        ahr_on_recenter_shift_njit(ahr)
        return 0
    if op == _AHR_OP_COMB_TGT_9:
        for k in range(9):
            fargs[k] = ahr_comb_tgt_slot_njit(ahr, k)
        return 0
    return -1


_AHR_CFUNC = None
_AHR_CFUNC_LOCK = _seam_threading.Lock()


def get_ahr_cfunc_addr() -> int:
    """Lazily compile/load the AutoHeadingRecovery @cfunc seam and return its native C address."""
    global _AHR_CFUNC
    from numba.core import config as _nb_config
    if _nb_config.DISABLE_JIT:
        return 0
    cf = _AHR_CFUNC
    if cf is None:
        with _AHR_CFUNC_LOCK:
            cf = _AHR_CFUNC
            if cf is None:
                from numba import cfunc as _nb_cfunc
                cf = _nb_cfunc(_AHR_SIG_SEAM, nopython=True, cache=True)(_ahr_cfunc_entry)
                _AHR_CFUNC = cf
    return int(cf.address)
