"""Background Reference Estimator (NumPy + Numba @njit port of BackgroundReferenceEstimator.kt @ 0b6adc1a4)."""
from __future__ import annotations
import logging, math, os, threading, time
from dataclasses import dataclass
from enum import Enum
from typing import Any, NamedTuple, Optional
import numpy as np
from numba import njit
from numba.extending import register_jitable
from shark_py.shark.ik_capture_buffer import resolve_controller_tracker
from shark_py.shark.ik_math import cyclic_jacobi_symmetric, hmd_yaw_rad_from_mat3, invert_spd_diag_from_cholesky, solve_spd_cholesky, svd_2x2_scatter, vertical_yaw_rad_from_mat3, wrap_rad
from shark_py.slimevr.human_skeleton import SkeletonConfigOffsets
from shark_py.slimevr.math_quat import qto_mat3_s, wrap_deg
from shark_py.slimevr.tracker import TrackerPosition

_LOG = logging.getLogger(__name__)
NUM_IMUS, NUM_EDGES_TOTAL, MOUNT_SLOTS, EDGE_HIP_CHEST_DIRECT, CAL_PRIOR_HIST_CAP, OBS_UNOBSERVABLE, OBS_BRIDGED, OBS_OBSERVED, MAX_ARENA_BYTES = 9, 9, 7, 8, 8, 0, 1, 2, 6_815_744
RING_CAP, RING_MASK, GUARD_SLOTS, MAX_WIN, MAX_CACHE, MAX_GRID, MAX_PAD, MAX_SEGS, RESET_RING_CAP, HUBER_CAP, SORT_BUF_CAP, ARM_HMM_K, ARM_HMM_MAX_BINS, AA_CHANNELS = 16_384, 16_383, 64, 15_000, 7_500, 610, 128, 8, 32, 256, 256, 180, 46, 70
DEG_TO_RAD, RAD_TO_DEG, Z_BUTTER, INV_I16, SQRT_4P5 = math.pi / 180.0, 180.0 / math.pi, 0.7071067811865476, 1.0 / 32767.0, math.sqrt(4.5)
COS_20_DEG, COS_25_DEG, COS_40_DEG, COS_82_DEG = (math.cos(a * DEG_TO_RAD) for a in (20.0, 25.0, 40.0, 82.0))
HAND_FREEZE_STREAK_STATIC, HAND_FREEZE_STREAK_MOVING, ARM_MIN_CLEAN_SUBSEG, ARM_PACK_STRIDE, ARM_HMM_DT_BIN_S, ARM_HMM_TILT_MIN_DEG, ARM_HMM_D_SPAN_MIN_M, ARM_HMM_D_REACH_MARGIN_M = 25, 10, 25, 12, 8.0, 22.0, 0.08, 0.03
ARM_HMM_CAUCHY_DELTA_M, ARM_HMM_SIGMA_GEOM_M, ARM_HMM_TAU_CORR_S, ARM_HMM_Q_DEG_RT_S, ARM_HMM_RST_CONT_SIG_DEG, ARM_HMM_RST_P_SLIP, ARM_HMM_RST_SLIP_SIG_DEG, ARM_HMM_RST_PRIOR_SIG_DEG = 0.055, 0.040, 8.0, 0.30, 0.50, 0.005, 45.0, 35.0
ARM_HMM_HG1_Q_DEG_RT_S, ARM_HMM_HG1_THRESH_G, ARM_HMM_HG1_GRAV_MS2, ARM_HMM_HG1_ACC_CAP_MS2, ARM_HMM_HG1_SIG_WIDE_DEG, ARM_HMM_HG1_SIG_MAX_DEG = 8.0, 1.0, 9.81, 50.0, 1.8, 25.0
ARM_HMM_GRIP_CTRL_M, ARM_HMM_GRIP_CTRL_SIG_M, ARM_HMM_GRIP_HAND_M, ARM_HMM_GRIP_HAND_SIG_M, ARM_HMM_MAX_HAND_SPD_MS, ARM_HMM_SIG_MIN_DEG, ARM_HMM_SIG_MAX_DEG, ARM_HMM_PUB_SIG_FLOOR_DEG, ARM_HMM_UNIF_SLIP = 0.095, 0.025, 0.015, 0.025, 4.5, 2.5, 45.0, 3.5, 1e-4
ARM_HMM_LOC_HALF_CELLS, ARM_HMM_FAR_CELLS, ARM_HMM_G8_SLOC_MIN, ARM_HMM_G8_SIG_MAX_DEG, ARM_HMM_G8_MFAR_MIN_NATS = 15, 22, 0.85, 10.0, 3.0
ARM_CH1_SCHUR_GUARD_MAX, ARM_CH1_SCHUR_GUARD_DPSI_DEG = 0.25, 10.0
ARM_CH2_SIGMA_PLANE_M, ARM_CH2_BETA_EXT_RAD, ARM_CH2_PHI0_RAD = 0.08, 15.0 * DEG_TO_RAD, 115.0 * DEG_TO_RAD
ARM_CH2_PHI_MIN_RAD, ARM_CH2_PHI_FULL_RAD, ARM_CH2_TILT_FULL_DEG, ARM_CH2_TILT_MAX_DEG = 45.0 * DEG_TO_RAD, 90.0 * DEG_TO_RAD, 22.0, 45.0
ARM_CH2_M_CLAMP_RAD, ARM_CH2_MIN_STD_M, ARM_CH2_SIG_CAL_MAX_DEG, ARM_CH2_NEAR_C1_S, ARM_CH2_PHI_CAL_MIN_RAD, ARM_CH2_TILT_CAL_MAX_DEG = 35.0 * DEG_TO_RAD, 0.015, 8.0, 60.0, 55.0 * DEG_TO_RAD, 45.0
ARM_CH2_M_TAU_S = -30.0 / math.log(0.75)
STAND_Y_TAU_S = -30.0 / math.log(0.7)
MAX_AGE_MS, HMD_FROZEN_MIN_S, GAP_RESET_S, PUSH_INTERVAL_NS, DISCONT_PAD_FRAMES, WINDOW_S, STRIDE_S, LAG_NOMINAL_S, DEFAULT_REPLAY_LATENCY_S, SVF4_FC_HZ, GRID_STEP_S, WIN_HALF_S, OVERLAP_DIV = 50.0, 0.060, 0.15, 19_800_000, 18, 300.0, 15.0, 15.0, 0.5, 4.2, 0.5, 2.0, 8.0
MIN_EDGE_INFO_BG, STRAP_LAM, STRAP_WARM_LAM, STRAP_N_IRLS, GREEN_MIN_EIG_BG, TORSO_K_FROB_MIN, TORSO_K_FROB_FULL, DEFAULT_HEAD_SHIFT, DEFAULT_NECK_LENGTH = 35.0, 20.0, 150.0, 4, 12.0, 1.2, 2.8, 0.08, 0.145
CH_LEV_ERR_HMD_M, CH_LEV_ERR_CHEST_M, CH_VNECK_FLOOR_MS, CH_OBS_MIN_EQUIV = 0.030, 0.030, 0.030, 5.0
CH_COM_RHO_HALF, CH_COM_SOLO_MAX_RHO = 0.15, 0.18
CH_SIG_ROT_REF_DEG, CH_RHO_REF, CH_TRANS_ETA_V_MS, CH_GAZE_COUPLE_GAIN, CH_SIG_TRANS_REF_DEG = 5.0, 0.20, 0.100, 2.0, 4.0
CAL_WINDOW_MAX_S = 60.0
STRAP_PRIOR_TAU_S = 1800.0
M4A_EDGE_COUNT, M4A_EDGE_MASK = 6, 0x3F
M4A_MIN_EIG_WIN, M4A_MIN_MEAN_KFROB, M4A_MAX_REL_RMS, M4A_MAX_REL_RMS_E0 = 25.0, 1.2, 0.35, 0.55
M4A_BOUNCE_RMS_TORSO_MAX, M4A_BOUNCE_RMS_LEG_MAX, M4A_BOUNCE_RATIO_MAX, M4A_MIN_WINDOW_DUR_S, M4A_FALLBACK_LAM = 0.60, 1.35, 0.95, 239.0, 2.0
BOUNCE_BP_LO_HZ, BOUNCE_BP_HI_HZ = 5.0, 14.0
ARM_DEFF_GRID_MAX, ARM_DEFF_ACC_W_MAX, ARM_DEFF_ACC_DECAY = 25, 24.0, 0.98
ARM_DEFF_ACC_TAU_S = -30.0 / math.log(ARM_DEFF_ACC_DECAY)
ARM_DEFF_DIV_GUARD_M, ARM_DEFF_DIV_GUARD_MIN_WIN_W = 0.055, 6.0
ARM_DEFF_LR_GATE_M, ARM_DEFF_LR_MIN_G45_BINS, ARM_DEFF_LR_WEIGHT = 0.035, 4, 0.5
ARM_DEFF_META_STRIDE = 11
ADM_NOK, ADM_NBINS, ADM_HOTPLUG, ADM_CLEAN_G45_BINS, ADM_WIN_W, ADM_EXIT_W, ADM_COMB_W, ADM_SINGLE_D, ADM_CLEAN_OK, ADM_ACC_CLEARED, ADM_ORIG_D = range(11)
AA_FC_HZ = 12.0; AA_WN = 2.0 * math.pi * AA_FC_HZ; AA_SIG = Z_BUTTER * AA_WN; AA_WD = AA_WN * math.sqrt(1.0 - Z_BUTTER * Z_BUTTER); AA_INV_WD, AA_SIG_OVER_WD, AA_NEG_WN2_OVER_WD = 1.0 / AA_WD, AA_SIG / AA_WD, -AA_SIG * AA_SIG / AA_WD - AA_WD
Q_ACT_VAR, Q_DEAD_VAR, YAW_CONT_SIGMA_RAD, YAW_CONT_CAUCHY_RAD, YAW_CONT_SLIP_RAD, YAW_CONT_P_SLIP = (0.70 * DEG_TO_RAD) ** 2, (1.50 * DEG_TO_RAD) ** 2, 0.25 * DEG_TO_RAD, 3.0 * DEG_TO_RAD, 35.0 * DEG_TO_RAD, 0.04
YAW_CONT_CONF_INFO_RAD2 = 1.0 / ((10.0 * DEG_TO_RAD) ** 2)
DEFAULT_CHEST_HEAD_U, WIDE_RESET_PRIOR_SIGMA_DEG = np.array([0.0, 0.30, 0.0], np.float64), np.array([6.0, 6.0, 6.0, 15.0, 15.0, 15.0, 15.0, 20.0, 20.0], np.float64)
EDGE_PARENT, EDGE_CHILD, GROUP1_EDGES, GROUP2_CHEST_PARENT_EDGES, LEG_EDGES, TORSO_CHECK_EDGES = (np.array(x, np.int32) for x in ([0, 1, 0, 0, 3, 4, 2, 2, 0], [1, 2, 3, 4, 5, 6, 7, 8, 2], [0, 2, 3, 8], [6, 7], [4, 5], [0, 1, 8]))
RFLAG_NAT_OK, RFLAG_LHAND_OK, RFLAG_RHAND_OK, RFLAG_BAD_BASE, RFLAG_DISCONT, RFLAG_PAUSE, RFLAG_MODE_6T, RFLAG_HAS_L_ARM, RFLAG_HAS_R_ARM, RFLAG_LHAND_FROZEN, RFLAG_RHAND_FROZEN = (1 << k for k in range(9, 20))
SFLAG_BAD_GLOBAL, SFLAG_ALL_VALID, SFLAG_UPRIGHT_ACT, SFLAG_SIT, SFLAG_KNEEL, SFLAG_LIE, SFLAG_EXIT_SLICE, SFLAG_STRICT_UP = (1 << k for k in range(8))
_SFLAG_NON_STAND, GRID_OBS_STRIDE, GOBS_DNET, GOBS_INFE, GOBS_RE, GOBS_DCH, GOBS_INFCH, GOBS_RCH = SFLAG_BAD_GLOBAL | SFLAG_SIT | SFLAG_KNEEL | SFLAG_LIE, 30, 0, 9, 18, 27, 28, 29
HMM_LL_OFF, HMM_ALPHA_OFF, HMM_BETA_CUR_OFF, HMM_BETA_NEXT_OFF, HMM_WORK_A_OFF, HMM_WORK_B_OFF, HMM_BIN_META_OFF, HMM_BIN_META_STRIDE = 0, ARM_HMM_MAX_BINS * ARM_HMM_K, 2 * ARM_HMM_MAX_BINS * ARM_HMM_K, (2 * ARM_HMM_MAX_BINS + 1) * ARM_HMM_K, (2 * ARM_HMM_MAX_BINS + 2) * ARM_HMM_K, (2 * ARM_HMM_MAX_BINS + 3) * ARM_HMM_K, (2 * ARM_HMM_MAX_BINS + 4) * ARM_HMM_K, 12
BM_TSESS, BM_TREL, BM_WEFF, BM_SEG, BM_Q0, BM_Q1, BM_MED_RES, BM_MAD_RES, BM_THSM, BM_SIGLOC, BM_SLOC, BM_MFAR = range(12)
LOCW_ARM_PRIOR_SNAP, LOCW_ARM_PRIOR_CAND, LOCW_DEFF_SCORES = 0, 2 * ARM_HMM_K, 4 * ARM_HMM_K; LOCW_KERN_WORK = LOCW_DEFF_SCORES + 64; LOCW_SEG_OK_START = LOCW_KERN_WORK + ARM_HMM_K; LOCW_SEG_OK_END = LOCW_SEG_OK_START + MAX_SEGS; LOCW_BIN_SWAP = LOCW_SEG_OK_END + MAX_SEGS; LOCW_BIN_HAS_RES = LOCW_BIN_SWAP + ARM_HMM_MAX_BINS; LOCW_ARM_SNAP_META = LOCW_BIN_HAS_RES + ARM_HMM_MAX_BINS; LOCW_BIN_MED_ABS = LOCW_ARM_SNAP_META + 8
LOCW_BIN_G45_OK = LOCW_BIN_MED_ABS + ARM_HMM_MAX_BINS
LOCW_ARM_ACC_SNAP_LOSS = LOCW_BIN_G45_OK + ARM_HMM_MAX_BINS
LOCW_ARM_ACC_SNAP_W = LOCW_ARM_ACC_SNAP_LOSS + 2 * ARM_DEFF_GRID_MAX
LOCW_ARM_WIN_CURVE = LOCW_ARM_ACC_SNAP_W + 2
LOCW_ARM_EXIT_CURVE = LOCW_ARM_WIN_CURVE + 2 * ARM_DEFF_GRID_MAX
LOCW_ARM_COMB_NUM = LOCW_ARM_EXIT_CURVE + 2 * ARM_DEFF_GRID_MAX
LOCW_ARM_ACC_CAND_LOSS = LOCW_ARM_COMB_NUM + 2 * ARM_DEFF_GRID_MAX
LOCW_ARM_ACC_CAND_W = LOCW_ARM_ACC_CAND_LOSS + 2 * ARM_DEFF_GRID_MAX
LOCW_ARM_ACC_CAND_ACT = LOCW_ARM_ACC_CAND_W + 2
LOCW_ARM_DEFF_META = LOCW_ARM_ACC_CAND_ACT + 2
LOCW_ARM_SEG_ACC = LOCW_ARM_DEFF_META + 2 * ARM_DEFF_META_STRIDE
LOCW_ARM_SUB_CURVE = LOCW_ARM_SEG_ACC + ARM_DEFF_GRID_MAX
LOCW_ARM_PACKED_SIDE = LOCW_ARM_SUB_CURVE + ARM_DEFF_GRID_MAX
LOCW_ARM_SNAP_LOGP_CH1 = LOCW_ARM_PACKED_SIDE + 1
LOCW_ARM_CAND_LOGP_CH1 = LOCW_ARM_SNAP_LOGP_CH1 + 2 * ARM_HMM_K
LOCW_ARM_SNAP_META_CH1 = LOCW_ARM_CAND_LOGP_CH1 + 2 * ARM_HMM_K
LOCW_BIN_STEP_HG1 = LOCW_ARM_SNAP_META_CH1 + 6
LOCW_BIN_PRE_HG1 = LOCW_BIN_STEP_HG1 + ARM_HMM_MAX_BINS
GRID_LOCW_STRIDE, GRID_LF_STRIDE, GRID_VEC64_STRIDE, GV_THLOC, GV_MUF, GV_THSM, GV_QDIAG, GRID_BYTE_STRIDE, GB_WIN_ACT, GB_OBSLOC, GB_OBSST, GB_HIP_OK = 10, 45, 36, 0, 9, 18, 27, 20, 0, 1, 10, 19
GRID_DIAG32_STRIDE, GD_MUFP, GD_MUBP, GD_PFD, GD_PBD, GD_SIGSM, GD_LFPD, GD_LBPD, GD_UP_F, GD_SIT_F, GD_KNEEL_F, GD_LIE_F = 58, 0, 9, 18, 27, 27, 36, 45, 54, 55, 56, 57
COM_ACH_OFF, COM_WHMD_OFF, COM_SPARE_OFF, COM_VNECK_OFF, COM_WCH_OFF, COM_GAZE_OFF, ARM_CH_COL1_OFF, ARM_PHF_OFF, ARM_UARM_OFF, MNT_HY_OFF, MNT_SPD_OFF, MNT_WDIR_OFF, MNT_HRAT_OFF, MNT_BOUTC_OFF, MNT_BOUTZ0_OFF, MNT_BOUTZ1_OFF, MNT_DISTUP_OFF = 22_500, 45_000, 52_500, 67_500, 75_000, 82_500, 22_500, 45_000, 67_500, 45_000, 60_000, 75_000, 15_000, 30_000, 45_000, 60_000, 75_000
_TWO_PI = 2.0 * math.pi; _ARM_HMM_DPHI = _TWO_PI / ARM_HMM_K; ARM_HMM_PHI = -math.pi + np.arange(ARM_HMM_K, dtype=np.float64) * _ARM_HMM_DPHI; ARM_HMM_COS, ARM_HMM_SIN = np.cos(ARM_HMM_PHI), np.sin(ARM_HMM_PHI)
_lp_r = -0.5 * (ARM_HMM_PHI / (ARM_HMM_RST_PRIOR_SIG_DEG * DEG_TO_RAD)) ** 2; ARM_HMM_LP_RST = _lp_r - (float(np.max(_lp_r)) + math.log(max(float(np.sum(np.exp(_lp_r - float(np.max(_lp_r))))), 1e-300)))
_k7_r = np.exp(-((np.arange(-3, 4, dtype=np.float64) * _ARM_HMM_DPHI) ** 2) * (0.5 / max(ARM_HMM_Q_DEG_RT_S * DEG_TO_RAD * math.sqrt(ARM_HMM_DT_BIN_S), 0.25 * _ARM_HMM_DPHI) ** 2))
ARM_HMM_K7_STEP, ARM_HMM_COS_COARSE2, ARM_HMM_SIN_COARSE2, ARM_HMM_COS_COARSE4, ARM_HMM_SIN_COARSE4 = _k7_r / max(float(np.sum(_k7_r)), 1e-300), np.ascontiguousarray(ARM_HMM_COS[::2]), np.ascontiguousarray(ARM_HMM_SIN[::2]), np.ascontiguousarray(ARM_HMM_COS[::4]), np.ascontiguousarray(ARM_HMM_SIN[::4])
for _a in (DEFAULT_CHEST_HEAD_U, WIDE_RESET_PRIOR_SIGMA_DEG, EDGE_PARENT, EDGE_CHILD, GROUP1_EDGES, GROUP2_CHEST_PARENT_EDGES, LEG_EDGES, TORSO_CHECK_EDGES, ARM_HMM_PHI, ARM_HMM_COS, ARM_HMM_SIN, ARM_HMM_LP_RST, ARM_HMM_K7_STEP, ARM_HMM_COS_COARSE2, ARM_HMM_SIN_COARSE2, ARM_HMM_COS_COARSE4, ARM_HMM_SIN_COARSE4): _a.setflags(write=False)

class _Atomic:
    __slots__ = ("_v", "_lk")
    def __init__(self, v: Any) -> None: self._v, self._lk = v, threading.Lock()
    get = lambda self: self._v
    def set(self, v: Any) -> None:
        with self._lk: self._v = v
    def incrementAndGet(self) -> int:
        with self._lk: self._v += 1; return self._v
    def compareAndSet(self, exp: Any, upd: Any) -> bool:
        with self._lk:
            if self._v != exp: return False
            self._v = upd; return True

class _I64Atomic:
    __slots__ = ("_a", "_i", "_lk")
    def __init__(self, arr: np.ndarray, idx: int) -> None: self._a, self._i, self._lk = arr, int(idx), threading.Lock()
    def get(self) -> int: return int(self._a[self._i])
    def set(self, v: int) -> None:
        with self._lk: self._a[self._i] = int(v)
    def incrementAndGet(self) -> int:
        with self._lk:
            nv = int(self._a[self._i]) + 1
            self._a[self._i] = nv
            return nv
    def compareAndSet(self, exp: int, upd: int) -> bool:
        with self._lk:
            if int(self._a[self._i]) != int(exp): return False
            self._a[self._i] = int(upd); return True

class ResetType(Enum):
    START = 0; YAW = 1; MOUNTING = 2; FULL = 3; RECENTER = 4; STRAP_SLIP = 5; MOUNTING_ONLY = 6
    code = property(lambda self: int(self.value))

from shark_py.shark.cooperative_pacer import CooperativePacer

class BackgroundReferenceResult:
    _ARR_FIELDS = ("psiBgDeg", "lsPub9x9", "sigmaBgDeg", "obsState", "uBg", "gBg", "rhsBg", "hasRhsBg", "minEigBg", "slipCleanBg", "mBgDeg", "mountFisher", "armCtrlDeffM", "armCtrlSigmaDeg", "uWinBg", "windowStrapClean")
    __slots__ = ("valid", "solveSeq", "rc", "mountEpoch", "tPubSec", "tSolveSec", "windowEndTSec", "windowDurSec", "topologyMode6T", "hasLeftArm", "hasRightArm", "armCtrlActiveMask", "windowStrapCleanMask", *_ARR_FIELDS)
    def __init__(self) -> None:
        z = np.zeros; self.psiBgDeg, self.lsPub9x9, self.sigmaBgDeg, self.obsState = z(NUM_IMUS), z(81), np.full(NUM_IMUS, 90.0), z(NUM_IMUS, np.int32)
        self.uBg, self.gBg, self.rhsBg, self.hasRhsBg, self.minEigBg, self.slipCleanBg, self.mBgDeg, self.mountFisher, self.armCtrlDeffM, self.armCtrlSigmaDeg = z((NUM_EDGES_TOTAL, 6)), z((NUM_EDGES_TOTAL, 36)), z((NUM_EDGES_TOTAL, 6)), z(NUM_EDGES_TOTAL, np.bool_), z(NUM_EDGES_TOTAL), z(NUM_EDGES_TOTAL, np.bool_), z(MOUNT_SLOTS), z(MOUNT_SLOTS), z(2, np.float32), np.full(2, 90.0, np.float32)
        self.uWinBg, self.windowStrapClean = z(NUM_EDGES_TOTAL * 6, np.float64), z(NUM_EDGES_TOTAL, np.bool_); self.clear()
    def clear(self) -> None:
        self.valid = self.topologyMode6T = self.hasLeftArm = self.hasRightArm = False; self.solveSeq = self.rc = self.mountEpoch = self.armCtrlActiveMask = self.windowStrapCleanMask = 0; self.tPubSec = self.tSolveSec = self.windowEndTSec = self.windowDurSec = 0.0
        for k in self._ARR_FIELDS: getattr(self, k).fill(90.0 if k in ("sigmaBgDeg", "armCtrlSigmaDeg") else (False if k in ("hasRhsBg", "slipCleanBg", "windowStrapClean") else 0))
    def copyFrom(self, s: BackgroundReferenceResult) -> None:
        self.valid, self.solveSeq, self.rc, self.mountEpoch, self.tPubSec, self.tSolveSec, self.windowEndTSec, self.windowDurSec, self.topologyMode6T, self.hasLeftArm, self.hasRightArm, self.armCtrlActiveMask, self.windowStrapCleanMask = s.valid, s.solveSeq, s.rc, s.mountEpoch, s.tPubSec, s.tSolveSec, s.windowEndTSec, s.windowDurSec, s.topologyMode6T, s.hasLeftArm, s.hasRightArm, s.armCtrlActiveMask, s.windowStrapCleanMask
        for k in self._ARR_FIELDS: np.copyto(getattr(self, k), getattr(s, k))
    approxBytes = lambda self: NUM_IMUS * 20 + 81 * 8 + NUM_EDGES_TOTAL * (54 * 8 + 11) + MOUNT_SLOTS * 16 + 80

@dataclass(slots=True)
class BackgroundReferenceSnapshot:
    enabled: bool; running: bool; buffersAllocated: bool; allocatedBytes: int; valid: bool; solveSeq: int; solvesCompleted: int; solvesSkippedIdle: int; solvesAborted: int; lastSolveCpuMs: float; lastSolveWallMs: float; lastDutyCycle: float; ringFrames: int; ringSeconds: float; lastPubLagSec: float; rc: int; mountEpoch: int; obsSlots: int; greenStrapEdges: int; mountObservedSlots: int

@dataclass(slots=True)
class DiagSummary:
    segmentsSolved: int; yawChainsSmoothed: int; armFixBActiveMask: int; slipCount: int; bumpCount: int; exitingStrapFrames: int; abortedByOverwrite: bool; abortedByEpoch: bool

# Group A (Thread-1 ingest) index constants
BG_I_WRITE_START_SEQ, BG_I_WRITE_COMMIT_SEQ, BG_I_VALID_FLOOR_SEQ, BG_I_SOLVE_EPOCH = 0, 1, 2, 3
BG_I_CURRENT_RC, BG_I_CURRENT_MOUNT_EPOCH, BG_I_RST_WRITE_IDX, BG_I_RST_COUNT = 4, 5, 6, 7
BG_I_LAST_FRESH_VALID_MASK, BG_I_PRE_RESET_VALID_MASK, BG_I_LATEST_OPTICAL_MASK = 8, 9, 10
BG_I_FIRST_TICK_NS, BG_I_PREV_TICK_NS, BG_I_LAST_INGEST_NS, BG_I_LAST_PUSH_NS, BG_I_PREV_HAND_PUSH_NS = 11, 12, 13, 14, 15
BG_I_PEND_RST_SLOT_IDX, BG_I_PEND_RST_TIME_SLOT_IDX, BG_I_PEND_RST_TIME_RC, BG_I_RECENTER_EPOCH = 16, 17, 18, 19
BG_I_HAND_FRZ_STREAK_0, BG_I_HAND_FRZ_STREAK_1, BG_I_FROZEN_ONLINE_LOCKED_MASK, BG_I_PENDING_STRAP_REANCHOR_MASK = 20, 21, 22, 23
BG_INGEST_I64_LEN = 24

BG_F_HMD_FROZEN_ACCUM_S, BG_F_NOMINAL_LAG_S, BG_F_SOLVE_STRIDE_S = 0, 1, 2
BG_INGEST_F64_LEN = 4

BG_U_ENABLED, BG_U_RUN_MOUNTING_PASS, BG_U_RUN_ARM_FIX_B, BG_U_WARM_START, BG_U_USE_CAL_DEBIAS, BG_U_AA_NEED_RESET = 0, 1, 2, 3, 4, 5
BG_U_PAUSED_CALIB, BG_U_PAUSED_TRACKING, BG_U_HMD_STABILIZING, BG_U_PEND_RC_JUMP, BG_U_PEND_YAW_DHW_CAP = 6, 7, 8, 9, 10
BG_U_HAS_LAST_FRESH_HMD, BG_U_HAS_PREV_RAW_HMD, BG_U_HAS_PREV_HMD_FRZ, BG_U_POOL_BAD_BASE, BG_U_POOL_DISCONT, BG_U_POOL_PAUSE = 11, 12, 13, 14, 15, 16
BG_U_LAST_TOPO_6T, BG_U_LAST_HAS_L_ARM, BG_U_LAST_HAS_R_ARM, BG_U_ARENA_ALLOCATED = 17, 18, 19, 20
BG_U_ING_FRESH_OFF, BG_U_HAS_PREV_RAW_HAND_OFF, BG_U_HAS_PREV_ARM_FRZ_OFF = 21, 30, 32
BG_U_CALIBRATED_MOUNTING_MODE, BG_U_HAS_FROZEN_ONLINE_U = 34, 35
BG_INGEST_U8_LEN = 40

# Packed Group A ing_f64 offsets (total 400)
ING_LAST_FRESH_Q4, ING_LAST_FRESH_ACC3, ING_PRE_RESET_Q4 = 0, 36, 63
ING_LAST_FRESH_HMD_POS, ING_LAST_FRESH_HMD_Q4, ING_PREV_RAW_HMD_POS, ING_PREV_RAW_HMD_Q4 = 99, 102, 106, 109
ING_PREV_HMD_POS_FRZ, ING_PREV_RAW_HAND_POS, ING_PREV_ARM_Q4_FRZ = 113, 116, 122
ING_Q4, ING_ACC, ING_HAND_POS, ING_HMD_POS, ING_HMD_Q4, ING_X_NOW70 = 130, 166, 193, 199, 202, 206
ING_U_NOM, ING_U_CH_NOM, ING_BONES, ING_FROZEN_ONLINE_U = 276, 330, 333, 346
BG_ING_F64_LEN = 400

# Bones offsets inside ING_BONES (13 floats)
BONE_HEAD_SHIFT, BONE_NECK_LEN, BONE_HIP_LEN, BONE_WAIST_LEN, BONE_L_CH, BONE_ULEG_LEN, BONE_LLEG_LEN, BONE_HIPS_W, BONE_SH_W, BONE_SH_DIST, BONE_UARM_LEN, BONE_LARM_LEN, BONE_EXP_H = range(13)

# Group B arena_chain_f64 offsets (total 2044)
CHN_DHW, CHN_LDIFF, CHN_QROB, CHN_MU_PRE, CHN_L_PRE, CHN_MU_POST, CHN_L_POST = 0, 72, 144, 216, 288, 936, 1008
CHN_SORT_BUF, CHN_U_PASS0, CHN_U_PASS1, CHN_U_CH0, CHN_U_CH1, CHN_SEG_MINEIG, CHN_CAL_EDGE_YAW = 1656, 1912, 1966, 2020, 2023, 2026, 2035
BG_CHAIN_F64_LEN = 2044

# Group B arena_work_f64 offsets (total 1465)
WK_SNAP_YAW_MU, WK_SNAP_YAW_L, WK_SNAP_MNT_C, WK_SNAP_MNT_S, WK_SNAP_MNT_F, WK_SNAP_CAL_YAW = 0, 9, 90, 97, 104, 111
WK_LOG_P_EXIT_ARM, WK_ARM_PRIOR_T, WK_ARM_DEFF_PREV, WK_ARM_CAND_T, WK_ARM_CAND_DEFF = 183, 543, 545, 547, 549
WK_MAT9_F, WK_MAT9_H, WK_VEC9_B, WK_VEC9_C, WK_VEC9_E, WK_VEC9_F, WK_VEC9_G, WK_VEC9_I, WK_VEC9_J, WK_MAT6_B, WK_VEC6_C = 551, 632, 713, 722, 731, 740, 749, 758, 767, 776, 812
WK_ARM_CH2_M_RAD, WK_ARM_CH2_M_VALID, WK_ARM_CH2_M_N = 818, 820, 822
WK_ARM_CH2_CAND_M_RAD, WK_ARM_CH2_CAND_M_VALID, WK_ARM_CH2_CAND_M_N = 824, 826, 828
WK_ARM_CH2_EN, WK_ARM_CH2_STATS = 830, 831
WK_ARM_DEFF_ACC_LOSS, WK_ARM_DEFF_ACC_W = 838, 888
WK_SNAP_FROZEN_ONLINE_U = 890
WK_WIN_TRK_BP_SQ, WK_WIN_TRK_LO_SQ, WK_WIN_TRK_KFROB, WK_WIN_TRK_UP_CNT, WK_WIN_TRK_EX_KFROB, WK_WIN_TRK_EX_CNT = 944, 953, 962, 971, 980, 989
WK_WIN_EDGE_REL_NUM, WK_WIN_EDGE_REL_DEN, WK_WIN_EDGE_REL_CNT, WK_WIN_EDGE_UWIN = 998, 1007, 1016, 1025
WK_VEC9_A, WK_VEC9_D = 1079, 1088
WK_ARM_CH2_M_T, WK_ARM_CH2_CAND_M_T = 1097, 1099
WK_LOG_P_EXIT_ARM_CH1, WK_ARM_PRIOR_T_CH1, WK_ARM_CAND_T_CH1 = 1101, 1461, 1463
BG_WORK_F64_LEN = 1465

# Group B arena_work_i32 offsets (total 16) & arena_work_bool offsets (total 116)
WKI_SNAP_CAL_RC, WKI_ARM_PRIOR_RC, WKI_ARM_CAND_RC, WKI_ARM_PRIOR_RC_CH1, WKI_ARM_CAND_RC_CH1 = 0, 8, 10, 12, 14
BG_WORK_I32_LEN = 16
WKB_SNAP_CAL_LOCK, WKB_SEG_SLIP, WKB_CAL_EDGE_LOCK, WKB_ARM_PRIOR_V, WKB_ARM_CAND_V = 0, 72, 81, 90, 92
WKB_WIN_EDGE_EXIT_OK, WKB_WIN_EDGE_STRAP_CLEAN, WKB_ARM_PRIOR_V_CH1, WKB_ARM_CAND_V_CH1 = 94, 103, 112, 114
BG_WORK_BOOL_LEN = 116

# Group B priors_f64 offsets (total 347)
PR_U_NOM_SNAP, PR_U_CH_NOM_SNAP, PR_BONES_SNAP = 0, 54, 57
PR_YAW_MU, PR_YAW_L, PR_YAW_CAND_ST, PR_YAW_CAND_MU, PR_YAW_CAND_L = 70, 79, 160, 164, 173
PR_MNT_C, PR_MNT_S, PR_MNT_F, PR_CAL_YAW = 254, 261, 268, 275
BG_PRIORS_F64_LEN = 347

# Group B solve_i64 / solve_f64 / solve_u8 indices
BG_SI_END_SEQ, BG_SI_VALID_FLOOR_SEQ, BG_SI_START_SEQ, BG_SI_N_WIN = 0, 1, 2, 3
BG_SI_SOLVE_EPOCH, BG_SI_RC, BG_SI_MOUNT_EPOCH, BG_SI_RECENTER_EPOCH = 4, 5, 6, 7
BG_SI_RST_WRITE_IDX, BG_SI_RST_COUNT, BG_SI_OPTICAL_MASK = 8, 9, 10
BG_SI_TRIGGER_NS, BG_SI_PUBLISH_AT_NS, BG_SI_SOLVE_SEQ_COUNTER = 11, 12, 13
BG_SI_CAUSAL_STAND_COUNT, BG_SI_YAW_PRIOR_RC, BG_SI_CAL_PRIOR_WR, BG_SI_CAL_PRIOR_LAST = 14, 15, 16, 17
BG_SI_SNAP_CAUSAL_COUNT, BG_SI_SNAP_YAW_RC, BG_SI_SNAP_CAL_WR, BG_SI_SNAP_CAL_LAST = 18, 19, 20, 21
BG_SI_DIAG_SEGS, BG_SI_DIAG_YCH, BG_SI_DIAG_ARM_MASK, BG_SI_DIAG_SLIPS, BG_SI_DIAG_BUMPS, BG_SI_DIAG_EXIT_FR = 22, 23, 24, 25, 26, 27
BG_SI_SOLVES_COMPLETED, BG_SI_SOLVES_SKIPPED, BG_SI_SOLVES_ABORTED, BG_SI_EXT_RC = 28, 29, 30, 31
BG_SI_SNAP_FROZEN_LOCKED_MASK, BG_SI_SNAP_PENDING_REANCHOR_MASK = 32, 33
BG_SOLVE_I64_LEN = 36

BG_SF_T_NOW_SEC, BG_SF_LAG_S, BG_SF_SOLVE_STRIDE_S, BG_SF_LAST_EXITED_T_SEC = 0, 1, 2, 3
BG_SF_CAUSAL_STAND_Y, BG_SF_YAW_PRIOR_T_SEC, BG_SF_SNAP_LAST_EXITED_T_SEC, BG_SF_SNAP_CAUSAL_Y = 4, 5, 6, 7
BG_SF_SNAP_YAW_T_SEC, BG_SF_LAST_PUB_LAG_S, BG_SF_WIN_EPOCH_DUR_S, BG_SF_LAST_SOLVE_T_SEC = 8, 9, 10, 11
BG_SF_SNAP_ARM_PSI_L, BG_SF_SNAP_ARM_PSI_R = 12, 13
BG_SOLVE_F64_LEN = 16

BG_SU_WARM_START, BG_SU_USE_CAL_DEBIAS, BG_SU_RUN_MOUNTING, BG_SU_RUN_ARM_FIX_B = 0, 1, 2, 3
BG_SU_YAW_PRIOR_VALID, BG_SU_SNAP_YAW_VALID, BG_SU_STRAP_PRIOR_HAS_DATA = 4, 5, 6
BG_SU_SNAP_READY, BG_SU_LAST_SOLVE_OK, BG_SU_DIAG_ABORT_OW, BG_SU_DIAG_ABORT_EP = 7, 8, 9, 10
BG_SU_CALIBRATED_MOUNTING_MODE, BG_SU_SNAP_HAS_FROZEN_ONLINE_U = 11, 12
BG_SU_SNAP_ARM_STATE_VALID, BG_SU_SNAP_ARM_ANCHORED_L, BG_SU_SNAP_ARM_ANCHORED_R = 13, 14, 15
BG_SOLVE_U8_LEN = 16

# Group C published (Thread-1) & pending (Thread-2) scalar indices
BG_PI_SOLVE_SEQ, BG_PI_RC, BG_PI_MOUNT_EPOCH, BG_PI_ARM_MASK = 0, 1, 2, 3
BG_PI_TRIGGER_NS, BG_PI_PUBLISH_AT_NS, BG_PI_PEND_SOLVE_EPOCH, BG_PI_PEND_RECENTER_EPOCH, BG_PI_WINDOW_STRAP_CLEAN_MASK = 4, 5, 6, 7, 8
BG_PF_T_PUB_SEC, BG_PF_T_SOLVE_SEC, BG_PF_WINDOW_END_T_SEC, BG_PF_WINDOW_DUR_SEC = 0, 1, 2, 3
BG_PU_VALID, BG_PU_TOPO_6T, BG_PU_HAS_L_ARM, BG_PU_HAS_R_ARM, BG_PU_HAS_PENDING = 0, 1, 2, 3, 4

BG_DI_SOLVE_SEQ, BG_DI_RC, BG_DI_MOUNT_EPOCH, BG_DI_ARM_MASK, BG_DI_SOLVE_EPOCH, BG_DI_RECENTER_EPOCH, BG_DI_EXT_RC, BG_DI_WINDOW_STRAP_CLEAN_MASK = 0, 1, 2, 3, 4, 5, 6, 7
BG_DF_T_PUB_SEC, BG_DF_T_SOLVE_SEC, BG_DF_WINDOW_END_T_SEC, BG_DF_WINDOW_DUR_SEC = 0, 1, 2, 3
BG_DU_VALID, BG_DU_TOPO_6T, BG_DU_HAS_L_ARM, BG_DU_HAS_R_ARM = 0, 1, 2, 3


class BgRefState(NamedTuple):
    # Group A: Thread-1 ingest SPSC ring, input scratch and configuration
    ring_t: np.ndarray
    ring_q3: np.ndarray
    ring_acc: np.ndarray
    ring_hp: np.ndarray
    ring_hq: np.ndarray
    ring_hand: np.ndarray
    ring_rc: np.ndarray
    ring_flags: np.ndarray
    aa_buf: np.ndarray
    aa_prev_q: np.ndarray
    aa_c: np.ndarray
    rst_i32: np.ndarray
    rst_t_sec: np.ndarray
    rst_f64: np.ndarray
    ing_f64: np.ndarray
    ingest_i64: np.ndarray
    ingest_f64: np.ndarray
    ingest_u8: np.ndarray
    input_fresh: np.ndarray
    input_quats: np.ndarray
    input_acc: np.ndarray
    # Group B: Thread-2 private double-buffered snapshot + arena work buffers + priors (39 arrays, <= 6.50 MiB)
    snap_t: np.ndarray
    snap_q3: np.ndarray
    snap_acc: np.ndarray
    snap_hp: np.ndarray
    snap_hq: np.ndarray
    snap_hand: np.ndarray
    snap_rc: np.ndarray
    snap_flags: np.ndarray
    snap_rst_i32: np.ndarray
    snap_rst_t: np.ndarray
    snap_rst_f64: np.ndarray
    arena_seg_flags: np.ndarray
    arena_seg_upy7: np.ndarray
    arena_filt: np.ndarray
    arena_trk_a: np.ndarray
    arena_trk_b: np.ndarray
    arena_hmd_ahf: np.ndarray
    arena_grid_tg: np.ndarray
    arena_grid_obs: np.ndarray
    arena_grid_locw: np.ndarray
    arena_grid_lf: np.ndarray
    arena_grid_vec64: np.ndarray
    arena_grid_diag32: np.ndarray
    arena_grid_byte: np.ndarray
    arena_seg_i32: np.ndarray
    arena_seg_bool: np.ndarray
    arena_seg_f64: np.ndarray
    arena_chain_f64: np.ndarray
    arena_strap_f64: np.ndarray
    arena_work_f64: np.ndarray
    arena_work_i32: np.ndarray
    arena_work_bool: np.ndarray
    arena_arm_out_f32: np.ndarray
    priors_f64: np.ndarray
    priors_i32: np.ndarray
    priors_bool: np.ndarray
    solve_i64: np.ndarray
    solve_f64: np.ndarray
    solve_u8: np.ndarray
    # Group C: Published (Thread-1) & Pending (Thread-2) result buffers (30 arrays)
    pub_psi: np.ndarray
    pub_obs: np.ndarray
    pub_sig: np.ndarray
    pub_me: np.ndarray
    pub_lsp: np.ndarray
    pub_u_bg: np.ndarray
    pub_g_bg: np.ndarray
    pub_rhs_bg: np.ndarray
    pub_u_win_bg: np.ndarray
    pub_edge_b: np.ndarray
    pub_mount: np.ndarray
    pub_arm_f32: np.ndarray
    pub_i64: np.ndarray
    pub_f64: np.ndarray
    pub_u8: np.ndarray
    pend_psi: np.ndarray
    pend_obs: np.ndarray
    pend_sig: np.ndarray
    pend_me: np.ndarray
    pend_lsp: np.ndarray
    pend_u_bg: np.ndarray
    pend_g_bg: np.ndarray
    pend_rhs_bg: np.ndarray
    pend_u_win_bg: np.ndarray
    pend_edge_b: np.ndarray
    pend_mount: np.ndarray
    pend_arm_f32: np.ndarray
    pend_i64: np.ndarray
    pend_f64: np.ndarray
    pend_u8: np.ndarray


def _init_default_ing_f64(ing_f64: np.ndarray) -> None:
    ing_f64.fill(0.0)
    ing_f64[ING_LAST_FRESH_Q4 + 3 : ING_LAST_FRESH_Q4 + 36 : 4] = 1.0
    ing_f64[ING_PRE_RESET_Q4 + 3 : ING_PRE_RESET_Q4 + 36 : 4] = 1.0
    ing_f64[ING_LAST_FRESH_HMD_Q4 + 3] = 1.0
    ing_f64[ING_PREV_RAW_HMD_Q4 + 3] = 1.0
    ing_f64[ING_BONES : ING_BONES + 13] = (
        DEFAULT_HEAD_SHIFT, DEFAULT_NECK_LENGTH, 0.041122817, 0.18464, 0.39982,
        0.41781, 0.50828, 0.26, 0.35, 0.08, 0.26, 0.25, 1.65,
    )
    ing_f64[ING_U_CH_NOM : ING_U_CH_NOM + 3] = DEFAULT_CHEST_HEAD_U
    _update_u_nom_py(ing_f64)


def _update_u_nom_py(ing_f64: np.ndarray) -> None:
    b = ing_f64[ING_BONES : ING_BONES + 13]
    wh, ws, lch, lwa, lhp, lth, lsn, lua = 0.5 * b[BONE_HIPS_W], 0.5 * b[BONE_SH_W], max(0.10, b[BONE_L_CH]), max(0.05, b[BONE_WAIST_LEN]), max(0.02, b[BONE_HIP_LEN]), max(0.10, b[BONE_ULEG_LEN]), max(0.10, b[BONE_LLEG_LEN]), max(0.10, b[BONE_UARM_LEN])
    ing_f64[ING_U_NOM : ING_U_NOM + 54] = (
        0.0, 0.032, -0.032, 0.0, -0.062, -0.025, 0.0, 0.5 * lwa, -0.055, 0.0, -0.5 * lch, 0.115,
        -0.9 * wh, -0.065, -0.105, -0.015, 0.65 * lth, 0.040, 0.9 * wh, -0.065, -0.105, 0.015, 0.65 * lth, 0.040,
        -0.015, -0.26 * lth, 0.055, 0.0, 0.70 * lsn, -0.045, 0.015, -0.26 * lth, 0.055, 0.0, 0.70 * lsn, -0.045,
        -0.9 * ws, 0.22 * lch, 0.130, 0.055, 0.48 * lua, -0.025, 0.9 * ws, 0.22 * lch, 0.130, -0.055, 0.48 * lua, -0.025,
        0.0, min(0.40, 0.5 * (lhp + lwa)), -0.080, 0.0, -min(0.40, 0.62 * lch), 0.100,
    )


class _Arena:
    def __init__(self) -> None:
        z = np.zeros
        # Group A base arrays
        self.ringTSec, self.ringImuQ3, self.ringImuAcc = z(RING_CAP, np.float64), z(RING_CAP * 27, np.float32), z(RING_CAP * 27, np.float32)
        self.ringHmdPos, self.ringHmdQ3, self.ringHandPos = z(RING_CAP * 3, np.float32), z(RING_CAP * 3, np.float32), z(RING_CAP * 6, np.float32)
        self.ringRc, self.ringFlags = z(RING_CAP, np.int32), z(RING_CAP, np.int32)
        self._aa_buf = z((3, AA_CHANNELS), np.float64)
        self.aaY, self.aaV, self.aaPrevX, self.aaPrevQ = self._aa_buf[0], self._aa_buf[1], self._aa_buf[2], z(40, np.float64)
        self._rst_i32 = z((3, RESET_RING_CAP), np.int32)
        self.rstRcOld, self.rstRcNew, self.rstType, self.rstTSec = self._rst_i32[0], self._rst_i32[1], self._rst_i32[2], z(RESET_RING_CAP, np.float64)
        self._rst_f64 = z((2, RESET_RING_CAP * 9), np.float64)
        self.rstDeltaHw, self.rstLDiff = self._rst_f64[0], self._rst_f64[1]
        # Group B solver arena base arrays
        self.segFlags, self.segUpY7 = z(MAX_WIN, np.uint8), z(MAX_WIN * MOUNT_SLOTS, np.int16)
        self._filt = z((3, MAX_WIN + 2 * MAX_PAD), np.float64)
        self.filtTExt, self.filtXExt, self.filtFwd = self._filt[0], self._filt[1], self._filt[2]
        self.trkBufA, self.trkBufB, self.hmdAhf = z(MAX_CACHE * 12, np.float32), z(MAX_CACHE * 12, np.float32), z(MAX_CACHE * 3, np.float32)
        self.gridTG, self.gridObs, self.gridLocW = z(MAX_GRID, np.float64), z(MAX_GRID * GRID_OBS_STRIDE, np.float64), z(MAX_GRID * GRID_LOCW_STRIDE, np.float64)
        self.gridLf, self.gridVec64 = z(MAX_GRID * GRID_LF_STRIDE, np.float64), z(MAX_GRID * GRID_VEC64_STRIDE, np.float64)
        self.gridDiag32, self.gridByte = z(MAX_GRID * GRID_DIAG32_STRIDE, np.float32), z(MAX_GRID * GRID_BYTE_STRIDE, np.uint8)
        self._seg_i32 = z((7, MAX_SEGS), np.int32)
        self.segStartIdx, self.segEndIdx, self.segRc, self.segRstType, self.segGridOff, self.segGridLen, self.chainId = (self._seg_i32[i] for i in range(7))
        self._seg_bool = z((2, MAX_SEGS), np.bool_)
        self.segAtRcStart, self.segValid = self._seg_bool[0], self._seg_bool[1]
        self._seg_f64 = z((3, MAX_SEGS), np.float64)
        self.segTSess0, self.segTSess1, self.segDtMed = self._seg_f64[0], self._seg_f64[1], self._seg_f64[2]
        self._chain_f64 = z(BG_CHAIN_F64_LEN, np.float64)
        self.chainDhw, self.chainLDiff, self.chainQRob = self._chain_f64[CHN_DHW:CHN_LDIFF], self._chain_f64[CHN_LDIFF:CHN_QROB], self._chain_f64[CHN_QROB:CHN_MU_PRE]
        self.chainMuPre, self.chainLPre = self._chain_f64[CHN_MU_PRE:CHN_L_PRE], self._chain_f64[CHN_L_PRE:CHN_MU_POST]
        self.chainMuPost, self.chainLPost = self._chain_f64[CHN_MU_POST:CHN_L_POST], self._chain_f64[CHN_L_POST:CHN_SORT_BUF]
        self.sortBuf, self.uPass0, self.uPass1 = self._chain_f64[CHN_SORT_BUF:CHN_U_PASS0], self._chain_f64[CHN_U_PASS0:CHN_U_PASS1], self._chain_f64[CHN_U_PASS1:CHN_U_CH0]
        self.uChPass0, self.uChPass1 = self._chain_f64[CHN_U_CH0:CHN_U_CH1], self._chain_f64[CHN_U_CH1:CHN_SEG_MINEIG]
        self.segMinEig, self.calEdgeYaw = self._chain_f64[CHN_SEG_MINEIG:CHN_CAL_EDGE_YAW], self._chain_f64[CHN_CAL_EDGE_YAW:BG_CHAIN_F64_LEN]
        self._strap_f64 = z((4, 378), np.float64)
        self.gDataSeg, self.rhsDataSeg = self._strap_f64[0, :324], self._strap_f64[0, 324:]
        self.gRun, self.rhsRun = self._strap_f64[1, :324], self._strap_f64[1, 324:]
        self.gExitNext, self.rhsExitNext = self._strap_f64[2, :324], self._strap_f64[2, 324:]
        self.gPrior, self.rhsPrior = self._strap_f64[3, :324], self._strap_f64[3, 324:]
        self._work_f64 = z(BG_WORK_F64_LEN, np.float64)
        self.snapYawPriorMu, self.snapYawPriorL = self._work_f64[WK_SNAP_YAW_MU:WK_SNAP_YAW_L], self._work_f64[WK_SNAP_YAW_L:WK_SNAP_MNT_C]
        self.snapMountPriorC, self.snapMountPriorS, self.snapMountPriorF = self._work_f64[WK_SNAP_MNT_C:WK_SNAP_MNT_S], self._work_f64[WK_SNAP_MNT_S:WK_SNAP_MNT_F], self._work_f64[WK_SNAP_MNT_F:WK_SNAP_CAL_YAW]
        self.snapCalPriorEdgeYaw = self._work_f64[WK_SNAP_CAL_YAW:WK_LOG_P_EXIT_ARM]
        self.logPExitArm = self._work_f64[WK_LOG_P_EXIT_ARM:WK_ARM_PRIOR_T]
        self.armPriorTSec, self.armDeffPrev = self._work_f64[WK_ARM_PRIOR_T:WK_ARM_DEFF_PREV], self._work_f64[WK_ARM_DEFF_PREV:WK_ARM_CAND_T]
        self.armCandTSec, self.armCandDeff = self._work_f64[WK_ARM_CAND_T:WK_ARM_CAND_DEFF], self._work_f64[WK_ARM_CAND_DEFF:WK_MAT9_F]
        self.mat9F, self.mat9H = self._work_f64[WK_MAT9_F:WK_MAT9_H], self._work_f64[WK_MAT9_H:WK_VEC9_B]
        self.vec9B, self.vec9C = self._work_f64[WK_VEC9_B:WK_VEC9_C], self._work_f64[WK_VEC9_C:WK_VEC9_E]
        self.vec9E, self.vec9F, self.vec9G = self._work_f64[WK_VEC9_E:WK_VEC9_F], self._work_f64[WK_VEC9_F:WK_VEC9_G], self._work_f64[WK_VEC9_G:WK_VEC9_I]
        self.vec9I, self.vec9J = self._work_f64[WK_VEC9_I:WK_VEC9_J], self._work_f64[WK_VEC9_J:WK_MAT6_B]
        self.mat6B, self.vec6C = self._work_f64[WK_MAT6_B:WK_VEC6_C], self._work_f64[WK_VEC6_C:WK_ARM_CH2_M_RAD]
        self.armDeffAccLoss = self._work_f64[WK_ARM_DEFF_ACC_LOSS : WK_ARM_DEFF_ACC_LOSS + 2 * ARM_DEFF_GRID_MAX]
        self.armDeffAccW = self._work_f64[WK_ARM_DEFF_ACC_W : WK_ARM_DEFF_ACC_W + 2]
        self.logPExitArmCh1 = self._work_f64[WK_LOG_P_EXIT_ARM_CH1 : WK_ARM_PRIOR_T_CH1]
        self.armPriorTSecCh1 = self._work_f64[WK_ARM_PRIOR_T_CH1 : WK_ARM_CAND_T_CH1]
        self.armCandTSecCh1 = self._work_f64[WK_ARM_CAND_T_CH1 : BG_WORK_F64_LEN]
        self._work_f64[WK_ARM_CH2_M_T : WK_ARM_CH2_M_T + 2] = -1e9
        self._work_f64[WK_ARM_CH2_CAND_M_T : WK_ARM_CH2_CAND_M_T + 2] = -1e9
        _load_arm_ch2_cfg(self._work_f64)
        self._work_i32 = np.full(BG_WORK_I32_LEN, -1, np.int32)
        self.snapCalPriorRc, self.armPriorRc, self.armCandRc = self._work_i32[WKI_SNAP_CAL_RC:WKI_ARM_PRIOR_RC], self._work_i32[WKI_ARM_PRIOR_RC:WKI_ARM_CAND_RC], self._work_i32[WKI_ARM_CAND_RC:WKI_ARM_PRIOR_RC_CH1]
        self.armPriorRcCh1, self.armCandRcCh1 = self._work_i32[WKI_ARM_PRIOR_RC_CH1:WKI_ARM_CAND_RC_CH1], self._work_i32[WKI_ARM_CAND_RC_CH1:BG_WORK_I32_LEN]
        self._work_bool = z(BG_WORK_BOOL_LEN, np.bool_)
        self.snapCalPriorEdgeLocked = self._work_bool[WKB_SNAP_CAL_LOCK:WKB_SEG_SLIP]
        self.segSlipFound, self.calEdgeLocked = self._work_bool[WKB_SEG_SLIP:WKB_CAL_EDGE_LOCK], self._work_bool[WKB_CAL_EDGE_LOCK:WKB_ARM_PRIOR_V]
        self.armPriorValid, self.armCandValid = self._work_bool[WKB_ARM_PRIOR_V:WKB_ARM_CAND_V], self._work_bool[WKB_ARM_CAND_V:WKB_WIN_EDGE_EXIT_OK]
        self.armPriorValidCh1, self.armCandValidCh1 = self._work_bool[WKB_ARM_PRIOR_V_CH1:WKB_ARM_CAND_V_CH1], self._work_bool[WKB_ARM_CAND_V_CH1:BG_WORK_BOOL_LEN]
        self._arm_out_f32 = z(4, np.float32)
        self.armOutDeff, self.armOutSigmaDeg = self._arm_out_f32[:2], self._arm_out_f32[2:]
        self._unused_pad = z(14554, np.uint8)
        self.armOutActiveMask = self.snapMountEpoch = self.snapCausalStandCount = self.snapCalPriorWriteIdx = 0
        self.snapUseWarmStart, self.snapLastExitedTSec, self.snapCausalStandHmdY, self.snapYawPriorValid, self.snapYawPriorRc, self.snapYawPriorTSec, self.snapCalPriorLastSlot = True, -1e9, 1.62, False, -1, 0.0, -1
    exactBytes = lambda self: int(sum(v.nbytes for v in self.__dict__.values() if isinstance(v, np.ndarray) and v.base is None) + 29)


def _load_arm_ch2_cfg(work_f64: np.ndarray) -> None:
    val = os.environ.get("SHARK_ARM_CH2", "1").strip().lower()
    work_f64[WK_ARM_CH2_EN] = 0.0 if val in ("0", "false", "no", "off") else 1.0


def make_bgref_state(arena: Optional[_Arena] = None) -> BgRefState:
    a = arena if arena is not None else _Arena()
    _load_arm_ch2_cfg(a._work_f64)
    z = np.zeros
    aa_c = np.array([-1.0, 0.0, 0.0, 0.0, 0.0], np.float64)
    ing_f64 = z(BG_ING_F64_LEN, np.float64)
    _init_default_ing_f64(ing_f64)
    ingest_i64 = z(BG_INGEST_I64_LEN, np.int64)
    ingest_i64[BG_I_PEND_RST_SLOT_IDX] = -1
    ingest_i64[BG_I_PEND_RST_TIME_SLOT_IDX] = -1
    ingest_i64[BG_I_PEND_RST_TIME_RC] = -1
    ingest_f64 = z(BG_INGEST_F64_LEN, np.float64)
    ingest_f64[BG_F_NOMINAL_LAG_S] = LAG_NOMINAL_S
    ingest_f64[BG_F_SOLVE_STRIDE_S] = float(BackgroundReferenceEstimator.STRIDE_S)
    ingest_u8 = z(BG_INGEST_U8_LEN, np.uint8)
    ingest_u8[BG_U_ENABLED] = 1
    ingest_u8[BG_U_RUN_MOUNTING_PASS] = 1
    ingest_u8[BG_U_RUN_ARM_FIX_B] = 1
    ingest_u8[BG_U_WARM_START] = 1
    ingest_u8[BG_U_USE_CAL_DEBIAS] = 1
    ingest_u8[BG_U_AA_NEED_RESET] = 1
    ingest_u8[BG_U_ARENA_ALLOCATED] = 1
    priors_f64 = z(BG_PRIORS_F64_LEN, np.float64)
    priors_f64[PR_YAW_CAND_ST : PR_YAW_CAND_ST + 4] = (0.0, -1.0, -1.0, -1e9)
    priors_i32 = np.full(CAL_PRIOR_HIST_CAP, -1, np.int32)
    priors_bool = z(72, np.bool_)
    solve_i64 = z(BG_SOLVE_I64_LEN, np.int64)
    solve_i64[BG_SI_YAW_PRIOR_RC] = -1
    solve_i64[BG_SI_CAL_PRIOR_LAST] = -1
    solve_i64[BG_SI_SNAP_YAW_RC] = -1
    solve_i64[BG_SI_SNAP_CAL_LAST] = -1
    solve_f64 = z(BG_SOLVE_F64_LEN, np.float64)
    solve_f64[BG_SF_LAG_S] = LAG_NOMINAL_S
    solve_f64[BG_SF_SOLVE_STRIDE_S] = float(BackgroundReferenceEstimator.STRIDE_S)
    solve_f64[BG_SF_LAST_EXITED_T_SEC] = -1e9
    solve_f64[BG_SF_CAUSAL_STAND_Y] = 1.55
    solve_f64[BG_SF_SNAP_LAST_EXITED_T_SEC] = -1e9
    solve_f64[BG_SF_SNAP_CAUSAL_Y] = 1.62
    solve_f64[BG_SF_LAST_SOLVE_T_SEC] = -1e9
    solve_u8 = z(BG_SOLVE_U8_LEN, np.uint8)
    pub_sig, pend_sig = np.full(NUM_IMUS, 90.0, np.float64), np.full(NUM_IMUS, 90.0, np.float64)
    pub_arm_f32, pend_arm_f32 = z((2, 2), np.float32), z((2, 2), np.float32)
    pub_arm_f32[1, :] = np.float32(90.0)
    pend_arm_f32[1, :] = np.float32(90.0)
    return BgRefState(
        # Group A
        a.ringTSec, a.ringImuQ3, a.ringImuAcc, a.ringHmdPos, a.ringHmdQ3, a.ringHandPos, a.ringRc, a.ringFlags,
        a._aa_buf, a.aaPrevQ, aa_c, a._rst_i32, a.rstTSec, a._rst_f64,
        ing_f64, ingest_i64, ingest_f64, ingest_u8,
        z(9, np.uint8), z((9, 4), np.float64), z((9, 3), np.float64),
        # Group B (strictly disjoint snapshot + arena work buffers + priors)
        z(RING_CAP, np.float64), z(RING_CAP * 27, np.float32), z(RING_CAP * 27, np.float32),
        z(RING_CAP * 3, np.float32), z(RING_CAP * 3, np.float32), z(RING_CAP * 6, np.float32),
        z(RING_CAP, np.int32), z(RING_CAP, np.int32),
        z((3, RESET_RING_CAP), np.int32), z(RESET_RING_CAP, np.float64), z((2, RESET_RING_CAP * 9), np.float64),
        a.segFlags, a.segUpY7, a._filt, a.trkBufA, a.trkBufB, a.hmdAhf,
        a.gridTG, a.gridObs, a.gridLocW, a.gridLf, a.gridVec64, a.gridDiag32, a.gridByte,
        a._seg_i32, a._seg_bool, a._seg_f64, a._chain_f64, a._strap_f64,
        a._work_f64, a._work_i32, a._work_bool, a._arm_out_f32,
        priors_f64, priors_i32, priors_bool, solve_i64, solve_f64, solve_u8,
        # Group C (published & pending)
        z(NUM_IMUS, np.float64), z(NUM_IMUS, np.int32), pub_sig, z(NUM_IMUS, np.float64), z(81, np.float64),
        z((NUM_EDGES_TOTAL, 6), np.float64), z((NUM_EDGES_TOTAL, 36), np.float64), z((NUM_EDGES_TOTAL, 6), np.float64),
        z((NUM_EDGES_TOTAL, 6), np.float64),
        z((3, NUM_EDGES_TOTAL), np.bool_), z((2, MOUNT_SLOTS), np.float64), pub_arm_f32,
        z(9, np.int64), z(4, np.float64), z(8, np.uint8),
        z(NUM_IMUS, np.float64), z(NUM_IMUS, np.int32), pend_sig, z(NUM_IMUS, np.float64), z(81, np.float64),
        z((NUM_EDGES_TOTAL, 6), np.float64), z((NUM_EDGES_TOTAL, 36), np.float64), z((NUM_EDGES_TOTAL, 6), np.float64),
        z((NUM_EDGES_TOTAL, 6), np.float64),
        z((3, NUM_EDGES_TOTAL), np.bool_), z((2, MOUNT_SLOTS), np.float64), pend_arm_f32,
        z(8, np.int64), z(4, np.float64), z(8, np.uint8),
    )
@njit(nogil=True, cache=True)
def _sym9_idx(r, c): rr, cc = (r, c) if r < c else (c, r); return rr * 9 - (rr * (rr - 1)) // 2 + (cc - rr)
@njit(nogil=True, cache=True)
def _sym9_io(m81, sym, off, pack):
    idx = off
    for r in range(9):
        for c in range(r, 9):
            if pack: sym[idx] = 0.5 * (m81[r * 9 + c] + m81[c * 9 + r])
            else: v = sym[idx]; m81[r * 9 + c] = m81[c * 9 + r] = v
            idx += 1
@njit(nogil=True, cache=True)
def _median_inplace_njit(buf, n):
    if n <= 1: return buf[0] if n == 1 else 0.0
    s = np.sort(buf[:n]); buf[:n] = s; m = n >> 1; return s[m] if (n & 1) == 1 else 0.5 * (s[m - 1] + s[m])
@njit(nogil=True, cache=True)
def _q3_to_mat3(q3, off, out9, doff):
    qx, qy, qz = np.float64(q3[off]), np.float64(q3[off + 1]), np.float64(q3[off + 2]); qw = math.sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
    xx, yy, zz, xy, xz, yz, xw, yw, zw = qx * qx, qy * qy, qz * qz, qx * qy, qx * qz, qy * qz, qx * qw, qy * qw, qz * qw
    out9[doff], out9[doff + 1], out9[doff + 2], out9[doff + 3], out9[doff + 4], out9[doff + 5], out9[doff + 6], out9[doff + 7], out9[doff + 8] = 1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw), 2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw), 2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy)
@njit(nogil=True, cache=True)
def _q3_mat_elem_impl(q3, off, el):
    qx, qy, qz = np.float64(q3[off]), np.float64(q3[off + 1]), np.float64(q3[off + 2])
    if el == 0 or el == 4 or el == 8: return 1.0 - 2.0 * ((qy * qy + qz * qz) if el == 0 else ((qx * qx + qz * qz) if el == 4 else (qx * qx + qy * qy)))
    qw = math.sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
    return 2.0 * ((qx * qy - qz * qw) if el == 1 else ((qx * qz + qy * qw) if el == 2 else ((qx * qy + qz * qw) if el == 3 else ((qy * qz - qx * qw) if el == 5 else ((qx * qz - qy * qw) if el == 6 else (qy * qz + qx * qw))))))
@register_jitable
def _q3_mat_elem(q3, off, el): return _q3_mat_elem_impl(q3, int(off), int(el))
@njit(nogil=True, cache=True)
def _q4_ang_deg_xyzw(ax, ay, az, aw, bx, by, bz, bw):
    na, nb = math.sqrt(ax * ax + ay * ay + az * az + aw * aw), math.sqrt(bx * bx + by * by + bz * bz + bw * bw)
    if na <= 1e-12 or nb <= 1e-12: return 0.0
    ia, ib = 1.0 / na, 1.0 / nb; ax, ay, az, aw, bx, by, bz, bw = ax * ia, ay * ia, az * ia, aw * ia, bx * ib, by * ib, bz * ib, bw * ib
    rx, ry, rz = aw * bx - ax * bw - ay * bz + az * by, aw * by + ax * bz - ay * bw - az * bx, aw * bz - ax * by + ay * bx - az * bw
    return 2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), abs(aw * bw + ax * bx + ay * by + az * bz)) * RAD_TO_DEG
@njit(nogil=True, cache=True)
def _q3_ang_deg(q3, oa, ob):
    ax, ay, az, bx, by, bz = np.float64(q3[oa]), np.float64(q3[oa + 1]), np.float64(q3[oa + 2]), np.float64(q3[ob]), np.float64(q3[ob + 1]), np.float64(q3[ob + 2])
    return _q4_ang_deg_xyzw(ax, ay, az, math.sqrt(max(0.0, 1.0 - ax * ax - ay * ay - az * az)), bx, by, bz, math.sqrt(max(0.0, 1.0 - bx * bx - by * by - bz * bz)))
@njit(nogil=True, cache=True)
def _yaw_step_xyzw(q_pre, po, q_post, qo):
    ra, rb = np.empty(9), np.empty(9); qto_mat3_s(q_pre[po + 3], q_pre[po], q_pre[po + 1], q_pre[po + 2], ra, 0); qto_mat3_s(q_post[qo + 3], q_post[qo], q_post[qo + 1], q_post[qo + 2], rb, 0)
    return vertical_yaw_rad_from_mat3(np.ascontiguousarray(np.dot(rb.reshape((3, 3)), ra.reshape((3, 3)).T)).ravel(), 0)
@njit(nogil=True, cache=True)
def _svd2x2_mount(sxx, sxz, szz): vx, vz, l1, l2 = svd_2x2_scatter(sxx, sxz, szz); return vx, vz, (math.sqrt(l1 / max(l2, 1e-12)) if l1 > 1e-12 else 0.0), l1
@njit(nogil=True, cache=True)
def _jacobi6_eigs(a_flat, a_off, out6, work36):
    if cyclic_jacobi_symmetric(6, a_flat, a_off, out6, work36, None, True, 20) == 0: out6[:6] = 0.0; return 0.0
    return max(0.0, out6[0])
@njit(nogil=True, cache=True)
def _woodbury_predict_9x9(l_post, q_diag, out_l):
    if np.max(np.abs(l_post[:81])) < 1e-12: out_l[:81] = 0.0; return
    lp = l_post[:81].reshape((9, 9)); ls = 0.5 * (lp + lp.T); d = np.sqrt(np.maximum(q_diag[:9], 0.0)); bm = d[:, None] * ls; mm = 0.5 * (bm * d[None, :] + (bm * d[None, :]).T)
    for i in range(9): mm[i, i] += 1.0
    lf = np.empty(81); solve_spd_cholesky(9, np.ascontiguousarray(mm).ravel(), np.zeros(9), np.empty(9), lf, 1e-12); lm, ym = lf.reshape((9, 9)), np.empty((9, 9))
    for col in range(9):
        for i in range(9): ym[col, i] = (bm[i, col] - np.dot(lm[i, :i], ym[col, :i])) / lm[i, i]
    for i in range(9):
        for j in range(i, 9): out_l[i * 9 + j] = out_l[j * 9 + i] = ls[i, j] - np.dot(ym[i], ym[j])
@njit(nogil=True, cache=True)
def _marginal_var_9x9(l_arr, l_off, out_v9):
    lm = l_arr[l_off : l_off + 81].reshape((9, 9)); a = np.ascontiguousarray(0.5 * (lm + lm.T)).ravel(); lf = np.empty(81)
    for i in range(9): a[i * 10] += 1e-4
    if solve_spd_cholesky(9, a, np.zeros(9), out_v9, lf, 1e-12): invert_spd_diag_from_cholesky(9, lf, out_v9, np.empty(9))
    else: out_v9[:9] = 1e4
@njit(nogil=True, cache=True)
def _slip_ref_node(k, mode6t):
    if k == 0: return 2 if mode6t else 1
    if k == 1: return 2
    if k == 2: return 0 if mode6t else 1
    if k == 3 or k == 4: return 0
    if k == 5: return 3
    if k == 6: return 4
    return 2
@njit(nogil=True, cache=True)
def _marginal_rel_var_9x9(l_arr, l_off, mode6t, out_v9):
    lm = l_arr[l_off : l_off + 81].reshape((9, 9)); a = np.ascontiguousarray(0.5 * (lm + lm.T)).ravel(); lf = np.empty(81)
    for i in range(9): a[i * 10] += 1e-4
    if not solve_spd_cholesky(9, a, np.zeros(9), out_v9, lf, 1e-12):
        out_v9[:9] = 1e4
        return
    linv = np.empty(81)
    for k in range(9):
        coff = k * 9
        for i in range(k): linv[coff + i] = 0.0
        for i in range(k, 9):
            ioff = i * 9
            rhs = 1.0 if i == k else 0.0
            for m in range(k, i): rhs -= lf[ioff + m] * linv[coff + m]
            linv[coff + i] = rhs / lf[ioff + i]
    for k in range(9):
        p = _slip_ref_node(k, mode6t)
        koff, poff = k * 9, p * 9
        istart = k if k < p else p
        s = 0.0
        for i in range(istart, 9):
            d = linv[koff + i] - linv[poff + i]
            s += d * d
        out_v9[k] = s
@njit(nogil=True, cache=True)
def _reconstruct_loc_prec(grid_locw, gm, out81):
    out81[:81] = 0.0; wo = gm * GRID_LOCW_STRIDE; out81[20] += grid_locw[wo]
    for e in range(9):
        rw = grid_locw[wo + 1 + e]
        if rw > 0.0: p, c = EDGE_PARENT[e], EDGE_CHILD[e]; out81[p * 10] += rw; out81[c * 10] += rw; out81[p * 9 + c] -= rw; out81[c * 9 + p] -= rw
@njit(nogil=True, cache=True)
def _info_fuse_9x9(mu_a, oa, l_a, mu_b, ob, l_b, reg, out_mu, om, sum_sym, fallback_base):
    la, lb = l_a[:81].reshape((9, 9)), l_b[:81].reshape((9, 9)); sum_sym[:81] = np.ascontiguousarray(0.5 * ((la + lb) + (la + lb).T)).ravel(); ua, diff = np.trace(la) >= np.trace(lb), np.empty(9)
    for k in range(9): diff[k] = wrap_rad((mu_b[ob + k] - mu_a[oa + k]) if ua else (mu_a[oa + k] - mu_b[ob + k]))
    rhs, a, lf, sol = np.dot(lb if ua else la, diff), sum_sym.copy(), np.empty(81), np.empty(9)
    for k in range(9): a[k * 10] += reg
    if solve_spd_cholesky(9, a, rhs, sol, lf, 1e-12):
        for k in range(9): out_mu[om + k] = wrap_rad((mu_a[oa + k] if ua else mu_b[ob + k]) + sol[k])
    elif fallback_base:
        for k in range(9): out_mu[om + k] = mu_a[oa + k] if ua else mu_b[ob + k]
@njit(nogil=True, cache=True)
def _assimilate_info_9x9(cur_mu, cur_l, th_arr, th_off, l_loc):
    if np.max(np.abs(l_loc[:81])) >= 1e-12: _info_fuse_9x9(cur_mu, 0, cur_l, th_arr, th_off, l_loc, 1e-9, cur_mu, 0, np.empty(81), False)
    cur_l[:81] += l_loc[:81]
@njit(nogil=True, cache=True)
def _huber2d_align_core(tx, tz, sx, sz, cnt, delta_h, n_iter, mag_thresh, fs_scale, act_idx, w_out, out3):
    out3[:3] = 0.0; msq, n_act = mag_thresh * mag_thresh, 0
    for i in range(cnt):
        a, b, c, d = tx[i], tz[i], sx[i], sz[i]
        if math.isfinite(a + b + c + d) and (a * a + b * b + c * c + d * d) > msq: act_idx[n_act] = i; n_act += 1
    if n_act < 8: return
    w_out[:n_act] = 1.0; th = 0.0
    for _ in range(n_iter):
        dot = crs = 0.0
        for k in range(n_act): i, wk = act_idx[k], w_out[k]; dot += wk * (tx[i] * sx[i] + tz[i] * sz[i]); crs += wk * (sz[i] * tx[i] - sx[i] * tz[i])
        if dot * dot + crs * crs < 1e-18: th = 0.0; break
        th = math.atan2(crs, dot); cc, ss = math.cos(th), math.sin(th)
        for k in range(n_act): i = act_idx[k]; w_out[k] = 1.0 / max(delta_h, math.hypot((cc * sx[i] + ss * sz[i]) - tx[i], (-ss * sx[i] + cc * sz[i]) - tz[i]))
    cc, ss = math.cos(th), math.sin(th); info = num = st = sr = 0.0
    for k in range(n_act): i = act_idx[k]; rx, rz = cc * sx[i] + ss * sz[i], -ss * sx[i] + cc * sz[i]; d = tx[i] * rx + tz[i] * rz; info += w_out[k] * d; num += d; st += tx[i] * tx[i] + tz[i] * tz[i]; sr += rx * rx + rz * rz
    out3[0], out3[1], out3[2] = wrap_rad(th), max(0.0, info / max(fs_scale, 1e-6)), num / (math.sqrt(st * sr) + 1e-12)
@njit(nogil=True, cache=True)
def _next_subseg(ring_t, seg_seq0, n_seg, gap_s, i, mask_arr, mask_off, use_mask):
    i += 1
    while i < n_seg and (not (use_mask and mask_arr[mask_off + i] == 0)):
        dt = ring_t[(seg_seq0 + i) & RING_MASK] - ring_t[(seg_seq0 + i - 1) & RING_MASK]
        if dt <= 0.0 or dt > gap_s: break
        i += 1
    return i
@njit(nogil=True, cache=True)
def _damp2_fb_inplace(x, t, n, tau_s, zeta, gap_s):
    if n <= 1 or tau_s <= 1e-6: return
    wn = 1.0 / tau_s; wn2, sig, ud = wn * wn, zeta * wn, zeta < 0.999; wd = wn * math.sqrt(max(1e-8, 1.0 - zeta * zeta)) if ud else 0.0
    inv_wd, sig_wd, nwn2_wd = (1.0 / wd, sig / wd, -sig * sig / wd - wd) if ud else (0.0, 0.0, 0.0)
    for rev in range(2):
        yk = x[(n - 1) if rev else 0]; vk, xprev = 0.0, yk
        for step in range(1, n):
            idx = (n - 1 - step) if rev else step; prv = (idx + 1) if rev else (idx - 1); dt = (t[prv] - t[idx]) if rev else (t[idx] - t[prv]); xcur = x[idx]
            if dt <= 0.0 or dt > gap_s: yk = xprev = x[idx] = xcur; vk = 0.0; continue
            dtc = min(gap_s, max(1e-6, dt)); uk = 0.5 * (xprev + xcur); e0 = yk - uk
            if ud: ex, cd, sd = math.exp(-sig * dtc), math.cos(wd * dtc), math.sin(wd * dtc); cee, cev, cve, cvv = ex * (cd + sig_wd * sd), ex * (sd * inv_wd), ex * (nwn2_wd * sd), ex * (cd - sig_wd * sd)
            else: ex, wdt = math.exp(-wn * dtc), wn * dtc; cee, cev, cve, cvv = ex * (1.0 + wdt), ex * dtc, ex * (-wn2 * dtc), ex * (1.0 - wdt)
            yk = uk + cee * e0 + cev * vk; vk = cve * e0 + cvv * vk; xprev = xcur; x[idx] = yk
@njit(nogil=True, cache=True)
def _crit2_precomp_fb(x, dt_arr, ex_arr, n_ext, wn, wn2):
    if n_ext <= 1: return
    for rev in range(2):
        yk = x[n_ext - 1 if rev else 0]; vk, xprev = 0.0, yk
        for step in range(1, n_ext):
            i = (n_ext - 1 - step) if rev else step; di = i if rev else (i - 1); dt = dt_arr[di]; xcur = x[i]
            if dt <= 0.0: yk = xprev = x[i] = xcur; vk = 0.0; continue
            ex, wdt, uk = ex_arr[di], wn * dt, 0.5 * (xprev + xcur); e0 = yk - uk
            yk = uk + ex * ((1.0 + wdt) * e0 + dt * vk); vk = ex * ((-wn2 * dt) * e0 + (1.0 - wdt) * vk); xprev = xcur; x[i] = yk
@njit(nogil=True, cache=True)
def _reflect_pad_1d(x, pad, m):
    if pad <= 0: return
    xf, rb = x[pad], pad + m; xl = x[rb - 1]
    for i in range(pad): x[i], x[rb + i] = 2.0 * xf - x[pad + (pad - i)], 2.0 * xl - x[rb - 2 - i]
@njit(nogil=True, cache=True)
def _precomp_crit2_dt_exp(ring_t, seg_seq0, sub_s, m, pad, t0_abs, wn, gap_s, dt_arr, ex_arr):
    n_ext = m + (pad << 1)
    for i in range(m): dt_arr[pad + i] = ring_t[(seg_seq0 + sub_s + i) & RING_MASK] - t0_abs
    if pad > 0: _reflect_pad_1d(dt_arr, pad, m)
    for i in range(n_ext - 1):
        dt = dt_arr[i + 1] - dt_arr[i]
        if dt <= 0.0 or dt > gap_s: dt_arr[i], ex_arr[i] = -1.0, 0.0
        else: dtc = min(gap_s, max(1e-6, dt)); dt_arr[i], ex_arr[i] = dtc, math.exp(-wn * dtc)
@njit(nogil=True, cache=True)
def _zp_filtfilt_1ch(ring_t, seg_seq0, n_seg, dt_med, tau_s, zeta, gap_s, filt_fwd, filt_t, filt_x, mask_arr, mask_off, use_mask, min_sub):
    if n_seg < min_sub or tau_s <= 1e-6: return
    t0, dt_den, i = ring_t[seg_seq0 & RING_MASK], max(dt_med, 1e-4), 0
    while i < n_seg:
        if use_mask and mask_arr[mask_off + i] == 0: i += 1; continue
        st = i; i = _next_subseg(ring_t, seg_seq0, n_seg, gap_s, st, mask_arr, mask_off, use_mask); m = i - st
        if m >= min_sub:
            pad = max(4, min(min(MAX_PAD, m - 1), int(math.floor(3.0 * tau_s / dt_den + 0.5))))
            for k in range(m): filt_t[pad + k], filt_x[pad + k] = ring_t[(seg_seq0 + st + k) & RING_MASK] - t0, filt_fwd[st + k]
            _reflect_pad_1d(filt_t, pad, m); _reflect_pad_1d(filt_x, pad, m); _damp2_fb_inplace(filt_x, filt_t, m + (pad << 1), tau_s, zeta, gap_s); filt_fwd[st:i] = filt_x[pad : pad + m]
@njit(nogil=True, cache=True)
def _zp_svf4_1ch(ring_t, seg_seq0, n_seg, dt_med, fc_hz, gap_s, filt_fwd, filt_t, filt_x):
    tau = 1.0 / (_TWO_PI * fc_hz)
    if n_seg < 8 or tau <= 1e-6: return
    t0, dt_den, wn, i, dm = ring_t[seg_seq0 & RING_MASK], max(dt_med, 1e-4), 1.0 / tau, 0, np.empty(1, np.int16); wn2 = wn * wn
    while i < n_seg:
        st = i; i = _next_subseg(ring_t, seg_seq0, n_seg, gap_s, st, dm, 0, False); m = i - st
        if m >= 8:
            pad = max(4, min(min(MAX_PAD, m - 1), int(math.floor(3.0 * tau / dt_den + 0.5)))); n_ext = m + (pad << 1); ex_a = np.empty(n_ext); filt_x[pad : pad + m] = filt_fwd[st:i]
            _precomp_crit2_dt_exp(ring_t, seg_seq0, st, m, pad, t0, wn, gap_s, filt_t, ex_a)
            for _ in range(2): _reflect_pad_1d(filt_x, pad, m); _crit2_precomp_fb(filt_x, filt_t, ex_a, n_ext, wn, wn2)
            filt_fwd[st:i] = filt_x[pad : pad + m]
@njit(nogil=True, cache=True)
def _central_d1_1ch(ring_t, seg_seq0, n_seg, gap_s, filt_fwd, filt_x):
    if n_seg < 2: filt_x[:n_seg] = 0.0; return
    i, dm = 0, np.empty(1, np.int16)
    while i < n_seg:
        st = i; i = _next_subseg(ring_t, seg_seq0, n_seg, gap_s, st, dm, 0, False); m = i - st
        if m < 2: filt_x[st:i] = 0.0
        elif m == 2:
            v = (filt_fwd[st + 1] - filt_fwd[st]) / max(ring_t[(seg_seq0 + st + 1) & RING_MASK] - ring_t[(seg_seq0 + st) & RING_MASK], 1e-4)
            filt_x[st] = v; filt_x[st + 1] = v
        else:
            for k in range(st + 1, i - 1):
                h = max(ring_t[(seg_seq0 + k + 1) & RING_MASK] - ring_t[(seg_seq0 + k - 1) & RING_MASK], 1e-4)
                filt_x[k] = (filt_fwd[k + 1] - filt_fwd[k - 1]) / h
            filt_x[st] = (filt_fwd[st + 1] - filt_fwd[st]) / max(ring_t[(seg_seq0 + st + 1) & RING_MASK] - ring_t[(seg_seq0 + st) & RING_MASK], 1e-4)
            filt_x[i - 1] = (filt_fwd[i - 1] - filt_fwd[i - 2]) / max(ring_t[(seg_seq0 + i - 1) & RING_MASK] - ring_t[(seg_seq0 + i - 2) & RING_MASK], 1e-4)
@njit(nogil=True, cache=True)
def _central_d2_1ch(ring_t, seg_seq0, n_seg, gap_s, filt_fwd, filt_x):
    if n_seg < 3: filt_x[:n_seg] = 0.0; return
    i, dm = 0, np.empty(1, np.int16)
    while i < n_seg:
        st = i; i = _next_subseg(ring_t, seg_seq0, n_seg, gap_s, st, dm, 0, False)
        if i - st < 3: filt_x[st:i] = 0.0
        else:
            for k in range(st + 1, i - 1):
                tc = ring_t[(seg_seq0 + k) & RING_MASK]; h1, h2, y0 = max(tc - ring_t[(seg_seq0 + k - 1) & RING_MASK], 1e-4), max(ring_t[(seg_seq0 + k + 1) & RING_MASK] - tc, 1e-4), filt_fwd[k]
                filt_x[k] = 2.0 * ((filt_fwd[k + 1] - y0) / h2 - (y0 - filt_fwd[k - 1]) / h1) / (h1 + h2)
            filt_x[st], filt_x[i - 1] = filt_x[st + 1], filt_x[i - 2]
@njit(nogil=True, cache=True)
def _ema_fwd_bwd_inplace(ring_t, seg_seq0, ns, tau_s, filt_fwd, filt_x):
    if ns < 2 or tau_s <= 1e-6: return
    filt_x[0] = filt_fwd[0]
    for i in range(1, ns): dt = min(0.25, max(1e-4, ring_t[(seg_seq0 + i) & RING_MASK] - ring_t[(seg_seq0 + i - 1) & RING_MASK])); filt_x[i] = filt_x[i - 1] + (1.0 if dt > 0.15 else (1.0 - math.exp(-dt / tau_s))) * (filt_fwd[i] - filt_x[i - 1])
    filt_fwd[ns - 1] = filt_x[ns - 1]
    for i in range(ns - 2, -1, -1): dt = min(0.25, max(1e-4, ring_t[(seg_seq0 + i + 1) & RING_MASK] - ring_t[(seg_seq0 + i) & RING_MASK])); filt_fwd[i] = filt_fwd[i + 1] + (1.0 if dt > 0.15 else (1.0 - math.exp(-dt / tau_s))) * (filt_x[i] - filt_fwd[i + 1])
@njit(nogil=True, cache=True)
def _stream_svf4_cache_njit(is_hmd, ring_t, ring_acc, ring_q3, ring_hp, ring_hq, seg_seq0, n_seg, dt_med, slot, hs, nl, filt_t, filt_fwd, filt_x, dst):
    if n_seg <= 0: return
    tau = 1.0 / (_TWO_PI * SVF4_FC_HZ); wn, t0, dt_den, so, i, nch, dm = 1.0 / tau, ring_t[seg_seq0 & RING_MASK], max(dt_med, 1e-4), slot * 3, 0, (3 if is_hmd else 12), np.empty(1, np.int16); wn2 = wn * wn
    while i < n_seg:
        st = i; i = _next_subseg(ring_t, seg_seq0, n_seg, GAP_RESET_S, st, dm, 0, False); m = i - st
        do_f = (n_seg >= 4) and (m >= 8); pad = max(4, min(min(MAX_PAD, m - 1), int(math.floor(3.0 * tau / dt_den + 0.5)))) if do_f else 0; n_ext = m + (pad << 1)
        if do_f: _precomp_crit2_dt_exp(ring_t, seg_seq0, st, m, pad, t0, wn, GAP_RESET_S, filt_t, filt_fwd)
        for ch in range(nch):
            for k in range(m):
                ri = (seg_seq0 + st + k) & RING_MASK
                filt_x[pad + k] = (np.float64(ring_hp[ri * 3 + ch]) + hs * _q3_mat_elem(ring_hq, ri * 3, ch * 3 + 2) - nl * _q3_mat_elem(ring_hq, ri * 3, ch * 3 + 1)) if is_hmd else (np.float64(ring_acc[ri * 27 + so + ch]) if ch < 3 else _q3_mat_elem(ring_q3, ri * 27 + so, ch - 3))
            if do_f:
                for _ in range(2): _reflect_pad_1d(filt_x, pad, m); _crit2_precomp_fb(filt_x, filt_t, filt_fwd, n_ext, wn, wn2)
            for ei in range((st + 1) & (~1), i, 2):
                pos = (ei >> 1) * nch + ch
                if (not is_hmd) and ch < 3: dst[pos] = np.float32(filt_x[pad + (ei - st)])
                elif m < 3: dst[pos] = np.float32(0.0)
                else:
                    ic = (st + 1) if ei == st else ((i - 2) if ei == i - 1 else ei); loc = pad + (ic - st)
                    if do_f: h1, h2 = filt_t[loc - 1], filt_t[loc]
                    else: tc = ring_t[(seg_seq0 + ic) & RING_MASK]; h1, h2 = tc - ring_t[(seg_seq0 + ic - 1) & RING_MASK], ring_t[(seg_seq0 + ic + 1) & RING_MASK] - tc
                    h1, h2, y0 = max(h1, 1e-4), max(h2, 1e-4), filt_x[loc]; dst[pos] = np.float32(2.0 * ((filt_x[loc + 1] - y0) / h2 - (y0 - filt_x[loc - 1]) / h1) / (h1 + h2))
@njit(nogil=True, cache=True)
def _bandpass_09_025(ring_t, seg_seq0, n_seg, dt_med, filt_fwd, filt_t, filt_x, trk_b):
    dm = np.empty(1, np.int16)
    for i in range(n_seg): trk_b[COM_SPARE_OFF + i] = np.float32(filt_fwd[i])
    _zp_filtfilt_1ch(ring_t, seg_seq0, n_seg, dt_med, 1.0 / (_TWO_PI * 0.90), Z_BUTTER, GAP_RESET_S, filt_fwd, filt_t, filt_x, dm, 0, False, 8)
    for i in range(n_seg): raw_v = np.float64(trk_b[COM_SPARE_OFF + i]); trk_b[COM_SPARE_OFF + i] = np.float32(filt_fwd[i]); filt_fwd[i] = raw_v
    _zp_filtfilt_1ch(ring_t, seg_seq0, n_seg, dt_med, 1.0 / (_TWO_PI * 0.25), Z_BUTTER, GAP_RESET_S, filt_fwd, filt_t, filt_x, dm, 0, False, 8)
    for i in range(n_seg): filt_fwd[i] = np.float64(trk_b[COM_SPARE_OFF + i]) - filt_fwd[i]
@njit(nogil=True, cache=True)
def _stream_com_whmd_njit(ring_t, ring_acc, ring_q3, ring_hp, ring_hq, seg_seq0, n_seg, dt_med, hs, nl, u_ch3, filt_fwd, filt_t, filt_x, trk_b):
    n_c = (n_seg + 1) >> 1; trk_b[COM_ACH_OFF : COM_ACH_OFF + n_c * 3] = np.float32(0.0)
    if n_seg <= 0: return
    for ax in range(3):
        for i in range(n_seg): ri = (seg_seq0 + i) & RING_MASK; filt_fwd[i] = np.float64(ring_hp[ri * 3 + ax]) + hs * _q3_mat_elem(ring_hq, ri * 3, ax * 3 + 2) - nl * _q3_mat_elem(ring_hq, ri * 3, ax * 3 + 1)
        _zp_svf4_1ch(ring_t, seg_seq0, n_seg, dt_med, SVF4_FC_HZ, GAP_RESET_S, filt_fwd, filt_t, filt_x)
        if ax == 0:
            _central_d1_1ch(ring_t, seg_seq0, n_seg, GAP_RESET_S, filt_fwd, filt_x)
            for j in range(n_c): trk_b[COM_VNECK_OFF + j] = np.float32(filt_x[j << 1])
        elif ax == 2:
            _central_d1_1ch(ring_t, seg_seq0, n_seg, GAP_RESET_S, filt_fwd, filt_x)
            for j in range(n_c): trk_b[COM_VNECK_OFF + j] = np.float32(math.hypot(np.float64(trk_b[COM_VNECK_OFF + j]), filt_x[j << 1]))
        _bandpass_09_025(ring_t, seg_seq0, n_seg, dt_med, filt_fwd, filt_t, filt_x, trk_b); _central_d2_1ch(ring_t, seg_seq0, n_seg, GAP_RESET_S, filt_fwd, filt_x)
        for j in range(n_c): trk_b[j * 3 + ax] = np.float32(filt_x[j << 1])
        for i in range(n_seg): filt_fwd[i] = np.float64(ring_acc[((seg_seq0 + i) & RING_MASK) * 27 + 6 + ax])
        _bandpass_09_025(ring_t, seg_seq0, n_seg, dt_med, filt_fwd, filt_t, filt_x, trk_b)
        for j in range(n_c): trk_b[COM_ACH_OFF + j * 3 + ax] = np.float32(np.float64(trk_b[COM_ACH_OFF + j * 3 + ax]) + np.float64(np.float32(filt_fwd[j << 1])))
        for c in range(3):
            if abs(u_ch3[c]) < 1e-9: continue
            for i in range(n_seg): filt_fwd[i] = _q3_mat_elem(ring_q3, ((seg_seq0 + i) & RING_MASK) * 27 + 6, ax * 3 + c)
            _bandpass_09_025(ring_t, seg_seq0, n_seg, dt_med, filt_fwd, filt_t, filt_x, trk_b); _central_d2_1ch(ring_t, seg_seq0, n_seg, GAP_RESET_S, filt_fwd, filt_x)
            for j in range(n_c): trk_b[COM_ACH_OFF + j * 3 + ax] = np.float32(np.float64(trk_b[COM_ACH_OFF + j * 3 + ax]) + np.float64(np.float32(filt_x[j << 1] * u_ch3[c])))
    dm = np.empty(1, np.int16)
    filt_fwd[0] = 0.0
    for i in range(1, n_seg): ra, rb = (seg_seq0 + i) & RING_MASK, (seg_seq0 + i - 1) & RING_MASK; filt_fwd[i] = _q3_ang_deg(ring_hq, ra * 3, rb * 3) / min(0.25, max(1e-4, ring_t[ra] - ring_t[rb]))
    _zp_filtfilt_1ch(ring_t, seg_seq0, n_seg, dt_med, 1.0 / (_TWO_PI * 3.0), Z_BUTTER, GAP_RESET_S, filt_fwd, filt_t, filt_x, dm, 0, False, 8)
    for j in range(n_c): trk_b[COM_WHMD_OFF + j] = np.float32(filt_fwd[j << 1])
    filt_fwd[0] = 0.0
    for i in range(1, n_seg): ra, rb = (seg_seq0 + i) & RING_MASK, (seg_seq0 + i - 1) & RING_MASK; filt_fwd[i] = _q3_ang_deg(ring_q3, ra * 27 + 6, rb * 27 + 6) / min(0.25, max(1e-4, ring_t[ra] - ring_t[rb]))
    _zp_filtfilt_1ch(ring_t, seg_seq0, n_seg, dt_med, 1.0 / (_TWO_PI * 3.0), Z_BUTTER, GAP_RESET_S, filt_fwd, filt_t, filt_x, dm, 0, False, 8)
    for j in range(n_c): trk_b[COM_WCH_OFF + j] = np.float32(filt_fwd[j << 1])
    r_hmd, r_ch = np.empty(9), np.empty(9)
    for j in range(n_c):
        ri = (seg_seq0 + (j << 1)) & RING_MASK
        _q3_to_mat3(ring_hq, ri * 3, r_hmd, 0)
        _q3_to_mat3(ring_q3, ri * 27 + 6, r_ch, 0)
        trk_b[COM_GAZE_OFF + j] = np.float32(wrap_rad(hmd_yaw_rad_from_mat3(r_hmd, 0) - hmd_yaw_rad_from_mat3(r_ch, 0)))
@njit(nogil=True, cache=True)
def _aa_step_njit(aa_y, aa_v, aa_px, aa_pq, x_now, reset_f, dt, c_state):
    if not reset_f:
        for q in range(10):
            o, p = 30 + q * 4, q * 4
            if x_now[o] * aa_pq[p] + x_now[o + 1] * aa_pq[p + 1] + x_now[o + 2] * aa_pq[p + 2] + x_now[o + 3] * aa_pq[p + 3] < 0.0: x_now[o : o + 4] = -x_now[o : o + 4]
    aa_pq[:40] = x_now[30:70]
    if reset_f: aa_y[:70] = aa_px[:70] = x_now[:70]; aa_v[:70] = 0.0; return
    dtc = min(GAP_RESET_S, max(1e-6, dt))
    if abs(dtc - c_state[0]) > 1e-9:
        ex, cd, sd = math.exp(-AA_SIG * dtc), math.cos(AA_WD * dtc), math.sin(AA_WD * dtc)
        c_state[0], c_state[1], c_state[2], c_state[3], c_state[4] = dtc, ex * (cd + AA_SIG_OVER_WD * sd), ex * (sd * AA_INV_WD), ex * (AA_NEG_WN2_OVER_WD * sd), ex * (cd - AA_SIG_OVER_WD * sd)
    cee, cev, cve, cvv = c_state[1], c_state[2], c_state[3], c_state[4]
    for i in range(70): uk = 0.5 * (aa_px[i] + x_now[i]); e0 = aa_y[i] - uk; vi = aa_v[i]; aa_y[i] = uk + cee * e0 + cev * vi; aa_v[i] = cve * e0 + cvv * vi; aa_px[i] = x_now[i]
@njit(nogil=True, cache=True)
def _interp_strided_yaw(t_arr, t_off, t_str, y_arr, y_off, y_str, n, t_rel):
    if n <= 1: return y_arr[y_off] if n == 1 else 0.0
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if t_arr[t_off + mid * t_str] < t_rel: lo = mid + 1
        else: hi = mid
    if lo == 0: return y_arr[y_off]
    t0, t1, th0, th1 = t_arr[t_off + (lo - 1) * t_str], t_arr[t_off + lo * t_str], y_arr[y_off + (lo - 1) * y_str], y_arr[y_off + lo * y_str]
    return wrap_rad(th0 + min(1.0, max(0.0, (t_rel - t0) / max(1e-6, t1 - t0))) * wrap_rad(th1 - th0))
@njit(nogil=True, cache=True)
def _interp_grid_yaw_s_impl(grid_tg, grid_v64, m_off, m_len, t_rel, k): return _interp_strided_yaw(grid_tg, m_off, 1, grid_v64, m_off * GRID_VEC64_STRIDE + GV_THSM + k, GRID_VEC64_STRIDE, m_len, t_rel)
@register_jitable
def _interp_grid_yaw_s(grid_tg, grid_v64, m_off, m_len, t_rel, k): return _interp_grid_yaw_s_impl(grid_tg, grid_v64, np.int64(m_off), np.int64(m_len), t_rel, np.int64(k))
@njit(nogil=True, cache=True)
def _nearest_grid_local(grid_tg, m_off, m_len, t_rel):
    if m_len <= 1: return 0
    lo, hi = 0, m_len - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if grid_tg[m_off + mid] < t_rel: lo = mid + 1
        else: hi = mid
    return (lo - 1) if (lo > 0 and abs(t_rel - grid_tg[m_off + lo - 1]) < abs(t_rel - grid_tg[m_off + lo])) else lo
@njit(nogil=True, cache=True)
def _win_bounds(ring_t, seg_seq0, t0, n_c, tc, j0, j1):
    while j0 < n_c and (ring_t[(seg_seq0 + (j0 << 1)) & RING_MASK] - t0) < tc - WIN_HALF_S: j0 += 1
    j1 = max(j1, j0)
    while j1 < n_c and (ring_t[(seg_seq0 + (j1 << 1)) & RING_MASK] - t0) <= tc + WIN_HALF_S: j1 += 1
    return j0, j1
@njit(nogil=True, cache=True)
def _clamp_edge_anat(e, u6, b_hip, b_lch, b_ul, b_ll, b_ua):
    if e == 0: u6[1], u6[4] = min(max(u6[1], -0.02), b_hip), min(u6[4], 0.02)
    elif e == 1 or e == EDGE_HIP_CHEST_DIRECT: u6[1], u6[4] = max(u6[1], -0.02), min(u6[4], -0.15 * b_lch)
    elif e == 2 or e == 3: u6[4] = max(u6[4], 0.15 * b_ul)
    elif e == 4 or e == 5: u6[1], u6[4] = min(u6[1], -0.15 * b_ul), max(u6[4], 0.15 * b_ll)
    elif e == 6 or e == 7: u6[4] = max(u6[4], 0.15 * b_ua)
    npn, ncn = math.sqrt(u6[0] * u6[0] + u6[1] * u6[1] + u6[2] * u6[2]), math.sqrt(u6[3] * u6[3] + u6[4] * u6[4] + u6[5] * u6[5])
    if npn > 0.35: u6[:3] *= 0.35 / npn
    if ncn > 0.45: u6[3:6] *= 0.45 / ncn
@njit(nogil=True, cache=True)
def _proj_xz(trk, bo, u0, u1, u2): return np.float64(trk[bo]) + np.float64(trk[bo + 3]) * u0 + np.float64(trk[bo + 4]) * u1 + np.float64(trk[bo + 5]) * u2, np.float64(trk[bo + 2]) + np.float64(trk[bo + 9]) * u0 + np.float64(trk[bo + 10]) * u1 + np.float64(trk[bo + 11]) * u2
@njit(nogil=True, cache=True)
def _rot_trk_cols(trk, bo, c, s, sgn, a3, c0):
    for col in range(3):
        k0, k1, k2 = np.float64(trk[bo + 3 + col]), np.float64(trk[bo + 6 + col]), np.float64(trk[bo + 9 + col])
        a3[0, c0 + col], a3[1, c0 + col], a3[2, c0 + col] = sgn * (c * k0 + s * k2), sgn * k1, sgn * (-s * k0 + c * k2)
@njit(nogil=True, cache=True)
def _edge_frame_row(ring_t, trk_a, trk_b, grid_tg, grid_v64, e, seg_seq0, n_seg, j, t0, use_align, m_off, m_len, y3, a36):
    bo, kpf, kcf = j * 12, 0.0, 0.0
    for q in range(3, 12): vp, vc = np.float64(trk_a[bo + q]), np.float64(trk_b[bo + q]); kpf += vp * vp; kcf += vc * vc
    km = max(kpf, kcf)
    if km < (16.0 if (e == 6 or e == 7) else 1.44): return -1.0
    kr = 1.0 if (e == 6 or e == 7 or km >= 7.84) else ((math.sqrt(km) - TORSO_K_FROB_MIN) / (TORSO_K_FROB_FULL - TORSO_K_FROB_MIN))
    apx, apy, apz, acx, acy, acz = np.float64(trk_a[bo]), np.float64(trk_a[bo + 1]), np.float64(trk_a[bo + 2]), np.float64(trk_b[bo]), np.float64(trk_b[bo + 1]), np.float64(trk_b[bo + 2])
    cp, sp, cc, sc = 1.0, 0.0, 1.0, 0.0
    if use_align:
        tr = ring_t[(seg_seq0 + (j << 1)) & RING_MASK] - t0; thp, thc = _interp_grid_yaw_s(grid_tg, grid_v64, m_off, m_len, tr, EDGE_PARENT[e]), _interp_grid_yaw_s(grid_tg, grid_v64, m_off, m_len, tr, EDGE_CHILD[e])
        cp, sp, cc, sc = math.cos(thp), math.sin(thp), math.cos(thc), math.sin(thc)
    y3[0], y3[1], y3[2] = (cc * acx + sc * acz) - (cp * apx + sp * apz), acy - apy, (-sc * acx + cc * acz) - (-sp * apx + cp * apz)
    _rot_trk_cols(trk_a, bo, cp, sp, 1.0, a36, 0); _rot_trk_cols(trk_b, bo, cc, sc, -1.0, a36, 3)
    i0 = j << 1; i1 = min(n_seg - 1, i0 + 2); return min(0.25, max(1e-4, (ring_t[(seg_seq0 + i1) & RING_MASK] - ring_t[(seg_seq0 + i0) & RING_MASK]) if i1 > i0 else 0.04)) * kr
@njit(nogil=True, cache=True)
def _gram_accum_3d(a3d, y3, u, uo, dim, w, inv_d2, g, r):
    r2 = 0.0
    for ax in range(3):
        pr = 0.0
        for q in range(dim): pr += a3d[ax, q] * u[uo + q]
        d = y3[ax] - pr; r2 += d * d
    rat = r2 * inv_d2; wt = w / (1.0 + rat * rat)
    for ax in range(3):
        yv = y3[ax]
        for i in range(dim):
            wi = wt * a3d[ax, i]; r[i] += wi * yv
            for q in range(i, dim): g[i * dim + q] += wi * a3d[ax, q]
@njit(nogil=True, cache=True)
def _cauchy_irls_solve(a_mat, y_mat, bw, inv_d2, mc, dim, u_nom, uo, lam, use_prior, g_prior, go, rhs_prior, write_g, out_g, out_rhs, out_u, md_out):
    dd = dim * dim; out_u[:dim] = u_nom[uo : uo + dim]; g, r, mc_m, rd, l_b = np.empty(dd), np.empty(dim), np.empty(dd), np.empty(dim), np.empty(dd)
    for it in range(STRAP_N_IRLS):
        g[:] = 0.0; r[:] = 0.0
        for m in range(mc): _gram_accum_3d(a_mat[m], y_mat[m], out_u, 0, dim, bw[m], inv_d2[m], g, r)
        for i in range(dim):
            for q in range(i + 1, dim): g[q * dim + i] = g[i * dim + q]
        if it == STRAP_N_IRLS - 1 and write_g:
            for i in range(dd): out_g[go + i] += g[i]
            for i in range(dim): out_rhs[uo + i] += r[i]
        if use_prior: mc_m[:] = g + g_prior[go : go + dd]; rd[:] = r + rhs_prior[uo : uo + dim] + lam * u_nom[uo : uo + dim]
        else: mc_m[:] = g; rd[:] = r + lam * u_nom[uo : uo + dim]
        md_out[:dd] = mc_m
        for i in range(dim): mc_m[i * (dim + 1)] += lam
        if it == STRAP_N_IRLS - 1 and write_g:
            for i in range(dd): g_prior[go + i] += g[i]
            for i in range(dim): rhs_prior[uo + i] += r[i]
        if not solve_spd_cholesky(dim, mc_m, rd, out_u, l_b, 1e-12): out_u[:dim] = u_nom[uo : uo + dim]; break
@njit(nogil=True, cache=True)
def _solve_edge_strap_njit(ring_t, seg_flags, trk_a, trk_b, grid_tg, grid_v64, u_nom, g_run, rhs_run, e, seg_off, seg_seq0, n_seg, n_c, use_align, m_off, m_len, use_prior, b_hip, b_lch, b_ul, b_ll, b_ua, out_u, out_u_off, write_g, out_g, out_rhs, use_frz_cand, u_frz):
    uo, go, n_act = e * 6, e * 36, 0
    for j in range(n_c): n_act += 1 if (seg_flags[seg_off + (j << 1)] & SFLAG_UPRIGHT_ACT) != 0 else 0
    u6, eigs, w36 = np.empty(6), np.empty(6), np.empty(36)
    u_anc = u_nom
    lam_e = STRAP_LAM
    if use_frz_cand and (_jacobi6_eigs(g_run, go, eigs, w36) < GREEN_MIN_EIG_BG):
        u_anc = u_frz
        lam_e = STRAP_WARM_LAM
    if n_act < 12:
        if not use_prior: out_u[out_u_off : out_u_off + 6] = u_anc[uo : uo + 6]; return 0.0
        m6, r6 = g_run[go : go + 36].copy(), rhs_run[uo : uo + 6] + lam_e * u_anc[uo : uo + 6]
        for i in range(6): m6[i * 7] += lam_e
        if solve_spd_cholesky(6, m6, r6, u6, w36, 1e-12): _clamp_edge_anat(e, u6, b_hip, b_lch, b_ul, b_ll, b_ua); out_u[out_u_off : out_u_off + 6] = u6
        else: out_u[out_u_off : out_u_off + 6] = u_anc[uo : uo + 6]
        return _jacobi6_eigs(g_run, go, eigs, w36)
    t0, a_mat, y_mat, bw, inv_d2, mc = ring_t[seg_seq0 & RING_MASK], np.empty((n_act, 3, 6)), np.empty((n_act, 3)), np.empty(n_act), np.empty(n_act), 0
    for j in range(n_c):
        if (seg_flags[seg_off + (j << 1)] & SFLAG_UPRIGHT_ACT) == 0: continue
        w = _edge_frame_row(ring_t, trk_a, trk_b, grid_tg, grid_v64, e, seg_seq0, n_seg, j, t0, use_align, m_off, m_len, y_mat[mc], a_mat[mc])
        if w >= 0.0: bw[mc] = w; dsc = 0.25 + 0.25 * math.sqrt(y_mat[mc, 0] ** 2 + y_mat[mc, 1] ** 2 + y_mat[mc, 2] ** 2); inv_d2[mc] = 1.0 / (dsc * dsc); mc += 1
    md6 = np.empty(36); _cauchy_irls_solve(a_mat, y_mat, bw, inv_d2, mc, 6, u_anc, uo, lam_e, use_prior, g_run, go, rhs_run, write_g, out_g, out_rhs, u6, md6)
    _clamp_edge_anat(e, u6, b_hip, b_lch, b_ul, b_ll, b_ua); out_u[out_u_off : out_u_off + 6] = u6; return _jacobi6_eigs(md6, 0, eigs, w36)
@njit(nogil=True, cache=True)
def _accum_exit_gram_njit(ring_t, seg_flags, trk_a, trk_b, grid_tg, grid_v64, u_p1, e, seg_off, seg_seq0, n_seg, n_c, m_off, m_len, g_ex, rhs_ex):
    uo, go, t0, req, g6, r6, y3, a36, cnt = e * 6, e * 36, ring_t[seg_seq0 & RING_MASK], SFLAG_UPRIGHT_ACT | SFLAG_EXIT_SLICE, np.zeros(36), np.zeros(6), np.empty(3), np.empty((3, 6)), 0
    for j in range(n_c):
        if (seg_flags[seg_off + (j << 1)] & req) != req: continue
        w = _edge_frame_row(ring_t, trk_a, trk_b, grid_tg, grid_v64, e, seg_seq0, n_seg, j, t0, True, m_off, m_len, y3, a36)
        if w >= 0.0: dsc = 0.25 + 0.25 * math.sqrt(y3[0] * y3[0] + y3[1] * y3[1] + y3[2] * y3[2]); _gram_accum_3d(a36, y3, u_p1, uo, 6, w, 1.0 / (dsc * dsc), g6, r6); cnt += 1
    for i in range(6):
        rhs_ex[uo + i] += r6[i]
        for q in range(i, 6): v = g6[i * 6 + q]; g_ex[go + i * 6 + q] += v; g_ex[go + q * 6 + i] += v if q != i else 0.0
    return cnt
@njit(nogil=True, cache=True)
def _reset_win_strap_quality_njit(bg: BgRefState) -> None:
    wk = bg.arena_work_f64
    wk[WK_WIN_TRK_BP_SQ : WK_WIN_EDGE_UWIN] = 0.0
    bg.arena_work_bool[WKB_WIN_EDGE_EXIT_OK : WKB_WIN_EDGE_EXIT_OK + 18] = False
@njit(nogil=True, cache=True)
def _decay_strap_gram_body_legs_njit(strap_row: np.ndarray, decay: float) -> None:
    for e in range(NUM_EDGES_TOTAL):
        if e == 6 or e == 7: continue
        go = e * 36
        ro = 324 + e * 6
        for i in range(36):
            v = strap_row[go + i] * decay
            strap_row[go + i] = 0.0 if abs(v) < 1e-20 else v
        for i in range(6):
            v = strap_row[ro + i] * decay
            strap_row[ro + i] = 0.0 if abs(v) < 1e-20 else v
@njit(nogil=True, cache=True)
def _has_nonzero_gram_njit(strap_row: np.ndarray) -> bool:
    for i in range(324):
        if abs(strap_row[i]) > 1e-20:
            return True
    return False
@njit(nogil=True, cache=True)
def _accum_trk_quality_stats_njit(bg: BgRefState, seg_off: int, seg_seq0: int, n_seg: int, n_c: int, dt_med: float, slot: int, dst_buf: np.ndarray) -> None:
    if slot < 0 or slot >= MOUNT_SLOTS or n_seg <= 0 or n_c <= 0:
        return
    sfl = bg.arena_seg_flags
    lo_sq = 0.0; kf_sum = 0.0; up_cnt = 0; ex_kf = 0.0; ex_cnt = 0
    for j in range(n_c):
        fl = int(sfl[seg_off + (j << 1)])
        if (fl & SFLAG_UPRIGHT_ACT) == 0: continue
        bo = j * 12
        ax = np.float64(dst_buf[bo]); ay = np.float64(dst_buf[bo + 1]); az = np.float64(dst_buf[bo + 2])
        lo_sq += ax * ax + ay * ay + az * az
        k_sq = 0.0
        for m in range(3, 12):
            kv = np.float64(dst_buf[bo + m]); k_sq += kv * kv
        kf = math.sqrt(k_sq); kf_sum += kf; up_cnt += 1
        if (fl & SFLAG_EXIT_SLICE) != 0:
            ex_kf += kf; ex_cnt += 1
    wk = bg.arena_work_f64
    wk[WK_WIN_TRK_LO_SQ + slot] += lo_sq
    wk[WK_WIN_TRK_KFROB + slot] += kf_sum
    wk[WK_WIN_TRK_UP_CNT + slot] += float(up_cnt)
    wk[WK_WIN_TRK_EX_KFROB + slot] += ex_kf
    wk[WK_WIN_TRK_EX_CNT + slot] += float(ex_cnt)
    if up_cnt == 0 or n_seg < 8:
        return
    tau_hi = 1.0 / (_TWO_PI * BOUNCE_BP_HI_HZ)
    tau_lo = 1.0 / (_TWO_PI * BOUNCE_BP_LO_HZ)
    acc_off = slot * 3
    rt = bg.snap_t; racc = bg.snap_acc
    filt_t = bg.arena_filt[0]; filt_x = bg.arena_filt[1]; filt_f = bg.arena_filt[2]
    dm = np.empty(1, np.int16)
    t0_abs = rt[seg_seq0 & RING_MASK]
    dt_den = max(dt_med, 1e-4)
    bp_sq = 0.0
    for c in range(3):
        for i in range(n_seg):
            filt_f[i] = np.float64(racc[((seg_seq0 + i) & RING_MASK) * 27 + acc_off + c])
        _zp_filtfilt_1ch(rt, seg_seq0, n_seg, dt_med, tau_hi, Z_BUTTER, GAP_RESET_S, filt_f, filt_t, filt_x, dm, 0, False, 8)
        sub_s = 0
        while sub_s < n_seg:
            sub_e = _next_subseg(rt, seg_seq0, n_seg, GAP_RESET_S, sub_s, dm, 0, False)
            m = sub_e - sub_s
            if m >= 8:
                pad = max(4, min(min(MAX_PAD, m - 1), int(math.floor(3.0 * tau_lo / dt_den + 0.5))))
                for k in range(m):
                    rk = (seg_seq0 + sub_s + k) & RING_MASK
                    filt_t[pad + k] = rt[rk] - t0_abs
                    filt_x[pad + k] = np.float64(racc[rk * 27 + acc_off + c])
                _reflect_pad_1d(filt_t, pad, m)
                _reflect_pad_1d(filt_x, pad, m)
                _damp2_fb_inplace(filt_x, filt_t, m + (pad << 1), tau_lo, Z_BUTTER, GAP_RESET_S)
                ie = (sub_s + 1) & (~1)
                while ie < sub_e:
                    if (int(sfl[seg_off + ie]) & SFLAG_UPRIGHT_ACT) != 0:
                        bp = filt_f[ie] - filt_x[pad + (ie - sub_s)]
                        bp_sq += bp * bp
                    ie += 2
            sub_s = sub_e
    wk[WK_WIN_TRK_BP_SQ + slot] += bp_sq
@njit(nogil=True, cache=True)
def _accum_edge_rel_rms_njit(bg: BgRefState, edge_idx: int, seg_off: int, seg_seq0: int, n_seg: int, n_c: int, m_off: int, m_len: int, u_nom: np.ndarray, bones: np.ndarray) -> None:
    if edge_idx < 0 or edge_idx >= M4A_EDGE_COUNT or n_c < 12:
        return
    go = edge_idx * 36; ro = edge_idx * 6
    g_data = bg.arena_strap_f64[0, :324]; rhs_data = bg.arena_strap_f64[0, 324:378]
    m6 = np.empty(36); r6 = np.empty(6); u6 = np.empty(6); l6 = np.empty(36)
    for r in range(6):
        r6_i = r * 6
        for c in range(6):
            m6[r6_i + c] = 0.5 * (g_data[go + r6_i + c] + g_data[go + c * 6 + r])
        m6[r6_i + r] += M4A_FALLBACK_LAM
        r6[r] = rhs_data[ro + r] + M4A_FALLBACK_LAM * u_nom[ro + r]
    if solve_spd_cholesky(6, m6, r6, u6, l6, 1e-12):
        _clamp_edge_anat(edge_idx, u6, bones[BONE_HIP_LEN], bones[BONE_L_CH], bones[BONE_ULEG_LEN], bones[BONE_LLEG_LEN], bones[BONE_UARM_LEN])
    else:
        for i in range(6): u6[i] = u_nom[ro + i]
    u0, u1, u2, u3, u4, u5 = u6[0], u6[1], u6[2], u6[3], u6[4], u6[5]
    p = int(EDGE_PARENT[edge_idx]); c = int(EDGE_CHILD[edge_idx])
    rt = bg.snap_t; sfl = bg.arena_seg_flags; ta = bg.arena_trk_a; tb = bg.arena_trk_b
    gtg = bg.arena_grid_tg; gv64 = bg.arena_grid_vec64
    t0 = rt[seg_seq0 & RING_MASK]
    num = 0.0; den = 0.0; sel_cnt = 0
    for j in range(n_c):
        i50 = j << 1
        if (int(sfl[seg_off + i50]) & SFLAG_UPRIGHT_ACT) == 0: continue
        bo = j * 12
        kp00 = np.float64(ta[bo + 3]); kp01 = np.float64(ta[bo + 4]); kp02 = np.float64(ta[bo + 5])
        kp10 = np.float64(ta[bo + 6]); kp11 = np.float64(ta[bo + 7]); kp12 = np.float64(ta[bo + 8])
        kp20 = np.float64(ta[bo + 9]); kp21 = np.float64(ta[bo + 10]); kp22 = np.float64(ta[bo + 11])
        kc00 = np.float64(tb[bo + 3]); kc01 = np.float64(tb[bo + 4]); kc02 = np.float64(tb[bo + 5])
        kc10 = np.float64(tb[bo + 6]); kc11 = np.float64(tb[bo + 7]); kc12 = np.float64(tb[bo + 8])
        kc20 = np.float64(tb[bo + 9]); kc21 = np.float64(tb[bo + 10]); kc22 = np.float64(tb[bo + 11])
        kpf = kp00*kp00 + kp01*kp01 + kp02*kp02 + kp10*kp10 + kp11*kp11 + kp12*kp12 + kp20*kp20 + kp21*kp21 + kp22*kp22
        kcf = kc00*kc00 + kc01*kc01 + kc02*kc02 + kc10*kc10 + kc11*kc11 + kc12*kc12 + kc20*kc20 + kc21*kc21 + kc22*kc22
        km = max(kpf, kcf)
        if km < 1.44: continue
        kr = 1.0 if km >= 7.84 else ((math.sqrt(km) - TORSO_K_FROB_MIN) / (TORSO_K_FROB_FULL - TORSO_K_FROB_MIN))
        i1 = min(n_seg - 1, i50 + 2)
        dt_eff = min(0.25, max(1e-4, (rt[(seg_seq0 + i1) & RING_MASK] - rt[(seg_seq0 + i50) & RING_MASK]) if i1 > i50 else 0.04))
        t_rel = rt[(seg_seq0 + i50) & RING_MASK] - t0
        thp = _interp_grid_yaw_s(gtg, gv64, m_off, m_len, t_rel, p)
        thc = _interp_grid_yaw_s(gtg, gv64, m_off, m_len, t_rel, c)
        cp = math.cos(thp); sp = math.sin(thp); cc = math.cos(thc); sc = math.sin(thc)
        apx0 = np.float64(ta[bo]); apy = np.float64(ta[bo + 1]); apz0 = np.float64(ta[bo + 2])
        acx0 = np.float64(tb[bo]); acy = np.float64(tb[bo + 1]); acz0 = np.float64(tb[bo + 2])
        yx = (cc * acx0 + sc * acz0) - (cp * apx0 + sp * apz0)
        yy = acy - apy
        yz = (-sc * acx0 + cc * acz0) - (-sp * apx0 + cp * apz0)
        a00 = cp * kp00 + sp * kp20; a01 = cp * kp01 + sp * kp21; a02 = cp * kp02 + sp * kp22
        a03 = -(cc * kc00 + sc * kc20); a04 = -(cc * kc01 + sc * kc21); a05 = -(cc * kc02 + sc * kc22)
        a20 = -sp * kp00 + cp * kp20; a21 = -sp * kp01 + cp * kp21; a22 = -sp * kp02 + cp * kp22
        a23 = -(-sc * kc00 + cc * kc20); a24 = -(-sc * kc01 + cc * kc21); a25 = -(-sc * kc02 + cc * kc22)
        rx = yx - (a00*u0 + a01*u1 + a02*u2 + a03*u3 + a04*u4 + a05*u5)
        ry = yy - (kp10*u0 + kp11*u1 + kp12*u2 - kc10*u3 - kc11*u4 - kc12*u5)
        rz = yz - (a20*u0 + a21*u1 + a22*u2 + a23*u3 + a24*u4 + a25*u5)
        w = dt_eff * kr
        num += w * (rx * rx + ry * ry + rz * rz)
        den += w * (yx * yx + yy * yy + yz * yz)
        sel_cnt += 1
    wk = bg.arena_work_f64
    wk[WK_WIN_EDGE_REL_NUM + edge_idx] += num
    wk[WK_WIN_EDGE_REL_DEN + edge_idx] += den
    wk[WK_WIN_EDGE_REL_CNT + edge_idx] += float(sel_cnt)
@njit(nogil=True, cache=True)
def _finalize_win_strap_metrics_njit(bg: BgRefState, win_epoch_dur_s: float, m6: bool, hl: bool, hr: bool, u_nom: np.ndarray, bones: np.ndarray) -> None:
    bg.solve_f64[BG_SF_WIN_EPOCH_DUR_S] = win_epoch_dur_s
    wk = bg.arena_work_f64; wb = bg.arena_work_bool
    for k in range(NUM_IMUS):
        up_cnt = int(round(wk[WK_WIN_TRK_UP_CNT + k]))
        if k < MOUNT_SLOTS and up_cnt >= 12:
            inv_n = 1.0 / float(up_cnt)
            bp_rms = math.sqrt(max(0.0, wk[WK_WIN_TRK_BP_SQ + k] * inv_n))
            lo_rms = math.sqrt(max(0.0, wk[WK_WIN_TRK_LO_SQ + k] * inv_n))
            wk[WK_VEC9_A + k] = bp_rms
            wk[WK_VEC9_B + k] = bp_rms / max(lo_rms, 0.15)
            wk[WK_VEC9_C + k] = wk[WK_WIN_TRK_KFROB + k] * inv_n
        else:
            wk[WK_VEC9_A + k] = 0.0; wk[WK_VEC9_B + k] = 0.0; wk[WK_VEC9_C + k] = 0.0
        ex_cnt = int(round(wk[WK_WIN_TRK_EX_CNT + k]))
        wk[WK_VEC9_D + k] = (wk[WK_WIN_TRK_EX_KFROB + k] / float(ex_cnt)) if (k < MOUNT_SLOTS and ex_cnt >= 8) else 0.0
    g_data = bg.arena_strap_f64[0, :324]; rhs_data = bg.arena_strap_f64[0, 324:378]
    snap_has_frz = bg.solve_u8[BG_SU_SNAP_HAS_FROZEN_ONLINE_U] != 0
    snap_frz_mask = int(bg.solve_i64[BG_SI_SNAP_FROZEN_LOCKED_MASK])
    m6_a = np.empty(36); r6_a = np.empty(6); u6_b = np.empty(6); l6_b = np.empty(36); eig6 = np.empty(6)
    for e in range(NUM_EDGES_TOTAL):
        wb[WKB_WIN_EDGE_EXIT_OK + e] = False
        wb[WKB_WIN_EDGE_STRAP_CLEAN + e] = False
        ro = e * 6
        for i in range(6): wk[WK_WIN_EDGE_UWIN + ro + i] = u_nom[ro + i]
        if not _is_edge_active(e, m6, hl, hr): continue
        if e == 6 or e == 7:
            wb[WKB_WIN_EDGE_EXIT_OK + e] = True
            continue
        p = int(EDGE_PARENT[e]); c = int(EDGE_CHILD[e])
        is_torso = (e == 0) or (e == 1) or (e == 8)
        bp_lim = M4A_BOUNCE_RMS_TORSO_MAX if is_torso else M4A_BOUNCE_RMS_LEG_MAX
        bp_max = max(wk[WK_VEC9_A + p], wk[WK_VEC9_A + c])
        br_max = max(wk[WK_VEC9_B + p], wk[WK_VEC9_B + c])
        bounce_ok = (bp_max <= bp_lim) and (br_max <= M4A_BOUNCE_RATIO_MAX)
        exit_kf = 0.5 * (wk[WK_VEC9_D + p] + wk[WK_VEC9_D + c])
        wb[WKB_WIN_EDGE_EXIT_OK + e] = bounce_ok and (exit_kf >= M4A_MIN_MEAN_KFROB)
        if e >= M4A_EDGE_COUNT: continue
        go = e * 36
        min_eig_win = _jacobi6_eigs(g_data, go, eig6, l6_b)
        mean_kf = 0.5 * (wk[WK_VEC9_C + p] + wk[WK_VEC9_C + c])
        rel_cnt = int(round(wk[WK_WIN_EDGE_REL_CNT + e]))
        rel_den = wk[WK_WIN_EDGE_REL_DEN + e]
        rel_rms = math.sqrt(max(0.0, wk[WK_WIN_EDGE_REL_NUM + e] / max(rel_den, 1e-12))) if (rel_cnt >= 8 and rel_den > 1e-9) else 1.0
        rel_lim = M4A_MAX_REL_RMS_E0 if e == 0 else M4A_MAX_REL_RMS
        slip_clean = (not wb[WKB_SEG_SLIP + p]) and (not wb[WKB_SEG_SLIP + c])
        clean = (win_epoch_dur_s >= M4A_MIN_WINDOW_DUR_S) and slip_clean and bounce_ok and (min_eig_win >= M4A_MIN_EIG_WIN) and (mean_kf >= M4A_MIN_MEAN_KFROB) and (rel_rms <= rel_lim)
        use_frz = snap_has_frz and ((snap_frz_mask & (1 << e)) != 0)
        lam = STRAP_LAM if use_frz else M4A_FALLBACK_LAM
        for r in range(6):
            r6i = r * 6
            for col in range(6):
                m6_a[r6i + col] = 0.5 * (g_data[go + r6i + col] + g_data[go + col * 6 + r])
            m6_a[r6i + r] += lam
            anc_r = wk[WK_SNAP_FROZEN_ONLINE_U + ro + r] if use_frz else u_nom[ro + r]
            r6_a[r] = rhs_data[ro + r] + lam * anc_r
        if solve_spd_cholesky(6, m6_a, r6_a, u6_b, l6_b, 1e-12):
            all_fin = True
            for i in range(6):
                if not math.isfinite(u6_b[i]): all_fin = False; break
            if all_fin:
                _clamp_edge_anat(e, u6_b, bones[BONE_HIP_LEN], bones[BONE_L_CH], bones[BONE_ULEG_LEN], bones[BONE_LLEG_LEN], bones[BONE_UARM_LEN])
                for i in range(6): wk[WK_WIN_EDGE_UWIN + ro + i] = u6_b[i]
                wb[WKB_WIN_EDGE_STRAP_CLEAN + e] = clean
            else:
                for i in range(6): wk[WK_WIN_EDGE_UWIN + ro + i] = wk[WK_SNAP_FROZEN_ONLINE_U + ro + i] if use_frz else u_nom[ro + i]
        else:
            for i in range(6): wk[WK_WIN_EDGE_UWIN + ro + i] = wk[WK_SNAP_FROZEN_ONLINE_U + ro + i] if use_frz else u_nom[ro + i]
@njit(nogil=True, cache=True)
def _solve_chest_head_u_njit(ring_t, seg_flags, trk_a, hmd_ahf, grid_tg, grid_v64, u_ch_nom, seg_off, seg_seq0, n_seg, n_c, use_align, m_off, m_len, out_u3):
    t0, n_act = ring_t[seg_seq0 & RING_MASK], 0
    for j in range(n_c): n_act += 1 if (seg_flags[seg_off + (j << 1)] & SFLAG_UPRIGHT_ACT) != 0 else 0
    a_m, y_m, dts, inv_d2, mc = np.empty((n_act, 3, 3)), np.empty((n_act, 3)), np.empty(n_act), np.empty(n_act), 0
    for j in range(n_c):
        if (seg_flags[seg_off + (j << 1)] & SFLAG_UPRIGHT_ACT) == 0: continue
        bo, ho, i0 = j * 12, j * 3, j << 1; i1 = min(n_seg - 1, i0 + 2); dts[mc] = min(0.25, max(1e-4, (ring_t[(seg_seq0 + i1) & RING_MASK] - ring_t[(seg_seq0 + i0) & RING_MASK]) if i1 > i0 else 0.04))
        ax, ay, az, hx, hy, hz = np.float64(trk_a[bo]), np.float64(trk_a[bo + 1]), np.float64(trk_a[bo + 2]), np.float64(hmd_ahf[ho]), np.float64(hmd_ahf[ho + 1]), np.float64(hmd_ahf[ho + 2])
        c2, s2 = (1.0, 0.0)
        if use_align: th2 = _interp_grid_yaw_s(grid_tg, grid_v64, m_off, m_len, ring_t[(seg_seq0 + i0) & RING_MASK] - t0, 2); c2, s2 = math.cos(th2), math.sin(th2)
        y_m[mc, 0], y_m[mc, 1], y_m[mc, 2] = hx - (c2 * ax + s2 * az), hy - ay, hz - (-s2 * ax + c2 * az); _rot_trk_cols(trk_a, bo, c2, s2, 1.0, a_m[mc], 0)
        dsc = 0.25 + 0.25 * math.sqrt(y_m[mc, 0] ** 2 + y_m[mc, 1] ** 2 + y_m[mc, 2] ** 2); inv_d2[mc] = 1.0 / (dsc * dsc); mc += 1
    u, dm9, dm3 = np.empty(3), np.empty(9), np.empty(3); _cauchy_irls_solve(a_m, y_m, dts, inv_d2, mc, 3, u_ch_nom, 0, max(STRAP_LAM, 120.0), False, dm9, 0, dm3, False, dm9, dm3, u, dm9)
    nrm = math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]); out_u3[:3] = (u * (0.45 / nrm)) if nrm > 0.45 else u
@njit(nogil=True, cache=True)
def _cal_edge_yaw_njit(ring_t, seg_flags, trk_a, trk_b, u_p1, e, seg_off, seg_seq0, n_c, dur_s, cal_yaw, cal_lock, dyc_e: float = 0.0):
    if n_c <= 0: return
    t0, cal_end, j_end, n_cal = ring_t[seg_seq0 & RING_MASK], min(CAL_WINDOW_MAX_S, max(20.0, 0.45 * dur_s)), n_c, 0
    for j in range(n_c):
        if ring_t[(seg_seq0 + (j << 1)) & RING_MASK] - t0 > cal_end: j_end = j; break
    for j in range(j_end): n_cal += 1 if (seg_flags[seg_off + (j << 1)] & SFLAG_UPRIGHT_ACT) != 0 else 0
    if n_cal < 40: return
    stride, uo, cnt, seen = max(1, (n_cal + HUBER_CAP - 1) // HUBER_CAP), e * 6, 0, 0
    tx, tz, sx, sz, act, wk, out3 = np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP, np.int32), np.empty(HUBER_CAP), np.empty(3)
    for j in range(j_end):
        if (seg_flags[seg_off + (j << 1)] & SFLAG_UPRIGHT_ACT) == 0: continue
        if seen % stride == 0 and cnt < HUBER_CAP: tx[cnt], tz[cnt] = _proj_xz(trk_a, j * 12, u_p1[uo], u_p1[uo + 1], u_p1[uo + 2]); sx[cnt], sz[cnt] = _proj_xz(trk_b, j * 12, u_p1[uo + 3], u_p1[uo + 4], u_p1[uo + 5]); cnt += 1
        seen += 1
    _huber2d_align_core(tx, tz, sx, sz, cnt, 0.5, 6, 0.25, 1.0 / np.float64(stride), act, wk, out3)
    if out3[1] >= min(max(12.0 * (n_cal / 25.0), 120.0), 180.0) and out3[2] >= 0.80: cal_yaw[e], cal_lock[e] = wrap_rad(out3[0] - dyc_e), True
@njit(nogil=True, cache=True)
def _mark_hip_rms_gate_njit(ring_t, seg_flags, trk_a, grid_tg, grid_d32, grid_b, seg_off, seg_seq0, n_c, m_off, m_len):
    if m_len <= 0: return
    t0, j0, j1 = ring_t[seg_seq0 & RING_MASK], 0, 0
    for lm in range(m_len):
        gm = m_off + lm; j0, j1 = _win_bounds(ring_t, seg_seq0, t0, n_c, grid_tg[gm], j0, j1); nw, nup, nsit, nkn, nlie, sa2, say2, saxz2 = j1 - j0, 0, 0, 0, 0, 0.0, 0.0, 0.0
        for j in range(j0, j1):
            fl = seg_flags[seg_off + (j << 1)]
            if (fl & SFLAG_UPRIGHT_ACT) != 0: nup += 1; bo = j * 12; ax, ay, az = np.float64(trk_a[bo]), np.float64(trk_a[bo + 1]), np.float64(trk_a[bo + 2]); axz2, ay2 = ax * ax + az * az, ay * ay; saxz2 += axz2; say2 += ay2; sa2 += axz2 + ay2
            nsit += 1 if (fl & SFLAG_SIT) != 0 else 0; nkn += 1 if (fl & SFLAG_KNEEL) != 0 else 0; nlie += 1 if (fl & SFLAG_LIE) != 0 else 0
        inv_n = np.float32(1.0) / np.float32(nw) if nw > 0 else np.float32(0.0); up_f, do = np.float32(nup) * inv_n, gm * GRID_DIAG32_STRIDE
        grid_d32[do + GD_UP_F], grid_d32[do + GD_SIT_F], grid_d32[do + GD_KNEEL_F], grid_d32[do + GD_LIE_F] = up_f, np.float32(nsit) * inv_n, np.float32(nkn) * inv_n, np.float32(nlie) * inv_n
        grid_b[gm * GRID_BYTE_STRIDE + GB_HIP_OK] = 1 if (nw >= 5 and nup >= 6 and up_f >= np.float32(0.45) and 0.16 <= math.sqrt(sa2 / nup) <= 2.40 and math.sqrt(say2 / nup) <= 2.0 * max(math.sqrt(saxz2 / nup), 0.05)) else 0
@njit(nogil=True, cache=True)
def _huber_win_eval(atx, atz, asx, asz, mask, j0, j1, dh, mt, htx, htz, hsx, hsz, act, wk, out3):
    cnt = 0
    for j in range(j0, j1):
        if mask[j] != 0 and cnt < HUBER_CAP: htx[cnt], htz[cnt], hsx[cnt], hsz[cnt] = atx[j], atz[j], asx[j], asz[j]; cnt += 1
    _huber2d_align_core(htx, htz, hsx, hsz, cnt, dh, 6, mt, 1.0, act, wk, out3)
@njit(nogil=True, cache=True)
def _extract_edge_obs_njit(ring_t, seg_flags, trk_a, trk_b, grid_tg, grid_obs, grid_b, u_arr, u_off, e, seg_off, seg_seq0, n_c, m_off, m_len, apply_cal, cal_yaw, cal_locked, skip_unlocked_body):
    if m_len <= 0: return
    if apply_cal and (not cal_locked) and (skip_unlocked_body or e == 6 or e == 7):
        for lm in range(m_len): oo = (m_off + lm) * GRID_OBS_STRIDE; grid_obs[oo + GOBS_DNET + e] = grid_obs[oo + GOBS_INFE + e] = grid_obs[oo + GOBS_RE + e] = 0.0
        return
    cy, t0, atx, atz, asx, asz, msk = (cal_yaw if (apply_cal and cal_locked) else 0.0), ring_t[seg_seq0 & RING_MASK], np.empty(n_c), np.empty(n_c), np.empty(n_c), np.empty(n_c), np.empty(n_c, np.uint8)
    for j in range(n_c): msk[j] = 1 if (seg_flags[seg_off + (j << 1)] & SFLAG_UPRIGHT_ACT) != 0 else 0; atx[j], atz[j] = _proj_xz(trk_a, j * 12, u_arr[u_off], u_arr[u_off + 1], u_arr[u_off + 2]); asx[j], asz[j] = _proj_xz(trk_b, j * 12, u_arr[u_off + 3], u_arr[u_off + 4], u_arr[u_off + 5])
    htx, htz, hsx, hsz, act, wk, out3, j0, j1 = np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP, np.int32), np.empty(HUBER_CAP), np.empty(3), 0, 0
    for lm in range(m_len):
        gm = m_off + lm; oo = gm * GRID_OBS_STRIDE
        if grid_b[gm * GRID_BYTE_STRIDE + GB_HIP_OK] == 0: grid_obs[oo + GOBS_DNET + e] = grid_obs[oo + GOBS_INFE + e] = grid_obs[oo + GOBS_RE + e] = 0.0; continue
        j0, j1 = _win_bounds(ring_t, seg_seq0, t0, n_c, grid_tg[gm], j0, j1); _huber_win_eval(atx, atz, asx, asz, msk, j0, j1, 0.5, 0.25, htx, htz, hsx, hsz, act, wk, out3)
        grid_obs[oo + GOBS_DNET + e], grid_obs[oo + GOBS_INFE + e], grid_obs[oo + GOBS_RE + e] = wrap_rad(out3[0] - cy), out3[1], out3[2]
@njit(nogil=True, cache=True)
def _extract_chest_obs_njit(ring_t, seg_flags, trk_a, trk_b, hmd_ahf, grid_tg, grid_obs, grid_b, u_ch3, seg_off, seg_seq0, n_c, m_off, m_len, mode6t):
    if m_len <= 0: return
    t0, is_v, atx, atz, asx, asz, ctx, ctz, csx, csz = ring_t[seg_seq0 & RING_MASK], np.zeros(n_c, np.uint8), np.empty(n_c), np.empty(n_c), np.empty(n_c), np.empty(n_c), np.empty(n_c), np.empty(n_c), np.empty(n_c), np.empty(n_c)
    for j in range(n_c):
        if (seg_flags[seg_off + (j << 1)] & SFLAG_UPRIGHT_ACT) != 0 and trk_b[COM_WHMD_OFF + j] <= np.float32(180.0): is_v[j] = 1
        ho = j * 3; atx[j], atz[j], ctx[j], ctz[j], csx[j], csz[j] = np.float64(hmd_ahf[ho]), np.float64(hmd_ahf[ho + 2]), np.float64(trk_b[ho]), np.float64(trk_b[ho + 2]), np.float64(trk_b[COM_ACH_OFF + ho]), np.float64(trk_b[COM_ACH_OFF + ho + 2])
        asx[j], asz[j] = _proj_xz(trk_a, j * 12, u_ch3[0], u_ch3[1], u_ch3[2])
    htx, htz, hsx, hsz, act, wk, o_ch, o_cm, j0, j1 = np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP, np.int32), np.empty(HUBER_CAP), np.empty(3), np.empty(3), 0, 0
    for lm in range(m_len):
        gm = m_off + lm; oo, bo = gm * GRID_OBS_STRIDE, gm * GRID_BYTE_STRIDE
        if grid_b[bo + GB_HIP_OK] == 0: grid_b[bo + GB_WIN_ACT] = 0; grid_obs[oo + GOBS_DCH] = grid_obs[oo + GOBS_INFCH] = grid_obs[oo + GOBS_RCH] = 0.0; continue
        if not mode6t:
            t_cnt, t_minr = 0, 1.0
            for ti in range(3):
                te = TORSO_CHECK_EDGES[ti]
                if grid_obs[oo + GOBS_INFE + te] >= 20.0: t_cnt += 1; t_minr = min(t_minr, grid_obs[oo + GOBS_RE + te])
            if t_cnt >= 2 and t_minr < 0.70: grid_b[bo + GB_WIN_ACT] = 0; continue
        grid_b[bo + GB_WIN_ACT] = 1; j0, j1 = _win_bounds(ring_t, seg_seq0, t0, n_c, grid_tg[gm], j0, j1)
        _huber_win_eval(atx, atz, asx, asz, is_v, j0, j1, 0.5, 0.25, htx, htz, hsx, hsz, act, wk, o_ch); _huber_win_eval(ctx, ctz, csx, csz, is_v, j0, j1, 0.15, 0.10, htx, htz, hsx, hsz, act, wk, o_cm)
        nv = 0
        sv2 = swh2 = swc2 = 0.0
        for j in range(j0, j1):
            if is_v[j] != 0:
                nv += 1
                vn = np.float64(trk_b[COM_VNECK_OFF + j])
                wh = np.float64(trk_b[COM_WHMD_OFF + j]) * DEG_TO_RAD
                wc = np.float64(trk_b[COM_WCH_OFF + j]) * DEG_TO_RAD
                sv2 += vn * vn
                swh2 += wh * wh
                swc2 += wc * wc
        if nv > 0:
            inv_nv = 1.0 / float(nv)
            v_den = max(math.sqrt(sv2 * inv_nv), CH_VNECK_FLOOR_MS)
            wh_rms = math.sqrt(swh2 * inv_nv)
            wc_rms = math.sqrt(swc2 * inv_nv)
            rho = (CH_LEV_ERR_HMD_M * wh_rms + CH_LEV_ERR_CHEST_M * wc_rms) / v_den
        else:
            inv_nv = 0.0
            v_den = CH_VNECK_FLOOR_MS
            rho = 1e9
        ed, ei, er = o_ch[0], o_ch[1], o_ch[2]
        if o_cm[1] >= 15.0 and o_cm[2] >= 0.90:
            rho_com_r = rho / CH_COM_RHO_HALF
            wl = (2.0 * o_cm[1]) / (1.0 + rho_com_r * rho_com_r)
            df = wrap_rad(o_cm[0] - o_ch[0])
            if o_ch[1] >= 0.5 * MIN_EDGE_INFO_BG:
                if abs(wrap_deg(df * RAD_TO_DEG)) <= 12.0: ed, ei = wrap_rad(o_ch[0] + (wl / max(o_ch[1] + wl, 1e-12)) * df), o_ch[1] + wl
            elif o_cm[2] >= 0.94 and o_cm[1] >= 25.0 and rho < CH_COM_SOLO_MAX_RHO: ed, ei, er = o_cm[0], wl, o_cm[2]
        if ei < 0.5 * MIN_EDGE_INFO_BG or er < 0.72:
            grid_obs[oo + GOBS_DCH], grid_obs[oo + GOBS_INFCH], grid_obs[oo + GOBS_RCH] = ed, 0.0, er
        else:
            if nv <= 0:
                ich_equiv = 0.0
            else:
                ssin2 = 0.0
                for j in range(j0, j1):
                    if is_v[j] != 0:
                        sg = math.sin(wrap_rad(np.float64(trk_b[COM_GAZE_OFF + j]) - ed))
                        ssin2 += sg * sg
                sin2_gaze = ssin2 * inv_nv
                r_ratio = rho / CH_RHO_REF
                sig_rot_deg = CH_SIG_ROT_REF_DEG * (r_ratio * r_ratio * r_ratio)
                eta = (CH_TRANS_ETA_V_MS * (1.0 + CH_GAZE_COUPLE_GAIN * sin2_gaze)) / v_den
                sig_trans_deg = CH_SIG_TRANS_REF_DEG * (eta * eta)
                sig_sys_sq = sig_rot_deg * sig_rot_deg + sig_trans_deg * sig_trans_deg
                rf = max(0.15, (min(0.999, er) - 0.50) / 0.50)
                ich_equiv = 1.0 / (1.0 / max(ei, 1e-6) + (rf * rf * sig_sys_sq) / 871.2)
            grid_obs[oo + GOBS_DCH], grid_obs[oo + GOBS_INFCH], grid_obs[oo + GOBS_RCH] = ed, ich_equiv, er
@njit(nogil=True, cache=True)
def _is_edge_active(e, m6, hl, hr): return (not m6) if (e == 0 or e == 1) else (hl if e == 6 else (hr if e == 7 else True))
@njit(nogil=True, cache=True)
def _solve_spatial_fg_seg(grid_obs, grid_locw, grid_v64, grid_b, m_off, m_len, cal_l, cal_r, m6, hl, hr):
    inv_dc, inv_ch, we, th, bb, a9, l9, rhs, sol = 1.0 / (7.0 * DEG_TO_RAD), 1.0 / (10.0 * DEG_TO_RAD), np.empty(9), np.empty(9), np.empty(9), np.empty(81), np.empty(81), np.empty(9), np.empty(9)
    for lm in range(m_len):
        gm = m_off + lm; oo, wo, vo, bo = gm * GRID_OBS_STRIDE, gm * GRID_LOCW_STRIDE, gm * GRID_VEC64_STRIDE, gm * GRID_BYTE_STRIDE
        grid_locw[wo : wo + 10] = 0.0; grid_v64[vo + GV_THLOC : vo + GV_THLOC + 9] = 0.0; grid_b[bo + GB_OBSLOC : bo + GB_OBSLOC + 9] = 0
        ich, rch, dch = grid_obs[oo + GOBS_INFCH], grid_obs[oo + GOBS_RCH], grid_obs[oo + GOBS_DCH]
        if grid_b[bo + GB_WIN_ACT] == 0 or ich <= 0.0 or rch < 0.72: continue
        wch = 1.0 / ((((1.5 * DEG_TO_RAD) ** 2 + (180.0 / max(ich, 1e-4)) * (2.2 * DEG_TO_RAD) ** 2) / (max(0.15, (min(0.999, rch) - 0.50) / 0.50) ** 2)) * OVERLAP_DIV)
        for e in range(9):
            ie, re = grid_obs[oo + GOBS_INFE + e], grid_obs[oo + GOBS_RE + e]
            we[e] = (1.0 / ((((1.2 * DEG_TO_RAD) ** 2 + (300.0 / max(ie, 1.0)) * (2.0 * DEG_TO_RAD) ** 2) / (max(0.10, (min(0.999, re) - 0.50) / 0.50) ** 2)) * OVERLAP_DIV)) if (_is_edge_active(e, m6, hl, hr) and not (e == 6 and not cal_l) and not (e == 7 and not cal_r) and ie >= MIN_EDGE_INFO_BG and re >= 0.70) else 0.0
        th[:] = 0.0; bb[:] = 0.0; vis, okm = 0, 4; th[2], bb[2] = dch, ich
        for _ in range(9):
            ub, vb = -1, 0.0
            for k in range(9):
                if (vis & (1 << k)) == 0 and bb[k] > vb: vb, ub = bb[k], k
            if ub < 0: break
            vis |= 1 << ub
            for e in range(9):
                if we[e] <= 0.0: continue
                p, c, cand, dn = EDGE_PARENT[e], EDGE_CHILD[e], min(vb, grid_obs[oo + GOBS_INFE + e]), grid_obs[oo + GOBS_DNET + e]
                if ub == p and (vis & (1 << c)) == 0 and cand > bb[c]: bb[c], th[c] = cand, wrap_rad(th[p] + dn); okm |= 1 << c
                elif ub == c and (vis & (1 << p)) == 0 and cand > bb[p]: bb[p], th[p] = cand, wrap_rad(th[c] - dn); okm |= 1 << p
        for _ in range(8):
            a9[:] = 0.0; rhs[:] = 0.0
            for k in range(9): a9[k * 10] = (1.0 if (okm & (1 << k)) == 0 else 0.0) + 1e-9
            rc = wrap_rad(th[2] - dch); wc = wch / (1.0 + (rc * inv_ch) ** 2); a9[20] += wc; rhs[2] -= wc * rc
            for e in range(9):
                w0, p, c = we[e], EDGE_PARENT[e], EDGE_CHILD[e]
                if w0 > 0.0 and (okm & (1 << p)) != 0 and (okm & (1 << c)) != 0:
                    res = wrap_rad(th[c] - th[p] - grid_obs[oo + GOBS_DNET + e]); rw = w0 / (1.0 + (res * inv_dc) ** 2)
                    a9[c * 10] += rw; a9[p * 10] += rw; a9[p * 9 + c] -= rw; a9[c * 9 + p] -= rw; rhs[c] -= rw * res; rhs[p] += rw * res
            if not solve_spd_cholesky(9, a9, rhs, sol, l9, 1e-12): break
            mxd = 0.0
            for k in range(9):
                if (okm & (1 << k)) != 0: dx = min(0.35, max(-0.35, sol[k])); th[k] = wrap_rad(th[k] + dx); mxd = max(mxd, abs(dx))
            if mxd < 1e-6: break
        for k in range(9): grid_v64[vo + GV_THLOC + k], grid_b[bo + GB_OBSLOC + k] = th[k], 1 if ((okm & (1 << k)) != 0 and ich >= CH_OBS_MIN_EQUIV) else 0
        grid_locw[wo] = wch / (1.0 + (wrap_rad(th[2] - dch) * inv_ch) ** 2)
        for e in range(9):
            w0, p, c = we[e], EDGE_PARENT[e], EDGE_CHILD[e]
            if w0 > 0.0 and (okm & (1 << p)) != 0 and (okm & (1 << c)) != 0: grid_locw[wo + 1 + e] = w0 / (1.0 + (wrap_rad(th[c] - th[p] - grid_obs[oo + GOBS_DNET + e]) * inv_dc) ** 2)
@njit(nogil=True, cache=True)
def _classify_posture_njit(ring_t, ring_q3, ring_hp, seg_flags, seg_up, seg_s, seg_e, seg_dtm, n_segs, start_seq, stand_fb, filt_fwd, filt_t, filt_x, sbuf):
    tau4, dm = 1.0 / (_TWO_PI * 4.0), np.empty(1, np.int16)
    for s in range(n_segs):
        so, ns = seg_s[s], seg_e[s] - seg_s[s]
        if ns < 4: continue
        sq0, dtm = start_seq + so, seg_dtm[s]
        for k in range(7):
            for i in range(ns): o = ((sq0 + i) & RING_MASK) * 27 + k * 3; qx, qz = np.float64(ring_q3[o]), np.float64(ring_q3[o + 2]); filt_fwd[i] = 1.0 - 2.0 * (qx * qx + qz * qz)
            _zp_filtfilt_1ch(ring_t, sq0, ns, dtm, tau4, Z_BUTTER, GAP_RESET_S, filt_fwd, filt_t, filt_x, dm, 0, False, 8)
            for i in range(ns): seg_up[(so + i) * 7 + k] = min(32767, max(-32767, int(math.floor(min(1.0, max(-1.0, filt_fwd[i])) * 32767.0 + 0.5))))
        st, nul = max(1, (ns + SORT_BUF_CAP - 1) // SORT_BUF_CAP), 0
        for i in range(0, ns, st):
            if nul >= SORT_BUF_CAP: break
            ub = (so + i) * 7
            if seg_up[ub + 2] * INV_I16 > 0.72 and seg_up[ub + 3] * INV_I16 > 0.70 and seg_up[ub + 4] * INV_I16 > 0.70 and seg_up[ub + 5] * INV_I16 > 0.70 and seg_up[ub + 6] * INV_I16 > 0.70: sbuf[nul] = np.float64(ring_hp[((sq0 + i) & RING_MASK) * 3 + 1]); nul += 1
        if nul >= 10: sbuf[:nul] = np.sort(sbuf[:nul]); pos = 0.80 * (nul - 1); lo = int(pos); f = pos - lo; sy = max(0.80, sbuf[lo] * (1.0 - f) + sbuf[min(nul - 1, lo + 1)] * f)
        else: sy = max(0.85, stand_fb)
        inv_sy = 1.0 / max(sy, 0.80)
        for i in range(ns):
            ub = (so + i) * 7; hpY, waY, chY, tlY, trY, slY, srY = seg_up[ub] * INV_I16, seg_up[ub + 1] * INV_I16, seg_up[ub + 2] * INV_I16, seg_up[ub + 3] * INV_I16, seg_up[ub + 4] * INV_I16, seg_up[ub + 5] * INV_I16, seg_up[ub + 6] * INV_I16
            phy = np.float64(ring_hp[((sq0 + i) & RING_MASK) * 3 + 1]); hr, dr = phy * inv_sy, sy - phy
            lie = (chY < 0.45 and hr < 0.70) or (dr >= 0.85 and hpY < 0.45 and (tlY < 0.50 or trY < 0.50 or max(slY, srY) < 0.55 or chY < 0.88))
            kn = (not lie) and slY < 0.35 and srY < 0.35 and (tlY > 0.50 or trY > 0.50); sit = (not lie) and (not kn) and tlY < 0.40 and trY < 0.40 and hr < 0.88
            fl = seg_flags[so + i] | (SFLAG_LIE if lie else 0) | (SFLAG_KNEEL if kn else 0) | (SFLAG_SIT if sit else 0)
            seg_flags[so + i] = fl | (SFLAG_UPRIGHT_ACT if ((not lie) and (not kn) and (not sit) and chY > 0.60 and waY > 0.60 and hr > 0.75 and (fl & SFLAG_ALL_VALID) != 0) else 0)
@njit(nogil=True, cache=True)
def _fill_rst_prior_diag(mat81, is_rst):
    mat81[:81] = 0.0
    for k in range(9): sr = (WIDE_RESET_PRIOR_SIGMA_DEG[k] if is_rst else 120.0) * DEG_TO_RAD; mat81[k * 10] = 1.0 / (sr * sr)
@njit(nogil=True, cache=True)
def _chain_fb_njit(grid_tg, grid_locw, grid_lf, grid_v64, grid_d32, grid_b, seg_val, seg_go, seg_gl, seg_t0, seg_rc, seg_rt, seg_at, c_dhw, c_qrob, c_mpre, c_lpre, c_mpst, c_lpst, sh, st, use_rp, w_sm, save_diag, bwd_only, cap_exit, t_next, use_ws, yp_v, yp_rc, yp_mu, yp_l, yp_t, cand_state, cand_mu, cand_l, mode6t):
    is_ch, rh = (st - sh) >= 2, seg_rt[sh]; fr = seg_at[sh] and (rh == 1 or rh == 2 or rh == 3); uh = use_rp and use_ws and sh == 0 and yp_v and yp_rc == seg_rc[sh] and (not fr)
    cmu, cl, tl, ll, q9, z9, v9 = np.zeros(9), np.zeros(81), np.empty(81), np.empty(81), np.empty(9), np.zeros(9), np.empty(9)
    if not bwd_only:
        for s in range(sh, st):
            if not seg_val[s]: continue
            mo, ml = seg_go[s], seg_gl[s]
            if s == sh:
                if uh: cmu[:], cl[:] = yp_mu[:9], yp_l[:81]; q9[:] = Q_DEAD_VAR * max(0.25, seg_t0[sh] + 0.25 - yp_t); _woodbury_predict_9x9(cl, q9, tl); cl[:] = tl
                else:
                    cmu[:] = 0.0
                    if use_rp: _fill_rst_prior_diag(cl, fr)
                    else: cl[:] = 0.0
            else:
                do, po = s * 9, (s - 1) * 9
                for k in range(9): cmu[k], q9[k] = wrap_rad(c_mpre[po + k] - c_dhw[do + k]), c_qrob[do + k]
                _woodbury_predict_9x9(c_lpre[(s - 1) * 81 : s * 81], q9, cl)
                if use_rp: _fill_rst_prior_diag(ll, True); _assimilate_info_9x9(cmu, cl, z9, 0, ll)
            for lm in range(ml):
                gm = mo + lm
                if lm > 0: q9[:] = grid_v64[(gm - 1) * GRID_VEC64_STRIDE + GV_QDIAG : (gm - 1) * GRID_VEC64_STRIDE + GV_QDIAG + 9]; _woodbury_predict_9x9(cl, q9, tl); cl[:] = tl
                if save_diag:
                    _marginal_rel_var_9x9(cl, 0, mode6t, v9); do = gm * GRID_DIAG32_STRIDE
                    for k in range(9): grid_d32[do + GD_MUFP + k], grid_d32[do + GD_PFD + k], grid_d32[do + GD_LFPD + k] = np.float32(cmu[k]), np.float32(v9[k]), np.float32(cl[k * 10])
                if grid_b[gm * GRID_BYTE_STRIDE + GB_WIN_ACT] != 0: _reconstruct_loc_prec(grid_locw, gm, ll); _assimilate_info_9x9(cmu, cl, grid_v64, gm * GRID_VEC64_STRIDE + GV_THLOC, ll)
                if w_sm: grid_v64[gm * GRID_VEC64_STRIDE + GV_MUF : gm * GRID_VEC64_STRIDE + GV_MUF + 9] = cmu; _sym9_io(cl, grid_lf, gm * GRID_LF_STRIDE, True)
            if is_ch: c_mpre[s * 9 : (s + 1) * 9], c_lpre[s * 81 : (s + 1) * 81] = cmu, cl
    if cap_exit:
        if is_ch and cand_state[0] > 0.5 and sh <= int(cand_state[2]) < st: cand_state[0], cand_state[3] = 0.0, -1e9
        for s in range(sh, st):
            if not seg_val[s]: continue
            mo, ml, t0, rc = seg_go[s], seg_gl[s], seg_t0[s], seg_rc[s]
            for lm in range(ml):
                gm = mo + lm; ts = t0 + grid_tg[gm]
                if ts < t_next and (cand_state[0] < 0.5 or ts >= cand_state[3]): cand_mu[:9] = grid_v64[gm * GRID_VEC64_STRIDE + GV_MUF : gm * GRID_VEC64_STRIDE + GV_MUF + 9]; _sym9_io(cand_l, grid_lf, gm * GRID_LF_STRIDE, False); cand_state[0], cand_state[1], cand_state[2], cand_state[3] = 1.0, np.float64(rc), np.float64(s), ts
    lfg, sum_l, lf_c, sol, ws_sig = np.empty(81), np.empty(81), np.empty(81), np.empty(9), (bwd_only or (not save_diag))
    for s in range(st - 1, sh - 1, -1):
        if not seg_val[s]: continue
        mo, ml = seg_go[s], seg_gl[s]
        if s == st - 1: cmu[:] = 0.0; cl[:] = 0.0
        else:
            cmu[:], cl[:] = c_mpst[(s + 1) * 9 : (s + 2) * 9], c_lpst[(s + 1) * 81 : (s + 2) * 81]
            if use_rp: _fill_rst_prior_diag(ll, True); _assimilate_info_9x9(cmu, cl, z9, 0, ll)
            do = (s + 1) * 9
            for k in range(9): cmu[k], q9[k] = wrap_rad(cmu[k] + c_dhw[do + k]), c_qrob[do + k]
            _woodbury_predict_9x9(cl, q9, tl); cl[:] = tl
        for lm in range(ml - 1, -1, -1):
            gm = mo + lm
            if lm < ml - 1: q9[:] = grid_v64[gm * GRID_VEC64_STRIDE + GV_QDIAG : gm * GRID_VEC64_STRIDE + GV_QDIAG + 9]; _woodbury_predict_9x9(cl, q9, tl); cl[:] = tl
            if save_diag and not bwd_only:
                _marginal_rel_var_9x9(cl, 0, mode6t, v9); do = gm * GRID_DIAG32_STRIDE
                for k in range(9): grid_d32[do + GD_MUBP + k], grid_d32[do + GD_PBD + k], grid_d32[do + GD_LBPD + k] = np.float32(cmu[k]), np.float32(v9[k]), np.float32(cl[k * 10])
            if w_sm:
                _sym9_io(lfg, grid_lf, gm * GRID_LF_STRIDE, False); _info_fuse_9x9(grid_v64, gm * GRID_VEC64_STRIDE + GV_MUF, lfg, cmu, 0, cl, 1e-4, grid_v64, gm * GRID_VEC64_STRIDE + GV_THSM, sum_l, True)
                if ws_sig:
                    _sym9_io(sum_l, grid_lf, gm * GRID_LF_STRIDE, True); smat = sum_l.copy()
                    for k in range(9): smat[k * 10] += 1.0 / ((90.0 * DEG_TO_RAD) ** 2)
                    if solve_spd_cholesky(9, smat, z9, sol, lf_c, 1e-12):
                        invert_spd_diag_from_cholesky(9, lf_c, v9, q9); do = gm * GRID_DIAG32_STRIDE + GD_SIGSM
                        for k in range(9): grid_d32[do + k] = np.float32(math.sqrt(max(0.0, v9[k])) * RAD_TO_DEG)
            if grid_b[gm * GRID_BYTE_STRIDE + GB_WIN_ACT] != 0: _reconstruct_loc_prec(grid_locw, gm, ll); _assimilate_info_9x9(cmu, cl, grid_v64, gm * GRID_VEC64_STRIDE + GV_THLOC, ll)
        if is_ch: c_mpst[s * 9 : (s + 1) * 9], c_lpst[s * 81 : (s + 1) * 81] = cmu, cl
@njit(nogil=True, cache=True)
def _lr_window_meds(grid_tg, grid_b, th_d, sig_k, m_off, m_len, k, p_ref, tc, d_lo, d_hi, sig_max, sb1, sb2):
    np1 = np2 = 0
    for j in range(m_len):
        bo = (m_off + j) * GRID_BYTE_STRIDE + GB_OBSLOC
        if grid_b[bo + k] == 0 or (p_ref >= 0 and grid_b[bo + p_ref] == 0) or (sig_max > 0.0 and sig_k[j] > sig_max): continue
        d2 = grid_tg[m_off + j] - tc
        if -d_hi <= d2 <= -d_lo and np1 < SORT_BUF_CAP: sb1[np1] = th_d[j]; np1 += 1
        elif d_lo <= d2 <= d_hi and np2 < HUBER_CAP: sb2[np2] = th_d[j]; np2 += 1
    return np1, np2
@njit(nogil=True, cache=True)
def _add_q_window(grid_v64, m_off, m_len, k, ctr, rad, deg_val):
    j0, j1 = max(0, ctr - rad), min(max(0, m_len - 2), ctr + rad)
    if j1 >= j0:
        aq = ((deg_val * DEG_TO_RAD) ** 2) / (j1 - j0 + 1)
        for j in range(j0, j1 + 1): grid_v64[(m_off + j) * GRID_VEC64_STRIDE + GV_QDIAG + k] += aq
@njit(nogil=True, cache=True)
def _detect_slips_bumps_njit(grid_tg, grid_locw, grid_v64, grid_d32, grid_b, seg_slip, m_off, m_len, cal_l, cal_r, mode6t):
    if m_len < 6: return 0
    k_sep, sep, w_rad, w_bmp = max(1, int(math.floor(WIN_HALF_S / GRID_STEP_S + 0.5))), max(1, int(math.floor(12.0 / GRID_STEP_S + 0.5))), max(1, int(math.floor(2.5 / GRID_STEP_S + 0.5))), max(1, int(math.floor(4.0 / GRID_STEP_S + 0.5)))
    n_sl = n_bm = 0; c_idx, used, df_a, sc_a, th_d, th_rel_d, raw_d, sig_k, sb1, sb2, core_buf = np.empty(m_len, np.int32), np.empty(m_len, np.uint8), np.empty(m_len), np.empty(m_len), np.empty(m_len), np.empty(m_len), np.empty(m_len), np.empty(m_len), np.empty(SORT_BUF_CAP), np.empty(HUBER_CAP), np.empty(9)
    for k in range(9):
        if (mode6t and k == 1) or (k == 7 and not cal_l) or (k == 8 and not cal_r): continue
        p = _slip_ref_node(k, mode6t)
        nc = 0
        for lm in range(m_len):
            gm, ml, mr = m_off + lm, m_off + max(0, lm - k_sep), m_off + min(m_len - 1, lm + k_sep)
            d_l, d_r = ml * GRID_DIAG32_STRIDE, mr * GRID_DIAG32_STRIDE
            vo = gm * GRID_VEC64_STRIDE + GV_THLOC
            rv = grid_v64[vo + k] * RAD_TO_DEG
            raw_d[lm], th_d[lm], used[lm] = rv, wrap_deg(rv), 0
            th_rel_d[lm] = wrap_deg((grid_v64[vo + k] - grid_v64[vo + p]) * RAD_TO_DEG)
            if (np.float64(grid_d32[d_l + GD_LFPD + k]) > 35.0
                and np.float64(grid_d32[d_r + GD_LBPD + k]) > 35.0
                and np.float64(grid_d32[d_l + GD_LFPD + p]) > 35.0
                and np.float64(grid_d32[d_r + GD_LBPD + p]) > 35.0):
                dt_span = max(0.0, grid_tg[mr] - grid_tg[ml])
                da_k = wrap_deg((np.float64(grid_d32[d_r + GD_MUBP + k]) - np.float64(grid_d32[d_l + GD_MUFP + k])) * RAD_TO_DEG)
                da_p = wrap_deg((np.float64(grid_d32[d_r + GD_MUBP + p]) - np.float64(grid_d32[d_l + GD_MUFP + p])) * RAD_TO_DEG)
                diff_rel = wrap_deg(da_k - da_p)
                sig_rel = math.sqrt(max(0.0, np.float64(grid_d32[d_l + GD_PFD + k]) + np.float64(grid_d32[d_r + GD_PBD + k]) + 2.0 * Q_ACT_VAR * dt_span)) * RAD_TO_DEG
                ad = abs(diff_rel)
                z_rel = ad / max(2.0, sig_rel)
                if z_rel >= 2.15 and ad >= 4.5:
                    n_core = 0
                    for j in range(7):
                        if mode6t and j == 1: continue
                        if np.float64(grid_d32[d_l + GD_LFPD + j]) > 35.0 and np.float64(grid_d32[d_r + GD_LBPD + j]) > 35.0:
                            da_j = wrap_deg((np.float64(grid_d32[d_r + GD_MUBP + j]) - np.float64(grid_d32[d_l + GD_MUFP + j])) * RAD_TO_DEG)
                            core_buf[n_core] = wrap_deg(da_j - da_p)
                            n_core += 1
                    if n_core >= 3:
                        d_med_rel_p = _median_inplace_njit(core_buf, n_core)
                        db_p = wrap_deg(-d_med_rel_p)
                        db_k = wrap_deg(diff_rel - d_med_rel_p)
                    else:
                        db_p = da_p
                        db_k = da_k
                    if db_k * diff_rel > 0.0 and abs(db_k) >= abs(db_p):
                        df_a[lm], sc_a[lm] = diff_rel, ad * z_rel
                        c_idx[nc] = lm; nc += 1
        for _ in range(nc):
            bp, bsc, bdf = -1, -1.0, 0.0
            for ci in range(nc):
                lm = c_idx[ci]
                if used[lm] == 0 and sc_a[lm] > bsc: bsc, bp, bdf = sc_a[lm], lm, df_a[lm]
            if bp < 0: break
            used[max(0, bp - sep) : min(m_len, bp + sep + 1)] = 1; np1, np2 = _lr_window_meds(grid_tg, grid_b, th_rel_d, sig_k, m_off, m_len, k, p, grid_tg[m_off + bp], 3.0, 14.0, 0.0, sb1, sb2)
            if np1 >= 3 and np2 >= 3 and abs(wrap_deg(_median_inplace_njit(sb2, np2) - _median_inplace_njit(sb1, np1))) < 3.5: continue
            seg_slip[k] = True; n_sl += 1; _add_q_window(grid_v64, m_off, m_len, k, bp, w_rad, max(abs(bdf), 8.0))
        for lm in range(m_len):
            wo = (m_off + lm) * GRID_LOCW_STRIDE; lkk = grid_locw[wo] if k == 2 else 0.0
            for e in range(9): lkk += grid_locw[wo + 1 + e] if (EDGE_PARENT[e] == k or EDGE_CHILD[e] == k) else 0.0
            sig_k[lm] = ((1.0 / math.sqrt(lkk)) * RAD_TO_DEG) if lkk > 1e-6 else 99.0
        last_bt = -1e9
        for lm in range(m_len):
            tc = grid_tg[m_off + lm]
            if grid_b[(m_off + lm) * GRID_BYTE_STRIDE + GB_OBSLOC + k] == 0 or sig_k[lm] > 4.5 or tc - last_bt <= 8.0: continue
            np1, np2 = _lr_window_meds(grid_tg, grid_b, th_d, sig_k, m_off, m_len, k, -1, tc, 6.5, 22.0, 5.5, sb1, sb2)
            if np1 < 5 or np2 < 5: continue
            vp, vs = _median_inplace_njit(sb1, np1), _median_inplace_njit(sb2, np2); bm = 0.5 * (vp + vs); exc = wrap_deg(th_d[lm] - bm)
            if abs(wrap_deg(vs - vp)) >= 3.0 or abs(exc) < 5.5: continue
            nnb = 0
            for j in range(m_len):
                if grid_b[(m_off + j) * GRID_BYTE_STRIDE + GB_OBSLOC + k] != 0 and sig_k[j] <= 5.0 and abs(grid_tg[m_off + j] - tc) <= 2.5 and nnb < SORT_BUF_CAP: sb1[nnb] = wrap_deg(raw_d[j] - bm); nnb += 1
            if nnb >= 7:
                nbm = _median_inplace_njit(sb1, nnb)
                if (nbm >= 0.0) == (exc >= 0.0) and abs(nbm) >= 5.0: last_bt = tc; n_bm += 1; _add_q_window(grid_v64, m_off, m_len, k, lm, w_bmp, max(abs(exc), 6.0))
    return (n_sl << 16) | (n_bm & 0xFFFF)
@njit(nogil=True, cache=True)
def _recompute_obs_state_njit(grid_tg, grid_d32, grid_b, m_off, m_len):
    if m_len <= 0: return
    for k in range(9):
        any_o = False
        for lm in range(m_len):
            if grid_b[(m_off + lm) * GRID_BYTE_STRIDE + GB_OBSLOC + k] != 0: any_o = True; break
        for lm in range(m_len):
            gm = m_off + lm; bo = gm * GRID_BYTE_STRIDE
            if not any_o: grid_b[bo + GB_OBSST + k] = OBS_UNOBSERVABLE; continue
            if grid_b[bo + GB_OBSLOC + k] != 0: grid_b[bo + GB_OBSST + k] = OBS_OBSERVED; continue
            tc, dmin, do = grid_tg[gm], 1e9, gm * GRID_DIAG32_STRIDE
            for j in range(m_len):
                if grid_b[(m_off + j) * GRID_BYTE_STRIDE + GB_OBSLOC + k] != 0: dmin = min(dmin, abs(grid_tg[m_off + j] - tc))
            grid_b[bo + GB_OBSST + k] = OBS_BRIDGED if (dmin <= 10.0 and grid_d32[do + GD_SIGSM + k] <= np.float32(6.0) and grid_d32[do + GD_SIT_F] < np.float32(0.45) and grid_d32[do + GD_LIE_F] < np.float32(0.25) and grid_d32[do + GD_KNEEL_F] < np.float32(0.45)) else OBS_UNOBSERVABLE
@njit(nogil=True, cache=True)
def _smooth_yaw_chain_njit(grid_tg, grid_locw, grid_lf, grid_v64, grid_d32, grid_b, seg_val, seg_go, seg_gl, seg_t0, seg_rc, seg_rt, seg_at, c_dhw, c_ld, c_qrob, c_mpre, c_lpre, c_mpst, c_lpst, sh, st, last_valid_seg, t_next, use_ws, yp_v, yp_rc, yp_mu, yp_l, yp_t, cand_state, cand_mu, cand_l):
    sv, lpo, vp, vs = YAW_CONT_SLIP_RAD * YAW_CONT_SLIP_RAD, math.log(YAW_CONT_P_SLIP / (1.0 - YAW_CONT_P_SLIP)), np.empty(9), np.empty(9); c_qrob[(sh + 1) * 9 : st * 9] = sv
    for _ in range(2):
        _chain_fb_njit(grid_tg, grid_locw, grid_lf, grid_v64, grid_d32, grid_b, seg_val, seg_go, seg_gl, seg_t0, seg_rc, seg_rt, seg_at, c_dhw, c_qrob, c_mpre, c_lpre, c_mpst, c_lpst, sh, st, False, False, False, False, False, t_next, use_ws, yp_v, yp_rc, yp_mu, yp_l, yp_t, cand_state, cand_mu, cand_l, False)
        for s in range(sh + 1, st):
            if (not seg_val[s - 1]) or (not seg_val[s]): continue
            mpe, mcs = seg_go[s - 1] + seg_gl[s - 1] - 1, seg_go[s]
            raw_dtg = (seg_t0[s] + grid_tg[mcs]) - (seg_t0[s - 1] + grid_tg[mpe])
            dtg = min(max(raw_dtg, 0.0), 300.0) if math.isfinite(raw_dtg) else 0.0
            qin = YAW_CONT_SIGMA_RAD * YAW_CONT_SIGMA_RAD + (Q_ACT_VAR if ((grid_b[mpe * GRID_BYTE_STRIDE + GB_WIN_ACT] != 0) or (grid_b[mcs * GRID_BYTE_STRIDE + GB_WIN_ACT] != 0)) else Q_DEAD_VAR) * dtg
            max_qv = max(qin, sv)
            is_live_latest = (s == last_valid_seg)
            _marginal_var_9x9(c_lpre, (s - 1) * 81, vp); _marginal_var_9x9(c_lpst, s * 81, vs)
            for k in range(9):
                if c_ld[s * 9 + k] >= 5.0: c_qrob[s * 9 + k] = sv; continue
                vpk = vp[k]; vsk = vs[k]
                if (not math.isfinite(vpk)) or (not math.isfinite(vsk)): c_qrob[s * 9 + k] = sv; continue
                i_pre = max(0.0, (1.0 / max(vpk, 1e-12)) - 1e-4)
                i_post = max(0.0, (1.0 / max(vsk, 1e-12)) - 1e-4)
                if not is_live_latest:
                    if i_pre < 10.0 or i_post < 10.0: c_qrob[s * 9 + k] = qin; continue
                elif i_post <= 1e-6:
                    c_qrob[s * 9 + k] = sv; continue
                ek = wrap_rad(wrap_rad(c_mpre[(s - 1) * 9 + k] - c_dhw[s * 9 + k]) - c_mpst[s * 9 + k])
                if not math.isfinite(ek): c_qrob[s * 9 + k] = sv; continue
                vc = vpk + vsk + qin; wc = 1.0 / (1.0 + (ek / YAW_CONT_CAUCHY_RAD) ** 2)
                raw_lo = lpo + 0.5 * math.log(vc / (vc + sv)) + 0.5 * ek * ek * (1.0 / vc - 1.0 / (vc + sv))
                lo_c = min(max(raw_lo, -50.0), 50.0) if math.isfinite(raw_lo) else 50.0
                pin = 1.0 / (1.0 + math.exp(lo_c))
                q_raw = 1.0 / max(pin * ((wc * wc if abs(ek) / math.sqrt(max(vc, 1e-12)) > 2.2 else wc) / qin) + (1.0 - pin) * (1.0 / sv), 1.0 / sv)
                if not math.isfinite(q_raw): c_qrob[s * 9 + k] = sv; continue
                if is_live_latest:
                    alpha = i_post / (i_post + YAW_CONT_CONF_INFO_RAD2)
                    one_m = 1.0 - alpha
                    q_eff = (vpk * (alpha * q_raw + one_m * sv) + q_raw * sv) / max(1e-12, vpk + alpha * sv + one_m * q_raw)
                    c_qrob[s * 9 + k] = min(max_qv, max(qin, q_eff)) if math.isfinite(q_eff) else sv
                else:
                    c_qrob[s * 9 + k] = min(max_qv, max(qin, q_raw))
    _chain_fb_njit(grid_tg, grid_locw, grid_lf, grid_v64, grid_d32, grid_b, seg_val, seg_go, seg_gl, seg_t0, seg_rc, seg_rt, seg_at, c_dhw, c_qrob, c_mpre, c_lpre, c_mpst, c_lpst, sh, st, True, True, False, False, use_ws, t_next, use_ws, yp_v, yp_rc, yp_mu, yp_l, yp_t, cand_state, cand_mu, cand_l, False)
    for s in range(sh, st):
        if seg_val[s]: _recompute_obs_state_njit(grid_tg, grid_d32, grid_b, seg_go[s], seg_gl[s])
@njit(nogil=True, cache=True)
def _dist3(ax, ay, az, bx, by, bz): dx, dy, dz = ax - bx, ay - by, az - bz; return math.sqrt(dx * dx + dy * dy + dz * dz)
@njit(nogil=True, cache=True)
def _arm_sh_pos(hahf, tb, j3, sws, sd): return np.float64(hahf[j3]) + sws * np.float64(tb[j3]) - sd * np.float64(tb[ARM_CH_COL1_OFF + j3]), np.float64(hahf[j3 + 1]) + sws * np.float64(tb[j3 + 1]) - sd * np.float64(tb[ARM_CH_COL1_OFF + j3 + 1]), np.float64(hahf[j3 + 2]) + sws * np.float64(tb[j3 + 2]) - sd * np.float64(tb[ARM_CH_COL1_OFF + j3 + 2])
@njit(nogil=True, cache=True)
def _arm_du_fill(ta, idx, n, cs, sn, l_ua, du):
    t2u, nk = 2.0 * l_ua, cs.size
    for i in range(n):
        bo = idx[i] * ARM_PACK_STRIDE; av, bv, cv = np.float64(ta[bo + 1]), np.float64(ta[bo + 2]), np.float64(ta[bo + 3])
        for k in range(nk): du[i, k] = math.sqrt(max(1e-12, cv - t2u * (av * cs[k] + bv * sn[k])))
@njit(nogil=True, cache=True)
def _arm_sub_ok(ta, q0, q1, d_lo, d_hi, chk_r, deff, tgt_n, ok_q, sub):
    np_cnt = ns = 0
    for q in range(q0, q1):
        bo = q * ARM_PACK_STRIDE; dm_, dx_ = np.float64(ta[bo + 10]), np.float64(ta[bo + 11])
        if np.float64(ta[bo + 4]) >= ARM_HMM_TILT_MIN_DEG and d_lo <= np.float64(ta[bo + 5]) <= d_hi and (dx_ - dm_) >= ARM_HMM_D_SPAN_MIN_M and ((not chk_r) or (dm_ <= deff + ARM_HMM_D_REACH_MARGIN_M and dx_ >= deff - ARM_HMM_D_REACH_MARGIN_M)): ok_q[np_cnt] = q; np_cnt += 1
    st = max(1, np_cnt // tgt_n)
    for i in range(0, np_cnt, st):
        if ns < HUBER_CAP: sub[ns] = ok_q[i]; ns += 1
    return np_cnt, ns
@njit(nogil=True, cache=True)
def _arm_norm_log(buf, off, k_n):
    mx = -1e300
    for i in range(k_n):
        v = buf[off + i]
        if not math.isfinite(v): buf[off : off + k_n] = -math.log(np.float64(k_n)); return
        if v > mx: mx = v
    mx, s = max(mx, -1e30), 0.0
    for i in range(k_n): s += math.exp(buf[off + i] - mx)
    buf[off : off + k_n] -= mx + math.log(max(s, 1e-300))
@njit(nogil=True, cache=True)
def _arm_build_k7(sig_rad, out7):
    inv2, s = 0.5 / (max(sig_rad, 0.25 * _ARM_HMM_DPHI) ** 2), 0.0
    for i in range(7): x = (i - 3) * _ARM_HMM_DPHI; w = math.exp(-x * x * inv2); out7[i] = w; s += w
    out7[:7] *= 1.0 / max(s, 1e-300)
@njit(nogil=True, cache=True)
def _arm_build_wg(shift, sig, p_slip, slip_sig, out, oo):
    gs = np.empty(ARM_HMM_K)
    for pi in range(2 if p_slip > 0.0 else 1):
        i2, sg = 0.5 / ((max(sig, 0.25 * _ARM_HMM_DPHI) if pi == 0 else max(slip_sig, _ARM_HMM_DPHI)) ** 2), 0.0
        for k in range(ARM_HMM_K):
            d1 = wrap_rad(k * _ARM_HMM_DPHI - shift); g = math.exp(-d1 * d1 * i2) + math.exp(-(d1 + _TWO_PI) ** 2 * i2) + math.exp(-(d1 - _TWO_PI) ** 2 * i2); sg += g
            if pi == 0: out[oo + k] = g
            else: gs[k] = g
        iv = 1.0 / max(sg, 1e-300)
        if pi == 0: out[oo : oo + ARM_HMM_K] *= iv
        else:
            sv = 0.0
            for k in range(ARM_HMM_K): v = (1.0 - p_slip) * out[oo + k] + p_slip * gs[k] * iv; out[oo + k] = v; sv += v
            out[oo : oo + ARM_HMM_K] *= 1.0 / max(sv, 1e-300)
@njit(nogil=True, cache=True)
def _arm_conv_common_impl(src, so, dst, do, k_n, is_7, k7, kern, ko):
    mx = -1e300
    for i in range(k_n):
        v = src[so + i]
        if not math.isfinite(v): dst[do : do + k_n] = -math.log(np.float64(k_n)); return
        if v > mx: mx = v
    mx, p, sp = max(mx, -1e30), np.empty(k_n), 0.0
    for i in range(k_n): v = math.exp(src[so + i] - mx); p[i] = v; sp += v
    p *= 1.0 / max(sp, 1e-300); keep, su = 1.0 - ARM_HMM_UNIF_SLIP, ARM_HMM_UNIF_SLIP / np.float64(k_n)
    for i in range(k_n):
        c = 0.0
        if is_7:
            for d in range(-3, 4): j = i - d; c += k7[d + 3] * p[j + k_n if j < 0 else (j - k_n if j >= k_n else j)]
            dst[do + i] = math.log(max(keep * c + su, 1e-300))
        else:
            for j in range(k_n): d = i - j; c += kern[ko + (d + k_n if d < 0 else d)] * p[j]
            dst[do + i] = math.log(max(c, 1e-300))
    _arm_norm_log(dst, do, k_n)
@register_jitable
def _arm_conv_common(src, so, dst, do, k_n, is_7, k7, kern, ko): _arm_conv_common_impl(src, int(so), dst, int(do), int(k_n), bool(is_7), k7, kern, int(ko))
@njit(nogil=True, cache=True)
def _arm_post_stats(lp, lo, pu, po, k_n, phi, ct, st, lh, fc):
    kmap, mxl, se, sl, cl, sls, mxf = 0, -1e30, 0.0, 0.0, 0.0, 0.0, -1e30
    for k in range(k_n):
        if lp[lo + k] > mxl: mxl, kmap = lp[lo + k], k
    for k in range(k_n): v = math.exp(lp[lo + k] - mxl); pu[po + k] = v; se += v
    sec = max(se, 1e-300); lse, invs = mxl + math.log(sec), 1.0 / sec
    for d in range(-lh, lh + 1): ki = (kmap + d) % k_n; pk = pu[po + ki] * invs; sl += pk; cl += pk * ct[ki]; sls += pk * st[ki]
    rh = math.hypot(cl, sls); th = math.atan2(sls, cl) if (sl > 0.1 and rh > 1e-12) else phi[kmap]
    sg = min(ARM_HMM_SIG_MAX_DEG, max(ARM_HMM_SIG_MIN_DEG, math.sqrt(max(0.0, -2.0 * math.log(min(1.0 - 1e-12, max(1e-12, rh / max(sl, 1e-12)))))) * RAD_TO_DEG))
    for k in range(k_n):
        if min(abs(k - kmap), k_n - abs(k - kmap)) > fc and lp[lo + k] > mxf: mxf = lp[lo + k]
    return th, sg, sl, (lp[lo + kmap] - lse) - (mxf - lse), lse
@njit(nogil=True, cache=True)
def _arm_hmm_1d_core(ll, k7_m, has_rm, rm_m, fk_m, bk_m, has_init, p_init, phi, ct, st, lp_rst, lh, fc, write_lp, out_lp, out_la, out_th, out_sg, out_sl, out_mf):
    nb, kb = ll.shape; unif, dk, d7, w1, w2, lb, lbn, pu = -math.log(np.float64(kb)), np.empty(1), np.empty(7), np.empty(kb), np.empty(kb), np.zeros(kb), np.empty(kb), np.empty(kb)
    if has_init: out_la[0] = p_init[:kb] + ll[0]
    else: out_la[0] = unif + ll[0]
    _arm_norm_log(out_la[0], 0, kb)
    for m in range(1, nb):
        if has_rm and rm_m[m - 1]: _arm_conv_common(out_la[m - 1], 0, w1, 0, kb, False, d7, fk_m[m - 1], 0); w1 += lp_rst[:kb]; _arm_norm_log(w1, 0, kb)
        else: _arm_conv_common(out_la[m - 1], 0, w1, 0, kb, True, k7_m[m - 1], dk, 0)
        out_la[m] = w1 + ll[m]; _arm_norm_log(out_la[m], 0, kb)
    for m in range(nb - 1, -1, -1):
        w1[:] = out_la[m] + lb; th, sg, sl, mf, lse = _arm_post_stats(w1, 0, pu, 0, kb, phi, ct, st, lh, fc)
        if write_lp: out_lp[m] = w1 - lse
        out_th[m], out_sg[m], out_sl[m], out_mf[m] = th, sg, sl, mf
        if m > 0:
            is_r = has_rm and rm_m[m - 1]
            if is_r: w2[:] = lb + ll[m] + lp_rst[:kb]
            else: w2[:] = lb + ll[m]
            _arm_norm_log(w2, 0, kb); _arm_conv_common(w2, 0, lbn, 0, kb, not is_r, k7_m[m - 1], bk_m[m - 1] if is_r else dk, 0); lb[:] = lbn
@njit(nogil=True, cache=True)
def _arm_hg1_excess_sq_njit(ax: float, ay: float, az: float) -> float:
    if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
        return 0.0
    a_sq = ax * ax + ay * ay + az * az
    thresh_ms2 = ARM_HMM_HG1_THRESH_G * ARM_HMM_HG1_GRAV_MS2
    if math.isfinite(a_sq):
        if a_sq <= thresh_ms2 * thresh_ms2:
            return 0.0
        a_mag = min(math.sqrt(a_sq), ARM_HMM_HG1_ACC_CAP_MS2)
    else:
        a_mag = ARM_HMM_HG1_ACC_CAP_MS2
    ex = a_mag / ARM_HMM_HG1_GRAV_MS2 - ARM_HMM_HG1_THRESH_G
    return (ex * ex) if ex > 0.0 else 0.0
@njit(nogil=True, cache=True)
def _arm_conv_wide_sym(src, so, dst, do, k_n, kern, ko, p_buf):
    mx = -1e300
    for i in range(k_n):
        v = src[so + i]
        if not math.isfinite(v): dst[do : do + k_n] = -math.log(np.float64(k_n)); return
        if v > mx: mx = v
    mx, sp = max(mx, -1e30), 0.0
    for i in range(k_n): v = math.exp(src[so + i] - mx); p_buf[i] = v; sp += v
    inv_sp = 1.0 / max(sp, 1e-300)
    for i in range(k_n): p_buf[i] *= inv_sp
    keep, su = 1.0 - ARM_HMM_UNIF_SLIP, ARM_HMM_UNIF_SLIP / np.float64(k_n)
    for i in range(k_n):
        c = 0.0
        for j in range(k_n): d = i - j; c += kern[ko + (d + k_n if d < 0 else d)] * p_buf[j]
        dst[do + i] = math.log(max(keep * c + su, 1e-300))
    _arm_norm_log(dst, do, k_n)
@njit(nogil=True, cache=True)
def _arm_hmm_1d_core_var(ll, k7_m, step_kind, fk_m, bk_m, has_init, p_init, phi, ct, st, lp_rst, lh, fc, out_la, out_th, out_sg, out_sl, out_mf):
    nb, kb = ll.shape; unif, dk, d7, w1, w2, lb, lbn, pu = -math.log(np.float64(kb)), np.empty(1), np.empty(7), np.empty(kb), np.empty(kb), np.zeros(kb), np.empty(kb), np.empty(kb)
    if has_init: out_la[0] = p_init[:kb] + ll[0]
    else: out_la[0] = unif + ll[0]
    _arm_norm_log(out_la[0], 0, kb)
    for m in range(1, nb):
        sk = int(step_kind[m - 1])
        if sk == 2: _arm_conv_common(out_la[m - 1], 0, w1, 0, kb, False, d7, fk_m[m - 1], 0); w1 += lp_rst[:kb]; _arm_norm_log(w1, 0, kb)
        elif sk == 1: _arm_conv_wide_sym(out_la[m - 1], 0, w1, 0, kb, fk_m[m - 1], 0, pu)
        else: _arm_conv_common(out_la[m - 1], 0, w1, 0, kb, True, k7_m[m - 1], dk, 0)
        out_la[m] = w1 + ll[m]; _arm_norm_log(out_la[m], 0, kb)
    for m in range(nb - 1, -1, -1):
        w1[:] = out_la[m] + lb; th, sg, sl, mf, lse = _arm_post_stats(w1, 0, pu, 0, kb, phi, ct, st, lh, fc)
        out_th[m], out_sg[m], out_sl[m], out_mf[m] = th, sg, sl, mf
        if m > 0:
            sk = int(step_kind[m - 1])
            if sk == 2: w2[:] = lb + ll[m] + lp_rst[:kb]
            else: w2[:] = lb + ll[m]
            _arm_norm_log(w2, 0, kb)
            if sk == 2: _arm_conv_common(w2, 0, lbn, 0, kb, False, d7, bk_m[m - 1], 0)
            elif sk == 1: _arm_conv_wide_sym(w2, 0, lbn, 0, kb, fk_m[m - 1], 0, pu)
            else: _arm_conv_common(w2, 0, lbn, 0, kb, True, k7_m[m - 1], dk, 0)
            lb[:] = lbn
@njit(nogil=True, cache=True)
def _arm_circular_hmm_1d_njit(gobs, glw, cdhw, cld, st0, src, acv, acrc, act, side, aslot, nb, is_ra, use_ep, spt, t_next, use_ws, snap_off=LOCW_ARM_PRIOR_SNAP, cand_off=LOCW_ARM_PRIOR_CAND, q_hg1=ARM_HMM_HG1_Q_DEG_RT_S):
    q0_sq, q_rad, slip_s, wa, wb, k7t, dk, p_init, has_init = ARM_HMM_Q_DEG_RT_S * ARM_HMM_Q_DEG_RT_S, ARM_HMM_Q_DEG_RT_S * DEG_TO_RAD, ARM_HMM_RST_SLIP_SIG_DEG * DEG_TO_RAD, HMM_WORK_A_OFF, HMM_WORK_B_OFF, np.empty(7), np.empty(1), np.empty(ARM_HMM_K), False
    sig_wide_rad, sig_max_rad = ARM_HMM_HG1_SIG_WIDE_DEG * DEG_TO_RAD, ARM_HMM_HG1_SIG_MAX_DEG * DEG_TO_RAD
    qhg_sq = (q_hg1 * q_hg1) if (math.isfinite(q_hg1) and q_hg1 > 0.0) else 0.0
    has_hg = qhg_sq > 0.0
    if use_ep:
        dtg = max(0.0, gobs[HMM_BIN_META_OFF + BM_TSESS] - spt)
        dtg_c = min(300.0, max(dtg, 0.1))
        q_ex_sq = 0.0
        if has_hg and dtg > 0.1:
            pre_dt, pre_hg = glw[LOCW_BIN_PRE_HG1], glw[LOCW_BIN_PRE_HG1 + 1]
            if math.isfinite(pre_dt) and pre_dt >= 1.0:
                if math.isfinite(pre_hg) and pre_hg > 0.0:
                    q_ex_sq = (qhg_sq * pre_hg) / pre_dt
            elif nb >= 2:
                hg0 = glw[LOCW_BIN_STEP_HG1]
                if math.isfinite(hg0) and hg0 > 0.0:
                    dt0 = max(0.5, gobs[HMM_BIN_META_OFF + HMM_BIN_META_STRIDE + BM_TSESS] - gobs[HMM_BIN_META_OFF + BM_TSESS])
                    q_ex_sq = (qhg_sq * hg0) / dt0
        sg = min(sig_max_rad, math.sqrt((q0_sq + q_ex_sq) * dtg_c) * DEG_TO_RAD) if q_ex_sq > 0.0 else (q_rad * math.sqrt(dtg_c))
        gobs[wb : wb + ARM_HMM_K] = glw[snap_off + side * ARM_HMM_K : snap_off + (side + 1) * ARM_HMM_K]; has_init = True
        if dtg <= 0.1: p_init[:] = gobs[wb : wb + ARM_HMM_K]
        elif sg <= 2.5 * DEG_TO_RAD: _arm_build_k7(sg, k7t); _arm_conv_common(gobs, wb, p_init, 0, ARM_HMM_K, True, k7t, dk, 0)
        else: _arm_build_wg(0.0, sg, 0.0, slip_s, glw, LOCW_KERN_WORK); _arm_conv_common(gobs, wb, p_init, 0, ARM_HMM_K, False, k7t, glw, LOCW_KERN_WORK)
    elif is_ra: p_init[:] = ARM_HMM_LP_RST; has_init = True
    nst = max(nb - 1, 1); k7_m, step_kind, fk_m, bk_m = np.empty((nst, 7)), np.zeros(nst, np.int8), np.empty((nst, ARM_HMM_K)), np.empty((nst, ARM_HMM_K))
    for m in range(1, nb):
        bmo, pbo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE, HMM_BIN_META_OFF + (m - 1) * HMM_BIN_META_STRIDE; cs, ps, dtm = int(math.floor(gobs[bmo + BM_SEG] + 0.5)), int(math.floor(gobs[pbo + BM_SEG] + 0.5)), max(0.1, gobs[bmo + BM_TSESS] - gobs[pbo + BM_TSESS])
        dt_c = min(300.0, dtm)
        hg_m = glw[LOCW_BIN_STEP_HG1 + m - 1] if has_hg else 0.0
        if not (math.isfinite(hg_m) and hg_m > 0.0): hg_m = 0.0
        sig_m = min(sig_max_rad, math.sqrt(q0_sq * dt_c + qhg_sq * hg_m) * DEG_TO_RAD) if hg_m > 0.0 else (q_rad * math.sqrt(dt_c))
        if cs != ps:
            step_kind[m - 1] = 2; dhw, ld = cdhw[cs * 9 + aslot], cld[cs * 9 + aslot]; s_use, p_use = (slip_s, 0.0) if ld >= 5.0 else (math.hypot(ARM_HMM_RST_CONT_SIG_DEG * DEG_TO_RAD, sig_m), ARM_HMM_RST_P_SLIP)
            _arm_build_wg(-dhw, s_use, p_use, slip_s, fk_m[m - 1], 0); _arm_build_wg(dhw, s_use, p_use, slip_s, bk_m[m - 1], 0)
        elif sig_m > sig_wide_rad:
            step_kind[m - 1] = 1
            _arm_build_wg(0.0, sig_m, 0.0, slip_s, fk_m[m - 1], 0)
        elif (hg_m == 0.0) and abs(dtm - ARM_HMM_DT_BIN_S) < 0.05:
            k7_m[m - 1] = ARM_HMM_K7_STEP
        else:
            _arm_build_k7(sig_m, k7_m[m - 1])
    ll_2d, la_2d, th_o, sg_o, sl_o, mf_o = gobs[HMM_LL_OFF : HMM_LL_OFF + nb * ARM_HMM_K].reshape((nb, ARM_HMM_K)), gobs[HMM_ALPHA_OFF : HMM_ALPHA_OFF + nb * ARM_HMM_K].reshape((nb, ARM_HMM_K)), np.empty(nb), np.empty(nb), np.empty(nb), np.empty(nb)
    _arm_hmm_1d_core_var(ll_2d, k7_m, step_kind, fk_m, bk_m, has_init, p_init, ARM_HMM_PHI, ARM_HMM_COS, ARM_HMM_SIN, ARM_HMM_LP_RST, ARM_HMM_LOC_HALF_CELLS, ARM_HMM_FAR_CELLS, la_2d, th_o, sg_o, sl_o, mf_o)
    for m in range(nb): bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE; gobs[bmo + BM_THSM], gobs[bmo + BM_SIGLOC], gobs[bmo + BM_SLOC], gobs[bmo + BM_MFAR] = th_o[m], sg_o[m], sl_o[m], mf_o[m]
    if use_ws:
        me = -1
        for m in range(nb):
            if gobs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_TSESS] < t_next: me = m
        if me >= 0:
            ebo = HMM_BIN_META_OFF + me * HMM_BIN_META_STRIDE; es, et = int(math.floor(gobs[ebo + BM_SEG] + 0.5)), gobs[ebo + BM_TSESS]; gobs[wa : wa + ARM_HMM_K] = la_2d[me]
            if me + 1 < nb:
                ns = int(math.floor(gobs[HMM_BIN_META_OFF + (me + 1) * HMM_BIN_META_STRIDE + BM_SEG] + 0.5))
                if ns != es and st0[ns] <= t_next:
                    dhw, ld = cdhw[ns * 9 + aslot], cld[ns * 9 + aslot]
                    dt_rst = min(300.0, max(0.0, st0[ns] - et))
                    hg_me = glw[LOCW_BIN_STEP_HG1 + me] if has_hg else 0.0
                    if not (math.isfinite(hg_me) and hg_me > 0.0): hg_me = 0.0
                    dt_step_me = max(0.5, gobs[HMM_BIN_META_OFF + (me + 1) * HMM_BIN_META_STRIDE + BM_TSESS] - et)
                    hg_rst = hg_me * min(1.0, dt_rst / dt_step_me) if (hg_me > 0.0 and dt_rst > 0.0) else 0.0
                    sig_rst_e = min(sig_max_rad, math.sqrt(q0_sq * dt_rst + qhg_sq * hg_rst) * DEG_TO_RAD) if hg_rst > 0.0 else (q_rad * math.sqrt(dt_rst))
                    _arm_build_wg(-dhw, slip_s if ld >= 5.0 else math.hypot(ARM_HMM_RST_CONT_SIG_DEG * DEG_TO_RAD, sig_rst_e), 0.0 if ld >= 5.0 else ARM_HMM_RST_P_SLIP, slip_s, glw, LOCW_KERN_WORK)
                    _arm_conv_common(gobs, wa, gobs, wb, ARM_HMM_K, False, k7t, glw, LOCW_KERN_WORK); gobs[wa : wa + ARM_HMM_K] = gobs[wb : wb + ARM_HMM_K] + ARM_HMM_LP_RST; _arm_norm_log(gobs, wa, ARM_HMM_K); es, et = ns, st0[ns]
            glw[cand_off + side * ARM_HMM_K : cand_off + (side + 1) * ARM_HMM_K] = gobs[wa : wa + ARM_HMM_K]; acv[side], acrc[side], act[side] = True, src[es], et
@njit(nogil=True, cache=True)
def _arm_estimate_deff_njit(ta, q0, q1, l_ua, l_la, d_prev, use_cont):
    d_ref, d_lo, d_hi = l_la + ARM_HMM_GRIP_CTRL_M, max(0.05, l_la - 0.06), l_la + 0.145
    d_max_f, d_min_f, fb = math.sqrt(l_ua * l_ua + d_ref * d_ref + 2.0 * l_ua * d_ref * COS_40_DEG), max(0.10, abs(l_ua - l_la) + 0.04), (min(d_hi, max(d_lo, d_prev)) if (use_cont and d_prev > 0.0) else d_ref)
    if q1 <= q0: return fb
    ok_q, sub = np.empty(q1 - q0, np.int32), np.empty(HUBER_CAP, np.int32); np_cnt, ns = _arm_sub_ok(ta, q0, q1, d_min_f, d_max_f, False, 0.0, 150, ok_q, sub)
    if np_cnt < 15 or ns < 10: return fb
    w_sum = max(1.0, min(120.0, max(0.0, np.float64(ta[ok_q[np_cnt - 1] * ARM_PACK_STRIDE]) - np.float64(ta[ok_q[0] * ARM_PACK_STRIDE]))) / 10.0)
    d2, ins, du = ARM_HMM_CAUCHY_DELTA_M ** 2, 1.0 / np.float64(ns), np.empty((ns, 90)); id2 = 1.0 / d2; _arm_du_fill(ta, sub, ns, ARM_HMM_COS_COARSE2, ARM_HMM_SIN_COARSE2, l_ua, du)
    ng, scs, bi, bs, ps = min(64, int(((d_hi - d_lo) / 0.01) + 1e-6) + 1), np.empty(64), 0, 1e30, (2.0 if use_cont else 0.5) * (ARM_HMM_SIGMA_GEOM_M ** 2) / w_sum
    for di in range(ng):
        dc, ml = d_lo + di * 0.01, 1e30
        for k in range(90):
            sr = 0.0
            for i in range(ns): r = du[i, k] - dc; sr += d2 * math.log1p(r * r * id2)
            ml = min(ml, sr * ins)
        go = dc - l_la; sc = ml + (min(0.5 * ((go - ARM_HMM_GRIP_CTRL_M) / ARM_HMM_GRIP_CTRL_SIG_M) ** 2, 0.5 * ((go - ARM_HMM_GRIP_HAND_M) / ARM_HMM_GRIP_HAND_SIG_M) ** 2 + (2.5 if use_cont else 0.0)) + (0.5 * ((dc - d_prev) / 0.030) ** 2 if (use_cont and d_prev > 0.0) else 0.0)) * ps; scs[di] = sc
        if sc < bs: bs, bi = sc, di
    db = d_lo + bi * 0.01
    if 0 < bi < ng - 1 and (scs[bi - 1] - 2.0 * scs[bi] + scs[bi + 1]) > 1e-12: db += min(0.5, max(-0.5, 0.5 * (scs[bi - 1] - scs[bi + 1]) / (scs[bi - 1] - 2.0 * scs[bi] + scs[bi + 1]))) * 0.01
    return min(d_hi, max(d_lo, db))
@njit(nogil=True, cache=True)
def _arm_eval_bin_g45_precheck_njit(rt, rq3, rhp, ta, hahf, gobs, m, sseq, aslot):
    bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
    q0, q1 = int(math.floor(gobs[bmo + BM_Q0] + 0.5)), int(math.floor(gobs[bmo + BM_Q1] + 0.5))
    nr = q1 - q0
    if nr < 5: return 0
    ts_a, pxa, pya, pza, rxa, rya, rza, ja = np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr, np.int32)
    for i in range(nr):
        bo = (q0 + i) * ARM_PACK_STRIDE; j = int(ta[bo + 9]); j3 = j * 3
        ts_a[i], pxa[i], pya[i], pza[i], ja[i] = np.float64(ta[bo]), np.float64(ta[bo + 6]), np.float64(ta[bo + 7]), np.float64(ta[bo + 8]), j
        rxa[i], rya[i], rza[i] = pxa[i] - np.float64(hahf[j3]), pya[i] - np.float64(hahf[j3 + 1]), pza[i] - np.float64(hahf[j3 + 2])
    if math.sqrt(((pxa - pxa.mean()) ** 2 + (pya - pya.mean()) ** 2 + (pza - pza.mean()) ** 2).mean()) < 0.04 or math.sqrt(((rxa - rxa.mean()) ** 2 + (rya - rya.mean()) ** 2 + (rza - rza.mean()) ** 2).mean()) < 0.04:
        return 0
    for qs in range(0, nr, 10):
        qe = qs + 1
        while qe < nr and (ts_a[qe] - ts_a[qs]) < 1.5: qe += 1
        if qe < nr and (qe - qs) >= 10 and max(pxa[qs : qe + 1].max() - pxa[qs : qe + 1].min(), max(pya[qs : qe + 1].max() - pya[qs : qe + 1].min(), pza[qs : qe + 1].max() - pza[qs : qe + 1].min())) < 0.002:
            r0, r1 = (sseq + (ja[qs] << 1)) & RING_MASK, (sseq + (ja[qe] << 1)) & RING_MASK
            if _q3_ang_deg(rq3, r0 * 27 + aslot * 3, r1 * 27 + aslot * 3) > 10.0 or _dist3(np.float64(rhp[r1 * 3]), np.float64(rhp[r1 * 3 + 1]), np.float64(rhp[r1 * 3 + 2]), np.float64(rhp[r0 * 3]), np.float64(rhp[r0 * 3 + 1]), np.float64(rhp[r0 * 3 + 2])) > 0.03:
                return 0
    for qm in range(0, nr, 12):
        q2 = qm + 1
        while q2 < nr and (ts_a[q2] - ts_a[qm]) < 2.0: q2 += 1
        if q2 < nr and (q2 - qm) >= 8:
            r0, r1 = (sseq + (ja[qm] << 1)) & RING_MASK, (sseq + (ja[q2] << 1)) & RING_MASK
            if _dist3(rxa[q2], rya[q2], rza[q2], rxa[qm], rya[qm], rza[qm]) >= 0.08 and _q3_ang_deg(rq3, r0 * 27 + aslot * 3, r1 * 27 + aslot * 3) < 4.0:
                mxw = 0.0
                for qs in range(qm + 1, q2 + 1, 2):
                    rp, rc = (sseq + (ja[qs - 1] << 1)) & RING_MASK, (sseq + (ja[qs] << 1)) & RING_MASK; dts = rt[rc] - rt[rp]
                    if 1e-4 < dts <= 0.25:
                        mxw = max(mxw, max(_q3_ang_deg(rq3, rp * 27 + aslot * 3, rc * 27 + aslot * 3) / dts, _q3_ang_deg(rq3, rp * 27 + 6, rc * 27 + 6) / dts))
                        if mxw >= 8.0: break
                if mxw < 8.0: return 0
    return 1
@njit(nogil=True, cache=True)
def _arm_eval_deff_subset_curve_njit(ta, act_idx, n_sub, l_ua, d_lo, n_grid, glw, out_curve_off, sort_buf):
    for di in range(n_grid): glw[out_curve_off + di] = 1e30
    d2 = ARM_HMM_CAUCHY_DELTA_M * ARM_HMM_CAUCHY_DELTA_M
    inv_d2 = 1.0 / d2
    two_lua = 2.0 * l_ua
    inv_n = 1.0 / float(n_sub)
    for k in range(0, ARM_HMM_K, 2):
        cg = ARM_HMM_COS[k]; sg = ARM_HMM_SIN[k]
        for u in range(n_sub):
            o = act_idx[u] * ARM_PACK_STRIDE
            arg = np.float64(ta[o + 3]) - two_lua * (np.float64(ta[o + 1]) * cg + np.float64(ta[o + 2]) * sg)
            sort_buf[u] = math.sqrt(max(1e-12, arg))
        for di in range(n_grid):
            dc = d_lo + di * 0.01
            sr = 0.0
            for u in range(n_sub):
                r = sort_buf[u] - dc
                sr += d2 * math.log1p((r * r) * inv_d2)
            mr = sr * inv_n
            if mr < glw[out_curve_off + di]: glw[out_curve_off + di] = mr
@njit(nogil=True, cache=True)
def _arm_compute_deff_curve_from_bins_njit(ta, gobs, glw, ch_h, n_segs, n_bins, only_g45, t_min_rel, t_max_rel, l_ua, l_la, d_lo, n_grid, out_curve_off, sort_buf):
    d_ref = l_la + ARM_HMM_GRIP_CTRL_M
    d_max_f = math.sqrt(l_ua * l_ua + d_ref * d_ref + 2.0 * l_ua * d_ref * COS_40_DEG)
    d_min_f = max(0.10, abs(l_ua - l_la) + 0.04)
    max_sub = min(HUBER_CAP, SORT_BUF_CAP)
    act_idx = np.empty(max_sub, np.int32)
    n_pass_tot = 0; n_seg_pass = 0; last_seg = -1
    for m in range(n_bins):
        if only_g45 and glw[LOCW_BIN_G45_OK + m] < 0.5: continue
        bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
        q0 = int(math.floor(gobs[bmo + BM_Q0] + 0.5))
        q1 = int(math.floor(gobs[bmo + BM_Q1] + 0.5))
        bseg = int(math.floor(gobs[bmo + BM_SEG] + 0.5))
        for q in range(q0, q1):
            o = q * ARM_PACK_STRIDE
            tq = np.float64(ta[o])
            if tq < t_min_rel or tq >= t_max_rel: continue
            tl = np.float64(ta[o + 4]); dsh = np.float64(ta[o + 5])
            dsp = np.float64(ta[o + 11]) - np.float64(ta[o + 10])
            if tl >= ARM_HMM_TILT_MIN_DEG and d_min_f <= dsh <= d_max_f and dsp >= ARM_HMM_D_SPAN_MIN_M:
                n_pass_tot += 1
                if bseg != last_seg:
                    n_seg_pass += 1; last_seg = bseg
    if n_pass_tot < 15: return -1.0
    if n_seg_pass > 1:
        for di in range(n_grid): glw[LOCW_ARM_SEG_ACC + di] = 0.0
        w_tot = 0.0; dur_tot = 0.0
        for s in range(ch_h, n_segs):
            n_pseg = 0; first_t = 0.0; last_t = 0.0
            for m in range(n_bins):
                if only_g45 and glw[LOCW_BIN_G45_OK + m] < 0.5: continue
                bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
                if int(math.floor(gobs[bmo + BM_SEG] + 0.5)) != s: continue
                q0 = int(math.floor(gobs[bmo + BM_Q0] + 0.5))
                q1 = int(math.floor(gobs[bmo + BM_Q1] + 0.5))
                for q in range(q0, q1):
                    o = q * ARM_PACK_STRIDE; tq = np.float64(ta[o])
                    if tq < t_min_rel or tq >= t_max_rel: continue
                    tl = np.float64(ta[o + 4]); dsh = np.float64(ta[o + 5]); dsp = np.float64(ta[o + 11]) - np.float64(ta[o + 10])
                    if tl >= ARM_HMM_TILT_MIN_DEG and d_min_f <= dsh <= d_max_f and dsp >= ARM_HMM_D_SPAN_MIN_M:
                        if n_pseg == 0: first_t = tq
                        last_t = tq; n_pseg += 1
            if n_pseg < 10: continue
            stride = max(1, n_pseg // 150)
            n_sub = 0; seen = 0
            for m in range(n_bins):
                if only_g45 and glw[LOCW_BIN_G45_OK + m] < 0.5: continue
                bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
                if int(math.floor(gobs[bmo + BM_SEG] + 0.5)) != s: continue
                q0 = int(math.floor(gobs[bmo + BM_Q0] + 0.5))
                q1 = int(math.floor(gobs[bmo + BM_Q1] + 0.5))
                for q in range(q0, q1):
                    o = q * ARM_PACK_STRIDE; tq = np.float64(ta[o])
                    if tq < t_min_rel or tq >= t_max_rel: continue
                    tl = np.float64(ta[o + 4]); dsh = np.float64(ta[o + 5]); dsp = np.float64(ta[o + 11]) - np.float64(ta[o + 10])
                    if tl >= ARM_HMM_TILT_MIN_DEG and d_min_f <= dsh <= d_max_f and dsp >= ARM_HMM_D_SPAN_MIN_M:
                        if (seen % stride) == 0 and n_sub < max_sub: act_idx[n_sub] = q; n_sub += 1
                        seen += 1
            if n_sub < 10: continue
            _arm_eval_deff_subset_curve_njit(ta, act_idx, n_sub, l_ua, d_lo, n_grid, glw, LOCW_ARM_SUB_CURVE, sort_buf)
            dur_s = max(0.0, last_t - first_t)
            w_s = max(1.0, dur_s / 8.0)
            for di in range(n_grid): glw[LOCW_ARM_SEG_ACC + di] += w_s * glw[LOCW_ARM_SUB_CURVE + di]
            w_tot += w_s; dur_tot += dur_s
        if w_tot > 0.0:
            inv_w = 1.0 / w_tot
            for di in range(n_grid): glw[out_curve_off + di] = glw[LOCW_ARM_SEG_ACC + di] * inv_w
            return dur_tot
    stride = max(1, n_pass_tot // 150)
    n_sub = 0; seen = 0; first_t = 0.0; last_t = 0.0
    for m in range(n_bins):
        if only_g45 and glw[LOCW_BIN_G45_OK + m] < 0.5: continue
        bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
        q0 = int(math.floor(gobs[bmo + BM_Q0] + 0.5))
        q1 = int(math.floor(gobs[bmo + BM_Q1] + 0.5))
        for q in range(q0, q1):
            o = q * ARM_PACK_STRIDE; tq = np.float64(ta[o])
            if tq < t_min_rel or tq >= t_max_rel: continue
            tl = np.float64(ta[o + 4]); dsh = np.float64(ta[o + 5]); dsp = np.float64(ta[o + 11]) - np.float64(ta[o + 10])
            if tl >= ARM_HMM_TILT_MIN_DEG and d_min_f <= dsh <= d_max_f and dsp >= ARM_HMM_D_SPAN_MIN_M:
                if seen == 0: first_t = tq
                last_t = tq
                if (seen % stride) == 0 and n_sub < max_sub: act_idx[n_sub] = q; n_sub += 1
                seen += 1
    if n_sub < 10: return -1.0
    _arm_eval_deff_subset_curve_njit(ta, act_idx, n_sub, l_ua, d_lo, n_grid, glw, out_curve_off, sort_buf)
    return max(0.0, last_t - first_t)
@njit(nogil=True, cache=True)
def _arm_min_deff_grid_parabolic(buf, off, n_grid, d_lo, d_hi, scale):
    best_i = 0; best_v = buf[off] * scale
    for di in range(1, n_grid):
        v = buf[off + di] * scale
        if v < best_v: best_v = v; best_i = di
    db = d_lo + best_i * 0.01
    if 0 < best_i < n_grid - 1:
        y0 = buf[off + best_i - 1] * scale; y1 = buf[off + best_i] * scale; y2 = buf[off + best_i + 1] * scale
        den = y0 - 2.0 * y1 + y2
        if den > 1e-12: db += min(0.5, max(-0.5, 0.5 * (y0 - y2) / den)) * 0.01
    return min(d_hi, max(d_lo, db))
@njit(nogil=True, cache=True)
def _arm_min_combined_deff_with_prior(glw, num_off, w_use, other_off, other_w, l_la, d_lo, d_hi, n_grid):
    sig_g2 = ARM_HMM_SIGMA_GEOM_M * ARM_HMM_SIGMA_GEOM_M
    prior_sc = 2.0 * sig_g2 / max(w_use, 1.0)
    inv_w = 1.0 / max(w_use, 1e-12)
    for di in range(n_grid):
        dc = d_lo + di * 0.01; go = dc - l_la
        z_c = (go - ARM_HMM_GRIP_CTRL_M) / ARM_HMM_GRIP_CTRL_SIG_M
        z_h = (go - ARM_HMM_GRIP_HAND_M) / ARM_HMM_GRIP_HAND_SIG_M
        pp = min(0.5 * z_c * z_c, 0.5 * z_h * z_h + 2.5) * prior_sc
        nd = (glw[num_off + di] + other_w * glw[other_off + di]) if other_off >= 0 else glw[num_off + di]
        glw[LOCW_DEFF_SCORES + di] = nd * inv_w + pp
    return _arm_min_deff_grid_parabolic(glw, LOCW_DEFF_SCORES, n_grid, d_lo, d_hi, 1.0)
@njit(nogil=True, cache=True)
def _arm_ch1_fisher_schur_njit(ta, gobs, glw, ch1_weff, deff_bins, n_bins, l_ua):
    d2 = ARM_HMM_CAUCHY_DELTA_M * ARM_HMM_CAUCHY_DELTA_M
    id2 = 1.0 / d2
    t2u = 2.0 * l_ua
    ipp = 0.0
    ipd = 0.0
    idd = 0.0
    for m in range(n_bins):
        wm = ch1_weff[m]
        if wm <= 0.0 or glw[LOCW_BIN_SWAP + m] > 0.5:
            continue
        bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
        q0 = int(math.floor(gobs[bmo + BM_Q0] + 0.5))
        q1 = int(math.floor(gobs[bmo + BM_Q1] + 0.5))
        nr = q1 - q0
        if nr < 5:
            continue
        d_m = deff_bins[m]
        ok_q = np.empty(nr, np.int32)
        use_q = np.empty(HUBER_CAP, np.int32)
        np_cnt, nu = _arm_sub_ok(
            ta, q0, q1,
            max(0.10, abs(l_ua - d_m) + 0.04),
            min(math.sqrt(l_ua * l_ua + d_m * d_m + 2.0 * l_ua * d_m * COS_40_DEG), l_ua + d_m + 0.15),
            True, d_m, 60, ok_q, use_q,
        )
        if np_cnt < 5 or nu < 5:
            continue
        psi_m = gobs[bmo + BM_THSM]
        ca = math.cos(psi_m)
        sa = math.sin(psi_m)
        sc = wm / np.float64(nu)
        for i in range(nu):
            bo = use_q[i] * ARM_PACK_STRIDE
            av = np.float64(ta[bo + 1])
            bv = np.float64(ta[bo + 2])
            cv = np.float64(ta[bo + 3])
            r = math.sqrt(max(1e-12, cv - t2u * (av * ca + bv * sa)))
            g = l_ua * (av * sa - bv * ca) / r
            res = r - d_m
            wc = 1.0 / (1.0 + res * res * id2)
            w = sc * wc
            ipp += w * g * g
            ipd -= w * g
            idd += w
    if ipp > 1e-18 and idd > 1e-18:
        val = 1.0 - (ipd * ipd) / (ipp * idd)
        return val if val > 0.0 else 0.0
    return 1.0
@njit(nogil=True, cache=True)
def _arm_eval_bin_ll_njit(rt, rq3, rhp, rhnd, rfl, ta, tb, hahf, gobs, glw, m, sseq, aslot, sgn, ws, sd, l_ua, l_la, deff, oh_fl, oh_fr, oh_off):
    llo, bmo = HMM_LL_OFF + m * ARM_HMM_K, HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
    gobs[llo : llo + ARM_HMM_K] = 0.0; gobs[bmo + BM_WEFF] = gobs[bmo + BM_MED_RES] = gobs[bmo + BM_MAD_RES] = glw[LOCW_BIN_SWAP + m] = glw[LOCW_BIN_HAS_RES + m] = glw[LOCW_BIN_MED_ABS + m] = 0.0
    if glw[LOCW_BIN_G45_OK + m] < 0.5: return
    q0, q1 = int(math.floor(gobs[bmo + BM_Q0] + 0.5)), int(math.floor(gobs[bmo + BM_Q1] + 0.5)); nr = q1 - q0
    if nr < 5: return
    ok_q, use_q = np.empty(nr, np.int32), np.empty(HUBER_CAP, np.int32)
    np_cnt, nu = _arm_sub_ok(ta, q0, q1, max(0.10, abs(l_ua - deff) + 0.04), min(math.sqrt(l_ua * l_ua + deff * deff + 2.0 * l_ua * deff * COS_40_DEG), l_ua + deff + 0.15), True, deff, 60, ok_q, use_q)
    if np_cnt < 5 or nu < 5: return
    d2, i2s2, wb, inu, dlo_d, dhi_d, du = ARM_HMM_CAUCHY_DELTA_M ** 2, 0.5 / (ARM_HMM_SIGMA_GEOM_M ** 2), (ARM_HMM_DT_BIN_S / ARM_HMM_TAU_CORR_S) * min(1.0, np.float64(np_cnt) / max(10.0, 0.35 * ARM_HMM_DT_BIN_S * 25.0)), 1.0 / np.float64(nu), max(0.05, l_la - 0.06), l_la + 0.145, np.empty((nu, ARM_HMM_K))
    id2 = 1.0 / d2; _arm_du_fill(ta, use_q, nu, ARM_HMM_COS, ARM_HMM_SIN, l_ua, du); kmv, best_v, kmap, mxll = -1, 1e30, 0, -1e30
    for k in range(ARM_HMM_K):
        sr = sd1 = sd2 = 0.0
        for i in range(nu): dv = du[i, k]; r = dv - deff; sr += d2 * math.log1p(r * r * id2); sd1 += dv; sd2 += dv * dv
        md = sd1 * inu; vd = max(0.0, sd2 * inu - md * md)
        if dlo_d <= md <= dhi_d and vd < best_v: best_v, kmv = vd, k
        llv = -wb * i2s2 * (sr * inu); gobs[llo + k] = llv
        if llv > mxll: mxll, kmap = llv, k
    s_res, a_res, inl, ov, co = np.empty(nu), np.empty(nu), 0, 0, 0
    for i in range(nu):
        sr = du[i, kmap] - deff; ar = abs(sr); s_res[i], a_res[i] = sr, ar; inl += 1 if ar <= 0.07 else 0
        bo = use_q[i] * ARM_PACK_STRIDE; ju = int(ta[bo + 9]); flr = rfl[(sseq + (ju << 1)) & RING_MASK]
        if (flr & oh_fl) != 0 and (flr & oh_fr) == 0:
            ov += 1; sx, sy, sz = _arm_sh_pos(hahf, tb, ju * 3, -sgn * ws, sd)
            if np.float64(ta[bo + 5]) > _dist3(np.float64(ta[bo + 6]), np.float64(ta[bo + 7]), np.float64(ta[bo + 8]), sx, sy, sz) + 0.15: co += 1
    med_abs, inl_f, med_s = _median_inplace_njit(a_res, nu), np.float64(inl) * inu, _median_inplace_njit(s_res, nu)
    a_res[:] = np.abs(s_res - med_s); mad_r = _median_inplace_njit(a_res, nu); cf, cs, kmvu = med_abs > 0.055 or abs(med_s) > 0.04, mad_r > 0.018 and med_abs > 0.020, False
    if (cf or cs) and kmv >= 0 and kmv != kmap:
        for i in range(nu): s_res[i] = du[i, kmv] - deff
        mmv = _median_inplace_njit(s_res, nu); a_res[:] = np.abs(s_res - mmv); dmv = _median_inplace_njit(a_res, nu)
        if ((dmv <= 0.015 and (dmv < mad_r or (abs(mmv) > 0.05 and abs(med_s) <= 0.05))) if cf else (dmv <= 0.012 and dmv < 0.5 * mad_r and abs(mmv) > 0.05)): med_s, mad_r, kmvu = mmv, dmv, True
    gobs[bmo + BM_MED_RES], gobs[bmo + BM_MAD_RES], glw[LOCW_BIN_MED_ABS + m], glw[LOCW_BIN_HAS_RES + m] = med_s, mad_r, med_abs, (2.0 if kmvu else 1.0)
    swp = ov >= 5 and (co * 10 >= ov * 6)
    if (not swp) and med_abs > 0.07 and ov >= 5:
        oh_i, noh = np.empty(SORT_BUF_CAP, np.int32), 0
        for i in range(nu):
            ru = (sseq + (int(ta[use_q[i] * ARM_PACK_STRIDE + 9]) << 1)) & RING_MASK; flr = rfl[ru]
            if (flr & oh_fl) != 0 and (flr & oh_fr) == 0 and noh < SORT_BUF_CAP:
                ox, oy, oz = np.float64(rhnd[ru * 6 + oh_off]), np.float64(rhnd[ru * 6 + oh_off + 1]), np.float64(rhnd[ru * 6 + oh_off + 2])
                if math.isfinite(ox + oy + oz) and (ox * ox + oy * oy + oz * oz) > 1e-8: oh_i[noh] = i; noh += 1
        if noh >= 5:
            cr, bcm = np.empty(noh), 1e30
            for k in range(45):
                cc, sc = ARM_HMM_COS_COARSE4[k], ARM_HMM_SIN_COARSE4[k]
                for ii in range(noh):
                    ju = int(ta[use_q[oh_i[ii]] * ARM_PACK_STRIDE + 9]); j3, ru = ju * 3, (sseq + (ju << 1)) & RING_MASK
                    ux, uy, uz = np.float64(tb[ARM_UARM_OFF + j3]), np.float64(tb[ARM_UARM_OFF + j3 + 1]), np.float64(tb[ARM_UARM_OFF + j3 + 2]); un = math.sqrt(ux * ux + uy * uy + uz * uz); iu = (1.0 / un) if un > 1e-6 else 1.0; uax, uay, uaz = -ux * iu, -uy * iu, -uz * iu
                    sx, sy, sz = _arm_sh_pos(hahf, tb, j3, sgn * ws, sd)
                    cr[ii] = abs(_dist3(np.float64(rhnd[ru * 6 + oh_off]), np.float64(rhnd[ru * 6 + oh_off + 1]), np.float64(rhnd[ru * 6 + oh_off + 2]), sx + l_ua * (cc * uax + sc * uaz), sy + l_ua * uay, sz + l_ua * (-sc * uax + cc * uaz)) - deff)
                bcm = min(bcm, _median_inplace_njit(cr, noh))
            if bcm < 0.04: swp = True
    if swp or med_abs > 0.055 or inl_f < 0.60:
        if swp: glw[LOCW_BIN_SWAP + m] = 1.0
        gobs[llo : llo + ARM_HMM_K] = 0.0; return
    gobs[llo : llo + ARM_HMM_K] -= mxll; gobs[bmo + BM_WEFF] = wb
@njit(nogil=True, cache=True)
def _arm_smoothstep(x, lo, hi):
    if hi <= lo: return 1.0 if x >= hi else 0.0
    t = (x - lo) / (hi - lo)
    if t <= 0.0: return 0.0
    if t >= 1.0: return 1.0
    return t * t * (3.0 - 2.0 * t)
@njit(nogil=True, cache=True)
def _arm_circ_med_rad(angs, n):
    if n <= 0: return 0.0
    if n == 1: return angs[0]
    sc = ss = 0.0
    for i in range(n): sc += math.cos(angs[i]); ss += math.sin(angs[i])
    mu0 = math.atan2(ss, sc)
    sh = np.empty(n)
    for i in range(n): sh[i] = wrap_rad(angs[i] - mu0)
    return wrap_rad(mu0 + _median_inplace_njit(sh, n))
@njit(nogil=True, cache=True)
def _arm_bin_g4_ok(rt, rq3, rhp, ta, hahf, q0, q1, sseq, aslot, min_std):
    nr = q1 - q0
    if nr < 5: return False
    ts_a, pxa, pya, pza, rxa, rya, rza, ja = np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr), np.empty(nr, np.int32)
    for i in range(nr):
        bo = (q0 + i) * ARM_PACK_STRIDE; j = int(ta[bo + 9]); j3 = j * 3
        ts_a[i], pxa[i], pya[i], pza[i], ja[i] = np.float64(ta[bo]), np.float64(ta[bo + 6]), np.float64(ta[bo + 7]), np.float64(ta[bo + 8]), j
        rxa[i], rya[i], rza[i] = pxa[i] - np.float64(hahf[j3]), pya[i] - np.float64(hahf[j3 + 1]), pza[i] - np.float64(hahf[j3 + 2])
    if math.sqrt(((pxa - pxa.mean()) ** 2 + (pya - pya.mean()) ** 2 + (pza - pza.mean()) ** 2).mean()) < min_std or math.sqrt(((rxa - rxa.mean()) ** 2 + (rya - rya.mean()) ** 2 + (rza - rza.mean()) ** 2).mean()) < min_std:
        return False
    for qs in range(0, nr, 10):
        qe = qs + 1
        while qe < nr and (ts_a[qe] - ts_a[qs]) < 1.5: qe += 1
        if qe < nr and (qe - qs) >= 10 and max(pxa[qs : qe + 1].max() - pxa[qs : qe + 1].min(), max(pya[qs : qe + 1].max() - pya[qs : qe + 1].min(), pza[qs : qe + 1].max() - pza[qs : qe + 1].min())) < 0.002:
            r0, r1 = (sseq + (ja[qs] << 1)) & RING_MASK, (sseq + (ja[qe] << 1)) & RING_MASK
            if _q3_ang_deg(rq3, r0 * 27 + aslot * 3, r1 * 27 + aslot * 3) > 10.0 or _dist3(np.float64(rhp[r1 * 3]), np.float64(rhp[r1 * 3 + 1]), np.float64(rhp[r1 * 3 + 2]), np.float64(rhp[r0 * 3]), np.float64(rhp[r0 * 3 + 1]), np.float64(rhp[r0 * 3 + 2])) > 0.03:
                return False
    for qm in range(0, nr, 12):
        q2 = qm + 1
        while q2 < nr and (ts_a[q2] - ts_a[qm]) < 2.0: q2 += 1
        if q2 < nr and (q2 - qm) >= 8:
            r0, r1 = (sseq + (ja[qm] << 1)) & RING_MASK, (sseq + (ja[q2] << 1)) & RING_MASK
            if _dist3(rxa[q2], rya[q2], rza[q2], rxa[qm], rya[qm], rza[qm]) >= 0.08 and _q3_ang_deg(rq3, r0 * 27 + aslot * 3, r1 * 27 + aslot * 3) < 4.0:
                mxw = 0.0
                for qs in range(qm + 1, q2 + 1, 2):
                    rp, rc = (sseq + (ja[qs - 1] << 1)) & RING_MASK, (sseq + (ja[qs] << 1)) & RING_MASK; dts = rt[rc] - rt[rp]
                    if 1e-4 < dts <= 0.25:
                        mxw = max(mxw, max(_q3_ang_deg(rq3, rp * 27 + aslot * 3, rc * 27 + aslot * 3) / dts, _q3_ang_deg(rq3, rp * 27 + 6, rc * 27 + 6) / dts))
                        if mxw >= 8.0: break
                if mxw < 8.0: return False
    return True
@njit(nogil=True, cache=True)
def _arm_pack_ch2_njit(rt, rq3, sval, ss, se, sdtm, ch_h, nsegs, sseq, aslot, sws, sd, n_ok, ffwd, ft, fx, hahf, tb, ta):
    out = np.zeros((max(1, n_ok), 6), np.float64)
    if n_ok <= 0: return out
    tau4, dm = 1.0 / (_TWO_PI * 4.0), np.empty(1, np.int16)
    col0 = np.zeros((MAX_CACHE, 3), np.float32)
    for s in range(ch_h, nsegs):
        if not sval[s] or (se[s] - ss[s]) < 25: continue
        so, se_ = ss[s], se[s]; ns, sq0, dtm, js, je = se_ - so, sseq + so, sdtm[s], (so + 1) >> 1, (se_ + 1) >> 1
        for ax in range(3):
            for p in range(ns): ffwd[p] = _q3_mat_elem(rq3, ((sq0 + p) & RING_MASK) * 27 + aslot * 3, ax * 3 + 0)
            _zp_filtfilt_1ch(rt, sq0, ns, dtm, tau4, Z_BUTTER, GAP_RESET_S, ffwd, ft, fx, dm, 0, False, 8)
            for j in range(js, je):
                if j < MAX_CACHE: col0[j, ax] = np.float32(ffwd[(j << 1) - so])
    for q in range(n_ok):
        bo = q * ARM_PACK_STRIDE; j = int(ta[bo + 9]); j3 = j * 3
        ux, uy, uz = np.float64(tb[ARM_UARM_OFF + j3]), np.float64(tb[ARM_UARM_OFF + j3 + 1]), np.float64(tb[ARM_UARM_OFF + j3 + 2])
        un = math.sqrt(ux * ux + uy * uy + uz * uz)
        if un > 1e-6: ux /= un; uy /= un; uz /= un
        else: ux, uy, uz = 0.0, 1.0, 0.0
        jx, jy, jz = np.float64(col0[j, 0]), np.float64(col0[j, 1]), np.float64(col0[j, 2])
        duj = jx * ux + jy * uy + jz * uz
        jx -= duj * ux; jy -= duj * uy; jz -= duj * uz
        jn = math.sqrt(jx * jx + jy * jy + jz * jz)
        if jn > 1e-6: jx /= jn; jy /= jn; jz /= jn
        else: jx, jy, jz = 1.0, 0.0, 0.0
        fxv = uy * jz - uz * jy; fyv = uz * jx - ux * jz; fzv = ux * jy - uy * jx
        sx, sy, sz = _arm_sh_pos(hahf, tb, j3, sws, sd)
        hrx, hry, hrz = np.float64(ta[bo + 6]) - sx, np.float64(ta[bo + 7]) - sy, np.float64(ta[bo + 8]) - sz
        out[q, 0] = hrx * jx + hrz * jz
        out[q, 1] = hrx * jz - hrz * jx
        out[q, 2] = hry * jy
        out[q, 3] = hrx * fxv + hrz * fzv
        out[q, 4] = hrx * fzv - hrz * fxv
        out[q, 5] = hry * fyv
    return out
@njit(nogil=True, cache=True)
def _arm_cal_m_ua_eff_njit(ta, ch2, gobs, n_bins, psi_bins, mask_bins, deff_bins, l_ua, sgn):
    bin_meds = np.empty(max(1, n_bins), np.float64)
    n_b = 0; tot_f = 0
    for m in range(n_bins):
        if not mask_bins[m]: continue
        bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
        q0, q1 = int(math.floor(gobs[bmo + BM_Q0] + 0.5)), int(math.floor(gobs[bmo + BM_Q1] + 0.5))
        nr = q1 - q0
        if nr < 10: continue
        deff = deff_bins[m]; inv_2ld = 1.0 / max(1e-6, 2.0 * l_ua * deff)
        l2d2 = l_ua * l_ua + deff * deff
        cs, sn = math.cos(psi_bins[m]), math.sin(psi_bins[m])
        angs = np.empty(nr, np.float64); na = 0
        for q in range(q0, q1):
            bo = q * ARM_PACK_STRIDE; tl = np.float64(ta[bo + 4]); dsh = np.float64(ta[bo + 5])
            dm_, dx_ = np.float64(ta[bo + 10]), np.float64(ta[bo + 11])
            if tl >= ARM_CH2_TILT_CAL_MAX_DEG or dsh < 0.12 or dsh > l_ua + deff + 0.08: continue
            if dm_ > min(0.45, deff + 0.08) or dx_ < max(0.16, deff - 0.08): continue
            cphi = (dsh * dsh - l2d2) * inv_2ld
            if cphi > 1.0: cphi = 1.0
            elif cphi < -1.0: cphi = -1.0
            phi = math.acos(cphi)
            if phi < ARM_CH2_PHI_CAL_MIN_RAD: continue
            xn = ch2[q, 0] * cs + ch2[q, 1] * sn + ch2[q, 2]
            zn = ch2[q, 3] * cs + ch2[q, 4] * sn + ch2[q, 5]
            if zn <= 0.05: continue
            rp = math.hypot(xn, zn)
            if rp < 0.12: continue
            beta = sgn * ARM_CH2_BETA_EXT_RAD * max(0.0, 1.0 - phi / ARM_CH2_PHI0_RAD)
            xt = deff * math.sin(beta)
            rat = xt / rp
            if rat > 0.90: rat = 0.90
            elif rat < -0.90: rat = -0.90
            angs[na] = wrap_rad(math.atan2(xn, zn) - math.asin(rat)); na += 1
        if na >= 10:
            bin_meds[n_b] = _arm_circ_med_rad(angs, na); n_b += 1; tot_f += na
    if n_b < 2 and tot_f < 40: return False, 0.0
    mv = _arm_circ_med_rad(bin_meds, n_b)
    if mv > ARM_CH2_M_CLAMP_RAD: mv = ARM_CH2_M_CLAMP_RAD
    elif mv < -ARM_CH2_M_CLAMP_RAD: mv = -ARM_CH2_M_CLAMP_RAD
    return True, mv
@njit(nogil=True, cache=True)
def _arm_eval_bin_ch2_ll_njit(rt, rq3, rhp, rfl, ta, tb, hahf, ch2, gobs, glw, m, sseq, aslot, sgn, ws, sd, l_ua, deff, m_rad, oh_fl, oh_fr, has_ch1):
    llo, bmo = HMM_LL_OFF + m * ARM_HMM_K, HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
    q0, q1 = int(math.floor(gobs[bmo + BM_Q0] + 0.5)), int(math.floor(gobs[bmo + BM_Q1] + 0.5)); nr = q1 - q0
    if nr < 5: return 0.0
    if not _arm_bin_g4_ok(rt, rq3, rhp, ta, hahf, q0, q1, sseq, aslot, ARM_CH2_MIN_STD_M): return 0.0
    ok_q = np.empty(nr, np.int32); ok_w = np.empty(nr, np.float64); ok_xt = np.empty(nr, np.float64)
    n_el = 0; sum_w_all = 0.0; inv_2ld = 1.0 / max(1e-6, 2.0 * l_ua * deff); l2d2 = l_ua * l_ua + deff * deff
    for q in range(q0, q1):
        bo = q * ARM_PACK_STRIDE; tl = np.float64(ta[bo + 4]); dsh = np.float64(ta[bo + 5])
        dm_, dx_ = np.float64(ta[bo + 10]), np.float64(ta[bo + 11])
        if tl >= ARM_CH2_TILT_MAX_DEG or dsh < 0.12 or dsh > l_ua + deff + 0.08: continue
        if dm_ > min(0.45, deff + 0.08) or dx_ < max(0.16, deff - 0.08): continue
        cphi = (dsh * dsh - l2d2) * inv_2ld
        if cphi > 1.0: cphi = 1.0
        elif cphi < -1.0: cphi = -1.0
        phi = math.acos(cphi)
        if phi <= ARM_CH2_PHI_MIN_RAD: continue
        wp = _arm_smoothstep(phi, ARM_CH2_PHI_MIN_RAD, ARM_CH2_PHI_FULL_RAD)
        wt = 1.0 - _arm_smoothstep(tl, ARM_CH2_TILT_FULL_DEG, ARM_CH2_TILT_MAX_DEG)
        wi = wp * wt
        if wi <= 0.01: continue
        beta = sgn * ARM_CH2_BETA_EXT_RAD * max(0.0, 1.0 - phi / ARM_CH2_PHI0_RAD)
        ok_q[n_el] = q; ok_w[n_el] = wi; ok_xt[n_el] = deff * math.sin(beta)
        sum_w_all += wi; n_el += 1
    if n_el < 5 or sum_w_all < 8.0: return 0.0
    st = max(1, n_el // 60)
    use_q = np.empty(HUBER_CAP, np.int32); use_w = np.empty(HUBER_CAP, np.float64); use_xt = np.empty(HUBER_CAP, np.float64)
    nu = 0; sw_sub = 0.0
    for i in range(0, n_el, st):
        if nu < HUBER_CAP:
            use_q[nu] = ok_q[i]; use_w[nu] = ok_w[i]; use_xt[nu] = ok_xt[i]; sw_sub += ok_w[i]; nu += 1
    if nu < 5 or sw_sub <= 1e-6: return 0.0
    if not has_ch1:
        ov = co = 0
        for i in range(nu):
            bo = use_q[i] * ARM_PACK_STRIDE; ju = int(ta[bo + 9]); flr = rfl[(sseq + (ju << 1)) & RING_MASK]
            if (flr & oh_fl) != 0 and (flr & oh_fr) == 0:
                ov += 1; sx, sy, sz = _arm_sh_pos(hahf, tb, ju * 3, -sgn * ws, sd)
                if np.float64(ta[bo + 5]) > _dist3(np.float64(ta[bo + 6]), np.float64(ta[bo + 7]), np.float64(ta[bo + 8]), sx, sy, sz) + 0.15: co += 1
        if ov >= 5 and (co * 10 >= ov * 6):
            glw[LOCW_BIN_SWAP + m] = 1.0
            return 0.0
    cm, sm = math.cos(m_rad), math.sin(m_rad)
    cA, cB, cC = np.empty(nu), np.empty(nu), np.empty(nu)
    zA, zB, zC = np.empty(nu), np.empty(nu), np.empty(nu)
    for i in range(nu):
        q = use_q[i]
        cA[i] = cm * ch2[q, 0] - sm * ch2[q, 3]; cB[i] = cm * ch2[q, 1] - sm * ch2[q, 4]; cC[i] = cm * ch2[q, 2] - sm * ch2[q, 5]
        zA[i] = sm * ch2[q, 0] + cm * ch2[q, 3]; zB[i] = sm * ch2[q, 1] + cm * ch2[q, 4]; zC[i] = sm * ch2[q, 2] + cm * ch2[q, 5]
    dp = 1.2 * ARM_CH2_SIGMA_PLANE_M; dp2 = dp * dp; idp2 = 1.0 / dp2
    i2s2 = 0.5 / (ARM_CH2_SIGMA_PLANE_M * ARM_CH2_SIGMA_PLANE_M); isw = 1.0 / sw_sub
    wb_p = (ARM_HMM_DT_BIN_S / ARM_HMM_TAU_CORR_S) * min(1.0, sum_w_all / max(10.0, 0.35 * ARM_HMM_DT_BIN_S * 25.0))
    mxll = -1e30
    for k in range(ARM_HMM_K):
        cs, sn = ARM_HMM_COS[k], ARM_HMM_SIN[k]; sr = 0.0
        for i in range(nu):
            xc = cA[i] * cs + cB[i] * sn + cC[i]
            zc = zA[i] * cs + zB[i] * sn + zC[i]
            rl = xc - use_xt[i]; rb = -zc if zc < 0.0 else 0.0
            sr += use_w[i] * dp2 * math.log1p((rl * rl + rb * rb) * idp2)
        ll_tot = gobs[llo + k] - wb_p * i2s2 * (sr * isw)
        gobs[llo + k] = ll_tot
        if ll_tot > mxll: mxll = ll_tot
    gobs[llo : llo + ARM_HMM_K] -= mxll
    gobs[bmo + BM_WEFF] += wb_p
    return wb_p
@njit(nogil=True, cache=True)
def _arm_hmm_prestep_njit(rt, rq3, rhp, rhq, gtg, gv64, sval, ss, se, sdtm, sgo, sgl, ch_h, eps, nsegs, sseq, hs, nl, ch_m, ffwd, ft, fx, hahf, tb):
    tau4, dm = 1.0 / (_TWO_PI * 4.0), np.empty(1, np.int16)
    for s in range(ch_h, nsegs):
        if not sval[s] or (se[s] - ss[s]) < 25: continue
        so, se_ = ss[s], se[s]; ns, sq0, dtm, mo, ml, js, je = se_ - so, sseq + so, sdtm[s], sgo[s], sgl[s], (so + 1) >> 1, (se_ + 1) >> 1; t0, mr = rt[sq0 & RING_MASK], (ch_m if s >= eps else 0.0); cm, sm = math.cos(mr), math.sin(mr)
        for ax in range(3):
            for i in range(ns): ri = (sq0 + i) & RING_MASK; ffwd[i] = np.float64(rhp[ri * 3 + ax]) + hs * _q3_mat_elem(rhq, ri * 3, ax * 3 + 2) - nl * _q3_mat_elem(rhq, ri * 3, ax * 3 + 1)
            _zp_filtfilt_1ch(rt, sq0, ns, dtm, tau4, Z_BUTTER, GAP_RESET_S, ffwd, ft, fx, dm, 0, False, 8)
            for j in range(js, je): hahf[j * 3 + ax] = np.float32(ffwd[(j << 1) - so])
        c2a, s2a = np.empty(ns), np.empty(ns)
        for i in range(ns): th2 = _interp_grid_yaw_s(gtg, gv64, mo, ml, rt[(sq0 + i) & RING_MASK] - t0, 2); c2a[i], s2a[i] = math.cos(th2), math.sin(th2)
        for col_i in range(2):
            db = 0 if col_i == 0 else ARM_CH_COL1_OFF
            for ax in range(3):
                for i in range(ns):
                    ri, c2, s2 = ((sq0 + i) & RING_MASK) * 27 + 6, c2a[i], s2a[i]
                    if col_i == 0: r00, r10, r20, r02, r12, r22 = _q3_mat_elem(rq3, ri, 0), _q3_mat_elem(rq3, ri, 3), _q3_mat_elem(rq3, ri, 6), _q3_mat_elem(rq3, ri, 2), _q3_mat_elem(rq3, ri, 5), _q3_mat_elem(rq3, ri, 8); ffwd[i] = (cm * (c2 * r00 + s2 * r20) + sm * (c2 * r02 + s2 * r22)) if ax == 0 else ((cm * r10 + sm * r12) if ax == 1 else (cm * (-s2 * r00 + c2 * r20) + sm * (-s2 * r02 + c2 * r22)))
                    else: r01, r11, r21 = _q3_mat_elem(rq3, ri, 1), _q3_mat_elem(rq3, ri, 4), _q3_mat_elem(rq3, ri, 7); ffwd[i] = (c2 * r01 + s2 * r21) if ax == 0 else (r11 if ax == 1 else (-s2 * r01 + c2 * r21))
                _zp_filtfilt_1ch(rt, sq0, ns, dtm, tau4, Z_BUTTER, GAP_RESET_S, ffwd, ft, fx, dm, 0, False, 8)
                for j in range(js, je): tb[db + j * 3 + ax] = np.float32(ffwd[(j << 1) - so])
@njit(nogil=True, cache=True)
def _arm_pack_side_njit(rt, rq3, rhnd, rfl, sfl, sup, sval, ss, se, sdtm, glw, ch_h, nsegs, sseq, side, hp_ch, hp_ts, twin0, ws, sd, l_ua, max_nk, max_sh, ffwd, ft, fx, hahf, tb, ta):
    aslot, hfl, hfr, hafl, ho, sws, tau4 = 7 + side, (RFLAG_LHAND_OK if side == 0 else RFLAG_RHAND_OK), (RFLAG_LHAND_FROZEN if side == 0 else RFLAG_RHAND_FROZEN), (RFLAG_HAS_L_ARM if side == 0 else RFLAG_HAS_R_ARM), side * 3, (-ws if side == 0 else ws), 1.0 / (_TWO_PI * 4.0)
    req_b, req_f, dm, n_ok = hfl | hafl, (1 << aslot) | 4, np.empty(1, np.int16), 0; chk_b = req_b | hfr | RFLAG_PAUSE
    glw[LOCW_SEG_OK_START : LOCW_SEG_OK_START + MAX_SEGS] = glw[LOCW_SEG_OK_END : LOCW_SEG_OK_END + MAX_SEGS] = 0.0
    for s in range(ch_h, nsegs):
        glw[LOCW_SEG_OK_START + s] = np.float64(n_ok)
        if not sval[s] or (se[s] - ss[s]) < 25: glw[LOCW_SEG_OK_END + s] = np.float64(n_ok); continue
        so, se_ = ss[s], se[s]; ns, sq0, dtm, js, je = se_ - so, sseq + so, sdtm[s], (so + 1) >> 1, (se_ + 1) >> 1; raw, disc = np.zeros(ns, np.uint8), np.zeros(ns, np.uint8)
        for i in range(ns):
            ri = (sq0 + i) & RING_MASK; ok = (rfl[ri] & chk_b) == req_b
            if ok: hx, hy, hz = np.float64(rhnd[ri * 6 + ho]), np.float64(rhnd[ri * 6 + ho + 1]), np.float64(rhnd[ri * 6 + ho + 2]); n2 = hx * hx + hy * hy + hz * hz; ok = math.isfinite(n2) and n2 > 1e-8 and ((not hp_ch) or rt[ri] >= hp_ts)
            raw[i] = 1 if ok else 0
            if i > 0:
                rp = (sq0 + i - 1) & RING_MASK; dt = rt[ri] - rt[rp]
                if raw[i] != raw[i - 1] or (raw[i] != 0 and (dt <= 0.0 or dt > GAP_RESET_S or _dist3(np.float64(rhnd[ri * 6 + ho]), np.float64(rhnd[ri * 6 + ho + 1]), np.float64(rhnd[ri * 6 + ho + 2]), np.float64(rhnd[rp * 6 + ho]), np.float64(rhnd[rp * 6 + ho + 1]), np.float64(rhnd[rp * 6 + ho + 2])) > max(0.08, ARM_HMM_MAX_HAND_SPD_MS * dt))): disc[i] = 1
        cln = raw.copy()
        for i in range(ns):
            if disc[i] != 0: cln[max(0, i - DISCONT_PAD_FRAMES) : min(ns, i + DISCONT_PAD_FRAMES + 1)] = 0
        cc = i = 0
        while i < ns:
            if cln[i] == 0: i += 1; continue
            rs = i; i = _next_subseg(rt, sq0, ns, GAP_RESET_S, rs, cln, 0, True)
            if i - rs < ARM_MIN_CLEAN_SUBSEG: cln[rs:i] = 0
            else: cc += i - rs
        sup[so : so + ns] = cln
        if cc < ARM_MIN_CLEAN_SUBSEG: glw[LOCW_SEG_OK_END + s] = np.float64(n_ok); continue
        for ax in range(3):
            for p in range(ns): ffwd[p] = np.float64(rhnd[((sq0 + p) & RING_MASK) * 6 + ho + ax]) if cln[p] != 0 else 0.0
            _zp_filtfilt_1ch(rt, sq0, ns, dtm, tau4, Z_BUTTER, GAP_RESET_S, ffwd, ft, fx, sup, so, True, ARM_MIN_CLEAN_SUBSEG)
            for j in range(js, je): tb[ARM_PHF_OFF + j * 3 + ax] = np.float32(ffwd[(j << 1) - so])
            for p in range(ns): ffwd[p] = _q3_mat_elem(rq3, ((sq0 + p) & RING_MASK) * 27 + aslot * 3, ax * 3 + 1)
            _zp_filtfilt_1ch(rt, sq0, ns, dtm, tau4, Z_BUTTER, GAP_RESET_S, ffwd, ft, fx, dm, 0, False, 8)
            for j in range(js, je): tb[ARM_UARM_OFF + j * 3 + ax] = np.float32(ffwd[(j << 1) - so])
        has_pt, pt_abs, ppx, ppy, ppz = False, 0.0, 0.0, 0.0, 0.0
        for j in range(js, je):
            if n_ok >= MAX_CACHE: break
            wi = j << 1; ri = (sseq + wi) & RING_MASK
            if sup[wi] == 0 or (rfl[ri] & req_f) != req_f or (sfl[wi] & _SFLAG_NON_STAND) != 0: continue
            j3 = j * 3; px, py, pz = np.float64(tb[ARM_PHF_OFF + j3]), np.float64(tb[ARM_PHF_OFF + j3 + 1]), np.float64(tb[ARM_PHF_OFF + j3 + 2])
            if _dist3(px, py, pz, np.float64(hahf[j3]), np.float64(hahf[j3 + 1]), np.float64(hahf[j3 + 2])) > max_nk: continue
            sx, sy, sz = _arm_sh_pos(hahf, tb, j3, sws, sd); hrx, hry, hrz = px - sx, py - sy, pz - sz; dsh = math.sqrt(hrx * hrx + hry * hry + hrz * hrz)
            if dsh < 0.10 or dsh > max_sh: continue
            tabs = rt[ri]; ok_s = not (has_pt and 1e-4 < (tabs - pt_abs) <= 0.25 and _dist3(px, py, pz, ppx, ppy, ppz) / (tabs - pt_abs) > ARM_HMM_MAX_HAND_SPD_MS); has_pt, pt_abs, ppx, ppy, ppz = True, tabs, px, py, pz
            if not ok_s: continue
            ux, uy, uz = np.float64(tb[ARM_UARM_OFF + j3]), np.float64(tb[ARM_UARM_OFF + j3 + 1]), np.float64(tb[ARM_UARM_OFF + j3 + 2]); un = math.sqrt(ux * ux + uy * uy + uz * uz)
            ux, uy, uz = (ux / un, uy / un, uz / un) if un > 1e-6 else (0.0, 1.0, 0.0); tilt = math.acos(min(1.0, max(-1.0, uy))) * RAD_TO_DEG
            av, bv, cv = -(hrx * ux + hrz * uz), hrz * ux - hrx * uz, hrx * hrx + hry * hry + hrz * hrz + l_ua * l_ua + 2.0 * l_ua * (hry * uy); ra, po = math.hypot(av, bv), n_ok * ARM_PACK_STRIDE
            ta[po], ta[po + 1], ta[po + 2], ta[po + 3], ta[po + 4], ta[po + 5], ta[po + 6], ta[po + 7], ta[po + 8], ta[po + 9], ta[po + 10], ta[po + 11] = np.float32(tabs - twin0), np.float32(av), np.float32(bv), np.float32(cv), np.float32(tilt), np.float32(dsh), np.float32(px), np.float32(py), np.float32(pz), np.float32(j), np.float32(math.sqrt(max(1e-12, cv - 2.0 * l_ua * ra))), np.float32(math.sqrt(max(1e-12, cv + 2.0 * l_ua * ra))); n_ok += 1
        glw[LOCW_SEG_OK_END + s] = np.float64(n_ok)
    return n_ok
@njit(nogil=True, cache=True)
def _arm_hmm_batch_cpu_njit(ll, k7_b, has_rm, rm, fk, bk, has_init, p_init, phi, ct, st, lp_rst, lh, fc):
    bsz, nb, kb = ll.shape; log_a, log_p, th_sm, sig_l, s_l, m_f, dr, df, dp = np.empty((bsz, nb, kb)), np.empty((bsz, nb, kb)), np.empty((bsz, nb)), np.empty((bsz, nb)), np.empty((bsz, nb)), np.empty((bsz, nb)), np.zeros(1, np.bool_), np.zeros((1, 1)), np.empty(1)
    for b in range(bsz): _arm_hmm_1d_core(ll[b], k7_b[b], has_rm, rm[b] if has_rm else dr, fk[b] if has_rm else df, bk[b] if has_rm else df, has_init, p_init[b] if has_init else dp, phi, ct, st, lp_rst, lh, fc, True, log_p[b], log_a[b], th_sm[b], sig_l[b], s_l[b], m_f[b])
    return log_p, log_a, th_sm, sig_l, s_l, m_f
def run_arm_circular_hmm_1d_batch(log_liks: np.ndarray, k7_step: np.ndarray, reset_masks: np.ndarray | None = None, reset_kernels: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None, log_p_init: np.ndarray | None = None, device: str = "cpu", dtype: str = "float64") -> dict[str, np.ndarray]:
    ll_in = np.asarray(log_liks, np.float64); sq = ll_in.ndim == 2; ll = ll_in[None, :, :] if sq else ll_in
    if ll.ndim != 3 or ll.shape[1] <= 0 or ll.shape[2] < 7: raise ValueError(f"Invalid log_liks shape {ll_in.shape}")
    bsz, nb, kb = ll.shape; n_st, k7 = max(nb - 1, 1), np.asarray(k7_step, np.float64)
    if k7.ndim not in (1, 2, 3): raise ValueError(f"Invalid k7_step shape {k7.shape}")
    k7_b = np.broadcast_to(k7[None, None, :] if k7.ndim == 1 else (k7[:, None, :] if k7.ndim == 2 else k7), (bsz, n_st, 7)).copy()
    rm_a = None if reset_masks is None else np.broadcast_to(np.asarray(reset_masks, np.bool_)[None, :] if np.ndim(reset_masks) == 1 else np.asarray(reset_masks, np.bool_), (bsz, max(nb - 1, 0))).copy()
    fk_a = bk_a = None
    if reset_kernels is not None:
        f0 = np.asarray(reset_kernels[0] if isinstance(reset_kernels, tuple) else reset_kernels, np.float64); fk_a = np.broadcast_to(f0[None] if f0.ndim == 2 else f0, (bsz, max(nb - 1, 0), kb)).copy()
        if isinstance(reset_kernels, tuple): b0 = np.asarray(reset_kernels[1], np.float64); bk_a = np.broadcast_to(b0[None] if b0.ndim == 2 else b0, (bsz, max(nb - 1, 0), kb)).copy()
        else: bk_a = fk_a[:, :, (-np.arange(kb, dtype=np.int64)) % kb].copy()
    if kb == ARM_HMM_K: phi, ct, st, lpr, lh, fc = ARM_HMM_PHI, ARM_HMM_COS, ARM_HMM_SIN, ARM_HMM_LP_RST, ARM_HMM_LOC_HALF_CELLS, ARM_HMM_FAR_CELLS
    else: dp = _TWO_PI / float(kb); phi = -math.pi + np.arange(kb, dtype=np.float64) * dp; ct, st = np.cos(phi), np.sin(phi); lp = -0.5 * (phi / (ARM_HMM_RST_PRIOR_SIG_DEG * DEG_TO_RAD)) ** 2; mx = float(np.max(lp)); lpr = lp - (mx + math.log(max(float(np.sum(np.exp(lp - mx))), 1e-300))); lh, fc = int(round((30.0 * DEG_TO_RAD) / dp)), int(math.floor((45.0 * DEG_TO_RAD) / dp))
    dev = str(device).strip().lower()
    if dev == "cpu":
        has_rm, has_in = rm_a is not None and fk_a is not None and bk_a is not None, log_p_init is not None
        pi = np.broadcast_to(np.asarray(log_p_init, np.float64), (bsz, kb)).copy() if has_in else np.empty((1, 1))
        out = dict(zip(("log_post", "log_alpha", "th_sm", "sig_loc", "s_loc", "m_far"), _arm_hmm_batch_cpu_njit(np.ascontiguousarray(ll), np.ascontiguousarray(k7_b), has_rm, rm_a if has_rm else np.zeros((1, 1), np.bool_), fk_a if has_rm else np.zeros((1, 1, 1)), bk_a if has_rm else np.zeros((1, 1, 1)), has_in, pi, phi, ct, st, lpr, lh, fc)))
    elif dev.startswith("cuda"):
        import torch  # strictly lazy GPU-only import
        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"): torch.backends.cudnn.allow_tf32 = False
        tdt, td = (torch.float64 if str(dtype).lower() in ("float64", "fp64", "double") else torch.float32), torch.device(device); mp, mr = (1e-300, 1e-12) if tdt == torch.float64 else (1e-37, 1e-6); unif, kp, su = -math.log(float(kb)), 1.0 - ARM_HMM_UNIF_SLIP, ARM_HMM_UNIF_SLIP / float(kb)
        with torch.no_grad():
            llt, k7t, phit, ctt, stt, lprt = (torch.as_tensor(x, device=td, dtype=tdt) for x in (ll, k7_b, phi, ct, st, lpr))
            ki, lo, bi = torch.arange(kb, device=td, dtype=torch.long), torch.arange(-lh, lh + 1, device=td, dtype=torch.long), torch.arange(bsz, device=td, dtype=torch.long); ci = (ki[:, None] - ki[None, :]) % kb
            rmt, fkt, bkt = (None if rm_a is None else torch.as_tensor(rm_a, device=td, dtype=torch.bool)), (None if fk_a is None else torch.as_tensor(fk_a, device=td, dtype=tdt)), (None if bk_a is None else torch.as_tensor(bk_a, device=td, dtype=tdt))
            def _nt(x): mx = x.max(-1, keepdim=True).values; b = ~torch.isfinite(mx); sx = torch.where(b, torch.zeros_like(x), x); return torch.where(b, torch.full_like(x, unif), sx - torch.logsumexp(sx, -1, keepdim=True))
            def _prob(lp): mx = lp.max(-1, keepdim=True).values; b = ~torch.isfinite(mx); p = torch.exp(torch.where(b, torch.zeros_like(lp), lp) - torch.where(b, torch.zeros_like(mx), torch.clamp(mx, min=-1e30))); return b, p / torch.clamp(p.sum(-1, keepdim=True), min=mp)
            def _c7(lp, k7r): b, p = _prob(lp); pp = torch.cat([p[:, kb - 3 : kb], p, p[:, :3]], -1); return torch.where(b, torch.full_like(lp, unif), _nt(torch.log(torch.clamp(kp * sum(k7r[:, i : i + 1] * pp[:, 6 - i : kb + 6 - i] for i in range(7)) + su, min=mp))))
            def _cf(lp, kr): b, p = _prob(lp); return torch.where(b, torch.full_like(lp, unif), _nt(torch.log(torch.clamp(torch.bmm(kr[:, ci], p.unsqueeze(-1)).squeeze(-1), min=mp))))
            lat = torch.empty((bsz, nb, kb), device=td, dtype=tdt); p0 = torch.full((bsz, kb), unif, device=td, dtype=tdt) if log_p_init is None else torch.as_tensor(np.broadcast_to(np.asarray(log_p_init, np.float64), (bsz, kb)).copy(), device=td, dtype=tdt); lat[:, 0, :] = _nt(p0 + llt[:, 0, :])
            for m in range(1, nb):
                pr = _c7(lat[:, m - 1], k7t[:, m - 1])
                if rmt is not None and fkt is not None and bool(rmt[:, m - 1].any().item()): ri = torch.nonzero(rmt[:, m - 1], as_tuple=False).squeeze(-1); pr[ri] = _nt(_cf(lat[ri, m - 1], fkt[ri, m - 1]) + lprt.unsqueeze(0))
                lat[:, m] = _nt(pr + llt[:, m])
            lpt, tht, lbt = torch.empty_like(lat), torch.empty((bsz, nb), device=td, dtype=tdt), torch.zeros((bsz, kb), device=td, dtype=tdt); sgt, slt, mft = torch.empty_like(tht), torch.empty_like(tht), torch.empty_like(tht)
            for m in range(nb - 1, -1, -1):
                lp = lat[:, m] + lbt; mxl, km = lp.max(-1); lm = mxl <= -1e30; km, mxl = torch.where(lm, torch.zeros_like(km), km), torch.where(lm, torch.full_like(mxl, -1e30), mxl)
                pu = torch.exp(lp - mxl.unsqueeze(-1)); se = torch.clamp(pu.sum(-1), min=mp); lse = mxl + torch.log(se); lpt[:, m] = lp - lse.unsqueeze(-1); li = (km.unsqueeze(-1) + lo.unsqueeze(0)) % kb
                pk = torch.gather(pu, -1, li) / se.unsqueeze(-1); sl, cl, sls = pk.sum(-1), (pk * ctt[li]).sum(-1), (pk * stt[li]).sum(-1); rh = torch.hypot(cl, sls)
                tht[:, m], rn = torch.where((sl > 0.1) & (rh > 1e-12), torch.atan2(sls, cl), phit[km]), torch.clamp(rh / torch.clamp(sl, min=1e-12), min=mr, max=1.0 - mr)
                sgt[:, m], slt[:, m] = torch.clamp(torch.sqrt(torch.clamp(-2.0 * torch.log(rn), min=0.0)) * RAD_TO_DEG, ARM_HMM_SIG_MIN_DEG, ARM_HMM_SIG_MAX_DEG), sl
                dc = torch.abs(ki.unsqueeze(0) - km.unsqueeze(-1)); mft[:, m] = (lp[bi, km] - lse) - (torch.where(torch.minimum(dc, kb - dc) > fc, lp, torch.full_like(lp, -1e30)).max(-1).values - lse)
                if m > 0:
                    bn = _c7(_nt(lbt + llt[:, m]), k7t[:, m - 1])
                    if rmt is not None and bkt is not None and bool(rmt[:, m - 1].any().item()): ri = torch.nonzero(rmt[:, m - 1], as_tuple=False).squeeze(-1); bn[ri] = _cf(_nt(lbt[ri] + llt[ri, m] + lprt.unsqueeze(0)), bkt[ri, m - 1])
                    lbt = bn
            out = {k: v.detach().cpu().numpy() for k, v in (("log_post", lpt), ("log_alpha", lat), ("th_sm", tht), ("sig_loc", sgt), ("s_loc", slt), ("m_far", mft))}
    else: raise ValueError(f"Unsupported device '{device}'")
    return {k: v[0] for k, v in out.items()} if sq else out
@njit(nogil=True, cache=True)
def _mnt_seg_find(ss, se, eps, nsegs, wi):
    for s in range(eps, nsegs):
        if ss[s] <= wi < se[s]: return s
    return -1
@njit(nogil=True, cache=True)
def _mnt_interp_yaw_impl(rt, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, wi, sseq, k): s = _mnt_seg_find(ss, se, eps, nsegs, wi); return _interp_grid_yaw_s(gtg, gv64, sgo[s], sgl[s], rt[(sseq + wi) & RING_MASK] - rt[(sseq + ss[s]) & RING_MASK], k) if s >= 0 else 0.0
@register_jitable
def _mnt_interp_yaw(rt, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, wi, sseq, k): return _mnt_interp_yaw_impl(rt, gtg, gv64, ss, se, sgo, sgl, np.int64(eps), np.int64(nsegs), np.int64(wi), np.int64(sseq), np.int64(k))
@njit(nogil=True, cache=True)
def _mnt_aligned_m3_impl(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, wi, sseq, k, out9):
    tmp = np.empty(9); _q3_to_mat3(rq3, ((sseq + wi) & RING_MASK) * 27 + k * 3, tmp, 0); th = _mnt_interp_yaw(rt, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, wi, sseq, k); c, s = math.cos(th), math.sin(th)
    for col in range(3): r0, r1, r2 = tmp[col], tmp[3 + col], tmp[6 + col]; out9[col], out9[3 + col], out9[6 + col] = c * r0 + s * r2, r1, -s * r0 + c * r2
@register_jitable
def _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, wi, sseq, k, out9): _mnt_aligned_m3_impl(rt, rq3, gtg, gv64, ss, se, sgo, sgl, np.int64(eps), np.int64(nsegs), np.int64(wi), np.int64(sseq), np.int64(k), out9)
@njit(nogil=True, cache=True)
def _mnt_obs_sharp3(rt, gtg, gd32, gb, ss, se, sgo, sgl, eps, nsegs, wi, sseq, k):
    s = _mnt_seg_find(ss, se, eps, nsegs, wi)
    if s < 0 or sgl[s] <= 0: return False
    gm = sgo[s] + _nearest_grid_local(gtg, sgo[s], sgl[s], rt[(sseq + wi) & RING_MASK] - rt[(sseq + ss[s]) & RING_MASK]); b, d = gm * GRID_BYTE_STRIDE + GB_OBSST, gm * GRID_DIAG32_STRIDE + GD_SIGSM
    return gb[b + 3] == OBS_OBSERVED and np.float64(gd32[d + 3]) <= 6.0 and gb[b + 4] == OBS_OBSERVED and np.float64(gd32[d + 4]) <= 6.0 and gb[b + k] == OBS_OBSERVED and np.float64(gd32[d + k]) <= 6.0
@njit(nogil=True, cache=True)
def _skew_omega3(ra, rb, body, i2d):
    a3, b3 = ra.reshape((3, 3)), rb.reshape((3, 3)); m = np.dot(a3.T, b3) if body else np.dot(b3, a3.T)
    return (m[2, 1] - m[1, 2]) * i2d, (m[0, 2] - m[2, 0]) * i2d, (m[1, 0] - m[0, 1]) * i2d
@njit(nogil=True, cache=True)
def _mnt_world_omega(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff, eseq0, sseq, i, k, out3, oo):
    if i <= 0: out3[oo : oo + 3] = 0.0; return False
    dt = rt[(eseq0 + i) & RING_MASK] - rt[(eseq0 + i - 1) & RING_MASK]
    if dt <= 1e-4 or dt > 0.12: out3[oo : oo + 3] = 0.0; return False
    rc, rd = np.empty(9), np.empty(9); _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i - 1, sseq, k, rc); _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, k, rd)
    out3[oo], out3[oo + 1], out3[oo + 2] = _skew_omega3(rc, rd, False, 0.5 / dt); return True
@njit(nogil=True, cache=True)
def _mnt_cauchy_pool(obs, base, n_obs):
    if n_obs <= 0: return 0.0
    sw = cw = 0.0; ms, isc = 1.5 * DEG_TO_RAD, 1.0 / (6.0 * DEG_TO_RAD)
    for i in range(n_obs): th, sg = obs[base + i * 3 + 1], max(obs[base + i * 3 + 2], ms); w0 = 1.0 / (sg * sg); sw += w0 * math.sin(th); cw += w0 * math.cos(th)
    mu = math.atan2(sw, cw) if (sw * sw + cw * cw) > 1e-12 else 0.0
    for _ in range(12):
        num = den = 0.0
        for i in range(n_obs): th, sg = obs[base + i * 3 + 1], max(obs[base + i * 3 + 2], ms); res = wrap_rad(th - mu); wc = (1.0 / (sg * sg)) / (1.0 + (res * isc) ** 2); num += wc * res; den += wc
        if den <= 1e-12: break
        mu = wrap_rad(mu + num / den)
    return mu
@njit(nogil=True, cache=True)
def _mnt_ramp_db(m_raw, db_deg, w_deg): ad = abs(m_raw * RAD_TO_DEG); return 0.0 if ad <= db_deg else (m_raw if ad >= db_deg + w_deg else math.copysign(ad * ((ad - db_deg) / w_deg) * DEG_TO_RAD, m_raw))
@njit(nogil=True, cache=True)
def _mnt_commit_slot(k, ok, mc, nu, nxu, f_sc, use_mp, smc, sms, smf, omd, omf, exc, exs, exf):
    if ok:
        fw, fe = nu * 0.20 * f_sc, nxu * 0.20 * f_sc; cpr, spr, fpr = (smc[k], sms[k], smf[k]) if use_mp else (0.0, 0.0, 0.0)
        ft = fpr + fw; omf[k], omd[k] = ft, (math.atan2(spr + fw * math.sin(mc), cpr + fw * math.cos(mc)) * RAD_TO_DEG if ft > 1e-6 else 0.0)
        if fe > 1e-6: exf[k], exc[k], exs[k] = fe, fe * math.cos(mc), fe * math.sin(mc)
    elif use_mp and smf[k] > 1e-6: omf[k], omd[k] = smf[k], math.atan2(sms[k], smc[k]) * RAD_TO_DEG
@njit(nogil=True, cache=True)
def _scatter_svd2d(xs, zs, n, mx, mz):
    sxx = sxz = szz = 0.0
    for q in range(n): dx, dz = xs[q] - mx, zs[q] - mz; sxx += dx * dx; sxz += dx * dz; szz += dz * dz
    return _svd2x2_mount(sxx, sxz, szz)
@njit(nogil=True, cache=True)
def _mnt_pair_yaw_deg(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, wi, sseq, k0, k1, r0, r1):
    _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, wi, sseq, k0, r0); _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, wi, sseq, k1, r1)
    return wrap_deg((vertical_yaw_rad_from_mat3(r1, 0) - vertical_yaw_rad_from_mat3(r0, 0)) * RAD_TO_DEG)
@njit(nogil=True, cache=True)
def _mnt_run_epoch_njit(rt, racc, rq3, rhp, rhq, rfl, sfl, sup, ss, se, sgo, sgl, sdtm, gtg, gobs, gv64, gd32, gb, ffwd, ft, fx, ta, tb, hahf, smc, sms, smf, eps, nsegs, sseq, use_mp, m6, stand_y, exp_bh, omd, omf, exc, exs, exf):
    omd[:7] = omf[:7] = exc[:7] = exs[:7] = exf[:7] = 0.0
    if eps >= nsegs: return 0
    eoff = ss[eps]; ns = se[nsegs - 1] - eoff
    if ns < 25: return 0
    eseq0, dtm, tau3, dm = sseq + eoff, sdtm[eps], 1.0 / (_TWO_PI * 3.0), np.empty(1, np.int16); t0 = rt[eseq0 & RING_MASK]
    for ax in range(3):
        for i in range(ns): ffwd[i] = np.float64(rhp[((eseq0 + i) & RING_MASK) * 3 + ax])
        _zp_filtfilt_1ch(rt, eseq0, ns, dtm, tau3, Z_BUTTER, GAP_RESET_S, ffwd, ft, fx, dm, 0, False, 8)
        for i in range(ns): ta[i * 3 + ax] = np.float32(ffwd[i])
    c2e, s2e = np.empty(ns), np.empty(ns)
    for i in range(ns): th2 = _mnt_interp_yaw(rt, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, 2); c2e[i], s2e[i], tb[i] = math.cos(th2), math.sin(th2), np.float32(0.0)
    for ax in range(2):
        for i in range(ns): ri = ((eseq0 + i) & RING_MASK) * 27 + 6; ax0, az0 = np.float64(racc[ri]), np.float64(racc[ri + 2]); ffwd[i] = (c2e[i] * ax0 + s2e[i] * az0) if ax == 0 else (-s2e[i] * ax0 + c2e[i] * az0)
        _zp_svf4_1ch(rt, eseq0, ns, dtm, SVF4_FC_HZ, GAP_RESET_S, ffwd, ft, fx)
        for i in range(ns): tb[i] = np.float32(np.float64(tb[i]) + ffwd[i] * ffwd[i])
    for i in range(ns): ffwd[i] = math.sqrt(max(0.0, np.float64(tb[i])))
    _ema_fwd_bwd_inplace(rt, eseq0, ns, 0.35, ffwd, fx)
    for i in range(ns): tb[i], ffwd[i] = np.float32(ffwd[i]), np.float64(racc[((eseq0 + i) & RING_MASK) * 27 + 7])
    _zp_svf4_1ch(rt, eseq0, ns, dtm, SVF4_FC_HZ, GAP_RESET_S, ffwd, ft, fx); ffwd[:ns] = np.abs(ffwd[:ns])
    req_all, r9, st_up, n_sty, s_sty, trel, hip_y = (0x7D if m6 else 0x7F), np.empty(9), np.zeros(ns, np.uint8), 0, 0.0, np.empty(ns), np.empty(ns)
    for i in range(ns):
        ri = (eseq0 + i) & RING_MASK; trel[i] = rt[ri] - t0; _q3_to_mat3(rhq, ri * 3, r9, 0); ta[MNT_HY_OFF + i] = np.float32(hmd_yaw_rad_from_mat3(r9, 0)); _q3_to_mat3(rq3, ri * 27, r9, 0); hip_y[i] = vertical_yaw_rad_from_mat3(r9, 0); fl, flr = sfl[eoff + i], rfl[ri]
        px, py, pz = np.float64(ta[i * 3]), np.float64(ta[i * 3 + 1]), np.float64(ta[i * 3 + 2]); ok = (fl & _SFLAG_NON_STAND) == 0 and (flr & RFLAG_NAT_OK) != 0 and (flr & RFLAG_PAUSE) == 0 and (flr & req_all) == req_all and (px * px + py * py + pz * pz > 1e-6) and py > 0.80
        if ok:
            ub = (eoff + i) * 7
            for k in range(7):
                if (not (m6 and k == 1)) and sup[ub + k] * INV_I16 <= 0.86: ok = False; break
        if ok and i > 0:
            rp = (eseq0 + i - 1) & RING_MASK; dt = rt[ri] - rt[rp]
            if 1e-4 < dt <= 0.12:
                for k in range(7):
                    if (not (m6 and k == 1)) and _q3_ang_deg(rq3, rp * 27 + k * 3, ri * 27 + k * 3) / dt >= 60.0: ok = False; break
        if ok: st_up[i] = 1; n_sty += 1; s_sty += py; sfl[eoff + i] = fl | SFLAG_STRICT_UP
        else: sfl[eoff + i] = fl & (~SFLAG_STRICT_UP & 0xFF)
    ys_ref, bh, last_u, next_u = ((s_sty / n_sty) if n_sty >= 15 else max(0.85, stand_y)), min(2.20, max(1.00, exp_bh)), -1e9, 1e9
    for i in range(ns):
        tb[MNT_HRAT_OFF + i] = np.float32(1.0 - (ys_ref - np.float64(ta[i * 3 + 1])) / bh)
        if st_up[i] != 0: last_u = trel[i]
        tb[MNT_DISTUP_OFF + i] = np.float32(trel[i] - last_u)
    for i in range(ns - 1, -1, -1):
        if st_up[i] != 0: next_u = trel[i]
        tb[MNT_DISTUP_OFF + i] = np.float32(min(np.float64(tb[MNT_DISTUP_OFF + i]), next_u - trel[i]))
    hl = max(1, int(math.floor(0.20 / max(dtm, 1e-3) + 0.5))); hmd_tr, hip_tr, soft_m, st_c, st_l, st_r = np.empty(ns), np.empty(ns), np.zeros(ns, np.uint8), np.zeros(ns, np.uint8), np.zeros(ns, np.uint8), np.zeros(ns, np.uint8)
    for i in range(ns):
        i0, i1 = max(0, i - hl), min(ns - 1, i + hl); dtv = rt[(eseq0 + i1) & RING_MASK] - rt[(eseq0 + i0) & RING_MASK]
        if dtv >= 0.15: idv = 1.0 / dtv; vx, vy, vz = (np.float64(ta[i1 * 3]) - np.float64(ta[i0 * 3])) * idv, (np.float64(ta[i1 * 3 + 1]) - np.float64(ta[i0 * 3 + 1])) * idv, (np.float64(ta[i1 * 3 + 2]) - np.float64(ta[i0 * 3 + 2])) * idv; spd, wd, ht, pt = math.hypot(vx, vz), math.atan2(-vx, -vz), abs(wrap_rad(np.float64(ta[MNT_HY_OFF + i1]) - np.float64(ta[MNT_HY_OFF + i0])) * RAD_TO_DEG * idv), abs(wrap_rad(hip_y[i1] - hip_y[i0]) * RAD_TO_DEG * idv)
        else: spd = wd = vy = 0.0; ht = pt = 999.0
        ta[MNT_SPD_OFF + i], ta[MNT_WDIR_OFF + i], hahf[i], hmd_tr[i], hip_tr[i] = np.float32(spd), np.float32(wd), np.float32(vy), ht, pt; fl, flr, ub = sfl[eoff + i], rfl[(eseq0 + i) & RING_MASK], (eoff + i) * 7
        bok = (fl & _SFLAG_NON_STAND) == 0 and (flr & RFLAG_NAT_OK) != 0 and (flr & RFLAG_PAUSE) == 0
        if bok and np.float64(ta[MNT_SPD_OFF + i]) >= 0.38 and ht <= 26.0: soft_m[i] = 1
        if bok and (flr & 5) == 5 and np.float64(tb[MNT_HRAT_OFF + i]) >= 0.80 and -0.15 <= np.float64(hahf[i]) <= 0.25 and 0.12 <= np.float64(tb[i]) <= 1.35 and ffwd[i] <= 2.8 and np.float64(ta[MNT_SPD_OFF + i]) >= 0.48 and ht <= 26.0 and pt <= 34.0 and sup[ub] * INV_I16 >= 0.80 and sup[ub + 2] * INV_I16 >= 0.78:
            dw = abs(wrap_deg((np.float64(ta[MNT_WDIR_OFF + i]) - np.float64(ta[MNT_HY_OFF + i])) * RAD_TO_DEG))
            if dw <= 16.0 or dw >= 164.0: st_c[i] = 1
            if dw <= 16.0:
                if (flr & 8) != 0 and sup[ub + 3] * INV_I16 >= 0.58: st_l[i] = 1
                if (flr & 16) != 0 and sup[ub + 4] * INV_I16 >= 0.58: st_r[i] = 1
    for z in range(3):
        do, sm = (MNT_BOUTC_OFF, st_c) if z == 0 else ((MNT_BOUTZ0_OFF, st_l) if z == 1 else (MNT_BOUTZ1_OFF, st_r)); tb[do : do + ns] = np.float32(0.0); ir = 0
        while ir < ns:
            if sm[ir] == 0: ir += 1; continue
            jr, ga, lt = ir, 0.0, ir
            while jr < ns and ga <= 0.25 and (sm[jr] != 0 or soft_m[jr] != 0):
                if sm[jr] != 0: lt, ga = jr, 0.0
                elif jr > ir: ga += min(0.25, max(0.0, rt[(eseq0 + jr) & RING_MASK] - rt[(eseq0 + jr - 1) & RING_MASK]))
                jr += 1
            tb[do + ir : do + lt + 1] = np.float32(rt[(eseq0 + lt) & RING_MASK] - rt[(eseq0 + ir) & RING_MASK]); ir = max(jr, lt + 1)
    f_sc, n_tk, lim30, nb_min = (1.0 / 0.20) / ((3.5 * DEG_TO_RAD) ** 2), min(1501, int(trel[ns - 1] / 0.20) + 1), 30.0 * DEG_TO_RAD, max(14, int(math.floor(0.70 / max(dtm, 1e-3) + 0.5)))
    ci_t, a0_t, a1_t, b0_t, b1_t = np.empty(n_tk, np.int32), np.empty(n_tk, np.int32), np.empty(n_tk, np.int32), np.empty(n_tk, np.int32), np.empty(n_tk, np.int32)
    for ti in range(n_tk): tc = ti * 0.20; ci_t[ti], a0_t[ti], a1_t[ti], b0_t[ti], b1_t[ti] = min(ns - 1, int(np.searchsorted(trel, tc, side="left"))), min(ns - 1, int(np.searchsorted(trel, tc - 1.25, side="left"))), int(np.searchsorted(trel, tc + 1.25, side="right")), min(ns - 1, int(np.searchsorted(trel, tc - 1.50, side="left"))), int(np.searchsorted(trel, tc + 1.50, side="right"))
    cue_a_ok, r_hp, r_ch, r_k, om6, a_oy, a_rk1, a_rk7 = np.zeros((3, ns), np.uint8), np.empty(9), np.empty(9), np.empty(9), np.empty(6), np.zeros((3, ns)), np.zeros((3, ns)), np.zeros((3, ns))
    for k in range(3):
        if m6 and k == 1: continue
        thc, laz, reqk = (COS_20_DEG if k == 2 else COS_25_DEG), (22.0 if k == 1 else 12.0), req_all | (1 << k)
        for i in range(ns):
            fl, ri = sfl[eoff + i], (eseq0 + i) & RING_MASK; flr, hr, ub = rfl[ri], np.float64(tb[MNT_HRAT_OFF + i]), (eoff + i) * 7
            if (fl & _SFLAG_NON_STAND) != 0 or (flr & RFLAG_NAT_OK) == 0 or (flr & RFLAG_PAUSE) != 0 or (flr & reqk) != reqk or np.float64(tb[MNT_DISTUP_OFF + i]) > 5.0 or hr < 0.52 or hr > 0.87 or hmd_tr[i] > 35.0 or hip_tr[i] > 40.0 or sup[ub + 5] * INV_I16 <= 0.84 or sup[ub + 6] * INV_I16 <= 0.84 or sup[ub + 3] * INV_I16 <= 0.45 or sup[ub + 4] * INV_I16 <= 0.45: continue
            ry0, ry1, ry2, ryk = sup[ub] * INV_I16, sup[ub + 1] * INV_I16, sup[ub + 2] * INV_I16, sup[ub + k] * INV_I16
            if ry0 >= COS_25_DEG or ((not m6) and ry1 >= COS_25_DEG) or ry2 >= COS_20_DEG or ryk <= COS_82_DEG or ryk >= thc: continue
            if i > 0:
                rp = (eseq0 + i - 1) & RING_MASK; dt = rt[ri] - rt[rp]
                if 1e-4 < dt <= 0.12 and _q3_ang_deg(rq3, rp * 27 + k * 3, ri * 27 + k * 3) / dt > 150.0: continue
            if _mnt_world_omega(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff, eseq0, sseq, i, k, om6, 0):
                nb1, bst = ((2 if m6 else 1) if k == 0 else (0 if k == 1 else (0 if m6 else 1))), 1e9
                if _mnt_world_omega(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff, eseq0, sseq, i, nb1, om6, 3): bst = _dist3(om6[0], om6[1], om6[2], om6[3], om6[4], om6[5]) * RAD_TO_DEG
                if k == 1 and (not m6) and _mnt_world_omega(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff, eseq0, sseq, i, 2, om6, 3): bst = min(bst, _dist3(om6[0], om6[1], om6[2], om6[3], om6[4], om6[5]) * RAD_TO_DEG)
                if 55.0 < bst < 1e8: continue
            hy = np.float64(ta[MNT_HY_OFF + i]); _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, 0, r_hp); _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, 2, r_ch)
            az_hp, az_ch = math.atan2(-r_hp[1], -r_hp[7]), math.atan2(-r_ch[1], -r_ch[7])
            if abs(wrap_deg((az_ch - az_hp) * RAD_TO_DEG)) > 12.0 or abs(wrap_deg((az_ch - hy) * RAD_TO_DEG)) > 12.0: continue
            if k == 1: _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, 1, r_k); rk = r_k
            else: rk = r_hp if k == 0 else r_ch
            if abs(wrap_deg((math.atan2(-rk[1], -rk[7]) - hy) * RAD_TO_DEG)) <= laz: cue_a_ok[k, i], a_oy[k, i], a_rk1[k, i], a_rk7[k, i] = 1, vertical_yaw_rad_from_mat3(rk, 0), rk[1], rk[7]
    htx, htz, hsx, hsz, sbuf, cue_cb, req_c = np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(HUBER_CAP), np.empty(SORT_BUF_CAP), 4600, (0x1D if m6 else 0x1F)
    for k in range(3):
        if m6 and k == 1: continue
        na = nc = nxa = nxc = 0
        for ti in range(n_tk):
            tc, ci, a0, a1 = ti * 0.20, ci_t[ti], a0_t[ti], a1_t[ti]; is_ex = (sfl[eoff + ci] & SFLAG_EXIT_SLICE) != 0
            if (a1 - a0) >= 4 and cue_a_ok[k, ci] != 0:
                sxx = sxz = szz = sx_ = sz_ = ssn = 0.0; cnt = 0
                for i in range(a0, a1):
                    if cue_a_ok[k, i] == 0: continue
                    co, so = math.cos(-a_oy[k, i]), math.sin(-a_oy[k, i]); vx, vz = co * a_rk1[k, i] + so * a_rk7[k, i], -so * a_rk1[k, i] + co * a_rk7[k, i]
                    sxx += vx * vx; sxz += vx * vz; szz += vz * vz; sx_ += vx; sz_ += vz; ryk = sup[(eoff + i) * 7 + k] * INV_I16; ssn += math.sqrt(max(1e-4, 1.0 - ryk * ryk)); cnt += 1
                if cnt >= 4:
                    vx, vz, pl, _ = _svd2x2_mount(sxx, sxz, szz); mx, mz = sx_ / cnt, sz_ / cnt
                    if mx * vx + mz * vz < 0.0: vx, vz = -vx, -vz
                    if pl >= 2.5 and math.hypot(mx, mz) >= 0.20:
                        ma = math.atan2(vx, -vz)
                        if abs(ma) <= 40.0 * DEG_TO_RAD and na < 1500: msn = ssn / cnt; gobs[na * 3], gobs[na * 3 + 1], gobs[na * 3 + 2] = tc, ma, ((2.0 if msn >= 0.5 else 3.0) * DEG_TO_RAD) / max(msn, 0.40); na += 1; nxa += 1 if is_ex else 0
            if np.float64(tb[MNT_BOUTC_OFF + ci]) >= 0.80 and st_c[ci] != 0 and (b1_t[ti] - b0_t[ti]) >= nb_min and _mnt_obs_sharp3(rt, gtg, gd32, gb, ss, se, sgo, sgl, eps, nsegs, eoff + ci, sseq, k):
                nl_ = nd_ = 0; slx = slz = srx = srz = 0.0
                for i in range(b0_t[ti], b1_t[ti]):
                    if st_c[i] == 0 or (rfl[(eseq0 + i) & RING_MASK] & req_c) != req_c or not _mnt_obs_sharp3(rt, gtg, gd32, gb, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, k): continue
                    hy = np.float64(ta[MNT_HY_OFF + i]); ch, sh = math.cos(-hy), math.sin(-hy); _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, 3, r_hp); _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, 4, r_ch)
                    if nl_ < HUBER_CAP: lx, lz, rx, rz = ch * r_hp[1] + sh * r_hp[7], -sh * r_hp[1] + ch * r_hp[7], ch * r_ch[1] + sh * r_ch[7], -sh * r_ch[1] + ch * r_ch[7]; htx[nl_], htz[nl_], hsx[nl_], hsz[nl_] = lx, lz, rx, rz; slx += lx; slz += lz; srx += rx; srz += rz; nl_ += 1
                    _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, k, r_k)
                    if nd_ < SORT_BUF_CAP: sbuf[nd_] = wrap_rad(vertical_yaw_rad_from_mat3(r_k, 0) - hy); nd_ += 1
                if nl_ >= nb_min and nd_ >= nb_min:
                    lvx, lvz, lpv, ll1 = _scatter_svd2d(htx, htz, nl_, slx / nl_, slz / nl_); rvx, rvz, rpv, rl1 = _scatter_svd2d(hsx, hsz, nl_, srx / nl_, srz / nl_)
                    if lvz > 0.0: lvx, lvz = -lvx, -lvz
                    if rvz > 0.0: rvx, rvz = -rvx, -rvz
                    al, ar = (math.atan2(-lvx, -lvz) if (lpv >= 2.2 and ll1 >= 0.05) else 999.0), (math.atan2(-rvx, -rvz) if (rpv >= 2.2 and rl1 >= 0.05) else 999.0)
                    if abs(al * RAD_TO_DEG) <= 22.0 and abs(ar * RAD_TO_DEG) <= 22.0 and abs(wrap_deg((al - ar) * RAD_TO_DEG)) <= 12.0:
                        mc = wrap_rad(_median_inplace_njit(sbuf, nd_) - 0.5 * (al + ar))
                        if abs(mc) <= 40.0 * DEG_TO_RAD and nc < 1500: gobs[cue_cb + nc * 3], gobs[cue_cb + nc * 3 + 1], gobs[cue_cb + nc * 3 + 2] = tc, mc, 4.5 * DEG_TO_RAD; nc += 1; nxc += 1 if is_ex else 0
        ok_a, ok_c = na >= 3 and (na * 0.20 >= 0.60), nc >= 10 and (nc * 0.20 >= 2.00)
        if ok_a or ok_c:
            if ok_a and ok_c: gobs[na * 3 : (na + nc) * 3] = gobs[cue_cb : cue_cb + nc * 3]; pb, nu, nxu = 0, na + nc, nxa + nxc
            else: pb, nu, nxu = (0, na, nxa) if ok_a else (cue_cb, nc, nxc)
            _mnt_commit_slot(k, True, min(lim30, max(-lim30, _mnt_cauchy_pool(gobs, pb, nu))), nu, nxu, f_sc, use_mp, smc, sms, smf, omd, omf, exc, exs, exf)
        else: _mnt_commit_slot(k, False, 0.0, 0, 0, f_sc, use_mp, smc, sms, smf, omd, omf, exc, exs, exf)
    for z in range(2):
        th_k, sh_k, bo, st_m = (3, 5, MNT_BOUTZ0_OFF, st_l) if z == 0 else (4, 6, MNT_BOUTZ1_OFF, st_r); nth = nsh = nxth = nxsh = 0
        for ti in range(n_tk):
            ci, b0, b1 = ci_t[ti], b0_t[ti], b1_t[ti]
            if np.float64(tb[bo + ci]) < 0.80 or st_m[ci] == 0 or (b1 - b0) < nb_min: continue
            tc, is_ex, csh, wdc = ti * 0.20, (sfl[eoff + ci] & SFLAG_EXIT_SLICE) != 0, ((rfl[(eseq0 + ci) & RING_MASK] & (1 << sh_k)) != 0 and (sup[(eoff + ci) * 7 + sh_k] * INV_I16 >= 0.65)), np.float64(ta[MNT_WDIR_OFF + ci])
            rxd, rzd, is_, msk, w_th, w_sh, o4 = math.cos(wdc), -math.sin(wdc), max(b0, 1), 0, 999.0, 999.0, np.zeros(4)
            for li in range(2):
                k, is_t = (th_k if li == 0 else sh_k), (li == 0)
                if (not is_t) and (not csh): continue
                cnt = lsg = rev = 0; sxx = sxz = szz = wy2 = wsx = wsz = wsxz = svx = svz = 0.0
                for i in range(is_, b1):
                    if st_m[i] == 0 or ((not is_t) and ((rfl[(eseq0 + i) & RING_MASK] & (1 << sh_k)) == 0 or sup[(eoff + i) * 7 + sh_k] * INV_I16 < 0.65)): continue
                    dt = min(0.25, max(1e-3, rt[(eseq0 + i) & RING_MASK] - rt[(eseq0 + i - 1) & RING_MASK]))
                    if dt > 0.12: continue
                    _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i - 1, sseq, k, r_hp); _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + i, sseq, k, r_ch); idt = 1.0 / dt
                    omx, omy, omz = _skew_omega3(r_hp, r_ch, True, 0.5 * idt)
                    if math.sqrt(omx * omx + omy * omy + omz * omz) * RAD_TO_DEG > 520.0: continue
                    if is_t and abs(omx) >= 0.35: sg = 1 if omx > 0.0 else -1; rev += 1 if (lsg != 0 and sg != lsg) else 0; lsg = sg
                    sxx += omx * omx; sxz += omx * omz; szz += omz * omz; wy2 += omy * omy; dux, duy, duz = (r_ch[1] - r_hp[1]) * idt, (r_ch[4] - r_hp[4]) * idt, (r_ch[7] - r_hp[7]) * idt
                    swx, swz = r_hp[4] * duz - r_hp[7] * duy, r_hp[1] * duy - r_hp[4] * dux; wsx += swx * swx; wsxz += swx * swz; wsz += swz * swz
                    oy = vertical_yaw_rad_from_mat3(r_ch, 0); co, so = math.cos(-oy), math.sin(-oy); vox, voz = co * r_ch[1] + so * r_ch[7], -so * r_ch[1] + co * r_ch[7]
                    if cnt < HUBER_CAP: htx[cnt], htz[cnt] = vox, voz
                    svx += vox; svz += voz; cnt += 1
                if cnt < nb_min or (is_t and rev < 1):
                    if is_t: msk = 0; break
                    continue
                ic = 1.0 / cnt; vx, vz, plo, l1o = _svd2x2_mount(sxx * ic, sxz * ic, szz * ic)
                if vx < 0.0: vx, vz = -vx, -vz
                l1s = math.sqrt(max(0.0, l1o))
                if plo < SQRT_4P5 or l1s < (0.95 if is_t else 1.25) or math.sqrt(max(0.0, wy2 * ic)) / max(l1s, 1e-6) > (1.35 if is_t else 0.55): continue
                aom = math.atan2(vz, vx); ux, uz, plv, _ = _scatter_svd2d(htx, htz, min(cnt, HUBER_CAP), svx * ic, svz * ic)
                if ux * math.sin(aom) + uz * (-math.cos(aom)) < 0.0: ux, uz = -ux, -uz
                av = math.atan2(ux, -uz); mr = wrap_rad(0.70 * aom + 0.30 * av)
                if plv < 2.2 or abs(wrap_deg((av - aom) * RAD_TO_DEG)) > 12.0 or abs(mr) > 40.0 * DEG_TO_RAD: continue
                wvx, wvz, _, _ = _svd2x2_mount(wsx * ic, wsxz * ic, wsz * ic)
                if wvx * rxd + wvz * rzd < 0.0: wvx, wvz = -wvx, -wvz
                wa, sb = math.atan2(wvz, wvx), (3.8 * DEG_TO_RAD) * math.sqrt(6.0 / min(plo * plo, 25.0))
                if is_t: w_th, o4[0], o4[1], msk = wa, mr, sb, msk | 1
                else: w_sh, o4[2], o4[3], msk = wa, mr, sb, msk | 2
            if (msk & 2) != 0 and (w_th > 100.0 or abs(wrap_deg((w_sh - w_th) * RAD_TO_DEG)) > 14.0): msk &= 1
            if (msk & 1) != 0 and nth < 1500: gobs[nth * 3], gobs[nth * 3 + 1], gobs[nth * 3 + 2] = tc, o4[0], o4[1]; nth += 1; nxth += 1 if is_ex else 0
            if (msk & 2) != 0 and nsh < 1500: gobs[cue_cb + nsh * 3], gobs[cue_cb + nsh * 3 + 1], gobs[cue_cb + nsh * 3 + 2] = tc, o4[2], o4[3]; nsh += 1; nxsh += 1 if is_ex else 0
        ok_r, mt = False, 0.0
        if nth >= 10 and nth * 0.20 >= 2.00:
            mt = min(lim30, max(-lim30, _mnt_ramp_db(_mnt_cauchy_pool(gobs, 0, nth), 5.5, 4.0))); ok_r = abs(mt * RAD_TO_DEG) <= 5.5
            if not ok_r:
                cm, sm_, nfl, stp, ii = math.cos(-mt), math.sin(-mt), 0, max(1, ns // SORT_BUF_CAP), 0
                while ii < ns and nfl < SORT_BUF_CAP:
                    if (sfl[eoff + ii] & _SFLAG_NON_STAND) == 0:
                        _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + ii, sseq, th_k, r_hp); _mnt_aligned_m3(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + ii, sseq, sh_k, r_ch)
                        r01, r11, r21 = r_hp[0] * r_ch[1] + r_hp[3] * r_ch[4] + r_hp[6] * r_ch[7], r_hp[1] * r_ch[1] + r_hp[4] * r_ch[4] + r_hp[7] * r_ch[7], r_hp[2] * r_ch[1] + r_hp[5] * r_ch[4] + r_hp[8] * r_ch[7]
                        if abs(math.atan2(-r21, r11) * RAD_TO_DEG) > 22.0: sbuf[nfl], htx[nfl] = abs(math.atan2(r01, r11) * RAD_TO_DEG), abs(math.atan2(cm * r01 - sm_ * r21, r11) * RAD_TO_DEG); nfl += 1
                    ii += stp
                ok_r = True if nfl < 15 else (_median_inplace_njit(htx, nfl) <= _median_inplace_njit(sbuf, nfl) + 2.0)
        _mnt_commit_slot(th_k, ok_r, mt, nth, nxth, f_sc, use_mp, smc, sms, smf, omd, omf, exc, exs, exf)
        ok_s, ms_ = False, 0.0
        if nsh >= 10 and nsh * 0.20 >= 2.00:
            ms_ = min(lim30, max(-lim30, _mnt_ramp_db(_mnt_cauchy_pool(gobs, cue_cb, nsh), 10.0, 4.0))); ok_s = abs(ms_ * RAD_TO_DEG) <= 5.0
            if not ok_s:
                nst, stp, ii = 0, max(1, ns // SORT_BUF_CAP), 0
                while ii < ns and nst < SORT_BUF_CAP:
                    if (sfl[eoff + ii] & _SFLAG_NON_STAND) == 0:
                        ri = (eseq0 + ii) & RING_MASK; flr, mu_ = rfl[ri], 0.0
                        if (flr & RFLAG_NAT_OK) != 0 and (flr & RFLAG_PAUSE) == 0 and (flr & req_all) == req_all:
                            mu_, ub = 1.0, (eoff + ii) * 7
                            for k in range(7):
                                if not (m6 and k == 1): mu_ = min(mu_, sup[ub + k] * INV_I16)
                        ist = mu_ > 0.94
                        if ist and ii > 0: rp = (eseq0 + ii - 1) & RING_MASK; dt = rt[ri] - rt[rp]; ist = not (1e-4 < dt <= 0.12 and (_q3_ang_deg(rq3, rp * 27 + th_k * 3, ri * 27 + th_k * 3) / dt >= 40.0 or _q3_ang_deg(rq3, rp * 27 + sh_k * 3, ri * 27 + sh_k * 3) / dt >= 40.0))
                        if ist: sbuf[nst] = _mnt_pair_yaw_deg(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + ii, sseq, th_k, sh_k, r_hp, r_ch); nst += 1
                    ii += stp
                nwk, ws_, wi = 0, max(1, nsh // HUBER_CAP), 0
                while wi < nsh and nwk < HUBER_CAP:
                    ci = min(ns - 1, int(np.searchsorted(trel, gobs[cue_cb + wi * 3], side="left")))
                    if (sfl[eoff + ci] & _SFLAG_NON_STAND) == 0: htx[nwk] = _mnt_pair_yaw_deg(rt, rq3, gtg, gv64, ss, se, sgo, sgl, eps, nsegs, eoff + ci, sseq, th_k, sh_k, r_hp, r_ch); nwk += 1
                    wi += ws_
                ok_s = True if (nst < 10 or nwk < 8) else (abs(wrap_deg(_median_inplace_njit(htx, nwk) - _median_inplace_njit(sbuf, nst))) <= 6.5)
        _mnt_commit_slot(sh_k, ok_s, ms_, nsh, nxsh, f_sc, use_mp, smc, sms, smf, omd, omf, exc, exs, exf)
    return 1
@njit(nogil=True, cache=True)
def _is_slot_active_njit(k: int, mode6t: bool, has_l: bool, has_r: bool) -> bool:
    if k == 1:
        return not mode6t
    if k == 7:
        return has_l
    if k == 8:
        return has_r
    return True


@njit(nogil=True, cache=True)
def _update_u_nom_njit(ing_f64: np.ndarray) -> None:
    wh = 0.5 * ing_f64[ING_BONES + BONE_HIPS_W]
    ws = 0.5 * ing_f64[ING_BONES + BONE_SH_W]
    lch = max(0.10, ing_f64[ING_BONES + BONE_L_CH])
    lwa = max(0.05, ing_f64[ING_BONES + BONE_WAIST_LEN])
    lhp = max(0.02, ing_f64[ING_BONES + BONE_HIP_LEN])
    lth = max(0.10, ing_f64[ING_BONES + BONE_ULEG_LEN])
    lsn = max(0.10, ing_f64[ING_BONES + BONE_LLEG_LEN])
    lua = max(0.10, ing_f64[ING_BONES + BONE_UARM_LEN])
    o = ING_U_NOM
    ing_f64[o + 0] = 0.0; ing_f64[o + 1] = 0.032; ing_f64[o + 2] = -0.032
    ing_f64[o + 3] = 0.0; ing_f64[o + 4] = -0.062; ing_f64[o + 5] = -0.025
    ing_f64[o + 6] = 0.0; ing_f64[o + 7] = 0.5 * lwa; ing_f64[o + 8] = -0.055
    ing_f64[o + 9] = 0.0; ing_f64[o + 10] = -0.5 * lch; ing_f64[o + 11] = 0.115
    ing_f64[o + 12] = -0.9 * wh; ing_f64[o + 13] = -0.065; ing_f64[o + 14] = -0.105
    ing_f64[o + 15] = -0.015; ing_f64[o + 16] = 0.65 * lth; ing_f64[o + 17] = 0.040
    ing_f64[o + 18] = 0.9 * wh; ing_f64[o + 19] = -0.065; ing_f64[o + 20] = -0.105
    ing_f64[o + 21] = 0.015; ing_f64[o + 22] = 0.65 * lth; ing_f64[o + 23] = 0.040
    ing_f64[o + 24] = -0.015; ing_f64[o + 25] = -0.26 * lth; ing_f64[o + 26] = 0.055
    ing_f64[o + 27] = 0.0; ing_f64[o + 28] = 0.70 * lsn; ing_f64[o + 29] = -0.045
    ing_f64[o + 30] = 0.015; ing_f64[o + 31] = -0.26 * lth; ing_f64[o + 32] = 0.055
    ing_f64[o + 33] = 0.0; ing_f64[o + 34] = 0.70 * lsn; ing_f64[o + 35] = -0.045
    ing_f64[o + 36] = -0.9 * ws; ing_f64[o + 37] = 0.22 * lch; ing_f64[o + 38] = 0.130
    ing_f64[o + 39] = 0.055; ing_f64[o + 40] = 0.48 * lua; ing_f64[o + 41] = -0.025
    ing_f64[o + 42] = 0.9 * ws; ing_f64[o + 43] = 0.22 * lch; ing_f64[o + 44] = 0.130
    ing_f64[o + 45] = -0.055; ing_f64[o + 46] = 0.48 * lua; ing_f64[o + 47] = -0.025
    ing_f64[o + 48] = 0.0; ing_f64[o + 49] = min(0.40, 0.5 * (lhp + lwa)); ing_f64[o + 50] = -0.080
    ing_f64[o + 51] = 0.0; ing_f64[o + 52] = -min(0.40, 0.62 * lch); ing_f64[o + 53] = 0.100


@njit(nogil=True, cache=True)
def bgref_set_bone_offsets_njit(
    bg: BgRefState,
    head_shift: float, neck_len: float, uch_len: float, ch_len: float,
    waist_len: float, hip_len: float, hips_w: float, uleg_len: float,
    lleg_len: float, sh_w: float, sh_dist: float, uarm_len: float, larm_len: float,
) -> None:
    b = bg.ing_f64
    hs = max(0.0, head_shift)
    nk = max(0.0, neck_len)
    hp = max(0.02, hip_len)
    wa = max(0.05, waist_len)
    lc = max(0.10, uch_len + ch_len)
    ul = max(0.10, uleg_len)
    ll = max(0.10, lleg_len)
    hw = max(0.10, hips_w)
    sw = max(0.20, sh_w)
    sd = max(0.02, sh_dist)
    ua = max(0.12, uarm_len)
    la = max(0.12, larm_len)
    eh = min(2.20, max(1.10, ul + ll + hp + wa + lc + nk + 0.02))
    o = ING_BONES
    b[o + BONE_HEAD_SHIFT] = hs
    b[o + BONE_NECK_LEN] = nk
    b[o + BONE_HIP_LEN] = hp
    b[o + BONE_WAIST_LEN] = wa
    b[o + BONE_L_CH] = lc
    b[o + BONE_ULEG_LEN] = ul
    b[o + BONE_LLEG_LEN] = ll
    b[o + BONE_HIPS_W] = hw
    b[o + BONE_SH_W] = sw
    b[o + BONE_SH_DIST] = sd
    b[o + BONE_UARM_LEN] = ua
    b[o + BONE_LARM_LEN] = la
    b[o + BONE_EXP_H] = eh
    _update_u_nom_njit(b)
    b[ING_U_CH_NOM + 0] = 0.0
    b[ING_U_CH_NOM + 1] = max(0.15, 0.75 * lc)
    b[ING_U_CH_NOM + 2] = 0.0


@njit(nogil=True, cache=True)
def _bgref_clear_hmd_freeze_njit(bg: BgRefState) -> None:
    bg.ingest_f64[BG_F_HMD_FROZEN_ACCUM_S] = 0.0
    bg.ingest_u8[BG_U_HAS_PREV_RAW_HMD] = 0


@njit(nogil=True, cache=True)
def _bgref_clear_hand_freeze_njit(bg: BgRefState) -> None:
    bg.ingest_i64[BG_I_HAND_FRZ_STREAK_0] = 0
    bg.ingest_i64[BG_I_HAND_FRZ_STREAK_1] = 0
    bg.ingest_u8[BG_U_HAS_PREV_RAW_HAND_OFF + 0] = 0
    bg.ingest_u8[BG_U_HAS_PREV_RAW_HAND_OFF + 1] = 0
    bg.ingest_u8[BG_U_HAS_PREV_ARM_FRZ_OFF + 0] = 0
    bg.ingest_u8[BG_U_HAS_PREV_ARM_FRZ_OFF + 1] = 0
    bg.ingest_u8[BG_U_HAS_PREV_HMD_FRZ] = 0
    bg.ingest_i64[BG_I_PREV_HAND_PUSH_NS] = 0


@njit(nogil=True, cache=True)
def _bgref_clear_arm_priors_njit(bg: BgRefState) -> None:
    bg.arena_work_f64[WK_LOG_P_EXIT_ARM : WK_LOG_P_EXIT_ARM + 2 * ARM_HMM_K] = 0.0
    bg.arena_work_bool[WKB_ARM_PRIOR_V : WKB_ARM_PRIOR_V + 2] = False
    bg.arena_work_i32[WKI_ARM_PRIOR_RC : WKI_ARM_PRIOR_RC + 2] = -1
    bg.arena_work_f64[WK_ARM_PRIOR_T : WK_ARM_PRIOR_T + 2] = 0.0
    bg.arena_work_f64[WK_LOG_P_EXIT_ARM_CH1 : WK_LOG_P_EXIT_ARM_CH1 + 2 * ARM_HMM_K] = 0.0
    bg.arena_work_bool[WKB_ARM_PRIOR_V_CH1 : WKB_ARM_PRIOR_V_CH1 + 2] = False
    bg.arena_work_i32[WKI_ARM_PRIOR_RC_CH1 : WKI_ARM_PRIOR_RC_CH1 + 2] = -1
    bg.arena_work_f64[WK_ARM_PRIOR_T_CH1 : WK_ARM_PRIOR_T_CH1 + 2] = 0.0
    bg.arena_work_f64[WK_ARM_DEFF_PREV : WK_ARM_DEFF_PREV + 2] = 0.0
    bg.arena_work_f64[WK_ARM_DEFF_ACC_LOSS : WK_ARM_DEFF_ACC_LOSS + 2 * ARM_DEFF_GRID_MAX] = 0.0
    bg.arena_work_f64[WK_ARM_DEFF_ACC_W : WK_ARM_DEFF_ACC_W + 2] = 0.0
    bg.arena_work_f64[WK_ARM_CH2_M_RAD : WK_ARM_CH2_M_N + 2] = 0.0
    bg.arena_work_f64[WK_ARM_CH2_M_T : WK_ARM_CH2_M_T + 2] = -1e9
    bg.arena_work_f64[WK_ARM_CH2_CAND_M_T : WK_ARM_CH2_CAND_M_T + 2] = -1e9


@njit(nogil=True, cache=True)
def _bgref_clear_persistent_priors_njit(bg: BgRefState) -> None:
    bg.solve_u8[BG_SU_YAW_PRIOR_VALID] = 0
    bg.solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] = 0
    bg.ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK] = 0
    bg.solve_i64[BG_SI_SNAP_PENDING_REANCHOR_MASK] = 0
    bg.ingest_i64[BG_I_FROZEN_ONLINE_LOCKED_MASK] = 0
    bg.ingest_u8[BG_U_HAS_FROZEN_ONLINE_U] = 0
    bg.ing_f64[ING_FROZEN_ONLINE_U : ING_FROZEN_ONLINE_U + 54] = 0.0
    bg.solve_i64[BG_SI_YAW_PRIOR_RC] = -1
    bg.solve_i64[BG_SI_CAL_PRIOR_LAST] = -1
    bg.solve_i64[BG_SI_CAL_PRIOR_WR] = 0
    bg.solve_f64[BG_SF_YAW_PRIOR_T_SEC] = 0.0
    bg.solve_f64[BG_SF_LAST_EXITED_T_SEC] = -1e9
    bg.solve_f64[BG_SF_LAST_SOLVE_T_SEC] = -1e9
    bg.priors_f64[PR_YAW_MU : PR_YAW_MU + 9] = 0.0
    bg.priors_f64[PR_YAW_L : PR_YAW_L + 81] = 0.0
    bg.priors_f64[PR_MNT_C : PR_MNT_C + 7] = 0.0
    bg.priors_f64[PR_MNT_S : PR_MNT_S + 7] = 0.0
    bg.priors_f64[PR_MNT_F : PR_MNT_F + 7] = 0.0
    bg.priors_f64[PR_CAL_YAW : PR_CAL_YAW + 72] = 0.0
    bg.priors_i32[:] = -1
    bg.priors_bool[:] = False
    bg.arena_strap_f64[3, :] = 0.0
    _bgref_clear_arm_priors_njit(bg)


@njit(nogil=True, cache=True)
def _bgref_clear_pub_arrays_njit(bg: BgRefState) -> None:
    bg.pub_psi[:] = 0.0
    bg.pub_obs[:] = 0
    bg.pub_sig[:] = 90.0
    bg.pub_me[:] = 0.0
    bg.pub_lsp[:] = 0.0
    bg.pub_u_bg[:, :] = 0.0
    bg.pub_g_bg[:, :] = 0.0
    bg.pub_rhs_bg[:, :] = 0.0
    bg.pub_u_win_bg[:, :] = 0.0
    bg.pub_edge_b[:, :] = False
    bg.pub_mount[:, :] = 0.0
    bg.pub_arm_f32[0, :] = np.float32(0.0)
    bg.pub_arm_f32[1, :] = np.float32(90.0)
    bg.pub_i64[BG_PI_SOLVE_SEQ] = 0
    bg.pub_i64[BG_PI_RC] = 0
    bg.pub_i64[BG_PI_MOUNT_EPOCH] = 0
    bg.pub_i64[BG_PI_ARM_MASK] = 0
    bg.pub_i64[BG_PI_WINDOW_STRAP_CLEAN_MASK] = 0
    bg.pub_f64[BG_PF_T_PUB_SEC] = 0.0
    bg.pub_f64[BG_PF_T_SOLVE_SEC] = 0.0
    bg.pub_f64[BG_PF_WINDOW_END_T_SEC] = 0.0
    bg.pub_f64[BG_PF_WINDOW_DUR_SEC] = 0.0
    bg.pub_u8[BG_PU_VALID] = 0
    bg.pub_u8[BG_PU_TOPO_6T] = 0
    bg.pub_u8[BG_PU_HAS_L_ARM] = 0
    bg.pub_u8[BG_PU_HAS_R_ARM] = 0


@njit(nogil=True, cache=True)
def _bgref_clear_pend_arrays_njit(bg: BgRefState) -> None:
    bg.pend_psi[:] = 0.0
    bg.pend_obs[:] = 0
    bg.pend_sig[:] = 90.0
    bg.pend_me[:] = 0.0
    bg.pend_lsp[:] = 0.0
    bg.pend_u_bg[:, :] = 0.0
    bg.pend_g_bg[:, :] = 0.0
    bg.pend_rhs_bg[:, :] = 0.0
    bg.pend_u_win_bg[:, :] = 0.0
    bg.pend_edge_b[:, :] = False
    bg.pend_mount[:, :] = 0.0
    bg.pend_arm_f32[0, :] = np.float32(0.0)
    bg.pend_arm_f32[1, :] = np.float32(90.0)
    bg.pend_i64[BG_DI_SOLVE_SEQ] = 0
    bg.pend_i64[BG_DI_RC] = 0
    bg.pend_i64[BG_DI_MOUNT_EPOCH] = 0
    bg.pend_i64[BG_DI_ARM_MASK] = 0
    bg.pend_i64[BG_DI_WINDOW_STRAP_CLEAN_MASK] = 0
    bg.pend_f64[BG_DF_T_PUB_SEC] = 0.0
    bg.pend_f64[BG_DF_T_SOLVE_SEC] = 0.0
    bg.pend_f64[BG_DF_WINDOW_END_T_SEC] = 0.0
    bg.pend_f64[BG_DF_WINDOW_DUR_SEC] = 0.0
    bg.pend_u8[BG_DU_VALID] = 0
    bg.pend_u8[BG_DU_TOPO_6T] = 0
    bg.pend_u8[BG_DU_HAS_L_ARM] = 0
    bg.pend_u8[BG_DU_HAS_R_ARM] = 0


@njit(nogil=True, cache=True)
def bgref_invalidate_pending_njit(bg: BgRefState) -> None:
    bg.pub_u8[BG_PU_HAS_PENDING] = 0
    bg.pend_u8[BG_DU_VALID] = 0


@njit(nogil=True, cache=True)
def bgref_invalidate_live_njit(bg: BgRefState) -> None:
    bg.pub_u8[BG_PU_HAS_PENDING] = 0
    _bgref_clear_pub_arrays_njit(bg)
    bg.pub_i64[BG_PI_RC] = bg.ingest_i64[BG_I_CURRENT_RC]
    bg.pub_i64[BG_PI_MOUNT_EPOCH] = bg.ingest_i64[BG_I_CURRENT_MOUNT_EPOCH]


@njit(nogil=True, cache=True)
def bgref_get_sim_time_sec_njit(bg: BgRefState, now_ns: int) -> float:
    f0 = bg.ingest_i64[BG_I_FIRST_TICK_NS]
    if f0 != 0 and now_ns >= f0:
        return (now_ns - f0) * 1e-9
    return 0.0


@njit(nogil=True, cache=True)
def _bgref_cur_sim_time_sec_njit(bg: BgRefState) -> float:
    f0 = bg.ingest_i64[BG_I_FIRST_TICK_NS]
    li = bg.ingest_i64[BG_I_LAST_INGEST_NS]
    if f0 != 0 and li >= f0:
        return (li - f0) * 1e-9
    return 0.0


@njit(nogil=True, cache=True)
def _bgref_record_reset_event_njit(bg: BgRefState, old_rc: int, new_rc: int, rtype_code: int, t_sec: float) -> int:
    if bg.ingest_u8[BG_U_ARENA_ALLOCATED] == 0:
        return -1
    wr = bg.ingest_i64[BG_I_RST_WRITE_IDX]
    slot = int(wr & (RESET_RING_CAP - 1))
    bg.rst_i32[0, slot] = old_rc
    bg.rst_i32[1, slot] = new_rc
    bg.rst_i32[2, slot] = rtype_code
    bg.rst_t_sec[slot] = t_sec
    b9 = slot * 9
    for k in range(9):
        bg.rst_f64[0, b9 + k] = 0.0
        bg.rst_f64[1, b9 + k] = 0.0
    rc_cnt = bg.ingest_i64[BG_I_RST_COUNT] + 1
    bg.ingest_i64[BG_I_RST_COUNT] = RESET_RING_CAP if rc_cnt > RESET_RING_CAP else rc_cnt
    bg.ingest_i64[BG_I_RST_WRITE_IDX] = wr + 1
    bg.ingest_i64[BG_I_PEND_RST_TIME_SLOT_IDX] = slot
    bg.ingest_i64[BG_I_PEND_RST_TIME_RC] = new_rc
    return slot


@njit(nogil=True, cache=True)
def bgref_reset_njit(bg: BgRefState, reset_type_code: int) -> None:
    if reset_type_code == 3 or reset_type_code == 2 or reset_type_code == 6:
        old_rc = bg.ingest_i64[BG_I_CURRENT_RC]
        new_rc = old_rc + 1
        bg.ingest_i64[BG_I_CURRENT_RC] = new_rc
        bg.ingest_i64[BG_I_CURRENT_MOUNT_EPOCH] += 1
        bg.ingest_u8[BG_U_PEND_RC_JUMP] = 1
        bg.ingest_u8[BG_U_AA_NEED_RESET] = 1
        bg.ingest_u8[BG_U_PEND_YAW_DHW_CAP] = 0
        _bgref_clear_hmd_freeze_njit(bg)
        _bgref_clear_hand_freeze_njit(bg)
        bg.ingest_i64[BG_I_SOLVE_EPOCH] += 1
        _bgref_record_reset_event_njit(bg, old_rc, new_rc, reset_type_code, _bgref_cur_sim_time_sec_njit(bg))
        bgref_invalidate_live_njit(bg)
        _bgref_clear_persistent_priors_njit(bg)
    elif reset_type_code == 1:
        old_rc = bg.ingest_i64[BG_I_CURRENT_RC]
        new_rc = old_rc + 1
        bg.ingest_i64[BG_I_CURRENT_RC] = new_rc
        bg.ingest_u8[BG_U_PEND_RC_JUMP] = 1
        bg.ingest_u8[BG_U_AA_NEED_RESET] = 1
        _bgref_clear_hmd_freeze_njit(bg)
        _bgref_clear_hand_freeze_njit(bg)
        for j in range(36):
            bg.ing_f64[ING_PRE_RESET_Q4 + j] = bg.ing_f64[ING_LAST_FRESH_Q4 + j]
        bg.ingest_i64[BG_I_PRE_RESET_VALID_MASK] = bg.ingest_i64[BG_I_LAST_FRESH_VALID_MASK]
        bg.ingest_i64[BG_I_SOLVE_EPOCH] += 1
        slot = _bgref_record_reset_event_njit(bg, old_rc, new_rc, 1, _bgref_cur_sim_time_sec_njit(bg))
        bg.ingest_i64[BG_I_PEND_RST_SLOT_IDX] = slot
        bg.ingest_u8[BG_U_PEND_YAW_DHW_CAP] = 1
        bgref_invalidate_live_njit(bg)
    elif reset_type_code == 4:
        bg.ingest_u8[BG_U_AA_NEED_RESET] = 1
        bg.ingest_u8[BG_U_POOL_DISCONT] = 1
        _bgref_clear_hmd_freeze_njit(bg)
        _bgref_clear_hand_freeze_njit(bg)
        bg.ingest_i64[BG_I_SOLVE_EPOCH] += 1
        bg.ingest_i64[BG_I_RECENTER_EPOCH] += 1
        bgref_invalidate_pending_njit(bg)
    elif reset_type_code == 5:
        bg.ingest_i64[BG_I_SOLVE_EPOCH] += 1
        bg.ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK] = 0
        bg.solve_i64[BG_SI_SNAP_PENDING_REANCHOR_MASK] = 0
        bg.ingest_i64[BG_I_FROZEN_ONLINE_LOCKED_MASK] = 0
        bg.ingest_u8[BG_U_HAS_FROZEN_ONLINE_U] = 0
        bg.ing_f64[ING_FROZEN_ONLINE_U : ING_FROZEN_ONLINE_U + 54] = 0.0
        bgref_invalidate_live_njit(bg)
        bg.solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] = 0
        bg.arena_strap_f64[3, :] = 0.0


@njit(nogil=True, cache=True)
def bgref_set_frozen_online_strap_njit(bg: BgRefState, u_online_54: np.ndarray, locked_mask: int) -> None:
    n_cp = min(NUM_EDGES_TOTAL * 6, u_online_54.size)
    if n_cp < 6:
        return
    ing = bg.ing_f64
    for i in range(n_cp):
        v = u_online_54[i]
        ing[ING_FROZEN_ONLINE_U + i] = v if math.isfinite(v) else ing[ING_U_NOM + i]
    for i in range(n_cp, NUM_EDGES_TOTAL * 6):
        ing[ING_FROZEN_ONLINE_U + i] = ing[ING_U_NOM + i]
    bg.ingest_i64[BG_I_FROZEN_ONLINE_LOCKED_MASK] = locked_mask
    bg.ingest_u8[BG_U_HAS_FROZEN_ONLINE_U] = 1


@njit(nogil=True, cache=True)
def bgref_request_strap_prior_reanchor_njit(bg: BgRefState, edge_mask: int) -> None:
    cm = edge_mask & M4A_EDGE_MASK
    if cm != 0:
        bg.ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK] |= cm


@njit(nogil=True, cache=True)
def bgref_on_recenter_shift_njit(bg: BgRefState) -> None:
    bgref_reset_njit(bg, 4)


@njit(nogil=True, cache=True)
def bgref_set_hmd_stabilizing_njit(bg: BgRefState, stabilizing: bool) -> None:
    v = np.uint8(1 if stabilizing else 0)
    if bg.ingest_u8[BG_U_HMD_STABILIZING] == v:
        return
    bg.ingest_u8[BG_U_HMD_STABILIZING] = v
    bg.ingest_u8[BG_U_AA_NEED_RESET] = 1
    _bgref_clear_hmd_freeze_njit(bg)
    if v != 0:
        bg.ingest_i64[BG_I_SOLVE_EPOCH] += 1
    else:
        bg.ingest_i64[BG_I_PREV_TICK_NS] = 0


@njit(nogil=True, cache=True)
def bgref_on_unpause_tracking_njit(bg: BgRefState) -> None:
    bg.ingest_u8[BG_U_PAUSED_TRACKING] = 0
    bg.ingest_u8[BG_U_AA_NEED_RESET] = 1
    bg.ingest_i64[BG_I_PREV_TICK_NS] = 0
    _bgref_clear_hmd_freeze_njit(bg)
    _bgref_clear_hand_freeze_njit(bg)


@njit(nogil=True, cache=True)
def bgref_set_paused_tracking_njit(bg: BgRefState, paused: bool) -> None:
    v = np.uint8(1 if paused else 0)
    if bg.ingest_u8[BG_U_PAUSED_TRACKING] == v:
        return
    if v != 0:
        bg.ingest_u8[BG_U_PAUSED_TRACKING] = 1
        bg.ingest_u8[BG_U_AA_NEED_RESET] = 1
        bg.ingest_u8[BG_U_POOL_PAUSE] = 1
        _bgref_clear_hmd_freeze_njit(bg)
        _bgref_clear_hand_freeze_njit(bg)
        bg.ingest_i64[BG_I_SOLVE_EPOCH] += 1
    else:
        bgref_on_unpause_tracking_njit(bg)


@njit(nogil=True, cache=True)
def _norm_q4_inplace_njit(buf: np.ndarray, src_off: int, dst_off: int) -> None:
    q0 = buf[src_off + 0]
    q1 = buf[src_off + 1]
    q2 = buf[src_off + 2]
    q3 = buf[src_off + 3]
    n = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
    if n > 1e-12:
        inv = 1.0 / n
        buf[dst_off + 0] = q0 * inv
        buf[dst_off + 1] = q1 * inv
        buf[dst_off + 2] = q2 * inv
        buf[dst_off + 3] = q3 * inv
    else:
        buf[dst_off + 0] = 0.0
        buf[dst_off + 1] = 0.0
        buf[dst_off + 2] = 0.0
        buf[dst_off + 3] = 1.0


@njit(nogil=True, cache=True)
def _bgref_is_push_due_njit(bg: BgRefState, now_ns: int) -> bool:
    if bg.ingest_u8[BG_U_PEND_RC_JUMP] != 0:
        return True
    lp = bg.ingest_i64[BG_I_LAST_PUSH_NS]
    return lp == 0 or (now_ns - lp) >= PUSH_INTERVAL_NS


@njit(nogil=True, cache=True)
def _bgref_push_spsc_ring_njit(
    bg: BgRefState, now_ns: int, fmask: int, nat_ok: bool,
    lho: bool, rho: bool, m6: bool, hl: bool, hr: bool,
) -> None:
    seq = bg.ingest_i64[BG_I_WRITE_COMMIT_SEQ]
    bg.ingest_i64[BG_I_WRITE_START_SEQ] = seq + 1
    idx = int(seq & RING_MASK)
    t_sim = (now_ns - bg.ingest_i64[BG_I_FIRST_TICK_NS]) * 1e-9
    bg.ring_t[idx] = t_sim
    ab = idx * 27
    aa_y = bg.aa_buf[0]
    for j in range(27):
        bg.ring_acc[ab + j] = np.float32(aa_y[j])
    for k in range(10):
        q0 = aa_y[30 + k * 4 + 0]
        q1 = aa_y[30 + k * 4 + 1]
        q2 = aa_y[30 + k * 4 + 2]
        q3 = aa_y[30 + k * 4 + 3]
        n = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
        if n > 1e-12:
            inv = 1.0 / n
            q0 *= inv; q1 *= inv; q2 *= inv; q3 *= inv
        else:
            q0 = 0.0; q1 = 0.0; q2 = 0.0; q3 = 1.0
        if q3 < 0.0:
            q0 = -q0; q1 = -q1; q2 = -q2
        if k < 9:
            o3 = ab + k * 3
            bg.ring_q3[o3 + 0] = np.float32(q0)
            bg.ring_q3[o3 + 1] = np.float32(q1)
            bg.ring_q3[o3 + 2] = np.float32(q2)
        else:
            o3 = idx * 3
            bg.ring_hq[o3 + 0] = np.float32(q0)
            bg.ring_hq[o3 + 1] = np.float32(q1)
            bg.ring_hq[o3 + 2] = np.float32(q2)
    h3 = idx * 3
    bg.ring_hp[h3 + 0] = np.float32(aa_y[27])
    bg.ring_hp[h3 + 1] = np.float32(aa_y[28])
    bg.ring_hp[h3 + 2] = np.float32(aa_y[29])
    h6 = idx * 6
    ing = bg.ing_f64
    for j in range(6):
        bg.ring_hand[h6 + j] = np.float32(ing[ING_HAND_POS + j])
    prev_hp = bg.ingest_i64[BG_I_PREV_HAND_PUSH_NS]
    dth = (now_ns - prev_hp) * 1e-9 if (prev_hp > 0 and now_ns > prev_hp) else 0.0
    if dth <= 0.0 or dth > 0.25:
        _bgref_clear_hand_freeze_njit(bg)
    bg.ingest_i64[BG_I_PREV_HAND_PUSH_NS] = now_ns
    vh = 0.0
    if nat_ok:
        if bg.ingest_u8[BG_U_HAS_PREV_HMD_FRZ] != 0 and dth > 1e-4:
            dx = ing[ING_LAST_FRESH_HMD_POS + 0] - ing[ING_PREV_HMD_POS_FRZ + 0]
            dy = ing[ING_LAST_FRESH_HMD_POS + 1] - ing[ING_PREV_HMD_POS_FRZ + 1]
            dz = ing[ING_LAST_FRESH_HMD_POS + 2] - ing[ING_PREV_HMD_POS_FRZ + 2]
            vh = math.sqrt(dx * dx + dy * dy + dz * dz) / dth
        ing[ING_PREV_HMD_POS_FRZ + 0] = ing[ING_LAST_FRESH_HMD_POS + 0]
        ing[ING_PREV_HMD_POS_FRZ + 1] = ing[ING_LAST_FRESH_HMD_POS + 1]
        ing[ING_PREV_HMD_POS_FRZ + 2] = ing[ING_LAST_FRESH_HMD_POS + 2]
        bg.ingest_u8[BG_U_HAS_PREV_HMD_FRZ] = 1
    else:
        bg.ingest_u8[BG_U_HAS_PREV_HMD_FRZ] = 0
    lf = False
    rf = False
    for side in range(2):
        asl = 7 + side
        wua = 0.0
        has_arm = hl if side == 0 else hr
        if has_arm and (fmask & (1 << asl)) != 0:
            qo = ING_LAST_FRESH_Q4 + asl * 4
            po = ING_PREV_ARM_Q4_FRZ + side * 4
            if bg.ingest_u8[BG_U_HAS_PREV_ARM_FRZ_OFF + side] != 0 and dth > 1e-4:
                wua = _q4_ang_deg_xyzw(
                    ing[qo + 0], ing[qo + 1], ing[qo + 2], ing[qo + 3],
                    ing[po + 0], ing[po + 1], ing[po + 2], ing[po + 3],
                ) / dth
            ing[po + 0] = ing[qo + 0]; ing[po + 1] = ing[qo + 1]; ing[po + 2] = ing[qo + 2]; ing[po + 3] = ing[qo + 3]
            bg.ingest_u8[BG_U_HAS_PREV_ARM_FRZ_OFF + side] = 1
        else:
            bg.ingest_u8[BG_U_HAS_PREV_ARM_FRZ_OFF + side] = 0
        hok_s = lho if side == 0 else rho
        si_idx = BG_I_HAND_FRZ_STREAK_0 if side == 0 else BG_I_HAND_FRZ_STREAK_1
        if not hok_s:
            bg.ingest_i64[si_idx] = 0
            bg.ingest_u8[BG_U_HAS_PREV_RAW_HAND_OFF + side] = 0
            continue
        ho = ING_HAND_POS + side * 3
        ppo = ING_PREV_RAW_HAND_POS + side * 3
        if bg.ingest_u8[BG_U_HAS_PREV_RAW_HAND_OFF + side] != 0:
            dx = ing[ho + 0] - ing[ppo + 0]
            dy = ing[ho + 1] - ing[ppo + 1]
            dz = ing[ho + 2] - ing[ppo + 2]
            if math.sqrt(dx * dx + dy * dy + dz * dz) < 1e-6:
                bg.ingest_i64[si_idx] += 1
            else:
                bg.ingest_i64[si_idx] = 0
        else:
            bg.ingest_i64[si_idx] = 0
        ing[ppo + 0] = ing[ho + 0]; ing[ppo + 1] = ing[ho + 1]; ing[ppo + 2] = ing[ho + 2]
        bg.ingest_u8[BG_U_HAS_PREV_RAW_HAND_OFF + side] = 1
        sk = bg.ingest_i64[si_idx]
        is_f = (sk >= HAND_FREEZE_STREAK_STATIC) or (sk >= HAND_FREEZE_STREAK_MOVING and (wua > 10.0 or vh > 0.05))
        if side == 0:
            lf = is_f
        else:
            rf = is_f
    cur_rc = bg.ingest_i64[BG_I_CURRENT_RC]
    bg.ring_rc[idx] = np.int32(cur_rc)
    fl = fmask & 0x1FF
    if nat_ok: fl |= RFLAG_NAT_OK
    if lho and (not lf): fl |= RFLAG_LHAND_OK
    if rho and (not rf): fl |= RFLAG_RHAND_OK
    if lf: fl |= RFLAG_LHAND_FROZEN
    if rf: fl |= RFLAG_RHAND_FROZEN
    if bg.ingest_u8[BG_U_POOL_BAD_BASE] != 0: fl |= RFLAG_BAD_BASE
    if bg.ingest_u8[BG_U_POOL_DISCONT] != 0: fl |= RFLAG_DISCONT
    if bg.ingest_u8[BG_U_POOL_PAUSE] != 0: fl |= RFLAG_PAUSE
    if m6: fl |= RFLAG_MODE_6T
    if hl: fl |= RFLAG_HAS_L_ARM
    if hr: fl |= RFLAG_HAS_R_ARM
    bg.ring_flags[idx] = np.int32(fl)
    pts = bg.ingest_i64[BG_I_PEND_RST_TIME_SLOT_IDX]
    if pts >= 0 and cur_rc == bg.ingest_i64[BG_I_PEND_RST_TIME_RC]:
        bg.rst_t_sec[pts] = t_sim
        bg.ingest_i64[BG_I_PEND_RST_TIME_SLOT_IDX] = -1
        bg.ingest_i64[BG_I_PEND_RST_TIME_RC] = -1
    bg.ingest_i64[BG_I_WRITE_COMMIT_SEQ] = seq + 1


@njit(nogil=True, cache=True)
def _bgref_ingest_core_njit(
    bg: BgRefState, now_ns: int, mode_6t: bool, has_l: bool, has_r: bool,
    nat_ok: bool, lh_ok: bool, rh_ok: bool, pause_flag: bool,
) -> int:
    if bg.ingest_u8[BG_U_ARENA_ALLOCATED] == 0:
        return 0
    if bg.ingest_i64[BG_I_FIRST_TICK_NS] == 0:
        bg.ingest_i64[BG_I_FIRST_TICK_NS] = now_ns
    pt = bg.ingest_i64[BG_I_PREV_TICK_NS]
    dt = 0.0 if pt == 0 else (now_ns - pt) * 1e-9
    gap = (pt == 0) or (dt <= 0.0) or (dt > GAP_RESET_S)
    bg.ingest_i64[BG_I_PREV_TICK_NS] = now_ns
    bg.ingest_i64[BG_I_LAST_INGEST_NS] = now_ns
    hjump = False
    ing = bg.ing_f64
    if nat_ok:
        hx = ing[ING_HMD_POS + 0]; hy = ing[ING_HMD_POS + 1]; hz = ing[ING_HMD_POS + 2]
        qx = ing[ING_HMD_Q4 + 0]; qy = ing[ING_HMD_Q4 + 1]; qz = ing[ING_HMD_Q4 + 2]; qw = ing[ING_HMD_Q4 + 3]
        if bg.ingest_u8[BG_U_HAS_PREV_RAW_HMD] != 0:
            dx = hx - ing[ING_PREV_RAW_HMD_POS + 0]
            dy = hy - ing[ING_PREV_RAW_HMD_POS + 1]
            dz = hz - ing[ING_PREV_RAW_HMD_POS + 2]
            dp2 = dx * dx + dy * dy + dz * dz
            dq = _q4_ang_deg_xyzw(
                qx, qy, qz, qw,
                ing[ING_PREV_RAW_HMD_Q4 + 0], ing[ING_PREV_RAW_HMD_Q4 + 1],
                ing[ING_PREV_RAW_HMD_Q4 + 2], ing[ING_PREV_RAW_HMD_Q4 + 3],
            )
            if dp2 < 1e-14 and dq < 1e-7:
                if (not gap) and dt > 0.0:
                    bg.ingest_f64[BG_F_HMD_FROZEN_ACCUM_S] = min(10.0, bg.ingest_f64[BG_F_HMD_FROZEN_ACCUM_S] + dt)
                else:
                    bg.ingest_f64[BG_F_HMD_FROZEN_ACCUM_S] = 0.0
            else:
                bg.ingest_f64[BG_F_HMD_FROZEN_ACCUM_S] = 0.0
            hjump = (dp2 > 0.0625) or (dq > 30.0)
        else:
            bg.ingest_f64[BG_F_HMD_FROZEN_ACCUM_S] = 0.0
        ing[ING_PREV_RAW_HMD_POS + 0] = hx; ing[ING_PREV_RAW_HMD_POS + 1] = hy; ing[ING_PREV_RAW_HMD_POS + 2] = hz
        ing[ING_PREV_RAW_HMD_Q4 + 0] = qx; ing[ING_PREV_RAW_HMD_Q4 + 1] = qy; ing[ING_PREV_RAW_HMD_Q4 + 2] = qz; ing[ING_PREV_RAW_HMD_Q4 + 3] = qw
        bg.ingest_u8[BG_U_HAS_PREV_RAW_HMD] = 1
    else:
        bg.ingest_f64[BG_F_HMD_FROZEN_ACCUM_S] = 0.0
        bg.ingest_u8[BG_U_HAS_PREV_RAW_HMD] = 0
    hfrozen = bg.ingest_f64[BG_F_HMD_FROZEN_ACCUM_S] >= HMD_FROZEN_MIN_S
    bad_b = hfrozen or (not nat_ok) or pause_flag or (bg.ingest_u8[BG_U_HMD_STABILIZING] != 0)
    discont = gap or (bg.ingest_u8[BG_U_PEND_RC_JUMP] != 0) or hjump
    fmask = 0
    if nat_ok and (not hfrozen):
        ing[ING_LAST_FRESH_HMD_POS + 0] = ing[ING_HMD_POS + 0]
        ing[ING_LAST_FRESH_HMD_POS + 1] = ing[ING_HMD_POS + 1]
        ing[ING_LAST_FRESH_HMD_POS + 2] = ing[ING_HMD_POS + 2]
        _norm_q4_inplace_njit(ing, ING_HMD_Q4, ING_LAST_FRESH_HMD_Q4)
        bg.ingest_u8[BG_U_HAS_LAST_FRESH_HMD] = 1
    for k in range(9):
        if bg.ingest_u8[BG_U_ING_FRESH_OFF + k] != 0:
            fmask |= 1 << k
            _norm_q4_inplace_njit(ing, ING_Q4 + k * 4, ING_LAST_FRESH_Q4 + k * 4)
            a0 = ING_ACC + k * 3
            d0 = ING_LAST_FRESH_ACC3 + k * 3
            ing[d0 + 0] = ing[a0 + 0]; ing[d0 + 1] = ing[a0 + 1]; ing[d0 + 2] = ing[a0 + 2]
    bg.ingest_i64[BG_I_LAST_FRESH_VALID_MASK] = fmask
    bg.ingest_u8[BG_U_LAST_TOPO_6T] = np.uint8(1 if mode_6t else 0)
    bg.ingest_u8[BG_U_LAST_HAS_L_ARM] = np.uint8(1 if has_l else 0)
    bg.ingest_u8[BG_U_LAST_HAS_R_ARM] = np.uint8(1 if has_r else 0)
    pslot = bg.ingest_i64[BG_I_PEND_RST_SLOT_IDX]
    if bg.ingest_u8[BG_U_PEND_YAW_DHW_CAP] != 0 and pslot >= 0 and fmask != 0:
        base = pslot * 9
        pr_mask = bg.ingest_i64[BG_I_PRE_RESET_VALID_MASK]
        for k in range(9):
            if (fmask & (1 << k)) != 0 and (pr_mask & (1 << k)) != 0:
                bg.rst_f64[0, base + k] = _yaw_step_xyzw(ing, ING_PRE_RESET_Q4 + k * 4, ing, ING_LAST_FRESH_Q4 + k * 4)
        bg.ingest_u8[BG_U_PEND_YAW_DHW_CAP] = 0
        bg.ingest_i64[BG_I_PEND_RST_SLOT_IDX] = -1
    xn = ing[ING_X_NOW70 : ING_X_NOW70 + 70]
    for j in range(27): xn[j] = ing[ING_LAST_FRESH_ACC3 + j]
    for j in range(3): xn[27 + j] = ing[ING_LAST_FRESH_HMD_POS + j]
    for j in range(36): xn[30 + j] = ing[ING_LAST_FRESH_Q4 + j]
    for j in range(4): xn[66 + j] = ing[ING_LAST_FRESH_HMD_Q4 + j]
    rst_f = discont or (bg.ingest_u8[BG_U_AA_NEED_RESET] != 0)
    _aa_step_njit(bg.aa_buf[0], bg.aa_buf[1], bg.aa_buf[2], bg.aa_prev_q, xn, rst_f, dt, bg.aa_c)
    if rst_f:
        bg.ingest_u8[BG_U_AA_NEED_RESET] = 0
    if bad_b: bg.ingest_u8[BG_U_POOL_BAD_BASE] = 1
    if discont: bg.ingest_u8[BG_U_POOL_DISCONT] = 1
    if pause_flag: bg.ingest_u8[BG_U_POOL_PAUSE] = 1
    if _bgref_is_push_due_njit(bg, now_ns):
        _bgref_push_spsc_ring_njit(bg, now_ns, fmask, nat_ok, lh_ok, rh_ok, mode_6t, has_l, has_r)
        bg.ingest_i64[BG_I_LAST_PUSH_NS] = now_ns
        bg.ingest_u8[BG_U_POOL_BAD_BASE] = 0
        bg.ingest_u8[BG_U_POOL_DISCONT] = 0
        bg.ingest_u8[BG_U_POOL_PAUSE] = 0
        bg.ingest_u8[BG_U_PEND_RC_JUMP] = 0
        return 3
    return 1


@njit(nogil=True, cache=True)
def _pack_hand_xyz_njit(ing: np.ndarray, off: int, px: float, py: float, pz: float) -> bool:
    ok = math.isfinite(px + py + pz) and (px * px + py * py + pz * pz) > 1e-8
    o = ING_HAND_POS + off
    if ok:
        ing[o + 0] = px; ing[o + 1] = py; ing[o + 2] = pz
    else:
        ing[o + 0] = 0.0; ing[o + 1] = 0.0; ing[o + 2] = 0.0
    return ok


@njit(nogil=True, cache=True)
def _mirror_ing_slot_njit(bg: BgRefState, dst: int, src: int) -> None:
    bg.ingest_u8[BG_U_ING_FRESH_OFF + dst] = 1
    ing = bg.ing_f64
    dq = ING_Q4 + dst * 4; sq = ING_Q4 + src * 4
    ing[dq + 0] = ing[sq + 0]; ing[dq + 1] = ing[sq + 1]; ing[dq + 2] = ing[sq + 2]; ing[dq + 3] = ing[sq + 3]
    da = ING_ACC + dst * 3; sa = ING_ACC + src * 3
    ing[da + 0] = ing[sa + 0]; ing[da + 1] = ing[sa + 1]; ing[da + 2] = ing[sa + 2]


@njit(nogil=True, cache=True)
def bgref_ingest_njit(
    bg: BgRefState, now_ns: int,
    q_imu_xyzw_36: np.ndarray, a_world_27: np.ndarray,
    p_hmd3: np.ndarray, q_hmd_xyzw4: np.ndarray,
    fresh9_u8: np.ndarray, nat_ok: bool,
    p_lh3: np.ndarray, lh_ok: bool,
    p_rh3: np.ndarray, rh_ok: bool,
    mode_6t: bool, has_l_arm: bool, has_r_arm: bool,
    pause_flag: bool, optical_mask: int,
    has_clean_reset: bool, hmd_stab_flag: bool,
) -> int:
    if (bg.ingest_u8[BG_U_ENABLED] == 0 or bg.ingest_u8[BG_U_PAUSED_CALIB] != 0
            or bg.ingest_u8[BG_U_PAUSED_TRACKING] != 0 or bg.ingest_u8[BG_U_HMD_STABILIZING] != 0
            or hmd_stab_flag or pause_flag):
        bg.ingest_u8[BG_U_AA_NEED_RESET] = 1
        return 0
    if not has_clean_reset:
        return 0
    bg.ingest_i64[BG_I_LATEST_OPTICAL_MASK] = optical_mask
    ing = bg.ing_f64
    for k in range(9):
        ok = fresh9_u8[k] != 0
        if ok:
            q0 = q_imu_xyzw_36[k * 4 + 0]; q1 = q_imu_xyzw_36[k * 4 + 1]; q2 = q_imu_xyzw_36[k * 4 + 2]; q3 = q_imu_xyzw_36[k * 4 + 3]
            a0 = a_world_27[k * 3 + 0]; a1 = a_world_27[k * 3 + 1]; a2 = a_world_27[k * 3 + 2]
            qn2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
            ok = math.isfinite(qn2) and qn2 > 1e-24 and math.isfinite(a0 + a1 + a2)
            if ok:
                ing[ING_Q4 + k * 4 + 0] = q0; ing[ING_Q4 + k * 4 + 1] = q1; ing[ING_Q4 + k * 4 + 2] = q2; ing[ING_Q4 + k * 4 + 3] = q3
                ing[ING_ACC + k * 3 + 0] = a0; ing[ING_ACC + k * 3 + 1] = a1; ing[ING_ACC + k * 3 + 2] = a2
        bg.ingest_u8[BG_U_ING_FRESH_OFF + k] = np.uint8(1 if ok else 0)
    if mode_6t:
        _mirror_ing_slot_njit(bg, 1, 0)
    if not has_l_arm:
        _mirror_ing_slot_njit(bg, 7, 2)
    if not has_r_arm:
        _mirror_ing_slot_njit(bg, 8, 2)
    hok = False
    if nat_ok:
        px = p_hmd3[0]; py = p_hmd3[1]; pz = p_hmd3[2]
        qx = q_hmd_xyzw4[0]; qy = q_hmd_xyzw4[1]; qz = q_hmd_xyzw4[2]; qw = q_hmd_xyzw4[3]
        qn = qx * qx + qy * qy + qz * qz + qw * qw
        if math.isfinite(px + py + pz + qn) and qn > 1e-24:
            hok = True
            ing[ING_HMD_POS + 0] = px; ing[ING_HMD_POS + 1] = py; ing[ING_HMD_POS + 2] = pz
            ing[ING_HMD_Q4 + 0] = qx; ing[ING_HMD_Q4 + 1] = qy; ing[ING_HMD_Q4 + 2] = qz; ing[ING_HMD_Q4 + 3] = qw
    lhv = False
    rhv = False
    if _bgref_is_push_due_njit(bg, now_ns):
        lhv = _pack_hand_xyz_njit(ing, 0, p_lh3[0], p_lh3[1], p_lh3[2]) if lh_ok else _pack_hand_xyz_njit(ing, 0, 0.0, 0.0, 0.0)
        rhv = _pack_hand_xyz_njit(ing, 3, p_rh3[0], p_rh3[1], p_rh3[2]) if rh_ok else _pack_hand_xyz_njit(ing, 3, 0.0, 0.0, 0.0)
    return _bgref_ingest_core_njit(bg, now_ns, mode_6t, has_l_arm, has_r_arm, hok, lhv, rhv, pause_flag)


@njit(nogil=True, cache=True)
def bgref_ingest_wxyz_njit(
    bg: BgRefState, now_ns: int,
    phys_q9_wxyz: np.ndarray, a_world_9x3: np.ndarray,
    p_hmd3: np.ndarray, q_hmd_wxyz4: np.ndarray,
    fresh9_u8: np.ndarray, nat_ok: bool,
    p_lh3: np.ndarray, lh_ok: bool,
    p_rh3: np.ndarray, rh_ok: bool,
    mode_6t: bool, has_l_arm: bool, has_r_arm: bool,
    pause_flag: bool, optical_mask: int,
    has_clean_reset: bool, hmd_stab_flag: bool,
) -> int:
    if (bg.ingest_u8[BG_U_ENABLED] == 0 or bg.ingest_u8[BG_U_PAUSED_CALIB] != 0
            or bg.ingest_u8[BG_U_PAUSED_TRACKING] != 0 or bg.ingest_u8[BG_U_HMD_STABILIZING] != 0
            or hmd_stab_flag or pause_flag):
        bg.ingest_u8[BG_U_AA_NEED_RESET] = 1
        return 0
    if not has_clean_reset:
        return 0
    bg.ingest_i64[BG_I_LATEST_OPTICAL_MASK] = optical_mask
    ing = bg.ing_f64
    for k in range(9):
        ok = fresh9_u8[k] != 0
        if ok:
            qw = phys_q9_wxyz[k, 0]; qx = phys_q9_wxyz[k, 1]; qy = phys_q9_wxyz[k, 2]; qz = phys_q9_wxyz[k, 3]
            a0 = a_world_9x3[k, 0]; a1 = a_world_9x3[k, 1]; a2 = a_world_9x3[k, 2]
            qn2 = qx * qx + qy * qy + qz * qz + qw * qw
            ok = math.isfinite(qn2) and qn2 > 1e-24 and math.isfinite(a0 + a1 + a2)
            if ok:
                ing[ING_Q4 + k * 4 + 0] = qx; ing[ING_Q4 + k * 4 + 1] = qy; ing[ING_Q4 + k * 4 + 2] = qz; ing[ING_Q4 + k * 4 + 3] = qw
                ing[ING_ACC + k * 3 + 0] = a0; ing[ING_ACC + k * 3 + 1] = a1; ing[ING_ACC + k * 3 + 2] = a2
        bg.ingest_u8[BG_U_ING_FRESH_OFF + k] = np.uint8(1 if ok else 0)
    if mode_6t:
        _mirror_ing_slot_njit(bg, 1, 0)
    if not has_l_arm:
        _mirror_ing_slot_njit(bg, 7, 2)
    if not has_r_arm:
        _mirror_ing_slot_njit(bg, 8, 2)
    hok = False
    if nat_ok:
        px = p_hmd3[0]; py = p_hmd3[1]; pz = p_hmd3[2]
        qw = q_hmd_wxyz4[0]; qx = q_hmd_wxyz4[1]; qy = q_hmd_wxyz4[2]; qz = q_hmd_wxyz4[3]
        qn = qx * qx + qy * qy + qz * qz + qw * qw
        if math.isfinite(px + py + pz + qn) and qn > 1e-24:
            hok = True
            ing[ING_HMD_POS + 0] = px; ing[ING_HMD_POS + 1] = py; ing[ING_HMD_POS + 2] = pz
            ing[ING_HMD_Q4 + 0] = qx; ing[ING_HMD_Q4 + 1] = qy; ing[ING_HMD_Q4 + 2] = qz; ing[ING_HMD_Q4 + 3] = qw
    lhv = False
    rhv = False
    if _bgref_is_push_due_njit(bg, now_ns):
        lhv = _pack_hand_xyz_njit(ing, 0, p_lh3[0], p_lh3[1], p_lh3[2]) if lh_ok else _pack_hand_xyz_njit(ing, 0, 0.0, 0.0, 0.0)
        rhv = _pack_hand_xyz_njit(ing, 3, p_rh3[0], p_rh3[1], p_rh3[2]) if rh_ok else _pack_hand_xyz_njit(ing, 3, 0.0, 0.0, 0.0)
    return _bgref_ingest_core_njit(bg, now_ns, mode_6t, has_l_arm, has_r_arm, hok, lhv, rhv, pause_flag)


@njit(nogil=True, cache=True)
def _copy_ring_block_njit(bg: BgRefState, i0: int, cnt: int) -> None:
    i1 = i0 + cnt
    bg.snap_t[i0:i1] = bg.ring_t[i0:i1]
    bg.snap_rc[i0:i1] = bg.ring_rc[i0:i1]
    bg.snap_flags[i0:i1] = bg.ring_flags[i0:i1]
    bg.snap_q3[i0 * 27 : i1 * 27] = bg.ring_q3[i0 * 27 : i1 * 27]
    bg.snap_acc[i0 * 27 : i1 * 27] = bg.ring_acc[i0 * 27 : i1 * 27]
    bg.snap_hp[i0 * 3 : i1 * 3] = bg.ring_hp[i0 * 3 : i1 * 3]
    bg.snap_hq[i0 * 3 : i1 * 3] = bg.ring_hq[i0 * 3 : i1 * 3]
    bg.snap_hand[i0 * 6 : i1 * 6] = bg.ring_hand[i0 * 6 : i1 * 6]


@njit(nogil=True, cache=True)
def bgref_snapshot_for_solve_njit(
    bg: BgRefState, trigger_ns: int, latency_s: float,
    cur_rc: int = -1, cur_recenter_epoch: int = -1,
) -> int:
    bg.solve_u8[BG_SU_SNAP_READY] = 0
    bg.pend_u8[BG_DU_VALID] = 0
    if (bg.ingest_u8[BG_U_ARENA_ALLOCATED] == 0 or bg.ingest_u8[BG_U_ENABLED] == 0
            or bg.ingest_u8[BG_U_PAUSED_CALIB] != 0 or bg.ingest_u8[BG_U_PAUSED_TRACKING] != 0
            or bg.ingest_u8[BG_U_HMD_STABILIZING] != 0):
        return 0
    end_seq = bg.ingest_i64[BG_I_WRITE_COMMIT_SEQ]
    f_seq = bg.ingest_i64[BG_I_VALID_FLOOR_SEQ]
    if end_seq <= f_seq:
        return 0
    m_seq = end_seq - MAX_WIN
    if m_seq < f_seq:
        m_seq = f_seq
    t_end = bg.ring_t[(end_seq - 1) & RING_MASK]
    t_tgt = t_end - WINDOW_S
    s_seq = m_seq
    if bg.ring_t[m_seq & RING_MASK] < t_tgt:
        lo = m_seq
        hi = end_seq - 1
        while lo < hi:
            mid = lo + ((hi - lo) >> 1)
            if bg.ring_t[mid & RING_MASK] < t_tgt:
                lo = mid + 1
            else:
                hi = mid
        s_seq = lo
    n_win = int(end_seq - s_seq)
    if n_win < 25:
        return 0
    p_lo = s_seq - DISCONT_PAD_FRAMES
    if p_lo < f_seq:
        p_lo = f_seq
    n_copy = int(end_seq - p_lo)
    if n_copy > RING_CAP:
        p_lo = end_seq - RING_CAP
        n_copy = RING_CAP
    i0 = int(p_lo & RING_MASK)
    n1 = RING_CAP - i0
    if n1 > n_copy:
        n1 = n_copy
    _copy_ring_block_njit(bg, i0, n1)
    n2 = n_copy - n1
    if n2 > 0:
        _copy_ring_block_njit(bg, 0, n2)
    bg.snap_rst_i32[:, :] = bg.rst_i32[:, :]
    bg.snap_rst_t[:] = bg.rst_t_sec[:]
    bg.snap_rst_f64[:, :] = bg.rst_f64[:, :]
    bg.priors_f64[PR_U_NOM_SNAP : PR_U_NOM_SNAP + 54] = bg.ing_f64[ING_U_NOM : ING_U_NOM + 54]
    bg.priors_f64[PR_U_CH_NOM_SNAP : PR_U_CH_NOM_SNAP + 3] = bg.ing_f64[ING_U_CH_NOM : ING_U_CH_NOM + 3]
    bg.priors_f64[PR_BONES_SNAP : PR_BONES_SNAP + 13] = bg.ing_f64[ING_BONES : ING_BONES + 13]
    ep = bg.ingest_i64[BG_I_SOLVE_EPOCH]
    rc_int = bg.ingest_i64[BG_I_CURRENT_RC]
    ext_rc = cur_rc if cur_rc >= 0 else rc_int
    rec_ep = cur_recenter_epoch if cur_recenter_epoch >= 0 else bg.ingest_i64[BG_I_RECENTER_EPOCH]
    lat_ns = np.int64(int(max(0.0, latency_s) * 1e9))
    pub_at = trigger_ns + lat_ns
    bg.solve_i64[BG_SI_END_SEQ] = end_seq
    bg.solve_i64[BG_SI_VALID_FLOOR_SEQ] = f_seq
    bg.solve_i64[BG_SI_START_SEQ] = s_seq
    bg.solve_i64[BG_SI_N_WIN] = n_win
    bg.solve_i64[BG_SI_SOLVE_EPOCH] = ep
    bg.solve_i64[BG_SI_RC] = rc_int
    bg.solve_i64[BG_SI_EXT_RC] = ext_rc
    bg.solve_i64[BG_SI_MOUNT_EPOCH] = bg.ingest_i64[BG_I_CURRENT_MOUNT_EPOCH]
    bg.solve_i64[BG_SI_RECENTER_EPOCH] = rec_ep
    bg.solve_i64[BG_SI_RST_WRITE_IDX] = bg.ingest_i64[BG_I_RST_WRITE_IDX]
    bg.solve_i64[BG_SI_RST_COUNT] = bg.ingest_i64[BG_I_RST_COUNT]
    bg.solve_i64[BG_SI_OPTICAL_MASK] = bg.ingest_i64[BG_I_LATEST_OPTICAL_MASK]
    bg.solve_i64[BG_SI_TRIGGER_NS] = trigger_ns
    bg.solve_i64[BG_SI_PUBLISH_AT_NS] = pub_at
    f0 = bg.ingest_i64[BG_I_FIRST_TICK_NS]
    bg.solve_f64[BG_SF_T_NOW_SEC] = (trigger_ns - f0) * 1e-9 if f0 != 0 else 0.0
    bg.solve_f64[BG_SF_LAG_S] = bg.ingest_f64[BG_F_NOMINAL_LAG_S]
    raw_stride = bg.ingest_f64[BG_F_SOLVE_STRIDE_S]
    bg.solve_f64[BG_SF_SOLVE_STRIDE_S] = max(1.0, raw_stride) if math.isfinite(raw_stride) else STRIDE_S
    bg.solve_u8[BG_SU_WARM_START] = bg.ingest_u8[BG_U_WARM_START]
    bg.solve_u8[BG_SU_USE_CAL_DEBIAS] = bg.ingest_u8[BG_U_USE_CAL_DEBIAS]
    bg.solve_u8[BG_SU_RUN_MOUNTING] = bg.ingest_u8[BG_U_RUN_MOUNTING_PASS]
    bg.solve_u8[BG_SU_RUN_ARM_FIX_B] = bg.ingest_u8[BG_U_RUN_ARM_FIX_B]
    bg.solve_u8[BG_SU_CALIBRATED_MOUNTING_MODE] = bg.ingest_u8[BG_U_CALIBRATED_MOUNTING_MODE]
    bg.arena_work_f64[WK_SNAP_FROZEN_ONLINE_U : WK_SNAP_FROZEN_ONLINE_U + 54] = bg.ing_f64[ING_FROZEN_ONLINE_U : ING_FROZEN_ONLINE_U + 54]
    bg.solve_i64[BG_SI_SNAP_FROZEN_LOCKED_MASK] = bg.ingest_i64[BG_I_FROZEN_ONLINE_LOCKED_MASK]
    bg.solve_u8[BG_SU_SNAP_HAS_FROZEN_ONLINE_U] = bg.ingest_u8[BG_U_HAS_FROZEN_ONLINE_U]
    pr_mask = bg.ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK]
    bg.ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK] = 0
    bg.solve_i64[BG_SI_SNAP_PENDING_REANCHOR_MASK] = pr_mask
    bg.solve_u8[BG_SU_SNAP_ARM_STATE_VALID] = 0
    bg.solve_u8[BG_SU_SNAP_READY] = 1
    bg.pub_i64[BG_PI_TRIGGER_NS] = trigger_ns
    bg.pub_i64[BG_PI_PUBLISH_AT_NS] = pub_at
    bg.pub_i64[BG_PI_PEND_SOLVE_EPOCH] = ep
    bg.pub_i64[BG_PI_PEND_RECENTER_EPOCH] = rec_ep
    bg.pub_u8[BG_PU_HAS_PENDING] = 1
    return n_win


@njit(nogil=True, cache=True)
def _est_dt_med_njit(ring_t: np.ndarray, seq0: int, n: int, sort_buf: np.ndarray) -> float:
    if n < 2:
        return 0.02
    denom = SORT_BUF_CAP if SORT_BUF_CAP < (n - 1) else (n - 1)
    st = (n - 1) // denom
    if st < 1:
        st = 1
    cnt = 0
    i = 0
    while i < n - 1 and cnt < SORT_BUF_CAP:
        d = ring_t[(seq0 + i + 1) & RING_MASK] - ring_t[(seq0 + i) & RING_MASK]
        if 1e-4 <= d <= 0.15:
            sort_buf[cnt] = d
            cnt += 1
        i += st
    return _median_inplace_njit(sort_buf, cnt) if cnt > 0 else 0.02


@njit(nogil=True, cache=True)
def _find_cal_prior_slot_njit(rc_arr: np.ndarray, target_rc: int) -> int:
    if target_rc < 0:
        return -1
    for i in range(CAL_PRIOR_HIST_CAP):
        if int(rc_arr[i]) == target_rc:
            return i
    return -1


@njit(nogil=True, cache=True)
def _put_cal_prior_in_snap_njit(bg: BgRefState, target_rc: int, yaw9: np.ndarray, locked9: np.ndarray) -> None:
    if target_rc < 0:
        return
    rc_arr = bg.arena_work_i32[WKI_SNAP_CAL_RC : WKI_SNAP_CAL_RC + CAL_PRIOR_HIST_CAP]
    slot = _find_cal_prior_slot_njit(rc_arr, target_rc)
    is_new = slot < 0
    if is_new:
        wr = int(bg.solve_i64[BG_SI_SNAP_CAL_WR])
        slot = wr % CAL_PRIOR_HIST_CAP
        bg.solve_i64[BG_SI_SNAP_CAL_WR] = (slot + 1) % CAL_PRIOR_HIST_CAP
        rc_arr[slot] = np.int32(target_rc)
    off = slot * 9
    if is_new:
        for k in range(9):
            bg.arena_work_f64[WK_SNAP_CAL_YAW + off + k] = yaw9[k]
            bg.arena_work_bool[WKB_SNAP_CAL_LOCK + off + k] = locked9[k]
    else:
        for k in range(9):
            if k != 6 and k != 7 and bg.arena_work_bool[WKB_SNAP_CAL_LOCK + off + k] and (not locked9[k]):
                continue
            bg.arena_work_f64[WK_SNAP_CAL_YAW + off + k] = yaw9[k]
            bg.arena_work_bool[WKB_SNAP_CAL_LOCK + off + k] = locked9[k]
    bg.solve_i64[BG_SI_SNAP_CAL_LAST] = slot


@njit(nogil=True, cache=True)
def _bgref_clear_edge_obs_njit(
    bg: BgRefState, ud: np.ndarray, u_nom: np.ndarray, e: int, mo: int, ml: int, ua: bool,
) -> None:
    for j in range(6):
        ud[e * 6 + j] = u_nom[e * 6 + j]
    gobs = bg.arena_grid_obs
    for lm in range(ml):
        b0 = (mo + lm) * GRID_OBS_STRIDE
        gobs[b0 + GOBS_DNET + e] = 0.0
        gobs[b0 + GOBS_INFE + e] = 0.0
        gobs[b0 + GOBS_RE + e] = 0.0
    if ua:
        for j in range(36):
            bg.arena_strap_f64[0, e * 36 + j] = 0.0
            bg.arena_strap_f64[1, e * 36 + j] = 0.0
        for j in range(6):
            bg.arena_strap_f64[0, 324 + e * 6 + j] = 0.0
            bg.arena_strap_f64[1, 324 + e * 6 + j] = 0.0
        bg.arena_chain_f64[CHN_SEG_MINEIG + e] = 0.0
        bg.arena_chain_f64[CHN_CAL_EDGE_YAW + e] = 0.0
        bg.arena_work_bool[WKB_CAL_EDGE_LOCK + e] = False


@njit(nogil=True, cache=True)
def _bgref_do_edge_njit(
    bg: BgRefState, e: int, so: int, sq0: int, ns: int, nc: int, ua: bool,
    mo: int, ml: int, use_p: bool, dur: float, ap_c: bool, dc: bool, skip_unlk_body: bool,
    acc_ex: bool, ud: np.ndarray, u_nom: np.ndarray, bones: np.ndarray,
    in_cur_ep: bool, has_seg_yc: bool, seg_yc7: np.ndarray,
) -> int:
    g_run = bg.arena_strap_f64[1, :324]
    rhs_run = bg.arena_strap_f64[1, 324:378]
    g_data = bg.arena_strap_f64[0, :324]
    rhs_data = bg.arena_strap_f64[0, 324:378]
    g_exit = bg.arena_strap_f64[2, :324]
    rhs_exit = bg.arena_strap_f64[2, 324:378]
    u_pass1 = bg.arena_chain_f64[CHN_U_PASS1 : CHN_U_PASS1 + 54]
    cal_yaw = bg.arena_chain_f64[CHN_CAL_EDGE_YAW : CHN_CAL_EDGE_YAW + 9]
    cal_lck = bg.arena_work_bool[WKB_CAL_EDGE_LOCK : WKB_CAL_EDGE_LOCK + 9]
    u_frz = bg.arena_work_f64[WK_SNAP_FROZEN_ONLINE_U : WK_SNAP_FROZEN_ONLINE_U + 54]
    use_frz_cand = (
        in_cur_ep
        and (bg.solve_u8[BG_SU_SNAP_HAS_FROZEN_ONLINE_U] != 0)
        and ((int(bg.solve_i64[BG_SI_SNAP_FROZEN_LOCKED_MASK]) & (1 << e)) != 0)
    )
    eig = _solve_edge_strap_njit(
        bg.snap_t, bg.arena_seg_flags, bg.arena_trk_a, bg.arena_trk_b,
        bg.arena_grid_tg, bg.arena_grid_vec64, u_nom, g_run, rhs_run,
        e, so, sq0, ns, nc, ua, mo, ml, use_p,
        bones[BONE_HIP_LEN], bones[BONE_L_CH], bones[BONE_ULEG_LEN],
        bones[BONE_LLEG_LEN], bones[BONE_UARM_LEN], ud, e * 6, ua, g_data, rhs_data,
        use_frz_cand, u_frz,
    )
    ef = 0
    if ua:
        bg.arena_chain_f64[CHN_SEG_MINEIG + e] = eig
        if e < M4A_EDGE_COUNT:
            _accum_edge_rel_rms_njit(bg, e, so, sq0, ns, nc, mo, ml, u_nom, bones)
        if dc:
            dyc_e = 0.0
            if has_seg_yc:
                p_e = int(EDGE_PARENT[e])
                c_e = int(EDGE_CHILD[e])
                yp = seg_yc7[p_e] if (p_e < 7 and math.isfinite(seg_yc7[p_e])) else 0.0
                yc_ = seg_yc7[c_e] if (c_e < 7 and math.isfinite(seg_yc7[c_e])) else 0.0
                dyc_e = yc_ - yp
            _cal_edge_yaw_njit(
                bg.snap_t, bg.arena_seg_flags, bg.arena_trk_a, bg.arena_trk_b,
                u_pass1, e, so, sq0, nc, dur, cal_yaw, cal_lck, dyc_e,
            )
        if acc_ex:
            ef = int(_accum_exit_gram_njit(
                bg.snap_t, bg.arena_seg_flags, bg.arena_trk_a, bg.arena_trk_b,
                bg.arena_grid_tg, bg.arena_grid_vec64, u_pass1, e, so, sq0, ns, nc, mo, ml, g_exit, rhs_exit,
            ))
    _extract_edge_obs_njit(
        bg.snap_t, bg.arena_seg_flags, bg.arena_trk_a, bg.arena_trk_b,
        bg.arena_grid_tg, bg.arena_grid_obs, bg.arena_grid_byte,
        ud, e * 6, e, so, sq0, nc, mo, ml, ap_c, cal_yaw[e], bool(cal_lck[e]), skip_unlk_body,
    )
    return ef


@njit(nogil=True, cache=True)
def _bgref_run_edge_groups_njit(
    bg: BgRefState, s: int, pass_i: int, use_p: bool, acc_ex: bool,
    app_cal: bool, rec_cal: bool, m6: bool, hl: bool, hr: bool, s_seq: int,
    in_cur_ep: bool, has_seg_yc: bool, seg_yc7: np.ndarray,
) -> int:
    so = int(bg.arena_seg_i32[0, s])
    se = int(bg.arena_seg_i32[1, s])
    ns = se - so
    nc = (ns + 1) >> 1
    sq0 = s_seq + so
    dtm = bg.arena_seg_f64[2, s]
    mo = int(bg.arena_seg_i32[4, s])
    ml = int(bg.arena_seg_i32[5, s])
    dur = bg.arena_seg_f64[1, s] - bg.arena_seg_f64[0, s]
    ua = pass_i == 1
    ud = bg.arena_chain_f64[CHN_U_PASS1 : CHN_U_PASS1 + 54] if ua else bg.arena_chain_f64[CHN_U_PASS0 : CHN_U_PASS0 + 54]
    uch = bg.arena_chain_f64[CHN_U_CH1 : CHN_U_CH1 + 3] if ua else bg.arena_chain_f64[CHN_U_CH0 : CHN_U_CH0 + 3]
    ap_c = ua and app_cal
    dc = ua and app_cal and rec_cal
    skip_unlk_body = dc and (dur <= CAL_WINDOW_MAX_S)
    u_nom = bg.priors_f64[PR_U_NOM_SNAP : PR_U_NOM_SNAP + 54]
    u_ch_nom = bg.priors_f64[PR_U_CH_NOM_SNAP : PR_U_CH_NOM_SNAP + 3]
    bones = bg.priors_f64[PR_BONES_SNAP : PR_BONES_SNAP + 13]
    filt_t = bg.arena_filt[0]
    filt_x = bg.arena_filt[1]
    filt_f = bg.arena_filt[2]
    ef_tot = 0
    seg_trk_mask = 0
    _stream_svf4_cache_njit(False, bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, 0, 0.0, 0.0, filt_t, filt_f, filt_x, bg.arena_trk_a)
    if ua and (seg_trk_mask & 1) == 0:
        _accum_trk_quality_stats_njit(bg, so, sq0, ns, nc, dtm, 0, bg.arena_trk_a)
        seg_trk_mask |= 1
    if pass_i == 0:
        _mark_hip_rms_gate_njit(bg.snap_t, bg.arena_seg_flags, bg.arena_trk_a, bg.arena_grid_tg, bg.arena_grid_diag32, bg.arena_grid_byte, so, sq0, nc, mo, ml)
    for gi in range(4):
        e = int(GROUP1_EDGES[gi])
        if not _is_edge_active(e, m6, hl, hr):
            _bgref_clear_edge_obs_njit(bg, ud, u_nom, e, mo, ml, ua)
            continue
        c_slot = int(EDGE_CHILD[e])
        _stream_svf4_cache_njit(False, bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, c_slot, 0.0, 0.0, filt_t, filt_f, filt_x, bg.arena_trk_b)
        if ua and c_slot < MOUNT_SLOTS and (seg_trk_mask & (1 << c_slot)) == 0:
            _accum_trk_quality_stats_njit(bg, so, sq0, ns, nc, dtm, c_slot, bg.arena_trk_b)
            seg_trk_mask |= 1 << c_slot
        ef_tot += _bgref_do_edge_njit(bg, e, so, sq0, ns, nc, ua, mo, ml, use_p, dur, ap_c, dc, skip_unlk_body, acc_ex, ud, u_nom, bones, in_cur_ep, has_seg_yc, seg_yc7)
    if not m6:
        _stream_svf4_cache_njit(False, bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, 1, 0.0, 0.0, filt_t, filt_f, filt_x, bg.arena_trk_a)
        if ua and (seg_trk_mask & 2) == 0:
            _accum_trk_quality_stats_njit(bg, so, sq0, ns, nc, dtm, 1, bg.arena_trk_a)
            seg_trk_mask |= 2
        _stream_svf4_cache_njit(False, bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, 2, 0.0, 0.0, filt_t, filt_f, filt_x, bg.arena_trk_b)
        if ua and (seg_trk_mask & 4) == 0:
            _accum_trk_quality_stats_njit(bg, so, sq0, ns, nc, dtm, 2, bg.arena_trk_b)
            seg_trk_mask |= 4
        ef_tot += _bgref_do_edge_njit(bg, 1, so, sq0, ns, nc, ua, mo, ml, use_p, dur, ap_c, dc, skip_unlk_body, acc_ex, ud, u_nom, bones, in_cur_ep, has_seg_yc, seg_yc7)
        n12 = nc * 12
        for j in range(n12):
            bg.arena_trk_a[j] = bg.arena_trk_b[j]
    else:
        _bgref_clear_edge_obs_njit(bg, ud, u_nom, 1, mo, ml, ua)
        _stream_svf4_cache_njit(False, bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, 2, 0.0, 0.0, filt_t, filt_f, filt_x, bg.arena_trk_a)
        if ua and (seg_trk_mask & 4) == 0:
            _accum_trk_quality_stats_njit(bg, so, sq0, ns, nc, dtm, 2, bg.arena_trk_a)
            seg_trk_mask |= 4
    for gi in range(2):
        e = int(GROUP2_CHEST_PARENT_EDGES[gi])
        if not _is_edge_active(e, m6, hl, hr):
            _bgref_clear_edge_obs_njit(bg, ud, u_nom, e, mo, ml, ua)
            continue
        _stream_svf4_cache_njit(False, bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, int(EDGE_CHILD[e]), 0.0, 0.0, filt_t, filt_f, filt_x, bg.arena_trk_b)
        ef_tot += _bgref_do_edge_njit(bg, e, so, sq0, ns, nc, ua, mo, ml, use_p, dur, ap_c, dc, skip_unlk_body, acc_ex, ud, u_nom, bones, in_cur_ep, has_seg_yc, seg_yc7)
    hs_m = bones[BONE_HEAD_SHIFT]
    nk_m = bones[BONE_NECK_LEN]
    if pass_i == 0:
        _stream_svf4_cache_njit(True, bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, 0, hs_m, nk_m, filt_t, filt_f, filt_x, bg.arena_hmd_ahf)
    _solve_chest_head_u_njit(bg.snap_t, bg.arena_seg_flags, bg.arena_trk_a, bg.arena_hmd_ahf, bg.arena_grid_tg, bg.arena_grid_vec64, u_ch_nom, so, sq0, ns, nc, ua, mo, ml, uch)
    _stream_com_whmd_njit(bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, hs_m, nk_m, uch, filt_f, filt_t, filt_x, bg.arena_trk_b)
    _extract_chest_obs_njit(bg.snap_t, bg.arena_seg_flags, bg.arena_trk_a, bg.arena_trk_b, bg.arena_hmd_ahf, bg.arena_grid_tg, bg.arena_grid_obs, bg.arena_grid_byte, uch, so, sq0, nc, mo, ml, m6)
    for gi in range(2):
        e = int(LEG_EDGES[gi])
        if not _is_edge_active(e, m6, hl, hr):
            _bgref_clear_edge_obs_njit(bg, ud, u_nom, e, mo, ml, ua)
            continue
        p_slot = int(EDGE_PARENT[e])
        c_slot = int(EDGE_CHILD[e])
        _stream_svf4_cache_njit(False, bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, p_slot, 0.0, 0.0, filt_t, filt_f, filt_x, bg.arena_trk_a)
        if ua and p_slot < MOUNT_SLOTS and (seg_trk_mask & (1 << p_slot)) == 0:
            _accum_trk_quality_stats_njit(bg, so, sq0, ns, nc, dtm, p_slot, bg.arena_trk_a)
            seg_trk_mask |= 1 << p_slot
        _stream_svf4_cache_njit(False, bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, sq0, ns, dtm, c_slot, 0.0, 0.0, filt_t, filt_f, filt_x, bg.arena_trk_b)
        if ua and c_slot < MOUNT_SLOTS and (seg_trk_mask & (1 << c_slot)) == 0:
            _accum_trk_quality_stats_njit(bg, so, sq0, ns, nc, dtm, c_slot, bg.arena_trk_b)
            seg_trk_mask |= 1 << c_slot
        ef_tot += _bgref_do_edge_njit(bg, e, so, sq0, ns, nc, ua, mo, ml, use_p, dur, ap_c, dc, skip_unlk_body, acc_ex, ud, u_nom, bones, in_cur_ep, has_seg_yc, seg_yc7)
    return ef_tot


@njit(nogil=True, cache=True)
def _arm_pack_and_bins_njit(
    bg: BgRefState, side: int, ch_h: int, n_segs: int, s_seq: int, we: int,
    t_w0: float, ws: float, sd: float, lua: float, max_nk: float, max_sh: float,
) -> None:
    glw = bg.arena_grid_locw
    gobs = bg.arena_grid_obs
    seg_valid = bg.arena_seg_bool[1]
    seg_start = bg.arena_seg_i32[0]
    seg_end = bg.arena_seg_i32[1]
    seg_t0 = bg.arena_seg_f64[0]
    seg_t1 = bg.arena_seg_f64[1]
    seg_dt = bg.arena_seg_f64[2]
    filt_t = bg.arena_filt[0]; filt_x = bg.arena_filt[1]; filt_f = bg.arena_filt[2]
    asl = 7 + side
    arm_fl = RFLAG_HAS_L_ARM if side == 0 else RFLAG_HAS_R_ARM
    saw_abs = False
    hp_in = False
    hp_ts = -1e9
    t_ch_h = seg_t0[ch_h]
    for wi in range(we):
        ri = (s_seq + wi) & RING_MASK
        pres = (int(bg.snap_flags[ri]) & arm_fl) != 0
        if not pres:
            saw_abs = True
        elif saw_abs:
            t_hp = bg.snap_t[ri]
            if t_hp >= t_ch_h:
                hp_in = True
                hp_ts = t_hp
            saw_abs = False
    n_ok = int(_arm_pack_side_njit(
        bg.snap_t, bg.snap_q3, bg.snap_hand, bg.snap_flags, bg.arena_seg_flags, bg.arena_seg_upy7,
        seg_valid, seg_start, seg_end, seg_dt, glw, ch_h, n_segs, s_seq, side,
        hp_in, hp_ts, t_w0, ws, sd, lua, max_nk, max_sh,
        filt_f, filt_t, filt_x, bg.arena_hmd_ahf, bg.arena_trk_b, bg.arena_trk_a,
    ))
    n_bins = 0
    for s in range(ch_h, n_segs):
        if (not seg_valid[s]) or n_bins >= ARM_HMM_MAX_BINS:
            continue
        t0s = seg_t0[s]; t1s = seg_t1[s]
        dur = max(0.0, t1s - t0s)
        nbs = int(math.ceil(max(dur, ARM_HMM_DT_BIN_S) / ARM_HMM_DT_BIN_S))
        if nbs < 1: nbs = 1
        if nbs > ARM_HMM_MAX_BINS - n_bins: nbs = ARM_HMM_MAX_BINS - n_bins
        bw = (dur / nbs) if dur > 1e-6 else ARM_HMM_DT_BIN_S
        qc = int(round(glw[LOCW_SEG_OK_START + s]))
        s1 = int(round(glw[LOCW_SEG_OK_END + s]))
        for b in range(nbs):
            q0 = qc
            te = (t0s - t_w0) + (b + 1) * bw
            if b == nbs - 1:
                qc = s1
            else:
                while qc < s1 and np.float64(bg.arena_trk_a[qc * ARM_PACK_STRIDE]) < te:
                    qc += 1
            trm = (b + 0.5) * bw
            bo = HMM_BIN_META_OFF + n_bins * HMM_BIN_META_STRIDE
            gobs[bo + BM_TSESS] = t0s + trm
            gobs[bo + BM_TREL] = trm
            gobs[bo + BM_WEFF] = 0.0
            gobs[bo + BM_SEG] = float(s)
            gobs[bo + BM_Q0] = float(q0)
            gobs[bo + BM_Q1] = float(qc)
            gobs[bo + BM_MED_RES] = 0.0
            gobs[bo + BM_MAD_RES] = 0.0
            gobs[bo + BM_THSM] = 0.0
            gobs[bo + BM_SIGLOC] = 90.0
            gobs[bo + BM_SLOC] = 0.0
            gobs[bo + BM_MFAR] = 0.0
            glw[LOCW_BIN_SWAP + n_bins] = 0.0
            glw[LOCW_BIN_HAS_RES + n_bins] = 0.0
            glw[LOCW_BIN_MED_ABS + n_bins] = 0.0
            glw[LOCW_BIN_G45_OK + n_bins] = 0.0
            n_bins += 1
    glw[LOCW_BIN_STEP_HG1 : LOCW_BIN_PRE_HG1 + 2] = 0.0
    if n_bins >= 1:
        slot_bit = 1 << asl
        t_b0 = gobs[HMM_BIN_META_OFF + BM_TSESS]
        m_cur = 0
        for s in range(ch_h, n_segs):
            if not seg_valid[s]:
                continue
            i0 = int(seg_start[s])
            i1 = int(seg_end[s])
            for ii in range(i0 + 1, i1):
                rp = (s_seq + ii - 1) & RING_MASK
                ri = (s_seq + ii) & RING_MASK
                t_p = bg.snap_t[rp]
                t_i = bg.snap_t[ri]
                dt_m = t_i - t_p
                if not (dt_m > 1e-4 and dt_m <= GAP_RESET_S):
                    continue
                fl_p = int(bg.snap_flags[rp])
                fl_i = int(bg.snap_flags[ri])
                if ((fl_p | fl_i) & RFLAG_PAUSE) != 0:
                    continue
                if ((fl_p & fl_i) & slot_bit) == 0:
                    continue
                ao = ri * 27 + asl * 3
                hg_inc = _arm_hg1_excess_sq_njit(
                    np.float64(bg.snap_acc[ao]),
                    np.float64(bg.snap_acc[ao + 1]),
                    np.float64(bg.snap_acc[ao + 2]),
                ) * dt_m
                t_mid = 0.5 * (t_p + t_i)
                if not math.isfinite(t_mid):
                    continue
                if t_mid < t_b0:
                    glw[LOCW_BIN_PRE_HG1 + 0] += dt_m
                    glw[LOCW_BIN_PRE_HG1 + 1] += hg_inc
                else:
                    while m_cur + 1 < n_bins and t_mid >= gobs[HMM_BIN_META_OFF + (m_cur + 1) * HMM_BIN_META_STRIDE + BM_TSESS]:
                        m_cur += 1
                    if m_cur < n_bins - 1:
                        glw[LOCW_BIN_STEP_HG1 + m_cur] += hg_inc
    clean_g45 = 0
    for m in range(n_bins):
        g45 = _arm_eval_bin_g45_precheck_njit(bg.snap_t, bg.snap_q3, bg.snap_hp, bg.arena_trk_a, bg.arena_hmd_ahf, gobs, m, s_seq, asl)
        if g45 > 0:
            glw[LOCW_BIN_G45_OK + m] = 1.0
            clean_g45 += 1
        else:
            glw[LOCW_BIN_G45_OK + m] = 0.0
    mo = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
    glw[mo + ADM_NOK] = float(n_ok)
    glw[mo + ADM_NBINS] = float(n_bins)
    glw[mo + ADM_HOTPLUG] = 1.0 if hp_in else 0.0
    glw[mo + ADM_CLEAN_G45_BINS] = float(clean_g45)


@njit(nogil=True, cache=True)
def _arm_compute_deff_window_curves_njit(
    bg: BgRefState, side: int, ch_h: int, n_segs: int, n_bins: int,
    t_w0: float, t_next: float, use_ws: bool, is_fa: bool, hp_in: bool,
    lua: float, lla: float, d_lo: float, d_hi: float, n_grid: int,
) -> None:
    glw = bg.arena_grid_locw
    gobs = bg.arena_grid_obs
    sort_buf = bg.arena_chain_f64[CHN_SORT_BUF : CHN_SORT_BUF + SORT_BUF_CAP]
    base = side * ARM_DEFF_GRID_MAX
    snap_base = LOCW_ARM_ACC_SNAP_LOSS + base
    win_base = LOCW_ARM_WIN_CURVE + base
    exit_base = LOCW_ARM_EXIT_CURVE + base
    comb_base = LOCW_ARM_COMB_NUM + base
    mo = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
    clean_g45 = int(round(glw[mo + ADM_CLEAN_G45_BINS]))
    dur_g45 = _arm_compute_deff_curve_from_bins_njit(
        bg.arena_trk_a, gobs, glw, ch_h, n_segs, n_bins, True, 0.0, 1e30, lua, lla, d_lo, n_grid, win_base, sort_buf,
    )
    has_g45 = dur_g45 >= 0.0
    win_dur = dur_g45
    has_win = has_g45
    if not has_g45:
        dur_all = _arm_compute_deff_curve_from_bins_njit(
            bg.arena_trk_a, gobs, glw, ch_h, n_segs, n_bins, False, 0.0, 1e30, lua, lla, d_lo, n_grid, win_base, sort_buf,
        )
        if dur_all >= 0.0:
            win_dur = dur_all
            has_win = True
    snap_ex = bg.solve_f64[BG_SF_SNAP_LAST_EXITED_T_SEC]
    ex_min_rel = (snap_ex - t_w0) if (snap_ex > -1e8 and snap_ex > t_w0) else 0.0
    exit_w = 0.0
    if use_ws and t_next > t_w0 + 1.0 and t_next > snap_ex + 1.0 and has_g45:
        dur_ex = _arm_compute_deff_curve_from_bins_njit(
            bg.arena_trk_a, gobs, glw, ch_h, n_segs, n_bins, True, ex_min_rel, t_next - t_w0, lua, lla, d_lo, n_grid, exit_base, sort_buf,
        )
        if dur_ex >= 0.0:
            stride_s = bg.solve_f64[BG_SF_SOLVE_STRIDE_S]
            min_exit_w = 0.5 * min(1.0, max(1.0, stride_s) / 30.0)
            exit_w = max(min_exit_w, min(max(30.0, stride_s), dur_ex) / 10.0)
    acc_w = glw[LOCW_ARM_ACC_SNAP_W + side]
    acc_cleared = False
    hard_clear = False
    if (not use_ws) or is_fa or hp_in:
        if hp_in and acc_w > 0.0:
            acc_cleared = True
            hard_clear = True
        acc_w = 0.0
        for di in range(n_grid):
            glw[snap_base + di] = 0.0
    elif acc_w > 0.0:
        snap_dlo = glw[snap_base + ARM_DEFF_GRID_MAX - 1]
        if (not math.isfinite(snap_dlo)) or abs(snap_dlo - d_lo) > 0.002:
            acc_w = 0.0
            acc_cleared = True
            hard_clear = True
            for di in range(n_grid):
                glw[snap_base + di] = 0.0
    win_w = 0.0
    comb_w = 0.0
    single_d = lla + ARM_HMM_GRIP_CTRL_M
    arm_clean_ok = False
    if has_win:
        win_w = max(1.0, min(120.0, win_dur) / 10.0)
        arm_clean_ok = (clean_g45 >= ARM_DEFF_LR_MIN_G45_BINS) and has_g45
        if acc_w > 0.5 and has_g45 and win_w >= ARM_DEFF_DIV_GUARD_MIN_WIN_W:
            d_acc = _arm_min_deff_grid_parabolic(glw, snap_base, n_grid, d_lo, d_hi, 1.0 / acc_w)
            for di in range(n_grid):
                glw[comb_base + di] = win_w * glw[win_base + di]
            d_cur_reg = _arm_min_combined_deff_with_prior(glw, comb_base, win_w, -1, 0.0, lla, d_lo, d_hi, n_grid)
            if abs(d_cur_reg - d_acc) > ARM_DEFF_DIV_GUARD_M:
                acc_w = 0.0
                acc_cleared = True
                for di in range(n_grid):
                    glw[snap_base + di] = 0.0
        if acc_w > 0.0:
            for di in range(n_grid):
                glw[comb_base + di] = glw[snap_base + di] + win_w * glw[win_base + di]
            comb_w = acc_w + win_w
        else:
            for di in range(n_grid):
                glw[comb_base + di] = win_w * glw[win_base + di]
            comb_w = win_w
        single_d = _arm_min_combined_deff_with_prior(glw, comb_base, comb_w, -1, 0.0, lla, d_lo, d_hi, n_grid)
    elif acc_w > 0.0:
        for di in range(n_grid):
            glw[comb_base + di] = glw[snap_base + di]
        comb_w = acc_w
        single_d = _arm_min_combined_deff_with_prior(glw, comb_base, comb_w, -1, 0.0, lla, d_lo, d_hi, n_grid)
    glw[LOCW_ARM_ACC_SNAP_W + side] = acc_w
    glw[mo + ADM_WIN_W] = win_w
    glw[mo + ADM_EXIT_W] = exit_w
    glw[mo + ADM_COMB_W] = comb_w
    glw[mo + ADM_SINGLE_D] = single_d
    glw[mo + ADM_CLEAN_OK] = 1.0 if arm_clean_ok else 0.0
    glw[mo + ADM_ACC_CLEARED] = 1.0 if acc_cleared else 0.0
    if hard_clear:
        glw[LOCW_ARM_ACC_CAND_ACT + side] = -1.0


@njit(nogil=True, cache=True)
def _arm_select_final_deff_njit(
    glw: np.ndarray, side: int, hl: bool, hr: bool, use_ws: bool, is_fa: bool,
    hp_in: bool, sdp: float, lla: float, d_lo: float, d_hi: float, n_grid: int,
) -> float:
    d_ref = lla + ARM_HMM_GRIP_CTRL_M
    mo = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
    comb_w = glw[mo + ADM_COMB_W]
    if comb_w <= 0.0:
        if use_ws and (not is_fa) and (not hp_in) and sdp > 0.0:
            return min(d_hi, max(d_lo, sdp))
        return d_ref
    other = 1 - side
    omo = LOCW_ARM_DEFF_META + other * ARM_DEFF_META_STRIDE
    use_lr = (
        hl and hr
        and glw[mo + ADM_CLEAN_OK] > 0.5
        and glw[omo + ADM_CLEAN_OK] > 0.5
        and glw[omo + ADM_COMB_W] >= 1.0
        and abs(glw[mo + ADM_SINGLE_D] - glw[omo + ADM_SINGLE_D]) <= ARM_DEFF_LR_GATE_M
    )
    comb_base = LOCW_ARM_COMB_NUM + side * ARM_DEFF_GRID_MAX
    other_comb_base = (LOCW_ARM_COMB_NUM + other * ARM_DEFF_GRID_MAX) if use_lr else -1
    w_use = (comb_w + ARM_DEFF_LR_WEIGHT * glw[omo + ADM_COMB_W]) if use_lr else comb_w
    return _arm_min_combined_deff_with_prior(glw, comb_base, w_use, other_comb_base, ARM_DEFF_LR_WEIGHT, lla, d_lo, d_hi, n_grid)


@njit(nogil=True, cache=True)
def _bgref_run_arm_hmm_njit(
    bg: BgRefState, ep_s: int, n_segs: int, s_seq: int, t_end: float, lag_s: float,
    t_next: float, use_ws: bool, hl: bool, hr: bool, m_deg: np.ndarray, m_f: np.ndarray,
    force_last_side: int = -1,
) -> int:
    arm_out_mask = 0
    bg.arena_arm_out_f32[0] = np.float32(0.0); bg.arena_arm_out_f32[1] = np.float32(0.0)
    bg.arena_arm_out_f32[2] = np.float32(90.0); bg.arena_arm_out_f32[3] = np.float32(90.0)
    bg.arena_work_bool[WKB_ARM_CAND_V : WKB_ARM_CAND_V + 2] = False
    bg.arena_work_i32[WKI_ARM_CAND_RC : WKI_ARM_CAND_RC + 2] = -1
    bg.arena_work_f64[WK_ARM_CAND_T : WK_ARM_CAND_T + 2] = 0.0
    bg.arena_work_bool[WKB_ARM_CAND_V_CH1 : WKB_ARM_CAND_V_CH1 + 2] = False
    bg.arena_work_i32[WKI_ARM_CAND_RC_CH1 : WKI_ARM_CAND_RC_CH1 + 2] = -1
    bg.arena_work_f64[WK_ARM_CAND_T_CH1 : WK_ARM_CAND_T_CH1 + 2] = 0.0
    bg.arena_work_f64[WK_ARM_CAND_DEFF : WK_ARM_CAND_DEFF + 2] = 0.0
    bg.arena_work_f64[WK_ARM_CH2_CAND_M_RAD : WK_ARM_CH2_CAND_M_N + 2] = 0.0
    bg.arena_work_f64[WK_ARM_CH2_CAND_M_T : WK_ARM_CH2_CAND_M_T + 2] = -1e9
    glw = bg.arena_grid_locw
    glw[LOCW_ARM_ACC_CAND_ACT + 0] = 0.0
    glw[LOCW_ARM_ACC_CAND_ACT + 1] = 0.0
    glw[LOCW_ARM_PACKED_SIDE] = -1.0
    for i in range(2 * ARM_DEFF_META_STRIDE):
        glw[LOCW_ARM_DEFF_META + i] = 0.0
    ch2_en = bg.arena_work_f64[WK_ARM_CH2_EN] >= 0.5
    if ch2_en:
        bg.arena_work_f64[WK_ARM_CH2_STATS + 0] += 1.0
    if bg.solve_u8[BG_SU_RUN_ARM_FIX_B] == 0 or ((not hl) and (not hr)):
        return 0
    gobs = bg.arena_grid_obs
    for j in range(2 * ARM_HMM_K):
        glw[LOCW_ARM_PRIOR_SNAP + j] = bg.arena_work_f64[WK_LOG_P_EXIT_ARM + j]
        glw[LOCW_ARM_SNAP_LOGP_CH1 + j] = bg.arena_work_f64[WK_LOG_P_EXIT_ARM_CH1 + j]
    glw[LOCW_ARM_SNAP_META + 0] = 1.0 if bg.arena_work_bool[WKB_ARM_PRIOR_V + 0] else 0.0
    glw[LOCW_ARM_SNAP_META + 1] = 1.0 if bg.arena_work_bool[WKB_ARM_PRIOR_V + 1] else 0.0
    glw[LOCW_ARM_SNAP_META + 2] = float(bg.arena_work_i32[WKI_ARM_PRIOR_RC + 0])
    glw[LOCW_ARM_SNAP_META + 3] = float(bg.arena_work_i32[WKI_ARM_PRIOR_RC + 1])
    glw[LOCW_ARM_SNAP_META + 4] = bg.arena_work_f64[WK_ARM_PRIOR_T + 0]
    glw[LOCW_ARM_SNAP_META + 5] = bg.arena_work_f64[WK_ARM_PRIOR_T + 1]
    glw[LOCW_ARM_SNAP_META + 6] = bg.arena_work_f64[WK_ARM_DEFF_PREV + 0]
    glw[LOCW_ARM_SNAP_META + 7] = bg.arena_work_f64[WK_ARM_DEFF_PREV + 1]
    glw[LOCW_ARM_SNAP_META_CH1 + 0] = 1.0 if bg.arena_work_bool[WKB_ARM_PRIOR_V_CH1 + 0] else 0.0
    glw[LOCW_ARM_SNAP_META_CH1 + 1] = 1.0 if bg.arena_work_bool[WKB_ARM_PRIOR_V_CH1 + 1] else 0.0
    glw[LOCW_ARM_SNAP_META_CH1 + 2] = float(bg.arena_work_i32[WKI_ARM_PRIOR_RC_CH1 + 0])
    glw[LOCW_ARM_SNAP_META_CH1 + 3] = float(bg.arena_work_i32[WKI_ARM_PRIOR_RC_CH1 + 1])
    glw[LOCW_ARM_SNAP_META_CH1 + 4] = bg.arena_work_f64[WK_ARM_PRIOR_T_CH1 + 0]
    glw[LOCW_ARM_SNAP_META_CH1 + 5] = bg.arena_work_f64[WK_ARM_PRIOR_T_CH1 + 1]
    for j in range(2 * ARM_DEFF_GRID_MAX):
        glw[LOCW_ARM_ACC_SNAP_LOSS + j] = bg.arena_work_f64[WK_ARM_DEFF_ACC_LOSS + j]
    glw[LOCW_ARM_ACC_SNAP_W + 0] = bg.arena_work_f64[WK_ARM_DEFF_ACC_W + 0]
    glw[LOCW_ARM_ACC_SNAP_W + 1] = bg.arena_work_f64[WK_ARM_DEFF_ACC_W + 1]
    seg_valid = bg.arena_seg_bool[1]
    seg_start = bg.arena_seg_i32[0]
    seg_end = bg.arena_seg_i32[1]
    seg_rc = bg.arena_seg_i32[2]
    seg_rst = bg.arena_seg_i32[3]
    seg_go = bg.arena_seg_i32[4]
    seg_gl = bg.arena_seg_i32[5]
    chain_id = bg.arena_seg_i32[6]
    seg_at_rc = bg.arena_seg_bool[0]
    seg_t0 = bg.arena_seg_f64[0]
    seg_dt = bg.arena_seg_f64[2]
    ls = n_segs - 1
    while ls > 0 and (not seg_valid[ls]):
        ls -= 1
    if not seg_valid[ls]:
        return 0
    mo_p = int(seg_go[ls]); ml_p = int(seg_gl[ls]); t0_p = seg_t0[ls]
    t_rel_p = max(0.0, max(t0_p, t_end - max(0.0, lag_s)) - t0_p)
    gm_p = mo_p + int(_nearest_grid_local(bg.arena_grid_tg, mo_p, ml_p, t_rel_p))
    if bg.arena_grid_byte[gm_p * GRID_BYTE_STRIDE + GB_OBSST + 2] == OBS_UNOBSERVABLE or np.float64(bg.arena_grid_diag32[gm_p * GRID_DIAG32_STRIDE + GD_SIGSM + 2]) > 15.0:
        return 0
    ch_h = ls
    while ch_h > 0 and chain_id[ch_h - 1] == chain_id[ls]:
        ch_h -= 1
    we = int(seg_end[n_segs - 1])
    any_l = False
    any_r = False
    lr = RFLAG_HAS_L_ARM | RFLAG_LHAND_OK
    rr = RFLAG_HAS_R_ARM | RFLAG_RHAND_OK
    lm_mask = lr | RFLAG_LHAND_FROZEN | RFLAG_PAUSE
    rm_mask = rr | RFLAG_RHAND_FROZEN | RFLAG_PAUSE
    for s in range(ch_h, n_segs):
        if not seg_valid[s]:
            continue
        i0 = int(seg_start[s]); i1 = int(seg_end[s])
        for ii in range(i0, i1):
            fv = int(bg.snap_flags[(s_seq + ii) & RING_MASK])
            if hl and (not any_l) and ((fv & lm_mask) == lr):
                any_l = True
            if hr and (not any_r) and ((fv & rm_mask) == rr):
                any_r = True
            if (any_l or (not hl)) and (any_r or (not hr)):
                break
    if (not any_l) and (not any_r):
        return 0
    bones = bg.priors_f64[PR_BONES_SNAP : PR_BONES_SNAP + 13]
    ws = 0.5 * bones[BONE_SH_W]
    sd = bones[BONE_SH_DIST]
    lua = bones[BONE_UARM_LEN]
    lla = bones[BONE_LARM_LEN]
    max_nk = max(1.45, ws + sd + lua + lla + 0.40)
    max_sh = min(lua + lla + 0.25, 1.10)
    t_w0 = bg.snap_t[s_seq & RING_MASK]
    ch_mr = m_deg[2] * DEG_TO_RAD if m_f[2] > 1e-6 else 0.0
    filt_t = bg.arena_filt[0]; filt_x = bg.arena_filt[1]; filt_f = bg.arena_filt[2]
    _arm_hmm_prestep_njit(
        bg.snap_t, bg.snap_q3, bg.snap_hp, bg.snap_hq, bg.arena_grid_tg, bg.arena_grid_vec64,
        seg_valid, seg_start, seg_end, seg_dt, seg_go, seg_gl,
        ch_h, ep_s, n_segs, s_seq, bones[BONE_HEAD_SHIFT], bones[BONE_NECK_LEN],
        ch_mr, filt_f, filt_t, filt_x, bg.arena_hmd_ahf, bg.arena_trk_b,
    )
    chain_dhw = bg.arena_chain_f64[CHN_DHW : CHN_DHW + 72]
    chain_ldiff = bg.arena_chain_f64[CHN_LDIFF : CHN_LDIFF + 72]
    sort_buf = bg.arena_chain_f64[CHN_SORT_BUF : CHN_SORT_BUF + SORT_BUF_CAP]
    arm_cand_v = bg.arena_work_bool[WKB_ARM_CAND_V : WKB_ARM_CAND_V + 2]
    arm_cand_rc = bg.arena_work_i32[WKI_ARM_CAND_RC : WKI_ARM_CAND_RC + 2]
    arm_cand_t = bg.arena_work_f64[WK_ARM_CAND_T : WK_ARM_CAND_T + 2]
    arm_cand_v_ch1 = bg.arena_work_bool[WKB_ARM_CAND_V_CH1 : WKB_ARM_CAND_V_CH1 + 2]
    arm_cand_rc_ch1 = bg.arena_work_i32[WKI_ARM_CAND_RC_CH1 : WKI_ARM_CAND_RC_CH1 + 2]
    arm_cand_t_ch1 = bg.arena_work_f64[WK_ARM_CAND_T_CH1 : WK_ARM_CAND_T_CH1 + 2]
    d_lo = max(0.05, lla - 0.06)
    d_hi = lla + 0.145
    n_grid = min(ARM_DEFF_GRID_MAX - 1, int(((d_hi - d_lo) / 0.01) + 1e-6) + 1)
    rt_h = int(seg_rst[ch_h])
    is_fa = bool(seg_at_rc[ch_h]) and (rt_h == 2 or rt_h == 3 or rt_h == 6)
    # Pass 1: Per-arm G2 pack, bin partition, G4/G5(b) pre-check, and streaming d_eff curves
    packed_side = -1
    for side in range(2):
        if side == 0:
            if not (hl and any_l):
                continue
        else:
            if not (hr and any_r):
                continue
        _arm_pack_and_bins_njit(bg, side, ch_h, n_segs, s_seq, we, t_w0, ws, sd, lua, max_nk, max_sh)
        packed_side = side
        mo = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
        n_ok = int(round(glw[mo + ADM_NOK]))
        n_bins = int(round(glw[mo + ADM_NBINS]))
        hp_in = glw[mo + ADM_HOTPLUG] > 0.5
        spv = glw[LOCW_ARM_SNAP_META + side] > 0.5
        sprc = int(round(glw[LOCW_ARM_SNAP_META + 2 + side]))
        use_ep = use_ws and (ch_h == 0) and spv and (sprc == int(seg_rc[0])) and (not is_fa) and (not hp_in)
        snap_acc_w = glw[LOCW_ARM_ACC_SNAP_W + side]
        if snap_acc_w > 0.0:
            snap_dlo = glw[LOCW_ARM_ACC_SNAP_LOSS + side * ARM_DEFF_GRID_MAX + ARM_DEFF_GRID_MAX - 1]
            dlo_mm = use_ws and (not is_fa) and ((not math.isfinite(snap_dlo)) or abs(snap_dlo - d_lo) > 0.002)
            if hp_in or dlo_mm:
                glw[LOCW_ARM_ACC_CAND_ACT + side] = -1.0
        if (n_ok < 10 and (not use_ep)) or n_bins == 0:
            continue
        _arm_compute_deff_window_curves_njit(
            bg, side, ch_h, n_segs, n_bins, t_w0, t_next, use_ws, is_fa, hp_in, lua, lla, d_lo, d_hi, n_grid,
        )
    # Pass 2: Final d_eff (0.5x G45-gated L+R pooling), G3..G8 circular HMM, Channel 2 & publication
    if force_last_side == 0 or force_last_side == 1:
        first_side = 1 - force_last_side
    else:
        first_side = 1 if packed_side == 1 else 0
    for pass_idx in range(2):
        side = first_side if pass_idx == 0 else (1 - first_side)
        if side == 0:
            if not (hl and any_l):
                continue
        else:
            if not (hr and any_r):
                continue
        asl = 7 + side
        sgn = -1.0 if side == 0 else 1.0
        oh_fl = RFLAG_RHAND_OK if side == 0 else RFLAG_LHAND_OK
        oh_fr = RFLAG_RHAND_FROZEN if side == 0 else RFLAG_LHAND_FROZEN
        oh_off = (1 - side) * 3
        spv = glw[LOCW_ARM_SNAP_META + side] > 0.5
        sprc = int(round(glw[LOCW_ARM_SNAP_META + 2 + side]))
        spt = glw[LOCW_ARM_SNAP_META + 4 + side]
        sdp = glw[LOCW_ARM_SNAP_META + 6 + side]
        spv_ch1 = glw[LOCW_ARM_SNAP_META_CH1 + side] > 0.5
        sprc_ch1 = int(round(glw[LOCW_ARM_SNAP_META_CH1 + 2 + side]))
        spt_ch1 = glw[LOCW_ARM_SNAP_META_CH1 + 4 + side]
        mo = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
        n_ok = int(round(glw[mo + ADM_NOK]))
        n_bins = int(round(glw[mo + ADM_NBINS]))
        hp_in = glw[mo + ADM_HOTPLUG] > 0.5
        use_ep = use_ws and (ch_h == 0) and spv and (sprc == int(seg_rc[0])) and (not is_fa) and (not hp_in)
        use_ep_ch1 = use_ws and (ch_h == 0) and spv_ch1 and (sprc_ch1 == int(seg_rc[0])) and (not is_fa) and (not hp_in)
        if (n_ok < 10 and (not use_ep) and (not use_ep_ch1)) or n_bins == 0:
            continue
        if side != packed_side:
            _arm_pack_and_bins_njit(bg, side, ch_h, n_segs, s_seq, we, t_w0, ws, sd, lua, max_nk, max_sh)
            packed_side = side
        deff = _arm_select_final_deff_njit(glw, side, hl, hr, use_ws, is_fa, hp_in, sdp, lla, d_lo, d_hi, n_grid)
        glw[mo + ADM_ORIG_D] = deff
        for mm in range(n_bins):
            _arm_eval_bin_ll_njit(bg.snap_t, bg.snap_q3, bg.snap_hp, bg.snap_hand, bg.snap_flags, bg.arena_trk_a, bg.arena_trk_b, bg.arena_hmd_ahf, gobs, glw, mm, s_seq, asl, sgn, ws, sd, lua, lla, deff, oh_fl, oh_fr, oh_off)
        deff_bins = np.full(n_bins, deff, np.float64)
        bm_v = 0.0; bc = 0; ss_ = 0; ssg = 0; as_ = 0; asg = 0; swb = -1; aswb = -1
        for m in range(n_bins):
            hr_ = glw[LOCW_BIN_HAS_RES + m]
            bo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
            if hr_ < 0.5 or glw[LOCW_BIN_SWAP + m] > 0.5 or gobs[bo + BM_MAD_RES] > 0.015:
                ss_ = 0; ssg = 0; as_ = 0; asg = 0
                continue
            mr_ = gobs[bo + BM_MED_RES]; mar_ = glw[LOCW_BIN_MED_ABS + m]
            bf = (mar_ > 0.055) or (hr_ >= 1.5)
            ac = 0 if (not bf) else (1 if mr_ > 0.05 else (-1 if mr_ < -0.05 else 0))
            if ac != 0:
                as_ = (as_ + 1) if (ac == asg) else 1
                asg = ac
                if as_ >= 2 and aswb < 0:
                    aswb = m - 1
            else:
                as_ = 0; asg = 0
            if bc == 0:
                if not bf:
                    bm_v = mr_; bc = 1
            else:
                dl = mr_ - bm_v
                sc = 0 if (not bf) else (1 if dl > 0.05 else (-1 if dl < -0.05 else 0))
                if sc != 0:
                    ss_ = (ss_ + 1) if (sc == ssg) else 1
                    ssg = sc
                    if ss_ >= 2:
                        swb = m - 1
                        break
                else:
                    ss_ = 0; ssg = 0
                    if not bf:
                        bm_v = (bm_v * bc + mr_) / (bc + 1)
                        bc += 1
        swb_eff = swb if swb >= 0 else aswb
        g6_switched = False
        if swb_eff >= 0:
            sq = int(round(gobs[HMM_BIN_META_OFF + swb_eff * HMM_BIN_META_STRIDE + BM_Q0]))
            dp_ = _arm_estimate_deff_njit(bg.arena_trk_a, sq, n_ok, lua, lla, 0.0, False)
            dpr = _arm_estimate_deff_njit(bg.arena_trk_a, 0, sq, lua, lla, 0.0, False) if (swb_eff > 0 and sq >= 15) else deff
            if abs(dp_ - deff) > 0.03 or abs(dpr - deff) > 0.03:
                cnt0 = 0
                for mm in range(swb_eff, n_bins):
                    if glw[LOCW_BIN_HAS_RES + mm] > 0.5 and glw[LOCW_BIN_SWAP + mm] < 0.5:
                        sort_buf[cnt0] = glw[LOCW_BIN_MED_ABS + mm]
                        cnt0 += 1
                om0 = max(0.0, _median_inplace_njit(sort_buf, cnt0) if cnt0 >= 2 else -1.0)
                d0 = deff
                for mm in range(swb_eff, n_bins):
                    _arm_eval_bin_ll_njit(bg.snap_t, bg.snap_q3, bg.snap_hp, bg.snap_hand, bg.snap_flags, bg.arena_trk_a, bg.arena_trk_b, bg.arena_hmd_ahf, gobs, glw, mm, s_seq, asl, sgn, ws, sd, lua, lla, dp_, oh_fl, oh_fr, oh_off)
                cnt1 = 0
                for mm in range(swb_eff, n_bins):
                    if glw[LOCW_BIN_HAS_RES + mm] > 0.5 and glw[LOCW_BIN_SWAP + mm] < 0.5:
                        sort_buf[cnt1] = glw[LOCW_BIN_MED_ABS + mm]
                        cnt1 += 1
                pm_ = _median_inplace_njit(sort_buf, cnt1) if cnt1 >= 2 else -1.0
                pm1 = 1.0 if pm_ < 0.0 else pm_
                if pm1 < 0.035 and pm1 < om0 - 0.010:
                    deff = dp_
                    g6_switched = True
                    for mm in range(swb_eff, n_bins): deff_bins[mm] = dp_
                    if swb_eff > 0 and abs(dpr - d0) > 0.015:
                        for mm in range(swb_eff):
                            deff_bins[mm] = dpr
                            _arm_eval_bin_ll_njit(bg.snap_t, bg.snap_q3, bg.snap_hp, bg.snap_hand, bg.snap_flags, bg.arena_trk_a, bg.arena_trk_b, bg.arena_hmd_ahf, gobs, glw, mm, s_seq, asl, sgn, ws, sd, lua, lla, dpr, oh_fl, oh_fr, oh_off)
                else:
                    for mm in range(swb_eff, n_bins):
                        _arm_eval_bin_ll_njit(bg.snap_t, bg.snap_q3, bg.snap_hp, bg.snap_hand, bg.snap_flags, bg.arena_trk_a, bg.arena_trk_b, bg.arena_hmd_ahf, gobs, glw, mm, s_seq, asl, sgn, ws, sd, lua, lla, d0, oh_fl, oh_fr, oh_off)
        ab_ch1 = 0; sb_ch1 = 0; ch2_bins_used = 0
        ch1_weff = np.zeros(n_bins, np.float64)
        for mm in range(n_bins):
            w1 = gobs[HMM_BIN_META_OFF + mm * HMM_BIN_META_STRIDE + BM_WEFF]
            ch1_weff[mm] = w1
            if w1 > 0.0: ab_ch1 += 1
            if glw[LOCW_BIN_SWAP + mm] > 0.5: sb_ch1 += 1
        if ch2_en:
            bg.arena_work_f64[WK_ARM_CH2_STATS + 5 + side] += float(ab_ch1)
            if not (sb_ch1 >= 1 and sb_ch1 >= ab_ch1):
                ch2_pack = _arm_pack_ch2_njit(bg.snap_t, bg.snap_q3, seg_valid, seg_start, seg_end, seg_dt, ch_h, n_segs, s_seq, asl, sgn * ws, sd, n_ok, filt_f, filt_t, filt_x, bg.arena_hmd_ahf, bg.arena_trk_b, bg.arena_trk_a)
                m_cur = bg.arena_work_f64[WK_ARM_CH2_M_RAD + side]
                m_val = bg.arena_work_f64[WK_ARM_CH2_M_VALID + side]
                m_n = bg.arena_work_f64[WK_ARM_CH2_M_N + side]
                m_t = bg.arena_work_f64[WK_ARM_CH2_M_T + side]
                if hp_in:
                    m_cur = 0.0; m_val = 0.0; m_n = 0.0; m_t = -1e9
                if ab_ch1 >= (0 if use_ep_ch1 else 2):
                    gobs_tmp = gobs.copy()
                    _arm_circular_hmm_1d_njit(gobs_tmp, glw, chain_dhw, chain_ldiff, seg_t0, seg_rc, arm_cand_v_ch1, arm_cand_rc_ch1, arm_cand_t_ch1, side, asl, n_bins, is_fa, use_ep_ch1, spt_ch1, t_next, use_ws, LOCW_ARM_SNAP_LOGP_CH1, LOCW_ARM_CAND_LOGP_CH1)
                    if ab_ch1 >= 1:
                        psi_c = np.zeros(n_bins, np.float64); msk_c = np.zeros(n_bins, np.bool_)
                        for mm in range(n_bins):
                            if glw[LOCW_BIN_SWAP + mm] > 0.5: continue
                            bmo = HMM_BIN_META_OFF + mm * HMM_BIN_META_STRIDE
                            if gobs_tmp[bmo + BM_SIGLOC] <= ARM_CH2_SIG_CAL_MAX_DEG and gobs_tmp[bmo + BM_SLOC] >= ARM_HMM_G8_SLOC_MIN and gobs_tmp[bmo + BM_MFAR] >= ARM_HMM_G8_MFAR_MIN_NATS:
                                t_mm = gobs[bmo + BM_TSESS]; near_c1 = False
                                for j1 in range(n_bins):
                                    if ch1_weff[j1] > 0.0 and abs(gobs[HMM_BIN_META_OFF + j1 * HMM_BIN_META_STRIDE + BM_TSESS] - t_mm) <= ARM_CH2_NEAR_C1_S:
                                        near_c1 = True; break
                                if near_c1:
                                    psi_c[mm] = gobs_tmp[bmo + BM_THSM]; msk_c[mm] = True
                        ok_cal, m_win = _arm_cal_m_ua_eff_njit(bg.arena_trk_a, ch2_pack, gobs, n_bins, psi_c, msk_c, deff_bins, lua, sgn)
                        if ok_cal:
                            if m_val < 0.5:
                                m_cur = m_win; m_val = 1.0; m_n = 1.0; m_t = t_end
                            else:
                                stride_s_m = max(1.0, bg.solve_f64[BG_SF_SOLVE_STRIDE_S])
                                if m_t > -1e8:
                                    dt_m = max(0.0, t_end - m_t)
                                else:
                                    dt_m = stride_s_m
                                if dt_m > 1e-6:
                                    dt_eff = min(dt_m, 30.0)
                                    dn = dt_eff / 30.0
                                    alp_ss = 1.0 - math.exp(-dt_eff / ARM_CH2_M_TAU_S)
                                    alp = max(alp_ss, dn / (m_n + dn)) if m_n < 3.0 else alp_ss
                                    m_cur = wrap_rad(m_cur + alp * wrap_rad(m_win - m_cur))
                                    if m_cur > ARM_CH2_M_CLAMP_RAD: m_cur = ARM_CH2_M_CLAMP_RAD
                                    elif m_cur < -ARM_CH2_M_CLAMP_RAD: m_cur = -ARM_CH2_M_CLAMP_RAD
                                    m_n += dn
                                    m_t = t_end
                bg.arena_work_f64[WK_ARM_CH2_CAND_M_RAD + side] = m_cur
                bg.arena_work_f64[WK_ARM_CH2_CAND_M_VALID + side] = m_val
                bg.arena_work_f64[WK_ARM_CH2_CAND_M_N + side] = m_n
                bg.arena_work_f64[WK_ARM_CH2_CAND_M_T + side] = m_t
                if m_val > 0.5:
                    ch2_bins_used = 0
                    for mm in range(n_bins):
                        if glw[LOCW_BIN_SWAP + mm] > 0.5: continue
                        wb_p = _arm_eval_bin_ch2_ll_njit(bg.snap_t, bg.snap_q3, bg.snap_hp, bg.snap_flags, bg.arena_trk_a, bg.arena_trk_b, bg.arena_hmd_ahf, ch2_pack, gobs, glw, mm, s_seq, asl, sgn, ws, sd, lua, deff_bins[mm], m_cur, oh_fl, oh_fr, ch1_weff[mm] > 0.0)
                        if wb_p > 0.0: ch2_bins_used += 1
                    if ch2_bins_used > 0:
                        bg.arena_work_f64[WK_ARM_CH2_STATS + 1 + side] += 1.0
                        bg.arena_work_f64[WK_ARM_CH2_STATS + 3 + side] += float(ch2_bins_used)
        ab = 0; sb = 0
        for mm in range(n_bins):
            if gobs[HMM_BIN_META_OFF + mm * HMM_BIN_META_STRIDE + BM_WEFF] > 0.0:
                ab += 1
            if glw[LOCW_BIN_SWAP + mm] > 0.5:
                sb += 1
        if sb >= 1 and sb >= ab:
            arm_cand_v_ch1[side] = False
            arm_cand_rc_ch1[side] = -1
            arm_cand_t_ch1[side] = 0.0
            continue
        if ab == 0 and (not use_ep):
            continue
        _arm_circular_hmm_1d_njit(gobs, glw, chain_dhw, chain_ldiff, seg_t0, seg_rc, arm_cand_v, arm_cand_rc, arm_cand_t, side, asl, n_bins, is_fa, use_ep, spt, t_next, use_ws)
        lb0 = -1; lb1 = -1
        for mm in range(n_bins):
            if int(round(gobs[HMM_BIN_META_OFF + mm * HMM_BIN_META_STRIDE + BM_SEG])) == ls:
                if lb0 < 0:
                    lb0 = mm
                lb1 = mm + 1
        if lb0 < 0:
            continue
        lfd = int(_sym9_idx(asl, asl))
        b0o = HMM_BIN_META_OFF + lb0 * HMM_BIN_META_STRIDE
        n_ls_bins = lb1 - lb0
        if ch2_bins_used == 0 and ab_ch1 >= 1:
            if bg.solve_u8[BG_SU_SNAP_ARM_STATE_VALID] != 0:
                psi_prev_deg = bg.solve_f64[BG_SF_SNAP_ARM_PSI_L if side == 0 else BG_SF_SNAP_ARM_PSI_R]
                is_anch = bg.solve_u8[BG_SU_SNAP_ARM_ANCHORED_L if side == 0 else BG_SU_SNAP_ARM_ANCHORED_R] != 0
            else:
                pub_has = (bg.pub_u8[BG_PU_VALID] != 0) and (int(bg.pub_i64[BG_PI_RC]) == int(seg_rc[ls])) and ((int(bg.pub_i64[BG_PI_ARM_MASK]) & (1 << side)) != 0)
                psi_prev_deg = bg.pub_psi[asl] if pub_has else 0.0
                is_anch = pub_has
            if not is_anch:
                nm_p = lb0
                best_dt_p = abs(gobs[HMM_BIN_META_OFF + lb0 * HMM_BIN_META_STRIDE + BM_TREL] - t_rel_p)
                for mm in range(lb0 + 1, lb1):
                    dd = abs(gobs[HMM_BIN_META_OFF + mm * HMM_BIN_META_STRIDE + BM_TREL] - t_rel_p)
                    if dd < best_dt_p:
                        best_dt_p = dd
                        nm_p = mm
                nmo_p = HMM_BIN_META_OFF + nm_p * HMM_BIN_META_STRIDE
                sg_p = gobs[nmo_p + BM_SIGLOC]
                if (ab >= 2 or use_ep) and gobs[nmo_p + BM_SLOC] >= ARM_HMM_G8_SLOC_MIN and sg_p <= ARM_HMM_G8_SIG_MAX_DEG and gobs[nmo_p + BM_MFAR] >= ARM_HMM_G8_MFAR_MIN_NATS:
                    psi_cand_deg = wrap_deg(_interp_strided_yaw(gobs, b0o + BM_TREL, HMM_BIN_META_STRIDE, gobs, b0o + BM_THSM, HMM_BIN_META_STRIDE, n_ls_bins, t_rel_p) * RAD_TO_DEG)
                    if abs(wrap_deg(psi_cand_deg - psi_prev_deg)) < ARM_CH1_SCHUR_GUARD_DPSI_DEG:
                        sch_g = _arm_ch1_fisher_schur_njit(bg.arena_trk_a, gobs, glw, ch1_weff, deff_bins, n_bins, lua)
                        if sch_g < ARM_CH1_SCHUR_GUARD_MAX:
                            for mm in range(n_bins):
                                if ch1_weff[mm] > 0.0 and glw[LOCW_BIN_SWAP + mm] < 0.5:
                                    llo_m = HMM_LL_OFF + mm * ARM_HMM_K
                                    for kk in range(ARM_HMM_K):
                                        gobs[llo_m + kk] *= sch_g
                            _arm_circular_hmm_1d_njit(gobs, glw, chain_dhw, chain_ldiff, seg_t0, seg_rc, arm_cand_v, arm_cand_rc, arm_cand_t, side, asl, n_bins, is_fa, use_ep, spt, t_next, use_ws)
        for pass_pub in range(2):
            n_iter = ml_p if pass_pub == 0 else 1
            for lm in range(n_iter):
                gm_i = (mo_p + lm) if pass_pub == 0 else gm_p
                tr_i = bg.arena_grid_tg[mo_p + lm] if pass_pub == 0 else t_rel_p
                nm = lb0
                best_dt = abs(gobs[HMM_BIN_META_OFF + lb0 * HMM_BIN_META_STRIDE + BM_TREL] - tr_i)
                for mm in range(lb0 + 1, lb1):
                    dd = abs(gobs[HMM_BIN_META_OFF + mm * HMM_BIN_META_STRIDE + BM_TREL] - tr_i)
                    if dd < best_dt:
                        best_dt = dd
                        nm = mm
                nmo = HMM_BIN_META_OFF + nm * HMM_BIN_META_STRIDE
                sg_ = gobs[nmo + BM_SIGLOC]
                if (ab >= 2 or use_ep) and gobs[nmo + BM_SLOC] >= ARM_HMM_G8_SLOC_MIN and sg_ <= ARM_HMM_G8_SIG_MAX_DEG and gobs[nmo + BM_MFAR] >= ARM_HMM_G8_MFAR_MIN_NATS:
                    sfr = max(sg_, ARM_HMM_PUB_SIG_FLOOR_DEG) * DEG_TO_RAD
                    bg.arena_grid_vec64[gm_i * GRID_VEC64_STRIDE + GV_THSM + asl] = _interp_strided_yaw(gobs, b0o + BM_TREL, HMM_BIN_META_STRIDE, gobs, b0o + BM_THSM, HMM_BIN_META_STRIDE, n_ls_bins, tr_i)
                    bg.arena_grid_diag32[gm_i * GRID_DIAG32_STRIDE + GD_SIGSM + asl] = np.float32(sg_)
                    bg.arena_grid_byte[gm_i * GRID_BYTE_STRIDE + GB_OBSST + asl] = np.uint8(OBS_OBSERVED if gobs[nmo + BM_WEFF] > 0.0 else OBS_BRIDGED)
                    bg.arena_grid_lf[gm_i * GRID_LF_STRIDE + lfd] = 1.0 / (sfr * sfr)
                    if pass_pub == 1:
                        arm_out_mask |= 1 << side
                        bg.arena_arm_out_f32[side] = np.float32(deff)
                        bg.arena_arm_out_f32[2 + side] = np.float32(sg_)
                        bg.arena_work_f64[WK_ARM_CAND_DEFF + side] = deff
                        exit_w = glw[mo + ADM_EXIT_W]
                        acc_cleared = glw[mo + ADM_ACC_CLEARED] > 0.5
                        if g6_switched:
                            glw[LOCW_ARM_ACC_CAND_ACT + side] = -1.0
                        elif use_ws and exit_w > 0.0:
                            base = side * ARM_DEFF_GRID_MAX
                            snap_base = LOCW_ARM_ACC_SNAP_LOSS + base
                            exit_base = LOCW_ARM_EXIT_CURVE + base
                            cand_base = LOCW_ARM_ACC_CAND_LOSS + base
                            prev_w = glw[LOCW_ARM_ACC_SNAP_W + side]
                            snap_ex_a = bg.solve_f64[BG_SF_SNAP_LAST_EXITED_T_SEC]
                            stride_a = max(1.0, bg.solve_f64[BG_SF_SOLVE_STRIDE_S])
                            exit_dt_a = (t_next - snap_ex_a) if (snap_ex_a > -1e8 and t_next > snap_ex_a + 1e-6) else stride_a
                            acc_decay = math.exp(-exit_dt_a / ARM_DEFF_ACC_TAU_S)
                            next_w = prev_w * acc_decay + exit_w
                            for di in range(n_grid):
                                glw[cand_base + di] = glw[snap_base + di] * acc_decay + exit_w * glw[exit_base + di]
                            if next_w > ARM_DEFF_ACC_W_MAX:
                                sc = ARM_DEFF_ACC_W_MAX / next_w
                                for di in range(n_grid):
                                    glw[cand_base + di] *= sc
                                next_w = ARM_DEFF_ACC_W_MAX
                            for di in range(n_grid, ARM_DEFF_GRID_MAX - 1):
                                glw[cand_base + di] = 0.0
                            glw[cand_base + ARM_DEFF_GRID_MAX - 1] = d_lo
                            glw[LOCW_ARM_ACC_CAND_W + side] = next_w
                            glw[LOCW_ARM_ACC_CAND_ACT + side] = 1.0
                        elif acc_cleared:
                            glw[LOCW_ARM_ACC_CAND_ACT + side] = -1.0
                else:
                    bg.arena_grid_diag32[gm_i * GRID_DIAG32_STRIDE + GD_SIGSM + asl] = np.float32(90.0)
                    bg.arena_grid_byte[gm_i * GRID_BYTE_STRIDE + GB_OBSST + asl] = np.uint8(OBS_UNOBSERVABLE)
                    bg.arena_grid_lf[gm_i * GRID_LF_STRIDE + lfd] = 0.0
                    if pass_pub == 1:
                        arm_out_mask &= ~(1 << side)
                        bg.arena_arm_out_f32[side] = np.float32(0.0)
                        bg.arena_arm_out_f32[2 + side] = np.float32(90.0)
    glw[LOCW_ARM_PACKED_SIDE] = float(packed_side)
    return arm_out_mask


@njit(nogil=True, cache=True)
def _bgref_zero_pend_slot_njit(bg: BgRefState, k: int) -> None:
    for j in range(9):
        bg.pend_lsp[k * 9 + j] = 0.0
        bg.pend_lsp[j * 9 + k] = 0.0
    bg.pend_psi[k] = 0.0
    bg.pend_sig[k] = 90.0
    bg.pend_obs[k] = np.int32(OBS_UNOBSERVABLE)


@njit(nogil=True, cache=True)
def _bgref_clr_pend_edge_njit(bg: BgRefState, e: int, u_nom: np.ndarray) -> None:
    for j in range(6):
        bg.pend_u_bg[e, j] = u_nom[e * 6 + j]
        bg.pend_rhs_bg[e, j] = 0.0
        bg.pend_u_win_bg[e, j] = u_nom[e * 6 + j]
    for j in range(36):
        bg.pend_g_bg[e, j] = 0.0
    bg.pend_me[e] = 0.0
    bg.pend_edge_b[0, e] = False
    bg.pend_edge_b[1, e] = False
    bg.pend_edge_b[2, e] = False
    bg.pend_i64[BG_DI_WINDOW_STRAP_CLEAN_MASK] &= ~(1 << e)


@njit(nogil=True, cache=True)
def _bgref_zero_pend_inactive_njit(bg: BgRefState, m6: bool, hl: bool, hr: bool) -> None:
    for k in range(9):
        if not _is_slot_active_njit(k, m6, hl, hr):
            _bgref_zero_pend_slot_njit(bg, k)


@njit(nogil=True, cache=True)
def _bgref_zero_pend_optical_njit(bg: BgRefState, mask: int, u_nom: np.ndarray) -> None:
    if mask == 0:
        return
    for k in range(9):
        if (mask & (1 << k)) == 0:
            continue
        _bgref_zero_pend_slot_njit(bg, k)
        if 7 <= k <= 8:
            ai = k - 7
            bg.pend_i64[BG_DI_ARM_MASK] &= ~(1 << ai)
            bg.pend_arm_f32[0, ai] = np.float32(0.0)
            bg.pend_arm_f32[1, ai] = np.float32(90.0)
        if k < 7:
            bg.pend_mount[0, k] = 0.0
            bg.pend_mount[1, k] = 0.0
    for e in range(9):
        if (mask & ((1 << int(EDGE_PARENT[e])) | (1 << int(EDGE_CHILD[e])))) != 0:
            _bgref_clr_pend_edge_njit(bg, e, u_nom)


@njit(nogil=True, cache=True)
def _bgref_populate_pend_njit(
    bg: BgRefState, n_segs: int, t_end: float, lag_s: float, m_ep: int,
    m6: bool, hl: bool, hr: bool, am: int, m_deg: np.ndarray, m_f: np.ndarray,
    optical_mask: int, u_nom: np.ndarray,
) -> float:
    seg_valid = bg.arena_seg_bool[1]
    ls = n_segs - 1
    while ls > 0 and (not seg_valid[ls]):
        ls -= 1
    mo = int(bg.arena_seg_i32[4, ls])
    ml = int(bg.arena_seg_i32[5, ls])
    t0 = bg.arena_seg_f64[0, ls]
    gm = mo + int(_nearest_grid_local(bg.arena_grid_tg, mo, ml, max(0.0, max(t0, t_end - max(0.0, lag_s)) - t0)))
    _bgref_clear_pend_arrays_njit(bg)
    bg.solve_i64[BG_SI_SOLVE_SEQ_COUNTER] += 1
    t_pub = t0 + bg.arena_grid_tg[gm]
    bg.pend_i64[BG_DI_SOLVE_SEQ] = bg.solve_i64[BG_SI_SOLVE_SEQ_COUNTER]
    bg.pend_i64[BG_DI_RC] = int(bg.arena_seg_i32[2, ls])
    bg.pend_i64[BG_DI_MOUNT_EPOCH] = m_ep
    bg.pend_i64[BG_DI_SOLVE_EPOCH] = bg.solve_i64[BG_SI_SOLVE_EPOCH]
    bg.pend_i64[BG_DI_RECENTER_EPOCH] = bg.solve_i64[BG_SI_RECENTER_EPOCH]
    bg.pend_i64[BG_DI_EXT_RC] = bg.solve_i64[BG_SI_EXT_RC]
    bg.pend_f64[BG_DF_T_PUB_SEC] = t_pub
    bg.pend_f64[BG_DF_T_SOLVE_SEC] = t_end
    bg.pend_f64[BG_DF_WINDOW_END_T_SEC] = t_end
    bg.pend_f64[BG_DF_WINDOW_DUR_SEC] = bg.solve_f64[BG_SF_WIN_EPOCH_DUR_S]
    bg.pend_u8[BG_DU_VALID] = 1
    bg.pend_u8[BG_DU_TOPO_6T] = np.uint8(1 if m6 else 0)
    bg.pend_u8[BG_DU_HAS_L_ARM] = np.uint8(1 if hl else 0)
    bg.pend_u8[BG_DU_HAS_R_ARM] = np.uint8(1 if hr else 0)
    _sym9_io(bg.pend_lsp, bg.arena_grid_lf, gm * GRID_LF_STRIDE, False)
    vo = gm * GRID_VEC64_STRIDE; do = gm * GRID_DIAG32_STRIDE; bo = gm * GRID_BYTE_STRIDE
    for k in range(9):
        bg.pend_psi[k] = wrap_deg(bg.arena_grid_vec64[vo + GV_THSM + k] * RAD_TO_DEG)
        bg.pend_sig[k] = np.float64(bg.arena_grid_diag32[do + GD_SIGSM + k])
        bg.pend_obs[k] = np.int32(bg.arena_grid_byte[bo + GB_OBSST + k])
    ch_ok = (int(bg.pend_obs[2]) != OBS_UNOBSERVABLE) and math.isfinite(bg.pend_sig[2]) and (bg.pend_sig[2] <= 15.0)
    eff_am = am if ch_ok else 0
    bg.pend_i64[BG_DI_ARM_MASK] = eff_am
    run_arm = bg.solve_u8[BG_SU_RUN_ARM_FIX_B] != 0
    for ai in range(2):
        ak = 7 + ai
        if (eff_am & (1 << ai)) != 0:
            bg.pend_arm_f32[0, ai] = bg.arena_arm_out_f32[ai]
            bg.pend_arm_f32[1, ai] = bg.arena_arm_out_f32[2 + ai]
            dv = max(0.0, bg.pend_lsp[ak * 10])
            for j in range(9):
                bg.pend_lsp[ak * 9 + j] = 0.0
                bg.pend_lsp[j * 9 + ak] = 0.0
            bg.pend_lsp[ak * 10] = dv
        else:
            bg.pend_arm_f32[0, ai] = np.float32(0.0)
            bg.pend_arm_f32[1, ai] = np.float32(90.0)
            if run_arm or (not ch_ok):
                for j in range(9):
                    bg.pend_lsp[ak * 9 + j] = 0.0
                    bg.pend_lsp[j * 9 + ak] = 0.0
                bg.pend_sig[ak] = 90.0
                bg.pend_obs[ak] = np.int32(OBS_UNOBSERVABLE)
    _bgref_zero_pend_inactive_njit(bg, m6, hl, hr)
    u_pass1 = bg.arena_chain_f64[CHN_U_PASS1 : CHN_U_PASS1 + 54]
    g_run = bg.arena_strap_f64[1, :324]
    rhs_run = bg.arena_strap_f64[1, 324:378]
    wk = bg.arena_work_f64
    wb = bg.arena_work_bool
    snap_has_frz = bg.solve_u8[BG_SU_SNAP_HAS_FROZEN_ONLINE_U] != 0
    snap_frz_mask = int(bg.solve_i64[BG_SI_SNAP_FROZEN_LOCKED_MASK])
    clean_mask = 0
    for e in range(9):
        if not _is_edge_active(e, m6, hl, hr):
            _bgref_clr_pend_edge_njit(bg, e, u_nom)
            continue
        me = bg.arena_chain_f64[CHN_SEG_MINEIG + e]
        no_slip = (not wb[WKB_SEG_SLIP + int(EDGE_PARENT[e])]) and (not wb[WKB_SEG_SLIP + int(EDGE_CHILD[e])])
        if snap_has_frz and ((snap_frz_mask & (1 << e)) != 0) and no_slip and (me < GREEN_MIN_EIG_BG):
            me = GREEN_MIN_EIG_BG
        for j in range(6):
            bg.pend_u_bg[e, j] = u_pass1[e * 6 + j]
            bg.pend_rhs_bg[e, j] = rhs_run[e * 6 + j]
            bg.pend_u_win_bg[e, j] = wk[WK_WIN_EDGE_UWIN + e * 6 + j]
        for j in range(36):
            bg.pend_g_bg[e, j] = g_run[e * 36 + j]
        bg.pend_me[e] = me
        hrhs = me >= GREEN_MIN_EIG_BG
        bg.pend_edge_b[0, e] = hrhs
        bg.pend_edge_b[1, e] = no_slip and hrhs
        w_cln = (e < M4A_EDGE_COUNT) and bool(wb[WKB_WIN_EDGE_STRAP_CLEAN + e])
        bg.pend_edge_b[2, e] = w_cln
        if w_cln:
            clean_mask |= 1 << e
    bg.pend_i64[BG_DI_WINDOW_STRAP_CLEAN_MASK] = clean_mask
    for k in range(7):
        if m6 and k == 1:
            bg.pend_mount[0, k] = 0.0
            bg.pend_mount[1, k] = 0.0
        else:
            bg.pend_mount[0, k] = m_deg[k]
            bg.pend_mount[1, k] = m_f[k]
    _bgref_zero_pend_optical_njit(bg, optical_mask, u_nom)
    return t_pub


@njit(nogil=True, cache=True)
def _fill_q_seg_njit(grid_tg: np.ndarray, grid_byte: np.ndarray, grid_vec64: np.ndarray, mo: int, ml: int) -> None:
    if ml <= 1:
        return
    for lm in range(ml - 1):
        gm0 = mo + lm
        gm1 = gm0 + 1
        act = (grid_byte[gm0 * GRID_BYTE_STRIDE + GB_WIN_ACT] != 0) or (grid_byte[gm1 * GRID_BYTE_STRIDE + GB_WIN_ACT] != 0)
        qvar = (Q_ACT_VAR if act else Q_DEAD_VAR) * max(0.0, grid_tg[gm1] - grid_tg[gm0])
        vo = gm0 * GRID_VEC64_STRIDE + GV_QDIAG
        for k in range(9):
            grid_vec64[vo + k] = qvar


@njit(nogil=True, cache=True)
def _bgref_solve_window_core_njit(
    bg: BgRefState,
    has_yc: bool,
    yc_rc: np.ndarray,
    yc_rad: np.ndarray,
) -> bool:
    if bg.solve_u8[BG_SU_SNAP_READY] == 0:
        bg.solve_u8[BG_SU_LAST_SOLVE_OK] = 0
        return False
    bg.solve_u8[BG_SU_SNAP_READY] = 0
    bg.pend_u8[BG_DU_VALID] = 0
    end_seq = int(bg.solve_i64[BG_SI_END_SEQ])
    f_seq = int(bg.solve_i64[BG_SI_VALID_FLOOR_SEQ])
    s_seq = int(bg.solve_i64[BG_SI_START_SEQ])
    n_win = int(bg.solve_i64[BG_SI_N_WIN])
    if n_win < 25:
        bg.solve_u8[BG_SU_LAST_SOLVE_OK] = 0
        return False
    use_ws = bg.solve_u8[BG_SU_WARM_START] != 0
    use_cal_deb = bg.solve_u8[BG_SU_USE_CAL_DEBIAS] != 0
    eff_cal_deb = use_cal_deb and (bg.solve_u8[BG_SU_CALIBRATED_MOUNTING_MODE] == 0)
    run_mnt = bg.solve_u8[BG_SU_RUN_MOUNTING] != 0
    snap_mep = int(bg.solve_i64[BG_SI_MOUNT_EPOCH])
    opt_mask = int(bg.solve_i64[BG_SI_OPTICAL_MASK])
    lag_s = bg.solve_f64[BG_SF_LAG_S]
    raw_stride_s = bg.solve_f64[BG_SF_SOLVE_STRIDE_S]
    stride_s = max(1.0, raw_stride_s) if math.isfinite(raw_stride_s) else STRIDE_S
    # Snapshot persistent priors into working snap slots (Group B only)
    snap_ex = bg.solve_f64[BG_SF_LAST_EXITED_T_SEC]
    bg.solve_f64[BG_SF_SNAP_LAST_EXITED_T_SEC] = snap_ex
    bg.solve_f64[BG_SF_SNAP_CAUSAL_Y] = bg.solve_f64[BG_SF_CAUSAL_STAND_Y]
    bg.solve_i64[BG_SI_SNAP_CAUSAL_COUNT] = bg.solve_i64[BG_SI_CAUSAL_STAND_COUNT]
    bg.solve_u8[BG_SU_SNAP_YAW_VALID] = bg.solve_u8[BG_SU_YAW_PRIOR_VALID]
    bg.solve_i64[BG_SI_SNAP_YAW_RC] = bg.solve_i64[BG_SI_YAW_PRIOR_RC]
    bg.solve_f64[BG_SF_SNAP_YAW_T_SEC] = bg.solve_f64[BG_SF_YAW_PRIOR_T_SEC]
    bg.solve_i64[BG_SI_SNAP_CAL_WR] = bg.solve_i64[BG_SI_CAL_PRIOR_WR]
    bg.solve_i64[BG_SI_SNAP_CAL_LAST] = bg.solve_i64[BG_SI_CAL_PRIOR_LAST]
    wk = bg.arena_work_f64
    pr = bg.priors_f64
    for j in range(9): wk[WK_SNAP_YAW_MU + j] = pr[PR_YAW_MU + j]
    for j in range(81): wk[WK_SNAP_YAW_L + j] = pr[PR_YAW_L + j]
    for j in range(7):
        wk[WK_SNAP_MNT_C + j] = pr[PR_MNT_C + j]
        wk[WK_SNAP_MNT_S + j] = pr[PR_MNT_S + j]
        wk[WK_SNAP_MNT_F + j] = pr[PR_MNT_F + j]
    for j in range(CAL_PRIOR_HIST_CAP):
        bg.arena_work_i32[WKI_SNAP_CAL_RC + j] = bg.priors_i32[j]
    for j in range(72):
        wk[WK_SNAP_CAL_YAW + j] = pr[PR_CAL_YAW + j]
        bg.arena_work_bool[WKB_SNAP_CAL_LOCK + j] = bg.priors_bool[j]
    pend_reanc_snap = int(bg.solve_i64[BG_SI_SNAP_PENDING_REANCHOR_MASK])
    bg.solve_i64[BG_SI_SNAP_PENDING_REANCHOR_MASK] = 0
    if pend_reanc_snap != 0:
        for e in range(M4A_EDGE_COUNT):
            if (pend_reanc_snap & (1 << e)) != 0:
                bg.arena_strap_f64[3, e * 36 : e * 36 + 36] = 0.0
                bg.arena_strap_f64[3, 324 + e * 6 : 324 + e * 6 + 6] = 0.0
        bg.solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] = np.uint8(1 if _has_nonzero_gram_njit(bg.arena_strap_f64[3]) else 0)
    if use_ws and bg.solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] != 0:
        for j in range(378):
            bg.arena_strap_f64[1, j] = bg.arena_strap_f64[3, j]
    else:
        bg.arena_strap_f64[1, :] = 0.0
    t_end = bg.snap_t[(end_seq - 1) & RING_MASK]
    t_w0 = bg.snap_t[s_seq & RING_MASK]
    t_next = max(0.0, t_end + stride_s - WINDOW_S)
    lrfl = int(bg.snap_flags[(end_seq - 1) & RING_MASK])
    m6 = (lrfl & RFLAG_MODE_6T) != 0
    hl = (lrfl & RFLAG_HAS_L_ARM) != 0
    hr = (lrfl & RFLAG_HAS_R_ARM) != 0
    sfl = bg.arena_seg_flags
    for i in range(n_win):
        sfl[i] = np.uint8(0)
    p_lo = s_seq - DISCONT_PAD_FRAMES
    if p_lo < f_seq:
        p_lo = f_seq
    for seq_p in range(p_lo, end_seq):
        if (int(bg.snap_flags[seq_p & RING_MASK]) & RFLAG_DISCONT) != 0:
            rel = seq_p - s_seq
            lo_r = rel - DISCONT_PAD_FRAMES
            if lo_r < 0: lo_r = 0
            hi_r = rel + DISCONT_PAD_FRAMES + 1
            if hi_r > n_win: hi_r = n_win
            for rr in range(lo_r, hi_r):
                sfl[rr] |= np.uint8(SFLAG_BAD_GLOBAL)
    req_m = 0x7D if m6 else 0x7F
    sm_cnt = 0
    sm_sum = 0.0
    for i in range(n_win):
        ri = (s_seq + i) & RING_MASK
        rf = int(bg.snap_flags[ri])
        bad_b = (rf & RFLAG_BAD_BASE) != 0
        fv = int(sfl[i])
        if bad_b:
            fv |= SFLAG_BAD_GLOBAL
        if ((fv & SFLAG_BAD_GLOBAL) == 0) and ((rf & req_m) == req_m):
            fv |= SFLAG_ALL_VALID
        tf = bg.snap_t[ri]
        if tf >= snap_ex and tf < t_next:
            fv |= SFLAG_EXIT_SLICE
        sfl[i] = np.uint8(fv)
        if (not bad_b) and ((rf & RFLAG_NAT_OK) != 0):
            py = np.float64(bg.snap_hp[ri * 3 + 1])
            if py > 0.85:
                o0 = ri * 27
                qx0 = np.float64(bg.snap_q3[o0 + 0]); qz0 = np.float64(bg.snap_q3[o0 + 2])
                if 1.0 - 2.0 * (qx0 * qx0 + qz0 * qz0) > 0.72:
                    qx2 = np.float64(bg.snap_q3[o0 + 6]); qz2 = np.float64(bg.snap_q3[o0 + 8])
                    if 1.0 - 2.0 * (qx2 * qx2 + qz2 * qz2) > 0.72:
                        qx3 = np.float64(bg.snap_q3[o0 + 9]); qz3 = np.float64(bg.snap_q3[o0 + 11])
                        if 1.0 - 2.0 * (qx3 * qx3 + qz3 * qz3) > 0.70:
                            qx4 = np.float64(bg.snap_q3[o0 + 12]); qz4 = np.float64(bg.snap_q3[o0 + 14])
                            if 1.0 - 2.0 * (qx4 * qx4 + qz4 * qz4) > 0.70:
                                sm_sum += py
                                sm_cnt += 1
    st_upd = False
    if sm_cnt >= 25:
        ey = max(0.85, sm_sum / sm_cnt)
        sc_cnt = bg.solve_i64[BG_SI_SNAP_CAUSAL_COUNT]
        if sc_cnt == 0:
            bg.solve_f64[BG_SF_SNAP_CAUSAL_Y] = ey
        else:
            prev_st = bg.solve_f64[BG_SF_LAST_SOLVE_T_SEC]
            dt_st = (t_end - prev_st) if (prev_st > -1e8 and t_end > prev_st + 1e-6) else max(1.0, stride_s)
            dt_st = min(120.0, max(1.0, dt_st))
            alpha_st = 1.0 - math.exp(-dt_st / STAND_Y_TAU_S)
            bg.solve_f64[BG_SF_SNAP_CAUSAL_Y] = (1.0 - alpha_st) * bg.solve_f64[BG_SF_SNAP_CAUSAL_Y] + alpha_st * ey
        bg.solve_i64[BG_SI_SNAP_CAUSAL_COUNT] = sc_cnt + 1
        st_upd = True
    st_y = max(0.85, bg.solve_f64[BG_SF_SNAP_CAUSAL_Y])
    up_cnt = 0
    for i in range(n_win):
        if (int(sfl[i]) & SFLAG_BAD_GLOBAL) == 0:
            ri = (s_seq + i) & RING_MASK
            py = np.float64(bg.snap_hp[ri * 3 + 1])
            if py > 0.65 * st_y:
                o0 = ri * 27
                qx0 = np.float64(bg.snap_q3[o0 + 0]); qz0 = np.float64(bg.snap_q3[o0 + 2])
                if 1.0 - 2.0 * (qx0 * qx0 + qz0 * qz0) > 0.50:
                    qx2 = np.float64(bg.snap_q3[o0 + 6]); qz2 = np.float64(bg.snap_q3[o0 + 8])
                    if 1.0 - 2.0 * (qx2 * qx2 + qz2 * qz2) > 0.50:
                        up_cnt += 1
    seg_start = bg.arena_seg_i32[0]; seg_end = bg.arena_seg_i32[1]; seg_rc = bg.arena_seg_i32[2]
    seg_rst = bg.arena_seg_i32[3]; seg_go = bg.arena_seg_i32[4]; seg_gl = bg.arena_seg_i32[5]; chain_id = bg.arena_seg_i32[6]
    seg_at_rc = bg.arena_seg_bool[0]; seg_valid = bg.arena_seg_bool[1]
    seg_t0 = bg.arena_seg_f64[0]; seg_t1 = bg.arena_seg_f64[1]; seg_dt = bg.arena_seg_f64[2]
    sort_buf = bg.arena_chain_f64[CHN_SORT_BUF : CHN_SORT_BUF + SORT_BUF_CAP]
    chain_dhw = bg.arena_chain_f64[CHN_DHW : CHN_DHW + 72]
    chain_ldiff = bg.arena_chain_f64[CHN_LDIFF : CHN_LDIFF + 72]
    rst_wr = int(bg.solve_i64[BG_SI_RST_WRITE_IDX])
    rst_cnt = int(bg.solve_i64[BG_SI_RST_COUNT])
    n_rst_scan = rst_cnt
    max_wr = RESET_RING_CAP if rst_wr >= RESET_RING_CAP else (rst_wr if rst_wr > 0 else 0)
    if n_rst_scan > max_wr:
        n_rst_scan = max_wr
    n_segs = 0
    s0 = 0
    while s0 < n_win and n_segs < MAX_SEGS:
        rcv = int(bg.snap_rc[(s_seq + s0) & RING_MASK])
        if n_segs == MAX_SEGS - 1:
            s1 = n_win
        else:
            s1 = s0 + 1
            while s1 < n_win:
                ri_cur = (s_seq + s1) & RING_MASK
                if int(bg.snap_rc[ri_cur]) != rcv:
                    break
                ri_prv = (s_seq + s1 - 1) & RING_MASK
                if (int(bg.snap_flags[ri_cur]) & RFLAG_PAUSE) != 0 and (bg.snap_t[ri_cur] - bg.snap_t[ri_prv]) > 30.0:
                    break
                s1 += 1
        seg_start[n_segs] = np.int32(s0)
        seg_end[n_segs] = np.int32(s1)
        seg_rc[n_segs] = np.int32(rcv)
        t0 = bg.snap_t[(s_seq + s0) & RING_MASK]
        seg_t0[n_segs] = t0
        seg_t1[n_segs] = bg.snap_t[(s_seq + s1 - 1) & RING_MASK]
        seg_dt[n_segs] = _est_dt_med_njit(bg.snap_t, s_seq + s0, s1 - s0, sort_buf)
        rt = 0
        ats = False
        do = n_segs * 9
        for k in range(9):
            chain_dhw[do + k] = 0.0
            chain_ldiff[do + k] = 0.0
        for ri in range(n_rst_scan):
            sl = (rst_wr - 1 - ri) & (RESET_RING_CAP - 1)
            if int(bg.snap_rst_i32[1, sl]) == rcv:
                rt = int(bg.snap_rst_i32[2, sl])
                ats = abs(t0 - bg.snap_rst_t[sl]) <= 3.0
                for k in range(9):
                    chain_dhw[do + k] = bg.snap_rst_f64[0, sl * 9 + k]
                    chain_ldiff[do + k] = bg.snap_rst_f64[1, sl * 9 + k]
                break
        seg_rst[n_segs] = np.int32(rt)
        seg_at_rc[n_segs] = ats
        chain_id[n_segs] = chain_id[n_segs - 1] if (n_segs > 0 and rt == 1 and ats) else np.int32(n_segs)
        n_segs += 1
        s0 = s1
    if n_segs <= 0:
        bg.solve_i64[BG_SI_SOLVES_ABORTED] += 1
        bg.solve_u8[BG_SU_LAST_SOLVE_OK] = 0
        return False
    rc_r = int(seg_rc[n_segs - 1])
    m_clr_w = False
    m_clr_e = False
    for s in range(n_segs):
        rt_s = int(seg_rst[s])
        if seg_at_rc[s] and (rt_s == 2 or rt_s == 3 or rt_s == 6):
            m_clr_w = True
            if seg_t0[s] < t_next:
                m_clr_e = True
    u_nom = pr[PR_U_NOM_SNAP : PR_U_NOM_SNAP + 54]
    if up_cnt < 25:
        if m_clr_w:
            wk[WK_SNAP_MNT_C : WK_SNAP_MNT_C + 7] = 0.0
            wk[WK_SNAP_MNT_S : WK_SNAP_MNT_S + 7] = 0.0
            wk[WK_SNAP_MNT_F : WK_SNAP_MNT_F + 7] = 0.0
        t_pi = max(t_w0, t_end - max(0.0, lag_s))
        snap_yv = bg.solve_u8[BG_SU_SNAP_YAW_VALID] != 0
        snap_yrc = int(bg.solve_i64[BG_SI_SNAP_YAW_RC])
        snap_yt = bg.solve_f64[BG_SF_SNAP_YAW_T_SEC]
        hic = (n_segs == 1) and use_ws and snap_yv and (snap_yrc == rc_r)
        iya = False
        mat9_f = wk[WK_MAT9_F : WK_MAT9_F + 81]
        mat9_h = wk[WK_MAT9_H : WK_MAT9_H + 81]
        vec9_b = wk[WK_VEC9_B : WK_VEC9_B + 9]
        vec9_c = wk[WK_VEC9_C : WK_VEC9_C + 9]
        snap_yl = wk[WK_SNAP_YAW_L : WK_SNAP_YAW_L + 81]
        if hic:
            q_d = Q_DEAD_VAR * max(0.0, t_pi - snap_yt)
            for k in range(9): vec9_b[k] = q_d
            _woodbury_predict_9x9(snap_yl, vec9_b, mat9_f)
            _marginal_var_9x9(mat9_f, 0, vec9_c)
            if t_next > snap_yt:
                q_n = Q_DEAD_VAR * (t_next - snap_yt)
                for k in range(9): vec9_b[k] = q_n
                _woodbury_predict_9x9(snap_yl, vec9_b, mat9_h)
                iya = True
        if st_upd:
            bg.solve_f64[BG_SF_CAUSAL_STAND_Y] = bg.solve_f64[BG_SF_SNAP_CAUSAL_Y]
            bg.solve_i64[BG_SI_CAUSAL_STAND_COUNT] = bg.solve_i64[BG_SI_SNAP_CAUSAL_COUNT]
        if m_clr_w:
            bg.solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] = 0
            bg.arena_strap_f64[3, :] = 0.0
            _bgref_clear_arm_priors_njit(bg)
            pr[PR_MNT_C : PR_MNT_C + 7] = 0.0
            pr[PR_MNT_S : PR_MNT_S + 7] = 0.0
            pr[PR_MNT_F : PR_MNT_F + 7] = 0.0
        if iya:
            for j in range(81): pr[PR_YAW_L + j] = mat9_h[j]
            bg.solve_f64[BG_SF_YAW_PRIOR_T_SEC] = t_next
        if hic:
            _bgref_clear_pend_arrays_njit(bg)
            bg.solve_i64[BG_SI_SOLVE_SEQ_COUNTER] += 1
            bg.pend_i64[BG_DI_SOLVE_SEQ] = bg.solve_i64[BG_SI_SOLVE_SEQ_COUNTER]
            bg.pend_i64[BG_DI_RC] = rc_r
            bg.pend_i64[BG_DI_MOUNT_EPOCH] = snap_mep
            bg.pend_i64[BG_DI_SOLVE_EPOCH] = bg.solve_i64[BG_SI_SOLVE_EPOCH]
            bg.pend_i64[BG_DI_RECENTER_EPOCH] = bg.solve_i64[BG_SI_RECENTER_EPOCH]
            bg.pend_i64[BG_DI_EXT_RC] = bg.solve_i64[BG_SI_EXT_RC]
            bg.pend_f64[BG_DF_T_SOLVE_SEC] = t_end
            bg.pend_f64[BG_DF_WINDOW_END_T_SEC] = t_end
            bg.pend_f64[BG_DF_WINDOW_DUR_SEC] = 0.0
            bg.pend_f64[BG_DF_T_PUB_SEC] = t_pi
            bg.pend_u8[BG_DU_TOPO_6T] = np.uint8(1 if m6 else 0)
            bg.pend_u8[BG_DU_HAS_L_ARM] = np.uint8(1 if hl else 0)
            bg.pend_u8[BG_DU_HAS_R_ARM] = np.uint8(1 if hr else 0)
            for j in range(81): bg.pend_lsp[j] = mat9_f[j]
            for k in range(9):
                bg.pend_psi[k] = wrap_deg(wk[WK_SNAP_YAW_MU + k] * RAD_TO_DEG)
                bg.pend_sig[k] = math.sqrt(max(0.0, vec9_c[k])) * RAD_TO_DEG
                bg.pend_obs[k] = np.int32(OBS_UNOBSERVABLE)
            _bgref_zero_pend_inactive_njit(bg, m6, hl, hr)
            for k in range(7):
                if (not (m6 and k == 1)) and wk[WK_SNAP_MNT_F + k] > 1e-6:
                    bg.pend_mount[1, k] = wk[WK_SNAP_MNT_F + k]
                    bg.pend_mount[0, k] = math.atan2(wk[WK_SNAP_MNT_S + k], wk[WK_SNAP_MNT_C + k]) * RAD_TO_DEG
            _bgref_zero_pend_optical_njit(bg, opt_mask, u_nom)
            bg.pend_u8[BG_DU_VALID] = 1
        bg.solve_i64[BG_SI_SOLVES_SKIPPED] += 1
        bg.solve_f64[BG_SF_LAST_PUB_LAG_S] = max(0.0, t_end - t_pi)
        bg.solve_i64[BG_SI_DIAG_SEGS] = 0; bg.solve_i64[BG_SI_DIAG_YCH] = 0
        bg.solve_i64[BG_SI_DIAG_ARM_MASK] = 0; bg.solve_i64[BG_SI_DIAG_SLIPS] = 0
        bg.solve_i64[BG_SI_DIAG_BUMPS] = 0; bg.solve_i64[BG_SI_DIAG_EXIT_FR] = 0
        bg.solve_u8[BG_SU_DIAG_ABORT_OW] = 0; bg.solve_u8[BG_SU_DIAG_ABORT_EP] = 0
        bg.solve_u8[BG_SU_LAST_SOLVE_OK] = np.uint8(1 if hic else 0)
        return hic
    filt_t = bg.arena_filt[0]; filt_x = bg.arena_filt[1]; filt_f = bg.arena_filt[2]
    _classify_posture_njit(
        bg.snap_t, bg.snap_q3, bg.snap_hp, sfl, bg.arena_seg_upy7,
        seg_start, seg_end, seg_dt, n_segs, s_seq, st_y, filt_f, filt_t, filt_x, sort_buf,
    )
    gc_ = 0
    for s in range(n_segs):
        ns = int(seg_end[s] - seg_start[s])
        dur = max(0.0, seg_t1[s] - seg_t0[s])
        if ns < 10:
            ml = 0
        else:
            ml = int((max(GRID_STEP_S, dur) - 0.5 * GRID_STEP_S) / GRID_STEP_S) + 1
            if ml < 1: ml = 1
        if ml > MAX_GRID - gc_:
            ml = MAX_GRID - gc_
        seg_go[s] = np.int32(gc_)
        seg_gl[s] = np.int32(ml)
        seg_valid[s] = (ns >= 10) and (ml > 0)
        if ml == 1 and dur < GRID_STEP_S:
            bg.arena_grid_tg[gc_] = 0.5 * dur
        elif ml > 0:
            for lm in range(ml):
                bg.arena_grid_tg[gc_ + lm] = (0.5 + lm) * GRID_STEP_S
        gc_ += ml
    if use_ws and snap_ex > -1e8 and t_w0 > snap_ex + 1e-6:
        _decay_strap_gram_body_legs_njit(bg.arena_strap_f64[1], math.exp(-(t_w0 - snap_ex) / STRAP_PRIOR_TAU_S))
    bg.arena_strap_f64[0, :] = 0.0
    bg.arena_strap_f64[2, :] = 0.0
    _reset_win_strap_quality_njit(bg)
    win_ep_start_t = t_w0
    pr[PR_YAW_CAND_ST + 0] = 0.0; pr[PR_YAW_CAND_ST + 1] = -1.0; pr[PR_YAW_CAND_ST + 2] = -1.0; pr[PR_YAW_CAND_ST + 3] = -1e9
    cal_d = False; str_clr = False
    tot_ef = 0; tot_sl = 0; tot_bm = 0; segs_ok = 0
    bg.arena_work_bool[WKB_SEG_SLIP : WKB_SEG_SLIP + 9] = False
    chain_qrob = bg.arena_chain_f64[CHN_QROB : CHN_QROB + 72]
    chain_mupre = bg.arena_chain_f64[CHN_MU_PRE : CHN_MU_PRE + 72]
    chain_lpre = bg.arena_chain_f64[CHN_L_PRE : CHN_L_PRE + 648]
    chain_mupost = bg.arena_chain_f64[CHN_MU_POST : CHN_MU_POST + 72]
    chain_lpost = bg.arena_chain_f64[CHN_L_POST : CHN_L_POST + 648]
    snap_ymu = wk[WK_SNAP_YAW_MU : WK_SNAP_YAW_MU + 9]
    snap_yl = wk[WK_SNAP_YAW_L : WK_SNAP_YAW_L + 81]
    snap_yv = bg.solve_u8[BG_SU_SNAP_YAW_VALID] != 0
    snap_yrc = int(bg.solve_i64[BG_SI_SNAP_YAW_RC])
    snap_yt = bg.solve_f64[BG_SF_SNAP_YAW_T_SEC]
    yc_st = pr[PR_YAW_CAND_ST : PR_YAW_CAND_ST + 4]
    yc_mu = pr[PR_YAW_CAND_MU : PR_YAW_CAND_MU + 9]
    yc_l = pr[PR_YAW_CAND_L : PR_YAW_CAND_L + 81]
    snap_cal_rc = bg.arena_work_i32[WKI_SNAP_CAL_RC : WKI_SNAP_CAL_RC + CAL_PRIOR_HIST_CAP]
    cal_yaw = bg.arena_chain_f64[CHN_CAL_EDGE_YAW : CHN_CAL_EDGE_YAW + 9]
    cal_lck = bg.arena_work_bool[WKB_CAL_EDGE_LOCK : WKB_CAL_EDGE_LOCK + 9]
    seg_slip = bg.arena_work_bool[WKB_SEG_SLIP : WKB_SEG_SLIP + 9]
    ep_s = n_segs - 1
    while ep_s > 0:
        rt_e = int(seg_rst[ep_s])
        if seg_at_rc[ep_s] and (rt_e == 2 or rt_e == 3 or rt_e == 6):
            break
        ep_s -= 1
    for s in range(n_segs):
        rt = int(seg_rst[s])
        ats = bool(seg_at_rc[s])
        if ats and (rt == 2 or rt == 3 or rt == 6):
            bg.arena_strap_f64[1, :] = 0.0
            bg.arena_strap_f64[0, :] = 0.0
            _reset_win_strap_quality_njit(bg)
            bg.arena_work_bool[WKB_SEG_SLIP : WKB_SEG_SLIP + 9] = False
            win_ep_start_t = seg_t0[s]
            if seg_t0[s] < t_next:
                str_clr = True
                bg.arena_strap_f64[2, :] = 0.0
        elif s > 0 and (int(bg.snap_flags[(s_seq + int(seg_start[s])) & RING_MASK]) & RFLAG_PAUSE) != 0 and (seg_t0[s] - seg_t1[s - 1]) > 30.0:
            bg.arena_strap_f64[0, :] = 0.0
            _p_decay = math.exp(-(seg_t0[s] - seg_t1[s - 1]) / STRAP_PRIOR_TAU_S)
            _decay_strap_gram_body_legs_njit(bg.arena_strap_f64[1], _p_decay)
            if seg_t0[s] < t_next:
                _decay_strap_gram_body_legs_njit(bg.arena_strap_f64[2], _p_decay)
                _reset_win_strap_quality_njit(bg)
            else:
                wk[WK_WIN_TRK_BP_SQ : WK_WIN_TRK_EX_KFROB] = 0.0
                wk[WK_WIN_EDGE_REL_NUM : WK_WIN_EDGE_UWIN] = 0.0
            win_ep_start_t = seg_t0[s]
        if not seg_valid[s]:
            continue
        mo = int(seg_go[s]); ml = int(seg_gl[s])
        is_ra = ats and (rt == 1 or rt == 2 or rt == 3)
        use_sp = False
        if use_ws:
            for j in range(324):
                if abs(bg.arena_strap_f64[1, j]) > 1e-12:
                    use_sp = True
                    break
        cs = _find_cal_prior_slot_njit(snap_cal_rc, int(seg_rc[s])) if (eff_cal_deb and use_ws and (not is_ra)) else -1
        hcp = False
        if cs >= 0:
            for e in range(9):
                if e == 6 or e == 7:
                    continue
                if _is_edge_active(e, m6, hl, hr) and bg.arena_work_bool[WKB_SNAP_CAL_LOCK + cs * 9 + e]:
                    hcp = True
                    break
        if hcp:
            for e in range(9):
                if _is_edge_active(e, m6, hl, hr):
                    cal_yaw[e] = wk[WK_SNAP_CAL_YAW + cs * 9 + e]
                    cal_lck[e] = bg.arena_work_bool[WKB_SNAP_CAL_LOCK + cs * 9 + e]
                else:
                    cal_yaw[e] = 0.0
                    cal_lck[e] = False
        else:
            for e in range(9):
                cal_yaw[e] = 0.0
                cal_lck[e] = False
        ap_c = eff_cal_deb and (is_ra or hcp)
        rc_c = ap_c and (not hcp)
        in_cur_ep = s >= ep_s
        yc_slot = _find_cal_prior_slot_njit(yc_rc, int(seg_rc[s])) if (has_yc and rc_c) else -1
        has_seg_yc = yc_slot >= 0
        seg_yc7 = yc_rad[yc_slot] if has_seg_yc else yc_rad[0]
        _bgref_run_edge_groups_njit(bg, s, 0, use_sp, False, False, False, m6, hl, hr, s_seq, in_cur_ep, False, seg_yc7)
        _solve_spatial_fg_seg(bg.arena_grid_obs, bg.arena_grid_locw, bg.arena_grid_vec64, bg.arena_grid_byte, mo, ml, False, False, m6, hl, hr)
        _fill_q_seg_njit(bg.arena_grid_tg, bg.arena_grid_byte, bg.arena_grid_vec64, mo, ml)
        _chain_fb_njit(bg.arena_grid_tg, bg.arena_grid_locw, bg.arena_grid_lf, bg.arena_grid_vec64, bg.arena_grid_diag32, bg.arena_grid_byte, seg_valid, seg_go, seg_gl, seg_t0, seg_rc, seg_rst, seg_at_rc, chain_dhw, chain_qrob, chain_mupre, chain_lpre, chain_mupost, chain_lpost, s, s + 1, True, True, False, False, False, t_next, use_ws, snap_yv, snap_yrc, snap_ymu, snap_yl, snap_yt, yc_st, yc_mu, yc_l, m6)
        acc_ex_flag = use_ws and (t_next > t_w0 + 1e-6)
        ef = _bgref_run_edge_groups_njit(bg, s, 1, use_sp, acc_ex_flag, ap_c, rc_c, m6, hl, hr, s_seq, in_cur_ep, has_seg_yc, seg_yc7)
        tot_ef += ef
        if ap_c and use_ws and rc_c:
            any_lck = False
            for e in range(9):
                if e == 6 or e == 7:
                    continue
                if _is_edge_active(e, m6, hl, hr) and cal_lck[e]:
                    any_lck = True
                    break
            if any_lck:
                _put_cal_prior_in_snap_njit(bg, int(seg_rc[s]), cal_yaw, cal_lck)
                cal_d = True
        cal_l = hl and ap_c and bool(cal_lck[6])
        cal_r = hr and ap_c and bool(cal_lck[7])
        _solve_spatial_fg_seg(bg.arena_grid_obs, bg.arena_grid_locw, bg.arena_grid_vec64, bg.arena_grid_byte, mo, ml, cal_l, cal_r, m6, hl, hr)
        _fill_q_seg_njit(bg.arena_grid_tg, bg.arena_grid_byte, bg.arena_grid_vec64, mo, ml)
        _chain_fb_njit(bg.arena_grid_tg, bg.arena_grid_locw, bg.arena_grid_lf, bg.arena_grid_vec64, bg.arena_grid_diag32, bg.arena_grid_byte, seg_valid, seg_go, seg_gl, seg_t0, seg_rc, seg_rst, seg_at_rc, chain_dhw, chain_qrob, chain_mupre, chain_lpre, chain_mupost, chain_lpost, s, s + 1, True, True, True, False, False, t_next, use_ws, snap_yv, snap_yrc, snap_ymu, snap_yl, snap_yt, yc_st, yc_mu, yc_l, m6)
        sbp = int(_detect_slips_bumps_njit(bg.arena_grid_tg, bg.arena_grid_locw, bg.arena_grid_vec64, bg.arena_grid_diag32, bg.arena_grid_byte, seg_slip, mo, ml, cal_l, cal_r, m6))
        nsl = sbp >> 16; nbm = sbp & 0xFFFF
        tot_sl += nsl; tot_bm += nbm
        no_sb = (nsl == 0) and (nbm == 0)
        _chain_fb_njit(bg.arena_grid_tg, bg.arena_grid_locw, bg.arena_grid_lf, bg.arena_grid_vec64, bg.arena_grid_diag32, bg.arena_grid_byte, seg_valid, seg_go, seg_gl, seg_t0, seg_rc, seg_rst, seg_at_rc, chain_dhw, chain_qrob, chain_mupre, chain_lpre, chain_mupost, chain_lpost, s, s + 1, True, True, False, no_sb, use_ws, t_next, use_ws, snap_yv, snap_yrc, snap_ymu, snap_yl, snap_yt, yc_st, yc_mu, yc_l, m6)
        _recompute_obs_state_njit(bg.arena_grid_tg, bg.arena_grid_diag32, bg.arena_grid_byte, mo, ml)
        segs_ok += 1
    if segs_ok == 0:
        bg.solve_u8[BG_SU_LAST_SOLVE_OK] = 0
        return False
    ych = 0
    if not eff_cal_deb:
        last_v_seg = n_segs - 1
        while last_v_seg > 0 and (not seg_valid[last_v_seg]):
            last_v_seg -= 1
        sh = 0
        while sh < n_segs:
            st_ = sh + 1
            while st_ < n_segs and chain_id[st_] == chain_id[sh]:
                st_ += 1
            if st_ - sh >= 2:
                _smooth_yaw_chain_njit(bg.arena_grid_tg, bg.arena_grid_locw, bg.arena_grid_lf, bg.arena_grid_vec64, bg.arena_grid_diag32, bg.arena_grid_byte, seg_valid, seg_go, seg_gl, seg_t0, seg_rc, seg_rst, seg_at_rc, chain_dhw, chain_ldiff, chain_qrob, chain_mupre, chain_lpre, chain_mupost, chain_lpost, sh, st_, last_v_seg, t_next, use_ws, snap_yv, snap_yrc, snap_ymu, snap_yl, snap_yt, yc_st, yc_mu, yc_l)
                ych += 1
            sh = st_
    m_deg = wk[WK_VEC9_I : WK_VEC9_I + 9]
    m_f = wk[WK_VEC9_J : WK_VEC9_J + 9]
    vec9_e = wk[WK_VEC9_E : WK_VEC9_E + 9]
    vec9_f = wk[WK_VEC9_F : WK_VEC9_F + 9]
    vec9_g = wk[WK_VEC9_G : WK_VEC9_G + 9]
    m_deg[:] = 0.0; m_f[:] = 0.0; vec9_e[:] = 0.0; vec9_f[:] = 0.0; vec9_g[:] = 0.0
    m_ran = False
    if run_mnt and ep_s < n_segs:
        snap_mc = wk[WK_SNAP_MNT_C : WK_SNAP_MNT_C + 7]
        snap_ms = wk[WK_SNAP_MNT_S : WK_SNAP_MNT_S + 7]
        snap_mf = wk[WK_SNAP_MNT_F : WK_SNAP_MNT_F + 7]
        exp_h = pr[PR_BONES_SNAP + BONE_EXP_H]
        use_mp_flag = use_ws and (not m_clr_w)
        m_ran = _mnt_run_epoch_njit(
            bg.snap_t, bg.snap_acc, bg.snap_q3, bg.snap_hp, bg.snap_hq, bg.snap_flags,
            sfl, bg.arena_seg_upy7, seg_start, seg_end, seg_go, seg_gl, seg_dt,
            bg.arena_grid_tg, bg.arena_grid_obs, bg.arena_grid_vec64, bg.arena_grid_diag32, bg.arena_grid_byte,
            filt_f, filt_t, filt_x, bg.arena_trk_a, bg.arena_trk_b, bg.arena_hmd_ahf,
            snap_mc, snap_ms, snap_mf, ep_s, n_segs, s_seq, use_mp_flag, m6, st_y, exp_h,
            m_deg, m_f, vec9_e, vec9_f, vec9_g,
        ) > 0
    am = _bgref_run_arm_hmm_njit(bg, ep_s, n_segs, s_seq, t_end, lag_s, t_next, use_ws, hl, hr, m_deg, m_f)
    g_run = bg.arena_strap_f64[1, :324]
    vec6_c = wk[WK_VEC6_C : WK_VEC6_C + 6]
    mat6_b = wk[WK_MAT6_B : WK_MAT6_B + 36]
    for e in range(9):
        bg.arena_chain_f64[CHN_SEG_MINEIG + e] = _jacobi6_eigs(g_run, e * 36, vec6_c, mat6_b) if _is_edge_active(e, m6, hl, hr) else 0.0
    bones_sn = pr[PR_BONES_SNAP : PR_BONES_SNAP + 13]
    _finalize_win_strap_metrics_njit(bg, max(0.0, t_end - win_ep_start_t), m6, hl, hr, u_nom, bones_sn)
    # Commit persistent priors inside Group B
    if st_upd:
        bg.solve_f64[BG_SF_CAUSAL_STAND_Y] = bg.solve_f64[BG_SF_SNAP_CAUSAL_Y]
        bg.solve_i64[BG_SI_CAUSAL_STAND_COUNT] = bg.solve_i64[BG_SI_SNAP_CAUSAL_COUNT]
    bg.solve_f64[BG_SF_LAST_SOLVE_T_SEC] = t_end
    if use_ws:
        if cal_d:
            for j in range(CAL_PRIOR_HIST_CAP):
                bg.priors_i32[j] = bg.arena_work_i32[WKI_SNAP_CAL_RC + j]
            bg.solve_i64[BG_SI_CAL_PRIOR_WR] = bg.solve_i64[BG_SI_SNAP_CAL_WR]
            bg.solve_i64[BG_SI_CAL_PRIOR_LAST] = bg.solve_i64[BG_SI_SNAP_CAL_LAST]
            for j in range(72):
                pr[PR_CAL_YAW + j] = wk[WK_SNAP_CAL_YAW + j]
                bg.priors_bool[j] = bg.arena_work_bool[WKB_SNAP_CAL_LOCK + j]
        if yc_st[0] > 0.5:
            for j in range(9): pr[PR_YAW_MU + j] = yc_mu[j]
            for j in range(81): pr[PR_YAW_L + j] = yc_l[j]
            bg.solve_i64[BG_SI_YAW_PRIOR_RC] = int(yc_st[1])
            bg.solve_f64[BG_SF_YAW_PRIOR_T_SEC] = yc_st[3]
            bg.solve_u8[BG_SU_YAW_PRIOR_VALID] = 1
        if m_ran:
            if m_clr_e:
                pr[PR_MNT_C : PR_MNT_C + 7] = 0.0
                pr[PR_MNT_S : PR_MNT_S + 7] = 0.0
                pr[PR_MNT_F : PR_MNT_F + 7] = 0.0
            for k in range(7):
                if vec9_g[k] > 1e-6:
                    pr[PR_MNT_C + k] += vec9_e[k]
                    pr[PR_MNT_S + k] += vec9_f[k]
                    pr[PR_MNT_F + k] += vec9_g[k]
        if str_clr:
            bg.arena_strap_f64[3, :] = 0.0
            bg.solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] = 0
        else:
            last_ex = bg.solve_f64[BG_SF_LAST_EXITED_T_SEC]
            exit_dur_s = (t_next - last_ex) if (last_ex > -1e8 and t_next > last_ex + 1e-6) else 0.0
            if bg.solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] != 0 and exit_dur_s > 0.0:
                _decay_strap_gram_body_legs_njit(bg.arena_strap_f64[3], math.exp(-exit_dur_s / STRAP_PRIOR_TAU_S))
        if tot_ef > 0:
            added_any = False
            for e in range(NUM_EDGES_TOTAL):
                if not bg.arena_work_bool[WKB_WIN_EDGE_EXIT_OK + e]:
                    continue
                go_e = e * 36
                ro_e = 324 + e * 6
                for j in range(36):
                    bg.arena_strap_f64[3, go_e + j] += bg.arena_strap_f64[2, go_e + j]
                for j in range(6):
                    bg.arena_strap_f64[3, ro_e + j] += bg.arena_strap_f64[2, ro_e + j]
                added_any = True
            if added_any:
                bg.solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] = 1
        if str_clr:
            bg.solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] = np.uint8(1 if _has_nonzero_gram_njit(bg.arena_strap_f64[3]) else 0)
        if m_clr_e:
            _bgref_clear_arm_priors_njit(bg)
        glw_c = bg.arena_grid_locw
        for side in range(2):
            if bg.arena_work_bool[WKB_ARM_CAND_V + side]:
                s0_k = side * ARM_HMM_K
                for kk in range(ARM_HMM_K):
                    wk[WK_LOG_P_EXIT_ARM + s0_k + kk] = glw_c[LOCW_ARM_PRIOR_CAND + s0_k + kk]
                bg.arena_work_bool[WKB_ARM_PRIOR_V + side] = True
                bg.arena_work_i32[WKI_ARM_PRIOR_RC + side] = bg.arena_work_i32[WKI_ARM_CAND_RC + side]
                wk[WK_ARM_PRIOR_T + side] = wk[WK_ARM_CAND_T + side]
            if bg.arena_work_bool[WKB_ARM_CAND_V_CH1 + side]:
                s0_k = side * ARM_HMM_K
                for kk in range(ARM_HMM_K):
                    wk[WK_LOG_P_EXIT_ARM_CH1 + s0_k + kk] = glw_c[LOCW_ARM_CAND_LOGP_CH1 + s0_k + kk]
                bg.arena_work_bool[WKB_ARM_PRIOR_V_CH1 + side] = True
                bg.arena_work_i32[WKI_ARM_PRIOR_RC_CH1 + side] = bg.arena_work_i32[WKI_ARM_CAND_RC_CH1 + side]
                wk[WK_ARM_PRIOR_T_CH1 + side] = wk[WK_ARM_CAND_T_CH1 + side]
            elif glw_c[LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE + ADM_HOTPLUG] > 0.5:
                s0_k = side * ARM_HMM_K
                for kk in range(ARM_HMM_K):
                    wk[WK_LOG_P_EXIT_ARM_CH1 + s0_k + kk] = 0.0
                bg.arena_work_bool[WKB_ARM_PRIOR_V_CH1 + side] = False
                bg.arena_work_i32[WKI_ARM_PRIOR_RC_CH1 + side] = -1
                wk[WK_ARM_PRIOR_T_CH1 + side] = 0.0
            if wk[WK_ARM_CAND_DEFF + side] > 0.0:
                wk[WK_ARM_DEFF_PREV + side] = wk[WK_ARM_CAND_DEFF + side]
            acc_act = glw_c[LOCW_ARM_ACC_CAND_ACT + side]
            if acc_act > 0.5:
                base = side * ARM_DEFF_GRID_MAX
                for di in range(ARM_DEFF_GRID_MAX):
                    wk[WK_ARM_DEFF_ACC_LOSS + base + di] = np.float64(np.float32(glw_c[LOCW_ARM_ACC_CAND_LOSS + base + di]))
                wk[WK_ARM_DEFF_ACC_W + side] = glw_c[LOCW_ARM_ACC_CAND_W + side]
            elif acc_act < -0.5:
                base = side * ARM_DEFF_GRID_MAX
                for di in range(ARM_DEFF_GRID_MAX):
                    wk[WK_ARM_DEFF_ACC_LOSS + base + di] = 0.0
                wk[WK_ARM_DEFF_ACC_W + side] = 0.0
            if wk[WK_ARM_CH2_CAND_M_VALID + side] > 0.5:
                wk[WK_ARM_CH2_M_RAD + side] = wk[WK_ARM_CH2_CAND_M_RAD + side]
                wk[WK_ARM_CH2_M_VALID + side] = wk[WK_ARM_CH2_CAND_M_VALID + side]
                wk[WK_ARM_CH2_M_N + side] = wk[WK_ARM_CH2_CAND_M_N + side]
                wk[WK_ARM_CH2_M_T + side] = wk[WK_ARM_CH2_CAND_M_T + side]
        if t_next > bg.solve_f64[BG_SF_LAST_EXITED_T_SEC]:
            bg.solve_f64[BG_SF_LAST_EXITED_T_SEC] = t_next
    t_pub = _bgref_populate_pend_njit(bg, n_segs, t_end, lag_s, snap_mep, m6, hl, hr, am, m_deg, m_f, opt_mask, u_nom)
    bg.solve_i64[BG_SI_SOLVES_COMPLETED] += 1
    bg.solve_f64[BG_SF_LAST_PUB_LAG_S] = max(0.0, t_end - t_pub)
    bg.solve_i64[BG_SI_DIAG_SEGS] = segs_ok
    bg.solve_i64[BG_SI_DIAG_YCH] = ych
    bg.solve_i64[BG_SI_DIAG_ARM_MASK] = am
    bg.solve_i64[BG_SI_DIAG_SLIPS] = tot_sl
    bg.solve_i64[BG_SI_DIAG_BUMPS] = tot_bm
    bg.solve_i64[BG_SI_DIAG_EXIT_FR] = tot_ef
    bg.solve_u8[BG_SU_DIAG_ABORT_OW] = 0
    bg.solve_u8[BG_SU_DIAG_ABORT_EP] = 0
    bg.solve_u8[BG_SU_LAST_SOLVE_OK] = 1
    return True


@njit(nogil=True, cache=True)
def bgref_solve_window_njit(bg: BgRefState) -> bool:
    return _bgref_solve_window_core_njit(bg, False, np.full(1, -1, np.int32), np.zeros((1, 7), np.float64))


@njit(nogil=True, cache=True)
def bgref_solve_window_yc_njit(bg: BgRefState, yc_rc: np.ndarray, yc_rad: np.ndarray) -> bool:
    return _bgref_solve_window_core_njit(bg, True, yc_rc, yc_rad)


@njit(nogil=True, cache=True)
def bgref_advance_publish_njit(bg: BgRefState, now_ns: int) -> bool:
    if bg.pub_u8[BG_PU_HAS_PENDING] == 0 or now_ns < bg.pub_i64[BG_PI_PUBLISH_AT_NS]:
        return False
    bg.pub_u8[BG_PU_HAS_PENDING] = 0
    if bg.pend_u8[BG_DU_VALID] == 0:
        return False
    if (bg.pend_i64[BG_DI_SOLVE_EPOCH] != bg.ingest_i64[BG_I_SOLVE_EPOCH]
            or bg.pend_i64[BG_DI_RC] != bg.ingest_i64[BG_I_CURRENT_RC]
            or bg.pend_i64[BG_DI_RECENTER_EPOCH] != bg.ingest_i64[BG_I_RECENTER_EPOCH]):
        return False
    bg.pub_psi[:] = bg.pend_psi[:]
    bg.pub_obs[:] = bg.pend_obs[:]
    bg.pub_sig[:] = bg.pend_sig[:]
    bg.pub_me[:] = bg.pend_me[:]
    bg.pub_lsp[:] = bg.pend_lsp[:]
    bg.pub_u_bg[:, :] = bg.pend_u_bg[:, :]
    bg.pub_g_bg[:, :] = bg.pend_g_bg[:, :]
    bg.pub_rhs_bg[:, :] = bg.pend_rhs_bg[:, :]
    bg.pub_u_win_bg[:, :] = bg.pend_u_win_bg[:, :]
    bg.pub_edge_b[:, :] = bg.pend_edge_b[:, :]
    bg.pub_mount[:, :] = bg.pend_mount[:, :]
    bg.pub_arm_f32[:, :] = bg.pend_arm_f32[:, :]
    bg.pub_i64[BG_PI_SOLVE_SEQ] = bg.pend_i64[BG_DI_SOLVE_SEQ]
    bg.pub_i64[BG_PI_RC] = bg.pend_i64[BG_DI_RC]
    bg.pub_i64[BG_PI_MOUNT_EPOCH] = bg.pend_i64[BG_DI_MOUNT_EPOCH]
    bg.pub_i64[BG_PI_ARM_MASK] = bg.pend_i64[BG_DI_ARM_MASK]
    bg.pub_i64[BG_PI_WINDOW_STRAP_CLEAN_MASK] = bg.pend_i64[BG_DI_WINDOW_STRAP_CLEAN_MASK]
    bg.pub_f64[BG_PF_T_PUB_SEC] = bg.pend_f64[BG_DF_T_PUB_SEC]
    bg.pub_f64[BG_PF_T_SOLVE_SEC] = bg.pend_f64[BG_DF_T_SOLVE_SEC]
    bg.pub_f64[BG_PF_WINDOW_END_T_SEC] = bg.pend_f64[BG_DF_WINDOW_END_T_SEC]
    bg.pub_f64[BG_PF_WINDOW_DUR_SEC] = bg.pend_f64[BG_DF_WINDOW_DUR_SEC]
    bg.pub_u8[BG_PU_VALID] = 1
    bg.pub_u8[BG_PU_TOPO_6T] = bg.pend_u8[BG_DU_TOPO_6T]
    bg.pub_u8[BG_PU_HAS_L_ARM] = bg.pend_u8[BG_DU_HAS_L_ARM]
    bg.pub_u8[BG_PU_HAS_R_ARM] = bg.pend_u8[BG_DU_HAS_R_ARM]
    return True


_tr_send = lambda t: False if t is None else (bool(t.send_data) if hasattr(t, "send_data") else (bool(t.getSendData()) if callable(getattr(t, "getSendData", None)) else bool(getattr(t, "sendData", False))))
_tr_hard_age = lambda t: float(fn()) if callable(fn := getattr(t, "hard_packet_age_ms", None) or getattr(t, "hardPacketAgeMs", None)) else MAX_AGE_MS
_tr_is_opt, _tr_need_rst = (lambda t: bool(getattr(t, "is_external_6dof", getattr(t, "isExternal6DofOpticalFlag", False)))), (lambda t: bool(getattr(t, "needs_reset", getattr(t, "needReset", False))))

class BackgroundReferenceEstimator:
    NUM_IMUS, NUM_EDGES_TOTAL, MOUNT_SLOTS, EDGE_HIP_CHEST_DIRECT, CAL_PRIOR_HIST_CAP, OBS_UNOBSERVABLE, OBS_BRIDGED, OBS_OBSERVED, MAX_ARENA_BYTES, RING_CAP, RING_MASK, GUARD_SLOTS, MAX_WIN, MAX_CACHE, MAX_GRID, MAX_PAD, MAX_SEGS = NUM_IMUS, NUM_EDGES_TOTAL, MOUNT_SLOTS, EDGE_HIP_CHEST_DIRECT, CAL_PRIOR_HIST_CAP, OBS_UNOBSERVABLE, OBS_BRIDGED, OBS_OBSERVED, MAX_ARENA_BYTES, RING_CAP, RING_MASK, GUARD_SLOTS, MAX_WIN, MAX_CACHE, MAX_GRID, MAX_PAD, MAX_SEGS
    ARM_HMM_K, ARM_HMM_MAX_BINS, AA_CHANNELS, DEG_TO_RAD, RAD_TO_DEG, WINDOW_S, STRIDE_S, LAG_NOMINAL_S, DEFAULT_REPLAY_LATENCY_S, SVF4_FC_HZ, GAP_RESET_S, GREEN_MIN_EIG_BG, EDGE_PARENT, EDGE_CHILD, ARM_HMM_PHI, ARM_HMM_COS, ARM_HMM_SIN, ARM_HMM_LP_RST, ARM_HMM_K7_STEP = ARM_HMM_K, ARM_HMM_MAX_BINS, AA_CHANNELS, DEG_TO_RAD, RAD_TO_DEG, WINDOW_S, STRIDE_S, LAG_NOMINAL_S, DEFAULT_REPLAY_LATENCY_S, SVF4_FC_HZ, GAP_RESET_S, GREEN_MIN_EIG_BG, EDGE_PARENT, EDGE_CHILD, ARM_HMM_PHI, ARM_HMM_COS, ARM_HMM_SIN, ARM_HMM_LP_RST, ARM_HMM_K7_STEP
    sym9Index, verticalYawRadFromMat3, hmdYawRadFromMat3 = staticmethod(lambda r, c: int(_sym9_idx(int(r), int(c)))), staticmethod(lambda r, off=0: float(vertical_yaw_rad_from_mat3(np.ascontiguousarray(r, np.float64), int(off)))), staticmethod(lambda r, off=0: float(hmd_yaw_rad_from_mat3(np.ascontiguousarray(r, np.float64), int(off))))
    isSlotActiveForTopology, isEdgeActiveForTopology = staticmethod(lambda k, mode6T, hasLeftArm, hasRightArm: (not mode6T) if k == 1 else (hasLeftArm if k == 7 else (hasRightArm if k == 8 else True))), staticmethod(lambda e, mode6T, hasLeftArm, hasRightArm: bool(_is_edge_active(e, mode6T, hasLeftArm, hasRightArm)))

    def __init__(self, startBackgroundWorker: bool = True, pacerBudgetNs: int = CooperativePacer.DEFAULT_BUDGET_NS, pacerParkNs: int = CooperativePacer.DEFAULT_PARK_NS, pacerCheckStride: int = CooperativePacer.DEFAULT_CHECK_STRIDE, allocateArena: bool = False) -> None:
        self.startBackgroundWorker, self.pacerBudgetNs, self.pacerParkNs, self.pacerCheckStride = bool(startBackgroundWorker), int(pacerBudgetNs), int(pacerParkNs), int(pacerCheckStride)
        z = np.zeros
        self._aa_c = np.array([-1.0, 0.0, 0.0, 0.0, 0.0], np.float64)
        self._ing_f64 = z(BG_ING_F64_LEN, np.float64)
        _init_default_ing_f64(self._ing_f64)
        self._ingest_i64 = z(BG_INGEST_I64_LEN, np.int64)
        self._ingest_i64[BG_I_PEND_RST_SLOT_IDX] = -1
        self._ingest_i64[BG_I_PEND_RST_TIME_SLOT_IDX] = -1
        self._ingest_i64[BG_I_PEND_RST_TIME_RC] = -1
        stride_init = float(type(self).STRIDE_S)
        self._ingest_f64 = z(BG_INGEST_F64_LEN, np.float64)
        self._ingest_f64[BG_F_NOMINAL_LAG_S] = LAG_NOMINAL_S
        self._ingest_f64[BG_F_SOLVE_STRIDE_S] = stride_init
        self._ingest_u8 = z(BG_INGEST_U8_LEN, np.uint8)
        self._ingest_u8[BG_U_ENABLED] = 1
        self._ingest_u8[BG_U_RUN_MOUNTING_PASS] = 1
        self._ingest_u8[BG_U_RUN_ARM_FIX_B] = 1
        self._ingest_u8[BG_U_WARM_START] = 1
        self._ingest_u8[BG_U_USE_CAL_DEBIAS] = 1
        self._ingest_u8[BG_U_AA_NEED_RESET] = 1
        self._priors_f64 = z(BG_PRIORS_F64_LEN, np.float64)
        self._priors_f64[PR_YAW_CAND_ST : PR_YAW_CAND_ST + 4] = (0.0, -1.0, -1.0, -1e9)
        self._priors_i32 = np.full(CAL_PRIOR_HIST_CAP, -1, np.int32)
        self._priors_bool = z(72, np.bool_)
        self._solve_i64 = z(BG_SOLVE_I64_LEN, np.int64)
        self._solve_i64[BG_SI_YAW_PRIOR_RC] = -1
        self._solve_i64[BG_SI_CAL_PRIOR_LAST] = -1
        self._solve_i64[BG_SI_SNAP_YAW_RC] = -1
        self._solve_i64[BG_SI_SNAP_CAL_LAST] = -1
        self._solve_f64 = z(BG_SOLVE_F64_LEN, np.float64)
        self._solve_f64[BG_SF_LAG_S] = LAG_NOMINAL_S
        self._solve_f64[BG_SF_SOLVE_STRIDE_S] = stride_init
        self._solve_f64[BG_SF_LAST_EXITED_T_SEC] = -1e9
        self._solve_f64[BG_SF_CAUSAL_STAND_Y] = 1.55
        self._solve_f64[BG_SF_SNAP_LAST_EXITED_T_SEC] = -1e9
        self._solve_f64[BG_SF_SNAP_CAUSAL_Y] = 1.62
        self._solve_f64[BG_SF_LAST_SOLVE_T_SEC] = -1e9
        self._solve_u8 = z(BG_SOLVE_U8_LEN, np.uint8)
        self._pub_psi, self._pub_obs, self._pub_sig, self._pub_me, self._pub_lsp = z(NUM_IMUS), z(NUM_IMUS, np.int32), np.full(NUM_IMUS, 90.0), z(NUM_IMUS), z(81)
        self._pub_u_bg, self._pub_g_bg, self._pub_rhs_bg, self._pub_u_win_bg = z((NUM_EDGES_TOTAL, 6)), z((NUM_EDGES_TOTAL, 36)), z((NUM_EDGES_TOTAL, 6)), z((NUM_EDGES_TOTAL, 6))
        self._pub_edge_b, self._pub_mount, self._pub_arm_f32 = z((3, NUM_EDGES_TOTAL), np.bool_), z((2, MOUNT_SLOTS)), z((2, 2), np.float32)
        self._pub_arm_f32[1, :] = np.float32(90.0)
        self._pub_i64, self._pub_f64, self._pub_u8 = z(9, np.int64), z(4), z(8, np.uint8)
        self._yc_rc = np.full(CAL_PRIOR_HIST_CAP, -1, np.int32)
        self._yc_rad = np.zeros((CAL_PRIOR_HIST_CAP, 7), np.float64)
        self._yc_wr = 0
        self._has_om_yc = False
        self._pend_psi, self._pend_obs, self._pend_sig, self._pend_me, self._pend_lsp = z(NUM_IMUS), z(NUM_IMUS, np.int32), np.full(NUM_IMUS, 90.0), z(NUM_IMUS), z(81)
        self._pend_u_bg, self._pend_g_bg, self._pend_rhs_bg, self._pend_u_win_bg = z((NUM_EDGES_TOTAL, 6)), z((NUM_EDGES_TOTAL, 36)), z((NUM_EDGES_TOTAL, 6)), z((NUM_EDGES_TOTAL, 6))
        self._pend_edge_b, self._pend_mount, self._pend_arm_f32 = z((3, NUM_EDGES_TOTAL), np.bool_), z((2, MOUNT_SLOTS)), z((2, 2), np.float32)
        self._pend_arm_f32[1, :] = np.float32(90.0)
        self._pend_i64, self._pend_f64, self._pend_u8 = z(8, np.int64), z(4), z(8, np.uint8)
        self.writeStartSeq = _I64Atomic(self._ingest_i64, BG_I_WRITE_START_SEQ)
        self.writeCommitSeq = _I64Atomic(self._ingest_i64, BG_I_WRITE_COMMIT_SEQ)
        self.validFloorSeq = _I64Atomic(self._ingest_i64, BG_I_VALID_FLOOR_SEQ)
        self.solveEpoch = _I64Atomic(self._ingest_i64, BG_I_SOLVE_EPOCH)
        self.workerRunning, self.workerStopRequested, self.workerWakePending = _Atomic(False), _Atomic(False), _Atomic(False)
        self.arenaLock, self.publishLock, self.arena, self.state, self.workerThread, self._workerWakeEvent = threading.RLock(), threading.RLock(), None, None, None, threading.Event()
        self.lastWakeNs = self.lastCtrlResolveNs = 0
        self._workerAnchorNs = self._lastSolveStartNs = 0
        self._lastUnparkedRefNs = -1
        self.lastSolveCpuMs = self.lastSolveWallMs = self.lastDutyCycle = 0.0
        self.cachedLeftHand = self.cachedRightHand = None
        self._tmpAcc3, self._zero3, self._fresh_u8 = z(3), z(3), z(9, np.uint8)
        self.publishSlots = (BackgroundReferenceResult(), BackgroundReferenceResult())
        self.nextPublishSlotIdx, self.liveResult, self.pendingReplayResult, self.onBeforePriorCommitForTest, self.pacer = 1, self.publishSlots[0], BackgroundReferenceResult(), None, CooperativePacer(self.pacerBudgetNs, self.pacerParkNs, self.pacerCheckStride)
        if allocateArena:
            self.ensureBuffersAllocated()

    enabled = property(lambda s: bool(s._ingest_u8[BG_U_ENABLED]), lambda s, v: s._ingest_u8.__setitem__(BG_U_ENABLED, np.uint8(1 if v else 0)))
    runMountingPass = property(lambda s: bool(s._ingest_u8[BG_U_RUN_MOUNTING_PASS]), lambda s, v: s._ingest_u8.__setitem__(BG_U_RUN_MOUNTING_PASS, np.uint8(1 if v else 0)))
    runArmFixB = property(lambda s: bool(s._ingest_u8[BG_U_RUN_ARM_FIX_B]), lambda s, v: s._ingest_u8.__setitem__(BG_U_RUN_ARM_FIX_B, np.uint8(1 if v else 0)))
    warmStartEnabled = property(lambda s: bool(s._ingest_u8[BG_U_WARM_START]), lambda s, v: s._ingest_u8.__setitem__(BG_U_WARM_START, np.uint8(1 if v else 0)))
    useCalDebias = property(lambda s: bool(s._ingest_u8[BG_U_USE_CAL_DEBIAS]), lambda s, v: s._ingest_u8.__setitem__(BG_U_USE_CAL_DEBIAS, np.uint8(1 if v else 0)))
    pausedForCalibration = property(lambda s: bool(s._ingest_u8[BG_U_PAUSED_CALIB]), lambda s, v: s._ingest_u8.__setitem__(BG_U_PAUSED_CALIB, np.uint8(1 if v else 0)))
    pausedForTracking = property(lambda s: bool(s._ingest_u8[BG_U_PAUSED_TRACKING]), lambda s, v: s._ingest_u8.__setitem__(BG_U_PAUSED_TRACKING, np.uint8(1 if v else 0)))
    hmdStabilizing = property(lambda s: bool(s._ingest_u8[BG_U_HMD_STABILIZING]), lambda s, v: s._ingest_u8.__setitem__(BG_U_HMD_STABILIZING, np.uint8(1 if v else 0)))
    nominalLagS = property(lambda s: float(s._ingest_f64[BG_F_NOMINAL_LAG_S]), lambda s, v: s._ingest_f64.__setitem__(BG_F_NOMINAL_LAG_S, float(v)))
    solveStrideS = property(lambda s: float(s._ingest_f64[BG_F_SOLVE_STRIDE_S]), lambda s, v: s._ingest_f64.__setitem__(BG_F_SOLVE_STRIDE_S, float(v)))
    currentRc = property(lambda s: int(s._ingest_i64[BG_I_CURRENT_RC]), lambda s, v: s._ingest_i64.__setitem__(BG_I_CURRENT_RC, int(v)))
    currentMountEpoch = property(lambda s: int(s._ingest_i64[BG_I_CURRENT_MOUNT_EPOCH]), lambda s, v: s._ingest_i64.__setitem__(BG_I_CURRENT_MOUNT_EPOCH, int(v)))
    resetRingWriteIdx = property(lambda s: int(s._ingest_i64[BG_I_RST_WRITE_IDX]))
    resetRingCount = property(lambda s: int(s._ingest_i64[BG_I_RST_COUNT]))
    pendingResetTimeSlotIdx = property(lambda s: int(s._ingest_i64[BG_I_PEND_RST_TIME_SLOT_IDX]))
    solvesCompleted = property(lambda s: int(s._solve_i64[BG_SI_SOLVES_COMPLETED]))
    solvesSkippedIdle = property(lambda s: int(s._solve_i64[BG_SI_SOLVES_SKIPPED]))
    solvesAborted = property(lambda s: int(s._solve_i64[BG_SI_SOLVES_ABORTED]))
    lastPubLagSec = property(lambda s: float(s._solve_f64[BG_SF_LAST_PUB_LAG_S]))

    def __del__(self) -> None:
        try:
            if getattr(self, "workerThread", None) is not None or self.workerRunning.get(): self.shutdown()
        except Exception: pass
    cyclicJacobi6x6Eigenvalues = staticmethod(lambda a6x6, aOff, outEigs6, workA36=None: (o := np.empty(6), ret := float(_jacobi6_eigs(np.ascontiguousarray(a6x6, np.float64), int(aOff), o, np.empty(36))), outEigs6.__setitem__(slice(None, 6), o))[1])
    woodburyInfoPredict9x9 = staticmethod(lambda lPost81, qDiag9, outLPred81, workM81=None, workLm81=None, workY81=None: (o := np.empty(81), _woodbury_predict_9x9(np.ascontiguousarray(lPost81[:81], np.float64), np.ascontiguousarray(qDiag9[:9], np.float64), o), outLPred81.__setitem__(slice(None, 81), o)) and None)
    @staticmethod
    def huber2dYawAlign3Out(tx, tz, sx, sz, count, actIdx, w, deltaHub, nIter, magThresh, fsScale, out3) -> None:
        c = int(count); o, ai, wk = np.zeros(3), np.empty(max(1, c), np.int32), np.empty(max(1, c))
        if c > 0:
            _huber2d_align_core(np.ascontiguousarray(tx[:c], np.float64), np.ascontiguousarray(tz[:c], np.float64), np.ascontiguousarray(sx[:c], np.float64), np.ascontiguousarray(sz[:c], np.float64), c, float(deltaHub), int(nIter), float(magThresh), float(fsScale), ai, wk, o)
            if actIdx is not None: actIdx[:c] = ai
            if w is not None: w[:c] = wk
        out3[:3] = o
    findCalPriorSlot = staticmethod(lambda rcArr, targetRc: -1 if targetRc < 0 else next((i for i in range(CAL_PRIOR_HIST_CAP) if int(rcArr[i]) == targetRc), -1))
    _unparkWorker = lambda self: self._workerWakeEvent.set() if self.workerThread is not None else None
    def updateAnatColdNominalPriors(self) -> None:
        _update_u_nom_py(self._ing_f64)
    def setBoneOffsetsFromSkeleton(self, skeleton: Any) -> None:
        offs = getattr(skeleton, "offsets", None); g = (lambda k: float(offs[int(k)])) if offs is not None else (lambda k: float(skeleton.humanPoseManager.getOffset(k)))
        self.setBoneOffsets(*(g(k) for k in (SkeletonConfigOffsets.HEAD, SkeletonConfigOffsets.NECK, SkeletonConfigOffsets.UPPER_CHEST, SkeletonConfigOffsets.CHEST, SkeletonConfigOffsets.WAIST, SkeletonConfigOffsets.HIP, SkeletonConfigOffsets.HIPS_WIDTH, SkeletonConfigOffsets.UPPER_LEG, SkeletonConfigOffsets.LOWER_LEG, SkeletonConfigOffsets.SHOULDERS_WIDTH, SkeletonConfigOffsets.SHOULDERS_DISTANCE, SkeletonConfigOffsets.UPPER_ARM, SkeletonConfigOffsets.LOWER_ARM)))
    def setBoneOffsets(self, headShift: float = DEFAULT_HEAD_SHIFT, neckLength: float = DEFAULT_NECK_LENGTH, upperChestLen: float = 0.19991, chestLen: float = 0.19991, waistLen: float = 0.18464, hipLen: float = 0.041122817, hipsWidth: float = 0.26, upperLegLen: float = 0.41781, lowerLegLen: float = 0.50828, shouldersWidth: float = 0.35, shouldersDistance: float = 0.08, upperArmLen: float = 0.26, lowerArmLen: float = 0.25) -> None:
        if self.state is not None:
            bgref_set_bone_offsets_njit(self.state, float(headShift), float(neckLength), float(upperChestLen), float(chestLen), float(waistLen), float(hipLen), float(hipsWidth), float(upperLegLen), float(lowerLegLen), float(shouldersWidth), float(shouldersDistance), float(upperArmLen), float(lowerArmLen))
        else:
            b = self._ing_f64
            hs, nk, hp, wa, lc = max(0.0, float(headShift)), max(0.0, float(neckLength)), max(0.02, float(hipLen)), max(0.05, float(waistLen)), max(0.10, float(upperChestLen) + float(chestLen))
            ul, ll, hw, sw, sd, ua, la = max(0.10, float(upperLegLen)), max(0.10, float(lowerLegLen)), max(0.10, float(hipsWidth)), max(0.20, float(shouldersWidth)), max(0.02, float(shouldersDistance)), max(0.12, float(upperArmLen)), max(0.12, float(lowerArmLen))
            b[ING_BONES : ING_BONES + 13] = (hs, nk, hp, wa, lc, ul, ll, hw, sw, sd, ua, la, min(2.20, max(1.10, ul + ll + hp + wa + lc + nk + 0.02)))
            _update_u_nom_py(b)
            b[ING_U_CH_NOM : ING_U_CH_NOM + 3] = (0.0, max(0.15, 0.75 * lc), 0.0)
    def ensureBuffersAllocated(self) -> bool:
        if self.arena is None:
            with self.arenaLock:
                if self.arena is None:
                    a, z = _Arena(), np.zeros
                    self.state = BgRefState(
                        a.ringTSec, a.ringImuQ3, a.ringImuAcc, a.ringHmdPos, a.ringHmdQ3, a.ringHandPos, a.ringRc, a.ringFlags,
                        a._aa_buf, a.aaPrevQ, self._aa_c, a._rst_i32, a.rstTSec, a._rst_f64,
                        self._ing_f64, self._ingest_i64, self._ingest_f64, self._ingest_u8,
                        z(9, np.uint8), z((9, 4), np.float64), z((9, 3), np.float64),
                        z(RING_CAP, np.float64), z(RING_CAP * 27, np.float32), z(RING_CAP * 27, np.float32),
                        z(RING_CAP * 3, np.float32), z(RING_CAP * 3, np.float32), z(RING_CAP * 6, np.float32),
                        z(RING_CAP, np.int32), z(RING_CAP, np.int32),
                        z((3, RESET_RING_CAP), np.int32), z(RESET_RING_CAP, np.float64), z((2, RESET_RING_CAP * 9), np.float64),
                        a.segFlags, a.segUpY7, a._filt, a.trkBufA, a.trkBufB, a.hmdAhf,
                        a.gridTG, a.gridObs, a.gridLocW, a.gridLf, a.gridVec64, a.gridDiag32, a.gridByte,
                        a._seg_i32, a._seg_bool, a._seg_f64, a._chain_f64, a._strap_f64,
                        a._work_f64, a._work_i32, a._work_bool, a._arm_out_f32,
                        self._priors_f64, self._priors_i32, self._priors_bool, self._solve_i64, self._solve_f64, self._solve_u8,
                        self._pub_psi, self._pub_obs, self._pub_sig, self._pub_me, self._pub_lsp,
                        self._pub_u_bg, self._pub_g_bg, self._pub_rhs_bg, self._pub_u_win_bg, self._pub_edge_b, self._pub_mount, self._pub_arm_f32,
                        self._pub_i64, self._pub_f64, self._pub_u8,
                        self._pend_psi, self._pend_obs, self._pend_sig, self._pend_me, self._pend_lsp,
                        self._pend_u_bg, self._pend_g_bg, self._pend_rhs_bg, self._pend_u_win_bg, self._pend_edge_b, self._pend_mount, self._pend_arm_f32,
                        self._pend_i64, self._pend_f64, self._pend_u8,
                    )
                    self.arena = a
                    self._ingest_u8[BG_U_ARENA_ALLOCATED] = 1
        return True
    def getArmCh2Diag(self) -> dict[str, Any]:
        if self.arena is None:
            return {"enabled": False}
        wk = self.arena._work_f64
        st = wk[WK_ARM_CH2_STATS : WK_ARM_CH2_STATS + 7]
        return {
            "enabled": bool(wk[WK_ARM_CH2_EN] >= 0.5),
            "sigma_plane_m": ARM_CH2_SIGMA_PLANE_M,
            "solves_total": int(round(float(st[0]))),
            "solves_ch2_L": int(round(float(st[1]))),
            "solves_ch2_R": int(round(float(st[2]))),
            "bins_ch2_L": int(round(float(st[3]))),
            "bins_ch2_R": int(round(float(st[4]))),
            "bins_ch1_L": int(round(float(st[5]))),
            "bins_ch1_R": int(round(float(st[6]))),
            "m_deg_L": round(float(wk[WK_ARM_CH2_M_RAD + 0]) * RAD_TO_DEG, 2),
            "m_deg_R": round(float(wk[WK_ARM_CH2_M_RAD + 1]) * RAD_TO_DEG, 2),
            "m_valid_L": bool(wk[WK_ARM_CH2_M_VALID + 0] > 0.5),
            "m_valid_R": bool(wk[WK_ARM_CH2_M_VALID + 1] > 0.5),
        }
    def releaseBuffers(self) -> None:
        self.solveEpoch.incrementAndGet(); self._unparkWorker()
        with self.arenaLock:
            self.arena = None; self.state = None; self._ingest_u8[BG_U_ARENA_ALLOCATED] = 0
            self.writeStartSeq.set(0); self.writeCommitSeq.set(0); self.validFloorSeq.set(0)
            self._ingest_i64[BG_I_RST_COUNT] = 0; self._ingest_i64[BG_I_RST_WRITE_IDX] = 0
            self._ingest_i64[BG_I_LAST_INGEST_NS] = 0; self._ingest_i64[BG_I_LATEST_OPTICAL_MASK] = 0
            self._workerAnchorNs = self._lastSolveStartNs = 0; self._lastUnparkedRefNs = -1
            self._ingest_i64[BG_I_PEND_RST_TIME_SLOT_IDX] = -1; self._ingest_i64[BG_I_PEND_RST_TIME_RC] = -1
            self._ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK] = 0
            self._ingest_i64[BG_I_FROZEN_ONLINE_LOCKED_MASK] = 0
            self._ingest_u8[BG_U_HAS_FROZEN_ONLINE_U] = 0
            self._ing_f64[ING_FROZEN_ONLINE_U : ING_FROZEN_ONLINE_U + 54] = 0.0
            self._yc_rc.fill(np.int32(-1)); self._yc_rad.fill(0.0); self._yc_wr = 0; self._has_om_yc = False
            self.clearHmdFreezeState(); self.clearHandFreezeState(); self.clearPersistentPriorsLocked()
        with self.publishLock:
            for r in (self.publishSlots[0], self.publishSlots[1], self.pendingReplayResult): r.clear()
            self._clear_pub_pend_py()
            self.liveResult, self.nextPublishSlotIdx = self.publishSlots[0], 1
    def _clear_pub_pend_py(self) -> None:
        self._pub_psi.fill(0.0); self._pub_obs.fill(0); self._pub_sig.fill(90.0); self._pub_me.fill(0.0); self._pub_lsp.fill(0.0)
        self._pub_u_bg.fill(0.0); self._pub_g_bg.fill(0.0); self._pub_rhs_bg.fill(0.0); self._pub_u_win_bg.fill(0.0); self._pub_edge_b.fill(False); self._pub_mount.fill(0.0)
        self._pub_arm_f32[0].fill(np.float32(0.0)); self._pub_arm_f32[1].fill(np.float32(90.0)); self._pub_i64.fill(0); self._pub_f64.fill(0.0); self._pub_u8.fill(0)
        self._pend_psi.fill(0.0); self._pend_obs.fill(0); self._pend_sig.fill(90.0); self._pend_me.fill(0.0); self._pend_lsp.fill(0.0)
        self._pend_u_bg.fill(0.0); self._pend_g_bg.fill(0.0); self._pend_rhs_bg.fill(0.0); self._pend_u_win_bg.fill(0.0); self._pend_edge_b.fill(False); self._pend_mount.fill(0.0)
        self._pend_arm_f32[0].fill(np.float32(0.0)); self._pend_arm_f32[1].fill(np.float32(90.0)); self._pend_i64.fill(0); self._pend_f64.fill(0.0); self._pend_u8.fill(0)
    def startWorker(self) -> None:
        if self.startBackgroundWorker and self.workerRunning.compareAndSet(False, True): self.workerStopRequested.set(False); self._workerWakeEvent.clear(); self.workerThread = threading.Thread(target=self.workerLoop, name="BackgroundRef-Worker", daemon=True); self.workerThread.start()
    def shutdown(self) -> None:
        self.workerStopRequested.set(True); self.solveEpoch.incrementAndGet(); t = self.workerThread
        if t is not None:
            self._workerWakeEvent.set()
            if t is not threading.current_thread(): t.join(timeout=1.0)
            self.workerThread = None
        self.workerRunning.set(False); self.releaseBuffers()
    def setEnabledState(self, enable: bool) -> None:
        if self.enabled == bool(enable): return
        self.enabled = bool(enable); self._ingest_u8[BG_U_AA_NEED_RESET] = 1
        if not self.enabled: self.releaseBuffers()
        elif self.startBackgroundWorker: self.startWorker()
    def _set_gate_flag(self, u_idx: int, val: bool) -> None:
        v = np.uint8(1 if val else 0)
        if self._ingest_u8[u_idx] == v: return
        self._ingest_u8[u_idx] = v; self._ingest_u8[BG_U_AA_NEED_RESET] = 1; self.clearHmdFreezeState()
        if v != 0: self.solveEpoch.incrementAndGet(); self._unparkWorker()
        else: self._ingest_i64[BG_I_PREV_TICK_NS] = 0
    setPausedForCalibrationState, setHmdStabilizingState = (lambda self, paused: self._set_gate_flag(BG_U_PAUSED_CALIB, paused)), (lambda self, stabilizing: self._set_gate_flag(BG_U_HMD_STABILIZING, stabilizing))
    setPausedForTrackingState = lambda self, paused: (self.onPauseTracking if paused else self.onUnpauseTracking)() if self.pausedForTracking != bool(paused) else None
    def onPauseTracking(self) -> None:
        self._ingest_u8[BG_U_PAUSED_TRACKING] = 1; self._ingest_u8[BG_U_AA_NEED_RESET] = 1; self._ingest_u8[BG_U_POOL_PAUSE] = 1
        self.clearHmdFreezeState(); self.clearHandFreezeState(); self.solveEpoch.incrementAndGet(); self._unparkWorker()
    def onUnpauseTracking(self) -> None:
        self._ingest_u8[BG_U_PAUSED_TRACKING] = 0; self._ingest_u8[BG_U_AA_NEED_RESET] = 1; self._ingest_i64[BG_I_PREV_TICK_NS] = 0
        self.clearHmdFreezeState(); self.clearHandFreezeState()
    def set_om_yaw_comp_rad7(self, rc: int, yc7: Optional[Sequence[float]]) -> None:
        rci = int(rc)
        with self.arenaLock:
            if rci < 0:
                if yc7 is None:
                    self._yc_rc.fill(np.int32(-1))
                    self._yc_rad.fill(0.0)
                    self._yc_wr = 0
                    self._has_om_yc = False
                return
            slot = -1
            for i in range(CAL_PRIOR_HIST_CAP):
                if int(self._yc_rc[i]) == rci:
                    slot = i
                    break
            if yc7 is None:
                if slot >= 0:
                    self._yc_rc[slot] = np.int32(-1)
                    self._yc_rad[slot, :] = 0.0
                    self._has_om_yc = bool(np.any(self._yc_rc >= 0))
                return
            any_nz = False
            tmp = np.zeros(7, dtype=np.float64)
            for k in range(7):
                v = float(yc7[k]) if k < len(yc7) else 0.0
                if math.isfinite(v) and abs(v) > 1e-9:
                    tmp[k] = v
                    any_nz = True
            if not any_nz:
                if slot >= 0:
                    self._yc_rc[slot] = np.int32(-1)
                    self._yc_rad[slot, :] = 0.0
                    self._has_om_yc = bool(np.any(self._yc_rc >= 0))
                return
            if slot < 0:
                slot = self._yc_wr % CAL_PRIOR_HIST_CAP
                self._yc_wr += 1
            self._yc_rc[slot] = np.int32(rci)
            self._yc_rad[slot, :] = tmp
            self._has_om_yc = True
    setOmYawCompRad7 = set_om_yaw_comp_rad7

    def _do_hard_reset(self, rtype: ResetType) -> None:
        if self.state is not None:
            with self.arenaLock:
                self._yc_rc.fill(np.int32(-1)); self._yc_rad.fill(0.0); self._yc_wr = 0; self._has_om_yc = False
                bgref_reset_njit(self.state, rtype.code)
            self._sync_live_invalidated()
        else:
            old = self.currentRc; self.currentRc = old + 1; self.currentMountEpoch = self.currentMountEpoch + 1
            self._ingest_u8[BG_U_PEND_RC_JUMP] = 1; self._ingest_u8[BG_U_AA_NEED_RESET] = 1; self._ingest_u8[BG_U_PEND_YAW_DHW_CAP] = 0
            self.clearHmdFreezeState(); self.clearHandFreezeState(); self.solveEpoch.incrementAndGet(); self.invalidateLiveResults()
            with self.arenaLock:
                self._yc_rc.fill(np.int32(-1)); self._yc_rad.fill(0.0); self._yc_wr = 0; self._has_om_yc = False
                self.clearPersistentPriorsLocked()
        self._unparkWorker()
    onFullReset, onMountingReset = (lambda self: self._do_hard_reset(ResetType.FULL)), (lambda self, yawResetIncluded=True: self._do_hard_reset(ResetType.MOUNTING if yawResetIncluded else ResetType.MOUNTING_ONLY))
    def onYawReset(self) -> None:
        if self.state is not None:
            bgref_reset_njit(self.state, ResetType.YAW.code)
            self._sync_live_invalidated()
        else:
            old = self.currentRc; self.currentRc = old + 1; self._ingest_u8[BG_U_PEND_RC_JUMP] = 1; self._ingest_u8[BG_U_AA_NEED_RESET] = 1
            self.clearHmdFreezeState(); self.clearHandFreezeState()
            self._ing_f64[ING_PRE_RESET_Q4 : ING_PRE_RESET_Q4 + 36] = self._ing_f64[ING_LAST_FRESH_Q4 : ING_LAST_FRESH_Q4 + 36]
            self._ingest_i64[BG_I_PRE_RESET_VALID_MASK] = self._ingest_i64[BG_I_LAST_FRESH_VALID_MASK]
            self.solveEpoch.incrementAndGet(); self._ingest_i64[BG_I_PEND_RST_SLOT_IDX] = -1; self._ingest_u8[BG_U_PEND_YAW_DHW_CAP] = 1
            self.invalidateLiveResults()
        self._unparkWorker()
    def onRecenterShift(self) -> None:
        if self.state is not None: bgref_reset_njit(self.state, ResetType.RECENTER.code)
        else:
            self._ingest_u8[BG_U_AA_NEED_RESET] = 1; self._ingest_u8[BG_U_POOL_DISCONT] = 1
            self.clearHmdFreezeState(); self.clearHandFreezeState(); self.solveEpoch.incrementAndGet(); self._ingest_i64[BG_I_RECENTER_EPOCH] += 1; self._pub_u8[BG_PU_HAS_PENDING] = 0
        self._unparkWorker()
    def onStrapColdReset(self) -> None:
        if self.state is not None:
            with self.arenaLock: bgref_reset_njit(self.state, ResetType.STRAP_SLIP.code)
            self._sync_live_invalidated()
        else:
            self.solveEpoch.incrementAndGet(); self._ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK] = 0; self.invalidateLiveResults()
            with self.arenaLock:
                self._solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] = 0
                self._ingest_i64[BG_I_FROZEN_ONLINE_LOCKED_MASK] = 0
                self._ingest_u8[BG_U_HAS_FROZEN_ONLINE_U] = 0
                self._ing_f64[ING_FROZEN_ONLINE_U : ING_FROZEN_ONLINE_U + 54] = 0.0
        self._unparkWorker()
    def isCalibratedMountingMode(self) -> bool:
        return bool(self._ingest_u8[BG_U_CALIBRATED_MOUNTING_MODE])
    def setCalibratedMountingMode(self, calibrated: bool) -> None:
        self._ingest_u8[BG_U_CALIBRATED_MOUNTING_MODE] = np.uint8(1 if calibrated else 0)
    def setFrozenOnlineStrapEstimates(self, uOnline54: Any, lockedMask: int) -> None:
        arr = np.ascontiguousarray(uOnline54, np.float64).ravel()
        if self.state is not None:
            with self.arenaLock: bgref_set_frozen_online_strap_njit(self.state, arr, int(lockedMask))
        else:
            n_cp = min(NUM_EDGES_TOTAL * 6, arr.size)
            if n_cp < 6: return
            with self.arenaLock:
                for i in range(n_cp):
                    v = float(arr[i])
                    self._ing_f64[ING_FROZEN_ONLINE_U + i] = v if math.isfinite(v) else float(self._ing_f64[ING_U_NOM + i])
                for i in range(n_cp, NUM_EDGES_TOTAL * 6):
                    self._ing_f64[ING_FROZEN_ONLINE_U + i] = float(self._ing_f64[ING_U_NOM + i])
                self._ingest_i64[BG_I_FROZEN_ONLINE_LOCKED_MASK] = int(lockedMask)
                self._ingest_u8[BG_U_HAS_FROZEN_ONLINE_U] = 1
    def requestStrapPriorReanchor(self, edgeMask: int) -> None:
        cm = int(edgeMask) & M4A_EDGE_MASK
        if cm != 0:
            self._ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK] = int(self._ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK]) | cm
    is_calibrated_mounting_mode, set_calibrated_mounting_mode = isCalibratedMountingMode, setCalibratedMountingMode
    set_frozen_online_strap_estimates, request_strap_prior_reanchor = setFrozenOnlineStrapEstimates, requestStrapPriorReanchor
    on_full_reset, on_yaw_reset, on_mounting_reset, on_recenter_shift, set_paused_for_tracking, on_unpause_tracking = onFullReset, onYawReset, onMountingReset, onRecenterShift, setPausedForTrackingState, onUnpauseTracking
    def _sync_live_invalidated(self) -> None:
        with self.publishLock:
            s = self.publishSlots[self.nextPublishSlotIdx]; s.clear(); s.rc, s.mountEpoch = self.currentRc, self.currentMountEpoch; self.liveResult, self.nextPublishSlotIdx = s, 1 - self.nextPublishSlotIdx
    def invalidateLiveResults(self) -> None:
        with self.publishLock:
            self._pub_u8[BG_PU_HAS_PENDING] = 0; self._pub_u8[BG_PU_VALID] = 0
            s = self.publishSlots[self.nextPublishSlotIdx]; s.clear(); s.rc, s.mountEpoch = self.currentRc, self.currentMountEpoch; self.liveResult, self.nextPublishSlotIdx = s, 1 - self.nextPublishSlotIdx
    def clearHmdFreezeState(self) -> None:
        self._ingest_f64[BG_F_HMD_FROZEN_ACCUM_S] = 0.0; self._ingest_u8[BG_U_HAS_PREV_RAW_HMD] = 0
    def clearHandFreezeState(self) -> None:
        self._ingest_i64[BG_I_HAND_FRZ_STREAK_0] = 0; self._ingest_i64[BG_I_HAND_FRZ_STREAK_1] = 0
        self._ingest_u8[BG_U_HAS_PREV_RAW_HAND_OFF : BG_U_HAS_PREV_RAW_HAND_OFF + 2] = 0
        self._ingest_u8[BG_U_HAS_PREV_ARM_FRZ_OFF : BG_U_HAS_PREV_ARM_FRZ_OFF + 2] = 0
        self._ingest_u8[BG_U_HAS_PREV_HMD_FRZ] = 0; self._ingest_i64[BG_I_PREV_HAND_PUSH_NS] = 0
    def _clear_arm_priors(a):
        for arr, v in (
            (a.logPExitArm, 0.0), (a.armPriorValid, False), (a.armPriorRc, -1), (a.armPriorTSec, 0.0),
            (a.logPExitArmCh1, 0.0), (a.armPriorValidCh1, False), (a.armPriorRcCh1, -1), (a.armPriorTSecCh1, 0.0),
            (a.armDeffPrev, 0.0), (a.armDeffAccLoss, 0.0), (a.armDeffAccW, 0.0),
        ):
            arr.fill(v)
        a._work_f64[WK_ARM_CH2_M_RAD : WK_ARM_CH2_M_N + 2] = 0.0
        a._work_f64[WK_ARM_CH2_M_T : WK_ARM_CH2_M_T + 2] = -1e9
        a._work_f64[WK_ARM_CH2_CAND_M_T : WK_ARM_CH2_CAND_M_T + 2] = -1e9
    _clear_arm_priors = staticmethod(_clear_arm_priors)
    def clearPersistentPriorsLocked(self) -> None:
        self._solve_u8[BG_SU_YAW_PRIOR_VALID] = 0; self._solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] = 0
        self._ingest_i64[BG_I_PENDING_STRAP_REANCHOR_MASK] = 0; self._solve_i64[BG_SI_SNAP_PENDING_REANCHOR_MASK] = 0
        self._ingest_i64[BG_I_FROZEN_ONLINE_LOCKED_MASK] = 0; self._ingest_u8[BG_U_HAS_FROZEN_ONLINE_U] = 0
        self._ing_f64[ING_FROZEN_ONLINE_U : ING_FROZEN_ONLINE_U + 54] = 0.0
        self._solve_i64[BG_SI_YAW_PRIOR_RC] = -1; self._solve_i64[BG_SI_CAL_PRIOR_LAST] = -1; self._solve_i64[BG_SI_CAL_PRIOR_WR] = 0
        self._solve_f64[BG_SF_YAW_PRIOR_T_SEC] = 0.0; self._solve_f64[BG_SF_LAST_EXITED_T_SEC] = -1e9; self._solve_f64[BG_SF_LAST_SOLVE_T_SEC] = -1e9
        self._priors_f64[PR_YAW_MU : PR_YAW_MU + 9] = 0.0; self._priors_f64[PR_YAW_L : PR_YAW_L + 81] = 0.0
        self._priors_f64[PR_MNT_C : PR_MNT_C + 21] = 0.0; self._priors_f64[PR_CAL_YAW : PR_CAL_YAW + 72] = 0.0
        self._priors_i32.fill(-1); self._priors_bool.fill(False)
        if self.arena is not None: self.arena.gPrior.fill(0.0); self.arena.rhsPrior.fill(0.0); self._clear_arm_priors(self.arena)
    def recordResetEvent(self, oldRc: int, newRc: int, rtype: ResetType, tSec: float) -> int:
        if self.state is None: return -1
        return int(_bgref_record_reset_event_njit(self.state, int(oldRc), int(newRc), rtype.code, float(tSec)))
    def putCalPriorInSnap(self, a: _Arena, targetRc: int, yaw9: np.ndarray, locked9: np.ndarray) -> None:
        if targetRc < 0: return
        slot = self.findCalPriorSlot(a.snapCalPriorRc, targetRc)
        is_new = slot < 0
        if is_new:
            slot = a.snapCalPriorWriteIdx % CAL_PRIOR_HIST_CAP; a.snapCalPriorWriteIdx = (slot + 1) % CAL_PRIOR_HIST_CAP; a.snapCalPriorRc[slot] = targetRc
        off = slot * 9
        if is_new:
            a.snapCalPriorEdgeYaw[off : off + 9], a.snapCalPriorEdgeLocked[off : off + 9] = yaw9[:9], locked9[:9]
        else:
            for e in range(NUM_EDGES_TOTAL):
                if e != 6 and e != 7 and bool(a.snapCalPriorEdgeLocked[off + e]) and (not bool(locked9[e])):
                    continue
                a.snapCalPriorEdgeYaw[off + e] = yaw9[e]
                a.snapCalPriorEdgeLocked[off + e] = locked9[e]
        a.snapCalPriorLastSlot = slot
        self._solve_i64[BG_SI_SNAP_CAL_WR] = a.snapCalPriorWriteIdx; self._solve_i64[BG_SI_SNAP_CAL_LAST] = slot
    def _sync_result_from_pub(self, dst: BackgroundReferenceResult) -> None:
        dst.valid = bool(self._pub_u8[BG_PU_VALID])
        dst.solveSeq = int(self._pub_i64[BG_PI_SOLVE_SEQ])
        dst.rc = int(self._pub_i64[BG_PI_RC])
        dst.mountEpoch = int(self._pub_i64[BG_PI_MOUNT_EPOCH])
        dst.armCtrlActiveMask = int(self._pub_i64[BG_PI_ARM_MASK])
        dst.windowStrapCleanMask = int(self._pub_i64[BG_PI_WINDOW_STRAP_CLEAN_MASK])
        dst.tPubSec = float(self._pub_f64[BG_PF_T_PUB_SEC])
        dst.tSolveSec = float(self._pub_f64[BG_PF_T_SOLVE_SEC])
        dst.windowEndTSec = float(self._pub_f64[BG_PF_WINDOW_END_T_SEC])
        dst.windowDurSec = float(self._pub_f64[BG_PF_WINDOW_DUR_SEC])
        dst.topologyMode6T = bool(self._pub_u8[BG_PU_TOPO_6T])
        dst.hasLeftArm = bool(self._pub_u8[BG_PU_HAS_L_ARM])
        dst.hasRightArm = bool(self._pub_u8[BG_PU_HAS_R_ARM])
        np.copyto(dst.psiBgDeg, self._pub_psi); np.copyto(dst.obsState, self._pub_obs)
        np.copyto(dst.sigmaBgDeg, self._pub_sig); np.copyto(dst.minEigBg, self._pub_me)
        np.copyto(dst.lsPub9x9, self._pub_lsp); np.copyto(dst.uBg, self._pub_u_bg)
        np.copyto(dst.gBg, self._pub_g_bg); np.copyto(dst.rhsBg, self._pub_rhs_bg)
        np.copyto(dst.uWinBg, self._pub_u_win_bg.ravel())
        np.copyto(dst.hasRhsBg, self._pub_edge_b[0]); np.copyto(dst.slipCleanBg, self._pub_edge_b[1]); np.copyto(dst.windowStrapClean, self._pub_edge_b[2])
        np.copyto(dst.mBgDeg, self._pub_mount[0]); np.copyto(dst.mountFisher, self._pub_mount[1])
        np.copyto(dst.armCtrlDeffM, self._pub_arm_f32[0]); np.copyto(dst.armCtrlSigmaDeg, self._pub_arm_f32[1])
    def _pack_skel_tracker(self, slot: int, tr: Any, nowNs: int) -> None:
        is_imu = (bool(getattr(tr, "is_imu", False)) and bool(getattr(tr, "has_rot", False)) and bool(getattr(tr, "has_acc", False)) and not _tr_is_opt(tr)) if hasattr(tr, "is_imu") else bool(getattr(tr, "isPhysicalImuWithAccelFlag", False))
        if tr is None or not _tr_send(tr) or not is_imu or not bool(getattr(tr, "accel_polarity_trusted", getattr(tr, "accelPolarityTrusted", True))):
            self._ingest_u8[BG_U_ING_FRESH_OFF + slot] = 0; return
        if hasattr(tr, "get_physics_rot"): q = tr.get_physics_rot(); qx, qy, qz, qw = float(q[1]), float(q[2]), float(q[3]), float(q[0]); tr.get_world_adjusted_accel(self._tmpAcc3); ax, ay, az = float(self._tmpAcc3[0]), float(self._tmpAcc3[1]), float(self._tmpAcc3[2])
        else: q = tr.getPhysicsRotation(); qx, qy, qz, qw = float(q.x), float(q.y), float(q.z), float(q.w); acc = tr.getAcceleration(); rh = getattr(tr, "resetsHandler", None); aw = rh.getWorldAdjustedAccel(acc) if (rh is not None and hasattr(rh, "getWorldAdjustedAccel")) else acc; ax, ay, az = float(aw.x), float(aw.y), float(aw.z)
        ldt = int(getattr(tr, "last_data_tick_ns", getattr(tr, "lastDataTickNs", 0))); qn2 = qx * qx + qy * qy + qz * qz + qw * qw
        ok = ((nowNs - ldt) * 1e-6 if (ldt > 0 and nowNs > ldt) else 0.0) <= _tr_hard_age(tr) and math.isfinite(qn2) and qn2 > 1e-24 and math.isfinite(ax + ay + az)
        self._ingest_u8[BG_U_ING_FRESH_OFF + slot] = np.uint8(1 if ok else 0)
        if ok:
            self._ing_f64[ING_Q4 + slot * 4 : ING_Q4 + slot * 4 + 4] = (qx, qy, qz, qw)
            self._ing_f64[ING_ACC + slot * 3 : ING_ACC + slot * 3 + 3] = (ax, ay, az)
    def _mirror_slot(self, dst: int, src: int) -> None:
        self._ingest_u8[BG_U_ING_FRESH_OFF + dst] = 1
        self._ing_f64[ING_Q4 + dst * 4 : ING_Q4 + dst * 4 + 4] = self._ing_f64[ING_Q4 + src * 4 : ING_Q4 + src * 4 + 4]
        self._ing_f64[ING_ACC + dst * 3 : ING_ACC + dst * 3 + 3] = self._ing_f64[ING_ACC + src * 3 : ING_ACC + src * 3 + 3]
    def _pack_hand_xyz(self, off: int, px: float, py: float, pz: float) -> bool:
        ok = math.isfinite(px + py + pz) and px * px + py * py + pz * pz > 1e-8
        self._ing_f64[ING_HAND_POS + off : ING_HAND_POS + off + 3] = (px, py, pz) if ok else 0.0; return ok
    def _pack_hand(self, off: int, tr: Any, nowNs: int) -> bool:
        if tr is None or not _tr_send(tr) or not bool(getattr(tr, "has_pos", getattr(tr, "hasPosition", False))): return self._pack_hand_xyz(off, 0.0, 0.0, 0.0)
        ldt = int(getattr(tr, "last_data_tick_ns", getattr(tr, "lastDataTickNs", 0)))
        if ((nowNs - ldt) * 1e-6 if (ldt > 0 and nowNs > ldt) else 0.0) > _tr_hard_age(tr): return self._pack_hand_xyz(off, 0.0, 0.0, 0.0)
        if hasattr(tr, "pos"): return self._pack_hand_xyz(off, float(tr.pos[0]), float(tr.pos[1]), float(tr.pos[2]))
        p = getattr(tr, "position", None) or (tr.getPosition() if hasattr(tr, "getPosition") else None); return self._pack_hand_xyz(off, float(p.x), float(p.y), float(p.z)) if p is not None else self._pack_hand_xyz(off, 0.0, 0.0, 0.0)
    def _is_push_due(self, nowNs: int) -> bool:
        return bool(self._ingest_u8[BG_U_PEND_RC_JUMP]) or int(self._ingest_i64[BG_I_LAST_PUSH_NS]) == 0 or (nowNs - int(self._ingest_i64[BG_I_LAST_PUSH_NS])) >= PUSH_INTERVAL_NS
    def _safe_stride_s(self) -> float:
        s = self.solveStrideS
        return max(1.0, s) if math.isfinite(s) else STRIDE_S
    def _maybe_wake_worker(self, nowNs: int, pushed: bool) -> None:
        if pushed:
            if self._workerAnchorNs == 0:
                self._workerAnchorNs = nowNs
            if self.startBackgroundWorker and self.workerRunning.get():
                min_stride_ns = int(self._safe_stride_s() * 1e9)
                ref_ns = self._lastSolveStartNs if self._lastSolveStartNs != 0 else self._workerAnchorNs
                if ref_ns != 0 and (nowNs - ref_ns) >= min_stride_ns and self._lastUnparkedRefNs != ref_ns:
                    self._lastUnparkedRefNs = ref_ns
                    self._workerWakeEvent.set()
    def ingestFromSkeleton(self, skeleton: Any, nowNs: Optional[int] = None, hasCleanResetFlag: bool = True, hmdStabilizingFlag: bool = False) -> bool:
        if nowNs is None: nowNs = time.monotonic_ns()
        if (not self.enabled) or self.pausedForCalibration or self.pausedForTracking or self.hmdStabilizing or hmdStabilizingFlag or bool(getattr(skeleton, "pause_tracking", False)) or (hasattr(skeleton, "getPauseTracking") and bool(skeleton.getPauseTracking())): self._ingest_u8[BG_U_AA_NEED_RESET] = 1; return False
        if not hasCleanResetFlag: return False
        pt = getattr(skeleton, "pos_trackers", None)
        if pt is not None: hip_t, waist_t, ch_t, uch_t, lth, rth, lsh, rsh, lua, rua = (pt[int(p)] for p in (TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST, TrackerPosition.UPPER_CHEST, TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG, TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG, TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM)); head, lh0, rh0 = getattr(skeleton, "head_tracker", None), getattr(skeleton, "l_hand_tracker", None), getattr(skeleton, "r_hand_tracker", None)
        else: hip_t, waist_t, ch_t, uch_t, lth, rth, lsh, rsh, lua, rua, head, lh0, rh0 = (getattr(skeleton, k, None) for k in ("hipTracker", "waistTracker", "chestTracker", "upperChestTracker", "leftUpperLegTracker", "rightUpperLegTracker", "leftLowerLegTracker", "rightLowerLegTracker", "leftUpperArmTracker", "rightUpperArmTracker", "headTracker", "leftHandTracker", "rightHandTracker"))
        hlive, wlive = (hip_t if _tr_send(hip_t) else None), (waist_t if _tr_send(waist_t) else None); pelvis, waist, chest = (hlive or wlive or hip_t or waist_t), (wlive if hlive is not None else None), ((ch_t if _tr_send(ch_t) else None) or (uch_t if _tr_send(uch_t) else None) or ch_t or uch_t)
        if None in (pelvis, chest, lth, rth, lsh, rsh, head): return False
        hsw = waist is not None; trs7 = (pelvis, waist if hsw else pelvis, chest, lth, rth, lsh, rsh); opts = tuple(_tr_is_opt(t) for t in trs7)
        if any((i != 1 or hsw) and (not opts[i]) and _tr_need_rst(t) and _tr_send(t) for i, t in enumerate(trs7)): return False
        has_l, has_r = (lua is not None and (not _tr_need_rst(lua)) and _tr_send(lua)), (rua is not None and (not _tr_need_rst(rua)) and _tr_send(rua))
        self._ingest_i64[BG_I_LATEST_OPTICAL_MASK] = sum((1 << i) for i in range(7) if opts[i]) | (128 if (has_l and _tr_is_opt(lua)) else 0) | (256 if (has_r and _tr_is_opt(rua)) else 0)
        for i, t in enumerate(trs7): self._pack_skel_tracker(i, t, nowNs)
        (self._pack_skel_tracker(7, lua, nowNs) if has_l else self._mirror_slot(7, 2)); (self._pack_skel_tracker(8, rua, nowNs) if has_r else self._mirror_slot(8, 2))
        ldt_h = int(getattr(head, "last_data_tick_ns", getattr(head, "lastDataTickNs", 0)))
        nat_ok = _tr_send(head) and bool(getattr(head, "has_pos", getattr(head, "hasPosition", False))) and bool(getattr(head, "has_rot", getattr(head, "hasRotation", False))) and ((nowNs - ldt_h) * 1e-6 if (ldt_h > 0 and nowNs > ldt_h) else 0.0) <= _tr_hard_age(head)
        if nat_ok:
            if hasattr(head, "pos"): hx, hy, hz = float(head.pos[0]), float(head.pos[1]), float(head.pos[2]); qh = head.get_adjusted_rot() if hasattr(head, "get_adjusted_rot") else head.rot; hqx, hqy, hqz, hqw = float(qh[1]), float(qh[2]), float(qh[3]), float(qh[0])
            else: ph = getattr(head, "position", None) or head.getPosition(); qh = head.getRotation(); hx, hy, hz, hqx, hqy, hqz, hqw = float(ph.x), float(ph.y), float(ph.z), float(qh.x), float(qh.y), float(qh.z), float(qh.w)
            qn2 = hqx * hqx + hqy * hqy + hqz * hqz + hqw * hqw; nat_ok = math.isfinite(hx + hy + hz + qn2) and qn2 > 1e-24
            if nat_ok:
                self._ing_f64[ING_HMD_POS : ING_HMD_POS + 3] = (hx, hy, hz)
                self._ing_f64[ING_HMD_Q4 : ING_HMD_Q4 + 4] = (hqx, hqy, hqz, hqw)
        lho = rho = False
        if self._is_push_due(nowNs):
            if not _tr_send(self.cachedLeftHand): self.cachedLeftHand = None
            if not _tr_send(self.cachedRightHand): self.cachedRightHand = None
            if (lh0 is None or rh0 is None) and (self.lastCtrlResolveNs == 0 or (nowNs - self.lastCtrlResolveNs) >= 1_000_000_000): self.lastCtrlResolveNs = nowNs; rl = resolve_controller_tracker(skeleton, True, rh0) if lh0 is None else None; self.cachedLeftHand, self.cachedRightHand = rl, (resolve_controller_tracker(skeleton, False, lh0 if lh0 is not None else rl) if rh0 is None else None)
            lh, rh = (lh0 or self.cachedLeftHand), (rh0 or self.cachedRightHand)
            if lh is not None and lh is rh: rh = None
            lho, rho = self._pack_hand(0, lh, nowNs), self._pack_hand(3, rh, nowNs)
        self.ensureBuffersAllocated()
        if self.state is None: return False
        res = int(_bgref_ingest_core_njit(self.state, int(nowNs), not hsw, has_l, has_r, nat_ok, lho, rho, False))
        self._maybe_wake_worker(int(nowNs), res == 3)
        return res != 0
    def ingestDirect(self, nowNs: int, qImuXyzw9x4: Any, aWorld9x3: Any, pHmd3: Any, qHmdXyzw4: Any, fresh9: Any = None, natOk: bool = True, pLeftHand3: Any = None, lHandOk: bool = False, pRightHand3: Any = None, rHandOk: bool = False, mode6T: bool = False, hasLeftArm: bool = True, hasRightArm: bool = True, pauseFlag: bool = False) -> bool:
        if (not self.enabled) or self.pausedForCalibration or self.pausedForTracking or self.hmdStabilizing or pauseFlag:
            self._ingest_u8[BG_U_AA_NEED_RESET] = 1; return False
        self.ensureBuffersAllocated()
        if self.state is None: return False
        qf = np.ascontiguousarray(qImuXyzw9x4, np.float64).ravel()
        af = np.ascontiguousarray(aWorld9x3, np.float64).ravel()
        ph = np.ascontiguousarray(pHmd3, np.float64).ravel() if pHmd3 is not None else self._zero3
        qh = np.ascontiguousarray(qHmdXyzw4, np.float64).ravel() if qHmdXyzw4 is not None else np.array((0.0, 0.0, 0.0, 1.0))
        if fresh9 is None: self._fresh_u8.fill(1)
        else: self._fresh_u8[:] = np.asarray(fresh9[:9], np.uint8)
        pl = np.ascontiguousarray(pLeftHand3, np.float64).ravel() if (lHandOk and pLeftHand3 is not None) else self._zero3
        pr = np.ascontiguousarray(pRightHand3, np.float64).ravel() if (rHandOk and pRightHand3 is not None) else self._zero3
        res = int(bgref_ingest_njit(self.state, int(nowNs), qf, af, ph, qh, self._fresh_u8, bool(natOk), pl, bool(lHandOk and pLeftHand3 is not None), pr, bool(rHandOk and pRightHand3 is not None), bool(mode6T), bool(hasLeftArm), bool(hasRightArm), bool(pauseFlag), 0, True, False))
        self._maybe_wake_worker(int(nowNs), res == 3)
        return res != 0
    def workerLoop(self) -> None:
        try:
            last_end_seq = 0
            last_epoch = -1
            while not self.workerStopRequested.get():
                if (not self.enabled) or self.pausedForCalibration or self.pausedForTracking or self.hmdStabilizing:
                    self._workerWakeEvent.wait(0.2); self._workerWakeEvent.clear(); continue
                epoch = self.solveEpoch.get()
                if epoch != last_epoch:
                    last_epoch = epoch; last_end_seq = 0
                end_seq = self.writeCommitSeq.get()
                floor_seq = self.validFloorSeq.get()
                now_ns = int(self._ingest_i64[BG_I_LAST_INGEST_NS])
                ref_ns = self._lastSolveStartNs if self._lastSolveStartNs != 0 else self._workerAnchorNs
                if now_ns == 0 or ref_ns == 0 or end_seq <= last_end_seq or (end_seq - floor_seq) < 25:
                    self._workerWakeEvent.wait(0.2); self._workerWakeEvent.clear(); continue
                min_stride_ns = int(self._safe_stride_s() * 1e9)
                elapsed_ns = now_ns - ref_ns
                if elapsed_ns < min_stride_ns:
                    rem_s = min(0.2, (min_stride_ns - elapsed_ns) * 1e-9)
                    self._workerWakeEvent.wait(rem_s); self._workerWakeEvent.clear(); continue
                self.executeWindowSolve(end_seq, self.currentSimTimeSec(), epoch, True, self.nominalLagS, True, worker_start_ns=now_ns)
                if self._lastSolveStartNs == now_ns:
                    last_end_seq = end_seq
        except Exception as exc: _LOG.warning("[BackgroundReferenceEstimator] Worker loop error: %s", exc)
        finally: self.workerRunning.set(False)
    def solveWindowSyncForReplay(self, nowNs: int, publishDelayS: float = DEFAULT_REPLAY_LATENCY_S) -> bool:
        if (not self.enabled) or self.pausedForCalibration or self.pausedForTracking or self.hmdStabilizing or self.state is None: return False
        ds, ws_ns = float(publishDelayS), time.perf_counter_ns()
        n_win = int(bgref_snapshot_for_solve_njit(self.state, int(nowNs), ds, -1, -1))
        if n_win <= 0:
            self._pub_u8[BG_PU_HAS_PENDING] = 0; return False
        ok = bool(bgref_solve_window_yc_njit(self.state, self._yc_rc, self._yc_rad))
        wm = (time.perf_counter_ns() - ws_ns) * 1e-6
        self.lastSolveWallMs = self.lastSolveCpuMs = wm; self.lastDutyCycle = 1.0
        if not ok:
            self._pub_u8[BG_PU_HAS_PENDING] = 0; return False
        return self.advanceReplayPublish(nowNs) if ds <= 0.0 else True
    def advanceReplayPublish(self, nowNs: int) -> bool:
        if self.state is None or self._pub_u8[BG_PU_HAS_PENDING] == 0 or int(nowNs) < int(self._pub_i64[BG_PI_PUBLISH_AT_NS]): return False
        with self.publishLock:
            if not bool(bgref_advance_publish_njit(self.state, int(nowNs))): return False
            dst = self.publishSlots[self.nextPublishSlotIdx]
            self._sync_result_from_pub(dst)
            self.liveResult, self.nextPublishSlotIdx = dst, 1 - self.nextPublishSlotIdx
            return True
    def executeWindowSolve(self, endSeq: int, tNowSec: float, epoch: int, paced: bool, lagS: float, publishDirect: bool, replayPublishAtNs: int = 0, worker_start_ns: int = 0) -> bool:
        if (not self.enabled) or self.pausedForCalibration or self.pausedForTracking or self.hmdStabilizing or self.state is None: return False
        ws_ns = time.perf_counter_ns()
        with self.arenaLock:
            st = self.state
            if st is None or self.arena is None or self.solveEpoch.get() != epoch or (not self.enabled) or self.pausedForCalibration or self.pausedForTracking or self.hmdStabilizing:
                return False
            if worker_start_ns != 0:
                self._lastSolveStartNs = int(worker_start_ns)
            prev_lag = float(self._ingest_f64[BG_F_NOMINAL_LAG_S])
            self._ingest_f64[BG_F_NOMINAL_LAG_S] = float(lagS)
            trig_ns = int(self._ingest_i64[BG_I_LAST_INGEST_NS])
            lat_s = 0.0 if publishDirect else max(0.0, (int(replayPublishAtNs) - trig_ns) * 1e-9)
            n_win = int(bgref_snapshot_for_solve_njit(st, trig_ns, lat_s, -1, -1))
            self._ingest_f64[BG_F_NOMINAL_LAG_S] = prev_lag
            if n_win <= 0: self._pub_u8[BG_PU_HAS_PENDING] = 0; return False
            yc_rc_snap = self._yc_rc.copy()
            yc_rad_snap = self._yc_rad.copy()
        ok = bool(bgref_solve_window_yc_njit(st, yc_rc_snap, yc_rad_snap))
        wm = (time.perf_counter_ns() - ws_ns) * 1e-6
        self.lastSolveWallMs = self.lastSolveCpuMs = wm; self.lastDutyCycle = 1.0
        if not ok:
            self._pub_u8[BG_PU_HAS_PENDING] = 0; return False
        if publishDirect:
            return self.advanceReplayPublish(int(self._pub_i64[BG_PI_PUBLISH_AT_NS]))
        return True
    def _zero_slot(self, r: BackgroundReferenceResult, k: int) -> None: r.lsPub9x9[k * 9 : k * 9 + 9] = r.lsPub9x9[k::9] = 0.0; r.psiBgDeg[k], r.sigmaBgDeg[k], r.obsState[k] = 0.0, 90.0, OBS_UNOBSERVABLE
    def _clr_edge_res(self, r: BackgroundReferenceResult, e: int) -> None: r.uBg[e] = self._ing_f64[ING_U_NOM + e * 6 : ING_U_NOM + e * 6 + 6]; r.gBg[e].fill(0.0); r.rhsBg[e].fill(0.0); r.minEigBg[e] = 0.0; r.hasRhsBg[e] = r.slipCleanBg[e] = False; r.uWinBg[e * 6 : e * 6 + 6] = self._ing_f64[ING_U_NOM + e * 6 : ING_U_NOM + e * 6 + 6]; r.windowStrapClean[e] = False; r.windowStrapCleanMask &= ~(1 << e)
    def _zero_inactive(self, r: BackgroundReferenceResult, m6: bool, hl: bool, hr: bool) -> None:
        for k in range(9):
            if not self.isSlotActiveForTopology(k, m6, hl, hr): self._zero_slot(r, k)
    def _zero_optical(self, r: BackgroundReferenceResult, mask: int) -> None:
        if mask == 0: return
        for k in range(9):
            if (mask & (1 << k)) == 0: continue
            self._zero_slot(r, k)
            if 7 <= k <= 8: ai = k - 7; r.armCtrlActiveMask &= ~(1 << ai); r.armCtrlDeffM[ai], r.armCtrlSigmaDeg[ai] = np.float32(0.0), np.float32(90.0)
            if k < 7: r.mBgDeg[k] = r.mountFisher[k] = 0.0
        for e in range(9):
            if (mask & ((1 << int(EDGE_PARENT[e])) | (1 << int(EDGE_CHILD[e])))) != 0: self._clr_edge_res(r, e)
    zeroInactiveResultSlots, zeroOpticalResultSlots = _zero_inactive, _zero_optical
    getLatestResult, getCurrentRc, getCurrentMountEpoch, getPacer, getSolveEpoch = (lambda s: s.liveResult), (lambda s: int(s._ingest_i64[BG_I_CURRENT_RC])), (lambda s: int(s._ingest_i64[BG_I_CURRENT_MOUNT_EPOCH])), (lambda s: s.pacer), (lambda s: s.solveEpoch)
    isBuffersAllocated, allocatedArenaBytes, totalAllocatedBytes = (lambda s: s.arena is not None), (lambda s: s.arena.exactBytes() if s.arena is not None else 0), (lambda s: s.allocatedArenaBytes() + s.publishSlots[0].approxBytes() + s.publishSlots[1].approxBytes() + s.pendingReplayResult.approxBytes())
    getSimTimeSec = lambda s, nowNs: (int(nowNs) - int(s._ingest_i64[BG_I_FIRST_TICK_NS])) * 1e-9 if (int(s._ingest_i64[BG_I_FIRST_TICK_NS]) != 0 and int(nowNs) >= int(s._ingest_i64[BG_I_FIRST_TICK_NS])) else 0.0
    currentSimTimeSec = lambda s: (int(s._ingest_i64[BG_I_LAST_INGEST_NS]) - int(s._ingest_i64[BG_I_FIRST_TICK_NS])) * 1e-9 if (int(s._ingest_i64[BG_I_FIRST_TICK_NS]) != 0 and int(s._ingest_i64[BG_I_LAST_INGEST_NS]) >= int(s._ingest_i64[BG_I_FIRST_TICK_NS])) else 0.0
    solveOnceForTest = lambda s, paced=False, overrideLagS=None: s.executeWindowSolve(s.writeCommitSeq.get(), s.currentSimTimeSec(), s.solveEpoch.get(), paced, s.nominalLagS if overrideLagS is None else float(overrideLagS), True)
    getLastDiagSummary = lambda s: DiagSummary(int(s._solve_i64[BG_SI_DIAG_SEGS]), int(s._solve_i64[BG_SI_DIAG_YCH]), int(s._solve_i64[BG_SI_DIAG_ARM_MASK]), int(s._solve_i64[BG_SI_DIAG_SLIPS]), int(s._solve_i64[BG_SI_DIAG_BUMPS]), int(s._solve_i64[BG_SI_DIAG_EXIT_FR]), bool(s._solve_u8[BG_SU_DIAG_ABORT_OW]), bool(s._solve_u8[BG_SU_DIAG_ABORT_EP]))
    getRingWriteCommitSeqForTest, getCausalStandHmdYForTest, readAaYForTest = (lambda s: int(s.writeCommitSeq.get())), (lambda s: float(s._solve_f64[BG_SF_CAUSAL_STAND_Y])), (lambda s, ch: float(s.arena.aaY[ch]) if s.arena is not None else float("nan"))
    buildArmWrappedGaussianKernel = lambda s, shiftRad, sigmaRad, pSlip, slipSigmaRad, outBuf, outOff: _arm_build_wg(float(shiftRad), float(sigmaRad), float(pSlip), float(slipSigmaRad), outBuf, int(outOff))
    runArmCircularHmm1d = lambda s, a, side, armSlot, nBins, isFirstResetAnchor, canUseExitPrior, snapPriorTSec, tNextStartSess, useWarmStart, epoch, paced, startSeq: (_arm_circular_hmm_1d_njit(a.gridObs, a.gridLocW, a.chainDhw, a.chainLDiff, a.segTSess0, a.segRc, a.armCandValid, a.armCandRc, a.armCandTSec, side, armSlot, nBins, isFirstResetAnchor, canUseExitPrior, snapPriorTSec, tNextStartSess, useWarmStart) or True)
    forceRingSeqForTest = lambda s, writeStart, writeCommit, validFloor: (s.validFloorSeq.set(validFloor), s.writeStartSeq.set(writeStart), s.writeCommitSeq.set(writeCommit)) and None
    def getSnapshot(self) -> BackgroundReferenceSnapshot:
        r, rf = self.liveResult, max(0, min(MAX_WIN, self.writeCommitSeq.get() - self.validFloorSeq.get()))
        os_, ge, mo = (sum(1 for k in range(9) if self.isSlotActiveForTopology(k, r.topologyMode6T, r.hasLeftArm, r.hasRightArm) and int(r.obsState[k]) > 0), sum(1 for e in range(9) if self.isEdgeActiveForTopology(e, r.topologyMode6T, r.hasLeftArm, r.hasRightArm) and bool(r.slipCleanBg[e]) and float(r.minEigBg[e]) >= GREEN_MIN_EIG_BG), sum(1 for k in range(7) if not (r.topologyMode6T and k == 1) and float(r.mountFisher[k]) > 0.0)) if r.valid else (0, 0, 0)
        return BackgroundReferenceSnapshot(self.enabled, bool(self.workerRunning.get()), self.arena is not None, self.totalAllocatedBytes(), r.valid, int(r.solveSeq), self.solvesCompleted, self.solvesSkippedIdle, self.solvesAborted, self.lastSolveCpuMs, self.lastSolveWallMs, self.lastDutyCycle, rf, rf * 0.02, self.lastPubLagSec, self.currentRc, self.currentMountEpoch, os_, ge, mo)
    def getLastExitedTSecForTest(self) -> float:
        with self.arenaLock: return float(self._solve_f64[BG_SF_LAST_EXITED_T_SEC])
    def getLastSolveStartNsForTest(self) -> int:
        return int(self._lastSolveStartNs)
    def readRingAccForTest(self, seq: int, slot: int, out3: Any) -> bool:
        if (a := self.arena) is None or seq < self.validFloorSeq.get() or seq >= self.writeCommitSeq.get() or not (0 <= slot < 9): return False
        o = (seq & RING_MASK) * 27 + slot * 3; out3[:3] = a.ringImuAcc[o : o + 3]; return True
    def _prep_ring_test(self, n: int) -> Optional[_Arena]: self.ensureBuffersAllocated(); a = self.arena; (self.validFloorSeq.set(0), self.writeStartSeq.set(n), self.writeCommitSeq.set(n)) if a is not None else None; return a
    def runZpSvf4AndD2ForTest(self, tSec: Any, x: Any, fcHz: float = SVF4_FC_HZ, gapResetS: float = GAP_RESET_S, outY: Any = None, outD2: Any = None) -> bool:
        n = len(tSec)
        if n <= 0 or n > MAX_WIN or len(x) < n or outY is None or outD2 is None or len(outY) < n or len(outD2) < n or (a := self._prep_ring_test(n)) is None: return False
        a.ringTSec[:n], a.filtFwd[:n] = tSec[:n], x[:n]; _zp_svf4_1ch(a.ringTSec, 0, n, float(_est_dt_med_njit(a.ringTSec, 0, n, a.sortBuf)), float(fcHz), float(gapResetS), a.filtFwd, a.filtTExt, a.filtXExt); _central_d2_1ch(a.ringTSec, 0, n, float(gapResetS), a.filtFwd, a.filtXExt); outY[:n], outD2[:n] = a.filtFwd[:n], a.filtXExt[:n]; return True
    def runStreamTrackerToCacheForTest(self, tSec: Any, accFlat3: Any, q3Flat: Any, slot: int, outCache12: Any) -> int:
        n, nc = len(tSec), (len(tSec) + 1) >> 1
        if n <= 0 or n > MAX_WIN or not (0 <= slot < 9) or len(accFlat3) < n * 3 or len(q3Flat) < n * 3 or len(outCache12) < nc * 12 or (a := self._prep_ring_test(n)) is None: return -1
        a.ringTSec[:n] = tSec[:n]; a.ringImuAcc[: n * 27].reshape(n, 27)[:, slot * 3 : slot * 3 + 3] = np.asarray(accFlat3[: n * 3], np.float32).reshape(n, 3); a.ringImuQ3[: n * 27].reshape(n, 27)[:, slot * 3 : slot * 3 + 3] = np.asarray(q3Flat[: n * 3], np.float32).reshape(n, 3)
        _stream_svf4_cache_njit(False, a.ringTSec, a.ringImuAcc, a.ringImuQ3, a.ringHmdPos, a.ringHmdQ3, 0, n, float(_est_dt_med_njit(a.ringTSec, 0, n, a.sortBuf)), slot, 0.0, 0.0, a.filtTExt, a.filtFwd, a.filtXExt, a.trkBufA); outCache12[: nc * 12] = a.trkBufA[: nc * 12]; return nc
    def copyYawPriorForTest(self, outMu9: Any, outL81: Any) -> bool:
        with self.arenaLock:
            if self._solve_u8[BG_SU_YAW_PRIOR_VALID] == 0: return False
            outMu9[:9], outL81[:81] = self._priors_f64[PR_YAW_MU : PR_YAW_MU + 9], self._priors_f64[PR_YAW_L : PR_YAW_L + 81]; return True
    def copyStrapPriorForTest(self, edgeIdx: int, outG36: Any, outRhs6: Any) -> bool:
        with self.arenaLock:
            if (a := self.arena) is None or self._solve_u8[BG_SU_STRAP_PRIOR_HAS_DATA] == 0 or not (0 <= edgeIdx < 9): return False
            outG36[:36], outRhs6[:6] = a.gPrior[edgeIdx * 36 : edgeIdx * 36 + 36], a.rhsPrior[edgeIdx * 6 : edgeIdx * 6 + 6]; return True
    def copyMountPriorForTest(self, outC7: Any, outS7: Any, outF7: Any) -> None:
        with self.arenaLock: outC7[:7], outS7[:7], outF7[:7] = self._priors_f64[PR_MNT_C : PR_MNT_C + 7], self._priors_f64[PR_MNT_S : PR_MNT_S + 7], self._priors_f64[PR_MNT_F : PR_MNT_F + 7]
    def _copy_cal_slot(self, sl: int, outYaw9: Any, outLocked9: Any) -> bool:
        if not (0 <= sl < CAL_PRIOR_HIST_CAP) or int(self._priors_i32[sl]) < 0: outYaw9[:9] = 0.0; outLocked9[:9] = False; return False
        outYaw9[:9], outLocked9[:9] = self._priors_f64[PR_CAL_YAW + sl * 9 : PR_CAL_YAW + sl * 9 + 9], self._priors_bool[sl * 9 : sl * 9 + 9]; return True
    def copyCalEdgePriorForTest(self, outYaw9: Any, outLocked9: Any) -> int:
        with self.arenaLock:
            ls = int(self._solve_i64[BG_SI_CAL_PRIOR_LAST])
            return int(self._priors_i32[ls]) if self._copy_cal_slot(ls, outYaw9, outLocked9) else -1
    def copyCalEdgePriorForRcForTest(self, targetRc: int, outYaw9: Any, outLocked9: Any) -> bool:
        with self.arenaLock: return self._copy_cal_slot(self.findCalPriorSlot(self._priors_i32, int(targetRc)), outYaw9, outLocked9)
    copyUNomForTest = lambda self, edgeIdx, out6: out6.__setitem__(slice(None, 6), self._ing_f64[ING_U_NOM + edgeIdx * 6 : ING_U_NOM + edgeIdx * 6 + 6]) if (0 <= edgeIdx < 9 and len(out6) >= 6) else None

__all__ = [
    "CooperativePacer", "ResetType", "BackgroundReferenceResult", "BackgroundReferenceSnapshot", "DiagSummary",
    "BackgroundReferenceEstimator", "run_arm_circular_hmm_1d_batch",
    "BgRefState", "make_bgref_state",
    "bgref_set_bone_offsets_njit", "bgref_ingest_njit", "bgref_ingest_wxyz_njit",
    "bgref_snapshot_for_solve_njit", "bgref_solve_window_njit", "bgref_solve_window_yc_njit", "bgref_advance_publish_njit",
    "bgref_invalidate_pending_njit", "bgref_invalidate_live_njit", "bgref_reset_njit",
    "bgref_on_recenter_shift_njit",
    "bgref_set_hmd_stabilizing_njit",
    "bgref_set_paused_tracking_njit", "bgref_on_unpause_tracking_njit", "bgref_get_sim_time_sec_njit",
    "bgref_set_frozen_online_strap_njit", "bgref_request_strap_prior_reanchor_njit",
    "get_bg_ingest_cfunc_addr",
]


# ---------------------------------------------------------------------------
# Lazy @cfunc(cache=True) C-ABI seam for BgRef 200 Hz ingest/reset hooks
# ---------------------------------------------------------------------------

import threading as _seam_threading
from numba import carray as _seam_carray
from shark_py.shark.seam_abi import (
    BG_OP_INGEST_WXYZ as _BG_OP_INGEST_WXYZ,
    BG_OP_ON_RECENTER as _BG_OP_ON_RECENTER,
    BG_OP_REQ_REANCHOR as _BG_OP_REQ_REANCHOR,
    BG_OP_SET_STAB_PAUSE as _BG_OP_SET_STAB_PAUSE,
    BG_OP_SIM_T as _BG_OP_SIM_T,
    BG_PTR_TRK_POS as _BG_P_TRK_POS,
    BG_PTR_TRK_ROT as _BG_P_TRK_ROT,
    SEAM_MIN_TRK_SLOTS as _BG_MIN_TRK,
    SEAM_SL_HEAD as _BG_SL_HEAD,
    SEAM_SL_LH as _BG_SL_LH,
    SEAM_SL_RH as _BG_SL_RH,
    SIG_SEAM as _BG_SIG_SEAM,
    int_to_voidptr as _seam_i2p,
)


def _bg_ingest_cfunc_entry(ptrs, iargs, fargs):
    bg = BgRefState(
        _seam_carray(_seam_i2p(ptrs[0]), (16384,), np.float64),
        _seam_carray(_seam_i2p(ptrs[1]), (442368,), np.float32),
        _seam_carray(_seam_i2p(ptrs[2]), (442368,), np.float32),
        _seam_carray(_seam_i2p(ptrs[3]), (49152,), np.float32),
        _seam_carray(_seam_i2p(ptrs[4]), (49152,), np.float32),
        _seam_carray(_seam_i2p(ptrs[5]), (98304,), np.float32),
        _seam_carray(_seam_i2p(ptrs[6]), (16384,), np.int32),
        _seam_carray(_seam_i2p(ptrs[7]), (16384,), np.int32),
        _seam_carray(_seam_i2p(ptrs[8]), (3, 70), np.float64),
        _seam_carray(_seam_i2p(ptrs[9]), (40,), np.float64),
        _seam_carray(_seam_i2p(ptrs[10]), (5,), np.float64),
        _seam_carray(_seam_i2p(ptrs[11]), (3, 32), np.int32),
        _seam_carray(_seam_i2p(ptrs[12]), (32,), np.float64),
        _seam_carray(_seam_i2p(ptrs[13]), (2, 288), np.float64),
        _seam_carray(_seam_i2p(ptrs[14]), (400,), np.float64),
        _seam_carray(_seam_i2p(ptrs[15]), (24,), np.int64),
        _seam_carray(_seam_i2p(ptrs[16]), (4,), np.float64),
        _seam_carray(_seam_i2p(ptrs[17]), (40,), np.uint8),
        _seam_carray(_seam_i2p(ptrs[18]), (9,), np.uint8),
        _seam_carray(_seam_i2p(ptrs[19]), (9, 4), np.float64),
        _seam_carray(_seam_i2p(ptrs[20]), (9, 3), np.float64),
        _seam_carray(_seam_i2p(ptrs[21]), (16384,), np.float64),
        _seam_carray(_seam_i2p(ptrs[22]), (442368,), np.float32),
        _seam_carray(_seam_i2p(ptrs[23]), (442368,), np.float32),
        _seam_carray(_seam_i2p(ptrs[24]), (49152,), np.float32),
        _seam_carray(_seam_i2p(ptrs[25]), (49152,), np.float32),
        _seam_carray(_seam_i2p(ptrs[26]), (98304,), np.float32),
        _seam_carray(_seam_i2p(ptrs[27]), (16384,), np.int32),
        _seam_carray(_seam_i2p(ptrs[28]), (16384,), np.int32),
        _seam_carray(_seam_i2p(ptrs[29]), (3, 32), np.int32),
        _seam_carray(_seam_i2p(ptrs[30]), (32,), np.float64),
        _seam_carray(_seam_i2p(ptrs[31]), (2, 288), np.float64),
        _seam_carray(_seam_i2p(ptrs[32]), (15000,), np.uint8),
        _seam_carray(_seam_i2p(ptrs[33]), (105000,), np.int16),
        _seam_carray(_seam_i2p(ptrs[34]), (3, 15256), np.float64),
        _seam_carray(_seam_i2p(ptrs[35]), (90000,), np.float32),
        _seam_carray(_seam_i2p(ptrs[36]), (90000,), np.float32),
        _seam_carray(_seam_i2p(ptrs[37]), (22500,), np.float32),
        _seam_carray(_seam_i2p(ptrs[38]), (610,), np.float64),
        _seam_carray(_seam_i2p(ptrs[39]), (18300,), np.float64),
        _seam_carray(_seam_i2p(ptrs[40]), (6100,), np.float64),
        _seam_carray(_seam_i2p(ptrs[41]), (27450,), np.float64),
        _seam_carray(_seam_i2p(ptrs[42]), (21960,), np.float64),
        _seam_carray(_seam_i2p(ptrs[43]), (35380,), np.float32),
        _seam_carray(_seam_i2p(ptrs[44]), (12200,), np.uint8),
        _seam_carray(_seam_i2p(ptrs[45]), (7, 8), np.int32),
        _seam_carray(_seam_i2p(ptrs[46]), (2, 8), np.bool_),
        _seam_carray(_seam_i2p(ptrs[47]), (3, 8), np.float64),
        _seam_carray(_seam_i2p(ptrs[48]), (2044,), np.float64),
        _seam_carray(_seam_i2p(ptrs[49]), (4, 378), np.float64),
        _seam_carray(_seam_i2p(ptrs[50]), (1465,), np.float64),
        _seam_carray(_seam_i2p(ptrs[51]), (16,), np.int32),
        _seam_carray(_seam_i2p(ptrs[52]), (116,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[53]), (4,), np.float32),
        _seam_carray(_seam_i2p(ptrs[54]), (347,), np.float64),
        _seam_carray(_seam_i2p(ptrs[55]), (8,), np.int32),
        _seam_carray(_seam_i2p(ptrs[56]), (72,), np.bool_),
        _seam_carray(_seam_i2p(ptrs[57]), (36,), np.int64),
        _seam_carray(_seam_i2p(ptrs[58]), (16,), np.float64),
        _seam_carray(_seam_i2p(ptrs[59]), (16,), np.uint8),
        _seam_carray(_seam_i2p(ptrs[60]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[61]), (9,), np.int32),
        _seam_carray(_seam_i2p(ptrs[62]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[63]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[64]), (81,), np.float64),
        _seam_carray(_seam_i2p(ptrs[65]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[66]), (9, 36), np.float64),
        _seam_carray(_seam_i2p(ptrs[67]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[68]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[69]), (3, 9), np.bool_),
        _seam_carray(_seam_i2p(ptrs[70]), (2, 7), np.float64),
        _seam_carray(_seam_i2p(ptrs[71]), (2, 2), np.float32),
        _seam_carray(_seam_i2p(ptrs[72]), (9,), np.int64),
        _seam_carray(_seam_i2p(ptrs[73]), (4,), np.float64),
        _seam_carray(_seam_i2p(ptrs[74]), (8,), np.uint8),
        _seam_carray(_seam_i2p(ptrs[75]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[76]), (9,), np.int32),
        _seam_carray(_seam_i2p(ptrs[77]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[78]), (9,), np.float64),
        _seam_carray(_seam_i2p(ptrs[79]), (81,), np.float64),
        _seam_carray(_seam_i2p(ptrs[80]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[81]), (9, 36), np.float64),
        _seam_carray(_seam_i2p(ptrs[82]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[83]), (9, 6), np.float64),
        _seam_carray(_seam_i2p(ptrs[84]), (3, 9), np.bool_),
        _seam_carray(_seam_i2p(ptrs[85]), (2, 7), np.float64),
        _seam_carray(_seam_i2p(ptrs[86]), (2, 2), np.float32),
        _seam_carray(_seam_i2p(ptrs[87]), (8,), np.int64),
        _seam_carray(_seam_i2p(ptrs[88]), (4,), np.float64),
        _seam_carray(_seam_i2p(ptrs[89]), (8,), np.uint8),
    )
    op = iargs[0]
    if op == _BG_OP_INGEST_WXYZ:
        bm = iargs[3]
        trk_pos = _seam_carray(_seam_i2p(ptrs[_BG_P_TRK_POS]), (_BG_MIN_TRK, 3), np.float64)
        trk_rot = _seam_carray(_seam_i2p(ptrs[_BG_P_TRK_ROT]), (_BG_MIN_TRK, 4), np.float64)
        bgref_ingest_wxyz_njit(
            bg, iargs[1], bg.input_quats, bg.input_acc,
            trk_pos[_BG_SL_HEAD], trk_rot[_BG_SL_HEAD], bg.input_fresh, (bm & 1) != 0,
            trk_pos[_BG_SL_LH], (bm & 2) != 0, trk_pos[_BG_SL_RH], (bm & 4) != 0,
            (bm & 8) != 0, (bm & 16) != 0, (bm & 32) != 0, (bm & 64) != 0,
            iargs[2], (bm & 128) != 0, (bm & 256) != 0,
        )
        return 0
    if op == _BG_OP_ON_RECENTER:
        bgref_on_recenter_shift_njit(bg)
        return 0
    if op == _BG_OP_REQ_REANCHOR:
        bgref_request_strap_prior_reanchor_njit(bg, iargs[1])
        return 0
    if op == _BG_OP_SET_STAB_PAUSE:
        bgref_set_hmd_stabilizing_njit(bg, iargs[1] != 0)
        bgref_set_paused_tracking_njit(bg, iargs[2] != 0)
        return 0
    if op == _BG_OP_SIM_T:
        fargs[0] = bgref_get_sim_time_sec_njit(bg, iargs[1])
        return 0
    return -1


_BG_INGEST_CFUNC = None
_BG_INGEST_CFUNC_LOCK = _seam_threading.Lock()


def get_bg_ingest_cfunc_addr() -> int:
    """Lazily compile/load the BgRef 200 Hz ingest/reset @cfunc seam."""
    global _BG_INGEST_CFUNC
    from numba.core import config as _nb_config
    if _nb_config.DISABLE_JIT:
        return 0
    cf = _BG_INGEST_CFUNC
    if cf is None:
        with _BG_INGEST_CFUNC_LOCK:
            cf = _BG_INGEST_CFUNC
            if cf is None:
                from numba import cfunc as _nb_cfunc
                cf = _nb_cfunc(_BG_SIG_SEAM, nopython=True, cache=True)(_bg_ingest_cfunc_entry)
                _BG_INGEST_CFUNC = cf
    return int(cf.address)
