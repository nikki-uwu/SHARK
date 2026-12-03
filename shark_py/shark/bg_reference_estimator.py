"""Background Reference Estimator (1-to-1 port of ``BackgroundReferenceEstimator.kt``).

Assembled from verified Track C1 slices covering:
- Cooperative pacing (``CooperativePacer``) and companion static math / publication APIs
- Types, lazy fixed-size ``_Arena`` (<= 6.50 MiB), and lifecycle state machine
- 50 Hz lock-free ingest, anti-aliasing filter, and zero-phase SVF4 cache builder
- Strap-slip and spatial graph 9-IMU yaw smoother
- Arm circular FB-HMM (CPU FP64 default, strictly lazy optional CUDA batch helper)
- Mounting calibration pass
- Windowed background solve pipeline
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, Sequence, TYPE_CHECKING

import numpy as np
from scipy import linalg as sp_linalg
from scipy.linalg.lapack import dpotrf as _lapack_dpotrf
from scipy.linalg.lapack import dpotrs as _lapack_dpotrs
from scipy.linalg.lapack import dtbtrs as _lapack_dtbtrs
from scipy.linalg.lapack import dtrtrs as _lapack_dtrtrs
from scipy.special import logsumexp

_EYE9_F: np.ndarray = np.eye(9, dtype=np.float64, order="F")
_EYE9_F.setflags(write=False)

from shark_py.shark.ik_capture_buffer import resolveControllerTracker
from shark_py.shark.ik_math import (
    IkMath,
    isFiniteNonZeroQuat,
    isFiniteVec3,
    quatAngleDeg,
    quatToMat3,
)
from shark_py.slimevr.human_skeleton import SkeletonConfigOffsets

if TYPE_CHECKING:
    from shark_py.slimevr.human_skeleton import HumanSkeleton
    from shark_py.slimevr.tracker import Tracker



# ===========================================================================
# Section from s0_pacer_companion_pub.py
# ===========================================================================


def _ro_f64(values: Any) -> np.ndarray:
    arr = np.array(values, dtype=np.float64)
    arr.flags.writeable = False
    return arr

def _ro_i32(values: Any) -> np.ndarray:
    arr = np.array(values, dtype=np.int32)
    arr.flags.writeable = False
    return arr

def _get_atomic_int(obj: Any) -> int:
    if hasattr(obj, "get"):
        return int(obj.get())
    return int(obj)

def _set_atomic_int(owner: Any, attr: str, value: int) -> None:
    cur = getattr(owner, attr)
    if hasattr(cur, "set"):
        cur.set(int(value))
    else:
        setattr(owner, attr, int(value))

def _get_atomic_bool(obj: Any) -> bool:
    if hasattr(obj, "get"):
        return bool(obj.get())
    return bool(obj)

def _fill_buf(buf: Any, value: Any, count: Optional[int] = None) -> None:
    if isinstance(buf, np.ndarray):
        if count is None:
            buf.fill(value)
        else:
            buf[:count] = value
        return
    n = len(buf) if count is None else int(count)
    for i in range(n):
        buf[i] = value

def _copy_slice(src: Any, s_off: int, dst: Any, d_off: int, count: int) -> None:
    if isinstance(src, np.ndarray) and isinstance(dst, np.ndarray):
        dst[d_off : d_off + count] = src[s_off : s_off + count]
        return
    for i in range(count):
        dst[d_off + i] = src[s_off + i]

def _build_arm_hmm_tables() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Build exact FP64 ARM-HMM lookup tables matching Kotlin companion init."""
    k_cnt = 180
    deg_to_rad = math.pi / 180.0
    dphi = 2.0 * math.pi / k_cnt
    sig_rst = 35.0 * deg_to_rad
    phi_arr = np.empty(k_cnt, dtype=np.float64)
    cos_arr = np.empty(k_cnt, dtype=np.float64)
    sin_arr = np.empty(k_cnt, dtype=np.float64)
    lp_rst = np.empty(k_cnt, dtype=np.float64)
    max_lp_rst = -1e30
    for k in range(k_cnt):
        phi = -math.pi + k * dphi
        phi_arr[k] = phi
        cos_arr[k] = math.cos(phi)
        sin_arr[k] = math.sin(phi)
        lp = -0.5 * (phi / sig_rst) * (phi / sig_rst)
        lp_rst[k] = lp
        if lp > max_lp_rst:
            max_lp_rst = lp
    sum_rst = 0.0
    for k in range(k_cnt):
        sum_rst += math.exp(float(lp_rst[k]) - max_lp_rst)
    lse_rst = max_lp_rst + math.log(max(sum_rst, 1e-300))
    for k in range(k_cnt):
        lp_rst[k] = float(lp_rst[k]) - lse_rst

    sig_step = max(0.30 * deg_to_rad * math.sqrt(8.0), 0.25 * dphi)
    inv2s2 = 0.5 / (sig_step * sig_step)
    k7_step = np.empty(7, dtype=np.float64)
    sum_k = 0.0
    for d in range(-3, 4):
        x = d * dphi
        w = math.exp(-(x * x) * inv2s2)
        k7_step[d + 3] = w
        sum_k += w
    inv_k = 1.0 / max(sum_k, 1e-300)
    for i in range(7):
        k7_step[i] = float(k7_step[i]) * inv_k

    for arr in (phi_arr, cos_arr, sin_arr, lp_rst, k7_step):
        arr.flags.writeable = False
    return phi_arr, cos_arr, sin_arr, lp_rst, k7_step

_ARM_HMM_PHI, _ARM_HMM_COS, _ARM_HMM_SIN, _ARM_HMM_LP_RST, _ARM_HMM_K7_STEP = (
    _build_arm_hmm_tables()
)

_SYM9_TRI_R, _SYM9_TRI_C = np.triu_indices(9)

_SYM9_TRI_R.flags.writeable = False

_SYM9_TRI_C.flags.writeable = False

class CooperativePacer:
    """Cooperative micro-slicing pacer mirroring ``CooperativePacer.kt``.

    Supports deterministic no-op operation when ``parkNs <= 0`` or ``not enabled``
    (never sleeps), plus exact zero-catch-up slice pacing, epoch/abort checks,
    injectable clock/park hooks, and pass telemetry.
    """

    DEFAULT_BUDGET_NS: int = 350_000  # 0.35 ms active compute quantum
    DEFAULT_PARK_NS: int = 12_000_000  # 12 ms cooperative OS park
    DEFAULT_CHECK_STRIDE: int = 64

    __slots__ = (
        "enabled",
        "budgetNs",
        "parkNs",
        "checkStride",
        "_hooks",
        "_expectedEpoch",
        "_sliceStartNs",
        "_checkCounter",
        "_passActive",
        "_abortRequested",
        "slices",
        "totalWorkNs",
        "maxSliceNs",
        "totalParkNs",
        "yieldCount",
    )

    def __init__(
        self,
        budgetNs: int = DEFAULT_BUDGET_NS,
        parkNs: int = DEFAULT_PARK_NS,
        checkStride: int = DEFAULT_CHECK_STRIDE,
        hooks: Any = None,
        *,
        enabled: bool = True,
    ) -> None:
        budget_i = int(budgetNs)
        park_i = int(parkNs)
        stride_i = int(checkStride)
        if budget_i < 0:
            raise ValueError(f"budgetNs must be non-negative, got {budget_i}")
        if stride_i <= 0:
            raise ValueError(f"checkStride must be positive, got {stride_i}")

        self.enabled: bool = bool(enabled)
        self.budgetNs: int = budget_i
        self.parkNs: int = park_i
        self.checkStride: int = stride_i
        self._hooks: Any = hooks

        self._expectedEpoch: int = 0
        self._sliceStartNs: int = 0
        self._checkCounter: int = 0
        self._passActive: bool = False
        self._abortRequested: bool = False

        self.slices: int = 0
        self.totalWorkNs: int = 0
        self.maxSliceNs: int = 0
        self.totalParkNs: int = 0
        self.yieldCount: int = 0

    def _nano_time(self) -> int:
        if self._hooks is not None:
            return int(self._hooks.nanoTime())
        return time.perf_counter_ns()

    def _park_nanos(self, nanos: int) -> None:
        if not self.enabled or self.parkNs <= 0 or nanos <= 0:
            return
        if self._hooks is not None:
            self._hooks.parkNanos(int(nanos))
            return
        time.sleep(float(nanos) * 1e-9)

    @staticmethod
    def _read_epoch(epoch_arg: Any, default_epoch: int) -> int:
        if epoch_arg is None:
            return default_epoch
        if hasattr(epoch_arg, "get"):
            return int(epoch_arg.get())
        return int(epoch_arg)

    def reset(self) -> None:
        """Reset all pacing state, abort flag, and telemetry counters."""
        self._expectedEpoch = 0
        self._sliceStartNs = 0
        self._checkCounter = 0
        self._passActive = False
        self._abortRequested = False
        self.slices = 0
        self.totalWorkNs = 0
        self.maxSliceNs = 0
        self.totalParkNs = 0
        self.yieldCount = 0

    def requestAbort(self) -> None:
        """Request cooperative abort for active or subsequent checks."""
        self._abortRequested = True

    def clearAbort(self) -> None:
        """Clear a previously requested cooperative abort flag."""
        self._abortRequested = False

    def beginPass(self, epoch: int = 0) -> None:
        """Start a new paced pass bound to ``epoch`` and reset telemetry."""
        self._expectedEpoch = int(epoch)
        self._checkCounter = 0
        self.slices = 0
        self.totalWorkNs = 0
        self.maxSliceNs = 0
        self.totalParkNs = 0
        self.yieldCount = 0
        self._sliceStartNs = self._nano_time()
        self._passActive = True

    def beginSlice(self, epoch: Optional[int] = None) -> None:
        """Anchor a fresh active slice timestamp without clearing pass totals."""
        if epoch is not None:
            self._expectedEpoch = int(epoch)
        self._checkCounter = 0
        self._sliceStartNs = self._nano_time()
        self._passActive = True

    def shouldAbort(self, arg1: Any = None, arg2: Any = None) -> bool:
        """Check abort flag and optional epoch match.

        Supports all Kotlin overloads plus zero-arg check:
        - ``shouldAbort()``
        - ``shouldAbort(currentEpochOrAtomic)``
        - ``shouldAbort(expectedEpoch, currentEpoch)``
        """
        if self._abortRequested:
            return True
        if arg1 is None and arg2 is None:
            return False
        if arg2 is not None:
            exp_e = self._read_epoch(arg1, self._expectedEpoch)
            cur_e = self._read_epoch(arg2, self._expectedEpoch)
            return cur_e != exp_e
        cur_e = self._read_epoch(arg1, self._expectedEpoch)
        return cur_e != self._expectedEpoch

    def maybeYield(self, currentEpoch: Any = None) -> bool:
        """Strided cooperative pacing checkpoint for tight compute loops."""
        if self.shouldAbort(currentEpoch):
            return True
        if not self.enabled or self.parkNs <= 0 or self.budgetNs <= 0:
            return False
        if not self._passActive:
            self._sliceStartNs = self._nano_time()
            self._passActive = True
            self._checkCounter = 0
            return False
        next_count = self._checkCounter + 1
        if next_count < self.checkStride:
            self._checkCounter = next_count
            return False
        self._checkCounter = 0
        now_ns = self._nano_time()
        elapsed_ns = now_ns - self._sliceStartNs
        if elapsed_ns < self.budgetNs:
            return False
        return self._park_and_reset_slice(now_ns, elapsed_ns, currentEpoch)

    def maybeYieldNow(self, currentEpoch: Any = None) -> bool:
        """Direct-clock cooperative pacing checkpoint without stride delay."""
        if self.shouldAbort(currentEpoch):
            return True
        if not self.enabled or self.parkNs <= 0 or self.budgetNs <= 0:
            return False
        if not self._passActive:
            self._sliceStartNs = self._nano_time()
            self._passActive = True
            self._checkCounter = 0
            return False
        self._checkCounter = 0
        now_ns = self._nano_time()
        elapsed_ns = now_ns - self._sliceStartNs
        if elapsed_ns < self.budgetNs:
            return False
        return self._park_and_reset_slice(now_ns, elapsed_ns, currentEpoch)

    def yieldNow(self, currentEpoch: Any = None) -> bool:
        """Force an immediate cooperative park boundary if enabled."""
        if self.shouldAbort(currentEpoch):
            return True
        if not self.enabled or self.parkNs <= 0:
            return False
        now_ns = self._nano_time()
        elapsed_ns = (now_ns - self._sliceStartNs) if self._passActive else 0
        self._checkCounter = 0
        return self._park_and_reset_slice(now_ns, elapsed_ns, currentEpoch)

    def endPass(self) -> None:
        """Close the final active slice and update pass telemetry."""
        if not self._passActive:
            return
        now_ns = self._nano_time()
        raw_elapsed_ns = now_ns - self._sliceStartNs
        work_ns = raw_elapsed_ns if raw_elapsed_ns > 0 else 0
        self.slices += 1
        self.totalWorkNs += work_ns
        if work_ns > self.maxSliceNs:
            self.maxSliceNs = work_ns
        self._passActive = False
        self._checkCounter = 0

    def dutyCycle(self) -> float:
        """Active compute duty cycle ``totalWorkNs / (totalWorkNs + totalParkNs)``."""
        total = self.totalWorkNs + self.totalParkNs
        return (float(self.totalWorkNs) / float(total)) if total > 0 else 0.0

    # Telemetry getters
    def getSlices(self) -> int:
        return self.slices

    def getTotalWorkNs(self) -> int:
        return self.totalWorkNs

    def getMaxSliceNs(self) -> int:
        return self.maxSliceNs

    def getTotalParkNs(self) -> int:
        return self.totalParkNs

    def getYieldCount(self) -> int:
        return self.yieldCount

    def getDutyCycle(self) -> float:
        return self.dutyCycle()

    def isAbortRequested(self) -> bool:
        return self._abortRequested

    def isPassActive(self) -> bool:
        return self._passActive

    def _park_and_reset_slice(
        self,
        before_park_ns: int,
        raw_elapsed_ns: int,
        epoch_arg: Any,
    ) -> bool:
        self._record_slice(raw_elapsed_ns)
        if self.shouldAbort(epoch_arg):
            self._passActive = False
            return True
        self._park_nanos(self.parkNs)
        after_park_ns = self._nano_time()
        self._record_park(after_park_ns - before_park_ns)
        # Hard zero-catch-up rule: anchor next slice fresh at post-park time.
        self._sliceStartNs = after_park_ns
        self._checkCounter = 0
        if self.shouldAbort(epoch_arg):
            self._passActive = False
            return True
        self._passActive = True
        return False

    def _record_slice(self, raw_elapsed_ns: int) -> None:
        work_ns = raw_elapsed_ns if raw_elapsed_ns > 0 else 0
        self.slices += 1
        self.totalWorkNs += work_ns
        if work_ns > self.maxSliceNs:
            self.maxSliceNs = work_ns

    def _record_park(self, raw_parked_ns: int) -> None:
        parked_ns = raw_parked_ns if raw_parked_ns > 0 else 0
        self.totalParkNs += parked_ns
        self.yieldCount += 1

class _CompanionAndPubMixin:
    """Mixin holding BackgroundReferenceEstimator companion constants, static math
    helpers (L9587-10134), and publication/S^1/query/test methods (L8790-9586).
    """

    # -------------------------------------------------------------------------
    # Companion object constants & static precomputed tables (L9587-9858)
    # -------------------------------------------------------------------------

    NUM_IMUS: int = 9
    NUM_EDGES_TOTAL: int = 9
    MOUNT_SLOTS: int = 7
    EDGE_HIP_CHEST_DIRECT: int = 8
    CAL_PRIOR_HIST_CAP: int = 8

    OBS_UNOBSERVABLE: int = 0
    OBS_BRIDGED: int = 1
    OBS_OBSERVED: int = 2

    MAX_ARENA_BYTES: int = 6_815_744  # 6.50 MiB hard ceiling
    RING_CAP: int = 16_384
    RING_MASK: int = RING_CAP - 1
    GUARD_SLOTS: int = 64
    MAX_WIN: int = 15_000
    MAX_CACHE: int = 7_500
    MAX_GRID: int = 610
    MAX_PAD: int = 128
    MAX_SEGS: int = 8
    RESET_RING_CAP: int = 32
    HUBER_CAP: int = 256
    SORT_BUF_CAP: int = 256
    ARM_HMM_K: int = 180
    ARM_HMM_MAX_BINS: int = 46
    AA_CHANNELS: int = 70

    DEG_TO_RAD: float = math.pi / 180.0
    RAD_TO_DEG: float = 180.0 / math.pi
    Z_BUTTER: float = 0.7071067811865476
    INV_I16: float = 1.0 / 32767.0
    SQRT_4P5: float = math.sqrt(4.5)
    COS_20_DEG: float = math.cos(20.0 * DEG_TO_RAD)
    COS_25_DEG: float = math.cos(25.0 * DEG_TO_RAD)
    COS_40_DEG: float = math.cos(40.0 * DEG_TO_RAD)
    COS_82_DEG: float = math.cos(82.0 * DEG_TO_RAD)

    # Reference v3.1 circular-HMM VR controller arm solver constants & static tables
    HAND_FREEZE_STREAK_STATIC: int = 25  # 0.50 s @ 50 Hz
    HAND_FREEZE_STREAK_MOVING: int = 10  # 0.20 s @ 50 Hz while UA or HMD moves
    ARM_MIN_CLEAN_SUBSEG: int = 25  # 0.50 s @ 50 Hz
    ARM_PACK_STRIDE: int = 12
    ARM_HMM_DT_BIN_S: float = 8.0
    ARM_HMM_TILT_MIN_DEG: float = 22.0
    ARM_HMM_D_SPAN_MIN_M: float = 0.08
    ARM_HMM_D_REACH_MARGIN_M: float = 0.03
    ARM_HMM_CAUCHY_DELTA_M: float = 0.055
    ARM_HMM_SIGMA_GEOM_M: float = 0.040
    ARM_HMM_TAU_CORR_S: float = 8.0
    ARM_HMM_Q_DEG_RT_S: float = 0.30
    ARM_HMM_RST_CONT_SIG_DEG: float = 0.50
    ARM_HMM_RST_P_SLIP: float = 0.005
    ARM_HMM_RST_SLIP_SIG_DEG: float = 45.0
    ARM_HMM_RST_PRIOR_SIG_DEG: float = 35.0
    ARM_HMM_GRIP_CTRL_M: float = 0.095
    ARM_HMM_GRIP_CTRL_SIG_M: float = 0.025
    ARM_HMM_GRIP_HAND_M: float = 0.015
    ARM_HMM_GRIP_HAND_SIG_M: float = 0.025
    ARM_HMM_MAX_HAND_SPD_MS: float = 4.5
    ARM_HMM_SIG_MIN_DEG: float = 2.5
    ARM_HMM_SIG_MAX_DEG: float = 45.0
    ARM_HMM_PUB_SIG_FLOOR_DEG: float = 3.5
    ARM_HMM_UNIF_SLIP: float = 1e-4
    ARM_HMM_LOC_HALF_CELLS: int = 15  # +-30 deg @ 2.0 deg/cell
    ARM_HMM_FAR_CELLS: int = 22  # > 45 deg @ 2.0 deg/cell (23 * 2 = 46 deg)
    ARM_HMM_G8_SLOC_MIN: float = 0.85
    ARM_HMM_G8_SIG_MAX_DEG: float = 10.0
    ARM_HMM_G8_MFAR_MIN_NATS: float = 3.0

    ARM_HMM_PHI: np.ndarray = _ARM_HMM_PHI
    ARM_HMM_COS: np.ndarray = _ARM_HMM_COS
    ARM_HMM_SIN: np.ndarray = _ARM_HMM_SIN
    ARM_HMM_LP_RST: np.ndarray = _ARM_HMM_LP_RST
    ARM_HMM_K7_STEP: np.ndarray = _ARM_HMM_K7_STEP

    MAX_AGE_MS: float = 50.0
    HMD_FROZEN_MIN_S: float = 0.060
    GAP_RESET_S: float = 0.15
    PUSH_INTERVAL_NS: int = 19_800_000  # ~50.0 Hz decimated SPSC push
    DISCONT_PAD_FRAMES: int = 18  # +-0.35 s at 50 Hz
    WINDOW_S: float = 300.0
    STRIDE_S: float = 30.0
    LAG_NOMINAL_S: float = 15.0
    DEFAULT_REPLAY_LATENCY_S: float = 0.5
    SVF4_FC_HZ: float = 4.2
    GRID_STEP_S: float = 0.5
    WIN_HALF_S: float = 2.0
    OVERLAP_DIV: float = 8.0
    MIN_EDGE_INFO_BG: float = 35.0
    STRAP_LAM: float = 20.0
    STRAP_N_IRLS: int = 4
    GREEN_MIN_EIG_BG: float = 12.0

    # 12 Hz 2nd-order Butterworth AA LPF precomputed constants
    AA_FC_HZ: float = 12.0
    AA_WN: float = 2.0 * math.pi * AA_FC_HZ
    AA_SIG: float = Z_BUTTER * AA_WN
    AA_WD: float = AA_WN * math.sqrt(1.0 - Z_BUTTER * Z_BUTTER)
    AA_INV_WD: float = 1.0 / AA_WD
    AA_SIG_OVER_WD: float = AA_SIG / AA_WD
    AA_NEG_WN2_OVER_WD: float = -AA_SIG * AA_SIG / AA_WD - AA_WD

    # S^1 Markov process noise & Reference v3 Fix A robust continuity constants
    Q_ACT_VAR: float = (0.70 * DEG_TO_RAD) * (0.70 * DEG_TO_RAD)
    Q_DEAD_VAR: float = (1.50 * DEG_TO_RAD) * (1.50 * DEG_TO_RAD)
    YAW_CONT_SIGMA_RAD: float = 0.25 * DEG_TO_RAD
    YAW_CONT_CAUCHY_RAD: float = 3.0 * DEG_TO_RAD
    YAW_CONT_SLIP_RAD: float = 35.0 * DEG_TO_RAD
    YAW_CONT_P_SLIP: float = 0.04

    DEFAULT_HEAD_SHIFT: float = 0.08
    DEFAULT_NECK_LENGTH: float = 0.145
    DEFAULT_CHEST_HEAD_U: np.ndarray = _ro_f64([0.0, 0.30, 0.0])
    WIDE_RESET_PRIOR_SIGMA_DEG: np.ndarray = _ro_f64(
        [6.0, 6.0, 6.0, 15.0, 15.0, 15.0, 15.0, 20.0, 20.0]
    )

    EDGE_PARENT: np.ndarray = _ro_i32([0, 1, 0, 0, 3, 4, 2, 2, 0])
    EDGE_CHILD: np.ndarray = _ro_i32([1, 2, 3, 4, 5, 6, 7, 8, 2])
    GROUP1_EDGES: np.ndarray = _ro_i32([0, 2, 3, 8])
    GROUP2_CHEST_PARENT_EDGES: np.ndarray = _ro_i32([6, 7])
    LEG_EDGES: np.ndarray = _ro_i32([4, 5])
    TORSO_CHECK_EDGES: np.ndarray = _ro_i32([0, 1, 8])

    DEFAULT_NOMINAL_EDGE_U: np.ndarray = _ro_f64(
        [
            0.0, 0.0205, 0.0, 0.0, -0.0923, 0.0,
            0.0, 0.0923, 0.0, 0.0, -0.1999, 0.0,
            -0.13, -0.0205, 0.0, 0.0, 0.2089, 0.0,
            0.13, -0.0205, 0.0, 0.0, 0.2089, 0.0,
            0.0, -0.2089, 0.0, 0.0, 0.2541, 0.0,
            0.0, -0.2089, 0.0, 0.0, 0.2541, 0.0,
            -0.175, 0.10, 0.0, 0.0, 0.1585, 0.0,
            0.175, 0.10, 0.0, 0.0, 0.1585, 0.0,
            0.0, 0.1129, 0.0, 0.0, -0.2922, 0.0,
        ]
    )

    # Ring flag bits (bits 0..8 = IMU fresh mask)
    RFLAG_NAT_OK: int = 1 << 9
    RFLAG_LHAND_OK: int = 1 << 10
    RFLAG_RHAND_OK: int = 1 << 11
    RFLAG_BAD_BASE: int = 1 << 12
    RFLAG_DISCONT: int = 1 << 13
    RFLAG_PAUSE: int = 1 << 14
    RFLAG_MODE_6T: int = 1 << 15
    RFLAG_HAS_L_ARM: int = 1 << 16
    RFLAG_HAS_R_ARM: int = 1 << 17
    RFLAG_LHAND_FROZEN: int = 1 << 18
    RFLAG_RHAND_FROZEN: int = 1 << 19

    # Per-window segment flag bits
    SFLAG_BAD_GLOBAL: int = 1 << 0
    SFLAG_ALL_VALID: int = 1 << 1
    SFLAG_UPRIGHT_ACT: int = 1 << 2
    SFLAG_SIT: int = 1 << 3
    SFLAG_KNEEL: int = 1 << 4
    SFLAG_LIE: int = 1 << 5
    SFLAG_EXIT_SLICE: int = 1 << 6
    SFLAG_STRICT_UP: int = 1 << 7

    # Compact grid array strides & offsets
    GRID_OBS_STRIDE: int = 30
    GOBS_DNET: int = 0
    GOBS_INFE: int = 9
    GOBS_RE: int = 18
    GOBS_DCH: int = 27
    GOBS_INFCH: int = 28
    GOBS_RCH: int = 29

    # Dead gridObs reuse layout inside Step 10 circular-HMM arm solver
    HMM_LL_OFF: int = 0
    HMM_ALPHA_OFF: int = ARM_HMM_MAX_BINS * ARM_HMM_K  # 8,280
    HMM_BETA_CUR_OFF: int = 2 * ARM_HMM_MAX_BINS * ARM_HMM_K  # 16,560
    HMM_BETA_NEXT_OFF: int = HMM_BETA_CUR_OFF + ARM_HMM_K  # 16,740
    HMM_WORK_A_OFF: int = HMM_BETA_NEXT_OFF + ARM_HMM_K  # 16,920
    HMM_WORK_B_OFF: int = HMM_WORK_A_OFF + ARM_HMM_K  # 17,100
    HMM_BIN_META_OFF: int = HMM_WORK_B_OFF + ARM_HMM_K  # 17,280
    HMM_BIN_META_STRIDE: int = 12
    BM_TSESS: int = 0
    BM_TREL: int = 1
    BM_WEFF: int = 2
    BM_SEG: int = 3
    BM_Q0: int = 4
    BM_Q1: int = 5
    BM_MED_RES: int = 6
    BM_MAD_RES: int = 7
    BM_THSM: int = 8
    BM_SIGLOC: int = 9
    BM_SLOC: int = 10
    BM_MFAR: int = 11

    # Dead gridLocW reuse layout inside Step 10 circular-HMM arm solver
    LOCW_ARM_PRIOR_SNAP: int = 0
    LOCW_ARM_PRIOR_CAND: int = 2 * ARM_HMM_K  # 360
    LOCW_DEFF_SCORES: int = 4 * ARM_HMM_K  # 720
    LOCW_KERN_WORK: int = LOCW_DEFF_SCORES + 64  # 784
    LOCW_SEG_OK_START: int = LOCW_KERN_WORK + ARM_HMM_K  # 964
    LOCW_SEG_OK_END: int = LOCW_SEG_OK_START + MAX_SEGS  # 972
    LOCW_BIN_SWAP: int = LOCW_SEG_OK_END + MAX_SEGS  # 980
    LOCW_BIN_HAS_RES: int = LOCW_BIN_SWAP + ARM_HMM_MAX_BINS  # 1,026
    LOCW_ARM_SNAP_META: int = LOCW_BIN_HAS_RES + ARM_HMM_MAX_BINS  # 1,072
    LOCW_BIN_MED_ABS: int = LOCW_ARM_SNAP_META + 8  # 1,080

    GRID_LOCW_STRIDE: int = 10
    GRID_LF_STRIDE: int = 45
    GRID_VEC64_STRIDE: int = 36
    GV_THLOC: int = 0
    GV_MUF: int = 9
    GV_THSM: int = 18
    GV_QDIAG: int = 27
    GRID_DIAG32_STRIDE: int = 58
    GD_MUFP: int = 0
    GD_MUBP: int = 9
    GD_PFD: int = 18
    GD_PBD: int = 27
    GD_SIGSM: int = 27  # shares slot with PBD after slip pass finishes
    GD_LFPD: int = 36
    GD_LBPD: int = 45
    GD_UP_F: int = 54
    GD_SIT_F: int = 55
    GD_KNEEL_F: int = 56
    GD_LIE_F: int = 57
    GRID_BYTE_STRIDE: int = 20
    GB_WIN_ACT: int = 0
    GB_OBSLOC: int = 1
    GB_OBSST: int = 10
    GB_HIP_OK: int = 19

    # Buffer-reuse offsets inside trkBufA / trkBufB (90,000 floats each)
    COM_ACH_OFF: int = 22_500
    COM_WHMD_OFF: int = 45_000
    COM_SPARE_OFF: int = 52_500
    ARM_CH_COL1_OFF: int = 22_500
    ARM_PHF_OFF: int = 45_000
    ARM_UARM_OFF: int = 67_500
    MNT_HY_OFF: int = 45_000
    MNT_SPD_OFF: int = 60_000
    MNT_WDIR_OFF: int = 75_000
    MNT_HRAT_OFF: int = 15_000
    MNT_BOUTC_OFF: int = 30_000
    MNT_BOUTZ0_OFF: int = 45_000
    MNT_BOUTZ1_OFF: int = 60_000
    MNT_DISTUP_OFF: int = 75_000

    # -------------------------------------------------------------------------
    # Companion static math helpers (L9860-10132)
    # -------------------------------------------------------------------------

    @staticmethod
    def sym9Index(r: int, c: int) -> int:
        """Packed upper-triangle index ``(r, c)`` (``0 <= r <= c < 9``) in ``gridLf``."""
        rr = r if r < c else c
        cc = c if r < c else r
        return rr * 9 - (rr * (rr - 1)) // 2 + (cc - rr)

    @staticmethod
    def cyclicJacobi6x6Eigenvalues(
        a6x6: Any,
        aOff: int,
        outEigs6: Any,
        workA36: Any = None,
    ) -> float:
        """Symmetric 6x6 eigensolver writing ascending eigenvalues to ``outEigs6``.

        Returns ``max(0.0, minEig)`` (or ``0.0`` and zeroes ``outEigs6`` if non-finite).
        """
        # Kotlin cyclicJacobi6x6Eigenvalues -> np.linalg.eigh
        off = int(aOff)
        raw = np.asarray(a6x6[off : off + 36], dtype=np.float64).reshape((6, 6))
        a_sym = 0.5 * (raw + raw.T)
        if not bool(np.all(np.isfinite(a_sym))):
            _fill_buf(outEigs6, 0.0, 6)
            return 0.0
        eigs, _ = np.linalg.eigh(a_sym)
        if not bool(np.all(np.isfinite(eigs))):
            _fill_buf(outEigs6, 0.0, 6)
            return 0.0
        if isinstance(outEigs6, np.ndarray):
            outEigs6[:6] = eigs
        else:
            for i in range(6):
                outEigs6[i] = float(eigs[i])
        return max(0.0, float(eigs[0]))

    @staticmethod
    def woodburyInfoPredict9x9(
        lPost81: Any,
        qDiag9: Any,
        outLPred81: Any,
        workM81: Any = None,
        workLm81: Any = None,
        workY81: Any = None,
    ) -> None:
        """Symmetric SPD Woodbury information prediction for diagonal ``Q >= 0``.

        Computes ``L_pred = L_post - Y^T Y`` where ``M = I + D L_post D = L_m L_m^T``,
        ``D = diag(sqrt(max(0, qDiag)))``, and ``L_m Y = D L_post``.
        """
        # Kotlin woodburyInfoPredict9x9 -> direct LAPACK dpotrf / dtrtrs
        l_arr = (
            lPost81[:81]
            if (isinstance(lPost81, np.ndarray) and lPost81.dtype == np.float64)
            else np.asarray(lPost81[:81], dtype=np.float64)
        )
        if float(np.max(np.abs(l_arr))) < 1e-12:
            if isinstance(outLPred81, np.ndarray):
                outLPred81[:81] = 0.0
            else:
                _fill_buf(outLPred81, 0.0, 81)
            return

        l_mat = l_arr.reshape((9, 9))
        l_sym = 0.5 * (l_mat + l_mat.T)
        q_arr = (
            qDiag9[:9]
            if (isinstance(qDiag9, np.ndarray) and qDiag9.dtype == np.float64)
            else np.asarray(qDiag9[:9], dtype=np.float64)
        )
        d_vec = np.sqrt(np.maximum(0.0, q_arr))

        b_mat = d_vec[:, None] * l_sym
        m_mat = b_mat * d_vec[None, :]
        m_mat = 0.5 * (m_mat + m_mat.T)
        m_mat.flat[0::10] += 1.0

        l_cand, info = _lapack_dpotrf(m_mat, lower=1, clean=1, overwrite_a=0)
        if info == 0 and np.isfinite(l_cand).all() and float(l_cand.diagonal().min()) > 1e-6:
            l_m = l_cand
        else:
            # Exact Kotlin clamped-diagonal Cholesky fallback (min diag = 1e-12)
            l_m = np.zeros((9, 9), dtype=np.float64)
            for i in range(9):
                diag_sum = float(np.dot(l_m[i, :i], l_m[i, :i]))
                d_val = max(1e-12, float(m_mat[i, i]) - diag_sum)
                lii = math.sqrt(d_val)
                l_m[i, i] = lii
                inv_l = 1.0 / lii
                if i + 1 < 9:
                    s_vec = l_m[i + 1 :, :i] @ l_m[i, :i]
                    l_m[i + 1 :, i] = (m_mat[i + 1 :, i] - s_vec) * inv_l

        y_mat, _info2 = _lapack_dtrtrs(l_m, b_mat, lower=1, trans=0, unitdiag=0, overwrite_b=0)
        l_pred = l_sym - (y_mat.T @ y_mat)
        l_pred = 0.5 * (l_pred + l_pred.T)

        if isinstance(outLPred81, np.ndarray):
            outLPred81[:81] = l_pred.ravel()
        else:
            flat = l_pred.ravel()
            for i in range(81):
                outLPred81[i] = float(flat[i])

    @staticmethod
    def huber2dYawAlign3Out(
        tx: Any,
        tz: Any,
        sx: Any,
        sz: Any,
        count: int,
        actIdx: Any,
        w: Any,
        deltaHub: float,
        nIter: int,
        magThresh: float,
        fsScale: float,
        out3: Any,
    ) -> None:
        """Huber-IRLS 2D yaw alignment writing ``[thetaRad, info25Hz, r2Pearson]``."""
        cnt = int(count)
        if cnt <= 0:
            out3[0] = 0.0
            out3[1] = 0.0
            out3[2] = 0.0
            return

        tx_c = np.asarray(tx[:cnt], dtype=np.float64)
        tz_c = np.asarray(tz[:cnt], dtype=np.float64)
        sx_c = np.asarray(sx[:cnt], dtype=np.float64)
        sz_c = np.asarray(sz[:cnt], dtype=np.float64)

        mag_sq = float(magThresh) * float(magThresh)
        valid = (
            np.isfinite(tx_c)
            & np.isfinite(tz_c)
            & np.isfinite(sx_c)
            & np.isfinite(sz_c)
            & ((tx_c * tx_c + tz_c * tz_c + sx_c * sx_c + sz_c * sz_c) > mag_sq)
        )
        idx = np.flatnonzero(valid)
        n_act = int(idx.size)
        if n_act < 8:
            out3[0] = 0.0
            out3[1] = 0.0
            out3[2] = 0.0
            return

        if actIdx is not None:
            if isinstance(actIdx, np.ndarray):
                actIdx[:n_act] = idx
            else:
                for k in range(n_act):
                    actIdx[k] = int(idx[k])

        atx = tx_c[idx]
        atz = tz_c[idx]
        asx = sx_c[idx]
        asz = sz_c[idx]
        ts_dot = atx * asx + atz * asz
        ts_crs = asz * atx - asx * atz

        wk = np.ones(n_act, dtype=np.float64)
        delta_h = float(deltaHub)
        th = 0.0
        for _ in range(int(nIter)):
            dot = float(np.dot(wk, ts_dot))
            crs = float(np.dot(wk, ts_crs))
            if dot * dot + crs * crs < 1e-18:
                th = 0.0
                break
            th = math.atan2(crs, dot)
            c = math.cos(th)
            s = math.sin(th)
            rx = (c * asx + s * asz) - atx
            rz = (-s * asx + c * asz) - atz
            wk = 1.0 / np.maximum(delta_h, np.hypot(rx, rz))

        if w is not None:
            if isinstance(w, np.ndarray):
                w[:n_act] = wk
            else:
                for k in range(n_act):
                    w[k] = float(wk[k])

        c = math.cos(th)
        s = math.sin(th)
        rx = c * asx + s * asz
        rz = -s * asx + c * asz
        d = atx * rx + atz * rz
        info = float(np.dot(wk, d))
        num = float(np.sum(d))
        s_t = float(np.sum(atx * atx + atz * atz))
        s_r = float(np.sum(rx * rx + rz * rz))
        out3[0] = float(IkMath.wrapRad(th))
        out3[1] = max(0.0, info / max(float(fsScale), 1e-6))
        out3[2] = num / (math.sqrt(s_t * s_r) + 1e-12)

    @staticmethod
    def verticalYawRadFromMat3(r: Any, off: int = 0) -> float:
        """Frobenius vertical yaw extraction with ``s*s + c*c < 1e-12 -> 0.0`` guard."""
        o = int(off)
        s = float(r[o + 2]) - float(r[o + 6])
        c = float(r[o + 0]) + float(r[o + 8])
        return 0.0 if (s * s + c * c < 1e-12) else math.atan2(s, c)

    @staticmethod
    def hmdYawRadFromMat3(r: Any, off: int = 0) -> float:
        """HMD yaw extraction matching ``OnlineMountingEstimator.hmdYawRadFromMat3``."""
        o = int(off)
        fx = -float(r[o + 2])
        fz = -float(r[o + 8])
        hn = math.hypot(fx, fz)
        ux = float(r[o + 1])
        uz = float(r[o + 7])
        yf = math.atan2(-fx, -fz)
        yb = math.atan2(ux, uz) if (-float(r[o + 5]) > 0.0) else math.atan2(-ux, -uz)
        return float(IkMath.wrapRad(yf if hn >= 0.25 else yb))

    @staticmethod
    def isFiniteVec3Arr(v: Any, off: int) -> bool:
        o = int(off)
        return (
            len(v) >= o + 3
            and math.isfinite(float(v[o]))
            and math.isfinite(float(v[o + 1]))
            and math.isfinite(float(v[o + 2]))
        )

    @staticmethod
    def isFiniteQuat4(q: Any, off: int) -> bool:
        o = int(off)
        if len(q) < o + 4:
            return False
        q0 = float(q[o])
        q1 = float(q[o + 1])
        q2 = float(q[o + 2])
        q3 = float(q[o + 3])
        n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
        return math.isfinite(n2) and n2 > 1e-24

    @staticmethod
    def normalizeQuat4Into(src: Any, sOff: int, dst: Any, dOff: int) -> None:
        so = int(sOff)
        do = int(dOff)
        x = float(src[so])
        y = float(src[so + 1])
        z = float(src[so + 2])
        w = float(src[so + 3])
        n = math.sqrt(x * x + y * y + z * z + w * w)
        if n > 1e-12:
            inv = 1.0 / n
            dst[do] = x * inv
            dst[do + 1] = y * inv
            dst[do + 2] = z * inv
            dst[do + 3] = w * inv
        else:
            dst[do] = 0.0
            dst[do + 1] = 0.0
            dst[do + 2] = 0.0
            dst[do + 3] = 1.0

    # -------------------------------------------------------------------------
    # Result publication & S^1 helpers (L8790-9368)
    # -------------------------------------------------------------------------

    def zeroInactiveResultSlots(
        self,
        outRes: Any,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
    ) -> None:
        n_imus = self.NUM_IMUS
        for k in range(n_imus):
            if not self.isSlotActiveForTopology(k, mode6T, hasLeftArm, hasRightArm):
                for j in range(n_imus):
                    outRes.lsPub9x9[k * n_imus + j] = 0.0
                    outRes.lsPub9x9[j * n_imus + k] = 0.0
                outRes.psiBgDeg[k] = 0.0
                outRes.sigmaBgDeg[k] = 90.0
                outRes.obsState[k] = self.OBS_UNOBSERVABLE

    def populateIdleCarryResult(
        self,
        a: Any,
        tWinEnd: float,
        tPub: float,
        rcRight: int,
        mountEpoch: int,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
        outRes: Any,
    ) -> None:
        """Populate precomputed idle-carry result under ``publishLock``."""
        outRes.clear()
        outRes.rc = int(rcRight)
        outRes.mountEpoch = int(mountEpoch)
        outRes.tSolveSec = float(tWinEnd)
        outRes.tPubSec = float(tPub)
        outRes.topologyMode6T = bool(mode6T)
        outRes.hasLeftArm = bool(hasLeftArm)
        outRes.hasRightArm = bool(hasRightArm)
        _copy_slice(a.mat9F, 0, outRes.lsPub9x9, 0, self.NUM_IMUS * self.NUM_IMUS)
        for k in range(self.NUM_IMUS):
            outRes.psiBgDeg[k] = float(
                IkMath.wrapDeg(float(a.snapYawPriorMu[k]) * self.RAD_TO_DEG)
            )
            outRes.sigmaBgDeg[k] = (
                math.sqrt(max(0.0, float(a.vec9C[k]))) * self.RAD_TO_DEG
            )
            outRes.obsState[k] = self.OBS_UNOBSERVABLE
        self.zeroInactiveResultSlots(outRes, mode6T, hasLeftArm, hasRightArm)
        for k in range(self.MOUNT_SLOTS):
            if not (mode6T and k == 1) and float(a.snapMountPriorF[k]) > 1e-6:
                outRes.mountFisher[k] = float(a.snapMountPriorF[k])
                outRes.mBgDeg[k] = (
                    math.atan2(
                        float(a.snapMountPriorS[k]), float(a.snapMountPriorC[k])
                    )
                    * self.RAD_TO_DEG
                )
        self.zeroOpticalResultSlots(outRes, self.latestOpticalSlotMask)
        self.solveSeqCounter += 1
        outRes.solveSeq = self.solveSeqCounter
        outRes.valid = True

    def populatePublishedResult(
        self,
        a: Any,
        nSegs: int,
        tWinEnd: float,
        lagS: float,
        mountEpoch: int,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
        armMask: int,
        mBgOut: Any,
        mFishOut: Any,
        outRes: Any,
    ) -> None:
        """Populate final solved result under ``publishLock``."""
        last_seg = int(nSegs) - 1
        while last_seg > 0 and not bool(a.segValid[last_seg]):
            last_seg -= 1
        m_off = int(a.segGridOff[last_seg])
        m_len = int(a.segGridLen[last_seg])
        t_seg0 = float(a.segTSess0[last_seg])
        t_pub = max(t_seg0, float(tWinEnd) - max(0.0, float(lagS)))
        t_rel_pub = max(0.0, t_pub - t_seg0)
        lm_pub = self.nearestGridLocal(a, m_off, m_len, t_rel_pub)
        gm_pub = m_off + lm_pub

        outRes.clear()
        outRes.valid = True
        self.solveSeqCounter += 1
        outRes.solveSeq = self.solveSeqCounter
        outRes.rc = int(a.segRc[last_seg])
        outRes.mountEpoch = int(mountEpoch)
        outRes.tPubSec = t_seg0 + float(a.gridTG[gm_pub])
        outRes.tSolveSec = float(tWinEnd)
        outRes.topologyMode6T = bool(mode6T)
        outRes.hasLeftArm = bool(hasLeftArm)
        outRes.hasRightArm = bool(hasRightArm)

        v_off = gm_pub * self.GRID_VEC64_STRIDE
        d_off = gm_pub * self.GRID_DIAG32_STRIDE
        b_off = gm_pub * self.GRID_BYTE_STRIDE
        self.unpackSym9(a.gridLf, gm_pub * self.GRID_LF_STRIDE, outRes.lsPub9x9)
        for k in range(self.NUM_IMUS):
            outRes.psiBgDeg[k] = float(
                IkMath.wrapDeg(
                    float(a.gridVec64[v_off + self.GV_THSM + k]) * self.RAD_TO_DEG
                )
            )
            outRes.sigmaBgDeg[k] = float(a.gridDiag32[d_off + self.GD_SIGSM + k])
            outRes.obsState[k] = int(a.gridByte[b_off + self.GB_OBSST + k])

        sig2 = float(outRes.sigmaBgDeg[2])
        chest_credible = (
            int(outRes.obsState[2]) != self.OBS_UNOBSERVABLE
            and math.isfinite(sig2)
            and sig2 <= 15.0
        )
        effective_arm_mask = int(armMask) if chest_credible else 0
        outRes.armCtrlActiveMask = effective_arm_mask
        for arm_idx in range(2):
            ak = 7 + arm_idx
            if (effective_arm_mask & (1 << arm_idx)) != 0:
                outRes.armCtrlDeffM[arm_idx] = np.float32(a.armOutDeff[arm_idx])
                outRes.armCtrlSigmaDeg[arm_idx] = np.float32(a.armOutSigmaDeg[arm_idx])
                diag_val = float(outRes.lsPub9x9[ak * 9 + ak])
                for j in range(self.NUM_IMUS):
                    if j != ak:
                        outRes.lsPub9x9[ak * 9 + j] = 0.0
                        outRes.lsPub9x9[j * 9 + ak] = 0.0
                outRes.lsPub9x9[ak * 9 + ak] = max(0.0, diag_val)
            else:
                outRes.armCtrlDeffM[arm_idx] = np.float32(0.0)
                outRes.armCtrlSigmaDeg[arm_idx] = np.float32(90.0)
                if self.runArmFixB or not chest_credible:
                    for j in range(self.NUM_IMUS):
                        outRes.lsPub9x9[ak * 9 + j] = 0.0
                        outRes.lsPub9x9[j * 9 + ak] = 0.0
                    outRes.sigmaBgDeg[ak] = 90.0
                    outRes.obsState[ak] = self.OBS_UNOBSERVABLE

        self.zeroInactiveResultSlots(outRes, mode6T, hasLeftArm, hasRightArm)

        for e in range(self.NUM_EDGES_TOTAL):
            if not self.isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm):
                _copy_slice(self.uNom, e * 6, outRes.uBg[e], 0, 6)
                _fill_buf(outRes.gBg[e], 0.0)
                _fill_buf(outRes.rhsBg[e], 0.0)
                outRes.minEigBg[e] = 0.0
                outRes.hasRhsBg[e] = False
                outRes.slipCleanBg[e] = False
                continue
            _copy_slice(a.uPass1, e * 6, outRes.uBg[e], 0, 6)
            _copy_slice(a.gRun, e * 36, outRes.gBg[e], 0, 36)
            _copy_slice(a.rhsRun, e * 6, outRes.rhsBg[e], 0, 6)
            min_eig = float(a.segMinEig[e])
            outRes.minEigBg[e] = min_eig
            outRes.hasRhsBg[e] = min_eig >= self.GREEN_MIN_EIG_BG
            p = int(self.EDGE_PARENT[e])
            c = int(self.EDGE_CHILD[e])
            outRes.slipCleanBg[e] = (
                (not bool(a.segSlipFound[p]))
                and (not bool(a.segSlipFound[c]))
                and (min_eig >= self.GREEN_MIN_EIG_BG)
            )

        for k in range(self.MOUNT_SLOTS):
            outRes.mBgDeg[k] = 0.0 if (mode6T and k == 1) else float(mBgOut[k])
            outRes.mountFisher[k] = 0.0 if (mode6T and k == 1) else float(mFishOut[k])
        self.zeroOpticalResultSlots(outRes, self.latestOpticalSlotMask)

    def zeroOpticalResultSlots(self, outRes: Any, optMask: int) -> None:
        mask = int(optMask)
        if mask == 0:
            return
        n_imus = self.NUM_IMUS
        for k in range(n_imus):
            if (mask & (1 << k)) == 0:
                continue
            outRes.psiBgDeg[k] = 0.0
            outRes.sigmaBgDeg[k] = 90.0
            outRes.obsState[k] = self.OBS_UNOBSERVABLE
            for j in range(n_imus):
                outRes.lsPub9x9[k * n_imus + j] = 0.0
                outRes.lsPub9x9[j * n_imus + k] = 0.0
            if 7 <= k <= 8:
                arm_idx = k - 7
                outRes.armCtrlActiveMask = int(outRes.armCtrlActiveMask) & ~(
                    1 << arm_idx
                )
                outRes.armCtrlDeffM[arm_idx] = np.float32(0.0)
                outRes.armCtrlSigmaDeg[arm_idx] = np.float32(90.0)
            if k < self.MOUNT_SLOTS:
                outRes.mBgDeg[k] = 0.0
                outRes.mountFisher[k] = 0.0
        for e in range(self.NUM_EDGES_TOTAL):
            p = int(self.EDGE_PARENT[e])
            c = int(self.EDGE_CHILD[e])
            if (mask & ((1 << p) | (1 << c))) != 0:
                _copy_slice(self.uNom, e * 6, outRes.uBg[e], 0, 6)
                _fill_buf(outRes.gBg[e], 0.0)
                _fill_buf(outRes.rhsBg[e], 0.0)
                outRes.minEigBg[e] = 0.0
                outRes.hasRhsBg[e] = False
                outRes.slipCleanBg[e] = False

    def recomputeObsStateForSeg(self, a: Any, mOff: int, mLen: int) -> None:
        off = int(mOff)
        length = int(mLen)
        if length <= 0:
            return
        b_stride = self.GRID_BYTE_STRIDE
        d_stride = self.GRID_DIAG32_STRIDE
        sig_max_f32 = np.float32(6.0)
        sit_max_f32 = np.float32(0.45)
        lie_max_f32 = np.float32(0.25)
        kneel_max_f32 = np.float32(0.45)

        t_seg = np.asarray(a.gridTG[off : off + length], dtype=np.float64)
        for k in range(self.NUM_IMUS):
            obs_flags = [
                int(a.gridByte[(off + lm) * b_stride + self.GB_OBSLOC + k]) != 0
                for lm in range(length)
            ]
            obs_times = t_seg[np.array(obs_flags, dtype=np.bool_)]
            any_obs = obs_times.size > 0
            for lm in range(length):
                gm = off + lm
                b_off = gm * b_stride
                if not any_obs:
                    a.gridByte[b_off + self.GB_OBSST + k] = self.OBS_UNOBSERVABLE
                    continue
                if obs_flags[lm]:
                    a.gridByte[b_off + self.GB_OBSST + k] = self.OBS_OBSERVED
                    continue
                if self.checkAbortActive():
                    return
                tc = float(a.gridTG[gm])
                d_min = float(np.min(np.abs(obs_times - tc)))
                d_off = gm * d_stride
                sig = np.float32(a.gridDiag32[d_off + self.GD_SIGSM + k])
                st = (
                    self.OBS_BRIDGED
                    if (
                        d_min <= 10.0
                        and sig <= sig_max_f32
                        and np.float32(a.gridDiag32[d_off + self.GD_SIT_F])
                        < sit_max_f32
                        and np.float32(a.gridDiag32[d_off + self.GD_LIE_F])
                        < lie_max_f32
                        and np.float32(a.gridDiag32[d_off + self.GD_KNEEL_F])
                        < kneel_max_f32
                    )
                    else self.OBS_UNOBSERVABLE
                )
                a.gridByte[b_off + self.GB_OBSST + k] = st

    def fillResetPriorDiag(self, mat81: Any, isResetAnchor: bool) -> None:
        _fill_buf(mat81, 0.0, 81)
        for k in range(self.NUM_IMUS):
            sig_deg = (
                float(self.WIDE_RESET_PRIOR_SIGMA_DEG[k]) if isResetAnchor else 120.0
            )
            sig_rad = sig_deg * self.DEG_TO_RAD
            mat81[k * 9 + k] = 1.0 / (sig_rad * sig_rad)

    def reconstructLocPrecision9x9(self, a: Any, gm: int, out81: Any) -> None:
        _fill_buf(out81, 0.0, 81)
        w_off = int(gm) * self.GRID_LOCW_STRIDE
        out81[2 * 9 + 2] = float(out81[2 * 9 + 2]) + float(a.gridLocW[w_off + 0])
        for e in range(self.NUM_EDGES_TOTAL):
            rw = float(a.gridLocW[w_off + 1 + e])
            if rw <= 0.0:
                continue
            p = int(self.EDGE_PARENT[e])
            c = int(self.EDGE_CHILD[e])
            out81[p * 9 + p] = float(out81[p * 9 + p]) + rw
            out81[c * 9 + c] = float(out81[c * 9 + c]) + rw
            out81[p * 9 + c] = float(out81[p * 9 + c]) - rw
            out81[c * 9 + p] = float(out81[c * 9 + p]) - rw

    def locDiagPrecision(self, a: Any, gm: int, k: int) -> float:
        kk = int(k)
        w_off = int(gm) * self.GRID_LOCW_STRIDE
        s = float(a.gridLocW[w_off + 0]) if kk == 2 else 0.0
        for e in range(self.NUM_EDGES_TOTAL):
            if int(self.EDGE_PARENT[e]) == kk or int(self.EDGE_CHILD[e]) == kk:
                s += float(a.gridLocW[w_off + 1 + e])
        return s

    def assimilateInfoLinear9x9(
        self,
        curMu: Any,
        curL: Any,
        thLocArr: Any,
        thLocOff: int,
        lLoc81: Any,
        a: Any,
    ) -> None:
        loc_arr = lLoc81[:81] if isinstance(lLoc81, np.ndarray) else np.asarray(lLoc81[:81], dtype=np.float64)
        cur_arr = curL[:81] if isinstance(curL, np.ndarray) else np.asarray(curL[:81], dtype=np.float64)
        sum_l = cur_arr + loc_arr
        a.mat9H[:81] = sum_l
        if float(np.max(np.abs(loc_arr))) < 1e-12:
            curL[:81] = sum_l
            return
        tr_pred = float(cur_arr[0::10].sum())
        tr_loc = float(loc_arr[0::10].sum())
        base_pred = tr_pred >= tr_loc
        t_off = int(thLocOff)
        th_loc = thLocArr[t_off : t_off + 9]
        mu_cur = curMu[:9]
        diff = (th_loc - mu_cur) if base_pred else (mu_cur - th_loc)
        diff = ((diff + math.pi) % (2.0 * math.pi)) - math.pi
        weight_mat = loc_arr.reshape((9, 9)) if base_pred else cur_arr.reshape((9, 9))
        rhs_vec = weight_mat @ diff

        a_mat = sum_l.reshape((9, 9)).copy()
        a_sym = 0.5 * (a_mat + a_mat.T)
        a_sym.flat[0::10] += 1e-9
        l_mat, info = _lapack_dpotrf(a_sym, lower=1, clean=1, overwrite_a=0)
        solved = False
        if info == 0 and np.isfinite(l_mat).all() and float(l_mat.diagonal().min()) > 1e-6:
            sol, info2 = _lapack_dpotrs(l_mat, rhs_vec, lower=1, overwrite_b=0)
            if info2 == 0 and np.isfinite(sol).all():
                base = mu_cur if base_pred else th_loc
                curMu[:9] = ((base + sol + math.pi) % (2.0 * math.pi)) - math.pi
                solved = True
        if not solved:
            a.mat9B[:81] = sum_l
            a.mat9B[0:81:10] += 1e-9
            a.vec9I[:9] = rhs_vec
            if IkMath.solveSpdCholeskyInPlace(9, a.mat9B, a.vec9I, a.vec9J, a.mat9C):
                base = mu_cur if base_pred else th_loc
                curMu[:9] = ((base + a.vec9J[:9] + math.pi) % (2.0 * math.pi)) - math.pi
        curL[:81] = sum_l

    def fusePairToGrid(
        self,
        a: Any,
        gm: int,
        muFwdArr: Any,
        muFwdOff: int,
        lFwd81: Any,
        muBwd: Any,
        lBwd81: Any,
        writeSig: bool,
    ) -> None:
        gm_i = int(gm)
        f_off = int(muFwdOff)
        lf_arr = lFwd81[:81] if isinstance(lFwd81, np.ndarray) else np.asarray(lFwd81[:81], dtype=np.float64)
        lb_arr = lBwd81[:81] if isinstance(lBwd81, np.ndarray) else np.asarray(lBwd81[:81], dtype=np.float64)
        sum_l = lf_arr + lb_arr
        a.mat9H[:81] = sum_l
        sum_m = sum_l.reshape((9, 9))
        sum_sym = 0.5 * (sum_m + sum_m.T)

        if writeSig:
            o = gm_i * self.GRID_LF_STRIDE
            a.gridLf[o : o + 45] = sum_sym[_SYM9_TRI_R, _SYM9_TRI_C]

        tr_f = float(lf_arr[0::10].sum())
        tr_b = float(lb_arr[0::10].sum())
        use_fwd_base = tr_f >= tr_b
        mu_f = muFwdArr[f_off : f_off + 9]
        mu_b = muBwd[:9]
        diff = (mu_b - mu_f) if use_fwd_base else (mu_f - mu_b)
        diff = ((diff + math.pi) % (2.0 * math.pi)) - math.pi
        w_mat = lb_arr.reshape((9, 9)) if use_fwd_base else lf_arr.reshape((9, 9))
        rhs_vec = w_mat @ diff
        base = mu_f if use_fwd_base else mu_b

        a_mat = sum_sym.copy()
        a_mat.flat[0::10] += 1e-4
        v_off = gm_i * self.GRID_VEC64_STRIDE + self.GV_THSM
        l_mat, info = _lapack_dpotrf(a_mat, lower=1, clean=1, overwrite_a=0)
        solved = False
        if info == 0 and np.isfinite(l_mat).all() and float(l_mat.diagonal().min()) > 1e-6:
            sol, info2 = _lapack_dpotrs(l_mat, rhs_vec, lower=1, overwrite_b=0)
            if info2 == 0 and np.isfinite(sol).all():
                a.gridVec64[v_off : v_off + 9] = ((base + sol + math.pi) % (2.0 * math.pi)) - math.pi
                solved = True
        if not solved:
            a.mat9B[:81] = sum_l
            a.mat9B[0:81:10] += 1e-4
            a.vec9I[:9] = rhs_vec
            if IkMath.solveSpdCholeskyInPlace(9, a.mat9B, a.vec9I, a.vec9J, a.mat9C):
                a.gridVec64[v_off : v_off + 9] = (
                    ((base + a.vec9J[:9] + math.pi) % (2.0 * math.pi)) - math.pi
                )
            else:
                a.gridVec64[v_off : v_off + 9] = base

        if writeSig:
            sig_reg = 1.0 / ((90.0 * self.DEG_TO_RAD) * (90.0 * self.DEG_TO_RAD))
            s_mat = sum_sym.copy()
            s_mat.flat[0::10] += sig_reg
            l_s, info_s = _lapack_dpotrf(s_mat, lower=1, clean=1, overwrite_a=0)
            d_off = gm_i * self.GRID_DIAG32_STRIDE + self.GD_SIGSM
            if info_s == 0 and np.isfinite(l_s).all() and float(l_s.diagonal().min()) > 1e-6:
                l_inv, _ = _lapack_dtrtrs(l_s, _EYE9_F, lower=1, trans=0, unitdiag=0, overwrite_b=0)
                diag_var = np.einsum("ij,ij->j", l_inv, l_inv)
                a.gridDiag32[d_off : d_off + 9] = (
                    np.sqrt(np.maximum(0.0, diag_var)) * self.RAD_TO_DEG
                ).astype(np.float32)
            else:
                a.mat9B[:81] = sum_l
                a.mat9B[0:81:10] += sig_reg
                a.vec9H[:9] = 0.0
                if IkMath.solveSpdCholeskyInPlace(9, a.mat9B, a.vec9H, a.vec9I, a.mat9C):
                    IkMath.invertSpdDiagFromCholesky(9, a.mat9C, a.vec9J, a.vec9H)
                    a.gridDiag32[d_off : d_off + 9] = (
                        np.sqrt(np.maximum(0.0, a.vec9J[:9])) * self.RAD_TO_DEG
                    ).astype(np.float32)

    def marginalVar9x9(
        self,
        lArr: Any,
        lOff: int,
        outVar9: Any,
        work81A: Any,
        work81L: Any,
        scratch9: Any,
    ) -> None:
        off = int(lOff)
        a_m = (
            lArr[off : off + 81]
            if isinstance(lArr, np.ndarray)
            else np.asarray(lArr[off : off + 81], dtype=np.float64)
        ).reshape((9, 9))
        a_sym = 0.5 * (a_m + a_m.T)
        a_sym.flat[0::10] += 1e-4
        l_s, info_s = _lapack_dpotrf(a_sym, lower=1, clean=1, overwrite_a=0)
        if info_s == 0 and np.isfinite(l_s).all() and float(l_s.diagonal().min()) > 1e-6:
            l_inv, _ = _lapack_dtrtrs(l_s, _EYE9_F, lower=1, trans=0, unitdiag=0, overwrite_b=0)
            outVar9[:9] = np.einsum("ij,ij->j", l_inv, l_inv)
            return
        _copy_slice(lArr, off, work81A, 0, 81)
        work81A[0:81:10] += 1e-4
        _fill_buf(scratch9, 0.0, 9)
        if IkMath.solveSpdCholeskyInPlace(9, work81A, scratch9, outVar9, work81L):
            IkMath.invertSpdDiagFromCholesky(9, work81L, outVar9, scratch9)
        else:
            _fill_buf(outVar9, 1e4, 9)

    def packSym9(self, m81: Any, dst: Any, off: int) -> None:
        o = int(off)
        if isinstance(m81, np.ndarray) and isinstance(dst, np.ndarray):
            m = m81[:81].reshape((9, 9))
            dst[o : o + 45] = 0.5 * (
                m[_SYM9_TRI_R, _SYM9_TRI_C] + m[_SYM9_TRI_C, _SYM9_TRI_R]
            )
            return
        idx = o
        for r in range(self.NUM_IMUS):
            r_off = r * 9
            for c in range(r, self.NUM_IMUS):
                dst[idx] = 0.5 * (float(m81[r_off + c]) + float(m81[c * 9 + r]))
                idx += 1

    def unpackSym9(self, src: Any, off: int, dst81: Any) -> None:
        o = int(off)
        if isinstance(src, np.ndarray) and isinstance(dst81, np.ndarray):
            vals = src[o : o + 45]
            m = dst81[:81].reshape((9, 9))
            m[_SYM9_TRI_R, _SYM9_TRI_C] = vals
            m[_SYM9_TRI_C, _SYM9_TRI_R] = vals
            return
        idx = o
        for r in range(self.NUM_IMUS):
            r_off = r * 9
            for c in range(r, self.NUM_IMUS):
                v = float(src[idx])
                idx += 1
                dst81[r_off + c] = v
                dst81[c * 9 + r] = v

    def recordAbort(self, startSeq: int, epoch: int) -> None:
        self.solvesAborted += 1
        self.diagSegmentsSolved = 0
        self.diagYawChainsSmoothed = 0
        self.diagArmFixBActiveMask = 0
        self.diagSlipCount = 0
        self.diagBumpCount = 0
        self.diagExitingStrapFrames = 0
        self.diagAbortedByOverwrite = bool(self.isRingOverwritten(int(startSeq)))
        self.diagAbortedByEpoch = _get_atomic_int(self.solveEpoch) != int(epoch)

    def finishTelemetry(
        self,
        wallStartNs: int,
        paced: bool,
        tWinEnd: float,
        tPubSec: float,
        segmentsSolved: int,
        yawChainsSmoothed: int,
        armFixBActiveMask: int,
        slipCount: int,
        bumpCount: int,
        exitingStrapFrames: int,
    ) -> None:
        wall_ms = (time.perf_counter_ns() - int(wallStartNs)) * 1e-6
        self.lastSolveWallMs = wall_ms
        self.lastSolveCpuMs = (
            (float(self.pacer.totalWorkNs) * 1e-6) if paced else wall_ms
        )
        self.lastDutyCycle = float(self.pacer.dutyCycle()) if paced else 1.0
        self.lastPubLagSec = max(0.0, float(tWinEnd) - float(tPubSec))
        self.diagSegmentsSolved = int(segmentsSolved)
        self.diagYawChainsSmoothed = int(yawChainsSmoothed)
        self.diagArmFixBActiveMask = int(armFixBActiveMask)
        self.diagSlipCount = int(slipCount)
        self.diagBumpCount = int(bumpCount)
        self.diagExitingStrapFrames = int(exitingStrapFrames)
        self.diagAbortedByOverwrite = False
        self.diagAbortedByEpoch = False

    def estimateSegDtMed(self, a: Any, segSeq0: int, nSeg: int) -> float:
        n_seg = int(nSeg)
        seq0 = int(segSeq0)
        if n_seg < 2:
            return 0.02
        n_samp = min(self.SORT_BUF_CAP, n_seg - 1)
        st = max(1, (n_seg - 1) // n_samp)
        cnt = 0
        i = 0
        while i < n_seg - 1 and cnt < self.SORT_BUF_CAP:
            d = float(a.ringTSec[self.ringIdx(seq0 + i + 1)]) - float(
                a.ringTSec[self.ringIdx(seq0 + i)]
            )
            if 1e-4 <= d <= 0.15:
                a.sortBuf[cnt] = d
                cnt += 1
            i += st
        return float(IkMath.medianInPlace(a.sortBuf, cnt)) if cnt > 0 else 0.02

    def hasNonZeroGram(self, g: Any) -> bool:
        if isinstance(g, np.ndarray):
            return bool(np.any(np.abs(g) > 1e-12))
        for v in g:
            if abs(float(v)) > 1e-12:
                return True
        return False

    def findCacheStartIdx(
        self, a: Any, segSeq0: int, nCache: int, t0Abs: float, targetRel: float
    ) -> int:
        seq0 = int(segSeq0)
        lo = 0
        hi = int(nCache)
        t0 = float(t0Abs)
        tgt = float(targetRel)
        while lo < hi:
            mid = (lo + hi) >> 1
            tr = float(a.ringTSec[self.ringIdx(seq0 + (mid << 1))]) - t0
            if tr < tgt:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def lowerBoundRingT(
        self, a: Any, seq0: int, n: int, t0Abs: float, targetRel: float
    ) -> int:
        s0 = int(seq0)
        n_i = int(n)
        lo = 0
        hi = n_i
        t0 = float(t0Abs)
        tgt = float(targetRel)
        while lo < hi:
            mid = (lo + hi) >> 1
            if (float(a.ringTSec[self.ringIdx(s0 + mid)]) - t0) < tgt:
                lo = mid + 1
            else:
                hi = mid
        hi_clamp = max(0, n_i - 1)
        if lo < 0:
            return 0
        if lo > hi_clamp:
            return hi_clamp
        return lo

    def upperBoundRingT(
        self, a: Any, seq0: int, n: int, t0Abs: float, targetRel: float
    ) -> int:
        s0 = int(seq0)
        lo = 0
        hi = int(n)
        t0 = float(t0Abs)
        tgt = float(targetRel)
        while lo < hi:
            mid = (lo + hi) >> 1
            if (float(a.ringTSec[self.ringIdx(s0 + mid)]) - t0) <= tgt:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def nearestGridLocal(self, a: Any, mOff: int, mLen: int, tRel: float) -> int:
        off = int(mOff)
        length = int(mLen)
        t_rel = float(tRel)
        if length <= 1:
            return 0
        lo = 0
        hi = length - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if float(a.gridTG[off + mid]) < t_rel:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0:
            d0 = abs(t_rel - float(a.gridTG[off + lo - 1]))
            d1 = abs(t_rel - float(a.gridTG[off + lo]))
            if d0 < d1:
                return lo - 1
        return lo

    def interpGridYawRad(
        self, a: Any, mOff: int, mLen: int, tRel: float, k: int
    ) -> float:
        off = int(mOff)
        length = int(mLen)
        t_rel = float(tRel)
        kk = int(k)
        if length <= 0:
            return 0.0
        if length == 1:
            return float(a.gridVec64[off * self.GRID_VEC64_STRIDE + self.GV_THSM + kk])
        lo = 0
        hi = length - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if float(a.gridTG[off + mid]) < t_rel:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return float(a.gridVec64[off * self.GRID_VEC64_STRIDE + self.GV_THSM + kk])
        t0 = float(a.gridTG[off + lo - 1])
        t1 = float(a.gridTG[off + lo])
        th0 = float(
            a.gridVec64[(off + lo - 1) * self.GRID_VEC64_STRIDE + self.GV_THSM + kk]
        )
        th1 = float(
            a.gridVec64[(off + lo) * self.GRID_VEC64_STRIDE + self.GV_THSM + kk]
        )
        frac = (t_rel - t0) / max(1e-6, t1 - t0)
        if frac < 0.0:
            frac = 0.0
        elif frac > 1.0:
            frac = 1.0
        return float(IkMath.wrapRad(th0 + frac * float(IkMath.wrapRad(th1 - th0))))

    def mat3TransMulElem(self, a9: Any, b9: Any, r: int, c: int) -> float:
        rr = int(r)
        cc = int(c)
        return (
            float(a9[0 * 3 + rr]) * float(b9[0 * 3 + cc])
            + float(a9[1 * 3 + rr]) * float(b9[1 * 3 + cc])
            + float(a9[2 * 3 + rr]) * float(b9[2 * 3 + cc])
        )

    def svd2x2MountAxis(
        self, sxx: float, sxz: float, szz: float, out4: Any
    ) -> None:
        s_xx = float(sxx)
        s_xz = float(sxz)
        s_zz = float(szz)
        tr = s_xx + s_zz
        diff = s_xx - s_zz
        disc = math.hypot(0.5 * diff, s_xz)
        l1 = 0.5 * tr + disc
        l2 = max(1e-12, 0.5 * tr - disc)
        vx = 1.0
        vz = 0.0
        if abs(s_xz) > 1e-12 or abs(s_xx - l1) > 1e-12:
            nrm = math.hypot(s_xz, l1 - s_xx)
            if nrm > 1e-12:
                vx = s_xz / nrm
                vz = (l1 - s_xx) / nrm
        out4[0] = vx
        out4[1] = vz
        out4[2] = math.sqrt(max(l1, 0.0) / l2) if l1 > 1e-12 else 0.0
        out4[3] = l1

    # -------------------------------------------------------------------------
    # Public Query & Unit-Test Hooks (L9374-9586)
    # -------------------------------------------------------------------------

    def getLatestResult(self) -> Any:
        """Lock-free read of the latest published ``BackgroundReferenceResult``."""
        return self.liveResult

    def getCurrentRc(self) -> int:
        return int(self.currentRc)

    def getCurrentMountEpoch(self) -> int:
        return int(self.currentMountEpoch)

    def getSnapshot(self) -> Any:
        res = self.liveResult
        raw_frames = _get_atomic_int(self.writeCommitSeq) - _get_atomic_int(
            self.validFloorSeq
        )
        frames = 0 if raw_frames < 0 else (self.MAX_WIN if raw_frames > self.MAX_WIN else raw_frames)
        obs_slots = 0
        green_edges = 0
        mount_obs = 0
        if res.valid:
            for k in range(self.NUM_IMUS):
                if (
                    self.isSlotActiveForTopology(
                        k, res.topologyMode6T, res.hasLeftArm, res.hasRightArm
                    )
                    and int(res.obsState[k]) > 0
                ):
                    obs_slots += 1
            for e in range(self.NUM_EDGES_TOTAL):
                if (
                    self.isEdgeActiveForTopology(
                        e, res.topologyMode6T, res.hasLeftArm, res.hasRightArm
                    )
                    and bool(res.slipCleanBg[e])
                    and float(res.minEigBg[e]) >= self.GREEN_MIN_EIG_BG
                ):
                    green_edges += 1
            for k in range(self.MOUNT_SLOTS):
                if not (res.topologyMode6T and k == 1) and float(res.mountFisher[k]) > 0.0:
                    mount_obs += 1
        snap_cls = getattr(
            type(self), "BackgroundReferenceSnapshot", BackgroundReferenceSnapshot
        )
        return snap_cls(
            enabled=bool(self.enabled),
            running=_get_atomic_bool(self.workerRunning),
            buffersAllocated=(self.arena is not None),
            allocatedBytes=int(self.totalAllocatedBytes()),
            valid=bool(res.valid),
            solveSeq=int(res.solveSeq),
            solvesCompleted=int(self.solvesCompleted),
            solvesSkippedIdle=int(self.solvesSkippedIdle),
            solvesAborted=int(self.solvesAborted),
            lastSolveCpuMs=float(self.lastSolveCpuMs),
            lastSolveWallMs=float(self.lastSolveWallMs),
            lastDutyCycle=float(self.lastDutyCycle),
            ringFrames=int(frames),
            ringSeconds=float(frames) * 0.02,
            lastPubLagSec=float(self.lastPubLagSec),
            rc=int(self.currentRc),
            mountEpoch=int(self.currentMountEpoch),
            obsSlots=int(obs_slots),
            greenStrapEdges=int(green_edges),
            mountObservedSlots=int(mount_obs),
        )

    def getPacer(self) -> CooperativePacer:
        return self.pacer

    def getSolveEpoch(self) -> Any:
        return self.solveEpoch

    def getLastDiagSummary(self) -> Any:
        diag_cls = getattr(type(self), "DiagSummary", DiagSummary)
        return diag_cls(
            segmentsSolved=int(self.diagSegmentsSolved),
            yawChainsSmoothed=int(self.diagYawChainsSmoothed),
            armFixBActiveMask=int(self.diagArmFixBActiveMask),
            slipCount=int(self.diagSlipCount),
            bumpCount=int(self.diagBumpCount),
            exitingStrapFrames=int(self.diagExitingStrapFrames),
            abortedByOverwrite=bool(self.diagAbortedByOverwrite),
            abortedByEpoch=bool(self.diagAbortedByEpoch),
        )

    def getRingWriteCommitSeqForTest(self) -> int:
        return _get_atomic_int(self.writeCommitSeq)

    def getCausalStandHmdYForTest(self) -> float:
        return float(self.causalStandHmdY)

    def readRingAccForTest(self, seq: int, slot: int, out3: Any) -> bool:
        a = self.arena
        if a is None:
            return False
        seq_i = int(seq)
        slot_i = int(slot)
        if (
            seq_i < _get_atomic_int(self.validFloorSeq)
            or seq_i >= _get_atomic_int(self.writeCommitSeq)
            or not (0 <= slot_i < self.NUM_IMUS)
        ):
            return False
        off = self.ringIdx(seq_i) * 27 + slot_i * 3
        out3[0] = float(a.ringImuAcc[off + 0])
        out3[1] = float(a.ringImuAcc[off + 1])
        out3[2] = float(a.ringImuAcc[off + 2])
        return True

    def readAaYForTest(self, channel: int) -> float:
        a = self.arena
        if a is None:
            return float("nan")
        return float(a.aaY[int(channel)])

    def runZpSvf4AndD2ForTest(
        self,
        tSec: Any,
        x: Any,
        fcHz: float = SVF4_FC_HZ,
        gapResetS: float = GAP_RESET_S,
        outY: Any = None,
        outD2: Any = None,
    ) -> bool:
        n = len(tSec)
        if (
            n <= 0
            or n > self.MAX_WIN
            or len(x) < n
            or outY is None
            or outD2 is None
            or len(outY) < n
            or len(outD2) < n
        ):
            return False
        self.ensureBuffersAllocated()
        a = self.arena
        if a is None:
            return False
        _copy_slice(tSec, 0, a.ringTSec, 0, n)
        _copy_slice(x, 0, a.filtFwd, 0, n)
        _set_atomic_int(self, "validFloorSeq", 0)
        _set_atomic_int(self, "writeStartSeq", n)
        _set_atomic_int(self, "writeCommitSeq", n)
        dt_med = self.estimateSegDtMed(a, 0, n)
        epoch = _get_atomic_int(self.solveEpoch)
        if not self.zpSvf41ChPaced(
            a, 0, n, dt_med, float(fcHz), float(gapResetS), epoch, False, 0
        ):
            return False
        self.centralD2NonUniform1Ch(a, 0, n, float(gapResetS))
        _copy_slice(a.filtFwd, 0, outY, 0, n)
        _copy_slice(a.filtXExt, 0, outD2, 0, n)
        return True

    def runStreamTrackerToCacheForTest(
        self,
        tSec: Any,
        accFlat3: Any,
        q3Flat: Any,
        slot: int,
        outCache12: Any,
    ) -> int:
        n = len(tSec)
        slot_i = int(slot)
        if n <= 0 or n > self.MAX_WIN or not (0 <= slot_i < self.NUM_IMUS):
            return -1
        n_cache = (n + 1) >> 1
        if (
            len(accFlat3) < n * 3
            or len(q3Flat) < n * 3
            or len(outCache12) < n_cache * 12
        ):
            return -1
        self.ensureBuffersAllocated()
        a = self.arena
        if a is None:
            return -1
        slot_off = slot_i * 3
        _copy_slice(tSec, 0, a.ringTSec, 0, n)
        if isinstance(a.ringImuAcc, np.ndarray) and isinstance(a.ringImuQ3, np.ndarray):
            acc_v = np.asarray(accFlat3[: n * 3], dtype=np.float32).reshape((n, 3))
            q3_v = np.asarray(q3Flat[: n * 3], dtype=np.float32).reshape((n, 3))
            a.ringImuAcc[: n * 27].reshape((n, 27))[:, slot_off : slot_off + 3] = acc_v
            a.ringImuQ3[: n * 27].reshape((n, 27))[:, slot_off : slot_off + 3] = q3_v
        else:
            for i in range(n):
                base = i * 27 + slot_off
                i3 = i * 3
                a.ringImuAcc[base + 0] = np.float32(accFlat3[i3 + 0])
                a.ringImuAcc[base + 1] = np.float32(accFlat3[i3 + 1])
                a.ringImuAcc[base + 2] = np.float32(accFlat3[i3 + 2])
                a.ringImuQ3[base + 0] = np.float32(q3Flat[i3 + 0])
                a.ringImuQ3[base + 1] = np.float32(q3Flat[i3 + 1])
                a.ringImuQ3[base + 2] = np.float32(q3Flat[i3 + 2])
        _set_atomic_int(self, "validFloorSeq", 0)
        _set_atomic_int(self, "writeStartSeq", n)
        _set_atomic_int(self, "writeCommitSeq", n)
        dt_med = self.estimateSegDtMed(a, 0, n)
        epoch = _get_atomic_int(self.solveEpoch)
        self.curSolveEpoch = epoch
        self.curSolveStartSeq = 0
        self.curSolvePaced = False
        if not self.streamTrackerToCache(
            a, 0, n, dt_med, slot_i, a.trkBufA, epoch, False, 0
        ):
            return -1
        _copy_slice(a.trkBufA, 0, outCache12, 0, n_cache * 12)
        return n_cache

    def copyYawPriorForTest(self, outMu9: Any, outL81: Any) -> bool:
        with self.arenaLock:
            if not self.yawPriorValid:
                return False
            _copy_slice(self.yawPriorMu, 0, outMu9, 0, self.NUM_IMUS)
            _copy_slice(self.yawPriorL, 0, outL81, 0, 81)
            return True

    def copyStrapPriorForTest(
        self, edgeIdx: int, outG36: Any, outRhs6: Any
    ) -> bool:
        e_idx = int(edgeIdx)
        with self.arenaLock:
            a = self.arena
            if a is None:
                return False
            if not self.strapPriorHasData or not (0 <= e_idx < self.NUM_EDGES_TOTAL):
                return False
            _copy_slice(a.gPrior, e_idx * 36, outG36, 0, 36)
            _copy_slice(a.rhsPrior, e_idx * 6, outRhs6, 0, 6)
            return True

    def copyMountPriorForTest(self, outC7: Any, outS7: Any, outF7: Any) -> None:
        with self.arenaLock:
            _copy_slice(self.mountPriorC, 0, outC7, 0, self.MOUNT_SLOTS)
            _copy_slice(self.mountPriorS, 0, outS7, 0, self.MOUNT_SLOTS)
            _copy_slice(self.mountPriorF, 0, outF7, 0, self.MOUNT_SLOTS)

    def copyCalEdgePriorForTest(self, outYaw9: Any, outLocked9: Any) -> int:
        with self.arenaLock:
            slot = int(self.calPriorLastSlot)
            if (
                not (0 <= slot < self.CAL_PRIOR_HIST_CAP)
                or int(self.calPriorRc[slot]) < 0
            ):
                _fill_buf(outYaw9, 0.0)
                _fill_buf(outLocked9, False)
                return -1
            off = slot * self.NUM_EDGES_TOTAL
            _copy_slice(self.calPriorEdgeYaw, off, outYaw9, 0, self.NUM_EDGES_TOTAL)
            _copy_slice(
                self.calPriorEdgeLocked, off, outLocked9, 0, self.NUM_EDGES_TOTAL
            )
            return int(self.calPriorRc[slot])

    def copyCalEdgePriorForRcForTest(
        self, targetRc: int, outYaw9: Any, outLocked9: Any
    ) -> bool:
        with self.arenaLock:
            slot = int(self.findCalPriorSlot(self.calPriorRc, int(targetRc)))
            if slot < 0:
                _fill_buf(outYaw9, 0.0)
                _fill_buf(outLocked9, False)
                return False
            off = slot * self.NUM_EDGES_TOTAL
            _copy_slice(self.calPriorEdgeYaw, off, outYaw9, 0, self.NUM_EDGES_TOTAL)
            _copy_slice(
                self.calPriorEdgeLocked, off, outLocked9, 0, self.NUM_EDGES_TOTAL
            )
            return True

    def getLastExitedTSecForTest(self) -> float:
        with self.arenaLock:
            return float(self.lastExitedTSec)

    def forceRingSeqForTest(
        self, writeStart: int, writeCommit: int, validFloor: int
    ) -> None:
        _set_atomic_int(self, "validFloorSeq", validFloor)
        _set_atomic_int(self, "writeStartSeq", writeStart)
        _set_atomic_int(self, "writeCommitSeq", writeCommit)

    def copyUNomForTest(self, edgeIdx: int, out6: Any) -> None:
        e_idx = int(edgeIdx)
        if not (0 <= e_idx < self.NUM_EDGES_TOTAL) or len(out6) < 6:
            return
        _copy_slice(self.uNom, e_idx * 6, out6, 0, 6)

# ===========================================================================
# Section from s1_types_arena_lifecycle.py
# ===========================================================================


NUM_IMUS: int = 9

NUM_EDGES_TOTAL: int = 9

MOUNT_SLOTS: int = 7

EDGE_HIP_CHEST_DIRECT: int = 8

CAL_PRIOR_HIST_CAP: int = 8

OBS_UNOBSERVABLE: int = 0

OBS_BRIDGED: int = 1

OBS_OBSERVED: int = 2

MAX_ARENA_BYTES: int = 6_815_744  # 6.50 MiB hard ceiling

RING_CAP: int = 16_384

RING_MASK: int = RING_CAP - 1

GUARD_SLOTS: int = 64

MAX_WIN: int = 15_000

MAX_CACHE: int = 7_500

MAX_GRID: int = 610

MAX_PAD: int = 128

MAX_SEGS: int = 8

RESET_RING_CAP: int = 32

HUBER_CAP: int = 256

SORT_BUF_CAP: int = 256

ARM_HMM_K: int = 180

ARM_HMM_MAX_BINS: int = 46

AA_CHANNELS: int = 70

STRIDE_S: float = 30.0

LAG_NOMINAL_S: float = 15.0

DEFAULT_HEAD_SHIFT: float = 0.08

DEFAULT_NECK_LENGTH: float = 0.145

DEFAULT_CHEST_HEAD_U: tuple[float, float, float] = (0.0, 0.30, 0.0)

GRID_OBS_STRIDE: int = 30

GOBS_DNET: int = 0

GOBS_INFE: int = 9

GOBS_RE: int = 18

GOBS_DCH: int = 27

GOBS_INFCH: int = 28

GOBS_RCH: int = 29

GRID_LOCW_STRIDE: int = 10

GRID_LF_STRIDE: int = 45

GRID_VEC64_STRIDE: int = 36

GRID_DIAG32_STRIDE: int = 58

GRID_BYTE_STRIDE: int = 20

class _AtomicLong:
    """Thread-safe 64-bit integer counter matching java.util.concurrent.atomic.AtomicLong."""

    __slots__ = ("_lock", "_value")

    def __init__(self, initial: int = 0) -> None:
        self._lock = threading.Lock()
        self._value: int = int(initial)

    def get(self) -> int:
        return self._value

    def set(self, value: int) -> None:
        with self._lock:
            self._value = int(value)

    def incrementAndGet(self) -> int:
        with self._lock:
            self._value += 1
            return self._value

    def addAndGet(self, delta: int) -> int:
        with self._lock:
            self._value += int(delta)
            return self._value

    def compareAndSet(self, expect: int, update: int) -> bool:
        with self._lock:
            if self._value == expect:
                self._value = int(update)
                return True
            return False

class _AtomicInt:
    """Thread-safe 32-bit integer counter matching java.util.concurrent.atomic.AtomicInteger."""

    __slots__ = ("_lock", "_value")

    def __init__(self, initial: int = 0) -> None:
        self._lock = threading.Lock()
        self._value: int = int(initial)

    def get(self) -> int:
        return self._value

    def set(self, value: int) -> None:
        with self._lock:
            self._value = int(value)

    def incrementAndGet(self) -> int:
        with self._lock:
            self._value += 1
            return self._value

    def compareAndSet(self, expect: int, update: int) -> bool:
        with self._lock:
            if self._value == expect:
                self._value = int(update)
                return True
            return False

class _AtomicBoolean:
    """Thread-safe boolean flag matching java.util.concurrent.atomic.AtomicBoolean."""

    __slots__ = ("_lock", "_value")

    def __init__(self, initial: bool = False) -> None:
        self._lock = threading.Lock()
        self._value: bool = bool(initial)

    def get(self) -> bool:
        with self._lock:
            return self._value

    def set(self, value: bool) -> None:
        with self._lock:
            self._value = bool(value)

    def compareAndSet(self, expect: bool, update: bool) -> bool:
        with self._lock:
            if self._value is bool(expect):
                self._value = bool(update)
                return True
            return False

class ResetType(Enum):
    """Reset event categories preserving pure-yaw continuity vs full/mounting hard splits."""

    START = 0
    YAW = 1
    MOUNTING = 2
    FULL = 3
    RECENTER = 4
    STRAP_SLIP = 5
    MOUNTING_ONLY = 6

    @property
    def code(self) -> int:
        return int(self.value)

class BackgroundReferenceResult:
    """Pre-allocated double-buffered publication snapshot consumed lock-free by live modules."""

    def __init__(self) -> None:
        self.valid: bool = False
        self.solveSeq: int = 0
        self.rc: int = 0
        self.mountEpoch: int = 0
        self.tPubSec: float = 0.0
        self.tSolveSec: float = 0.0
        self.topologyMode6T: bool = False
        self.hasLeftArm: bool = False
        self.hasRightArm: bool = False

        # Smoothed heading yaw correction at tPubSec (deg, left-multiplied R_y(+psi))
        self.psiBgDeg: np.ndarray = np.zeros(NUM_IMUS, dtype=np.float64)
        # Exact 9x9 smoothed information matrix at tPubSec (rad^-2, row-major)
        self.lsPub9x9: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        # Marginal smoothed 1-sigma heading uncertainty at tPubSec (deg)
        self.sigmaBgDeg: np.ndarray = np.full(NUM_IMUS, 90.0, dtype=np.float64)
        # Per-slot observability state (0=UNOBSERVABLE, 1=BRIDGED, 2=OBSERVED)
        self.obsState: np.ndarray = np.zeros(NUM_IMUS, dtype=np.int32)

        # 3D strap lever arms in raw unmounted r_adj frame (9 edges x [up3, uc3] m)
        self.uBg: np.ndarray = np.zeros((NUM_EDGES_TOTAL, 6), dtype=np.float64)
        # Total 6x6 strap Gram matrix per edge (9 x 36, row-major, raw r_adj frame)
        self.gBg: np.ndarray = np.zeros((NUM_EDGES_TOTAL, 36), dtype=np.float64)
        # Total 6-DOF unbiased strap normal-equation RHS per edge (9 x 6, raw r_adj frame)
        self.rhsBg: np.ndarray = np.zeros((NUM_EDGES_TOTAL, 6), dtype=np.float64)
        # True iff rhsBg contains valid unbiased data normal-equation RHS for direct Bayesian fusion
        self.hasRhsBg: np.ndarray = np.zeros(NUM_EDGES_TOTAL, dtype=np.bool_)
        # Minimum eigenvalue of total 6x6 Gram matrix per edge (GREEN requires >= 12.0)
        self.minEigBg: np.ndarray = np.zeros(NUM_EDGES_TOTAL, dtype=np.float64)
        # True iff no strap slip was detected on parent or child of edge e in this window
        self.slipCleanBg: np.ndarray = np.zeros(NUM_EDGES_TOTAL, dtype=np.bool_)

        # Mounting yaw offsets for body/leg slots 0..6 (deg, right-multiplied R_y(-m))
        self.mBgDeg: np.ndarray = np.zeros(MOUNT_SLOTS, dtype=np.float64)
        # Circular Fisher information for body/leg slots 0..6 (rad^-2; <= 0 means no pull)
        self.mountFisher: np.ndarray = np.zeros(MOUNT_SLOTS, dtype=np.float64)

        # Per-arm VR controller circular-HMM active bitmask at tPubSec (bit 0 = L_UA, bit 1 = R_UA)
        self.armCtrlActiveMask: int = 0
        # Per-arm estimated effective forearm+grip length d_eff (m; index 0 = L_UA, 1 = R_UA)
        self.armCtrlDeffM: np.ndarray = np.zeros(2, dtype=np.float32)
        # Per-arm circular-HMM local posterior 1-sigma uncertainty at tPubSec (deg)
        self.armCtrlSigmaDeg: np.ndarray = np.full(2, 90.0, dtype=np.float32)

    def clear(self) -> None:
        self.valid = False
        self.solveSeq = 0
        self.rc = 0
        self.mountEpoch = 0
        self.tPubSec = 0.0
        self.tSolveSec = 0.0
        self.topologyMode6T = False
        self.hasLeftArm = False
        self.hasRightArm = False
        self.psiBgDeg.fill(0.0)
        self.lsPub9x9.fill(0.0)
        self.sigmaBgDeg.fill(90.0)
        self.obsState.fill(OBS_UNOBSERVABLE)
        self.uBg.fill(0.0)
        self.gBg.fill(0.0)
        self.rhsBg.fill(0.0)
        self.hasRhsBg.fill(False)
        self.minEigBg.fill(0.0)
        self.slipCleanBg.fill(False)
        self.mBgDeg.fill(0.0)
        self.mountFisher.fill(0.0)
        self.armCtrlActiveMask = 0
        self.armCtrlDeffM.fill(0.0)
        self.armCtrlSigmaDeg.fill(90.0)

    def copyFrom(self, src: BackgroundReferenceResult) -> None:
        self.valid = src.valid
        self.solveSeq = src.solveSeq
        self.rc = src.rc
        self.mountEpoch = src.mountEpoch
        self.tPubSec = src.tPubSec
        self.tSolveSec = src.tSolveSec
        self.topologyMode6T = src.topologyMode6T
        self.hasLeftArm = src.hasLeftArm
        self.hasRightArm = src.hasRightArm
        np.copyto(self.psiBgDeg, src.psiBgDeg)
        np.copyto(self.lsPub9x9, src.lsPub9x9)
        np.copyto(self.sigmaBgDeg, src.sigmaBgDeg)
        np.copyto(self.obsState, src.obsState)
        np.copyto(self.uBg, src.uBg)
        np.copyto(self.gBg, src.gBg)
        np.copyto(self.rhsBg, src.rhsBg)
        np.copyto(self.hasRhsBg, src.hasRhsBg)
        np.copyto(self.minEigBg, src.minEigBg)
        np.copyto(self.slipCleanBg, src.slipCleanBg)
        np.copyto(self.mBgDeg, src.mBgDeg)
        np.copyto(self.mountFisher, src.mountFisher)
        self.armCtrlActiveMask = src.armCtrlActiveMask
        np.copyto(self.armCtrlDeffM, src.armCtrlDeffM)
        np.copyto(self.armCtrlSigmaDeg, src.armCtrlSigmaDeg)

    def approxBytes(self) -> int:
        return (
            NUM_IMUS * 8
            + NUM_IMUS * NUM_IMUS * 8
            + NUM_IMUS * 8
            + NUM_IMUS * 4
            + NUM_EDGES_TOTAL * (6 * 8 + 36 * 8 + 6 * 8 + 1 + 8 + 1)
            + MOUNT_SLOTS * 16
            + 20
        )

@dataclass
class BackgroundReferenceSnapshot:
    """Lightweight telemetry snapshot for status API and diagnostics."""

    enabled: bool
    running: bool
    buffersAllocated: bool
    allocatedBytes: int
    valid: bool
    solveSeq: int
    solvesCompleted: int
    solvesSkippedIdle: int
    solvesAborted: int
    lastSolveCpuMs: float
    lastSolveWallMs: float
    lastDutyCycle: float
    ringFrames: int
    ringSeconds: float
    lastPubLagSec: float
    rc: int
    mountEpoch: int
    obsSlots: int
    greenStrapEdges: int
    mountObservedSlots: int

@dataclass
class DiagSummary:
    """Internal solver diagnostic summary for unit test verification."""

    segmentsSolved: int
    yawChainsSmoothed: int
    armFixBActiveMask: int
    slipCount: int
    bumpCount: int
    exitingStrapFrames: int
    abortedByOverwrite: bool
    abortedByEpoch: bool

class _Arena:
    """Single lazily allocated primitive arena (<= 6.50 MiB total, zero object arrays).

    Allocated on first active ingest and released cleanly on shutdown() or disable.
    """

    def __init__(self) -> None:
        # Lock-free SPSC ring (RING_CAP = 16,384, 280 B/frame = 4,587,520 B)
        self.ringTSec: np.ndarray = np.zeros(RING_CAP, dtype=np.float64)
        self.ringImuQ3: np.ndarray = np.zeros(RING_CAP * 27, dtype=np.float32)
        self.ringImuAcc: np.ndarray = np.zeros(RING_CAP * 27, dtype=np.float32)
        self.ringHmdPos: np.ndarray = np.zeros(RING_CAP * 3, dtype=np.float32)
        self.ringHmdQ3: np.ndarray = np.zeros(RING_CAP * 3, dtype=np.float32)
        self.ringHandPos: np.ndarray = np.zeros(RING_CAP * 6, dtype=np.float32)
        self.ringRc: np.ndarray = np.zeros(RING_CAP, dtype=np.int32)
        self.ringFlags: np.ndarray = np.zeros(RING_CAP, dtype=np.int32)

        # Per-window frame metadata & quantized zp4 up-vectors (225,000 B)
        self.segFlags: np.ndarray = np.zeros(MAX_WIN, dtype=np.uint8)
        self.segUpY7: np.ndarray = np.zeros(MAX_WIN * MOUNT_SLOTS, dtype=np.int16)

        # Zero-alloc 1-channel zero-phase filter buffers (366,144 B)
        self.filtTExt: np.ndarray = np.zeros(MAX_WIN + 2 * MAX_PAD, dtype=np.float64)
        self.filtXExt: np.ndarray = np.zeros(MAX_WIN + 2 * MAX_PAD, dtype=np.float64)
        self.filtFwd: np.ndarray = np.zeros(MAX_WIN + 2 * MAX_PAD, dtype=np.float64)

        # Streaming 25 Hz 2-tracker edge-pair cache + HMD ah_f (810,000 B; reused by Fix B & Mount)
        self.trkBufA: np.ndarray = np.zeros(MAX_CACHE * 12, dtype=np.float32)
        self.trkBufB: np.ndarray = np.zeros(MAX_CACHE * 12, dtype=np.float32)
        self.hmdAhf: np.ndarray = np.zeros(MAX_CACHE * 3, dtype=np.float32)

        # 0.5 s grid arrays covering all segments in window (MAX_GRID = 610, 749,080 B)
        self.gridTG: np.ndarray = np.zeros(MAX_GRID, dtype=np.float64)
        self.gridObs: np.ndarray = np.zeros(MAX_GRID * GRID_OBS_STRIDE, dtype=np.float64)
        self.gridLocW: np.ndarray = np.zeros(MAX_GRID * GRID_LOCW_STRIDE, dtype=np.float64)
        self.gridLf: np.ndarray = np.zeros(MAX_GRID * GRID_LF_STRIDE, dtype=np.float64)
        self.gridVec64: np.ndarray = np.zeros(MAX_GRID * GRID_VEC64_STRIDE, dtype=np.float64)
        self.gridDiag32: np.ndarray = np.zeros(MAX_GRID * GRID_DIAG32_STRIDE, dtype=np.float32)
        self.gridByte: np.ndarray = np.zeros(MAX_GRID * GRID_BYTE_STRIDE, dtype=np.uint8)

        # Pose-thread 12 Hz Butterworth AA LPF state (70 scalar channels + 10 hemisphere prev quats)
        self.aaY: np.ndarray = np.zeros(AA_CHANNELS, dtype=np.float64)
        self.aaV: np.ndarray = np.zeros(AA_CHANNELS, dtype=np.float64)
        self.aaPrevX: np.ndarray = np.zeros(AA_CHANNELS, dtype=np.float64)
        self.aaPrevQ: np.ndarray = np.zeros(10 * 4, dtype=np.float64)

        # Zero-alloc Huber 2D alignment scratch (11,264 B)
        self.huberTx: np.ndarray = np.zeros(HUBER_CAP, dtype=np.float64)
        self.huberTz: np.ndarray = np.zeros(HUBER_CAP, dtype=np.float64)
        self.huberSx: np.ndarray = np.zeros(HUBER_CAP, dtype=np.float64)
        self.huberSz: np.ndarray = np.zeros(HUBER_CAP, dtype=np.float64)
        self.huberW: np.ndarray = np.zeros(HUBER_CAP, dtype=np.float64)
        self.huberActIdx: np.ndarray = np.zeros(HUBER_CAP, dtype=np.int32)

        # Zero-alloc 9x9 and 6x6 linear algebra scratch
        self.mat9A: np.ndarray = np.zeros(81, dtype=np.float64)
        self.mat9B: np.ndarray = np.zeros(81, dtype=np.float64)
        self.mat9C: np.ndarray = np.zeros(81, dtype=np.float64)
        self.mat9D: np.ndarray = np.zeros(81, dtype=np.float64)
        self.mat9E: np.ndarray = np.zeros(81, dtype=np.float64)
        self.mat9F: np.ndarray = np.zeros(81, dtype=np.float64)
        self.mat9G: np.ndarray = np.zeros(81, dtype=np.float64)
        self.mat9H: np.ndarray = np.zeros(81, dtype=np.float64)
        self.vec9A: np.ndarray = np.zeros(9, dtype=np.float64)
        self.vec9B: np.ndarray = np.zeros(9, dtype=np.float64)
        self.vec9C: np.ndarray = np.zeros(9, dtype=np.float64)
        self.vec9D: np.ndarray = np.zeros(9, dtype=np.float64)
        self.vec9E: np.ndarray = np.zeros(9, dtype=np.float64)
        self.vec9F: np.ndarray = np.zeros(9, dtype=np.float64)
        self.vec9G: np.ndarray = np.zeros(9, dtype=np.float64)
        self.vec9H: np.ndarray = np.zeros(9, dtype=np.float64)
        self.vec9I: np.ndarray = np.zeros(9, dtype=np.float64)
        self.vec9J: np.ndarray = np.zeros(9, dtype=np.float64)
        self.mat6A: np.ndarray = np.zeros(36, dtype=np.float64)
        self.mat6B: np.ndarray = np.zeros(36, dtype=np.float64)
        self.mat6C: np.ndarray = np.zeros(36, dtype=np.float64)
        self.mat6D: np.ndarray = np.zeros(36, dtype=np.float64)
        self.vec6A: np.ndarray = np.zeros(6, dtype=np.float64)
        self.vec6B: np.ndarray = np.zeros(6, dtype=np.float64)
        self.vec6C: np.ndarray = np.zeros(6, dtype=np.float64)
        self.vec6D: np.ndarray = np.zeros(6, dtype=np.float64)

        # Strap solver working buffers & persistent exiting-only prior (13,392 B)
        self.uPass0: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 6, dtype=np.float64)
        self.uPass1: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 6, dtype=np.float64)
        self.uChPass0: np.ndarray = np.zeros(3, dtype=np.float64)
        self.uChPass1: np.ndarray = np.zeros(3, dtype=np.float64)
        self.gDataSeg: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 36, dtype=np.float64)
        self.rhsDataSeg: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 6, dtype=np.float64)
        self.gRun: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 36, dtype=np.float64)
        self.rhsRun: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 6, dtype=np.float64)
        self.gExitNext: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 36, dtype=np.float64)
        self.rhsExitNext: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 6, dtype=np.float64)
        self.gPrior: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 36, dtype=np.float64)
        self.rhsPrior: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 6, dtype=np.float64)
        self.segMinEig: np.ndarray = np.zeros(NUM_EDGES_TOTAL, dtype=np.float64)
        self.segSlipFound: np.ndarray = np.zeros(NUM_IMUS, dtype=np.bool_)
        self.calEdgeYaw: np.ndarray = np.zeros(NUM_EDGES_TOTAL, dtype=np.float64)
        self.calEdgeLocked: np.ndarray = np.zeros(NUM_EDGES_TOTAL, dtype=np.bool_)

        # Segment & Fix A chain scratch (MAX_SEGS = 8, ~7.4 KB)
        self.segStartIdx: np.ndarray = np.zeros(MAX_SEGS, dtype=np.int32)
        self.segEndIdx: np.ndarray = np.zeros(MAX_SEGS, dtype=np.int32)
        self.segRc: np.ndarray = np.zeros(MAX_SEGS, dtype=np.int32)
        self.segRstType: np.ndarray = np.zeros(MAX_SEGS, dtype=np.int32)
        self.segAtRcStart: np.ndarray = np.zeros(MAX_SEGS, dtype=np.bool_)
        self.segValid: np.ndarray = np.zeros(MAX_SEGS, dtype=np.bool_)
        self.segGridOff: np.ndarray = np.zeros(MAX_SEGS, dtype=np.int32)
        self.segGridLen: np.ndarray = np.zeros(MAX_SEGS, dtype=np.int32)
        self.segTSess0: np.ndarray = np.zeros(MAX_SEGS, dtype=np.float64)
        self.segTSess1: np.ndarray = np.zeros(MAX_SEGS, dtype=np.float64)
        self.segDtMed: np.ndarray = np.zeros(MAX_SEGS, dtype=np.float64)
        self.chainId: np.ndarray = np.zeros(MAX_SEGS, dtype=np.int32)
        self.chainDhw: np.ndarray = np.zeros(MAX_SEGS * NUM_IMUS, dtype=np.float64)
        self.chainLDiff: np.ndarray = np.zeros(MAX_SEGS * NUM_IMUS, dtype=np.float64)
        self.chainQRob: np.ndarray = np.zeros(MAX_SEGS * NUM_IMUS, dtype=np.float64)
        self.chainMuPre: np.ndarray = np.zeros(MAX_SEGS * NUM_IMUS, dtype=np.float64)
        self.chainLPre: np.ndarray = np.zeros(MAX_SEGS * 81, dtype=np.float64)
        self.chainMuPost: np.ndarray = np.zeros(MAX_SEGS * NUM_IMUS, dtype=np.float64)
        self.chainLPost: np.ndarray = np.zeros(MAX_SEGS * 81, dtype=np.float64)

        # Reference v3.1 circular-HMM exiting priors, solve-local outputs & sort/slip scratch (~4.1 KB)
        self.logPExitArm: np.ndarray = np.zeros(2 * ARM_HMM_K, dtype=np.float64)
        self.armPriorValid: np.ndarray = np.zeros(2, dtype=np.bool_)
        self.armPriorRc: np.ndarray = np.full(2, -1, dtype=np.int32)
        self.armPriorTSec: np.ndarray = np.zeros(2, dtype=np.float64)
        self.armDeffPrev: np.ndarray = np.zeros(2, dtype=np.float64)
        self.armCandValid: np.ndarray = np.zeros(2, dtype=np.bool_)
        self.armCandRc: np.ndarray = np.full(2, -1, dtype=np.int32)
        self.armCandTSec: np.ndarray = np.zeros(2, dtype=np.float64)
        self.armCandDeff: np.ndarray = np.zeros(2, dtype=np.float64)
        self.armOutDeff: np.ndarray = np.zeros(2, dtype=np.float32)
        self.armOutSigmaDeg: np.ndarray = np.zeros(2, dtype=np.float32)
        self.armOutActiveMask: int = 0
        self.sortBuf: np.ndarray = np.zeros(SORT_BUF_CAP, dtype=np.float64)
        self.slipCandIdx: np.ndarray = np.zeros(MAX_GRID, dtype=np.int32)
        self.slipUsed: np.ndarray = np.zeros(MAX_GRID, dtype=np.bool_)

        # ResetEventRing (32 recent reset transitions for exact Fix A Delta_hw, ~5.2 KB)
        self.rstRcOld: np.ndarray = np.zeros(RESET_RING_CAP, dtype=np.int32)
        self.rstRcNew: np.ndarray = np.zeros(RESET_RING_CAP, dtype=np.int32)
        self.rstType: np.ndarray = np.zeros(RESET_RING_CAP, dtype=np.int32)
        self.rstTSec: np.ndarray = np.zeros(RESET_RING_CAP, dtype=np.float64)
        self.rstDeltaHw: np.ndarray = np.zeros(RESET_RING_CAP * NUM_IMUS, dtype=np.float64)
        self.rstLDiff: np.ndarray = np.zeros(RESET_RING_CAP * NUM_IMUS, dtype=np.float64)

        # Atomic solve-local snapshots of persistent priors (1,593 B; freed on releaseBuffers)
        self.snapUseWarmStart: bool = True
        self.snapMountEpoch: int = 0
        self.snapLastExitedTSec: float = -1e9
        self.snapCausalStandHmdY: float = 1.62
        self.snapCausalStandCount: int = 0
        self.snapYawPriorValid: bool = False
        self.snapYawPriorRc: int = -1
        self.snapYawPriorTSec: float = 0.0
        self.snapYawPriorMu: np.ndarray = np.zeros(NUM_IMUS, dtype=np.float64)
        self.snapYawPriorL: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        self.snapMountPriorC: np.ndarray = np.zeros(MOUNT_SLOTS, dtype=np.float64)
        self.snapMountPriorS: np.ndarray = np.zeros(MOUNT_SLOTS, dtype=np.float64)
        self.snapMountPriorF: np.ndarray = np.zeros(MOUNT_SLOTS, dtype=np.float64)
        self.snapCalPriorRc: np.ndarray = np.full(CAL_PRIOR_HIST_CAP, -1, dtype=np.int32)
        self.snapCalPriorWriteIdx: int = 0
        self.snapCalPriorLastSlot: int = -1
        self.snapCalPriorEdgeYaw: np.ndarray = np.zeros(
            CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL, dtype=np.float64
        )
        self.snapCalPriorEdgeLocked: np.ndarray = np.zeros(
            CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL, dtype=np.bool_
        )

    def exactBytes(self) -> int:
        return int(
            sum(
                v.nbytes
                for v in self.__dict__.values()
                if isinstance(v, np.ndarray) and v.base is None
            )
            + 29
        )

class _LifecycleMixin:
    """Constructor, state fields, buffer lifecycle, resets, topology masking, and bone offsets."""

    def __init__(
        self,
        startBackgroundWorker: bool = True,
        pacerBudgetNs: int = CooperativePacer.DEFAULT_BUDGET_NS,
        pacerParkNs: int = CooperativePacer.DEFAULT_PARK_NS,
        pacerCheckStride: int = CooperativePacer.DEFAULT_CHECK_STRIDE,
    ) -> None:
        self.startBackgroundWorker: bool = bool(startBackgroundWorker)
        self.pacerBudgetNs: int = int(pacerBudgetNs)
        self.pacerParkNs: int = int(pacerParkNs)
        self.pacerCheckStride: int = int(pacerCheckStride)

        # Control flags & configuration
        self.enabled: bool = True
        self.pausedForCalibration: bool = False
        self.pausedForTracking: bool = False
        self.hmdStabilizing: bool = False
        self.nominalLagS: float = LAG_NOMINAL_S
        self.solveStrideS: float = STRIDE_S
        self.runMountingPass: bool = True
        self.runArmFixB: bool = True
        self.warmStartEnabled: bool = True
        self.useCalDebias: bool = True

        # Lock-free SPSC ring sequence counters & abort epoch
        self.writeStartSeq: _AtomicLong = _AtomicLong(0)
        self.writeCommitSeq: _AtomicLong = _AtomicLong(0)
        self.validFloorSeq: _AtomicLong = _AtomicLong(0)
        self.solveEpoch: _AtomicLong = _AtomicLong(0)
        self.arenaLock: threading.RLock = threading.RLock()
        self.arena: Optional[_Arena] = None

        # Reset & epoch state (pose-thread owned writes, cross-thread reads)
        self.currentRc: int = 0
        self.currentMountEpoch: int = 0
        self.resetRingWriteIdx: int = 0
        self.resetRingCount: int = 0
        self.pendingRcJump: bool = False
        self.pendingYawDeltaHwCapture: bool = False
        self.pendingResetSlotIdx: int = -1
        self.lastFreshValidMask: int = 0
        self.lastFreshQ4: np.ndarray = np.zeros(NUM_IMUS * 4, dtype=np.float64)
        self.lastFreshAcc3: np.ndarray = np.zeros(NUM_IMUS * 3, dtype=np.float64)
        self.preResetQ4: np.ndarray = np.zeros(NUM_IMUS * 4, dtype=np.float64)
        self.preResetValidMask: int = 0
        self.lastFreshHmdPos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.lastFreshHmdQ4: np.ndarray = np.zeros(4, dtype=np.float64)
        self.hasLastFreshHmd: bool = False
        self.prevRawHmdPos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.prevRawHmdQ4: np.ndarray = np.zeros(4, dtype=np.float64)
        self.hasPrevRawHmd: bool = False
        self.hmdFrozenAccumS: float = 0.0

        self.latestOpticalSlotMask: int = 0
        self.handFreezeStreak: np.ndarray = np.zeros(2, dtype=np.int32)
        self.prevRawHandPos: np.ndarray = np.zeros(6, dtype=np.float64)
        self.hasPrevRawHand: np.ndarray = np.zeros(2, dtype=np.bool_)
        self.prevArmQ4ForFreeze: np.ndarray = np.zeros(8, dtype=np.float64)
        self.hasPrevArmQ4ForFreeze: np.ndarray = np.zeros(2, dtype=np.bool_)
        self.prevHmdPosForFreeze: np.ndarray = np.zeros(3, dtype=np.float64)
        self.hasPrevHmdPosForFreeze: bool = False
        self.prevHandPushNs: int = 0

        # Pose-thread timing & decimation state
        self.firstTickNs: int = 0
        self.prevTickNs: int = 0
        self.lastIngestNs: int = 0
        self.pendingResetTimeSlotIdx: int = -1
        self.pendingResetTimeRc: int = -1
        self.lastPushNs: int = 0
        self.lastWakeNs: int = 0
        self.aaNeedReset: bool = True
        self.lastAaDtC: float = -1.0
        self.cachedCEe: float = 0.0
        self.cachedCEv: float = 0.0
        self.cachedCVe: float = 0.0
        self.cachedCVv: float = 0.0
        self.poolBadBase: bool = False
        self.poolDiscont: bool = False
        self.poolPause: bool = False
        self.lastTopology6T: bool = False
        self.lastHasLeftArm: bool = False
        self.lastHasRightArm: bool = False

        # Cached fallback controller resolution (<= 1 Hz so 200 Hz ingest allocates 0 B/tick)
        self.cachedLeftHand: Optional[Tracker] = None
        self.cachedRightHand: Optional[Tracker] = None
        self.lastCtrlResolveNs: int = 0
        self.ingQ4Scratch: np.ndarray = np.zeros(NUM_IMUS * 4, dtype=np.float64)
        self.ingAccScratch: np.ndarray = np.zeros(NUM_IMUS * 3, dtype=np.float64)
        self.ingFreshScratch: np.ndarray = np.zeros(NUM_IMUS, dtype=np.bool_)
        self.ingHandPosScratch: np.ndarray = np.zeros(6, dtype=np.float64)
        self.ingHmdPosScratch: np.ndarray = np.zeros(3, dtype=np.float64)
        self.ingHmdQ4Scratch: np.ndarray = np.zeros(4, dtype=np.float64)
        self.ingXNow70: np.ndarray = np.zeros(AA_CHANNELS, dtype=np.float64)
        self._aaUk70: np.ndarray = np.empty(AA_CHANNELS, dtype=np.float64)
        self._aaE070: np.ndarray = np.empty(AA_CHANNELS, dtype=np.float64)
        self._aaTmp70: np.ndarray = np.empty(AA_CHANNELS, dtype=np.float64)
        self._ingQ4_9x4: np.ndarray = self.ingQ4Scratch.reshape((NUM_IMUS, 4))
        self._ingAcc_9x3: np.ndarray = self.ingAccScratch.reshape((NUM_IMUS, 3))
        self._lastFreshQ4_9x4: np.ndarray = self.lastFreshQ4.reshape((NUM_IMUS, 4))
        self._xNowQ10: np.ndarray = self.ingXNow70[30:70].reshape((10, 4))
        self._qSqBuf10: np.ndarray = np.empty((10, 4), dtype=np.float64)
        self._hmdPrevPosTuple: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._hmdPrevQ4Tuple: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

        # Skeleton bone geometry & nominal strap priors (updated on skeleton bind)
        self.headShiftM: float = DEFAULT_HEAD_SHIFT
        self.neckLengthM: float = DEFAULT_NECK_LENGTH
        self.boneHipLen: float = 0.041122817
        self.boneWaistLen: float = 0.18464
        self.boneLCh: float = 0.39982
        self.boneUpperLegLen: float = 0.41781
        self.boneLowerLegLen: float = 0.50828
        self.boneHipsWidth: float = 0.26
        self.boneShouldersWidth: float = 0.35
        self.boneShouldersDist: float = 0.08
        self.boneUpperArmLen: float = 0.26
        self.boneLowerArmLen: float = 0.25
        self.expectedBodyHeightM: float = 1.65

        self.uNom: np.ndarray = np.zeros(NUM_EDGES_TOTAL * 6, dtype=np.float64)
        self.uChNom: np.ndarray = np.zeros(3, dtype=np.float64)

        # Persistent cross-window warm-start priors (guarded atomically by arenaLock)
        self.yawPriorValid: bool = False
        self.yawPriorRc: int = -1
        self.yawPriorTSec: float = 0.0
        self.yawPriorMu: np.ndarray = np.zeros(NUM_IMUS, dtype=np.float64)
        self.yawPriorL: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)

        # Solve-local forward exiting yaw prior candidate (single-solve scratch)
        self.yawCandValid: bool = False
        self.yawCandRc: int = -1
        self.yawCandSeg: int = -1
        self.yawCandTSec: float = -1e9
        self.yawCandMu: np.ndarray = np.zeros(NUM_IMUS, dtype=np.float64)
        self.yawCandL: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)

        self.strapPriorHasData: bool = False
        self.calPriorRc: np.ndarray = np.full(CAL_PRIOR_HIST_CAP, -1, dtype=np.int32)
        self.calPriorWriteIdx: int = 0
        self.calPriorLastSlot: int = -1
        self.calPriorEdgeYaw: np.ndarray = np.zeros(
            CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL, dtype=np.float64
        )
        self.calPriorEdgeLocked: np.ndarray = np.zeros(
            CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL, dtype=np.bool_
        )
        self.mountPriorC: np.ndarray = np.zeros(MOUNT_SLOTS, dtype=np.float64)
        self.mountPriorS: np.ndarray = np.zeros(MOUNT_SLOTS, dtype=np.float64)
        self.mountPriorF: np.ndarray = np.zeros(MOUNT_SLOTS, dtype=np.float64)
        self.lastExitedTSec: float = -1e9
        self.causalStandHmdY: float = 1.55
        self.causalStandCount: int = 0

        # Double-buffered publish slots + deterministic causal replay queue
        self.publishLock: threading.RLock = threading.RLock()
        self.publishSlots: tuple[BackgroundReferenceResult, BackgroundReferenceResult] = (
            BackgroundReferenceResult(),
            BackgroundReferenceResult(),
        )
        self.nextPublishSlotIdx: int = 1
        self.liveResult: BackgroundReferenceResult = self.publishSlots[0]

        self.pendingReplayResult: BackgroundReferenceResult = BackgroundReferenceResult()
        self.pendingReplayValid: bool = False
        self.pendingReplayPublishAtNs: int = 0
        self.pendingReplayEpoch: int = 0

        # Optional deterministic test hook invoked right before atomic arenaLock prior commit
        self.onBeforePriorCommitForTest: Optional[Callable[[], None]] = None

        # Worker thread & CooperativePacer state
        self.pacer: CooperativePacer = CooperativePacer(
            self.pacerBudgetNs, self.pacerParkNs, self.pacerCheckStride
        )
        self.workerRunning: _AtomicBoolean = _AtomicBoolean(False)
        self.workerStopRequested: _AtomicBoolean = _AtomicBoolean(False)
        self.workerWakePending: _AtomicBoolean = _AtomicBoolean(False)
        self.workerSeenSchedGen: _AtomicInt = _AtomicInt(-1)
        self.workerThread: Optional[threading.Thread] = None
        self._workerWakeEvent: threading.Event = threading.Event()

        self.solveSeqCounter: int = 0
        self.solvesCompleted: int = 0
        self.solvesSkippedIdle: int = 0
        self.solvesAborted: int = 0
        self.lastSolveCpuMs: float = 0.0
        self.lastSolveWallMs: float = 0.0
        self.lastDutyCycle: float = 0.0
        self.lastPubLagSec: float = 0.0

        # Primitive diagnostic counters (DiagSummary materialized only in getLastDiagSummary)
        self.diagSegmentsSolved: int = 0
        self.diagYawChainsSmoothed: int = 0
        self.diagArmFixBActiveMask: int = 0
        self.diagSlipCount: int = 0
        self.diagBumpCount: int = 0
        self.diagExitingStrapFrames: int = 0
        self.diagAbortedByOverwrite: bool = False
        self.diagAbortedByEpoch: bool = False

        # Current-solve abort tracking state
        self.curSolvePaced: bool = False
        self.curSolveEpoch: int = 0
        self.curSolveStartSeq: int = 0

        # Kotlin init {} block (L759-767)
        self.resetNominalPriorsToDefault()
        for k in range(NUM_IMUS):
            self.lastFreshQ4[k * 4 + 3] = 1.0
            self.preResetQ4[k * 4 + 3] = 1.0
        self.lastFreshHmdQ4[3] = 1.0
        self.prevRawHmdQ4[3] = 1.0

    def __del__(self) -> None:
        try:
            if getattr(self, "workerThread", None) is not None or (
                hasattr(self, "workerRunning") and self.workerRunning.get()
            ):
                self.shutdown()
        except Exception:
            pass

    def _unparkWorker(self) -> None:
        """Signals the background worker thread to wake immediately (LockSupport.unpark analog)."""
        if self.workerThread is not None:
            self._workerWakeEvent.set()

    def resetNominalPriorsToDefault(self) -> None:
        self.updateAnatColdNominalPriors()
        self.uChNom[0] = DEFAULT_CHEST_HEAD_U[0]
        self.uChNom[1] = DEFAULT_CHEST_HEAD_U[1]
        self.uChNom[2] = DEFAULT_CHEST_HEAD_U[2]

    def updateAnatColdNominalPriors(self) -> None:
        # Exact anatomical cold strap priors matching OnlineTrackerPositionEstimator.fillAnatColdPriors
        wh = 0.5 * self.boneHipsWidth
        ws = 0.5 * self.boneShouldersWidth
        lCh = max(0.10, self.boneLCh)
        lWa = max(0.05, self.boneWaistLen)
        lHp = max(0.02, self.boneHipLen)
        lTh = max(0.10, self.boneUpperLegLen)
        lSn = max(0.10, self.boneLowerLegLen)
        lUa = max(0.10, self.boneUpperArmLen)
        uNom = self.uNom
        # E0: HIP -> WAIST
        uNom[0 * 6 + 0] = 0.0
        uNom[0 * 6 + 1] = 0.032
        uNom[0 * 6 + 2] = -0.032
        uNom[0 * 6 + 3] = 0.0
        uNom[0 * 6 + 4] = -0.062
        uNom[0 * 6 + 5] = -0.025
        # E1: WAIST -> CHEST
        uNom[1 * 6 + 0] = 0.0
        uNom[1 * 6 + 1] = 0.5 * lWa
        uNom[1 * 6 + 2] = -0.055
        uNom[1 * 6 + 3] = 0.0
        uNom[1 * 6 + 4] = -0.5 * lCh
        uNom[1 * 6 + 5] = 0.115
        # E2/E3: HIP -> L/R_THIGH
        uNom[2 * 6 + 0] = -0.9 * wh
        uNom[2 * 6 + 1] = -0.065
        uNom[2 * 6 + 2] = -0.105
        uNom[2 * 6 + 3] = -0.015
        uNom[2 * 6 + 4] = 0.65 * lTh
        uNom[2 * 6 + 5] = 0.040
        uNom[3 * 6 + 0] = 0.9 * wh
        uNom[3 * 6 + 1] = -0.065
        uNom[3 * 6 + 2] = -0.105
        uNom[3 * 6 + 3] = 0.015
        uNom[3 * 6 + 4] = 0.65 * lTh
        uNom[3 * 6 + 5] = 0.040
        # E4/E5: L/R_THIGH -> L/R_SHIN
        uNom[4 * 6 + 0] = -0.015
        uNom[4 * 6 + 1] = -0.26 * lTh
        uNom[4 * 6 + 2] = 0.055
        uNom[4 * 6 + 3] = 0.0
        uNom[4 * 6 + 4] = 0.70 * lSn
        uNom[4 * 6 + 5] = -0.045
        uNom[5 * 6 + 0] = 0.015
        uNom[5 * 6 + 1] = -0.26 * lTh
        uNom[5 * 6 + 2] = 0.055
        uNom[5 * 6 + 3] = 0.0
        uNom[5 * 6 + 4] = 0.70 * lSn
        uNom[5 * 6 + 5] = -0.045
        # E6/E7: CHEST -> L/R_UA
        uNom[6 * 6 + 0] = -0.9 * ws
        uNom[6 * 6 + 1] = 0.22 * lCh
        uNom[6 * 6 + 2] = 0.130
        uNom[6 * 6 + 3] = 0.055
        uNom[6 * 6 + 4] = 0.48 * lUa
        uNom[6 * 6 + 5] = -0.025
        uNom[7 * 6 + 0] = 0.9 * ws
        uNom[7 * 6 + 1] = 0.22 * lCh
        uNom[7 * 6 + 2] = 0.130
        uNom[7 * 6 + 3] = -0.055
        uNom[7 * 6 + 4] = 0.48 * lUa
        uNom[7 * 6 + 5] = -0.025
        # E8: HIP -> CHEST direct
        uNom[8 * 6 + 0] = 0.0
        uNom[8 * 6 + 1] = min(0.40, 0.5 * (lHp + lWa))
        uNom[8 * 6 + 2] = -0.080
        uNom[8 * 6 + 3] = 0.0
        uNom[8 * 6 + 4] = -min(0.40, 0.62 * lCh)
        uNom[8 * 6 + 5] = 0.100

    def ensureBuffersAllocated(self) -> bool:
        """Lazily allocates the <= 6.50 MiB primitive arena on first active ingest."""
        if self.arena is not None:
            return True
        with self.arenaLock:
            if self.arena is None:
                self.arena = _Arena()
        return True

    def releaseBuffers(self) -> None:
        """Releases the <= 6.50 MiB primitive arena so GC reclaims 100% when disabled or shut down."""
        self.solveEpoch.incrementAndGet()
        self._unparkWorker()
        with self.arenaLock:
            self.arena = None
            self.writeStartSeq.set(0)
            self.writeCommitSeq.set(0)
            self.validFloorSeq.set(0)
            self.resetRingCount = 0
            self.resetRingWriteIdx = 0
            self.lastIngestNs = 0
            self.pendingResetTimeSlotIdx = -1
            self.pendingResetTimeRc = -1
            self.latestOpticalSlotMask = 0
            self.clearHmdFreezeState()
            self.clearHandFreezeState()
            self.clearPersistentPriorsLocked()
        with self.publishLock:
            self.publishSlots[0].clear()
            self.publishSlots[1].clear()
            self.pendingReplayResult.clear()
            self.pendingReplayValid = False
            self.liveResult = self.publishSlots[0]
            self.nextPublishSlotIdx = 1

    def isBuffersAllocated(self) -> bool:
        return self.arena is not None

    def allocatedArenaBytes(self) -> int:
        """Exact primitive byte count currently held by the lazily allocated arena (0 when released)."""
        a = self.arena
        return a.exactBytes() if a is not None else 0

    def totalAllocatedBytes(self) -> int:
        """Exact primitive byte count of arena + double-buffered publish results (<= 6.50 MiB)."""
        return (
            self.allocatedArenaBytes()
            + self.publishSlots[0].approxBytes()
            + self.publishSlots[1].approxBytes()
            + self.pendingReplayResult.approxBytes()
        )

    def startWorker(self) -> None:
        """Starts the dedicated low-impact daemon worker if startBackgroundWorker is True."""
        if not self.startBackgroundWorker:
            return
        if not self.workerRunning.compareAndSet(False, True):
            return
        self.workerStopRequested.set(False)
        self._workerWakeEvent.clear()
        t = threading.Thread(
            target=self.workerLoop,  # type: ignore[attr-defined]
            name="BackgroundRef-Worker",
            daemon=True,
        )
        self.workerThread = t
        t.start()

    def shutdown(self) -> None:
        """Stops the worker thread cleanly, bumps epoch, and frees the arena."""
        self.workerStopRequested.set(True)
        self.solveEpoch.incrementAndGet()
        t = self.workerThread
        if t is not None:
            self._workerWakeEvent.set()
            if t is not threading.current_thread():
                t.join(timeout=1.0)
            self.workerThread = None
        self.workerRunning.set(False)
        self.releaseBuffers()

    def setEnabledState(self, enable: bool) -> None:
        if self.enabled == enable:
            return
        self.enabled = bool(enable)
        if not self.enabled:
            self.aaNeedReset = True
            self.releaseBuffers()
        else:
            self.aaNeedReset = True
            if self.startBackgroundWorker:
                self.startWorker()

    def setPausedForCalibrationState(self, paused: bool) -> None:
        if self.pausedForCalibration == paused:
            return
        self.pausedForCalibration = bool(paused)
        self.aaNeedReset = True
        self.clearHmdFreezeState()
        if self.pausedForCalibration:
            self.solveEpoch.incrementAndGet()
            self._unparkWorker()
        else:
            self.prevTickNs = 0

    def setPausedForTrackingState(self, paused: bool) -> None:
        if self.pausedForTracking == paused:
            return
        if paused:
            self.onPauseTracking()
        else:
            self.onUnpauseTracking()

    def setHmdStabilizingState(self, stabilizing: bool) -> None:
        if self.hmdStabilizing == stabilizing:
            return
        self.hmdStabilizing = bool(stabilizing)
        self.aaNeedReset = True
        self.clearHmdFreezeState()
        if self.hmdStabilizing:
            self.solveEpoch.incrementAndGet()
            self._unparkWorker()
        else:
            self.prevTickNs = 0

    def onPauseTracking(self) -> None:
        self.pausedForTracking = True
        self.aaNeedReset = True
        self.poolPause = True
        self.clearHmdFreezeState()
        self.clearHandFreezeState()
        self.solveEpoch.incrementAndGet()
        self._unparkWorker()

    def onUnpauseTracking(self) -> None:
        self.pausedForTracking = False
        self.aaNeedReset = True
        self.prevTickNs = 0
        self.clearHmdFreezeState()
        self.clearHandFreezeState()

    def onFullReset(self) -> None:
        """Hard split on full reset: clears yaw, strap, and mounting priors & invalidates live results."""
        oldRc = self.currentRc
        newRc = oldRc + 1
        self.currentRc = newRc
        self.currentMountEpoch += 1
        self.pendingRcJump = True
        self.pendingYawDeltaHwCapture = False
        self.aaNeedReset = True
        self.clearHmdFreezeState()
        self.clearHandFreezeState()
        self.solveEpoch.incrementAndGet()
        self.recordResetEvent(oldRc, newRc, ResetType.FULL, self.currentSimTimeSec())
        self.invalidateLiveResults()
        with self.arenaLock:
            self.clearPersistentPriorsLocked()
        self._unparkWorker()

    def onMountingReset(self, yawResetIncluded: bool = True) -> None:
        """Hard split on mounting reset: clears strap, mounting, and yaw priors & invalidates live results.

        When yawResetIncluded is False (pure manual stock resetMounting / clearMounting, which does
        not reset hardware yawFix), records ResetType.MOUNTING_ONLY so strap/mount/arm priors split
        cleanly without anchoring yaw to zero or baking un-reset drift into calEdgeYaw.
        """
        oldRc = self.currentRc
        newRc = oldRc + 1
        self.currentRc = newRc
        self.currentMountEpoch += 1
        self.pendingRcJump = True
        self.pendingYawDeltaHwCapture = False
        self.aaNeedReset = True
        self.clearHmdFreezeState()
        self.clearHandFreezeState()
        self.solveEpoch.incrementAndGet()
        resetType = ResetType.MOUNTING if yawResetIncluded else ResetType.MOUNTING_ONLY
        self.recordResetEvent(oldRc, newRc, resetType, self.currentSimTimeSec())
        self.invalidateLiveResults()
        with self.arenaLock:
            self.clearPersistentPriorsLocked()
        self._unparkWorker()

    def onYawReset(self) -> None:
        """Pure yaw reset (Reference v3 Fix A): increments rc, invalidates live heading publication
        for the old rc, captures exact Delta_hw on the next fresh frame, and PRESERVES strap
        G_prior and mounting Fisher prior across the same mounting epoch.
        """
        oldRc = self.currentRc
        newRc = oldRc + 1
        self.currentRc = newRc
        self.pendingRcJump = True
        self.aaNeedReset = True
        self.clearHmdFreezeState()
        self.clearHandFreezeState()
        np.copyto(self.preResetQ4, self.lastFreshQ4)
        self.preResetValidMask = self.lastFreshValidMask
        self.solveEpoch.incrementAndGet()
        self.pendingResetSlotIdx = self.recordResetEvent(
            oldRc, newRc, ResetType.YAW, self.currentSimTimeSec()
        )
        self.pendingYawDeltaHwCapture = True
        self.invalidateLiveResults()
        self._unparkWorker()

    def onRecenterShift(self) -> None:
        """Playspace recenter shift: marks filter discontinuity without clearing mounting/strap priors."""
        self.aaNeedReset = True
        self.poolDiscont = True
        self.clearHmdFreezeState()
        self.clearHandFreezeState()
        self.solveEpoch.incrementAndGet()
        self._unparkWorker()

    def onStrapColdReset(self) -> None:
        """Cold strap reset: clears strap priors & invalidates live results while preserving epochs."""
        self.solveEpoch.incrementAndGet()
        self.invalidateLiveResults()
        with self.arenaLock:
            self.strapPriorHasData = False
            a = self.arena
            if a is not None:
                a.gPrior.fill(0.0)
                a.rhsPrior.fill(0.0)
        self._unparkWorker()

    def invalidateLiveResults(self) -> None:
        with self.publishLock:
            self.pendingReplayValid = False
            nextSlot = self.publishSlots[self.nextPublishSlotIdx]
            nextSlot.clear()
            nextSlot.rc = self.currentRc
            nextSlot.mountEpoch = self.currentMountEpoch
            self.liveResult = nextSlot
            self.nextPublishSlotIdx = 1 - self.nextPublishSlotIdx

    def clearHmdFreezeState(self) -> None:
        self.hmdFrozenAccumS = 0.0
        self.hasPrevRawHmd = False

    def clearHandFreezeState(self) -> None:
        self.handFreezeStreak[0] = 0
        self.handFreezeStreak[1] = 0
        self.hasPrevRawHand[0] = False
        self.hasPrevRawHand[1] = False
        self.hasPrevArmQ4ForFreeze[0] = False
        self.hasPrevArmQ4ForFreeze[1] = False
        self.hasPrevHmdPosForFreeze = False
        self.prevHandPushNs = 0

    def clearPersistentPriorsLocked(self) -> None:
        self.yawPriorValid = False
        self.yawPriorRc = -1
        self.yawPriorTSec = 0.0
        self.yawPriorMu.fill(0.0)
        self.yawPriorL.fill(0.0)
        self.strapPriorHasData = False
        self.calPriorRc.fill(-1)
        self.calPriorWriteIdx = 0
        self.calPriorLastSlot = -1
        self.calPriorEdgeYaw.fill(0.0)
        self.calPriorEdgeLocked.fill(False)
        a = self.arena
        if a is not None:
            a.gPrior.fill(0.0)
            a.rhsPrior.fill(0.0)
            a.logPExitArm.fill(0.0)
            a.armPriorValid.fill(False)
            a.armPriorRc.fill(-1)
            a.armPriorTSec.fill(0.0)
            a.armDeffPrev.fill(0.0)
        self.mountPriorC.fill(0.0)
        self.mountPriorS.fill(0.0)
        self.mountPriorF.fill(0.0)
        self.lastExitedTSec = -1e9

    def isEdgeActiveForTopology(
        self,
        e: int,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
    ) -> bool:
        if e == 0 or e == 1:
            return not mode6T
        if e == 6:
            return hasLeftArm
        if e == 7:
            return hasRightArm
        return True

    def isSlotActiveForTopology(
        self,
        k: int,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
    ) -> bool:
        if k == 1:
            return not mode6T
        if k == 7:
            return hasLeftArm
        if k == 8:
            return hasRightArm
        return True

    def findCalPriorSlot(self, rcArr: np.ndarray, targetRc: int) -> int:
        if targetRc < 0:
            return -1
        for i in range(CAL_PRIOR_HIST_CAP):
            if int(rcArr[i]) == targetRc:
                return i
        return -1

    def putCalPriorInSnap(
        self,
        a: _Arena,
        targetRc: int,
        yaw9: np.ndarray,
        locked9: np.ndarray,
    ) -> None:
        if targetRc < 0:
            return
        slot = self.findCalPriorSlot(a.snapCalPriorRc, targetRc)
        if slot < 0:
            slot = a.snapCalPriorWriteIdx % CAL_PRIOR_HIST_CAP
            a.snapCalPriorWriteIdx = (slot + 1) % CAL_PRIOR_HIST_CAP
            a.snapCalPriorRc[slot] = targetRc
        off = slot * NUM_EDGES_TOTAL
        a.snapCalPriorEdgeYaw[off : off + NUM_EDGES_TOTAL] = yaw9[:NUM_EDGES_TOTAL]
        a.snapCalPriorEdgeLocked[off : off + NUM_EDGES_TOTAL] = locked9[:NUM_EDGES_TOTAL]
        a.snapCalPriorLastSlot = slot

    def clearInactiveEdgeBuffers(
        self,
        a: _Arena,
        e: int,
        passIdx: int,
        mOff: int,
        mLen: int,
        uDst: np.ndarray,
    ) -> None:
        uDst[e * 6 : e * 6 + 6] = self.uNom[e * 6 : e * 6 + 6]
        if passIdx == 1:
            a.gDataSeg[e * 36 : e * 36 + 36] = 0.0
            a.rhsDataSeg[e * 6 : e * 6 + 6] = 0.0
            a.gRun[e * 36 : e * 36 + 36] = 0.0
            a.rhsRun[e * 6 : e * 6 + 6] = 0.0
            a.segMinEig[e] = 0.0
            a.calEdgeYaw[e] = 0.0
            a.calEdgeLocked[e] = False
        for lm in range(mLen):
            oOff = (mOff + lm) * GRID_OBS_STRIDE
            a.gridObs[oOff + GOBS_DNET + e] = 0.0
            a.gridObs[oOff + GOBS_INFE + e] = 0.0
            a.gridObs[oOff + GOBS_RE + e] = 0.0

    def getSimTimeSec(self, nowNs: int) -> float:
        """Returns elapsed session time in seconds on the exact same clock as tPubSec."""
        t0 = self.firstTickNs
        return (nowNs - t0) * 1e-9 if (t0 != 0 and nowNs >= t0) else 0.0

    def currentSimTimeSec(self) -> float:
        t0 = self.firstTickNs
        tp = self.lastIngestNs
        return (tp - t0) * 1e-9 if (t0 != 0 and tp >= t0) else 0.0

    def recordResetEvent(self, oldRc: int, newRc: int, type: ResetType, tSec: float) -> int:
        # Pre-allocation (cold-start / disabled-period) resets have zero prior samples to split
        # and no valid session clock; buffering them would fabricate a frame-0 ResetType.FULL
        # zero-drift anchor (isResetAnchor=true) and bake pre-existing t=0 drift into calEdgeYaw.
        # Once arena != None during an active session, lastIngestNs + pendingResetTimeSlotIdx +
        # resetRingWriteIdx record every reset cleanly across pauses and calibrations.
        a = self.arena
        if a is None:
            return -1
        wr = self.resetRingWriteIdx
        slot = wr & (RESET_RING_CAP - 1)
        a.rstRcOld[slot] = oldRc
        a.rstRcNew[slot] = newRc
        a.rstType[slot] = type.code
        a.rstTSec[slot] = tSec
        base = slot * NUM_IMUS
        for k in range(NUM_IMUS):
            a.rstDeltaHw[base + k] = 0.0
            a.rstLDiff[base + k] = 0.0
        if self.resetRingCount < RESET_RING_CAP:
            self.resetRingCount += 1
        self.resetRingWriteIdx = wr + 1
        self.pendingResetTimeSlotIdx = slot
        self.pendingResetTimeRc = newRc
        return slot

    def setBoneOffsetsFromSkeleton(self, skeleton: HumanSkeleton) -> None:
        """Updates cervical pivot and bone-length priors from HumanSkeleton."""
        hpm = skeleton.humanPoseManager
        self.setBoneOffsets(
            headShift=float(hpm.getOffset(SkeletonConfigOffsets.HEAD)),
            neckLength=float(hpm.getOffset(SkeletonConfigOffsets.NECK)),
            upperChestLen=float(hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST)),
            chestLen=float(hpm.getOffset(SkeletonConfigOffsets.CHEST)),
            waistLen=float(hpm.getOffset(SkeletonConfigOffsets.WAIST)),
            hipLen=float(hpm.getOffset(SkeletonConfigOffsets.HIP)),
            hipsWidth=float(hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH)),
            upperLegLen=float(hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG)),
            lowerLegLen=float(hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG)),
            shouldersWidth=float(hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH)),
            shouldersDistance=float(hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE)),
            upperArmLen=float(hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM)),
            lowerArmLen=float(hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM)),
        )

    def setBoneOffsets(
        self,
        headShift: float = DEFAULT_HEAD_SHIFT,
        neckLength: float = DEFAULT_NECK_LENGTH,
        upperChestLen: float = 0.19991,
        chestLen: float = 0.19991,
        waistLen: float = 0.18464,
        hipLen: float = 0.041122817,
        hipsWidth: float = 0.26,
        upperLegLen: float = 0.41781,
        lowerLegLen: float = 0.50828,
        shouldersWidth: float = 0.35,
        shouldersDistance: float = 0.08,
        upperArmLen: float = 0.26,
        lowerArmLen: float = 0.25,
    ) -> None:
        """Direct primitive bone-offset setter for unit tests and replay harnesses."""
        self.headShiftM = max(0.0, float(headShift))
        self.neckLengthM = max(0.0, float(neckLength))
        self.boneHipLen = max(0.02, float(hipLen))
        self.boneWaistLen = max(0.05, float(waistLen))
        self.boneLCh = max(0.10, float(upperChestLen) + float(chestLen))
        self.boneUpperLegLen = max(0.10, float(upperLegLen))
        self.boneLowerLegLen = max(0.10, float(lowerLegLen))
        self.boneHipsWidth = max(0.10, float(hipsWidth))
        self.boneShouldersWidth = max(0.20, float(shouldersWidth))
        self.boneShouldersDist = max(0.02, float(shouldersDistance))
        self.boneUpperArmLen = max(0.12, float(upperArmLen))
        self.boneLowerArmLen = max(0.12, float(lowerArmLen))
        rawHeight = (
            self.boneUpperLegLen
            + self.boneLowerLegLen
            + self.boneHipLen
            + self.boneWaistLen
            + self.boneLCh
            + self.neckLengthM
            + 0.02
        )
        self.expectedBodyHeightM = min(2.20, max(1.10, rawHeight))
        self.updateAnatColdNominalPriors()
        self.uChNom[0] = 0.0
        self.uChNom[1] = max(0.15, 0.75 * self.boneLCh)
        self.uChNom[2] = 0.0

    def liveTracker(self, t: Optional[Tracker]) -> Optional[Tracker]:
        return t if (t is not None and t.status.sendData) else None

# ===========================================================================
# Section from s2_ingest_zp_cache.py
# ===========================================================================


_LOG = logging.getLogger(__name__)

DEG_TO_RAD: float = math.pi / 180.0

RAD_TO_DEG: float = 180.0 / math.pi

Z_BUTTER: float = 0.7071067811865476

HAND_FREEZE_STREAK_STATIC: int = 25   # 0.50 s @ 50 Hz

HAND_FREEZE_STREAK_MOVING: int = 10   # 0.20 s @ 50 Hz while UA or HMD moves

HMD_FROZEN_MIN_S: float = 0.060

GAP_RESET_S: float = 0.15

PUSH_INTERVAL_NS: int = 19_800_000    # ~50.0 Hz decimated SPSC push

DEFAULT_REPLAY_LATENCY_S: float = 0.5

SVF4_FC_HZ: float = 4.2

AA_FC_HZ: float = 12.0

AA_WN: float = 2.0 * math.pi * AA_FC_HZ

AA_SIG: float = Z_BUTTER * AA_WN

AA_WD: float = AA_WN * math.sqrt(1.0 - Z_BUTTER * Z_BUTTER)

AA_INV_WD: float = 1.0 / AA_WD

AA_SIG_OVER_WD: float = AA_SIG / AA_WD

AA_NEG_WN2_OVER_WD: float = -AA_SIG * AA_SIG / AA_WD - AA_WD

RFLAG_NAT_OK: int = 1 << 9

RFLAG_LHAND_OK: int = 1 << 10

RFLAG_RHAND_OK: int = 1 << 11

RFLAG_BAD_BASE: int = 1 << 12

RFLAG_DISCONT: int = 1 << 13

RFLAG_PAUSE: int = 1 << 14

RFLAG_MODE_6T: int = 1 << 15

RFLAG_HAS_L_ARM: int = 1 << 16

RFLAG_HAS_R_ARM: int = 1 << 17

RFLAG_LHAND_FROZEN: int = 1 << 18

RFLAG_RHAND_FROZEN: int = 1 << 19

COM_ACH_OFF: int = 22_500

COM_WHMD_OFF: int = 45_000

COM_SPARE_OFF: int = 52_500

def _get_atomic(obj: Any) -> Any:
    """Read either an atomic wrapper (with `.get()`) or a plain Python scalar."""
    fn = getattr(obj, "get", None)
    return fn() if fn is not None else obj

def _set_atomic(owner: Any, attr: str, value: Any) -> None:
    """Write either an atomic wrapper (with `.set(v)`) or a plain attribute."""
    cur = getattr(owner, attr)
    fn = getattr(cur, "set", None)
    if fn is not None:
        fn(value)
    else:
        setattr(owner, attr, value)

def _cas_atomic_bool(owner: Any, attr: str, expect: bool, update: bool) -> bool:
    """Compare-and-set either an atomic bool wrapper or a plain bool attribute."""
    cur = getattr(owner, attr)
    fn = getattr(cur, "compareAndSet", None)
    if fn is not None:
        return bool(fn(expect, update))
    if bool(cur) == expect:
        setattr(owner, attr, update)
        return True
    return False

def _tracker_send_data(t: Any) -> bool:
    if t is None:
        return False
    st = getattr(t, "status", None)
    if st is None:
        return False
    return bool(getattr(st, "sendData", False))

def _is_external_6dof_optical(t: Any) -> bool:
    return t is not None and bool(getattr(t, "isExternal6DofOpticalFlag", False))

def _is_physical_imu_with_accel(t: Any) -> bool:
    return t is not None and bool(getattr(t, "isPhysicalImuWithAccelFlag", False))

def _hard_packet_age_ms(t: Any) -> float:
    if t is None:
        return 50.0
    fn = getattr(t, "hardPacketAgeMs", None)
    if callable(fn):
        return float(fn())
    return 50.0

def _is_finite_vec3_arr(v: Any, off: int) -> bool:
    if len(v) < off + 3:
        return False
    return (
        math.isfinite(float(v[off]))
        and math.isfinite(float(v[off + 1]))
        and math.isfinite(float(v[off + 2]))
    )

def _is_finite_quat4(q: Any, off: int) -> bool:
    if len(q) < off + 4:
        return False
    q0 = float(q[off])
    q1 = float(q[off + 1])
    q2 = float(q[off + 2])
    q3 = float(q[off + 3])
    n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
    return math.isfinite(n2) and n2 > 1e-24

def _normalize_quat4_into(src: Any, sOff: int, dst: Any, dOff: int) -> None:
    x = float(src[sOff])
    y = float(src[sOff + 1])
    z = float(src[sOff + 2])
    w = float(src[sOff + 3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-12:
        inv = 1.0 / n
        dst[dOff] = x * inv
        dst[dOff + 1] = y * inv
        dst[dOff + 2] = z * inv
        dst[dOff + 3] = w * inv
    else:
        dst[dOff] = 0.0
        dst[dOff + 1] = 0.0
        dst[dOff + 2] = 0.0
        dst[dOff + 3] = 1.0

def _vertical_yaw_rad_from_mat3(r: Any, off: int = 0) -> float:
    s = float(r[off + 2]) - float(r[off + 6])
    c = float(r[off + 0]) + float(r[off + 8])
    return 0.0 if (s * s + c * c) < 1e-12 else math.atan2(s, c)

def _round_pos_int_clamp(val: float, lo: int, hi: int) -> int:
    """Exact mirror of Kotlin positive `Double.roundToInt().coerceIn(lo, hi)`."""
    iv = int(math.floor(val + 0.5))
    if iv < lo:
        return lo
    if iv > hi:
        return hi
    return iv

def _build_banded_2x2_ab(
    c_ee: np.ndarray,
    c_ev: np.ndarray,
    c_ve: np.ndarray,
    c_vv: np.ndarray,
) -> np.ndarray:
    """Build unit-diagonal lower-banded matrix `ab` (4, 2*n) for gap-free 2x2 ZOH recurrence."""
    n = int(c_ee.shape[0]) + 1
    ab = np.zeros((4, 2 * n), dtype=np.float64, order="F")
    ab[0, :] = 1.0
    ab[2, 0 : 2 * n - 2 : 2] = -c_ee
    ab[1, 1 : 2 * n - 1 : 2] = -c_ev
    ab[3, 0 : 2 * n - 2 : 2] = -c_ve
    ab[2, 1 : 2 * n - 1 : 2] = -c_vv
    return ab


def _run_banded_2x2_contiguous(
    x_2d: np.ndarray,
    ab: np.ndarray,
    one_m_cee: np.ndarray,
    neg_cve: np.ndarray,
    rhs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve gap-free 2x2 ZOH recurrence via compiled LAPACK `dtbtrs` (O(n), exact sequential)."""
    n, d = x_2d.shape
    if rhs is None or rhs.shape != (2 * n, d):
        rhs = np.empty((2 * n, d), dtype=np.float64, order="F")
    rhs[0] = x_2d[0]
    rhs[1] = 0.0
    uk = 0.5 * (x_2d[:-1] + x_2d[1:])
    rhs[2::2] = one_m_cee[:, None] * uk
    rhs[3::2] = neg_cve[:, None] * uk
    z, _info = _lapack_dtbtrs(ab, rhs, uplo="L", trans="N", diag="U", overwrite_b=1)
    return z[0::2]


def _affine_scan_2x2_2d(
    x_2d: np.ndarray,
    is_gap: np.ndarray,
    c_ee: np.ndarray,
    c_ev: np.ndarray,
    c_ve: np.ndarray,
    c_vv: np.ndarray,
) -> np.ndarray:
    """Exact O(n) LAPACK `dtbtrs` solver for 2x2 ZOH filter with NaN-safe gap resets.

    Computes for every column `c in 0..d-1` the exact FP64 recurrence:
      y[0] = x[0], v[0] = 0
      if is_gap[k]: y[k+1] = x[k+1], v[k+1] = 0
      else:
        uk = 0.5 * (x[k] + x[k+1])
        e0 = y[k] - uk
        y[k+1] = uk + c_ee[k] * e0 + c_ev[k] * v[k]
        v[k+1] = c_ve[k] * e0 + c_vv[k] * v[k]
    """
    n, d = x_2d.shape
    if n <= 1 or d <= 0:
        return x_2d.copy()
    gaps = np.flatnonzero(is_gap)
    if gaps.size == 0:
        ab = _build_banded_2x2_ab(c_ee, c_ev, c_ve, c_vv)
        return _run_banded_2x2_contiguous(x_2d, ab, 1.0 - c_ee, -c_ve)
    out = np.empty((n, d), dtype=np.float64)
    start = 0
    for g in gaps:
        end = int(g) + 1
        if end - start <= 1:
            out[start:end] = x_2d[start:end]
        else:
            ce = c_ee[start : end - 1]
            cv = c_ve[start : end - 1]
            ab = _build_banded_2x2_ab(ce, c_ev[start : end - 1], cv, c_vv[start : end - 1])
            out[start:end] = _run_banded_2x2_contiguous(x_2d[start:end], ab, 1.0 - ce, -cv)
        start = end
    if n - start <= 1:
        out[start:n] = x_2d[start:n]
    else:
        ce = c_ee[start : n - 1]
        cv = c_ve[start : n - 1]
        ab = _build_banded_2x2_ab(ce, c_ev[start : n - 1], cv, c_vv[start : n - 1])
        out[start:n] = _run_banded_2x2_contiguous(x_2d[start:n], ab, 1.0 - ce, -cv)
    return out

def _damp2_coeffs_from_dt(
    dt: np.ndarray,
    tau_s: float,
    zeta: float,
    gap_reset_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(is_gap, c_ee, c_ev, c_ve, c_vv)` matching Kotlin `damp2Exact*`."""
    wn = 1.0 / tau_s
    wn2 = wn * wn
    sig = zeta * wn
    underdamped = zeta < 0.999

    is_gap = (dt <= 0.0) | (dt > gap_reset_s)
    dt_c = np.clip(dt, 1e-6, gap_reset_s)
    if underdamped:
        wd = wn * math.sqrt(max(1e-8, 1.0 - zeta * zeta))
        inv_wd = 1.0 / wd
        sig_over_wd = sig * inv_wd
        neg_wn2_over_wd = -sig * sig * inv_wd - wd
        ex = np.exp(-sig * dt_c)
        cd = np.cos(wd * dt_c)
        sd = np.sin(wd * dt_c)
        c_ee = ex * (cd + sig_over_wd * sd)
        c_ev = ex * (sd * inv_wd)
        c_ve = ex * (neg_wn2_over_wd * sd)
        c_vv = ex * (cd - sig_over_wd * sd)
    else:
        ex = np.exp(-wn * dt_c)
        wn_dt = wn * dt_c
        c_ee = ex * (1.0 + wn_dt)
        c_ev = ex * dt_c
        c_ve = ex * (-wn2 * dt_c)
        c_vv = ex * (1.0 - wn_dt)
    return is_gap, c_ee, c_ev, c_ve, c_vv

def _crit2_coeffs_from_precomputed(
    dt_arr: np.ndarray,
    ex_arr: np.ndarray,
    wn: float,
    wn2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(is_gap, c_ee, c_ev, c_ve, c_vv)` from precomputed `(dtC, exp)`."""
    is_gap = dt_arr <= 0.0
    wn_dt = wn * dt_arr
    c_ee = ex_arr * (1.0 + wn_dt)
    c_ev = ex_arr * dt_arr
    c_ve = ex_arr * (-wn2 * dt_arr)
    c_vv = ex_arr * (1.0 - wn_dt)
    return is_gap, c_ee, c_ev, c_ve, c_vv

def _reflection_pad_2d_inplace(x_2d: np.ndarray, pad: int, m: int) -> None:
    """In-place odd reflection of `x_2d[pad : pad + m, :]` into both pads."""
    if pad <= 0:
        return
    two_pad = pad << 1
    x_first = x_2d[pad : pad + 1]
    x_2d[:pad] = 2.0 * x_first - x_2d[two_pad : pad : -1]
    r_base = pad + m
    x_last = x_2d[r_base - 1 : r_base]
    stop_r = r_base - 2 - pad
    if stop_r >= 0:
        x_2d[r_base : r_base + pad] = 2.0 * x_last - x_2d[r_base - 2 : stop_r : -1]
    else:
        x_2d[r_base : r_base + pad] = 2.0 * x_last - x_2d[r_base - 2 :: -1]

def _run_precomputed_zp_svf4_2d(
    x_2d: np.ndarray,
    dt_arr: np.ndarray,
    ex_arr: np.ndarray,
    pad: int,
    m: int,
    wn: float,
    wn2: float,
) -> np.ndarray:
    """Run both zero-phase Crit2 stages (`zpSVF4`) on `(m + 2*pad, d)` array.

    Re-applies odd reflection between stage 1 and stage 2 to match Kotlin
    `runPrecomputedZpSvf4Subseg` (L2688-2695) identically.
    """
    n_ext = m + (pad << 1)
    if n_ext <= 1:
        return x_2d
    dt_v = dt_arr[: n_ext - 1]
    ex_v = ex_arr[: n_ext - 1]
    is_gap, c_ee, c_ev, c_ve, c_vv = _crit2_coeffs_from_precomputed(dt_v, ex_v, wn, wn2)
    is_gap_rev = is_gap[::-1]
    c_ee_rev = c_ee[::-1]
    c_ev_rev = c_ev[::-1]
    c_ve_rev = c_ve[::-1]
    c_vv_rev = c_vv[::-1]

    # Fast gap-free path: build forward/backward banded matrices once and reuse across both stages
    if not bool(is_gap.any()):
        ab_fwd = _build_banded_2x2_ab(c_ee, c_ev, c_ve, c_vv)
        ab_rev = _build_banded_2x2_ab(c_ee_rev, c_ev_rev, c_ve_rev, c_vv_rev)
        om_fwd = 1.0 - c_ee
        nv_fwd = -c_ve
        om_rev = om_fwd[::-1]
        nv_rev = nv_fwd[::-1]
        rhs_fwd = np.empty((2 * n_ext, x_2d.shape[1]), dtype=np.float64, order="F")
        rhs_bwd = np.empty((2 * n_ext, x_2d.shape[1]), dtype=np.float64, order="F")

        # Stage 1: reflect -> forward -> backward
        _reflection_pad_2d_inplace(x_2d, pad, m)
        y1 = _run_banded_2x2_contiguous(x_2d, ab_fwd, om_fwd, nv_fwd, rhs_fwd)
        y1 = _run_banded_2x2_contiguous(y1[::-1], ab_rev, om_rev, nv_rev, rhs_bwd)[::-1]

        # Stage 2: re-reflect stage-1 interior -> forward -> backward
        x_2d[pad : pad + m] = y1[pad : pad + m]
        _reflection_pad_2d_inplace(x_2d, pad, m)
        y2 = _run_banded_2x2_contiguous(x_2d, ab_fwd, om_fwd, nv_fwd, rhs_fwd)
        y2 = _run_banded_2x2_contiguous(y2[::-1], ab_rev, om_rev, nv_rev, rhs_bwd)[::-1]
        x_2d[:n_ext] = y2
        return x_2d

    # Stage 1: reflect -> forward -> backward
    _reflection_pad_2d_inplace(x_2d, pad, m)
    y1 = _affine_scan_2x2_2d(x_2d, is_gap, c_ee, c_ev, c_ve, c_vv)
    y1 = _affine_scan_2x2_2d(y1[::-1], is_gap_rev, c_ee_rev, c_ev_rev, c_ve_rev, c_vv_rev)[::-1]

    # Stage 2: re-reflect stage-1 interior -> forward -> backward
    x_2d[pad : pad + m] = y1[pad : pad + m]
    _reflection_pad_2d_inplace(x_2d, pad, m)
    y2 = _affine_scan_2x2_2d(x_2d, is_gap, c_ee, c_ev, c_ve, c_vv)
    y2 = _affine_scan_2x2_2d(y2[::-1], is_gap_rev, c_ee_rev, c_ev_rev, c_ve_rev, c_vv_rev)[::-1]
    x_2d[:n_ext] = y2
    return x_2d

def _find_contiguous_subsegs(t_rel: np.ndarray, gap_reset_s: float) -> list[tuple[int, int]]:
    """Split `[0..n)` at any step where `dt <= 0.0` or `dt > gap_reset_s`."""
    n = int(t_rel.shape[0])
    if n <= 0:
        return []
    if n == 1:
        return [(0, 1)]
    dts = np.diff(t_rel)
    gaps = np.flatnonzero((dts <= 0.0) | (dts > gap_reset_s))
    if gaps.size == 0:
        return [(0, n)]
    bounds = [0] + [int(g) + 1 for g in gaps] + [n]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

def _find_masked_subsegs(
    t_rel: np.ndarray,
    valid: np.ndarray,
    gap_reset_s: float,
) -> list[tuple[int, int]]:
    """Split `[0..n)` into maximal contiguous runs with `valid == True` and `0 < dt <= gap_reset_s`."""
    n = int(t_rel.shape[0])
    if n <= 0:
        return []
    if n == 1:
        return [(0, 1)] if bool(valid[0]) else []
    dts = np.diff(t_rel)
    step_break = (valid[1:] != valid[:-1]) | (
        valid[1:] & valid[:-1] & ((dts <= 0.0) | (dts > gap_reset_s))
    )
    cuts = np.flatnonzero(step_break)
    if cuts.size == 0:
        return [(0, n)] if bool(valid[0]) else []
    bounds = [0] + [int(c) + 1 for c in cuts] + [n]
    out: list[tuple[int, int]] = []
    for i in range(len(bounds) - 1):
        s = bounds[i]
        if bool(valid[s]):
            out.append((s, bounds[i + 1]))
    return out

def _unpack_quat3_mat_elem_vec(q3_2d: np.ndarray, elem: int) -> np.ndarray:
    """Vectorized mirror of `unpackQuat3MatElem` on `(n, 3)` float32/float64 unit-quat-3."""
    qx = q3_2d[:, 0].astype(np.float64, copy=False)
    qy = q3_2d[:, 1].astype(np.float64, copy=False)
    qz = q3_2d[:, 2].astype(np.float64, copy=False)
    if elem == 0:
        return 1.0 - 2.0 * (qy * qy + qz * qz)
    if elem == 4:
        return 1.0 - 2.0 * (qx * qx + qz * qz)
    if elem == 8:
        return 1.0 - 2.0 * (qx * qx + qy * qy)
    qw = np.sqrt(np.maximum(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
    if elem == 1:
        return 2.0 * (qx * qy - qz * qw)
    if elem == 2:
        return 2.0 * (qx * qz + qy * qw)
    if elem == 3:
        return 2.0 * (qx * qy + qz * qw)
    if elem == 5:
        return 2.0 * (qy * qz - qx * qw)
    if elem == 6:
        return 2.0 * (qx * qz - qy * qw)
    if elem == 7:
        return 2.0 * (qy * qz + qx * qw)
    return 1.0 - 2.0 * (qx * qx + qy * qy)

class _IngestAndZpCacheMixin:
    """Mixin implementing Kotlin `BackgroundReferenceEstimator.kt` L1309-3140."""

    # -----------------------------------------------------------------------
    # Pose-thread 200 Hz ingest, 12 Hz AA LPF, 50 Hz Seqlock SPSC push
    # -----------------------------------------------------------------------

    def ingestFromSkeleton(
        self,
        skeleton: Any,
        nowNs: Optional[int] = None,
        hasCleanResetFlag: bool = True,
        hmdStabilizingFlag: bool = False,
    ) -> bool:
        """Pose-thread 200 Hz live ingest from `HumanSkeleton` (Kotlin L1309-1440)."""
        if nowNs is None:
            nowNs = time.monotonic_ns()
        if (
            (not self.enabled)
            or self.pausedForCalibration
            or self.pausedForTracking
            or self.hmdStabilizing
            or hmdStabilizingFlag
        ):
            self.aaNeedReset = True
            return False
        pause_fn = getattr(skeleton, "getPauseTracking", None)
        if (bool(pause_fn()) if pause_fn is not None else bool(getattr(skeleton, "_pauseTracking", False))):
            self.aaNeedReset = True
            return False
        if not hasCleanResetFlag:
            return False

        hip_t = getattr(skeleton, "hipTracker", None)
        waist_t = getattr(skeleton, "waistTracker", None)
        hipLive = hip_t if (hip_t is not None and _tracker_send_data(hip_t)) else None
        waistLive = waist_t if (waist_t is not None and _tracker_send_data(waist_t)) else None
        pelvis = hipLive or waistLive or hip_t or waist_t
        if pelvis is None:
            return False
        waist = waistLive if hipLive is not None else None

        chest_t = getattr(skeleton, "chestTracker", None)
        upper_chest_t = getattr(skeleton, "upperChestTracker", None)
        chestLive = chest_t if (chest_t is not None and _tracker_send_data(chest_t)) else None
        upperChestLive = upper_chest_t if (upper_chest_t is not None and _tracker_send_data(upper_chest_t)) else None
        chest = chestLive or upperChestLive or chest_t or upper_chest_t
        if chest is None:
            return False

        lTh = getattr(skeleton, "leftUpperLegTracker", None)
        if lTh is None:
            return False
        rTh = getattr(skeleton, "rightUpperLegTracker", None)
        if rTh is None:
            return False
        lSh = getattr(skeleton, "leftLowerLegTracker", None)
        if lSh is None:
            return False
        rSh = getattr(skeleton, "rightLowerLegTracker", None)
        if rSh is None:
            return False
        head = getattr(skeleton, "headTracker", None)
        if head is None:
            return False
        lUa = getattr(skeleton, "leftUpperArmTracker", None)
        rUa = getattr(skeleton, "rightUpperArmTracker", None)

        hasSeparateWaist = waist is not None
        opt0 = bool(getattr(pelvis, "isExternal6DofOpticalFlag", False))
        opt1 = bool(getattr(waist, "isExternal6DofOpticalFlag", False)) if hasSeparateWaist else opt0
        opt2 = bool(getattr(chest, "isExternal6DofOpticalFlag", False))
        opt3 = bool(getattr(lTh, "isExternal6DofOpticalFlag", False))
        opt4 = bool(getattr(rTh, "isExternal6DofOpticalFlag", False))
        opt5 = bool(getattr(lSh, "isExternal6DofOpticalFlag", False))
        opt6 = bool(getattr(rSh, "isExternal6DofOpticalFlag", False))
        if (
            (not opt0 and bool(getattr(pelvis, "needReset", False)) and _tracker_send_data(pelvis))
            or (hasSeparateWaist and not opt1 and bool(getattr(waist, "needReset", False)))
            or (not opt2 and bool(getattr(chest, "needReset", False)) and _tracker_send_data(chest))
            or (not opt3 and bool(getattr(lTh, "needReset", False)) and _tracker_send_data(lTh))
            or (not opt4 and bool(getattr(rTh, "needReset", False)) and _tracker_send_data(rTh))
            or (not opt5 and bool(getattr(lSh, "needReset", False)) and _tracker_send_data(lSh))
            or (not opt6 and bool(getattr(rSh, "needReset", False)) and _tracker_send_data(rSh))
        ):
            return False

        hasL = lUa is not None and (not bool(getattr(lUa, "needReset", False))) and _tracker_send_data(lUa)
        hasR = rUa is not None and (not bool(getattr(rUa, "needReset", False))) and _tracker_send_data(rUa)

        optMask = (
            (1 if opt0 else 0)
            | (2 if opt1 else 0)
            | (4 if opt2 else 0)
            | (8 if opt3 else 0)
            | (16 if opt4 else 0)
            | (32 if opt5 else 0)
            | (64 if opt6 else 0)
            | (128 if (hasL and bool(getattr(lUa, "isExternal6DofOpticalFlag", False))) else 0)
            | (256 if (hasR and bool(getattr(rUa, "isExternal6DofOpticalFlag", False))) else 0)
        )
        self.latestOpticalSlotMask = optMask

        # Pack 9 physical IMU slots without allocating arrays or lists
        self.packSkeletonTracker(0, pelvis, nowNs)
        self.packSkeletonTracker(1, waist if hasSeparateWaist else pelvis, nowNs)
        self.packSkeletonTracker(2, chest, nowNs)
        self.packSkeletonTracker(3, lTh, nowNs)
        self.packSkeletonTracker(4, rTh, nowNs)
        self.packSkeletonTracker(5, lSh, nowNs)
        self.packSkeletonTracker(6, rSh, nowNs)
        if hasL:
            self.packSkeletonTracker(7, lUa, nowNs)
        else:
            self.mirrorSlotToAbsent(7, 2)
        if hasR:
            self.packSkeletonTracker(8, rUa, nowNs)
        else:
            self.mirrorSlotToAbsent(8, 2)

        # HMD pose + freshness
        hmdAgeMs = self.trackerAgeMs(head, nowNs)
        ph = getattr(head, "position", None)
        if ph is None:
            gp = getattr(head, "getPosition", None)
            ph = gp() if callable(gp) else None
        qh = head.getRotation()
        natOk = (
            _tracker_send_data(head)
            and bool(getattr(head, "hasPosition", False))
            and bool(getattr(head, "hasRotation", False))
            and hmdAgeMs <= _hard_packet_age_ms(head)
            and ph is not None
            and isFiniteVec3(ph)
            and isFiniteNonZeroQuat(qh)
        )
        if natOk:
            hPos = self.ingHmdPosScratch
            hPos[0] = float(ph.x)
            hPos[1] = float(ph.y)
            hPos[2] = float(ph.z)
            hQ4 = self.ingHmdQ4Scratch
            hQ4[0] = float(qh.x)
            hQ4[1] = float(qh.y)
            hQ4[2] = float(qh.z)
            hQ4[3] = float(qh.w)

        # Controller XYZ for Fix B (pushed at 50 Hz; fallback resolution <= 1 Hz)
        duePushNow = (
            self.pendingRcJump
            or self.lastPushNs == 0
            or (nowNs - self.lastPushNs) >= PUSH_INTERVAL_NS
        )
        lHandOk = False
        rHandOk = False
        if duePushNow:
            lHand = getattr(skeleton, "leftHandTracker", None)
            rHand = getattr(skeleton, "rightHandTracker", None)
            if not _tracker_send_data(self.cachedLeftHand):
                self.cachedLeftHand = None
            if not _tracker_send_data(self.cachedRightHand):
                self.cachedRightHand = None
            if (lHand is None or rHand is None) and (
                self.lastCtrlResolveNs == 0
                or (nowNs - self.lastCtrlResolveNs) >= 1_000_000_000
            ):
                self.lastCtrlResolveNs = nowNs
                hr = getattr(skeleton, "highRateRecorder", None)
                hpm = getattr(skeleton, "humanPoseManager", None)
                has_fallback_src = (
                    (hr is not None and getattr(hr, "fallbackTrackersOverride", None) is not None)
                    or (hpm is not None and getattr(hpm, "server", None) is not None)
                )
                if has_fallback_src:
                    resolvedL = (
                        resolveControllerTracker(skeleton, wantLeft=True, exclude=rHand)
                        if lHand is None
                        else None
                    )
                    self.cachedLeftHand = resolvedL
                    resolvedR = (
                        resolveControllerTracker(
                            skeleton,
                            wantLeft=False,
                            exclude=lHand if lHand is not None else resolvedL,
                        )
                        if rHand is None
                        else None
                    )
                    self.cachedRightHand = resolvedR
            if lHand is None:
                lHand = self.cachedLeftHand
            if rHand is None:
                rHand = self.cachedRightHand
            if lHand is not None and lHand is rHand:
                rHand = None
            lHandOk = self.packHandPos(0, lHand, nowNs)
            rHandOk = self.packHandPos(3, rHand, nowNs)

        return self.ingestInternal(
            nowNs=nowNs,
            mode6T=not hasSeparateWaist,
            hasLeftArm=hasL,
            hasRightArm=hasR,
            natOk=natOk,
            lHandOk=lHandOk,
            rHandOk=rHandOk,
            pauseFlag=False,
        )

    def trackerAgeMs(self, tracker: Any, nowNs: int) -> float:
        """Packet age in milliseconds (Kotlin L1442-1445)."""
        ldt = int(getattr(tracker, "lastDataTickNs", 0))
        if ldt > 0:
            age = (nowNs - ldt) * 1e-6
            return age if age > 0.0 else 0.0
        return 0.0

    def packSkeletonTracker(self, slot: int, tracker: Any, nowNs: int) -> None:
        """Pack one physical IMU tracker into ingest scratch buffers (Kotlin L1447-1473)."""
        if (
            tracker is None
            or not _tracker_send_data(tracker)
            or not bool(getattr(tracker, "isPhysicalImuWithAccelFlag", False))
            or not bool(getattr(tracker, "accelPolarityTrusted", True))
        ):
            self.ingFreshScratch[slot] = False
            return
        q = tracker.getPhysicsRotation()
        acc = tracker.getAcceleration()
        rh = getattr(tracker, "resetsHandler", None)
        if rh is not None:
            fn = getattr(rh, "getWorldAdjustedAccel", None)
            aW = fn(acc) if fn is not None else acc
        else:
            aW = acc
        ldt = int(getattr(tracker, "lastDataTickNs", 0))
        ageMs = ((nowNs - ldt) * 1e-6) if (ldt > 0 and nowNs > ldt) else 0.0
        qx = float(q.x)
        qy = float(q.y)
        qz = float(q.z)
        qw = float(q.w)
        qn2 = qx * qx + qy * qy + qz * qz + qw * qw
        ax = float(aW.x)
        ay = float(aW.y)
        az = float(aW.z)
        ok = (
            ageMs <= _hard_packet_age_ms(tracker)
            and math.isfinite(qn2)
            and qn2 > 1e-24
            and math.isfinite(ax)
            and math.isfinite(ay)
            and math.isfinite(az)
        )
        self.ingFreshScratch[slot] = ok
        if ok:
            qOff = slot * 4
            ingQ4 = self.ingQ4Scratch
            ingQ4[qOff] = qx
            ingQ4[qOff + 1] = qy
            ingQ4[qOff + 2] = qz
            ingQ4[qOff + 3] = qw
            aOff = slot * 3
            ingAcc = self.ingAccScratch
            ingAcc[aOff] = ax
            ingAcc[aOff + 1] = ay
            ingAcc[aOff + 2] = az

    def mirrorSlotToAbsent(self, dstSlot: int, srcSlot: int) -> None:
        """Mirror an active slot into an absent topology slot (Kotlin L1475-1479)."""
        self.ingFreshScratch[dstSlot] = True
        ingQ4 = self.ingQ4Scratch
        dq = dstSlot * 4
        sq = srcSlot * 4
        ingQ4[dq + 0] = ingQ4[sq + 0]
        ingQ4[dq + 1] = ingQ4[sq + 1]
        ingQ4[dq + 2] = ingQ4[sq + 2]
        ingQ4[dq + 3] = ingQ4[sq + 3]
        ingAcc = self.ingAccScratch
        da = dstSlot * 3
        sa = srcSlot * 3
        ingAcc[da + 0] = ingAcc[sa + 0]
        ingAcc[da + 1] = ingAcc[sa + 1]
        ingAcc[da + 2] = ingAcc[sa + 2]

    def packHandPos(self, dstOff: int, tracker: Any, nowNs: int) -> bool:
        """Pack controller/hand position into `ingHandPosScratch` (Kotlin L1481-1509)."""
        hScratch = self.ingHandPosScratch
        if (
            tracker is None
            or (not _tracker_send_data(tracker))
            or (not bool(getattr(tracker, "hasPosition", False)))
        ):
            hScratch[dstOff] = 0.0
            hScratch[dstOff + 1] = 0.0
            hScratch[dstOff + 2] = 0.0
            return False
        p = getattr(tracker, "position", None)
        if p is None:
            gp = getattr(tracker, "getPosition", None)
            p = gp() if callable(gp) else None
        ageMs = self.trackerAgeMs(tracker, nowNs)
        if p is None or ageMs > _hard_packet_age_ms(tracker) or (not isFiniteVec3(p)):
            hScratch[dstOff] = 0.0
            hScratch[dstOff + 1] = 0.0
            hScratch[dstOff + 2] = 0.0
            return False
        px = float(p.x)
        py = float(p.y)
        pz = float(p.z)
        if px * px + py * py + pz * pz <= 1e-8:
            hScratch[dstOff] = 0.0
            hScratch[dstOff + 1] = 0.0
            hScratch[dstOff + 2] = 0.0
            return False
        hScratch[dstOff] = px
        hScratch[dstOff + 1] = py
        hScratch[dstOff + 2] = pz
        return True

    def ingestDirect(
        self,
        nowNs: int,
        qImuXyzw9x4: Sequence[float] | np.ndarray,
        aWorld9x3: Sequence[float] | np.ndarray,
        pHmd3: Sequence[float] | np.ndarray,
        qHmdXyzw4: Sequence[float] | np.ndarray,
        fresh9: Optional[Sequence[bool] | np.ndarray] = None,
        natOk: bool = True,
        pLeftHand3: Optional[Sequence[float] | np.ndarray] = None,
        lHandOk: bool = False,
        pRightHand3: Optional[Sequence[float] | np.ndarray] = None,
        rHandOk: bool = False,
        mode6T: bool = False,
        hasLeftArm: bool = True,
        hasRightArm: bool = True,
        pauseFlag: bool = False,
    ) -> bool:
        """Direct primitive ingest for unit tests and synthetic physics (Kotlin L1516-1590)."""
        if (
            (not self.enabled)
            or self.pausedForCalibration
            or self.pausedForTracking
            or self.hmdStabilizing
            or pauseFlag
        ):
            self.aaNeedReset = True
            return False
        self.latestOpticalSlotMask = 0
        ingFresh = self.ingFreshScratch
        ingQ4 = self.ingQ4Scratch
        ingAcc = self.ingAccScratch
        if (
            isinstance(qImuXyzw9x4, np.ndarray)
            and isinstance(aWorld9x3, np.ndarray)
            and qImuXyzw9x4.size >= 36
            and aWorld9x3.size >= 27
        ):
            q_flat = qImuXyzw9x4[:36]
            a_flat = aWorld9x3[:27]
            if (
                (fresh9 is None or (isinstance(fresh9, np.ndarray) and bool(fresh9[:9].all())))
                and bool(np.isfinite(q_flat).all())
                and bool(np.isfinite(a_flat).all())
            ):
                q9 = q_flat.reshape((9, 4))
                qn2 = (q9 * q9).sum(axis=1)
                if float(qn2.min()) > 1e-24:
                    ingFresh[:] = True
                    ingQ4[:] = q_flat
                    ingAcc[:] = a_flat
                else:
                    ok9 = qn2 > 1e-24
                    ingFresh[:] = ok9
                    if bool(ok9.any()):
                        self._ingQ4_9x4[ok9] = q9[ok9]
                        self._ingAcc_9x3[ok9] = a_flat.reshape((9, 3))[ok9]
            else:
                q9 = q_flat.reshape((9, 4))
                a9 = a_flat.reshape((9, 3))
                qn2 = (q9 * q9).sum(axis=1)
                ok9 = np.isfinite(qn2) & (qn2 > 1e-24) & np.isfinite(a9).all(axis=1)
                if fresh9 is not None:
                    ok9 &= np.asarray(fresh9[:9], dtype=np.bool_)
                ingFresh[:] = ok9
                if bool(ok9.all()):
                    ingQ4[:] = q_flat
                    ingAcc[:] = a_flat
                elif bool(ok9.any()):
                    self._ingQ4_9x4[ok9] = q9[ok9]
                    self._ingAcc_9x3[ok9] = a9[ok9]
        else:
            for k in range(NUM_IMUS):
                qOff = k * 4
                aOff = k * 3
                ok = (
                    (fresh9 is None or bool(fresh9[k]))
                    and _is_finite_quat4(qImuXyzw9x4, qOff)
                    and _is_finite_vec3_arr(aWorld9x3, aOff)
                )
                ingFresh[k] = ok
                if ok:
                    ingQ4[qOff + 0] = float(qImuXyzw9x4[qOff + 0])
                    ingQ4[qOff + 1] = float(qImuXyzw9x4[qOff + 1])
                    ingQ4[qOff + 2] = float(qImuXyzw9x4[qOff + 2])
                    ingQ4[qOff + 3] = float(qImuXyzw9x4[qOff + 3])
                    ingAcc[aOff + 0] = float(aWorld9x3[aOff + 0])
                    ingAcc[aOff + 1] = float(aWorld9x3[aOff + 1])
                    ingAcc[aOff + 2] = float(aWorld9x3[aOff + 2])
        if mode6T:
            self.mirrorSlotToAbsent(1, 0)
        if not hasLeftArm:
            self.mirrorSlotToAbsent(7, 2)
        if not hasRightArm:
            self.mirrorSlotToAbsent(8, 2)

        hOk = False
        if natOk:
            px = float(pHmd3[0])
            py = float(pHmd3[1])
            pz = float(pHmd3[2])
            qx = float(qHmdXyzw4[0])
            qy = float(qHmdXyzw4[1])
            qz = float(qHmdXyzw4[2])
            qw = float(qHmdXyzw4[3])
            qn2 = qx * qx + qy * qy + qz * qz + qw * qw
            if (
                math.isfinite(px)
                and math.isfinite(py)
                and math.isfinite(pz)
                and math.isfinite(qn2)
                and qn2 > 1e-24
            ):
                hOk = True
                hPos = self.ingHmdPosScratch
                hPos[0] = px
                hPos[1] = py
                hPos[2] = pz
                hQ4 = self.ingHmdQ4Scratch
                hQ4[0] = qx
                hQ4[1] = qy
                hQ4[2] = qz
                hQ4[3] = qw

        duePushNow = (
            self.pendingRcJump
            or self.lastPushNs == 0
            or (nowNs - self.lastPushNs) >= PUSH_INTERVAL_NS
        )
        lhValid = False
        rhValid = False
        if duePushNow:
            hScratch = self.ingHandPosScratch
            if lHandOk and pLeftHand3 is not None:
                lx = float(pLeftHand3[0])
                ly = float(pLeftHand3[1])
                lz = float(pLeftHand3[2])
                if math.isfinite(lx) and math.isfinite(ly) and math.isfinite(lz) and (lx * lx + ly * ly + lz * lz > 1e-8):
                    hScratch[0] = lx
                    hScratch[1] = ly
                    hScratch[2] = lz
                    lhValid = True
            if not lhValid:
                hScratch[0] = 0.0
                hScratch[1] = 0.0
                hScratch[2] = 0.0

            if rHandOk and pRightHand3 is not None:
                rx = float(pRightHand3[0])
                ry = float(pRightHand3[1])
                rz = float(pRightHand3[2])
                if math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz) and (rx * rx + ry * ry + rz * rz > 1e-8):
                    hScratch[3] = rx
                    hScratch[4] = ry
                    hScratch[5] = rz
                    rhValid = True
            if not rhValid:
                hScratch[3] = 0.0
                hScratch[4] = 0.0
                hScratch[5] = 0.0

        return self.ingestInternal(
            nowNs, mode6T, hasLeftArm, hasRightArm, hOk, lhValid, rhValid, pauseFlag
        )

    def ingestInternal(
        self,
        nowNs: int,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
        natOk: bool,
        lHandOk: bool,
        rHandOk: bool,
        pauseFlag: bool,
    ) -> bool:
        """Hot 200 Hz scalar FP64 ingest, AA LPF step, and 50 Hz SPSC push (Kotlin L1592-1804)."""
        a = self.arena
        if a is None:
            self.ensureBuffersAllocated()
            a = self.arena
            if a is None:
                return False

        if self.firstTickNs == 0:
            self.firstTickNs = nowNs
        prevTick = self.prevTickNs
        dt = 0.0 if prevTick == 0 else (nowNs - prevTick) * 1e-9
        gapJump = prevTick == 0 or dt <= 0.0 or dt > GAP_RESET_S
        self.prevTickNs = nowNs
        self.lastIngestNs = nowNs

        # Causal HMD freeze & jump checks (plain Python scalar FP64)
        hmdJump = False
        ingHmdPos = self.ingHmdPosScratch
        ingHmdQ4 = self.ingHmdQ4Scratch
        if natOk:
            hx0 = float(ingHmdPos[0])
            hy0 = float(ingHmdPos[1])
            hz0 = float(ingHmdPos[2])
            hqx0 = float(ingHmdQ4[0])
            hqy0 = float(ingHmdQ4[1])
            hqz0 = float(ingHmdQ4[2])
            hqw0 = float(ingHmdQ4[3])
            if self.hasPrevRawHmd:
                px0, py0, pz0 = self._hmdPrevPosTuple
                dx = hx0 - px0
                dy = hy0 - py0
                dz = hz0 - pz0
                dp2 = dx * dx + dy * dy + dz * dz
                pqx, pqy, pqz, pqw = self._hmdPrevQ4Tuple
                # Fast geodesic angle deg matching quatAngleDeg
                na = math.sqrt(hqx0 * hqx0 + hqy0 * hqy0 + hqz0 * hqz0 + hqw0 * hqw0)
                nb = math.sqrt(pqx * pqx + pqy * pqy + pqz * pqz + pqw * pqw)
                if na > 1e-12 and nb > 1e-12:
                    ia = 1.0 / na
                    ib = 1.0 / nb
                    ax, ay, az, aw = hqx0 * ia, hqy0 * ia, hqz0 * ia, hqw0 * ia
                    bx, by, bz, bw = pqx * ib, pqy * ib, pqz * ib, pqw * ib
                    rw = abs(aw * bw + ax * bx + ay * by + az * bz)
                    rx = aw * bx - ax * bw - ay * bz + az * by
                    ry = aw * by + ax * bz - ay * bw - az * bx
                    rz = aw * bz - ax * by + ay * bx - az * bw
                    dq = 2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), rw) * RAD_TO_DEG
                else:
                    dq = 0.0
                if dp2 < 1e-14 and dq < 1e-7:
                    if (not gapJump) and dt > 0.0:
                        acc_s = self.hmdFrozenAccumS + dt
                        self.hmdFrozenAccumS = 10.0 if acc_s > 10.0 else acc_s
                    else:
                        self.hmdFrozenAccumS = 0.0
                else:
                    self.hmdFrozenAccumS = 0.0
                if dp2 > 0.0625 or dq > 30.0:
                    hmdJump = True
            else:
                self.hmdFrozenAccumS = 0.0
            self._hmdPrevPosTuple = (hx0, hy0, hz0)
            self._hmdPrevQ4Tuple = (hqx0, hqy0, hqz0, hqw0)
            prevRawHmdPos = self.prevRawHmdPos
            prevRawHmdPos[0] = hx0
            prevRawHmdPos[1] = hy0
            prevRawHmdPos[2] = hz0
            prevRawHmdQ4 = self.prevRawHmdQ4
            prevRawHmdQ4[0] = hqx0
            prevRawHmdQ4[1] = hqy0
            prevRawHmdQ4[2] = hqz0
            prevRawHmdQ4[3] = hqw0
            self.hasPrevRawHmd = True
        else:
            self.hmdFrozenAccumS = 0.0
            self.hasPrevRawHmd = False

        hmdFrozen = self.hmdFrozenAccumS >= HMD_FROZEN_MIN_S
        badBase = hmdFrozen or (not natOk) or pauseFlag or self.hmdStabilizing
        discont = gapJump or self.pendingRcJump or hmdJump

        # Causal ZOH hold on stale/frozen HMD and IMUs
        lastFreshHmdPos = self.lastFreshHmdPos
        lastFreshHmdQ4 = self.lastFreshHmdQ4
        if natOk and not hmdFrozen:
            lastFreshHmdPos[0] = hx0
            lastFreshHmdPos[1] = hy0
            lastFreshHmdPos[2] = hz0
            hn = math.sqrt(hqx0 * hqx0 + hqy0 * hqy0 + hqz0 * hqz0 + hqw0 * hqw0)
            if hn > 1e-12:
                ih = 1.0 / hn
                lastFreshHmdQ4[0] = hqx0 * ih
                lastFreshHmdQ4[1] = hqy0 * ih
                lastFreshHmdQ4[2] = hqz0 * ih
                lastFreshHmdQ4[3] = hqw0 * ih
            else:
                lastFreshHmdQ4[0] = 0.0
                lastFreshHmdQ4[1] = 0.0
                lastFreshHmdQ4[2] = 0.0
                lastFreshHmdQ4[3] = 1.0
            self.hasLastFreshHmd = True

        ingFresh = self.ingFreshScratch
        ingQ4 = self.ingQ4Scratch
        ingAcc = self.ingAccScratch
        lastFreshQ4 = self.lastFreshQ4
        lastFreshAcc3 = self.lastFreshAcc3
        if bool(ingFresh.all()):
            freshMask = 0x1FF
            q9 = self._ingQ4_9x4
            sq9 = self._qSqBuf10[:9]
            np.multiply(q9, q9, out=sq9)
            n9 = np.sqrt(sq9.sum(axis=1))
            if float(n9.min()) > 1e-12:
                np.divide(q9, n9[:, None], out=self._lastFreshQ4_9x4)
            else:
                good9 = n9 > 1e-12
                q_norm = q9 / np.where(good9, n9, 1.0)[:, None]
                q_norm[~good9] = (0.0, 0.0, 0.0, 1.0)
                self._lastFreshQ4_9x4[:] = q_norm
            lastFreshAcc3[:] = ingAcc
        else:
            freshMask = 0
            for k in range(NUM_IMUS):
                if ingFresh[k]:
                    freshMask |= 1 << k
                    _normalize_quat4_into(ingQ4, k * 4, lastFreshQ4, k * 4)
                    aOff = k * 3
                    lastFreshAcc3[aOff : aOff + 3] = ingAcc[aOff : aOff + 3]

        self.lastFreshValidMask = freshMask
        self.lastTopology6T = mode6T
        self.lastHasLeftArm = hasLeftArm
        self.lastHasRightArm = hasRightArm

        # Capture exact Fix A pure-yaw hardware step Delta_hw on first fresh post-reset frame
        if self.pendingYawDeltaHwCapture and self.pendingResetSlotIdx >= 0 and freshMask != 0:
            base = self.pendingResetSlotIdx * NUM_IMUS
            preMask = self.preResetValidMask
            preQ4 = self.preResetQ4
            rstDeltaHw = a.rstDeltaHw
            for k in range(NUM_IMUS):
                bit = 1 << k
                if (freshMask & bit) != 0 and (preMask & bit) != 0:
                    rstDeltaHw[base + k] = self.computeYawStepBetweenQuats(
                        preQ4, k * 4, lastFreshQ4, k * 4
                    )
            self.pendingYawDeltaHwCapture = False
            self.pendingResetSlotIdx = -1

        # Pack 70 AA channels (27 acc + 3 hmdPos + 36 hemisphere-aligned imuQ + 4 hmdQ)
        xNow = self.ingXNow70
        xNow[:27] = lastFreshAcc3
        xNow[27:30] = lastFreshHmdPos
        xNow[30:66] = lastFreshQ4
        xNow[66:70] = lastFreshHmdQ4

        resetFilter = discont or self.aaNeedReset
        aaPrevQ = a.aaPrevQ
        q10_now = self._xNowQ10
        q10_prev = aaPrevQ.reshape((10, 4))
        if not resetFilter:
            np.multiply(q10_now, q10_prev, out=self._qSqBuf10)
            dots = self._qSqBuf10.sum(axis=1)
            if float(dots.min()) < 0.0:
                flip = dots < 0.0
                q10_now[flip] = -q10_now[flip]
        q10_prev[:] = q10_now

        # Step exact 12 Hz 2nd-order Butterworth AA LPF (zero-alloc in-place 70-ch FP64)
        aaY = a.aaY
        aaV = a.aaV
        aaPrevX = a.aaPrevX
        if resetFilter:
            aaY[:] = xNow
            aaV[:] = 0.0
            aaPrevX[:] = xNow
            self.aaNeedReset = False
        else:
            dtC = 1e-6 if dt < 1e-6 else (GAP_RESET_S if dt > GAP_RESET_S else dt)
            if abs(dtC - self.lastAaDtC) > 1e-9:
                ex = math.exp(-AA_SIG * dtC)
                cd = math.cos(AA_WD * dtC)
                sd = math.sin(AA_WD * dtC)
                self.cachedCEe = ex * (cd + AA_SIG_OVER_WD * sd)
                self.cachedCEv = ex * (sd * AA_INV_WD)
                self.cachedCVe = ex * (AA_NEG_WN2_OVER_WD * sd)
                self.cachedCVv = ex * (cd - AA_SIG_OVER_WD * sd)
                self.lastAaDtC = dtC
            cEe = self.cachedCEe
            cEv = self.cachedCEv
            cVe = self.cachedCVe
            cVv = self.cachedCVv
            uk = self._aaUk70
            e0 = self._aaE070
            tmp = self._aaTmp70
            np.add(aaPrevX, xNow, out=uk)
            uk *= 0.5
            np.subtract(aaY, uk, out=e0)
            np.multiply(cEe, e0, out=aaY)
            np.multiply(cEv, aaV, out=tmp)
            aaY += tmp
            aaY += uk
            np.multiply(cVe, e0, out=tmp)
            aaV *= cVv
            aaV += tmp
            aaPrevX[:] = xNow

        self.poolBadBase = self.poolBadBase or badBase
        self.poolDiscont = self.poolDiscont or discont
        self.poolPause = self.poolPause or pauseFlag

        # Decimated 50 Hz lock-free Seqlock SPSC push
        duePush = (
            self.pendingRcJump
            or self.lastPushNs == 0
            or (nowNs - self.lastPushNs) >= PUSH_INTERVAL_NS
        )
        if duePush:
            self.pushToSpscRing(
                a, nowNs, freshMask, natOk, lHandOk, rHandOk, mode6T, hasLeftArm, hasRightArm
            )
            self.lastPushNs = nowNs
            self.poolBadBase = False
            self.poolDiscont = False
            self.poolPause = False
            self.pendingRcJump = False

            if self.startBackgroundWorker and bool(_get_atomic(self.workerRunning)):
                stride_s = self.solveStrideS if self.solveStrideS > 1.0 else 1.0
                strideNs = int(stride_s * 1e9)
                if self.lastWakeNs == 0:
                    self.lastWakeNs = nowNs
                elif (nowNs - self.lastWakeNs) >= strideNs:
                    self.lastWakeNs = nowNs
                    _set_atomic(self, "workerWakePending", True)
                    ev = getattr(self, "_workerWakeEvent", None) or getattr(
                        self, "workerWakeEvent", None
                    )
                    if ev is not None:
                        ev.set()
        return True

    def pushToSpscRing(
        self,
        a: Any,
        nowNs: int,
        freshMask: int,
        natOk: bool,
        lHandOk: bool,
        rHandOk: bool,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
    ) -> None:
        """50 Hz Seqlock SPSC push (Kotlin L1806-1998)."""
        seq = self.writeCommitSeq._value
        self.writeStartSeq.set(seq + 1)
        idx = seq & RING_MASK
        tSim = (nowNs - self.firstTickNs) * 1e-9
        a.ringTSec[idx] = tSim

        aaY = a.aaY
        accBase = idx * 27
        a.ringImuAcc[accBase : accBase + 27] = aaY[:27]

        q10 = aaY[30:70].reshape((10, 4))
        n10 = np.sqrt(np.einsum("ij,ij->i", q10, q10))
        good10 = n10 > 1e-12
        if bool(good10.all()):
            qn10 = q10 / n10[:, None]
        else:
            qn10 = np.divide(q10, np.where(good10, n10, 1.0)[:, None])
            qn10[~good10] = (0.0, 0.0, 0.0, 1.0)
        neg_w = qn10[:, 3] < 0.0
        if bool(neg_w.any()):
            qn10[neg_w] = -qn10[neg_w]
        a.ringImuQ3[accBase : accBase + 27] = qn10[:9, :3].ravel()

        hBase = idx * 3
        a.ringHmdPos[hBase : hBase + 3] = aaY[27:30]
        a.ringHmdQ3[hBase : hBase + 3] = qn10[9, :3]

        handBase = idx * 6
        ingHand = self.ingHandPosScratch
        a.ringHandPos[handBase : handBase + 6] = ingHand[:6]

        # G1: Per-hand 50 Hz bit-identical optical freeze detector
        prevHandNs = self.prevHandPushNs
        dtHandS = (nowNs - prevHandNs) * 1e-9 if (prevHandNs > 0 and nowNs > prevHandNs) else 0.0
        if dtHandS <= 0.0 or dtHandS > 0.25:
            self.clearHandFreezeState()
        self.prevHandPushNs = nowNs

        vHmdMs = 0.0
        lastFreshHmdPos = self.lastFreshHmdPos
        prevHmdForFreeze = self.prevHmdPosForFreeze
        if natOk:
            hx0 = float(lastFreshHmdPos[0])
            hy0 = float(lastFreshHmdPos[1])
            hz0 = float(lastFreshHmdPos[2])
            if self.hasPrevHmdPosForFreeze and dtHandS > 1e-4:
                dx = hx0 - float(prevHmdForFreeze[0])
                dy = hy0 - float(prevHmdForFreeze[1])
                dz = hz0 - float(prevHmdForFreeze[2])
                vHmdMs = math.sqrt(dx * dx + dy * dy + dz * dz) / dtHandS
            prevHmdForFreeze[0] = hx0
            prevHmdForFreeze[1] = hy0
            prevHmdForFreeze[2] = hz0
            self.hasPrevHmdPosForFreeze = True
        else:
            self.hasPrevHmdPosForFreeze = False

        lHandFrozen = False
        rHandFrozen = False
        lastFreshQ4 = self.lastFreshQ4
        prevArmQ4 = self.prevArmQ4ForFreeze
        hasPrevArmQ4 = self.hasPrevArmQ4ForFreeze
        handFreezeStreak = self.handFreezeStreak
        hasPrevRawHand = self.hasPrevRawHand
        prevRawHandPos = self.prevRawHandPos

        for side in range(2):
            armSlot = 7 + side
            hasArmSide = hasLeftArm if side == 0 else hasRightArm
            handOkSide = lHandOk if side == 0 else rHandOk
            qOff = armSlot * 4
            pqOff = side * 4
            wUaDegS = 0.0
            if hasArmSide and (freshMask & (1 << armSlot)) != 0:
                aq0 = float(lastFreshQ4[qOff])
                aq1 = float(lastFreshQ4[qOff + 1])
                aq2 = float(lastFreshQ4[qOff + 2])
                aq3 = float(lastFreshQ4[qOff + 3])
                if hasPrevArmQ4[side] and dtHandS > 1e-4:
                    wUaDegS = (
                        quatAngleDeg(
                            aq0,
                            aq1,
                            aq2,
                            aq3,
                            float(prevArmQ4[pqOff]),
                            float(prevArmQ4[pqOff + 1]),
                            float(prevArmQ4[pqOff + 2]),
                            float(prevArmQ4[pqOff + 3]),
                        )
                        / dtHandS
                    )
                prevArmQ4[pqOff] = aq0
                prevArmQ4[pqOff + 1] = aq1
                prevArmQ4[pqOff + 2] = aq2
                prevArmQ4[pqOff + 3] = aq3
                hasPrevArmQ4[side] = True
            else:
                hasPrevArmQ4[side] = False

            if not handOkSide:
                handFreezeStreak[side] = 0
                hasPrevRawHand[side] = False
                continue

            hOff = side * 3
            hx = float(ingHand[hOff])
            hy = float(ingHand[hOff + 1])
            hz = float(ingHand[hOff + 2])
            if hasPrevRawHand[side]:
                dx = hx - float(prevRawHandPos[hOff])
                dy = hy - float(prevRawHandPos[hOff + 1])
                dz = hz - float(prevRawHandPos[hOff + 2])
                if math.sqrt(dx * dx + dy * dy + dz * dz) < 1e-6:
                    handFreezeStreak[side] = int(handFreezeStreak[side]) + 1
                else:
                    handFreezeStreak[side] = 0
            else:
                handFreezeStreak[side] = 0
                hasPrevRawHand[side] = True
            prevRawHandPos[hOff] = hx
            prevRawHandPos[hOff + 1] = hy
            prevRawHandPos[hOff + 2] = hz
            streak = int(handFreezeStreak[side])
            frozenSide = streak >= HAND_FREEZE_STREAK_STATIC or (
                streak >= HAND_FREEZE_STREAK_MOVING and (wUaDegS > 10.0 or vHmdMs > 0.05)
            )
            if frozenSide:
                if side == 0:
                    lHandFrozen = True
                else:
                    rHandFrozen = True

        a.ringRc[idx] = self.currentRc

        flags = freshMask & 0x1FF
        if natOk:
            flags |= RFLAG_NAT_OK
        if lHandOk and not lHandFrozen:
            flags |= RFLAG_LHAND_OK
        if rHandOk and not rHandFrozen:
            flags |= RFLAG_RHAND_OK
        if lHandFrozen:
            flags |= RFLAG_LHAND_FROZEN
        if rHandFrozen:
            flags |= RFLAG_RHAND_FROZEN
        if self.poolBadBase:
            flags |= RFLAG_BAD_BASE
        if self.poolDiscont:
            flags |= RFLAG_DISCONT
        if self.poolPause:
            flags |= RFLAG_PAUSE
        if mode6T:
            flags |= RFLAG_MODE_6T
        if hasLeftArm:
            flags |= RFLAG_HAS_L_ARM
        if hasRightArm:
            flags |= RFLAG_HAS_R_ARM
        a.ringFlags[idx] = flags

        # CRITICAL invariant: stamp pendingResetTimeSlotIdx strictly before writeCommitSeq increment
        prSlot = self.pendingResetTimeSlotIdx
        if prSlot >= 0 and self.currentRc == self.pendingResetTimeRc:
            a.rstTSec[prSlot] = tSim
            self.pendingResetTimeSlotIdx = -1
            self.pendingResetTimeRc = -1

        _set_atomic(self, "writeCommitSeq", seq + 1)

    # -----------------------------------------------------------------------
    # Worker loop & deterministic replay entrypoints (Kotlin L2000-2085)
    # -----------------------------------------------------------------------

    def workerLoop(self) -> None:
        """Background daemon worker loop (Kotlin L2000-2026)."""
        ev = getattr(self, "_workerWakeEvent", None) or getattr(self, "workerWakeEvent", None)
        try:
            while not bool(_get_atomic(self.workerStopRequested)):
                if not _cas_atomic_bool(self, "workerWakePending", True, False):
                    if ev is not None:
                        ev.wait(0.2)
                        ev.clear()
                    else:
                        time.sleep(0.05)
                    continue
                if (
                    (not self.enabled)
                    or self.pausedForCalibration
                    or self.pausedForTracking
                    or self.hmdStabilizing
                ):
                    continue
                epoch = int(_get_atomic(self.solveEpoch))
                endSeq = int(_get_atomic(self.writeCommitSeq))
                tNow = self.currentSimTimeSec()
                self.executeWindowSolve(
                    endSeq, tNow, epoch, paced=True, lagS=self.nominalLagS, publishDirect=True
                )
        except Exception as exc:
            _LOG.warning("[BackgroundReferenceEstimator] Worker loop error: %s", exc)
        finally:
            _set_atomic(self, "workerRunning", False)

    def solveWindowSyncForReplay(
        self,
        nowNs: int,
        publishDelayS: float = DEFAULT_REPLAY_LATENCY_S,
    ) -> bool:
        """Deterministic headless replay solver (Kotlin L2034-2059)."""
        if (
            (not self.enabled)
            or self.pausedForCalibration
            or self.pausedForTracking
            or self.hmdStabilizing
        ):
            return False
        epoch = int(_get_atomic(self.solveEpoch))
        endSeq = int(_get_atomic(self.writeCommitSeq))
        tNow = (nowNs - self.firstTickNs) * 1e-9 if self.firstTickNs != 0 else 0.0
        delay_s = float(publishDelayS)
        publishAtNs = nowNs + int((delay_s if delay_s > 0.0 else 0.0) * 1e9)
        ok = self.executeWindowSolve(
            endSeq,
            tNow,
            epoch,
            paced=False,
            lagS=self.nominalLagS,
            publishDirect=False,
            replayPublishAtNs=publishAtNs,
        )
        if not ok:
            with self.publishLock:
                if self.pendingReplayEpoch == epoch:
                    self.pendingReplayValid = False
            return False
        if delay_s <= 0.0:
            return self.advanceReplayPublish(nowNs)
        return True

    def advanceReplayPublish(self, nowNs: int) -> bool:
        """Commit scheduled deterministic replay result once clock reaches `publishAtNs` (Kotlin L2062-2078)."""
        if not self.pendingReplayValid:
            return False
        if nowNs < self.pendingReplayPublishAtNs:
            return False
        with self.publishLock:
            if not self.pendingReplayValid:
                return False
            if (
                int(_get_atomic(self.solveEpoch)) != self.pendingReplayEpoch
                or self.pendingReplayResult.rc != self.currentRc
            ):
                self.pendingReplayValid = False
                return False
            dst = self.publishSlots[self.nextPublishSlotIdx]
            dst.copyFrom(self.pendingReplayResult)
            self.liveResult = dst
            self.nextPublishSlotIdx = 1 - self.nextPublishSlotIdx
            self.pendingReplayValid = False
            return True

    def solveOnceForTest(
        self,
        paced: bool = False,
        overrideLagS: Optional[float] = None,
    ) -> bool:
        """Single-shot synchronous solve helper for tests (Kotlin L2080-2085)."""
        lag_s = self.nominalLagS if overrideLagS is None else float(overrideLagS)
        epoch = int(_get_atomic(self.solveEpoch))
        endSeq = int(_get_atomic(self.writeCommitSeq))
        tNow = self.currentSimTimeSec()
        return self.executeWindowSolve(
            endSeq, tNow, epoch, paced=paced, lagS=lag_s, publishDirect=True
        )

    # -----------------------------------------------------------------------
    # Zero-Copy SPSC Reader & Quat Helpers (Kotlin L2091-2243)
    # -----------------------------------------------------------------------

    def checkAbortActive(self) -> bool:
        if not self.curSolvePaced:
            return (
                self.solveEpoch._value != self.curSolveEpoch
                or (self.writeStartSeq._value - self.curSolveStartSeq) >= (RING_CAP - GUARD_SLOTS)
            )
        return self.checkAbort(True, self.curSolveEpoch, self.curSolveStartSeq)

    def checkAbortActiveNow(self) -> bool:
        if not self.curSolvePaced:
            return (
                self.solveEpoch._value != self.curSolveEpoch
                or (self.writeStartSeq._value - self.curSolveStartSeq) >= (RING_CAP - GUARD_SLOTS)
            )
        return self.checkAbortNow(True, self.curSolveEpoch, self.curSolveStartSeq)

    def isRingOverwritten(self, startSeq: int) -> bool:
        return (self.writeStartSeq._value - startSeq) >= (RING_CAP - GUARD_SLOTS)

    def checkAbort(self, paced: bool, epoch: int, startSeq: int) -> bool:
        """Direct-clock abort & cooperative pacing check (Kotlin L2108-2118)."""
        if not paced:
            return (
                self.solveEpoch._value != epoch
                or (self.writeStartSeq._value - startSeq) >= (RING_CAP - GUARD_SLOTS)
            )
        if (self.writeStartSeq._value - startSeq) >= (RING_CAP - GUARD_SLOTS):
            return True
        pacer = getattr(self, "pacer", None)
        if pacer is None:
            return self.solveEpoch._value != epoch
        yieldsBefore = pacer.yieldCount
        if pacer.maybeYieldNow(self.solveEpoch):
            return True
        return pacer.yieldCount != yieldsBefore and (self.writeStartSeq._value - startSeq) >= (RING_CAP - GUARD_SLOTS)

    def checkAbortNow(self, paced: bool, epoch: int, startSeq: int) -> bool:
        """Direct-clock abort & cooperative pacing check for outer loops (Kotlin L2125-2135)."""
        return self.checkAbort(paced, epoch, startSeq)

    def ringIdx(self, seq: int) -> int:
        return int(seq) & RING_MASK

    def unpackQuat3ToMat3(
        self,
        q3: Any,
        off: int,
        out9: Any,
        dstOff: int = 0,
    ) -> None:
        """Unpack hemisphere-canonical unit quat3 `(qx, qy, qz)` to row-major Mat3 (Kotlin L2139-2162)."""
        qx = float(q3[off])
        qy = float(q3[off + 1])
        qz = float(q3[off + 2])
        w2 = 1.0 - qx * qx - qy * qy - qz * qz
        qw = math.sqrt(w2) if w2 > 0.0 else 0.0
        xx = qx * qx
        yy = qy * qy
        zz = qz * qz
        xy = qx * qy
        xz = qx * qz
        yz = qy * qz
        xw = qx * qw
        yw = qy * qw
        zw = qz * qw
        out9[dstOff + 0] = 1.0 - 2.0 * (yy + zz)
        out9[dstOff + 1] = 2.0 * (xy - zw)
        out9[dstOff + 2] = 2.0 * (xz + yw)
        out9[dstOff + 3] = 2.0 * (xy + zw)
        out9[dstOff + 4] = 1.0 - 2.0 * (xx + zz)
        out9[dstOff + 5] = 2.0 * (yz - xw)
        out9[dstOff + 6] = 2.0 * (xz - yw)
        out9[dstOff + 7] = 2.0 * (yz + xw)
        out9[dstOff + 8] = 1.0 - 2.0 * (xx + yy)

    def unpackQuat3MatElem(self, q3: Any, off: int, elem: int) -> float:
        """Unpack a single Mat3 element `elem in 0..8` from unit quat3 (Kotlin L2164-2206)."""
        qx = float(q3[off])
        qy = float(q3[off + 1])
        qz = float(q3[off + 2])
        if elem == 0:
            return 1.0 - 2.0 * (qy * qy + qz * qz)
        if elem == 4:
            return 1.0 - 2.0 * (qx * qx + qz * qz)
        if elem == 8:
            return 1.0 - 2.0 * (qx * qx + qy * qy)
        w2 = 1.0 - qx * qx - qy * qy - qz * qz
        qw = math.sqrt(w2) if w2 > 0.0 else 0.0
        if elem == 1:
            return 2.0 * (qx * qy - qz * qw)
        if elem == 2:
            return 2.0 * (qx * qz + qy * qw)
        if elem == 3:
            return 2.0 * (qx * qy + qz * qw)
        if elem == 5:
            return 2.0 * (qy * qz - qx * qw)
        if elem == 6:
            return 2.0 * (qx * qz - qy * qw)
        if elem == 7:
            return 2.0 * (qy * qz + qx * qw)
        return 1.0 - 2.0 * (qx * qx + qy * qy)

    def unpackQuat3UpY(self, q3: Any, off: int) -> float:
        """Return `R[1, 1]` (world up Y projection) from unit quat3 (Kotlin L2208-2212)."""
        qx = float(q3[off])
        qz = float(q3[off + 2])
        return 1.0 - 2.0 * (qx * qx + qz * qz)

    def quatAngleDegFromUnit3(self, q3: Any, offA: int, offB: int) -> float:
        """Geodesic angle in degrees between two unit quat3 entries (Kotlin L2214-2228)."""
        ax = float(q3[offA])
        ay = float(q3[offA + 1])
        az = float(q3[offA + 2])
        aw2 = 1.0 - ax * ax - ay * ay - az * az
        aw = math.sqrt(aw2) if aw2 > 0.0 else 0.0
        bx = float(q3[offB])
        by = float(q3[offB + 1])
        bz = float(q3[offB + 2])
        bw2 = 1.0 - bx * bx - by * by - bz * bz
        bw = math.sqrt(bw2) if bw2 > 0.0 else 0.0
        rw = abs(aw * bw + ax * bx + ay * by + az * bz)
        rx = aw * bx - ax * bw - ay * bz + az * by
        ry = aw * by + ax * bz - ay * bw - az * bx
        rz = aw * bz - ax * by + ay * bx - az * bw
        return 2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), rw) * RAD_TO_DEG

    def computeYawStepBetweenQuats(
        self,
        qPre: Any,
        preOff: int,
        qPost: Any,
        postOff: int,
    ) -> float:
        """Compute pure vertical yaw step `dR = R_post @ R_pre^T` (Kotlin L2230-2243)."""
        a = self.arena
        if a is None:
            return 0.0
        quatToMat3(
            float(qPre[preOff]),
            float(qPre[preOff + 1]),
            float(qPre[preOff + 2]),
            float(qPre[preOff + 3]),
            a.vec9A,
            0,
        )
        quatToMat3(
            float(qPost[postOff]),
            float(qPost[postOff + 1]),
            float(qPost[postOff + 2]),
            float(qPost[postOff + 3]),
            a.vec9B,
            0,
        )
        vA = a.vec9A
        vB = a.vec9B
        vC = a.vec9C
        for r in range(3):
            r3 = r * 3
            b0 = float(vB[r3])
            b1 = float(vB[r3 + 1])
            b2 = float(vB[r3 + 2])
            for c in range(3):
                c3 = c * 3
                vC[r3 + c] = b0 * float(vA[c3]) + b1 * float(vA[c3 + 1]) + b2 * float(vA[c3 + 2])
        return _vertical_yaw_rad_from_mat3(vC, 0)

    # -----------------------------------------------------------------------
    # Paced Zero-Phase Filters & Central 2nd Derivative (Kotlin L2251-2843)
    # -----------------------------------------------------------------------

    def zpFiltFilt1ChPaced(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        dtMed: float,
        tauS: float,
        zeta: float,
        gapResetS: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """1-channel zero-phase continuous-time `filtfilt` in-place on `a.filtFwd[:nSeg]` (Kotlin L2251-2317)."""
        if nSeg < 4 or tauS <= 1e-6:
            return True
        all_idxs = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
        t_all = a.ringTSec[all_idxs]
        t0Abs = float(t_all[0])
        t_rel = t_all - t0Abs

        subsegs = _find_contiguous_subsegs(t_rel, gapResetS)
        dt_den = dtMed if dtMed > 1e-4 else 1e-4
        for subStart, subEnd in subsegs:
            if self.checkAbort(paced, epoch, startSeq):
                return False
            m = subEnd - subStart
            if m >= 8:
                pad = _round_pos_int_clamp(3.0 * tauS / dt_den, 4, min(MAX_PAD, m - 1))
                nExt = m + 2 * pad
                t_sub = t_rel[subStart:subEnd]
                x_sub = a.filtFwd[subStart:subEnd]
                tFirst = float(t_sub[0])
                xFirst = float(x_sub[0])
                l_idx = pad - np.arange(pad, dtype=np.intp)
                a.filtTExt[:pad] = tFirst - (t_sub[l_idx] - tFirst)
                a.filtXExt[:pad] = 2.0 * xFirst - x_sub[l_idx]
                a.filtTExt[pad : pad + m] = t_sub
                a.filtXExt[pad : pad + m] = x_sub
                tLast = float(t_sub[m - 1])
                xLast = float(x_sub[m - 1])
                r_idx = (m - 2) - np.arange(pad, dtype=np.intp)
                a.filtTExt[pad + m : nExt] = tLast + (tLast - t_sub[r_idx])
                a.filtXExt[pad + m : nExt] = 2.0 * xLast - x_sub[r_idx]

                if not self.damp2ExactForwardInPlace1ChPaced(
                    a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq
                ):
                    return False
                if not self.damp2ExactBackwardInPlace1ChPaced(
                    a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq
                ):
                    return False
                a.filtFwd[subStart:subEnd] = a.filtXExt[pad : pad + m]
        return True

    def zpFiltFiltMasked1ChPaced(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        maskBuf: Any,
        maskOff: int,
        minSubLen: int,
        dtMed: float,
        tauS: float,
        zeta: float,
        gapResetS: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Masked 1-channel zero-phase `filtfilt` per clean contiguous sub-segment (Kotlin L2324-2398)."""
        if nSeg < minSubLen or tauS <= 1e-6:
            return True
        all_idxs = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
        t_all = a.ringTSec[all_idxs]
        t0Abs = float(t_all[0])
        t_rel = t_all - t0Abs
        valid = np.asarray(maskBuf[maskOff : maskOff + nSeg]) != 0

        subsegs = _find_masked_subsegs(t_rel, valid, gapResetS)
        dt_den = dtMed if dtMed > 1e-4 else 1e-4
        for subStart, subEnd in subsegs:
            if self.checkAbort(paced, epoch, startSeq):
                return False
            m = subEnd - subStart
            if m >= minSubLen:
                pad = _round_pos_int_clamp(3.0 * tauS / dt_den, 4, min(MAX_PAD, m - 1))
                nExt = m + 2 * pad
                t_sub = t_rel[subStart:subEnd]
                x_sub = a.filtFwd[subStart:subEnd]
                tFirst = float(t_sub[0])
                xFirst = float(x_sub[0])
                l_idx = pad - np.arange(pad, dtype=np.intp)
                a.filtTExt[:pad] = tFirst - (t_sub[l_idx] - tFirst)
                a.filtXExt[:pad] = 2.0 * xFirst - x_sub[l_idx]
                a.filtTExt[pad : pad + m] = t_sub
                a.filtXExt[pad : pad + m] = x_sub
                tLast = float(t_sub[m - 1])
                xLast = float(x_sub[m - 1])
                r_idx = (m - 2) - np.arange(pad, dtype=np.intp)
                a.filtTExt[pad + m : nExt] = tLast + (tLast - t_sub[r_idx])
                a.filtXExt[pad + m : nExt] = 2.0 * xLast - x_sub[r_idx]

                if not self.damp2ExactForwardInPlace1ChPaced(
                    a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq
                ):
                    return False
                if not self.damp2ExactBackwardInPlace1ChPaced(
                    a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq
                ):
                    return False
                a.filtFwd[subStart:subEnd] = a.filtXExt[pad : pad + m]
        return True

    def damp2ExactForwardInPlace1ChPaced(
        self,
        x: np.ndarray,
        t: np.ndarray,
        nExt: int,
        tauS: float,
        zeta: float,
        gapResetS: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """In-place exact continuous-time ZOH forward pass via O(log n) scan (Kotlin L2401-2463)."""
        if nExt <= 1 or tauS <= 1e-6:
            return True
        if self.checkAbort(paced, epoch, startSeq):
            return False
        dt = t[1:nExt] - t[: nExt - 1]
        is_gap, c_ee, c_ev, c_ve, c_vv = _damp2_coeffs_from_dt(dt, tauS, zeta, gapResetS)
        y = _affine_scan_2x2_2d(
            x[:nExt, None], is_gap, c_ee, c_ev, c_ve, c_vv
        )
        x[:nExt] = y[:, 0]
        if paced and self.checkAbort(paced, epoch, startSeq):
            return False
        return True

    def damp2ExactBackwardInPlace1ChPaced(
        self,
        x: np.ndarray,
        t: np.ndarray,
        nExt: int,
        tauS: float,
        zeta: float,
        gapResetS: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """In-place exact continuous-time ZOH backward pass via O(log n) scan (Kotlin L2470-2532)."""
        if nExt <= 1 or tauS <= 1e-6:
            return True
        if self.checkAbort(paced, epoch, startSeq):
            return False
        dt_rev = (t[1:nExt] - t[: nExt - 1])[::-1]
        is_gap, c_ee, c_ev, c_ve, c_vv = _damp2_coeffs_from_dt(dt_rev, tauS, zeta, gapResetS)
        x_rev = x[nExt - 1 :: -1][:, None]
        y_rev = _affine_scan_2x2_2d(x_rev, is_gap, c_ee, c_ev, c_ve, c_vv)
        x[:nExt] = y_rev[::-1, 0]
        if paced and self.checkAbort(paced, epoch, startSeq):
            return False
        return True

    def precomputeCrit2SubsegDtAndExp(
        self,
        a: Any,
        segSeq0: int,
        subStart: int,
        m: int,
        pad: int,
        t0Abs: float,
        wn: float,
        gapResetS: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Precompute reflection-padded `dtC` in `a.filtTExt` and `exp(-wn*dtC)` in `a.filtFwd` (Kotlin L2540-2588)."""
        if self.checkAbort(paced, epoch, startSeq):
            return False
        nExt = m + (pad << 1)
        sub_idxs = (segSeq0 + subStart + np.arange(m, dtype=np.int64)) & RING_MASK
        t_sub = a.ringTSec[sub_idxs] - t0Abs

        dtArr = a.filtTExt
        exArr = a.filtFwd
        if pad > 0:
            tFirst = float(t_sub[0])
            l_idx = pad - np.arange(pad, dtype=np.intp)
            dtArr[:pad] = tFirst - (t_sub[l_idx] - tFirst)
        dtArr[pad : pad + m] = t_sub
        if pad > 0:
            tLast = float(t_sub[m - 1])
            r_idx = (m - 2) - np.arange(pad, dtype=np.intp)
            dtArr[pad + m : nExt] = tLast + (tLast - t_sub[r_idx])

        dt = dtArr[1:nExt] - dtArr[: nExt - 1]
        bad = (dt <= 0.0) | (dt > gapResetS)
        dtC = np.clip(dt, 1e-6, gapResetS)
        dtArr[: nExt - 1] = np.where(bad, -1.0, dtC)
        exArr[: nExt - 1] = np.where(bad, 0.0, np.exp(-wn * dtC))
        return True

    def reflectionPadXInPlace(self, x: np.ndarray, pad: int, m: int) -> None:
        """Odd-reflection pad `x[pad..pad+m-1]` into `[0..pad-1]` and `[pad+m..pad+m+pad-1]` (Kotlin L2591-2602)."""
        if pad <= 0:
            return
        xFirst = float(x[pad])
        twoPad = pad << 1
        x[:pad] = 2.0 * xFirst - x[twoPad : pad : -1]
        rBase = pad + m
        xLast = float(x[rBase - 1])
        stop_r = rBase - 2 - pad
        if stop_r >= 0:
            x[rBase : rBase + pad] = 2.0 * xLast - x[rBase - 2 : stop_r : -1]
        else:
            x[rBase : rBase + pad] = 2.0 * xLast - x[rBase - 2 :: -1]

    def crit2PrecomputedFwdBwdInPlace(
        self,
        x: np.ndarray,
        dtArr: np.ndarray,
        exArr: np.ndarray,
        nExt: int,
        wn: float,
        wn2: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Zero-phase critically-damped forward + backward pass using precomputed `(dtC, ex)` (Kotlin L2608-2675)."""
        if nExt <= 1:
            return True
        if self.checkAbort(paced, epoch, startSeq):
            return False
        dt_v = dtArr[: nExt - 1]
        ex_v = exArr[: nExt - 1]
        is_gap, c_ee, c_ev, c_ve, c_vv = _crit2_coeffs_from_precomputed(dt_v, ex_v, wn, wn2)
        y_fwd = _affine_scan_2x2_2d(x[:nExt, None], is_gap, c_ee, c_ev, c_ve, c_vv)
        y_bwd = _affine_scan_2x2_2d(
            y_fwd[::-1],
            is_gap[::-1],
            c_ee[::-1],
            c_ev[::-1],
            c_ve[::-1],
            c_vv[::-1],
        )[::-1]
        x[:nExt] = y_bwd[:, 0]
        if paced and self.checkAbort(paced, epoch, startSeq):
            return False
        return True

    def runPrecomputedZpSvf4Subseg(
        self,
        a: Any,
        pad: int,
        m: int,
        wn: float,
        wn2: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Execute both zero-phase Crit2 stages (`zpSVF4`) on `a.filtXExt[pad..pad+m-1]` (Kotlin L2678-2695)."""
        nExt = m + (pad << 1)
        self.reflectionPadXInPlace(a.filtXExt, pad, m)
        if not self.crit2PrecomputedFwdBwdInPlace(
            a.filtXExt, a.filtTExt, a.filtFwd, nExt, wn, wn2, epoch, paced, startSeq
        ):
            return False
        self.reflectionPadXInPlace(a.filtXExt, pad, m)
        return self.crit2PrecomputedFwdBwdInPlace(
            a.filtXExt, a.filtTExt, a.filtFwd, nExt, wn, wn2, epoch, paced, startSeq
        )

    def emitSubsegD2Decimated2(
        self,
        a: Any,
        segSeq0: int,
        subStart: int,
        m: int,
        pad: int,
        usePrecomputedDt: bool,
        dstBuf: np.ndarray,
        dstStride: int,
        dstChanOff: int,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Emit 2:1 decimated non-uniform central 2nd derivative into `dstBuf` (Kotlin L2703-2754)."""
        if self.checkAbort(paced, epoch, startSeq):
            return False
        subEnd = subStart + m
        firstEven = (subStart + 1) & (~1)
        if firstEven >= subEnd:
            return True
        even_is = np.arange(firstEven, subEnd, 2, dtype=np.intp)
        dst_pos = (even_is >> 1) * dstStride + dstChanOff
        if m < 3:
            dstBuf[dst_pos] = 0.0
            return True

        ic = np.where(
            even_is == subStart,
            subStart + 1,
            np.where(even_is == subEnd - 1, subEnd - 2, even_is),
        )
        loc = pad + (ic - subStart)
        if usePrecomputedDt:
            h1 = np.maximum(1e-4, a.filtTExt[loc - 1])
            h2 = np.maximum(1e-4, a.filtTExt[loc])
        else:
            t_cur = a.ringTSec[(segSeq0 + ic) & RING_MASK]
            t_prv = a.ringTSec[(segSeq0 + ic - 1) & RING_MASK]
            t_nxt = a.ringTSec[(segSeq0 + ic + 1) & RING_MASK]
            h1 = np.maximum(1e-4, t_cur - t_prv)
            h2 = np.maximum(1e-4, t_nxt - t_cur)

        x = a.filtXExt
        y0 = x[loc]
        d2 = 2.0 * ((x[loc + 1] - y0) / h2 - (y0 - x[loc - 1]) / h1) / (h1 + h2)
        dstBuf[dst_pos] = d2.astype(np.float32)
        return True

    def zpSvf41ChPaced(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        dtMed: float,
        fcHz: float,
        gapResetS: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Two zero-phase Crit2 passes (`zpSVF4`) in-place on `a.filtFwd[:nSeg]` (Kotlin L2757-2803)."""
        tau = 1.0 / (2.0 * math.pi * fcHz)
        if nSeg < 4 or tau <= 1e-6:
            return True
        if nSeg >= 8:
            if self.checkAbort(paced, epoch, startSeq):
                return False
            all_idxs = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
            t_all = a.ringTSec[all_idxs]
            t0Abs = float(t_all[0])
            t_rel = t_all - t0Abs
            dts = np.diff(t_rel)
            hasGap = bool(np.any((dts <= 0.0) | (dts > gapResetS)))
            if not hasGap:
                dt_den = dtMed if dtMed > 1e-4 else 1e-4
                pad = _round_pos_int_clamp(3.0 * tau / dt_den, 4, min(MAX_PAD, nSeg - 1))
                wn = 1.0 / tau
                wn2 = wn * wn
                a.filtXExt[pad : pad + nSeg] = a.filtFwd[:nSeg]
                if not self.precomputeCrit2SubsegDtAndExp(
                    a, segSeq0, 0, nSeg, pad, t0Abs, wn, gapResetS, epoch, paced, startSeq
                ):
                    return False
                if not self.runPrecomputedZpSvf4Subseg(
                    a, pad, nSeg, wn, wn2, epoch, paced, startSeq
                ):
                    return False
                a.filtFwd[:nSeg] = a.filtXExt[pad : pad + nSeg]
                return True
        if not self.zpFiltFilt1ChPaced(
            a, segSeq0, nSeg, dtMed, tau, 1.0, gapResetS, epoch, paced, startSeq
        ):
            return False
        return self.zpFiltFilt1ChPaced(
            a, segSeq0, nSeg, dtMed, tau, 1.0, gapResetS, epoch, paced, startSeq
        )

    def centralD2NonUniform1Ch(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        gapResetS: float,
    ) -> None:
        """Non-uniform 3-point central 2nd derivative of `a.filtFwd[:nSeg]` into `a.filtXExt[:nSeg]` (Kotlin L2809-2843)."""
        if nSeg < 3:
            a.filtXExt[:nSeg] = 0.0
            return
        all_idxs = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
        t_all = a.ringTSec[all_idxs]
        subsegs = _find_contiguous_subsegs(t_all, gapResetS)
        filtFwd = a.filtFwd
        filtXExt = a.filtXExt
        for st, en in subsegs:
            if self.curSolvePaced and self.checkAbortActive():
                return
            m = en - st
            if m < 3:
                filtXExt[st:en] = 0.0
            else:
                t_sub = t_all[st:en]
                y_sub = filtFwd[st:en]
                h1 = np.maximum(1e-4, t_sub[1:-1] - t_sub[:-2])
                h2 = np.maximum(1e-4, t_sub[2:] - t_sub[1:-1])
                y0 = y_sub[1:-1]
                d2 = 2.0 * ((y_sub[2:] - y0) / h2 - (y0 - y_sub[:-2]) / h1) / (h1 + h2)
                filtXExt[st + 1 : en - 1] = d2
                filtXExt[st] = filtXExt[st + 1]
                filtXExt[en - 1] = filtXExt[en - 2]

    # -----------------------------------------------------------------------
    # Streaming 25 Hz Cache Builders (Kotlin L2851-3140)
    # -----------------------------------------------------------------------

    def streamTrackerToCache(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        dtMed: float,
        slot: int,
        dstBuf: np.ndarray,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Stream one tracker (`slot in 0..8`) through 4.2 Hz `zpSVF4` + `d2` -> 25 Hz `dstBuf` (Kotlin L2851-2936)."""
        if nSeg <= 0:
            return True
        cache = getattr(self, "_solveTrkCache", None)
        if cache is not None:
            cached = cache.get((segSeq0, nSeg, slot))
            if cached is not None:
                if paced and self.checkAbort(paced, epoch, startSeq):
                    return False
                dstBuf[: cached.size] = cached
                return True
        nCache = (nSeg + 1) >> 1
        out_arr = self._streamSlotsToCacheArrays(
            a, segSeq0, nSeg, dtMed, (slot,), epoch, paced, startSeq
        )
        if out_arr is None:
            return False
        flat = np.ascontiguousarray(out_arr[0]).ravel()
        dstBuf[: nCache * 12] = flat
        if cache is not None:
            cache[(segSeq0, nSeg, slot)] = flat
        return True

    def _prestreamSegmentTrackers(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        dtMed: float,
        slots: tuple[int, ...],
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Batch-stream all active tracker slots for one segment in a single zpSVF4 pass."""
        cache = getattr(self, "_solveTrkCache", None)
        if cache is None or nSeg <= 0 or not slots:
            return True
        missing = tuple(s for s in slots if (segSeq0, nSeg, s) not in cache)
        if not missing:
            return True
        out_all = self._streamSlotsToCacheArrays(
            a, segSeq0, nSeg, dtMed, missing, epoch, paced, startSeq
        )
        if out_all is None:
            return False
        for si, slot in enumerate(missing):
            cache[(segSeq0, nSeg, slot)] = np.ascontiguousarray(out_all[si]).ravel()
        return True

    def _streamSlotsToCacheArrays(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        dtMed: float,
        slots: tuple[int, ...],
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> Optional[np.ndarray]:
        """Vectorized 4.2 Hz `zpSVF4` + `d2` -> 25 Hz cache builder for 1..9 slots simultaneously."""
        nCache = (nSeg + 1) >> 1
        nSlots = len(slots)
        tau = 1.0 / (2.0 * math.pi * SVF4_FC_HZ)
        wn = 1.0 / tau
        wn2 = wn * wn
        all_idxs = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
        t_all = a.ringTSec[all_idxs]
        t0Abs = float(t_all[0])
        t_rel = t_all - t0Abs

        ring_acc_2d = a.ringImuAcc.reshape((-1, 27))
        ring_q3_2d = a.ringImuQ3.reshape((-1, 27))
        out_all = np.zeros((nSlots, nCache, 12), dtype=np.float32)

        subsegs = _find_contiguous_subsegs(t_rel, GAP_RESET_S)
        dt_den = dtMed if dtMed > 1e-4 else 1e-4
        for subStart, subEnd in subsegs:
            if self.checkAbort(paced, epoch, startSeq):
                return None
            m = subEnd - subStart
            doFilter = nSeg >= 4 and m >= 8
            pad = (
                _round_pos_int_clamp(3.0 * tau / dt_den, 4, min(MAX_PAD, m - 1))
                if doFilter
                else 0
            )
            if doFilter:
                if not self.precomputeCrit2SubsegDtAndExp(
                    a, segSeq0, subStart, m, pad, t0Abs, wn, GAP_RESET_S, epoch, paced, startSeq
                ):
                    return None

            nExt = m + (pad << 1)
            sub_idxs = all_idxs[subStart:subEnd]
            x_all = np.empty((nExt, nSlots * 12), dtype=np.float64)
            for si, slot in enumerate(slots):
                col0 = si * 12
                off3 = slot * 3
                x_all[pad : pad + m, col0 : col0 + 3] = ring_acc_2d[sub_idxs, off3 : off3 + 3]
                q3 = ring_q3_2d[sub_idxs, off3 : off3 + 3].astype(np.float64)
                qx, qy, qz = q3[:, 0], q3[:, 1], q3[:, 2]
                qw = np.sqrt(np.maximum(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
                x_all[pad : pad + m, col0 + 3] = 1.0 - 2.0 * (qy * qy + qz * qz)
                x_all[pad : pad + m, col0 + 4] = 2.0 * (qx * qy - qz * qw)
                x_all[pad : pad + m, col0 + 5] = 2.0 * (qx * qz + qy * qw)
                x_all[pad : pad + m, col0 + 6] = 2.0 * (qx * qy + qz * qw)
                x_all[pad : pad + m, col0 + 7] = 1.0 - 2.0 * (qx * qx + qz * qz)
                x_all[pad : pad + m, col0 + 8] = 2.0 * (qy * qz - qx * qw)
                x_all[pad : pad + m, col0 + 9] = 2.0 * (qx * qz - qy * qw)
                x_all[pad : pad + m, col0 + 10] = 2.0 * (qy * qz + qx * qw)
                x_all[pad : pad + m, col0 + 11] = 1.0 - 2.0 * (qx * qx + qy * qy)

            if doFilter:
                _run_precomputed_zp_svf4_2d(x_all, a.filtTExt, a.filtFwd, pad, m, wn, wn2)
                if paced and self.checkAbort(paced, epoch, startSeq):
                    return None

            firstEven = (subStart + 1) & (~1)
            if firstEven < subEnd:
                even_is = np.arange(firstEven, subEnd, 2, dtype=np.intp)
                out_rows = even_is >> 1
                x_view = x_all.reshape((nExt, nSlots, 12))
                out_all[:, out_rows, 0:3] = (
                    x_view[pad + (even_is - subStart), :, 0:3].transpose(1, 0, 2).astype(np.float32)
                )
                if m < 3:
                    out_all[:, out_rows, 3:12] = 0.0
                else:
                    ic = np.where(
                        even_is == subStart,
                        subStart + 1,
                        np.where(even_is == subEnd - 1, subEnd - 2, even_is),
                    )
                    loc = pad + (ic - subStart)
                    if doFilter:
                        h1 = np.maximum(1e-4, a.filtTExt[loc - 1])
                        h2 = np.maximum(1e-4, a.filtTExt[loc])
                    else:
                        t_cur = t_all[ic]
                        h1 = np.maximum(1e-4, t_cur - t_all[ic - 1])
                        h2 = np.maximum(1e-4, t_all[ic + 1] - t_cur)
                    y0 = x_view[loc, :, 3:12]
                    d2 = (
                        2.0
                        * (
                            (x_view[loc + 1, :, 3:12] - y0) / h2[:, None, None]
                            - (y0 - x_view[loc - 1, :, 3:12]) / h1[:, None, None]
                        )
                        / (h1 + h2)[:, None, None]
                    )
                    out_all[:, out_rows, 3:12] = d2.transpose(1, 0, 2).astype(np.float32)

        return out_all

    def streamHmdToCache(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        dtMed: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Stream cervical neck pivot `p_nk` through 4.2 Hz `zpSVF4` + `d2` -> 25 Hz `a.hmdAhf` (Kotlin L2939-3008)."""
        if nSeg <= 0:
            return True
        tau = 1.0 / (2.0 * math.pi * SVF4_FC_HZ)
        wn = 1.0 / tau
        wn2 = wn * wn
        all_idxs = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
        t_all = a.ringTSec[all_idxs]
        t0Abs = float(t_all[0])
        t_rel = t_all - t0Abs
        hs = float(self.headShiftM)
        nl = float(self.neckLengthM)

        ring_hpos_2d = a.ringHmdPos.reshape((-1, 3))
        ring_hq3_2d = a.ringHmdQ3.reshape((-1, 3))
        hmd_ahf_2d = a.hmdAhf.reshape((-1, 3))

        subsegs = _find_contiguous_subsegs(t_rel, GAP_RESET_S)
        dt_den = dtMed if dtMed > 1e-4 else 1e-4
        for subStart, subEnd in subsegs:
            if self.checkAbort(paced, epoch, startSeq):
                return False
            m = subEnd - subStart
            doFilter = nSeg >= 4 and m >= 8
            pad = (
                _round_pos_int_clamp(3.0 * tau / dt_den, 4, min(MAX_PAD, m - 1))
                if doFilter
                else 0
            )
            if doFilter:
                if not self.precomputeCrit2SubsegDtAndExp(
                    a, segSeq0, subStart, m, pad, t0Abs, wn, GAP_RESET_S, epoch, paced, startSeq
                ):
                    return False

            nExt = m + (pad << 1)
            sub_idxs = all_idxs[subStart:subEnd]
            ph = ring_hpos_2d[sub_idxs].astype(np.float64)
            q3 = ring_hq3_2d[sub_idxs].astype(np.float64)
            qx = q3[:, 0]
            qy = q3[:, 1]
            qz = q3[:, 2]
            qw = np.sqrt(np.maximum(0.0, 1.0 - qx * qx - qy * qy - qz * qz))

            # R column 2 (indices 2, 5, 8) and R column 1 (indices 1, 4, 7)
            r02 = 2.0 * (qx * qz + qy * qw)
            r12 = 2.0 * (qy * qz - qx * qw)
            r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
            r01 = 2.0 * (qx * qy - qz * qw)
            r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
            r21 = 2.0 * (qy * qz + qx * qw)

            x3 = np.empty((nExt, 3), dtype=np.float64)
            x3[pad : pad + m, 0] = ph[:, 0] + hs * r02 - nl * r01
            x3[pad : pad + m, 1] = ph[:, 1] + hs * r12 - nl * r11
            x3[pad : pad + m, 2] = ph[:, 2] + hs * r22 - nl * r21

            if doFilter:
                _run_precomputed_zp_svf4_2d(x3, a.filtTExt, a.filtFwd, pad, m, wn, wn2)
                if paced and self.checkAbort(paced, epoch, startSeq):
                    return False

            firstEven = (subStart + 1) & (~1)
            if firstEven < subEnd:
                even_is = np.arange(firstEven, subEnd, 2, dtype=np.intp)
                out_rows = even_is >> 1
                if m < 3:
                    hmd_ahf_2d[out_rows, :] = 0.0
                else:
                    ic = np.where(
                        even_is == subStart,
                        subStart + 1,
                        np.where(even_is == subEnd - 1, subEnd - 2, even_is),
                    )
                    loc = pad + (ic - subStart)
                    if doFilter:
                        h1 = np.maximum(1e-4, a.filtTExt[loc - 1])
                        h2 = np.maximum(1e-4, a.filtTExt[loc])
                    else:
                        t_cur = t_all[ic]
                        h1 = np.maximum(1e-4, t_cur - t_all[ic - 1])
                        h2 = np.maximum(1e-4, t_all[ic + 1] - t_cur)
                    y0 = x3[loc, :]
                    d2 = (
                        2.0
                        * (
                            (x3[loc + 1, :] - y0) / h2[:, None]
                            - (y0 - x3[loc - 1, :]) / h1[:, None]
                        )
                        / (h1 + h2)[:, None]
                    )
                    hmd_ahf_2d[out_rows, :] = d2.astype(np.float32)
        return True

    def streamComAndWhmdToBufB(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        dtMed: float,
        uCh3: Sequence[float] | np.ndarray,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Stream `[0.25, 0.90] Hz` CoM bandpass (`ah_com`, `ach_com`) & 3 Hz `w_hmd_f` into `a.trkBufB` (Kotlin L3015-3108)."""
        nCache = (nSeg + 1) >> 1
        tau09 = 1.0 / (2.0 * math.pi * 0.90)
        tau025 = 1.0 / (2.0 * math.pi * 0.25)
        hs = float(self.headShiftM)
        nl = float(self.neckLengthM)

        a.trkBufB[COM_ACH_OFF : COM_ACH_OFF + nCache * 3] = 0.0
        if nSeg <= 0:
            return True

        all_idxs = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
        ring_hpos_2d = a.ringHmdPos.reshape((-1, 3))
        ring_hq3_2d = a.ringHmdQ3.reshape((-1, 3))
        hq3_seg = ring_hq3_2d[all_idxs]

        # 1. ah_com[0..2] from p_nk -> zpSVF4(4.2) -> (LP0.90 - LP0.25) -> d2
        for axis in range(3):
            if self.checkAbort(paced, epoch, startSeq):
                return False
            rCol2 = axis * 3 + 2
            rCol1 = axis * 3 + 1
            a.filtFwd[:nSeg] = (
                ring_hpos_2d[all_idxs, axis].astype(np.float64)
                + hs * _unpack_quat3_mat_elem_vec(hq3_seg, rCol2)
                - nl * _unpack_quat3_mat_elem_vec(hq3_seg, rCol1)
            )
            if not self.zpSvf41ChPaced(
                a, segSeq0, nSeg, dtMed, SVF4_FC_HZ, GAP_RESET_S, epoch, paced, startSeq
            ):
                return False
            if not self.bandpass09Minus025InPlace(
                a, segSeq0, nSeg, dtMed, tau09, tau025, epoch, paced, startSeq
            ):
                return False
            self.centralD2NonUniform1Ch(a, segSeq0, nSeg, GAP_RESET_S)
            a.trkBufB[axis : nCache * 3 : 3] = a.filtXExt[0 : nSeg : 2].astype(np.float32)

        # 2. a_com_ch[0..2] from a_w[CHEST=2] -> (LP0.90 - LP0.25) -> add into ach_com
        chAccOff = 2 * 3
        ring_acc_2d = a.ringImuAcc.reshape((-1, 27))
        for axis in range(3):
            if self.checkAbort(paced, epoch, startSeq):
                return False
            a.filtFwd[:nSeg] = ring_acc_2d[all_idxs, chAccOff + axis].astype(np.float64)
            if not self.bandpass09Minus025InPlace(
                a, segSeq0, nSeg, dtMed, tau09, tau025, epoch, paced, startSeq
            ):
                return False
            a.trkBufB[COM_ACH_OFF + axis : COM_ACH_OFF + nCache * 3 : 3] += (
                a.filtFwd[0 : nSeg : 2].astype(np.float32)
            )

        # 3. k_com_ch[r,c] * uCh[c] -> (LP0.90 - LP0.25) -> d2 -> add into ach_com[r]
        chQOff = 2 * 3
        ch_q3_seg = a.ringImuQ3.reshape((-1, 27))[all_idxs, chQOff : chQOff + 3]
        for r in range(3):
            for c in range(3):
                uc = float(uCh3[c])
                if abs(uc) < 1e-9:
                    continue
                if self.checkAbort(paced, epoch, startSeq):
                    return False
                elem = r * 3 + c
                a.filtFwd[:nSeg] = _unpack_quat3_mat_elem_vec(ch_q3_seg, elem)
                if not self.bandpass09Minus025InPlace(
                    a, segSeq0, nSeg, dtMed, tau09, tau025, epoch, paced, startSeq
                ):
                    return False
                self.centralD2NonUniform1Ch(a, segSeq0, nSeg, GAP_RESET_S)
                a.trkBufB[COM_ACH_OFF + r : COM_ACH_OFF + nCache * 3 : 3] += (
                    (a.filtXExt[0 : nSeg : 2] * uc).astype(np.float32)
                )

        # 4. w_hmd_f (3.0 Hz ZP Butterworth of HMD angular speed deg/s) -> trkBufB[COM_WHMD_OFF..]
        a.filtFwd[0] = 0.0
        if nSeg > 1:
            t_all = a.ringTSec[all_idxs]
            dt_w = np.clip(t_all[1:] - t_all[:-1], 1e-4, 0.25)
            qA = hq3_seg[1:].astype(np.float64)
            qB = hq3_seg[:-1].astype(np.float64)
            ax, ay, az = qA[:, 0], qA[:, 1], qA[:, 2]
            bx, by, bz = qB[:, 0], qB[:, 1], qB[:, 2]
            aw = np.sqrt(np.maximum(0.0, 1.0 - ax * ax - ay * ay - az * az))
            bw = np.sqrt(np.maximum(0.0, 1.0 - bx * bx - by * by - bz * bz))
            rw = np.abs(aw * bw + ax * bx + ay * by + az * bz)
            rx = aw * bx - ax * bw - ay * bz + az * by
            ry = aw * by + ax * bz - ay * bw - az * bx
            rz = aw * bz - ax * by + ay * bx - az * bw
            dq = 2.0 * np.arctan2(np.sqrt(rx * rx + ry * ry + rz * rz), rw) * RAD_TO_DEG
            a.filtFwd[1:nSeg] = dq / dt_w
        if not self.zpFiltFilt1ChPaced(
            a,
            segSeq0,
            nSeg,
            dtMed,
            1.0 / (2.0 * math.pi * 3.0),
            Z_BUTTER,
            GAP_RESET_S,
            epoch,
            paced,
            startSeq,
        ):
            return False
        a.trkBufB[COM_WHMD_OFF : COM_WHMD_OFF + nCache] = a.filtFwd[0 : nSeg : 2].astype(
            np.float32
        )
        return True

    def bandpass09Minus025InPlace(
        self,
        a: Any,
        segSeq0: int,
        nSeg: int,
        dtMed: float,
        tau09: float,
        tau025: float,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Replace `a.filtFwd[:nSeg]` with `LP(0.90 Hz) - LP(0.25 Hz)` (Kotlin L3111-3140)."""
        if self.checkAbort(paced, epoch, startSeq):
            return False
        spare_end = COM_SPARE_OFF + nSeg
        a.trkBufB[COM_SPARE_OFF:spare_end] = a.filtFwd[:nSeg].astype(np.float32)
        if not self.zpFiltFilt1ChPaced(
            a, segSeq0, nSeg, dtMed, tau09, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq
        ):
            return False
        # Swap lp09 into COM_SPARE_OFF and restore raw into filtFwd (preserving float32 spare quantization)
        raw_restored = a.trkBufB[COM_SPARE_OFF:spare_end].astype(np.float64)
        a.trkBufB[COM_SPARE_OFF:spare_end] = a.filtFwd[:nSeg].astype(np.float32)
        a.filtFwd[:nSeg] = raw_restored
        if not self.zpFiltFilt1ChPaced(
            a, segSeq0, nSeg, dtMed, tau025, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq
        ):
            return False
        a.filtFwd[:nSeg] = a.trkBufB[COM_SPARE_OFF:spare_end].astype(np.float64) - a.filtFwd[:nSeg]
        return True

# ===========================================================================
# Section from s3_strap_graph.py
# ===========================================================================


WIN_HALF_S: float = 2.0

OVERLAP_DIV: float = 8.0

MIN_EDGE_INFO_BG: float = 35.0

STRAP_LAM: float = 20.0

STRAP_N_IRLS: int = 4

TORSO_K_FROB_MIN: float = 1.2

TORSO_K_FROB_FULL: float = 2.8

Q_ACT_VAR: float = (0.70 * DEG_TO_RAD) * (0.70 * DEG_TO_RAD)

Q_DEAD_VAR: float = (1.50 * DEG_TO_RAD) * (1.50 * DEG_TO_RAD)

YAW_CONT_SIGMA_RAD: float = 0.25 * DEG_TO_RAD

YAW_CONT_CAUCHY_RAD: float = 3.0 * DEG_TO_RAD

YAW_CONT_SLIP_RAD: float = 35.0 * DEG_TO_RAD

YAW_CONT_P_SLIP: float = 0.04

EDGE_PARENT: tuple[int, ...] = (0, 1, 0, 0, 3, 4, 2, 2, 0)

EDGE_CHILD: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 2)

GROUP1_EDGES: tuple[int, ...] = (0, 2, 3, 8)

GROUP2_CHEST_PARENT_EDGES: tuple[int, ...] = (6, 7)

LEG_EDGES: tuple[int, ...] = (4, 5)

TORSO_CHECK_EDGES: tuple[int, ...] = (0, 1, 8)

SFLAG_UPRIGHT_ACT: int = 1 << 2

SFLAG_SIT: int = 1 << 3

SFLAG_KNEEL: int = 1 << 4

SFLAG_LIE: int = 1 << 5

SFLAG_EXIT_SLICE: int = 1 << 6

GV_THLOC: int = 0

GV_THSM: int = 18

GD_UP_F: int = 54

GD_SIT_F: int = 55

GD_KNEEL_F: int = 56

GD_LIE_F: int = 57

GB_WIN_ACT: int = 0

GB_OBSLOC: int = 1

GB_HIP_OK: int = 19

def _cache_step_dt_vec(
    a: Any,
    segSeq0: int,
    nSeg: int,
    j_arr: np.ndarray,
) -> np.ndarray:
    """Vectorized mirror of cacheStepDt over cache index array j_arr."""
    # Kotlin cacheStepDt loop -> NumPy vectorized ring lookup & clip
    i0 = j_arr << 1
    i1 = np.minimum(nSeg - 1, i0 + 2)
    idx0 = (segSeq0 + i0) & RING_MASK
    idx1 = (segSeq0 + i1) & RING_MASK
    dt = np.where(i1 > i0, a.ringTSec[idx1] - a.ringTSec[idx0], 0.04)
    return np.clip(dt, 1e-4, 0.25)

def _interp_grid_yaw_vec(
    a: Any,
    mOff: int,
    mLen: int,
    t_rel: np.ndarray,
    k: int,
) -> np.ndarray:
    """Vectorized mirror of interpGridYawRad (L9329-9345) over relative times t_rel."""
    # Kotlin interpGridYawRad binary search -> np.searchsorted circular interp
    n = t_rel.size
    if mLen <= 0:
        return np.zeros(n, dtype=np.float64)
    th_col = a.gridVec64[
        mOff * GRID_VEC64_STRIDE + GV_THSM + k : (mOff + mLen) * GRID_VEC64_STRIDE
        + GV_THSM
        + k : GRID_VEC64_STRIDE
    ]
    if mLen == 1:
        return np.full(n, float(th_col[0]), dtype=np.float64)
    grid_t = a.gridTG[mOff : mOff + mLen]
    lo = np.searchsorted(grid_t, t_rel, side="left")
    lo = np.minimum(lo, mLen - 1)
    lo_safe = np.maximum(lo, 1)
    t0 = grid_t[lo_safe - 1]
    t1 = grid_t[lo_safe]
    th0 = th_col[lo_safe - 1]
    th1 = th_col[lo_safe]
    frac = np.clip((t_rel - t0) / np.maximum(1e-6, t1 - t0), 0.0, 1.0)
    interp = IkMath.wrapRad(th0 + frac * IkMath.wrapRad(th1 - th0))
    return np.where(lo == 0, th_col[0], interp)

def _compute_kfrob_gate_and_ramp(
    edgeIdx: int,
    kp: np.ndarray,
    kc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized rotational excitation (kFrob) gate matching L3266-3280 / L3433-3447."""
    # Kotlin kpFrobSq/kcFrobSq scalar loop -> NumPy einsum squared Frobenius norm
    kp_frob_sq = np.einsum("ij,ij->i", kp, kp)
    kc_frob_sq = np.einsum("ij,ij->i", kc, kc)
    k_max_sq = np.maximum(kp_frob_sq, kc_frob_sq)
    if edgeIdx == 6 or edgeIdx == 7:
        keep = k_max_sq >= 16.0
        k_ramp = np.ones(int(np.count_nonzero(keep)), dtype=np.float64)
        return keep, k_ramp
    keep = k_max_sq >= 1.44
    k_kept = k_max_sq[keep]
    inv_span = 1.0 / (TORSO_K_FROB_FULL - TORSO_K_FROB_MIN)
    k_ramp = np.where(
        k_kept >= 7.84,
        1.0,
        (np.sqrt(k_kept) - TORSO_K_FROB_MIN) * inv_span,
    )
    return keep, k_ramp

def _huber2d_yaw_align_windows_batch(
    all_tx: np.ndarray,
    all_tz: np.ndarray,
    all_sx: np.ndarray,
    all_sz: np.ndarray,
    is_valid: np.ndarray,
    win_mask: np.ndarray,
    j0_arr: np.ndarray,
    j1_arr: np.ndarray,
    delta_h: float,
    n_iter: int,
    mag_thresh: float,
    fs_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched FP64 Huber-2D yaw alignment over all grid windows in one vectorized pass."""
    m_len = int(win_mask.shape[0])
    out_th = np.zeros(m_len, dtype=np.float64)
    out_inf = np.zeros(m_len, dtype=np.float64)
    out_r2 = np.zeros(m_len, dtype=np.float64)
    n_cache = int(all_tx.shape[0])
    if m_len <= 0 or n_cache <= 0:
        return out_th, out_inf, out_r2

    # Clamp j1 per window if more than HUBER_CAP valid frames fall in [j0, j1)
    j1_eff = j1_arr
    valid_cs = np.empty(n_cache + 1, dtype=np.int64)
    valid_cs[0] = 0
    np.cumsum(is_valid, out=valid_cs[1:])
    v_cnt = valid_cs[j1_arr] - valid_cs[j0_arr]
    if int(v_cnt.max()) > HUBER_CAP:
        j1_eff = j1_arr.copy()
        valid_pos = np.flatnonzero(is_valid)
        over = np.flatnonzero(win_mask & (v_cnt > HUBER_CAP))
        for w in over:
            j1_eff[w] = int(valid_pos[int(valid_cs[int(j0_arr[w])]) + HUBER_CAP - 1]) + 1

    mag_sq = mag_thresh * mag_thresh
    elem_ok = (
        is_valid
        & np.isfinite(all_tx)
        & np.isfinite(all_tz)
        & np.isfinite(all_sx)
        & np.isfinite(all_sz)
        & ((all_tx * all_tx + all_tz * all_tz + all_sx * all_sx + all_sz * all_sz) > mag_sq)
    )
    ok_idx = np.flatnonzero(elem_ok)
    n_ok = int(ok_idx.size)
    if n_ok < 8:
        return out_th, out_inf, out_r2

    ok_cs = np.empty(n_cache + 1, dtype=np.int64)
    ok_cs[0] = 0
    np.cumsum(elem_ok, out=ok_cs[1:])
    c0 = ok_cs[j0_arr]
    c1 = ok_cs[j1_eff]
    n_act = c1 - c0
    act_w = np.flatnonzero(win_mask & (n_act >= 8))
    if act_w.size == 0:
        return out_th, out_inf, out_r2

    comp_tx = all_tx[ok_idx]
    comp_tz = all_tz[ok_idx]
    comp_sx = all_sx[ok_idx]
    comp_sz = all_sz[ok_idx]

    c0_w = c0[act_w]
    n_act_w = n_act[act_w]
    l_max = int(n_act_w.max())
    offs = np.arange(l_max, dtype=np.int64)[None, :]
    m = offs < n_act_w[:, None]
    pos = np.minimum(c0_w[:, None] + offs, n_ok - 1)

    tx = np.where(m, comp_tx[pos], 0.0)
    tz = np.where(m, comp_tz[pos], 0.0)
    sx = np.where(m, comp_sx[pos], 0.0)
    sz = np.where(m, comp_sz[pos], 0.0)

    ts_dot = tx * sx + tz * sz
    ts_crs = sz * tx - sx * tz

    w_cnt = int(act_w.size)
    wk = m.astype(np.float64)
    th = np.zeros(w_cnt, dtype=np.float64)
    alive = np.ones(w_cnt, dtype=np.bool_)
    for _ in range(int(n_iter)):
        dot = np.einsum("ij,ij->i", wk, ts_dot)
        crs = np.einsum("ij,ij->i", wk, ts_crs)
        good = (dot * dot + crs * crs) >= 1e-18
        stop_now = alive & (~good)
        if bool(stop_now.any()):
            th = np.where(stop_now, 0.0, th)
            alive = alive & good
            if not bool(alive.any()):
                break
        th = np.where(alive, np.arctan2(crs, dot), th)
        c = np.cos(th)[:, None]
        s = np.sin(th)[:, None]
        rx = (c * sx + s * sz) - tx
        rz = (-s * sx + c * sz) - tz
        wk_new = np.where(m, 1.0 / np.maximum(delta_h, np.hypot(rx, rz)), 0.0)
        wk = np.where(alive[:, None], wk_new, wk)

    c = np.cos(th)[:, None]
    s = np.sin(th)[:, None]
    rx = c * sx + s * sz
    rz = -s * sx + c * sz
    d = tx * rx + tz * rz
    info = np.einsum("ij,ij->i", wk, d)
    num = np.sum(d, axis=1)
    s_t = np.sum(tx * tx + tz * tz, axis=1)
    s_r = np.sum(rx * rx + rz * rz, axis=1)

    inv_fs = 1.0 / max(float(fs_scale), 1e-6)
    out_th[act_w] = ((th + math.pi) % (2.0 * math.pi)) - math.pi
    out_inf[act_w] = np.maximum(0.0, info * inv_fs)
    out_r2[act_w] = num / (np.sqrt(s_t * s_r) + 1e-12)
    return out_th, out_inf, out_r2


class _StrapAndSpatialGraphMixin:
    """Slice 3B methods from BackgroundReferenceEstimator.kt L3146-4414."""

    def solveEdgeStrapFromCache(
        self,
        a: Any,
        edgeIdx: int,
        segOff: int,
        segSeq0: int,
        nSeg: int,
        nCache: int,
        useAlign: bool,
        mOff: int,
        mLen: int,
        usePrior: bool,
        outU6: np.ndarray,
        outUOff: int,
        outG36: Optional[np.ndarray],
        outGOff: int,
        outRhs6: Optional[np.ndarray],
        outRhsOff: int,
    ) -> float:
        """Cauchy-4 IRLS 6-DOF strap lever-arm solver using cached 25 Hz trkBufA/trkBufB."""
        uPrOff = edgeIdx * 6
        gPrOff = edgeIdx * 36
        p = EDGE_PARENT[edgeIdx]
        c = EDGE_CHILD[edgeIdx]

        if nCache > 0 and self.checkAbortActive():
            return -1.0

        # Count upright-active 25 Hz samples (L3170-3175)
        if nCache > 0:
            flags = (
                a.segFlags[segOff : segOff + (nCache << 1) : 2].astype(np.int32) & 0xFF
            )
            act_j = np.flatnonzero((flags & SFLAG_UPRIGHT_ACT) != 0)
            nAct = int(act_j.size)
        else:
            act_j = np.empty(0, dtype=np.int64)
            nAct = 0

        if nAct < 12:
            if outG36 is not None:
                outG36[outGOff : outGOff + 36] = 0.0
            if outRhs6 is not None:
                outRhs6[outRhsOff : outRhsOff + 6] = 0.0
            if usePrior:
                a.mat6A[:36] = a.gRun[gPrOff : gPrOff + 36]
                a.mat6A[0:36:7] += STRAP_LAM
                a.vec6A[:6] = (
                    a.rhsRun[uPrOff : uPrOff + 6]
                    + STRAP_LAM * self.uNom[uPrOff : uPrOff + 6]
                )
                if IkMath.solveSpdCholeskyInPlace(6, a.mat6A, a.vec6A, a.vec6B, a.mat6B):
                    self.clampEdgeAnatomical(edgeIdx, a.vec6B)
                    outU6[outUOff : outUOff + 6] = a.vec6B[:6]
                else:
                    outU6[outUOff : outUOff + 6] = self.uNom[uPrOff : uPrOff + 6]
                return float(
                    self.cyclicJacobi6x6Eigenvalues(a.gRun, gPrOff, a.vec6C, a.mat6C)
                )
            outU6[outUOff : outUOff + 6] = self.uNom[uPrOff : uPrOff + 6]
            return 0.0

        # Initialize u from nominal prior (L3199-3200)
        a.vec6B[:6] = self.uNom[uPrOff : uPrOff + 6]
        t0Abs = float(a.ringTSec[self.ringIdx(segSeq0)])

        # Precompute IRLS-invariant design rows A (M, 3, 6), targets y (M, 3), and gates
        # Kotlin L3210-3313 per-sample loop -> pre-filtered NumPy FP64 design tensor
        trkA_act = a.trkBufA[: nCache * 12].reshape(nCache, 12)[act_j].astype(np.float64)
        trkB_act = a.trkBufB[: nCache * 12].reshape(nCache, 12)[act_j].astype(np.float64)
        keep, k_ramp = _compute_kfrob_gate_and_ramp(
            edgeIdx, trkA_act[:, 3:12], trkB_act[:, 3:12]
        )
        m_cnt = int(k_ramp.size)

        if m_cnt > 0:
            j_k = act_j[keep]
            trkA = trkA_act[keep]
            trkB = trkB_act[keep]
            dt_eff = _cache_step_dt_vec(a, segSeq0, nSeg, j_k)
            base_w = dt_eff * k_ramp

            apx = trkA[:, 0]
            apy = trkA[:, 1]
            apz = trkA[:, 2]
            acx = trkB[:, 0]
            acy = trkB[:, 1]
            acz = trkB[:, 2]
            kp = trkA[:, 3:12].reshape(m_cnt, 3, 3)
            kc = trkB[:, 3:12].reshape(m_cnt, 3, 3)

            A = np.empty((m_cnt, 3, 6), dtype=np.float64)
            y = np.empty((m_cnt, 3), dtype=np.float64)
            if useAlign:
                t_rel = a.ringTSec[(segSeq0 + (j_k << 1)) & RING_MASK] - t0Abs
                thP = _interp_grid_yaw_vec(a, mOff, mLen, t_rel, p)
                thC = _interp_grid_yaw_vec(a, mOff, mLen, t_rel, c)
                cp = np.cos(thP)
                sp = np.sin(thP)
                cc = np.cos(thC)
                sc = np.sin(thC)

                napx = cp * apx + sp * apz
                napz = -sp * apx + cp * apz
                nacx = cc * acx + sc * acz
                nacz = -sc * acx + cc * acz
                y[:, 0] = nacx - napx
                y[:, 1] = acy - apy
                y[:, 2] = nacz - napz

                A[:, 0, 0:3] = cp[:, None] * kp[:, 0, :] + sp[:, None] * kp[:, 2, :]
                A[:, 0, 3:6] = -(cc[:, None] * kc[:, 0, :] + sc[:, None] * kc[:, 2, :])
                A[:, 1, 0:3] = kp[:, 1, :]
                A[:, 1, 3:6] = -kc[:, 1, :]
                A[:, 2, 0:3] = -sp[:, None] * kp[:, 0, :] + cp[:, None] * kp[:, 2, :]
                A[:, 2, 3:6] = -(-sc[:, None] * kc[:, 0, :] + cc[:, None] * kc[:, 2, :])
            else:
                y[:, 0] = acx - apx
                y[:, 1] = acy - apy
                y[:, 2] = acz - apz
                A[:, :, 0:3] = kp
                A[:, :, 3:6] = -kc

            d_sc = 0.25 + 0.25 * np.sqrt(np.einsum("mi,mi->m", y, y))
            inv_dsc2 = 1.0 / (d_sc * d_sc)
            X = A.reshape(m_cnt * 3, 6)
            yv = y.reshape(m_cnt * 3)
        else:
            base_w = np.empty(0, dtype=np.float64)
            inv_dsc2 = np.empty(0, dtype=np.float64)
            X = np.empty((0, 6), dtype=np.float64)
            y = np.empty((0, 3), dtype=np.float64)
            yv = np.empty(0, dtype=np.float64)

        for it in range(STRAP_N_IRLS):
            if nCache > 0 and self.checkAbortActiveNow():
                return -1.0
            if m_cnt > 0:
                # Kotlin Cauchy-4 IRLS rank-1 Gram loop -> BLAS X^T (w * X)
                u6 = a.vec6B[:6]
                r = y - (X @ u6).reshape(m_cnt, 3)
                r_sq = np.einsum("mi,mi->m", r, r)
                rat = r_sq * inv_dsc2
                wt = base_w / (1.0 + rat * rat)
                w3 = np.repeat(wt, 3)
                G6 = X.T @ (w3[:, None] * X)
                G6 = 0.5 * (G6 + G6.T)
                rhs6 = X.T @ (w3 * yv)
                a.mat6A[:36] = G6.ravel()
                a.vec6A[:6] = rhs6
            else:
                a.mat6A[:36] = 0.0
                a.vec6A[:6] = 0.0

            # Save final iteration G_data and rhs_data before adding prior + ridge (L3339-3342)
            if it == STRAP_N_IRLS - 1:
                if outG36 is not None:
                    outG36[outGOff : outGOff + 36] = a.mat6A[:36]
                if outRhs6 is not None:
                    outRhs6[outRhsOff : outRhsOff + 6] = a.vec6A[:6]

            if usePrior:
                a.mat6C[:36] = a.mat6A[:36] + a.gRun[gPrOff : gPrOff + 36]
                a.vec6D[:6] = (
                    a.vec6A[:6]
                    + a.rhsRun[uPrOff : uPrOff + 6]
                    + STRAP_LAM * self.uNom[uPrOff : uPrOff + 6]
                )
            else:
                a.mat6C[:36] = a.mat6A[:36]
                a.vec6D[:6] = a.vec6A[:6] + STRAP_LAM * self.uNom[uPrOff : uPrOff + 6]

            a.mat6D[:36] = a.mat6C[:36]
            a.mat6C[0:36:7] += STRAP_LAM

            if not IkMath.solveSpdCholeskyInPlace(6, a.mat6C, a.vec6D, a.vec6B, a.mat6B):
                a.vec6B[:6] = self.uNom[uPrOff : uPrOff + 6]
                break

        self.clampEdgeAnatomical(edgeIdx, a.vec6B)
        outU6[outUOff : outUOff + 6] = a.vec6B[:6]
        return float(self.cyclicJacobi6x6Eigenvalues(a.mat6D, 0, a.vec6C, a.mat6B))

    def accumulateExitingEdgeGram(
        self,
        a: Any,
        edgeIdx: int,
        segOff: int,
        segSeq0: int,
        nSeg: int,
        nCache: int,
        mOff: int,
        mLen: int,
        uFullOff: int,
    ) -> int:
        """Accumulates strictly exiting-slice Cauchy-4 (G_exit, rhs_exit) (zero overlap double-counting)."""
        p = EDGE_PARENT[edgeIdx]
        c = EDGE_CHILD[edgeIdx]
        gOff = edgeIdx * 36
        rOff = edgeIdx * 6
        u = a.uPass1[uFullOff : uFullOff + 6]
        t0Abs = float(a.ringTSec[self.ringIdx(segSeq0)])

        a.mat6A[:36] = 0.0
        a.vec6A[:6] = 0.0
        if nCache <= 0:
            return 0
        if self.checkAbortActiveNow():
            return -1

        flags = a.segFlags[segOff : segOff + (nCache << 1) : 2].astype(np.int32) & 0xFF
        mask = ((flags & SFLAG_UPRIGHT_ACT) != 0) & ((flags & SFLAG_EXIT_SLICE) != 0)
        act_j = np.flatnonzero(mask)
        if act_j.size == 0:
            return 0

        trkA_act = a.trkBufA[: nCache * 12].reshape(nCache, 12)[act_j].astype(np.float64)
        trkB_act = a.trkBufB[: nCache * 12].reshape(nCache, 12)[act_j].astype(np.float64)
        keep, k_ramp = _compute_kfrob_gate_and_ramp(
            edgeIdx, trkA_act[:, 3:12], trkB_act[:, 3:12]
        )
        count = int(k_ramp.size)
        if count == 0:
            return 0

        j_k = act_j[keep]
        trkA = trkA_act[keep]
        trkB = trkB_act[keep]
        dt_eff = _cache_step_dt_vec(a, segSeq0, nSeg, j_k)
        t_rel = a.ringTSec[(segSeq0 + (j_k << 1)) & RING_MASK] - t0Abs
        thP = _interp_grid_yaw_vec(a, mOff, mLen, t_rel, p)
        thC = _interp_grid_yaw_vec(a, mOff, mLen, t_rel, c)
        cp = np.cos(thP)
        sp = np.sin(thP)
        cc = np.cos(thC)
        sc = np.sin(thC)

        apx0 = trkA[:, 0]
        apy = trkA[:, 1]
        apz0 = trkA[:, 2]
        acx0 = trkB[:, 0]
        acy = trkB[:, 1]
        acz0 = trkB[:, 2]
        y = np.empty((count, 3), dtype=np.float64)
        y[:, 0] = (cc * acx0 + sc * acz0) - (cp * apx0 + sp * apz0)
        y[:, 1] = acy - apy
        y[:, 2] = (-sc * acx0 + cc * acz0) - (-sp * apx0 + cp * apz0)

        kp = trkA[:, 3:12].reshape(count, 3, 3)
        kc = trkB[:, 3:12].reshape(count, 3, 3)
        A = np.empty((count, 3, 6), dtype=np.float64)
        A[:, 0, 0:3] = cp[:, None] * kp[:, 0, :] + sp[:, None] * kp[:, 2, :]
        A[:, 0, 3:6] = -(cc[:, None] * kc[:, 0, :] + sc[:, None] * kc[:, 2, :])
        A[:, 1, 0:3] = kp[:, 1, :]
        A[:, 1, 3:6] = -kc[:, 1, :]
        A[:, 2, 0:3] = -sp[:, None] * kp[:, 0, :] + cp[:, None] * kp[:, 2, :]
        A[:, 2, 3:6] = -(-sc[:, None] * kc[:, 0, :] + cc[:, None] * kc[:, 2, :])

        # Kotlin accumulateExitingEdgeGram rank-1 loop -> BLAS Gram X^T (w * X)
        X = A.reshape(count * 3, 6)
        yv = y.reshape(count * 3)
        r = y - (X @ u).reshape(count, 3)
        d_sc = 0.25 + 0.25 * np.sqrt(np.einsum("mi,mi->m", y, y))
        rat = np.einsum("mi,mi->m", r, r) / (d_sc * d_sc)
        wt = (dt_eff * k_ramp) / (1.0 + rat * rat)
        w3 = np.repeat(wt, 3)
        G6 = X.T @ (w3[:, None] * X)
        G6 = 0.5 * (G6 + G6.T)
        rhs6 = X.T @ (w3 * yv)

        a.mat6A[:36] = G6.ravel()
        a.vec6A[:6] = rhs6
        a.gExitNext[gOff : gOff + 36] += a.mat6A[:36]
        a.rhsExitNext[rOff : rOff + 6] += a.vec6A[:6]
        return count

    def solveChestHeadUFromCache(
        self,
        a: Any,
        segOff: int,
        segSeq0: int,
        nSeg: int,
        nCache: int,
        useAlign: bool,
        mOff: int,
        mLen: int,
        outUCh3: np.ndarray,
    ) -> bool:
        """Zero-alloc 3-DOF CHEST->HMD lever-arm solver using trkBufA (CHEST=2) + hmdAhf."""
        lamCh = max(STRAP_LAM, 120.0)
        u = np.array(self.uChNom[:3], dtype=np.float64)
        t0Abs = float(a.ringTSec[self.ringIdx(segSeq0)])

        if nCache > 0:
            flags = (
                a.segFlags[segOff : segOff + (nCache << 1) : 2].astype(np.int32) & 0xFF
            )
            act_j = np.flatnonzero((flags & SFLAG_UPRIGHT_ACT) != 0)
            m_cnt = int(act_j.size)
        else:
            act_j = np.empty(0, dtype=np.int64)
            m_cnt = 0

        if m_cnt > 0:
            dt_eff = _cache_step_dt_vec(a, segSeq0, nSeg, act_j)
            trkA = a.trkBufA[: nCache * 12].reshape(nCache, 12)[act_j].astype(np.float64)
            hmd = a.hmdAhf[: nCache * 3].reshape(nCache, 3)[act_j].astype(np.float64)

            ax = trkA[:, 0]
            ay = trkA[:, 1]
            az = trkA[:, 2]
            k_mat = trkA[:, 3:12].reshape(m_cnt, 3, 3)

            A = np.empty((m_cnt, 3, 3), dtype=np.float64)
            y = np.empty((m_cnt, 3), dtype=np.float64)
            if useAlign:
                t_rel = a.ringTSec[(segSeq0 + (act_j << 1)) & RING_MASK] - t0Abs
                th2 = _interp_grid_yaw_vec(a, mOff, mLen, t_rel, 2)
                c2 = np.cos(th2)
                s2 = np.sin(th2)
                nax = c2 * ax + s2 * az
                naz = -s2 * ax + c2 * az
                y[:, 0] = hmd[:, 0] - nax
                y[:, 1] = hmd[:, 1] - ay
                y[:, 2] = hmd[:, 2] - naz
                A[:, 0, :] = c2[:, None] * k_mat[:, 0, :] + s2[:, None] * k_mat[:, 2, :]
                A[:, 1, :] = k_mat[:, 1, :]
                A[:, 2, :] = -s2[:, None] * k_mat[:, 0, :] + c2[:, None] * k_mat[:, 2, :]
            else:
                y[:, 0] = hmd[:, 0] - ax
                y[:, 1] = hmd[:, 1] - ay
                y[:, 2] = hmd[:, 2] - az
                A[:] = k_mat

            d_sc = 0.25 + 0.25 * np.sqrt(np.einsum("mi,mi->m", y, y))
            inv_dsc2 = 1.0 / (d_sc * d_sc)
            X = A.reshape(m_cnt * 3, 3)
            yv = y.reshape(m_cnt * 3)
        else:
            dt_eff = np.empty(0, dtype=np.float64)
            inv_dsc2 = np.empty(0, dtype=np.float64)
            X = np.empty((0, 3), dtype=np.float64)
            y = np.empty((0, 3), dtype=np.float64)
            yv = np.empty(0, dtype=np.float64)

        for _ in range(STRAP_N_IRLS):
            if nCache > 0 and self.checkAbortActiveNow():
                return False
            if m_cnt > 0:
                # Kotlin 3-DOF Cauchy-4 rank-1 loop -> BLAS Gram X^T (w * X)
                r = y - (X @ u).reshape(m_cnt, 3)
                rat = np.einsum("mi,mi->m", r, r) * inv_dsc2
                wt = dt_eff / (1.0 + rat * rat)
                w3 = np.repeat(wt, 3)
                G3 = X.T @ (w3[:, None] * X)
                G3 = 0.5 * (G3 + G3.T)
                rhs3 = X.T @ (w3 * yv)
                a.vec9A[:9] = G3.ravel()
                a.vec9B[:3] = rhs3
            else:
                a.vec9A[:9] = 0.0
                a.vec9B[:3] = 0.0

            a.vec9A[0] += lamCh
            a.vec9A[4] += lamCh
            a.vec9A[8] += lamCh
            a.vec9B[0] += lamCh * self.uChNom[0]
            a.vec9B[1] += lamCh * self.uChNom[1]
            a.vec9B[2] += lamCh * self.uChNom[2]

            if not IkMath.solveSpdCholeskyInPlace(3, a.vec9A, a.vec9B, a.vec9C, a.vec9D):
                u[:] = self.uChNom[:3]
                break
            u[:] = a.vec9C[:3]

        nrm = math.sqrt(float(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]))
        if nrm > 0.45 and nrm > 1e-12:
            s = 0.45 / nrm
            u[0] *= s
            u[1] *= s
            u[2] *= s
        outUCh3[0] = u[0]
        outUCh3[1] = u[1]
        outUCh3[2] = u[2]
        return True

    def accumulateRank1(
        self,
        g36: np.ndarray,
        rhs6: np.ndarray,
        row6: np.ndarray,
        y: float,
        wt: float,
    ) -> None:
        """Symmetric 6x6 rank-1 normal-equation accumulation (L3596-3607)."""
        # Kotlin accumulateRank1 -> NumPy symmetric outer product
        r = np.asarray(row6[:6], dtype=np.float64)
        wr = float(wt) * r
        rhs6[:6] += wr * float(y)
        m = np.outer(wr, r)
        m = np.triu(m) + np.triu(m, 1).T
        g36[:36] += m.ravel()

    def accumulateRank13(
        self,
        g9: np.ndarray,
        rhs3: np.ndarray,
        a0: float,
        a1: float,
        a2: float,
        y: float,
        wt: float,
    ) -> None:
        """3x3 rank-1 normal-equation accumulation (L3609-3625)."""
        w0 = wt * a0
        w1 = wt * a1
        w2 = wt * a2
        rhs3[0] += w0 * y
        rhs3[1] += w1 * y
        rhs3[2] += w2 * y
        g9[0] += w0 * a0
        g9[1] += w0 * a1
        g9[2] += w0 * a2
        g9[3] += w1 * a0
        g9[4] += w1 * a1
        g9[5] += w1 * a2
        g9[6] += w2 * a0
        g9[7] += w2 * a1
        g9[8] += w2 * a2

    def clampEdgeAnatomical(self, e: int, u6: np.ndarray) -> None:
        """Anatomical box & norm clamp for 6-DOF edge strap lever arms (L3627-3667)."""
        frac = 0.15
        if e == 0:
            u6[1] = min(max(float(u6[1]), -0.02), float(self.boneHipLen))
            u6[4] = min(float(u6[4]), 0.02)
        elif e == 1 or e == EDGE_HIP_CHEST_DIRECT:
            u6[1] = max(float(u6[1]), -0.02)
            u6[4] = min(float(u6[4]), -frac * float(self.boneLCh))
        elif e == 2 or e == 3:
            u6[4] = max(float(u6[4]), frac * float(self.boneUpperLegLen))
        elif e == 4 or e == 5:
            u6[1] = min(float(u6[1]), -frac * float(self.boneUpperLegLen))
            u6[4] = max(float(u6[4]), frac * float(self.boneLowerLegLen))
        elif e == 6 or e == 7:
            u6[4] = max(float(u6[4]), frac * float(self.boneUpperArmLen))

        np_nrm = math.sqrt(
            float(u6[0] * u6[0] + u6[1] * u6[1] + u6[2] * u6[2])
        )
        if np_nrm > 0.35 and np_nrm > 1e-12:
            s = 0.35 / np_nrm
            u6[0] *= s
            u6[1] *= s
            u6[2] *= s

        nc_nrm = math.sqrt(
            float(u6[3] * u6[3] + u6[4] * u6[4] + u6[5] * u6[5])
        )
        if nc_nrm > 0.45 and nc_nrm > 1e-12:
            s = 0.45 / nc_nrm
            u6[3] *= s
            u6[4] *= s
            u6[5] *= s

    def cacheStepDt(self, a: Any, segSeq0: int, nSeg: int, j: int) -> float:
        """Effective 25 Hz cache step dt clamped to [1e-4, 0.25] s (L3669-3674)."""
        i0 = j << 1
        i1 = min(nSeg - 1, i0 + 2)
        if i1 > i0:
            dt = float(
                a.ringTSec[self.ringIdx(segSeq0 + i1)]
                - a.ringTSec[self.ringIdx(segSeq0 + i0)]
            )
        else:
            dt = 0.04
        return min(max(dt, 1e-4), 0.25)

    def computeCalEdgeYawFromCache(
        self,
        a: Any,
        edgeIdx: int,
        segOff: int,
        segSeq0: int,
        nSeg: int,
        nCache: int,
        durS: float,
        u6Off: int,
    ) -> None:
        """Optional quality-gated cal_edge_yaw extraction on an already-cached edge pair."""
        if nCache <= 0 or self.checkAbortActive():
            return
        t0Abs = float(a.ringTSec[self.ringIdx(segSeq0)])
        calEndS = min(60.0, max(20.0, 0.45 * durS))
        u0 = float(a.uPass1[u6Off + 0])
        u1 = float(a.uPass1[u6Off + 1])
        u2 = float(a.uPass1[u6Off + 2])
        u3 = float(a.uPass1[u6Off + 3])
        u4 = float(a.uPass1[u6Off + 4])
        u5 = float(a.uPass1[u6Off + 5])

        # Exact break on first tRel > calEndS (L3697-3704)
        j_all = np.arange(nCache, dtype=np.int64)
        t_rel = a.ringTSec[(segSeq0 + (j_all << 1)) & RING_MASK] - t0Abs
        over = np.flatnonzero(t_rel > calEndS)
        jEnd = int(over[0]) if over.size > 0 else nCache
        if jEnd <= 0:
            return

        flags = a.segFlags[segOff : segOff + (jEnd << 1) : 2].astype(np.int32) & 0xFF
        act_j = np.flatnonzero((flags & SFLAG_UPRIGHT_ACT) != 0)
        nCal = int(act_j.size)
        if nCal < 40:
            return

        stride = max(1, (nCal + HUBER_CAP - 1) // HUBER_CAP)
        sel_j = act_j[::stride][:HUBER_CAP]
        cnt = int(sel_j.size)

        # Kotlin L3716-3744 -> vectorized FP64 lever-arm acceleration projection
        trkA = a.trkBufA[: nCache * 12].reshape(nCache, 12)[sel_j].astype(np.float64)
        trkB = a.trkBufB[: nCache * 12].reshape(nCache, 12)[sel_j].astype(np.float64)
        a.huberTx[:cnt] = (
            trkA[:, 0] + trkA[:, 3] * u0 + trkA[:, 4] * u1 + trkA[:, 5] * u2
        )
        a.huberTz[:cnt] = (
            trkA[:, 2] + trkA[:, 9] * u0 + trkA[:, 10] * u1 + trkA[:, 11] * u2
        )
        a.huberSx[:cnt] = (
            trkB[:, 0] + trkB[:, 3] * u3 + trkB[:, 4] * u4 + trkB[:, 5] * u5
        )
        a.huberSz[:cnt] = (
            trkB[:, 2] + trkB[:, 9] * u3 + trkB[:, 10] * u4 + trkB[:, 11] * u5
        )

        self.huber2dYawAlign3Out(
            a.huberTx,
            a.huberTz,
            a.huberSx,
            a.huberSz,
            cnt,
            a.huberActIdx,
            a.huberW,
            0.5,
            6,
            0.25,
            1.0 / float(stride),
            a.vec9A,
        )
        minCalInf = min(max(12.0 * (nCal / 25.0), 120.0), 180.0)
        if float(a.vec9A[1]) >= minCalInf and float(a.vec9A[2]) >= 0.80:
            a.calEdgeYaw[edgeIdx] = a.vec9A[0]
            a.calEdgeLocked[edgeIdx] = True

    # -----------------------------------------------------------------------
    # Spatial 9x9 S^1 Factor Graph, Edge Streaming, Fix A & Fix B (L3761-4414)
    # -----------------------------------------------------------------------

    def markHipWindowRmsGate(
        self,
        a: Any,
        segOff: int,
        segSeq0: int,
        nCache: int,
        mOff: int,
        mLen: int,
    ) -> None:
        """Marks per-grid hip acceleration RMS & posture-fraction gates (L3761-3816)."""
        if mLen <= 0:
            return
        t0Abs = float(a.ringTSec[self.ringIdx(segSeq0)])
        tc_arr = a.gridTG[mOff : mOff + mLen]

        if nCache > 0:
            j_all = np.arange(nCache, dtype=np.int64)
            t_rel = a.ringTSec[(segSeq0 + (j_all << 1)) & RING_MASK] - t0Abs
            flags = (
                a.segFlags[segOff : segOff + (nCache << 1) : 2].astype(np.int32) & 0xFF
            )
            is_up = (flags & SFLAG_UPRIGHT_ACT) != 0
            is_sit = (flags & SFLAG_SIT) != 0
            is_kneel = (flags & SFLAG_KNEEL) != 0
            is_lie = (flags & SFLAG_LIE) != 0

            trkA = a.trkBufA[: nCache * 12].reshape(nCache, 12)
            ax = trkA[:, 0].astype(np.float64)
            ay = trkA[:, 1].astype(np.float64)
            az = trkA[:, 2].astype(np.float64)
            axz2 = np.where(is_up, ax * ax + az * az, 0.0)
            ay2 = np.where(is_up, ay * ay, 0.0)
            a2 = axz2 + ay2

            # Kotlin findCacheStartIdx + upper bound -> np.searchsorted window slices
            j0_arr = np.searchsorted(t_rel, tc_arr - WIN_HALF_S, side="left")
            j1_arr = np.maximum(
                j0_arr, np.searchsorted(t_rel, tc_arr + WIN_HALF_S, side="right")
            )
        else:
            is_up = np.empty(0, dtype=np.bool_)
            is_sit = np.empty(0, dtype=np.bool_)
            is_kneel = np.empty(0, dtype=np.bool_)
            is_lie = np.empty(0, dtype=np.bool_)
            axz2 = np.empty(0, dtype=np.float64)
            ay2 = np.empty(0, dtype=np.float64)
            a2 = np.empty(0, dtype=np.float64)
            j0_arr = np.zeros(mLen, dtype=np.int64)
            j1_arr = np.zeros(mLen, dtype=np.int64)

        f32_one = np.float32(1.0)
        f32_zero = np.float32(0.0)
        f32_thresh = np.float32(0.45)

        for lm in range(mLen):
            if (lm & 7) == 0 and self.checkAbortActiveNow():
                return
            gm = mOff + lm
            j0 = int(j0_arr[lm])
            j1 = int(j1_arr[lm])
            nWin = j1 - j0
            if nWin > 0:
                nUp = int(np.count_nonzero(is_up[j0:j1]))
                nSit = int(np.count_nonzero(is_sit[j0:j1]))
                nKneel = int(np.count_nonzero(is_kneel[j0:j1]))
                nLie = int(np.count_nonzero(is_lie[j0:j1]))
                invN = f32_one / np.float32(nWin)
            else:
                nUp = 0
                nSit = 0
                nKneel = 0
                nLie = 0
                invN = f32_zero

            dOff = gm * GRID_DIAG32_STRIDE
            up_f = np.float32(nUp) * invN
            a.gridDiag32[dOff + GD_UP_F] = up_f
            a.gridDiag32[dOff + GD_SIT_F] = np.float32(nSit) * invN
            a.gridDiag32[dOff + GD_KNEEL_F] = np.float32(nKneel) * invN
            a.gridDiag32[dOff + GD_LIE_F] = np.float32(nLie) * invN

            passed = 0
            if nWin >= 5 and nUp >= 6 and up_f >= f32_thresh:
                sumA2 = float(np.sum(a2[j0:j1]))
                sumAy2 = float(np.sum(ay2[j0:j1]))
                sumAxz2 = float(np.sum(axz2[j0:j1]))
                acRms = math.sqrt(sumA2 / nUp)
                ayRms = math.sqrt(sumAy2 / nUp)
                axzRms = math.sqrt(sumAxz2 / nUp)
                if 0.16 <= acRms <= 2.40 and ayRms <= 2.0 * max(axzRms, 0.05):
                    passed = 1
            a.gridByte[gm * GRID_BYTE_STRIDE + GB_HIP_OK] = passed

    def extractEdgeWindowObsFromCache(
        self,
        a: Any,
        edgeIdx: int,
        segOff: int,
        segSeq0: int,
        nCache: int,
        mOff: int,
        mLen: int,
        uArr: np.ndarray,
        uOff: int,
        applyCalDebias: bool,
    ) -> bool:
        """Extracts per-grid Huber-2D edge yaw observations from cached trkBufA/trkBufB."""
        if mLen <= 0:
            return True
        u0 = float(uArr[uOff + 0])
        u1 = float(uArr[uOff + 1])
        u2 = float(uArr[uOff + 2])
        u3 = float(uArr[uOff + 3])
        u4 = float(uArr[uOff + 4])
        u5 = float(uArr[uOff + 5])
        t0Abs = float(a.ringTSec[self.ringIdx(segSeq0)])

        if applyCalDebias and not bool(a.calEdgeLocked[edgeIdx]):
            obs_slice = a.gridObs[
                mOff * GRID_OBS_STRIDE : (mOff + mLen) * GRID_OBS_STRIDE
            ].reshape(mLen, GRID_OBS_STRIDE)
            obs_slice[:, GOBS_DNET + edgeIdx] = 0.0
            obs_slice[:, GOBS_INFE + edgeIdx] = 0.0
            obs_slice[:, GOBS_RE + edgeIdx] = 0.0
            return True

        calYaw = (
            float(a.calEdgeYaw[edgeIdx])
            if (applyCalDebias and bool(a.calEdgeLocked[edgeIdx]))
            else 0.0
        )

        # Precompute projected 25 Hz signals once across overlapping 4 s windows
        # Kotlin L3867-3894 per-window projection -> vectorized cache-wide FP64 arrays
        tc_arr = a.gridTG[mOff : mOff + mLen]
        if nCache > 0:
            j_all = np.arange(nCache, dtype=np.int64)
            t_rel = a.ringTSec[(segSeq0 + (j_all << 1)) & RING_MASK] - t0Abs
            flags = (
                a.segFlags[segOff : segOff + (nCache << 1) : 2].astype(np.int32) & 0xFF
            )
            is_up = (flags & SFLAG_UPRIGHT_ACT) != 0
            trkA = a.trkBufA[: nCache * 12].reshape(nCache, 12).astype(np.float64)
            trkB = a.trkBufB[: nCache * 12].reshape(nCache, 12).astype(np.float64)
            all_tx = trkA[:, 0] + trkA[:, 3] * u0 + trkA[:, 4] * u1 + trkA[:, 5] * u2
            all_tz = trkA[:, 2] + trkA[:, 9] * u0 + trkA[:, 10] * u1 + trkA[:, 11] * u2
            all_sx = trkB[:, 0] + trkB[:, 3] * u3 + trkB[:, 4] * u4 + trkB[:, 5] * u5
            all_sz = trkB[:, 2] + trkB[:, 9] * u3 + trkB[:, 10] * u4 + trkB[:, 11] * u5
            j0_arr = np.searchsorted(t_rel, tc_arr - WIN_HALF_S, side="left")
            j1_arr = np.maximum(
                j0_arr, np.searchsorted(t_rel, tc_arr + WIN_HALF_S, side="right")
            )
        else:
            is_up = np.empty(0, dtype=np.bool_)
            all_tx = np.empty(0, dtype=np.float64)
            all_tz = np.empty(0, dtype=np.float64)
            all_sx = np.empty(0, dtype=np.float64)
            all_sz = np.empty(0, dtype=np.float64)
            j0_arr = np.zeros(mLen, dtype=np.int64)
            j1_arr = np.zeros(mLen, dtype=np.int64)

        if self.checkAbortActiveNow():
            return False
        obs_slice = a.gridObs[
            mOff * GRID_OBS_STRIDE : (mOff + mLen) * GRID_OBS_STRIDE
        ].reshape(mLen, GRID_OBS_STRIDE)
        byte_slice = a.gridByte[
            mOff * GRID_BYTE_STRIDE : (mOff + mLen) * GRID_BYTE_STRIDE
        ].reshape(mLen, GRID_BYTE_STRIDE)
        hip_ok = byte_slice[:, GB_HIP_OK] != 0

        th_b, inf_b, r2_b = _huber2d_yaw_align_windows_batch(
            all_tx,
            all_tz,
            all_sx,
            all_sz,
            is_up,
            hip_ok,
            j0_arr,
            j1_arr,
            0.5,
            6,
            0.25,
            1.0,
        )
        dnet = ((th_b - calYaw + math.pi) % (2.0 * math.pi)) - math.pi
        obs_slice[:, GOBS_DNET + edgeIdx] = np.where(hip_ok, dnet, 0.0)
        obs_slice[:, GOBS_INFE + edgeIdx] = np.where(hip_ok, inf_b, 0.0)
        obs_slice[:, GOBS_RE + edgeIdx] = np.where(hip_ok, r2_b, 0.0)
        return True

    def extractChestWindowObsFromCache(
        self,
        a: Any,
        segOff: int,
        segSeq0: int,
        nCache: int,
        mOff: int,
        mLen: int,
        uCh3: np.ndarray,
        mode6T: bool,
    ) -> bool:
        """Extracts per-grid CHEST->HMD Huber-2D + CoM [0.25, 0.90] Hz anchor observations."""
        if mLen <= 0:
            return True
        u0 = float(uCh3[0])
        u1 = float(uCh3[1])
        u2 = float(uCh3[2])
        t0Abs = float(a.ringTSec[self.ringIdx(segSeq0)])
        tc_arr = a.gridTG[mOff : mOff + mLen]

        # Precompute valid masks and projected CHEST/HMD & CoM signals once across cache
        if nCache > 0:
            j_all = np.arange(nCache, dtype=np.int64)
            t_rel = a.ringTSec[(segSeq0 + (j_all << 1)) & RING_MASK] - t0Abs
            flags = (
                a.segFlags[segOff : segOff + (nCache << 1) : 2].astype(np.int32) & 0xFF
            )
            whmd = a.trkBufB[COM_WHMD_OFF : COM_WHMD_OFF + nCache]
            is_valid = ((flags & SFLAG_UPRIGHT_ACT) != 0) & (whmd <= np.float32(180.0))

            hmd = a.hmdAhf[: nCache * 3].reshape(nCache, 3).astype(np.float64)
            trkA = a.trkBufA[: nCache * 12].reshape(nCache, 12).astype(np.float64)
            all_tx = hmd[:, 0]
            all_tz = hmd[:, 2]
            all_sx = trkA[:, 0] + trkA[:, 3] * u0 + trkA[:, 4] * u1 + trkA[:, 5] * u2
            all_sz = trkA[:, 2] + trkA[:, 9] * u0 + trkA[:, 10] * u1 + trkA[:, 11] * u2

            com_t = a.trkBufB[: nCache * 3].reshape(nCache, 3).astype(np.float64)
            com_s = a.trkBufB[COM_ACH_OFF : COM_ACH_OFF + nCache * 3].reshape(
                nCache, 3
            ).astype(np.float64)
            com_tx = com_t[:, 0]
            com_tz = com_t[:, 2]
            com_sx = com_s[:, 0]
            com_sz = com_s[:, 2]

            j0_arr = np.searchsorted(t_rel, tc_arr - WIN_HALF_S, side="left")
            j1_arr = np.maximum(
                j0_arr, np.searchsorted(t_rel, tc_arr + WIN_HALF_S, side="right")
            )
        else:
            is_valid = np.empty(0, dtype=np.bool_)
            all_tx = np.empty(0, dtype=np.float64)
            all_tz = np.empty(0, dtype=np.float64)
            all_sx = np.empty(0, dtype=np.float64)
            all_sz = np.empty(0, dtype=np.float64)
            com_tx = np.empty(0, dtype=np.float64)
            com_tz = np.empty(0, dtype=np.float64)
            com_sx = np.empty(0, dtype=np.float64)
            com_sz = np.empty(0, dtype=np.float64)
            j0_arr = np.zeros(mLen, dtype=np.int64)
            j1_arr = np.zeros(mLen, dtype=np.int64)

        if self.checkAbortActiveNow():
            return False
        obs_slice = a.gridObs[
            mOff * GRID_OBS_STRIDE : (mOff + mLen) * GRID_OBS_STRIDE
        ].reshape(mLen, GRID_OBS_STRIDE)
        byte_slice = a.gridByte[
            mOff * GRID_BYTE_STRIDE : (mOff + mLen) * GRID_BYTE_STRIDE
        ].reshape(mLen, GRID_BYTE_STRIDE)
        hip_ok = byte_slice[:, GB_HIP_OK] != 0

        # Torso coherence gate across active {E0, E1, E8} with inf >= 20 (exclude E0/E1 on 6T)
        if mode6T:
            torso_fail = np.zeros(mLen, dtype=np.bool_)
        else:
            te_inf = obs_slice[:, [GOBS_INFE + te for te in TORSO_CHECK_EDGES]]
            te_re = obs_slice[:, [GOBS_RE + te for te in TORSO_CHECK_EDGES]]
            te_act = te_inf >= 20.0
            torso_cnt = np.sum(te_act, axis=1)
            torso_min_r = np.min(np.where(te_act, te_re, 1.0), axis=1)
            torso_fail = (torso_cnt >= 2) & (torso_min_r < 0.70)

        win_act = hip_ok & (~torso_fail)
        byte_slice[:, GB_WIN_ACT] = win_act.astype(np.uint8)

        # Zero DCH/INFCH/RCH on hip_ok == 0 (preserve prior values on torso_fail as Kotlin does)
        no_hip = ~hip_ok
        obs_slice[no_hip, GOBS_DCH] = 0.0
        obs_slice[no_hip, GOBS_INFCH] = 0.0
        obs_slice[no_hip, GOBS_RCH] = 0.0

        dch_b, ich_b, rch_b = _huber2d_yaw_align_windows_batch(
            all_tx, all_tz, all_sx, all_sz, is_valid, win_act, j0_arr, j1_arr, 0.5, 6, 0.25, 1.0
        )
        dcom_b, icom_b, rcom_b = _huber2d_yaw_align_windows_batch(
            com_tx, com_tz, com_sx, com_sz, is_valid, win_act, j0_arr, j1_arr, 0.15, 6, 0.10, 1.0
        )

        effD = dch_b.copy()
        effI = ich_b.copy()
        effR = rch_b.copy()
        com_ok = win_act & (icom_b >= 15.0) & (rcom_b >= 0.90)
        if bool(com_ok.any()):
            wl = 2.0 * icom_b
            diff_rad = ((dcom_b - dch_b + math.pi) % (2.0 * math.pi)) - math.pi
            diff_deg = np.abs(((diff_rad * RAD_TO_DEG + 180.0) % 360.0) - 180.0)
            has_ch = ich_b >= (0.5 * MIN_EDGE_INFO_BG)
            fuse_both = com_ok & has_ch & (diff_deg <= 12.0)
            use_com_only = com_ok & (~has_ch) & (rcom_b >= 0.94) & (icom_b >= 25.0)
            fused_d = ((dch_b + (wl / np.maximum(ich_b + wl, 1e-12)) * diff_rad + math.pi) % (2.0 * math.pi)) - math.pi
            effD = np.where(fuse_both, fused_d, np.where(use_com_only, dcom_b, effD))
            effI = np.where(fuse_both, ich_b + wl, np.where(use_com_only, wl, effI))
            effR = np.where(use_com_only, rcom_b, effR)

        obs_slice[win_act, GOBS_DCH] = effD[win_act]
        obs_slice[win_act, GOBS_INFCH] = effI[win_act]
        obs_slice[win_act, GOBS_RCH] = effR[win_act]
        return True

    def runEdgeGroupsForPass(
        self,
        a: Any,
        segIdx: int,
        passIdx: int,
        usePrior: bool,
        accumExit: bool,
        applyCalForSeg: bool,
        recomputeCal: bool,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> int:
        """Streams the 4 cache-reusing edge groups (11 tracker passes) to solve strap u & gridObs."""
        segOff = int(a.segStartIdx[segIdx])
        segEnd = int(a.segEndIdx[segIdx])
        nSeg = segEnd - segOff
        nCache = (nSeg + 1) >> 1
        segSeq0 = startSeq + segOff
        dtMed = float(a.segDtMed[segIdx])
        mOff = int(a.segGridOff[segIdx])
        mLen = int(a.segGridLen[segIdx])
        durS = float(a.segTSess1[segIdx] - a.segTSess0[segIdx])
        useAlign = passIdx == 1
        uDst = a.uPass0 if passIdx == 0 else a.uPass1
        uChDst = a.uChPass0 if passIdx == 0 else a.uChPass1
        applyCal = (passIdx == 1) and applyCalForSeg
        doComputeCal = applyCal and recomputeCal
        gOut = a.gDataSeg if passIdx == 1 else None
        rhsOut = a.rhsDataSeg if passIdx == 1 else None
        exitFrames = 0

        # Pre-stream all active tracker slots for this segment in one batched zpSVF4 pass
        if passIdx == 0 and getattr(self, "_solveTrkCache", None) is not None:
            active_slots_list = [0, 2, 3, 4, 5, 6]
            if not mode6T:
                active_slots_list.append(1)
            if hasLeftArm:
                active_slots_list.append(7)
            if hasRightArm:
                active_slots_list.append(8)
            if not self._prestreamSegmentTrackers(
                a, segSeq0, nSeg, dtMed, tuple(active_slots_list), epoch, paced, startSeq
            ):
                return -1

        def _run_edge(e_idx: int) -> int:
            eig = self.solveEdgeStrapFromCache(
                a, e_idx, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen,
                usePrior, uDst, e_idx * 6, gOut, e_idx * 36, rhsOut, e_idx * 6,
            )
            if eig < 0.0:
                return -1
            ef_add = 0
            if passIdx == 1:
                a.segMinEig[e_idx] = eig
                if doComputeCal:
                    self.computeCalEdgeYawFromCache(
                        a, e_idx, segOff, segSeq0, nSeg, nCache, durS, e_idx * 6
                    )
                if accumExit:
                    ef_val = self.accumulateExitingEdgeGram(
                        a, e_idx, segOff, segSeq0, nSeg, nCache, mOff, mLen, e_idx * 6
                    )
                    if ef_val < 0:
                        return -1
                    ef_add = ef_val
            if not self.extractEdgeWindowObsFromCache(
                a, e_idx, segOff, segSeq0, nCache, mOff, mLen, uDst, e_idx * 6, applyCal
            ):
                return -1
            return ef_add

        # Group 1: parent HIP=0 in trkBufA -> E0(0,1), E2(0,3), E3(0,4), E8(0,2)
        if not self.streamTrackerToCache(
            a, segSeq0, nSeg, dtMed, 0, a.trkBufA, epoch, paced, startSeq
        ):
            return -1
        if passIdx == 0:
            self.markHipWindowRmsGate(a, segOff, segSeq0, nCache, mOff, mLen)
        for e in GROUP1_EDGES:
            if not self.isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm):
                self.clearInactiveEdgeBuffers(a, e, passIdx, mOff, mLen, uDst)
                continue
            if not self.streamTrackerToCache(
                a, segSeq0, nSeg, dtMed, EDGE_CHILD[e], a.trkBufB, epoch, paced, startSeq
            ):
                return -1
            ef = _run_edge(e)
            if ef < 0:
                return -1
            exitFrames += ef

        # Group 2: E1(1,2) [skipped on 6T], then CHEST=2 in trkBufA -> E6(2,7), E7(2,8), CH->HMD
        if not mode6T:
            if not self.streamTrackerToCache(
                a, segSeq0, nSeg, dtMed, 1, a.trkBufA, epoch, paced, startSeq
            ):
                return -1
            if not self.streamTrackerToCache(
                a, segSeq0, nSeg, dtMed, 2, a.trkBufB, epoch, paced, startSeq
            ):
                return -1
            ef = _run_edge(1)
            if ef < 0:
                return -1
            exitFrames += ef
            # Copy cached CHEST(2) from trkBufB into trkBufA (saves 1 full 12-ch filter pass)
            a.trkBufA[: nCache * 12] = a.trkBufB[: nCache * 12]
        else:
            self.clearInactiveEdgeBuffers(a, 1, passIdx, mOff, mLen, uDst)
            if not self.streamTrackerToCache(
                a, segSeq0, nSeg, dtMed, 2, a.trkBufA, epoch, paced, startSeq
            ):
                return -1

        for e in GROUP2_CHEST_PARENT_EDGES:
            if not self.isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm):
                self.clearInactiveEdgeBuffers(a, e, passIdx, mOff, mLen, uDst)
                continue
            if not self.streamTrackerToCache(
                a, segSeq0, nSeg, dtMed, EDGE_CHILD[e], a.trkBufB, epoch, paced, startSeq
            ):
                return -1
            ef = _run_edge(e)
            if ef < 0:
                return -1
            exitFrames += ef

        # CHEST=2 is already hot in trkBufA -> solve CH->HMD right here
        if passIdx == 0 and not self.streamHmdToCache(
            a, segSeq0, nSeg, dtMed, epoch, paced, startSeq
        ):
            return -1
        if not self.solveChestHeadUFromCache(
            a, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, uChDst
        ):
            return -1
        if not self.streamComAndWhmdToBufB(
            a, segSeq0, nSeg, dtMed, uChDst, epoch, paced, startSeq
        ):
            return -1
        if not self.extractChestWindowObsFromCache(
            a, segOff, segSeq0, nCache, mOff, mLen, uChDst, mode6T
        ):
            return -1

        # Group 3 & 4: legs E4(3,5) and E5(4,6)
        for e in LEG_EDGES:
            if not self.streamTrackerToCache(
                a, segSeq0, nSeg, dtMed, EDGE_PARENT[e], a.trkBufA, epoch, paced, startSeq
            ):
                return -1
            if not self.streamTrackerToCache(
                a, segSeq0, nSeg, dtMed, EDGE_CHILD[e], a.trkBufB, epoch, paced, startSeq
            ):
                return -1
            ef = _run_edge(e)
            if ef < 0:
                return -1
            exitFrames += ef

        return exitFrames

    def solveSpatialFactorGraph(
        self,
        a: Any,
        gm: int,
        calArmL: bool,
        calArmR: bool,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
    ) -> None:
        """Spatial 9x9 circular S^1 factor graph at grid index gm (L4193-4353):
        Widest-Path Dijkstra spanning-tree init from CHEST(2) + 8-iter Cauchy-IRLS Gauss-Newton.
        """
        oOff = gm * GRID_OBS_STRIDE
        wOff = gm * GRID_LOCW_STRIDE
        vOff = gm * GRID_VEC64_STRIDE
        bOff = gm * GRID_BYTE_STRIDE

        a.gridLocW[wOff : wOff + GRID_LOCW_STRIDE] = 0.0
        a.gridVec64[vOff + GV_THLOC : vOff + GV_THLOC + NUM_IMUS] = 0.0
        a.gridByte[bOff + GB_OBSLOC : bOff + GB_OBSLOC + NUM_IMUS] = 0
        if int(a.gridByte[bOff + GB_WIN_ACT]) == 0:
            return

        infCh = float(a.gridObs[oOff + GOBS_INFCH])
        rCh = float(a.gridObs[oOff + GOBS_RCH])
        dChNet = float(a.gridObs[oOff + GOBS_DCH])
        if infCh < 0.5 * MIN_EDGE_INFO_BG or rCh < 0.72:
            return

        qCh = max(0.15, (min(0.999, rCh) - 0.50) / 0.50)
        varCh = (
            (
                (1.5 * DEG_TO_RAD) * (1.5 * DEG_TO_RAD)
                + (180.0 / max(infCh, 1.0)) * (2.2 * DEG_TO_RAD) * (2.2 * DEG_TO_RAD)
            )
            / (qCh * qCh)
            * OVERLAP_DIV
        )
        wCh = 1.0 / varCh

        # Edge weights & eligibility (L4231-4250)
        wEdge = a.vec9A
        for e in range(NUM_EDGES_TOTAL):
            wEdge[e] = 0.0
            if not self.isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm):
                continue
            if (e == 6 and not calArmL) or (e == 7 and not calArmR):
                continue
            ie = float(a.gridObs[oOff + GOBS_INFE + e])
            re = float(a.gridObs[oOff + GOBS_RE + e])
            if ie >= MIN_EDGE_INFO_BG and re >= 0.70:
                qr = max(0.10, (min(0.999, re) - 0.50) / 0.50)
                varE = (
                    (
                        (1.2 * DEG_TO_RAD) * (1.2 * DEG_TO_RAD)
                        + (300.0 / max(ie, 1.0)) * (2.0 * DEG_TO_RAD) * (2.0 * DEG_TO_RAD)
                    )
                    / (qr * qr)
                    * OVERLAP_DIV
                )
                wEdge[e] = 1.0 / varE

        # 1. Widest-path Dijkstra spanning tree rooted at CHEST(2) (L4252-4289)
        th = a.vec9B
        bestBot = a.vec9C
        th[:NUM_IMUS] = 0.0
        bestBot[:NUM_IMUS] = 0.0
        visitedMask = 0
        nodeOkMask = 1 << 2
        th[2] = dChNet
        bestBot[2] = infCh

        for _ in range(NUM_IMUS):
            uBest = -1
            vBest = 0.0
            for k in range(NUM_IMUS):
                if (visitedMask & (1 << k)) == 0 and float(bestBot[k]) > vBest:
                    vBest = float(bestBot[k])
                    uBest = k
            if uBest < 0:
                break
            visitedMask |= 1 << uBest
            for e in range(NUM_EDGES_TOTAL):
                if float(wEdge[e]) <= 0.0:
                    continue
                p = EDGE_PARENT[e]
                c = EDGE_CHILD[e]
                cand = min(vBest, float(a.gridObs[oOff + GOBS_INFE + e]))
                dn = float(a.gridObs[oOff + GOBS_DNET + e])
                if uBest == p and (visitedMask & (1 << c)) == 0 and cand > float(bestBot[c]):
                    bestBot[c] = cand
                    th[c] = IkMath.wrapRad(float(th[p]) + dn)
                    nodeOkMask |= 1 << c
                elif (
                    uBest == c
                    and (visitedMask & (1 << p)) == 0
                    and cand > float(bestBot[p])
                ):
                    bestBot[p] = cand
                    th[p] = IkMath.wrapRad(float(th[c]) - dn)
                    nodeOkMask |= 1 << p

        # 2. 8-iteration Cauchy-IRLS Circular Gauss-Newton (L4291-4333)
        deltaC = 7.0 * DEG_TO_RAD
        invDeltaC = 1.0 / deltaC
        invChScale = 1.0 / (10.0 * DEG_TO_RAD)

        for _ in range(8):
            a.mat9A[:81] = 0.0
            a.vec9D[:NUM_IMUS] = 0.0
            for k in range(NUM_IMUS):
                if (nodeOkMask & (1 << k)) == 0:
                    a.mat9A[k * 9 + k] = 1.0

            resCh = float(IkMath.wrapRad(float(th[2]) - dChNet))
            uCh = resCh * invChScale
            wc = wCh / (1.0 + uCh * uCh)
            a.mat9A[2 * 9 + 2] += wc
            a.vec9D[2] -= wc * resCh

            for e in range(NUM_EDGES_TOTAL):
                we = float(wEdge[e])
                if we <= 0.0:
                    continue
                p = EDGE_PARENT[e]
                c = EDGE_CHILD[e]
                if (nodeOkMask & (1 << p)) == 0 or (nodeOkMask & (1 << c)) == 0:
                    continue
                res = float(
                    IkMath.wrapRad(
                        float(th[c]) - float(th[p]) - float(a.gridObs[oOff + GOBS_DNET + e])
                    )
                )
                u = res * invDeltaC
                rw = we / (1.0 + u * u)
                a.mat9A[c * 9 + c] += rw
                a.mat9A[p * 9 + p] += rw
                a.mat9A[p * 9 + c] -= rw
                a.mat9A[c * 9 + p] -= rw
                a.vec9D[c] -= rw * res
                a.vec9D[p] += rw * res

            a.mat9A[0:81:10] += 1e-9
            # Kotlin 9x9 SPD Cholesky solve -> IkMath.solveSpdCholeskyInPlace (scipy cho_factor)
            if not IkMath.solveSpdCholeskyInPlace(9, a.mat9A, a.vec9D, a.vec9E, a.mat9B):
                break
            maxDx = 0.0
            for k in range(NUM_IMUS):
                if (nodeOkMask & (1 << k)) != 0:
                    dx = min(max(float(a.vec9E[k]), -0.35), 0.35)
                    th[k] = IkMath.wrapRad(float(th[k]) + dx)
                    adx = abs(dx)
                    if adx > maxDx:
                        maxDx = adx
            if maxDx < 1e-6:
                break

        # Store final thetaLoc and exact 10 Cauchy weights (L4336-4352)
        for k in range(NUM_IMUS):
            a.gridVec64[vOff + GV_THLOC + k] = th[k]
            a.gridByte[bOff + GB_OBSLOC + k] = 1 if (nodeOkMask & (1 << k)) != 0 else 0

        resChF = float(IkMath.wrapRad(float(th[2]) - dChNet))
        uChF = resChF * invChScale
        a.gridLocW[wOff + 0] = wCh / (1.0 + uChF * uChF)
        for e in range(NUM_EDGES_TOTAL):
            we = float(wEdge[e])
            p = EDGE_PARENT[e]
            c = EDGE_CHILD[e]
            if we > 0.0 and (nodeOkMask & (1 << p)) != 0 and (nodeOkMask & (1 << c)) != 0:
                res = float(
                    IkMath.wrapRad(
                        float(th[c]) - float(th[p]) - float(a.gridObs[oOff + GOBS_DNET + e])
                    )
                )
                u = res * invDeltaC
                a.gridLocW[wOff + 1 + e] = we / (1.0 + u * u)

    def computeRobustContinuityQ(
        self,
        a: Any,
        muPreOff: int,
        lPreOff: int,
        muPostOff: int,
        lPostOff: int,
        dhwOff: int,
        lDiffOff: int,
        dtGapS: float,
        stepActive: bool,
        outQDiagOff: int,
    ) -> None:
        """Reference v3 Fix A: Diagonal Cauchy + Bayesian-mixture continuity covariance Q_rob
        across a pure-yaw reset boundary (sigma_cont=0.25 deg, cauchy=3.0 deg, slip=35 deg, p_slip=0.04).
        """
        qv = Q_ACT_VAR if stepActive else Q_DEAD_VAR
        dtClamped = min(max(float(dtGapS), 0.0), 300.0)
        qInVar = YAW_CONT_SIGMA_RAD * YAW_CONT_SIGMA_RAD + qv * dtClamped
        cRad = YAW_CONT_CAUCHY_RAD
        slipVar = YAW_CONT_SLIP_RAD * YAW_CONT_SLIP_RAD
        logPriorOdds = math.log(YAW_CONT_P_SLIP / (1.0 - YAW_CONT_P_SLIP))

        # Marginal info & variance of L_pre and L_post via zero-alloc Cholesky diag inverse
        self.marginalVar9x9(a.chainLPre, lPreOff, a.vec9A, a.mat9A, a.mat9B, a.vec9E)
        self.marginalVar9x9(a.chainLPost, lPostOff, a.vec9B, a.mat9A, a.mat9B, a.vec9E)

        for k in range(NUM_IMUS):
            if float(a.chainLDiff[lDiffOff + k]) >= 5.0:
                a.chainQRob[outQDiagOff + k] = slipVar
                continue
            vPre = float(a.vec9A[k])
            vPost = float(a.vec9B[k])
            iPre = max(0.0, (1.0 / max(vPre, 1e-12)) - 1e-4)
            iPost = max(0.0, (1.0 / max(vPost, 1e-12)) - 1e-4)
            if iPre < 10.0 or iPost < 10.0:
                a.chainQRob[outQDiagOff + k] = qInVar
                continue
            predPost = float(
                IkMath.wrapRad(
                    float(a.chainMuPre[muPreOff + k]) - float(a.chainDhw[dhwOff + k])
                )
            )
            ek = float(IkMath.wrapRad(predPost - float(a.chainMuPost[muPostOff + k])))
            vComb = vPre + vPost + qInVar
            zK = abs(ek) / math.sqrt(max(vComb, 1e-12))
            u = ek / cRad
            wc = 1.0 / (1.0 + u * u)
            logOdds = min(
                max(
                    logPriorOdds
                    + 0.5 * math.log(vComb / (vComb + slipVar))
                    + 0.5 * (ek * ek) * (1.0 / vComb - 1.0 / (vComb + slipVar)),
                    -50.0,
                ),
                50.0,
            )
            pIn = 1.0 / (1.0 + math.exp(logOdds))
            wEff = wc * wc if zK > 2.2 else wc
            iRob = pIn * (wEff / qInVar) + (1.0 - pIn) * (1.0 / slipVar)
            a.chainQRob[outQDiagOff + k] = 1.0 / max(iRob, 1.0 / slipVar)

# ===========================================================================
# Section from s4_arm_hmm.py
# ===========================================================================


try:
    from . import ik_math
except ImportError:
    from shark_py.shark import ik_math

COS_40_DEG: float = math.cos(40.0 * DEG_TO_RAD)

DISCONT_PAD_FRAMES: int = 18

ARM_MIN_CLEAN_SUBSEG: int = 25

ARM_PACK_STRIDE: int = 12

ARM_HMM_DT_BIN_S: float = 8.0

ARM_HMM_TILT_MIN_DEG: float = 22.0

ARM_HMM_D_SPAN_MIN_M: float = 0.08

ARM_HMM_D_REACH_MARGIN_M: float = 0.03

ARM_HMM_CAUCHY_DELTA_M: float = 0.055

ARM_HMM_SIGMA_GEOM_M: float = 0.040

ARM_HMM_TAU_CORR_S: float = 8.0

ARM_HMM_Q_DEG_RT_S: float = 0.30

ARM_HMM_RST_CONT_SIG_DEG: float = 0.50

ARM_HMM_RST_P_SLIP: float = 0.005

ARM_HMM_RST_SLIP_SIG_DEG: float = 45.0

ARM_HMM_RST_PRIOR_SIG_DEG: float = 35.0

ARM_HMM_GRIP_CTRL_M: float = 0.095

ARM_HMM_GRIP_CTRL_SIG_M: float = 0.025

ARM_HMM_GRIP_HAND_M: float = 0.015

ARM_HMM_GRIP_HAND_SIG_M: float = 0.025

ARM_HMM_MAX_HAND_SPD_MS: float = 4.5

ARM_HMM_SIG_MIN_DEG: float = 2.5

ARM_HMM_SIG_MAX_DEG: float = 45.0

ARM_HMM_PUB_SIG_FLOOR_DEG: float = 3.5

ARM_HMM_UNIF_SLIP: float = 1e-4

ARM_HMM_LOC_HALF_CELLS: int = 15

ARM_HMM_FAR_CELLS: int = 22

ARM_HMM_G8_SLOC_MIN: float = 0.85

ARM_HMM_G8_SIG_MAX_DEG: float = 10.0

ARM_HMM_G8_MFAR_MIN_NATS: float = 3.0

_RST_CODE_MOUNTING: int = 2

_RST_CODE_FULL: int = 3

_RST_CODE_MOUNTING_ONLY: int = 6

SFLAG_BAD_GLOBAL: int = 1 << 0

_SFLAG_NON_STAND_MASK: int = SFLAG_BAD_GLOBAL | SFLAG_SIT | SFLAG_KNEEL | SFLAG_LIE

HMM_LL_OFF: int = 0

HMM_ALPHA_OFF: int = ARM_HMM_MAX_BINS * ARM_HMM_K

HMM_BETA_CUR_OFF: int = 2 * ARM_HMM_MAX_BINS * ARM_HMM_K

HMM_BETA_NEXT_OFF: int = HMM_BETA_CUR_OFF + ARM_HMM_K

HMM_WORK_A_OFF: int = HMM_BETA_NEXT_OFF + ARM_HMM_K

HMM_WORK_B_OFF: int = HMM_WORK_A_OFF + ARM_HMM_K

HMM_BIN_META_OFF: int = HMM_WORK_B_OFF + ARM_HMM_K

HMM_BIN_META_STRIDE: int = 12

BM_TSESS: int = 0

BM_TREL: int = 1

BM_WEFF: int = 2

BM_SEG: int = 3

BM_Q0: int = 4

BM_Q1: int = 5

BM_MED_RES: int = 6

BM_MAD_RES: int = 7

BM_THSM: int = 8

BM_SIGLOC: int = 9

BM_SLOC: int = 10

BM_MFAR: int = 11

LOCW_ARM_PRIOR_SNAP: int = 0

LOCW_ARM_PRIOR_CAND: int = 2 * ARM_HMM_K

LOCW_DEFF_SCORES: int = 4 * ARM_HMM_K

LOCW_KERN_WORK: int = LOCW_DEFF_SCORES + 64

LOCW_SEG_OK_START: int = LOCW_KERN_WORK + ARM_HMM_K

LOCW_SEG_OK_END: int = LOCW_SEG_OK_START + MAX_SEGS

LOCW_BIN_SWAP: int = LOCW_SEG_OK_END + MAX_SEGS

LOCW_BIN_HAS_RES: int = LOCW_BIN_SWAP + ARM_HMM_MAX_BINS

LOCW_ARM_SNAP_META: int = LOCW_BIN_HAS_RES + ARM_HMM_MAX_BINS

LOCW_BIN_MED_ABS: int = LOCW_ARM_SNAP_META + 8

GD_SIGSM: int = 27

GB_OBSST: int = 10

ARM_CH_COL1_OFF: int = 22_500

ARM_PHF_OFF: int = 45_000

ARM_UARM_OFF: int = 67_500

_TWO_PI: float = 2.0 * math.pi

_ARM_HMM_DPHI: float = _TWO_PI / float(ARM_HMM_K)

_ARM_K_IDX: np.ndarray = np.arange(ARM_HMM_K, dtype=np.int64)

_ARM_K_DPHI: np.ndarray = _ARM_K_IDX.astype(np.float64) * _ARM_HMM_DPHI

_ARM_K7_D: np.ndarray = np.arange(-3, 4, dtype=np.float64)

_ARM_K7_X_SQ: np.ndarray = (_ARM_K7_D * _ARM_HMM_DPHI) ** 2

_ARM_LOC_OFFSETS: np.ndarray = np.arange(
    -ARM_HMM_LOC_HALF_CELLS, ARM_HMM_LOC_HALF_CELLS + 1, dtype=np.int64
)

_ARM_CIRC_DIFF_IDX: np.ndarray = (_ARM_K_IDX[:, None] - _ARM_K_IDX[None, :]) % ARM_HMM_K

def _init_arm_hmm_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    phi = -math.pi + _ARM_K_DPHI
    cos_t = np.cos(phi)
    sin_t = np.sin(phi)
    sig_rst = ARM_HMM_RST_PRIOR_SIG_DEG * DEG_TO_RAD
    lp_rst = -0.5 * (phi / sig_rst) ** 2
    lp_rst = lp_rst - float(logsumexp(lp_rst))

    sig_step = max(
        ARM_HMM_Q_DEG_RT_S * DEG_TO_RAD * math.sqrt(ARM_HMM_DT_BIN_S),
        0.25 * _ARM_HMM_DPHI,
    )
    inv2s2 = 0.5 / (sig_step * sig_step)
    k7 = np.exp(-_ARM_K7_X_SQ * inv2s2)
    k7 = k7 / max(float(np.sum(k7)), 1e-300)

    for arr in (phi, cos_t, sin_t, lp_rst, k7):
        arr.setflags(write=False)
    return phi, cos_t, sin_t, lp_rst, k7

ARM_HMM_PHI, ARM_HMM_COS, ARM_HMM_SIN, ARM_HMM_LP_RST, ARM_HMM_K7_STEP = _init_arm_hmm_tables()

ARM_HMM_COS_COARSE2: np.ndarray = ARM_HMM_COS[::2].copy()

ARM_HMM_SIN_COARSE2: np.ndarray = ARM_HMM_SIN[::2].copy()

ARM_HMM_COS_COARSE4: np.ndarray = ARM_HMM_COS[::4].copy()

ARM_HMM_SIN_COARSE4: np.ndarray = ARM_HMM_SIN[::4].copy()

for _arr in (
    _ARM_K_IDX,
    _ARM_K_DPHI,
    _ARM_K7_D,
    _ARM_K7_X_SQ,
    _ARM_LOC_OFFSETS,
    _ARM_CIRC_DIFF_IDX,
    ARM_HMM_COS_COARSE2,
    ARM_HMM_SIN_COARSE2,
    ARM_HMM_COS_COARSE4,
    ARM_HMM_SIN_COARSE4,
):
    _arr.setflags(write=False)

def _sym9_index_fallback(r: int, c: int) -> int:
    rr = r if r < c else c
    cc = c if r < c else r
    return rr * NUM_IMUS - (rr * (rr - 1)) // 2 + (cc - rr)

def _unpack_quat3_cols_batch(
    q3_flat: np.ndarray,
    offsets: np.ndarray,
    col: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized extraction of rotation-matrix column ``col`` from packed unit-xyz float32 quats."""
    # Kotlin unpackQuat3MatElem -> vectorized NumPy FP64 column unpack
    qx = q3_flat[offsets].astype(np.float64)
    qy = q3_flat[offsets + 1].astype(np.float64)
    qz = q3_flat[offsets + 2].astype(np.float64)
    qw = np.sqrt(np.maximum(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
    if col == 0:
        r0 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r1 = 2.0 * (qx * qy + qz * qw)
        r2 = 2.0 * (qx * qz - qy * qw)
    elif col == 1:
        r0 = 2.0 * (qx * qy - qz * qw)
        r1 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r2 = 2.0 * (qy * qz + qx * qw)
    else:
        r0 = 2.0 * (qx * qz + qy * qw)
        r1 = 2.0 * (qy * qz - qx * qw)
        r2 = 1.0 - 2.0 * (qx * qx + qy * qy)
    return r0, r1, r2

def _interp_grid_yaw_rad_batch(
    a: Any,
    m_off: int,
    m_len: int,
    t_rel: np.ndarray,
    slot: int,
) -> np.ndarray:
    """Vectorized mirror of ``interpGridYawRad`` across an array of relative timestamps."""
    # Kotlin interpGridYawRad -> vectorized np.searchsorted circular interpolation (FP64)
    if m_len <= 0:
        return np.zeros(t_rel.shape, dtype=np.float64)
    grid_th = a.gridVec64[
        m_off * GRID_VEC64_STRIDE + GV_THSM + slot : (m_off + m_len) * GRID_VEC64_STRIDE + GV_THSM + slot : GRID_VEC64_STRIDE
    ]
    if m_len == 1:
        return np.full(t_rel.shape, float(grid_th[0]), dtype=np.float64)
    grid_t = a.gridTG[m_off : m_off + m_len]
    lo = np.searchsorted(grid_t, t_rel, side="left")
    lo = np.minimum(lo, m_len - 1)
    lo_prev = np.maximum(lo - 1, 0)
    t0 = grid_t[lo_prev]
    t1 = grid_t[lo]
    th0 = grid_th[lo_prev]
    th1 = grid_th[lo]
    frac = np.clip((t_rel - t0) / np.maximum(1e-6, t1 - t0), 0.0, 1.0)
    interp = ik_math.wrapRad(th0 + frac * ik_math.wrapRad(th1 - th0))
    return np.where(lo == 0, float(grid_th[0]), interp)

class _ArmHmmMixin:
    """Mixin implementing Reference v3.1 Fix B per-arm 6-DoF VR controller circular-HMM."""

    def snapshotArmPriorsLocked(self, a: Any, epoch: int) -> bool:
        """Atomically snapshot persistent arm HMM exiting priors into ``a.gridLocW`` (L4420-4434)."""
        with self.arenaLock:
            cur_epoch = self.solveEpoch.get() if hasattr(self.solveEpoch, "get") else self.solveEpoch
            if (
                cur_epoch != epoch
                or self.arena is not a
                or not self.enabled
                or self.pausedForCalibration
                or self.pausedForTracking
            ):
                return False
            a.gridLocW[LOCW_ARM_PRIOR_SNAP : LOCW_ARM_PRIOR_SNAP + 2 * ARM_HMM_K] = a.logPExitArm[
                : 2 * ARM_HMM_K
            ]
            a.gridLocW[LOCW_ARM_SNAP_META + 0] = 1.0 if a.armPriorValid[0] else 0.0
            a.gridLocW[LOCW_ARM_SNAP_META + 1] = 1.0 if a.armPriorValid[1] else 0.0
            a.gridLocW[LOCW_ARM_SNAP_META + 2] = float(a.armPriorRc[0])
            a.gridLocW[LOCW_ARM_SNAP_META + 3] = float(a.armPriorRc[1])
            a.gridLocW[LOCW_ARM_SNAP_META + 4] = float(a.armPriorTSec[0])
            a.gridLocW[LOCW_ARM_SNAP_META + 5] = float(a.armPriorTSec[1])
            a.gridLocW[LOCW_ARM_SNAP_META + 6] = float(a.armDeffPrev[0])
            a.gridLocW[LOCW_ARM_SNAP_META + 7] = float(a.armDeffPrev[1])
            return True

    def runArmControllerHmmV31(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        startSeq: int,
        tWinEnd: float,
        lagS: float,
        tNextStartSess: float,
        useWarmStart: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
        mBgOut: np.ndarray,
        mFishOut: np.ndarray,
        epoch: int,
        paced: bool,
    ) -> int:
        """Reference v3.1 Fix B guarded 1D circular ``S^1`` FB-HMM per-arm solver (L4445-5266)."""
        a.armOutActiveMask = 0
        a.armOutDeff[0] = 0.0
        a.armOutDeff[1] = 0.0
        a.armOutSigmaDeg[0] = 90.0
        a.armOutSigmaDeg[1] = 90.0
        a.armCandValid[0] = False
        a.armCandValid[1] = False
        a.armCandRc[0] = -1
        a.armCandRc[1] = -1
        a.armCandTSec[0] = 0.0
        a.armCandTSec[1] = 0.0
        a.armCandDeff[0] = 0.0
        a.armCandDeff[1] = 0.0
        if not self.runArmFixB or (not hasLeftArm and not hasRightArm):
            return 0
        if not self.snapshotArmPriorsLocked(a, epoch):
            return -1

        # Locate last valid segment and latest pure-yaw chain containing it
        lastSeg = nSegs - 1
        while lastSeg > 0 and not bool(a.segValid[lastSeg]):
            lastSeg -= 1
        if not bool(a.segValid[lastSeg]):
            return 0
        mOffPub = int(a.segGridOff[lastSeg])
        mLenPub = int(a.segGridLen[lastSeg])
        tSeg0Pub = float(a.segTSess0[lastSeg])
        tPub = max(tSeg0Pub, float(tWinEnd) - max(0.0, float(lagS)))
        tRelPub = max(0.0, tPub - tSeg0Pub)
        lmPub = int(self.nearestGridLocal(a, mOffPub, mLenPub, tRelPub))
        gmPub = mOffPub + lmPub
        chObsPub = int(a.gridByte[gmPub * GRID_BYTE_STRIDE + GB_OBSST + 2])
        chSigPub = float(a.gridDiag32[gmPub * GRID_DIAG32_STRIDE + GD_SIGSM + 2])
        if chObsPub == OBS_UNOBSERVABLE or not math.isfinite(chSigPub) or chSigPub > 15.0:
            return 0
        lastChainId = int(a.chainId[lastSeg])
        chainHead = lastSeg
        while chainHead > 0 and int(a.chainId[chainHead - 1]) == lastChainId:
            chainHead -= 1
        winEndIdx = int(a.segEndIdx[nSegs - 1])

        # Fast exit if neither active arm has any valid non-frozen hand frames in the latest chain
        anyLeftHand = False
        anyRightHand = False
        l_req = RFLAG_HAS_L_ARM | RFLAG_LHAND_OK
        l_mask = l_req | RFLAG_LHAND_FROZEN | RFLAG_PAUSE
        r_req = RFLAG_HAS_R_ARM | RFLAG_RHAND_OK
        r_mask = r_req | RFLAG_RHAND_FROZEN | RFLAG_PAUSE
        for s in range(chainHead, nSegs):
            if not bool(a.segValid[s]):
                continue
            if self.checkAbort(paced, epoch, startSeq):
                return -1
            segOff = int(a.segStartIdx[s])
            nSeg = int(a.segEndIdx[s]) - segOff
            if nSeg <= 0:
                continue
            segSeq0 = startSeq + segOff
            r_idx = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
            rfl = a.ringFlags[r_idx]
            if hasLeftArm and not anyLeftHand:
                if bool(np.any((rfl & l_mask) == l_req)):
                    anyLeftHand = True
            if hasRightArm and not anyRightHand:
                if bool(np.any((rfl & r_mask) == r_req)):
                    anyRightHand = True
            if (not hasLeftArm or anyLeftHand) and (not hasRightArm or anyRightHand):
                break
        if not anyLeftHand and not anyRightHand:
            return 0

        ws = 0.5 * float(self.boneShouldersWidth)
        sd = float(self.boneShouldersDist)
        lUa = float(self.boneUpperArmLen)
        lLa = float(self.boneLowerArmLen)
        maxNeckReach = max(1.45, ws + sd + lUa + lLa + 0.40)
        maxShReachInit = min(lUa + lLa + 0.25, 1.10)
        tau4 = 1.0 / (2.0 * math.pi * 4.0)
        hs = float(self.headShiftM)
        nl = float(self.neckLengthM)
        tWinStart = float(a.ringTSec[self.ringIdx(startSeq)])
        chMountRadLatest = float(mBgOut[2]) * DEG_TO_RAD if float(mFishOut[2]) > 1e-6 else 0.0

        # Shared pre-step (ONCE across both arms): 4 Hz ZP p_nk -> hmdAhf, post-mount CHEST col0/col1 -> trkBufB
        for s in range(chainHead, nSegs):
            if not bool(a.segValid[s]):
                continue
            segOff = int(a.segStartIdx[s])
            segEnd = int(a.segEndIdx[s])
            nSeg = segEnd - segOff
            if nSeg < 25:
                continue
            if self.checkAbort(paced, epoch, startSeq):
                return -1
            segSeq0 = startSeq + segOff
            dtMed = float(a.segDtMed[s])
            mOff = int(a.segGridOff[s])
            mLen = int(a.segGridLen[s])
            t0Abs = float(a.ringTSec[self.ringIdx(segSeq0)])
            jStart = (segOff + 1) >> 1
            jEnd = (segEnd + 1) >> 1
            mChRad = chMountRadLatest if s >= epSegStart else 0.0
            cmCh = math.cos(mChRad)
            smCh = math.sin(mChRad)

            r_idx = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
            j_idx = np.arange(jStart, jEnd, dtype=np.int64)
            dec_idx = (j_idx << 1) - segOff

            # 1. Shared 4 Hz ZP neck pivot p_nk -> a.hmdAhf[j*3 + axis]
            # Kotlin per-sample loop -> vectorized NumPy quat3 column unpack (FP64)
            hmd_q_off = r_idx * 3
            hmd_c1 = _unpack_quat3_cols_batch(a.ringHmdQ3, hmd_q_off, 1)
            hmd_c2 = _unpack_quat3_cols_batch(a.ringHmdQ3, hmd_q_off, 2)
            for axis in range(3):
                if self.checkAbort(paced, epoch, startSeq):
                    return -1
                a.filtFwd[:nSeg] = (
                    a.ringHmdPos[r_idx * 3 + axis].astype(np.float64)
                    + hs * hmd_c2[axis]
                    - nl * hmd_c1[axis]
                )
                if not self.zpFiltFilt1ChPaced(
                    a, segSeq0, nSeg, dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq
                ):
                    return -1
                if j_idx.size > 0:
                    a.hmdAhf[j_idx * 3 + axis] = a.filtFwd[dec_idx].astype(np.float32)

            # 2. Shared 4 Hz ZP post-mount CHEST col0 -> trkBufB[0..22500), col1 -> trkBufB[22500..45000)
            #    R_ch_postmount = R_y(+psi_ch) * R_ch_raw * R_y(-m_ch)
            t_rel = a.ringTSec[r_idx] - t0Abs
            th2 = _interp_grid_yaw_rad_batch(a, mOff, mLen, t_rel, 2)
            c2 = np.cos(th2)
            s2 = np.sin(th2)
            ch_q_off = r_idx * 27 + 2 * 3
            r00, r10, r20 = _unpack_quat3_cols_batch(a.ringImuQ3, ch_q_off, 0)
            r01, r11, r21 = _unpack_quat3_cols_batch(a.ringImuQ3, ch_q_off, 1)
            r02, r12, r22 = _unpack_quat3_cols_batch(a.ringImuQ3, ch_q_off, 2)

            col0_vals = (
                cmCh * (c2 * r00 + s2 * r20) + smCh * (c2 * r02 + s2 * r22),
                cmCh * r10 + smCh * r12,
                cmCh * (-s2 * r00 + c2 * r20) + smCh * (-s2 * r02 + c2 * r22),
            )
            col1_vals = (
                c2 * r01 + s2 * r21,
                r11,
                -s2 * r01 + c2 * r21,
            )
            for colIdx, col_tuple in ((0, col0_vals), (1, col1_vals)):
                dstBase = 0 if colIdx == 0 else ARM_CH_COL1_OFF
                for axis in range(3):
                    if self.checkAbortNow(paced, epoch, startSeq):
                        return -1
                    a.filtFwd[:nSeg] = col_tuple[axis]
                    if not self.zpFiltFilt1ChPaced(
                        a, segSeq0, nSeg, dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq
                    ):
                        return -1
                    if j_idx.size > 0:
                        a.trkBufB[dstBase + j_idx * 3 + axis] = a.filtFwd[dec_idx].astype(np.float32)

        sym9_fn = getattr(self, "sym9Index", _sym9_index_fallback)

        # Strictly independent per-arm loop (side 0 = L_UA slot 7, side 1 = R_UA slot 8)
        for side in range(2):
            hasArm = hasLeftArm if side == 0 else hasRightArm
            anyHand = anyLeftHand if side == 0 else anyRightHand
            if not hasArm or not anyHand:
                continue

            armSlot = 7 + side
            handFlag = RFLAG_LHAND_OK if side == 0 else RFLAG_RHAND_OK
            handFrozenFlag = RFLAG_LHAND_FROZEN if side == 0 else RFLAG_RHAND_FROZEN
            hasArmFlag = RFLAG_HAS_L_ARM if side == 0 else RFLAG_HAS_R_ARM
            handOff = side * 3
            otherHandFlag = RFLAG_RHAND_OK if side == 0 else RFLAG_LHAND_OK
            otherHandFrozenFlag = RFLAG_RHAND_FROZEN if side == 0 else RFLAG_LHAND_FROZEN
            otherHandOff = (1 - side) * 3
            sgn = -1.0 if side == 0 else 1.0
            armFreshBit = 1 << armSlot
            chFreshBit = 1 << 2

            snapPriorValid = float(a.gridLocW[LOCW_ARM_SNAP_META + side]) > 0.5
            snapPriorRc = int(round(float(a.gridLocW[LOCW_ARM_SNAP_META + 2 + side])))
            snapPriorTSec = float(a.gridLocW[LOCW_ARM_SNAP_META + 4 + side])
            snapDeffPrev = float(a.gridLocW[LOCW_ARM_SNAP_META + 6 + side])

            # Gap #1: detect mid-window arm hot-plug (0 -> 1 transition of RFLAG_HAS_*_ARM)
            hotPlugTSess = -1e9
            hotPlugInChain = False
            if winEndIdx > 1:
                if self.checkAbort(paced, epoch, startSeq):
                    return -1
                r_win = (startSeq + np.arange(winEndIdx, dtype=np.int64)) & RING_MASK
                present = (a.ringFlags[r_win] & hasArmFlag) != 0
                hp_pos = np.flatnonzero(present[1:] & (~present[:-1])) + 1
                if hp_pos.size > 0:
                    t_hp_all = a.ringTSec[r_win[hp_pos]]
                    chain_t0 = float(a.segTSess0[chainHead])
                    in_chain = t_hp_all >= chain_t0
                    if bool(np.any(in_chain)):
                        hotPlugInChain = True
                        hotPlugTSess = float(t_hp_all[np.flatnonzero(in_chain)[-1]])

            # G2: Per-segment pre-ZP despike, transition pad (+-18 frames), >=25 clean sub-seg 4 Hz ZP filter
            nOk = 0
            a.gridLocW[LOCW_SEG_OK_START : LOCW_SEG_OK_START + MAX_SEGS] = 0.0
            a.gridLocW[LOCW_SEG_OK_END : LOCW_SEG_OK_END + MAX_SEGS] = 0.0
            for s in range(chainHead, nSegs):
                a.gridLocW[LOCW_SEG_OK_START + s] = float(nOk)
                if not bool(a.segValid[s]):
                    a.gridLocW[LOCW_SEG_OK_END + s] = float(nOk)
                    continue
                segOff = int(a.segStartIdx[s])
                segEnd = int(a.segEndIdx[s])
                nSeg = segEnd - segOff
                if nSeg < 25:
                    a.gridLocW[LOCW_SEG_OK_END + s] = float(nOk)
                    continue
                if self.checkAbort(paced, epoch, startSeq):
                    return -1
                segSeq0 = startSeq + segOff
                dtMed = float(a.segDtMed[s])
                jStart = (segOff + 1) >> 1
                jEnd = (segEnd + 1) >> 1

                r_idx = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
                rfl = a.ringFlags[r_idx]
                t_seg = a.ringTSec[r_idx]

                # Pass A: raw valid per-sample mask into segUpY7[segOff .. segEnd)
                req_bits = handFlag | hasArmFlag
                chk_bits = req_bits | handFrozenFlag | RFLAG_PAUSE
                raw_ok = (rfl & chk_bits) == req_bits
                hx = a.ringHandPos[r_idx * 6 + handOff + 0].astype(np.float64)
                hy = a.ringHandPos[r_idx * 6 + handOff + 1].astype(np.float64)
                hz = a.ringHandPos[r_idx * 6 + handOff + 2].astype(np.float64)
                n2 = hx * hx + hy * hy + hz * hz
                raw_ok &= np.isfinite(n2) & (n2 > 1e-8)
                if hotPlugInChain:
                    raw_ok &= t_seg >= hotPlugTSess
                a.segUpY7[segOff:segEnd] = raw_ok.astype(np.int16)
                a.segUpY7[MAX_WIN + segOff : MAX_WIN + segEnd] = 0

                # Pass B: detect transitions (0 <-> 1), dt gaps, and raw teleports > max(0.08, 4.5*dt)
                discont = np.zeros(nSeg, dtype=np.bool_)
                if nSeg > 1:
                    trans = raw_ok[1:] != raw_ok[:-1]
                    both_ok = raw_ok[1:] & raw_ok[:-1]
                    dt = t_seg[1:] - t_seg[:-1]
                    bad_dt = both_ok & ((dt <= 0.0) | (dt > GAP_RESET_S))
                    good_dt = both_ok & (~bad_dt)
                    dp = np.sqrt(
                        (hx[1:] - hx[:-1]) ** 2
                        + (hy[1:] - hy[:-1]) ** 2
                        + (hz[1:] - hz[:-1]) ** 2
                    )
                    tele = good_dt & (dp > np.maximum(0.08, ARM_HMM_MAX_HAND_SPD_MS * dt))
                    discont[1:] = trans | bad_dt | tele
                    a.segUpY7[MAX_WIN + segOff : MAX_WIN + segEnd] = discont.astype(np.int16)

                # Pass C: pad +-18 frames (+-0.35 s) around every discontinuity
                mask_clean = raw_ok.copy()
                disc_idx = np.flatnonzero(discont)
                for idx_d in disc_idx:
                    d_i = int(idx_d)
                    lo_p = d_i - DISCONT_PAD_FRAMES
                    if lo_p < 0:
                        lo_p = 0
                    hi_p = d_i + DISCONT_PAD_FRAMES + 1
                    if hi_p > nSeg:
                        hi_p = nSeg
                    mask_clean[lo_p:hi_p] = False

                # Pass D: enforce clean contiguous sub-segment length >= 25 samples (0.50 s)
                cleanCount = 0
                if bool(mask_clean.any()):
                    subsegs_c = _find_masked_subsegs(t_seg, mask_clean, GAP_RESET_S)
                    for r_s, r_e in subsegs_c:
                        r_len = r_e - r_s
                        if r_len < ARM_MIN_CLEAN_SUBSEG:
                            mask_clean[r_s:r_e] = False
                        else:
                            cleanCount += r_len
                a.segUpY7[segOff:segEnd] = mask_clean.astype(np.int16)
                if cleanCount < ARM_MIN_CLEAN_SUBSEG:
                    a.gridLocW[LOCW_SEG_OK_END + s] = float(nOk)
                    continue

                j_idx = np.arange(jStart, jEnd, dtype=np.int64)
                dec_idx = (j_idx << 1) - segOff

                # Filter p_hand strictly per clean contiguous sub-segment -> trkBufB[ARM_PHF_OFF..]
                hand_axes = (hx, hy, hz)
                for axis in range(3):
                    if self.checkAbort(paced, epoch, startSeq):
                        return -1
                    a.filtFwd[:nSeg] = np.where(mask_clean, hand_axes[axis], 0.0)
                    if not self.zpFiltFiltMasked1ChPaced(
                        a,
                        segSeq0,
                        nSeg,
                        a.segUpY7,
                        segOff,
                        ARM_MIN_CLEAN_SUBSEG,
                        dtMed,
                        tau4,
                        Z_BUTTER,
                        GAP_RESET_S,
                        epoch,
                        paced,
                        startSeq,
                    ):
                        return -1
                    if j_idx.size > 0:
                        a.trkBufB[ARM_PHF_OFF + j_idx * 3 + axis] = a.filtFwd[dec_idx].astype(np.float32)

                # Filter raw R_ua col 1 (up-axis -> u_arm = -col1) -> trkBufB[ARM_UARM_OFF..]
                ua_q_off = r_idx * 27 + armSlot * 3
                ua_c1 = _unpack_quat3_cols_batch(a.ringImuQ3, ua_q_off, 1)
                for axis in range(3):
                    if self.checkAbort(paced, epoch, startSeq):
                        return -1
                    a.filtFwd[:nSeg] = ua_c1[axis]
                    if not self.zpFiltFilt1ChPaced(
                        a, segSeq0, nSeg, dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq
                    ):
                        return -1
                    if j_idx.size > 0:
                        a.trkBufB[ARM_UARM_OFF + j_idx * 3 + axis] = a.filtFwd[dec_idx].astype(np.float32)

                # Pack valid 25 Hz geometry into trkBufA (12 floats/sample) with initial G3 reach & filtered speed gate
                if j_idx.size > 0 and nOk < MAX_CACHE:
                    if self.checkAbortNow(paced, epoch, startSeq):
                        return -1
                    win_i = j_idx << 1
                    r_idx_j = (startSeq + win_i) & RING_MASK
                    req_fresh = armFreshBit | chFreshBit
                    gate0 = (
                        (a.segUpY7[win_i] != 0)
                        & ((a.ringFlags[r_idx_j] & req_fresh) == req_fresh)
                        & (((a.segFlags[win_i].astype(np.int32) & 0xFF) & _SFLAG_NON_STAND_MASK) == 0)
                    )
                    if bool(gate0.any()):
                        jg = j_idx[gate0]
                        rg = r_idx_j[gate0]
                        j3_off = jg * 3
                        pnk = np.column_stack((
                            a.hmdAhf[j3_off],
                            a.hmdAhf[j3_off + 1],
                            a.hmdAhf[j3_off + 2],
                        )).astype(np.float64)
                        ph = np.column_stack((
                            a.trkBufB[ARM_PHF_OFF + j3_off],
                            a.trkBufB[ARM_PHF_OFF + j3_off + 1],
                            a.trkBufB[ARM_PHF_OFF + j3_off + 2],
                        )).astype(np.float64)
                        d_nk = np.sqrt(np.sum((ph - pnk) ** 2, axis=1))
                        sgn_ws = sgn * ws
                        c0 = np.column_stack((
                            a.trkBufB[j3_off],
                            a.trkBufB[j3_off + 1],
                            a.trkBufB[j3_off + 2],
                        )).astype(np.float64)
                        c1 = np.column_stack((
                            a.trkBufB[ARM_CH_COL1_OFF + j3_off],
                            a.trkBufB[ARM_CH_COL1_OFF + j3_off + 1],
                            a.trkBufB[ARM_CH_COL1_OFF + j3_off + 2],
                        )).astype(np.float64)
                        psh = pnk + sgn_ws * c0 - sd * c1
                        hr = ph - psh
                        d_sh_h = np.sqrt(np.sum(hr * hr, axis=1))
                        reach_ok = (d_nk <= maxNeckReach) & (d_sh_h >= 0.10) & (d_sh_h <= maxShReachInit)
                        if bool(reach_ok.any()):
                            jg = jg[reach_ok]
                            rg = rg[reach_ok]
                            ph = ph[reach_ok]
                            hr = hr[reach_ok]
                            d_sh_h = d_sh_h[reach_ok]
                            t_abs = a.ringTSec[rg]
                            n_r = int(jg.size)
                            if n_r > 1:
                                dt_h = t_abs[1:] - t_abs[:-1]
                                dp_h = np.sqrt(np.sum((ph[1:] - ph[:-1]) ** 2, axis=1))
                                ok_spd = np.ones(n_r, dtype=np.bool_)
                                chk = (dt_h > 1e-4) & (dt_h <= 0.25)
                                safe_dth = np.where(chk, dt_h, 1.0)
                                ok_spd[1:] = ~(chk & ((dp_h / safe_dth) > ARM_HMM_MAX_HAND_SPD_MS))
                                jg = jg[ok_spd]
                                ph = ph[ok_spd]
                                hr = hr[ok_spd]
                                d_sh_h = d_sh_h[ok_spd]
                                t_abs = t_abs[ok_spd]
                            n_keep = min(int(jg.size), MAX_CACHE - nOk)
                            if n_keep > 0:
                                jg = jg[:n_keep]
                                ph = ph[:n_keep]
                                hr = hr[:n_keep]
                                d_sh_h = d_sh_h[:n_keep]
                                t_abs = t_abs[:n_keep]
                                j3_k = jg * 3
                                ux = a.trkBufB[ARM_UARM_OFF + j3_k].astype(np.float64)
                                uy = a.trkBufB[ARM_UARM_OFF + j3_k + 1].astype(np.float64)
                                uz = a.trkBufB[ARM_UARM_OFF + j3_k + 2].astype(np.float64)
                                un = np.sqrt(ux * ux + uy * uy + uz * uz)
                                good_u = un > 1e-6
                                inv_u = np.where(good_u, 1.0 / np.where(good_u, un, 1.0), 0.0)
                                ux = np.where(good_u, ux * inv_u, 0.0)
                                uy = np.where(good_u, uy * inv_u, 1.0)
                                uz = np.where(good_u, uz * inv_u, 0.0)
                                tilt_deg = np.arccos(np.clip(uy, -1.0, 1.0)) * RAD_TO_DEG
                                uax = -ux
                                uay = -uy
                                uaz = -uz
                                hrx = hr[:, 0]
                                hry = hr[:, 1]
                                hrz = hr[:, 2]
                                a_val = hrx * uax + hrz * uaz
                                b_val = hrx * uaz - hrz * uax
                                c_val = hrx * hrx + hry * hry + hrz * hrz + lUa * lUa - 2.0 * lUa * (hry * uay)
                                r_amp = np.hypot(a_val, b_val)
                                d_min = np.sqrt(np.maximum(1e-12, c_val - 2.0 * lUa * r_amp))
                                d_max = np.sqrt(np.maximum(1e-12, c_val + 2.0 * lUa * r_amp))
                                pack = a.trkBufA[nOk * ARM_PACK_STRIDE : (nOk + n_keep) * ARM_PACK_STRIDE].reshape(
                                    (n_keep, ARM_PACK_STRIDE)
                                )
                                pack[:, 0] = (t_abs - tWinStart).astype(np.float32)
                                pack[:, 1] = a_val.astype(np.float32)
                                pack[:, 2] = b_val.astype(np.float32)
                                pack[:, 3] = c_val.astype(np.float32)
                                pack[:, 4] = tilt_deg.astype(np.float32)
                                pack[:, 5] = d_sh_h.astype(np.float32)
                                pack[:, 6] = ph[:, 0].astype(np.float32)
                                pack[:, 7] = ph[:, 1].astype(np.float32)
                                pack[:, 8] = ph[:, 2].astype(np.float32)
                                pack[:, 9] = jg.astype(np.float32)
                                pack[:, 10] = d_min.astype(np.float32)
                                pack[:, 11] = d_max.astype(np.float32)
                                nOk += n_keep
                a.gridLocW[LOCW_SEG_OK_END + s] = float(nOk)

            rstCodeHead = int(a.segRstType[chainHead])
            isFirstResetAnchor = bool(a.segAtRcStart[chainHead]) and (
                rstCodeHead == _RST_CODE_MOUNTING
                or rstCodeHead == _RST_CODE_MOUNTING_ONLY
                or rstCodeHead == _RST_CODE_FULL
            )
            canUseExitPrior = (
                bool(useWarmStart)
                and chainHead == 0
                and snapPriorValid
                and snapPriorRc == int(a.segRc[0])
                and not isFirstResetAnchor
                and not hotPlugInChain
            )

            if nOk < 10 and not canUseExitPrior:
                continue

            # G6: Estimate continuous per-arm d_eff in [max(0.05, L_la - 0.06), L_la + 0.145]
            dEff = self.estimateArmDeff(
                a,
                0,
                nOk,
                lUa,
                lLa,
                snapDeffPrev if (useWarmStart and not isFirstResetAnchor and not hotPlugInChain) else 0.0,
                True,
                epoch,
                paced,
                startSeq,
            )
            if not math.isfinite(dEff):
                return -1

            # Partition latest chain segments into non-overlapping dt_bin = 8.0 s bins (M <= 46)
            nBins = 0
            for s in range(chainHead, nSegs):
                if not bool(a.segValid[s]) or nBins >= ARM_HMM_MAX_BINS:
                    continue
                segT0 = float(a.segTSess0[s])
                segT1 = float(a.segTSess1[s])
                dur = max(0.0, segT1 - segT0)
                rawBins = max(1, int(math.ceil(max(dur, ARM_HMM_DT_BIN_S) / ARM_HMM_DT_BIN_S)))
                nBinsSeg = min(rawBins, ARM_HMM_MAX_BINS - nBins)
                binW = (dur / nBinsSeg) if dur > 1e-6 else ARM_HMM_DT_BIN_S
                sOk0 = int(round(float(a.gridLocW[LOCW_SEG_OK_START + s])))
                sOk1 = int(round(float(a.gridLocW[LOCW_SEG_OK_END + s])))
                qCursor = sOk0
                for b in range(nBinsSeg):
                    tEdgeHi = (segT0 - tWinStart) + (b + 1) * binW
                    q0 = qCursor
                    if b == nBinsSeg - 1:
                        qCursor = sOk1
                    else:
                        while qCursor < sOk1 and float(a.trkBufA[qCursor * ARM_PACK_STRIDE]) < tEdgeHi:
                            qCursor += 1
                    q1 = qCursor
                    tRelMid = (b + 0.5) * binW
                    bmOff = HMM_BIN_META_OFF + nBins * HMM_BIN_META_STRIDE
                    a.gridObs[bmOff + BM_TSESS] = segT0 + tRelMid
                    a.gridObs[bmOff + BM_TREL] = tRelMid
                    a.gridObs[bmOff + BM_WEFF] = 0.0
                    a.gridObs[bmOff + BM_SEG] = float(s)
                    a.gridObs[bmOff + BM_Q0] = float(q0)
                    a.gridObs[bmOff + BM_Q1] = float(q1)
                    a.gridObs[bmOff + BM_MED_RES] = 0.0
                    a.gridObs[bmOff + BM_MAD_RES] = 0.0
                    a.gridObs[bmOff + BM_THSM] = 0.0
                    a.gridObs[bmOff + BM_SIGLOC] = 90.0
                    a.gridObs[bmOff + BM_SLOC] = 0.0
                    a.gridObs[bmOff + BM_MFAR] = 0.0
                    a.gridLocW[LOCW_BIN_SWAP + nBins] = 0.0
                    a.gridLocW[LOCW_BIN_HAS_RES + nBins] = 0.0
                    a.gridLocW[LOCW_BIN_MED_ABS + nBins] = 0.0
                    nBins += 1
            if nBins == 0:
                continue

            # Evaluate bin log-likelihoods with G3, G4, G5, G7
            for m in range(nBins):
                if not self.evalArmBinLogLik(
                    a,
                    m,
                    startSeq,
                    armSlot,
                    sgn,
                    ws,
                    sd,
                    lUa,
                    dEff,
                    otherHandFlag,
                    otherHandFrozenFlag,
                    otherHandOff,
                    epoch,
                    paced,
                ):
                    return -1

            # G6: Mid-window > 5 cm optical <-> controller mode-switch re-solve (>= 2 consecutive failed tight shifted bins)
            baseMed = 0.0
            baseCnt = 0
            stepStreak = 0
            stepSign = 0
            absStreak = 0
            absSign = 0
            switchBin = -1
            absSwitchBin = -1
            for m in range(nBins):
                hasRes = float(a.gridLocW[LOCW_BIN_HAS_RES + m])
                if hasRes < 0.5 or float(a.gridLocW[LOCW_BIN_SWAP + m]) > 0.5:
                    stepStreak = 0
                    stepSign = 0
                    absStreak = 0
                    absSign = 0
                    continue
                bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
                medR = float(a.gridObs[bmOff + BM_MED_RES])
                madR = float(a.gridObs[bmOff + BM_MAD_RES])
                medAbsR = float(a.gridLocW[LOCW_BIN_MED_ABS + m])
                if madR > 0.015:
                    stepStreak = 0
                    stepSign = 0
                    absStreak = 0
                    absSign = 0
                    continue
                binFailed = medAbsR > 0.055 or hasRes >= 1.5
                if not binFailed:
                    absCur = 0
                elif medR > 0.05:
                    absCur = 1
                elif medR < -0.05:
                    absCur = -1
                else:
                    absCur = 0
                if absCur != 0:
                    if absCur == absSign:
                        absStreak += 1
                    else:
                        absStreak = 1
                        absSign = absCur
                    if absStreak >= 2 and absSwitchBin < 0:
                        absSwitchBin = m - 1
                else:
                    absStreak = 0
                    absSign = 0
                if baseCnt == 0:
                    if not binFailed:
                        baseMed = medR
                        baseCnt = 1
                else:
                    delta = medR - baseMed
                    if not binFailed:
                        stepCur = 0
                    elif delta > 0.05:
                        stepCur = 1
                    elif delta < -0.05:
                        stepCur = -1
                    else:
                        stepCur = 0
                    if stepCur != 0:
                        if stepCur == stepSign:
                            stepStreak += 1
                        else:
                            stepStreak = 1
                            stepSign = stepCur
                        if stepStreak >= 2:
                            switchBin = m - 1
                            break
                    else:
                        stepStreak = 0
                        stepSign = 0
                        if not binFailed:
                            baseMed = (baseMed * baseCnt + medR) / (baseCnt + 1)
                            baseCnt += 1

            if switchBin < 0:
                switchBin = absSwitchBin
            if switchBin >= 0:
                swQ0 = int(round(float(a.gridObs[HMM_BIN_META_OFF + switchBin * HMM_BIN_META_STRIDE + BM_Q0])))
                dEffPost = self.estimateArmDeff(
                    a, swQ0, nOk, lUa, lLa, 0.0, False, epoch, paced, startSeq
                )
                if not math.isfinite(dEffPost):
                    return -1
                dEffPre = dEff
                if switchBin > 0 and swQ0 >= 15:
                    dEffPre = self.estimateArmDeff(
                        a, 0, swQ0, lUa, lLa, 0.0, False, epoch, paced, startSeq
                    )
                    if not math.isfinite(dEffPre):
                        return -1
                if abs(dEffPost - dEff) > 0.03 or abs(dEffPre - dEff) > 0.03:
                    dEffOrig = dEff
                    nOrigPost = 0
                    for m in range(switchBin, nBins):
                        if float(a.gridLocW[LOCW_BIN_HAS_RES + m]) > 0.5 and float(a.gridLocW[LOCW_BIN_SWAP + m]) < 0.5:
                            a.sortBuf[nOrigPost] = float(a.gridLocW[LOCW_BIN_MED_ABS + m])
                            nOrigPost += 1
                    origPostMedAbs = ik_math.medianInPlace(a.sortBuf, nOrigPost) if nOrigPost >= 2 else 0.0
                    for m in range(switchBin, nBins):
                        if not self.evalArmBinLogLik(
                            a,
                            m,
                            startSeq,
                            armSlot,
                            sgn,
                            ws,
                            sd,
                            lUa,
                            dEffPost,
                            otherHandFlag,
                            otherHandFrozenFlag,
                            otherHandOff,
                            epoch,
                            paced,
                        ):
                            return -1
                    nPostRes = 0
                    for m in range(switchBin, nBins):
                        if float(a.gridLocW[LOCW_BIN_HAS_RES + m]) > 0.5 and float(a.gridLocW[LOCW_BIN_SWAP + m]) < 0.5:
                            a.sortBuf[nPostRes] = float(a.gridLocW[LOCW_BIN_MED_ABS + m])
                            nPostRes += 1
                    postMedAbs = ik_math.medianInPlace(a.sortBuf, nPostRes) if nPostRes >= 2 else 1.0
                    if postMedAbs < 0.035 and postMedAbs < origPostMedAbs - 0.010:
                        dEff = dEffPost
                        if switchBin > 0 and abs(dEffPre - dEffOrig) > 0.015:
                            for m in range(0, switchBin):
                                if not self.evalArmBinLogLik(
                                    a,
                                    m,
                                    startSeq,
                                    armSlot,
                                    sgn,
                                    ws,
                                    sd,
                                    lUa,
                                    dEffPre,
                                    otherHandFlag,
                                    otherHandFrozenFlag,
                                    otherHandOff,
                                    epoch,
                                    paced,
                                ):
                                    return -1
                    else:
                        for m in range(switchBin, nBins):
                            if not self.evalArmBinLogLik(
                                a,
                                m,
                                startSeq,
                                armSlot,
                                sgn,
                                ws,
                                sd,
                                lUa,
                                dEffOrig,
                                otherHandFlag,
                                otherHandFrozenFlag,
                                otherHandOff,
                                epoch,
                                paced,
                            ):
                                return -1

            # Count active passing bins and check G7 persistent swapped-hand guard
            activeBins = 0
            swappedBins = 0
            for m in range(nBins):
                if float(a.gridLocW[LOCW_BIN_SWAP + m]) > 0.5:
                    swappedBins += 1
                if float(a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_WEFF]) > 0.0:
                    activeBins += 1
            swappedGuardTripped = swappedBins >= 2 or (swappedBins >= 1 and swappedBins >= activeBins)
            if swappedGuardTripped or (activeBins == 0 and not canUseExitPrior):
                continue

            # G8: Exact 1D circular S^1 Forward-Backward HMM (7-tap banded conv + reset Delta_hw + exiting prior)
            if not self.runArmCircularHmm1d(
                a,
                side,
                armSlot,
                nBins,
                isFirstResetAnchor,
                canUseExitPrior,
                snapPriorTSec,
                tNextStartSess,
                useWarmStart,
                epoch,
                paced,
                startSeq,
            ):
                return -1

            # Right-edge readout scoped strictly to lastSeg / gmPub
            lastSegBin0 = -1
            lastSegBin1 = -1
            for m in range(nBins):
                bSeg = int(round(float(a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_SEG])))
                if bSeg == lastSeg:
                    if lastSegBin0 < 0:
                        lastSegBin0 = m
                    lastSegBin1 = m + 1
            if lastSegBin0 < 0:
                continue

            mPub = lastSegBin0
            bestDtPub = 1e9
            for m in range(lastSegBin0, lastSegBin1):
                dt_p = abs(float(a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_TREL]) - tRelPub)
                if dt_p < bestDtPub:
                    bestDtPub = dt_p
                    mPub = m

            pubMetaOff = HMM_BIN_META_OFF + mPub * HMM_BIN_META_STRIDE
            pubSLoc = float(a.gridObs[pubMetaOff + BM_SLOC])
            pubSigLoc = float(a.gridObs[pubMetaOff + BM_SIGLOC])
            pubMFar = float(a.gridObs[pubMetaOff + BM_MFAR])
            pubWEff = float(a.gridObs[pubMetaOff + BM_WEFF])
            pubThRad = self.interpArmBinYawRad(a, lastSegBin0, lastSegBin1, tRelPub)

            pubPass = (
                (activeBins >= 2 or canUseExitPrior)
                and pubSLoc >= ARM_HMM_G8_SLOC_MIN
                and pubSigLoc <= ARM_HMM_G8_SIG_MAX_DEG
                and pubMFar >= ARM_HMM_G8_MFAR_MIN_NATS
            )

            # Interpolate smoothed arm yaw onto lastSeg 0.5 s grid and write exact gmPub publication entry
            lfDiagIdx = int(sym9_fn(armSlot, armSlot))
            for lm in range(mLenPub):
                if (lm & 31) == 0 and self.checkAbortNow(paced, epoch, startSeq):
                    return -1
                gm = mOffPub + lm
                tRelG = float(a.gridTG[gm])
                thG = self.interpArmBinYawRad(a, lastSegBin0, lastSegBin1, tRelG)
                nearM = lastSegBin0
                nearDt = 1e9
                for m in range(lastSegBin0, lastSegBin1):
                    dt_g = abs(float(a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_TREL]) - tRelG)
                    if dt_g < nearDt:
                        nearDt = dt_g
                        nearM = m
                nOff = HMM_BIN_META_OFF + nearM * HMM_BIN_META_STRIDE
                nPass = (
                    (activeBins >= 2 or canUseExitPrior)
                    and float(a.gridObs[nOff + BM_SLOC]) >= ARM_HMM_G8_SLOC_MIN
                    and float(a.gridObs[nOff + BM_SIGLOC]) <= ARM_HMM_G8_SIG_MAX_DEG
                    and float(a.gridObs[nOff + BM_MFAR]) >= ARM_HMM_G8_MFAR_MIN_NATS
                )
                vOff = gm * GRID_VEC64_STRIDE
                dOff = gm * GRID_DIAG32_STRIDE
                bOff = gm * GRID_BYTE_STRIDE
                if nPass:
                    sigG = float(a.gridObs[nOff + BM_SIGLOC])
                    sigFloorRad = max(sigG, ARM_HMM_PUB_SIG_FLOOR_DEG) * DEG_TO_RAD
                    a.gridVec64[vOff + GV_THSM + armSlot] = thG
                    a.gridDiag32[dOff + GD_SIGSM + armSlot] = sigG
                    a.gridByte[bOff + GB_OBSST + armSlot] = (
                        OBS_OBSERVED if float(a.gridObs[nOff + BM_WEFF]) > 0.0 else OBS_BRIDGED
                    )
                    a.gridLf[gm * GRID_LF_STRIDE + lfDiagIdx] = 1.0 / (sigFloorRad * sigFloorRad)
                else:
                    a.gridDiag32[dOff + GD_SIGSM + armSlot] = 90.0
                    a.gridByte[bOff + GB_OBSST + armSlot] = OBS_UNOBSERVABLE
                    a.gridLf[gm * GRID_LF_STRIDE + lfDiagIdx] = 0.0

            gmLfDiag = gmPub * GRID_LF_STRIDE + lfDiagIdx
            if pubPass:
                sigFloorRad = max(pubSigLoc, ARM_HMM_PUB_SIG_FLOOR_DEG) * DEG_TO_RAD
                a.gridVec64[gmPub * GRID_VEC64_STRIDE + GV_THSM + armSlot] = pubThRad
                a.gridDiag32[gmPub * GRID_DIAG32_STRIDE + GD_SIGSM + armSlot] = pubSigLoc
                a.gridByte[gmPub * GRID_BYTE_STRIDE + GB_OBSST + armSlot] = (
                    OBS_OBSERVED if pubWEff > 0.0 else OBS_BRIDGED
                )
                a.gridLf[gmLfDiag] = 1.0 / (sigFloorRad * sigFloorRad)
                a.armOutActiveMask = int(a.armOutActiveMask) | (1 << side)
                a.armOutDeff[side] = dEff
                a.armOutSigmaDeg[side] = pubSigLoc
                a.armCandDeff[side] = dEff
            else:
                a.gridDiag32[gmPub * GRID_DIAG32_STRIDE + GD_SIGSM + armSlot] = 90.0
                a.gridByte[gmPub * GRID_BYTE_STRIDE + GB_OBSST + armSlot] = OBS_UNOBSERVABLE
                a.gridLf[gmLfDiag] = 0.0
                a.armOutActiveMask = int(a.armOutActiveMask) & (~(1 << side))
                a.armOutDeff[side] = 0.0
                a.armOutSigmaDeg[side] = 90.0

        return int(a.armOutActiveMask)

    def estimateArmDeff(
        self,
        a: Any,
        qStart: int,
        qEnd: int,
        lUa: float,
        lLa: float,
        dEffPrev: float,
        useContinuity: bool,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> float:
        """Continuous per-arm ``d_eff`` estimation (L5274-5391). Returns ``nan`` on abort."""
        dRef = lLa + ARM_HMM_GRIP_CTRL_M
        dLo = max(0.05, lLa - 0.06)
        dHi = lLa + 0.145
        dMaxFixed = math.sqrt(lUa * lUa + dRef * dRef + 2.0 * lUa * dRef * COS_40_DEG)
        dMinFixed = max(0.10, abs(lUa - lLa) + 0.04)

        if self.checkAbort(paced, epoch, startSeq):
            return math.nan
        if qEnd <= qStart:
            return min(dHi, max(dLo, dEffPrev)) if (useContinuity and dEffPrev > 0.0) else dRef

        blk = a.trkBufA[qStart * ARM_PACK_STRIDE : qEnd * ARM_PACK_STRIDE].reshape(-1, ARM_PACK_STRIDE)
        tilt = blk[:, 4].astype(np.float64)
        dSh = blk[:, 5].astype(np.float64)
        dSpan = blk[:, 11].astype(np.float64) - blk[:, 10].astype(np.float64)
        pass_mask = (
            (tilt >= ARM_HMM_TILT_MIN_DEG)
            & (dSh >= dMinFixed)
            & (dSh <= dMaxFixed)
            & (dSpan >= ARM_HMM_D_SPAN_MIN_M)
        )
        pass_rel = np.flatnonzero(pass_mask)
        nPass = int(pass_rel.size)
        if nPass < 15:
            return min(dHi, max(dLo, dEffPrev)) if (useContinuity and dEffPrev > 0.0) else dRef

        firstT = float(blk[int(pass_rel[0]), 0])
        lastT = float(blk[int(pass_rel[-1]), 0])

        stride = max(1, nPass // 150)
        sub_rel = pass_rel[::stride][:HUBER_CAP]
        nSub = int(sub_rel.size)
        if nSub < 10:
            return min(dHi, max(dLo, dEffPrev)) if (useContinuity and dEffPrev > 0.0) else dRef
        a.huberActIdx[:nSub] = sub_rel + qStart

        durEff = min(120.0, max(0.0, lastT - firstT))
        wSum = max(1.0, durEff / 10.0)
        delta = ARM_HMM_CAUCHY_DELTA_M
        d2 = delta * delta
        invD2 = 1.0 / d2
        twoLua = 2.0 * lUa
        sigG2 = ARM_HMM_SIGMA_GEOM_M * ARM_HMM_SIGMA_GEOM_M
        invNSub = 1.0 / float(nSub)

        # Kotlin estimateArmDeff angle grid -> vectorized NumPy (nSub, 90) FP64 distance matrix
        a_sub = blk[sub_rel, 1].astype(np.float64)[:, None]
        b_sub = blk[sub_rel, 2].astype(np.float64)[:, None]
        c_sub = blk[sub_rel, 3].astype(np.float64)[:, None]
        arg = c_sub - twoLua * (a_sub * ARM_HMM_COS_COARSE2[None, :] + b_sub * ARM_HMM_SIN_COARSE2[None, :])
        d_u = np.sqrt(np.maximum(1e-12, arg))

        nGrid = int(((dHi - dLo) / 0.01) + 1e-6) + 1
        nGridClamped = min(nGrid, 64)
        bestIdx = 0
        bestScore = 1e30
        priorScale = (2.0 if useContinuity else 0.5) * sigG2 / wSum
        for di in range(nGridClamped):
            if self.checkAbortNow(paced, epoch, startSeq):
                return math.nan
            dC = dLo + di * 0.01
            r = d_u - dC
            mean_rho = np.sum(d2 * np.log1p((r * r) * invD2), axis=0) * invNSub
            minLoss = float(np.min(mean_rho))
            gOff = dC - lLa
            zCtrl = (gOff - ARM_HMM_GRIP_CTRL_M) / ARM_HMM_GRIP_CTRL_SIG_M
            zHand = (gOff - ARM_HMM_GRIP_HAND_M) / ARM_HMM_GRIP_HAND_SIG_M
            priorCtrl = 0.5 * zCtrl * zCtrl
            priorHand = 0.5 * zHand * zHand + (2.5 if useContinuity else 0.0)
            priorPen = min(priorCtrl, priorHand) * priorScale
            if useContinuity and dEffPrev > 0.0:
                zPrev = (dC - dEffPrev) / 0.030
                priorPen += 0.5 * zPrev * zPrev * priorScale
            score = minLoss + priorPen
            a.gridLocW[LOCW_DEFF_SCORES + di] = score
            if score < bestScore:
                bestScore = score
                bestIdx = di

        dBest = dLo + bestIdx * 0.01
        if 0 < bestIdx < nGridClamped - 1:
            y0 = float(a.gridLocW[LOCW_DEFF_SCORES + bestIdx - 1])
            y1 = float(a.gridLocW[LOCW_DEFF_SCORES + bestIdx])
            y2 = float(a.gridLocW[LOCW_DEFF_SCORES + bestIdx + 1])
            denom = y0 - 2.0 * y1 + y2
            if denom > 1e-12:
                shift = 0.5 * (y0 - y2) / denom
                shift = -0.5 if shift < -0.5 else (0.5 if shift > 0.5 else shift)
                dBest += shift * 0.01
        return min(dHi, max(dLo, dBest))

    def evalArmBinLogLik(
        self,
        a: Any,
        m: int,
        startSeq: int,
        armSlot: int,
        sgn: float,
        ws: float,
        sd: float,
        lUa: float,
        dEff: float,
        otherHandFlag: int,
        otherHandFrozenFlag: int,
        otherHandOff: int,
        epoch: int,
        paced: bool,
    ) -> bool:
        """Evaluate one ``dt_bin = 8.0 s`` bin circular Cauchy log-likelihood with G3/G4/G5/G7 (L5399-5796)."""
        llOff = HMM_LL_OFF + m * ARM_HMM_K
        bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
        a.gridObs[llOff : llOff + ARM_HMM_K] = 0.0
        a.gridObs[bmOff + BM_WEFF] = 0.0
        a.gridObs[bmOff + BM_MED_RES] = 0.0
        a.gridObs[bmOff + BM_MAD_RES] = 0.0
        a.gridLocW[LOCW_BIN_SWAP + m] = 0.0
        a.gridLocW[LOCW_BIN_HAS_RES + m] = 0.0
        a.gridLocW[LOCW_BIN_MED_ABS + m] = 0.0

        q0 = int(round(float(a.gridObs[bmOff + BM_Q0])))
        q1 = int(round(float(a.gridObs[bmOff + BM_Q1])))
        nRaw = q1 - q0
        if nRaw < 5:
            return True

        if self.checkAbortNow(paced, epoch, startSeq):
            return False

        # G4: Desk-rest & stomach-rest rejection (std(p_hand_world) >= 0.04 && std(p_hand - p_neck) >= 0.04)
        blk = a.trkBufA[q0 * ARM_PACK_STRIDE : q1 * ARM_PACK_STRIDE].reshape(nRaw, ARM_PACK_STRIDE)
        t_raw = blk[:, 0].astype(np.float64)
        ph_raw = blk[:, 6:9].astype(np.float64)
        j_raw = blk[:, 9].astype(np.int64)
        hmd_nk = np.empty((nRaw, 3), dtype=np.float64)
        hmd_nk[:, 0] = a.hmdAhf[j_raw * 3 + 0].astype(np.float64)
        hmd_nk[:, 1] = a.hmdAhf[j_raw * 3 + 1].astype(np.float64)
        hmd_nk[:, 2] = a.hmdAhf[j_raw * 3 + 2].astype(np.float64)
        rel_raw = ph_raw - hmd_nk

        invRaw = 1.0 / float(nRaw)
        mW = np.sum(ph_raw, axis=0) * invRaw
        mR = np.sum(rel_raw, axis=0) * invRaw
        varW = float(np.sum((ph_raw - mW) ** 2))
        varR = float(np.sum((rel_raw - mR) ** 2))
        if math.sqrt(varW * invRaw) < 0.04 or math.sqrt(varR * invRaw) < 0.04:
            return True

        # G4 sub-mm lock check: maxSpread(p_hand) < 0.002 m over >= 1.5 s while deltaAng(UA) > 10 deg or disp(HMD) > 0.03 m
        qs = 0
        while qs < nRaw:
            if self.checkAbortNow(paced, epoch, startSeq):
                return False
            tS = float(t_raw[qs])
            qe = qs + 1
            while qe < nRaw and (float(t_raw[qe]) - tS) < 1.5:
                qe += 1
            if qe < nRaw and (qe - qs) >= 10:
                sub_p = ph_raw[qs : qe + 1]
                spread = float(np.max(np.max(sub_p, axis=0) - np.min(sub_p, axis=0)))
                if spread < 0.002:
                    j0 = int(j_raw[qs])
                    j1 = int(j_raw[qe])
                    r0 = self.ringIdx(startSeq + (j0 << 1))
                    r1 = self.ringIdx(startSeq + (j1 << 1))
                    dUa = self.quatAngleDegFromUnit3(a.ringImuQ3, r0 * 27 + armSlot * 3, r1 * 27 + armSlot * 3)
                    hdx = float(a.ringHmdPos[r1 * 3 + 0]) - float(a.ringHmdPos[r0 * 3 + 0])
                    hdy = float(a.ringHmdPos[r1 * 3 + 1]) - float(a.ringHmdPos[r0 * 3 + 1])
                    hdz = float(a.ringHmdPos[r1 * 3 + 2]) - float(a.ringHmdPos[r0 * 3 + 2])
                    if dUa > 10.0 or math.sqrt(hdx * hdx + hdy * hdy + hdz * hdz) > 0.03:
                        return True
            qs += 10

        # G5(b): Quest Pro IMU-vs-controller motion coherence (hand translates >= 0.08 m over 2 s while UA & CHEST IMUs static)
        qm = 0
        while qm < nRaw:
            if self.checkAbortNow(paced, epoch, startSeq):
                return False
            t0 = float(t_raw[qm])
            q2 = qm + 1
            while q2 < nRaw and (float(t_raw[q2]) - t0) < 2.0:
                q2 += 1
            if q2 < nRaw and (q2 - qm) >= 8:
                j0 = int(j_raw[qm])
                j1 = int(j_raw[q2])
                drx = float(rel_raw[q2, 0] - rel_raw[qm, 0])
                dry = float(rel_raw[q2, 1] - rel_raw[qm, 1])
                drz = float(rel_raw[q2, 2] - rel_raw[qm, 2])
                if math.sqrt(drx * drx + dry * dry + drz * drz) >= 0.08:
                    r0 = self.ringIdx(startSeq + (j0 << 1))
                    r1 = self.ringIdx(startSeq + (j1 << 1))
                    dAngUa = self.quatAngleDegFromUnit3(a.ringImuQ3, r0 * 27 + armSlot * 3, r1 * 27 + armSlot * 3)
                    if dAngUa < 4.0:
                        maxW = 0.0
                        qStep = qm + 1
                        while qStep <= q2:
                            jP = int(j_raw[qStep - 1])
                            jC = int(j_raw[qStep])
                            rP = self.ringIdx(startSeq + (jP << 1))
                            rC = self.ringIdx(startSeq + (jC << 1))
                            dtS = float(a.ringTSec[rC]) - float(a.ringTSec[rP])
                            if 1e-4 < dtS <= 0.25:
                                wUa = self.quatAngleDegFromUnit3(a.ringImuQ3, rP * 27 + armSlot * 3, rC * 27 + armSlot * 3) / dtS
                                wCh = self.quatAngleDegFromUnit3(a.ringImuQ3, rP * 27 + 2 * 3, rC * 27 + 2 * 3) / dtS
                                wm = wUa if wUa > wCh else wCh
                                if wm > maxW:
                                    maxW = wm
                                if maxW >= 8.0:
                                    break
                            qStep += 2
                        if maxW < 8.0:
                            return True
            qm += 12

        # G3: Per-frame physical arm reach, bent elbow (>= 40 deg), UA tilt (>= 22 deg), span >= 0.08 m, sphere intersection
        dMaxReach = lUa + dEff + 0.15
        dMaxBend = math.sqrt(lUa * lUa + dEff * dEff + 2.0 * lUa * dEff * COS_40_DEG)
        dHiAllowed = min(dMaxBend, dMaxReach)
        dMinBend = max(0.10, abs(lUa - dEff) + 0.04)

        tilt = blk[:, 4].astype(np.float64)
        dSh = blk[:, 5].astype(np.float64)
        dMin = blk[:, 10].astype(np.float64)
        dMax = blk[:, 11].astype(np.float64)
        g3_mask = (
            (tilt >= ARM_HMM_TILT_MIN_DEG)
            & (dSh >= dMinBend)
            & (dSh <= dHiAllowed)
            & ((dMax - dMin) >= ARM_HMM_D_SPAN_MIN_M)
            & (dMin <= dEff + ARM_HMM_D_REACH_MARGIN_M)
            & (dMax >= dEff - ARM_HMM_D_REACH_MARGIN_M)
        )
        pass_rel = np.flatnonzero(g3_mask)
        nPass = int(pass_rel.size)
        if nPass < 5:
            return True

        stride = max(1, nPass // 60)
        use_rel = pass_rel[::stride][:HUBER_CAP]
        nUse = int(use_rel.size)
        if nUse < 5:
            return True
        a.huberActIdx[:nUse] = use_rel + q0

        # Exact ref_v3_1 Cauchy log-likelihood across K = 180 angles (2.0 deg step)
        # Kotlin evalArmBinLogLik K=180 loop -> vectorized NumPy (nUse, 180) FP64 grid
        if self.checkAbortNow(paced, epoch, startSeq):
            return False
        delta = ARM_HMM_CAUCHY_DELTA_M
        d2 = delta * delta
        invD2 = 1.0 / d2
        inv2Sig2 = 0.5 / (ARM_HMM_SIGMA_GEOM_M * ARM_HMM_SIGMA_GEOM_M)
        twoLua = 2.0 * lUa
        nFullBin = max(10.0, 0.35 * ARM_HMM_DT_BIN_S * 25.0)
        wb = (ARM_HMM_DT_BIN_S / ARM_HMM_TAU_CORR_S) * min(1.0, float(nPass) / nFullBin)
        invUse = 1.0 / float(nUse)
        dLoDeff = max(0.05, float(self.boneLowerArmLen) - 0.06)
        dHiDeff = float(self.boneLowerArmLen) + 0.145

        a_use = blk[use_rel, 1].astype(np.float64)[:, None]
        b_use = blk[use_rel, 2].astype(np.float64)[:, None]
        c_use = blk[use_rel, 3].astype(np.float64)[:, None]
        arg = c_use - twoLua * (a_use * ARM_HMM_COS[None, :] + b_use * ARM_HMM_SIN[None, :])
        d_u = np.sqrt(np.maximum(1e-12, arg))
        r_mat = d_u - dEff
        sum_rho = np.sum(d2 * np.log1p((r_mat * r_mat) * invD2), axis=0)
        mean_d = np.sum(d_u, axis=0) * invUse
        var_d = np.maximum(0.0, np.sum(d_u * d_u, axis=0) * invUse - mean_d * mean_d)

        valid_mv = (mean_d >= dLoDeff) & (mean_d <= dHiDeff) & (var_d < 1e30)
        if bool(np.any(valid_mv)):
            kMinVar = int(np.argmin(np.where(valid_mv, var_d, np.inf)))
        else:
            kMinVar = -1

        ll_arr = -wb * inv2Sig2 * (sum_rho * invUse)
        a.gridObs[llOff : llOff + ARM_HMM_K] = ll_arr
        best_k = int(np.argmax(ll_arr))
        if float(ll_arr[best_k]) > -1e30:
            kMap = best_k
            maxLL = float(ll_arr[best_k])
        else:
            kMap = 0
            maxLL = -1e30

        # G5(a): Best-fit forearm residual quality at bin MAP angle psi* + G6 median/MAD diagnostics
        sr_map = d_u[:, kMap] - dEff
        ar_map = np.abs(sr_map)
        a.huberTx[:nUse] = sr_map
        a.sortBuf[:nUse] = ar_map
        inlCnt = int(np.count_nonzero(ar_map <= 0.07))

        j_use = j_raw[use_rel]
        r_use = (startSeq + (j_use << 1)) & RING_MASK
        rfl_use = a.ringFlags[r_use]
        other_ok = ((rfl_use & otherHandFlag) != 0) & ((rfl_use & otherHandFrozenFlag) == 0)
        otherValidCnt = int(np.count_nonzero(other_ok))
        closerOtherCnt = 0
        if otherValidCnt > 0:
            j_o = j_use[other_ok]
            j3_o = j_o * 3
            neg_sgn_ws = -sgn * ws
            p_sh_ox = (
                a.hmdAhf[j3_o + 0].astype(np.float64)
                + neg_sgn_ws * a.trkBufB[j3_o + 0].astype(np.float64)
                - sd * a.trkBufB[ARM_CH_COL1_OFF + j3_o + 0].astype(np.float64)
            )
            p_sh_oy = (
                a.hmdAhf[j3_o + 1].astype(np.float64)
                + neg_sgn_ws * a.trkBufB[j3_o + 1].astype(np.float64)
                - sd * a.trkBufB[ARM_CH_COL1_OFF + j3_o + 1].astype(np.float64)
            )
            p_sh_oz = (
                a.hmdAhf[j3_o + 2].astype(np.float64)
                + neg_sgn_ws * a.trkBufB[j3_o + 2].astype(np.float64)
                - sd * a.trkBufB[ARM_CH_COL1_OFF + j3_o + 2].astype(np.float64)
            )
            ph_o = ph_raw[use_rel[other_ok]]
            d_sh_o = dSh[use_rel[other_ok]]
            odx = ph_o[:, 0] - p_sh_ox
            ody = ph_o[:, 1] - p_sh_oy
            odz = ph_o[:, 2] - p_sh_oz
            closerOtherCnt = int(np.count_nonzero(d_sh_o > np.sqrt(odx * odx + ody * ody + odz * odz) + 0.15))

        medAbsRes = ik_math.medianInPlace(a.sortBuf, nUse)
        inlFrac = float(inlCnt) * invUse
        medSignedRes = ik_math.medianInPlace(a.huberTx, nUse)
        a.sortBuf[:nUse] = np.abs(a.huberTx[:nUse] - medSignedRes)
        madRes = ik_math.medianInPlace(a.sortBuf, nUse)

        # G6: Inspect d_eff-invariant minimum-variance angle kMinVar only when fit failed or sloppy
        curFitFailed = medAbsRes > 0.055 or abs(medSignedRes) > 0.04
        curFitSloppy = madRes > 0.018 and medAbsRes > 0.020
        kMinVarUsed = False
        if (curFitFailed or curFitSloppy) and kMinVar >= 0 and kMinVar != kMap:
            a.huberTx[:nUse] = d_u[:, kMinVar] - dEff
            medMv = ik_math.medianInPlace(a.huberTx, nUse)
            a.sortBuf[:nUse] = np.abs(a.huberTx[:nUse] - medMv)
            madMv = ik_math.medianInPlace(a.sortBuf, nUse)
            if curFitFailed:
                acceptMv = madMv <= 0.015 and (madMv < madRes or (abs(medMv) > 0.05 and abs(medSignedRes) <= 0.05))
            else:
                acceptMv = madMv <= 0.012 and madMv < 0.5 * madRes and abs(medMv) > 0.05
            if acceptMv:
                medSignedRes = medMv
                madRes = madMv
                kMinVarUsed = True

        a.gridObs[bmOff + BM_MED_RES] = medSignedRes
        a.gridObs[bmOff + BM_MAD_RES] = madRes
        a.gridLocW[LOCW_BIN_MED_ABS + m] = medAbsRes
        a.gridLocW[LOCW_BIN_HAS_RES + m] = 2.0 if kMinVarUsed else 1.0

        # G7: Swapped L/R controller guard (cross-shoulder proximity OR cross-hand residual fit < 0.04 m)
        binSwapped = otherValidCnt >= 5 and (closerOtherCnt * 10 >= otherValidCnt * 6)
        if not binSwapped and medAbsRes > 0.07 and otherValidCnt >= 5:
            if self.checkAbortNow(paced, epoch, startSeq):
                return False
            r_o = r_use[other_ok]
            j_o = j_use[other_ok]
            ohx = a.ringHandPos[r_o * 6 + otherHandOff + 0].astype(np.float64)
            ohy = a.ringHandPos[r_o * 6 + otherHandOff + 1].astype(np.float64)
            ohz = a.ringHandPos[r_o * 6 + otherHandOff + 2].astype(np.float64)
            oh_ok = (
                np.isfinite(ohx)
                & np.isfinite(ohy)
                & np.isfinite(ohz)
                & ((ohx * ohx + ohy * ohy + ohz * ohz) > 1e-8)
            )
            oh_idx = np.flatnonzero(oh_ok)[:SORT_BUF_CAP]
            if oh_idx.size >= 5:
                ohx_v = ohx[oh_idx][:, None]
                ohy_v = ohy[oh_idx][:, None]
                ohz_v = ohz[oh_idx][:, None]
                j3_c = j_o[oh_idx] * 3
                sgn_ws = sgn * ws
                pShOwnX = (
                    a.hmdAhf[j3_c + 0].astype(np.float64)
                    + sgn_ws * a.trkBufB[j3_c + 0].astype(np.float64)
                    - sd * a.trkBufB[ARM_CH_COL1_OFF + j3_c + 0].astype(np.float64)
                )[:, None]
                pShOwnY = (
                    a.hmdAhf[j3_c + 1].astype(np.float64)
                    + sgn_ws * a.trkBufB[j3_c + 1].astype(np.float64)
                    - sd * a.trkBufB[ARM_CH_COL1_OFF + j3_c + 1].astype(np.float64)
                )[:, None]
                pShOwnZ = (
                    a.hmdAhf[j3_c + 2].astype(np.float64)
                    + sgn_ws * a.trkBufB[j3_c + 2].astype(np.float64)
                    - sd * a.trkBufB[ARM_CH_COL1_OFF + j3_c + 2].astype(np.float64)
                )[:, None]
                ux = a.trkBufB[ARM_UARM_OFF + j3_c + 0].astype(np.float64)
                uy = a.trkBufB[ARM_UARM_OFF + j3_c + 1].astype(np.float64)
                uz = a.trkBufB[ARM_UARM_OFF + j3_c + 2].astype(np.float64)
                un = np.sqrt(ux * ux + uy * uy + uz * uz)
                inv_u = np.where(un > 1e-6, 1.0 / np.where(un > 1e-6, un, 1.0), 1.0)
                uax = (-ux * inv_u)[:, None]
                uay = (-uy * inv_u)[:, None]
                uaz = (-uz * inv_u)[:, None]
                cc = ARM_HMM_COS_COARSE4[None, :]
                sc = ARM_HMM_SIN_COARSE4[None, :]
                elX = pShOwnX + lUa * (cc * uax + sc * uaz)
                elY = pShOwnY + lUa * uay
                elZ = pShOwnZ + lUa * (-sc * uax + cc * uaz)
                dx = ohx_v - elX
                dy = ohy_v - elY
                dz = ohz_v - elZ
                cross_res = np.abs(np.sqrt(dx * dx + dy * dy + dz * dz) - dEff)
                bestCrossMed = float(np.min(np.median(cross_res, axis=0)))
                if bestCrossMed < 0.04:
                    binSwapped = True

        if binSwapped:
            a.gridLocW[LOCW_BIN_SWAP + m] = 1.0
            a.gridObs[llOff : llOff + ARM_HMM_K] = 0.0
            return True

        if medAbsRes > 0.055 or inlFrac < 0.60:
            a.gridObs[llOff : llOff + ARM_HMM_K] = 0.0
            return True

        a.gridObs[llOff : llOff + ARM_HMM_K] -= maxLL
        a.gridObs[bmOff + BM_WEFF] = wb
        return True

    def runArmCircularHmm1d(
        self,
        a: Any,
        side: int,
        armSlot: int,
        nBins: int,
        isFirstResetAnchor: bool,
        canUseExitPrior: bool,
        snapPriorTSec: float,
        tNextStartSess: float,
        useWarmStart: bool,
        epoch: int,
        paced: bool,
        startSeq: int,
    ) -> bool:
        """Exact 1D circular ``S^1`` Forward-Backward HMM smoother (L5803-6026)."""
        qRad = ARM_HMM_Q_DEG_RT_S * DEG_TO_RAD
        slipSigRad = ARM_HMM_RST_SLIP_SIG_DEG * DEG_TO_RAD
        unifLogP = -math.log(float(ARM_HMM_K))
        workA = HMM_WORK_A_OFF
        workB = HMM_WORK_B_OFF

        # 1. Forward pass (m = 0 until nBins)
        for m in range(nBins):
            if (m & 3) == 0 and self.checkAbortNow(paced, epoch, startSeq):
                return False
            bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
            curSeg = int(round(float(a.gridObs[bmOff + BM_SEG])))
            llOff = HMM_LL_OFF + m * ARM_HMM_K
            alphaOff = HMM_ALPHA_OFF + m * ARM_HMM_K

            if m == 0:
                if canUseExitPrior:
                    dtGap = max(0.0, float(a.gridObs[bmOff + BM_TSESS]) - snapPriorTSec)
                    sigGap = qRad * math.sqrt(min(300.0, max(dtGap, 0.1)))
                    pSnapOff = LOCW_ARM_PRIOR_SNAP + side * ARM_HMM_K
                    a.gridObs[workB : workB + ARM_HMM_K] = a.gridLocW[pSnapOff : pSnapOff + ARM_HMM_K]
                    if dtGap <= 0.1:
                        a.gridObs[workA : workA + ARM_HMM_K] = a.gridObs[workB : workB + ARM_HMM_K]
                    elif sigGap <= 2.5 * DEG_TO_RAD:
                        self.buildArm7TapKernel(sigGap, a.vec9A)
                        self.convolveArmLog7Tap(a, a.gridObs, workB, a.vec9A, a.gridObs, workA)
                    else:
                        self.buildArmWrappedGaussianKernel(0.0, sigGap, 0.0, slipSigRad, a.gridLocW, LOCW_KERN_WORK)
                        self.convolveArmLogFull(a, a.gridObs, workB, a.gridLocW, LOCW_KERN_WORK, a.gridObs, workA)
                elif isFirstResetAnchor:
                    a.gridObs[workA : workA + ARM_HMM_K] = ARM_HMM_LP_RST
                else:
                    a.gridObs[workA : workA + ARM_HMM_K] = unifLogP
            else:
                prevBmOff = HMM_BIN_META_OFF + (m - 1) * HMM_BIN_META_STRIDE
                prevSeg = int(round(float(a.gridObs[prevBmOff + BM_SEG])))
                prevAlphaOff = HMM_ALPHA_OFF + (m - 1) * ARM_HMM_K
                dtM = max(0.1, float(a.gridObs[bmOff + BM_TSESS]) - float(a.gridObs[prevBmOff + BM_TSESS]))
                if curSeg != prevSeg:
                    # Pure-yaw reset boundary: exact Delta_hw shift + slip mixture + wide reset prior
                    dhw = float(a.chainDhw[curSeg * NUM_IMUS + armSlot])
                    lDiff = float(a.chainLDiff[curSeg * NUM_IMUS + armSlot])
                    sigC = math.hypot(ARM_HMM_RST_CONT_SIG_DEG * DEG_TO_RAD, qRad * math.sqrt(min(300.0, dtM)))
                    if lDiff >= 5.0:
                        self.buildArmWrappedGaussianKernel(-dhw, slipSigRad, 0.0, slipSigRad, a.gridLocW, LOCW_KERN_WORK)
                    else:
                        self.buildArmWrappedGaussianKernel(
                            -dhw, sigC, ARM_HMM_RST_P_SLIP, slipSigRad, a.gridLocW, LOCW_KERN_WORK
                        )
                    if self.checkAbortNow(paced, epoch, startSeq):
                        return False
                    self.convolveArmLogFull(a, a.gridObs, prevAlphaOff, a.gridLocW, LOCW_KERN_WORK, a.gridObs, workA)
                    a.gridObs[workA : workA + ARM_HMM_K] += ARM_HMM_LP_RST
                    self.normalizeLogDistInPlace(a.gridObs, workA)
                elif abs(dtM - ARM_HMM_DT_BIN_S) < 0.05:
                    self.convolveArmLog7Tap(a, a.gridObs, prevAlphaOff, ARM_HMM_K7_STEP, a.gridObs, workA)
                else:
                    self.buildArm7TapKernel(qRad * math.sqrt(min(300.0, dtM)), a.vec9A)
                    self.convolveArmLog7Tap(a, a.gridObs, prevAlphaOff, a.vec9A, a.gridObs, workA)

            a.gridObs[alphaOff : alphaOff + ARM_HMM_K] = (
                a.gridObs[workA : workA + ARM_HMM_K] + a.gridObs[llOff : llOff + ARM_HMM_K]
            )
            self.normalizeLogDistInPlace(a.gridObs, alphaOff)

        # Capture strictly exiting-only forward logAlpha prior for next 30 s stride (zero double-counting)
        if useWarmStart:
            mExit = -1
            for m in range(nBins):
                if float(a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_TSESS]) < tNextStartSess:
                    mExit = m
            if mExit >= 0:
                exitOff = HMM_ALPHA_OFF + mExit * ARM_HMM_K
                exitBmOff = HMM_BIN_META_OFF + mExit * HMM_BIN_META_STRIDE
                exitSeg = int(round(float(a.gridObs[exitBmOff + BM_SEG])))
                exitT = float(a.gridObs[exitBmOff + BM_TSESS])
                a.gridObs[workA : workA + ARM_HMM_K] = a.gridObs[exitOff : exitOff + ARM_HMM_K]
                # If a pure-yaw reset lies inside [exitT, tNextStartSess), transport forward to match next segRc[0]
                if mExit + 1 < nBins:
                    nextSeg = int(round(float(a.gridObs[HMM_BIN_META_OFF + (mExit + 1) * HMM_BIN_META_STRIDE + BM_SEG])))
                    if nextSeg != exitSeg and float(a.segTSess0[nextSeg]) <= tNextStartSess:
                        dhw = float(a.chainDhw[nextSeg * NUM_IMUS + armSlot])
                        lDiff = float(a.chainLDiff[nextSeg * NUM_IMUS + armSlot])
                        dtGap = max(0.0, float(a.segTSess0[nextSeg]) - exitT)
                        sigC = math.hypot(ARM_HMM_RST_CONT_SIG_DEG * DEG_TO_RAD, qRad * math.sqrt(min(300.0, dtGap)))
                        if lDiff >= 5.0:
                            self.buildArmWrappedGaussianKernel(
                                -dhw, slipSigRad, 0.0, slipSigRad, a.gridLocW, LOCW_KERN_WORK
                            )
                        else:
                            self.buildArmWrappedGaussianKernel(
                                -dhw, sigC, ARM_HMM_RST_P_SLIP, slipSigRad, a.gridLocW, LOCW_KERN_WORK
                            )
                        self.convolveArmLogFull(a, a.gridObs, workA, a.gridLocW, LOCW_KERN_WORK, a.gridObs, workB)
                        a.gridObs[workA : workA + ARM_HMM_K] = a.gridObs[workB : workB + ARM_HMM_K] + ARM_HMM_LP_RST
                        self.normalizeLogDistInPlace(a.gridObs, workA)
                        exitSeg = nextSeg
                        exitT = float(a.segTSess0[nextSeg])
                candOff = LOCW_ARM_PRIOR_CAND + side * ARM_HMM_K
                a.gridLocW[candOff : candOff + ARM_HMM_K] = a.gridObs[workA : workA + ARM_HMM_K]
                a.armCandValid[side] = True
                a.armCandRc[side] = int(a.segRc[exitSeg])
                a.armCandTSec[side] = exitT

        # 2. Streaming backward pass (2-row logBetaCur / logBetaNext) + marginal posterior stats
        betaCurOff = HMM_BETA_CUR_OFF
        betaNextOff = HMM_BETA_NEXT_OFF
        a.gridObs[betaCurOff : betaCurOff + ARM_HMM_K] = 0.0

        for m in range(nBins - 1, -1, -1):
            if (m & 3) == 0 and self.checkAbortNow(paced, epoch, startSeq):
                return False
            bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
            alphaOff = HMM_ALPHA_OFF + m * ARM_HMM_K

            # Combine logAlpha + logBetaCur -> normalized posterior logPost in workA
            lp = a.gridObs[alphaOff : alphaOff + ARM_HMM_K] + a.gridObs[betaCurOff : betaCurOff + ARM_HMM_K]
            a.gridObs[workA : workA + ARM_HMM_K] = lp
            best_k = int(np.argmax(lp))
            if float(lp[best_k]) > -1e30:
                kMap = best_k
                maxLp = float(lp[best_k])
            else:
                kMap = 0
                maxLp = -1e30
            p_unnorm = np.exp(lp - maxLp)
            a.gridObs[workB : workB + ARM_HMM_K] = p_unnorm
            sumExp = float(np.sum(p_unnorm))
            invSum = 1.0 / max(sumExp, 1e-300)
            lse = maxLp + math.log(max(sumExp, 1e-300))

            # MAP-centered +-30 deg (+-15 cells) circular mean, local mass s_loc, local std sig_loc
            loc_idx = (kMap + _ARM_LOC_OFFSETS) % ARM_HMM_K
            pk = p_unnorm[loc_idx] * invSum
            sLoc = float(np.sum(pk))
            cLoc = float(np.dot(pk, ARM_HMM_COS[loc_idx]))
            sLocSin = float(np.dot(pk, ARM_HMM_SIN[loc_idx]))
            phiMap = float(ARM_HMM_PHI[kMap])
            rLocHyp = math.hypot(cLoc, sLocSin)
            thSm = math.atan2(sLocSin, cLoc) if (sLoc > 0.1 and rLocHyp > 1e-12) else phiMap
            rLocNorm = rLocHyp / max(sLoc, 1e-12)
            if rLocNorm < 1e-12:
                rLocNorm = 1e-12
            elif rLocNorm > 1.0 - 1e-12:
                rLocNorm = 1.0 - 1e-12
            sigLoc = math.sqrt(max(0.0, -2.0 * math.log(rLocNorm))) * RAD_TO_DEG
            if sigLoc < ARM_HMM_SIG_MIN_DEG:
                sigLoc = ARM_HMM_SIG_MIN_DEG
            elif sigLoc > ARM_HMM_SIG_MAX_DEG:
                sigLoc = ARM_HMM_SIG_MAX_DEG

            # Far-mode (|psi - psi_MAP| > 45 deg -> cell distance > 22) log-odds margin in nats
            dist_c = np.abs(_ARM_K_IDX - kMap)
            dist_c = np.minimum(dist_c, ARM_HMM_K - dist_c)
            far_lp = lp[dist_c > ARM_HMM_FAR_CELLS]
            maxFarLp = max(-1e30, float(np.max(far_lp))) if far_lp.size > 0 else -1e30
            mFar = (float(lp[kMap]) - lse) - (maxFarLp - lse)

            a.gridObs[bmOff + BM_THSM] = thSm
            a.gridObs[bmOff + BM_SIGLOC] = sigLoc
            a.gridObs[bmOff + BM_SLOC] = sLoc
            a.gridObs[bmOff + BM_MFAR] = mFar

            # Step backward from m to m - 1
            if m > 0:
                curSeg = int(round(float(a.gridObs[bmOff + BM_SEG])))
                prevBmOff = HMM_BIN_META_OFF + (m - 1) * HMM_BIN_META_STRIDE
                prevSeg = int(round(float(a.gridObs[prevBmOff + BM_SEG])))
                llOff = HMM_LL_OFF + m * ARM_HMM_K
                dtM = max(0.1, float(a.gridObs[bmOff + BM_TSESS]) - float(a.gridObs[prevBmOff + BM_TSESS]))
                if curSeg != prevSeg:
                    a.gridObs[workA : workA + ARM_HMM_K] = (
                        a.gridObs[betaCurOff : betaCurOff + ARM_HMM_K]
                        + a.gridObs[llOff : llOff + ARM_HMM_K]
                        + ARM_HMM_LP_RST
                    )
                    self.normalizeLogDistInPlace(a.gridObs, workA)
                    dhw = float(a.chainDhw[curSeg * NUM_IMUS + armSlot])
                    lDiff = float(a.chainLDiff[curSeg * NUM_IMUS + armSlot])
                    sigC = math.hypot(ARM_HMM_RST_CONT_SIG_DEG * DEG_TO_RAD, qRad * math.sqrt(min(300.0, dtM)))
                    if lDiff >= 5.0:
                        self.buildArmWrappedGaussianKernel(
                            +dhw, slipSigRad, 0.0, slipSigRad, a.gridLocW, LOCW_KERN_WORK
                        )
                    else:
                        self.buildArmWrappedGaussianKernel(
                            +dhw, sigC, ARM_HMM_RST_P_SLIP, slipSigRad, a.gridLocW, LOCW_KERN_WORK
                        )
                    if self.checkAbortNow(paced, epoch, startSeq):
                        return False
                    self.convolveArmLogFull(a, a.gridObs, workA, a.gridLocW, LOCW_KERN_WORK, a.gridObs, betaNextOff)
                else:
                    a.gridObs[workA : workA + ARM_HMM_K] = (
                        a.gridObs[betaCurOff : betaCurOff + ARM_HMM_K]
                        + a.gridObs[llOff : llOff + ARM_HMM_K]
                    )
                    self.normalizeLogDistInPlace(a.gridObs, workA)
                    if abs(dtM - ARM_HMM_DT_BIN_S) < 0.05:
                        self.convolveArmLog7Tap(a, a.gridObs, workA, ARM_HMM_K7_STEP, a.gridObs, betaNextOff)
                    else:
                        self.buildArm7TapKernel(qRad * math.sqrt(min(300.0, dtM)), a.vec9A)
                        self.convolveArmLog7Tap(a, a.gridObs, workA, a.vec9A, a.gridObs, betaNextOff)
                betaCurOff, betaNextOff = betaNextOff, betaCurOff
        return True

    def interpArmBinYawRad(self, a: Any, bin0: int, bin1: int, tRel: float) -> float:
        """Circularly interpolate smoothed arm yaw across ``[bin0, bin1)`` at ``tRel`` (L6028-6046)."""
        if bin1 <= bin0:
            return 0.0
        if bin1 - bin0 == 1:
            return float(a.gridObs[HMM_BIN_META_OFF + bin0 * HMM_BIN_META_STRIDE + BM_THSM])
        lo = bin0
        hi = bin1 - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if float(a.gridObs[HMM_BIN_META_OFF + mid * HMM_BIN_META_STRIDE + BM_TREL]) < tRel:
                lo = mid + 1
            else:
                hi = mid
        if lo == bin0:
            return float(a.gridObs[HMM_BIN_META_OFF + bin0 * HMM_BIN_META_STRIDE + BM_THSM])
        off0 = HMM_BIN_META_OFF + (lo - 1) * HMM_BIN_META_STRIDE
        off1 = HMM_BIN_META_OFF + lo * HMM_BIN_META_STRIDE
        t0 = float(a.gridObs[off0 + BM_TREL])
        t1 = float(a.gridObs[off1 + BM_TREL])
        th0 = float(a.gridObs[off0 + BM_THSM])
        th1 = float(a.gridObs[off1 + BM_THSM])
        frac = (tRel - t0) / max(1e-6, t1 - t0)
        if frac < 0.0:
            frac = 0.0
        elif frac > 1.0:
            frac = 1.0
        return float(ik_math.wrapRad(th0 + frac * float(ik_math.wrapRad(th1 - th0))))

    def normalizeLogDistInPlace(self, buf: np.ndarray, off: int) -> None:
        """Normalize a K=180 log-distribution in-place via shifted log-sum-exp (L6048-6063)."""
        # Kotlin normalizeLogDistInPlace -> vectorized NumPy shifted log-sum-exp (FP64)
        sl = buf[off : off + ARM_HMM_K]
        m = float(sl.max())
        if not math.isfinite(m):
            sl[:] = -math.log(float(ARM_HMM_K))
            return
        if m < -1e30:
            m = -1e30
        s = float(np.exp(sl - m).sum())
        lse = m + math.log(s if s > 1e-300 else 1e-300)
        sl -= lse

    def buildArm7TapKernel(self, sigmaRad: float, out7: np.ndarray) -> None:
        """Build normalized 7-tap Gaussian circular transition kernel (L6065-6078)."""
        # Kotlin buildArm7TapKernel -> vectorized 7-tap FP64 Gaussian weights
        s_eff = max(float(sigmaRad), 0.25 * _ARM_HMM_DPHI)
        inv2s2 = 0.5 / (s_eff * s_eff)
        w = np.exp(-_ARM_K7_X_SQ * inv2s2)
        w *= 1.0 / max(float(w.sum()), 1e-300)
        out7[:7] = w

    def convolveArmLog7Tap(
        self,
        a: Any,
        srcBuf: np.ndarray,
        srcOff: int,
        k7: np.ndarray,
        dstBuf: np.ndarray,
        dstOff: int,
    ) -> None:
        """7-tap banded circular convolution in probability space with uniform slip (L6080-6122)."""
        # Kotlin convolveArmLog7Tap -> vectorized wrap-padded np.convolve 7-tap FP64
        sl = srcBuf[srcOff : srcOff + ARM_HMM_K]
        m = float(sl.max())
        if not math.isfinite(m):
            dstBuf[dstOff : dstOff + ARM_HMM_K] = -math.log(float(ARM_HMM_K))
            return
        if m < -1e30:
            m = -1e30
        p = np.exp(sl - m)
        s_p = float(p.sum())
        p *= 1.0 / (s_p if s_p > 1e-300 else 1e-300)
        if a is not None and hasattr(a, "huberTx"):
            a.huberTx[:ARM_HMM_K] = p
        p_pad = np.empty(ARM_HMM_K + 6, dtype=np.float64)
        p_pad[3 : ARM_HMM_K + 3] = p
        p_pad[0:3] = p[ARM_HMM_K - 3 : ARM_HMM_K]
        p_pad[ARM_HMM_K + 3 : ARM_HMM_K + 6] = p[0:3]
        conv = np.convolve(p_pad, k7[:7], mode="valid")
        keep = 1.0 - ARM_HMM_UNIF_SLIP
        slip_unif = ARM_HMM_UNIF_SLIP / float(ARM_HMM_K)
        out = np.log(np.maximum(keep * conv + slip_unif, 1e-300))
        m2 = float(out.max())
        if not math.isfinite(m2):
            dstBuf[dstOff : dstOff + ARM_HMM_K] = -math.log(float(ARM_HMM_K))
            return
        if m2 < -1e30:
            m2 = -1e30
        s2 = float(np.exp(out - m2).sum())
        dstBuf[dstOff : dstOff + ARM_HMM_K] = out - (m2 + math.log(s2 if s2 > 1e-300 else 1e-300))

    def buildArmWrappedGaussianKernel(
        self,
        shiftRad: float,
        sigmaRad: float,
        pSlip: float,
        slipSigRad: float,
        outBuf: np.ndarray,
        outOff: int,
    ) -> None:
        """Build wrapped Gaussian (plus optional slip mixture) kernel on ``S^1`` (L6124-6171)."""
        # Kotlin buildArmWrappedGaussianKernel -> vectorized wrapped Gaussian mixture (FP64)
        s_eff = max(float(sigmaRad), 0.25 * _ARM_HMM_DPHI)
        inv2s2 = 0.5 / (s_eff * s_eff)
        d1 = ik_math.wrapRad(_ARM_K_DPHI - float(shiftRad))
        d2 = d1 + _TWO_PI
        d3 = d1 - _TWO_PI
        d1_sq = d1 * d1
        d2_sq = d2 * d2
        d3_sq = d3 * d3
        g = np.exp(-d1_sq * inv2s2) + np.exp(-d2_sq * inv2s2) + np.exp(-d3_sq * inv2s2)
        g *= 1.0 / max(float(np.sum(g)), 1e-300)
        if pSlip > 0.0:
            ss_eff = max(float(slipSigRad), _ARM_HMM_DPHI)
            inv2ss2 = 0.5 / (ss_eff * ss_eff)
            gs = np.exp(-d1_sq * inv2ss2) + np.exp(-d2_sq * inv2ss2) + np.exp(-d3_sq * inv2ss2)
            gs *= 1.0 / max(float(np.sum(gs)), 1e-300)
            v = (1.0 - float(pSlip)) * g + float(pSlip) * gs
            v *= 1.0 / max(float(np.sum(v)), 1e-300)
            outBuf[outOff : outOff + ARM_HMM_K] = v
        else:
            outBuf[outOff : outOff + ARM_HMM_K] = g

    def convolveArmLogFull(
        self,
        a: Any,
        srcBuf: np.ndarray,
        srcOff: int,
        kernBuf: np.ndarray,
        kernOff: int,
        dstBuf: np.ndarray,
        dstOff: int,
    ) -> None:
        """Full circular convolution in probability space without uniform slip (L6173-6210)."""
        # Kotlin convolveArmLogFull -> vectorized circulant matrix-vector multiply (FP64)
        sl = srcBuf[srcOff : srcOff + ARM_HMM_K]
        m = float(np.max(sl))
        if not math.isfinite(m):
            dstBuf[dstOff : dstOff + ARM_HMM_K] = -math.log(float(ARM_HMM_K))
            return
        if m < -1e30:
            m = -1e30
        p = np.exp(sl - m)
        p *= 1.0 / max(float(np.sum(p)), 1e-300)
        if a is not None and hasattr(a, "huberTx"):
            a.huberTx[:ARM_HMM_K] = p
        kern = kernBuf[kernOff : kernOff + ARM_HMM_K]
        conv = kern[_ARM_CIRC_DIFF_IDX] @ p
        dstBuf[dstOff : dstOff + ARM_HMM_K] = np.log(np.maximum(conv, 1e-300))
        self.normalizeLogDistInPlace(dstBuf, dstOff)

def _build_grid_tables_for_k(k_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    if k_bins == ARM_HMM_K:
        return (
            ARM_HMM_PHI,
            ARM_HMM_COS,
            ARM_HMM_SIN,
            ARM_HMM_LP_RST,
            ARM_HMM_LOC_HALF_CELLS,
            ARM_HMM_FAR_CELLS,
        )
    dphi = _TWO_PI / float(k_bins)
    phi = -math.pi + np.arange(k_bins, dtype=np.float64) * dphi
    cos_t = np.cos(phi)
    sin_t = np.sin(phi)
    sig_rst = ARM_HMM_RST_PRIOR_SIG_DEG * DEG_TO_RAD
    lp_rst = -0.5 * (phi / sig_rst) ** 2
    lp_rst -= float(logsumexp(lp_rst))
    loc_half = int(round((30.0 * DEG_TO_RAD) / dphi))
    far_cells = int(math.floor((45.0 * DEG_TO_RAD) / dphi))
    return phi, cos_t, sin_t, lp_rst, loc_half, far_cells

def _run_arm_hmm_batch_cpu(
    ll: np.ndarray,
    k7_b: np.ndarray,
    reset_masks: np.ndarray | None,
    fwd_kernels: np.ndarray | None,
    bwd_kernels: np.ndarray | None,
    log_p_init: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Pure NumPy/SciPy FP64 batched 1D circular FB-HMM (zero torch import)."""
    # Kotlin runArmCircularHmm1d -> batched NumPy + scipy.special.logsumexp (FP64)
    bsz, n_bins, k_bins = ll.shape
    phi, cos_t, sin_t, lp_rst, loc_half, far_cells = _build_grid_tables_for_k(k_bins)
    unif_lp = -math.log(float(k_bins))
    keep = 1.0 - ARM_HMM_UNIF_SLIP
    slip_unif = ARM_HMM_UNIF_SLIP / float(k_bins)
    k_idx = np.arange(k_bins, dtype=np.int64)
    circ_idx = (k_idx[:, None] - k_idx[None, :]) % k_bins
    loc_offsets = np.arange(-loc_half, loc_half + 1, dtype=np.int64)

    def _norm_rows(x: np.ndarray) -> np.ndarray:
        mx = np.max(x, axis=-1, keepdims=True)
        bad = ~np.isfinite(mx)
        safe_x = np.where(bad, 0.0, x)
        lse = logsumexp(safe_x, axis=-1, keepdims=True)
        return np.where(bad, unif_lp, safe_x - lse)

    def _conv7_rows(log_p: np.ndarray, k7_step_row: np.ndarray) -> np.ndarray:
        mx = np.max(log_p, axis=-1, keepdims=True)
        bad = ~np.isfinite(mx)
        mx_safe = np.where(bad, 0.0, np.maximum(mx, -1e30))
        p = np.exp(np.where(bad, 0.0, log_p) - mx_safe)
        p /= np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-300)
        p_pad = np.concatenate([p[:, k_bins - 3 : k_bins], p, p[:, 0:3]], axis=-1)
        conv = (
            k7_step_row[:, 0:1] * p_pad[:, 6 : k_bins + 6]
            + k7_step_row[:, 1:2] * p_pad[:, 5 : k_bins + 5]
            + k7_step_row[:, 2:3] * p_pad[:, 4 : k_bins + 4]
            + k7_step_row[:, 3:4] * p_pad[:, 3 : k_bins + 3]
            + k7_step_row[:, 4:5] * p_pad[:, 2 : k_bins + 2]
            + k7_step_row[:, 5:6] * p_pad[:, 1 : k_bins + 1]
            + k7_step_row[:, 6:7] * p_pad[:, 0:k_bins]
        )
        out = np.log(np.maximum(keep * conv + slip_unif, 1e-300))
        out = _norm_rows(out)
        return np.where(bad, unif_lp, out)

    def _conv_full_rows(log_p: np.ndarray, kern: np.ndarray) -> np.ndarray:
        mx = np.max(log_p, axis=-1, keepdims=True)
        bad = ~np.isfinite(mx)
        mx_safe = np.where(bad, 0.0, np.maximum(mx, -1e30))
        p = np.exp(np.where(bad, 0.0, log_p) - mx_safe)
        p /= np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-300)
        k_mat = kern[:, circ_idx]
        conv = np.einsum("bij,bj->bi", k_mat, p)
        out = np.log(np.maximum(conv, 1e-300))
        out = _norm_rows(out)
        return np.where(bad, unif_lp, out)

    log_alpha = np.empty((bsz, n_bins, k_bins), dtype=np.float64)
    if log_p_init is None:
        pred0 = np.full((bsz, k_bins), unif_lp, dtype=np.float64)
    else:
        pred0 = np.broadcast_to(np.asarray(log_p_init, dtype=np.float64), (bsz, k_bins)).copy()

    log_alpha[:, 0, :] = _norm_rows(pred0 + ll[:, 0, :])
    for m in range(1, n_bins):
        pred = _conv7_rows(log_alpha[:, m - 1, :], k7_b[:, m - 1, :])
        if reset_masks is not None and fwd_kernels is not None:
            rm = reset_masks[:, m - 1]
            if bool(np.any(rm)):
                rst_idx = np.flatnonzero(rm)
                pred_rst = _conv_full_rows(log_alpha[rst_idx, m - 1, :], fwd_kernels[rst_idx, m - 1, :])
                pred_rst = _norm_rows(pred_rst + lp_rst[None, :])
                pred[rst_idx, :] = pred_rst
        log_alpha[:, m, :] = _norm_rows(pred + ll[:, m, :])

    log_post = np.empty((bsz, n_bins, k_bins), dtype=np.float64)
    th_sm = np.empty((bsz, n_bins), dtype=np.float64)
    sig_loc = np.empty((bsz, n_bins), dtype=np.float64)
    s_loc = np.empty((bsz, n_bins), dtype=np.float64)
    m_far = np.empty((bsz, n_bins), dtype=np.float64)

    log_beta = np.zeros((bsz, k_bins), dtype=np.float64)
    for m in range(n_bins - 1, -1, -1):
        lp = log_alpha[:, m, :] + log_beta
        k_map = np.argmax(lp, axis=-1)
        max_lp = lp[np.arange(bsz), k_map]
        low_mask = max_lp <= -1e30
        if bool(np.any(low_mask)):
            k_map = np.where(low_mask, 0, k_map)
            max_lp = np.where(low_mask, -1e30, max_lp)
        p_unnorm = np.exp(lp - max_lp[:, None])
        sum_exp = np.maximum(np.sum(p_unnorm, axis=-1), 1e-300)
        lse = max_lp + np.log(sum_exp)
        log_post[:, m, :] = lp - lse[:, None]

        loc_idx = (k_map[:, None] + loc_offsets[None, :]) % k_bins
        pk = np.take_along_axis(p_unnorm, loc_idx, axis=-1) / sum_exp[:, None]
        s_l = np.sum(pk, axis=-1)
        c_l = np.sum(pk * cos_t[loc_idx], axis=-1)
        s_ls = np.sum(pk * sin_t[loc_idx], axis=-1)
        r_hyp = np.hypot(c_l, s_ls)
        th_m = np.where((s_l > 0.1) & (r_hyp > 1e-12), np.arctan2(s_ls, c_l), phi[k_map])
        r_norm = np.clip(r_hyp / np.maximum(s_l, 1e-12), 1e-12, 1.0 - 1e-12)
        sig_m = np.clip(
            np.sqrt(np.maximum(0.0, -2.0 * np.log(r_norm))) * RAD_TO_DEG,
            ARM_HMM_SIG_MIN_DEG,
            ARM_HMM_SIG_MAX_DEG,
        )

        dist_c = np.abs(k_idx[None, :] - k_map[:, None])
        dist_c = np.minimum(dist_c, k_bins - dist_c)
        far_vals = np.where(dist_c > far_cells, lp, -1e30)
        max_far = np.max(far_vals, axis=-1)
        m_far_m = (lp[np.arange(bsz), k_map] - lse) - (max_far - lse)

        th_sm[:, m] = th_m
        sig_loc[:, m] = sig_m
        s_loc[:, m] = s_l
        m_far[:, m] = m_far_m

        if m > 0:
            work = _norm_rows(log_beta + ll[:, m, :])
            beta_next = _conv7_rows(work, k7_b[:, m - 1, :])
            if reset_masks is not None and bwd_kernels is not None:
                rm = reset_masks[:, m - 1]
                if bool(np.any(rm)):
                    rst_idx = np.flatnonzero(rm)
                    work_rst = _norm_rows(log_beta[rst_idx, :] + ll[rst_idx, m, :] + lp_rst[None, :])
                    beta_next[rst_idx, :] = _conv_full_rows(work_rst, bwd_kernels[rst_idx, m - 1, :])
            log_beta = beta_next

    return {
        "log_post": log_post,
        "log_alpha": log_alpha,
        "th_sm": th_sm,
        "sig_loc": sig_loc,
        "s_loc": s_loc,
        "m_far": m_far,
    }

def run_arm_circular_hmm_1d_batch(
    log_liks: np.ndarray,
    k7_step: np.ndarray,
    reset_masks: np.ndarray | None = None,
    reset_kernels: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    log_p_init: np.ndarray | None = None,
    device: str = "cpu",
    dtype: str = "float64",
) -> dict[str, np.ndarray]:
    """Batched 1D circular ``S^1`` Forward-Backward HMM (CPU NumPy/SciPy or optional lazy CUDA Torch).

    Parameters
    ----------
    log_liks:
        Array of shape ``(B, M, K)`` (or ``(M, K)`` for a single sequence).
    k7_step:
        Normalized 7-tap Gaussian kernel of shape ``(7,)``, ``(B, 7)``, or ``(B, M - 1, 7)``.
    reset_masks:
        Optional boolean array of shape ``(B, M - 1)`` (or ``(M - 1,)``) marking reset
        boundaries between bin ``m - 1`` and bin ``m``.
    reset_kernels:
        Optional forward circular transition kernels of shape ``(B, M - 1, K)`` (or
        ``(M - 1, K)``), or a ``(fwd_kernels, bwd_kernels)`` tuple. When a single array
        is supplied, the exact adjoint ``K_bwd[..., d] = K_fwd[..., (-d) % K]`` is used
        for the backward pass.
    log_p_init:
        Optional initial log-prior of shape ``(B, K)`` or ``(K,)``. Defaults to uniform.
    device:
        ``"cpu"`` (default, pure NumPy/SciPy FP64, zero ``torch`` import) or ``"cuda"``
        (strictly lazy ``import torch`` inside this function body with ``allow_tf32 = False``).
    dtype:
        ``"float64"`` (default) or ``"float32"`` (CUDA only; CPU path always runs FP64).

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary containing ``log_post``, ``log_alpha``, ``th_sm``, ``sig_loc``,
        ``s_loc``, and ``m_far`` as NumPy arrays (squeezed on axis 0 if ``log_liks`` was 2D).
    """
    ll_in = np.asarray(log_liks, dtype=np.float64)
    squeeze_batch = ll_in.ndim == 2
    if squeeze_batch:
        ll = ll_in[None, :, :]
    elif ll_in.ndim == 3:
        ll = ll_in
    else:
        raise ValueError(f"log_liks must have shape (M, K) or (B, M, K), got {ll_in.shape}")

    bsz, n_bins, k_bins = ll.shape
    if n_bins <= 0 or k_bins < 7:
        raise ValueError(f"Invalid HMM dimensions (B={bsz}, M={n_bins}, K={k_bins})")

    k7_arr = np.asarray(k7_step, dtype=np.float64)
    n_steps = max(n_bins - 1, 1)
    if k7_arr.ndim == 1:
        k7_b = np.broadcast_to(k7_arr[None, None, :], (bsz, n_steps, 7)).copy()
    elif k7_arr.ndim == 2:
        k7_b = np.broadcast_to(k7_arr[:, None, :], (bsz, n_steps, 7)).copy()
    elif k7_arr.ndim == 3:
        k7_b = np.broadcast_to(k7_arr, (bsz, n_steps, 7)).copy()
    else:
        raise ValueError(f"k7_step must have shape (7,), (B, 7), or (B, M-1, 7), got {k7_arr.shape}")

    rm_arr: np.ndarray | None = None
    if reset_masks is not None:
        rm_raw = np.asarray(reset_masks, dtype=np.bool_)
        if rm_raw.ndim == 1:
            rm_raw = rm_raw[None, :]
        rm_arr = np.broadcast_to(rm_raw, (bsz, max(n_bins - 1, 0))).copy()

    fwd_k: np.ndarray | None = None
    bwd_k: np.ndarray | None = None
    if reset_kernels is not None:
        if isinstance(reset_kernels, tuple):
            fk_raw = np.asarray(reset_kernels[0], dtype=np.float64)
            bk_raw = np.asarray(reset_kernels[1], dtype=np.float64)
            if fk_raw.ndim == 2:
                fk_raw = fk_raw[None, :, :]
            if bk_raw.ndim == 2:
                bk_raw = bk_raw[None, :, :]
            fwd_k = np.broadcast_to(fk_raw, (bsz, max(n_bins - 1, 0), k_bins)).copy()
            bwd_k = np.broadcast_to(bk_raw, (bsz, max(n_bins - 1, 0), k_bins)).copy()
        else:
            fk_raw = np.asarray(reset_kernels, dtype=np.float64)
            if fk_raw.ndim == 2:
                fk_raw = fk_raw[None, :, :]
            fwd_k = np.broadcast_to(fk_raw, (bsz, max(n_bins - 1, 0), k_bins)).copy()
            adj_idx = (-np.arange(k_bins, dtype=np.int64)) % k_bins
            bwd_k = fwd_k[:, :, adj_idx].copy()

    dev_str = str(device).strip().lower()
    if dev_str == "cpu":
        out = _run_arm_hmm_batch_cpu(ll, k7_b, rm_arr, fwd_k, bwd_k, log_p_init)
    elif dev_str.startswith("cuda"):
        # Strictly lazy import: CPU-only workers NEVER import torch
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False

        dtype_str = str(dtype).strip().lower()
        if dtype_str in ("float64", "fp64", "double"):
            t_dtype = torch.float64
        elif dtype_str in ("float32", "fp32", "float"):
            t_dtype = torch.float32
        else:
            raise ValueError(f"Unsupported dtype '{dtype}'; expected 'float64' or 'float32'")

        t_dev = torch.device(device)
        phi_np, cos_np, sin_np, lp_rst_np, loc_half, far_cells = _build_grid_tables_for_k(k_bins)
        unif_lp = -math.log(float(k_bins))
        keep = 1.0 - ARM_HMM_UNIF_SLIP
        slip_unif = ARM_HMM_UNIF_SLIP / float(k_bins)
        min_prob = 1e-300 if t_dtype == torch.float64 else 1e-37
        min_r = 1e-12 if t_dtype == torch.float64 else 1e-6

        with torch.no_grad():
            ll_t = torch.as_tensor(ll, device=t_dev, dtype=t_dtype)
            k7_t = torch.as_tensor(k7_b, device=t_dev, dtype=t_dtype)
            phi_t = torch.as_tensor(phi_np, device=t_dev, dtype=t_dtype)
            cos_t = torch.as_tensor(cos_np, device=t_dev, dtype=t_dtype)
            sin_t = torch.as_tensor(sin_np, device=t_dev, dtype=t_dtype)
            lp_rst_t = torch.as_tensor(lp_rst_np, device=t_dev, dtype=t_dtype)

            k_idx_t = torch.arange(k_bins, device=t_dev, dtype=torch.long)
            circ_idx_t = (k_idx_t[:, None] - k_idx_t[None, :]) % k_bins
            loc_off_t = torch.arange(-loc_half, loc_half + 1, device=t_dev, dtype=torch.long)
            batch_idx_t = torch.arange(bsz, device=t_dev, dtype=torch.long)

            rm_t = torch.as_tensor(rm_arr, device=t_dev, dtype=torch.bool) if rm_arr is not None else None
            fk_t = torch.as_tensor(fwd_k, device=t_dev, dtype=t_dtype) if fwd_k is not None else None
            bk_t = torch.as_tensor(bwd_k, device=t_dev, dtype=t_dtype) if bwd_k is not None else None

            def _norm_t(x: Any) -> Any:
                mx = x.max(dim=-1, keepdim=True).values
                bad = ~torch.isfinite(mx)
                safe_x = torch.where(bad, torch.zeros_like(x), x)
                lse = torch.logsumexp(safe_x, dim=-1, keepdim=True)
                return torch.where(bad, torch.full_like(x, unif_lp), safe_x - lse)

            def _conv7_t(log_p: Any, k7_row: Any) -> Any:
                mx = log_p.max(dim=-1, keepdim=True).values
                bad = ~torch.isfinite(mx)
                mx_safe = torch.where(bad, torch.zeros_like(mx), torch.clamp(mx, min=-1e30))
                p = torch.exp(torch.where(bad, torch.zeros_like(log_p), log_p) - mx_safe)
                p = p / torch.clamp(p.sum(dim=-1, keepdim=True), min=min_prob)
                p_pad = torch.cat([p[:, k_bins - 3 : k_bins], p, p[:, 0:3]], dim=-1)
                conv = (
                    k7_row[:, 0:1] * p_pad[:, 6 : k_bins + 6]
                    + k7_row[:, 1:2] * p_pad[:, 5 : k_bins + 5]
                    + k7_row[:, 2:3] * p_pad[:, 4 : k_bins + 4]
                    + k7_row[:, 3:4] * p_pad[:, 3 : k_bins + 3]
                    + k7_row[:, 4:5] * p_pad[:, 2 : k_bins + 2]
                    + k7_row[:, 5:6] * p_pad[:, 1 : k_bins + 1]
                    + k7_row[:, 6:7] * p_pad[:, 0:k_bins]
                )
                out_t = torch.log(torch.clamp(keep * conv + slip_unif, min=min_prob))
                out_t = _norm_t(out_t)
                return torch.where(bad, torch.full_like(out_t, unif_lp), out_t)

            def _conv_full_t(log_p: Any, kern: Any) -> Any:
                mx = log_p.max(dim=-1, keepdim=True).values
                bad = ~torch.isfinite(mx)
                mx_safe = torch.where(bad, torch.zeros_like(mx), torch.clamp(mx, min=-1e30))
                p = torch.exp(torch.where(bad, torch.zeros_like(log_p), log_p) - mx_safe)
                p = p / torch.clamp(p.sum(dim=-1, keepdim=True), min=min_prob)
                k_mat = kern[:, circ_idx_t]
                conv = torch.bmm(k_mat, p.unsqueeze(-1)).squeeze(-1)
                out_t = torch.log(torch.clamp(conv, min=min_prob))
                out_t = _norm_t(out_t)
                return torch.where(bad, torch.full_like(out_t, unif_lp), out_t)

            log_alpha_t = torch.empty((bsz, n_bins, k_bins), device=t_dev, dtype=t_dtype)
            if log_p_init is None:
                pred0_t = torch.full((bsz, k_bins), unif_lp, device=t_dev, dtype=t_dtype)
            else:
                init_np = np.broadcast_to(np.asarray(log_p_init, dtype=np.float64), (bsz, k_bins)).copy()
                pred0_t = torch.as_tensor(init_np, device=t_dev, dtype=t_dtype)

            log_alpha_t[:, 0, :] = _norm_t(pred0_t + ll_t[:, 0, :])
            for m in range(1, n_bins):
                pred_t = _conv7_t(log_alpha_t[:, m - 1, :], k7_t[:, m - 1, :])
                if rm_t is not None and fk_t is not None:
                    rm_m = rm_t[:, m - 1]
                    if bool(rm_m.any().item()):
                        rst_idx = torch.nonzero(rm_m, as_tuple=False).squeeze(-1)
                        pred_rst = _conv_full_t(log_alpha_t[rst_idx, m - 1, :], fk_t[rst_idx, m - 1, :])
                        pred_rst = _norm_t(pred_rst + lp_rst_t.unsqueeze(0))
                        pred_t[rst_idx, :] = pred_rst
                log_alpha_t[:, m, :] = _norm_t(pred_t + ll_t[:, m, :])

            log_post_t = torch.empty((bsz, n_bins, k_bins), device=t_dev, dtype=t_dtype)
            th_sm_t = torch.empty((bsz, n_bins), device=t_dev, dtype=t_dtype)
            sig_loc_t = torch.empty((bsz, n_bins), device=t_dev, dtype=t_dtype)
            s_loc_t = torch.empty((bsz, n_bins), device=t_dev, dtype=t_dtype)
            m_far_t = torch.empty((bsz, n_bins), device=t_dev, dtype=t_dtype)

            log_beta_t = torch.zeros((bsz, k_bins), device=t_dev, dtype=t_dtype)
            for m in range(n_bins - 1, -1, -1):
                lp_t = log_alpha_t[:, m, :] + log_beta_t
                max_lp_t, k_map_t = lp_t.max(dim=-1)
                low_m = max_lp_t <= -1e30
                k_map_t = torch.where(low_m, torch.zeros_like(k_map_t), k_map_t)
                max_lp_t = torch.where(low_m, torch.full_like(max_lp_t, -1e30), max_lp_t)
                p_unnorm_t = torch.exp(lp_t - max_lp_t.unsqueeze(-1))
                sum_exp_t = torch.clamp(p_unnorm_t.sum(dim=-1), min=min_prob)
                lse_t = max_lp_t + torch.log(sum_exp_t)
                log_post_t[:, m, :] = lp_t - lse_t.unsqueeze(-1)

                loc_idx_t = (k_map_t.unsqueeze(-1) + loc_off_t.unsqueeze(0)) % k_bins
                pk_t = torch.gather(p_unnorm_t, -1, loc_idx_t) / sum_exp_t.unsqueeze(-1)
                s_l_t = pk_t.sum(dim=-1)
                c_l_t = (pk_t * cos_t[loc_idx_t]).sum(dim=-1)
                s_ls_t = (pk_t * sin_t[loc_idx_t]).sum(dim=-1)
                r_hyp_t = torch.hypot(c_l_t, s_ls_t)
                th_m_t = torch.where(
                    (s_l_t > 0.1) & (r_hyp_t > 1e-12),
                    torch.atan2(s_ls_t, c_l_t),
                    phi_t[k_map_t],
                )
                r_norm_t = torch.clamp(r_hyp_t / torch.clamp(s_l_t, min=1e-12), min=min_r, max=1.0 - min_r)
                sig_m_t = torch.clamp(
                    torch.sqrt(torch.clamp(-2.0 * torch.log(r_norm_t), min=0.0)) * RAD_TO_DEG,
                    min=ARM_HMM_SIG_MIN_DEG,
                    max=ARM_HMM_SIG_MAX_DEG,
                )

                dist_c_t = torch.abs(k_idx_t.unsqueeze(0) - k_map_t.unsqueeze(-1))
                dist_c_t = torch.minimum(dist_c_t, k_bins - dist_c_t)
                far_vals_t = torch.where(dist_c_t > far_cells, lp_t, torch.full_like(lp_t, -1e30))
                max_far_t = far_vals_t.max(dim=-1).values
                m_far_m_t = (lp_t[batch_idx_t, k_map_t] - lse_t) - (max_far_t - lse_t)

                th_sm_t[:, m] = th_m_t
                sig_loc_t[:, m] = sig_m_t
                s_loc_t[:, m] = s_l_t
                m_far_t[:, m] = m_far_m_t

                if m > 0:
                    work_t = _norm_t(log_beta_t + ll_t[:, m, :])
                    beta_next_t = _conv7_t(work_t, k7_t[:, m - 1, :])
                    if rm_t is not None and bk_t is not None:
                        rm_m = rm_t[:, m - 1]
                        if bool(rm_m.any().item()):
                            rst_idx = torch.nonzero(rm_m, as_tuple=False).squeeze(-1)
                            work_rst = _norm_t(log_beta_t[rst_idx, :] + ll_t[rst_idx, m, :] + lp_rst_t.unsqueeze(0))
                            beta_next_t[rst_idx, :] = _conv_full_t(work_rst, bk_t[rst_idx, m - 1, :])
                    log_beta_t = beta_next_t

            out = {
                "log_post": log_post_t.detach().cpu().numpy(),
                "log_alpha": log_alpha_t.detach().cpu().numpy(),
                "th_sm": th_sm_t.detach().cpu().numpy(),
                "sig_loc": sig_loc_t.detach().cpu().numpy(),
                "s_loc": s_loc_t.detach().cpu().numpy(),
                "m_far": m_far_t.detach().cpu().numpy(),
            }
    else:
        raise ValueError(f"Unsupported device '{device}'; expected 'cpu' or 'cuda'")

    if squeeze_batch:
        return {k: v[0] for k, v in out.items()}
    return out

# ===========================================================================
# Section from s5_mounting_pass.py
# ===========================================================================


INV_I16: float = 1.0 / 32767.0

SQRT_4P5: float = math.sqrt(4.5)

COS_20_DEG: float = math.cos(20.0 * DEG_TO_RAD)

COS_25_DEG: float = math.cos(25.0 * DEG_TO_RAD)

COS_82_DEG: float = math.cos(82.0 * DEG_TO_RAD)

SFLAG_STRICT_UP: int = 1 << 7

MNT_HY_OFF: int = 45_000

MNT_SPD_OFF: int = 60_000

MNT_WDIR_OFF: int = 75_000

MNT_HRAT_OFF: int = 15_000

MNT_BOUTC_OFF: int = 30_000

MNT_BOUTZ0_OFF: int = 45_000

MNT_BOUTZ1_OFF: int = 60_000

MNT_DISTUP_OFF: int = 75_000

class _MountingPassMixin:
    """Mixin implementing the BackgroundReferenceEstimator Mounting Pass (L6221-7419)."""

    def runMountingPassForLatestEpoch(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        startSeq: int,
        tNextStartSess: float,
        mountClearedInWin: bool,
        useWarmStart: bool,
        mode6T: bool,
        standHmdY: float,
        epoch: int,
        paced: bool,
        outMBgDeg: np.ndarray,
        outMountFisher: np.ndarray,
    ) -> int:
        outMBgDeg.fill(0.0)
        outMountFisher.fill(0.0)
        a.vec9E.fill(0.0)
        a.vec9F.fill(0.0)
        a.vec9G.fill(0.0)
        if (not self.runMountingPass) or epSegStart >= nSegs:
            return 0
        epOff = int(a.segStartIdx[epSegStart])
        epEnd = int(a.segEndIdx[nSegs - 1])
        ns = epEnd - epOff
        if ns < 25:
            return 0
        epSeq0 = startSeq + epOff
        dtMed = float(a.segDtMed[epSegStart])
        t0Abs = float(a.ringTSec[self.ringIdx(epSeq0)])
        ep_idxs = (epSeq0 + np.arange(ns, dtype=np.int64)) & RING_MASK
        t_ep = a.ringTSec[ep_idxs]
        t_rel = t_ep - t0Abs
        ring_hpos_2d = a.ringHmdPos.reshape((-1, 3))
        ring_acc_2d = a.ringImuAcc.reshape((-1, 27))
        ring_q3_2d = a.ringImuQ3.reshape((-1, 27))
        ring_hq3_2d = a.ringHmdQ3.reshape((-1, 3))

        # 1. Zero-phase 3.0 Hz HMD position -> trkBufA[0 .. ns*3)
        tau3 = 1.0 / (2.0 * math.pi * 3.0)
        for axis in range(3):
            if self.checkAbort(paced, epoch, startSeq):
                return -1
            a.filtFwd[:ns] = ring_hpos_2d[ep_idxs, axis].astype(np.float64)
            if not self.zpFiltFilt1ChPaced(
                a, epSeq0, ns, dtMed, tau3, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq
            ):
                return -1
            a.trkBufA[axis : ns * 3 : 3] = a.filtFwd[:ns].astype(np.float32)

        # 2. Zero-phase CHEST 4.2 Hz accel XZ envelope (0.35 s fwd-bwd EMA) -> trkBufB[0 .. ns),
        #    followed by chest Y |accel| kept in a.filtFwd[0 .. ns) (never overwritten during mounting!)
        th2_ep = np.zeros(ns, dtype=np.float64)
        for s in range(epSegStart, nSegs):
            s0 = int(a.segStartIdx[s])
            s1 = int(a.segEndIdx[s])
            lo = max(epOff, s0)
            hi = min(epEnd, s1)
            if hi > lo:
                t_seg0 = float(a.ringTSec[self.ringIdx(startSeq + s0)])
                t_loc = t_ep[lo - epOff : hi - epOff] - t_seg0
                th2_ep[lo - epOff : hi - epOff] = _interp_grid_yaw_vec(
                    a, int(a.segGridOff[s]), int(a.segGridLen[s]), t_loc, 2
                )
        c2_ep = np.cos(th2_ep)
        s2_ep = np.sin(th2_ep)
        ch_ax = ring_acc_2d[ep_idxs, 6].astype(np.float64)
        ch_az = ring_acc_2d[ep_idxs, 8].astype(np.float64)

        a.trkBufB[0:ns] = 0.0
        for axisIdx in range(2):
            if self.checkAbortNow(paced, epoch, startSeq):
                return -1
            a.filtFwd[:ns] = (c2_ep * ch_ax + s2_ep * ch_az) if axisIdx == 0 else (-s2_ep * ch_ax + c2_ep * ch_az)
            if not self.zpSvf41ChPaced(
                a, epSeq0, ns, dtMed, SVF4_FC_HZ, GAP_RESET_S, epoch, paced, startSeq
            ):
                return -1
            v_sq = a.filtFwd[:ns] * a.filtFwd[:ns]
            a.trkBufB[:ns] = (a.trkBufB[:ns].astype(np.float64) + v_sq).astype(np.float32)
        a.filtFwd[:ns] = np.sqrt(np.maximum(0.0, a.trkBufB[:ns].astype(np.float64)))
        self.emaSmoothFwdBwdInPlace(a, epSeq0, ns, 0.35)
        if self.checkAbortNow(paced, epoch, startSeq):
            return -1
        a.trkBufB[:ns] = a.filtFwd[:ns].astype(np.float32)
        # Now filter chest Y accel LAST so |a_ch_y| remains intact in a.filtFwd[0 .. ns)
        a.filtFwd[:ns] = ring_acc_2d[ep_idxs, 7].astype(np.float64)
        if not self.zpSvf41ChPaced(
            a, epSeq0, ns, dtMed, SVF4_FC_HZ, GAP_RESET_S, epoch, paced, startSeq
        ):
            return -1
        a.filtFwd[:ns] = np.abs(a.filtFwd[:ns])

        # 3. HMD yaw (zenith -r[5]>0 branch), centered +-0.20 s speed/wdir/vy, h_ratio, strict_up & dist_up_s
        if self.checkAbortNow(paced, epoch, startSeq):
            return -1
        hq3 = ring_hq3_2d[ep_idxs].astype(np.float64)
        hx, hy, hz = hq3[:, 0], hq3[:, 1], hq3[:, 2]
        hw = np.sqrt(np.maximum(0.0, 1.0 - hx * hx - hy * hy - hz * hz))
        r1 = 2.0 * (hx * hy - hz * hw)
        r2 = 2.0 * (hx * hz + hy * hw)
        r5 = 2.0 * (hy * hz - hx * hw)
        r7 = 2.0 * (hy * hz + hx * hw)
        r8 = 1.0 - 2.0 * (hx * hx + hy * hy)
        fx = -r2
        fz = -r8
        hn = np.hypot(fx, fz)
        yf = np.arctan2(-fx, -fz)
        yb = np.where((-r5) > 0.0, np.arctan2(r1, r7), np.arctan2(-r1, -r7))
        hyaw = np.where(hn >= 0.25, yf, yb)
        hyaw = ((hyaw + math.pi) % (2.0 * math.pi)) - math.pi
        a.trkBufA[MNT_HY_OFF : MNT_HY_OFF + ns] = hyaw.astype(np.float32)

        reqAllMountMask = 0x7D if mode6T else 0x7F
        badPostureMask = SFLAG_BAD_GLOBAL | SFLAG_SIT | SFLAG_KNEEL | SFLAG_LIE
        fl_arr = a.segFlags[epOff : epOff + ns].astype(np.int32) & 0xFF
        rfl_arr = a.ringFlags[ep_idxs].astype(np.int32)
        hmd_ok = (
            ((fl_arr & badPostureMask) == 0)
            & ((rfl_arr & RFLAG_NAT_OK) != 0)
            & ((rfl_arr & RFLAG_PAUSE) == 0)
            & ((rfl_arr & reqAllMountMask) == reqAllMountMask)
        )
        active_k = (0, 2, 3, 4, 5, 6) if mode6T else (0, 1, 2, 3, 4, 5, 6)
        up_y7 = a.segUpY7[epOff * MOUNT_SLOTS : (epOff + ns) * MOUNT_SLOTS].reshape((ns, MOUNT_SLOTS))
        min_ry = up_y7[:, active_k].astype(np.float64).min(axis=1) * INV_I16

        max_om_deg = np.zeros(ns, dtype=np.float64)
        if ns > 1:
            dt_step = t_ep[1:] - t_ep[:-1]
            dt_ok = (dt_step > 1e-4) & (dt_step <= 0.12)
            q_act = ring_q3_2d[ep_idxs].reshape((ns, 9, 3))[:, active_k, :].astype(np.float64)
            qa = q_act[:-1]
            qb = q_act[1:]
            ax, ay, az = qa[:, :, 0], qa[:, :, 1], qa[:, :, 2]
            bx, by, bz = qb[:, :, 0], qb[:, :, 1], qb[:, :, 2]
            aw = np.sqrt(np.maximum(0.0, 1.0 - ax * ax - ay * ay - az * az))
            bw = np.sqrt(np.maximum(0.0, 1.0 - bx * bx - by * by - bz * bz))
            rw = np.abs(aw * bw + ax * bx + ay * by + az * bz)
            rx = aw * bx - ax * bw - ay * bz + az * by
            ry = aw * by + ax * bz - ay * bw - az * bx
            rz = aw * bz - ax * by + ay * bx - az * bw
            ang_deg = 2.0 * np.arctan2(np.sqrt(rx * rx + ry * ry + rz * rz), rw) * RAD_TO_DEG
            safe_dt = np.where(dt_ok, dt_step, 1.0)
            om_all = np.where(dt_ok[:, None], ang_deg / safe_dt[:, None], 0.0)
            max_om_deg[1:] = om_all.max(axis=1)

        p_f = a.trkBufA[: ns * 3].reshape((ns, 3)).astype(np.float64)
        px_arr = p_f[:, 0]
        py_arr = p_f[:, 1]
        pz_arr = p_f[:, 2]
        hmd_pos_nz = (px_arr * px_arr + py_arr * py_arr + pz_arr * pz_arr) > 1e-6
        strict_up = hmd_ok & hmd_pos_nz & (min_ry > 0.86) & (max_om_deg < 60.0) & (py_arr > 0.80)
        nStandY = int(np.count_nonzero(strict_up))
        sumStandY = float(py_arr[strict_up].sum()) if nStandY > 0 else 0.0
        nv_arr = np.where(strict_up, fl_arr | SFLAG_STRICT_UP, fl_arr & (~SFLAG_STRICT_UP & 0xFF))
        a.segFlags[epOff : epOff + ns] = nv_arr.astype(a.segFlags.dtype)

        yStandRef = (sumStandY / nStandY) if nStandY >= 15 else max(0.85, float(standHmdY))
        bh = float(self.expectedBodyHeightM)
        bodyH = 1.00 if bh < 1.00 else (2.20 if bh > 2.20 else bh)
        a.trkBufB[MNT_HRAT_OFF : MNT_HRAT_OFF + ns] = (1.0 - (yStandRef - py_arr) / bodyH).astype(np.float32)

        # Nearest upright distance (forward + backward) -> trkBufB[MNT_DISTUP_OFF..]
        idx_ns = np.arange(ns, dtype=np.int64)
        up_fwd = np.maximum.accumulate(np.where(strict_up, idx_ns, -1))
        last_up_t = np.where(up_fwd >= 0, t_rel[np.maximum(up_fwd, 0)], -1e9)
        up_bwd = np.minimum.accumulate(np.where(strict_up, idx_ns, ns)[::-1])[::-1]
        next_up_t = np.where(up_bwd < ns, t_rel[np.minimum(up_bwd, ns - 1)], 1e9)
        dist_up = np.minimum(t_rel - last_up_t, next_up_t - t_rel)
        a.trkBufB[MNT_DISTUP_OFF : MNT_DISTUP_OFF + ns] = dist_up.astype(np.float32)

        # Centered +-0.20 s HMD velocity (spd, wdir, vy)
        hLag = max(1, int(math.floor(0.20 / max(dtMed, 1e-3) + 0.5)))
        i0_arr = np.maximum(0, idx_ns - hLag)
        i1_arr = np.minimum(ns - 1, idx_ns + hLag)
        dtv_arr = t_ep[i1_arr] - t_ep[i0_arr]
        dtv_ok = dtv_arr >= 0.15
        inv_dtv = np.where(dtv_ok, 1.0 / np.where(dtv_ok, dtv_arr, 1.0), 0.0)
        vx_arr = (px_arr[i1_arr] - px_arr[i0_arr]) * inv_dtv
        vy_arr = (py_arr[i1_arr] - py_arr[i0_arr]) * inv_dtv
        vz_arr = (pz_arr[i1_arr] - pz_arr[i0_arr]) * inv_dtv
        a.trkBufA[MNT_SPD_OFF : MNT_SPD_OFF + ns] = np.where(dtv_ok, np.hypot(vx_arr, vz_arr), 0.0).astype(np.float32)
        a.trkBufA[MNT_WDIR_OFF : MNT_WDIR_OFF + ns] = np.where(dtv_ok, np.arctan2(-vx_arr, -vz_arr), 0.0).astype(np.float32)
        a.hmdAhf[:ns] = np.where(dtv_ok, vy_arr, 0.0).astype(np.float32)

        # Compute Cue C and Cue B contiguous walk bout durations into trkBufB
        self.computeMountWalkBouts(a, epOff, epSeq0, ns, hLag)
        if self.checkAbortNow(paced, epoch, startSeq):
            return -1

        # Evaluate Cue A + Cue C (slots 0..2) and Cue B (slots 3..6) every 0.20 s -> pool via Cauchy IRLS + Fisher
        sigWRad = 3.5 * DEG_TO_RAD
        fScale = (1.0 / 0.20) / (sigWRad * sigWRad)
        durS = float(t_ep[ns - 1]) - t0Abs
        nTicks = min(1501, int(durS / 0.20) + 1)
        useMp = useWarmStart and (not mountClearedInWin)
        lim30Rad = 30.0 * DEG_TO_RAD

        # Precompute binary-search tick bounds once across all slots
        tc_ticks = np.arange(nTicks, dtype=np.float64) * 0.20
        hi_clamp = max(0, ns - 1)
        cIdx_ticks = np.clip(np.searchsorted(t_rel, tc_ticks, side="left"), 0, hi_clamp)
        a0_ticks = np.clip(np.searchsorted(t_rel, tc_ticks - 1.25, side="left"), 0, hi_clamp)
        a1_ticks = np.searchsorted(t_rel, tc_ticks + 1.25, side="right")
        b0_ticks = np.clip(np.searchsorted(t_rel, tc_ticks - 1.50, side="left"), 0, hi_clamp)
        b1_ticks = np.searchsorted(t_rel, tc_ticks + 1.50, side="right")
        exit_ticks = (a.segFlags[epOff + cIdx_ticks].astype(np.int32) & SFLAG_EXIT_SLICE) != 0

        # Clear exiting accumulators (read by Step 13 atomic arenaLock commit!)
        exC = a.vec9E
        exS = a.vec9F
        exF = a.vec9G
        exC.fill(0.0)
        exS.fill(0.0)
        exF.fill(0.0)

        # Torso slots 0..2: Cue A (full-torso bends) + Cue C (walk torso), pooled SEPARATELY (okA / okC)
        nBMin = max(14, int(math.floor(0.70 / max(dtMed, 1e-3) + 0.5)))
        cueCBase = 4600  # disjoint slice inside gridObs (18,910 doubles)
        boutC_ticks = a.trkBufB[MNT_BOUTC_OFF + cIdx_ticks]
        for k in range(3):
            if mode6T and k == 1:
                continue
            if self.checkAbortNow(paced, epoch, startSeq):
                return -1
            nObsA = 0
            nObsC = 0
            nExitA = 0
            nExitC = 0
            thCos = COS_20_DEG if k == 2 else COS_25_DEG
            limAz = 22.0 if k == 1 else 12.0
            for ti in range(nTicks):
                if self.checkAbortActiveNow():
                    return -1
                tc = float(tc_ticks[ti])
                cIdx = int(cIdx_ticks[ti])
                isExit = bool(exit_ticks[ti])
                # Cue A centered 2.5 s bend window (center-tick gated: a_valid[c_idx, k])
                a0 = int(a0_ticks[ti])
                a1 = int(a1_ticks[ti])
                if (a1 - a0) >= 4 and self.evalCueATorsoWindow(
                    a,
                    epSegStart,
                    nSegs,
                    epOff,
                    epSeq0,
                    ns,
                    startSeq,
                    hLag,
                    k,
                    mode6T,
                    thCos,
                    limAz,
                    cIdx,
                    a0,
                    a1,
                    a.vec9A,
                ):
                    if nObsA < 1500:
                        a.gridObs[nObsA * 3 + 0] = tc
                        a.gridObs[nObsA * 3 + 1] = float(a.vec9A[0])  # m_a rad
                        a.gridObs[nObsA * 3 + 2] = float(a.vec9A[1])  # sig_a rad
                        nObsA += 1
                        if isExit:
                            nExitA += 1
                # Cue C centered 3.0 s walk torso window (center-tick gated on walk step + sharp obs on 3, 4, k)
                if (
                    float(boutC_ticks[ti]) >= 0.80
                    and self.isMountWalkStep(a, epOff, epSeq0, ns, hLag, cIdx, 0, 3)
                    and self.isGridObsAndSharp(a, epSegStart, nSegs, epOff + cIdx, startSeq, 3)
                    and self.isGridObsAndSharp(a, epSegStart, nSegs, epOff + cIdx, startSeq, 4)
                    and self.isGridObsAndSharp(a, epSegStart, nSegs, epOff + cIdx, startSeq, k)
                ):
                    b0 = int(b0_ticks[ti])
                    b1 = int(b1_ticks[ti])
                    if (b1 - b0) >= nBMin and self.evalCueCWalkTorsoWindow(
                        a,
                        epSegStart,
                        nSegs,
                        epOff,
                        epSeq0,
                        ns,
                        startSeq,
                        hLag,
                        k,
                        mode6T,
                        nBMin,
                        b0,
                        b1,
                        a.vec9A,
                    ):
                        if nObsC < 1500:
                            a.gridObs[cueCBase + nObsC * 3 + 0] = tc
                            a.gridObs[cueCBase + nObsC * 3 + 1] = float(a.vec9A[0])
                            a.gridObs[cueCBase + nObsC * 3 + 2] = 4.5 * DEG_TO_RAD
                            nObsC += 1
                            if isExit:
                                nExitC += 1
            okA = nObsA >= 3 and (nObsA * 0.20 >= 0.60)
            okC = nObsC >= 10 and (nObsC * 0.20 >= 2.00)
            if okA or okC:
                if okA and okC:
                    nCopy = nObsC * 3
                    a.gridObs[nObsA * 3 : nObsA * 3 + nCopy] = a.gridObs[
                        cueCBase : cueCBase + nCopy
                    ].copy()
                    poolBase = 0
                    nUse = nObsA + nObsC
                    nExUse = nExitA + nExitC
                elif okA:
                    poolBase = 0
                    nUse = nObsA
                    nExUse = nExitA
                else:
                    poolBase = cueCBase
                    nUse = nObsC
                    nExUse = nExitC
                muRad = self.cauchyPoolMountRad(a, poolBase, nUse)
                if self.checkAbortNow(paced, epoch, startSeq):
                    return -1
                mClampedRad = (
                    -lim30Rad
                    if muRad < -lim30Rad
                    else (lim30Rad if muRad > lim30Rad else muRad)
                )
                fWin = (nUse * 0.20) * fScale
                self.fuseMountWithPrior(
                    a,
                    k,
                    mClampedRad,
                    fWin,
                    nExUse * 0.20 * fScale,
                    useMp,
                    outMBgDeg,
                    outMountFisher,
                    exC,
                    exS,
                    exF,
                )
            elif useMp and float(a.snapMountPriorF[k]) > 1e-6:
                outMountFisher[k] = float(a.snapMountPriorF[k])
                outMBgDeg[k] = (
                    math.atan2(float(a.snapMountPriorS[k]), float(a.snapMountPriorC[k]))
                    * RAD_TO_DEG
                )

        # Leg zones (3,5) and (4,6): Cue B indoor forward walk + knee-roll & calm-stance knee-yaw guards
        for zIdx in range(2):
            if self.checkAbortNow(paced, epoch, startSeq):
                return -1
            thK = 3 if zIdx == 0 else 4
            shK = 5 if zIdx == 0 else 6
            boutOff = MNT_BOUTZ0_OFF if zIdx == 0 else MNT_BOUTZ1_OFF
            boutZ_ticks = a.trkBufB[boutOff + cIdx_ticks]
            nTh = 0
            nSh = 0
            nExTh = 0
            nExSh = 0
            shBase = 4600  # disjoint slot inside gridObs (18,910 doubles)
            for ti in range(nTicks):
                if self.checkAbortActiveNow():
                    return -1
                if float(boutZ_ticks[ti]) < 0.80:
                    continue
                b0 = int(b0_ticks[ti])
                b1 = int(b1_ticks[ti])
                if (b1 - b0) < nBMin:
                    continue
                tc = float(tc_ticks[ti])
                cIdx = int(cIdx_ticks[ti])
                isExit = bool(exit_ticks[ti])
                maskOk = self.evalCueBLegZoneWindow(
                    a,
                    epSegStart,
                    nSegs,
                    epOff,
                    epSeq0,
                    ns,
                    startSeq,
                    hLag,
                    thK,
                    shK,
                    nBMin,
                    cIdx,
                    b0,
                    b1,
                    a.vec9A,
                )
                if maskOk < 0:
                    return -1
                if (maskOk & 1) != 0 and nTh < 1500:
                    a.gridObs[nTh * 3 + 0] = tc
                    a.gridObs[nTh * 3 + 1] = float(a.vec9A[0])
                    a.gridObs[nTh * 3 + 2] = float(a.vec9A[1])
                    nTh += 1
                    if isExit:
                        nExTh += 1
                if (maskOk & 2) != 0 and nSh < 1500:
                    a.gridObs[shBase + nSh * 3 + 0] = tc
                    a.gridObs[shBase + nSh * 3 + 1] = float(a.vec9A[2])
                    a.gridObs[shBase + nSh * 3 + 2] = float(a.vec9A[3])
                    nSh += 1
                    if isExit:
                        nExSh += 1
            # Thigh validation: deadband 5.5 deg + flexed-knee valgus/varus roll guard
            if nTh >= 10 and (nTh * 0.20 >= 2.00):
                muThRaw = self.rampDeadbandRad(self.cauchyPoolMountRad(a, 0, nTh), 5.5, 4.0)
                muTh = (
                    -lim30Rad
                    if muThRaw < -lim30Rad
                    else (lim30Rad if muThRaw > lim30Rad else muThRaw)
                )
                if self.checkAbortNow(paced, epoch, startSeq):
                    return -1
                thRollOk = (abs(muTh * RAD_TO_DEG) <= 5.5) or self.validateThighKneeRoll(
                    a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, thK, shK, muTh
                )
                if self.checkAbortNow(paced, epoch, startSeq):
                    return -1
                if thRollOk:
                    self.fuseMountWithPrior(
                        a,
                        thK,
                        muTh,
                        (nTh * 0.20) * fScale,
                        (nExTh * 0.20) * fScale,
                        useMp,
                        outMBgDeg,
                        outMountFisher,
                        exC,
                        exS,
                        exF,
                    )
                elif useMp and float(a.snapMountPriorF[thK]) > 1e-6:
                    outMountFisher[thK] = float(a.snapMountPriorF[thK])
                    outMBgDeg[thK] = (
                        math.atan2(
                            float(a.snapMountPriorS[thK]), float(a.snapMountPriorC[thK])
                        )
                        * RAD_TO_DEG
                    )
            elif useMp and float(a.snapMountPriorF[thK]) > 1e-6:
                outMountFisher[thK] = float(a.snapMountPriorF[thK])
                outMBgDeg[thK] = (
                    math.atan2(
                        float(a.snapMountPriorS[thK]), float(a.snapMountPriorC[thK])
                    )
                    * RAD_TO_DEG
                )
            # Shin validation: deadband 10.0 deg + calm-stance vs walk knee-yaw guard (<= 6.5 deg)
            if nSh >= 10 and (nSh * 0.20 >= 2.00):
                muShRaw = self.rampDeadbandRad(
                    self.cauchyPoolMountRad(a, shBase, nSh), 10.0, 4.0
                )
                muSh = (
                    -lim30Rad
                    if muShRaw < -lim30Rad
                    else (lim30Rad if muShRaw > lim30Rad else muShRaw)
                )
                if self.checkAbortNow(paced, epoch, startSeq):
                    return -1
                shCalmOk = (
                    abs(muSh * RAD_TO_DEG) <= 5.0
                ) or self.validateShinCalmVsWalkYaw(
                    a,
                    epSegStart,
                    nSegs,
                    epOff,
                    epSeq0,
                    ns,
                    startSeq,
                    thK,
                    shK,
                    mode6T,
                    shBase,
                    nSh,
                    t0Abs,
                )
                if self.checkAbortNow(paced, epoch, startSeq):
                    return -1
                if shCalmOk:
                    self.fuseMountWithPrior(
                        a,
                        shK,
                        muSh,
                        (nSh * 0.20) * fScale,
                        (nExSh * 0.20) * fScale,
                        useMp,
                        outMBgDeg,
                        outMountFisher,
                        exC,
                        exS,
                        exF,
                    )
                elif useMp and float(a.snapMountPriorF[shK]) > 1e-6:
                    outMountFisher[shK] = float(a.snapMountPriorF[shK])
                    outMBgDeg[shK] = (
                        math.atan2(
                            float(a.snapMountPriorS[shK]), float(a.snapMountPriorC[shK])
                        )
                        * RAD_TO_DEG
                    )
            elif useMp and float(a.snapMountPriorF[shK]) > 1e-6:
                outMountFisher[shK] = float(a.snapMountPriorF[shK])
                outMBgDeg[shK] = (
                    math.atan2(
                        float(a.snapMountPriorS[shK]), float(a.snapMountPriorC[shK])
                    )
                    * RAD_TO_DEG
                )

        # Persistent mountPriorC/S/F update is deferred to Step 13 atomic arenaLock commit!
        return 1

    def fuseMountWithPrior(
        self,
        a: Any,
        k: int,
        mRad: float,
        fWin: float,
        fEx: float,
        useMp: bool,
        outDeg: np.ndarray,
        outF: np.ndarray,
        exC: np.ndarray,
        exS: np.ndarray,
        exF: np.ndarray,
    ) -> None:
        cPr = float(a.snapMountPriorC[k]) if useMp else 0.0
        sPr = float(a.snapMountPriorS[k]) if useMp else 0.0
        fPr = float(a.snapMountPriorF[k]) if useMp else 0.0
        fTot = fPr + fWin
        outF[k] = fTot
        outDeg[k] = (
            math.atan2(sPr + fWin * math.sin(mRad), cPr + fWin * math.cos(mRad)) * RAD_TO_DEG
            if fTot > 1e-6
            else 0.0
        )
        if fEx > 1e-6:
            exF[k] = fEx
            exC[k] = fEx * math.cos(mRad)
            exS[k] = fEx * math.sin(mRad)

    def computeMountWalkBouts(
        self, a: Any, epOff: int, epSeq0: int, ns: int, hLag: int
    ) -> None:
        if ns <= 0:
            return
        ep_idxs = (epSeq0 + np.arange(ns, dtype=np.int64)) & RING_MASK
        t_ep = a.ringTSec[ep_idxs]
        fl_arr = a.segFlags[epOff : epOff + ns].astype(np.int32) & 0xFF
        rfl_arr = a.ringFlags[ep_idxs].astype(np.int32)
        base_ok = (
            ((fl_arr & (SFLAG_BAD_GLOBAL | SFLAG_SIT | SFLAG_KNEEL | SFLAG_LIE)) == 0)
            & ((rfl_arr & RFLAG_NAT_OK) != 0)
            & ((rfl_arr & RFLAG_PAUSE) == 0)
        )
        idx_ns = np.arange(ns, dtype=np.int64)
        i0_arr = np.maximum(0, idx_ns - hLag)
        i1_arr = np.minimum(ns - 1, idx_ns + hLag)
        dt_c = t_ep[i1_arr] - t_ep[i0_arr]
        dt_ok = dt_c >= 0.15
        safe_dt = np.where(dt_ok, dt_c, 1.0)

        hy = a.trkBufA[MNT_HY_OFF : MNT_HY_OFF + ns].astype(np.float64)
        d_hy = ((hy[i1_arr] - hy[i0_arr] + math.pi) % (2.0 * math.pi)) - math.pi
        hmd_turn = np.where(dt_ok, np.abs(d_hy * RAD_TO_DEG / safe_dt), 999.0)

        # Hip vertical yaw from ringImuQ3 slot 0
        q0 = a.ringImuQ3.reshape((-1, 27))[ep_idxs, 0:3].astype(np.float64)
        qx, qy, qz = q0[:, 0], q0[:, 1], q0[:, 2]
        qw = np.sqrt(np.maximum(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
        r0 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r2 = 2.0 * (qx * qz + qy * qw)
        r6 = 2.0 * (qx * qz - qy * qw)
        r8 = 1.0 - 2.0 * (qx * qx + qy * qy)
        sv = r2 - r6
        cv = r0 + r8
        hip_yaw = np.where((sv * sv + cv * cv) < 1e-12, 0.0, np.arctan2(sv, cv))
        d_hip = ((hip_yaw[i1_arr] - hip_yaw[i0_arr] + math.pi) % (2.0 * math.pi)) - math.pi
        hip_turn = np.where(dt_ok, np.abs(d_hip * RAD_TO_DEG / safe_dt), 999.0)

        spd = a.trkBufA[MNT_SPD_OFF : MNT_SPD_OFF + ns].astype(np.float64)
        wdir = a.trkBufA[MNT_WDIR_OFF : MNT_WDIR_OFF + ns].astype(np.float64)
        hrat = a.trkBufB[MNT_HRAT_OFF : MNT_HRAT_OFF + ns].astype(np.float64)
        vy = a.hmdAhf[:ns].astype(np.float64)
        ac_xz = a.trkBufB[:ns].astype(np.float64)
        ac_y = a.filtFwd[:ns]
        up_y7 = a.segUpY7[epOff * MOUNT_SLOTS : (epOff + ns) * MOUNT_SLOTS].reshape((ns, MOUNT_SLOTS))
        hp_y = up_y7[:, 0].astype(np.float64) * INV_I16
        ch_y = up_y7[:, 2].astype(np.float64) * INV_I16
        dw_deg = np.abs((((wdir - hy) * RAD_TO_DEG + 180.0) % 360.0) - 180.0)

        soft_mask = base_ok & (spd >= 0.38) & (hmd_turn <= 26.0)
        step_common = (
            base_ok
            & ((rfl_arr & (1 << 0)) != 0)
            & ((rfl_arr & (1 << 2)) != 0)
            & (hrat >= 0.80)
            & (vy >= -0.15)
            & (np.abs(vy) <= 0.25)
            & (ac_xz >= 0.12)
            & (ac_xz <= 1.35)
            & (ac_y <= 2.8)
            & (spd >= 0.48)
            & (hmd_turn <= 26.0)
            & (hip_turn <= 34.0)
            & (hp_y >= 0.80)
            & (ch_y >= 0.78)
        )
        dt_gap_arr = np.zeros(ns, dtype=np.float64)
        if ns > 1:
            dt_gap_arr[1:] = np.clip(t_ep[1:] - t_ep[:-1], 0.0, 0.25)

        soft_list = soft_mask.tolist()
        dt_gap_list = dt_gap_arr.tolist()
        t_ep_list = t_ep.tolist()
        for z in range(3):
            if z == 0:
                dstOff = MNT_BOUTC_OFF
                step_mask = step_common & ((dw_deg <= 16.0) | (dw_deg >= 164.0))
            else:
                thK = 3 if z == 1 else 4
                dstOff = MNT_BOUTZ0_OFF if z == 1 else MNT_BOUTZ1_OFF
                th_y = up_y7[:, thK].astype(np.float64) * INV_I16
                step_mask = (
                    step_common
                    & (dw_deg <= 16.0)
                    & ((rfl_arr & (1 << thK)) != 0)
                    & (th_y >= 0.58)
                )
            a.trkBufB[dstOff : dstOff + ns] = 0.0
            if not bool(step_mask.any()):
                continue
            step_list = step_mask.tolist()
            ir = 0
            while ir < ns:
                if not step_list[ir]:
                    ir += 1
                    continue
                jr = ir
                ga = 0.0
                lt = ir
                while jr < ns and ga <= 0.25:
                    st = step_list[jr]
                    if not (st or soft_list[jr]):
                        break
                    if st:
                        lt = jr
                        ga = 0.0
                    elif jr > ir:
                        ga += dt_gap_list[jr]
                    jr += 1
                dur = t_ep_list[lt] - t_ep_list[ir]
                a.trkBufB[dstOff + ir : dstOff + lt + 1] = np.float32(dur)
                ir = jr if jr > (lt + 1) else (lt + 1)

    def isMountWalkSoft(
        self, a: Any, epOff: int, epSeq0: int, ns: int, hLag: int, i: int
    ) -> bool:
        fl = int(a.segFlags[epOff + i]) & 0xFF
        rfl = int(a.ringFlags[self.ringIdx(epSeq0 + i)])
        if (fl & (SFLAG_BAD_GLOBAL | SFLAG_SIT | SFLAG_KNEEL | SFLAG_LIE)) != 0:
            return False
        if (rfl & RFLAG_NAT_OK) == 0 or (rfl & RFLAG_PAUSE) != 0:
            return False
        if float(a.trkBufA[MNT_SPD_OFF + i]) < 0.38:
            return False
        return abs(self.centeredHmdTurnRateDeg(a, epSeq0, ns, hLag, i)) <= 26.0

    def isMountWalkStep(
        self,
        a: Any,
        epOff: int,
        epSeq0: int,
        ns: int,
        hLag: int,
        i: int,
        mode: int,
        thK: int,
    ) -> bool:
        fl = int(a.segFlags[epOff + i]) & 0xFF
        rfl = int(a.ringFlags[self.ringIdx(epSeq0 + i)])
        if (fl & (SFLAG_BAD_GLOBAL | SFLAG_SIT | SFLAG_KNEEL | SFLAG_LIE)) != 0:
            return False
        if (rfl & RFLAG_NAT_OK) == 0 or (rfl & RFLAG_PAUSE) != 0:
            return False
        if (rfl & (1 << 0)) == 0 or (rfl & (1 << 2)) == 0:
            return False
        if float(a.trkBufB[MNT_HRAT_OFF + i]) < 0.80:
            return False
        vy = float(a.hmdAhf[i])
        if vy < -0.15 or abs(vy) > 0.25:
            return False
        acXz = float(a.trkBufB[i])
        acY = float(a.filtFwd[i])
        if acXz < 0.12 or acXz > 1.35 or acY > 2.8:
            return False
        if float(a.trkBufA[MNT_SPD_OFF + i]) < 0.48:
            return False
        if abs(self.centeredHmdTurnRateDeg(a, epSeq0, ns, hLag, i)) > 26.0:
            return False
        if abs(self.centeredHipTurnRateDeg(a, epSeq0, ns, hLag, i)) > 34.0:
            return False
        hpY = float(a.segUpY7[(epOff + i) * MOUNT_SLOTS + 0]) * INV_I16
        chY = float(a.segUpY7[(epOff + i) * MOUNT_SLOTS + 2]) * INV_I16
        if hpY < 0.80 or chY < 0.78:
            return False
        dw = abs(
            float(
                IkMath.wrapDeg(
                    (float(a.trkBufA[MNT_WDIR_OFF + i]) - float(a.trkBufA[MNT_HY_OFF + i]))
                    * RAD_TO_DEG
                )
            )
        )
        if mode == 0:
            return dw <= 16.0 or dw >= 164.0
        if dw > 16.0 or (rfl & (1 << thK)) == 0:
            return False
        return (float(a.segUpY7[(epOff + i) * MOUNT_SLOTS + thK]) * INV_I16) >= 0.58

    def centeredHmdTurnRateDeg(
        self, a: Any, epSeq0: int, ns: int, hLag: int, i: int
    ) -> float:
        i0 = i - hLag if i > hLag else 0
        i1 = i + hLag if (i + hLag) < ns else (ns - 1)
        dt = float(a.ringTSec[self.ringIdx(epSeq0 + i1)]) - float(
            a.ringTSec[self.ringIdx(epSeq0 + i0)]
        )
        if dt < 0.15:
            return 999.0
        return (
            float(
                IkMath.wrapRad(
                    float(a.trkBufA[MNT_HY_OFF + i1]) - float(a.trkBufA[MNT_HY_OFF + i0])
                )
            )
            * RAD_TO_DEG
            / dt
        )

    def centeredHipTurnRateDeg(
        self, a: Any, epSeq0: int, ns: int, hLag: int, i: int
    ) -> float:
        i0 = i - hLag if i > hLag else 0
        i1 = i + hLag if (i + hLag) < ns else (ns - 1)
        dt = float(a.ringTSec[self.ringIdx(epSeq0 + i1)]) - float(
            a.ringTSec[self.ringIdx(epSeq0 + i0)]
        )
        if dt < 0.15:
            return 999.0
        self.unpackQuat3ToMat3(a.ringImuQ3, self.ringIdx(epSeq0 + i0) * 27, a.vec9H, 0)
        y0 = self.verticalYawRadFromMat3(a.vec9H, 0)
        self.unpackQuat3ToMat3(a.ringImuQ3, self.ringIdx(epSeq0 + i1) * 27, a.vec9H, 0)
        y1 = self.verticalYawRadFromMat3(a.vec9H, 0)
        return float(IkMath.wrapRad(y1 - y0)) * RAD_TO_DEG / dt

    def slotOmMagDegAt(self, a: Any, epSeq0: int, i: int, k: int) -> float:
        if i <= 0:
            return 0.0
        rIdx = self.ringIdx(epSeq0 + i)
        pIdx = self.ringIdx(epSeq0 + i - 1)
        dt = float(a.ringTSec[rIdx]) - float(a.ringTSec[pIdx])
        if dt <= 1e-4 or dt > 0.12:
            return 0.0
        return self.quatAngleDegFromUnit3(a.ringImuQ3, pIdx * 27 + k * 3, rIdx * 27 + k * 3) / dt

    def slotWorldOmegaAt(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        epOff: int,
        epSeq0: int,
        startSeq: int,
        i: int,
        k: int,
        out3: np.ndarray,
        outOff: int,
    ) -> bool:
        if i <= 0:
            out3[outOff + 0] = 0.0
            out3[outOff + 1] = 0.0
            out3[outOff + 2] = 0.0
            return False
        dt = float(a.ringTSec[self.ringIdx(epSeq0 + i)]) - float(
            a.ringTSec[self.ringIdx(epSeq0 + i - 1)]
        )
        if dt <= 1e-4 or dt > 0.12:
            out3[outOff + 0] = 0.0
            out3[outOff + 1] = 0.0
            out3[outOff + 2] = 0.0
            return False
        self.alignedMat3At(a, epSegStart, nSegs, epOff + i - 1, startSeq, k, a.vec9C)
        self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, k, a.vec9D)
        inv2Dt = 0.5 / dt
        # M = R_cur @ R_prev^T -> M[r,c] = sum_m R_cur[r,m] * R_prev[c,m]
        c0 = float(a.vec9C[0])
        c1 = float(a.vec9C[1])
        c2 = float(a.vec9C[2])
        c3 = float(a.vec9C[3])
        c4 = float(a.vec9C[4])
        c5 = float(a.vec9C[5])
        c6 = float(a.vec9C[6])
        c7 = float(a.vec9C[7])
        c8 = float(a.vec9C[8])
        d0 = float(a.vec9D[0])
        d1 = float(a.vec9D[1])
        d2 = float(a.vec9D[2])
        d3 = float(a.vec9D[3])
        d4 = float(a.vec9D[4])
        d5 = float(a.vec9D[5])
        d6 = float(a.vec9D[6])
        d7 = float(a.vec9D[7])
        d8 = float(a.vec9D[8])
        m21 = d6 * c3 + d7 * c4 + d8 * c5
        m12 = d3 * c6 + d4 * c7 + d5 * c8
        m02 = d0 * c6 + d1 * c7 + d2 * c8
        m20 = d6 * c0 + d7 * c1 + d8 * c2
        m10 = d3 * c0 + d4 * c1 + d5 * c2
        m01 = d0 * c3 + d1 * c4 + d2 * c5
        out3[outOff + 0] = (m21 - m12) * inv2Dt
        out3[outOff + 1] = (m02 - m20) * inv2Dt
        out3[outOff + 2] = (m10 - m01) * inv2Dt
        return True

    def torsoEdgeOmegaDiffDegAt(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        epOff: int,
        epSeq0: int,
        startSeq: int,
        i: int,
        k: int,
        mode6T: bool,
    ) -> float:
        if not self.slotWorldOmegaAt(
            a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, k, a.vec6B, 0
        ):
            return 0.0
        best = 1e9
        if k == 0:
            nb1 = 2 if mode6T else 1
        elif k == 1:
            nb1 = 0
        else:
            nb1 = 0 if mode6T else 1
        if self.slotWorldOmegaAt(
            a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, nb1, a.vec6B, 3
        ):
            dx = float(a.vec6B[0]) - float(a.vec6B[3])
            dy = float(a.vec6B[1]) - float(a.vec6B[4])
            dz = float(a.vec6B[2]) - float(a.vec6B[5])
            best = math.sqrt(dx * dx + dy * dy + dz * dz) * RAD_TO_DEG
        if k == 1 and (not mode6T):
            if self.slotWorldOmegaAt(
                a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, 2, a.vec6B, 3
            ):
                dx = float(a.vec6B[0]) - float(a.vec6B[3])
                dy = float(a.vec6B[1]) - float(a.vec6B[4])
                dz = float(a.vec6B[2]) - float(a.vec6B[5])
                d2 = math.sqrt(dx * dx + dy * dy + dz * dz) * RAD_TO_DEG
                if d2 < best:
                    best = d2
        return best if best < 1e8 else 0.0

    def isCueAFrameValid(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        epOff: int,
        epSeq0: int,
        ns: int,
        startSeq: int,
        hLag: int,
        i: int,
        k: int,
        mode6T: bool,
        thCos: float,
        limAz: float,
    ) -> bool:
        fl = int(a.segFlags[epOff + i]) & 0xFF
        rIdx = self.ringIdx(epSeq0 + i)
        rfl = int(a.ringFlags[rIdx])
        reqMask = (0x7D if mode6T else 0x7F) | (1 << k)
        if (fl & (SFLAG_BAD_GLOBAL | SFLAG_SIT | SFLAG_KNEEL | SFLAG_LIE)) != 0:
            return False
        if (rfl & RFLAG_NAT_OK) == 0 or (rfl & RFLAG_PAUSE) != 0 or (rfl & reqMask) != reqMask:
            return False
        if float(a.trkBufB[MNT_DISTUP_OFF + i]) > 5.0:
            return False
        hr = float(a.trkBufB[MNT_HRAT_OFF + i])
        if hr < 0.52 or hr > 0.87:
            return False
        if abs(self.centeredHmdTurnRateDeg(a, epSeq0, ns, hLag, i)) > 35.0:
            return False
        if abs(self.centeredHipTurnRateDeg(a, epSeq0, ns, hLag, i)) > 40.0:
            return False
        uBase = (epOff + i) * MOUNT_SLOTS
        if (
            float(a.segUpY7[uBase + 5]) * INV_I16 <= 0.84
            or float(a.segUpY7[uBase + 6]) * INV_I16 <= 0.84
        ):
            return False
        if (
            float(a.segUpY7[uBase + 3]) * INV_I16 <= 0.45
            or float(a.segUpY7[uBase + 4]) * INV_I16 <= 0.45
        ):
            return False
        ryHp = float(a.segUpY7[uBase + 0]) * INV_I16
        ryWa = float(a.segUpY7[uBase + 1]) * INV_I16
        ryCh = float(a.segUpY7[uBase + 2]) * INV_I16
        ryK = float(a.segUpY7[uBase + k]) * INV_I16
        if ryHp >= COS_25_DEG or ((not mode6T) and ryWa >= COS_25_DEG) or ryCh >= COS_20_DEG:
            return False
        if ryK <= COS_82_DEG or ryK >= thCos:
            return False
        if self.slotOmMagDegAt(a, epSeq0, i, k) > 150.0:
            return False
        if (
            self.torsoEdgeOmegaDiffDegAt(
                a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, k, mode6T
            )
            > 55.0
        ):
            return False

        hy = float(a.trkBufA[MNT_HY_OFF + i])
        self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 0, a.vec9C)
        azHp = math.atan2(-float(a.vec9C[1]), -float(a.vec9C[7]))
        self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 2, a.vec9D)
        azCh = math.atan2(-float(a.vec9D[1]), -float(a.vec9D[7]))
        if abs(float(IkMath.wrapDeg((azCh - azHp) * RAD_TO_DEG))) > 12.0:
            return False
        if abs(float(IkMath.wrapDeg((azCh - hy) * RAD_TO_DEG))) > 12.0:
            return False
        if k == 0:
            rk = a.vec9C
        elif k == 2:
            rk = a.vec9D
        else:
            self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 1, a.vec9B)
            rk = a.vec9B
        azK = math.atan2(-float(rk[1]), -float(rk[7]))
        return abs(float(IkMath.wrapDeg((azK - hy) * RAD_TO_DEG))) <= limAz

    def evalCueATorsoWindow(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        epOff: int,
        epSeq0: int,
        ns: int,
        startSeq: int,
        hLag: int,
        k: int,
        mode6T: bool,
        thCos: float,
        limAz: float,
        cIdx: int,
        a0: int,
        a1: int,
        out2: np.ndarray,
    ) -> bool:
        if not self.isCueAFrameValid(
            a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, hLag, cIdx, k, mode6T, thCos, limAz
        ):
            return False
        sxx = 0.0
        sxz = 0.0
        szz = 0.0
        sumX = 0.0
        sumZ = 0.0
        sumSin = 0.0
        cnt = 0
        for i in range(a0, a1):
            if (i & 31) == 0 and self.checkAbortActiveNow():
                return False
            if not self.isCueAFrameValid(
                a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, hLag, i, k, mode6T, thCos, limAz
            ):
                continue
            ryK = float(a.segUpY7[(epOff + i) * MOUNT_SLOTS + k]) * INV_I16
            if k == 0:
                rk = a.vec9C
            elif k == 2:
                rk = a.vec9D
            else:
                rk = a.vec9B
            oyK = self.verticalYawRadFromMat3(rk, 0)
            cOy = math.cos(-oyK)
            sOy = math.sin(-oyK)
            rk1 = float(rk[1])
            rk7 = float(rk[7])
            vox = cOy * rk1 + sOy * rk7
            voz = -sOy * rk1 + cOy * rk7
            sxx += vox * vox
            sxz += vox * voz
            szz += voz * voz
            sumX += vox
            sumZ += voz
            s2Term = 1.0 - ryK * ryK
            sumSin += math.sqrt(s2Term if s2Term > 1e-4 else 1e-4)
            cnt += 1
        if cnt < 4:
            return False
        self.svd2x2MountAxis(sxx, sxz, szz, a.vec6A)
        vx = float(a.vec6A[0])
        vz = float(a.vec6A[1])
        plan = float(a.vec6A[2])
        mx = sumX / cnt
        mz = sumZ / cnt
        if mx * vx + mz * vz < 0.0:
            vx = -vx
            vz = -vz
        if plan < 2.5 or math.hypot(mx, mz) < 0.20:
            return False
        mA = math.atan2(vx, -vz)
        if abs(mA) > 40.0 * DEG_TO_RAD:
            return False
        meanSin = sumSin / cnt
        baseSig = 2.0 if meanSin >= 0.5 else 3.0
        out2[0] = mA
        out2[1] = (baseSig * DEG_TO_RAD) / (meanSin if meanSin > 0.40 else 0.40)
        return True

    def evalCueCWalkTorsoWindow(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        epOff: int,
        epSeq0: int,
        ns: int,
        startSeq: int,
        hLag: int,
        k: int,
        mode6T: bool,
        nBMin: int,
        b0: int,
        b1: int,
        out2: np.ndarray,
    ) -> bool:
        nL = 0
        nR = 0
        sLx = 0.0
        sLz = 0.0
        sRx = 0.0
        sRz = 0.0
        nDiff = 0
        reqMaskC = 0x1D if mode6T else 0x1F
        for i in range(b0, b1):
            if (i & 31) == 0 and self.checkAbortActiveNow():
                return False
            if not self.isMountWalkStep(a, epOff, epSeq0, ns, hLag, i, 0, 3):
                continue
            rfl = int(a.ringFlags[self.ringIdx(epSeq0 + i)])
            if (rfl & reqMaskC) != reqMaskC:
                continue
            if (
                (not self.isGridObsAndSharp(a, epSegStart, nSegs, epOff + i, startSeq, 3))
                or (not self.isGridObsAndSharp(a, epSegStart, nSegs, epOff + i, startSeq, 4))
                or (not self.isGridObsAndSharp(a, epSegStart, nSegs, epOff + i, startSeq, k))
            ):
                continue
            hy = float(a.trkBufA[MNT_HY_OFF + i])
            ch = math.cos(-hy)
            sh = math.sin(-hy)
            self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 3, a.vec9C)
            c1 = float(a.vec9C[1])
            c7 = float(a.vec9C[7])
            lxh = ch * c1 + sh * c7
            lzh = -sh * c1 + ch * c7
            self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 4, a.vec9D)
            d1 = float(a.vec9D[1])
            d7 = float(a.vec9D[7])
            rxh = ch * d1 + sh * d7
            rzh = -sh * d1 + ch * d7
            if nL < HUBER_CAP:
                a.huberTx[nL] = lxh
                a.huberTz[nL] = lzh
                sLx += lxh
                sLz += lzh
                nL += 1
                a.huberSx[nR] = rxh
                a.huberSz[nR] = rzh
                sRx += rxh
                sRz += rzh
                nR += 1
            self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, k, a.vec9B)
            oyK = self.verticalYawRadFromMat3(a.vec9B, 0)
            if nDiff < SORT_BUF_CAP:
                a.sortBuf[nDiff] = float(IkMath.wrapRad(oyK - hy))
                nDiff += 1
        if nL < nBMin or nDiff < nBMin:
            return False
        angL = self.thighSwingAxisAngle(a.huberTx, a.huberTz, nL, sLx / nL, sLz / nL, a.vec6A)
        angR = self.thighSwingAxisAngle(a.huberSx, a.huberSz, nR, sRx / nR, sRz / nR, a.vec6A)
        if (not math.isfinite(angL)) or (not math.isfinite(angR)):
            return False
        if abs(float(IkMath.wrapDeg((angL - angR) * RAD_TO_DEG))) > 12.0:
            return False
        thBias = 0.5 * (angL + angR)
        medDiff = float(IkMath.medianInPlace(a.sortBuf, nDiff))
        mc = float(IkMath.wrapRad(medDiff - thBias))
        if abs(mc) > 40.0 * DEG_TO_RAD:
            return False
        out2[0] = mc
        return True

    def thighSwingAxisAngle(
        self,
        xs: np.ndarray,
        zs: np.ndarray,
        n: int,
        mx: float,
        mz: float,
        scratch6: np.ndarray,
    ) -> float:
        sxx = 0.0
        sxz = 0.0
        szz = 0.0
        for i in range(n):
            dx = float(xs[i]) - mx
            dz = float(zs[i]) - mz
            sxx += dx * dx
            sxz += dx * dz
            szz += dz * dz
        self.svd2x2MountAxis(sxx, sxz, szz, scratch6)
        vx = float(scratch6[0])
        vz = float(scratch6[1])
        pv = float(scratch6[2])
        l1 = float(scratch6[3])
        if vz > 0.0:
            vx = -vx
            vz = -vz
        if pv < 2.2 or l1 < 0.05:
            return math.nan
        ang = math.atan2(-vx, -vz)
        return ang if abs(ang * RAD_TO_DEG) <= 22.0 else math.nan

    def evalCueBLegZoneWindow(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        epOff: int,
        epSeq0: int,
        ns: int,
        startSeq: int,
        hLag: int,
        thK: int,
        shK: int,
        nBMin: int,
        cIdx: int,
        b0: int,
        b1: int,
        out4: np.ndarray,
    ) -> int:
        walkMode = 1 if thK == 3 else 2
        cThValid = self.isMountWalkStep(a, epOff, epSeq0, ns, hLag, cIdx, walkMode, thK)
        if not cThValid:
            return 0
        cRfl = int(a.ringFlags[self.ringIdx(epSeq0 + cIdx)])
        cShValid = (cRfl & (1 << shK)) != 0 and (
            float(a.segUpY7[(epOff + cIdx) * MOUNT_SLOTS + shK]) * INV_I16 >= 0.65
        )
        mask = 0
        wAngTh = math.nan
        wAngSh = math.nan
        wdirC = float(a.trkBufA[MNT_WDIR_OFF + cIdx])
        rxDir = math.cos(wdirC)
        rzDir = -math.sin(wdirC)
        iStart = b0 if b0 > 1 else 1

        for legIdx in range(2):
            k = thK if legIdx == 0 else shK
            isTh = legIdx == 0
            if (not isTh) and (not cShValid):
                continue
            cnt = 0
            sxx = 0.0
            sxz = 0.0
            szz = 0.0
            wy2 = 0.0
            wSxx = 0.0
            wSxz = 0.0
            wSzz = 0.0
            sumVox = 0.0
            sumVoz = 0.0
            lastSign = 0
            reversals = 0
            for i in range(iStart, b1):
                if (i & 31) == 0 and self.checkAbortActiveNow():
                    return -1
                if not self.isMountWalkStep(a, epOff, epSeq0, ns, hLag, i, walkMode, thK):
                    continue
                if not isTh:
                    rfl = int(a.ringFlags[self.ringIdx(epSeq0 + i)])
                    if (rfl & (1 << shK)) == 0 or (
                        float(a.segUpY7[(epOff + i) * MOUNT_SLOTS + shK]) * INV_I16 < 0.65
                    ):
                        continue
                dtRaw = float(a.ringTSec[self.ringIdx(epSeq0 + i)]) - float(
                    a.ringTSec[self.ringIdx(epSeq0 + i - 1)]
                )
                dt = 1e-3 if dtRaw < 1e-3 else (0.25 if dtRaw > 0.25 else dtRaw)
                if dt > 0.12:
                    continue
                self.alignedMat3At(a, epSegStart, nSegs, epOff + i - 1, startSeq, k, a.vec9C)
                self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, k, a.vec9D)
                # dR = R_prev^T @ R_cur
                invDt = 1.0 / dt
                omx = (
                    0.5
                    * (
                        self.mat3TransMulElem(a.vec9C, a.vec9D, 2, 1)
                        - self.mat3TransMulElem(a.vec9C, a.vec9D, 1, 2)
                    )
                    * invDt
                )
                omy = (
                    0.5
                    * (
                        self.mat3TransMulElem(a.vec9C, a.vec9D, 0, 2)
                        - self.mat3TransMulElem(a.vec9C, a.vec9D, 2, 0)
                    )
                    * invDt
                )
                omz = (
                    0.5
                    * (
                        self.mat3TransMulElem(a.vec9C, a.vec9D, 1, 0)
                        - self.mat3TransMulElem(a.vec9C, a.vec9D, 0, 1)
                    )
                    * invDt
                )
                if math.sqrt(omx * omx + omy * omy + omz * omz) * RAD_TO_DEG > 520.0:
                    continue
                if isTh and abs(omx) >= 0.35:
                    sg = 1 if omx > 0.0 else -1
                    if lastSign != 0 and sg != lastSign:
                        reversals += 1
                    lastSign = sg
                sxx += omx * omx
                sxz += omx * omz
                szz += omz * omz
                wy2 += omy * omy
                # World bone swing cross(u, du/dt)
                ux0 = float(a.vec9C[1])
                uy0 = float(a.vec9C[4])
                uz0 = float(a.vec9C[7])
                d1 = float(a.vec9D[1])
                d4 = float(a.vec9D[4])
                d7 = float(a.vec9D[7])
                dux = (d1 - ux0) * invDt
                duy = (d4 - uy0) * invDt
                duz = (d7 - uz0) * invDt
                swx = uy0 * duz - uz0 * duy
                swz = ux0 * duy - uy0 * dux
                wSxx += swx * swx
                wSxz += swx * swz
                wSzz += swz * swz

                oy = self.verticalYawRadFromMat3(a.vec9D, 0)
                cOy = math.cos(-oy)
                sOy = math.sin(-oy)
                vox = cOy * d1 + sOy * d7
                voz = -sOy * d1 + cOy * d7
                if cnt < HUBER_CAP:
                    a.huberTx[cnt] = vox
                    a.huberTz[cnt] = voz
                sumVox += vox
                sumVoz += voz
                cnt += 1
            if cnt < nBMin or (isTh and reversals < 1):
                if isTh:
                    return 0
                continue
            invC = 1.0 / cnt
            self.svd2x2MountAxis(sxx * invC, sxz * invC, szz * invC, a.vec6A)
            vx = float(a.vec6A[0])
            vz = float(a.vec6A[1])
            planOm = float(a.vec6A[2])
            l1Om = float(a.vec6A[3])
            if vx < 0.0:
                vx = -vx
                vz = -vz
            l1Sqrt = math.sqrt(l1Om if l1Om > 0.0 else 0.0)
            minL1 = 0.95 if isTh else 1.25
            maxWy = 1.35 if isTh else 0.55
            wyTerm = wy2 * invC
            wyRat = math.sqrt(wyTerm if wyTerm > 0.0 else 0.0) / (
                l1Sqrt if l1Sqrt > 1e-6 else 1e-6
            )
            if planOm < SQRT_4P5 or l1Sqrt < minL1 or wyRat > maxWy:
                continue
            angOm = math.atan2(vz, vx)

            nV = cnt if cnt < HUBER_CAP else HUBER_CAP
            mvx = sumVox / cnt
            mvz = sumVoz / cnt
            vSxx = 0.0
            vSxz = 0.0
            vSzz = 0.0
            for q in range(nV):
                if (q & 63) == 0 and self.checkAbortActive():
                    return -1
                dx = float(a.huberTx[q]) - mvx
                dz = float(a.huberTz[q]) - mvz
                vSxx += dx * dx
                vSxz += dx * dz
                vSzz += dz * dz
            self.svd2x2MountAxis(vSxx, vSxz, vSzz, a.vec6A)
            ux = float(a.vec6A[0])
            uz = float(a.vec6A[1])
            planV = float(a.vec6A[2])
            if ux * math.sin(angOm) + uz * (-math.cos(angOm)) < 0.0:
                ux = -ux
                uz = -uz
            if planV < 2.2:
                continue
            angVown = math.atan2(ux, -uz)
            if abs(float(IkMath.wrapDeg((angVown - angOm) * RAD_TO_DEG))) > 12.0:
                continue
            mRaw = float(IkMath.wrapRad(0.70 * angOm + 0.30 * angVown))
            if abs(mRaw) > 40.0 * DEG_TO_RAD:
                continue

            self.svd2x2MountAxis(wSxx * invC, wSxz * invC, wSzz * invC, a.vec6A)
            wvx = float(a.vec6A[0])
            wvz = float(a.vec6A[1])
            if wvx * rxDir + wvz * rzDir < 0.0:
                wvx = -wvx
                wvz = -wvz
            wAng = math.atan2(wvz, wvx)
            planSq = planOm * planOm
            sigB = (3.8 * DEG_TO_RAD) * math.sqrt(6.0 / (planSq if planSq < 25.0 else 25.0))
            if isTh:
                wAngTh = wAng
                out4[0] = mRaw
                out4[1] = sigB
                mask |= 1
            else:
                wAngSh = wAng
                out4[2] = mRaw
                out4[3] = sigB
                mask |= 2
        if (mask & 2) != 0:
            if (not math.isfinite(wAngTh)) or abs(
                float(IkMath.wrapDeg((wAngSh - wAngTh) * RAD_TO_DEG))
            ) > 14.0:
                mask &= 1
        return mask

    def validateThighKneeRoll(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        epOff: int,
        epSeq0: int,
        ns: int,
        startSeq: int,
        thK: int,
        shK: int,
        mThRad: float,
    ) -> bool:
        cm = math.cos(-mThRad)
        sm = math.sin(-mThRad)
        nFl = 0
        st = ns // SORT_BUF_CAP
        if st < 1:
            st = 1
        i = 0
        badPostureMask = SFLAG_BAD_GLOBAL | SFLAG_SIT | SFLAG_KNEEL | SFLAG_LIE
        while i < ns and nFl < SORT_BUF_CAP:
            if (nFl & 15) == 0 and self.checkAbortActiveNow():
                return False
            fl = int(a.segFlags[epOff + i]) & 0xFF
            if (fl & badPostureMask) == 0:
                self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, thK, a.vec9C)
                self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, shK, a.vec9D)
                r01 = self.mat3TransMulElem(a.vec9C, a.vec9D, 0, 1)
                r11 = self.mat3TransMulElem(a.vec9C, a.vec9D, 1, 1)
                r21 = self.mat3TransMulElem(a.vec9C, a.vec9D, 2, 1)
                pitch = math.atan2(-r21, r11) * RAD_TO_DEG
                if abs(pitch) > 22.0:
                    a.sortBuf[nFl] = abs(math.atan2(r01, r11) * RAD_TO_DEG)
                    # Apply R_th * R_y(-mThRad) -> col 0 & 2 mix; (R_th*Ry(-m))^T @ R_sh col 1
                    x01 = cm * r01 - sm * r21
                    a.huberTx[nFl] = abs(math.atan2(x01, r11) * RAD_TO_DEG)
                    nFl += 1
            i += st
        if nFl < 15:
            return True
        rBef = float(IkMath.medianInPlace(a.sortBuf, nFl))
        rAft = float(IkMath.medianInPlace(a.huberTx, nFl))
        return rAft <= rBef + 2.0

    def validateShinCalmVsWalkYaw(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        epOff: int,
        epSeq0: int,
        ns: int,
        startSeq: int,
        thK: int,
        shK: int,
        mode6T: bool,
        shBase: int,
        nSh: int,
        t0Abs: float,
    ) -> bool:
        nSt = 0
        st = ns // SORT_BUF_CAP
        if st < 1:
            st = 1
        i = 0
        badPostureMask = SFLAG_BAD_GLOBAL | SFLAG_SIT | SFLAG_KNEEL | SFLAG_LIE
        reqMask = 0x7D if mode6T else 0x7F
        while i < ns and nSt < SORT_BUF_CAP:
            if (i & 31) == 0 and self.checkAbortActiveNow():
                return False
            fl = int(a.segFlags[epOff + i]) & 0xFF
            if (fl & badPostureMask) == 0:
                rIdx = self.ringIdx(epSeq0 + i)
                rfl = int(a.ringFlags[rIdx])
                hmdOk = (rfl & RFLAG_NAT_OK) != 0 and (rfl & RFLAG_PAUSE) == 0
                allTkOk = (rfl & reqMask) == reqMask
                minUp = 1.0
                if hmdOk and allTkOk:
                    uBase = (epOff + i) * MOUNT_SLOTS
                    for k in range(MOUNT_SLOTS):
                        if mode6T and k == 1:
                            continue
                        uy = float(a.segUpY7[uBase + k]) * INV_I16
                        if uy < minUp:
                            minUp = uy
                else:
                    minUp = 0.0
                isStand = minUp > 0.94
                if isStand and i > 0:
                    pIdx = self.ringIdx(epSeq0 + i - 1)
                    dt = float(a.ringTSec[rIdx]) - float(a.ringTSec[pIdx])
                    if dt > 1e-4 and dt <= 0.12:
                        omTh = (
                            self.quatAngleDegFromUnit3(
                                a.ringImuQ3, pIdx * 27 + thK * 3, rIdx * 27 + thK * 3
                            )
                            / dt
                        )
                        omSh = (
                            self.quatAngleDegFromUnit3(
                                a.ringImuQ3, pIdx * 27 + shK * 3, rIdx * 27 + shK * 3
                            )
                            / dt
                        )
                        if omTh >= 40.0 or omSh >= 40.0:
                            isStand = False
                if isStand:
                    self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, thK, a.vec9C)
                    self.alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, shK, a.vec9D)
                    a.sortBuf[nSt] = float(
                        IkMath.wrapDeg(
                            (
                                self.verticalYawRadFromMat3(a.vec9D, 0)
                                - self.verticalYawRadFromMat3(a.vec9C, 0)
                            )
                            * RAD_TO_DEG
                        )
                    )
                    nSt += 1
            i += st

        # Sample walk knee-yaw directly across the nSh walk ticks (never striding ns/256 and dropping 80% of walk!)
        nWk = 0
        wkStep = nSh // HUBER_CAP
        if wkStep < 1:
            wkStep = 1
        wi = 0
        while wi < nSh and nWk < HUBER_CAP:
            if (nWk & 15) == 0 and self.checkAbortActiveNow():
                return False
            tc = float(a.gridObs[shBase + wi * 3 + 0])
            cIdx = self.lowerBoundRingT(a, epSeq0, ns, t0Abs, tc)
            fl = int(a.segFlags[epOff + cIdx]) & 0xFF
            if (fl & badPostureMask) == 0:
                self.alignedMat3At(a, epSegStart, nSegs, epOff + cIdx, startSeq, thK, a.vec9C)
                self.alignedMat3At(a, epSegStart, nSegs, epOff + cIdx, startSeq, shK, a.vec9D)
                a.huberTx[nWk] = float(
                    IkMath.wrapDeg(
                        (
                            self.verticalYawRadFromMat3(a.vec9D, 0)
                            - self.verticalYawRadFromMat3(a.vec9C, 0)
                        )
                        * RAD_TO_DEG
                    )
                )
                nWk += 1
            wi += wkStep
        if nSt < 10 or nWk < 8:
            return True
        kSt = float(IkMath.medianInPlace(a.sortBuf, nSt))
        kWk = float(IkMath.medianInPlace(a.huberTx, nWk))
        return abs(float(IkMath.wrapDeg(kWk - kSt))) <= 6.5

    def cauchyPoolMountRad(self, a: Any, baseOff: int, nObs: int) -> float:
        if nObs <= 0:
            return 0.0
        sw = 0.0
        cw = 0.0
        minSig = 1.5 * DEG_TO_RAD
        for i in range(nObs):
            if (i & 63) == 0 and self.checkAbortActive():
                return 0.0
            th = float(a.gridObs[baseOff + i * 3 + 1])
            sgRaw = float(a.gridObs[baseOff + i * 3 + 2])
            sg = sgRaw if sgRaw > minSig else minSig
            w0 = 1.0 / (sg * sg)
            sw += w0 * math.sin(th)
            cw += w0 * math.cos(th)
        mu = math.atan2(sw, cw) if (sw * sw + cw * cw) > 1e-12 else 0.0
        invSc = 1.0 / (6.0 * DEG_TO_RAD)
        for _ in range(12):
            if self.checkAbortActiveNow():
                return 0.0
            num = 0.0
            den = 0.0
            for i in range(nObs):
                if (i & 63) == 0 and self.checkAbortActive():
                    return 0.0
                th = float(a.gridObs[baseOff + i * 3 + 1])
                sgRaw = float(a.gridObs[baseOff + i * 3 + 2])
                sg = sgRaw if sgRaw > minSig else minSig
                w0 = 1.0 / (sg * sg)
                res = float(IkMath.wrapRad(th - mu))
                u = res * invSc
                wc = w0 / (1.0 + u * u)
                num += wc * res
                den += wc
            if den <= 1e-12:
                break
            mu = float(IkMath.wrapRad(mu + num / den))
        return mu

    def rampDeadbandRad(self, mRaw: float, dbDeg: float, widthDeg: float) -> float:
        if dbDeg <= 0.0:
            return mRaw
        aDeg = abs(mRaw * RAD_TO_DEG)
        if aDeg <= dbDeg:
            return 0.0
        if aDeg >= dbDeg + widthDeg:
            return mRaw
        s = (aDeg - dbDeg) / widthDeg
        mag = (aDeg * s) * DEG_TO_RAD
        return mag if mRaw >= 0.0 else -mag

    def emaSmoothFwdBwdInPlace(self, a: Any, segSeq0: int, ns: int, tauS: float) -> None:
        if ns < 2 or tauS <= 1e-6:
            return
        ep_idxs = (segSeq0 + np.arange(ns, dtype=np.int64)) & RING_MASK
        t_ep = a.ringTSec[ep_idxs]
        dt = np.clip(t_ep[1:] - t_ep[:-1], 1e-4, 0.25)
        al = np.where(dt > 0.15, 1.0, 1.0 - np.exp(-dt / tauS))

        # Forward 1st-order recurrence: y[i] - (1 - al[i-1]) * y[i-1] = al[i-1] * x[i]
        ab = np.ones((2, ns), dtype=np.float64, order="F")
        ab[1, :-1] = -(1.0 - al)
        ab[1, -1] = 0.0
        rhs = np.empty((ns, 1), dtype=np.float64, order="F")
        rhs[0, 0] = float(a.filtFwd[0])
        rhs[1:, 0] = al * a.filtFwd[1:ns]
        yf, _ = _lapack_dtbtrs(ab, rhs, uplo="L", trans="N", diag="U", overwrite_b=1)
        a.filtXExt[:ns] = yf[:, 0]

        # Backward 1st-order recurrence on reversed sequence
        al_rev = al[::-1]
        ab[1, :-1] = -(1.0 - al_rev)
        rhs[0, 0] = float(a.filtXExt[ns - 1])
        rhs[1:, 0] = al_rev * a.filtXExt[ns - 2 :: -1]
        yb, _ = _lapack_dtbtrs(ab, rhs, uplo="L", trans="N", diag="U", overwrite_b=1)
        a.filtFwd[:ns] = yb[::-1, 0]

    def isGridObsAndSharp(
        self, a: Any, epSegStart: int, nSegs: int, winIdx: int, startSeq: int, k: int
    ) -> bool:
        for s in range(epSegStart, nSegs):
            s0 = int(a.segStartIdx[s])
            s1 = int(a.segEndIdx[s])
            if winIdx >= s0 and winIdx < s1:
                mOff = int(a.segGridOff[s])
                mLen = int(a.segGridLen[s])
                if mLen <= 0:
                    return False
                tRel = float(a.ringTSec[self.ringIdx(startSeq + winIdx)]) - float(
                    a.ringTSec[self.ringIdx(startSeq + s0)]
                )
                gm = mOff + self.nearestGridLocal(a, mOff, mLen, tRel)
                st = int(a.gridByte[gm * GRID_BYTE_STRIDE + GB_OBSST + k])
                sig = float(a.gridDiag32[gm * GRID_DIAG32_STRIDE + GD_SIGSM + k])
                return st == OBS_OBSERVED and sig <= 6.0
        return False

    def alignedMat3At(
        self,
        a: Any,
        epSegStart: int,
        nSegs: int,
        winIdx: int,
        startSeq: int,
        k: int,
        out9: np.ndarray,
    ) -> None:
        rIdx = self.ringIdx(startSeq + winIdx)
        self.unpackQuat3ToMat3(a.ringImuQ3, rIdx * 27 + k * 3, a.vec9H, 0)
        th = self.interpWindowYawRad(a, epSegStart, nSegs, winIdx, startSeq, k)
        c = math.cos(th)
        s = math.sin(th)
        # R_y(th) @ R_adj
        for col in range(3):
            r0 = float(a.vec9H[col])
            r1 = float(a.vec9H[3 + col])
            r2 = float(a.vec9H[6 + col])
            out9[col] = c * r0 + s * r2
            out9[3 + col] = r1
            out9[6 + col] = -s * r0 + c * r2

    def interpWindowYawRad(
        self, a: Any, epSegStart: int, nSegs: int, winIdx: int, startSeq: int, k: int
    ) -> float:
        for s in range(epSegStart, nSegs):
            s0 = int(a.segStartIdx[s])
            s1 = int(a.segEndIdx[s])
            if winIdx >= s0 and winIdx < s1:
                tRel = float(a.ringTSec[self.ringIdx(startSeq + winIdx)]) - float(
                    a.ringTSec[self.ringIdx(startSeq + s0)]
                )
                return self.interpGridYawRad(
                    a, int(a.segGridOff[s]), int(a.segGridLen[s]), tRel, k
                )
        return 0.0

# ===========================================================================
# Section from s6_solve_pipeline.py
# ===========================================================================


WINDOW_S: float = 300.0

GRID_STEP_S: float = 0.5

_RST_START: int = 0

_RST_YAW: int = 1

_RST_MOUNTING: int = 2

_RST_FULL: int = 3

_RST_MOUNTING_ONLY: int = 6

SFLAG_ALL_VALID: int = 1 << 1

GV_MUF: int = 9

GV_QDIAG: int = 27

GD_MUFP: int = 0

GD_MUBP: int = 9

GD_PFD: int = 18

GD_PBD: int = 27

GD_LFPD: int = 36

GD_LBPD: int = 45

_LOC_DIAG_COLS: tuple[tuple[int, ...], ...] = (
    (1, 3, 4, 9),     # 0: HIP
    (1, 2),           # 1: WAIST
    (0, 2, 7, 8, 9),  # 2: CHEST
    (3, 5),           # 3: L_THIGH
    (4, 6),           # 4: R_THIGH
    (5,),             # 5: L_SHIN
    (6,),             # 6: R_SHIN
    (7,),             # 7: L_UA
    (8,),             # 8: R_UA
)

def _round_to_int(val: float) -> int:
    """Match Kotlin JVM Double.roundToInt() (floor(x + 0.5))."""
    return int(math.floor(val + 0.5))

class _SolvePipelineMixin:
    """Master 10-step window solve pipeline, FB smoothing, slip/bump Q inflation, and Fix A chain."""

    # -------------------------------------------------------------------------
    # Atomic prior snapshot, commit, and publication helpers (L7425-7659)
    # -------------------------------------------------------------------------

    def snapshotPriorsForSolveLocked(self, epoch: int) -> Optional[Any]:
        """Atomically snapshot persistent warm-start priors under arenaLock (L7425-7454)."""
        with self.arenaLock:
            a = self.arena
            if a is None:
                return None
            if (
                self.solveEpoch.get() != epoch
                or (not self.enabled)
                or self.pausedForCalibration
                or self.pausedForTracking
            ):
                return None
            a.snapUseWarmStart = self.warmStartEnabled
            a.snapMountEpoch = self.currentMountEpoch
            a.snapLastExitedTSec = self.lastExitedTSec
            a.snapCausalStandHmdY = self.causalStandHmdY
            a.snapCausalStandCount = self.causalStandCount
            a.snapYawPriorValid = self.yawPriorValid
            a.snapYawPriorRc = self.yawPriorRc
            a.snapYawPriorTSec = self.yawPriorTSec
            a.snapYawPriorMu[:NUM_IMUS] = self.yawPriorMu[:NUM_IMUS]
            a.snapYawPriorL[: NUM_IMUS * NUM_IMUS] = self.yawPriorL[: NUM_IMUS * NUM_IMUS]
            a.snapMountPriorC[:MOUNT_SLOTS] = self.mountPriorC[:MOUNT_SLOTS]
            a.snapMountPriorS[:MOUNT_SLOTS] = self.mountPriorS[:MOUNT_SLOTS]
            a.snapMountPriorF[:MOUNT_SLOTS] = self.mountPriorF[:MOUNT_SLOTS]
            a.snapCalPriorRc[:CAL_PRIOR_HIST_CAP] = self.calPriorRc[:CAL_PRIOR_HIST_CAP]
            a.snapCalPriorWriteIdx = self.calPriorWriteIdx
            a.snapCalPriorLastSlot = self.calPriorLastSlot
            cal_len = CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL
            a.snapCalPriorEdgeYaw[:cal_len] = self.calPriorEdgeYaw[:cal_len]
            a.snapCalPriorEdgeLocked[:cal_len] = self.calPriorEdgeLocked[:cal_len]
            if a.snapUseWarmStart and self.strapPriorHasData:
                a.gRun[: NUM_EDGES_TOTAL * 36] = a.gPrior[: NUM_EDGES_TOTAL * 36]
                a.rhsRun[: NUM_EDGES_TOTAL * 6] = a.rhsPrior[: NUM_EDGES_TOTAL * 6]
            else:
                a.gRun.fill(0.0)
                a.rhsRun.fill(0.0)
            return a

    def commitIdlePriorsLocked(
        self,
        a: Any,
        epoch: int,
        startSeq: int,
        standUpdated: bool,
        mountClearedInWin: bool,
        idleYawAdv: bool,
        tNextStartSess: float,
    ) -> bool:
        """Atomically commit idle-carry priors under arenaLock (L7456-7497)."""
        with self.arenaLock:
            if (
                self.solveEpoch.get() != epoch
                or (self.arena is not a)
                or self.isRingOverwritten(startSeq)
                or (not self.enabled)
                or self.pausedForCalibration
                or self.pausedForTracking
            ):
                self.recordAbort(startSeq, epoch)
                return False
            if standUpdated:
                self.causalStandHmdY = a.snapCausalStandHmdY
                self.causalStandCount = a.snapCausalStandCount
            if mountClearedInWin:
                self.strapPriorHasData = False
                a.gPrior.fill(0.0)
                a.rhsPrior.fill(0.0)
                a.logPExitArm.fill(0.0)
                a.armPriorValid.fill(False)
                a.armPriorRc.fill(-1)
                a.armPriorTSec.fill(0.0)
                a.armDeffPrev.fill(0.0)
                self.mountPriorC.fill(0.0)
                self.mountPriorS.fill(0.0)
                self.mountPriorF.fill(0.0)
            if idleYawAdv:
                self.yawPriorL[:81] = a.mat9H[:81]
                self.yawPriorTSec = tNextStartSess
            return True

    def publishIdleCarryLocked(
        self,
        a: Any,
        epoch: int,
        startSeq: int,
        publishDirect: bool,
        replayPublishAtNs: int,
        tWinEnd: float,
        tPubIdle: float,
        rcRight: int,
        snapMountEpoch: int,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
    ) -> bool:
        """Atomically publish idle-carry snapshot under publishLock (L7499-7530)."""
        with self.publishLock:
            if (
                self.solveEpoch.get() != epoch
                or (not self.enabled)
                or self.pausedForCalibration
                or self.pausedForTracking
            ):
                self.recordAbort(startSeq, epoch)
                return False
            dst = (
                self.publishSlots[self.nextPublishSlotIdx]
                if publishDirect
                else self.pendingReplayResult
            )
            self.populateIdleCarryResult(
                a,
                tWinEnd,
                tPubIdle,
                rcRight,
                snapMountEpoch,
                mode6T,
                hasLeftArm,
                hasRightArm,
                dst,
            )
            if publishDirect:
                self.liveResult = dst
                self.nextPublishSlotIdx = 1 - self.nextPublishSlotIdx
            else:
                self.pendingReplayEpoch = epoch
                self.pendingReplayPublishAtNs = replayPublishAtNs
                self.pendingReplayValid = True
            return True

    def commitFullSolvePriorsLocked(
        self,
        a: Any,
        epoch: int,
        startSeq: int,
        standUpdated: bool,
        useWarmStart: bool,
        calPriorDirty: bool,
        mountPassRan: bool,
        mountClearedInExit: bool,
        strapClearedInExit: bool,
        totalExitStrapFrames: int,
        tNextStartSess: float,
    ) -> bool:
        """Atomically commit full-solve exiting priors under arenaLock (L7532-7622)."""
        with self.arenaLock:
            if (
                self.solveEpoch.get() != epoch
                or (self.arena is not a)
                or self.isRingOverwritten(startSeq)
                or (not self.enabled)
                or self.pausedForCalibration
                or self.pausedForTracking
            ):
                self.recordAbort(startSeq, epoch)
                return False
            if standUpdated:
                self.causalStandHmdY = a.snapCausalStandHmdY
                self.causalStandCount = a.snapCausalStandCount
            if useWarmStart:
                if calPriorDirty:
                    self.calPriorRc[:CAL_PRIOR_HIST_CAP] = a.snapCalPriorRc[:CAL_PRIOR_HIST_CAP]
                    self.calPriorWriteIdx = a.snapCalPriorWriteIdx
                    self.calPriorLastSlot = a.snapCalPriorLastSlot
                    cal_len = CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL
                    self.calPriorEdgeYaw[:cal_len] = a.snapCalPriorEdgeYaw[:cal_len]
                    self.calPriorEdgeLocked[:cal_len] = a.snapCalPriorEdgeLocked[:cal_len]
                if self.yawCandValid:
                    self.yawPriorMu[:NUM_IMUS] = self.yawCandMu[:NUM_IMUS]
                    self.yawPriorL[:81] = self.yawCandL[:81]
                    self.yawPriorRc = self.yawCandRc
                    self.yawPriorTSec = self.yawCandTSec
                    self.yawPriorValid = True
                if mountPassRan:
                    if mountClearedInExit:
                        self.mountPriorC.fill(0.0)
                        self.mountPriorS.fill(0.0)
                        self.mountPriorF.fill(0.0)
                    for k in range(MOUNT_SLOTS):
                        if float(a.vec9G[k]) > 1e-6:
                            self.mountPriorC[k] += float(a.vec9E[k])
                            self.mountPriorS[k] += float(a.vec9F[k])
                            self.mountPriorF[k] += float(a.vec9G[k])
                if strapClearedInExit:
                    a.gPrior.fill(0.0)
                    a.rhsPrior.fill(0.0)
                if totalExitStrapFrames > 0:
                    a.gPrior[: NUM_EDGES_TOTAL * 36] += a.gExitNext[: NUM_EDGES_TOTAL * 36]
                    a.rhsPrior[: NUM_EDGES_TOTAL * 6] += a.rhsExitNext[: NUM_EDGES_TOTAL * 6]
                    self.strapPriorHasData = True
                elif strapClearedInExit:
                    self.strapPriorHasData = False
                if mountClearedInExit:
                    a.logPExitArm.fill(0.0)
                    a.armPriorValid.fill(False)
                    a.armPriorRc.fill(-1)
                    a.armPriorTSec.fill(0.0)
                    a.armDeffPrev.fill(0.0)
                for side in range(2):
                    if bool(a.armCandValid[side]):
                        src_off = LOCW_ARM_PRIOR_CAND + side * ARM_HMM_K
                        dst_off = side * ARM_HMM_K
                        a.logPExitArm[dst_off : dst_off + ARM_HMM_K] = a.gridLocW[
                            src_off : src_off + ARM_HMM_K
                        ]
                        a.armPriorValid[side] = True
                        a.armPriorRc[side] = int(a.armCandRc[side])
                        a.armPriorTSec[side] = float(a.armCandTSec[side])
                    if float(a.armCandDeff[side]) > 0.0:
                        a.armDeffPrev[side] = float(a.armCandDeff[side])
                if tNextStartSess > self.lastExitedTSec:
                    self.lastExitedTSec = tNextStartSess
            return True

    def publishFullSolveResultLocked(
        self,
        a: Any,
        epoch: int,
        startSeq: int,
        publishDirect: bool,
        replayPublishAtNs: int,
        nSegs: int,
        tWinEnd: float,
        lagS: float,
        snapMountEpoch: int,
        mode6T: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
        armMask: int,
        mBgOut: np.ndarray,
        mFishOut: np.ndarray,
    ) -> float:
        """Atomically publish solved result under publishLock (L7624-7659)."""
        with self.publishLock:
            if (
                self.solveEpoch.get() != epoch
                or (not self.enabled)
                or self.pausedForCalibration
                or self.pausedForTracking
            ):
                self.recordAbort(startSeq, epoch)
                return math.nan
            dst = (
                self.publishSlots[self.nextPublishSlotIdx]
                if publishDirect
                else self.pendingReplayResult
            )
            self.populatePublishedResult(
                a,
                nSegs,
                tWinEnd,
                lagS,
                snapMountEpoch,
                mode6T,
                hasLeftArm,
                hasRightArm,
                armMask,
                mBgOut,
                mFishOut,
                dst,
            )
            tPub = float(dst.tPubSec)
            if publishDirect:
                self.liveResult = dst
                self.nextPublishSlotIdx = 1 - self.nextPublishSlotIdx
            else:
                self.pendingReplayEpoch = epoch
                self.pendingReplayPublishAtNs = replayPublishAtNs
                self.pendingReplayValid = True
            return tPub

    # -------------------------------------------------------------------------
    # Master 10-step window solve orchestrator (L7661-8149)
    # -------------------------------------------------------------------------

    def executeWindowSolve(
        self,
        endSeq: int,
        tNowSec: float,
        epoch: int,
        paced: bool,
        lagS: float,
        publishDirect: bool,
        replayPublishAtNs: int = 0,
    ) -> bool:
        """Execute one full causal sliding-window solve (L7661-8149)."""
        a = self.snapshotPriorsForSolveLocked(epoch)
        if a is None:
            return False
        useWarmStart = bool(a.snapUseWarmStart)
        snapMountEpoch = int(a.snapMountEpoch)
        snapLastExitedTSec = float(a.snapLastExitedTSec)
        wallStartNs = time.monotonic_ns()
        if paced:
            self.pacer.beginPass(epoch)
        self._solveTrkCache = {}
        try:
            floorSeq = self.validFloorSeq.get()
            if endSeq <= floorSeq:
                return False
            minSeq = max(floorSeq, endSeq - MAX_WIN)
            tWinEnd = float(a.ringTSec[self.ringIdx(endSeq - 1)])
            tWinTarget = tWinEnd - WINDOW_S
            startSeq = minSeq
            if float(a.ringTSec[self.ringIdx(minSeq)]) < tWinTarget:
                lo = minSeq
                hi = endSeq - 1
                while lo < hi:
                    mid = lo + ((hi - lo) >> 1)
                    if float(a.ringTSec[self.ringIdx(mid)]) < tWinTarget:
                        lo = mid + 1
                    else:
                        hi = mid
                startSeq = lo
            nWin = int(endSeq - startSeq)
            if nWin < 25:
                return False
            self.curSolveEpoch = epoch
            self.curSolveStartSeq = startSeq
            self.curSolvePaced = paced
            if self.checkAbort(paced, epoch, startSeq):
                self.recordAbort(startSeq, epoch)
                return False

            tWinStart = float(a.ringTSec[self.ringIdx(startSeq)])
            tNextStartSess = max(0.0, tWinEnd + self.solveStrideS - WINDOW_S)
            lastRfl = int(a.ringFlags[self.ringIdx(endSeq - 1)])
            mode6T = (lastRfl & RFLAG_MODE_6T) != 0
            hasLeftArm = (lastRfl & RFLAG_HAS_L_ARM) != 0
            hasRightArm = (lastRfl & RFLAG_HAS_R_ARM) != 0

            # 1. Causal discontinuity padding (+-18 frames) & conservative upright candidate scan
            a.segFlags[:nWin] = 0
            padLoSeq = max(floorSeq, startSeq - DISCONT_PAD_FRAMES)
            if self.checkAbort(paced, epoch, startSeq):
                self.recordAbort(startSeq, epoch)
                return False
            pad_len = int(endSeq - padLoSeq)
            if pad_len > 0:
                pad_ridx = (np.arange(padLoSeq, endSeq, dtype=np.int64)) & RING_MASK
                discont_pos = np.flatnonzero((a.ringFlags[pad_ridx] & RFLAG_DISCONT) != 0)
                for idx_pos in discont_pos:
                    rel = int(padLoSeq + int(idx_pos) - startSeq)
                    lo = max(0, rel - DISCONT_PAD_FRAMES)
                    hi = min(nWin - 1, rel + DISCONT_PAD_FRAMES)
                    if lo <= hi:
                        a.segFlags[lo : hi + 1] |= SFLAG_BAD_GLOBAL

            if self.checkAbort(paced, epoch, startSeq):
                self.recordAbort(startSeq, epoch)
                return False

            # Vectorized per-window flag assembly & conservative upright stand-height scan
            win_ridx = (startSeq + np.arange(nWin, dtype=np.int64)) & RING_MASK
            rfl_arr = a.ringFlags[win_ridx]
            fl_arr = a.segFlags[:nWin].astype(np.int32) & 0xFF
            bad_base_mask = (rfl_arr & RFLAG_BAD_BASE) != 0
            fl_arr = np.where(bad_base_mask, fl_arr | SFLAG_BAD_GLOBAL, fl_arr)
            reqMask = 0x7D if mode6T else 0x7F
            allFresh = (rfl_arr & reqMask) == reqMask
            fl_arr = np.where(
                ((fl_arr & SFLAG_BAD_GLOBAL) == 0) & allFresh,
                fl_arr | SFLAG_ALL_VALID,
                fl_arr,
            )
            tFrame_arr = a.ringTSec[win_ridx]
            exit_mask = (tFrame_arr >= snapLastExitedTSec) & (tFrame_arr < tNextStartSess)
            fl_arr = np.where(exit_mask, fl_arr | SFLAG_EXIT_SLICE, fl_arr)
            a.segFlags[:nWin] = fl_arr.astype(a.segFlags.dtype)

            q3_view = a.ringImuQ3.reshape(RING_CAP, NUM_IMUS, 3)
            py_arr = a.ringHmdPos[win_ridx * 3 + 1].astype(np.float64)

            hp_qx = q3_view[win_ridx, 0, 0].astype(np.float64)
            hp_qz = q3_view[win_ridx, 0, 2].astype(np.float64)
            hpY_arr = 1.0 - 2.0 * (hp_qx * hp_qx + hp_qz * hp_qz)

            ch_qx = q3_view[win_ridx, 2, 0].astype(np.float64)
            ch_qz = q3_view[win_ridx, 2, 2].astype(np.float64)
            chY_arr = 1.0 - 2.0 * (ch_qx * ch_qx + ch_qz * ch_qz)

            tl_qx = q3_view[win_ridx, 3, 0].astype(np.float64)
            tl_qz = q3_view[win_ridx, 3, 2].astype(np.float64)
            tlY_arr = 1.0 - 2.0 * (tl_qx * tl_qx + tl_qz * tl_qz)

            tr_qx = q3_view[win_ridx, 4, 0].astype(np.float64)
            tr_qz = q3_view[win_ridx, 4, 2].astype(np.float64)
            trY_arr = 1.0 - 2.0 * (tr_qx * tr_qx + tr_qz * tr_qz)

            stand_mask = (
                (~bad_base_mask)
                & ((rfl_arr & RFLAG_NAT_OK) != 0)
                & (py_arr > 0.85)
                & (hpY_arr > 0.72)
                & (chY_arr > 0.72)
                & (tlY_arr > 0.70)
                & (trY_arr > 0.70)
            )
            standN = int(np.count_nonzero(stand_mask))
            standUpdated = False
            if standN >= 25:
                standSum = float(np.sum(py_arr[stand_mask], dtype=np.float64))
                estY = max(0.85, standSum / standN)
                a.snapCausalStandHmdY = (
                    estY
                    if a.snapCausalStandCount == 0
                    else (0.7 * a.snapCausalStandHmdY + 0.3 * estY)
                )
                a.snapCausalStandCount += 1
                standUpdated = True
            standY = max(0.85, float(a.snapCausalStandHmdY))

            if self.checkAbort(paced, epoch, startSeq):
                self.recordAbort(startSeq, epoch)
                return False

            up_cand_mask = (
                ((fl_arr & SFLAG_BAD_GLOBAL) == 0)
                & (hpY_arr > 0.50)
                & (chY_arr > 0.50)
                & (py_arr > 0.65 * standY)
            )
            upCandCount = int(np.count_nonzero(up_cand_mask))

            # 2. Segment splitting on rc transitions (capped at MAX_SEGS = 8)
            nSegs = self.splitWindowSegments(a, startSeq, nWin)
            if nSegs <= 0:
                self.recordAbort(startSeq, epoch)
                return False
            rcRight = int(a.segRc[nSegs - 1])
            mountClearedInWin = False
            mountClearedInExit = False
            for s in range(nSegs):
                rst_code = int(a.segRstType[s])
                isMountRst = bool(a.segAtRcStart[s]) and (
                    rst_code == _RST_MOUNTING
                    or rst_code == _RST_MOUNTING_ONLY
                    or rst_code == _RST_FULL
                )
                if isMountRst:
                    mountClearedInWin = True
                    if float(a.segTSess0[s]) < tNextStartSess:
                        mountClearedInExit = True

            # 3. Fast idle / non-upright skip (< 0.1 ms, analytical Q_dead Markov carry)
            if upCandCount < 25:
                if mountClearedInWin:
                    a.snapMountPriorC.fill(0.0)
                    a.snapMountPriorS.fill(0.0)
                    a.snapMountPriorF.fill(0.0)
                tPubIdle = max(tWinStart, tWinEnd - max(0.0, lagS))
                hasIdleCarry = (
                    nSegs == 1
                    and useWarmStart
                    and bool(a.snapYawPriorValid)
                    and int(a.snapYawPriorRc) == rcRight
                )
                idleYawAdv = False
                if hasIdleCarry:
                    dtPub = max(0.0, tPubIdle - float(a.snapYawPriorTSec))
                    a.vec9B[:NUM_IMUS] = Q_DEAD_VAR * dtPub
                    self.woodburyInfoPredict9x9(
                        a.snapYawPriorL, a.vec9B, a.mat9F, a.mat9C, a.mat9D, a.mat9E
                    )
                    self.marginalVar9x9(a.mat9F, 0, a.vec9C, a.mat9B, a.mat9C, a.vec9D)
                    if tNextStartSess > float(a.snapYawPriorTSec):
                        dtAdv = tNextStartSess - float(a.snapYawPriorTSec)
                        a.vec9B[:NUM_IMUS] = Q_DEAD_VAR * dtAdv
                        self.woodburyInfoPredict9x9(
                            a.snapYawPriorL, a.vec9B, a.mat9H, a.mat9C, a.mat9D, a.mat9E
                        )
                        idleYawAdv = True
                hook = self.onBeforePriorCommitForTest
                if hook is not None:
                    hook()
                if not self.commitIdlePriorsLocked(
                    a, epoch, startSeq, standUpdated, mountClearedInWin, idleYawAdv, tNextStartSess
                ):
                    return False
                if hasIdleCarry:
                    if not self.publishIdleCarryLocked(
                        a,
                        epoch,
                        startSeq,
                        publishDirect,
                        replayPublishAtNs,
                        tWinEnd,
                        tPubIdle,
                        rcRight,
                        snapMountEpoch,
                        mode6T,
                        hasLeftArm,
                        hasRightArm,
                    ):
                        return False
                    publishedIdle = True
                else:
                    publishedIdle = False
                self.solvesSkippedIdle += 1
                self.finishTelemetry(wallStartNs, paced, tWinEnd, tPubIdle, 0, 0, 0, 0, 0, 0)
                return publishedIdle

            # 4. Posture classification (7-slot zp4 up-vector quantized to segUpY7 + propped_lie)
            if not self.classifyWindowPosture(a, startSeq, nWin, nSegs, standY, epoch, paced):
                self.recordAbort(startSeq, epoch)
                return False

            # 5. Assign contiguous 0.5 s grid slices across all segments inside MAX_GRID = 610
            gridCursor = 0
            for s in range(nSegs):
                nSeg = int(a.segEndIdx[s]) - int(a.segStartIdx[s])
                durS = max(0.0, float(a.segTSess1[s]) - float(a.segTSess0[s]))
                rawM = (
                    0
                    if nSeg < 10
                    else max(
                        1,
                        int((max(GRID_STEP_S, durS) - 0.5 * GRID_STEP_S) / GRID_STEP_S) + 1,
                    )
                )
                mLen = min(rawM, MAX_GRID - gridCursor)
                a.segGridOff[s] = gridCursor
                a.segGridLen[s] = mLen
                a.segValid[s] = (nSeg >= 10) and (mLen > 0)
                if mLen == 1 and durS < GRID_STEP_S:
                    a.gridTG[gridCursor] = 0.5 * durS
                elif mLen > 0:
                    a.gridTG[gridCursor : gridCursor + mLen] = (
                        0.5 + np.arange(mLen, dtype=np.float64)
                    ) * GRID_STEP_S
                gridCursor += mLen

            # 6. Initialize intra-window exiting accumulators & solve-local candidates
            #    (a.gRun / a.rhsRun were already snapshotted atomically under arenaLock)
            a.gExitNext.fill(0.0)
            a.rhsExitNext.fill(0.0)
            self.yawCandValid = False
            self.yawCandRc = -1
            self.yawCandSeg = -1
            self.yawCandTSec = -1e9
            calPriorDirty = False
            strapClearedInExit = False
            totalExitStrapFrames = 0
            totalSlips = 0
            totalBumps = 0
            segsSolved = 0
            a.segSlipFound.fill(False)

            # 7. Per-segment Pass 0 + Pass 1 strap + spatial FG + single-seg FB + slip/bump detection
            for s in range(nSegs):
                rst_code = int(a.segRstType[s])
                at_start = bool(a.segAtRcStart[s])
                isMountRst = at_start and (
                    rst_code == _RST_MOUNTING
                    or rst_code == _RST_MOUNTING_ONLY
                    or rst_code == _RST_FULL
                )
                if isMountRst:
                    a.gRun.fill(0.0)
                    a.rhsRun.fill(0.0)
                    if float(a.segTSess0[s]) < tNextStartSess:
                        strapClearedInExit = True
                        a.gExitNext.fill(0.0)
                        a.rhsExitNext.fill(0.0)
                if not bool(a.segValid[s]):
                    continue
                mOff = int(a.segGridOff[s])
                mLen = int(a.segGridLen[s])
                isResetAnchor = at_start and (
                    rst_code == _RST_MOUNTING
                    or rst_code == _RST_FULL
                    or rst_code == _RST_YAW
                )
                useYawPrior = (
                    useWarmStart
                    and s == 0
                    and bool(a.snapYawPriorValid)
                    and int(a.snapYawPriorRc) == int(a.segRc[s])
                    and (not isResetAnchor)
                )
                useStrapPrior = useWarmStart and self.hasNonZeroGram(a.gRun)

                # Restore persistent per-rc cal_edge_yaw warm-start prior from 8-slot snapshot table.
                # Apply post-reset stance debias ONLY on segments anchored by an actual
                # FULL/MOUNTING/YAW reset (never on mid-session START rc=0 where initial offset
                # may be pre-existing drift).
                hasCalPriorForSeg = False
                if self.useCalDebias and useWarmStart and (not isResetAnchor):
                    calSlot = self.findCalPriorSlot(a.snapCalPriorRc, int(a.segRc[s]))
                else:
                    calSlot = -1
                if calSlot >= 0:
                    cOff = calSlot * NUM_EDGES_TOTAL
                    for e in range(NUM_EDGES_TOTAL):
                        if (
                            self.isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)
                            and bool(a.snapCalPriorEdgeLocked[cOff + e])
                        ):
                            hasCalPriorForSeg = True
                            break
                if hasCalPriorForSeg:
                    cOff = calSlot * NUM_EDGES_TOTAL
                    for e in range(NUM_EDGES_TOTAL):
                        if self.isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm):
                            a.calEdgeYaw[e] = a.snapCalPriorEdgeYaw[cOff + e]
                            a.calEdgeLocked[e] = bool(a.snapCalPriorEdgeLocked[cOff + e])
                        else:
                            a.calEdgeYaw[e] = 0.0
                            a.calEdgeLocked[e] = False
                else:
                    a.calEdgeYaw.fill(0.0)
                    a.calEdgeLocked.fill(False)
                applyCalForSeg = self.useCalDebias and (isResetAnchor or hasCalPriorForSeg)
                recomputeCal = applyCalForSeg and (not hasCalPriorForSeg)

                # Pass 0: unaligned strap -> spatial FG -> FB pre-alignment
                if (
                    self.runEdgeGroupsForPass(
                        a,
                        s,
                        0,
                        useStrapPrior,
                        False,
                        False,
                        False,
                        mode6T,
                        hasLeftArm,
                        hasRightArm,
                        epoch,
                        paced,
                        startSeq,
                    )
                    < 0
                ):
                    self.recordAbort(startSeq, epoch)
                    return False
                for lm in range(mLen):
                    if self.checkAbortNow(paced, epoch, startSeq):
                        self.recordAbort(startSeq, epoch)
                        return False
                    self.solveSpatialFactorGraph(
                        a,
                        mOff + lm,
                        False,
                        False,
                        mode6T,
                        hasLeftArm,
                        hasRightArm,
                    )
                self.buildBaseQStepsForSeg(a, mOff, mLen)
                self.runFbPassesSingleSeg(
                    a,
                    s,
                    isResetAnchor,
                    useYawPrior,
                    False,
                    False,
                    tNextStartSess,
                )
                if self.checkAbortNow(paced, epoch, startSeq):
                    self.recordAbort(startSeq, epoch)
                    return False

                # Pass 1: aligned strap + exiting Gram + spatial FG + Pass 1/2 FB with slip/bump Q_adapt
                accumExit = useWarmStart and (tNextStartSess > tWinStart + 1e-6)
                exF = self.runEdgeGroupsForPass(
                    a,
                    s,
                    1,
                    useStrapPrior,
                    accumExit,
                    applyCalForSeg,
                    recomputeCal,
                    mode6T,
                    hasLeftArm,
                    hasRightArm,
                    epoch,
                    paced,
                    startSeq,
                )
                if exF < 0:
                    self.recordAbort(startSeq, epoch)
                    return False
                totalExitStrapFrames += exF
                if applyCalForSeg and useWarmStart and recomputeCal:
                    anyLocked = False
                    for e in range(NUM_EDGES_TOTAL):
                        if (
                            self.isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)
                            and bool(a.calEdgeLocked[e])
                        ):
                            anyLocked = True
                            break
                    if anyLocked:
                        self.putCalPriorInSnap(a, int(a.segRc[s]), a.calEdgeYaw, a.calEdgeLocked)
                        calPriorDirty = True
                calArmL = hasLeftArm and applyCalForSeg and bool(a.calEdgeLocked[6])
                calArmR = hasRightArm and applyCalForSeg and bool(a.calEdgeLocked[7])
                for lm in range(mLen):
                    if self.checkAbortNow(paced, epoch, startSeq):
                        self.recordAbort(startSeq, epoch)
                        return False
                    self.solveSpatialFactorGraph(
                        a,
                        mOff + lm,
                        calArmL,
                        calArmR,
                        mode6T,
                        hasLeftArm,
                        hasRightArm,
                    )
                self.buildBaseQStepsForSeg(a, mOff, mLen)
                self.runFbPassesSingleSeg(
                    a,
                    s,
                    isResetAnchor,
                    useYawPrior,
                    True,
                    False,
                    tNextStartSess,
                )
                if self.checkAbortNow(paced, epoch, startSeq):
                    self.recordAbort(startSeq, epoch)
                    return False
                sbPack = self.detectSlipsAndBumpsAndInflateQ(a, mOff, mLen, calArmL, calArmR, mode6T)
                nSlipsSeg = sbPack >> 16
                nBumpsSeg = sbPack & 0xFFFF
                totalSlips += nSlipsSeg
                totalBumps += nBumpsSeg
                if nSlipsSeg > 0 or nBumpsSeg > 0:
                    self.runFbPassesSingleSeg(
                        a,
                        s,
                        isResetAnchor,
                        useYawPrior,
                        False,
                        useWarmStart,
                        tNextStartSess,
                    )
                else:
                    self.runBackwardFuseOnlyForSeg(a, s, useWarmStart, tNextStartSess)
                if self.checkAbortNow(paced, epoch, startSeq):
                    self.recordAbort(startSeq, epoch)
                    return False
                self.recomputeObsStateForSeg(a, mOff, mLen)
                # Accumulate intra-window strap Gram forward across pure-yaw segments (inactive edges stay 0)
                for e in range(NUM_EDGES_TOTAL):
                    if not self.isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm):
                        continue
                    gOff = e * 36
                    a.gRun[gOff : gOff + 36] += a.gDataSeg[gOff : gOff + 36]
                    rOff = e * 6
                    a.rhsRun[rOff : rOff + 6] += a.rhsDataSeg[rOff : rOff + 6]
                segsSolved += 1
            if segsSolved == 0:
                return False

            # 8. Reference v3 Fix A: Multi-segment pure-yaw reset chain smoothing (when useCalDebias is disabled)
            yawChainsSmoothed = 0
            if not self.useCalDebias:
                sHead = 0
                while sHead < nSegs:
                    cid = int(a.chainId[sHead])
                    sTail = sHead + 1
                    while sTail < nSegs and int(a.chainId[sTail]) == cid:
                        sTail += 1
                    if sTail - sHead >= 2:
                        self.smoothPureYawChainFixA(a, sHead, sTail, tNextStartSess, useWarmStart)
                        if self.checkAbortNow(paced, epoch, startSeq):
                            self.recordAbort(startSeq, epoch)
                            return False
                        yawChainsSmoothed += 1
                    sHead = sTail

            # 9. Mounting Pass on latest mounting epoch (Cue A + Cue C + Cue B + Fisher prior; NO knee-hinge!)
            #    Runs BEFORE Step 10 so VR controller arm shoulder geometry p_sh uses post-mount CHEST.
            epSegStart = nSegs - 1
            while epSegStart > 0:
                rst_code = int(a.segRstType[epSegStart])
                isMr = bool(a.segAtRcStart[epSegStart]) and (
                    rst_code == _RST_MOUNTING
                    or rst_code == _RST_MOUNTING_ONLY
                    or rst_code == _RST_FULL
                )
                if isMr:
                    break
                epSegStart -= 1
            mBgOut = a.vec9I
            mFishOut = a.vec9J
            mountPassRes = self.runMountingPassForLatestEpoch(
                a,
                epSegStart,
                nSegs,
                startSeq,
                tNextStartSess,
                mountClearedInWin,
                useWarmStart,
                mode6T,
                standY,
                epoch,
                paced,
                mBgOut,
                mFishOut,
            )
            if mountPassRes < 0:
                self.recordAbort(startSeq, epoch)
                return False
            mountPassRan = mountPassRes > 0

            # 10. Reference v3.1 Fix B: Guarded 1D circular-HMM VR controller arm closure (diagonal slots 7..8 only)
            armMask = self.runArmControllerHmmV31(
                a,
                epSegStart,
                nSegs,
                startSeq,
                tWinEnd,
                lagS,
                tNextStartSess,
                useWarmStart,
                hasLeftArm,
                hasRightArm,
                mBgOut,
                mFishOut,
                epoch,
                paced,
            )
            if armMask < 0:
                self.recordAbort(startSeq, epoch)
                return False

            # 11. Precompute final edge minEig outside locks so publishLock stays strictly O(1) arraycopy
            for e in range(NUM_EDGES_TOTAL):
                if self.checkAbortNow(paced, epoch, startSeq):
                    self.recordAbort(startSeq, epoch)
                    return False
                if self.isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm):
                    a.segMinEig[e] = self.cyclicJacobi6x6Eigenvalues(
                        a.gRun, e * 36, a.vec6C, a.mat6B
                    )
                else:
                    a.segMinEig[e] = 0.0

            # 12. Final overwrite/epoch guard BEFORE atomic commit + publish
            if self.checkAbortNow(paced, epoch, startSeq):
                self.recordAbort(startSeq, epoch)
                return False
            hook = self.onBeforePriorCommitForTest
            if hook is not None:
                hook()

            # 13a. Atomic persistent prior commit under arenaLock (re-checking epoch, arena, ring & control state)
            if not self.commitFullSolvePriorsLocked(
                a,
                epoch,
                startSeq,
                standUpdated,
                useWarmStart,
                calPriorDirty,
                mountPassRan,
                mountClearedInExit,
                strapClearedInExit,
                totalExitStrapFrames,
                tNextStartSess,
            ):
                return False

            # 13b. Atomic publication under publishLock (no lock nesting with arenaLock)
            publishedTPubSec = self.publishFullSolveResultLocked(
                a,
                epoch,
                startSeq,
                publishDirect,
                replayPublishAtNs,
                nSegs,
                tWinEnd,
                lagS,
                snapMountEpoch,
                mode6T,
                hasLeftArm,
                hasRightArm,
                armMask,
                mBgOut,
                mFishOut,
            )
            if not math.isfinite(publishedTPubSec):
                return False
            self.solvesCompleted += 1
            self.finishTelemetry(
                wallStartNs,
                paced,
                tWinEnd,
                publishedTPubSec,
                segsSolved,
                yawChainsSmoothed,
                armMask,
                totalSlips,
                totalBumps,
                totalExitStrapFrames,
            )
            return True
        finally:
            self._solveTrkCache = None
            if paced:
                self.pacer.endPass()

    # -------------------------------------------------------------------------
    # Segment splitting & posture classification (L8151-8294)
    # -------------------------------------------------------------------------

    def splitWindowSegments(self, a: Any, startSeq: int, nWin: int) -> int:
        """Split window into contiguous rc segments capped at MAX_SEGS=8 (L8151-8206)."""
        win_ridx = (startSeq + np.arange(nWin, dtype=np.int64)) & RING_MASK
        rc_win = a.ringRc[win_ridx]
        nSegs = 0
        s0 = 0
        while s0 < nWin and nSegs < MAX_SEGS:
            if self.checkAbortActiveNow():
                return 0
            rcVal = int(rc_win[s0])
            if s0 + 1 < nWin:
                diff_pos = np.flatnonzero(rc_win[s0 + 1 :] != rcVal)
                s1 = (s0 + 1 + int(diff_pos[0])) if diff_pos.size > 0 else nWin
            else:
                s1 = nWin
            # If we hit MAX_SEGS - 1, merge remaining frames into the last segment boundary
            if nSegs == MAX_SEGS - 1:
                s1 = nWin
            a.segStartIdx[nSegs] = s0
            a.segEndIdx[nSegs] = s1
            a.segRc[nSegs] = rcVal
            t0 = float(a.ringTSec[self.ringIdx(startSeq + s0)])
            t1 = float(a.ringTSec[self.ringIdx(startSeq + s1 - 1)])
            a.segTSess0[nSegs] = t0
            a.segTSess1[nSegs] = t1
            a.segDtMed[nSegs] = self.estimateSegDtMed(a, startSeq + s0, s1 - s0)

            # Match ResetEventRing for reset type, exact Delta_hw, and atRcStart
            rType = _RST_START
            atStart = False
            dhwOff = nSegs * NUM_IMUS
            a.chainDhw[dhwOff : dhwOff + NUM_IMUS] = 0.0
            a.chainLDiff[dhwOff : dhwOff + NUM_IMUS] = 0.0
            wr = int(self.resetRingWriteIdx)
            maxWr = RESET_RING_CAP if wr >= RESET_RING_CAP else max(0, wr)
            cnt = min(int(self.resetRingCount), maxWr)
            for ri in range(cnt):
                slot = (wr - 1 - ri) & (RESET_RING_CAP - 1)
                if int(a.rstRcNew[slot]) == rcVal:
                    rType = int(a.rstType[slot])
                    atStart = abs(t0 - float(a.rstTSec[slot])) <= 3.0
                    src = slot * NUM_IMUS
                    a.chainDhw[dhwOff : dhwOff + NUM_IMUS] = a.rstDeltaHw[src : src + NUM_IMUS]
                    a.chainLDiff[dhwOff : dhwOff + NUM_IMUS] = a.rstLDiff[src : src + NUM_IMUS]
                    break
            a.segRstType[nSegs] = rType
            a.segAtRcStart[nSegs] = atStart
            isYawCont = (nSegs > 0) and (rType == _RST_YAW) and atStart
            a.chainId[nSegs] = int(a.chainId[nSegs - 1]) if isYawCont else nSegs
            nSegs += 1
            s0 = s1
        return nSegs

    def classifyWindowPosture(
        self,
        a: Any,
        startSeq: int,
        nWin: int,
        nSegs: int,
        standYFallback: float,
        epoch: int,
        paced: bool,
    ) -> bool:
        """Filter 7-slot up-vectors (zp4) and classify upright/sit/kneel/lie flags (L8208-8294)."""
        tau4 = 1.0 / (2.0 * math.pi * 4.0)
        q3_view = a.ringImuQ3.reshape(RING_CAP, NUM_IMUS, 3)
        up7_view = a.segUpY7.reshape(MAX_WIN, MOUNT_SLOTS)
        for s in range(nSegs):
            segOff = int(a.segStartIdx[s])
            nSeg = int(a.segEndIdx[s]) - segOff
            if nSeg < 4:
                continue
            segSeq0 = startSeq + segOff
            dtMed = float(a.segDtMed[s])
            seg_ridx = (segSeq0 + np.arange(nSeg, dtype=np.int64)) & RING_MASK
            for k in range(MOUNT_SLOTS):
                if self.checkAbort(paced, epoch, startSeq):
                    return False
                qx = q3_view[seg_ridx, k, 0].astype(np.float64)
                qz = q3_view[seg_ridx, k, 2].astype(np.float64)
                a.filtFwd[:nSeg] = 1.0 - 2.0 * (qx * qx + qz * qz)
                if not self.zpFiltFilt1ChPaced(
                    a, segSeq0, nSeg, dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq
                ):
                    return False
                if self.checkAbort(paced, epoch, startSeq):
                    return False
                qv = np.floor(np.clip(a.filtFwd[:nSeg], -1.0, 1.0) * 32767.0 + 0.5)
                up7_view[segOff : segOff + nSeg, k] = np.clip(qv, -32767.0, 32767.0).astype(np.int16)

            # Estimate segment standHmdY (80th pct on upright_leg frames, else causalStandHmdY)
            if self.checkAbort(paced, epoch, startSeq):
                return False
            st = max(1, (nSeg + SORT_BUF_CAP - 1) // SORT_BUF_CAP)
            samp_offsets = np.arange(0, nSeg, st, dtype=np.int64)
            u_samp = up7_view[segOff + samp_offsets]
            cy = u_samp[:, 2] * INV_I16
            tl = u_samp[:, 3] * INV_I16
            tr = u_samp[:, 4] * INV_I16
            sl = u_samp[:, 5] * INV_I16
            sr = u_samp[:, 6] * INV_I16
            up_leg_mask = (cy > 0.72) & (tl > 0.70) & (tr > 0.70) & (sl > 0.70) & (sr > 0.70)
            sel_offsets = samp_offsets[up_leg_mask]
            nUpLeg = min(int(sel_offsets.size), SORT_BUF_CAP)
            if nUpLeg > 0:
                sel_ridx = (segSeq0 + sel_offsets[:nUpLeg]) & RING_MASK
                a.sortBuf[:nUpLeg] = a.ringHmdPos[sel_ridx * 3 + 1].astype(np.float64)
            if nUpLeg >= 10:
                IkMath.sortInPlace(a.sortBuf, nUpLeg)
                segStandY = max(0.80, float(IkMath.percentileSorted(a.sortBuf, nUpLeg, 80.0)))
            else:
                # Never fall back to a lying/sitting window's own 95th percentile height;
                # use causalStandHmdY fallback.
                segStandY = max(0.85, standYFallback)

            if self.checkAbort(paced, epoch, startSeq):
                return False
            invSy = 1.0 / max(segStandY, 0.80)
            u_seg = up7_view[segOff : segOff + nSeg]
            hpY = u_seg[:, 0] * INV_I16
            waY = u_seg[:, 1] * INV_I16
            chY = u_seg[:, 2] * INV_I16
            tlY = u_seg[:, 3] * INV_I16
            trY = u_seg[:, 4] * INV_I16
            slY = u_seg[:, 5] * INV_I16
            srY = u_seg[:, 6] * INV_I16
            phY = a.ringHmdPos[seg_ridx * 3 + 1].astype(np.float64)
            hRel = phY * invSy
            dropM = segStandY - phY
            shMax = np.maximum(slY, srY)
            baseLie = (chY < 0.45) & (hRel < 0.70)
            proppedLie = baseLie | (
                (dropM >= 0.85)
                & (hpY < 0.45)
                & ((tlY < 0.50) | (trY < 0.50) | (shMax < 0.55) | (chY < 0.88))
            )
            isLie = proppedLie
            isKneel = (~isLie) & (slY < 0.35) & (srY < 0.35) & ((tlY > 0.50) | (trY > 0.50))
            isSit = (~isLie) & (~isKneel) & (tlY < 0.40) & (trY < 0.40) & (hRel < 0.88)
            isUp = (~isLie) & (~isKneel) & (~isSit) & (chY > 0.60) & (waY > 0.60) & (hRel > 0.75)

            fl = a.segFlags[segOff : segOff + nSeg].astype(np.int32) & 0xFF
            fl = np.where(isLie, fl | SFLAG_LIE, fl)
            fl = np.where(isKneel, fl | SFLAG_KNEEL, fl)
            fl = np.where(isSit, fl | SFLAG_SIT, fl)
            fl = np.where(isUp & ((fl & SFLAG_ALL_VALID) != 0), fl | SFLAG_UPRIGHT_ACT, fl)
            a.segFlags[segOff : segOff + nSeg] = fl.astype(a.segFlags.dtype)
        return True

    # -------------------------------------------------------------------------
    # 9x9 S^1 Markov FB smoothing, prior capture, slip/bump Q inflation (L8296-8609)
    # -------------------------------------------------------------------------

    def buildBaseQStepsForSeg(self, a: Any, mOff: int, mLen: int) -> None:
        """Build base diagonal Markov process-noise steps GV_QDIAG for one segment (L8296-8306)."""
        nSteps = max(0, mLen - 1)
        if nSteps <= 0:
            return
        dtM = np.maximum(0.0, a.gridTG[mOff + 1 : mOff + mLen] - a.gridTG[mOff : mOff + nSteps])
        byte_2d = a.gridByte.reshape(MAX_GRID, GRID_BYTE_STRIDE)
        act = (byte_2d[mOff : mOff + nSteps, GB_WIN_ACT] != 0) | (
            byte_2d[mOff + 1 : mOff + mLen, GB_WIN_ACT] != 0
        )
        qv = np.where(act, Q_ACT_VAR, Q_DEAD_VAR) * dtM
        vec_2d = a.gridVec64.reshape(MAX_GRID, GRID_VEC64_STRIDE)
        vec_2d[mOff : mOff + nSteps, GV_QDIAG : GV_QDIAG + NUM_IMUS] = qv[:, np.newaxis]

    def captureForwardExitYawPriorCandidate(
        self, a: Any, segIdx: int, tNextStartSess: float
    ) -> None:
        """Capture strictly forward-only exiting yaw prior candidate before backward overwrite (L8308-8325)."""
        if not bool(a.segValid[segIdx]):
            return
        mOff = int(a.segGridOff[segIdx])
        mLen = int(a.segGridLen[segIdx])
        tSeg0 = float(a.segTSess0[segIdx])
        segRcVal = int(a.segRc[segIdx])
        for lm in range(mLen):
            gm = mOff + lm
            tSessG = tSeg0 + float(a.gridTG[gm])
            if tSessG < tNextStartSess and ((not self.yawCandValid) or tSessG >= self.yawCandTSec):
                vOff = gm * GRID_VEC64_STRIDE + GV_MUF
                self.yawCandMu[:NUM_IMUS] = a.gridVec64[vOff : vOff + NUM_IMUS]
                self.unpackSym9(a.gridLf, gm * GRID_LF_STRIDE, self.yawCandL)
                self.yawCandRc = segRcVal
                self.yawCandSeg = segIdx
                self.yawCandTSec = tSessG
                self.yawCandValid = True

    def runBackwardFuseOnlyForSeg(
        self,
        a: Any,
        segIdx: int,
        captureExitPrior: bool,
        tNextStartSess: float,
    ) -> None:
        """Run backward-only fusion pass reusing forward gridLf/GV_MUF (L8327-8360)."""
        mOff = int(a.segGridOff[segIdx])
        mLen = int(a.segGridLen[segIdx])
        if captureExitPrior:
            self.captureForwardExitYawPriorCandidate(a, segIdx, tNextStartSess)
        curMu = a.vec9A
        curL = a.mat9A
        curMu.fill(0.0)
        curL.fill(0.0)
        for lm in range(mLen - 1, -1, -1):
            if self.checkAbortActiveNow():
                return
            gm = mOff + lm
            if lm < mLen - 1:
                qOff = gm * GRID_VEC64_STRIDE + GV_QDIAG
                a.vec9B[:NUM_IMUS] = a.gridVec64[qOff : qOff + NUM_IMUS]
                self.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
                curL[:81] = a.mat9B[:81]
            self.unpackSym9(a.gridLf, gm * GRID_LF_STRIDE, a.mat9G)
            self.fusePairToGrid(
                a,
                gm,
                a.gridVec64,
                gm * GRID_VEC64_STRIDE + GV_MUF,
                a.mat9G,
                curMu,
                curL,
                True,
            )
            if int(a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT]) != 0:
                self.reconstructLocPrecision9x9(a, gm, a.mat9F)
                self.assimilateInfoLinear9x9(
                    curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a
                )

    def runFbPassesSingleSeg(
        self,
        a: Any,
        segIdx: int,
        isResetAnchor: bool,
        useYawPrior: bool,
        saveDiag: bool,
        captureExitPrior: bool,
        tNextStartSess: float,
    ) -> None:
        """Run 9x9 circular S^1 forward-backward smoother for one segment (L8362-8454)."""
        mOff = int(a.segGridOff[segIdx])
        mLen = int(a.segGridLen[segIdx])
        curMu = a.vec9A
        curL = a.mat9A
        if useYawPrior:
            curMu[:NUM_IMUS] = a.snapYawPriorMu[:NUM_IMUS]
            curL[:81] = a.snapYawPriorL[:81]
            dtGap = max(0.25, float(a.segTSess0[segIdx]) + 0.25 - float(a.snapYawPriorTSec))
            a.vec9B[:NUM_IMUS] = Q_DEAD_VAR * dtGap
            self.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
            curL[:81] = a.mat9B[:81]
        else:
            curMu.fill(0.0)
            self.fillResetPriorDiag(curL, isResetAnchor)

        # Forward pass: stores (muF, L_f) in gridVec64 & gridLf
        for lm in range(mLen):
            if self.checkAbortActiveNow():
                return
            gm = mOff + lm
            if lm > 0:
                qOff = (gm - 1) * GRID_VEC64_STRIDE + GV_QDIAG
                a.vec9B[:NUM_IMUS] = a.gridVec64[qOff : qOff + NUM_IMUS]
                self.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
                curL[:81] = a.mat9B[:81]
            if saveDiag:
                dOff = gm * GRID_DIAG32_STRIDE
                self.marginalVar9x9(curL, 0, a.vec9C, a.mat9B, a.mat9C, a.vec9D)
                for k in range(NUM_IMUS):
                    a.gridDiag32[dOff + GD_MUFP + k] = curMu[k]
                    a.gridDiag32[dOff + GD_PFD + k] = a.vec9C[k]
                    a.gridDiag32[dOff + GD_LFPD + k] = curL[k * 9 + k]
            if int(a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT]) != 0:
                self.reconstructLocPrecision9x9(a, gm, a.mat9F)
                self.assimilateInfoLinear9x9(
                    curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a
                )
            vOff = gm * GRID_VEC64_STRIDE + GV_MUF
            a.gridVec64[vOff : vOff + NUM_IMUS] = curMu[:NUM_IMUS]
            self.packSym9(curL, a.gridLf, gm * GRID_LF_STRIDE)

        # Capture strictly forward-only exiting prior BEFORE backward pass overwrites gridLf with smoothed Ls!
        if captureExitPrior:
            self.captureForwardExitYawPriorCandidate(a, segIdx, tNextStartSess)

        # Backward pass + immediate fusion into GV_THSM & GD_SIGSM (zero extra L_b/L_bp arrays!)
        curMu.fill(0.0)
        curL.fill(0.0)
        for lm in range(mLen - 1, -1, -1):
            if self.checkAbortActiveNow():
                return
            gm = mOff + lm
            if lm < mLen - 1:
                qOff = gm * GRID_VEC64_STRIDE + GV_QDIAG
                a.vec9B[:NUM_IMUS] = a.gridVec64[qOff : qOff + NUM_IMUS]
                self.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
                curL[:81] = a.mat9B[:81]
            if saveDiag:
                dOff = gm * GRID_DIAG32_STRIDE
                self.marginalVar9x9(curL, 0, a.vec9C, a.mat9B, a.mat9C, a.vec9D)
                for k in range(NUM_IMUS):
                    a.gridDiag32[dOff + GD_MUBP + k] = curMu[k]
                    a.gridDiag32[dOff + GD_PBD + k] = a.vec9C[k]
                    a.gridDiag32[dOff + GD_LBPD + k] = curL[k * 9 + k]
            # Fuse forward posterior (gridLf[gm], GV_MUF) with backward predictive (curL, curMu)
            self.unpackSym9(a.gridLf, gm * GRID_LF_STRIDE, a.mat9G)
            self.fusePairToGrid(
                a,
                gm,
                a.gridVec64,
                gm * GRID_VEC64_STRIDE + GV_MUF,
                a.mat9G,
                curMu,
                curL,
                not saveDiag,
            )
            if int(a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT]) != 0:
                self.reconstructLocPrecision9x9(a, gm, a.mat9F)
                self.assimilateInfoLinear9x9(
                    curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a
                )

    def detectSlipsAndBumpsAndInflateQ(
        self,
        a: Any,
        mOff: int,
        mLen: int,
        calArmL: bool,
        calArmR: bool,
        mode6T: bool,
    ) -> int:
        """Detect strap slips and transient bumps, inflating GV_QDIAG in place (L8456-8609)."""
        if mLen < 6:
            return 0
        kSep = max(1, _round_to_int(WIN_HALF_S / GRID_STEP_S))
        sep = max(1, _round_to_int(12.0 / GRID_STEP_S))
        wRad = max(1, _round_to_int(2.5 / GRID_STEP_S))
        wBump = max(1, _round_to_int(4.0 / GRID_STEP_S))
        nSlips = 0
        nBumps = 0

        tg_seg = a.gridTG[mOff : mOff + mLen]
        diag_2d = a.gridDiag32.reshape(MAX_GRID, GRID_DIAG32_STRIDE)
        vec_2d = a.gridVec64.reshape(MAX_GRID, GRID_VEC64_STRIDE)
        byte_2d = a.gridByte.reshape(MAX_GRID, GRID_BYTE_STRIDE)
        locw_seg = a.gridLocW.reshape(MAX_GRID, GRID_LOCW_STRIDE)[mOff : mOff + mLen]

        lm_idx = np.arange(mLen, dtype=np.int64)
        ml_idx = mOff + np.maximum(0, lm_idx - kSep)
        mr_idx = mOff + np.minimum(mLen - 1, lm_idx + kSep)
        dtSpan_arr = np.maximum(0.0, a.gridTG[mr_idx] - a.gridTG[ml_idx])

        for k in range(NUM_IMUS):
            if (mode6T and k == 1) or (k == 7 and not calArmL) or (k == 8 and not calArmR):
                continue

            # Slip candidate scan (exact FP32 diff/sum promoted to FP64 matching Kotlin)
            lfpd = diag_2d[ml_idx, GD_LFPD + k]
            lbpd = diag_2d[mr_idx, GD_LBPD + k]
            diff_arr = IkMath.wrapDeg(
                (diag_2d[mr_idx, GD_MUBP + k] - diag_2d[ml_idx, GD_MUFP + k]).astype(np.float64)
                * RAD_TO_DEG
            )
            sigSum_arr = (
                np.sqrt(
                    (diag_2d[ml_idx, GD_PFD + k] + diag_2d[mr_idx, GD_PBD + k]).astype(np.float64)
                    + Q_ACT_VAR * dtSpan_arr
                )
                * RAD_TO_DEG
            )
            abs_diff_arr = np.abs(diff_arr)
            z_arr = abs_diff_arr / np.maximum(2.0, sigSum_arr)
            cand_mask = (lfpd > 35.0) & (lbpd > 35.0) & (z_arr >= 2.15) & (abs_diff_arr >= 4.5)
            cand_pos = np.flatnonzero(cand_mask)
            nCand = int(cand_pos.size)
            if nCand > 0:
                a.slipCandIdx[:nCand] = cand_pos.astype(np.int32)

            obs_k = byte_2d[mOff : mOff + mLen, GB_OBSLOC + k] != 0
            raw_deg_k = vec_2d[mOff : mOff + mLen, GV_THLOC + k] * RAD_TO_DEG
            th_deg_k = IkMath.wrapDeg(raw_deg_k)

            a.slipUsed[:mLen] = False
            # Greedy peak picking by |diff| * z
            if nCand > 0:
                sc_arr = abs_diff_arr * z_arr
                for _ in range(nCand):
                    bestP = -1
                    bestScore = -1.0
                    bestDiff = 0.0
                    for ci in range(nCand):
                        lm = int(a.slipCandIdx[ci])
                        if bool(a.slipUsed[lm]):
                            continue
                        sc = float(sc_arr[lm])
                        if sc > bestScore:
                            bestScore = sc
                            bestP = lm
                            bestDiff = float(diff_arr[lm])
                    if bestP < 0:
                        break
                    uLo = max(0, bestP - sep)
                    uHi = min(mLen - 1, bestP + sep)
                    a.slipUsed[uLo : uHi + 1] = True

                    if self.checkAbortActive():
                        return 0
                    tc = float(tg_seg[bestP])
                    dt2 = tg_seg - tc
                    pre_vals = th_deg_k[obs_k & (dt2 >= -14.0) & (dt2 <= -3.0)]
                    pst_vals = th_deg_k[obs_k & (dt2 >= 3.0) & (dt2 <= 14.0)]
                    nPre = min(int(pre_vals.size), SORT_BUF_CAP)
                    nPst = min(int(pst_vals.size), HUBER_CAP)
                    if nPre >= 3 and nPst >= 3:
                        a.sortBuf[:nPre] = pre_vals[:nPre]
                        a.huberTx[:nPst] = pst_vals[:nPst]
                        stepPersist = abs(
                            float(
                                IkMath.wrapDeg(
                                    IkMath.medianInPlace(a.huberTx, nPst)
                                    - IkMath.medianInPlace(a.sortBuf, nPre)
                                )
                            )
                        )
                        if stepPersist < 3.5:
                            continue
                    a.segSlipFound[k] = True
                    nSlips += 1
                    j0 = max(0, bestP - wRad)
                    j1 = min(max(0, mLen - 2), bestP + wRad)
                    if j1 >= j0:
                        jv = max(abs(bestDiff), 8.0) * DEG_TO_RAD
                        addQ = (jv * jv) / (j1 - j0 + 1)
                        vec_2d[mOff + j0 : mOff + j1 + 1, GV_QDIAG + k] += addQ

            # Bump check (|pre - post| < 3 deg && |exc| >= 5.5 deg)
            cols = _LOC_DIAG_COLS[k]
            lkk_k = locw_seg[:, cols[0]].copy()
            for col_idx in cols[1:]:
                lkk_k += locw_seg[:, col_idx]
            pos_lkk = lkk_k > 1e-6
            sig_k = np.where(pos_lkk, (1.0 / np.sqrt(np.where(pos_lkk, lkk_k, 1.0))) * RAD_TO_DEG, 99.0)
            valid55 = obs_k & pos_lkk & (sig_k <= 5.5)
            valid50 = obs_k & pos_lkk & (sig_k <= 5.0)
            cand_bump_pos = np.flatnonzero(obs_k & (sig_k <= 4.5))

            lastBumpT = -1e9
            for lm_val in cand_bump_pos:
                lm = int(lm_val)
                tc = float(tg_seg[lm])
                if tc - lastBumpT <= 8.0:
                    continue
                if self.checkAbortActive():
                    return 0
                dt2 = tg_seg - tc
                pre_vals = th_deg_k[valid55 & (dt2 >= -22.0) & (dt2 <= -6.5)]
                pst_vals = th_deg_k[valid55 & (dt2 >= 6.5) & (dt2 <= 22.0)]
                nPre = min(int(pre_vals.size), SORT_BUF_CAP)
                nPst = min(int(pst_vals.size), HUBER_CAP)
                if nPre < 5 or nPst < 5:
                    continue
                a.sortBuf[:nPre] = pre_vals[:nPre]
                a.huberTx[:nPst] = pst_vals[:nPst]
                vPre = float(IkMath.medianInPlace(a.sortBuf, nPre))
                vPst = float(IkMath.medianInPlace(a.huberTx, nPst))
                if abs(float(IkMath.wrapDeg(vPst - vPre))) >= 3.0:
                    continue
                baseMid = 0.5 * (vPre + vPst)
                vCur = float(th_deg_k[lm])
                exc = float(IkMath.wrapDeg(vCur - baseMid))
                if abs(exc) < 5.5:
                    continue
                nb_raw = raw_deg_k[valid50 & (np.abs(dt2) <= 2.5)]
                nNb = min(int(nb_raw.size), SORT_BUF_CAP)
                if nNb >= 7:
                    a.sortBuf[:nNb] = IkMath.wrapDeg(nb_raw[:nNb] - baseMid)
                    nbMed = float(IkMath.medianInPlace(a.sortBuf, nNb))
                    if (nbMed >= 0.0) == (exc >= 0.0) and abs(nbMed) >= 5.0:
                        lastBumpT = tc
                        nBumps += 1
                        j0 = max(0, lm - wBump)
                        j1 = min(max(0, mLen - 2), lm + wBump)
                        if j1 >= j0:
                            bv = max(abs(exc), 6.0) * DEG_TO_RAD
                            addQ = (bv * bv) / (j1 - j0 + 1)
                            vec_2d[mOff + j0 : mOff + j1 + 1, GV_QDIAG + k] += addQ

        return (nSlips << 16) | (nBumps & 0xFFFF)

    # -------------------------------------------------------------------------
    # Reference v3 Fix A: Multi-segment pure-yaw reset chain smoothing (L8612-8784)
    # -------------------------------------------------------------------------

    def smoothPureYawChainFixA(
        self,
        a: Any,
        sHead: int,
        sTail: int,
        tNextStartSess: float,
        useWarmStart: bool,
    ) -> None:
        """2-pass chained Q_rob + unified S^1 FB smoothing across pure yaw resets (L8612-8645)."""
        slipVar = YAW_CONT_SLIP_RAD * YAW_CONT_SLIP_RAD
        for s in range(sHead + 1, sTail):
            a.chainQRob[s * NUM_IMUS : (s + 1) * NUM_IMUS] = slipVar
        # Pass 0 & Pass 1: pure-kinematic Q_rob estimation
        for _ in range(2):
            self.runUnifiedChainFb(a, sHead, sTail, False, False, tNextStartSess, useWarmStart)
            for s in range(sHead + 1, sTail):
                if (not bool(a.segValid[s - 1])) or (not bool(a.segValid[s])):
                    continue
                mPrevEnd = int(a.segGridOff[s - 1]) + int(a.segGridLen[s - 1]) - 1
                mCurStart = int(a.segGridOff[s])
                dtGap = (float(a.segTSess0[s]) + float(a.gridTG[mCurStart])) - (
                    float(a.segTSess0[s - 1]) + float(a.gridTG[mPrevEnd])
                )
                act = (
                    int(a.gridByte[mPrevEnd * GRID_BYTE_STRIDE + GB_WIN_ACT]) != 0
                    or int(a.gridByte[mCurStart * GRID_BYTE_STRIDE + GB_WIN_ACT]) != 0
                )
                self.computeRobustContinuityQ(
                    a,
                    (s - 1) * NUM_IMUS,
                    (s - 1) * 81,
                    s * NUM_IMUS,
                    s * 81,
                    s * NUM_IMUS,
                    s * NUM_IMUS,
                    dtGap,
                    act,
                    s * NUM_IMUS,
                )
        # Final unified pass with WIDE_RESET_PRIOR_SIGMA_DEG (no 1.5 deg pull-to-zero ramp!)
        self.runUnifiedChainFb(a, sHead, sTail, True, True, tNextStartSess, useWarmStart)
        for s in range(sHead, sTail):
            if bool(a.segValid[s]):
                self.recomputeObsStateForSeg(a, int(a.segGridOff[s]), int(a.segGridLen[s]))

    def runUnifiedChainFb(
        self,
        a: Any,
        sHead: int,
        sTail: int,
        useResetPrior: bool,
        writeSmooth: bool,
        tNextStartSess: float,
        useWarmStart: bool,
    ) -> None:
        """Unified forward-backward S^1 pass across a contiguous pure-yaw reset chain (L8647-8784)."""
        rst_head = int(a.segRstType[sHead])
        firstRst = bool(a.segAtRcStart[sHead]) and (
            rst_head == _RST_MOUNTING
            or rst_head == _RST_FULL
            or rst_head == _RST_YAW
        )
        useHeadYawPrior = (
            useResetPrior
            and useWarmStart
            and sHead == 0
            and bool(a.snapYawPriorValid)
            and int(a.snapYawPriorRc) == int(a.segRc[sHead])
            and (not firstRst)
        )
        curMu = a.vec9A
        curL = a.mat9A

        # Forward across chain
        for s in range(sHead, sTail):
            if not bool(a.segValid[s]):
                continue
            mOff = int(a.segGridOff[s])
            mLen = int(a.segGridLen[s])
            if s == sHead:
                if useHeadYawPrior:
                    curMu[:NUM_IMUS] = a.snapYawPriorMu[:NUM_IMUS]
                    curL[:81] = a.snapYawPriorL[:81]
                    dtGap = max(0.25, float(a.segTSess0[sHead]) + 0.25 - float(a.snapYawPriorTSec))
                    a.vec9B[:NUM_IMUS] = Q_DEAD_VAR * dtGap
                    self.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
                    curL[:81] = a.mat9B[:81]
                else:
                    curMu.fill(0.0)
                    if useResetPrior:
                        self.fillResetPriorDiag(curL, firstRst)
                    else:
                        curL.fill(0.0)
            else:
                dhwOff = s * NUM_IMUS
                prevOff = (s - 1) * NUM_IMUS
                for k in range(NUM_IMUS):
                    curMu[k] = IkMath.wrapRad(
                        float(a.chainMuPre[prevOff + k]) - float(a.chainDhw[dhwOff + k])
                    )
                    a.vec9B[k] = a.chainQRob[dhwOff + k]
                a.mat9G[:81] = a.chainLPre[(s - 1) * 81 : s * 81]
                self.woodburyInfoPredict9x9(a.mat9G, a.vec9B, curL, a.mat9C, a.mat9D, a.mat9E)
                if useResetPrior:
                    self.fillResetPriorDiag(a.mat9F, True)
                    a.vec9G.fill(0.0)
                    self.assimilateInfoLinear9x9(curMu, curL, a.vec9G, 0, a.mat9F, a)
            for lm in range(mLen):
                if self.checkAbortActiveNow():
                    return
                gm = mOff + lm
                if lm > 0:
                    qOff = (gm - 1) * GRID_VEC64_STRIDE + GV_QDIAG
                    a.vec9B[:NUM_IMUS] = a.gridVec64[qOff : qOff + NUM_IMUS]
                    self.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
                    curL[:81] = a.mat9B[:81]
                if int(a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT]) != 0:
                    self.reconstructLocPrecision9x9(a, gm, a.mat9F)
                    self.assimilateInfoLinear9x9(
                        curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a
                    )
                if writeSmooth:
                    vOff = gm * GRID_VEC64_STRIDE + GV_MUF
                    a.gridVec64[vOff : vOff + NUM_IMUS] = curMu[:NUM_IMUS]
                    self.packSym9(curL, a.gridLf, gm * GRID_LF_STRIDE)
            a.chainMuPre[s * NUM_IMUS : (s + 1) * NUM_IMUS] = curMu[:NUM_IMUS]
            a.chainLPre[s * 81 : (s + 1) * 81] = curL[:81]

        # Capture strictly forward-only chain exiting prior BEFORE backward pass overwrites gridLf!
        if writeSmooth and useWarmStart:
            if self.yawCandValid and (sHead <= self.yawCandSeg < sTail):
                self.yawCandValid = False
                self.yawCandTSec = -1e9
            for s in range(sHead, sTail):
                self.captureForwardExitYawPriorCandidate(a, s, tNextStartSess)

        # Backward across chain
        for s in range(sTail - 1, sHead - 1, -1):
            if not bool(a.segValid[s]):
                continue
            mOff = int(a.segGridOff[s])
            mLen = int(a.segGridLen[s])
            if s == sTail - 1:
                curMu.fill(0.0)
                curL.fill(0.0)
            else:
                curMu[:NUM_IMUS] = a.chainMuPost[(s + 1) * NUM_IMUS : (s + 2) * NUM_IMUS]
                curL[:81] = a.chainLPost[(s + 1) * 81 : (s + 2) * 81]
                if useResetPrior:
                    self.fillResetPriorDiag(a.mat9F, True)
                    a.vec9G.fill(0.0)
                    self.assimilateInfoLinear9x9(curMu, curL, a.vec9G, 0, a.mat9F, a)
                dhwOff = (s + 1) * NUM_IMUS
                for k in range(NUM_IMUS):
                    curMu[k] = IkMath.wrapRad(float(curMu[k]) + float(a.chainDhw[dhwOff + k]))
                    a.vec9B[k] = a.chainQRob[dhwOff + k]
                self.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
                curL[:81] = a.mat9B[:81]
            for lm in range(mLen - 1, -1, -1):
                if self.checkAbortActiveNow():
                    return
                gm = mOff + lm
                if lm < mLen - 1:
                    qOff = gm * GRID_VEC64_STRIDE + GV_QDIAG
                    a.vec9B[:NUM_IMUS] = a.gridVec64[qOff : qOff + NUM_IMUS]
                    self.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
                    curL[:81] = a.mat9B[:81]
                if writeSmooth:
                    self.unpackSym9(a.gridLf, gm * GRID_LF_STRIDE, a.mat9G)
                    self.fusePairToGrid(
                        a,
                        gm,
                        a.gridVec64,
                        gm * GRID_VEC64_STRIDE + GV_MUF,
                        a.mat9G,
                        curMu,
                        curL,
                        True,
                    )
                if int(a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT]) != 0:
                    self.reconstructLocPrecision9x9(a, gm, a.mat9F)
                    self.assimilateInfoLinear9x9(
                        curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a
                    )
            a.chainMuPost[s * NUM_IMUS : (s + 1) * NUM_IMUS] = curMu[:NUM_IMUS]
            a.chainLPost[s * 81 : (s + 1) * 81] = curL[:81]


class BackgroundReferenceEstimator(
    _LifecycleMixin,
    _CompanionAndPubMixin,
    _IngestAndZpCacheMixin,
    _StrapAndSpatialGraphMixin,
    _ArmHmmMixin,
    _MountingPassMixin,
    _SolvePipelineMixin,
):
    """Background full-window heading and mounting reference estimator.

    1-to-1 faithful port of ``BackgroundReferenceEstimator.kt`` (SlimeVR-Server
    commit ``0b6adc1a4``). All heavy buffers reside in a lazily allocated
    ``_Arena`` (0 B while disabled, <= 6.50 MiB while enabled, freed on
    ``releaseBuffers()`` / ``shutdown()``).
    """


__all__ = [
    "CooperativePacer",
    "ResetType",
    "BackgroundReferenceResult",
    "BackgroundReferenceSnapshot",
    "DiagSummary",
    "BackgroundReferenceEstimator",
    "run_arm_circular_hmm_1d_batch",
]
