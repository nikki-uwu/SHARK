"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.SeatedLyingDriftEstimator``.

Coupled Seated & Lying 3D PCB Yaw-Drift Pre-Compensation (``3D_PCB_RLS_2comp``):
- 5-state RLS (``[bx, by, bz, b_walk, c_0]``) per IMU slot with Schur marginalization of ``c_0``
  and ``b_walk``, ``tau = 3600 s`` forgetting, and exact frequentist noise covariance
  ``Cov_b_noise = (A^-1 A_obs A^-1)[0..2, 0..2]``.
- Disjoint 5 s (``125`` samples @ ``25 Hz``) staggered/unstaggered quasi-static block admission
  (``blk5``) with Huber IRLS.
- ``2048``-pt STFT slow-turn veto (``[0, 0.03) Hz`` vs ``[0.05, 0.30) Hz``) via ``scipy.fft.rfft``
  with ultra-static rigid-bias exemption.
- Empirical-Bayes Wiener shrinkage for seated/lying drift pre-compensation.
- Optional relaxed torso consensus safety fence across ``HIP``, ``WAIST``, and ``CHEST``.

Hot-path performance:
- The ``200 Hz`` ``stepTick`` loop runs exclusively in pure Python scalar FP64
  (``float``, ``list``, ``math.*``) with zero per-tick NumPy array allocations.
- Infrequent ``0.2 Hz`` ``blk5``/SVF linear algebra uses ``ik_math.solveSpdCholeskyInPlace``,
  ``scipy.linalg.cho_solve``, ``np.linalg.eigh``, and ``scipy.fft.rfft``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import MutableSequence, Sequence

import numpy as np
from scipy import fft as sp_fft
from scipy import linalg as sp_linalg

from . import ik_math


# ---------------------------------------------------------------------------
# Slot indices matching IkDefaults.kt
# ---------------------------------------------------------------------------

IMU_HIP: int = 0
IMU_WAIST: int = 1
IMU_CHEST: int = 2
IMU_L_THIGH: int = 3
IMU_R_THIGH: int = 4
IMU_L_SHIN: int = 5
IMU_R_SHIN: int = 6
IMU_L_UA: int = 7
IMU_R_UA: int = 8
NUM_IMUS: int = 9


def _wrap_deg_scalar(deg: float) -> float:
    """Fast scalar angle wrap to ``[-180, 180)`` matching ``IkMath.wrapDeg``."""
    return ((deg + 180.0) % 360.0) - 180.0


# ---------------------------------------------------------------------------
# Telemetry container
# ---------------------------------------------------------------------------


@dataclass
class SeatedDriftTelemetry:
    """Snapshot mirroring ``SeatedLyingDriftEstimator.SeatedDriftTelemetry``."""

    enabled: bool
    seatedPostureActive: bool
    activeSeatedCount: int
    estDriftDpm: np.ndarray
    appliedSeatedDeg: np.ndarray
    learnedAxisCount: np.ndarray
    bPcbNormDpm: np.ndarray
    bWalkDpm: np.ndarray
    blk5AdmittedCount: np.ndarray
    stftVetoCount: np.ndarray
    svfAnchorCount: np.ndarray


# ---------------------------------------------------------------------------
# SeatedLyingDriftEstimator
# ---------------------------------------------------------------------------


class SeatedLyingDriftEstimator:
    """1-to-1 mirror of ``SeatedLyingDriftEstimator.kt``."""

    NUM_IMUS: int = NUM_IMUS
    RLS_DIM: int = 5
    _RLS_MAT_SIZE: int = RLS_DIM * RLS_DIM
    _RAD_TO_DEG: float = 180.0 / math.pi

    SAMPLE_HZ: float = 25.0
    SAMPLE_DT_S: float = 0.04
    BIN_TRIGGER_S: float = 0.039
    MAX_STEP_DT_S: float = 0.25

    BLK_SAMPLES: int = 125
    BLK_MIN_FRESH_FRAC: float = 0.80
    BLK_DYN_HIP_ACC_MAX_MPS2: float = 0.55
    BLK_MAX_TILT_EXCURSION_DEG: float = 6.0
    BLK_MAX_WXZ_RMS_DPS: float = 1.20
    BLK_MAX_ACC_RMS_MPS2: float = 0.30
    BLK_MAX_WY_ABS_DPM: float = 18.0

    STFT_WIN_CAP: int = 1500
    STFT_MIN_SAMPLES: int = 500
    STFT_NFFT: int = 2048
    STFT_DC_MAX_HZ: float = 0.03
    STFT_POST_MIN_HZ: float = 0.05
    STFT_POST_MAX_HZ: float = 0.30
    STFT_RATIO_VETO: float = 0.40

    SIGMA_PRIOR_PCB_DPM: float = 2.5
    SIGMA_PRIOR_WALK_DPM: float = 6.0
    LAM_C0: float = 1e-4
    TAU_FORGET_S: float = 3600.0

    SIGMA_BLK_DPM: float = 2.5
    HUBER_DELTA_BLK_DPM: float = 3.5
    SIGMA_SVF_DEG: float = 3.5
    SIGMA_SVF_LEG_DEG: float = 5.0
    SIGMA_SVF_ARM_DEG: float = 7.0
    MIN_SVF_ANCHOR_SPACING_S: float = 8.0

    DB_FLOOR_DPM: float = 0.60
    Z_DB: float = 1.20
    CAP_RATE_DPM: float = 12.0
    LEARNED_AXIS_INFO_THRESH: float = 0.50

    FENCE_R_HIP_Y_MIN: float = 0.35
    FENCE_R_CHEST_Y_MIN: float = 0.50
    FENCE_DEADBAND_DEG: float = 25.0
    FENCE_HOLD_S: float = 20.0
    FENCE_SLEW_DPS: float = 0.25
    FENCE_MAX_INIT_SPREAD_DEG: float = 25.0

    STFT_WY_ABS_MIN_DPM: float = 2.0
    STFT_CONST_BIAS_MAX_DPM: float = 10.0
    STFT_CONST_BIAS_HALF_DIFF_MAX_DPM: float = 3.5
    MIN_BLK5_APPLY_BODY_LEG: int = 0
    MIN_BLK5_APPLY_ARM: int = 8
    ACTIVE_BLK5_STALE_S_BODY_LEG: float = 360.0
    ACTIVE_BLK5_STALE_S_ARM: float = 240.0
    ARM_HIGH_MOTION_OMEGA_DPS_SQ: float = 100.0
    ARM_HIGH_MOTION_ACC_MPS2: float = 0.35
    ACTIVE_ARM_HIGH_MOTION_LIMIT_S: float = 20.0
    ACTIVE_ARM_HIGH_MOTION_CAP_S: float = 40.0

    # Precomputed STFT frequency-bin masks for bins k = 1 .. STFT_NFFT//2 - 1
    _STFT_HALF_N: int = STFT_NFFT // 2
    _STFT_DF: float = SAMPLE_HZ / STFT_NFFT
    _STFT_FREQS_INNER: np.ndarray = np.arange(1, _STFT_HALF_N, dtype=np.float64) * _STFT_DF
    _STFT_DC_MASK: np.ndarray = _STFT_FREQS_INNER < STFT_DC_MAX_HZ
    _STFT_POST_MASK: np.ndarray = (
        (_STFT_FREQS_INNER >= STFT_POST_MIN_HZ) & (_STFT_FREQS_INNER < STFT_POST_MAX_HZ)
    )
    _EYE5: np.ndarray = np.eye(RLS_DIM, dtype=np.float64)

    # ------------------------------------------------------------------
    # Static / companion math utilities
    # ------------------------------------------------------------------

    @staticmethod
    def safeSo3LogVec(
        rCur9: Sequence[float],
        rPrev9: Sequence[float],
        dtS: float,
        outWorldOmegaDps3: MutableSequence[float] | None = None,
    ) -> MutableSequence[float]:
        """World-frame angular velocity vector (``deg/s``) from ``dR = R_cur * R_prev^T`` (``kt:111-138``)."""
        c0 = float(rCur9[0]); c1 = float(rCur9[1]); c2 = float(rCur9[2])
        c3 = float(rCur9[3]); c4 = float(rCur9[4]); c5 = float(rCur9[5])
        c6 = float(rCur9[6]); c7 = float(rCur9[7]); c8 = float(rCur9[8])
        p0 = float(rPrev9[0]); p1 = float(rPrev9[1]); p2 = float(rPrev9[2])
        p3 = float(rPrev9[3]); p4 = float(rPrev9[4]); p5 = float(rPrev9[5])
        p6 = float(rPrev9[6]); p7 = float(rPrev9[7]); p8 = float(rPrev9[8])

        dR0 = c0 * p0 + c1 * p1 + c2 * p2
        dR1 = c0 * p3 + c1 * p4 + c2 * p5
        dR2 = c0 * p6 + c1 * p7 + c2 * p8
        dR3 = c3 * p0 + c4 * p1 + c5 * p2
        dR4 = c3 * p3 + c4 * p4 + c5 * p5
        dR5 = c3 * p6 + c4 * p7 + c5 * p8
        dR6 = c6 * p0 + c7 * p1 + c8 * p2
        dR7 = c6 * p3 + c7 * p4 + c8 * p5
        dR8 = c6 * p6 + c7 * p7 + c8 * p8

        w0 = dR7 - dR5
        w1 = dR2 - dR6
        w2 = dR3 - dR1
        wn = math.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
        tr = dR0 + dR4 + dR8
        theta = math.atan2(0.5 * wn, 0.5 * (tr - 1.0))
        scale = (theta / (wn if wn > 1e-12 else 1e-12)) if wn > 1e-6 else 0.5
        dt_safe = float(dtS) if dtS > 1e-4 else 1e-4
        factor = scale * (SeatedLyingDriftEstimator._RAD_TO_DEG / dt_safe)
        if outWorldOmegaDps3 is None:
            return [w0 * factor, w1 * factor, w2 * factor]
        outWorldOmegaDps3[0] = w0 * factor
        outWorldOmegaDps3[1] = w1 * factor
        outWorldOmegaDps3[2] = w2 * factor
        return outWorldOmegaDps3

    @staticmethod
    def computeGpcbFromMat3(
        rPcb9: Sequence[float],
        outG3: MutableSequence[float] | None = None,
    ) -> MutableSequence[float]:
        """Extract unit world-up vector in PCB frame (row 1 of ``R_pcb``) (``kt:143-152``)."""
        gx = float(rPcb9[3])
        gy = float(rPcb9[4])
        gz = float(rPcb9[5])
        norm = math.sqrt(gx * gx + gy * gy + gz * gz)
        inv = 1.0 / (norm if norm > 1e-12 else 1e-12)
        if outG3 is None:
            return [gx * inv, gy * inv, gz * inv]
        outG3[0] = gx * inv
        outG3[1] = gy * inv
        outG3[2] = gz * inv
        return outG3

    @staticmethod
    def verticalYawDegFromMat3(r9: Sequence[float] | np.ndarray, off: int = 0) -> float:
        """Vertical yaw in degrees from row-major 3x3 rotation matrix (``kt:158``)."""
        return float(ik_math.verticalYawDegFromMat3(r9, off))

    @staticmethod
    def radix2FftInPlace(
        re: MutableSequence[float] | np.ndarray,
        im: MutableSequence[float] | np.ndarray,
        n: int,
        cosTable: Sequence[float] | np.ndarray | None = None,
        sinTable: Sequence[float] | np.ndarray | None = None,
        bitRev: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """In-place forward complex DFT matching ``SeatedLyingDriftEstimator.radix2FftInPlace``."""
        # Kotlin SeatedLyingDriftEstimator.radix2FftInPlace -> scipy.fft.fft
        _ = (cosTable, sinTable, bitRev)
        n_i = int(n)
        if n_i <= 1 or (n_i & (n_i - 1)) != 0:
            return
        z = np.asarray(re[:n_i], dtype=np.float64) + 1j * np.asarray(im[:n_i], dtype=np.float64)
        out = sp_fft.fft(z)
        if isinstance(re, np.ndarray) and isinstance(im, np.ndarray):
            re[:n_i] = out.real
            im[:n_i] = out.imag
        else:
            for i in range(n_i):
                re[i] = float(out[i].real)
                im[i] = float(out[i].imag)

    # ------------------------------------------------------------------
    # Constructor & state allocation
    # ------------------------------------------------------------------

    def __init__(self, staggerBlocks: bool = False) -> None:
        self._stagger_blocks: bool = bool(staggerBlocks)

        self.enabled: bool = True
        self.torsoSafetyFenceEnabled: bool = True
        self.pausedForTracking: bool = False
        self.pausedForCalibration: bool = False
        self._optical_slot_mask_bits: int = 0

        # Prior normal matrix diagonal (row-major 5x5)
        inv_var_pcb = 1.0 / (self.SIGMA_PRIOR_PCB_DPM * self.SIGMA_PRIOR_PCB_DPM)
        inv_var_walk = 1.0 / (self.SIGMA_PRIOR_WALK_DPM * self.SIGMA_PRIOR_WALK_DPM)
        self._a_prior_flat: np.ndarray = np.zeros(self._RLS_MAT_SIZE, dtype=np.float64)
        self._a_prior_flat[0] = inv_var_pcb
        self._a_prior_flat[6] = inv_var_pcb
        self._a_prior_flat[12] = inv_var_pcb
        self._a_prior_flat[18] = inv_var_walk
        self._a_prior_flat[24] = self.LAM_C0

        # Per-slot 5-state RLS matrices (NumPy for 0.2 Hz solves, Python lists for 200 Hz reads)
        self._a_flat: list[np.ndarray] = [self._a_prior_flat.copy() for _ in range(NUM_IMUS)]
        self._c_vec: list[np.ndarray] = [np.zeros(self.RLS_DIM, dtype=np.float64) for _ in range(NUM_IMUS)]
        self._x_cur_np: list[np.ndarray] = [np.zeros(self.RLS_DIM, dtype=np.float64) for _ in range(NUM_IMUS)]
        self._l_flat: list[np.ndarray] = [np.zeros(self._RLS_MAT_SIZE, dtype=np.float64) for _ in range(NUM_IMUS)]
        self._a_obs_flat: list[np.ndarray] = [np.zeros(self._RLS_MAT_SIZE, dtype=np.float64) for _ in range(NUM_IMUS)]

        # Hot-path pure Python float caches synced whenever RLS solves/resets
        self._x_cur: list[list[float]] = [[0.0] * self.RLS_DIM for _ in range(NUM_IMUS)]
        self._cov_b_noise: list[list[float]] = [[0.0] * 9 for _ in range(NUM_IMUS)]
        self._a_inv_flat: list[list[float]] = [[0.0] * self._RLS_MAT_SIZE for _ in range(NUM_IMUS)]
        self._phi_pcb: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(NUM_IMUS)]
        self._phi_walk: list[float] = [0.0] * NUM_IMUS
        self._any_data_observed: list[bool] = [False] * NUM_IMUS

        # SVF anchor tracking
        self._has_last_svf_obs: list[bool] = [False] * NUM_IMUS
        self._last_svf_unwrapped_deg: list[float] = [0.0] * NUM_IMUS
        self._last_svf_anchor_time_s: list[float] = [float("-inf")] * NUM_IMUS

        # Cumulative telemetry & per-slot estimation cache
        self._est_drift_dpm: list[float] = [0.0] * NUM_IMUS
        self._applied_seated_deg: list[float] = [0.0] * NUM_IMUS
        self._theta_pred_deg: list[float] = [0.0] * NUM_IMUS
        self._learned_axis_count: list[int] = [0] * NUM_IMUS
        self._blk5_admitted_count: list[int] = [0] * NUM_IMUS
        self._last_admitted_blk5_time_s: list[float] = [float("-inf")] * NUM_IMUS
        self._high_motion_since_blk5_s: list[float] = [0.0] * NUM_IMUS
        self._stft_veto_count: list[int] = [0] * NUM_IMUS
        self._svf_anchor_count: list[int] = [0] * NUM_IMUS

        # 25 Hz bin & 5 s block accumulation state
        self._total_time_s: float = 0.0
        self._bin_accum_dt_s: float = 0.0
        self._seated_active_state: bool = False
        self._blk_sample_idx: list[int] = [self._initial_blk_sample_idx(k) for k in range(NUM_IMUS)]
        self._blk_expected_samples: list[int] = [
            self.BLK_SAMPLES - self._blk_sample_idx[k] for k in range(NUM_IMUS)
        ]
        self._slot_fresh_this_tick: list[bool] = [False] * NUM_IMUS
        self._blk_dt_sum: list[float] = [0.0] * NUM_IMUS
        self._hip5s_acc_sq_ring: list[float] = [0.0] * self.BLK_SAMPLES
        self._hip5s_fresh_ring: list[bool] = [False] * self.BLK_SAMPLES
        self._hip5s_write_idx: int = 0
        self._hip5s_count: int = 0

        # 1.0 s (25-sample) rolling HIP accel RMS for time-aligned phi_walk separation
        self._hip_walk_win_cap: int = 25
        self._hip_walk_acc_sq_ring: list[float] = [0.0] * self._hip_walk_win_cap
        self._hip_walk_ring_idx: int = 0
        self._hip_walk_ring_count: int = 0
        self._hip_walk_acc_sq_sum: float = 0.0
        self._hip_walk_active_now: bool = False

        self._prev_slot_active: list[bool] = [False] * NUM_IMUS
        self._has_valid_gpcb: list[bool] = [False] * NUM_IMUS
        self._latest_g_pcb: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(NUM_IMUS)]
        self._has_prev_bin_r: list[bool] = [False] * NUM_IMUS
        self._prev_bin_r: list[list[float]] = [[0.0] * 9 for _ in range(NUM_IMUS)]
        self._dt_since_prev_r: list[float] = [0.0] * NUM_IMUS

        self._blk_fresh_count: list[int] = [0] * NUM_IMUS
        self._blk_gx_buf: list[list[float]] = [[0.0] * self.BLK_SAMPLES for _ in range(NUM_IMUS)]
        self._blk_gy_buf: list[list[float]] = [[0.0] * self.BLK_SAMPLES for _ in range(NUM_IMUS)]
        self._blk_gz_buf: list[list[float]] = [[0.0] * self.BLK_SAMPLES for _ in range(NUM_IMUS)]
        self._blk_wy_sum: list[float] = [0.0] * NUM_IMUS
        self._blk_valid_dt_sum: list[float] = [0.0] * NUM_IMUS
        self._blk_wxz_sq_sum: list[float] = [0.0] * NUM_IMUS
        self._blk_acc_sq_sum: list[float] = [0.0] * NUM_IMUS
        self._blk_gsum_x: list[float] = [0.0] * NUM_IMUS
        self._blk_gsum_y: list[float] = [0.0] * NUM_IMUS
        self._blk_gsum_z: list[float] = [0.0] * NUM_IMUS

        # STFT per-slot 1500-sample circular buffers & precomputed 1500-pt Hann window
        self._stft_wy_ring: list[list[float]] = [[0.0] * self.STFT_WIN_CAP for _ in range(NUM_IMUS)]
        self._stft_write_idx: list[int] = [0] * NUM_IMUS
        self._stft_count: list[int] = [0] * NUM_IMUS
        idx_1500 = np.arange(self.STFT_WIN_CAP, dtype=np.float64)
        self._stft_hann_1500: np.ndarray = 0.5 * (
            1.0 - np.cos((2.0 * math.pi / (self.STFT_WIN_CAP - 1)) * idx_1500)
        )
        self._stft_hann_1500_w_sq: float = float(np.dot(self._stft_hann_1500, self._stft_hann_1500))

        self._last_stft_p_dc: float = 0.0
        self._last_stft_p_dc_ac: float = 0.0
        self._last_stft_p_post: float = 0.0
        self._last_stft_dc_signed: float = 0.0
        self._last_stft_std_wy: float = 0.0
        self._last_stft_half_diff_dpm: float = 0.0
        self._last_stft_ratio_dc_post: float = 0.0

        # Relaxed torso consensus safety fence state
        self._fence_armed: bool = False
        self._fence_locked_out: bool = False
        self._fence_excess_s: list[float] = [0.0, 0.0, 0.0]
        self._torso_y_eff: list[float] = [0.0, 0.0, 0.0]

        # Hot-path scalar scratches
        self._r_cur_scratch: list[float] = [0.0] * 9
        self._omega_scratch: list[float] = [0.0, 0.0, 0.0]

        # Double-buffered telemetry
        self._telemetry_slots: list[SeatedDriftTelemetry] = [
            self._create_empty_telemetry(),
            self._create_empty_telemetry(),
        ]
        self._telemetry_write_idx: int = 0
        self.latestTelemetry: SeatedDriftTelemetry = self._create_empty_telemetry()
        self._publish_telemetry_locked()

    def _create_empty_telemetry(self) -> SeatedDriftTelemetry:
        return SeatedDriftTelemetry(
            enabled=self.enabled,
            seatedPostureActive=False,
            activeSeatedCount=0,
            estDriftDpm=np.zeros(NUM_IMUS, dtype=np.float64),
            appliedSeatedDeg=np.zeros(NUM_IMUS, dtype=np.float64),
            learnedAxisCount=np.zeros(NUM_IMUS, dtype=np.int32),
            bPcbNormDpm=np.zeros(NUM_IMUS, dtype=np.float64),
            bWalkDpm=np.zeros(NUM_IMUS, dtype=np.float64),
            blk5AdmittedCount=np.zeros(NUM_IMUS, dtype=np.int64),
            stftVetoCount=np.zeros(NUM_IMUS, dtype=np.int64),
            svfAnchorCount=np.zeros(NUM_IMUS, dtype=np.int64),
        )

    # ------------------------------------------------------------------
    # Optical mask & slot helpers
    # ------------------------------------------------------------------

    def getOpticalSlotMask(self) -> int:
        return self._optical_slot_mask_bits

    def setOpticalSlotMask(self, mask: int) -> None:
        self._optical_slot_mask_bits = int(mask) & ((1 << NUM_IMUS) - 1)

    @staticmethod
    def _is_optical_slot(slot: int, mask: int) -> bool:
        return ((mask >> slot) & 1) != 0

    @staticmethod
    def _is_slot_active(slot: int, hasWaist: bool, hasLeftArm: bool, hasRightArm: bool) -> bool:
        if slot == IMU_WAIST:
            return hasWaist
        if slot == IMU_L_UA:
            return hasLeftArm
        if slot == IMU_R_UA:
            return hasRightArm
        return True

    def _initial_blk_sample_idx(self, slot: int) -> int:
        return (slot * 14) % self.BLK_SAMPLES if self._stagger_blocks else 0

    # ------------------------------------------------------------------
    # Accumulator & fence resets
    # ------------------------------------------------------------------

    def _reset_slot_block_accumulators_locked(self, slot: int) -> None:
        self._blk_sample_idx[slot] = 0
        self._blk_expected_samples[slot] = self.BLK_SAMPLES
        self._blk_dt_sum[slot] = 0.0
        self._blk_fresh_count[slot] = 0
        self._blk_wy_sum[slot] = 0.0
        self._blk_valid_dt_sum[slot] = 0.0
        self._blk_wxz_sq_sum[slot] = 0.0
        self._blk_acc_sq_sum[slot] = 0.0
        self._blk_gsum_x[slot] = 0.0
        self._blk_gsum_y[slot] = 0.0
        self._blk_gsum_z[slot] = 0.0

    def _reset_block_accumulators_locked(self) -> None:
        self._hip5s_write_idx = 0
        self._hip5s_count = 0
        for i in range(self.BLK_SAMPLES):
            self._hip5s_acc_sq_ring[i] = 0.0
            self._hip5s_fresh_ring[i] = False
        for k in range(NUM_IMUS):
            self._reset_slot_block_accumulators_locked(k)
            start_idx = self._initial_blk_sample_idx(k)
            self._blk_sample_idx[k] = start_idx
            self._blk_expected_samples[k] = self.BLK_SAMPLES - start_idx

    def _reset_hip_walk_window_locked(self) -> None:
        self._hip_walk_ring_idx = 0
        self._hip_walk_ring_count = 0
        self._hip_walk_acc_sq_sum = 0.0
        self._hip_walk_active_now = False
        for i in range(self._hip_walk_win_cap):
            self._hip_walk_acc_sq_ring[i] = 0.0

    def _clear_stft_slot_locked(self, slot: int) -> None:
        self._stft_write_idx[slot] = 0
        self._stft_count[slot] = 0

    def _reset_partial_block_locked(self) -> None:
        self._bin_accum_dt_s = 0.0
        self._reset_block_accumulators_locked()
        self._reset_hip_walk_window_locked()
        for k in range(NUM_IMUS):
            self._has_prev_bin_r[k] = False
            self._dt_since_prev_r[k] = 0.0

    def _clear_all_transient_signals_locked(self) -> None:
        self._reset_partial_block_locked()
        for k in range(NUM_IMUS):
            self._clear_stft_slot_locked(k)

    def _reset_fence_locked(self) -> None:
        self._fence_armed = False
        self._fence_locked_out = False
        self._fence_excess_s[0] = 0.0
        self._fence_excess_s[1] = 0.0
        self._fence_excess_s[2] = 0.0

    # ------------------------------------------------------------------
    # 5-state RLS solver, noise covariance, eigen axis counter, Schur ops
    # ------------------------------------------------------------------

    def solveRlsAndNoiseCov(self, slot: int) -> None:
        """Solve 5x5 SPD RLS, compute ``Cov_b_noise = (A^-1 A_obs A^-1)[0..2, 0..2]``, update axis count."""
        a = self._a_flat[slot]
        c = self._c_vec[slot]
        x_np = self._x_cur_np[slot]
        l_flat = self._l_flat[slot]

        if not ik_math.solveSpdCholeskyInPlace(self.RLS_DIM, a, c, x_np, l_flat, regEps=1e-12):
            return

        # Exact A^-1 via L L^T A^-1 = I using SciPy cho_solve
        # Kotlin SeatedLyingDriftEstimator.solveRlsAndNoiseCov -> scipy.linalg.cho_solve
        l_mat = l_flat.reshape((self.RLS_DIM, self.RLS_DIM))
        a_inv = sp_linalg.cho_solve((l_mat, True), self._EYE5, check_finite=False)
        a_obs = (a - self._a_prior_flat).reshape((self.RLS_DIM, self.RLS_DIM))
        self._a_obs_flat[slot][:] = a_obs.ravel()

        cov = (a_inv[:3, :] @ a_obs) @ a_inv[:, :3]
        cov = 0.5 * (cov + cov.T)

        # Sync into pure Python float lists for 200 Hz hot-path evalShrinkageLocked
        self._x_cur[slot] = x_np.tolist()
        self._a_inv_flat[slot] = a_inv.ravel().tolist()
        self._cov_b_noise[slot] = cov.ravel().tolist()
        self._learned_axis_count[slot] = self._count_learned_axes(slot)

    def _count_learned_axes(self, slot: int) -> int:
        """Count eigenvalues of symmetric upper-left 3x3 ``A_obs`` >= ``LEARNED_AXIS_INFO_THRESH``."""
        # Kotlin SeatedLyingDriftEstimator.jacobiStep -> np.linalg.eigh
        a_obs_3 = self._a_obs_flat[slot].reshape((self.RLS_DIM, self.RLS_DIM))[:3, :3]
        m_sym = 0.5 * (a_obs_3 + a_obs_3.T)
        eigs, _ = np.linalg.eigh(m_sym)
        thresh = self.LEARNED_AXIS_INFO_THRESH
        count = 0
        if float(eigs[0]) >= thresh:
            count += 1
        if float(eigs[1]) >= thresh:
            count += 1
        if float(eigs[2]) >= thresh:
            count += 1
        return count

    def schurResetC0(self, slot: int) -> None:
        """Schur-marginalize ``c_0`` (state 4) and reset SVF accumulators (``kt:625-653``)."""
        a = self._a_flat[slot]
        c = self._c_vec[slot]
        a_cc = float(a[24])
        if a_cc < 1e-9:
            a_cc = 1e-9
        c4 = float(c[4])
        for i in range(4):
            gain = float(a[i * 5 + 4]) / a_cc
            c[i] -= gain * c4
            i_off = i * 5
            for j in range(4):
                a[i_off + j] -= gain * float(a[j * 5 + 4])
        for i in range(5):
            a[20 + i] = 0.0
            a[i * 5 + 4] = 0.0
        a[24] = self.LAM_C0
        c[4] = 0.0
        p = self._phi_pcb[slot]
        p[0] = 0.0
        p[1] = 0.0
        p[2] = 0.0
        self._phi_walk[slot] = 0.0
        self._has_last_svf_obs[slot] = False
        self._last_svf_unwrapped_deg[slot] = 0.0
        self._last_svf_anchor_time_s[slot] = float("-inf")

    def schurMarginalizeBWalk(self, slot: int) -> None:
        """Schur-marginalize ``b_walk`` (state 3) back to prior (``kt:655-677``)."""
        a = self._a_flat[slot]
        c = self._c_vec[slot]
        a_ww = float(a[18])
        if a_ww < 1e-9:
            a_ww = 1e-9
        c3 = float(c[3])
        for i in range(5):
            if i == 3:
                continue
            gain = float(a[i * 5 + 3]) / a_ww
            c[i] -= gain * c3
            i_off = i * 5
            for j in range(5):
                if j == 3:
                    continue
                a[i_off + j] -= gain * float(a[15 + j])
        for i in range(5):
            a[15 + i] = 0.0
            a[i * 5 + 3] = 0.0
        a[18] = float(self._a_prior_flat[18])
        c[3] = 0.0

    def evalShrinkageLocked(self, slot: int, g3: Sequence[float]) -> float:
        """Empirical-Bayes Wiener shrinkage in pure scalar FP64 (``kt:679-709``)."""
        _isfinite = math.isfinite
        g0 = g3[0]
        g1 = g3[1]
        g2 = g3[2]
        if not (_isfinite(g0) and _isfinite(g1) and _isfinite(g2)):
            return 0.0
        b = self._x_cur[slot]
        b0 = b[0]
        b1 = b[1]
        b2 = b[2]
        if b0 == 0.0 and b1 == 0.0 and b2 == 0.0:
            return 0.0
        if not (_isfinite(b0) and _isfinite(b1) and _isfinite(b2)):
            return 0.0
        r_raw = g0 * b0 + g1 * b1 + g2 * b2
        cov = self._cov_b_noise[slot]
        cg0 = cov[0] * g0 + cov[1] * g1 + cov[2] * g2
        cg1 = cov[3] * g0 + cov[4] * g1 + cov[5] * g2
        cg2 = cov[6] * g0 + cov[7] * g1 + cov[8] * g2
        var_noise = g0 * cg0 + g1 * cg1 + g2 * cg2

        if self._blk5_admitted_count[slot] == 0:
            a_inv = self._a_inv_flat[slot]
            ag0 = a_inv[0] * g0 + a_inv[1] * g1 + a_inv[2] * g2
            ag1 = a_inv[5] * g0 + a_inv[6] * g1 + a_inv[7] * g2
            ag2 = a_inv[10] * g0 + a_inv[11] * g1 + a_inv[12] * g2
            var_post = g0 * ag0 + g1 * ag1 + g2 * ag2
            var_r = var_post if var_post > var_noise else var_noise
        else:
            var_r = var_noise

        if not (_isfinite(r_raw) and _isfinite(var_r)):
            return 0.0
        sig_r = math.sqrt(var_r) if var_r > 0.0 else 0.0
        z_sig = self.Z_DB * sig_r
        db_eff = z_sig if z_sig > self.DB_FLOOR_DPM else self.DB_FLOOR_DPM
        abs_raw = abs(r_raw)
        if abs_raw <= db_eff:
            return 0.0
        ratio = db_eff / abs_raw
        gain = 1.0 - ratio * ratio
        if gain < 0.0:
            gain = 0.0
        mag = abs_raw * gain
        if mag > self.CAP_RATE_DPM:
            mag = self.CAP_RATE_DPM
        return mag if r_raw >= 0.0 else -mag

    # ------------------------------------------------------------------
    # STFT slow-turn veto (scipy.fft.rfft)
    # ------------------------------------------------------------------

    def computeStftStatsLocked(self, seg: np.ndarray) -> None:
        """Compute one-sided STFT band powers matching ``SeatedLyingDriftEstimator.kt:711-811``."""
        # Kotlin SeatedLyingDriftEstimator.radix2FftInPlace -> scipy.fft.rfft
        n = int(seg.size)
        half_idx = n >> 1
        total_sum = float(np.sum(seg))
        dc_signed = total_sum / n
        if half_idx > 0 and n > half_idx:
            half1_mean = float(np.sum(seg[:half_idx])) / half_idx
            half2_mean = float(np.sum(seg[half_idx:])) / (n - half_idx)
            half_diff_dpm = abs(half2_mean - half1_mean)
        else:
            half_diff_dpm = 0.0

        diff = seg - dc_signed
        std_wy = math.sqrt(float(np.dot(diff, diff)) / n)

        if n == self.STFT_WIN_CAP:
            win = self._stft_hann_1500
            w_sq = self._stft_hann_1500_w_sq
        else:
            idx = np.arange(n, dtype=np.float64)
            win = 0.5 * (1.0 - np.cos((2.0 * math.pi / (n - 1)) * idx))
            w_sq = float(np.dot(win, win))

        uv = np.empty((2, n), dtype=np.float64)
        uv[0] = seg * win
        uv[1] = diff * win
        spec = sp_fft.rfft(uv, n=self.STFT_NFFT, axis=-1)
        u_pow2 = spec[0].real * spec[0].real + spec[0].imag * spec[0].imag
        v_pow2 = spec[1].real * spec[1].real + spec[1].imag * spec[1].imag

        psd_scale = 2.0 / (self.SAMPLE_HZ * (w_sq if w_sq > 1e-12 else 1e-12))
        df = self._STFT_DF
        scale_df = psd_scale * df
        half_n = self._STFT_HALF_N

        # k = 0 (halved one-sided DC bin; u only, matching Kotlin lines 768-770)
        p_dc = 0.5 * scale_df * float(u_pow2[0])

        # k = 1 .. halfN - 1
        u_inner = u_pow2[1:half_n]
        v_inner = v_pow2[1:half_n]
        p_dc += float(np.sum(u_inner[self._STFT_DC_MASK])) * scale_df
        p_dc_ac = float(np.sum(v_inner[self._STFT_DC_MASK])) * scale_df
        p_post = float(np.sum(v_inner[self._STFT_POST_MASK])) * scale_df

        # k = halfN (Nyquist)
        f_nyq = half_n * df
        if f_nyq < self.STFT_DC_MAX_HZ:
            p_dc += 0.5 * scale_df * float(u_pow2[half_n])
        if self.STFT_POST_MIN_HZ <= f_nyq < self.STFT_POST_MAX_HZ:
            p_post += scale_df * float(v_pow2[half_n])

        self._last_stft_p_dc = p_dc
        self._last_stft_p_dc_ac = p_dc_ac
        self._last_stft_p_post = p_post
        self._last_stft_dc_signed = dc_signed
        self._last_stft_std_wy = std_wy
        self._last_stft_half_diff_dpm = half_diff_dpm
        self._last_stft_ratio_dc_post = p_dc / (p_post + 1.0)

    def computeStftRatioDcPost(
        self,
        samplesDpm: Sequence[float] | np.ndarray,
        count: int | None = None,
    ) -> float:
        """Direct STFT ``p_dc / (p_post + 1.0)`` diagnostic helper (``kt:816-824``)."""
        arr = np.asarray(samplesDpm, dtype=np.float64).ravel()
        cnt = arr.size if count is None else int(count)
        n = min(cnt, arr.size, self.STFT_WIN_CAP)
        if n <= 1:
            return 0.0
        self.computeStftStatsLocked(arr[:n])
        return self._last_stft_ratio_dc_post

    def _push_sample_to_stft_locked(self, slot: int, wy_dpm: float) -> None:
        ring = self._stft_wy_ring[slot]
        w_idx = self._stft_write_idx[slot]
        cnt = self._stft_count[slot]
        ring[w_idx] = wy_dpm
        w_idx += 1
        if w_idx == self.STFT_WIN_CAP:
            w_idx = 0
        if cnt < self.STFT_WIN_CAP:
            cnt += 1
        self._stft_write_idx[slot] = w_idx
        self._stft_count[slot] = cnt

    def _push_hip_walk_sample_locked(self, acc_norm_mps2: float) -> None:
        acc2 = acc_norm_mps2 * acc_norm_mps2
        idx = self._hip_walk_ring_idx
        if self._hip_walk_ring_count == self._hip_walk_win_cap:
            diff = self._hip_walk_acc_sq_sum - self._hip_walk_acc_sq_ring[idx]
            self._hip_walk_acc_sq_sum = diff if diff > 0.0 else 0.0
        else:
            self._hip_walk_ring_count += 1
        self._hip_walk_acc_sq_ring[idx] = acc2
        self._hip_walk_acc_sq_sum += acc2
        next_idx = idx + 1
        if next_idx == self._hip_walk_win_cap:
            next_idx = 0
        self._hip_walk_ring_idx = next_idx
        s = self._hip_walk_acc_sq_sum
        rms = math.sqrt((s if s > 0.0 else 0.0) / self._hip_walk_ring_count)
        self._hip_walk_active_now = rms > self.BLK_DYN_HIP_ACC_MAX_MPS2

    def _compute_hip_dynamic_ok_locked(self) -> bool:
        fresh_cnt = 0
        acc_sq_sum = 0.0
        fresh_ring = self._hip5s_fresh_ring
        acc_ring = self._hip5s_acc_sq_ring
        for i in range(self._hip5s_count):
            if fresh_ring[i]:
                fresh_cnt += 1
                acc_sq_sum += acc_ring[i]
        if fresh_cnt <= 0:
            return True
        hip_rms_5s = math.sqrt((acc_sq_sum if acc_sq_sum > 0.0 else 0.0) / fresh_cnt)
        return hip_rms_5s <= self.BLK_DYN_HIP_ACC_MAX_MPS2

    # ------------------------------------------------------------------
    # Disjoint 5 s block evaluation (blk5)
    # ------------------------------------------------------------------

    def evaluateSlotBlk5Locked(
        self,
        k: int,
        hipDynamicOk: bool,
        hasWaist: bool,
        freshNow: bool,
    ) -> None:
        """Evaluate completed 5 s block for slot ``k`` (``kt:869-1010``)."""
        blk_dt_s = self._blk_dt_sum[k]
        alpha = math.exp(-blk_dt_s / self.TAU_FORGET_S) if blk_dt_s > 0.0 else 1.0

        if self._any_data_observed[k] and blk_dt_s > 0.0:
            a = self._a_flat[k]
            c = self._c_vec[k]
            a[:] = self._a_prior_flat + alpha * (a - self._a_prior_flat)
            c *= alpha

        n_fresh = self._blk_fresh_count[k]
        valid_dt = self._blk_valid_dt_sum[k]
        exp_samples = self._blk_expected_samples[k]
        if exp_samples < 1:
            exp_samples = 1
        fresh_frac = float(n_fresh) / exp_samples
        admitted = False

        if (
            hipDynamicOk
            and n_fresh >= 2
            and valid_dt > 1e-6
            and fresh_frac >= self.BLK_MIN_FRESH_FRAC
        ):
            gmx = self._blk_gsum_x[k]
            gmy = self._blk_gsum_y[k]
            gmz = self._blk_gsum_z[k]
            g_norm = math.sqrt(gmx * gmx + gmy * gmy + gmz * gmz)
            if g_norm > 1e-9:
                inv_g_norm = 1.0 / g_norm
                gbx = gmx * inv_g_norm
                gby = gmy * inv_g_norm
                gbz = gmz * inv_g_norm

                gx_buf = self._blk_gx_buf[k]
                gy_buf = self._blk_gy_buf[k]
                gz_buf = self._blk_gz_buf[k]
                max_tilt_deg = 0.0
                rad_to_deg = self._RAD_TO_DEG
                for i in range(n_fresh):
                    gx = gx_buf[i]
                    gy = gy_buf[i]
                    gz = gz_buf[i]
                    cx = gy * gbz - gz * gby
                    cy = gz * gbx - gx * gbz
                    cz = gx * gby - gy * gbx
                    dot = gx * gbx + gy * gby + gz * gbz
                    tilt_deg = math.atan2(math.sqrt(cx * cx + cy * cy + cz * cz), dot) * rad_to_deg
                    if tilt_deg > max_tilt_deg:
                        max_tilt_deg = tilt_deg

                wxz_rms = math.sqrt(self._blk_wxz_sq_sum[k] / n_fresh)
                acc_rms = math.sqrt(self._blk_acc_sq_sum[k] / n_fresh)
                wy_blk_mean = self._blk_wy_sum[k] / valid_dt
                if (
                    max_tilt_deg < self.BLK_MAX_TILT_EXCURSION_DEG
                    and wxz_rms < self.BLK_MAX_WXZ_RMS_DPS
                    and acc_rms < self.BLK_MAX_ACC_RMS_MPS2
                    and abs(wy_blk_mean) < self.BLK_MAX_WY_ABS_DPM
                ):
                    vetoed = False
                    if abs(wy_blk_mean) > self.STFT_WY_ABS_MIN_DPM:
                        stft_n = self._stft_count[k]
                        if stft_n >= self.STFT_MIN_SAMPLES:
                            ring = self._stft_wy_ring[k]
                            start = 0 if stft_n < self.STFT_WIN_CAP else self._stft_write_idx[k]
                            first_part = min(stft_n, self.STFT_WIN_CAP - start)
                            seg = np.empty(stft_n, dtype=np.float64)
                            seg[:first_part] = ring[start : start + first_part]
                            if first_part < stft_n:
                                seg[first_part:] = ring[: stft_n - first_part]
                            self.computeStftStatsLocked(seg)
                            ratio_dc_ac_post = self._last_stft_p_dc_ac / (self._last_stft_p_post + 1.0)
                            is_stationary_const_bias = (
                                abs(self._last_stft_dc_signed) <= self.STFT_CONST_BIAS_MAX_DPM
                                and abs(wy_blk_mean) <= self.STFT_CONST_BIAS_MAX_DPM
                                and self._last_stft_half_diff_dpm <= self.STFT_CONST_BIAS_HALF_DIFF_MAX_DPM
                                and ratio_dc_ac_post <= self.STFT_RATIO_VETO
                            )
                            if (not is_stationary_const_bias) and self._last_stft_ratio_dc_post > self.STFT_RATIO_VETO:
                                vetoed = True
                                self._stft_veto_count[k] += 1

                    if not vetoed:
                        x = self._x_cur[k]
                        y_pred = gbx * x[0] + gby * x[1] + gbz * x[2]
                        abs_res = abs(wy_blk_mean - y_pred)
                        huber = (
                            1.0
                            if abs_res <= self.HUBER_DELTA_BLK_DPM
                            else self.HUBER_DELTA_BLK_DPM / (abs_res if abs_res > 1e-6 else 1e-6)
                        )
                        if exp_samples < self.BLK_SAMPLES:
                            base_blk_sigma = self.SIGMA_BLK_DPM * math.sqrt(
                                float(self.BLK_SAMPLES) / exp_samples
                            )
                        else:
                            base_blk_sigma = self.SIGMA_BLK_DPM
                        sig_eff = base_blk_sigma * (1.0 + 0.35 * (wxz_rms / 1.5))
                        w = huber / (sig_eff * sig_eff)

                        h0, h1, h2 = gbx, gby, gbz
                        a = self._a_flat[k]
                        c = self._c_vec[k]
                        wy_w = w * wy_blk_mean
                        c[0] += wy_w * h0
                        c[1] += wy_w * h1
                        c[2] += wy_w * h2
                        a[0] += w * h0 * h0
                        a[1] += w * h0 * h1
                        a[2] += w * h0 * h2
                        a[5] += w * h1 * h0
                        a[6] += w * h1 * h1
                        a[7] += w * h1 * h2
                        a[10] += w * h2 * h0
                        a[11] += w * h2 * h1
                        a[12] += w * h2 * h2

                        self._any_data_observed[k] = True
                        self._blk5_admitted_count[k] += 1
                        self._last_admitted_blk5_time_s[k] = self._total_time_s
                        self._high_motion_since_blk5_s[k] = 0.0
                        admitted = True

        if admitted or self._any_data_observed[k]:
            self.solveRlsAndNoiseCov(k)
            if freshNow and self._has_valid_gpcb[k]:
                self._est_drift_dpm[k] = self.evalShrinkageLocked(k, self._latest_g_pcb[k])

        self._reset_slot_block_accumulators_locked(k)

        if (not hasWaist) and k == IMU_HIP:
            self._est_drift_dpm[IMU_WAIST] = self._est_drift_dpm[IMU_HIP]
            self._applied_seated_deg[IMU_WAIST] = self._applied_seated_deg[IMU_HIP]
            self._learned_axis_count[IMU_WAIST] = self._learned_axis_count[IMU_HIP]
            self._blk5_admitted_count[IMU_WAIST] = self._blk5_admitted_count[IMU_HIP]
            self._stft_veto_count[IMU_WAIST] = self._stft_veto_count[IMU_HIP]
            self._svf_anchor_count[IMU_WAIST] = self._svf_anchor_count[IMU_HIP]

    # ------------------------------------------------------------------
    # Relaxed torso consensus safety fence
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_circular_median3_deg(a0: float, a1: float, a2: float) -> float:
        inv_r2d = 1.0 / SeatedLyingDriftEstimator._RAD_TO_DEG
        r0 = a0 * inv_r2d
        r1 = a1 * inv_r2d
        r2 = a2 * inv_r2d
        sum_sin = math.sin(r0) + math.sin(r1) + math.sin(r2)
        sum_cos = math.cos(r0) + math.cos(r1) + math.cos(r2)
        mu = math.atan2(sum_sin, sum_cos) * SeatedLyingDriftEstimator._RAD_TO_DEG
        d0 = _wrap_deg_scalar(a0 - mu)
        d1 = _wrap_deg_scalar(a1 - mu)
        d2 = _wrap_deg_scalar(a2 - mu)
        if (d0 - d1) * (d2 - d0) >= 0.0:
            d_med = d0
        elif (d1 - d0) * (d2 - d1) >= 0.0:
            d_med = d1
        else:
            d_med = d2
        return _wrap_deg_scalar(mu + d_med)

    def stepTorsoFenceLocked(
        self,
        dt: float,
        hasWaist: bool,
        freshMask: Sequence[bool],
        adjYawDeg: Sequence[float],
        adjUpY: Sequence[float],
        curAppliedYawDeg: Sequence[float],
        outDeltaAppliedDeg: MutableSequence[float],
        opticalMask: int,
    ) -> None:
        """Relaxed torso consensus safety fence across HIP, WAIST, CHEST (``kt:1030-1112``)."""
        if (not self.torsoSafetyFenceEnabled) or (not hasWaist):
            self._reset_fence_locked()
            return
        if not (freshMask[0] and freshMask[1] and freshMask[2]):
            return
        up0 = float(adjUpY[0]); up1 = float(adjUpY[1]); up2 = float(adjUpY[2])
        y0 = float(adjYawDeg[0]); y1 = float(adjYawDeg[1]); y2 = float(adjYawDeg[2])
        a0 = float(curAppliedYawDeg[0]); a1 = float(curAppliedYawDeg[1]); a2 = float(curAppliedYawDeg[2])
        if not (
            math.isfinite(up0) and math.isfinite(up1) and math.isfinite(up2)
            and math.isfinite(y0) and math.isfinite(y1) and math.isfinite(y2)
            and math.isfinite(a0) and math.isfinite(a1) and math.isfinite(a2)
        ):
            return
        if up0 <= self.FENCE_R_HIP_Y_MIN or up1 <= self.FENCE_R_HIP_Y_MIN or up2 <= self.FENCE_R_CHEST_Y_MIN:
            self._fence_excess_s[0] = 0.0
            self._fence_excess_s[1] = 0.0
            self._fence_excess_s[2] = 0.0
            return

        ty = self._torso_y_eff
        ty[0] = _wrap_deg_scalar(y0 + a0)
        ty[1] = _wrap_deg_scalar(y1 + a1)
        ty[2] = _wrap_deg_scalar(y2 + a2)

        if not self._fence_armed:
            if self._fence_locked_out:
                return
            d01 = abs(_wrap_deg_scalar(ty[0] - ty[1]))
            d02 = abs(_wrap_deg_scalar(ty[0] - ty[2]))
            d12 = abs(_wrap_deg_scalar(ty[1] - ty[2]))
            spread = d01 if d01 >= d02 else d02
            if d12 > spread:
                spread = d12
            if spread <= self.FENCE_MAX_INIT_SPREAD_DEG:
                self._fence_armed = True
            else:
                self._fence_locked_out = True
                return

        ref_y = self._compute_circular_median3_deg(ty[0], ty[1], ty[2])
        max_slew = self.FENCE_SLEW_DPS * dt
        deadband = self.FENCE_DEADBAND_DEG
        hold_s = self.FENCE_HOLD_S
        excess = self._fence_excess_s
        applied = self._applied_seated_deg
        for k in range(3):
            if ((opticalMask >> k) & 1) != 0:
                excess[k] = 0.0
                continue
            err = _wrap_deg_scalar(ty[k] - ref_y)
            abs_err = abs(err)
            if abs_err > deadband:
                excess[k] += dt
                if excess[k] >= hold_s:
                    over = abs_err - deadband
                    step_mag = over if over < max_slew else max_slew
                    fence_delta = -step_mag if err > 0.0 else step_mag
                    outDeltaAppliedDeg[k] = float(outDeltaAppliedDeg[k]) + fence_delta
                    applied[k] += fence_delta
            elif abs_err <= deadband - 1.0:
                excess[k] = 0.0

    # ------------------------------------------------------------------
    # Hot-path 200 Hz tick step (pure Python scalar FP64)
    # ------------------------------------------------------------------

    def stepTick(
        self,
        dtS: float,
        seatedPosture: bool,
        hasWaist: bool,
        hasLeftArm: bool,
        hasRightArm: bool,
        rawQx: Sequence[float],
        rawQy: Sequence[float],
        rawQz: Sequence[float],
        rawQw: Sequence[float],
        accNormMps2: Sequence[float],
        freshMask: Sequence[bool],
        adjYawDeg: Sequence[float],
        adjUpY: Sequence[float],
        curAppliedYawDeg: Sequence[float],
        outDeltaAppliedDeg: MutableSequence[float],
        opticalSlotMask: int | None = None,
    ) -> None:
        """Advance estimator by ``dtS`` seconds (``SeatedLyingDriftEstimator.kt:1118-1422``)."""
        if opticalSlotMask is None:
            eff_optical_mask = self._optical_slot_mask_bits & 0x1FF
        else:
            eff_optical_mask = int(opticalSlotMask) & 0x1FF
        self._optical_slot_mask_bits = eff_optical_mask

        for k in range(NUM_IMUS):
            outDeltaAppliedDeg[k] = 0.0

        dt_in = float(dtS)
        if (
            (not self.enabled)
            or self.pausedForTracking
            or self.pausedForCalibration
            or (not math.isfinite(dt_in))
            or dt_in <= 0.0
        ):
            desired_active = (
                self.enabled
                and (not self.pausedForTracking)
                and (not self.pausedForCalibration)
                and self._seated_active_state
            )
            if (
                self.latestTelemetry.enabled != self.enabled
                or self.latestTelemetry.seatedPostureActive != desired_active
            ):
                if not self.enabled:
                    self._seated_active_state = False
                    self._clear_all_transient_signals_locked()
                    self._reset_fence_locked()
                self._publish_telemetry_locked()
            return

        gap_detected = dt_in > self.MAX_STEP_DT_S
        dt = self.MAX_STEP_DT_S if gap_detected else dt_in
        if gap_detected:
            self._clear_all_transient_signals_locked()
            self._reset_fence_locked()

        prev_seated = self._seated_active_state
        seated_flag = bool(seatedPosture)
        self._seated_active_state = seated_flag
        if prev_seated != seated_flag:
            self._reset_fence_locked()

        self._total_time_s += dt
        self._bin_accum_dt_s += dt
        run_bin = self._bin_accum_dt_s >= self.BIN_TRIGGER_S
        if run_bin:
            bin_dt = self._bin_accum_dt_s
            self._bin_accum_dt_s = 0.0
        else:
            bin_dt = 0.0

        dt_min = dt / 60.0
        if run_bin:
            if (eff_optical_mask & 1) == 0:
                a0_raw = float(accNormMps2[0])
                hip_fresh = bool(freshMask[0]) and math.isfinite(a0_raw)
                acc0 = abs(a0_raw) if hip_fresh else 0.0
            else:
                # M1 (Vive HIP) fallback: pick first available physical IMU accel in
                # [WAIST(1), CHEST(2), max(L_TH(3), R_TH(4))]
                hip_fresh = False
                acc0 = 0.0
                if (
                    hasWaist
                    and ((eff_optical_mask >> IMU_WAIST) & 1) == 0
                    and bool(freshMask[IMU_WAIST])
                    and math.isfinite(float(accNormMps2[IMU_WAIST]))
                ):
                    hip_fresh = True
                    acc0 = abs(float(accNormMps2[IMU_WAIST]))
                elif (
                    ((eff_optical_mask >> IMU_CHEST) & 1) == 0
                    and bool(freshMask[IMU_CHEST])
                    and math.isfinite(float(accNormMps2[IMU_CHEST]))
                ):
                    hip_fresh = True
                    acc0 = abs(float(accNormMps2[IMU_CHEST]))
                else:
                    best_th = -1.0
                    if (
                        ((eff_optical_mask >> IMU_L_THIGH) & 1) == 0
                        and bool(freshMask[IMU_L_THIGH])
                        and math.isfinite(float(accNormMps2[IMU_L_THIGH]))
                    ):
                        v = abs(float(accNormMps2[IMU_L_THIGH]))
                        if v > best_th:
                            best_th = v
                    if (
                        ((eff_optical_mask >> IMU_R_THIGH) & 1) == 0
                        and bool(freshMask[IMU_R_THIGH])
                        and math.isfinite(float(accNormMps2[IMU_R_THIGH]))
                    ):
                        v = abs(float(accNormMps2[IMU_R_THIGH]))
                        if v > best_th:
                            best_th = v
                    if best_th >= 0.0:
                        hip_fresh = True
                        acc0 = best_th

            w_idx = self._hip5s_write_idx
            self._hip5s_acc_sq_ring[w_idx] = acc0 * acc0
            self._hip5s_fresh_ring[w_idx] = hip_fresh
            w_idx += 1
            if w_idx == self.BLK_SAMPLES:
                w_idx = 0
            self._hip5s_write_idx = w_idx
            if self._hip5s_count < self.BLK_SAMPLES:
                self._hip5s_count += 1
            if hip_fresh:
                self._push_hip_walk_sample_locked(acc0)

        hip_phase_base = self._blk_sample_idx[0]
        total_time = self._total_time_s
        hip_walk_now = self._hip_walk_active_now
        r_scr = self._r_cur_scratch
        w_scr = self._omega_scratch
        _isfinite = math.isfinite
        _sqrt = math.sqrt
        prev_slot_active = self._prev_slot_active
        slot_fresh_this = self._slot_fresh_this_tick
        est_drift_dpm = self._est_drift_dpm
        latest_g_pcb = self._latest_g_pcb
        has_valid_gpcb = self._has_valid_gpcb
        phi_pcb = self._phi_pcb
        phi_walk = self._phi_walk
        x_cur_all = self._x_cur
        cov_b_all = self._cov_b_noise
        a_inv_all = self._a_inv_flat
        blk5_cnt_all = self._blk5_admitted_count
        last_adm_all = self._last_admitted_blk5_time_s
        high_mot_all = self._high_motion_since_blk5_s
        theta_pred_all = self._theta_pred_deg
        app_seated_all = self._applied_seated_deg
        z_db = self.Z_DB
        db_floor = self.DB_FLOOR_DPM
        cap_rate = self.CAP_RATE_DPM
        min_blk_arm = self.MIN_BLK5_APPLY_ARM
        min_blk_body = self.MIN_BLK5_APPLY_BODY_LEG
        stale_arm = self.ACTIVE_BLK5_STALE_S_ARM
        stale_body = self.ACTIVE_BLK5_STALE_S_BODY_LEG
        hm_lim_arm = self.ACTIVE_ARM_HIGH_MOTION_LIMIT_S

        for k in range(NUM_IMUS):
            optical_k = ((eff_optical_mask >> k) & 1) != 0
            if optical_k:
                active = False
            elif k == IMU_WAIST:
                active = hasWaist
            elif k == IMU_L_UA:
                active = hasLeftArm
            elif k == IMU_R_UA:
                active = hasRightArm
            else:
                active = True

            if not active:
                if prev_slot_active[k]:
                    prev_slot_active[k] = False
                    self._has_prev_bin_r[k] = False
                    self._dt_since_prev_r[k] = 0.0
                    high_mot_all[k] = 0.0
                    self._clear_stft_slot_locked(k)
                    self._reset_slot_block_accumulators_locked(k)
                    start_idx = self._initial_blk_sample_idx(k)
                    self._blk_sample_idx[k] = start_idx
                    self._blk_expected_samples[k] = self.BLK_SAMPLES - start_idx
                slot_fresh_this[k] = False
                est_drift_dpm[k] = 0.0
                if optical_k:
                    outDeltaAppliedDeg[k] = 0.0
                    app_seated_all[k] = 0.0
                    theta_pred_all[k] = 0.0
                continue

            if not prev_slot_active[k]:
                prev_slot_active[k] = True
                start_idx = (
                    (hip_phase_base + k * 14) % self.BLK_SAMPLES
                    if self._stagger_blocks
                    else hip_phase_base
                )
                self._blk_sample_idx[k] = start_idx
                self._blk_expected_samples[k] = self.BLK_SAMPLES - start_idx

            qx = rawQx[k]
            qy = rawQy[k]
            qz = rawQz[k]
            qw = rawQw[k]
            n2 = qx * qx + qy * qy + qz * qz + qw * qw
            quat_finite = (
                _isfinite(qx)
                and _isfinite(qy)
                and _isfinite(qz)
                and _isfinite(qw)
                and (n2 > 1e-12)
            )
            fresh_k = bool(freshMask[k]) and quat_finite
            slot_fresh_this[k] = fresh_k

            # Compute g_pcb (row 1 of R_pcb) in pure scalar FP64
            need_full_r = run_bin and fresh_k
            if fresh_k or (not has_valid_gpcb[k]):
                if quat_finite:
                    inv = 1.0 / _sqrt(n2)
                    nx = qx * inv
                    ny = qy * inv
                    nz = qz * inv
                    nw = qw * inv
                    xx = nx * nx
                    zz = nz * nz
                    xy = nx * ny
                    yz = ny * nz
                    xw = nx * nw
                    zw = nz * nw
                    r3 = 2.0 * (xy + zw)
                    r4 = 1.0 - 2.0 * (xx + zz)
                    r5 = 2.0 * (yz - xw)
                    gn = _sqrt(r3 * r3 + r4 * r4 + r5 * r5)
                    inv_g = 1.0 / (gn if gn > 1e-12 else 1e-12)
                    g_slot = latest_g_pcb[k]
                    g_slot[0] = r3 * inv_g
                    g_slot[1] = r4 * inv_g
                    g_slot[2] = r5 * inv_g
                    has_valid_gpcb[k] = True
                    if need_full_r:
                        yy = ny * ny
                        xz = nx * nz
                        yw = ny * nw
                        r_scr[0] = 1.0 - 2.0 * (yy + zz)
                        r_scr[1] = 2.0 * (xy - zw)
                        r_scr[2] = 2.0 * (xz + yw)
                        r_scr[3] = r3
                        r_scr[4] = r4
                        r_scr[5] = r5
                        r_scr[6] = 2.0 * (xz - yw)
                        r_scr[7] = 2.0 * (yz + xw)
                        r_scr[8] = 1.0 - 2.0 * (xx + yy)

            if fresh_k and has_valid_gpcb[k]:
                g_slot = latest_g_pcb[k]
                g0 = g_slot[0]
                g1 = g_slot[1]
                g2 = g_slot[2]
                p = phi_pcb[k]
                p[0] += g0 * dt_min
                p[1] += g1 * dt_min
                p[2] += g2 * dt_min
                if hip_walk_now:
                    phi_walk[k] += dt_min
                # Inline evalShrinkageLocked with zero-bias fast path
                b = x_cur_all[k]
                b0 = b[0]
                b1 = b[1]
                b2 = b[2]
                if b0 == 0.0 and b1 == 0.0 and b2 == 0.0:
                    r_shrunk = 0.0
                elif _isfinite(b0) and _isfinite(b1) and _isfinite(b2) and _isfinite(g0) and _isfinite(g1) and _isfinite(g2):
                    r_raw = g0 * b0 + g1 * b1 + g2 * b2
                    cov = cov_b_all[k]
                    var_noise = (
                        g0 * (cov[0] * g0 + cov[1] * g1 + cov[2] * g2)
                        + g1 * (cov[3] * g0 + cov[4] * g1 + cov[5] * g2)
                        + g2 * (cov[6] * g0 + cov[7] * g1 + cov[8] * g2)
                    )
                    if blk5_cnt_all[k] == 0:
                        a_inv = a_inv_all[k]
                        var_post = (
                            g0 * (a_inv[0] * g0 + a_inv[1] * g1 + a_inv[2] * g2)
                            + g1 * (a_inv[5] * g0 + a_inv[6] * g1 + a_inv[7] * g2)
                            + g2 * (a_inv[10] * g0 + a_inv[11] * g1 + a_inv[12] * g2)
                        )
                        var_r = var_post if var_post > var_noise else var_noise
                    else:
                        var_r = var_noise
                    if _isfinite(r_raw) and _isfinite(var_r):
                        z_sig = z_db * (_sqrt(var_r) if var_r > 0.0 else 0.0)
                        db_eff = z_sig if z_sig > db_floor else db_floor
                        abs_raw = abs(r_raw)
                        if abs_raw <= db_eff:
                            r_shrunk = 0.0
                        else:
                            ratio = db_eff / abs_raw
                            gain = 1.0 - ratio * ratio
                            if gain < 0.0:
                                gain = 0.0
                            mag = abs_raw * gain
                            if mag > cap_rate:
                                mag = cap_rate
                            r_shrunk = mag if r_raw >= 0.0 else -mag
                    else:
                        r_shrunk = 0.0
                else:
                    r_shrunk = 0.0
                est_drift_dpm[k] = r_shrunk

                if seated_flag:
                    is_arm = k >= IMU_L_UA
                    min_blk = min_blk_arm if is_arm else min_blk_body
                    stale_lim = stale_arm if is_arm else stale_body
                    if (
                        blk5_cnt_all[k] >= min_blk
                        and (total_time - last_adm_all[k]) <= stale_lim
                        and ((not is_arm) or high_mot_all[k] <= hm_lim_arm)
                    ):
                        d_theta_pred = (r_shrunk / 60.0) * dt
                        theta_pred_all[k] += d_theta_pred
                        delta_applied = -d_theta_pred
                        outDeltaAppliedDeg[k] = delta_applied
                        app_seated_all[k] += delta_applied
            elif not fresh_k:
                est_drift_dpm[k] = 0.0

            if run_bin:
                self._blk_dt_sum[k] += bin_dt
                self._blk_sample_idx[k] += 1
                if fresh_k:
                    prev_r = self._prev_bin_r[k]
                    if not self._has_prev_bin_r[k]:
                        prev_r[:] = r_scr
                        self._has_prev_bin_r[k] = True
                        self._dt_since_prev_r[k] = 0.0
                    else:
                        omega_dt = self._dt_since_prev_r[k] + bin_dt
                        self._dt_since_prev_r[k] = 0.0
                        if omega_dt > self.MAX_STEP_DT_S:
                            prev_r[:] = r_scr
                        else:
                            self.safeSo3LogVec(r_scr, prev_r, omega_dt, w_scr)
                            wx = w_scr[0]
                            wy_dps = w_scr[1]
                            wz = w_scr[2]
                            wy_dpm = wy_dps * 60.0
                            omega_mag_sq = wx * wx + wy_dps * wy_dps + wz * wz
                            acc_val = float(accNormMps2[k])
                            acc_finite = math.isfinite(acc_val)
                            abs_acc_k = abs(acc_val) if acc_finite else 0.0
                            if (
                                omega_mag_sq > self.ARM_HIGH_MOTION_OMEGA_DPS_SQ
                                or abs_acc_k > self.ARM_HIGH_MOTION_ACC_MPS2
                            ):
                                hm = self._high_motion_since_blk5_s[k] + omega_dt
                                self._high_motion_since_blk5_s[k] = (
                                    hm if hm < self.ACTIVE_ARM_HIGH_MOTION_CAP_S else self.ACTIVE_ARM_HIGH_MOTION_CAP_S
                                )
                            self._push_sample_to_stft_locked(k, wy_dpm)

                            if acc_finite:
                                n_f = self._blk_fresh_count[k]
                                if n_f < self.BLK_SAMPLES:
                                    g_slot = self._latest_g_pcb[k]
                                    gx = g_slot[0]
                                    gy = g_slot[1]
                                    gz = g_slot[2]
                                    self._blk_gx_buf[k][n_f] = gx
                                    self._blk_gy_buf[k][n_f] = gy
                                    self._blk_gz_buf[k][n_f] = gz
                                    self._blk_gsum_x[k] += gx
                                    self._blk_gsum_y[k] += gy
                                    self._blk_gsum_z[k] += gz
                                    self._blk_fresh_count[k] = n_f + 1
                                    self._blk_wy_sum[k] += wy_dpm * omega_dt
                                    self._blk_valid_dt_sum[k] += omega_dt
                                    self._blk_wxz_sq_sum[k] += wx * wx + wz * wz
                                    self._blk_acc_sq_sum[k] += acc_val * acc_val
                            prev_r[:] = r_scr
                elif self._has_prev_bin_r[k]:
                    self._dt_since_prev_r[k] += bin_dt

        if seated_flag:
            self.stepTorsoFenceLocked(
                dt=dt,
                hasWaist=hasWaist,
                freshMask=freshMask,
                adjYawDeg=adjYawDeg,
                adjUpY=adjUpY,
                curAppliedYawDeg=curAppliedYawDeg,
                outDeltaAppliedDeg=outDeltaAppliedDeg,
                opticalMask=eff_optical_mask,
            )

        if not hasWaist:
            self._slot_fresh_this_tick[IMU_WAIST] = self._slot_fresh_this_tick[IMU_HIP]
            outDeltaAppliedDeg[IMU_WAIST] = outDeltaAppliedDeg[IMU_HIP]
            self._est_drift_dpm[IMU_WAIST] = self._est_drift_dpm[IMU_HIP]
            if seated_flag and self._slot_fresh_this_tick[IMU_HIP]:
                self._applied_seated_deg[IMU_WAIST] = self._applied_seated_deg[IMU_HIP]

        any_blk5_completed = False
        if run_bin:
            hip_dyn_cached = False
            hip_dyn_ok = True
            for k in range(NUM_IMUS):
                if ((eff_optical_mask >> k) & 1) != 0 or (
                    not self._is_slot_active(k, hasWaist, hasLeftArm, hasRightArm)
                ):
                    continue
                if self._blk_sample_idx[k] >= self.BLK_SAMPLES:
                    if not hip_dyn_cached:
                        hip_dyn_ok = self._compute_hip_dynamic_ok_locked()
                        hip_dyn_cached = True
                    self.evaluateSlotBlk5Locked(k, hip_dyn_ok, hasWaist, self._slot_fresh_this_tick[k])
                    any_blk5_completed = True

        if any_blk5_completed or prev_seated != seated_flag or self.latestTelemetry.enabled != self.enabled:
            self._publish_telemetry_locked()

    # ------------------------------------------------------------------
    # SVF4 anchor feeding
    # ------------------------------------------------------------------

    def feedSvfAnchors(
        self,
        svfCorObsDeg: Sequence[float],
        svfMaskObs: Sequence[bool],
        svfNodeInfo: Sequence[float],
        svfChInfo: float,
        minEdgeInfo: float,
        dropWaist: bool,
        dropLeftArm: bool,
        dropRightArm: bool,
        opticalSlotMask: int | None = None,
    ) -> None:
        """Feed AutoHeading SVF4 room-anchored heading observations into 5-state RLS (``kt:1429-1520``)."""
        if (not self.enabled) or self.pausedForTracking or self.pausedForCalibration:
            return
        ch_info = float(svfChInfo)
        min_info = float(minEdgeInfo)
        if (not math.isfinite(ch_info)) or ch_info < min_info * 0.5:
            return

        if opticalSlotMask is None:
            eff_optical_mask = self._optical_slot_mask_bits & 0x1FF
        else:
            eff_optical_mask = int(opticalSlotMask) & 0x1FF

        any_updated = False
        for k in range(NUM_IMUS):
            if ((eff_optical_mask >> k) & 1) != 0:
                continue
            if dropWaist and k == IMU_WAIST:
                continue
            if dropLeftArm and k == IMU_L_UA:
                continue
            if dropRightArm and k == IMU_R_UA:
                continue
            if not bool(svfMaskObs[k]):
                continue

            cor_deg = float(svfCorObsDeg[k])
            if not math.isfinite(cor_deg):
                continue

            node_inf_raw = float(svfNodeInfo[k])
            if not math.isfinite(node_inf_raw):
                continue
            inf_k = max(node_inf_raw, ch_info) if k == IMU_CHEST else node_inf_raw
            if (not math.isfinite(inf_k)) or inf_k < min_info:
                continue

            p = self._phi_pcb[k]
            p_norm = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
            if p_norm < 1e-4 and self._phi_walk[k] < 1e-4:
                continue

            if self._total_time_s - self._last_svf_anchor_time_s[k] < self.MIN_SVF_ANCHOR_SPACING_S:
                continue

            obs_pos = -cor_deg
            if not self._has_last_svf_obs[k]:
                self._has_last_svf_obs[k] = True
                y_svf = obs_pos
            else:
                prev = self._last_svf_unwrapped_deg[k]
                y_svf = prev + _wrap_deg_scalar(obs_pos - prev)
            self._last_svf_unwrapped_deg[k] = y_svf
            self._last_svf_anchor_time_s[k] = self._total_time_s

            if k <= IMU_CHEST:
                base_svf_sigma = self.SIGMA_SVF_DEG
            elif k <= IMU_R_SHIN:
                base_svf_sigma = self.SIGMA_SVF_LEG_DEG
            else:
                base_svf_sigma = self.SIGMA_SVF_ARM_DEG
            sig_eff = base_svf_sigma * max(1.0, math.sqrt(300.0 / inf_k))
            w_svf = 1.0 / (sig_eff * sig_eff)

            h = np.array((p[0], p[1], p[2], self._phi_walk[k], 1.0), dtype=np.float64)
            self._c_vec[k] += (w_svf * y_svf) * h
            self._a_flat[k] += (w_svf * np.outer(h, h)).ravel()

            self._any_data_observed[k] = True
            self._svf_anchor_count[k] += 1
            self.solveRlsAndNoiseCov(k)
            if self._has_valid_gpcb[k]:
                self._est_drift_dpm[k] = self.evalShrinkageLocked(k, self._latest_g_pcb[k])
            any_updated = True

        if any_updated:
            self._publish_telemetry_locked()

    # ------------------------------------------------------------------
    # Lifecycle resets & pause controls
    # ------------------------------------------------------------------

    def onYawReset(self) -> None:
        """Yaw reset: Schur-marginalize ``c_0`` & ``b_walk``, zero applied offsets (``kt:1526-1545``)."""
        opt_mask = self._optical_slot_mask_bits
        for k in range(NUM_IMUS):
            self.schurResetC0(k)
            self.schurMarginalizeBWalk(k)
            self.solveRlsAndNoiseCov(k)
            self._applied_seated_deg[k] = 0.0
            self._theta_pred_deg[k] = 0.0
            self._high_motion_since_blk5_s[k] = 0.0
            if (not self._is_optical_slot(k, opt_mask)) and self._has_valid_gpcb[k]:
                self._est_drift_dpm[k] = self.evalShrinkageLocked(k, self._latest_g_pcb[k])
            else:
                self._est_drift_dpm[k] = 0.0
        self._clear_all_transient_signals_locked()
        self._reset_fence_locked()
        self._publish_telemetry_locked()

    def onMountingReset(self) -> None:
        """Mounting reset: delegates to ``onYawReset`` (``kt:1551-1553``)."""
        self.onYawReset()

    def onRecenterShift(self) -> None:
        """Playspace recenter shift: Schur-marginalize ``c_0`` preserving ``b_pcb`` & applied offsets (``kt:1559-1574``)."""
        opt_mask = self._optical_slot_mask_bits
        for k in range(NUM_IMUS):
            self.schurResetC0(k)
            self.solveRlsAndNoiseCov(k)
            if (not self._is_optical_slot(k, opt_mask)) and self._has_valid_gpcb[k]:
                self._est_drift_dpm[k] = self.evalShrinkageLocked(k, self._latest_g_pcb[k])
            else:
                self._est_drift_dpm[k] = 0.0
        self._clear_all_transient_signals_locked()
        self._reset_fence_locked()
        self._publish_telemetry_locked()

    def onFullReset(self) -> None:
        """Full cold reset: wipe all RLS priors, learned biases, counters, rings, and applied offsets (``kt:1579-1615``)."""
        self._total_time_s = 0.0
        self._seated_active_state = False
        for k in range(NUM_IMUS):
            self._a_flat[k][:] = self._a_prior_flat
            self._c_vec[k].fill(0.0)
            self._x_cur_np[k].fill(0.0)
            self._l_flat[k].fill(0.0)
            self._a_obs_flat[k].fill(0.0)
            self._x_cur[k] = [0.0] * self.RLS_DIM
            self._cov_b_noise[k] = [0.0] * 9
            self._a_inv_flat[k] = [0.0] * self._RLS_MAT_SIZE
            self._phi_pcb[k] = [0.0, 0.0, 0.0]
            self._phi_walk[k] = 0.0
            self._any_data_observed[k] = False
            self._has_last_svf_obs[k] = False
            self._last_svf_unwrapped_deg[k] = 0.0
            self._last_svf_anchor_time_s[k] = float("-inf")
            self._est_drift_dpm[k] = 0.0
            self._applied_seated_deg[k] = 0.0
            self._theta_pred_deg[k] = 0.0
            self._learned_axis_count[k] = 0
            self._blk5_admitted_count[k] = 0
            self._last_admitted_blk5_time_s[k] = float("-inf")
            self._high_motion_since_blk5_s[k] = 0.0
            self._stft_veto_count[k] = 0
            self._svf_anchor_count[k] = 0
            self._prev_slot_active[k] = False
            self._has_valid_gpcb[k] = False
            self._latest_g_pcb[k] = [0.0, 0.0, 0.0]
            self._prev_bin_r[k] = [0.0] * 9
        self._clear_all_transient_signals_locked()
        self._reset_fence_locked()
        self._publish_telemetry_locked()

    def reset(self) -> None:
        """Convenience alias for ``onFullReset()``."""
        self.onFullReset()

    def setPausedForTracking(self, paused: bool) -> None:
        paused_b = bool(paused)
        if self.pausedForTracking == paused_b:
            return
        self.pausedForTracking = paused_b
        if paused_b:
            self._reset_partial_block_locked()
            self._reset_fence_locked()
            self._publish_telemetry_locked()
        else:
            self.onUnpauseTracking()

    def setPausedForCalibration(self, paused: bool) -> None:
        paused_b = bool(paused)
        if self.pausedForCalibration == paused_b:
            return
        self.pausedForCalibration = paused_b
        if paused_b:
            for k in range(NUM_IMUS):
                self.schurResetC0(k)
                self.solveRlsAndNoiseCov(k)
                self._applied_seated_deg[k] = 0.0
                self._theta_pred_deg[k] = 0.0
        self._clear_all_transient_signals_locked()
        self._reset_fence_locked()
        self._publish_telemetry_locked()

    def onUnpauseTracking(self) -> None:
        self.pausedForTracking = False
        self._reset_partial_block_locked()
        self._reset_fence_locked()
        self._publish_telemetry_locked()

    # ------------------------------------------------------------------
    # Telemetry & state getters
    # ------------------------------------------------------------------

    def _publish_telemetry_locked(self) -> None:
        write_idx = self._telemetry_write_idx
        dst = self._telemetry_slots[write_idx]
        self._telemetry_write_idx = write_idx ^ 1

        en = self.enabled
        active_posture = (
            en
            and (not self.pausedForTracking)
            and (not self.pausedForCalibration)
            and self._seated_active_state
        )
        active_cnt = 0
        for k in range(NUM_IMUS):
            x = self._x_cur[k]
            drift = self._est_drift_dpm[k]
            dst.estDriftDpm[k] = drift
            dst.appliedSeatedDeg[k] = self._applied_seated_deg[k]
            dst.learnedAxisCount[k] = self._learned_axis_count[k]
            dst.bPcbNormDpm[k] = math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
            dst.bWalkDpm[k] = x[3]
            dst.blk5AdmittedCount[k] = self._blk5_admitted_count[k]
            dst.stftVetoCount[k] = self._stft_veto_count[k]
            dst.svfAnchorCount[k] = self._svf_anchor_count[k]
            if active_posture and abs(drift) > 0.0:
                active_cnt += 1

        dst.enabled = en
        dst.seatedPostureActive = active_posture
        dst.activeSeatedCount = active_cnt
        self.latestTelemetry = dst

    def getTelemetry(self, copyArrays: bool = True) -> SeatedDriftTelemetry:
        if not copyArrays:
            return self.latestTelemetry
        en = self.enabled
        active_posture = (
            en
            and (not self.pausedForTracking)
            and (not self.pausedForCalibration)
            and self._seated_active_state
        )
        active_cnt = 0
        est_copy = np.empty(NUM_IMUS, dtype=np.float64)
        app_copy = np.empty(NUM_IMUS, dtype=np.float64)
        ax_copy = np.empty(NUM_IMUS, dtype=np.int32)
        bnorm_copy = np.empty(NUM_IMUS, dtype=np.float64)
        bwalk_copy = np.empty(NUM_IMUS, dtype=np.float64)
        blk5_copy = np.empty(NUM_IMUS, dtype=np.int64)
        veto_copy = np.empty(NUM_IMUS, dtype=np.int64)
        svf_copy = np.empty(NUM_IMUS, dtype=np.int64)
        for k in range(NUM_IMUS):
            x = self._x_cur[k]
            drift = self._est_drift_dpm[k]
            est_copy[k] = drift
            app_copy[k] = self._applied_seated_deg[k]
            ax_copy[k] = self._learned_axis_count[k]
            bnorm_copy[k] = math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
            bwalk_copy[k] = x[3]
            blk5_copy[k] = self._blk5_admitted_count[k]
            veto_copy[k] = self._stft_veto_count[k]
            svf_copy[k] = self._svf_anchor_count[k]
            if active_posture and abs(drift) > 0.0:
                active_cnt += 1
        return SeatedDriftTelemetry(
            enabled=en,
            seatedPostureActive=active_posture,
            activeSeatedCount=active_cnt,
            estDriftDpm=est_copy,
            appliedSeatedDeg=app_copy,
            learnedAxisCount=ax_copy,
            bPcbNormDpm=bnorm_copy,
            bWalkDpm=bwalk_copy,
            blk5AdmittedCount=blk5_copy,
            stftVetoCount=veto_copy,
            svfAnchorCount=svf_copy,
        )

    def getEstimatedBpcb(self, slot: int) -> np.ndarray:
        if not (0 <= slot < NUM_IMUS):
            return np.zeros(3, dtype=np.float64)
        x = self._x_cur[slot]
        return np.array((x[0], x[1], x[2]), dtype=np.float64)

    def getEstimatedBWalk(self, slot: int) -> float:
        if not (0 <= slot < NUM_IMUS):
            return 0.0
        return float(self._x_cur[slot][3])

    def getThetaPredDeg(self, slot: int) -> float:
        if not (0 <= slot < NUM_IMUS):
            return 0.0
        return float(self._theta_pred_deg[slot])

    def getCovBNoise(self, slot: int) -> np.ndarray:
        if not (0 <= slot < NUM_IMUS):
            return np.zeros(9, dtype=np.float64)
        return np.array(self._cov_b_noise[slot], dtype=np.float64)


__all__ = [
    "SeatedDriftTelemetry",
    "SeatedLyingDriftEstimator",
]
