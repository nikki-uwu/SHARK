"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator``.

Mirrors SlimeVR-Server commit ``0b6adc1a4``:
- ``Continuous_TiltSVD`` (Huber-IRLS 2x2 scatter SVD + torso yaw unwrapping +
  two-evidence ``StandLock`` anchor protection + reclined/chair-sit clean-squat
  gating + planar thigh/transit-corridor/deep-leg/arm bout fallbacks)
- Zero-phase ``zpSVF4`` Mermaid-Legs Walk Polish + WalkSwing corroboration
- Guarded non-squat ``zpSVF4`` walk chaining fallback
- Bent-elbow (70-130 deg) + sphere-contrast ``p_hand`` XYZ upper-arm mounting
- Live state machine: ``IDLE -> SETTLING -> STANDING -> CAPTURING -> IDLE``
  with 200 Hz packet-arrival capture, phase-aligned power-of-2 direct-ingest
  compaction, and zero retained capture buffers in ``IDLE``.

Dense array filtering, quaternion-to-matrix conversion, scatter SVD, and
alignment math run on vectorized NumPy / Stage-0 ``IkMath`` with pure ASCII
source and exact Kotlin numerical parity.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, Sequence

import numpy as np

from shark_py.shark.ik_math import (
    IkMath,
    hmdYawRad,
    mat3ToQuat,
    quatAngleDeg,
    quatToMat3,
    quat_to_mat3_batch_xyzw,
    wrapDeg,
    wrapRad,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import (
    EulerAngles,
    EulerOrder,
    Quaternion,
    Vector3,
    f32,
)
from shark_py.slimevr.tracker import (
    ArmsResetModes,
    MountingMethods,
    Tracker,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cross-track / sibling imports with clean fallbacks until peer tracks land
# ---------------------------------------------------------------------------

try:
    from shark_py.shark.ik_heading_manager import IkDefaults
except ImportError:

    class IkDefaults:  # type: ignore[no-redef]
        """Fallback matching ``IkDefaults.kt`` until Track C lands."""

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
        NUM_EDGES: int = 8

        @staticmethod
        def isTrackerLive(t: Optional[Tracker]) -> bool:
            return t is not None and bool(t.status.sendData)

        @staticmethod
        def isExternal6DofOptical(t: Optional[Tracker]) -> bool:
            return t is not None and bool(getattr(t, "isExternal6DofOpticalFlag", False))

        @staticmethod
        def isPhysicalBodyImuBase(t: Optional[Tracker]) -> bool:
            return t is not None and bool(getattr(t, "isPhysicalBodyImuBaseFlag", False))

        @staticmethod
        def isPhysicalImuWithAccel(t: Optional[Tracker]) -> bool:
            return t is not None and bool(getattr(t, "isPhysicalImuWithAccelFlag", False))


from shark_py.shark.ik_capture_buffer import (
    HandFallbackCache,
    IkCaptureBuffer,
    IkSkeletonCaptureHelper,
)
from shark_py.shark.otpe import OnlineTrackerPositionEstimator


# ---------------------------------------------------------------------------
# Scalar & vectorized numerical helpers mirroring Kotlin primitives
# ---------------------------------------------------------------------------

_RAD_TO_DEG: float = 180.0 / math.pi
_DEG_TO_RAD: float = math.pi / 180.0


def _coerce_in(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _sign(val: float) -> float:
    if val > 0.0:
        return 1.0
    if val < 0.0:
        return -1.0
    return 0.0


def _round_to_int(val: float) -> int:
    """Matches Kotlin JVM ``Double.roundToInt()`` (half-up for positive values)."""
    return int(math.floor(val + 0.5))


def _quat_angle_deg_batch_xyzw(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    """Vectorized geodesic angle (deg) between ``(N, 4)`` xyzw quaternion arrays."""
    # Kotlin ContinuousMountingCalibrator quatAngleDeg loop -> vectorized NumPy
    qa = np.asarray(q_a, dtype=np.float64)
    qb = np.asarray(q_b, dtype=np.float64)
    na = np.sum(qa * qa, axis=-1)
    nb = np.sum(qb * qb, axis=-1)
    denom = np.sqrt(na * nb)
    valid = np.isfinite(denom) & (denom >= 1e-12)
    safe_denom = np.where(valid, denom, 1.0)
    dot = np.abs(np.sum(qa * qb, axis=-1)) / safe_denom
    dot = np.clip(dot, 0.0, 1.0)
    ang = np.where(valid, 2.0 * np.arccos(dot) * _RAD_TO_DEG, 0.0)
    return np.where(np.isfinite(ang), ang, 0.0)


def _hmd_yaw_rad_batch_xyzw(q_xyzw: np.ndarray) -> np.ndarray:
    """Vectorized ``IkMath.hmdYawRad`` over ``(N, 4)`` xyzw quaternion array."""
    # Kotlin IkMath.hmdYawRad loop -> vectorized NumPy arctan2
    qa = np.asarray(q_xyzw, dtype=np.float64)
    nrm = np.linalg.norm(qa, axis=-1)
    inv = np.where(nrm > 1e-8, 1.0 / np.where(nrm > 1e-8, nrm, 1.0), 1.0)
    qn = qa * inv[:, None]
    nx, ny, nz, nw = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    fx = 2.0 * (nx * nz + nw * ny)
    fz = 1.0 - 2.0 * (nx * nx + ny * ny)
    return np.arctan2(fx, fz)


# ---------------------------------------------------------------------------
# ContinuousMountingCalibrator
# ---------------------------------------------------------------------------


class ContinuousMountingCalibrator:
    """Continuous Auto Mounting Reset (``Continuous_TiltSVD`` + ``zpSVF4`` Mermaid-Legs
    Walk Polish + guarded non-squat ``zpSVF4`` walk chaining fallback).

    1-to-1 mirror of ``ContinuousMountingCalibrator.kt``.
    """

    class State(Enum):
        IDLE = "IDLE"
        SETTLING = "SETTLING"
        STANDING = "STANDING"
        CAPTURING = "CAPTURING"

    @dataclass(frozen=True)
    class TrackerMountStatus:
        bodyPart: str
        peakTiltDeg: float
        planarity: float
        confident: bool

    @dataclass(frozen=True)
    class MountingResult:
        appliedCount: int
        totalCount: int
        skippedParts: list[str]
        mermaidRefined: bool
        summary: str

    @dataclass(frozen=True)
    class MountingSnapshot:
        state: str
        elapsedSec: float
        standLocked: bool
        squatPeakDeg: float
        walkFwdSamples: int
        confidentCount: int
        totalConnected: int
        perTracker: list[ContinuousMountingCalibrator.TrackerMountStatus]
        lastResult: Optional[ContinuousMountingCalibrator.MountingResult]
        savedRecordingPath: Optional[str] = None
        savedRecordingName: Optional[str] = None
        savedRecordingBytes: int = 0
        autoStoppedAtLimit: bool = False

    @dataclass
    class SolveOutcome:
        valid: bool
        standLocked: bool
        qRawStand: list[Quaternion]
        hmdYawStandRad: float
        phiRad: np.ndarray
        peakTiltDeg: np.ndarray
        planarity: np.ndarray
        confident: np.ndarray
        connected: np.ndarray
        mermaidRefined: bool
        mermaidDeltaDeg: np.ndarray
        walkFwdSamples: int
        result: ContinuousMountingCalibrator.MountingResult
        solvedStrapWarmStart: Optional[dict[str, np.ndarray]] = None

    # Companion constants (ContinuousMountingCalibrator.kt L103-188)
    NUM_TRACKERS: int = 9
    SETTLING_SEC: float = 1.0
    STAND_STILL_DEG_S: float = 3.5
    STAND_HMD_STILL_DEG_S: float = 6.0
    STAND_HMD_VERT_SPEED_MPS: float = 0.12
    STAND_HMD_HOLD_DRIFT_M: float = 0.06
    STAND_WIN_SEC: float = 0.20
    STAND_WIN_MIN_SEC: float = 0.15
    STAND_STILL_HOLD_SEC: float = 1.0
    STAND_BUF_MIN_SEC: float = 0.8
    STAND_BUF_MAX_SEC: float = 6.0
    STAND_SOFT_FALLBACK_SEC: float = 6.0
    STAND_SOFT_MAX_OMEGA_DEG_S: float = 12.0
    STAND_BUF_CAP: int = 1400  # > 6.0 s @ 200 Hz
    MIN_SAMPLE_INTERVAL_NS: int = 5_000_000  # 200 Hz cap
    HEARTBEAT_INTERVAL_NS: int = 40_000_000  # 25 Hz quiet heartbeat
    SAMPLE_INTERVAL_NS: int = MIN_SAMPLE_INTERVAL_NS
    INITIAL_CAPTURE_CAP: int = 2048
    MAX_CAPTURE_FRAMES: int = IkCaptureBuffer.DEFAULT_MAX_FRAMES
    MIN_PEAK_TILT_DEG: float = 15.0
    MIN_PLANARITY: float = 3.0
    ACTIVE_TILT_DEG: float = 3.0
    MERMAID_MIN_FWD_SEC: float = 3.0
    MERMAID_MIN_FWD_SAMPLES: int = 75
    ORIENT_FILT_FC_HZ: float = 4.0
    SVF_FC_HZ: float = 4.5  # 8-pole zpSVF4 (-3 dB = 1.35 Hz)
    SVF_WARMUP_SEC: float = 0.35
    GAP_RESET_SEC: float = 0.15
    MIN_EDGE_INFO_25HZ: float = 180.0
    NONSQUAT_MIN_EDGE_INFO_25HZ: float = 400.0

    DEFAULT_HEAD_SHIFT_M: float = 0.10
    DEFAULT_NECK_LENGTH_M: float = 0.10
    DEFAULT_SHOULDERS_WIDTH_M: float = 0.35
    DEFAULT_SHOULDERS_DISTANCE_M: float = 0.08
    DEFAULT_UPPER_ARM_LEN_M: float = 0.26
    DEFAULT_LOWER_ARM_LEN_M: float = 0.26
    DEFAULT_UPPER_CHEST_LEN_M: float = 0.16
    DEFAULT_CHEST_LEN_M: float = 0.16
    DEFAULT_WAIST_LEN_M: float = 0.20
    DEFAULT_HIP_LEN_M: float = 0.04
    DEFAULT_UPPER_LEG_LEN_M: float = 0.42
    DEFAULT_LOWER_LEG_LEN_M: float = 0.50
    DEFAULT_HIPS_WIDTH_M: float = 0.26

    _ARM_PRESERVE_MIN_TILT_DEG: float = 20.0
    _ARM_PRESERVE_MIN_PLANARITY: float = 3.5
    _HAND_MIN_BENT_SAMPLES: int = 50
    _HAND_MIN_EXTENDED_SAMPLES: int = 35
    _HAND_BENT_FLEX_MIN_DEG: float = 70.0
    _HAND_BENT_FLEX_MAX_DEG: float = 130.0
    _HAND_DIST_TOL_M: float = 0.09
    _HAND_MIN_HORIZ_PROJ_M: float = 0.16
    _HAND_EXT_TILT_P92_MIN_DEG: float = 14.0
    _HAND_EXT_HP_STD_MIN_M: float = 0.05
    _HAND_EXT_SPHERE_CONTRAST_MIN_M: float = 0.025
    _HAND_CTRL_EXTRA_M: float = 0.11
    _HAND_TELEPORT_MAX_DT_S: float = 0.30
    _HAND_TELEPORT_MIN_JUMP_M: float = 0.08
    _HAND_TELEPORT_MAX_SPEED_MPS: float = 4.0

    _RAD_TO_DEG: float = 180.0 / math.pi
    _DEG_TO_RAD: float = math.pi / 180.0
    _LIVE_HIST_CAP: int = 64

    BODY_PARTS: tuple[str, ...] = (
        "HIP",
        "WAIST",
        "CHEST",
        "LEFT_UPPER_LEG",
        "RIGHT_UPPER_LEG",
        "LEFT_LOWER_LEG",
        "RIGHT_LOWER_LEG",
        "LEFT_UPPER_ARM",
        "RIGHT_UPPER_ARM",
    )

    LEG_INDICES: tuple[int, ...] = (3, 4, 5, 6)

    # Leg edges matching OnlineTrackerPositionEstimator.EDGES indices 2, 3, 4, 5
    _LEG_EDGES: tuple[tuple[int, int, int], ...] = (
        (2, 0, 3),  # HIP -> LEFT_UPPER_LEG
        (3, 0, 4),  # HIP -> RIGHT_UPPER_LEG
        (4, 3, 5),  # LEFT_UPPER_LEG -> LEFT_LOWER_LEG
        (5, 4, 6),  # RIGHT_UPPER_LEG -> RIGHT_LOWER_LEG
    )

    @classmethod
    def computeExpectedStandingBodyHeightM(
        cls,
        neckLength: float = DEFAULT_NECK_LENGTH_M,
        upperChestLen: float = DEFAULT_UPPER_CHEST_LEN_M,
        chestLen: float = DEFAULT_CHEST_LEN_M,
        waistLen: float = DEFAULT_WAIST_LEN_M,
        hipLen: float = DEFAULT_HIP_LEN_M,
        upperLegLen: float = DEFAULT_UPPER_LEG_LEN_M,
        lowerLegLen: float = DEFAULT_LOWER_LEG_LEN_M,
    ) -> float:
        """Expected standing HMD height in meters (+0.02 m eye-to-head allowance)."""
        total = (
            float(neckLength)
            + float(upperChestLen)
            + float(chestLen)
            + float(waistLen)
            + float(hipLen)
            + float(upperLegLen)
            + float(lowerLegLen)
            + 0.02
        )
        return _coerce_in(total, 1.10, 2.20) if math.isfinite(total) else 1.60

    @staticmethod
    def _is_valid_hmd_pos(px: float, py: float, pz: float) -> bool:
        return (
            math.isfinite(px)
            and math.isfinite(py)
            and math.isfinite(pz)
            and (px * px + py * py + pz * pz) > 1e-8
        )

    @staticmethod
    def phiFromTiltVec(
        vx: float,
        vz: float,
        roleIdx: int,
        armsResetMode: ArmsResetModes = ArmsResetModes.BACK,
    ) -> float:
        """SlimeVR physical sign convention for mounting azimuth ``phi`` (radians)."""
        yaw_angle = math.atan2(float(vx), float(vz))
        is_left_arm = roleIdx == 7
        is_right_arm = roleIdx == 8
        is_thigh = roleIdx == 3 or roleIdx == 4

        if (is_left_arm and armsResetMode == ArmsResetModes.TPOSE_DOWN) or (
            is_right_arm and armsResetMode == ArmsResetModes.TPOSE_UP
        ):
            yaw_angle -= 0.5 * math.pi
        if (is_left_arm and armsResetMode == ArmsResetModes.TPOSE_UP) or (
            is_right_arm and armsResetMode == ArmsResetModes.TPOSE_DOWN
        ):
            yaw_angle += 0.5 * math.pi
        is_arm_forward = armsResetMode == ArmsResetModes.FORWARD and (
            is_left_arm or is_right_arm
        )
        if not is_thigh and not is_arm_forward:
            yaw_angle -= math.pi
        return float(wrapRad(-yaw_angle))

    @staticmethod
    def _median3(a: float, b: float, c: float) -> float:
        return max(min(a, b), min(max(a, b), c))

    @staticmethod
    def _weighted_circular_median(
        angles: np.ndarray, weights: np.ndarray, m: int
    ) -> float:
        if m <= 0:
            return 0.0
        if m == 1:
            return float(wrapRad(float(angles[0])))
        if m == 2:
            w0 = float(weights[0])
            w1 = float(weights[1])
            if abs(w0 - w1) <= 1e-6 * (w0 + w1):
                a0 = float(angles[0])
                a1 = float(angles[1])
                return float(wrapRad(a0 + 0.5 * float(wrapRad(a1 - a0))))
            return float(wrapRad(float(angles[0]) if w0 > w1 else float(angles[1])))
        # Kotlin O(m^2) weightedCircularMedian -> vectorized NumPy pairwise matrix
        a = np.asarray(angles[:m], dtype=np.float64)
        w = np.asarray(weights[:m], dtype=np.float64)
        diff = np.abs(wrapRad(a[None, :] - a[:, None]))
        costs = diff @ w
        best_idx = int(np.argmin(costs))
        return float(wrapRad(float(a[best_idx])))

    @classmethod
    def computeStandBodyWorldYawRad(
        cls,
        n: int,
        tArr: np.ndarray,
        dtMed: float,
        hyArr: np.ndarray,
        hyStand: float,
        hmdPosFilt: np.ndarray,
        hmdSpd: np.ndarray,
        yStand: float,
        expectedBodyHeightM: float,
        maxTorsoTiltArr: np.ndarray,
        torsoConnMask: np.ndarray,
        cumTorsoWy: np.ndarray,
        exactTorsoWy: np.ndarray,
        standRefIdx: int,
        firstRealSquatIdx: int,
        lastRealSquatIdx: int,
        hasExplicitStandWindow: bool,
    ) -> float:
        """Two-evidence ``StandLock`` body world yaw estimator (L274-479)."""
        if n < 3:
            return float(hyStand)
        t_a = np.asarray(tArr[:n], dtype=np.float64)
        hy_a = np.asarray(hyArr[:n], dtype=np.float64)
        ph_y = np.asarray(hmdPosFilt[: n * 3], dtype=np.float64)[1::3]
        spd_a = np.asarray(hmdSpd[:n], dtype=np.float64)
        tm_a = np.asarray(torsoConnMask[:n], dtype=np.int32)
        mtt_a = np.asarray(maxTorsoTiltArr[:n], dtype=np.float64)

        total_dur = float(t_a[n - 1] - t_a[0])
        trim_margin = 2.2 if total_dur >= 4.0 else min(1.5, 0.35 * total_dur)
        trim_cut = float(t_a[n - 1]) - trim_margin

        # Kotlin torso unwrap loop (L301-318) -> vectorized NumPy per-slot unwrap
        two_pi = 2.0 * math.pi
        valid_up = (
            (tm_a != 0)
            & (mtt_a <= 8.0)
            & (ph_y >= yStand - 0.10 * expectedBodyHeightM)
        )
        unwrapped = np.empty((3, n), dtype=np.float64)
        present = np.empty((3, n), dtype=np.bool_)
        for k in range(3):
            present[k] = (tm_a & (1 << k)) != 0
            ref_cum = cumTorsoWy[k, :n] - cumTorsoWy[k, standRefIdx]
            y_k = exactTorsoWy[k, :n]
            # Kotlin kotlin.math.round -> np.rint (round-half-to-even)
            unwrapped[k] = y_k + np.rint((ref_cum - y_k) / two_pi) * two_pi

        cnt_arr = present[0].astype(np.int32) + present[1].astype(np.int32) + present[2].astype(np.int32)
        body_yaw = np.zeros(n, dtype=np.float64)
        m1 = valid_up & (cnt_arr == 1)
        if np.any(m1):
            body_yaw[m1] = np.where(
                present[0, m1],
                unwrapped[0, m1],
                np.where(present[1, m1], unwrapped[1, m1], unwrapped[2, m1]),
            )
        m2 = valid_up & (cnt_arr == 2)
        if np.any(m2):
            s2 = (
                np.where(present[0, m2], unwrapped[0, m2], 0.0)
                + np.where(present[1, m2], unwrapped[1, m2], 0.0)
                + np.where(present[2, m2], unwrapped[2, m2], 0.0)
            )
            body_yaw[m2] = 0.5 * s2
        m3 = valid_up & (cnt_arr >= 3)
        if np.any(m3):
            a0, a1, a2 = unwrapped[0, m3], unwrapped[1, m3], unwrapped[2, m3]
            body_yaw[m3] = np.maximum(
                np.minimum(a0, a1), np.minimum(np.maximum(a0, a1), a2)
            )

        # Kotlin candidate filter loop (L337-383) -> vectorized NumPy gating
        hmd_wy_ok = np.ones(n, dtype=np.bool_)
        dt_l = t_a[1:-1] - t_a[:-2]
        dt_r = t_a[2:] - t_a[1:-1]
        dt_sum = dt_l + dt_r
        h_wy_mid = np.abs(wrapDeg((hy_a[2:] - hy_a[:-2]) * cls._RAD_TO_DEG)) / np.where(
            dt_sum > 1e-3, dt_sum, 1.0
        )
        hmd_wy_ok[1:-1] = (
            (dt_l <= cls.GAP_RESET_SEC)
            & (dt_r <= cls.GAP_RESET_SEC)
            & (dt_sum > 1e-3)
            & (h_wy_mid <= 12.0)
        )
        dt_r0 = float(t_a[1] - t_a[0])
        if (
            dt_r0 > cls.GAP_RESET_SEC
            or dt_r0 <= 1e-3
            or abs(float(wrapDeg((hy_a[1] - hy_a[0]) * cls._RAD_TO_DEG))) / dt_r0 > 12.0
        ):
            hmd_wy_ok[0] = False

        body_wy_ok = np.ones(n, dtype=np.bool_)
        valid_neighbors = valid_up[:-2] & valid_up[2:]
        dt_b = t_a[2:] - t_a[:-2]
        b_wy = np.abs(wrapDeg((body_yaw[2:] - body_yaw[:-2]) * cls._RAD_TO_DEG)) / np.where(
            valid_neighbors & (dt_b != 0.0), dt_b, 1.0
        )
        body_wy_ok[1:-1] = (~valid_neighbors) | (b_wy <= 15.0)

        cand_mask = valid_up & (t_a < trim_cut) & hmd_wy_ok & body_wy_ok

        frame_dt = np.empty(n, dtype=np.float64)
        frame_dt[:-1] = np.clip(t_a[1:] - t_a[:-1], 0.004, 0.20)
        frame_dt[n - 1] = float(dtMed)
        diff_yaw = wrapRad(hy_a - body_yaw)

        pre_end = firstRealSquatIdx if firstRealSquatIdx > 0 else 0
        post_start = (lastRealSquatIdx + 1) if lastRealSquatIdx >= 0 else n

        all_cand_idx = np.flatnonzero(cand_mask)
        all_raw_cnt = int(all_cand_idx.size)
        all_dur_sec = float(np.sum(frame_dt[all_cand_idx])) if all_raw_cnt > 0 else 0.0

        pre_cand_idx = all_cand_idx[all_cand_idx < pre_end]
        pre_raw_cnt = int(pre_cand_idx.size)
        pre_dur_sec = float(np.sum(frame_dt[pre_cand_idx])) if pre_raw_cnt > 0 else 0.0

        post_cand_idx = all_cand_idx[all_cand_idx >= post_start]
        post_raw_cnt = int(post_cand_idx.size)
        post_dur_sec = float(np.sum(frame_dt[post_cand_idx])) if post_raw_cnt > 0 else 0.0

        post_walk_cand_idx = post_cand_idx[spd_a[post_cand_idx] > 0.18]
        post_walk_raw_cnt = int(post_walk_cand_idx.size)
        post_walk_dur_sec = (
            float(np.sum(frame_dt[post_walk_cand_idx])) if post_walk_raw_cnt > 0 else 0.0
        )

        max_bins = 240
        bin_angles = np.zeros(max_bins + 1, dtype=np.float64)
        bin_weights = np.zeros(max_bins + 1, dtype=np.float64)

        def fill_bins(indices: np.ndarray, raw_cnt: int, include_stand_anchor: bool) -> int:
            m = 0
            if include_stand_anchor:
                bin_angles[0] = hyStand
                bin_weights[0] = cls.STAND_STILL_HOLD_SEC
                m = 1
            if raw_cnt <= 0:
                return m
            step = max(1, (raw_cnt + max_bins - 1) // max_bins)
            s = 0
            cap = bin_angles.size
            while s < raw_cnt and m < cap:
                e = min(raw_cnt, s + step)
                w_sum = float(np.sum(frame_dt[indices[s:e]]))
                rep = int(indices[(s + e) >> 1])
                bin_angles[m] = diff_yaw[rep]
                bin_weights[m] = w_sum
                m += 1
                s = e
            return m

        def inlier_duration(
            indices: np.ndarray, raw_cnt: int, med: float, tol_deg: float
        ) -> float:
            if raw_cnt <= 0:
                return 0.0
            sel = indices[:raw_cnt]
            ok = np.abs(wrapDeg((diff_yaw[sel] - med) * cls._RAD_TO_DEG)) <= tol_deg
            return float(np.sum(frame_dt[sel[ok]]))

        if hasExplicitStandWindow:
            # Batch SmartStand path
            if post_dur_sec >= 3.0 and post_raw_cnt >= 5:
                m_post = fill_bins(post_cand_idx, post_raw_cnt, False)
                med_post = cls._weighted_circular_median(bin_angles, bin_weights, m_post)
                inlier_dur = inlier_duration(post_cand_idx, post_raw_cnt, med_post, 8.0)
                if inlier_dur >= 3.0 and inlier_dur >= 0.65 * post_dur_sec:
                    return med_post
            if all_dur_sec >= 0.4 and all_raw_cnt > 0:
                m_all = fill_bins(all_cand_idx, all_raw_cnt, False)
                return cls._weighted_circular_median(bin_angles, bin_weights, m_all)
            return float(hyStand)

        # Live ContinuousAutoMount (!hasExplicitStandWindow): two-evidence StandLock guard
        if (
            pre_dur_sec >= 1.5
            and pre_raw_cnt >= 5
            and post_dur_sec >= 2.0
            and post_raw_cnt >= 5
        ):
            m_pre = fill_bins(pre_cand_idx, pre_raw_cnt, False)
            med_pre = cls._weighted_circular_median(bin_angles, bin_weights, m_pre)
            pre_inl = inlier_duration(pre_cand_idx, pre_raw_cnt, med_pre, 5.0)
            m_post = fill_bins(post_cand_idx, post_raw_cnt, False)
            med_post = cls._weighted_circular_median(bin_angles, bin_weights, m_post)
            post_inl = inlier_duration(post_cand_idx, post_raw_cnt, med_post, 5.0)
            if (
                pre_inl >= 0.65 * pre_dur_sec
                and post_inl >= 0.65 * post_dur_sec
                and abs(float(wrapDeg((med_pre - med_post) * cls._RAD_TO_DEG))) <= 4.0
                and abs(float(wrapDeg((med_pre - hyStand) * cls._RAD_TO_DEG))) > 3.5
                and abs(float(wrapDeg((med_post - hyStand) * cls._RAD_TO_DEG))) > 3.5
            ):
                if post_dur_sec >= 3.0:
                    return med_post
                m_all = fill_bins(all_cand_idx, all_raw_cnt, False)
                return cls._weighted_circular_median(bin_angles, bin_weights, m_all)

        if post_walk_dur_sec >= 3.0 and post_walk_raw_cnt >= 5:
            m_walk = fill_bins(post_walk_cand_idx, post_walk_raw_cnt, False)
            med_walk = cls._weighted_circular_median(bin_angles, bin_weights, m_walk)
            walk_inl = inlier_duration(
                post_walk_cand_idx, post_walk_raw_cnt, med_walk, 6.0
            )
            if (
                walk_inl >= 3.0
                and walk_inl >= 0.65 * post_walk_dur_sec
                and abs(float(wrapDeg((med_walk - hyStand) * cls._RAD_TO_DEG))) > 4.0
            ):
                return med_walk

        return float(hyStand)

    @staticmethod
    def fillSkeletonTrackers(
        skeleton: HumanSkeleton, dst: list[Optional[Tracker]]
    ) -> None:
        """Populate 9 canonical tracker slots including 6T WAIST+CHEST collapse (L481-493)."""
        hip = skeleton.hipTracker
        waist = skeleton.waistTracker
        dst[0] = hip if hip is not None else waist
        dst[1] = waist if hip is not None else None
        dst[2] = (
            skeleton.chestTracker
            if skeleton.chestTracker is not None
            else skeleton.upperChestTracker
        )
        dst[3] = skeleton.leftUpperLegTracker
        dst[4] = skeleton.rightUpperLegTracker
        dst[5] = skeleton.leftLowerLegTracker
        dst[6] = skeleton.rightLowerLegTracker
        dst[7] = skeleton.leftUpperArmTracker
        dst[8] = skeleton.rightUpperArmTracker

    @classmethod
    def getSkeletonTrackers(cls, skeleton: HumanSkeleton) -> list[Optional[Tracker]]:
        dst: list[Optional[Tracker]] = [None] * cls.NUM_TRACKERS
        cls.fillSkeletonTrackers(skeleton, dst)
        return dst

    @staticmethod
    def _pure_yaw_quat(q: Quaternion) -> Quaternion:
        return EulerAngles(EulerOrder.YZX, 0.0, f32(hmdYawRad(q)), 0.0).toQuaternion()

    @classmethod
    def _shin_or_head_yaw_ref(
        cls, shin: Optional[Tracker], fallbackRef: Quaternion
    ) -> Quaternion:
        if shin is not None and shin.status.sendData and shin.hasRotation:
            q_shin = shin.getPhysicsRotation()
            if (
                IkMath.isFiniteNonZeroQuat(q_shin)
                and q_shin.sandwich(Vector3.POS_Y).y > f32(0.70)
            ):
                return cls._pure_yaw_quat(q_shin)
        return fallbackRef

    @classmethod
    def _align_physical_foot_tracker(
        cls,
        foot: Optional[Tracker],
        shin: Optional[Tracker],
        headNowRef: Quaternion,
    ) -> None:
        if (
            foot is None
            or not foot.allowReset
            or foot.isComputed
            or not foot.status.sendData
            or IkDefaults.isExternal6DofOptical(foot)
        ):
            return
        foot_ref = cls._shin_or_head_yaw_ref(shin, headNowRef)
        if foot.needReset or not foot.resetsHandler.hasResetApplied:
            foot.resetsHandler.resetFull(foot_ref)
        else:
            foot.resetsHandler.resetYaw(foot_ref)

    @staticmethod
    def _align_extra_body_imu_tracker(
        extra: Optional[Tracker], headNowRef: Quaternion
    ) -> None:
        if (
            extra is None
            or not extra.allowReset
            or extra.isComputed
            or extra.hasPosition
            or not extra.status.sendData
            or IkDefaults.isExternal6DofOptical(extra)
        ):
            return
        if extra.needReset or not extra.resetsHandler.hasResetApplied:
            extra.resetsHandler.resetFull(headNowRef)

    @classmethod
    def applyOutcomeToSkeleton(
        cls,
        outcome: ContinuousMountingCalibrator.SolveOutcome,
        skeleton: HumanSkeleton,
        resetSource: str = "ContinuousAutoMount",
    ) -> int:
        """Apply solved mounting + unified StandLock frame to ``skeleton`` (L544-606)."""
        trackers = cls.getSkeletonTrackers(skeleton)
        world_yaw_stand_rad = float(outcome.hmdYawStandRad)
        ref_stand = EulerAngles(
            EulerOrder.YZX, 0.0, f32(world_yaw_stand_rad), 0.0
        ).toQuaternion()
        actually_applied = 0
        for k in range(cls.NUM_TRACKERS):
            tr = trackers[k]
            if tr is None:
                continue
            if not tr.status.sendData or IkDefaults.isExternal6DofOptical(tr):
                continue
            if bool(outcome.confident[k]) and tr.allowMounting:
                tr.resetsHandler.applyContinuousMountingFromStand(
                    qRawStand=outcome.qRawStand[k],
                    hmdYawStandRad=f32(world_yaw_stand_rad),
                    mountPhiRad=f32(float(outcome.phiRad[k])),
                )
                actually_applied += 1
            elif (not bool(outcome.confident[k])) and tr.allowReset and tr.needReset:
                tr.resetsHandler.resetFull(ref_stand)

        if actually_applied > 0:
            head = skeleton.headTracker
            if head is not None and head.status.sendData and head.hasRotation:
                hq = head.getRotation()
                head_now_ref = (
                    cls._pure_yaw_quat(hq) if IkMath.isFiniteNonZeroQuat(hq) else ref_stand
                )
            else:
                head_now_ref = ref_stand

            cls._align_physical_foot_tracker(
                skeleton.leftFootTracker, skeleton.leftLowerLegTracker, head_now_ref
            )
            cls._align_physical_foot_tracker(
                skeleton.rightFootTracker, skeleton.rightLowerLegTracker, head_now_ref
            )
            cls._align_extra_body_imu_tracker(skeleton.neckTracker, head_now_ref)
            if skeleton.chestTracker is not None:
                cls._align_extra_body_imu_tracker(
                    skeleton.upperChestTracker, head_now_ref
                )
            cls._align_extra_body_imu_tracker(skeleton.leftLowerArmTracker, head_now_ref)
            cls._align_extra_body_imu_tracker(skeleton.rightLowerArmTracker, head_now_ref)
            cls._align_extra_body_imu_tracker(skeleton.leftShoulderTracker, head_now_ref)
            cls._align_extra_body_imu_tracker(skeleton.rightShoulderTracker, head_now_ref)
            cls._align_extra_body_imu_tracker(skeleton.leftHandTracker, head_now_ref)
            cls._align_extra_body_imu_tracker(skeleton.rightHandTracker, head_now_ref)

            loc = getattr(skeleton, "localizer", None)
            lt = getattr(skeleton, "legTweaks", None)
            if lt is not None:
                if loc is None or not loc.getEnabled():
                    lt.resetFloorLevel()
                lt.resetBuffer()
            if loc is not None and hasattr(loc, "reset"):
                loc.reset()
            rec = getattr(skeleton, "highRateRecorder", None)
            if rec is not None and hasattr(rec, "onResetEvent"):
                rec.onResetEvent("mounting", resetSource)
            hpm = getattr(skeleton, "humanPoseManager", None)
            srv = getattr(hpm, "server", None) if hpm is not None else None
            if srv is not None:
                cfg_mgr = getattr(srv, "configManager", None)
                if cfg_mgr is not None:
                    vr_cfg = getattr(cfg_mgr, "vrConfig", None)
                    resets_cfg = getattr(vr_cfg, "resetsConfig", None) if vr_cfg is not None else None
                    if resets_cfg is not None:
                        resets_cfg.lastMountingMethod = MountingMethods.AUTOMATIC
                tcm = getattr(srv, "trackingChecklistManager", None)
                if tcm is not None:
                    tcm.resetMountingCompleted = True
                if cfg_mgr is not None and hasattr(cfg_mgr, "saveConfig"):
                    cfg_mgr.saveConfig()
        return actually_applied

    @classmethod
    def _invalid_outcome_static(
        cls, connCopy: np.ndarray, reason: str
    ) -> ContinuousMountingCalibrator.SolveOutcome:
        conn_b = np.asarray(connCopy, dtype=np.bool_).copy()
        total_connected = int(np.count_nonzero(conn_b))
        skipped = [cls.BODY_PARTS[k] for k in range(cls.NUM_TRACKERS) if conn_b[k]]
        res = cls.MountingResult(0, total_connected, skipped, False, reason)
        return cls.SolveOutcome(
            valid=False,
            standLocked=False,
            qRawStand=[Quaternion.IDENTITY] * cls.NUM_TRACKERS,
            hmdYawStandRad=0.0,
            phiRad=np.zeros(cls.NUM_TRACKERS, dtype=np.float64),
            peakTiltDeg=np.zeros(cls.NUM_TRACKERS, dtype=np.float64),
            planarity=np.zeros(cls.NUM_TRACKERS, dtype=np.float64),
            confident=np.zeros(cls.NUM_TRACKERS, dtype=np.bool_),
            connected=conn_b,
            mermaidRefined=False,
            mermaidDeltaDeg=np.zeros(cls.NUM_TRACKERS, dtype=np.float64),
            walkFwdSamples=0,
            result=res,
        )

    @classmethod
    def _smooth_capture_signals(
        cls,
        n: int,
        tSec: np.ndarray,
        connMask: np.ndarray,
        connCopy: np.ndarray,
        qRaw: np.ndarray,
        hmdPos: np.ndarray,
        hmdRot: np.ndarray,
        outPhFilt: np.ndarray,
        outQhFilt: np.ndarray,
        outQRawFilt: np.ndarray,
    ) -> None:
        """Zero-phase 4.0 Hz smoothing of HMD pos/rot and gap-held tracker quats (L629-724)."""
        tau = 1.0 / (2.0 * math.pi * cls.ORIENT_FILT_FC_HZ)
        # Kotlin copy loops (L644-654) -> vectorized NumPy astype(float64)
        ph_raw_d = np.asarray(hmdPos[: n * 3], dtype=np.float64)
        qh_raw_d = np.asarray(hmdRot[: n * 4], dtype=np.float64)
        IkMath.zpFiltFiltExact(
            ph_raw_d, n, 3, tSec, tau, 0.7071067811865476, cls.GAP_RESET_SEC, outPhFilt
        )
        IkMath.zpFiltFiltQuat(
            qh_raw_d, n, 4, 0, tSec, tau, cls.GAP_RESET_SEC, outQhFilt
        )

        q_raw_view = np.asarray(qRaw[: n * 36], dtype=np.float32).reshape(
            n, cls.NUM_TRACKERS, 4
        )
        out_view = outQRawFilt[: n * 36].reshape(n, cls.NUM_TRACKERS, 4)
        cm = np.asarray(connMask[:n], dtype=np.int32)
        q_tk_out = np.empty(n * 4, dtype=np.float64)

        for k in range(cls.NUM_TRACKERS):
            if not bool(connCopy[k]):
                out_view[:, k, 0:3] = np.float32(0.0)
                out_view[:, k, 3] = np.float32(1.0)
                continue
            valid = (cm & (1 << k)) != 0
            q_k = q_raw_view[:, k, :].astype(np.float64)
            # Kotlin hold-last + backfill-first gap hold (L671-713) -> vectorized NumPy
            valid_idx = np.flatnonzero(valid)
            if valid_idx.size == 0:
                q_tk_in = np.zeros((n, 4), dtype=np.float64)
                q_tk_in[:, 3] = 1.0
            else:
                # Forward-fill last valid index, then backfill leading invalid with first valid
                idx_ff = np.where(valid, np.arange(n, dtype=np.intp), -1)
                np.maximum.accumulate(idx_ff, out=idx_ff)
                first_valid = int(valid_idx[0])
                if first_valid > 0:
                    idx_ff[:first_valid] = first_valid
                q_tk_in = q_k[idx_ff]
            IkMath.zpFiltFiltQuat(
                q_tk_in.ravel(), n, 4, 0, tSec, tau, cls.GAP_RESET_SEC, q_tk_out
            )
            out_view[:, k, :] = q_tk_out.reshape(n, 4).astype(np.float32)

    @staticmethod
    def _sliding_window_min(arr: np.ndarray, win_len: int) -> np.ndarray:
        """Exact O(N) van Herk / Gil-Werman sliding window minimum over length ``win_len``."""
        # Kotlin O(N) monotonic deque min (L866-908) -> vectorized NumPy van Herk
        n = int(arr.size)
        n_win = n - win_len + 1
        if win_len <= 1:
            return arr[:n_win].copy()
        rem = n % win_len
        pad = (win_len - rem) if rem != 0 else 0
        padded = np.pad(arr, (0, pad), mode="constant", constant_values=np.inf) if pad else arr
        blocks = padded.reshape(-1, win_len)
        pref = np.minimum.accumulate(blocks, axis=1).ravel()
        suff = np.minimum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
        return np.minimum(suff[:n_win], pref[win_len - 1 : win_len - 1 + n_win])

    @staticmethod
    def _sliding_window_max(arr: np.ndarray, win_len: int) -> np.ndarray:
        """Exact O(N) van Herk / Gil-Werman sliding window maximum over length ``win_len``."""
        # Kotlin O(N) monotonic deque max (L869-904) -> vectorized NumPy van Herk
        n = int(arr.size)
        n_win = n - win_len + 1
        if win_len <= 1:
            return arr[:n_win].copy()
        rem = n % win_len
        pad = (win_len - rem) if rem != 0 else 0
        padded = np.pad(arr, (0, pad), mode="constant", constant_values=-np.inf) if pad else arr
        blocks = padded.reshape(-1, win_len)
        pref = np.maximum.accumulate(blocks, axis=1).ravel()
        suff = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
        return np.maximum(suff[:n_win], pref[win_len - 1 : win_len - 1 + n_win])

    @classmethod
    def solveBatchWithSmartStand(
        cls,
        nTotal: int,
        tSec: np.ndarray,
        connMask: np.ndarray,
        qRaw: np.ndarray,
        aRaw: np.ndarray,
        hmdPos: np.ndarray,
        hmdRot: np.ndarray,
        connCopy: np.ndarray,
        armsCopy: Sequence[ArmsResetModes],
        hasHandL: Optional[np.ndarray] = None,
        handPosL: Optional[np.ndarray] = None,
        hasHandR: Optional[np.ndarray] = None,
        handPosR: Optional[np.ndarray] = None,
        uNomPriors: Optional[Sequence[np.ndarray]] = None,
        usingLearnedU: bool = False,
        allowNonSquatWalkFallback: bool = False,
        outFilteredHmdPos: Optional[np.ndarray] = None,
        outFilteredHmdRot: Optional[np.ndarray] = None,
        outFilteredQRaw: Optional[np.ndarray] = None,
        headShift: float = DEFAULT_HEAD_SHIFT_M,
        neckLength: float = DEFAULT_NECK_LENGTH_M,
        shouldersWidth: float = DEFAULT_SHOULDERS_WIDTH_M,
        shouldersDistance: float = DEFAULT_SHOULDERS_DISTANCE_M,
        upperArmLength: float = DEFAULT_UPPER_ARM_LEN_M,
        lowerArmLength: float = DEFAULT_LOWER_ARM_LEN_M,
        upperChestLen: float = DEFAULT_UPPER_CHEST_LEN_M,
        chestLen: float = DEFAULT_CHEST_LEN_M,
        waistLen: float = DEFAULT_WAIST_LEN_M,
        hipLen: float = DEFAULT_HIP_LEN_M,
        upperLegLen: float = DEFAULT_UPPER_LEG_LEN_M,
        lowerLegLen: float = DEFAULT_LOWER_LEG_LEN_M,
        hipsWidth: float = DEFAULT_HIPS_WIDTH_M,
        computeStrapWarmStart: bool = False,
    ) -> ContinuousMountingCalibrator.SolveOutcome:
        """Batch SmartStand v3.1 + ``Continuous_TiltSVD`` + ``zpSVF4`` Walk Polish (L731-1096)."""
        conn_b = np.asarray(connCopy, dtype=np.bool_)
        total_connected = int(np.count_nonzero(conn_b))
        if nTotal < 10 or total_connected == 0:
            return cls._invalid_outcome_static(conn_b, "Not enough frames captured")

        t_arr = np.asarray(tSec[:nTotal], dtype=np.float64)
        cm_arr = np.asarray(connMask[:nTotal], dtype=np.int32)
        q_raw_arr = np.asarray(qRaw, dtype=np.float32)
        a_raw_arr = np.asarray(aRaw, dtype=np.float32)
        hmd_pos_arr = np.asarray(hmdPos, dtype=np.float32)
        hmd_rot_arr = np.asarray(hmdRot, dtype=np.float32)

        expected_body_height_m = cls.computeExpectedStandingBodyHeightM(
            neckLength=neckLength,
            upperChestLen=upperChestLen,
            chestLen=chestLen,
            waistLen=waistLen,
            hipLen=hipLen,
            upperLegLen=upperLegLen,
            lowerLegLen=lowerLegLen,
        )

        ph_filt = (
            outFilteredHmdPos
            if outFilteredHmdPos is not None
            else np.empty(nTotal * 3, dtype=np.float64)
        )
        qh_filt = (
            outFilteredHmdRot
            if outFilteredHmdRot is not None
            else np.empty(nTotal * 4, dtype=np.float64)
        )
        q_raw_filt = (
            outFilteredQRaw
            if outFilteredQRaw is not None
            else np.empty(nTotal * 36, dtype=np.float32)
        )
        cls._smooth_capture_signals(
            n=nTotal,
            tSec=t_arr,
            connMask=cm_arr,
            connCopy=conn_b,
            qRaw=q_raw_arr,
            hmdPos=hmd_pos_arr,
            hmdRot=hmd_rot_arr,
            outPhFilt=ph_filt,
            outQhFilt=qh_filt,
            outQRawFilt=q_raw_filt,
        )

        t0 = float(t_arr[0])
        total_dur = float(t_arr[nTotal - 1] - t0)
        settle_offset_sec = 1.0 if total_dur >= 15.0 else 0.0
        i_settle = 0
        if settle_offset_sec > 0.0:
            i_settle = int(np.searchsorted(t_arr - t0, settle_offset_sec, side="left"))
        if i_settle >= nTotal - 10:
            i_settle = 0

        dts = np.maximum(1e-3, np.diff(t_arr))
        dt_med = _coerce_in(float(IkMath.medianInPlace(dts.copy(), dts.size)), 0.004, 0.20)
        win_len = int(
            _coerce_in(
                float(int((1.25 / dt_med) + 0.5)), 8.0, float(max(8, nTotal - i_settle))
            )
        )

        # Core body trackers 0..6 govern upright quietness (L810-828)
        core_mask_k = 7 if bool(np.any(conn_b[:7])) else cls.NUM_TRACKERS
        om_max = np.zeros(nTotal, dtype=np.float64)
        if nTotal > 1:
            dt_step = np.maximum(1e-3, np.diff(t_arr))
            qh_2d = qh_filt[: nTotal * 4].reshape(nTotal, 4)
            # Kotlin per-frame max omega loop (L812-827) -> vectorized NumPy
            max_om_step = _quat_angle_deg_batch_xyzw(qh_2d[:-1], qh_2d[1:]) / dt_step
            both_mask = cm_arr[:-1] & cm_arr[1:]
            q_rf_3d = q_raw_filt[: nTotal * 36].reshape(nTotal, cls.NUM_TRACKERS, 4)
            for k in range(core_mask_k):
                bit_ok = (both_mask & (1 << k)) != 0
                if not np.any(bit_ok):
                    continue
                deg_k = (
                    _quat_angle_deg_batch_xyzw(q_rf_3d[:-1, k, :], q_rf_3d[1:, k, :])
                    / dt_step
                )
                max_om_step = np.where(bit_ok & (deg_k > max_om_step), deg_k, max_om_step)
            om_max[1:] = max_om_step
            om_max[0] = om_max[1]

        best_s = i_settle
        n_avail = nTotal - i_settle
        if n_avail >= win_len:
            n_win = n_avail - win_len + 1
            ph_avail = ph_filt[i_settle * 3 : nTotal * 3].reshape(n_avail, 3)
            pr_avail = hmd_pos_arr[i_settle * 3 : nTotal * 3].reshape(n_avail, 3).astype(
                np.float64
            )
            y_avail = ph_avail[:, 1]
            om_avail = om_max[i_settle:nTotal]

            valid_hmd = (
                np.all(np.isfinite(ph_avail), axis=1)
                & (np.sum(ph_avail * ph_avail, axis=1) > 1e-8)
                & np.all(np.isfinite(pr_avail), axis=1)
                & (np.sum(pr_avail * pr_avail, axis=1) > 1e-8)
            )

            # Kotlin prefix sums (L834-933) -> vectorized NumPy cumsum
            pref_y = np.empty(n_avail + 1, dtype=np.float64)
            pref_y[0] = 0.0
            np.cumsum(y_avail, out=pref_y[1:])
            pref_y2 = np.empty(n_avail + 1, dtype=np.float64)
            pref_y2[0] = 0.0
            np.cumsum(y_avail * y_avail, out=pref_y2[1:])
            pref_om = np.empty(n_avail + 1, dtype=np.float64)
            pref_om[0] = 0.0
            np.cumsum(om_avail, out=pref_om[1:])
            pref_vh = np.empty(n_avail + 1, dtype=np.int32)
            pref_vh[0] = 0
            np.cumsum(valid_hmd.astype(np.int32), out=pref_vh[1:])

            mean_ys = (pref_y[win_len:] - pref_y[:-win_len]) / float(win_len)
            mean_y2s = (pref_y2[win_len:] - pref_y2[:-win_len]) / float(win_len)
            std_ys = np.sqrt(np.maximum(0.0, mean_y2s - mean_ys * mean_ys))
            mean_oms = (pref_om[win_len:] - pref_om[:-win_len]) / float(win_len)
            hmd_win_ok = (pref_vh[win_len:] - pref_vh[:-win_len]) == win_len
            min_ys = cls._sliding_window_min(y_avail, win_len)
            peak_oms = cls._sliding_window_max(om_avail, win_len)

            hand_pen = np.zeros(n_win, dtype=np.float64)
            has_hands = (
                hasHandL is not None
                and handPosL is not None
                and hasHandR is not None
                and handPosR is not None
            )
            if has_hands:
                hl_ok = np.asarray(hasHandL[i_settle:nTotal], dtype=np.bool_)
                hr_ok = np.asarray(hasHandR[i_settle:nTotal], dtype=np.bool_)
                bh = (hl_ok & hr_ok).astype(np.int32)
                lhy = np.asarray(handPosL[i_settle * 3 : nTotal * 3], dtype=np.float64)[1::3]
                rhy = np.asarray(handPosR[i_settle * 3 : nTotal * 3], dtype=np.float64)[1::3]
                pref_bh = np.empty(n_avail + 1, dtype=np.int32)
                pref_bh[0] = 0
                np.cumsum(bh, out=pref_bh[1:])
                pref_lhy = np.empty(n_avail + 1, dtype=np.float64)
                pref_lhy[0] = 0.0
                np.cumsum(lhy, out=pref_lhy[1:])
                pref_rhy = np.empty(n_avail + 1, dtype=np.float64)
                pref_rhy[0] = 0.0
                np.cumsum(rhy, out=pref_rhy[1:])
                bh_cnt = pref_bh[win_len:] - pref_bh[:-win_len]
                bh_mask = bh_cnt > 0.8 * win_len
                if np.any(bh_mask):
                    lh_m = (pref_lhy[win_len:] - pref_lhy[:-win_len]) / float(win_len)
                    rh_m = (pref_rhy[win_len:] - pref_rhy[:-win_len]) / float(win_len)
                    asym = np.maximum(0.0, np.abs(lh_m - rh_m) - 0.12)
                    high = np.maximum(0.0, np.maximum(lh_m, rh_m) - (mean_ys - 0.65))
                    hand_pen = np.where(bh_mask, 25.0 * asym + 35.0 * high, 0.0)

            any_valid_hmd_win = bool(np.any(hmd_win_ok))
            quiet_mask = (mean_oms < 10.0) & (peak_oms < 25.0) & (std_ys < 0.018) & hmd_win_ok
            quiet_fb_mask = (mean_oms < 15.0) & hmd_win_ok

            if np.any(quiet_mask):
                q_sorted = np.sort(mean_ys[quiet_mask])
                hmd_upright_ref = float(
                    IkMath.percentileSorted(q_sorted, int(q_sorted.size), 90.0)
                )
            elif np.any(quiet_fb_mask):
                q_sorted = np.sort(mean_ys[quiet_fb_mask])
                hmd_upright_ref = float(
                    IkMath.percentileSorted(q_sorted, int(q_sorted.size), 90.0)
                )
            else:
                all_y_sorted = np.sort(y_avail)
                hmd_upright_ref = float(
                    IkMath.percentileSorted(all_y_sorted, int(all_y_sorted.size), 90.0)
                )

            ok_win = (
                (~any_valid_hmd_win | hmd_win_ok)
                & (min_ys >= hmd_upright_ref - 0.06)
                & (mean_oms < 12.0)
            )
            if np.any(ok_win):
                t_off = t_arr[i_settle : i_settle + n_win] - t0
                scores = (
                    mean_oms
                    + 0.08 * peak_oms
                    + 50.0 * np.maximum(0.0, hmd_upright_ref - mean_ys)
                    + 80.0 * std_ys
                    + 0.015 * t_off
                    + hand_pen
                )
                scores_masked = np.where(ok_win, scores, np.inf)
                best_w = int(np.argmin(scores_masked))
                best_s = i_settle + best_w
            else:
                fb_ok = (~any_valid_hmd_win) | hmd_win_ok
                fb_scores = np.where(
                    fb_ok, mean_oms + 0.05 * peak_oms - 50.0 * mean_ys + hand_pen, np.inf
                )
                best_w = int(np.argmin(fb_scores))
                best_s = i_settle + best_w
                best_fb_mean_om = float(mean_oms[best_w]) if bool(fb_ok[best_w]) else float("inf")
                if best_fb_mean_om > 25.0:
                    return cls._invalid_outcome_static(conn_b, "Stand pose not locked")

        w_end = min(nTotal, best_s + win_len)
        qh_win = qh_filt[best_s * 4 : w_end * 4].reshape(w_end - best_s, 4)
        hy_win = _hmd_yaw_rad_batch_xyzw(qh_win)
        hy_stand = math.atan2(float(np.sum(np.sin(hy_win))), float(np.sum(np.cos(hy_win))))

        ph_win = ph_filt[best_s * 3 : w_end * 3].reshape(w_end - best_s, 3)
        pr_win = hmd_pos_arr[best_s * 3 : w_end * 3].reshape(w_end - best_s, 3).astype(np.float64)
        y_ok = (
            np.all(np.isfinite(ph_win), axis=1)
            & (np.sum(ph_win * ph_win, axis=1) > 1e-8)
            & np.all(np.isfinite(pr_win), axis=1)
            & (np.sum(pr_win * pr_win, axis=1) > 1e-8)
        )
        y_stand = (
            float(np.mean(ph_win[y_ok, 1])) if bool(np.any(y_ok)) else expected_body_height_m
        )

        # SO(3) stand mean per tracker (L1018-1036)
        r_stand_copy = np.tile(np.eye(3, dtype=np.float64).ravel(), (cls.NUM_TRACKERS, 1))
        q_stand_copy: list[Quaternion] = [Quaternion.IDENTITY] * cls.NUM_TRACKERS
        q_rf_win = q_raw_filt[best_s * 36 : w_end * 36].reshape(
            w_end - best_s, cls.NUM_TRACKERS, 4
        )
        cm_win = cm_arr[best_s:w_end]
        for k in range(cls.NUM_TRACKERS):
            sel = (cm_win & (1 << k)) != 0
            if not np.any(sel):
                continue
            mats = quat_to_mat3_batch_xyzw(q_rf_win[sel, k, :])
            m_sum = np.sum(mats, axis=0).ravel()
            r_mean = IkMath.projectToSo3(m_sum)
            r_stand_copy[k] = r_mean
            q_stand_copy[k] = mat3ToQuat(r_mean, 0)

        eval_off = i_settle if (i_settle > 0 and nTotal - i_settle >= 10) else 0
        n_ev = nTotal - eval_off
        t_ev = t_arr if eval_off == 0 else t_arr[eval_off:nTotal].copy()
        conn_ev = cm_arr if eval_off == 0 else cm_arr[eval_off:nTotal].copy()
        ph_ev = ph_filt if eval_off == 0 else ph_filt[eval_off * 3 : nTotal * 3].copy()
        qh_ev = qh_filt if eval_off == 0 else qh_filt[eval_off * 4 : nTotal * 4].copy()
        ph_ev_raw = (
            hmd_pos_arr if eval_off == 0 else hmd_pos_arr[eval_off * 3 : nTotal * 3].copy()
        )
        qh_ev_raw = (
            hmd_rot_arr if eval_off == 0 else hmd_rot_arr[eval_off * 4 : nTotal * 4].copy()
        )
        has_hand_l_ev = (
            hasHandL
            if (hasHandL is None or eval_off == 0 or len(hasHandL) < nTotal)
            else np.asarray(hasHandL[eval_off:nTotal], dtype=np.bool_).copy()
        )
        hand_pos_l_ev = (
            handPosL
            if (handPosL is None or eval_off == 0 or len(handPosL) < nTotal * 3)
            else np.asarray(handPosL[eval_off * 3 : nTotal * 3], dtype=np.float32).copy()
        )
        has_hand_r_ev = (
            hasHandR
            if (hasHandR is None or eval_off == 0 or len(hasHandR) < nTotal)
            else np.asarray(hasHandR[eval_off:nTotal], dtype=np.bool_).copy()
        )
        hand_pos_r_ev = (
            handPosR
            if (handPosR is None or eval_off == 0 or len(handPosR) < nTotal * 3)
            else np.asarray(handPosR[eval_off * 3 : nTotal * 3], dtype=np.float32).copy()
        )

        stand_start_ev = int(_coerce_in(float(best_s - eval_off), 0.0, float(max(0, n_ev - 1))))
        stand_end_ev = int(_coerce_in(float(w_end - eval_off), 1.0, float(n_ev)))

        return cls._solve_from_primitive_arrays(
            n=n_ev,
            rawOff=eval_off,
            tArr=t_ev,
            connMask=conn_ev,
            qRawFilt=q_raw_filt,
            qRawFloat=q_raw_arr,
            aRaw=a_raw_arr,
            hmdPosFilt=ph_ev,
            hmdRotFilt=qh_ev,
            hmdPosRawFloat=ph_ev_raw,
            hmdRotRawFloat=qh_ev_raw,
            rStandCopy=r_stand_copy,
            qStandCopy=q_stand_copy,
            hyStand=hy_stand,
            yStand=y_stand,
            connCopy=conn_b,
            armsCopy=armsCopy,
            hasHandL=has_hand_l_ev,
            handPosL=hand_pos_l_ev,
            hasHandR=has_hand_r_ev,
            handPosR=hand_pos_r_ev,
            uNomPriors=uNomPriors,
            usingLearnedU=usingLearnedU,
            torsoAndArmBoutFallback=True,
            allowNonSquatWalkFallback=allowNonSquatWalkFallback,
            standStartIdx=stand_start_ev,
            standEndIdx=stand_end_ev,
            headShift=headShift,
            neckLength=neckLength,
            shouldersWidth=shouldersWidth,
            shouldersDistance=shouldersDistance,
            upperArmLength=upperArmLength,
            lowerArmLength=lowerArmLength,
            upperChestLen=upperChestLen,
            chestLen=chestLen,
            waistLen=waistLen,
            hipLen=hipLen,
            upperLegLen=upperLegLen,
            lowerLegLen=lowerLegLen,
            hipsWidth=hipsWidth,
            computeStrapWarmStart=computeStrapWarmStart,
        )

    @classmethod
    def _solve_from_captured_arrays(
        cls,
        n: int,
        tArr: np.ndarray,
        connMask: np.ndarray,
        qRawFloat: np.ndarray,
        aRawFloat: np.ndarray,
        hmdPosFloat: np.ndarray,
        hmdRotFloat: np.ndarray,
        rStandCopy: np.ndarray,
        qStandCopy: list[Quaternion],
        hyStand: float,
        yStand: float,
        connCopy: np.ndarray,
        armsCopy: Sequence[ArmsResetModes],
        hasHandL: Optional[np.ndarray] = None,
        handPosL: Optional[np.ndarray] = None,
        hasHandR: Optional[np.ndarray] = None,
        handPosR: Optional[np.ndarray] = None,
        uNomPriors: Optional[Sequence[np.ndarray]] = None,
        usingLearnedU: bool = False,
        torsoAndArmBoutFallback: bool = False,
        standStartIdx: int = -1,
        standEndIdx: int = -1,
        headShift: float = DEFAULT_HEAD_SHIFT_M,
        neckLength: float = DEFAULT_NECK_LENGTH_M,
        shouldersWidth: float = DEFAULT_SHOULDERS_WIDTH_M,
        shouldersDistance: float = DEFAULT_SHOULDERS_DISTANCE_M,
        upperArmLength: float = DEFAULT_UPPER_ARM_LEN_M,
        lowerArmLength: float = DEFAULT_LOWER_ARM_LEN_M,
        upperChestLen: float = DEFAULT_UPPER_CHEST_LEN_M,
        chestLen: float = DEFAULT_CHEST_LEN_M,
        waistLen: float = DEFAULT_WAIST_LEN_M,
        hipLen: float = DEFAULT_HIP_LEN_M,
        upperLegLen: float = DEFAULT_UPPER_LEG_LEN_M,
        lowerLegLen: float = DEFAULT_LOWER_LEG_LEN_M,
        hipsWidth: float = DEFAULT_HIPS_WIDTH_M,
        computeStrapWarmStart: bool = False,
    ) -> ContinuousMountingCalibrator.SolveOutcome:
        ph_filt = np.empty(n * 3, dtype=np.float64)
        qh_filt = np.empty(n * 4, dtype=np.float64)
        q_raw_filt = np.empty(n * 36, dtype=np.float32)
        cls._smooth_capture_signals(
            n=n,
            tSec=tArr,
            connMask=connMask,
            connCopy=connCopy,
            qRaw=qRawFloat,
            hmdPos=hmdPosFloat,
            hmdRot=hmdRotFloat,
            outPhFilt=ph_filt,
            outQhFilt=qh_filt,
            outQRawFilt=q_raw_filt,
        )
        return cls._solve_from_primitive_arrays(
            n=n,
            rawOff=0,
            tArr=tArr,
            connMask=connMask,
            qRawFilt=q_raw_filt,
            qRawFloat=qRawFloat,
            aRaw=aRawFloat,
            hmdPosFilt=ph_filt,
            hmdRotFilt=qh_filt,
            hmdPosRawFloat=hmdPosFloat,
            hmdRotRawFloat=hmdRotFloat,
            rStandCopy=rStandCopy,
            qStandCopy=qStandCopy,
            hyStand=hyStand,
            yStand=yStand,
            connCopy=connCopy,
            armsCopy=armsCopy,
            hasHandL=hasHandL,
            handPosL=handPosL,
            hasHandR=hasHandR,
            handPosR=handPosR,
            uNomPriors=uNomPriors,
            usingLearnedU=usingLearnedU,
            torsoAndArmBoutFallback=torsoAndArmBoutFallback,
            allowNonSquatWalkFallback=True,
            standStartIdx=standStartIdx,
            standEndIdx=standEndIdx,
            headShift=headShift,
            neckLength=neckLength,
            shouldersWidth=shouldersWidth,
            shouldersDistance=shouldersDistance,
            upperArmLength=upperArmLength,
            lowerArmLength=lowerArmLength,
            upperChestLen=upperChestLen,
            chestLen=chestLen,
            waistLen=waistLen,
            hipLen=hipLen,
            upperLegLen=upperLegLen,
            lowerLegLen=lowerLegLen,
            hipsWidth=hipsWidth,
            computeStrapWarmStart=computeStrapWarmStart,
        )

    @dataclass
    class _TiltSvdStageResult:
        phi: np.ndarray
        peakTilt: np.ndarray
        planarity: np.ndarray
        confident: np.ndarray
        worldYawStandRad: float
        thTilt: np.ndarray

    @classmethod
    def solveTiltSvdStage(
        cls,
        n: int,
        rawOff: int,
        tArr: np.ndarray,
        connMask: np.ndarray,
        qRawFilt: np.ndarray,
        hmdPosFilt: np.ndarray,
        hyArr: np.ndarray,
        hmdSpd: np.ndarray,
        rStandCopy: np.ndarray,
        hyStand: float,
        yStand: float,
        expectedBodyHeightM: float,
        connCopy: np.ndarray,
        armsCopy: Sequence[ArmsResetModes],
        dtMed: float,
        fs: float,
        padSamples: int,
        torsoAndArmBoutFallback: bool,
        standStartIdx: int,
        standEndIdx: int,
    ) -> ContinuousMountingCalibrator._TiltSvdStageResult:
        """Stage-1 ``Continuous_TiltSVD`` with Huber-IRLS 2x2 SVD & bout fallbacks (L1205-1855)."""
        t_a = np.asarray(tArr[:n], dtype=np.float64)
        cm = np.asarray(connMask[:n], dtype=np.int32)
        ph_y = np.asarray(hmdPosFilt[: n * 3], dtype=np.float64)[1::3]
        hy_a = np.asarray(hyArr[:n], dtype=np.float64)
        spd_a = np.asarray(hmdSpd[:n], dtype=np.float64)
        r_stand = np.asarray(rStandCopy, dtype=np.float64).reshape(cls.NUM_TRACKERS, 3, 3)

        vx_all = np.zeros((cls.NUM_TRACKERS, n), dtype=np.float64)
        vz_all = np.zeros((cls.NUM_TRACKERS, n), dtype=np.float64)
        tilt_all = np.zeros((cls.NUM_TRACKERS, n), dtype=np.float64)
        cum_torso_wy = np.zeros((3, n), dtype=np.float64)
        exact_torso_wy = np.zeros((3, n), dtype=np.float64)

        q_slice = np.asarray(
            qRawFilt[rawOff * 36 : (rawOff + n) * 36], dtype=np.float32
        ).reshape(n, cls.NUM_TRACKERS, 4)

        # Kotlin per-frame quatToMat3 & torso yaw loop (L1244-1313) -> vectorized NumPy
        max_any_t = np.zeros(n, dtype=np.float64)
        l_t = np.full(n, -1.0, dtype=np.float64)
        r_t = np.full(n, -1.0, dtype=np.float64)
        torso_conn_mask = np.zeros(n, dtype=np.int32)
        max_torso_tilt = np.zeros(n, dtype=np.float64)

        for k in range(cls.NUM_TRACKERS):
            idx_k = np.flatnonzero((cm & (1 << k)) != 0)
            if idx_k.size == 0:
                continue
            mats_k = quat_to_mat3_batch_xyzw(q_slice[idx_k, k, :])
            rs_k = r_stand[k]
            s1 = rs_k[1, :]  # row 1 of rStandCopy[k]
            vy = np.einsum("nij,j->ni", mats_k, s1)
            t_deg = np.arccos(np.clip(vy[:, 1], -1.0, 1.0)) * cls._RAD_TO_DEG

            vx_all[k, idx_k] = vy[:, 0]
            vz_all[k, idx_k] = vy[:, 2]
            tilt_all[k, idx_k] = t_deg
            max_any_t[idx_k] = np.maximum(max_any_t[idx_k], t_deg)
            if k == 3:
                l_t[idx_k] = t_deg
            elif k == 4:
                r_t[idx_k] = t_deg

            if k < 3:
                torso_conn_mask[idx_k] |= 1 << k
                max_torso_tilt[idx_k] = np.maximum(max_torso_tilt[idx_k], t_deg)

                # Exact finite vertical yaw of R_curr * rStand^T
                e00 = np.sum(mats_k[:, 0, :] * rs_k[0, :], axis=1)
                e02 = np.sum(mats_k[:, 0, :] * rs_k[2, :], axis=1)
                e20 = np.sum(mats_k[:, 2, :] * rs_k[0, :], axis=1)
                e22 = np.sum(mats_k[:, 2, :] * rs_k[2, :], axis=1)
                es = e02 - e20
                ec = e00 + e22
                exact_torso_wy[k, idx_k] = np.where(
                    es * es + ec * ec < 1e-12, 0.0, np.arctan2(es, ec)
                )

                # Incremental cumulative vertical yaw across connected frames within GAP_RESET_SEC
                cum_vals = np.zeros(idx_k.size, dtype=np.float64)
                if idx_k.size > 1:
                    dt_k = t_a[idx_k[1:]] - t_a[idx_k[:-1]]
                    m_cur = mats_k[1:]
                    m_prv = mats_k[:-1]
                    d00 = np.sum(m_cur[:, 0, :] * m_prv[:, 0, :], axis=1)
                    d02 = np.sum(m_cur[:, 0, :] * m_prv[:, 2, :], axis=1)
                    d20 = np.sum(m_cur[:, 2, :] * m_prv[:, 0, :], axis=1)
                    d22 = np.sum(m_cur[:, 2, :] * m_prv[:, 2, :], axis=1)
                    ds = d02 - d20
                    dc = d00 + d22
                    step_ok = (dt_k <= cls.GAP_RESET_SEC) & (ds * ds + dc * dc >= 1e-12)
                    steps = np.where(step_ok, np.arctan2(ds, dc), 0.0)
                    np.cumsum(steps, out=cum_vals[1:])
                # Forward-fill onto disconnected gaps (0.0 before first connected frame)
                pos_arr = np.full(n, -1, dtype=np.intp)
                pos_arr[idx_k] = np.arange(idx_k.size, dtype=np.intp)
                np.maximum.accumulate(pos_arr, out=pos_arr)
                cum_torso_wy[k] = np.where(pos_arr >= 0, cum_vals[np.maximum(0, pos_arr)], 0.0)

        th_tilt = np.where(
            (l_t >= 0.0) & (r_t >= 0.0),
            0.5 * (l_t + r_t),
            np.where(l_t >= 0.0, l_t, np.where(r_t >= 0.0, r_t, max_any_t)),
        )

        # Anchor standRefIdx strictly inside StandLock (batch) or pre-squat stand window (live)
        has_explicit_stand_win = (0 <= standStartIdx < n) and (standEndIdx > standStartIdx)
        stand_ref_idx = 0
        if has_explicit_stand_win:
            hi = min(n, standEndIdx)
            sl_mask = torso_conn_mask[standStartIdx:hi] != 0
            if np.any(sl_mask):
                tilts_sl = np.where(sl_mask, max_torso_tilt[standStartIdx:hi], np.inf)
                stand_ref_idx = standStartIdx + int(np.argmin(tilts_sl))
            else:
                stand_ref_idx = standStartIdx
        else:
            bend_cond = (
                (th_tilt >= 15.0)
                | (max_torso_tilt >= 15.0)
                | (ph_y < yStand - 0.12 * expectedBodyHeightM)
            )
            bend_idx = np.flatnonzero(bend_cond)
            first_bend_idx = int(bend_idx[0]) if bend_idx.size > 0 else n
            pre_search_end = max(1, min(first_bend_idx, max(1, int(2.0 * fs))))
            sl_mask = torso_conn_mask[:pre_search_end] != 0
            if np.any(sl_mask):
                tilts_sl = np.where(sl_mask, max_torso_tilt[:pre_search_end], np.inf)
                stand_ref_idx = int(np.argmin(tilts_sl))

        # Pre-bend lag upright torso yaw anchor (L1346-1382)
        pre_bend_lag = max(1, int(0.25 * fs))
        is_upright_frame = (
            (torso_conn_mask != 0)
            & (max_torso_tilt <= 4.5)
            & (ph_y >= yStand - 0.05 * expectedBodyHeightM)
        )
        two_pi = 2.0 * math.pi
        unwrapped_u = np.empty((3, n), dtype=np.float64)
        pres_u = np.empty((3, n), dtype=np.bool_)
        for k in range(3):
            pres_u[k] = (torso_conn_mask & (1 << k)) != 0
            ref_cum = cum_torso_wy[k] - cum_torso_wy[k, stand_ref_idx]
            yk = exact_torso_wy[k]
            unwrapped_u[k] = yk + np.rint((ref_cum - yk) / two_pi) * two_pi
        cnt_u = pres_u[0].astype(np.int32) + pres_u[1].astype(np.int32) + pres_u[2].astype(np.int32)
        raw_upright_yaw = np.zeros(n, dtype=np.float64)
        u1 = is_upright_frame & (cnt_u == 1)
        if np.any(u1):
            raw_upright_yaw[u1] = np.where(
                pres_u[0, u1],
                unwrapped_u[0, u1],
                np.where(pres_u[1, u1], unwrapped_u[1, u1], unwrapped_u[2, u1]),
            )
        u2 = is_upright_frame & (cnt_u == 2)
        if np.any(u2):
            raw_upright_yaw[u2] = 0.5 * (
                np.where(pres_u[0, u2], unwrapped_u[0, u2], 0.0)
                + np.where(pres_u[1, u2], unwrapped_u[1, u2], 0.0)
                + np.where(pres_u[2, u2], unwrapped_u[2, u2], 0.0)
            )
        u3 = is_upright_frame & (cnt_u >= 3)
        if np.any(u3):
            a0, a1, a2 = unwrapped_u[0, u3], unwrapped_u[1, u3], unwrapped_u[2, u3]
            raw_upright_yaw[u3] = np.maximum(
                np.minimum(a0, a1), np.minimum(np.maximum(a0, a1), a2)
            )

        # Consecutive upright run length & lagged anchor forward-fill (exact match L1353-1382)
        idx_zero = np.where(~is_upright_frame, np.arange(n, dtype=np.intp), -1)
        np.maximum.accumulate(idx_zero, out=idx_zero)
        upright_run = np.arange(n, dtype=np.intp) - idx_zero
        upd_mask = upright_run > pre_bend_lag
        upd_idx = np.where(upd_mask, np.arange(n, dtype=np.intp), -1)
        np.maximum.accumulate(upd_idx, out=upd_idx)
        torso_yaw_rad = np.where(
            upd_idx >= 0,
            raw_upright_yaw[np.maximum(0, upd_idx - pre_bend_lag)],
            0.0,
        )

        # De-rotate tilt vectors by -torsoYawRad (L1384-1397)
        nz_yaw = torso_yaw_rad != 0.0
        if np.any(nz_yaw):
            ca = np.cos(-torso_yaw_rad)
            sa = np.sin(-torso_yaw_rad)
            for k in range(cls.NUM_TRACKERS):
                rot_m = nz_yaw & ((cm & (1 << k)) != 0)
                if not np.any(rot_m):
                    continue
                x_k = vx_all[k, rot_m]
                z_k = vz_all[k, rot_m]
                vx_all[k, rot_m] = ca[rot_m] * x_k + sa[rot_m] * z_k
                vz_all[k, rot_m] = -sa[rot_m] * x_k + ca[rot_m] * z_k

        # Walk exclusion & reclined/chair-sit >92 deg clean-squat gating (L1399-1518)
        upright_hmd = ph_y >= yStand - 0.15 * expectedBodyHeightM
        non_walk_mask = ~((spd_a > 0.35) & upright_hmd & (th_tilt < 25.0))
        nw_tilts = th_tilt[non_walk_mask]
        max_non_walk_th = float(np.max(nw_tilts)) if nw_tilts.size > 0 else 0.0

        squat_mask = np.zeros(n, dtype=np.bool_)
        max_clean_squat_th = 0.0
        min_clean_drop_m = 0.15 * expectedBodyHeightM
        require_bilateral_th = bool(connCopy[3]) and bool(connCopy[4])

        # Helper to extract contiguous True runs of a boolean mask via NumPy diff
        def _true_runs(mask_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if mask_1d.size == 0 or not np.any(mask_1d):
                empty = np.empty(0, dtype=np.intp)
                return empty, empty
            padded = np.empty(mask_1d.size + 2, dtype=np.int8)
            padded[0] = 0
            padded[1:-1] = mask_1d
            padded[-1] = 0
            d = np.diff(padded)
            return np.flatnonzero(d == 1), np.flatnonzero(d == -1)

        ep_active = non_walk_mask & (th_tilt >= 5.0)
        ep_starts, ep_ends = _true_runs(ep_active)

        if max_non_walk_th > 92.0:
            for s_scan, e_scan in zip(ep_starts.tolist(), ep_ends.tolist()):
                ep_peak = float(np.max(th_tilt[s_scan:e_scan]))
                cm_sl = cm[s_scan:e_scan]
                m_lth = (cm_sl & (1 << 3)) != 0
                m_rth = (cm_sl & (1 << 4)) != 0
                m_lsh = (cm_sl & (1 << 5)) != 0
                m_rsh = (cm_sl & (1 << 6)) != 0
                ep_max_lth = float(np.max(tilt_all[3, s_scan:e_scan][m_lth])) if np.any(m_lth) else 0.0
                ep_max_rth = float(np.max(tilt_all[4, s_scan:e_scan][m_rth])) if np.any(m_rth) else 0.0
                ep_max_shin = 0.0
                if np.any(m_lsh):
                    ep_max_shin = max(ep_max_shin, float(np.max(tilt_all[5, s_scan:e_scan][m_lsh])))
                if np.any(m_rsh):
                    ep_max_shin = max(ep_max_shin, float(np.max(tilt_all[6, s_scan:e_scan][m_rsh])))
                ep_min_hmd_y = float(np.min(ph_y[s_scan:e_scan]))
                bilateral_ok = (not require_bilateral_th) or (
                    ep_max_lth >= 20.0 and ep_max_rth >= 20.0
                )
                clean_squat_ep = (
                    (e_scan - s_scan) >= 5
                    and 25.0 <= ep_peak <= 88.0
                    and ep_max_shin <= 65.0
                    and (yStand - ep_min_hmd_y) >= min_clean_drop_m
                    and bilateral_ok
                )
                if clean_squat_ep and ep_peak > max_clean_squat_th:
                    max_clean_squat_th = ep_peak

        gate_clean_squats_only = max_clean_squat_th > 0.0
        ep_peak_thresh = max(
            10.0, 0.50 * (max_clean_squat_th if gate_clean_squats_only else max_non_walk_th)
        )
        for ep_start, ep_end in zip(ep_starts.tolist(), ep_ends.tolist()):
            ep_peak = float(np.max(th_tilt[ep_start:ep_end]))
            if gate_clean_squats_only:
                cm_sl = cm[ep_start:ep_end]
                m_lth = (cm_sl & (1 << 3)) != 0
                m_rth = (cm_sl & (1 << 4)) != 0
                m_lsh = (cm_sl & (1 << 5)) != 0
                m_rsh = (cm_sl & (1 << 6)) != 0
                ep_max_lth = float(np.max(tilt_all[3, ep_start:ep_end][m_lth])) if np.any(m_lth) else 0.0
                ep_max_rth = float(np.max(tilt_all[4, ep_start:ep_end][m_rth])) if np.any(m_rth) else 0.0
                ep_max_shin = 0.0
                if np.any(m_lsh):
                    ep_max_shin = max(ep_max_shin, float(np.max(tilt_all[5, ep_start:ep_end][m_lsh])))
                if np.any(m_rsh):
                    ep_max_shin = max(ep_max_shin, float(np.max(tilt_all[6, ep_start:ep_end][m_rsh])))
                ep_min_hmd_y = float(np.min(ph_y[ep_start:ep_end]))
                bilateral_ok = (not require_bilateral_th) or (
                    ep_max_lth >= 20.0 and ep_max_rth >= 20.0
                )
                accept_ep = (
                    (ep_end - ep_start) >= 5
                    and ep_peak >= ep_peak_thresh
                    and ep_peak <= 88.0
                    and ep_max_shin <= 65.0
                    and (yStand - ep_min_hmd_y) >= min_clean_drop_m
                    and bilateral_ok
                )
            else:
                accept_ep = ep_peak >= ep_peak_thresh
            if accept_ep:
                pad_l = max(0, ep_start - padSamples)
                pad_r = min(n, ep_end + padSamples)
                squat_mask[pad_l:pad_r] = True

        n_squat = int(np.count_nonzero(squat_mask))
        first_real_squat_idx = -1
        last_real_squat_idx = -1
        if n_squat >= 15:
            real_sq = np.flatnonzero(squat_mask & ((th_tilt >= 12.0) | (max_torso_tilt >= 12.0)))
            if real_sq.size > 0:
                first_real_squat_idx = int(real_sq[0])
                last_real_squat_idx = int(real_sq[-1])
        else:
            squat_mask[:] = True

        world_yaw_stand_rad = cls.computeStandBodyWorldYawRad(
            n=n,
            tArr=t_a,
            dtMed=dtMed,
            hyArr=hy_a,
            hyStand=hyStand,
            hmdPosFilt=hmdPosFilt,
            hmdSpd=spd_a,
            yStand=yStand,
            expectedBodyHeightM=expectedBodyHeightM,
            maxTorsoTiltArr=max_torso_tilt,
            torsoConnMask=torso_conn_mask,
            cumTorsoWy=cum_torso_wy,
            exactTorsoWy=exact_torso_wy,
            standRefIdx=stand_ref_idx,
            firstRealSquatIdx=first_real_squat_idx,
            lastRealSquatIdx=last_real_squat_idx,
            hasExplicitStandWindow=has_explicit_stand_win,
        )

        sq_tilts = th_tilt[squat_mask]
        max_th_tilt = float(np.max(sq_tilts)) if sq_tilts.size > 0 else 0.0
        deep_thresh = 0.70 * max(max_th_tilt, 1.0)
        deep_mask = squat_mask & (th_tilt >= deep_thresh)
        if int(np.count_nonzero(deep_mask)) < 3:
            deep_mask = squat_mask.copy()

        phi = np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        peak_tilt = np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        planarity = np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        confident = np.zeros(cls.NUM_TRACKERS, dtype=np.bool_)

        def solve_tracker_on_mask(
            k: int,
            mask: np.ndarray,
            ref_deep_mask: np.ndarray,
            out: np.ndarray,
        ) -> bool:
            # Kotlin solveTrackerOnMask (L1561-1662) -> vectorized NumPy Huber-IRLS SVD
            valid = mask & ((cm & (1 << k)) != 0)
            if not np.any(valid):
                out[0] = 0.0
                out[1] = 0.0
                out[2] = 0.0
                return False
            tk_v = tilt_all[k, valid]
            pk = float(np.max(tk_v))

            sign_m = valid & ref_deep_mask
            sign_cnt = int(np.count_nonzero(sign_m))
            if sign_cnt > 0:
                sign_rx = float(np.sum(vx_all[k, sign_m])) / float(sign_cnt)
                sign_rz = float(np.sum(vz_all[k, sign_m])) / float(sign_cnt)
            else:
                sign_rx = 0.0
                sign_rz = 0.0

            act_m = valid & (tilt_all[k] >= cls.ACTIVE_TILT_DEG)
            n_act = int(np.count_nonzero(act_m))
            if n_act < 3:
                act_m = valid
                n_act = int(np.count_nonzero(act_m))
            if n_act < 2:
                out[0] = 0.0
                out[1] = pk
                out[2] = 0.0
                return False

            act_vx = vx_all[k, act_m]
            act_vz = vz_all[k, act_m]
            sxx = float(np.dot(act_vx, act_vx))
            sxz = float(np.dot(act_vx, act_vz))
            szz = float(np.dot(act_vz, act_vz))
            svd0 = IkMath.svd2x2Scatter(sxx, sxz, szz)
            ux = float(svd0[0])
            uz = float(svd0[1])
            plan = float(svd0[2])
            if sign_rx * ux + sign_rz * uz < 0.0:
                ux = -ux
                uz = -uz

            for _ in range(5):
                perp = np.abs(act_vx * (-uz) + act_vz * ux)
                med_perp = float(np.median(perp))
                scale = max(med_perp * 1.4826, 0.015)
                w = np.minimum(1.0, (1.345 * scale) / np.maximum(perp, 1e-6))
                w_vx = w * act_vx
                wxx = float(np.dot(w_vx, act_vx))
                wxz = float(np.dot(w_vx, act_vz))
                wzz = float(np.dot(w * act_vz, act_vz))
                svd_h = IkMath.svd2x2Scatter(wxx, wxz, wzz)
                ux = float(svd_h[0])
                uz = float(svd_h[1])
                if sign_rx * ux + sign_rz * uz < 0.0:
                    ux = -ux
                    uz = -uz

            phi_k = cls.phiFromTiltVec(ux, uz, k, armsCopy[k])
            sign_norm = math.hypot(sign_rx, sign_rz)
            rms_tilt = math.sqrt(max(0.0, (sxx + szz) / float(n_act)))
            sign_clear = (sign_cnt > 0) and (sign_norm >= max(0.08, 0.25 * rms_tilt))
            ok = (pk >= cls.MIN_PEAK_TILT_DEG) and (plan >= cls.MIN_PLANARITY) and sign_clear
            out[0] = phi_k
            out[1] = pk
            out[2] = plan
            return ok

        solve_out = np.zeros(3, dtype=np.float64)
        bout_mask = np.zeros(n, dtype=np.bool_)
        bout_deep_mask = np.zeros(n, dtype=np.bool_)

        for k in range(cls.NUM_TRACKERS):
            if not bool(connCopy[k]):
                continue
            ok = solve_tracker_on_mask(k, squat_mask, deep_mask, solve_out)
            phi[k] = solve_out[0]
            peak_tilt[k] = solve_out[1]
            planarity[k] = solve_out[2]
            confident[k] = ok

            is_thigh = k == 3 or k == 4
            is_shin = k == 5 or k == 6
            standalone_deep_leg_recovery = (
                (not torsoAndArmBoutFallback)
                and (is_thigh or is_shin)
                and (peak_tilt[k] > 92.0)
            )
            allow_bout_fallback = (
                (k == 7 or k == 8)
                or (torsoAndArmBoutFallback and (0 <= k <= 6))
                or standalone_deep_leg_recovery
            )
            if (not ok) and allow_bout_fallback:
                other_thigh = 4 if k == 3 else 3
                min_thigh_bout_samples = max(5, int(0.8 * fs))
                best_score = -1.0
                best_phi = float(phi[k])
                best_pk = float(peak_tilt[k])
                best_plan = float(planarity[k])

                k_active = non_walk_mask & (tilt_all[k] >= 5.0)
                k_starts, k_ends = _true_runs(k_active)
                for s_idx, e_idx in zip(k_starts.tolist(), k_ends.tolist()):
                    ep_pk = float(np.max(tilt_all[k, s_idx:e_idx]))
                    if ep_pk < cls.MIN_PEAK_TILT_DEG or (e_idx - s_idx) < 5:
                        continue
                    pad_l = max(0, s_idx - padSamples)
                    pad_r = min(n, e_idx + padSamples)
                    is_transit_corridor = False
                    if is_thigh:
                        if ep_pk < 28.0 or (e_idx - s_idx) < min_thigh_bout_samples:
                            continue
                        if ep_pk <= 92.0:
                            hy_sl = hy_a[pad_l:pad_r]
                            min_hmd_y = float(np.min(ph_y[pad_l:pad_r]))
                            has_sq_overlap = bool(np.any(squat_mask[pad_l:pad_r]))
                            if (not has_sq_overlap) or (
                                (yStand - min_hmd_y) < 0.18 * expectedBodyHeightM
                            ):
                                continue
                            if bool(connCopy[other_thigh]):
                                other_pk = float(np.max(tilt_all[other_thigh, pad_l:pad_r]))
                                if other_pk < 25.0:
                                    continue
                            hy_mean = math.atan2(
                                float(np.sum(np.sin(hy_sl))), float(np.sum(np.cos(hy_sl)))
                            )
                            max_yaw_dev_deg = float(
                                np.max(np.abs(wrapDeg((hy_sl - hy_mean) * cls._RAD_TO_DEG)))
                            )
                            if max_yaw_dev_deg > 28.0:
                                continue
                            bout_mask[:] = False
                            bout_deep_mask[:] = False
                            deep_a = 0.70 * ep_pk
                            bout_mask[pad_l:pad_r] = True
                            bout_deep_mask[pad_l:pad_r] = tilt_all[k, pad_l:pad_r] >= deep_a
                        else:
                            # epPk > 92 deg: clean bilateral upright-shin [12..70 deg] transit corridor
                            is_transit_corridor = True
                            sh_k = k + 2
                            min_transit_samples = max(5, int(0.45 * fs))
                            bout_mask[:] = False
                            bout_deep_mask[:] = False
                            sl_tk = tilt_all[k, pad_l:pad_r]
                            sl_drop = yStand - ph_y[pad_l:pad_r]
                            tr_ok = (
                                non_walk_mask[pad_l:pad_r]
                                & (sl_tk >= 12.0)
                                & (sl_tk <= 70.0)
                                & (sl_drop >= 0.12 * expectedBodyHeightM)
                            )
                            if bool(connCopy[other_thigh]):
                                ot_sl = tilt_all[other_thigh, pad_l:pad_r]
                                tr_ok &= (ot_sl >= 10.0) & (ot_sl <= 85.0)
                            if bool(connCopy[sh_k]):
                                tr_ok &= tilt_all[sh_k, pad_l:pad_r] <= 65.0
                            n_transit = int(np.count_nonzero(tr_ok))
                            if n_transit < min_transit_samples:
                                continue
                            transit_pk = float(np.max(sl_tk[tr_ok]))
                            max_drop = float(np.max(sl_drop[tr_ok]))
                            has_sq_overlap = bool(np.any(squat_mask[pad_l:pad_r][tr_ok]))
                            if (
                                transit_pk < 28.0
                                or not (has_sq_overlap or gate_clean_squats_only)
                                or max_drop < 0.18 * expectedBodyHeightM
                            ):
                                continue
                            hy_tr = hy_a[pad_l:pad_r][tr_ok]
                            hy_mean = math.atan2(
                                float(np.sum(np.sin(hy_tr))), float(np.sum(np.cos(hy_tr)))
                            )
                            max_yaw_dev_deg = float(
                                np.max(np.abs(wrapDeg((hy_tr - hy_mean) * cls._RAD_TO_DEG)))
                            )
                            if max_yaw_dev_deg > 28.0:
                                continue
                            bout_mask[pad_l:pad_r] = tr_ok
                            deep_a = 0.70 * transit_pk
                            bout_deep_mask[pad_l:pad_r] = tr_ok & (sl_tk >= deep_a)
                    elif standalone_deep_leg_recovery and is_shin:
                        if ep_pk > 92.0:
                            continue
                        hy_sl = hy_a[pad_l:pad_r]
                        min_hmd_y = float(np.min(ph_y[pad_l:pad_r]))
                        if (yStand - min_hmd_y) < 0.18 * expectedBodyHeightM:
                            continue
                        hy_mean = math.atan2(
                            float(np.sum(np.sin(hy_sl))), float(np.sum(np.cos(hy_sl)))
                        )
                        max_yaw_dev_deg = float(
                            np.max(np.abs(wrapDeg((hy_sl - hy_mean) * cls._RAD_TO_DEG)))
                        )
                        if max_yaw_dev_deg > 28.0:
                            continue
                        bout_mask[:] = False
                        bout_deep_mask[:] = False
                        deep_a = 0.70 * ep_pk
                        bout_mask[pad_l:pad_r] = True
                        bout_deep_mask[pad_l:pad_r] = tilt_all[k, pad_l:pad_r] >= deep_a
                    else:
                        bout_mask[:] = False
                        bout_deep_mask[:] = False
                        deep_a = 0.70 * ep_pk
                        bout_mask[pad_l:pad_r] = True
                        bout_deep_mask[pad_l:pad_r] = tilt_all[k, pad_l:pad_r] >= deep_a

                    if solve_tracker_on_mask(k, bout_mask, bout_deep_mask, solve_out):
                        if is_thigh and is_transit_corridor:
                            min_bout_plan = 6.0
                        elif is_thigh:
                            min_bout_plan = 12.0
                        elif standalone_deep_leg_recovery:
                            min_bout_plan = 6.0
                        else:
                            min_bout_plan = 0.0
                        if min_bout_plan > 0.0 and solve_out[2] < min_bout_plan:
                            continue
                        score = float(solve_out[2]) * float(solve_out[1])
                        if score > best_score:
                            best_score = score
                            best_phi = float(solve_out[0])
                            best_pk = float(solve_out[1])
                            best_plan = float(solve_out[2])

                if best_score > 0.0:
                    phi[k] = best_phi
                    peak_tilt[k] = best_pk
                    planarity[k] = best_plan
                    confident[k] = True

        return cls._TiltSvdStageResult(
            phi=phi,
            peakTilt=peak_tilt,
            planarity=planarity,
            confident=confident,
            worldYawStandRad=world_yaw_stand_rad,
            thTilt=th_tilt,
        )

    @classmethod
    def _solve_from_primitive_arrays(
        cls,
        n: int,
        rawOff: int,
        tArr: np.ndarray,
        connMask: np.ndarray,
        qRawFilt: np.ndarray,
        qRawFloat: np.ndarray,
        aRaw: np.ndarray,
        hmdPosFilt: np.ndarray,
        hmdRotFilt: np.ndarray,
        hmdPosRawFloat: np.ndarray,
        hmdRotRawFloat: np.ndarray,
        rStandCopy: np.ndarray,
        qStandCopy: list[Quaternion],
        hyStand: float,
        yStand: float,
        connCopy: np.ndarray,
        armsCopy: Sequence[ArmsResetModes],
        hasHandL: Optional[np.ndarray] = None,
        handPosL: Optional[np.ndarray] = None,
        hasHandR: Optional[np.ndarray] = None,
        handPosR: Optional[np.ndarray] = None,
        uNomPriors: Optional[Sequence[np.ndarray]] = None,
        usingLearnedU: bool = False,
        torsoAndArmBoutFallback: bool = False,
        allowNonSquatWalkFallback: bool = False,
        standStartIdx: int = -1,
        standEndIdx: int = -1,
        headShift: float = DEFAULT_HEAD_SHIFT_M,
        neckLength: float = DEFAULT_NECK_LENGTH_M,
        shouldersWidth: float = DEFAULT_SHOULDERS_WIDTH_M,
        shouldersDistance: float = DEFAULT_SHOULDERS_DISTANCE_M,
        upperArmLength: float = DEFAULT_UPPER_ARM_LEN_M,
        lowerArmLength: float = DEFAULT_LOWER_ARM_LEN_M,
        upperChestLen: float = DEFAULT_UPPER_CHEST_LEN_M,
        chestLen: float = DEFAULT_CHEST_LEN_M,
        waistLen: float = DEFAULT_WAIST_LEN_M,
        hipLen: float = DEFAULT_HIP_LEN_M,
        upperLegLen: float = DEFAULT_UPPER_LEG_LEN_M,
        lowerLegLen: float = DEFAULT_LOWER_LEG_LEN_M,
        hipsWidth: float = DEFAULT_HIPS_WIDTH_M,
        computeStrapWarmStart: bool = False,
    ) -> ContinuousMountingCalibrator.SolveOutcome:
        """Full multi-stage solve pipeline on primitive SoA arrays (L1857-2146)."""
        conn_b = np.asarray(connCopy, dtype=np.bool_).copy()
        total_connected = int(np.count_nonzero(conn_b))
        t_a = np.asarray(tArr[:n], dtype=np.float64)
        cm = np.asarray(connMask[:n], dtype=np.int32)

        expected_body_height_m = cls.computeExpectedStandingBodyHeightM(
            neckLength=neckLength,
            upperChestLen=upperChestLen,
            chestLen=chestLen,
            waistLen=waistLen,
            hipLen=hipLen,
            upperLegLen=upperLegLen,
            lowerLegLen=lowerLegLen,
        )
        if n > 1:
            dts = np.maximum(1e-3, np.diff(t_a))
        else:
            dts = np.array([0.02], dtype=np.float64)
        dt_med = _coerce_in(float(IkMath.medianInPlace(dts.copy(), dts.size)), 0.004, 0.20)
        fs = 1.0 / dt_med
        pad_samples = max(2, int(0.20 / dt_med + 0.5))

        hy_arr = _hmd_yaw_rad_batch_xyzw(
            np.asarray(hmdRotFilt[: n * 4], dtype=np.float64).reshape(n, 4)
        )

        hmd_vel = np.empty(n * 3, dtype=np.float64)
        IkMath.centralDiff1NonUniform(hmdPosFilt, n, 3, t_a, cls.GAP_RESET_SEC, hmd_vel)
        hmd_vel_2d = hmd_vel.reshape(n, 3)
        hmd_vx = hmd_vel_2d[:, 0].copy()
        hmd_vz = hmd_vel_2d[:, 2].copy()
        hmd_spd = np.hypot(hmd_vx, hmd_vz)

        svd_res = cls.solveTiltSvdStage(
            n=n,
            rawOff=rawOff,
            tArr=t_a,
            connMask=cm,
            qRawFilt=qRawFilt,
            hmdPosFilt=hmdPosFilt,
            hyArr=hy_arr,
            hmdSpd=hmd_spd,
            rStandCopy=rStandCopy,
            hyStand=hyStand,
            yStand=yStand,
            expectedBodyHeightM=expected_body_height_m,
            connCopy=conn_b,
            armsCopy=armsCopy,
            dtMed=dt_med,
            fs=fs,
            padSamples=pad_samples,
            torsoAndArmBoutFallback=torsoAndArmBoutFallback,
            standStartIdx=standStartIdx,
            standEndIdx=standEndIdx,
        )
        phi = svd_res.phi
        peak_tilt = svd_res.peakTilt
        planarity = svd_res.planarity
        confident = svd_res.confident
        world_yaw_stand_rad = svd_res.worldYawStandRad
        th_tilt = svd_res.thTilt

        mermaid_delta_deg = np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        mermaid_refined = False
        walk_fwd_total = 0
        non_squat_walk_applied = False

        can_attempt_walk = (
            bool(confident[0])
            and bool(confident[2])
            and (bool(confident[3]) or bool(confident[4]))
            and n >= max(100, int(4.0 * fs))
        )
        if can_attempt_walk:
            walk_res = cls._run_mermaid_walk_polish(
                n=n,
                rawOff=rawOff,
                tArr=t_a,
                connMask=cm,
                qRawFloat=qRawFloat,
                aRaw=aRaw,
                hmdPosFilt=hmdPosFilt,
                hyArr=hy_arr,
                hmdVx=hmd_vx,
                hmdVz=hmd_vz,
                hmdSpd=hmd_spd,
                rStand=rStandCopy,
                hyStand=world_yaw_stand_rad,
                yStand=yStand,
                expectedBodyHeightM=expected_body_height_m,
                phiBase=phi,
                confident=confident,
                thTilt=th_tilt,
                uNomPriors=uNomPriors,
                usingLearnedU=usingLearnedU,
            )
            walk_fwd_total = walk_res.nFwd
            if walk_res.appliedAny:
                for k in cls.LEG_INDICES:
                    if bool(confident[k]) and abs(float(walk_res.deltaDeg[k])) > 1e-4:
                        mermaid_delta_deg[k] = float(walk_res.deltaDeg[k])
                        phi[k] = float(
                            wrapRad(float(phi[k]) + float(walk_res.deltaDeg[k]) * cls._DEG_TO_RAD)
                        )
                        mermaid_refined = True
        elif (
            allowNonSquatWalkFallback
            and bool(conn_b[0])
            and bool(conn_b[2])
            and n >= max(100, int(5.0 * fs))
            and (float(t_a[n - 1] - t_a[0]) >= 5.0)
        ):
            ns_res = cls._run_non_squat_walk_fallback(
                n=n,
                rawOff=rawOff,
                tArr=t_a,
                connMask=cm,
                connCopy=conn_b,
                qRawFloat=qRawFloat,
                aRaw=aRaw,
                hmdPosFilt=hmdPosFilt,
                hmdPosRawFloat=hmdPosRawFloat,
                hmdRotRawFloat=hmdRotRawFloat,
                hyArr=hy_arr,
                hmdVx=hmd_vx,
                hmdVz=hmd_vz,
                hmdSpd=hmd_spd,
                rStand=rStandCopy,
                hyStand=world_yaw_stand_rad,
                yStand=yStand,
                expectedBodyHeightM=expected_body_height_m,
                phiInOut=phi,
                confidentInOut=confident,
                uNomPriors=uNomPriors,
            )
            walk_fwd_total = ns_res.nFwd
            non_squat_walk_applied = ns_res.appliedAny

        # Bent-elbow / sphere-contrast p_hand XYZ fallback ONLY when chest is mounted
        if bool(confident[2]):
            for arm_idx in (7, 8):
                if not bool(conn_b[arm_idx]):
                    continue
                if (
                    bool(confident[arm_idx])
                    and float(peak_tilt[arm_idx]) >= cls._ARM_PRESERVE_MIN_TILT_DEG
                    and float(planarity[arm_idx]) >= cls._ARM_PRESERVE_MIN_PLANARITY
                ):
                    continue
                has_hand_arr = hasHandL if arm_idx == 7 else hasHandR
                hand_pos_arr = handPosL if arm_idx == 7 else handPosR
                if has_hand_arr is None or hand_pos_arr is None:
                    continue
                side_sgn = -1.0 if arm_idx == 7 else 1.0
                solved_phi = cls.solveUpperArmFromHandXyz(
                    n=n,
                    rawOff=rawOff,
                    tArr=t_a,
                    connMask=cm,
                    qRawFilt=qRawFilt,
                    phFilt=hmdPosFilt,
                    qhFilt=hmdRotFilt,
                    rStandCh=rStandCopy[2],
                    rStandUa=rStandCopy[arm_idx],
                    phiChest=float(phi[2]),
                    hyRefOut=world_yaw_stand_rad,
                    armIdx=arm_idx,
                    sideSgn=side_sgn,
                    hasHand=has_hand_arr,
                    handPos=hand_pos_arr,
                    headShift=headShift,
                    neckLength=neckLength,
                    shouldersWidth=shouldersWidth,
                    shouldersDistance=shouldersDistance,
                    upperArmLength=upperArmLength,
                    lowerArmLength=lowerArmLength,
                )
                if solved_phi is not None:
                    phi[arm_idx] = solved_phi
                    confident[arm_idx] = True

        skipped: list[str] = []
        applied_count = 0
        for k in range(cls.NUM_TRACKERS):
            if not bool(conn_b[k]):
                continue
            if bool(confident[k]):
                applied_count += 1
            else:
                skipped.append(cls.BODY_PARTS[k])

        warm_start_map: Optional[dict[str, np.ndarray]] = None
        if computeStrapWarmStart and applied_count > 0 and n >= 25:
            warm_start_map = cls._build_strap_warm_start_from_outcome(
                n=n,
                rawOff=rawOff,
                tArr=t_a,
                connMask=cm,
                connCopy=conn_b,
                confident=confident,
                qRawFilt=qRawFilt,
                aRaw=aRaw,
                rStandCopy=rStandCopy,
                hyRefOut=world_yaw_stand_rad,
                phi=phi,
                upperChestLen=upperChestLen,
                chestLen=chestLen,
                waistLen=waistLen,
                hipLen=hipLen,
                upperLegLen=upperLegLen,
                lowerLegLen=lowerLegLen,
                upperArmLength=upperArmLength,
                hipsWidth=hipsWidth,
                shouldersWidth=shouldersWidth,
            )

        summary_parts = [f"Applied {applied_count}/{total_connected} trackers"]
        if mermaid_refined:
            summary_parts.append(" (Mermaid-Legs refined)")
        if non_squat_walk_applied:
            summary_parts.append(" (ZP-SVF4 walk)")
        if skipped:
            summary_parts.append(f"; skipped {', '.join(skipped)}")
        summary = "".join(summary_parts)

        res = cls.MountingResult(
            appliedCount=applied_count,
            totalCount=total_connected,
            skippedParts=skipped,
            mermaidRefined=mermaid_refined,
            summary=summary,
        )

        return cls.SolveOutcome(
            valid=(applied_count > 0),
            standLocked=True,
            qRawStand=list(qStandCopy),
            hmdYawStandRad=world_yaw_stand_rad,
            phiRad=phi,
            peakTiltDeg=peak_tilt,
            planarity=planarity,
            confident=confident,
            connected=conn_b,
            mermaidRefined=mermaid_refined,
            mermaidDeltaDeg=mermaid_delta_deg,
            walkFwdSamples=walk_fwd_total,
            result=res,
            solvedStrapWarmStart=warm_start_map,
        )

    solveFromPrimitiveArrays = _solve_from_primitive_arrays

    @dataclass
    class _WalkPolishResult:
        nFwd: int
        appliedAny: bool
        deltaDeg: np.ndarray

    @classmethod
    def _compute_aligned_rot_and_world_accel(
        cls,
        n: int,
        rawOff: int,
        k: int,
        qRawFloat: np.ndarray,
        aRaw: np.ndarray,
        rStandK: np.ndarray,
        hyStand: float,
        phiK: float,
        outRAl: np.ndarray,
        outAW: np.ndarray,
    ) -> None:
        """Vectorized ``R_y(hyStand+phiK) * R_raw * R_stand^T * R_y(-phiK)`` and world accel (L2154-2212)."""
        # Kotlin per-sample 3x3 matmul loop -> vectorized NumPy einsum
        psi_w = hyStand + phiK
        cw = math.cos(psi_w)
        sw = math.sin(psi_w)
        cp = math.cos(-phiK)
        sp = math.sin(-phiK)

        rs = np.asarray(rStandK, dtype=np.float64).reshape(3, 3)
        ry_neg_phi = np.array(
            [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64
        )
        rm = rs.T @ ry_neg_phi
        ry_w = np.array(
            [[cw, 0.0, sw], [0.0, 1.0, 0.0], [-sw, 0.0, cw]], dtype=np.float64
        )

        q_k = np.asarray(
            qRawFloat[rawOff * 36 : (rawOff + n) * 36], dtype=np.float32
        ).reshape(n, cls.NUM_TRACKERS, 4)[:, k, :]
        r_raw = quat_to_mat3_batch_xyzw(q_k)
        r_mid = r_raw @ rm
        r_al = np.einsum("ij,njk->nik", ry_w, r_mid)
        outRAl[: n * 9] = r_al.reshape(n * 9)

        a_k = (
            np.asarray(aRaw[rawOff * 27 : (rawOff + n) * 27], dtype=np.float32)
            .reshape(n, cls.NUM_TRACKERS, 3)[:, k, :]
            .astype(np.float64)
        )
        out_a_2d = outAW[: n * 3].reshape(n, 3)
        out_a_2d[:, 0] = cw * a_k[:, 0] + sw * a_k[:, 2]
        out_a_2d[:, 1] = a_k[:, 1]
        out_a_2d[:, 2] = -sw * a_k[:, 0] + cw * a_k[:, 2]

    class _ArmHandWorkspace:
        __slots__ = (
            "pSh",
            "mRel",
            "hpFilt",
            "bentM",
            "bentSin2",
            "bentDists",
            "absRes",
            "allDists",
            "absResCopy",
        )

        def __init__(self, m: int) -> None:
            self.pSh = np.zeros((m, 3), dtype=np.float64)
            self.mRel = np.zeros((m, 3, 3), dtype=np.float64)
            self.hpFilt = np.zeros((m, 3), dtype=np.float64)
            self.bentM = np.zeros(m, dtype=np.float64)
            self.bentSin2 = np.zeros(m, dtype=np.float64)
            self.bentDists = np.zeros(m, dtype=np.float64)
            self.absRes = np.zeros(m, dtype=np.float64)
            self.allDists = np.zeros(m, dtype=np.float64)
            self.absResCopy = np.zeros(m, dtype=np.float64)

    @classmethod
    def _eval_arm_hand_metrics(
        cls,
        ws: ContinuousMountingCalibrator._ArmHandWorkspace,
        m: int,
        stride: int,
        hyRefOut: float,
        phi: float,
        lUa: float,
        lLa: float,
        dNom: float,
        outStats: np.ndarray,
    ) -> None:
        """Vectorized arm-hand bent-elbow & sphere-contrast objective (L2226-2342)."""
        # Kotlin per-sample arm-hand scan loop -> vectorized NumPy
        psi = hyRefOut + phi
        cw = math.cos(psi)
        sw = math.sin(psi)
        cp = math.cos(phi)
        sp = math.sin(phi)
        min_valid_dist = lLa - 0.06
        max_valid_dist = lLa + 0.18
        align_scale = 15.0 * cls._DEG_TO_RAD

        m_rel = ws.mRel[:m:stride]
        p_sh = ws.pSh[:m:stride]
        hp_f = ws.hpFilt[:m:stride]

        m01 = m_rel[:, 0, 1]
        m11 = m_rel[:, 1, 1]
        m21 = m_rel[:, 2, 1]
        u1x = cw * m01 + sw * m21
        u1y = m11
        u1z = -sw * m01 + cw * m21

        vx = hp_f[:, 0] - (p_sh[:, 0] - lUa * u1x)
        vy = hp_f[:, 1] - (p_sh[:, 1] - lUa * u1y)
        vz = hp_f[:, 2] - (p_sh[:, 2] - lUa * u1z)
        dist = np.sqrt(vx * vx + vy * vy + vz * vz)

        valid = dist > 1e-6
        n_eval = int(np.count_nonzero(valid))
        if n_eval == 0:
            outStats[0] = math.inf
            outStats[1] = 0.0
            outStats[2] = 0.0
            outStats[3] = 9.99
            outStats[4] = 0.0
            outStats[5] = 0.0
            return

        dist_v = dist[valid]
        vx_v = vx[valid]
        vy_v = vy[valid]
        vz_v = vz[valid]
        u1x_v = u1x[valid]
        u1y_v = u1y[valid]
        u1z_v = u1z[valid]
        m_v = m_rel[valid]

        r_sph = dist_v - dNom
        abs_r = np.abs(r_sph)
        r_sph2 = r_sph * r_sph
        c_denom = 0.045 * 0.045
        sph_cauchy_terms = r_sph2 / (r_sph2 + c_denom)
        sph_cauchy_sum = float(np.sum(sph_cauchy_terms))
        clip_r = np.minimum(0.20, abs_r)
        sph_huber_sum = float(np.sum(clip_r * clip_r))
        sph_inliers = int(np.count_nonzero(abs_r <= cls._HAND_DIST_TOL_M))

        cos_flex = np.clip(
            (-vx_v * u1x_v - vy_v * u1y_v - vz_v * u1z_v) / dist_v, -1.0, 1.0
        )
        flex_rad = np.arccos(cos_flex)
        flex_deg = flex_rad * cls._RAD_TO_DEG

        v1x = cw * vx_v - sw * vz_v
        v1y = vy_v
        v1z = sw * vx_v + cw * vz_v
        v2x = m_v[:, 0, 0] * v1x + m_v[:, 1, 0] * v1y + m_v[:, 2, 0] * v1z
        v2z = m_v[:, 0, 2] * v1x + m_v[:, 1, 2] * v1y + m_v[:, 2, 2] * v1z
        vlx = cp * v2x + sp * v2z
        vlz = -sp * v2x + cp * v2z
        horiz_norm = np.hypot(vlx, vlz)

        flex_band = (
            (flex_deg >= cls._HAND_BENT_FLEX_MIN_DEG)
            & (flex_deg <= cls._HAND_BENT_FLEX_MAX_DEG)
            & (horiz_norm >= cls._HAND_MIN_HORIZ_PROJ_M)
        )
        flex_band_cnt = int(np.count_nonzero(flex_band))
        bent_mask = flex_band & (abs_r <= cls._HAND_DIST_TOL_M)
        bent_cnt = int(np.count_nonzero(bent_mask))

        min_bent_needed = (
            cls._HAND_MIN_BENT_SAMPLES
            if stride == 1
            else max(8, (cls._HAND_MIN_BENT_SAMPLES + stride - 1) // stride)
        )
        ext_rms = math.sqrt(sph_huber_sum / float(n_eval))
        all_med_dist = float(np.median(dist_v))
        bent_med_dist = 0.0
        bent_score = math.inf

        if bent_cnt > 0:
            m_obs = np.arctan2(vlx[bent_mask], -vlz[bent_mask])
            s_flex = np.sin(flex_rad[bent_mask])
            s2 = s_flex * s_flex
            ws.bentDists[:bent_cnt] = dist_v[bent_mask]
            ws.bentM[:bent_cnt] = m_obs
            ws.bentSin2[:bent_cnt] = s2
            if bent_cnt >= min_bent_needed:
                bent_med_dist = float(np.median(dist_v[bent_mask]))
                if min_valid_dist <= bent_med_dist <= max_valid_dist:
                    w_rob = 1.0 / (1.0 + (m_obs / align_scale) ** 2)
                    w = s2 * w_rob
                    bent_w = float(np.sum(w))
                    bent_align_sum = float(np.sum(w * (1.0 - np.cos(m_obs))))
                    bent_sph_cauchy_sum = float(np.sum(sph_cauchy_terms[bent_mask]))
                    l_sph_all = sph_cauchy_sum / float(n_eval)
                    l_sph_bent = bent_sph_cauchy_sum / float(bent_cnt)
                    l_align = (bent_align_sum / bent_w) if bent_w > 1e-6 else 1.0
                    inlier_frac = float(bent_cnt) / float(max(1, flex_band_cnt))
                    bent_score = (
                        0.5 * l_sph_all
                        + 0.5 * l_sph_bent
                        + 2.0 * l_align
                        + 0.3 * (1.0 - inlier_frac)
                    )

        outStats[0] = bent_score
        outStats[1] = float(bent_cnt)
        outStats[2] = bent_med_dist
        outStats[3] = ext_rms
        outStats[4] = float(sph_inliers)
        outStats[5] = all_med_dist

    @classmethod
    def _fit_bent_circular_cauchy_mean(
        cls,
        ws: ContinuousMountingCalibrator._ArmHandWorkspace,
        bentCnt: int,
        outTwo: np.ndarray,
    ) -> None:
        """4-iteration Cauchy-reweighted circular mean on bent-elbow angles (L2344-2386)."""
        if bentCnt <= 0:
            outTwo[0] = 0.0
            outTwo[1] = math.pi
            return
        # Kotlin circular Cauchy IRLS -> vectorized NumPy
        bm = ws.bentM[:bentCnt]
        bs2 = ws.bentSin2[:bentCnt]
        sin_m = np.sin(bm)
        cos_m = np.cos(bm)
        m_hat = math.atan2(float(np.dot(bs2, sin_m)), float(np.dot(bs2, cos_m)))
        for _ in range(4):
            r = np.abs(wrapRad(bm - m_hat))
            med_abs_r = float(np.median(r))
            scale = max(6.0 * cls._DEG_TO_RAD, 2.0 * 1.4826 * med_abs_r)
            inv_scale2 = 1.0 / (scale * scale)
            w = bs2 / (1.0 + r * r * inv_scale2)
            m_hat = math.atan2(float(np.dot(w, sin_m)), float(np.dot(w, cos_m)))
        med_abs_r = float(np.median(np.abs(wrapRad(bm - m_hat))))
        outTwo[0] = m_hat
        outTwo[1] = med_abs_r

    @classmethod
    def solveUpperArmFromHandXyz(
        cls,
        n: int,
        rawOff: int,
        tArr: np.ndarray,
        connMask: np.ndarray,
        qRawFilt: np.ndarray,
        phFilt: np.ndarray,
        qhFilt: np.ndarray,
        rStandCh: np.ndarray,
        rStandUa: np.ndarray,
        phiChest: float,
        hyRefOut: float,
        armIdx: int,
        sideSgn: float,
        hasHand: np.ndarray,
        handPos: np.ndarray,
        headShift: float,
        neckLength: float,
        shouldersWidth: float,
        shouldersDistance: float,
        upperArmLength: float,
        lowerArmLength: float,
    ) -> Optional[float]:
        """70-130 deg bent-elbow & sphere-contrast ``p_hand`` XYZ upper-arm solver (L2388-2775)."""
        if (
            n < cls._HAND_MIN_EXTENDED_SAMPLES
            or len(hasHand) < n
            or len(handPos) < n * 3
        ):
            return None

        req_bits = (1 << 2) | (1 << armIdx)
        max_neck_reach = max(
            1.45,
            0.5 * shouldersWidth
            + shouldersDistance
            + upperArmLength
            + lowerArmLength
            + 0.40,
        )

        cm = np.asarray(connMask[:n], dtype=np.int32)
        hh = np.asarray(hasHand[:n], dtype=np.bool_)
        hp_all = np.asarray(handPos[: n * 3], dtype=np.float32).reshape(n, 3).astype(np.float64)
        ph_all = np.asarray(phFilt[: n * 3], dtype=np.float64).reshape(n, 3)
        qh_all = np.asarray(qhFilt[: n * 4], dtype=np.float64).reshape(n, 4)
        t_a = np.asarray(tArr[:n], dtype=np.float64)

        # 1. Pre-screen finite / non-zero / within maxNeckReach vectorized, then exact teleport filter
        base_ok = ((cm & req_bits) == req_bits) & hh & np.all(np.isfinite(hp_all), axis=1)
        h_mag = np.sqrt(np.sum(hp_all * hp_all, axis=1))
        base_ok &= h_mag > 1e-4
        cand_idx = np.flatnonzero(base_ok)
        if cand_idx.size < cls._HAND_MIN_EXTENDED_SAMPLES:
            return None

        r_hmd_cand = quat_to_mat3_batch_xyzw(qh_all[cand_idx])
        p_neck_cand = (
            ph_all[cand_idx]
            + headShift * r_hmd_cand[:, :, 2]
            - neckLength * r_hmd_cand[:, :, 1]
        )
        d_neck = np.linalg.norm(hp_all[cand_idx] - p_neck_cand, axis=1)
        cand_idx = cand_idx[d_neck <= max_neck_reach]
        if cand_idx.size < cls._HAND_MIN_EXTENDED_SAMPLES:
            return None

        good_idx = np.empty(cand_idx.size, dtype=np.intp)
        good_cnt = 0
        has_last_good = False
        last_gx = 0.0
        last_gy = 0.0
        last_gz = 0.0
        last_gt = -math.inf

        for i_val in cand_idx.tolist():
            x = float(hp_all[i_val, 0])
            y = float(hp_all[i_val, 1])
            z = float(hp_all[i_val, 2])
            ti = float(t_a[i_val])
            if has_last_good and (ti - last_gt) < cls._HAND_TELEPORT_MAX_DT_S:
                dt = max(1e-3, ti - last_gt)
                dx = x - last_gx
                dy = y - last_gy
                dz = z - last_gz
                jump = math.sqrt(dx * dx + dy * dy + dz * dz)
                if jump > max(
                    cls._HAND_TELEPORT_MIN_JUMP_M, cls._HAND_TELEPORT_MAX_SPEED_MPS * dt
                ):
                    if (
                        good_cnt == 1
                        and i_val + 1 < n
                        and (int(cm[i_val + 1]) & req_bits) == req_bits
                        and bool(hh[i_val + 1])
                    ):
                        nx = float(hp_all[i_val + 1, 0])
                        ny = float(hp_all[i_val + 1, 1])
                        nz = float(hp_all[i_val + 1, 2])
                        if math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz):
                            dn = math.sqrt(
                                (nx - x) * (nx - x)
                                + (ny - y) * (ny - y)
                                + (nz - z) * (nz - z)
                            )
                            if dn <= cls._HAND_TELEPORT_MIN_JUMP_M:
                                good_idx[0] = i_val
                                last_gx = x
                                last_gy = y
                                last_gz = z
                                last_gt = ti
                    continue
            good_idx[good_cnt] = i_val
            good_cnt += 1
            last_gx = x
            last_gy = y
            last_gz = z
            last_gt = ti
            has_last_good = True

        m = good_cnt
        if m < cls._HAND_MIN_EXTENDED_SAMPLES:
            return None

        g_idx = good_idx[:m]
        tg = t_a[g_idx]
        hp_raw = hp_all[g_idx].copy()

        ws = cls._ArmHandWorkspace(m)
        tau4 = 1.0 / (2.0 * math.pi * cls.ORIENT_FILT_FC_HZ)
        IkMath.zpFiltFiltExact(
            hp_raw, m, 3, tg, tau4, 0.7071067811865476, cls.GAP_RESET_SEC, ws.hpFilt
        )

        # 2. Vectorized shoulder position p_sh(t) and M(t) = R_raw_ua(t) * R_stand_ua^T (L2494-2602)
        psi_ch = hyRefOut + phiChest
        cw_ch = math.cos(psi_ch)
        sw_ch = math.sin(psi_ch)
        cp_ch = math.cos(-phiChest)
        sp_ch = math.sin(-phiChest)
        rs_ch = np.asarray(rStandCh, dtype=np.float64).reshape(3, 3)
        ry_neg_ch = np.array(
            [[cp_ch, 0.0, sp_ch], [0.0, 1.0, 0.0], [-sp_ch, 0.0, cp_ch]],
            dtype=np.float64,
        )
        rm_ch = rs_ch.T @ ry_neg_ch
        rs_ua = np.asarray(rStandUa, dtype=np.float64).reshape(3, 3)

        r_hmd_g = quat_to_mat3_batch_xyzw(qh_all[g_idx])
        p_neck_g = (
            ph_all[g_idx]
            + headShift * r_hmd_g[:, :, 2]
            - neckLength * r_hmd_g[:, :, 1]
        )

        q_rf_3d = np.asarray(qRawFilt, dtype=np.float32).reshape(-1, cls.NUM_TRACKERS, 4)
        r_raw_ch = quat_to_mat3_batch_xyzw(q_rf_3d[rawOff + g_idx, 2, :])
        r_mid_ch = r_raw_ch @ rm_ch
        r_ch00 = cw_ch * r_mid_ch[:, 0, 0] + sw_ch * r_mid_ch[:, 2, 0]
        r_ch01 = cw_ch * r_mid_ch[:, 0, 1] + sw_ch * r_mid_ch[:, 2, 1]
        r_ch10 = r_mid_ch[:, 1, 0]
        r_ch11 = r_mid_ch[:, 1, 1]
        r_ch20 = -sw_ch * r_mid_ch[:, 0, 0] + cw_ch * r_mid_ch[:, 2, 0]
        r_ch21 = -sw_ch * r_mid_ch[:, 0, 1] + cw_ch * r_mid_ch[:, 2, 1]

        sh_loc_x = sideSgn * 0.5 * shouldersWidth
        sh_loc_y = -shouldersDistance
        ws.pSh[:, 0] = p_neck_g[:, 0] + r_ch00 * sh_loc_x + r_ch01 * sh_loc_y
        ws.pSh[:, 1] = p_neck_g[:, 1] + r_ch10 * sh_loc_x + r_ch11 * sh_loc_y
        ws.pSh[:, 2] = p_neck_g[:, 2] + r_ch20 * sh_loc_x + r_ch21 * sh_loc_y

        r_raw_ua = quat_to_mat3_batch_xyzw(q_rf_3d[rawOff + g_idx, armIdx, :])
        ws.mRel[:] = r_raw_ua @ rs_ua.T
        tilts = np.arccos(np.clip(ws.mRel[:, 1, 1], -1.0, 1.0)) * cls._RAD_TO_DEG

        hp_mean = np.mean(ws.hpFilt, axis=0)
        rel_hp = ws.hpFilt - ws.pSh
        rel_mean = np.mean(rel_hp, axis=0)
        hp_std = math.sqrt(float(np.mean(np.sum((ws.hpFilt - hp_mean) ** 2, axis=1))))
        hp_rel_std = math.sqrt(float(np.mean(np.sum((rel_hp - rel_mean) ** 2, axis=1))))
        tilts_sorted = np.sort(tilts)
        arm_tilt_p92 = float(IkMath.percentileSorted(tilts_sorted, m, 92.0))

        # 3. 4-deg grid scan over [-180, 180) for both d_nom = L_la and L_la + 0.11 (L2604-2669)
        d_nom_cands = (lowerArmLength, lowerArmLength + cls._HAND_CTRL_EXTRA_M)
        scan_stride = max(1, m // 1800)
        stats = np.zeros(6, dtype=np.float64)
        fit_two = np.zeros(2, dtype=np.float64)
        min_valid_dist = lowerArmLength - 0.06
        max_valid_dist = lowerArmLength + 0.18

        best_bent_score = math.inf
        best_bent_phi = 0.0
        best_bent_d_nom = lowerArmLength
        best_bent_worst_score = 0.0

        best_ext_rms = math.inf
        best_ext_phi = 0.0
        best_ext_d_nom = lowerArmLength
        worst_ext_rms_for_best = 0.0
        p50_ext_rms_for_best = 0.0
        ext_rms_scan = np.zeros(90, dtype=np.float64)

        for d_nom in d_nom_cands:
            d_best_bent = math.inf
            d_best_bent_phi = 0.0
            d_worst_bent = 0.0
            d_best_ext = math.inf
            d_best_ext_phi = 0.0
            d_worst_ext = 0.0

            for step in range(90):
                phi_cand = float(wrapRad((-180.0 + 4.0 * step) * cls._DEG_TO_RAD))
                cls._eval_arm_hand_metrics(
                    ws, m, scan_stride, hyRefOut, phi_cand, upperArmLength, lowerArmLength, d_nom, stats
                )
                b_score = float(stats[0])
                e_rms = float(stats[3])
                ext_rms_scan[step] = e_rms
                if math.isfinite(b_score):
                    if b_score < d_best_bent:
                        d_best_bent = b_score
                        d_best_bent_phi = phi_cand
                    if b_score > d_worst_bent:
                        d_worst_bent = b_score
                if e_rms < d_best_ext:
                    d_best_ext = e_rms
                    d_best_ext_phi = phi_cand
                if e_rms > d_worst_ext:
                    d_worst_ext = e_rms

            if d_best_bent < best_bent_score:
                best_bent_score = d_best_bent
                best_bent_phi = d_best_bent_phi
                best_bent_d_nom = d_nom
                best_bent_worst_score = d_worst_bent
            if d_best_ext < best_ext_rms:
                cls._eval_arm_hand_metrics(
                    ws, m, 1, hyRefOut, d_best_ext_phi, upperArmLength, lowerArmLength, d_nom, stats
                )
                if min_valid_dist <= float(stats[5]) <= max_valid_dist:
                    best_ext_rms = d_best_ext
                    best_ext_phi = d_best_ext_phi
                    best_ext_d_nom = d_nom
                    worst_ext_rms_for_best = d_worst_ext
                    ext_rms_scan.sort()
                    p50_ext_rms_for_best = float(
                        IkMath.percentileSorted(ext_rms_scan, 90, 50.0)
                    )

        # 4. Strict bent-elbow p_hand XYZ gated fit around phi0 (L2671-2732)
        if math.isfinite(best_bent_score):
            phi_cur = best_bent_phi
            for it in range(5):
                cls._eval_arm_hand_metrics(
                    ws, m, 1, hyRefOut, phi_cur, upperArmLength, lowerArmLength, best_bent_d_nom, stats
                )
                bent_cnt = int(stats[1])
                if bent_cnt < cls._HAND_MIN_BENT_SAMPLES or not math.isfinite(float(stats[0])):
                    phi_cur = math.nan
                    break
                cls._fit_bent_circular_cauchy_mean(ws, bent_cnt, fit_two)
                m_hat = float(fit_two[0])
                cand_plus = float(wrapRad(phi_cur + m_hat))
                cand_minus = float(wrapRad(phi_cur - m_hat))

                best_phi_next = phi_cur
                best_obj_next = float(stats[0])
                for cand in (cand_plus, cand_minus):
                    cls._eval_arm_hand_metrics(
                        ws, m, 1, hyRefOut, cand, upperArmLength, lowerArmLength, best_bent_d_nom, stats
                    )
                    if float(stats[0]) < best_obj_next:
                        best_obj_next = float(stats[0])
                        best_phi_next = cand

                center = best_phi_next
                step_degs = (
                    (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)
                    if it <= 1
                    else (-0.25, -0.05, 0.05, 0.25)
                )
                for d_deg in step_degs:
                    cand = float(wrapRad(center + d_deg * cls._DEG_TO_RAD))
                    cls._eval_arm_hand_metrics(
                        ws, m, 1, hyRefOut, cand, upperArmLength, lowerArmLength, best_bent_d_nom, stats
                    )
                    if float(stats[0]) < best_obj_next:
                        best_obj_next = float(stats[0])
                        best_phi_next = cand

                delta = abs(float(wrapRad(best_phi_next - phi_cur)))
                phi_cur = best_phi_next
                if delta < 0.05 * cls._DEG_TO_RAD:
                    break

            if math.isfinite(phi_cur):
                cls._eval_arm_hand_metrics(
                    ws, m, 1, hyRefOut, phi_cur, upperArmLength, lowerArmLength, best_bent_d_nom, stats
                )
                bent_cnt = int(stats[1])
                med_dist = float(stats[2])
                if (
                    bent_cnt >= cls._HAND_MIN_BENT_SAMPLES
                    and min_valid_dist <= med_dist <= max_valid_dist
                    and math.isfinite(float(stats[0]))
                ):
                    cls._fit_bent_circular_cauchy_mean(ws, bent_cnt, fit_two)
                    m_hat_final = float(fit_two[0])
                    med_abs_r = float(fit_two[1])
                    contrast_ok = (
                        (best_bent_worst_score - float(stats[0]) >= 0.004)
                        or (arm_tilt_p92 >= 8.0)
                    )
                    if (
                        abs(m_hat_final) <= 22.0 * cls._DEG_TO_RAD
                        and med_abs_r <= 25.0 * cls._DEG_TO_RAD
                        and contrast_ok
                    ):
                        return phi_cur

        # 5. Fallback for < 50 bent samples ONLY when strong extended/sphere contrast exists (L2734-2772)
        if (
            m >= cls._HAND_MIN_EXTENDED_SAMPLES
            and arm_tilt_p92 >= cls._HAND_EXT_TILT_P92_MIN_DEG
            and hp_std >= cls._HAND_EXT_HP_STD_MIN_M
            and hp_rel_std >= cls._HAND_EXT_HP_STD_MIN_M
            and math.isfinite(best_ext_rms)
            and (worst_ext_rms_for_best - best_ext_rms) >= cls._HAND_EXT_SPHERE_CONTRAST_MIN_M
            and (p50_ext_rms_for_best - best_ext_rms) >= 0.012
        ):
            phi_ext = best_ext_phi
            cur_best_rms = best_ext_rms
            for half_span_deg in (4.0, 0.6):
                step_deg = 0.5 if half_span_deg > 1.0 else 0.1
                n_steps = _round_to_int((2.0 * half_span_deg) / step_deg)
                base = phi_ext
                for s in range(n_steps + 1):
                    cand = float(wrapRad(base + (-half_span_deg + s * step_deg) * cls._DEG_TO_RAD))
                    cls._eval_arm_hand_metrics(
                        ws, m, 1, hyRefOut, cand, upperArmLength, lowerArmLength, best_ext_d_nom, stats
                    )
                    if (
                        float(stats[3]) < cur_best_rms
                        and min_valid_dist <= float(stats[5]) <= max_valid_dist
                    ):
                        cur_best_rms = float(stats[3])
                        phi_ext = cand
            cls._eval_arm_hand_metrics(
                ws, m, 1, hyRefOut, phi_ext, upperArmLength, lowerArmLength, best_ext_d_nom, stats
            )
            final_rms = float(stats[3])
            final_inliers = int(stats[4])
            final_med_dist = float(stats[5])
            contrast = worst_ext_rms_for_best - final_rms
            if (
                final_inliers >= cls._HAND_MIN_EXTENDED_SAMPLES
                and final_inliers * 2 >= m
                and min_valid_dist <= final_med_dist <= max_valid_dist
                and final_rms <= 0.065
                and contrast >= cls._HAND_EXT_SPHERE_CONTRAST_MIN_M
                and (p50_ext_rms_for_best - final_rms) >= 0.012
            ):
                return phi_ext

        return None

    @classmethod
    def _build_strap_warm_start_from_outcome(
        cls,
        n: int,
        rawOff: int,
        tArr: np.ndarray,
        connMask: np.ndarray,
        connCopy: np.ndarray,
        confident: np.ndarray,
        qRawFilt: np.ndarray,
        aRaw: np.ndarray,
        rStandCopy: np.ndarray,
        hyRefOut: float,
        phi: np.ndarray,
        upperChestLen: float,
        chestLen: float,
        waistLen: float,
        hipLen: float,
        upperLegLen: float,
        lowerLegLen: float,
        upperArmLength: float,
        hipsWidth: float,
        shouldersWidth: float,
    ) -> Optional[dict[str, np.ndarray]]:
        """Delegate OTPE strap-offset warm start (L2777-2935)."""
        cm = np.asarray(connMask[:n], dtype=np.int32)
        a_sl = np.asarray(aRaw[rawOff * 27 : (rawOff + n) * 27], dtype=np.float32).reshape(
            n, cls.NUM_TRACKERS, 3
        )
        slot_max_abs_acc = np.zeros(cls.NUM_TRACKERS, dtype=np.float32)
        max_abs_acc = 0.0
        for k in range(cls.NUM_TRACKERS):
            if not bool(confident[k]):
                continue
            m_k = (cm & (1 << k)) != 0
            if not np.any(m_k):
                continue
            ak = np.abs(a_sl[m_k, k, :])
            fin = np.isfinite(ak)
            if np.any(fin):
                mv = float(np.max(ak[fin]))
                slot_max_abs_acc[k] = np.float32(mv)
                if mv > max_abs_acc:
                    max_abs_acc = mv
        if max_abs_acc < 0.05:
            return None

        conf_mask = 0
        for k in range(cls.NUM_TRACKERS):
            if bool(confident[k]) and float(slot_max_abs_acc[k]) >= 0.05:
                conf_mask |= 1 << k
        warm_fresh_mask = (cm & conf_mask).astype(np.int32)

        r_stand = np.asarray(rStandCopy, dtype=np.float64).reshape(cls.NUM_TRACKERS, 3, 3)
        rm_per_k = np.empty((cls.NUM_TRACKERS, 3, 3), dtype=np.float64)
        cos_w = np.empty(cls.NUM_TRACKERS, dtype=np.float64)
        sin_w = np.empty(cls.NUM_TRACKERS, dtype=np.float64)
        for k in range(cls.NUM_TRACKERS):
            cp = math.cos(-float(phi[k]))
            sp = math.sin(-float(phi[k]))
            ry_neg = np.array(
                [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64
            )
            rm_per_k[k] = r_stand[k].T @ ry_neg
            cos_w[k] = math.cos(hyRefOut + float(phi[k]))
            sin_w[k] = math.sin(hyRefOut + float(phi[k]))

        q_sl = np.asarray(
            qRawFilt[rawOff * 36 : (rawOff + n) * 36], dtype=np.float32
        ).reshape(n, cls.NUM_TRACKERS, 4)

        def extract_tracker(
            k: int, out_r9: np.ndarray, out_a3: np.ndarray, out_fresh: np.ndarray
        ) -> None:
            # Kotlin extractTracker closure (L2851-2920) -> vectorized NumPy
            bit = 1 << k
            qk = q_sl[:, k, :].astype(np.float64)
            ak = a_sl[:, k, :].astype(np.float64)
            ok = (
                ((warm_fresh_mask & bit) != 0)
                & np.all(np.isfinite(qk), axis=1)
                & np.all(np.isfinite(ak), axis=1)
            )
            out_fresh[:n] = ok
            out_a_2d = out_a3[: n * 3].reshape(n, 3)
            out_r_3d = out_r9[: n * 9].reshape(n, 3, 3)
            out_a_2d[:] = 0.0
            out_r_3d[:] = 0.0
            out_r_3d[:, 0, 0] = 1.0
            out_r_3d[:, 1, 1] = 1.0
            out_r_3d[:, 2, 2] = 1.0
            if not np.any(ok):
                return
            cw = float(cos_w[k])
            sw = float(sin_w[k])
            ry_w = np.array(
                [[cw, 0.0, sw], [0.0, 1.0, 0.0], [-sw, 0.0, cw]], dtype=np.float64
            )
            r_raw = quat_to_mat3_batch_xyzw(qk[ok])
            r_mid = r_raw @ rm_per_k[k]
            out_r_3d[ok] = np.einsum("ij,njk->nik", ry_w, r_mid)
            ak_ok = ak[ok]
            out_a_2d[ok, 0] = cw * ak_ok[:, 0] + sw * ak_ok[:, 2]
            out_a_2d[ok, 1] = ak_ok[:, 1]
            out_a_2d[ok, 2] = -sw * ak_ok[:, 0] + cw * ak_ok[:, 2]

        return OnlineTrackerPositionEstimator.solveBatchZpSvf4WarmStartStreaming(
            n=n,
            tSec=tArr,
            freshMask=warm_fresh_mask,
            extractTracker=extract_tracker,
            hasWaist=bool(connCopy[1]),
            hasLeftArm=bool(connCopy[7]),
            hasRightArm=bool(connCopy[8]),
            upperChestLen=upperChestLen,
            chestLen=chestLen,
            waistLen=waistLen,
            hipLen=hipLen,
            upperLegLen=upperLegLen,
            lowerLegLen=lowerLegLen,
            upperArmLen=upperArmLength,
            hipsWidth=hipsWidth,
            shouldersWidth=shouldersWidth,
            uPriors=None,
        )

    @classmethod
    def _compute_world_accel_only(
        cls,
        n: int,
        rawOff: int,
        k: int,
        aRaw: np.ndarray,
        hyStand: float,
        phiK: float,
        outAW: np.ndarray,
    ) -> None:
        # Kotlin per-sample world accel rotation (L2937-2959) -> vectorized NumPy
        psi_w = hyStand + phiK
        cw = math.cos(psi_w)
        sw = math.sin(psi_w)
        a_k = (
            np.asarray(aRaw[rawOff * 27 : (rawOff + n) * 27], dtype=np.float32)
            .reshape(n, cls.NUM_TRACKERS, 3)[:, k, :]
            .astype(np.float64)
        )
        out_2d = outAW[: n * 3].reshape(n, 3)
        out_2d[:, 0] = cw * a_k[:, 0] + sw * a_k[:, 2]
        out_2d[:, 1] = a_k[:, 1]
        out_2d[:, 2] = -sw * a_k[:, 0] + cw * a_k[:, 2]

    @classmethod
    def _compute_aligned_col1(
        cls,
        n: int,
        rawOff: int,
        k: int,
        qRawFloat: np.ndarray,
        rStandK: np.ndarray,
        hyStand: float,
        phiK: float,
        outVyY: Optional[np.ndarray],
        outVyXZ: Optional[np.ndarray],
    ) -> None:
        # Kotlin per-sample aligned col-1 projection (L2961-2992) -> vectorized NumPy
        psi_w = hyStand + phiK
        cw = math.cos(psi_w)
        sw = math.sin(psi_w)
        rs = np.asarray(rStandK, dtype=np.float64).reshape(3, 3)
        s1 = rs[1, :]
        q_k = np.asarray(
            qRawFloat[rawOff * 36 : (rawOff + n) * 36], dtype=np.float32
        ).reshape(n, cls.NUM_TRACKERS, 4)[:, k, :]
        mats = quat_to_mat3_batch_xyzw(q_k)
        m_vec = np.einsum("nij,j->ni", mats, s1)
        if outVyY is not None:
            outVyY[:n] = m_vec[:, 1].astype(np.float32)
        if outVyXZ is not None:
            xz = outVyXZ[: n * 2].reshape(n, 2)
            xz[:, 0] = (cw * m_vec[:, 0] + sw * m_vec[:, 2]).astype(np.float32)
            xz[:, 1] = (-sw * m_vec[:, 0] + cw * m_vec[:, 2]).astype(np.float32)

    @classmethod
    def _run_mermaid_walk_polish(
        cls,
        n: int,
        rawOff: int,
        tArr: np.ndarray,
        connMask: np.ndarray,
        qRawFloat: np.ndarray,
        aRaw: np.ndarray,
        hmdPosFilt: np.ndarray,
        hyArr: np.ndarray,
        hmdVx: np.ndarray,
        hmdVz: np.ndarray,
        hmdSpd: np.ndarray,
        rStand: np.ndarray,
        hyStand: float,
        yStand: float,
        expectedBodyHeightM: float,
        phiBase: np.ndarray,
        confident: np.ndarray,
        thTilt: np.ndarray,
        uNomPriors: Optional[Sequence[np.ndarray]],
        usingLearnedU: bool = False,
    ) -> ContinuousMountingCalibrator._WalkPolishResult:
        """Zero-phase ``zpSVF4`` Mermaid-Legs Walk Polish + WalkSwing corroboration (L2994-3411)."""
        delta_out = np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        t_a = np.asarray(tArr[:n], dtype=np.float64)
        cm = np.asarray(connMask[:n], dtype=np.int32)
        dts = np.maximum(1e-3, np.diff(t_a)) if n >= 2 else np.array([0.02], dtype=np.float64)
        dt_med = _coerce_in(float(IkMath.medianInPlace(dts.copy(), dts.size)), 0.004, 0.20)
        fs = 1.0 / dt_med
        scale_fs = fs / 25.0
        min_fwd_req = max(
            cls.MERMAID_MIN_FWD_SAMPLES, int(round(cls.MERMAID_MIN_FWD_SEC * fs))
        )

        a_ch_tmp = np.empty(n * 3, dtype=np.float64)
        phi_ch = float(phiBase[2]) if bool(confident[2]) else 0.0
        cls._compute_world_accel_only(n, rawOff, 2, aRaw, hyStand, phi_ch, a_ch_tmp)
        IkMath.zpSvf4AndAccelOptional(
            a_ch_tmp, n, 3, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, a_ch_tmp, None
        )
        a_ch_f = a_ch_tmp.astype(np.float32)

        r_hip_y_arr = np.empty(n, dtype=np.float32)
        r_ch_y_arr = np.empty(n, dtype=np.float32)
        r_lth_y_arr = np.empty(n, dtype=np.float32) if bool(confident[3]) else None
        r_rth_y_arr = np.empty(n, dtype=np.float32) if bool(confident[4]) else None
        r_leg_vy_xz = [np.zeros(n * 2, dtype=np.float32) for _ in range(4)]

        cls._compute_aligned_col1(
            n, rawOff, 0, qRawFloat, rStand[0], hyStand, float(phiBase[0]) if bool(confident[0]) else 0.0, r_hip_y_arr, None
        )
        cls._compute_aligned_col1(
            n, rawOff, 2, qRawFloat, rStand[2], hyStand, float(phiBase[2]) if bool(confident[2]) else 0.0, r_ch_y_arr, None
        )
        cls._compute_aligned_col1(
            n, rawOff, 3, qRawFloat, rStand[3], hyStand, float(phiBase[3]) if bool(confident[3]) else 0.0, r_lth_y_arr, r_leg_vy_xz[0]
        )
        cls._compute_aligned_col1(
            n, rawOff, 4, qRawFloat, rStand[4], hyStand, float(phiBase[4]) if bool(confident[4]) else 0.0, r_rth_y_arr, r_leg_vy_xz[1]
        )
        if bool(confident[5]):
            cls._compute_aligned_col1(
                n, rawOff, 5, qRawFloat, rStand[5], hyStand, float(phiBase[5]), None, r_leg_vy_xz[2]
            )
        if bool(confident[6]):
            cls._compute_aligned_col1(
                n, rawOff, 6, qRawFloat, rStand[6], hyStand, float(phiBase[6]), None, r_leg_vy_xz[3]
            )

        # Vectorized upright & forward-walk gating (L3049-3086)
        t0 = float(t_a[0])
        t_end = float(t_a[n - 1])
        a_ch_2d = a_ch_f.reshape(n, 3).astype(np.float64)
        ac_mag = np.sqrt(np.sum(a_ch_2d * a_ch_2d, axis=1))
        ac_y = a_ch_2d[:, 1]
        r_lth_y = r_lth_y_arr.astype(np.float64) if r_lth_y_arr is not None else np.ones(n, dtype=np.float64)
        r_rth_y = r_rth_y_arr.astype(np.float64) if r_rth_y_arr is not None else np.ones(n, dtype=np.float64)
        dt_prev_ok = np.ones(n, dtype=np.bool_)
        dt_next_ok = np.ones(n, dtype=np.bool_)
        if n > 1:
            dt_diff = np.diff(t_a) <= cls.GAP_RESET_SEC
            dt_prev_ok[1:] = dt_diff
            dt_next_ok[:-1] = dt_diff
        ph_y = np.asarray(hmdPosFilt[: n * 3], dtype=np.float64)[1::3]
        up_full = (
            dt_prev_ok
            & dt_next_ok
            & ((t_a - t0) >= cls.SVF_WARMUP_SEC)
            & ((t_end - t_a) >= cls.SVF_WARMUP_SEC)
            & (ph_y >= yStand - 0.22 * expectedBodyHeightM)
            & (r_ch_y_arr.astype(np.float64) >= 0.78)
            & (r_hip_y_arr.astype(np.float64) >= 0.78)
            & (np.minimum(r_lth_y, r_rth_y) >= 0.65)
            & (ac_mag <= 3.2)
            & (np.abs(ac_y) <= 2.8)
        )

        psi_vel = np.arctan2(-hmdVx[:n], -hmdVz[:n])
        fwd_full = up_full & (hmdSpd[:n] > 0.25) & (np.cos(psi_vel - hyArr[:n]) > 0.5)
        total_fwd = int(np.count_nonzero(fwd_full))
        if total_fwd < min_fwd_req:
            return cls._WalkPolishResult(total_fwd, False, delta_out)

        warmup_start = int(np.searchsorted(t_a - t0, cls.SVF_WARMUP_SEC, side="left"))
        deep_sq_idx = np.flatnonzero((thTilt[warmup_start:n] >= 25.0) & (~up_full[warmup_start:n]))
        last_deep_squat_end = (
            (warmup_start + int(deep_sq_idx[-1]) + 1) if deep_sq_idx.size > 0 else warmup_start
        )
        walk_start_after_squat = min(n, last_deep_squat_end + int(1.5 * fs))
        fwd_after_squat = int(np.count_nonzero(fwd_full[walk_start_after_squat:n]))
        iw0 = walk_start_after_squat if fwd_after_squat >= min_fwd_req else warmup_start
        nw = n - iw0
        if nw < max(50, int(1.5 * fs)):
            return cls._WalkPolishResult(total_fwd, False, delta_out)

        ac_xz2 = a_ch_2d[iw0:n, 0] ** 2 + a_ch_2d[iw0:n, 2] ** 2
        up_w = up_full[iw0:n]
        n_up_w = int(np.count_nonzero(up_w))
        up_frac = float(n_up_w) / float(nw)
        ac_raw = float(np.sum(np.sqrt(ac_xz2[up_w]))) / float(n_up_w) if n_up_w > 0 else 0.0
        mb_w = up_w.copy()
        ac_tr = ac_raw
        if ac_raw > 0.95:
            win = max(3, int(1.0 * fs + 0.5))
            half = win >> 1
            pref = np.empty(nw + 1, dtype=np.float64)
            pref[0] = 0.0
            np.cumsum(ac_xz2, out=pref[1:])
            j_idx = np.arange(nw, dtype=np.intp)
            lo = np.maximum(0, j_idx - half)
            hi = np.minimum(nw, j_idx + (win - half))
            s2 = pref[hi] - pref[lo]
            ac_1s = np.sqrt(np.maximum(0.0, s2 / float(win)))
            cand = up_w & (ac_1s <= 1.35)
            mb_cnt = int(np.count_nonzero(cand))
            if mb_cnt >= int(6.0 * fs):
                mb_w = cand
                ac_tr = float(np.sum(np.sqrt(ac_xz2[cand]))) / float(mb_cnt)

        n_mb = int(np.count_nonzero(mb_w))
        d_e = np.zeros(4, dtype=np.float64)
        inf_e = np.zeros(4, dtype=np.float64)
        r_vals = np.zeros(4, dtype=np.float64)
        r_has = np.zeros(4, dtype=np.bool_)

        if n_mb >= max(25, int(fs)):
            r_al_tmp = np.empty(n * 9, dtype=np.float64)
            a_w_tmp = np.empty(n * 3, dtype=np.float64)
            af_hip = a_ch_f  # reuse CHEST accel buffer
            kf_hip = np.empty(n * 9, dtype=np.float32)
            af_th = np.empty(n * 3, dtype=np.float32)
            kf_th = np.empty(n * 9, dtype=np.float32)
            need_shin = (bool(confident[3]) and bool(confident[5])) or (
                bool(confident[4]) and bool(confident[6])
            )
            af_sh = np.empty(n * 3, dtype=np.float32) if need_shin else np.empty(0, dtype=np.float32)
            kf_sh = np.empty(n * 9, dtype=np.float32) if need_shin else np.empty(0, dtype=np.float32)

            def filter_one_tracker(k: int, out_af: np.ndarray, out_kf: np.ndarray) -> None:
                phi_use = float(phiBase[k]) if bool(confident[k]) else 0.0
                cls._compute_aligned_rot_and_world_accel(
                    n, rawOff, k, qRawFloat, aRaw, rStand[k], hyStand, phi_use, r_al_tmp, a_w_tmp
                )
                IkMath.zpSvf4AndAccelOptional(
                    a_w_tmp, n, 3, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, a_w_tmp, None
                )
                out_af[: n * 3] = a_w_tmp.astype(np.float32)
                IkMath.zpSvf4AndAccelOptional(
                    r_al_tmp, n, 9, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, None, r_al_tmp
                )
                out_kf[: n * 9] = r_al_tmp.astype(np.float32)

            u6 = np.zeros(6, dtype=np.float64)
            hub_out = np.zeros(2, dtype=np.float64)

            def solve_one_leg_edge(
                le: int,
                af_p: np.ndarray,
                kf_p: np.ndarray,
                af_c: np.ndarray,
                kf_c: np.ndarray,
            ) -> None:
                # Kotlin solveOneLegEdge (L3183-3236) -> vectorized NumPy
                edge_idx, p_k, c_k = cls._LEG_EDGES[le]
                if uNomPriors is not None and edge_idx < len(uNomPriors):
                    u6[:] = uNomPriors[edge_idx][:6]
                else:
                    cls.defaultLegPrior(edge_idx, u6)
                up = u6[0:3]
                uc = u6[3:6]
                req_bits = (1 << p_k) | (1 << c_k)
                sel_j = np.flatnonzero(mb_w & ((cm[iw0:n] & req_bits) == req_bits))
                m_cnt = int(sel_j.size)
                if m_cnt < 10:
                    return
                idx_f = iw0 + sel_j
                ap = af_p.reshape(n, 3)[idx_f].astype(np.float64) + np.einsum(
                    "nij,j->ni", kf_p.reshape(n, 3, 3)[idx_f].astype(np.float64), up
                )
                ac = af_c.reshape(n, 3)[idx_f].astype(np.float64) + np.einsum(
                    "nij,j->ni", kf_c.reshape(n, 3, 3)[idx_f].astype(np.float64), uc
                )
                IkMath.huber2dYawAlign(
                    ap[:, 0],
                    ap[:, 2],
                    ac[:, 0],
                    ac[:, 2],
                    m_cnt,
                    deltaHub=0.5,
                    nIter=6,
                    magThresh=0.25,
                    outInfo2=hub_out,
                )
                th = float(hub_out[0])
                inf_raw = float(hub_out[1])
                d_e[le] = th
                inf_e[le] = inf_raw / scale_fs
                ct = math.cos(th)
                st = math.sin(th)
                rx = ct * ac[:, 0] + st * ac[:, 2]
                ry = ac[:, 1]
                rz = -st * ac[:, 0] + ct * ac[:, 2]
                num = float(np.sum(ap[:, 0] * rx + ap[:, 1] * ry + ap[:, 2] * rz))
                np2 = float(np.sum(ap * ap))
                nc2 = float(np.sum(rx * rx + ry * ry + rz * rz))
                r_vals[le] = num / (math.sqrt(np2) * math.sqrt(nc2) + 1e-12)
                r_has[le] = True

            a_sl = np.asarray(aRaw[rawOff * 27 : (rawOff + n) * 27], dtype=np.float32).reshape(
                n, cls.NUM_TRACKERS, 3
            )
            slot_has_acc = np.any(np.abs(a_sl) >= np.float32(0.05), axis=(0, 2))

            if bool(confident[0]) and (bool(confident[3]) or bool(confident[4])):
                if bool(slot_has_acc[0]):
                    filter_one_tracker(0, af_hip, kf_hip)
                if bool(confident[3]) and bool(slot_has_acc[3]):
                    filter_one_tracker(3, af_th, kf_th)
                    if bool(slot_has_acc[0]):
                        solve_one_leg_edge(0, af_hip, kf_hip, af_th, kf_th)
                    if bool(confident[5]) and bool(slot_has_acc[5]):
                        filter_one_tracker(5, af_sh, kf_sh)
                        solve_one_leg_edge(2, af_th, kf_th, af_sh, kf_sh)
                if bool(confident[4]) and bool(slot_has_acc[4]):
                    filter_one_tracker(4, af_th, kf_th)
                    if bool(slot_has_acc[0]):
                        solve_one_leg_edge(1, af_hip, kf_hip, af_th, kf_th)
                    if bool(confident[6]) and bool(slot_has_acc[6]):
                        filter_one_tracker(6, af_sh, kf_sh)
                        solve_one_leg_edge(3, af_th, kf_th, af_sh, kf_sh)

        r_cnt = int(np.count_nonzero(r_has))
        mean_leg_r = float(np.sum(r_vals[r_has])) / float(r_cnt) if r_cnt > 0 else 0.0
        svf_band_ok_strict = (0.20 <= ac_tr <= 1.25) and (mean_leg_r >= 0.85) and (up_frac >= 0.45)
        svf_band_ok_fallback = (
            (not usingLearnedU)
            and (0.20 <= ac_tr <= 1.25)
            and (mean_leg_r >= 0.75)
            and (up_frac >= 0.45)
        )

        svf_obs_deg = np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        svf_info = np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        svf_mask = np.zeros(cls.NUM_TRACKERS, dtype=np.bool_)
        if bool(confident[3]) and float(inf_e[0]) >= cls.MIN_EDGE_INFO_25HZ:
            svf_obs_deg[3] = float(wrapDeg(float(d_e[0]) * cls._RAD_TO_DEG))
            svf_info[3] = float(inf_e[0])
            svf_mask[3] = True
        if bool(confident[4]) and float(inf_e[1]) >= cls.MIN_EDGE_INFO_25HZ:
            svf_obs_deg[4] = float(wrapDeg(float(d_e[1]) * cls._RAD_TO_DEG))
            svf_info[4] = float(inf_e[1])
            svf_mask[4] = True
        if bool(confident[5]) and bool(svf_mask[3]) and float(inf_e[2]) >= cls.MIN_EDGE_INFO_25HZ:
            svf_obs_deg[5] = float(wrapDeg((float(d_e[0]) + float(d_e[2])) * cls._RAD_TO_DEG))
            svf_info[5] = float(inf_e[2])
            svf_mask[5] = True
        if bool(confident[6]) and bool(svf_mask[4]) and float(inf_e[3]) >= cls.MIN_EDGE_INFO_25HZ:
            svf_obs_deg[6] = float(wrapDeg((float(d_e[1]) + float(d_e[3])) * cls._RAD_TO_DEG))
            svf_info[6] = float(inf_e[3])
            svf_mask[6] = True

        fwd_idx = iw0 + np.flatnonzero(fwd_full[iw0:n])
        n_fwd_w = int(fwd_idx.size)

        wsw_obs_deg = np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        wsw_valid = np.zeros(cls.NUM_TRACKERS, dtype=np.bool_)
        if n_fwd_w >= min_fwd_req:
            psi_v = np.arctan2(-hmdVx[fwd_idx], -hmdVz[fwd_idx])
            cv = np.cos(-psi_v)
            sv = np.sin(-psi_v)
            for leg_pos, k in enumerate(cls.LEG_INDICES):
                if not bool(confident[k]):
                    continue
                vy_xz = r_leg_vy_xz[leg_pos].reshape(n, 2)[fwd_idx].astype(np.float64)
                x_w = cv * vy_xz[:, 0] + sv * vy_xz[:, 1]
                z_w = -sv * vy_xz[:, 0] + cv * vy_xz[:, 1]
                dx = x_w - float(np.mean(x_w))
                dz = z_w - float(np.mean(z_w))
                sxx = float(np.dot(dx, dx))
                sxz = float(np.dot(dx, dz))
                szz = float(np.dot(dz, dz))
                svd = IkMath.svd2x2Scatter(sxx, sxz, szz)
                u1x = float(svd[0])
                u1z = float(svd[1])
                if u1z < 0.0:
                    u1x = -u1x
                    u1z = -u1z
                wsw_obs_deg[k] = -math.atan2(u1x, u1z) * cls._RAD_TO_DEG
                wsw_valid[k] = float(svd[2]) >= 2.2

        applied_any = False
        if up_frac >= 0.45 and (svf_band_ok_strict or svf_band_ok_fallback) and n_fwd_w >= min_fwd_req:
            for k in cls.LEG_INDICES:
                if not bool(confident[k]):
                    continue
                ka = float(svf_obs_deg[k])
                kw = float(wsw_obs_deg[k])
                kin_ok = bool(wsw_valid[k])
                r_ok_for_k = svf_band_ok_strict or (svf_band_ok_fallback and kin_ok)
                acc_ok = bool(svf_mask[k]) and r_ok_for_k and (float(svf_info[k]) >= cls.MIN_EDGE_INFO_25HZ)
                is_thigh = k == 3 or k == 4
                db = 5.5 if is_thigh else 12.0
                ramp_w = 6.0 if is_thigh else 4.0

                if acc_ok and kin_ok:
                    if (ka * kw > 0.0) and abs(float(wrapDeg(ka - kw))) <= 14.0:
                        v = 0.55 * ka + 0.45 * kw
                        mag = abs(v)
                        if mag > db:
                            s = min(1.0, (mag - db) / ramp_w)
                            delta_out[k] = _sign(v) * (mag - 0.5 * db * (1.0 - 0.7 * s)) * s
                            applied_any = True
                elif acc_ok and not kin_ok:
                    gate = max(db + 3.0, 10.0)
                    mag = abs(ka)
                    if mag > gate:
                        s = min(1.0, (mag - gate) / 6.0)
                        delta_out[k] = _sign(ka) * (mag - 3.5 * (1.0 - 0.5 * s)) * s
                        applied_any = True

        return cls._WalkPolishResult(n_fwd_w, applied_any, delta_out)

    @classmethod
    def _run_non_squat_walk_fallback(
        cls,
        n: int,
        rawOff: int,
        tArr: np.ndarray,
        connMask: np.ndarray,
        connCopy: np.ndarray,
        qRawFloat: np.ndarray,
        aRaw: np.ndarray,
        hmdPosFilt: np.ndarray,
        hmdPosRawFloat: np.ndarray,
        hmdRotRawFloat: np.ndarray,
        hyArr: np.ndarray,
        hmdVx: np.ndarray,
        hmdVz: np.ndarray,
        hmdSpd: np.ndarray,
        rStand: np.ndarray,
        hyStand: float,
        yStand: float,
        expectedBodyHeightM: float,
        phiInOut: np.ndarray,
        confidentInOut: np.ndarray,
        uNomPriors: Optional[Sequence[np.ndarray]],
    ) -> ContinuousMountingCalibrator._WalkPolishResult:
        """Guarded non-squat ``zpSVF4`` walk chaining fallback (L3419-3765)."""
        t_a = np.asarray(tArr[:n], dtype=np.float64)
        cm = np.asarray(connMask[:n], dtype=np.int32)
        dts = np.maximum(1e-3, np.diff(t_a))
        dt_med = _coerce_in(float(IkMath.medianInPlace(dts.copy(), dts.size)), 0.004, 0.20)
        fs = 1.0 / dt_med
        scale_fs = fs / 25.0

        a_sl = np.asarray(aRaw[rawOff * 27 : (rawOff + n) * 27], dtype=np.float32).reshape(
            n, cls.NUM_TRACKERS, 3
        )
        max_hip_acc = float(np.max(np.abs(a_sl[:, 0, :])))
        max_chest_acc = float(np.max(np.abs(a_sl[:, 2, :])))
        if max_hip_acc < 0.05 or max_chest_acc < 0.05:
            return cls._WalkPolishResult(0, False, np.zeros(cls.NUM_TRACKERS, dtype=np.float64))

        t0 = float(t_a[0])
        t_end = float(t_a[n - 1])
        dt_prev_ok = np.ones(n, dtype=np.bool_)
        dt_next_ok = np.ones(n, dtype=np.bool_)
        if n > 1:
            dt_diff = np.diff(t_a) <= cls.GAP_RESET_SEC
            dt_prev_ok[1:] = dt_diff
            dt_next_ok[:-1] = dt_diff
        ph_y = np.asarray(hmdPosFilt[: n * 3], dtype=np.float64)[1::3]
        upright_base = (
            dt_prev_ok
            & dt_next_ok
            & ((t_a - t0) >= cls.SVF_WARMUP_SEC)
            & ((t_end - t_a) >= cls.SVF_WARMUP_SEC)
            & (ph_y >= yStand - 0.22 * expectedBodyHeightM)
        )
        n_up = int(np.count_nonzero(upright_base))
        psi_vel = np.arctan2(-hmdVx[:n], -hmdVz[:n])
        fwd_mask = upright_base & (hmdSpd[:n] > 0.25) & (np.cos(psi_vel - hyArr[:n]) > 0.5)
        fwd_idx = np.flatnonzero(fwd_mask)
        n_fwd = int(fwd_idx.size)
        if n_up < max(50, int(2.0 * fs)):
            return cls._WalkPolishResult(n_fwd, False, np.zeros(cls.NUM_TRACKERS, dtype=np.float64))

        r_al_tmp = np.empty(n * 9, dtype=np.float64)
        a_w_tmp = np.empty(n * 3, dtype=np.float64)
        af_parent = np.empty(n * 3, dtype=np.float32)
        kf_parent = np.empty(n * 9, dtype=np.float32)
        af_child = np.empty(n * 3, dtype=np.float32)
        kf_child = np.empty(n * 9, dtype=np.float32)

        def filter_tracker(
            k: int, phi_k: float, out_af: np.ndarray, out_kf: np.ndarray
        ) -> None:
            cls._compute_aligned_rot_and_world_accel(
                n, rawOff, k, qRawFloat, aRaw, rStand[k], hyStand, phi_k, r_al_tmp, a_w_tmp
            )
            IkMath.zpSvf4AndAccelOptional(
                a_w_tmp, n, 3, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, a_w_tmp, None
            )
            out_af[: n * 3] = a_w_tmp.astype(np.float32)
            IkMath.zpSvf4AndAccelOptional(
                r_al_tmp, n, 9, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, None, r_al_tmp
            )
            out_kf[: n * 9] = r_al_tmp.astype(np.float32)

        hub_out = np.zeros(2, dtype=np.float64)

        def align_edge(
            parent_idx: int,
            child_idx: int,
            ap_src: np.ndarray,
            kp_src: np.ndarray,
            ac_src: np.ndarray,
            kc_src: np.ndarray,
            upx: float,
            upy: float,
            upz: float,
            ucx: float,
            ucy: float,
            ucz: float,
            out_two: np.ndarray,
        ) -> None:
            # Kotlin alignEdge (L3512-3547) -> vectorized NumPy
            req_bits = (1 << child_idx) | ((1 << parent_idx) if parent_idx >= 0 else 0)
            sel = np.flatnonzero(upright_base & ((cm & req_bits) == req_bits))
            m_cnt = int(sel.size)
            if m_cnt < max(25, int(fs)):
                out_two[0] = 0.0
                out_two[1] = 0.0
                return
            ap2 = ap_src.reshape(n, 3)[sel].astype(np.float64)
            kp3 = kp_src.reshape(n, 3, 3)[sel].astype(np.float64)
            ac2 = ac_src.reshape(n, 3)[sel].astype(np.float64)
            kc3 = kc_src.reshape(n, 3, 3)[sel].astype(np.float64)
            ap_x = ap2[:, 0] + kp3[:, 0, 0] * upx + kp3[:, 0, 1] * upy + kp3[:, 0, 2] * upz
            ap_z = ap2[:, 2] + kp3[:, 2, 0] * upx + kp3[:, 2, 1] * upy + kp3[:, 2, 2] * upz
            ac_x = ac2[:, 0] + kc3[:, 0, 0] * ucx + kc3[:, 0, 1] * ucy + kc3[:, 0, 2] * ucz
            ac_z = ac2[:, 2] + kc3[:, 2, 0] * ucx + kc3[:, 2, 1] * ucy + kc3[:, 2, 2] * ucz
            IkMath.huber2dYawAlign(
                ap_x,
                ap_z,
                ac_x,
                ac_z,
                m_cnt,
                deltaHub=0.5,
                nIter=8,
                magThresh=0.25,
                outInfo2=out_two,
            )
            out_two[0] = float(wrapRad(float(out_two[0])))
            out_two[1] = float(out_two[1]) / scale_fs

        applied_any = False
        # 1. HMD -> Chest (L3550-3577)
        if not bool(confidentInOut[2]):
            a_w_tmp[:] = np.asarray(hmdPosRawFloat[: n * 3], dtype=np.float64)
            IkMath.zpSvf4AndAccelOptional(
                a_w_tmp, n, 3, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, None, a_w_tmp
            )
            af_parent[:] = a_w_tmp.astype(np.float32)

            qh_raw = np.asarray(hmdRotRawFloat[: n * 4], dtype=np.float32).reshape(n, 4)
            r_al_tmp[:] = quat_to_mat3_batch_xyzw(qh_raw).reshape(n * 9)
            IkMath.zpSvf4AndAccelOptional(
                r_al_tmp, n, 9, t_a, cls.SVF_FC_HZ, cls.GAP_RESET_SEC, None, r_al_tmp
            )
            kf_parent[:] = r_al_tmp.astype(np.float32)

            filter_tracker(2, 0.0, af_child, kf_child)
            align_edge(
                -1, 2, af_parent, kf_parent, af_child, kf_child, 0.0, -0.08, 0.13, 0.0, 0.18, 0.0, hub_out
            )
            if float(hub_out[1]) >= cls.NONSQUAT_MIN_EDGE_INFO_25HZ:
                phiInOut[2] = float(hub_out[0])
                confidentInOut[2] = True
                applied_any = True

        if not bool(confidentInOut[2]):
            return cls._WalkPolishResult(n_fwd, False, np.zeros(cls.NUM_TRACKERS, dtype=np.float64))

        # 2. Chest -> Waist -> Hip or direct Chest -> Hip (L3580-3625)
        filter_tracker(2, float(phiInOut[2]), af_parent, kf_parent)
        hip_parent_solved = False
        if bool(connCopy[1]):
            if not bool(confidentInOut[1]):
                filter_tracker(1, 0.0, af_child, kf_child)
                align_edge(
                    2, 1, af_parent, kf_parent, af_child, kf_child, 0.0, -0.18, 0.0, 0.0, 0.10, 0.0, hub_out
                )
                if float(hub_out[1]) >= cls.NONSQUAT_MIN_EDGE_INFO_25HZ:
                    phiInOut[1] = float(hub_out[0])
                    confidentInOut[1] = True
                    applied_any = True
            if bool(confidentInOut[1]) and not bool(confidentInOut[0]):
                filter_tracker(1, float(phiInOut[1]), af_child, kf_child)
                af_hp_raw = np.empty(n * 3, dtype=np.float32)
                kf_hp_raw = np.empty(n * 9, dtype=np.float32)
                filter_tracker(0, 0.0, af_hp_raw, kf_hp_raw)
                align_edge(
                    1, 0, af_child, kf_child, af_hp_raw, kf_hp_raw, 0.0, -0.10, 0.0, 0.0, 0.12, 0.0, hub_out
                )
                if float(hub_out[1]) >= cls.NONSQUAT_MIN_EDGE_INFO_25HZ:
                    phiInOut[0] = float(hub_out[0])
                    confidentInOut[0] = True
                    applied_any = True
                    hip_parent_solved = True

        if (not bool(confidentInOut[0])) and (not hip_parent_solved):
            filter_tracker(0, 0.0, af_child, kf_child)
            align_edge(
                2, 0, af_parent, kf_parent, af_child, kf_child, 0.0, -0.35, 0.0, 0.0, 0.12, 0.0, hub_out
            )
            if float(hub_out[1]) >= cls.NONSQUAT_MIN_EDGE_INFO_25HZ:
                phiInOut[0] = float(hub_out[0])
                confidentInOut[0] = True
                applied_any = True

        if not bool(confidentInOut[0]):
            return cls._WalkPolishResult(
                n_fwd, applied_any, np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
            )

        filter_tracker(0, float(phiInOut[0]), af_parent, kf_parent)
        min_fwd_req = max(
            cls.MERMAID_MIN_FWD_SAMPLES, int(round(cls.MERMAID_MIN_FWD_SEC * fs))
        )

        # Optional WalkSwing axis extraction (L3632-3693)
        wsw_axis_deg = np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        wsw_valid = np.zeros(cls.NUM_TRACKERS, dtype=np.bool_)
        if n_fwd >= min_fwd_req:
            psi_v = np.arctan2(-hmdVx[fwd_idx], -hmdVz[fwd_idx])
            cv = np.cos(-psi_v)
            sv = np.sin(-psi_v)
            cw0 = math.cos(hyStand)
            sw0 = math.sin(hyStand)
            q_sl = np.asarray(qRawFloat, dtype=np.float32).reshape(-1, cls.NUM_TRACKERS, 4)
            r_stand_3d = np.asarray(rStand, dtype=np.float64).reshape(cls.NUM_TRACKERS, 3, 3)
            for k in cls.LEG_INDICES:
                if not bool(connCopy[k]):
                    continue
                s1 = r_stand_3d[k, 1, :]
                mats_k = quat_to_mat3_batch_xyzw(q_sl[rawOff + fwd_idx, k, :])
                m0 = np.sum(mats_k[:, 0, :] * s1, axis=1)
                m2 = np.sum(mats_k[:, 2, :] * s1, axis=1)
                vyx = cw0 * m0 + sw0 * m2
                vyz = -sw0 * m0 + cw0 * m2
                x_w = cv * vyx + sv * vyz
                z_w = -sv * vyx + cv * vyz
                dx = x_w - float(np.mean(x_w))
                dz = z_w - float(np.mean(z_w))
                svd = IkMath.svd2x2Scatter(
                    float(np.dot(dx, dx)), float(np.dot(dx, dz)), float(np.dot(dz, dz))
                )
                u1x = float(svd[0])
                u1z = float(svd[1])
                if u1z < 0.0:
                    u1x = -u1x
                    u1z = -u1z
                wsw_axis_deg[k] = -math.atan2(u1x, u1z) * cls._RAD_TO_DEG
                wsw_valid[k] = float(svd[2]) >= 2.2

        u6 = np.zeros(6, dtype=np.float64)
        # 3. Hip -> L/R Thigh (L3697-3727)
        for le in range(2):
            edge_idx, _, ck = cls._LEG_EDGES[le]
            if (not bool(connCopy[ck])) or bool(confidentInOut[ck]):
                continue
            if uNomPriors is not None and edge_idx < len(uNomPriors):
                u6[:] = uNomPriors[edge_idx][:6]
            else:
                cls.defaultLegPrior(edge_idx, u6)
            filter_tracker(ck, 0.0, af_child, kf_child)
            align_edge(
                0,
                ck,
                af_parent,
                kf_parent,
                af_child,
                kf_child,
                float(u6[0]),
                float(u6[1]),
                float(u6[2]),
                float(u6[3]),
                float(u6[4]),
                float(u6[5]),
                hub_out,
            )
            phi_th = float(hub_out[0])
            inf_th = float(hub_out[1])
            if inf_th >= cls.NONSQUAT_MIN_EDGE_INFO_25HZ:
                if bool(wsw_valid[ck]):
                    svf_deg = phi_th * cls._RAD_TO_DEG
                    cand_a = float(wsw_axis_deg[ck])
                    cand_b = float(wrapDeg(cand_a + 180.0))
                    best_wsw = (
                        cand_a
                        if abs(float(wrapDeg(svf_deg - cand_a)))
                        <= abs(float(wrapDeg(svf_deg - cand_b)))
                        else cand_b
                    )
                    if abs(float(wrapDeg(svf_deg - best_wsw))) <= 40.0:
                        phiInOut[ck] = phi_th
                        confidentInOut[ck] = True
                        applied_any = True
                else:
                    phiInOut[ck] = phi_th
                    confidentInOut[ck] = True
                    applied_any = True

        # 4. Thigh -> Shin (L3730-3762)
        for le in range(2, 4):
            edge_idx, pk, ck = cls._LEG_EDGES[le]
            if (
                (not bool(connCopy[ck]))
                or bool(confidentInOut[ck])
                or (not bool(confidentInOut[pk]))
            ):
                continue
            if uNomPriors is not None and edge_idx < len(uNomPriors):
                u6[:] = uNomPriors[edge_idx][:6]
            else:
                cls.defaultLegPrior(edge_idx, u6)
            filter_tracker(pk, float(phiInOut[pk]), af_parent, kf_parent)
            filter_tracker(ck, 0.0, af_child, kf_child)
            align_edge(
                pk,
                ck,
                af_parent,
                kf_parent,
                af_child,
                kf_child,
                float(u6[0]),
                float(u6[1]),
                float(u6[2]),
                float(u6[3]),
                float(u6[4]),
                float(u6[5]),
                hub_out,
            )
            phi_sh = float(hub_out[0])
            inf_sh = float(hub_out[1])
            if inf_sh >= cls.NONSQUAT_MIN_EDGE_INFO_25HZ:
                if bool(wsw_valid[ck]):
                    svf_deg = phi_sh * cls._RAD_TO_DEG
                    cand_a = float(wsw_axis_deg[ck])
                    cand_b = float(wrapDeg(cand_a + 180.0))
                    best_wsw = (
                        cand_a
                        if abs(float(wrapDeg(svf_deg - cand_a)))
                        <= abs(float(wrapDeg(svf_deg - cand_b)))
                        else cand_b
                    )
                    if abs(float(wrapDeg(svf_deg - best_wsw))) <= 40.0:
                        phiInOut[ck] = phi_sh
                        confidentInOut[ck] = True
                        applied_any = True
                else:
                    phiInOut[ck] = phi_sh
                    confidentInOut[ck] = True
                    applied_any = True

        return cls._WalkPolishResult(
            n_fwd, applied_any, np.zeros(cls.NUM_TRACKERS, dtype=np.float64)
        )

    @staticmethod
    def defaultLegPrior(edgeIndex: int, dst6: np.ndarray) -> None:
        """Default leg lever-arm priors matching OTPE edges 2..5 (L3767-3792)."""
        dst6[:6] = 0.0
        if edgeIndex == 2:
            dst6[0] = -0.13
            dst6[1] = -0.02
            dst6[4] = 0.21
        elif edgeIndex == 3:
            dst6[0] = 0.13
            dst6[1] = -0.02
            dst6[4] = 0.21
        elif edgeIndex == 4:
            dst6[1] = -0.21
            dst6[4] = 0.25
        elif edgeIndex == 5:
            dst6[1] = -0.21
            dst6[4] = 0.25

    # -----------------------------------------------------------------------
    # Instance state & lifecycle (ContinuousMountingCalibrator.kt L3795-4934)
    # -----------------------------------------------------------------------

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: ContinuousMountingCalibrator.State = self.State.IDLE
        self._start_ns: int = 0
        self._standing_start_ns: int = 0
        self._last_elapsed_sec: float = 0.0

        self._stand_locked: bool = False
        self._hmd_yaw_stand_rad: float = 0.0
        self._y_stand_m: float = 1.60
        self._expected_body_height_m: float = 1.60
        self._r_stand_mats: np.ndarray = np.tile(
            np.eye(3, dtype=np.float64).ravel(), (self.NUM_TRACKERS, 1)
        )
        self._q_raw_stand: list[Quaternion] = [Quaternion.IDENTITY] * self.NUM_TRACKERS
        self._connected_flags: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.bool_)
        self._arms_mode_per_tracker: list[ArmsResetModes] = [
            ArmsResetModes.BACK
        ] * self.NUM_TRACKERS

        # Zero-GC standing ring buffer (allocated lazily on start(), freed on lock/cancel/stop)
        self._st_t_sec: Optional[np.ndarray] = None
        self._st_conn_mask: Optional[np.ndarray] = None
        self._st_omega_max: Optional[np.ndarray] = None
        self._st_imu_omega_max: Optional[np.ndarray] = None
        self._st_hmd_omega: Optional[np.ndarray] = None
        self._st_hmd_vert_speed: Optional[np.ndarray] = None
        self._st_q_raw: Optional[np.ndarray] = None
        self._st_a_raw: Optional[np.ndarray] = None
        self._st_hmd_pos: Optional[np.ndarray] = None
        self._st_hmd_rot: Optional[np.ndarray] = None
        self._st_hand_mask: Optional[np.ndarray] = None
        self._st_hand_pos_lr: Optional[np.ndarray] = None
        self._st_hmd_yaw: Optional[np.ndarray] = None
        self._st_hmd_y: Optional[np.ndarray] = None
        self._stand_head: int = 0
        self._stand_count: int = 0
        self._still_start_sec: float = -1.0
        self._still_start_hmd_y: float = 0.0

        # SoA capture buffer
        self._cap_buf = IkCaptureBuffer(
            kSlots=self.NUM_TRACKERS,
            useBitmasks=True,
            trackFreshMask=False,
            includeHandRotAndReset=False,
            initialCap=self.INITIAL_CAPTURE_CAP,
            maxFrames=self.MAX_CAPTURE_FRAMES,
        )

        # Preallocated tick scratch
        self._tracker_scratch: list[Optional[Tracker]] = [None] * self.NUM_TRACKERS
        self._capture_helper = IkSkeletonCaptureHelper(self.NUM_TRACKERS)
        self._direct_sample_stride: int = 1
        self._direct_sample_index: int = 0

        # Live O(1) incremental bout-isolated squat & walk telemetry during CAPTURING
        self._squat_peak_deg: float = 0.0
        self._live_walk_fwd_samples: int = 0
        self._live_peak_tilt_deg: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._live_planarity: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._live_confident: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.bool_)
        self._latched_confident: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.bool_)
        self._latched_planarity: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._bout_sxx: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._bout_sxz: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._bout_szz: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._bout_sign_x: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._bout_sign_z: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._bout_peak_deg: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._bout_act_cnt: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.int32)
        self._bout_sign_cnt: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.int32)
        self._live_tilt_scratch: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._live_vx_scratch: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._live_vz_scratch: np.ndarray = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._live_mat_scratch: np.ndarray = np.zeros(9, dtype=np.float64)
        self._live_svd_scratch: np.ndarray = np.zeros(4, dtype=np.float64)
        self._live_pos_hist: np.ndarray = np.zeros(self._LIVE_HIST_CAP * 3, dtype=np.float32)
        self._live_time_hist: np.ndarray = np.zeros(self._LIVE_HIST_CAP, dtype=np.float64)
        self._live_hist_count: int = 0
        self._live_hist_write: int = 0

        self._last_result: Optional[ContinuousMountingCalibrator.MountingResult] = None
        self._last_outcome: Optional[ContinuousMountingCalibrator.SolveOutcome] = None

    @property
    def state(self) -> ContinuousMountingCalibrator.State:
        return self._state

    @property
    def lastResult(self) -> Optional[ContinuousMountingCalibrator.MountingResult]:
        return self._last_result

    @property
    def bufferedFrameCount(self) -> int:
        return int(self._cap_buf.count) + int(self._stand_count)

    @property
    def isActive(self) -> bool:
        return self._state != self.State.IDLE

    def _ensure_stand_buffers(self) -> None:
        if self._st_t_sec is not None:
            return
        cap = self.STAND_BUF_CAP
        self._st_t_sec = np.zeros(cap, dtype=np.float64)
        self._st_conn_mask = np.zeros(cap, dtype=np.int32)
        self._st_omega_max = np.zeros(cap, dtype=np.float64)
        self._st_imu_omega_max = np.zeros(cap, dtype=np.float64)
        self._st_hmd_omega = np.zeros(cap, dtype=np.float64)
        self._st_hmd_vert_speed = np.zeros(cap, dtype=np.float64)
        self._st_q_raw = np.zeros(cap * 36, dtype=np.float32)
        self._st_a_raw = np.zeros(cap * 27, dtype=np.float32)
        self._st_hmd_pos = np.zeros(cap * 3, dtype=np.float32)
        self._st_hmd_rot = np.zeros(cap * 4, dtype=np.float32)
        self._st_hand_mask = np.zeros(cap, dtype=np.uint8)
        self._st_hand_pos_lr = np.zeros(cap * 6, dtype=np.float32)
        self._st_hmd_yaw = np.zeros(cap, dtype=np.float64)
        self._st_hmd_y = np.zeros(cap, dtype=np.float64)

    def _release_stand_buffers(self) -> None:
        self._st_t_sec = None
        self._st_conn_mask = None
        self._st_omega_max = None
        self._st_imu_omega_max = None
        self._st_hmd_omega = None
        self._st_hmd_vert_speed = None
        self._st_q_raw = None
        self._st_a_raw = None
        self._st_hmd_pos = None
        self._st_hmd_rot = None
        self._st_hand_mask = None
        self._st_hand_pos_lr = None
        self._st_hmd_yaw = None
        self._st_hmd_y = None
        self._stand_head = 0
        self._stand_count = 0
        self._still_start_sec = -1.0
        self._still_start_hmd_y = 0.0

    def _clear_capture_buffers(self) -> None:
        self._release_stand_buffers()
        self._cap_buf.release()
        self._direct_sample_stride = 1
        self._direct_sample_index = 0

    def clearLastResult(self) -> None:
        with self._lock:
            self._last_result = None
            self._last_outcome = None

    def syncAppliedResult(
        self, result: ContinuousMountingCalibrator.MountingResult
    ) -> None:
        with self._lock:
            self._last_result = result
            self._last_outcome = None

    def start(self, nowNs: Optional[int] = None) -> None:
        with self._lock:
            t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
            self._clear_capture_buffers()
            self._ensure_stand_buffers()
            self._cap_buf.ensureAllocated()
            self._last_result = None
            self._last_outcome = None
            self._state = self.State.SETTLING
            self._start_ns = t_ns
            self._standing_start_ns = 0
            self._last_elapsed_sec = 0.0
            self._stand_locked = False
            self._hmd_yaw_stand_rad = 0.0
            self._y_stand_m = 1.60
            self._expected_body_height_m = 1.60
            self._connected_flags.fill(False)
            for k in range(self.NUM_TRACKERS):
                self._arms_mode_per_tracker[k] = ArmsResetModes.BACK
            self._capture_helper.resetTiming()
            self._reset_live_telemetry()
            logger.info(
                "[ContinuousMount] Started (SETTLING 1.0 s -> STANDING -> CAPTURING @ 160-200 Hz)"
            )

    def cancel(self) -> None:
        with self._lock:
            self._clear_capture_buffers()
            self._state = self.State.IDLE
            self._stand_locked = False
            self._last_elapsed_sec = 0.0
            self._last_outcome = None
            self._capture_helper.resetTiming()
            self._reset_live_telemetry()
            logger.info("[ContinuousMount] Cancelled; buffers cleared")

    def _reset_live_telemetry(self) -> None:
        self._squat_peak_deg = 0.0
        self._live_walk_fwd_samples = 0
        self._live_peak_tilt_deg.fill(0.0)
        self._live_planarity.fill(0.0)
        self._live_confident.fill(False)
        self._latched_confident.fill(False)
        self._latched_planarity.fill(0.0)
        self._bout_sxx.fill(0.0)
        self._bout_sxz.fill(0.0)
        self._bout_szz.fill(0.0)
        self._bout_sign_x.fill(0.0)
        self._bout_sign_z.fill(0.0)
        self._bout_peak_deg.fill(0.0)
        self._bout_act_cnt.fill(0)
        self._bout_sign_cnt.fill(0)
        self._live_hist_count = 0
        self._live_hist_write = 0

    def onTrackingPausedOrHmdOutage(self) -> None:
        with self._lock:
            if self._state == self.State.IDLE:
                return
            self._capture_helper.resetTickStampsOnly()
            self._still_start_sec = -1.0

    def tickFromSkeleton(
        self, skeleton: HumanSkeleton, nowNs: Optional[int] = None
    ) -> None:
        """Live 200 Hz packet-arrival capture tick from ``HumanSkeleton`` (L4004-4114)."""
        with self._lock:
            if self._state == self.State.IDLE:
                return
            t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
            if skeleton.getPauseTracking():
                self.onTrackingPausedOrHmdOutage()
                return
            head = skeleton.headTracker
            if (
                head is None
                or not head.status.sendData
                or not head.hasPosition
                or not head.hasRotation
            ):
                self.onTrackingPausedOrHmdOutage()
                return
            hp_head = head.position
            hq_head = head.getRotation()
            if not (
                math.isfinite(hp_head.x)
                and math.isfinite(hp_head.y)
                and math.isfinite(hp_head.z)
                and math.isfinite(hq_head.x)
                and math.isfinite(hq_head.y)
                and math.isfinite(hq_head.z)
                and math.isfinite(hq_head.w)
            ):
                self.onTrackingPausedOrHmdOutage()
                return

            elapsed_sec = max(0.0, (t_ns - self._start_ns) * 1e-9)
            self._last_elapsed_sec = elapsed_sec

            if self._state == self.State.SETTLING:
                if elapsed_sec >= self.SETTLING_SEC:
                    self._state = self.State.STANDING
                    self._standing_start_ns = t_ns
                    self._capture_helper.resetTickStampsOnly()
                    logger.info(
                        "[ContinuousMount] Settling done -> STANDING (auto-locking upright pose)"
                    )
                return

            self.fillSkeletonTrackers(skeleton, self._tracker_scratch)
            if not self._capture_helper.isTickReady200Hz(
                t_ns, self._tracker_scratch, self.NUM_TRACKERS, head
            ):
                return

            self._capture_helper.resolveHands(skeleton, t_ns)
            l_hand = self._capture_helper.resolvedHandL
            r_hand = self._capture_helper.resolvedHandR
            self._capture_helper.recordTickTimestamps(
                self._tracker_scratch, self.NUM_TRACKERS, head, l_hand, r_hand, t_ns
            )

            scratch_q_raw = self._capture_helper.scratchQRaw
            scratch_a_raw = self._capture_helper.scratchARaw
            scratch_hmd_pos = self._capture_helper.scratchHmdPos3
            scratch_hmd_rot = self._capture_helper.scratchHmdRot4

            mask = 0
            for k in range(self.NUM_TRACKERS):
                tr = self._tracker_scratch[k]
                if (
                    tr is not None
                    and tr.status.sendData
                    and tr.allowMounting
                    and not IkDefaults.isExternal6DofOptical(tr)
                ):
                    mask |= 1 << k
                    self._connected_flags[k] = True
                    self._arms_mode_per_tracker[k] = tr.resetsHandler.armsResetMode
                    q = tr.getRawRotation()
                    scratch_q_raw[k * 4 + 0] = np.float32(q.x)
                    scratch_q_raw[k * 4 + 1] = np.float32(q.y)
                    scratch_q_raw[k * 4 + 2] = np.float32(q.z)
                    scratch_q_raw[k * 4 + 3] = np.float32(q.w)
                    if IkDefaults.isPhysicalImuWithAccel(tr) and tr.accelPolarityTrusted:
                        a = tr.getAcceleration()
                        scratch_a_raw[k * 3 + 0] = np.float32(a.x)
                        scratch_a_raw[k * 3 + 1] = np.float32(a.y)
                        scratch_a_raw[k * 3 + 2] = np.float32(a.z)
                    else:
                        scratch_a_raw[k * 3 + 0] = np.float32(0.0)
                        scratch_a_raw[k * 3 + 1] = np.float32(0.0)
                        scratch_a_raw[k * 3 + 2] = np.float32(0.0)
                else:
                    scratch_q_raw[k * 4 + 0] = np.float32(0.0)
                    scratch_q_raw[k * 4 + 1] = np.float32(0.0)
                    scratch_q_raw[k * 4 + 2] = np.float32(0.0)
                    scratch_q_raw[k * 4 + 3] = np.float32(1.0)
                    scratch_a_raw[k * 3 + 0] = np.float32(0.0)
                    scratch_a_raw[k * 3 + 1] = np.float32(0.0)
                    scratch_a_raw[k * 3 + 2] = np.float32(0.0)

            scratch_hmd_pos[0] = np.float32(hp_head.x)
            scratch_hmd_pos[1] = np.float32(hp_head.y)
            scratch_hmd_pos[2] = np.float32(hp_head.z)
            scratch_hmd_rot[0] = np.float32(hq_head.x)
            scratch_hmd_rot[1] = np.float32(hq_head.y)
            scratch_hmd_rot[2] = np.float32(hq_head.z)
            scratch_hmd_rot[3] = np.float32(hq_head.w)

            hm_l = self._capture_helper.packHand(
                l_hand,
                isLeft=True,
                skeleton=skeleton,
                requireFinite=False,
                absentNeedReset=False,
            )
            hm_r = self._capture_helper.packHand(
                r_hand,
                isLeft=False,
                skeleton=skeleton,
                requireFinite=False,
                absentNeedReset=False,
            )
            has_l = (hm_l & IkSkeletonCaptureHelper.HAND_BIT_POS) != 0
            has_r = (hm_r & IkSkeletonCaptureHelper.HAND_BIT_POS) != 0

            self._update_expected_body_height_from_skeleton(skeleton)
            self._ingest_sample_primitive(
                elapsed_sec,
                mask,
                scratch_q_raw,
                scratch_a_raw,
                scratch_hmd_pos,
                scratch_hmd_rot,
                has_l,
                self._capture_helper.scratchHandPosL3,
                has_r,
                self._capture_helper.scratchHandPosR3,
                isDirect=False,
            )

    def _update_expected_body_height_from_skeleton(
        self, skeleton: HumanSkeleton
    ) -> None:
        hpm = skeleton.humanPoseManager
        self._expected_body_height_m = self.computeExpectedStandingBodyHeightM(
            neckLength=float(hpm.getOffset(SkeletonConfigOffsets.NECK)),
            upperChestLen=float(hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST)),
            chestLen=float(hpm.getOffset(SkeletonConfigOffsets.CHEST)),
            waistLen=float(hpm.getOffset(SkeletonConfigOffsets.WAIST)),
            hipLen=float(hpm.getOffset(SkeletonConfigOffsets.HIP)),
            upperLegLen=float(hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG)),
            lowerLegLen=float(hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG)),
        )

    def ingestDirectSample(
        self,
        tSec: float,
        connectedMask: int,
        qRaw9x4: np.ndarray,
        aRaw9x3: np.ndarray,
        hmdPos3: np.ndarray,
        hmdRot4: np.ndarray,
        armsMode: ArmsResetModes = ArmsResetModes.BACK,
        handMask: int = 0,
        handPos6: Optional[np.ndarray] = None,
    ) -> None:
        """Deterministic direct sample ingestion for offline replay / tests (L4134-4182)."""
        with self._lock:
            if self._state == self.State.IDLE:
                return
            t_s = float(tSec)
            c_mask = int(connectedMask)
            self._last_elapsed_sec = max(0.0, t_s)
            for k in range(self.NUM_TRACKERS):
                if (c_mask & (1 << k)) != 0:
                    self._connected_flags[k] = True
                    self._arms_mode_per_tracker[k] = armsMode
            if self._state == self.State.SETTLING:
                if t_s >= self.SETTLING_SEC:
                    self._state = self.State.STANDING
                    self._standing_start_ns = int(t_s * 1e9)
                else:
                    return
            hand_pos_l3 = self._capture_helper.scratchHandPosL3
            hand_pos_r3 = self._capture_helper.scratchHandPosR3
            if handPos6 is not None and len(handPos6) >= 6 and (handMask & 1) != 0:
                hand_pos_l3[0] = np.float32(handPos6[0])
                hand_pos_l3[1] = np.float32(handPos6[1])
                hand_pos_l3[2] = np.float32(handPos6[2])
                has_l = True
            else:
                hand_pos_l3.fill(np.float32(0.0))
                has_l = False
            if handPos6 is not None and len(handPos6) >= 6 and (handMask & 2) != 0:
                hand_pos_r3[0] = np.float32(handPos6[3])
                hand_pos_r3[1] = np.float32(handPos6[4])
                hand_pos_r3[2] = np.float32(handPos6[5])
                has_r = True
            else:
                hand_pos_r3.fill(np.float32(0.0))
                has_r = False

            q_arr = np.asarray(qRaw9x4, dtype=np.float32).ravel()
            a_arr = np.asarray(aRaw9x3, dtype=np.float32).ravel()
            hp_arr = np.asarray(hmdPos3, dtype=np.float32).ravel()
            hr_arr = np.asarray(hmdRot4, dtype=np.float32).ravel()
            self._ingest_sample_primitive(
                t_s,
                c_mask,
                q_arr,
                a_arr,
                hp_arr,
                hr_arr,
                has_l,
                hand_pos_l3,
                has_r,
                hand_pos_r3,
                isDirect=True,
            )

    def _ingest_sample_primitive(
        self,
        tSec: float,
        connectedMask: int,
        qRaw: np.ndarray,
        aRaw: np.ndarray,
        hmdPos: np.ndarray,
        hmdRot: np.ndarray,
        hasL: bool,
        handPosL3: np.ndarray,
        hasR: bool,
        handPosR3: np.ndarray,
        isDirect: bool = False,
    ) -> None:
        if self._state == self.State.STANDING:
            if connectedMask == 0:
                return
            self._ensure_stand_buffers()
            st_t = self._st_t_sec
            st_c = self._st_conn_mask
            st_q = self._st_q_raw
            st_a = self._st_a_raw
            st_hp = self._st_hmd_pos
            st_hr = self._st_hmd_rot
            st_om = self._st_omega_max
            st_imu_om = self._st_imu_omega_max
            st_hmd_om = self._st_hmd_omega
            st_hmd_vy = self._st_hmd_vert_speed
            st_hm = self._st_hand_mask
            st_hl = self._st_hand_pos_lr
            st_hy_yaw = self._st_hmd_yaw
            st_hy = self._st_hmd_y
            assert (
                st_t is not None
                and st_c is not None
                and st_q is not None
                and st_a is not None
                and st_hp is not None
                and st_hr is not None
                and st_om is not None
                and st_imu_om is not None
                and st_hmd_om is not None
                and st_hmd_vy is not None
                and st_hm is not None
                and st_hl is not None
                and st_hy_yaw is not None
                and st_hy is not None
            )

            hy = float(
                hmdYawRad(
                    float(hmdRot[0]), float(hmdRot[1]), float(hmdRot[2]), float(hmdRot[3])
                )
            )
            cap = self.STAND_BUF_CAP
            if self._stand_count == cap:
                self._stand_head = (self._stand_head + 1) % cap
                self._stand_count -= 1
            slot = (self._stand_head + self._stand_count) % cap
            self._stand_count += 1

            st_t[slot] = tSec
            st_c[slot] = connectedMask
            st_q[slot * 36 : slot * 36 + 36] = qRaw[:36]
            st_a[slot * 27 : slot * 27 + 27] = aRaw[:27]
            st_hp[slot * 3 : slot * 3 + 3] = hmdPos[:3]
            st_hr[slot * 4 : slot * 4 + 4] = hmdRot[:4]
            hmask = (1 if hasL else 0) | (2 if hasR else 0)
            st_hm[slot] = np.uint8(hmask)
            hl_off = slot * 6
            st_hl[hl_off : hl_off + 3] = handPosL3[:3]
            st_hl[hl_off + 3 : hl_off + 6] = handPosR3[:3]
            st_hy_yaw[slot] = hy
            st_hy[slot] = float(hmdPos[1])

            # Rate-invariant ~0.20 s windowed stillness check across 50..200 Hz (L4239-4282)
            win_ref_slot = -1
            dt_win = 0.0
            if self._stand_count >= 2:
                r = self._stand_count - 2
                while r >= 0:
                    cand_slot = (self._stand_head + r) % cap
                    dt = tSec - float(st_t[cand_slot])
                    win_ref_slot = cand_slot
                    dt_win = dt
                    if dt >= self.STAND_WIN_SEC - 1e-4:
                        break
                    r -= 1

            imu_omega_max = 0.0
            hmd_omega = 0.0
            hmd_vert_speed = 0.0
            has_full_win = win_ref_slot >= 0 and dt_win >= self.STAND_WIN_MIN_SEC
            if win_ref_slot >= 0 and dt_win > 1e-4:
                hr_off = win_ref_slot * 4
                hmd_deg = float(
                    quatAngleDeg(
                        float(st_hr[hr_off + 0]),
                        float(st_hr[hr_off + 1]),
                        float(st_hr[hr_off + 2]),
                        float(st_hr[hr_off + 3]),
                        float(hmdRot[0]),
                        float(hmdRot[1]),
                        float(hmdRot[2]),
                        float(hmdRot[3]),
                    )
                )
                hmd_omega = hmd_deg / dt_win
                hmd_vert_speed = (
                    abs(float(hmdPos[1]) - float(st_hp[win_ref_slot * 3 + 1])) / dt_win
                )
                common_mask = connectedMask & int(st_c[win_ref_slot])
                core_limit_k = 7 if (common_mask & 0x7F) != 0 else self.NUM_TRACKERS
                q_ref_base = win_ref_slot * 36
                for k in range(core_limit_k):
                    if (common_mask & (1 << k)) == 0:
                        continue
                    q_off = k * 4
                    r_off = q_ref_base + q_off
                    deg = float(
                        quatAngleDeg(
                            float(st_q[r_off + 0]),
                            float(st_q[r_off + 1]),
                            float(st_q[r_off + 2]),
                            float(st_q[r_off + 3]),
                            float(qRaw[q_off + 0]),
                            float(qRaw[q_off + 1]),
                            float(qRaw[q_off + 2]),
                            float(qRaw[q_off + 3]),
                        )
                    )
                    rate = deg / dt_win
                    if rate > imu_omega_max:
                        imu_omega_max = rate

            omega_max = max(imu_omega_max, hmd_omega)
            st_om[slot] = omega_max
            st_imu_om[slot] = imu_omega_max
            st_hmd_om[slot] = hmd_omega
            st_hmd_vy[slot] = hmd_vert_speed

            ring_span_sec = tSec - float(st_t[self._stand_head])
            if (
                has_full_win
                and imu_omega_max < self.STAND_STILL_DEG_S
                and hmd_omega < self.STAND_HMD_STILL_DEG_S
                and hmd_vert_speed < self.STAND_HMD_VERT_SPEED_MPS
            ):
                cur_hmd_y = float(hmdPos[1])
                if (
                    self._still_start_sec < 0.0
                    or abs(cur_hmd_y - self._still_start_hmd_y)
                    >= self.STAND_HMD_HOLD_DRIFT_M
                ):
                    self._still_start_sec = tSec
                    self._still_start_hmd_y = cur_hmd_y
                elif (
                    (tSec - self._still_start_sec) >= self.STAND_STILL_HOLD_SEC - 1e-6
                    and ring_span_sec >= self.STAND_BUF_MIN_SEC
                ):
                    rel_start = 0
                    while rel_start < self._stand_count:
                        idx = (self._stand_head + rel_start) % cap
                        if float(st_t[idx]) >= self._still_start_sec - 1e-6:
                            break
                        rel_start += 1
                    if self._stand_count - rel_start >= 5:
                        self._lock_stand_from_ring(
                            rel_start, self._stand_count, self._stand_count
                        )
                        return
            else:
                self._still_start_sec = -1.0

            stand_elapsed = tSec - float(st_t[self._stand_head])
            if stand_elapsed >= self.STAND_SOFT_FALLBACK_SEC and self._stand_count >= 5:
                # Soft fallback after 6.0 s (L4310-4389)
                has_ring_y = False
                max_ring_hmd_y = -math.inf
                for r in range(self._stand_count):
                    slot_r = (self._stand_head + r) % cap
                    px = float(st_hp[slot_r * 3 + 0])
                    py = float(st_hp[slot_r * 3 + 1])
                    pz = float(st_hp[slot_r * 3 + 2])
                    if self._is_valid_hmd_pos(px, py, pz):
                        has_ring_y = True
                        if py > max_ring_hmd_y:
                            max_ring_hmd_y = py

                best_start = -1
                best_end = -1
                best_mean_omega = math.inf
                end_rel = 0
                win_sum = 0.0
                win_vy_sum = 0.0
                win_y_sum = 0.0
                win_valid_y_count = 0
                for s_rel in range(self._stand_count):
                    s_idx = (self._stand_head + s_rel) % cap
                    t_start_w = float(st_t[s_idx])
                    while end_rel < self._stand_count:
                        e_idx = (self._stand_head + end_rel) % cap
                        win_sum += float(st_om[e_idx])
                        win_vy_sum += float(st_hmd_vy[e_idx])
                        e_hp_off = e_idx * 3
                        if self._is_valid_hmd_pos(
                            float(st_hp[e_hp_off + 0]),
                            float(st_hp[e_hp_off + 1]),
                            float(st_hp[e_hp_off + 2]),
                        ):
                            win_y_sum += float(st_hy[e_idx])
                            win_valid_y_count += 1
                        end_rel += 1
                        if float(st_t[e_idx]) - t_start_w >= self.STAND_STILL_HOLD_SEC - 1e-6:
                            break
                    e_last_idx = (self._stand_head + end_rel - 1) % cap
                    win_count = end_rel - s_rel
                    if win_count >= 5 and (float(st_t[e_last_idx]) - t_start_w) >= 0.95:
                        m_om = win_sum / float(win_count)
                        m_vy = win_vy_sum / float(win_count)
                        if not has_ring_y:
                            height_ok = True
                        elif win_valid_y_count > 0:
                            m_hy = win_y_sum / float(win_valid_y_count)
                            height_ok = (
                                m_hy
                                >= max_ring_hmd_y - 0.15 * self._expected_body_height_m
                            )
                        else:
                            height_ok = False
                        if (
                            m_vy < self.STAND_HMD_VERT_SPEED_MPS
                            and height_ok
                            and m_om < best_mean_omega
                        ):
                            best_mean_omega = m_om
                            best_start = s_rel
                            best_end = end_rel
                    win_sum -= float(st_om[s_idx])
                    win_vy_sum -= float(st_hmd_vy[s_idx])
                    s_hp_off = s_idx * 3
                    if self._is_valid_hmd_pos(
                        float(st_hp[s_hp_off + 0]),
                        float(st_hp[s_hp_off + 1]),
                        float(st_hp[s_hp_off + 2]),
                    ):
                        win_y_sum -= float(st_hy[s_idx])
                        win_valid_y_count -= 1

                if best_start >= 0 and best_mean_omega < self.STAND_SOFT_MAX_OMEGA_DEG_S:
                    self._lock_stand_from_ring(best_start, best_end, self._stand_count)
                    return

            # Evict oldest samples past STAND_BUF_MAX_SEC (L4392-4395)
            while (
                self._stand_count > 1
                and (tSec - float(st_t[self._stand_head])) > self.STAND_BUF_MAX_SEC + 0.05
            ):
                self._stand_head = (self._stand_head + 1) % cap
                self._stand_count -= 1
            return

        if self._state == self.State.CAPTURING:
            self._append_capture_frame(
                tSec,
                connectedMask,
                qRaw,
                aRaw,
                hmdPos,
                hmdRot,
                hasL,
                handPosL3,
                hasR,
                handPosR3,
                isDirect=isDirect,
            )

    def _append_capture_frame(
        self,
        tSec: float,
        connectedMask: int,
        qRaw: np.ndarray,
        aRaw: np.ndarray,
        hmdPos: np.ndarray,
        hmdRot: np.ndarray,
        hasL: bool,
        handPosL3: np.ndarray,
        hasR: bool,
        handPosR3: np.ndarray,
        isDirect: bool = False,
    ) -> None:
        """Phase-aligned power-of-2 direct-ingest stride & 2x compaction (L4404-4431)."""
        if isDirect:
            seq = self._direct_sample_index
            self._direct_sample_index += 1
            if (
                self._direct_sample_stride > 1
                and (seq & (self._direct_sample_stride - 1)) != 0
            ):
                return
            if self._cap_buf.count >= self.MAX_CAPTURE_FRAMES:
                self._cap_buf.compactHalfInPlace()
                self._direct_sample_stride = min(1024, self._direct_sample_stride << 1)
                if (seq & (self._direct_sample_stride - 1)) != 0:
                    return
        elif self._cap_buf.count >= self.MAX_CAPTURE_FRAMES:
            self._cap_buf.compactHalfInPlace()
            self._capture_helper.doubleSampleInterval()
        self._cap_buf.appendBitmask(
            tSec,
            connectedMask,
            hmdPos,
            hmdRot,
            qRaw,
            aRaw,
            hasL,
            handPosL3,
            hasR,
            handPosR3,
        )
        self._update_live_telemetry(tSec, connectedMask, qRaw, hmdPos, hmdRot)

    def _lock_stand_from_ring(
        self, relStart: int, relEnd: int, totalCount: int
    ) -> None:
        """Lock upright SO(3) stand mean & promote trailing samples (L4433-4542)."""
        if relEnd <= relStart:
            return
        st_t = self._st_t_sec
        st_c = self._st_conn_mask
        st_q = self._st_q_raw
        st_a = self._st_a_raw
        st_hp = self._st_hmd_pos
        st_hr = self._st_hmd_rot
        st_hm = self._st_hand_mask
        st_hl = self._st_hand_pos_lr
        st_hy = self._st_hmd_yaw
        assert (
            st_t is not None
            and st_c is not None
            and st_q is not None
            and st_a is not None
            and st_hp is not None
            and st_hr is not None
            and st_hm is not None
            and st_hl is not None
            and st_hy is not None
        )

        cap = self.STAND_BUF_CAP
        slots = (self._stand_head + np.arange(relStart, relEnd, dtype=np.intp)) % cap
        hy_sl = st_hy[slots]
        self._hmd_yaw_stand_rad = math.atan2(
            float(np.sum(np.sin(hy_sl))), float(np.sum(np.cos(hy_sl)))
        )

        hp_all = st_hp.reshape(cap, 3)[slots].astype(np.float64)
        hp_ok = np.all(np.isfinite(hp_all), axis=1) & (
            np.sum(hp_all * hp_all, axis=1) > 1e-8
        )
        self._y_stand_m = (
            float(np.mean(hp_all[hp_ok, 1]))
            if bool(np.any(hp_ok))
            else self._expected_body_height_m
        )

        q_ring = st_q.reshape(cap, self.NUM_TRACKERS, 4)[slots]
        c_sl = st_c[slots]
        for k in range(self.NUM_TRACKERS):
            sel = (c_sl & (1 << k)) != 0
            if np.any(sel):
                mats = quat_to_mat3_batch_xyzw(q_ring[sel, k, :])
                r_mean = IkMath.projectToSo3(np.sum(mats, axis=0).ravel())
                self._r_stand_mats[k] = r_mean
                self._q_raw_stand[k] = mat3ToQuat(r_mean, 0)
            else:
                self._r_stand_mats[k] = np.eye(3, dtype=np.float64).ravel()
                self._q_raw_stand[k] = Quaternion.IDENTITY

        sample_count = relEnd - relStart
        promoted_count = totalCount - relEnd
        self._stand_locked = True
        self._state = self.State.CAPTURING
        self._cap_buf.ensureAllocated()

        tmp_q_raw = self._capture_helper.scratchQRaw
        tmp_a_raw = self._capture_helper.scratchARaw
        tmp_hmd_pos = self._capture_helper.scratchHmdPos3
        tmp_hmd_rot = self._capture_helper.scratchHmdRot4
        tmp_hand_l = self._capture_helper.scratchHandPosL3
        tmp_hand_r = self._capture_helper.scratchHandPosR3

        for r in range(relEnd, totalCount):
            if self._cap_buf.count >= self.MAX_CAPTURE_FRAMES:
                break
            slot = (self._stand_head + r) % cap
            tmp_q_raw[:36] = st_q[slot * 36 : slot * 36 + 36]
            tmp_a_raw[:27] = st_a[slot * 27 : slot * 27 + 27]
            tmp_hmd_pos[:3] = st_hp[slot * 3 : slot * 3 + 3]
            tmp_hmd_rot[:4] = st_hr[slot * 4 : slot * 4 + 4]
            hm = int(st_hm[slot]) & 0xFF
            hl_src = slot * 6
            has_l = (hm & 1) != 0
            has_r = (hm & 2) != 0
            if has_l:
                tmp_hand_l[:3] = st_hl[hl_src : hl_src + 3]
            else:
                tmp_hand_l.fill(np.float32(0.0))
            if has_r:
                tmp_hand_r[:3] = st_hl[hl_src + 3 : hl_src + 6]
            else:
                tmp_hand_r.fill(np.float32(0.0))
            self._append_capture_frame(
                float(st_t[slot]),
                int(st_c[slot]),
                tmp_q_raw,
                tmp_a_raw,
                tmp_hmd_pos,
                tmp_hmd_rot,
                has_l,
                tmp_hand_l,
                has_r,
                tmp_hand_r,
                isDirect=False,
            )

        self._direct_sample_stride = 1
        self._direct_sample_index = int(self._cap_buf.count)
        self._release_stand_buffers()
        logger.info(
            "[ContinuousMount] Stand locked (%d samples, promoted=%d, hmdYaw=%.1f deg, yStand=%.2f m) -> CAPTURING",
            sample_count,
            promoted_count,
            self._hmd_yaw_stand_rad * self._RAD_TO_DEG,
            self._y_stand_m,
        )

    def _update_live_telemetry(
        self,
        tSec: float,
        connectedMask: int,
        qRaw: np.ndarray,
        hmdPos: np.ndarray,
        hmdRot: np.ndarray,
    ) -> None:
        """Incremental O(1) bout-isolated squat & walk telemetry (L4544-4685)."""
        hy = float(
            hmdYawRad(
                float(hmdRot[0]), float(hmdRot[1]), float(hmdRot[2]), float(hmdRot[3])
            )
        )
        cap = self._LIVE_HIST_CAP
        slot = self._live_hist_write % cap
        self._live_pos_hist[slot * 3 + 0] = hmdPos[0]
        self._live_pos_hist[slot * 3 + 1] = hmdPos[1]
        self._live_pos_hist[slot * 3 + 2] = hmdPos[2]
        self._live_time_hist[slot] = tSec
        self._live_hist_write += 1
        if self._live_hist_count < cap:
            self._live_hist_count += 1

        live_hmd_spd = 0.0
        if self._live_hist_count >= 2:
            best_idx = -1
            best_dt = 0.0
            for off in range(1, self._live_hist_count):
                prev_idx = (self._live_hist_write - 1 - off + cap * 4) % cap
                dt = tSec - float(self._live_time_hist[prev_idx])
                if dt >= 0.10:
                    best_idx = prev_idx
                    best_dt = dt
                    break
            if best_idx >= 0 and best_dt <= 0.60:
                vx = (
                    float(hmdPos[0]) - float(self._live_pos_hist[best_idx * 3 + 0])
                ) / best_dt
                vz = (
                    float(hmdPos[2]) - float(self._live_pos_hist[best_idx * 3 + 2])
                ) / best_dt
                live_hmd_spd = math.hypot(vx, vz)
                if (
                    live_hmd_spd > 0.25
                    and float(hmdPos[1])
                    >= self._y_stand_m - 0.22 * self._expected_body_height_m
                ):
                    psi_vel = math.atan2(-vx, -vz)
                    if math.cos(psi_vel - hy) > 0.5:
                        self._live_walk_fwd_samples += 1

        l_th_tilt = -1.0
        r_th_tilt = -1.0
        max_any_tilt = 0.0
        mat_s = self._live_mat_scratch

        for k in range(self.NUM_TRACKERS):
            if (connectedMask & (1 << k)) == 0:
                self._live_tilt_scratch[k] = -1.0
                continue
            o = k * 4
            quatToMat3(
                float(qRaw[o + 0]),
                float(qRaw[o + 1]),
                float(qRaw[o + 2]),
                float(qRaw[o + 3]),
                mat_s,
                0,
            )
            rs = self._r_stand_mats[k]
            s10 = float(rs[3])
            s11 = float(rs[4])
            s12 = float(rs[5])
            vyx = float(mat_s[0]) * s10 + float(mat_s[1]) * s11 + float(mat_s[2]) * s12
            vyy = float(mat_s[3]) * s10 + float(mat_s[4]) * s11 + float(mat_s[5]) * s12
            vyz = float(mat_s[6]) * s10 + float(mat_s[7]) * s11 + float(mat_s[8]) * s12
            tilt_deg = math.acos(_coerce_in(vyy, -1.0, 1.0)) * self._RAD_TO_DEG
            self._live_tilt_scratch[k] = tilt_deg
            self._live_vx_scratch[k] = vyx
            self._live_vz_scratch[k] = vyz
            if tilt_deg > float(self._live_peak_tilt_deg[k]):
                self._live_peak_tilt_deg[k] = tilt_deg
            if tilt_deg > max_any_tilt:
                max_any_tilt = tilt_deg
            if k == 3:
                l_th_tilt = tilt_deg
            elif k == 4:
                r_th_tilt = tilt_deg

        if l_th_tilt >= 0.0 and r_th_tilt >= 0.0:
            th_tilt = 0.5 * (l_th_tilt + r_th_tilt)
        elif l_th_tilt >= 0.0:
            th_tilt = l_th_tilt
        elif r_th_tilt >= 0.0:
            th_tilt = r_th_tilt
        else:
            th_tilt = max_any_tilt
        if th_tilt > self._squat_peak_deg:
            self._squat_peak_deg = th_tilt

        is_upright_walk = (
            live_hmd_spd > 0.35
            and float(hmdPos[1])
            >= self._y_stand_m - 0.15 * self._expected_body_height_m
            and th_tilt < 25.0
        )
        svd_s = self._live_svd_scratch
        for k in range(self.NUM_TRACKERS):
            tilt_deg = float(self._live_tilt_scratch[k])
            if tilt_deg < 0.0:
                continue
            if (not is_upright_walk) and tilt_deg >= 5.0:
                if tilt_deg > float(self._bout_peak_deg[k]):
                    self._bout_peak_deg[k] = tilt_deg
                if tilt_deg >= self.ACTIVE_TILT_DEG:
                    vx = float(self._live_vx_scratch[k])
                    vz = float(self._live_vz_scratch[k])
                    self._bout_sxx[k] += vx * vx
                    self._bout_sxz[k] += vx * vz
                    self._bout_szz[k] += vz * vz
                    self._bout_act_cnt[k] += 1
                    if tilt_deg >= 0.70 * max(
                        float(self._bout_peak_deg[k]), self.ACTIVE_TILT_DEG
                    ):
                        self._bout_sign_x[k] += vx
                        self._bout_sign_z[k] += vz
                        self._bout_sign_cnt[k] += 1
                active_bout_ok = False
                active_plan = 0.0
                if (
                    float(self._bout_peak_deg[k]) >= self.MIN_PEAK_TILT_DEG
                    and int(self._bout_act_cnt[k]) >= 5
                ):
                    IkMath.svd2x2ScatterInto(
                        float(self._bout_sxx[k]),
                        float(self._bout_sxz[k]),
                        float(self._bout_szz[k]),
                        svd_s,
                    )
                    lam1 = float(svd_s[2])
                    lam2 = float(svd_s[3])
                    active_plan = (
                        math.sqrt(lam1) / max(math.sqrt(lam2), 1e-6)
                        if lam1 > 1e-12
                        else 0.0
                    )
                    s_cnt = int(self._bout_sign_cnt[k])
                    sign_norm = (
                        math.hypot(
                            float(self._bout_sign_x[k]) / s_cnt,
                            float(self._bout_sign_z[k]) / s_cnt,
                        )
                        if s_cnt > 0
                        else 0.0
                    )
                    rms_tilt = math.sqrt(
                        max(
                            0.0,
                            (float(self._bout_sxx[k]) + float(self._bout_szz[k]))
                            / float(self._bout_act_cnt[k]),
                        )
                    )
                    sign_clear = s_cnt > 0 and sign_norm >= max(0.08, 0.25 * rms_tilt)
                    active_bout_ok = (active_plan >= self.MIN_PLANARITY) and sign_clear
                self._live_planarity[k] = max(float(self._latched_planarity[k]), active_plan)
                self._live_confident[k] = bool(self._latched_confident[k]) or active_bout_ok
            else:
                if (
                    float(self._bout_peak_deg[k]) >= self.MIN_PEAK_TILT_DEG
                    and int(self._bout_act_cnt[k]) >= 5
                ):
                    IkMath.svd2x2ScatterInto(
                        float(self._bout_sxx[k]),
                        float(self._bout_sxz[k]),
                        float(self._bout_szz[k]),
                        svd_s,
                    )
                    lam1 = float(svd_s[2])
                    lam2 = float(svd_s[3])
                    bout_plan = (
                        math.sqrt(lam1) / max(math.sqrt(lam2), 1e-6)
                        if lam1 > 1e-12
                        else 0.0
                    )
                    s_cnt = int(self._bout_sign_cnt[k])
                    sign_norm = (
                        math.hypot(
                            float(self._bout_sign_x[k]) / s_cnt,
                            float(self._bout_sign_z[k]) / s_cnt,
                        )
                        if s_cnt > 0
                        else 0.0
                    )
                    rms_tilt = math.sqrt(
                        max(
                            0.0,
                            (float(self._bout_sxx[k]) + float(self._bout_szz[k]))
                            / float(self._bout_act_cnt[k]),
                        )
                    )
                    sign_clear = s_cnt > 0 and sign_norm >= max(0.08, 0.25 * rms_tilt)
                    if bout_plan >= self.MIN_PLANARITY and sign_clear:
                        self._latched_confident[k] = True
                        if bout_plan > float(self._latched_planarity[k]):
                            self._latched_planarity[k] = bout_plan
                self._bout_sxx[k] = 0.0
                self._bout_sxz[k] = 0.0
                self._bout_szz[k] = 0.0
                self._bout_sign_x[k] = 0.0
                self._bout_sign_z[k] = 0.0
                self._bout_peak_deg[k] = 0.0
                self._bout_act_cnt[k] = 0
                self._bout_sign_cnt[k] = 0
                self._live_planarity[k] = self._latched_planarity[k]
                self._live_confident[k] = self._latched_confident[k]

    def _invalid_outcome_instance(
        self,
        res: ContinuousMountingCalibrator.MountingResult,
        standLocked: bool = False,
        qStand: Optional[list[Quaternion]] = None,
        hyStand: float = 0.0,
        conn: Optional[np.ndarray] = None,
    ) -> ContinuousMountingCalibrator.SolveOutcome:
        return self.SolveOutcome(
            valid=False,
            standLocked=standLocked,
            qRawStand=(
                list(qStand)
                if qStand is not None
                else [Quaternion.IDENTITY] * self.NUM_TRACKERS
            ),
            hmdYawStandRad=hyStand,
            phiRad=np.zeros(self.NUM_TRACKERS, dtype=np.float64),
            peakTiltDeg=np.zeros(self.NUM_TRACKERS, dtype=np.float64),
            planarity=np.zeros(self.NUM_TRACKERS, dtype=np.float64),
            confident=np.zeros(self.NUM_TRACKERS, dtype=np.bool_),
            connected=(
                conn.copy()
                if conn is not None
                else np.zeros(self.NUM_TRACKERS, dtype=np.bool_)
            ),
            mermaidRefined=False,
            mermaidDeltaDeg=np.zeros(self.NUM_TRACKERS, dtype=np.float64),
            walkFwdSamples=0,
            result=res,
        )

    def stopAndSolve(
        self,
        uNomPriors: Optional[Sequence[np.ndarray]] = None,
        usingLearnedU: bool = False,
        headShift: float = DEFAULT_HEAD_SHIFT_M,
        neckLength: float = DEFAULT_NECK_LENGTH_M,
        shouldersWidth: float = DEFAULT_SHOULDERS_WIDTH_M,
        shouldersDistance: float = DEFAULT_SHOULDERS_DISTANCE_M,
        upperArmLength: float = DEFAULT_UPPER_ARM_LEN_M,
        lowerArmLength: float = DEFAULT_LOWER_ARM_LEN_M,
        upperChestLen: float = DEFAULT_UPPER_CHEST_LEN_M,
        chestLen: float = DEFAULT_CHEST_LEN_M,
        waistLen: float = DEFAULT_WAIST_LEN_M,
        hipLen: float = DEFAULT_HIP_LEN_M,
        upperLegLen: float = DEFAULT_UPPER_LEG_LEN_M,
        lowerLegLen: float = DEFAULT_LOWER_LEG_LEN_M,
        hipsWidth: float = DEFAULT_HIPS_WIDTH_M,
    ) -> ContinuousMountingCalibrator.SolveOutcome:
        """Stop capture, run full solve, clear all capture buffers, return ``SolveOutcome`` (L4707-4809)."""
        with self._lock:
            if self._state == self.State.IDLE:
                if self._last_outcome is not None:
                    return self._last_outcome
                res = (
                    self._last_result
                    if self._last_result is not None
                    else self.MountingResult(0, 0, [], False, "Auto-Mount is not active")
                )
                return self._invalid_outcome_instance(res)

            was_locked = self._stand_locked
            n_cap = int(self._cap_buf.count)
            t_arr = self._cap_buf.tSec
            conn_arr = self._cap_buf.connMask
            q_raw_arr = self._cap_buf.qRaw
            a_raw_arr = self._cap_buf.aRaw
            hmd_pos_arr = self._cap_buf.hmdPos
            hmd_rot_arr = self._cap_buf.hmdRot
            has_hand_l_arr = self._cap_buf.hasHandL
            hand_pos_l_arr = self._cap_buf.handPosL
            has_hand_r_arr = self._cap_buf.hasHandR
            hand_pos_r_arr = self._cap_buf.handPosR

            r_stand_copy = self._r_stand_mats.copy()
            q_stand_copy = list(self._q_raw_stand)
            hy_stand = self._hmd_yaw_stand_rad
            y_stand = self._y_stand_m
            conn_copy = self._connected_flags.copy()
            arms_copy = list(self._arms_mode_per_tracker)

            # Immediately release buffer references and return to IDLE
            self._clear_capture_buffers()
            self._state = self.State.IDLE
            self._stand_locked = False
            self._last_elapsed_sec = 0.0
            self._capture_helper.resetTiming()

            total_connected = int(np.count_nonzero(conn_copy))
            if (
                (not was_locked)
                or n_cap < 3
                or t_arr is None
                or conn_arr is None
                or q_raw_arr is None
                or a_raw_arr is None
                or hmd_pos_arr is None
                or hmd_rot_arr is None
                or total_connected == 0
            ):
                skipped = [
                    self.BODY_PARTS[k]
                    for k in range(self.NUM_TRACKERS)
                    if bool(conn_copy[k])
                ]
                res = self.MountingResult(
                    appliedCount=0,
                    totalCount=total_connected,
                    skippedParts=skipped,
                    mermaidRefined=False,
                    summary=(
                        "Stand pose not locked"
                        if not was_locked
                        else "Not enough squat frames captured"
                    ),
                )
                self._last_result = res
                self._reset_live_telemetry()
                outcome = self._invalid_outcome_instance(
                    res, was_locked, q_stand_copy, hy_stand, conn_copy
                )
                self._last_outcome = outcome
                return outcome

            outcome = self._solve_from_captured_arrays(
                n=n_cap,
                tArr=t_arr,
                connMask=conn_arr,
                qRawFloat=q_raw_arr,
                aRawFloat=a_raw_arr,
                hmdPosFloat=hmd_pos_arr,
                hmdRotFloat=hmd_rot_arr,
                rStandCopy=r_stand_copy,
                qStandCopy=q_stand_copy,
                hyStand=hy_stand,
                yStand=y_stand,
                connCopy=conn_copy,
                armsCopy=arms_copy,
                hasHandL=has_hand_l_arr,
                handPosL=hand_pos_l_arr,
                hasHandR=has_hand_r_arr,
                handPosR=hand_pos_r_arr,
                uNomPriors=uNomPriors,
                usingLearnedU=usingLearnedU,
                torsoAndArmBoutFallback=False,
                headShift=headShift,
                neckLength=neckLength,
                shouldersWidth=shouldersWidth,
                shouldersDistance=shouldersDistance,
                upperArmLength=upperArmLength,
                lowerArmLength=lowerArmLength,
                upperChestLen=upperChestLen,
                chestLen=chestLen,
                waistLen=waistLen,
                hipLen=hipLen,
                upperLegLen=upperLegLen,
                lowerLegLen=lowerLegLen,
                hipsWidth=hipsWidth,
                computeStrapWarmStart=True,
            )
            self._last_result = outcome.result
            self._last_outcome = outcome
            self._reset_live_telemetry()
            return outcome

    def stopAndApply(
        self,
        skeleton: HumanSkeleton,
        trackerPositionEstimator: Any = None,
    ) -> ContinuousMountingCalibrator.SolveOutcome:
        """Stop capture, solve mounting, apply to ``skeleton``, and warm-start OTPE (L4818-4899)."""
        with self._lock:
            if self._state == self.State.IDLE:
                if self._last_outcome is not None:
                    return self._last_outcome
                res = (
                    self._last_result
                    if self._last_result is not None
                    else self.MountingResult(0, 0, [], False, "Auto-Mount is not active")
                )
                return self._invalid_outcome_instance(res)

            hpm = skeleton.humanPoseManager
            head_shift = float(hpm.getOffset(SkeletonConfigOffsets.HEAD))
            neck_length = float(hpm.getOffset(SkeletonConfigOffsets.NECK))
            shoulders_width = float(hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH))
            shoulders_distance = float(
                hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE)
            )
            upper_arm_length = float(hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM))
            lower_arm_length = float(hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM))
            upper_chest_len = float(hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST))
            chest_len = float(hpm.getOffset(SkeletonConfigOffsets.CHEST))
            waist_len = float(hpm.getOffset(SkeletonConfigOffsets.WAIST))
            hip_len = float(hpm.getOffset(SkeletonConfigOffsets.HIP))
            upper_leg_len = float(hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG))
            lower_leg_len = float(hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG))
            hips_width = float(hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH))

            self._expected_body_height_m = self.computeExpectedStandingBodyHeightM(
                neckLength=neck_length,
                upperChestLen=upper_chest_len,
                chestLen=chest_len,
                waistLen=waist_len,
                hipLen=hip_len,
                upperLegLen=upper_leg_len,
                lowerLegLen=lower_leg_len,
            )

            num_edges = int(OnlineTrackerPositionEstimator.NUM_EDGES)
            learned_leg_count = 0
            u_nom: list[np.ndarray] = []
            for e in range(num_edges):
                dst = np.zeros(6, dtype=np.float64)
                if trackerPositionEstimator is not None:
                    use_learned = (2 <= e <= 5) and (
                        bool(trackerPositionEstimator.isEdgeGreen(e))
                        or bool(trackerPositionEstimator.warmStarted)
                    )
                    if use_learned:
                        trackerPositionEstimator.copyEdgeU(e, dst)
                        learned_leg_count += 1
                    else:
                        trackerPositionEstimator.copyEdgePrior(e, dst)
                else:
                    self.defaultLegPrior(e, dst)
                u_nom.append(dst)

            outcome = self.stopAndSolve(
                uNomPriors=u_nom,
                usingLearnedU=(learned_leg_count == 4),
                headShift=head_shift,
                neckLength=neck_length,
                shouldersWidth=shoulders_width,
                shouldersDistance=shoulders_distance,
                upperArmLength=upper_arm_length,
                lowerArmLength=lower_arm_length,
                upperChestLen=upper_chest_len,
                chestLen=chest_len,
                waistLen=waist_len,
                hipLen=hip_len,
                upperLegLen=upper_leg_len,
                lowerLegLen=lower_leg_len,
                hipsWidth=hips_width,
            )
            if not outcome.valid:
                logger.info("[ContinuousMount] Stop: %s", outcome.result.summary)
                return outcome

            actually_applied = self.applyOutcomeToSkeleton(
                outcome, skeleton, "ContinuousAutoMount"
            )
            warm_start = outcome.solvedStrapWarmStart
            if warm_start is not None and trackerPositionEstimator is not None:
                trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
                trackerPositionEstimator.loadWarmStartDoubleArrays(warm_start)
                trackerPositionEstimator.captureCurrentMountRotFix(skeleton)
            logger.info(
                "[ContinuousMount] %s (actuallyApplied=%d, walkFwd=%d, mermaid=%s)",
                outcome.result.summary,
                actually_applied,
                outcome.walkFwdSamples,
                outcome.mermaidRefined,
            )
            return outcome

    def snapshot(self) -> ContinuousMountingCalibrator.MountingSnapshot:
        with self._lock:
            per_list: list[ContinuousMountingCalibrator.TrackerMountStatus] = []
            conn_count = 0
            conf_count = 0
            for k in range(self.NUM_TRACKERS):
                if not bool(self._connected_flags[k]):
                    continue
                conn_count += 1
                if bool(self._live_confident[k]):
                    conf_count += 1
                per_list.append(
                    self.TrackerMountStatus(
                        bodyPart=self.BODY_PARTS[k],
                        peakTiltDeg=self._round1(float(self._live_peak_tilt_deg[k])),
                        planarity=self._round1(float(self._live_planarity[k])),
                        confident=bool(self._live_confident[k]),
                    )
                )
            return self.MountingSnapshot(
                state=self._state.name,
                elapsedSec=self._round2(self._last_elapsed_sec),
                standLocked=self._stand_locked,
                squatPeakDeg=self._round1(self._squat_peak_deg),
                walkFwdSamples=self._live_walk_fwd_samples,
                confidentCount=conf_count,
                totalConnected=conn_count,
                perTracker=per_list,
                lastResult=self._last_result,
            )

    @staticmethod
    def _round1(v: float) -> float:
        return round(v * 10.0) / 10.0

    @staticmethod
    def _round2(v: float) -> float:
        return round(v * 100.0) / 100.0


# Module-level re-exports for ergonomic Python imports
State = ContinuousMountingCalibrator.State
TrackerMountStatus = ContinuousMountingCalibrator.TrackerMountStatus
MountingResult = ContinuousMountingCalibrator.MountingResult
MountingSnapshot = ContinuousMountingCalibrator.MountingSnapshot
SolveOutcome = ContinuousMountingCalibrator.SolveOutcome

__all__ = [
    "ContinuousMountingCalibrator",
    "State",
    "TrackerMountStatus",
    "MountingResult",
    "MountingSnapshot",
    "SolveOutcome",
]
