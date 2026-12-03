"""Unified Full-Rate (160-200 Hz) Zero-Phase Mounting-Invariant Proportions + Joint Mounting Reset +
Guarded 3-DOF Arm Length Estimation (upperArmLength / lowerArmLength).

Exact 1-to-1 Python mirror of:
    SlimeVR-Server/.../tracking/processor/ik/PhysicsProportionsCalibrator.kt (commit 0b6adc1a4)

Key properties:
 1. Captures raw IMU orientations (tracker.getRawRotation() & getAcceleration()), HMD, and
    assigned/unassigned controllers at native packet arrival (up to 200 Hz, 36,000 frames) in
    flat SoA NumPy arrays and runs SmartStand v3.1 + zero-phase 4.0 Hz smoothing.
 2. Completely immune to miscalibrated Guardian/SteamVR floor height offsets (yFloorM):
    solves [L_sp, d_spl, L_th, L_sn, w_hip] from per-bout weighted demeaned 3D foot constancy.
 3. Uses AnalyticalSmoothSpine curved-spine kinematics + floor-offset-invariant FloorDamper
    (1.0 Hz zero-phase smoothed) matching SlimeVR's live curved spine, eliminating deep-bend lift bias.
 4. Uses equal-weight per-bout 0.14 rad 15-D voxel Rep1 deduplication (<= 1.0, zero 1/count
    outlier boost), fixed sumW-normalized Jacobian SVs, Huber-to-Cauchy IRLS, and a zpSVF4
    (4.2 Hz) hip-thigh belly-pinch slip guard (r_svf > 3.5 m/s^2).
 5. Solves guarded 3-DOF [upperArmLength, lowerArmLength, shDist] via pre-ZP despiking, 4.0 Hz
    zero-phase controller filtering, 6-D 0.16 rad Rep1 dedup, Huber->Cauchy IRLS, and strict
    inlier RMS / conditioning gates.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from shark_py.shark.analytical_smooth_spine import AnalyticalSmoothSpine
from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer, IkSkeletonCaptureHelper
from shark_py.shark.ik_math import IkMath
from shark_py.shark.otpe import OnlineTrackerPositionEstimator
from shark_py.slimevr.human_skeleton import (
    HumanPoseManager,
    HumanSkeleton,
    SkeletonConfigOffsets,
)
from shark_py.slimevr.math_quat import Quaternion
from shark_py.slimevr.tracker import ArmsResetModes, Tracker

try:
    from shark_py.shark.ik_heading_manager import IkDefaults  # type: ignore
except ImportError:
    class IkDefaults:  # type: ignore[no-redef]
        """Fallback matching IkDefaults.kt (0b6adc1a4) when ik_heading_manager is not yet on disk."""

        @staticmethod
        def isTrackerLive(t: Optional[Tracker]) -> bool:
            return t is not None and bool(t.status.sendData)

        @staticmethod
        def isExternal6DofOptical(t: Optional[Tracker]) -> bool:
            return t is not None and bool(getattr(t, "isExternal6DofOpticalFlag", False))

        @staticmethod
        def isPhysicalBodyImuBase(t: Optional[Tracker]) -> bool:
            return t is not None and bool(getattr(t, "isPhysicalBodyImuBaseFlag", True))

        @staticmethod
        def isPhysicalImuWithAccel(t: Optional[Tracker]) -> bool:
            return t is not None and bool(getattr(t, "isPhysicalImuWithAccelFlag", False))

        @staticmethod
        def softPacketAgeMs(tracker: Optional[Tracker]) -> float:
            return float(tracker.softPacketAgeMs()) if tracker is not None else 20.0

        @staticmethod
        def hardPacketAgeMs(tracker: Optional[Tracker]) -> float:
            return float(tracker.hardPacketAgeMs()) if tracker is not None else 50.0


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _kotlin_round_to_int(x: float) -> int:
    """Exact match for Kotlin Double.roundToInt() (Math.round: half toward +infinity)."""
    return int(math.floor(x + 0.5))


def _quat_xyzw_to_mat3_batch(q_xyzw: np.ndarray) -> np.ndarray:
    """Vectorized batch conversion of (N, 4) xyzw quaternions to (N, 3, 3) rotation matrices.

    # Replaces per-frame IkMath.quatToMat3 loop -> vectorized NumPy fp64
    Matches IkMath.kt:46-80 normalization and degenerate-norm fallback to identity.
    """
    q = np.asarray(q_xyzw, dtype=np.float64)
    n = q.shape[0]
    if n == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)
    qx = q[:, 0]
    qy = q[:, 1]
    qz = q[:, 2]
    qw = q[:, 3]
    norm = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    out = np.zeros((n, 3, 3), dtype=np.float64)
    good = norm >= 1e-12
    if np.any(good):
        inv_n = np.where(good, 1.0 / np.where(good, norm, 1.0), 0.0)
        x = qx * inv_n
        y = qy * inv_n
        z = qz * inv_n
        w = qw * inv_n
        xx = x * x
        yy = y * y
        zz = z * z
        xy = x * y
        xz = x * z
        yz = y * z
        wx = w * x
        wy = w * y
        wz = w * z
        out[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
        out[:, 0, 1] = 2.0 * (xy - wz)
        out[:, 0, 2] = 2.0 * (xz + wy)
        out[:, 1, 0] = 2.0 * (xy + wz)
        out[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
        out[:, 1, 2] = 2.0 * (yz - wx)
        out[:, 2, 0] = 2.0 * (xz - wy)
        out[:, 2, 1] = 2.0 * (yz + wx)
        out[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    if not np.all(good):
        bad = ~good
        out[bad, :, :] = 0.0
        out[bad, 0, 0] = 1.0
        out[bad, 1, 1] = 1.0
        out[bad, 2, 2] = 1.0
    return out


def _mat3_to_quat_batch(mats: np.ndarray) -> np.ndarray:
    """Vectorized batch conversion of (N, 3, 3) rotation matrices to (N, 4) wxyz unit quaternions.

    # Replaces per-frame IkMath.mat3ToQuat loop -> vectorized NumPy fp64
    Matches Shepperd's branch selection in IkMath.mat3ToQuat.
    """
    m = np.asarray(mats, dtype=np.float64)
    n = m.shape[0]
    q = np.zeros((n, 4), dtype=np.float64)
    if n == 0:
        return q
    m00 = m[:, 0, 0]
    m01 = m[:, 0, 1]
    m02 = m[:, 0, 2]
    m10 = m[:, 1, 0]
    m11 = m[:, 1, 1]
    m12 = m[:, 1, 2]
    m20 = m[:, 2, 0]
    m21 = m[:, 2, 1]
    m22 = m[:, 2, 2]
    tr = m00 + m11 + m22

    b0 = tr > 0.0
    b1 = (~b0) & (m00 > m11) & (m00 > m22)
    b2 = (~b0) & (~b1) & (m11 > m22)
    b3 = (~b0) & (~b1) & (~b2)

    if np.any(b0):
        s = np.sqrt(np.maximum(1e-18, tr[b0] + 1.0)) * 2.0
        q[b0, 0] = 0.25 * s
        q[b0, 1] = (m21[b0] - m12[b0]) / s
        q[b0, 2] = (m02[b0] - m20[b0]) / s
        q[b0, 3] = (m10[b0] - m01[b0]) / s
    if np.any(b1):
        s = np.sqrt(np.maximum(1e-18, 1.0 + m00[b1] - m11[b1] - m22[b1])) * 2.0
        q[b1, 0] = (m21[b1] - m12[b1]) / s
        q[b1, 1] = 0.25 * s
        q[b1, 2] = (m01[b1] + m10[b1]) / s
        q[b1, 3] = (m02[b1] + m20[b1]) / s
    if np.any(b2):
        s = np.sqrt(np.maximum(1e-18, 1.0 + m11[b2] - m00[b2] - m22[b2])) * 2.0
        q[b2, 0] = (m02[b2] - m20[b2]) / s
        q[b2, 1] = (m01[b2] + m10[b2]) / s
        q[b2, 2] = 0.25 * s
        q[b2, 3] = (m12[b2] + m21[b2]) / s
    if np.any(b3):
        s = np.sqrt(np.maximum(1e-18, 1.0 + m22[b3] - m00[b3] - m11[b3])) * 2.0
        q[b3, 0] = (m10[b3] - m01[b3]) / s
        q[b3, 1] = (m02[b3] + m20[b3]) / s
        q[b3, 2] = (m12[b3] + m21[b3]) / s
        q[b3, 3] = 0.25 * s

    norms = np.linalg.norm(q, axis=1, keepdims=True)
    good = norms[:, 0] >= 1e-12
    q[good] /= norms[good]
    q[~good] = (1.0, 0.0, 0.0, 0.0)
    return q


class ProportionsStatus(Enum):
    RAW_DEFAULT = "RAW_DEFAULT"
    HEIGHT_SCALED_ONLY = "HEIGHT_SCALED_ONLY"
    CALIBRATED = "CALIBRATED"


class CaptureState(Enum):
    IDLE = "IDLE"
    CAPTURING = "CAPTURING"
    SOLVED = "SOLVED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class DetectorResult:
    status: ProportionsStatus
    maxDiffRawCm: float
    maxDiffScaledCm: float
    currentHeightCm: float


@dataclass(frozen=True)
class OffsetDiff:
    key: str
    oldCm: float
    proposedCm: float
    deltaCm: float


@dataclass(frozen=True)
class CalibrationProposal:
    ok: bool
    message: str
    hmdHeightCm: float
    eyeHeightCm: float
    estimatedFullHeightCm: float
    footSlideOldCm: float
    footSlideNewCm: float
    headTurnFrames: int
    squatBendFrames: int
    mountingAvailable: bool
    mountingAppliedCount: int
    mountingTotalCount: int
    mountingSkippedParts: List[str]
    mountingMermaidRefined: bool
    mountingSummary: str
    armsSolved: bool
    armFrames: int
    armSphereRmsCm: float
    armSummary: str
    floorMismatchDetected: bool
    estimatedFloorOffsetCm: float
    diffs: List[OffsetDiff]
    proposedMeters: Dict[SkeletonConfigOffsets, float]
    solvedStrapWarmStart: Optional[Dict[str, np.ndarray]] = None
    swapCandidates: List[Any] = field(default_factory=list)
    swapSnrLr: float = 0.0
    swapLrConfident: bool = False


@dataclass(frozen=True)
class CalibratorSnapshot:
    status: str
    captureState: str
    maxDiffRawCm: float
    maxDiffScaledCm: float
    currentHeightCm: float
    eyeHeightCm: float
    estimatedFullHeightCm: float
    elapsedSec: float
    frameCount: int
    headTurnFrames: int
    squatBendFrames: int
    readyToSolve: bool
    proposal: Optional[CalibrationProposal]
    errorMessage: Optional[str]


@dataclass(frozen=True)
class _PlantedSegment:
    side: int
    startIdx: int
    endIdx: int  # exclusive


@dataclass(frozen=True)
class _SegObs:
    side: int
    indices: np.ndarray  # int32/int64
    weights: np.ndarray  # float64


@dataclass(frozen=True)
class _ArmSideData:
    indices: np.ndarray  # int64 (m,)
    hpFilt: np.ndarray  # float64 (m * 3,)
    hrFilt: np.ndarray  # float64 (m * 9,)
    pSh0: np.ndarray  # float64 (m * 3,)
    rChY: np.ndarray  # float64 (m * 3,)
    rUaY: np.ndarray  # float64 (m * 3,)
    needReset: np.ndarray  # bool (m,)
    handRotUsable: bool


@dataclass(frozen=True)
class _ArmSolveResult:
    ok: bool
    uaCm: float
    laCm: float
    shDistCm: float
    shWidthCm: float
    rmsCm: float
    usedFrames: int
    summary: str


@dataclass(frozen=True)
class _LowerBodyStageResult:
    lChTot: float
    lWa: float
    newUch: float
    newCh: float
    lTh: float
    lSn: float
    wHip: float
    solvedEyeHeightM: float
    solvedEyeHeightCm: float
    estimatedFullHeightCm: float
    floorMismatchDetected: bool
    floorOffsetFromEyeM: float
    hmdHeightCm: float
    slideOldCm: float
    slideNewCm: float
    sv3p2: float
    bendsOnly: bool


@dataclass(frozen=True)
class _CoreSolveOutcome:
    proposal: CalibrationProposal
    mountOutcome: Optional[Any]


@dataclass(frozen=True)
class _ArmCandidate:
    lua: float
    lla: float
    sd: float
    rmsInCm: float
    svOkCond: float
    obsCount: int
    bentCount: int
    flexOk: bool


class PhysicsProportionsCalibrator:
    """Exact 1-to-1 Python mirror of Kotlin PhysicsProportionsCalibrator (commit 0b6adc1a4)."""

    # Nested type aliases matching Kotlin scoping (PhysicsProportionsCalibrator.ProportionsStatus, etc.)
    ProportionsStatus = ProportionsStatus
    CaptureState = CaptureState
    DetectorResult = DetectorResult
    OffsetDiff = OffsetDiff
    CalibrationProposal = CalibrationProposal
    CalibratorSnapshot = CalibratorSnapshot

    DEFAULT_HEIGHT_M: float = 1.58  # 0.10 + 0.16 + 0.16 + 0.20 + 0.04 + 0.42 + 0.50
    EYE_HEIGHT_TO_FULL_RATIO: float = 0.936
    INITIAL_CAP: int = 2048
    MAX_FRAMES: int = IkCaptureBuffer.DEFAULT_MAX_FRAMES
    MIN_SAMPLE_INTERVAL_NS: int = 5_000_000  # 200 Hz cap
    HEARTBEAT_INTERVAL_NS: int = 40_000_000  # 25 Hz heartbeat
    SAMPLE_INTERVAL_NS: int = MIN_SAMPLE_INTERVAL_NS

    NUM_TRACKERS: int = ContinuousMountingCalibrator.NUM_TRACKERS
    RAD_TO_DEG: float = 180.0 / math.pi
    STALE_IMU_NS: int = 100_000_000  # 100 ms
    MAX_BOUT_DUR_S: float = 18.0
    POSE_DIV_BIN_RAD: float = 0.14
    ARM_DIV_BIN_RAD: float = 0.16
    ORIENT_FILT_FC_HZ: float = 4.0
    SVF_FC_HZ: float = 4.2
    SVF_EDGE_TRIM_S: float = 0.35
    GAP_RESET_SEC: float = 0.15
    SLIP_SNAP_THRESH_MPS2: float = 3.5
    FLOOR_DAMPER_FC_HZ: float = 1.0
    HN_MIN_TOTAL_DUR_S: float = 3.0
    HN_MIN_DY_EXC: float = 0.05
    DEFAULT_CHEST_SPINE_FRAC: float = 0.32 / 0.52

    SCALABLE_KEYS: Tuple[SkeletonConfigOffsets, ...] = (
        SkeletonConfigOffsets.NECK,
        SkeletonConfigOffsets.UPPER_CHEST,
        SkeletonConfigOffsets.CHEST,
        SkeletonConfigOffsets.WAIST,
        SkeletonConfigOffsets.HIP,
        SkeletonConfigOffsets.UPPER_LEG,
        SkeletonConfigOffsets.LOWER_LEG,
        SkeletonConfigOffsets.UPPER_ARM,
        SkeletonConfigOffsets.LOWER_ARM,
    )

    FIXED_KEYS: Tuple[SkeletonConfigOffsets, ...] = (
        SkeletonConfigOffsets.HEAD,
        SkeletonConfigOffsets.HIPS_WIDTH,
        SkeletonConfigOffsets.SHOULDERS_WIDTH,
        SkeletonConfigOffsets.SHOULDERS_DISTANCE,
    )

    @classmethod
    def detectStatus(cls, hpm: HumanPoseManager) -> DetectorResult:
        heightM = (
            float(hpm.getOffset(SkeletonConfigOffsets.NECK))
            + float(hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST))
            + float(hpm.getOffset(SkeletonConfigOffsets.CHEST))
            + float(hpm.getOffset(SkeletonConfigOffsets.WAIST))
            + float(hpm.getOffset(SkeletonConfigOffsets.HIP))
            + float(hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG))
            + float(hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG))
        )
        scale = (heightM / cls.DEFAULT_HEIGHT_M) if cls.DEFAULT_HEIGHT_M > 0.1 else 1.0

        maxRawCm = 0.0
        maxScaledCm = 0.0
        for k in cls.SCALABLE_KEYS:
            v = float(hpm.getOffset(k))
            d = float(k.defaultValue)
            maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
            maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
        for k in cls.FIXED_KEYS:
            v = float(hpm.getOffset(k))
            d = float(k.defaultValue)
            maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
            maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)

        if maxRawCm < 0.3:
            status = ProportionsStatus.RAW_DEFAULT
        elif maxScaledCm < 0.8:
            status = ProportionsStatus.HEIGHT_SCALED_ONLY
        else:
            status = ProportionsStatus.CALIBRATED
        return DetectorResult(
            status=status,
            maxDiffRawCm=maxRawCm,
            maxDiffScaledCm=maxScaledCm,
            currentHeightCm=heightM * 100.0,
        )

    @classmethod
    def detectStatusFromMap(cls, offsets: Mapping[SkeletonConfigOffsets, float]) -> DetectorResult:
        def _get(k: SkeletonConfigOffsets) -> float:
            val = offsets.get(k)
            return float(val) if val is not None else float(k.defaultValue)

        heightM = (
            _get(SkeletonConfigOffsets.NECK)
            + _get(SkeletonConfigOffsets.UPPER_CHEST)
            + _get(SkeletonConfigOffsets.CHEST)
            + _get(SkeletonConfigOffsets.WAIST)
            + _get(SkeletonConfigOffsets.HIP)
            + _get(SkeletonConfigOffsets.UPPER_LEG)
            + _get(SkeletonConfigOffsets.LOWER_LEG)
        )
        scale = (heightM / cls.DEFAULT_HEIGHT_M) if cls.DEFAULT_HEIGHT_M > 0.1 else 1.0

        maxRawCm = 0.0
        maxScaledCm = 0.0
        for k in cls.SCALABLE_KEYS:
            v = _get(k)
            d = float(k.defaultValue)
            maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
            maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
        for k in cls.FIXED_KEYS:
            v = _get(k)
            d = float(k.defaultValue)
            maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
            maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)

        if maxRawCm < 0.3:
            status = ProportionsStatus.RAW_DEFAULT
        elif maxScaledCm < 0.8:
            status = ProportionsStatus.HEIGHT_SCALED_ONLY
        else:
            status = ProportionsStatus.CALIBRATED
        return DetectorResult(
            status=status,
            maxDiffRawCm=maxRawCm,
            maxDiffScaledCm=maxScaledCm,
            currentHeightCm=heightM * 100.0,
        )

    @classmethod
    def estimateFloorCorrectedHeightScale(cls, phYStand: float, yFloorM: float = 0.0) -> float:
        """Computes default-proportion height scale from standing HMD height after subtracting yFloorM."""
        measuredAboveFloorM = float(phYStand) - float(yFloorM)
        if cls.DEFAULT_HEIGHT_M > 0.1 and measuredAboveFloorM > 0.1:
            return measuredAboveFloorM / cls.DEFAULT_HEIGHT_M
        return 1.0

    @staticmethod
    def _is_non_identity_quat(q: Quaternion) -> bool:
        return (
            abs(float(q.x)) > 1e-4
            or abs(float(q.y)) > 1e-4
            or abs(float(q.z)) > 1e-4
            or abs(abs(float(q.w)) - 1.0) > 1e-4
        )

    @staticmethod
    def _smoothstep01(x: float) -> float:
        t = _clamp(float(x), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    @staticmethod
    def _sym_gram_singular_values_desc(gram: np.ndarray, dim: int, totalWeight: float) -> np.ndarray:
        """Compute descending singular values of symmetric Gram matrix normalized by totalWeight.

        # Replaces IkMath.cyclicJacobiSymmetric -> numpy.linalg.eigh on symmetrized Gram matrix
        """
        denom = max(1e-6, float(totalWeight))
        mat = np.asarray(gram, dtype=np.float64).reshape((dim, dim)) / denom
        mat = 0.5 * (mat + mat.T)
        if not np.all(np.isfinite(mat)):
            return np.zeros(dim, dtype=np.float64)
        try:
            eigs = np.linalg.eigvalsh(mat)[::-1]
        except np.linalg.LinAlgError:
            return np.zeros(dim, dtype=np.float64)
        return np.sqrt(np.maximum(0.0, eigs))

    @staticmethod
    def solveSymmetricLinearSystem(
        aFlat: np.ndarray,
        b: np.ndarray,
        dim: int,
        xOut: np.ndarray,
    ) -> bool:
        """Solve dim x dim linear system A x = b into xOut.

        # Replaces IkMath.solveLinearSystem -> numpy.linalg.solve with finiteness guard
        """
        mat = np.asarray(aFlat, dtype=np.float64).reshape((dim, dim))
        rhs = np.asarray(b, dtype=np.float64)[:dim]
        if not (np.all(np.isfinite(mat)) and np.all(np.isfinite(rhs))):
            return False
        try:
            sol = np.linalg.solve(mat, rhs)
        except np.linalg.LinAlgError:
            return False
        if not np.all(np.isfinite(sol)):
            return False
        xOut[:dim] = sol
        return True

    @staticmethod
    def _eval_quad_obj_5d(hFlat: np.ndarray, g0: np.ndarray, d: np.ndarray) -> float:
        qVal = 0.0
        for p in range(5):
            hd = 0.0
            rowOff = p * 5
            for q in range(5):
                hd += float(hFlat[rowOff + q]) * float(d[q])
            qVal += float(d[p]) * (float(g0[p]) + 0.5 * hd)
        return qVal

    @staticmethod
    def _active_face_key_5d(
        active: np.ndarray,
        d: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> int:
        key = 0
        for p in range(5):
            if not bool(active[p]):
                digit = 0
            elif float(d[p]) <= 0.5 * (float(lo[p]) + float(hi[p])):
                digit = 1
            else:
                digit = 2
            key = key * 3 + digit
        return key

    @staticmethod
    def _kkt_violation_5d(
        hFlat: np.ndarray,
        g0: np.ndarray,
        d: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> float:
        maxViol = 0.0
        for p in range(5):
            if float(lo[p]) >= float(hi[p]) - 1e-12:
                continue
            g = float(g0[p])
            rowOff = p * 5
            for q in range(5):
                g += float(hFlat[rowOff + q]) * float(d[q])
            dp = float(d[p])
            if dp <= float(lo[p]) + 1e-11:
                v = max(0.0, -g)
            elif dp >= float(hi[p]) - 1e-11:
                v = max(0.0, g)
            else:
                v = abs(g)
            if v > maxViol:
                maxViol = v
        return maxViol

    @staticmethod
    def _projected_cauchy_step_5d(
        hFlat: np.ndarray,
        g0: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        d: np.ndarray,
        dirScratch: np.ndarray,
    ) -> None:
        for p in range(5):
            g = float(g0[p])
            rowOff = p * 5
            for q in range(5):
                g += float(hFlat[rowOff + q]) * float(d[q])
            lp = float(lo[p])
            hp = float(hi[p])
            dp = float(d[p])
            if lp >= hp - 1e-12 or (dp <= lp + 1e-15 and g >= 0.0) or (dp >= hp - 1e-15 and g <= 0.0):
                dirScratch[p] = 0.0
            else:
                dirScratch[p] = -g

        for _seg in range(5):
            dtMax = math.inf
            anyMoving = False
            for p in range(5):
                vp = float(dirScratch[p])
                if vp < -1e-15:
                    anyMoving = True
                    bp = max(0.0, (float(lo[p]) - float(d[p])) / vp)
                    if bp < dtMax:
                        dtMax = bp
                elif vp > 1e-15:
                    anyMoving = True
                    bp = max(0.0, (float(hi[p]) - float(d[p])) / vp)
                    if bp < dtMax:
                        dtMax = bp
            if not anyMoving:
                break
            slope = 0.0
            curv = 0.0
            for p in range(5):
                g = float(g0[p])
                hv = 0.0
                rowOff = p * 5
                for q in range(5):
                    hPq = float(hFlat[rowOff + q])
                    g += hPq * float(d[q])
                    hv += hPq * float(dirScratch[q])
                vp = float(dirScratch[p])
                slope += g * vp
                curv += vp * hv
            if slope >= 0.0:
                break
            dtOpt = (-slope / curv) if curv > 0.0 else dtMax
            if math.isfinite(dtOpt) and dtOpt < dtMax:
                for p in range(5):
                    vp = float(dirScratch[p])
                    if vp != 0.0:
                        d[p] = _clamp(float(d[p]) + dtOpt * vp, float(lo[p]), float(hi[p]))
                break
            if not math.isfinite(dtMax):
                break
            for p in range(5):
                vp = float(dirScratch[p])
                if vp < -1e-15:
                    bp = max(0.0, (float(lo[p]) - float(d[p])) / vp)
                    if bp <= dtMax + 1e-15:
                        d[p] = float(lo[p])
                        dirScratch[p] = 0.0
                    else:
                        d[p] = _clamp(float(d[p]) + dtMax * vp, float(lo[p]), float(hi[p]))
                elif vp > 1e-15:
                    bp = max(0.0, (float(hi[p]) - float(d[p])) / vp)
                    if bp <= dtMax + 1e-15:
                        d[p] = float(hi[p])
                        dirScratch[p] = 0.0
                    else:
                        d[p] = _clamp(float(d[p]) + dtMax * vp, float(lo[p]), float(hi[p]))

    @classmethod
    def solveBoxQp5D(
        cls,
        hFlat: np.ndarray,
        g0: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        dOut: np.ndarray,
        active: Optional[np.ndarray] = None,
        gRem: Optional[np.ndarray] = None,
        hSub: Optional[np.ndarray] = None,
        gSub: Optional[np.ndarray] = None,
        delta: Optional[np.ndarray] = None,
        visitedQ: Optional[np.ndarray] = None,
        cauchyDir: Optional[np.ndarray] = None,
    ) -> bool:
        """Solves the 5-D box-constrained QP min_{lo <= d <= hi} 0.5 * d^T H d + g0^T d
        starting from d = 0 via active-set with anti-cycling and projected-Cauchy fallback.
        Preserves exact Kotlin active-set control flow for bit parity (PhysicsProportionsCalibrator.kt:447-687).
        """
        if active is None:
            active = np.zeros(5, dtype=np.bool_)
        if gRem is None:
            gRem = np.zeros(5, dtype=np.float64)
        if hSub is None:
            hSub = np.zeros(25, dtype=np.float64)
        if gSub is None:
            gSub = np.zeros(5, dtype=np.float64)
        if delta is None:
            delta = np.zeros(5, dtype=np.float64)
        if visitedQ is None:
            visitedQ = np.full(243, math.inf, dtype=np.float64)
        if cauchyDir is None:
            cauchyDir = np.zeros(5, dtype=np.float64)

        hDiagMax = 1.0
        g0AbsMax = 0.0
        maxSpan = 0.04
        for p in range(5):
            dVal = abs(float(hFlat[p * 5 + p]))
            if dVal > hDiagMax:
                hDiagMax = dVal
            gVal = abs(float(g0[p]))
            if gVal > g0AbsMax:
                g0AbsMax = gVal
            span = float(hi[p]) - float(lo[p])
            if span > maxSpan:
                maxSpan = span
            if float(lo[p]) >= float(hi[p]) - 1e-12:
                dOut[p] = 0.5 * (float(lo[p]) + float(hi[p]))
            else:
                dOut[p] = _clamp(0.0, float(lo[p]), float(hi[p]))
        gTol = 1e-12 * max(1.0, g0AbsMax + hDiagMax * maxSpan)

        for p in range(5):
            if float(lo[p]) >= float(hi[p]) - 1e-12:
                active[p] = True
            else:
                active[p] = (
                    (float(dOut[p]) <= float(lo[p]) + 1e-12 and float(g0[p]) > gTol)
                    or (float(dOut[p]) >= float(hi[p]) - 1e-12 and float(g0[p]) < -gTol)
                )

        visitedQ.fill(math.inf)
        visitedQ[cls._active_face_key_5d(active, dOut, lo, hi)] = cls._eval_quad_obj_5d(hFlat, g0, dOut)

        converged = False
        for _inner in range(16):
            anyFree = False
            for p in range(5):
                g = float(g0[p])
                rowOff = p * 5
                for q in range(5):
                    g += float(hFlat[rowOff + q]) * float(dOut[q])
                gRem[p] = g
                if not bool(active[p]):
                    anyFree = True

            if not anyFree:
                bestDrop = -1
                bestViol = gTol
                for p in range(5):
                    if float(lo[p]) >= float(hi[p]) - 1e-12:
                        continue
                    vLo = -float(gRem[p]) if (float(dOut[p]) <= float(lo[p]) + 1e-11 and float(gRem[p]) < -bestViol) else 0.0
                    vHi = float(gRem[p]) if (float(dOut[p]) >= float(hi[p]) - 1e-11 and float(gRem[p]) > bestViol) else 0.0
                    v = max(vLo, vHi)
                    if v > bestViol:
                        bestViol = v
                        bestDrop = p
                if bestDrop >= 0:
                    active[bestDrop] = False
                    key = cls._active_face_key_5d(active, dOut, lo, hi)
                    qNow = cls._eval_quad_obj_5d(hFlat, g0, dOut)
                    if qNow >= float(visitedQ[key]) - 1e-13 * max(1.0, abs(qNow)):
                        break
                    visitedQ[key] = qNow
                else:
                    converged = True
                    break

            for p in range(5):
                rowOff = p * 5
                if bool(active[p]):
                    for q in range(5):
                        hSub[rowOff + q] = 0.0
                    hSub[rowOff + p] = 1.0
                    gSub[p] = 0.0
                else:
                    for q in range(5):
                        hSub[rowOff + q] = 0.0 if bool(active[q]) else float(hFlat[rowOff + q])
                    gSub[p] = float(gRem[p])

            if not cls.solveSymmetricLinearSystem(hSub, gSub, 5, delta):
                return False

            alpha = 1.0
            blockingP = -1
            blockingHi = False
            for p in range(5):
                if bool(active[p]):
                    continue
                inc = -float(delta[p])
                if inc < -1e-14:
                    aLim = max(0.0, (float(lo[p]) - float(dOut[p])) / inc)
                    if aLim < alpha:
                        alpha = aLim
                        blockingP = p
                        blockingHi = False
                elif inc > 1e-14:
                    aLim = max(0.0, (float(hi[p]) - float(dOut[p])) / inc)
                    if aLim < alpha:
                        alpha = aLim
                        blockingP = p
                        blockingHi = True

            if blockingP >= 0 and alpha <= 1e-12:
                dOut[blockingP] = float(hi[blockingP]) if blockingHi else float(lo[blockingP])
                active[blockingP] = True
                key = cls._active_face_key_5d(active, dOut, lo, hi)
                qNow = cls._eval_quad_obj_5d(hFlat, g0, dOut)
                if qNow >= float(visitedQ[key]) - 1e-13 * max(1.0, abs(qNow)):
                    break
                visitedQ[key] = qNow
                continue

            alpha = _clamp(alpha, 0.0, 1.0)
            for p in range(5):
                if bool(active[p]):
                    continue
                dOut[p] = _clamp(float(dOut[p]) + alpha * (-float(delta[p])), float(lo[p]), float(hi[p]))

            if blockingP >= 0:
                dOut[blockingP] = float(hi[blockingP]) if blockingHi else float(lo[blockingP])
                active[blockingP] = True
                key = cls._active_face_key_5d(active, dOut, lo, hi)
                qNow = cls._eval_quad_obj_5d(hFlat, g0, dOut)
                if qNow >= float(visitedQ[key]) - 1e-13 * max(1.0, abs(qNow)):
                    break
                visitedQ[key] = qNow
            else:
                bestDrop = -1
                bestViol = gTol
                for p in range(5):
                    if not bool(active[p]) or float(lo[p]) >= float(hi[p]) - 1e-12:
                        continue
                    g = float(g0[p])
                    rowOff = p * 5
                    for q in range(5):
                        g += float(hFlat[rowOff + q]) * float(dOut[q])
                    vLo = -g if (float(dOut[p]) <= float(lo[p]) + 1e-11 and g < -bestViol) else 0.0
                    vHi = g if (float(dOut[p]) >= float(hi[p]) - 1e-11 and g > bestViol) else 0.0
                    v = max(vLo, vHi)
                    if v > bestViol:
                        bestViol = v
                        bestDrop = p
                if bestDrop >= 0:
                    active[bestDrop] = False
                    key = cls._active_face_key_5d(active, dOut, lo, hi)
                    qNow = cls._eval_quad_obj_5d(hFlat, g0, dOut)
                    if qNow >= float(visitedQ[key]) - 1e-13 * max(1.0, abs(qNow)):
                        break
                    visitedQ[key] = qNow
                else:
                    converged = True
                    break

        dMaxAbs = 0.0
        for p in range(5):
            a = abs(float(dOut[p]))
            if a > dMaxAbs:
                dMaxAbs = a

        if not converged or (dMaxAbs == 0.0 and cls._kkt_violation_5d(hFlat, g0, dOut, lo, hi) > gTol):
            for _fb in range(16):
                if cls._kkt_violation_5d(hFlat, g0, dOut, lo, hi) <= gTol:
                    break
                cls._projected_cauchy_step_5d(hFlat, g0, lo, hi, dOut, cauchyDir)
                anyFreeFb = False
                for p in range(5):
                    g = float(g0[p])
                    rowOff = p * 5
                    for q in range(5):
                        g += float(hFlat[rowOff + q]) * float(dOut[q])
                    gRem[p] = g
                    if float(lo[p]) >= float(hi[p]) - 1e-12:
                        active[p] = True
                    elif float(dOut[p]) <= float(lo[p]) + 1e-12 and g > gTol:
                        dOut[p] = float(lo[p])
                        active[p] = True
                    elif float(dOut[p]) >= float(hi[p]) - 1e-12 and g < -gTol:
                        dOut[p] = float(hi[p])
                        active[p] = True
                    else:
                        anyFreeFb = True
                        active[p] = False
                if not anyFreeFb:
                    continue
                for p in range(5):
                    rowOff = p * 5
                    if bool(active[p]):
                        for q in range(5):
                            hSub[rowOff + q] = 0.0
                        hSub[rowOff + p] = 1.0
                        gSub[p] = 0.0
                    else:
                        for q in range(5):
                            hSub[rowOff + q] = 0.0 if bool(active[q]) else float(hFlat[rowOff + q])
                        gSub[p] = float(gRem[p])
                if not cls.solveSymmetricLinearSystem(hSub, gSub, 5, delta):
                    return False
                alphaFb = 1.0
                for p in range(5):
                    if bool(active[p]):
                        continue
                    inc = -float(delta[p])
                    if inc < -1e-14:
                        alphaFb = min(alphaFb, max(0.0, (float(lo[p]) - float(dOut[p])) / inc))
                    elif inc > 1e-14:
                        alphaFb = min(alphaFb, max(0.0, (float(hi[p]) - float(dOut[p])) / inc))
                if alphaFb > 0.0:
                    for p in range(5):
                        if not bool(active[p]):
                            dOut[p] = _clamp(
                                float(dOut[p]) + alphaFb * (-float(delta[p])),
                                float(lo[p]),
                                float(hi[p]),
                            )
        return True

    @classmethod
    def _pack_15d_quantized_key(cls, side: int, rAligned: np.ndarray, i: int) -> int:
        base = i * 81
        key = (side & 1) << 60
        slots = (0, 1, 2, 3 + side, 5 + side)
        shift = 0
        for s in slots:
            sOff = base + s * 9
            for a in range(3):
                v = float(rAligned[sOff + a * 3 + 1])
                q = min(7, max(-7, _kotlin_round_to_int(v / cls.POSE_DIV_BIN_RAD))) + 7
                key |= q << shift
                shift += 4
        return key

    @classmethod
    def _pack_6d_quantized_key(
        cls,
        sideIdx: int,
        uax: float,
        uay: float,
        uaz: float,
        ux: float,
        uy: float,
        uz: float,
    ) -> int:
        key = (sideIdx & 1) << 24
        vals = (uax, uay, uaz, ux, uy, uz)
        for d in range(6):
            q = min(7, max(-7, _kotlin_round_to_int(vals[d] / cls.ARM_DIV_BIN_RAD))) + 7
            key |= q << (d * 4)
        return key

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.capBuf = IkCaptureBuffer(
            kSlots=self.NUM_TRACKERS,
            useBitmasks=True,
            trackFreshMask=True,
            includeHandRotAndReset=True,
            initialCap=self.INITIAL_CAP,
            maxFrames=self.MAX_FRAMES,
        )
        self.captureHelper = IkSkeletonCaptureHelper(self.NUM_TRACKERS)
        self.armsResetModes: List[ArmsResetModes] = [ArmsResetModes.BACK] * self.NUM_TRACKERS

        self.scratchTrackers: List[Optional[Tracker]] = [None] * self.NUM_TRACKERS
        self.liveCurRawMatsFlat = np.zeros(self.NUM_TRACKERS * 9, dtype=np.float64)
        self.livePrevRawMatsFlat = np.zeros(self.NUM_TRACKERS * 9, dtype=np.float64)
        self.liveRawRefMatsFlat = np.zeros(self.NUM_TRACKERS * 9, dtype=np.float64)
        self.liveCurHmdMat = np.zeros(9, dtype=np.float64)
        self.livePrevHmdMat = np.zeros(9, dtype=np.float64)
        self.hasLivePrev: bool = False
        self.hasLiveRawRef: bool = False
        self.prevLiveTSec: float = 0.0

        self.captureState: CaptureState = CaptureState.IDLE
        self.lastProposal: Optional[CalibrationProposal] = None
        self.lastError: Optional[str] = None
        self._pendingMountingOutcome: Optional[Any] = None

        self.startNs: int = 0
        self.liveHeadTurnFrames: int = 0
        self.liveSquatBendFrames: int = 0
        self.directSampleStride: int = 1
        self.directSampleIndex: int = 0

    def _release_capture_frames(self) -> None:
        self.capBuf.release()
        self.captureHelper.resetTiming()
        self.directSampleStride = 1
        self.directSampleIndex = 0
        self.hasLivePrev = False
        self.hasLiveRawRef = False
        self.prevLiveTSec = 0.0

    def startCapture(self) -> None:
        with self._lock:
            self._release_capture_frames()
            self.capBuf.ensureAllocated()
            for k in range(self.NUM_TRACKERS):
                self.armsResetModes[k] = ArmsResetModes.BACK
            self._pendingMountingOutcome = None
            self.lastProposal = None
            self.lastError = None
            self.startNs = 0
            self.liveHeadTurnFrames = 0
            self.liveSquatBendFrames = 0
            self.captureState = CaptureState.CAPTURING

    def cancelCapture(self) -> None:
        with self._lock:
            self._release_capture_frames()
            self._pendingMountingOutcome = None
            self.lastProposal = None
            self.captureState = CaptureState.IDLE
            self.lastError = None

    def captureTickFromSkeleton(
        self,
        skeleton: HumanSkeleton,
        nowNs: Optional[int] = None,
    ) -> None:
        if nowNs is None:
            nowNs = time.monotonic_ns()
        with self._lock:
            if self.captureState != CaptureState.CAPTURING:
                return

            head = skeleton.headTracker
            if head is None or not head.status.sendData or not head.hasPosition or not head.hasRotation:
                return
            hip = skeleton.hipTracker or skeleton.waistTracker
            if hip is None:
                return
            waist = skeleton.waistTracker or hip
            chest = skeleton.chestTracker or skeleton.upperChestTracker
            if chest is None:
                return
            lTh = skeleton.leftUpperLegTracker
            rTh = skeleton.rightUpperLegTracker
            lSh = skeleton.leftLowerLegTracker
            rSh = skeleton.rightLowerLegTracker
            if lTh is None or rTh is None or lSh is None or rSh is None:
                return

            ContinuousMountingCalibrator.fillSkeletonTrackers(skeleton, self.scratchTrackers)
            if not self.captureHelper.isTickReady200Hz(nowNs, self.scratchTrackers, self.NUM_TRACKERS, head):
                return

            self.captureHelper.resolveHands(skeleton, nowNs)
            lHand = self.captureHelper.resolvedHandL
            rHand = self.captureHelper.resolvedHandR
            self.captureHelper.recordTickTimestamps(
                self.scratchTrackers, self.NUM_TRACKERS, head, lHand, rHand, nowNs
            )

            if self.startNs == 0:
                self.startNs = nowNs
            tS = (nowNs - self.startNs) * 1e-9

            qRawScratch = self.captureHelper.scratchQRaw
            aRawScratch = self.captureHelper.scratchARaw
            hmdPosScratch = self.captureHelper.scratchHmdPos3
            hmdRotScratch = self.captureHelper.scratchHmdRot4

            connMask = 0
            freshMask = 0
            fb_map = (hip, waist, chest, lTh, rTh, lSh, rSh, None, None)
            for k in range(self.NUM_TRACKERS):
                tr = self.scratchTrackers[k]
                if tr is not None and tr.status.sendData:
                    connMask |= 1 << k
                    self.armsResetModes[k] = tr.resetsHandler.armsResetMode
                    qr = tr.getRawRotation()
                    qRawScratch[k * 4 + 0] = np.float32(qr.x)
                    qRawScratch[k * 4 + 1] = np.float32(qr.y)
                    qRawScratch[k * 4 + 2] = np.float32(qr.z)
                    qRawScratch[k * 4 + 3] = np.float32(qr.w)
                    isOptical = IkDefaults.isExternal6DofOptical(tr)
                    tickNs = int(getattr(tr, "lastDataTickNs", 0))
                    if isOptical:
                        maxAgeNs = self.STALE_IMU_NS
                    else:
                        maxAgeNs = max(self.STALE_IMU_NS, int(IkDefaults.hardPacketAgeMs(tr) * 1_000_000.0))
                    if tickNs == 0 or (nowNs - tickNs) <= maxAgeNs:
                        freshMask |= 1 << k
                    hasTrustedImuAcc = (
                        not isOptical
                        and IkDefaults.isPhysicalImuWithAccel(tr)
                        and bool(getattr(tr, "accelPolarityTrusted", True))
                    )
                    if hasTrustedImuAcc:
                        acc = tr.getAcceleration()
                        aRawScratch[k * 3 + 0] = np.float32(acc.x)
                        aRawScratch[k * 3 + 1] = np.float32(acc.y)
                        aRawScratch[k * 3 + 2] = np.float32(acc.z)
                    else:
                        aRawScratch[k * 3 + 0] = np.float32(0.0)
                        aRawScratch[k * 3 + 1] = np.float32(0.0)
                        aRawScratch[k * 3 + 2] = np.float32(0.0)
                    IkMath.quatToMat3(qr, self.liveCurRawMatsFlat, k * 9)
                else:
                    qRawScratch[k * 4 + 0] = np.float32(0.0)
                    qRawScratch[k * 4 + 1] = np.float32(0.0)
                    qRawScratch[k * 4 + 2] = np.float32(0.0)
                    qRawScratch[k * 4 + 3] = np.float32(1.0)
                    aRawScratch[k * 3 + 0] = np.float32(0.0)
                    aRawScratch[k * 3 + 1] = np.float32(0.0)
                    aRawScratch[k * 3 + 2] = np.float32(0.0)
                    fb = fb_map[k]
                    if fb is not None and fb.status.sendData:
                        IkMath.quatToMat3(fb.getRawRotation(), self.liveCurRawMatsFlat, k * 9)
                    else:
                        o = k * 9
                        self.liveCurRawMatsFlat[o : o + 9] = 0.0
                        self.liveCurRawMatsFlat[o + 0] = 1.0
                        self.liveCurRawMatsFlat[o + 4] = 1.0
                        self.liveCurRawMatsFlat[o + 8] = 1.0

            ph = head.position
            qh = head.getRotation()
            hmdPosScratch[0] = np.float32(ph.x)
            hmdPosScratch[1] = np.float32(ph.y)
            hmdPosScratch[2] = np.float32(ph.z)
            hmdRotScratch[0] = np.float32(qh.x)
            hmdRotScratch[1] = np.float32(qh.y)
            hmdRotScratch[2] = np.float32(qh.z)
            hmdRotScratch[3] = np.float32(qh.w)
            IkMath.quatToMat3(qh, self.liveCurHmdMat, 0)

            hmL = self.captureHelper.packHand(
                hand=lHand,
                isLeft=True,
                skeleton=skeleton,
                requireFinite=False,
                absentNeedReset=False,
            )
            hmR = self.captureHelper.packHand(
                hand=rHand,
                isLeft=False,
                skeleton=skeleton,
                requireFinite=False,
                absentNeedReset=False,
            )

            if self.capBuf.count >= self.MAX_FRAMES:
                self.capBuf.compactHalfInPlace()
                self.captureHelper.doubleSampleInterval()
            self.capBuf.appendFromHelper(tS, self.captureHelper, connMask, freshMask, hmL, hmR)
            self._update_live_counters(tS)

    def addDirectSampleV2(
        self,
        tS: float,
        connectedMask: int,
        phX: float,
        phY: float,
        phZ: float,
        qH: Quaternion,
        qRaw9x4: np.ndarray,
        aRaw9x3: Optional[np.ndarray] = None,
        freshMask: Optional[int] = None,
        hasHandL: bool = False,
        handPosL: Optional[Sequence[float]] = None,
        qHandL: Quaternion = Quaternion.IDENTITY,
        handRawNeedResetL: bool = True,
        hasHandR: bool = False,
        handPosR: Optional[Sequence[float]] = None,
        qHandR: Quaternion = Quaternion.IDENTITY,
        handRawNeedResetR: bool = True,
        armsMode: ArmsResetModes = ArmsResetModes.BACK,
        hasHandRotL: Optional[bool] = None,
        hasHandRotR: Optional[bool] = None,
    ) -> None:
        """Full v2 direct sample injection with phase-aligned power-of-2 stride compaction."""
        with self._lock:
            if self.captureState != CaptureState.CAPTURING:
                self.captureState = CaptureState.CAPTURING
            seq = self.directSampleIndex
            self.directSampleIndex += 1
            if self.directSampleStride > 1 and (seq & (self.directSampleStride - 1)) != 0:
                return
            self.capBuf.ensureAllocated()
            if self.capBuf.count >= self.MAX_FRAMES:
                self.capBuf.compactHalfInPlace()
                self.directSampleStride = min(1024, self.directSampleStride << 1)
                if (seq & (self.directSampleStride - 1)) != 0:
                    return

            if aRaw9x3 is None:
                aRaw9x3 = np.zeros(self.NUM_TRACKERS * 3, dtype=np.float32)
            if freshMask is None:
                freshMask = connectedMask

            for k in range(self.NUM_TRACKERS):
                if (connectedMask & (1 << k)) != 0:
                    self.armsResetModes[k] = armsMode
                    o = k * 4
                    IkMath.quatToMat3(
                        float(qRaw9x4[o + 0]),
                        float(qRaw9x4[o + 1]),
                        float(qRaw9x4[o + 2]),
                        float(qRaw9x4[o + 3]),
                        self.liveCurRawMatsFlat,
                        k * 9,
                    )
                else:
                    mOff = k * 9
                    self.liveCurRawMatsFlat[mOff : mOff + 9] = 0.0
                    self.liveCurRawMatsFlat[mOff + 0] = 1.0
                    self.liveCurRawMatsFlat[mOff + 4] = 1.0
                    self.liveCurRawMatsFlat[mOff + 8] = 1.0
            IkMath.quatToMat3(qH, self.liveCurHmdMat, 0)

            hmdPosScratch = self.captureHelper.scratchHmdPos3
            hmdRotScratch = self.captureHelper.scratchHmdRot4
            handPosLScratch = self.captureHelper.scratchHandPosL3
            handRotLScratch = self.captureHelper.scratchHandRotL4
            handPosRScratch = self.captureHelper.scratchHandPosR3
            handRotRScratch = self.captureHelper.scratchHandRotR4
            hmdPosScratch[0] = np.float32(phX)
            hmdPosScratch[1] = np.float32(phY)
            hmdPosScratch[2] = np.float32(phZ)
            hmdRotScratch[0] = np.float32(qH.x)
            hmdRotScratch[1] = np.float32(qH.y)
            hmdRotScratch[2] = np.float32(qH.z)
            hmdRotScratch[3] = np.float32(qH.w)

            effHasHandRotL = hasHandL and (
                hasHandRotL if hasHandRotL is not None else self._is_non_identity_quat(qHandL)
            )
            effHasHandRotR = hasHandR and (
                hasHandRotR if hasHandRotR is not None else self._is_non_identity_quat(qHandR)
            )

            if hasHandL:
                hpl = handPosL if handPosL is not None else (0.0, 0.0, 0.0)
                handPosLScratch[0] = np.float32(hpl[0])
                handPosLScratch[1] = np.float32(hpl[1])
                handPosLScratch[2] = np.float32(hpl[2])
                if effHasHandRotL:
                    handRotLScratch[0] = np.float32(qHandL.x)
                    handRotLScratch[1] = np.float32(qHandL.y)
                    handRotLScratch[2] = np.float32(qHandL.z)
                    handRotLScratch[3] = np.float32(qHandL.w)
                else:
                    handRotLScratch[0] = np.float32(0.0)
                    handRotLScratch[1] = np.float32(0.0)
                    handRotLScratch[2] = np.float32(0.0)
                    handRotLScratch[3] = np.float32(1.0)
            else:
                handPosLScratch[:] = np.float32(0.0)
                handRotLScratch[0] = np.float32(0.0)
                handRotLScratch[1] = np.float32(0.0)
                handRotLScratch[2] = np.float32(0.0)
                handRotLScratch[3] = np.float32(1.0)

            if hasHandR:
                hpr = handPosR if handPosR is not None else (0.0, 0.0, 0.0)
                handPosRScratch[0] = np.float32(hpr[0])
                handPosRScratch[1] = np.float32(hpr[1])
                handPosRScratch[2] = np.float32(hpr[2])
                if effHasHandRotR:
                    handRotRScratch[0] = np.float32(qHandR.x)
                    handRotRScratch[1] = np.float32(qHandR.y)
                    handRotRScratch[2] = np.float32(qHandR.z)
                    handRotRScratch[3] = np.float32(qHandR.w)
                else:
                    handRotRScratch[0] = np.float32(0.0)
                    handRotRScratch[1] = np.float32(0.0)
                    handRotRScratch[2] = np.float32(0.0)
                    handRotRScratch[3] = np.float32(1.0)
            else:
                handPosRScratch[:] = np.float32(0.0)
                handRotRScratch[0] = np.float32(0.0)
                handRotRScratch[1] = np.float32(0.0)
                handRotRScratch[2] = np.float32(0.0)
                handRotRScratch[3] = np.float32(1.0)

            self.capBuf.appendBitmask(
                float(tS),
                int(connectedMask),
                int(freshMask),
                hmdPosScratch,
                hmdRotScratch,
                np.asarray(qRaw9x4, dtype=np.float32),
                np.asarray(aRaw9x3, dtype=np.float32),
                bool(hasHandL),
                handPosLScratch,
                bool(effHasHandRotL),
                handRotLScratch,
                bool(handRawNeedResetL),
                bool(hasHandR),
                handPosRScratch,
                bool(effHasHandRotR),
                handRotRScratch,
                bool(handRawNeedResetR),
            )
            self._update_live_counters(float(tS))

    def _update_live_counters(self, tS: float) -> None:
        if not self.hasLivePrev:
            self.livePrevRawMatsFlat[:] = self.liveCurRawMatsFlat
            self.livePrevHmdMat[:] = self.liveCurHmdMat
            self.prevLiveTSec = tS
            self.hasLivePrev = True
            return
        dt = max(tS - self.prevLiveTSec, 1e-3)
        wh = IkMath.angSpeedDegFlat(self.livePrevHmdMat, 0, self.liveCurHmdMat, 0, dt)
        wc = IkMath.angSpeedDegFlat(self.livePrevRawMatsFlat, 2 * 9, self.liveCurRawMatsFlat, 2 * 9, dt)
        whip = IkMath.angSpeedDegFlat(self.livePrevRawMatsFlat, 0, self.liveCurRawMatsFlat, 0, dt)
        wlth = IkMath.angSpeedDegFlat(self.livePrevRawMatsFlat, 3 * 9, self.liveCurRawMatsFlat, 3 * 9, dt)
        wrth = IkMath.angSpeedDegFlat(self.livePrevRawMatsFlat, 4 * 9, self.liveCurRawMatsFlat, 4 * 9, dt)

        if not self.hasLiveRawRef and max(wh, wc, whip, wlth, wrth) < 15.0:
            self.liveRawRefMatsFlat[:] = self.liveCurRawMatsFlat
            self.hasLiveRawRef = True

        refArr = self.liveRawRefMatsFlat if self.hasLiveRawRef else None
        upChest = IkMath.cosTiltRelativeFlat(self.liveCurRawMatsFlat, 2 * 9, refArr, 2 * 9)
        upHip = IkMath.cosTiltRelativeFlat(self.liveCurRawMatsFlat, 0 * 9, refArr, 0 * 9)
        upLTh = IkMath.cosTiltRelativeFlat(self.liveCurRawMatsFlat, 3 * 9, refArr, 3 * 9)
        upRTh = IkMath.cosTiltRelativeFlat(self.liveCurRawMatsFlat, 4 * 9, refArr, 4 * 9)
        upLSh = IkMath.cosTiltRelativeFlat(self.liveCurRawMatsFlat, 5 * 9, refArr, 5 * 9)
        upRSh = IkMath.cosTiltRelativeFlat(self.liveCurRawMatsFlat, 6 * 9, refArr, 6 * 9)

        upright = upChest > 0.92 and upLTh > 0.92 and upRTh > 0.92
        if upright and wh > 25.0 and wc < 15.0 and whip < 12.0:
            self.liveHeadTurnFrames += 1
        bentOrSquat = (upChest < 0.94 or upLTh < 0.94 or upRTh < 0.94) and (
            upHip > -0.25 and upLSh > 0.45 and upRSh > 0.45
        )
        if bentOrSquat:
            self.liveSquatBendFrames += 1

        self.livePrevRawMatsFlat[:] = self.liveCurRawMatsFlat
        self.livePrevHmdMat[:] = self.liveCurHmdMat
        self.prevLiveTSec = tS

    def stopAndSolve(
        self,
        hpm: HumanPoseManager,
        yFloorM: float = 0.0,
        uNomPriors: Optional[Sequence[np.ndarray]] = None,
        usingLearnedU: bool = False,
    ) -> CalibrationProposal:
        with self._lock:
            if self.captureState != CaptureState.CAPTURING:
                if self.lastProposal is not None:
                    return self.lastProposal
                return self._failed_proposal(self.lastError or "Proportions capture is not active.")
            self._pendingMountingOutcome = None
            nFrames = self.capBuf.count
            tSec = self.capBuf.tSec
            totalDurS = (float(tSec[nFrames - 1]) - float(tSec[0])) if (tSec is not None and nFrames >= 2) else 0.0
            if nFrames < 60 or totalDurS < 2.3 or tSec is None:
                return self._fail_solve(
                    f"Not enough frames captured ({nFrames}). Record at least 5 seconds of standing, head turns, and squats/bends."
                )

            hmdPosArr = self.capBuf.hmdPos
            hmdRotArr = self.capBuf.hmdRot
            connMaskArr = self.capBuf.connMask
            freshMaskArr = self.capBuf.freshMask
            qRawArr = self.capBuf.qRaw
            aRawArr = self.capBuf.aRaw
            hasHandLArr = self.capBuf.hasHandL
            hasHandRotLArr = self.capBuf.hasHandRotL
            handPosLArr = self.capBuf.handPosL
            handRotLArr = self.capBuf.handRotL
            handNeedRstLArr = self.capBuf.handNeedResetL
            hasHandRArr = self.capBuf.hasHandR
            hasHandRotRArr = self.capBuf.hasHandRotR
            handPosRArr = self.capBuf.handPosR
            handRotRArr = self.capBuf.handRotR
            handNeedRstRArr = self.capBuf.handNeedResetR
            assert (
                hmdPosArr is not None
                and hmdRotArr is not None
                and connMaskArr is not None
                and freshMaskArr is not None
                and qRawArr is not None
                and aRawArr is not None
                and hasHandLArr is not None
                and hasHandRotLArr is not None
                and handPosLArr is not None
                and handRotLArr is not None
                and handNeedRstLArr is not None
                and hasHandRArr is not None
                and hasHandRotRArr is not None
                and handPosRArr is not None
                and handRotRArr is not None
                and handNeedRstRArr is not None
            )
            armsCopy = list(self.armsResetModes)
            headUsedCount = self.liveHeadTurnFrames
            squatUsedCount = self.liveSquatBendFrames

            self._release_capture_frames()

            return self.solveFromCanonicalArrays(
                nFrames=nFrames,
                tSec=tSec,
                hmdPosArr=hmdPosArr,
                hmdRotArr=hmdRotArr,
                connMaskArr=connMaskArr,
                freshMaskArr=freshMaskArr,
                qRawArr=qRawArr,
                aRawArr=aRawArr,
                hasHandLArr=hasHandLArr,
                hasHandRotLArr=hasHandRotLArr,
                handPosLArr=handPosLArr,
                handRotLArr=handRotLArr,
                handNeedRstLArr=handNeedRstLArr,
                hasHandRArr=hasHandRArr,
                hasHandRotRArr=hasHandRotRArr,
                handPosRArr=handPosRArr,
                handRotRArr=handRotRArr,
                handNeedRstRArr=handNeedRstRArr,
                armsCopy=armsCopy,
                hpm=hpm,
                yFloorM=yFloorM,
                uNomPriors=uNomPriors,
                usingLearnedU=usingLearnedU,
                liveHeadTurnCount=headUsedCount,
                liveSquatBendCount=squatUsedCount,
                runAssignedSwaps=True,
            )

    def solveFromCanonicalArrays(
        self,
        nFrames: int,
        tSec: np.ndarray,
        hmdPosArr: np.ndarray,
        hmdRotArr: np.ndarray,
        connMaskArr: np.ndarray,
        freshMaskArr: np.ndarray,
        qRawArr: np.ndarray,
        aRawArr: np.ndarray,
        hasHandLArr: np.ndarray,
        hasHandRotLArr: np.ndarray,
        handPosLArr: np.ndarray,
        handRotLArr: np.ndarray,
        handNeedRstLArr: np.ndarray,
        hasHandRArr: np.ndarray,
        hasHandRotRArr: np.ndarray,
        handPosRArr: np.ndarray,
        handRotRArr: np.ndarray,
        handNeedRstRArr: np.ndarray,
        armsCopy: Sequence[ArmsResetModes],
        hpm: HumanPoseManager,
        yFloorM: float = 0.0,
        uNomPriors: Optional[Sequence[np.ndarray]] = None,
        usingLearnedU: bool = False,
        liveHeadTurnCount: Optional[int] = None,
        liveSquatBendCount: Optional[int] = None,
        runAssignedSwaps: bool = True,
    ) -> CalibrationProposal:
        with self._lock:
            self._pendingMountingOutcome = None
            if liveHeadTurnCount is not None:
                self.liveHeadTurnFrames = int(liveHeadTurnCount)
            if liveSquatBendCount is not None:
                self.liveSquatBendFrames = int(liveSquatBendCount)
            totalDurS = (float(tSec[nFrames - 1]) - float(tSec[0])) if nFrames >= 2 else 0.0
            if nFrames < 60 or totalDurS < 2.3:
                return self._fail_solve(
                    f"Not enough frames captured ({nFrames}). Record at least 5 seconds of standing, head turns, and squats/bends."
                )

            solvedCleanly = False
            try:
                core = self._solve_core_from_canonical(
                    nFrames=nFrames,
                    tSec=np.asarray(tSec, dtype=np.float64),
                    hmdPosArr=np.asarray(hmdPosArr, dtype=np.float32),
                    hmdRotArr=np.asarray(hmdRotArr, dtype=np.float32),
                    connMaskArr=np.asarray(connMaskArr, dtype=np.int32),
                    freshMaskArr=np.asarray(freshMaskArr, dtype=np.int32),
                    qRawArr=np.asarray(qRawArr, dtype=np.float32),
                    aRawArr=np.asarray(aRawArr, dtype=np.float32),
                    hasHandLArr=np.asarray(hasHandLArr, dtype=np.bool_),
                    hasHandRotLArr=np.asarray(hasHandRotLArr, dtype=np.bool_),
                    handPosLArr=np.asarray(handPosLArr, dtype=np.float32),
                    handRotLArr=np.asarray(handRotLArr, dtype=np.float32),
                    handNeedRstLArr=np.asarray(handNeedRstLArr, dtype=np.bool_),
                    hasHandRArr=np.asarray(hasHandRArr, dtype=np.bool_),
                    hasHandRotRArr=np.asarray(hasHandRotRArr, dtype=np.bool_),
                    handPosRArr=np.asarray(handPosRArr, dtype=np.float32),
                    handRotRArr=np.asarray(handRotRArr, dtype=np.float32),
                    handNeedRstRArr=np.asarray(handNeedRstRArr, dtype=np.bool_),
                    armsCopy=armsCopy,
                    hpm=hpm,
                    yFloorM=float(yFloorM),
                    uNomPriors=uNomPriors,
                    usingLearnedU=bool(usingLearnedU),
                    liveSquatBendCount=self.liveSquatBendFrames,
                )
                if not core.proposal.ok:
                    solvedCleanly = True
                    return core.proposal

                mountOutcome = core.mountOutcome
                prop = core.proposal
                if runAssignedSwaps and mountOutcome is not None and mountOutcome.valid:
                    # Replaces nested loop over nFrames x 9 x 3 -> vectorized NumPy fp32 max
                    cm_n = np.asarray(connMaskArr[:nFrames], dtype=np.int32)
                    fm_n = np.asarray(freshMaskArr[:nFrames], dtype=np.int32)
                    validBits = cm_n & fm_n
                    a3 = np.asarray(aRawArr[: nFrames * 27], dtype=np.float32).reshape((nFrames, self.NUM_TRACKERS, 3))
                    abs_a = np.abs(a3)
                    finite_a = np.isfinite(abs_a)
                    accValidSlotMask = 0
                    for k in range(self.NUM_TRACKERS):
                        bit_ok = (validBits & (1 << k)) != 0
                        if not np.any(bit_ok):
                            continue
                        sub = abs_a[bit_ok, k, :]
                        fsub = finite_a[bit_ok, k, :]
                        if np.any(fsub) and float(np.max(sub[fsub])) >= 0.05:
                            accValidSlotMask |= 1 << k
                    swapFreshMask = (fm_n & accValidSlotMask).astype(np.int32)
                    try:
                        from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId  # type: ignore

                        swapEval = BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(
                            n=nFrames,
                            tSec=tSec,
                            ph=hmdPosArr,
                            hmdRot=hmdRotArr,
                            connMask=connMaskArr,
                            freshMask=swapFreshMask,
                            qRaw=qRawArr,
                            aRaw=aRawArr,
                            hasHandL=hasHandLArr,
                            handPosL=handPosLArr,
                            hasHandR=hasHandRArr,
                            handPosR=handPosRArr,
                            yFloorM=yFloorM,
                        )
                        if swapEval is not None and getattr(swapEval, "autoId", None) is not None:
                            auto_id = swapEval.autoId
                            prop = replace(
                                prop,
                                swapCandidates=list(getattr(auto_id, "swapCandidates", [])),
                                swapSnrLr=float(getattr(auto_id, "snrLr", 0.0)),
                                swapLrConfident=bool(getattr(auto_id, "lrConfident", False)),
                            )
                    except ImportError:
                        pass

                self._pendingMountingOutcome = mountOutcome
                self.lastProposal = prop
                self.captureState = CaptureState.SOLVED
                self.lastError = None
                solvedCleanly = True
                return prop
            finally:
                if not solvedCleanly and self.captureState == CaptureState.CAPTURING:
                    self.captureState = CaptureState.ERROR
                    self.lastError = self.lastError or "Proportions calibration failed unexpectedly."
                    self._pendingMountingOutcome = None
                self._release_capture_frames()

    def _solve_core_from_canonical(
        self,
        nFrames: int,
        tSec: np.ndarray,
        hmdPosArr: np.ndarray,
        hmdRotArr: np.ndarray,
        connMaskArr: np.ndarray,
        freshMaskArr: np.ndarray,
        qRawArr: np.ndarray,
        aRawArr: np.ndarray,
        hasHandLArr: np.ndarray,
        hasHandRotLArr: np.ndarray,
        handPosLArr: np.ndarray,
        handRotLArr: np.ndarray,
        handNeedRstLArr: np.ndarray,
        hasHandRArr: np.ndarray,
        hasHandRotRArr: np.ndarray,
        handPosRArr: np.ndarray,
        handRotRArr: np.ndarray,
        handNeedRstRArr: np.ndarray,
        armsCopy: Sequence[ArmsResetModes],
        hpm: HumanPoseManager,
        yFloorM: float,
        uNomPriors: Optional[Sequence[np.ndarray]],
        usingLearnedU: bool,
        liveSquatBendCount: int,
    ) -> _CoreSolveOutcome:
        phSmooth = np.zeros(nFrames * 3, dtype=np.float64)
        qhSmooth = np.zeros(nFrames * 4, dtype=np.float64)

        # Stage 0: Internal zero-prerequisite SmartStand v3.1 mounting solve + 4.0 Hz zero-phase smoothing.
        cm_or = int(np.bitwise_or.reduce(connMaskArr[:nFrames])) if nFrames > 0 else 0
        connFlags = np.array([(cm_or & (1 << k)) != 0 for k in range(self.NUM_TRACKERS)], dtype=np.bool_)
        qRawSmooth = np.zeros(nFrames * 36, dtype=np.float32)

        outcome = ContinuousMountingCalibrator.solveBatchWithSmartStand(
            nTotal=nFrames,
            tSec=tSec,
            connMask=connMaskArr,
            qRaw=qRawArr,
            aRaw=aRawArr,
            hmdPos=hmdPosArr,
            hmdRot=hmdRotArr,
            connCopy=connFlags,
            armsCopy=armsCopy,
            hasHandL=hasHandLArr,
            handPosL=handPosLArr,
            hasHandR=hasHandRArr,
            handPosR=handPosRArr,
            uNomPriors=uNomPriors,
            usingLearnedU=usingLearnedU,
            outFilteredHmdPos=phSmooth,
            outFilteredHmdRot=qhSmooth,
            outFilteredQRaw=qRawSmooth,
        )

        hasWaist = bool(outcome.connected[1])
        torsoConf = (
            (1 if outcome.confident[0] else 0)
            + (1 if ((not hasWaist) or outcome.confident[1]) else 0)
            + (1 if outcome.confident[2] else 0)
        )
        thighConf = (1 if outcome.confident[3] else 0) + (1 if outcome.confident[4] else 0)
        chestPeak = max(float(outcome.peakTiltDeg[2]), float(outcome.peakTiltDeg[1]) if hasWaist else 0.0)
        thighPeak = max(float(outcome.peakTiltDeg[3]), float(outcome.peakTiltDeg[4]))
        bendsMountOk = (torsoConf == 3) and chestPeak >= 35.0 and thighPeak < 25.0

        if not outcome.valid or torsoConf < 3 or (thighConf < 2 and not bendsMountOk):
            reason = (
                f"Mounting not observable cleanly ({outcome.result.summary}); "
                "stand still upright briefly then do clear squats or bends."
            )
            return _CoreSolveOutcome(self._fail_solve(reason), None)

        rAligned = np.zeros(nFrames * 81, dtype=np.float32)
        self._apply_mounting_alignment_to_arrays(nFrames, connMaskArr, qRawSmooth, outcome, rAligned)
        mountOutcome = outcome
        mountingAvailable = bool(outcome.valid and outcome.result.appliedCount > 0)
        mountingApplied = int(outcome.result.appliedCount)
        mountingTotal = int(outcome.result.totalCount)
        mountingSkipped = list(outcome.result.skippedParts)
        mountingMermaid = bool(outcome.mermaidRefined)
        mountingSummary = str(outcome.result.summary)

        # Replaces per-frame IkMath.quatToMat3(qhSmooth) loop -> vectorized NumPy batch
        rH = _quat_xyzw_to_mat3_batch(qhSmooth.reshape((nFrames, 4))).reshape(nFrames * 9)

        # Point 5b(a): zpSVF4 (4.2 Hz) Hip-Thigh Belly-Pinch Slip Guard
        slipBad = self.computeZpSvf4BellyPinchMask(
            nFrames=nFrames,
            tSec=tSec,
            aRaw=aRawArr,
            rAligned=rAligned,
            mountOutcome=mountOutcome,
            uNomPriors=uNomPriors,
        )

        statusBefore = self.detectStatus(hpm).status
        curHeadShift = float(hpm.getOffset(SkeletonConfigOffsets.HEAD))
        curNeck = float(hpm.getOffset(SkeletonConfigOffsets.NECK))
        curUch = float(hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST))
        curCh = float(hpm.getOffset(SkeletonConfigOffsets.CHEST))
        curWaist = float(hpm.getOffset(SkeletonConfigOffsets.WAIST))
        curHip = float(hpm.getOffset(SkeletonConfigOffsets.HIP))
        curUleg = float(hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG))
        curLleg = float(hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG))
        curHipsW = float(hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH))
        curShDist = float(hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE))
        curShWidth = float(hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH))
        curUarm = float(hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM))
        curLarm = float(hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM))
        handOffsetY = float(hpm.getOffset(SkeletonConfigOffsets.HAND_Y))
        handOffsetZ = float(hpm.getOffset(SkeletonConfigOffsets.HAND_Z))

        # Stage 1: Clean Stationary >= 3.0 s HeadNeck solver on zero-phase smoothed poses
        solvedNeck, solvedHeadShift, nHeadUsed = self.solveHeadNeckClean(
            n=nFrames,
            tSec=tSec,
            ph=phSmooth,
            rH=rH,
            rAligned=rAligned,
            defaultNeck=curNeck,
            defaultHeadShift=curHeadShift,
            lTorsoEst=curUch + curCh + curWaist + curHip,
        )

        # Stage 2: Curved-spine lower-body solver + continuous floor-closure v2
        lbRes, lowerBodyError = self._run_lower_body_stage(
            nFrames=nFrames,
            tSec=tSec,
            phSmooth=phSmooth,
            rH=rH,
            rAligned=rAligned,
            freshMaskArr=freshMaskArr,
            slipBad=slipBad,
            mountOutcome=mountOutcome,
            hasWaist=hasWaist,
            statusBefore=statusBefore,
            curUch=curUch,
            curCh=curCh,
            curWaist=curWaist,
            curHip=curHip,
            curUleg=curUleg,
            curLleg=curLleg,
            curHipsW=curHipsW,
            solvedNeck=solvedNeck,
            solvedHeadShift=solvedHeadShift,
            nHeadUsed=nHeadUsed,
            yFloorM=yFloorM,
        )
        if lbRes is None:
            assert lowerBodyError is not None
            return _CoreSolveOutcome(lowerBodyError, None)

        # Stage 3: Full-rate zero-phase guarded 3-DOF arm solver
        maxArmReachM = 0.95 * max(1.0, lbRes.solvedEyeHeightM / self.DEFAULT_HEIGHT_M)
        defaultShW = float(SkeletonConfigOffsets.SHOULDERS_WIDTH.defaultValue)
        scaledShWidthM = _clamp(defaultShW * (lbRes.solvedEyeHeightM / self.DEFAULT_HEIGHT_M), 0.24, 0.48)
        # Preserve any previously calibrated SHOULDERS_WIDTH untouched (including values within <= 5 mm of 0.35 m).
        if statusBefore == ProportionsStatus.CALIBRATED and curShWidth > 1e-4:
            armShWidthInit = curShWidth
        else:
            armShWidthInit = scaledShWidthM

        armRes = self.solveArmsGuarded(
            n=nFrames,
            tSec=tSec,
            ph=phSmooth,
            rH=rH,
            rAligned=rAligned,
            freshMask=freshMaskArr,
            hasHandL=hasHandLArr,
            hasHandRotL=hasHandRotLArr,
            handPosL=handPosLArr,
            handRotL=handRotLArr,
            handNeedResetL=handNeedRstLArr,
            hasHandR=hasHandRArr,
            hasHandRotR=hasHandRotRArr,
            handPosR=handPosRArr,
            handRotR=handRotRArr,
            handNeedResetR=handNeedRstRArr,
            mountOutcome=mountOutcome,
            neckLength=solvedNeck,
            headShift=solvedHeadShift,
            curShWidth=armShWidthInit,
            curShDist=curShDist,
            curUarm=curUarm,
            curLarm=curLarm,
            handOffsetY=handOffsetY,
            handOffsetZ=handOffsetZ,
            maxReachM=maxArmReachM,
        )

        proposedMap: Dict[SkeletonConfigOffsets, float] = {}
        proposedMap[SkeletonConfigOffsets.HEAD] = float(np.float32(solvedHeadShift))
        proposedMap[SkeletonConfigOffsets.NECK] = float(np.float32(solvedNeck))
        proposedMap[SkeletonConfigOffsets.UPPER_CHEST] = float(np.float32(lbRes.newUch))
        proposedMap[SkeletonConfigOffsets.CHEST] = float(np.float32(lbRes.newCh))
        proposedMap[SkeletonConfigOffsets.WAIST] = float(np.float32(lbRes.lWa))
        proposedMap[SkeletonConfigOffsets.UPPER_LEG] = float(np.float32(lbRes.lTh))
        proposedMap[SkeletonConfigOffsets.LOWER_LEG] = float(np.float32(lbRes.lSn))
        proposedMap[SkeletonConfigOffsets.HIPS_WIDTH] = float(np.float32(lbRes.wHip))

        diffs: List[OffsetDiff] = [
            self._make_diff("headShift", curHeadShift, solvedHeadShift),
            self._make_diff("neckLength", curNeck, solvedNeck),
            self._make_diff("upperChestLength", curUch, lbRes.newUch),
            self._make_diff("chestLength", curCh, lbRes.newCh),
            self._make_diff("waistLength", curWaist, lbRes.lWa),
            self._make_diff("upperLegLength", curUleg, lbRes.lTh),
            self._make_diff("lowerLegLength", curLleg, lbRes.lSn),
            self._make_diff("hipsWidth", curHipsW, lbRes.wHip),
        ]
        if armRes.ok:
            uaM = armRes.uaCm / 100.0
            laM = armRes.laCm / 100.0
            shDistM = armRes.shDistCm / 100.0
            proposedMap[SkeletonConfigOffsets.UPPER_ARM] = float(np.float32(uaM))
            proposedMap[SkeletonConfigOffsets.LOWER_ARM] = float(np.float32(laM))
            proposedMap[SkeletonConfigOffsets.SHOULDERS_DISTANCE] = float(np.float32(shDistM))
            diffs.append(self._make_diff("upperArmLength", curUarm, uaM))
            diffs.append(self._make_diff("lowerArmLength", curLarm, laM))
            diffs.append(self._make_diff("shouldersDistance", curShDist, shDistM))
            if statusBefore != ProportionsStatus.CALIBRATED and abs(armShWidthInit - curShWidth) > 1e-4:
                proposedMap[SkeletonConfigOffsets.SHOULDERS_WIDTH] = float(np.float32(armShWidthInit))
                diffs.append(self._make_diff("shouldersWidth", curShWidth, armShWidthInit))

        # Stage 4: Streaming tree-ordered batch zpSVF4 warm-start
        solvedStrapWarmStart: Optional[Dict[str, np.ndarray]] = None
        if mountOutcome.valid:
            fm_n = freshMaskArr[:nFrames]
            a3 = aRawArr[: nFrames * 27].reshape((nFrames, self.NUM_TRACKERS, 3))
            abs_a = np.abs(a3)
            finite_a = np.isfinite(abs_a)
            slotMaxAbsAcc = np.zeros(self.NUM_TRACKERS, dtype=np.float32)
            maxAbsAcc = 0.0
            for k in range(self.NUM_TRACKERS):
                if not bool(mountOutcome.confident[k]):
                    continue
                bit_ok = (fm_n & (1 << k)) != 0
                if not np.any(bit_ok):
                    continue
                sub = abs_a[bit_ok, k, :]
                fsub = finite_a[bit_ok, k, :]
                if np.any(fsub):
                    mv = float(np.max(sub[fsub]))
                    slotMaxAbsAcc[k] = np.float32(mv)
                    if mv > maxAbsAcc:
                        maxAbsAcc = mv

            if maxAbsAcc >= 0.05:
                lUaFinal = (armRes.uaCm / 100.0) if armRes.ok else curUarm
                shWidthFinal = float(proposedMap.get(SkeletonConfigOffsets.SHOULDERS_WIDTH, curShWidth))
                confMask = 0
                cosW = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
                sinW = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
                for k in range(self.NUM_TRACKERS):
                    if bool(mountOutcome.confident[k]) and float(slotMaxAbsAcc[k]) >= 0.05:
                        confMask |= 1 << k
                    psi = (
                        float(mountOutcome.hmdYawStandRad) + float(mountOutcome.phiRad[k])
                        if bool(mountOutcome.confident[k])
                        else float(mountOutcome.hmdYawStandRad)
                    )
                    cosW[k] = math.cos(psi)
                    sinW[k] = math.sin(psi)
                warmFreshMask = (fm_n & confMask).astype(np.int32)
                r_all_9 = rAligned[: nFrames * 81].reshape((nFrames, self.NUM_TRACKERS, 9))

                def _extract_tracker(
                    k: int,
                    outR9: np.ndarray,
                    outA3: np.ndarray,
                    outFresh: np.ndarray,
                ) -> None:
                    # Replaces per-frame extraction loop -> vectorized NumPy
                    bit = 1 << k
                    cw = float(cosW[k])
                    sw = float(sinW[k])
                    ak = a3[:, k, :].astype(np.float64)
                    rk = r_all_9[:, k, :].astype(np.float64)
                    ok = (
                        ((warmFreshMask & bit) != 0)
                        & np.all(np.isfinite(ak), axis=1)
                        & np.all(np.isfinite(rk), axis=1)
                    )
                    outFresh[:nFrames] = ok
                    outA_v = outA3[: nFrames * 3].reshape((nFrames, 3))
                    outR_v = outR9[: nFrames * 9].reshape((nFrames, 9))
                    outA_v[:, :] = 0.0
                    outR_v[:, :] = 0.0
                    outR_v[:, 0] = 1.0
                    outR_v[:, 4] = 1.0
                    outR_v[:, 8] = 1.0
                    if np.any(ok):
                        ax = ak[ok, 0]
                        ay = ak[ok, 1]
                        az = ak[ok, 2]
                        outA_v[ok, 0] = cw * ax + sw * az
                        outA_v[ok, 1] = ay
                        outA_v[ok, 2] = -sw * ax + cw * az
                        outR_v[ok, :] = rk[ok, :]

                solvedStrapWarmStart = OnlineTrackerPositionEstimator.solveBatchZpSvf4WarmStartStreaming(
                    n=nFrames,
                    tSec=tSec,
                    freshMask=warmFreshMask,
                    extractTracker=_extract_tracker,
                    hasWaist=bool(mountOutcome.connected[1]),
                    hasLeftArm=bool(mountOutcome.connected[7]),
                    hasRightArm=bool(mountOutcome.connected[8]),
                    upperChestLen=lbRes.newUch,
                    chestLen=lbRes.newCh,
                    waistLen=lbRes.lWa,
                    hipLen=curHip,
                    upperLegLen=lbRes.lTh,
                    lowerLegLen=lbRes.lSn,
                    upperArmLen=lUaFinal,
                    hipsWidth=lbRes.wHip,
                    shouldersWidth=shWidthFinal,
                )

        parts = [f"Solved from {nFrames} frames (headTurns={nHeadUsed}, squats/bends={liveSquatBendCount}"]
        if lbRes.bendsOnly:
            parts.append(", bends-only legs anchored")
        if mountingAvailable:
            parts.append(f", mounting={mountingApplied}/{mountingTotal}")
        if armRes.ok:
            parts.append(f", arms={armRes.uaCm:.1f}/{armRes.laCm:.1f} cm")
        parts.append(f", sv3[2]={lbRes.sv3p2:.1f})")
        summaryMsg = "".join(parts)

        prop = CalibrationProposal(
            ok=True,
            message=summaryMsg,
            hmdHeightCm=lbRes.hmdHeightCm,
            eyeHeightCm=lbRes.solvedEyeHeightCm,
            estimatedFullHeightCm=lbRes.estimatedFullHeightCm,
            footSlideOldCm=lbRes.slideOldCm,
            footSlideNewCm=lbRes.slideNewCm,
            headTurnFrames=nHeadUsed,
            squatBendFrames=liveSquatBendCount,
            mountingAvailable=mountingAvailable,
            mountingAppliedCount=mountingApplied,
            mountingTotalCount=mountingTotal,
            mountingSkippedParts=mountingSkipped,
            mountingMermaidRefined=mountingMermaid,
            mountingSummary=mountingSummary,
            armsSolved=armRes.ok,
            armFrames=armRes.usedFrames,
            armSphereRmsCm=armRes.rmsCm,
            armSummary=armRes.summary,
            floorMismatchDetected=lbRes.floorMismatchDetected,
            estimatedFloorOffsetCm=lbRes.floorOffsetFromEyeM * 100.0,
            diffs=diffs,
            proposedMeters=proposedMap,
            solvedStrapWarmStart=solvedStrapWarmStart,
            swapCandidates=[],
        )
        return _CoreSolveOutcome(prop, mountOutcome)

    def _run_lower_body_stage(
        self,
        nFrames: int,
        tSec: np.ndarray,
        phSmooth: np.ndarray,
        rH: np.ndarray,
        rAligned: np.ndarray,
        freshMaskArr: np.ndarray,
        slipBad: np.ndarray,
        mountOutcome: Any,
        hasWaist: bool,
        statusBefore: ProportionsStatus,
        curUch: float,
        curCh: float,
        curWaist: float,
        curHip: float,
        curUleg: float,
        curLleg: float,
        curHipsW: float,
        solvedNeck: float,
        solvedHeadShift: float,
        nHeadUsed: int,
        yFloorM: float,
    ) -> Tuple[Optional[_LowerBodyStageResult], Optional[CalibrationProposal]]:
        if statusBefore == ProportionsStatus.CALIBRATED and (curUch + curCh + curWaist) > 1e-4:
            fracCh = _clamp((curUch + curCh) / (curUch + curCh + curWaist), 0.48, 0.74)
        else:
            fracCh = self.DEFAULT_CHEST_SPINE_FRAC
        uchFrac = _clamp(curUch / (curUch + curCh), 0.2, 0.8) if (curUch + curCh) > 1e-4 else 0.5

        initSpineParams = np.array(
            [curUch + curCh + curWaist, 0.0, curUleg, curLleg, curHipsW],
            dtype=np.float64,
        )
        curParams = initSpineParams.copy()
        lastBouts: List[_PlantedSegment] = []
        lastSegObs: List[_SegObs] = []
        lastSv3 = np.zeros(3, dtype=np.float64)
        lastBendsOnly = False
        lastShinObsConf = 0.0
        lastSquatConf = 0.0
        lastAnkleM = 0.0

        # Canonical Sig28 curved-spine raw deltas via AnalyticalSmoothSpine (vectorized batch)
        rH_n9 = rH.reshape((nFrames, 9))
        rAl_n81 = rAligned.reshape((nFrames, 81))
        out4_batch = AnalyticalSmoothSpine.computeRawDeltasRadBatch(
            rH_n9,
            rAl_n81[:, :63].astype(np.float64),
        )
        rawSpineDeltas = np.empty((nFrames, 3), dtype=np.float64)
        rawSpineDeltas[:, 0] = out4_batch[:, 0]
        rawSpineDeltas[:, 1] = out4_batch[:, 2]
        rawSpineDeltas[:, 2] = out4_batch[:, 3]

        # Vectorized meanCosKnee & 3-tier upright standing detection
        r_f64 = rAl_n81.astype(np.float64)
        cosL = (
            r_f64[:, 3 * 9 + 1] * r_f64[:, 5 * 9 + 1]
            + r_f64[:, 3 * 9 + 4] * r_f64[:, 5 * 9 + 4]
            + r_f64[:, 3 * 9 + 7] * r_f64[:, 5 * 9 + 7]
        )
        cosR = (
            r_f64[:, 4 * 9 + 1] * r_f64[:, 6 * 9 + 1]
            + r_f64[:, 4 * 9 + 4] * r_f64[:, 6 * 9 + 4]
            + r_f64[:, 4 * 9 + 7] * r_f64[:, 6 * 9 + 7]
        )
        meanCosKnee = 0.5 * (cosL + cosR)

        # Require upright HMD (<= ~14 deg) + upright body segments (<= ~15 deg) so tilted head doesn't bias phYStand.
        f965 = np.float32(0.965)
        f94 = np.float32(0.94)
        f90 = np.float32(0.90)
        upM = (
            (rH_n9[:, 4] > 0.97)
            & (rAl_n81[:, 2 * 9 + 4] > f965)
            & (rAl_n81[:, 0 * 9 + 4] > f965)
            & (rAl_n81[:, 3 * 9 + 4] > f965)
            & (rAl_n81[:, 4 * 9 + 4] > f965)
            & (rAl_n81[:, 5 * 9 + 4] > f965)
            & (rAl_n81[:, 6 * 9 + 4] > f965)
        )
        upCnt = int(np.count_nonzero(upM))
        if upCnt < 5:
            upM = (
                (rH_n9[:, 4] > 0.94)
                & (rAl_n81[:, 2 * 9 + 4] > f94)
                & (rAl_n81[:, 0 * 9 + 4] > f94)
                & (rAl_n81[:, 3 * 9 + 4] > f94)
                & (rAl_n81[:, 4 * 9 + 4] > f94)
                & (rAl_n81[:, 5 * 9 + 4] > f94)
                & (rAl_n81[:, 6 * 9 + 4] > f94)
            )
            upCnt = int(np.count_nonzero(upM))
        if upCnt < 5:
            upM = (
                (rAl_n81[:, 2 * 9 + 4] > f90)
                & (rAl_n81[:, 3 * 9 + 4] > f90)
                & (rAl_n81[:, 4 * 9 + 4] > f90)
            )
            upCnt = int(np.count_nonzero(upM))
        if upCnt == 0:
            return None, self._fail_solve("No upright standing pose detected in capture.", headUsed=nHeadUsed)

        ph_n3 = phSmooth.reshape((nFrames, 3))
        upPhY = ph_n3[upM, 1].copy()
        phYStand = IkMath.medianInPlace(upPhY, upCnt)

        rNkEffCol1 = np.zeros(nFrames * 3, dtype=np.float64)
        rChEffCol1 = np.zeros(nFrames * 3, dtype=np.float64)
        rWaEffCol1 = np.zeros(nFrames * 3, dtype=np.float64)
        rawDamperGain = np.zeros(nFrames, dtype=np.float64)
        smoothDamperGain = np.zeros(nFrames, dtype=np.float64)
        damperTauS = 1.0 / (2.0 * math.pi * self.FLOOR_DAMPER_FC_HZ)

        rH_33 = rH.reshape((nFrames, 3, 3))
        rCh_33 = r_f64[:, 2 * 9 : 3 * 9].reshape((nFrames, 3, 3))
        rWa_33 = r_f64[:, 1 * 9 : 2 * 9].reshape((nFrames, 3, 3))

        def _update_curved_spine_cols(curH: float) -> None:
            dropThresh = _clamp(0.25 * curH, 0.35, 0.48)
            deepFloor = ((phYStand - ph_n3[:, 1]) > dropThresh) & (meanCosKnee < 0.78)
            rawDamperGain[:] = np.where(deepFloor, 0.20, 1.0)
            IkMath.zpFiltFiltExact(
                rawDamperGain,
                nFrames,
                1,
                tSec,
                damperTauS,
                zeta=1.0,
                gapResetS=self.GAP_RESET_SEC,
                out=smoothDamperGain,
            )
            g = smoothDamperGain
            dNk = rawSpineDeltas[:, 0] * g
            dCh = rawSpineDeltas[:, 1] * g
            dWa = rawSpineDeltas[:, 2] * g
            cNk = np.cos(dNk)[:, None]
            sNk = np.sin(dNk)[:, None]
            cCh = np.cos(dCh)[:, None]
            sCh = np.sin(dCh)[:, None]
            cWa = np.cos(dWa)[:, None]
            sWa = np.sin(dWa)[:, None]
            rNkEffCol1.reshape((nFrames, 3))[:, :] = rH_33[:, :, 1] * cNk + rH_33[:, :, 2] * sNk
            rChEffCol1.reshape((nFrames, 3))[:, :] = rCh_33[:, :, 1] * cCh + rCh_33[:, :, 2] * sCh
            rWaEffCol1.reshape((nFrames, 3))[:, :] = rWa_33[:, :, 1] * cWa + rWa_33[:, :, 2] * sWa

        for pass_idx in range(2):
            curH = solvedNeck + float(curParams[0]) + curHip + float(curParams[2]) + float(curParams[3])
            prevAnkleM = lastAnkleM
            _update_curved_spine_cols(curH)

            lChCur = fracCh * float(curParams[0]) + float(curParams[1])
            lWaCur = (1.0 - fracCh) * float(curParams[0]) - float(curParams[1])
            segs = self._detect_clean_planted_bouts(
                n=nFrames,
                tSec=tSec,
                ph=phSmooth,
                rH=rH,
                rAligned=rAligned,
                rNkCol1=rNkEffCol1,
                rChCol1=rChEffCol1,
                rWaCol1=rWaEffCol1,
                freshMask=freshMaskArr,
                slipBad=slipBad,
                upM=upM,
                upCnt=upCnt,
                neckLength=solvedNeck,
                headShift=solvedHeadShift,
                lCh=lChCur,
                lWa=lWaCur,
                lHip=curHip,
                lTh=float(curParams[2]),
                lSn=float(curParams[3]),
                wHip=float(curParams[4]),
                hAnkM=lastAnkleM,
                mountConf=mountOutcome.confident,
            )
            totPlanted = sum(s.endIdx - s.startIdx for s in segs)
            if not segs or totPlanted < 25:
                return None, self._fail_solve(
                    f"Not enough planted lower-body stance frames ({totPlanted}). Keep feet planted while squatting/bending.",
                    headUsed=nHeadUsed,
                )

            plantedIdxList = self._collect_unique_sorted_frame_indices(nFrames, segs)
            chDegArr = np.degrees(np.arccos(np.clip(r_f64[plantedIdxList, 2 * 9 + 4], -1.0, 1.0)))
            thMinY = np.minimum(rAl_n81[plantedIdxList, 3 * 9 + 4], rAl_n81[plantedIdxList, 4 * 9 + 4]).astype(np.float64)
            shMinY = np.minimum(rAl_n81[plantedIdxList, 5 * 9 + 4], rAl_n81[plantedIdxList, 6 * 9 + 4]).astype(np.float64)
            thDegArr = np.degrees(np.arccos(np.clip(thMinY, -1.0, 1.0)))
            shDegArr = np.degrees(np.arccos(np.clip(shMinY, -1.0, 1.0)))
            chMax = float(np.max(chDegArr)) if plantedIdxList.size > 0 else 0.0
            thMax = float(np.max(thDegArr)) if plantedIdxList.size > 0 else 0.0
            shMax = float(np.max(shDegArr)) if plantedIdxList.size > 0 else 0.0
            dynMask = (chDegArr > 18.0) | (thDegArr > 18.0)
            nDynPlanted = int(np.count_nonzero(dynMask))
            dynDurSec = 0.0
            if nDynPlanted > 0:
                dynIdxs = plantedIdxList[dynMask]
                if nFrames < 2:
                    dynDurSec = 0.04 * nDynPlanted
                else:
                    dts_dyn = np.where(
                        dynIdxs == 0,
                        float(tSec[1]) - float(tSec[0]),
                        tSec[dynIdxs] - tSec[np.maximum(0, dynIdxs - 1)],
                    )
                    dynDurSec = float(np.sum(np.clip(dts_dyn, 0.002, 0.10)))

            if max(chMax, thMax) < 22.0 or dynDurSec < 0.8 or nDynPlanted < 15:
                return None, self._fail_solve(
                    f"Not enough dynamic squat/bend excitation in planted stance (peak={max(chMax, thMax):.1f} deg, dynDur={dynDurSec:.2f} s).",
                    headUsed=nHeadUsed,
                )

            segObs = self._build_equal_weight_rep1_seg_obs(rAligned, segs)
            sv2p, sv3p = self.evalPlantedJacobianSvs(segObs, rAligned, rChEffCol1, rWaEffCol1, fracCh)
            bendsOnly = (thMax < 25.0) or (float(sv2p[1]) < 5.0)
            if float(sv2p[0]) < 20.0:
                return None, self._fail_solve(
                    f"Torso/leg motion is too weakly conditioned (sv=[{float(sv2p[0]):.1f}, {float(sv2p[1]):.1f}]). Perform deeper forward bends or squats.",
                    headUsed=nHeadUsed,
                )

            shinsConf = bool(mountOutcome.confident[5]) and bool(mountOutcome.confident[6])
            ankleRamp = self._smoothstep01((float(sv3p[2]) - 10.2) / 1.8)
            ankleFullM = _clamp((0.036 / self.EYE_HEIGHT_TO_FULL_RATIO) * curH, 0.045, 0.075)
            ankleM = (ankleFullM * ankleRamp) if shinsConf else 0.0
            svConf = self._smoothstep01((float(sv3p[2]) - 10.2) / 3.5)
            shConf = self._smoothstep01((shMax - 14.0) / 10.0)
            shinObsConf = (svConf * shConf) if shinsConf else 0.0
            thConf = self._smoothstep01((thMax - 24.0) / 10.0)
            sv2Conf = self._smoothstep01((float(sv2p[1]) - 4.8) / 4.2)
            squatConf = thConf * sv2Conf

            nextParams = self.solveLowerBodyIrlsV2(
                startParams=curParams,
                initRefParams=initSpineParams,
                segObs=segObs,
                ph=phSmooth,
                rH=rH,
                rAligned=rAligned,
                rNkCol1=rNkEffCol1,
                rChCol1=rChEffCol1,
                rWaCol1=rWaEffCol1,
                fracCh=fracCh,
                neckLength=solvedNeck,
                headShift=solvedHeadShift,
                hipLength=curHip,
                squatConf=squatConf,
                shinObsConf=shinObsConf,
                ankleOffsetM=ankleM,
            )
            prevH = curH
            nextH = solvedNeck + float(nextParams[0]) + curHip + float(nextParams[2]) + float(nextParams[3])
            curParams = nextParams
            lastBouts = segs
            lastSegObs = segObs
            lastSv3 = sv3p
            lastBendsOnly = bendsOnly
            lastShinObsConf = shinObsConf
            lastSquatConf = squatConf
            lastAnkleM = ankleM
            if pass_idx == 0 and abs(nextH - prevH) < 0.005 and abs(ankleM - prevAnkleM) < 1e-4:
                break

        boneSumDiff = solvedNeck + float(curParams[0]) + curHip + float(curParams[2]) + float(curParams[3])
        _update_curved_spine_cols(boneSumDiff)
        solvedEyeHeightM = boneSumDiff
        measuredAbovePassedFloorM = phYStand - yFloorM
        rawFloorOffsetM = measuredAbovePassedFloorM - boneSumDiff
        # Always report the pre-closure kinematic floor discrepancy so mild shifts remain visible.
        floorOffsetFromEyeM = rawFloorOffsetM
        headConf = self._smoothstep01(nHeadUsed / 60.0)
        obsBase = max(0.036, 0.0225 * boneSumDiff)
        unobsShinFrac = 1.0 - lastShinObsConf
        unobsShin = unobsShinFrac * 0.057 * boneSumDiff
        unobsSquat = (1.0 - lastSquatConf) * 0.175 * boneSumDiff
        unobsHead = (1.0 - headConf) * 0.045 * boneSumDiff
        unobsWaist = 0.0 if hasWaist else 0.055 * boneSumDiff
        thrVar = obsBase * obsBase + unobsShin * unobsShin + unobsSquat * unobsSquat
        floorThrM = math.sqrt(thrVar + unobsHead * unobsHead + unobsWaist * unobsWaist)
        inValidHeightRange = 0.80 <= measuredAbovePassedFloorM <= 2.30
        floorMismatchDetected = (not inValidHeightRange) or (abs(rawFloorOffsetM) >= floorThrM)

        if inValidHeightRange:
            # Smooth C1 plateau closure (~99.2% inside 0.34 * cut, max slope <= 1.30 cm/cm),
            # tapering to 0 by floorCutM (4.65 cm full obs, <= 11.4 cm weak shins, <= 14.3 cm bends/6T).
            sqBaseVar = obsBase * obsBase + unobsSquat * unobsSquat
            otherVar = sqBaseVar + unobsHead * unobsHead + unobsWaist * unobsWaist
            extraOther = max(0.0, math.sqrt(otherVar) - obsBase)
            shinCutBoost = 0.070 * (unobsShinFrac / (unobsShinFrac + 0.04))
            otherCutBoost = 0.030 * (extraOther / (extraOther + 0.025))
            floorCutM = 0.0465 + shinCutBoost + otherCutBoost
            uFloor = _clamp(abs(rawFloorOffsetM) / floorCutM, 0.0, 1.0)
            standingFloorAlpha = 0.992 * (1.0 - self._smoothstep01((uFloor - 0.34) / 0.66))
            if standingFloorAlpha > 1e-4:
                curParams = self.solveLowerBodyIrlsV2(
                    startParams=curParams,
                    initRefParams=initSpineParams,
                    segObs=lastSegObs,
                    ph=phSmooth,
                    rH=rH,
                    rAligned=rAligned,
                    rNkCol1=rNkEffCol1,
                    rChCol1=rChEffCol1,
                    rWaCol1=rWaEffCol1,
                    fracCh=fracCh,
                    neckLength=solvedNeck,
                    headShift=solvedHeadShift,
                    hipLength=curHip,
                    squatConf=lastSquatConf,
                    shinObsConf=lastShinObsConf,
                    ankleOffsetM=lastAnkleM,
                    standingEyeTargetM=measuredAbovePassedFloorM,
                    standingFloorAlpha=standingFloorAlpha,
                )
                solvedEyeHeightM = solvedNeck + float(curParams[0]) + curHip + float(curParams[2]) + float(curParams[3])
                _update_curved_spine_cols(solvedEyeHeightM)

        lSp = float(curParams[0])
        dSpl = float(curParams[1])
        lTh = float(curParams[2])
        lSn = float(curParams[3])
        wHip = float(curParams[4])
        lChTot = fracCh * lSp + dSpl
        lWa = (1.0 - fracCh) * lSp - dSpl
        newUch = uchFrac * lChTot
        newCh = (1.0 - uchFrac) * lChTot

        solvedEyeHeightCm = solvedEyeHeightM * 100.0
        estimatedFullHeightCm = solvedEyeHeightCm / self.EYE_HEIGHT_TO_FULL_RATIO
        hmdHeightCm = solvedEyeHeightCm if floorMismatchDetected else measuredAbovePassedFloorM * 100.0

        slideOldCm = self._eval_foot_slide_rms_cm(
            ph=phSmooth,
            rH=rH,
            rAligned=rAligned,
            rNkCol1=rNkEffCol1,
            rChCol1=rChEffCol1,
            rWaCol1=rWaEffCol1,
            neckLength=solvedNeck,
            headShift=solvedHeadShift,
            lCh=curUch + curCh,
            lWa=curWaist,
            lHip=curHip,
            lTh=curUleg,
            lSn=curLleg,
            wHip=curHipsW,
            hAnkM=lastAnkleM,
            segments=lastBouts,
        )
        slideNewCm = self._eval_foot_slide_rms_cm(
            ph=phSmooth,
            rH=rH,
            rAligned=rAligned,
            rNkCol1=rNkEffCol1,
            rChCol1=rChEffCol1,
            rWaCol1=rWaEffCol1,
            neckLength=solvedNeck,
            headShift=solvedHeadShift,
            lCh=lChTot,
            lWa=lWa,
            lHip=curHip,
            lTh=lTh,
            lSn=lSn,
            wHip=wHip,
            hAnkM=lastAnkleM,
            segments=lastBouts,
        )
        return _LowerBodyStageResult(
            lChTot=lChTot,
            lWa=lWa,
            newUch=newUch,
            newCh=newCh,
            lTh=lTh,
            lSn=lSn,
            wHip=wHip,
            solvedEyeHeightM=solvedEyeHeightM,
            solvedEyeHeightCm=solvedEyeHeightCm,
            estimatedFullHeightCm=estimatedFullHeightCm,
            floorMismatchDetected=floorMismatchDetected,
            floorOffsetFromEyeM=floorOffsetFromEyeM,
            hmdHeightCm=hmdHeightCm,
            slideOldCm=slideOldCm,
            slideNewCm=slideNewCm,
            sv3p2=float(lastSv3[2]),
            bendsOnly=lastBendsOnly,
        ), None

    def applyLastProposal(
        self,
        target: HumanPoseManager | HumanSkeleton,
        applyMounting: bool = True,
    ) -> bool:
        """Applies the last solved proposal to either HumanPoseManager or HumanSkeleton."""
        with self._lock:
            if isinstance(target, HumanSkeleton):
                return self._apply_last_proposal_internal(target.humanPoseManager, target, applyMounting=applyMounting)
            return self._apply_last_proposal_internal(target, target.skeleton, applyMounting=applyMounting)

    def applyResultToSkeleton(
        self,
        skeleton: HumanSkeleton,
        applyMounting: bool = True,
    ) -> bool:
        """Canonical alias for applyLastProposal(skeleton, applyMounting=...)."""
        return self.applyLastProposal(skeleton, applyMounting=applyMounting)

    def _apply_last_proposal_internal(
        self,
        hpm: HumanPoseManager,
        skeleton: Optional[HumanSkeleton],
        applyMounting: bool,
    ) -> bool:
        prop = self.lastProposal
        if prop is None or not prop.ok or not prop.proposedMeters:
            return False
        for key, value in prop.proposedMeters.items():
            hpm.setOffset(key, float(value))
        hpm.updateNodeOffsetsInSkeleton()

        srv = getattr(hpm, "server", None)
        if srv is not None and prop.eyeHeightCm > 40.0:
            cfg_mgr = getattr(srv, "configManager", None)
            vr_cfg = getattr(cfg_mgr, "vrConfig", None) if cfg_mgr is not None else None
            skel_cfg = getattr(vr_cfg, "skeleton", None) if vr_cfg is not None else None
            if skel_cfg is not None:
                skel_cfg.hmdHeight = float(np.float32(prop.eyeHeightCm / 100.0))
                skel_cfg.floorHeight = 0.0
        if hasattr(hpm, "saveConfig") and callable(getattr(hpm, "saveConfig")):
            hpm.saveConfig()
        if srv is not None:
            cfg_mgr = getattr(srv, "configManager", None)
            if cfg_mgr is not None and hasattr(cfg_mgr, "saveConfig") and callable(cfg_mgr.saveConfig):
                cfg_mgr.saveConfig()

        mntOutcome = self._pendingMountingOutcome
        self._pendingMountingOutcome = None
        if skeleton is not None:
            if applyMounting and mntOutcome is not None and mntOutcome.valid:
                ContinuousMountingCalibrator.applyOutcomeToSkeleton(
                    mntOutcome,
                    skeleton,
                    resetSource="PhysicsProportionsV2",
                )
            else:
                localizer = getattr(skeleton, "localizer", None)
                leg_tweaks = getattr(skeleton, "legTweaks", None) or getattr(skeleton, "leg_tweaks", None)
                loc_enabled = bool(localizer.getEnabled()) if (localizer is not None and hasattr(localizer, "getEnabled")) else False
                if leg_tweaks is not None:
                    if not loc_enabled and hasattr(leg_tweaks, "resetFloorLevel"):
                        leg_tweaks.resetFloorLevel()
                    if hasattr(leg_tweaks, "resetBuffer"):
                        leg_tweaks.resetBuffer()
                if localizer is not None and hasattr(localizer, "reset"):
                    localizer.reset()

        self.captureState = CaptureState.IDLE
        return True

    def snapshot(self, hpm: HumanPoseManager) -> CalibratorSnapshot:
        with self._lock:
            det = self.detectStatus(hpm)
            nF = self.capBuf.count
            tSec = self.capBuf.tSec
            elapsed = (float(tSec[nF - 1]) - float(tSec[0])) if (tSec is not None and nF >= 2) else 0.0
            ready = (
                self.captureState == CaptureState.CAPTURING
                and nF >= 150
                and elapsed >= 5.0
                and (self.liveSquatBendFrames >= 25 or self.liveHeadTurnFrames >= 20)
            )
            return CalibratorSnapshot(
                status=det.status.name,
                captureState=self.captureState.name,
                maxDiffRawCm=det.maxDiffRawCm,
                maxDiffScaledCm=det.maxDiffScaledCm,
                currentHeightCm=det.currentHeightCm,
                eyeHeightCm=det.currentHeightCm,
                estimatedFullHeightCm=det.currentHeightCm / self.EYE_HEIGHT_TO_FULL_RATIO,
                elapsedSec=elapsed,
                frameCount=nF,
                headTurnFrames=self.liveHeadTurnFrames,
                squatBendFrames=self.liveSquatBendFrames,
                readyToSolve=ready,
                proposal=self.lastProposal,
                errorMessage=self.lastError,
            )

    def _failed_proposal(self, reason: str, headUsed: Optional[int] = None) -> CalibrationProposal:
        if headUsed is None:
            headUsed = self.liveHeadTurnFrames
        return CalibrationProposal(
            ok=False,
            message=reason,
            hmdHeightCm=0.0,
            eyeHeightCm=0.0,
            estimatedFullHeightCm=0.0,
            footSlideOldCm=0.0,
            footSlideNewCm=0.0,
            headTurnFrames=int(headUsed),
            squatBendFrames=self.liveSquatBendFrames,
            mountingAvailable=False,
            mountingAppliedCount=0,
            mountingTotalCount=0,
            mountingSkippedParts=[],
            mountingMermaidRefined=False,
            mountingSummary="",
            armsSolved=False,
            armFrames=0,
            armSphereRmsCm=0.0,
            armSummary="",
            floorMismatchDetected=False,
            estimatedFloorOffsetCm=0.0,
            diffs=[],
            proposedMeters={},
        )

    def _fail_solve(self, reason: str, headUsed: Optional[int] = None) -> CalibrationProposal:
        self.captureState = CaptureState.ERROR
        self.lastError = reason
        self._pendingMountingOutcome = None
        self._release_capture_frames()
        return self._failed_proposal(reason, headUsed)

    @staticmethod
    def _make_diff(key: str, oldM: float, newM: float) -> OffsetDiff:
        return OffsetDiff(
            key=key,
            oldCm=oldM * 100.0,
            proposedCm=newM * 100.0,
            deltaCm=(newM - oldM) * 100.0,
        )

    def _apply_mounting_alignment_to_arrays(
        self,
        n: int,
        connMask: np.ndarray,
        qRawSmooth: np.ndarray,
        outcome: Any,
        outRAligned: np.ndarray,
    ) -> None:
        """Apply SmartStand mounting alignment to all n frames x 9 trackers into outRAligned (float32).

        # Replaces n x 9 per-frame matrix multiply loop -> vectorized NumPy einsum/matmul
        """
        rightPerK = np.zeros((self.NUM_TRACKERS, 3, 3), dtype=np.float64)
        cosW = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        sinW = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        for k in range(self.NUM_TRACKERS):
            rs = IkMath.quatToMat3(outcome.qRawStand[k]).reshape((3, 3))
            if bool(outcome.confident[k]):
                cp = math.cos(-float(outcome.phiRad[k]))
                sp = math.sin(-float(outcome.phiRad[k]))
                # rs^T * Ry(phi)? Matches Kotlin L2184-2191: dst[r, 0] = rs[0, r]*cp - rs[2, r]*sp, etc.
                rsT = rs.T
                rightPerK[k, :, 0] = rsT[:, 0] * cp - rsT[:, 2] * sp
                rightPerK[k, :, 1] = rsT[:, 1]
                rightPerK[k, :, 2] = rsT[:, 0] * sp + rsT[:, 2] * cp
                psi = float(outcome.hmdYawStandRad) + float(outcome.phiRad[k])
            else:
                rightPerK[k] = rs.T
                psi = float(outcome.hmdYawStandRad)
            cosW[k] = math.cos(psi)
            sinW[k] = math.sin(psi)

        out_view = outRAligned[: n * 81].reshape((n, self.NUM_TRACKERS, 3, 3))
        out_view[:, :, :, :] = np.float32(0.0)
        out_view[:, :, 0, 0] = np.float32(1.0)
        out_view[:, :, 1, 1] = np.float32(1.0)
        out_view[:, :, 2, 2] = np.float32(1.0)

        cm_n = connMask[:n]
        q_n94 = qRawSmooth[: n * 36].reshape((n, self.NUM_TRACKERS, 4))

        for k in range(self.NUM_TRACKERS):
            active = (cm_n & (1 << k)) != 0
            if not np.any(active):
                continue
            rRaw = _quat_xyzw_to_mat3_batch(q_n94[active, k, :])
            rMid = rRaw @ rightPerK[k]
            cw = float(cosW[k])
            sw = float(sinW[k])
            rOut = np.empty_like(rMid)
            rOut[:, 0, :] = cw * rMid[:, 0, :] + sw * rMid[:, 2, :]
            rOut[:, 1, :] = rMid[:, 1, :]
            rOut[:, 2, :] = -sw * rMid[:, 0, :] + cw * rMid[:, 2, :]
            out_view[active, k, :, :] = rOut.astype(np.float32)

        # 6T (!hasWaist): synthesize WAIST orientation cleanly with shortest-arc 0.55 Hip + 0.45 Chest
        hasWaist = bool(outcome.connected[1])
        if not hasWaist:
            hip_on = (cm_n & (1 << 0)) != 0
            chest_on = (cm_n & (1 << 2)) != 0
            both = hip_on & chest_on
            hip_only = hip_on & (~chest_on)
            if np.any(both):
                rHp = out_view[both, 0, :, :].astype(np.float64)
                rCh = out_view[both, 2, :, :].astype(np.float64)
                qH = _mat3_to_quat_batch(rHp)  # wxyz
                qC = _mat3_to_quat_batch(rCh)  # wxyz
                dot = np.sum(qH * qC, axis=1)
                wc = np.where(dot < 0.0, -0.45, 0.45)[:, None]
                # Kotlin uses Float32 arithmetic for Quaternion blend; fp64 agrees to ~1e-7
                qMid = 0.55 * qH + wc * qC
                # Convert wxyz -> xyzw for _quat_xyzw_to_mat3_batch (which normalizes internally)
                qMid_xyzw = np.stack([qMid[:, 1], qMid[:, 2], qMid[:, 3], qMid[:, 0]], axis=1)
                rWa = _quat_xyzw_to_mat3_batch(qMid_xyzw)
                out_view[both, 1, :, :] = rWa.astype(np.float32)
            if np.any(hip_only):
                out_view[hip_only, 1, :, :] = out_view[hip_only, 0, :, :]

    def computeZpSvf4BellyPinchMask(
        self,
        nFrames: int,
        tSec: np.ndarray,
        aRaw: np.ndarray,
        rAligned: np.ndarray,
        mountOutcome: Any,
        uNomPriors: Optional[Sequence[np.ndarray]],
    ) -> np.ndarray:
        slipBad = np.zeros(nFrames, dtype=np.bool_)
        if nFrames < 20:
            return slipBad
        if not (bool(mountOutcome.confident[0]) and bool(mountOutcome.confident[3]) and bool(mountOutcome.confident[4])):
            return slipBad

        a3 = aRaw[: nFrames * 27].reshape((nFrames, self.NUM_TRACKERS, 3))
        maxAccHip = float(np.max(np.abs(a3[:, 0, :])))
        maxAccLth = float(np.max(np.abs(a3[:, 3, :])))
        maxAccRth = float(np.max(np.abs(a3[:, 4, :])))
        if maxAccHip < 0.05 or maxAccLth < 0.05 or maxAccRth < 0.05:
            return slipBad

        r9 = rAligned[: nFrames * 81].reshape((nFrames, self.NUM_TRACKERS, 9))

        def _filter_pinch_slot(k: int) -> Tuple[np.ndarray, np.ndarray]:
            psi = float(mountOutcome.hmdYawStandRad) + float(mountOutcome.phiRad[k])
            cw = math.cos(psi)
            sw = math.sin(psi)
            ak = a3[:, k, :].astype(np.float64)
            aW = np.empty((nFrames, 3), dtype=np.float64)
            aW[:, 0] = cw * ak[:, 0] + sw * ak[:, 2]
            aW[:, 1] = ak[:, 1]
            aW[:, 2] = -sw * ak[:, 0] + cw * ak[:, 2]
            aW_flat = aW.reshape(nFrames * 3)
            IkMath.zpSvf4AndAccelOptional(
                aW_flat, nFrames, 3, tSec, self.SVF_FC_HZ, self.GAP_RESET_SEC, outFilt=aW_flat, outD2=None
            )
            outAF = aW_flat.astype(np.float32)

            rFlat = r9[:, k, :].astype(np.float64).reshape(nFrames * 9).copy()
            IkMath.zpSvf4AndAccelOptional(
                rFlat, nFrames, 9, tSec, self.SVF_FC_HZ, self.GAP_RESET_SEC, outFilt=None, outD2=rFlat
            )
            outKF = rFlat.astype(np.float32)
            return outAF, outKF

        afHip, kfHip = _filter_pinch_slot(0)
        afThL, kfThL = _filter_pinch_slot(3)

        uL = np.zeros(6, dtype=np.float64)
        uR = np.zeros(6, dtype=np.float64)
        if uNomPriors is not None and len(uNomPriors) > 3:
            uL[:] = np.asarray(uNomPriors[2], dtype=np.float64)[:6]
            uR[:] = np.asarray(uNomPriors[3], dtype=np.float64)[:6]
        else:
            ContinuousMountingCalibrator.defaultLegPrior(2, uL)
            ContinuousMountingCalibrator.defaultLegPrior(3, uR)

        t0 = float(tSec[0])
        tEnd = float(tSec[nFrames - 1])
        valid = ((tSec[:nFrames] - t0) > self.SVF_EDGE_TRIM_S) & ((tEnd - tSec[:nFrames]) > self.SVF_EDGE_TRIM_S)
        if nFrames > 1:
            dt_step = np.diff(tSec[:nFrames])
            valid[1:] &= dt_step <= self.GAP_RESET_SEC
            valid[:-1] &= dt_step <= self.GAP_RESET_SEC

        afHip3 = afHip.reshape((nFrames, 3)).astype(np.float64)
        kfHip33 = kfHip.reshape((nFrames, 3, 3)).astype(np.float64)
        afThL3 = afThL.reshape((nFrames, 3)).astype(np.float64)
        kfThL33 = kfThL.reshape((nFrames, 3, 3)).astype(np.float64)

        hl = afHip3 + np.einsum("nij,j->ni", kfHip33, uL[:3])
        tl = afThL3 + np.einsum("nij,j->ni", kfThL33, uL[3:6])
        rlArr = np.zeros(nFrames, dtype=np.float32)
        rlArr[valid] = np.linalg.norm(hl[valid] - tl[valid], axis=1).astype(np.float32)

        afThR, kfThR = _filter_pinch_slot(4)
        afThR3 = afThR.reshape((nFrames, 3)).astype(np.float64)
        kfThR33 = kfThR.reshape((nFrames, 3, 3)).astype(np.float64)
        hr = afHip3 + np.einsum("nij,j->ni", kfHip33, uR[:3])
        tr = afThR3 + np.einsum("nij,j->ni", kfThR33, uR[3:6])
        rrArr = np.zeros(nFrames, dtype=np.float64)
        rrArr[valid] = np.linalg.norm(hr[valid] - tr[valid], axis=1)

        rSvf = np.zeros(nFrames, dtype=np.float64)
        rSvf[valid] = 0.5 * (rlArr[valid].astype(np.float64) + rrArr[valid])
        maxSnap = float(np.max(rSvf)) if nFrames > 0 else 0.0
        snapIndices = np.flatnonzero(valid & (rSvf > self.SLIP_SNAP_THRESH_MPS2))

        if maxSnap <= self.SLIP_SNAP_THRESH_MPS2 or snapIndices.size == 0:
            return slipBad

        events: List[int] = [int(snapIndices[0])]
        for m in range(1, snapIndices.size):
            idxS = int(snapIndices[m])
            if float(tSec[idxS]) - float(tSec[events[-1]]) > 1.5:
                events.append(idxS)

        rHp = r9[:, 0, :].astype(np.float64)
        rWa = r9[:, 1, :].astype(np.float64)
        dot_hw = np.clip(rHp[:, 1] * rWa[:, 1] + rHp[:, 4] * rWa[:, 4] + rHp[:, 7] * rWa[:, 7], -1.0, 1.0)
        hpWaDeg = np.arccos(dot_hw) * self.RAD_TO_DEG
        outMed = IkMath.medianInPlace(hpWaDeg.copy(), nFrames)
        maskedPair = False

        t_n = tSec[:nFrames]
        for j in range(len(events) - 1):
            ta = float(t_n[events[j]])
            tb = float(t_n[events[j + 1]])
            if 1.0 <= (tb - ta) <= 45.0:
                in_span = (t_n >= ta - 0.5) & (t_n <= tb + 0.5)
                cnt = int(np.count_nonzero(in_span))
                if cnt > 0:
                    spanMed = IkMath.medianInPlace(hpWaDeg[in_span].copy(), cnt)
                    if abs(spanMed - outMed) >= 5.0:
                        slipBad[in_span] = True
                        maskedPair = True

        if not maskedPair:
            for ev in events:
                te = float(t_n[ev])
                slipBad[np.abs(t_n - te) <= 1.5] = True

        return slipBad

    def solveHeadNeckClean(
        self,
        n: int,
        tSec: np.ndarray,
        ph: np.ndarray,
        rH: np.ndarray,
        rAligned: np.ndarray,
        defaultNeck: float,
        defaultHeadShift: float,
        lTorsoEst: float,
    ) -> Tuple[float, float, int]:
        if n < 25:
            return (defaultNeck, defaultHeadShift, 0)

        t_n = tSec[:n]
        dts = np.maximum(1e-3, np.diff(t_n))
        dtMed = _clamp(IkMath.medianInPlace(dts.copy(), n - 1), 0.004, 0.20)
        half = max(1, int(0.075 / dtMed + 0.5))

        ph_n3 = ph[: n * 3].reshape((n, 3))
        rH_n9 = rH[: n * 9].reshape((n, 9))
        pNeckX = ph_n3[:, 0] + defaultHeadShift * rH_n9[:, 2] - defaultNeck * rH_n9[:, 1]
        pNeckZ = ph_n3[:, 2] + defaultHeadShift * rH_n9[:, 8] - defaultNeck * rH_n9[:, 7]

        idx_all = np.arange(n, dtype=np.int64)
        i0 = np.maximum(0, idx_all - half)
        i1 = np.minimum(n - 1, idx_all + half)
        dtW = np.maximum(t_n[i1] - t_n[i0], 1e-3)
        neckSpd = np.hypot(pNeckX[i1] - pNeckX[i0], pNeckZ[i1] - pNeckZ[i0]) / dtW

        # Vectorized angular speeds matching IkMath.angSpeedDegFlat
        dt_step = np.diff(t_n)
        valid_step = (dt_step > 0.0) & (dt_step <= self.GAP_RESET_SEC)
        safe_dt = np.where(valid_step, dt_step, 1.0)

        wH = np.zeros(n, dtype=np.float64)
        wC = np.zeros(n, dtype=np.float64)
        wHip = np.zeros(n, dtype=np.float64)

        trH = np.sum(rH_n9[:-1] * rH_n9[1:], axis=1)
        wH[1:] = np.where(valid_step, np.arccos(np.clip((trH - 1.0) * 0.5, -1.0, 1.0)) * self.RAD_TO_DEG / safe_dt, 0.0)

        rAl_n81 = rAligned[: n * 81].reshape((n, 81))
        rC_9 = rAl_n81[:, 2 * 9 : 3 * 9].astype(np.float64)
        trC = np.sum(rC_9[:-1] * rC_9[1:], axis=1)
        wC[1:] = np.where(valid_step, np.arccos(np.clip((trC - 1.0) * 0.5, -1.0, 1.0)) * self.RAD_TO_DEG / safe_dt, 0.0)

        rHp_9 = rAl_n81[:, 0 * 9 : 1 * 9].astype(np.float64)
        trHp = np.sum(rHp_9[:-1] * rHp_9[1:], axis=1)
        wHip[1:] = np.where(valid_step, np.arccos(np.clip((trHp - 1.0) * 0.5, -1.0, 1.0)) * self.RAD_TO_DEG / safe_dt, 0.0)

        upright = np.zeros(n, dtype=np.bool_)
        wHRad = wH[1:] * (math.pi / 180.0)
        neckSpdMax = 0.16 + 0.04 * np.minimum(wHRad, 4.0)
        f94 = np.float32(0.94)
        up_1 = (
            valid_step
            & (rAl_n81[1:, 2 * 9 + 4] > f94)
            & (rAl_n81[1:, 3 * 9 + 4] > f94)
            & (rAl_n81[1:, 4 * 9 + 4] > f94)
            & (neckSpd[1:] < neckSpdMax)
            & (wH[1:] <= 360.0)
        )
        upright[1:] = up_1
        matched_mask = up_1 & (wH[1:] > 25.0) & (wC[1:] < 12.0) & (wHip[1:] < 10.0)
        matchedIdx = np.flatnonzero(matched_mask) + 1
        if matchedIdx.size < 15:
            return (defaultNeck, defaultHeadShift, 0)

        bouts: List[np.ndarray] = []

        def _finalize_bout(cur: List[int]) -> None:
            if not cur or (float(t_n[cur[-1]]) - float(t_n[cur[0]])) < 0.65:
                return
            seg_range = np.arange(cur[0], cur[-1] + 1, dtype=np.int64)
            keep = upright[seg_range] & (wC[seg_range] < 16.0)
            expanded = seg_range[keep]
            if expanded.size >= 15 and (float(t_n[expanded[-1]]) - float(t_n[expanded[0]])) >= 0.65:
                bouts.append(expanded)

        curBout: List[int] = [int(matchedIdx[0])]
        for m in range(1, matchedIdx.size):
            k = int(matchedIdx[m])
            prevK = curBout[-1]
            if float(t_n[k]) - float(t_n[prevK]) <= 0.8:
                curBout.append(k)
            else:
                _finalize_bout(curBout)
                curBout = [k]
        _finalize_bout(curBout)

        if not bouts:
            return (defaultNeck, defaultHeadShift, 0)

        totDur = sum(float(t_n[b[-1]]) - float(t_n[b[0]]) for b in bouts)
        totalN = sum(int(b.size) for b in bouts)
        if totDur < self.HN_MIN_TOTAL_DUR_S or totalN == 0:
            return (defaultNeck, defaultHeadShift, 0)

        dr1 = np.empty((totalN, 3), dtype=np.float64)
        dr2 = np.empty((totalN, 3), dtype=np.float64)
        dptc = np.empty((totalN, 3), dtype=np.float64)
        rH_33 = rH_n9.reshape((n, 3, 3))
        rAl_f64 = rAl_n81.reshape((n, 9, 3, 3)).astype(np.float64)
        outIdx = 0

        for b in bouts:
            nb = int(b.size)
            uTo = (
                0.57143 * rAl_f64[b, 2, :, 1]
                + 0.35714 * rAl_f64[b, 1, :, 1]
                + 0.07143 * rAl_f64[b, 0, :, 1]
            )
            bptc = ph_n3[b] - lTorsoEst * uTo
            br1 = rH_33[b, :, 1]
            br2 = rH_33[b, :, 2]
            dr1[outIdx : outIdx + nb] = br1 - np.mean(br1, axis=0)
            dr2[outIdx : outIdx + nb] = br2 - np.mean(br2, axis=0)
            dptc[outIdx : outIdx + nb] = bptc - np.mean(bptc, axis=0)
            outIdx += nb

        y1 = dr1[:, 1]
        y2 = dr2[:, 1]
        m1 = float(np.mean(y1))
        m2 = float(np.mean(y2))
        std1 = math.sqrt(max(0.0, float(np.mean(y1 * y1)) - m1 * m1))
        std2 = math.sqrt(max(0.0, float(np.mean(y2 * y2)) - m2 * m2))
        dyExc = std1 + std2
        if dyExc < self.HN_MIN_DY_EXC:
            return (defaultNeck, defaultHeadShift, 0)

        c0 = dr1.reshape(-1)
        c1 = dr2.reshape(-1)
        y_vec = -dptc.reshape(-1)
        h0 = -defaultNeck
        h1 = defaultHeadShift
        weights = np.ones(totalN * 3, dtype=np.float64)
        fScale = 0.015
        p0 = 0.015 * totalN
        for _it in range(8):
            wc0 = weights * c0
            wc1 = weights * c1
            a00 = p0 + float(np.dot(wc0, c0))
            a01 = float(np.dot(wc0, c1))
            a11 = p0 + float(np.dot(wc1, c1))
            b0 = p0 * (-defaultNeck) + float(np.dot(wc0, y_vec))
            b1 = p0 * defaultHeadShift + float(np.dot(wc1, y_vec))
            det = a00 * a11 - a01 * a01
            if abs(det) < 1e-12:
                break
            h0 = _clamp((a11 * b0 - a01 * b1) / det, -0.18, -0.03)
            h1 = _clamp((-a01 * b0 + a00 * b1) / det, 0.04, 0.20)
            res = c0 * h0 + c1 * h1 - y_vec
            u = np.abs(res) / fScale
            weights = 1.0 / np.sqrt(1.0 + u * u)

        return (-h0, h1, totalN)

    @staticmethod
    def _foot_pos_batch(
        indices: np.ndarray | slice,
        side: int,
        sgn: float,
        ph_n3: np.ndarray,
        rH_n33: np.ndarray,
        rAl_n933_f64: np.ndarray,
        rNkCol1_n3: np.ndarray,
        rChCol1_n3: np.ndarray,
        rWaCol1_n3: np.ndarray,
        neckLength: float,
        headShift: float,
        lCh: float,
        lWa: float,
        lHi: float,
        lTh: float,
        lSn: float,
        wHip: float,
        hAnkM: float,
    ) -> np.ndarray:
        """Vectorized 3D foot-contact position computation matching Kotlin footPosInto (L2713-2762).

        # Replaces per-frame footPosInto scalar loop -> vectorized NumPy fp64
        """
        thSlot = 3 if side == 0 else 4
        shSlot = 5 if side == 0 else 6
        lShRot = max(0.25, lSn - hAnkM)

        pNeck = ph_n3[indices] + rH_n33[indices, :, 2] * headShift - rNkCol1_n3[indices] * neckLength
        pts = (
            pNeck
            - lCh * rChCol1_n3[indices]
            - lWa * rWaCol1_n3[indices]
            - lHi * rAl_n933_f64[indices, 0, :, 1]
            + (wHip * sgn) * rAl_n933_f64[indices, 0, :, 0]
            - lTh * rAl_n933_f64[indices, thSlot, :, 1]
            - lShRot * rAl_n933_f64[indices, shSlot, :, 1]
        )
        pts[:, 1] -= hAnkM
        return pts

    def _detect_clean_planted_bouts(
        self,
        n: int,
        tSec: np.ndarray,
        ph: np.ndarray,
        rH: np.ndarray,
        rAligned: np.ndarray,
        rNkCol1: np.ndarray,
        rChCol1: np.ndarray,
        rWaCol1: np.ndarray,
        freshMask: np.ndarray,
        slipBad: np.ndarray,
        upM: np.ndarray,
        upCnt: int,
        neckLength: float,
        headShift: float,
        lCh: float,
        lWa: float,
        lHip: float,
        lTh: float,
        lSn: float,
        wHip: float,
        hAnkM: float,
        mountConf: Optional[Sequence[bool]],
    ) -> List[_PlantedSegment]:
        if n < 10 or upCnt == 0:
            return []

        t_n = tSec[:n]
        dts = np.maximum(1e-3, np.diff(t_n))
        dtMed = _clamp(IkMath.medianInPlace(dts.copy(), n - 1), 0.004, 0.20)
        half = max(1, int(0.10 / dtMed + 0.5))
        minRun = max(5, int(0.80 / dtMed + 0.5))

        rAl_n81 = rAligned[: n * 81].reshape((n, 81))
        rAl_n933_f64 = rAl_n81.reshape((n, 9, 3, 3)).astype(np.float64)
        ph_n3 = ph[: n * 3].reshape((n, 3))
        rH_n33 = rH[: n * 9].reshape((n, 3, 3))
        rNk_n3 = rNkCol1[: n * 3].reshape((n, 3))
        rCh_n3 = rChCol1[: n * 3].reshape((n, 3))
        rWa_n3 = rWaCol1[: n * 3].reshape((n, 3))

        chTilt = np.arccos(np.clip(rAl_n81[:, 2 * 9 + 4].astype(np.float64), -1.0, 1.0)) * self.RAD_TO_DEG
        thMinY = np.minimum(rAl_n81[:, 3 * 9 + 4], rAl_n81[:, 4 * 9 + 4]).astype(np.float64)
        thTilt = np.arccos(np.clip(thMinY, -1.0, 1.0)) * self.RAD_TO_DEG
        combTilt = chTilt + thTilt

        idx_all = np.arange(n, dtype=np.int64)
        i0 = np.maximum(0, idx_all - half)
        i1 = np.minimum(n - 1, idx_all + half)
        dtWin = np.maximum(t_n[i1] - t_n[i0], 1e-3)

        fm_n = freshMask[:n]
        sb_n = slipBad[:n]
        segs: List[_PlantedSegment] = []

        for side in (0, 1):
            sgn = -0.5 if side == 0 else +0.5
            thBit = (1 << 3) if side == 0 else (1 << 4)
            otherThBit = (1 << 4) if side == 0 else (1 << 3)
            shBit = (1 << 5) if side == 0 else (1 << 6)
            thSlot = 3 if side == 0 else 4
            otherThSlot = 4 if side == 0 else 3
            shSlot = 5 if side == 0 else 6

            pf = self._foot_pos_batch(
                slice(0, n),
                side,
                sgn,
                ph_n3,
                rH_n33,
                rAl_n933_f64,
                rNk_n3,
                rCh_n3,
                rWa_n3,
                neckLength,
                headShift,
                lCh,
                lWa,
                lHip,
                lTh,
                lSn,
                wHip,
                hAnkM,
            )
            pfYUp = pf[upM, 1].copy()
            yStandFoot = IkMath.medianInPlace(pfYUp, upCnt)

            diff_pf = pf[i1] - pf[i0]
            vel = np.linalg.norm(diff_pf, axis=1) / dtWin

            requiredFresh = (1 << 0) | (1 << 2) | thBit | shBit
            skipTiltedUnmountedShin = (
                mountConf is not None
                and (not bool(mountConf[5 + side]))
                and bool(mountConf[5 + (1 - side)])
            )
            rShY = rAl_n81[:, shSlot * 9 + 4].astype(np.float64)
            freshOk = (fm_n & requiredFresh) == requiredFresh
            hipOk = rAl_n81[:, 0 * 9 + 4] > np.float32(-0.25)
            thOk = (rAl_n81[:, thSlot * 9 + 4] > np.float32(0.14)) & (
                ((fm_n & otherThBit) == 0) | (rAl_n81[:, otherThSlot * 9 + 4] > np.float32(0.0))
            )
            shOk = rShY > 0.45
            shinMountedOk = np.ones(n, dtype=np.bool_) if not skipTiltedUnmountedShin else (rShY > 0.966)
            velOk = vel < 0.25
            flOk = np.abs(pf[:, 1] - yStandFoot) < 0.28
            mask = freshOk & (~sb_n) & hipOk & thOk & shOk & shinMountedOk & velOk & flOk

            i = 0
            while i < n:
                if not mask[i]:
                    i += 1
                    continue
                a = i
                i += 1
                while i < n and mask[i] and (float(t_n[i]) - float(t_n[i - 1])) <= 0.30:
                    i += 1
                b = i
                durS = float(t_n[b - 1]) - float(t_n[a])
                if (b - a) >= minRun or ((b - a) >= 5 and durS >= 0.75):
                    curA = a
                    while curA < b:
                        targetEndT = float(t_n[curA]) + self.MAX_BOUT_DUR_S
                        if float(t_n[b - 1]) <= targetEndT + 3.0:
                            segs.append(_PlantedSegment(side, curA, b))
                            break
                        k0 = curA
                        while k0 < b and float(t_n[k0]) < targetEndT - 3.0:
                            k0 += 1
                        k1 = curA
                        while k1 < b and float(t_n[k1]) < targetEndT + 3.0:
                            k1 += 1
                        k0 = max(curA + minRun, k0)
                        k1 = min(b - minRun, k1)
                        if k1 <= k0:
                            segs.append(_PlantedSegment(side, curA, b))
                            break
                        bestK = k0 + int(np.argmin(combTilt[k0:k1]))
                        segs.append(_PlantedSegment(side, curA, bestK))
                        curA = bestK
        return segs

    @staticmethod
    def _collect_unique_sorted_frame_indices(n: int, segments: Sequence[_PlantedSegment]) -> np.ndarray:
        present = np.zeros(n, dtype=np.bool_)
        for seg in segments:
            present[seg.startIdx : seg.endIdx] = True
        return np.flatnonzero(present)

    def _build_equal_weight_rep1_seg_obs(
        self,
        rAligned: np.ndarray,
        segments: Sequence[_PlantedSegment],
    ) -> List[_SegObs]:
        """Equal-weight per-bout 0.14 rad 15-D voxel Rep1 deduplication.

        Keeps 1 closest-to-centroid representative per occupied voxel per bout, weighted
        1.0 / numBoutsVisitingVoxel <= 1.0 (zero 1/count singleton outlier amplification).
        """
        n_total = rAligned.size // 81
        rAl_n933_f64 = rAligned[: n_total * 81].reshape((n_total, 9, 3, 3)).astype(np.float64)
        voxelBoutCnt: Dict[int, int] = {}
        perSegReps: List[List[Tuple[int, int]]] = []

        for seg in segments:
            side = seg.side
            slots = [0, 1, 2, 3 + side, 5 + side]
            m = seg.endIdx - seg.startIdx
            # Extract (m, 15) feature vectors (col 1 of each slot's rotation matrix).
            # Slice col 1 before fancy-indexing `slots` so NumPy keeps (m, 5, 3) axis order!
            feats = rAl_n933_f64[seg.startIdx : seg.endIdx, :, :, 1][:, slots, :].reshape((m, 15))
            # Match Kotlin Double.roundToInt() = floor(x + 0.5)
            q_vals = np.clip(np.floor(feats / self.POSE_DIV_BIN_RAD + 0.5).astype(np.int64), -7, 7) + 7
            shifts = np.arange(0, 60, 4, dtype=np.int64)
            keys_arr = np.bitwise_or.reduce(q_vals << shifts[None, :], axis=1) | ((side & 1) << 60)

            groups: Dict[int, List[int]] = {}
            for local_i in range(m):
                k_int = int(keys_arr[local_i])
                lst = groups.get(k_int)
                if lst is None:
                    groups[k_int] = [local_i]
                else:
                    lst.append(local_i)

            reps: List[Tuple[int, int]] = []
            for key, local_list in groups.items():
                voxelBoutCnt[key] = voxelBoutCnt.get(key, 0) + 1
                if len(local_list) == 1:
                    rep = seg.startIdx + local_list[0]
                else:
                    sub = feats[local_list]
                    cent = np.mean(sub, axis=0)
                    diffs = sub - cent
                    d2 = np.sum(diffs * diffs, axis=1)
                    best_pos = int(np.argmin(d2))
                    rep = seg.startIdx + local_list[best_pos]
                reps.append((rep, key))
            reps.sort(key=lambda pair: pair[0])
            perSegReps.append(reps)

        out: List[_SegObs] = []
        for s_idx, seg in enumerate(segments):
            reps = perSegReps[s_idx]
            idxArr = np.array([r[0] for r in reps], dtype=np.int64)
            wArr = np.array([1.0 / voxelBoutCnt.get(r[1], 1) for r in reps], dtype=np.float64)
            out.append(_SegObs(seg.side, idxArr, wArr))
        return out

    def evalPlantedJacobianSvs(
        self,
        segObs: Sequence[_SegObs],
        rAligned: np.ndarray,
        rChCol1: np.ndarray,
        rWaCol1: np.ndarray,
        fracCh: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute sumW-normalized 2-D and 3-D Jacobian singular values across planted segments.

        # Replaces nested segment loop -> vectorized NumPy weighted Gram accumulation
        """
        n_total = rAligned.size // 81
        rAl_n933_f64 = rAligned[: n_total * 81].reshape((n_total, 9, 3, 3)).astype(np.float64)
        rCh_n3 = rChCol1[: n_total * 3].reshape((n_total, 3))
        rWa_n3 = rWaCol1[: n_total * 3].reshape((n_total, 3))

        gram3 = np.zeros((3, 3), dtype=np.float64)
        totalW = 0.0
        oneMinusCh = 1.0 - fracCh

        for seg in segObs:
            idxs = seg.indices
            ws = seg.weights
            m = idxs.size
            if m < 3:
                continue
            sumW = float(np.sum(ws))
            if sumW <= 1e-12:
                continue
            side = seg.side
            thSlot = 3 if side == 0 else 4
            shSlot = 5 if side == 0 else 6

            j0 = -(fracCh * rCh_n3[idxs] + oneMinusCh * rWa_n3[idxs])  # (m, 3)
            j1 = -rAl_n933_f64[idxs, thSlot, :, 1]  # (m, 3)
            j2 = -rAl_n933_f64[idxs, shSlot, :, 1]  # (m, 3)
            J = np.stack([j0, j1, j2], axis=2)  # (m, 3, 3) = (frame, axis, col)
            mJ = np.tensordot(ws, J, axes=(0, 0)) / sumW  # (3, 3)
            Jd = (J - mJ[None, :, :]) * 100.0  # (m, 3, 3)
            # gram3 += sum_{m, a} ws[m] * Jd[m, a, :]^T Jd[m, a, :]
            gram3 += np.einsum("m,mac,mad->cd", ws, Jd, Jd)
            totalW += sumW

        gram2 = gram3[:2, :2].copy()
        sv2p = self._sym_gram_singular_values_desc(gram2.reshape(4), 2, totalW)
        sv3p = self._sym_gram_singular_values_desc(gram3.reshape(9), 3, totalW)
        return (sv2p, sv3p)

    def _eval_foot_slide_rms_cm(
        self,
        ph: np.ndarray,
        rH: np.ndarray,
        rAligned: np.ndarray,
        rNkCol1: np.ndarray,
        rChCol1: np.ndarray,
        rWaCol1: np.ndarray,
        neckLength: float,
        headShift: float,
        lCh: float,
        lWa: float,
        lHip: float,
        lTh: float,
        lSn: float,
        wHip: float,
        hAnkM: float,
        segments: Sequence[_PlantedSegment],
    ) -> float:
        n_total = rAligned.size // 81
        ph_n3 = ph[: n_total * 3].reshape((n_total, 3))
        rH_n33 = rH[: n_total * 9].reshape((n_total, 3, 3))
        rAl_n933_f64 = rAligned[: n_total * 81].reshape((n_total, 9, 3, 3)).astype(np.float64)
        rNk_n3 = rNkCol1[: n_total * 3].reshape((n_total, 3))
        rCh_n3 = rChCol1[: n_total * 3].reshape((n_total, 3))
        rWa_n3 = rWaCol1[: n_total * 3].reshape((n_total, 3))

        sumSq = 0.0
        cnt = 0
        for seg in segments:
            m = seg.endIdx - seg.startIdx
            if m < 5:
                continue
            sgn = -0.5 if seg.side == 0 else +0.5
            pts = self._foot_pos_batch(
                slice(seg.startIdx, seg.endIdx),
                seg.side,
                sgn,
                ph_n3,
                rH_n33,
                rAl_n933_f64,
                rNk_n3,
                rCh_n3,
                rWa_n3,
                neckLength,
                headShift,
                lCh,
                lWa,
                lHip,
                lTh,
                lSn,
                wHip,
                hAnkM,
            )
            mean_pt = np.mean(pts, axis=0)
            diff_cm = (pts - mean_pt) * 100.0
            sumSq += float(np.sum(diff_cm * diff_cm))
            cnt += m
        return math.sqrt(sumSq / cnt) if cnt > 0 else 0.0

    def solveLowerBodyIrlsV2(
        self,
        startParams: np.ndarray,
        initRefParams: np.ndarray,
        segObs: Sequence[_SegObs],
        ph: np.ndarray,
        rH: np.ndarray,
        rAligned: np.ndarray,
        rNkCol1: np.ndarray,
        rChCol1: np.ndarray,
        rWaCol1: np.ndarray,
        fracCh: float,
        neckLength: float,
        headShift: float,
        hipLength: float,
        squatConf: float,
        shinObsConf: float,
        ankleOffsetM: float,
        standingEyeTargetM: Optional[float] = None,
        standingFloorAlpha: float = 0.0,
    ) -> np.ndarray:
        """Floor-height-invariant damped Gauss-Newton Huber->Cauchy IRLS solver for
        x = [L_sp, d_spl, L_th, L_sn, w_hip] using curved-spine FK & equal-weight Rep1 observations.
        """
        lb = np.array([0.38, -0.06, 0.32, 0.36, 0.18], dtype=np.float64)
        ub = np.array([0.78, +0.06, 0.58, 0.66, 0.34], dtype=np.float64)
        x = np.clip(np.asarray(startParams, dtype=np.float64).copy(), lb, ub)
        oneMinusCh = 1.0 - fracCh
        squatC = _clamp(squatConf, 0.0, 1.0)
        shinC = _clamp(shinObsConf, 0.0, 1.0)

        nEff = 0.0
        maxSegLen = 0
        for seg in segObs:
            m = seg.indices.size
            if m > maxSegLen:
                maxSegLen = m
            nEff += float(np.sum(seg.weights))
        if nEff < 20.0 or maxSegLen == 0:
            return x

        n_total = rAligned.size // 81
        ph_n3 = ph[: n_total * 3].reshape((n_total, 3))
        rH_n33 = rH[: n_total * 9].reshape((n_total, 3, 3))
        rAl_n933_f64 = rAligned[: n_total * 81].reshape((n_total, 9, 3, 3)).astype(np.float64)
        rNk_n3 = rNkCol1[: n_total * 3].reshape((n_total, 3))
        rCh_n3 = rChCol1[: n_total * 3].reshape((n_total, 3))
        rWa_n3 = rWaCol1[: n_total * 3].reshape((n_total, 3))

        # Precompute static per-segment Jacobians (constant across IRLS iterations!)
        seg_precomp: List[Tuple[_SegObs, float, np.ndarray, np.ndarray, float]] = []
        for seg in segObs:
            m = seg.indices.size
            if m < 3:
                continue
            sumW = float(np.sum(seg.weights))
            if sumW <= 1e-6:
                continue
            idxs = seg.indices
            ws = seg.weights
            side = seg.side
            sgn = -0.5 if side == 0 else +0.5
            thSlot = 3 if side == 0 else 4
            shSlot = 5 if side == 0 else 6

            j0 = -(fracCh * rCh_n3[idxs] + oneMinusCh * rWa_n3[idxs])
            j1 = -(rCh_n3[idxs] - rWa_n3[idxs])
            j2 = -rAl_n933_f64[idxs, thSlot, :, 1]
            j3 = -rAl_n933_f64[idxs, shSlot, :, 1]
            j4 = sgn * rAl_n933_f64[idxs, 0, :, 0]
            segJ = np.stack([j0, j1, j2, j3, j4], axis=2)  # (m, 3, 5)
            mj = np.tensordot(ws, segJ, axes=(0, 0)) / sumW  # (3, 5)
            segJ_dem_cm = (segJ - mj[None, :, :]) * 100.0  # (m, 3, 5)
            seg_precomp.append((seg, sgn, segJ_dem_cm, ws, sumW))

        xzAxW = 0.25 + 0.75 * squatC
        axW = np.array([xzAxW, 1.0, xzAxW], dtype=np.float64)
        cm2PerM2 = 100.0 * 100.0

        jtJ = np.zeros((5, 5), dtype=np.float64)
        jtR = np.zeros(5, dtype=np.float64)
        delta = np.zeros(5, dtype=np.float64)
        jtJSub = np.zeros(25, dtype=np.float64)
        jtRSub = np.zeros(5, dtype=np.float64)
        gRem = np.zeros(5, dtype=np.float64)
        dTotal = np.zeros(5, dtype=np.float64)
        lo = np.zeros(5, dtype=np.float64)
        hi = np.zeros(5, dtype=np.float64)
        active = np.zeros(5, dtype=np.bool_)
        visitedQ = np.full(243, math.inf, dtype=np.float64)
        cauchyDir = np.zeros(5, dtype=np.float64)
        floorDir = np.array([1.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float64)
        floorComp = np.zeros(5, dtype=np.float64)

        def _accum5(j0: float, j1: float, j2: float, j3: float, j4: float, res: float, w: float) -> None:
            jv = np.array([j0, j1, j2, j3, j4], dtype=np.float64)
            jtR[:] += (w * res) * jv
            jtJ[:, :] += w * np.outer(jv, jv)

        for it in range(18):
            lSp = float(x[0])
            dSpl = float(x[1])
            lTh = float(x[2])
            lSn = float(x[3])
            wHip = float(x[4])
            lCh = fracCh * lSp + dSpl
            lWa = oneMinusCh * lSp - dSpl

            jtJ.fill(0.0)
            jtR.fill(0.0)

            # 1. Torso internal split regularization (d_spl ~ N(0, 1.8 cm))
            pSpl = ((0.20 * nEff) / (1.8 * 1.8)) * cm2PerM2
            jtJ[1, 1] += pSpl
            jtR[1] += pSpl * dSpl

            # 2. Protected hipsWidth prior scaled by solved eye height (~0.26 * H / 1.58, sigma = 1.5 cm)
            wHipPrior = 0.26 * ((lSp + hipLength + lTh + lSn + neckLength) / self.DEFAULT_HEIGHT_M)
            pWh = ((0.25 * nEff) / (1.5 * 1.5)) * cm2PerM2
            jtJ[4, 4] += pWh
            jtR[4] += pWh * (wHip - wHipPrior)

            # 3. Smooth shin-to-thigh anatomical ratio prior (L_sn - 1.18 * L_th ~ N(0, 3.5 cm))
            nRat = (0.35 - 0.31 * shinC) * nEff
            pRat = (nRat / (3.5 * 3.5)) * cm2PerM2
            _accum5(0.0, 0.0, -1.18, 1.0, 0.0, lSn - 1.18 * lTh, pRat)

            # 4. Smooth straight-leg bends-only guard
            bendsBlend = 1.0 - squatC
            if bendsBlend > 1e-4:
                pThSp = ((0.35 * bendsBlend * nEff) / (3.0 * 3.0)) * cm2PerM2
                _accum5(-0.808, 0.0, 1.0, 0.0, 0.0, lTh - 0.808 * lSp, pThSp)

            # 5. Gentle Tikhonov anchor toward initial reference offsets
            pInit = (5.0 / (20.0 * 20.0)) * cm2PerM2
            jtJ[0, 0] += pInit
            jtR[0] += pInit * (lSp - float(initRefParams[0]))
            jtJ[2, 2] += pInit
            jtR[2] += pInit * (lTh - float(initRefParams[2]))

            # 6. Per-bout weighted demeaned 3D foot constancy terms
            # Replaces per-observation accum5 loop -> vectorized NumPy einsum over (m, 3, 5)
            for seg, sgn, segJ_dem_cm, ws, sumW in seg_precomp:
                segPts = self._foot_pos_batch(
                    seg.indices,
                    seg.side,
                    sgn,
                    ph_n3,
                    rH_n33,
                    rAl_n933_f64,
                    rNk_n3,
                    rCh_n3,
                    rWa_n3,
                    neckLength,
                    headShift,
                    lCh,
                    lWa,
                    hipLength,
                    lTh,
                    lSn,
                    wHip,
                    ankleOffsetM,
                )
                mp = np.tensordot(ws, segPts, axes=(0, 0)) / sumW
                resCm = (segPts - mp[None, :]) * 100.0  # (m, 3)

                if it >= 5:
                    rn = np.linalg.norm(resCm, axis=1)
                    medRn = IkMath.medianInPlace(rn.copy(), rn.size)
                    scale = max(2.8, 2.0 * 1.4826 * medRn)
                    invScale2 = 1.0 / (scale * scale)
                    wCauchy = 1.0 / (1.0 + rn * rn * invScale2)
                    wt = (ws * wCauchy)[:, None] * axW[None, :]  # (m, 3)
                else:
                    wHub = 1.0 / np.sqrt(1.0 + (resCm / 2.5) ** 2)
                    wt = ws[:, None] * wHub * axW[None, :]  # (m, 3)

                jtR += np.einsum("ma,map->p", wt * resCm, segJ_dem_cm)
                jtJ += np.einsum("ma,map,maq->pq", wt, segJ_dem_cm, segJ_dem_cm)

            for p in range(5):
                jtJ[p, p] += 5.0

            # 7. Exact Sherman-Morrison rank-1 standing floor-closure calibrated to target pull fraction alpha
            if standingEyeTargetM is not None and standingFloorAlpha > 1e-4:
                floorComp.fill(0.0)
                if self.solveSymmetricLinearSystem(jtJ.reshape(25), floorDir, 5, floorComp):
                    eyeComp = float(floorComp[0]) + float(floorComp[2]) + float(floorComp[3])
                    if eyeComp > 1e-12:
                        alphaClamped = _clamp(standingFloorAlpha, 0.0, 0.995)
                        pFloor = (1.0 / eyeComp) * (alphaClamped / (1.0 - alphaClamped))
                        floorResM = (neckLength + lSp + hipLength + lTh + lSn) - standingEyeTargetM
                        _accum5(1.0, 0.0, 1.0, 1.0, 0.0, floorResM, pFloor)

            lo[:] = np.maximum(-0.04, lb - x)
            hi[:] = np.minimum(0.04, ub - x)
            qpOk = self.solveBoxQp5D(
                hFlat=jtJ.reshape(25),
                g0=jtR,
                lo=lo,
                hi=hi,
                dOut=dTotal,
                active=active,
                gRem=gRem,
                hSub=jtJSub,
                gSub=jtRSub,
                delta=delta,
                visitedQ=visitedQ,
                cauchyDir=cauchyDir,
            )
            if not qpOk:
                break
            nx = np.clip(x + dTotal, lb, ub)
            maxStep = float(np.max(np.abs(nx - x)))
            x[:] = nx
            if maxStep < 1e-4:
                break
        return x

    def solveArmsGuarded(
        self,
        n: int,
        tSec: np.ndarray,
        ph: np.ndarray,
        rH: np.ndarray,
        rAligned: np.ndarray,
        freshMask: np.ndarray,
        hasHandL: np.ndarray,
        hasHandRotL: np.ndarray,
        handPosL: np.ndarray,
        handRotL: np.ndarray,
        handNeedResetL: np.ndarray,
        hasHandR: np.ndarray,
        hasHandRotR: np.ndarray,
        handPosR: np.ndarray,
        handRotR: np.ndarray,
        handNeedResetR: np.ndarray,
        mountOutcome: Any,
        neckLength: float,
        headShift: float,
        curShWidth: float,
        curShDist: float,
        curUarm: float,
        curLarm: float,
        handOffsetY: float,
        handOffsetZ: float,
        maxReachM: float,
    ) -> _ArmSolveResult:
        """Strictly guarded 3-DOF Elbow-Sphere Constancy solver ([L_ua, L_la, shDist])."""
        chestConf = bool(mountOutcome.confident[2])
        lUaConf = bool(mountOutcome.confident[7])
        rUaConf = bool(mountOutcome.confident[8])
        if not chestConf or (not lUaConf and not rUaConf):
            return _ArmSolveResult(
                False,
                curUarm * 100.0,
                curLarm * 100.0,
                curShDist * 100.0,
                curShWidth * 100.0,
                0.0,
                0,
                "Upper-arm IMUs not excited cleanly (kept current)",
            )

        rawCtrlCount = int(np.count_nonzero(hasHandL[:n])) + int(np.count_nonzero(hasHandR[:n]))
        if rawCtrlCount < 30:
            return _ArmSolveResult(
                False,
                curUarm * 100.0,
                curLarm * 100.0,
                curShDist * 100.0,
                curShWidth * 100.0,
                0.0,
                0,
                "Controllers not tracked (kept current)",
            )

        shDist = _clamp(curShDist, 0.04, 0.16)
        shWidth = curShWidth

        ph_n3 = ph[: n * 3].reshape((n, 3))
        rH_n9 = rH[: n * 9].reshape((n, 9))
        pNxAll = ph_n3[:, 0] + rH_n9[:, 2] * headShift - rH_n9[:, 1] * neckLength
        pNyAll = ph_n3[:, 1] + rH_n9[:, 5] * headShift - rH_n9[:, 4] * neckLength
        pNzAll = ph_n3[:, 2] + rH_n9[:, 8] * headShift - rH_n9[:, 7] * neckLength

        rAl_n81 = rAligned[: n * 81].reshape((n, 81))
        tau4 = 1.0 / (2.0 * math.pi * self.ORIENT_FILT_FC_HZ)
        t_n = tSec[:n]
        fm_n = freshMask[:n]

        def _prepare_arm_side(
            armIdx: int,
            sideSgn: float,
            armConf: bool,
            hasHand: np.ndarray,
            hasHandRot: np.ndarray,
            handPos: np.ndarray,
            handRot: np.ndarray,
            handNeedReset: np.ndarray,
        ) -> Optional[_ArmSideData]:
            if not armConf:
                return None
            armBit = 1 << armIdx
            chestBit = 1 << 2
            hp_all = handPos[: n * 3].reshape((n, 3)).astype(np.float64)
            hq_all = handRot[: n * 4].reshape((n, 4)).astype(np.float64)

            # Pre-filter static frame conditions before sequential teleport despike
            elig = hasHand[:n] & ((fm_n & chestBit) != 0) & ((fm_n & armBit) != 0)
            cand_indices = np.flatnonzero(elig)
            if cand_indices.size < 30:
                return None

            hp_c = hp_all[cand_indices]
            hMag = np.linalg.norm(hp_c, axis=1)
            rCh_c = rAl_n81[cand_indices, 2 * 9 : 3 * 9].astype(np.float64)
            shX = pNxAll[cand_indices] + rCh_c[:, 0] * (sideSgn * shWidth) - rCh_c[:, 1] * shDist
            shY = pNyAll[cand_indices] + rCh_c[:, 3] * (sideSgn * shWidth) - rCh_c[:, 4] * shDist
            shZ = pNzAll[cand_indices] + rCh_c[:, 6] * (sideSgn * shWidth) - rCh_c[:, 7] * shDist
            reach = np.sqrt((hp_c[:, 0] - shX) ** 2 + (hp_c[:, 1] - shY) ** 2 + (hp_c[:, 2] - shZ) ** 2)
            geom_ok = (hMag > 1e-4) & (reach >= 0.12) & (reach <= maxReachM)
            cand_indices = cand_indices[geom_ok]
            if cand_indices.size < 30:
                return None

            # Sequential pre-ZP teleport despike matching Kotlin L3521-3531 exactly
            goodIdxList: List[int] = []
            hasLastGood = False
            lastGx = 0.0
            lastGy = 0.0
            lastGz = 0.0
            lastGt = -1e9
            for idx_val in cand_indices:
                i = int(idx_val)
                hpX = float(hp_all[i, 0])
                hpY = float(hp_all[i, 1])
                hpZ = float(hp_all[i, 2])
                ti = float(t_n[i])
                if hasLastGood and (ti - lastGt) <= 0.40:
                    dt = max(ti - lastGt, 0.01)
                    jump = math.sqrt((hpX - lastGx) ** 2 + (hpY - lastGy) ** 2 + (hpZ - lastGz) ** 2)
                    if jump > max(0.08, 3.8 * dt):
                        continue
                goodIdxList.append(i)
                lastGx = hpX
                lastGy = hpY
                lastGz = hpZ
                lastGt = ti
                hasLastGood = True

            m = len(goodIdxList)
            if m < 30:
                return None

            goodIdx = np.array(goodIdxList, dtype=np.int64)
            tg = t_n[goodIdx].copy()
            hpRaw = hp_all[goodIdx].reshape(m * 3).copy()
            hqRaw = hq_all[goodIdx].reshape(m * 4).copy()
            hpFilt = np.zeros(m * 3, dtype=np.float64)
            hqFilt = np.zeros(m * 4, dtype=np.float64)

            hq_m4 = hqRaw.reshape((m, 4))
            qVecSq = np.sum(hq_m4[:, :3] ** 2, axis=1)
            qNormSq = qVecSq + hq_m4[:, 3] ** 2
            hhr_g = hasHandRot[goodIdx]
            rotNonIdentCount = int(
                np.count_nonzero(hhr_g & (qNormSq > 1e-12) & ((qVecSq / np.where(qNormSq > 1e-12, qNormSq, 1.0)) > 1e-8))
            )

            adjStepCount = 0
            noisyJumpCount = 0
            if m > 1:
                dtStep = np.diff(tg)
                adj_mask = (dtStep > 0.0) & (dtStep <= 0.2) & hhr_g[:-1] & hhr_g[1:]
                adjStepCount = int(np.count_nonzero(adj_mask))
                if adjStepCount > 0:
                    prevN = np.maximum(1e-9, np.sqrt(qNormSq[:-1]))
                    curN = np.maximum(1e-9, np.sqrt(qNormSq[1:]))
                    dotH = np.clip(np.abs(np.sum(hq_m4[:-1] * hq_m4[1:], axis=1) / (prevN * curN)), 0.0, 1.0)
                    handJumpDeg = 2.0 * np.arccos(dotH) * self.RAD_TO_DEG
                    big_jump = adj_mask & (handJumpDeg > 30.0)
                    if np.any(big_jump):
                        ua_m9 = rAl_n81[goodIdx, armIdx * 9 : (armIdx + 1) * 9].astype(np.float64)
                        tr_ua = np.sum(ua_m9[:-1] * ua_m9[1:], axis=1)
                        uaJumpDeg = np.arccos(np.clip((tr_ua - 1.0) * 0.5, -1.0, 1.0)) * self.RAD_TO_DEG
                        noisyJumpCount = int(
                            np.count_nonzero(big_jump & (uaJumpDeg < np.maximum(15.0, 0.5 * handJumpDeg)))
                        )

            rCh_g = rAl_n81[goodIdx, 2 * 9 : 3 * 9].astype(np.float64)
            rUa_g = rAl_n81[goodIdx, armIdx * 9 : (armIdx + 1) * 9].astype(np.float64)
            pSh0 = np.empty((m, 3), dtype=np.float64)
            pSh0[:, 0] = pNxAll[goodIdx] + rCh_g[:, 0] * (sideSgn * shWidth)
            pSh0[:, 1] = pNyAll[goodIdx] + rCh_g[:, 3] * (sideSgn * shWidth)
            pSh0[:, 2] = pNzAll[goodIdx] + rCh_g[:, 6] * (sideSgn * shWidth)
            rChY = np.stack([rCh_g[:, 1], rCh_g[:, 4], rCh_g[:, 7]], axis=1).reshape(m * 3)
            rUaY = np.stack([rUa_g[:, 1], rUa_g[:, 4], rUa_g[:, 7]], axis=1).reshape(m * 3)
            needRst = handNeedReset[goodIdx].copy()

            rotPresent = rotNonIdentCount >= max(10, m // 10)
            rotNoisy = adjStepCount > 0 and noisyJumpCount > 0.10 * adjStepCount
            handRotUsable = rotPresent and (not rotNoisy)

            IkMath.zpFiltFiltExact(hpRaw, m, 3, tg, tau4, 0.7071067811865476, self.GAP_RESET_SEC, hpFilt)
            if handRotUsable:
                IkMath.zpFiltFiltQuat(hqRaw, m, 4, 0, tg, tau4, self.GAP_RESET_SEC, hqFilt)
                hrFilt = _quat_xyzw_to_mat3_batch(hqFilt.reshape((m, 4))).reshape(m * 9)
            else:
                hrFilt_33 = np.zeros((m, 3, 3), dtype=np.float64)
                hrFilt_33[:, 0, 0] = 1.0
                hrFilt_33[:, 1, 1] = 1.0
                hrFilt_33[:, 2, 2] = 1.0
                hrFilt = hrFilt_33.reshape(m * 9)

            # Excitation check on smoothed trajectory
            rUaY_m3 = rUaY.reshape((m, 3))
            hpF_m3 = hpFilt.reshape((m, 3))
            mu = np.mean(rUaY_m3, axis=0)
            mp_arm = np.mean(hpF_m3, axis=0)
            muNorm = max(1e-6, float(np.linalg.norm(mu)))
            n_dir = mu / muNorm
            angs = np.arccos(np.clip(rUaY_m3 @ n_dir, -1.0, 1.0)) * self.RAD_TO_DEG
            angs.sort()
            ang95 = float(angs[((m - 1) * 95) // 100])
            du = rUaY_m3 - mu[None, :]
            covU = (du.T @ du).reshape(9)
            svU = self._sym_gram_singular_values_desc(covU, 3, float(m))
            dp = hpF_m3 - mp_arm[None, :]
            posStdCm = math.sqrt(float(np.sum(dp * dp)) / m) * 100.0
            if ang95 < 20.0 or float(svU[1]) < 0.08 or posStdCm < 5.0:
                return None

            return _ArmSideData(goodIdx, hpFilt, hrFilt, pSh0.reshape(m * 3), rChY, rUaY, needRst, handRotUsable)

        sideL = _prepare_arm_side(7, -0.5, lUaConf, hasHandL, hasHandRotL, handPosL, handRotL, handNeedResetL)
        sideR = _prepare_arm_side(8, +0.5, rUaConf, hasHandR, hasHandRotR, handPosR, handRotR, handNeedResetR)
        if sideL is None and sideR is None:
            return _ArmSolveResult(
                False,
                curUarm * 100.0,
                curLarm * 100.0,
                shDist * 100.0,
                shWidth * 100.0,
                0.0,
                0,
                "Stationary or unexcited arms (kept current)",
            )

        def _fit_with_sign_flip(flipExpectedZ: bool, useOpticalZero: bool = False) -> _ArmCandidate:
            pSh0_list: List[np.ndarray] = []
            rChY_list: List[np.ndarray] = []
            rUaY_list: List[np.ndarray] = []
            pw_list: List[np.ndarray] = []

            def _add_dedup_side(sd: _ArmSideData, sideIdx: int) -> None:
                m = sd.indices.size
                hp_m3 = sd.hpFilt.reshape((m, 3))
                hr_m33 = sd.hrFilt.reshape((m, 3, 3))
                pSh0_m3 = sd.pSh0.reshape((m, 3))
                rChY_m3 = sd.rChY.reshape((m, 3))
                rUaY_m3 = sd.rUaY.reshape((m, 3))

                if useOpticalZero:
                    pwSide = hp_m3.copy()
                else:
                    useNegZ = (~sd.needReset) if flipExpectedZ else sd.needReset
                    oz = np.where(useNegZ, -handOffsetZ, +handOffsetZ)
                    pwSide = hp_m3 + hr_m33[:, :, 1] * handOffsetY + hr_m33[:, :, 2] * oz[:, None]

                v = pwSide - (pSh0_m3 - rChY_m3 * shDist)
                vn = np.maximum(1e-6, np.linalg.norm(v, axis=1))
                uSw = v / vn[:, None]

                feats6 = np.concatenate([rUaY_m3, uSw], axis=1)  # (m, 6)
                q_vals = np.clip(np.floor(feats6 / self.ARM_DIV_BIN_RAD + 0.5).astype(np.int64), -7, 7) + 7
                shifts = np.arange(0, 24, 4, dtype=np.int64)
                keys_arr = np.bitwise_or.reduce(q_vals << shifts[None, :], axis=1) | ((sideIdx & 1) << 24)

                groups: Dict[int, List[int]] = {}
                for p in range(m):
                    k_int = int(keys_arr[p])
                    lst = groups.get(k_int)
                    if lst is None:
                        groups[k_int] = [p]
                    else:
                        lst.append(p)

                reps: List[int] = []
                for lis in groups.values():
                    if len(lis) == 1:
                        reps.append(lis[0])
                    else:
                        sub = feats6[lis]
                        cent = np.mean(sub, axis=0)
                        d2 = np.sum((sub - cent) ** 2, axis=1)
                        reps.append(lis[int(np.argmin(d2))])
                reps.sort()
                rep_arr = np.array(reps, dtype=np.int64)
                pSh0_list.append(pSh0_m3[rep_arr])
                rChY_list.append(rChY_m3[rep_arr])
                rUaY_list.append(rUaY_m3[rep_arr])
                pw_list.append(pwSide[rep_arr])

            if sideL is not None:
                _add_dedup_side(sideL, 0)
            if sideR is not None:
                _add_dedup_side(sideR, 1)

            if not pSh0_list:
                return _ArmCandidate(curUarm, curLarm, shDist, 999.0, 999.0, 0, 0, False)

            pSh0A = np.concatenate(pSh0_list, axis=0)
            rChYA = np.concatenate(rChY_list, axis=0)
            rUaYA = np.concatenate(rUaY_list, axis=0)
            pwA = np.concatenate(pw_list, axis=0)
            mObs = pSh0A.shape[0]
            if mObs < 15:
                return _ArmCandidate(curUarm, curLarm, shDist, 999.0, 999.0, mObs, 0, False)

            lua = _clamp(curUarm, 0.15, 0.45)
            lla = _clamp(curLarm, 0.15, 0.45)
            sd_val = shDist
            step3 = np.zeros(3, dtype=np.float64)
            pSd = ((0.15 * mObs) / (4.5 * 4.5)) * 100.0 * 100.0
            j1_arr = np.full(mObs, -100.0, dtype=np.float64)

            for it in range(18):
                v = pwA - (pSh0A - sd_val * rChYA - lua * rUaYA)
                norm = np.maximum(1e-6, np.linalg.norm(v, axis=1))
                u = v / norm[:, None]
                resArr = (norm - lla) * 100.0
                absResArr = np.abs(resArr)
                j0Arr = np.sum(u * rUaYA, axis=1) * 100.0
                j2Arr = np.sum(u * rChYA, axis=1) * 100.0

                medAbs = IkMath.medianInPlace(absResArr.copy(), mObs)
                scaleC = max(2.8, 2.0 * 1.4826 * medAbs)

                if it < 5:
                    wt = 1.0 / np.sqrt(1.0 + (resArr / 2.5) ** 2)
                else:
                    u_c = resArr / scaleC
                    wt = 1.0 / (1.0 + u_c * u_c)

                J3 = np.stack([j0Arr, j1_arr, j2Arr], axis=1)  # (mObs, 3)
                h3 = (J3 * wt[:, None]).T @ J3
                g3 = J3.T @ (wt * resArr)
                h3[2, 2] += pSd
                g3[2] += pSd * (sd_val - shDist)
                h3[0, 0] += 1e-2
                h3[1, 1] += 1e-2
                h3[2, 2] += 1e-2

                if not self.solveSymmetricLinearSystem(h3.reshape(9), g3, 3, step3):
                    break
                nUa = _clamp(lua + _clamp(-float(step3[0]), -0.04, 0.04), 0.15, 0.45)
                nLa = _clamp(lla + _clamp(-float(step3[1]), -0.04, 0.04), 0.15, 0.45)
                nSd = _clamp(sd_val + _clamp(-float(step3[2]), -0.04, 0.04), 0.04, 0.16)
                diff = max(abs(nUa - lua), abs(nLa - lla), abs(nSd - sd_val))
                lua = nUa
                lla = nLa
                sd_val = nSd
                if diff < 1e-5:
                    break

            v = pwA - (pSh0A - sd_val * rChYA - lua * rUaYA)
            norm = np.maximum(1e-6, np.linalg.norm(v, axis=1))
            resArr = (norm - lla) * 100.0
            absResArr = np.abs(resArr)
            dotUa = np.sum(v * rUaYA, axis=1) / norm
            flexDeg = np.arccos(np.clip(-dotUa, -1.0, 1.0)) * self.RAD_TO_DEG
            bentCount = int(np.count_nonzero((flexDeg >= 65.0) & (flexDeg <= 135.0)))

            j0_f = dotUa * 100.0
            J2 = np.stack([j0_f, j1_arr], axis=1)
            gramJ2 = (J2.T @ J2).reshape(4)
            svJ = self._sym_gram_singular_values_desc(gramJ2, 2, float(mObs))
            cond = (float(svJ[0]) / float(svJ[1])) if float(svJ[1]) > 1e-6 else 999.0

            medAbs = IkMath.medianInPlace(absResArr.copy(), mObs)
            inlierCut = max(6.0, 3.0 * medAbs)
            in_mask = absResArr <= inlierCut
            inCnt = int(np.count_nonzero(in_mask))
            if inCnt > 0:
                rmsInCm = math.sqrt(float(np.sum(resArr[in_mask] ** 2)) / inCnt)
            else:
                rmsInCm = math.sqrt(float(np.sum(resArr ** 2)) / mObs)

            svOkCond = cond if (float(svJ[1]) >= 12.0 and cond <= 12.0) else (1000.0 + cond)
            reqBent = int(math.ceil(0.10 * mObs)) if mObs >= 120 else 12
            flexOk = bentCount >= reqBent
            return _ArmCandidate(lua, lla, sd_val, rmsInCm, svOkCond, mObs, bentCount, flexOk)

        def _is_geom_valid_arm_cand(c: _ArmCandidate) -> bool:
            return c.rmsInCm <= 4.0 and (0.152 <= c.lua <= 0.448) and (0.152 <= c.lla <= 0.448)

        def _is_valid_arm_cand(c: _ArmCandidate) -> bool:
            return _is_geom_valid_arm_cand(c) and c.svOkCond < 1000.0 and c.flexOk

        handRotUsable = (sideL is None or sideL.handRotUsable) and (sideR is None or sideR.handRotUsable)
        if not handRotUsable:
            best = _fit_with_sign_flip(flipExpectedZ=False, useOpticalZero=True)
        else:
            candExpected = _fit_with_sign_flip(flipExpectedZ=False, useOpticalZero=False)
            candFlipped = _fit_with_sign_flip(flipExpectedZ=True, useOpticalZero=False)
            bestCtrl = candFlipped if (candFlipped.rmsInCm + 0.3 < candExpected.rmsInCm) else candExpected
            candOpticalZero = _fit_with_sign_flip(flipExpectedZ=False, useOpticalZero=True)
            ctrlRatio = bestCtrl.lla / max(1e-6, bestCtrl.lua)
            optRatio = candOpticalZero.lla / max(1e-6, candOpticalZero.lua)
            if not _is_geom_valid_arm_cand(bestCtrl):
                if _is_valid_arm_cand(candOpticalZero) or (candOpticalZero.rmsInCm + 0.5 < bestCtrl.rmsInCm):
                    best = candOpticalZero
                else:
                    best = bestCtrl
            else:
                pickOptical = (
                    _is_valid_arm_cand(candOpticalZero)
                    and (0.55 <= optRatio <= 1.25)
                    and (
                        ((not (0.68 <= ctrlRatio <= 1.18)) and candOpticalZero.rmsInCm <= bestCtrl.rmsInCm + 0.3)
                        or (candOpticalZero.rmsInCm + 0.8 < bestCtrl.rmsInCm)
                        or (bestCtrl.rmsInCm > 1.0 and candOpticalZero.rmsInCm < 0.6 * bestCtrl.rmsInCm)
                    )
                )
                best = candOpticalZero if pickOptical else bestCtrl

        usedN = (sideL.indices.size if sideL is not None else 0) + (sideR.indices.size if sideR is not None else 0)

        if best.rmsInCm > 4.0:
            return _ArmSolveResult(
                False,
                curUarm * 100.0,
                curLarm * 100.0,
                curShDist * 100.0,
                shWidth * 100.0,
                best.rmsInCm,
                usedN,
                f"High arm sphere error ({best.rmsInCm:.1f} cm > 4 cm; kept current)",
            )
        if best.svOkCond >= 1000.0:
            return _ArmSolveResult(
                False,
                curUarm * 100.0,
                curLarm * 100.0,
                curShDist * 100.0,
                shWidth * 100.0,
                best.rmsInCm,
                usedN,
                "Need shoulder lifts + elbow bends together (kept current)",
            )
        if not best.flexOk:
            return _ArmSolveResult(
                False,
                curUarm * 100.0,
                curLarm * 100.0,
                curShDist * 100.0,
                shWidth * 100.0,
                best.rmsInCm,
                usedN,
                "Need elbow bends in 65..135 deg with shoulder motion (kept current)",
            )
        if not (0.152 <= best.lua <= 0.448) or not (0.152 <= best.lla <= 0.448):
            return _ArmSolveResult(
                False,
                curUarm * 100.0,
                curLarm * 100.0,
                curShDist * 100.0,
                shWidth * 100.0,
                best.rmsInCm,
                usedN,
                "Arm fit hit safety limit (kept current)",
            )

        return _ArmSolveResult(
            ok=True,
            uaCm=best.lua * 100.0,
            laCm=best.lla * 100.0,
            shDistCm=best.sd * 100.0,
            shWidthCm=shWidth * 100.0,
            rmsCm=best.rmsInCm,
            usedFrames=usedN,
            summary=f"Solved from {usedN} samples (sphere RMS {best.rmsInCm:.2f} cm)",
        )


__all__ = [
    "ProportionsStatus",
    "CaptureState",
    "DetectorResult",
    "OffsetDiff",
    "CalibrationProposal",
    "CalibratorSnapshot",
    "PhysicsProportionsCalibrator",
]
