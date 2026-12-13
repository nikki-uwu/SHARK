"""Unified Continuous Full-Rate (160-200 Hz) Zero-Phase Auto-Proportions, SO(3) Auto-Mounting,
Floor-Offset, Role Verification, O_24 Polarity Quarantine, and 3D Strap Warm-Start Calibrator.

1-to-1 wrapper over UnifiedCalibrationSolver (fixed_bone_lengths=False) mirroring
SlimeVR-Server Wave 3 PhysicsProportionsCalibrator.kt with canonical [w, x, y, z] float64 quats.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from shark_py.shark.calib_unified import UnifiedCalibrationSolver
from shark_py.shark.calib_unified_types import (
    BONE_CHEST,
    BONE_HEAD,
    BONE_HIP,
    BONE_HIPS_WIDTH,
    BONE_LOWER_ARM,
    BONE_LOWER_LEG,
    BONE_NECK,
    BONE_SHOULDERS_DISTANCE,
    BONE_SHOULDERS_WIDTH,
    BONE_UPPER_ARM,
    BONE_UPPER_CHEST,
    BONE_UPPER_LEG,
    BONE_WAIST,
    is_custom_calibrated_shoulders_width,
    MAX_BODY_SLOTS,
    NUM_BONES,
    SLOT_L_FOOT,
    SLOT_R_FOOT,
    AccelPolarityDiagnostic,
    CaptureInput,
    DEFAULT_PROPORTIONS_HEIGHT_M,
    PolarityBindingSnapshot,
    ProportionsStatus,
    SolveConfig,
    is_physical_body_imu_base as _is_physical_body_imu_base,
    make_empty_polarity_snapshot,
    record_polarity_snapshot_slot,
    revalidate_polarity_snapshot_in_place,
)
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer, IkSkeletonCaptureHelper
from shark_py.shark.ik_math import solve_spd_cholesky
from shark_py.slimevr.human_skeleton import HumanSkeleton, OFFSET_DEFAULTS, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import Quaternion, clamp, f32, qto_mat3_s
from shark_py.slimevr.tracker import ArmsResetModes, NUM_IMUS, TrackerPosition

RAD_TO_DEG: float = 180.0 / math.pi
DEG_TO_RAD: float = math.pi / 180.0


class CaptureState(Enum):
    IDLE = "IDLE"
    CAPTURING = "CAPTURING"
    SOLVED = "SOLVED"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class DetectorResult:
    status: ProportionsStatus
    maxDiffRawCm: float
    maxDiffScaledCm: float
    currentHeightCm: float

    @property
    def max_diff_raw_cm(self) -> float: return self.maxDiffRawCm
    @property
    def max_diff_scaled_cm(self) -> float: return self.maxDiffScaledCm
    @property
    def current_height_cm(self) -> float: return self.currentHeightCm


@dataclass(frozen=True, slots=True)
class OffsetDiff:
    key: str
    oldCm: float
    proposedCm: float
    deltaCm: float

    @property
    def old_cm(self) -> float: return self.oldCm
    @property
    def proposed_cm(self) -> float: return self.proposedCm
    @property
    def delta_cm(self) -> float: return self.deltaCm


@dataclass(frozen=True, slots=True)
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
    solvedStrapGamma: Optional[np.ndarray] = None
    swapCandidates: List[Any] = field(default_factory=list)
    swapSnrLr: float = 0.0
    swapLrConfident: bool = False
    boneGamma: Optional[Dict[str, float]] = None
    boneSigmaCm: Optional[Dict[str, float]] = None
    rawFloorOffsetM: float = 0.0
    yFloorM: float = 0.0
    yFloorSigmaCm: float = 0.0
    accelPolarityFaults: List[AccelPolarityDiagnostic] = field(default_factory=list)
    mountGamma: Optional[Dict[str, float]] = None
    mountSigmaDeg: Optional[Dict[str, float]] = None
    verifiedRoleSlots: Optional[List[int]] = None
    swapDetected: bool = False
    swapCount: int = 0
    defaultApplySwaps: bool = False
    accelPolarityQuarantinedMask: int = 0
    strapVerifiedMask: int = 0
    strapShiftedMask: int = 0
    strapFitReport: Any = None
    accelPolarityO24Idx: Optional[np.ndarray] = None
    accelPolarityFaultMask: int = 0
    accelPolarityEvaluatedMask: int = 0
    polarityBindingSnapshot: Optional[PolarityBindingSnapshot] = None

    @property
    def hmd_height_cm(self) -> float: return self.hmdHeightCm
    @property
    def eye_height_cm(self) -> float: return self.eyeHeightCm
    @property
    def estimated_full_height_cm(self) -> float: return self.estimatedFullHeightCm
    @property
    def foot_slide_old_cm(self) -> float: return self.footSlideOldCm
    @property
    def foot_slide_new_cm(self) -> float: return self.footSlideNewCm
    @property
    def head_turn_frames(self) -> int: return self.headTurnFrames
    @property
    def squat_bend_frames(self) -> int: return self.squatBendFrames
    @property
    def mounting_available(self) -> bool: return self.mountingAvailable
    @property
    def mounting_applied_count(self) -> int: return self.mountingAppliedCount
    @property
    def mounting_total_count(self) -> int: return self.mountingTotalCount
    @property
    def mounting_skipped_parts(self) -> List[str]: return self.mountingSkippedParts
    @property
    def mounting_mermaid_refined(self) -> bool: return self.mountingMermaidRefined
    @property
    def mounting_summary(self) -> str: return self.mountingSummary
    @property
    def arms_solved(self) -> bool: return self.armsSolved
    @property
    def arm_frames(self) -> int: return self.armFrames
    @property
    def arm_sphere_rms_cm(self) -> float: return self.armSphereRmsCm
    @property
    def arm_summary(self) -> str: return self.armSummary
    @property
    def floor_mismatch_detected(self) -> bool: return self.floorMismatchDetected
    @property
    def estimated_floor_offset_cm(self) -> float: return self.estimatedFloorOffsetCm
    @property
    def proposed_meters(self) -> Dict[SkeletonConfigOffsets, float]: return self.proposedMeters
    @property
    def solved_strap_warm_start(self) -> Optional[Dict[str, np.ndarray]]: return self.solvedStrapWarmStart
    @property
    def solved_strap_gamma(self) -> Optional[np.ndarray]: return self.solvedStrapGamma
    @property
    def swap_candidates(self) -> List[Any]: return self.swapCandidates
    @property
    def swap_snr_lr(self) -> float: return self.swapSnrLr
    @property
    def swap_lr_confident(self) -> bool: return self.swapLrConfident
    @property
    def bone_gamma(self) -> Optional[Dict[str, float]]: return self.boneGamma
    @property
    def bone_sigma_cm(self) -> Optional[Dict[str, float]]: return self.boneSigmaCm
    @property
    def raw_floor_offset_m(self) -> float: return self.rawFloorOffsetM
    @property
    def y_floor_m(self) -> float: return self.yFloorM
    @property
    def y_floor_sigma_cm(self) -> float: return self.yFloorSigmaCm
    @property
    def accel_polarity_faults(self) -> List[AccelPolarityDiagnostic]: return self.accelPolarityFaults
    @property
    def mount_gamma(self) -> Optional[Dict[str, float]]: return self.mountGamma
    @property
    def mount_sigma_deg(self) -> Optional[Dict[str, float]]: return self.mountSigmaDeg
    @property
    def verified_role_slots(self) -> Optional[List[int]]: return self.verifiedRoleSlots


@dataclass(frozen=True, slots=True)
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


def _q4_wxyz(q: Any) -> Tuple[float, float, float, float]:
    if hasattr(q, "w"):
        return (float(q.w), float(q.x), float(q.y), float(q.z))
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _is_non_identity_quat(q4: Tuple[float, float, float, float]) -> bool:
    return (
        abs(q4[1]) > 1e-4
        or abs(q4[2]) > 1e-4
        or abs(q4[3]) > 1e-4
        or abs(abs(q4[0]) - 1.0) > 1e-4
    )


def _get_off(hpm: Any, k: SkeletonConfigOffsets) -> float:
    if hasattr(hpm, "getOffset"):
        return float(hpm.getOffset(k))
    if hasattr(hpm, "offsets"):
        return float(hpm.offsets[int(k)])
    if isinstance(hpm, Mapping) and k in hpm and hpm[k] is not None:
        return float(hpm[k])
    return float(OFFSET_DEFAULTS[int(k)])


def _is_physical_imu_with_accel(tr: Any) -> bool:
    return _is_physical_body_imu_base(tr) and bool(getattr(tr, "is_imu", False)) and bool(getattr(tr, "has_acc", False))


def _skel_11_trackers(skel: Any) -> Tuple[Any, List[Any], Tuple[Any, ...]]:
    head = getattr(skel, "head_tracker", getattr(skel, "headTracker", None))
    pt = getattr(skel, "pos_trackers", None)
    if pt is not None:
        hip = pt[6]
        wa = pt[5]
        ch = pt[4] if pt[4] is not None else pt[3]
        lt, rt, ls, rs = pt[7], pt[8], pt[9], pt[10]
        la, ra = pt[15], pt[16]
        lf, rf = pt[11], pt[12]
    else:
        g = lambda a: getattr(skel, a, None)
        hip, wa = g("hipTracker"), g("waistTracker")
        ch = g("chestTracker") or g("upperChestTracker")
        lt, rt = g("leftUpperLegTracker"), g("rightUpperLegTracker")
        ls, rs = g("leftLowerLegTracker"), g("rightLowerLegTracker")
        la, ra = g("leftUpperArmTracker"), g("rightUpperArmTracker")
        lf, rf = g("leftFootTracker"), g("rightFootTracker")
    t11 = [
        hip if hip is not None else wa,
        wa if hip is not None else None,
        ch,
        lt,
        rt,
        ls,
        rs,
        la,
        ra,
        lf,
        rf,
    ]
    req = (hip or wa, wa or hip, ch, lt, rt, ls, rs)
    return head, t11, req


class PhysicsProportionsCalibrator:
    """Wave 3 unified proportions, SO(3) mounting, floor-offset, and warm-start calibrator."""

    ProportionsStatus = ProportionsStatus
    CaptureState = CaptureState
    DetectorResult = DetectorResult
    OffsetDiff = OffsetDiff
    AccelPolarityDiagnostic = AccelPolarityDiagnostic
    CalibrationProposal = CalibrationProposal
    CalibratorSnapshot = CalibratorSnapshot

    DEFAULT_HEIGHT_M: float = DEFAULT_PROPORTIONS_HEIGHT_M
    EYE_HEIGHT_TO_FULL_RATIO: float = 0.936
    INITIAL_CAP: int = 2048
    MAX_FRAMES: int = 24_000
    MIN_SAMPLE_INTERVAL_NS: int = 5_000_000
    HEARTBEAT_INTERVAL_NS: int = 40_000_000
    SAMPLE_INTERVAL_NS: int = MIN_SAMPLE_INTERVAL_NS
    NUM_TRACKERS: int = NUM_IMUS
    MAX_SLOTS: int = MAX_BODY_SLOTS
    STALE_IMU_NS: int = 100_000_000
    RAD_TO_DEG: float = RAD_TO_DEG

    BODY_PARTS_11: Tuple[str, ...] = (
        "HIP",
        "WAIST",
        "CHEST",
        "LEFT_UPPER_LEG",
        "RIGHT_UPPER_LEG",
        "LEFT_LOWER_LEG",
        "RIGHT_LOWER_LEG",
        "LEFT_UPPER_ARM",
        "RIGHT_UPPER_ARM",
        "LEFT_FOOT",
        "RIGHT_FOOT",
    )
    BONE_KEYS_13: Tuple[str, ...] = (
        "headShift",
        "neckLength",
        "upperChestLength",
        "chestLength",
        "waistLength",
        "hipLength",
        "upperLegLength",
        "lowerLegLength",
        "hipsWidth",
        "shouldersWidth",
        "shouldersDistance",
        "upperArmLength",
        "lowerArmLength",
    )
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
    _HEIGHT_KEYS: Tuple[SkeletonConfigOffsets, ...] = SCALABLE_KEYS[:7]

    @staticmethod
    def isOpticalSafeImu(tr: Any) -> bool:
        """Return True for physical body rotation IMUs; False for external 6-DoF optical/HMD/computed."""
        return (tr is not None) and (not bool(getattr(tr, "is_external_6dof", False))) and _is_physical_body_imu_base(tr)

    is_optical_safe_imu = isOpticalSafeImu

    @classmethod
    def detectStatus(cls, hpm: Any) -> DetectorResult:
        h_m = sum(_get_off(hpm, k) for k in cls._HEIGHT_KEYS)
        sc = (h_m / cls.DEFAULT_HEIGHT_M) if cls.DEFAULT_HEIGHT_M > 0.1 else 1.0
        mr = max(
            abs(_get_off(hpm, k) - float(OFFSET_DEFAULTS[int(k)])) * 100.0
            for k in cls.SCALABLE_KEYS + cls.FIXED_KEYS
        )
        ms = max(
            max(
                abs(_get_off(hpm, k) - float(OFFSET_DEFAULTS[int(k)]) * sc) * 100.0
                for k in cls.SCALABLE_KEYS
            ),
            max(
                abs(_get_off(hpm, k) - float(OFFSET_DEFAULTS[int(k)])) * 100.0
                for k in cls.FIXED_KEYS
            ),
        )
        st = (
            ProportionsStatus.RAW_DEFAULT
            if mr < 0.3
            else (ProportionsStatus.HEIGHT_SCALED_ONLY if ms < 0.8 else ProportionsStatus.CALIBRATED)
        )
        return DetectorResult(st, mr, ms, h_m * 100.0)

    detectStatusFromMap = detect_status = detectStatus

    @classmethod
    def estimateFloorCorrectedHeightScale(cls, phYStand: float, yFloorM: float = 0.0) -> float:
        m = float(phYStand) - float(yFloorM)
        return (m / cls.DEFAULT_HEIGHT_M) if (cls.DEFAULT_HEIGHT_M > 0.1 and m > 0.1) else 1.0

    @staticmethod
    def solveSymmetricLinearSystem(aFlat: np.ndarray, b: np.ndarray, dim: int, xOut: np.ndarray) -> bool:
        d = int(dim)
        return bool(
            solve_spd_cholesky(
                d,
                np.asarray(aFlat, np.float64).ravel(),
                np.asarray(b, np.float64).ravel(),
                xOut,
                np.empty(d * d, dtype=np.float64),
                1e-18,
            )
        )

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.capBuf = IkCaptureBuffer(
            k_slots=self.MAX_SLOTS,
            use_bitmasks=True,
            track_fresh_mask=True,
            include_hand_rot_and_reset=True,
            initial_cap=self.INITIAL_CAP,
            max_frames=self.MAX_FRAMES,
        )
        self.captureHelper = IkSkeletonCaptureHelper(self.MAX_SLOTS)
        self.armsResetModes: List[ArmsResetModes] = [ArmsResetModes.BACK] * self.MAX_SLOTS
        self.slotIsImuFlags = np.ones(self.MAX_SLOTS, dtype=np.bool_)
        self.slotHasAccelFlags = np.ones(self.MAX_SLOTS, dtype=np.bool_)
        self.slotAllowMountingFlags = np.ones(self.MAX_SLOTS, dtype=np.bool_)

        self._cur_m = np.zeros((self.NUM_TRACKERS, 9), dtype=np.float64)
        self._prev_m = np.zeros((self.NUM_TRACKERS, 9), dtype=np.float64)
        self._ref_m = np.zeros((self.NUM_TRACKERS, 9), dtype=np.float64)
        self._cur_h = np.zeros(9, dtype=np.float64)
        self._prev_h = np.zeros(9, dtype=np.float64)
        self.hasLivePrev: bool = False
        self.hasLiveRawRef: bool = False
        self.prevLiveTSec: float = 0.0

        self.captureState: CaptureState = CaptureState.IDLE
        self.lastProposal: Optional[CalibrationProposal] = None
        self.lastError: Optional[str] = None
        self._pendingMountingOutcome: Any = None
        self._lastMountOutcomeForMerge: Any = None
        self._lastCanonicalStrapWarmStart: Optional[Dict[str, np.ndarray]] = None
        self._lastCanonicalStrapGamma: Optional[np.ndarray] = None
        self._lastRawSlotForCanonical: np.ndarray = np.arange(self.MAX_SLOTS, dtype=np.int32)
        self._polSnap: PolarityBindingSnapshot = make_empty_polarity_snapshot(self.MAX_SLOTS)
        self.lastAppliedRolesSwapped: bool = False
        self.last_applied_roles_swapped: bool = False

        self.startNs: int = 0
        self.liveHeadTurnFrames: int = 0
        self.liveSquatBendFrames: int = 0
        self.directSampleStride: int = 1
        self.directSampleIndex: int = 0

    def _release_capture_frames(self) -> None:
        self.capBuf.release()
        self.captureHelper.reset_timing()
        self.directSampleStride = 1
        self.directSampleIndex = 0
        self.hasLivePrev = False
        self.hasLiveRawRef = False
        self.prevLiveTSec = 0.0

    def setSlotImuFlags(self, isImu: Sequence[bool] | np.ndarray, hasAcceleration: Sequence[bool] | np.ndarray) -> None:
        with self._lock:
            n_imu = min(len(isImu), self.MAX_SLOTS)
            n_acc = min(len(hasAcceleration), self.MAX_SLOTS)
            for k in range(n_imu):
                flag = bool(isImu[k])
                self.slotIsImuFlags[k] = flag
                self.slotAllowMountingFlags[k] = flag
            for k in range(n_acc):
                self.slotHasAccelFlags[k] = bool(self.slotIsImuFlags[k]) and bool(hasAcceleration[k])

    set_slot_imu_flags = setSlotImuFlags

    def _begin_capture_locked(self) -> None:
        self._release_capture_frames()
        self.capBuf.ensure_allocated()
        self.armsResetModes = [ArmsResetModes.BACK] * self.MAX_SLOTS
        self.slotIsImuFlags.fill(True)
        self.slotHasAccelFlags.fill(True)
        self.slotAllowMountingFlags.fill(True)
        self._pendingMountingOutcome = None
        self._lastMountOutcomeForMerge = None
        self._lastCanonicalStrapWarmStart = None
        self._lastCanonicalStrapGamma = None
        self._lastRawSlotForCanonical = np.arange(self.MAX_SLOTS, dtype=np.int32)
        self._polSnap = make_empty_polarity_snapshot(self.MAX_SLOTS)
        self.lastProposal = None
        self.lastError = None
        self.startNs = 0
        self.liveHeadTurnFrames = 0
        self.liveSquatBendFrames = 0
        self.captureState = CaptureState.CAPTURING

    def startCapture(self) -> None:
        with self._lock:
            self._begin_capture_locked()

    def cancelCapture(self) -> None:
        with self._lock:
            self._release_capture_frames()
            self.slotIsImuFlags.fill(True)
            self.slotHasAccelFlags.fill(True)
            self.slotAllowMountingFlags.fill(True)
            self.armsResetModes = [ArmsResetModes.BACK] * self.MAX_SLOTS
            self._pendingMountingOutcome = None
            self._lastMountOutcomeForMerge = None
            self._lastCanonicalStrapWarmStart = None
            self._lastCanonicalStrapGamma = None
            self._lastRawSlotForCanonical = np.arange(self.MAX_SLOTS, dtype=np.int32)
            self._polSnap = make_empty_polarity_snapshot(self.MAX_SLOTS)
            self.lastProposal = None
            self.lastError = None
            self.startNs = 0
            self.captureState = CaptureState.IDLE

    def onTrackingPausedOrHmdOutage(self) -> None:
        with self._lock:
            if self.captureState == CaptureState.CAPTURING:
                self.captureHelper.clear_tick_timing()
                self.hasLivePrev = False

    on_tracking_paused_or_hmd_outage = onTrackingPausedOrHmdOutage

    def captureTickFromSkeleton(self, skeleton: Any, nowNs: Optional[int] = None) -> None:
        now_ns = time.perf_counter_ns() if nowNs is None else int(nowNs)
        with self._lock:
            if self.captureState != CaptureState.CAPTURING:
                return
            if bool(getattr(skeleton, "pause_tracking", False)):
                self.onTrackingPausedOrHmdOutage()
                return
            head, t11, req = _skel_11_trackers(skeleton)
            htk = int(getattr(head, "last_data_tick_ns", 0)) if head is not None else 0
            if (
                head is None
                or not (getattr(head, "send_data", False) and getattr(head, "has_pos", False) and getattr(head, "has_rot", False))
                or (htk > 0 and (now_ns - htk) * 1e-6 > 100.0)
            ):
                self.onTrackingPausedOrHmdOutage()
                return
            hp = getattr(head, "pos", None)
            hq = head.get_adjusted_rot() if hasattr(head, "get_adjusted_rot") else getattr(head, "rot", None)
            if (
                hp is None
                or hq is None
                or (not (math.isfinite(float(hp[0])) and math.isfinite(float(hp[1])) and math.isfinite(float(hp[2]))))
                or (not (math.isfinite(float(hq[0])) and math.isfinite(float(hq[1])) and math.isfinite(float(hq[2])) and math.isfinite(float(hq[3]))))
                or (float(hq[0]) * float(hq[0]) + float(hq[1]) * float(hq[1]) + float(hq[2]) * float(hq[2]) + float(hq[3]) * float(hq[3]) <= 1e-24)
            ):
                self.onTrackingPausedOrHmdOutage()
                return
            if any(x is None for x in req):
                return
            self.captureHelper.hand_cache.resolve(skeleton, now_ns)
            for _ht in (self.captureHelper.hand_cache.resolved_l, self.captureHelper.hand_cache.resolved_r):
                if _ht is not None and getattr(_ht, "has_rot", False) and hasattr(_ht, "get_adjusted_rot"):
                    _ht.get_adjusted_rot()
            if not self.captureHelper.capture_tick_from_skeleton(
                skeleton,
                now_ns,
                self.capBuf,
                t_sec=0.0 if self.startNs == 0 else (now_ns - self.startNs) * 1e-9,
                trackers=t11,
                require_finite=False,
                absent_need_reset=False,
            ):
                return
            if self.startNs == 0:
                self.startNs = now_ns
            idx = self.capBuf.count - 1
            cm = int(self.capBuf.conn_mask[idx])
            qr_row = self.capBuf.q_raw[idx]
            for k in range(self.MAX_SLOTS):
                if (cm & (1 << k)) != 0:
                    tr = t11[k]
                    if tr is not None:
                        self.armsResetModes[k] = getattr(tr, "arms_reset_mode", ArmsResetModes.BACK)
                        is_opt = bool(getattr(tr, "is_external_6dof", False))
                        is_imu_s = (not is_opt) and _is_physical_body_imu_base(tr)
                        has_acc_s = is_imu_s and _is_physical_imu_with_accel(tr)
                        self.slotIsImuFlags[k] = is_imu_s
                        self.slotHasAccelFlags[k] = has_acc_s
                        self.slotAllowMountingFlags[k] = bool(getattr(tr, "allow_mounting", True)) and (not is_opt)
                        if has_acc_s:
                            record_polarity_snapshot_slot(self._polSnap, k, tr)
                    if k < self.NUM_TRACKERS:
                        qto_mat3_s(*qr_row[k, :4], self._cur_m[k], 0)
                elif k < self.NUM_TRACKERS:
                    if k < 7 and req[k] is not None and getattr(req[k], "send_data", False):
                        qto_mat3_s(*req[k].raw_rot[:4], self._cur_m[k], 0)
                    else:
                        self._cur_m[k, :] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            qto_mat3_s(*self.capBuf.hmd_rot[idx, :4], self._cur_h, 0)
            self._update_live_counters(float(self.capBuf.t_sec[idx]))

    def addDirectSampleV2(
        self,
        tS: float,
        connectedMask: int,
        phX: float,
        phY: float,
        phZ: float,
        qH: Any,
        qRaw9x4: np.ndarray,
        aRaw9x3: Optional[np.ndarray] = None,
        freshMask: Optional[int] = None,
        hasHandL: bool = False,
        handPosL: Optional[Sequence[float]] = None,
        qHandL: Any = Quaternion.IDENTITY,
        handRawNeedResetL: bool = True,
        hasHandR: bool = False,
        handPosR: Optional[Sequence[float]] = None,
        qHandR: Any = Quaternion.IDENTITY,
        handRawNeedResetR: bool = True,
        armsMode: ArmsResetModes = ArmsResetModes.BACK,
        hasHandRotL: Optional[bool] = None,
        hasHandRotR: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if self.captureState != CaptureState.CAPTURING:
                self._begin_capture_locked()
            seq = self.directSampleIndex
            self.directSampleIndex = seq + 1
            if self.directSampleStride > 1 and (seq & (self.directSampleStride - 1)) != 0:
                return
            self.capBuf.ensure_allocated()
            if self.capBuf.count >= self.MAX_FRAMES:
                self.capBuf.compact_half_in_place()
                self.directSampleStride = min(1024, self.directSampleStride << 1)
                if (seq & (self.directSampleStride - 1)) != 0:
                    return
            q11 = np.zeros((self.MAX_SLOTS, 4), dtype=np.float64)
            q11[:, 0] = 1.0
            a11 = np.zeros((self.MAX_SLOTS, 3), dtype=np.float64)
            q_in = np.asarray(qRaw9x4, dtype=np.float64).ravel()
            k_q = min(self.MAX_SLOTS, q_in.size // 4)
            if k_q > 0:
                q11[:k_q] = q_in[: k_q * 4].reshape((k_q, 4))
            if aRaw9x3 is not None:
                a_in = np.asarray(aRaw9x3, dtype=np.float64).ravel()
                k_a = min(self.MAX_SLOTS, a_in.size // 3)
                if k_a > 0:
                    a11[:k_a] = a_in[: k_a * 3].reshape((k_a, 3))
            qh4 = _q4_wxyz(qH)
            ql4 = _q4_wxyz(qHandL)
            qr4 = _q4_wxyz(qHandR)
            id4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
            hr_l = bool(hasHandL) and (_is_non_identity_quat(ql4) if hasHandRotL is None else bool(hasHandRotL))
            hr_r = bool(hasHandR) and (_is_non_identity_quat(qr4) if hasHandRotR is None else bool(hasHandRotR))
            cm_i = int(connectedMask)
            fm_i = cm_i if freshMask is None else int(freshMask)
            for k in range(self.MAX_SLOTS):
                if (cm_i & (1 << k)) != 0:
                    self.armsResetModes[k] = armsMode
                    if k < self.NUM_TRACKERS:
                        qto_mat3_s(*q11[k, :4], self._cur_m[k], 0)
                elif k < self.NUM_TRACKERS:
                    self._cur_m[k, :] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            qto_mat3_s(*qh4, self._cur_h, 0)
            self.capBuf.append_frame(
                float(tS),
                np.array((phX, phY, phZ), dtype=np.float64),
                np.array(qh4, dtype=np.float64),
                q11,
                a11,
                conn_mask=cm_i,
                fresh_mask=fm_i,
                has_l=bool(hasHandL),
                hand_pos_l=np.asarray(handPosL if (hasHandL and handPosL is not None) else (0.0, 0.0, 0.0), dtype=np.float64),
                has_rot_l=hr_l,
                hand_rot_l=np.array(ql4, dtype=np.float64) if hr_l else id4,
                need_rst_l=bool(handRawNeedResetL),
                has_r=bool(hasHandR),
                hand_pos_r=np.asarray(handPosR if (hasHandR and handPosR is not None) else (0.0, 0.0, 0.0), dtype=np.float64),
                has_rot_r=hr_r,
                hand_rot_r=np.array(qr4, dtype=np.float64) if hr_r else id4,
                need_rst_r=bool(handRawNeedResetR),
            )
            self._update_live_counters(float(tS))

    add_direct_sample_v2 = addDirectSampleV2

    def _update_live_counters(self, t_s: float) -> None:
        if not self.hasLivePrev:
            self._prev_m[:] = self._cur_m
            self._prev_h[:] = self._cur_h
            self.prevLiveTSec = t_s
            self.hasLivePrev = True
            return
        dt = max(t_s - self.prevLiveTSec, 1e-3)
        ang = lambda a, b: math.acos(clamp((float(np.dot(a, b)) - 1.0) * 0.5, -1.0, 1.0)) * RAD_TO_DEG / dt
        wh = ang(self._prev_h, self._cur_h)
        wc = ang(self._prev_m[2], self._cur_m[2])
        whip = ang(self._prev_m[0], self._cur_m[0])
        wlt = ang(self._prev_m[3], self._cur_m[3])
        wrt = ang(self._prev_m[4], self._cur_m[4])
        if (not self.hasLiveRawRef) and max(wh, wc, whip, wlt, wrt) < 15.0:
            self._ref_m[:] = self._cur_m
            self.hasLiveRawRef = True
        ct = lambda k: clamp(
            float(np.dot(self._cur_m[k, 3:6], self._ref_m[k, 3:6])) if self.hasLiveRawRef else float(self._cur_m[k, 4]),
            -1.0,
            1.0,
        )
        uc, uh, ult, urt, uls, urs = ct(2), ct(0), ct(3), ct(4), ct(5), ct(6)
        if uc > 0.92 and ult > 0.92 and urt > 0.92 and wh > 25.0 and wc < 15.0 and whip < 12.0:
            self.liveHeadTurnFrames += 1
        if (uc < 0.94 or ult < 0.94 or urt < 0.94) and uh > -0.25 and uls > 0.45 and urs > 0.45:
            self.liveSquatBendFrames += 1
        self._prev_m[:] = self._cur_m
        self._prev_h[:] = self._cur_h
        self.prevLiveTSec = t_s

    def _capture_duration_sec(self) -> float:
        n = self.capBuf.count
        t = self.capBuf.t_sec
        return (float(t[n - 1]) - float(t[0])) if (t is not None and n >= 2) else 0.0

    def _detach_capture_input(
        self,
        arms_copy: np.ndarray,
        imu_flags_copy: np.ndarray,
        has_acc_flags_copy: np.ndarray,
        prior_o24_copy: Optional[np.ndarray] = None,
        prior_quar_copy: Optional[np.ndarray] = None,
    ) -> Optional[CaptureInput]:
        b = self.capBuf
        n = int(b.count)
        k_slots = int(b.k_slots)
        t_sec = b.t_sec
        hmd_pos = b.hmd_pos
        hmd_rot = b.hmd_rot
        conn_mask = b.conn_mask
        fresh_mask = b.fresh_mask
        q_raw = b.q_raw
        a_raw = b.a_raw
        has_hl = b.has_hand_l
        has_hrl = b.has_hand_rot_l
        hpl = b.hand_pos_l
        hrl = b.hand_rot_l
        hnl = b.hand_need_reset_l
        has_hr = b.has_hand_r
        has_hrr = b.has_hand_rot_r
        hpr = b.hand_pos_r
        hrr = b.hand_rot_r
        hnr = b.hand_need_reset_r
        self._release_capture_frames()
        if (
            t_sec is None
            or hmd_pos is None
            or hmd_rot is None
            or conn_mask is None
            or fresh_mask is None
            or q_raw is None
            or a_raw is None
        ):
            return None
        return CaptureInput(
            n_frames=n,
            k_slots=k_slots,
            t_sec=t_sec[:n],
            hmd_pos=hmd_pos[:n],
            hmd_rot=hmd_rot[:n],
            conn_mask=conn_mask[:n],
            fresh_mask=fresh_mask[:n],
            conn_per_slot=None,
            fresh_per_slot=None,
            q_raw=q_raw[:n],
            a_raw=a_raw[:n],
            has_hand_l=None if has_hl is None else has_hl[:n],
            hand_pos_l=None if hpl is None else hpl[:n],
            has_hand_rot_l=None if has_hrl is None else has_hrl[:n],
            hand_rot_l=None if hrl is None else hrl[:n],
            hand_need_reset_l=None if hnl is None else hnl[:n],
            has_hand_r=None if has_hr is None else has_hr[:n],
            hand_pos_r=None if hpr is None else hpr[:n],
            has_hand_rot_r=None if has_hrr is None else has_hrr[:n],
            hand_rot_r=None if hrr is None else hrr[:n],
            hand_need_reset_r=None if hnr is None else hnr[:n],
            arms_reset_modes=arms_copy,
            slot_mapping=None,
            is_imu=imu_flags_copy,
            has_acceleration=has_acc_flags_copy,
            quat_order="wxyz",
            prior_polarity_o24_idx=prior_o24_copy,
            prior_polarity_quarantined=prior_quar_copy,
        )

    def stopAndSolve(
        self,
        hpm: Any,
        yFloorM: float = 0.0,
        uNomPriors: Optional[Sequence[np.ndarray]] = None,
        usingLearnedU: bool = False,
        blindUnassignedMode: bool = False,
        priorValidMask: int = 0,
        priorRRightOld: Optional[np.ndarray] = None,
        priorHasMnt: Optional[np.ndarray] = None,
        priorPolarityO24Idx: Optional[np.ndarray] = None,
        priorPolarityQuarantined: Optional[np.ndarray] = None,
        polarityBindingSnapshot: Optional[PolarityBindingSnapshot] = None,
    ) -> CalibrationProposal:
        with self._lock:
            if self.captureState != CaptureState.CAPTURING:
                if self.lastProposal is not None:
                    return self.lastProposal
                return self._fail_solve(self.lastError or "Proportions capture is not active.", keep_state=True)
            self._pendingMountingOutcome = None
            n_frames = int(self.capBuf.count)
            total_dur_s = self._capture_duration_sec()
            if n_frames < 8 or total_dur_s < 0.25:
                return self._fail_solve(f"Not enough frames captured ({n_frames}). Record at least 1 second of motion.")

            arms_copy = np.array([int(m) for m in self.armsResetModes], dtype=np.int32)
            imu_copy = self.slotIsImuFlags.copy()
            acc_copy = self.slotHasAccelFlags.copy()
            mount_copy = imu_copy & self.slotAllowMountingFlags
            head_cnt = int(self.liveHeadTurnFrames)
            squat_cnt = int(self.liveSquatBendFrames)
            pol_snap = self._polSnap
            skel_ref = getattr(hpm, "skeleton", hpm)
            cur_t11 = _skel_11_trackers(skel_ref)[1] if hasattr(skel_ref, "pos_trackers") else None
            revalidate_polarity_snapshot_in_place(pol_snap, cur_t11)
            has_snap = any(t is not None for t in pol_snap.trackers)
            prior_o24_copy = pol_snap.prior_o24_ik_math.copy() if has_snap else None
            prior_quar_copy = pol_snap.prior_confirmed_quar.copy() if has_snap else None
            snap_out = pol_snap if has_snap else None
            self._polSnap = make_empty_polarity_snapshot(self.MAX_SLOTS)

            cap_in = self._detach_capture_input(arms_copy, imu_copy, acc_copy, prior_o24_copy, prior_quar_copy)
            if cap_in is None:
                return self._fail_solve(f"Not enough frames captured ({n_frames}). Record at least 1 second of motion.")

            return self._solve_from_capture_input(
                n_frames=n_frames,
                total_dur_s=total_dur_s,
                cap_input=cap_in,
                hpm=hpm,
                y_floor_m=float(yFloorM),
                u_nom_priors=uNomPriors,
                using_learned_u=bool(usingLearnedU),
                live_head_turn_count=head_cnt,
                live_squat_bend_count=squat_cnt,
                run_assigned_swaps=True,
                blind_unassigned_mode=bool(blindUnassignedMode),
                slot_mapping=None,
                slot_mountable_flags=mount_copy,
                prior_valid_mask=int(priorValidMask),
                prior_r_right_old=priorRRightOld,
                prior_has_mnt=priorHasMnt,
                polarity_binding_snapshot=snap_out,
            )

    def solveFromCanonicalArrays(
        self,
        nFrames: int,
        tSec: np.ndarray,
        hmdPosArr: np.ndarray,
        hmdRotArr: np.ndarray,
        connMaskArr: Optional[np.ndarray],
        freshMaskArr: Optional[np.ndarray],
        qRawArr: np.ndarray,
        aRawArr: np.ndarray,
        hasHandLArr: Optional[np.ndarray],
        hasHandRotLArr: Optional[np.ndarray],
        handPosLArr: Optional[np.ndarray],
        handRotLArr: Optional[np.ndarray],
        handNeedRstLArr: Optional[np.ndarray],
        hasHandRArr: Optional[np.ndarray],
        hasHandRotRArr: Optional[np.ndarray],
        handPosRArr: Optional[np.ndarray],
        handRotRArr: Optional[np.ndarray],
        handNeedRstRArr: Optional[np.ndarray],
        armsCopy: Sequence[Any],
        hpm: Any,
        yFloorM: float = 0.0,
        uNomPriors: Optional[Sequence[np.ndarray]] = None,
        usingLearnedU: bool = False,
        liveHeadTurnCount: Optional[int] = None,
        liveSquatBendCount: Optional[int] = None,
        runAssignedSwaps: bool = True,
        kSlots: Optional[int] = None,
        connPerSlot: Optional[np.ndarray] = None,
        freshPerSlot: Optional[np.ndarray] = None,
        slotMapping: Optional[np.ndarray] = None,
        isImuFlags: Optional[np.ndarray] = None,
        hasAccelerationFlags: Optional[np.ndarray] = None,
        blindUnassignedMode: bool = False,
        priorValidMask: int = 0,
        priorRRightOld: Optional[np.ndarray] = None,
        priorHasMnt: Optional[np.ndarray] = None,
        priorPolarityO24Idx: Optional[np.ndarray] = None,
        priorPolarityQuarantined: Optional[np.ndarray] = None,
        polarityBindingSnapshot: Optional[PolarityBindingSnapshot] = None,
    ) -> CalibrationProposal:
        with self._lock:
            n = int(nFrames)
            t = np.asarray(tSec, dtype=np.float64).ravel()[:n]
            total_dur_s = (float(t[n - 1]) - float(t[0])) if n >= 2 else 0.0
            if n < 8 or total_dur_s < 0.25:
                return self._fail_solve(f"Not enough frames captured ({n}). Record at least 1 second of motion.")

            qr_a = np.asarray(qRawArr, dtype=np.float64)
            if kSlots is None:
                if qr_a.ndim == 3:
                    k_eff = int(qr_a.shape[1])
                elif qr_a.size >= n * self.MAX_SLOTS * 4:
                    k_eff = self.MAX_SLOTS
                else:
                    k_eff = self.NUM_TRACKERS
            else:
                k_eff = int(kSlots)

            arms_i32 = np.array([int(m) for m in armsCopy], dtype=np.int32)
            sm_i32 = None if slotMapping is None else np.asarray(slotMapping, dtype=np.int32).ravel()
            imu_b = None if isImuFlags is None else np.asarray(isImuFlags, dtype=np.bool_).ravel()
            acc_b = None if hasAccelerationFlags is None else np.asarray(hasAccelerationFlags, dtype=np.bool_).ravel()

            cap_in = CaptureInput(
                n_frames=n,
                k_slots=k_eff,
                t_sec=t,
                hmd_pos=np.asarray(hmdPosArr, dtype=np.float64),
                hmd_rot=np.asarray(hmdRotArr, dtype=np.float64),
                conn_mask=None if connMaskArr is None else np.asarray(connMaskArr, dtype=np.int32),
                fresh_mask=None if freshMaskArr is None else np.asarray(freshMaskArr, dtype=np.int32),
                conn_per_slot=None if connPerSlot is None else np.asarray(connPerSlot, dtype=np.bool_),
                fresh_per_slot=None if freshPerSlot is None else np.asarray(freshPerSlot, dtype=np.bool_),
                q_raw=qr_a,
                a_raw=np.asarray(aRawArr, dtype=np.float64),
                has_hand_l=None if hasHandLArr is None else np.asarray(hasHandLArr, dtype=np.bool_),
                hand_pos_l=None if handPosLArr is None else np.asarray(handPosLArr, dtype=np.float64),
                has_hand_rot_l=None if hasHandRotLArr is None else np.asarray(hasHandRotLArr, dtype=np.bool_),
                hand_rot_l=None if handRotLArr is None else np.asarray(handRotLArr, dtype=np.float64),
                hand_need_reset_l=None if handNeedRstLArr is None else np.asarray(handNeedRstLArr, dtype=np.bool_),
                has_hand_r=None if hasHandRArr is None else np.asarray(hasHandRArr, dtype=np.bool_),
                hand_pos_r=None if handPosRArr is None else np.asarray(handPosRArr, dtype=np.float64),
                has_hand_rot_r=None if hasHandRotRArr is None else np.asarray(hasHandRotRArr, dtype=np.bool_),
                hand_rot_r=None if handRotRArr is None else np.asarray(handRotRArr, dtype=np.float64),
                hand_need_reset_r=None if handNeedRstRArr is None else np.asarray(handNeedRstRArr, dtype=np.bool_),
                arms_reset_modes=arms_i32,
                slot_mapping=sm_i32,
                is_imu=imu_b,
                has_acceleration=acc_b,
                quat_order="wxyz",
                prior_polarity_o24_idx=None if priorPolarityO24Idx is None else np.asarray(priorPolarityO24Idx, dtype=np.int32),
                prior_polarity_quarantined=None if priorPolarityQuarantined is None else np.asarray(priorPolarityQuarantined, dtype=np.bool_),
            )
            return self._solve_from_capture_input(
                n_frames=n,
                total_dur_s=total_dur_s,
                cap_input=cap_in,
                hpm=hpm,
                y_floor_m=float(yFloorM),
                u_nom_priors=uNomPriors,
                using_learned_u=bool(usingLearnedU),
                live_head_turn_count=self.liveHeadTurnFrames if liveHeadTurnCount is None else int(liveHeadTurnCount),
                live_squat_bend_count=self.liveSquatBendFrames if liveSquatBendCount is None else int(liveSquatBendCount),
                run_assigned_swaps=bool(runAssignedSwaps),
                blind_unassigned_mode=bool(blindUnassignedMode),
                slot_mapping=sm_i32,
                slot_mountable_flags=imu_b,
                prior_valid_mask=int(priorValidMask),
                prior_r_right_old=priorRRightOld,
                prior_has_mnt=priorHasMnt,
                polarity_binding_snapshot=polarityBindingSnapshot,
            )

    def _solve_from_capture_input(
        self,
        *,
        n_frames: int,
        total_dur_s: float,
        cap_input: CaptureInput,
        hpm: Any,
        y_floor_m: float,
        u_nom_priors: Optional[Sequence[np.ndarray]],
        using_learned_u: bool,
        live_head_turn_count: int,
        live_squat_bend_count: int,
        run_assigned_swaps: bool,
        blind_unassigned_mode: bool,
        slot_mapping: Optional[np.ndarray],
        slot_mountable_flags: Optional[np.ndarray],
        prior_valid_mask: int = 0,
        prior_r_right_old: Optional[np.ndarray] = None,
        prior_has_mnt: Optional[np.ndarray] = None,
        polarity_binding_snapshot: Optional[PolarityBindingSnapshot] = None,
    ) -> CalibrationProposal:
        from shark_py.shark.calib_mounting import (
            ContinuousMountingCalibrator,
            FootMountOutcome,
            MountingResult,
            SolveOutcome,
        )

        self._pendingMountingOutcome = None
        self.liveHeadTurnFrames = live_head_turn_count
        self.liveSquatBendFrames = live_squat_bend_count
        if n_frames < 8 or total_dur_s < 0.25:
            return self._fail_solve(f"Not enough frames captured ({n_frames}). Record at least 1 second of motion.")

        solved_cleanly = False
        try:
            det_before = self.detectStatus(hpm)
            O = SkeletonConfigOffsets
            cur_head = _get_off(hpm, O.HEAD)
            cur_neck = _get_off(hpm, O.NECK)
            cur_uch = _get_off(hpm, O.UPPER_CHEST)
            cur_ch = _get_off(hpm, O.CHEST)
            cur_wa = _get_off(hpm, O.WAIST)
            cur_hip = _get_off(hpm, O.HIP)
            cur_ul = _get_off(hpm, O.UPPER_LEG)
            cur_ll = _get_off(hpm, O.LOWER_LEG)
            cur_hw = _get_off(hpm, O.HIPS_WIDTH)
            cur_shw = _get_off(hpm, O.SHOULDERS_WIDTH)
            cur_shd = _get_off(hpm, O.SHOULDERS_DISTANCE)
            cur_ua = _get_off(hpm, O.UPPER_ARM)
            cur_la = _get_off(hpm, O.LOWER_ARM)
            hand_off_y = _get_off(hpm, O.HAND_Y)
            hand_off_z = _get_off(hpm, O.HAND_Z)

            init_bones = np.empty(NUM_BONES, dtype=np.float64)
            init_bones[BONE_HEAD] = cur_head
            init_bones[BONE_NECK] = cur_neck
            init_bones[BONE_UPPER_CHEST] = cur_uch
            init_bones[BONE_CHEST] = cur_ch
            init_bones[BONE_WAIST] = cur_wa
            init_bones[BONE_HIP] = cur_hip
            init_bones[BONE_UPPER_LEG] = cur_ul
            init_bones[BONE_LOWER_LEG] = cur_ll
            init_bones[BONE_HIPS_WIDTH] = cur_hw
            init_bones[BONE_SHOULDERS_WIDTH] = cur_shw
            init_bones[BONE_SHOULDERS_DISTANCE] = cur_shd
            init_bones[BONE_UPPER_ARM] = cur_ua
            init_bones[BONE_LOWER_ARM] = cur_la

            u_arr = None if u_nom_priors is None else np.asarray(u_nom_priors, dtype=np.float64)
            solve_cfg = SolveConfig(
                fixed_bone_lengths=False,
                initial_bone_lengths_m=init_bones,
                prior_status=det_before.status,
                y_floor_hint_m=y_floor_m,
                u_nom_priors=u_arr,
                using_learned_u=using_learned_u,
                enable_o24_polarity_check=True,
                enable_role_verification=run_assigned_swaps,
                blind_unassigned_mode=blind_unassigned_mode,
                enable_drift_splines=True,
                compute_strap_warm_start=True,
                hand_offset_y=hand_off_y,
                hand_offset_z=hand_off_z,
            )
            eff_prior_mask = (
                int(prior_valid_mask)
                if prior_valid_mask != 0
                else (
                    ContinuousMountingCalibrator._compute_prior_valid_mask(u_arr)
                    if (bool(using_learned_u) and u_arr is not None)
                    else 0
                )
            )
            res, fit_report = UnifiedCalibrationSolver.solve_with_strap_fit(
                cap_input,
                solve_cfg,
                prior_u_in_bnew=u_arr if eff_prior_mask != 0 else None,
                prior_valid_mask=eff_prior_mask,
                prior_r_right_old=prior_r_right_old,
                prior_has_mnt=prior_has_mnt,
            )
            cap_input = None  # type: ignore[assignment]
            if not res.solved:
                solved_cleanly = True
                return self._fail_solve(res.message)

            b = res.bone_lengths_m
            s_hd = float(b[BONE_HEAD])
            s_nk = float(b[BONE_NECK])
            s_uch = float(b[BONE_UPPER_CHEST])
            s_ch = float(b[BONE_CHEST])
            s_wa = float(b[BONE_WAIST])
            s_hip = float(b[BONE_HIP])
            s_ul = float(b[BONE_UPPER_LEG])
            s_ll = float(b[BONE_LOWER_LEG])
            s_hw = float(b[BONE_HIPS_WIDTH])
            s_shw = float(b[BONE_SHOULDERS_WIDTH])
            s_shd = float(b[BONE_SHOULDERS_DISTANCE])
            s_ua = float(b[BONE_UPPER_ARM])
            s_la = float(b[BONE_LOWER_ARM])

            proposed_map: Dict[SkeletonConfigOffsets, float] = {
                O.HEAD: f32(s_hd),
                O.NECK: f32(s_nk),
                O.UPPER_CHEST: f32(s_uch),
                O.CHEST: f32(s_ch),
                O.WAIST: f32(s_wa),
                O.HIP: f32(s_hip),
                O.UPPER_LEG: f32(s_ul),
                O.LOWER_LEG: f32(s_ll),
                O.HIPS_WIDTH: f32(s_hw),
            }
            mk = lambda key, old_m, new_m: OffsetDiff(key, old_m * 100.0, new_m * 100.0, (new_m - old_m) * 100.0)
            diffs: List[OffsetDiff] = [
                mk("headShift", cur_head, s_hd),
                mk("neckLength", cur_neck, s_nk),
                mk("upperChestLength", cur_uch, s_uch),
                mk("chestLength", cur_ch, s_ch),
                mk("waistLength", cur_wa, s_wa),
                mk("hipLength", cur_hip, s_hip),
                mk("upperLegLength", cur_ul, s_ul),
                mk("lowerLegLength", cur_ll, s_ll),
                mk("hipsWidth", cur_hw, s_hw),
            ]
            if res.arms_solved:
                proposed_map[O.UPPER_ARM] = f32(s_ua)
                proposed_map[O.LOWER_ARM] = f32(s_la)
                proposed_map[O.SHOULDERS_DISTANCE] = f32(s_shd)
                diffs.append(mk("upperArmLength", cur_ua, s_ua))
                diffs.append(mk("lowerArmLength", cur_la, s_la))
                diffs.append(mk("shouldersDistance", cur_shd, s_shd))
                if (not is_custom_calibrated_shoulders_width(det_before.status, cur_shw)) and abs(s_shw - cur_shw) > 1e-4:
                    proposed_map[O.SHOULDERS_WIDTH] = f32(s_shw)
                    diffs.append(mk("shouldersWidth", cur_shw, s_shw))

            applied_cnt = 0
            total_cnt = 0
            skipped_parts: List[str] = []
            for k in range(self.MAX_SLOTS):
                if bool(res.connected[k]):
                    raw_slot = int(res.raw_slot_for_canonical[k]) if k < res.raw_slot_for_canonical.size else k
                    is_mountable = (
                        bool(slot_mountable_flags[raw_slot])
                        if (slot_mountable_flags is not None and 0 <= raw_slot < slot_mountable_flags.size)
                        else True
                    )
                    if not is_mountable:
                        continue
                    total_cnt += 1
                    if bool(res.mount_confident[k]):
                        applied_cnt += 1
                    else:
                        skipped_parts.append(self.BODY_PARTS_11[k])

            mounting_avail = applied_cnt > 0
            mounting_summary = (
                f"Unified SysID mounting {applied_cnt}/{total_cnt}"
                if not skipped_parts
                else f"Unified SysID mounting {applied_cnt}/{total_cnt} (weak: {', '.join(skipped_parts)})"
            )

            foot_outcomes: Dict[TrackerPosition, FootMountOutcome] = {}
            for slot_f, pos_f in ((SLOT_L_FOOT, TrackerPosition.LEFT_FOOT), (SLOT_R_FOOT, TrackerPosition.RIGHT_FOOT)):
                if bool(res.connected[slot_f]):
                    qf = res.q_raw_stand_eff[slot_f]
                    foot_outcomes[pos_f] = FootMountOutcome(
                        qRawStand=Quaternion(float(qf[0]), float(qf[1]), float(qf[2]), float(qf[3])),
                        phiRad=float(-res.alpha_rad[slot_f]),
                        endDriftRad=float(res.end_drift_rad[slot_f]),
                        confident=bool(res.mount_confident[slot_f]),
                    )

            pol_diags = [
                AccelPolarityDiagnostic(
                    slot=int(f.slot),
                    bodyPart=self.BODY_PARTS_11[int(f.slot)] if 0 <= int(f.slot) < len(self.BODY_PARTS_11) else f"SLOT_{int(f.slot)}",
                    o24Index=int(f.o24_index),
                    label=str(f.label),
                    votes=int(f.votes),
                    r2=float(f.r2),
                    vertCorr=float(f.vert_corr),
                )
                for f in res.accel_polarity_faults
            ]

            raw_slot_map = np.full(ContinuousMountingCalibrator.MAX_SLOTS, -1, dtype=np.int32)
            for c in range(ContinuousMountingCalibrator.MAX_SLOTS):
                orig_raw = int(res.raw_slot_for_canonical[c]) if c < res.raw_slot_for_canonical.size else -1
                if slot_mapping is not None:
                    raw_slot_map[c] = int(slot_mapping[orig_raw]) if (0 <= orig_raw < slot_mapping.size) else -1
                else:
                    raw_slot_map[c] = orig_raw

            mount_res = MountingResult(
                appliedCount=applied_cnt,
                totalCount=total_cnt,
                skippedParts=skipped_parts,
                mermaidRefined=bool(res.mermaid_refined),
                summary=mounting_summary,
            )
            mount_outcome = SolveOutcome(
                valid=mounting_avail,
                standLocked=bool(res.stand_locked),
                qRawStand=[
                    Quaternion(
                        float(res.q_raw_stand_eff[k, 0]),
                        float(res.q_raw_stand_eff[k, 1]),
                        float(res.q_raw_stand_eff[k, 2]),
                        float(res.q_raw_stand_eff[k, 3]),
                    )
                    for k in range(self.NUM_TRACKERS)
                ],
                hmdYawStandRad=float(res.world_yaw_stand_rad),
                phiRad=np.array([-float(res.alpha_rad[k]) for k in range(self.NUM_TRACKERS)], dtype=np.float64),
                peakTiltDeg=np.array(res.peak_tilt_deg[: self.NUM_TRACKERS], dtype=np.float64, copy=True),
                planarity=np.array(res.planarity[: self.NUM_TRACKERS], dtype=np.float64, copy=True),
                confident=np.array(res.mount_confident[: self.NUM_TRACKERS], dtype=np.bool_, copy=True),
                connected=np.array(res.connected[: self.NUM_TRACKERS], dtype=np.bool_, copy=True),
                mermaidRefined=bool(res.mermaid_refined),
                mermaidDeltaDeg=np.array(res.mermaid_delta_deg[: self.NUM_TRACKERS], dtype=np.float64, copy=True),
                walkFwdSamples=int(res.walk_fwd_samples),
                result=mount_res,
                solvedStrapWarmStart=res.strap_warm_start,
                solvedStrapGamma=np.array(res.strap_gamma, dtype=np.float64, copy=True),
                endDriftRad=np.array(res.end_drift_rad[: self.NUM_TRACKERS], dtype=np.float64, copy=True),
                footOutcomes=foot_outcomes if foot_outcomes else None,
                accelPolarityQuarantinedMask=int(res.accel_polarity_quarantined_mask),
                mountSigmaDeg=np.array(res.mount_sigma_deg[: self.NUM_TRACKERS], dtype=np.float64, copy=True),
                mountGamma=np.array(res.mount_gamma[: self.NUM_TRACKERS], dtype=np.float64, copy=True),
                swapCandidates=list(res.swap_candidates),
                verifiedRoleSlots=[int(v) for v in res.predicted_slots.tolist()],
                accelPolarityFaults=pol_diags,
                rawSlotForCanonical=raw_slot_map,
                stanceDyRad=np.array(res.stance_dy_rad[: self.NUM_TRACKERS], dtype=np.float64, copy=True),
                strapFitStatus=np.asarray(fit_report.status_code, dtype=np.int32).copy(),
                strapVerifiedMask=int(fit_report.verified_mask),
                strapShiftedMask=int(fit_report.shifted_mask),
                strapFitReport=fit_report,
                accelPolarityO24Idx=np.array(res.accel_polarity_o24_idx[: self.MAX_SLOTS], dtype=np.int32, copy=True),
                accelPolarityFaultMask=int(getattr(res, "accel_polarity_fault_mask", 0)),
                accelPolarityEvaluatedMask=int(getattr(res, "accel_polarity_evaluated_mask", 0)),
                polarityBindingSnapshot=polarity_binding_snapshot,
            )

            bone_gamma_map = {self.BONE_KEYS_13[j]: float(res.bone_gamma[j]) for j in range(NUM_BONES)}
            bone_sigma_cm_map = {self.BONE_KEYS_13[j]: float(res.bone_sigma_m[j]) * 100.0 for j in range(NUM_BONES)}
            mount_gamma_map: Dict[str, float] = {}
            mount_sigma_deg_map: Dict[str, float] = {}
            for k in range(self.MAX_SLOTS):
                if bool(res.connected[k]):
                    mount_gamma_map[self.BODY_PARTS_11[k]] = float(res.mount_gamma[k])
                    mount_sigma_deg_map[self.BODY_PARTS_11[k]] = float(res.mount_sigma_deg[k])

            eye_cm = float(res.eye_height_m) * 100.0
            full_cm = float(res.estimated_full_height_m) * 100.0
            hmd_cm = eye_cm if res.floor_mismatch_detected else (float(res.hmd_stand_y_m) - y_floor_m) * 100.0
            head_used = int(res.head_turn_frames) if int(res.head_turn_frames) > 0 else live_head_turn_count
            squat_used = int(res.squat_bend_frames) if int(res.squat_bend_frames) > 0 else live_squat_bend_count

            parts_msg = [
                f"Unified SysID solved from {n_frames} frames (iters={res.lm_iterations}, branch={res.floor_branch}",
                f", headTurns={head_used}, squats/bends={squat_used}",
            ]
            if mounting_avail:
                parts_msg.append(f", mounting={applied_cnt}/{total_cnt}")
            if res.arms_solved:
                parts_msg.append(f", arms={s_ua * 100.0:.1f}/{s_la * 100.0:.1f} cm")
            parts_msg.append(f", llGamma={float(res.bone_gamma[BONE_LOWER_LEG]):.2f})")
            summary_msg = "".join(parts_msg)

            from shark_py.shark.blind_tracker_auto_id import defaultApplySwapsForCandidates

            sw_cands = list(res.swap_candidates)
            sw_snr = float(res.swap_snr_lr)
            sw_lrc = bool(res.swap_lr_confident)
            sw_def = defaultApplySwapsForCandidates(sw_cands, sw_snr, hasUnassigned=False)
            prop = CalibrationProposal(
                ok=True,
                message=summary_msg,
                hmdHeightCm=hmd_cm,
                eyeHeightCm=eye_cm,
                estimatedFullHeightCm=full_cm,
                footSlideOldCm=float(res.foot_slide_old_cm),
                footSlideNewCm=float(res.foot_slide_new_cm),
                headTurnFrames=head_used,
                squatBendFrames=squat_used,
                mountingAvailable=mounting_avail,
                mountingAppliedCount=applied_cnt,
                mountingTotalCount=total_cnt,
                mountingSkippedParts=skipped_parts,
                mountingMermaidRefined=bool(res.mermaid_refined),
                mountingSummary=mounting_summary,
                armsSolved=bool(res.arms_solved),
                armFrames=int(res.arm_frames),
                armSphereRmsCm=float(res.arm_rms_cm),
                armSummary=str(res.arm_summary),
                floorMismatchDetected=bool(res.floor_mismatch_detected),
                estimatedFloorOffsetCm=float(res.raw_floor_offset_m) * 100.0,
                diffs=diffs,
                proposedMeters=proposed_map,
                solvedStrapWarmStart=res.strap_warm_start,
                solvedStrapGamma=np.array(res.strap_gamma, dtype=np.float64, copy=True),
                swapCandidates=sw_cands,
                swapSnrLr=sw_snr,
                swapLrConfident=sw_lrc,
                boneGamma=bone_gamma_map,
                boneSigmaCm=bone_sigma_cm_map,
                rawFloorOffsetM=float(res.raw_floor_offset_m),
                yFloorM=float(res.y_floor_m),
                yFloorSigmaCm=float(res.y_floor_sigma_m) * 100.0,
                accelPolarityFaults=pol_diags,
                mountGamma=mount_gamma_map,
                mountSigmaDeg=mount_sigma_deg_map,
                verifiedRoleSlots=[int(v) for v in res.predicted_slots.tolist()],
                swapDetected=len(sw_cands) > 0,
                swapCount=len(sw_cands),
                defaultApplySwaps=sw_def,
                accelPolarityQuarantinedMask=int(res.accel_polarity_quarantined_mask),
                strapVerifiedMask=int(fit_report.verified_mask),
                strapShiftedMask=int(fit_report.shifted_mask),
                strapFitReport=fit_report,
                accelPolarityO24Idx=np.array(res.accel_polarity_o24_idx[: self.MAX_SLOTS], dtype=np.int32, copy=True),
                accelPolarityFaultMask=int(getattr(res, "accel_polarity_fault_mask", 0)),
                accelPolarityEvaluatedMask=int(getattr(res, "accel_polarity_evaluated_mask", 0)),
                polarityBindingSnapshot=polarity_binding_snapshot,
            )
            self._pendingMountingOutcome = mount_outcome
            self._lastMountOutcomeForMerge = mount_outcome
            self._lastCanonicalStrapWarmStart = res.strap_warm_start
            self._lastCanonicalStrapGamma = np.array(res.strap_gamma, dtype=np.float64, copy=True)
            self._lastRawSlotForCanonical = raw_slot_map
            self.lastProposal = prop
            self.captureState = CaptureState.SOLVED
            self.lastError = None
            solved_cleanly = True
            return prop
        finally:
            if not solved_cleanly:
                if self.captureState == CaptureState.CAPTURING:
                    self.captureState = CaptureState.IDLE
                self.lastError = self.lastError or "Proportions calibration failed unexpectedly."
                self.lastProposal = None
                self._pendingMountingOutcome = None
                self._lastMountOutcomeForMerge = None
                self._lastCanonicalStrapWarmStart = None
                self._lastCanonicalStrapGamma = None
                self._lastRawSlotForCanonical = np.arange(self.MAX_SLOTS, dtype=np.int32)
            self._release_capture_frames()
            self.slotIsImuFlags.fill(True)
            self.slotHasAccelFlags.fill(True)
            self.slotAllowMountingFlags.fill(True)
            self.armsResetModes = [ArmsResetModes.BACK] * self.MAX_SLOTS
            self.startNs = 0

    def getLastSolvedStrapWarmStart(
        self,
        rolesSwappedToCanonical: bool = False,
    ) -> Optional[Dict[str, np.ndarray]]:
        with self._lock:
            raw_ws = (
                getattr(self._pendingMountingOutcome, "solvedStrapWarmStart", None)
                or self._lastCanonicalStrapWarmStart
                or (self.lastProposal.solvedStrapWarmStart if self.lastProposal is not None else None)
            )
            if raw_ws is None:
                return None
            if rolesSwappedToCanonical:
                return raw_ws
            raw_map = (
                getattr(self._pendingMountingOutcome, "rawSlotForCanonical", None)
                if self._pendingMountingOutcome is not None
                else None
            )
            if raw_map is None:
                raw_map = self._lastRawSlotForCanonical
            from shark_py.shark.calib_mounting import ContinuousMountingCalibrator

            return ContinuousMountingCalibrator.filterStrapWarmStartForUnswapped(raw_ws, raw_map)

    get_last_solved_strap_warm_start = getLastSolvedStrapWarmStart

    def getLastSolvedStrapGamma(self) -> Optional[np.ndarray]:
        with self._lock:
            gam = getattr(self._pendingMountingOutcome, "solvedStrapGamma", None)
            if gam is None:
                gam = self._lastCanonicalStrapGamma
            if gam is None and self.lastProposal is not None:
                gam = self.lastProposal.solvedStrapGamma
            return None if gam is None else np.array(gam, dtype=np.float64, copy=True)

    get_last_solved_strap_gamma = getLastSolvedStrapGamma

    def getLastRawSlotForCanonical(self) -> np.ndarray:
        with self._lock:
            raw_map = (
                getattr(self._pendingMountingOutcome, "rawSlotForCanonical", None)
                if self._pendingMountingOutcome is not None
                else None
            )
            if raw_map is None:
                raw_map = self._lastRawSlotForCanonical
            return np.array(raw_map, dtype=np.int32, copy=True)

    get_last_raw_slot_for_canonical = getLastRawSlotForCanonical

    def getLastAccelPolarityQuarantinedMask(self) -> int:
        with self._lock:
            if self._pendingMountingOutcome is not None:
                return int(getattr(self._pendingMountingOutcome, "accelPolarityQuarantinedMask", 0))
            if self.lastProposal is not None:
                return int(getattr(self.lastProposal, "accelPolarityQuarantinedMask", 0))
            return 0

    get_last_accel_polarity_quarantined_mask = getLastAccelPolarityQuarantinedMask

    def getLastAccelPolarityO24Idx(self) -> Optional[np.ndarray]:
        with self._lock:
            arr = (
                getattr(self._pendingMountingOutcome, "accelPolarityO24Idx", None)
                if self._pendingMountingOutcome is not None
                else None
            )
            if arr is None and self.lastProposal is not None:
                arr = getattr(self.lastProposal, "accelPolarityO24Idx", None)
            return None if arr is None else np.array(arr, dtype=np.int32, copy=True)

    get_last_accel_polarity_o24_idx = getLastAccelPolarityO24Idx

    def getLastAccelPolarityFaultMask(self) -> int:
        with self._lock:
            if self._pendingMountingOutcome is not None:
                return int(getattr(self._pendingMountingOutcome, "accelPolarityFaultMask", 0))
            if self.lastProposal is not None:
                return int(getattr(self.lastProposal, "accelPolarityFaultMask", 0))
            return 0

    get_last_accel_polarity_fault_mask = getLastAccelPolarityFaultMask

    def getLastAccelPolarityEvaluatedMask(self) -> int:
        with self._lock:
            if self._pendingMountingOutcome is not None:
                return int(getattr(self._pendingMountingOutcome, "accelPolarityEvaluatedMask", 0))
            if self.lastProposal is not None:
                return int(getattr(self.lastProposal, "accelPolarityEvaluatedMask", 0))
            return 0

    get_last_accel_polarity_evaluated_mask = getLastAccelPolarityEvaluatedMask

    def getLastPolarityBindingSnapshot(self) -> Optional[PolarityBindingSnapshot]:
        with self._lock:
            if self._pendingMountingOutcome is not None:
                snap = getattr(self._pendingMountingOutcome, "polarityBindingSnapshot", None)
                if snap is not None:
                    return snap
            if self.lastProposal is not None:
                return getattr(self.lastProposal, "polarityBindingSnapshot", None)
            return None

    get_last_polarity_binding_snapshot = getLastPolarityBindingSnapshot

    def getLastMountingOutcomeForMerge(self) -> Any:
        with self._lock:
            return self._lastMountOutcomeForMerge

    get_last_mounting_outcome_for_merge = getLastMountingOutcomeForMerge

    def applyLastProposal(
        self,
        target: Any,
        applyMounting: bool = True,
        rolesSwappedToCanonical: bool = False,
        applySwaps: bool = False,
    ) -> bool:
        with self._lock:
            prop = self.lastProposal
            if prop is None or (not prop.ok) or (not prop.proposedMeters):
                return False
            skel = target if (isinstance(target, HumanSkeleton) or hasattr(target, "bone_len")) else getattr(target, "skeleton", None)
            hpm = getattr(target, "humanPoseManager", target) if skel is target else target
            if hasattr(hpm, "setOffset"):
                for k, v in prop.proposedMeters.items():
                    hpm.setOffset(k, float(v))
                if hasattr(hpm, "updateNodeOffsetsInSkeleton"):
                    hpm.updateNodeOffsetsInSkeleton()
            elif skel is not None and hasattr(skel, "set_offsets"):
                skel.set_offsets(prop.proposedMeters, recompute=True)

            srv = getattr(hpm, "server", None)
            scfg = getattr(getattr(getattr(srv, "configManager", None), "vrConfig", None), "skeleton", None) if srv is not None else None
            if scfg is not None and prop.eyeHeightCm > 40.0:
                scfg.hmdHeight = f32(prop.eyeHeightCm / 100.0)
                scfg.floorHeight = 0.0
            for obj in (hpm, getattr(srv, "configManager", None)):
                if obj is not None and callable(getattr(obj, "saveConfig", None)):
                    obj.saveConfig()

            mnt = self._pendingMountingOutcome
            self._pendingMountingOutcome = None
            raw_map = getattr(mnt, "rawSlotForCanonical", None) if mnt is not None else None
            if raw_map is None:
                raw_map = self._lastRawSlotForCanonical

            eff_swapped = bool(rolesSwappedToCanonical)
            updated_prop = prop
            if applySwaps and (not eff_swapped) and skel is not None and prop.swapCandidates:
                from shark_py.shark.calib_mounting import ContinuousMountingCalibrator

                if ContinuousMountingCalibrator.applyCanonicalRolePermutationToSkeleton(skel, raw_map):
                    eff_swapped = True
                    self._lastRawSlotForCanonical = np.arange(self.MAX_SLOTS, dtype=np.int32)
                    updated_prop = replace(
                        prop,
                        swapCandidates=[],
                        swapDetected=False,
                        swapCount=0,
                        defaultApplySwaps=False,
                    )
                    self.lastProposal = updated_prop
            self.lastAppliedRolesSwapped = eff_swapped
            self.last_applied_roles_swapped = eff_swapped

            if (not eff_swapped) and updated_prop.solvedStrapWarmStart is not None:
                from shark_py.shark.calib_mounting import ContinuousMountingCalibrator

                filtered_ws = ContinuousMountingCalibrator.filterStrapWarmStartForUnswapped(
                    updated_prop.solvedStrapWarmStart,
                    raw_map,
                )
                if filtered_ws is not updated_prop.solvedStrapWarmStart:
                    self.lastProposal = replace(updated_prop, solvedStrapWarmStart=filtered_ws)

            if skel is not None:
                if applyMounting and mnt is not None and mnt.valid:
                    from shark_py.shark.calib_mounting import ContinuousMountingCalibrator

                    ContinuousMountingCalibrator.applyOutcomeToSkeleton(
                        mnt,
                        skel,
                        resetSource="PhysicsProportionsV2",
                        rolesSwappedToCanonical=eff_swapped,
                    )
                else:
                    loc = getattr(skel, "localizer", None)
                    lt = getattr(skel, "leg_tweaks", getattr(skel, "legTweaks", None))
                    if lt is not None:
                        loc_en = bool(loc.getEnabled()) if (loc is not None and hasattr(loc, "getEnabled")) else False
                        if not loc_en:
                            getattr(lt, "reset_floor_level", getattr(lt, "resetFloorLevel", lambda: None))()
                        getattr(lt, "reset_buffer", getattr(lt, "resetBuffer", lambda: None))()
                    if loc is not None and hasattr(loc, "reset"):
                        loc.reset()

            self.captureState = CaptureState.IDLE
            return True

    applyResultToSkeleton = applyLastProposal

    def snapshot(self, hpm: Any) -> CalibratorSnapshot:
        with self._lock:
            det = self.detectStatus(hpm)
            nf = int(self.capBuf.count)
            t = self.capBuf.t_sec
            el = (float(t[nf - 1]) - float(t[0])) if (t is not None and nf >= 2) else 0.0
            ready = (
                self.captureState == CaptureState.CAPTURING
                and nf >= 150
                and el >= 5.0
                and (self.liveSquatBendFrames >= 25 or self.liveHeadTurnFrames >= 20)
            )
            return CalibratorSnapshot(
                det.status.name,
                self.captureState.name,
                det.maxDiffRawCm,
                det.maxDiffScaledCm,
                det.currentHeightCm,
                det.currentHeightCm,
                det.currentHeightCm / self.EYE_HEIGHT_TO_FULL_RATIO,
                el,
                nf,
                self.liveHeadTurnFrames,
                self.liveSquatBendFrames,
                ready,
                self.lastProposal,
                self.lastError,
            )

    def _fail_solve(self, reason: str, headUsed: Optional[int] = None, keep_state: bool = False) -> CalibrationProposal:
        if not keep_state:
            self.captureState = CaptureState.ERROR
            self.lastError = reason
            self.lastProposal = None
            self._pendingMountingOutcome = None
            self._lastMountOutcomeForMerge = None
            self._lastCanonicalStrapWarmStart = None
            self._lastCanonicalStrapGamma = None
            self._lastRawSlotForCanonical = np.arange(self.MAX_SLOTS, dtype=np.int32)
            self._release_capture_frames()
        return CalibrationProposal(
            False,
            reason,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            self.liveHeadTurnFrames if headUsed is None else int(headUsed),
            self.liveSquatBendFrames,
            False,
            0,
            0,
            [],
            False,
            "",
            False,
            0,
            0.0,
            "",
            False,
            0.0,
            [],
            {},
        )

    start_capture = startCapture
    cancel_capture = cancelCapture
    capture_tick_from_skeleton = captureTickFromSkeleton
    stop_and_solve = stopAndSolve
    solve_from_canonical_arrays = solveFromCanonicalArrays
    apply_last_proposal = applyLastProposal


__all__ = [
    "AccelPolarityDiagnostic",
    "CalibrationProposal",
    "CalibratorSnapshot",
    "CaptureState",
    "DetectorResult",
    "OffsetDiff",
    "PhysicsProportionsCalibrator",
    "ProportionsStatus",
]
