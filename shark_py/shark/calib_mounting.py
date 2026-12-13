"""Continuous Auto Mounting Reset backed by UnifiedCalibrationSolver (fixed_bone_lengths=True).

1-to-1 mirror of SlimeVR-Server Wave 3 ContinuousMountingCalibrator.kt:
  - Live two-evidence StandLock (IDLE -> SETTLING -> STANDING -> CAPTURING -> IDLE)
  - 11-slot SoA capture (0..8 IMUs + LEFT_FOOT/RIGHT_FOOT)
  - Exact 0.000000 cm bone-length invariance (fixed_bone_lengths=True)
  - Arbitrary 3D SO(3) mounting, end-of-capture drift compensation, optical 6-DoF safety,
    O_24 accel-polarity quarantine, and filtered OTPE strap warm-start handoff.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from numba import njit

from shark_py.shark.calib_unified import UnifiedCalibrationSolver
from shark_py.shark.calib_unified_map import (
    build_empty_strap_fit_report,
    run_stages_3_to_4_from_s012,
    run_stages_3_to_4_from_s012_with_strap_fit,
)
from shark_py.shark.calib_unified_s012 import run_stages_0_to_2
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
    DEFAULT_PROPORTIONS_HEIGHT_M,
    DRIFT_BOUND_RAD,
    MAX_BODY_SLOTS,
    NUM_BONES,
    SHORT_CAPTURE_ARM_DRIFT_MIN_SEC,
    SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG,
    SLOT_L_FOOT,
    SLOT_L_UA,
    SLOT_R_FOOT,
    SLOT_R_UA,
    STRAP_GAMMA_OVERWRITE_THRESH,
    TOTAL_EDGE_SLOTS,
    AccelPolarityDiagnostic,
    CaptureInput,
    PolarityBindingSnapshot,
    ProportionsStatus,
    SolveConfig,
    SolveResult,
    StandAnchorInput,
    StrapFitCode,
    StrapPriorFitReport,
    build_fallback_result,
    is_physical_body_imu_base as _is_physical_body_imu_base,
    make_empty_polarity_snapshot,
    max_physical_drift_rad,
    record_polarity_snapshot_slot,
    revalidate_polarity_snapshot_in_place,
)
from shark_py.shark.otpe import ALL_EDGES, EDGE_CHILD, EDGE_PARENT, _valid_geom
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer, IkSkeletonCaptureHelper
from shark_py.shark.ik_math import is_finite_quat, is_finite_xyz, project_to_so3, svd_2x2_scatter
from shark_py.slimevr.human_skeleton import HumanSkeleton, OFFSET_DEFAULTS, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import (
    RAD_TO_DEG,
    Quaternion,
    clamp,
    f32,
    hmd_yaw_rad,
    mat3_to_q_s,
    qangle_r_s,
    qrot_s,
    qrot_y_s,
    qto_mat3_s,
    wrap_rad,
)
from shark_py.slimevr.tracker import ArmsResetModes, Tracker, TrackerPosition

_HAND_BIT_POS: int = 1
_HAND_BIT_ROT: int = 2
_HAND_BIT_NEED_RESET: int = 4
_ID_Q4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)


@njit(nogil=True, cache=True)
def _q_to_mat3_batch(q: np.ndarray) -> np.ndarray:
    n = q.shape[0]
    out = np.empty((n, 9), dtype=np.float64)
    for i in range(n):
        qto_mat3_s(q[i, 0], q[i, 1], q[i, 2], q[i, 3], out[i], 0)
    return out.reshape((n, 3, 3))


@njit(nogil=True, cache=True)
def _q_angle_deg_s(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float) -> float:
    d = math.sqrt((aw * aw + ax * ax + ay * ay + az * az) * (bw * bw + bx * bx + by * by + bz * bz))
    if (not math.isfinite(d)) or d < 1e-12:
        return 0.0
    ang = qangle_r_s(aw, ax, ay, az, bw, bx, by, bz) * RAD_TO_DEG
    return ang if math.isfinite(ang) else 0.0


@njit(nogil=True, cache=True)
def _svd2x2_plan(sxx: float, sxz: float, szz: float) -> tuple[float, float, float]:
    ux, uz, l1, l2 = svd_2x2_scatter(sxx, sxz, szz)
    return ux, uz, (math.sqrt(l1) / max(math.sqrt(l2), 1e-6)) if l1 > 1e-12 else 0.0


@njit(nogil=True, cache=True)
def _live_update_njit(
    ts: float,
    cm: int,
    q11: np.ndarray,
    hp: np.ndarray,
    hr: np.ndarray,
    r_st: np.ndarray,
    sq_pk: float,
    l_pk: np.ndarray,
    l_pl: np.ndarray,
    l_cf: np.ndarray,
    lat_cf: np.ndarray,
    lat_pl: np.ndarray,
    bf: np.ndarray,
    bi: np.ndarray,
    pos_h: np.ndarray,
    t_h: np.ndarray,
    hw: int,
    hc: int,
    y_st: float,
    exp_h: float,
) -> tuple[float, int, int, int]:
    hy = hmd_yaw_rad(hr[0], hr[1], hr[2], hr[3])
    sl = hw % 64
    pos_h[sl, 0], pos_h[sl, 1], pos_h[sl, 2], t_h[sl] = hp[0], hp[1], hp[2], ts
    hw += 1
    hc = min(64, hc + 1)
    spd = 0.0
    wf = 0
    for off in range(1, hc):
        pi = (hw - 1 - off) % 64
        dt = ts - t_h[pi]
        if dt >= 0.10:
            if dt <= 0.60:
                vx, vz = (hp[0] - pos_h[pi, 0]) / dt, (hp[2] - pos_h[pi, 2]) / dt
                spd = math.hypot(vx, vz)
                if spd > 0.25 and hp[1] >= y_st - 0.22 * exp_h and math.cos(math.atan2(-vx, -vz) - hy) > 0.5:
                    wf = 1
            break
    m9 = np.empty(9, dtype=np.float64)
    tl = np.full(9, -1.0, dtype=np.float64)
    vxa = np.zeros(9, dtype=np.float64)
    vza = np.zeros(9, dtype=np.float64)
    mx_t = 0.0
    for k in range(9):
        if (cm & (1 << k)) == 0:
            continue
        qto_mat3_s(q11[k, 0], q11[k, 1], q11[k, 2], q11[k, 3], m9, 0)
        r3, r4, r5 = r_st[k, 3], r_st[k, 4], r_st[k, 5]
        vx = m9[0] * r3 + m9[1] * r4 + m9[2] * r5
        vy = m9[3] * r3 + m9[4] * r4 + m9[5] * r5
        vz = m9[6] * r3 + m9[7] * r4 + m9[8] * r5
        td = math.acos(clamp(vy, -1.0, 1.0)) * RAD_TO_DEG
        tl[k], vxa[k], vza[k] = td, vx, vz
        if td > l_pk[k]:
            l_pk[k] = td
        if td > mx_t:
            mx_t = td
    th_t = 0.5 * (tl[3] + tl[4]) if (tl[3] >= 0.0 and tl[4] >= 0.0) else (tl[3] if tl[3] >= 0.0 else (tl[4] if tl[4] >= 0.0 else mx_t))
    uw = spd > 0.35 and hp[1] >= y_st - 0.15 * exp_h and th_t < 25.0
    for k in range(9):
        if tl[k] < 0.0:
            continue
        active = (not uw) and tl[k] >= 5.0
        b_ok = False
        b_pl = 0.0
        if active:
            if tl[k] > bf[5, k]:
                bf[5, k] = tl[k]
            if tl[k] >= 3.0:
                bf[0, k] += vxa[k] * vxa[k]
                bf[1, k] += vxa[k] * vza[k]
                bf[2, k] += vza[k] * vza[k]
                bi[0, k] += 1
                if tl[k] >= 0.70 * max(bf[5, k], 3.0):
                    bf[3, k] += vxa[k]
                    bf[4, k] += vza[k]
                    bi[1, k] += 1
        if bf[5, k] >= 15.0 and bi[0, k] >= 5:
            _, _, b_pl = _svd2x2_plan(bf[0, k], bf[1, k], bf[2, k])
            sc = bi[1, k]
            b_ok = (
                b_pl >= 3.0
                and sc > 0
                and math.hypot(bf[3, k] / sc, bf[4, k] / sc) >= max(0.08, 0.25 * math.sqrt(max(0.0, (bf[0, k] + bf[2, k]) / bi[0, k])))
            )
        if active:
            l_pl[k] = max(lat_pl[k], b_pl)
            l_cf[k] = lat_cf[k] or b_ok
        else:
            if b_ok:
                lat_cf[k] = True
                lat_pl[k] = max(lat_pl[k], b_pl)
            bf[:, k] = 0.0
            bi[0, k] = 0
            bi[1, k] = 0
            l_pl[k] = lat_pl[k]
            l_cf[k] = lat_cf[k]
    return max(sq_pk, th_t), wf, hw, hc


@njit(nogil=True, cache=True)
def _stand_win_rates_njit(
    ts: float,
    cm: int,
    q11: np.ndarray,
    hp: np.ndarray,
    hr: np.ndarray,
    t_b: np.ndarray,
    cm_b: np.ndarray,
    q_b: np.ndarray,
    hp_b: np.ndarray,
    hr_b: np.ndarray,
    head: int,
    cnt: int,
    cap: int,
    win_s: float,
) -> tuple[int, float, float, float, float]:
    w_sl, dt_w, imu_om, hmd_om, hmd_vy = -1, 0.0, 0.0, 0.0, 0.0
    for r in range(cnt - 2, -1, -1):
        cs = (head + r) % cap
        dt = ts - t_b[cs]
        w_sl, dt_w = cs, dt
        if dt >= win_s - 1e-4:
            break
    if w_sl >= 0 and dt_w > 1e-4:
        hmd_om = _q_angle_deg_s(hr_b[w_sl, 0], hr_b[w_sl, 1], hr_b[w_sl, 2], hr_b[w_sl, 3], hr[0], hr[1], hr[2], hr[3]) / dt_w
        hmd_vy = abs(hp[1] - hp_b[w_sl, 1]) / dt_w
        comm = cm & int(cm_b[w_sl])
        limit_k = 7 if (comm & 0x7F) != 0 else 9
        for k in range(limit_k):
            if (comm & (1 << k)) != 0:
                rate = _q_angle_deg_s(
                    q_b[w_sl, k, 0], q_b[w_sl, k, 1], q_b[w_sl, k, 2], q_b[w_sl, k, 3],
                    q11[k, 0], q11[k, 1], q11[k, 2], q11[k, 3],
                ) / dt_w
                if rate > imu_om:
                    imu_om = rate
    return w_sl, dt_w, imu_om, hmd_om, hmd_vy


def _finite_nz3(p: np.ndarray) -> np.ndarray:
    return np.all(np.isfinite(p), axis=1) & (np.sum(p * p, axis=1) > 1e-8)


def _circ_mean(a: np.ndarray) -> float:
    return math.atan2(float(np.sum(np.sin(a))), float(np.sum(np.cos(a))))


def _so3_mean(mats: np.ndarray) -> tuple[np.ndarray, Quaternion]:
    rm = np.empty(9, dtype=np.float64)
    project_to_so3(np.sum(mats, axis=0).ravel(), 0, rm, 0)
    return rm, Quaternion(*mat3_to_q_s(rm, 0))


class State(Enum):
    IDLE = "IDLE"
    SETTLING = "SETTLING"
    STANDING = "STANDING"
    CAPTURING = "CAPTURING"


@dataclass(frozen=True, slots=True)
class TrackerMountStatus:
    bodyPart: str
    peakTiltDeg: float
    planarity: float
    confident: bool

    @property
    def body_part(self) -> str: return self.bodyPart
    @property
    def peak_tilt_deg(self) -> float: return self.peakTiltDeg


@dataclass(frozen=True, slots=True)
class MountingResult:
    appliedCount: int
    totalCount: int
    skippedParts: List[str]
    mermaidRefined: bool
    summary: str
    swapDetected: bool = False
    swapCount: int = 0
    swapSnrLr: float = 0.0
    swapLrConfident: bool = False
    defaultApplySwaps: bool = False
    swapCandidates: List[Any] = field(default_factory=list)
    strapLockedCount: int = 0
    strapTotalCount: int = 0
    strapShiftedEdges: List[str] = field(default_factory=list)
    unverifiedEdges: List[str] = field(default_factory=list)
    missingMotionHints: List[str] = field(default_factory=list)
    armsSolved: bool = False
    armRmsCm: float = 0.0

    @property
    def applied_count(self) -> int: return self.appliedCount
    @property
    def total_count(self) -> int: return self.totalCount
    @property
    def skipped_parts(self) -> List[str]: return self.skippedParts
    @property
    def mermaid_refined(self) -> bool: return self.mermaidRefined
    @property
    def swap_detected(self) -> bool: return self.swapDetected
    @property
    def swap_count(self) -> int: return self.swapCount
    @property
    def swap_snr_lr(self) -> float: return self.swapSnrLr
    @property
    def swap_lr_confident(self) -> bool: return self.swapLrConfident
    @property
    def default_apply_swaps(self) -> bool: return self.defaultApplySwaps
    @property
    def swap_candidates(self) -> List[Any]: return self.swapCandidates
    @property
    def strap_locked_count(self) -> int: return self.strapLockedCount
    @property
    def strap_total_count(self) -> int: return self.strapTotalCount
    @property
    def strap_shifted_edges(self) -> List[str]: return self.strapShiftedEdges
    @property
    def unverified_edges(self) -> List[str]: return self.unverifiedEdges
    @property
    def missing_motion_hints(self) -> List[str]: return self.missingMotionHints
    @property
    def arms_solved(self) -> bool: return self.armsSolved
    @property
    def arm_rms_cm(self) -> float: return self.armRmsCm


@dataclass(frozen=True, slots=True)
class MountingSnapshot:
    state: str
    elapsedSec: float
    standLocked: bool
    squatPeakDeg: float
    walkFwdSamples: int
    confidentCount: int
    totalConnected: int
    perTracker: List[TrackerMountStatus]
    lastResult: Optional[MountingResult]
    savedRecordingPath: Any = None
    savedRecordingName: Any = None
    savedRecordingBytes: int = 0
    autoStoppedAtLimit: bool = False


@dataclass(frozen=True, slots=True)
class FootMountOutcome:
    qRawStand: Quaternion
    phiRad: float
    endDriftRad: float = 0.0
    confident: bool = False

    @property
    def q_raw_stand(self) -> Quaternion: return self.qRawStand
    @property
    def phi_rad(self) -> float: return self.phiRad
    @property
    def end_drift_rad(self) -> float: return self.endDriftRad


@dataclass(slots=True)
class SolveOutcome:
    valid: bool
    standLocked: bool
    qRawStand: List[Quaternion]
    hmdYawStandRad: float
    phiRad: np.ndarray
    peakTiltDeg: np.ndarray
    planarity: np.ndarray
    confident: np.ndarray
    connected: np.ndarray
    mermaidRefined: bool
    mermaidDeltaDeg: np.ndarray
    walkFwdSamples: int
    result: MountingResult
    solvedStrapWarmStart: Optional[Dict[str, np.ndarray]] = None
    solvedStrapGamma: Optional[np.ndarray] = None
    endDriftRad: Optional[np.ndarray] = None
    footOutcomes: Optional[Dict[TrackerPosition, FootMountOutcome]] = None
    accelPolarityQuarantinedMask: int = 0
    mountSigmaDeg: Optional[np.ndarray] = None
    mountGamma: Optional[np.ndarray] = None
    swapCandidates: List[Any] = field(default_factory=list)
    verifiedRoleSlots: Optional[List[int]] = None
    accelPolarityFaults: List[Any] = field(default_factory=list)
    rawSlotForCanonical: np.ndarray = field(default_factory=lambda: np.arange(MAX_BODY_SLOTS, dtype=np.int32))
    stanceDyRad: Optional[np.ndarray] = None
    swapSnrLr: float = 0.0
    swapLrConfident: bool = False
    defaultApplySwaps: bool = False
    captureDurationSec: float = 0.0
    hasSpliceBreaks: bool = False
    torsoYawTravelDeg: float = 0.0
    strapFitStatus: Optional[np.ndarray] = None
    strapVerifiedMask: int = 0
    strapShiftedMask: int = 0
    strapFitReport: Optional[StrapPriorFitReport] = None
    armsSolved: bool = False
    armRmsCm: float = 0.0
    squatBendFrames: int = 0
    accelPolarityO24Idx: Optional[np.ndarray] = None
    accelPolarityFaultMask: int = 0
    accelPolarityEvaluatedMask: int = 0
    polarityBindingSnapshot: Optional[PolarityBindingSnapshot] = None

    @property
    def stand_locked(self) -> bool: return self.standLocked
    @property
    def q_raw_stand(self) -> List[Quaternion]: return self.qRawStand
    @property
    def hmd_yaw_stand_rad(self) -> float: return self.hmdYawStandRad
    @property
    def phi_rad(self) -> np.ndarray: return self.phiRad
    @property
    def peak_tilt_deg(self) -> np.ndarray: return self.peakTiltDeg
    @property
    def mermaid_refined(self) -> bool: return self.mermaidRefined
    @property
    def mermaid_delta_deg(self) -> np.ndarray: return self.mermaidDeltaDeg
    @property
    def walk_fwd_samples(self) -> int: return self.walkFwdSamples
    @property
    def solved_strap_warm_start(self) -> Optional[Dict[str, np.ndarray]]: return self.solvedStrapWarmStart
    @property
    def solved_strap_gamma(self) -> Optional[np.ndarray]: return self.solvedStrapGamma
    @property
    def end_drift_rad(self) -> Optional[np.ndarray]: return self.endDriftRad
    @property
    def foot_outcomes(self) -> Optional[Dict[TrackerPosition, FootMountOutcome]]: return self.footOutcomes
    @property
    def accel_polarity_quarantined_mask(self) -> int: return self.accelPolarityQuarantinedMask
    @property
    def accel_polarity_o24_idx(self) -> Optional[np.ndarray]: return self.accelPolarityO24Idx
    @property
    def accel_polarity_fault_mask(self) -> int: return self.accelPolarityFaultMask
    @property
    def accel_polarity_evaluated_mask(self) -> int: return self.accelPolarityEvaluatedMask
    @property
    def polarity_binding_snapshot(self) -> Optional[PolarityBindingSnapshot]: return self.polarityBindingSnapshot
    @property
    def mount_sigma_deg(self) -> Optional[np.ndarray]: return self.mountSigmaDeg
    @property
    def mount_gamma(self) -> Optional[np.ndarray]: return self.mountGamma
    @property
    def swap_candidates(self) -> List[Any]: return self.swapCandidates
    @property
    def verified_role_slots(self) -> Optional[List[int]]: return self.verifiedRoleSlots
    @property
    def accel_polarity_faults(self) -> List[Any]: return self.accelPolarityFaults
    @property
    def raw_slot_for_canonical(self) -> np.ndarray: return self.rawSlotForCanonical
    @property
    def stance_dy_rad(self) -> Optional[np.ndarray]: return self.stanceDyRad
    @property
    def capture_duration_sec(self) -> float: return self.captureDurationSec
    @property
    def has_splice_breaks(self) -> bool: return self.hasSpliceBreaks
    @property
    def strap_fit_status(self) -> Optional[np.ndarray]: return self.strapFitStatus
    @property
    def strap_verified_mask(self) -> int: return self.strapVerifiedMask
    @property
    def strap_shifted_mask(self) -> int: return self.strapShiftedMask
    @property
    def strap_fit_report(self) -> Optional[StrapPriorFitReport]: return self.strapFitReport
    @property
    def arms_solved(self) -> bool: return self.armsSolved
    @property
    def arm_rms_cm(self) -> float: return self.armRmsCm
    @property
    def squat_bend_frames(self) -> int: return self.squatBendFrames


class ContinuousMountingCalibrator:
    """Continuous Auto Mounting Reset backed by UnifiedCalibrationSolver (fixed_bone_lengths=True)."""

    State = State
    TrackerMountStatus = TrackerMountStatus
    MountingResult = MountingResult
    MountingSnapshot = MountingSnapshot
    FootMountOutcome = FootMountOutcome
    SolveOutcome = SolveOutcome

    NUM_TRACKERS: int = 9
    MAX_SLOTS: int = MAX_BODY_SLOTS
    STALE_IMU_NS: int = 100_000_000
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
    STAND_BUF_CAP: int = 1400
    MIN_SAMPLE_INTERVAL_NS: int = 5_000_000
    HEARTBEAT_INTERVAL_NS: int = 40_000_000
    SAMPLE_INTERVAL_NS: int = MIN_SAMPLE_INTERVAL_NS
    INITIAL_CAPTURE_CAP: int = 2048
    MAX_CAPTURE_FRAMES: int = 24_000
    MIN_PEAK_TILT_DEG: float = 15.0
    MIN_PLANARITY: float = 3.0
    ACTIVE_TILT_DEG: float = 3.0
    MERMAID_MIN_FWD_SEC: float = 3.0
    MERMAID_MIN_FWD_SAMPLES: int = 75
    ORIENT_FILT_FC_HZ: float = 4.0
    SVF_FC_HZ: float = 4.5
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
    BODY_PARTS_11: tuple[str, ...] = BODY_PARTS + ("LEFT_FOOT", "RIGHT_FOOT")
    LEG_INDICES: tuple[int, ...] = (3, 4, 5, 6)

    @classmethod
    def computeExpectedStandingBodyHeightM(
        cls,
        neckLength: float = 0.10,
        upperChestLen: float = 0.16,
        chestLen: float = 0.16,
        waistLen: float = 0.20,
        hipLen: float = 0.04,
        upperLegLen: float = 0.42,
        lowerLegLen: float = 0.50,
    ) -> float:
        tot = float(neckLength) + float(upperChestLen) + float(chestLen) + float(waistLen) + float(hipLen) + float(upperLegLen) + float(lowerLegLen) + 0.02
        return float(clamp(tot, 1.10, 2.20)) if math.isfinite(tot) else 1.60

    @staticmethod
    def phiFromTiltVec(vx: float, vz: float, roleIdx: int, armsResetMode: ArmsResetModes = ArmsResetModes.BACK) -> float:
        yaw_angle = math.atan2(float(vx), float(vz))
        r = int(roleIdx)
        am = int(armsResetMode)
        is_l = r == 7
        is_r = r == 8
        is_th = r in (3, 4)
        if (is_l and am == int(ArmsResetModes.TPOSE_DOWN)) or (is_r and am == int(ArmsResetModes.TPOSE_UP)):
            yaw_angle -= 0.5 * math.pi
        if (is_l and am == int(ArmsResetModes.TPOSE_UP)) or (is_r and am == int(ArmsResetModes.TPOSE_DOWN)):
            yaw_angle += 0.5 * math.pi
        is_arm_fwd = am == int(ArmsResetModes.FORWARD) and (is_l or is_r)
        if (not is_th) and (not is_arm_fwd):
            yaw_angle -= math.pi
        return float(wrap_rad(-yaw_angle))

    @staticmethod
    def defaultLegPrior(edgeIndex: int, dst6: np.ndarray) -> None:
        dst6[:6] = 0.0
        if edgeIndex in (2, 3):
            dst6[0] = -0.13 if edgeIndex == 2 else 0.13
            dst6[1] = -0.02
            dst6[4] = 0.21
        elif edgeIndex in (4, 5):
            dst6[1] = -0.21
            dst6[4] = 0.25

    @staticmethod
    def fillSkeletonTrackers(skeleton: HumanSkeleton, dst: List[Optional[Tracker]]) -> None:
        pt = skeleton.pos_trackers
        hip, waist = pt[6], pt[5]
        dst[:9] = [
            hip if hip is not None else waist,
            waist if hip is not None else None,
            pt[4] if pt[4] is not None else pt[3],
            pt[7],
            pt[8],
            pt[9],
            pt[10],
            pt[15],
            pt[16],
        ]

    @staticmethod
    def fillSkeletonTrackers11(skeleton: HumanSkeleton, dst: List[Optional[Tracker]]) -> None:
        pt = skeleton.pos_trackers
        hip, waist = pt[6], pt[5]
        dst[:11] = [
            hip if hip is not None else waist,
            waist if hip is not None else None,
            pt[4] if pt[4] is not None else pt[3],
            pt[7],
            pt[8],
            pt[9],
            pt[10],
            pt[15],
            pt[16],
            pt[11],
            pt[12],
        ]

    @classmethod
    def getSkeletonTrackers(cls, skeleton: HumanSkeleton) -> List[Optional[Tracker]]:
        dst: List[Optional[Tracker]] = [None] * cls.NUM_TRACKERS
        cls.fillSkeletonTrackers(skeleton, dst)
        return dst

    @classmethod
    def getSkeletonTrackers11(cls, skeleton: HumanSkeleton) -> List[Optional[Tracker]]:
        dst: List[Optional[Tracker]] = [None] * cls.MAX_SLOTS
        cls.fillSkeletonTrackers11(skeleton, dst)
        return dst

    default_leg_prior = defaultLegPrior
    fill_skeleton_trackers = fillSkeletonTrackers
    fill_skeleton_trackers_11 = fillSkeletonTrackers11
    get_skeleton_trackers = getSkeletonTrackers

    @staticmethod
    def filterStrapWarmStartForUnswapped(
        warmStart: Optional[Dict[str, np.ndarray]],
        rawSlotForCanonical: Sequence[int] | np.ndarray,
    ) -> Optional[Dict[str, np.ndarray]]:
        if warmStart is None or len(warmStart) == 0:
            return None
        from shark_py.shark.otpe import ALL_EDGES

        raw_arr = np.asarray(rawSlotForCanonical, dtype=np.int32).ravel()
        n_raw = raw_arr.size
        all_kept = True
        kept_cnt = 0
        for ed in ALL_EDGES:
            if ed.name not in warmStart:
                continue
            c = int(ed.child)
            p = int(ed.parent)
            child_ok = (0 <= c < n_raw) and (int(raw_arr[c]) == c)
            parent_ok = (p < 0) or ((0 <= p < n_raw) and (int(raw_arr[p]) == p))
            if child_ok and parent_ok:
                kept_cnt += 1
            else:
                all_kept = False
        if all_kept and kept_cnt == len(warmStart):
            return warmStart
        if kept_cnt == 0:
            return None
        filtered: Dict[str, np.ndarray] = {}
        for ed in ALL_EDGES:
            arr = warmStart.get(ed.name)
            if arr is None:
                continue
            c = int(ed.child)
            p = int(ed.parent)
            child_ok = (0 <= c < n_raw) and (int(raw_arr[c]) == c)
            parent_ok = (p < 0) or ((0 <= p < n_raw) and (int(raw_arr[p]) == p))
            if child_ok and parent_ok:
                filtered[ed.name] = arr
        return filtered if filtered else None

    filter_strap_warm_start_for_unswapped = filterStrapWarmStartForUnswapped

    @classmethod
    def buildAllowKeepMask(
        cls,
        rawSlotForCanonical: Sequence[int] | np.ndarray,
        rolesSwappedToCanonical: bool = False,
        accelPolarityQuarantinedMask: int = 0,
    ) -> List[bool]:
        from shark_py.shark.otpe import ALL_EDGES as _OTPE_EDGES

        _ = rolesSwappedToCanonical
        raw_arr = np.asarray(rawSlotForCanonical, dtype=np.int32).ravel()
        q_mask = int(accelPolarityQuarantinedMask)
        out: List[bool] = []
        for ed in _OTPE_EDGES:
            c = int(ed.child)
            p = int(ed.parent)
            child_unmoved = (0 <= c < raw_arr.size) and (int(raw_arr[c]) == c)
            parent_unmoved = (p < 0) or ((0 <= p < raw_arr.size) and (int(raw_arr[p]) == p))
            child_clean = (q_mask & (1 << c)) == 0
            parent_clean = (p < 0) or ((q_mask & (1 << p)) == 0)
            out.append(bool(child_unmoved and parent_unmoved and child_clean and parent_clean))
        return out

    build_allow_keep_mask = buildAllowKeepMask

    @classmethod
    def applyCanonicalRolePermutationToSkeleton(
        cls,
        skeleton: HumanSkeleton,
        rawSlotForCanonical: Sequence[int] | np.ndarray,
        maxSlots: int = MAX_BODY_SLOTS,
    ) -> bool:
        raw_arr = np.asarray(rawSlotForCanonical, dtype=np.int32).ravel()
        n_lim = min(int(maxSlots), cls.MAX_SLOTS, int(raw_arr.size))
        t11: List[Optional[Tracker]] = [None] * cls.MAX_SLOTS
        cls.fillSkeletonTrackers11(skeleton, t11)
        default_pos = (
            TrackerPosition.HIP,
            TrackerPosition.WAIST,
            TrackerPosition.CHEST,
            TrackerPosition.LEFT_UPPER_LEG,
            TrackerPosition.RIGHT_UPPER_LEG,
            TrackerPosition.LEFT_LOWER_LEG,
            TrackerPosition.RIGHT_LOWER_LEG,
            TrackerPosition.LEFT_UPPER_ARM,
            TrackerPosition.RIGHT_UPPER_ARM,
            TrackerPosition.LEFT_FOOT,
            TrackerPosition.RIGHT_FOOT,
        )
        orig_pos = [
            (getattr(tr, "position", getattr(tr, "trackerPosition", None)) if tr is not None else None)
            for tr in t11
        ]
        seen_raw: set[int] = set()
        any_diff = False
        for c in range(n_lim):
            r = int(raw_arr[c])
            if r < 0 or r >= cls.MAX_SLOTS:
                continue
            tr = t11[r]
            if tr is None:
                continue
            if r in seen_raw:
                return False
            seen_raw.add(r)
            if r != c:
                any_diff = True
        if not any_diff:
            return False
        modified: List[Tracker] = []
        for c in range(n_lim):
            r = int(raw_arr[c])
            if r < 0 or r >= cls.MAX_SLOTS or r == c:
                continue
            tr = t11[r]
            if tr is None:
                continue
            target_pos = orig_pos[c] if orig_pos[c] is not None else default_pos[c]
            if hasattr(tr, "set_position_role"):
                tr.set_position_role(target_pos)
            elif hasattr(tr, "trackerPosition"):
                tr.trackerPosition = target_pos
            else:
                tr.position = target_pos
            modified.append(tr)
        if not modified:
            return False
        srv = getattr(getattr(skeleton, "humanPoseManager", None), "server", None)
        fb = getattr(getattr(skeleton, "highRateRecorder", None), "fallbackTrackersOverride", getattr(skeleton, "fallback_trackers_override", None))
        if srv is not None and getattr(srv, "allTrackers", None) is not None:
            sync_list = list(srv.allTrackers)
        elif fb is not None:
            sync_list = list(fb)
        else:
            seen_ids: Dict[int, Any] = {}
            for tr in list(getattr(skeleton, "pos_trackers", None) or []) + modified:
                if tr is not None:
                    seen_ids[id(tr)] = tr
            sync_list = list(seen_ids.values())
        set_fn = getattr(skeleton, "setTrackersFromList", getattr(skeleton, "set_trackers", None))
        if callable(set_fn):
            set_fn(sync_list)
        if srv is not None:
            cfg = getattr(srv, "configManager", None)
            for tr in modified:
                for fn in (getattr(getattr(srv, "humanPoseManager", None), "trackerUpdated", None), getattr(getattr(cfg, "vrConfig", None), "writeTrackerConfig", None)):
                    if callable(fn):
                        fn(tr)
            for fn in (getattr(srv, "refreshTrackersDriftCompensationEnabled", None) if cfg is not None else None, getattr(cfg, "saveConfig", None) if cfg is not None else None, getattr(srv, "updateSkeletonModel", None)):
                if callable(fn):
                    fn()
        return True

    apply_canonical_role_permutation_to_skeleton = applyCanonicalRolePermutationToSkeleton

    @classmethod
    def clampEndDriftRad(
        cls,
        driftRad: float,
        slot: int,
        captureDurationSec: float = 0.0,
        hasSpliceBreaks: bool = False,
        torsoYawTravelDeg: float = 0.0,
    ) -> float:
        """Sanitize and clamp end-of-capture gyro drift to a physically plausible duration-scaled bound."""
        val = float(driftRad)
        if not math.isfinite(val):
            return 0.0
        if hasSpliceBreaks:
            return max(-DRIFT_BOUND_RAD, min(DRIFT_BOUND_RAD, val))
        is_arm = int(slot) in (SLOT_L_UA, SLOT_R_UA)
        dur = float(captureDurationSec)
        trav = float(torsoYawTravelDeg)
        trav_ok = trav if math.isfinite(trav) else 0.0
        if math.isfinite(dur) and dur > 0.0:
            if is_arm and dur < SHORT_CAPTURE_ARM_DRIFT_MIN_SEC and trav_ok < SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG:
                return 0.0
            lim = max_physical_drift_rad(dur, is_arm)
        else:
            lim = DRIFT_BOUND_RAD
        return max(-lim, min(lim, val))

    clamp_end_drift_rad = clampEndDriftRad

    @classmethod
    def _apply_foot_mounting_to_trackers11(
        cls,
        outcome: SolveOutcome,
        trackers11: Sequence[Optional[Tracker]],
        roles_swapped_to_canonical: bool,
        mounted_mask_out: Optional[List[int]],
    ) -> int:
        foot_map = outcome.footOutcomes
        if not foot_map:
            return 0
        world_yaw_stand = float(outcome.hmdYawStandRad)
        cap_dur = float(getattr(outcome, "captureDurationSec", 0.0))
        has_splice = bool(getattr(outcome, "hasSpliceBreaks", False))
        torso_trav = float(getattr(outcome, "torsoYawTravelDeg", 0.0))
        applied = 0
        raw_map = outcome.rawSlotForCanonical
        for can_slot, pos in ((SLOT_L_FOOT, TrackerPosition.LEFT_FOOT), (SLOT_R_FOOT, TrackerPosition.RIGHT_FOOT)):
            fo = foot_map.get(pos)
            if fo is None:
                continue
            if roles_swapped_to_canonical:
                target_slot = can_slot
            else:
                target_slot = int(raw_map[can_slot]) if (raw_map is not None and can_slot < len(raw_map)) else can_slot
            if not (0 <= target_slot < cls.MAX_SLOTS):
                continue
            tr = trackers11[target_slot]
            if tr is None or (not tr.send_data) or (not tr.allow_mounting) or tr.is_external_6dof:
                continue
            if fo.confident:
                drift_f = cls.clampEndDriftRad(float(fo.endDriftRad), can_slot, cap_dur, has_splice, torso_trav)
                hmd_yaw_eff = world_yaw_stand - drift_f
                tr.apply_continuous_mounting_from_stand(
                    np.asarray(fo.qRawStand, dtype=np.float64),
                    f32(hmd_yaw_eff),
                    f32(float(fo.phiRad)),
                )
                if mounted_mask_out is not None:
                    mounted_mask_out[0] |= 1 << target_slot
                applied += 1
        return applied

    @classmethod
    def applyFootMountingToSkeleton(
        cls,
        outcome: SolveOutcome,
        skeleton: HumanSkeleton,
        refStand: Any = None,
        rolesSwappedToCanonical: bool = False,
    ) -> int:
        t11 = cls.getSkeletonTrackers11(skeleton)
        return cls._apply_foot_mounting_to_trackers11(outcome, t11, bool(rolesSwappedToCanonical), None)

    apply_foot_mounting_to_skeleton = applyFootMountingToSkeleton

    @classmethod
    def applyOutcomeToSkeleton(
        cls,
        outcome: SolveOutcome,
        skeleton: HumanSkeleton,
        resetSource: str = "ContinuousAutoMount",
        rolesSwappedToCanonical: bool = False,
    ) -> int:
        yaw_q = lambda r: np.array(qrot_y_s(f32(r)), dtype=np.float64)
        t11 = cls.getSkeletonTrackers11(skeleton)
        world_yaw_stand = float(outcome.hmdYawStandRad)
        ref_stand = yaw_q(world_yaw_stand)
        pt, head = skeleton.pos_trackers, skeleton.head_tracker
        hq = head.get_adjusted_rot() if (head is not None and head.send_data and head.has_rot) else None
        head_now_ref = (
            yaw_q(hmd_yaw_rad(hq[0], hq[1], hq[2], hq[3]))
            if (hq is not None and is_finite_quat(hq[0], hq[1], hq[2], hq[3], 1e-24))
            else ref_stand
        )
        actually_applied = 0
        handled_mask = 0
        mounted_mask = [0]
        raw_map = outcome.rawSlotForCanonical
        end_dr = outcome.endDriftRad
        st_dy = outcome.stanceDyRad
        cap_dur = float(getattr(outcome, "captureDurationSec", 0.0))
        has_splice = bool(getattr(outcome, "hasSpliceBreaks", False))
        torso_trav = float(getattr(outcome, "torsoYawTravelDeg", 0.0))

        for c in range(cls.NUM_TRACKERS):
            if rolesSwappedToCanonical:
                target_slot = c
            else:
                target_slot = int(raw_map[c]) if (raw_map is not None and c < len(raw_map)) else c
            if not (0 <= target_slot < cls.MAX_SLOTS):
                continue
            tr = t11[target_slot]
            if tr is None or (not tr.send_data) or tr.is_external_6dof:
                continue
            handled_mask |= 1 << target_slot
            if bool(outcome.confident[c]) and tr.allow_mounting:
                raw_drift_c = float(end_dr[c]) if (end_dr is not None and c < len(end_dr)) else 0.0
                drift_c = cls.clampEndDriftRad(raw_drift_c, c, cap_dur, has_splice, torso_trav)
                hmd_yaw_eff = world_yaw_stand - drift_c
                # Preserve calibrated anatomical humeral resting yaw (stance_dy) across yaw resets for upper arms.
                arm_stance_dy = 0.0
                if c in (7, 8) and st_dy is not None and c < len(st_dy) and math.isfinite(float(st_dy[c])):
                    arm_stance_dy = max(-0.7853981633974483, min(0.7853981633974483, float(st_dy[c])))
                tr.apply_continuous_mounting_from_stand(
                    np.asarray(outcome.qRawStand[c], dtype=np.float64),
                    f32(hmd_yaw_eff),
                    f32(float(outcome.phiRad[c])),
                    yaw_reset_offset_rad=arm_stance_dy,
                )
                mounted_mask[0] |= 1 << target_slot
                actually_applied += 1
            elif (not bool(outcome.confident[c])) and tr.allow_reset and tr.needs_reset:
                tr.reset_full(head_now_ref)

        actually_applied += cls._apply_foot_mounting_to_trackers11(
            outcome,
            t11,
            bool(rolesSwappedToCanonical),
            mounted_mask,
        )

        for r in range(cls.NUM_TRACKERS):
            if (handled_mask & (1 << r)) != 0 or (mounted_mask[0] & (1 << r)) != 0:
                continue
            tr = t11[r]
            if tr is None or (not tr.send_data) or tr.is_external_6dof:
                continue
            if tr.allow_reset and tr.needs_reset:
                tr.reset_full(head_now_ref)

        if actually_applied > 0:
            lf_solved = (mounted_mask[0] & (1 << SLOT_L_FOOT)) != 0
            rf_solved = (mounted_mask[0] & (1 << SLOT_R_FOOT)) != 0
            for solved_f, foot, shin in ((lf_solved, pt[11], pt[9]), (rf_solved, pt[12], pt[10])):
                if solved_f or foot is None or (not foot.allow_reset) or foot.is_computed or (not foot.send_data) or foot.is_external_6dof:
                    continue
                qs = shin.get_physics_rot() if (shin is not None and shin.send_data and shin.has_rot) else None
                foot_ref = (
                    yaw_q(hmd_yaw_rad(qs[0], qs[1], qs[2], qs[3]))
                    if (
                        qs is not None
                        and is_finite_quat(qs[0], qs[1], qs[2], qs[3], 1e-24)
                        and qrot_s(qs[0], qs[1], qs[2], qs[3], 0.0, 1.0, 0.0)[1] > f32(0.70)
                    )
                    else head_now_ref
                )
                if foot.needs_reset or (not foot.has_reset_applied):
                    foot.reset_full(foot_ref)
                else:
                    foot.reset_yaw(foot_ref)
            extra_list = [pt[2], pt[13], pt[14], pt[19], pt[20], pt[17], pt[18]] + ([pt[3]] if pt[4] is not None else [])
            for ex in extra_list:
                if (
                    ex is not None
                    and ex.allow_reset
                    and (not ex.is_computed)
                    and (not ex.has_pos)
                    and ex.send_data
                    and (not ex.is_external_6dof)
                    and (ex.needs_reset or (not ex.has_reset_applied))
                ):
                    ex.reset_full(head_now_ref)
            lt = getattr(skeleton, "leg_tweaks", None)
            loc = getattr(skeleton, "localizer", None)
            if lt is not None:
                if hasattr(lt, "reset_buffer"):
                    lt.reset_buffer()
            if loc is not None and hasattr(loc, "reset"):
                loc.reset()
        return actually_applied

    apply_outcome_to_skeleton = applyOutcomeToSkeleton

    @classmethod
    def _build_initial_bones13(
        cls,
        headShift: float,
        neckLength: float,
        shouldersWidth: float,
        shouldersDistance: float,
        upperArmLength: float,
        lowerArmLength: float,
        upperChestLen: float,
        chestLen: float,
        waistLen: float,
        hipLen: float,
        upperLegLen: float,
        lowerLegLen: float,
        hipsWidth: float,
    ) -> np.ndarray:
        b = np.empty(NUM_BONES, dtype=np.float64)
        b[BONE_HEAD] = float(headShift)
        b[BONE_NECK] = float(neckLength)
        b[BONE_UPPER_CHEST] = float(upperChestLen)
        b[BONE_CHEST] = float(chestLen)
        b[BONE_WAIST] = float(waistLen)
        b[BONE_HIP] = float(hipLen)
        b[BONE_UPPER_LEG] = float(upperLegLen)
        b[BONE_LOWER_LEG] = float(lowerLegLen)
        b[BONE_HIPS_WIDTH] = float(hipsWidth)
        b[BONE_SHOULDERS_WIDTH] = float(shouldersWidth)
        b[BONE_SHOULDERS_DISTANCE] = float(shouldersDistance)
        b[BONE_UPPER_ARM] = float(upperArmLength)
        b[BONE_LOWER_ARM] = float(lowerArmLength)
        return b

    @classmethod
    def _detect_status_from_bones13(cls, bones13: np.ndarray) -> Any:
        O = SkeletonConfigOffsets
        height_m = float(
            bones13[BONE_NECK]
            + bones13[BONE_UPPER_CHEST]
            + bones13[BONE_CHEST]
            + bones13[BONE_WAIST]
            + bones13[BONE_HIP]
            + bones13[BONE_UPPER_LEG]
            + bones13[BONE_LOWER_LEG]
        )
        sc = (height_m / DEFAULT_PROPORTIONS_HEIGHT_M) if DEFAULT_PROPORTIONS_HEIGHT_M > 0.1 else 1.0
        max_raw = 0.0
        max_sc = 0.0
        scalable = (
            (BONE_NECK, O.NECK),
            (BONE_UPPER_CHEST, O.UPPER_CHEST),
            (BONE_CHEST, O.CHEST),
            (BONE_WAIST, O.WAIST),
            (BONE_HIP, O.HIP),
            (BONE_UPPER_LEG, O.UPPER_LEG),
            (BONE_LOWER_LEG, O.LOWER_LEG),
            (BONE_UPPER_ARM, O.UPPER_ARM),
            (BONE_LOWER_ARM, O.LOWER_ARM),
        )
        for bi, off in scalable:
            v = float(bones13[bi])
            d = float(OFFSET_DEFAULTS[int(off)])
            max_raw = max(max_raw, abs(v - d) * 100.0)
            max_sc = max(max_sc, abs(v - d * sc) * 100.0)
        fixed = (
            (BONE_HEAD, O.HEAD),
            (BONE_HIPS_WIDTH, O.HIPS_WIDTH),
            (BONE_SHOULDERS_WIDTH, O.SHOULDERS_WIDTH),
            (BONE_SHOULDERS_DISTANCE, O.SHOULDERS_DISTANCE),
        )
        for bi, off in fixed:
            v = float(bones13[bi])
            d = float(OFFSET_DEFAULTS[int(off)])
            max_raw = max(max_raw, abs(v - d) * 100.0)
            max_sc = max(max_sc, abs(v - d) * 100.0)
        if max_raw < 0.3:
            return ProportionsStatus.RAW_DEFAULT
        if max_sc < 0.8:
            return ProportionsStatus.HEIGHT_SCALED_ONLY
        return ProportionsStatus.CALIBRATED

    @classmethod
    def _invalid_outcome(
        cls,
        conn: np.ndarray,
        reason: str,
        stand_locked: bool = False,
        q_stand: Optional[List[Quaternion]] = None,
        hy_stand: float = 0.0,
        slot_mountable_flags: Optional[np.ndarray] = None,
    ) -> SolveOutcome:
        conn_arr = np.asarray(conn, dtype=np.bool_).ravel()
        conn9 = np.zeros(cls.NUM_TRACKERS, dtype=np.bool_)
        n_c9 = min(cls.NUM_TRACKERS, conn_arr.size)
        conn9[:n_c9] = conn_arr[:n_c9]
        mountable_idxs = [
            k
            for k in range(conn_arr.size)
            if bool(conn_arr[k])
            and (slot_mountable_flags is None or k >= slot_mountable_flags.size or bool(slot_mountable_flags[k]))
        ]
        skipped = [cls.BODY_PARTS_11[k] if k < len(cls.BODY_PARTS_11) else f"SLOT_{k}" for k in mountable_idxs]
        hints = ["Stand still for 2-3 seconds at the start"] if not stand_locked else []
        res = MountingResult(0, len(mountable_idxs), skipped, False, reason, missingMotionHints=hints)
        return SolveOutcome(
            valid=False,
            standLocked=stand_locked,
            qRawStand=list(q_stand[: cls.NUM_TRACKERS]) if q_stand is not None else [Quaternion.IDENTITY] * cls.NUM_TRACKERS,
            hmdYawStandRad=float(hy_stand),
            phiRad=np.zeros(cls.NUM_TRACKERS, dtype=np.float64),
            peakTiltDeg=np.zeros(cls.NUM_TRACKERS, dtype=np.float64),
            planarity=np.zeros(cls.NUM_TRACKERS, dtype=np.float64),
            confident=np.zeros(cls.NUM_TRACKERS, dtype=np.bool_),
            connected=conn9,
            mermaidRefined=False,
            mermaidDeltaDeg=np.zeros(cls.NUM_TRACKERS, dtype=np.float64),
            walkFwdSamples=0,
            result=res,
        )

    @classmethod
    def _solve_unified_with_splice_flag(
        cls,
        cap_in: CaptureInput,
        cfg: SolveConfig,
        *,
        prior_u_in_bnew: Optional[np.ndarray] = None,
        prior_valid_mask: int = 0,
        prior_r_right_old: Optional[np.ndarray] = None,
        prior_has_mnt: Optional[np.ndarray] = None,
    ) -> tuple[SolveResult, bool, StrapPriorFitReport, float]:
        if int(cap_in.n_frames) < 8 or int(cap_in.k_slots) <= 0:
            return (
                build_fallback_result(
                    cfg,
                    int(cap_in.k_slots),
                    "Capture too short or no connected body trackers",
                ),
                False,
                build_empty_strap_fit_report(),
                0.0,
            )
        s012 = run_stages_0_to_2(cap_in, cfg, release_proc=True)
        if s012 is None:
            return (
                build_fallback_result(
                    cfg,
                    int(cap_in.k_slots),
                    "Capture too short or no connected body trackers",
                ),
                False,
                build_empty_strap_fit_report(),
                0.0,
            )
        has_splice = bool(s012.splice_break_times.size > 0)
        torso_trav = float(getattr(s012, "torso_yaw_travel_deg", 0.0))
        res, fit_report = run_stages_3_to_4_from_s012_with_strap_fit(
            cap_in,
            cfg,
            s012,
            prior_u_in_bnew=prior_u_in_bnew,
            prior_valid_mask=prior_valid_mask,
            prior_r_right_old=prior_r_right_old,
            prior_has_mnt=prior_has_mnt,
        )
        return res, has_splice, fit_report, torso_trav

    @classmethod
    def _build_outcome_from_unified(
        cls,
        res: SolveResult,
        conn_hint: np.ndarray,
        stand_locked_override: bool,
        slot_mountable_flags: Optional[np.ndarray] = None,
        capture_duration_sec: float = 0.0,
        has_splice_breaks: bool = False,
        strap_fit_report: Optional[StrapPriorFitReport] = None,
        torso_yaw_travel_deg: float = 0.0,
        polarity_binding_snapshot: Optional[PolarityBindingSnapshot] = None,
    ) -> SolveOutcome:
        if not res.solved:
            return cls._invalid_outcome(
                conn_hint,
                res.message,
                stand_locked=bool(stand_locked_override and res.stand_locked),
                slot_mountable_flags=slot_mountable_flags,
            )

        applied_cnt = 0
        total_cnt = 0
        skipped_parts: List[str] = []
        for k in range(cls.MAX_SLOTS):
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
                    skipped_parts.append(cls.BODY_PARTS_11[k])

        valid = applied_cnt > 0
        if not valid:
            summary = f"No trackers had sufficient motion to mount ({total_cnt} connected)"
        elif not skipped_parts:
            summary = f"Unified Auto-Mount solved {applied_cnt}/{total_cnt} trackers"
        else:
            summary = f"Unified Auto-Mount solved {applied_cnt}/{total_cnt} trackers (skipped: {', '.join(skipped_parts)})"

        torso_trav = float(torso_yaw_travel_deg)
        if not math.isfinite(torso_trav):
            torso_trav = 0.0
        foot_outcomes: Dict[TrackerPosition, FootMountOutcome] = {}
        for slot_f, pos_f in ((SLOT_L_FOOT, TrackerPosition.LEFT_FOOT), (SLOT_R_FOOT, TrackerPosition.RIGHT_FOOT)):
            if bool(res.connected[slot_f]):
                qf = res.q_raw_stand_eff[slot_f]
                foot_outcomes[pos_f] = FootMountOutcome(
                    qRawStand=Quaternion(float(qf[0]), float(qf[1]), float(qf[2]), float(qf[3])),
                    phiRad=float(-res.alpha_rad[slot_f]),
                    endDriftRad=cls.clampEndDriftRad(
                        float(res.end_drift_rad[slot_f]),
                        slot_f,
                        capture_duration_sec,
                        has_splice_breaks,
                        torso_trav,
                    ),
                    confident=bool(res.mount_confident[slot_f]),
                )

        pol_diags = [
            AccelPolarityDiagnostic(
                slot=int(f.slot),
                bodyPart=cls.BODY_PARTS_11[int(f.slot)] if 0 <= int(f.slot) < len(cls.BODY_PARTS_11) else f"SLOT_{int(f.slot)}",
                o24Index=int(f.o24_index),
                label=str(f.label),
                votes=int(f.votes),
                r2=float(f.r2),
                vertCorr=float(f.vert_corr),
            )
            for f in res.accel_polarity_faults
        ]

        from shark_py.shark.blind_tracker_auto_id import defaultApplySwapsForCandidates

        sw_cands = list(res.swap_candidates)
        sw_snr = float(res.swap_snr_lr)
        sw_lrc = bool(res.swap_lr_confident)
        sw_def = defaultApplySwapsForCandidates(sw_cands, sw_snr, hasUnassigned=False)

        fit_rep = strap_fit_report if strap_fit_report is not None else build_empty_strap_fit_report(res.strap_gamma)
        st_arr = np.asarray(fit_rep.status_code, dtype=np.int32).copy()
        sg_arr = np.asarray(fit_rep.strap_gamma, dtype=np.float64)
        mcg_arr = np.asarray(fit_rep.min_comp_gamma, dtype=np.float64)
        v_mask = int(fit_rep.verified_mask)
        s_mask = int(fit_rep.shifted_mask)

        stand_locked_eff = bool(stand_locked_override and res.stand_locked)
        q_mask = int(res.accel_polarity_quarantined_mask)

        def _slot_eligible(s: int) -> bool:
            if not bool(res.connected[s]):
                return False
            if (q_mask & (1 << s)) != 0:
                return False
            raw_s = int(res.raw_slot_for_canonical[s]) if s < res.raw_slot_for_canonical.size else s
            if slot_mountable_flags is not None and 0 <= raw_s < slot_mountable_flags.size:
                if not bool(slot_mountable_flags[raw_s]):
                    return False
            return True

        has_hip = _slot_eligible(0)
        has_waist = _slot_eligible(1)
        has_chest = _slot_eligible(2)
        has_lth = _slot_eligible(3)
        has_rth = _slot_eligible(4)
        has_lsh = _slot_eligible(5)
        has_rsh = _slot_eligible(6)
        has_lua = _slot_eligible(SLOT_L_UA)
        has_rua = _slot_eligible(SLOT_R_UA)

        active_edges: List[int] = []
        if has_hip and has_waist and has_chest:
            active_edges.extend((0, 1))
        elif has_waist and has_chest:
            active_edges.append(1)
        elif has_hip and has_chest:
            active_edges.append(8)
        elif has_hip and has_waist:
            active_edges.append(0)
        if has_hip and has_lth:
            active_edges.append(2)
        if has_hip and has_rth:
            active_edges.append(3)
        if has_lth and has_lsh:
            active_edges.append(4)
        if has_rth and has_rsh:
            active_edges.append(5)
        if has_chest and has_lua:
            active_edges.append(6)
        if has_chest and has_rua:
            active_edges.append(7)

        strap_total_cnt = len(active_edges)
        strap_locked_cnt = sum(1 for e in active_edges if (v_mask & (1 << e)) != 0)
        strap_shifted_edges = [
            ALL_EDGES[e].name for e in active_edges if int(st_arr[e]) == int(StrapFitCode.PRIOR_MISMATCH_SHIFTED)
        ]
        unverified_edges = [
            ALL_EDGES[e].name for e in active_edges if (v_mask & (1 << e)) == 0
        ]

        missing_hints: List[str] = []
        if q_mask != 0:
            fault_names = [
                cls.BODY_PARTS_11[s]
                for s in range(cls.NUM_TRACKERS)
                if (q_mask & (1 << s)) != 0 and bool(res.connected[s])
            ]
            if not fault_names:
                fault_names = [
                    cls.BODY_PARTS_11[s]
                    for s in range(len(cls.BODY_PARTS_11))
                    if (q_mask & (1 << s)) != 0
                ]
            parts_str = ", ".join(fault_names) if fault_names else f"mask=0x{q_mask:x}"
            missing_hints.append(
                f"Accelerometer polarity/sensor fault detected on {parts_str} - update firmware or check tracker orientation"
            )
        if not stand_locked_eff:
            missing_hints.append("Stand still for 2-3 seconds at the start")
        if has_chest and (has_hip or has_waist):
            torso_edges = [e for e in active_edges if e in (0, 1, 8)]
            torso_weak = any(
                ((v_mask & (1 << e)) == 0)
                and (float(mcg_arr[e]) < 0.35 or float(sg_arr[e]) < STRAP_GAMMA_OVERWRITE_THRESH)
                for e in torso_edges
            )
            torso_unconf = any(_slot_eligible(s) and (not bool(res.mount_confident[s])) for s in (0, 1, 2))
            if int(res.squat_bend_frames) < 15 or torso_weak or torso_unconf:
                missing_hints.append("Add a squat/forward bow with a gentle torso twist")
        leg_edges = [e for e in active_edges if e in (2, 3, 4, 5)]
        leg_weak = any(
            ((v_mask & (1 << e)) == 0)
            and (float(mcg_arr[e]) < 0.35 or float(sg_arr[e]) < STRAP_GAMMA_OVERWRITE_THRESH)
            for e in leg_edges
        )
        leg_unconf = any(_slot_eligible(s) and (not bool(res.mount_confident[s])) for s in (3, 4, 5, 6))
        if (leg_edges and leg_weak) or leg_unconf:
            missing_hints.append("Take 2-4 steps with a turn or knee raise")
        if has_lua or has_rua:
            arm_edges = [e for e in active_edges if e in (6, 7)]
            arm_weak = any(
                ((v_mask & (1 << e)) == 0)
                and (float(mcg_arr[e]) < 0.35 or float(sg_arr[e]) < STRAP_GAMMA_OVERWRITE_THRESH)
                for e in arm_edges
            )
            arm_unconf = any(_slot_eligible(s) and (not bool(res.mount_confident[s])) for s in (SLOT_L_UA, SLOT_R_UA))
            has_arm_hand_obs = int(getattr(res, "arm_frames", 0)) > 0
            if (has_arm_hand_obs and (not bool(res.arms_solved))) or (arm_edges and arm_weak) or arm_unconf:
                missing_hints.append("Sweep bent elbows (70-130 deg) with a raised arc and bicep curl")
        if strap_shifted_edges:
            missing_hints.append(
                f"Shifted strap detected on {', '.join(strap_shifted_edges)} - re-run with full movement to lock"
            )

        mnt_res = MountingResult(
            appliedCount=applied_cnt,
            totalCount=total_cnt,
            skippedParts=skipped_parts,
            mermaidRefined=bool(res.mermaid_refined),
            summary=summary,
            swapDetected=len(sw_cands) > 0,
            swapCount=len(sw_cands),
            swapSnrLr=sw_snr,
            swapLrConfident=sw_lrc,
            defaultApplySwaps=sw_def,
            swapCandidates=sw_cands,
            strapLockedCount=strap_locked_cnt,
            strapTotalCount=strap_total_cnt,
            strapShiftedEdges=strap_shifted_edges,
            unverifiedEdges=unverified_edges,
            missingMotionHints=missing_hints,
            armsSolved=bool(res.arms_solved),
            armRmsCm=float(res.arm_rms_cm),
        )
        raw_map = np.full(cls.MAX_SLOTS, -1, dtype=np.int32)
        n_copy = min(cls.MAX_SLOTS, res.raw_slot_for_canonical.size)
        raw_map[:n_copy] = res.raw_slot_for_canonical[:n_copy]

        return SolveOutcome(
            valid=valid,
            standLocked=stand_locked_eff,
            qRawStand=[
                Quaternion(
                    float(res.q_raw_stand_eff[k, 0]),
                    float(res.q_raw_stand_eff[k, 1]),
                    float(res.q_raw_stand_eff[k, 2]),
                    float(res.q_raw_stand_eff[k, 3]),
                )
                for k in range(cls.NUM_TRACKERS)
            ],
            hmdYawStandRad=float(res.world_yaw_stand_rad),
            phiRad=np.array([-float(res.alpha_rad[k]) for k in range(cls.NUM_TRACKERS)], dtype=np.float64),
            peakTiltDeg=np.array(res.peak_tilt_deg[: cls.NUM_TRACKERS], dtype=np.float64, copy=True),
            planarity=np.array(res.planarity[: cls.NUM_TRACKERS], dtype=np.float64, copy=True),
            confident=np.array(res.mount_confident[: cls.NUM_TRACKERS], dtype=np.bool_, copy=True),
            connected=np.array(res.connected[: cls.NUM_TRACKERS], dtype=np.bool_, copy=True),
            mermaidRefined=bool(res.mermaid_refined),
            mermaidDeltaDeg=np.array(res.mermaid_delta_deg[: cls.NUM_TRACKERS], dtype=np.float64, copy=True),
            walkFwdSamples=int(res.walk_fwd_samples),
            result=mnt_res,
            solvedStrapWarmStart=res.strap_warm_start,
            solvedStrapGamma=np.array(res.strap_gamma[:TOTAL_EDGE_SLOTS], dtype=np.float64, copy=True),
            endDriftRad=np.array(
                [
                    cls.clampEndDriftRad(float(res.end_drift_rad[k]), k, capture_duration_sec, has_splice_breaks, torso_trav)
                    for k in range(cls.NUM_TRACKERS)
                ],
                dtype=np.float64,
            ),
            footOutcomes=foot_outcomes if foot_outcomes else None,
            accelPolarityQuarantinedMask=int(res.accel_polarity_quarantined_mask),
            mountSigmaDeg=np.array(res.mount_sigma_deg[: cls.NUM_TRACKERS], dtype=np.float64, copy=True),
            mountGamma=np.array(res.mount_gamma[: cls.NUM_TRACKERS], dtype=np.float64, copy=True),
            swapCandidates=sw_cands,
            verifiedRoleSlots=[int(v) for v in res.predicted_slots.tolist()],
            accelPolarityFaults=pol_diags,
            rawSlotForCanonical=raw_map,
            stanceDyRad=np.array(res.stance_dy_rad[: cls.NUM_TRACKERS], dtype=np.float64, copy=True),
            swapSnrLr=sw_snr,
            swapLrConfident=sw_lrc,
            defaultApplySwaps=sw_def,
            captureDurationSec=float(capture_duration_sec) if math.isfinite(float(capture_duration_sec)) else 0.0,
            hasSpliceBreaks=bool(has_splice_breaks),
            torsoYawTravelDeg=torso_trav,
            strapFitStatus=st_arr,
            strapVerifiedMask=v_mask,
            strapShiftedMask=s_mask,
            strapFitReport=fit_rep,
            armsSolved=bool(res.arms_solved),
            armRmsCm=float(res.arm_rms_cm),
            squatBendFrames=int(res.squat_bend_frames),
            accelPolarityO24Idx=np.array(res.accel_polarity_o24_idx[: cls.MAX_SLOTS], dtype=np.int32, copy=True),
            accelPolarityFaultMask=int(getattr(res, "accel_polarity_fault_mask", 0)),
            accelPolarityEvaluatedMask=int(getattr(res, "accel_polarity_evaluated_mask", 0)),
            polarityBindingSnapshot=polarity_binding_snapshot,
        )

    @staticmethod
    def _compute_prior_valid_mask(u_arr: Optional[np.ndarray]) -> int:
        if u_arr is None:
            return 0
        arr = np.asarray(u_arr, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 6:
            return 0
        mask = 0
        n_rows = min(TOTAL_EDGE_SLOTS, int(arr.shape[0]))
        for e_idx in range(n_rows):
            r = arr[e_idx, :6]
            v0, v1, v2, v3, v4, v5 = (
                float(r[0]),
                float(r[1]),
                float(r[2]),
                float(r[3]),
                float(r[4]),
                float(r[5]),
            )
            norm_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5
            if math.isfinite(norm_sq) and norm_sq > 1e-8 and _valid_geom(e_idx, v0, v1, v2, v3, v4, v5):
                mask |= 1 << e_idx
        return mask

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
        armsCopy: Sequence[Any],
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
        kSlots: Optional[int] = None,
        isImu: Optional[np.ndarray] = None,
        hasAcceleration: Optional[np.ndarray] = None,
        hasHandRotL: Optional[np.ndarray] = None,
        handRotL: Optional[np.ndarray] = None,
        handNeedResetL: Optional[np.ndarray] = None,
        hasHandRotR: Optional[np.ndarray] = None,
        handRotR: Optional[np.ndarray] = None,
        handNeedResetR: Optional[np.ndarray] = None,
        handOffsetY: float = 0.035,
        handOffsetZ: float = 0.13,
        priorStatus: Any = None,
    ) -> SolveOutcome:
        n = int(nTotal)
        conn_b = np.asarray(connCopy, dtype=np.bool_).ravel()
        imu_b = None if isImu is None else np.asarray(isImu, dtype=np.bool_).ravel()
        acc_b = None if hasAcceleration is None else np.asarray(hasAcceleration, dtype=np.bool_).ravel()
        total_conn = sum(
            1
            for k in range(conn_b.size)
            if bool(conn_b[k]) and (imu_b is None or k >= imu_b.size or bool(imu_b[k]))
        )
        if n < 10 or total_conn == 0:
            return cls._invalid_outcome(conn_b, "Not enough frames captured", slot_mountable_flags=imu_b)

        qr_a = np.asarray(qRaw, dtype=np.float64)
        if kSlots is None:
            if qr_a.ndim == 3:
                k_eff = int(qr_a.shape[1])
            elif n > 0 and qr_a.size >= n * cls.MAX_SLOTS * 4:
                k_eff = cls.MAX_SLOTS
            else:
                k_eff = cls.NUM_TRACKERS
        else:
            k_eff = int(kSlots)

        init_bones = cls._build_initial_bones13(
            headShift,
            neckLength,
            shouldersWidth,
            shouldersDistance,
            upperArmLength,
            lowerArmLength,
            upperChestLen,
            chestLen,
            waistLen,
            hipLen,
            upperLegLen,
            lowerLegLen,
            hipsWidth,
        )
        cm_a = np.asarray(connMask, dtype=np.int32)
        cap_in = CaptureInput(
            n_frames=n,
            k_slots=k_eff,
            t_sec=np.asarray(tSec, dtype=np.float64),
            hmd_pos=np.asarray(hmdPos, dtype=np.float64),
            hmd_rot=np.asarray(hmdRot, dtype=np.float64),
            conn_mask=cm_a,
            fresh_mask=cm_a,
            conn_per_slot=None,
            fresh_per_slot=None,
            q_raw=qr_a,
            a_raw=np.asarray(aRaw, dtype=np.float64),
            has_hand_l=None if hasHandL is None else np.asarray(hasHandL, dtype=np.bool_),
            hand_pos_l=None if handPosL is None else np.asarray(handPosL, dtype=np.float64),
            has_hand_rot_l=None if hasHandRotL is None else np.asarray(hasHandRotL, dtype=np.bool_),
            hand_rot_l=None if handRotL is None else np.asarray(handRotL, dtype=np.float64),
            hand_need_reset_l=None if handNeedResetL is None else np.asarray(handNeedResetL, dtype=np.bool_),
            has_hand_r=None if hasHandR is None else np.asarray(hasHandR, dtype=np.bool_),
            hand_pos_r=None if handPosR is None else np.asarray(handPosR, dtype=np.float64),
            has_hand_rot_r=None if hasHandRotR is None else np.asarray(hasHandRotR, dtype=np.bool_),
            hand_rot_r=None if handRotR is None else np.asarray(handRotR, dtype=np.float64),
            hand_need_reset_r=None if handNeedResetR is None else np.asarray(handNeedResetR, dtype=np.bool_),
            arms_reset_modes=np.array([int(m) for m in armsCopy], dtype=np.int32),
            slot_mapping=None,
            is_imu=imu_b,
            has_acceleration=acc_b,
            quat_order="wxyz",
        )
        u_arr = None if uNomPriors is None else np.asarray(uNomPriors, dtype=np.float64)
        eff_status = priorStatus if priorStatus is not None else cls._detect_status_from_bones13(init_bones)
        cfg = SolveConfig(
            fixed_bone_lengths=True,
            initial_bone_lengths_m=init_bones,
            prior_status=eff_status,
            stand_anchor=None,
            u_nom_priors=u_arr,
            using_learned_u=bool(usingLearnedU),
            enable_o24_polarity_check=True,
            enable_role_verification=True,
            blind_unassigned_mode=False,
            enable_drift_splines=True,
            compute_strap_warm_start=bool(computeStrapWarmStart),
            hand_offset_y=float(handOffsetY),
            hand_offset_z=float(handOffsetZ),
        )
        eff_prior_mask = cls._compute_prior_valid_mask(u_arr) if (bool(usingLearnedU) and u_arr is not None) else 0
        res, has_splice, fit_report, torso_trav = cls._solve_unified_with_splice_flag(
            cap_in,
            cfg,
            prior_u_in_bnew=u_arr if eff_prior_mask != 0 else None,
            prior_valid_mask=eff_prior_mask,
        )
        cap_dur = float(cap_in.t_sec[-1] - cap_in.t_sec[0]) if cap_in.n_frames >= 2 else 0.0
        return cls._build_outcome_from_unified(
            res=res,
            conn_hint=conn_b,
            stand_locked_override=res.stand_locked,
            slot_mountable_flags=imu_b,
            capture_duration_sec=cap_dur,
            has_splice_breaks=has_splice,
            strap_fit_report=fit_report,
            torso_yaw_travel_deg=torso_trav,
        )

    solve_batch_with_smart_stand = solveBatchWithSmartStand

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: State = State.IDLE
        self._start_ns: int = 0
        self._last_elapsed: float = 0.0
        self._stand_locked: bool = False
        self._hy_stand: float = 0.0
        self._y_stand: float = 1.60
        self._exp_h: float = 1.60
        self._r_stand = np.tile(np.eye(3, dtype=np.float64).ravel(), (self.MAX_SLOTS, 1))
        self._q_stand: List[Quaternion] = [Quaternion.IDENTITY] * self.MAX_SLOTS
        self._conn = np.zeros(self.MAX_SLOTS, dtype=np.bool_)
        self._arms: List[ArmsResetModes] = [ArmsResetModes.BACK] * self.MAX_SLOTS
        self._slot_is_imu = np.ones(self.MAX_SLOTS, dtype=np.bool_)
        self._slot_has_acc = np.ones(self.MAX_SLOTS, dtype=np.bool_)
        self._slot_allow_mount = np.ones(self.MAX_SLOTS, dtype=np.bool_)
        self._cached_hand_off_y: float = 0.035
        self._cached_hand_off_z: float = 0.13

        self._st_buf: Optional[Dict[str, np.ndarray]] = None
        self._st_head: int = 0
        self._st_cnt: int = 0
        self._still_t: float = -1.0
        self._still_y: float = 0.0

        self._cap = IkCaptureBuffer(
            k_slots=self.MAX_SLOTS,
            use_bitmasks=True,
            track_fresh_mask=True,
            include_hand_rot_and_reset=True,
            initial_cap=self.INITIAL_CAPTURE_CAP,
            max_frames=self.MAX_CAPTURE_FRAMES,
        )
        self._tr_scr: List[Optional[Tracker]] = [None] * self.MAX_SLOTS
        self._helper = IkSkeletonCaptureHelper(self.MAX_SLOTS)
        self._d_stride: int = 1
        self._d_idx: int = 0

        self._sq_pk: float = 0.0
        self._w_fwd: int = 0
        self._l_hc: int = 0
        self._l_hw: int = 0
        self._l_pk = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._l_pl = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._l_cf = np.zeros(self.NUM_TRACKERS, dtype=np.bool_)
        self._lat_cf = np.zeros(self.NUM_TRACKERS, dtype=np.bool_)
        self._lat_pl = np.zeros(self.NUM_TRACKERS, dtype=np.float64)
        self._b_flt = np.zeros((6, self.NUM_TRACKERS), dtype=np.float64)
        self._b_int = np.zeros((2, self.NUM_TRACKERS), dtype=np.int32)
        self._l_pos_h = np.zeros((64, 3), dtype=np.float64)
        self._l_t_h = np.zeros(64, dtype=np.float64)
        self._last_res: Optional[MountingResult] = None
        self._last_out: Optional[SolveOutcome] = None
        self._last_canon_out: Optional[SolveOutcome] = None
        self._last_apply_did_swap: bool = False
        self._pol_snap: PolarityBindingSnapshot = make_empty_polarity_snapshot(self.MAX_SLOTS)

    state = property(lambda self: self._state)
    lastResult = property(lambda self: self._last_res)
    lastApplyDidSwap = last_apply_did_swap = property(lambda self: self._last_apply_did_swap)
    bufferedFrameCount = property(lambda self: int(self._cap.count) + self._st_cnt)
    isActive = is_active = property(lambda self: self._state != State.IDLE)

    def _ensure_st(self) -> Dict[str, np.ndarray]:
        if self._st_buf is None:
            c = self.STAND_BUF_CAP
            self._st_buf = {
                "t": np.zeros(c, dtype=np.float64),
                "cm": np.zeros(c, dtype=np.int32),
                "fm": np.zeros(c, dtype=np.int32),
                "om": np.zeros(c, dtype=np.float64),
                "vy": np.zeros(c, dtype=np.float64),
                "hy": np.zeros(c, dtype=np.float64),
                "q": np.zeros((c, self.MAX_SLOTS, 4), dtype=np.float64),
                "a": np.zeros((c, self.MAX_SLOTS, 3), dtype=np.float64),
                "hp": np.zeros((c, 3), dtype=np.float64),
                "hr": np.zeros((c, 4), dtype=np.float64),
                "hm": np.zeros(c, dtype=np.uint8),
                "hl": np.zeros((c, 2, 3), dtype=np.float64),
                "hrl": np.zeros((c, 2, 4), dtype=np.float64),
            }
        return self._st_buf

    def _release_stand_bufs(self) -> None:
        self._st_buf = None
        self._st_head = 0
        self._st_cnt = 0
        self._still_t = -1.0
        self._still_y = 0.0

    def _clear_bufs(self) -> None:
        self._release_stand_bufs()
        self._d_idx = 0
        self._d_stride = 1
        self._cap.release()

    def _reset_live(self) -> None:
        self._sq_pk = 0.0
        self._w_fwd = 0
        self._l_hc = 0
        self._l_hw = 0
        self._l_cf.fill(False)
        self._lat_cf.fill(False)
        self._b_int.fill(0)
        self._l_pk.fill(0.0)
        self._l_pl.fill(0.0)
        self._lat_pl.fill(0.0)
        self._b_flt.fill(0.0)

    def _clear_helper_ticks(self) -> None:
        self._helper.clear_tick_timing()

    def setSlotImuFlags(self, isImu: Sequence[bool] | np.ndarray, hasAcceleration: Sequence[bool] | np.ndarray) -> None:
        with self._lock:
            n_imu = min(len(isImu), self.MAX_SLOTS)
            n_acc = min(len(hasAcceleration), self.MAX_SLOTS)
            for k in range(n_imu):
                flag = bool(isImu[k])
                self._slot_is_imu[k] = flag
                self._slot_allow_mount[k] = flag
            for k in range(n_acc):
                self._slot_has_acc[k] = bool(self._slot_is_imu[k]) and bool(hasAcceleration[k])

    set_slot_imu_flags = setSlotImuFlags

    def clearLastResult(self) -> None:
        with self._lock:
            self._last_res = None
            self._last_out = None
            self._last_canon_out = None

    def syncAppliedResult(self, result: MountingResult) -> None:
        with self._lock:
            self._last_res = result
            self._last_out = None
            self._last_canon_out = None

    def start(self, nowNs: Optional[int] = None) -> None:
        with self._lock:
            self._clear_bufs()
            self._ensure_st()
            self._cap.ensure_allocated()
            self._last_res = None
            self._last_out = None
            self._last_canon_out = None
            self._state = State.SETTLING
            self._start_ns = time.perf_counter_ns() if nowNs is None else int(nowNs)
            self._last_elapsed = 0.0
            self._stand_locked = False
            self._hy_stand = 0.0
            self._y_stand = 1.60
            self._exp_h = 1.60
            self._conn.fill(False)
            self._arms = [ArmsResetModes.BACK] * self.MAX_SLOTS
            self._slot_is_imu.fill(True)
            self._slot_has_acc.fill(True)
            self._slot_allow_mount.fill(True)
            self._pol_snap = make_empty_polarity_snapshot(self.MAX_SLOTS)
            self._cached_hand_off_y = 0.035
            self._cached_hand_off_z = 0.13
            self._helper.reset_timing()
            self._reset_live()

    def cancel(self) -> None:
        with self._lock:
            self._clear_bufs()
            self._state = State.IDLE
            self._stand_locked = False
            self._last_elapsed = 0.0
            self._last_out = None
            self._last_canon_out = None
            self._slot_is_imu.fill(True)
            self._slot_has_acc.fill(True)
            self._slot_allow_mount.fill(True)
            self._pol_snap = make_empty_polarity_snapshot(self.MAX_SLOTS)
            self._helper.reset_timing()
            self._reset_live()

    def onTrackingPausedOrHmdOutage(self) -> None:
        with self._lock:
            if self._state != State.IDLE:
                self._clear_helper_ticks()
                self._still_t = -1.0

    clear_last_result = clearLastResult
    on_tracking_paused_or_hmd_outage = onTrackingPausedOrHmdOutage

    def tickFromSkeleton(self, skeleton: HumanSkeleton, nowNs: Optional[int] = None) -> None:
        with self._lock:
            if self._state == State.IDLE:
                return
            t_ns = time.perf_counter_ns() if nowNs is None else int(nowNs)
            head = skeleton.head_tracker
            htk = int(head.last_data_tick_ns) if head is not None else 0
            if (
                skeleton.pause_tracking
                or head is None
                or (not head.send_data)
                or (not head.has_pos)
                or (not head.has_rot)
                or (htk > 0 and (t_ns - htk) * 1e-6 > 100.0)
            ):
                self.onTrackingPausedOrHmdOutage()
                return
            hp = head.pos
            hq = head.get_adjusted_rot()
            if (not is_finite_xyz(hp[0], hp[1], hp[2])) or (not is_finite_quat(hq[0], hq[1], hq[2], hq[3], 1e-24)):
                self.onTrackingPausedOrHmdOutage()
                return
            el = max(0.0, (t_ns - self._start_ns) * 1e-9)
            self._last_elapsed = el
            if self._state == State.SETTLING:
                if el >= self.SETTLING_SEC:
                    self._state = State.STANDING
                    self._clear_helper_ticks()
                return

            self.fillSkeletonTrackers11(skeleton, self._tr_scr)
            h = self._helper
            ticks = [int(tr.last_data_tick_ns) if tr is not None else 0 for tr in self._tr_scr]
            if h._has_last_sample:
                dt_ns = t_ns - h.last_sample_ns
                if dt_ns < h.min_sample_interval_ns:
                    return
                any_adv = (htk != 0 and htk != h.prev_head_tick_ns) or any(
                    tk != 0 and tk != int(h.prev_tick_tracker_ns[k]) for k, tk in enumerate(ticks)
                )
                if dt_ns < h.HEARTBEAT_INTERVAL_NS and (not any_adv) and (htk != 0 or any(ticks)):
                    return

            h.hand_cache.resolve(skeleton, t_ns)
            lh, rh = h.hand_cache.resolved_l, h.hand_cache.resolved_r
            h.prev_tick_tracker_ns[: self.MAX_SLOTS] = ticks
            h.prev_head_tick_ns = htk
            h.last_sample_ns = t_ns
            h._has_last_sample = True

            q11 = np.zeros((self.MAX_SLOTS, 4), dtype=np.float64)
            q11[:, 0] = 1.0
            a11 = np.zeros((self.MAX_SLOTS, 3), dtype=np.float64)
            mask = 0
            fmask = 0
            for k, tr in enumerate(self._tr_scr):
                if tr is not None and tr.send_data and (tr.allow_mounting or tr.is_external_6dof):
                    is_opt = bool(tr.is_external_6dof)
                    is_imu_s = (not is_opt) and _is_physical_body_imu_base(tr)
                    has_acc_s = is_imu_s and bool(tr.is_imu) and bool(tr.has_acc)
                    mask |= 1 << k
                    self._conn[k] = True
                    self._arms[k] = tr.arms_reset_mode
                    self._slot_is_imu[k] = is_imu_s
                    self._slot_has_acc[k] = has_acc_s
                    self._slot_allow_mount[k] = bool(tr.allow_mounting) and (not is_opt)
                    tk = ticks[k]
                    max_age = self.STALE_IMU_NS if is_opt else max(self.STALE_IMU_NS, int(math.trunc(tr.hard_packet_age_ms() * 1_000_000.0)))
                    if tk == 0 or (t_ns - tk) <= max_age:
                        fmask |= 1 << k
                    q11[k] = tr.raw_rot
                    if has_acc_s:
                        record_polarity_snapshot_slot(self._pol_snap, k, tr)
                        tr.get_reference_adjusted_accel(a11[k], apply_polarity=False)

            def _pack_hand(ht: Any, attr: str) -> tuple[int, np.ndarray, np.ndarray]:
                if ht is not None and getattr(ht, "has_pos", False) and getattr(ht, "send_data", False):
                    bits = _HAND_BIT_POS
                    hr_ok = bool(getattr(ht, "has_rot", False))
                    if hr_ok:
                        bits |= _HAND_BIT_ROT
                    if (not bool(getattr(skeleton, attr, False))) or bool(getattr(ht, "needs_reset", False)):
                        bits |= _HAND_BIT_NEED_RESET
                    hrot = ht.get_adjusted_rot() if (hr_ok and hasattr(ht, "get_adjusted_rot")) else (ht.rot if hr_ok else _ID_Q4)
                    return bits, np.asarray(ht.pos[:3], dtype=np.float64), np.asarray(hrot[:4], dtype=np.float64)
                return 0, np.zeros(3, dtype=np.float64), _ID_Q4

            hm_l, hpl, hrl = _pack_hand(lh, "is_tracking_left_arm_from_controller")
            hm_r, hpr, hrr = _pack_hand(rh, "is_tracking_right_arm_from_controller")
            o = skeleton.offsets
            self._exp_h = self.computeExpectedStandingBodyHeightM(o[1], o[2], o[3], o[5], o[6], o[9], o[10])
            self._cached_hand_off_y = float(o[int(SkeletonConfigOffsets.HAND_Y)])
            self._cached_hand_off_z = float(o[int(SkeletonConfigOffsets.HAND_Z)])
            self._ingest(el, mask, fmask, q11, a11, hp, hq, hm_l, hpl, hrl, hm_r, hpr, hrr, False)

    tick_from_skeleton = tickFromSkeleton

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
        with self._lock:
            if self._state == State.IDLE:
                return
            ts, cm = float(tSec), int(connectedMask)
            self._last_elapsed = max(0.0, ts)
            for k in range(self.MAX_SLOTS):
                if (cm & (1 << k)) != 0:
                    self._conn[k] = True
                    self._arms[k] = armsMode
            if self._state == State.SETTLING:
                if ts < self.SETTLING_SEC:
                    return
                self._state = State.STANDING
            q11 = np.zeros((self.MAX_SLOTS, 4), dtype=np.float64)
            q11[:, 0] = 1.0
            a11 = np.zeros((self.MAX_SLOTS, 3), dtype=np.float64)
            q_in = np.asarray(qRaw9x4, dtype=np.float64).ravel()
            k_q = min(self.MAX_SLOTS, q_in.size // 4)
            if k_q > 0:
                q11[:k_q] = q_in[: k_q * 4].reshape((k_q, 4))
            a_in = np.asarray(aRaw9x3, dtype=np.float64).ravel()
            k_a = min(self.MAX_SLOTS, a_in.size // 3)
            if k_a > 0:
                a11[:k_a] = a_in[: k_a * 3].reshape((k_a, 3))
            hl = handPos6 is not None and len(handPos6) >= 6 and (handMask & 1) != 0
            hr = handPos6 is not None and len(handPos6) >= 6 and (handMask & 2) != 0
            hm_l = _HAND_BIT_POS if hl else 0
            hm_r = _HAND_BIT_POS if hr else 0
            hpl = np.asarray(handPos6[:3], dtype=np.float64) if hl else np.zeros(3, dtype=np.float64)
            hpr = np.asarray(handPos6[3:6], dtype=np.float64) if hr else np.zeros(3, dtype=np.float64)
            self._ingest(
                ts,
                cm,
                cm,
                q11,
                a11,
                np.asarray(hmdPos3, dtype=np.float64).ravel()[:3],
                np.asarray(hmdRot4, dtype=np.float64).ravel()[:4],
                hm_l,
                hpl,
                _ID_Q4,
                hm_r,
                hpr,
                _ID_Q4,
                True,
            )

    ingest_direct_sample = ingestDirectSample

    def _ingest(
        self,
        ts: float,
        cm: int,
        fm: int,
        q11: np.ndarray,
        a11: np.ndarray,
        hp: np.ndarray,
        hr: np.ndarray,
        hm_l: int,
        hpl: np.ndarray,
        hrl: np.ndarray,
        hm_r: int,
        hpr: np.ndarray,
        hrr: np.ndarray,
        is_dir: bool,
    ) -> None:
        if self._state == State.CAPTURING:
            self._append_cap(ts, cm, fm, q11, a11, hp, hr, hm_l, hpl, hrl, hm_r, hpr, hrr, is_dir)
            return
        if self._state != State.STANDING or cm == 0:
            return
        sb = self._ensure_st()
        cap = self.STAND_BUF_CAP
        if self._st_cnt == cap:
            self._st_head = (self._st_head + 1) % cap
            self._st_cnt -= 1
        sl = (self._st_head + self._st_cnt) % cap
        self._st_cnt += 1
        sb["t"][sl] = ts
        sb["cm"][sl] = cm
        sb["fm"][sl] = fm
        sb["q"][sl] = q11
        sb["a"][sl] = a11
        sb["hp"][sl] = hp
        sb["hr"][sl] = hr
        sb["hm"][sl] = (hm_l & 0x07) | ((hm_r & 0x07) << 4)
        sb["hl"][sl, 0] = hpl
        sb["hl"][sl, 1] = hpr
        sb["hrl"][sl, 0] = hrl
        sb["hrl"][sl, 1] = hrr
        sb["hy"][sl] = hmd_yaw_rad(hr[0], hr[1], hr[2], hr[3])

        w_sl, dt_w, imu_om, hmd_om, hmd_vy = _stand_win_rates_njit(
            ts, cm, q11, hp, hr, sb["t"], sb["cm"], sb["q"], sb["hp"], sb["hr"], self._st_head, self._st_cnt, cap, self.STAND_WIN_SEC
        )
        sb["om"][sl] = max(imu_om, hmd_om)
        sb["vy"][sl] = hmd_vy
        span = ts - sb["t"][self._st_head]

        if (
            w_sl >= 0
            and dt_w >= self.STAND_WIN_MIN_SEC
            and imu_om < self.STAND_STILL_DEG_S
            and hmd_om < self.STAND_HMD_STILL_DEG_S
            and hmd_vy < self.STAND_HMD_VERT_SPEED_MPS
        ):
            if self._still_t < 0.0 or abs(hp[1] - self._still_y) >= self.STAND_HMD_HOLD_DRIFT_M:
                self._still_t = ts
                self._still_y = float(hp[1])
            elif (ts - self._still_t) >= self.STAND_STILL_HOLD_SEC - 1e-6 and span >= self.STAND_BUF_MIN_SEC:
                rs = next(
                    (r for r in range(self._st_cnt) if sb["t"][(self._st_head + r) % cap] >= self._still_t - 1e-6),
                    self._st_cnt,
                )
                if self._st_cnt - rs >= 5:
                    self._lock_stand(rs, self._st_cnt)
                    return
        else:
            self._still_t = -1.0

        if span >= self.STAND_SOFT_FALLBACK_SEC and self._st_cnt >= 5:
            idx = (self._st_head + np.arange(self._st_cnt)) % cap
            hp_r, t_r, om_r, vy_r = sb["hp"][idx], sb["t"][idx], sb["om"][idx], sb["vy"][idx]
            vh = _finite_nz3(hp_r)
            has_ry = bool(np.any(vh))
            max_ry = float(np.max(hp_r[vh, 1])) if has_ry else -math.inf
            er = np.minimum(self._st_cnt, np.searchsorted(t_r, t_r + self.STAND_STILL_HOLD_SEC - 1e-6, side="left") + 1)
            sr = np.arange(self._st_cnt)
            wc = er - sr
            pom, pvy, pyv, pvc = (np.concatenate(([0.0], np.cumsum(x))) for x in (om_r, vy_r, np.where(vh, hp_r[:, 1], 0.0), vh.astype(np.float64)))
            mom = (pom[er] - pom[sr]) / np.maximum(1, wc)
            mvy = (pvy[er] - pvy[sr]) / np.maximum(1, wc)
            vc = pvc[er] - pvc[sr]
            ok = (
                (wc >= 5)
                & ((t_r[er - 1] - t_r) >= 0.95)
                & (mvy < self.STAND_HMD_VERT_SPEED_MPS)
                & ((~has_ry) | ((vc > 0) & ((pyv[er] - pyv[sr]) / np.maximum(1.0, vc) >= max_ry - 0.15 * self._exp_h)))
            )
            if np.any(ok):
                bs = int(np.argmin(np.where(ok, mom, np.inf)))
                if mom[bs] < self.STAND_SOFT_MAX_OMEGA_DEG_S:
                    self._lock_stand(bs, int(er[bs]))
                    return

        while self._st_cnt > 1 and (ts - sb["t"][self._st_head]) > self.STAND_BUF_MAX_SEC + 0.05:
            self._st_head = (self._st_head + 1) % cap
            self._st_cnt -= 1

    def _append_cap(
        self,
        ts: float,
        cm: int,
        fm: int,
        q11: np.ndarray,
        a11: np.ndarray,
        hp: np.ndarray,
        hr: np.ndarray,
        hm_l: int,
        hpl: np.ndarray,
        hrl: np.ndarray,
        hm_r: int,
        hpr: np.ndarray,
        hrr: np.ndarray,
        is_dir: bool,
    ) -> None:
        if is_dir:
            seq = self._d_idx
            self._d_idx = seq + 1
            if self._d_stride > 1 and (seq & (self._d_stride - 1)) != 0:
                return
            if self._cap.count >= self.MAX_CAPTURE_FRAMES:
                self._cap.compact_half_in_place()
                self._d_stride = min(1024, self._d_stride << 1)
                if (seq & (self._d_stride - 1)) != 0:
                    return
        elif self._cap.count >= self.MAX_CAPTURE_FRAMES:
            self._cap.compact_half_in_place()
            self._helper.double_sample_interval()

        self._cap.append_frame(
            ts,
            hp,
            hr,
            q11,
            a11,
            conn_mask=cm,
            fresh_mask=fm,
            has_l=(hm_l & _HAND_BIT_POS) != 0,
            hand_pos_l=hpl,
            has_rot_l=(hm_l & _HAND_BIT_ROT) != 0,
            hand_rot_l=hrl,
            need_rst_l=(hm_l & _HAND_BIT_NEED_RESET) != 0,
            has_r=(hm_r & _HAND_BIT_POS) != 0,
            hand_pos_r=hpr,
            has_rot_r=(hm_r & _HAND_BIT_ROT) != 0,
            hand_rot_r=hrr,
            need_rst_r=(hm_r & _HAND_BIT_NEED_RESET) != 0,
        )
        self._sq_pk, wf_inc, self._l_hw, self._l_hc = _live_update_njit(
            ts, cm, q11, hp, hr, self._r_stand, self._sq_pk, self._l_pk, self._l_pl, self._l_cf, self._lat_cf, self._lat_pl,
            self._b_flt, self._b_int, self._l_pos_h, self._l_t_h, self._l_hw, self._l_hc, self._y_stand, self._exp_h,
        )
        self._w_fwd += wf_inc

    def _lock_stand(self, rel_s: int, rel_e: int) -> None:
        sb = self._st_buf
        cap = self.STAND_BUF_CAP
        assert sb is not None
        sl = (self._st_head + np.arange(rel_s, rel_e)) % cap
        hpa = sb["hp"][sl]
        hok = _finite_nz3(hpa)
        self._hy_stand = _circ_mean(sb["hy"][sl])
        self._y_stand = float(np.mean(hpa[hok, 1])) if np.any(hok) else self._exp_h
        for k in range(self.MAX_SLOTS):
            sel = (sb["cm"][sl] & (1 << k)) != 0
            if np.any(sel):
                self._r_stand[k], self._q_stand[k] = _so3_mean(_q_to_mat3_batch(np.ascontiguousarray(sb["q"][sl][sel, k, :])))
            else:
                self._r_stand[k] = np.eye(3, dtype=np.float64).ravel()
                self._q_stand[k] = Quaternion.IDENTITY
        self._stand_locked = True
        self._state = State.CAPTURING
        self._cap.ensure_allocated()
        for r in range(rel_e, self._st_cnt):
            if self._cap.count >= self.MAX_CAPTURE_FRAMES:
                break
            s = (self._st_head + r) % cap
            hm = int(sb["hm"][s])
            hm_l = hm & 0x07
            hm_r = (hm >> 4) & 0x07
            self._append_cap(
                float(sb["t"][s]),
                int(sb["cm"][s]),
                int(sb["fm"][s]),
                sb["q"][s],
                sb["a"][s],
                sb["hp"][s],
                sb["hr"][s],
                hm_l,
                sb["hl"][s, 0],
                sb["hrl"][s, 0],
                hm_r,
                sb["hl"][s, 1],
                sb["hrl"][s, 1],
                False,
            )
        self._d_stride = 1
        self._d_idx = int(self._cap.count)
        self._release_stand_bufs()

    def _detach_capture_input(
        self,
        arms_copy: np.ndarray,
        imu_copy: np.ndarray,
        acc_copy: np.ndarray,
        prior_o24_copy: Optional[np.ndarray] = None,
        prior_quar_copy: Optional[np.ndarray] = None,
    ) -> Optional[CaptureInput]:
        b = self._cap
        n = int(b.count)
        k_slots = int(b.k_slots)
        t_a = b.t_sec
        cm = b.conn_mask
        fm = b.fresh_mask
        qr = b.q_raw
        ar = b.a_raw
        hp = b.hmd_pos
        hr = b.hmd_rot
        hhl, hhrl, hpl, hrl, hnl = b.has_hand_l, b.has_hand_rot_l, b.hand_pos_l, b.hand_rot_l, b.hand_need_reset_l
        hhr, hhrr, hpr, hrr, hnr = b.has_hand_r, b.has_hand_rot_r, b.hand_pos_r, b.hand_rot_r, b.hand_need_reset_r
        self._clear_bufs()
        if n < 3 or t_a is None or cm is None or qr is None or ar is None or hp is None or hr is None:
            return None
        return CaptureInput(
            n_frames=n,
            k_slots=k_slots,
            t_sec=t_a[:n],
            hmd_pos=hp[:n],
            hmd_rot=hr[:n],
            conn_mask=cm[:n],
            fresh_mask=cm[:n] if fm is None else fm[:n],
            conn_per_slot=None,
            fresh_per_slot=None,
            q_raw=qr[:n],
            a_raw=ar[:n],
            has_hand_l=None if hhl is None else hhl[:n],
            hand_pos_l=None if hpl is None else hpl[:n],
            has_hand_rot_l=None if hhrl is None else hhrl[:n],
            hand_rot_l=None if hrl is None else hrl[:n],
            hand_need_reset_l=None if hnl is None else hnl[:n],
            has_hand_r=None if hhr is None else hhr[:n],
            hand_pos_r=None if hpr is None else hpr[:n],
            has_hand_rot_r=None if hhrr is None else hhrr[:n],
            hand_rot_r=None if hrr is None else hrr[:n],
            hand_need_reset_r=None if hnr is None else hnr[:n],
            arms_reset_modes=arms_copy,
            slot_mapping=None,
            is_imu=imu_copy,
            has_acceleration=acc_copy,
            quat_order="wxyz",
            prior_polarity_o24_idx=prior_o24_copy,
            prior_polarity_quarantined=prior_quar_copy,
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
        priorStatus: Any = None,
        priorValidMask: int = 0,
        priorRRightOld: Optional[np.ndarray] = None,
        priorHasMnt: Optional[np.ndarray] = None,
        currentTrackers: Optional[Sequence[Optional[Tracker]]] = None,
    ) -> SolveOutcome:
        with self._lock:
            if self._state == State.IDLE:
                if self._last_out is not None:
                    return self._last_out
                return self._invalid_outcome(
                    np.zeros(self.NUM_TRACKERS, dtype=np.bool_),
                    self._last_res.summary if self._last_res is not None else "Auto-Mount is not active",
                )
            was_locked = self._stand_locked
            q_stand_copy = list(self._q_stand)
            hy_stand = self._hy_stand
            y_stand = self._y_stand
            conn_copy = self._conn.copy()
            arms_copy = np.array([int(m) for m in self._arms], dtype=np.int32)
            imu_copy = self._slot_is_imu.copy()
            acc_copy = self._slot_has_acc.copy()
            mountable_copy = imu_copy & self._slot_allow_mount
            hand_off_y = self._cached_hand_off_y
            hand_off_z = self._cached_hand_off_z
            pol_snap = self._pol_snap
            revalidate_polarity_snapshot_in_place(pol_snap, currentTrackers)
            has_snap = any(t is not None for t in pol_snap.trackers)
            prior_o24_copy = pol_snap.prior_o24_ik_math.copy() if has_snap else None
            prior_quar_copy = pol_snap.prior_confirmed_quar.copy() if has_snap else None
            snap_out = pol_snap if has_snap else None
            self._pol_snap = make_empty_polarity_snapshot(self.MAX_SLOTS)

            cap_in = self._detach_capture_input(arms_copy, imu_copy, acc_copy, prior_o24_copy, prior_quar_copy)
            self._state = State.IDLE
            self._stand_locked = False
            self._last_elapsed = 0.0
            self._helper.reset_timing()

            try:
                total_conn = int(np.count_nonzero(conn_copy & mountable_copy))
                if (not was_locked) or cap_in is None or total_conn == 0:
                    out = self._invalid_outcome(
                        conn_copy,
                        "Stand pose not locked" if not was_locked else "Not enough squat frames captured",
                        stand_locked=was_locked,
                        q_stand=q_stand_copy,
                        hy_stand=hy_stand,
                        slot_mountable_flags=mountable_copy,
                    )
                    self._last_res = out.result
                    self._last_out = out
                    return out

                init_bones = self._build_initial_bones13(
                    headShift,
                    neckLength,
                    shouldersWidth,
                    shouldersDistance,
                    upperArmLength,
                    lowerArmLength,
                    upperChestLen,
                    chestLen,
                    waistLen,
                    hipLen,
                    upperLegLen,
                    lowerLegLen,
                    hipsWidth,
                )
                q_stand_arr = np.array(
                    [[float(q.w), float(q.x), float(q.y), float(q.z)] for q in q_stand_copy],
                    dtype=np.float64,
                )
                # Exact match to ContinuousMountingCalibrator.kt:2140:
                # Live StandLock strips the stand window before CAPTURING, so has_explicit_stand_window=False
                # signals is_live_stand_lock=True (t0_sec = proc.t_sec[0]).
                stand_anchor = StandAnchorInput(
                    has_explicit_stand_window=False,
                    q_raw_stand=q_stand_arr,
                    hmd_yaw_stand_rad=float(hy_stand),
                    y_stand_m=float(y_stand),
                )
                u_arr = None if uNomPriors is None else np.asarray(uNomPriors, dtype=np.float64)
                eff_status = priorStatus if priorStatus is not None else self._detect_status_from_bones13(init_bones)
                cfg = SolveConfig(
                    fixed_bone_lengths=True,
                    initial_bone_lengths_m=init_bones,
                    prior_status=eff_status,
                    stand_anchor=stand_anchor,
                    u_nom_priors=u_arr,
                    using_learned_u=bool(usingLearnedU),
                    enable_o24_polarity_check=True,
                    enable_role_verification=True,
                    blind_unassigned_mode=False,
                    enable_drift_splines=True,
                    compute_strap_warm_start=True,
                    hand_offset_y=float(hand_off_y),
                    hand_offset_z=float(hand_off_z),
                )
                cap_dur = float(cap_in.t_sec[-1] - cap_in.t_sec[0]) if cap_in.n_frames >= 2 else 0.0
                eff_prior_mask = (
                    int(priorValidMask)
                    if priorValidMask != 0
                    else (self._compute_prior_valid_mask(u_arr) if (bool(usingLearnedU) and u_arr is not None) else 0)
                )
                res, has_splice, fit_report, torso_trav = self._solve_unified_with_splice_flag(
                    cap_in,
                    cfg,
                    prior_u_in_bnew=u_arr if eff_prior_mask != 0 else None,
                    prior_valid_mask=eff_prior_mask,
                    prior_r_right_old=priorRRightOld,
                    prior_has_mnt=priorHasMnt,
                )
                cap_in = None
                out = self._build_outcome_from_unified(
                    res=res,
                    conn_hint=conn_copy,
                    stand_locked_override=was_locked,
                    slot_mountable_flags=mountable_copy,
                    capture_duration_sec=cap_dur,
                    has_splice_breaks=has_splice,
                    strap_fit_report=fit_report,
                    torso_yaw_travel_deg=torso_trav,
                    polarity_binding_snapshot=snap_out,
                )
                self._last_res = out.result
                self._last_out = out
                return out
            finally:
                self._clear_bufs()
                self._state = State.IDLE
                self._stand_locked = False
                self._last_elapsed = 0.0
                self._slot_is_imu.fill(True)
                self._slot_has_acc.fill(True)
                self._slot_allow_mount.fill(True)
                self._helper.reset_timing()
                self._reset_live()

    @staticmethod
    def extractOtpePriorContext(
        est: Any,
    ) -> Tuple[Optional[List[np.ndarray]], bool, int, Optional[np.ndarray], Optional[np.ndarray]]:
        """Extract OTPE learned strap priors, valid mask, and prior R_right snapshots."""
        if est is None:
            return None, False, 0, None, None
        ga = lambda a, b, d=None: (getattr(est, a, None) or getattr(est, b, d))
        ig = ga("is_edge_green", "isEdgeGreen", lambda _: False)
        ws = bool(ga("warm_started", "warmStarted", False))
        iw = ga("is_edge_warm_trusted", "isEdgeWarmTrusted", lambda _: ws)
        cu = ga("copy_edge_u", "copyEdgeU")
        cp = ga("copy_edge_prior", "copyEdgePrior")
        u_nom: Optional[List[np.ndarray]] = None
        lc = 0
        prior_valid_mask = 0
        prior_r_right_old: Optional[np.ndarray] = None
        prior_has_mnt: Optional[np.ndarray] = None
        if cu is not None and cp is not None:
            u_nom = []
            for e in range(TOTAL_EDGE_SLOTS):
                dst = np.zeros(6, dtype=np.float64)
                use_l = bool(ig(e)) or bool(iw(e))
                (cu if use_l else cp)(e, dst)
                if use_l:
                    lc += 1
                    prior_valid_mask |= 1 << e
                u_nom.append(dst)
            st_est = getattr(est, "state", None)
            if st_est is not None and hasattr(st_est, "last_mnt_q4") and hasattr(st_est, "has_mnt"):
                prior_r_right_old = np.asarray(st_est.last_mnt_q4, dtype=np.float64).copy()
                prior_has_mnt = np.asarray(st_est.has_mnt, dtype=np.bool_).copy()
        return u_nom, (lc > 0), prior_valid_mask, prior_r_right_old, prior_has_mnt

    extract_otpe_prior_context = extractOtpePriorContext

    @classmethod
    def mergeOtpeWarmStartFromOutcome(
        cls,
        est: Any,
        skeleton: HumanSkeleton,
        out: SolveOutcome,
        warm_start: Optional[Dict[str, np.ndarray]],
        roles_swapped: bool,
        preserve_cold_warm_start: bool = False,
    ) -> None:
        if est is None or (warm_start is None and out.solvedStrapGamma is None):
            return
        ga = lambda s, c: getattr(est, s, getattr(est, c, None))
        if (fn_nom := ga("set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton")) is not None:
            fn_nom(skeleton)
        keep_mask = cls.buildAllowKeepMask(
            out.rawSlotForCanonical,
            rolesSwappedToCanonical=roles_swapped,
            accelPolarityQuarantinedMask=out.accelPolarityQuarantinedMask,
        )
        fn_merge = ga("merge_warm_start_per_edge_guarded", "mergeWarmStartPerEdgeGuarded")
        fn_load = ga("load_warm_start_per_edge_guarded", "loadWarmStartDoubleArrays")
        ig = ga("is_edge_green", "isEdgeGreen")
        ws_est = bool(getattr(est, "warm_started", getattr(est, "warmStarted", False)))
        iw = ga("is_edge_warm_trusted", "isEdgeWarmTrusted")
        eff_warm: Optional[Dict[str, np.ndarray]] = dict(warm_start) if warm_start is not None else None
        eff_gam: Optional[np.ndarray] = (
            np.array(out.solvedStrapGamma, dtype=np.float64, copy=True)
            if out.solvedStrapGamma is not None
            else None
        )
        eff_vmask = 0
        eff_smask = 0
        fit_rep = out.strapFitReport
        q_mask = int(out.accelPolarityQuarantinedMask)
        raw_map = out.rawSlotForCanonical
        for ed in ALL_EDGES:
            e = ed.index
            ps = int(EDGE_PARENT[e])
            cs = int(EDGE_CHILD[e])
            mnt_ok = bool(
                ps < out.confident.size
                and cs < out.confident.size
                and bool(out.confident[ps])
                and bool(out.confident[cs])
            )
            if not mnt_ok:
                if eff_warm is not None:
                    eff_warm.pop(ed.name, None)
                if eff_gam is not None and e < eff_gam.size:
                    eff_gam[e] = 0.0
                continue
            if fit_rep is None:
                continue
            if (q_mask & ((1 << ps) | (1 << cs))) != 0:
                continue
            unmoved = bool(
                ps < raw_map.size and cs < raw_map.size
                and int(raw_map[ps]) == ps and int(raw_map[cs]) == cs
            )
            st_e = int(fit_rep.status_code[e])
            can_keep = bool(keep_mask[e]) if e < len(keep_mask) else True
            if st_e == int(StrapFitCode.CONVERGED_SOLVE):
                if (roles_swapped or unmoved) and ed.name in fit_rep.u_resolved:
                    if eff_warm is None:
                        eff_warm = {}
                    eff_warm[ed.name] = fit_rep.u_resolved[ed.name]
                    eff_vmask |= 1 << e
            elif st_e == int(StrapFitCode.VERIFIED_PRIOR):
                if can_keep and unmoved and ed.name in fit_rep.u_resolved:
                    if eff_warm is None:
                        eff_warm = {}
                    eff_warm[ed.name] = fit_rep.u_resolved[ed.name]
                    eff_vmask |= 1 << e
            elif st_e == int(StrapFitCode.PRIOR_MISMATCH_SHIFTED):
                if can_keep and unmoved:
                    eff_smask |= 1 << e
                    if eff_warm is not None:
                        eff_warm.pop(ed.name, None)
            elif st_e == int(StrapFitCode.REUSED_UNVERIFIED):
                if eff_gam is not None and e < eff_gam.size:
                    eff_gam[e] = 0.0
                if can_keep and unmoved:
                    if ed.name in fit_rep.u_resolved:
                        if eff_warm is None:
                            eff_warm = {}
                        eff_warm[ed.name] = fit_rep.u_resolved[ed.name]
                    elif eff_warm is not None:
                        eff_warm.pop(ed.name, None)
                elif eff_warm is not None:
                    eff_warm.pop(ed.name, None)
            elif st_e == int(StrapFitCode.COLD_UNOBSERVED):
                est_was_trusted = bool(
                    (ig(e) if ig is not None else False)
                    or (iw(e) if iw is not None else ws_est)
                )
                if (not preserve_cold_warm_start) or (est_was_trusted and can_keep):
                    if eff_warm is not None:
                        eff_warm.pop(ed.name, None)
                    if eff_gam is not None and e < eff_gam.size:
                        eff_gam[e] = 0.0

        if fn_merge is not None and eff_gam is not None:
            try:
                fn_merge(
                    eff_warm,
                    strap_gamma=eff_gam,
                    skeleton=skeleton,
                    allow_keep_mask=keep_mask,
                    verified_mask=eff_vmask,
                    shifted_mask=eff_smask,
                )
            except TypeError:
                fn_merge(
                    eff_warm,
                    strap_gamma=eff_gam,
                    skeleton=skeleton,
                    allow_keep_mask=keep_mask,
                )
        elif eff_warm is not None and fn_load is not None:
            try:
                fn_load(
                    eff_warm,
                    strap_gamma=eff_gam,
                    skeleton=skeleton,
                    allow_keep_mask=keep_mask,
                    verified_mask=eff_vmask,
                    shifted_mask=eff_smask,
                )
            except TypeError:
                fn_load(eff_warm)
                if (fn_cap := ga("capture_current_mount_rot_fix", "captureCurrentMountRotFix")) is not None:
                    fn_cap(skeleton)

    merge_otpe_warm_start_from_outcome = mergeOtpeWarmStartFromOutcome

    def _merge_otpe_warm_start(
        self,
        est: Any,
        skeleton: HumanSkeleton,
        out: SolveOutcome,
        warm_start: Optional[Dict[str, np.ndarray]],
        roles_swapped: bool,
    ) -> None:
        self.mergeOtpeWarmStartFromOutcome(est, skeleton, out, warm_start, roles_swapped)

    def stopAndApply(
        self,
        skeleton: HumanSkeleton,
        trackerPositionEstimator: Any = None,
        applySwaps: bool = False,
    ) -> SolveOutcome:
        with self._lock:
            if self._state == State.IDLE:
                if self._last_out is not None:
                    return self._last_out
                return self._invalid_outcome(
                    np.zeros(self.NUM_TRACKERS, dtype=np.bool_),
                    self._last_res.summary if self._last_res is not None else "Auto-Mount is not active",
                )

            o = skeleton.offsets
            O = SkeletonConfigOffsets
            self._cached_hand_off_y = float(o[int(O.HAND_Y)])
            self._cached_hand_off_z = float(o[int(O.HAND_Z)])
            self._exp_h = self.computeExpectedStandingBodyHeightM(
                float(o[int(O.NECK)]),
                float(o[int(O.UPPER_CHEST)]),
                float(o[int(O.CHEST)]),
                float(o[int(O.WAIST)]),
                float(o[int(O.HIP)]),
                float(o[int(O.UPPER_LEG)]),
                float(o[int(O.LOWER_LEG)]),
            )
            est = trackerPositionEstimator
            u_nom, using_learned_u, prior_valid_mask, prior_r_right_old, prior_has_mnt = (
                self.extractOtpePriorContext(est)
            )

            bones13_cur = self._build_initial_bones13(
                headShift=float(o[int(O.HEAD)]),
                neckLength=float(o[int(O.NECK)]),
                shouldersWidth=float(o[int(O.SHOULDERS_WIDTH)]),
                shouldersDistance=float(o[int(O.SHOULDERS_DISTANCE)]),
                upperArmLength=float(o[int(O.UPPER_ARM)]),
                lowerArmLength=float(o[int(O.LOWER_ARM)]),
                upperChestLen=float(o[int(O.UPPER_CHEST)]),
                chestLen=float(o[int(O.CHEST)]),
                waistLen=float(o[int(O.WAIST)]),
                hipLen=float(o[int(O.HIP)]),
                upperLegLen=float(o[int(O.UPPER_LEG)]),
                lowerLegLen=float(o[int(O.LOWER_LEG)]),
                hipsWidth=float(o[int(O.HIPS_WIDTH)]),
            )
            prior_st = self._detect_status_from_bones13(bones13_cur)
            cur_t11: List[Optional[Tracker]] = [None] * self.MAX_SLOTS
            self.fillSkeletonTrackers11(skeleton, cur_t11)
            out = self.stopAndSolve(
                uNomPriors=u_nom,
                usingLearnedU=using_learned_u,
                headShift=float(o[int(O.HEAD)]),
                neckLength=float(o[int(O.NECK)]),
                shouldersWidth=float(o[int(O.SHOULDERS_WIDTH)]),
                shouldersDistance=float(o[int(O.SHOULDERS_DISTANCE)]),
                upperArmLength=float(o[int(O.UPPER_ARM)]),
                lowerArmLength=float(o[int(O.LOWER_ARM)]),
                upperChestLen=float(o[int(O.UPPER_CHEST)]),
                chestLen=float(o[int(O.CHEST)]),
                waistLen=float(o[int(O.WAIST)]),
                hipLen=float(o[int(O.HIP)]),
                upperLegLen=float(o[int(O.UPPER_LEG)]),
                lowerLegLen=float(o[int(O.LOWER_LEG)]),
                hipsWidth=float(o[int(O.HIPS_WIDTH)]),
                priorStatus=prior_st,
                priorValidMask=prior_valid_mask,
                priorRRightOld=prior_r_right_old,
                priorHasMnt=prior_has_mnt,
                currentTrackers=cur_t11,
            )
            if not out.valid:
                return out

            self._last_canon_out = out
            did_swap = False
            if applySwaps and out.swapCandidates:
                did_swap = self.applyCanonicalRolePermutationToSkeleton(skeleton, out.rawSlotForCanonical)
            self._last_apply_did_swap = did_swap
            self.applyOutcomeToSkeleton(out, skeleton, "ContinuousAutoMount", rolesSwappedToCanonical=did_swap)
            warm_start = (
                out.solvedStrapWarmStart
                if did_swap
                else self.filterStrapWarmStartForUnswapped(out.solvedStrapWarmStart, out.rawSlotForCanonical)
            )
            self._merge_otpe_warm_start(est, skeleton, out, warm_start, did_swap)
            if did_swap:
                cleared_res = replace(
                    out.result,
                    swapDetected=False,
                    swapCount=0,
                    defaultApplySwaps=False,
                    swapCandidates=[],
                )
                out = replace(
                    out,
                    result=cleared_res,
                    swapCandidates=[],
                    defaultApplySwaps=False,
                    solvedStrapWarmStart=warm_start,
                )
                self._last_res = cleared_res
                self._last_out = out
                self._last_canon_out = None
            elif warm_start is not out.solvedStrapWarmStart:
                out = replace(out, solvedStrapWarmStart=warm_start)
                self._last_out = out
            return out

    def applyLastOutcomeSwaps(
        self,
        skeleton: HumanSkeleton,
        trackerPositionEstimator: Any = None,
        applySwaps: bool = True,
    ) -> Optional[SolveOutcome]:
        with self._lock:
            canon = getattr(self, "_last_canon_out", None) or self._last_out
            if canon is None or (not canon.valid):
                return canon
            if not applySwaps:
                cleared_res = replace(
                    canon.result,
                    swapDetected=False,
                    swapCount=0,
                    defaultApplySwaps=False,
                    swapCandidates=[],
                )
                updated = replace(
                    self._last_out if self._last_out is not None else canon,
                    result=cleared_res,
                    swapCandidates=[],
                    defaultApplySwaps=False,
                )
                self._last_res = cleared_res
                self._last_out = updated
                self._last_canon_out = None
                return updated
            if not canon.swapCandidates:
                return None
            did_swap = self.applyCanonicalRolePermutationToSkeleton(
                skeleton,
                canon.rawSlotForCanonical,
            )
            if not did_swap:
                self._last_apply_did_swap = False
                return None
            self._last_apply_did_swap = True
            self.applyOutcomeToSkeleton(canon, skeleton, "ContinuousAutoMount", rolesSwappedToCanonical=True)
            warm_start = canon.solvedStrapWarmStart
            self._merge_otpe_warm_start(trackerPositionEstimator, skeleton, canon, warm_start, True)
            cleared_res = replace(
                canon.result,
                swapDetected=False,
                swapCount=0,
                defaultApplySwaps=False,
                swapCandidates=[],
            )
            updated = replace(
                canon,
                result=cleared_res,
                swapCandidates=[],
                defaultApplySwaps=False,
                solvedStrapWarmStart=warm_start,
            )
            self._last_res = cleared_res
            self._last_out = updated
            self._last_canon_out = None
            return updated

    stop_and_solve = stopAndSolve
    stop_and_apply = stopAndApply
    apply_last_outcome_swaps = applyLastOutcomeSwaps

    def snapshot(self) -> MountingSnapshot:
        with self._lock:
            per = [
                TrackerMountStatus(
                    self.BODY_PARTS[k],
                    round(float(self._l_pk[k]) * 10.0) / 10.0,
                    round(float(self._l_pl[k]) * 10.0) / 10.0,
                    bool(self._l_cf[k]),
                )
                for k in range(self.NUM_TRACKERS)
                if self._conn[k] and self._slot_is_imu[k] and self._slot_allow_mount[k]
            ]
            return MountingSnapshot(
                self._state.name,
                round(self._last_elapsed * 100.0) / 100.0,
                self._stand_locked,
                round(self._sq_pk * 10.0) / 10.0,
                self._w_fwd,
                sum(1 for p in per if p.confident),
                len(per),
                per,
                self._last_res,
            )


__all__ = [
    "ContinuousMountingCalibrator",
    "FootMountOutcome",
    "MountingResult",
    "MountingSnapshot",
    "SolveOutcome",
    "State",
    "TrackerMountStatus",
]
