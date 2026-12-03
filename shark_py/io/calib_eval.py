"""1-to-1 Python mirror of the ``--calib-eval`` harness in ``EtalonReplayRunner.java`` (L4477-5809).

Evaluates the full SHARK calibration suite against the exact schema of
``etalon/baseline_shark_v1_calib.json`` (plus a ``timing_s`` breakdown):

1. 19 real capture slices (12 positive calibration/motion slices + 7 negative
   rejection guards), including the 4-session clean repeatability CV group.
2. 15 deterministic synthetic stature x floor-offset cases applied to the real
   ``HumanSkeleton`` (5 statures x 3 floor shifts).
3. Controller vs optical wrist ``arm_ctrl_vs_optical`` jump + 50 deg shallow
   elbow rejection check.
4. Real ``ContinuousMountingCalibrator`` evaluation on
   ``rec_2026-11-28_120851.slimebin`` (CHEST yaw residual at t=55.3 s +
   ground-truth ``R_mount`` MAE/max).
5. Real ``FirstTimeSetupCalibrator`` evaluation on
   ``rec_2026-11-29_044516.slimebin`` (solve, apply, OTPE ``nGreenEdges``, and
   post-apply foot closure).
6. Optional isolated subprocess RSS / heap retention check (``--rss-check``),
   mirroring Java's ``--heap-ballast-check`` (45 MB live ballast + 90 s @ 162 Hz
   unassigned ``FirstTimeSetupCalibrator``).

Parallel execution uses ``ProcessPoolExecutor`` with ``spawn`` context,
``max_tasks_per_child=1`` (when supported by Python >= 3.11), single-thread
BLAS/OpenMP pinning inside ``_worker_init`` BEFORE NumPy/SciPy heavy imports,
hardware-aware headroom defaults, deterministic index-ordered result assembly,
and strict ``try / finally`` + ``gc.collect()`` hygiene.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import gc
import inspect
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Callable, Mapping, Optional, Sequence

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    psutil = None


def _pin_single_thread_blas() -> None:
    """Pin BLAS/OpenMP thread pools to 1 BEFORE importing NumPy/SciPy heavy routines."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


# Pin before NumPy/SciPy load so spawned worker processes never oversubscribe BLAS threads.
_pin_single_thread_blas()

import numpy as np

from shark_py.io.slimebin_feeder import (
    HR_FLAG_HMD_CONN,
    HR_FLAG_IMU_CONN_BASE,
    HR_FLAG_L_HAND_CONN,
    HR_FLAG_R_HAND_CONN,
    IMU_NAMES,
    N_IMU,
    SlimebinRecording,
    load_slimebin,
)
from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId
from shark_py.shark.calib_first_time_setup import FirstTimeSetupCalibrator
from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer
from shark_py.shark.ik_math import IkMath, RAD_TO_DEG
from shark_py.shark.otpe import OnlineTrackerPositionEstimator
from shark_py.slimevr.human_skeleton import (
    HumanPoseManager,
    HumanSkeleton,
    SkeletonConfigOffsets,
)
from shark_py.slimevr.math_quat import Quaternion, Vector3
from shark_py.slimevr.tracker import (
    MagnetometerStatus,
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerStatus,
)

__all__ = [
    "CALIB_SLICE_SPECS",
    "CLEAN_REPEATABILITY_KEYS",
    "DEFAULT_HEIGHT_M",
    "SYNTH_BONE_ERR_KEYS",
    "SYNTH_FLOOR_SHIFTS_M",
    "SYNTH_STATURES_M",
    "CalibRig",
    "CalibSliceSpec",
    "create_calib_rig",
    "default_worker_count",
    "eval_continuous_mount_120851",
    "eval_first_time_setup_044516",
    "eval_mount_yaw_err_deg",
    "evaluate_post_apply_on_real_skeleton",
    "extract_ground_truth_r_mount",
    "main",
    "make_calib_tracker",
    "measure_slice_standing_hmd_cm",
    "raw_default_offsets",
    "run_calib_eval",
    "run_real_calib_slice",
    "run_rss_leak_check",
    "run_synth_stature_and_floor_case",
    "scale_offsets_map",
    "stream_calib_slice",
    "summarize_double_list",
    "verify_no_zombie_children",
]

# ---------------------------------------------------------------------------
# Constants matching EtalonReplayRunner.java (L4477-5657)
# ---------------------------------------------------------------------------

N_IMUS: int = N_IMU  # 9 body IMU slots
DEFAULT_HEIGHT_M: float = float(PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M)

_IMU_POSITIONS: tuple[TrackerPosition, ...] = (
    TrackerPosition.HIP,
    TrackerPosition.WAIST,
    TrackerPosition.CHEST,
    TrackerPosition.LEFT_UPPER_LEG,
    TrackerPosition.RIGHT_UPPER_LEG,
    TrackerPosition.LEFT_LOWER_LEG,
    TrackerPosition.RIGHT_LOWER_LEG,
    TrackerPosition.LEFT_UPPER_ARM,
    TrackerPosition.RIGHT_UPPER_ARM,
)

CLEAN_REPEATABILITY_KEYS: tuple[str, ...] = (
    "neck",
    "upper_chest",
    "chest",
    "waist",
    "upper_leg",
    "lower_leg",
    "hips_width",
    "upper_arm",
    "lower_arm",
    "eye_height",
    "foot_y",
)

SYNTH_BONE_ERR_KEYS: tuple[str, ...] = (
    "head",
    "neck",
    "torso",
    "upper_leg",
    "lower_leg",
    "hips_width",
    "upper_arm",
    "lower_arm",
    "eye_height",
)

SYNTH_STATURES_M: tuple[float, ...] = (1.50, 1.635, 1.76, 1.90, 2.00)
SYNTH_FLOOR_SHIFTS_M: tuple[float, ...] = (-0.15, 0.0, 0.15)


@dataclass(frozen=True)
class CalibSliceSpec:
    """Real capture slice specification mirroring ``EtalonReplayRunner.CalibSliceSpec``."""

    label: str
    file_name: str
    t_start_s: float
    t_end_s: float
    stride: int
    expect_ok: bool
    clean_repeatability_group: bool


# Exact 19 real slices from EtalonReplayRunner.java L5459-5480:
# 12 positive calibration/motion slices (first 4 = clean repeatability group)
# + 7 negative guard slices (must reject cleanly).
CALIB_SLICE_SPECS: tuple[CalibSliceSpec, ...] = (
    CalibSliceSpec("034031_calib", "rec_2026-11-26_034031.slimebin", 18.6, 183.2, 1, True, True),
    CalibSliceSpec("074153_calib", "rec_2026-11-26_074153.slimebin", 0.0, 211.2, 1, True, True),
    CalibSliceSpec("231106_calib", "rec_2026-11-26_231106.slimebin", 10.459, 71.1, 1, True, True),
    CalibSliceSpec("044516_calib", "rec_2026-11-29_044516.slimebin", 10.9, 87.8, 1, True, True),
    CalibSliceSpec("095834_ski", "rec_2026-11-23_095834.slimebin", 105.0, 210.0, -1, True, False),
    CalibSliceSpec("102938_ski", "rec_2026-11-23_102938.slimebin", 10.0, 115.0, -1, True, False),
    CalibSliceSpec("105837_ski", "rec_2026-11-23_105837.slimebin", 125.0, 210.0, -1, True, False),
    CalibSliceSpec("214714_bends", "rec_2026-11-23_214714.slimebin", 265.0, 345.0, -1, True, False),
    CalibSliceSpec("230708_ski", "rec_2026-11-23_230708.slimebin", 595.0, 740.0, -1, True, False),
    CalibSliceSpec("020547_squat", "rec_2026-11-25_020547.slimebin", 8.7, 67.8, -1, True, False),
    CalibSliceSpec("025130_mount1", "rec_2026-11-25_025130.slimebin", 190.0, 260.0, -1, True, False),
    CalibSliceSpec("043013_mount", "rec_2026-11-25_043013.slimebin", 140.6, 197.5, -1, True, False),
    # Negative guard slices (must reject cleanly)
    CalibSliceSpec("095645_walk", "rec_2026-11-23_095645.slimebin", 0.0, 61.7, -1, False, False),
    CalibSliceSpec("102938_bends_no_th", "rec_2026-11-23_102938.slimebin", 175.0, 205.0, -1, False, False),
    CalibSliceSpec("230708_rises", "rec_2026-11-23_230708.slimebin", 345.0, 420.0, -1, False, False),
    CalibSliceSpec("032604_walk", "rec_2026-11-24_032604.slimebin", 0.0, 240.0, -1, False, False),
    CalibSliceSpec("031027_standup_kn", "rec_2026-11-25_031027.slimebin", 120.0, 300.0, -1, False, False),
    CalibSliceSpec("043013_sit", "rec_2026-11-25_043013.slimebin", 0.0, 75.0, -1, False, False),
    CalibSliceSpec("072652_crouch_walk", "rec_2026-11-25_072652.slimebin", 1430.0, 1650.0, -1, False, False),
)


# ---------------------------------------------------------------------------
# Rounding, deterministic Java RNG, and quaternion/matrix helpers
# ---------------------------------------------------------------------------


def _round2(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    out = math.floor(v * 100.0 + 0.5) / 100.0
    return 0.0 if out == 0.0 else out


def _round3(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    out = math.floor(v * 1000.0 + 0.5) / 1000.0
    return 0.0 if out == 0.0 else out


class _JavaRandom:
    """Exact 48-bit LCG mirror of ``java.util.Random`` for deterministic synthetic noise."""

    __slots__ = ("_seed",)

    _MULT: int = 0x5DEECE66D
    _ADD: int = 0xB
    _MASK: int = (1 << 48) - 1

    def __init__(self, seed: int) -> None:
        self._seed: int = (int(seed) ^ self._MULT) & self._MASK

    def _next(self, bits: int) -> int:
        self._seed = (self._seed * self._MULT + self._ADD) & self._MASK
        return self._seed >> (48 - bits)

    def next_double(self) -> float:
        hi = self._next(26)
        lo = self._next(27)
        return ((hi << 27) + lo) / float(1 << 53)


def _norm_quat_xyzw(x: float, y: float, z: float, w: float) -> tuple[float, float, float, float]:
    """Exact mirror of ``EtalonReplayRunner.normQuatXyzwInto`` (L4109-4117)."""
    n2 = x * x + y * y + z * z + w * w
    if n2 <= 1e-12 or not math.isfinite(n2):
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / math.sqrt(n2)
    return (x * inv, y * inv, z * inv, w * inv)


def _norm_quat_batch_xyzw(q: np.ndarray) -> np.ndarray:
    """Vectorized mirror of ``normQuatXyzwInto`` on ``(..., 4)`` float array -> float64."""
    qf = np.asarray(q, dtype=np.float64)
    n2 = np.sum(qf * qf, axis=-1, keepdims=True)
    good = np.isfinite(n2) & (n2 > 1e-12)
    safe_n2 = np.where(good, n2, 1.0)
    inv = np.where(good, 1.0 / np.sqrt(safe_n2), 0.0)
    out = qf * inv
    bad_mask = ~good[..., 0]
    if np.any(bad_mask):
        out[bad_mask] = (0.0, 0.0, 0.0, 1.0)
    return out


def _euler_yzx_to_xyzw(
    yaw_deg: float, pitch_deg: float, roll_deg: float
) -> tuple[float, float, float, float]:
    """Exact mirror of ``EtalonReplayRunner.eulerYzxToXyzw`` (L4595-4614)."""
    hx = math.radians(pitch_deg) * 0.5
    hy = math.radians(yaw_deg) * 0.5
    hz = math.radians(roll_deg) * 0.5
    cx, sx = math.cos(hx), math.sin(hx)
    cy, sy = math.cos(hy), math.sin(hy)
    cz, sz = math.cos(hz), math.sin(hz)
    # Y * Z * X order matching EulerOrder.YZX
    w1, y1 = cy, sy
    w2 = w1 * cz
    x2 = -y1 * sz
    y2 = y1 * cz
    z2 = w1 * sz
    w3 = w2 * cx - x2 * sx
    x3 = w2 * sx + x2 * cx
    y3 = y2 * cx + z2 * sx
    z3 = z2 * cx - y2 * sx
    inv = 1.0 / max(1e-12, math.sqrt(w3 * w3 + x3 * x3 + y3 * y3 + z3 * z3))
    return (x3 * inv, y3 * inv, z3 * inv, w3 * inv)


def _quat_mul_xyzw(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Exact mirror of ``EtalonReplayRunner.quatMulXyzw`` (L4616-4624)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    ow = aw * bw - ax * bx - ay * by - az * bz
    return _norm_quat_xyzw(ox, oy, oz, ow)


def _quat_rotate_vec_xyzw(
    q: tuple[float, float, float, float],
    vx: float,
    vy: float,
    vz: float,
) -> tuple[float, float, float]:
    """Exact mirror of ``EtalonReplayRunner.quatRotateVecXyzw`` (L4630-4638)."""
    qx, qy, qz, qw = q
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def _rot_y_mat3(rad: float) -> np.ndarray:
    """Exact mirror of ``EtalonReplayRunner.rotYMat`` (L4131-4138) as (3, 3) float64."""
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=np.float64,
    )


def _quat_xyzw_to_mat3_batch(q_xyzw: np.ndarray) -> np.ndarray:
    """Vectorized mirror of ``quatToMat3Norm`` (L4119-4129): ``(N, 4) -> (N, 3, 3)``."""
    qn = _norm_quat_batch_xyzw(q_xyzw)
    x = qn[:, 0]
    y = qn[:, 1]
    z = qn[:, 2]
    w = qn[:, 3]
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    xw = x * w
    yw = y * w
    zw = z * w
    out = np.empty((qn.shape[0], 3, 3), dtype=np.float64)
    out[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[:, 0, 1] = 2.0 * (xy - zw)
    out[:, 0, 2] = 2.0 * (xz + yw)
    out[:, 1, 0] = 2.0 * (xy + zw)
    out[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[:, 1, 2] = 2.0 * (yz - xw)
    out[:, 2, 0] = 2.0 * (xz - yw)
    out[:, 2, 1] = 2.0 * (yz + xw)
    out[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


# ---------------------------------------------------------------------------
# CalibRig, tracker setup, and skeleton helpers
# ---------------------------------------------------------------------------


class _FallbackRecorderStub:
    """Lightweight recorder shim exposing ``fallbackTrackersOverride`` for blind/unassigned setup."""

    __slots__ = ("fallbackTrackersOverride",)

    def __init__(self, trackers: Sequence[Tracker]) -> None:
        self.fallbackTrackersOverride: list[Tracker] = list(trackers)

    def setFallbackTrackersOverride(self, trackers: Sequence[Tracker]) -> None:
        self.fallbackTrackersOverride = list(trackers)

    def capturePrePip(self) -> None:
        return None

    def capturePostPose(self) -> None:
        return None

    def onResetEvent(self, kind: str, source: Optional[str] = None) -> None:
        return None


class _CalibRigManager:
    """Headless manager facade mirroring the minimal ``IkHeadingManager`` surface used by calib eval."""

    __slots__ = ("_skel", "_otpe")

    def __init__(self, skel: HumanSkeleton, otpe: Any) -> None:
        self._skel = skel
        self._otpe = otpe

    def getTrackerPositionEstimator(self) -> Any:
        return self._otpe

    def onMountingReset(self, yawResetIncluded: bool = True) -> None:
        if self._otpe is not None:
            self._otpe.onMountingOrFullReset(self._skel)

    def shutdown(self) -> None:
        return None


@dataclass
class CalibRig:
    """Calibration evaluation rig mirroring ``EtalonReplayRunner.CalibRig`` (L4500-4521)."""

    head: Tracker
    l_hand: Optional[Tracker]
    r_hand: Optional[Tracker]
    imus: list[Tracker]
    hpm: HumanPoseManager
    skel: HumanSkeleton
    mgr: Any
    otpe: Any


def raw_default_offsets() -> dict[SkeletonConfigOffsets, float]:
    """Exact mirror of ``EtalonReplayRunner.rawDefaultOffsets`` (L4523-4539)."""
    return {
        SkeletonConfigOffsets.HEAD: 0.10,
        SkeletonConfigOffsets.NECK: 0.10,
        SkeletonConfigOffsets.UPPER_CHEST: 0.16,
        SkeletonConfigOffsets.CHEST: 0.16,
        SkeletonConfigOffsets.WAIST: 0.20,
        SkeletonConfigOffsets.HIP: 0.04,
        SkeletonConfigOffsets.UPPER_LEG: 0.42,
        SkeletonConfigOffsets.LOWER_LEG: 0.50,
        SkeletonConfigOffsets.UPPER_ARM: 0.26,
        SkeletonConfigOffsets.LOWER_ARM: 0.26,
        SkeletonConfigOffsets.HIPS_WIDTH: 0.26,
        SkeletonConfigOffsets.SHOULDERS_WIDTH: 0.35,
        SkeletonConfigOffsets.SHOULDERS_DISTANCE: 0.08,
    }


def scale_offsets_map(
    base: Mapping[SkeletonConfigOffsets, float],
    target_eye_m: float,
) -> dict[SkeletonConfigOffsets, float]:
    """Exact mirror of ``EtalonReplayRunner.scaleOffsetsMap`` (L5014-5030)."""
    unscaled = {
        SkeletonConfigOffsets.HEAD,
        SkeletonConfigOffsets.HIPS_WIDTH,
        SkeletonConfigOffsets.SHOULDERS_WIDTH,
        SkeletonConfigOffsets.SHOULDERS_DISTANCE,
    }
    scale = float(target_eye_m) / DEFAULT_HEIGHT_M
    out: dict[SkeletonConfigOffsets, float] = {}
    for k, v in base.items():
        if k in unscaled:
            out[k] = float(v)
        else:
            out[k] = float(v) * scale
    return out


def make_calib_tracker(
    tracker_id: int,
    name: str,
    pos: Optional[TrackerPosition],
    has_pos: bool,
    has_rot: bool,
    allow_reset: bool,
    is_hmd: bool,
) -> Tracker:
    """Exact mirror of ``EtalonReplayRunner.makeCalibTracker`` (L4541-4560)."""
    t = Tracker(
        device=None,
        id=tracker_id,
        name=name,
        displayName=name,
        trackerPosition=pos,
        trackerNum=None,
        hasPosition=has_pos,
        hasRotation=has_rot,
        hasAcceleration=(not is_hmd) and (not has_pos),
        userEditable=False,
        isInternal=False,
        isComputed=False,
        imuType=None,
        usesTimeout=False,
        allowFiltering=False,
        allowReset=allow_reset,
        allowMounting=allow_reset,
        allowVelocity=False,
        isHmd=is_hmd,
        needReset=False,
        trackRotDirection=False,
        magStatus=MagnetometerStatus.NOT_SUPPORTED,
        trackerDataType=TrackerDataType.ROTATION,
        usesSleep=False,
        status=TrackerStatus.OK,
    )
    t.setRotation(Quaternion.IDENTITY)
    return t


def create_calib_rig(
    init_offsets: Mapping[SkeletonConfigOffsets, float],
    include_hands: bool,
    hands_have_rot: bool,
    assigned_imus: bool,
    *,
    with_otpe: bool = False,
) -> CalibRig:
    """Exact mirror of ``EtalonReplayRunner.createCalibRig`` (L4562-4593)."""
    head = make_calib_tracker(0, "HEAD", TrackerPosition.HEAD, True, True, True, True)
    l_hand = (
        make_calib_tracker(
            10, "LEFT_HAND", TrackerPosition.LEFT_HAND, True, hands_have_rot, False, False
        )
        if include_hands
        else None
    )
    r_hand = (
        make_calib_tracker(
            11, "RIGHT_HAND", TrackerPosition.RIGHT_HAND, True, hands_have_rot, False, False
        )
        if include_hands
        else None
    )
    imus: list[Tracker] = []
    all_trackers: list[Tracker] = [head]
    if l_hand is not None:
        all_trackers.append(l_hand)
    if r_hand is not None:
        all_trackers.append(r_hand)
    for k in range(N_IMUS):
        imu = make_calib_tracker(
            1 + k,
            f"CAL_{IMU_NAMES[k]}",
            _IMU_POSITIONS[k] if assigned_imus else None,
            False,
            True,
            True,
            False,
        )
        imus.append(imu)
        all_trackers.append(imu)

    hpm = HumanPoseManager(all_trackers, init_offsets)
    skel = hpm.skeleton
    if skel is None:
        raise RuntimeError("HumanPoseManager did not initialize HumanSkeleton")
    if skel.highRateRecorder is None:
        skel.highRateRecorder = _FallbackRecorderStub(all_trackers)
    else:
        skel.highRateRecorder.setFallbackTrackersOverride(all_trackers)

    otpe = OnlineTrackerPositionEstimator() if with_otpe else None
    mgr = skel.ikHeadingManager if skel.ikHeadingManager is not None else _CalibRigManager(skel, otpe)
    return CalibRig(
        head=head,
        l_hand=l_hand,
        r_hand=r_hand,
        imus=imus,
        hpm=hpm,
        skel=skel,
        mgr=mgr,
        otpe=otpe,
    )


def _set_tracker_pose(
    t: Tracker,
    px: float,
    py: float,
    pz: float,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    connected: bool,
    age_ms: float,
    now_ns: int,
) -> None:
    """Exact mirror of ``EtalonReplayRunner.setTrackerPose`` (L4009-4021)."""
    t.status = TrackerStatus.OK if connected else TrackerStatus.DISCONNECTED
    t.setPosition(Vector3(px, py, pz))
    t.setRotation(Quaternion(qw, qx, qy, qz))
    if connected:
        tick = (now_ns - int(math.floor(age_ms * 1_000_000.0 + 0.5))) if age_ms >= 0.0 else 0
    else:
        tick = max(1, now_ns - 1_000_000_000)
    t.lastDataTickNs = tick


def _set_imu_tracker(
    t: Tracker,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    ax: float,
    ay: float,
    az: float,
    connected: bool,
    age_ms: float,
    now_ns: int,
) -> None:
    """Exact mirror of ``EtalonReplayRunner.setImuTracker`` (L4023-4035)."""
    t.status = TrackerStatus.OK if connected else TrackerStatus.DISCONNECTED
    t.setRotation(Quaternion(qw, qx, qy, qz))
    t.setAcceleration(Vector3(ax, ay, az))
    if connected:
        tick = (now_ns - int(math.floor(age_ms * 1_000_000.0 + 0.5))) if age_ms >= 0.0 else 0
    else:
        tick = max(1, now_ns - 1_000_000_000)
    t.lastDataTickNs = tick


def _get_offset_cm(hpm: HumanPoseManager, off: SkeletonConfigOffsets) -> float:
    return float(hpm.getOffset(off)) * 100.0


def _get_user_height_cm(hpm: HumanPoseManager) -> float:
    if hasattr(hpm, "getUserHeightFromConfig") and callable(hpm.getUserHeightFromConfig):
        return float(hpm.getUserHeightFromConfig()) * 100.0
    return float(hpm.skeletonConfigManager.userHeightFromOffsets) * 100.0


def evaluate_post_apply_on_real_skeleton(
    rig: CalibRig,
    stand_eye_plus_floor_cm: float,
    expected_floor_cm: float,
) -> dict[str, Any]:
    """Exact mirror of ``EtalonReplayRunner.evaluatePostApplyOnRealSkeleton`` (L4644-4697)."""
    final_ns = 9_900_000_000_000
    stand_y_m = stand_eye_plus_floor_cm / 100.0
    _set_tracker_pose(rig.head, 0.0, stand_y_m, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, final_ns)
    if rig.l_hand is not None:
        _set_tracker_pose(
            rig.l_hand, -0.35, stand_y_m - 0.65, 0.0, 1.0, 0.0, 0.0, 0.0, False, 0.0, final_ns
        )
    if rig.r_hand is not None:
        _set_tracker_pose(
            rig.r_hand, 0.35, stand_y_m - 0.65, 0.0, 1.0, 0.0, 0.0, 0.0, False, 0.0, final_ns
        )
    for k in range(N_IMUS):
        imu = rig.imus[k]
        _set_imu_tracker(imu, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, final_ns)
        imu.resetsHandler.mountingOrientation = Quaternion.IDENTITY
        imu.resetsHandler.resetFull(Quaternion.IDENTITY)
    rig.skel.updatePose(final_ns)

    user_height_cm = _get_user_height_cm(rig.hpm)
    l_foot_y_cm = float(rig.skel.leftFootBone.getPosition().y) * 100.0
    r_foot_y_cm = float(rig.skel.rightFootBone.getPosition().y) * 100.0
    foot_y_cm = 0.5 * (l_foot_y_cm + r_foot_y_cm)
    floor_closure_err_cm = foot_y_cm - expected_floor_cm

    upper_chest_cm = _get_offset_cm(rig.hpm, SkeletonConfigOffsets.UPPER_CHEST)
    chest_cm = _get_offset_cm(rig.hpm, SkeletonConfigOffsets.CHEST)
    waist_cm = _get_offset_cm(rig.hpm, SkeletonConfigOffsets.WAIST)

    bones_cm: dict[str, float] = {
        "head": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.HEAD)),
        "neck": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.NECK)),
        "upper_chest": _round3(upper_chest_cm),
        "chest": _round3(chest_cm),
        "waist": _round3(waist_cm),
        "hip": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.HIP)),
        "upper_leg": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.UPPER_LEG)),
        "lower_leg": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.LOWER_LEG)),
        "hips_width": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.HIPS_WIDTH)),
        "upper_arm": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.UPPER_ARM)),
        "lower_arm": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.LOWER_ARM)),
        "torso": _round3(upper_chest_cm + chest_cm + waist_cm),
    }

    return {
        "user_height_from_config_cm": _round3(user_height_cm),
        "foot_y_cm": _round3(foot_y_cm),
        "left_foot_y_cm": _round3(l_foot_y_cm),
        "right_foot_y_cm": _round3(r_foot_y_cm),
        "floor_closure_err_cm": _round3(floor_closure_err_cm),
        "bones_cm": bones_cm,
    }


# ---------------------------------------------------------------------------
# Streaming slice loader & standing HMD height estimator (L4704-4959)
# ---------------------------------------------------------------------------


def _select_upright_stand_y_samples(
    y_smooth: np.ndarray,
    hmd_conn_arr: np.ndarray,
    hr11_arr: np.ndarray,
    q_imu_arr: np.ndarray,
    q_stand: Sequence[Optional[Quaternion]],
    connected: Optional[Sequence[bool]],
    slots: Sequence[int],
    min_hr11: float,
    min_imu_r11: float,
) -> np.ndarray:
    """Vectorized mirror of ``EtalonReplayRunner.selectUprightStandYSamples`` (L4745-4777)."""
    mask = hmd_conn_arr & np.isfinite(y_smooth) & (hr11_arr > min_hr11)
    if not np.any(mask):
        return np.empty(0, dtype=np.float64)

    for slot in slots:
        if connected is not None and slot < len(connected) and not bool(connected[slot]):
            continue
        if slot >= len(q_stand) or q_stand[slot] is None:
            continue
        qs = q_stand[slot]
        assert qs is not None
        bx = -float(qs.x)
        by = -float(qs.y)
        bz = -float(qs.z)
        bw = float(qs.w)
        ax = q_imu_arr[:, slot, 0]
        ay = q_imu_arr[:, slot, 1]
        az = q_imu_arr[:, slot, 2]
        aw = q_imu_arr[:, slot, 3]
        rx = aw * bx + ax * bw + ay * bz - az * by
        rz = aw * bz + ax * by - ay * bx + az * bw
        r11 = 1.0 - 2.0 * (rx * rx + rz * rz)
        mask &= r11 > min_imu_r11
        if not np.any(mask):
            return np.empty(0, dtype=np.float64)

    return np.ascontiguousarray(y_smooth[mask], dtype=np.float64)


def stream_calib_slice(
    slimebin_path: str | Path,
    rig: CalibRig,
    t_start_s: float,
    t_end_s: float,
    stride: int,
    visitor: Callable[[int, float, bool, float, float, np.ndarray], None],
) -> int:
    """Exact mirror of ``EtalonReplayRunner.streamCalibSlice`` (L4779-4895).

    Uses Stage-0 ``load_slimebin(..., use_memmap=True, run_prescan=False)`` so
    only the ``[t_start_s, t_end_s]`` window is materialized into NumPy arrays
    and the memmap is closed deterministically on exit.
    """
    with load_slimebin(slimebin_path, use_memmap=True, run_prescan=False) as rec:
        if rec.n_frames <= 0:
            return 0
        nano_all = rec.records["nano_time"]
        t0_ns = int(nano_all[0])
        start_ns = t0_ns + int(math.floor(t_start_s * 1e9 + 0.5))
        end_ns = t0_ns + int(math.floor(t_end_s * 1e9 + 0.5))

        lo = int(np.searchsorted(nano_all, start_ns, side="left"))
        hi = int(np.searchsorted(nano_all, end_ns, side="right"))
        if lo >= hi:
            del nano_all
            return 0

        sub = rec.records[lo:hi]
        sub_nano = np.array(sub["nano_time"], dtype=np.int64, copy=True)
        sub_ts = (sub_nano - t0_ns).astype(np.float64) * 1e-9

        if stride > 1:
            keep = np.arange(0, sub_nano.shape[0], stride, dtype=np.intp)
        elif stride <= 0:
            # Exact sentinel: 25 Hz decimation mode (EtalonReplayRunner.java L4850-4854)
            keep_list: list[int] = []
            next_target_s = -1e9
            for idx_i in range(sub_ts.shape[0]):
                ts_val = float(sub_ts[idx_i])
                if ts_val < next_target_s:
                    continue
                next_target_s = ts_val + 0.040 - 1e-6
                keep_list.append(idx_i)
            keep = np.asarray(keep_list, dtype=np.intp)
        else:
            keep = np.arange(sub_nano.shape[0], dtype=np.intp)

        if keep.size == 0:
            del sub, nano_all
            return 0

        sel = sub[keep]
        nano_sel = sub_nano[keep]
        ts_sel = sub_ts[keep]
        flags_sel = np.array(sel["flags"], dtype=np.uint32, copy=True)
        nat_pos = np.array(sel["native"]["pos"], dtype=np.float64, copy=True)
        nat_rot = _norm_quat_batch_xyzw(sel["native"]["rot"])
        nat_age = np.array(sel["native"]["age_ms"], dtype=np.float64, copy=True)
        imu_rot = _norm_quat_batch_xyzw(sel["imu"]["raw_rot"])
        imu_acc = np.array(sel["imu"]["lin_acc"], dtype=np.float64, copy=True)
        imu_age = np.array(sel["imu"]["age_ms"], dtype=np.float64, copy=True)
        del sel, sub, nano_all

    head = rig.head
    l_hand = rig.l_hand
    r_hand = rig.r_hand
    imus = rig.imus

    hr11_arr = 1.0 - 2.0 * (nat_rot[:, 0, 0] ** 2 + nat_rot[:, 0, 2] ** 2)
    n_fed = int(nano_sel.shape[0])

    for i in range(n_fed):
        now_ns = int(nano_sel[i])
        ts_val = float(ts_sel[i])
        flags = int(flags_sel[i])

        hmd_conn = (flags & HR_FLAG_HMD_CONN) != 0
        hpx = float(nat_pos[i, 0, 0])
        hpy = float(nat_pos[i, 0, 1])
        hpz = float(nat_pos[i, 0, 2])
        hqx = float(nat_rot[i, 0, 0])
        hqy = float(nat_rot[i, 0, 1])
        hqz = float(nat_rot[i, 0, 2])
        hqw = float(nat_rot[i, 0, 3])
        _set_tracker_pose(
            head, hpx, hpy, hpz, hqw, hqx, hqy, hqz, hmd_conn, float(nat_age[i, 0]), now_ns
        )

        if l_hand is not None:
            lc = (flags & HR_FLAG_L_HAND_CONN) != 0
            _set_tracker_pose(
                l_hand,
                float(nat_pos[i, 1, 0]),
                float(nat_pos[i, 1, 1]),
                float(nat_pos[i, 1, 2]),
                float(nat_rot[i, 1, 3]),
                float(nat_rot[i, 1, 0]),
                float(nat_rot[i, 1, 1]),
                float(nat_rot[i, 1, 2]),
                lc,
                float(nat_age[i, 1]),
                now_ns,
            )

        if r_hand is not None:
            rc_h = (flags & HR_FLAG_R_HAND_CONN) != 0
            _set_tracker_pose(
                r_hand,
                float(nat_pos[i, 2, 0]),
                float(nat_pos[i, 2, 1]),
                float(nat_pos[i, 2, 2]),
                float(nat_rot[i, 2, 3]),
                float(nat_rot[i, 2, 0]),
                float(nat_rot[i, 2, 1]),
                float(nat_rot[i, 2, 2]),
                rc_h,
                float(nat_age[i, 2]),
                now_ns,
            )

        q_imu_frame = imu_rot[i]
        for j in range(N_IMUS):
            ic = (flags & (1 << (HR_FLAG_IMU_CONN_BASE + j))) != 0
            _set_imu_tracker(
                imus[j],
                float(q_imu_frame[j, 3]),
                float(q_imu_frame[j, 0]),
                float(q_imu_frame[j, 1]),
                float(q_imu_frame[j, 2]),
                float(imu_acc[i, j, 0]),
                float(imu_acc[i, j, 1]),
                float(imu_acc[i, j, 2]),
                ic,
                float(imu_age[i, j]),
                now_ns,
            )

        visitor(now_ns, ts_val, hmd_conn, hpy, float(hr11_arr[i]), q_imu_frame)

    return n_fed


def measure_slice_standing_hmd_cm(
    slimebin_path: str | Path,
    t_start_s: float,
    t_end_s: float,
    stride: int,
    fallback_cm: float,
) -> float:
    """Exact mirror of ``EtalonReplayRunner.measureSliceStandingHmdCm`` (L4903-4959)."""
    rig = create_calib_rig(raw_default_offsets(), False, False, True)
    try:
        mcal = ContinuousMountingCalibrator()
        t_list: list[float] = []
        hpy_list: list[float] = []
        hr11_list: list[float] = []
        conn_list: list[bool] = []
        q_list: list[np.ndarray] = []
        started = [False]

        def _on_frame(
            now_ns: int,
            ts: float,
            hmd_conn: bool,
            hpy: float,
            hr11: float,
            q_imu_frame: np.ndarray,
        ) -> None:
            if not started[0]:
                mcal.start(now_ns)
                started[0] = True
            mcal.tickFromSkeleton(rig.skel, now_ns)
            t_list.append(ts)
            hpy_list.append(hpy)
            hr11_list.append(hr11)
            conn_list.append(hmd_conn)
            q_list.append(q_imu_frame.copy())

        stream_calib_slice(slimebin_path, rig, t_start_s, t_end_s, stride, _on_frame)
        n = len(t_list)
        if n < 3:
            return fallback_cm

        out = mcal.stopAndSolve()
        if out is None or not bool(out.standLocked) or out.qRawStand is None:
            return fallback_cm

        t_arr = np.asarray(t_list, dtype=np.float64)
        hpy_arr = np.asarray(hpy_list, dtype=np.float64)
        hr11_arr = np.asarray(hr11_list, dtype=np.float64)
        conn_arr = np.asarray(conn_list, dtype=bool)
        q_arr = np.stack(q_list, axis=0).astype(np.float64, copy=False)

        y_smooth = np.empty(n, dtype=np.float64)
        IkMath.zpFiltFiltExact(
            hpy_arr,
            n,
            1,
            t_arr,
            1.0 / (2.0 * math.pi * 4.0),
            0.7071067811865476,
            0.15,
            y_smooth,
        )

        q_stand = out.qRawStand
        conn = out.connected
        body_slots = (0, 2, 3, 4, 5, 6)
        fallback_slots = (2, 3, 4)

        up_y = _select_upright_stand_y_samples(
            y_smooth, conn_arr, hr11_arr, q_arr, q_stand, conn, body_slots, 0.97, 0.965
        )
        if up_y.size < 5:
            up_y = _select_upright_stand_y_samples(
                y_smooth, conn_arr, hr11_arr, q_arr, q_stand, conn, body_slots, 0.94, 0.94
            )
        if up_y.size < 5:
            up_y = _select_upright_stand_y_samples(
                y_smooth, conn_arr, hr11_arr, q_arr, q_stand, conn, fallback_slots, -2.0, 0.90
            )
        if up_y.size == 0:
            return fallback_cm
        return float(IkMath.medianInPlace(up_y, int(up_y.size))) * 100.0
    finally:
        rig.mgr.shutdown()


# ---------------------------------------------------------------------------
# Real slice evaluation (L4961-5012)
# ---------------------------------------------------------------------------


def run_real_calib_slice(
    slimebin_path: str | Path,
    spec: CalibSliceSpec,
) -> dict[str, Any]:
    """Exact mirror of ``EtalonReplayRunner.runRealCalibSlice`` (L4961-5012)."""
    rig = create_calib_rig(raw_default_offsets(), True, True, True)
    try:
        cal = PhysicsProportionsCalibrator()
        cal.startCapture()

        fed_frames = stream_calib_slice(
            slimebin_path,
            rig,
            spec.t_start_s,
            spec.t_end_s,
            spec.stride,
            lambda now_ns, ts, hmd_conn, hpy, hr11, q_imu: cal.captureTickFromSkeleton(
                rig.skel, now_ns
            ),
        )

        res = cal.stopAndSolve(rig.hpm, 0.0, None, False)
        rec_out: dict[str, Any] = {
            "label": spec.label,
            "file": spec.file_name,
            "t_start_s": spec.t_start_s,
            "t_end_s": spec.t_end_s,
            "expect_ok": spec.expect_ok,
            "clean_group": spec.clean_repeatability_group,
            "fed_frames": fed_frames,
            "ok": bool(res.ok),
            "message": str(res.message),
            "eye_height_cm": _round3(float(res.eyeHeightCm)),
            "estimated_full_height_cm": _round3(float(res.estimatedFullHeightCm)),
            "estimated_floor_offset_cm": _round3(float(res.estimatedFloorOffsetCm)),
            "floor_mismatch_detected": bool(res.floorMismatchDetected),
            "arms_solved": bool(res.armsSolved),
            "arm_rms_cm": _round3(float(res.armSphereRmsCm)),
            "mounting_applied": int(res.mountingAppliedCount),
            "mounting_total": int(res.mountingTotalCount),
        }

        if bool(res.ok):
            applied = bool(cal.applyLastProposal(rig.skel, False))
            rec_out["applied_to_skeleton"] = applied
            fallback_stand_cm = float(res.eyeHeightCm) + float(res.estimatedFloorOffsetCm)
            if (not bool(res.floorMismatchDetected)) and float(res.hmdHeightCm) > 40.0:
                ph_y_stand_cm = float(res.hmdHeightCm)
            else:
                ph_y_stand_cm = measure_slice_standing_hmd_cm(
                    slimebin_path, spec.t_start_s, spec.t_end_s, spec.stride, fallback_stand_cm
                )
            expected_floor_cm = (
                float(res.estimatedFloorOffsetCm) if bool(res.floorMismatchDetected) else 0.0
            )
            post = evaluate_post_apply_on_real_skeleton(rig, ph_y_stand_cm, expected_floor_cm)
            rec_out.update(post)
        return rec_out
    finally:
        rig.mgr.shutdown()


# ---------------------------------------------------------------------------
# Synthetic stature, floor-offset, and arm generator (L5032-5245)
# ---------------------------------------------------------------------------


def run_synth_stature_and_floor_case(
    label: str,
    truth_offsets: Mapping[SkeletonConfigOffsets, float],
    y_floor_shift_m: float,
    optical_zero_offset: bool,
    hands_have_rot: bool,
    noisy_hand_rot: bool,
    max_elbow_deg: float,
    true_eye_m: float,
) -> dict[str, Any]:
    """Exact mirror of ``EtalonReplayRunner.runSynthStatureAndFloorCase`` (L5032-5245)."""
    mount_yaws = (37.0, -142.0, 88.0, -63.0, 155.0, -118.0, 29.0, -95.0, 121.0)
    mount_tilts = (6.0, -8.0, 10.0, -7.0, 9.0, -5.0, 7.0, -11.0, 8.0)

    l_head = float(truth_offsets[SkeletonConfigOffsets.HEAD])
    l_neck = float(truth_offsets[SkeletonConfigOffsets.NECK])
    l_uch = float(truth_offsets[SkeletonConfigOffsets.UPPER_CHEST])
    l_ch = float(truth_offsets[SkeletonConfigOffsets.CHEST])
    l_wa = float(truth_offsets[SkeletonConfigOffsets.WAIST])
    l_hi = float(truth_offsets[SkeletonConfigOffsets.HIP])
    l_th = float(truth_offsets[SkeletonConfigOffsets.UPPER_LEG])
    l_sn = float(truth_offsets[SkeletonConfigOffsets.LOWER_LEG])
    w_hip = float(truth_offsets[SkeletonConfigOffsets.HIPS_WIDTH])
    sh_w = float(truth_offsets[SkeletonConfigOffsets.SHOULDERS_WIDTH])
    sh_d = float(truth_offsets[SkeletonConfigOffsets.SHOULDERS_DISTANCE])
    l_ua = float(truth_offsets[SkeletonConfigOffsets.UPPER_ARM])
    l_la = float(truth_offsets[SkeletonConfigOffsets.LOWER_ARM])

    eye_h = l_neck + l_uch + l_ch + l_wa + l_hi + l_th + l_sn
    h_ank = max(0.032, min(0.048, 0.025 * eye_h))
    l_sh_rot = l_sn - h_ank

    rm = [_euler_yzx_to_xyzw(mount_yaws[k], mount_tilts[k], -0.4 * mount_tilts[k]) for k in range(N_IMUS)]
    half_horiz = _euler_yzx_to_xyzw(180.0, 0.0, 0.0)

    rig = create_calib_rig(raw_default_offsets(), True, hands_have_rot, True)
    try:
        cal = PhysicsProportionsCalibrator()
        cal.startCapture()
        rng = _JavaRandom(777)

        n = 750
        base_ns = 1_000_000_000_000
        two_pi = 2.0 * math.pi

        for i in range(n):
            t = i * 0.04
            now_ns = base_ns + i * 40_000_000

            h_yaw = 0.0
            h_pitch = 0.0
            if 2.5 <= t <= 6.5:
                ph = (t - 2.5) / 4.0
                h_yaw = 45.0 * math.sin(two_pi * ph)
                h_pitch = 20.0 * math.sin(4.0 * math.pi * ph)

            ch_p = wa_p = hi_p = th_p = sh_p = 0.0
            ch_r = wa_r = hi_r = 0.0
            if 6.5 <= t <= 15.0:
                sq = max(0.0, math.sin(math.pi * ((t - 6.5) / 4.25)))
                ph = abs(math.sin(math.pi * (t - 6.5) / 4.25))
                ch_p = -42.0 * ph
                wa_p = -34.0 * ph
                hi_p = -24.0 * ph
                th_p = 55.0 * ph
                sh_p = -26.0 * ph
                side_w = 1.0 if t < 10.75 else -1.0
                ch_r = 6.0 * side_w * sq
                wa_r = 5.0 * side_w * sq
            elif 15.0 < t <= 20.5:
                lr = math.sin(two_pi * (t - 15.0) / 5.5)
                ch_r = 26.0 * lr
                wa_r = 18.0 * lr
                hi_r = 10.0 * lr
                ch_p = -22.0 * abs(lr)

            q_hip = _euler_yzx_to_xyzw(0.0, hi_p, hi_r)
            q_wa = _euler_yzx_to_xyzw(0.0, wa_p, wa_r)
            q_ch = _euler_yzx_to_xyzw(0.0, ch_p, ch_r)
            q_th = _euler_yzx_to_xyzw(0.0, th_p, 0.0)
            q_sh = _euler_yzx_to_xyzw(0.0, sh_p, 0.0)
            q_hd = _euler_yzx_to_xyzw(h_yaw, ch_p * 0.4 + h_pitch, ch_r * 0.4)

            s0 = _quat_rotate_vec_xyzw(q_sh, 0.0, l_sh_rot, 0.0)
            s1 = _quat_rotate_vec_xyzw(q_th, 0.0, l_th, 0.0)
            x_h = _quat_rotate_vec_xyzw(q_hip, w_hip, 0.0, 0.0)
            s2 = _quat_rotate_vec_xyzw(q_hip, 0.0, l_hi, 0.0)
            s3 = _quat_rotate_vec_xyzw(q_wa, 0.0, l_wa, 0.0)
            s4 = _quat_rotate_vec_xyzw(q_ch, 0.0, l_uch + l_ch, 0.0)
            s5 = _quat_rotate_vec_xyzw(q_hd, 0.0, l_neck, 0.0)
            s6 = _quat_rotate_vec_xyzw(q_hd, 0.0, 0.0, -l_head)

            p_neck_x = 0.5 * w_hip + s0[0] + s1[0] - 0.5 * x_h[0] + s2[0] + s3[0] + s4[0]
            p_neck_y = y_floor_shift_m + h_ank + s0[1] + s1[1] - 0.5 * x_h[1] + s2[1] + s3[1] + s4[1]
            p_neck_z = s0[2] + s1[2] - 0.5 * x_h[2] + s2[2] + s3[2] + s4[2]
            _set_tracker_pose(
                rig.head,
                p_neck_x + s5[0] + s6[0],
                p_neck_y + s5[1] + s6[1],
                p_neck_z + s5[2] + s6[2],
                q_hd[3],
                q_hd[0],
                q_hd[1],
                q_hd[2],
                True,
                0.0,
                now_ns,
            )

            lua_yaw = lua_pitch = lua_roll = elb_l = 0.0
            rua_yaw = rua_pitch = rua_roll = elb_r = 0.0
            if 20.5 <= t <= 29.5:
                a_ph = (t - 20.5) / 9.0
                if t < 24.5:
                    u = (t - 20.5) / 4.0
                    lua_pitch = 55.0 * math.sin(math.pi * u)
                    lua_roll = -70.0 * math.sin(math.pi * u)
                    lua_yaw = 25.0 * math.sin(two_pi * u)
                    rua_pitch = 55.0 * math.sin(math.pi * u)
                    rua_roll = 70.0 * math.sin(math.pi * u)
                    rua_yaw = -25.0 * math.sin(two_pi * u)
                    elb_l = min(20.0, max_elbow_deg * 0.3) * math.sin(math.pi * u)
                    elb_r = min(20.0, max_elbow_deg * 0.3) * math.sin(math.pi * u)
                else:
                    u = (t - 24.5) / 5.0
                    lua_pitch = 40.0 + 35.0 * math.sin(two_pi * u)
                    lua_roll = -35.0
                    rua_pitch = 40.0 + 35.0 * math.cos(two_pi * u)
                    rua_roll = 35.0
                    elb_l = max_elbow_deg * (0.5 - 0.5 * math.cos(4.0 * math.pi * a_ph))
                    elb_r = max_elbow_deg * (0.5 - 0.5 * math.sin(4.0 * math.pi * a_ph))
            elif 6.5 <= t <= 15.0:
                lua_pitch = -25.0 * abs(math.sin(math.pi * (t - 6.5) / 4.25))
                rua_pitch = lua_pitch

            q_ua_l = _euler_yzx_to_xyzw(lua_yaw, lua_pitch, lua_roll)
            q_ua_r = _euler_yzx_to_xyzw(rua_yaw, rua_pitch, rua_roll)
            q_la_l = _euler_yzx_to_xyzw(lua_yaw, lua_pitch + elb_l, lua_roll)
            q_la_r = _euler_yzx_to_xyzw(rua_yaw, rua_pitch + elb_r, rua_roll)

            bone_q = (q_hip, q_wa, q_ch, q_th, q_th, q_sh, q_sh, q_ua_l, q_ua_r)
            for k in range(N_IMUS):
                q_tmp = _quat_mul_xyzw(bone_q[k], rm[k])
                _set_imu_tracker(
                    rig.imus[k], q_tmp[3], q_tmp[0], q_tmp[1], q_tmp[2], 0.0, 0.0, 0.0, True, 0.0, now_ns
                )

            for side in (0, 1):
                sgn = -0.5 if side == 0 else 0.5
                q_ua_s = q_ua_l if side == 0 else q_ua_r
                q_la_s = q_la_l if side == 0 else q_la_r
                h_tr = rig.l_hand if side == 0 else rig.r_hand
                assert h_tr is not None
                sh_off = _quat_rotate_vec_xyzw(q_ch, sgn * sh_w, -sh_d, 0.0)
                ua_vec = _quat_rotate_vec_xyzw(q_ua_s, 0.0, -l_ua, 0.0)
                la_vec = _quat_rotate_vec_xyzw(q_la_s, 0.0, -l_la, 0.0)
                wx = p_neck_x + sh_off[0] + ua_vec[0] + la_vec[0]
                wy = p_neck_y + sh_off[1] + ua_vec[1] + la_vec[1]
                wz = p_neck_z + sh_off[2] + ua_vec[2] + la_vec[2]
                if optical_zero_offset:
                    if not hands_have_rot:
                        q_ctrl = (0.0, 0.0, 0.0, 1.0)
                    elif noisy_hand_rot and (i % 3 == 1):
                        q_ctrl = _euler_yzx_to_xyzw(
                            (rng.next_double() - 0.5) * 240.0,
                            (rng.next_double() - 0.5) * 160.0,
                            (rng.next_double() - 0.5) * 160.0,
                        )
                    elif noisy_hand_rot:
                        q_ctrl = _euler_yzx_to_xyzw(
                            25.0 * math.sin(0.7 * t), 15.0 * math.cos(0.9 * t), 0.0
                        )
                    else:
                        q_ctrl = _euler_yzx_to_xyzw(
                            35.0 * math.sin(two_pi * 0.4 * t),
                            20.0 * math.cos(two_pi * 0.3 * t),
                            25.0 * math.sin(t),
                        )
                    _set_tracker_pose(
                        h_tr, wx, wy, wz, q_ctrl[3], q_ctrl[0], q_ctrl[1], q_ctrl[2], True, 0.0, now_ns
                    )
                else:
                    q_ctrl = _quat_mul_xyzw(q_la_s, half_horiz)
                    off_w = _quat_rotate_vec_xyzw(q_ctrl, 0.0, 0.035, -0.13)
                    _set_tracker_pose(
                        h_tr,
                        wx - off_w[0],
                        wy - off_w[1],
                        wz - off_w[2],
                        q_ctrl[3],
                        q_ctrl[0],
                        q_ctrl[1],
                        q_ctrl[2],
                        True,
                        0.0,
                        now_ns,
                    )

            cal.captureTickFromSkeleton(rig.skel, now_ns)

        res = cal.stopAndSolve(rig.hpm, 0.0, None, False)
        out: dict[str, Any] = {
            "label": label,
            "true_eye_cm": _round3(true_eye_m * 100.0),
            "y_floor_shift_cm": _round3(y_floor_shift_m * 100.0),
            "ok": bool(res.ok),
            "arms_solved": bool(res.armsSolved),
            "mounting_applied": int(res.mountingAppliedCount),
            "eye_height_cm": _round3(float(res.eyeHeightCm)),
            "eye_err_cm": _round3(float(res.eyeHeightCm) - true_eye_m * 100.0),
            "floor_offset_err_cm": _round3(float(res.estimatedFloorOffsetCm) - y_floor_shift_m * 100.0),
        }

        if bool(res.ok):
            cal.applyLastProposal(rig.skel, False)
            post = evaluate_post_apply_on_real_skeleton(
                rig, (true_eye_m + y_floor_shift_m) * 100.0, y_floor_shift_m * 100.0
            )
            out.update(post)

            est_torso = (
                _get_offset_cm(rig.hpm, SkeletonConfigOffsets.UPPER_CHEST)
                + _get_offset_cm(rig.hpm, SkeletonConfigOffsets.CHEST)
                + _get_offset_cm(rig.hpm, SkeletonConfigOffsets.WAIST)
            )
            tru_torso = (l_uch + l_ch + l_wa) * 100.0
            signed_err: dict[str, float] = {
                "head": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.HEAD) - l_head * 100.0),
                "neck": _round3(_get_offset_cm(rig.hpm, SkeletonConfigOffsets.NECK) - l_neck * 100.0),
                "torso": _round3(est_torso - tru_torso),
                "upper_leg": _round3(
                    _get_offset_cm(rig.hpm, SkeletonConfigOffsets.UPPER_LEG) - l_th * 100.0
                ),
                "lower_leg": _round3(
                    _get_offset_cm(rig.hpm, SkeletonConfigOffsets.LOWER_LEG) - l_sn * 100.0
                ),
                "hips_width": _round3(
                    _get_offset_cm(rig.hpm, SkeletonConfigOffsets.HIPS_WIDTH) - w_hip * 100.0
                ),
                "upper_arm": _round3(
                    _get_offset_cm(rig.hpm, SkeletonConfigOffsets.UPPER_ARM) - l_ua * 100.0
                ),
                "lower_arm": _round3(
                    _get_offset_cm(rig.hpm, SkeletonConfigOffsets.LOWER_ARM) - l_la * 100.0
                ),
                "eye_height": _round3(float(res.eyeHeightCm) - true_eye_m * 100.0),
            }
            out["bone_err_cm"] = signed_err
        return out
    finally:
        rig.mgr.shutdown()


# ---------------------------------------------------------------------------
# ContinuousMounting 120851 + ground-truth R_mount extraction (L3505-3593, L5247-5357)
# ---------------------------------------------------------------------------


def extract_ground_truth_r_mount(
    rec: SlimebinRecording,
    t_mnt_s: float,
    rc_post: int,
) -> Optional[list[np.ndarray]]:
    """Exact mirror of ``EtalonReplayRunner.extractGroundTruthRMount`` (L3505-3578)."""
    t_lo = t_mnt_s + 0.08
    t_hi = t_mnt_s + 5.0
    if rec.n_frames <= 0:
        return None

    t_s_arr = rec.t_s
    lo = int(np.searchsorted(t_s_arr, t_lo, side="left"))
    hi = int(np.searchsorted(t_s_arr, t_hi, side="right"))
    if lo >= hi:
        return None

    ts_win = t_s_arr[lo:hi]
    rc_win = rec.records["reset_counter"][lo:hi]
    keep_idx: list[int] = []
    last_kept = -1e9
    for idx_i in range(ts_win.shape[0]):
        if int(rc_win[idx_i]) != rc_post:
            continue
        ts_val = float(ts_win[idx_i])
        if ts_val - last_kept < 0.0195:
            continue
        last_kept = ts_val
        keep_idx.append(lo + idx_i)

    m = len(keep_idx)
    if m < 25:
        return None

    sel = rec.records[np.asarray(keep_idx, dtype=np.intp)]
    raw_q = np.array(sel["imu"]["raw_rot"], dtype=np.float64, copy=True)  # (m, 9, 4)
    adj_q = np.array(sel["imu"]["adj_rot"], dtype=np.float64, copy=True)  # (m, 9, 4)

    rm_gt: list[np.ndarray] = []
    for j in range(N_IMUS):
        rr = _quat_xyzw_to_mat3_batch(raw_q[:, j, :])  # (m, 3, 3)
        ra = _quat_xyzw_to_mat3_batch(adj_q[:, j, :])  # (m, 3, 3)

        rr0 = rr[:-1]
        rr1 = rr[1:]
        ra0 = ra[:-1]
        ra1 = ra[1:]

        # Exact match to EtalonReplayRunner.java L3557-3566
        wrx = 0.5 * (
            np.sum(rr1[:, 2, :] * rr0[:, 1, :], axis=1)
            - np.sum(rr1[:, 1, :] * rr0[:, 2, :], axis=1)
        )
        wrz = 0.5 * (
            np.sum(rr1[:, 1, :] * rr0[:, 0, :], axis=1)
            - np.sum(rr1[:, 0, :] * rr0[:, 1, :], axis=1)
        )
        wax = 0.5 * (
            np.sum(ra1[:, 2, :] * ra0[:, 1, :], axis=1)
            - np.sum(ra1[:, 1, :] * ra0[:, 2, :], axis=1)
        )
        waz = 0.5 * (
            np.sum(ra1[:, 1, :] * ra0[:, 0, :], axis=1)
            - np.sum(ra1[:, 0, :] * ra0[:, 1, :], axis=1)
        )
        c_num = float(np.sum(wrx * wax + wrz * waz))
        s_num = float(np.sum(wrz * wax - wrx * waz))
        psi = math.atan2(s_num, c_num)
        y_inv = _rot_y_mat3(-psi)

        # rm[i] = rr[i]^T @ y_inv @ ra[i]
        rm_all = np.einsum("nji,jk,nkl->nil", rr, y_inv, ra).reshape(m, 9)
        mean_m = IkMath.meanRotationSo3(rm_all)
        rm_gt.append(np.asarray(mean_m, dtype=np.float64).reshape(3, 3))

    return rm_gt


def eval_mount_yaw_err_deg(
    phi_rad: Sequence[float] | np.ndarray,
    q_raw_stand: Sequence[Quaternion],
    rm_gt: Sequence[np.ndarray],
) -> np.ndarray:
    """Exact mirror of ``EtalonReplayRunner.evalMountYawErrDeg`` (L3580-3593)."""
    errs = np.zeros(N_IMUS, dtype=np.float64)
    for k in range(N_IMUS):
        q = q_raw_stand[k]
        r_stand = np.asarray(
            IkMath.quatToMat3(float(q.x), float(q.y), float(q.z), float(q.w)),
            dtype=np.float64,
        ).reshape(3, 3)
        rm_est = r_stand.T @ _rot_y_mat3(-float(phi_rad[k]))
        gt_mat = np.asarray(rm_gt[k], dtype=np.float64).reshape(3, 3)
        d = gt_mat.T @ rm_est
        errs[k] = float(IkMath.wrapDeg(math.atan2(float(d[0, 2] - d[2, 0]), float(d[0, 0] + d[2, 2])) * RAD_TO_DEG))
    return errs


def eval_continuous_mount_120851(slimebin_path: str | Path) -> dict[str, Any]:
    """Exact mirror of ``EtalonReplayRunner.evalContinuousMount120851`` (L5247-5357)."""
    rig = create_calib_rig(raw_default_offsets(), False, False, True)
    try:
        cal = ContinuousMountingCalibrator()
        with load_slimebin(slimebin_path, use_memmap=True, run_prescan=True) as rec:
            t_s_arr = rec.t_s
            lo = int(np.searchsorted(t_s_arr, 24.5, side="left"))
            hi = int(np.searchsorted(t_s_arr, 48.90, side="right"))

            sub = rec.records[lo:hi]
            nano_sel = np.array(sub["nano_time"], dtype=np.int64, copy=True)
            flags_sel = np.array(sub["flags"], dtype=np.uint32, copy=True)
            hmd_pos = np.array(sub["native"]["pos"][:, 0, :], dtype=np.float64, copy=True)
            hmd_rot = _norm_quat_batch_xyzw(sub["native"]["rot"][:, 0, :])
            hmd_age = np.array(sub["native"]["age_ms"][:, 0], dtype=np.float64, copy=True)
            imu_rot = _norm_quat_batch_xyzw(sub["imu"]["raw_rot"])
            imu_acc = np.array(sub["imu"]["lin_acc"], dtype=np.float64, copy=True)
            imu_age = np.array(sub["imu"]["age_ms"], dtype=np.float64, copy=True)
            del sub

            fed = int(nano_sel.shape[0])
            started = False
            for i in range(fed):
                now_ns = int(nano_sel[i])
                if not started:
                    cal.start(now_ns)
                    started = True
                flags = int(flags_sel[i])
                hmd_conn = (flags & HR_FLAG_HMD_CONN) != 0
                _set_tracker_pose(
                    rig.head,
                    float(hmd_pos[i, 0]),
                    float(hmd_pos[i, 1]),
                    float(hmd_pos[i, 2]),
                    float(hmd_rot[i, 3]),
                    float(hmd_rot[i, 0]),
                    float(hmd_rot[i, 1]),
                    float(hmd_rot[i, 2]),
                    hmd_conn,
                    float(hmd_age[i]),
                    now_ns,
                )
                for k in range(N_IMUS):
                    ic = (flags & (1 << (HR_FLAG_IMU_CONN_BASE + k))) != 0
                    _set_imu_tracker(
                        rig.imus[k],
                        float(imu_rot[i, k, 3]),
                        float(imu_rot[i, k, 0]),
                        float(imu_rot[i, k, 1]),
                        float(imu_rot[i, k, 2]),
                        float(imu_acc[i, k, 0]),
                        float(imu_acc[i, k, 1]),
                        float(imu_acc[i, k, 2]),
                        ic,
                        float(imu_age[i, k]),
                        now_ns,
                    )
                cal.tickFromSkeleton(rig.skel, now_ns)

            out = cal.stopAndApply(rig.skel)

            # Evaluate CHEST residual at t=55.3s & ground-truth R_mount MAE at rc=1
            chest_err_at_55_deg: Optional[float] = None
            idx_55 = int(np.searchsorted(t_s_arr, 55.3, side="left"))
            if idx_55 < rec.n_frames:
                r55 = rec.records[idx_55]
                now_ns = int(r55["nano_time"])
                flags = int(r55["flags"])
                hq = _norm_quat_xyzw(
                    float(r55["native"]["rot"][0, 0]),
                    float(r55["native"]["rot"][0, 1]),
                    float(r55["native"]["rot"][0, 2]),
                    float(r55["native"]["rot"][0, 3]),
                )
                h_yaw = float(IkMath.hmdYawRad(hq[0], hq[1], hq[2], hq[3])) * RAD_TO_DEG
                for k in range(N_IMUS):
                    ic = (flags & (1 << (HR_FLAG_IMU_CONN_BASE + k))) != 0
                    iq = _norm_quat_xyzw(
                        float(r55["imu"]["raw_rot"][k, 0]),
                        float(r55["imu"]["raw_rot"][k, 1]),
                        float(r55["imu"]["raw_rot"][k, 2]),
                        float(r55["imu"]["raw_rot"][k, 3]),
                    )
                    _set_imu_tracker(
                        rig.imus[k],
                        iq[3],
                        iq[0],
                        iq[1],
                        iq[2],
                        float(r55["imu"]["lin_acc"][k, 0]),
                        float(r55["imu"]["lin_acc"][k, 1]),
                        float(r55["imu"]["lin_acc"][k, 2]),
                        ic,
                        float(r55["imu"]["age_ms"][k]),
                        now_ns,
                    )
                q_ch = rig.imus[2].getRotation()
                ch_yaw = float(
                    IkMath.hmdYawRad(float(q_ch.x), float(q_ch.y), float(q_ch.z), float(q_ch.w))
                ) * RAD_TO_DEG
                chest_err_at_55_deg = abs(float(IkMath.wrapDeg(ch_yaw - h_yaw)))
                del r55

            mae_deg: Optional[float] = None
            max_deg: Optional[float] = None
            mnt_tr = None
            for tr in rec.prescan.transitions:
                if tr.reset_type.lower() == "mounting" and 24.0 <= tr.t_s <= 51.0:
                    mnt_tr = tr
                    break
            if mnt_tr is not None and bool(out.valid):
                rm_gt = extract_ground_truth_r_mount(rec, mnt_tr.t_s, mnt_tr.rc_new)
                if rm_gt is not None:
                    errs = eval_mount_yaw_err_deg(out.phiRad, out.qRawStand, rm_gt)
                    s_val = 0.0
                    mx_val = 0.0
                    cnt = 0
                    for k in range(N_IMUS):
                        if bool(out.confident[k]):
                            ae = abs(float(errs[k]))
                            s_val += ae
                            if ae > mx_val:
                                mx_val = ae
                            cnt += 1
                    if cnt > 0:
                        mae_deg = s_val / cnt
                        max_deg = mx_val

        return {
            "label": "120851_mount",
            "fed_frames": fed,
            "valid": bool(out.valid),
            "stand_locked": bool(out.standLocked),
            "applied_count": int(out.result.appliedCount),
            "chest_err_55s_deg": None if chest_err_at_55_deg is None else _round3(chest_err_at_55_deg),
            "mae_deg": None if mae_deg is None else _round3(mae_deg),
            "max_deg": None if max_deg is None else _round3(max_deg),
        }
    finally:
        rig.mgr.shutdown()


# ---------------------------------------------------------------------------
# FirstTimeSetup 044516 evaluation (L5359-5413)
# ---------------------------------------------------------------------------


def eval_first_time_setup_044516(slimebin_path: str | Path) -> dict[str, Any]:
    """Exact mirror of ``EtalonReplayRunner.evalFirstTimeSetup044516`` (L5359-5413)."""
    rig = create_calib_rig(raw_default_offsets(), True, True, True, with_otpe=True)
    try:
        setup = FirstTimeSetupCalibrator()
        setup.start(rig.skel)

        fed = stream_calib_slice(
            slimebin_path,
            rig,
            10.9,
            87.8,
            1,
            lambda now_ns, ts, hmd_conn, hpy, hr11, q_imu: setup.captureTickFromSkeleton(
                rig.skel, now_ns
            ),
        )
        est = rig.mgr.getTrackerPositionEstimator()
        est.setActiveTopology(True, True, True)
        view = setup.stopAndSolve(rig.skel, est)
        sum_view = view.summary

        out: dict[str, Any] = {
            "label": "044516_ftsetup",
            "fed_frames": fed,
            "state": str(view.state),
            "ok": bool(sum_view is not None and sum_view.ok),
        }
        if sum_view is not None and bool(sum_view.ok):
            setup.apply(
                rig.skel,
                est,
                True,
                False,
                lambda: rig.mgr.onMountingReset(),
                lambda: None,
            )
            fallback_stand_cm = float(sum_view.eyeHeightCm) + float(sum_view.estimatedFloorOffsetCm)
            ph_y_stand_cm = measure_slice_standing_hmd_cm(
                slimebin_path, 10.9, 87.8, 1, fallback_stand_cm
            )
            expected_floor_cm = (
                float(sum_view.estimatedFloorOffsetCm)
                if bool(sum_view.floorMismatchDetected)
                else 0.0
            )
            post = evaluate_post_apply_on_real_skeleton(rig, ph_y_stand_cm, expected_floor_cm)
            out["eye_height_cm"] = _round3(float(sum_view.eyeHeightCm))
            out["estimated_full_height_cm"] = _round3(float(sum_view.estimatedFullHeightCm))
            out["mounting_applied"] = int(sum_view.mountingAppliedCount)
            out["mounting_total"] = int(sum_view.mountingTotalCount)
            out["strap_warm_ready"] = int(sum_view.strapWarmStartReadyCount)
            out["strap_warm_total"] = int(sum_view.strapWarmStartTotalCount)
            out["post_est_n_green"] = int(est.nGreenEdges())
            out.update(post)
        else:
            out["error"] = view.errorMessage
        return out
    finally:
        rig.mgr.shutdown()


# ---------------------------------------------------------------------------
# Summary statistics (L5415-5453)
# ---------------------------------------------------------------------------


def summarize_double_list(vals: Sequence[float]) -> dict[str, Any]:
    """Exact mirror of ``EtalonReplayRunner.summarizeDoubleList`` (L5415-5453)."""
    n = len(vals)
    if n == 0:
        return {
            "n": 0,
            "mu": None,
            "sigma": None,
            "p95": None,
            "max": None,
            "cv_pct": None,
        }
    arr = np.asarray(vals, dtype=np.float64)
    mu = float(np.mean(arr))
    sd = float(np.sqrt(np.mean((arr - mu) ** 2)))
    abs_sorted = np.sort(np.abs(arr))
    idx95 = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "n": n,
        "mu": _round3(mu),
        "sigma": _round3(sd),
        "p95": _round3(float(abs_sorted[idx95])),
        "max": _round3(float(abs_sorted[-1])),
        "cv_pct": _round3(100.0 * sd / abs(mu)) if abs(mu) > 1e-6 else 0.0,
    }


# ---------------------------------------------------------------------------
# Hardware-aware worker count, BLAS pinning, & zombie / RSS hygiene
# ---------------------------------------------------------------------------


def default_worker_count() -> int:
    """Compute default worker count obeying core & >= 6 GB RAM headroom.

    - Windows: ``min(15, max(1, phys_cores - 1))``
    - Linux / DGX Spark (20-core GB10): ``min(18, max(1, phys_cores - 2))``
    - Also caps dynamically if available RAM would drop below 6 GB headroom.
    """
    phys_cores: Optional[int] = None
    if psutil is not None:
        try:
            phys_cores = psutil.cpu_count(logical=False)
        except Exception:
            phys_cores = None
    if phys_cores is None or phys_cores < 1:
        logical = os.cpu_count() or 4
        phys_cores = max(1, logical // 2) if sys.platform == "win32" else max(1, logical)

    if sys.platform == "win32":
        w = min(15, max(1, phys_cores - 1))
    else:
        w = min(18, max(1, phys_cores - 2))

    # Enforce >= 6 GB RAM headroom assuming ~0.40 GB peak per worker process
    if psutil is not None:
        try:
            avail_gb = psutil.virtual_memory().available / (1024.0 ** 3)
            headroom_gb = avail_gb - 6.0
            if headroom_gb <= 0.4:
                return 1
            mem_cap = max(1, int(headroom_gb / 0.40))
            w = min(w, mem_cap)
        except Exception:
            pass
    return max(1, int(w))


def _worker_init() -> None:
    """Pin single-thread BLAS/OpenMP in spawned worker processes BEFORE heavy calls."""
    _pin_single_thread_blas()

    # On Linux ARM64 20-core GB10 (DGX Spark), reserve cores 0 and 10 for OS/host
    if (
        sys.platform.startswith("linux")
        and platform.machine().lower() in ("aarch64", "arm64")
        and (os.cpu_count() or 0) == 20
        and hasattr(os, "sched_setaffinity")
    ):
        try:
            allowed = set(range(20)) - {0, 10}
            os.sched_setaffinity(0, allowed)
        except Exception:
            pass


def verify_no_zombie_children() -> int:
    """Return number of live child processes still attached to this PID (0 expected)."""
    if psutil is None:
        return 0
    try:
        return len(psutil.Process(os.getpid()).children(recursive=True))
    except Exception:
        return 0


def _exec_calib_task(task: tuple[Any, ...]) -> tuple[str, int, str, Any, float]:
    """Top-level picklable worker dispatch function for ProcessPoolExecutor."""
    kind: str = task[0]
    order_idx: int = int(task[1])
    task_label: str = str(task[2])
    payload = task[3]

    t0 = time.perf_counter()
    try:
        if kind == "real":
            slimebin_str, spec = payload
            res = run_real_calib_slice(slimebin_str, spec)
        elif kind == "synth" or kind == "arm":
            (
                label,
                truth_offsets_items,
                y_floor_shift_m,
                optical_zero_offset,
                hands_have_rot,
                noisy_hand_rot,
                max_elbow_deg,
                true_eye_m,
            ) = payload
            truth_map = {SkeletonConfigOffsets(k_val): float(v) for k_val, v in truth_offsets_items}
            res = run_synth_stature_and_floor_case(
                label,
                truth_map,
                y_floor_shift_m,
                optical_zero_offset,
                hands_have_rot,
                noisy_hand_rot,
                max_elbow_deg,
                true_eye_m,
            )
        elif kind == "mount":
            res = eval_continuous_mount_120851(payload)
        elif kind == "ftsetup":
            res = eval_first_time_setup_044516(payload)
        else:
            raise ValueError(f"Unknown calib_eval task kind: {kind!r}")
    finally:
        gc.collect()
    dt_s = time.perf_counter() - t0
    return (kind, order_idx, task_label, res, dt_s)


def _encode_offsets(offsets: Mapping[SkeletonConfigOffsets, float]) -> tuple[tuple[Any, float], ...]:
    return tuple((k.value, float(v)) for k, v in offsets.items())


# ---------------------------------------------------------------------------
# Isolated RSS / heap retention check (Python mirror of --heap-ballast-check)
# ---------------------------------------------------------------------------


def _run_rss_leak_child_body() -> None:
    """Child process workload mirroring ``EtalonReplayRunner.runHeapBallastChild`` (L5695-5808)."""
    _worker_init()
    # Reference canonical BlindTrackerAutoId and IkCaptureBuffer so module graph is exercised
    _ = (BlindTrackerAutoId, IkCaptureBuffer)

    ballast_bytes = 45 * 1024 * 1024
    ballast = bytearray(b"\x5a") * ballast_bytes

    proc = psutil.Process(os.getpid()) if psutil is not None else None
    tracemalloc.start()
    gc.collect()
    time.sleep(0.05)
    base_py_cur, _ = tracemalloc.get_traced_memory()
    base_rss = proc.memory_info().rss if proc is not None else 0
    print(
        f"RssChild ballast={len(ballast) / (1024.0 * 1024.0):.2f} MB "
        f"baseRss={base_rss / (1024.0 * 1024.0):.2f} MB",
        flush=True,
    )

    true_offsets = scale_offsets_map(raw_default_offsets(), 1.78)
    rig = create_calib_rig(raw_default_offsets(), True, True, False, with_otpe=True)
    try:
        setup = FirstTimeSetupCalibrator()
        setup.start(rig.skel)

        half_horiz = _euler_yzx_to_xyzw(180.0, 0.0, 0.0)
        l_th = true_offsets[SkeletonConfigOffsets.UPPER_LEG]
        l_sn = true_offsets[SkeletonConfigOffsets.LOWER_LEG]
        l_ua = true_offsets[SkeletonConfigOffsets.UPPER_ARM]
        l_la = true_offsets[SkeletonConfigOffsets.LOWER_ARM]
        l_spine = (
            true_offsets[SkeletonConfigOffsets.UPPER_CHEST]
            + true_offsets[SkeletonConfigOffsets.CHEST]
            + true_offsets[SkeletonConfigOffsets.WAIST]
            + true_offsets[SkeletonConfigOffsets.HIP]
        )
        l_nk = true_offsets[SkeletonConfigOffsets.NECK]
        h_ank = 0.04

        n_frames = 14_580  # 90 s @ 162 Hz
        dt_s = 1.0 / 162.0
        dt_ns = int(math.floor(dt_s * 1e9 + 0.5))
        t0_ns = 1_000_000_000
        two_pi = 2.0 * math.pi

        for i in range(n_frames):
            t = i * dt_s
            now_ns = t0_ns + i * dt_ns
            body_yaw = 110.0 * math.sin(0.85 * (t - 45.0)) if t > 45.0 else 0.0
            h_yaw = 42.0 * math.sin(two_pi * (t - 3.5) / 6.0) if 3.5 <= t <= 9.5 else 0.0
            ch_p = -48.0 * abs(math.sin(math.pi * (t - 10.0) / 4.0)) if 10.0 <= t <= 30.0 else 0.0
            th_p = 55.0 * abs(math.sin(math.pi * (t - 10.0) / 4.0)) if 10.0 <= t <= 22.0 else 0.0
            sh_p = -25.0 * abs(math.sin(math.pi * (t - 10.0) / 4.0)) if 10.0 <= t <= 22.0 else 0.0
            ch_r = 20.0 * math.sin(math.pi * (t - 22.0) / 4.0) if 22.0 <= t <= 30.0 else 0.0
            elb = 105.0 * (0.5 - 0.5 * math.cos(2.0 * (t - 30.0))) if 30.0 <= t <= 45.0 else 20.0

            q_h = _euler_yzx_to_xyzw(body_yaw + h_yaw, 0.35 * ch_p, 0.0)
            q_ch = _euler_yzx_to_xyzw(body_yaw, ch_p, ch_r)
            q_wa = _euler_yzx_to_xyzw(body_yaw, 0.7 * ch_p, 0.7 * ch_r)
            q_hp = _euler_yzx_to_xyzw(body_yaw, 0.4 * ch_p, 0.4 * ch_r)
            q_th = _euler_yzx_to_xyzw(body_yaw, th_p, 0.0)
            q_sh = _euler_yzx_to_xyzw(body_yaw, sh_p, 0.0)
            ua_p = 35.0 * math.sin(t)
            q_ua = _euler_yzx_to_xyzw(body_yaw, ua_p, -35.0)
            q_la = _euler_yzx_to_xyzw(body_yaw, ua_p + elb, -35.0)

            s0 = _quat_rotate_vec_xyzw(q_sh, 0.0, l_sn - h_ank, 0.0)
            s1 = _quat_rotate_vec_xyzw(q_th, 0.0, l_th, 0.0)
            ch_rad = math.radians(ch_p)
            p_nk_y = h_ank + s0[1] + s1[1] + l_spine * math.cos(ch_rad)
            p_nk_z = s0[2] + s1[2] + l_spine * math.sin(ch_rad)
            _set_tracker_pose(
                rig.head, 0.0, p_nk_y + l_nk, p_nk_z, q_h[3], q_h[0], q_h[1], q_h[2], True, 0.0, now_ns
            )

            ua_v = _quat_rotate_vec_xyzw(q_ua, 0.0, -l_ua, 0.0)
            la_v = _quat_rotate_vec_xyzw(q_la, 0.0, -l_la, 0.0)
            q_ctrl = _quat_mul_xyzw(q_la, half_horiz)
            off_w = _quat_rotate_vec_xyzw(q_ctrl, 0.0, 0.035, -0.13)
            assert rig.l_hand is not None and rig.r_hand is not None
            _set_tracker_pose(
                rig.l_hand,
                -0.18 + ua_v[0] + la_v[0] - off_w[0],
                p_nk_y - 0.08 + ua_v[1] + la_v[1] - off_w[1],
                p_nk_z + ua_v[2] + la_v[2] - off_w[2],
                q_ctrl[3],
                q_ctrl[0],
                q_ctrl[1],
                q_ctrl[2],
                True,
                0.0,
                now_ns,
            )
            _set_tracker_pose(
                rig.r_hand,
                0.18 + ua_v[0] + la_v[0] - off_w[0],
                p_nk_y - 0.08 + ua_v[1] + la_v[1] - off_w[1],
                p_nk_z + ua_v[2] + la_v[2] - off_w[2],
                q_ctrl[3],
                q_ctrl[0],
                q_ctrl[1],
                q_ctrl[2],
                True,
                0.0,
                now_ns,
            )

            qs = (q_hp, q_wa, q_ch, q_th, q_th, q_sh, q_sh, q_ua, q_ua)
            for k in range(N_IMUS):
                _set_imu_tracker(
                    rig.imus[k], qs[k][3], qs[k][0], qs[k][1], qs[k][2], 0.0, 0.0, 0.0, True, 0.0, now_ns
                )
            setup.captureTickFromSkeleton(rig.skel, now_ns)

        est = rig.mgr.getTrackerPositionEstimator()
        est.setActiveTopology(True, True, True)
        sv = setup.stopAndSolve(rig.skel, est)
        if sv.summary is None or not bool(sv.summary.ok):
            raise RuntimeError(f"RSS child FirstTimeSetup solve failed: {sv.errorMessage}")
        setup.apply(
            rig.skel,
            est,
            True,
            True,
            lambda: est.onMountingOrFullReset(rig.skel),
            lambda: None,
        )
    finally:
        rig.mgr.shutdown()

    del rig, setup, sv, est
    gc.collect()
    time.sleep(0.06)

    after_py_cur, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    after_rss = proc.memory_info().rss if proc is not None else 0
    py_delta_mb = (after_py_cur - base_py_cur) / (1024.0 * 1024.0)
    peak_py_mb = peak_py / (1024.0 * 1024.0)
    rss_delta_mb = (after_rss - base_rss) / (1024.0 * 1024.0) if proc is not None else 0.0
    zombies = verify_no_zombie_children()

    print(
        f"RssChild pyHeapDelta={py_delta_mb:.2f} MB (< 6.0 MB) "
        f"peakPy={peak_py_mb:.2f} MB rssDelta={rss_delta_mb:.2f} MB "
        f"zombies={zombies} ballastByte={ballast[0]}",
        flush=True,
    )
    if py_delta_mb >= 6.0:
        raise RuntimeError(f"Retained Python heap delta too high: {py_delta_mb:.2f} MB")
    if zombies != 0:
        raise RuntimeError(f"Zombie child processes left alive: {zombies}")
    print("ALL_RSS_LEAK_CHECK_STAGES_PASSED", flush=True)


def run_rss_leak_check(timeout_s: float = 180.0) -> dict[str, Any]:
    """Run isolated child-process RSS / heap retention check (mirror of ``--heap-ballast-check``)."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"

    cmd = [sys.executable, "-m", "shark_py.io.calib_eval", "--rss-check-child"]
    timed_out = False
    rc = -1
    out_str = ""
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        rc = int(proc.returncode)
        out_str = proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        raw = exc.stdout or b""
        out_str = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)

    oom = ("MemoryError" in out_str) or ("OutOfMemoryError" in out_str)
    passed = (not timed_out) and (rc == 0) and (not oom) and ("ALL_RSS_LEAK_CHECK_STAGES_PASSED" in out_str)
    tail = out_str[-1200:] if len(out_str) > 1200 else out_str
    return {
        "pass": passed,
        "exit_code": rc,
        "timed_out": timed_out,
        "oom_detected": oom,
        "output_tail": tail,
    }


# ---------------------------------------------------------------------------
# Full calibration evaluation orchestrator (L5455-5657)
# ---------------------------------------------------------------------------


def run_calib_eval(
    sessions_dir: str | Path,
    *,
    workers: Optional[int] = None,
    parallel: bool = True,
    rss_check: bool = False,
) -> dict[str, Any]:
    """Run the full 1-to-1 ``--calib-eval`` suite and return the baseline-matching dict + ``timing_s``.

    Args:
        sessions_dir: Directory containing ``rec_*.slimebin`` capture recordings.
        workers: Max worker processes when ``parallel=True`` (defaults to ``default_worker_count()``).
        parallel: When True (default), executes independent slices/cases across a bounded
            ``ProcessPoolExecutor`` with single-thread BLAS pinning and deterministic ordering.
        rss_check: When True, runs the isolated subprocess RSS/heap retention check.
    """
    t0_total = time.perf_counter()
    sdir = Path(sessions_dir)
    n_workers = 1 if not parallel else max(1, int(workers) if workers is not None else default_worker_count())

    # Build deterministic task list across all independent phases
    # Priority hints schedule longest real slices first (LPT) to minimize makespan
    # while preserving exact index-ordered output arrays.
    real_present: list[tuple[int, CalibSliceSpec, Path]] = []
    for idx, sp in enumerate(CALIB_SLICE_SPECS):
        p = sdir / sp.file_name
        if p.is_file():
            real_present.append((idx, sp, p))

    # Synthetic 15-case grid (5 statures x 3 floor shifts)
    synth_specs: list[tuple[int, str, dict[SkeletonConfigOffsets, float], float, float]] = []
    base_def = raw_default_offsets()
    s_idx = 0
    for eye_m in SYNTH_STATURES_M:
        truth = scale_offsets_map(base_def, eye_m)
        truth[SkeletonConfigOffsets.UPPER_ARM] = 0.31 * (eye_m / 1.60)
        truth[SkeletonConfigOffsets.LOWER_ARM] = 0.28 * (eye_m / 1.60)
        for y_f in SYNTH_FLOOR_SHIFTS_M:
            lbl = f"synth_{eye_m:.3f}m_f{y_f:+.2f}"
            synth_specs.append((s_idx, lbl, dict(truth), y_f, eye_m))
            s_idx += 1

    # Arm ctrl vs optical (4 cases)
    arm_truth = raw_default_offsets()
    arm_truth[SkeletonConfigOffsets.UPPER_ARM] = 0.32
    arm_truth[SkeletonConfigOffsets.LOWER_ARM] = 0.27
    arm_specs: list[tuple[int, str, bool, bool, bool, float]] = [
        (0, "arm_ctrl", False, True, False, 115.0),
        (1, "arm_opt_norot", True, False, False, 115.0),
        (2, "arm_opt_smooth", True, True, False, 115.0),
        (3, "arm_shallow_50deg", False, True, False, 50.0),
    ]

    p120851 = sdir / "rec_2026-11-28_120851.slimebin"
    p044516 = sdir / "rec_2026-11-29_044516.slimebin"

    tasks: list[tuple[float, tuple[Any, ...]]] = []
    for order_i, sp, p in real_present:
        weight = (sp.t_end_s - sp.t_start_s) * (4.0 if sp.stride == 1 else 1.0)
        tasks.append((weight, ("real", order_i, f"real:{sp.label}", (str(p), sp))))
    if p044516.is_file():
        tasks.append((320.0, ("ftsetup", 0, "ftsetup:044516_ftsetup", str(p044516))))
    if p120851.is_file():
        tasks.append((120.0, ("mount", 0, "mount:120851_mount", str(p120851))))
    for order_i, lbl, truth, y_f, eye_m in synth_specs:
        tasks.append(
            (
                30.0,
                (
                    "synth",
                    order_i,
                    f"synth:{lbl}",
                    (lbl, _encode_offsets(truth), y_f, False, True, False, 115.0, eye_m),
                ),
            )
        )
    arm_enc = _encode_offsets(arm_truth)
    for order_i, lbl, opt_zero, has_rot, noisy_rot, max_elb in arm_specs:
        tasks.append(
            (
                30.0,
                (
                    "arm",
                    order_i,
                    f"arm:{lbl}",
                    (lbl, arm_enc, 0.0, opt_zero, has_rot, noisy_rot, max_elb, DEFAULT_HEIGHT_M),
                ),
            )
        )

    real_results_by_idx: dict[int, dict[str, Any]] = {}
    synth_results_by_idx: dict[int, dict[str, Any]] = {}
    arm_results_by_idx: dict[int, dict[str, Any]] = {}
    mount_120851: Optional[dict[str, Any]] = None
    fts_044516: Optional[dict[str, Any]] = None

    per_task_s: dict[str, float] = {}
    phase_sum_s: dict[str, float] = {
        "real": 0.0,
        "synth": 0.0,
        "arm": 0.0,
        "mount": 0.0,
        "ftsetup": 0.0,
    }
    phase_first_end_t: dict[str, float] = {}
    phase_start_t = time.perf_counter()

    def _record_result(kind: str, order_i: int, task_label: str, res: Any, dt_s: float) -> None:
        nonlocal mount_120851, fts_044516
        per_task_s[task_label] = _round3(dt_s)
        phase_sum_s[kind] += dt_s
        phase_first_end_t[kind] = time.perf_counter()
        if kind == "real":
            real_results_by_idx[order_i] = res
        elif kind == "synth":
            synth_results_by_idx[order_i] = res
        elif kind == "arm":
            arm_results_by_idx[order_i] = res
        elif kind == "mount":
            mount_120851 = res
        elif kind == "ftsetup":
            fts_044516 = res

    if parallel and n_workers > 1 and len(tasks) > 1:
        # LPT scheduling: submit heaviest tasks first to minimize parallel tail
        ordered_tasks = [t[1] for t in sorted(tasks, key=lambda kv: kv[0], reverse=True)]
        mp_ctx = multiprocessing.get_context("spawn")
        pool_kwargs: dict[str, Any] = {
            "max_workers": min(n_workers, len(ordered_tasks)),
            "mp_context": mp_ctx,
            "initializer": _worker_init,
        }
        if "max_tasks_per_child" in inspect.signature(ProcessPoolExecutor).parameters:
            pool_kwargs["max_tasks_per_child"] = 1

        try:
            with ProcessPoolExecutor(**pool_kwargs) as ex:
                futs = [ex.submit(_exec_calib_task, task) for task in ordered_tasks]
                for fut in as_completed(futs):
                    kind, order_i, task_label, res, dt_s = fut.result()
                    _record_result(kind, order_i, task_label, res, dt_s)
        finally:
            gc.collect()
    else:
        _worker_init()
        try:
            for _, task in tasks:
                kind, order_i, task_label, res, dt_s = _exec_calib_task(task)
                _record_result(kind, order_i, task_label, res, dt_s)
        finally:
            gc.collect()

    # 1. Assemble real slices in exact CALIB_SLICE_SPECS order
    real_slices_out: list[dict[str, Any]] = []
    real_ok_match = 0
    real_false_accepts = 0
    real_false_rejects = 0
    clean_bones_by_key: dict[str, list[float]] = {ck: [] for ck in CLEAN_REPEATABILITY_KEYS}

    for order_i, sp, _ in real_present:
        r = real_results_by_idx[order_i]
        real_slices_out.append(r)
        ok = bool(r.get("ok"))
        if sp.expect_ok:
            if ok:
                real_ok_match += 1
            else:
                real_false_rejects += 1
        else:
            if not ok:
                real_ok_match += 1
            else:
                real_false_accepts += 1
        if sp.clean_repeatability_group and ok:
            bm = r.get("bones_cm")
            if isinstance(bm, dict):
                for ck in CLEAN_REPEATABILITY_KEYS:
                    if ck == "eye_height":
                        clean_bones_by_key[ck].append(float(r["eye_height_cm"]))
                    elif ck == "foot_y":
                        clean_bones_by_key[ck].append(float(r["foot_y_cm"]))
                    elif isinstance(bm.get(ck), (int, float)):
                        clean_bones_by_key[ck].append(float(bm[ck]))

    repeatability_summary: dict[str, Any] = {}
    max_cv_pct = 0.0
    sum_cv_pct = 0.0
    cv_count = 0
    for ck in CLEAN_REPEATABILITY_KEYS:
        st = summarize_double_list(clean_bones_by_key[ck])
        repeatability_summary[ck] = st
        if ck != "foot_y" and isinstance(st.get("cv_pct"), (int, float)):
            cv = float(st["cv_pct"])
            if cv > max_cv_pct:
                max_cv_pct = cv
            sum_cv_pct += cv
            cv_count += 1

    # 2. Assemble synthetic 15-case grid in exact deterministic order
    synth_cases: list[dict[str, Any]] = []
    synth_errs_by_bone: dict[str, list[float]] = {sk: [] for sk in SYNTH_BONE_ERR_KEYS}
    synth_closure_errs: list[float] = []
    synth_pass = 0

    for order_i in range(len(synth_specs)):
        c = synth_results_by_idx[order_i]
        synth_cases.append(c)
        if bool(c.get("ok")):
            synth_pass += 1
            if isinstance(c.get("floor_closure_err_cm"), (int, float)):
                synth_closure_errs.append(float(c["floor_closure_err_cm"]))
            be = c.get("bone_err_cm")
            if isinstance(be, dict):
                for sk in SYNTH_BONE_ERR_KEYS:
                    if sk in be and isinstance(be[sk], (int, float)):
                        synth_errs_by_bone[sk].append(float(be[sk]))

    synth_bone_stats: dict[str, Any] = {
        sk: summarize_double_list(synth_errs_by_bone[sk]) for sk in SYNTH_BONE_ERR_KEYS
    }

    # 3. Assemble arm_ctrl_vs_optical summary
    arm_ctrl = arm_results_by_idx[0]
    arm_opt_norot = arm_results_by_idx[1]
    arm_opt_smooth = arm_results_by_idx[2]
    arm_shallow = arm_results_by_idx[3]

    max_arm_jump_cm: Optional[float] = None
    if bool(arm_ctrl.get("arms_solved")) and bool(arm_opt_norot.get("arms_solved")):
        b_ctrl = arm_ctrl["bones_cm"]
        b_opt1 = arm_opt_norot["bones_cm"]
        du1 = abs(float(b_ctrl["upper_arm"]) - float(b_opt1["upper_arm"]))
        dl1 = abs(float(b_ctrl["lower_arm"]) - float(b_opt1["lower_arm"]))
        jump = max(du1, dl1)
        if bool(arm_opt_smooth.get("arms_solved")):
            b_opt2 = arm_opt_smooth["bones_cm"]
            du2 = abs(float(b_ctrl["upper_arm"]) - float(b_opt2["upper_arm"]))
            dl2 = abs(float(b_ctrl["lower_arm"]) - float(b_opt2["lower_arm"]))
            jump = max(jump, max(du2, dl2))
        max_arm_jump_cm = _round3(jump)

    arm_eval: dict[str, Any] = {
        "max_arm_jump_cm": max_arm_jump_cm,
        "shallow_rejected": (arm_shallow.get("arms_solved") is False),
        "ctrl": arm_ctrl,
        "opt_norot": arm_opt_norot,
        "opt_smooth": arm_opt_smooth,
    }

    # 4. Optional isolated RSS/heap retention check
    rss_res: Optional[dict[str, Any]] = None
    rss_pass: Optional[bool] = None
    t_rss_s = 0.0
    if rss_check:
        t_rss0 = time.perf_counter()
        rss_res = run_rss_leak_check()
        t_rss_s = time.perf_counter() - t_rss0
        rss_pass = bool(rss_res.get("pass"))

    total_s = time.perf_counter() - t0_total

    # Ordered per_task_s for clean deterministic JSON output
    ordered_per_task_s: dict[str, float] = {}
    for _, sp, _ in real_present:
        k = f"real:{sp.label}"
        if k in per_task_s:
            ordered_per_task_s[k] = per_task_s[k]
    for _, lbl, _, _, _ in synth_specs:
        k = f"synth:{lbl}"
        if k in per_task_s:
            ordered_per_task_s[k] = per_task_s[k]
    for _, lbl, _, _, _, _ in arm_specs:
        k = f"arm:{lbl}"
        if k in per_task_s:
            ordered_per_task_s[k] = per_task_s[k]
    if "mount:120851_mount" in per_task_s:
        ordered_per_task_s["mount:120851_mount"] = per_task_s["mount:120851_mount"]
    if "ftsetup:044516_ftsetup" in per_task_s:
        ordered_per_task_s["ftsetup:044516_ftsetup"] = per_task_s["ftsetup:044516_ftsetup"]

    timing_s: dict[str, Any] = {
        "real_slices_s": _round3(phase_sum_s["real"]),
        "synth_cases_s": _round3(phase_sum_s["synth"]),
        "arm_ctrl_vs_optical_s": _round3(phase_sum_s["arm"]),
        "continuous_mount_120851_s": _round3(phase_sum_s["mount"]),
        "first_time_setup_044516_s": _round3(phase_sum_s["ftsetup"]),
        "rss_check_s": _round3(t_rss_s),
        "wall_pool_s": _round3(max(phase_first_end_t.values(), default=phase_start_t) - phase_start_t),
        "total_s": _round3(total_s),
        "parallel": bool(parallel and n_workers > 1),
        "workers": n_workers,
        "zombie_children": verify_no_zombie_children(),
        "per_task_s": ordered_per_task_s,
    }

    return {
        "schema_version": 1,
        "elapsed_s": _round2(total_s),
        "n_real_slices_total": len(real_slices_out),
        "n_real_slices_ok": real_ok_match,
        "real_false_accepts": real_false_accepts,
        "real_false_rejects": real_false_rejects,
        "clean_repeatability": repeatability_summary,
        "cv_prop_max_pct": _round3(max_cv_pct) if cv_count > 0 else None,
        "cv_prop_mean_pct": _round3(sum_cv_pct / cv_count) if cv_count > 0 else None,
        "n_synth_statures": len(synth_cases),
        "n_synth_pass": synth_pass,
        "synth_bone_err_cm": synth_bone_stats,
        "synth_foot_closure_cm": summarize_double_list(synth_closure_errs),
        "arm_ctrl_vs_optical": arm_eval,
        "continuous_mount_120851": mount_120851,
        "first_time_setup_044516": fts_044516,
        "heap_ballast_check": rss_res,
        "heap_ballast_pass": rss_pass,
        "real_slices": real_slices_out,
        "synth_cases": synth_cases,
        "timing_s": timing_s,
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m shark_py.io.calib_eval",
        description="SHARK Python calibration evaluation harness (1-to-1 mirror of EtalonReplayRunner --calib-eval).",
    )
    p.add_argument(
        "--sessions-dir",
        type=str,
        default=os.environ.get("SHARK_SESSIONS_DIR", ""),
        help="Directory containing rec_*.slimebin capture recordings (or set SHARK_SESSIONS_DIR).",
    )
    p.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional path to write the JSON evaluation report.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Max worker processes for parallel execution (default: hardware-headroom auto).",
    )
    p.add_argument(
        "--no-parallel",
        action="store_true",
        help="Disable ProcessPoolExecutor and run all slices/cases sequentially in-process.",
    )
    p.add_argument(
        "--rss-check",
        action="store_true",
        help="Run isolated subprocess 45 MB ballast + 90 s FirstTimeSetup RSS/heap retention check.",
    )
    p.add_argument(
        "--rss-check-child",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--indent",
        type=int,
        default=None,
        help="Optional JSON indentation (default: compact single-line matching baseline JSON).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.rss_check_child:
        _run_rss_leak_child_body()
        return 0

    if not args.sessions_dir:
        parser.error("--sessions-dir is required (or set SHARK_SESSIONS_DIR)")

    report = run_calib_eval(
        args.sessions_dir,
        workers=args.workers,
        parallel=not bool(args.no_parallel),
        rss_check=bool(args.rss_check),
    )

    payload = json.dumps(
        report,
        indent=args.indent,
        separators=(",", ":") if args.indent is None else (",", ": "),
        allow_nan=False,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="ascii")
        t_info = report["timing_s"]
        print(
            f"calib_eval: real={report['n_real_slices_ok']}/{report['n_real_slices_total']} "
            f"(FA={report['real_false_accepts']} FR={report['real_false_rejects']}), "
            f"synth={report['n_synth_pass']}/{report['n_synth_statures']}, "
            f"cv_max={report['cv_prop_max_pct']}%, "
            f"total={t_info['total_s']}s (workers={t_info['workers']}, "
            f"zombies={t_info['zombie_children']}) -> {out_path}",
            flush=True,
        )
    else:
        print(payload, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
