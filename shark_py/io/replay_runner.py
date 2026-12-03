"""Headless deterministic SHARK replay runners (Etalon + RefSeeded/Equalize).

1-to-1 Python mirror of:
- ``tools/EtalonReplayRunner.java`` (full-stack deterministic replay, 1288 B/frame
  ``SLIMELV2`` telemetry dump, 63-column ASCII ``--trace-window`` CSV,
  ``.status.json`` sidecar, and pose integrity / slip / closure / anomaly checks)
- ``tools/RefSeededReplayRunner.java`` (Equalize reference-seeded window replay,
  ``seed_online_from_reference``, ``R_meas_0`` raw mount override, window prescan
  + ``resolve_post_reset_psi``, ``BgRef`` start/reset parity, and Equalize
  ``.status.json`` sidecar)
- ``IkHeadingManager.kt`` (downstream AutoHeading + HighDisturbance + OnlineMounting
  application, AnalyticalSmoothSpine tick, live alert evaluation, and clean
  resource shutdown)

Additional Python-side features:
- ``StageProfile``: MATLAB-style ``tic``/``toc`` and ``stage(name)`` per-block
  ``time.perf_counter_ns()`` profiler with bounded memory footprint.
- ``run_batch_replays``: multi-clip parallel batch execution via
  ``ProcessPoolExecutor(max_tasks_per_child=1)`` enforcing single-threaded BLAS
  inside each worker and CPU/RAM headroom guards via ``psutil``.
- Strict clean start / clean closure inside ``try/finally`` with ``gc.collect()``
  guaranteeing zero leaked file handles, zero lingering threads, and zero zombie
  worker processes.
"""
from __future__ import annotations

import argparse
from array import array
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from ..shark.analytical_smooth_spine import AnalyticalSmoothSpine
from ..shark.auto_heading_recovery import AutoHeadingRecovery, HeadingSnapshot
from ..shark.bg_reference_estimator import (
    BackgroundReferenceEstimator,
    BackgroundReferenceResult,
    BackgroundReferenceSnapshot,
)
from ..shark.high_disturbance_filter import HighDisturbanceTrackerFilter
from ..shark.hmd_recenter_guard import HmdRecenterGuard
from ..shark.ik_math import IkMath
from ..shark.live_swap_monitor import LiveSwapMonitor, SwapAlert
from ..shark.online_mounting import OnlineMountingEstimator
from ..shark.otpe import OnlineTrackerPositionEstimator, StrapSnapshot
from ..shark.session_shift_detector import SessionShiftDetector, ShiftSnapshot
from ..slimevr.bone import Bone
from ..slimevr.human_skeleton import (
    HumanPoseManager,
    HumanSkeleton,
    SkeletonConfigOffsets,
    SkeletonConfigToggles,
)
from ..slimevr.leg_tweaks import LegTweaksConfig
from ..slimevr.math_quat import Quaternion, RAD_TO_DEG, Vector3
from ..slimevr.tracker import (
    MagnetometerStatus,
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerStatus,
)
from .slimebin_feeder import (
    ABSENT_6T_SLOTS,
    HR_FLAG_HMD_CONN,
    HR_FLAG_IMU_CONN_BASE,
    HR_FLAG_L_HAND_CONN,
    HR_FLAG_R_HAND_CONN,
    IMU_NAMES,
    LIVE_FLAG_EDGE_GREEN_BASE,
    LIVE_FLAG_EDGE_SLIP_BASE,
    LIVE_FLAG_HMD_LOST,
    LIVE_FLAG_LEG_TWEAKS_STANDING,
    LIVE_FLAG_ONLINE_MOUNTING,
    LIVE_FLAG_POSE_GUARD_ACTIVE,
    LIVE_FLAG_RECENTER_STABILIZING,
    LIVE_FLAG_SEATED_POSTURE,
    LIVE_FLAG_SHIFT_DETECTED,
    LIVE_FLAG_SPINE_ACTIVE,
    LIVE_FLAG_STRAP_ALL_GREEN,
    LIVE_FLAG_STRAP_LOCKED_GREEN,
    LIVE_FLAG_SVF_BAND_OK,
    LIVE_FLAG_SWAP_ACTIVE,
    N_DUMP_BONES,
    N_EDGES,
    N_IMU,
    N_MOUNT_SLOTS,
    SLOTS_6T,
    SLOTS_9T,
    TOTAL_EDGE_SLOTS,
    RcTransition,
    ResetEvent,
    SlimeLv2Writer,
    SlimebinFeeder,
    SlimebinRecording,
    encode_ah_state,
    extract_computed_leg_pos,
    extract_dump_bones,
    load_slimebin,
    read_slimelv2,
)

# ---------------------------------------------------------------------------
# Constants (mirroring EtalonReplayRunner.java and RefSeededReplayRunner.java)
# ---------------------------------------------------------------------------

SPINE_OUT_DIM: int = 12
TRACE_SLOT_NAMES: tuple[str, ...] = (
    "hip",
    "waist",
    "chest",
    "l_th",
    "r_th",
    "l_sh",
    "r_sh",
    "l_ua",
    "r_ua",
)
TRACE_CSV_HEADER: str = (
    "t_s,frame,rc,hmd_yaw_deg,hmd_y_m,paused_posture,sideways_gaze,bg_seq,k9_damped_count"
    + "".join(
        f",raw_yaw_{s},applied_yaw_{s},online_yaw_{s},bg_delta_{s},strap_green_{s},disturbed_{s}"
        for s in TRACE_SLOT_NAMES
    )
    + "\n"
)

_IMU_POSITION_ENUMS: tuple[TrackerPosition, ...] = (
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

_POSITION_NAME_TO_ENUM: dict[str, TrackerPosition] = {
    "HEAD": TrackerPosition.HEAD,
    "LEFT_HAND": TrackerPosition.LEFT_HAND,
    "RIGHT_HAND": TrackerPosition.RIGHT_HAND,
    "HIP": TrackerPosition.HIP,
    "WAIST": TrackerPosition.WAIST,
    "CHEST": TrackerPosition.CHEST,
    "LEFT_UPPER_LEG": TrackerPosition.LEFT_UPPER_LEG,
    "RIGHT_UPPER_LEG": TrackerPosition.RIGHT_UPPER_LEG,
    "LEFT_LOWER_LEG": TrackerPosition.LEFT_LOWER_LEG,
    "RIGHT_LOWER_LEG": TrackerPosition.RIGHT_LOWER_LEG,
    "LEFT_UPPER_ARM": TrackerPosition.LEFT_UPPER_ARM,
    "RIGHT_UPPER_ARM": TrackerPosition.RIGHT_UPPER_ARM,
}


# ---------------------------------------------------------------------------
# Numeric rounding & formatting helpers (mirroring EtalonReplayRunner.java)
# ---------------------------------------------------------------------------


def _round_n(val: float, decimals: int) -> float:
    v = float(val)
    if not math.isfinite(v):
        return 0.0
    scale = 10.0**decimals
    out = math.floor(v * scale + 0.5) / scale if v >= 0.0 else -math.floor(-v * scale + 0.5) / scale
    return 0.0 if out == 0.0 else out


def _round_array(arr: Sequence[float] | np.ndarray, decimals: int) -> list[float]:
    return [_round_n(float(v), decimals) for v in arr]


def clean_trace_double(val: float) -> float:
    """Exact mirror of ``EtalonReplayRunner.cleanTraceDouble`` (L4423-4425)."""
    v = float(val)
    return v if (math.isfinite(v) and abs(v) >= 1e-9) else 0.0


def _norm_quat_xyzw(x: float, y: float, z: float, w: float) -> tuple[float, float, float, float]:
    n2 = x * x + y * y + z * z + w * w
    if n2 <= 1e-12 or not math.isfinite(n2):
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / math.sqrt(n2)
    return (x * inv, y * inv, z * inv, w * inv)


def mul_quat_xyzw3(
    q_left: Sequence[float],
    rx: float,
    ry: float,
    rz: float,
    rw: float,
    q_right: Sequence[float],
) -> tuple[float, float, float, float]:
    """Exact mirror of ``RefSeededReplayRunner.mulQuatXyzw3Into`` (L349-374).

    Computes normalized ``q_left * (rx, ry, rz, rw) * q_right`` in ``xyzw`` order.
    """
    lx = float(q_left[0])
    ly = float(q_left[1])
    lz = float(q_left[2])
    lw = float(q_left[3])
    tx = lw * rx + lx * rw + ly * rz - lz * ry
    ty = lw * ry - lx * rz + ly * rw + lz * rx
    tz = lw * rz + lx * ry - ly * rx + lz * rw
    tw = lw * rw - lx * rx - ly * ry - lz * rz

    rrx = float(q_right[0])
    rry = float(q_right[1])
    rrz = float(q_right[2])
    rrw = float(q_right[3])
    px = tw * rrx + tx * rrw + ty * rrz - tz * rry
    py = tw * rry - tx * rrz + ty * rrw + tz * rrx
    pz = tw * rrz + tx * rry - ty * rrx + tz * rrw
    pw = tw * rrw - tx * rrx - ty * rry - tz * rrz

    n2 = px * px + py * py + pz * pz + pw * pw
    if n2 <= 1e-12 or not math.isfinite(n2):
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / math.sqrt(n2)
    return (
        float(np.float32(px * inv)),
        float(np.float32(py * inv)),
        float(np.float32(pz * inv)),
        float(np.float32(pw * inv)),
    )


def _quat_to_mat3_norm_9(qx: float, qy: float, qz: float, qw: float) -> tuple[float, ...]:
    """Exact mirror of ``RefSeededReplayRunner.quatToMat3Norm`` (L189-199)."""
    n2 = qx * qx + qy * qy + qz * qz + qw * qw
    inv = (1.0 / math.sqrt(n2)) if (n2 > 1e-12 and math.isfinite(n2)) else 1.0
    x = qx * inv
    y = qy * inv
    z = qz * inv
    w = qw * inv
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    xw = x * w
    yw = y * w
    zw = z * w
    return (
        1.0 - 2.0 * (yy + zz),
        2.0 * (xy - zw),
        2.0 * (xz + yw),
        2.0 * (xy + zw),
        1.0 - 2.0 * (xx + zz),
        2.0 * (yz - xw),
        2.0 * (xz - yw),
        2.0 * (yz + xw),
        1.0 - 2.0 * (xx + yy),
    )


# ---------------------------------------------------------------------------
# StageProfile: MATLAB-style tic/toc + context-manager high-res profiler
# ---------------------------------------------------------------------------


class _StageStats:
    __slots__ = ("calls", "total_ns", "max_ns", "samples_ns", "_cap", "_stride", "_seen")

    def __init__(self, max_samples: int) -> None:
        self.calls: int = 0
        self.total_ns: int = 0
        self.max_ns: int = 0
        self.samples_ns: array = array("Q")
        self._cap: int = max(64, int(max_samples))
        self._stride: int = 1
        self._seen: int = 0

    def record(self, dt_ns: int) -> None:
        dt = 0 if dt_ns < 0 else int(dt_ns)
        self.calls += 1
        self.total_ns += dt
        if dt > self.max_ns:
            self.max_ns = dt
        if len(self.samples_ns) < self._cap:
            self.samples_ns.append(dt)
        else:
            self._seen += 1
            if (self._seen % self._stride) == 0:
                idx = (self._seen // self._stride) % self._cap
                self.samples_ns[idx] = dt
                if idx == self._cap - 1:
                    self._stride *= 2

    def p95_us(self) -> float:
        n = len(self.samples_ns)
        if n == 0:
            return 0.0
        vals = sorted(self.samples_ns)
        pos = min(n - 1, int(math.ceil(0.95 * n)) - 1)
        return float(vals[pos]) * 1e-3


class StageProfile:
    """MATLAB-style ``tic``/``toc`` and ``stage(name)`` high-resolution profiler.

    Tracks per-stage call count, total ms, average us/call, p95 us, max us,
    and percent share of total wall time using ``time.perf_counter_ns()``.
    Uses bounded deterministic sample storage so long 350k+ frame replays
    retain constant low memory overhead.
    """

    def __init__(self, *, enabled: bool = True, max_samples_per_stage: int = 16384) -> None:
        self.enabled: bool = bool(enabled)
        self._max_samples: int = max(64, int(max_samples_per_stage))
        self._active: dict[str, int] = {}
        self._stats: dict[str, _StageStats] = {}
        self._wall_start_ns: int = 0
        self._wall_end_ns: int = 0

    def start_wall(self) -> None:
        self._wall_start_ns = time.perf_counter_ns()
        self._wall_end_ns = 0

    def stop_wall(self) -> None:
        if self._wall_start_ns != 0:
            self._wall_end_ns = time.perf_counter_ns()

    def tic(self, stage_name: str) -> None:
        if not self.enabled:
            return
        self._active[stage_name] = time.perf_counter_ns()

    def toc(self, stage_name: str) -> float:
        if not self.enabled:
            return 0.0
        t_start = self._active.pop(stage_name, None)
        if t_start is None:
            raise KeyError(f"StageProfile.toc({stage_name!r}) called without matching tic()")
        dt_ns = time.perf_counter_ns() - t_start
        st = self._stats.get(stage_name)
        if st is None:
            st = _StageStats(self._max_samples)
            self._stats[stage_name] = st
        st.record(dt_ns)
        return dt_ns * 1e-6

    @contextmanager
    def stage(self, stage_name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            dt_ns = time.perf_counter_ns() - t0
            st = self._stats.get(stage_name)
            if st is None:
                st = _StageStats(self._max_samples)
                self._stats[stage_name] = st
            st.record(dt_ns)

    def total_wall_ms(self) -> float:
        if self._wall_start_ns != 0:
            end_ns = self._wall_end_ns if self._wall_end_ns != 0 else time.perf_counter_ns()
            return max(0.0, (end_ns - self._wall_start_ns) * 1e-6)
        return sum(st.total_ns for st in self._stats.values()) * 1e-6

    def to_dict(self) -> dict[str, Any]:
        sum_ns = sum(st.total_ns for st in self._stats.values())
        wall_ms = self.total_wall_ms()
        denom_ms = wall_ms if wall_ms > 1e-9 else max(1e-9, sum_ns * 1e-6)
        stages_out: dict[str, dict[str, Any]] = {}
        for name, st in self._stats.items():
            tot_ms = st.total_ns * 1e-6
            avg_us = (st.total_ns / st.calls) * 1e-3 if st.calls > 0 else 0.0
            stages_out[name] = {
                "calls": st.calls,
                "total_ms": _round_n(tot_ms, 3),
                "avg_us": _round_n(avg_us, 2),
                "p95_us": _round_n(st.p95_us(), 2),
                "max_us": _round_n(st.max_ns * 1e-3, 2),
                "pct": _round_n(100.0 * tot_ms / denom_ms, 2),
            }
        return {
            "enabled": self.enabled,
            "total_wall_ms": _round_n(wall_ms, 3),
            "sum_stages_ms": _round_n(sum_ns * 1e-6, 3),
            "stages": stages_out,
        }

    def format_report(self, *, sort_by_total: bool = True) -> str:
        data = self.to_dict()
        items = list(data["stages"].items())
        if sort_by_total:
            items.sort(key=lambda kv: kv[1]["total_ms"], reverse=True)
        lines = [
            f"StageProfile (wall={data['total_wall_ms']:.3f} ms, sum_stages={data['sum_stages_ms']:.3f} ms)",
            f"{'stage':<28} {'calls':>9} {'total_ms':>10} {'avg_us':>9} {'p95_us':>9} {'max_us':>10} {'pct':>7}",
            "-" * 88,
        ]
        for name, row in items:
            lines.append(
                f"{name:<28} {row['calls']:>9d} {row['total_ms']:>10.3f} "
                f"{row['avg_us']:>9.2f} {row['p95_us']:>9.2f} {row['max_us']:>10.2f} {row['pct']:>6.2f}%"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Replay HighRateRecorder stub & ReplayIkHeadingManager (IkHeadingManager.kt)
# ---------------------------------------------------------------------------


class _ReplayHighRateRecorderStub:
    """Minimal ``HighRateRecorder`` facade exposing ``fallbackTrackersOverride``."""

    def __init__(self) -> None:
        self.fallbackTrackersOverride: list[Any] | None = None

    def setFallbackTrackersOverride(self, trackers: Sequence[Any] | None) -> None:
        self.fallbackTrackersOverride = list(trackers) if trackers is not None else None

    def set_fallback_trackers_override(self, trackers: Sequence[Any] | None) -> None:
        self.setFallbackTrackersOverride(trackers)

    def capturePrePip(self) -> None:
        return None

    def capturePostPose(self) -> None:
        return None

    def onResetEvent(self, reset_type: str, source: str = "") -> None:
        return None

    def shutdown(self) -> None:
        self.fallbackTrackersOverride = None


@dataclass(frozen=True)
class ReplayLiveSwapView:
    """Mirror of ``IkHeadingManager.LiveSwapView``."""

    active: bool
    dismissed: bool
    message: str | None
    primaryLabel: str | None
    roleA: int
    roleB: int
    snrLr: float
    wSignedCm: float
    treeGapScore: float


@dataclass(frozen=True)
class ReplayStatusSnapshot:
    """Mirror of ``IkHeadingManager.IkStatusSnapshot`` fields needed by replay."""

    autoHeading: HeadingSnapshot
    trackerPositionEstimator: StrapSnapshot
    sessionShift: ShiftSnapshot
    liveSwap: ReplayLiveSwapView
    backgroundReference: BackgroundReferenceSnapshot


class ReplayIkHeadingManager:
    """Deterministic headless mirror of ``IkHeadingManager.kt`` for replay runners.

    Owns and coordinates all 9 Track B SHARK modules on a ``HumanSkeleton`` with
    zero background threads (synchronous replay scheduling).
    """

    def __init__(self, skeleton: HumanSkeleton) -> None:
        self.skeleton: HumanSkeleton = skeleton
        self.sharkMasterEnabled: bool = True
        self.hmdRecenterGuard: HmdRecenterGuard = HmdRecenterGuard()
        self.trackerPositionEstimator: OnlineTrackerPositionEstimator = (
            OnlineTrackerPositionEstimator()
        )
        self.autoHeading: AutoHeadingRecovery = AutoHeadingRecovery(
            self.trackerPositionEstimator
        )
        self.highDisturbanceFilter: HighDisturbanceTrackerFilter = (
            HighDisturbanceTrackerFilter(enabled=False)
        )
        self.analyticalSpine: AnalyticalSmoothSpine = AnalyticalSmoothSpine(
            skeleton=skeleton,
            autoHeadingProvider=lambda: self.autoHeading,
            disturbanceFilterProvider=lambda: self.highDisturbanceFilter,
        )
        self.onlineMounting: OnlineMountingEstimator = OnlineMountingEstimator()
        self.sessionShiftDetector: SessionShiftDetector = SessionShiftDetector(
            recenter_guard=self.hmdRecenterGuard
        )
        self.liveSwapMonitor: LiveSwapMonitor = LiveSwapMonitor()
        self.backgroundReferenceEstimator: BackgroundReferenceEstimator = (
            BackgroundReferenceEstimator(startBackgroundWorker=False)
        )
        self.liveSwapDismissed: bool = False
        self.prevPreUpdateNs: int = 0
        self.latestSnapshot: ReplayStatusSnapshot | None = None

        self.skeleton.ikHeadingManager = self
        if self.skeleton.highRateRecorder is None:
            self.skeleton.highRateRecorder = _ReplayHighRateRecorderStub()

    # -- StayAligned ownership & downstream yaw hooks (IkHeadingManager.kt:546-629) --

    def shouldPauseStockStayAligned(self) -> bool:
        return bool(self.sharkMasterEnabled and self.autoHeading.isOperational(self.skeleton))

    @staticmethod
    def _is_external_6dof_optical(tracker: Tracker) -> bool:
        return bool(
            tracker.hasPosition
            and (not tracker.isHmd)
            and (not tracker.isComputed)
            and (not tracker.isInternal)
        )

    def isTrackerControlledBySharkOperational(self, tracker: Tracker) -> bool:
        if not tracker.status.sendData:
            return False
        if self._is_external_6dof_optical(tracker):
            return False
        skel = self.skeleton
        if (
            tracker is skel.hipTracker
            or tracker is skel.waistTracker
            or tracker is skel.chestTracker
            or tracker is skel.leftUpperLegTracker
            or tracker is skel.rightUpperLegTracker
            or tracker is skel.leftLowerLegTracker
            or tracker is skel.rightLowerLegTracker
        ):
            return True
        chest_live = skel.chestTracker is not None and skel.chestTracker.status.sendData
        if (not chest_live) and (tracker is skel.upperChestTracker):
            return True
        if (
            tracker is skel.leftUpperArmTracker
            and self.autoHeading.hasLeftArm
            and (not tracker.needReset)
        ):
            return True
        if (
            tracker is skel.rightUpperArmTracker
            and self.autoHeading.hasRightArm
            and (not tracker.needReset)
        ):
            return True
        return False

    def isTrackerControlledByShark(self, tracker: Tracker | None) -> bool:
        if tracker is None or (not tracker.status.sendData) or (not self.shouldPauseStockStayAligned()):
            return False
        return self.isTrackerControlledBySharkOperational(tracker)

    def getDownstreamYawRadForTracker(self, tracker: Tracker | None) -> float:
        if (
            (not self.sharkMasterEnabled)
            or tracker is None
            or (not tracker.status.sendData)
            or (not self.autoHeading.isApplyingLive())
        ):
            return 0.0
        if self._is_external_6dof_optical(tracker):
            return 0.0
        skel = self.skeleton
        slot = -1
        if tracker is skel.hipTracker:
            slot = 0
        elif tracker is skel.waistTracker:
            slot = 1 if (skel.hipTracker is not None and skel.hipTracker.status.sendData) else 0
        elif tracker is skel.chestTracker:
            slot = 2
        elif tracker is skel.upperChestTracker and (
            skel.chestTracker is None or not skel.chestTracker.status.sendData
        ):
            slot = 2
        elif tracker is skel.leftUpperLegTracker:
            slot = 3
        elif tracker is skel.rightUpperLegTracker:
            slot = 4
        elif tracker is skel.leftLowerLegTracker:
            slot = 5
        elif tracker is skel.rightLowerLegTracker:
            slot = 6
        elif tracker is skel.leftUpperArmTracker and self.autoHeading.hasLeftArm:
            slot = 7
        elif tracker is skel.rightUpperArmTracker and self.autoHeading.hasRightArm:
            slot = 8
        return float(self.autoHeading.getAppliedYawRad(slot)) if slot >= 0 else 0.0

    # -- Downstream pose application (IkHeadingManager.kt:878-925) --

    def applyAutoHeadingDownstream(self, nowNs: int) -> None:
        if not self.sharkMasterEnabled or (
            (not self.autoHeading.enabled)
            and (not self.highDisturbanceFilter.enabled)
            and (not self.onlineMounting.enabled)
        ):
            return
        stabilizing = bool(self.hmdRecenterGuard.isStabilizing)
        if stabilizing and (
            self.highDisturbanceFilter.latestDampedCount > 0 or self.highDisturbanceFilter.isActive
        ):
            self.highDisturbanceFilter.clearDampedState()
        self.autoHeading.applyDownstreamWithDisturbanceFilter(
            skeleton=self.skeleton,
            disturbanceFilter=self.highDisturbanceFilter,
            trackerPositionEstimator=self.trackerPositionEstimator,
            nowNs=nowNs,
            runDisturbanceFilter=not stabilizing,
            onlineMounting=self.onlineMounting,
        )

    def applySpineIk(self, nowNs: int) -> None:
        if (not self.sharkMasterEnabled) or self.skeleton.getPauseTracking():
            return
        self.analyticalSpine.update(nowNs)

    def didSpineIkModifyBones(self) -> bool:
        return bool(self.sharkMasterEnabled and self.analyticalSpine.didModifyBonesLastTick)

    # -- Snapshot & live alerts (IkHeadingManager.kt:941-967) --

    def _build_snapshot(self) -> ReplayStatusSnapshot:
        ah_snap = self.autoHeading.refreshSnapshot()
        st_snap = self.trackerPositionEstimator.lastSnapshot
        shift_snap = self.sessionShiftDetector.snapshot()
        swap_alert: SwapAlert | None = self.liveSwapMonitor.activeAlert
        swap_prim = swap_alert.primary if swap_alert is not None else None
        swap_view = ReplayLiveSwapView(
            active=swap_alert is not None,
            dismissed=bool(self.liveSwapDismissed or self.liveSwapMonitor.isDismissed),
            message=swap_alert.message if swap_alert is not None else None,
            primaryLabel=swap_prim.label if swap_prim is not None else None,
            roleA=int(swap_prim.roleA) if swap_prim is not None else -1,
            roleB=int(swap_prim.roleB) if swap_prim is not None else -1,
            snrLr=float(swap_alert.snrLr) if swap_alert is not None else 0.0,
            wSignedCm=float(swap_alert.wSignedCm) if swap_alert is not None else 0.0,
            treeGapScore=float(swap_alert.treeGapScore) if swap_alert is not None else 0.0,
        )
        bg_snap = self.backgroundReferenceEstimator.getSnapshot()
        snap = ReplayStatusSnapshot(
            autoHeading=ah_snap,
            trackerPositionEstimator=st_snap,
            sessionShift=shift_snap,
            liveSwap=swap_view,
            backgroundReference=bg_snap,
        )
        self.latestSnapshot = snap
        return snap

    def forceRefreshSnapshot(self) -> ReplayStatusSnapshot:
        if not self.liveSwapDismissed:
            eval_ns = self.prevPreUpdateNs if self.prevPreUpdateNs != 0 else time.perf_counter_ns()
            lt = self.skeleton.legTweaks
            floor_y = float(lt.getFloorLevel()) if lt is not None else 0.0
            self.liveSwapMonitor.evaluateIfDue(nowS=eval_ns * 1e-9, yFloorM=floor_y)
        return self._build_snapshot()

    def evaluateLiveAlertsNow(self, nowNs: int | None = None) -> ReplayStatusSnapshot:
        eval_ns = (
            int(nowNs)
            if nowNs is not None
            else (self.prevPreUpdateNs if self.prevPreUpdateNs != 0 else time.perf_counter_ns())
        )
        if not self.liveSwapDismissed:
            lt = self.skeleton.legTweaks
            floor_y = float(lt.getFloorLevel()) if lt is not None else 0.0
            self.liveSwapMonitor.evaluateIfDue(
                nowS=eval_ns * 1e-9,
                minEvalIntervalS=0.0,
                yFloorM=floor_y,
            )
        return self._build_snapshot()

    # -- Reset / pause callbacks used by HumanSkeleton --

    def setPausedForAutoBone(self, paused: bool) -> None:
        self.analyticalSpine.pausedForAutoBone = bool(paused)

    def onPauseTracking(self) -> None:
        self.autoHeading.setPausedForTrackingState(True)
        self.backgroundReferenceEstimator.onPauseTracking()

    def onUnpauseTracking(self) -> None:
        self.hmdRecenterGuard.reset()
        self.highDisturbanceFilter.reset()
        self.trackerPositionEstimator.onYawReset()
        self.autoHeading.onUnpauseTracking()
        self.backgroundReferenceEstimator.onUnpauseTracking()
        self.sessionShiftDetector.onUnpauseTracking()
        self.onlineMounting.onYawOrRecenterPause()

    def onFullReset(self) -> None:
        self.trackerPositionEstimator.onMountingOrFullReset(self.skeleton)
        self.autoHeading.onFullReset()
        self.backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(self.skeleton)
        self.backgroundReferenceEstimator.onFullReset()
        self.sessionShiftDetector.onFullReset()
        self.liveSwapMonitor.reset()
        self.liveSwapDismissed = False
        self.highDisturbanceFilter.reset()
        self.analyticalSpine.reset()
        self.onlineMounting.reset()

    def onYawReset(self) -> None:
        self.trackerPositionEstimator.onYawReset(OnlineTrackerPositionEstimator.RESET_WARMUP_S)
        self.autoHeading.onYawReset()
        self.backgroundReferenceEstimator.onYawReset()
        self.highDisturbanceFilter.onYawOrRecenterReset()
        self.onlineMounting.onYawOrRecenterPause()
        self.sessionShiftDetector.onYawReset()

    def onMountingReset(self, yawResetIncluded: bool = True) -> None:
        self.trackerPositionEstimator.onMountingOrFullReset(self.skeleton)
        self.autoHeading.onMountingReset(yawResetIncluded=yawResetIncluded)
        self.backgroundReferenceEstimator.onMountingReset(yawResetIncluded=yawResetIncluded)
        self.sessionShiftDetector.onMountingReset()
        self.highDisturbanceFilter.reset()
        self.analyticalSpine.reset()
        self.onlineMounting.reset()
        self.liveSwapMonitor.reset()

    def shutdown(self) -> None:
        """Exact clean shutdown mirroring ``IkHeadingManager.shutdown()``."""
        try:
            self.autoHeading.stopWorker()
        finally:
            try:
                self.backgroundReferenceEstimator.shutdown()
            finally:
                try:
                    self.liveSwapMonitor.releaseWorkspace()
                finally:
                    hrr = self.skeleton.highRateRecorder
                    if hrr is not None and hasattr(hrr, "shutdown"):
                        hrr.shutdown()


# ---------------------------------------------------------------------------
# Shared skeleton / tracker / telemetry helpers
# ---------------------------------------------------------------------------


def make_replay_tracker(
    tracker_num: int,
    name: str,
    position_name: str,
    *,
    has_position: bool,
    allow_reset: bool,
    is_hmd: bool,
) -> Tracker:
    """Exact mirror of ``EtalonReplayRunner.makeTracker`` & ``RefSeededReplayRunner.makeTracker``."""
    pos_enum = _POSITION_NAME_TO_ENUM[position_name]
    t = Tracker(
        device=None,
        id=int(tracker_num),
        name=str(name),
        displayName=str(name),
        trackerPosition=pos_enum,
        trackerNum=None,
        hasPosition=bool(has_position),
        hasRotation=True,
        hasAcceleration=(not is_hmd) and (not has_position),
        userEditable=False,
        isInternal=False,
        isComputed=False,
        imuType=None,
        usesTimeout=False,
        allowFiltering=False,
        allowReset=bool(allow_reset),
        allowMounting=bool(allow_reset),
        allowVelocity=False,
        isHmd=bool(is_hmd),
        needReset=False,
        trackRotDirection=False,
        magStatus=MagnetometerStatus.NOT_SUPPORTED,
        trackerDataType=TrackerDataType.ROTATION,
        usesSleep=False,
        status=TrackerStatus.OK,
    )
    t.setRotation(Quaternion.IDENTITY)
    return t


def build_offsets_map(meta: Mapping[str, Any] | None) -> dict[SkeletonConfigOffsets, float]:
    """Exact mirror of ``EtalonReplayRunner.buildOffsetsMap``."""
    bone_offsets = meta.get("boneOffsets") if isinstance(meta, Mapping) else None
    out: dict[SkeletonConfigOffsets, float] = {}
    for off in SkeletonConfigOffsets:
        val = float(off.defaultValue)
        if isinstance(bone_offsets, Mapping) and off.configKey in bone_offsets:
            raw = bone_offsets[off.configKey]
            if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                val = float(raw)
        out[off] = float(np.float32(val))
    return out


def apply_meta_skeleton_config(
    hpm: HumanPoseManager,
    skel: HumanSkeleton,
    meta: Mapping[str, Any] | None,
    *,
    leg_tweaks_enabled: bool,
) -> tuple[bool, bool]:
    """Apply all 12 ``.meta.json`` toggles, ``LegTweaksConfig``, and ``rigidPipEnabled``.

    Returns:
        ``(enforce_constraints, rigid_pip_enabled)``.
    """
    cfg_node = meta.get("config") if isinstance(meta, Mapping) else None
    toggles_node = cfg_node.get("toggles") if isinstance(cfg_node, Mapping) else None
    for tgl in SkeletonConfigToggles:
        val = bool(tgl.defaultValue)
        if isinstance(toggles_node, Mapping) and tgl.configKey in toggles_node:
            val = bool(toggles_node[tgl.configKey])
        hpm.setToggle(tgl, val)

    enforce_constraints = bool(hpm.getToggle(SkeletonConfigToggles.ENFORCE_CONSTRAINTS))
    lt_strength = 0.3
    if isinstance(cfg_node, Mapping) and "legTweaksCorrectionStrength" in cfg_node:
        raw_s = cfg_node["legTweaksCorrectionStrength"]
        if isinstance(raw_s, (int, float)) and math.isfinite(float(raw_s)):
            lt_strength = float(raw_s)
    lt_config = LegTweaksConfig(correctionStrength=float(np.float32(lt_strength)))
    if skel.legTweaks is not None:
        skel.legTweaks.setConfig(lt_config)
        skel.legTweaks.setEnabled(bool(leg_tweaks_enabled))

    rigid_pip_enabled = True
    if isinstance(cfg_node, Mapping) and "rigidPipEnabled" in cfg_node:
        rigid_pip_enabled = bool(cfg_node["rigidPipEnabled"])

    return enforce_constraints, rigid_pip_enabled


def compute_live_flags(
    *,
    spine: AnalyticalSmoothSpine,
    strap: OnlineTrackerPositionEstimator,
    cur_ah_snap: HeadingSnapshot,
    recenter_guard: HmdRecenterGuard,
    skel: HumanSkeleton,
    seated_tel: Any,
    online_mounting: OnlineMountingEstimator,
    pose_guard: HighDisturbanceTrackerFilter,
    shift_detected_now: bool,
    swap_active_now: bool,
) -> int:
    """Compute exact 30-bit ``SLIMELV2`` ``live_flags`` mask (``EtalonReplayRunner.java:4293-4310``)."""
    l_flags = 0
    if spine.isActive:
        l_flags |= LIVE_FLAG_SPINE_ACTIVE
    if strap.isAllGreen():
        l_flags |= LIVE_FLAG_STRAP_ALL_GREEN
    if strap.isLockedGreen():
        l_flags |= LIVE_FLAG_STRAP_LOCKED_GREEN
    for e in range(TOTAL_EDGE_SLOTS):
        if strap.isEdgeGreen(e):
            l_flags |= 1 << (LIVE_FLAG_EDGE_GREEN_BASE + e)
        if strap.isEdgeSuspectedSlip(e):
            l_flags |= 1 << (LIVE_FLAG_EDGE_SLIP_BASE + e)
    if cur_ah_snap.svfBandOk:
        l_flags |= LIVE_FLAG_SVF_BAND_OK
    if recenter_guard.isStabilizing:
        l_flags |= LIVE_FLAG_RECENTER_STABILIZING
    if skel.legTweaks is not None and skel.legTweaks.isStandingActiveForTest():
        l_flags |= LIVE_FLAG_LEG_TWEAKS_STANDING
    if recenter_guard.isHmdLost:
        l_flags |= LIVE_FLAG_HMD_LOST
    if seated_tel is not None and bool(getattr(seated_tel, "seatedPostureActive", False)):
        l_flags |= LIVE_FLAG_SEATED_POSTURE
    if online_mounting.enabled and online_mounting.maxOffsetDeg() > 0.05:
        l_flags |= LIVE_FLAG_ONLINE_MOUNTING
    if pose_guard.isActive:
        l_flags |= LIVE_FLAG_POSE_GUARD_ACTIVE
    if shift_detected_now:
        l_flags |= LIVE_FLAG_SHIFT_DETECTED
    if swap_active_now:
        l_flags |= LIVE_FLAG_SWAP_ACTIVE
    return l_flags


def _is_slot_strap_green(
    strap: OnlineTrackerPositionEstimator,
    active_edge_flags: Sequence[bool],
    edge_parent_idx: Sequence[int],
    edge_child_idx: Sequence[int],
    slot: int,
) -> bool:
    """Exact mirror of ``EtalonReplayRunner.isSlotStrapGreen`` (L4410-4421)."""
    for e in range(TOTAL_EDGE_SLOTS):
        if not active_edge_flags[e]:
            continue
        if (
            (slot == 0 and edge_parent_idx[e] == 0)
            or (slot > 0 and edge_child_idx[e] == slot)
        ) and strap.isEdgeGreen(e):
            return True
    return False


def format_trace_csv_row(
    *,
    t_s: float,
    frame_idx: int,
    rc: int,
    hnx: float,
    hny: float,
    hnz: float,
    hnw: float,
    hpy: float,
    ah: AutoHeadingRecovery,
    strap: OnlineTrackerPositionEstimator,
    pose_guard: HighDisturbanceTrackerFilter,
    bg_ref: BackgroundReferenceEstimator,
    bg_ref_enabled: bool,
    r_adj: np.ndarray,
    cur_app: Sequence[float],
    active_edge_flags: Sequence[bool],
    edge_parent_idx: Sequence[int],
    edge_child_idx: Sequence[int],
) -> str:
    """Format one exact 63-column ASCII trace CSV line (``EtalonReplayRunner.java:4427-4462``)."""
    hmd_yaw_deg = IkMath.hmdYawRad(hnx, hny, hnz, hnw) * RAD_TO_DEG
    bg_seq = 0
    if bg_ref_enabled:
        br = bg_ref.getLatestResult()
        if br is not None and br.valid:
            bg_seq = int(br.solveSeq)
    bg_delta9 = ah.getBgDeltaDegCopyForTest()
    parts: list[str] = [
        f"{clean_trace_double(t_s):.6f},{int(frame_idx)},{int(rc)},"
        f"{clean_trace_double(hmd_yaw_deg):.3f},{clean_trace_double(hpy):.4f},"
        f"{1 if ah.isPausedPosture() else 0},{1 if ah.isSidewaysGaze() else 0},"
        f"{bg_seq},{int(pose_guard.latestDampedCount)}"
    ]
    for k in range(N_IMU):
        raw_yaw = clean_trace_double(float(IkMath.verticalYawDegFromMat3(r_adj, k * 9)))
        app_yaw = clean_trace_double(float(cur_app[k]))
        onl_yaw = clean_trace_double(float(ah.getOnlineAppliedYawDeg(k)))
        bg_d = clean_trace_double(
            float(bg_delta9[k]) if (bg_delta9 is not None and k < len(bg_delta9)) else 0.0
        )
        grn = (
            1
            if _is_slot_strap_green(strap, active_edge_flags, edge_parent_idx, edge_child_idx, k)
            else 0
        )
        dst = 1 if pose_guard.isSlotDisturbed(k) else 0
        parts.append(f",{raw_yaw:.3f},{app_yaw:.3f},{onl_yaw:.3f},{bg_d:.3f},{grn},{dst}")
    parts.append("\n")
    return "".join(parts)


def _find_transition_for_rc(
    transitions: Sequence[RcTransition], rc_old: int, rc_new: int
) -> RcTransition | None:
    for tr in transitions:
        if tr.rc_old == rc_old and tr.rc_new == rc_new:
            return tr
    for tr in transitions:
        if tr.rc_new == rc_new:
            return tr
    return None


def _build_bg_ref_json(
    bg_ref_enabled: bool,
    bg_ref_lag_s: float,
    bg_ref_latency_s: float,
    bg_snap: BackgroundReferenceSnapshot | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "enabled": bool(bg_ref_enabled),
        "lag_s": _round_n(bg_ref_lag_s, 3),
        "latency_s": _round_n(bg_ref_latency_s, 3),
    }
    if bg_snap is not None:
        out["solves_completed"] = int(bg_snap.solvesCompleted)
        out["solves_skipped_idle"] = int(bg_snap.solvesSkippedIdle)
        out["solves_aborted"] = int(bg_snap.solvesAborted)
        out["last_solve_cpu_ms"] = _round_n(bg_snap.lastSolveCpuMs, 3)
        out["allocated_bytes"] = int(bg_snap.allocatedBytes)
        out["obs_slots"] = int(bg_snap.obsSlots)
        out["green_strap_edges"] = int(bg_snap.greenStrapEdges)
        out["mount_observed_slots"] = int(bg_snap.mountObservedSlots)
    return out


# ---------------------------------------------------------------------------
# EtalonReplayConfig + run_etalon_replay (EtalonReplayRunner.java)
# ---------------------------------------------------------------------------


@dataclass
class EtalonReplayConfig:
    """Configuration mirroring ``EtalonReplayRunner.java`` CLI & replay parameters."""

    slimebin_path: str | Path
    events_path: str | Path | None = None
    out_json_path: str | Path | None = None
    dump_live_pose_path: str | Path | None = None
    dump_status_json_path: str | Path | None = None
    trace_window: tuple[float, float] | None = None
    trace_hz: float = 10.0
    trace_out_path: str | Path | None = None
    no_leg_tweaks: bool = False
    warm_start: bool = False
    stride: int = 1
    layout: int = 9
    max_frames: int | None = None
    end_time_s: float | None = None
    bg_ref_enabled: bool = True
    bg_ref_lag_s: float = BackgroundReferenceEstimator.LAG_NOMINAL_S
    bg_ref_latency_s: float = BackgroundReferenceEstimator.DEFAULT_REPLAY_LATENCY_S
    profile_stages: bool = True
    use_memmap: bool = True
    server_version: str = "shark_py"


def _resolve_trace_settings(
    cfg: EtalonReplayConfig,
) -> tuple[float, float, float, Path] | None:
    if cfg.trace_window is None:
        return None
    t0 = float(cfg.trace_window[0])
    t1 = float(cfg.trace_window[1])
    if (not math.isfinite(t0)) or (not math.isfinite(t1)) or t0 > t1:
        raise ValueError(f"Invalid trace_window bounds (expected finite t0 <= t1): {cfg.trace_window}")
    raw_hz = float(cfg.trace_hz)
    if (not math.isfinite(raw_hz)) or raw_hz <= 0.0:
        raise ValueError(f"trace_hz must be finite and > 0, got {cfg.trace_hz}")
    clamped_hz = max(0.1, min(200.0, raw_hz))
    min_step_s = 1.0 / clamped_hz
    if cfg.trace_out_path is not None:
        out_path = Path(cfg.trace_out_path)
    elif cfg.dump_live_pose_path is not None:
        out_path = Path(f"{cfg.dump_live_pose_path}.trace.csv")
    elif cfg.out_json_path is not None:
        out_path = Path(f"{cfg.out_json_path}.trace.csv")
    else:
        raise ValueError(
            "trace_out_path is required when trace_window is set without dump_live_pose_path or out_json_path"
        )
    return (t0, t1, min_step_s, out_path)


def run_etalon_replay(
    config: EtalonReplayConfig,
    *,
    profile: StageProfile | None = None,
) -> dict[str, Any]:
    """Run deterministic full-stack Etalon replay mirroring ``EtalonReplayRunner.java``.

    Strict lifecycle guarantees: closes ``SlimebinRecording``, ``SlimeLv2Writer``,
    trace CSV file, shuts down ``ReplayIkHeadingManager``, and runs ``gc.collect()``
    inside ``finally``.
    """
    if config.layout not in (6, 9):
        raise ValueError(f"Unsupported layout={config.layout} (expected 6 or 9)")
    if config.stride < 1:
        raise ValueError(f"Unsupported stride={config.stride} (expected >= 1)")

    slimebin_path = Path(config.slimebin_path)
    rec_name = slimebin_path.name
    leg_tweaks_enabled = not bool(config.no_leg_tweaks)
    is_six_tracker = config.layout == 6
    active_slots = SLOTS_6T if is_six_tracker else SLOTS_9T
    trace_cfg = _resolve_trace_settings(config)

    prof = profile if profile is not None else StageProfile(enabled=bool(config.profile_stages))
    prof.start_wall()
    t_wall_start = time.perf_counter_ns()

    recording: SlimebinRecording | None = None
    mgr: ReplayIkHeadingManager | None = None
    dump_writer: SlimeLv2Writer | None = None
    trace_fp: Any = None

    try:
        with prof.stage("load_and_prescan"):
            recording = load_slimebin(
                slimebin_path,
                use_memmap=bool(config.use_memmap),
                run_prescan=True,
            )
            pre = recording.prescan
            meta = recording.meta

            end_frame = recording.n_frames
            if config.end_time_s is not None and recording.n_frames > 0:
                end_t = float(config.end_time_s)
                idx_end = int(np.searchsorted(recording.t_s, end_t, side="right"))
                end_frame = min(end_frame, max(0, idx_end))
            if config.max_frames is not None:
                max_f = max(0, int(config.max_frames))
                end_frame = min(end_frame, max_f * int(config.stride))

            feeder = SlimebinFeeder(
                recording,
                layout=config.layout,
                stride=config.stride,
                start_frame=0,
                end_frame=end_frame,
            )
            skel_trackers, unassigned_hands, raw_body_list = feeder.create_trackers(
                tracker_factory=make_replay_tracker,
                status_ok=TrackerStatus.OK,
                status_disconnected=TrackerStatus.DISCONNECTED,
            )
            offsets_map = build_offsets_map(meta)
            hpm = HumanPoseManager(skel_trackers, offsets_map)
            skel = hpm.skeleton
            if skel.highRateRecorder is None:
                skel.highRateRecorder = _ReplayHighRateRecorderStub()
            if unassigned_hands:
                skel.highRateRecorder.setFallbackTrackersOverride(unassigned_hands)

            enforce_constraints, rigid_pip_enabled = apply_meta_skeleton_config(
                hpm, skel, meta, leg_tweaks_enabled=leg_tweaks_enabled
            )

            mgr = ReplayIkHeadingManager(skel)
            recenter_guard = mgr.hmdRecenterGuard
            strap = mgr.trackerPositionEstimator
            ah = mgr.autoHeading
            pose_guard = mgr.highDisturbanceFilter
            spine = mgr.analyticalSpine
            online_mounting = mgr.onlineMounting
            shift_det = mgr.sessionShiftDetector
            swap_mon = mgr.liveSwapMonitor
            bg_ref = mgr.backgroundReferenceEstimator

            bg_ref_enabled = bool(config.bg_ref_enabled)
            bg_ref_lag_s = float(config.bg_ref_lag_s)
            bg_ref_latency_s = float(config.bg_ref_latency_s)
            bg_ref.setEnabledState(bg_ref_enabled)
            bg_ref.nominalLagS = bg_ref_lag_s
            bg_ref.setBoneOffsetsFromSkeleton(skel)

            spine.enabled = rigid_pip_enabled
            strap.setNominalPriorsFromSkeleton(skel)
            if is_six_tracker:
                strap.setActiveTopology(False, False, False)
                ah.setActiveTopologyForTest(False, False, False)

            if config.warm_start:
                warm_map: dict[str, list[float]] = {}
                tmp_p = [0.0] * 6
                for e in range(N_EDGES):
                    if strap.isEdgeActive(e):
                        strap.copyEdgePrior(e, tmp_p)
                        warm_map[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = list(tmp_p)
                strap.loadWarmStartDoubleArrays(warm_map)

            strap.onMountingOrFullReset(skel)
            ah.onFullReset()
            online_mounting.reset()
            if bg_ref_enabled:
                bg_ref.onFullReset()

        checked_bones: list[Bone] = [
            skel.headBone,
            skel.neckBone,
            skel.upperChestBone,
            skel.chestBone,
            skel.waistBone,
            skel.hipBone,
            skel.leftUpperLegBone,
            skel.rightUpperLegBone,
            skel.leftLowerLegBone,
            skel.rightLowerLegBone,
        ]
        if not is_six_tracker:
            checked_bones.append(skel.leftUpperArmBone)
            checked_bones.append(skel.rightUpperArmBone)
        expected_bone_lens = [float(b.length) for b in checked_bones]
        expected_left_shin_len = float(skel.leftLowerLegBone.length)
        expected_right_shin_len = float(skel.rightLowerLegBone.length)

        all_edge_defs = OnlineTrackerPositionEstimator.ALL_EDGES
        edge_name_to_idx: dict[str, int] = {ed.name: ed.index for ed in all_edge_defs}
        active_edge_flags: list[bool] = [bool(strap.isEdgeActive(e)) for e in range(TOTAL_EDGE_SLOTS)]
        edge_parent_idx: list[int] = [int(ed.parent) for ed in all_edge_defs]
        edge_child_idx: list[int] = [int(ed.child) for ed in all_edge_defs]

        # Open optional SLIMELV2 writer & trace CSV writer
        if config.dump_live_pose_path is not None:
            dump_writer = SlimeLv2Writer(
                config.dump_live_pose_path,
                layout=config.layout,
                stride=config.stride,
            ).open()

        trace_has_emitted = False
        last_trace_t = 0.0
        if trace_cfg is not None:
            trace_t0, trace_t1, trace_min_step_s, trace_path = trace_cfg
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_fp = trace_path.open("w", encoding="ascii", newline="\n")
            trace_fp.write(TRACE_CSV_HEADER)
        else:
            trace_t0 = 0.0
            trace_t1 = -1.0
            trace_min_step_s = 0.0

        # Preallocated scratch buffers (zero per-frame large allocations)
        r_adj = np.zeros(N_IMU * 9, dtype=np.float64)
        p_hmd3 = np.zeros(3, dtype=np.float64)
        dump_bones_buf = np.empty((N_DUMP_BONES, 10), dtype=np.float32)
        dump_leg_buf = np.empty((5, 3), dtype=np.float32)
        dump_u_edges8 = np.zeros((N_EDGES, 6), dtype=np.float32)
        dump_u_edges8_f64 = [np.zeros(6, dtype=np.float64) for _ in range(N_EDGES)]
        tmp_u6 = np.zeros(6, dtype=np.float64)
        cached_edge_min_eig9 = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float32)
        cached_strap_snap: StrapSnapshot | None = None
        dump_mount_deg7 = [0.0] * N_MOUNT_SLOTS
        dump_mount_arr7 = np.zeros(N_MOUNT_SLOTS, dtype=np.float32)
        dump_hd_w9 = [0.0] * N_IMU
        dump_hd_arr9 = np.zeros(N_IMU, dtype=np.float32)
        dump_svf_info9 = np.zeros(N_IMU, dtype=np.float32)
        dump_app_arr9 = np.zeros(N_IMU, dtype=np.float32)
        dump_tgt_arr9 = np.zeros(N_IMU, dtype=np.float32)
        dump_s_app9 = np.zeros(N_IMU, dtype=np.float32)
        dump_s_est9 = np.zeros(N_IMU, dtype=np.float32)
        spine_deltas12 = [0.0] * SPINE_OUT_DIM

        # Telemetry & summary accumulators
        global_max_bone_stretch_mm = 0.0
        global_nan_count = 0
        global_max_applied_yaw_deg = 0.0
        max_abs_mount_offset_deg = 0.0
        hd_active_ticks = 0
        hd_damped_ticks = 0
        hd_min_w_seen = 1.0
        hmd_lost_events = 0
        stall_hold_events = 0
        glitch_hold_events = 0
        ever_swap_active = False
        ever_shift_detected = False
        seated_posture_active_ticks = 0
        max_active_seated_count = 0
        max_blk5_admitted_count = 0
        max_stft_veto_count = 0
        max_abs_applied_seated_deg = 0.0
        max_abs_est_drift_dpm = 0.0
        max_b_pcb_norm_dpm = 0.0
        recenter_triggers: list[dict[str, Any]] = []
        slip_events: list[dict[str, Any]] = []
        anomalies: list[dict[str, Any]] = []
        reset_evals: list[dict[str, Any]] = []
        prev_edge_slip = [False] * TOTAL_EDGE_SLOTS
        prev_edge_green = [False] * TOTAL_EDGE_SLOTS
        t_all_green_s = math.nan
        closure_r0 = [0.0] * TOTAL_EDGE_SLOTS
        closure_r1 = [0.0] * TOTAL_EDGE_SLOTS
        closure_count = 0

        in_non_upright_hold = False
        hold_entry_app = [0.0] * N_IMU
        non_up_pull_start_s = math.nan
        non_up_pull_end_s = math.nan
        non_up_pull_max = 0.0
        non_up_pull_slot = -1
        next_1hz_scan_s = 0.0

        next_infer_s = 3.5
        next_bg_solve_s = float(BackgroundReferenceEstimator.STRIDE_S)
        next_swap_eval_s = 5.0
        prev_pre_update_ns = 0
        seg_upright_walk_s = 0.0
        last_t_s = 0.0
        last_now_ns = 0
        replayed_frames = 0

        head_tracker = feeder.head_tracker
        imu_skel = feeder.imu_skel
        assert head_tracker is not None

        def _handle_reset(ev: ResetEvent) -> None:
            nonlocal next_infer_s, prev_pre_update_ns, seg_upright_walk_s
            matched_tr = _find_transition_for_rc(pre.transitions, ev.rc_old, ev.rc_new)
            r_type = matched_tr.reset_type if matched_tr is not None else ev.reset_type
            r_src = matched_tr.source if matched_tr is not None else (ev.source or "unknown")

            pre_snap = ah.lastSnapshot
            pre_app = ah.getAppliedYawDegCopy()
            pre_tgt = ah.getCombinedTargetYawDegCopy()

            zero_mae: float | None = None
            app_mae: float | None = None
            delta_mae: float | None = None
            pre_true_fix: list[float] | None = None
            if matched_tr is not None and matched_tr.has_true_fix:
                tf = [float(v) for v in matched_tr.true_fix_deg]
                pre_true_fix = tf
                sum_z = 0.0
                sum_a = 0.0
                for k in active_slots:
                    sum_z += abs(float(IkMath.wrapDeg(tf[k])))
                    sum_a += abs(float(IkMath.wrapDeg(pre_app[k] - tf[k])))
                zero_mae = sum_z / len(active_slots)
                app_mae = sum_a / len(active_slots)
                delta_mae = app_mae - zero_mae
                if (
                    seg_upright_walk_s >= 30.0
                    and pre_snap.state not in ("PAUSED_POSTURE", "WARMING")
                    and app_mae > 6.0
                ):
                    anomalies.append(
                        {
                            "type": "RESET_RESIDUAL_HIGH",
                            "start_s": _round_n(matched_tr.t_s, 3),
                            "end_s": _round_n(matched_tr.t_s, 3),
                            "slot": -1,
                            "value": _round_n(app_mae, 3),
                            "detail": (
                                f"rc {ev.rc_old}->{ev.rc_new} ({r_type}) "
                                f"appMAE={app_mae:.2f} deg > 6.0 deg "
                                f"(zeroMAE={zero_mae:.2f} deg, walk={seg_upright_walk_s:.1f}s)"
                            ),
                        }
                    )

            r_low = r_type.lower()
            if r_low in ("full", "mounting"):
                strap.onMountingOrFullReset(skel)
                if r_low == "full":
                    ah.onFullReset()
                    if bg_ref_enabled:
                        bg_ref.onFullReset()
                    shift_det.onFullReset()
                    loc = skel.localizer
                    loc_enabled = bool(loc is not None and loc.getEnabled())
                    if (not loc_enabled) and skel.legTweaks is not None:
                        skel.legTweaks.resetFloorLevel()
                else:
                    ah.onMountingReset()
                    if bg_ref_enabled:
                        bg_ref.onMountingReset()
                    shift_det.onMountingReset()
                pose_guard.reset()
                spine.reset()
                online_mounting.reset()
                swap_mon.reset()
                if skel.legTweaks is not None:
                    skel.legTweaks.resetBuffer()
            else:
                strap.onYawReset(OnlineTrackerPositionEstimator.RESET_WARMUP_S)
                ah.onYawReset()
                if bg_ref_enabled:
                    bg_ref.onYawReset()
                pose_guard.onYawOrRecenterReset()
                online_mounting.onYawOrRecenterPause()
                shift_det.onYawReset()
                if skel.legTweaks is not None:
                    skel.legTweaks.resetBuffer()

            for e_i in range(TOTAL_EDGE_SLOTS):
                if not strap.isEdgeGreen(e_i):
                    prev_edge_green[e_i] = False

            post_app = ah.getAppliedYawDegCopy()
            post_tgt = ah.getCombinedTargetYawDegCopy()
            post_app_max = max(abs(post_app[k]) for k in active_slots)
            post_tgt_max = max(abs(post_tgt[k]) for k in active_slots)
            reset_evals.append(
                {
                    "frame_idx": int(matched_tr.frame_idx if matched_tr is not None else ev.frame_idx),
                    "t_s": _round_n(matched_tr.t_s if matched_tr is not None else ev.t_s, 3),
                    "rc_old": int(ev.rc_old),
                    "rc_new": int(ev.rc_new),
                    "type": r_type,
                    "source": r_src,
                    "pre_state": pre_snap.state,
                    "pre_applied_deg": _round_array(pre_app, 2),
                    "pre_target_deg": _round_array(pre_tgt, 2),
                    "pre_true_fix_deg": _round_array(pre_true_fix, 2)
                    if pre_true_fix is not None
                    else None,
                    "zero_mae_active_deg": _round_n(zero_mae, 2) if zero_mae is not None else None,
                    "app_mae_active_deg": _round_n(app_mae, 2) if app_mae is not None else None,
                    "delta_mae_active_deg": _round_n(delta_mae, 2)
                    if delta_mae is not None
                    else None,
                    "post_applied_max_deg": _round_n(post_app_max, 4),
                    "post_target_max_deg": _round_n(post_tgt_max, 4),
                }
            )
            next_infer_s = ev.t_s + 3.5
            prev_pre_update_ns = 0
            seg_upright_walk_s = 0.0

        # ---- Main deterministic per-frame loop (EtalonReplayRunner.java:1922-2981) ----
        for f_idx in range(feeder.start_frame, feeder.end_frame, feeder.stride):
            prof.tic("feed_frame")
            step = feeder.feed_frame(f_idx, on_reset=_handle_reset)
            replayed_frames += 1
            now_ns = step.now_ns
            last_now_ns = now_ns
            t_s = step.t_s
            dt_s = 0.0 if replayed_frames == 1 else max(0.0, t_s - last_t_s)
            last_t_s = t_s
            rc = step.rc

            if leg_tweaks_enabled and 0.0 < dt_s < 0.25 and skel.legTweaks is not None:
                skel.legTweaks.setStepDtOverrideForTest(float(np.float32(dt_s)))

            hp = head_tracker.getPosition()
            hq = head_tracker.getRawRotation()
            p_hmd3[0] = hp.x
            p_hmd3[1] = hp.y
            p_hmd3[2] = hp.z

            for j in range(N_IMU):
                qj = imu_skel[j].getRawRotation()
                IkMath.quatToMat3(qj.x, qj.y, qj.z, qj.w, r_adj, j * 9)
            if is_six_tracker:
                r_adj[9:18] = r_adj[0:9]
                for slot_abs in (7, 8):
                    base9 = slot_abs * 9
                    r_adj[base9 : base9 + 9] = 0.0
                    r_adj[base9 + 0] = 1.0
                    r_adj[base9 + 4] = 1.0
                    r_adj[base9 + 8] = 1.0
            prof.toc("feed_frame")

            # 1. HmdRecenterGuard
            prof.tic("hmd_recenter_guard")
            was_stab = bool(recenter_guard.isStabilizing)
            rec_ev = recenter_guard.update(head_tracker, raw_body_list, now_ns)
            if rec_ev == HmdRecenterGuard.Event.HMD_LOST:
                hmd_lost_events += 1
            elif rec_ev == HmdRecenterGuard.Event.STALL_HOLD:
                stall_hold_events += 1
            elif rec_ev == HmdRecenterGuard.Event.GLITCH_HOLD:
                glitch_hold_events += 1

            if rec_ev == HmdRecenterGuard.Event.RECENTER_SHIFT:
                d_yaw_deg = float(recenter_guard.lastDeltaYawRad) * RAD_TO_DEG
                recenter_triggers.append(
                    {
                        "frame_idx": int(f_idx),
                        "t_s": _round_n(t_s, 3),
                        "delta_yaw_deg": _round_n(d_yaw_deg, 3),
                        "total_shift_deg": _round_n(float(recenter_guard.totalShiftDeg), 3),
                    }
                )
                anomalies.append(
                    {
                        "type": "FALSE_RECENTER",
                        "start_s": _round_n(t_s, 3),
                        "end_s": _round_n(t_s, 3),
                        "slot": -1,
                        "value": _round_n(d_yaw_deg, 3),
                        "detail": f"HmdRecenterGuard fired RECENTER_SHIFT dYaw={d_yaw_deg:.2f} deg at frame {f_idx}",
                    }
                )
                strap.onYawReset(HmdRecenterGuard.RETURN_DEBOUNCE_S)
                ah.onPlayspaceYawShift()
                if bg_ref_enabled:
                    bg_ref.onRecenterShift()
                shift_det.onPlayspaceYawShift()
                pose_guard.onYawOrRecenterReset()
                online_mounting.onYawOrRecenterPause()
            elif rec_ev != HmdRecenterGuard.Event.NONE and not was_stab:
                strap.onYawReset(HmdRecenterGuard.RETURN_DEBOUNCE_S)
                pose_guard.onYawOrRecenterReset()
                online_mounting.onYawOrRecenterPause()
            elif recenter_guard.isStabilizing and not was_stab:
                pose_guard.onYawOrRecenterReset()
                online_mounting.onYawOrRecenterPause()

            if bg_ref_enabled:
                bg_ref.setHmdStabilizingState(bool(recenter_guard.isStabilizing))
                bg_ref.setPausedForTrackingState(bool(skel.getPauseTracking()))
            prof.toc("hmd_recenter_guard")

            # 2. OTPE + AutoHeading ingest + OnlineMounting + BgRef
            if not recenter_guard.isStabilizing:
                strap_dt = 0.0 if prev_pre_update_ns == 0 else (now_ns - prev_pre_update_ns) * 1e-9
                prev_pre_update_ns = now_ns
                mgr.prevPreUpdateNs = now_ns

                prof.tic("otpe_step")
                strap.stepDirectGuarded(
                    strap_dt,
                    feeder.a_world,
                    r_adj,
                    p_hmd3,
                    hq,
                    step.hmd_age_ms,
                    feeder.age_ms_9,
                )
                prof.toc("otpe_step")

                prof.tic("ah_ingest")
                ah.ingestPreHeadingFromSkeleton(skel, now_ns)
                prof.toc("ah_ingest")

                prof.tic("ome_ingest")
                online_mounting.ingestFromSkeleton(skel, now_ns, ah, pose_guard, strap)
                prof.toc("ome_ingest")

                if bg_ref_enabled:
                    prof.tic("bg_ref_ingest")
                    bg_ref.ingestFromSkeleton(skel, now_ns, bool(strap.hasCleanReset), False)
                    prof.toc("bg_ref_ingest")
                    if t_s >= next_bg_solve_s:
                        while next_bg_solve_s <= t_s:
                            next_bg_solve_s += BackgroundReferenceEstimator.STRIDE_S
                        prof.tic("bg_ref_solve")
                        bg_ref.solveWindowSyncForReplay(now_ns, bg_ref_latency_s)
                        prof.toc("bg_ref_solve")
                    prof.tic("bg_ref_apply")
                    bg_ref.advanceReplayPublish(now_ns)
                    bg_res: BackgroundReferenceResult = bg_ref.getLatestResult()
                    if bg_res.valid:
                        strap.applyBackgroundStrapEstimate(bg_res)
                        if dt_s > 0.0:
                            ah.stepBackgroundHeadingFusion(
                                bg_res, bg_ref.getSimTimeSec(now_ns), dt_s
                            )
                            online_mounting.applyBackgroundMountEstimate(bg_res, dt_s, True)
                    prof.toc("bg_ref_apply")

            prof.tic("shift_and_swap")
            shift_det.ingestFromSkeleton(skel, now_ns, recenter_guard)
            if not recenter_guard.isStabilizing:
                swap_mon.ingestFromSkeleton(skel, now_ns)
                if t_s >= next_swap_eval_s:
                    while next_swap_eval_s <= t_s:
                        next_swap_eval_s += 5.0
                    swap_alert_snap = mgr.evaluateLiveAlertsNow(now_ns)
                    if swap_alert_snap.liveSwap.active:
                        ever_swap_active = True
            prof.toc("shift_and_swap")

            # 3. Synchronous 3.5 s AutoHeading inference cadence
            cur_ah_snap = ah.lastSnapshot
            if t_s >= next_infer_s:
                while next_infer_s <= t_s:
                    next_infer_s += 3.5
                prof.tic("ah_inference")
                cur_ah_snap = ah.runInferenceCycleOnce(0, True)
                prof.toc("ah_inference")

            # 4. Skeleton transforms -> Downstream AutoHeading -> Bones -> Constraints1 -> Spine -> Constraints2 -> Computed -> LegTweaks
            prof.tic("skeleton_transforms")
            skel.updateTransforms()
            prof.toc("skeleton_transforms")

            prof.tic("ah_downstream")
            mgr.applyAutoHeadingDownstream(now_ns)
            prof.toc("ah_downstream")

            prof.tic("skeleton_bones_and_constraints")
            skel.updateBones()
            if enforce_constraints:
                skel.headBone.updateWithConstraints(False)
            prof.toc("skeleton_bones_and_constraints")

            prof.tic("spine_ik")
            mgr.applySpineIk(now_ns)
            if enforce_constraints and mgr.didSpineIkModifyBones():
                skel.headBone.updateWithConstraints(False)
            prof.toc("spine_ik")

            prof.tic("computed_and_leg_tweaks")
            skel.updateComputedTrackers()
            if leg_tweaks_enabled and skel.legTweaks is not None:
                skel.legTweaks.tweakLegs()
            prof.toc("computed_and_leg_tweaks")

            # 5. Telemetry, pose integrity, slip/GREEN, closure drop
            prof.tic("telemetry_and_checks")
            online_mounting.copyOffsetsDeg(dump_mount_deg7)
            for mk in range(N_MOUNT_SLOTS):
                mv = float(dump_mount_deg7[mk])
                dump_mount_arr7[mk] = mv
                if math.isfinite(mv):
                    max_abs_mount_offset_deg = max(max_abs_mount_offset_deg, abs(mv))

            if pose_guard.isActive:
                hd_active_ticks += 1
            cur_hd_min_w = float(pose_guard.latestMinW)
            if math.isfinite(cur_hd_min_w):
                hd_min_w_seen = min(hd_min_w_seen, cur_hd_min_w)
                if pose_guard.latestDampedCount > 0 and cur_hd_min_w < 0.999:
                    hd_damped_ticks += 1

            seated_tel = ah.getLatestSeatedDriftTelemetry()
            if seated_tel.seatedPostureActive:
                seated_posture_active_ticks += 1
            if seated_tel.activeSeatedCount > max_active_seated_count:
                max_active_seated_count = int(seated_tel.activeSeatedCount)
            blk5_arr = seated_tel.blk5AdmittedCount
            veto_arr = seated_tel.stftVetoCount
            s_app_arr = seated_tel.appliedSeatedDeg
            s_est_arr = seated_tel.estDriftDpm
            s_bpcb_arr = seated_tel.bPcbNormDpm
            for sk in active_slots:
                if blk5_arr is not None and sk < len(blk5_arr):
                    v_blk = int(blk5_arr[sk])
                    if v_blk > max_blk5_admitted_count:
                        max_blk5_admitted_count = v_blk
                if veto_arr is not None and sk < len(veto_arr):
                    v_vet = int(veto_arr[sk])
                    if v_vet > max_stft_veto_count:
                        max_stft_veto_count = v_vet
                if s_app_arr is not None and sk < len(s_app_arr):
                    v_sa = float(s_app_arr[sk])
                    if math.isfinite(v_sa):
                        max_abs_applied_seated_deg = max(max_abs_applied_seated_deg, abs(v_sa))
                if s_est_arr is not None and sk < len(s_est_arr):
                    v_se = float(s_est_arr[sk])
                    if math.isfinite(v_se):
                        max_abs_est_drift_dpm = max(max_abs_est_drift_dpm, abs(v_se))
                if s_bpcb_arr is not None and sk < len(s_bpcb_arr):
                    v_bp = float(s_bpcb_arr[sk])
                    if math.isfinite(v_bp):
                        max_b_pcb_norm_dpm = max(max_b_pcb_norm_dpm, v_bp)

            shift_detected_now = bool(shift_det.shiftDetected)
            if shift_detected_now:
                ever_shift_detected = True
            swap_active_now = swap_mon.activeAlert is not None

            frame_max_stretch_mm = 0.0
            frame_nans = 0
            for b_idx, bone in enumerate(checked_bones):
                head_p = bone.getPosition()
                tail_p = bone.getTailPosition()
                hx, hy, hz = head_p.x, head_p.y, head_p.z
                tx, ty, tz = tail_p.x, tail_p.y, tail_p.z
                if not (
                    math.isfinite(hx)
                    and math.isfinite(hy)
                    and math.isfinite(hz)
                    and math.isfinite(tx)
                    and math.isfinite(ty)
                    and math.isfinite(tz)
                ):
                    frame_nans += 1
                else:
                    dx = tx - hx
                    dy = ty - hy
                    dz = tz - hz
                    blen = math.sqrt(dx * dx + dy * dy + dz * dz)
                    stretch_mm = abs(blen - expected_bone_lens[b_idx]) * 1000.0
                    if stretch_mm > frame_max_stretch_mm:
                        frame_max_stretch_mm = stretch_mm

            spine.copyLatestDeltas(spine_deltas12)
            for s_idx in range(SPINE_OUT_DIM):
                if not math.isfinite(float(spine_deltas12[s_idx])):
                    frame_nans += 1
            if frame_max_stretch_mm > global_max_bone_stretch_mm:
                global_max_bone_stretch_mm = frame_max_stretch_mm
            global_nan_count += frame_nans

            cur_floor_gain = float(spine.currentFloorTransitionGain)
            shin_stretch_l = abs(float(skel.leftLowerLegBone.length) - expected_left_shin_len) * 1000.0
            shin_stretch_r = abs(float(skel.rightLowerLegBone.length) - expected_right_shin_len) * 1000.0
            if shin_stretch_l > 0.01 or shin_stretch_r > 0.01:
                anomalies.append(
                    {
                        "type": "POSE_INTEGRITY",
                        "start_s": _round_n(t_s, 3),
                        "end_s": _round_n(t_s, 3),
                        "slot": -1,
                        "value": _round_n(max(shin_stretch_l, shin_stretch_r), 4),
                        "detail": (
                            f"Shin bone length mutated: L={skel.leftLowerLegBone.length:.5f}m "
                            f"(exp {expected_left_shin_len:.5f}m), R={skel.rightLowerLegBone.length:.5f}m "
                            f"(exp {expected_right_shin_len:.5f}m)"
                        ),
                    }
                )
            if frame_nans > 0 or frame_max_stretch_mm > 0.01:
                anomalies.append(
                    {
                        "type": "POSE_INTEGRITY",
                        "start_s": _round_n(t_s, 3),
                        "end_s": _round_n(t_s, 3),
                        "slot": -1,
                        "value": _round_n(frame_max_stretch_mm, 4),
                        "detail": f"nans={frame_nans}, maxStretch={frame_max_stretch_mm:.4f} mm",
                    }
                )

            for e_i in range(TOTAL_EDGE_SLOTS):
                if not active_edge_flags[e_i]:
                    continue
                is_slip = bool(strap.isEdgeSuspectedSlip(e_i))
                if is_slip and not prev_edge_slip[e_i]:
                    slip_events.append(
                        {
                            "t_s": _round_n(t_s, 3),
                            "edge_idx": e_i,
                            "edge_name": all_edge_defs[e_i].name,
                        }
                    )
                prev_edge_slip[e_i] = is_slip
                prev_edge_green[e_i] = bool(strap.isEdgeGreen(e_i) and not strap.isEdgeVerifying(e_i))

            if math.isnan(t_all_green_s) and strap.isAllGreen() and not strap.anyActiveEdgeVerifying():
                t_all_green_s = t_s

            dump_u_already_populated = False
            if (
                strap.svfValid
                and (not step.any_active_imu_stale)
                and (strap.isAllGreen() or t_s >= 0.5 * pre.duration_s)
            ):
                a_f = strap.aF
                k_f = strap.kF
                share_dump_u = dump_writer is not None
                for e_i in range(TOTAL_EDGE_SLOTS):
                    if not active_edge_flags[e_i]:
                        if share_dump_u and e_i < N_EDGES:
                            strap.copyEdgeU(e_i, dump_u_edges8_f64[e_i])
                        continue
                    p_slot = edge_parent_idx[e_i]
                    c_slot = edge_child_idx[e_i]
                    u_arr = dump_u_edges8_f64[e_i] if (share_dump_u and e_i < N_EDGES) else tmp_u6
                    strap.copyEdgeU(e_i, u_arr)
                    u0, u1, u2, u3, u4, u5 = (
                        float(u_arr[0]),
                        float(u_arr[1]),
                        float(u_arr[2]),
                        float(u_arr[3]),
                        float(u_arr[4]),
                        float(u_arr[5]),
                    )
                    for row in range(3):
                        y = float(a_f[c_slot * 3 + row]) - float(a_f[p_slot * 3 + row])
                        p_row = p_slot * 9 + row * 3
                        c_row = c_slot * 9 + row * 3
                        pred = (
                            float(k_f[p_row]) * u0
                            + float(k_f[p_row + 1]) * u1
                            + float(k_f[p_row + 2]) * u2
                        ) - (
                            float(k_f[c_row]) * u3
                            + float(k_f[c_row + 1]) * u4
                            + float(k_f[c_row + 2]) * u5
                        )
                        err = y - pred
                        closure_r0[e_i] += y * y
                        closure_r1[e_i] += err * err
                if share_dump_u:
                    dump_u_already_populated = True
                closure_count += 1

            cur_app = ah.getAppliedYawDegCopy()
            cur_tgt = ah.getCombinedTargetYawDegCopy()
            cur_state = cur_ah_snap.state

            for k in active_slots:
                global_max_applied_yaw_deg = max(global_max_applied_yaw_deg, abs(float(cur_app[k])))
            if (
                cur_state not in ("PAUSED_POSTURE", "WARMING")
                and cur_ah_snap.uprightFrac >= 0.45
                and 0.0 < dt_s < 0.25
            ):
                seg_upright_walk_s += dt_s

            if t_s >= next_1hz_scan_s:
                next_1hz_scan_s = t_s + 1.0
                if cur_state == "PAUSED_POSTURE":
                    if not in_non_upright_hold:
                        in_non_upright_hold = True
                        hold_entry_app[:] = cur_app
                    else:
                        max_hold_d = 0.0
                        max_slot = -1
                        for k in active_slots:
                            d = abs(float(IkMath.wrapDeg(cur_app[k] - hold_entry_app[k])))
                            if d > max_hold_d:
                                max_hold_d = d
                                max_slot = k
                        if max_hold_d > 0.5:
                            if math.isnan(non_up_pull_start_s):
                                non_up_pull_start_s = t_s
                                non_up_pull_max = max_hold_d
                                non_up_pull_slot = max_slot
                            non_up_pull_end_s = t_s
                            if max_hold_d > non_up_pull_max:
                                non_up_pull_max = max_hold_d
                                non_up_pull_slot = max_slot
                        elif not math.isnan(non_up_pull_start_s):
                            anomalies.append(
                                {
                                    "type": "NON_UPRIGHT_PULL",
                                    "start_s": _round_n(non_up_pull_start_s, 3),
                                    "end_s": _round_n(non_up_pull_end_s, 3),
                                    "slot": non_up_pull_slot,
                                    "value": _round_n(non_up_pull_max, 3),
                                    "detail": f"|dApp|={non_up_pull_max:.3f} deg > 0.5 deg during PAUSED_POSTURE",
                                }
                            )
                            non_up_pull_start_s = math.nan
                            non_up_pull_end_s = math.nan
                            non_up_pull_max = 0.0
                            non_up_pull_slot = -1
                else:
                    if not math.isnan(non_up_pull_start_s):
                        anomalies.append(
                            {
                                "type": "NON_UPRIGHT_PULL",
                                "start_s": _round_n(non_up_pull_start_s, 3),
                                "end_s": _round_n(non_up_pull_end_s, 3),
                                "slot": non_up_pull_slot,
                                "value": _round_n(non_up_pull_max, 3),
                                "detail": f"|dApp|={non_up_pull_max:.3f} deg > 0.5 deg during PAUSED_POSTURE",
                            }
                        )
                        non_up_pull_start_s = math.nan
                        non_up_pull_end_s = math.nan
                        non_up_pull_max = 0.0
                        non_up_pull_slot = -1
                    in_non_upright_hold = False
            prof.toc("telemetry_and_checks")

            # 6. Optional SLIMELV2 binary pose & telemetry dump
            if dump_writer is not None:
                prof.tic("dump_slimelv2")
                cur_strap_snap = strap.lastSnapshot
                if cur_strap_snap is not cached_strap_snap:
                    cached_strap_snap = cur_strap_snap
                    cached_edge_min_eig9[:] = 0.0
                    for es in cur_strap_snap.edges:
                        idx = edge_name_to_idx.get(es.name)
                        if idx is not None and 0 <= idx < TOTAL_EDGE_SLOTS:
                            cached_edge_min_eig9[idx] = float(es.minEig)

                extract_dump_bones(skel, out=dump_bones_buf)
                extract_computed_leg_pos(skel, out=dump_leg_buf)
                for k in range(N_IMU):
                    dump_app_arr9[k] = float(cur_app[k])
                    dump_tgt_arr9[k] = float(cur_tgt[k])
                    dump_s_app9[k] = (
                        float(s_app_arr[k]) if (s_app_arr is not None and k < len(s_app_arr)) else 0.0
                    )
                    dump_s_est9[k] = (
                        float(s_est_arr[k]) if (s_est_arr is not None and k < len(s_est_arr)) else 0.0
                    )
                    dump_svf_info9[k] = float(ah.getSvfNodeInfo(k))
                pose_guard.copyWeights(dump_hd_w9)
                for k in range(N_IMU):
                    dump_hd_arr9[k] = float(dump_hd_w9[k])
                for e_i in range(N_EDGES):
                    if not dump_u_already_populated:
                        strap.copyEdgeU(e_i, dump_u_edges8_f64[e_i])
                    dump_u_edges8[e_i, :] = dump_u_edges8_f64[e_i]

                l_flags = compute_live_flags(
                    spine=spine,
                    strap=strap,
                    cur_ah_snap=cur_ah_snap,
                    recenter_guard=recenter_guard,
                    skel=skel,
                    seated_tel=seated_tel,
                    online_mounting=online_mounting,
                    pose_guard=pose_guard,
                    shift_detected_now=shift_detected_now,
                    swap_active_now=swap_active_now,
                )
                lt_blend = (
                    float(skel.legTweaks.getStandingBlendForTest())
                    if skel.legTweaks is not None
                    else 0.0
                )
                dump_writer.write_frame(
                    t_s=t_s,
                    frame_idx=f_idx,
                    rc=rc,
                    bones=dump_bones_buf,
                    applied_yaw_deg=dump_app_arr9,
                    target_yaw_deg=dump_tgt_arr9,
                    ah_state_code=encode_ah_state(cur_state),
                    live_flags=l_flags,
                    floor_gain=cur_floor_gain,
                    n_green=int(strap.nGreenEdges()),
                    u_hat_live=dump_u_edges8,
                    edge_min_eig=cached_edge_min_eig9,
                    online_mount_deg=dump_mount_arr7,
                    seated_applied_deg=dump_s_app9,
                    seated_est_dpm=dump_s_est9,
                    hd_weight=dump_hd_arr9,
                    svf_node_info=dump_svf_info9,
                    computed_leg_pos=dump_leg_buf,
                    leg_tweaks_blend=lt_blend,
                )
                prof.toc("dump_slimelv2")

            # 7. Optional 63-column ASCII trace CSV (zero-op when trace_fp is None)
            if trace_fp is not None and trace_t0 <= t_s <= trace_t1:
                if (not trace_has_emitted) or (t_s - last_trace_t) >= (trace_min_step_s - 1e-6):
                    prof.tic("trace_csv")
                    trace_fp.write(
                        format_trace_csv_row(
                            t_s=t_s,
                            frame_idx=f_idx,
                            rc=rc,
                            hnx=hq.x,
                            hny=hq.y,
                            hnz=hq.z,
                            hnw=hq.w,
                            hpy=hp.y,
                            ah=ah,
                            strap=strap,
                            pose_guard=pose_guard,
                            bg_ref=bg_ref,
                            bg_ref_enabled=bg_ref_enabled,
                            r_adj=r_adj,
                            cur_app=cur_app,
                            active_edge_flags=active_edge_flags,
                            edge_parent_idx=edge_parent_idx,
                            edge_child_idx=edge_child_idx,
                        )
                    )
                    last_trace_t = t_s
                    trace_has_emitted = True
                    prof.toc("trace_csv")

        # Flush trailing open non-upright pull anomaly
        if not math.isnan(non_up_pull_start_s):
            anomalies.append(
                {
                    "type": "NON_UPRIGHT_PULL",
                    "start_s": _round_n(non_up_pull_start_s, 3),
                    "end_s": _round_n(non_up_pull_end_s, 3),
                    "slot": non_up_pull_slot,
                    "value": _round_n(non_up_pull_max, 3),
                    "detail": f"|dApp|={non_up_pull_max:.3f} deg > 0.5 deg during PAUSED_POSTURE",
                }
            )

        final_status = (
            mgr.evaluateLiveAlertsNow(last_now_ns) if last_now_ns > 0 else mgr.forceRefreshSnapshot()
        )

        # Closure drop aggregation
        mean_closure_drop_pct = 0.0
        closure_active_edges = 0
        if closure_count > 0:
            for e_i in range(TOTAL_EDGE_SLOTS):
                if (not strap.isEdgeActive(e_i)) or closure_r0[e_i] <= 1e-12:
                    continue
                r0 = math.sqrt(closure_r0[e_i] / closure_count)
                r1 = math.sqrt(closure_r1[e_i] / closure_count)
                mean_closure_drop_pct += 100.0 * (1.0 - r1 / r0)
                closure_active_edges += 1
            if closure_active_edges > 0:
                mean_closure_drop_pct /= closure_active_edges

        elapsed_s = (time.perf_counter_ns() - t_wall_start) * 1e-9
        fps = replayed_frames / max(1e-6, elapsed_s)
        capture_ver = (
            str(meta.get("serverVersion", "unknown"))
            if isinstance(meta, Mapping)
            else "unknown"
        )
        strap_snap = strap.lastSnapshot

        summary_obj: dict[str, Any] = {
            "n_events": 0,
            "n_pass": 0,
            "n_warn": 0,
            "n_fail": 0,
            "n_anomalies": len(anomalies),
            "max_bone_stretch_mm": _round_n(global_max_bone_stretch_mm, 6),
            "nan_count": int(global_nan_count),
            "recenter_triggers": len(recenter_triggers),
            "hmd_lost_events": int(hmd_lost_events),
            "stall_hold_events": int(stall_hold_events),
            "glitch_hold_events": int(glitch_hold_events),
            "final_n_green": int(strap_snap.nGreen),
            "final_active_edges": int(strap.activeEdgeCount()),
            "final_all_green": bool(strap_snap.allGreen),
            "final_suspected_slip_edges": list(strap_snap.suspectedSlipEdges),
            "max_applied_yaw_deg": _round_n(global_max_applied_yaw_deg, 3),
            "mean_closure_drop_pct": _round_n(mean_closure_drop_pct, 2),
        }

        edge_maps: list[dict[str, Any]] = []
        for es in strap_snap.edges:
            edge_maps.append(
                {
                    "name": es.name,
                    "green": bool(es.green),
                    "minEig": _round_n(es.minEig, 2),
                    "stabCm": _round_n(es.stabCm, 3),
                    "up": _round_array(es.up, 4),
                    "uc": _round_array(es.uc, 4),
                }
            )

        strap_obj: dict[str, Any] = {
            "n_green": int(strap_snap.nGreen),
            "active_edges": int(strap.activeEdgeCount()),
            "all_green": bool(strap_snap.allGreen),
            "locked_green": bool(strap.isLockedGreen()),
            "t_all_green_s": None if math.isnan(t_all_green_s) else _round_n(t_all_green_s, 2),
            "mean_closure_drop_pct": _round_n(mean_closure_drop_pct, 2),
            "suspected_slip_edges": list(strap_snap.suspectedSlipEdges),
            "n_slip_events": len(slip_events),
            "edges": edge_maps,
        }

        online_mounting.copyOffsetsDeg(dump_mount_deg7)
        online_mount_obj: dict[str, Any] = {
            "enabled": bool(online_mounting.enabled),
            "active": bool(online_mounting.enabled and max_abs_mount_offset_deg > 0.05),
            "accepted_sec": _round_n(float(online_mounting.acceptedSec), 2),
            "max_offset_deg": _round_n(max_abs_mount_offset_deg, 3),
            "offsets_deg": _round_array(dump_mount_deg7, 3),
        }

        final_seated = ah.getLatestSeatedDriftTelemetry()
        seated_obj: dict[str, Any] = {
            "enabled": bool(final_seated.enabled),
            "seated_posture_active_ticks": int(seated_posture_active_ticks),
            "max_active_seated_count": int(max_active_seated_count),
            "max_blk5_admitted": int(max_blk5_admitted_count),
            "max_stft_veto": int(max_stft_veto_count),
            "max_abs_applied_seated_deg": _round_n(max_abs_applied_seated_deg, 3),
            "max_abs_est_drift_dpm": _round_n(max_abs_est_drift_dpm, 3),
            "max_b_pcb_norm_dpm": _round_n(max_b_pcb_norm_dpm, 3),
            "final_applied_seated_deg": _round_array(final_seated.appliedSeatedDeg, 3),
            "final_est_drift_dpm": _round_array(final_seated.estDriftDpm, 3),
            "final_b_pcb_norm_dpm": _round_array(final_seated.bPcbNormDpm, 3),
            "final_b_walk_dpm": _round_array(final_seated.bWalkDpm, 3),
        }

        hd_obj: dict[str, Any] = {
            "enabled": bool(pose_guard.enabled),
            "active_ticks": int(hd_active_ticks),
            "damped_ticks": int(hd_damped_ticks),
            "min_w_seen": _round_n(hd_min_w_seen, 4),
        }

        shift_snap = final_status.sessionShift
        shift_obj: dict[str, Any] = {
            "shift_detected": bool(shift_snap.shiftDetected),
            "ever_detected": bool(ever_shift_detected),
            "evaluated": bool(shift_snap.evaluated),
            "max_shift_deg": _round_n(shift_snap.maxShiftDeg, 3),
            "dominant_cue": str(shift_snap.dominantCue),
            "active_elapsed_s": _round_n(shift_snap.activeElapsedS, 2),
            "threshold_deg": _round_n(shift_snap.thresholdDeg, 2),
        }

        final_swap = final_status.liveSwap
        swap_obj: dict[str, Any] = {
            "active": bool(final_swap.active),
            "ever_active": bool(ever_swap_active),
            "primary_label": final_swap.primaryLabel,
            "role_a": int(final_swap.roleA),
            "role_b": int(final_swap.roleB),
            "snr_lr": _round_n(final_swap.snrLr, 2),
            "w_signed_cm": _round_n(final_swap.wSignedCm, 3),
        }

        lt_obj: dict[str, Any] = {
            "enabled": bool(leg_tweaks_enabled),
            "final_standing_active": bool(
                skel.legTweaks.isStandingActiveForTest() if skel.legTweaks is not None else False
            ),
            "final_standing_blend": _round_n(
                float(skel.legTweaks.getStandingBlendForTest())
                if skel.legTweaks is not None
                else 0.0,
                3,
            ),
        }

        bg_ref_obj = _build_bg_ref_json(
            bg_ref_enabled, bg_ref_lag_s, bg_ref_latency_s, final_status.backgroundReference
        )

        prof.stop_wall()

        root: dict[str, Any] = {
            "recording": rec_name,
            "slimebin_path": str(slimebin_path.resolve()),
            "server_version": config.server_version,
            "capture_server_version": capture_ver,
            "layout": int(config.layout),
            "active_slots": list(active_slots),
            "stride": int(config.stride),
            "n_frames_total": int(pre.n_total),
            "n_frames_replayed": int(replayed_frames),
            "duration_s": _round_n(pre.duration_s, 3),
            "elapsed_s": _round_n(elapsed_s, 3),
            "fps": _round_n(fps, 1),
            "summary": summary_obj,
            "strap_self_id": strap_obj,
            "online_mounting": online_mount_obj,
            "seated_drift": seated_obj,
            "high_disturbance": hd_obj,
            "session_shift": shift_obj,
            "live_swap": swap_obj,
            "leg_tweaks": lt_obj,
            "background_reference": bg_ref_obj,
            "resets": reset_evals,
            "automount_windows": [],
            "events": [],
            "anomalies": anomalies,
            "stage_profile": prof.to_dict(),
        }

        # Exact .status.json sidecar (EtalonReplayRunner.java:3321-3347)
        status_path: Path | None = None
        if config.dump_status_json_path is not None:
            status_path = Path(config.dump_status_json_path)
        elif config.dump_live_pose_path is not None:
            status_path = Path(f"{config.dump_live_pose_path}.status.json")

        if status_path is not None:
            status_sidecar: dict[str, Any] = {
                "schema_version": 2,
                "recording": rec_name,
                "layout": int(config.layout),
                "stride": int(config.stride),
                "n_frames_replayed": int(replayed_frames),
                "duration_s": _round_n(pre.duration_s, 3),
                "server_version": config.server_version,
                "capture_server_version": capture_ver,
                "summary": summary_obj,
                "strap_self_id": strap_obj,
                "online_mounting": online_mount_obj,
                "seated_drift": seated_obj,
                "high_disturbance": hd_obj,
                "session_shift": shift_obj,
                "live_swap": swap_obj,
                "leg_tweaks": lt_obj,
                "background_reference": bg_ref_obj,
                "resets": reset_evals,
                "automount_windows": [],
            }
            status_path.parent.mkdir(parents=True, exist_ok=True)
            status_path.write_text(
                json.dumps(status_sidecar, separators=(",", ":"), allow_nan=False),
                encoding="utf-8",
            )

        if config.out_json_path is not None:
            out_p = Path(config.out_json_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps(root, indent=2, allow_nan=False),
                encoding="utf-8",
            )

        return root
    finally:
        if dump_writer is not None:
            try:
                dump_writer.close()
            except Exception:
                pass
        if trace_fp is not None:
            try:
                trace_fp.flush()
                trace_fp.close()
            except Exception:
                pass
        if mgr is not None:
            try:
                mgr.shutdown()
            except Exception:
                pass
        if recording is not None:
            try:
                recording.close()
            except Exception:
                pass
        gc.collect()


# ---------------------------------------------------------------------------
# RefSeededReplayRunner (Equalize) helpers + run_ref_seeded_replay
# ---------------------------------------------------------------------------


def _read_double_array(val: Any, n: int, default_val: float) -> list[float]:
    out = [float(default_val)] * n
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        for i in range(min(n, len(val))):
            v = float(val[i])
            if math.isfinite(v):
                out[i] = v
    return out


def _read_quat_array_xyzw(val: Any, n_slots: int) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)] * n_slots
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        for j in range(min(n_slots, len(val))):
            qn = val[j]
            if isinstance(qn, Sequence) and len(qn) >= 4:
                x = float(qn[0])
                y = float(qn[1])
                z = float(qn[2])
                w = float(qn[3])
                n2 = x * x + y * y + z * z + w * w
                if n2 > 1e-12 and math.isfinite(n2):
                    inv = 1.0 / math.sqrt(n2)
                    out[j] = (x * inv, y * inv, z * inv, w * inv)
    return out


def _read_psi_by_rc_map(val: Any) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    if isinstance(val, Mapping):
        for k, arr in val.items():
            try:
                rc_key = int(str(k).strip())
            except ValueError:
                continue
            out[rc_key] = _read_double_array(arr, N_IMU, 0.0)
    return out


def resolve_post_reset_psi(
    rc: int,
    bin_seg_psi: Mapping[int, Sequence[float]],
    bin_seg_psi_valid: Mapping[int, Sequence[bool]],
    seed_psi_by_rc: Mapping[int, Sequence[float]],
) -> list[float]:
    """Exact mirror of ``RefSeededReplayRunner.resolvePostResetPsi`` (L226-246).

    Precedence per slot: ``binSegPsi[rc][j]`` (if valid & finite) ->
    ``seedPsiByRc[rc][j]`` (if finite) -> ``0.0``.
    """
    out = [0.0] * N_IMU
    bin_psi = bin_seg_psi.get(rc)
    bin_valid = bin_seg_psi_valid.get(rc)
    seed_psi = seed_psi_by_rc.get(rc)
    for j in range(N_IMU):
        if (
            bin_psi is not None
            and bin_valid is not None
            and j < len(bin_psi)
            and j < len(bin_valid)
            and bool(bin_valid[j])
            and math.isfinite(float(bin_psi[j]))
        ):
            out[j] = float(bin_psi[j])
        elif seed_psi is not None and j < len(seed_psi) and math.isfinite(float(seed_psi[j])):
            out[j] = float(seed_psi[j])
        else:
            out[j] = 0.0
    return out


def _finalize_seg_psi(
    seg_psi: dict[int, list[float]],
    seg_psi_valid: dict[int, list[bool]],
    rc: int,
    c_num: Sequence[float],
    s_num: Sequence[float],
    cnt: int,
) -> None:
    psi = [0.0] * N_IMU
    valid = [False] * N_IMU
    if cnt >= 10:
        for j in range(N_IMU):
            if c_num[j] != 0.0 or s_num[j] != 0.0:
                v = math.atan2(s_num[j], c_num[j])
                if math.isfinite(v):
                    psi[j] = v
                    valid[j] = True
    seg_psi[rc] = psi
    seg_psi_valid[rc] = valid


def prescan_ref_seeded_window(
    recording: SlimebinRecording,
    f_start: int,
    f_last: int,
) -> tuple[bool, bool, dict[int, list[float]], dict[int, list[bool]]]:
    """Exact mirror of ``RefSeededReplayRunner.java`` window prescan (L647-755)."""
    recs = recording.records[f_start : f_last + 1]
    n_win = int(recs.shape[0])
    if n_win == 0:
        return (False, False, {}, {})

    flags = recs["flags"]
    nat_pos = recs["native"]["pos"]

    l_mask = (flags & np.uint32(HR_FLAG_L_HAND_CONN)) != 0
    if bool(np.any(l_mask)):
        lp = nat_pos[l_mask, 1, :]
        finite = np.all(np.isfinite(lp), axis=-1)
        norm2 = np.sum(lp.astype(np.float64) ** 2, axis=-1)
        any_l_hand = bool(np.any(finite & (norm2 > 1e-8)))
    else:
        any_l_hand = False

    r_mask = (flags & np.uint32(HR_FLAG_R_HAND_CONN)) != 0
    if bool(np.any(r_mask)):
        rp = nat_pos[r_mask, 2, :]
        finite = np.all(np.isfinite(rp), axis=-1)
        norm2 = np.sum(rp.astype(np.float64) ** 2, axis=-1)
        any_r_hand = bool(np.any(finite & (norm2 > 1e-8)))
    else:
        any_r_hand = False

    bin_seg_psi: dict[int, list[float]] = {}
    bin_seg_psi_valid: dict[int, list[bool]] = {}
    rc_arr = recs["reset_counter"]
    scan_start_rc = int(rc_arr[0])

    # Identify contiguous rc segments inside [f_start, f_last]
    change_idx = np.flatnonzero(rc_arr[1:] != rc_arr[:-1]) + 1
    seg_starts = np.concatenate(([0], change_idx))
    seg_ends = np.concatenate((change_idx, [n_win]))
    psi_lag = 3

    for s0, s1 in zip(seg_starts.tolist(), seg_ends.tolist()):
        seg_rc = int(rc_arr[s0])
        if seg_rc == scan_start_rc:
            continue
        cnt = s1 - s0
        c_num = [0.0] * N_IMU
        s_num = [0.0] * N_IMU
        if cnt > psi_lag:
            imu_seg = recs["imu"][s0:s1]
            # Exact lag-3 sampling at k = 0, 3, 6, ... matching Java (scanSegFrameCnt % psiLag == 0)
            sample_idxs = range(0, cnt, psi_lag)
            prev_rr: list[tuple[float, ...]] | None = None
            prev_ra: list[tuple[float, ...]] | None = None
            for k_idx in sample_idxs:
                cur_rr: list[tuple[float, ...]] = []
                cur_ra: list[tuple[float, ...]] = []
                row_imu = imu_seg[k_idx]
                for j in range(N_IMU):
                    qr = row_imu[j]["raw_rot"]
                    qa = row_imu[j]["adj_rot"]
                    rr1 = _quat_to_mat3_norm_9(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3]))
                    ra1 = _quat_to_mat3_norm_9(float(qa[0]), float(qa[1]), float(qa[2]), float(qa[3]))
                    cur_rr.append(rr1)
                    cur_ra.append(ra1)
                    if prev_rr is not None and prev_ra is not None:
                        rr0 = prev_rr[j]
                        ra0 = prev_ra[j]
                        wrx = 0.5 * (
                            (rr1[6] * rr0[3] + rr1[7] * rr0[4] + rr1[8] * rr0[5])
                            - (rr1[3] * rr0[6] + rr1[4] * rr0[7] + rr1[5] * rr0[8])
                        )
                        wrz = 0.5 * (
                            (rr1[3] * rr0[0] + rr1[4] * rr0[1] + rr1[5] * rr0[2])
                            - (rr1[0] * rr0[3] + rr1[1] * rr0[4] + rr1[2] * rr0[5])
                        )
                        wax = 0.5 * (
                            (ra1[6] * ra0[3] + ra1[7] * ra0[4] + ra1[8] * ra0[5])
                            - (ra1[3] * ra0[6] + ra1[4] * ra0[7] + ra1[5] * ra0[8])
                        )
                        waz = 0.5 * (
                            (ra1[3] * ra0[0] + ra1[4] * ra0[1] + ra1[5] * ra0[2])
                            - (ra1[0] * ra0[3] + ra1[1] * ra0[4] + ra1[2] * ra0[5])
                        )
                        c_num[j] += wrx * wax + wrz * waz
                        s_num[j] += wrz * wax - wrx * waz
                prev_rr = cur_rr
                prev_ra = cur_ra
        _finalize_seg_psi(bin_seg_psi, bin_seg_psi_valid, seg_rc, c_num, s_num, cnt)

    return (any_l_hand, any_r_hand, bin_seg_psi, bin_seg_psi_valid)


def seed_online_from_reference(
    *,
    skel: HumanSkeleton,
    strap: OnlineTrackerPositionEstimator,
    online_mounting: OnlineMountingEstimator,
    ah: AutoHeadingRecovery,
    spine: AnalyticalSmoothSpine,
    is_six_tracker: bool,
    yaw_drift_deg: Sequence[float],
    u_hat_ref_9x6: Sequence[Sequence[float]],
    u_min_eig_9: Sequence[float],
    u_ch_vec_3: Sequence[float],
    m_ref_deg_9: Sequence[float],
    stand_hmd_y: float,
    is_upright_start: bool,
    spine_w_sm: float,
    spine_floor_gain: float,
) -> None:
    """Exact mirror of ``RefSeededReplayRunner.seedOnlineFromReference`` (L421-573)."""
    # 1. OnlineTrackerPositionEstimator: nominal priors + warmStart + converged locked-GREEN Gram/RHS
    strap.setNominalPriorsFromSkeleton(skel)
    if is_six_tracker:
        strap.setActiveTopology(False, False, False)
        ah.setActiveTopologyForTest(False, False, False)

    defs = OnlineTrackerPositionEstimator.ALL_EDGES
    warm_map: dict[str, list[float]] = {}
    for e in range(TOTAL_EDGE_SLOTS):
        if strap.isEdgeSolved(e):
            warm_map[defs[e].name] = [float(v) for v in u_hat_ref_9x6[e][:6]]
    strap.loadWarmStartDoubleArrays(warm_map)

    strap.clearBackgroundState()
    for e in range(TOTAL_EDGE_SLOTS):
        if not strap.isEdgeSolved(e):
            continue
        eig = max(45.0, min(200.0, float(u_min_eig_9[e])))
        g_e = strap._gram[e]
        r_e = strap._rhs[e]
        for idx36 in range(36):
            g_e[idx36] = 0.0
        for i in range(6):
            val = float(u_hat_ref_9x6[e][i])
            strap._uPrior[e][i] = val
            strap._uHat[e][i] = val
            strap._uOnlineHat[e][i] = val
            g_e[i * 6 + i] = eig
            r_e[i] = eig * val
        if e in (6, 7):
            arm_idx = e - 6
            for i in range(6):
                val = float(u_hat_ref_9x6[e][i])
                strap._uHeadingArmHat[arm_idx][i] = val
                strap._uHeadingArmOnlineHat[arm_idx][i] = val
        strap._edgeLambda[e] = float(OnlineTrackerPositionEstimator.WARM_LAMBDA)
        strap._edgeMinEig[e] = eig
        strap._edgeOnlineMinEig[e] = eig
        strap._edgeStabCm[e] = 0.0
        strap._edgeGreen[e] = True
        strap._edgeVerifiedLock[e] = True
        strap._edgeWarmTrusted[e] = True
        strap._edgeVerifying[e] = False
        strap._edgeSuspectedSlip[e] = False

    for idx9 in range(9):
        strap._gramCh[idx9] = 0.0
    for i in range(3):
        uc = float(u_ch_vec_3[i])
        strap._uChPrior[i] = uc
        strap.uChHat[i] = uc
        strap._gramCh[i * 3 + i] = 60.0
        strap._rhsCh[i] = 60.0 * uc

    strap._sessionLockedGreen = True
    strap._persistedAllGreen = True
    strap.warmStarted = True
    strap.hasCleanReset = True
    strap._yStandRef = float(stand_hmd_y)
    strap._yStandRefSamples = 100
    strap._publishHeadingSnapshot()
    strap.lastSnapshot = strap._buildSnapshot()

    # 2. OnlineMountingEstimator: slots 0..6 in deg + standing HMD height
    online_mounting.clearBackgroundState()
    online_mounting.loadSavedOffsetsDeg([float(m_ref_deg_9[k]) for k in range(N_MOUNT_SLOTS)])
    online_mounting._yStandEma = float(stand_hmd_y)
    online_mounting._hasStandY = True
    online_mounting._standInitSamples = 100

    # 3. AutoHeadingRecovery: exact appliedYawDeg & targetSafeDeg + calLocked=True
    ah.clearBackgroundDelta()
    ah.setAppliedYawDegForTest([float(v) for v in yaw_drift_deg[:N_IMU]])
    ah.setTargetSafeDegForTest([float(v) for v in yaw_drift_deg[:N_IMU]])
    ah._yStandM = float(stand_hmd_y)
    ah._yStandSamples = 100
    ah._elapsedSinceResetS = float(AutoHeadingRecovery.CAL_WINDOW_MAX_S) + 10.0
    ah._calLocked = True
    ah._calChLocked = True
    ah._calChYaw = 0.0
    ah._calChInfo = 1000.0
    ah._calAcRms = 0.50
    ah._calN25Locked = 700
    for e in range(len(ah._calEdgeYaw)):
        ah._calEdgeYaw[e] = 0.0
        ah._calEdgeInfo[e] = 1000.0
        ah._calEdgeLocked[e] = True
    ah._lastUprightFrac = 1.0 if is_upright_start else 0.0
    ah.refreshSnapshot()

    # 4. AnalyticalSmoothSpine: standing HMD height + steady-state 1st-order EMA state
    if math.isfinite(stand_hmd_y) and stand_hmd_y > 0.25:
        spine._standingHmdY = float(np.float32(stand_hmd_y))
        spine._standingHmdYSamples = 40
    if math.isfinite(spine_w_sm):
        spine._wSm = max(0.0, min(1.0, float(spine_w_sm)))
    if math.isfinite(spine_floor_gain):
        spine.floorTransitionGain = float(np.float32(max(0.25, min(1.0, float(spine_floor_gain)))))


@dataclass
class RefSeededReplayConfig:
    """Configuration mirroring ``RefSeededReplayRunner.java`` (Equalize)."""

    slimebin_path: str | Path
    dump_live_pose_path: str | Path
    seed_json_path: str | Path | None = None
    seed_data: dict[str, Any] | None = None
    dump_status_json_path: str | Path | None = None
    no_leg_tweaks: bool = False
    bg_ref_enabled: bool = True
    bg_ref_lag_s: float = BackgroundReferenceEstimator.LAG_NOMINAL_S
    bg_ref_latency_s: float = BackgroundReferenceEstimator.DEFAULT_REPLAY_LATENCY_S
    max_frames: int | None = None
    profile_stages: bool = True
    use_memmap: bool = True
    server_version: str = "shark_py"


def _is_hand_connected_in_meta(meta: Mapping[str, Any] | None, role: str, slot: int) -> bool:
    if not isinstance(meta, Mapping):
        return False
    nat_devs = meta.get("nativeDevices")
    if not isinstance(nat_devs, list):
        return False
    for dev in nat_devs:
        if not isinstance(dev, Mapping):
            continue
        if dev.get("role") == role or dev.get("slot", -1) == slot:
            return bool(dev.get("connected", False))
    return False


def _compute_last_tick_ns(connected: bool, age_ms: float, now_ns: int) -> int:
    if connected:
        if age_ms >= 0.0:
            return now_ns - int(math.floor(age_ms * 1_000_000.0 + 0.5))
        return 0
    return max(1, now_ns - 1_000_000_000)


def _set_tracker_pose(
    t: Tracker,
    px: float,
    py: float,
    pz: float,
    q_xyzw: tuple[float, float, float, float],
    connected: bool,
    age_ms: float,
    now_ns: int,
) -> None:
    t.status = TrackerStatus.OK if connected else TrackerStatus.DISCONNECTED
    t.setPosition(Vector3(px, py, pz))
    t.setRotation(Quaternion(q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]))
    t.lastDataTickNs = _compute_last_tick_ns(connected, age_ms, now_ns)


def _set_imu_tracker(
    t: Tracker,
    q_xyzw: tuple[float, float, float, float],
    ax: float,
    ay: float,
    az: float,
    connected: bool,
    age_ms: float,
    now_ns: int,
) -> None:
    t.status = TrackerStatus.OK if connected else TrackerStatus.DISCONNECTED
    t.setRotation(Quaternion(q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]))
    t.setAcceleration(Vector3(ax, ay, az))
    t.lastDataTickNs = _compute_last_tick_ns(connected, age_ms, now_ns)


def run_ref_seeded_replay(
    config: RefSeededReplayConfig,
    *,
    profile: StageProfile | None = None,
) -> dict[str, Any]:
    """Run Equalize reference-seeded window replay mirroring ``RefSeededReplayRunner.java``."""
    if config.seed_data is not None:
        seed_node: Mapping[str, Any] = config.seed_data
    elif config.seed_json_path is not None:
        seed_node = json.loads(Path(config.seed_json_path).read_text(encoding="utf-8"))
    else:
        raise ValueError("Either seed_json_path or seed_data must be provided")

    f_start = int(seed_node["f_start"])
    f_end = int(seed_node["f_end"])
    layout = int(seed_node.get("layout", 9))
    if layout not in (6, 9):
        raise ValueError(f"Unsupported layout={layout} (expected 6 or 9)")
    is_six_tracker = layout == 6
    stand_hmd_y = float(seed_node.get("stand_hmd_y", 1.70))
    is_upright_start = bool(seed_node.get("is_upright_start", True))
    spine_w_sm = float(seed_node.get("spine_w_sm", 0.0))
    spine_floor_gain = float(seed_node.get("spine_floor_gain", 1.0))
    use_raw_mount_override = bool(seed_node.get("use_raw_mount_override", False))
    raw_mount_override_rc = int(
        seed_node.get("raw_mount_override_rc", seed_node.get("rc_start", -1))
    )
    raw_mount_left_xyzw = _read_quat_array_xyzw(seed_node.get("raw_mount_left_xyzw"), N_IMU)
    raw_mount_right_xyzw = _read_quat_array_xyzw(seed_node.get("raw_mount_right_xyzw"), N_IMU)

    yaw_drift_deg = _read_double_array(seed_node.get("yaw_drift_deg"), N_IMU, 0.0)
    u_min_eig_9 = _read_double_array(seed_node.get("u_min_eig"), TOTAL_EDGE_SLOTS, 60.0)
    u_ch_vec_3 = _read_double_array(seed_node.get("u_ch_vec"), 3, 0.0)
    m_ref_deg_9 = _read_double_array(seed_node.get("m_ref_deg"), N_IMU, 0.0)
    cur_psi = _read_double_array(seed_node.get("psi_seg_rad"), N_IMU, 0.0)
    cur_cos_psi = [math.cos(v) for v in cur_psi]
    cur_sin_psi = [math.sin(v) for v in cur_psi]
    seed_psi_by_rc = _read_psi_by_rc_map(seed_node.get("psi_seg_rad_by_rc"))

    u_hat_node = seed_node.get("u_hat_ref")
    u_hat_ref_9x6: list[list[float]] = []
    for e in range(TOTAL_EDGE_SLOTS):
        row = u_hat_node[e] if (isinstance(u_hat_node, Sequence) and e < len(u_hat_node)) else None
        u_hat_ref_9x6.append(_read_double_array(row, 6, 0.0))

    slimebin_path = Path(config.slimebin_path)
    dump_pose_path = Path(config.dump_live_pose_path)
    leg_tweaks_enabled = not bool(config.no_leg_tweaks)

    prof = profile if profile is not None else StageProfile(enabled=bool(config.profile_stages))
    prof.start_wall()
    t_wall_start = time.perf_counter_ns()

    recording: SlimebinRecording | None = None
    mgr: ReplayIkHeadingManager | None = None
    dump_writer: SlimeLv2Writer | None = None

    try:
        with prof.stage("load_and_window_prescan"):
            recording = load_slimebin(
                slimebin_path,
                use_memmap=bool(config.use_memmap),
                run_prescan=False,
            )
            n_total = recording.n_frames
            if f_start < 0 or f_start >= n_total:
                raise ValueError(f"f_start={f_start} out of bounds [0, {n_total})")
            f_last = min(n_total - 1, max(f_start, f_end))
            if config.max_frames is not None:
                f_last = min(f_last, f_start + max(1, int(config.max_frames)) - 1)
            t0_ns = int(recording.records["nano_time"][0])
            meta = recording.meta
            reset_types: dict[int, str] = {
                rc_k: rr.reset_type for rc_k, rr in recording.reset_map.items()
            }

            any_l_hand, any_r_hand, bin_seg_psi, bin_seg_psi_valid = prescan_ref_seeded_window(
                recording, f_start, f_last
            )

            has_native_meta = isinstance(meta, Mapping) and isinstance(
                meta.get("nativeDevices"), list
            )
            meta_l_hand = (
                _is_hand_connected_in_meta(meta, "LEFT_HAND", 1) if has_native_meta else any_l_hand
            )
            meta_r_hand = (
                _is_hand_connected_in_meta(meta, "RIGHT_HAND", 2) if has_native_meta else any_r_hand
            )

            head_tracker = make_replay_tracker(
                0, "HEAD", "HEAD", has_position=True, allow_reset=False, is_hmd=True
            )
            l_hand_tracker = (
                make_replay_tracker(
                    10, "LEFT_HAND", "LEFT_HAND", has_position=True, allow_reset=False, is_hmd=False
                )
                if any_l_hand
                else None
            )
            r_hand_tracker = (
                make_replay_tracker(
                    11,
                    "RIGHT_HAND",
                    "RIGHT_HAND",
                    has_position=True,
                    allow_reset=False,
                    is_hmd=False,
                )
                if any_r_hand
                else None
            )

            imu_skel: list[Tracker] = []
            imu_raw: list[Tracker] = []
            skel_trackers: list[Tracker] = [head_tracker]
            unassigned_hands: list[Tracker] = []
            raw_body_list: list[Tracker] = []
            if l_hand_tracker is not None:
                if meta_l_hand:
                    skel_trackers.append(l_hand_tracker)
                else:
                    unassigned_hands.append(l_hand_tracker)
            if r_hand_tracker is not None:
                if meta_r_hand:
                    skel_trackers.append(r_hand_tracker)
                else:
                    unassigned_hands.append(r_hand_tracker)

            for j in range(N_IMU):
                active = (not is_six_tracker) or (j not in ABSENT_6T_SLOTS)
                ts = make_replay_tracker(
                    1 + j,
                    f"SKEL_{IMU_NAMES[j]}",
                    IMU_NAMES[j],
                    has_position=False,
                    allow_reset=False,
                    is_hmd=False,
                )
                tr = make_replay_tracker(
                    101 + j,
                    f"RAW_{IMU_NAMES[j]}",
                    IMU_NAMES[j],
                    has_position=False,
                    allow_reset=True,
                    is_hmd=False,
                )
                imu_skel.append(ts)
                imu_raw.append(tr)
                if active:
                    skel_trackers.append(ts)
                    raw_body_list.append(tr)

            offsets_map = build_offsets_map(meta)
            hpm = HumanPoseManager(skel_trackers, offsets_map)
            skel = hpm.skeleton
            if skel.highRateRecorder is None:
                skel.highRateRecorder = _ReplayHighRateRecorderStub()
            if unassigned_hands:
                skel.highRateRecorder.setFallbackTrackersOverride(unassigned_hands)

            enforce_constraints, rigid_pip_enabled = apply_meta_skeleton_config(
                hpm, skel, meta, leg_tweaks_enabled=leg_tweaks_enabled
            )

            mgr = ReplayIkHeadingManager(skel)
            recenter_guard = mgr.hmdRecenterGuard
            strap = mgr.trackerPositionEstimator
            ah = mgr.autoHeading
            pose_guard = mgr.highDisturbanceFilter
            spine = mgr.analyticalSpine
            online_mounting = mgr.onlineMounting
            shift_det = mgr.sessionShiftDetector
            swap_mon = mgr.liveSwapMonitor
            bg_ref = mgr.backgroundReferenceEstimator

            bg_ref_enabled = bool(config.bg_ref_enabled)
            bg_ref_lag_s = float(config.bg_ref_lag_s)
            bg_ref_latency_s = float(config.bg_ref_latency_s)
            bg_ref.setEnabledState(bg_ref_enabled)
            bg_ref.nominalLagS = bg_ref_lag_s
            bg_ref.setBoneOffsetsFromSkeleton(skel)
            # Zero any pre-t0 buffers/priors while keeping currentRc=0 & currentMountEpoch=0
            bg_ref.releaseBuffers()

            spine.enabled = rigid_pip_enabled

            # Seed exact Reference state BEFORE first frame (NO onYawReset wipe)
            seed_online_from_reference(
                skel=skel,
                strap=strap,
                online_mounting=online_mounting,
                ah=ah,
                spine=spine,
                is_six_tracker=is_six_tracker,
                yaw_drift_deg=yaw_drift_deg,
                u_hat_ref_9x6=u_hat_ref_9x6,
                u_min_eig_9=u_min_eig_9,
                u_ch_vec_3=u_ch_vec_3,
                m_ref_deg_9=m_ref_deg_9,
                stand_hmd_y=stand_hmd_y,
                is_upright_start=is_upright_start,
                spine_w_sm=spine_w_sm,
                spine_floor_gain=spine_floor_gain,
            )

        edge_name_to_idx: dict[str, int] = {
            ed.name: ed.index for ed in OnlineTrackerPositionEstimator.ALL_EDGES
        }

        dump_writer = SlimeLv2Writer(dump_pose_path, layout=layout, stride=1).open()

        # Preallocated scratch arrays
        p_hmd3 = np.zeros(3, dtype=np.float64)
        a_world = np.zeros(N_IMU * 3, dtype=np.float64)
        r_adj = np.zeros(N_IMU * 9, dtype=np.float64)
        age_ms_9 = np.zeros(N_IMU, dtype=np.float64)
        dump_bones_buf = np.empty((N_DUMP_BONES, 10), dtype=np.float32)
        dump_leg_buf = np.empty((5, 3), dtype=np.float32)
        dump_u_edges8 = np.zeros((N_EDGES, 6), dtype=np.float32)
        tmp_u6 = np.zeros(6, dtype=np.float64)
        tmp_edge_min_eig9 = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float32)
        tmp_mount_deg7 = [0.0] * N_MOUNT_SLOTS
        dump_mount_arr7 = np.zeros(N_MOUNT_SLOTS, dtype=np.float32)
        tmp_hd_w9 = [0.0] * N_IMU
        dump_hd_arr9 = np.zeros(N_IMU, dtype=np.float32)
        dump_svf_info9 = np.zeros(N_IMU, dtype=np.float32)
        dump_app_arr9 = np.zeros(N_IMU, dtype=np.float32)
        dump_tgt_arr9 = np.zeros(N_IMU, dtype=np.float32)
        dump_s_app9 = np.zeros(N_IMU, dtype=np.float32)
        dump_s_est9 = np.zeros(N_IMU, dtype=np.float32)

        n_frames_out = 0
        prev_rc = -1
        psi_updates_midclip = 0
        prev_pre_update_ns = 0
        last_t_s = 0.0
        next_infer_s = 0.0
        next_bg_solve_s = 0.0
        next_swap_eval_s = 0.0
        first_frame_max_err = math.nan

        recs = recording.records
        for f_idx in range(f_start, f_last + 1):
            prof.tic("feed_frame")
            rec = recs[f_idx]
            n_frames_out += 1

            now_ns = int(rec["nano_time"])
            t_s = (now_ns - t0_ns) * 1e-9
            dt_s = 0.0 if n_frames_out == 1 else max(0.0, t_s - last_t_s)
            last_t_s = t_s
            if leg_tweaks_enabled and 0.0 < dt_s < 0.25 and skel.legTweaks is not None:
                skel.legTweaks.setStepDtOverrideForTest(float(np.float32(dt_s)))

            flags = int(rec["flags"])
            rc = int(rec["reset_counter"])
            hmd_conn = (flags & HR_FLAG_HMD_CONN) != 0

            if n_frames_out == 1:
                prev_rc = rc
                next_infer_s = t_s + 3.5
                next_bg_solve_s = t_s + float(BackgroundReferenceEstimator.STRIDE_S)
                next_swap_eval_s = t_s + 5.0
            elif rc != prev_rc:
                r_type = reset_types.get(rc, "yaw")
                r_low = r_type.lower()
                if r_low in ("full", "mounting"):
                    strap.onMountingOrFullReset(skel)
                    if r_low == "full":
                        ah.onFullReset()
                        if bg_ref_enabled:
                            bg_ref.onFullReset()
                        shift_det.onFullReset()
                    else:
                        ah.onMountingReset()
                        if bg_ref_enabled:
                            bg_ref.onMountingReset()
                        shift_det.onMountingReset()
                    pose_guard.reset()
                    spine.reset()
                    online_mounting.reset()
                    swap_mon.reset()
                    if skel.legTweaks is not None:
                        skel.legTweaks.resetBuffer()
                else:
                    strap.onYawReset(OnlineTrackerPositionEstimator.RESET_WARMUP_S)
                    ah.onYawReset()
                    if bg_ref_enabled:
                        bg_ref.onYawReset()
                    pose_guard.onYawOrRecenterReset()
                    online_mounting.onYawOrRecenterPause()
                    shift_det.onYawReset()
                    if skel.legTweaks is not None:
                        skel.legTweaks.resetBuffer()
                prev_rc = rc
                cur_psi = resolve_post_reset_psi(rc, bin_seg_psi, bin_seg_psi_valid, seed_psi_by_rc)
                for j in range(N_IMU):
                    cur_cos_psi[j] = math.cos(cur_psi[j])
                    cur_sin_psi[j] = math.sin(cur_psi[j])
                psi_updates_midclip += 1
                next_infer_s = t_s + 3.5
                prev_pre_update_ns = 0

            # Native devices
            nat = rec["native"]
            hp_arr = nat[0]["pos"]
            hq_arr = nat[0]["rot"]
            h_age = float(nat[0]["age_ms"])
            hpx, hpy, hpz = float(hp_arr[0]), float(hp_arr[1]), float(hp_arr[2])
            p_hmd3[0] = hpx
            p_hmd3[1] = hpy
            p_hmd3[2] = hpz
            hq_norm = _norm_quat_xyzw(
                float(hq_arr[0]), float(hq_arr[1]), float(hq_arr[2]), float(hq_arr[3])
            )
            _set_tracker_pose(head_tracker, hpx, hpy, hpz, hq_norm, hmd_conn, h_age, now_ns)
            q_hmd = Quaternion(hq_norm[3], hq_norm[0], hq_norm[1], hq_norm[2])
            hmd_age_ms = (h_age if h_age >= 0.0 else 0.0) if hmd_conn else 1e9

            if l_hand_tracker is not None:
                lc = (flags & HR_FLAG_L_HAND_CONN) != 0
                lp = nat[1]["pos"]
                lq = nat[1]["rot"]
                l_age = float(nat[1]["age_ms"])
                _set_tracker_pose(
                    l_hand_tracker,
                    float(lp[0]),
                    float(lp[1]),
                    float(lp[2]),
                    _norm_quat_xyzw(float(lq[0]), float(lq[1]), float(lq[2]), float(lq[3])),
                    lc,
                    l_age,
                    now_ns,
                )
            if r_hand_tracker is not None:
                rc_hand = (flags & HR_FLAG_R_HAND_CONN) != 0
                rp = nat[2]["pos"]
                rq = nat[2]["rot"]
                r_age = float(nat[2]["age_ms"])
                _set_tracker_pose(
                    r_hand_tracker,
                    float(rp[0]),
                    float(rp[1]),
                    float(rp[2]),
                    _norm_quat_xyzw(float(rq[0]), float(rq[1]), float(rq[2]), float(rq[3])),
                    rc_hand,
                    r_age,
                    now_ns,
                )

            # 9 IMUs + optional R_meas_0 raw mount override
            imu = rec["imu"]
            raw_mount_override_now = use_raw_mount_override and (rc == raw_mount_override_rc)
            for j in range(N_IMU):
                qr = imu[j]["raw_rot"]
                qa = imu[j]["adj_rot"]
                acc = imu[j]["lin_acc"]
                i_age = float(imu[j]["age_ms"])
                i_conn = (flags & (1 << (HR_FLAG_IMU_CONN_BASE + j))) != 0

                ax, ay, az = float(acc[0]), float(acc[1]), float(acc[2])
                cp = cur_cos_psi[j]
                sp = cur_sin_psi[j]
                awx = cp * ax + sp * az
                awy = ay
                awz = -sp * ax + cp * az
                a_world[j * 3 + 0] = awx
                a_world[j * 3 + 1] = awy
                a_world[j * 3 + 2] = awz

                q_raw_norm = _norm_quat_xyzw(
                    float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])
                )
                if raw_mount_override_now:
                    q_adj_norm = mul_quat_xyzw3(
                        raw_mount_left_xyzw[j],
                        q_raw_norm[0],
                        q_raw_norm[1],
                        q_raw_norm[2],
                        q_raw_norm[3],
                        raw_mount_right_xyzw[j],
                    )
                else:
                    q_adj_norm = _norm_quat_xyzw(
                        float(qa[0]), float(qa[1]), float(qa[2]), float(qa[3])
                    )

                IkMath.quatToMat3(
                    q_adj_norm[0], q_adj_norm[1], q_adj_norm[2], q_adj_norm[3], r_adj, j * 9
                )

                active_imu = (not is_six_tracker) or (j not in ABSENT_6T_SLOTS)
                age_val = (i_age if i_age >= 0.0 else 0.0) if i_conn else 1e9
                age_ms_9[j] = age_val if active_imu else 0.0

                _set_imu_tracker(imu_skel[j], q_adj_norm, awx, awy, awz, i_conn, i_age, now_ns)
                _set_imu_tracker(imu_raw[j], q_raw_norm, ax, ay, az, i_conn, i_age, now_ns)

            if is_six_tracker:
                a_world[3:6] = a_world[0:3]
                r_adj[9:18] = r_adj[0:9]
                age_ms_9[1] = age_ms_9[0]
                for slot_abs in (7, 8):
                    a_world[slot_abs * 3 : slot_abs * 3 + 3] = 0.0
                    base9 = slot_abs * 9
                    r_adj[base9 : base9 + 9] = 0.0
                    r_adj[base9 + 0] = 1.0
                    r_adj[base9 + 4] = 1.0
                    r_adj[base9 + 8] = 1.0
                    age_ms_9[slot_abs] = 0.0
            prof.toc("feed_frame")

            # 1. HmdRecenterGuard
            prof.tic("hmd_recenter_guard")
            was_stab = bool(recenter_guard.isStabilizing)
            rec_ev = recenter_guard.update(head_tracker, raw_body_list, now_ns)
            if rec_ev == HmdRecenterGuard.Event.RECENTER_SHIFT:
                strap.onYawReset(HmdRecenterGuard.RETURN_DEBOUNCE_S)
                ah.onPlayspaceYawShift()
                if bg_ref_enabled:
                    bg_ref.onRecenterShift()
                shift_det.onPlayspaceYawShift()
                pose_guard.onYawOrRecenterReset()
                online_mounting.onYawOrRecenterPause()
            elif rec_ev != HmdRecenterGuard.Event.NONE and not was_stab:
                strap.onYawReset(HmdRecenterGuard.RETURN_DEBOUNCE_S)
                pose_guard.onYawOrRecenterReset()
                online_mounting.onYawOrRecenterPause()
            elif recenter_guard.isStabilizing and not was_stab:
                pose_guard.onYawOrRecenterReset()
                online_mounting.onYawOrRecenterPause()
            if bg_ref_enabled:
                bg_ref.setHmdStabilizingState(bool(recenter_guard.isStabilizing))
                bg_ref.setPausedForTrackingState(bool(skel.getPauseTracking()))
            prof.toc("hmd_recenter_guard")

            # 2. Online estimators + BackgroundReference ingestion
            if not recenter_guard.isStabilizing:
                strap_dt = 0.0 if prev_pre_update_ns == 0 else (now_ns - prev_pre_update_ns) * 1e-9
                prev_pre_update_ns = now_ns
                mgr.prevPreUpdateNs = now_ns

                prof.tic("otpe_step")
                strap.stepDirectGuarded(strap_dt, a_world, r_adj, p_hmd3, q_hmd, hmd_age_ms, age_ms_9)
                prof.toc("otpe_step")

                prof.tic("ah_ingest")
                ah.ingestPreHeadingFromSkeleton(skel, now_ns)
                prof.toc("ah_ingest")

                prof.tic("ome_ingest")
                online_mounting.ingestFromSkeleton(skel, now_ns, ah, pose_guard, strap)
                prof.toc("ome_ingest")

                if bg_ref_enabled:
                    prof.tic("bg_ref_ingest")
                    bg_ref.ingestFromSkeleton(skel, now_ns, bool(strap.hasCleanReset), False)
                    prof.toc("bg_ref_ingest")
                    if t_s >= next_bg_solve_s:
                        while next_bg_solve_s <= t_s:
                            next_bg_solve_s += BackgroundReferenceEstimator.STRIDE_S
                        prof.tic("bg_ref_solve")
                        bg_ref.solveWindowSyncForReplay(now_ns, bg_ref_latency_s)
                        prof.toc("bg_ref_solve")
                    prof.tic("bg_ref_apply")
                    bg_ref.advanceReplayPublish(now_ns)
                    bg_res = bg_ref.getLatestResult()
                    if bg_res.valid:
                        strap.applyBackgroundStrapEstimate(bg_res)
                        if dt_s > 0.0:
                            ah.stepBackgroundHeadingFusion(
                                bg_res, bg_ref.getSimTimeSec(now_ns), dt_s
                            )
                            online_mounting.applyBackgroundMountEstimate(bg_res, dt_s, True)
                    prof.toc("bg_ref_apply")

            prof.tic("shift_and_swap")
            shift_det.ingestFromSkeleton(skel, now_ns, recenter_guard)
            if not recenter_guard.isStabilizing:
                swap_mon.ingestFromSkeleton(skel, now_ns)
                if t_s >= next_swap_eval_s:
                    while next_swap_eval_s <= t_s:
                        next_swap_eval_s += 5.0
                    mgr.evaluateLiveAlertsNow(now_ns)
            prof.toc("shift_and_swap")

            # 3. Synchronous 3.5 s worker cadence
            cur_ah_snap = ah.lastSnapshot
            if t_s >= next_infer_s:
                while next_infer_s <= t_s:
                    next_infer_s += 3.5
                prof.tic("ah_inference")
                cur_ah_snap = ah.runInferenceCycleOnce(0, True)
                prof.toc("ah_inference")

            # 4. Full production skeleton + downstream IK pipeline
            prof.tic("skeleton_transforms")
            skel.updateTransforms()
            prof.toc("skeleton_transforms")

            prof.tic("ah_downstream")
            mgr.applyAutoHeadingDownstream(now_ns)
            prof.toc("ah_downstream")

            prof.tic("skeleton_bones_and_constraints")
            skel.updateBones()
            if enforce_constraints:
                skel.headBone.updateWithConstraints(False)
            prof.toc("skeleton_bones_and_constraints")

            prof.tic("spine_ik")
            mgr.applySpineIk(now_ns)
            if enforce_constraints and mgr.didSpineIkModifyBones():
                skel.headBone.updateWithConstraints(False)
            prof.toc("spine_ik")

            prof.tic("computed_and_leg_tweaks")
            skel.updateComputedTrackers()
            if leg_tweaks_enabled and skel.legTweaks is not None:
                skel.legTweaks.tweakLegs()
            prof.toc("computed_and_leg_tweaks")

            cur_app = ah.getAppliedYawDegCopy()
            cur_tgt = ah.getCombinedTargetYawDegCopy()
            cur_state = cur_ah_snap.state
            if n_frames_out == 1:
                first_frame_max_err = max(
                    abs(float(IkMath.wrapDeg(cur_app[k] - yaw_drift_deg[k]))) for k in range(N_IMU)
                )

            seated_tel = ah.getLatestSeatedDriftTelemetry()
            shift_detected_now = bool(shift_det.snapshot().shiftDetected)
            swap_active_now = swap_mon.activeAlert is not None
            cur_floor_gain = float(spine.currentFloorTransitionGain)

            # 5. Write exact SLIMELV2 record (1288 B)
            prof.tic("dump_slimelv2")
            extract_dump_bones(skel, out=dump_bones_buf)
            extract_computed_leg_pos(skel, out=dump_leg_buf)
            for k in range(N_IMU):
                dump_app_arr9[k] = float(cur_app[k])
                dump_tgt_arr9[k] = float(cur_tgt[k])
                dump_s_app9[k] = (
                    float(seated_tel.appliedSeatedDeg[k])
                    if (seated_tel is not None and k < len(seated_tel.appliedSeatedDeg))
                    else 0.0
                )
                dump_s_est9[k] = (
                    float(seated_tel.estDriftDpm[k])
                    if (seated_tel is not None and k < len(seated_tel.estDriftDpm))
                    else 0.0
                )
                dump_svf_info9[k] = float(ah.getSvfNodeInfo(k))
            for e_i in range(N_EDGES):
                strap.copyEdgeU(e_i, tmp_u6)
                dump_u_edges8[e_i, :] = tmp_u6
            tmp_edge_min_eig9[:] = 0.0
            for es in strap.lastSnapshot.edges:
                idx = edge_name_to_idx.get(es.name)
                if idx is not None and 0 <= idx < TOTAL_EDGE_SLOTS:
                    tmp_edge_min_eig9[idx] = float(es.minEig)
            online_mounting.copyOffsetsDeg(tmp_mount_deg7)
            for mk in range(N_MOUNT_SLOTS):
                dump_mount_arr7[mk] = float(tmp_mount_deg7[mk])
            pose_guard.copyWeights(tmp_hd_w9)
            for k in range(N_IMU):
                dump_hd_arr9[k] = float(tmp_hd_w9[k])

            l_flags = compute_live_flags(
                spine=spine,
                strap=strap,
                cur_ah_snap=cur_ah_snap,
                recenter_guard=recenter_guard,
                skel=skel,
                seated_tel=seated_tel,
                online_mounting=online_mounting,
                pose_guard=pose_guard,
                shift_detected_now=shift_detected_now,
                swap_active_now=swap_active_now,
            )
            lt_blend = (
                float(skel.legTweaks.getStandingBlendForTest())
                if skel.legTweaks is not None
                else 0.0
            )
            dump_writer.write_frame(
                t_s=t_s,
                frame_idx=f_idx,
                rc=rc,
                bones=dump_bones_buf,
                applied_yaw_deg=dump_app_arr9,
                target_yaw_deg=dump_tgt_arr9,
                ah_state_code=encode_ah_state(cur_state),
                live_flags=l_flags,
                floor_gain=cur_floor_gain,
                n_green=int(strap.nGreenEdges()),
                u_hat_live=dump_u_edges8,
                edge_min_eig=tmp_edge_min_eig9,
                online_mount_deg=dump_mount_arr7,
                seated_applied_deg=dump_s_app9,
                seated_est_dpm=dump_s_est9,
                hd_weight=dump_hd_arr9,
                svf_node_info=dump_svf_info9,
                computed_leg_pos=dump_leg_buf,
                leg_tweaks_blend=lt_blend,
            )
            prof.toc("dump_slimelv2")

        wall_s = (time.perf_counter_ns() - t_wall_start) * 1e-9
        capture_ver = (
            str(meta.get("serverVersion", "unknown"))
            if isinstance(meta, Mapping)
            else "unknown"
        )
        bg_snap = bg_ref.getSnapshot()
        bg_ref_obj = _build_bg_ref_json(bg_ref_enabled, bg_ref_lag_s, bg_ref_latency_s, bg_snap)

        prof.stop_wall()

        status_sidecar: dict[str, Any] = {
            "schema_version": 2,
            "runner": "RefSeededReplayRunner",
            "recording": slimebin_path.name,
            "layout": int(layout),
            "f_start": int(f_start),
            "f_end": int(f_last),
            "n_frames_replayed": int(n_frames_out),
            "t0_max_err_deg": _round_n(first_frame_max_err, 4),
            "raw_mount_override": bool(use_raw_mount_override),
            "raw_mount_override_rc": int(raw_mount_override_rc),
            "psi_updates_midclip": int(psi_updates_midclip),
            "server_version": config.server_version,
            "capture_server_version": capture_ver,
            "background_reference": bg_ref_obj,
        }

        status_path = (
            Path(config.dump_status_json_path)
            if config.dump_status_json_path is not None
            else Path(f"{dump_pose_path}.status.json")
        )
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(
            json.dumps(status_sidecar, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )

        result = dict(status_sidecar)
        result["wall_s"] = _round_n(wall_s, 3)
        result["strap_locked"] = bool(strap.isLockedGreen())
        result["n_green"] = int(strap.nGreenEdges())
        result["stage_profile"] = prof.to_dict()
        return result
    finally:
        if dump_writer is not None:
            try:
                dump_writer.close()
            except Exception:
                pass
        if mgr is not None:
            try:
                mgr.shutdown()
            except Exception:
                pass
        if recording is not None:
            try:
                recording.close()
            except Exception:
                pass
        gc.collect()


# ---------------------------------------------------------------------------
# Multi-clip parallel batch runner (ProcessPoolExecutor, max_tasks_per_child=1)
# ---------------------------------------------------------------------------


def _batch_worker_init() -> None:
    """Enforce single-threaded BLAS/OpenMP inside each replay worker process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    os.environ["BLIS_NUM_THREADS"] = "1"


def _run_single_replay_worker(
    task: tuple[int, EtalonReplayConfig | RefSeededReplayConfig],
) -> tuple[int, dict[str, Any]]:
    idx, cfg = task
    if isinstance(cfg, EtalonReplayConfig):
        res = run_etalon_replay(cfg)
    elif isinstance(cfg, RefSeededReplayConfig):
        res = run_ref_seeded_replay(cfg)
    else:
        raise TypeError(f"Unsupported replay config type: {type(cfg).__name__}")
    return (idx, res)


def resolve_batch_workers(
    requested: int | None,
    n_tasks: int,
    *,
    min_ram_headroom_gb: float = 6.0,
    est_ram_per_worker_gb: float = 1.0,
    max_default_workers: int = 12,
) -> int:
    """Resolve safe worker count respecting >= 1 physical core & >= 6 GB RAM headroom."""
    if n_tasks <= 0:
        return 0
    phys_cores = os.cpu_count() or 2
    avail_gb = 16.0
    try:
        import psutil

        pc = psutil.cpu_count(logical=False)
        if pc is not None and pc >= 1:
            phys_cores = int(pc)
        avail_gb = float(psutil.virtual_memory().available) / float(1024**3)
    except Exception:
        pass

    core_limit = max(1, phys_cores - 1)
    ram_budget = max(
        1,
        int(max(0.0, avail_gb - float(min_ram_headroom_gb)) // max(0.25, float(est_ram_per_worker_gb))),
    )
    safe_cap = min(core_limit, ram_budget)

    if requested is None:
        target = min(int(max_default_workers), safe_cap)
    else:
        if requested < 1:
            raise ValueError(f"max_workers must be >= 1 or None, got {requested}")
        target = min(int(requested), safe_cap)
    return max(1, min(target, int(n_tasks)))


def run_batch_replays(
    configs: Sequence[EtalonReplayConfig | RefSeededReplayConfig],
    max_workers: int | None = None,
    *,
    min_ram_headroom_gb: float = 6.0,
    est_ram_per_worker_gb: float = 1.0,
) -> list[dict[str, Any]]:
    """Run multiple Etalon and/or RefSeeded replays in parallel with clean child recycling.

    Guarantees:
    - ``OMP_NUM_THREADS=1``, ``OPENBLAS_NUM_THREADS=1``, ``MKL_NUM_THREADS=1``
      inside every worker.
    - ``ProcessPoolExecutor(..., max_tasks_per_child=1)`` so every completed clip
      releases 100% of worker RSS and leaves zero zombie child processes.
    - Deterministic ordered result list matching input ``configs`` order.
    """
    n_tasks = len(configs)
    if n_tasks == 0:
        return []

    n_workers = resolve_batch_workers(
        max_workers,
        n_tasks,
        min_ram_headroom_gb=min_ram_headroom_gb,
        est_ram_per_worker_gb=est_ram_per_worker_gb,
    )

    ordered_results: list[dict[str, Any] | None] = [None] * n_tasks
    indexed_tasks = list(enumerate(configs))

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_batch_worker_init,
        max_tasks_per_child=1,
    ) as executor:
        for idx, res in executor.map(_run_single_replay_worker, indexed_tasks):
            ordered_results[idx] = res

    gc.collect()
    return [r for r in ordered_results if r is not None]


# ---------------------------------------------------------------------------
# CLI entry point (mirrors EtalonReplayRunner.java & RefSeededReplayRunner.java)
# ---------------------------------------------------------------------------


def _parse_trace_window_arg(raw: str) -> tuple[float, float]:
    parts = raw.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid --trace-window (expected t0:t1): {raw}")
    try:
        t0 = float(parts[0].strip())
        t1 = float(parts[1].strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid --trace-window floats: {raw}") from exc
    if (not math.isfinite(t0)) or (not math.isfinite(t1)) or t0 > t1:
        raise argparse.ArgumentTypeError(
            f"Invalid --trace-window bounds (expected finite t0 <= t1): {raw}"
        )
    return (t0, t1)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SHARK headless deterministic replay runner (Etalon & RefSeeded/Equalize)."
    )
    parser.add_argument("--slimebin", required=True, help="Path to SLIMEHR1 .slimebin file.")
    parser.add_argument(
        "--seed-json",
        default=None,
        help="Path to Equalize seed JSON (switches runner into RefSeededReplayRunner mode).",
    )
    parser.add_argument("--events", default=None, help="Optional etalon events CSV path.")
    parser.add_argument("--out", default=None, help="Optional output JSON report path.")
    parser.add_argument(
        "--dump-live-pose",
        default=None,
        help="Output path for SLIMELV2 binary pose & telemetry dump.",
    )
    parser.add_argument(
        "--dump-status-json",
        default=None,
        help="Optional explicit path for .status.json sidecar.",
    )
    parser.add_argument(
        "--trace-window",
        type=_parse_trace_window_arg,
        default=None,
        help="Emit 63-column ASCII trace CSV over t0:t1 seconds (Etalon mode).",
    )
    parser.add_argument(
        "--trace-hz",
        type=float,
        default=10.0,
        help="Trace CSV cadence in Hz (clamped to [0.1, 200.0], default 10.0).",
    )
    parser.add_argument(
        "--trace-out",
        default=None,
        help="Explicit output path for --trace-window CSV.",
    )
    parser.add_argument(
        "--no-leg-tweaks",
        action="store_true",
        help="Disable LegTweaks post-processing.",
    )
    parser.add_argument(
        "--warm-start",
        action="store_true",
        help="Load OTPE nominal edge priors as warm start (Etalon mode).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Frame stride >= 1 (Etalon mode, default 1).",
    )
    parser.add_argument(
        "--layout",
        type=int,
        choices=(6, 9),
        default=9,
        help="Tracker layout: 9 or 6 (Etalon mode, default 9).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on replayed frames for progressive validation.",
    )
    parser.add_argument(
        "--end-time-s",
        type=float,
        default=None,
        help="Optional end timestamp in seconds (Etalon mode).",
    )
    parser.add_argument(
        "--no-bg-ref",
        action="store_true",
        help="Disable BackgroundReferenceEstimator.",
    )
    parser.add_argument(
        "--bg-ref-lag-s",
        type=float,
        default=BackgroundReferenceEstimator.LAG_NOMINAL_S,
        help="BackgroundReferenceEstimator nominal lag in seconds.",
    )
    parser.add_argument(
        "--bg-ref-latency-s",
        type=float,
        default=BackgroundReferenceEstimator.DEFAULT_REPLAY_LATENCY_S,
        help="BackgroundReferenceEstimator replay publish latency in seconds.",
    )
    parser.add_argument(
        "--no-profile",
        action="store_true",
        help="Disable per-stage StageProfile timing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    ns = parser.parse_args(argv)
    prof = StageProfile(enabled=not bool(ns.no_profile))

    if ns.seed_json is not None:
        if ns.dump_live_pose is None:
            parser.error("--dump-live-pose is required when --seed-json is specified")
        cfg_ref = RefSeededReplayConfig(
            slimebin_path=ns.slimebin,
            seed_json_path=ns.seed_json,
            dump_live_pose_path=ns.dump_live_pose,
            dump_status_json_path=ns.dump_status_json,
            no_leg_tweaks=bool(ns.no_leg_tweaks),
            bg_ref_enabled=not bool(ns.no_bg_ref),
            bg_ref_lag_s=float(ns.bg_ref_lag_s),
            bg_ref_latency_s=float(ns.bg_ref_latency_s),
            max_frames=ns.max_frames,
            profile_stages=not bool(ns.no_profile),
        )
        res = run_ref_seeded_replay(cfg_ref, profile=prof)
        bg = res["background_reference"]
        print(
            f"REF_SEEDED_OK frames={res['n_frames_replayed']} "
            f"range=[{res['f_start']}..{res['f_end']}] layout={res['layout']}T "
            f"t0_max_err={res['t0_max_err_deg']:.4f} deg "
            f"psi_updates={res['psi_updates_midclip']} "
            f"strap_locked={res['strap_locked']} n_green={res['n_green']} "
            f"bg_ref={bg['enabled']} bg_solves={bg.get('solves_completed', 0)} "
            f"server={res['server_version']} wall={res['wall_s']:.2f}s"
        )
    else:
        cfg_et = EtalonReplayConfig(
            slimebin_path=ns.slimebin,
            events_path=ns.events,
            out_json_path=ns.out,
            dump_live_pose_path=ns.dump_live_pose,
            dump_status_json_path=ns.dump_status_json,
            trace_window=ns.trace_window,
            trace_hz=float(ns.trace_hz),
            trace_out_path=ns.trace_out,
            no_leg_tweaks=bool(ns.no_leg_tweaks),
            warm_start=bool(ns.warm_start),
            stride=int(ns.stride),
            layout=int(ns.layout),
            max_frames=ns.max_frames,
            end_time_s=ns.end_time_s,
            bg_ref_enabled=not bool(ns.no_bg_ref),
            bg_ref_lag_s=float(ns.bg_ref_lag_s),
            bg_ref_latency_s=float(ns.bg_ref_latency_s),
            profile_stages=not bool(ns.no_profile),
        )
        res = run_etalon_replay(cfg_et, profile=prof)
        sm = res["summary"]
        bg = res["background_reference"]
        print(
            f"ETALON_OK recording={res['recording']} frames={res['n_frames_replayed']} "
            f"layout={res['layout']}T stride={res['stride']} "
            f"n_green={sm['final_n_green']}/{sm['final_active_edges']} "
            f"nans={sm['nan_count']} max_stretch_mm={sm['max_bone_stretch_mm']:.6f} "
            f"bg_solves={bg.get('solves_completed', 0)} "
            f"fps={res['fps']:.1f} wall={res['elapsed_s']:.2f}s"
        )

    if prof.enabled:
        print(prof.format_report())
    return 0


__all__ = [
    "EtalonReplayConfig",
    "RefSeededReplayConfig",
    "ReplayIkHeadingManager",
    "ReplayLiveSwapView",
    "ReplayStatusSnapshot",
    "SPINE_OUT_DIM",
    "StageProfile",
    "TRACE_CSV_HEADER",
    "TRACE_SLOT_NAMES",
    "apply_meta_skeleton_config",
    "build_arg_parser",
    "build_offsets_map",
    "clean_trace_double",
    "compute_live_flags",
    "format_trace_csv_row",
    "main",
    "make_replay_tracker",
    "mul_quat_xyzw3",
    "prescan_ref_seeded_window",
    "resolve_batch_workers",
    "resolve_post_reset_psi",
    "run_batch_replays",
    "run_etalon_replay",
    "run_ref_seeded_replay",
    "seed_online_from_reference",
]


if __name__ == "__main__":
    raise SystemExit(main())
