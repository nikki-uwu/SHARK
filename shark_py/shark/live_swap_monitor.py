"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.LiveSwapMonitor``.

Mirrors SlimeVR-Server @ 0b6adc1a4:
  - dev/slimevr/tracking/processor/ik/BlindTrackerAutoId.kt (LiveSwapMonitor L3661-4602)
  - dev/slimevr/tracking/processor/ik/IkCaptureBuffer.kt (HandFallbackCache L320-367)
  - dev/slimevr/tracking/processor/ik/ContinuousMountingCalibrator.kt (fillSkeletonTrackers L481-493)
  - dev/slimevr/tracking/processor/ik/IkHeadingManager.kt (applyLiveSwapFix L1468-1509)
  - dev/slimevr/tracking/processor/skeleton/HighRateRecorder.kt (resolveControllerTracker L250-357)

Uses plain scalar FP64 for per-tick ``ingestFromSkeleton`` / motion-detection logic
and pre-allocated NumPy ``float64`` / ``int32`` / ``bool`` ring and evaluation buffers
(zero Python lists in hot numeric math).
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from shark_py.shark.blind_tracker_auto_id import (
    BlindTrackerAutoId,
    EvalWorkspace,
    Topology,
)

try:
    from shark_py.shark.blind_tracker_auto_id import (
        SwapAlert,
        SwapCandidate,
    )
except ImportError:  # pragma: no cover - fallback if dataclasses are nested or omitted

    @dataclass(frozen=True)
    class SwapCandidate:  # type: ignore[no-redef]
        roleA: int
        roleB: int
        label: str
        gapScore: float
        reason: str

    @dataclass(frozen=True)
    class SwapAlert:  # type: ignore[no-redef]
        candidates: list[SwapCandidate]
        primary: SwapCandidate
        message: str
        timestampS: float
        snrLr: float
        wSignedCm: float
        snrUa: float
        wUaCm: float
        treeGapScore: float


try:
    from shark_py.shark.ik_heading_manager import IkDefaults
except ImportError:  # pragma: no cover - fallback matching IkDefaults.kt @ 0b6adc1a4

    class IkDefaults:  # type: ignore[no-redef]
        """Fallback mirror of ``IkDefaults.kt`` constants and tracker predicates."""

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

        O24_COUNT: int = 24
        O24_IDENTITY: int = 0
        O24_RZ_90: int = 1
        O24_RZ_180: int = 2
        O24_RZ_270: int = 3

        @staticmethod
        def isTrackerLive(t: Any) -> bool:
            return t is not None and bool(t.status.sendData)

        @staticmethod
        def isExternal6DofOptical(t: Any) -> bool:
            return t is not None and bool(t.isExternal6DofOpticalFlag)

        @staticmethod
        def isPhysicalBodyImuBase(t: Any) -> bool:
            return t is not None and bool(t.isPhysicalBodyImuBaseFlag)

        @staticmethod
        def isPhysicalImuWithAccel(t: Any) -> bool:
            return t is not None and bool(t.isPhysicalImuWithAccelFlag)

        @staticmethod
        def softPacketAgeMs(tracker: Any) -> float:
            if tracker is None:
                return 20.0
            return float(tracker.softPacketAgeMs())

        @staticmethod
        def hardPacketAgeMs(tracker: Any) -> float:
            if tracker is None:
                return 50.0
            return float(tracker.hardPacketAgeMs())


try:
    from shark_py.shark.bg_reference_estimator import CooperativePacer
except ImportError:  # pragma: no cover - fallback matching CooperativePacer.kt @ 0b6adc1a4

    class CooperativePacer:  # type: ignore[no-redef]
        """Minimal deterministic fallback for ``CooperativePacer.kt``."""

        DEFAULT_BUDGET_NS: int = 350_000
        DEFAULT_PARK_NS: int = 12_000_000
        DEFAULT_CHECK_STRIDE: int = 8

        def __init__(
            self,
            budgetNs: int = DEFAULT_BUDGET_NS,
            parkNs: int = DEFAULT_PARK_NS,
            checkStride: int = DEFAULT_CHECK_STRIDE,
        ) -> None:
            if budgetNs <= 0:
                raise ValueError(f"budgetNs must be positive, got {budgetNs}")
            if parkNs <= 0:
                raise ValueError(f"parkNs must be positive, got {parkNs}")
            if checkStride <= 0:
                raise ValueError(f"checkStride must be positive, got {checkStride}")
            self.budgetNs: int = int(budgetNs)
            self.parkNs: int = int(parkNs)
            self.checkStride: int = int(checkStride)
            self._expectedEpoch: int = 0
            self._sliceStartNs: int = 0
            self._checkCounter: int = 0
            self._passActive: bool = False
            self.slices: int = 0
            self.totalWorkNs: int = 0
            self.maxSliceNs: int = 0
            self.totalParkNs: int = 0
            self.yieldCount: int = 0

        def beginPass(self, epoch: int) -> None:
            self._expectedEpoch = int(epoch)
            self._checkCounter = 0
            self.slices = 0
            self.totalWorkNs = 0
            self.maxSliceNs = 0
            self.totalParkNs = 0
            self.yieldCount = 0
            self._sliceStartNs = time.monotonic_ns()
            self._passActive = True

        def shouldAbort(self, epoch_or_source: Any, currentEpoch: Optional[int] = None) -> bool:
            if currentEpoch is not None:
                return int(currentEpoch) != int(epoch_or_source)
            if hasattr(epoch_or_source, "get"):
                return int(epoch_or_source.get()) != self._expectedEpoch
            return int(epoch_or_source) != self._expectedEpoch

        def maybeYield(self, epoch_or_source: Any = None) -> bool:
            if epoch_or_source is None:
                cur_epoch = self._expectedEpoch
            elif hasattr(epoch_or_source, "get"):
                cur_epoch = int(epoch_or_source.get())
            else:
                cur_epoch = int(epoch_or_source)
            if cur_epoch != self._expectedEpoch:
                return True
            if not self._passActive:
                self._sliceStartNs = time.monotonic_ns()
                self._passActive = True
                self._checkCounter = 0
                return False
            next_count = self._checkCounter + 1
            if next_count < self.checkStride:
                self._checkCounter = next_count
                return False
            self._checkCounter = 0
            now_ns = time.monotonic_ns()
            elapsed_ns = now_ns - self._sliceStartNs
            if elapsed_ns < self.budgetNs:
                return False
            self.slices += 1
            self.totalWorkNs += elapsed_ns
            if elapsed_ns > self.maxSliceNs:
                self.maxSliceNs = elapsed_ns
            t_park_start = time.monotonic_ns()
            time.sleep(self.parkNs * 1e-9)
            t_park_end = time.monotonic_ns()
            self.totalParkNs += max(0, t_park_end - t_park_start)
            self.yieldCount += 1
            self._sliceStartNs = t_park_end
            if hasattr(epoch_or_source, "get"):
                return int(epoch_or_source.get()) != self._expectedEpoch
            return cur_epoch != self._expectedEpoch

        def endPass(self) -> None:
            if not self._passActive:
                return
            now_ns = time.monotonic_ns()
            elapsed_ns = max(0, now_ns - self._sliceStartNs)
            self.slices += 1
            self.totalWorkNs += elapsed_ns
            if elapsed_ns > self.maxSliceNs:
                self.maxSliceNs = elapsed_ns
            self._passActive = False


# ---------------------------------------------------------------------------
# Thread-safe AtomicLong mirror (java.util.concurrent.atomic.AtomicLong)
# ---------------------------------------------------------------------------


class AtomicLong:
    """Thread-safe 64-bit integer counter matching ``java.util.concurrent.atomic.AtomicLong``."""

    __slots__ = ("_lock", "_value")

    def __init__(self, initial: int = 0) -> None:
        self._lock = threading.Lock()
        self._value: int = int(initial)

    def get(self) -> int:
        with self._lock:
            return self._value

    def set(self, new_value: int) -> None:
        with self._lock:
            self._value = int(new_value)

    def incrementAndGet(self) -> int:
        with self._lock:
            self._value += 1
            return self._value

    def addAndGet(self, delta: int) -> int:
        with self._lock:
            self._value += int(delta)
            return self._value


# ---------------------------------------------------------------------------
# Hand/controller fallback resolution (HighRateRecorder.kt + IkCaptureBuffer.kt)
# ---------------------------------------------------------------------------

_NON_CONTROLLER_TOKENS: tuple[str, ...] = (
    "foot",
    "knee",
    "waist",
    "hip",
    "chest",
    "elbow",
    "shoulder",
    "ankle",
    "shin",
    "thigh",
    "pelvis",
    "back",
)
_TRACKER_PUCK_TOKENS: tuple[str, ...] = (
    "vive_tracker",
    "vive tracker",
    "tundra",
    "lhr-",
)
_CONTROLLER_ALLOW_TOKENS: tuple[str, ...] = (
    "controller",
    "ctrl",
    "hand",
    "knuckles",
    "touch",
    "wand",
    "quest",
    "index",
    "roy",
    "oculus",
    "pico",
)


def _contains_any_token(text: Optional[str], tokens: tuple[str, ...]) -> bool:
    if not text:
        return False
    low = text.lower()
    for tok in tokens:
        if tok in low:
            return True
    return False


def _is_steamvr_origin(tracker: Any) -> bool:
    dev = getattr(tracker, "device", None)
    if dev is None:
        return False
    origin = getattr(dev, "origin", None)
    if origin is None:
        return False
    name = getattr(origin, "name", None)
    if isinstance(name, str):
        return name.upper() == "STEAMVR"
    return str(origin).upper() == "STEAMVR"


def _is_target_hand_position(pos: Any, wantLeft: bool) -> bool:
    if pos is None:
        return False
    target_name = "LEFT_HAND" if wantLeft else "RIGHT_HAND"
    name = getattr(pos, "name", None)
    if isinstance(name, str):
        return name == target_name
    return str(pos) == target_name


def resolveFallbackController(
    wantLeft: bool,
    allTrackers: Optional[Sequence[Any]],
    exclude: Any = None,
) -> Any:
    """Mirror of ``HighRateRecorder.resolveFallbackController`` (L307-357)."""
    if allTrackers is None:
        return None
    side_token = "left" if wantLeft else "right"
    short_token = "handl" if wantLeft else "handr"
    other_token = "right" if wantLeft else "left"
    other_short = "handr" if wantLeft else "handl"

    first_matched_non_steam: Any = None
    first_pos_only_steam: Any = None
    for t in allTrackers:
        if (
            t is exclude
            or t is None
            or t.isInternal
            or t.isHmd
            or (not t.hasPosition)
            or (not t.status.sendData)
        ):
            continue
        pos = t.trackerPosition
        is_target_pos = _is_target_hand_position(pos, wantLeft)
        if pos is not None and not is_target_pos:
            continue
        is_steam = _is_steamvr_origin(t)
        n = getattr(t, "name", "") or ""
        d = getattr(t, "displayName", "") or ""
        if _contains_any_token(n, _NON_CONTROLLER_TOKENS) or _contains_any_token(
            d, _NON_CONTROLLER_TOKENS
        ):
            continue
        has_ctrl_token = _contains_any_token(n, _CONTROLLER_ALLOW_TOKENS) or _contains_any_token(
            d, _CONTROLLER_ALLOW_TOKENS
        )
        if (not has_ctrl_token) and (
            _contains_any_token(n, _TRACKER_PUCK_TOKENS)
            or _contains_any_token(d, _TRACKER_PUCK_TOKENS)
        ):
            continue
        if (not is_target_pos) and (not has_ctrl_token):
            continue

        n_low = n.lower()
        d_low = d.lower()
        matches_other = (
            (other_token in n_low)
            or (other_token in d_low)
            or (other_short in n_low)
            or (other_short in d_low)
        )
        matches_side = (not matches_other) and (
            (side_token in n_low)
            or (side_token in d_low)
            or (short_token in n_low)
            or (short_token in d_low)
        )
        if matches_side:
            if is_steam:
                return t
            if first_matched_non_steam is None:
                first_matched_non_steam = t
        elif is_target_pos:
            if is_steam and first_pos_only_steam is None:
                first_pos_only_steam = t
            if (not is_steam) and first_matched_non_steam is None:
                first_matched_non_steam = t

    return first_pos_only_steam if first_pos_only_steam is not None else first_matched_non_steam


def resolveControllerTracker(
    skeleton: Any,
    wantLeft: bool,
    exclude: Any = None,
    allTrackersOverride: Optional[Sequence[Any]] = None,
) -> Any:
    """Mirror of ``HighRateRecorder.resolveControllerTracker`` (L292-304)."""
    assigned = skeleton.leftHandTracker if wantLeft else skeleton.rightHandTracker
    if (
        assigned is not None
        and assigned is not exclude
        and assigned.hasPosition
        and assigned.status.sendData
    ):
        return assigned

    all_trackers = allTrackersOverride
    if all_trackers is None:
        hrr = getattr(skeleton, "highRateRecorder", None)
        if hrr is not None:
            all_trackers = getattr(hrr, "fallbackTrackersOverride", None)
    if all_trackers is None:
        hpm = getattr(skeleton, "humanPoseManager", None)
        srv = getattr(hpm, "server", None) if hpm is not None else None
        if srv is not None:
            all_trackers = getattr(srv, "allTrackers", None)
    return resolveFallbackController(
        wantLeft=wantLeft,
        allTrackers=all_trackers,
        exclude=exclude,
    )


class HandFallbackCache:
    """Zero-allocation hand/controller fallback resolver (``IkCaptureBuffer.kt`` L320-367)."""

    FALLBACK_LOOKUP_INTERVAL_NS: int = 500_000_000

    __slots__ = (
        "_cachedFallbackL",
        "_cachedFallbackR",
        "_lastCtrlLookupNs",
        "_hasCtrlLookup",
        "resolvedL",
        "resolvedR",
    )

    def __init__(self) -> None:
        self._cachedFallbackL: Any = None
        self._cachedFallbackR: Any = None
        self._lastCtrlLookupNs: int = 0
        self._hasCtrlLookup: bool = False
        self.resolvedL: Any = None
        self.resolvedR: Any = None

    def clear(self) -> None:
        self._cachedFallbackL = None
        self._cachedFallbackR = None
        self._lastCtrlLookupNs = 0
        self._hasCtrlLookup = False
        self.resolvedL = None
        self.resolvedR = None

    def resolve(self, skeleton: Any, nowNs: int) -> None:
        l_hand = skeleton.leftHandTracker
        r_hand = skeleton.rightHandTracker
        if l_hand is None or r_hand is None:
            hrr = getattr(skeleton, "highRateRecorder", None)
            fb_list = getattr(hrr, "fallbackTrackersOverride", None) if hrr is not None else None
            if fb_list is not None:
                if l_hand is None:
                    l_hand = resolveControllerTracker(
                        skeleton, wantLeft=True, exclude=r_hand, allTrackersOverride=fb_list
                    )
                if r_hand is None:
                    r_hand = resolveControllerTracker(
                        skeleton, wantLeft=False, exclude=l_hand, allTrackersOverride=fb_list
                    )
            else:
                if (
                    self._cachedFallbackL is not None
                    and not self._cachedFallbackL.status.sendData
                ):
                    self._cachedFallbackL = None
                if (
                    self._cachedFallbackR is not None
                    and not self._cachedFallbackR.status.sendData
                ):
                    self._cachedFallbackR = None
                if (not self._hasCtrlLookup) or (
                    (nowNs - self._lastCtrlLookupNs) >= self.FALLBACK_LOOKUP_INTERVAL_NS
                ):
                    self._lastCtrlLookupNs = nowNs
                    self._hasCtrlLookup = True
                    if l_hand is None:
                        self._cachedFallbackL = resolveControllerTracker(
                            skeleton, wantLeft=True, exclude=r_hand
                        )
                    if r_hand is None:
                        excl_r = l_hand if l_hand is not None else self._cachedFallbackL
                        self._cachedFallbackR = resolveControllerTracker(
                            skeleton, wantLeft=False, exclude=excl_r
                        )
                if l_hand is None:
                    l_hand = self._cachedFallbackL
                if r_hand is None:
                    r_hand = self._cachedFallbackR
        self.resolvedL = l_hand
        self.resolvedR = r_hand


# ---------------------------------------------------------------------------
# Skeleton tracker slot mapping (ContinuousMountingCalibrator.kt L481-495)
# ---------------------------------------------------------------------------


def fillSkeletonTrackers(skeleton: Any, dst: list[Any]) -> None:
    """Populate 9-slot SHARK tracker array from ``HumanSkeleton`` (L481-493)."""
    hip = skeleton.hipTracker
    waist = skeleton.waistTracker
    dst[0] = hip if hip is not None else waist
    dst[1] = waist if hip is not None else None
    chest = skeleton.chestTracker
    dst[2] = chest if chest is not None else skeleton.upperChestTracker
    dst[3] = skeleton.leftUpperLegTracker
    dst[4] = skeleton.rightUpperLegTracker
    dst[5] = skeleton.leftLowerLegTracker
    dst[6] = skeleton.rightLowerLegTracker
    dst[7] = skeleton.leftUpperArmTracker
    dst[8] = skeleton.rightUpperArmTracker


def getSkeletonTrackers(skeleton: Any) -> list[Any]:
    """Return a fresh 9-element list of SHARK body trackers from ``HumanSkeleton``."""
    dst: list[Any] = [None] * IkDefaults.NUM_IMUS
    fillSkeletonTrackers(skeleton, dst)
    return dst


def _collect_all_trackers_for_sync(skeleton: Any, extra_trackers: Sequence[Any]) -> list[Any]:
    """Mirror of ``FirstTimeSetupCalibrator.collectAllTrackersForSync`` (L106-125)."""
    out: list[Any] = []
    seen_ids: set[int] = set()

    def _add_unique(tr: Any) -> None:
        if tr is None:
            return
        oid = id(tr)
        if oid not in seen_ids:
            seen_ids.add(oid)
            out.append(tr)

    slot_attrs = (
        "headTracker",
        "neckTracker",
        "upperChestTracker",
        "chestTracker",
        "waistTracker",
        "hipTracker",
        "leftUpperLegTracker",
        "rightUpperLegTracker",
        "leftLowerLegTracker",
        "rightLowerLegTracker",
        "leftFootTracker",
        "rightFootTracker",
        "leftShoulderTracker",
        "rightShoulderTracker",
        "leftUpperArmTracker",
        "rightUpperArmTracker",
        "leftLowerArmTracker",
        "rightLowerArmTracker",
        "leftHandTracker",
        "rightHandTracker",
    )
    for attr in slot_attrs:
        _add_unique(getattr(skeleton, attr, None))
    for tr in extra_trackers:
        _add_unique(tr)
    return out


def applySwapToSkeleton(
    skeleton: Any,
    roleA: int,
    roleB: int,
    allTrackers: Optional[Sequence[Any]] = None,
) -> bool:
    """Swap assigned ``trackerPosition`` for two SHARK roles on ``skeleton``.

    Mirrors ``IkHeadingManager.applyLiveSwapFix`` (L1471-1507). Returns ``True``
    if the swap was applied and synced into ``skeleton``.
    """
    if not (0 <= roleA < IkDefaults.NUM_IMUS and 0 <= roleB < IkDefaults.NUM_IMUS):
        return False
    if roleA == roleB:
        return False
    trackers_arr = getSkeletonTrackers(skeleton)
    tr_a = trackers_arr[roleA]
    tr_b = trackers_arr[roleB]
    if (
        tr_a is None
        or tr_b is None
        or tr_a is tr_b
        or (not tr_a.status.sendData)
        or (not tr_b.status.sendData)
        or (not IkDefaults.isPhysicalImuWithAccel(tr_a))
        or (not IkDefaults.isPhysicalImuWithAccel(tr_b))
    ):
        return False

    pos_a = tr_a.trackerPosition
    pos_b = tr_b.trackerPosition
    tr_a.trackerPosition = pos_b
    tr_b.trackerPosition = pos_a

    hpm = getattr(skeleton, "humanPoseManager", None)
    srv = getattr(hpm, "server", None) if hpm is not None else None
    hrr = getattr(skeleton, "highRateRecorder", None)
    fb = getattr(hrr, "fallbackTrackersOverride", None) if hrr is not None else None

    if allTrackers is not None:
        sync_list: Sequence[Any] = allTrackers
    elif srv is not None and getattr(srv, "allTrackers", None) is not None:
        sync_list = srv.allTrackers
    elif fb is not None:
        sync_list = fb
    else:
        sync_list = _collect_all_trackers_for_sync(skeleton, (tr_a, tr_b))

    if hasattr(skeleton, "setTrackersFromList"):
        skeleton.setTrackersFromList(sync_list)
    if srv is not None:
        if hasattr(srv, "humanPoseManager") and hasattr(srv.humanPoseManager, "trackerUpdated"):
            srv.humanPoseManager.trackerUpdated(tr_a)
            srv.humanPoseManager.trackerUpdated(tr_b)
        cfg_mgr = getattr(srv, "configManager", None)
        if cfg_mgr is not None:
            vr_cfg = getattr(cfg_mgr, "vrConfig", None)
            if vr_cfg is not None and hasattr(vr_cfg, "writeTrackerConfig"):
                vr_cfg.writeTrackerConfig(tr_a)
                vr_cfg.writeTrackerConfig(tr_b)
            if hasattr(srv, "refreshTrackersDriftCompensationEnabled"):
                srv.refreshTrackersDriftCompensationEnabled()
            if hasattr(cfg_mgr, "saveConfig"):
                cfg_mgr.saveConfig()
        if hasattr(srv, "updateSkeletonModel"):
            srv.updateSkeletonModel()
    return True


# ---------------------------------------------------------------------------
# Immutable snapshot dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveSwapSnapshot:
    """Point-in-time read-only snapshot of ``LiveSwapMonitor`` state."""

    sampleCount: int
    motionSampleCount: int
    isDismissed: bool
    activeAlert: Optional[SwapAlert]
    quarantinedSlotMask: int
    hasAllocatedWorkspace: bool
    ringSeq: int
    stateGen: int


# ---------------------------------------------------------------------------
# LiveSwapMonitor (BlindTrackerAutoId.kt L3661-4602)
# ---------------------------------------------------------------------------


class LiveSwapMonitor:
    """Rolling-window live tracker swap monitor (``BlindTrackerAutoId.kt`` L3661-4602)."""

    CAP: int = 1800  # 45 s at 40 Hz
    DEFAULT_MIN_DT_S: float = 0.024
    DEFAULT_MIN_EVAL_INTERVAL_S: float = 5.0
    DEFAULT_MIN_MOTION_FRAMES: int = 400
    NUM_TRACKERS: int = IkDefaults.NUM_IMUS
    DEFAULT_PACE_BUDGET_NS: int = 400_000
    DEFAULT_PACE_PARK_NS: int = 6_000_000

    # Inner loops stride their own checkpoints, so checkStride=1 avoids 4x overshoot on coarse solver loops
    DEFAULT_PACE_CHECK_STRIDE: int = 1
    STALE_IMU_NS: int = 100_000_000
    SNR_LR_ALERT: float = 15.0
    W_SIGNED_ALERT_CM: float = 8.0
    TREE_GAP_ALERT: float = 0.45
    NORM_RES_DROP_ALERT: float = 0.15
    STRONG_TREE_GAP_ALERT: float = 1.50
    STRONG_NORM_RES_DROP_ALERT: float = 0.08
    HIP_WAIST_GAP_ALERT: float = 0.35
    SNR_UA_ALERT: float = 20.0
    W_UA_ALERT_CM: float = 12.0
    CORE_MASK_6T: int = (
        (1 << IkDefaults.IMU_HIP)
        | (1 << IkDefaults.IMU_CHEST)
        | (1 << IkDefaults.IMU_L_THIGH)
        | (1 << IkDefaults.IMU_R_THIGH)
        | (1 << IkDefaults.IMU_L_SHIN)
        | (1 << IkDefaults.IMU_R_SHIN)
    )

    def __init__(self, minDtS: float = DEFAULT_MIN_DT_S) -> None:
        self._minDtS: float = float(minDtS)
        self._minDtNs: int = int(self._minDtS * 1e9)
        cap = self.CAP
        num_t = self.NUM_TRACKERS

        # Fixed-capacity ~40 Hz ring buffers (pre-allocated NumPy float64/int32/bool)
        self._ringTSec: np.ndarray = np.zeros(cap, dtype=np.float64)
        self._ringPh: np.ndarray = np.zeros(cap * 3, dtype=np.float64)
        self._ringHmdRot: np.ndarray = np.zeros(cap * 4, dtype=np.float64)
        self._ringConnMask: np.ndarray = np.zeros(cap, dtype=np.int32)
        self._ringFreshMask: np.ndarray = np.zeros(cap, dtype=np.int32)
        self._ringQRaw: np.ndarray = np.zeros(cap * 36, dtype=np.float64)
        self._ringARaw: np.ndarray = np.zeros(cap * 27, dtype=np.float64)
        self._ringHasHandL: np.ndarray = np.zeros(cap, dtype=np.bool_)
        self._ringHandPosL: np.ndarray = np.zeros(cap * 3, dtype=np.float64)
        self._ringHasHandR: np.ndarray = np.zeros(cap, dtype=np.bool_)
        self._ringHandPosR: np.ndarray = np.zeros(cap * 3, dtype=np.float64)
        self._ringMotion: np.ndarray = np.zeros(cap, dtype=np.bool_)

        # Pre-allocated contiguous evaluation workspace (CAP frames)
        self._evalTSec: np.ndarray = np.zeros(cap, dtype=np.float64)
        self._evalPh: np.ndarray = np.zeros(cap * 3, dtype=np.float64)
        self._evalHmdRot: np.ndarray = np.zeros(cap * 4, dtype=np.float64)
        self._evalConnMask: np.ndarray = np.zeros(cap, dtype=np.int32)
        self._evalFreshMask: np.ndarray = np.zeros(cap, dtype=np.int32)
        self._evalQRaw: np.ndarray = np.zeros(cap * 36, dtype=np.float64)
        self._evalARaw: np.ndarray = np.zeros(cap * 27, dtype=np.float64)
        self._evalHasHandL: np.ndarray = np.zeros(cap, dtype=np.bool_)
        self._evalHandPosL: np.ndarray = np.zeros(cap * 3, dtype=np.float64)
        self._evalHasHandR: np.ndarray = np.zeros(cap, dtype=np.bool_)
        self._evalHandPosR: np.ndarray = np.zeros(cap * 3, dtype=np.float64)

        # Pre-allocated motion tracking state (plain Python float lists for scalar hot path)
        self._hasPrevMotionSample: bool = False
        self._prevMotionHmdPos: list[float] = [0.0, 0.0, 0.0]
        self._prevMotionHmdRot: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._prevMotionQRaw: list[float] = [0.0] * (num_t * 4)

        # Pre-allocated skeleton scratch buffers (plain Python float lists for scalar hot path)
        self._scratchTrackers: list[Any] = [None] * num_t
        self._scratchQRaw36: list[float] = [0.0] * (num_t * 4)
        self._scratchARaw27: list[float] = [0.0] * (num_t * 3)
        self._handCache: HandFallbackCache = HandFallbackCache()
        self._startNs: int = 0
        self._lastSkeletonIngestNs: int = 0

        self._ringLock = threading.RLock()
        self._evalLock = threading.RLock()

        self._evalWorkspace: Optional[EvalWorkspace] = None
        self._workspaceReleaseRequested: bool = False

        # Cooperative pacer used when evaluateIfDue runs with paceEnabled = True
        self.evalPacer: CooperativePacer = CooperativePacer(
            budgetNs=self.DEFAULT_PACE_BUDGET_NS,
            parkNs=self.DEFAULT_PACE_PARK_NS,
            checkStride=self.DEFAULT_PACE_CHECK_STRIDE,
        )

        self._head: int = 0
        self._count: int = 0
        self._motionCount: int = 0

        self._stateGenAtomic: AtomicLong = AtomicLong(0)
        self._ringSeq: int = 0

        self._lastEvalSeq: int = -1
        self._lastEvalEpoch: int = -1
        self._lastEvalFloorY: float = math.nan
        self._lastIngestS: float = -1e9
        self._lastEvalS: float = -1e9

        self._isDismissed: bool = False
        self._activeAlert: Optional[SwapAlert] = None
        self._quarantinedSlotMask: int = 0

    @property
    def isDismissed(self) -> bool:
        return self._isDismissed

    @property
    def activeAlert(self) -> Optional[SwapAlert]:
        return self._activeAlert

    @property
    def sampleCount(self) -> int:
        return self._count

    @property
    def motionSampleCount(self) -> int:
        return self._motionCount

    def hasAllocatedWorkspace(self) -> bool:
        return self._evalWorkspace is not None

    def snapshot(self) -> LiveSwapSnapshot:
        """Return an immutable snapshot of current monitor state."""
        with self._ringLock:
            return LiveSwapSnapshot(
                sampleCount=self._count,
                motionSampleCount=self._motionCount,
                isDismissed=self._isDismissed,
                activeAlert=self._activeAlert,
                quarantinedSlotMask=self._quarantinedSlotMask,
                hasAllocatedWorkspace=self._evalWorkspace is not None,
                ringSeq=self._ringSeq,
                stateGen=self._stateGenAtomic.get(),
            )

    def releaseWorkspace(self) -> None:
        """Releases the reusable evaluation scratch workspace cleanly on shutdown/reset/dismiss."""
        self._workspaceReleaseRequested = True
        self._evalLock.acquire()
        try:
            self._evalWorkspace = None
            self._workspaceReleaseRequested = False
        finally:
            self._evalLock.release()

    def _tryReleaseWorkspaceNonBlocking(self) -> None:
        self._workspaceReleaseRequested = True
        if self._evalLock.acquire(blocking=False):
            try:
                self._evalWorkspace = None
                self._workspaceReleaseRequested = False
            finally:
                self._evalLock.release()

    def _resetStateLocked(self) -> None:
        self._stateGenAtomic.incrementAndGet()
        self._ringSeq += 1
        self._head = 0
        self._count = 0
        self._motionCount = 0
        self._lastIngestS = -1e9
        self._lastEvalS = -1e9
        self._isDismissed = False
        self._activeAlert = None
        self._quarantinedSlotMask = 0
        self._hasPrevMotionSample = False
        self._startNs = 0
        self._lastSkeletonIngestNs = 0
        self._handCache.clear()

    def reset(self) -> None:
        """Reset all ring buffers, alerts, dismissal state, and request workspace release."""
        with self._ringLock:
            self._resetStateLocked()
        self._tryReleaseWorkspaceNonBlocking()

    def dismiss(self) -> None:
        """Dismiss any active swap alert and suppress further evaluations until reset."""
        with self._ringLock:
            self._stateGenAtomic.incrementAndGet()
            self._activeAlert = None
            self._isDismissed = True
        self._tryReleaseWorkspaceNonBlocking()

    def ingestSample(self, *args: Any, **kwargs: Any) -> bool:
        """Ingest one frame into the rolling ring buffer.

        Supports both Kotlin ``LiveSwapMonitor.ingestSample`` overloads:
        1. Scalar overload (L3850):
           ``ingestSample(tSec, phX, phY, phZ, qhX, qhY, qhZ, qhW, connMask, freshMask,
                          qRaw36, aRaw27, hasHandL=False, lhX=0.0, lhY=0.0, lhZ=0.0,
                          hasHandR=False, rhX=0.0, rhY=0.0, rhZ=0.0)``
        2. Array overload (L3970):
           ``ingestSample(tSec, ph, hmdRot, connMask, freshMask, qRaw36, aRaw27,
                          hasHandL=False, handPosL=None, hasHandR=False, handPosR=None)``
        """
        is_array_overload = (
            ("ph" in kwargs)
            or ("hmdRot" in kwargs)
            or ("handPosL" in kwargs)
            or ("handPosR" in kwargs)
            or (
                len(args) >= 2
                and not isinstance(args[1], (int, float, np.floating, np.integer))
            )
        )
        if is_array_overload:
            return self._ingestSampleArrays(*args, **kwargs)
        return self._ingestSampleScalars(*args, **kwargs)

    def _ingestSampleScalars(
        self,
        tSec: float,
        phX: float,
        phY: float,
        phZ: float,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
        connMask: int,
        freshMask: int,
        qRaw36: Any,
        aRaw27: Any,
        hasHandL: bool = False,
        lhX: float = 0.0,
        lhY: float = 0.0,
        lhZ: float = 0.0,
        hasHandR: bool = False,
        rhX: float = 0.0,
        rhY: float = 0.0,
        rhZ: float = 0.0,
    ) -> bool:
        with self._ringLock:
            return self._ingestSampleLocked(
                tSec=float(tSec),
                phX=float(phX),
                phY=float(phY),
                phZ=float(phZ),
                qhX=float(qhX),
                qhY=float(qhY),
                qhZ=float(qhZ),
                qhW=float(qhW),
                connMask=int(connMask),
                freshMask=int(freshMask),
                qRaw36=qRaw36,
                aRaw27=aRaw27,
                hasHandL=bool(hasHandL),
                lhX=float(lhX),
                lhY=float(lhY),
                lhZ=float(lhZ),
                hasHandR=bool(hasHandR),
                rhX=float(rhX),
                rhY=float(rhY),
                rhZ=float(rhZ),
            )

    def _ingestSampleArrays(
        self,
        tSec: float,
        ph: Any,
        hmdRot: Any,
        connMask: int,
        freshMask: int,
        qRaw36: Any,
        aRaw27: Any,
        hasHandL: bool = False,
        handPosL: Any = None,
        hasHandR: bool = False,
        handPosR: Any = None,
    ) -> bool:
        if len(ph) < 3 or len(hmdRot) < 4:
            return False
        l_ok = bool(hasHandL) and handPosL is not None and len(handPosL) >= 3
        r_ok = bool(hasHandR) and handPosR is not None and len(handPosR) >= 3
        with self._ringLock:
            return self._ingestSampleLocked(
                tSec=float(tSec),
                phX=float(ph[0]),
                phY=float(ph[1]),
                phZ=float(ph[2]),
                qhX=float(hmdRot[0]),
                qhY=float(hmdRot[1]),
                qhZ=float(hmdRot[2]),
                qhW=float(hmdRot[3]),
                connMask=int(connMask),
                freshMask=int(freshMask),
                qRaw36=qRaw36,
                aRaw27=aRaw27,
                hasHandL=l_ok,
                lhX=float(handPosL[0]) if l_ok else 0.0,
                lhY=float(handPosL[1]) if l_ok else 0.0,
                lhZ=float(handPosL[2]) if l_ok else 0.0,
                hasHandR=r_ok,
                rhX=float(handPosR[0]) if r_ok else 0.0,
                rhY=float(handPosR[1]) if r_ok else 0.0,
                rhZ=float(handPosR[2]) if r_ok else 0.0,
            )

    def _ingestSampleLocked(
        self,
        tSec: float,
        phX: float,
        phY: float,
        phZ: float,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
        connMask: int,
        freshMask: int,
        qRaw36: Any,
        aRaw27: Any,
        hasHandL: bool = False,
        lhX: float = 0.0,
        lhY: float = 0.0,
        lhZ: float = 0.0,
        hasHandR: bool = False,
        rhX: float = 0.0,
        rhY: float = 0.0,
        rhZ: float = 0.0,
    ) -> bool:
        if (not math.isfinite(tSec)) or len(qRaw36) < 36 or len(aRaw27) < 27:
            return False
        if self._count > 0:
            if tSec < self._lastIngestS - 0.1:
                self._resetStateLocked()
            elif (tSec - self._lastIngestS) < self._minDtS:
                return False

        slot = self._head
        cap = self.CAP
        if self._count == cap and bool(self._ringMotion[slot]):
            self._motionCount -= 1

        self._ringTSec[slot] = tSec
        s3 = slot * 3
        self._ringPh[s3 + 0] = phX
        self._ringPh[s3 + 1] = phY
        self._ringPh[s3 + 2] = phZ
        s4 = slot * 4
        self._ringHmdRot[s4 + 0] = qhX
        self._ringHmdRot[s4 + 1] = qhY
        self._ringHmdRot[s4 + 2] = qhZ
        self._ringHmdRot[s4 + 3] = qhW
        self._ringConnMask[slot] = connMask
        self._ringFreshMask[slot] = freshMask

        q_dst = slot * 36
        self._ringQRaw[q_dst : q_dst + 36] = qRaw36[:36]
        a_dst = slot * 27
        self._ringARaw[a_dst : a_dst + 27] = aRaw27[:27]

        self._ringHasHandL[slot] = hasHandL
        self._ringHandPosL[s3 + 0] = lhX
        self._ringHandPosL[s3 + 1] = lhY
        self._ringHandPosL[s3 + 2] = lhZ
        self._ringHasHandR[slot] = hasHandR
        self._ringHandPosR[s3 + 0] = rhX
        self._ringHandPosR[s3 + 1] = rhY
        self._ringHandPosR[s3 + 2] = rhZ

        is_moving = self._detectMotionFrame(
            phX,
            phY,
            phZ,
            qhX,
            qhY,
            qhZ,
            qhW,
            connMask,
            freshMask,
            qRaw36,
            aRaw27,
        )
        self._ringMotion[slot] = is_moving
        if is_moving:
            self._motionCount += 1

        self._head = 0 if (slot + 1 >= cap) else (slot + 1)
        if self._count < cap:
            self._count += 1
        self._lastIngestS = tSec
        self._ringSeq += 1
        return True

    def ingestFromSkeleton(
        self,
        skeleton: Any,
        nowNs: Optional[int] = None,
    ) -> bool:
        """Ingest one tick directly from a ``HumanSkeleton`` (L4011-4138)."""
        t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        # Fast lockless 40 Hz cadence check before acquiring RLock
        last_ns = self._lastSkeletonIngestNs
        min_dt_ns = self._minDtNs
        if last_ns != 0 and (t_ns - last_ns) < min_dt_ns:
            return False
        with self._ringLock:
            if self._lastSkeletonIngestNs != 0 and (t_ns - self._lastSkeletonIngestNs) < min_dt_ns:
                return False
            head_tracker = skeleton.headTracker
            if head_tracker is None:
                return False
            if (
                (not head_tracker.status.sendData)
                or (not head_tracker.hasPosition)
                or (not head_tracker.hasRotation)
            ):
                return False
            head_tick_ns = int(head_tracker.lastDataTickNs)
            if head_tick_ns != 0 and (t_ns - head_tick_ns) > self.STALE_IMU_NS:
                return False

            fillSkeletonTrackers(skeleton, self._scratchTrackers)
            self._handCache.resolve(skeleton, t_ns)
            l_hand = self._handCache.resolvedL
            r_hand = self._handCache.resolvedR

            if self._startNs == 0:
                self._startNs = t_ns
            self._lastSkeletonIngestNs = t_ns
            t_s = (t_ns - self._startNs) * 1e-9

            conn_mask = 0
            fresh_mask = 0
            q_mask = 0
            scratch_q = self._scratchQRaw36
            scratch_a = self._scratchARaw27
            scratch_tr = self._scratchTrackers
            stale_ns = self.STALE_IMU_NS
            is_ext_opt = IkDefaults.isExternal6DofOptical
            is_phys_imu = IkDefaults.isPhysicalImuWithAccel
            hard_age_fn = IkDefaults.hardPacketAgeMs

            for k in range(9):
                tr = scratch_tr[k]
                q_off = k * 4
                a_off = k * 3
                if (
                    tr is not None
                    and tr.status.sendData
                    and (not is_ext_opt(tr))
                    and is_phys_imu(tr)
                ):
                    if not tr.accelPolarityTrusted:
                        q_mask |= 1 << k
                        scratch_q[q_off] = 0.0
                        scratch_q[q_off + 1] = 0.0
                        scratch_q[q_off + 2] = 0.0
                        scratch_q[q_off + 3] = 1.0
                        scratch_a[a_off] = 0.0
                        scratch_a[a_off + 1] = 0.0
                        scratch_a[a_off + 2] = 0.0
                    else:
                        conn_mask |= 1 << k
                        tick_ns = tr.lastDataTickNs
                        hard_ns = int(hard_age_fn(tr) * 1_000_000.0)
                        max_age_ns = stale_ns if stale_ns >= hard_ns else hard_ns
                        if tick_ns == 0 or (t_ns - tick_ns) <= max_age_ns:
                            fresh_mask |= 1 << k
                        qr = tr.getRawRotation()
                        scratch_q[q_off] = qr.x
                        scratch_q[q_off + 1] = qr.y
                        scratch_q[q_off + 2] = qr.z
                        scratch_q[q_off + 3] = qr.w
                        acc = tr.getAcceleration()
                        scratch_a[a_off] = acc.x
                        scratch_a[a_off + 1] = acc.y
                        scratch_a[a_off + 2] = acc.z
                else:
                    scratch_q[q_off] = 0.0
                    scratch_q[q_off + 1] = 0.0
                    scratch_q[q_off + 2] = 0.0
                    scratch_q[q_off + 3] = 1.0
                    scratch_a[a_off] = 0.0
                    scratch_a[a_off + 1] = 0.0
                    scratch_a[a_off + 2] = 0.0

            self._quarantinedSlotMask = q_mask

            ph = head_tracker.position
            qh = head_tracker.getRotation()

            has_l = (
                l_hand is not None
                and bool(l_hand.hasPosition)
                and bool(l_hand.status.sendData)
            )
            if has_l:
                pl = l_hand.position
                lh_x = float(pl.x)
                lh_y = float(pl.y)
                lh_z = float(pl.z)
            else:
                lh_x = 0.0
                lh_y = 0.0
                lh_z = 0.0

            has_r = (
                r_hand is not None
                and bool(r_hand.hasPosition)
                and bool(r_hand.status.sendData)
            )
            if has_r:
                pr = r_hand.position
                rh_x = float(pr.x)
                rh_y = float(pr.y)
                rh_z = float(pr.z)
            else:
                rh_x = 0.0
                rh_y = 0.0
                rh_z = 0.0

            return self._ingestSampleLocked(
                tSec=t_s,
                phX=float(ph.x),
                phY=float(ph.y),
                phZ=float(ph.z),
                qhX=float(qh.x),
                qhY=float(qh.y),
                qhZ=float(qh.z),
                qhW=float(qh.w),
                connMask=conn_mask,
                freshMask=fresh_mask,
                qRaw36=scratch_q,
                aRaw27=scratch_a,
                hasHandL=has_l,
                lhX=lh_x,
                lhY=lh_y,
                lhZ=lh_z,
                hasHandR=has_r,
                rhX=rh_x,
                rhY=rh_y,
                rhZ=rh_z,
            )

    def evaluateNow(
        self,
        nowS: Optional[float] = None,
        minMotionFrames: int = DEFAULT_MIN_MOTION_FRAMES,
        yFloorM: float = 0.0,
        paceEnabled: bool = False,
    ) -> Optional[SwapAlert]:
        """Deterministic synchronous evaluation helper (zero interval gate)."""
        if nowS is None:
            t_s = self._lastIngestS if self._count > 0 else 0.0
        else:
            t_s = float(nowS)
        return self.evaluateIfDue(
            nowS=t_s,
            minEvalIntervalS=0.0,
            minMotionFrames=minMotionFrames,
            yFloorM=yFloorM,
            paceEnabled=paceEnabled,
        )

    def evaluateIfDue(
        self,
        nowS: float,
        minEvalIntervalS: float = DEFAULT_MIN_EVAL_INTERVAL_S,
        minMotionFrames: int = DEFAULT_MIN_MOTION_FRAMES,
        yFloorM: float = 0.0,
        paceEnabled: bool = False,
    ) -> Optional[SwapAlert]:
        """Evaluate rolling window for tracker swaps if due (L4141-4347)."""
        now_s = float(nowS)
        min_interval_s = float(minEvalIntervalS)
        min_motion = int(minMotionFrames)
        y_floor_m = float(yFloorM)
        pace_enabled = bool(paceEnabled)

        self._evalLock.acquire()
        try:
            with self._ringLock:
                if self._isDismissed:
                    self._evalWorkspace = None
                    self._workspaceReleaseRequested = False
                    return None
                q_mask_snapshot = self._quarantinedSlotMask
                if (q_mask_snapshot & self.CORE_MASK_6T) != 0:
                    self._activeAlert = None
                    self._lastEvalS = now_s
                    return None
                if self._lastEvalS > -1e8 and (now_s - self._lastEvalS) < min_interval_s:
                    return self._activeAlert
                if self._count < min_motion or self._motionCount < min_motion:
                    return self._activeAlert

                cur_seq = self._ringSeq
                epoch = self._stateGenAtomic.get()
                if (
                    self._lastEvalEpoch == epoch
                    and self._lastEvalSeq == cur_seq
                    and self._lastEvalFloorY == y_floor_m
                ):
                    self._lastEvalS = now_s
                    return self._activeAlert

                self._lastEvalS = now_s
                n = self._count
                cap = self.CAP
                start_idx = 0 if self._count < cap else self._head
                first_len = min(n, cap - start_idx)
                second_len = n - first_len

                self._evalTSec[:first_len] = self._ringTSec[start_idx : start_idx + first_len]
                self._evalPh[: first_len * 3] = self._ringPh[
                    start_idx * 3 : (start_idx + first_len) * 3
                ]
                self._evalHmdRot[: first_len * 4] = self._ringHmdRot[
                    start_idx * 4 : (start_idx + first_len) * 4
                ]
                self._evalConnMask[:first_len] = self._ringConnMask[
                    start_idx : start_idx + first_len
                ]
                self._evalFreshMask[:first_len] = self._ringFreshMask[
                    start_idx : start_idx + first_len
                ]
                self._evalQRaw[: first_len * 36] = self._ringQRaw[
                    start_idx * 36 : (start_idx + first_len) * 36
                ]
                self._evalARaw[: first_len * 27] = self._ringARaw[
                    start_idx * 27 : (start_idx + first_len) * 27
                ]
                self._evalHasHandL[:first_len] = self._ringHasHandL[
                    start_idx : start_idx + first_len
                ]
                self._evalHandPosL[: first_len * 3] = self._ringHandPosL[
                    start_idx * 3 : (start_idx + first_len) * 3
                ]
                self._evalHasHandR[:first_len] = self._ringHasHandR[
                    start_idx : start_idx + first_len
                ]
                self._evalHandPosR[: first_len * 3] = self._ringHandPosR[
                    start_idx * 3 : (start_idx + first_len) * 3
                ]

                if second_len > 0:
                    self._evalTSec[first_len:n] = self._ringTSec[:second_len]
                    self._evalPh[first_len * 3 : n * 3] = self._ringPh[: second_len * 3]
                    self._evalHmdRot[first_len * 4 : n * 4] = self._ringHmdRot[: second_len * 4]
                    self._evalConnMask[first_len:n] = self._ringConnMask[:second_len]
                    self._evalFreshMask[first_len:n] = self._ringFreshMask[:second_len]
                    self._evalQRaw[first_len * 36 : n * 36] = self._ringQRaw[: second_len * 36]
                    self._evalARaw[first_len * 27 : n * 27] = self._ringARaw[: second_len * 27]
                    self._evalHasHandL[first_len:n] = self._ringHasHandL[:second_len]
                    self._evalHandPosL[first_len * 3 : n * 3] = self._ringHandPosL[
                        : second_len * 3
                    ]
                    self._evalHasHandR[first_len:n] = self._ringHasHandR[:second_len]
                    self._evalHandPosR[first_len * 3 : n * 3] = self._ringHandPosR[
                        : second_len * 3
                    ]

            # Pre-size workspace arrays to ring capacity CAP so ring fill never reallocates.
            # Never clear _workspaceReleaseRequested here; only clear after _evalWorkspace = None.
            ws = self._evalWorkspace
            if ws is None:
                ws = EvalWorkspace(self.CAP)
                self._evalWorkspace = ws

            pacer: Optional[CooperativePacer] = self.evalPacer if pace_enabled else None
            if pacer is not None:
                pacer.beginPass(epoch)

            candidate_alert: Optional[SwapAlert] = None
            detailed: Any = None
            aborted = False
            try:
                detailed = BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(
                    n=n,
                    tSec=self._evalTSec,
                    ph=self._evalPh,
                    hmdRot=self._evalHmdRot,
                    connMask=self._evalConnMask,
                    freshMask=self._evalFreshMask,
                    qRaw=self._evalQRaw,
                    aRaw=self._evalARaw,
                    hasHandL=self._evalHasHandL,
                    handPosL=self._evalHandPosL,
                    hasHandR=self._evalHasHandR,
                    handPosR=self._evalHandPosR,
                    yFloorM=y_floor_m,
                    workspace=ws,
                    pacer=pacer,
                    paceEpoch=epoch,
                    paceEpochSource=self._stateGenAtomic if pacer is not None else None,
                )
                aborted = pacer is not None and pacer.shouldAbort(self._stateGenAtomic)
                det = detailed
                if det is not None and not aborted:
                    res = det.autoId
                    if q_mask_snapshot == 0 or not res.swapCandidates:
                        filtered_cands = list(res.swapCandidates)
                    else:
                        filtered_cands = [
                            cand
                            for cand in res.swapCandidates
                            if (q_mask_snapshot & ((1 << cand.roleA) | (1 << cand.roleB))) == 0
                        ]

                    if res.ok and filtered_cands:
                        has_lr_thigh_cand = any(
                            c.roleA == IkDefaults.IMU_L_THIGH
                            and c.roleB == IkDefaults.IMU_R_THIGH
                            for c in filtered_cands
                        )
                        has_lr_ua_cand = any(
                            c.roleA == IkDefaults.IMU_L_UA and c.roleB == IkDefaults.IMU_R_UA
                            for c in filtered_cands
                        )
                        lr_swap_flag = (
                            res.snrLr >= self.SNR_LR_ALERT
                            and res.wSignedCm < -self.W_SIGNED_ALERT_CM
                            and has_lr_thigh_cand
                        )
                        ua_swap_flag = (
                            res.snrUa >= self.SNR_UA_ALERT
                            and res.wUaCm < -self.W_UA_ALERT_CM
                            and has_lr_ua_cand
                        )
                        tree_swap_flag = (
                            det.bestTreeGap >= self.TREE_GAP_ALERT
                            and det.bestNormResDrop >= self.NORM_RES_DROP_ALERT
                        ) or (
                            det.bestTreeGap >= self.STRONG_TREE_GAP_ALERT
                            and det.bestNormResDrop >= self.STRONG_NORM_RES_DROP_ALERT
                        )
                        hand_arm_swap = (
                            has_lr_ua_cand
                            and res.snrLr >= 12.0
                            and det.bestNormResDrop >= self.STRONG_NORM_RES_DROP_ALERT
                        )
                        hip_waist_gravity_swap = any(
                            c.roleA == IkDefaults.IMU_HIP
                            and c.roleB == IkDefaults.IMU_WAIST
                            and c.gapScore >= self.HIP_WAIST_GAP_ALERT
                            for c in filtered_cands
                        )

                        if (
                            lr_swap_flag
                            or ua_swap_flag
                            or tree_swap_flag
                            or hand_arm_swap
                            or hip_waist_gravity_swap
                        ):
                            primary = filtered_cands[0]
                            # In-place R_z(k*90) accel-polarity discriminator: suppress false swap
                            # alerts caused by an inverted sensor accelerometer rather than
                            # physically swapped trackers.
                            is_polarity_bug = self._isExplainedByInPlaceAccelPolarity(
                                n=n,
                                yFloorM=y_floor_m,
                                ws=ws,
                                pacer=pacer,
                                epoch=epoch,
                                detailed=det,
                                primary=primary,
                                lrSwapFlag=lr_swap_flag,
                                uaSwapFlag=ua_swap_flag,
                            )
                            aborted = pacer is not None and pacer.shouldAbort(
                                self._stateGenAtomic
                            )
                            if (not aborted) and (not is_polarity_bug):
                                msg = f"Possible tracker swap detected: {primary.label}"
                                candidate_alert = SwapAlert(
                                    candidates=filtered_cands,
                                    primary=primary,
                                    message=msg,
                                    timestampS=now_s,
                                    snrLr=float(res.snrLr),
                                    wSignedCm=float(res.wSignedCm),
                                    snrUa=float(res.snrUa),
                                    wUaCm=float(res.wUaCm),
                                    treeGapScore=float(det.bestTreeGap),
                                )
            finally:
                if pacer is not None:
                    pacer.endPass()

            if detailed is None or aborted:
                with self._ringLock:
                    if self._stateGenAtomic.get() == epoch and not self._isDismissed:
                        if not aborted:
                            self._lastEvalEpoch = epoch
                            self._lastEvalSeq = cur_seq
                            self._lastEvalFloorY = y_floor_m
                        return self._activeAlert
                    return None

            with self._ringLock:
                if self._stateGenAtomic.get() != epoch or self._isDismissed:
                    return None
                self._lastEvalEpoch = epoch
                self._lastEvalSeq = cur_seq
                self._lastEvalFloorY = y_floor_m
                self._activeAlert = candidate_alert
                return candidate_alert
        finally:
            if self._workspaceReleaseRequested or self._isDismissed:
                self._evalWorkspace = None
                self._workspaceReleaseRequested = False
            self._evalLock.release()
            # Close the narrow window where _tryReleaseWorkspaceNonBlocking() sets
            # _workspaceReleaseRequested = True and misses tryLock() just before release above.
            if self._workspaceReleaseRequested and self._evalLock.acquire(blocking=False):
                try:
                    if self._workspaceReleaseRequested or self._isDismissed:
                        self._evalWorkspace = None
                        self._workspaceReleaseRequested = False
                finally:
                    self._evalLock.release()

    def applySwap(
        self,
        skeleton: Any,
        alert: Optional[SwapAlert] = None,
        allTrackers: Optional[Sequence[Any]] = None,
    ) -> bool:
        """Apply the primary swap from ``alert`` (or ``activeAlert``) to ``skeleton`` and reset."""
        use_alert = self._activeAlert if alert is None else alert
        if use_alert is None:
            return False
        primary = use_alert.primary
        applied = applySwapToSkeleton(
            skeleton=skeleton,
            roleA=int(primary.roleA),
            roleB=int(primary.roleB),
            allTrackers=allTrackers,
        )
        if applied:
            self.reset()
        return applied

    def _isExplainedByInPlaceAccelPolarity(
        self,
        n: int,
        yFloorM: float,
        ws: EvalWorkspace,
        pacer: Optional[CooperativePacer],
        epoch: int,
        detailed: Any,
        primary: SwapCandidate,
        lrSwapFlag: bool,
        uaSwapFlag: bool,
    ) -> bool:
        """In-place R_z(k*90) accel-polarity discriminator (L4355-4444)."""
        sc_assigned0 = float(detailed.assignedTreeScore)
        if not math.isfinite(sc_assigned0):
            return False
        role_a = int(primary.roleA)
        role_b = int(primary.roleB)
        if not (0 <= role_a < self.NUM_TRACKERS and 0 <= role_b < self.NUM_TRACKERS):
            return False
        sc_swapped0 = sc_assigned0 + float(primary.gapScore)
        ws.ensureFull(n)
        backup = ws.polBackupSlotA

        eval_a_2d = self._evalARaw[: n * 27].reshape(n, 27)
        backup_2d = backup[: n * 3].reshape(n, 3)

        ops = (IkDefaults.O24_RZ_180, IkDefaults.O24_RZ_90, IkDefaults.O24_RZ_270)
        for slot_idx in (0, 1):
            slot = role_a if slot_idx == 0 else role_b
            if slot_idx == 1 and slot == role_a:
                continue
            slot_a_off = slot * 3
            backup_2d[:] = eval_a_2d[:, slot_a_off : slot_a_off + 3]
            try:
                for op in ops:
                    self._applyInPlaceSlotRzOp(n, slot, op, backup)
                    alt = BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(
                        n=n,
                        tSec=self._evalTSec,
                        ph=self._evalPh,
                        hmdRot=self._evalHmdRot,
                        connMask=self._evalConnMask,
                        freshMask=self._evalFreshMask,
                        qRaw=self._evalQRaw,
                        aRaw=self._evalARaw,
                        hasHandL=self._evalHasHandL,
                        handPosL=self._evalHandPosL,
                        hasHandR=self._evalHasHandR,
                        handPosR=self._evalHandPosR,
                        yFloorM=yFloorM,
                        workspace=ws,
                        pacer=pacer,
                        paceEpoch=epoch,
                        paceEpochSource=self._stateGenAtomic if pacer is not None else None,
                    )
                    if alt is None:
                        return False
                    sc_alt = float(alt.assignedTreeScore)
                    if (not alt.autoId.ok) or (not math.isfinite(sc_alt)):
                        continue
                    if (sc_alt - sc_assigned0) < 0.35 or sc_alt < (sc_swapped0 - 0.15):
                        continue
                    still_has_pair = False
                    for c in alt.autoId.swapCandidates:
                        if (c.roleA == role_a and c.roleB == role_b) or (
                            c.roleA == role_b and c.roleB == role_a
                        ):
                            still_has_pair = True
                            break
                    if still_has_pair:
                        continue
                    if (
                        lrSwapFlag
                        and alt.autoId.snrLr >= self.SNR_LR_ALERT
                        and alt.autoId.wSignedCm < -self.W_SIGNED_ALERT_CM
                    ):
                        continue
                    if (
                        uaSwapFlag
                        and alt.autoId.snrUa >= self.SNR_UA_ALERT
                        and alt.autoId.wUaCm < -self.W_UA_ALERT_CM
                    ):
                        continue
                    return True
            finally:
                eval_a_2d[:, slot_a_off : slot_a_off + 3] = backup_2d
        return False

    def _applyInPlaceSlotRzOp(
        self,
        n: int,
        slot: int,
        op: int,
        backupSlotA: np.ndarray,
    ) -> None:
        """Rotate sensor-local accel of ``slot`` by R_z(k*90) in-place (L4446-4517)."""
        slot_q_off = slot * 4
        slot_a_off = slot * 3

        b = np.asarray(backupSlotA[: n * 3], dtype=np.float64).reshape(n, 3)
        ax = b[:, 0]
        ay = b[:, 1]
        az = b[:, 2]

        q_view = self._evalQRaw[: n * 36].reshape(n, 36)
        qx = q_view[:, slot_q_off + 0]
        qy = q_view[:, slot_q_off + 1]
        qz = q_view[:, slot_q_off + 2]
        qw = q_view[:, slot_q_off + 3]

        q_norm2 = qx * qx + qy * qy + qz * qz + qw * qw
        valid = (
            np.isfinite(q_norm2)
            & (q_norm2 > 1e-12)
            & np.isfinite(ax)
            & np.isfinite(ay)
            & np.isfinite(az)
        )
        safe_norm2 = np.where(valid, q_norm2, 1.0)
        inv = 1.0 / np.sqrt(safe_norm2)
        nqx = qx * inv
        nqy = qy * inv
        nqz = qz * inv
        nqw = qw * inv

        # a_sens = q_raw^-1 * a_raw
        ix = -nqx
        iy = -nqy
        iz = -nqz
        t1x = 2.0 * (iy * az - iz * ay)
        t1y = 2.0 * (iz * ax - ix * az)
        t1z = 2.0 * (ix * ay - iy * ax)
        sx = ax + nqw * t1x + (iy * t1z - iz * t1y)
        sy = ay + nqw * t1y + (iz * t1x - ix * t1z)
        sz = az + nqw * t1z + (ix * t1y - iy * t1x)

        # Apply R_z(k*90) in sensor frame
        if op == IkDefaults.O24_RZ_180:
            rx = -sx
            ry = -sy
        elif op == IkDefaults.O24_RZ_90:
            rx = -sy
            ry = sx
        else:
            rx = sy
            ry = -sx

        # Rotate back to raw-world: a_raw' = q_raw * (rx, ry, sz)
        t2x = 2.0 * (nqy * sz - nqz * ry)
        t2y = 2.0 * (nqz * rx - nqx * sz)
        t2z = 2.0 * (nqx * ry - nqy * rx)
        out_x = rx + nqw * t2x + (nqy * t2z - nqz * t2y)
        out_y = ry + nqw * t2y + (nqz * t2x - nqx * t2z)
        out_z = sz + nqw * t2z + (nqx * t2y - nqy * t2x)

        a_view = self._evalARaw[: n * 27].reshape(n, 27)
        a_view[:, slot_a_off + 0] = np.where(valid, out_x, ax)
        a_view[:, slot_a_off + 1] = np.where(valid, out_y, ay)
        a_view[:, slot_a_off + 2] = np.where(valid, out_z, az)

    def _detectMotionFrame(
        self,
        phX: float,
        phY: float,
        phZ: float,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
        connMask: int,
        freshMask: int,
        qRaw36: Any,
        aRaw27: Any,
    ) -> bool:
        """Plain scalar FP64 per-tick motion detector (L4519-4601)."""
        moving = False
        prev_hmd_pos = self._prevMotionHmdPos
        prev_hmd_rot = self._prevMotionHmdRot
        prev_q_raw = self._prevMotionQRaw
        has_prev = self._hasPrevMotionSample

        if has_prev:
            dx = phX - prev_hmd_pos[0]
            dy = phY - prev_hmd_pos[1]
            dz = phZ - prev_hmd_pos[2]
            if dx * dx + dy * dy + dz * dz > 1.6e-5:
                moving = True
            h_dot = abs(
                qhX * prev_hmd_rot[0]
                + qhY * prev_hmd_rot[1]
                + qhZ * prev_hmd_rot[2]
                + qhW * prev_hmd_rot[3]
            )
            if 1.0 - h_dot > 5.0e-6:
                moving = True

        active_mask = connMask & freshMask
        for k in range(9):
            qo = k * 4
            qx = qRaw36[qo]
            qy = qRaw36[qo + 1]
            qz = qRaw36[qo + 2]
            qw = qRaw36[qo + 3]
            if (active_mask & (1 << k)) != 0:
                if not moving:
                    ao = k * 3
                    ax = aRaw27[ao]
                    ay = aRaw27[ao + 1]
                    az = aRaw27[ao + 2]
                    if ax * ax + ay * ay + az * az > 0.09:
                        moving = True
                    elif has_prev:
                        dot = abs(
                            qx * prev_q_raw[qo]
                            + qy * prev_q_raw[qo + 1]
                            + qz * prev_q_raw[qo + 2]
                            + qw * prev_q_raw[qo + 3]
                        )
                        if 1.0 - dot > 5.0e-6:
                            moving = True
            prev_q_raw[qo] = qx
            prev_q_raw[qo + 1] = qy
            prev_q_raw[qo + 2] = qz
            prev_q_raw[qo + 3] = qw

        prev_hmd_pos[0] = phX
        prev_hmd_pos[1] = phY
        prev_hmd_pos[2] = phZ
        prev_hmd_rot[0] = qhX
        prev_hmd_rot[1] = qhY
        prev_hmd_rot[2] = qhZ
        prev_hmd_rot[3] = qhW
        self._hasPrevMotionSample = True
        return moving


__all__ = [
    "AtomicLong",
    "HandFallbackCache",
    "LiveSwapMonitor",
    "LiveSwapSnapshot",
    "SwapAlert",
    "SwapCandidate",
    "Topology",
    "applySwapToSkeleton",
    "fillSkeletonTrackers",
    "getSkeletonTrackers",
    "resolveControllerTracker",
    "resolveFallbackController",
]
