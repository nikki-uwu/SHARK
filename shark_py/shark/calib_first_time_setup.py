"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.FirstTimeSetupCalibrator``.

Mirrors SlimeVR-Server commit ``0b6adc1a4``:
- Blind physical IMU discovery (assigned + unassigned body IMUs across 6T/7T/9T)
- Zero-alloc full-rate (200 Hz) SoA capture of raw IMUs, HMD, and hand controllers
  via ``IkCaptureBuffer`` + ``IkSkeletonCaptureHelper`` (<= 24k frame compaction +
  ``doubleSampleInterval``)
- ``BlindTrackerAutoId`` automatic assignment & swap detection (``SNR_LR >= 15.0``)
- ``PhysicsProportionsCalibrator`` proportions + SmartStand mounting + ``zpSVF4``
  strap warm-start (``yFloorM = 0.0``)
- Re-solving on ``apply`` when tracker swaps/assignments change canonical slot order
  (with ``MAX_RETAINED_SOLVE_FRAMES = 16_000`` retention cap), synchronous skeleton
  and optional VRServer update, and ``try/finally`` SoA buffer release.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, Sequence

import numpy as np

from shark_py.shark.blind_tracker_auto_id import (
    AutoIdResult,
    BlindTrackerAutoId,
    BoneTier,
    SwapCandidate,
)
from shark_py.shark.ik_capture_buffer import (
    IkCaptureBuffer,
    IkSkeletonCaptureHelper,
)
from shark_py.shark.ik_math import IkMath
from shark_py.shark.otpe import OnlineTrackerPositionEstimator
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import Quaternion
from shark_py.slimevr.tracker import ArmsResetModes, Tracker, TrackerPosition

# ---------------------------------------------------------------------------
# Cross-track canonical imports with standalone fallbacks until peer tracks land
# ---------------------------------------------------------------------------

try:
    from shark_py.shark.ik_heading_manager import IkDefaults  # type: ignore[import-not-found]
except ImportError:

    class IkDefaults:  # type: ignore[no-redef]
        """Standalone fallback matching ``IkDefaults.kt`` (``0b6adc1a4``)."""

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
        EDGE_HIP_CHEST_DIRECT: int = 8
        TOTAL_EDGE_SLOTS: int = 9
        SPINE_OUT_DIM: int = 12

        DEG_TO_RAD: float = math.pi / 180.0
        RAD_TO_DEG: float = 180.0 / math.pi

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

        @staticmethod
        def softPacketAgeMs(tracker: Optional[Tracker]) -> float:
            if tracker is None:
                return 20.0
            fn = getattr(tracker, "softPacketAgeMs", None)
            if callable(fn):
                return float(fn())
            return 20.0

        @staticmethod
        def hardPacketAgeMs(tracker: Optional[Tracker]) -> float:
            if tracker is None:
                return 50.0
            fn = getattr(tracker, "hardPacketAgeMs", None)
            if callable(fn):
                return float(fn())
            return 50.0


try:
    from shark_py.shark.ik_heading_manager import (  # type: ignore[import-not-found]
        FirstTimeSetupView,
        SetupSummaryView,
        UnassignedMappingView,
    )
except ImportError:

    @dataclass(frozen=True)
    class UnassignedMappingView:  # type: ignore[no-redef]
        """1-to-1 mirror of ``IkHeadingManager.UnassignedMappingView`` (``0b6adc1a4``)."""

        trackerId: int
        trackerName: str
        predictedRole: str
        predictedRoleIndex: int
        bodyPart: str
        boneTier: str
        confident: bool
        assigned: bool

    @dataclass(frozen=True)
    class SetupSummaryView:  # type: ignore[no-redef]
        """1-to-1 mirror of ``IkHeadingManager.SetupSummaryView`` (``0b6adc1a4``)."""

        ok: bool
        message: str
        eyeHeightCm: float
        estimatedFullHeightCm: float
        footSlideOldCm: float
        footSlideNewCm: float
        mountingAppliedCount: int
        mountingTotalCount: int
        mountingSummary: str
        strapWarmStartReadyCount: int
        strapWarmStartTotalCount: int
        armsSolved: bool
        armSummary: str
        floorMismatchDetected: bool
        estimatedFloorOffsetCm: float
        unassignedDetectedCount: int
        unassignedMappings: list[UnassignedMappingView]
        swapDetected: bool
        snrLr: float
        lrConfident: bool
        defaultApplySwaps: bool
        swapCandidates: list[SwapCandidate]
        diffs: list[Any]

    @dataclass(frozen=True)
    class FirstTimeSetupView:  # type: ignore[no-redef]
        """1-to-1 mirror of ``IkHeadingManager.FirstTimeSetupView`` (``0b6adc1a4``)."""

        state: str
        connectedImuCount: int
        assignedImuCount: int
        unassignedImuCount: int
        elapsedSec: float
        frameCount: int
        headTurnFrames: int
        squatBendFrames: int
        standLocked: bool
        readyToSolve: bool
        errorMessage: Optional[str]
        summary: Optional[SetupSummaryView]
        savedRecordingPath: Optional[str] = None
        savedRecordingName: Optional[str] = None
        savedRecordingBytes: int = 0
        autoStoppedAtLimit: bool = False


try:
    from shark_py.shark.calib_proportions import (  # type: ignore[import-not-found]
        PhysicsProportionsCalibrator,
    )
except ImportError:
    PhysicsProportionsCalibrator = None  # type: ignore[misc, assignment]


# ---------------------------------------------------------------------------
# Public state enum and compatibility aliases
# ---------------------------------------------------------------------------


class SetupState(Enum):
    """State machine of ``FirstTimeSetupCalibrator`` (``FirstTimeSetupCalibrator.kt:23-28``)."""

    IDLE = "IDLE"
    CAPTURING = "CAPTURING"
    SOLVED = "SOLVED"
    ERROR = "ERROR"


# Convenience aliases for downstream callers
State = SetupState
SetupResult = SetupSummaryView
SetupSnapshot = FirstTimeSetupView


def _is_unassigned_pos(pos: Optional[TrackerPosition]) -> bool:
    return pos is None or pos == TrackerPosition.NONE


def _new_proportions_calibrator() -> Any:
    cls = PhysicsProportionsCalibrator
    if cls is None:
        from shark_py.shark.calib_proportions import (  # type: ignore[import-not-found]
            PhysicsProportionsCalibrator as _cls,
        )
        cls = _cls
    return cls()


# ---------------------------------------------------------------------------
# FirstTimeSetupCalibrator (FirstTimeSetupCalibrator.kt:21-1403)
# ---------------------------------------------------------------------------


class FirstTimeSetupCalibrator:
    """Unified First-Time Setup calibrator mirroring ``FirstTimeSetupCalibrator.kt``."""

    SetupState = SetupState
    State = SetupState

    INITIAL_CAP: int = (
        int(getattr(PhysicsProportionsCalibrator, "INITIAL_CAP", 2048))
        if PhysicsProportionsCalibrator is not None
        else 2048
    )
    MAX_FRAMES: int = IkCaptureBuffer.DEFAULT_MAX_FRAMES
    MIN_SAMPLE_INTERVAL_NS: int = (
        int(getattr(PhysicsProportionsCalibrator, "MIN_SAMPLE_INTERVAL_NS", 5_000_000))
        if PhysicsProportionsCalibrator is not None
        else 5_000_000
    )
    HEARTBEAT_INTERVAL_NS: int = (
        int(getattr(PhysicsProportionsCalibrator, "HEARTBEAT_INTERVAL_NS", 40_000_000))
        if PhysicsProportionsCalibrator is not None
        else 40_000_000
    )
    READY_MIN_FRAMES: int = 150
    READY_MIN_SEC: float = 5.0
    SNR_LR_CONFIDENT: float = 15.0

    STALE_IMU_NS: int = 100_000_000
    MAX_LIVE_SCAN: int = 64
    MAX_RETAINED_SOLVE_FRAMES: int = 16_000
    SKELETON_TRACKER_SLOTS: int = 20

    # ------------------------------------------------------------------
    # Static / companion helpers (FirstTimeSetupCalibrator.kt:43-125)
    # ------------------------------------------------------------------

    @staticmethod
    def isPhysicalBodyImu(tr: Optional[Tracker]) -> bool:
        return (
            tr is not None
            and IkDefaults.isPhysicalImuWithAccel(tr)
            and bool(tr.status.sendData)
        )

    @staticmethod
    def slotForTrackerPosition(
        pos: Optional[TrackerPosition],
        hasChestTracker: bool,
    ) -> int:
        if pos == TrackerPosition.HIP:
            return IkDefaults.IMU_HIP
        if pos == TrackerPosition.WAIST:
            return IkDefaults.IMU_WAIST
        if pos == TrackerPosition.CHEST:
            return IkDefaults.IMU_CHEST
        if pos == TrackerPosition.UPPER_CHEST:
            return IkDefaults.IMU_CHEST if not hasChestTracker else -1
        if pos == TrackerPosition.LEFT_UPPER_LEG:
            return IkDefaults.IMU_L_THIGH
        if pos == TrackerPosition.RIGHT_UPPER_LEG:
            return IkDefaults.IMU_R_THIGH
        if pos == TrackerPosition.LEFT_LOWER_LEG:
            return IkDefaults.IMU_L_SHIN
        if pos == TrackerPosition.RIGHT_LOWER_LEG:
            return IkDefaults.IMU_R_SHIN
        if pos == TrackerPosition.LEFT_UPPER_ARM:
            return IkDefaults.IMU_L_UA
        if pos == TrackerPosition.RIGHT_UPPER_ARM:
            return IkDefaults.IMU_R_UA
        return -1

    @staticmethod
    def trackerPositionForSlot(slot: int) -> TrackerPosition:
        s = int(slot)
        if s == IkDefaults.IMU_HIP:
            return TrackerPosition.HIP
        if s == IkDefaults.IMU_WAIST:
            return TrackerPosition.WAIST
        if s == IkDefaults.IMU_CHEST:
            return TrackerPosition.CHEST
        if s == IkDefaults.IMU_L_THIGH:
            return TrackerPosition.LEFT_UPPER_LEG
        if s == IkDefaults.IMU_R_THIGH:
            return TrackerPosition.RIGHT_UPPER_LEG
        if s == IkDefaults.IMU_L_SHIN:
            return TrackerPosition.LEFT_LOWER_LEG
        if s == IkDefaults.IMU_R_SHIN:
            return TrackerPosition.RIGHT_LOWER_LEG
        if s == IkDefaults.IMU_L_UA:
            return TrackerPosition.LEFT_UPPER_ARM
        if s == IkDefaults.IMU_R_UA:
            return TrackerPosition.RIGHT_UPPER_ARM
        raise ValueError(f"Invalid body IMU slot: {s}")

    @staticmethod
    def _isTorsoTier(tier: BoneTier) -> bool:
        return tier in (BoneTier.HIP, BoneTier.WAIST, BoneTier.CHEST)

    @staticmethod
    def _isTorsoSlot(slot: int) -> bool:
        return slot in (
            IkDefaults.IMU_HIP,
            IkDefaults.IMU_WAIST,
            IkDefaults.IMU_CHEST,
        )

    @staticmethod
    def _skeletonTrackerAtIndex(
        skeleton: HumanSkeleton,
        idx: int,
    ) -> Optional[Tracker]:
        if idx == 0:
            return skeleton.headTracker
        if idx == 1:
            return skeleton.neckTracker
        if idx == 2:
            return skeleton.upperChestTracker
        if idx == 3:
            return skeleton.chestTracker
        if idx == 4:
            return skeleton.waistTracker
        if idx == 5:
            return skeleton.hipTracker
        if idx == 6:
            return skeleton.leftUpperLegTracker
        if idx == 7:
            return skeleton.rightUpperLegTracker
        if idx == 8:
            return skeleton.leftLowerLegTracker
        if idx == 9:
            return skeleton.rightLowerLegTracker
        if idx == 10:
            return skeleton.leftFootTracker
        if idx == 11:
            return skeleton.rightFootTracker
        if idx == 12:
            return skeleton.leftUpperArmTracker
        if idx == 13:
            return skeleton.rightUpperArmTracker
        if idx == 14:
            return skeleton.leftLowerArmTracker
        if idx == 15:
            return skeleton.rightLowerArmTracker
        if idx == 16:
            return skeleton.leftHandTracker
        if idx == 17:
            return skeleton.rightHandTracker
        if idx == 18:
            return skeleton.leftShoulderTracker
        if idx == 19:
            return skeleton.rightShoulderTracker
        return None

    @classmethod
    def collectAllTrackersForSync(
        cls,
        skeleton: HumanSkeleton,
        extraTrackers: Sequence[Tracker],
    ) -> list[Tracker]:
        out: list[Tracker] = []

        def _add_unique(tr: Optional[Tracker]) -> None:
            if tr is None:
                return
            for existing in out:
                if existing is tr:
                    return
            out.append(tr)

        for i in range(cls.SKELETON_TRACKER_SLOTS):
            _add_unique(cls._skeletonTrackerAtIndex(skeleton, i))
        for tr in extraTrackers:
            _add_unique(tr)
        return out

    # ------------------------------------------------------------------
    # Instance state (FirstTimeSetupCalibrator.kt:128-186)
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        self._lock = threading.RLock()

        self._captureState: SetupState = SetupState.IDLE

        # Live IMU counting scratch: [0]=core+unassigned, [1]=assigned core,
        # [2]=unassigned, [3]=assigned extra
        self._liveCountsOut4: np.ndarray = np.zeros(4, dtype=np.int32)
        self._scanSeenTrackers: list[Optional[Tracker]] = [None] * self.MAX_LIVE_SCAN

        # Snapshotted trackers for the active capture/solve session
        self._kTotal: int = 0
        self._capturedTrackers: list[Tracker] = []
        self._initialSlots: np.ndarray = np.empty(0, dtype=np.int32)
        self._snapAssignedCount: int = 0
        self._snapUnassignedCount: int = 0
        self._snapAssignedExtraCount: int = 0
        self._snapshotPoolTrackers: list[Tracker] = []

        # SoA capture buffer & helper
        self._capBuf: Optional[IkCaptureBuffer] = None
        self._captureHelper: IkSkeletonCaptureHelper = IkSkeletonCaptureHelper(
            IkDefaults.NUM_IMUS
        )

        # Preallocated capture tick scratch
        self._liveCurRawMats: np.ndarray = np.empty(0, dtype=np.float64)
        self._livePrevRawMats: np.ndarray = np.empty(0, dtype=np.float64)
        self._liveRefRawMats: np.ndarray = np.empty(0, dtype=np.float64)
        self._liveCurHmdMat: np.ndarray = np.zeros(9, dtype=np.float64)
        self._livePrevHmdMat: np.ndarray = np.zeros(9, dtype=np.float64)
        self._livePrevHmdPos: np.ndarray = np.zeros(3, dtype=np.float64)
        self._hasLivePrev: bool = False
        self._hasLiveRef: bool = False
        self._prevLiveTSec: float = 0.0
        self._standYRef: float = 0.0
        self._standStillAccumS: float = 0.0

        self._startNs: int = 0
        self._lastElapsedSec: float = 0.0
        self._liveHeadTurnFrames: int = 0
        self._liveSquatBendFrames: int = 0
        self._liveStandLocked: bool = False

        # Solve state retained between stopAndSolve and apply
        self._pendingPropCal: Optional[Any] = None
        self._pendingProp: Optional[Any] = None
        self._pendingAutoId: Optional[AutoIdResult] = None
        self._pendingSwapCandidates: list[SwapCandidate] = []
        self._pendingCanonicalSlots: np.ndarray = np.empty(0, dtype=np.int32)
        self._pendingArmsMode: ArmsResetModes = ArmsResetModes.BACK

        self._lastSummary: Optional[SetupSummaryView] = None
        self._lastError: Optional[str] = None

    @property
    def captureState(self) -> SetupState:
        return self._captureState

    @property
    def isCapturing(self) -> bool:
        return self._captureState == SetupState.CAPTURING

    @property
    def isIdle(self) -> bool:
        return self._captureState == SetupState.IDLE

    # ------------------------------------------------------------------
    # Internal tracker discovery & resource cleanup (L188-290)
    # ------------------------------------------------------------------

    def _scanPhysicalImus(
        self,
        skeleton: HumanSkeleton,
        outTrackers: Optional[list[Tracker]],
        outSlots: Optional[list[int]],
        outPool: Optional[list[Tracker]],
        outCounts4: np.ndarray,
    ) -> None:
        hpm = getattr(skeleton, "humanPoseManager", None)
        srv = getattr(hpm, "server", None) if hpm is not None else None
        hrr = getattr(skeleton, "highRateRecorder", None)
        fb = getattr(hrr, "fallbackTrackersOverride", None) if hrr is not None else None
        srv_all = getattr(srv, "allTrackers", None) if srv is not None else None
        listPool: Optional[Sequence[Tracker]] = srv_all if srv_all is not None else fb

        hasChestPos = (
            skeleton.chestTracker is not None
            and bool(skeleton.chestTracker.status.sendData)
        )
        if listPool is not None:
            poolCount = len(listPool)
            for i in range(poolCount):
                tr = listPool[i]
                if outPool is not None:
                    outPool.append(tr)
                if (
                    self.isPhysicalBodyImu(tr)
                    and tr.trackerPosition == TrackerPosition.CHEST
                ):
                    hasChestPos = True
        else:
            for i in range(self.SKELETON_TRACKER_SLOTS):
                tr = self._skeletonTrackerAtIndex(skeleton, i)
                if tr is None:
                    continue
                if outPool is not None:
                    outPool.append(tr)
                if (
                    self.isPhysicalBodyImu(tr)
                    and tr.trackerPosition == TrackerPosition.CHEST
                ):
                    hasChestPos = True
            poolCount = self.SKELETON_TRACKER_SLOTS

        seenCount = 0
        usedSlotMask = 0
        total = 0
        assigned = 0
        unassigned = 0
        assignedExtra = 0

        for i in range(poolCount):
            tr = (
                listPool[i]
                if listPool is not None
                else self._skeletonTrackerAtIndex(skeleton, i)
            )
            if tr is None or not self.isPhysicalBodyImu(tr):
                continue
            dup = False
            for s in range(seenCount):
                if self._scanSeenTrackers[s] is tr:
                    dup = True
                    break
            if dup:
                continue
            if seenCount < self.MAX_LIVE_SCAN:
                self._scanSeenTrackers[seenCount] = tr
                seenCount += 1

            pos = tr.trackerPosition
            if _is_unassigned_pos(pos):
                total += 1
                unassigned += 1
                if outTrackers is not None:
                    outTrackers.append(tr)
                if outSlots is not None:
                    outSlots.append(-1)
            else:
                slot = self.slotForTrackerPosition(pos, hasChestPos)
                if slot < 0:
                    assignedExtra += 1
                    continue
                if (usedSlotMask & (1 << slot)) != 0:
                    continue
                usedSlotMask |= 1 << slot
                total += 1
                assigned += 1
                if outTrackers is not None:
                    outTrackers.append(tr)
                if outSlots is not None:
                    outSlots.append(slot)

        for s in range(seenCount):
            self._scanSeenTrackers[s] = None

        outCounts4[0] = total
        outCounts4[1] = assigned
        outCounts4[2] = unassigned
        outCounts4[3] = assignedExtra

    def _releaseCaptureFrames(self) -> None:
        if self._capBuf is not None:
            self._capBuf.release()
        self._capBuf = None
        self._captureHelper.resetTiming()
        self._liveCurRawMats = np.empty(0, dtype=np.float64)
        self._livePrevRawMats = np.empty(0, dtype=np.float64)
        self._liveRefRawMats = np.empty(0, dtype=np.float64)

    def _clearPendingSolve(self) -> None:
        self._pendingPropCal = None
        self._pendingProp = None
        self._pendingAutoId = None
        self._pendingSwapCandidates = []
        self._pendingCanonicalSlots = np.empty(0, dtype=np.int32)
        self._snapshotPoolTrackers = []

    # ------------------------------------------------------------------
    # Session lifecycle: start / cancel / shutdown (L292-359)
    # ------------------------------------------------------------------

    def start(self, skeleton: HumanSkeleton) -> None:
        with self._lock:
            self._releaseCaptureFrames()
            self._clearPendingSolve()
            self._lastSummary = None
            self._lastError = None

            trackersList: list[Tracker] = []
            slotsList: list[int] = []
            poolList: list[Tracker] = []
            self._scanPhysicalImus(
                skeleton,
                trackersList,
                slotsList,
                poolList,
                self._liveCountsOut4,
            )

            self._kTotal = len(trackersList)
            self._capturedTrackers = trackersList
            self._initialSlots = np.asarray(slotsList, dtype=np.int32)
            self._snapAssignedCount = int(self._liveCountsOut4[1])
            self._snapUnassignedCount = int(self._liveCountsOut4[2])
            self._snapAssignedExtraCount = int(self._liveCountsOut4[3])
            self._snapshotPoolTrackers = poolList

            lua = skeleton.leftUpperArmTracker
            rua = skeleton.rightUpperArmTracker
            if lua is not None and getattr(lua, "resetsHandler", None) is not None:
                self._pendingArmsMode = lua.resetsHandler.armsResetMode
            elif rua is not None and getattr(rua, "resetsHandler", None) is not None:
                self._pendingArmsMode = rua.resetsHandler.armsResetMode
            else:
                self._pendingArmsMode = ArmsResetModes.BACK

            kAlloc = max(1, self._kTotal)
            self._captureHelper.ensureSlotCapacity(self._kTotal)
            self._captureHelper.resetTiming()
            self._liveCurRawMats = np.zeros(kAlloc * 9, dtype=np.float64)
            self._livePrevRawMats = np.zeros(kAlloc * 9, dtype=np.float64)
            self._liveRefRawMats = np.zeros(kAlloc * 9, dtype=np.float64)
            capBuf = IkCaptureBuffer(
                kSlots=self._kTotal,
                useBitmasks=False,
                trackFreshMask=True,
                includeHandRotAndReset=True,
                initialCap=self.INITIAL_CAP,
                maxFrames=self.MAX_FRAMES,
            )
            capBuf.ensureAllocated()
            self._capBuf = capBuf

            self._startNs = 0
            self._lastElapsedSec = 0.0
            self._hasLivePrev = False
            self._hasLiveRef = False
            self._prevLiveTSec = 0.0
            self._standYRef = 0.0
            self._standStillAccumS = 0.0
            self._liveHeadTurnFrames = 0
            self._liveSquatBendFrames = 0
            self._liveStandLocked = False
            self._captureState = SetupState.CAPTURING

    def cancel(self) -> None:
        with self._lock:
            self._releaseCaptureFrames()
            self._clearPendingSolve()
            self._kTotal = 0
            self._capturedTrackers = []
            self._initialSlots = np.empty(0, dtype=np.int32)
            self._snapAssignedCount = 0
            self._snapUnassignedCount = 0
            self._snapAssignedExtraCount = 0
            self._lastElapsedSec = 0.0
            self._liveHeadTurnFrames = 0
            self._liveSquatBendFrames = 0
            self._liveStandLocked = False
            self._lastSummary = None
            self._lastError = None
            self._captureState = SetupState.IDLE

    def shutdown(self) -> None:
        with self._lock:
            self.cancel()

    # ------------------------------------------------------------------
    # Live 200 Hz capture tick & progress heuristics (L361-528)
    # ------------------------------------------------------------------

    def captureTickFromSkeleton(
        self,
        skeleton: HumanSkeleton,
        nowNs: Optional[int] = None,
    ) -> None:
        with self._lock:
            if self._captureState != SetupState.CAPTURING:
                return
            buf = self._capBuf
            if buf is None:
                return

            now_ns = time.perf_counter_ns() if nowNs is None else int(nowNs)

            head = skeleton.headTracker
            if head is None:
                return
            if not head.status.sendData or not head.hasPosition or not head.hasRotation:
                return
            if not self._captureHelper.isTickReady200Hz(
                now_ns, self._capturedTrackers, self._kTotal, head
            ):
                return

            self._captureHelper.resolveHands(skeleton, now_ns)
            lHand = self._captureHelper.resolvedHandL
            rHand = self._captureHelper.resolvedHandR

            ph = head.position
            qh = head.getRotation()
            if not IkMath.isFiniteXYZ(ph.x, ph.y, ph.z) or not IkMath.isFiniteNonZeroQuat(qh):
                return

            self._captureHelper.recordTickTimestamps(
                self._capturedTrackers, self._kTotal, head, lHand, rHand, now_ns
            )

            if self._startNs == 0:
                self._startNs = now_ns
            tS = (now_ns - self._startNs) * 1e-9
            self._lastElapsedSec = tS

            hPos3 = self._captureHelper.scratchHmdPos3
            hPos3[0] = float(ph.x)
            hPos3[1] = float(ph.y)
            hPos3[2] = float(ph.z)
            hRot4 = self._captureHelper.scratchHmdRot4
            hRot4[0] = float(qh.x)
            hRot4[1] = float(qh.y)
            hRot4[2] = float(qh.z)
            hRot4[3] = float(qh.w)
            IkMath.quatToMat3(qh, self._liveCurHmdMat, 0)

            sConn = self._captureHelper.scratchConn
            sFresh = self._captureHelper.scratchFresh
            sQ = self._captureHelper.scratchQRaw
            sA = self._captureHelper.scratchARaw
            curMats = self._liveCurRawMats

            for bi in range(self._kTotal):
                tr = self._capturedTrackers[bi]
                qo = bi * 4
                ao = bi * 3
                isOptical = IkDefaults.isExternal6DofOptical(tr)
                liveRot = bool(tr.status.sendData) and bool(tr.hasRotation)
                qr = tr.getRawRotation() if liveRot else Quaternion.IDENTITY
                hasTrustedImuAcc = (
                    liveRot
                    and (not isOptical)
                    and IkDefaults.isPhysicalImuWithAccel(tr)
                    and bool(getattr(tr, "accelPolarityTrusted", True))
                )
                acc = tr.getAcceleration() if hasTrustedImuAcc else None
                isOk = (
                    liveRot
                    and IkMath.isFiniteNonZeroQuat(qr)
                    and (acc is None or IkMath.isFiniteXYZ(acc.x, acc.y, acc.z))
                )
                sConn[bi] = isOk
                if isOk:
                    tickNs = int(getattr(tr, "lastDataTickNs", 0))
                    if isOptical:
                        maxAgeNs = self.STALE_IMU_NS
                    else:
                        maxAgeNs = max(
                            self.STALE_IMU_NS,
                            int(IkDefaults.hardPacketAgeMs(tr) * 1_000_000.0),
                        )
                    sFresh[bi] = (tickNs == 0) or ((now_ns - tickNs) <= maxAgeNs)
                    sQ[qo + 0] = float(qr.x)
                    sQ[qo + 1] = float(qr.y)
                    sQ[qo + 2] = float(qr.z)
                    sQ[qo + 3] = float(qr.w)
                    if acc is not None:
                        sA[ao + 0] = float(acc.x)
                        sA[ao + 1] = float(acc.y)
                        sA[ao + 2] = float(acc.z)
                    else:
                        sA[ao + 0] = 0.0
                        sA[ao + 1] = 0.0
                        sA[ao + 2] = 0.0
                    IkMath.quatToMat3(qr, curMats, bi * 9)
                else:
                    sFresh[bi] = False
                    sQ[qo + 0] = 0.0
                    sQ[qo + 1] = 0.0
                    sQ[qo + 2] = 0.0
                    sQ[qo + 3] = 1.0
                    sA[ao + 0] = 0.0
                    sA[ao + 1] = 0.0
                    sA[ao + 2] = 0.0
                    mOff = bi * 9
                    curMats[mOff : mOff + 9] = 0.0
                    curMats[mOff + 0] = 1.0
                    curMats[mOff + 4] = 1.0
                    curMats[mOff + 8] = 1.0

            hmL = self._captureHelper.packHand(
                lHand,
                isLeft=True,
                skeleton=skeleton,
                requireFinite=True,
                absentNeedReset=True,
            )
            hmR = self._captureHelper.packHand(
                rHand,
                isLeft=False,
                skeleton=skeleton,
                requireFinite=True,
                absentNeedReset=True,
            )
            if buf.count >= self.MAX_FRAMES:
                buf.compactHalfInPlace()
                self._captureHelper.doubleSampleInterval()
            buf.appendFromHelper(tS, self._captureHelper, 0, 0, hmL, hmR)

            self._updateLiveProgress(tS, float(ph.x), float(ph.y), float(ph.z))

    def _updateLiveProgress(
        self,
        tS: float,
        phX: float,
        phY: float,
        phZ: float,
    ) -> None:
        nMat = self._kTotal * 9
        if not self._hasLivePrev:
            if nMat > 0:
                self._livePrevRawMats[:nMat] = self._liveCurRawMats[:nMat]
            self._livePrevHmdMat[:] = self._liveCurHmdMat
            self._livePrevHmdPos[0] = phX
            self._livePrevHmdPos[1] = phY
            self._livePrevHmdPos[2] = phZ
            self._prevLiveTSec = tS
            self._hasLivePrev = True
            return

        dt = max(tS - self._prevLiveTSec, 1e-3)
        wh = IkMath.angSpeedDegFlat(self._livePrevHmdMat, 0, self._liveCurHmdMat, 0, dt)
        dx = phX - float(self._livePrevHmdPos[0])
        dy = phY - float(self._livePrevHmdPos[1])
        dz = phZ - float(self._livePrevHmdPos[2])
        hmdSpeed = math.sqrt(dx * dx + dy * dy + dz * dz) / dt

        maxBodyOmega = 0.0
        for bi in range(self._kTotal):
            w = IkMath.angSpeedDegFlat(
                self._livePrevRawMats, bi * 9, self._liveCurRawMats, bi * 9, dt
            )
            if w > maxBodyOmega:
                maxBodyOmega = w

        if not self._liveStandLocked:
            if tS >= 1.0 and wh < 6.0 and hmdSpeed < 0.12 and maxBodyOmega < 5.0:
                self._standStillAccumS += dt
                if self._standStillAccumS >= 0.8:
                    self._liveStandLocked = True
            else:
                self._standStillAccumS = 0.0

        if not self._hasLiveRef and max(wh, maxBodyOmega) < 15.0:
            if nMat > 0:
                self._liveRefRawMats[:nMat] = self._liveCurRawMats[:nMat]
            self._standYRef = phY
            self._hasLiveRef = True

        if wh > 25.0 and maxBodyOmega < 15.0:
            self._liveHeadTurnFrames += 1

        if self._hasLiveRef:
            minCos = 1.0
            for bi in range(self._kTotal):
                c = IkMath.cosTiltRelativeFlat(
                    self._liveCurRawMats, bi * 9, self._liveRefRawMats, bi * 9
                )
                if c < minCos:
                    minCos = c
            if minCos < 0.94 or (self._standYRef - phY) >= 0.15:
                self._liveSquatBendFrames += 1

        if nMat > 0:
            self._livePrevRawMats[:nMat] = self._liveCurRawMats[:nMat]
        self._livePrevHmdMat[:] = self._liveCurHmdMat
        self._livePrevHmdPos[0] = phX
        self._livePrevHmdPos[1] = phY
        self._livePrevHmdPos[2] = phZ
        self._prevLiveTSec = tS

    # ------------------------------------------------------------------
    # Solve (FirstTimeSetupCalibrator.kt:530-742)
    # ------------------------------------------------------------------

    def stopAndSolve(
        self,
        skeleton: HumanSkeleton,
        trackerPositionEstimator: OnlineTrackerPositionEstimator,
    ) -> FirstTimeSetupView:
        with self._lock:
            if self._captureState != SetupState.CAPTURING:
                return self.snapshot(skeleton)

            buf = self._capBuf
            nFrames = buf.count if buf is not None else 0
            tSec = buf.tSec if buf is not None else None
            if buf is None or nFrames < 60 or self._lastElapsedSec < 2.3 or tSec is None:
                msg = (
                    f"Not enough frames captured ({nFrames}). "
                    "Record at least 5 seconds of standing, head turns, and squats/bends."
                )
                return self._failStop(skeleton, msg)

            try:
                # Step 2 confirms VR floor is properly calibrated, so ignore stale
                # pre-reset legTweaks.floorLevel (Kotlin L548-549).
                floorY = 0.0
                uNom = self._buildUNomPriors(
                    trackerPositionEstimator,
                    useLearned=(self._snapUnassignedCount == 0),
                )

                if self._snapUnassignedCount > 0:
                    k = self._kTotal
                    if k not in (6, 7, 9):
                        if k == 8 or k > 9:
                            if self._snapUnassignedCount == k:
                                msg = (
                                    f"Found {k} unassigned IMUs. Assign Foot / extra trackers "
                                    "first (or turn them off during Blind Auto-ID); "
                                    "Blind Auto-ID identifies 6, 7, or 9 core body IMUs."
                                )
                            else:
                                msg = (
                                    f"Found {k} IMUs ({self._snapUnassignedCount} unassigned). "
                                    "Assign Foot / extra trackers first (or turn them off during "
                                    "Blind Auto-ID); Blind Auto-ID identifies 6, 7, or 9 core body IMUs."
                                )
                        else:
                            msg = (
                                "Blind Auto-ID requires 6, 7, or 9 connected physical body "
                                f"IMUs (found {k})."
                            )
                        return self._failStop(skeleton, msg)

                    assert buf.aRaw is not None
                    assert buf.freshPerSlot is not None
                    assert buf.hmdPos is not None
                    assert buf.hmdRot is not None
                    assert buf.qRaw is not None

                    rawABlind = buf.aRaw
                    rawFreshBlind = buf.freshPerSlot
                    # Vectorized per-slot max finite |a| over fresh frames (Kotlin L568-584)
                    raw_fresh_2d = np.asarray(
                        rawFreshBlind[: nFrames * k], dtype=np.bool_
                    ).reshape(nFrames, k)
                    raw_a_3d = np.asarray(
                        rawABlind[: nFrames * k * 3], dtype=np.float64
                    ).reshape(nFrames, k, 3)
                    abs_a = np.abs(raw_a_3d)
                    valid_a = raw_fresh_2d[:, :, None] & np.isfinite(abs_a)
                    slotMaxAbsAcc = np.where(valid_a, abs_a, 0.0).max(axis=(0, 2))
                    accFreshBlind = (
                        raw_fresh_2d & (slotMaxAbsAcc[None, :] >= 0.05)
                    ).reshape(nFrames * k)

                    autoId = BlindTrackerAutoId.solveFromCapture(
                        n=nFrames,
                        k=k,
                        tSec=tSec,
                        ph=buf.hmdPos,
                        hmdRot=buf.hmdRot,
                        qBlind=buf.qRaw,
                        aBlind=rawABlind,
                        freshBlind=accFreshBlind,
                        hasHandL=buf.hasHandL,
                        handPosL=buf.handPosL,
                        hasHandR=buf.hasHandR,
                        handPosR=buf.handPosR,
                        yFloorM=floorY,
                        assignedRoles=None,
                    )
                    if not autoId.ok:
                        msg = (
                            autoId.promptMessage
                            or "Unable to identify tracker roles from capture."
                        )
                        return self._failStop(skeleton, msg)

                    canonicalSlots = np.asarray(
                        autoId.predictedRoles[:k], dtype=np.int32
                    ).copy()
                    swapCands = self._buildMixedSwapCandidates(autoId, canonicalSlots)

                    propCal = _new_proportions_calibrator()
                    prop = self._solveWithSlotMapping(
                        propCal=propCal,
                        skeleton=skeleton,
                        slotMapping=canonicalSlots,
                        floorY=floorY,
                        uNom=uNom,
                        usingLearnedU=False,
                        runAssignedSwaps=False,
                    )

                    mappings = self._buildUnassignedMappings(
                        autoId, assignedApplied=False
                    )
                    lrConf = bool(autoId.lrConfident)
                    extraMsg = (
                        f"Low turn excitation (SNR_LR={autoId.snrLr:.1f}): torso confident; "
                        "take 2 steps or turn slightly to confirm L/R limbs."
                        if not lrConf
                        else None
                    )
                    summary = self._buildSummaryView(
                        skeleton=skeleton,
                        prop=prop,
                        canonicalSlots=canonicalSlots,
                        unassignedMappings=mappings,
                        swapCandidates=swapCands,
                        snrLr=float(autoId.snrLr),
                        lrConfident=lrConf,
                        extraMsg=extraMsg,
                    )
                    self._lastSummary = summary

                    if not prop.ok:
                        self._lastError = prop.message
                        self._captureState = SetupState.ERROR
                        self._clearPendingSolve()
                        self._releaseCaptureFrames()
                        return self.snapshot(skeleton)

                    self._pendingPropCal = propCal
                    self._pendingProp = prop
                    self._pendingAutoId = autoId
                    self._pendingSwapCandidates = swapCands
                    self._pendingCanonicalSlots = canonicalSlots
                    self._lastError = None
                    self._captureState = SetupState.SOLVED
                    return self.snapshot(skeleton)

                # All IMUs already assigned (assigned feet / extra IMUs pass through)
                presentMask = 0
                for bi in range(self._kTotal):
                    s = int(self._initialSlots[bi])
                    if 0 <= s < IkDefaults.NUM_IMUS:
                        presentMask |= 1 << s
                hasHip = (presentMask & (1 << IkDefaults.IMU_HIP)) != 0
                hasWaist = (presentMask & (1 << IkDefaults.IMU_WAIST)) != 0
                requiredNonPelvisMask = (
                    (1 << IkDefaults.IMU_CHEST)
                    | (1 << IkDefaults.IMU_L_THIGH)
                    | (1 << IkDefaults.IMU_R_THIGH)
                    | (1 << IkDefaults.IMU_L_SHIN)
                    | (1 << IkDefaults.IMU_R_SHIN)
                )
                if (not hasHip and not hasWaist) or (
                    (presentMask & requiredNonPelvisMask) != requiredNonPelvisMask
                ):
                    return self._failStop(
                        skeleton,
                        "First-Time Setup requires Hip/Waist, Chest, and all 4 leg trackers "
                        "(6T/7T/9T) connected and assigned.",
                    )

                canonicalSlots = self._initialSlots.copy()
                if not hasHip:
                    canonicalSlots = np.where(
                        canonicalSlots == IkDefaults.IMU_WAIST,
                        IkDefaults.IMU_HIP,
                        canonicalSlots,
                    ).astype(np.int32, copy=False)

                usingLearnedU = (
                    sum(
                        1
                        for idx in range(4)
                        if (
                            trackerPositionEstimator.isEdgeGreen(2 + idx)
                            or trackerPositionEstimator.warmStarted
                        )
                    )
                    == 4
                )

                propCal = _new_proportions_calibrator()
                prop = self._solveWithSlotMapping(
                    propCal=propCal,
                    skeleton=skeleton,
                    slotMapping=canonicalSlots,
                    floorY=floorY,
                    uNom=uNom,
                    usingLearnedU=usingLearnedU,
                    runAssignedSwaps=True,
                )

                swapCands = list(prop.swapCandidates)
                snrLr = float(prop.swapSnrLr)
                lrConf = bool(prop.swapLrConfident)

                summary = self._buildSummaryView(
                    skeleton=skeleton,
                    prop=prop,
                    canonicalSlots=canonicalSlots,
                    unassignedMappings=[],
                    swapCandidates=swapCands,
                    snrLr=snrLr,
                    lrConfident=lrConf,
                    extraMsg=None,
                )
                self._lastSummary = summary

                if not prop.ok:
                    self._lastError = prop.message
                    self._captureState = SetupState.ERROR
                    self._clearPendingSolve()
                    self._releaseCaptureFrames()
                    return self.snapshot(skeleton)

                self._pendingPropCal = propCal
                self._pendingProp = prop
                self._pendingAutoId = None
                self._pendingSwapCandidates = swapCands
                self._pendingCanonicalSlots = canonicalSlots
                self._lastError = None
                self._captureState = SetupState.SOLVED
                return self.snapshot(skeleton)
            finally:
                canReSolve = (self._captureState == SetupState.SOLVED) and (
                    self._snapUnassignedCount > 0 or len(self._pendingSwapCandidates) > 0
                )
                if not canReSolve:
                    if self._captureState == SetupState.CAPTURING:
                        if self._lastError is None:
                            self._lastError = (
                                "First-time setup calibration failed unexpectedly."
                            )
                        self._captureState = SetupState.ERROR
                        self._clearPendingSolve()
                    self._releaseCaptureFrames()

    # ------------------------------------------------------------------
    # Apply (FirstTimeSetupCalibrator.kt:744-1015)
    # ------------------------------------------------------------------

    def apply(
        self,
        skeleton: HumanSkeleton,
        trackerPositionEstimator: OnlineTrackerPositionEstimator,
        applyMounting: bool = True,
        applySwaps: Optional[bool] = None,
        onMountingApplied: Optional[Callable[[], None]] = None,
        onNoMountingApplied: Optional[Callable[[], None]] = None,
    ) -> None:
        with self._lock:
            if self._captureState != SetupState.SOLVED:
                return
            curCal = self._pendingPropCal
            curProp = self._pendingProp
            curSummary = self._lastSummary
            if (
                curCal is None
                or curProp is None
                or curSummary is None
                or not curProp.ok
            ):
                self.cancel()
                return

            try:
                doSwaps = (
                    curSummary.defaultApplySwaps
                    if applySwaps is None
                    else bool(applySwaps)
                )
                autoId = self._pendingAutoId
                targetSlots = self._pendingCanonicalSlots.copy()
                modifiedTrackers: list[Tracker] = []

                if autoId is not None:
                    # Mixed or blind unassigned mode
                    finalAssign = np.full(self._kTotal, -1, dtype=np.int32)
                    occupiedByKeptPre = np.zeros(IkDefaults.NUM_IMUS, dtype=np.bool_)
                    equiv6TWaistAsHip = (
                        self._kTotal == 6 and not self._hasPreAssignedHip()
                    )

                    if doSwaps:
                        # Apply confident pre-assigned corrections and assign unassigned
                        for bi in range(self._kTotal):
                            initR = int(self._initialSlots[bi])
                            predR = int(autoId.predictedRoles[bi])
                            tier = autoId.boneTiers[bi]
                            if initR >= 0:
                                usePred = self._isConfidentRoleDisagreement(
                                    initR, predR, autoId
                                )
                                finalAssign[bi] = predR if usePred else initR
                                occupiedByKeptPre[int(finalAssign[bi])] = True
                            else:
                                canAssign = (
                                    self._isTorsoTier(tier)
                                    or bool(autoId.lrConfident)
                                    or doSwaps
                                )
                                if canAssign:
                                    finalAssign[bi] = predR

                        # Guard against collisions if one pre-assigned tracker kept
                        # initR on non-confident L/R
                        usedMask = np.zeros(IkDefaults.NUM_IMUS, dtype=np.bool_)
                        for bi in range(self._kTotal):
                            s = int(finalAssign[bi])
                            if self._initSlotKept(bi, s):
                                usedMask[s] = True
                                if equiv6TWaistAsHip and s == IkDefaults.IMU_WAIST:
                                    usedMask[IkDefaults.IMU_HIP] = True
                        for bi in range(self._kTotal):
                            if int(self._initialSlots[bi]) >= 0 and not self._initSlotKept(
                                bi, int(finalAssign[bi])
                            ):
                                s = int(finalAssign[bi])
                                if s >= 0 and bool(usedMask[s]):
                                    finalAssign[bi] = int(self._initialSlots[bi])
                                finalS = int(finalAssign[bi])
                                if finalS >= 0:
                                    usedMask[finalS] = True
                                    if (
                                        equiv6TWaistAsHip
                                        and finalS == IkDefaults.IMU_WAIST
                                    ):
                                        usedMask[IkDefaults.IMU_HIP] = True
                        for bi in range(self._kTotal):
                            if int(self._initialSlots[bi]) < 0:
                                s = int(finalAssign[bi])
                                if s >= 0 and bool(usedMask[s]):
                                    finalAssign[bi] = self._findFreeRoleForTier(
                                        autoId.boneTiers[bi], usedMask
                                    )
                                if int(finalAssign[bi]) >= 0:
                                    usedMask[int(finalAssign[bi])] = True
                    else:
                        # Keep all pre-assigned trackers at initial slots;
                        # assign confident unassigned trackers
                        usedMask = np.zeros(IkDefaults.NUM_IMUS, dtype=np.bool_)
                        for bi in range(self._kTotal):
                            initR = int(self._initialSlots[bi])
                            if initR >= 0:
                                finalAssign[bi] = initR
                                usedMask[initR] = True
                                if equiv6TWaistAsHip and initR == IkDefaults.IMU_WAIST:
                                    usedMask[IkDefaults.IMU_HIP] = True
                        for bi in range(self._kTotal):
                            if int(self._initialSlots[bi]) < 0:
                                tier = autoId.boneTiers[bi]
                                canAssign = self._isTorsoTier(tier) or bool(
                                    autoId.lrConfident
                                )
                                if canAssign:
                                    s = int(autoId.predictedRoles[bi])
                                    if bool(usedMask[s]):
                                        s = self._findFreeRoleForTier(tier, usedMask)
                                    finalAssign[bi] = s
                                    if s >= 0:
                                        usedMask[s] = True

                    finalHasHip = bool(np.any(finalAssign == IkDefaults.IMU_HIP))
                    for bi in range(self._kTotal):
                        target = int(finalAssign[bi])
                        tr = self._capturedTrackers[bi]
                        if target >= 0 and target != int(self._initialSlots[bi]):
                            tr.trackerPosition = self.trackerPositionForSlot(target)
                            modifiedTrackers.append(tr)
                        canonicalTarget = (
                            IkDefaults.IMU_HIP
                            if (not finalHasHip and target == IkDefaults.IMU_WAIST)
                            else target
                        )
                        targetSlots[bi] = (
                            canonicalTarget
                            if canonicalTarget >= 0
                            else int(self._pendingCanonicalSlots[bi])
                        )
                else:
                    # All IMUs already assigned
                    targetSlots[:] = self._pendingCanonicalSlots
                    if doSwaps and len(self._pendingSwapCandidates) > 0:
                        swappedSlot = np.zeros(IkDefaults.NUM_IMUS, dtype=np.bool_)
                        legHalfSwapped = False
                        for cand in self._pendingSwapCandidates:
                            ra = int(cand.roleA)
                            rb = int(cand.roleB)
                            if not (
                                0 <= ra < IkDefaults.NUM_IMUS
                                and 0 <= rb < IkDefaults.NUM_IMUS
                            ):
                                continue
                            if bool(swappedSlot[ra]) or bool(swappedSlot[rb]):
                                continue
                            isSingleLegPair = (
                                ra == IkDefaults.IMU_L_THIGH
                                and rb == IkDefaults.IMU_R_THIGH
                            ) or (
                                ra == IkDefaults.IMU_L_SHIN
                                and rb == IkDefaults.IMU_R_SHIN
                            )
                            if (
                                isSingleLegPair
                                and legHalfSwapped
                                and not cand.reason.startswith("Paired full-leg")
                            ):
                                continue
                            biA = self._indexOfSlot(targetSlots, ra)
                            biB = self._indexOfSlot(targetSlots, rb)
                            if biA < 0 or biB < 0 or biA == biB:
                                continue
                            trA = self._capturedTrackers[biA]
                            trB = self._capturedTrackers[biB]
                            posA = trA.trackerPosition
                            posB = trB.trackerPosition
                            trA.trackerPosition = posB
                            trB.trackerPosition = posA
                            targetSlots[biA] = rb
                            targetSlots[biB] = ra
                            swappedSlot[ra] = True
                            swappedSlot[rb] = True
                            if isSingleLegPair:
                                legHalfSwapped = True
                            modifiedTrackers.append(trA)
                            modifiedTrackers.append(trB)

                # Sync skeleton synchronously and persist tracker assignments if VRServer active
                if len(modifiedTrackers) > 0:
                    hpm = getattr(skeleton, "humanPoseManager", None)
                    srv = getattr(hpm, "server", None) if hpm is not None else None
                    hrr = getattr(skeleton, "highRateRecorder", None)
                    fb = (
                        getattr(hrr, "fallbackTrackersOverride", None)
                        if hrr is not None
                        else None
                    )
                    srv_all = getattr(srv, "allTrackers", None) if srv is not None else None
                    if srv_all is not None:
                        syncList = srv_all
                    elif fb is not None:
                        syncList = fb
                    else:
                        syncList = self.collectAllTrackersForSync(
                            skeleton, self._snapshotPoolTrackers
                        )
                    skeleton.setTrackersFromList(syncList)
                    if srv is not None:
                        srv_hpm = getattr(srv, "humanPoseManager", None)
                        cfg_mgr = getattr(srv, "configManager", None)
                        vr_cfg = (
                            getattr(cfg_mgr, "vrConfig", None)
                            if cfg_mgr is not None
                            else None
                        )
                        for tr in modifiedTrackers:
                            if srv_hpm is not None and hasattr(srv_hpm, "trackerUpdated"):
                                srv_hpm.trackerUpdated(tr)
                            if vr_cfg is not None and hasattr(vr_cfg, "writeTrackerConfig"):
                                vr_cfg.writeTrackerConfig(tr)
                        if hasattr(srv, "refreshTrackersDriftCompensationEnabled"):
                            srv.refreshTrackersDriftCompensationEnabled()
                        if cfg_mgr is not None and hasattr(cfg_mgr, "saveConfig"):
                            cfg_mgr.saveConfig()
                        if hasattr(srv, "updateSkeletonModel"):
                            srv.updateSkeletonModel()

                # Re-solve proportions + mounting + zpSVF4 warm-start whenever slots
                # changed from stop's canonical order
                needReSolve = (len(modifiedTrackers) > 0) and (
                    not np.array_equal(targetSlots, self._pendingCanonicalSlots)
                )
                if needReSolve:
                    if (
                        self._capBuf is None
                        or self._capBuf.tSec is None
                        or self._capBuf.count <= 0
                    ):
                        self._lastError = "Capture buffers unavailable for re-solve."
                        self._captureState = SetupState.ERROR
                        return
                    # Step 2 confirms VR floor is properly calibrated, so ignore stale
                    # pre-reset legTweaks.floorLevel (Kotlin L944-945).
                    floorY = 0.0
                    uNom = self._buildUNomPriors(
                        trackerPositionEstimator, useLearned=False
                    )
                    reCal = _new_proportions_calibrator()
                    reProp = self._solveWithSlotMapping(
                        propCal=reCal,
                        skeleton=skeleton,
                        slotMapping=targetSlots,
                        floorY=floorY,
                        uNom=uNom,
                        usingLearnedU=False,
                        runAssignedSwaps=False,
                        releaseBufAfterExtract=True,
                    )
                    if not reProp.ok:
                        self._lastError = reProp.message
                        self._lastSummary = self._buildSummaryView(
                            skeleton=skeleton,
                            prop=reProp,
                            canonicalSlots=targetSlots,
                            unassignedMappings=self._buildMappingsAfterApply(autoId),
                            swapCandidates=(
                                [] if doSwaps else self._pendingSwapCandidates
                            ),
                            snrLr=curSummary.snrLr,
                            lrConfident=curSummary.lrConfident,
                            extraMsg=None,
                        )
                        self._captureState = SetupState.ERROR
                        return
                    effectiveCal = reCal
                    effectiveProp = reProp
                else:
                    effectiveCal = curCal
                    effectiveProp = curProp

                warmStart = effectiveProp.solvedStrapWarmStart
                applied = effectiveCal.applyLastProposal(
                    skeleton, applyMounting=applyMounting
                )
                if applied:
                    trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
                    if applyMounting and effectiveProp.mountingAvailable:
                        if warmStart is not None and len(warmStart) > 0:
                            trackerPositionEstimator.loadWarmStartDoubleArrays(
                                warmStart
                            )
                            trackerPositionEstimator.captureCurrentMountRotFix(
                                skeleton
                            )
                        if onMountingApplied is not None:
                            onMountingApplied()
                    else:
                        if onNoMountingApplied is not None:
                            onNoMountingApplied()

                keepExtra = (
                    curSummary.message
                    if (
                        not curSummary.lrConfident
                        and autoId is not None
                        and not doSwaps
                    )
                    else None
                )
                self._lastSummary = self._buildSummaryView(
                    skeleton=skeleton,
                    prop=effectiveProp,
                    canonicalSlots=targetSlots,
                    unassignedMappings=self._buildMappingsAfterApply(autoId),
                    swapCandidates=[] if doSwaps else self._pendingSwapCandidates,
                    snrLr=curSummary.snrLr,
                    lrConfident=curSummary.lrConfident,
                    extraMsg=keepExtra,
                )
                self._lastError = None
                self._captureState = SetupState.IDLE
            except Exception as t:
                self._lastError = (
                    str(t) or f"First-time setup apply failed ({type(t).__name__})."
                )
                self._captureState = SetupState.ERROR
                raise
            finally:
                self._clearPendingSolve()
                self._releaseCaptureFrames()

    # ------------------------------------------------------------------
    # Snapshot (FirstTimeSetupCalibrator.kt:1017-1051)
    # ------------------------------------------------------------------

    def snapshot(self, skeleton: HumanSkeleton) -> FirstTimeSetupView:
        with self._lock:
            st = self._captureState
            if st in (SetupState.CAPTURING, SetupState.SOLVED):
                totalImus = self._kTotal
                assignedImus = self._snapAssignedCount
                unassignedImus = self._snapUnassignedCount
            else:
                self._scanPhysicalImus(
                    skeleton, None, None, None, self._liveCountsOut4
                )
                totalImus = int(self._liveCountsOut4[0])
                assignedImus = int(self._liveCountsOut4[1])
                unassignedImus = int(self._liveCountsOut4[2])

            curFrames = self._capBuf.count if self._capBuf is not None else 0
            ready = (
                st == SetupState.CAPTURING
                and curFrames >= self.READY_MIN_FRAMES
                and self._lastElapsedSec >= self.READY_MIN_SEC
            )
            return FirstTimeSetupView(
                state=st.name,
                connectedImuCount=totalImus,
                assignedImuCount=assignedImus,
                unassignedImuCount=unassignedImus,
                elapsedSec=self._lastElapsedSec,
                frameCount=curFrames,
                headTurnFrames=self._liveHeadTurnFrames,
                squatBendFrames=self._liveSquatBendFrames,
                standLocked=self._liveStandLocked,
                readyToSolve=ready,
                errorMessage=self._lastError,
                summary=self._lastSummary,
            )

    # ------------------------------------------------------------------
    # Slot/swap/mapping helpers (FirstTimeSetupCalibrator.kt:1053-1188)
    # ------------------------------------------------------------------

    @staticmethod
    def _indexOfSlot(slots: np.ndarray, role: int) -> int:
        matches = np.nonzero(slots == role)[0]
        return int(matches[0]) if matches.size > 0 else -1

    def _initSlotKept(self, bi: int, assignedSlot: int) -> bool:
        init_s = int(self._initialSlots[bi])
        return init_s >= 0 and assignedSlot == init_s

    @staticmethod
    def _findFreeRoleForTier(tier: BoneTier, usedMask: np.ndarray) -> int:
        if tier == BoneTier.HIP:
            return IkDefaults.IMU_HIP if not bool(usedMask[IkDefaults.IMU_HIP]) else -1
        if tier == BoneTier.WAIST:
            return (
                IkDefaults.IMU_WAIST if not bool(usedMask[IkDefaults.IMU_WAIST]) else -1
            )
        if tier == BoneTier.CHEST:
            return (
                IkDefaults.IMU_CHEST if not bool(usedMask[IkDefaults.IMU_CHEST]) else -1
            )
        if tier == BoneTier.THIGH:
            if not bool(usedMask[IkDefaults.IMU_L_THIGH]):
                return IkDefaults.IMU_L_THIGH
            if not bool(usedMask[IkDefaults.IMU_R_THIGH]):
                return IkDefaults.IMU_R_THIGH
            return -1
        if tier == BoneTier.SHIN:
            if not bool(usedMask[IkDefaults.IMU_L_SHIN]):
                return IkDefaults.IMU_L_SHIN
            if not bool(usedMask[IkDefaults.IMU_R_SHIN]):
                return IkDefaults.IMU_R_SHIN
            return -1
        if tier == BoneTier.UPPER_ARM:
            if not bool(usedMask[IkDefaults.IMU_L_UA]):
                return IkDefaults.IMU_L_UA
            if not bool(usedMask[IkDefaults.IMU_R_UA]):
                return IkDefaults.IMU_R_UA
            return -1
        return -1

    def _hasPreAssignedHip(self) -> bool:
        return bool(np.any(self._initialSlots == IkDefaults.IMU_HIP))

    def _isEquivalent6TWaistAsHip(self, initSlot: int, predSlot: int) -> bool:
        return (
            self._kTotal == 6
            and not self._hasPreAssignedHip()
            and initSlot == IkDefaults.IMU_WAIST
            and predSlot == IkDefaults.IMU_HIP
        )

    def _isConfidentRoleDisagreement(
        self,
        initSlot: int,
        predSlot: int,
        autoId: AutoIdResult,
    ) -> bool:
        if initSlot == predSlot or self._isEquivalent6TWaistAsHip(initSlot, predSlot):
            return False
        initTier = BlindTrackerAutoId.roleToBoneTier(initSlot)
        predTier = BlindTrackerAutoId.roleToBoneTier(predSlot)
        if (
            initTier != predTier
            or self._isTorsoSlot(initSlot)
            or self._isTorsoSlot(predSlot)
        ):
            return True
        if initTier in (BoneTier.THIGH, BoneTier.SHIN):
            return bool(autoId.lrConfident)
        if initTier == BoneTier.UPPER_ARM:
            return bool(autoId.lrConfident) or bool(autoId.armLrConfident)
        return False

    def _buildMixedSwapCandidates(
        self,
        autoId: AutoIdResult,
        canonicalSlots: np.ndarray,
    ) -> list[SwapCandidate]:
        if self._snapAssignedCount == 0:
            return []
        out: list[SwapCandidate] = []
        seenPairs: set[int] = set()
        for bi in range(self._kTotal):
            initR = int(self._initialSlots[bi])
            if initR < 0:
                continue
            predR = int(autoId.predictedRoles[bi])
            if initR == predR or self._isEquivalent6TWaistAsHip(initR, predR):
                continue
            if not self._isConfidentRoleDisagreement(initR, predR, autoId):
                # Keep pre-assigned L/R when L/R turning confidence is below threshold
                if int(canonicalSlots[bi]) != initR:
                    partnerBi = self._indexOfSlot(canonicalSlots, initR)
                    if partnerBi >= 0 and partnerBi != bi:
                        canonicalSlots[partnerBi] = canonicalSlots[bi]
                        canonicalSlots[bi] = initR
                continue
            ra = min(initR, predR)
            rb = max(initR, predR)
            key = (ra << 8) | rb
            if key in seenPairs:
                continue
            seenPairs.add(key)
            label = (
                f"{BlindTrackerAutoId.roleLabel(ra)}"
                f"<->{BlindTrackerAutoId.roleLabel(rb)}"
            )
            reason = f"Auto-ID disagreement (snrLr={autoId.snrLr:.1f})"
            out.append(SwapCandidate(ra, rb, label, 1.0, reason))
        return out

    def _buildUnassignedMappings(
        self,
        autoId: AutoIdResult,
        assignedApplied: bool,
    ) -> list[UnassignedMappingView]:
        out: list[UnassignedMappingView] = []
        for bi in range(self._kTotal):
            if int(self._initialSlots[bi]) >= 0:
                continue
            tr = self._capturedTrackers[bi]
            role = int(autoId.predictedRoles[bi])
            tier = autoId.boneTiers[bi]
            conf = self._isTorsoTier(tier) or bool(autoId.lrConfident)
            out.append(
                UnassignedMappingView(
                    trackerId=int(tr.id),
                    trackerName=str(tr.name),
                    predictedRole=BlindTrackerAutoId.roleLabel(role),
                    predictedRoleIndex=role,
                    bodyPart=self.trackerPositionForSlot(role).name,
                    boneTier=tier.name,
                    confident=conf,
                    assigned=bool(assignedApplied and not _is_unassigned_pos(tr.trackerPosition)),
                )
            )
        return out

    def _buildMappingsAfterApply(
        self,
        autoId: Optional[AutoIdResult],
    ) -> list[UnassignedMappingView]:
        if autoId is None:
            return []
        return self._buildUnassignedMappings(autoId, assignedApplied=True)

    @staticmethod
    def _buildUNomPriors(
        est: OnlineTrackerPositionEstimator,
        useLearned: bool,
    ) -> np.ndarray:
        nEdges = OnlineTrackerPositionEstimator.NUM_EDGES
        out = np.zeros((nEdges, 6), dtype=np.float64)
        for e in range(nEdges):
            if useLearned and (2 <= e <= 5) and (est.isEdgeGreen(e) or est.warmStarted):
                est.copyEdgeU(e, out[e])
            else:
                est.copyEdgePrior(e, out[e])
        return out

    # ------------------------------------------------------------------
    # Vectorized canonical SoA packing & proportions solve (L1190-1299)
    # ------------------------------------------------------------------

    def _packCanonicalFromBuffer(
        self,
        buf: IkCaptureBuffer,
        nFrames: int,
        slotMapping: np.ndarray,
        connMaskArr: np.ndarray,
        freshMaskArr: np.ndarray,
        qCanon: np.ndarray,
        aCanon: np.ndarray,
    ) -> None:
        assert buf.connPerSlot is not None
        assert buf.freshPerSlot is not None
        assert buf.qRaw is not None
        assert buf.aRaw is not None

        connMaskArr[:nFrames] = 0
        freshMaskArr[:nFrames] = 0
        qCanon3d = qCanon[: nFrames * 36].reshape(nFrames, IkDefaults.NUM_IMUS, 4)
        qCanon3d[:, :, :3] = 0.0
        qCanon3d[:, :, 3] = 1.0
        aCanon3d = aCanon[: nFrames * 27].reshape(nFrames, IkDefaults.NUM_IMUS, 3)
        aCanon3d[:, :, :] = 0.0

        if nFrames <= 0 or self._kTotal <= 0:
            return

        kAlloc = buf.kAlloc
        bConn2d = buf.connPerSlot[: nFrames * kAlloc].reshape(nFrames, kAlloc)
        bFresh2d = buf.freshPerSlot[: nFrames * kAlloc].reshape(nFrames, kAlloc)
        bQ3d = buf.qRaw[: nFrames * kAlloc * 4].reshape(nFrames, kAlloc, 4)
        bA3d = buf.aRaw[: nFrames * kAlloc * 3].reshape(nFrames, kAlloc, 3)

        cm = connMaskArr[:nFrames]
        fm = freshMaskArr[:nFrames]
        zero32 = np.int32(0)

        for bi in range(self._kTotal):
            slot = int(slotMapping[bi])
            if slot < 0 or slot >= IkDefaults.NUM_IMUS:
                continue
            cCol = bConn2d[:, bi]
            if not np.any(cCol):
                continue
            bit = np.int32(1 << slot)
            cm |= np.where(cCol, bit, zero32)
            fCol = cCol & bFresh2d[:, bi]
            fm |= np.where(fCol, bit, zero32)
            qCanon3d[cCol, slot, :] = bQ3d[cCol, bi, :]
            aCanon3d[cCol, slot, :] = bA3d[cCol, bi, :]

    def _solveWithSlotMapping(
        self,
        propCal: Any,
        skeleton: HumanSkeleton,
        slotMapping: np.ndarray,
        floorY: float,
        uNom: np.ndarray,
        usingLearnedU: bool,
        runAssignedSwaps: bool,
        releaseBufAfterExtract: bool = False,
    ) -> Any:
        buf = self._capBuf
        assert buf is not None
        if (not releaseBufAfterExtract) and buf.count > self.MAX_RETAINED_SOLVE_FRAMES:
            buf.compactHalfInPlace()

        nFrames = buf.count
        tSec = buf.tSec
        hmdP = buf.hmdPos
        hmdR = buf.hmdRot
        bHasL = buf.hasHandL
        bHasRotL = buf.hasHandRotL
        bPosL = buf.handPosL
        bRotL = buf.handRotL
        bNeedL = buf.handNeedResetL
        bHasR = buf.hasHandR
        bHasRotR = buf.hasHandRotR
        bPosR = buf.handPosR
        bRotR = buf.handRotR
        bNeedR = buf.handNeedResetR

        assert tSec is not None and hmdP is not None and hmdR is not None
        assert bHasL is not None and bHasRotL is not None
        assert bPosL is not None and bRotL is not None and bNeedL is not None
        assert bHasR is not None and bHasRotR is not None
        assert bPosR is not None and bRotR is not None and bNeedR is not None

        connMaskArr = np.zeros(nFrames, dtype=np.int32)
        freshMaskArr = np.zeros(nFrames, dtype=np.int32)
        qCanon = np.zeros(nFrames * 36, dtype=np.float64)
        aCanon = np.zeros(nFrames * 27, dtype=np.float64)
        self._packCanonicalFromBuffer(
            buf, nFrames, slotMapping, connMaskArr, freshMaskArr, qCanon, aCanon
        )
        if releaseBufAfterExtract:
            self._releaseCaptureFrames()

        armsCopy = [self._pendingArmsMode] * IkDefaults.NUM_IMUS
        return propCal.solveFromCanonicalArrays(
            nFrames=nFrames,
            tSec=tSec,
            hmdPosArr=hmdP,
            hmdRotArr=hmdR,
            connMaskArr=connMaskArr,
            freshMaskArr=freshMaskArr,
            qRawArr=qCanon,
            aRawArr=aCanon,
            hasHandLArr=bHasL,
            hasHandRotLArr=bHasRotL,
            handPosLArr=bPosL,
            handRotLArr=bRotL,
            handNeedRstLArr=bNeedL,
            hasHandRArr=bHasR,
            hasHandRotRArr=bHasRotR,
            handPosRArr=bPosR,
            handRotRArr=bRotR,
            handNeedRstRArr=bNeedR,
            armsCopy=armsCopy,
            hpm=skeleton.humanPoseManager,
            yFloorM=floorY,
            uNomPriors=uNom,
            usingLearnedU=usingLearnedU,
            liveHeadTurnCount=self._liveHeadTurnFrames,
            liveSquatBendCount=self._liveSquatBendFrames,
            runAssignedSwaps=runAssignedSwaps,
        )

    # ------------------------------------------------------------------
    # Summary & error views (FirstTimeSetupCalibrator.kt:1301-1402)
    # ------------------------------------------------------------------

    def _buildSummaryView(
        self,
        skeleton: HumanSkeleton,
        prop: Any,
        canonicalSlots: np.ndarray,
        unassignedMappings: list[UnassignedMappingView],
        swapCandidates: list[SwapCandidate],
        snrLr: float,
        lrConfident: bool,
        extraMsg: Optional[str],
    ) -> SetupSummaryView:
        hasWaist = bool(np.any(canonicalSlots == IkDefaults.IMU_WAIST))
        hasLeftArm = bool(np.any(canonicalSlots == IkDefaults.IMU_L_UA))
        hasRightArm = bool(np.any(canonicalSlots == IkDefaults.IMU_R_UA))

        totalEdges = (
            (2 if hasWaist else 1)
            + 4
            + (1 if hasLeftArm else 0)
            + (1 if hasRightArm else 0)
        )
        readyEdges = 0
        warmMap = prop.solvedStrapWarmStart
        if prop.ok and warmMap is not None and len(warmMap) > 0:
            tmpEst = OnlineTrackerPositionEstimator()
            pm = prop.proposedMeters
            hpm = skeleton.humanPoseManager
            tmpEst.setActiveTopology(hasWaist, hasLeftArm, hasRightArm)
            tmpEst.setNominalPriors(
                upperChestLen=float(
                    pm.get(
                        SkeletonConfigOffsets.UPPER_CHEST,
                        hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST),
                    )
                ),
                chestLen=float(
                    pm.get(
                        SkeletonConfigOffsets.CHEST,
                        hpm.getOffset(SkeletonConfigOffsets.CHEST),
                    )
                ),
                waistLen=float(
                    pm.get(
                        SkeletonConfigOffsets.WAIST,
                        hpm.getOffset(SkeletonConfigOffsets.WAIST),
                    )
                ),
                hipLen=float(
                    pm.get(
                        SkeletonConfigOffsets.HIP,
                        hpm.getOffset(SkeletonConfigOffsets.HIP),
                    )
                ),
                upperLegLen=float(
                    pm.get(
                        SkeletonConfigOffsets.UPPER_LEG,
                        hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG),
                    )
                ),
                lowerLegLen=float(
                    pm.get(
                        SkeletonConfigOffsets.LOWER_LEG,
                        hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG),
                    )
                ),
                upperArmLen=float(
                    pm.get(
                        SkeletonConfigOffsets.UPPER_ARM,
                        hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM),
                    )
                ),
                hipsWidth=float(
                    pm.get(
                        SkeletonConfigOffsets.HIPS_WIDTH,
                        hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH),
                    )
                ),
                shouldersWidth=float(
                    pm.get(
                        SkeletonConfigOffsets.SHOULDERS_WIDTH,
                        hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH),
                    )
                ),
                useAnatomicalColdPriors=True,
            )
            readyEdges = int(tmpEst.loadWarmStartDoubleArrays(warmMap))

        msg = (
            prop.message
            if (extraMsg is None or not extraMsg.strip())
            else f"{prop.message}; {extraMsg}"
        )
        return SetupSummaryView(
            ok=bool(prop.ok),
            message=str(msg),
            eyeHeightCm=float(prop.eyeHeightCm),
            estimatedFullHeightCm=float(prop.estimatedFullHeightCm),
            footSlideOldCm=float(prop.footSlideOldCm),
            footSlideNewCm=float(prop.footSlideNewCm),
            mountingAppliedCount=int(prop.mountingAppliedCount),
            mountingTotalCount=int(prop.mountingTotalCount),
            mountingSummary=str(prop.mountingSummary),
            strapWarmStartReadyCount=readyEdges,
            strapWarmStartTotalCount=totalEdges,
            armsSolved=bool(prop.armsSolved),
            armSummary=str(prop.armSummary),
            floorMismatchDetected=bool(prop.floorMismatchDetected),
            estimatedFloorOffsetCm=float(prop.estimatedFloorOffsetCm),
            unassignedDetectedCount=len(unassignedMappings),
            unassignedMappings=unassignedMappings,
            swapDetected=len(swapCandidates) > 0,
            snrLr=float(snrLr),
            lrConfident=bool(lrConfident),
            defaultApplySwaps=(float(snrLr) >= self.SNR_LR_CONFIDENT),
            swapCandidates=swapCandidates,
            diffs=list(prop.diffs),
        )

    def _failStop(
        self,
        skeleton: HumanSkeleton,
        msg: str,
    ) -> FirstTimeSetupView:
        self._lastError = msg
        self._lastSummary = SetupSummaryView(
            ok=False,
            message=msg,
            eyeHeightCm=0.0,
            estimatedFullHeightCm=0.0,
            footSlideOldCm=0.0,
            footSlideNewCm=0.0,
            mountingAppliedCount=0,
            mountingTotalCount=0,
            mountingSummary="",
            strapWarmStartReadyCount=0,
            strapWarmStartTotalCount=0,
            armsSolved=False,
            armSummary="",
            floorMismatchDetected=False,
            estimatedFloorOffsetCm=0.0,
            unassignedDetectedCount=self._snapUnassignedCount,
            unassignedMappings=[],
            swapDetected=False,
            snrLr=0.0,
            lrConfident=False,
            defaultApplySwaps=False,
            swapCandidates=[],
            diffs=[],
        )
        self._captureState = SetupState.ERROR
        self._clearPendingSolve()
        self._releaseCaptureFrames()
        return self.snapshot(skeleton)


__all__ = [
    "FirstTimeSetupCalibrator",
    "FirstTimeSetupView",
    "SetupResult",
    "SetupSnapshot",
    "SetupState",
    "SetupSummaryView",
    "State",
    "UnassignedMappingView",
]
