"""1-to-1 Python mirror of ``IkDefaults.kt``, ``IkHeadingConfigManager.kt``, and
``IkHeadingManager.kt`` (SlimeVR-Server commit ``0b6adc1a4``).

Defines:
- ``IkDefaults``: canonical 9-IMU slot indices, 8/9 edge slots, proper
  octahedral rotation group ``O_24`` tables & helpers, and tracker predicates.
- ``IkHeadingConfig`` & ``IkHeadingConfigManager``: 20-field config dataclass
  with atomic YAML/JSON persistence (``ik_heading_config.yml``), SHA-256
  salted anonymized tracker IDs, and anatomical strap/mounting validation.
- ``IkHeadingManager``: unified coordinator for Track A/B/C SHARK modules,
  config fan-out, stay-aligned ownership checks, 200+ Hz ``preUpdatePose`` /
  ``applyAutoHeadingDownstream`` / ``applySpineIk`` / ``postUpdatePose``
  lifecycle, calibration auto-stop (300 s cap), reset tiers, immutable 4 Hz
  status snapshots, support summary, and clean ``try/finally`` shutdown.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import secrets
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from shark_py.slimevr.bone import Bone, BoneType
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import Quaternion, Vector3
from shark_py.slimevr.tracker import Tracker, TrackerFilters

try:
    import yaml as _yaml
except ImportError:  # pragma: no cover - optional fallback to JSON
    _yaml = None

_LOG = logging.getLogger(__name__)


# ============================================================================
# IkDefaults (mirror of IkDefaults.kt, 254 L)
# ============================================================================


class IkDefaults:
    """Shared slot indices, O_24 polarity group helpers, tracker predicates, and
    tuning constants for the SHARK IK & Auto-Heading stack (``IkDefaults.kt``).
    """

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
    EDGE_HIP_CHEST_DIRECT: int = 8  # 9th shortcut edge active when WAIST tracker is absent
    TOTAL_EDGE_SLOTS: int = 9
    SPINE_OUT_DIM: int = 12

    DEG_TO_RAD: float = math.pi / 180.0
    RAD_TO_DEG: float = 180.0 / math.pi

    MAX_PACKET_AGE_MS: float = 50.0
    MIN_EDGE_INFO: float = 180.0
    UPRIGHT_FRAC_MIN: float = 0.45
    MAX_SLEW_DEG_PER_S: float = 0.5
    POST_SIT_BURST_SLEW_DEG_PER_S: float = 1.5
    POST_SIT_RESCUE_WINDOW_S: float = 60.0
    POST_SIT_BURST_WINDOW_S: float = 45.0
    POST_SIT_MIN_INFO: float = 450.0
    POST_SIT_MIN_DRIFT_DEG: float = 15.0
    SUSTAINED_NON_UPRIGHT_MIN_S: float = 30.0
    MHE_GAIN: float = 0.12

    SPINE_MODE_ANALYTICAL: str = "ANALYTICAL"

    # Proper octahedral rotation group O_24 (24 signed 3x3 axis permutations, det = +1).
    O24_COUNT: int = 24
    O24_IDENTITY: int = 0
    O24_RZ_90: int = 1
    O24_RZ_180: int = 2
    O24_RZ_270: int = 3

    O24_PERM: np.ndarray = np.array(
        [
            # 0..3: R_z(0, +90, 180, 270)
            0, 1, 2,
            1, 0, 2,
            0, 1, 2,
            1, 0, 2,
            # 4..5: remaining even (0,1,2)
            0, 1, 2,
            0, 1, 2,
            # 6..9: even (1,2,0)
            1, 2, 0,
            1, 2, 0,
            1, 2, 0,
            1, 2, 0,
            # 10..13: even (2,0,1)
            2, 0, 1,
            2, 0, 1,
            2, 0, 1,
            2, 0, 1,
            # 14..15: remaining odd (1,0,2)
            1, 0, 2,
            1, 0, 2,
            # 16..19: odd (0,2,1)
            0, 2, 1,
            0, 2, 1,
            0, 2, 1,
            0, 2, 1,
            # 20..23: odd (2,1,0)
            2, 1, 0,
            2, 1, 0,
            2, 1, 0,
            2, 1, 0,
        ],
        dtype=np.int32,
    )
    O24_PERM.flags.writeable = False

    O24_SIGN: np.ndarray = np.array(
        [
            # 0..3: R_z(0, +90, 180, 270)
            1, 1, 1,
            -1, 1, 1,
            -1, -1, 1,
            1, -1, 1,
            # 4..5: Rx(180), Ry(180)
            1, -1, -1,
            -1, 1, -1,
            # 6..9: even (1,2,0), product of signs = +1
            1, 1, 1,
            1, -1, -1,
            -1, 1, -1,
            -1, -1, 1,
            # 10..13: even (2,0,1), product of signs = +1
            1, 1, 1,
            1, -1, -1,
            -1, 1, -1,
            -1, -1, 1,
            # 14..15: odd (1,0,2), product of signs = -1
            1, 1, -1,
            -1, -1, -1,
            # 16..19: odd (0,2,1), product of signs = -1
            1, -1, 1,
            1, 1, -1,
            -1, 1, 1,
            -1, -1, -1,
            # 20..23: odd (2,1,0), product of signs = -1
            1, 1, -1,
            -1, 1, 1,
            1, -1, 1,
            -1, -1, -1,
        ],
        dtype=np.int32,
    )
    O24_SIGN.flags.writeable = False

    O24_LABELS: tuple[str, ...] = (
        "I",
        "Rz(+90)",
        "Rz(180)",
        "Rz(270)",
        "Rx(180)",
        "Ry(180)",
        "O24(+y,+z,+x)",
        "O24(+y,-z,-x)",
        "O24(-y,+z,-x)",
        "O24(-y,-z,+x)",
        "O24(+z,+x,+y)",
        "O24(+z,-x,-y)",
        "O24(-z,+x,-y)",
        "O24(-z,-x,+y)",
        "O24(+y,+x,-z)",
        "O24(-y,-x,-z)",
        "Rx(+90)",
        "Rx(270)",
        "O24(-x,+z,+y)",
        "O24(-x,-z,-y)",
        "Ry(+90)",
        "Ry(270)",
        "O24(+z,-y,+x)",
        "O24(-z,-y,-x)",
    )

    @staticmethod
    def o24Label(op: int) -> str:
        if 0 <= op < IkDefaults.O24_COUNT:
            return IkDefaults.O24_LABELS[op]
        return "I"

    @staticmethod
    def applyO24ToVec3(op: int, v: Vector3) -> Vector3:
        if op <= 0 or op >= IkDefaults.O24_COUNT:
            return v
        base = op * 3
        perm = IkDefaults.O24_PERM
        sign = IkDefaults.O24_SIGN
        vx = v.x
        vy = v.y
        vz = v.z

        p0 = int(perm[base])
        c0 = (vx if p0 == 0 else (vy if p0 == 1 else vz)) * int(sign[base])
        p1 = int(perm[base + 1])
        c1 = (vx if p1 == 0 else (vy if p1 == 1 else vz)) * int(sign[base + 1])
        p2 = int(perm[base + 2])
        c2 = (vx if p2 == 0 else (vy if p2 == 1 else vz)) * int(sign[base + 2])
        return Vector3(float(c0), float(c1), float(c2))

    @staticmethod
    def applyO24(op: int, v: Vector3) -> Vector3:
        return IkDefaults.applyO24ToVec3(op, v)

    @staticmethod
    def applyO24Into(
        op: int,
        ax: float,
        ay: float,
        az: float,
        out: np.ndarray,
        off: int = 0,
    ) -> None:
        if op <= 0 or op >= IkDefaults.O24_COUNT:
            out[off] = ax
            out[off + 1] = ay
            out[off + 2] = az
            return
        base = op * 3
        perm = IkDefaults.O24_PERM
        sign = IkDefaults.O24_SIGN

        p0 = int(perm[base])
        out[off] = (ax if p0 == 0 else (ay if p0 == 1 else az)) * int(sign[base])
        p1 = int(perm[base + 1])
        out[off + 1] = (ax if p1 == 0 else (ay if p1 == 1 else az)) * int(sign[base + 1])
        p2 = int(perm[base + 2])
        out[off + 2] = (ax if p2 == 0 else (ay if p2 == 1 else az)) * int(sign[base + 2])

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


# ============================================================================
# Snapshot / View Dataclasses (defined before sibling imports to prevent cycles)
# ============================================================================


@dataclass(frozen=True)
class ConfigView:
    autoHeadingEnabled: bool
    strapAdaptationEnabled: bool
    rigidSpineIkEnabled: bool
    spineIkMode: str
    warmStartStraps: bool
    proportionsPromptDismissed: bool
    lowImpactScheduling: bool
    poseDisagreementGuardEnabled: bool = False
    onlineMountingEnabled: bool = True
    seatedDriftEnabled: bool = True
    backgroundReferenceEstimatorEnabled: bool = True
    sharkEnabled: bool = True


@dataclass(frozen=True)
class SeatedDriftView:
    enabled: bool
    seatedPostureActive: bool
    activeSeatedCount: int
    estDriftDpm: np.ndarray
    appliedSeatedDeg: np.ndarray
    learnedAxisCount: np.ndarray
    bPcbNormDpm: np.ndarray
    bWalkDpm: np.ndarray


@dataclass(frozen=True)
class SessionShiftView:
    shiftDetected: bool
    dismissed: bool
    evaluated: bool
    maxShiftDeg: float
    dominantCue: str
    activeElapsedS: float
    thresholdDeg: float


@dataclass(frozen=True)
class LiveSwapView:
    active: bool
    dismissed: bool
    message: Optional[str]
    primaryLabel: Optional[str]
    roleA: int
    roleB: int
    snrLr: float
    wSignedCm: float
    treeGapScore: float
    candidates: list[Any]


@dataclass(frozen=True)
class UnassignedMappingView:
    trackerId: int
    trackerName: str
    predictedRole: str
    predictedRoleIndex: int
    bodyPart: str
    boneTier: str
    confident: bool
    assigned: bool


@dataclass(frozen=True)
class SetupSummaryView:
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
    swapCandidates: list[Any]
    diffs: list[Any]


@dataclass(frozen=True)
class FirstTimeSetupView:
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


@dataclass(frozen=True)
class OnlineMountingView:
    enabled: bool
    active: bool
    acceptedSec: float
    maxOffsetDeg: float
    offsetsDeg: np.ndarray


@dataclass(frozen=True)
class HighDisturbanceTrackerFilterView:
    enabled: bool
    active: bool
    minW: float
    dampedCount: int
    dampedNode: Optional[str]


@dataclass(frozen=True)
class RigidSpineView:
    enabled: bool
    active: bool
    mode: str
    pausedForAutoBone: bool
    lastStepMs: float
    fsHz: float
    latestDeltasDeg: np.ndarray


@dataclass(frozen=True)
class RecorderView:
    recording: bool
    elapsedSec: float
    framesWritten: int
    lastFileName: Optional[str]


@dataclass(frozen=True)
class ProportionsView:
    status: str
    shouldPrompt: bool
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
    proposal: Optional[Any]
    errorMessage: Optional[str]
    savedRecordingPath: Optional[str] = None
    savedRecordingName: Optional[str] = None
    savedRecordingBytes: int = 0
    autoStoppedAtLimit: bool = False


@dataclass(frozen=True)
class TrackerVisualView:
    bodyPart: str
    boneType: str
    connected: bool
    learned: bool
    localOffsetMeters: np.ndarray
    worldPos: np.ndarray
    worldRot: np.ndarray
    pcbLocalRot: np.ndarray
    appliedYawDeg: float


@dataclass(frozen=True)
class IkStatusSnapshot:
    schemaVersion: int
    serverVersion: str
    timestampMs: int
    config: ConfigView
    autoHeading: Any
    trackerPositionEstimator: Any
    rigidSpineIk: RigidSpineView
    highDisturbanceFilter: HighDisturbanceTrackerFilterView
    proportions: ProportionsView
    recorder: RecorderView
    mounting: Any
    onlineMounting: OnlineMountingView
    trackerVisuals: list[TrackerVisualView]
    seatedDrift: SeatedDriftView
    sessionShift: SessionShiftView
    liveSwap: LiveSwapView
    firstTimeSetup: FirstTimeSetupView
    backgroundReference: Any
    filteringWarning: bool


@dataclass(frozen=True)
class _CalibRecMeta:
    path: Optional[str] = None
    name: Optional[str] = None
    bytes: int = 0
    autoStopped: bool = False


_EMPTY_REC_META = _CalibRecMeta()


# ============================================================================
# Lightweight IkThreadSchedulerHook & HighRateRecorder fallback helpers
# ============================================================================


class _AtomicInt:
    __slots__ = ("_val", "_lock")

    def __init__(self, initial: int = 0) -> None:
        self._val: int = int(initial)
        self._lock = threading.Lock()

    def get(self) -> int:
        return self._val

    def incrementAndGet(self) -> int:
        with self._lock:
            self._val += 1
            return self._val


class IkThreadSchedulerHook:
    """Lightweight Python mirror of ``IkThreadSchedulerHook`` (low-impact toggle)."""

    class ThreadRole(Enum):
        BACKGROUND_SMOOTHER = "BACKGROUND_SMOOTHER"
        AUTO_HEADING = "AUTO_HEADING"
        CONFIG_PERSIST = "CONFIG_PERSIST"

    _lowImpactEnabled: bool = True
    configGeneration: _AtomicInt = _AtomicInt(0)

    @classmethod
    def isLowImpactEnabled(cls) -> bool:
        return cls._lowImpactEnabled

    @classmethod
    def setLowImpactEnabled(cls, enabled: bool) -> None:
        flag = bool(enabled)
        if cls._lowImpactEnabled != flag:
            cls._lowImpactEnabled = flag
            cls.configGeneration.incrementAndGet()

    @classmethod
    def applyToCurrentThread(cls, role: ThreadRole) -> None:
        # Python does not set OS EcoQoS/SCHED_IDLE per thread directly here;
        # hook preserved for 1-to-1 call parity with Kotlin.
        _ = role


_IMU_NAMES_9: tuple[str, ...] = (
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

_DEFAULT_SERVER_VERSION: str = "shark_py-0b6adc1a4"
_DEFAULT_RECORDER_VERSION: int = 1


def _build_raw_tracker_identity_key(tr: Tracker) -> str:
    dev = getattr(tr, "device", None)
    dev_id = getattr(dev, "id", None) if dev is not None else None
    dev_name = getattr(dev, "name", None) if dev is not None else None
    t_num = getattr(tr, "trackerNum", 0)
    t_name = getattr(tr, "name", "") or ""
    if dev_name:
        return f"dev:{dev_name}:num:{t_num}"
    if dev_id is not None:
        return f"devId:{dev_id}:num:{t_num}"
    return f"trk:{t_name}:id:{getattr(tr, 'id', 0)}"


def _classify_os_family() -> str:
    sys_name = platform.system().lower()
    if "windows" in sys_name:
        return "windows"
    if "linux" in sys_name:
        return "linux"
    if "darwin" in sys_name or "mac" in sys_name:
        return "macos"
    return "other"


def _classify_device_model(
    displayName: Optional[str],
    name: Optional[str],
    devName: Optional[str],
    manufacturer: Optional[str],
) -> str:
    combined = " ".join(
        s for s in (displayName, name, devName, manufacturer) if s
    ).strip()
    if not combined:
        return "unknown"
    low = combined.lower()
    for token, label in (
        ("quest 3", "meta_quest_3"),
        ("quest 2", "meta_quest_2"),
        ("quest pro", "meta_quest_pro"),
        ("index", "valve_index"),
        ("vive", "htc_vive"),
        ("pico", "pico"),
        ("bigscreen", "bigscreen_beyond"),
        ("slimevr", "slimevr"),
    ):
        if token in low:
            return label
    return "other"


def _classify_connection_class(dev: Optional[Any]) -> str:
    if dev is None:
        return "none"
    cls_name = type(dev).__name__.lower()
    if "udp" in cls_name:
        return "udp"
    if "hid" in cls_name or "usb" in cls_name:
        return "hid"
    if "ble" in cls_name or "bluetooth" in cls_name:
        return "ble"
    return "other"


def _classify_board_class(boardType: Optional[Any]) -> str:
    if boardType is None:
        return "UNKNOWN"
    return getattr(boardType, "name", str(boardType))


def _sanitize_firmware_version(fw: Optional[str]) -> str:
    if not fw:
        return "unknown"
    raw = str(fw).strip()
    if not raw:
        return "unknown"
    return "".join(ch if 0x20 <= ord(ch) <= 0x7E else "_" for ch in raw)


def _resolve_controller_tracker(
    skeleton: HumanSkeleton,
    isLeft: bool,
    otherHand: Optional[Tracker],
    fallbackList: Optional[Sequence[Tracker]],
) -> Optional[Tracker]:
    direct = skeleton.leftHandTracker if isLeft else skeleton.rightHandTracker
    if direct is not None and direct.status.sendData:
        return direct
    if fallbackList:
        want = "LEFT_HAND" if isLeft else "RIGHT_HAND"
        for tr in fallbackList:
            if tr is None or tr is otherHand or not tr.status.sendData:
                continue
            pos = getattr(tr, "trackerPosition", None)
            if pos is not None and getattr(pos, "name", "") == want:
                return tr
    return None


# ============================================================================
# Lazy Track A/B/C module loader (avoids circular imports & eases partial trees)
# ============================================================================

_MODULE_SPECS: dict[str, tuple[str, str]] = {
    "OnlineTrackerPositionEstimator": ("shark_py.shark.otpe", "OnlineTrackerPositionEstimator"),
    "AutoHeadingRecovery": ("shark_py.shark.auto_heading_recovery", "AutoHeadingRecovery"),
    "HighDisturbanceTrackerFilter": (
        "shark_py.shark.high_disturbance_filter",
        "HighDisturbanceTrackerFilter",
    ),
    "AnalyticalSmoothSpine": (
        "shark_py.shark.analytical_smooth_spine",
        "AnalyticalSmoothSpine",
    ),
    "HmdRecenterGuard": ("shark_py.shark.hmd_recenter_guard", "HmdRecenterGuard"),
    "TrackerAccelPolarityMonitor": (
        "shark_py.shark.tracker_accel_polarity",
        "TrackerAccelPolarityMonitor",
    ),
    "PhysicsProportionsCalibrator": (
        "shark_py.shark.calib_proportions",
        "PhysicsProportionsCalibrator",
    ),
    "ContinuousMountingCalibrator": (
        "shark_py.shark.calib_mounting",
        "ContinuousMountingCalibrator",
    ),
    "OnlineMountingEstimator": ("shark_py.shark.online_mounting", "OnlineMountingEstimator"),
    "SessionShiftDetector": ("shark_py.shark.session_shift_detector", "SessionShiftDetector"),
    "LiveSwapMonitor": ("shark_py.shark.live_swap_monitor", "LiveSwapMonitor"),
    "FirstTimeSetupCalibrator": (
        "shark_py.shark.calib_first_time_setup",
        "FirstTimeSetupCalibrator",
    ),
    "BackgroundReferenceEstimator": (
        "shark_py.shark.bg_reference_estimator",
        "BackgroundReferenceEstimator",
    ),
}

_LAZY_CACHE: dict[str, Any] = {}


def _load_shark_class(name: str) -> Any:
    cached = _LAZY_CACHE.get(name)
    if cached is not None:
        return cached
    mod_path, attr_name = _MODULE_SPECS[name]
    mod = importlib.import_module(mod_path)
    cls = getattr(mod, attr_name)
    _LAZY_CACHE[name] = cls
    return cls


def _try_load_shark_class(name: str) -> Optional[Any]:
    try:
        return _load_shark_class(name)
    except Exception:
        return None


# Fallback edge table matching OnlineTrackerPositionEstimator.ALL_EDGES in case
# isValidSavedStrapOffsets is called before OTPE is available.
_FALLBACK_EDGE_INDEX_BY_NAME: dict[str, int] = {
    "HIP->WAIST": 0,
    "WAIST->CHEST": 1,
    "HIP->L_TH": 2,
    "HIP->R_TH": 3,
    "L_TH->L_SH": 4,
    "R_TH->R_SH": 5,
    "CH->L_UA": 6,
    "CH->R_UA": 7,
    "HIP->CHEST": 8,
}


# ============================================================================
# IkHeadingConfig & IkHeadingConfigManager (mirror of IkHeadingConfigManager.kt)
# ============================================================================


@dataclass
class IkHeadingConfig:
    """Exact 20-field mirror of ``IkHeadingConfig`` (``IkHeadingConfigManager.kt:21-79``)."""

    version: int = 1
    autoHeadingEnabled: bool = True
    strapAdaptationEnabled: bool = True
    rigidSpineIkEnabled: bool = True
    spineIkMode: str = IkDefaults.SPINE_MODE_ANALYTICAL
    warmStartStraps: bool = True
    proportionsPromptDismissed: bool = False
    lowImpactScheduling: bool = True
    poseDisagreementGuardEnabled: bool = False
    onlineMountingEnabled: bool = True
    seatedDriftEnabled: bool = True
    seatedTorsoFenceEnabled: bool = True
    backgroundReferenceEstimatorEnabled: bool = True
    savedStrapTimestampMs: int = 0
    savedStrapOffsets: dict[str, list[float]] = field(default_factory=dict)
    savedMountingTimestampMs: int = 0
    savedMountingOffsetsDeg: list[float] = field(default_factory=list)
    sharkEnabled: bool = True
    trackerIdSalt: str = ""
    trackerIdMap: dict[str, str] = field(default_factory=dict)

    SPINE_MODE_ANALYTICAL: str = IkDefaults.SPINE_MODE_ANALYTICAL

    @staticmethod
    def sanitizeSpineMode(raw: Optional[str]) -> str:
        _ = raw
        return IkHeadingConfig.SPINE_MODE_ANALYTICAL

    def deepCopy(self) -> IkHeadingConfig:
        offsets_copy: dict[str, list[float]] = {
            str(k): [float(x) for x in v] for k, v in self.savedStrapOffsets.items()
        }
        mounting_copy: list[float] = [float(x) for x in self.savedMountingOffsetsDeg]
        tracker_id_map_copy: dict[str, str] = {
            str(k): str(v) for k, v in self.trackerIdMap.items()
        }
        return IkHeadingConfig(
            version=int(self.version),
            autoHeadingEnabled=bool(self.autoHeadingEnabled),
            strapAdaptationEnabled=bool(self.strapAdaptationEnabled),
            rigidSpineIkEnabled=bool(self.rigidSpineIkEnabled),
            spineIkMode=IkHeadingConfig.sanitizeSpineMode(self.spineIkMode),
            warmStartStraps=bool(self.warmStartStraps),
            proportionsPromptDismissed=bool(self.proportionsPromptDismissed),
            lowImpactScheduling=bool(self.lowImpactScheduling),
            poseDisagreementGuardEnabled=bool(self.poseDisagreementGuardEnabled),
            onlineMountingEnabled=bool(self.onlineMountingEnabled),
            seatedDriftEnabled=bool(self.seatedDriftEnabled),
            seatedTorsoFenceEnabled=bool(self.seatedTorsoFenceEnabled),
            backgroundReferenceEstimatorEnabled=bool(self.backgroundReferenceEstimatorEnabled),
            savedStrapTimestampMs=int(self.savedStrapTimestampMs),
            savedStrapOffsets=offsets_copy,
            savedMountingTimestampMs=int(self.savedMountingTimestampMs),
            savedMountingOffsetsDeg=mounting_copy,
            sharkEnabled=bool(self.sharkEnabled),
            trackerIdSalt=str(self.trackerIdSalt),
            trackerIdMap=tracker_id_map_copy,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "autoHeadingEnabled": bool(self.autoHeadingEnabled),
            "strapAdaptationEnabled": bool(self.strapAdaptationEnabled),
            "rigidSpineIkEnabled": bool(self.rigidSpineIkEnabled),
            "spineIkMode": IkHeadingConfig.sanitizeSpineMode(self.spineIkMode),
            "warmStartStraps": bool(self.warmStartStraps),
            "proportionsPromptDismissed": bool(self.proportionsPromptDismissed),
            "lowImpactScheduling": bool(self.lowImpactScheduling),
            "poseDisagreementGuardEnabled": bool(self.poseDisagreementGuardEnabled),
            "onlineMountingEnabled": bool(self.onlineMountingEnabled),
            "seatedDriftEnabled": bool(self.seatedDriftEnabled),
            "seatedTorsoFenceEnabled": bool(self.seatedTorsoFenceEnabled),
            "backgroundReferenceEstimatorEnabled": bool(self.backgroundReferenceEstimatorEnabled),
            "savedStrapTimestampMs": int(self.savedStrapTimestampMs),
            "savedStrapOffsets": {
                str(k): [float(x) for x in v] for k, v in self.savedStrapOffsets.items()
            },
            "savedMountingTimestampMs": int(self.savedMountingTimestampMs),
            "savedMountingOffsetsDeg": [float(x) for x in self.savedMountingOffsetsDeg],
            "sharkEnabled": bool(self.sharkEnabled),
            "trackerIdSalt": str(self.trackerIdSalt),
            "trackerIdMap": {str(k): str(v) for k, v in self.trackerIdMap.items()},
        }

    @classmethod
    def from_dict(cls, raw: Optional[Mapping[str, Any]]) -> IkHeadingConfig:
        if not raw or not isinstance(raw, Mapping):
            return cls()
        defaults = cls()

        def _b(key: str, default: bool) -> bool:
            v = raw.get(key, default)
            return default if v is None else bool(v)

        def _i(key: str, default: int) -> int:
            v = raw.get(key, default)
            return default if v is None else int(v)

        def _s(key: str, default: str) -> str:
            v = raw.get(key, default)
            return default if v is None else str(v)

        raw_strap = raw.get("savedStrapOffsets")
        strap_offsets: dict[str, list[float]] = {}
        if isinstance(raw_strap, Mapping):
            for k, vals in raw_strap.items():
                if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                    strap_offsets[str(k)] = [float(x) for x in vals]

        raw_mount = raw.get("savedMountingOffsetsDeg")
        mount_offsets: list[float] = []
        if isinstance(raw_mount, Sequence) and not isinstance(raw_mount, (str, bytes)):
            mount_offsets = [float(x) for x in raw_mount]

        raw_id_map = raw.get("trackerIdMap")
        id_map: dict[str, str] = {}
        if isinstance(raw_id_map, Mapping):
            for k, v in raw_id_map.items():
                if v is not None:
                    id_map[str(k)] = str(v)

        return cls(
            version=_i("version", defaults.version),
            autoHeadingEnabled=_b("autoHeadingEnabled", defaults.autoHeadingEnabled),
            strapAdaptationEnabled=_b("strapAdaptationEnabled", defaults.strapAdaptationEnabled),
            rigidSpineIkEnabled=_b("rigidSpineIkEnabled", defaults.rigidSpineIkEnabled),
            spineIkMode=cls.sanitizeSpineMode(raw.get("spineIkMode")),
            warmStartStraps=_b("warmStartStraps", defaults.warmStartStraps),
            proportionsPromptDismissed=_b(
                "proportionsPromptDismissed", defaults.proportionsPromptDismissed
            ),
            lowImpactScheduling=_b("lowImpactScheduling", defaults.lowImpactScheduling),
            poseDisagreementGuardEnabled=_b(
                "poseDisagreementGuardEnabled", defaults.poseDisagreementGuardEnabled
            ),
            onlineMountingEnabled=_b("onlineMountingEnabled", defaults.onlineMountingEnabled),
            seatedDriftEnabled=_b("seatedDriftEnabled", defaults.seatedDriftEnabled),
            seatedTorsoFenceEnabled=_b("seatedTorsoFenceEnabled", defaults.seatedTorsoFenceEnabled),
            backgroundReferenceEstimatorEnabled=_b(
                "backgroundReferenceEstimatorEnabled",
                defaults.backgroundReferenceEstimatorEnabled,
            ),
            savedStrapTimestampMs=_i("savedStrapTimestampMs", defaults.savedStrapTimestampMs),
            savedStrapOffsets=strap_offsets,
            savedMountingTimestampMs=_i(
                "savedMountingTimestampMs", defaults.savedMountingTimestampMs
            ),
            savedMountingOffsetsDeg=mount_offsets,
            sharkEnabled=_b("sharkEnabled", defaults.sharkEnabled),
            trackerIdSalt=_s("trackerIdSalt", defaults.trackerIdSalt),
            trackerIdMap=id_map,
        )


@dataclass(frozen=True)
class TrackerIdAssignResult:
    id: str
    salt: str
    mutated: bool


class IkHeadingConfigManager:
    """Atomic YAML/JSON persistence for Unified IK & Heading Recovery settings
    (``IkHeadingConfigManager.kt``).
    """

    FILE_NAME: str = "ik_heading_config.yml"
    MAX_SAVED_LEVER_NORM_M: float = 0.45
    MAX_SAVED_RADIAL_M: float = 0.30
    TrackerIdAssignResult = TrackerIdAssignResult

    def __init__(self, configFile: Optional[Path | str] = None) -> None:
        if configFile is None:
            self._configFile: Path = self.resolveSiblingPath(None)
        elif isinstance(configFile, Path):
            self._configFile = configFile
        else:
            self._configFile = Path(configFile)
        self._lock = threading.RLock()
        self._config: IkHeadingConfig = IkHeadingConfig()

    @classmethod
    def from_vr_config_path(cls, vrConfigPath: Optional[str]) -> IkHeadingConfigManager:
        return cls(cls.resolveSiblingPath(vrConfigPath))

    @property
    def config(self) -> IkHeadingConfig:
        return self._config

    def getConfigPath(self) -> Path:
        return self._configFile

    @staticmethod
    def generateTrackerIdSalt() -> str:
        return secrets.token_hex(16)

    @staticmethod
    def resolveOrAssignTrackerId(
        salt: str,
        idMap: dict[str, str],
        rawKey: str,
    ) -> TrackerIdAssignResult:
        salt_was_blank = not salt or not salt.strip()
        effective_salt = (
            IkHeadingConfigManager.generateTrackerIdSalt() if salt_was_blank else salt
        )
        digest = hashlib.sha256(f"{effective_salt}:{rawKey}".encode("utf-8")).hexdigest()
        existing = idMap.get(digest)
        if existing is not None and existing.strip():
            return TrackerIdAssignResult(existing, effective_salt, salt_was_blank)
        max_idx = 0
        for v in idMap.values():
            if len(v) >= 2 and v[0] == "T":
                try:
                    n = int(v[1:])
                except ValueError:
                    n = None
                if n is not None and n > max_idx:
                    max_idx = n
        assigned = f"T{max_idx + 1}"
        idMap[digest] = assigned
        return TrackerIdAssignResult(assigned, effective_salt, True)

    @staticmethod
    def isValidSavedStrapOffsets(offsets: Optional[Mapping[str, Sequence[float]]]) -> bool:
        if offsets is None or len(offsets) == 0:
            return False

        otpe_cls = _try_load_shark_class("OnlineTrackerPositionEstimator")
        if otpe_cls is not None:
            known_by_name: dict[str, int] = {ed.name: int(ed.index) for ed in otpe_cls.ALL_EDGES}
            leg_names = (
                otpe_cls.EDGES[2].name,
                otpe_cls.EDGES[3].name,
                otpe_cls.EDGES[4].name,
                otpe_cls.EDGES[5].name,
            )
            waist_names = (otpe_cls.EDGES[0].name, otpe_cls.EDGES[1].name)
            direct_name = otpe_cls.EDGE_HIP_CHEST.name
        else:
            known_by_name = _FALLBACK_EDGE_INDEX_BY_NAME
            leg_names = ("HIP->L_TH", "HIP->R_TH", "L_TH->L_SH", "R_TH->R_SH")
            waist_names = ("HIP->WAIST", "WAIST->CHEST")
            direct_name = "HIP->CHEST"

        for k in offsets.keys():
            if k not in known_by_name:
                return False

        # Require the 4 leg edges (2..5) plus either waist spine (0 & 1) or direct HIP->CHEST (8)
        if not all(n in offsets for n in leg_names):
            return False
        has_waist_spine = (waist_names[0] in offsets) and (waist_names[1] in offsets)
        has_direct_spine = direct_name in offsets
        if not has_waist_spine and not has_direct_spine:
            return False

        max_norm = IkHeadingConfigManager.MAX_SAVED_LEVER_NORM_M
        max_rad = IkHeadingConfigManager.MAX_SAVED_RADIAL_M
        for name, vals in offsets.items():
            ed_idx = known_by_name.get(name)
            if ed_idx is None:
                return False
            if vals is None or len(vals) != 6:
                return False
            v0 = float(vals[0])
            v1 = float(vals[1])
            v2 = float(vals[2])
            v3 = float(vals[3])
            v4 = float(vals[4])
            v5 = float(vals[5])
            if not (
                math.isfinite(v0)
                and math.isfinite(v1)
                and math.isfinite(v2)
                and math.isfinite(v3)
                and math.isfinite(v4)
                and math.isfinite(v5)
            ):
                return False
            norm_p = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
            norm_c = math.sqrt(v3 * v3 + v4 * v4 + v5 * v5)
            rad_p = math.hypot(v0, v2)
            rad_c = math.hypot(v3, v5)
            if norm_p > max_norm or norm_c > max_norm:
                return False
            if rad_p > max_rad or rad_c > max_rad:
                return False
            # Enforce anatomical axial sign invariants (sensor never inverted inside parent joint)
            if ed_idx in (1, IkDefaults.EDGE_HIP_CHEST_DIRECT):
                if v4 >= 0.0:
                    return False
            elif ed_idx in (2, 3):
                if v4 <= 0.0:
                    return False
            elif ed_idx in (4, 5):
                if v1 >= 0.0 or v4 <= 0.0:
                    return False
            elif ed_idx in (6, 7):
                if v4 <= 0.0:
                    return False
        return True

    @staticmethod
    def isValidSavedMountingOffsets(offsets: Optional[Sequence[float]]) -> bool:
        ome_cls = _try_load_shark_class("OnlineMountingEstimator")
        num_slots = int(ome_cls.NUM_SLOTS) if ome_cls is not None else 7
        max_offset_deg = float(ome_cls.MAX_OFFSET_DEG) if ome_cls is not None else 30.0
        if offsets is None or len(offsets) != num_slots:
            return False
        limit = max_offset_deg + 1e-6
        for raw_v in offsets:
            v = float(raw_v)
            if not math.isfinite(v) or abs(v) > limit:
                return False
        return True

    @staticmethod
    def resolveSiblingPath(vrConfigPath: Optional[str | Path]) -> Path:
        if vrConfigPath is not None:
            raw_s = str(vrConfigPath).strip()
            if raw_s:
                parent = Path(raw_s).resolve().parent
                return parent / IkHeadingConfigManager.FILE_NAME
        app_data = os.environ.get("APPDATA", "").strip()
        if app_data:
            return Path(app_data) / "dev.slimevr.SlimeVR" / IkHeadingConfigManager.FILE_NAME
        return Path(IkHeadingConfigManager.FILE_NAME).resolve()

    def load(self) -> IkHeadingConfig:
        with self._lock:
            p = self._configFile
            if not p.exists() or not p.is_file():
                self._config = IkHeadingConfig()
                return self._config
            try:
                text = p.read_text(encoding="utf-8")
                if not text.strip():
                    loaded = IkHeadingConfig()
                elif p.suffix.lower() == ".json":
                    data = json.loads(text)
                    loaded = IkHeadingConfig.from_dict(data if isinstance(data, Mapping) else None)
                elif _yaml is not None:
                    data = _yaml.safe_load(text)
                    loaded = IkHeadingConfig.from_dict(data if isinstance(data, Mapping) else None)
                else:
                    data = json.loads(text)
                    loaded = IkHeadingConfig.from_dict(data if isinstance(data, Mapping) else None)
                loaded.spineIkMode = IkHeadingConfig.sanitizeSpineMode(loaded.spineIkMode)
                if loaded.savedStrapOffsets and not self.isValidSavedStrapOffsets(
                    loaded.savedStrapOffsets
                ):
                    _LOG.warning(
                        "[IkHeadingConfig] Discarding corrupted/out-of-bounds savedStrapOffsets on load"
                    )
                    loaded.savedStrapOffsets.clear()
                    loaded.savedStrapTimestampMs = 0
                if loaded.savedMountingOffsetsDeg and not self.isValidSavedMountingOffsets(
                    loaded.savedMountingOffsetsDeg
                ):
                    _LOG.warning(
                        "[IkHeadingConfig] Discarding corrupted/out-of-bounds savedMountingOffsetsDeg on load"
                    )
                    loaded.savedMountingOffsetsDeg.clear()
                    loaded.savedMountingTimestampMs = 0
                self._config = loaded
                _LOG.info("[IkHeadingConfig] Loaded %s", p)
                return self._config
            except Exception as exc:
                _LOG.warning(
                    "[IkHeadingConfig] Failed to load %s (%s), using defaults", p, exc
                )
                self._config = IkHeadingConfig()
                return self._config

    def save(self, newConfig: Optional[IkHeadingConfig] = None) -> bool:
        with self._lock:
            cfg = self._config if newConfig is None else newConfig
            self._config = cfg
            target = self._configFile.resolve()
            tmp_path = Path(f"{target}.tmp")
            try:
                parent = target.parent
                if not parent.exists():
                    parent.mkdir(parents=True, exist_ok=True)
                payload = cfg.to_dict()
                if target.suffix.lower() == ".json" or _yaml is None:
                    serialized = json.dumps(payload, indent=2)
                else:
                    serialized = _yaml.safe_dump(
                        payload,
                        sort_keys=False,
                        default_flow_style=False,
                        width=4096,
                    )
                tmp_path.write_text(serialized, encoding="utf-8")
                os.replace(str(tmp_path), str(target))
                return True
            except Exception as exc:
                _LOG.error("[IkHeadingConfig] Failed to save %s: %s", target, exc)
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except Exception:
                    pass
                return False

    def update(self, mutator: Callable[[IkHeadingConfig], None]) -> IkHeadingConfig:
        with self._lock:
            nxt = self._config.deepCopy()
            mutator(nxt)
            self.save(nxt)
            return nxt


# ============================================================================
# Helper for copy/replace on snapshot dataclasses
# ============================================================================


def _with_rec_meta(snap: Any, meta: _CalibRecMeta) -> Any:
    if snap is None:
        return None
    copy_fn = getattr(snap, "copy", None)
    if callable(copy_fn):
        try:
            return copy_fn(
                savedRecordingPath=meta.path,
                savedRecordingName=meta.name,
                savedRecordingBytes=meta.bytes,
                autoStoppedAtLimit=meta.autoStopped,
            )
        except TypeError:
            pass
    if dataclasses.is_dataclass(snap):
        field_names = {f.name for f in dataclasses.fields(snap)}
        kwargs: dict[str, Any] = {}
        if "savedRecordingPath" in field_names:
            kwargs["savedRecordingPath"] = meta.path
        if "savedRecordingName" in field_names:
            kwargs["savedRecordingName"] = meta.name
        if "savedRecordingBytes" in field_names:
            kwargs["savedRecordingBytes"] = meta.bytes
        if "autoStoppedAtLimit" in field_names:
            kwargs["autoStoppedAtLimit"] = meta.autoStopped
        if kwargs:
            return dataclasses.replace(snap, **kwargs)
    return snap


def _default_config_path(skeleton: Any) -> Path:
    hpm = getattr(skeleton, "humanPoseManager", None)
    srv = getattr(hpm, "server", None) if hpm is not None else None
    if srv is not None:
        cm = getattr(srv, "configManager", None)
        cfg_path = getattr(cm, "configPath", None) if cm is not None else None
        return IkHeadingConfigManager.resolveSiblingPath(cfg_path)
    return Path(tempfile.gettempdir()) / f"slimevr_headless_ik_heading_{time.time_ns()}.yml"


# ============================================================================
# IkHeadingManager (exact 1-to-1 mirror of IkHeadingManager.kt, 1972 L)
# ============================================================================


class IkHeadingManager:
    """Unified coordinator for all SHARK IK & Heading Recovery modules
    (``IkHeadingManager.kt`` at commit ``0b6adc1a4``).
    """

    # Nested view aliases matching Kotlin ``IkHeadingManager.<View>``
    ConfigView = ConfigView
    SeatedDriftView = SeatedDriftView
    SessionShiftView = SessionShiftView
    LiveSwapView = LiveSwapView
    UnassignedMappingView = UnassignedMappingView
    SetupSummaryView = SetupSummaryView
    FirstTimeSetupView = FirstTimeSetupView
    OnlineMountingView = OnlineMountingView
    HighDisturbanceTrackerFilterView = HighDisturbanceTrackerFilterView
    RigidSpineView = RigidSpineView
    RecorderView = RecorderView
    ProportionsView = ProportionsView
    TrackerVisualView = TrackerVisualView
    IkStatusSnapshot = IkStatusSnapshot

    MAX_CALIB_DURATION_NS: int = 300_000_000_000
    _SNAPSHOT_INTERVAL_NS: int = 250_000_000  # 4 Hz
    _RAD_TO_DEG: float = 180.0 / math.pi
    _FILTER_NODE_LABELS: tuple[str, ...] = (
        "HIP",
        "WAIST",
        "CHEST",
        "L_THIGH",
        "R_THIGH",
        "L_SHIN",
        "R_SHIN",
        "L_UA",
        "R_UA",
    )

    def __init__(
        self,
        skeleton: HumanSkeleton,
        configPath: Optional[Path | str] = None,
        startBackgroundWorker: bool = False,
        *,
        configManager: Optional[IkHeadingConfigManager] = None,
        trackerAccelPolarityMonitor: Optional[Any] = None,
        trackerPositionEstimator: Optional[Any] = None,
        autoHeading: Optional[Any] = None,
        highDisturbanceFilter: Optional[Any] = None,
        analyticalSpine: Optional[Any] = None,
        hmdRecenterGuard: Optional[Any] = None,
        proportions: Optional[Any] = None,
        mounting: Optional[Any] = None,
        onlineMounting: Optional[Any] = None,
        sessionShiftDetector: Optional[Any] = None,
        liveSwapMonitor: Optional[Any] = None,
        firstTimeSetup: Optional[Any] = None,
        backgroundReferenceEstimator: Optional[Any] = None,
    ) -> None:
        self.skeleton: HumanSkeleton = skeleton
        self._startBackgroundWorker: bool = bool(startBackgroundWorker)

        resolved_cfg_path = (
            _default_config_path(skeleton)
            if configPath is None
            else (configPath if isinstance(configPath, Path) else Path(configPath))
        )
        self.configManager: IkHeadingConfigManager = (
            configManager if configManager is not None else IkHeadingConfigManager(resolved_cfg_path)
        )

        # Instantiate or accept injected Track A/B/C modules
        self.trackerAccelPolarityMonitor: Any = (
            trackerAccelPolarityMonitor
            if trackerAccelPolarityMonitor is not None
            else _load_shark_class("TrackerAccelPolarityMonitor")()
        )
        self.trackerPositionEstimator: Any = (
            trackerPositionEstimator
            if trackerPositionEstimator is not None
            else _load_shark_class("OnlineTrackerPositionEstimator")()
        )
        self.autoHeading: Any = (
            autoHeading
            if autoHeading is not None
            else _load_shark_class("AutoHeadingRecovery")(self.trackerPositionEstimator)
        )
        self.highDisturbanceFilter: Any = (
            highDisturbanceFilter
            if highDisturbanceFilter is not None
            else _load_shark_class("HighDisturbanceTrackerFilter")()
        )
        self.analyticalSpine: Any = (
            analyticalSpine
            if analyticalSpine is not None
            else _load_shark_class("AnalyticalSmoothSpine")(
                skeleton,
                autoHeadingProvider=lambda: self.autoHeading,
                disturbanceFilterProvider=lambda: self.highDisturbanceFilter,
            )
        )
        self.hmdRecenterGuard: Any = (
            hmdRecenterGuard
            if hmdRecenterGuard is not None
            else _load_shark_class("HmdRecenterGuard")()
        )
        self.proportions: Any = (
            proportions
            if proportions is not None
            else _load_shark_class("PhysicsProportionsCalibrator")()
        )
        self.mounting: Any = (
            mounting
            if mounting is not None
            else _load_shark_class("ContinuousMountingCalibrator")()
        )
        self.onlineMounting: Any = (
            onlineMounting
            if onlineMounting is not None
            else _load_shark_class("OnlineMountingEstimator")()
        )
        self.sessionShiftDetector: Any = (
            sessionShiftDetector
            if sessionShiftDetector is not None
            else _load_shark_class("SessionShiftDetector")()
        )
        self.liveSwapMonitor: Any = (
            liveSwapMonitor
            if liveSwapMonitor is not None
            else _load_shark_class("LiveSwapMonitor")()
        )
        self.firstTimeSetup: Any = (
            firstTimeSetup
            if firstTimeSetup is not None
            else _load_shark_class("FirstTimeSetupCalibrator")()
        )
        self.backgroundReferenceEstimator: Any = (
            backgroundReferenceEstimator
            if backgroundReferenceEstimator is not None
            else _load_shark_class("BackgroundReferenceEstimator")(
                startBackgroundWorker=self._startBackgroundWorker
            )
        )

        # Volatile/state fields matching IkHeadingManager.kt L299-363
        self.spineIkMode: str = IkDefaults.SPINE_MODE_ANALYTICAL
        self.maxCalibDurationNsForTest: int = self.MAX_CALIB_DURATION_NS
        self.autoCalibDirOverrideForTest: Optional[Path] = None

        self._sharkMasterEnabled: bool = True
        self._mountingResetGen: int = 0
        self._strapResetGen: int = 0
        self._liveSwapDismissed: bool = False
        self._propRecMeta: _CalibRecMeta = _EMPTY_REC_META
        self._mountRecMeta: _CalibRecMeta = _EMPTY_REC_META
        self._setupRecMeta: _CalibRecMeta = _EMPTY_REC_META

        self._trackerIdLock = threading.RLock()
        self._trackerIdSaltCache: str = ""
        self._trackerIdMapCache: dict[str, str] = {}
        self._calibStartNs: int = 0
        self._activeCalibKind: Optional[str] = None
        self._hmdGuardResetClean: bool = True
        self._pausedByAutoBone: bool = False
        self._pausedByMounting: bool = False
        self._lastSnapshotNs: int = 0
        self._prevPreUpdateNs: int = 0
        self._emaTickDtNs: int = 0
        self._preUpdateTickSamples: int = 0
        self._lastSwapDispatchNs: int = 0
        self._swapSeenSchedGen: int = -1
        self._swapEvalLock = threading.Lock()
        self._swapEvalInFlight: bool = False
        self._deltasScratch: np.ndarray = np.zeros(IkDefaults.SPINE_OUT_DIM, dtype=np.float32)
        self._u6Scratch: np.ndarray = np.zeros(6, dtype=np.float64)
        self._bodyTrackersScratch: list[Tracker] = []

        self._shutdownCalled: bool = False
        self._execLock = threading.Lock()
        self._persistExecutor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="IkConfigPersist",
        )
        self._swapEvalExecutor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="IkSwapMonitor")
            if self._startBackgroundWorker
            else None
        )

        # Init block mirroring IkHeadingManager.kt L365-432
        cfg = self.configManager.load()
        with self._trackerIdLock:
            self._trackerIdSaltCache = cfg.trackerIdSalt
            self._trackerIdMapCache.clear()
            self._trackerIdMapCache.update(cfg.trackerIdMap)

        rec = getattr(self.skeleton, "highRateRecorder", None)
        if rec is not None and hasattr(rec, "trackerIdResolver"):
            rec.trackerIdResolver = lambda tr: self.resolveAnonymizedTrackerId(tr)

        self.trackerPositionEstimator.setNominalPriorsFromSkeleton(self.skeleton)
        self.backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(self.skeleton)
        self.trackerPositionEstimator.setPersistCallback(
            lambda offsetsMap: self._persistOffsetsMapAsync(
                offsetsMap,
                "[OnlineTrackerPositionEstimator] All active edges GREEN - persisted warm-start offsets to ik_heading_config.yml",
            )
        )
        if cfg.warmStartStraps and cfg.savedStrapOffsets:
            n_loaded = self.trackerPositionEstimator.loadWarmStartPerEdgeGuarded(
                cfg.savedStrapOffsets
            )
            if n_loaded > 0:
                _LOG.info(
                    "[OnlineTrackerPositionEstimator] Loaded %d warm-start strap edges from ik_heading_config.yml",
                    n_loaded,
                )
            else:
                _LOG.warning(
                    "[OnlineTrackerPositionEstimator] Discarding corrupted warm-start strap offsets from ik_heading_config.yml"
                )

                def _clear_straps(c: IkHeadingConfig) -> None:
                    c.savedStrapOffsets.clear()
                    c.savedStrapTimestampMs = 0

                self._updateConfig(_clear_straps)

        self.trackerPositionEstimator.captureCurrentMountRotFix(self.skeleton)

        def _on_mount_persist(offsetsArr: Sequence[float]) -> None:
            list_copy = [float(v) for v in offsetsArr]
            saved_at_ms = int(time.time() * 1000)
            gen = self._mountingResetGen

            def _job() -> None:
                if self._mountingResetGen != gen:
                    return

                def _mut(c: IkHeadingConfig) -> None:
                    if self._mountingResetGen != gen:
                        return
                    c.savedMountingOffsetsDeg = list_copy
                    c.savedMountingTimestampMs = saved_at_ms

                self._updateConfig(_mut)
                _LOG.info(
                    "[OnlineMountingEstimator] Persisted learned mounting offsets to ik_heading_config.yml"
                )

            self._submitPersist(_job)

        self.onlineMounting.setPersistCallback(_on_mount_persist)

        if cfg.savedMountingOffsetsDeg:
            ok_mount = self.onlineMounting.loadSavedOffsetsDeg(cfg.savedMountingOffsetsDeg)
            if ok_mount:
                _LOG.info(
                    "[OnlineMountingEstimator] Loaded saved mounting offsets from ik_heading_config.yml"
                )
            else:
                _LOG.warning(
                    "[OnlineMountingEstimator] Discarding corrupted saved mounting offsets from ik_heading_config.yml"
                )

                def _clear_mount(c: IkHeadingConfig) -> None:
                    c.savedMountingOffsetsDeg.clear()
                    c.savedMountingTimestampMs = 0

                self._updateConfig(_clear_mount)

        self.applyConfigToModules(cfg)
        if self._startBackgroundWorker:
            self.autoHeading.startWorker()
            if self.backgroundReferenceEstimator.enabled:
                self.backgroundReferenceEstimator.startWorker()

        self.latestSnapshot: IkStatusSnapshot = self._buildSnapshot()

    def __enter__(self) -> IkHeadingManager:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()

    # ------------------------------------------------------------------
    # Internal executor & config helpers
    # ------------------------------------------------------------------

    def _submitPersist(self, fn: Callable[[], None]) -> None:
        with self._execLock:
            ex = self._persistExecutor
            if ex is None or self._shutdownCalled:
                return
            try:
                ex.submit(fn)
            except RuntimeError:
                # Shutdown already in progress; ignore late persistence request cleanly.
                pass

    def _syncTrackerIdsInto(self, cfg: IkHeadingConfig) -> None:
        with self._trackerIdLock:
            cfg.trackerIdSalt = self._trackerIdSaltCache
            cfg.trackerIdMap = dict(self._trackerIdMapCache)

    def _updateConfig(self, mutator: Callable[[IkHeadingConfig], None]) -> IkHeadingConfig:
        def _wrapped(cfg: IkHeadingConfig) -> None:
            mutator(cfg)
            self._syncTrackerIdsInto(cfg)

        return self.configManager.update(_wrapped)

    def resolveAnonymizedTrackerId(self, tr: Tracker) -> str:
        rec = getattr(self.skeleton, "highRateRecorder", None)
        build_key_fn = (
            getattr(rec, "buildRawTrackerIdentityKey", None) if rec is not None else None
        )
        if callable(build_key_fn):
            raw_key = str(build_key_fn(tr))
        else:
            raw_key = _build_raw_tracker_identity_key(tr)
        with self._trackerIdLock:
            res = IkHeadingConfigManager.resolveOrAssignTrackerId(
                self._trackerIdSaltCache, self._trackerIdMapCache, raw_key
            )
            self._trackerIdSaltCache = res.salt
        if res.mutated:
            self._submitPersist(lambda: self._updateConfig(lambda _c: None))
        return res.id

    def _persistOffsetsMapAsync(
        self, offsetsMap: Mapping[str, Sequence[float]], logMsg: str
    ) -> None:
        snapshot_copy: dict[str, list[float]] = {
            str(k): [float(x) for x in v] for k, v in offsetsMap.items()
        }
        saved_at_ms = int(time.time() * 1000)
        gen = self._strapResetGen

        def _job() -> None:
            if self._strapResetGen != gen:
                return

            def _mut(c: IkHeadingConfig) -> None:
                if self._strapResetGen != gen:
                    return
                c.savedStrapOffsets = snapshot_copy
                c.savedStrapTimestampMs = saved_at_ms

            self._updateConfig(_mut)
            _LOG.info("%s", logMsg)

        self._submitPersist(_job)

    def _persistWarmStartOffsetsAsync(self) -> None:
        offsets_map = self.trackerPositionEstimator.exportOffsetsMap()
        if not IkHeadingConfigManager.isValidSavedStrapOffsets(offsets_map):
            return
        self._persistOffsetsMapAsync(
            offsets_map,
            "[OnlineTrackerPositionEstimator] Persisted warm-start strap offsets to ik_heading_config.yml",
        )

    def _getServer(self) -> Optional[Any]:
        hpm = getattr(self.skeleton, "humanPoseManager", None)
        return getattr(hpm, "server", None) if hpm is not None else None

    def _forEachLiveTracker(self, action: Callable[[Tracker], None]) -> None:
        srv = self._getServer()
        if srv is not None:
            all_tr = getattr(srv, "allTrackers", None)
            if all_tr is not None:
                for t in all_tr:
                    if t is not None:
                        action(t)
        for t in self._fillBodyTrackersScratch():
            action(t)

    # ------------------------------------------------------------------
    # Config fan-out (IkHeadingManager.kt L503-540)
    # ------------------------------------------------------------------

    def applyConfigToModules(self, cfg: IkHeadingConfig) -> None:
        IkThreadSchedulerHook.setLowImpactEnabled(cfg.lowImpactScheduling)
        master = bool(cfg.sharkEnabled)
        self._sharkMasterEnabled = master
        ah_en = master and bool(cfg.autoHeadingEnabled)
        st_en = master and bool(cfg.strapAdaptationEnabled)
        om_en = master and bool(cfg.onlineMountingEnabled)

        if self.autoHeading.enabled != ah_en:
            self.autoHeading.setEnabledState(ah_en)
        self.autoHeading.setSeatedDriftEnabledState(master and bool(cfg.seatedDriftEnabled))
        sld = getattr(self.autoHeading, "seatedLyingDrift", None)
        if sld is not None:
            sld.torsoSafetyFenceEnabled = master and bool(cfg.seatedTorsoFenceEnabled)

        if self.trackerPositionEstimator.enabled != st_en:
            self.trackerPositionEstimator.enabled = st_en
            self.trackerPositionEstimator.refreshSnapshot()

        self.spineIkMode = IkHeadingConfig.sanitizeSpineMode(cfg.spineIkMode)
        self.analyticalSpine.enabled = master and bool(cfg.rigidSpineIkEnabled)
        self.highDisturbanceFilter.enabled = master and bool(cfg.poseDisagreementGuardEnabled)
        self.onlineMounting.enabled = om_en
        self.trackerAccelPolarityMonitor.enabled = master

        bg_effective_enabled = (
            master
            and bool(cfg.backgroundReferenceEstimatorEnabled)
            and (ah_en or st_en or om_en)
        )
        self.backgroundReferenceEstimator.setEnabledState(bg_effective_enabled)
        if not bg_effective_enabled:
            self.autoHeading.clearBackgroundDelta()
            self.trackerPositionEstimator.clearBackgroundState()
            self.onlineMounting.clearBackgroundState()

        if not master:
            self.highDisturbanceFilter.clearDampedState()
            self.analyticalSpine.reset()
            self.hmdRecenterGuard.reset()
            self.trackerAccelPolarityMonitor.reset()
            hide = False
            srv = self._getServer()
            if srv is not None:
                cm = getattr(srv, "configManager", None)
                vr_cfg = getattr(cm, "vrConfig", None) if cm is not None else None
                sa_cfg = getattr(vr_cfg, "stayAlignedConfig", None) if vr_cfg is not None else None
                if sa_cfg is not None:
                    hide = bool(getattr(sa_cfg, "hideYawCorrection", False))

            def _restore_tracker(t: Tracker) -> None:
                reset_pol = getattr(t, "resetAccelPolarity", None)
                if callable(reset_pol):
                    reset_pol()
                sa = getattr(t, "stayAligned", None)
                if sa is not None:
                    sa.hideCorrection = hide

            self._forEachLiveTracker(_restore_tracker)

    # ------------------------------------------------------------------
    # StayAligned ownership & downstream yaw queries (L542-629)
    # ------------------------------------------------------------------

    def shouldPauseStockStayAligned(self) -> bool:
        return self._sharkMasterEnabled and bool(self.autoHeading.isOperational(self.skeleton))

    def isTrackerControlledByShark(self, tracker: Optional[Tracker]) -> bool:
        if tracker is None or not tracker.status.sendData or not self.shouldPauseStockStayAligned():
            return False
        return self.isTrackerControlledBySharkOperational(tracker)

    def isTrackerControlledBySharkOperational(self, tracker: Tracker) -> bool:
        if not tracker.status.sendData:
            return False
        if IkDefaults.isExternal6DofOptical(tracker):
            return False
        sk = self.skeleton
        if (
            tracker is sk.hipTracker
            or tracker is sk.waistTracker
            or tracker is sk.chestTracker
            or tracker is sk.leftUpperLegTracker
            or tracker is sk.rightUpperLegTracker
            or tracker is sk.leftLowerLegTracker
            or tracker is sk.rightLowerLegTracker
        ):
            return True
        chest_live = sk.chestTracker is not None and bool(sk.chestTracker.status.sendData)
        if not chest_live and tracker is sk.upperChestTracker:
            return True
        if (
            tracker is sk.leftUpperArmTracker
            and bool(self.autoHeading.hasLeftArm)
            and not bool(tracker.needReset)
        ):
            return True
        if (
            tracker is sk.rightUpperArmTracker
            and bool(self.autoHeading.hasRightArm)
            and not bool(tracker.needReset)
        ):
            return True
        return False

    def getDownstreamYawRadForTracker(self, tracker: Optional[Tracker]) -> float:
        if (
            not self._sharkMasterEnabled
            or tracker is None
            or not tracker.status.sendData
            or not bool(self.autoHeading.isApplyingLive())
        ):
            return 0.0
        if IkDefaults.isExternal6DofOptical(tracker):
            return 0.0
        sk = self.skeleton
        slot = -1
        if tracker is sk.hipTracker:
            slot = IkDefaults.IMU_HIP
        elif tracker is sk.waistTracker:
            if sk.hipTracker is not None and sk.hipTracker.status.sendData:
                slot = IkDefaults.IMU_WAIST
            else:
                slot = IkDefaults.IMU_HIP
        elif tracker is sk.chestTracker:
            slot = IkDefaults.IMU_CHEST
        elif tracker is sk.upperChestTracker and (
            sk.chestTracker is None or not sk.chestTracker.status.sendData
        ):
            slot = IkDefaults.IMU_CHEST
        elif tracker is sk.leftUpperLegTracker:
            slot = IkDefaults.IMU_L_THIGH
        elif tracker is sk.rightUpperLegTracker:
            slot = IkDefaults.IMU_R_THIGH
        elif tracker is sk.leftLowerLegTracker:
            slot = IkDefaults.IMU_L_SHIN
        elif tracker is sk.rightLowerLegTracker:
            slot = IkDefaults.IMU_R_SHIN
        elif tracker is sk.leftUpperArmTracker and bool(self.autoHeading.hasLeftArm):
            slot = IkDefaults.IMU_L_UA
        elif tracker is sk.rightUpperArmTracker and bool(self.autoHeading.hasRightArm):
            slot = IkDefaults.IMU_R_UA
        return float(self.autoHeading.getAppliedYawRad(slot)) if slot >= 0 else 0.0

    # ------------------------------------------------------------------
    # Hot loop: preUpdatePose / applyAutoHeadingDownstream / applySpineIk / postUpdatePose
    # ------------------------------------------------------------------

    def preUpdatePose(self, nowNs: Optional[int] = None) -> None:
        if nowNs is None:
            nowNs = time.perf_counter_ns()
        else:
            nowNs = int(nowNs)

        tick_dt_s = 0.0
        if self._prevPreUpdateNs != 0:
            dt_ns = nowNs - self._prevPreUpdateNs
            if dt_ns > 0:
                dt_s = dt_ns * 1e-9
                tick_dt_s = 0.25 if dt_s > 0.25 else (0.0 if dt_s < 0.0 else dt_s)
            if 200_000 <= dt_ns <= 250_000_000:
                if self._preUpdateTickSamples == 0:
                    self._emaTickDtNs = dt_ns
                else:
                    self._emaTickDtNs = (self._emaTickDtNs * 15 + dt_ns) >> 4
                if self._preUpdateTickSamples < 2:
                    self._preUpdateTickSamples += 1
        self._prevPreUpdateNs = nowNs

        if self.skeleton.getPauseTracking():
            self.hmdRecenterGuard.reset()
            self.highDisturbanceFilter.reset()
            self.trackerAccelPolarityMonitor.onPauseTracking()
            self.autoHeading.setPausedForTrackingState(True)
            self.backgroundReferenceEstimator.setPausedForTrackingState(True)
            self.mounting.onTrackingPausedOrHmdOutage()
            return

        if self.autoHeading.pausedForTracking:
            self.onUnpauseTracking()

        setup_capturing = bool(self.firstTimeSetup.isCapturing)
        shark_master = self._sharkMasterEnabled
        any_pre_pose_enabled = shark_master and (
            bool(self.autoHeading.enabled)
            or bool(self.trackerPositionEstimator.enabled)
            or bool(self.highDisturbanceFilter.enabled)
            or bool(self.onlineMounting.enabled)
        )

        hmd_guard_cls = type(self.hmdRecenterGuard)
        ev_enum = getattr(hmd_guard_cls, "Event", None)
        ev_recenter_shift = getattr(ev_enum, "RECENTER_SHIFT", None) if ev_enum is not None else None
        ev_none = getattr(ev_enum, "NONE", None) if ev_enum is not None else None
        return_debounce_s = float(getattr(hmd_guard_cls, "RETURN_DEBOUNCE_S", 2.0))

        prop_cls = type(self.proportions)
        prop_cap_enum = getattr(prop_cls, "CaptureState", None)
        prop_cap_capturing = (
            getattr(prop_cap_enum, "CAPTURING", None) if prop_cap_enum is not None else None
        )

        if any_pre_pose_enabled:
            self._hmdGuardResetClean = False
            was_stabilizing = bool(self.hmdRecenterGuard.isStabilizing)
            body_trackers = self._fillBodyTrackersScratch()
            recenter_ev = self.hmdRecenterGuard.update(
                self.skeleton.headTracker, body_trackers, nowNs
            )
            if recenter_ev == ev_recenter_shift:
                self.trackerAccelPolarityMonitor.onFullReset()
                self.trackerPositionEstimator.onYawReset(warmupS=return_debounce_s)
                self.autoHeading.onPlayspaceYawShift()
                self.backgroundReferenceEstimator.onRecenterShift()
                self.sessionShiftDetector.onPlayspaceYawShift()
                self.highDisturbanceFilter.onYawOrRecenterReset()
                self.onlineMounting.onYawOrRecenterPause()
            elif recenter_ev != ev_none and not was_stabilizing:
                self.trackerAccelPolarityMonitor.onPauseTracking()
                self.trackerPositionEstimator.onYawReset(warmupS=return_debounce_s)
                self.highDisturbanceFilter.onYawOrRecenterReset()
                self.onlineMounting.onYawOrRecenterPause()
            elif bool(self.hmdRecenterGuard.isStabilizing) and not was_stabilizing:
                self.trackerAccelPolarityMonitor.onPauseTracking()
                self.highDisturbanceFilter.onYawOrRecenterReset()
                self.onlineMounting.onYawOrRecenterPause()
        else:
            if not self._hmdGuardResetClean:
                self.hmdRecenterGuard.reset()
                self.autoHeading.onHmdStabilizing(False)
                self.backgroundReferenceEstimator.setHmdStabilizingState(False)
                self._hmdGuardResetClean = True
            if (
                not bool(self.mounting.isActive)
                and self.proportions.captureState != prop_cap_capturing
                and not setup_capturing
                and self._activeCalibKind is None
            ):
                return

        # 300s MAX_CALIB_DURATION_NS auto-stop runs strictly BEFORE !hmdStabilizing
        calib_kind = self._activeCalibKind
        if calib_kind is not None:
            if self._calibStartNs == 0:
                self._calibStartNs = nowNs
            if nowNs - self._calibStartNs >= self.maxCalibDurationNsForTest:
                self._triggerAutoStopCalibration(calib_kind)
                setup_capturing = bool(self.firstTimeSetup.isCapturing)

        hmd_stabilizing = bool(self.hmdRecenterGuard.isStabilizing)
        self.autoHeading.onHmdStabilizing(hmd_stabilizing)
        self.backgroundReferenceEstimator.setHmdStabilizingState(hmd_stabilizing)

        if bool(self.mounting.isActive):
            head = self.skeleton.headTracker
            hmd_live_ok = (
                head is not None
                and bool(head.status.sendData)
                and bool(head.hasPosition)
                and bool(head.hasRotation)
                and (
                    head.lastDataTickNs <= 0
                    or (nowNs - head.lastDataTickNs) * 1e-6 <= 100.0
                )
            )
            if not hmd_stabilizing and hmd_live_ok:
                self.mounting.tickFromSkeleton(self.skeleton, nowNs)
            else:
                self.mounting.onTrackingPausedOrHmdOutage()
        elif shark_master:
            if (
                any_pre_pose_enabled
                and not hmd_stabilizing
                and not self._pausedByAutoBone
                and not self._pausedByMounting
                and not setup_capturing
            ):
                polarity_changed_mask = int(
                    self.trackerAccelPolarityMonitor.updateFromSkeleton(self.skeleton, nowNs)
                )
                if polarity_changed_mask != 0:
                    self._onAccelPolarityStateChanged(polarity_changed_mask)

            if self.autoHeading.enabled:
                self.autoHeading.ingestPreHeadingFromSkeleton(self.skeleton, nowNs)

            if not hmd_stabilizing:
                need_svf = bool(self.autoHeading.enabled) or bool(
                    self.trackerPositionEstimator.enabled
                )
                if need_svf:
                    self.trackerPositionEstimator.updateFromSkeleton(self.skeleton, nowNs)

                if (
                    self.onlineMounting.enabled
                    and not self._pausedByAutoBone
                    and not self._pausedByMounting
                    and not setup_capturing
                ):
                    self.onlineMounting.ingestFromSkeleton(
                        skeleton=self.skeleton,
                        nowNs=nowNs,
                        autoHeading=self.autoHeading,
                        disturbanceFilter=self.highDisturbanceFilter,
                        trackerPositionEstimator=self.trackerPositionEstimator,
                    )

                if (
                    self.backgroundReferenceEstimator.enabled
                    and not self._pausedByAutoBone
                    and not self._pausedByMounting
                    and not setup_capturing
                ):
                    self.backgroundReferenceEstimator.ingestFromSkeleton(
                        skeleton=self.skeleton,
                        nowNs=nowNs,
                        hasCleanResetFlag=bool(self.trackerPositionEstimator.hasCleanReset),
                        hmdStabilizingFlag=hmd_stabilizing,
                    )
                    bg_res = self.backgroundReferenceEstimator.getLatestResult()
                    if getattr(bg_res, "valid", False):
                        if self.trackerPositionEstimator.enabled:
                            self.trackerPositionEstimator.applyBackgroundStrapEstimate(bg_res)
                        if self.autoHeading.enabled and tick_dt_s > 0.0:
                            self.autoHeading.stepBackgroundHeadingFusion(
                                bgRes=bg_res,
                                nowSec=self.backgroundReferenceEstimator.getSimTimeSec(nowNs),
                                dtS=tick_dt_s,
                            )
                        if self.onlineMounting.enabled and tick_dt_s > 0.0:
                            self.onlineMounting.applyBackgroundMountEstimate(
                                bg_res, tick_dt_s, True
                            )

            if (
                any_pre_pose_enabled
                and not self._pausedByAutoBone
                and not self._pausedByMounting
                and not setup_capturing
            ):
                fts_cls = type(self.firstTimeSetup)
                fts_state_enum = getattr(fts_cls, "SetupState", None)
                fts_capturing = (
                    getattr(fts_state_enum, "CAPTURING", None)
                    if fts_state_enum is not None
                    else None
                )
                fts_solved = (
                    getattr(fts_state_enum, "SOLVED", None)
                    if fts_state_enum is not None
                    else None
                )
                setup_state = self.firstTimeSetup.captureState
                if setup_state != fts_capturing and setup_state != fts_solved:
                    self.sessionShiftDetector.ingestFromSkeleton(
                        self.skeleton, nowNs, self.hmdRecenterGuard
                    )

                if not hmd_stabilizing:
                    self.liveSwapMonitor.ingestFromSkeleton(self.skeleton, nowNs)
                    lsm_cls = type(self.liveSwapMonitor)
                    min_motion = int(getattr(lsm_cls, "DEFAULT_MIN_MOTION_FRAMES", 400))
                    if (
                        self._startBackgroundWorker
                        and not self._liveSwapDismissed
                        and self.liveSwapMonitor.motionSampleCount >= min_motion
                        and (
                            self._lastSwapDispatchNs == 0
                            or (nowNs - self._lastSwapDispatchNs) >= 5_000_000_000
                        )
                    ):
                        acquired = False
                        with self._swapEvalLock:
                            if not self._swapEvalInFlight:
                                self._swapEvalInFlight = True
                                acquired = True
                        if acquired:
                            self._lastSwapDispatchNs = nowNs
                            eval_s = nowNs * 1e-9
                            floor_y = self._getFloorLevel()
                            self._dispatchSwapEval(eval_s, floor_y)

        if self.proportions.captureState == prop_cap_capturing and not hmd_stabilizing:
            self.proportions.captureTickFromSkeleton(self.skeleton, nowNs)
        if setup_capturing and not hmd_stabilizing:
            self.firstTimeSetup.captureTickFromSkeleton(self.skeleton, nowNs)

    def _dispatchSwapEval(self, evalS: float, floorY: float) -> None:
        def _clear_flag() -> None:
            with self._swapEvalLock:
                self._swapEvalInFlight = False

        def _task() -> None:
            cur_gen = IkThreadSchedulerHook.configGeneration.get()
            if cur_gen != self._swapSeenSchedGen:
                self._swapSeenSchedGen = cur_gen
                IkThreadSchedulerHook.applyToCurrentThread(
                    IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER
                )
            try:
                self.liveSwapMonitor.evaluateIfDue(evalS, yFloorM=floorY, paceEnabled=True)
            except Exception as exc:
                _LOG.warning("[LiveSwapMonitor] Evaluation warning: %s", exc)
            finally:
                _clear_flag()

        with self._execLock:
            ex = self._swapEvalExecutor
            if ex is None or self._shutdownCalled:
                _clear_flag()
                return
            try:
                ex.submit(_task)
            except RuntimeError:
                _clear_flag()

    def _onAccelPolarityStateChanged(self, changedMask: int) -> None:
        for j in range(IkDefaults.NUM_IMUS):
            if (changedMask & (1 << j)) == 0:
                continue
            self.trackerPositionEstimator.resetEdgesTouchingSlot(j)
            self.highDisturbanceFilter.clearSlotState(j)
        self.trackerPositionEstimator.bumpMountEpochForPolarityFix()
        self.autoHeading.onMountingReset(yawResetIncluded=False)
        self.backgroundReferenceEstimator.onMountingReset(yawResetIncluded=False)
        self.liveSwapMonitor.reset()
        self.onlineMounting.onYawOrRecenterPause()

    def _addLivePhysicalBodyTracker(self, t: Optional[Tracker]) -> None:
        if t is not None and t.status.sendData and not IkDefaults.isExternal6DofOptical(t):
            self._bodyTrackersScratch.append(t)

    def _fillBodyTrackersScratch(self) -> list[Tracker]:
        self._bodyTrackersScratch.clear()
        sk = self.skeleton
        self._addLivePhysicalBodyTracker(sk.hipTracker)
        self._addLivePhysicalBodyTracker(sk.waistTracker)
        self._addLivePhysicalBodyTracker(sk.chestTracker)
        self._addLivePhysicalBodyTracker(sk.upperChestTracker)
        self._addLivePhysicalBodyTracker(sk.leftUpperLegTracker)
        self._addLivePhysicalBodyTracker(sk.rightUpperLegTracker)
        self._addLivePhysicalBodyTracker(sk.leftLowerLegTracker)
        self._addLivePhysicalBodyTracker(sk.rightLowerLegTracker)
        self._addLivePhysicalBodyTracker(sk.leftFootTracker)
        self._addLivePhysicalBodyTracker(sk.rightFootTracker)
        self._addLivePhysicalBodyTracker(sk.leftUpperArmTracker)
        self._addLivePhysicalBodyTracker(sk.rightUpperArmTracker)
        self._addLivePhysicalBodyTracker(sk.leftLowerArmTracker)
        self._addLivePhysicalBodyTracker(sk.rightLowerArmTracker)
        return self._bodyTrackersScratch

    def applyAutoHeadingDownstream(self, nowNs: Optional[int] = None) -> None:
        if nowNs is None:
            nowNs = time.perf_counter_ns()
        else:
            nowNs = int(nowNs)
        if not self._sharkMasterEnabled or (
            not self.autoHeading.enabled
            and not self.highDisturbanceFilter.enabled
            and not self.onlineMounting.enabled
        ):
            return
        stabilizing = bool(self.hmdRecenterGuard.isStabilizing)
        if stabilizing and (
            self.highDisturbanceFilter.latestDampedCount > 0
            or self.highDisturbanceFilter.isActive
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

    def onPauseTracking(self) -> None:
        self.trackerAccelPolarityMonitor.onPauseTracking()
        self.autoHeading.setPausedForTrackingState(True)
        self.backgroundReferenceEstimator.onPauseTracking()
        self.mounting.onTrackingPausedOrHmdOutage()

    def onUnpauseTracking(self) -> None:
        self.hmdRecenterGuard.reset()
        self.highDisturbanceFilter.reset()
        self.trackerAccelPolarityMonitor.onPauseTracking()
        self.trackerPositionEstimator.onYawReset()
        self.autoHeading.onUnpauseTracking()
        self.backgroundReferenceEstimator.onUnpauseTracking()
        self.sessionShiftDetector.onUnpauseTracking()
        self.onlineMounting.onYawOrRecenterPause()
        self.mounting.onTrackingPausedOrHmdOutage()

    def applySpineIk(self, nowNs: Optional[int] = None) -> None:
        if nowNs is None:
            nowNs = time.perf_counter_ns()
        else:
            nowNs = int(nowNs)
        if not self._sharkMasterEnabled or self.skeleton.getPauseTracking():
            return
        self.analyticalSpine.update(nowNs)

    def isSpineIkActive(self) -> bool:
        return self._sharkMasterEnabled and bool(self.analyticalSpine.isActive)

    def didSpineIkModifyBones(self) -> bool:
        return self._sharkMasterEnabled and bool(self.analyticalSpine.didModifyBonesLastTick)

    def writeActiveSpineDeltasTo(self, buf: Any) -> None:
        self.analyticalSpine.writeSolvedDeltasTo(buf)

    def postUpdatePose(self, nowNs: Optional[int] = None) -> None:
        if nowNs is None:
            nowNs = time.perf_counter_ns()
        else:
            nowNs = int(nowNs)
        if self._lastSnapshotNs == 0 or (nowNs - self._lastSnapshotNs) >= self._SNAPSHOT_INTERVAL_NS:
            self._lastSnapshotNs = nowNs
            self.latestSnapshot = self._buildSnapshot()

    def _getFloorLevel(self) -> float:
        lt = getattr(self.skeleton, "legTweaks", None)
        if lt is None:
            return 0.0
        return float(getattr(lt, "floorLevel", 0.0))

    def forceRefreshSnapshot(self) -> IkStatusSnapshot:
        if not self._startBackgroundWorker and not self._liveSwapDismissed:
            eval_ns = (
                self._prevPreUpdateNs if self._prevPreUpdateNs != 0 else time.perf_counter_ns()
            )
            self.liveSwapMonitor.evaluateIfDue(
                nowS=eval_ns * 1e-9,
                yFloorM=self._getFloorLevel(),
            )
        snap = self._buildSnapshot()
        self.latestSnapshot = snap
        return snap

    def evaluateLiveAlertsNow(self, nowNs: Optional[int] = None) -> IkStatusSnapshot:
        if nowNs is None:
            nowNs = self._prevPreUpdateNs if self._prevPreUpdateNs != 0 else time.perf_counter_ns()
        else:
            nowNs = int(nowNs)
        if not self._liveSwapDismissed:
            self.liveSwapMonitor.evaluateIfDue(
                nowS=nowNs * 1e-9,
                minEvalIntervalS=0.0,
                yFloorM=self._getFloorLevel(),
            )
        snap = self._buildSnapshot()
        self.latestSnapshot = snap
        return snap

    # ------------------------------------------------------------------
    # Reset tiers (IkHeadingManager.kt L969-1057)
    # ------------------------------------------------------------------

    def onFullReset(self) -> None:
        self.trackerAccelPolarityMonitor.onFullReset()
        self.trackerPositionEstimator.onMountingOrFullReset(self.skeleton)
        self.autoHeading.onFullReset()
        self.backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(self.skeleton)
        self.backgroundReferenceEstimator.onFullReset()
        self.sessionShiftDetector.onFullReset()
        self.liveSwapMonitor.reset()
        self._liveSwapDismissed = False
        self._lastSwapDispatchNs = 0
        self.highDisturbanceFilter.reset()
        self.analyticalSpine.reset()
        self.mounting.clearLastResult()
        self._mountRecMeta = _EMPTY_REC_META
        self._mountingResetGen += 1
        self.onlineMounting.reset()
        self._clearSavedMountingOffsets()
        self.latestSnapshot = self._buildSnapshot()

    def onMountingReset(
        self,
        yawResetIncluded: bool = True,
        *,
        clearMountingResult: bool = True,
    ) -> None:
        self.trackerAccelPolarityMonitor.onFullReset()
        self.trackerPositionEstimator.onMountingOrFullReset(self.skeleton)
        self.autoHeading.onMountingReset(yawResetIncluded=yawResetIncluded)
        self.backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(self.skeleton)
        self.backgroundReferenceEstimator.onMountingReset(yawResetIncluded=yawResetIncluded)
        self.sessionShiftDetector.onMountingReset()
        self.liveSwapMonitor.reset()
        self._liveSwapDismissed = False
        self._lastSwapDispatchNs = 0
        self.highDisturbanceFilter.reset()
        self.analyticalSpine.reset()
        if clearMountingResult:
            if self.mounting.isActive:
                if self._activeCalibKind == "mounting":
                    self._stopAndFlushAutoCalib()
                self.mounting.cancel()
                self._pausedByMounting = False
                self._syncCalibrationPause()
            self.mounting.clearLastResult()
            self._mountRecMeta = _EMPTY_REC_META
        self._mountingResetGen += 1
        self.onlineMounting.reset()
        self._clearSavedMountingOffsets()
        self.latestSnapshot = self._buildSnapshot()

    def _clearSavedMountingOffsets(self) -> None:
        cur = self.configManager.config
        if cur.savedMountingOffsetsDeg or cur.savedMountingTimestampMs != 0:
            def _mut(cfg: IkHeadingConfig) -> None:
                cfg.savedMountingOffsetsDeg.clear()
                cfg.savedMountingTimestampMs = 0

            self._updateConfig(_mut)

    def onYawReset(self) -> None:
        self.trackerAccelPolarityMonitor.onFullReset()
        self.trackerPositionEstimator.onYawReset()
        self.autoHeading.onYawReset()
        self.backgroundReferenceEstimator.onYawReset()
        self.sessionShiftDetector.onYawReset()
        self.highDisturbanceFilter.onYawOrRecenterReset()
        self.onlineMounting.onYawOrRecenterPause()
        self.latestSnapshot = self._buildSnapshot()

    def setPausedForAutoBone(self, paused: bool) -> None:
        self._pausedByAutoBone = bool(paused)
        self._syncCalibrationPause()

    def _syncCalibrationPause(self) -> None:
        paused = self._pausedByAutoBone or self._pausedByMounting
        if paused:
            self.trackerAccelPolarityMonitor.onPauseTracking()
        self.analyticalSpine.pausedForAutoBone = paused
        self.autoHeading.setPausedForCalibrationState(paused)
        self.backgroundReferenceEstimator.setPausedForCalibrationState(paused)
        self.highDisturbanceFilter.pausedForCalibration = paused

    # ------------------------------------------------------------------
    # Config patch & cold/full learned resets (L1059-1156)
    # ------------------------------------------------------------------

    def updateConfigPatch(
        self,
        autoHeadingEnabled: Optional[bool] = None,
        strapAdaptationEnabled: Optional[bool] = None,
        rigidSpineIkEnabled: Optional[bool] = None,
        warmStartStraps: Optional[bool] = None,
        proportionsPromptDismissed: Optional[bool] = None,
        lowImpactScheduling: Optional[bool] = None,
        spineIkMode: Optional[str] = None,
        poseDisagreementGuardEnabled: Optional[bool] = None,
        onlineMountingEnabled: Optional[bool] = None,
        seatedDriftEnabled: Optional[bool] = None,
        backgroundReferenceEstimatorEnabled: Optional[bool] = None,
        sharkEnabled: Optional[bool] = None,
    ) -> IkStatusSnapshot:
        def _mut(cfg: IkHeadingConfig) -> None:
            if autoHeadingEnabled is not None:
                cfg.autoHeadingEnabled = bool(autoHeadingEnabled)
            if strapAdaptationEnabled is not None:
                cfg.strapAdaptationEnabled = bool(strapAdaptationEnabled)
            if rigidSpineIkEnabled is not None:
                cfg.rigidSpineIkEnabled = bool(rigidSpineIkEnabled)
            if warmStartStraps is not None:
                cfg.warmStartStraps = bool(warmStartStraps)
            if proportionsPromptDismissed is not None:
                cfg.proportionsPromptDismissed = bool(proportionsPromptDismissed)
            if lowImpactScheduling is not None:
                cfg.lowImpactScheduling = bool(lowImpactScheduling)
            if spineIkMode is not None:
                cfg.spineIkMode = IkHeadingConfig.sanitizeSpineMode(spineIkMode)
            if poseDisagreementGuardEnabled is not None:
                cfg.poseDisagreementGuardEnabled = bool(poseDisagreementGuardEnabled)
            if onlineMountingEnabled is not None:
                cfg.onlineMountingEnabled = bool(onlineMountingEnabled)
            if seatedDriftEnabled is not None:
                cfg.seatedDriftEnabled = bool(seatedDriftEnabled)
            if backgroundReferenceEstimatorEnabled is not None:
                cfg.backgroundReferenceEstimatorEnabled = bool(backgroundReferenceEstimatorEnabled)
            if sharkEnabled is not None:
                cfg.sharkEnabled = bool(sharkEnabled)

        updated = self._updateConfig(_mut)
        self.applyConfigToModules(updated)
        return self.forceRefreshSnapshot()

    def resetStrapsCold(self) -> IkStatusSnapshot:
        self._strapResetGen += 1
        self.trackerPositionEstimator.resetCold(self.skeleton)
        self.backgroundReferenceEstimator.onStrapColdReset()

        def _mut(cfg: IkHeadingConfig) -> None:
            cfg.savedStrapOffsets.clear()
            cfg.savedStrapTimestampMs = 0

        self._updateConfig(_mut)
        return self.forceRefreshSnapshot()

    def _cancelOtherCalibrations(self, exceptKind: Optional[str] = None) -> None:
        if exceptKind != "mounting" and bool(self.mounting.isActive):
            self.mounting.cancel()
            self._pausedByMounting = False
        prop_cls = type(self.proportions)
        prop_cap_enum = getattr(prop_cls, "CaptureState", None)
        prop_cap_capturing = (
            getattr(prop_cap_enum, "CAPTURING", None) if prop_cap_enum is not None else None
        )
        if exceptKind != "proportions" and self.proportions.captureState == prop_cap_capturing:
            self.proportions.cancelCapture()
            self._pausedByAutoBone = False
        if exceptKind != "setup" and not bool(self.firstTimeSetup.isIdle):
            self.firstTimeSetup.cancel()
            self._pausedByAutoBone = False

    def resetAllLearnedState(self) -> IkStatusSnapshot:
        self._stopAndFlushAutoCalib()
        self._cancelOtherCalibrations()
        self.proportions.cancelCapture()
        self.firstTimeSetup.cancel()
        self._pausedByAutoBone = False
        self._pausedByMounting = False
        self._syncCalibrationPause()
        self._propRecMeta = _EMPTY_REC_META
        self._mountRecMeta = _EMPTY_REC_META
        self._setupRecMeta = _EMPTY_REC_META
        self._strapResetGen += 1
        self._mountingResetGen += 1

        def _mut(cfg: IkHeadingConfig) -> None:
            cfg.savedStrapTimestampMs = 0
            cfg.savedStrapOffsets.clear()
            cfg.savedMountingTimestampMs = 0
            cfg.savedMountingOffsetsDeg.clear()

        self._updateConfig(_mut)
        self._liveSwapDismissed = False
        self._lastSwapDispatchNs = 0
        self.trackerPositionEstimator.resetCold(self.skeleton)
        self.trackerPositionEstimator.captureCurrentMountRotFix(self.skeleton)
        self.autoHeading.onFullReset()
        self.backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(self.skeleton)
        self.backgroundReferenceEstimator.onFullReset()
        self.onlineMounting.reset()
        self.highDisturbanceFilter.reset()
        self.analyticalSpine.resetAllIncludingStandingHeight()
        self.sessionShiftDetector.resetSession()
        self.liveSwapMonitor.reset()
        self.hmdRecenterGuard.reset()
        self.trackerAccelPolarityMonitor.reset()

        def _reset_pol(t: Tracker) -> None:
            fn = getattr(t, "resetAccelPolarity", None)
            if callable(fn):
                fn()

        self._forEachLiveTracker(_reset_pol)
        self.mounting.clearLastResult()
        return self.forceRefreshSnapshot()

    # ------------------------------------------------------------------
    # Support summary (IkHeadingManager.kt L1158-1210)
    # ------------------------------------------------------------------

    def buildSupportSummary(self) -> str:
        cfg = self.configManager.config
        srv = self._getServer()
        cm = getattr(srv, "configManager", None) if srv is not None else None
        vr_cfg = getattr(cm, "vrConfig", None) if cm is not None else None

        filters_cfg = getattr(vr_cfg, "filters", None) if vr_cfg is not None else None
        raw_ft = getattr(filters_cfg, "type", None) or "unknown"
        filter_type = (
            raw_ft if raw_ft in ("none", "smoothing", "prediction", "unknown") else "other"
        )
        filter_amount = f"{float(getattr(filters_cfg, 'amount', 0.0)):.2f}"
        resets_cfg = getattr(vr_cfg, "resetsConfig", None) if vr_cfg is not None else None
        yaw_smooth = f"{float(getattr(resets_cfg, 'yawResetSmoothTime', 0.0)):.2f}"
        filter_warn = self._computeFilteringWarning()

        mounting_cls = _try_load_shark_class("ContinuousMountingCalibrator")
        if mounting_cls is not None:
            imus = mounting_cls.getSkeletonTrackers(self.skeleton)
        else:
            sk = self.skeleton
            imus = [
                sk.hipTracker,
                sk.waistTracker,
                sk.chestTracker or sk.upperChestTracker,
                sk.leftUpperLegTracker,
                sk.rightUpperLegTracker,
                sk.leftLowerLegTracker,
                sk.rightLowerLegTracker,
                sk.leftUpperArmTracker,
                sk.rightUpperArmTracker,
            ]
        active_imus = sum(1 for t in imus if t is not None and bool(t.status.sendData))

        rec = getattr(self.skeleton, "highRateRecorder", None)
        fb = getattr(rec, "fallbackTrackersOverride", None) if rec is not None else None
        if fb is None and srv is not None:
            fb = getattr(srv, "allTrackers", None)

        head = (
            self.skeleton.headTracker
            if self.skeleton.headTracker is not None and self.skeleton.headTracker.status.sendData
            else None
        )
        resolve_ctrl = getattr(rec, "resolveControllerTracker", None) if rec is not None else None
        if callable(resolve_ctrl):
            l_hand = resolve_ctrl(self.skeleton, True, self.skeleton.rightHandTracker, fb)
            r_hand = resolve_ctrl(self.skeleton, False, l_hand, fb)
        else:
            l_hand = _resolve_controller_tracker(
                self.skeleton, True, self.skeleton.rightHandTracker, fb
            )
            r_hand = _resolve_controller_tracker(self.skeleton, False, l_hand, fb)

        def _model_of(tr: Optional[Tracker]) -> str:
            if tr is None:
                return "none"
            dev = getattr(tr, "device", None)
            cls_fn = getattr(rec, "classifyDeviceModel", None) if rec is not None else None
            if callable(cls_fn):
                return str(
                    cls_fn(
                        getattr(tr, "displayName", None),
                        getattr(tr, "name", None),
                        getattr(dev, "name", None) if dev is not None else None,
                        getattr(dev, "manufacturer", None) if dev is not None else None,
                    )
                )
            return _classify_device_model(
                getattr(tr, "displayName", None),
                getattr(tr, "name", None),
                getattr(dev, "name", None) if dev is not None else None,
                getattr(dev, "manufacturer", None) if dev is not None else None,
            )

        bg_snap = self.backgroundReferenceEstimator.getSnapshot()
        if not bool(getattr(bg_snap, "enabled", False)):
            bg_state = "OFF"
        elif bool(getattr(bg_snap, "valid", False)):
            bg_state = "VALID"
        elif bool(getattr(bg_snap, "running", False)):
            bg_state = "WARMING"
        else:
            bg_state = "IDLE"

        raw_ver = (
            str(getattr(rec, "serverVersion", _DEFAULT_SERVER_VERSION))
            if rec is not None
            else _DEFAULT_SERVER_VERSION
        ).strip()
        if not raw_ver:
            safe_server_version = "unknown"
        else:
            safe_server_version = "".join(
                ch if 0x20 <= ord(ch) <= 0x7E else "_" for ch in raw_ver
            )
        rec_ver = int(getattr(rec, "RECORDER_VERSION", _DEFAULT_RECORDER_VERSION)) if rec is not None else _DEFAULT_RECORDER_VERSION
        os_family_fn = getattr(rec, "classifyOsFamily", None) if rec is not None else None
        os_family = str(os_family_fn()) if callable(os_family_fn) else _classify_os_family()

        sa_cfg = getattr(vr_cfg, "stayAlignedConfig", None) if vr_cfg is not None else None
        stay_aligned_en = bool(getattr(sa_cfg, "enabled", False)) if sa_cfg is not None else False

        trusted_mask = int(self.trackerAccelPolarityMonitor.accelTrustedMask)
        quarantined = bin((~trusted_mask) & 0x1FF).count("1")

        def _bstr(v: bool) -> str:
            return "true" if v else "false"

        lines: list[str] = [
            "SHARK Support Summary",
            f"serverVersion={safe_server_version} recorderVersion={rec_ver} osFamily={os_family}",
            (
                f"settings: sharkEnabled={_bstr(cfg.sharkEnabled)}"
                f" autoHeading={_bstr(cfg.autoHeadingEnabled)}"
                f" strapAdapt={_bstr(cfg.strapAdaptationEnabled)}"
                f" spineIk={_bstr(cfg.rigidSpineIkEnabled)}"
                f" k9Guard={_bstr(cfg.poseDisagreementGuardEnabled)}"
                f" onlineMount={_bstr(cfg.onlineMountingEnabled)}"
                f" seatedDrift={_bstr(cfg.seatedDriftEnabled)}"
                f" bgRef={_bstr(cfg.backgroundReferenceEstimatorEnabled)}"
                f" lowImpact={_bstr(cfg.lowImpactScheduling)}"
                f" stayAligned={_bstr(stay_aligned_en)}"
            ),
            f"filtering: type={filter_type} amount={filter_amount} yawResetSmoothTime={yaw_smooth} warning={_bstr(filter_warn)}",
            f"topology: activeImus={active_imus} hmd={_model_of(head)} leftController={_model_of(l_hand)} rightController={_model_of(r_hand)}",
            "imuTrackers:",
        ]
        imu_names = getattr(rec, "IMU_NAMES", _IMU_NAMES_9) if rec is not None else _IMU_NAMES_9
        n_imu = min(len(imus), len(imu_names))
        for i in range(n_imu):
            tr = imus[i]
            if tr is None or not tr.status.sendData:
                continue
            dev = getattr(tr, "device", None)
            proto = int(getattr(dev, "protocolVersion", 0) or 0) if dev is not None else 0
            imu_type_obj = getattr(tr, "imuType", None)
            imu_type_name = getattr(imu_type_obj, "name", "UNKNOWN") if imu_type_obj is not None else "UNKNOWN"
            mag_obj = getattr(tr, "magStatus", None)
            mag_name = getattr(mag_obj, "name", "NOT_SUPPORTED") if mag_obj is not None else "NOT_SUPPORTED"
            board_type = getattr(dev, "boardType", None) if dev is not None else None
            fw_ver = getattr(dev, "firmwareVersion", None) if dev is not None else None
            lines.append(
                f"  slot={i} role={imu_names[i]}"
                f" trackerId={self.resolveAnonymizedTrackerId(tr)}"
                f" connClass={_classify_connection_class(dev)}"
                f" imuType={imu_type_name}"
                f" magStatus={mag_name}"
                f" boardClass={_classify_board_class(board_type)}"
                f" fw={_sanitize_firmware_version(fw_ver)}"
                f" proto={proto}"
                f" trackerNum={getattr(tr, 'trackerNum', 0)}"
            )

        shift_snap = self.sessionShiftDetector.snapshot()
        swap_detected = (
            self.liveSwapMonitor.activeAlert is not None and not self._liveSwapDismissed
        )
        lines.append(
            f"status: ahOperational={_bstr(self.shouldPauseStockStayAligned())}"
            f" bgRefState={bg_state}"
            f" shiftDetected={_bstr(bool(shift_snap.shiftDetected))}"
            f" swapDetected={_bstr(swap_detected)}"
            f" accelPolarityQuarantined={quarantined}"
            f" filteringWarning={_bstr(filter_warn)}"
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Auto-calib recording & 300s auto-stop (IkHeadingManager.kt L1212-1251)
    # ------------------------------------------------------------------

    @staticmethod
    def _toCalibRecMeta(info: Optional[Any], autoStopped: bool) -> _CalibRecMeta:
        if info is None and not autoStopped:
            return _EMPTY_REC_META
        return _CalibRecMeta(
            path=getattr(info, "path", None) if info is not None else None,
            name=getattr(info, "fileName", None) if info is not None else None,
            bytes=int(getattr(info, "bytes", 0)) if info is not None else 0,
            autoStopped=bool(autoStopped),
        )

    def _startAutoCalibTracking(self, kind: str) -> None:
        self._stopAndFlushAutoCalib()
        if kind == "proportions":
            self._propRecMeta = _EMPTY_REC_META
        elif kind == "mounting":
            self._mountRecMeta = _EMPTY_REC_META
        elif kind == "setup":
            self._setupRecMeta = _EMPTY_REC_META
        self._activeCalibKind = kind
        self._calibStartNs = 0
        dir_override = self.autoCalibDirOverrideForTest
        rec = getattr(self.skeleton, "highRateRecorder", None)
        if rec is not None and (self._getServer() is not None or dir_override is not None):
            start_fn = getattr(rec, "startCalibRecording", None)
            if callable(start_fn):
                out_dir = dir_override if dir_override is not None else getattr(rec, "outputDir", None)
                start_fn(kind, out_dir)

    def _stopAndFlushAutoCalib(self) -> Optional[Any]:
        self._activeCalibKind = None
        self._calibStartNs = 0
        rec = getattr(self.skeleton, "highRateRecorder", None)
        if rec is None:
            return None
        stop_fn = getattr(rec, "stopCalibRecording", None)
        if callable(stop_fn):
            return stop_fn()
        return None

    def _triggerAutoStopCalibration(self, kind: str) -> None:
        try:
            if kind == "proportions":
                self._stopProportionsInternal(autoStopped=True)
            elif kind == "mounting":
                self._stopMountingInternal(autoStopped=True)
            elif kind == "setup":
                self._stopFirstTimeSetupInternal(autoStopped=True)
            else:
                self._stopAndFlushAutoCalib()
            self.forceRefreshSnapshot()
        except Exception as exc:
            _LOG.error("[IkHeadingManager] Auto-stop calibration (%s) failed: %s", kind, exc)
            try:
                self._stopAndFlushAutoCalib()
            except Exception:
                pass
            self._pausedByAutoBone = False
            self._pausedByMounting = False
            self._syncCalibrationPause()

    # ------------------------------------------------------------------
    # Proportions / Recorder / Mounting / First-Time Setup / Alerts (L1253-1509)
    # ------------------------------------------------------------------

    def _stopProportionsInternal(self, autoStopped: bool) -> None:
        prop_cls = type(self.proportions)
        prop_cap_enum = getattr(prop_cls, "CaptureState", None)
        prop_cap_capturing = (
            getattr(prop_cap_enum, "CAPTURING", None) if prop_cap_enum is not None else None
        )
        if self.proportions.captureState != prop_cap_capturing:
            return
        rec_info = self._stopAndFlushAutoCalib()
        self._propRecMeta = self._toCalibRecMeta(rec_info, autoStopped)
        try:
            floor_y = 0.0
            learned_leg_count = 0
            n_edges = int(getattr(type(self.trackerPositionEstimator), "NUM_EDGES", IkDefaults.NUM_EDGES))
            u_nom: list[np.ndarray] = []
            for e in range(n_edges):
                dst = np.zeros(6, dtype=np.float64)
                use_learned = (2 <= e <= 5) and (
                    bool(self.trackerPositionEstimator.isEdgeGreen(e))
                    or bool(self.trackerPositionEstimator.warmStarted)
                )
                if use_learned:
                    self.trackerPositionEstimator.copyEdgeU(e, dst)
                    learned_leg_count += 1
                else:
                    self.trackerPositionEstimator.copyEdgePrior(e, dst)
                u_nom.append(dst)
            self.proportions.stopAndSolve(
                hpm=self.skeleton.humanPoseManager,
                yFloorM=floor_y,
                uNomPriors=u_nom,
                usingLearnedU=(learned_leg_count == 4),
            )
        finally:
            self.setPausedForAutoBone(False)

    def handleProportionsAction(
        self, action: str, applyMounting: bool = True
    ) -> IkStatusSnapshot:
        act = action.lower()
        if act == "start":
            self._cancelOtherCalibrations("proportions")
            self.setPausedForAutoBone(True)
            self.proportions.startCapture()
            self._startAutoCalibTracking("proportions")
        elif act == "stop":
            self._stopProportionsInternal(autoStopped=False)
        elif act == "cancel":
            self._stopAndFlushAutoCalib()
            self._propRecMeta = _EMPTY_REC_META
            self.proportions.cancelCapture()
            self.setPausedForAutoBone(False)
            self.sessionShiftDetector.onUnpauseTracking()
        elif act == "apply":
            prop = self.proportions.lastProposal
            warm_start = getattr(prop, "solvedStrapWarmStart", None) if prop is not None else None
            had_mount = bool(getattr(prop, "mountingAvailable", False)) if prop is not None else False
            if self.proportions.applyLastProposal(self.skeleton, applyMounting=applyMounting):
                self._propRecMeta = _EMPTY_REC_META
                self.trackerPositionEstimator.setNominalPriorsFromSkeleton(self.skeleton)
                self.backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(self.skeleton)
                if applyMounting and had_mount:
                    if warm_start:
                        self.trackerPositionEstimator.loadWarmStartDoubleArrays(warm_start)
                        self.trackerPositionEstimator.captureCurrentMountRotFix(self.skeleton)
                    self.onMountingReset(yawResetIncluded=True)
                    self.sessionShiftDetector.markCalibratedThisSession()
                    if warm_start:
                        self._persistWarmStartOffsetsAsync()
                else:
                    self.analyticalSpine.reset()
        elif act == "dismiss":
            def _mut(cfg: IkHeadingConfig) -> None:
                cfg.proportionsPromptDismissed = True

            self._updateConfig(_mut)
        return self.forceRefreshSnapshot()

    def handleRecorderAction(self, action: str) -> IkStatusSnapshot:
        rec = getattr(self.skeleton, "highRateRecorder", None)
        if rec is not None:
            act = action.lower()
            if act == "start":
                start_fn = getattr(rec, "startRecording", None)
                if callable(start_fn):
                    start_fn()
            elif act == "stop":
                stop_fn = getattr(rec, "stopRecording", None)
                if callable(stop_fn):
                    stop_fn()
        return self.forceRefreshSnapshot()

    def _stopMountingInternal(self, autoStopped: bool) -> None:
        if not bool(self.mounting.isActive):
            return
        rec_info = self._stopAndFlushAutoCalib()
        self._mountRecMeta = self._toCalibRecMeta(rec_info, autoStopped)
        applied_valid = False
        try:
            res = self.mounting.stopAndApply(self.skeleton, self.trackerPositionEstimator)
            if bool(getattr(res, "valid", False)):
                # Reset SHARK modules strictly BEFORE unpausing calibration so no pre-reset tick
                # or worker wake runs between apply and reset, and BgRef records the mount split cleanly.
                self.onMountingReset(yawResetIncluded=True, clearMountingResult=False)
                self.sessionShiftDetector.markCalibratedThisSession()
                applied_valid = True
            outcome = res
        finally:
            self._pausedByMounting = False
            self._syncCalibrationPause()
            if not applied_valid:
                self.sessionShiftDetector.onUnpauseTracking()
        if bool(getattr(outcome, "valid", False)):
            warm_start = getattr(outcome, "solvedStrapWarmStart", None)
            if warm_start:
                self._persistWarmStartOffsetsAsync()

    def handleMountingAction(self, action: str) -> IkStatusSnapshot:
        act = action.lower()
        if act == "start":
            self._cancelOtherCalibrations("mounting")
            self._pausedByMounting = True
            self._syncCalibrationPause()
            self.mounting.start()
            self._startAutoCalibTracking("mounting")
        elif act == "stop":
            self._stopMountingInternal(autoStopped=False)
        elif act == "cancel":
            self._stopAndFlushAutoCalib()
            self._mountRecMeta = _EMPTY_REC_META
            self.mounting.cancel()
            self._pausedByMounting = False
            self._syncCalibrationPause()
            self.sessionShiftDetector.onUnpauseTracking()
        return self.forceRefreshSnapshot()

    def _stopFirstTimeSetupInternal(self, autoStopped: bool) -> None:
        if not bool(self.firstTimeSetup.isCapturing):
            return
        rec_info = self._stopAndFlushAutoCalib()
        self._setupRecMeta = self._toCalibRecMeta(rec_info, autoStopped)
        try:
            self.firstTimeSetup.stopAndSolve(self.skeleton, self.trackerPositionEstimator)
        finally:
            self.setPausedForAutoBone(False)

    def handleFirstTimeSetupAction(
        self,
        action: str,
        applyMounting: bool = True,
        applySwaps: Optional[bool] = None,
    ) -> IkStatusSnapshot:
        act = action.lower()
        if act == "start":
            self._cancelOtherCalibrations("setup")
            self.setPausedForAutoBone(True)
            self.firstTimeSetup.start(self.skeleton)
            self._startAutoCalibTracking("setup")
        elif act == "stop":
            self._stopFirstTimeSetupInternal(autoStopped=False)
        elif act == "cancel":
            self._stopAndFlushAutoCalib()
            self._setupRecMeta = _EMPTY_REC_META
            self.firstTimeSetup.cancel()
            self.setPausedForAutoBone(False)
            self.sessionShiftDetector.onUnpauseTracking()
        elif act == "apply":
            def _on_mount_applied() -> None:
                self.onMountingReset(yawResetIncluded=True, clearMountingResult=False)
                self.sessionShiftDetector.markCalibratedThisSession()
                self._persistWarmStartOffsetsAsync()

            def _on_no_mount_applied() -> None:
                self.liveSwapMonitor.reset()
                self._liveSwapDismissed = False
                self._lastSwapDispatchNs = 0
                self.analyticalSpine.reset()
                self.backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(self.skeleton)

            self.firstTimeSetup.apply(
                skeleton=self.skeleton,
                trackerPositionEstimator=self.trackerPositionEstimator,
                applyMounting=applyMounting,
                applySwaps=applySwaps,
                onMountingApplied=_on_mount_applied,
                onNoMountingApplied=_on_no_mount_applied,
            )
            if bool(self.firstTimeSetup.isIdle):
                self._setupRecMeta = _EMPTY_REC_META
        return self.forceRefreshSnapshot()

    def dismissShiftAlert(self) -> IkStatusSnapshot:
        self.sessionShiftDetector.dismiss()
        return self.forceRefreshSnapshot()

    def dismissSwapAlert(self) -> IkStatusSnapshot:
        self.liveSwapMonitor.dismiss()
        self._liveSwapDismissed = True
        return self.forceRefreshSnapshot()

    def applyLiveSwapFix(self) -> IkStatusSnapshot:
        alert = self.liveSwapMonitor.activeAlert
        if alert is None:
            return self.forceRefreshSnapshot()
        primary = alert.primary
        role_a = int(primary.roleA)
        role_b = int(primary.roleB)
        if 0 <= role_a < IkDefaults.NUM_IMUS and 0 <= role_b < IkDefaults.NUM_IMUS and role_a != role_b:
            mounting_cls = _load_shark_class("ContinuousMountingCalibrator")
            trackers_arr = mounting_cls.getSkeletonTrackers(self.skeleton)
            tr_a = trackers_arr[role_a]
            tr_b = trackers_arr[role_b]
            if (
                tr_a is not None
                and tr_b is not None
                and tr_a is not tr_b
                and tr_a.status.sendData
                and tr_b.status.sendData
                and IkDefaults.isPhysicalImuWithAccel(tr_a)
                and IkDefaults.isPhysicalImuWithAccel(tr_b)
            ):
                pos_a = tr_a.trackerPosition
                pos_b = tr_b.trackerPosition
                tr_a.trackerPosition = pos_b
                tr_b.trackerPosition = pos_a

                srv = self._getServer()
                rec = getattr(self.skeleton, "highRateRecorder", None)
                fb = getattr(rec, "fallbackTrackersOverride", None) if rec is not None else None
                if srv is not None and getattr(srv, "allTrackers", None) is not None:
                    sync_list = srv.allTrackers
                elif fb is not None:
                    sync_list = fb
                else:
                    fts_cls = _load_shark_class("FirstTimeSetupCalibrator")
                    sync_list = fts_cls.collectAllTrackersForSync(self.skeleton, [tr_a, tr_b])
                self.skeleton.setTrackersFromList(sync_list)
                if srv is not None:
                    srv.humanPoseManager.trackerUpdated(tr_a)
                    srv.humanPoseManager.trackerUpdated(tr_b)
                    srv.configManager.vrConfig.writeTrackerConfig(tr_a)
                    srv.configManager.vrConfig.writeTrackerConfig(tr_b)
                    srv.refreshTrackersDriftCompensationEnabled()
                    srv.configManager.saveConfig()
                    srv.updateSkeletonModel()
                self.onMountingReset(yawResetIncluded=True, clearMountingResult=True)
        return self.forceRefreshSnapshot()

    # ------------------------------------------------------------------
    # Clean shutdown with try/finally resource cleanup (IkHeadingManager.kt L1511-1529)
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        self._shutdownCalled = True
        try:
            try:
                self._stopAndFlushAutoCalib()
            except Exception as exc:
                _LOG.warning("[IkHeadingManager] stopAndFlushAutoCalib warning: %s", exc)
            try:
                self.mounting.cancel()
            except Exception as exc:
                _LOG.warning("[IkHeadingManager] mounting.cancel warning: %s", exc)
            try:
                self.proportions.cancelCapture()
            except Exception as exc:
                _LOG.warning("[IkHeadingManager] proportions.cancelCapture warning: %s", exc)
            try:
                self.firstTimeSetup.shutdown()
            except Exception as exc:
                _LOG.warning("[IkHeadingManager] firstTimeSetup.shutdown warning: %s", exc)
            try:
                self.trackerAccelPolarityMonitor.reset()
            except Exception as exc:
                _LOG.warning("[IkHeadingManager] polarity reset warning: %s", exc)
            try:
                self.autoHeading.stopWorker()
            except Exception as exc:
                _LOG.warning("[IkHeadingManager] autoHeading.stopWorker warning: %s", exc)
            try:
                self.backgroundReferenceEstimator.shutdown()
            except Exception as exc:
                _LOG.warning("[IkHeadingManager] bgRef.shutdown warning: %s", exc)
            rec = getattr(self.skeleton, "highRateRecorder", None)
            if rec is not None:
                rec_shutdown = getattr(rec, "shutdown", None)
                if callable(rec_shutdown):
                    try:
                        rec_shutdown()
                    except Exception as exc:
                        _LOG.warning("[IkHeadingManager] highRateRecorder.shutdown warning: %s", exc)
        finally:
            with self._execLock:
                swap_ex = self._swapEvalExecutor
                persist_ex = self._persistExecutor
                self._swapEvalExecutor = None
                self._persistExecutor = None
            try:
                if swap_ex is not None:
                    swap_ex.shutdown(wait=True, cancel_futures=False)
            finally:
                try:
                    if persist_ex is not None:
                        persist_ex.shutdown(wait=True, cancel_futures=False)
                finally:
                    try:
                        self.liveSwapMonitor.releaseWorkspace()
                    except Exception as exc:
                        _LOG.warning("[IkHeadingManager] releaseWorkspace warning: %s", exc)

    # ------------------------------------------------------------------
    # Filtering warning & Snapshot building (IkHeadingManager.kt L1531-1971)
    # ------------------------------------------------------------------

    @staticmethod
    def _isTrackerFiltered(tr: Optional[Tracker]) -> bool:
        if tr is None or not bool(getattr(tr, "allowFiltering", False)):
            return False
        fh = getattr(tr, "filteringHandler", None)
        return fh is not None and bool(getattr(fh, "filteringEnabled", False))

    def _computeFilteringWarning(self) -> bool:
        srv = self._getServer()
        if srv is not None:
            vr_cfg = srv.configManager.vrConfig
            ft_key = vr_cfg.filters.type
            if TrackerFilters.getByConfigkey(ft_key) != TrackerFilters.NONE:
                return True
            if float(vr_cfg.resetsConfig.yawResetSmoothTime) > 0.01:
                return True
            return False
        sk = self.skeleton
        return (
            self._isTrackerFiltered(sk.hipTracker)
            or self._isTrackerFiltered(sk.waistTracker)
            or self._isTrackerFiltered(sk.chestTracker)
            or self._isTrackerFiltered(sk.upperChestTracker)
            or self._isTrackerFiltered(sk.leftUpperLegTracker)
            or self._isTrackerFiltered(sk.rightUpperLegTracker)
            or self._isTrackerFiltered(sk.leftLowerLegTracker)
            or self._isTrackerFiltered(sk.rightLowerLegTracker)
            or self._isTrackerFiltered(sk.leftFootTracker)
            or self._isTrackerFiltered(sk.rightFootTracker)
            or self._isTrackerFiltered(sk.leftUpperArmTracker)
            or self._isTrackerFiltered(sk.rightUpperArmTracker)
            or self._isTrackerFiltered(sk.leftLowerArmTracker)
            or self._isTrackerFiltered(sk.rightLowerArmTracker)
        )

    def _buildSnapshot(self) -> IkStatusSnapshot:
        cfg = self.configManager.config
        ah_snap = self.autoHeading.refreshSnapshot()
        st_snap = self.trackerPositionEstimator.lastSnapshot
        prop_snap = self.proportions.snapshot(self.skeleton.humanPoseManager)
        prop_cls = type(self.proportions)
        prop_status_enum = getattr(prop_cls, "ProportionsStatus", None)
        calibrated_name = (
            prop_status_enum.CALIBRATED.name
            if prop_status_enum is not None and hasattr(prop_status_enum, "CALIBRATED")
            else "CALIBRATED"
        )
        should_prompt = (
            not cfg.proportionsPromptDismissed and prop_snap.status != calibrated_name
        )

        self.analyticalSpine.copyLatestDeltas(self._deltasScratch)
        deltas_deg = self._deltasScratch.astype(np.float64) * self._RAD_TO_DEG

        if self._preUpdateTickSamples >= 2 and self._emaTickDtNs > 0:
            measured_fs = round((1_000_000_000.0 / self._emaTickDtNs) * 10.0) / 10.0
        else:
            measured_fs = 200.0

        rec = getattr(self.skeleton, "highRateRecorder", None)
        if rec is not None:
            rec_view = RecorderView(
                recording=bool(getattr(rec, "isRecording", False)),
                elapsedSec=float(rec.getElapsedSec()) if callable(getattr(rec, "getElapsedSec", None)) else 0.0,
                framesWritten=int(rec.getFramesWritten()) if callable(getattr(rec, "getFramesWritten", None)) else 0,
                lastFileName=rec.getLastFileName() if callable(getattr(rec, "getLastFileName", None)) else None,
            )
            server_ver = str(getattr(rec, "serverVersion", _DEFAULT_SERVER_VERSION))
        else:
            rec_view = RecorderView(
                recording=False,
                elapsedSec=0.0,
                framesWritten=0,
                lastFileName=None,
            )
            server_ver = _DEFAULT_SERVER_VERSION

        pg_slot = int(self.highDisturbanceFilter.latestDampedSlot)
        pg_active = (
            bool(self.highDisturbanceFilter.enabled)
            and not bool(self.highDisturbanceFilter.pausedForCalibration)
            and int(self.highDisturbanceFilter.latestDampedCount) > 0
            and float(self.highDisturbanceFilter.latestMinW) < 0.999
        )
        pg_node = (
            self._FILTER_NODE_LABELS[pg_slot]
            if 0 <= pg_slot < len(self._FILTER_NODE_LABELS)
            else None
        )

        seated_tel = self.autoHeading.getSeatedDriftTelemetry()
        shift_snap = self.sessionShiftDetector.snapshot()
        swap_alert = self.liveSwapMonitor.activeAlert
        swap_prim = swap_alert.primary if swap_alert is not None else None
        prm = self._propRecMeta
        mrm = self._mountRecMeta
        srm = self._setupRecMeta

        offs_raw = self.onlineMounting.offsetsDeg
        offs_arr = np.asarray(offs_raw, dtype=np.float32).copy()
        max_mount_deg = float(self.onlineMounting.maxOffsetDeg())

        mounting_snap = _with_rec_meta(self.mounting.snapshot(), mrm)
        fts_snap = _with_rec_meta(self.firstTimeSetup.snapshot(self.skeleton), srm)

        return IkStatusSnapshot(
            schemaVersion=1,
            serverVersion=server_ver,
            timestampMs=int(time.time() * 1000),
            config=ConfigView(
                autoHeadingEnabled=cfg.autoHeadingEnabled,
                strapAdaptationEnabled=cfg.strapAdaptationEnabled,
                rigidSpineIkEnabled=cfg.rigidSpineIkEnabled,
                spineIkMode=self.spineIkMode,
                warmStartStraps=cfg.warmStartStraps,
                proportionsPromptDismissed=cfg.proportionsPromptDismissed,
                lowImpactScheduling=cfg.lowImpactScheduling,
                poseDisagreementGuardEnabled=cfg.poseDisagreementGuardEnabled,
                onlineMountingEnabled=cfg.onlineMountingEnabled,
                seatedDriftEnabled=cfg.seatedDriftEnabled,
                backgroundReferenceEstimatorEnabled=cfg.backgroundReferenceEstimatorEnabled,
                sharkEnabled=cfg.sharkEnabled,
            ),
            autoHeading=ah_snap,
            trackerPositionEstimator=st_snap,
            rigidSpineIk=RigidSpineView(
                enabled=bool(self.analyticalSpine.enabled),
                active=bool(self.analyticalSpine.isActive),
                mode=self.spineIkMode,
                pausedForAutoBone=bool(self.analyticalSpine.pausedForAutoBone),
                lastStepMs=float(self.analyticalSpine.lastStepMs),
                fsHz=float(measured_fs),
                latestDeltasDeg=deltas_deg,
            ),
            highDisturbanceFilter=HighDisturbanceTrackerFilterView(
                enabled=bool(self.highDisturbanceFilter.enabled),
                active=pg_active,
                minW=float(self.highDisturbanceFilter.latestMinW),
                dampedCount=int(self.highDisturbanceFilter.latestDampedCount),
                dampedNode=pg_node,
            ),
            proportions=ProportionsView(
                status=prop_snap.status,
                shouldPrompt=should_prompt,
                captureState=prop_snap.captureState,
                maxDiffRawCm=float(prop_snap.maxDiffRawCm),
                maxDiffScaledCm=float(prop_snap.maxDiffScaledCm),
                currentHeightCm=float(prop_snap.currentHeightCm),
                eyeHeightCm=float(prop_snap.eyeHeightCm),
                estimatedFullHeightCm=float(prop_snap.estimatedFullHeightCm),
                elapsedSec=float(prop_snap.elapsedSec),
                frameCount=int(prop_snap.frameCount),
                headTurnFrames=int(prop_snap.headTurnFrames),
                squatBendFrames=int(prop_snap.squatBendFrames),
                readyToSolve=bool(prop_snap.readyToSolve),
                proposal=prop_snap.proposal,
                errorMessage=prop_snap.errorMessage,
                savedRecordingPath=prm.path,
                savedRecordingName=prm.name,
                savedRecordingBytes=prm.bytes,
                autoStoppedAtLimit=prm.autoStopped,
            ),
            recorder=rec_view,
            mounting=mounting_snap,
            onlineMounting=OnlineMountingView(
                enabled=bool(self.onlineMounting.enabled),
                active=bool(self.onlineMounting.enabled) and max_mount_deg > 0.05,
                acceptedSec=float(self.onlineMounting.acceptedSec),
                maxOffsetDeg=max_mount_deg,
                offsetsDeg=offs_arr,
            ),
            trackerVisuals=self._buildTrackerVisuals(ah_snap),
            seatedDrift=SeatedDriftView(
                enabled=bool(seated_tel.enabled),
                seatedPostureActive=bool(seated_tel.seatedPostureActive),
                activeSeatedCount=int(seated_tel.activeSeatedCount),
                estDriftDpm=np.asarray(seated_tel.estDriftDpm, dtype=np.float64),
                appliedSeatedDeg=np.asarray(seated_tel.appliedSeatedDeg, dtype=np.float64),
                learnedAxisCount=np.asarray(seated_tel.learnedAxisCount, dtype=np.int32),
                bPcbNormDpm=np.asarray(seated_tel.bPcbNormDpm, dtype=np.float64),
                bWalkDpm=np.asarray(seated_tel.bWalkDpm, dtype=np.float64),
            ),
            sessionShift=SessionShiftView(
                shiftDetected=bool(shift_snap.shiftDetected),
                dismissed=bool(shift_snap.dismissed),
                evaluated=bool(shift_snap.evaluated),
                maxShiftDeg=float(shift_snap.maxShiftDeg),
                dominantCue=str(shift_snap.dominantCue),
                activeElapsedS=float(shift_snap.activeElapsedS),
                thresholdDeg=float(shift_snap.thresholdDeg),
            ),
            liveSwap=LiveSwapView(
                active=(swap_alert is not None and not self._liveSwapDismissed),
                dismissed=self._liveSwapDismissed,
                message=swap_alert.message if swap_alert is not None else None,
                primaryLabel=swap_prim.label if swap_prim is not None else None,
                roleA=int(swap_prim.roleA) if swap_prim is not None else -1,
                roleB=int(swap_prim.roleB) if swap_prim is not None else -1,
                snrLr=float(swap_alert.snrLr) if swap_alert is not None else 0.0,
                wSignedCm=float(swap_alert.wSignedCm) if swap_alert is not None else 0.0,
                treeGapScore=float(swap_alert.treeGapScore) if swap_alert is not None else 0.0,
                candidates=list(swap_alert.candidates) if swap_alert is not None else [],
            ),
            firstTimeSetup=fts_snap,
            backgroundReference=self.backgroundReferenceEstimator.getSnapshot(),
            filteringWarning=self._computeFilteringWarning(),
        )

    def _buildTrackerVisuals(self, ahSnap: Any) -> list[TrackerVisualView]:
        sk = self.skeleton
        hpm = sk.humanPoseManager
        chest_len = float(hpm.getOffset(SkeletonConfigOffsets.CHEST))
        l_wa = float(hpm.getOffset(SkeletonConfigOffsets.WAIST))
        l_hi = float(hpm.getOffset(SkeletonConfigOffsets.HIP))
        l_th = float(hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG))
        l_sn = float(hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG))
        l_ua = float(hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM))
        wh = 0.5 * float(hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH))
        warm = bool(self.trackerPositionEstimator.warmStarted)
        yaw_deg = ahSnap.appliedYawDeg
        u6 = self._u6Scratch

        out: list[TrackerVisualView] = []

        # 0: HIP
        g_w = bool(self.trackerPositionEstimator.isEdgeGreen(0))
        g_l = bool(self.trackerPositionEstimator.isEdgeGreen(2))
        g_r = bool(self.trackerPositionEstimator.isEdgeGreen(3))
        use_l = g_l or warm
        use_r = g_r or warm
        learned_hip = use_l or use_r or g_w
        if use_l or use_r:
            sx = 0.0
            sy = 0.0
            sz = 0.0
            c = 0
            if use_l:
                self.trackerPositionEstimator.copyEdgeU(2, u6)
                sx += -wh - float(u6[0])
                sy += -l_hi - float(u6[1])
                sz += -float(u6[2])
                c += 1
            if use_r:
                self.trackerPositionEstimator.copyEdgeU(3, u6)
                sx += +wh - float(u6[0])
                sy += -l_hi - float(u6[1])
                sz += -float(u6[2])
                c += 1
            raw_hip = np.array((sx / c, sy / c, sz / c), dtype=np.float64)
        elif g_w:
            self.trackerPositionEstimator.copyEdgeU(0, u6)
            raw_hip = np.array((-float(u6[0]), -float(u6[1]), -float(u6[2])), dtype=np.float64)
        else:
            raw_hip = np.array((0.0, -0.5 * l_hi, +0.055), dtype=np.float64)
        out.append(
            self._makeVisual(
                "HIP",
                BoneType.HIP,
                sk.hipBone,
                sk.hipTracker,
                learned_hip,
                raw_hip,
                rMin=0.035,
                rDefault=0.055,
                rMax=0.090,
                nomZ=+0.055,
                appliedYawDeg=float(yaw_deg[0]),
            )
        )

        # 1: WAIST
        learned_waist = bool(self.trackerPositionEstimator.isEdgeGreen(1)) or warm
        if learned_waist:
            self.trackerPositionEstimator.copyEdgeU(1, u6)
            raw_waist = np.array((-float(u6[0]), -float(u6[1]), -float(u6[2])), dtype=np.float64)
        else:
            raw_waist = np.array((0.0, -0.5 * l_wa, +0.060), dtype=np.float64)
        out.append(
            self._makeVisual(
                "WAIST",
                BoneType.WAIST,
                sk.waistBone,
                sk.waistTracker,
                learned_waist,
                raw_waist,
                rMin=0.040,
                rDefault=0.060,
                rMax=0.110,
                nomZ=+0.060,
                appliedYawDeg=float(yaw_deg[1]),
            )
        )

        # 2: CHEST
        learned_chest = bool(self.trackerPositionEstimator.isEdgeGreen(1)) or warm
        if learned_chest:
            self.trackerPositionEstimator.copyEdgeU(1, u6)
            raw_chest = np.array(
                (-float(u6[3]), -chest_len - float(u6[4]), -float(u6[5])), dtype=np.float64
            )
        else:
            raw_chest = np.array((0.0, -0.5 * chest_len, -0.100), dtype=np.float64)
        ch_tracker = (
            sk.chestTracker
            if IkDefaults.isTrackerLive(sk.chestTracker)
            else sk.upperChestTracker
        )
        out.append(
            self._makeVisual(
                "CHEST",
                BoneType.CHEST,
                sk.chestBone,
                ch_tracker,
                learned_chest,
                raw_chest,
                rMin=0.060,
                rDefault=0.100,
                rMax=0.150,
                nomZ=-0.100,
                appliedYawDeg=float(yaw_deg[2]),
            )
        )

        # 3: LEFT_UPPER_LEG
        out.append(
            self._makeChildEdgeVisual(
                "LEFT_UPPER_LEG",
                BoneType.LEFT_UPPER_LEG,
                sk.leftUpperLegBone,
                sk.leftUpperLegTracker,
                2,
                warm,
                np.array((0.0, -0.5 * l_th, -0.055), dtype=np.float64),
                rMin=0.035,
                rDefault=0.055,
                rMax=0.095,
                nomZ=-0.055,
                appliedYawDeg=float(yaw_deg[3]),
            )
        )

        # 4: RIGHT_UPPER_LEG
        out.append(
            self._makeChildEdgeVisual(
                "RIGHT_UPPER_LEG",
                BoneType.RIGHT_UPPER_LEG,
                sk.rightUpperLegBone,
                sk.rightUpperLegTracker,
                3,
                warm,
                np.array((0.0, -0.5 * l_th, -0.055), dtype=np.float64),
                rMin=0.035,
                rDefault=0.055,
                rMax=0.095,
                nomZ=-0.055,
                appliedYawDeg=float(yaw_deg[4]),
            )
        )

        # 5: LEFT_LOWER_LEG
        out.append(
            self._makeChildEdgeVisual(
                "LEFT_LOWER_LEG",
                BoneType.LEFT_LOWER_LEG,
                sk.leftLowerLegBone,
                sk.leftLowerLegTracker,
                4,
                warm,
                np.array((0.0, -0.5 * l_sn, -0.035), dtype=np.float64),
                rMin=0.025,
                rDefault=0.035,
                rMax=0.065,
                nomZ=-0.035,
                appliedYawDeg=float(yaw_deg[5]),
            )
        )

        # 6: RIGHT_LOWER_LEG
        out.append(
            self._makeChildEdgeVisual(
                "RIGHT_LOWER_LEG",
                BoneType.RIGHT_LOWER_LEG,
                sk.rightLowerLegBone,
                sk.rightLowerLegTracker,
                5,
                warm,
                np.array((0.0, -0.5 * l_sn, -0.035), dtype=np.float64),
                rMin=0.025,
                rDefault=0.035,
                rMax=0.065,
                nomZ=-0.035,
                appliedYawDeg=float(yaw_deg[6]),
            )
        )

        # 7: LEFT_UPPER_ARM
        out.append(
            self._makeChildEdgeVisual(
                "LEFT_UPPER_ARM",
                BoneType.LEFT_UPPER_ARM,
                sk.leftUpperArmBone,
                sk.leftUpperArmTracker,
                6,
                warm,
                np.array((-0.065, -0.45 * l_ua, 0.0), dtype=np.float64),
                rMin=0.035,
                rDefault=0.065,
                rMax=0.095,
                nomZ=+0.065,
                appliedYawDeg=float(yaw_deg[7]),
            )
        )

        # 8: RIGHT_UPPER_ARM
        out.append(
            self._makeChildEdgeVisual(
                "RIGHT_UPPER_ARM",
                BoneType.RIGHT_UPPER_ARM,
                sk.rightUpperArmBone,
                sk.rightUpperArmTracker,
                7,
                warm,
                np.array((+0.065, -0.45 * l_ua, 0.0), dtype=np.float64),
                rMin=0.035,
                rDefault=0.065,
                rMax=0.095,
                nomZ=+0.065,
                appliedYawDeg=float(yaw_deg[8]),
            )
        )

        return out

    def _makeChildEdgeVisual(
        self,
        bodyPart: str,
        boneType: BoneType,
        bone: Bone,
        tracker: Optional[Tracker],
        edgeIndex: int,
        warm: bool,
        nominal: np.ndarray,
        rMin: float,
        rDefault: float,
        rMax: float,
        nomZ: float,
        appliedYawDeg: float,
    ) -> TrackerVisualView:
        learned = bool(self.trackerPositionEstimator.isEdgeGreen(edgeIndex)) or warm
        if learned:
            u6 = self._u6Scratch
            self.trackerPositionEstimator.copyEdgeU(edgeIndex, u6)
            raw_loc = np.array((-float(u6[3]), -float(u6[4]), -float(u6[5])), dtype=np.float64)
        else:
            raw_loc = nominal
        return self._makeVisual(
            bodyPart,
            boneType,
            bone,
            tracker,
            learned,
            raw_loc,
            rMin,
            rDefault,
            rMax,
            nomZ,
            appliedYawDeg,
        )

    def _makeVisual(
        self,
        bodyPart: str,
        boneType: BoneType,
        bone: Bone,
        tracker: Optional[Tracker],
        learned: bool,
        rawLocalOffset: np.ndarray,
        rMin: float,
        rDefault: float,
        rMax: float,
        nomZ: float,
        appliedYawDeg: float,
    ) -> TrackerVisualView:
        head_pos = bone.getPosition()
        bone_rot = bone.getGlobalRotation()
        connected = tracker is not None and bool(tracker.status.sendData)
        if tracker is not None:
            pcb_world_rot = (
                tracker.resetsHandler.getWorldHeadingFix() * tracker.getRawRotation()
            ).unit()
            pcb_local_rot = (bone_rot.inv() * pcb_world_rot).unit()
        else:
            pcb_world_rot = bone_rot
            pcb_local_rot = Quaternion.IDENTITY

        if tracker is not None:
            pcb_normal = pcb_local_rot.sandwich(Vector3(0.0, 0.0, 1.0))
            nx = float(pcb_normal.x)
            nz = float(pcb_normal.z)
            n_len = math.hypot(nx, nz)
            if n_len > 1e-4:
                nx /= n_len
                nz /= n_len
            else:
                nx = 0.0
                nz = 1.0 if nomZ >= 0.0 else -1.0
            dot = float(rawLocalOffset[0]) * nx + float(rawLocalOffset[2]) * nz
            if learned and dot > 0.0:
                r_vis = max(rMin, min(rMax, dot))
            else:
                r_vis = rDefault
            vis_offset = np.array(
                (r_vis * nx, float(rawLocalOffset[1]), r_vis * nz), dtype=np.float64
            )
        else:
            vis_offset = rawLocalOffset

        world_offset = bone_rot.sandwich(
            Vector3(float(vis_offset[0]), float(vis_offset[1]), float(vis_offset[2]))
        )
        wp = head_pos + world_offset
        return TrackerVisualView(
            bodyPart=bodyPart,
            boneType=boneType.name,
            connected=connected,
            learned=learned,
            localOffsetMeters=vis_offset,
            worldPos=np.array((float(wp.x), float(wp.y), float(wp.z)), dtype=np.float64),
            worldRot=np.array(
                (
                    float(pcb_world_rot.x),
                    float(pcb_world_rot.y),
                    float(pcb_world_rot.z),
                    float(pcb_world_rot.w),
                ),
                dtype=np.float64,
            ),
            pcbLocalRot=np.array(
                (
                    float(pcb_local_rot.x),
                    float(pcb_local_rot.y),
                    float(pcb_local_rot.z),
                    float(pcb_local_rot.w),
                ),
                dtype=np.float64,
            ),
            appliedYawDeg=float(appliedYawDeg),
        )


__all__ = [
    "IkDefaults",
    "IkHeadingConfig",
    "IkHeadingConfigManager",
    "TrackerIdAssignResult",
    "IkThreadSchedulerHook",
    "IkHeadingManager",
    "ConfigView",
    "SeatedDriftView",
    "SessionShiftView",
    "LiveSwapView",
    "UnassignedMappingView",
    "SetupSummaryView",
    "FirstTimeSetupView",
    "OnlineMountingView",
    "HighDisturbanceTrackerFilterView",
    "RigidSpineView",
    "RecorderView",
    "ProportionsView",
    "TrackerVisualView",
    "IkStatusSnapshot",
]
