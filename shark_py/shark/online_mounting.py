"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.OnlineMountingEstimator``.

Strictly causal online mounting-angle adaptation filter for the 7 lower-body
and torso slots: ``0=HIP, 1=WAIST, 2=CHEST, 3=L_TH, 4=R_TH, 5=L_SH, 6=R_SH``.

Strictly non-feedback and zero-stretch:
- Reads raw unfiltered ``Tracker.getPhysicsRotation()`` and pre-heading HMD
  state during ``preUpdatePose()``, coupled with live ``AutoHeadingRecovery``
  (pre-BgRef ``getOnlineAppliedYawDeg`` ONLY - never post-BgRef yaw),
  ``HighDisturbanceTrackerFilter`` per-slot disturbance and lying probability,
  and ``OnlineTrackerPositionEstimator`` edge mask.
- Decimates internally to ~50 Hz (``dt >= 0.019 s``) and runs ``0.20 s`` window
  updates.
- Zone 1A (Torso Bends: HMD <-> CHEST <-> WAIST <-> HIP) uses clean upright-shin
  deep forward bends (``HIP >= 28 deg``, ``WAIST >= 25 deg``, ``CHEST >= 25 deg``).
- Zone 1B (Cue C Torso Walk: HIP, WAIST, CHEST) aligns torso mounting during
  clean straight forward/backward indoor walking with conservative common-sign
  residuals between post-applied and post-SVF yaw.
- Zones 2 & 3 (Cue B Left & Right Legs, decoupled) use normal indoor walking
  (``>= 0.48 m/s``) with local sagittal angular-velocity PCA + vertical-yaw axis
  blend and thigh-shin swing-plane agreement.
- Upper arms (``L_UA``, ``R_UA``, AH slots 7..8) are left untouched.
- Applies right-side local-Y unit-quaternion rotation ``q_out = q_bone * q_y(-m_hat)``
  via ``Bone.setRotationRaw``, preserving ``0.000000 mm`` bone lengths.

Performance design:
- Tight 200 Hz ``ingestFromSkeleton`` / 50 Hz ``stepAt50Hz`` paths use pure
  Python scalar FP64 (``float``, ``math.*``, preallocated flat ``list[float]`` /
  ``list[bool]``) with zero per-tick NumPy array allocations.
- ``_curRh`` is a single preallocated ``(9,)`` ``np.float64`` buffer so
  ``hmdYawRadFromMat3`` delegates directly to
  ``shark_py.shark.ik_math.IkMath.hmdYawRadFromMat3`` without per-tick allocation.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .ik_math import IkMath
from ..slimevr.bone import Bone
from ..slimevr.human_skeleton import HumanSkeleton
from ..slimevr.math_quat import Quaternion
from ..slimevr.tracker import Tracker

# ---------------------------------------------------------------------------
# Shared IkDefaults constants & tracker predicates (IkDefaults.kt)
# ---------------------------------------------------------------------------

IK_NUM_IMUS: int = 9
IK_EDGE_HIP_CHEST_DIRECT: int = 8
IK_TOTAL_EDGE_SLOTS: int = 9
IK_MIN_EDGE_INFO: float = 180.0

# ---------------------------------------------------------------------------
# OnlineMountingEstimator constants (OnlineMountingEstimator.kt:46-124)
# ---------------------------------------------------------------------------

NUM_SLOTS: int = 7
SLOT_HIP: int = 0
SLOT_WAIST: int = 1
SLOT_CHEST: int = 2
SLOT_L_TH: int = 3
SLOT_R_TH: int = 4
SLOT_L_SH: int = 5
SLOT_R_SH: int = 6

DT_STEP_MIN_S: float = 0.019
DT_TARGET_S: float = 0.020
DT_GAP_RESET_S: float = 0.25
DT_UPDATE_S: float = 0.20

RAD_TO_DEG: float = 180.0 / math.pi
DEG_TO_RAD: float = math.pi / 180.0
_TWO_PI: float = 2.0 * math.pi

DB_TH_DEG: float = 5.5
DB_SH_DEG: float = 10.0
DEADBAND_RAMP_DEG: float = 4.0
NORMAL_SLEW_DEG_S: float = 3.0
SLIP_SLEW_DEG_S: float = 6.0
MAX_OFFSET_DEG: float = 30.0
MAX_OFFSET_RAD: float = MAX_OFFSET_DEG * DEG_TO_RAD

HIP_BEND_DEG: float = 28.0
WA_BEND_DEG: float = 25.0
CH_BEND_DEG: float = 25.0
SPD_MIN: float = 0.48
L1_TH_MIN: float = 1.00
L1_SH_MIN: float = 1.35
WHP_MAX_DEG_S: float = 28.0
D_SWING_MAX_DEG: float = 18.0
LEG_MIN_EV_S: float = 0.55
TORSO_MIN_EV_S: float = 0.60
LEG_MIN_DUR_S: float = 0.65
WALK_STREAK_LEG_MIN_S: float = 0.58
LEG_MIN_SAMPLES: int = 14

TORSO_WALK_SPD_MIN: float = 0.30
TORSO_WALK_DIR_MAX_DEG: float = 18.0
TORSO_WALK_HEAD_RATE_MAX_DEG_S: float = 30.0
TORSO_WALK_HIP_RATE_MAX_DEG_S: float = 30.0
TORSO_WALK_STREAK_MIN_S: float = 0.45
TORSO_WALK_SVF_GAP_MAX_DEG: float = 3.5
TORSO_WALK_MIN_DUR_S: float = 0.70
TORSO_WALK_MIN_SAMPLES: int = 20
TORSO_WALK_IQR_MAX_DEG: float = 5.5
TORSO_WALK_DEADBAND_DEG: float = 2.2
TORSO_WALK_DEADBAND_RAMP_DEG: float = 3.0
TORSO_WALK_SLEW_DEG_S: float = 1.5
TORSO_WALK_MIN_EV_S: float = 0.55

PERSIST_MIN_DELTA_DEG: float = 0.5
PERSIST_MIN_INTERVAL_S: float = 5.0

SVF_CHEST_FC: float = 4.2
SVF_HMD_FC: float = 3.0
SVF_Q1: float = 0.54119610
SVF_Q2: float = 1.30656296

LAG_CAP: int = 64
WIN_A_CAP: int = 160
WIN_TW_CAP: int = 128
WIN_B_CAP: int = 192
WIN_A_HORIZON_S: float = 2.52
WIN_TW_HORIZON_S: float = 2.52
WIN_B_HORIZON_S: float = 3.02

COS_HIP_BEND: float = math.cos(HIP_BEND_DEG * DEG_TO_RAD)
COS_WA: float = math.cos(WA_BEND_DEG * DEG_TO_RAD)
COS_CH: float = math.cos(CH_BEND_DEG * DEG_TO_RAD)
COS_16: float = math.cos(16.0 * DEG_TO_RAD)
COS_82: float = math.cos(82.0 * DEG_TO_RAD)
INIT_VAR: float = (20.0 * DEG_TO_RAD) * (20.0 * DEG_TO_RAD)
SLIP_VAR: float = (12.0 * DEG_TO_RAD) * (12.0 * DEG_TO_RAD)
PLAN_OM_MIN: float = math.sqrt(4.5)

_NAN: float = float("nan")
_NEG_INF: float = float("-inf")
_MAX_FLOAT: float = float("inf")


# ---------------------------------------------------------------------------
# Fast scalar math & IkDefaults helpers (zero per-tick NumPy allocation)
# ---------------------------------------------------------------------------


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _wrap_rad(rad: float) -> float:
    """Wrap angle in radians to ``[-pi, pi)`` matching ``IkMath.wrapRad``."""
    return ((rad + math.pi) % _TWO_PI) - math.pi


def _wrap_deg(deg: float) -> float:
    """Wrap angle in degrees to ``[-180, 180)`` matching ``IkMath.wrapDeg``."""
    return ((deg + 180.0) % 360.0) - 180.0


def _quat_to_mat3_into(
    x: float,
    y: float,
    z: float,
    w: float,
    out: Any,
    off: int,
) -> None:
    """Flat row-major 3x3 rotation matrix from ``(x, y, z, w)`` matching ``IkMath.quatToMat3``."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    inv = (1.0 / n) if n > 1e-12 else 1.0
    qx = x * inv
    qy = y * inv
    qz = z * inv
    qw = w * inv
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    xw = qx * qw
    yw = qy * qw
    zw = qz * qw
    out[off + 0] = 1.0 - 2.0 * (yy + zz)
    out[off + 1] = 2.0 * (xy - zw)
    out[off + 2] = 2.0 * (xz + yw)
    out[off + 3] = 2.0 * (xy + zw)
    out[off + 4] = 1.0 - 2.0 * (xx + zz)
    out[off + 5] = 2.0 * (yz - xw)
    out[off + 6] = 2.0 * (xz - yw)
    out[off + 7] = 2.0 * (yz + xw)
    out[off + 8] = 1.0 - 2.0 * (xx + yy)


def _is_external_6dof_optical(t: Optional[Tracker]) -> bool:
    """Mirror of ``IkDefaults.isExternal6DofOptical`` (``IkDefaults.kt:233``)."""
    return t is not None and bool(t.isExternal6DofOpticalFlag)


def _is_physical_body_imu_base(t: Optional[Tracker]) -> bool:
    """Mirror of ``IkDefaults.isPhysicalBodyImuBase`` (``IkDefaults.kt:241``)."""
    return t is not None and bool(t.isPhysicalBodyImuBaseFlag)


def _is_physical_imu_with_accel(t: Optional[Tracker]) -> bool:
    """Mirror of ``IkDefaults.isPhysicalImuWithAccel`` (``IkDefaults.kt:245``)."""
    return t is not None and bool(t.isPhysicalImuWithAccelFlag)


def _hard_packet_age_ms(t: Optional[Tracker]) -> float:
    """Mirror of ``IkDefaults.hardPacketAgeMs`` (``IkDefaults.kt:253``)."""
    return float(t.hardPacketAgeMs()) if t is not None else 50.0


def _live_tracker(t: Optional[Tracker]) -> Optional[Tracker]:
    """Mirror of ``OnlineMountingEstimator.liveTracker`` (``OnlineMountingEstimator.kt:535``)."""
    return t if (t is not None and t.status.sendData) else None


# ---------------------------------------------------------------------------
# Telemetry / status snapshot dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineMountingSnapshot:
    """Immutable telemetry snapshot of ``OnlineMountingEstimator`` state."""

    enabled: bool
    active: bool
    acceptedSec: float
    activeStandingSec: float
    maxOffsetDeg: float
    currentMountEpoch: int
    bgMountFusionEnabled: bool
    hasBgMountActive: bool
    offsetsDeg: tuple[float, ...]


# ---------------------------------------------------------------------------
# OnlineMountingEstimator
# ---------------------------------------------------------------------------


class OnlineMountingEstimator:
    """1-to-1 mirror of ``dev.slimevr.tracking.processor.ik.OnlineMountingEstimator``."""

    # Companion constants mirrored as class attributes
    NUM_SLOTS: int = NUM_SLOTS
    SLOT_HIP: int = SLOT_HIP
    SLOT_WAIST: int = SLOT_WAIST
    SLOT_CHEST: int = SLOT_CHEST
    SLOT_L_TH: int = SLOT_L_TH
    SLOT_R_TH: int = SLOT_R_TH
    SLOT_L_SH: int = SLOT_L_SH
    SLOT_R_SH: int = SLOT_R_SH

    DT_STEP_MIN_S: float = DT_STEP_MIN_S
    DT_TARGET_S: float = DT_TARGET_S
    DT_GAP_RESET_S: float = DT_GAP_RESET_S
    DT_UPDATE_S: float = DT_UPDATE_S

    RAD_TO_DEG: float = RAD_TO_DEG
    DEG_TO_RAD: float = DEG_TO_RAD

    DB_TH_DEG: float = DB_TH_DEG
    DB_SH_DEG: float = DB_SH_DEG
    DEADBAND_RAMP_DEG: float = DEADBAND_RAMP_DEG
    NORMAL_SLEW_DEG_S: float = NORMAL_SLEW_DEG_S
    SLIP_SLEW_DEG_S: float = SLIP_SLEW_DEG_S
    MAX_OFFSET_DEG: float = MAX_OFFSET_DEG
    MAX_OFFSET_RAD: float = MAX_OFFSET_RAD

    HIP_BEND_DEG: float = HIP_BEND_DEG
    WA_BEND_DEG: float = WA_BEND_DEG
    CH_BEND_DEG: float = CH_BEND_DEG
    SPD_MIN: float = SPD_MIN
    L1_TH_MIN: float = L1_TH_MIN
    L1_SH_MIN: float = L1_SH_MIN
    WHP_MAX_DEG_S: float = WHP_MAX_DEG_S
    D_SWING_MAX_DEG: float = D_SWING_MAX_DEG
    LEG_MIN_EV_S: float = LEG_MIN_EV_S
    TORSO_MIN_EV_S: float = TORSO_MIN_EV_S
    LEG_MIN_DUR_S: float = LEG_MIN_DUR_S
    WALK_STREAK_LEG_MIN_S: float = WALK_STREAK_LEG_MIN_S
    LEG_MIN_SAMPLES: int = LEG_MIN_SAMPLES

    TORSO_WALK_SPD_MIN: float = TORSO_WALK_SPD_MIN
    TORSO_WALK_DIR_MAX_DEG: float = TORSO_WALK_DIR_MAX_DEG
    TORSO_WALK_HEAD_RATE_MAX_DEG_S: float = TORSO_WALK_HEAD_RATE_MAX_DEG_S
    TORSO_WALK_HIP_RATE_MAX_DEG_S: float = TORSO_WALK_HIP_RATE_MAX_DEG_S
    TORSO_WALK_STREAK_MIN_S: float = TORSO_WALK_STREAK_MIN_S
    TORSO_WALK_SVF_GAP_MAX_DEG: float = TORSO_WALK_SVF_GAP_MAX_DEG
    TORSO_WALK_MIN_DUR_S: float = TORSO_WALK_MIN_DUR_S
    TORSO_WALK_MIN_SAMPLES: int = TORSO_WALK_MIN_SAMPLES
    TORSO_WALK_IQR_MAX_DEG: float = TORSO_WALK_IQR_MAX_DEG
    TORSO_WALK_DEADBAND_DEG: float = TORSO_WALK_DEADBAND_DEG
    TORSO_WALK_DEADBAND_RAMP_DEG: float = TORSO_WALK_DEADBAND_RAMP_DEG
    TORSO_WALK_SLEW_DEG_S: float = TORSO_WALK_SLEW_DEG_S
    TORSO_WALK_MIN_EV_S: float = TORSO_WALK_MIN_EV_S

    PERSIST_MIN_DELTA_DEG: float = PERSIST_MIN_DELTA_DEG
    PERSIST_MIN_INTERVAL_S: float = PERSIST_MIN_INTERVAL_S

    SVF_CHEST_FC: float = SVF_CHEST_FC
    SVF_HMD_FC: float = SVF_HMD_FC
    SVF_Q1: float = SVF_Q1
    SVF_Q2: float = SVF_Q2

    LAG_CAP: int = LAG_CAP
    WIN_A_CAP: int = WIN_A_CAP
    WIN_TW_CAP: int = WIN_TW_CAP
    WIN_B_CAP: int = WIN_B_CAP
    WIN_A_HORIZON_S: float = WIN_A_HORIZON_S
    WIN_TW_HORIZON_S: float = WIN_TW_HORIZON_S
    WIN_B_HORIZON_S: float = WIN_B_HORIZON_S

    COS_HIP_BEND: float = COS_HIP_BEND
    COS_WA: float = COS_WA
    COS_CH: float = COS_CH
    COS_16: float = COS_16
    COS_82: float = COS_82
    INIT_VAR: float = INIT_VAR
    SLIP_VAR: float = SLIP_VAR
    PLAN_OM_MIN: float = PLAN_OM_MIN

    def __init__(self) -> None:
        self._lock = threading.RLock()

        self.enabled: bool = True
        self._acceptedSec: float = 0.0
        self._activeStandingSec: float = 0.0

        # Per-slot Kalman & servo state (mOnlineHat = causal online; mHat = fused final output)
        self._mEst: list[float] = [0.0] * NUM_SLOTS
        self._stateVar: list[float] = [INIT_VAR] * NUM_SLOTS
        self._mOnlineHat: list[float] = [0.0] * NUM_SLOTS
        self._mHat: list[float] = [0.0] * NUM_SLOTS
        self._evidenceS: list[float] = [0.0] * NUM_SLOTS

        self._currentMountEpoch: int = 0
        self.bgMountFusionEnabled: bool = False
        self._hasBgMountActive: bool = False
        self._lastSlotMountActive: list[bool] = [False] * NUM_SLOTS
        self._bgMountHasApplied: list[bool] = [False] * NUM_SLOTS
        self._slipAccumS: list[float] = [0.0] * NUM_SLOTS
        self._slipDir: list[float] = [0.0] * NUM_SLOTS
        self._slipActive: list[bool] = [False] * NUM_SLOTS
        self._pokeCooldownS: list[float] = [0.0] * NUM_SLOTS

        # Decimation & posture tracking
        self._hasLastStep: bool = False
        self._lastStepSec: float = 0.0
        self._hasStandY: bool = False
        self._yStandEma: float = 0.0
        self._expectedBodyHeightM: float = 1.60
        self._standInitSamples: int = 0
        self._hasHmdMoveAnchor: bool = False
        self._hmdAnchorSec: float = 0.0
        self._hmdAnchorX: float = 0.0
        self._hmdAnchorY: float = 0.0
        self._hmdAnchorZ: float = 0.0
        self._hmdAnchorR: list[float] = [0.0] * 9
        self._lastHmdMoveSec: float = -1e9
        self._yStepDwellS: float = 0.0
        self._yStepFrozenS: float = 0.0
        self._yStepSumY: float = 0.0
        self._yStepCount: int = 0
        self._lastUprightSec: float = -1e9
        self._resetCooldownS: float = 0.0
        self._tickDt: float = 0.0

        # Signal filter states (preallocated, zero per-tick allocation)
        self._prevRiValid: bool = False
        self._prevRi: list[float] = [0.0] * (NUM_SLOTS * 9)
        self._curRi: list[float] = [0.0] * (NUM_SLOTS * 9)
        # Preallocated (9,) float64 array so IkMath.hmdYawRadFromMat3 does zero-copy reads
        self._curRh: np.ndarray = np.zeros(9, dtype=np.float64)
        self._omLoc: list[float] = [0.0] * (NUM_SLOTS * 3)
        self._omW: list[float] = [0.0] * (NUM_SLOTS * 3)
        self._omMagDeg: list[float] = [0.0] * NUM_SLOTS
        self._omEma: list[float] = [0.0] * (NUM_SLOTS * 3)
        self._omHfDeg: list[float] = [0.0] * NUM_SLOTS
        self._edgeDiffDeg: list[float] = [0.0] * NUM_SLOTS
        self._oy: list[float] = [0.0] * NUM_SLOTS
        self._uxW: list[float] = [0.0] * NUM_SLOTS
        self._uzW: list[float] = [0.0] * NUM_SLOTS
        self._ry: list[float] = [0.0] * NUM_SLOTS
        self._vOwnX: list[float] = [0.0] * NUM_SLOTS
        self._vOwnZ: list[float] = [0.0] * NUM_SLOTS

        # 2-stage biquad SVF4 states for CHEST accel (3ch) and HMD pos (3ch)
        self._svfInit: bool = False
        self._hmdSvfInit: bool = False
        self._chAccS1: list[float] = [0.0] * 6
        self._chAccS2: list[float] = [0.0] * 6
        self._chAccF: list[float] = [0.0] * 3
        self._acChXzEma: float = 0.0
        self._hmdPosS1: list[float] = [0.0] * 6
        self._hmdPosS2: list[float] = [0.0] * 6
        self._hmdPosF: list[float] = [0.0] * 3

        # 0.40 s lag ring buffer
        self._lagTime: list[float] = [0.0] * LAG_CAP
        self._lagPhX: list[float] = [0.0] * LAG_CAP
        self._lagPhY: list[float] = [0.0] * LAG_CAP
        self._lagPhZ: list[float] = [0.0] * LAG_CAP
        self._lagHy: list[float] = [0.0] * LAG_CAP
        self._lagOy0: list[float] = [0.0] * LAG_CAP
        self._lagPtr: int = 0
        self._lagCount: int = 0

        # Zone 1A Torso bend ring buffer (2.5 s)
        self._aTime: list[float] = [0.0] * WIN_A_CAP
        self._aVx: list[float] = [0.0] * (WIN_A_CAP * 3)
        self._aVz: list[float] = [0.0] * (WIN_A_CAP * 3)
        self._aSin: list[float] = [0.0] * (WIN_A_CAP * 3)
        self._aValid: list[bool] = [False] * (WIN_A_CAP * 3)
        self._aPtr: int = 0
        self._aCount: int = 0

        # Zone 1B Torso walk ring buffer (2.5 s)
        self._walkTorsoStreak: float = 0.0
        self._twTime: list[float] = [0.0] * WIN_TW_CAP
        self._twDt: list[float] = [0.0] * WIN_TW_CAP
        self._twRes: list[float] = [0.0] * (WIN_TW_CAP * 3)
        self._twValid: list[bool] = [False] * (WIN_TW_CAP * 3)
        self._twSortBuf: list[float] = [0.0] * WIN_TW_CAP
        self._twPtr: int = 0
        self._twCount: int = 0

        # Live coupling inputs (AutoHeading, K9_Final, OnlineTrackerPositionEstimator)
        self._ahCouplingActive: bool = False
        self._ahCalLocked: bool = False
        self._ahSvfBandOk: bool = False
        self._ahPausedPosture: bool = False
        self._ahSidewaysGaze: bool = False
        self._ahOffHead: bool = False
        self._ahAppliedYawDeg9: list[float] = [0.0] * IK_NUM_IMUS
        self._ahSvfObsDeg9: list[float] = [0.0] * IK_NUM_IMUS
        self._ahSvfNodeInfo9: list[float] = [0.0] * IK_NUM_IMUS
        self._k9CouplingActive: bool = False
        self._k9LyingProb: float = 0.0
        self._k9SlotDisturbed9: list[bool] = [False] * IK_NUM_IMUS
        self._strapCouplingActive: bool = False
        self._strapEdgeSolved9: list[bool] = [False] * IK_TOTAL_EDGE_SLOTS

        # Persistence callback & throttle state
        self._persistCallback: Optional[Callable[[list[float]], None]] = None
        self._persistSnapshotBuf: list[float] = [0.0] * NUM_SLOTS
        self._lastPersistedDeg: list[float] = [0.0] * NUM_SLOTS
        self._lastPersistSec: float = _NEG_INF

        # Zones 2 & 3 Leg ring buffer (3.0 s; 4 leg channels: 0=L_TH, 1=R_TH, 2=L_SH, 3=R_SH)
        self._walkStreakZone: list[float] = [0.0, 0.0]
        self._bTime: list[float] = [0.0] * WIN_B_CAP
        self._bDt: list[float] = [0.0] * WIN_B_CAP
        self._bVownX: list[float] = [0.0] * (WIN_B_CAP * 4)
        self._bVownZ: list[float] = [0.0] * (WIN_B_CAP * 4)
        self._bLocXx: list[float] = [0.0] * (WIN_B_CAP * 4)
        self._bLocXz: list[float] = [0.0] * (WIN_B_CAP * 4)
        self._bLocZz: list[float] = [0.0] * (WIN_B_CAP * 4)
        self._bLocYy: list[float] = [0.0] * (WIN_B_CAP * 4)
        self._bWxx: list[float] = [0.0] * (WIN_B_CAP * 4)
        self._bWxz: list[float] = [0.0] * (WIN_B_CAP * 4)
        self._bWzz: list[float] = [0.0] * (WIN_B_CAP * 4)
        self._bOmxSign: list[float] = [0.0] * (WIN_B_CAP * 2)
        self._bValid: list[bool] = [False] * (WIN_B_CAP * 4)
        self._bPtr: int = 0
        self._bCount: int = 0

        # Reusable per-update & skeleton-ingest scratch buffers
        self._tkOk: list[bool] = [False] * NUM_SLOTS
        self._slotOptical: list[bool] = [False] * NUM_SLOTS
        self._slotAccelTrusted: list[bool] = [True] * NUM_SLOTS
        self._slotMaxAgeMs: list[float] = [50.0] * NUM_SLOTS
        self._bObsValid: list[bool] = [False] * NUM_SLOTS
        self._bObsVal: list[float] = [0.0] * NUM_SLOTS
        self._bObsSig: list[float] = [0.0] * NUM_SLOTS
        self._zoneWorldAngValid: list[bool] = [False] * NUM_SLOTS
        self._zoneWorldAng: list[float] = [0.0] * NUM_SLOTS
        self._svdOut4: list[float] = [0.0, 0.0, 0.0, 0.0]

        self._scratchHmdPos3: list[float] = [0.0, 0.0, 0.0]
        self._scratchHmdRot4: list[float] = [0.0, 0.0, 0.0, 1.0]
        self._scratchBodyRots9: list[float] = [0.0] * 36
        self._scratchBodyAccs9: list[float] = [0.0] * 27
        self._scratchBodyAges9: list[float] = [0.0] * 9
        self._scratchBodyValid9: list[bool] = [False] * 9

        # Cached unit quaternions for downstream application
        self._cachedMountRad: list[float] = [_NAN] * NUM_SLOTS
        self._cachedMountW: list[float] = [1.0] * NUM_SLOTS
        self._cachedMountY: list[float] = [0.0] * NUM_SLOTS

    # ------------------------------------------------------------------
    # Properties & telemetry getters (OnlineMountingEstimator.kt:126-164, 309-329)
    # ------------------------------------------------------------------

    @property
    def acceptedSec(self) -> float:
        return self._acceptedSec

    @property
    def activeStandingSec(self) -> float:
        return self._activeStandingSec

    @property
    def currentMountEpoch(self) -> int:
        return self._currentMountEpoch

    @property
    def offsetsDeg(self) -> list[float]:
        out = [0.0] * NUM_SLOTS
        self.copyOffsetsDeg(out)
        return out

    def copyOffsetsDeg(self, dst: Any) -> None:
        with self._lock:
            n = min(NUM_SLOTS, len(dst))
            mHat = self._mHat
            for k in range(n):
                dst[k] = mHat[k] * RAD_TO_DEG

    def maxOffsetDeg(self) -> float:
        with self._lock:
            mx = 0.0
            for k in range(NUM_SLOTS):
                v = abs(self._mHat[k] * RAD_TO_DEG)
                if v > mx:
                    mx = v
            return mx

    def getAppliedMountOffsetDeg(self, slot: int) -> float:
        """Return final applied mounting yaw offset in degrees for ``slot`` (``0..6``)."""
        with self._lock:
            if not self.enabled or slot < 0 or slot >= NUM_SLOTS or self._slotOptical[slot]:
                return 0.0
            return self._mHat[slot] * RAD_TO_DEG

    def getOnlineMountOffsetDeg(self, slot: int) -> float:
        """Return decoupled causal online mounting yaw offset in degrees for ``slot`` (``0..6``)."""
        with self._lock:
            if not self.enabled or slot < 0 or slot >= NUM_SLOTS or self._slotOptical[slot]:
                return 0.0
            return self._mOnlineHat[slot] * RAD_TO_DEG

    def getSnapshot(self) -> OnlineMountingSnapshot:
        """Return an immutable telemetry snapshot of the current estimator state."""
        with self._lock:
            offs = tuple(self._mHat[k] * RAD_TO_DEG for k in range(NUM_SLOTS))
            mx = max((abs(v) for v in offs), default=0.0)
            return OnlineMountingSnapshot(
                enabled=self.enabled,
                active=self.enabled and mx > 0.05,
                acceptedSec=self._acceptedSec,
                activeStandingSec=self._activeStandingSec,
                maxOffsetDeg=mx,
                currentMountEpoch=self._currentMountEpoch,
                bgMountFusionEnabled=self.bgMountFusionEnabled,
                hasBgMountActive=self._hasBgMountActive,
                offsetsDeg=offs,
            )

    def setPersistCallback(
        self, callback: Optional[Callable[[list[float]], None]]
    ) -> None:
        with self._lock:
            self._persistCallback = callback

    # ------------------------------------------------------------------
    # Warm-start, resets & pause hooks (OnlineMountingEstimator.kt:331-415)
    # ------------------------------------------------------------------

    def loadSavedOffsetsDeg(self, offsetsDegList: Sequence[float]) -> bool:
        """Warm-starts learned mounting yaw offsets from persisted config.

        Rejects non-finite, wrong-length, or out-of-bounds (``> MAX_OFFSET_DEG``) lists.
        """
        with self._lock:
            if len(offsetsDegList) != NUM_SLOTS:
                return False
            for k in range(NUM_SLOTS):
                v = float(offsetsDegList[k])
                if not math.isfinite(v) or abs(v) > MAX_OFFSET_DEG + 1e-6:
                    return False
            for k in range(NUM_SLOTS):
                clamped = _clamp(float(offsetsDegList[k]), -MAX_OFFSET_DEG, MAX_OFFSET_DEG)
                rad = clamped * DEG_TO_RAD
                self._mEst[k] = rad
                self._mOnlineHat[k] = rad
                self._mHat[k] = rad
                self._evidenceS[k] = 1.0 if abs(clamped) > 1e-3 else 0.0
                self._lastPersistedDeg[k] = clamped
                self._cachedMountRad[k] = _NAN
                self._cachedMountW[k] = 1.0
                self._cachedMountY[k] = 0.0
                self._bgMountHasApplied[k] = False
            self._hasBgMountActive = False
            self._lastPersistSec = _NEG_INF
            self._clear_signal_buffers()
            return True

    def loadSavedMountingOffsetsDeg(self, offsetsDegList: Sequence[float]) -> bool:
        """Alias for ``loadSavedOffsetsDeg``."""
        return self.loadSavedOffsetsDeg(offsetsDegList)

    def reset(self) -> None:
        """Full or Mounting reset: wipes learned ``m_hat``, Kalman state, and rolling buffers."""
        with self._lock:
            self._currentMountEpoch += 1
            self._hasBgMountActive = False
            for k in range(NUM_SLOTS):
                self._lastSlotMountActive[k] = False
                self._bgMountHasApplied[k] = False
                self._mEst[k] = 0.0
                self._stateVar[k] = INIT_VAR
                self._mOnlineHat[k] = 0.0
                self._mHat[k] = 0.0
                self._evidenceS[k] = 0.0
                self._slipAccumS[k] = 0.0
                self._slipDir[k] = 0.0
                self._slipActive[k] = False
                self._pokeCooldownS[k] = 0.0
                self._cachedMountRad[k] = _NAN
                self._cachedMountW[k] = 1.0
                self._cachedMountY[k] = 0.0
                self._lastPersistedDeg[k] = 0.0
            self._lastPersistSec = _NEG_INF

            self._hasLastStep = False
            self._lastStepSec = 0.0
            self._hasStandY = False
            self._yStandEma = 0.0
            self._expectedBodyHeightM = 1.60
            self._standInitSamples = 0
            self._lastUprightSec = -1e9
            self._resetCooldownS = 0.0
            self._tickDt = 0.0
            self._acceptedSec = 0.0
            self._activeStandingSec = 0.0

            self._clear_signal_buffers()
            self._clear_coupling_state()

    def onYawOrRecenterPause(self) -> None:
        """Yaw reset or HMD recenter pause: clears rolling buffers and sets 0.8 s cooldown."""
        with self._lock:
            self._resetCooldownS = 0.8
            self._yStepDwellS = 0.0
            self._yStepFrozenS = 0.0
            self._yStepSumY = 0.0
            self._yStepCount = 0
            self._clear_signal_buffers()

    def onFullReset(self) -> None:
        """Full reset hook matching ``IkHeadingManager`` lifecycle."""
        self.reset()

    def onMountingReset(self) -> None:
        """Mounting reset hook matching ``IkHeadingManager`` lifecycle."""
        self.reset()

    def onYawReset(self) -> None:
        """Yaw reset hook matching ``IkHeadingManager`` lifecycle."""
        self.onYawOrRecenterPause()

    def onRecenterShift(self) -> None:
        """HMD recenter shift hook matching ``IkHeadingManager`` lifecycle."""
        self.onYawOrRecenterPause()

    def setPausedForTrackingState(self, paused: bool) -> None:
        """Tracking-pause hook: clears transient rolling buffers when entering pause."""
        if paused:
            self.onYawOrRecenterPause()

    def onUnpauseTracking(self) -> None:
        """Tracking-unpause hook: applies 0.8 s settling cooldown."""
        self.onYawOrRecenterPause()

    # ------------------------------------------------------------------
    # Coupling sync & buffer clearing (OnlineMountingEstimator.kt:416-535)
    # ------------------------------------------------------------------

    def _clear_coupling_state(self) -> None:
        self._ahCouplingActive = False
        self._ahCalLocked = False
        self._ahSvfBandOk = False
        self._ahPausedPosture = False
        self._ahSidewaysGaze = False
        self._ahOffHead = False
        for k in range(IK_NUM_IMUS):
            self._ahAppliedYawDeg9[k] = 0.0
            self._ahSvfObsDeg9[k] = 0.0
            self._ahSvfNodeInfo9[k] = 0.0
            self._k9SlotDisturbed9[k] = False
        self._k9CouplingActive = False
        self._k9LyingProb = 0.0
        self._strapCouplingActive = False
        for e in range(IK_TOTAL_EDGE_SLOTS):
            self._strapEdgeSolved9[e] = False

    def syncCouplingFromModules(
        self,
        autoHeading: Optional[Any],
        disturbanceFilter: Optional[Any],
        trackerPositionEstimator: Optional[Any],
    ) -> None:
        """Sync duck-typed coupling state from AutoHeading, HD filter, and OTPE.

        CRITICAL: reads pre-BgRef ``autoHeading.getOnlineAppliedYawDeg(k)`` ONLY,
        never post-BgRef yaw, to keep online mounting strictly decoupled from BgRef.
        """
        posEst = trackerPositionEstimator
        expEyeH = float(posEst.getExpectedEyeHeightM()) if posEst is not None else _NAN
        if math.isfinite(expEyeH) and expEyeH >= 0.6:
            self._expectedBodyHeightM = expEyeH

        if (
            autoHeading is not None
            and bool(getattr(autoHeading, "enabled", False))
            and not bool(getattr(autoHeading, "pausedForCalibration", False))
        ):
            self._ahCouplingActive = True
            self._ahCalLocked = bool(autoHeading.isCalLocked())
            self._ahSvfBandOk = bool(autoHeading.isSvfBandOk())
            self._ahPausedPosture = bool(autoHeading.isPausedPosture())
            self._ahSidewaysGaze = bool(autoHeading.isSidewaysGaze())
            self._ahOffHead = bool(autoHeading.isHmdOffHeadLatest())
            for k in range(IK_NUM_IMUS):
                self._ahAppliedYawDeg9[k] = float(autoHeading.getOnlineAppliedYawDeg(k))
                self._ahSvfObsDeg9[k] = float(autoHeading.getSvfObsDeg(k))
                self._ahSvfNodeInfo9[k] = float(autoHeading.getSvfNodeInfo(k))
        else:
            self._ahCouplingActive = False
            self._ahCalLocked = False
            self._ahSvfBandOk = False
            self._ahPausedPosture = False
            self._ahSidewaysGaze = False
            self._ahOffHead = False
            for k in range(IK_NUM_IMUS):
                self._ahAppliedYawDeg9[k] = 0.0
                self._ahSvfObsDeg9[k] = 0.0
                self._ahSvfNodeInfo9[k] = 0.0

        if (
            disturbanceFilter is not None
            and bool(getattr(disturbanceFilter, "enabled", False))
            and not bool(getattr(disturbanceFilter, "pausedForCalibration", False))
        ):
            self._k9CouplingActive = True
            self._k9LyingProb = float(disturbanceFilter.getLyingProb())
            for k in range(IK_NUM_IMUS):
                self._k9SlotDisturbed9[k] = bool(disturbanceFilter.isSlotDisturbed(k))
        else:
            self._k9CouplingActive = False
            self._k9LyingProb = 0.0
            for k in range(IK_NUM_IMUS):
                self._k9SlotDisturbed9[k] = False

        if (
            trackerPositionEstimator is not None
            and bool(getattr(trackerPositionEstimator, "enabled", False))
        ):
            self._strapCouplingActive = True
            for e in range(IK_TOTAL_EDGE_SLOTS):
                self._strapEdgeSolved9[e] = bool(trackerPositionEstimator.isEdgeSolved(e))
        else:
            self._strapCouplingActive = False
            for e in range(IK_TOTAL_EDGE_SLOTS):
                self._strapEdgeSolved9[e] = False

    def _clear_signal_buffers(self) -> None:
        self._prevRiValid = False
        self._svfInit = False
        self._hmdSvfInit = False
        self._hasHmdMoveAnchor = False
        self._hmdAnchorSec = 0.0
        self._hmdAnchorX = 0.0
        self._hmdAnchorY = 0.0
        self._hmdAnchorZ = 0.0
        for i in range(9):
            self._hmdAnchorR[i] = 0.0
        self._lastHmdMoveSec = -1e9
        self._yStepDwellS = 0.0
        self._yStepFrozenS = 0.0
        self._yStepSumY = 0.0
        self._yStepCount = 0
        for i in range(6):
            self._chAccS1[i] = 0.0
            self._chAccS2[i] = 0.0
            self._hmdPosS1[i] = 0.0
            self._hmdPosS2[i] = 0.0
        for i in range(3):
            self._chAccF[i] = 0.0
            self._hmdPosF[i] = 0.0
        self._acChXzEma = 0.0
        for i in range(NUM_SLOTS * 3):
            self._omEma[i] = 0.0
            self._omLoc[i] = 0.0
            self._omW[i] = 0.0
        for k in range(NUM_SLOTS):
            self._omHfDeg[k] = 0.0
            self._omMagDeg[k] = 0.0
            self._edgeDiffDeg[k] = 0.0
            self._lastSlotMountActive[k] = False
        self._lagPtr = 0
        self._lagCount = 0
        self._aPtr = 0
        self._aCount = 0
        self._aValid[:] = [False] * (WIN_A_CAP * 3)
        self._twPtr = 0
        self._twCount = 0
        self._twValid[:] = [False] * (WIN_TW_CAP * 3)
        self._walkTorsoStreak = 0.0
        self._bPtr = 0
        self._bCount = 0
        self._bValid[:] = [False] * (WIN_B_CAP * 4)
        self._walkStreakZone[0] = 0.0
        self._walkStreakZone[1] = 0.0

    # ------------------------------------------------------------------
    # Live skeleton & pre-heading ingestion (OnlineMountingEstimator.kt:541-811)
    # ------------------------------------------------------------------

    def ingestFromSkeleton(
        self,
        skeleton: HumanSkeleton,
        nowNs: Optional[int] = None,
        autoHeading: Optional[Any] = None,
        disturbanceFilter: Optional[Any] = None,
        trackerPositionEstimator: Optional[Any] = None,
    ) -> None:
        """Live skeleton ingestion called in ``preUpdatePose()`` before ``updateTransforms()``."""
        with self._lock:
            if not self.enabled:
                return
            if skeleton.getPauseTracking():
                self.onYawOrRecenterPause()
                return
            head = skeleton.headTracker
            if head is None or (not head.status.sendData):
                return
            hip_t = skeleton.hipTracker
            liveHip = hip_t if (hip_t is not None and hip_t.status.sendData) else None
            waist_t = skeleton.waistTracker
            liveWaist = waist_t if (waist_t is not None and waist_t.status.sendData) else None
            pelvis = liveHip if liveHip is not None else liveWaist
            if pelvis is None:
                return
            chest_t = skeleton.chestTracker
            liveChest = chest_t if (chest_t is not None and chest_t.status.sendData) else None
            uch_t = skeleton.upperChestTracker
            liveUpperChest = uch_t if (uch_t is not None and uch_t.status.sendData) else None
            chest = liveChest if liveChest is not None else liveUpperChest
            if chest is None:
                return
            lTh = skeleton.leftUpperLegTracker
            if lTh is None or (not lTh.status.sendData):
                return
            rTh = skeleton.rightUpperLegTracker
            if rTh is None or (not rTh.status.sendData):
                return
            lSh = skeleton.leftLowerLegTracker
            if lSh is None or (not lSh.status.sendData):
                return
            rSh = skeleton.rightLowerLegTracker
            if rSh is None or (not rSh.status.sendData):
                return

            hasSeparateWaist = (liveHip is not None) and (liveWaist is not None)
            waist = liveWaist
            is6T = not hasSeparateWaist

            if (
                ((not pelvis.isExternal6DofOpticalFlag) and pelvis.needReset)
                or (
                    hasSeparateWaist
                    and waist is not None
                    and (not waist.isExternal6DofOpticalFlag)
                    and waist.needReset
                )
                or ((not chest.isExternal6DofOpticalFlag) and chest.needReset)
                or ((not lTh.isExternal6DofOpticalFlag) and lTh.needReset)
                or ((not rTh.isExternal6DofOpticalFlag) and rTh.needReset)
                or ((not lSh.isExternal6DofOpticalFlag) and lSh.needReset)
                or ((not rSh.isExternal6DofOpticalFlag) and rSh.needReset)
            ):
                self.onYawOrRecenterPause()
                return

            t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
            nowSec = t_ns * 1e-9
            if not math.isfinite(nowSec):
                return
            # Early 50 Hz decimation check before reading Quaternion/Vector3 getters
            if self._hasLastStep:
                rawDt = nowSec - self._lastStepSec
                if rawDt >= -0.5 and rawDt < DT_STEP_MIN_S:
                    return

            hmdMaxAgeMs = head.hardPacketAgeMs()
            hmdValid = (
                head.hasPosition
                and head.hasRotation
                and (
                    head.lastDataTickNs <= 0
                    or (t_ns - head.lastDataTickNs) * 1e-6 <= hmdMaxAgeMs
                )
            )
            hp = head.position
            hq = head.getRotation()
            sHmdPos = self._scratchHmdPos3
            sHmdRot = self._scratchHmdRot4
            sHmdPos[0] = hp.x
            sHmdPos[1] = hp.y
            sHmdPos[2] = hp.z
            sHmdRot[0] = hq.x
            sHmdRot[1] = hq.y
            sHmdRot[2] = hq.z
            sHmdRot[3] = hq.w

            self._pack_tracker_slot(0, pelvis, t_ns)
            if hasSeparateWaist and waist is not None:
                self._pack_tracker_slot(1, waist, t_ns)
            else:
                self._slotOptical[1] = False
                self._slotAccelTrusted[1] = True
                self._slotMaxAgeMs[1] = 50.0
                self._scratchBodyValid9[1] = False
                self._scratchBodyAges9[1] = 1e9
                self._scratchBodyRots9[4] = 0.0
                self._scratchBodyRots9[5] = 0.0
                self._scratchBodyRots9[6] = 0.0
                self._scratchBodyRots9[7] = 1.0
                self._scratchBodyAccs9[3] = 0.0
                self._scratchBodyAccs9[4] = 0.0
                self._scratchBodyAccs9[5] = 0.0
            self._pack_tracker_slot(2, chest, t_ns)
            self._pack_tracker_slot(3, lTh, t_ns)
            self._pack_tracker_slot(4, rTh, t_ns)
            self._pack_tracker_slot(5, lSh, t_ns)
            self._pack_tracker_slot(6, rSh, t_ns)

            self.syncCouplingFromModules(
                autoHeading, disturbanceFilter, trackerPositionEstimator
            )
            self._step_pre_heading_internal(
                nowSec=nowSec,
                hmdPos=sHmdPos,
                hmdRot=sHmdRot,
                hmdValid=hmdValid,
                bodyRots9=self._scratchBodyRots9,
                bodyAccs9=self._scratchBodyAccs9,
                bodyAgesMs9=self._scratchBodyAges9,
                bodyValid9=self._scratchBodyValid9,
                is6T=is6T,
            )

    def _pack_tracker_slot(self, slot: int, tr: Tracker, nowNs: int) -> None:
        optical = (
            tr.isExternal6DofOpticalFlag
            or (not tr.isPhysicalBodyImuBaseFlag)
            or (tr.device is not None and not tr.allowMounting)
        )
        accelTrusted = (
            (not optical)
            and tr.isPhysicalImuWithAccelFlag
            and bool(tr.accelPolarityTrusted)
        )
        self._slotOptical[slot] = optical
        self._slotAccelTrusted[slot] = accelTrusted
        if optical:
            self._mHat[slot] = 0.0
            self._mOnlineHat[slot] = 0.0
            self._mEst[slot] = 0.0
            self._evidenceS[slot] = 0.0
            self._cachedMountRad[slot] = _NAN

        maxAgeMs = tr.hardPacketAgeMs()
        self._slotMaxAgeMs[slot] = maxAgeMs
        ldt = tr.lastDataTickNs
        ageMs = (nowNs - ldt) * 1e-6 if (ldt > 0 and nowNs > ldt) else 0.0
        ok = tr.status.sendData and tr.hasRotation and ageMs <= maxAgeMs
        self._scratchBodyValid9[slot] = ok
        self._scratchBodyAges9[slot] = ageMs

        q = tr.getPhysicsRotation()
        qOff = slot * 4
        sRots = self._scratchBodyRots9
        sRots[qOff] = q.x
        sRots[qOff + 1] = q.y
        sRots[qOff + 2] = q.z
        sRots[qOff + 3] = q.w

        aOff = slot * 3
        sAccs = self._scratchBodyAccs9
        if accelTrusted:
            aw = tr.resetsHandler.getWorldAdjustedAccel(tr.getAcceleration())
            sAccs[aOff] = aw.x
            sAccs[aOff + 1] = aw.y
            sAccs[aOff + 2] = aw.z
        else:
            sAccs[aOff] = 0.0
            sAccs[aOff + 1] = 0.0
            sAccs[aOff + 2] = 0.0

    def ingestPreHeading(
        self,
        nowSec: float,
        hmdPos: Sequence[float],
        hmdRot: Sequence[float],
        hmdValid: bool,
        bodyRots9: Sequence[float],
        bodyAccs9: Sequence[float],
        bodyAgesMs9: Sequence[float],
        bodyValid9: Sequence[bool],
        is6T: bool,
    ) -> None:
        """Strictly causal pre-heading ingestion (uncoupled standalone mode)."""
        with self._lock:
            self._clear_coupling_state()
            for k in range(NUM_SLOTS):
                self._slotOptical[k] = False
                self._slotAccelTrusted[k] = True
                self._slotMaxAgeMs[k] = 50.0
            self._step_pre_heading_internal(
                nowSec=float(nowSec),
                hmdPos=hmdPos,
                hmdRot=hmdRot,
                hmdValid=bool(hmdValid),
                bodyRots9=bodyRots9,
                bodyAccs9=bodyAccs9,
                bodyAgesMs9=bodyAgesMs9,
                bodyValid9=bodyValid9,
                is6T=bool(is6T),
            )

    def ingestPreHeadingCoupled(
        self,
        nowSec: float,
        hmdPos: Sequence[float],
        hmdRot: Sequence[float],
        hmdValid: bool,
        bodyRots9: Sequence[float],
        bodyAccs9: Sequence[float],
        bodyAgesMs9: Sequence[float],
        bodyValid9: Sequence[bool],
        is6T: bool,
        autoHeading: Optional[Any],
        disturbanceFilter: Optional[Any],
        trackerPositionEstimator: Optional[Any],
    ) -> None:
        """Coupled pre-heading ingestion for integrated replay/pipeline verification."""
        with self._lock:
            self.syncCouplingFromModules(
                autoHeading, disturbanceFilter, trackerPositionEstimator
            )
            for k in range(NUM_SLOTS):
                self._slotOptical[k] = False
                self._slotAccelTrusted[k] = True
                self._slotMaxAgeMs[k] = 50.0
            self._step_pre_heading_internal(
                nowSec=float(nowSec),
                hmdPos=hmdPos,
                hmdRot=hmdRot,
                hmdValid=bool(hmdValid),
                bodyRots9=bodyRots9,
                bodyAccs9=bodyAccs9,
                bodyAgesMs9=bodyAgesMs9,
                bodyValid9=bodyValid9,
                is6T=bool(is6T),
            )

    def _step_pre_heading_internal(
        self,
        nowSec: float,
        hmdPos: Sequence[float],
        hmdRot: Sequence[float],
        hmdValid: bool,
        bodyRots9: Sequence[float],
        bodyAccs9: Sequence[float],
        bodyAgesMs9: Sequence[float],
        bodyValid9: Sequence[bool],
        is6T: bool,
    ) -> None:
        if not self.enabled or not math.isfinite(nowSec):
            return

        if not self._hasLastStep:
            self._hasLastStep = True
            self._lastStepSec = nowSec
            dt = DT_TARGET_S
        else:
            rawDt = nowSec - self._lastStepSec
            if rawDt < -0.5:
                self._clear_signal_buffers()
                self._lastStepSec = nowSec
                dt = DT_TARGET_S
            elif rawDt < DT_STEP_MIN_S:
                return
            elif rawDt > DT_GAP_RESET_S:
                self._clear_signal_buffers()
                self._lastStepSec = nowSec
                dt = DT_TARGET_S
            else:
                self._lastStepSec = nowSec
                dt = rawDt if rawDt > 1e-3 else 1e-3

        self._step_at_50hz(
            tCur=nowSec,
            dt=dt,
            hmdPos=hmdPos,
            hmdRot=hmdRot,
            hmdValid=hmdValid,
            bodyRots9=bodyRots9,
            bodyAccs9=bodyAccs9,
            bodyAgesMs9=bodyAgesMs9,
            bodyValid9=bodyValid9,
            is6T=is6T,
        )

    # ------------------------------------------------------------------
    # 50 Hz core step (OnlineMountingEstimator.kt:813-1458)
    # ------------------------------------------------------------------

    def _step_at_50hz(
        self,
        tCur: float,
        dt: float,
        hmdPos: Sequence[float],
        hmdRot: Sequence[float],
        hmdValid: bool,
        bodyRots9: Sequence[float],
        bodyAccs9: Sequence[float],
        bodyAgesMs9: Sequence[float],
        bodyValid9: Sequence[bool],
        is6T: bool,
    ) -> None:
        if self._resetCooldownS > 0.0:
            v = self._resetCooldownS - dt
            self._resetCooldownS = v if v > 0.0 else 0.0

        hp0 = float(hmdPos[0])
        hp1 = float(hmdPos[1])
        hp2 = float(hmdPos[2])
        hr0 = float(hmdRot[0])
        hr1 = float(hmdRot[1])
        hr2 = float(hmdRot[2])
        hr3 = float(hmdRot[3])

        hmdPosOk = (
            hmdValid
            and math.isfinite(hp0)
            and math.isfinite(hp1)
            and math.isfinite(hp2)
            and math.isfinite(hr0)
            and math.isfinite(hr1)
            and math.isfinite(hr2)
            and math.isfinite(hr3)
        )
        hmdOk = hmdPosOk
        hy = 0.0
        curRh = self._curRh
        if hmdOk:
            _quat_to_mat3_into(hr0, hr1, hr2, hr3, curRh, 0)
            hy = self.hmdYawRadFromMat3(curRh)

        tkOk = self._tkOk
        curRi = self._curRi
        prevRi = self._prevRi
        prevRiValid = self._prevRiValid
        slotMaxAgeMs = self._slotMaxAgeMs
        oy = self._oy
        ry = self._ry
        uxW = self._uxW
        uzW = self._uzW
        vOwnX = self._vOwnX
        vOwnZ = self._vOwnZ

        _isfinite = math.isfinite
        _sqrt = math.sqrt
        _atan2 = math.atan2
        _cos = math.cos
        _sin = math.sin
        for k in range(NUM_SLOTS):
            age = float(bodyAgesMs9[k])
            qOff = k * 4
            qx = float(bodyRots9[qOff])
            qy = float(bodyRots9[qOff + 1])
            qz = float(bodyRots9[qOff + 2])
            qw = float(bodyRots9[qOff + 3])
            qFinite = (
                not (is6T and k == SLOT_WAIST)
                and _isfinite(qx)
                and _isfinite(qy)
                and _isfinite(qz)
                and _isfinite(qw)
            )
            validFlag = bool(bodyValid9[k]) and (0.0 <= age <= slotMaxAgeMs[k]) and qFinite
            tkOk[k] = validFlag
            mOff = k * 9
            if qFinite:
                qn = _sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
                inv = (1.0 / qn) if qn > 1e-12 else 1.0
                nx = qx * inv
                ny = qy * inv
                nz = qz * inv
                nw = qw * inv
                xx = nx * nx
                yy = ny * ny
                zz = nz * nz
                xy = nx * ny
                xz = nx * nz
                yz = ny * nz
                xw = nx * nw
                yw = ny * nw
                zw = nz * nw
                r0 = 1.0 - 2.0 * (yy + zz)
                r1 = 2.0 * (xy - zw)
                r2 = 2.0 * (xz + yw)
                r4 = 1.0 - 2.0 * (xx + zz)
                r6 = 2.0 * (xz - yw)
                r7 = 2.0 * (yz + xw)
                r8 = 1.0 - 2.0 * (xx + yy)
                curRi[mOff] = r0
                curRi[mOff + 1] = r1
                curRi[mOff + 2] = r2
                curRi[mOff + 3] = 2.0 * (xy + zw)
                curRi[mOff + 4] = r4
                curRi[mOff + 5] = 2.0 * (yz - xw)
                curRi[mOff + 6] = r6
                curRi[mOff + 7] = r7
                curRi[mOff + 8] = r8
            elif prevRiValid:
                curRi[mOff : mOff + 9] = prevRi[mOff : mOff + 9]
                r0 = curRi[mOff]
                r1 = curRi[mOff + 1]
                r2 = curRi[mOff + 2]
                r4 = curRi[mOff + 4]
                r6 = curRi[mOff + 6]
                r7 = curRi[mOff + 7]
                r8 = curRi[mOff + 8]
            else:
                r0 = 1.0
                r1 = 0.0
                r2 = 0.0
                r4 = 1.0
                r6 = 0.0
                r7 = 0.0
                r8 = 1.0
                curRi[mOff] = 1.0
                curRi[mOff + 1] = 0.0
                curRi[mOff + 2] = 0.0
                curRi[mOff + 3] = 0.0
                curRi[mOff + 4] = 1.0
                curRi[mOff + 5] = 0.0
                curRi[mOff + 6] = 0.0
                curRi[mOff + 7] = 0.0
                curRi[mOff + 8] = 1.0
            sOy0 = r2 - r6
            cOy0 = r0 + r8
            oyk = 0.0 if (sOy0 * sOy0 + cOy0 * cOy0 < 1e-12) else _atan2(sOy0, cOy0)
            oy[k] = oyk
            ry[k] = r4
            uxW[k] = r1
            uzW[k] = r7
            cOy = _cos(-oyk)
            sOy = _sin(-oyk)
            vOwnX[k] = cOy * r1 + sOy * r7
            vOwnZ[k] = -sOy * r1 + cOy * r7

        # Causal SVF4 on CHEST linear acceleration (fc=4.2 Hz) and HMD position (fc=3.0 Hz).
        # M2 (Vive CHEST) / quarantined-CHEST fallback: WAIST else HIP so leg svfBand stays active.
        slotOptical = self._slotOptical
        slotAccelTrusted = self._slotAccelTrusted
        chestNeedsAccFallback = slotOptical[SLOT_CHEST] or (not slotAccelTrusted[SLOT_CHEST])
        if not chestNeedsAccFallback:
            accSlot = SLOT_CHEST if tkOk[SLOT_CHEST] else -1
        else:
            if (
                (not is6T)
                and tkOk[SLOT_WAIST]
                and (not slotOptical[SLOT_WAIST])
                and slotAccelTrusted[SLOT_WAIST]
            ):
                accSlot = SLOT_WAIST
            elif (
                tkOk[SLOT_HIP]
                and (not slotOptical[SLOT_HIP])
                and slotAccelTrusted[SLOT_HIP]
            ):
                accSlot = SLOT_HIP
            else:
                accSlot = -1

        if accSlot >= 0:
            accOff = accSlot * 3
            a0 = float(bodyAccs9[accOff + 0])
            a1 = float(bodyAccs9[accOff + 1])
            a2 = float(bodyAccs9[accOff + 2])
            chAx = a0 if math.isfinite(a0) else 0.0
            chAy = a1 if math.isfinite(a1) else 0.0
            chAz = a2 if math.isfinite(a2) else 0.0
        else:
            chAx = 0.0
            chAy = 0.0
            chAz = 0.0

        phX = hp0 if hmdOk else 0.0
        phY = hp1 if hmdOk else 0.0
        phZ = hp2 if hmdOk else 0.0

        chAccF = self._chAccF
        if not self._svfInit:
            self._svfInit = True
            chAccF[0] = chAx
            chAccF[1] = chAy
            chAccF[2] = chAz
            for i in range(6):
                self._chAccS1[i] = 0.0
                self._chAccS2[i] = 0.0
            self._acChXzEma = math.hypot(chAx, chAz)
        else:
            self._step_svf4_vec3(
                chAx, chAy, chAz, dt, SVF_CHEST_FC, self._chAccS1, self._chAccS2, chAccF
            )
            acXzRaw = math.hypot(chAccF[0], chAccF[2])
            aSm = 1.0 - math.exp(-dt / 0.50)
            self._acChXzEma += aSm * (acXzRaw - self._acChXzEma)

        hmdPosF = self._hmdPosF
        if hmdOk:
            if not self._hmdSvfInit:
                self._hmdSvfInit = True
                hmdPosF[0] = phX
                hmdPosF[1] = phY
                hmdPosF[2] = phZ
                hmdPosS1 = self._hmdPosS1
                hmdPosS2 = self._hmdPosS2
                for i in range(6):
                    hmdPosS1[i] = 0.0
                # Steady-state DC initialization avoids false HMD startup velocity transients
                for st in range(2):
                    o = st * 3
                    hmdPosS2[o + 0] = phX
                    hmdPosS2[o + 1] = phY
                    hmdPosS2[o + 2] = phZ
            else:
                self._step_svf4_vec3(
                    phX, phY, phZ, dt, SVF_HMD_FC, self._hmdPosS1, self._hmdPosS2, hmdPosF
                )
        else:
            # Reset HMD SVF and lag ring during outages so (0,0,0) is never filtered into hmdPosF
            self._hmdSvfInit = False
            self._lagPtr = 0
            self._lagCount = 0

        if not hmdOk:
            self._hasHmdMoveAnchor = False
        elif not self._hasHmdMoveAnchor:
            self._hasHmdMoveAnchor = True
            self._hmdAnchorSec = tCur
            self._hmdAnchorX = hmdPosF[0]
            self._hmdAnchorY = hmdPosF[1]
            self._hmdAnchorZ = hmdPosF[2]
            for m in range(9):
                self._hmdAnchorR[m] = float(curRh[m])
        else:
            dtAnchor = tCur - self._hmdAnchorSec
            if dtAnchor >= 0.18:
                dx = hmdPosF[0] - self._hmdAnchorX
                dy = hmdPosF[1] - self._hmdAnchorY
                dz = hmdPosF[2] - self._hmdAnchorZ
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                tr = 0.0
                ancR = self._hmdAnchorR
                for m in range(9):
                    tr += ancR[m] * float(curRh[m])
                angDeg = math.acos(_clamp((tr - 1.0) * 0.5, -1.0, 1.0)) * RAD_TO_DEG
                if dist > 0.002 or angDeg > 0.5:
                    self._lastHmdMoveSec = tCur
                self._hmdAnchorSec = tCur
                self._hmdAnchorX = hmdPosF[0]
                self._hmdAnchorY = hmdPosF[1]
                self._hmdAnchorZ = hmdPosF[2]
                for m in range(9):
                    ancR[m] = float(curRh[m])

        hmdMovingNow = self._hasHmdMoveAnchor and (tCur - self._lastHmdMoveSec) <= 0.60
        acChY = abs(chAccF[1])
        acChMag = math.sqrt(
            chAccF[0] * chAccF[0] + chAccF[1] * chAccF[1] + chAccF[2] * chAccF[2]
        )

        # Angular velocities om_loc, om_w, om_ema, om_hf_deg, edge_diff_deg
        omLoc = self._omLoc
        omW = self._omW
        omMagDeg = self._omMagDeg
        omEma = self._omEma
        omHfDeg = self._omHfDeg
        edgeDiffDeg = self._edgeDiffDeg

        if not self._prevRiValid:
            self._prevRiValid = True
            prevRi[:] = curRi
            for i in range(NUM_SLOTS * 3):
                omLoc[i] = 0.0
                omW[i] = 0.0
                omEma[i] = 0.0
            for k in range(NUM_SLOTS):
                omMagDeg[k] = 0.0
                omHfDeg[k] = 0.0
                edgeDiffDeg[k] = 0.0
        else:
            invDt = 1.0 / dt
            alphaOm = 1.0 - math.exp(-dt / 0.12)
            for k in range(NUM_SLOTS):
                mOff = k * 9
                p0 = prevRi[mOff + 0]
                p1 = prevRi[mOff + 1]
                p2 = prevRi[mOff + 2]
                p3 = prevRi[mOff + 3]
                p4 = prevRi[mOff + 4]
                p5 = prevRi[mOff + 5]
                p6 = prevRi[mOff + 6]
                p7 = prevRi[mOff + 7]
                p8 = prevRi[mOff + 8]

                c0 = curRi[mOff + 0]
                c1 = curRi[mOff + 1]
                c2 = curRi[mOff + 2]
                c3 = curRi[mOff + 3]
                c4 = curRi[mOff + 4]
                c5 = curRi[mOff + 5]
                c6 = curRi[mOff + 6]
                c7 = curRi[mOff + 7]
                c8 = curRi[mOff + 8]

                # dR = prevRi^T @ curRi; skew components only
                dR21 = p2 * c1 + p5 * c4 + p8 * c7
                dR12 = p1 * c2 + p4 * c5 + p7 * c8
                dR02 = p0 * c2 + p3 * c5 + p6 * c8
                dR20 = p2 * c0 + p5 * c3 + p8 * c6
                dR10 = p1 * c0 + p4 * c3 + p7 * c6
                dR01 = p0 * c1 + p3 * c4 + p6 * c7

                wxL = 0.5 * (dR21 - dR12) * invDt
                wyL = 0.5 * (dR02 - dR20) * invDt
                wzL = 0.5 * (dR10 - dR01) * invDt
                vOff = k * 3
                omLoc[vOff + 0] = wxL
                omLoc[vOff + 1] = wyL
                omLoc[vOff + 2] = wzL

                omW[vOff + 0] = p0 * wxL + p1 * wyL + p2 * wzL
                omW[vOff + 1] = p3 * wxL + p4 * wyL + p5 * wzL
                omW[vOff + 2] = p6 * wxL + p7 * wyL + p8 * wzL

                omMagDeg[k] = math.sqrt(wxL * wxL + wyL * wyL + wzL * wzL) * RAD_TO_DEG
                ex = omEma[vOff + 0] + alphaOm * (wxL - omEma[vOff + 0])
                ey = omEma[vOff + 1] + alphaOm * (wyL - omEma[vOff + 1])
                ez = omEma[vOff + 2] + alphaOm * (wzL - omEma[vOff + 2])
                omEma[vOff + 0] = ex
                omEma[vOff + 1] = ey
                omEma[vOff + 2] = ez
                hx = wxL - ex
                hyL = wyL - ey
                hz = wzL - ez
                omHfDeg[k] = math.sqrt(hx * hx + hyL * hyL + hz * hz) * RAD_TO_DEG

            prevRi[:] = curRi

            # Edge angular-velocity jump min-neighbor
            for k in range(NUM_SLOTS):
                edgeDiffDeg[k] = self._compute_min_edge_diff_deg(k, is6T)

        # 0.40 s lagged HMD velocities & yaw rates (only pushed when hmdOk)
        vx = 0.0
        vyH = 0.0
        vz = 0.0
        wHyDeg = 0.0
        wHpDeg = 0.0
        if hmdOk:
            lagCount = self._lagCount
            lagPtr = self._lagPtr
            lagTime = self._lagTime
            if lagCount > 0:
                foundIdx = -1
                for back in range(lagCount):
                    idx = (lagPtr - 1 - back + LAG_CAP) % LAG_CAP
                    dtL = tCur - lagTime[idx]
                    if dtL >= 0.39:
                        if dtL <= 1.0:
                            foundIdx = idx
                        break
                if foundIdx >= 0:
                    dtLag = tCur - lagTime[foundIdx]
                    if dtLag < 1e-3:
                        dtLag = 1e-3
                    vx = (hmdPosF[0] - self._lagPhX[foundIdx]) / dtLag
                    vyH = (hmdPosF[1] - self._lagPhY[foundIdx]) / dtLag
                    vz = (hmdPosF[2] - self._lagPhZ[foundIdx]) / dtLag
                    wHyDeg = _wrap_rad(hy - self._lagHy[foundIdx]) * RAD_TO_DEG / dtLag
                    wHpDeg = _wrap_rad(oy[0] - self._lagOy0[foundIdx]) * RAD_TO_DEG / dtLag
            lagTime[lagPtr] = tCur
            self._lagPhX[lagPtr] = hmdPosF[0]
            self._lagPhY[lagPtr] = hmdPosF[1]
            self._lagPhZ[lagPtr] = hmdPosF[2]
            self._lagHy[lagPtr] = hy
            self._lagOy0[lagPtr] = oy[0]
            self._lagPtr = (lagPtr + 1) % LAG_CAP
            if lagCount < LAG_CAP:
                self._lagCount = lagCount + 1

        spd = math.hypot(vx, vz)
        wdir = math.atan2(-vx, -vz)

        # Per-tracker poke / disturbance / dropout cooldown (individual slot muting)
        pokeCooldownS = self._pokeCooldownS
        k9CouplingActive = self._k9CouplingActive
        k9SlotDisturbed9 = self._k9SlotDisturbed9
        for k in range(NUM_SLOTS):
            if is6T and k == SLOT_WAIST:
                pokeCooldownS[k] = 0.0
                continue
            limOm = 175.0 if k < 3 else 520.0
            limEdge = 60.0 if k < 3 else 550.0
            limHf = 30.0 if k < 3 else 350.0
            disturbedK = k9CouplingActive and k9SlotDisturbed9[k]
            if (
                (not tkOk[k])
                or disturbedK
                or omMagDeg[k] > limOm
                or edgeDiffDeg[k] > limEdge
                or omHfDeg[k] > limHf
            ):
                pokeCooldownS[k] = 0.6
            elif pokeCooldownS[k] > 0.0:
                nv = pokeCooldownS[k] - dt
                pokeCooldownS[k] = nv if nv > 0.0 else 0.0

        # Strict upright standing height EMA
        coreTrackersOk = True
        minRyAll = 1.0
        maxOmAll = 0.0
        for k in range(NUM_SLOTS):
            if is6T and k == SLOT_WAIST:
                continue
            if not tkOk[k]:
                coreTrackersOk = False
                break
            if ry[k] < minRyAll:
                minRyAll = ry[k]
            if omMagDeg[k] > maxOmAll:
                maxOmAll = omMagDeg[k]

        allOk = hmdOk and (self._resetCooldownS <= 0.0) and coreTrackersOk
        if allOk and minRyAll > 0.86 and maxOmAll < 60.0:
            if not self._hasStandY:
                if (
                    math.isfinite(phY)
                    and (phX * phX + phY * phY + phZ * phZ > 1e-6)
                    and (phY > 0.25 or hmdMovingNow)
                ):
                    self._yStandEma = phY
                    self._hasStandY = True
                    self._standInitSamples = 1
                    self._lastUprightSec = tCur
            elif phY >= self._yStandEma - 0.18 * self._expectedBodyHeightM:
                if not self._ahOffHead:
                    self._lastUprightSec = tCur
                if self._standInitSamples < 5 or (hmdMovingNow and not self._ahOffHead):
                    tauY = 5.0 if phY > self._yStandEma else 30.0
                    alphaY = 1.0 - math.exp(-dt / tauY)
                    self._yStandEma += alphaY * (phY - self._yStandEma)
                    if self._standInitSamples < 1000:
                        self._standInitSamples += 1

        # Sustained step-shift re-anchor (mid-session playspace floor jump)
        if (
            self._hasStandY
            and abs(phY - self._yStandEma) > 0.18 * self._expectedBodyHeightM
        ):
            strictUpright = (
                coreTrackersOk
                and ry[SLOT_HIP] > 0.88
                and ry[SLOT_CHEST] > 0.88
                and ry[SLOT_L_TH] > 0.85
                and ry[SLOT_R_TH] > 0.85
                and ry[SLOT_L_SH] > 0.78
                and ry[SLOT_R_SH] > 0.78
            )
            veryUpright = (
                coreTrackersOk
                and ry[SLOT_HIP] > 0.90
                and ry[SLOT_CHEST] > 0.90
                and (is6T or ry[SLOT_WAIST] > 0.90)
                and ry[SLOT_L_TH] > 0.90
                and ry[SLOT_R_TH] > 0.90
                and ry[SLOT_L_SH] > 0.85
                and ry[SLOT_R_SH] > 0.85
                and maxOmAll < 60.0
            )
            phyOk = math.isfinite(phY) and (phX * phX + phY * phY + phZ * phZ > 1e-6)
            if (
                (not strictUpright)
                or self._ahOffHead
                or (not hmdOk)
                or self._resetCooldownS > 0.0
                or (not phyOk)
            ):
                self._yStepDwellS = 0.0
                self._yStepFrozenS = 0.0
                self._yStepSumY = 0.0
                self._yStepCount = 0
            elif not hmdMovingNow:
                self._yStepFrozenS += dt
                if self._yStepFrozenS > 1.0:
                    self._yStepDwellS = 0.0
                    self._yStepFrozenS = 0.0
                    self._yStepSumY = 0.0
                    self._yStepCount = 0
            else:
                self._yStepFrozenS = 0.0
                if veryUpright:
                    if self._yStepCount > 0:
                        yStepMean = self._yStepSumY / self._yStepCount
                        if abs(phY - yStepMean) <= 0.12:
                            self._yStepSumY += phY
                            self._yStepCount += 1
                            self._yStepDwellS += dt
                        else:
                            self._yStepSumY = phY
                            self._yStepCount = 1
                            self._yStepDwellS = dt
                    else:
                        self._yStepSumY = phY
                        self._yStepCount = 1
                        self._yStepDwellS = dt
                    if self._yStepDwellS >= 2.5 and self._yStepCount > 0:
                        self._yStandEma = self._yStepSumY / self._yStepCount
                        if self._standInitSamples < 10:
                            self._standInitSamples = 10
                        self._lastUprightSec = tCur
                        self._yStepDwellS = 0.0
                        self._yStepFrozenS = 0.0
                        self._yStepSumY = 0.0
                        self._yStepCount = 0
        else:
            self._yStepDwellS = 0.0
            self._yStepFrozenS = 0.0
            self._yStepSumY = 0.0
            self._yStepCount = 0

        hRatio = (
            1.0 - (self._yStandEma - phY) / self._expectedBodyHeightM
            if self._hasStandY
            else 0.0
        )
        recentlyUpright = (tCur - self._lastUprightSec) <= 5.0

        minRyTorsoTh = 1.0
        for k in range(5):
            if is6T and k == SLOT_WAIST:
                continue
            if ry[k] < minRyTorsoTh:
                minRyTorsoTh = ry[k]

        if (
            hmdOk
            and self._hasStandY
            and hRatio >= 0.55
            and ry[SLOT_L_SH] > 0.70
            and ry[SLOT_R_SH] > 0.70
            and (spd > 0.25 or minRyTorsoTh < COS_16)
        ):
            self._activeStandingSec += dt

        # --- ZONE 1A: Strict Torso Forward Bend (HMD <-> CHEST <-> WAIST <-> HIP) ---
        whAbs = abs(wHyDeg)
        whpAbs = abs(wHpDeg)
        shUpright = (
            tkOk[SLOT_L_SH]
            and tkOk[SLOT_R_SH]
            and ry[SLOT_L_SH] > 0.84
            and ry[SLOT_R_SH] > 0.84
        )
        thNotSeated = (
            tkOk[SLOT_L_TH]
            and tkOk[SLOT_R_TH]
            and ry[SLOT_L_TH] > 0.45
            and ry[SLOT_R_TH] > 0.45
        )
        aPtr = self._aPtr
        self._aTime[aPtr] = tCur
        aSlotBase = aPtr * 3
        aValid = self._aValid
        aValid[aSlotBase + 0] = False
        aValid[aSlotBase + 1] = False
        aValid[aSlotBase + 2] = False

        ahAppliedYawDeg9 = self._ahAppliedYawDeg9
        torsoOk = (
            hmdOk
            and self._hasStandY
            and recentlyUpright
            and shUpright
            and thNotSeated
            and (self._k9LyingProb < 0.15)
            and (self._resetCooldownS <= 0.0)
            and (whAbs <= 30.0)
            and (whpAbs <= 35.0)
            and (0.52 <= hRatio <= 0.87)
            and tkOk[SLOT_HIP]
            and tkOk[SLOT_CHEST]
        )
        strictBent = (
            (ry[SLOT_HIP] < COS_HIP_BEND)
            and (is6T or (tkOk[SLOT_WAIST] and ry[SLOT_WAIST] < COS_WA))
            and (ry[SLOT_CHEST] < COS_CH)
        )
        if torsoOk and strictBent:
            azCh = _wrap_rad(
                math.atan2(-uxW[SLOT_CHEST], -uzW[SLOT_CHEST])
                + ahAppliedYawDeg9[SLOT_CHEST] * DEG_TO_RAD
            )
            azHp = _wrap_rad(
                math.atan2(-uxW[SLOT_HIP], -uzW[SLOT_HIP])
                + ahAppliedYawDeg9[SLOT_HIP] * DEG_TO_RAD
            )
            chHpAligned = abs(_wrap_rad(azCh - azHp) * RAD_TO_DEG) <= 12.0
            chHmdAligned = abs(_wrap_rad(azCh - hy) * RAD_TO_DEG) <= 12.0
            hpHmdAligned = abs(_wrap_rad(azHp - hy) * RAD_TO_DEG) <= 12.0
            if chHpAligned and chHmdAligned and hpHmdAligned:
                aVx = self._aVx
                aVz = self._aVz
                aSin = self._aSin
                for k in range(3):
                    if (is6T and k == SLOT_WAIST) or slotOptical[k] or (not slotAccelTrusted[k]):
                        continue
                    if k == SLOT_HIP:
                        thresh = COS_HIP_BEND
                    elif k == SLOT_WAIST:
                        thresh = COS_WA
                    else:
                        thresh = COS_CH
                    azLimDeg = 20.0 if k == SLOT_WAIST else 12.0
                    if (
                        tkOk[k]
                        and pokeCooldownS[k] <= 0.0
                        and omMagDeg[k] <= 150.0
                        and edgeDiffDeg[k] <= 55.0
                    ):
                        ryk = ry[k]
                        if ryk > COS_82 and ryk < thresh:
                            azK = _wrap_rad(
                                math.atan2(-uxW[k], -uzW[k])
                                + ahAppliedYawDeg9[k] * DEG_TO_RAD
                            )
                            if abs(_wrap_rad(azK - hy) * RAD_TO_DEG) <= azLimDeg:
                                idx = aSlotBase + k
                                aVx[idx] = vOwnX[k]
                                aVz[idx] = vOwnZ[k]
                                s2 = 1.0 - ryk * ryk
                                aSin[idx] = math.sqrt(s2 if s2 > 1e-4 else 1e-4)
                                aValid[idx] = True

        latestAPtr = aPtr
        self._aPtr = (aPtr + 1) % WIN_A_CAP
        if self._aCount < WIN_A_CAP:
            self._aCount += 1

        # --- ZONE 1B: Coupled Continuous Walking Torso Alignment (HIP, WAIST, CHEST) ---
        dwFwd = abs(_wrap_rad(wdir - hy) * RAD_TO_DEG)
        dwBwd = abs(_wrap_rad(wdir - (hy + math.pi)) * RAD_TO_DEG)
        dwWalkMin = dwFwd if dwFwd < dwBwd else dwBwd
        walkTorsoBase = (
            hmdOk
            and self._hasStandY
            and (self._resetCooldownS <= 0.0)
            and (self._k9LyingProb < 0.15)
            and (not self._ahPausedPosture)
            and (not self._ahSidewaysGaze)
            and (hRatio >= 0.82)
            and (vyH >= -0.15)
            and (vyH <= 0.20)
            and (spd >= TORSO_WALK_SPD_MIN)
            and (dwWalkMin <= TORSO_WALK_DIR_MAX_DEG)
            and (whAbs <= TORSO_WALK_HEAD_RATE_MAX_DEG_S)
            and (whpAbs <= TORSO_WALK_HIP_RATE_MAX_DEG_S)
            and tkOk[SLOT_HIP]
            and tkOk[SLOT_CHEST]
            and (is6T or tkOk[SLOT_WAIST])
            and (ry[SLOT_HIP] >= 0.86)
            and (ry[SLOT_CHEST] >= 0.86)
            and (is6T or ry[SLOT_WAIST] >= 0.86)
        )
        if walkTorsoBase:
            self._walkTorsoStreak += dt
        else:
            ws = self._walkTorsoStreak - 2.0 * dt
            self._walkTorsoStreak = ws if ws > 0.0 else 0.0

        twPtr = self._twPtr
        self._twTime[twPtr] = tCur
        self._twDt[twPtr] = dt
        twSlotBase = twPtr * 3
        twValid = self._twValid
        twRes = self._twRes
        ahSvfObsDeg9 = self._ahSvfObsDeg9
        ahSvfNodeInfo9 = self._ahSvfNodeInfo9
        for k in range(3):
            if (is6T and k == SLOT_WAIST) or slotOptical[k] or (not slotAccelTrusted[k]):
                twValid[twSlotBase + k] = False
                continue
            minInfo = 0.5 * IK_MIN_EDGE_INFO if k == SLOT_CHEST else IK_MIN_EDGE_INFO
            svfSettled = (
                self._ahCouplingActive
                and self._ahCalLocked
                and self._ahSvfBandOk
                and (ahSvfNodeInfo9[k] >= minInfo)
                and (
                    abs(_wrap_deg(ahSvfObsDeg9[k] - ahAppliedYawDeg9[k]))
                    <= TORSO_WALK_SVF_GAP_MAX_DEG
                )
            )
            if (
                walkTorsoBase
                and self._walkTorsoStreak >= TORSO_WALK_STREAK_MIN_S
                and pokeCooldownS[k] <= 0.0
                and svfSettled
            ):
                resApp = _wrap_rad(oy[k] + ahAppliedYawDeg9[k] * DEG_TO_RAD - hy)
                resSvf = _wrap_rad(oy[k] + ahSvfObsDeg9[k] * DEG_TO_RAD - hy)
                if (
                    abs(resApp) <= 35.0 * DEG_TO_RAD
                    and abs(resSvf) <= 35.0 * DEG_TO_RAD
                ):
                    # Conservative common-sign magnitude between post-applied and post-SVF residuals
                    # so sub-ramp (< 3.5 deg) world gyro drift never leaks into mounting.
                    if resApp * resSvf > 0.0:
                        aApp = abs(resApp)
                        aSvf = abs(resSvf)
                        mag = aApp if aApp < aSvf else aSvf
                        twRes[twSlotBase + k] = mag if resApp >= 0.0 else -mag
                    else:
                        twRes[twSlotBase + k] = 0.0
                    twValid[twSlotBase + k] = True
                else:
                    twValid[twSlotBase + k] = False
            else:
                twValid[twSlotBase + k] = False

        latestTwPtr = twPtr
        self._twPtr = (twPtr + 1) % WIN_TW_CAP
        if self._twCount < WIN_TW_CAP:
            self._twCount += 1

        # --- ZONES 2 & 3: Decoupled Normal Indoor Walk Leg Pairs ---
        dwHy = dwFwd
        svfBand = (
            (0.12 <= self._acChXzEma <= 1.35)
            and (acChY <= 2.8)
            and (acChMag <= 3.5)
        )
        sharedWalkOk = (
            hmdOk
            and self._hasStandY
            and (self._resetCooldownS <= 0.0)
            and (self._k9LyingProb < 0.15)
            and (not self._ahPausedPosture)
            and (hRatio >= 0.80)
            and (-0.12 <= vyH <= 0.20)
            and svfBand
            and tkOk[SLOT_HIP]
            and tkOk[SLOT_CHEST]
            and (ry[SLOT_HIP] >= 0.82)
            and (ry[SLOT_CHEST] >= 0.80)
            and (spd >= SPD_MIN)
            and (dwHy <= 16.0)
            and (whAbs <= 24.0)
            and (whpAbs <= WHP_MAX_DEG_S)
        )

        bPtr = self._bPtr
        self._bTime[bPtr] = tCur
        self._bDt[bPtr] = dt
        bSlotBase = bPtr * 4
        bSignBase = bPtr * 2
        bValid = self._bValid
        bVownX = self._bVownX
        bVownZ = self._bVownZ
        bLocXx = self._bLocXx
        bLocXz = self._bLocXz
        bLocZz = self._bLocZz
        bLocYy = self._bLocYy
        bWxx = self._bWxx
        bWxz = self._bWxz
        bWzz = self._bWzz
        bOmxSign = self._bOmxSign
        walkStreakZone = self._walkStreakZone
        spdMinDecay = SPD_MIN - 0.12
        if spdMinDecay < 0.35:
            spdMinDecay = 0.35

        for zIdx in range(2):
            thK = SLOT_L_TH if zIdx == 0 else SLOT_R_TH
            shK = SLOT_L_SH if zIdx == 0 else SLOT_R_SH
            bTh = zIdx
            bSh = zIdx + 2

            thOkStep = (
                sharedWalkOk
                and tkOk[thK]
                and (pokeCooldownS[thK] <= 0.0)
                and (ry[thK] >= 0.58)
            )
            if thOkStep:
                walkStreakZone[zIdx] += dt
            elif whAbs <= 26.0 and dwHy <= 18.0 and spd >= spdMinDecay:
                ws = walkStreakZone[zIdx] - 2.0 * dt
                walkStreakZone[zIdx] = ws if ws > 0.0 else 0.0
            else:
                walkStreakZone[zIdx] = 0.0
                bValid[bSlotBase + bTh] = False
                bValid[bSlotBase + bSh] = False

            bOmxSign[bSignBase + zIdx] = omLoc[thK * 3 + 0] if thOkStep else 0.0
            for pairIdx in range(2):
                k = thK if pairIdx == 0 else shK
                bIdx = bTh if pairIdx == 0 else bSh
                legClean = (
                    thOkStep
                    and tkOk[k]
                    and (not slotOptical[k])
                    and slotAccelTrusted[k]
                    and (pokeCooldownS[k] <= 0.0)
                    and (pairIdx == 0 or ry[k] >= 0.65)
                )
                idx = bSlotBase + bIdx
                if legClean:
                    bVownX[idx] = vOwnX[k]
                    bVownZ[idx] = vOwnZ[k]
                    vOff = k * 3
                    wx = omLoc[vOff + 0]
                    wyL = omLoc[vOff + 1]
                    wz = omLoc[vOff + 2]
                    bLocXx[idx] = wx * wx
                    bLocXz[idx] = wx * wz
                    bLocZz[idx] = wz * wz
                    bLocYy[idx] = wyL * wyL
                    wwx = omW[vOff + 0]
                    wwz = omW[vOff + 2]
                    bWxx[idx] = wwx * wwx
                    bWxz[idx] = wwx * wwz
                    bWzz[idx] = wwz * wwz
                    bValid[idx] = True
                else:
                    bValid[idx] = False

        self._bPtr = (bPtr + 1) % WIN_B_CAP
        if self._bCount < WIN_B_CAP:
            self._bCount += 1

        walkTorsoActive = walkTorsoBase and (
            self._walkTorsoStreak >= TORSO_WALK_STREAK_MIN_S
        )
        lastSlotMountActive = self._lastSlotMountActive
        for k in range(3):
            lastSlotMountActive[k] = (
                not (is6T and k == SLOT_WAIST)
                and (not slotOptical[k])
                and slotAccelTrusted[k]
                and (
                    aValid[aSlotBase + k]
                    or twValid[twSlotBase + k]
                    or (walkTorsoActive and pokeCooldownS[k] <= 0.0)
                )
            )
        for bIdx in range(4):
            lastSlotMountActive[3 + bIdx] = bValid[bSlotBase + bIdx]

        anyAccepted = False
        for k in range(3):
            if aValid[aSlotBase + k] or twValid[twSlotBase + k]:
                anyAccepted = True
                break
        if not anyAccepted:
            for bIdx in range(4):
                if bValid[bSlotBase + bIdx]:
                    anyAccepted = True
                    break
        if anyAccepted:
            self._acceptedSec += dt

        self._tickDt += dt
        if self._tickDt >= DT_UPDATE_S - 1e-6:
            dtUpd = self._tickDt
            self._tickDt = 0.0
            self._run_window_update(tCur, dtUpd, latestAPtr, latestTwPtr, wdir, is6T)

    # ------------------------------------------------------------------
    # Window update (OnlineMountingEstimator.kt:1460-1810)
    # ------------------------------------------------------------------

    def _is_spine_solved_for_slot(self, k: int, is6T: bool) -> bool:
        if not self._strapCouplingActive:
            return True
        s = self._strapEdgeSolved9
        if is6T:
            return s[IK_EDGE_HIP_CHEST_DIRECT]
        if k == SLOT_HIP:
            return s[0] or s[IK_EDGE_HIP_CHEST_DIRECT]
        if k == SLOT_WAIST:
            return s[0] and s[1]
        return s[1] or s[IK_EDGE_HIP_CHEST_DIRECT]

    def _run_window_update(
        self,
        tCur: float,
        dtUpd: float,
        latestAPtr: int,
        latestTwPtr: int,
        wdir: float,
        is6T: bool,
    ) -> None:
        bObsValid = self._bObsValid
        bObsVal = self._bObsVal
        bObsSig = self._bObsSig
        zoneWorldAngValid = self._zoneWorldAngValid
        zoneWorldAng = self._zoneWorldAng
        for k in range(NUM_SLOTS):
            bObsValid[k] = False
            zoneWorldAngValid[k] = False

        bCount = self._bCount
        bPtr = self._bPtr
        bTime = self._bTime
        bDt = self._bDt
        bValid = self._bValid
        bOmxSign = self._bOmxSign
        bLocXx = self._bLocXx
        bLocXz = self._bLocXz
        bLocZz = self._bLocZz
        bLocYy = self._bLocYy
        bVownX = self._bVownX
        bVownZ = self._bVownZ
        bWxx = self._bWxx
        bWxz = self._bWxz
        bWzz = self._bWzz
        svdOut4 = self._svdOut4
        pokeCooldownS = self._pokeCooldownS

        for zIdx in range(2):
            thK = SLOT_L_TH if zIdx == 0 else SLOT_R_TH
            shK = SLOT_L_SH if zIdx == 0 else SLOT_R_SH
            bTh = zIdx
            bSh = zIdx + 2

            nTh = 0
            durTh = 0.0
            for ageIdx in range(bCount):
                slot = (bPtr - 1 - ageIdx + WIN_B_CAP) % WIN_B_CAP
                if tCur - bTime[slot] > WIN_B_HORIZON_S:
                    break
                if bValid[slot * 4 + bTh]:
                    nTh += 1
                    durTh += bDt[slot]
            if (
                self._walkStreakZone[zIdx] < WALK_STREAK_LEG_MIN_S
                or durTh < LEG_MIN_DUR_S
                or nTh < LEG_MIN_SAMPLES
            ):
                continue

            # Count sagittal velocity sign reversals in chronological order
            reversals = 0
            nonzeroCnt = 0
            prevSign = 0
            for step in range(bCount - 1, -1, -1):
                slot = (bPtr - 1 - step + WIN_B_CAP) % WIN_B_CAP
                if tCur - bTime[slot] > WIN_B_HORIZON_S:
                    continue
                v = bOmxSign[slot * 2 + zIdx]
                if abs(v) >= 0.35:
                    sgn = 1 if v > 0.0 else -1
                    if nonzeroCnt > 0 and sgn != prevSign:
                        reversals += 1
                    prevSign = sgn
                    nonzeroCnt += 1
            if nonzeroCnt < 3 or reversals < 1:
                continue

            for pairIdx in range(2):
                k = thK if pairIdx == 0 else shK
                bIdx = bTh if pairIdx == 0 else bSh
                if pokeCooldownS[k] > 0.0:
                    continue

                nv = 0
                durV = 0.0
                sumXx = 0.0
                sumXz = 0.0
                sumZz = 0.0
                sumYy = 0.0
                sumVx = 0.0
                sumVz = 0.0
                sumWxx = 0.0
                sumWxz = 0.0
                sumWzz = 0.0
                for ageIdx in range(bCount):
                    slot = (bPtr - 1 - ageIdx + WIN_B_CAP) % WIN_B_CAP
                    if tCur - bTime[slot] > WIN_B_HORIZON_S:
                        break
                    idx = slot * 4 + bIdx
                    if not bValid[idx]:
                        continue
                    nv += 1
                    durV += bDt[slot]
                    sumXx += bLocXx[idx]
                    sumXz += bLocXz[idx]
                    sumZz += bLocZz[idx]
                    sumYy += bLocYy[idx]
                    sumVx += bVownX[idx]
                    sumVz += bVownZ[idx]
                    sumWxx += bWxx[idx]
                    sumWxz += bWxz[idx]
                    sumWzz += bWzz[idx]
                if durV < LEG_MIN_DUR_S or nv < LEG_MIN_SAMPLES:
                    continue

                invN = 1.0 / nv
                self._svd_2x2_axis(sumXx * invN, sumXz * invN, sumZz * invN, svdOut4)
                vxP = svdOut4[0]
                vzP = svdOut4[1]
                planOm = svdOut4[2]
                l1Om = svdOut4[3]
                if vxP < 0.0:
                    vxP = -vxP
                    vzP = -vzP
                l1Sqrt = math.sqrt(l1Om if l1Om > 0.0 else 0.0)
                minL1 = L1_TH_MIN if k == thK else L1_SH_MIN
                yyMean = sumYy * invN
                wyRat = math.sqrt(yyMean if yyMean > 0.0 else 0.0) / (
                    l1Sqrt if l1Sqrt > 1e-6 else 1e-6
                )
                maxWy = 1.35 if k == thK else 0.55
                if planOm < PLAN_OM_MIN or l1Sqrt < minL1 or wyRat > maxWy:
                    continue
                angOm = math.atan2(vzP, vxP)

                meanVx = sumVx * invN
                meanVz = sumVz * invN
                vSxx = 0.0
                vSxz = 0.0
                vSzz = 0.0
                for ageIdx in range(bCount):
                    slot = (bPtr - 1 - ageIdx + WIN_B_CAP) % WIN_B_CAP
                    if tCur - bTime[slot] > WIN_B_HORIZON_S:
                        break
                    idx = slot * 4 + bIdx
                    if not bValid[idx]:
                        continue
                    dx = bVownX[idx] - meanVx
                    dz = bVownZ[idx] - meanVz
                    vSxx += dx * dx
                    vSxz += dx * dz
                    vSzz += dz * dz
                self._svd_2x2_axis(vSxx, vSxz, vSzz, svdOut4)
                ux = svdOut4[0]
                uz = svdOut4[1]
                planV = svdOut4[2]
                cOm = math.sin(angOm)
                sOm = -math.cos(angOm)
                if ux * cOm + uz * sOm < 0.0:
                    ux = -ux
                    uz = -uz
                if planV < 2.2:
                    continue
                angVown = math.atan2(ux, -uz)
                if abs(_wrap_rad(angVown - angOm) * RAD_TO_DEG) > 12.0:
                    continue

                mRawLeg = _wrap_rad(0.70 * angOm + 0.30 * angVown)
                if abs(mRawLeg) > 40.0 * DEG_TO_RAD:
                    continue

                self._svd_2x2_axis(sumWxx * invN, sumWxz * invN, sumWzz * invN, svdOut4)
                wvx = svdOut4[0]
                wvz = svdOut4[1]
                rx = math.cos(wdir)
                rz = -math.sin(wdir)
                if wvx * rx + wvz * rz < 0.0:
                    wvx = -wvx
                    wvz = -wvz
                zoneWorldAng[k] = math.atan2(wvz, wvx)
                zoneWorldAngValid[k] = True

                dbUse = DB_TH_DEG if k == thK else DB_SH_DEG
                mEff = self._ramp_deadband_rad(mRawLeg, dbUse, DEADBAND_RAMP_DEG)
                planSq = planOm * planOm
                planCap = planSq if planSq < 25.0 else 25.0
                sigB = (3.8 * DEG_TO_RAD) * math.sqrt(6.0 / planCap)
                bObsVal[k] = mEff
                bObsSig[k] = sigB
                bObsValid[k] = True

            if bObsValid[shK]:
                if (
                    (not zoneWorldAngValid[thK])
                    or (not zoneWorldAngValid[shK])
                    or abs(_wrap_rad(zoneWorldAng[shK] - zoneWorldAng[thK]) * RAD_TO_DEG)
                    > D_SWING_MAX_DEG
                ):
                    bObsValid[shK] = False

        # Per-slot Kalman + robust Cauchy + gentle slew update
        slotOptical = self._slotOptical
        slotAccelTrusted = self._slotAccelTrusted
        mEst = self._mEst
        stateVar = self._stateVar
        mOnlineHat = self._mOnlineHat
        mHat = self._mHat
        evidenceS = self._evidenceS
        slipAccumS = self._slipAccumS
        slipDir = self._slipDir
        slipActive = self._slipActive
        bgMountHasApplied = self._bgMountHasApplied
        aValid = self._aValid
        aTime = self._aTime
        aVx = self._aVx
        aVz = self._aVz
        aSin = self._aSin
        aCount = self._aCount
        aPtr = self._aPtr
        twValid = self._twValid
        twTime = self._twTime
        twDt = self._twDt
        twRes = self._twRes
        twSortBuf = self._twSortBuf
        twCount = self._twCount
        twPtr = self._twPtr

        for k in range(NUM_SLOTS):
            if is6T and k == SLOT_WAIST:
                continue
            if slotOptical[k]:
                mEst[k] = 0.0
                mOnlineHat[k] = 0.0
                mHat[k] = 0.0
                evidenceS[k] = 0.0
                self._cachedMountRad[k] = _NAN
                continue
            if not slotAccelTrusted[k]:
                continue

            hasObs = False
            mObs = 0.0
            sigRad = 0.0
            anyAForK = False
            slewDegS = NORMAL_SLEW_DEG_S
            minEvReq = LEG_MIN_EV_S

            if k < 3:
                if aValid[latestAPtr * 3 + k]:
                    nA = 0
                    sxx = 0.0
                    sxz = 0.0
                    szz = 0.0
                    sumX = 0.0
                    sumZ = 0.0
                    sumSin = 0.0
                    for ageIdx in range(aCount):
                        slot = (aPtr - 1 - ageIdx + WIN_A_CAP) % WIN_A_CAP
                        if tCur - aTime[slot] > WIN_A_HORIZON_S:
                            break
                        idx = slot * 3 + k
                        if not aValid[idx]:
                            continue
                        anyAForK = True
                        ax = aVx[idx]
                        az = aVz[idx]
                        nA += 1
                        sxx += ax * ax
                        sxz += ax * az
                        szz += az * az
                        sumX += ax
                        sumZ += az
                        sumSin += aSin[idx]
                    if nA >= 4:
                        self._svd_2x2_axis(sxx, sxz, szz, svdOut4)
                        vxA = svdOut4[0]
                        vzA = svdOut4[1]
                        planA = svdOut4[2]
                        mxA = sumX / nA
                        mzA = sumZ / nA
                        if mxA * vxA + mzA * vzA < 0.0:
                            vxA = -vxA
                            vzA = -vzA
                        if planA >= 2.5 and math.hypot(mxA, mzA) >= 0.20:
                            mA = math.atan2(vxA, -vzA)
                            if abs(mA) <= 40.0 * DEG_TO_RAD:
                                meanSin = sumSin / nA
                                baseSigDeg = 2.0 if meanSin >= 0.5 else 3.0
                                sigRad = (baseSigDeg * DEG_TO_RAD) / (
                                    meanSin if meanSin > 0.40 else 0.40
                                )
                                mObs = mA
                                hasObs = True
                                slewDegS = NORMAL_SLEW_DEG_S
                                minEvReq = TORSO_MIN_EV_S
                elif twValid[latestTwPtr * 3 + k]:
                    nTw = 0
                    durTw = 0.0
                    for ageIdx in range(twCount):
                        slot = (twPtr - 1 - ageIdx + WIN_TW_CAP) % WIN_TW_CAP
                        if tCur - twTime[slot] > WIN_TW_HORIZON_S:
                            break
                        idx = slot * 3 + k
                        if not twValid[idx]:
                            continue
                        twSortBuf[nTw] = twRes[idx]
                        nTw += 1
                        durTw += twDt[slot]
                    if nTw >= TORSO_WALK_MIN_SAMPLES and durTw >= TORSO_WALK_MIN_DUR_S:
                        # Kotlin Arrays.sort(twSortBuf, 0, nTw) -> CPython Timsort on prefix
                        sortedTw = sorted(twSortBuf[:nTw])
                        twSortBuf[:nTw] = sortedTw
                        med = sortedTw[nTw // 2]
                        q25 = sortedTw[nTw // 4]
                        q75 = sortedTw[(3 * nTw) // 4]
                        iqrDeg = (q75 - q25) * RAD_TO_DEG
                        if (
                            iqrDeg <= TORSO_WALK_IQR_MAX_DEG
                            and abs(med) <= 32.0 * DEG_TO_RAD
                        ):
                            mObs = self._ramp_deadband_rad(
                                med, TORSO_WALK_DEADBAND_DEG, TORSO_WALK_DEADBAND_RAMP_DEG
                            )
                            sigRad = (3.2 + 0.4 * iqrDeg) * DEG_TO_RAD
                            hasObs = True
                            slewDegS = (
                                TORSO_WALK_SLEW_DEG_S
                                if self._is_spine_solved_for_slot(k, is6T)
                                else 1.0
                            )
                            minEvReq = TORSO_WALK_MIN_EV_S
            elif bObsValid[k]:
                mObs = bObsVal[k]
                sigRad = bObsSig[k]
                hasObs = True
                slewDegS = NORMAL_SLEW_DEG_S
                minEvReq = LEG_MIN_EV_S

            if not hasObs:
                sa = slipAccumS[k] - 0.5 * dtUpd
                slipAccumS[k] = sa if sa > 0.0 else 0.0
                if (
                    slipActive[k]
                    and abs(_wrap_rad(mEst[k] - mOnlineHat[k])) < 1.5 * DEG_TO_RAD
                ):
                    slipActive[k] = False
                continue

            innov = _wrap_rad(mObs - mEst[k])
            if abs(innov) > 6.0 * DEG_TO_RAD and evidenceS[k] >= 1.0:
                sgn = 1.0 if innov > 0.0 else -1.0
                if sgn * slipDir[k] >= 0.0:
                    slipAccumS[k] += dtUpd
                else:
                    slipAccumS[k] = dtUpd
                slipDir[k] = sgn
                if slipAccumS[k] >= 1.8:
                    slipActive[k] = True
                    if stateVar[k] < SLIP_VAR:
                        stateVar[k] = SLIP_VAR
            else:
                sa = slipAccumS[k] - dtUpd
                slipAccumS[k] = sa if sa > 0.0 else 0.0

            rScale = (35.0 if slipActive[k] else 10.0) * DEG_TO_RAD
            ratio = innov / rScale
            rob = 1.0 / (1.0 + ratio * ratio)
            rVar = (sigRad * sigRad) / (rob if rob > 0.05 else 0.05)
            qProc = (0.6 * DEG_TO_RAD) * (0.6 * DEG_TO_RAD) * dtUpd
            pPred = stateVar[k] + qProc
            kGain = pPred / (pPred + rVar)
            mEst[k] = _clamp(
                _wrap_rad(mEst[k] + kGain * innov), -MAX_OFFSET_RAD, MAX_OFFSET_RAD
            )
            stateVar[k] = (1.0 - kGain) * pPred
            evidenceS[k] += dtUpd

            minEv = TORSO_MIN_EV_S if (k < 3 and anyAForK) else minEvReq
            if evidenceS[k] >= minEv:
                if slipActive[k]:
                    rateDeg = slewDegS if slewDegS > SLIP_SLEW_DEG_S else SLIP_SLEW_DEG_S
                else:
                    rateDeg = slewDegS
                stepLim = (rateDeg * DEG_TO_RAD) * dtUpd
                errS = _wrap_rad(mEst[k] - mOnlineHat[k])
                if abs(errS) <= stepLim:
                    nextHat = mEst[k]
                else:
                    nextHat = mOnlineHat[k] + stepLim * (1.0 if errS > 0.0 else -1.0)
                mOnlineHat[k] = _clamp(nextHat, -MAX_OFFSET_RAD, MAX_OFFSET_RAD)
                if not bgMountHasApplied[k]:
                    mHat[k] = mOnlineHat[k]
                if (
                    slipActive[k]
                    and abs(_wrap_rad(mEst[k] - mOnlineHat[k])) < 1.5 * DEG_TO_RAD
                ):
                    slipActive[k] = False
                    slipAccumS[k] = 0.0

        cb = self._persistCallback
        if cb is not None and (tCur - self._lastPersistSec) >= PERSIST_MIN_INTERVAL_S:
            maxDelta = 0.0
            maxCur = 0.0
            snapBuf = self._persistSnapshotBuf
            lastPersisted = self._lastPersistedDeg
            for k in range(NUM_SLOTS):
                deg = mHat[k] * RAD_TO_DEG
                snapBuf[k] = deg
                d = abs(deg - lastPersisted[k])
                if d > maxDelta:
                    maxDelta = d
                a = abs(deg)
                if a > maxCur:
                    maxCur = a
            if maxCur >= PERSIST_MIN_DELTA_DEG and maxDelta >= PERSIST_MIN_DELTA_DEG:
                lastPersisted[:] = snapBuf
                self._lastPersistSec = tCur
                cb(snapBuf)

    # ------------------------------------------------------------------
    # BackgroundReference mounting fusion (OnlineMountingEstimator.kt:1812-1910)
    # ------------------------------------------------------------------

    def clearBackgroundState(self) -> None:
        """Clear background mounting fusion state, reverting ``mHat`` to causal ``mOnlineHat``."""
        with self._lock:
            self._hasBgMountActive = False
            for k in range(NUM_SLOTS):
                self._lastSlotMountActive[k] = False
                self._bgMountHasApplied[k] = False
                self._mHat[k] = self._mOnlineHat[k]
                self._cachedMountRad[k] = _NAN

    def setBgActiveGateForTest(
        self,
        active7: Sequence[bool],
        pausedPosture: bool = False,
        lyingProb: float = 0.0,
        offHead: bool = False,
    ) -> None:
        """Internal test hook mirroring ``OnlineMountingEstimator.setBgActiveGateForTest``."""
        with self._lock:
            n = len(active7)
            for k in range(NUM_SLOTS):
                self._lastSlotMountActive[k] = (k < n) and bool(active7[k])
            self._ahPausedPosture = bool(pausedPosture)
            self._k9LyingProb = float(lyingProb)
            self._ahOffHead = bool(offHead)

    def applyBackgroundMountEstimate(
        self,
        bgRes: Optional[Any],
        dtS: float,
        gateOnActiveMotion: bool = False,
    ) -> bool:
        """Circular Fisher fusion of duck-typed ``BackgroundReferenceResult`` mounting offsets.

        Accepts any object providing ``.valid``, ``.mountEpoch``, ``.mountFisher``,
        and ``.mBgDeg`` (length >= 7). Guarantees ``0.000 deg`` pull whenever
        ``mountFisher[k] <= 0.0``, ``mountEpoch`` mismatches, or (when
        ``gateOnActiveMotion`` is True) posture/slot mounting is currently unobservable.
        """
        with self._lock:
            if (
                (not self.enabled)
                or (not self.bgMountFusionEnabled)
                or (not math.isfinite(dtS))
                or dtS <= 0.0
            ):
                return False
            if (
                bgRes is None
                or (not bool(bgRes.valid))
                or int(bgRes.mountEpoch) != self._currentMountEpoch
            ):
                self._hasBgMountActive = False
                return False
            if gateOnActiveMotion and (
                self._ahPausedPosture
                or self._ahOffHead
                or self._resetCooldownS > 0.0
                or self._k9LyingProb >= 0.15
            ):
                return False

            dtClamped = _clamp(float(dtS), 0.0, 0.25)
            stepLim = (1.0 * DEG_TO_RAD) * dtClamped
            anyBgFisher = False

            slotOptical = self._slotOptical
            slotAccelTrusted = self._slotAccelTrusted
            lastSlotMountActive = self._lastSlotMountActive
            bgMountHasApplied = self._bgMountHasApplied
            mOnlineHat = self._mOnlineHat
            mHat = self._mHat
            mEst = self._mEst
            evidenceS = self._evidenceS
            mountFisher = bgRes.mountFisher
            mBgDegArr = bgRes.mBgDeg

            for k in range(NUM_SLOTS):
                if slotOptical[k]:
                    mEst[k] = 0.0
                    mOnlineHat[k] = 0.0
                    mHat[k] = 0.0
                    self._cachedMountRad[k] = _NAN
                    continue
                if not slotAccelTrusted[k]:
                    continue
                if gateOnActiveMotion and (not lastSlotMountActive[k]):
                    continue
                fBg = float(mountFisher[k])
                mBgDeg = float(mBgDegArr[k])
                mOn = mOnlineHat[k]
                hasPositiveFisher = (
                    math.isfinite(fBg) and fBg > 0.0 and math.isfinite(mBgDeg)
                )
                if not hasPositiveFisher:
                    if bgMountHasApplied[k]:
                        continue
                    mTarget = mOn
                    if abs(mHat[k] - mOn) <= 1e-12:
                        continue
                else:
                    anyBgFisher = True
                    mBgRad = _clamp(mBgDeg, -MAX_OFFSET_DEG, MAX_OFFSET_DEG) * DEG_TO_RAD
                    fLive = (
                        4000.0
                        if (abs(mOn * RAD_TO_DEG) > 0.05 or evidenceS[k] >= LEG_MIN_EV_S)
                        else 1000.0
                    )
                    num = fLive * math.sin(mOn) + fBg * math.sin(mBgRad)
                    den = fLive * math.cos(mOn) + fBg * math.cos(mBgRad)
                    if num * num + den * den > 1e-12:
                        mTarget = _clamp(
                            math.atan2(num, den), -MAX_OFFSET_RAD, MAX_OFFSET_RAD
                        )
                    else:
                        mTarget = mOn

                err = _wrap_rad(mTarget - mHat[k])
                if abs(err) <= stepLim:
                    nxt = mTarget
                else:
                    nxt = mHat[k] + stepLim * (1.0 if err > 0.0 else -1.0)
                mHat[k] = _clamp(nxt, -MAX_OFFSET_RAD, MAX_OFFSET_RAD)
                if hasPositiveFisher:
                    bgMountHasApplied[k] = True

            if anyBgFisher:
                self._hasBgMountActive = True
            return anyBgFisher

    # ------------------------------------------------------------------
    # Downstream bone rotation & quaternion cache (OnlineMountingEstimator.kt:1912-2122)
    # ------------------------------------------------------------------

    def getMountQuat(self, slot: int) -> Quaternion:
        """Return cached unit quaternion ``R_y(-m_hat[slot])`` for downstream bone rotation."""
        with self._lock:
            if (
                (not self.enabled)
                or slot < 0
                or slot >= NUM_SLOTS
                or self._slotOptical[slot]
            ):
                return Quaternion.IDENTITY
            rad = -self._mHat[slot]
            if abs(rad) <= 1e-5:
                return Quaternion.IDENTITY
            if rad != self._cachedMountRad[slot]:
                self._cachedMountRad[slot] = rad
                h = 0.5 * rad
                self._cachedMountW[slot] = math.cos(h)
                self._cachedMountY[slot] = math.sin(h)
            return Quaternion(self._cachedMountW[slot], 0.0, self._cachedMountY[slot], 0.0)

    def copyMountSinCos7(self, outW7: Any, outY7: Any) -> int:
        """Primitive snapshot of cached right-side local-Y mounting quaternions ``(w, y)``.

        Returns a bitmask where bit ``s`` is set iff slot ``s`` has a non-identity mount.
        """
        with self._lock:
            if not self.enabled:
                for s in range(NUM_SLOTS):
                    outW7[s] = 1.0
                    outY7[s] = 0.0
                return 0
            nonZeroMask = 0
            slotOptical = self._slotOptical
            mHat = self._mHat
            cachedRad = self._cachedMountRad
            cachedW = self._cachedMountW
            cachedY = self._cachedMountY
            for s in range(NUM_SLOTS):
                rad = 0.0 if slotOptical[s] else (-mHat[s])
                if abs(rad) <= 1e-5:
                    outW7[s] = 1.0
                    outY7[s] = 0.0
                else:
                    if rad != cachedRad[s]:
                        cachedRad[s] = rad
                        h = 0.5 * rad
                        cachedW[s] = math.cos(h)
                        cachedY[s] = math.sin(h)
                    outW7[s] = cachedW[s]
                    outY7[s] = cachedY[s]
                    nonZeroMask |= 1 << s
            return nonZeroMask

    def applyDownstreamToBones(self, skeleton: HumanSkeleton) -> bool:
        """Strictly downstream right-side local-Y application onto tracker-driven bones.

        Applies ``q_out = q_bone * q_y(-m_hat)`` via ``Bone.setRotationRaw`` only
        (pure ``SO(3)``, ``0.000000 mm`` bone stretch), resolving ``waistSlot`` in
        stock-FK priority (``waist -> chest -> hip -> upperChest``) with true
        ``hasSeparateWaist`` and syncing upper-chest-derived arm bones when slot 2
        drives ``upperChestBone``.
        """
        with self._lock:
            if (not self.enabled) or skeleton.getPauseTracking():
                return False
            anyNonZero = False
            for k in range(NUM_SLOTS):
                if (not self._slotOptical[k]) and abs(self._mHat[k]) > 1e-5:
                    anyNonZero = True
                    break
            if not anyNonZero:
                return False

            hip = skeleton.hipTracker
            waist = skeleton.waistTracker
            chest = skeleton.chestTracker
            upperChest = skeleton.upperChestTracker
            hasSeparateWaist = (hip is not None) and (waist is not None)

            # 0: HIP / pelvis (priority: hip -> waist -> chest -> upperChest)
            hipDriver = (
                hip
                if hip is not None
                else (
                    waist
                    if waist is not None
                    else (chest if chest is not None else upperChest)
                )
            )
            if hip is not None:
                hipOutSlot = SLOT_HIP
            elif waist is not None:
                hipOutSlot = SLOT_HIP
            elif chest is not None:
                hipOutSlot = SLOT_CHEST
            elif upperChest is not None:
                hipOutSlot = SLOT_CHEST
            else:
                hipOutSlot = -1

            qHip = (
                self.getMountQuat(hipOutSlot)
                if (
                    hipOutSlot >= 0
                    and hipDriver is not None
                    and not _is_external_6dof_optical(hipDriver)
                )
                else Quaternion.IDENTITY
            )
            if qHip != Quaternion.IDENTITY:
                self._rotate_bone_local_y(skeleton.hipBone, qHip)
                self._rotate_bone_local_y(skeleton.hipTrackerBone, qHip)
                self._rotate_bone_local_y(skeleton.leftHipBone, qHip)
                self._rotate_bone_local_y(skeleton.rightHipBone, qHip)

            # 1: WAIST (stock-FK priority: waist -> chest -> hip -> upperChest)
            waistDriver = (
                waist
                if waist is not None
                else (
                    chest
                    if chest is not None
                    else (hip if hip is not None else upperChest)
                )
            )
            if hasSeparateWaist:
                waistSlot = SLOT_WAIST
            elif waist is not None:
                waistSlot = SLOT_HIP
            elif chest is not None:
                waistSlot = SLOT_CHEST
            elif hip is not None:
                waistSlot = SLOT_HIP
            elif upperChest is not None:
                waistSlot = SLOT_CHEST
            else:
                waistSlot = -1

            qWaist = (
                self.getMountQuat(waistSlot)
                if (
                    waistSlot >= 0
                    and waistDriver is not None
                    and not _is_external_6dof_optical(waistDriver)
                )
                else Quaternion.IDENTITY
            )
            if qWaist != Quaternion.IDENTITY:
                self._rotate_bone_local_y(skeleton.waistBone, qWaist)

            # 2: CHEST / UPPER CHEST
            chestDriver = chest if chest is not None else upperChest
            qChest = (
                self.getMountQuat(SLOT_CHEST)
                if (
                    chestDriver is not None
                    and not _is_external_6dof_optical(chestDriver)
                )
                else Quaternion.IDENTITY
            )
            if qChest != Quaternion.IDENTITY:
                self._rotate_bone_local_y(skeleton.chestBone, qChest)
                slot2DrivesUpperChest = (upperChest is None) or (chest is None)
                if slot2DrivesUpperChest:
                    self._rotate_bone_local_y(skeleton.upperChestBone, qChest)
                    self._rotate_bone_local_y(skeleton.chestTrackerBone, qChest)
                    skeleton.syncUpperChestDerivedArmBonesFromUpperChest()

            # 3, 4: L_TH, R_TH
            lTh = skeleton.leftUpperLegTracker
            qLth = (
                self.getMountQuat(SLOT_L_TH)
                if (lTh is not None and not _is_external_6dof_optical(lTh))
                else Quaternion.IDENTITY
            )
            if qLth != Quaternion.IDENTITY:
                self._rotate_bone_local_y(skeleton.leftUpperLegBone, qLth)
                if not skeleton.isExtendedKneeActiveForLeg(isLeft=True):
                    self._rotate_bone_local_y(skeleton.leftKneeTrackerBone, qLth)

            rTh = skeleton.rightUpperLegTracker
            qRth = (
                self.getMountQuat(SLOT_R_TH)
                if (rTh is not None and not _is_external_6dof_optical(rTh))
                else Quaternion.IDENTITY
            )
            if qRth != Quaternion.IDENTITY:
                self._rotate_bone_local_y(skeleton.rightUpperLegBone, qRth)
                if not skeleton.isExtendedKneeActiveForLeg(isLeft=False):
                    self._rotate_bone_local_y(skeleton.rightKneeTrackerBone, qRth)

            # 5, 6: L_SH, R_SH (+ foot when no dedicated foot tracker)
            lSh = skeleton.leftLowerLegTracker
            qLsh = (
                self.getMountQuat(SLOT_L_SH)
                if (lSh is not None and not _is_external_6dof_optical(lSh))
                else Quaternion.IDENTITY
            )
            if qLsh != Quaternion.IDENTITY:
                self._rotate_bone_local_y(skeleton.leftLowerLegBone, qLsh)
                if skeleton.leftFootTracker is None:
                    self._rotate_bone_local_y(skeleton.leftFootBone, qLsh)
                    self._rotate_bone_local_y(skeleton.leftFootTrackerBone, qLsh)

            rSh = skeleton.rightLowerLegTracker
            qRsh = (
                self.getMountQuat(SLOT_R_SH)
                if (rSh is not None and not _is_external_6dof_optical(rSh))
                else Quaternion.IDENTITY
            )
            if qRsh != Quaternion.IDENTITY:
                self._rotate_bone_local_y(skeleton.rightLowerLegBone, qRsh)
                if skeleton.rightFootTracker is None:
                    self._rotate_bone_local_y(skeleton.rightFootBone, qRsh)
                    self._rotate_bone_local_y(skeleton.rightFootTrackerBone, qRsh)

            return True

    @staticmethod
    def _rotate_bone_local_y(bone: Bone, qMount: Quaternion) -> None:
        rotOff = bone.rotationOffset
        qLocal = bone.getLocalRotation()
        if rotOff == Quaternion.IDENTITY:
            qWorld = qLocal
        else:
            qWorld = (qLocal * rotOff.inv()).unit()
        qCorrected = (qWorld * qMount).unit()
        if rotOff == Quaternion.IDENTITY:
            qOut = qCorrected
        else:
            qOut = (qCorrected * rotOff).unit()
        bone.setRotationRaw(qOut)

    def getYStandEmaForTest(self) -> float:
        with self._lock:
            return self._yStandEma

    def setOffsetsDegForTest(self, deg7: Sequence[float]) -> None:
        with self._lock:
            n = min(NUM_SLOTS, len(deg7))
            for k in range(n):
                rad = _clamp(
                    float(deg7[k]) * DEG_TO_RAD, -MAX_OFFSET_RAD, MAX_OFFSET_RAD
                )
                self._mHat[k] = rad
                self._mOnlineHat[k] = rad
                self._mEst[k] = rad
                self._cachedMountRad[k] = _NAN

    # ------------------------------------------------------------------
    # Internal math helpers (OnlineMountingEstimator.kt:2124-2257)
    # ------------------------------------------------------------------

    def _compute_min_edge_diff_deg(self, k: int, is6T: bool) -> float:
        omW = self._omW
        vOff = k * 3
        wx = omW[vOff + 0]
        wy = omW[vOff + 1]
        wz = omW[vOff + 2]
        minDiff = _MAX_FLOAT
        if k == SLOT_HIP:
            torsoNbr = SLOT_CHEST if is6T else SLOT_WAIST
            d = self._vec3_diff_deg(wx, wy, wz, torsoNbr)
            if d < minDiff:
                minDiff = d
            d = self._vec3_diff_deg(wx, wy, wz, SLOT_L_TH)
            if d < minDiff:
                minDiff = d
            d = self._vec3_diff_deg(wx, wy, wz, SLOT_R_TH)
            if d < minDiff:
                minDiff = d
        elif k == SLOT_WAIST:
            d = self._vec3_diff_deg(wx, wy, wz, SLOT_HIP)
            if d < minDiff:
                minDiff = d
            d = self._vec3_diff_deg(wx, wy, wz, SLOT_CHEST)
            if d < minDiff:
                minDiff = d
        elif k == SLOT_CHEST:
            lowerNbr = SLOT_HIP if is6T else SLOT_WAIST
            minDiff = self._vec3_diff_deg(wx, wy, wz, lowerNbr)
        elif k == SLOT_L_TH:
            d = self._vec3_diff_deg(wx, wy, wz, SLOT_HIP)
            if d < minDiff:
                minDiff = d
            d = self._vec3_diff_deg(wx, wy, wz, SLOT_L_SH)
            if d < minDiff:
                minDiff = d
        elif k == SLOT_R_TH:
            d = self._vec3_diff_deg(wx, wy, wz, SLOT_HIP)
            if d < minDiff:
                minDiff = d
            d = self._vec3_diff_deg(wx, wy, wz, SLOT_R_SH)
            if d < minDiff:
                minDiff = d
        elif k == SLOT_L_SH:
            minDiff = self._vec3_diff_deg(wx, wy, wz, SLOT_L_TH)
        elif k == SLOT_R_SH:
            minDiff = self._vec3_diff_deg(wx, wy, wz, SLOT_R_TH)
        return 0.0 if minDiff == _MAX_FLOAT else minDiff

    def _vec3_diff_deg(self, wx: float, wy: float, wz: float, nb: int) -> float:
        omW = self._omW
        nOff = nb * 3
        dx = wx - omW[nOff + 0]
        dy = wy - omW[nOff + 1]
        dz = wz - omW[nOff + 2]
        return math.sqrt(dx * dx + dy * dy + dz * dz) * RAD_TO_DEG

    @staticmethod
    def _step_svf4_vec3(
        x0: float,
        x1: float,
        x2: float,
        dtRaw: float,
        fc: float,
        s1: list[float],
        s2: list[float],
        out3: list[float],
    ) -> None:
        dt = _clamp(dtRaw, 1e-3, 0.05)
        fcLim = 0.4 / dt
        w = math.pi * (fc if fc < fcLim else fcLim) * dt
        g = math.tan(w)
        y0 = x0
        y1 = x1
        y2 = x2
        for stage in range(2):
            qVal = SVF_Q1 if stage == 0 else SVF_Q2
            k = 1.0 / qVal
            a1 = 1.0 / (1.0 + g * (g + k))
            a2 = g * a1
            a3 = g * a2
            o = stage * 3

            s10 = s1[o + 0]
            s20 = s2[o + 0]
            v30 = y0 - s20
            v10 = a1 * s10 + a2 * v30
            v20 = s20 + a2 * s10 + a3 * v30
            s1[o + 0] = 2.0 * v10 - s10
            s2[o + 0] = 2.0 * v20 - s20
            y0 = v20

            s11 = s1[o + 1]
            s21 = s2[o + 1]
            v31 = y1 - s21
            v11 = a1 * s11 + a2 * v31
            v21 = s21 + a2 * s11 + a3 * v31
            s1[o + 1] = 2.0 * v11 - s11
            s2[o + 1] = 2.0 * v21 - s21
            y1 = v21

            s12 = s1[o + 2]
            s22 = s2[o + 2]
            v32 = y2 - s22
            v12 = a1 * s12 + a2 * v32
            v22 = s22 + a2 * s12 + a3 * v32
            s1[o + 2] = 2.0 * v12 - s12
            s2[o + 2] = 2.0 * v22 - s22
            y2 = v22

        out3[0] = y0
        out3[1] = y1
        out3[2] = y2

    @staticmethod
    def hmdYawRadFromMat3(r: Any) -> float:
        """Pitch/roll-free HMD horizontal yaw from row-major 3x3 matrix.

        Delegates directly to ``shark_py.shark.ik_math.IkMath.hmdYawRadFromMat3``
        (preserving the zenith ``-r[5] > 0.0`` guard).
        """
        return float(IkMath.hmdYawRadFromMat3(r, 0))

    @staticmethod
    def _svd_2x2_axis(
        sxx: float, sxz: float, szz: float, out4: list[float]
    ) -> None:
        tr = sxx + szz
        diff = sxx - szz
        disc = math.hypot(0.5 * diff, sxz)
        l1 = 0.5 * tr + disc
        l2Raw = 0.5 * tr - disc
        l2 = l2Raw if l2Raw > 1e-12 else 1e-12
        vx = 1.0
        vz = 0.0
        if abs(sxz) > 1e-12 or abs(sxx - l1) > 1e-12:
            tx = sxz
            tz = l1 - sxx
            nrm = math.hypot(tx, tz)
            if nrm > 1e-12:
                vx = tx / nrm
                vz = tz / nrm
        plan = math.sqrt((l1 if l1 > 0.0 else 0.0) / l2) if l1 > 1e-12 else 0.0
        out4[0] = vx
        out4[1] = vz
        out4[2] = plan
        out4[3] = l1

    @staticmethod
    def _ramp_deadband_rad(
        mRaw: float, dbDeg: float, widthDeg: float = DEADBAND_RAMP_DEG
    ) -> float:
        if dbDeg <= 0.0:
            return mRaw
        aDeg = abs(mRaw * RAD_TO_DEG)
        if aDeg <= dbDeg:
            return 0.0
        if aDeg >= dbDeg + widthDeg:
            return mRaw
        s = (aDeg - dbDeg) / widthDeg
        mag = (aDeg * s) * DEG_TO_RAD
        return mag if mRaw >= 0.0 else -mag


__all__ = [
    "CH_BEND_DEG",
    "COS_16",
    "COS_82",
    "COS_CH",
    "COS_HIP_BEND",
    "COS_WA",
    "DB_SH_DEG",
    "DB_TH_DEG",
    "DEADBAND_RAMP_DEG",
    "DEG_TO_RAD",
    "DT_GAP_RESET_S",
    "DT_STEP_MIN_S",
    "DT_TARGET_S",
    "DT_UPDATE_S",
    "D_SWING_MAX_DEG",
    "HIP_BEND_DEG",
    "INIT_VAR",
    "L1_SH_MIN",
    "L1_TH_MIN",
    "LAG_CAP",
    "LEG_MIN_DUR_S",
    "LEG_MIN_EV_S",
    "LEG_MIN_SAMPLES",
    "MAX_OFFSET_DEG",
    "MAX_OFFSET_RAD",
    "NORMAL_SLEW_DEG_S",
    "NUM_SLOTS",
    "OnlineMountingEstimator",
    "OnlineMountingSnapshot",
    "PERSIST_MIN_DELTA_DEG",
    "PERSIST_MIN_INTERVAL_S",
    "PLAN_OM_MIN",
    "RAD_TO_DEG",
    "SLIP_SLEW_DEG_S",
    "SLIP_VAR",
    "SLOT_CHEST",
    "SLOT_HIP",
    "SLOT_L_SH",
    "SLOT_L_TH",
    "SLOT_R_SH",
    "SLOT_R_TH",
    "SLOT_WAIST",
    "SPD_MIN",
    "SVF_CHEST_FC",
    "SVF_HMD_FC",
    "SVF_Q1",
    "SVF_Q2",
    "TORSO_MIN_EV_S",
    "TORSO_WALK_DEADBAND_DEG",
    "TORSO_WALK_DEADBAND_RAMP_DEG",
    "TORSO_WALK_DIR_MAX_DEG",
    "TORSO_WALK_HEAD_RATE_MAX_DEG_S",
    "TORSO_WALK_HIP_RATE_MAX_DEG_S",
    "TORSO_WALK_IQR_MAX_DEG",
    "TORSO_WALK_MIN_DUR_S",
    "TORSO_WALK_MIN_EV_S",
    "TORSO_WALK_MIN_SAMPLES",
    "TORSO_WALK_SLEW_DEG_S",
    "TORSO_WALK_SPD_MIN",
    "TORSO_WALK_STREAK_MIN_S",
    "TORSO_WALK_SVF_GAP_MAX_DEG",
    "WALK_STREAK_LEG_MIN_S",
    "WA_BEND_DEG",
    "WHP_MAX_DEG_S",
    "WIN_A_CAP",
    "WIN_A_HORIZON_S",
    "WIN_B_CAP",
    "WIN_B_HORIZON_S",
    "WIN_TW_CAP",
    "WIN_TW_HORIZON_S",
]
