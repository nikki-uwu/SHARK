# Mirrors SlimeVR-Server @ 0b6adc1a4:
#   - dev/slimevr/tracking/trackers/TrackerStatus.kt
#   - dev/slimevr/tracking/trackers/TrackerRole.kt
#   - dev/slimevr/tracking/trackers/TrackerPosition.kt
#   - dev/slimevr/tracking/trackers/TrackerUtils.kt
#   - dev/slimevr/tracking/trackers/Tracker.kt
#   - dev/slimevr/tracking/trackers/TrackerResetsHandler.kt
#   - dev/slimevr/tracking/trackers/TrackerFilteringHandler.kt
#   - dev/slimevr/filtering/QuaternionMovingAverage.kt
#   - dev/slimevr/util/InterpolationHandler.kt
#   - dev/slimevr/config/ResetsConfig.kt
#   - dev/slimevr/tracking/trackers/udp/FirmwareConstants.kt
#   - dev/slimevr/tracking/processor/ik/IkDefaults.kt (O_24 table L49-182)

from __future__ import annotations

import math
import time
from collections import deque
from enum import Enum
from typing import Iterable, Optional

import numpy as np

from shark_py.slimevr.bone import BodyPart
from shark_py.slimevr.math_quat import (
    EulerAngles,
    EulerOrder,
    Matrix3,
    Quaternion,
    Vector3,
    _mk_quat,
    _mk_v3,
)
from shark_py.slimevr.stay_aligned import Angle, StayAlignedTrackerState

_ANGLE_ZERO = Angle.ZERO
_V3_NULL = Vector3.NULL
_monotonic_ns = time.monotonic_ns

TIMEOUT_MS: int = 2_000
DISCONNECT_MS: int = 3_000 + TIMEOUT_MS
DRIFT_COOLDOWN_MS: int = 50_000

_HALF_PI: float = 0.5 * math.pi
_PI: float = math.pi

# SlimeVR static mounting presets (ktmath/Quaternion.kt L88-97)
SLIMEVR_MOUNT_FRONT: Quaternion = Quaternion(0.0, 0.0, 1.0, 0.0)
SLIMEVR_MOUNT_FRONT_LEFT: Quaternion = Quaternion(0.383, 0.0, 0.924, 0.0)
SLIMEVR_MOUNT_LEFT: Quaternion = Quaternion(0.707, 0.0, 0.707, 0.0)
SLIMEVR_MOUNT_BACK_LEFT: Quaternion = Quaternion(0.924, 0.0, 0.383, 0.0)
SLIMEVR_MOUNT_FRONT_RIGHT: Quaternion = Quaternion(0.383, 0.0, -0.924, 0.0)
SLIMEVR_MOUNT_RIGHT: Quaternion = Quaternion(0.707, 0.0, -0.707, 0.0)
SLIMEVR_MOUNT_BACK_RIGHT: Quaternion = Quaternion(0.924, 0.0, -0.383, 0.0)
SLIMEVR_MOUNT_BACK: Quaternion = Quaternion(1.0, 0.0, 0.0, 0.0)

# Proper octahedral rotation group O_24 (IkDefaults.kt L56-123)
O24_COUNT: int = 24
O24_PERM: np.ndarray = np.array(
    [
        [0, 1, 2], [1, 0, 2], [0, 1, 2], [1, 0, 2],
        [0, 1, 2], [0, 1, 2],
        [1, 2, 0], [1, 2, 0], [1, 2, 0], [1, 2, 0],
        [2, 0, 1], [2, 0, 1], [2, 0, 1], [2, 0, 1],
        [1, 0, 2], [1, 0, 2],
        [0, 2, 1], [0, 2, 1], [0, 2, 1], [0, 2, 1],
        [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0],
    ],
    dtype=np.int8,
)
O24_SIGN: np.ndarray = np.array(
    [
        [1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1],
        [1, -1, -1], [-1, 1, -1],
        [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1],
        [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1],
        [1, 1, -1], [-1, -1, -1],
        [1, -1, 1], [1, 1, -1], [-1, 1, 1], [-1, -1, -1],
        [1, 1, -1], [-1, 1, 1], [1, -1, 1], [-1, -1, -1],
    ],
    dtype=np.int8,
)


def apply_o24_to_vec3(op: int, v: Vector3) -> Vector3:
    """Applies proper O_24 axis permutation+sign (IkDefaults.kt L157-182)."""
    if op <= 0 or op >= O24_COUNT:
        return v
    comps = (v.x, v.y, v.z)
    p0, p1, p2 = int(O24_PERM[op, 0]), int(O24_PERM[op, 1]), int(O24_PERM[op, 2])
    s0, s1, s2 = float(O24_SIGN[op, 0]), float(O24_SIGN[op, 1]), float(O24_SIGN[op, 2])
    return Vector3(comps[p0] * s0, comps[p1] * s1, comps[p2] * s2)


def _quat_rot_y(angle_rad: float) -> Quaternion:
    """Pure rotation around +Y (ktmath Quaternion.rotationAroundYAxis L75)."""
    half = 0.5 * angle_rad
    return Quaternion(math.cos(half), 0.0, math.sin(half), 0.0)


def _quat_pow(q: Quaternion, t: float) -> Quaternion:
    """Exact ktmath Quaternion.pow(t) = (q.log() * t).exp() (Quaternion.kt L216-251)."""
    n_sq = q.lenSq()
    if n_sq <= 0.0:
        return Quaternion.IDENTITY
    n = math.sqrt(n_sq)
    v_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
    log_w = math.log(n) * t
    if v_norm > 0.0:
        theta = math.atan2(v_norm, q.w) * t
        s = math.exp(log_w)
        k = s * math.sin(theta) / v_norm
        return Quaternion(s * math.cos(theta), q.x * k, q.y * k, q.z * k)
    return Quaternion(math.exp(log_w), 0.0, 0.0, 0.0)


def _animate_ease(t: float) -> float:
    """Cubic ease (io.eiren.math.FloatMath.animateEase L124-127)."""
    return (3.0 - 2.0 * t) * t * t


class IMUType(Enum):
    """Firmware IMU type enum (FirmwareConstants.kt L3-35)."""

    UNKNOWN = 0
    MPU9250 = 1
    MPU6500 = 2
    BNO080 = 3
    BNO085 = 4
    BNO055 = 5
    MPU6050 = 6
    BNO086 = 7
    BMI160 = 8
    ICM20948 = 9
    ICM42688 = 10
    BMI270 = 11
    LSM6DS3TRC = 12
    LSM6DSV = 13
    LSM6DSO = 14
    LSM6DSR = 15
    ICM45686 = 16
    ICM45605 = 17
    ADC_RESISTANCE = 18
    ICM55686 = 19
    DEV_RESERVED = 250

    @classmethod
    def getById(cls, id_val: int) -> Optional[IMUType]:
        for m in cls:
            if m.value == id_val:
                return m
        return None


class TrackerDataType(Enum):
    """Tracker sensor data type (FirmwareConstants.kt L134-148)."""

    ROTATION = 0
    FLEX_RESISTANCE = 1
    FLEX_ANGLE = 2


class MagnetometerStatus(Enum):
    """Magnetometer status (FirmwareConstants.kt L153-167)."""

    NOT_SUPPORTED = 0
    DISABLED = 1
    ENABLED = 2


class ArmsResetModes(Enum):
    """Arms reset pose mode (ResetsConfig.kt L5-30)."""

    BACK = 0
    FORWARD = 1
    TPOSE_UP = 2
    TPOSE_DOWN = 3

    @classmethod
    def fromId(cls, id_val: int) -> Optional[ArmsResetModes]:
        for m in cls:
            if m.value == id_val:
                return m
        return None


class MountingMethods(Enum):
    """Mounting reset method (ResetsConfig.kt L32-48)."""

    MANUAL = 0
    AUTOMATIC = 1


class ResetsConfig:
    """Reset configuration (ResetsConfig.kt L50-78)."""

    __slots__ = (
        "resetMountingFeet",
        "mode",
        "yawResetSmoothTime",
        "saveMountingReset",
        "resetHmdPitch",
        "lastMountingMethod",
        "yawResetDelay",
        "fullResetDelay",
        "mountingResetDelay",
    )

    def __init__(self) -> None:
        self.resetMountingFeet: bool = False
        self.mode: ArmsResetModes = ArmsResetModes.BACK
        self.yawResetSmoothTime: float = 0.0
        self.saveMountingReset: bool = False
        self.resetHmdPitch: bool = False
        self.lastMountingMethod: MountingMethods = MountingMethods.AUTOMATIC
        self.yawResetDelay: float = 0.0
        self.fullResetDelay: float = 3.0
        self.mountingResetDelay: float = 3.0


class DriftCompensationConfig:
    """Drift compensation settings."""

    __slots__ = ("enabled", "prediction", "amount", "maxResets")

    def __init__(
        self,
        enabled: bool = False,
        prediction: bool = False,
        amount: float = 0.8,
        maxResets: int = 6,
    ) -> None:
        self.enabled: bool = enabled
        self.prediction: bool = prediction
        self.amount: float = float(amount)
        self.maxResets: int = int(maxResets)


class TrackerFilters(Enum):
    NONE = (0, "none")
    SMOOTHING = (1, "smoothing")
    PREDICTION = (2, "prediction")

    def __init__(self, filter_id: int, config_key: str) -> None:
        self.id: int = filter_id
        self.configKey: str = config_key

    @classmethod
    def getByConfigkey(cls, key: Optional[str]) -> Optional[TrackerFilters]:
        if key is None:
            return None
        lk = key.lower()
        for m in cls:
            if m.configKey == lk:
                return m
        return None


class FiltersConfig:
    """Filtering config."""

    __slots__ = ("type", "amount")

    def __init__(self, filter_type: str = "none", amount: float = 0.0) -> None:
        self.type: str = filter_type
        self.amount: float = float(amount)


class TrackerStatus(Enum):
    """Tracker connection & data status (TrackerStatus.kt L3-20)."""

    DISCONNECTED = (0, False, True)
    OK = (1, True, False)
    BUSY = (2, True, False)
    ERROR = (3, False, True)
    OCCLUDED = (4, False, False)
    TIMED_OUT = (5, False, False)

    def __init__(self, status_id: int, send_data: bool, reset: bool) -> None:
        self.id: int = status_id
        self.sendData: bool = send_data
        self.reset: bool = reset

    @classmethod
    def getById(cls, status_id: int) -> Optional[TrackerStatus]:
        for m in cls:
            if m.id == status_id:
                return m
        return None


class TrackerRole(Enum):
    """Virtual/SteamVR tracker role hint (TrackerRole.kt L10-42)."""

    NONE = (0, "", "")
    WAIST = (1, "vive_tracker_waist", "TrackerRole_Waist")
    LEFT_FOOT = (2, "vive_tracker_left_foot", "TrackerRole_LeftFoot")
    RIGHT_FOOT = (3, "vive_tracker_right_foot", "TrackerRole_RightFoot")
    CHEST = (4, "vive_tracker_chest", "TrackerRole_Chest")
    LEFT_KNEE = (5, "vive_tracker_left_knee", "TrackerRole_LeftKnee")
    RIGHT_KNEE = (6, "vive_tracker_right_knee", "TrackerRole_RightKnee")
    LEFT_ELBOW = (7, "vive_tracker_left_elbow", "TrackerRole_LeftElbow")
    RIGHT_ELBOW = (8, "vive_tracker_right_elbow", "TrackerRole_RightElbow")
    LEFT_SHOULDER = (9, "vive_tracker_left_shoulder", "TrackerRole_LeftShoulder")
    RIGHT_SHOULDER = (10, "vive_tracker_right_shoulder", "TrackerRole_RightShoulder")
    LEFT_HAND = (11, "vive_tracker_handed", "TrackerRole_Handed")
    RIGHT_HAND = (12, "vive_tracker_handed", "TrackerRole_Handed")
    LEFT_CONTROLLER = (13, "vive_tracker_handed", "TrackerRole_Handed")
    RIGHT_CONTROLLER = (14, "vive_tracker_handed", "TrackerRole_Handed")
    HEAD = (15, "", "")
    NECK = (16, "", "")
    CAMERA = (17, "vive_tracker_camera", "TrackerRole_Camera")
    KEYBOARD = (18, "vive_tracker_keyboard", "TrackerRole_Keyboard")
    HMD = (19, "", "")
    BEACON = (20, "", "")
    GENERIC_CONTROLLER = (21, "vive_tracker_handed", "TrackerRole_Handed")

    def __init__(self, role_id: int, role_hint: str, vive_role: str) -> None:
        self.id: int = role_id
        self.roleHint: str = role_hint
        self.viveRole: str = vive_role

    @classmethod
    def getById(cls, role_id: int) -> Optional[TrackerRole]:
        for m in cls:
            if m.id == role_id:
                return m
        return None


class TrackerPosition(Enum):
    """Body position of a tracker (TrackerPosition.kt L109-236)."""

    NONE = ("", TrackerRole.NONE, BodyPart.NONE, 0)
    HEAD = ("body:head", TrackerRole.HMD, BodyPart.HEAD, 1)
    NECK = ("body:neck", TrackerRole.NECK, BodyPart.NECK, 2)
    UPPER_CHEST = ("body:upper_chest", TrackerRole.CHEST, BodyPart.UPPER_CHEST, 3)
    CHEST = ("body:chest", None, BodyPart.CHEST, 4)
    WAIST = ("body:waist", None, BodyPart.WAIST, 5)
    HIP = ("body:hip", TrackerRole.WAIST, BodyPart.HIP, 6)
    LEFT_UPPER_LEG = ("body:left_upper_leg", TrackerRole.LEFT_KNEE, BodyPart.LEFT_UPPER_LEG, 7)
    RIGHT_UPPER_LEG = ("body:right_upper_leg", TrackerRole.RIGHT_KNEE, BodyPart.RIGHT_UPPER_LEG, 8)
    LEFT_LOWER_LEG = ("body:left_lower_leg", None, BodyPart.LEFT_LOWER_LEG, 9)
    RIGHT_LOWER_LEG = ("body:right_lower_leg", None, BodyPart.RIGHT_LOWER_LEG, 10)
    LEFT_FOOT = ("body:left_foot", TrackerRole.LEFT_FOOT, BodyPart.LEFT_FOOT, 11)
    RIGHT_FOOT = ("body:right_foot", TrackerRole.RIGHT_FOOT, BodyPart.RIGHT_FOOT, 12)
    LEFT_LOWER_ARM = ("body:left_lower_arm", None, BodyPart.LEFT_LOWER_ARM, 13)
    RIGHT_LOWER_ARM = ("body:right_lower_arm", None, BodyPart.RIGHT_LOWER_ARM, 14)
    LEFT_UPPER_ARM = ("body:left_upper_arm", TrackerRole.LEFT_ELBOW, BodyPart.LEFT_UPPER_ARM, 15)
    RIGHT_UPPER_ARM = ("body:right_upper_arm", TrackerRole.RIGHT_ELBOW, BodyPart.RIGHT_UPPER_ARM, 16)
    LEFT_HAND = ("body:left_hand", TrackerRole.LEFT_HAND, BodyPart.LEFT_HAND, 17)
    RIGHT_HAND = ("body:right_hand", TrackerRole.RIGHT_HAND, BodyPart.RIGHT_HAND, 18)
    LEFT_SHOULDER = ("body:left_shoulder", TrackerRole.LEFT_SHOULDER, BodyPart.LEFT_SHOULDER, 19)
    RIGHT_SHOULDER = ("body:right_shoulder", TrackerRole.RIGHT_SHOULDER, BodyPart.RIGHT_SHOULDER, 20)
    LEFT_THUMB_METACARPAL = ("body:left_thumb_metacarpal", None, BodyPart.LEFT_THUMB_METACARPAL, 21)
    LEFT_THUMB_PROXIMAL = ("body:left_thumb_proximal", None, BodyPart.LEFT_THUMB_PROXIMAL, 22)
    LEFT_THUMB_DISTAL = ("body:left_thumb_distal", None, BodyPart.LEFT_THUMB_DISTAL, 23)
    LEFT_INDEX_PROXIMAL = ("body:left_index_proximal", None, BodyPart.LEFT_INDEX_PROXIMAL, 24)
    LEFT_INDEX_INTERMEDIATE = ("body:left_index_intermediate", None, BodyPart.LEFT_INDEX_INTERMEDIATE, 25)
    LEFT_INDEX_DISTAL = ("body:left_index_distal", None, BodyPart.LEFT_INDEX_DISTAL, 26)
    LEFT_MIDDLE_PROXIMAL = ("body:left_middle_proximal", None, BodyPart.LEFT_MIDDLE_PROXIMAL, 27)
    LEFT_MIDDLE_INTERMEDIATE = ("body:left_middle_intermediate", None, BodyPart.LEFT_MIDDLE_INTERMEDIATE, 28)
    LEFT_MIDDLE_DISTAL = ("body:left_middle_distal", None, BodyPart.LEFT_MIDDLE_DISTAL, 29)
    LEFT_RING_PROXIMAL = ("body:left_ring_proximal", None, BodyPart.LEFT_RING_PROXIMAL, 30)
    LEFT_RING_INTERMEDIATE = ("body:left_ring_intermediate", None, BodyPart.LEFT_RING_INTERMEDIATE, 31)
    LEFT_RING_DISTAL = ("body:left_ring_distal", None, BodyPart.LEFT_RING_DISTAL, 32)
    LEFT_LITTLE_PROXIMAL = ("body:left_little_proximal", None, BodyPart.LEFT_LITTLE_PROXIMAL, 33)
    LEFT_LITTLE_INTERMEDIATE = ("body:left_little_intermediate", None, BodyPart.LEFT_LITTLE_INTERMEDIATE, 34)
    LEFT_LITTLE_DISTAL = ("body:left_little_distal", None, BodyPart.LEFT_LITTLE_DISTAL, 35)
    RIGHT_THUMB_METACARPAL = ("body:right_thumb_metacarpal", None, BodyPart.RIGHT_THUMB_METACARPAL, 36)
    RIGHT_THUMB_PROXIMAL = ("body:right_thumb_proximal", None, BodyPart.RIGHT_THUMB_PROXIMAL, 37)
    RIGHT_THUMB_DISTAL = ("body:right_thumb_distal", None, BodyPart.RIGHT_THUMB_DISTAL, 38)
    RIGHT_INDEX_PROXIMAL = ("body:right_index_proximal", None, BodyPart.RIGHT_INDEX_PROXIMAL, 39)
    RIGHT_INDEX_INTERMEDIATE = ("body:right_index_intermediate", None, BodyPart.RIGHT_INDEX_INTERMEDIATE, 40)
    RIGHT_INDEX_DISTAL = ("body:right_index_distal", None, BodyPart.RIGHT_INDEX_DISTAL, 41)
    RIGHT_MIDDLE_PROXIMAL = ("body:right_middle_proximal", None, BodyPart.RIGHT_MIDDLE_PROXIMAL, 42)
    RIGHT_MIDDLE_INTERMEDIATE = ("body:right_middle_intermediate", None, BodyPart.RIGHT_MIDDLE_INTERMEDIATE, 43)
    RIGHT_MIDDLE_DISTAL = ("body:right_middle_distal", None, BodyPart.RIGHT_MIDDLE_DISTAL, 44)
    RIGHT_RING_PROXIMAL = ("body:right_ring_proximal", None, BodyPart.RIGHT_RING_PROXIMAL, 45)
    RIGHT_RING_INTERMEDIATE = ("body:right_ring_intermediate", None, BodyPart.RIGHT_RING_INTERMEDIATE, 46)
    RIGHT_RING_DISTAL = ("body:right_ring_distal", None, BodyPart.RIGHT_RING_DISTAL, 47)
    RIGHT_LITTLE_PROXIMAL = ("body:right_little_proximal", None, BodyPart.RIGHT_LITTLE_PROXIMAL, 48)
    RIGHT_LITTLE_INTERMEDIATE = ("body:right_little_intermediate", None, BodyPart.RIGHT_LITTLE_INTERMEDIATE, 49)
    RIGHT_LITTLE_DISTAL = ("body:right_little_distal", None, BodyPart.RIGHT_LITTLE_DISTAL, 50)
    # Controller aliases bound to hands (TrackerPosition.kt L221-226)
    LEFT_CONTROLLER = LEFT_HAND
    RIGHT_CONTROLLER = RIGHT_HAND

    def __init__(
        self,
        designation: str,
        tracker_role: Optional[TrackerRole],
        body_part: BodyPart,
        pos_id: int,
    ) -> None:
        self.designation: str = designation
        self.trackerRole: Optional[TrackerRole] = tracker_role
        self.bodyPart: int = int(body_part)
        self.id: int = pos_id

    def isThigh(self) -> bool:
        return self in (TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG)

    def isLeftArm(self) -> bool:
        return self in (
            TrackerPosition.LEFT_SHOULDER,
            TrackerPosition.LEFT_UPPER_ARM,
            TrackerPosition.LEFT_LOWER_ARM,
            TrackerPosition.LEFT_HAND,
        )

    def isRightArm(self) -> bool:
        return self in (
            TrackerPosition.RIGHT_SHOULDER,
            TrackerPosition.RIGHT_UPPER_ARM,
            TrackerPosition.RIGHT_LOWER_ARM,
            TrackerPosition.RIGHT_HAND,
        )

    def isLeftLowerArm(self) -> bool:
        return self in (TrackerPosition.LEFT_LOWER_ARM, TrackerPosition.LEFT_HAND)

    def isRightLowerArm(self) -> bool:
        return self in (TrackerPosition.RIGHT_LOWER_ARM, TrackerPosition.RIGHT_HAND)

    def isFoot(self) -> bool:
        return self in (TrackerPosition.LEFT_FOOT, TrackerPosition.RIGHT_FOOT)

    def isLeftFinger(self) -> bool:
        return 21 <= self.id <= 35

    def isRightFinger(self) -> bool:
        return 36 <= self.id <= 50

    def defaultMounting(self) -> Quaternion:
        # TrackerPosition.kt L172-196
        if self == TrackerPosition.LEFT_LOWER_ARM or self == TrackerPosition.LEFT_HAND or (
            24 <= self.id <= 35
        ):
            return SLIMEVR_MOUNT_LEFT
        if self == TrackerPosition.RIGHT_LOWER_ARM or self == TrackerPosition.RIGHT_HAND or (
            39 <= self.id <= 50
        ):
            return SLIMEVR_MOUNT_RIGHT
        if self in (TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.LEFT_LOWER_LEG):
            return SLIMEVR_MOUNT_FRONT_LEFT
        if self in (TrackerPosition.RIGHT_UPPER_ARM, TrackerPosition.RIGHT_LOWER_LEG):
            return SLIMEVR_MOUNT_FRONT_RIGHT
        return SLIMEVR_MOUNT_FRONT

    @classmethod
    def getByDesignation(cls, designation: str) -> Optional[TrackerPosition]:
        return _TP_BY_DESIGNATION.get(designation.lower())

    @classmethod
    def getByTrackerRole(cls, role: TrackerRole) -> Optional[TrackerPosition]:
        if role == TrackerRole.LEFT_CONTROLLER:
            return cls.LEFT_HAND
        if role == TrackerRole.RIGHT_CONTROLLER:
            return cls.RIGHT_HAND
        return _TP_BY_ROLE.get(role)

    @classmethod
    def getByBodyPart(cls, bodyPart: int) -> Optional[TrackerPosition]:
        return _TP_BY_BODY_PART.get(int(bodyPart))

    @classmethod
    def getById(cls, pos_id: int) -> Optional[TrackerPosition]:
        return _TP_BY_ID.get(int(pos_id))


_TP_BY_DESIGNATION: dict[str, TrackerPosition] = {
    p.designation.lower(): p for p in TrackerPosition if p.id > 0
}
_TP_BY_ROLE: dict[TrackerRole, TrackerPosition] = {
    p.trackerRole: p for p in TrackerPosition if p.id > 0 and p.trackerRole is not None
}
_TP_BY_BODY_PART: dict[int, TrackerPosition] = {
    p.bodyPart: p for p in TrackerPosition if p.id > 0
}
_TP_BY_ID: dict[int, TrackerPosition] = {p.id: p for p in TrackerPosition if p.id > 0}


class InterpolationHandler:
    """Smooth quaternion interpolation handler (InterpolationHandler.kt)."""

    __slots__ = ("start", "end", "remainingTime", "totalTime", "curRotation")

    def __init__(self) -> None:
        self.start: Quaternion = Quaternion.IDENTITY
        self.end: Quaternion = Quaternion.IDENTITY
        self.remainingTime: float = 0.0
        self.totalTime: float = 0.0
        self.curRotation: Quaternion = Quaternion.IDENTITY

    def interpolate(
        self,
        start: Optional[Quaternion] = None,
        end: Quaternion = Quaternion.IDENTITY,
        interval: float = 0.0,
        shortestDistance: bool = True,
    ) -> None:
        s = self.curRotation if start is None else start
        self.totalTime = float(interval)
        self.remainingTime = float(interval)
        self.start = s.twinNearest(end) if shortestDistance else s
        self.end = end
        self.curRotation = self.start

    def tick(self, delta: float) -> None:
        if self.remainingTime > 0.0:
            self.remainingTime -= float(delta)
            if self.remainingTime > 0.0 and self.totalTime > 0.0:
                self.curRotation = self.end.interpR(
                    self.start, _animate_ease(self.remainingTime / self.totalTime)
                )
            else:
                self.remainingTime = 0.0
                self.curRotation = self.end

    def reset(self) -> None:
        self.remainingTime = 0.0
        self.totalTime = 0.0
        self.start = Quaternion.IDENTITY
        self.end = Quaternion.IDENTITY
        self.curRotation = Quaternion.IDENTITY


class QuaternionMovingAverage:
    """Quaternion smoothing / prediction / >180 deg continuity (QuaternionMovingAverage.kt)."""

    _SMOOTH_MULTIPLIER: float = 42.0
    _SMOOTH_MIN: float = 11.0
    _PREDICT_MULTIPLIER: float = 15.0
    _PREDICT_MIN: float = 10.0
    _PREDICT_BUFFER: int = 6

    __slots__ = (
        "type",
        "amount",
        "filteredQuaternion",
        "filteringImpact",
        "_smoothFactor",
        "_predictFactor",
        "_rotBuffer",
        "_latestQuaternion",
        "_smoothingQuaternion",
        "_timeSinceUpdate",
    )

    def __init__(
        self,
        filter_type: TrackerFilters = TrackerFilters.NONE,
        amount: float = 0.0,
        initialRotation: Quaternion = Quaternion.IDENTITY,
    ) -> None:
        self.type: TrackerFilters = filter_type
        self.amount: float = max(0.0, float(amount))
        self.filteredQuaternion: Quaternion = Quaternion.IDENTITY
        self.filteringImpact: float = 0.0
        self._smoothFactor: float = 0.0
        self._predictFactor: float = 0.0
        self._rotBuffer: Optional[deque[Quaternion]] = None
        self._latestQuaternion: Quaternion = Quaternion.IDENTITY
        self._smoothingQuaternion: Quaternion = Quaternion.IDENTITY
        self._timeSinceUpdate: float = 0.0

        if self.type == TrackerFilters.SMOOTHING:
            self._smoothFactor = (
                self._SMOOTH_MULTIPLIER * (1.0 - min(1.0, self.amount)) + self._SMOOTH_MIN
            )
            if self.amount > 1.0:
                self._smoothFactor /= self.amount
        elif self.type == TrackerFilters.PREDICTION:
            self._predictFactor = self._PREDICT_MULTIPLIER * self.amount + self._PREDICT_MIN
            self._rotBuffer = deque(maxlen=self._PREDICT_BUFFER)

        self.resetQuats(initialRotation, initialRotation)

    def update(self, timePerFrameSec: float = 0.001) -> None:
        if self.type == TrackerFilters.PREDICTION:
            if self._rotBuffer:
                predict_rot = self._latestQuaternion
                for rot in self._rotBuffer:
                    predict_rot = predict_rot * rot
                amt = min(1.0, self._predictFactor * timePerFrameSec)
                self.filteredQuaternion = self.filteredQuaternion.interpQ(predict_rot, amt)
        elif self.type == TrackerFilters.SMOOTHING:
            self._timeSinceUpdate += timePerFrameSec
            amt = min(1.0, self._smoothFactor * self._timeSinceUpdate)
            self.filteredQuaternion = self._smoothingQuaternion.interpQ(
                self._latestQuaternion, amt
            )
        self.filteringImpact = self._latestQuaternion.angleToR(self.filteredQuaternion)

    def addQuaternion(self, q: Quaternion) -> None:
        old_q = self._latestQuaternion
        new_q = q.twinNearest(old_q)
        self._latestQuaternion = new_q

        if self.type == TrackerFilters.PREDICTION and self._rotBuffer is not None:
            self._rotBuffer.append(old_q.inv() * new_q)
        elif self.type == TrackerFilters.SMOOTHING:
            self._timeSinceUpdate = 0.0
            self._smoothingQuaternion = self.filteredQuaternion
        else:
            self.filteredQuaternion = new_q

    def resetQuats(self, q: Quaternion, reference: Quaternion) -> None:
        rot = q.twinNearest(reference)
        if self._rotBuffer is not None:
            self._rotBuffer.clear()
        self._latestQuaternion = rot
        self.filteredQuaternion = rot
        self.addQuaternion(rot)


class TrackerFilteringHandler:
    """Tracker filtering wrapper (TrackerFilteringHandler.kt)."""

    __slots__ = ("_movingAverage", "filteringEnabled")

    def __init__(self) -> None:
        self._movingAverage: QuaternionMovingAverage = QuaternionMovingAverage(
            TrackerFilters.NONE
        )
        self.filteringEnabled: bool = False

    def readFilteringConfig(
        self, config: FiltersConfig, currentRotation: Quaternion
    ) -> None:
        ftype = TrackerFilters.getByConfigkey(config.type)
        if ftype in (TrackerFilters.SMOOTHING, TrackerFilters.PREDICTION):
            self._movingAverage = QuaternionMovingAverage(ftype, config.amount, currentRotation)
            self.filteringEnabled = True
        else:
            self._movingAverage = QuaternionMovingAverage(
                TrackerFilters.NONE, 0.0, currentRotation
            )
            self.filteringEnabled = False

    def update(self, timePerFrameSec: float = 0.001) -> None:
        self._movingAverage.update(timePerFrameSec)

    def dataTick(self, currentRawRotation: Quaternion) -> None:
        self._movingAverage.addQuaternion(currentRawRotation)

    def resetMovingAverage(self, currentRotation: Quaternion, reference: Quaternion) -> None:
        self._movingAverage.resetQuats(currentRotation, reference)

    def getFilteredRotation(self) -> Quaternion:
        return self._movingAverage.filteredQuaternion

    def getFilteringImpact(self) -> float:
        return self._movingAverage.filteringImpact


class TrackerFlexHandler:
    """Minimal headless flex handler stub for FLEX_RESISTANCE / FLEX_ANGLE trackers."""

    __slots__ = ("tracker", "flexMin", "flexMax")

    def __init__(self, tracker: Tracker) -> None:
        self.tracker: Tracker = tracker
        self.flexMin: float = 0.0
        self.flexMax: float = 1.0

    def resetMin(self) -> None:
        self.flexMin = 0.0

    def resetMax(self) -> None:
        self.flexMax = 1.0


class TrackerResetsHandler:
    """Full reset, yaw reset, mounting reset, and drift compensation (TrackerResetsHandler.kt)."""

    _HALF_HORIZONTAL: Quaternion = EulerAngles(EulerOrder.YZX, 0.0, _PI, 0.0).toQuaternion()

    __slots__ = (
        "tracker",
        "_driftAmount",
        "_averagedDriftQuat",
        "_rotationSinceReset",
        "_driftQuats",
        "_driftTimes",
        "_driftCapacity",
        "_totalDriftTime",
        "_driftSince",
        "_timeAtLastReset",
        "_compensateDrift",
        "_driftPrediction",
        "_driftCompensationEnabled",
        "armsResetMode",
        "yawResetSmoothTime",
        "saveMountingReset",
        "resetHmdPitch",
        "allowDriftCompensation",
        "lastResetQuaternion",
        "_mountingOrientation",
        "_gyroFix",
        "_attachmentFix",
        "_mountRotFix",
        "_yawFix",
        "_constraintFix",
        "_tposeDownFix",
        "_gyroFixNoMounting",
        "_attachmentFixNoMounting",
        "_yawFixZeroReference",
        "_cachedLeftFix",
        "_cachedLeftIsIdentity",
        "referenceFixGeneration",
    )

    def __init__(self, tracker: Tracker) -> None:
        self.tracker: Tracker = tracker
        self._driftAmount: float = 0.0
        self._averagedDriftQuat: Quaternion = Quaternion.IDENTITY
        self._rotationSinceReset: Quaternion = Quaternion.IDENTITY
        self._driftQuats: list[Quaternion] = []
        self._driftTimes: list[int] = []
        self._driftCapacity: int = 0

        self._totalDriftTime: int = 0
        self._driftSince: int = 0
        self._timeAtLastReset: int = 0
        self._compensateDrift: bool = False
        self._driftPrediction: bool = False
        self._driftCompensationEnabled: bool = False

        self.armsResetMode: ArmsResetModes = ArmsResetModes.BACK
        self.yawResetSmoothTime: float = 0.0
        self.saveMountingReset: bool = False
        self.resetHmdPitch: bool = False
        self.allowDriftCompensation: bool = False
        self.lastResetQuaternion: Optional[Quaternion] = None

        self._mountingOrientation: Quaternion = self._HALF_HORIZONTAL
        self._gyroFix: Quaternion = Quaternion.IDENTITY
        self._attachmentFix: Quaternion = Quaternion.IDENTITY
        self._mountRotFix: Quaternion = Quaternion.IDENTITY
        self._yawFix: Quaternion = Quaternion.IDENTITY
        self._constraintFix: Quaternion = Quaternion.IDENTITY
        self._tposeDownFix: Quaternion = Quaternion.IDENTITY

        self._gyroFixNoMounting: Quaternion = Quaternion.IDENTITY
        self._attachmentFixNoMounting: Quaternion = Quaternion.IDENTITY
        self._yawFixZeroReference: Quaternion = Quaternion.IDENTITY

        self._cachedLeftFix: Quaternion = Quaternion.IDENTITY
        self._cachedLeftIsIdentity: bool = True
        self.referenceFixGeneration: int = 0

    @property
    def hasResetApplied(self) -> bool:
        # TrackerResetsHandler.kt L54-55
        return self.lastResetQuaternion is not None

    @property
    def isDriftCompensationActive(self) -> bool:
        # TrackerResetsHandler.kt L212-213
        return self._driftCompensationEnabled and self._totalDriftTime > 0

    @staticmethod
    def _is_exact_identity(q: Quaternion) -> bool:
        return q.w == 1.0 and q.x == 0.0 and q.y == 0.0 and q.z == 0.0

    def _update_cached_left_fix(self) -> None:
        # TrackerResetsHandler.kt L221-226
        left = self._constraintFix * self._yawFix * self._mountRotFix.inv() * self._gyroFix
        self._cachedLeftFix = left
        self._cachedLeftIsIdentity = self._is_exact_identity(left)
        self.referenceFixGeneration += 1

    @property
    def mountingOrientation(self) -> Quaternion:
        return self._mountingOrientation

    @mountingOrientation.setter
    def mountingOrientation(self, value: Quaternion) -> None:
        # TrackerResetsHandler.kt L58-71
        self._mountingOrientation = value
        self.referenceFixGeneration += 1
        self.clearMounting()

    @property
    def gyroFix(self) -> Quaternion:
        return self._gyroFix

    @gyroFix.setter
    def gyroFix(self, value: Quaternion) -> None:
        self._gyroFix = value
        self._update_cached_left_fix()

    @property
    def attachmentFix(self) -> Quaternion:
        return self._attachmentFix

    @attachmentFix.setter
    def attachmentFix(self, value: Quaternion) -> None:
        self._attachmentFix = value
        self.referenceFixGeneration += 1

    @property
    def mountRotFix(self) -> Quaternion:
        return self._mountRotFix

    @mountRotFix.setter
    def mountRotFix(self, value: Quaternion) -> None:
        self._mountRotFix = value
        self._update_cached_left_fix()

    @property
    def yawFix(self) -> Quaternion:
        return self._yawFix

    @yawFix.setter
    def yawFix(self, value: Quaternion) -> None:
        self._yawFix = value
        self._update_cached_left_fix()

    @property
    def constraintFix(self) -> Quaternion:
        return self._constraintFix

    @constraintFix.setter
    def constraintFix(self, value: Quaternion) -> None:
        self._constraintFix = value
        self._update_cached_left_fix()

    @property
    def tposeDownFix(self) -> Quaternion:
        return self._tposeDownFix

    @tposeDownFix.setter
    def tposeDownFix(self, value: Quaternion) -> None:
        self._tposeDownFix = value
        self.referenceFixGeneration += 1

    def readDriftCompensationConfig(
        self,
        config: DriftCompensationConfig,
        allTrackers: Optional[Iterable[Tracker]] = None,
    ) -> None:
        # TrackerResetsHandler.kt L231-250 (note Kotlin L232 disables compensateDrift=false)
        self._compensateDrift = False
        self._driftPrediction = config.prediction
        self._driftAmount = config.amount
        if self._compensateDrift and config.maxResets != self._driftCapacity:
            self._driftCapacity = config.maxResets
            self._driftQuats = []
            self._driftTimes = []
        self.refreshDriftCompensationEnabled(allTrackers)

    def clearDriftCompensation(self) -> None:
        # TrackerResetsHandler.kt L255-268
        self._driftSince = 0
        self._totalDriftTime = 0
        self._timeAtLastReset = 0
        self._driftQuats.clear()
        self._driftTimes.clear()

    def refreshDriftCompensationEnabled(
        self, allTrackers: Optional[Iterable[Tracker]] = None
    ) -> None:
        # TrackerResetsHandler.kt L274-289
        has_non_imu_head = False
        if allTrackers is not None:
            has_non_imu_head = (
                TrackerUtils.getNonInternalNonImuTrackerForBodyPosition(
                    allTrackers, TrackerPosition.HEAD
                )
                is not None
            )
        self._driftCompensationEnabled = (
            self._compensateDrift and self.allowDriftCompensation and has_non_imu_head
        )

    def readResetConfig(self, config: ResetsConfig) -> None:
        # TrackerResetsHandler.kt L294-299
        self.armsResetMode = config.mode
        self.yawResetSmoothTime = config.yawResetSmoothTime
        self.saveMountingReset = config.saveMountingReset
        self.resetHmdPitch = config.resetHmdPitch

    def trySetMountingReset(self, quat: Quaternion) -> None:
        if self.saveMountingReset:
            self.mountRotFix = quat

    def getReferenceAdjustedDriftRotationFrom(
        self, rotation: Quaternion, now_ms: Optional[int] = None
    ) -> Quaternion:
        # TrackerResetsHandler.kt L311
        return self._adjust_to_drift(self._adjust_to_reference(rotation), now_ms)

    def getIdentityAdjustedDriftRotationFrom(
        self, rotation: Quaternion, now_ms: Optional[int] = None
    ) -> Quaternion:
        # TrackerResetsHandler.kt L317
        return self._adjust_to_drift(self._adjust_to_identity(rotation), now_ms)

    def getReferenceAdjustedAccel(self, rawRot: Quaternion, accel: Vector3) -> Vector3:
        # TrackerResetsHandler.kt L327
        return rawRot.sandwich(accel)

    def getWorldHeadingFix(self, now_ms: Optional[int] = None) -> Quaternion:
        # TrackerResetsHandler.kt L334-349
        return self._adjust_to_drift(self._cachedLeftFix, now_ms)

    def getWorldAdjustedAccel(
        self, accel: Vector3, now_ms: Optional[int] = None
    ) -> Vector3:
        # TrackerResetsHandler.kt L364-382
        if accel.x == 0.0 and accel.y == 0.0 and accel.z == 0.0:
            return Vector3.NULL
        if self._cachedLeftIsIdentity and not self.isDriftCompensationActive:
            return accel
        return self._adjust_to_drift(self._cachedLeftFix, now_ms).sandwich(accel)

    def applyPlayspaceYawShift(
        self, deltaYawRad: float, reference: Quaternion = Quaternion.IDENTITY
    ) -> None:
        # TrackerResetsHandler.kt L403-415
        if not math.isfinite(deltaYawRad) or abs(deltaYawRad) < 1e-6:
            return
        if self.tracker.trackerDataType in (
            TrackerDataType.FLEX_RESISTANCE,
            TrackerDataType.FLEX_ANGLE,
        ):
            return
        q_shift = _quat_rot_y(deltaYawRad)
        self.yawFix = (q_shift * self._yawFix).unit()
        self.tracker.resetFilteringQuats(reference)

    def _adjust_to_reference(self, rotation: Quaternion) -> Quaternion:
        is_hmd_head = (
            self.tracker.isHmd and self.tracker.trackerPosition == TrackerPosition.HEAD
        )
        return self.adjustToReferenceWithHmdFlag(rotation, is_hmd_head)

    def adjustToReferenceWithHmdFlag(
        self, rotation: Quaternion, isHmdHead: bool
    ) -> Quaternion:
        # TrackerResetsHandler.kt L424-448 (exact multiplication order!)
        rot = rotation
        if not isHmdHead:
            rot = rot * self._mountingOrientation
        rot = self._gyroFix * rot
        rot = rot * self._attachmentFix
        rot = self._mountRotFix.inv() * (rot * self._mountRotFix)
        rot = rot * self._tposeDownFix
        rot = self._yawFix * rot
        rot = self._constraintFix * rot
        return rot

    def _adjust_to_identity(self, rotation: Quaternion) -> Quaternion:
        # TrackerResetsHandler.kt L496-503
        rot = self._gyroFixNoMounting * rotation
        rot = rot * self._attachmentFixNoMounting
        rot = self._yawFixZeroReference * rot
        rot = self._constraintFix * rot
        return rot

    def _adjust_to_drift(
        self, rotation: Quaternion, now_ms: Optional[int] = None
    ) -> Quaternion:
        # TrackerResetsHandler.kt L509-535
        if not self._driftCompensationEnabled or self._totalDriftTime <= 0:
            return rotation
        t_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        drift_ratio = float(t_ms - self._driftSince) / float(self._totalDriftTime)
        if not self._driftPrediction:
            drift_ratio = min(1.0, drift_ratio)
        return _quat_pow(self._averagedDriftQuat, self._driftAmount * drift_ratio) * rotation

    def resetFull(self, reference: Quaternion, now_ms: Optional[int] = None) -> None:
        # TrackerResetsHandler.kt L567-647
        self.constraintFix = Quaternion.IDENTITY

        if self.tracker.trackerDataType == TrackerDataType.FLEX_RESISTANCE:
            self.tracker.trackerFlexHandler.resetMin()
            self._post_process_reset_full(reference)
            return
        if self.tracker.trackerDataType == TrackerDataType.FLEX_ANGLE:
            self._post_process_reset_full(reference)
            return

        pos = self.tracker.trackerPosition
        if (
            pos is not None
            and (pos.isLeftArm() or pos.isLeftFinger())
            and self.armsResetMode == ArmsResetModes.TPOSE_DOWN
        ):
            self.tposeDownFix = EulerAngles(EulerOrder.YZX, 0.0, 0.0, -_HALF_PI).toQuaternion()
        elif (
            pos is not None
            and (pos.isRightArm() or pos.isRightFinger())
            and self.armsResetMode == ArmsResetModes.TPOSE_DOWN
        ):
            self.tposeDownFix = EulerAngles(EulerOrder.YZX, 0.0, 0.0, _HALF_PI).toQuaternion()
        else:
            self.tposeDownFix = Quaternion.IDENTITY

        raw_rot = self.tracker.getRawRotation()
        old_rot = self._adjust_to_reference(raw_rot)
        self.lastResetQuaternion = old_rot

        mounting_adjusted_rot = raw_rot * self._mountingOrientation

        if self.tracker.allowMounting or (
            pos == TrackerPosition.HEAD and not self.tracker.isHmd
        ):
            if self.tracker.isComputed:
                self.gyroFix = self._fix_gyroscope(raw_rot)
            else:
                self.gyroFix = self._fix_gyroscope(mounting_adjusted_rot * self._tposeDownFix)

        if self.tracker.isComputed and pos != TrackerPosition.HEAD:
            self.mountRotFix = self._get_yaw_quaternion(reference)

        if pos == TrackerPosition.HEAD and self.tracker.isHmd:
            if self.resetHmdPitch:
                rot_buf = self._get_yaw_quaternion(raw_rot).inv() * raw_rot
                self.attachmentFix = Quaternion(rot_buf.w, -rot_buf.x, 0.0, 0.0).unit()
            else:
                self.attachmentFix = Quaternion.IDENTITY
        else:
            self.attachmentFix = self._fix_attachment(mounting_adjusted_rot)

        if self._tposeDownFix != Quaternion.IDENTITY and self.tracker.allowMounting:
            self.attachmentFix = self._attachmentFix * self._HALF_HORIZONTAL

        self.makeIdentityAdjustmentQuatsFull()

        if pos != TrackerPosition.HEAD or not self.tracker.isComputed:
            self.yawFix = self._fix_yaw(mounting_adjusted_rot, reference)
            self.tracker.yawResetSmoothing.reset()

        self._calculate_drift(old_rot, now_ms)
        self.tracker.stayAligned.reset()
        self._post_process_reset_full(reference)

    def _post_process_reset_full(self, reference: Quaternion) -> None:
        if self.tracker.needReset:
            self.tracker.needReset = False
        self.tracker.resetFilteringQuats(reference)

    def resetYaw(self, reference: Quaternion, now_ms: Optional[int] = None) -> None:
        # TrackerResetsHandler.kt L663-701
        self.constraintFix = Quaternion.IDENTITY

        if self.tracker.trackerDataType in (
            TrackerDataType.FLEX_RESISTANCE,
            TrackerDataType.FLEX_ANGLE,
        ):
            return

        raw_rot = self.tracker.getRawRotation()
        old_rot = self._adjust_to_reference(raw_rot)
        self.lastResetQuaternion = old_rot

        yaw_fix_old = self._yawFix
        self.yawFix = self._fix_yaw(raw_rot * self._mountingOrientation, reference)
        self.tracker.yawResetSmoothing.reset()

        self.makeIdentityAdjustmentQuatsYaw()
        self._calculate_drift(old_rot, now_ms)

        if self.yawResetSmoothTime > 0.0:
            self.tracker.yawResetSmoothing.interpolate(
                start=yaw_fix_old / self._yawFix,
                end=Quaternion.IDENTITY,
                interval=self.yawResetSmoothTime,
            )

        self.tracker.stayAligned.reset()
        self.tracker.resetFilteringQuats(reference)

    def resetMounting(
        self, reference: Quaternion, now_ms: Optional[int] = None
    ) -> None:
        # TrackerResetsHandler.kt L707-764
        if self.tracker.trackerDataType == TrackerDataType.FLEX_RESISTANCE:
            self.tracker.trackerFlexHandler.resetMax()
            self.tracker.resetFilteringQuats(reference)
            return
        if self.tracker.trackerDataType == TrackerDataType.FLEX_ANGLE:
            return

        self.constraintFix = Quaternion.IDENTITY

        rot_buf = self._adjust_to_drift(
            self.tracker.getRawRotation() * self._mountingOrientation, now_ms
        )
        rot_buf = self._gyroFix * rot_buf
        rot_buf = rot_buf * self._attachmentFix
        rot_buf = self._yawFix * rot_buf

        rot_buf = reference.project(Vector3.POS_Y).inv().unit() * rot_buf
        rot_vector = rot_buf.sandwich(Vector3.POS_Y)
        yaw_angle = math.atan2(rot_vector.x, rot_vector.z)

        pos = self.tracker.trackerPosition
        is_left_arm = pos.isLeftArm() if pos is not None else False
        is_right_arm = pos.isRightArm() if pos is not None else False
        is_left_lower = pos.isLeftLowerArm() if pos is not None else False
        is_right_lower = pos.isRightLowerArm() if pos is not None else False
        is_left_finger = pos.isLeftFinger() if pos is not None else False
        is_right_finger = pos.isRightFinger() if pos is not None else False
        is_thigh = pos.isThigh() if pos is not None else False

        if (
            (is_left_arm and self.armsResetMode == ArmsResetModes.TPOSE_DOWN)
            or (is_right_arm and self.armsResetMode == ArmsResetModes.TPOSE_UP)
            or is_left_finger
        ):
            yaw_angle -= _HALF_PI
        if (
            (is_left_arm and self.armsResetMode == ArmsResetModes.TPOSE_UP)
            or (is_right_arm and self.armsResetMode == ArmsResetModes.TPOSE_DOWN)
            or is_right_finger
        ):
            yaw_angle += _HALF_PI

        is_lower_arm_back = self.armsResetMode == ArmsResetModes.BACK and (
            is_left_lower or is_right_lower
        )
        is_arm_forward = self.armsResetMode == ArmsResetModes.FORWARD and (
            is_left_arm or is_right_arm
        )
        if not is_thigh and not is_arm_forward and not is_lower_arm_back:
            yaw_angle -= _PI

        self.mountRotFix = EulerAngles(EulerOrder.YZX, 0.0, yaw_angle, 0.0).toQuaternion()
        self.tracker.resetFilteringQuats(reference)

    def applyContinuousMountingFromStand(
        self,
        qRawStand: Quaternion,
        hmdYawStandRad: float,
        mountPhiRad: float,
        now_ms: Optional[int] = None,
    ) -> None:
        # TrackerResetsHandler.kt L777-841
        if self.tracker.trackerDataType in (
            TrackerDataType.FLEX_RESISTANCE,
            TrackerDataType.FLEX_ANGLE,
        ):
            return

        self.constraintFix = Quaternion.IDENTITY
        self.tposeDownFix = Quaternion.IDENTITY

        q_stand_unit = qRawStand.unit()
        mounting_adjusted_stand = q_stand_unit * self._mountingOrientation
        pos = self.tracker.trackerPosition

        if self.tracker.allowMounting or (
            pos == TrackerPosition.HEAD and not self.tracker.isHmd
        ):
            if self.tracker.isComputed:
                self.gyroFix = self._fix_gyroscope(q_stand_unit)
            else:
                self.gyroFix = self._fix_gyroscope(mounting_adjusted_stand)

        self.attachmentFix = self._fix_attachment(mounting_adjusted_stand)
        self.mountRotFix = (
            self._gyroFix
            * EulerAngles(EulerOrder.YZX, 0.0, -mountPhiRad, 0.0).toQuaternion()
        ).unit()

        self._gyroFixNoMounting = self._fix_gyroscope(q_stand_unit)
        self._attachmentFixNoMounting = (self._gyroFixNoMounting * q_stand_unit).inv()
        self._yawFixZeroReference = Quaternion.IDENTITY

        ref_stand = EulerAngles(EulerOrder.YZX, 0.0, hmdYawStandRad, 0.0).toQuaternion()
        if pos != TrackerPosition.HEAD or not self.tracker.isComputed:
            self.yawFix = self._fix_yaw(mounting_adjusted_stand, ref_stand)
            self.tracker.yawResetSmoothing.reset()

        t_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        self._timeAtLastReset = t_ms
        self._driftSince = t_ms
        self.lastResetQuaternion = self._adjust_to_reference(self.tracker.getRawRotation())

        self.tracker.stayAligned.reset()
        if self.tracker.needReset:
            self.tracker.needReset = False
        self.tracker.resetFilteringQuats(ref_stand)

    def updateConstraintFix(self, correctedRotation: Quaternion) -> None:
        # TrackerResetsHandler.kt L846-850
        self.constraintFix = self._constraintFix * correctedRotation

    def clearMounting(self) -> None:
        # TrackerResetsHandler.kt L852-854
        self.mountRotFix = Quaternion.IDENTITY

    def makeIdentityFix(self) -> None:
        """Convenience alias for makeIdentityAdjustmentQuatsFull."""
        self.makeIdentityAdjustmentQuatsFull()

    def makeIdentityAdjustmentQuatsFull(self) -> None:
        # TrackerResetsHandler.kt L876-881
        sensor_rot = self.tracker.getRawRotation()
        self._gyroFixNoMounting = self._fix_gyroscope(sensor_rot)
        self._attachmentFixNoMounting = (self._gyroFixNoMounting * sensor_rot).inv()
        self._yawFixZeroReference = Quaternion.IDENTITY

    def makeIdentityAdjustmentQuatsYaw(self) -> None:
        # TrackerResetsHandler.kt L883-888
        sensor_rot = self._gyroFixNoMounting * self.tracker.getRawRotation()
        sensor_rot = sensor_rot * self._attachmentFixNoMounting
        self._yawFixZeroReference = self._fix_gyroscope(sensor_rot)

    def _fix_gyroscope(self, sensorRotation: Quaternion) -> Quaternion:
        # TrackerResetsHandler.kt L856
        return self._get_yaw_quaternion(sensorRotation).inv()

    def _fix_attachment(self, sensorRotation: Quaternion) -> Quaternion:
        # TrackerResetsHandler.kt L858
        return (self._gyroFix * sensorRotation).inv()

    def _fix_yaw(self, sensorRotation: Quaternion, reference: Quaternion) -> Quaternion:
        # TrackerResetsHandler.kt L860-866
        rot = self._gyroFix * sensorRotation
        rot = rot * self._attachmentFix
        rot = self._mountRotFix.inv() * (rot * self._mountRotFix)
        rot = self._get_yaw_quaternion(rot)
        return rot.inv() * reference.project(Vector3.POS_Y).unit()

    @staticmethod
    def _get_yaw_quaternion(rot: Quaternion) -> Quaternion:
        # TrackerResetsHandler.kt L874
        return (
            EulerAngles(EulerOrder.YZX, 0.0, rot.toEulerAngles(EulerOrder.YZX).y, 0.0)
            .toQuaternion()
            .twinNearest(rot)
        )

    def _calculate_drift(
        self, beforeQuat: Quaternion, now_ms: Optional[int] = None
    ) -> None:
        # TrackerResetsHandler.kt L894-998
        if not self._driftCompensationEnabled:
            return
        t_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        rot_quat = self._adjust_to_reference(self.tracker.getRawRotation())

        if self._driftSince > 0 and (t_ms - self._timeAtLastReset) > DRIFT_COOLDOWN_MS:
            if self._driftCapacity > 0 and len(self._driftQuats) == self._driftCapacity:
                self._driftQuats.pop(0)
                self._driftTimes.pop(0)
            self._driftQuats.append(
                self._get_yaw_quaternion(rot_quat) / self._get_yaw_quaternion(beforeQuat)
            )
            self._driftTimes.append(t_ms - self._driftSince)
            new_total = sum(self._driftTimes)
            weights = self._compute_drift_weights(self._driftTimes, new_total)
            self._totalDriftTime = new_total
            self._averagedDriftQuat = self._from_averaged_quaternions(
                self._driftQuats, weights
            )
            self._driftSince = t_ms
            self._rotationSinceReset = self._driftQuats[-1]
            self._timeAtLastReset = t_ms
        elif (t_ms - self._timeAtLastReset) < DRIFT_COOLDOWN_MS and len(self._driftQuats) > 0:
            self._rotationSinceReset = self._rotationSinceReset * (
                self._get_yaw_quaternion(rot_quat) / self._get_yaw_quaternion(beforeQuat)
            )
            self._driftQuats[-1] = self._rotationSinceReset
            self._driftTimes[-1] = self._driftTimes[-1] + (t_ms - self._driftSince)
            new_total = sum(self._driftTimes)
            weights = self._compute_drift_weights(self._driftTimes, new_total)
            self._totalDriftTime = new_total
            self._averagedDriftQuat = self._from_averaged_quaternions(
                self._driftQuats, weights
            )
            self._driftSince = t_ms
        else:
            self._timeAtLastReset = t_ms
            self._driftSince = t_ms

    @staticmethod
    def _compute_drift_weights(driftTimes: list[int], total: int) -> np.ndarray:
        n = len(driftTimes)
        w = np.array(driftTimes, dtype=np.float64) / float(max(total, 1))
        for i in range(n - 1, 0, -1):
            delta = w[i - 1] / float(n)
            w[i] += delta
            w[i - 1] -= delta
        return w

    @staticmethod
    def _from_averaged_quaternions(
        qn: list[Quaternion], weights: np.ndarray
    ) -> Quaternion:
        # TrackerResetsHandler.kt L1004-1013
        total = np.zeros((3, 3), dtype=np.float64)
        for i, q in enumerate(qn):
            total += q.to_mat3().to_numpy() * float(weights[i])
        return Matrix3.from_numpy(total).toQuaternion()


class Tracker:
    """Generic input/output tracker mirroring dev.slimevr.tracking.trackers.Tracker (Tracker.kt)."""

    __slots__ = (
        "device",
        "id",
        "name",
        "displayName",
        "_trackerPosition",
        "trackerNum",
        "hasPosition",
        "hasRotation",
        "hasAcceleration",
        "userEditable",
        "isInternal",
        "isComputed",
        "imuType",
        "usesTimeout",
        "allowFiltering",
        "allowReset",
        "allowMounting",
        "allowVelocity",
        "isHmd",
        "needReset",
        "trackRotDirection",
        "magStatus",
        "trackerDataType",
        "usesSleep",
        "hasAdjustedRotation",
        "isExternal6DofOpticalFlag",
        "isPhysicalBodyImuBaseFlag",
        "isPhysicalImuWithAccelFlag",
        "accelPolarityOp",
        "accelPolarityTrusted",
        "lastDataTickNs",
        "nominalDataIntervalMs",
        "_prevNominalTickNs",
        "_timeAtLastUpdateMs",
        "_timeScheduledSleepMs",
        "_rotation",
        "_cachedPhysRawRot",
        "_cachedPhysRot",
        "_cachedPhysFixGen",
        "_cachedPhysIsHmdHead",
        "_acceleration",
        "_velocity",
        "_magVector",
        "_velPrevNs",
        "_velPrevPos",
        "position",
        "resetsHandler",
        "filteringHandler",
        "trackerFlexHandler",
        "stayAligned",
        "yawResetSmoothing",
        "_status",
        "batteryVoltage",
        "batteryLevel",
        "batteryRemainingRuntime",
        "ping",
        "signalStrength",
        "temperature",
        "button",
        "packetsReceived",
        "packetsLost",
        "packetLoss",
        "customName",
        "hasCompletedRestCalibration",
    )

    def __init__(
        self,
        device: Optional[object] = None,
        id: int = 0,
        name: str = "",
        displayName: Optional[str] = None,
        trackerPosition: Optional[TrackerPosition] = None,
        trackerNum: Optional[int] = None,
        hasPosition: bool = False,
        hasRotation: bool = False,
        hasAcceleration: bool = False,
        userEditable: bool = False,
        isInternal: bool = False,
        isComputed: bool = False,
        imuType: Optional[IMUType] = None,
        usesTimeout: bool = False,
        allowFiltering: bool = False,
        allowReset: bool = False,
        allowMounting: bool = False,
        allowVelocity: bool = False,
        isHmd: bool = False,
        needReset: bool = False,
        trackRotDirection: bool = True,
        magStatus: MagnetometerStatus = MagnetometerStatus.NOT_SUPPORTED,
        trackerDataType: TrackerDataType = TrackerDataType.ROTATION,
        usesSleep: bool = False,
        status: TrackerStatus = TrackerStatus.DISCONNECTED,
    ) -> None:
        if allowReset and not hasRotation:
            raise ValueError("If allowReset is True, then hasRotation must also be True")
        if allowMounting and not allowReset:
            raise ValueError("If allowMounting is True, then allowReset must also be True")
        if isHmd and not hasPosition:
            raise ValueError("If isHmd is True, then hasPosition must also be True")

        self.device: Optional[object] = device
        self.id: int = int(id)
        self.name: str = name
        self.displayName: str = f"Tracker #{self.id}" if displayName is None else displayName
        self._trackerPosition: Optional[TrackerPosition] = trackerPosition
        self.trackerNum: int = self.id if trackerNum is None else int(trackerNum)

        self.hasPosition: bool = bool(hasPosition)
        self.hasRotation: bool = bool(hasRotation)
        self.hasAcceleration: bool = bool(hasAcceleration)
        self.userEditable: bool = bool(userEditable)
        self.isInternal: bool = bool(isInternal)
        self.isComputed: bool = bool(isComputed)
        self.imuType: Optional[IMUType] = imuType
        self.usesTimeout: bool = bool(usesTimeout)
        self.allowFiltering: bool = bool(allowFiltering)
        self.allowReset: bool = bool(allowReset)
        self.allowMounting: bool = bool(allowMounting)
        self.allowVelocity: bool = bool(allowVelocity)
        self.isHmd: bool = bool(isHmd)
        self.needReset: bool = bool(needReset)
        self.trackRotDirection: bool = bool(trackRotDirection)
        self.magStatus: MagnetometerStatus = magStatus
        self.trackerDataType: TrackerDataType = trackerDataType
        self.usesSleep: bool = bool(usesSleep)

        # Tracker.kt L253
        self.hasAdjustedRotation: bool = self.hasRotation and (
            self.allowFiltering or self.allowReset
        )

        # Precomputed immutable capability flags (Tracker.kt L145-162)
        self.isExternal6DofOpticalFlag: bool = (
            (not self.isInternal)
            and (not self.isHmd)
            and self.hasRotation
            and (self.hasPosition or self.isComputed)
            and not (self.imuType is not None and self.trackerDataType == TrackerDataType.ROTATION)
        )
        self.isPhysicalBodyImuBaseFlag: bool = (
            (not self.isInternal)
            and (not self.isHmd)
            and (not self.isComputed)
            and (not self.hasPosition)
            and self.hasRotation
            and self.trackerDataType == TrackerDataType.ROTATION
            and (self.device is None or self.imuType is not None)
        )
        self.isPhysicalImuWithAccelFlag: bool = (
            self.isPhysicalBodyImuBaseFlag and self.hasAcceleration
        )

        # Runtime polarity normalization state (Tracker.kt L135-142)
        self.accelPolarityOp: int = 0
        self.accelPolarityTrusted: bool = True

        # Packet timing & rate-adaptive staleness (Tracker.kt L119-128)
        self.lastDataTickNs: int = 0
        self.nominalDataIntervalMs: float = 0.0
        self._prevNominalTickNs: int = 0
        self._timeAtLastUpdateMs: int = int(time.time() * 1000)
        self._timeScheduledSleepMs: int = (1 << 63) - 1

        # Pose & physics cache (Tracker.kt L167-195)
        self._rotation: Quaternion = Quaternion.IDENTITY
        self._cachedPhysRawRot: Quaternion = Quaternion.IDENTITY
        self._cachedPhysRot: Quaternion = Quaternion.IDENTITY
        self._cachedPhysFixGen: int = -1
        self._cachedPhysIsHmdHead: bool = False

        self._acceleration: Vector3 = Vector3.NULL
        self._velocity: Vector3 = Vector3.NULL
        self._magVector: Vector3 = Vector3.NULL
        self._velPrevNs: Optional[int] = None
        self._velPrevPos: Vector3 = Vector3.NULL
        self.position: Vector3 = Vector3.NULL

        self.resetsHandler: TrackerResetsHandler = TrackerResetsHandler(self)
        self.filteringHandler: TrackerFilteringHandler = TrackerFilteringHandler()
        self.trackerFlexHandler: TrackerFlexHandler = TrackerFlexHandler(self)
        self.stayAligned: StayAlignedTrackerState = StayAlignedTrackerState(self)
        self.yawResetSmoothing: InterpolationHandler = InterpolationHandler()

        self._status: TrackerStatus = status

        self.batteryVoltage: Optional[float] = None
        self.batteryLevel: Optional[float] = None
        self.batteryRemainingRuntime: Optional[int] = None
        self.ping: Optional[int] = None
        self.signalStrength: Optional[int] = None
        self.temperature: Optional[float] = None
        self.button: Optional[int] = None
        self.packetsReceived: Optional[int] = None
        self.packetsLost: Optional[int] = None
        self.packetLoss: Optional[float] = None
        self.customName: Optional[str] = None
        self.hasCompletedRestCalibration: Optional[bool] = None

    @property
    def status(self) -> TrackerStatus:
        return self._status

    @status.setter
    def status(self, new: TrackerStatus) -> None:
        # Tracker.kt L222-228
        old = self._status
        if old == new:
            return
        self._status = new
        if self.allowReset and (not old.reset) and new.reset and (not self.needReset):
            self.needReset = True

    @property
    def trackerPosition(self) -> Optional[TrackerPosition]:
        return self._trackerPosition

    @trackerPosition.setter
    def trackerPosition(self, new: Optional[TrackerPosition]) -> None:
        # Tracker.kt L239-250
        old = self._trackerPosition
        if old == new:
            return
        self._trackerPosition = new
        if self.allowReset and not self.needReset:
            self.needReset = True
        if not self.isInternal and new is not None and new != TrackerPosition.NONE:
            self.resetsHandler.mountingOrientation = new.defaultMounting()

    @property
    def needsReset(self) -> bool:
        """Alias for Kotlin `needReset`."""
        return self.needReset

    @needsReset.setter
    def needsReset(self, value: bool) -> None:
        self.needReset = bool(value)

    @property
    def needsMounting(self) -> bool:
        """Alias for Kotlin `allowMounting`."""
        return self.allowMounting

    @needsMounting.setter
    def needsMounting(self, value: bool) -> None:
        self.allowMounting = bool(value)

    @property
    def hasVelocity(self) -> bool:
        # Tracker.kt L730-731
        return self.allowVelocity and self._velocity != Vector3.NULL

    def tick(
        self,
        deltaTime: float,
        now_ms: Optional[int] = None,
        now_ns: Optional[int] = None,
    ) -> None:
        # Tracker.kt L342-363
        if self.usesTimeout or self.usesSleep:
            t_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
            if self.usesTimeout:
                if t_ms - self._timeAtLastUpdateMs > DISCONNECT_MS:
                    self.status = TrackerStatus.DISCONNECTED
                elif t_ms - self._timeAtLastUpdateMs > TIMEOUT_MS:
                    self.status = TrackerStatus.TIMED_OUT
            if self.usesSleep and self._status != TrackerStatus.DISCONNECTED:
                if (
                    t_ms > self._timeScheduledSleepMs
                    or t_ms - self._timeAtLastUpdateMs > TIMEOUT_MS
                ):
                    self.status = TrackerStatus.TIMED_OUT

        self.filteringHandler.update(deltaTime)
        self.yawResetSmoothing.tick(deltaTime)
        self.stayAligned.update(now_ns=now_ns)

    def dataTick(
        self, now_ns: Optional[int] = None, now_ms: Optional[int] = None
    ) -> None:
        # Tracker.kt L369-387
        t_ns = _monotonic_ns() if now_ns is None else (now_ns if type(now_ns) is int else int(now_ns))
        self._timeAtLastUpdateMs = (
            (t_ns // 1_000_000) if now_ms is None else int(now_ms)
        )
        prev_ns = self._prevNominalTickNs
        self._prevNominalTickNs = t_ns
        self.lastDataTickNs = t_ns
        if prev_ns > 0:
            dt_ms = (t_ns - prev_ns) * 1e-6
            if 1.0 <= dt_ms <= 40.0:
                cur = self.nominalDataIntervalMs
                self.nominalDataIntervalMs = (
                    dt_ms if cur <= 0.0 else cur + 0.05 * (dt_ms - cur)
                )
        if self.trackRotDirection:
            self.filteringHandler.dataTick(self.getAdjustedRotation())

    def heartbeat(
        self, now_ns: Optional[int] = None, now_ms: Optional[int] = None
    ) -> None:
        # Tracker.kt L418-420: updates keepalive timestamp without touching lastDataTickNs
        if now_ms is not None:
            self._timeAtLastUpdateMs = int(now_ms)
        elif now_ns is not None:
            self._timeAtLastUpdateMs = int(now_ns) // 1_000_000
        else:
            self._timeAtLastUpdateMs = int(time.time() * 1000)

    def softPacketAgeMs(self) -> float:
        # Tracker.kt L392-396
        dt_ms = float(self.nominalDataIntervalMs)
        if dt_ms <= 0.0:
            return 20.0
        val = 1.8 * dt_ms + 8.0
        if val < 20.0:
            return 20.0
        if val > 55.0:
            return 55.0
        return val

    def hardPacketAgeMs(self) -> float:
        # Tracker.kt L401-405
        dt_ms = float(self.nominalDataIntervalMs)
        if dt_ms <= 0.0:
            return 50.0
        val = 3.0 * dt_ms + 20.0
        if val < 50.0:
            return 50.0
        if val > 120.0:
            return 120.0
        return val

    def hasFreshData(
        self, now_ns: Optional[int] = None, max_age_ms: Optional[float] = None
    ) -> bool:
        """True iff status.sendData and latest packet age is within threshold."""
        if not self._status.sendData:
            return False
        if self.lastDataTickNs <= 0:
            return False
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        age_ms = (t_ns - self.lastDataTickNs) * 1e-6
        limit_ms = self.hardPacketAgeMs() if max_age_ms is None else float(max_age_ms)
        return age_ms <= limit_ms

    def resetAccelPolarity(self) -> None:
        # Tracker.kt L410-413
        self.accelPolarityOp = 0
        self.accelPolarityTrusted = True

    def getAdjustedRotation(self) -> Quaternion:
        # Tracker.kt L477-492
        rot = self._rotation
        sa = self.stayAligned
        if not sa.hideCorrection:
            yc = sa.yawCorrection
            if yc is not _ANGLE_ZERO and yc != _ANGLE_ZERO:
                rot = _quat_rot_y(yc.toRad()) * rot
        if (
            self.allowReset
            and not (self.isComputed and self.isInternal)
            and self.trackerDataType == TrackerDataType.ROTATION
        ):
            return self.resetsHandler.getReferenceAdjustedDriftRotationFrom(rot)
        return rot

    def getAdjustedRotationForceStayAligned(self) -> Quaternion:
        # Tracker.kt L499-512
        rot = _quat_rot_y(self.stayAligned.yawCorrection.toRad()) * self._rotation
        if (
            self.allowReset
            and not (self.isComputed and self.isInternal)
            and self.trackerDataType == TrackerDataType.ROTATION
        ):
            return self.resetsHandler.getReferenceAdjustedDriftRotationFrom(rot)
        return rot

    def updateDerivedVelocity(self, now_ns: Optional[int] = None) -> None:
        # Tracker.kt L519-545
        if not self.allowVelocity or not self.hasPosition:
            self._velPrevNs = None
            self._velocity = _V3_NULL
            return
        pos = self.position
        t_ns = _monotonic_ns() if now_ns is None else (now_ns if type(now_ns) is int else int(now_ns))
        prev_ns = self._velPrevNs
        if prev_ns is not None:
            dt_ns = t_ns - prev_ns
            if 100_000 <= dt_ns <= 250_000_000:
                inv_dt_s = 1e9 / dt_ns
                pp = self._velPrevPos
                self._velocity = _mk_v3(
                    (pos.x - pp.x) * inv_dt_s,
                    (pos.y - pp.y) * inv_dt_s,
                    (pos.z - pp.z) * inv_dt_s,
                )
            else:
                self._velocity = _V3_NULL
        self._velPrevNs = t_ns
        self._velPrevPos = pos

    def getIdentityAdjustedRotation(self) -> Quaternion:
        # Tracker.kt L552-567
        rot = self._rotation
        if not self.stayAligned.hideCorrection:
            rot = _quat_rot_y(self.stayAligned.yawCorrection.toRad()) * rot
        if (
            self.allowReset
            and not (self.isComputed and self._trackerPosition != TrackerPosition.HEAD)
            and self.trackerDataType == TrackerDataType.ROTATION
        ):
            return self.resetsHandler.getIdentityAdjustedDriftRotationFrom(rot)
        return rot

    def getRotation(self) -> Quaternion:
        # Tracker.kt L573-581 (fast path for unfiltered, non-reset trackers)
        if not self.trackRotDirection:
            rot = self._rotation
            sa = self.stayAligned
            if not sa.hideCorrection:
                yc = sa.yawCorrection
                if yc is not _ANGLE_ZERO and yc != _ANGLE_ZERO:
                    rot = _quat_rot_y(yc.toRad()) * rot
            if (
                self.allowReset
                and not (self.isComputed and self.isInternal)
                and self.trackerDataType == TrackerDataType.ROTATION
            ):
                rot = self.resetsHandler.getReferenceAdjustedDriftRotationFrom(rot)
        else:
            rot = self.filteringHandler.getFilteredRotation()
        if self.yawResetSmoothing.remainingTime > 0.0:
            rot = self.yawResetSmoothing.curRotation * rot
        return rot

    def getRotationNoResetSmooth(self) -> Quaternion:
        # Tracker.kt L587-592
        if self.trackRotDirection:
            return self.filteringHandler.getFilteredRotation()
        return self.getAdjustedRotation()

    def getPhysicsRotation(self) -> Quaternion:
        # Tracker.kt L600-648: unfiltered, unsmoothed, bypasses StayAligned/filtering/yawResetSmoothing
        raw = self._rotation
        if not self.allowReset:
            return raw
        if (self.isComputed and self.isInternal) or self.trackerDataType != TrackerDataType.ROTATION:
            return raw
        rh = self.resetsHandler
        if not rh.isDriftCompensationActive:
            is_hmd_head = self.isHmd and self._trackerPosition == TrackerPosition.HEAD
            fix_gen = rh.referenceFixGeneration
            cpr = self._cachedPhysRawRot
            if (
                fix_gen == self._cachedPhysFixGen
                and is_hmd_head == self._cachedPhysIsHmdHead
                and (
                    raw is cpr
                    or (
                        raw.w == cpr.w
                        and raw.x == cpr.x
                        and raw.y == cpr.y
                        and raw.z == cpr.z
                    )
                )
            ):
                return self._cachedPhysRot
            computed = rh.adjustToReferenceWithHmdFlag(raw, is_hmd_head)
            self._cachedPhysRawRot = raw
            self._cachedPhysFixGen = fix_gen
            self._cachedPhysIsHmdHead = is_hmd_head
            self._cachedPhysRot = computed
            return computed
        return rh.getReferenceAdjustedDriftRotationFrom(raw)

    def getAcceleration(self) -> Vector3:
        # Tracker.kt L653-660
        acc = self._acceleration
        if not self.allowReset:
            return acc
        if acc.x == 0.0 and acc.y == 0.0 and acc.z == 0.0:
            return Vector3.NULL
        op = self.accelPolarityOp
        local_acc = acc if op == 0 else apply_o24_to_vec3(op, acc)
        return self.resetsHandler.getReferenceAdjustedAccel(self._rotation, local_acc)

    def getRawAcceleration(self) -> Vector3:
        # Tracker.kt L666-673
        acc = self._acceleration
        if self.allowReset:
            return self.resetsHandler.getReferenceAdjustedAccel(self._rotation, acc)
        return acc

    def getRawSensorAcceleration(self) -> Vector3:
        # Tracker.kt L679
        return self._acceleration

    def getRawRotation(self) -> Quaternion:
        # Tracker.kt L685
        return self._rotation

    def setRotation(self, rotation: Quaternion) -> None:
        # Tracker.kt L690-699
        self._rotation = rotation

    def getPosition(self) -> Vector3:
        return self.position

    def setPosition(self, pos: Vector3) -> None:
        self.position = pos

    def setAcceleration(self, vec: Vector3) -> None:
        # Tracker.kt L704-713
        self._acceleration = vec

    def setVelocity(self, vec: Vector3) -> None:
        # Tracker.kt L718-720
        self._velocity = vec if self.allowVelocity else Vector3.NULL

    def getVelocity(self) -> Vector3:
        # Tracker.kt L725
        return self._velocity

    def isImu(self) -> bool:
        # Tracker.kt L737
        return self.imuType is not None and self.trackerDataType == TrackerDataType.ROTATION

    def isExternalOptical(self) -> bool:
        return self.isExternal6DofOpticalFlag

    def getMagVector(self) -> Vector3:
        if self.allowReset:
            return self.resetsHandler.getReferenceAdjustedAccel(self._rotation, self._magVector)
        return self._magVector

    def setMagVector(self, vec: Vector3) -> None:
        self._magVector = vec

    def resetFilteringQuats(self, reference: Quaternion) -> None:
        # Tracker.kt L764-766
        self.filteringHandler.resetMovingAverage(self.getAdjustedRotation(), reference)

    def setSleepTime(self, time_ms: int) -> None:
        self._timeScheduledSleepMs = int(time_ms)


class TrackerUtils:
    """Tracker selection utilities mirroring dev.slimevr.tracking.trackers.TrackerUtils."""

    allBodyPartsButFingers: tuple[int, ...] = (
        int(BodyPart.HEAD), int(BodyPart.NECK), int(BodyPart.UPPER_CHEST),
        int(BodyPart.CHEST), int(BodyPart.WAIST), int(BodyPart.HIP),
        int(BodyPart.LEFT_UPPER_LEG), int(BodyPart.RIGHT_UPPER_LEG),
        int(BodyPart.LEFT_LOWER_LEG), int(BodyPart.RIGHT_LOWER_LEG),
        int(BodyPart.LEFT_LOWER_ARM), int(BodyPart.RIGHT_LOWER_ARM),
        int(BodyPart.LEFT_UPPER_ARM), int(BodyPart.RIGHT_UPPER_ARM),
        int(BodyPart.LEFT_HAND), int(BodyPart.RIGHT_HAND),
        int(BodyPart.LEFT_SHOULDER), int(BodyPart.RIGHT_SHOULDER),
        int(BodyPart.LEFT_FOOT), int(BodyPart.RIGHT_FOOT),
    )

    allBodyPartsButFingersAndFeets: tuple[int, ...] = (
        int(BodyPart.HEAD), int(BodyPart.NECK), int(BodyPart.UPPER_CHEST),
        int(BodyPart.CHEST), int(BodyPart.WAIST), int(BodyPart.HIP),
        int(BodyPart.LEFT_UPPER_LEG), int(BodyPart.RIGHT_UPPER_LEG),
        int(BodyPart.LEFT_LOWER_LEG), int(BodyPart.RIGHT_LOWER_LEG),
        int(BodyPart.LEFT_LOWER_ARM), int(BodyPart.RIGHT_LOWER_ARM),
        int(BodyPart.LEFT_UPPER_ARM), int(BodyPart.RIGHT_UPPER_ARM),
        int(BodyPart.LEFT_HAND), int(BodyPart.RIGHT_HAND),
        int(BodyPart.LEFT_SHOULDER), int(BodyPart.RIGHT_SHOULDER),
    )

    feetsBodyParts: tuple[int, ...] = (
        int(BodyPart.LEFT_FOOT),
        int(BodyPart.RIGHT_FOOT),
    )

    @staticmethod
    def getTrackerForSkeleton(
        allTrackers: Iterable[Tracker], position: TrackerPosition
    ) -> Optional[Tracker]:
        # TrackerUtils.kt L18-41
        first_timed_out: Optional[Tracker] = None
        for t in allTrackers:
            if t.trackerPosition == position and (not t.isInternal) and (not t.status.reset):
                if t.status != TrackerStatus.TIMED_OUT:
                    return t
                if first_timed_out is None:
                    first_timed_out = t
        return first_timed_out

    @staticmethod
    def getNonInternalNonImuTrackerForBodyPosition(
        allTrackers: Iterable[Tracker], position: TrackerPosition
    ) -> Optional[Tracker]:
        # TrackerUtils.kt L72-83
        first_timed_out: Optional[Tracker] = None
        for t in allTrackers:
            if (
                t.trackerPosition == position
                and (not t.isImu())
                and (not t.isInternal)
                and (not t.status.reset)
            ):
                if t.status != TrackerStatus.TIMED_OUT:
                    return t
                if first_timed_out is None:
                    first_timed_out = t
        return first_timed_out

    @staticmethod
    def getFirstAvailableTracker(*trackers: Optional[Tracker]) -> Optional[Tracker]:
        # TrackerUtils.kt L93-107
        for t in trackers:
            if t is not None:
                return t
        return None


get_tracker_for_skeleton = TrackerUtils.getTrackerForSkeleton
get_first_available_tracker = TrackerUtils.getFirstAvailableTracker
