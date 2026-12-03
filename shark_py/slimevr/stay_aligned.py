# Mirrors SlimeVR-Server @ 0b6adc1a4:
#   - dev/slimevr/math/Angle.kt, AngleErrors.kt, AngleAverage.kt
#   - dev/slimevr/config/StayAlignedConfig.kt, StayAlignedRelaxedPoseConfig.kt
#   - dev/slimevr/tracking/processor/stayaligned/StayAligned.kt, StayAlignedDefaults.kt
#   - dev/slimevr/tracking/processor/stayaligned/trackers/*
#   - dev/slimevr/tracking/processor/stayaligned/poses/*
#   - dev/slimevr/tracking/processor/stayaligned/adjust/*
#   - dev/slimevr/tracking/processor/ik/IkHeadingManager.kt (L546-629 SHARK gating)

from __future__ import annotations

import math
import time
from enum import Enum
from typing import TYPE_CHECKING, Callable, Optional

from shark_py.slimevr.math_quat import EulerOrder, Quaternion, Vector3

if TYPE_CHECKING:
    from shark_py.slimevr.human_skeleton import HumanSkeleton
    from shark_py.slimevr.tracker import Tracker

_PI: float = math.pi
_TWO_PI: float = 2.0 * math.pi
_INV_TWO_PI: float = 1.0 / _TWO_PI
_DEG_TO_RAD: float = math.pi / 180.0
_RAD_TO_DEG: float = 180.0 / math.pi


def _normalize_angle_rad(rad: float) -> float:
    """Normalizes an angle in radians to [-pi, pi) (Angle.kt L50-65)."""
    r = rad
    if r < 0.0 or r >= _TWO_PI:
        r = r - math.floor(r * _INV_TWO_PI) * _TWO_PI
    if r > _PI:
        return r - _TWO_PI
    return r


class Angle:
    """Wrapped angle in [-pi, pi) mirroring dev.slimevr.math.Angle."""

    __slots__ = ("_rad",)

    ZERO: Angle

    def __init__(self, rad: float) -> None:
        self._rad: float = float(rad)

    def toRad(self) -> float:
        return self._rad

    def toDeg(self) -> float:
        return self._rad * _RAD_TO_DEG

    def __pos__(self) -> Angle:
        return self

    def __neg__(self) -> Angle:
        return Angle(_normalize_angle_rad(-self._rad))

    def __add__(self, other: Angle) -> Angle:
        return Angle(_normalize_angle_rad(self._rad + other._rad))

    def __sub__(self, other: Angle) -> Angle:
        return Angle(_normalize_angle_rad(self._rad - other._rad))

    def __mul__(self, scale: float) -> Angle:
        return Angle(_normalize_angle_rad(self._rad * float(scale)))

    def __truediv__(self, scale: float) -> Angle:
        return Angle(_normalize_angle_rad(self._rad / float(scale)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Angle):
            return False
        return self._rad == other._rad

    def __lt__(self, other: Angle) -> bool:
        return self._rad < other._rad

    def __le__(self, other: Angle) -> bool:
        return self._rad <= other._rad

    def __gt__(self, other: Angle) -> bool:
        return self._rad > other._rad

    def __ge__(self, other: Angle) -> bool:
        return self._rad >= other._rad

    def __repr__(self) -> str:
        return f"Angle({self.toDeg():.4f} deg)"

    @classmethod
    def ofRad(cls, rad: float) -> Angle:
        return cls(_normalize_angle_rad(float(rad)))

    @classmethod
    def ofDeg(cls, deg: float) -> Angle:
        return cls(_normalize_angle_rad(float(deg) * _DEG_TO_RAD))

    @classmethod
    def absBetween(cls, a: Vector3 | Quaternion, b: Vector3 | Quaternion) -> Angle:
        if isinstance(a, Vector3) and isinstance(b, Vector3):
            return cls(_normalize_angle_rad(a.angleTo(b)))
        if isinstance(a, Quaternion) and isinstance(b, Quaternion):
            return cls(_normalize_angle_rad(a.angleToR(b)))
        raise TypeError("Angle.absBetween expects two Vector3 or two Quaternion arguments.")


Angle.ZERO = Angle(0.0)


class AngleErrors:
    """L2 norm accumulator for yaw errors (AngleErrors.kt)."""

    __slots__ = ("_sumSqrErrors",)

    def __init__(self) -> None:
        self._sumSqrErrors: float = 0.0

    def add(self, error: Angle) -> None:
        r = error.toRad()
        self._sumSqrErrors += r * r

    def toL2Norm(self) -> Angle:
        return Angle.ofRad(math.sqrt(self._sumSqrErrors))


class AngleAverage:
    """Circular mean of angles (AngleAverage.kt)."""

    __slots__ = ("_sumX", "_sumY")

    def __init__(self) -> None:
        self._sumX: float = 0.0
        self._sumY: float = 0.0

    def add(self, angle: Angle, weight: float = 1.0) -> None:
        r = angle.toRad()
        self._sumX += math.cos(r) * weight
        self._sumY += math.sin(r) * weight

    def toAngle(self) -> Angle:
        if self.isEmpty():
            return Angle.ZERO
        return Angle.ofRad(math.atan2(self._sumY, self._sumX))

    def isEmpty(self) -> bool:
        return self._sumX == 0.0 and self._sumY == 0.0


class Side(Enum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"


class RestDetector:
    """Detects whether a tracker is at rest (RestDetector.kt)."""

    class State(Enum):
        MOVING = "MOVING"
        AT_REST = "AT_REST"
        RECENTLY_AT_REST = "RECENTLY_AT_REST"

    __slots__ = (
        "_maxRotation",
        "_enterRestTimeNs",
        "_enterMovingTimeNs",
        "state",
        "_startTimeNs",
        "_lastRotation",
        "_lastRotationTimeNs",
    )

    def __init__(
        self,
        maxRotation: Angle,
        enterRestTimeSec: float,
        enterMovingTimeSec: float,
        now_ns: Optional[int] = None,
    ) -> None:
        self._maxRotation: Angle = maxRotation
        self._enterRestTimeNs: int = int(enterRestTimeSec * 1_000_000_000)
        self._enterMovingTimeNs: int = int(enterMovingTimeSec * 1_000_000_000)
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        self.state: RestDetector.State = RestDetector.State.MOVING
        self._startTimeNs: int = t_ns
        self._lastRotation: Quaternion = Quaternion.IDENTITY
        self._lastRotationTimeNs: int = t_ns

    def reset(self, now_ns: Optional[int] = None) -> None:
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        self.state = RestDetector.State.MOVING
        self._startTimeNs = t_ns
        self._lastRotation = Quaternion.IDENTITY
        self._lastRotationTimeNs = t_ns

    def update(self, rotation: Quaternion, now_ns: Optional[int] = None) -> None:
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)

        if (
            self.state == RestDetector.State.RECENTLY_AT_REST
            and t_ns > self._startTimeNs + self._enterMovingTimeNs
        ):
            self.state = RestDetector.State.MOVING
            self._startTimeNs = t_ns
            self._lastRotation = rotation
            self._lastRotationTimeNs = t_ns

        if self.state in (RestDetector.State.MOVING, RestDetector.State.RECENTLY_AT_REST):
            if Angle.absBetween(self._lastRotation, rotation) > self._maxRotation:
                self._lastRotation = rotation
                self._lastRotationTimeNs = t_ns
            else:
                if t_ns > self._lastRotationTimeNs + self._enterRestTimeNs:
                    self.state = RestDetector.State.AT_REST
                    self._startTimeNs = t_ns
                    self._lastRotation = rotation
                    self._lastRotationTimeNs = t_ns
        elif self.state == RestDetector.State.AT_REST:
            if Angle.absBetween(self._lastRotation, rotation) > self._maxRotation:
                self.state = RestDetector.State.RECENTLY_AT_REST
                self._startTimeNs = t_ns
                self._lastRotation = rotation
                self._lastRotationTimeNs = t_ns


class YawErrors:
    """Aggregates yaw errors from locked, center, and neighbor forces (YawErrors.kt)."""

    __slots__ = ("lockedError", "centerError", "neighborError")

    def __init__(self) -> None:
        self.lockedError: AngleErrors = AngleErrors()
        self.centerError: AngleErrors = AngleErrors()
        self.neighborError: AngleErrors = AngleErrors()


class StayAlignedRelaxedPoseConfig:
    """Config for one relaxed pose (StayAlignedRelaxedPoseConfig.kt)."""

    __slots__ = ("enabled", "upperLegAngleInDeg", "lowerLegAngleInDeg", "footAngleInDeg")

    def __init__(
        self,
        enabled: bool = False,
        upperLegAngleInDeg: float = 0.0,
        lowerLegAngleInDeg: float = 0.0,
        footAngleInDeg: float = 0.0,
    ) -> None:
        self.enabled: bool = enabled
        self.upperLegAngleInDeg: float = float(upperLegAngleInDeg)
        self.lowerLegAngleInDeg: float = float(lowerLegAngleInDeg)
        self.footAngleInDeg: float = float(footAngleInDeg)


class StayAlignedConfig:
    """StayAligned user configuration (StayAlignedConfig.kt)."""

    __slots__ = (
        "enabled",
        "hideYawCorrection",
        "standingRelaxedPose",
        "sittingRelaxedPose",
        "flatRelaxedPose",
        "setupComplete",
    )

    def __init__(self, enabled: bool = False, hideYawCorrection: bool = False) -> None:
        self.enabled: bool = enabled
        self.hideYawCorrection: bool = hideYawCorrection
        self.standingRelaxedPose: StayAlignedRelaxedPoseConfig = StayAlignedRelaxedPoseConfig()
        self.sittingRelaxedPose: StayAlignedRelaxedPoseConfig = StayAlignedRelaxedPoseConfig()
        self.flatRelaxedPose: StayAlignedRelaxedPoseConfig = StayAlignedRelaxedPoseConfig()
        self.setupComplete: bool = False


class RelaxedPose:
    """Relaxed leg/foot yaw angles (RelaxedPose.kt)."""

    __slots__ = ("upperLeg", "lowerLeg", "foot")

    ZERO: RelaxedPose

    def __init__(self, upperLeg: Angle, lowerLeg: Angle, foot: Angle) -> None:
        self.upperLeg: Angle = upperLeg
        self.lowerLeg: Angle = lowerLeg
        self.foot: Angle = foot

    @classmethod
    def forPose(
        cls, playerPose: PlayerPose, config: StayAlignedConfig
    ) -> Optional[RelaxedPose]:
        if playerPose == PlayerPose.STANDING:
            pc = config.standingRelaxedPose
            if pc.enabled:
                return cls(
                    Angle.ofDeg(pc.upperLegAngleInDeg),
                    Angle.ofDeg(pc.lowerLegAngleInDeg),
                    Angle.ofDeg(pc.footAngleInDeg),
                )
            return None
        if playerPose == PlayerPose.SITTING_IN_CHAIR:
            pc = config.sittingRelaxedPose
            if pc.enabled:
                return cls(
                    Angle.ofDeg(pc.upperLegAngleInDeg),
                    Angle.ofDeg(pc.lowerLegAngleInDeg),
                    Angle.ofDeg(pc.footAngleInDeg),
                )
            return None
        if playerPose in (PlayerPose.SITTING_ON_GROUND, PlayerPose.LYING_ON_BACK):
            pc = config.flatRelaxedPose
            if pc.enabled:
                return cls(
                    Angle.ofDeg(pc.upperLegAngleInDeg),
                    Angle.ofDeg(pc.lowerLegAngleInDeg),
                    Angle.ofDeg(pc.footAngleInDeg),
                )
            return None
        if playerPose == PlayerPose.KNEELING:
            return StayAlignedDefaults.RELAXED_POSE_KNEELING
        return None


RelaxedPose.ZERO = RelaxedPose(Angle.ZERO, Angle.ZERO, Angle.ZERO)


class StayAlignedDefaults:
    """Non-user-configurable defaults (StayAlignedDefaults.kt)."""

    RELAXED_POSE_KNEELING: RelaxedPose = RelaxedPose(
        upperLeg=Angle.ofDeg(0.0),
        lowerLeg=Angle.ofDeg(0.0),
        foot=Angle.ofDeg(0.0),
    )

    CENTER_ERROR_HEAD_WEIGHT: float = 0.5
    CENTER_ERROR_UPPER_BODY_WEIGHT: float = 1.0
    CENTER_ERROR_UPPER_LEG_WEIGHT: float = 0.4
    CENTER_ERROR_LOWER_LEG_WEIGHT: float = 0.3

    YAW_ERRORS_LOCKED_ERROR_WEIGHT: float = 10.0
    YAW_ERRORS_CENTER_ERROR_WEIGHT: float = 2.0
    YAW_ERRORS_NEIGHBOR_ERROR_WEIGHT: float = 1.0

    YAW_CORRECTION_IMU_GOOD: Angle = Angle.ofDeg(0.15)
    YAW_CORRECTION_IMU_OK: Angle = Angle.ofDeg(0.20)
    YAW_CORRECTION_IMU_BAD: Angle = Angle.ofDeg(0.40)
    YAW_CORRECTION_IMU_DISABLED: Angle = Angle.ZERO
    YAW_CORRECTION_DEFAULT: Angle = YAW_CORRECTION_IMU_OK

    # Keyed by IMUType.name to avoid circular import with tracker.py
    IMU_NAME_TO_YAW_CORRECTION: dict[str, Angle] = {
        "MPU9250": YAW_CORRECTION_IMU_DISABLED,
        "MPU6500": YAW_CORRECTION_IMU_BAD,
        "BNO080": YAW_CORRECTION_IMU_GOOD,
        "BNO085": YAW_CORRECTION_IMU_GOOD,
        "BNO055": YAW_CORRECTION_IMU_BAD,
        "MPU6050": YAW_CORRECTION_IMU_BAD,
        "BNO086": YAW_CORRECTION_IMU_GOOD,
        "BMI160": YAW_CORRECTION_IMU_BAD,
        "ICM20948": YAW_CORRECTION_IMU_BAD,
        "ICM42688": YAW_CORRECTION_IMU_OK,
        "BMI270": YAW_CORRECTION_IMU_OK,
        "LSM6DS3TRC": YAW_CORRECTION_IMU_BAD,
        "LSM6DSV": YAW_CORRECTION_IMU_GOOD,
        "LSM6DSO": YAW_CORRECTION_IMU_OK,
        "LSM6DSR": YAW_CORRECTION_IMU_GOOD,
        "ICM45686": YAW_CORRECTION_IMU_GOOD,
        "ICM45605": YAW_CORRECTION_IMU_GOOD,
        "ICM55686": YAW_CORRECTION_IMU_GOOD,
    }

    @staticmethod
    def makeRestDetector(now_ns: Optional[int] = None) -> RestDetector:
        return RestDetector(
            maxRotation=Angle.ofDeg(2.0),
            enterRestTimeSec=1.0,
            enterMovingTimeSec=3.0,
            now_ns=now_ns,
        )

    @classmethod
    def yawCorrectionForImu(cls, imu_type: object) -> Angle:
        if imu_type is None:
            return cls.YAW_CORRECTION_DEFAULT
        name = getattr(imu_type, "name", str(imu_type))
        return cls.IMU_NAME_TO_YAW_CORRECTION.get(name, cls.YAW_CORRECTION_DEFAULT)


class StayAlignedTrackerState:
    """Per-tracker StayAligned state (StayAlignedTrackerState.kt)."""

    __slots__ = (
        "tracker",
        "hideCorrection",
        "restDetector",
        "lockedRotation",
        "yawCorrection",
        "yawErrors",
    )

    def __init__(self, tracker: Tracker) -> None:
        self.tracker: Tracker = tracker
        self.hideCorrection: bool = False
        self.restDetector: RestDetector = StayAlignedDefaults.makeRestDetector()
        self.lockedRotation: Optional[Quaternion] = None
        self.yawCorrection: Angle = Angle.ZERO
        self.yawErrors: YawErrors = YawErrors()

    def update(self, now_ns: Optional[int] = None) -> None:
        self.restDetector.update(self.tracker.getRawRotation(), now_ns=now_ns)
        if self.restDetector.state == RestDetector.State.AT_REST:
            if self.lockedRotation is None:
                self.lockedRotation = self.tracker.getAdjustedRotationForceStayAligned()
        else:
            self.lockedRotation = None

    def reset(self, now_ns: Optional[int] = None) -> None:
        self.restDetector.reset(now_ns=now_ns)
        self.lockedRotation = None
        self.yawCorrection = Angle.ZERO
        self.yawErrors = YawErrors()


class TrackerPose(Enum):
    NONE = "NONE"
    TOP_FACING_UP = "TOP_FACING_UP"
    TOP_FACING_DOWN = "TOP_FACING_DOWN"
    FRONT_FACING_UP = "FRONT_FACING_UP"
    FRONT_FACING_DOWN = "FRONT_FACING_DOWN"
    ON_SIDE = "ON_SIDE"

    @classmethod
    def ofTracker(cls, tracker: Optional[Tracker]) -> TrackerPose:
        # TrackerPose.kt L21-59
        if tracker is None:
            return cls.NONE
        rot = tracker.getAdjustedRotationForceStayAligned()
        x_vec = rot.sandwich(Vector3.POS_X)
        y_vec = rot.sandwich(Vector3.POS_Y)
        z_vec = rot.sandwich(Vector3.POS_Z)

        x_dot = x_vec.dot(Vector3.POS_Y)
        y_dot = y_vec.dot(Vector3.POS_Y)
        z_dot = z_vec.dot(Vector3.POS_Y)

        x_abs = abs(x_dot)
        y_abs = abs(y_dot)
        z_abs = abs(z_dot)

        if x_abs >= y_abs and x_abs >= z_abs:
            return cls.ON_SIDE
        if y_abs >= x_abs and y_abs >= z_abs:
            return cls.TOP_FACING_UP if y_dot >= 0.0 else cls.TOP_FACING_DOWN
        return cls.FRONT_FACING_DOWN if z_dot >= 0.0 else cls.FRONT_FACING_UP


class PlayerPose(Enum):
    UNKNOWN = "UNKNOWN"
    STANDING = "STANDING"
    SITTING_IN_CHAIR = "SITTING_IN_CHAIR"
    SITTING_ON_GROUND = "SITTING_ON_GROUND"
    LYING_ON_BACK = "LYING_ON_BACK"
    KNEELING = "KNEELING"

    @classmethod
    def ofTrackers(cls, trackers: TrackerSkeleton) -> PlayerPose:
        # PlayerPose.kt L19-88
        ub = [TrackerPose.ofTracker(t) for t in trackers.upperBody]
        lul = TrackerPose.ofTracker(trackers.leftUpperLeg)
        rul = TrackerPose.ofTracker(trackers.rightUpperLeg)
        lll = TrackerPose.ofTracker(trackers.leftLowerLeg)
        rll = TrackerPose.ofTracker(trackers.rightLowerLeg)

        if (
            all(p == TrackerPose.TOP_FACING_UP for p in ub)
            and lul == TrackerPose.TOP_FACING_UP
            and rul == TrackerPose.TOP_FACING_UP
            and lll == TrackerPose.TOP_FACING_UP
            and rll == TrackerPose.TOP_FACING_UP
        ):
            return cls.STANDING

        if (
            len(ub) > 0
            and ub[0] == TrackerPose.TOP_FACING_UP
            and all(p in (TrackerPose.TOP_FACING_UP, TrackerPose.FRONT_FACING_UP) for p in ub)
            and lul == TrackerPose.FRONT_FACING_UP
            and rul == TrackerPose.FRONT_FACING_UP
            and lll == TrackerPose.TOP_FACING_UP
            and rll == TrackerPose.TOP_FACING_UP
        ):
            return cls.SITTING_IN_CHAIR

        if (
            len(ub) > 0
            and ub[0] == TrackerPose.TOP_FACING_UP
            and all(p in (TrackerPose.TOP_FACING_UP, TrackerPose.FRONT_FACING_UP) for p in ub)
            and lul in (TrackerPose.FRONT_FACING_UP, TrackerPose.TOP_FACING_DOWN)
            and rul in (TrackerPose.FRONT_FACING_UP, TrackerPose.TOP_FACING_DOWN)
            and lll in (TrackerPose.FRONT_FACING_UP, TrackerPose.TOP_FACING_UP)
            and rll in (TrackerPose.FRONT_FACING_UP, TrackerPose.TOP_FACING_UP)
        ):
            return cls.SITTING_ON_GROUND

        if (
            all(p == TrackerPose.FRONT_FACING_UP for p in ub)
            and lul in (TrackerPose.FRONT_FACING_UP, TrackerPose.TOP_FACING_DOWN)
            and rul in (TrackerPose.FRONT_FACING_UP, TrackerPose.TOP_FACING_DOWN)
            and lll in (TrackerPose.FRONT_FACING_UP, TrackerPose.TOP_FACING_UP)
            and rll in (TrackerPose.FRONT_FACING_UP, TrackerPose.TOP_FACING_UP)
        ):
            return cls.LYING_ON_BACK

        if (
            lul in (TrackerPose.TOP_FACING_UP, TrackerPose.FRONT_FACING_UP)
            and rul in (TrackerPose.TOP_FACING_UP, TrackerPose.FRONT_FACING_UP)
            and lll == TrackerPose.FRONT_FACING_DOWN
            and rll == TrackerPose.FRONT_FACING_DOWN
        ):
            return cls.KNEELING

        return cls.UNKNOWN


class TrackerVisitor:
    """Visitor interface mirroring TrackerSkeleton.TrackerVisitor (TrackerSkeleton.kt L334-414)."""

    def visitHeadTracker(
        self, tracker: Tracker, belowUpperBody: Optional[Tracker]
    ) -> None:
        pass

    def visitUpperBodyTracker(
        self,
        tracker: Tracker,
        aboveHeadOrUpperBody: Optional[Tracker],
        belowUpperBody: Optional[Tracker],
    ) -> None:
        pass

    def visitBottomUpperBodyTracker(
        self,
        tracker: Tracker,
        aboveHeadOrUpperBody: Optional[Tracker],
        belowLeftUpperLeg: Optional[Tracker],
        belowRightUpperLeg: Optional[Tracker],
    ) -> None:
        pass

    def visitArmTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperBodyOrArm: Optional[Tracker],
        belowHandOrArm: Optional[Tracker],
    ) -> None:
        pass

    def visitHandTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveArm: Optional[Tracker],
        oppositeHand: Optional[Tracker],
    ) -> None:
        pass

    def visitUpperLegTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperBody: Optional[Tracker],
        belowLowerLeg: Optional[Tracker],
        oppositeUpperLeg: Optional[Tracker],
    ) -> None:
        pass

    def visitLowerLegTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperLeg: Optional[Tracker],
        belowFoot: Optional[Tracker],
        oppositeLowerLeg: Optional[Tracker],
    ) -> None:
        pass

    def visitFootTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveLowerLeg: Optional[Tracker],
        oppositeFoot: Optional[Tracker],
    ) -> None:
        pass


class TrackerSkeleton:
    """Tracker graph mirroring dev.slimevr.tracking.processor.stayaligned.trackers.TrackerSkeleton."""

    __slots__ = (
        "allTrackers",
        "upperBody",
        "leftArm",
        "rightArm",
        "head",
        "leftHand",
        "rightHand",
        "leftUpperLeg",
        "leftLowerLeg",
        "leftFoot",
        "rightUpperLeg",
        "rightLowerLeg",
        "rightFoot",
    )

    def __init__(self, skeleton: HumanSkeleton) -> None:
        self.allTrackers: list[Tracker] = [
            t
            for t in (
                skeleton.headTracker,
                skeleton.neckTracker,
                skeleton.upperChestTracker,
                skeleton.chestTracker,
                skeleton.waistTracker,
                skeleton.hipTracker,
                skeleton.leftShoulderTracker,
                skeleton.leftUpperArmTracker,
                skeleton.leftLowerArmTracker,
                skeleton.leftHandTracker,
                skeleton.rightShoulderTracker,
                skeleton.rightUpperArmTracker,
                skeleton.rightLowerArmTracker,
                skeleton.rightHandTracker,
                skeleton.leftUpperLegTracker,
                skeleton.leftLowerLegTracker,
                skeleton.leftFootTracker,
                skeleton.rightUpperLegTracker,
                skeleton.rightLowerLegTracker,
                skeleton.rightFootTracker,
            )
            if t is not None
        ]
        self.upperBody: list[Tracker] = [
            t
            for t in (
                skeleton.neckTracker,
                skeleton.upperChestTracker,
                skeleton.chestTracker,
                skeleton.waistTracker,
                skeleton.hipTracker,
            )
            if t is not None
        ]
        self.leftArm: list[Tracker] = [
            t
            for t in (
                skeleton.leftShoulderTracker,
                skeleton.leftUpperArmTracker,
                skeleton.leftLowerArmTracker,
            )
            if t is not None
        ]
        self.rightArm: list[Tracker] = [
            t
            for t in (
                skeleton.rightShoulderTracker,
                skeleton.rightUpperArmTracker,
                skeleton.rightLowerArmTracker,
            )
            if t is not None
        ]
        self.head: Optional[Tracker] = skeleton.headTracker
        self.leftHand: Optional[Tracker] = skeleton.leftHandTracker
        self.rightHand: Optional[Tracker] = skeleton.rightHandTracker
        self.leftUpperLeg: Optional[Tracker] = skeleton.leftUpperLegTracker
        self.leftLowerLeg: Optional[Tracker] = skeleton.leftLowerLegTracker
        self.leftFoot: Optional[Tracker] = skeleton.leftFootTracker
        self.rightUpperLeg: Optional[Tracker] = skeleton.rightUpperLegTracker
        self.rightLowerLeg: Optional[Tracker] = skeleton.rightLowerLegTracker
        self.rightFoot: Optional[Tracker] = skeleton.rightFootTracker

    def visit(self, tracker: Tracker, visitor: TrackerVisitor) -> None:
        # TrackerSkeleton.kt L92-234
        pos = tracker.trackerPosition
        if pos is None:
            return
        pos_name = pos.name
        if pos_name == "HEAD":
            if tracker is self.head:
                visitor.visitHeadTracker(tracker, self.upperBody[0] if self.upperBody else None)
        elif pos_name in ("NECK", "UPPER_CHEST", "CHEST", "WAIST", "HIP"):
            self._visit_upper_body(tracker, visitor)
        elif pos_name in ("LEFT_SHOULDER", "LEFT_UPPER_ARM", "LEFT_LOWER_ARM"):
            self._visit_arm(tracker, visitor, Side.LEFT, self.leftArm, self.leftHand)
        elif pos_name in ("RIGHT_SHOULDER", "RIGHT_UPPER_ARM", "RIGHT_LOWER_ARM"):
            self._visit_arm(tracker, visitor, Side.RIGHT, self.rightArm, self.rightHand)
        elif pos_name == "LEFT_HAND":
            if tracker is self.leftHand:
                visitor.visitHandTracker(
                    Side.LEFT,
                    tracker,
                    self.leftArm[-1] if self.leftArm else None,
                    self.rightHand,
                )
        elif pos_name == "RIGHT_HAND":
            if tracker is self.rightHand:
                visitor.visitHandTracker(
                    Side.RIGHT,
                    tracker,
                    self.rightArm[-1] if self.rightArm else None,
                    self.leftHand,
                )
        elif pos_name == "LEFT_UPPER_LEG":
            if tracker is self.leftUpperLeg:
                visitor.visitUpperLegTracker(
                    Side.LEFT,
                    tracker,
                    self.upperBody[-1] if self.upperBody else None,
                    self.leftLowerLeg,
                    self.rightUpperLeg,
                )
        elif pos_name == "RIGHT_UPPER_LEG":
            if tracker is self.rightUpperLeg:
                visitor.visitUpperLegTracker(
                    Side.RIGHT,
                    tracker,
                    self.upperBody[-1] if self.upperBody else None,
                    self.rightLowerLeg,
                    self.leftUpperLeg,
                )
        elif pos_name == "LEFT_LOWER_LEG":
            if tracker is self.leftLowerLeg:
                visitor.visitLowerLegTracker(
                    Side.LEFT,
                    tracker,
                    self.leftUpperLeg,
                    self.leftFoot,
                    self.rightLowerLeg,
                )
        elif pos_name == "RIGHT_LOWER_LEG":
            if tracker is self.rightLowerLeg:
                visitor.visitLowerLegTracker(
                    Side.RIGHT,
                    tracker,
                    self.rightUpperLeg,
                    self.rightFoot,
                    self.leftLowerLeg,
                )
        elif pos_name == "LEFT_FOOT":
            if tracker is self.leftFoot:
                visitor.visitFootTracker(Side.LEFT, tracker, self.leftLowerLeg, self.rightFoot)
        elif pos_name == "RIGHT_FOOT":
            if tracker is self.rightFoot:
                visitor.visitFootTracker(Side.RIGHT, tracker, self.rightLowerLeg, self.leftFoot)

    def _visit_upper_body(self, tracker: Tracker, visitor: TrackerVisitor) -> None:
        # TrackerSkeleton.kt L236-282
        try:
            index = self.upperBody.index(tracker)
        except ValueError:
            return
        n = len(self.upperBody)
        if index == 0:
            if n == 1:
                visitor.visitBottomUpperBodyTracker(
                    tracker, self.head, self.leftUpperLeg, self.rightUpperLeg
                )
            else:
                visitor.visitUpperBodyTracker(tracker, self.head, self.upperBody[1])
        elif index < n - 1:
            visitor.visitUpperBodyTracker(
                tracker, self.upperBody[index - 1], self.upperBody[index + 1]
            )
        else:
            visitor.visitBottomUpperBodyTracker(
                tracker, self.upperBody[index - 1], self.leftUpperLeg, self.rightUpperLeg
            )

    def _visit_arm(
        self,
        tracker: Tracker,
        visitor: TrackerVisitor,
        side: Side,
        arm: list[Tracker],
        hand: Optional[Tracker],
    ) -> None:
        # TrackerSkeleton.kt L284-332
        try:
            index = arm.index(tracker)
        except ValueError:
            return
        ub_first = self.upperBody[0] if self.upperBody else None
        n = len(arm)
        if index == 0:
            if n == 1:
                visitor.visitArmTracker(side, tracker, ub_first, hand)
            else:
                visitor.visitArmTracker(side, tracker, ub_first, arm[1])
        elif index < n - 1:
            visitor.visitArmTracker(side, tracker, arm[index - 1], arm[index + 1])
        else:
            visitor.visitArmTracker(side, tracker, arm[index - 1], hand)


class TrackerYaw:
    """Tracker yaw helpers (TrackerYaw.kt)."""

    MIN_ON_SIDE_ANGLE: Angle = Angle.ofDeg(30.0)

    @classmethod
    def hasTrackerYaw(cls, tracker: Tracker) -> bool:
        x_axis = tracker.getAdjustedRotationForceStayAligned().sandwich(Vector3.POS_X)
        return Angle.absBetween(x_axis, Vector3.POS_Y) > cls.MIN_ON_SIDE_ANGLE

    @staticmethod
    def trackerYaw(
        tracker: Tracker, extraYawRad: Optional[Callable[[Tracker], float]] = None
    ) -> Angle:
        base = Angle.ofRad(
            tracker.getAdjustedRotationForceStayAligned().toEulerAngles(EulerOrder.YZX).y
        )
        extra = extraYawRad(tracker) if extraYawRad is not None else 0.0
        return (base + Angle.ofRad(extra)) if extra != 0.0 else base

    @staticmethod
    def extraYaw(direction: Side, angle: Angle) -> Angle:
        return angle if direction == Side.LEFT else -angle


class CenterYaw:
    """Average body yaw (CenterYaw.kt)."""

    @staticmethod
    def ofSkeleton(
        trackers: TrackerSkeleton,
        extraYawRad: Optional[Callable[[Tracker], float]] = None,
    ) -> Optional[Angle]:
        head = trackers.head if (trackers.head is not None and trackers.head.status.sendData) else None
        ub = trackers.upperBody
        lul = (
            trackers.leftUpperLeg
            if (trackers.leftUpperLeg is not None and trackers.leftUpperLeg.status.sendData)
            else None
        )
        rul = (
            trackers.rightUpperLeg
            if (trackers.rightUpperLeg is not None and trackers.rightUpperLeg.status.sendData)
            else None
        )
        lll = (
            trackers.leftLowerLeg
            if (trackers.leftLowerLeg is not None and trackers.leftLowerLeg.status.sendData)
            else None
        )
        rll = (
            trackers.rightLowerLeg
            if (trackers.rightLowerLeg is not None and trackers.rightLowerLeg.status.sendData)
            else None
        )

        if not ub or lul is None or rul is None or lll is None or rll is None:
            return None

        live_upper = 0
        for t in ub:
            if not t.status.sendData:
                continue
            if not TrackerYaw.hasTrackerYaw(t):
                return None
            live_upper += 1
        if live_upper == 0:
            return None

        if not (
            TrackerYaw.hasTrackerYaw(lul)
            and TrackerYaw.hasTrackerYaw(rul)
            and TrackerYaw.hasTrackerYaw(lll)
            and TrackerYaw.hasTrackerYaw(rll)
        ):
            return None

        avg = AngleAverage()
        if head is not None and TrackerYaw.hasTrackerYaw(head):
            avg.add(
                TrackerYaw.trackerYaw(head, extraYawRad),
                StayAlignedDefaults.CENTER_ERROR_HEAD_WEIGHT,
            )
        for t in ub:
            if t.status.sendData:
                avg.add(
                    TrackerYaw.trackerYaw(t, extraYawRad),
                    StayAlignedDefaults.CENTER_ERROR_UPPER_BODY_WEIGHT,
                )
        avg.add(
            TrackerYaw.trackerYaw(lul, extraYawRad),
            StayAlignedDefaults.CENTER_ERROR_UPPER_LEG_WEIGHT,
        )
        avg.add(
            TrackerYaw.trackerYaw(rul, extraYawRad),
            StayAlignedDefaults.CENTER_ERROR_UPPER_LEG_WEIGHT,
        )
        avg.add(
            TrackerYaw.trackerYaw(lll, extraYawRad),
            StayAlignedDefaults.CENTER_ERROR_LOWER_LEG_WEIGHT,
        )
        avg.add(
            TrackerYaw.trackerYaw(rll, extraYawRad),
            StayAlignedDefaults.CENTER_ERROR_LOWER_LEG_WEIGHT,
        )
        return avg.toAngle()


class CenterErrorVisitor(TrackerVisitor):
    """Error relative to center yaw (CenterErrorVisitor.kt)."""

    __slots__ = ("centerYaw", "relaxedPose", "errors", "extraYawRad")

    def __init__(
        self,
        centerYaw: Angle,
        relaxedPose: RelaxedPose,
        errors: AngleErrors,
        extraYawRad: Optional[Callable[[Tracker], float]] = None,
    ) -> None:
        self.centerYaw = centerYaw
        self.relaxedPose = relaxedPose
        self.errors = errors
        self.extraYawRad = extraYawRad

    def visitHeadTracker(self, tracker: Tracker, belowUpperBody: Optional[Tracker]) -> None:
        self.errors.add(self.centerYaw - TrackerYaw.trackerYaw(tracker, self.extraYawRad))

    def visitUpperBodyTracker(
        self,
        tracker: Tracker,
        aboveHeadOrUpperBody: Optional[Tracker],
        belowUpperBody: Optional[Tracker],
    ) -> None:
        self.errors.add(self.centerYaw - TrackerYaw.trackerYaw(tracker, self.extraYawRad))

    def visitBottomUpperBodyTracker(
        self,
        tracker: Tracker,
        aboveHeadOrUpperBody: Optional[Tracker],
        belowLeftUpperLeg: Optional[Tracker],
        belowRightUpperLeg: Optional[Tracker],
    ) -> None:
        self.errors.add(self.centerYaw - TrackerYaw.trackerYaw(tracker, self.extraYawRad))

    def visitUpperLegTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperBody: Optional[Tracker],
        belowLowerLeg: Optional[Tracker],
        oppositeUpperLeg: Optional[Tracker],
    ) -> None:
        self.errors.add(
            self.centerYaw
            + TrackerYaw.extraYaw(side, self.relaxedPose.upperLeg)
            - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
        )

    def visitLowerLegTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperLeg: Optional[Tracker],
        belowFoot: Optional[Tracker],
        oppositeLowerLeg: Optional[Tracker],
    ) -> None:
        self.errors.add(
            self.centerYaw
            + TrackerYaw.extraYaw(side, self.relaxedPose.lowerLeg)
            - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
        )

    def visitFootTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveLowerLeg: Optional[Tracker],
        oppositeFoot: Optional[Tracker],
    ) -> None:
        self.errors.add(
            self.centerYaw
            + TrackerYaw.extraYaw(side, self.relaxedPose.foot)
            - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
        )


class NeighborErrorVisitor(TrackerVisitor):
    """Error relative to neighboring trackers (NeighborErrorVisitor.kt)."""

    __slots__ = ("relaxedPose", "errors", "extraYawRad")

    def __init__(
        self,
        relaxedPose: RelaxedPose,
        errors: AngleErrors,
        extraYawRad: Optional[Callable[[Tracker], float]] = None,
    ) -> None:
        self.relaxedPose = relaxedPose
        self.errors = errors
        self.extraYawRad = extraYawRad

    def visitHeadTracker(self, tracker: Tracker, belowUpperBody: Optional[Tracker]) -> None:
        if belowUpperBody is not None and belowUpperBody.status.sendData:
            self.errors.add(
                TrackerYaw.trackerYaw(belowUpperBody, self.extraYawRad)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )

    def visitUpperBodyTracker(
        self,
        tracker: Tracker,
        aboveHeadOrUpperBody: Optional[Tracker],
        belowUpperBody: Optional[Tracker],
    ) -> None:
        if (
            aboveHeadOrUpperBody is not None
            and aboveHeadOrUpperBody.status.sendData
            and (
                aboveHeadOrUpperBody.trackerPosition is None
                or aboveHeadOrUpperBody.trackerPosition.name != "HEAD"
            )
        ):
            self.errors.add(
                TrackerYaw.trackerYaw(aboveHeadOrUpperBody, self.extraYawRad)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )
        if belowUpperBody is not None and belowUpperBody.status.sendData:
            self.errors.add(
                TrackerYaw.trackerYaw(belowUpperBody, self.extraYawRad)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )

    def visitBottomUpperBodyTracker(
        self,
        tracker: Tracker,
        aboveHeadOrUpperBody: Optional[Tracker],
        belowLeftUpperLeg: Optional[Tracker],
        belowRightUpperLeg: Optional[Tracker],
    ) -> None:
        if (
            aboveHeadOrUpperBody is not None
            and aboveHeadOrUpperBody.status.sendData
            and (
                aboveHeadOrUpperBody.trackerPosition is None
                or aboveHeadOrUpperBody.trackerPosition.name != "HEAD"
            )
        ):
            self.errors.add(
                TrackerYaw.trackerYaw(aboveHeadOrUpperBody, self.extraYawRad)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )
        if (
            belowLeftUpperLeg is not None
            and belowLeftUpperLeg.status.sendData
            and belowRightUpperLeg is not None
            and belowRightUpperLeg.status.sendData
        ):
            self.errors.add(
                TrackerYaw.trackerYaw(belowLeftUpperLeg, self.extraYawRad)
                - TrackerYaw.extraYaw(Side.LEFT, self.relaxedPose.upperLeg)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )
            self.errors.add(
                TrackerYaw.trackerYaw(belowRightUpperLeg, self.extraYawRad)
                - TrackerYaw.extraYaw(Side.RIGHT, self.relaxedPose.upperLeg)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )

    def visitUpperLegTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperBody: Optional[Tracker],
        belowLowerLeg: Optional[Tracker],
        oppositeUpperLeg: Optional[Tracker],
    ) -> None:
        if aboveUpperBody is not None and aboveUpperBody.status.sendData:
            self.errors.add(
                TrackerYaw.trackerYaw(aboveUpperBody, self.extraYawRad)
                + TrackerYaw.extraYaw(side, self.relaxedPose.upperLeg)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )
        if belowLowerLeg is not None and belowLowerLeg.status.sendData:
            self.errors.add(
                TrackerYaw.trackerYaw(belowLowerLeg, self.extraYawRad)
                - TrackerYaw.extraYaw(side, self.relaxedPose.lowerLeg)
                + TrackerYaw.extraYaw(side, self.relaxedPose.upperLeg)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )

    def visitLowerLegTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperLeg: Optional[Tracker],
        belowFoot: Optional[Tracker],
        oppositeLowerLeg: Optional[Tracker],
    ) -> None:
        if aboveUpperLeg is not None and aboveUpperLeg.status.sendData:
            self.errors.add(
                TrackerYaw.trackerYaw(aboveUpperLeg, self.extraYawRad)
                - TrackerYaw.extraYaw(side, self.relaxedPose.upperLeg)
                + TrackerYaw.extraYaw(side, self.relaxedPose.lowerLeg)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )
        if belowFoot is not None and belowFoot.status.sendData:
            self.errors.add(
                TrackerYaw.trackerYaw(belowFoot, self.extraYawRad)
                - TrackerYaw.extraYaw(side, self.relaxedPose.foot)
                + TrackerYaw.extraYaw(side, self.relaxedPose.lowerLeg)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )

    def visitFootTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveLowerLeg: Optional[Tracker],
        oppositeFoot: Optional[Tracker],
    ) -> None:
        if aboveLowerLeg is not None and aboveLowerLeg.status.sendData:
            self.errors.add(
                TrackerYaw.trackerYaw(aboveLowerLeg, self.extraYawRad)
                - TrackerYaw.extraYaw(side, self.relaxedPose.lowerLeg)
                + TrackerYaw.extraYaw(side, self.relaxedPose.foot)
                - TrackerYaw.trackerYaw(tracker, self.extraYawRad)
            )


class LockedErrorVisitor(TrackerVisitor):
    """Error relative to locked rest rotation (LockedErrorVisitor.kt)."""

    __slots__ = ("lockedRotation", "errors")

    def __init__(self, lockedRotation: Quaternion, errors: AngleErrors) -> None:
        self.lockedRotation = lockedRotation
        self.errors = errors

    def _error(self, tracker: Tracker) -> Angle:
        return self.yawDifference(
            tracker.getAdjustedRotationForceStayAligned(), self.lockedRotation
        )

    def visitHeadTracker(self, tracker: Tracker, belowUpperBody: Optional[Tracker]) -> None:
        self.errors.add(self._error(tracker))

    def visitUpperBodyTracker(
        self,
        tracker: Tracker,
        aboveHeadOrUpperBody: Optional[Tracker],
        belowUpperBody: Optional[Tracker],
    ) -> None:
        self.errors.add(self._error(tracker))

    def visitBottomUpperBodyTracker(
        self,
        tracker: Tracker,
        aboveHeadOrUpperBody: Optional[Tracker],
        belowLeftUpperLeg: Optional[Tracker],
        belowRightUpperLeg: Optional[Tracker],
    ) -> None:
        self.errors.add(self._error(tracker))

    def visitArmTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperBodyOrArm: Optional[Tracker],
        belowHandOrArm: Optional[Tracker],
    ) -> None:
        self.errors.add(self._error(tracker))

    def visitHandTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveArm: Optional[Tracker],
        oppositeHand: Optional[Tracker],
    ) -> None:
        self.errors.add(self._error(tracker))

    def visitUpperLegTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperBody: Optional[Tracker],
        belowLowerLeg: Optional[Tracker],
        oppositeUpperLeg: Optional[Tracker],
    ) -> None:
        self.errors.add(self._error(tracker))

    def visitLowerLegTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveUpperLeg: Optional[Tracker],
        belowFoot: Optional[Tracker],
        oppositeLowerLeg: Optional[Tracker],
    ) -> None:
        self.errors.add(self._error(tracker))

    def visitFootTracker(
        self,
        side: Side,
        tracker: Tracker,
        aboveLowerLeg: Optional[Tracker],
        oppositeFoot: Optional[Tracker],
    ) -> None:
        self.errors.add(self._error(tracker))

    @staticmethod
    def yawDifference(rotation: Quaternion, targetRotation: Quaternion) -> Angle:
        # LockedErrorVisitor.kt L108-141
        target_x = targetRotation.sandwich(Vector3.POS_X)
        target_y = targetRotation.sandwich(Vector3.POS_Y)
        target_z = targetRotation.sandwich(Vector3.POS_Z)

        x_score = abs(target_x.dot(Vector3.POS_Y))
        y_score = abs(target_y.dot(Vector3.POS_Y))
        z_score = abs(target_z.dot(Vector3.POS_Y))

        if x_score <= y_score and x_score <= z_score:
            axis = rotation.sandwich(Vector3.POS_X)
            target_axis = target_x
        elif y_score <= x_score and y_score <= z_score:
            axis = rotation.sandwich(Vector3.POS_Y)
            target_axis = target_y
        else:
            axis = rotation.sandwich(Vector3.POS_Z)
            target_axis = target_z

        yaw = Angle.ofRad(math.atan2(axis.z, axis.x))
        target_yaw = Angle.ofRad(math.atan2(target_axis.z, target_axis.x))
        return target_yaw - yaw


class AdjustTrackerYaw:
    """Gradient-descent yaw adjustment for StayAligned (AdjustTrackerYaw.kt)."""

    @classmethod
    def adjust(
        cls,
        tracker: Tracker,
        trackers: TrackerSkeleton,
        yawCorrection: Angle,
        config: StayAlignedConfig,
        extraYawRad: Optional[Callable[[Tracker], float]] = None,
    ) -> None:
        if not tracker.isImu():
            return
        if getattr(tracker.magStatus, "name", None) == "ENABLED":
            return

        state = tracker.stayAligned
        state.yawErrors = YawErrors()

        rest_state = state.restDetector.state
        if rest_state == RestDetector.State.MOVING:
            cls._adjust_moving_tracker(tracker, trackers, yawCorrection, config, extraYawRad)
        elif rest_state == RestDetector.State.AT_REST:
            cls._adjust_locked_tracker(tracker, trackers, yawCorrection)

    @classmethod
    def _adjust_locked_tracker(
        cls,
        tracker: Tracker,
        trackers: TrackerSkeleton,
        yawCorrection: Angle,
    ) -> None:
        locked_rot = tracker.stayAligned.lockedRotation
        if locked_rot is None:
            return

        def err_fn(t: Tracker) -> YawErrors:
            ye = YawErrors()
            trackers.visit(t, LockedErrorVisitor(locked_rot, ye.lockedError))
            return ye

        cls._adjust_by_error(tracker, yawCorrection, err_fn)

    @classmethod
    def _adjust_moving_tracker(
        cls,
        tracker: Tracker,
        trackers: TrackerSkeleton,
        yawCorrection: Angle,
        config: StayAlignedConfig,
        extraYawRad: Optional[Callable[[Tracker], float]] = None,
    ) -> None:
        center_yaw = CenterYaw.ofSkeleton(trackers, extraYawRad)
        if center_yaw is None:
            return
        pose = PlayerPose.ofTrackers(trackers)
        relaxed_pose = RelaxedPose.forPose(pose, config)
        if relaxed_pose is None:
            return

        def err_fn(t: Tracker) -> YawErrors:
            ye = YawErrors()
            trackers.visit(
                t, CenterErrorVisitor(center_yaw, relaxed_pose, ye.centerError, extraYawRad)
            )
            trackers.visit(t, NeighborErrorVisitor(relaxed_pose, ye.neighborError, extraYawRad))
            return ye

        cls._adjust_by_error(tracker, yawCorrection, err_fn)

    @classmethod
    def _adjust_by_error(
        cls,
        tracker: Tracker,
        yawCorrection: Angle,
        error_fn: Callable[[Tracker], YawErrors],
    ) -> None:
        state = tracker.stayAligned
        cur_yaw = state.yawCorrection
        cur_err = error_fn(tracker)

        pos_yaw = cur_yaw + yawCorrection
        state.yawCorrection = pos_yaw
        pos_err = error_fn(tracker)

        neg_yaw = cur_yaw - yawCorrection
        state.yawCorrection = neg_yaw
        neg_err = error_fn(tracker)

        pos_delta = cls._gradient(pos_err, cur_err)
        neg_delta = cls._gradient(neg_err, cur_err)

        if pos_delta < Angle.ZERO and pos_delta < neg_delta:
            state.yawCorrection = pos_yaw
            state.yawErrors = pos_err
        elif neg_delta < Angle.ZERO:
            state.yawCorrection = neg_yaw
            state.yawErrors = neg_err
        else:
            state.yawCorrection = cur_yaw
            state.yawErrors = cur_err

    @staticmethod
    def _gradient(errors: YawErrors, base: YawErrors) -> Angle:
        return (
            (errors.lockedError.toL2Norm() - base.lockedError.toL2Norm())
            * StayAlignedDefaults.YAW_ERRORS_LOCKED_ERROR_WEIGHT
            + (errors.centerError.toL2Norm() - base.centerError.toL2Norm())
            * StayAlignedDefaults.YAW_ERRORS_CENTER_ERROR_WEIGHT
            + (errors.neighborError.toL2Norm() - base.neighborError.toL2Norm())
            * StayAlignedDefaults.YAW_ERRORS_NEIGHBOR_ERROR_WEIGHT
        )


class StayAligned:
    """Instance-owned StayAligned round-robin manager (StayAligned.kt L15-87).

    Mutable `nextTrackerIndex` lives on the instance rather than module globals
    so independent runs never leak state.
    """

    __slots__ = ("nextTrackerIndex",)

    def __init__(self) -> None:
        self.nextTrackerIndex: int = 0

    def reset(self) -> None:
        self.nextTrackerIndex = 0

    def adjustNextTracker(
        self,
        trackers: TrackerSkeleton,
        config: StayAlignedConfig,
        skipTracker: Optional[Callable[[Tracker], bool]] = None,
        extraYawRad: Optional[Callable[[Tracker], float]] = None,
        timePerFrameSec: float = 0.001,
    ) -> None:
        # StayAligned.kt L27-86
        if not config.enabled:
            return
        num_trackers = len(trackers.allTrackers)
        if num_trackers == 0:
            return

        tracker_to_adjust = trackers.allTrackers[self.nextTrackerIndex % num_trackers]
        self.nextTrackerIndex += 1

        if not tracker_to_adjust.status.sendData:
            return

        if skipTracker is not None and skipTracker(tracker_to_adjust):
            if not tracker_to_adjust.stayAligned.hideCorrection:
                tracker_to_adjust.stayAligned.hideCorrection = True
            if tracker_to_adjust.stayAligned.yawCorrection != Angle.ZERO:
                tracker_to_adjust.stayAligned.yawCorrection = Angle.ZERO
            return

        if not tracker_to_adjust.isImu():
            return

        tracker_to_adjust.stayAligned.hideCorrection = config.hideYawCorrection

        yaw_corr_per_sec = StayAlignedDefaults.yawCorrectionForImu(tracker_to_adjust.imuType)
        if yaw_corr_per_sec == Angle.ZERO:
            return

        yaw_correction = yaw_corr_per_sec * float(timePerFrameSec) * float(num_trackers)
        AdjustTrackerYaw.adjust(
            tracker_to_adjust,
            trackers,
            yaw_correction,
            config,
            extraYawRad,
        )


# ---------------------------------------------------------------------------
# Per-slot SHARK ownership gating helpers (IkHeadingManager.kt L546-629 &
# HumanSkeleton.kt L592-614)
# ---------------------------------------------------------------------------

_IMU_HIP = 0
_IMU_WAIST = 1
_IMU_CHEST = 2
_IMU_L_THIGH = 3
_IMU_R_THIGH = 4
_IMU_L_SHIN = 5
_IMU_R_SHIN = 6
_IMU_L_UA = 7
_IMU_R_UA = 8


def isTrackerControlledBySharkOperational(
    skeleton: HumanSkeleton,
    tracker: Tracker,
    autoHeading: Optional[object] = None,
) -> bool:
    """Exact mirror of IkHeadingManager.isTrackerControlledBySharkOperational (L559-587)."""
    if not tracker.status.sendData:
        return False
    if tracker.isExternal6DofOpticalFlag:
        return False
    if (
        tracker is skeleton.hipTracker
        or tracker is skeleton.waistTracker
        or tracker is skeleton.chestTracker
        or tracker is skeleton.leftUpperLegTracker
        or tracker is skeleton.rightUpperLegTracker
        or tracker is skeleton.leftLowerLegTracker
        or tracker is skeleton.rightLowerLegTracker
    ):
        return True
    chest_live = skeleton.chestTracker is not None and skeleton.chestTracker.status.sendData
    if not chest_live and tracker is skeleton.upperChestTracker:
        return True
    if autoHeading is not None:
        if (
            tracker is skeleton.leftUpperArmTracker
            and getattr(autoHeading, "hasLeftArm", False)
            and not tracker.needReset
        ):
            return True
        if (
            tracker is skeleton.rightUpperArmTracker
            and getattr(autoHeading, "hasRightArm", False)
            and not tracker.needReset
        ):
            return True
    return False


def isTrackerControlledByShark(
    skeleton: HumanSkeleton,
    tracker: Optional[Tracker],
    ikHeadingManager: Optional[object] = None,
) -> bool:
    """Exact mirror of IkHeadingManager.isTrackerControlledByShark (L554-557)."""
    if tracker is None or not tracker.status.sendData or ikHeadingManager is None:
        return False
    if not ikHeadingManager.shouldPauseStockStayAligned():
        return False
    if hasattr(ikHeadingManager, "isTrackerControlledBySharkOperational"):
        return bool(ikHeadingManager.isTrackerControlledBySharkOperational(tracker))
    auto_heading = getattr(ikHeadingManager, "autoHeading", None)
    return isTrackerControlledBySharkOperational(skeleton, tracker, auto_heading)


def getDownstreamYawRadForTracker(
    skeleton: HumanSkeleton,
    tracker: Optional[Tracker],
    ikHeadingManager: Optional[object] = None,
) -> float:
    """Exact mirror of IkHeadingManager.getDownstreamYawRadForTracker (L595-629).

    Allows StayAligned on non-SHARK slots (e.g., 8T physical feet, neck, separate
    upper chest) to see SHARK-corrected parent headings.
    """
    if ikHeadingManager is None or tracker is None or not tracker.status.sendData:
        return 0.0
    if not getattr(ikHeadingManager, "sharkMasterEnabled", False):
        return 0.0
    auto_heading = getattr(ikHeadingManager, "autoHeading", None)
    if auto_heading is None or not auto_heading.isApplyingLive():
        return 0.0
    if tracker.isExternal6DofOpticalFlag:
        return 0.0

    slot = -1
    if tracker is skeleton.hipTracker:
        slot = _IMU_HIP
    elif tracker is skeleton.waistTracker:
        if skeleton.hipTracker is not None and skeleton.hipTracker.status.sendData:
            slot = _IMU_WAIST
        else:
            slot = _IMU_HIP
    elif tracker is skeleton.chestTracker:
        slot = _IMU_CHEST
    elif tracker is skeleton.upperChestTracker and (
        skeleton.chestTracker is None or not skeleton.chestTracker.status.sendData
    ):
        slot = _IMU_CHEST
    elif tracker is skeleton.leftUpperLegTracker:
        slot = _IMU_L_THIGH
    elif tracker is skeleton.rightUpperLegTracker:
        slot = _IMU_R_THIGH
    elif tracker is skeleton.leftLowerLegTracker:
        slot = _IMU_L_SHIN
    elif tracker is skeleton.rightLowerLegTracker:
        slot = _IMU_R_SHIN
    elif tracker is skeleton.leftUpperArmTracker and getattr(auto_heading, "hasLeftArm", False):
        slot = _IMU_L_UA
    elif tracker is skeleton.rightUpperArmTracker and getattr(auto_heading, "hasRightArm", False):
        slot = _IMU_R_UA

    return float(auto_heading.getAppliedYawRad(slot)) if slot >= 0 else 0.0


def stepStayAlignedForSkeleton(
    skeleton: HumanSkeleton,
    stayAligned: StayAligned,
    timePerFrameSec: float = 0.001,
) -> None:
    """Per-slot SHARK-gated StayAligned step matching HumanSkeleton.updatePose (L592-614)."""
    ik_mgr = skeleton.ikHeadingManager
    if ik_mgr is not None and ik_mgr.shouldPauseStockStayAligned():
        for t in skeleton.trackerSkeleton.allTrackers:
            sa = t.stayAligned
            if not sa.hideCorrection or sa.yawCorrection != Angle.ZERO:
                if ik_mgr.isTrackerControlledBySharkOperational(t):
                    sa.hideCorrection = True
                    sa.yawCorrection = Angle.ZERO
        if skeleton.stayAlignedConfig.enabled:
            stayAligned.adjustNextTracker(
                skeleton.trackerSkeleton,
                skeleton.stayAlignedConfig,
                skipTracker=skeleton._sharkStayAlignedSkip,
                extraYawRad=skeleton._sharkStayAlignedExtraYawRad,
                timePerFrameSec=timePerFrameSec,
            )
    elif skeleton.stayAlignedConfig.enabled:
        stayAligned.adjustNextTracker(
            skeleton.trackerSkeleton,
            skeleton.stayAlignedConfig,
            timePerFrameSec=timePerFrameSec,
        )
