"""1-to-1 Python mirror of SlimeVR LegTweaks and LegTweaksBuffer.

Mirrors SlimeVR-Server @ 0b6adc1a4:
- ``dev/slimevr/config/LegTweaksConfig.kt``
- ``dev/slimevr/tracking/processor/skeleton/LegTweaksBuffer.kt``
- ``dev/slimevr/tracking/processor/skeleton/LegTweaks.kt``

Design invariants:
- Zero mutable module-level or class-level global state across runs.
  Skating velocity/acceleration thresholds are stored per ``LegTweaks`` /
  ``LegTweaksBuffer`` instance (defaulting to Kotlin companion defaults).
- ``tweakLegs()`` mutates ONLY the five computed lower-body trackers
  (``computedHipTracker``, ``computedLeftKneeTracker``,
  ``computedRightKneeTracker``, ``computedLeftFootTracker``,
  ``computedRightFootTracker``) and NEVER mutates any ``Bone``.
- Supports deterministic replay timing via ``setStepDtOverrideForTest(dtS)``
  matching ``EtalonReplayRunner.java:1932-1933, 2429-2431, 4303, 4359-4365``.
"""
from __future__ import annotations

import math
import time
from typing import Any, Optional

import numpy as np

from shark_py.slimevr.math_quat import (
    EulerAngles,
    EulerOrder,
    Quaternion,
    Vector3,
    _mk_v3,
    clamp,
)

# ---------------------------------------------------------------------------
# Internal IEEE-754 scalar helpers (zero-allocation, Kotlin/JVM float parity)
# ---------------------------------------------------------------------------

_TWO_PI: float = 2.0 * math.pi
_sqrt = math.sqrt
_V3_NULL = Vector3.NULL


def _ieee_div(num: float, den: float) -> float:
    """IEEE-754 float division without raising ZeroDivisionError."""
    if den != 0.0:
        return num / den
    if num == 0.0 or math.isnan(num):
        return math.nan
    return math.inf if num > 0.0 else -math.inf


def _ieee_asin(x: float) -> float:
    """IEEE-754 asin returning NaN outside [-1, 1] like Kotlin/JVM asin."""
    if math.isnan(x) or x < -1.0 or x > 1.0:
        return math.nan
    return math.asin(x)


def _quat_col_z_unit_xyz(q: Quaternion) -> tuple[float, float, float]:
    """Unit third column of R(q) as plain floats (zero Vector3 alloc)."""
    w = q.w
    x = q.x
    y = q.y
    z = q.z
    d = w * w + x * x + y * y + z * z
    if d == 0.0:
        return 0.0, 0.0, 0.0
    inv_d = 1.0 / d
    zx = 2.0 * (w * y + x * z) * inv_d
    zy = 2.0 * (y * z - w * x) * inv_d
    zz = (w * w - x * x - y * y + z * z) * inv_d
    m = _sqrt(zx * zx + zy * zy + zz * zz)
    if m == 0.0:
        return 0.0, 0.0, 0.0
    inv_m = 1.0 / m
    return zx * inv_m, zy * inv_m, zz * inv_m


def _quat_col_z_unit(q: Quaternion) -> Vector3:
    """Unit third column of R(q), matching ``q.toMatrix().z.unit()``."""
    zx, zy, zz = _quat_col_z_unit_xyz(q)
    if zx == 0.0 and zy == 0.0 and zz == 0.0:
        return _V3_NULL
    return _mk_v3(zx, zy, zz)


def _get_skeleton_toggle(hpm: Any, toggle_name: str, default: bool) -> bool:
    """Read a SkeletonConfigToggles boolean from HumanPoseManager cleanly."""
    if hpm is None:
        return default
    try:
        from shark_py.slimevr.human_skeleton import SkeletonConfigToggles

        toggle_enum = getattr(SkeletonConfigToggles, toggle_name, None)
        if toggle_enum is not None:
            return bool(hpm.getToggle(toggle_enum))
    except Exception:
        pass
    try:
        return bool(hpm.getToggle(toggle_name))
    except Exception:
        return default


# ---------------------------------------------------------------------------
# LegTweaksConfig (mirror of dev/slimevr/config/LegTweaksConfig.kt)
# ---------------------------------------------------------------------------


class LegTweaksConfig:
    """Configuration for LegTweaks (LegTweaksConfig.kt L3-6)."""

    __slots__ = ("correctionStrength", "alwaysUseFloorclip")

    def __init__(
        self,
        correctionStrength: float = 0.3,
        alwaysUseFloorclip: bool = False,
    ) -> None:
        self.correctionStrength: float = float(correctionStrength)
        self.alwaysUseFloorclip: bool = bool(alwaysUseFloorclip)


# ---------------------------------------------------------------------------
# LegTweaksBuffer (mirror of LegTweaksBuffer.kt)
# ---------------------------------------------------------------------------


class LegTweaksBuffer:
    """Per-frame linked ring buffer for foot-lock & skating state (LegTweaksBuffer.kt)."""

    # Immutable default constants (LegTweaksBuffer.kt L28-88)
    STATE_UNKNOWN: int = 0
    LOCKED: int = 1
    UNLOCKED: int = 2
    FOOT_ACCEL: int = 3
    ANKLE_ACCEL: int = 4
    NS_CONVERT: float = 1.0e9
    BUFFER_LEN: int = 10
    GRAVITY: Vector3 = Vector3(0.0, -9.81, 0.0)
    GRAVITY_MAGNITUDE: float = GRAVITY.len()

    SKATING_DISTANCE_CUTOFF: float = 0.5
    SKATING_ROTVELOCITY_THRESHOLD: float = 4.5
    SKATING_LOCK_ENGAGE_PERCENT: float = 1.1
    FLOOR_DISTANCE_CUTOFF: float = 0.065
    SIX_TRACKER_TOLERANCE: float = -0.10
    FORCE_VECTOR_TO_PRESSURE: Vector3 = Vector3(0.25, 1.0, 0.25)
    FORCE_ERROR_TOLERANCE_SQR: float = 16.0  # 4.0^2
    FORCE_VECTOR_FALLBACK: tuple[float, float] = (0.1, 0.1)

    # Default thresholds (kept immutable on class; instances hold mutable copies)
    SKATING_VELOCITY_THRESHOLD: float = 2.4
    SKATING_ACCELERATION_THRESHOLD: float = 0.8

    PARAM_SCALAR_MAX: float = 3.2
    PARAM_SCALAR_MIN: float = 0.25
    PARAM_SCALAR_MID: float = 1.0

    MAX_SCALAR_ACCEL: float = 0.2
    MIN_SCALAR_ACCEL: float = 0.9

    MAX_SCALAR_DORMANT: float = 0.2
    MIN_SCALAR_DORMANT: float = 1.50

    MIN_SCALAR_ACTIVE: float = 1.75
    MAX_SCALAR_ACTIVE: float = 0.1

    PRESSURE_SCALAR_MIN: float = 0.1
    PRESSURE_SCALAR_MAX: float = 1.9

    SKATING_CUTOFF_ENGAGE: float = SKATING_DISTANCE_CUTOFF * SKATING_LOCK_ENGAGE_PERCENT
    SKATING_VELOCITY_CUTOFF_ENGAGE: float = (
        SKATING_VELOCITY_THRESHOLD * SKATING_LOCK_ENGAGE_PERCENT
    )
    SKATING_ACCELERATION_CUTOFF_ENGAGE: float = (
        SKATING_ACCELERATION_THRESHOLD * SKATING_LOCK_ENGAGE_PERCENT
    )
    SKATING_ROTATIONAL_VELOCITY_CUTOFF_ENGAGE: float = (
        SKATING_ROTVELOCITY_THRESHOLD * SKATING_LOCK_ENGAGE_PERCENT
    )

    __slots__ = (
        "timeOfFrame",
        "leftLegState",
        "rightLegState",
        "leftLegNumericalState",
        "rightLegNumericalState",
        "leftFootPosition",
        "rightFootPosition",
        "leftKneePosition",
        "rightKneePosition",
        "hipPosition",
        "leftFootRotation",
        "rightFootRotation",
        "leftFootPositionCorrected",
        "rightFootPositionCorrected",
        "leftKneePositionCorrected",
        "rightKneePositionCorrected",
        "hipPositionCorrected",
        "leftFootRotationCorrected",
        "rightFootRotationCorrected",
        "leftFootVelocity",
        "leftFootVelocityMagnitude",
        "rightFootVelocity",
        "rightFootVelocityMagnitude",
        "_leftFootAngleDiff",
        "_rightFootAngleDiff",
        "leftFootAcceleration",
        "leftFootAccelerationMagnitude",
        "rightFootAcceleration",
        "rightFootAccelerationMagnitude",
        "centerOfMass",
        "centerOfMassVelocity",
        "centerOfMassAcceleration",
        "parent",
        "_frameNumber",
        "_detectionMode",
        "_accelerationAboveThresholdLeft",
        "_accelerationAboveThresholdRight",
        "_leftFloorLevel",
        "_rightFloorLevel",
        "isStanding",
        "_leftFootSensitivityVel",
        "_rightFootSensitivityVel",
        "_leftFootSensitivityAccel",
        "_rightFootSensitivityAccel",
        "_skatingVelocityThreshold",
        "_skatingAccelerationThreshold",
        "_skatingVelocityCutoffEngage",
        "_skatingAccelerationCutoffEngage",
    )

    def __init__(
        self,
        leftFootPosition: Optional[Vector3] = None,
        rightFootPosition: Optional[Vector3] = None,
        leftKneePosition: Optional[Vector3] = None,
        rightKneePosition: Optional[Vector3] = None,
        leftFootRotation: Optional[Quaternion] = None,
        rightFootRotation: Optional[Quaternion] = None,
        leftFloorLevel: float = 0.0,
        rightFloorLevel: float = 0.0,
        leftFootAcceleration: Optional[Vector3] = None,
        rightFootAcceleration: Optional[Vector3] = None,
        accelerationMode: int = ANKLE_ACCEL,
        hipPosition: Optional[Vector3] = None,
        centerOfMass: Optional[Vector3] = None,
        parent: Optional[LegTweaksBuffer] = None,
        active: bool = False,
        timeOfFrame: Optional[int] = None,
        *,
        skatingVelocityThreshold: Optional[float] = None,
        skatingAccelerationThreshold: Optional[float] = None,
    ) -> None:
        # LegTweaksBuffer.kt L23-25, L111-234
        self.timeOfFrame: int = (
            time.perf_counter_ns() if timeOfFrame is None else int(timeOfFrame)
        )

        # Instance-scoped thresholds (inherit from parent if not explicitly passed)
        if skatingVelocityThreshold is not None:
            vel_thresh = float(skatingVelocityThreshold)
        elif parent is not None:
            vel_thresh = parent._skatingVelocityThreshold
        else:
            vel_thresh = self.SKATING_VELOCITY_THRESHOLD

        if skatingAccelerationThreshold is not None:
            acc_thresh = float(skatingAccelerationThreshold)
        elif parent is not None:
            acc_thresh = parent._skatingAccelerationThreshold
        else:
            acc_thresh = self.SKATING_ACCELERATION_THRESHOLD

        self._skatingVelocityThreshold: float = vel_thresh
        self._skatingAccelerationThreshold: float = acc_thresh
        self._skatingVelocityCutoffEngage: float = (
            vel_thresh * self.SKATING_LOCK_ENGAGE_PERCENT
        )
        self._skatingAccelerationCutoffEngage: float = (
            acc_thresh * self.SKATING_LOCK_ENGAGE_PERCENT
        )

        # Leg states (LegTweaksBuffer.kt L112-117)
        self.leftLegState: int = self.STATE_UNKNOWN
        self.rightLegState: int = self.STATE_UNKNOWN
        self.leftLegNumericalState: float = 0.0
        self.rightLegNumericalState: float = 0.0

        # Positions and rotations (LegTweaksBuffer.kt L120-149)
        self.leftFootPosition: Vector3 = (
            Vector3.NULL if leftFootPosition is None else leftFootPosition
        )
        self.rightFootPosition: Vector3 = (
            Vector3.NULL if rightFootPosition is None else rightFootPosition
        )
        self.leftKneePosition: Vector3 = (
            Vector3.NULL if leftKneePosition is None else leftKneePosition
        )
        self.rightKneePosition: Vector3 = (
            Vector3.NULL if rightKneePosition is None else rightKneePosition
        )
        self.hipPosition: Vector3 = Vector3.NULL if hipPosition is None else hipPosition
        self.leftFootRotation: Quaternion = (
            Quaternion.IDENTITY if leftFootRotation is None else leftFootRotation
        )
        self.rightFootRotation: Quaternion = (
            Quaternion.IDENTITY if rightFootRotation is None else rightFootRotation
        )
        self.leftFootPositionCorrected: Vector3 = Vector3.NULL
        self.rightFootPositionCorrected: Vector3 = Vector3.NULL
        self.leftKneePositionCorrected: Vector3 = Vector3.NULL
        self.rightKneePositionCorrected: Vector3 = Vector3.NULL
        self.hipPositionCorrected: Vector3 = Vector3.NULL
        self.leftFootRotationCorrected: Quaternion = Quaternion.IDENTITY
        self.rightFootRotationCorrected: Quaternion = Quaternion.IDENTITY

        # Velocities (LegTweaksBuffer.kt L152-161)
        self.leftFootVelocity: Vector3 = Vector3.NULL
        self.leftFootVelocityMagnitude: float = 0.0
        self.rightFootVelocity: Vector3 = Vector3.NULL
        self.rightFootVelocityMagnitude: float = 0.0
        self._leftFootAngleDiff: float = 0.0
        self._rightFootAngleDiff: float = 0.0

        # Acceleration (LegTweaksBuffer.kt L164-171)
        self.leftFootAcceleration: Vector3 = (
            Vector3.NULL if leftFootAcceleration is None else leftFootAcceleration
        )
        self.leftFootAccelerationMagnitude: float = 0.0
        self.rightFootAcceleration: Vector3 = (
            Vector3.NULL if rightFootAcceleration is None else rightFootAcceleration
        )
        self.rightFootAccelerationMagnitude: float = 0.0

        # Center of mass (LegTweaksBuffer.kt L174-179)
        self.centerOfMass: Vector3 = Vector3.NULL if centerOfMass is None else centerOfMass
        self.centerOfMassVelocity: Vector3 = Vector3.NULL
        self.centerOfMassAcceleration: Vector3 = Vector3.NULL

        # Other data (LegTweaksBuffer.kt L182-197)
        self.parent: Optional[LegTweaksBuffer] = parent
        self._frameNumber: int = 0  # higher number is older frame
        self._detectionMode: int = int(accelerationMode)
        self._accelerationAboveThresholdLeft: bool = True
        self._accelerationAboveThresholdRight: bool = True
        self._leftFloorLevel: float = float(leftFloorLevel)
        self._rightFloorLevel: float = float(rightFloorLevel)
        self.isStanding: bool = False

        self._leftFootSensitivityVel: float = 1.0
        self._rightFootSensitivityVel: float = 1.0
        self._leftFootSensitivityAccel: float = 1.0
        self._rightFootSensitivityAccel: float = 1.0

        # Secondary constructor body runs when parent is provided (LegTweaksBuffer.kt L200-234)
        if parent is not None:
            self._calculateFootAttributes(bool(active))

    # Instance-scoped threshold accessors (no mutable class globals)
    def setSkatingVelocityThreshold(self, value: float) -> None:
        v = float(value)
        self._skatingVelocityThreshold = v
        self._skatingVelocityCutoffEngage = v * self.SKATING_LOCK_ENGAGE_PERCENT

    def getSkatingVelocityThreshold(self) -> float:
        return self._skatingVelocityThreshold

    def setSkatingAccelerationThreshold(self, value: float) -> None:
        v = float(value)
        self._skatingAccelerationThreshold = v
        self._skatingAccelerationCutoffEngage = v * self.SKATING_LOCK_ENGAGE_PERCENT

    def getSkatingAccelerationThreshold(self) -> float:
        return self._skatingAccelerationThreshold

    def setPositions(
        self,
        leftFootPosition: Vector3,
        rightFootPosition: Vector3,
        leftKneePosition: Vector3,
        rightKneePosition: Vector3,
        hipPosition: Vector3,
    ) -> None:
        # LegTweaksBuffer.kt L236-248
        self.leftFootPosition = leftFootPosition
        self.rightFootPosition = rightFootPosition
        self.leftKneePosition = leftKneePosition
        self.rightKneePosition = rightKneePosition
        self.hipPosition = hipPosition

    def setCorrectedPositions(
        self,
        leftFootPosition: Vector3,
        rightFootPosition: Vector3,
        leftKneePosition: Vector3,
        rightKneePosition: Vector3,
        hipPosition: Vector3,
    ) -> None:
        # LegTweaksBuffer.kt L250-262
        self.leftFootPositionCorrected = leftFootPosition
        self.rightFootPositionCorrected = rightFootPosition
        self.leftKneePositionCorrected = leftKneePosition
        self.rightKneePositionCorrected = rightKneePosition
        self.hipPositionCorrected = hipPosition

    def setCorrectedRotations(
        self,
        leftFootRotation: Quaternion,
        rightFootRotation: Quaternion,
    ) -> None:
        # LegTweaksBuffer.kt L264-267
        self.leftFootRotationCorrected = leftFootRotation
        self.rightFootRotationCorrected = rightFootRotation

    def getTimeDelta(self) -> float:
        """Return 1 / delta_t_s matching ``LegTweaksBuffer.kt:270``."""
        if self.parent is None:
            return 0.0
        dt_s = (self.timeOfFrame - self.parent.timeOfFrame) / self.NS_CONVERT
        return _ieee_div(1.0, dt_s)

    def getLeftFootLocation(self) -> Vector3:
        """Convenience accessor returning raw left foot position for this frame."""
        return self.leftFootPosition

    def getRightFootLocation(self) -> Vector3:
        """Convenience accessor returning raw right foot position for this frame."""
        return self.rightFootPosition

    def getLeftFootLocked(self) -> bool:
        """Convenience accessor returning True iff left foot state is LOCKED."""
        return self.leftLegState == self.LOCKED

    def getRightFootLocked(self) -> bool:
        """Convenience accessor returning True iff right foot state is LOCKED."""
        return self.rightLegState == self.LOCKED

    def _calculateFootAttributes(self, active: bool) -> None:
        # LegTweaksBuffer.kt L273-298 (exact call order preserved verbatim)
        self._updateFrameNumber(0)

        self._computeVelocity()
        self._computeAccelerationMagnitude()
        self._computeComAttributes()

        if self._detectionMode == self.FOOT_ACCEL:
            self._computeAccelerationAboveThresholdFootTrackers()
        else:
            self._computeAccelerationAboveThresholdAnkleTrackers()

        self._computeScalar()

        if (not active) or self.parent is None:
            self.leftLegState = self.UNLOCKED
            self.rightLegState = self.UNLOCKED
        else:
            self._computeState()

    def _updateFrameNumber(self, frameNumber: int) -> None:
        # LegTweaksBuffer.kt L301-305 (iterative equivalent, trims at BUFFER_LEN)
        node: Optional[LegTweaksBuffer] = self
        idx = frameNumber
        while node is not None:
            node._frameNumber = idx
            if idx >= self.BUFFER_LEN:
                node.parent = None
                break
            node = node.parent
            idx += 1

    def _computeState(self) -> None:
        # LegTweaksBuffer.kt L308-337
        parent = self.parent
        assert parent is not None
        left_diff = self._getFootHorizontalDifference(
            parent.leftFootPositionCorrected, self.leftFootPosition
        )
        right_diff = self._getFootHorizontalDifference(
            parent.rightFootPositionCorrected, self.rightFootPosition
        )

        self.leftLegState = self.checkState(
            parent.leftLegState,
            left_diff,
            self.leftFootVelocityMagnitude,
            self._leftFootSensitivityVel,
            self._leftFootAngleDiff,
            self._leftFloorLevel,
            self._accelerationAboveThresholdLeft,
            self.leftFootPosition,
        )
        self.rightLegState = self.checkState(
            parent.rightLegState,
            right_diff,
            self.rightFootVelocityMagnitude,
            self._rightFootSensitivityVel,
            self._rightFootAngleDiff,
            self._rightFloorLevel,
            self._accelerationAboveThresholdRight,
            self.rightFootPosition,
        )

        self._computeNumericalState()

    def checkState(
        self,
        legState: int,
        horizontalDifference: float,
        velocityMagnitude: float,
        velocitySensitivity: float,
        angleDiff: float,
        floorLevel: float,
        accelerationAboveThreshold: bool,
        footPosition: Vector3,
    ) -> int:
        """Evaluate LOCKED vs UNLOCKED transition (LegTweaksBuffer.kt L340-373)."""
        time_step = self.getTimeDelta()
        if legState == self.UNLOCKED:
            if (
                horizontalDifference > self.SKATING_CUTOFF_ENGAGE
                or (
                    velocityMagnitude * time_step
                    > self._skatingVelocityCutoffEngage * velocitySensitivity
                )
                or (
                    angleDiff * time_step
                    > self.SKATING_ROTATIONAL_VELOCITY_CUTOFF_ENGAGE * velocitySensitivity
                )
                or footPosition.y > floorLevel + self.FLOOR_DISTANCE_CUTOFF
                or accelerationAboveThreshold
            ):
                return self.UNLOCKED
            return self.LOCKED
        if (
            horizontalDifference > self.SKATING_DISTANCE_CUTOFF
            or (
                velocityMagnitude * time_step
                > self._skatingVelocityThreshold * velocitySensitivity
            )
            or (
                angleDiff * time_step
                > self.SKATING_ROTVELOCITY_THRESHOLD * velocitySensitivity
            )
            or footPosition.y > floorLevel + self.FLOOR_DISTANCE_CUTOFF
            or accelerationAboveThreshold
        ):
            return self.UNLOCKED
        return self.LOCKED

    def _computeNumericalState(self) -> None:
        # LegTweaksBuffer.kt L377-390
        self.leftLegNumericalState = self._computeNumericalStateSide(
            self.leftFootVelocityMagnitude,
            self.leftFootAccelerationMagnitude,
            self._leftFootSensitivityAccel,
            self._leftFootSensitivityVel,
        )
        self.rightLegNumericalState = self._computeNumericalStateSide(
            self.rightFootVelocityMagnitude,
            self.rightFootAccelerationMagnitude,
            self._rightFootSensitivityAccel,
            self._rightFootSensitivityVel,
        )

    def _computeNumericalStateSide(
        self,
        velocityMagnitude: float,
        accelerationMagnitude: float,
        accelSensitivity: float,
        velSensitivity: float,
    ) -> float:
        # LegTweaksBuffer.kt L394-409
        time_step = self.getTimeDelta()
        velocity = velocityMagnitude * time_step
        velocity_pct = _ieee_div(
            velocity, self._skatingVelocityThreshold * velSensitivity
        )
        accel_pct = _ieee_div(
            accelerationMagnitude,
            self._skatingAccelerationThreshold * accelSensitivity,
        )
        return (velocity_pct + accel_pct) * 0.5

    @staticmethod
    def _getFootHorizontalDifference(
        correctedPosition: Vector3, position: Vector3
    ) -> float:
        # LegTweaksBuffer.kt L413-420
        dx = correctedPosition.x - position.x
        dz = correctedPosition.z - position.z
        return math.hypot(dx, dz)

    @staticmethod
    def _getFootAngularVelocity(oldRot: Quaternion, rot: Quaternion) -> float:
        # LegTweaksBuffer.kt L423: (rot.toMatrix().z.unit() - oldRot.toMatrix().z.unit()).len()
        ux, uy, uz = _quat_col_z_unit_xyz(rot)
        ox, oy, oz = _quat_col_z_unit_xyz(oldRot)
        dx = ux - ox
        dy = uy - oy
        dz = uz - oz
        return _sqrt(dx * dx + dy * dy + dz * dz)

    def _computeVelocity(self) -> None:
        # LegTweaksBuffer.kt L426-434
        parent = self.parent
        if parent is None:
            return
        lf = self.leftFootPosition
        plf = parent.leftFootPosition
        lvx = lf.x - plf.x
        lvy = lf.y - plf.y
        lvz = lf.z - plf.z
        self.leftFootVelocity = _mk_v3(lvx, lvy, lvz)
        self.leftFootVelocityMagnitude = _sqrt(lvx * lvx + lvy * lvy + lvz * lvz)
        rf = self.rightFootPosition
        prf = parent.rightFootPosition
        rvx = rf.x - prf.x
        rvy = rf.y - prf.y
        rvz = rf.z - prf.z
        self.rightFootVelocity = _mk_v3(rvx, rvy, rvz)
        self.rightFootVelocityMagnitude = _sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
        self._leftFootAngleDiff = self._getFootAngularVelocity(
            parent.leftFootRotation, self.leftFootRotation
        )
        self._rightFootAngleDiff = self._getFootAngularVelocity(
            parent.rightFootRotation, self.rightFootRotation
        )

    def _getNParent(self, n: int) -> Optional[LegTweaksBuffer]:
        # LegTweaksBuffer.kt L437
        node: Optional[LegTweaksBuffer] = self
        rem = n
        while rem > 0 and node is not None and node.parent is not None:
            node = node.parent
            rem -= 1
        return node

    def _computeAccelerationMagnitude(self) -> None:
        # LegTweaksBuffer.kt L441-444
        la = self.leftFootAcceleration
        self.leftFootAccelerationMagnitude = _sqrt(la.x * la.x + la.y * la.y + la.z * la.z)
        ra = self.rightFootAcceleration
        self.rightFootAccelerationMagnitude = _sqrt(ra.x * ra.x + ra.y * ra.y + ra.z * ra.z)

    def _computeComAttributes(self) -> None:
        # LegTweaksBuffer.kt L447-450
        parent = self.parent
        assert parent is not None
        cm = self.centerOfMass
        pcm = parent.centerOfMass
        vx = cm.x - pcm.x
        vy = cm.y - pcm.y
        vz = cm.z - pcm.z
        self.centerOfMassVelocity = _mk_v3(vx, vy, vz)
        pv = parent.centerOfMassVelocity
        self.centerOfMassAcceleration = _mk_v3(vx - pv.x, vy - pv.y, vz - pv.z)

    def _computeAccelerationAboveThresholdFootTrackers(self) -> None:
        # LegTweaksBuffer.kt L453-462
        thresh = self._skatingAccelerationCutoffEngage
        self._accelerationAboveThresholdLeft = (
            self.leftFootAccelerationMagnitude > thresh * self._leftFootSensitivityAccel
        )
        self._accelerationAboveThresholdRight = (
            self.rightFootAccelerationMagnitude > thresh * self._rightFootSensitivityAccel
        )

    def _computeAccelerationAboveThresholdAnkleTrackers(self) -> None:
        # LegTweaksBuffer.kt L466-475
        thresh = self._skatingAccelerationThreshold + self.SIX_TRACKER_TOLERANCE
        self._accelerationAboveThresholdLeft = (
            self.leftFootAccelerationMagnitude > thresh * self._leftFootSensitivityAccel
        )
        self._accelerationAboveThresholdRight = (
            self.rightFootAccelerationMagnitude > thresh * self._rightFootSensitivityAccel
        )

    def _computeScalar(self) -> None:
        # LegTweaksBuffer.kt L477-531
        left_scalar_accel = self._getFootScalarAccel(self.leftFootAccelerationMagnitude)
        right_scalar_accel = self._getFootScalarAccel(self.rightFootAccelerationMagnitude)

        left_scalar_vel = self._getFootLockLikelihood(
            self.leftFootVelocity,
            self.rightFootVelocity,
            self.leftFootVelocityMagnitude,
            self.rightFootVelocityMagnitude,
        )
        right_scalar_vel = self._getFootLockLikelihood(
            self.rightFootVelocity,
            self.leftFootVelocity,
            self.rightFootVelocityMagnitude,
            self.leftFootVelocityMagnitude,
        )

        p_left, p_right = self._getPressurePrediction()

        # Exact Kotlin operator precedence: scalar_accel + (scalar_vel / 2.0)
        self._leftFootSensitivityVel = (
            left_scalar_accel + left_scalar_vel / 2.0
        ) * clamp(p_left * 2.0, self.PRESSURE_SCALAR_MIN, self.PRESSURE_SCALAR_MAX)
        self._rightFootSensitivityVel = (
            right_scalar_accel + right_scalar_vel / 2.0
        ) * clamp(p_right * 2.0, self.PRESSURE_SCALAR_MIN, self.PRESSURE_SCALAR_MAX)

        self._leftFootSensitivityAccel = left_scalar_vel
        self._rightFootSensitivityAccel = right_scalar_vel

    def _getFootScalarAccel(self, accelMagnitude: float) -> float:
        # LegTweaksBuffer.kt L536-550 (verbatim: checks leftLegState)
        if self.leftLegState == self.LOCKED:
            if accelMagnitude < self.MAX_SCALAR_ACCEL:
                return self.PARAM_SCALAR_MAX
            if accelMagnitude > self.MIN_SCALAR_ACCEL:
                return (
                    self.PARAM_SCALAR_MAX
                    * (accelMagnitude - self.MIN_SCALAR_ACCEL)
                    / (self.MAX_SCALAR_ACCEL - self.MIN_SCALAR_ACCEL)
                )
        return self.PARAM_SCALAR_MID

    def _getFootLockLikelihood(
        self,
        primaryFootVel: Vector3,
        otherFootVel: Vector3,
        primaryFootVelMagnitude: float,
        otherFootVelMagnitude: float,
    ) -> float:
        # LegTweaksBuffer.kt L556-594
        if self.leftLegState == self.LOCKED and self.rightLegState == self.LOCKED:
            vx = primaryFootVel.x - otherFootVel.x
            vz = primaryFootVel.z - otherFootVel.z
            vel_diff_mag = math.hypot(vx, vz)
            if vel_diff_mag < self.MAX_SCALAR_DORMANT:
                return self.PARAM_SCALAR_MAX
            if vel_diff_mag > self.MIN_SCALAR_DORMANT:
                return (
                    self.PARAM_SCALAR_MAX
                    * (vel_diff_mag - self.MIN_SCALAR_DORMANT)
                    / (self.MAX_SCALAR_DORMANT - self.MIN_SCALAR_DORMANT)
                )

        vel_diff_abs = abs(primaryFootVelMagnitude - otherFootVelMagnitude)
        if vel_diff_abs > self.MIN_SCALAR_ACTIVE:
            return self.PARAM_SCALAR_MIN
        if vel_diff_abs < self.MAX_SCALAR_ACTIVE:
            return self.PARAM_SCALAR_MAX
        return (
            self.PARAM_SCALAR_MAX
            * (vel_diff_abs - self.MIN_SCALAR_ACTIVE)
            / (self.MAX_SCALAR_ACTIVE - self.MIN_SCALAR_ACTIVE)
            - self.PARAM_SCALAR_MID
        )

    def _getPressurePrediction(self) -> tuple[float, float]:
        # LegTweaksBuffer.kt L603-665 (scalarized zero-alloc hot path)
        cm = self.centerOfMass
        lf = self.leftFootPosition
        rf = self.rightFootPosition
        ldx = lf.x - cm.x
        ldy = lf.y - cm.y
        ldz = lf.z - cm.z
        lm = _sqrt(ldx * ldx + ldy * ldy + ldz * ldz)
        if lm == 0.0:
            lvx = lvy = lvz = 0.0
            llen = 0.0
        else:
            lvx = ldx / lm
            lvy = ldy / lm
            lvz = ldz / lm
            llen = _sqrt(lvx * lvx + lvy * lvy + lvz * lvz)

        rdx = rf.x - cm.x
        rdy = rf.y - cm.y
        rdz = rf.z - cm.z
        rm = _sqrt(rdx * rdx + rdy * rdy + rdz * rdz)
        if rm == 0.0:
            rvx = rvy = rvz = 0.0
            rlen = 0.0
        else:
            rvx = rdx / rm
            rvy = rdy / rm
            rvz = rdz / rm
            rlen = _sqrt(rvx * rvx + rvy * rvy + rvz * rvz)

        grav = self.GRAVITY_MAGNITUDE
        left_mag_half = _ieee_div(grav * lvy, llen) * 0.5
        right_mag_half = _ieee_div(grav * rvy, rlen) * 0.5

        lx, ly, lz, rx, ry, rz = self._findForceVectorsScalar(
            lvx * left_mag_half,
            lvy * left_mag_half,
            lvz * left_mag_half,
            rvx * right_mag_half,
            rvy * right_mag_half,
            rvz * right_mag_half,
        )

        cma = self.centerOfMassAcceleration
        ex = cma.x - (lx + rx)
        ey = cma.y - (-9.81 + ly + ry)
        ez = cma.z - (lz + rz)
        if (ex * ex + ey * ey + ez * ez) > self.FORCE_ERROR_TOLERANCE_SQR:
            self.isStanding = False
            return self.FORCE_VECTOR_FALLBACK
        self.isStanding = True

        f2p = self.FORCE_VECTOR_TO_PRESSURE
        fx = f2p.x
        fy = f2p.y
        fz = f2p.z
        lp_x = lx * fx
        lp_y = ly * fy
        lp_z = lz * fz
        left_pressure = _sqrt(lp_x * lp_x + lp_y * lp_y + lp_z * lp_z)
        rp_x = rx * fx
        rp_y = ry * fy
        rp_z = rz * fz
        right_pressure = _sqrt(rp_x * rp_x + rp_y * rp_y + rp_z * rp_z)

        left_cutoff = self._leftFloorLevel + self.FLOOR_DISTANCE_CUTOFF
        left_dist = (
            lf.y - left_cutoff
            if lf.y > left_cutoff
            else LegTweaks.NEARLY_ZERO
        )
        left_pressure *= _ieee_div(1.0, left_dist)

        right_cutoff = self._rightFloorLevel + self.FLOOR_DISTANCE_CUTOFF
        right_dist = (
            rf.y - right_cutoff
            if rf.y > right_cutoff
            else LegTweaks.NEARLY_ZERO
        )
        right_pressure *= _ieee_div(1.0, right_dist)

        pressure_sum = left_pressure + right_pressure
        left_pressure = _ieee_div(left_pressure, pressure_sum)
        right_pressure = _ieee_div(right_pressure, pressure_sum)
        return (left_pressure, right_pressure)

    def _findForceVectorsScalar(
        self,
        lx: float,
        ly: float,
        lz: float,
        rx: float,
        ry: float,
        rz: float,
    ) -> tuple[float, float, float, float, float, float]:
        # LegTweaksBuffer.kt L669-719: 100-iter 1% multiplicative stepping along l0, r0 rays.
        # Algebraic reduction: l = a*l0, r = b*r0 -> ||t - (a1*l0 + b*r0)||^2 < ||t - (a*l0 + b*r0)||^2
        # iff a*(1.005*ll) < tl - b*lr (for a1 = 1.01*a) and a*(0.995*ll) > tl - b*lr (for a2 = 0.99*a).
        cma = self.centerOfMassAcceleration
        tx = cma.x
        ty = cma.y + 9.81
        tz = cma.z

        ll = lx * lx + ly * ly + lz * lz
        rr = rx * rx + ry * ry + rz * rz
        lr = lx * rx + ly * ry + lz * rz
        tl = tx * lx + ty * ly + tz * lz
        tr = tx * rx + ty * ry + tz * rz

        ll_sp = 1.005 * ll
        ll_sm = 0.995 * ll
        rr_sp = 1.005 * rr
        rr_sm = 0.995 * rr

        a = 1.0
        b = 1.0
        for _ in range(100):
            rhs_l = tl - b * lr
            rhs_r = tr - a * lr
            changed = False
            if a * ll_sp < rhs_l:
                na = a * 1.01
                changed = True
            elif a * ll_sm > rhs_l:
                na = a * 0.99
                changed = True
            else:
                na = a

            if b * rr_sp < rhs_r:
                b *= 1.01
                changed = True
            elif b * rr_sm > rhs_r:
                b *= 0.99
                changed = True

            if not changed:
                break
            a = na

        return lx * a, ly * a, lz * a, rx * b, ry * b, rz * b

    def _findForceVectors(
        self,
        leftFootForceInit: Vector3,
        rightFootForceInit: Vector3,
    ) -> tuple[Vector3, Vector3]:
        lx, ly, lz, rx, ry, rz = self._findForceVectorsScalar(
            leftFootForceInit.x,
            leftFootForceInit.y,
            leftFootForceInit.z,
            rightFootForceInit.x,
            rightFootForceInit.y,
            rightFootForceInit.z,
        )
        return (_mk_v3(lx, ly, lz), _mk_v3(rx, ry, rz))

    def _detectOutsideForces(self, f1: Vector3, f2: Vector3) -> bool:
        # LegTweaksBuffer.kt L723-727
        ex = self.centerOfMassAcceleration.x - (f1.x + f2.x)
        ey = self.centerOfMassAcceleration.y - (-9.81 + f1.y + f2.y)
        ez = self.centerOfMassAcceleration.z - (f1.z + f2.z)
        return (ex * ex + ey * ey + ez * ez) > self.FORCE_ERROR_TOLERANCE_SQR

    def _getForceVectorError(self, testForce: Vector3, otherForce: Vector3) -> Vector3:
        # LegTweaksBuffer.kt L730
        return self.centerOfMassAcceleration - (testForce + otherForce + self.GRAVITY)


# ---------------------------------------------------------------------------
# LegTweaks (mirror of LegTweaks.kt)
# ---------------------------------------------------------------------------


class LegTweaks:
    """Lower-body floor-clip, skating, foot-plant, toe-snap, and floor-jump recovery.

    1-to-1 mirror of ``dev.slimevr.tracking.processor.skeleton.LegTweaks``
    (``SlimeVR-Server @ 0b6adc1a4``).
    """

    # SLIMELV2 live_flags bit index (EtalonReplayRunner.java:4303)
    LIVE_FLAGS_BIT_STANDING_ACTIVE: int = 23

    # Clip correction (LegTweaks.kt L33-34)
    DYNAMIC_DISPLACEMENT_CUTOFF: float = 1.0
    FLOOR_CALIBRATION_OFFSET: float = 0.0025

    # Skating correction (LegTweaks.kt L37-42)
    MIN_ACCEPTABLE_ERROR: float = 0.01
    MAX_ACCEPTABLE_ERROR: float = 0.05
    CORRECTION_WEIGHT_MIN: float = 0.55
    CORRECTION_WEIGHT_MAX: float = 0.70
    CONTINUOUS_CORRECTION_DIST: float = 0.5
    CONTINUOUS_CORRECTION_WARMUP: int = 175

    # Knee / hip correction (LegTweaks.kt L45-47)
    KNEE_CORRECTION_WEIGHT: float = 0.00
    KNEE_LATERAL_WEIGHT: float = 0.8
    WAIST_PUSH_WEIGHT: float = 0.2

    # COM calculation (LegTweaks.kt L50-57)
    HEAD_MASS: float = 0.0827
    THORAX_MASS: float = 0.1870
    ABDOMEN_MASS: float = 0.1320
    PELVIS_MASS: float = 0.1530
    THIGH_MASS: float = 0.1122
    LEG_AND_FOOT_MASS: float = 0.0620
    UPPER_ARM_MASS: float = 0.0263
    FOREARM_AND_HAND_MASS: float = 0.0224

    # Rotation correction (LegTweaks.kt L60-66)
    ROTATION_CORRECTION_VERTICAL: float = 0.1
    MAXIMUM_CORRECTION_ANGLE: float = 0.4
    MAXIMUM_CORRECTION_ANGLE_DELTA: float = 0.7
    MAXIMUM_TOE_DOWN_ANGLE: float = 0.8
    TOE_SNAP_COOLDOWN: float = 3.0
    MIN_DISTANCE_FOR_PLANT: float = 0.025
    MAX_DISTANCE_FOR_PLANT: float = 0.075

    # Misc (LegTweaks.kt L69-73)
    NEARLY_ZERO: float = 0.001
    STANDING_CUTOFF_VERTICAL: float = 0.65
    MAX_DISENGAGEMENT_OFFSET: float = 0.30
    DEFAULT_ARM_DISTANCE: float = 0.15
    MAX_CORRECTION_STRENGTH_DELTA: float = 1.0

    # Posture disengagement thresholds & smooth transition rates (s) (LegTweaks.kt L76-89)
    CHAIR_MAX_THIGH_UP_Y: float = 0.42
    CHAIR_MAX_HIP_RATIO: float = 0.65
    CROSS_MIN_THIGH_UP_Y: float = 0.40
    CROSS_MIN_SHIN_UP_Y: float = 0.58
    CROSS_FOOT_LIFT_M: float = 0.12
    KNEEL_MAX_SHIN_UP_Y: float = 0.35
    KNEEL_MAX_HIP_RATIO: float = 0.82
    LIE_MAX_TORSO_UP_Y: float = 0.55
    LIE_MAX_HIP_RATIO: float = 0.75
    LIE_MAX_SHIN_UP_Y: float = 0.45
    MIN_CALIBRATED_HIP_DIST_M: float = 0.10
    POSTURE_DISENGAGE_TAU_S: float = 0.25
    POSTURE_REENGAGE_TAU_S: float = 0.25
    POSTURE_ACTIVE_THRESH: float = 0.50

    # Mid-session floor-jump recovery thresholds (LegTweaks.kt L92-108)
    FLOOR_JUMP_MIN_DIFF_M: float = 0.25
    FLOOR_AUTO_REFINE_DIFF_M: float = 0.015
    FLOOR_JUMP_DWELL_S: float = 1.5
    FLOOR_BASELINE_WARMUP_S: float = 0.5
    FLOOR_BASELINE_EMA_TAU_S: float = 2.0
    FLOOR_JUMP_TARGET_TOL_M: float = 0.12
    FLOOR_JUMP_BRIEF_SWAY_S: float = 0.25
    FLOOR_FOOT_SPREAD_MAX_M: float = 0.06
    FLOOR_STRICT_SPREAD_MAX_M: float = 0.12
    HMD_TABLE_DISP_M: float = 0.025
    HMD_TABLE_ANG_DEG: float = 2.0
    HMD_TABLE_MIN_STILL_S: float = 0.40
    BODY_ROT_WHILE_HMD_FROZEN_DEG: float = 10.0
    BODY_TURN_DECAY_DEG_S: float = 3.0
    BODY_TURN_CAP_DEG: float = 24.0
    BODY_STEP_SLEW_CAP_DEG_S: float = 360.0
    RAD_TO_DEG: float = 180.0 / math.pi

    __slots__ = (
        "_skeleton",
        "floorLevel",
        "_hipToFloorDist",
        "_currentDisengagementOffset",
        "_footLength",
        "_currentCorrectionStrength",
        "_skatingVelocityThreshold",
        "_skatingAccelerationThreshold",
        "_initialized",
        "enabled",
        "alwaysUseFloorclip",
        "floorClipEnabled",
        "skatingCorrectionEnabled",
        "toeSnapEnabled",
        "footPlantEnabled",
        "_active",
        "_standingBlend",
        "_prevStandingBlend",
        "_lastPostureTickNs",
        "_stepDtOverrideS",
        "_leftFramesLocked",
        "_rightFramesLocked",
        "_leftFramesUnlocked",
        "_rightFramesUnlocked",
        "_leftToeAngle",
        "_leftToeTouched",
        "_rightToeAngle",
        "_rightToeTouched",
        "_localizerMode",
        "_lastFloorMonTickNs",
        "_hasMotionAnchor",
        "_refHmdX",
        "_refHmdY",
        "_refHmdZ",
        "_refHmdQx",
        "_refHmdQy",
        "_refHmdQz",
        "_refHmdQw",
        "_prevTorsoChestQx",
        "_prevTorsoChestQy",
        "_prevTorsoChestQz",
        "_prevTorsoChestQw",
        "_prevTorsoHipQx",
        "_prevTorsoHipQy",
        "_prevTorsoHipQz",
        "_prevTorsoHipQw",
        "_hmdTableStillS",
        "_bodyTurnWhileHmdFrozenDeg",
        "_hasUprightFootBaseline",
        "_prevUprightFootY",
        "_uprightBaselineWarmupS",
        "_downBaselineHoldS",
        "_floorLevelAutoRecovered",
        "_floorStepDwellS",
        "_floorStepNonVeryS",
        "_floorStepSumY",
        "_floorStepCount",
        "_config",
        "_leftFootPosition",
        "_rightFootPosition",
        "_leftKneePosition",
        "_rightKneePosition",
        "_hipPosition",
        "_leftFootRotation",
        "_rightFootRotation",
        "_leftFootAcceleration",
        "_rightFootAcceleration",
        "_leftLowerLegAcceleration",
        "_rightLowerLegAcceleration",
        "bufferHead",
        "_bufferInvalid",
    )

    def __init__(
        self,
        skeleton: Any,
        config: Optional[LegTweaksConfig] = None,
    ) -> None:
        self._skeleton: Any = skeleton

        # State variables (LegTweaks.kt L112-142)
        self.floorLevel: float = 0.0
        self._hipToFloorDist: float = 0.0
        self._currentDisengagementOffset: float = 0.0
        self._footLength: float = 0.0
        self._currentCorrectionStrength: float = 0.3

        # Per-instance skating thresholds (replaces mutable Kotlin companion vars)
        self._skatingVelocityThreshold: float = LegTweaksBuffer.SKATING_VELOCITY_THRESHOLD
        self._skatingAccelerationThreshold: float = (
            LegTweaksBuffer.SKATING_ACCELERATION_THRESHOLD
        )

        self._initialized: bool = True
        self.enabled: bool = True

        self.alwaysUseFloorclip: bool = False
        self.floorClipEnabled: bool = False
        self.skatingCorrectionEnabled: bool = False
        self.toeSnapEnabled: bool = False
        self.footPlantEnabled: bool = False
        self._active: bool = False
        self._standingBlend: float = 1.0
        self._prevStandingBlend: float = 1.0
        self._lastPostureTickNs: int = 0
        self._stepDtOverrideS: float = -1.0
        self._leftFramesLocked: int = 0
        self._rightFramesLocked: int = 0
        self._leftFramesUnlocked: int = 0
        self._rightFramesUnlocked: int = 0
        self._leftToeAngle: float = 0.0
        self._leftToeTouched: bool = False
        self._rightToeAngle: float = 0.0
        self._rightToeTouched: bool = False
        self._localizerMode: bool = False

        # Mid-session floor-jump monitor & HMD-vs-body table anchor (LegTweaks.kt L145-172)
        self._lastFloorMonTickNs: int = 0
        self._hasMotionAnchor: bool = False
        self._refHmdX: float = 0.0
        self._refHmdY: float = 0.0
        self._refHmdZ: float = 0.0
        self._refHmdQx: float = 0.0
        self._refHmdQy: float = 0.0
        self._refHmdQz: float = 0.0
        self._refHmdQw: float = 1.0
        self._prevTorsoChestQx: float = 0.0
        self._prevTorsoChestQy: float = 0.0
        self._prevTorsoChestQz: float = 0.0
        self._prevTorsoChestQw: float = 1.0
        self._prevTorsoHipQx: float = 0.0
        self._prevTorsoHipQy: float = 0.0
        self._prevTorsoHipQz: float = 0.0
        self._prevTorsoHipQw: float = 1.0
        self._hmdTableStillS: float = 0.0
        self._bodyTurnWhileHmdFrozenDeg: float = 0.0
        self._hasUprightFootBaseline: bool = False
        self._prevUprightFootY: float = 0.0
        self._uprightBaselineWarmupS: float = 0.0
        self._downBaselineHoldS: float = 0.0
        self._floorLevelAutoRecovered: bool = False
        self._floorStepDwellS: float = 0.0
        self._floorStepNonVeryS: float = 0.0
        self._floorStepSumY: float = 0.0
        self._floorStepCount: int = 0

        # Config (LegTweaks.kt L175)
        self._config: Optional[LegTweaksConfig] = None

        # Leg data (LegTweaks.kt L178-189)
        self._leftFootPosition: Vector3 = Vector3.NULL
        self._rightFootPosition: Vector3 = Vector3.NULL
        self._leftKneePosition: Vector3 = Vector3.NULL
        self._rightKneePosition: Vector3 = Vector3.NULL
        self._hipPosition: Vector3 = Vector3.NULL
        self._leftFootRotation: Quaternion = Quaternion.IDENTITY
        self._rightFootRotation: Quaternion = Quaternion.IDENTITY

        self._leftFootAcceleration: Vector3 = Vector3.NULL
        self._rightFootAcceleration: Vector3 = Vector3.NULL
        self._leftLowerLegAcceleration: Vector3 = Vector3.NULL
        self._rightLowerLegAcceleration: Vector3 = Vector3.NULL

        # Buffer for holding previous frames of data (LegTweaks.kt L192-194)
        self.bufferHead: LegTweaksBuffer = LegTweaksBuffer(
            skatingVelocityThreshold=self._skatingVelocityThreshold,
            skatingAccelerationThreshold=self._skatingAccelerationThreshold,
        )
        self._bufferInvalid: bool = True

        # Secondary constructor (LegTweaks.kt L196-199)
        if config is not None:
            self._config = config
            self.updateConfig()

    # ------------------------------------------------------------------
    # State properties & SLIMELV2 / EtalonReplayRunner helpers
    # ------------------------------------------------------------------

    @property
    def standingBlend(self) -> float:
        return self._standingBlend

    @property
    def isStandingActive(self) -> bool:
        return self._active

    @property
    def leftFootLocked(self) -> bool:
        return self.bufferHead.leftLegState == LegTweaksBuffer.LOCKED

    @property
    def rightFootLocked(self) -> bool:
        return self.bufferHead.rightLegState == LegTweaksBuffer.LOCKED

    @property
    def correctionStrength(self) -> float:
        return self._currentCorrectionStrength

    @correctionStrength.setter
    def correctionStrength(self, value: float) -> None:
        self._updateHyperParameters(float(value))

    def getFloorLevel(self) -> float:
        return self.floorLevel

    def setEnabled(self, value: bool) -> None:
        self.enabled = bool(value)

    def liveFlagsStandingBit(self) -> int:
        """Return ``(1 << 23)`` iff standing is active (EtalonReplayRunner.java:4303)."""
        return (1 << self.LIVE_FLAGS_BIT_STANDING_ACTIVE) if self._active else 0

    def getComputedLegPositions(self) -> np.ndarray:
        """Return ``(5, 3)`` float32 array for SLIMELV2 ``computed_leg_pos``.

        Order: ``[HIP, L_KNEE, R_KNEE, L_FOOT, R_FOOT]``
        matching ``EtalonReplayRunner.java:4359-4362``.
        """
        skel = self._skeleton
        trackers = (
            skel.computedHipTracker,
            skel.computedLeftKneeTracker,
            skel.computedRightKneeTracker,
            skel.computedLeftFootTracker,
            skel.computedRightFootTracker,
        )
        bones = (
            skel.hipTrackerBone,
            skel.leftKneeTrackerBone,
            skel.rightKneeTrackerBone,
            skel.leftFootTrackerBone,
            skel.rightFootTrackerBone,
        )
        out = np.empty((5, 3), dtype=np.float32)
        for i in range(5):
            t = trackers[i]
            p = t.position if t is not None else bones[i].getPosition()
            out[i, 0] = p.x
            out[i, 1] = p.y
            out[i, 2] = p.z
        return out

    # ------------------------------------------------------------------
    # Reset / lifecycle / config methods (LegTweaks.kt L201-305)
    # ------------------------------------------------------------------

    def _resetFloorStepDwell(self) -> None:
        # LegTweaks.kt L201-206
        self._floorStepDwellS = 0.0
        self._floorStepNonVeryS = 0.0
        self._floorStepSumY = 0.0
        self._floorStepCount = 0

    def _resetFloorRecoveryTracking(self) -> None:
        # LegTweaks.kt L208-215
        self._hasMotionAnchor = False
        self._hmdTableStillS = 0.0
        self._bodyTurnWhileHmdFrozenDeg = 0.0
        self._uprightBaselineWarmupS = 0.0
        self._downBaselineHoldS = 0.0
        self._resetFloorStepDwell()

    def _resetFloorMonitorState(self) -> None:
        # LegTweaks.kt L217-235
        self._lastFloorMonTickNs = 0
        self._refHmdX = 0.0
        self._refHmdY = 0.0
        self._refHmdZ = 0.0
        self._refHmdQx = 0.0
        self._refHmdQy = 0.0
        self._refHmdQz = 0.0
        self._refHmdQw = 1.0
        self._prevTorsoChestQx = 0.0
        self._prevTorsoChestQy = 0.0
        self._prevTorsoChestQz = 0.0
        self._prevTorsoChestQw = 1.0
        self._prevTorsoHipQx = 0.0
        self._prevTorsoHipQy = 0.0
        self._prevTorsoHipQz = 0.0
        self._prevTorsoHipQw = 1.0
        self._resetFloorRecoveryTracking()

    def resetFloorLevel(self) -> None:
        # LegTweaks.kt L237-244
        self._initialized = False
        self._lastPostureTickNs = 0
        self._hasUprightFootBaseline = False
        self._prevUprightFootY = 0.0
        self._floorLevelAutoRecovered = False
        self._resetFloorMonitorState()

    def setFloorClipEnabled(self, floorClipEnabled: bool) -> None:
        # LegTweaks.kt L246-252
        self.floorClipEnabled = bool(floorClipEnabled)
        self.bufferHead = LegTweaksBuffer(
            skatingVelocityThreshold=self._skatingVelocityThreshold,
            skatingAccelerationThreshold=self._skatingAccelerationThreshold,
        )
        self._bufferInvalid = True

    def setSkatingCorrectionEnabled(self, skatingCorrectionEnabled: bool) -> None:
        # LegTweaks.kt L254-260
        self.skatingCorrectionEnabled = bool(skatingCorrectionEnabled)
        self.bufferHead = LegTweaksBuffer(
            skatingVelocityThreshold=self._skatingVelocityThreshold,
            skatingAccelerationThreshold=self._skatingAccelerationThreshold,
        )
        self._bufferInvalid = True

    def setLocalizerMode(self, value: bool) -> None:
        # LegTweaks.kt L262-271
        self._localizerMode = bool(value)
        if self._localizerMode:
            self._setFloorLevel(0.0)
            self._hasUprightFootBaseline = False
            self._prevUprightFootY = 0.0
            self._floorLevelAutoRecovered = False
            self._resetFloorMonitorState()

    def resetBuffer(self) -> None:
        # LegTweaks.kt L273-277
        self._bufferInvalid = True
        self._lastPostureTickNs = 0
        self._resetFloorMonitorState()

    def setStepDtOverrideForTest(self, dtS: float) -> None:
        # LegTweaks.kt L279-281
        self._stepDtOverrideS = float(dtS)

    def isStandingActiveForTest(self) -> bool:
        # LegTweaks.kt L283
        return self._active

    def getStandingBlendForTest(self) -> float:
        # LegTweaks.kt L285
        return self._standingBlend

    def setConfig(self, config: LegTweaksConfig) -> None:
        # LegTweaks.kt L287-290
        self._config = config
        self.updateConfig()

    def updateConfig(self) -> None:
        # LegTweaks.kt L292-305
        if self._config is None:
            return

        self._updateHyperParameters(self._config.correctionStrength)
        hpm = getattr(self._skeleton, "humanPoseManager", None)
        self.floorClipEnabled = _get_skeleton_toggle(hpm, "FLOOR_CLIP", True)
        self.alwaysUseFloorclip = bool(self._config.alwaysUseFloorclip)
        self.skatingCorrectionEnabled = _get_skeleton_toggle(
            hpm, "SKATING_CORRECTION", True
        )
        self.toeSnapEnabled = _get_skeleton_toggle(hpm, "TOE_SNAP", False)
        self.footPlantEnabled = _get_skeleton_toggle(hpm, "FOOT_PLANT", True)

    # ------------------------------------------------------------------
    # Main entry point (LegTweaks.kt L308-346)
    # ------------------------------------------------------------------

    def tweakLegs(self) -> None:
        """Apply leg tweaks to computed lower-body trackers ONLY (LegTweaks.kt L308-346).

        Never mutates any ``Bone``.
        """
        skel = self._skeleton
        if ((not skel.hasKneeTrackers) and (not self.alwaysUseFloorclip)) or (
            not self.enabled
        ):
            return

        self.preUpdate()

        if self.footPlantEnabled or self.toeSnapEnabled:
            self.correctFootRotations()

        if self.floorClipEnabled and (not self._localizerMode):
            self.correctClipping()

        if self.skatingCorrectionEnabled:
            self.correctSkating()

        if self._initialized:
            self.solveLowerBody()

        self.bufferHead.setCorrectedPositions(
            self._leftFootPosition,
            self._rightFootPosition,
            self._leftKneePosition,
            self._rightKneePosition,
            self._hipPosition,
        )

        # Mutate ONLY the 5 computed lower-body trackers (LegTweaks.kt L341-345)
        if skel.computedHipTracker is not None:
            skel.computedHipTracker.position = self._hipPosition
        if skel.computedLeftKneeTracker is not None:
            skel.computedLeftKneeTracker.position = self._leftKneePosition
        if skel.computedRightKneeTracker is not None:
            skel.computedRightKneeTracker.position = self._rightKneePosition
        if skel.computedLeftFootTracker is not None:
            skel.computedLeftFootTracker.position = self._leftFootPosition
        if skel.computedRightFootTracker is not None:
            skel.computedRightFootTracker.position = self._rightFootPosition

    # ------------------------------------------------------------------
    # Hyperparameters & vector ingestion (LegTweaks.kt L349-456)
    # ------------------------------------------------------------------

    def _updateHyperParameters(self, newStrength: float) -> None:
        # LegTweaks.kt L349-363 (per-instance thresholds; zero global mutation)
        ns = float(newStrength)
        new_vel = self._getScaledHyperParameter(ns, self._skatingVelocityThreshold)
        new_acc = self._getScaledHyperParameter(ns, self._skatingAccelerationThreshold)
        self._skatingVelocityThreshold = new_vel
        self._skatingAccelerationThreshold = new_acc
        self.bufferHead.setSkatingVelocityThreshold(new_vel)
        self.bufferHead.setSkatingAccelerationThreshold(new_acc)
        self._currentCorrectionStrength = ns

    def _getScaledHyperParameter(self, newStrength: float, currentValue: float) -> float:
        # LegTweaks.kt L365
        return (
            currentValue
            - self._currentCorrectionStrength * self.MAX_CORRECTION_STRENGTH_DELTA
            + newStrength * self.MAX_CORRECTION_STRENGTH_DELTA
        )

    def _setFloorLevel(self, floorLevel: float) -> None:
        # LegTweaks.kt L367-370
        self.floorLevel = float(floorLevel)
        self._hipToFloorDist = self._hipPosition.y - self.floorLevel

    def _setVectors(self) -> None:
        # LegTweaks.kt L373-393
        skel = self._skeleton
        self._hipPosition = (
            skel.computedHipTracker.position
            if skel.computedHipTracker is not None
            else Vector3.NULL
        )
        self._leftKneePosition = (
            skel.computedLeftKneeTracker.position
            if skel.computedLeftKneeTracker is not None
            else Vector3.NULL
        )
        self._rightKneePosition = (
            skel.computedRightKneeTracker.position
            if skel.computedRightKneeTracker is not None
            else Vector3.NULL
        )
        self._leftFootPosition = (
            skel.computedLeftFootTracker.position
            if skel.computedLeftFootTracker is not None
            else Vector3.NULL
        )
        self._rightFootPosition = (
            skel.computedRightFootTracker.position
            if skel.computedRightFootTracker is not None
            else Vector3.NULL
        )
        self._leftFootRotation = (
            skel.computedLeftFootTracker.getRotation()
            if skel.computedLeftFootTracker is not None
            else Quaternion.NULL
        )
        self._rightFootRotation = (
            skel.computedRightFootTracker.getRotation()
            if skel.computedRightFootTracker is not None
            else Quaternion.NULL
        )

        self._leftFootAcceleration = (
            skel.leftFootTracker.getAcceleration()
            if skel.leftFootTracker is not None
            else Vector3.NULL
        )
        self._rightFootAcceleration = (
            skel.rightFootTracker.getAcceleration()
            if skel.rightFootTracker is not None
            else Vector3.NULL
        )
        self._leftLowerLegAcceleration = (
            skel.leftLowerLegTracker.getAcceleration()
            if skel.leftLowerLegTracker is not None
            else Vector3.NULL
        )
        self._rightLowerLegAcceleration = (
            skel.rightLowerLegTracker.getAcceleration()
            if skel.rightLowerLegTracker is not None
            else Vector3.NULL
        )

    @staticmethod
    def _isFiniteQuat(q: Quaternion) -> bool:
        # LegTweaks.kt L395-402
        qx = q.x
        qy = q.y
        qz = q.z
        qw = q.w
        n_sq = qx * qx + qy * qy + qz * qz + qw * qw
        return (
            math.isfinite(qx)
            and math.isfinite(qy)
            and math.isfinite(qz)
            and math.isfinite(qw)
            and n_sq > 1e-12
        )

    @classmethod
    def quatAngDeg(
        cls,
        q: Quaternion,
        bx: float,
        by: float,
        bz: float,
        bw: float,
    ) -> float:
        """Zero-alloc Float64 ``2*atan2`` geodesic angle in degrees (LegTweaks.kt L404-430)."""
        qx = q.x
        qy = q.y
        qz = q.z
        qw = q.w
        dx = bx
        dy = by
        dz = bz
        dw = bw
        n0_sq = qx * qx + qy * qy + qz * qz + qw * qw
        n1_sq = dx * dx + dy * dy + dz * dz + dw * dw
        if (
            (not math.isfinite(n0_sq))
            or (not math.isfinite(n1_sq))
            or n0_sq <= 1e-12
            or n1_sq <= 1e-12
        ):
            return 0.0
        cos_half = abs(qx * dx + qy * dy + qz * dz + qw * dw)
        vx = -qw * dx + qx * dw - qy * dz + qz * dy
        vy = -qw * dy + qx * dz + qy * dw - qz * dx
        vz = -qw * dz - qx * dy + qy * dx + qz * dw
        sin_half = math.sqrt(vx * vx + vy * vy + vz * vz)
        if (not math.isfinite(sin_half)) or (not math.isfinite(cos_half)):
            return 0.0
        ang = 2.0 * math.atan2(sin_half, cos_half) * cls.RAD_TO_DEG
        return ang if math.isfinite(ang) else 0.0

    def _setMotionAnchor(
        self,
        hPos: Vector3,
        hRot: Quaternion,
        qChest: Quaternion,
        qHip: Quaternion,
    ) -> None:
        # LegTweaks.kt L432-456
        self._refHmdX = hPos.x
        self._refHmdY = hPos.y
        self._refHmdZ = hPos.z
        self._refHmdQx = hRot.x
        self._refHmdQy = hRot.y
        self._refHmdQz = hRot.z
        self._refHmdQw = hRot.w
        self._prevTorsoChestQx = qChest.x
        self._prevTorsoChestQy = qChest.y
        self._prevTorsoChestQz = qChest.z
        self._prevTorsoChestQw = qChest.w
        self._prevTorsoHipQx = qHip.x
        self._prevTorsoHipQy = qHip.y
        self._prevTorsoHipQz = qHip.z
        self._prevTorsoHipQw = qHip.w
        self._hmdTableStillS = 0.0
        self._bodyTurnWhileHmdFrozenDeg = 0.0
        self._hasMotionAnchor = True

    # ------------------------------------------------------------------
    # Mid-session floor-jump recovery (LegTweaks.kt L468-668)
    # ------------------------------------------------------------------

    def updateFloorJumpRecovery(self) -> None:
        """Lowest-foot ``min(L, R)`` Cases A/B/C floor-jump recovery (LegTweaks.kt L468-668)."""
        if self._stepDtOverrideS > 0.0:
            dt_step_s = self._stepDtOverrideS
        else:
            now_ns = time.perf_counter_ns()
            if self._lastFloorMonTickNs == 0:
                dt_step_s = 0.0
            else:
                dt_step_s = clamp(
                    (now_ns - self._lastFloorMonTickNs) * 1e-9, 0.001, 0.05
                )
            self._lastFloorMonTickNs = now_ns

        skel = self._skeleton
        raw_hip = skel.hipTracker
        raw_waist = skel.waistTracker
        if raw_hip is not None and raw_hip.status.sendData:
            torso_hip = raw_hip
        elif raw_waist is not None and raw_waist.status.sendData:
            torso_hip = raw_waist
        else:
            torso_hip = None

        raw_chest = skel.chestTracker
        raw_upper_chest = skel.upperChestTracker
        if raw_chest is not None and raw_chest.status.sendData:
            torso_chest = raw_chest
        elif raw_upper_chest is not None and raw_upper_chest.status.sendData:
            torso_chest = raw_upper_chest
        else:
            torso_chest = None

        has_leg_trackers = (
            bool(skel.hasKneeTrackers)
            and skel.leftUpperLegTracker is not None
            and skel.leftUpperLegTracker.status.sendData
            and skel.rightUpperLegTracker is not None
            and skel.rightUpperLegTracker.status.sendData
            and skel.leftLowerLegTracker is not None
            and skel.leftLowerLegTracker.status.sendData
            and skel.rightLowerLegTracker is not None
            and skel.rightLowerLegTracker.status.sendData
        )
        if (not has_leg_trackers) or torso_hip is None or torso_chest is None:
            self._resetFloorRecoveryTracking()
            return

        head = skel.headTracker
        if (
            head is None
            or (not head.status.sendData)
            or (not head.hasPosition)
            or (not head.hasRotation)
        ):
            self._resetFloorRecoveryTracking()
            return

        h_pos = head.position
        h_rot = head.getRotation()
        has_live_hmd = (
            math.isfinite(h_pos.x)
            and math.isfinite(h_pos.y)
            and math.isfinite(h_pos.z)
            and (h_pos.x != 0.0 or h_pos.y != 0.0 or h_pos.z != 0.0)
            and self._isFiniteQuat(h_rot)
        )
        if not has_live_hmd:
            self._resetFloorRecoveryTracking()
            return

        q_chest_track = torso_chest.getRotation()
        q_hip_track = torso_hip.getRotation()
        q_chest_bone = skel.chestBone.getGlobalRotation()
        q_hip_bone = skel.hipBone.getGlobalRotation()
        if (
            (not self._isFiniteQuat(q_chest_track))
            or (not self._isFiniteQuat(q_hip_track))
            or (not self._isFiniteQuat(q_chest_bone))
            or (not self._isFiniteQuat(q_hip_bone))
        ):
            self._resetFloorRecoveryTracking()
            return

        if not self._hasMotionAnchor:
            self._setMotionAnchor(h_pos, h_rot, q_chest_track, q_hip_track)
        else:
            dx = h_pos.x - self._refHmdX
            dy = h_pos.y - self._refHmdY
            dz = h_pos.z - self._refHmdZ
            hmd_disp = math.sqrt(dx * dx + dy * dy + dz * dz)
            hmd_ang_deg = self.quatAngDeg(
                h_rot,
                self._refHmdQx,
                self._refHmdQy,
                self._refHmdQz,
                self._refHmdQw,
            )
            if hmd_disp > self.HMD_TABLE_DISP_M or hmd_ang_deg > self.HMD_TABLE_ANG_DEG:
                self._setMotionAnchor(h_pos, h_rot, q_chest_track, q_hip_track)
            elif dt_step_s > 0.0:
                self._hmdTableStillS += dt_step_s
                chest_step = self.quatAngDeg(
                    q_chest_track,
                    self._prevTorsoChestQx,
                    self._prevTorsoChestQy,
                    self._prevTorsoChestQz,
                    self._prevTorsoChestQw,
                )
                hip_step = self.quatAngDeg(
                    q_hip_track,
                    self._prevTorsoHipQx,
                    self._prevTorsoHipQy,
                    self._prevTorsoHipQz,
                    self._prevTorsoHipQw,
                )
                self._prevTorsoChestQx = q_chest_track.x
                self._prevTorsoChestQy = q_chest_track.y
                self._prevTorsoChestQz = q_chest_track.z
                self._prevTorsoChestQw = q_chest_track.w
                self._prevTorsoHipQx = q_hip_track.x
                self._prevTorsoHipQy = q_hip_track.y
                self._prevTorsoHipQz = q_hip_track.z
                self._prevTorsoHipQw = q_hip_track.w
                step_ang = min(
                    max(chest_step, hip_step),
                    self.BODY_STEP_SLEW_CAP_DEG_S * dt_step_s,
                )
                self._bodyTurnWhileHmdFrozenDeg = clamp(
                    self._bodyTurnWhileHmdFrozenDeg
                    - self.BODY_TURN_DECAY_DEG_S * dt_step_s
                    + step_ang,
                    0.0,
                    self.BODY_TURN_CAP_DEG,
                )

        hmd_frozen_while_body_moves = (
            self._hmdTableStillS >= self.HMD_TABLE_MIN_STILL_S
        ) and (self._bodyTurnWhileHmdFrozenDeg > self.BODY_ROT_WHILE_HMD_FROZEN_DEG)

        # Check ONLY isHmdOffHeadLatest(), safely guarded when ikHeadingManager absent
        ik_mgr = getattr(skel, "ikHeadingManager", None)
        ah = getattr(ik_mgr, "autoHeading", None) if ik_mgr is not None else None
        ah_off_head = (
            bool(ah.enabled and ah.isHmdOffHeadLatest()) if ah is not None else False
        )
        hmd_valid_for_recovery = (not ah_off_head) and (not hmd_frozen_while_body_moves)

        min_foot_y = min(self._leftFootPosition.y, self._rightFootPosition.y)
        foot_spread_y = abs(self._leftFootPosition.y - self._rightFootPosition.y)
        leg_len = skel.leftUpperLegBone.length + skel.leftLowerLegBone.length
        hip_to_foot = self._hipPosition.y - min_foot_y
        if (
            (not math.isfinite(min_foot_y))
            or (not math.isfinite(foot_spread_y))
            or (not math.isfinite(hip_to_foot))
        ):
            self._uprightBaselineWarmupS = 0.0
            self._downBaselineHoldS = 0.0
            self._resetFloorStepDwell()
            return

        l_th_up_y = self.quatUpY(skel.leftUpperLegBone.getGlobalRotation())
        r_th_up_y = self.quatUpY(skel.rightUpperLegBone.getGlobalRotation())
        l_sh_up_y = self.quatUpY(skel.leftLowerLegBone.getGlobalRotation())
        r_sh_up_y = self.quatUpY(skel.rightLowerLegBone.getGlobalRotation())
        hp_up_y = self.quatUpY(q_hip_bone)
        ch_up_y = self.quatUpY(q_chest_bone)

        very_upright = (
            l_th_up_y > 0.96
            and r_th_up_y > 0.96
            and l_sh_up_y > 0.94
            and r_sh_up_y > 0.94
            and hp_up_y > 0.93
            and ch_up_y > 0.93
            and foot_spread_y < self.FLOOR_FOOT_SPREAD_MAX_M
            and (leg_len <= 0.10 or hip_to_foot >= 0.94 * leg_len)
        )
        strict_upright = (
            l_th_up_y > 0.90
            and r_th_up_y > 0.90
            and l_sh_up_y > 0.85
            and r_sh_up_y > 0.85
            and hp_up_y > 0.90
            and ch_up_y > 0.90
            and foot_spread_y < self.FLOOR_STRICT_SPREAD_MAX_M
            and (leg_len <= 0.10 or hip_to_foot >= 0.88 * leg_len)
        )

        # Case A: downward drop; Case C: upward jump above established baseline; auto-refine
        case_a_drop = min_foot_y <= self.floorLevel - self.FLOOR_JUMP_MIN_DIFF_M
        case_c_upward_jump = (
            self._hasUprightFootBaseline
            and (min_foot_y >= self.floorLevel + self.FLOOR_JUMP_MIN_DIFF_M)
            and (min_foot_y >= self._prevUprightFootY + self.FLOOR_JUMP_MIN_DIFF_M)
        )
        auto_refine_down = self._floorLevelAutoRecovered and (
            min_foot_y <= self.floorLevel - self.FLOOR_AUTO_REFINE_DIFF_M
        )
        shift_triggered = case_a_drop or case_c_upward_jump or auto_refine_down

        if (not hmd_valid_for_recovery) or (not strict_upright):
            self._resetFloorStepDwell()
            self._uprightBaselineWarmupS = 0.0
            self._downBaselineHoldS = 0.0
            return

        if shift_triggered:
            self._uprightBaselineWarmupS = 0.0
            self._downBaselineHoldS = 0.0
            if very_upright:
                self._floorStepNonVeryS = 0.0
                if dt_step_s > 0.0:
                    if (
                        self._floorStepCount > 0
                        and abs(
                            min_foot_y - self._floorStepSumY / self._floorStepCount
                        )
                        > self.FLOOR_JUMP_TARGET_TOL_M
                    ):
                        self._floorStepDwellS = dt_step_s
                        self._floorStepSumY = min_foot_y
                        self._floorStepCount = 1
                    else:
                        self._floorStepDwellS += dt_step_s
                        self._floorStepSumY += min_foot_y
                        self._floorStepCount += 1

                    if (
                        self._floorStepDwellS >= self.FLOOR_JUMP_DWELL_S
                        and self._floorStepCount > 0
                    ):
                        new_floor = self._floorStepSumY / self._floorStepCount
                        self._setFloorLevel(new_floor)
                        self._floorLevelAutoRecovered = True
                        self._hasUprightFootBaseline = True
                        self._prevUprightFootY = new_floor
                        self._bufferInvalid = True
                        self._resetFloorStepDwell()
            elif dt_step_s > 0.0:
                self._floorStepNonVeryS += dt_step_s
                if self._floorStepNonVeryS > self.FLOOR_JUMP_BRIEF_SWAY_S:
                    self._resetFloorStepDwell()
        else:
            self._resetFloorStepDwell()
            if very_upright and dt_step_s > 0.0:
                if not self._hasUprightFootBaseline:
                    self._uprightBaselineWarmupS += dt_step_s
                    if self._uprightBaselineWarmupS >= self.FLOOR_BASELINE_WARMUP_S:
                        self._hasUprightFootBaseline = True
                        self._prevUprightFootY = min_foot_y
                elif abs(min_foot_y - self._prevUprightFootY) < self.FLOOR_JUMP_MIN_DIFF_M:
                    self._downBaselineHoldS = 0.0
                    alpha = clamp(dt_step_s / self.FLOOR_BASELINE_EMA_TAU_S, 0.0, 0.25)
                    self._prevUprightFootY += alpha * (min_foot_y - self._prevUprightFootY)
                elif min_foot_y <= self._prevUprightFootY - self.FLOOR_JUMP_MIN_DIFF_M:
                    self._downBaselineHoldS += dt_step_s
                    if self._downBaselineHoldS >= self.FLOOR_JUMP_DWELL_S:
                        self._prevUprightFootY = min_foot_y
                        self._downBaselineHoldS = 0.0
            elif not very_upright:
                self._uprightBaselineWarmupS = 0.0
                self._downBaselineHoldS = 0.0

    # ------------------------------------------------------------------
    # Pre-update & buffer push (LegTweaks.kt L671-778)
    # ------------------------------------------------------------------

    def preUpdate(self) -> None:
        """Ingest latest skeleton data and push new LegTweaksBuffer frame (LegTweaks.kt L671-778)."""
        self._setVectors()

        if not self._initialized:
            self._setFloorLevel(
                (self._leftFootPosition.y + self._rightFootPosition.y) / 2.0
                + self.FLOOR_CALIBRATION_OFFSET
            )
            self._bufferInvalid = True
            self._initialized = True

        if self._initialized and (not self._localizerMode):
            self.updateFloorJumpRecovery()

        skel = self._skeleton
        self._footLength = skel.leftFootBone.length

        if self._bufferInvalid and (not self._localizerMode):
            self.bufferHead.setPositions(
                self._leftFootPosition,
                self._rightFootPosition,
                self._leftKneePosition,
                self._rightKneePosition,
                self._hipPosition,
            )

            self._standingBlend = 0.0 if self.isNonStandingPosture() else 1.0
            self._prevStandingBlend = self._standingBlend
            self.updateStandingState(0.0)

            if self._active:
                self.correctClipping()

            self.bufferHead.setCorrectedPositions(
                self._leftFootPosition,
                self._rightFootPosition,
                self._leftKneePosition,
                self._rightKneePosition,
                self._hipPosition,
            )
            self.bufferHead.leftLegState = LegTweaksBuffer.UNLOCKED
            self.bufferHead.rightLegState = LegTweaksBuffer.UNLOCKED
            self._bufferInvalid = False
        else:
            self._active = self.isStanding()

        left_floor_level = (
            self.floorLevel
            + self._footLength * self._getFootOffset(self._leftFootRotation)
            - self._currentDisengagementOffset
        )
        right_floor_level = (
            self.floorLevel
            + self._footLength * self._getFootOffset(self._rightFootRotation)
            - self._currentDisengagementOffset
        )
        left_foot_accel = (
            self._leftFootAcceleration
            if skel.leftFootTracker is not None
            else self._leftLowerLegAcceleration
        )
        right_foot_accel = (
            self._rightFootAcceleration
            if skel.rightFootTracker is not None
            else self._rightLowerLegAcceleration
        )
        detection_mode = (
            LegTweaksBuffer.FOOT_ACCEL
            if (skel.leftFootTracker is not None and skel.rightFootTracker is not None)
            else LegTweaksBuffer.ANKLE_ACCEL
        )
        center_of_mass = self._computeCenterOfMass()

        if self._stepDtOverrideS > 0.0:
            dt_ns = int(self._stepDtOverrideS * 1_000_000_000.0)
            if dt_ns < 1:
                dt_ns = 1
            frame_time_ns = self.bufferHead.timeOfFrame + dt_ns
        else:
            frame_time_ns = time.perf_counter_ns()

        self.bufferHead = LegTweaksBuffer(
            self._leftFootPosition,
            self._rightFootPosition,
            self._leftKneePosition,
            self._rightKneePosition,
            self._leftFootRotation,
            self._rightFootRotation,
            left_floor_level,
            right_floor_level,
            left_foot_accel,
            right_foot_accel,
            detection_mode,
            self._hipPosition,
            center_of_mass,
            self.bufferHead,
            self._active,
            frame_time_ns,
            skatingVelocityThreshold=self._skatingVelocityThreshold,
            skatingAccelerationThreshold=self._skatingAccelerationThreshold,
        )

        self._updateLockStateCounters()

    # ------------------------------------------------------------------
    # Floor clipping correction (LegTweaks.kt L781-864)
    # ------------------------------------------------------------------

    def _isClipped(self, leftOffset: float, rightOffset: float) -> bool:
        # LegTweaks.kt L781-784
        return (
            self._leftFootPosition.y
            < self.floorLevel
            + leftOffset * self._footLength
            - self._currentDisengagementOffset
        ) or (
            self._rightFootPosition.y
            < self.floorLevel
            + rightOffset * self._footLength
            - self._currentDisengagementOffset
        )

    def correctClipping(self) -> None:
        """Push feet/knees/hip up when penetrating floorLevel (LegTweaks.kt L788-864)."""
        if self._standingBlend <= 0.0:
            return

        left_offset = self._getFootOffset(self._leftFootRotation)
        right_offset = self._getFootOffset(self._rightFootRotation)
        avg_offset = 0.0

        if not self._isClipped(left_offset, right_offset):
            return

        left_floor = (
            self.floorLevel
            + self._footLength * left_offset
            - self._currentDisengagementOffset
        )
        if self._leftFootPosition.y < left_floor:
            displacement = abs(left_floor - self._leftFootPosition.y) * self._standingBlend
            self._leftFootPosition = Vector3(
                self._leftFootPosition.x,
                self._leftFootPosition.y + displacement,
                self._leftFootPosition.z,
            )
            self._leftKneePosition = Vector3(
                self._leftKneePosition.x,
                self._leftKneePosition.y + displacement,
                self._leftKneePosition.z,
            )
            avg_offset += displacement

        right_floor = (
            self.floorLevel
            + self._footLength * right_offset
            - self._currentDisengagementOffset
        )
        if self._rightFootPosition.y < right_floor:
            displacement = abs(right_floor - self._rightFootPosition.y) * self._standingBlend
            self._rightFootPosition = Vector3(
                self._rightFootPosition.x,
                self._rightFootPosition.y + displacement,
                self._rightFootPosition.z,
            )
            self._rightKneePosition = Vector3(
                self._rightKneePosition.x,
                self._rightKneePosition.y + displacement,
                self._rightKneePosition.z,
            )
            avg_offset += displacement

        self._hipPosition = Vector3(
            self._hipPosition.x,
            self._hipPosition.y + (avg_offset / 2.0) * self.WAIST_PUSH_WEIGHT,
            self._hipPosition.z,
        )

    # ------------------------------------------------------------------
    # Skating correction (LegTweaks.kt L868-1035)
    # ------------------------------------------------------------------

    def correctSkating(self) -> None:
        """Reduce horizontal foot skating with smooth linear release (LegTweaks.kt L868-927)."""
        buf_prev = self.bufferHead.parent
        if buf_prev is None:
            return
        if self._standingBlend <= 0.0:
            return

        raw_left_x = self._leftFootPosition.x
        raw_left_z = self._leftFootPosition.z
        raw_right_x = self._rightFootPosition.x
        raw_right_z = self._rightFootPosition.z

        if self.bufferHead.leftLegState == LegTweaksBuffer.LOCKED:
            self._leftFootPosition = Vector3(
                buf_prev.leftFootPositionCorrected.x,
                self._leftFootPosition.y,
                buf_prev.leftFootPositionCorrected.z,
            )
        if self.bufferHead.rightLegState == LegTweaksBuffer.LOCKED:
            self._rightFootPosition = Vector3(
                buf_prev.rightFootPositionCorrected.x,
                self._rightFootPosition.y,
                buf_prev.rightFootPositionCorrected.z,
            )

        if self.bufferHead.leftLegState == LegTweaksBuffer.UNLOCKED:
            self._leftFootPosition = self._correctUnlockedFootTracker(
                self._leftFootPosition,
                buf_prev.leftFootPosition,
                buf_prev.leftFootPositionCorrected,
                self.bufferHead.leftFootVelocity,
                self._leftFramesUnlocked,
            )
        if self.bufferHead.rightLegState == LegTweaksBuffer.UNLOCKED:
            self._rightFootPosition = self._correctUnlockedFootTracker(
                self._rightFootPosition,
                buf_prev.rightFootPosition,
                buf_prev.rightFootPositionCorrected,
                self.bufferHead.rightFootVelocity,
                self._rightFramesUnlocked,
            )

        # Fade XZ correction strictly linearly relative to prior blended frame (LegTweaks.kt L914-926)
        if self._standingBlend < self._prevStandingBlend and self._prevStandingBlend > 1e-4:
            step_ratio = self._standingBlend / self._prevStandingBlend
            self._leftFootPosition = Vector3(
                raw_left_x + step_ratio * (self._leftFootPosition.x - raw_left_x),
                self._leftFootPosition.y,
                raw_left_z + step_ratio * (self._leftFootPosition.z - raw_left_z),
            )
            self._rightFootPosition = Vector3(
                raw_right_x + step_ratio * (self._rightFootPosition.x - raw_right_x),
                self._rightFootPosition.y,
                raw_right_z + step_ratio * (self._rightFootPosition.z - raw_right_z),
            )

    def _correctUnlockedFootTracker(
        self,
        footPosition: Vector3,
        previousFootPosition: Vector3,
        previousFootPositionCorrected: Vector3,
        footVelocity: Vector3,
        framesUnlocked: int,
    ) -> Vector3:
        # LegTweaks.kt L929-1025
        new_foot_pos = footPosition
        dif_x = footPosition.x - previousFootPositionCorrected.x
        dif_z = footPosition.z - previousFootPositionCorrected.z

        if math.hypot(dif_x, dif_z) > self.NEARLY_ZERO:
            left_y = footPosition.y
            temp_x = previousFootPositionCorrected.x - (
                previousFootPosition.x - footPosition.x
            )
            temp_z = previousFootPositionCorrected.z - (
                previousFootPosition.z - footPosition.z
            )
            new_foot_pos = Vector3(temp_x, left_y, temp_z)

            x = footVelocity.x
            z = footVelocity.z

            weight = self._calculateCorrectionWeight(
                new_foot_pos, previousFootPositionCorrected
            )
            const_corr = self._getConstantCorrectionQuantity(framesUnlocked)
            inv_dt = self.bufferHead.getTimeDelta()
            new_x = new_foot_pos.x
            new_z = new_foot_pos.z

            if x * dif_x > 0.0:
                new_x += x * weight + _ieee_div(
                    const_corr * (1.0 if x > 0.0 else -1.0), inv_dt
                )
            elif x * dif_x < 0.0:
                new_x -= x * weight + _ieee_div(
                    const_corr * (1.0 if x > 0.0 else -1.0), inv_dt
                )

            if z * dif_z > 0.0:
                new_z += z * weight + _ieee_div(
                    const_corr * (1.0 if z > 0.0 else -1.0), inv_dt
                )
            elif z * dif_z < 0.0:
                new_z -= z * weight + _ieee_div(
                    const_corr * (1.0 if z > 0.0 else -1.0), inv_dt
                )

            if self._checkOverShoot(
                footPosition.x, previousFootPositionCorrected.x, new_x
            ):
                new_x = footPosition.x
            if self._checkOverShoot(
                footPosition.z, previousFootPositionCorrected.z, new_z
            ):
                new_z = footPosition.z
            new_foot_pos = Vector3(new_x, new_foot_pos.y, new_z)

        return new_foot_pos

    def _getConstantCorrectionQuantity(self, framesUnlocked: int) -> float:
        # LegTweaks.kt L1028-1035 verbatim: else branch uses leftFramesUnlocked
        if framesUnlocked >= self.CONTINUOUS_CORRECTION_WARMUP:
            return self.CONTINUOUS_CORRECTION_DIST
        return self.CONTINUOUS_CORRECTION_DIST * (
            float(self._leftFramesUnlocked) / self.CONTINUOUS_CORRECTION_WARMUP
        )

    # ------------------------------------------------------------------
    # Foot rotation correction (Foot plant & Toe snap) (LegTweaks.kt L1040-1240)
    # ------------------------------------------------------------------

    def correctFootRotations(self) -> None:
        """Apply foot-plant and toe-snap rotation corrections (LegTweaks.kt L1040-1157)."""
        if self.bufferHead.parent is None:
            return

        skel = self._skeleton
        left_foot_tracker = skel.leftFootTracker is not None
        right_foot_tracker = skel.rightFootTracker is not None

        left_foot_rot = self.bufferHead.leftFootRotation
        right_foot_rot = self.bufferHead.rightFootRotation

        knee_angle_l = self._getXZAmount(self._leftFootPosition, self._leftKneePosition)
        knee_angle_r = self._getXZAmount(self._rightFootPosition, self._rightKneePosition)
        master_weight_l = self._getMasterWeight(knee_angle_l)
        master_weight_r = self._getMasterWeight(knee_angle_r)

        if self.footPlantEnabled:
            weight_l = self._getFootPlantWeight(self._leftFootPosition)
            weight_r = self._getFootPlantWeight(self._rightFootPosition)

            left_foot_yaw = self._isolateYaw(left_foot_rot)
            if left_foot_tracker:
                weight_l *= self._getRotationalDistanceToPlant(
                    left_foot_rot, left_foot_yaw
                )
            right_foot_yaw = self._isolateYaw(right_foot_rot)
            if right_foot_tracker:
                weight_r *= self._getRotationalDistanceToPlant(
                    right_foot_rot, right_foot_yaw
                )

            left_foot_rot = left_foot_rot.interpR(
                left_foot_yaw, weight_l * master_weight_l
            )
            right_foot_rot = right_foot_rot.interpR(
                right_foot_yaw, weight_r * master_weight_r
            )

        if self.toeSnapEnabled and (not (left_foot_tracker and right_foot_tracker)):
            angle_l = self._getToeSnapAngle(self._leftFootPosition)
            angle_r = self._getToeSnapAngle(self._rightFootPosition)

            weight_l = self._getToeSnapWeight(self._leftFootPosition)
            weight_r = self._getToeSnapWeight(self._rightFootPosition)

            if not self._leftToeTouched:
                weight_l = min(weight_l, self._leftToeAngle)
            if not self._rightToeTouched:
                weight_r = min(weight_r, self._rightToeAngle)

            if not left_foot_tracker:
                left_foot_rot = left_foot_rot.interpR(
                    self._replacePitch(left_foot_rot, -angle_l),
                    weight_l * master_weight_l,
                )
            if not right_foot_tracker:
                right_foot_rot = right_foot_rot.interpR(
                    self._replacePitch(right_foot_rot, -angle_r),
                    weight_r * master_weight_r,
                )

            if (
                self._leftFootPosition.y - self.floorLevel
                > self._footLength * self.MAXIMUM_TOE_DOWN_ANGLE
            ):
                self._leftToeTouched = False
                self._leftToeAngle = weight_l
            elif self._leftFootPosition.y - self.floorLevel <= 0.0:
                self._leftToeTouched = True
                self._leftToeAngle = 1.0

            if (
                self._rightFootPosition.y - self.floorLevel
                > self._footLength * self.MAXIMUM_TOE_DOWN_ANGLE
            ):
                self._rightToeTouched = False
                self._rightToeAngle = weight_r
            elif self._rightFootPosition.y - self.floorLevel <= 0.0:
                self._rightToeTouched = True
                self._rightToeAngle = 1.0

        self.bufferHead.setCorrectedRotations(left_foot_rot, right_foot_rot)

        if skel.computedLeftFootTracker is not None:
            skel.computedLeftFootTracker.setRotation(left_foot_rot)
        if skel.computedRightFootTracker is not None:
            skel.computedRightFootTracker.setRotation(right_foot_rot)

    @staticmethod
    def _getXZAmount(vec1: Vector3, vec2: Vector3) -> float:
        # LegTweaks.kt L1161-1164
        u = (vec1 - vec2).unit()
        return math.hypot(u.x, u.z)

    def _getMasterWeight(self, kneeAngle: float) -> float:
        # LegTweaks.kt L1168-1183
        if (
            kneeAngle > self.MAXIMUM_CORRECTION_ANGLE
            and kneeAngle < self.MAXIMUM_CORRECTION_ANGLE_DELTA
        ):
            master_weight = 1.0 - (
                (kneeAngle - self.MAXIMUM_CORRECTION_ANGLE)
                / (self.MAXIMUM_CORRECTION_ANGLE_DELTA - self.MAXIMUM_CORRECTION_ANGLE)
            )
        else:
            master_weight = 0.0
        return 1.0 if kneeAngle < self.MAXIMUM_CORRECTION_ANGLE else master_weight

    def _getToeSnapWeight(self, footPos: Vector3) -> float:
        # LegTweaks.kt L1186-1201
        if footPos.y - self.floorLevel > self._footLength * self.TOE_SNAP_COOLDOWN:
            weight = 0.0
        else:
            weight = 1.0 - _ieee_div(
                footPos.y - self.floorLevel - self._footLength,
                self._footLength * (self.TOE_SNAP_COOLDOWN - 1.0),
            )
        return clamp(weight, 0.0, 1.0)

    def _getToeSnapAngle(self, footPos: Vector3) -> float:
        # LegTweaks.kt L1204-1215
        angle = clamp(footPos.y - self.floorLevel, 0.0, self._footLength)
        if angle > self._footLength * self.MAXIMUM_TOE_DOWN_ANGLE:
            return _ieee_asin(self.MAXIMUM_TOE_DOWN_ANGLE)
        return _ieee_asin(_ieee_div(angle, self._footLength))

    def _getFootPlantWeight(self, footPos: Vector3) -> float:
        # LegTweaks.kt L1218-1222
        if footPos.y - self.floorLevel > self.ROTATION_CORRECTION_VERTICAL:
            weight = 0.0
        else:
            weight = (
                1.0
                - (footPos.y - self.floorLevel) / self.ROTATION_CORRECTION_VERTICAL
            )
        return clamp(weight, 0.0, 1.0)

    def _getRotationalDistanceToPlant(
        self, footRot: Quaternion, footRotYaw: Quaternion
    ) -> float:
        # LegTweaks.kt L1225-1240
        angle = footRot.angleToR(footRotYaw) / _TWO_PI
        angle = clamp(angle, self.MIN_DISTANCE_FOR_PLANT, self.MAX_DISTANCE_FOR_PLANT)
        return 1.0 - (
            (angle - self.MIN_DISTANCE_FOR_PLANT)
            / (self.MAX_DISTANCE_FOR_PLANT - self.MIN_DISTANCE_FOR_PLANT)
        )

    # ------------------------------------------------------------------
    # Posture detection & standing blend (LegTweaks.kt L1242-1323)
    # ------------------------------------------------------------------

    @staticmethod
    def quatUpY(q: Quaternion) -> float:
        """World-Y component of rotated +Y axis (LegTweaks.kt L1242-1246)."""
        qx = q.x
        qy = q.y
        qz = q.z
        qw = q.w
        n_sq = qx * qx + qy * qy + qz * qz + qw * qw
        if n_sq <= 1e-12:
            return 1.0
        return 1.0 - 2.0 * (qx * qx + qz * qz) / n_sq

    def isNonStandingPosture(self) -> bool:
        """Detect seated, crossed-leg, kneeling, or lying postures (LegTweaks.kt L1248-1285)."""
        skel = self._skeleton
        hip_calibrated = self._hipToFloorDist > self.MIN_CALIBRATED_HIP_DIST_M
        leg_length = skel.leftUpperLegBone.length + skel.leftLowerLegBone.length
        ref_hip_height = max(
            self._hipToFloorDist if hip_calibrated else 0.0, leg_length
        )
        eff_floor = (
            self.floorLevel
            if hip_calibrated
            else min(self._leftFootPosition.y, self._rightFootPosition.y)
        )
        cutoff = (
            self.floorLevel
            + self._hipToFloorDist
            - (self._hipToFloorDist * self.STANDING_CUTOFF_VERTICAL)
        )
        low_hip_cutoff = hip_calibrated and (self._hipPosition.y < cutoff)
        hip_ratio = (
            (self._hipPosition.y - eff_floor) / ref_hip_height
            if ref_hip_height > self.MIN_CALIBRATED_HIP_DIST_M
            else 1.0
        )

        l_th_up_y = self.quatUpY(skel.leftUpperLegBone.getGlobalRotation())
        r_th_up_y = self.quatUpY(skel.rightUpperLegBone.getGlobalRotation())
        l_sh_up_y = self.quatUpY(skel.leftLowerLegBone.getGlobalRotation())
        r_sh_up_y = self.quatUpY(skel.rightLowerLegBone.getGlobalRotation())
        hp_up_y = self.quatUpY(skel.hipBone.getGlobalRotation())
        ch_up_y = self.quatUpY(skel.chestBone.getGlobalRotation())

        max_th_y = max(l_th_up_y, r_th_up_y)
        min_th_y = min(l_th_up_y, r_th_up_y)
        max_sh_y = max(l_sh_up_y, r_sh_up_y)
        min_sh_y = min(l_sh_up_y, r_sh_up_y)
        max_torso_y = max(hp_up_y, ch_up_y)

        if ref_hip_height <= self.MIN_CALIBRATED_HIP_DIST_M:
            return (max_th_y < 0.25) or (max_sh_y < 0.25) or (max_torso_y < 0.45)

        # Standard/slouched chair sit
        chair_sit = (max_th_y < self.CHAIR_MAX_THIGH_UP_Y) and (
            hip_ratio < self.CHAIR_MAX_HIP_RATIO
        )
        # Crossed or single-leg-extended chair sit
        foot_lifted = (
            max(self._leftFootPosition.y, self._rightFootPosition.y)
            > eff_floor + self.CROSS_FOOT_LIFT_M
        )
        crossed_sit = (
            (min_th_y < self.CROSS_MIN_THIGH_UP_Y)
            and ((min_sh_y < self.CROSS_MIN_SHIN_UP_Y) or foot_lifted)
            and (hip_ratio < self.CHAIR_MAX_HIP_RATIO)
        )
        # Floor kneeling or floor/sofa lying
        floor_kneel_or_lie = (
            (max_sh_y < self.KNEEL_MAX_SHIN_UP_Y)
            and (hip_ratio < self.KNEEL_MAX_HIP_RATIO)
        ) or (
            (max_torso_y < self.LIE_MAX_TORSO_UP_Y)
            and (
                (hip_ratio < self.LIE_MAX_HIP_RATIO)
                or (max_sh_y < self.LIE_MAX_SHIN_UP_Y)
            )
        )

        return low_hip_cutoff or chair_sit or crossed_sit or floor_kneel_or_lie

    def updateStandingState(self, dtS: float) -> bool:
        """Advance standingBlend and disengagement offset (LegTweaks.kt L1287-1310)."""
        self._prevStandingBlend = self._standingBlend
        non_standing = self.isNonStandingPosture()
        if dtS > 0.0:
            if non_standing:
                self._standingBlend = max(
                    0.0, self._standingBlend - dtS / self.POSTURE_DISENGAGE_TAU_S
                )
            else:
                self._standingBlend = min(
                    1.0, self._standingBlend + dtS / self.POSTURE_REENGAGE_TAU_S
                )

        hip_calibrated = self._hipToFloorDist > self.MIN_CALIBRATED_HIP_DIST_M
        cutoff = (
            self.floorLevel
            + self._hipToFloorDist
            - (self._hipToFloorDist * self.STANDING_CUTOFF_VERTICAL)
        )
        if (
            hip_calibrated
            and self._hipPosition.y < cutoff
            and (self.floorLevel - cutoff) < -1e-4
        ):
            raw = (
                1.0
                - ((self.floorLevel - self._hipPosition.y) / (self.floorLevel - cutoff))
            ) * self.MAX_DISENGAGEMENT_OFFSET
            hip_diseng = clamp(raw, 0.0, self.MAX_DISENGAGEMENT_OFFSET)
        else:
            hip_diseng = 0.0
        self._currentDisengagementOffset = hip_diseng

        self._active = self._standingBlend > self.POSTURE_ACTIVE_THRESH
        return self._active

    def isStanding(self) -> bool:
        """Compute dtS and update standing state (LegTweaks.kt L1313-1323)."""
        if self._stepDtOverrideS > 0.0:
            dt_s = self._stepDtOverrideS
        else:
            now_ns = time.perf_counter_ns()
            if self._lastPostureTickNs == 0:
                dt_s = 0.0
            else:
                dt_s = clamp(
                    (now_ns - self._lastPostureTickNs) * 1e-9, 0.001, 0.05
                )
            self._lastPostureTickNs = now_ns
        return self.updateStandingState(dt_s)

    # ------------------------------------------------------------------
    # Lower-body knee correction (LegTweaks.kt L1326-1364)
    # ------------------------------------------------------------------

    def solveLowerBody(self) -> None:
        """Apply lateral knee shift matching foot correction (LegTweaks.kt L1326-1364)."""
        if self._standingBlend <= 0.0:
            return

        left_hip = self._hipPosition
        right_hip = self._hipPosition

        knee_lat_weight = self.KNEE_LATERAL_WEIGHT
        left_x_dif = self._leftFootPosition.x - self.bufferHead.leftFootPosition.x
        right_x_dif = self._rightFootPosition.x - self.bufferHead.rightFootPosition.x
        left_z_dif = self._leftFootPosition.z - self.bufferHead.leftFootPosition.z
        right_z_dif = self._rightFootPosition.z - self.bufferHead.rightFootPosition.z

        left_x = self._leftKneePosition.x + left_x_dif * knee_lat_weight
        left_z = self._leftKneePosition.z + left_z_dif * knee_lat_weight
        right_x = self._rightKneePosition.x + right_x_dif * knee_lat_weight
        right_z = self._rightKneePosition.z + right_z_dif * knee_lat_weight
        self._leftKneePosition = Vector3(left_x, self._leftKneePosition.y, left_z)
        self._rightKneePosition = Vector3(right_x, self._rightKneePosition.y, right_z)

        left_knee_hip = (self.bufferHead.leftKneePosition - left_hip).len()
        right_knee_hip = (self.bufferHead.rightKneePosition - right_hip).len()
        left_knee_hip_new = (self._leftKneePosition - left_hip).len()
        right_knee_hip_new = (self._rightKneePosition - right_hip).len()
        left_knee_offset = left_knee_hip_new - left_knee_hip
        right_knee_offset = right_knee_hip_new - right_knee_hip

        left_knee_vec = (self._leftKneePosition - left_hip).unit() * (
            left_knee_offset * self.KNEE_CORRECTION_WEIGHT
        )
        right_knee_vec = (self._rightKneePosition - right_hip).unit() * (
            right_knee_offset * self.KNEE_CORRECTION_WEIGHT
        )

        self._leftKneePosition = self._leftKneePosition - left_knee_vec
        self._rightKneePosition = self._rightKneePosition - right_knee_vec

    # ------------------------------------------------------------------
    # Miscellaneous math & COM helpers (LegTweaks.kt L1366-1512)
    # ------------------------------------------------------------------

    def _getFootOffset(self, footRotation: Quaternion) -> float:
        # LegTweaks.kt L1366-1369
        _, offset, _ = _quat_col_z_unit_xyz(footRotation)
        if offset < 0.0:
            return 0.0
        cutoff = self.DYNAMIC_DISPLACEMENT_CUTOFF
        return cutoff if offset > cutoff else offset

    def _calculateCorrectionWeight(
        self, foot: Vector3, footCorrected: Vector3
    ) -> float:
        # LegTweaks.kt L1372-1389
        dif_len = math.hypot(foot.x - footCorrected.x, foot.z - footCorrected.z)
        if dif_len < self.MIN_ACCEPTABLE_ERROR:
            return self.CORRECTION_WEIGHT_MIN
        if dif_len > self.MAX_ACCEPTABLE_ERROR:
            return self.CORRECTION_WEIGHT_MAX
        return self.CORRECTION_WEIGHT_MIN + (
            (dif_len - self.MIN_ACCEPTABLE_ERROR)
            / (self.MAX_ACCEPTABLE_ERROR - self.MIN_ACCEPTABLE_ERROR)
            * (self.CORRECTION_WEIGHT_MAX - self.CORRECTION_WEIGHT_MIN)
        )

    def _computeCenterOfMass(self) -> Vector3:
        # LegTweaks.kt L1393-1458 (scalar accumulation for speed)
        skel = self._skeleton
        arms_available = bool(skel.hasLeftArmTracker and skel.hasRightArmTracker)

        head = skel.headBone.getPosition()
        abdomen = skel.waistBone.getPosition()
        pelvis = skel.hipBone.getPosition()

        ch_h = skel.chestBone.getPosition()
        ch_t = skel.chestBone.getTailPosition()
        lc_h = skel.leftLowerLegBone.getPosition()
        lc_t = skel.leftLowerLegBone.getTailPosition()
        rc_h = skel.rightLowerLegBone.getPosition()
        rc_t = skel.rightLowerLegBone.getTailPosition()
        lt_h = skel.leftUpperLegBone.getPosition()
        lt_t = skel.leftUpperLegBone.getTailPosition()
        rt_h = skel.rightUpperLegBone.getPosition()
        rt_t = skel.rightUpperLegBone.getTailPosition()

        cx = (
            head.x * self.HEAD_MASS
            + (ch_h.x + ch_t.x) * (0.5 * self.THORAX_MASS)
            + abdomen.x * self.ABDOMEN_MASS
            + pelvis.x * self.PELVIS_MASS
            + ((lc_h.x + lc_t.x) + (rc_h.x + rc_t.x)) * (0.5 * self.LEG_AND_FOOT_MASS)
            + ((lt_h.x + lt_t.x) + (rt_h.x + rt_t.x)) * (0.5 * self.THIGH_MASS)
        )
        cy = (
            head.y * self.HEAD_MASS
            + (ch_h.y + ch_t.y) * (0.5 * self.THORAX_MASS)
            + abdomen.y * self.ABDOMEN_MASS
            + pelvis.y * self.PELVIS_MASS
            + ((lc_h.y + lc_t.y) + (rc_h.y + rc_t.y)) * (0.5 * self.LEG_AND_FOOT_MASS)
            + ((lt_h.y + lt_t.y) + (rt_h.y + rt_t.y)) * (0.5 * self.THIGH_MASS)
        )
        cz = (
            head.z * self.HEAD_MASS
            + (ch_h.z + ch_t.z) * (0.5 * self.THORAX_MASS)
            + abdomen.z * self.ABDOMEN_MASS
            + pelvis.z * self.PELVIS_MASS
            + ((lc_h.z + lc_t.z) + (rc_h.z + rc_t.z)) * (0.5 * self.LEG_AND_FOOT_MASS)
            + ((lt_h.z + lt_t.z) + (rt_h.z + rt_t.z)) * (0.5 * self.THIGH_MASS)
        )

        if arms_available:
            lua_h = skel.leftUpperArmBone.getPosition()
            lua_t = skel.leftUpperArmBone.getTailPosition()
            rua_h = skel.rightUpperArmBone.getPosition()
            rua_t = skel.rightUpperArmBone.getTailPosition()
            lfa_h = skel.leftLowerArmBone.getPosition()
            lfa_t = skel.leftLowerArmBone.getTailPosition()
            rfa_h = skel.rightLowerArmBone.getPosition()
            rfa_t = skel.rightLowerArmBone.getTailPosition()

            cx += ((lua_h.x + lua_t.x) + (rua_h.x + rua_t.x)) * (
                0.5 * self.UPPER_ARM_MASS
            ) + ((lfa_h.x + lfa_t.x) + (rfa_h.x + rfa_t.x)) * (
                0.5 * self.FOREARM_AND_HAND_MASS
            )
            cy += ((lua_h.y + lua_t.y) + (rua_h.y + rua_t.y)) * (
                0.5 * self.UPPER_ARM_MASS
            ) + ((lfa_h.y + lfa_t.y) + (rfa_h.y + rfa_t.y)) * (
                0.5 * self.FOREARM_AND_HAND_MASS
            )
            cz += ((lua_h.z + lua_t.z) + (rua_h.z + rua_t.z)) * (
                0.5 * self.UPPER_ARM_MASS
            ) + ((lfa_h.z + lfa_t.z) + (rfa_h.z + rfa_t.z)) * (
                0.5 * self.FOREARM_AND_HAND_MASS
            )
        else:
            chest_unit = self._computeUnitVector(
                skel.upperChestBone.getGlobalRotation()
            )
            arm_x = abdomen.x + chest_unit.x * self.DEFAULT_ARM_DISTANCE
            arm_y = abdomen.y + chest_unit.y * self.DEFAULT_ARM_DISTANCE
            arm_z = abdomen.z + chest_unit.z * self.DEFAULT_ARM_DISTANCE
            arm_mass = (self.UPPER_ARM_MASS * 2.0) + (self.FOREARM_AND_HAND_MASS * 2.0)
            cx += arm_x * arm_mass
            cy += arm_y * arm_mass
            cz += arm_z * arm_mass

        hip_trk_pos = skel.hipTrackerBone.getPosition()
        return Vector3(
            self._hipPosition.x + (cx - hip_trk_pos.x),
            self._hipPosition.y + (cy - hip_trk_pos.y),
            self._hipPosition.z + (cz - hip_trk_pos.z),
        )

    @staticmethod
    def _getCenterOfJoint(bone: Any) -> Vector3:
        # LegTweaks.kt L1461-1465
        return (bone.getPosition() + bone.getTailPosition()) * 0.5

    def _updateLockStateCounters(self) -> None:
        # LegTweaks.kt L1468-1483
        if self.bufferHead.leftLegState == LegTweaksBuffer.LOCKED:
            self._leftFramesUnlocked = 0
            self._leftFramesLocked += 1
        else:
            self._leftFramesLocked = 0
            self._leftFramesUnlocked += 1

        if self.bufferHead.rightLegState == LegTweaksBuffer.LOCKED:
            self._rightFramesUnlocked = 0
            self._rightFramesLocked += 1
        else:
            self._rightFramesLocked = 0
            self._rightFramesUnlocked += 1

    @staticmethod
    def _isolateYaw(quaternion: Quaternion) -> Quaternion:
        # LegTweaks.kt L1486-1488
        return Quaternion.rotationAroundYAxis(
            quaternion.toEulerAngles(EulerOrder.YZX).y
        )

    @staticmethod
    def _replacePitch(quaternion: Quaternion, newPitch: float) -> Quaternion:
        # LegTweaks.kt L1491-1500
        ea = quaternion.toEulerAngles(EulerOrder.YZX)
        return EulerAngles(EulerOrder.YZX, newPitch, ea.y, ea.z).toQuaternion()

    @staticmethod
    def _checkOverShoot(trueVal: float, valBefore: float, valAfter: float) -> bool:
        # LegTweaks.kt L1504-1508
        return (trueVal - valBefore) * (trueVal - valAfter) < 0.0

    @staticmethod
    def _computeUnitVector(quaternion: Quaternion) -> Vector3:
        # LegTweaks.kt L1511
        return _quat_col_z_unit(quaternion)


__all__ = [
    "LegTweaks",
    "LegTweaksBuffer",
    "LegTweaksConfig",
]
