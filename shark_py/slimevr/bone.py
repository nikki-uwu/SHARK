# Mirrors SlimeVR-Server @ 0b6adc1a4:
#   - io/github/axisangles/ktmath/Transform.kt
#   - dev/slimevr/tracking/processor/TransformNode.kt
#   - dev/slimevr/tracking/processor/BoneType.java
#   - dev/slimevr/tracking/processor/Constraint.kt
#   - dev/slimevr/tracking/processor/Bone.kt
#   - solarxr_protocol/datatypes/BodyPart.java

from __future__ import annotations

import math
from enum import Enum, IntEnum
from typing import TYPE_CHECKING, Callable, Optional

from shark_py.slimevr.math_quat import Quaternion, Transform, Vector3

if TYPE_CHECKING:
    from shark_py.slimevr.tracker import Tracker

_DEG_TO_RAD: float = math.pi / 180.0


class BodyPart(IntEnum):
    """SolarXR BodyPart integer constants (solarxr_protocol.datatypes.BodyPart)."""

    NONE = 0
    HEAD = 1
    NECK = 2
    CHEST = 3
    WAIST = 4
    HIP = 5
    LEFT_UPPER_LEG = 6
    RIGHT_UPPER_LEG = 7
    LEFT_LOWER_LEG = 8
    RIGHT_LOWER_LEG = 9
    LEFT_FOOT = 10
    RIGHT_FOOT = 11
    LEFT_LOWER_ARM = 14
    RIGHT_LOWER_ARM = 15
    LEFT_UPPER_ARM = 16
    RIGHT_UPPER_ARM = 17
    LEFT_HAND = 18
    RIGHT_HAND = 19
    LEFT_SHOULDER = 20
    RIGHT_SHOULDER = 21
    UPPER_CHEST = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_THUMB_METACARPAL = 25
    LEFT_THUMB_PROXIMAL = 26
    LEFT_THUMB_DISTAL = 27
    LEFT_INDEX_PROXIMAL = 28
    LEFT_INDEX_INTERMEDIATE = 29
    LEFT_INDEX_DISTAL = 30
    LEFT_MIDDLE_PROXIMAL = 31
    LEFT_MIDDLE_INTERMEDIATE = 32
    LEFT_MIDDLE_DISTAL = 33
    LEFT_RING_PROXIMAL = 34
    LEFT_RING_INTERMEDIATE = 35
    LEFT_RING_DISTAL = 36
    LEFT_LITTLE_PROXIMAL = 37
    LEFT_LITTLE_INTERMEDIATE = 38
    LEFT_LITTLE_DISTAL = 39
    RIGHT_THUMB_METACARPAL = 40
    RIGHT_THUMB_PROXIMAL = 41
    RIGHT_THUMB_DISTAL = 42
    RIGHT_INDEX_PROXIMAL = 43
    RIGHT_INDEX_INTERMEDIATE = 44
    RIGHT_INDEX_DISTAL = 45
    RIGHT_MIDDLE_PROXIMAL = 46
    RIGHT_MIDDLE_INTERMEDIATE = 47
    RIGHT_MIDDLE_DISTAL = 48
    RIGHT_RING_PROXIMAL = 49
    RIGHT_RING_INTERMEDIATE = 50
    RIGHT_RING_DISTAL = 51
    RIGHT_LITTLE_PROXIMAL = 52
    RIGHT_LITTLE_INTERMEDIATE = 53
    RIGHT_LITTLE_DISTAL = 54


class BoneType(Enum):
    """Keys for all 65 bones in the SlimeVR skeleton (BoneType.java)."""

    HEAD = (0, BodyPart.HEAD)
    HEAD_TRACKER = (1, BodyPart.NONE)
    NECK = (2, BodyPart.NECK)
    UPPER_CHEST = (3, BodyPart.UPPER_CHEST)
    CHEST_TRACKER = (4, BodyPart.NONE)
    CHEST = (5, BodyPart.CHEST)
    WAIST = (6, BodyPart.WAIST)
    HIP = (7, BodyPart.HIP)
    HIP_TRACKER = (8, BodyPart.NONE)
    LEFT_HIP = (9, BodyPart.LEFT_HIP)
    RIGHT_HIP = (10, BodyPart.RIGHT_HIP)
    LEFT_UPPER_LEG = (11, BodyPart.LEFT_UPPER_LEG)
    RIGHT_UPPER_LEG = (12, BodyPart.RIGHT_UPPER_LEG)
    LEFT_KNEE_TRACKER = (13, BodyPart.NONE)
    RIGHT_KNEE_TRACKER = (14, BodyPart.NONE)
    LEFT_LOWER_LEG = (15, BodyPart.LEFT_LOWER_LEG)
    RIGHT_LOWER_LEG = (16, BodyPart.RIGHT_LOWER_LEG)
    LEFT_FOOT = (17, BodyPart.LEFT_FOOT)
    RIGHT_FOOT = (18, BodyPart.RIGHT_FOOT)
    LEFT_FOOT_TRACKER = (19, BodyPart.LEFT_FOOT)
    RIGHT_FOOT_TRACKER = (20, BodyPart.RIGHT_FOOT)
    LEFT_LOWER_ARM = (21, BodyPart.LEFT_LOWER_ARM)
    RIGHT_LOWER_ARM = (22, BodyPart.RIGHT_LOWER_ARM)
    LEFT_ELBOW_TRACKER = (23, BodyPart.NONE)
    RIGHT_ELBOW_TRACKER = (24, BodyPart.NONE)
    LEFT_UPPER_ARM = (25, BodyPart.LEFT_UPPER_ARM)
    RIGHT_UPPER_ARM = (26, BodyPart.RIGHT_UPPER_ARM)
    LEFT_SHOULDER = (27, BodyPart.LEFT_SHOULDER)
    RIGHT_SHOULDER = (28, BodyPart.RIGHT_SHOULDER)
    LEFT_UPPER_SHOULDER = (29, BodyPart.NONE)
    RIGHT_UPPER_SHOULDER = (30, BodyPart.NONE)
    LEFT_HAND = (31, BodyPart.LEFT_HAND)
    RIGHT_HAND = (32, BodyPart.RIGHT_HAND)
    LEFT_HAND_TRACKER = (33, BodyPart.NONE)
    RIGHT_HAND_TRACKER = (34, BodyPart.NONE)
    LEFT_THUMB_METACARPAL = (35, BodyPart.LEFT_THUMB_METACARPAL)
    LEFT_THUMB_PROXIMAL = (36, BodyPart.LEFT_THUMB_PROXIMAL)
    LEFT_THUMB_DISTAL = (37, BodyPart.LEFT_THUMB_DISTAL)
    LEFT_INDEX_PROXIMAL = (38, BodyPart.LEFT_INDEX_PROXIMAL)
    LEFT_INDEX_INTERMEDIATE = (39, BodyPart.LEFT_INDEX_INTERMEDIATE)
    LEFT_INDEX_DISTAL = (40, BodyPart.LEFT_INDEX_DISTAL)
    LEFT_MIDDLE_PROXIMAL = (41, BodyPart.LEFT_MIDDLE_PROXIMAL)
    LEFT_MIDDLE_INTERMEDIATE = (42, BodyPart.LEFT_MIDDLE_INTERMEDIATE)
    LEFT_MIDDLE_DISTAL = (43, BodyPart.LEFT_MIDDLE_DISTAL)
    LEFT_RING_PROXIMAL = (44, BodyPart.LEFT_RING_PROXIMAL)
    LEFT_RING_INTERMEDIATE = (45, BodyPart.LEFT_RING_INTERMEDIATE)
    LEFT_RING_DISTAL = (46, BodyPart.LEFT_RING_DISTAL)
    LEFT_LITTLE_PROXIMAL = (47, BodyPart.LEFT_LITTLE_PROXIMAL)
    LEFT_LITTLE_INTERMEDIATE = (48, BodyPart.LEFT_LITTLE_INTERMEDIATE)
    LEFT_LITTLE_DISTAL = (49, BodyPart.LEFT_LITTLE_DISTAL)
    RIGHT_THUMB_METACARPAL = (50, BodyPart.RIGHT_THUMB_METACARPAL)
    RIGHT_THUMB_PROXIMAL = (51, BodyPart.RIGHT_THUMB_PROXIMAL)
    RIGHT_THUMB_DISTAL = (52, BodyPart.RIGHT_THUMB_DISTAL)
    RIGHT_INDEX_PROXIMAL = (53, BodyPart.RIGHT_INDEX_PROXIMAL)
    RIGHT_INDEX_INTERMEDIATE = (54, BodyPart.RIGHT_INDEX_INTERMEDIATE)
    RIGHT_INDEX_DISTAL = (55, BodyPart.RIGHT_INDEX_DISTAL)
    RIGHT_MIDDLE_PROXIMAL = (56, BodyPart.RIGHT_MIDDLE_PROXIMAL)
    RIGHT_MIDDLE_INTERMEDIATE = (57, BodyPart.RIGHT_MIDDLE_INTERMEDIATE)
    RIGHT_MIDDLE_DISTAL = (58, BodyPart.RIGHT_MIDDLE_DISTAL)
    RIGHT_RING_PROXIMAL = (59, BodyPart.RIGHT_RING_PROXIMAL)
    RIGHT_RING_INTERMEDIATE = (60, BodyPart.RIGHT_RING_INTERMEDIATE)
    RIGHT_RING_DISTAL = (61, BodyPart.RIGHT_RING_DISTAL)
    RIGHT_LITTLE_PROXIMAL = (62, BodyPart.RIGHT_LITTLE_PROXIMAL)
    RIGHT_LITTLE_INTERMEDIATE = (63, BodyPart.RIGHT_LITTLE_INTERMEDIATE)
    RIGHT_LITTLE_DISTAL = (64, BodyPart.RIGHT_LITTLE_DISTAL)

    def __init__(self, ordinal: int, body_part: BodyPart) -> None:
        self.ordinal: int = ordinal
        self.bodyPart: int = int(body_part)


class TransformNode:
    """Joint transform node mirroring dev.slimevr.tracking.processor.TransformNode."""

    __slots__ = ("localRotation", "localTransform", "worldTransform", "parent", "children")

    def __init__(self, localRotation: bool) -> None:
        self.localRotation: bool = localRotation
        self.localTransform: Transform = Transform()
        self.worldTransform: Transform = Transform()
        self.parent: Optional[TransformNode] = None
        self.children: list[TransformNode] = []

    def attachChild(self, node: TransformNode) -> None:
        # TransformNode.kt L18-22
        if node.parent is not None:
            raise ValueError("The child node must not already have a parent.")
        self.children.append(node)
        node.parent = self

    def update(self) -> None:
        # TransformNode.kt L25-33
        self._updateWorldTransforms()
        for node in self.children:
            node.update()

    def updateThisNode(self) -> None:
        # TransformNode.kt L36-38
        self._updateWorldTransforms()

    def _updateWorldTransforms(self) -> None:
        # TransformNode.kt L41-50
        self.worldTransform.set(self.localTransform)
        parent = self.parent
        if parent is not None:
            if self.localRotation:
                self.worldTransform.combineWithParent(parent.worldTransform)
            else:
                self._combineWithParentGlobalRotation(parent.worldTransform)

    def depthFirstTraversal(self, visitor: Callable[[TransformNode], None]) -> None:
        # TransformNode.kt L52-57
        for node in self.children:
            node.depthFirstTraversal(visitor)
        visitor(self)

    def _combineWithParentGlobalRotation(self, parent: Transform) -> None:
        # TransformNode.kt L59-63
        self.worldTransform.scale = self.worldTransform.scale.hadamard(parent.scale)
        scaled_translation = self.worldTransform.translation.hadamard(parent.scale)
        self.worldTransform.translation = (
            parent.rotation.sandwich(scaled_translation) + parent.translation
        )

    def detachWithChildren(self) -> None:
        # TransformNode.kt L65-72
        for child in self.children:
            child.parent = None
        self.children.clear()
        if self.parent is not None:
            try:
                self.parent.children.remove(self)
            except ValueError:
                pass
        self.parent = None


class ConstraintType(Enum):
    """Rotational constraint types (Constraint.kt L80-85)."""

    TWIST_SWING = "TWIST_SWING"
    HINGE = "HINGE"
    LOOSE_HINGE = "LOOSE_HINGE"
    COMPLETE = "COMPLETE"
    NONE = "COMPLETE"  # Alias for unconstrained pass-through


def _quat_angle_r(q: Quaternion) -> float:
    """Rotation-space angle in [0, pi], matching ktmath Quaternion.angleR()."""
    im_len = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
    return 2.0 * math.atan2(im_len, abs(q.w))


def _kotlin_sign(val: float) -> float:
    """Matches kotlin.math.sign(Float): +1 if > 0, -1 if < 0, 0 if == 0."""
    if val > 0.0:
        return 1.0
    if val < 0.0:
        return -1.0
    return 0.0


class Constraint:
    """Rotational limits of a Bone relative to its parent (Constraint.kt L19-190).

    Note on HINGE / LOOSE_HINGE parameter mapping (Constraint.kt L60):
    `constraintFunction(localRotation, swingRad, twistRad, allowedDeviationRad)`
    maps `min = swingRad` and `max = twistRad`.
      - LOWER_LEG: Constraint(LOOSE_HINGE, twist=180, swing=0, allowedDeviation=50)
      - LOWER_ARM: Constraint(LOOSE_HINGE, twist=0, swing=-180, allowedDeviation=40)
    """

    ANGLE_THRESHOLD: float = 0.004  # ~0.25 degrees (Constraint.kt L77)
    FILTER_IMPACT_THRESHOLD: float = 0.0349  # ~2 degrees (Constraint.kt L78)

    __slots__ = (
        "constraintType",
        "_constraintFunction",
        "_twistRad",
        "_swingRad",
        "_allowedDeviationRad",
        "_maxDeviationFromTrackerRad",
        "allowModifications",
        "hasTrackerRotation",
        "initialRotation",
    )

    def __init__(
        self,
        constraintType: ConstraintType,
        twist: float = 0.0,
        swing: float = 0.0,
        allowedDeviation: float = 0.0,
        maxDeviationFromTracker: float = 15.0,
    ) -> None:
        self.constraintType: ConstraintType = constraintType
        self._constraintFunction = self._constraint_type_to_func(constraintType)
        self._twistRad: float = float(twist) * _DEG_TO_RAD
        self._swingRad: float = float(swing) * _DEG_TO_RAD
        self._allowedDeviationRad: float = float(allowedDeviation) * _DEG_TO_RAD
        self._maxDeviationFromTrackerRad: float = float(maxDeviationFromTracker) * _DEG_TO_RAD
        self.allowModifications: bool = True
        self.hasTrackerRotation: bool = False
        self.initialRotation: Quaternion = Quaternion.IDENTITY

    def applyConstraint(self, rotation: Quaternion, thisBone: Bone) -> Quaternion:
        # Constraint.kt L49-62
        if self.constraintType == ConstraintType.COMPLETE:
            return thisBone.getGlobalRotation()

        parent = thisBone.parent
        if parent is None:
            return rotation

        local_rotation = self._get_local_rotation(rotation, thisBone, parent)
        constrained_rotation = self._constraintFunction(
            local_rotation,
            self._swingRad,
            self._twistRad,
            self._allowedDeviationRad,
        )
        return self._get_world_rotation_from_local(constrained_rotation, thisBone, parent)

    def constrainToInitialRotation(self, rotation: Quaternion) -> Quaternion:
        # Constraint.kt L68-74
        rotation_local = rotation * self.initialRotation.inv()
        swing_q, twist_q = self.decompose(rotation_local, Vector3.NEG_Y)
        swing_q = self._constrain_angle(swing_q, self._maxDeviationFromTrackerRad)
        twist_q = self._constrain_angle(twist_q, self._maxDeviationFromTrackerRad)
        return self.initialRotation * (swing_q * twist_q)

    @classmethod
    def _constraint_type_to_func(
        cls, ctype: ConstraintType
    ) -> Callable[[Quaternion, float, float, float], Quaternion]:
        if ctype == ConstraintType.COMPLETE:
            return cls._complete_constraint
        if ctype == ConstraintType.TWIST_SWING:
            return cls._twist_swing_constraint
        if ctype == ConstraintType.HINGE:
            return cls._hinge_constraint
        if ctype == ConstraintType.LOOSE_HINGE:
            return cls._loose_hinge_constraint
        return cls._complete_constraint

    @staticmethod
    def _get_local_rotation(rotation: Quaternion, thisBone: Bone, parent: Bone) -> Quaternion:
        # Constraint.kt L94-97
        local_rot_offset = parent.rotationOffset.inv() * thisBone.rotationOffset
        return (parent.getGlobalRotation() * local_rot_offset).inv() * rotation

    @staticmethod
    def _get_world_rotation_from_local(
        rotation: Quaternion, thisBone: Bone, parent: Bone
    ) -> Quaternion:
        # Constraint.kt L99-102
        local_rot_offset = parent.rotationOffset.inv() * thisBone.rotationOffset
        return (parent.getGlobalRotation() * local_rot_offset * rotation).unit()

    @staticmethod
    def decompose(rotation: Quaternion, twistAxis: Vector3) -> tuple[Quaternion, Quaternion]:
        # Constraint.kt L104-112
        projection = rotation.project(twistAxis).unit()
        proj_vec = Vector3(projection.x, projection.y, projection.z)
        w_sq = 1.0 - proj_vec.lenSq()
        w_val = math.sqrt(w_sq) if w_sq > 0.0 else 0.0
        sign = 1.0 if rotation.w >= 0.0 else -1.0
        twist = Quaternion(w_val * sign, proj_vec.x, proj_vec.y, proj_vec.z).unit()
        swing = (rotation * twist.inv()).unit()
        return swing, twist

    @staticmethod
    def _constrain_angle(rotation: Quaternion, angle: float) -> Quaternion:
        # Constraint.kt L114-131
        magnitude = math.sin(angle * 0.5)
        magnitude_sqr = magnitude * magnitude
        sign = 1.0 if rotation.w >= 0.0 else -1.0
        vec = Vector3(rotation.x, rotation.y, rotation.z)
        rot = rotation

        if vec.lenSq() > magnitude_sqr:
            vec = vec.unit() * magnitude
            w_sq = 1.0 - magnitude_sqr
            w_val = math.sqrt(w_sq) if w_sq > 0.0 else 0.0
            rot = Quaternion(w_val * sign, vec.x, vec.y, vec.z)

        return rot.unit()

    @staticmethod
    def _constrain_range(
        rotation: Quaternion, minAngle: float, maxAngle: float, axis: Vector3
    ) -> Quaternion:
        # Constraint.kt L133-154
        magnitude_min = math.sin(minAngle * 0.5)
        magnitude_max = math.sin(maxAngle * 0.5)
        magnitude_sqr_min = magnitude_min * magnitude_min * (1.0 if minAngle >= 0.0 else -1.0)
        magnitude_sqr_max = magnitude_max * magnitude_max * (1.0 if maxAngle >= 0.0 else -1.0)
        vec = Vector3(rotation.x, rotation.y, rotation.z)
        rot = rotation

        rot_magnitude = vec.lenSq() * (
            -1.0 if (vec.dot(axis) * _kotlin_sign(rot.w) < 0.0) else 1.0
        )
        if rot_magnitude < magnitude_sqr_min or rot_magnitude > magnitude_sqr_max:
            dist_to_min = min(
                abs(rot_magnitude - magnitude_sqr_min),
                abs(rot_magnitude + magnitude_sqr_min),
            )
            dist_to_max = min(
                abs(rot_magnitude - magnitude_sqr_max),
                abs(rot_magnitude + magnitude_sqr_max),
            )

            magnitude = magnitude_min if dist_to_min < dist_to_max else magnitude_max
            magnitude_sqr = abs(
                magnitude_sqr_min if dist_to_min < dist_to_max else magnitude_sqr_max
            )
            vec = vec.unit() * (-magnitude)
            w_sq = 1.0 - magnitude_sqr
            w_val = math.sqrt(w_sq) if w_sq > 0.0 else 0.0
            rot = Quaternion(w_val, vec.x, vec.y, vec.z)

        return rot.unit()

    @classmethod
    def _twist_swing_constraint(
        cls, rotation: Quaternion, swingRad: float, twistRad: float, _unused: float
    ) -> Quaternion:
        # Constraint.kt L157-164
        swing_q, twist_q = cls.decompose(rotation, Vector3.NEG_Y)
        swing_q = cls._constrain_angle(swing_q, swingRad)
        twist_q = cls._constrain_angle(twist_q, twistRad)
        return swing_q * twist_q

    @classmethod
    def _hinge_constraint(
        cls, rotation: Quaternion, min_rad: float, max_rad: float, _unused: float
    ) -> Quaternion:
        # Constraint.kt L167-172
        _, hinge_axis_rot = cls.decompose(rotation, Vector3.NEG_X)
        return cls._constrain_range(hinge_axis_rot, min_rad, max_rad, Vector3.NEG_X)

    @classmethod
    def _loose_hinge_constraint(
        cls,
        rotation: Quaternion,
        min_rad: float,
        max_rad: float,
        nonHingeDeviation: float,
    ) -> Quaternion:
        # Constraint.kt L176-183
        non_hinge_rot, hinge_axis_rot = cls.decompose(rotation, Vector3.NEG_X)
        hinge_axis_rot = cls._constrain_range(hinge_axis_rot, min_rad, max_rad, Vector3.NEG_X)
        non_hinge_rot = cls._constrain_angle(non_hinge_rot, nonHingeDeviation)
        return non_hinge_rot * hinge_axis_rot

    @staticmethod
    def _complete_constraint(
        rotation: Quaternion, _l1: float, _l2: float, _l3: float
    ) -> Quaternion:
        # Constraint.kt L186-188
        return rotation


class Bone:
    """Skeleton bone composed of headNode (localRotation=True) and tailNode (localRotation=False).

    Mirrors dev.slimevr.tracking.processor.Bone (Bone.kt L13-165).
    """

    __slots__ = (
        "boneType",
        "rotationConstraint",
        "headNode",
        "tailNode",
        "parent",
        "children",
        "rotationOffset",
        "attachedTracker",
    )

    def __init__(
        self,
        boneType: BoneType,
        rotationConstraint: Optional[Constraint] = None,
    ) -> None:
        self.boneType: BoneType = boneType
        self.rotationConstraint: Constraint = (
            rotationConstraint
            if rotationConstraint is not None
            else Constraint(ConstraintType.COMPLETE)
        )
        self.headNode: TransformNode = TransformNode(True)
        self.tailNode: TransformNode = TransformNode(False)
        self.parent: Optional[Bone] = None
        self.children: list[Bone] = []
        self.rotationOffset: Quaternion = Quaternion.IDENTITY
        self.attachedTracker: Optional[Tracker] = None

        # Bone.kt L22-24
        self.headNode.attachChild(self.tailNode)

    @property
    def constraint(self) -> Constraint:
        """Alias for Kotlin `rotationConstraint`."""
        return self.rotationConstraint

    @constraint.setter
    def constraint(self, value: Constraint) -> None:
        self.rotationConstraint = value

    def attachChild(self, bone: Bone) -> None:
        # Bone.kt L29-37
        if bone.parent is not None:
            raise ValueError("The child bone must not already have a parent.")
        self.children.append(bone)
        bone.parent = self
        self.tailNode.attachChild(bone.headNode)

    def detachWithChildren(self) -> None:
        # Bone.kt L42-55
        for child in self.children:
            child.parent = None
        self.children.clear()
        if self.parent is not None:
            try:
                self.parent.children.remove(self)
            except ValueError:
                pass
        self.parent = None

        self.headNode.detachWithChildren()
        self.tailNode.detachWithChildren()
        self.headNode.attachChild(self.tailNode)

    def update(self) -> None:
        # Bone.kt L61-63
        self.headNode.update()

    def updateWithConstraints(self, correctConstraints: bool = False) -> None:
        # Bone.kt L70-98
        initial_rot = self.getGlobalRotation()
        new_rot = self.rotationConstraint.applyConstraint(initial_rot, self)
        self.setRotationRaw(new_rot)
        self._updateThisNode()

        if (
            self.rotationConstraint.constraintType != ConstraintType.HINGE
            and self.rotationConstraint.constraintType != ConstraintType.LOOSE_HINGE
            and self.boneType.bodyPart != int(BodyPart.UPPER_CHEST)
        ):
            delta_rot = new_rot * initial_rot.inv()
            angle = _quat_angle_r(delta_rot)

            if correctConstraints and angle > Constraint.ANGLE_THRESHOLD:
                attached_impact = (
                    self.attachedTracker.filteringHandler.getFilteringImpact()
                    if self.attachedTracker is not None
                    else 1.0
                )
                parent_impact = (
                    self.parent.attachedTracker.filteringHandler.getFilteringImpact()
                    if (self.parent is not None and self.parent.attachedTracker is not None)
                    else 0.0
                )
                if (
                    attached_impact < Constraint.FILTER_IMPACT_THRESHOLD
                    and parent_impact < Constraint.FILTER_IMPACT_THRESHOLD
                    and self.attachedTracker is not None
                ):
                    self.attachedTracker.resetsHandler.updateConstraintFix(delta_rot)

        for child in self.children:
            child.updateWithConstraints(correctConstraints)

    def _updateThisNode(self) -> None:
        # Bone.kt L104-107
        self.headNode.updateThisNode()
        self.tailNode.updateThisNode()

    def getGlobalRotation(self) -> Quaternion:
        # Bone.kt L112
        return self.headNode.worldTransform.rotation

    def getLocalRotation(self) -> Quaternion:
        # Bone.kt L117
        return self.headNode.localTransform.rotation

    def setRotation(self, rotation: Quaternion) -> None:
        # Bone.kt L122-124: applies rotationOffset
        self.headNode.localTransform.rotation = rotation * self.rotationOffset

    def setRotationRaw(self, rotation: Quaternion) -> None:
        # Bone.kt L129-131: bypasses rotationOffset
        self.headNode.localTransform.rotation = rotation

    def getPosition(self) -> Vector3:
        # Bone.kt L136: global head position
        return self.headNode.worldTransform.translation

    def getTailPosition(self) -> Vector3:
        # Bone.kt L141: global tail position
        return self.tailNode.worldTransform.translation

    def setPosition(self, position: Vector3) -> None:
        # Bone.kt L148-151
        if self.parent is not None:
            raise ValueError("Cannot set the position of a child bone.")
        self.headNode.localTransform.translation = position

    @property
    def length(self) -> float:
        # Bone.kt L158-160
        return self.tailNode.localTransform.translation.len()

    @length.setter
    def length(self, value: float) -> None:
        # Bone.kt L162-164
        self.tailNode.localTransform.translation = Vector3(0.0, -float(value), 0.0)

    @property
    def localRotation(self) -> Quaternion:
        return self.headNode.localTransform.rotation

    @property
    def globalRotation(self) -> Quaternion:
        return self.headNode.worldTransform.rotation

    @property
    def headPosition(self) -> Vector3:
        return self.headNode.worldTransform.translation

    @property
    def tailPosition(self) -> Vector3:
        return self.tailNode.worldTransform.translation
