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

from shark_py.slimevr.math_quat import (
    Quaternion,
    Transform,
    Vector3,
    _mk_quat,
    _mk_v3,
)

if TYPE_CHECKING:
    from shark_py.slimevr.tracker import Tracker

_DEG_TO_RAD: float = math.pi / 180.0
_sqrt = math.sqrt
_sin = math.sin
_atan2 = math.atan2
_Q_ID = Quaternion.IDENTITY
_Q_NULL = Quaternion.NULL
_V3_NULL = Vector3.NULL
_V3_ONE = Vector3.ONE
_UPPER_CHEST_BP: int = 22  # BodyPart.UPPER_CHEST

_CTYPE_COMPLETE: int = 0
_CTYPE_TWIST_SWING: int = 1
_CTYPE_HINGE: int = 2
_CTYPE_LOOSE_HINGE: int = 3


def _update_node_world_transform(node: TransformNode) -> None:
    """Scalarized in-place TransformNode world transform update (zero temp allocs)."""
    lt = node.localTransform
    wt = node.worldTransform
    parent = node.parent
    if parent is None:
        wt.rotation = lt.rotation
        wt.translation = lt.translation
        wt.scale = lt.scale
        return

    pwt = parent.worldTransform
    ps = pwt.scale
    psx = ps.x
    psy = ps.y
    psz = ps.z
    ltrans = lt.translation
    if psx == 1.0 and psy == 1.0 and psz == 1.0:
        wt.scale = lt.scale
        tx = ltrans.x
        ty = ltrans.y
        tz = ltrans.z
    else:
        ls = lt.scale
        wt.scale = _mk_v3(ls.x * psx, ls.y * psy, ls.z * psz)
        tx = ltrans.x * psx
        ty = ltrans.y * psy
        tz = ltrans.z * psz

    pr = pwt.rotation
    pw = pr.w
    px = pr.x
    py = pr.y
    pz = pr.z
    pt = pwt.translation

    if node.localRotation:
        if pw == 1.0 and px == 0.0 and py == 0.0 and pz == 0.0:
            wt.rotation = lt.rotation
            if tx == 0.0 and ty == 0.0 and tz == 0.0:
                wt.translation = pt
            else:
                wt.translation = _mk_v3(tx + pt.x, ty + pt.y, tz + pt.z)
            return
        lr = lt.rotation
        lw = lr.w
        lx = lr.x
        ly = lr.y
        lz = lr.z
        wt.rotation = _mk_quat(
            pw * lw - px * lx - py * ly - pz * lz,
            px * lw + pw * lx - pz * ly + py * lz,
            py * lw + pz * lx + pw * ly - px * lz,
            pz * lw - py * lx + px * ly + pw * lz,
        )
    else:
        wt.rotation = lt.rotation

    if tx == 0.0 and ty == 0.0 and tz == 0.0:
        wt.translation = pt
        return

    lsq = pw * pw + px * px + py * py + pz * pz
    if lsq == 0.0:
        wt.translation = pt
        return

    if tx == 0.0 and tz == 0.0:
        s = ty / lsq
        wt.translation = _mk_v3(
            pt.x + 2.0 * (px * py - pw * pz) * s,
            pt.y + (pw * pw - px * px + py * py - pz * pz) * s,
            pt.z + 2.0 * (py * pz + pw * px) * s,
        )
        return

    inv_lsq = 1.0 / lsq
    rw = -px * tx - py * ty - pz * tz
    rx = pw * tx - pz * ty + py * tz
    ry = pz * tx + pw * ty - px * tz
    rz = -py * tx + px * ty + pw * tz
    wt.translation = _mk_v3(
        (rx * pw - rw * px + rz * py - ry * pz) * inv_lsq + pt.x,
        (ry * pw - rz * px - rw * py + rx * pz) * inv_lsq + pt.y,
        (rz * pw + ry * px - rx * py - rw * pz) * inv_lsq + pt.z,
    )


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
        # TransformNode.kt L25-33 (iterative pre-order traversal)
        stack = [self]
        while stack:
            node = stack.pop()
            _update_node_world_transform(node)
            children = node.children
            if children:
                for i in range(len(children) - 1, -1, -1):
                    stack.append(children[i])

    def updateThisNode(self) -> None:
        # TransformNode.kt L36-38
        _update_node_world_transform(self)

    def _updateWorldTransforms(self) -> None:
        # TransformNode.kt L41-50
        _update_node_world_transform(self)

    def depthFirstTraversal(self, visitor: Callable[[TransformNode], None]) -> None:
        # TransformNode.kt L52-57
        for node in self.children:
            node.depthFirstTraversal(visitor)
        visitor(self)

    def _combineWithParentGlobalRotation(self, parent: Transform) -> None:
        # TransformNode.kt L59-63
        ps = parent.scale
        wt = self.worldTransform
        if ps.x == 1.0 and ps.y == 1.0 and ps.z == 1.0:
            tx = wt.translation.x
            ty = wt.translation.y
            tz = wt.translation.z
        else:
            ws = wt.scale
            wt.scale = _mk_v3(ws.x * ps.x, ws.y * ps.y, ws.z * ps.z)
            tx = wt.translation.x * ps.x
            ty = wt.translation.y * ps.y
            tz = wt.translation.z * ps.z
        pt = parent.translation
        if tx == 0.0 and ty == 0.0 and tz == 0.0:
            wt.translation = pt
            return
        pr = parent.rotation
        pw = pr.w
        px = pr.x
        py = pr.y
        pz = pr.z
        lsq = pw * pw + px * px + py * py + pz * pz
        if lsq == 0.0:
            wt.translation = pt
            return
        inv_lsq = 1.0 / lsq
        rw = -px * tx - py * ty - pz * tz
        rx = pw * tx - pz * ty + py * tz
        ry = pz * tx + pw * ty - px * tz
        rz = -py * tx + px * ty + pw * tz
        wt.translation = _mk_v3(
            (rx * pw - rw * px + rz * py - ry * pz) * inv_lsq + pt.x,
            (ry * pw - rz * px - rw * py + rx * pz) * inv_lsq + pt.y,
            (rz * pw + ry * px - rx * py - rw * pz) * inv_lsq + pt.z,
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
    im_len = _sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
    return 2.0 * _atan2(im_len, abs(q.w))


def _kotlin_sign(val: float) -> float:
    """Matches kotlin.math.sign(Float): +1 if > 0, -1 if < 0, 0 if == 0."""
    if val > 0.0:
        return 1.0
    if val < 0.0:
        return -1.0
    return 0.0


def _decompose_neg_y_scalar(
    rw: float, rx: float, ry: float, rz: float
) -> tuple[float, float, float, float, float, float, float, float]:
    """Scalarized Constraint.decompose(q, Vector3.NEG_Y) -> (sw,sx,sy,sz, tw,tx,ty,tz)."""
    pm = _sqrt(rw * rw + ry * ry)
    py = (ry / pm) if pm != 0.0 else 0.0
    w_sq = 1.0 - py * py
    w_val = _sqrt(w_sq) if w_sq > 0.0 else 0.0
    tw0 = w_val if rw >= 0.0 else -w_val
    tm = _sqrt(tw0 * tw0 + py * py)
    if tm == 0.0:
        tw = 0.0
        ty = 0.0
        sw = sx = sy = sz = 0.0
        return sw, sx, sy, sz, tw, 0.0, ty, 0.0
    itm = 1.0 / tm
    tw = tw0 * itm
    ty = py * itm
    # twist.inv() = (tw, 0, -ty, 0) / (tw*tw + ty*ty)
    tlsq = tw * tw + ty * ty
    itw = tw / tlsq
    ity = -ty / tlsq
    # swing = unit(rotation * twist.inv())
    sw0 = rw * itw - ry * ity
    sx0 = rx * itw - rz * ity
    sy0 = ry * itw + rw * ity
    sz0 = rz * itw + rx * ity
    sm = _sqrt(sw0 * sw0 + sx0 * sx0 + sy0 * sy0 + sz0 * sz0)
    if sm == 0.0:
        return 0.0, 0.0, 0.0, 0.0, tw, 0.0, ty, 0.0
    ism = 1.0 / sm
    return sw0 * ism, sx0 * ism, sy0 * ism, sz0 * ism, tw, 0.0, ty, 0.0


def _decompose_neg_x_scalar(
    rw: float, rx: float, ry: float, rz: float
) -> tuple[float, float, float, float, float, float, float, float]:
    """Scalarized Constraint.decompose(q, Vector3.NEG_X) -> (sw,sx,sy,sz, tw,tx,ty,tz)."""
    pm = _sqrt(rw * rw + rx * rx)
    px = (rx / pm) if pm != 0.0 else 0.0
    w_sq = 1.0 - px * px
    w_val = _sqrt(w_sq) if w_sq > 0.0 else 0.0
    tw0 = w_val if rw >= 0.0 else -w_val
    tm = _sqrt(tw0 * tw0 + px * px)
    if tm == 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    itm = 1.0 / tm
    tw = tw0 * itm
    tx = px * itm
    tlsq = tw * tw + tx * tx
    itw = tw / tlsq
    itx = -tx / tlsq
    sw0 = rw * itw - rx * itx
    sx0 = rx * itw + rw * itx
    sy0 = ry * itw + rz * itx
    sz0 = rz * itw - ry * itx
    sm = _sqrt(sw0 * sw0 + sx0 * sx0 + sy0 * sy0 + sz0 * sz0)
    if sm == 0.0:
        return 0.0, 0.0, 0.0, 0.0, tw, tx, 0.0, 0.0
    ism = 1.0 / sm
    return sw0 * ism, sx0 * ism, sy0 * ism, sz0 * ism, tw, tx, 0.0, 0.0


def _constrain_angle_scalar(
    w: float, x: float, y: float, z: float, mag: float, mag_sq: float
) -> tuple[float, float, float, float]:
    v_lsq = x * x + y * y + z * z
    if v_lsq > mag_sq:
        vm = _sqrt(v_lsq)
        if vm == 0.0:
            x = y = z = 0.0
        else:
            s = mag / vm
            x *= s
            y *= s
            z *= s
        w_sq = 1.0 - mag_sq
        w_val = _sqrt(w_sq) if w_sq > 0.0 else 0.0
        w = w_val if w >= 0.0 else -w_val
    m = _sqrt(w * w + x * x + y * y + z * z)
    if m == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    im = 1.0 / m
    return w * im, x * im, y * im, z * im


def _constrain_range_neg_x_scalar(
    w: float,
    x: float,
    y: float,
    z: float,
    mag_min: float,
    mag_max: float,
    mag_sq_min: float,
    mag_sq_max: float,
) -> tuple[float, float, float, float]:
    v_lsq = x * x + y * y + z * z
    sign_w = 1.0 if w > 0.0 else (-1.0 if w < 0.0 else 0.0)
    rot_mag = -v_lsq if ((-x) * sign_w < 0.0) else v_lsq
    if rot_mag < mag_sq_min or rot_mag > mag_sq_max:
        dmin_a = abs(rot_mag - mag_sq_min)
        dmin_b = abs(rot_mag + mag_sq_min)
        dist_to_min = dmin_a if dmin_a < dmin_b else dmin_b
        dmax_a = abs(rot_mag - mag_sq_max)
        dmax_b = abs(rot_mag + mag_sq_max)
        dist_to_max = dmax_a if dmax_a < dmax_b else dmax_b
        if dist_to_min < dist_to_max:
            mag = mag_min
            mag_sq = abs(mag_sq_min)
        else:
            mag = mag_max
            mag_sq = abs(mag_sq_max)
        vm = _sqrt(v_lsq)
        if vm == 0.0:
            x = y = z = 0.0
        else:
            s = (-mag) / vm
            x *= s
            y *= s
            z *= s
        w_sq = 1.0 - mag_sq
        w = _sqrt(w_sq) if w_sq > 0.0 else 0.0
    m = _sqrt(w * w + x * x + y * y + z * z)
    if m == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    im = 1.0 / m
    return w * im, x * im, y * im, z * im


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
        "_ctype_id",
        "_constraintFunction",
        "_twistRad",
        "_swingRad",
        "_allowedDeviationRad",
        "_maxDeviationFromTrackerRad",
        "_swingMag",
        "_swingMagSq",
        "_swingMagSqSigned",
        "_twistMag",
        "_twistMagSq",
        "_twistMagSqSigned",
        "_devMag",
        "_devMagSq",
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
        if constraintType == ConstraintType.TWIST_SWING:
            self._ctype_id: int = _CTYPE_TWIST_SWING
        elif constraintType == ConstraintType.HINGE:
            self._ctype_id = _CTYPE_HINGE
        elif constraintType == ConstraintType.LOOSE_HINGE:
            self._ctype_id = _CTYPE_LOOSE_HINGE
        else:
            self._ctype_id = _CTYPE_COMPLETE
        self._constraintFunction = self._constraint_type_to_func(constraintType)
        twist_rad = float(twist) * _DEG_TO_RAD
        swing_rad = float(swing) * _DEG_TO_RAD
        dev_rad = float(allowedDeviation) * _DEG_TO_RAD
        self._twistRad: float = twist_rad
        self._swingRad: float = swing_rad
        self._allowedDeviationRad: float = dev_rad
        self._maxDeviationFromTrackerRad: float = float(maxDeviationFromTracker) * _DEG_TO_RAD
        sm = _sin(swing_rad * 0.5)
        tm = _sin(twist_rad * 0.5)
        dm = _sin(dev_rad * 0.5)
        self._swingMag: float = sm
        self._swingMagSq: float = sm * sm
        self._swingMagSqSigned: float = (sm * sm) if swing_rad >= 0.0 else -(sm * sm)
        self._twistMag: float = tm
        self._twistMagSq: float = tm * tm
        self._twistMagSqSigned: float = (tm * tm) if twist_rad >= 0.0 else -(tm * tm)
        self._devMag: float = dm
        self._devMagSq: float = dm * dm
        self.allowModifications: bool = True
        self.hasTrackerRotation: bool = False
        self.initialRotation: Quaternion = _Q_ID

    def applyConstraint(self, rotation: Quaternion, thisBone: Bone) -> Quaternion:
        # Constraint.kt L49-62 (scalarized, zero intermediate Quaternion/Vector3 allocs)
        ctype = self._ctype_id
        if ctype == _CTYPE_COMPLETE:
            return thisBone.headNode.worldTransform.rotation

        parent = thisBone.parent
        if parent is None:
            return rotation

        # Base frame: base = parent.globalRot * (parent.rotationOffset.inv() * thisBone.rotationOffset)
        pg = parent.headNode.worldTransform.rotation
        bw = pg.w
        bx = pg.x
        by = pg.y
        bz = pg.z
        pro = parent.rotationOffset
        bro = thisBone.rotationOffset
        if not (pro is _Q_ID and bro is _Q_ID):
            # local_rot_offset = pro.inv() * bro
            plsq = pro.w * pro.w + pro.x * pro.x + pro.y * pro.y + pro.z * pro.z
            if plsq == 0.0:
                ow = ox = oy = oz = 0.0
            else:
                piw = pro.w / plsq
                pix = -pro.x / plsq
                piy = -pro.y / plsq
                piz = -pro.z / plsq
                ow = piw * bro.w - pix * bro.x - piy * bro.y - piz * bro.z
                ox = pix * bro.w + piw * bro.x - piz * bro.y + piy * bro.z
                oy = piy * bro.w + piz * bro.x + piw * bro.y - pix * bro.z
                oz = piz * bro.w - piy * bro.x + pix * bro.y + piw * bro.z
            nbw = bw * ow - bx * ox - by * oy - bz * oz
            nbx = bx * ow + bw * ox - bz * oy + by * oz
            nby = by * ow + bz * ox + bw * oy - bx * oz
            nbz = bz * ow - by * ox + bx * oy + bw * oz
            bw, bx, by, bz = nbw, nbx, nby, nbz

        # local = base.inv() * rotation
        blsq = bw * bw + bx * bx + by * by + bz * bz
        if blsq == 0.0:
            lw = lx = ly = lz = 0.0
        else:
            ibw = bw / blsq
            ibx = -bx / blsq
            iby = -by / blsq
            ibz = -bz / blsq
            rw = rotation.w
            rx = rotation.x
            ry = rotation.y
            rz = rotation.z
            lw = ibw * rw - ibx * rx - iby * ry - ibz * rz
            lx = ibx * rw + ibw * rx - ibz * ry + iby * rz
            ly = iby * rw + ibz * rx + ibw * ry - ibx * rz
            lz = ibz * rw - iby * rx + ibx * ry + ibw * rz

        if ctype == _CTYPE_TWIST_SWING:
            # Inlined _decompose_neg_y_scalar + 2x _constrain_angle_scalar (zero helper call overhead)
            pm = _sqrt(lw * lw + ly * ly)
            py = (ly / pm) if pm != 0.0 else 0.0
            w_sq = 1.0 - py * py
            w_val = _sqrt(w_sq) if w_sq > 0.0 else 0.0
            tw0 = w_val if lw >= 0.0 else -w_val
            tm = _sqrt(tw0 * tw0 + py * py)
            if tm == 0.0:
                sw = sx = sy = sz = 0.0
                tw = ty = 0.0
            else:
                itm = 1.0 / tm
                tw = tw0 * itm
                ty = py * itm
                tlsq = tw * tw + ty * ty
                itw = tw / tlsq
                ity = -ty / tlsq
                sw0 = lw * itw - ly * ity
                sx0 = lx * itw - lz * ity
                sy0 = ly * itw + lw * ity
                sz0 = lz * itw + lx * ity
                sm = _sqrt(sw0 * sw0 + sx0 * sx0 + sy0 * sy0 + sz0 * sz0)
                if sm == 0.0:
                    sw = sx = sy = sz = 0.0
                else:
                    ism = 1.0 / sm
                    sw = sw0 * ism
                    sx = sx0 * ism
                    sy = sy0 * ism
                    sz = sz0 * ism
            # Constrain swing angle
            v_lsq = sx * sx + sy * sy + sz * sz
            smag_sq = self._swingMagSq
            if v_lsq > smag_sq:
                s = self._swingMag / _sqrt(v_lsq)
                sx *= s
                sy *= s
                sz *= s
                w_sq = 1.0 - smag_sq
                w_val = _sqrt(w_sq) if w_sq > 0.0 else 0.0
                sw = w_val if sw >= 0.0 else -w_val
                sm2 = _sqrt(sw * sw + sx * sx + sy * sy + sz * sz)
                if sm2 == 0.0:
                    sw = sx = sy = sz = 0.0
                else:
                    im = 1.0 / sm2
                    sw *= im
                    sx *= im
                    sy *= im
                    sz *= im
            # Constrain twist angle (tx=0, tz=0)
            ty_sq = ty * ty
            tmag_sq = self._twistMagSq
            if ty_sq > tmag_sq:
                ty = self._twistMag if ty > 0.0 else -self._twistMag
                w_sq = 1.0 - tmag_sq
                w_val = _sqrt(w_sq) if w_sq > 0.0 else 0.0
                tw = w_val if tw >= 0.0 else -w_val
                tm2 = _sqrt(tw * tw + ty * ty)
                if tm2 == 0.0:
                    tw = ty = 0.0
                else:
                    im = 1.0 / tm2
                    tw *= im
                    ty *= im
            # constrained = swing * (tw, 0, ty, 0)
            cw = sw * tw - sy * ty
            cx = sx * tw - sz * ty
            cy = sy * tw + sw * ty
            cz = sz * tw + sx * ty
        elif ctype == _CTYPE_LOOSE_HINGE:
            nw, nx, ny, nz, hw, hx, hy, hz = _decompose_neg_x_scalar(lw, lx, ly, lz)
            hw, hx, hy, hz = _constrain_range_neg_x_scalar(
                hw,
                hx,
                hy,
                hz,
                self._swingMag,
                self._twistMag,
                self._swingMagSqSigned,
                self._twistMagSqSigned,
            )
            nw, nx, ny, nz = _constrain_angle_scalar(nw, nx, ny, nz, self._devMag, self._devMagSq)
            cw = nw * hw - nx * hx - ny * hy - nz * hz
            cx = nx * hw + nw * hx - nz * hy + ny * hz
            cy = ny * hw + nz * hx + nw * hy - nx * hz
            cz = nz * hw - ny * hx + nx * hy + nw * hz
        else:  # _CTYPE_HINGE
            _, _, _, _, hw, hx, hy, hz = _decompose_neg_x_scalar(lw, lx, ly, lz)
            cw, cx, cy, cz = _constrain_range_neg_x_scalar(
                hw,
                hx,
                hy,
                hz,
                self._swingMag,
                self._twistMag,
                self._swingMagSqSigned,
                self._twistMagSqSigned,
            )

        # world = (base * constrained).unit()
        ww = bw * cw - bx * cx - by * cy - bz * cz
        wx = bx * cw + bw * cx - bz * cy + by * cz
        wy = by * cw + bz * cx + bw * cy - bx * cz
        wz = bz * cw - by * cx + bx * cy + bw * cz
        wm = _sqrt(ww * ww + wx * wx + wy * wy + wz * wz)
        if wm == 0.0:
            return _Q_NULL
        iwm = 1.0 / wm
        return _mk_quat(ww * iwm, wx * iwm, wy * iwm, wz * iwm)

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
        "_flat_tree",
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
        self.rotationOffset: Quaternion = _Q_ID
        self.attachedTracker: Optional[Tracker] = None
        self._flat_tree: Optional[
            list[
                tuple[
                    Bone,
                    TransformNode,
                    TransformNode,
                    Transform,
                    Transform,
                    Transform,
                    Transform,
                    Optional[Transform],
                ]
            ]
        ] = None

        # Bone.kt L22-24
        self.headNode.attachChild(self.tailNode)

    def _invalidate_flat_tree(self) -> None:
        cur: Optional[Bone] = self
        while cur is not None:
            cur._flat_tree = None
            cur = cur.parent

    def _get_flat_tree(
        self,
    ) -> list[
        tuple[
            Bone,
            TransformNode,
            TransformNode,
            Transform,
            Transform,
            Transform,
            Transform,
            Optional[Transform],
        ]
    ]:
        flat = self._flat_tree
        if flat is not None:
            return flat
        out: list[
            tuple[
                Bone,
                TransformNode,
                TransformNode,
                Transform,
                Transform,
                Transform,
                Transform,
                Optional[Transform],
            ]
        ] = []
        stack = [self]
        while stack:
            b = stack.pop()
            hn = b.headNode
            tn = b.tailNode
            hp = hn.parent
            out.append(
                (
                    b,
                    hn,
                    tn,
                    hn.localTransform,
                    hn.worldTransform,
                    tn.localTransform,
                    tn.worldTransform,
                    hp.worldTransform if hp is not None else None,
                )
            )
            ch = b.children
            if ch:
                for i in range(len(ch) - 1, -1, -1):
                    stack.append(ch[i])
        self._flat_tree = out
        return out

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
        bone._flat_tree = None
        self._invalidate_flat_tree()

    def detachWithChildren(self) -> None:
        # Bone.kt L42-55
        for child in self.children:
            child.parent = None
            child._flat_tree = None
        self.children.clear()
        old_parent = self.parent
        if old_parent is not None:
            try:
                old_parent.children.remove(self)
            except ValueError:
                pass
            old_parent._invalidate_flat_tree()
        self.parent = None
        self._flat_tree = None

        self.headNode.detachWithChildren()
        self.tailNode.detachWithChildren()
        self.headNode.attachChild(self.tailNode)

    def update(self) -> None:
        # Bone.kt L61-63 (flat pre-order traversal, inlined fast path)
        mk_v3 = _mk_v3
        for _b, hn, tn, hlt, hwt, tlt, twt, ptwt in self._get_flat_tree():
            if ptwt is None:
                hr = hlt.rotation
                ht = hlt.translation
                hwt.rotation = hr
                hwt.translation = ht
                hwt.scale = hlt.scale
            else:
                ps = ptwt.scale
                pr = ptwt.rotation
                hltr = hlt.translation
                if (
                    ps is _V3_ONE
                    and pr is _Q_ID
                    and hltr is _V3_NULL
                ) or (
                    ps.x == 1.0
                    and ps.y == 1.0
                    and ps.z == 1.0
                    and pr.w == 1.0
                    and pr.x == 0.0
                    and pr.y == 0.0
                    and pr.z == 0.0
                    and hltr.x == 0.0
                    and hltr.y == 0.0
                    and hltr.z == 0.0
                ):
                    hr = hlt.rotation
                    ht = ptwt.translation
                    hwt.rotation = hr
                    hwt.translation = ht
                    hwt.scale = hlt.scale
                else:
                    _update_node_world_transform(hn)
                    hr = hwt.rotation
                    ht = hwt.translation

            hs = hwt.scale
            tltr = tlt.translation
            if hs is _V3_ONE or (hs.x == 1.0 and hs.y == 1.0 and hs.z == 1.0):
                twt.rotation = tlt.rotation
                twt.scale = tlt.scale
                if tltr is _V3_NULL:
                    twt.translation = ht
                elif tltr.x == 0.0 and tltr.z == 0.0:
                    ty = tltr.y
                    if ty == 0.0:
                        twt.translation = ht
                    else:
                        pw = hr.w
                        px = hr.x
                        py = hr.y
                        pz = hr.z
                        lsq = pw * pw + px * px + py * py + pz * pz
                        if lsq == 0.0:
                            twt.translation = ht
                        else:
                            s = ty / lsq
                            twt.translation = mk_v3(
                                ht.x + 2.0 * (px * py - pw * pz) * s,
                                ht.y + (pw * pw - px * px + py * py - pz * pz) * s,
                                ht.z + 2.0 * (py * pz + pw * px) * s,
                            )
                else:
                    _update_node_world_transform(tn)
            else:
                _update_node_world_transform(tn)

    def updateWithConstraints(self, correctConstraints: bool = False) -> None:
        # Bone.kt L70-98 (flat pre-order traversal, scalarized constraints + inlined transforms)
        mk_v3 = _mk_v3
        for b, hn, tn, hlt, hwt, tlt, twt, ptwt in self._get_flat_tree():
            initial_rot = hwt.rotation
            c = b.rotationConstraint
            if c._ctype_id == _CTYPE_COMPLETE:
                new_rot = initial_rot
            else:
                new_rot = c.applyConstraint(initial_rot, b)
            hlt.rotation = new_rot

            if ptwt is None:
                hr = new_rot
                ht = hlt.translation
                hwt.rotation = hr
                hwt.translation = ht
                hwt.scale = hlt.scale
            else:
                ps = ptwt.scale
                pr = ptwt.rotation
                hltr = hlt.translation
                if (
                    ps is _V3_ONE
                    and pr is _Q_ID
                    and hltr is _V3_NULL
                ) or (
                    ps.x == 1.0
                    and ps.y == 1.0
                    and ps.z == 1.0
                    and pr.w == 1.0
                    and pr.x == 0.0
                    and pr.y == 0.0
                    and pr.z == 0.0
                    and hltr.x == 0.0
                    and hltr.y == 0.0
                    and hltr.z == 0.0
                ):
                    hr = new_rot
                    ht = ptwt.translation
                    hwt.rotation = hr
                    hwt.translation = ht
                    hwt.scale = hlt.scale
                else:
                    _update_node_world_transform(hn)
                    hr = hwt.rotation
                    ht = hwt.translation

            hs = hwt.scale
            tltr = tlt.translation
            if hs is _V3_ONE or (hs.x == 1.0 and hs.y == 1.0 and hs.z == 1.0):
                twt.rotation = tlt.rotation
                twt.scale = tlt.scale
                if tltr is _V3_NULL:
                    twt.translation = ht
                elif tltr.x == 0.0 and tltr.z == 0.0:
                    ty = tltr.y
                    if ty == 0.0:
                        twt.translation = ht
                    else:
                        pw = hr.w
                        px = hr.x
                        py = hr.y
                        pz = hr.z
                        lsq = pw * pw + px * px + py * py + pz * pz
                        if lsq == 0.0:
                            twt.translation = ht
                        else:
                            s = ty / lsq
                            twt.translation = mk_v3(
                                ht.x + 2.0 * (px * py - pw * pz) * s,
                                ht.y + (pw * pw - px * px + py * py - pz * pz) * s,
                                ht.z + 2.0 * (py * pz + pw * px) * s,
                            )
                else:
                    _update_node_world_transform(tn)
            else:
                _update_node_world_transform(tn)

            if correctConstraints:
                ct = c._ctype_id
                if (
                    ct != _CTYPE_HINGE
                    and ct != _CTYPE_LOOSE_HINGE
                    and b.boneType.bodyPart != _UPPER_CHEST_BP
                ):
                    delta_rot = new_rot * initial_rot.inv()
                    if _quat_angle_r(delta_rot) > Constraint.ANGLE_THRESHOLD:
                        attached_impact = (
                            b.attachedTracker.filteringHandler.getFilteringImpact()
                            if b.attachedTracker is not None
                            else 1.0
                        )
                        parent_impact = (
                            b.parent.attachedTracker.filteringHandler.getFilteringImpact()
                            if (b.parent is not None and b.parent.attachedTracker is not None)
                            else 0.0
                        )
                        if (
                            attached_impact < Constraint.FILTER_IMPACT_THRESHOLD
                            and parent_impact < Constraint.FILTER_IMPACT_THRESHOLD
                            and b.attachedTracker is not None
                        ):
                            b.attachedTracker.resetsHandler.updateConstraintFix(delta_rot)

    def _updateThisNode(self) -> None:
        # Bone.kt L104-107
        _update_node_world_transform(self.headNode)
        _update_node_world_transform(self.tailNode)

    def getGlobalRotation(self) -> Quaternion:
        # Bone.kt L112
        return self.headNode.worldTransform.rotation

    def getLocalRotation(self) -> Quaternion:
        # Bone.kt L117
        return self.headNode.localTransform.rotation

    def setRotation(self, rotation: Quaternion) -> None:
        # Bone.kt L122-124: applies rotationOffset
        ro = self.rotationOffset
        if ro is _Q_ID or (ro.w == 1.0 and ro.x == 0.0 and ro.y == 0.0 and ro.z == 0.0):
            self.headNode.localTransform.rotation = rotation
        else:
            rw = rotation.w
            rx = rotation.x
            ry = rotation.y
            rz = rotation.z
            ow = ro.w
            ox = ro.x
            oy = ro.y
            oz = ro.z
            self.headNode.localTransform.rotation = _mk_quat(
                rw * ow - rx * ox - ry * oy - rz * oz,
                rx * ow + rw * ox - rz * oy + ry * oz,
                ry * ow + rz * ox + rw * oy - rx * oz,
                rz * ow - ry * ox + rx * oy + rw * oz,
            )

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
        t = self.tailNode.localTransform.translation
        if t.x == 0.0 and t.z == 0.0:
            return abs(t.y)
        return _sqrt(t.x * t.x + t.y * t.y + t.z * t.z)

    @length.setter
    def length(self, value: float) -> None:
        # Bone.kt L162-164
        self.tailNode.localTransform.translation = _mk_v3(0.0, -float(value), 0.0)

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
