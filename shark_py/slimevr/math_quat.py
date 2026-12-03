"""1-to-1 Python mirror of vendored SlimeVR ``io.github.axisangles.ktmath``.

Mirrors every sign, formula, threshold, and Euler order from:
- ``Vector3.kt``
- ``EulerAngles.kt``
- ``Matrix3.kt``
- ``Quaternion.kt``
- ``Transform.kt``

All scalar math uses Python ``float`` (IEEE-754 float64) for speed without
scalar boxing overhead; ``f32()`` is provided when explicit Float32 rounding
is needed. Vectorized batch helpers operate on NumPy ``float64`` arrays with
quaternion layout ``[w, x, y, z]`` matching ``Quaternion.to_numpy()``.
"""
from __future__ import annotations

import math
import struct
from enum import Enum
from typing import Iterator, Sequence, overload

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Float helpers matching ktmath
# ---------------------------------------------------------------------------

EPSILON: float = 1e-6
FLOAT_EPSILON: float = 1.1920928955078125e-7
ETA_HALF_PI: float = 1.5707964  # Matrix3.kt:342 Float32 pi/2 sentinel
HALF_PI: float = math.pi * 0.5
TWO_PI: float = math.pi * 2.0
DEG_TO_RAD: float = math.pi / 180.0
RAD_TO_DEG: float = 180.0 / math.pi

_obj_new = object.__new__
_sqrt = math.sqrt
_atan2 = math.atan2
_sin = math.sin
_cos = math.cos
_exp = math.exp
_log = math.log
_UNSET = object()
_F32_STRUCT = struct.Struct("<f")
_f32_pack = _F32_STRUCT.pack
_f32_unpack = _F32_STRUCT.unpack


def f32(value: float) -> float:
    """Round a Python float to IEEE-754 single precision (Float32)."""
    try:
        return _f32_unpack(_f32_pack(value))[0]
    except OverflowError:
        return float(np.float32(value))


def is_finite(value: float) -> bool:
    """Return True iff ``value`` is finite (neither NaN nor +/-Inf)."""
    return math.isfinite(value)


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` to ``[lo, hi]``."""
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


# ---------------------------------------------------------------------------
# Vector3 (mirror of io.github.axisangles.ktmath.Vector3)
# ---------------------------------------------------------------------------


class Vector3:
    """Immutable 3D vector mirroring ``ktmath.Vector3``."""

    __slots__ = ("x", "y", "z")

    NULL: Vector3
    ZERO: Vector3
    POS_X: Vector3
    NEG_X: Vector3
    POS_Y: Vector3
    NEG_Y: Vector3
    POS_Z: Vector3
    NEG_Z: Vector3
    ONE: Vector3

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        _v3_x_set(self, x if type(x) is float else float(x))
        _v3_y_set(self, y if type(y) is float else float(y))
        _v3_z_set(self, z if type(z) is float else float(z))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Vector3 is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Vector3 is immutable")

    def __iter__(self) -> Iterator[float]:
        yield self.x
        yield self.y
        yield self.z

    def __repr__(self) -> str:
        return f"Vector3({self.x!r}, {self.y!r}, {self.z!r})"

    def __eq__(self, other: object) -> bool:
        if type(other) is not Vector3 and not isinstance(other, Vector3):
            return NotImplemented
        return self.x == other.x and self.y == other.y and self.z == other.z

    def __hash__(self) -> int:
        return hash((self.x, self.y, self.z))

    def __neg__(self) -> Vector3:
        return _mk_v3(-self.x, -self.y, -self.z)

    def __pos__(self) -> Vector3:
        return self

    def __add__(self, other: Vector3) -> Vector3:
        if type(other) is Vector3 or isinstance(other, Vector3):
            return _mk_v3(self.x + other.x, self.y + other.y, self.z + other.z)
        return NotImplemented

    def __sub__(self, other: Vector3) -> Vector3:
        if type(other) is Vector3 or isinstance(other, Vector3):
            return _mk_v3(self.x - other.x, self.y - other.y, self.z - other.z)
        return NotImplemented

    def __mul__(self, scalar: float) -> Vector3:
        t = type(scalar)
        if t is float:
            return _mk_v3(self.x * scalar, self.y * scalar, self.z * scalar)
        if t is int or isinstance(scalar, (int, float, np.floating, np.integer)):
            s = float(scalar)
            return _mk_v3(self.x * s, self.y * s, self.z * s)
        return NotImplemented

    def __rmul__(self, scalar: float) -> Vector3:
        t = type(scalar)
        if t is float:
            return _mk_v3(self.x * scalar, self.y * scalar, self.z * scalar)
        if t is int or isinstance(scalar, (int, float, np.floating, np.integer)):
            s = float(scalar)
            return _mk_v3(self.x * s, self.y * s, self.z * s)
        return NotImplemented

    def __truediv__(self, scalar: float) -> Vector3:
        t = type(scalar)
        if t is float:
            return _mk_v3(self.x / scalar, self.y / scalar, self.z / scalar)
        if t is int or isinstance(scalar, (int, float, np.floating, np.integer)):
            s = float(scalar)
            return _mk_v3(self.x / s, self.y / s, self.z / s)
        return NotImplemented

    def dot(self, other: Vector3) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vector3) -> Vector3:
        return _mk_v3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def hadamard(self, other: Vector3) -> Vector3:
        return _mk_v3(self.x * other.x, self.y * other.y, self.z * other.z)

    def lenSq(self) -> float:
        x = self.x
        y = self.y
        z = self.z
        return x * x + y * y + z * z

    def len(self) -> float:
        x = self.x
        y = self.y
        z = self.z
        return _sqrt(x * x + y * y + z * z)

    def unit(self) -> Vector3:
        x = self.x
        y = self.y
        z = self.z
        m = _sqrt(x * x + y * y + z * z)
        if m == 0.0:
            return Vector3.NULL
        return _mk_v3(x / m, y / m, z / m)

    def lerp(self, other: Vector3, t: float) -> Vector3:
        tf = t if type(t) is float else float(t)
        om = 1.0 - tf
        return _mk_v3(
            om * self.x + tf * other.x,
            om * self.y + tf * other.y,
            om * self.z + tf * other.z,
        )

    def angleTo(self, other: Vector3) -> float:
        cx = self.y * other.z - self.z * other.y
        cy = self.z * other.x - self.x * other.z
        cz = self.x * other.y - self.y * other.x
        return _atan2(_sqrt(cx * cx + cy * cy + cz * cz), self.x * other.x + self.y * other.y + self.z * other.z)

    def isNear(self, other: Vector3, maxError: float = EPSILON) -> bool:
        return (
            abs(self.x - other.x) <= maxError
            and abs(self.y - other.y) <= maxError
            and abs(self.z - other.z) <= maxError
        )

    def withX(self, x: float) -> Vector3:
        return _mk_v3(x if type(x) is float else float(x), self.y, self.z)

    def withY(self, y: float) -> Vector3:
        return _mk_v3(self.x, y if type(y) is float else float(y), self.z)

    def withZ(self, z: float) -> Vector3:
        return _mk_v3(self.x, self.y, z if type(z) is float else float(z))

    def to_numpy(self) -> np.ndarray:
        return np.array((self.x, self.y, self.z), dtype=np.float64)

    @classmethod
    def from_numpy(cls, arr: np.ndarray | Sequence[float]) -> Vector3:
        a = np.asarray(arr, dtype=np.float64).ravel()
        if a.size < 3:
            raise ValueError(f"Expected >= 3 elements for Vector3, got {a.size}")
        return cls(float(a[0]), float(a[1]), float(a[2]))

    # Snake-case aliases for Pythonic callers
    len_sq = lenSq
    angle_to = angleTo
    is_near = isNear
    with_x = withX
    with_y = withY
    with_z = withZ


_v3_x_set = Vector3.x.__set__
_v3_y_set = Vector3.y.__set__
_v3_z_set = Vector3.z.__set__


def _mk_v3(x: float, y: float, z: float) -> Vector3:
    v = _obj_new(Vector3)
    _v3_x_set(v, x)
    _v3_y_set(v, y)
    _v3_z_set(v, z)
    return v


Vector3.NULL = _mk_v3(0.0, 0.0, 0.0)
Vector3.ZERO = Vector3.NULL
Vector3.POS_X = _mk_v3(1.0, 0.0, 0.0)
Vector3.NEG_X = _mk_v3(-1.0, 0.0, 0.0)
Vector3.POS_Y = _mk_v3(0.0, 1.0, 0.0)
Vector3.NEG_Y = _mk_v3(0.0, -1.0, 0.0)
Vector3.POS_Z = _mk_v3(0.0, 0.0, 1.0)
Vector3.NEG_Z = _mk_v3(0.0, 0.0, -1.0)
Vector3.ONE = _mk_v3(1.0, 1.0, 1.0)


# ---------------------------------------------------------------------------
# EulerOrder & EulerAngles (mirror of io.github.axisangles.ktmath.EulerAngles)
# ---------------------------------------------------------------------------


class EulerOrder(Enum):
    """Intrinsic A-B-C Euler angle rotation orders mirroring ``ktmath.EulerOrder``."""

    XYZ = "XYZ"
    YZX = "YZX"
    ZXY = "ZXY"
    ZYX = "ZYX"
    YXZ = "YXZ"
    XZY = "XZY"


class EulerAngles:
    """Immutable intrinsic Euler angles mirroring ``ktmath.EulerAngles``."""

    __slots__ = ("order", "x", "y", "z")

    def __init__(self, order: EulerOrder, x: float, y: float, z: float) -> None:
        if not isinstance(order, EulerOrder):
            raise TypeError(f"Expected EulerOrder, got {type(order)!r}")
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "x", float(x))
        object.__setattr__(self, "y", float(y))
        object.__setattr__(self, "z", float(z))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("EulerAngles is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("EulerAngles is immutable")

    def __iter__(self) -> Iterator[object]:
        yield self.order
        yield self.x
        yield self.y
        yield self.z

    def __repr__(self) -> str:
        return f"EulerAngles({self.order}, {self.x!r}, {self.y!r}, {self.z!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EulerAngles):
            return NotImplemented
        return (
            self.order == other.order
            and self.x == other.x
            and self.y == other.y
            and self.z == other.z
        )

    def __hash__(self) -> int:
        return hash((self.order, self.x, self.y, self.z))

    def toQuaternion(self) -> Quaternion:
        """Exact mirror of ``EulerAngles.kt:23-74``."""
        cX = math.cos(self.x * 0.5)
        cY = math.cos(self.y * 0.5)
        cZ = math.cos(self.z * 0.5)
        sX = math.sin(self.x * 0.5)
        sY = math.sin(self.y * 0.5)
        sZ = math.sin(self.z * 0.5)

        order = self.order
        if order is EulerOrder.XYZ:
            return Quaternion(
                cX * cY * cZ - sX * sY * sZ,
                cY * cZ * sX + cX * sY * sZ,
                cX * cZ * sY - cY * sX * sZ,
                cZ * sX * sY + cX * cY * sZ,
            )
        if order is EulerOrder.YZX:
            return Quaternion(
                cX * cY * cZ - sX * sY * sZ,
                cY * cZ * sX + cX * sY * sZ,
                cX * cZ * sY + cY * sX * sZ,
                cX * cY * sZ - cZ * sX * sY,
            )
        if order is EulerOrder.ZXY:
            return Quaternion(
                cX * cY * cZ - sX * sY * sZ,
                cY * cZ * sX - cX * sY * sZ,
                cX * cZ * sY + cY * sX * sZ,
                cZ * sX * sY + cX * cY * sZ,
            )
        if order is EulerOrder.ZYX:
            return Quaternion(
                cX * cY * cZ + sX * sY * sZ,
                cY * cZ * sX - cX * sY * sZ,
                cX * cZ * sY + cY * sX * sZ,
                cX * cY * sZ - cZ * sX * sY,
            )
        if order is EulerOrder.YXZ:
            return Quaternion(
                cX * cY * cZ + sX * sY * sZ,
                cY * cZ * sX + cX * sY * sZ,
                cX * cZ * sY - cY * sX * sZ,
                cX * cY * sZ - cZ * sX * sY,
            )
        if order is EulerOrder.XZY:
            return Quaternion(
                cX * cY * cZ + sX * sY * sZ,
                cY * cZ * sX - cX * sY * sZ,
                cX * cZ * sY - cY * sX * sZ,
                cZ * sX * sY + cX * cY * sZ,
            )
        raise ValueError(f"Unsupported EulerOrder: {order!r}")

    def toMatrix(self) -> Matrix3:
        """Exact mirror of ``EulerAngles.kt:83-124``."""
        cX = math.cos(self.x)
        cY = math.cos(self.y)
        cZ = math.cos(self.z)
        sX = math.sin(self.x)
        sY = math.sin(self.y)
        sZ = math.sin(self.z)

        order = self.order
        if order is EulerOrder.XYZ:
            return Matrix3(
                cY * cZ, -cY * sZ, sY,
                cZ * sX * sY + cX * sZ, cX * cZ - sX * sY * sZ, -cY * sX,
                sX * sZ - cX * cZ * sY, cZ * sX + cX * sY * sZ, cX * cY,
            )
        if order is EulerOrder.YZX:
            return Matrix3(
                cY * cZ, sX * sY - cX * cY * sZ, cX * sY + cY * sX * sZ,
                sZ, cX * cZ, -cZ * sX,
                -cZ * sY, cY * sX + cX * sY * sZ, cX * cY - sX * sY * sZ,
            )
        if order is EulerOrder.ZXY:
            return Matrix3(
                cY * cZ - sX * sY * sZ, -cX * sZ, cZ * sY + cY * sX * sZ,
                cZ * sX * sY + cY * sZ, cX * cZ, sY * sZ - cY * cZ * sX,
                -cX * sY, sX, cX * cY,
            )
        if order is EulerOrder.ZYX:
            return Matrix3(
                cY * cZ, cZ * sX * sY - cX * sZ, cX * cZ * sY + sX * sZ,
                cY * sZ, cX * cZ + sX * sY * sZ, cX * sY * sZ - cZ * sX,
                -sY, cY * sX, cX * cY,
            )
        if order is EulerOrder.YXZ:
            return Matrix3(
                cY * cZ + sX * sY * sZ, cZ * sX * sY - cY * sZ, cX * sY,
                cX * sZ, cX * cZ, -sX,
                cY * sX * sZ - cZ * sY, cY * cZ * sX + sY * sZ, cX * cY,
            )
        if order is EulerOrder.XZY:
            return Matrix3(
                cY * cZ, -sZ, cZ * sY,
                sX * sY + cX * cY * sZ, cX * cZ, cX * sY * sZ - cY * sX,
                cY * sX * sZ - cX * sY, cZ * sX, cX * cY + sX * sY * sZ,
            )
        raise ValueError(f"Unsupported EulerOrder: {order!r}")

    to_quaternion = toQuaternion
    to_matrix = toMatrix


# ---------------------------------------------------------------------------
# Matrix3 (mirror of io.github.axisangles.ktmath.Matrix3)
# ---------------------------------------------------------------------------


class Matrix3:
    """Immutable 3x3 matrix mirroring ``ktmath.Matrix3``.

    Exact ``Matrix3.kt:11-15`` element layout (row-major positional order):
    - Row 0 (``xRow``): ``(xx, yx, zx)``
    - Row 1 (``yRow``): ``(xy, yy, zy)``
    - Row 2 (``zRow``): ``(xz, yz, zz)``
    - Column 0 (``x``): ``(xx, xy, xz)``
    - Column 1 (``y``): ``(yx, yy, yz)``
    - Column 2 (``z``): ``(zx, zy, zz)``
    """

    __slots__ = ("xx", "yx", "zx", "xy", "yy", "zy", "xz", "yz", "zz")

    NULL: Matrix3
    IDENTITY: Matrix3

    @overload
    def __init__(
        self,
        xx: float, yx: float, zx: float,
        xy: float, yy: float, zy: float,
        xz: float, yz: float, zz: float,
    ) -> None: ...

    @overload
    def __init__(self, x: Vector3, y: Vector3, z: Vector3) -> None: ...

    def __init__(self, *args: object) -> None:
        if len(args) == 9:
            xx, yx, zx, xy, yy, zy, xz, yz, zz = args
            object.__setattr__(self, "xx", float(xx))  # type: ignore[arg-type]
            object.__setattr__(self, "yx", float(yx))  # type: ignore[arg-type]
            object.__setattr__(self, "zx", float(zx))  # type: ignore[arg-type]
            object.__setattr__(self, "xy", float(xy))  # type: ignore[arg-type]
            object.__setattr__(self, "yy", float(yy))  # type: ignore[arg-type]
            object.__setattr__(self, "zy", float(zy))  # type: ignore[arg-type]
            object.__setattr__(self, "xz", float(xz))  # type: ignore[arg-type]
            object.__setattr__(self, "yz", float(yz))  # type: ignore[arg-type]
            object.__setattr__(self, "zz", float(zz))  # type: ignore[arg-type]
        elif (
            len(args) == 3
            and isinstance(args[0], Vector3)
            and isinstance(args[1], Vector3)
            and isinstance(args[2], Vector3)
        ):
            cx, cy, cz = args
            object.__setattr__(self, "xx", cx.x)
            object.__setattr__(self, "yx", cy.x)
            object.__setattr__(self, "zx", cz.x)
            object.__setattr__(self, "xy", cx.y)
            object.__setattr__(self, "yy", cy.y)
            object.__setattr__(self, "zy", cz.y)
            object.__setattr__(self, "xz", cx.z)
            object.__setattr__(self, "yz", cy.z)
            object.__setattr__(self, "zz", cz.z)
        else:
            raise TypeError(
                "Matrix3 expects 9 floats (xx, yx, zx, xy, yy, zy, xz, yz, zz) "
                "or 3 column Vector3 arguments (x, y, z)"
            )

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Matrix3 is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Matrix3 is immutable")

    @property
    def x(self) -> Vector3:
        """Column 0: ``Vector3(xx, xy, xz)`` (``Matrix3.kt:39``)."""
        return Vector3(self.xx, self.xy, self.xz)

    @property
    def y(self) -> Vector3:
        """Column 1: ``Vector3(yx, yy, yz)`` (``Matrix3.kt:40``)."""
        return Vector3(self.yx, self.yy, self.yz)

    @property
    def z(self) -> Vector3:
        """Column 2: ``Vector3(zx, zy, zz)`` (``Matrix3.kt:41``)."""
        return Vector3(self.zx, self.zy, self.zz)

    @property
    def xRow(self) -> Vector3:
        """Row 0: ``Vector3(xx, yx, zx)`` (``Matrix3.kt:44``)."""
        return Vector3(self.xx, self.yx, self.zx)

    @property
    def yRow(self) -> Vector3:
        """Row 1: ``Vector3(xy, yy, zy)`` (``Matrix3.kt:45``)."""
        return Vector3(self.xy, self.yy, self.zy)

    @property
    def zRow(self) -> Vector3:
        """Row 2: ``Vector3(xz, yz, zz)`` (``Matrix3.kt:46``)."""
        return Vector3(self.xz, self.yz, self.zz)

    x_row = xRow
    y_row = yRow
    z_row = zRow

    def __iter__(self) -> Iterator[float]:
        yield self.xx
        yield self.yx
        yield self.zx
        yield self.xy
        yield self.yy
        yield self.zy
        yield self.xz
        yield self.yz
        yield self.zz

    def __repr__(self) -> str:
        return (
            f"Matrix3({self.xx!r}, {self.yx!r}, {self.zx!r}, "
            f"{self.xy!r}, {self.yy!r}, {self.zy!r}, "
            f"{self.xz!r}, {self.yz!r}, {self.zz!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Matrix3):
            return NotImplemented
        return (
            self.xx == other.xx and self.yx == other.yx and self.zx == other.zx
            and self.xy == other.xy and self.yy == other.yy and self.zy == other.zy
            and self.xz == other.xz and self.yz == other.yz and self.zz == other.zz
        )

    def __hash__(self) -> int:
        return hash((
            self.xx, self.yx, self.zx,
            self.xy, self.yy, self.zy,
            self.xz, self.yz, self.zz,
        ))

    def __neg__(self) -> Matrix3:
        return Matrix3(
            -self.xx, -self.yx, -self.zx,
            -self.xy, -self.yy, -self.zy,
            -self.xz, -self.yz, -self.zz,
        )

    def __add__(self, other: Matrix3) -> Matrix3:
        if not isinstance(other, Matrix3):
            return NotImplemented
        return Matrix3(
            self.xx + other.xx, self.yx + other.yx, self.zx + other.zx,
            self.xy + other.xy, self.yy + other.yy, self.zy + other.zy,
            self.xz + other.xz, self.yz + other.yz, self.zz + other.zz,
        )

    def __sub__(self, other: Matrix3) -> Matrix3:
        if not isinstance(other, Matrix3):
            return NotImplemented
        return Matrix3(
            self.xx - other.xx, self.yx - other.yx, self.zx - other.zx,
            self.xy - other.xy, self.yy - other.yy, self.zy - other.zy,
            self.xz - other.xz, self.yz - other.yz, self.zz - other.zz,
        )

    @overload
    def __mul__(self, other: Vector3) -> Vector3: ...

    @overload
    def __mul__(self, other: Matrix3) -> Matrix3: ...

    @overload
    def __mul__(self, other: float) -> Matrix3: ...

    def __mul__(self, other: object) -> object:
        if isinstance(other, Vector3):
            return Vector3(
                self.xx * other.x + self.yx * other.y + self.zx * other.z,
                self.xy * other.x + self.yy * other.y + self.zy * other.z,
                self.xz * other.x + self.yz * other.y + self.zz * other.z,
            )
        if isinstance(other, Matrix3):
            return Matrix3(
                self.xx * other.xx + self.yx * other.xy + self.zx * other.xz,
                self.xx * other.yx + self.yx * other.yy + self.zx * other.yz,
                self.xx * other.zx + self.yx * other.zy + self.zx * other.zz,
                self.xy * other.xx + self.yy * other.xy + self.zy * other.xz,
                self.xy * other.yx + self.yy * other.yy + self.zy * other.yz,
                self.xy * other.zx + self.yy * other.zy + self.zy * other.zz,
                self.xz * other.xx + self.yz * other.xy + self.zz * other.xz,
                self.xz * other.yx + self.yz * other.yy + self.zz * other.yz,
                self.xz * other.zx + self.yz * other.zy + self.zz * other.zz,
            )
        if isinstance(other, (int, float, np.floating, np.integer)):
            s = float(other)
            return Matrix3(
                self.xx * s, self.yx * s, self.zx * s,
                self.xy * s, self.yy * s, self.zy * s,
                self.xz * s, self.yz * s, self.zz * s,
            )
        return NotImplemented

    def __rmul__(self, scalar: float) -> Matrix3:
        if isinstance(scalar, (int, float, np.floating, np.integer)):
            s = float(scalar)
            return Matrix3(
                self.xx * s, self.yx * s, self.zx * s,
                self.xy * s, self.yy * s, self.zy * s,
                self.xz * s, self.yz * s, self.zz * s,
            )
        return NotImplemented

    def __truediv__(self, other: object) -> Matrix3:
        if isinstance(other, (int, float, np.floating, np.integer)):
            return self * (1.0 / float(other))
        if isinstance(other, Matrix3):
            return self * other.inv()
        return NotImplemented

    def __rtruediv__(self, scalar: float) -> Matrix3:
        if isinstance(scalar, (int, float, np.floating, np.integer)):
            return self.inv() * float(scalar)
        return NotImplemented

    def normSq(self) -> float:
        return (
            self.xx * self.xx + self.yx * self.yx + self.zx * self.zx
            + self.xy * self.xy + self.yy * self.yy + self.zy * self.zy
            + self.xz * self.xz + self.yz * self.yz + self.zz * self.zz
        )

    def norm(self) -> float:
        return math.sqrt(self.normSq())

    def det(self) -> float:
        return (
            (self.xz * self.yx - self.xx * self.yz) * self.zy
            + (self.xx * self.yy - self.xy * self.yx) * self.zz
            + (self.xy * self.yz - self.xz * self.yy) * self.zx
        )

    def trace(self) -> float:
        return self.xx + self.yy + self.zz

    def transpose(self) -> Matrix3:
        return Matrix3(
            self.xx, self.xy, self.xz,
            self.yx, self.yy, self.yz,
            self.zx, self.zy, self.zz,
        )

    def inv(self) -> Matrix3:
        d = self.det()
        return Matrix3(
            (self.yy * self.zz - self.yz * self.zy) / d,
            (self.yz * self.zx - self.yx * self.zz) / d,
            (self.yx * self.zy - self.yy * self.zx) / d,
            (self.xz * self.zy - self.xy * self.zz) / d,
            (self.xx * self.zz - self.xz * self.zx) / d,
            (self.xy * self.zx - self.xx * self.zy) / d,
            (self.xy * self.yz - self.xz * self.yy) / d,
            (self.xz * self.yx - self.xx * self.yz) / d,
            (self.xx * self.yy - self.xy * self.yx) / d,
        )

    def invTranspose(self) -> Matrix3:
        d = self.det()
        return Matrix3(
            (self.yy * self.zz - self.yz * self.zy) / d,
            (self.xz * self.zy - self.xy * self.zz) / d,
            (self.xy * self.yz - self.xz * self.yy) / d,
            (self.yz * self.zx - self.yx * self.zz) / d,
            (self.xx * self.zz - self.xz * self.zx) / d,
            (self.xz * self.yx - self.xx * self.yz) / d,
            (self.yx * self.zy - self.yy * self.zx) / d,
            (self.xy * self.zx - self.xx * self.zy) / d,
            (self.xx * self.yy - self.xy * self.yx) / d,
        )

    def orthonormalize(self) -> Matrix3:
        """Exact mirror of ``Matrix3.kt:199-218`` polar iteration."""
        if self.det() <= 0.0:
            raise ValueError(
                "Attempt to convert non-positive determinant matrix to rotation matrix"
            )
        cur_mat = self
        cur_det = math.inf
        for _ in range(100):
            new_mat = (cur_mat + cur_mat.invTranspose()) / 2.0
            new_det = abs(new_mat.det())
            if new_det >= cur_det:
                return cur_mat
            if new_det <= 1.0000001:
                return new_mat
            cur_mat = new_mat
            cur_det = new_det
        return cur_mat

    def lerp(self, other: Matrix3, t: float) -> Matrix3:
        tf = float(t)
        return (1.0 - tf) * self + tf * other

    def toQuaternionAssumingOrthonormal(self) -> Quaternion:
        """Exact mirror of ``Matrix3.kt:251-261``."""
        xx, yx, zx = self.xx, self.yx, self.zx
        xy, yy, zy = self.xy, self.yy, self.zy
        xz, yz, zz = self.xz, self.yz, self.zz
        if yy > -zz and zz > -xx and xx > -yy:
            return Quaternion(1.0 + xx + yy + zz, yz - zy, zx - xz, xy - yx).unit()
        if xx > yy and xx > zz:
            return Quaternion(yz - zy, 1.0 + xx - yy - zz, xy + yx, xz + zx).unit()
        if yy > zz:
            return Quaternion(zx - xz, xy + yx, 1.0 - xx + yy - zz, yz + zy).unit()
        return Quaternion(xy - yx, xz + zx, yz + zy, 1.0 - xx - yy + zz).unit()

    def toQuaternion(self) -> Quaternion:
        return self.orthonormalize().toQuaternionAssumingOrthonormal()

    def toEulerAnglesAssumingOrthonormal(self, order: EulerOrder) -> EulerAngles:
        """Exact mirror of ``Matrix3.kt:341-454``."""
        xx, yx, zx = self.xx, self.yx, self.zx
        xy, yy, zy = self.xy, self.yy, self.zy
        xz, yz, zz = self.xz, self.yz, self.zz
        eta = ETA_HALF_PI

        if order is EulerOrder.XYZ:
            kc = math.sqrt(zy * zy + zz * zz)
            if kc < 1e-7:
                return EulerAngles(
                    EulerOrder.XYZ,
                    math.atan2(yz, yy),
                    math.copysign(eta, zx),
                    0.0,
                )
            return EulerAngles(
                EulerOrder.XYZ,
                math.atan2(-zy, zz),
                math.atan2(zx, kc),
                math.atan2(xy * zz - xz * zy, yy * zz - yz * zy),
            )

        if order is EulerOrder.YZX:
            kc = math.sqrt(xx * xx + xz * xz)
            if kc < 1e-7:
                return EulerAngles(
                    EulerOrder.YZX,
                    0.0,
                    math.atan2(zx, zz),
                    math.copysign(eta, xy),
                )
            return EulerAngles(
                EulerOrder.YZX,
                math.atan2(xx * yz - xz * yx, xx * zz - xz * zx),
                math.atan2(-xz, xx),
                math.atan2(xy, kc),
            )

        if order is EulerOrder.ZXY:
            kc = math.sqrt(yy * yy + yx * yx)
            if kc < 1e-7:
                return EulerAngles(
                    EulerOrder.ZXY,
                    math.copysign(eta, yz),
                    0.0,
                    math.atan2(xy, xx),
                )
            return EulerAngles(
                EulerOrder.ZXY,
                math.atan2(yz, kc),
                math.atan2(yy * zx - yx * zy, yy * xx - yx * xy),
                math.atan2(-yx, yy),
            )

        if order is EulerOrder.ZYX:
            kc = math.sqrt(xy * xy + xx * xx)
            if kc < 1e-7:
                return EulerAngles(
                    EulerOrder.ZYX,
                    0.0,
                    math.copysign(eta, -xz),
                    math.atan2(-yx, yy),
                )
            return EulerAngles(
                EulerOrder.ZYX,
                math.atan2(zx * xy - zy * xx, yy * xx - yx * xy),
                math.atan2(-xz, kc),
                math.atan2(xy, xx),
            )

        if order is EulerOrder.YXZ:
            kc = math.sqrt(zx * zx + zz * zz)
            if kc < 1e-7:
                return EulerAngles(
                    EulerOrder.YXZ,
                    math.copysign(eta, -zy),
                    math.atan2(-xz, xx),
                    0.0,
                )
            return EulerAngles(
                EulerOrder.YXZ,
                math.atan2(-zy, kc),
                math.atan2(zx, zz),
                math.atan2(yz * zx - yx * zz, xx * zz - xz * zx),
            )

        if order is EulerOrder.XZY:
            kc = math.sqrt(yz * yz + yy * yy)
            if kc < 1e-7:
                return EulerAngles(
                    EulerOrder.XZY,
                    math.atan2(-zy, zz),
                    0.0,
                    math.copysign(eta, -yx),
                )
            return EulerAngles(
                EulerOrder.XZY,
                math.atan2(yz, yy),
                math.atan2(xy * yz - xz * yy, zz * yy - zy * yz),
                math.atan2(-yx, kc),
            )

        raise ValueError(f"Unsupported EulerOrder: {order!r}")

    def toEulerAngles(self, order: EulerOrder) -> EulerAngles:
        return self.orthonormalize().toEulerAnglesAssumingOrthonormal(order)

    def to_numpy(self) -> np.ndarray:
        """Return ``(3, 3)`` float64 row-major NumPy array."""
        return np.array(
            (
                (self.xx, self.yx, self.zx),
                (self.xy, self.yy, self.zy),
                (self.xz, self.yz, self.zz),
            ),
            dtype=np.float64,
        )

    @classmethod
    def from_numpy(cls, arr: np.ndarray | Sequence[float]) -> Matrix3:
        """Construct ``Matrix3`` from a ``(3, 3)`` or flat 9-element row-major array."""
        a = np.asarray(arr, dtype=np.float64).ravel()
        if a.size < 9:
            raise ValueError(f"Expected >= 9 elements for Matrix3, got {a.size}")
        return cls(
            float(a[0]), float(a[1]), float(a[2]),
            float(a[3]), float(a[4]), float(a[5]),
            float(a[6]), float(a[7]), float(a[8]),
        )

    norm_sq = normSq
    inv_transpose = invTranspose
    to_quaternion_assuming_orthonormal = toQuaternionAssumingOrthonormal
    to_quaternion = toQuaternion
    to_euler_angles_assuming_orthonormal = toEulerAnglesAssumingOrthonormal
    to_euler_angles = toEulerAngles


Matrix3.NULL = Matrix3(
    0.0, 0.0, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0, 0.0,
)
Matrix3.IDENTITY = Matrix3(
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0,
)


# ---------------------------------------------------------------------------
# Quaternion (mirror of io.github.axisangles.ktmath.Quaternion)
# ---------------------------------------------------------------------------


class _SlimeVRMountingConstants:
    """Namespace mirroring ``Quaternion.Companion.SlimeVR`` (``Quaternion.kt:88-97``)."""

    FRONT: Quaternion
    FRONT_LEFT: Quaternion
    LEFT: Quaternion
    BACK_LEFT: Quaternion
    FRONT_RIGHT: Quaternion
    RIGHT: Quaternion
    BACK_RIGHT: Quaternion
    BACK: Quaternion


class Quaternion:
    """Immutable Hamilton quaternion ``(w, x, y, z)`` mirroring ``ktmath.Quaternion``."""

    __slots__ = ("w", "x", "y", "z")

    NULL: Quaternion
    IDENTITY: Quaternion
    I: Quaternion
    J: Quaternion
    K: Quaternion
    SLIMEVR: type[_SlimeVRMountingConstants]
    _UP_ADJ: Quaternion

    @overload
    def __init__(self, w: float, x: float, y: float, z: float) -> None: ...

    @overload
    def __init__(self, w: float, xyz: Vector3) -> None: ...

    def __init__(
        self,
        w: object = _UNSET,
        x: object = _UNSET,
        y: object = _UNSET,
        z: object = _UNSET,
    ) -> None:
        if z is not _UNSET:
            _q_w_set(self, w if type(w) is float else float(w))  # type: ignore[arg-type]
            _q_x_set(self, x if type(x) is float else float(x))  # type: ignore[arg-type]
            _q_y_set(self, y if type(y) is float else float(y))  # type: ignore[arg-type]
            _q_z_set(self, z if type(z) is float else float(z))  # type: ignore[arg-type]
        elif y is _UNSET and x is not _UNSET and (type(x) is Vector3 or isinstance(x, Vector3)):
            _q_w_set(self, w if type(w) is float else float(w))  # type: ignore[arg-type]
            _q_x_set(self, x.x)
            _q_y_set(self, x.y)
            _q_z_set(self, x.z)
        elif w is _UNSET:
            _q_w_set(self, 1.0)
            _q_x_set(self, 0.0)
            _q_y_set(self, 0.0)
            _q_z_set(self, 0.0)
        else:
            raise TypeError("Quaternion expects (w, x, y, z) or (w, Vector3)")

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Quaternion is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Quaternion is immutable")

    @property
    def xyz(self) -> Vector3:
        return _mk_v3(self.x, self.y, self.z)

    @property
    def re(self) -> Quaternion:
        return _mk_quat(self.w, 0.0, 0.0, 0.0)

    @property
    def im(self) -> Quaternion:
        return _mk_quat(0.0, self.x, self.y, self.z)

    def __iter__(self) -> Iterator[float]:
        yield self.w
        yield self.x
        yield self.y
        yield self.z

    def __repr__(self) -> str:
        return f"Quaternion({self.w!r}, {self.x!r}, {self.y!r}, {self.z!r})"

    def __eq__(self, other: object) -> bool:
        if type(other) is not Quaternion and not isinstance(other, Quaternion):
            return NotImplemented
        return (
            self.w == other.w
            and self.x == other.x
            and self.y == other.y
            and self.z == other.z
        )

    def __hash__(self) -> int:
        return hash((self.w, self.x, self.y, self.z))

    def __neg__(self) -> Quaternion:
        return _mk_quat(-self.w, -self.x, -self.y, -self.z)

    def __pos__(self) -> Quaternion:
        return self

    def __add__(self, other: object) -> Quaternion:
        if type(other) is Quaternion or isinstance(other, Quaternion):
            return _mk_quat(
                self.w + other.w,
                self.x + other.x,
                self.y + other.y,
                self.z + other.z,
            )
        if type(other) is float or isinstance(other, (int, float, np.floating, np.integer)):
            return _mk_quat(self.w + float(other), self.x, self.y, self.z)
        return NotImplemented

    def __radd__(self, scalar: float) -> Quaternion:
        if type(scalar) is float or isinstance(scalar, (int, float, np.floating, np.integer)):
            return _mk_quat(self.w + float(scalar), self.x, self.y, self.z)
        return NotImplemented

    def __sub__(self, other: object) -> Quaternion:
        if type(other) is Quaternion or isinstance(other, Quaternion):
            return _mk_quat(
                self.w - other.w,
                self.x - other.x,
                self.y - other.y,
                self.z - other.z,
            )
        if type(other) is float or isinstance(other, (int, float, np.floating, np.integer)):
            return _mk_quat(self.w - float(other), self.x, self.y, self.z)
        return NotImplemented

    def __rsub__(self, scalar: float) -> Quaternion:
        if type(scalar) is float or isinstance(scalar, (int, float, np.floating, np.integer)):
            return _mk_quat(float(scalar) - self.w, -self.x, -self.y, -self.z)
        return NotImplemented

    def __mul__(self, other: object) -> Quaternion:
        t = type(other)
        if t is Quaternion or isinstance(other, Quaternion):
            sw = self.w
            sx = self.x
            sy = self.y
            sz = self.z
            ow = other.w
            ox = other.x
            oy = other.y
            oz = other.z
            return _mk_quat(
                sw * ow - sx * ox - sy * oy - sz * oz,
                sx * ow + sw * ox - sz * oy + sy * oz,
                sy * ow + sz * ox + sw * oy - sx * oz,
                sz * ow - sy * ox + sx * oy + sw * oz,
            )
        if t is float:
            return _mk_quat(self.w * other, self.x * other, self.y * other, self.z * other)
        if t is int or isinstance(other, (int, float, np.floating, np.integer)):
            s = float(other)
            return _mk_quat(self.w * s, self.x * s, self.y * s, self.z * s)
        return NotImplemented

    def __rmul__(self, scalar: float) -> Quaternion:
        t = type(scalar)
        if t is float:
            return _mk_quat(self.w * scalar, self.x * scalar, self.y * scalar, self.z * scalar)
        if t is int or isinstance(scalar, (int, float, np.floating, np.integer)):
            s = float(scalar)
            return _mk_quat(self.w * s, self.x * s, self.y * s, self.z * s)
        return NotImplemented

    def __truediv__(self, other: object) -> Quaternion:
        t = type(other)
        if t is Quaternion or isinstance(other, Quaternion):
            ow = other.w
            ox = other.x
            oy = other.y
            oz = other.z
            lsq = ow * ow + ox * ox + oy * oy + oz * oz
            if lsq == 0.0:
                return Quaternion.NULL
            iw = ow / lsq
            ix = -ox / lsq
            iy = -oy / lsq
            iz = -oz / lsq
            sw = self.w
            sx = self.x
            sy = self.y
            sz = self.z
            return _mk_quat(
                sw * iw - sx * ix - sy * iy - sz * iz,
                sx * iw + sw * ix - sz * iy + sy * iz,
                sy * iw + sz * ix + sw * iy - sx * iz,
                sz * iw - sy * ix + sx * iy + sw * iz,
            )
        if t is float or t is int or isinstance(other, (int, float, np.floating, np.integer)):
            inv_s = 1.0 / float(other)
            return _mk_quat(self.w * inv_s, self.x * inv_s, self.y * inv_s, self.z * inv_s)
        return NotImplemented

    def __rtruediv__(self, scalar: float) -> Quaternion:
        if type(scalar) is float or isinstance(scalar, (int, float, np.floating, np.integer)):
            return self.inv() * float(scalar)
        return NotImplemented

    def dot(self, other: Quaternion) -> float:
        return (
            self.w * other.w
            + self.x * other.x
            + self.y * other.y
            + self.z * other.z
        )

    def lenSq(self) -> float:
        w = self.w
        x = self.x
        y = self.y
        z = self.z
        return w * w + x * x + y * y + z * z

    def len(self) -> float:
        w = self.w
        x = self.x
        y = self.y
        z = self.z
        return _sqrt(w * w + x * x + y * y + z * z)

    def unit(self) -> Quaternion:
        w = self.w
        x = self.x
        y = self.y
        z = self.z
        m = _sqrt(w * w + x * x + y * y + z * z)
        if m == 0.0:
            return Quaternion.NULL
        inv_m = 1.0 / m
        return _mk_quat(w * inv_m, x * inv_m, y * inv_m, z * inv_m)

    def conj(self) -> Quaternion:
        return _mk_quat(self.w, -self.x, -self.y, -self.z)

    def inv(self) -> Quaternion:
        w = self.w
        x = self.x
        y = self.y
        z = self.z
        lsq = w * w + x * x + y * y + z * z
        if lsq == 0.0:
            return Quaternion.NULL
        return _mk_quat(w / lsq, -x / lsq, -y / lsq, -z / lsq)

    def log(self) -> Quaternion:
        """Exact mirror of ``Quaternion.kt:216-227``."""
        co = self.w
        x = self.x
        y = self.y
        z = self.z
        si = _sqrt(x * x + y * y + z * z)
        ln_len = _log(_sqrt(co * co + si * si)) if (co != 0.0 or si != 0.0) else -math.inf
        if si == 0.0:
            return _mk_quat(ln_len, 0.0, 0.0, 0.0)
        scale = _atan2(si, co) / si
        return _mk_quat(ln_len, x * scale, y * scale, z * scale)

    def exp(self) -> Quaternion:
        """Exact mirror of ``Quaternion.kt:233-244``."""
        x = self.x
        y = self.y
        z = self.z
        ang = _sqrt(x * x + y * y + z * z)
        mag = _exp(self.w)
        if ang == 0.0:
            return _mk_quat(mag, mag * x, mag * y, mag * z)
        scale = mag * _sin(ang) / ang
        return _mk_quat(mag * _cos(ang), x * scale, y * scale, z * scale)

    def pow(self, t: float) -> Quaternion:
        tf = t if type(t) is float else float(t)
        co = self.w
        x = self.x
        y = self.y
        z = self.z
        si = _sqrt(x * x + y * y + z * z)
        ln_len = _log(_sqrt(co * co + si * si)) if (co != 0.0 or si != 0.0) else -math.inf
        if si == 0.0:
            mag = _exp(ln_len * tf)
            return _mk_quat(mag, 0.0, 0.0, 0.0)
        scale = (_atan2(si, co) / si) * tf
        lx = x * scale
        ly = y * scale
        lz = z * scale
        ang = _sqrt(lx * lx + ly * ly + lz * lz)
        mag = _exp(ln_len * tf)
        if ang == 0.0:
            return _mk_quat(mag, mag * lx, mag * ly, mag * lz)
        es = mag * _sin(ang) / ang
        return _mk_quat(mag * _cos(ang), lx * es, ly * es, lz * es)

    def twinNearest(self, other: Quaternion) -> Quaternion:
        if (
            self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z
        ) < 0.0:
            return _mk_quat(-self.w, -self.x, -self.y, -self.z)
        return self

    def twinFurthest(self, other: Quaternion) -> Quaternion:
        if (
            self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z
        ) < 0.0:
            return self
        return _mk_quat(-self.w, -self.x, -self.y, -self.z)

    def twinExtendedBack(self, other: Quaternion) -> Quaternion:
        return self.twinNearest(other * Quaternion._UP_ADJ)

    def interpQ(self, other: Quaternion, t: float) -> Quaternion:
        """Exact mirror of ``Quaternion.kt:291-299``."""
        tf = float(t)
        if tf == 0.0:
            return self
        if tf == 1.0:
            return other
        if tf < 0.5:
            return (other / self).pow(tf) * self
        return (self / other).pow(1.0 - tf) * other

    def interpR(self, other: Quaternion, t: float) -> Quaternion:
        """Exact mirror of ``Quaternion.kt:307``."""
        return self.interpQ(other.twinNearest(self), t)

    def lerpQ(self, other: Quaternion, t: float) -> Quaternion:
        tf = t if type(t) is float else float(t)
        om = 1.0 - tf
        return _mk_quat(
            om * self.w + tf * other.w,
            om * self.x + tf * other.x,
            om * self.y + tf * other.y,
            om * self.z + tf * other.z,
        )

    def lerpR(self, other: Quaternion, t: float) -> Quaternion:
        tf = t if type(t) is float else float(t)
        om = 1.0 - tf
        ow = other.w
        ox = other.x
        oy = other.y
        oz = other.z
        if (self.w * ow + self.x * ox + self.y * oy + self.z * oz) < 0.0:
            ow = -ow
            ox = -ox
            oy = -oy
            oz = -oz
        return _mk_quat(
            om * self.w + tf * ow,
            om * self.x + tf * ox,
            om * self.y + tf * oy,
            om * self.z + tf * oz,
        )

    def angleQ(self) -> float:
        return _atan2(_sqrt(self.x * self.x + self.y * self.y + self.z * self.z), self.w)

    def angleR(self) -> float:
        return 2.0 * _atan2(
            _sqrt(self.x * self.x + self.y * self.y + self.z * self.z),
            abs(self.w),
        )

    def angleToQ(self, other: Quaternion) -> float:
        return (self / other).angleQ()

    def angleToR(self, other: Quaternion) -> float:
        return (self / other).angleR()

    def angleAboutQ(self, u: Vector3) -> float:
        si = u.x * self.x + u.y * self.y + u.z * self.z
        co = u.len() * self.w
        return _atan2(si, co)

    def angleAboutR(self, u: Vector3) -> float:
        return 2.0 * self.twinNearest(Quaternion.IDENTITY).angleAboutQ(u)

    def project(self, v: Vector3) -> Quaternion:
        """Exact mirror of ``Quaternion.kt:377`` (twist projection, NOT unitized)."""
        vx = v.x
        vy = v.y
        vz = v.z
        lsq = vx * vx + vy * vy + vz * vz
        if lsq == 0.0:
            return _mk_quat(self.w, 0.0, 0.0, 0.0)
        scale = (self.x * vx + self.y * vy + self.z * vz) / lsq
        return _mk_quat(self.w, vx * scale, vy * scale, vz * scale)

    def reject(self, v: Vector3) -> Quaternion:
        """Exact mirror of ``Quaternion.kt:385`` (NOT unitized)."""
        lsq = v.lenSq()
        if lsq == 0.0:
            return Quaternion(self.w, 0.0, 0.0, 0.0)
        return Quaternion(self.w, v.cross(self.xyz).cross(v) / lsq)

    def align(self, u: Vector3, v: Vector3) -> Quaternion:
        """Exact mirror of ``Quaternion.kt:394-399`` (NOT unitized)."""
        qu = Quaternion(0.0, u)
        qv = Quaternion(0.0, v)
        return (qv * self / qu + (qv / qu).len() * self) / 2.0

    def biAlign(self, rot: Quaternion, axisA: Vector3, axisB: Vector3) -> np.ndarray:
        """Exact mirror of ``Quaternion.kt:406-418``."""
        a = axisA.unit()
        b = axisB.unit()
        rxyz = rot.xyz
        a_q = a.dot(rxyz)
        b_q = b.dot(rxyz)
        ab_q = a.cross(b).dot(rxyz) - a.dot(b) * rot.w
        rw2 = rot.w * rot.w
        aq2 = a_q * a_q
        bq2 = b_q * b_q
        abq2 = ab_q * ab_q
        angle_a = math.atan2(2.0 * (ab_q * b_q + a_q * rot.w), rw2 - aq2 + bq2 - abq2)
        angle_b = math.atan2(2.0 * (ab_q * a_q + b_q * rot.w), rw2 + aq2 - bq2 - abq2)
        return np.array((angle_a, angle_b), dtype=np.float64)

    def sandwich(self, v: Vector3) -> Vector3:
        """Active rotation ``(this * Quaternion(0, v) / this).xyz`` (``Quaternion.kt:425``)."""
        w = self.w
        x = self.x
        y = self.y
        z = self.z
        lsq = w * w + x * x + y * y + z * z
        if lsq == 0.0:
            return Vector3.NULL
        vx = v.x
        vy = v.y
        vz = v.z
        # Fast algebraically identical expansion of (q * (0, v) * conj(q)) / |q|^2
        inv_lsq = 1.0 / lsq
        pw = -x * vx - y * vy - z * vz
        px = w * vx - z * vy + y * vz
        py = z * vx + w * vy - x * vz
        pz = -y * vx + x * vy + w * vz
        return _mk_v3(
            (px * w - pw * x + pz * y - py * z) * inv_lsq,
            (py * w - pz * x - pw * y + px * z) * inv_lsq,
            (pz * w + py * x - px * y - pw * z) * inv_lsq,
        )

    def sandwichUnitX(self) -> Vector3:
        w = self.w
        x = self.x
        y = self.y
        z = self.z
        return _mk_v3(
            w * w + x * x - y * y - z * z,
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        )

    def sandwichUnitY(self) -> Vector3:
        w = self.w
        x = self.x
        y = self.y
        z = self.z
        return _mk_v3(
            2.0 * (x * y - w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z + w * x),
        )

    def sandwichUnitZ(self) -> Vector3:
        w = self.w
        x = self.x
        y = self.y
        z = self.z
        return _mk_v3(
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            w * w - x * x - y * y + z * z,
        )

    def axis(self) -> Vector3:
        return self.xyz.unit()

    def toRotationVector(self) -> Vector3:
        """Exact mirror of ``Quaternion.kt:473``."""
        return 2.0 * self.twinNearest(Quaternion.IDENTITY).log().xyz

    def toMatrix(self) -> Matrix3:
        """Exact mirror of ``Quaternion.kt:480-486``."""
        d = self.lenSq()
        if d == 0.0:
            return Matrix3.NULL
        w, x, y, z = self.w, self.x, self.y, self.z
        inv_d = 1.0 / d
        return Matrix3(
            (w * w + x * x - y * y - z * z) * inv_d,
            2.0 * (x * y - w * z) * inv_d,
            2.0 * (w * y + x * z) * inv_d,
            2.0 * (x * y + w * z) * inv_d,
            (w * w - x * x + y * y - z * z) * inv_d,
            2.0 * (y * z - w * x) * inv_d,
            2.0 * (x * z - w * y) * inv_d,
            2.0 * (w * x + y * z) * inv_d,
            (w * w - x * x - y * y + z * z) * inv_d,
        )

    def to_mat3(self) -> np.ndarray:
        """Return ``(3, 3)`` float64 rotation matrix matching ``toMatrix().to_numpy()``."""
        d = self.lenSq()
        if d == 0.0:
            return np.zeros((3, 3), dtype=np.float64)
        w, x, y, z = self.w, self.x, self.y, self.z
        inv_d = 1.0 / d
        return np.array(
            (
                (
                    (w * w + x * x - y * y - z * z) * inv_d,
                    2.0 * (x * y - w * z) * inv_d,
                    2.0 * (w * y + x * z) * inv_d,
                ),
                (
                    2.0 * (x * y + w * z) * inv_d,
                    (w * w - x * x + y * y - z * z) * inv_d,
                    2.0 * (y * z - w * x) * inv_d,
                ),
                (
                    2.0 * (x * z - w * y) * inv_d,
                    2.0 * (w * x + y * z) * inv_d,
                    (w * w - x * x - y * y + z * z) * inv_d,
                ),
            ),
            dtype=np.float64,
        )

    @classmethod
    def from_mat3(cls, m: np.ndarray | Matrix3 | Sequence[float]) -> Quaternion:
        """Convert a ``(3, 3)`` or flat 9-element row-major matrix to a unit ``Quaternion``."""
        if isinstance(m, Matrix3):
            return m.toQuaternionAssumingOrthonormal()
        return Matrix3.from_numpy(m).toQuaternionAssumingOrthonormal()

    def toEulerAngles(self, order: EulerOrder) -> EulerAngles:
        return self.toMatrix().toEulerAnglesAssumingOrthonormal(order)

    def to_numpy(self) -> np.ndarray:
        """Return ``(4,)`` float64 NumPy array in ``[w, x, y, z]`` order."""
        return np.array((self.w, self.x, self.y, self.z), dtype=np.float64)

    def to_xyzw_numpy(self) -> np.ndarray:
        """Return ``(4,)`` float64 NumPy array in ``[x, y, z, w]`` order."""
        return np.array((self.x, self.y, self.z, self.w), dtype=np.float64)

    @classmethod
    def from_numpy(cls, arr: np.ndarray | Sequence[float]) -> Quaternion:
        """Construct ``Quaternion`` from ``[w, x, y, z]`` sequence/array."""
        a = np.asarray(arr, dtype=np.float64).ravel()
        if a.size < 4:
            raise ValueError(f"Expected >= 4 elements for Quaternion, got {a.size}")
        return cls(float(a[0]), float(a[1]), float(a[2]), float(a[3]))

    @classmethod
    def from_xyzw_numpy(cls, arr: np.ndarray | Sequence[float]) -> Quaternion:
        """Construct ``Quaternion`` from ``[x, y, z, w]`` sequence/array."""
        a = np.asarray(arr, dtype=np.float64).ravel()
        if a.size < 4:
            raise ValueError(f"Expected >= 4 elements for Quaternion, got {a.size}")
        return cls(float(a[3]), float(a[0]), float(a[1]), float(a[2]))

    @classmethod
    def fromRotationVector(
        cls,
        v_or_x: Vector3 | float,
        y: float | None = None,
        z: float | None = None,
    ) -> Quaternion:
        """Exact mirror of ``Quaternion.kt:34, 44``. Accepts ``Vector3`` or ``(x, y, z)``."""
        if isinstance(v_or_x, Vector3):
            return cls(0.0, v_or_x.x * 0.5, v_or_x.y * 0.5, v_or_x.z * 0.5).exp()
        if y is None or z is None:
            raise TypeError("fromRotationVector expects a Vector3 or (vx, vy, vz)")
        return cls(0.0, float(v_or_x) * 0.5, float(y) * 0.5, float(z) * 0.5).exp()

    @classmethod
    def fromTo(cls, u: Vector3, v: Vector3) -> Quaternion:
        """Exact mirror of ``Quaternion.kt:53-59``."""
        qu = cls(0.0, u)
        qv = cls(0.0, v)
        d = qv / qu
        return (d + d.len()).unit()

    @classmethod
    def fromToNormalized(cls, u: Vector3, v: Vector3) -> Quaternion:
        """Smallest-angle unit quaternion aligning unit vectors ``u`` to ``v``."""
        return cls.fromTo(u, v)

    @classmethod
    def rotationAroundXAxis(cls, angle: float) -> Quaternion:
        half = float(angle) * 0.5
        return cls(math.cos(half), math.sin(half), 0.0, 0.0)

    @classmethod
    def rotationAroundYAxis(cls, angle: float) -> Quaternion:
        half = float(angle) * 0.5
        return cls(math.cos(half), 0.0, math.sin(half), 0.0)

    @classmethod
    def rotationAroundZAxis(cls, angle: float) -> Quaternion:
        half = float(angle) * 0.5
        return cls(math.cos(half), 0.0, 0.0, math.sin(half))

    # Snake-case aliases for Pythonic callers
    len_sq = lenSq
    twin_nearest = twinNearest
    twin_furthest = twinFurthest
    twin_extended_back = twinExtendedBack
    interp_q = interpQ
    interp_r = interpR
    lerp_q = lerpQ
    lerp_r = lerpR
    angle_q = angleQ
    angle_r = angleR
    angle_to_q = angleToQ
    angle_to_r = angleToR
    angle_about_q = angleAboutQ
    angle_about_r = angleAboutR
    bi_align = biAlign
    sandwich_unit_x = sandwichUnitX
    sandwich_unit_y = sandwichUnitY
    sandwich_unit_z = sandwichUnitZ
    to_rotation_vector = toRotationVector
    to_matrix = toMatrix
    to_euler_angles = toEulerAngles
    from_rotation_vector = fromRotationVector
    from_to = fromTo
    from_to_normalized = fromToNormalized
    rotation_around_x_axis = rotationAroundXAxis
    rotation_around_y_axis = rotationAroundYAxis
    rotation_around_z_axis = rotationAroundZAxis


_q_w_set = Quaternion.w.__set__
_q_x_set = Quaternion.x.__set__
_q_y_set = Quaternion.y.__set__
_q_z_set = Quaternion.z.__set__


def _mk_quat(w: float, x: float, y: float, z: float) -> Quaternion:
    q = _obj_new(Quaternion)
    _q_w_set(q, w)
    _q_x_set(q, x)
    _q_y_set(q, y)
    _q_z_set(q, z)
    return q


Quaternion.NULL = _mk_quat(0.0, 0.0, 0.0, 0.0)
Quaternion.IDENTITY = _mk_quat(1.0, 0.0, 0.0, 0.0)
Quaternion.I = _mk_quat(0.0, 1.0, 0.0, 0.0)
Quaternion.J = _mk_quat(0.0, 0.0, 1.0, 0.0)
Quaternion.K = _mk_quat(0.0, 0.0, 0.0, 1.0)
Quaternion._UP_ADJ = _mk_quat(0.707, -0.707, 0.0, 0.0)

_SlimeVRMountingConstants.FRONT = _mk_quat(0.0, 0.0, 1.0, 0.0)
_SlimeVRMountingConstants.FRONT_LEFT = _mk_quat(0.383, 0.0, 0.924, 0.0)
_SlimeVRMountingConstants.LEFT = _mk_quat(0.707, 0.0, 0.707, 0.0)
_SlimeVRMountingConstants.BACK_LEFT = _mk_quat(0.924, 0.0, 0.383, 0.0)
_SlimeVRMountingConstants.FRONT_RIGHT = _mk_quat(0.383, 0.0, -0.924, 0.0)
_SlimeVRMountingConstants.RIGHT = _mk_quat(0.707, 0.0, -0.707, 0.0)
_SlimeVRMountingConstants.BACK_RIGHT = _mk_quat(0.924, 0.0, -0.383, 0.0)
_SlimeVRMountingConstants.BACK = _mk_quat(1.0, 0.0, 0.0, 0.0)
Quaternion.SLIMEVR = _SlimeVRMountingConstants


# ---------------------------------------------------------------------------
# Transform (mirror of io.github.axisangles.ktmath.Transform)
# ---------------------------------------------------------------------------


class Transform:
    """Mutable spatial transform mirroring ``ktmath.Transform`` (``Transform.kt``)."""

    __slots__ = ("rotation", "translation", "scale")

    IDENTITY: Transform

    def __init__(
        self,
        rotation: Quaternion = Quaternion.IDENTITY,
        translation: Vector3 = Vector3.NULL,
        scale: Vector3 = Vector3.ONE,
    ) -> None:
        self.rotation: Quaternion = rotation
        self.translation: Vector3 = translation
        self.scale: Vector3 = scale

    def __repr__(self) -> str:
        return (
            f"Transform(rotation={self.rotation!r}, "
            f"translation={self.translation!r}, scale={self.scale!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Transform):
            return NotImplemented
        return (
            self.rotation == other.rotation
            and self.translation == other.translation
            and self.scale == other.scale
        )

    def copy(self) -> Transform:
        return Transform(self.rotation, self.translation, self.scale)

    def set(self, other: Transform) -> Transform:
        """Exact mirror of ``Transform.kt:12-18``."""
        self.rotation = other.rotation
        self.translation = other.translation
        self.scale = other.scale
        return self

    def combineWithParent(self, parent: Transform) -> Transform:
        """Exact mirror of ``Transform.kt:27-36``."""
        ps = parent.scale
        psx = ps.x
        psy = ps.y
        psz = ps.z
        st = self.translation
        if psx == 1.0 and psy == 1.0 and psz == 1.0:
            tx = st.x
            ty = st.y
            tz = st.z
        else:
            ss = self.scale
            self.scale = _mk_v3(ss.x * psx, ss.y * psy, ss.z * psz)
            tx = st.x * psx
            ty = st.y * psy
            tz = st.z * psz

        pr = parent.rotation
        pw = pr.w
        px = pr.x
        py = pr.y
        pz = pr.z
        pt = parent.translation
        if pw == 1.0 and px == 0.0 and py == 0.0 and pz == 0.0:
            if tx == 0.0 and ty == 0.0 and tz == 0.0:
                self.translation = pt
            else:
                self.translation = _mk_v3(tx + pt.x, ty + pt.y, tz + pt.z)
            return self

        sr = self.rotation
        sw = sr.w
        sx = sr.x
        sy = sr.y
        sz = sr.z
        self.rotation = _mk_quat(
            pw * sw - px * sx - py * sy - pz * sz,
            px * sw + pw * sx - pz * sy + py * sz,
            py * sw + pz * sx + pw * sy - px * sz,
            pz * sw - py * sx + px * sy + pw * sz,
        )

        if tx == 0.0 and ty == 0.0 and tz == 0.0:
            self.translation = pt
            return self

        lsq = pw * pw + px * px + py * py + pz * pz
        if lsq == 0.0:
            self.translation = pt
            return self
        inv_lsq = 1.0 / lsq
        rw = -px * tx - py * ty - pz * tz
        rx = pw * tx - pz * ty + py * tz
        ry = pz * tx + pw * ty - px * tz
        rz = -py * tx + px * ty + pw * tz
        self.translation = _mk_v3(
            (rx * pw - rw * px + rz * py - ry * pz) * inv_lsq + pt.x,
            (ry * pw - rz * px - rw * py + rx * pz) * inv_lsq + pt.y,
            (rz * pw + ry * px - rx * py - rw * pz) * inv_lsq + pt.z,
        )
        return self

    combine_with_parent = combineWithParent


Transform.IDENTITY = Transform()


# ---------------------------------------------------------------------------
# Module-level quaternion helpers
# ---------------------------------------------------------------------------


def twin_nearest(q: Quaternion, ref: Quaternion) -> Quaternion:
    """Return ``q`` or ``-q``, whichever has non-negative dot product with ``ref``."""
    return q.twinNearest(ref)


def hemisphere_align(q: Quaternion, ref: Quaternion) -> Quaternion:
    """Align ``q`` to the same S^3 hemisphere as ``ref`` (alias of ``twin_nearest``)."""
    return q.twinNearest(ref)


def canonicalize_quat(q: Quaternion) -> Quaternion:
    """Return unit quaternion in canonical positive-``w`` hemisphere."""
    u = q.unit()
    if u.lenSq() == 0.0:
        return Quaternion.IDENTITY
    if u.w < 0.0:
        return -u
    if u.w == 0.0:
        if u.x < 0.0 or (u.x == 0.0 and (u.y < 0.0 or (u.y == 0.0 and u.z < 0.0))):
            return -u
    return u


def interp_r(a: Quaternion, b: Quaternion, t: float) -> Quaternion:
    """Shortest-arc spherical interpolation mirroring ``Quaternion.interpR``."""
    return a.interpR(b, t)


def lerp_r(a: Quaternion, b: Quaternion, t: float) -> Quaternion:
    """Shortest-arc linear interpolation mirroring ``Quaternion.lerpR``."""
    return a.lerpR(b, t)


# ---------------------------------------------------------------------------
# Vectorized NumPy quaternion kernels (layout: [..., (w, x, y, z)], float64)
# ---------------------------------------------------------------------------


def quat_normalize_np(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Vectorized quaternion normalization (``[..., 4]`` in ``[w, x, y, z]``).

    # Kotlin ktmath Quaternion.unit -> vectorized np.linalg.norm
    """
    arr = np.asarray(q, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    finite = np.all(np.isfinite(arr), axis=-1, keepdims=True) & np.isfinite(norms)
    safe = finite & (norms > eps)
    out = np.empty_like(arr, dtype=np.float64)
    np.divide(np.where(safe, arr, 0.0), np.where(safe, norms, 1.0), out=out)
    # Zero/degenerate/non-finite inputs map to identity [1, 0, 0, 0]
    if not np.all(safe):
        out[~safe[..., 0]] = (1.0, 0.0, 0.0, 0.0)
    return out


def quat_conj_np(q: np.ndarray) -> np.ndarray:
    """Vectorized quaternion conjugate (``[..., 4]`` in ``[w, x, y, z]``).

    # Kotlin ktmath Quaternion.conj -> vectorized NumPy sign flip
    """
    arr = np.asarray(q, dtype=np.float64)
    out = arr.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized Hamilton product ``a * b`` (``[..., 4]`` in ``[w, x, y, z]``).

    # Kotlin ktmath Quaternion.times -> vectorized NumPy Hamilton product
    """
    qa = np.asarray(a, dtype=np.float64)
    qb = np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3]
    bw, bx, by, bz = qb[..., 0], qb[..., 1], qb[..., 2], qb[..., 3]
    rw = aw * bw - ax * bx - ay * by - az * bz
    rx = ax * bw + aw * bx - az * by + ay * bz
    ry = ay * bw + az * bx + aw * by - ax * bz
    rz = az * bw - ay * bx + ax * by + aw * bz
    return np.stack((rw, rx, ry, rz), axis=-1)


def quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized active rotation ``R(q) * v`` (``q`` in ``[w, x, y, z]``, ``v`` in ``[..., 3]``).

    # Kotlin ktmath Quaternion.sandwich -> vectorized NumPy active quaternion rotation
    """
    qa = quat_normalize_np(q)
    va = np.asarray(v, dtype=np.float64)
    qw = qa[..., 0:1]
    qxyz = qa[..., 1:4]
    t = 2.0 * np.cross(qxyz, va)
    return va + qw * t + np.cross(qxyz, t)


def quat_to_mat3_np(q: np.ndarray) -> np.ndarray:
    """Vectorized quaternion ``[..., 4]`` (``[w, x, y, z]``) to ``[..., 3, 3]`` rotation matrices.

    # Kotlin ktmath Quaternion.toMatrix -> vectorized NumPy rotation matrix formula
    """
    qa = np.asarray(q, dtype=np.float64)
    lsq = np.sum(qa * qa, axis=-1)
    safe = lsq > 1e-24
    inv_d = np.where(safe, 1.0 / np.where(safe, lsq, 1.0), 0.0)
    w, x, y, z = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3]
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = (ww + xx - yy - zz) * inv_d
    r01 = 2.0 * (xy - wz) * inv_d
    r02 = 2.0 * (wy + xz) * inv_d
    r10 = 2.0 * (xy + wz) * inv_d
    r11 = (ww - xx + yy - zz) * inv_d
    r12 = 2.0 * (yz - wx) * inv_d
    r20 = 2.0 * (xz - wy) * inv_d
    r21 = 2.0 * (wx + yz) * inv_d
    r22 = (ww - xx - yy + zz) * inv_d

    out = np.empty(qa.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = r00
    out[..., 0, 1] = r01
    out[..., 0, 2] = r02
    out[..., 1, 0] = r10
    out[..., 1, 1] = r11
    out[..., 1, 2] = r12
    out[..., 2, 0] = r20
    out[..., 2, 1] = r21
    out[..., 2, 2] = r22
    return out


def mat3_to_quat_np(m: np.ndarray) -> np.ndarray:
    """Vectorized ``[..., 3, 3]`` rotation matrices to unit ``[..., 4]`` (``[w, x, y, z]``).

    Preserves the exact 4-branch Shepperd sign convention of ``Matrix3.toQuaternionAssumingOrthonormal``.
    # Kotlin ktmath Matrix3.toQuaternionAssumingOrthonormal -> vectorized NumPy Shepperd
    """
    ma = np.asarray(m, dtype=np.float64)
    xx = ma[..., 0, 0]
    yx = ma[..., 0, 1]
    zx = ma[..., 0, 2]
    xy = ma[..., 1, 0]
    yy = ma[..., 1, 1]
    zy = ma[..., 1, 2]
    xz = ma[..., 2, 0]
    yz = ma[..., 2, 1]
    zz = ma[..., 2, 2]

    c0 = (yy > -zz) & (zz > -xx) & (xx > -yy)
    c1 = (~c0) & (xx > yy) & (xx > zz)
    c2 = (~c0) & (~c1) & (yy > zz)

    qw = np.where(
        c0,
        1.0 + xx + yy + zz,
        np.where(c1, yz - zy, np.where(c2, zx - xz, xy - yx)),
    )
    qx = np.where(
        c0,
        yz - zy,
        np.where(c1, 1.0 + xx - yy - zz, np.where(c2, xy + yx, xz + zx)),
    )
    qy = np.where(
        c0,
        zx - xz,
        np.where(c1, xy + yx, np.where(c2, 1.0 - xx + yy - zz, yz + zy)),
    )
    qz = np.where(
        c0,
        xy - yx,
        np.where(c1, xz + zx, np.where(c2, yz + zy, 1.0 - xx - yy + zz)),
    )
    return quat_normalize_np(np.stack((qw, qx, qy, qz), axis=-1))


def quat_interp_r_np(
    a: np.ndarray,
    b: np.ndarray,
    t: float | np.ndarray,
) -> np.ndarray:
    """Vectorized shortest-arc SLERP matching ``Quaternion.interpR`` (``[w, x, y, z]``).

    # Kotlin ktmath Quaternion.interpR -> vectorized NumPy shortest-arc SLERP
    """
    qa = quat_normalize_np(a)
    qb = quat_normalize_np(b)
    ta = np.asarray(t, dtype=np.float64)

    dot = np.sum(qa * qb, axis=-1, keepdims=True)
    qb_aligned = np.where(dot < 0.0, -qb, qb)
    abs_dot = np.clip(np.abs(dot), 0.0, 1.0)

    # Exact SLERP with small-angle linear fallback to avoid sin(theta) ~ 0 cancellation
    omega = np.arccos(abs_dot)
    sin_omega = np.sin(omega)
    t_exp = np.broadcast_to(ta[..., None] if ta.ndim > 0 else ta, abs_dot.shape)

    small = sin_omega < 1e-6
    safe_sin = np.where(small, 1.0, sin_omega)
    w0 = np.where(small, 1.0 - t_exp, np.sin((1.0 - t_exp) * omega) / safe_sin)
    w1 = np.where(small, t_exp, np.sin(t_exp * omega) / safe_sin)
    out = w0 * qa + w1 * qb_aligned
    return quat_normalize_np(out)


__all__ = [
    "DEG_TO_RAD",
    "EPSILON",
    "ETA_HALF_PI",
    "FLOAT_EPSILON",
    "HALF_PI",
    "RAD_TO_DEG",
    "TWO_PI",
    "EulerAngles",
    "EulerOrder",
    "Matrix3",
    "Quaternion",
    "Transform",
    "Vector3",
    "canonicalize_quat",
    "clamp",
    "f32",
    "hemisphere_align",
    "interp_r",
    "is_finite",
    "lerp_r",
    "mat3_to_quat_np",
    "quat_conj_np",
    "quat_interp_r_np",
    "quat_mul_np",
    "quat_normalize_np",
    "quat_rotate_np",
    "quat_to_mat3_np",
    "twin_nearest",
]
