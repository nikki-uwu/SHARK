"""Core quaternion, vector, mat3, and Euler math (ktmath / IkMath 1-to-1 parity).

Canonical internal layouts:
- quat: float64[4] in [w, x, y, z] (IDENTITY = [1, 0, 0, 0])
- vec3: float64[3] in [x, y, z]
- mat3: flat float64[9] row-major [xx, yx, zx, xy, yy, zy, xz, yz, zz]
"""
from __future__ import annotations

import math
from enum import IntEnum
from typing import NamedTuple, Sequence

import numpy as np
from numba import njit

FTZ: float = 1e-20
EPS: float = 1e-6
EPSILON: float = EPS
F32_EPS: float = 1.1920928955078125e-7
FLOAT_EPSILON: float = F32_EPS
ETA_HALF_PI: float = 1.5707964
HALF_PI: float = math.pi * 0.5
TWO_PI: float = math.pi * 2.0
DEG_TO_RAD: float = math.pi / 180.0
RAD_TO_DEG: float = 180.0 / math.pi

IDENTITY: np.ndarray = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
IDENTITY.setflags(write=False)


class EulerOrder(IntEnum):
    XYZ = 0; YZX = 1; ZXY = 2; ZYX = 3; YXZ = 4; XZY = 5


@njit(nogil=True, cache=True)
def f32(x: float) -> float: return float(np.float32(x))
@njit(nogil=True, cache=True)
def clamp(x: float, lo: float, hi: float) -> float: return lo if x < lo else (hi if x > hi else x)
@njit(nogil=True, cache=True)
def wrap_rad(rad: float) -> float: return ((rad + math.pi) % TWO_PI) - math.pi
@njit(nogil=True, cache=True)
def wrap_deg(deg: float) -> float: return ((deg + 180.0) % 360.0) - 180.0

@njit(nogil=True, cache=True)
def qmul_s(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float):
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        ax * bw + aw * bx - az * by + ay * bz,
        ay * bw + az * bx + aw * by - ax * bz,
        az * bw - ay * bx + ax * by + aw * bz,
    )

@njit(nogil=True, cache=True)
def qconj_s(w: float, x: float, y: float, z: float): return w, -x, -y, -z

@njit(nogil=True, cache=True)
def qinv_s(w: float, x: float, y: float, z: float):
    lsq = w * w + x * x + y * y + z * z
    if lsq == 0.0: return 0.0, 0.0, 0.0, 0.0
    return w / lsq, -x / lsq, -y / lsq, -z / lsq

@njit(nogil=True, cache=True)
def qnorm_s(w: float, x: float, y: float, z: float):
    m = math.sqrt(w * w + x * x + y * y + z * z)
    if m == 0.0: return 0.0, 0.0, 0.0, 0.0
    inv = 1.0 / m
    return w * inv, x * inv, y * inv, z * inv

@njit(nogil=True, cache=True)
def qrot_s(w: float, x: float, y: float, z: float, vx: float, vy: float, vz: float):
    lsq = w * w + x * x + y * y + z * z
    if lsq == 0.0: return 0.0, 0.0, 0.0
    inv = 1.0 / lsq
    pw = -x * vx - y * vy - z * vz
    px = w * vx - z * vy + y * vz
    py = z * vx + w * vy - x * vz
    pz = -y * vx + x * vy + w * vz
    return (
        (px * w - pw * x + pz * y - py * z) * inv,
        (py * w - pz * x - pw * y + px * z) * inv,
        (pz * w + py * x - px * y - pw * z) * inv,
    )

@njit(nogil=True, cache=True)
def qrot_y_s(angle_rad: float):
    h = angle_rad * 0.5
    return math.cos(h), 0.0, math.sin(h), 0.0

@njit(nogil=True, cache=True)
def qpow_s(w: float, x: float, y: float, z: float, t: float):
    si = math.sqrt(x * x + y * y + z * z)
    ln_len = -math.inf if (w == 0.0 and si == 0.0) else math.log(math.sqrt(w * w + si * si))
    mag = math.exp(ln_len * t)
    if si == 0.0: return mag, 0.0, 0.0, 0.0
    scale = (math.atan2(si, w) / si) * t
    lx, ly, lz = x * scale, y * scale, z * scale
    ang = math.sqrt(lx * lx + ly * ly + lz * lz)
    if ang == 0.0: return mag, mag * lx, mag * ly, mag * lz
    es = mag * math.sin(ang) / ang
    return mag * math.cos(ang), lx * es, ly * es, lz * es

@njit(nogil=True, cache=True)
def qtwin_nearest_s(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float):
    if aw * bw + ax * bx + ay * by + az * bz < 0.0: return -aw, -ax, -ay, -az
    return aw, ax, ay, az

@njit(nogil=True, cache=True)
def qinterp_r_s(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float, t: float):
    if aw * bw + ax * bx + ay * by + az * bz < 0.0: bw, bx, by, bz = -bw, -bx, -by, -bz
    if t == 0.0: return aw, ax, ay, az
    if t == 1.0: return bw, bx, by, bz
    if t < 0.5:
        iw, ix, iy, iz = qinv_s(aw, ax, ay, az)
        dw, dx, dy, dz = qmul_s(bw, bx, by, bz, iw, ix, iy, iz)
        pw, px, py, pz = qpow_s(dw, dx, dy, dz, t)
        return qmul_s(pw, px, py, pz, aw, ax, ay, az)
    iw, ix, iy, iz = qinv_s(bw, bx, by, bz)
    dw, dx, dy, dz = qmul_s(aw, ax, ay, az, iw, ix, iy, iz)
    pw, px, py, pz = qpow_s(dw, dx, dy, dz, 1.0 - t)
    return qmul_s(pw, px, py, pz, bw, bx, by, bz)

@njit(nogil=True, cache=True)
def qlerp_r_s(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float, t: float):
    if aw * bw + ax * bx + ay * by + az * bz < 0.0: bw, bx, by, bz = -bw, -bx, -by, -bz
    om = 1.0 - t
    return om * aw + t * bw, om * ax + t * bx, om * ay + t * by, om * az + t * bz

@njit(nogil=True, cache=True)
def qangle_r_s(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float) -> float:
    rw = abs(aw * bw + ax * bx + ay * by + az * bz)
    rx = aw * bx - ax * bw - ay * bz + az * by
    ry = aw * by + ax * bz - ay * bw - az * bx
    rz = aw * bz - ax * by + ay * bx - az * bw
    return 2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), rw)

@njit(nogil=True, cache=True)
def qproject_s(w: float, x: float, y: float, z: float, vx: float, vy: float, vz: float):
    lsq = vx * vx + vy * vy + vz * vz
    if lsq == 0.0: return w, 0.0, 0.0, 0.0
    s = (x * vx + y * vy + z * vz) / lsq
    return w, vx * s, vy * s, vz * s

@njit(nogil=True, cache=True)
def _proj_y_unit_s(w: float, x: float, y: float, z: float):
    m = math.sqrt(w * w + y * y)
    return (0.0, 0.0, 0.0, 0.0) if m == 0.0 else (w / m, 0.0, y / m, 0.0)

proj_y_unit_s = _proj_y_unit_s

@njit(nogil=True, cache=True)
def qfrom_to_s(ux: float, uy: float, uz: float, vx: float, vy: float, vz: float):
    iuw, iux, iuy, iuz = qinv_s(0.0, ux, uy, uz)
    dw, dx, dy, dz = qmul_s(0.0, vx, vy, vz, iuw, iux, iuy, iuz)
    return qnorm_s(dw + math.sqrt(dw * dw + dx * dx + dy * dy + dz * dz), dx, dy, dz)

@njit(nogil=True, cache=True)
def qto_rotvec_s(w: float, x: float, y: float, z: float):
    if w < 0.0: w, x, y, z = -w, -x, -y, -z
    si = math.sqrt(x * x + y * y + z * z)
    if si == 0.0: return 0.0, 0.0, 0.0
    s = 2.0 * math.atan2(si, w) / si
    return x * s, y * s, z * s

@njit(nogil=True, cache=True)
def qfrom_rotvec_s(rx: float, ry: float, rz: float):
    hx, hy, hz = rx * 0.5, ry * 0.5, rz * 0.5
    ang = math.sqrt(hx * hx + hy * hy + hz * hz)
    if ang == 0.0: return 1.0, hx, hy, hz
    s = math.sin(ang) / ang
    return math.cos(ang), hx * s, hy * s, hz * s

@njit(nogil=True, cache=True)
def qto_mat3_s(w: float, x: float, y: float, z: float, out9: np.ndarray, off: int = 0):
    d = w * w + x * x + y * y + z * z
    if d == 0.0:
        for i in range(9): out9[off + i] = 0.0
        return
    inv = 1.0 / d
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    out9[off + 0] = (ww + xx - yy - zz) * inv; out9[off + 1] = 2.0 * (x * y - w * z) * inv; out9[off + 2] = 2.0 * (w * y + x * z) * inv
    out9[off + 3] = 2.0 * (x * y + w * z) * inv; out9[off + 4] = (ww - xx + yy - zz) * inv; out9[off + 5] = 2.0 * (y * z - w * x) * inv
    out9[off + 6] = 2.0 * (x * z - w * y) * inv; out9[off + 7] = 2.0 * (w * x + y * z) * inv; out9[off + 8] = (ww - xx - yy + zz) * inv

@njit(nogil=True, cache=True)
def mat3_to_q_s(m9: np.ndarray, off: int = 0):
    xx, yx, zx = m9[off + 0], m9[off + 1], m9[off + 2]
    xy, yy, zy = m9[off + 3], m9[off + 4], m9[off + 5]
    xz, yz, zz = m9[off + 6], m9[off + 7], m9[off + 8]
    if yy > -zz and zz > -xx and xx > -yy: return qnorm_s(1.0 + xx + yy + zz, yz - zy, zx - xz, xy - yx)
    if xx > yy and xx > zz: return qnorm_s(yz - zy, 1.0 + xx - yy - zz, xy + yx, xz + zx)
    if yy > zz: return qnorm_s(zx - xz, xy + yx, 1.0 - xx + yy - zz, yz + zy)
    return qnorm_s(xy - yx, xz + zx, yz + zy, 1.0 - xx - yy + zz)

@njit(nogil=True, cache=True)
def q_from_euler_s(order_i: int, x: float, y: float, z: float):
    cx, cy, cz = math.cos(x * 0.5), math.cos(y * 0.5), math.cos(z * 0.5)
    sx, sy, sz = math.sin(x * 0.5), math.sin(y * 0.5), math.sin(z * 0.5)
    if order_i == 0: return cx * cy * cz - sx * sy * sz, cy * cz * sx + cx * sy * sz, cx * cz * sy - cy * sx * sz, cz * sx * sy + cx * cy * sz
    if order_i == 1: return cx * cy * cz - sx * sy * sz, cy * cz * sx + cx * sy * sz, cx * cz * sy + cy * sx * sz, cx * cy * sz - cz * sx * sy
    if order_i == 2: return cx * cy * cz - sx * sy * sz, cy * cz * sx - cx * sy * sz, cx * cz * sy + cy * sx * sz, cz * sx * sy + cx * cy * sz
    if order_i == 3: return cx * cy * cz + sx * sy * sz, cy * cz * sx - cx * sy * sz, cx * cz * sy + cy * sx * sz, cx * cy * sz - cz * sx * sy
    if order_i == 4: return cx * cy * cz + sx * sy * sz, cy * cz * sx + cx * sy * sz, cx * cz * sy - cy * sx * sz, cx * cy * sz - cz * sx * sy
    return cx * cy * cz + sx * sy * sz, cy * cz * sx - cx * sy * sz, cx * cz * sy - cy * sx * sz, cz * sx * sy + cx * cy * sz

@njit(nogil=True, cache=True)
def mat3_to_euler_s(order_i: int, m9: np.ndarray, off: int = 0):
    xx, yx, zx = m9[off + 0], m9[off + 1], m9[off + 2]
    xy, yy, zy = m9[off + 3], m9[off + 4], m9[off + 5]
    xz, yz, zz = m9[off + 6], m9[off + 7], m9[off + 8]
    if order_i == 0:  # XYZ
        kc = math.sqrt(zy * zy + zz * zz)
        if kc < 1e-7: return math.atan2(yz, yy), math.copysign(ETA_HALF_PI, zx), 0.0
        return math.atan2(-zy, zz), math.atan2(zx, kc), math.atan2(xy * zz - xz * zy, yy * zz - yz * zy)
    if order_i == 1:  # YZX
        kc = math.sqrt(xx * xx + xz * xz)
        if kc < 1e-7: return 0.0, math.atan2(zx, zz), math.copysign(ETA_HALF_PI, xy)
        return math.atan2(xx * yz - xz * yx, xx * zz - xz * zx), math.atan2(-xz, xx), math.atan2(xy, kc)
    if order_i == 2:  # ZXY
        kc = math.sqrt(yy * yy + yx * yx)
        if kc < 1e-7: return math.copysign(ETA_HALF_PI, yz), 0.0, math.atan2(xy, xx)
        return math.atan2(yz, kc), math.atan2(yy * zx - yx * zy, yy * xx - yx * xy), math.atan2(-yx, yy)
    if order_i == 3:  # ZYX
        kc = math.sqrt(xy * xy + xx * xx)
        if kc < 1e-7: return 0.0, math.copysign(ETA_HALF_PI, -xz), math.atan2(-yx, yy)
        return math.atan2(zx * xy - zy * xx, yy * xx - yx * xy), math.atan2(-xz, kc), math.atan2(xy, xx)
    if order_i == 4:  # YXZ
        kc = math.sqrt(zx * zx + zz * zz)
        if kc < 1e-7: return math.copysign(ETA_HALF_PI, -zy), math.atan2(-xz, xx), 0.0
        return math.atan2(-zy, kc), math.atan2(zx, zz), math.atan2(yz * zx - yx * zz, xx * zz - xz * zx)
    kc = math.sqrt(yz * yz + yy * yy)  # 5: XZY
    if kc < 1e-7: return math.atan2(-zy, zz), 0.0, math.copysign(ETA_HALF_PI, -yx)
    return math.atan2(yz, yy), math.atan2(xy * yz - xz * yy, zz * yy - zy * yz), math.atan2(-yx, kc)

@njit(nogil=True, cache=True)
def qmul(a: np.ndarray, b: np.ndarray, out: np.ndarray):
    out[0], out[1], out[2], out[3] = qmul_s(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3])
@njit(nogil=True, cache=True)
def qconj(q: np.ndarray, out: np.ndarray): out[0], out[1], out[2], out[3] = q[0], -q[1], -q[2], -q[3]
@njit(nogil=True, cache=True)
def qinv(q: np.ndarray, out: np.ndarray): out[0], out[1], out[2], out[3] = qinv_s(q[0], q[1], q[2], q[3])
@njit(nogil=True, cache=True)
def qnorm(q: np.ndarray, out: np.ndarray): out[0], out[1], out[2], out[3] = qnorm_s(q[0], q[1], q[2], q[3])
@njit(nogil=True, cache=True)
def qrot(q: np.ndarray, v: np.ndarray, out: np.ndarray): out[0], out[1], out[2] = qrot_s(q[0], q[1], q[2], q[3], v[0], v[1], v[2])
@njit(nogil=True, cache=True)
def qinterp_r(a: np.ndarray, b: np.ndarray, t: float, out: np.ndarray):
    out[0], out[1], out[2], out[3] = qinterp_r_s(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], t)
@njit(nogil=True, cache=True)
def qto_mat3(q: np.ndarray, out9: np.ndarray): qto_mat3_s(q[0], q[1], q[2], q[3], out9, 0)
@njit(nogil=True, cache=True)
def mat3_to_q(m9: np.ndarray, out4: np.ndarray): out4[0], out4[1], out4[2], out4[3] = mat3_to_q_s(m9, 0)

@njit(nogil=True, cache=True)
def hmd_yaw_rad(qw: float, qx: float, qy: float, qz: float) -> float:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    inv = (1.0 / n) if n > 1e-8 else 1.0
    nx, ny, nz, nw = qx * inv, qy * inv, qz * inv, qw * inv
    return math.atan2(2.0 * (nx * nz + nw * ny), 1.0 - 2.0 * (nx * nx + ny * ny))

@njit(nogil=True, cache=True)
def vertical_yaw_rad(qw: float, qx: float, qy: float, qz: float) -> float:
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    inv = (1.0 / n) if n > 1e-12 else 1.0
    nw, nx, ny, nz = qw * inv, qx * inv, qy * inv, qz * inv
    s = 2.0 * (nx * nz + nw * ny) - 2.0 * (nx * nz - nw * ny)
    c = (1.0 - 2.0 * (ny * ny + nz * nz)) + (1.0 - 2.0 * (nx * nx + ny * ny))
    return 0.0 if (s * s + c * c < 1e-12) else math.atan2(s, c)


class Vector3(NamedTuple):
    x: float = 0.0; y: float = 0.0; z: float = 0.0
    def __neg__(self) -> Vector3: return Vector3(-self.x, -self.y, -self.z)
    def __add__(self, o: Vector3) -> Vector3: return Vector3(self.x + o.x, self.y + o.y, self.z + o.z)
    def __sub__(self, o: Vector3) -> Vector3: return Vector3(self.x - o.x, self.y - o.y, self.z - o.z)
    def __mul__(self, s: float) -> Vector3: return Vector3(self.x * s, self.y * s, self.z * s)
    def __rmul__(self, s: float) -> Vector3: return Vector3(self.x * s, self.y * s, self.z * s)
    def __truediv__(self, s: float) -> Vector3: return Vector3(self.x / s, self.y / s, self.z / s)
    def dot(self, o: Vector3) -> float: return self.x * o.x + self.y * o.y + self.z * o.z
    def cross(self, o: Vector3) -> Vector3: return Vector3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    def len(self) -> float: return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)
    def to_numpy(self) -> np.ndarray: return np.array((self.x, self.y, self.z), dtype=np.float64)
    @classmethod
    def from_numpy(cls, arr: np.ndarray | Sequence[float]) -> Vector3:
        a = np.asarray(arr, dtype=np.float64).ravel()
        return cls(float(a[0]), float(a[1]), float(a[2]))

Vector3.NULL = Vector3(0.0, 0.0, 0.0); Vector3.ZERO = Vector3.NULL; Vector3.IDENTITY = Vector3.NULL
Vector3.ONE = Vector3(1.0, 1.0, 1.0)
Vector3.POS_X, Vector3.NEG_X = Vector3(1.0, 0.0, 0.0), Vector3(-1.0, 0.0, 0.0)
Vector3.POS_Y, Vector3.NEG_Y = Vector3(0.0, 1.0, 0.0), Vector3(0.0, -1.0, 0.0)
Vector3.POS_Z, Vector3.NEG_Z = Vector3(0.0, 0.0, 1.0), Vector3(0.0, 0.0, -1.0)


class Quaternion(NamedTuple):
    w: float = 1.0; x: float = 0.0; y: float = 0.0; z: float = 0.0
    def __neg__(self) -> Quaternion: return Quaternion(-self.w, -self.x, -self.y, -self.z)
    def __mul__(self, o: object) -> Quaternion:
        if isinstance(o, Quaternion): return Quaternion(*qmul_s(self.w, self.x, self.y, self.z, o.w, o.x, o.y, o.z))
        return Quaternion(self.w * o, self.x * o, self.y * o, self.z * o)  # type: ignore[operator]
    def conj(self) -> Quaternion: return Quaternion(self.w, -self.x, -self.y, -self.z)
    def inv(self) -> Quaternion: return Quaternion(*qinv_s(self.w, self.x, self.y, self.z))
    def unit(self) -> Quaternion: return Quaternion(*qnorm_s(self.w, self.x, self.y, self.z))
    def pow(self, t: float) -> Quaternion: return Quaternion(*qpow_s(self.w, self.x, self.y, self.z, t))
    def sandwich(self, v: Vector3) -> Vector3: return Vector3(*qrot_s(self.w, self.x, self.y, self.z, v.x, v.y, v.z))
    def interp_r(self, o: Quaternion, t: float) -> Quaternion: return Quaternion(*qinterp_r_s(self.w, self.x, self.y, self.z, o.w, o.x, o.y, o.z, t))
    def lerp_r(self, o: Quaternion, t: float) -> Quaternion: return Quaternion(*qlerp_r_s(self.w, self.x, self.y, self.z, o.w, o.x, o.y, o.z, t))
    def to_numpy(self) -> np.ndarray: return np.array((self.w, self.x, self.y, self.z), dtype=np.float64)
    def to_xyzw_numpy(self) -> np.ndarray: return np.array((self.x, self.y, self.z, self.w), dtype=np.float64)
    @classmethod
    def from_numpy(cls, arr: np.ndarray | Sequence[float]) -> Quaternion:
        a = np.asarray(arr, dtype=np.float64).ravel()
        return cls(float(a[0]), float(a[1]), float(a[2]), float(a[3]))
    @classmethod
    def from_xyzw_numpy(cls, arr: np.ndarray | Sequence[float]) -> Quaternion:
        a = np.asarray(arr, dtype=np.float64).ravel()
        return cls(float(a[3]), float(a[0]), float(a[1]), float(a[2]))

Quaternion.IDENTITY = Quaternion(1.0, 0.0, 0.0, 0.0); Quaternion.NULL = Quaternion(0.0, 0.0, 0.0, 0.0)

__all__ = [
    "DEG_TO_RAD", "EPS", "EPSILON", "ETA_HALF_PI", "F32_EPS", "FLOAT_EPSILON",
    "FTZ", "HALF_PI", "IDENTITY", "RAD_TO_DEG", "TWO_PI",
    "EulerOrder", "Quaternion", "Vector3",
    "clamp", "f32", "hmd_yaw_rad", "mat3_to_euler_s", "mat3_to_q", "mat3_to_q_s",
    "proj_y_unit_s", "_proj_y_unit_s",
    "q_from_euler_s", "qangle_r_s", "qconj", "qconj_s", "qfrom_rotvec_s", "qfrom_to_s",
    "qinterp_r", "qinterp_r_s", "qinv", "qinv_s", "qlerp_r_s", "qmul", "qmul_s",
    "qnorm", "qnorm_s", "qpow_s", "qproject_s", "qrot", "qrot_s", "qrot_y_s",
    "qto_mat3", "qto_mat3_s", "qto_rotvec_s", "qtwin_nearest_s",
    "vertical_yaw_rad", "wrap_deg", "wrap_rad",
]
