"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.IkMath``.

All dense linear algebra, sorting, median, eigendecomposition, SVD Procrustes,
Cholesky factorization, non-uniform finite differences, and zero-phase filters
run on vectorized NumPy / SciPy with zero Python lists in numeric loops and
zero mutable module-level state.

Note on quaternion element order:
- ``ktmath.Quaternion`` stores ``(w, x, y, z)``.
- ``IkMath`` raw scalar/flat-array helpers (``quatToMat3``, ``quatAngleDeg``,
  ``hmdYawRad``, ``zpFiltFiltQuat``) follow Kotlin ``IkMath.kt``'s ``(x, y, z, w)``
  argument and buffer convention.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import linalg as sp_linalg
from scipy.linalg.lapack import dpotrf as _lapack_dpotrf
from scipy.linalg.lapack import dpotrs as _lapack_dpotrs
from scipy.linalg.lapack import dtbtrs as _lapack_dtbtrs
from scipy.linalg.lapack import dtrtrs as _lapack_dtrtrs

from ..slimevr.math_quat import Quaternion, Vector3

# Immutable Fortran-order identity matrices for small-N direct LAPACK triangular solves
_EYE_F_CACHE: tuple[np.ndarray, ...] = tuple(
    np.eye(i, dtype=np.float64, order="F") for i in range(17)
)
for _eye_arr in _EYE_F_CACHE:
    _eye_arr.setflags(write=False)

# ---------------------------------------------------------------------------
# Constants matching IkDefaults & IkMath.kt
# ---------------------------------------------------------------------------

DEG_TO_RAD: float = math.pi / 180.0
RAD_TO_DEG: float = 180.0 / math.pi
DEFAULT_ZETA: float = 0.7071067811865476
DEFAULT_GAP_RESET_S: float = 0.15
DEFAULT_SVF4_FC_HZ: float = 4.2
DEFAULT_QUAT_TAU_S: float = 1.0 / (2.0 * math.pi * 4.0)


# ---------------------------------------------------------------------------
# Angle wrapping
# ---------------------------------------------------------------------------


def wrapDeg(deg: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in degrees to ``[-180, 180)`` (``IkMath.kt:32``)."""
    # Kotlin IkMath.wrapDeg -> Python/NumPy modulo wrap
    if isinstance(deg, np.ndarray):
        return ((deg + 180.0) % 360.0) - 180.0
    return ((float(deg) + 180.0) % 360.0) - 180.0


def wrapRad(rad: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians to ``[-pi, pi)`` (``IkMath.kt:39``)."""
    # Kotlin IkMath.wrapRad -> Python/NumPy modulo wrap
    two_pi = 2.0 * math.pi
    if isinstance(rad, np.ndarray):
        return ((rad + math.pi) % two_pi) - math.pi
    return ((float(rad) + math.pi) % two_pi) - math.pi


# ---------------------------------------------------------------------------
# Quaternion <-> flat 9-element row-major Mat3 & geodesic angle
# ---------------------------------------------------------------------------


def quatToMat3(*args: Any, off: int = 0) -> np.ndarray:
    """Convert quaternion to flat 9-element row-major rotation matrix (``IkMath.kt:46-80``).

    Supported call signatures (matching all Kotlin overloads plus Pythonic return):
    - ``quatToMat3(q: Quaternion) -> np.ndarray(9,)``
    - ``quatToMat3(q: Quaternion, out: np.ndarray, off: int = 0) -> np.ndarray``
    - ``quatToMat3(x, y, z, w) -> np.ndarray(9,)``
    - ``quatToMat3(x, y, z, w, out: np.ndarray, off: int = 0) -> np.ndarray``
    """
    n_args = len(args)
    if n_args >= 1 and isinstance(args[0], Quaternion):
        q: Quaternion = args[0]
        x, y, z, w = q.x, q.y, q.z, q.w
        out = args[1] if n_args >= 2 else None
        if n_args >= 3:
            off = int(args[2])
    elif n_args in (4, 5, 6):
        x, y, z, w = float(args[0]), float(args[1]), float(args[2]), float(args[3])
        out = args[4] if n_args >= 5 else None
        if n_args >= 6:
            off = int(args[5])
    else:
        raise TypeError(
            "quatToMat3 expects (q[, out[, off]]) or (x, y, z, w[, out[, off]])"
        )

    if out is None:
        out = np.empty(9, dtype=np.float64)
        off = 0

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
    return out


def quat_to_mat3_batch_xyzw(q_xyzw: np.ndarray) -> np.ndarray:
    """Vectorized ``[..., 4]`` (``[x, y, z, w]``) to ``[..., 3, 3]`` rotation matrices.

    # Kotlin IkMath.quatToMat3 -> vectorized NumPy rotation matrix batch
    """
    qa = np.asarray(q_xyzw, dtype=np.float64)
    n = np.linalg.norm(qa, axis=-1, keepdims=True)
    inv = np.where(n > 1e-12, 1.0 / np.where(n > 1e-12, n, 1.0), 1.0)
    qn = qa * inv
    qx, qy, qz, qw = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    xw, yw, zw = qx * qw, qy * qw, qz * qw
    out = np.empty(qa.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - zw)
    out[..., 0, 2] = 2.0 * (xz + yw)
    out[..., 1, 0] = 2.0 * (xy + zw)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - xw)
    out[..., 2, 0] = 2.0 * (xz - yw)
    out[..., 2, 1] = 2.0 * (yz + xw)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def mat3ToQuat(m: np.ndarray | Sequence[float], off: int = 0) -> Quaternion:
    """Convert flat 9-element (or ``(3, 3)``) row-major matrix to unit ``Quaternion`` (``IkMath.kt:86-127``).

    Preserves the exact Shepperd branch ordering and sign of ``IkMath.mat3ToQuat``.
    """
    arr = np.asarray(m, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (3, 3) and off == 0:
        arr = arr.ravel()
    m0 = float(arr[off + 0])
    m1 = float(arr[off + 1])
    m2 = float(arr[off + 2])
    m3 = float(arr[off + 3])
    m4 = float(arr[off + 4])
    m5 = float(arr[off + 5])
    m6 = float(arr[off + 6])
    m7 = float(arr[off + 7])
    m8 = float(arr[off + 8])
    tr = m0 + m4 + m8
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m7 - m5) / s
        y = (m2 - m6) / s
        z = (m3 - m1) / s
    elif m0 > m4 and m0 > m8:
        s = math.sqrt(1.0 + m0 - m4 - m8) * 2.0
        w = (m7 - m5) / s
        x = 0.25 * s
        y = (m1 + m3) / s
        z = (m2 + m6) / s
    elif m4 > m8:
        s = math.sqrt(1.0 + m4 - m0 - m8) * 2.0
        w = (m2 - m6) / s
        x = (m1 + m3) / s
        y = 0.25 * s
        z = (m5 + m7) / s
    else:
        s = math.sqrt(1.0 + m8 - m0 - m4) * 2.0
        w = (m3 - m1) / s
        x = (m2 + m6) / s
        y = (m5 + m7) / s
        z = 0.25 * s
    return Quaternion(w, x, y, z).unit()


def quatAngleDeg(*args: Any) -> float:
    """Geodesic angle in degrees between two quaternions (``IkMath.kt:131-161``).

    Supported signatures:
    - ``quatAngleDeg(a: Quaternion, b: Quaternion)``
    - ``quatAngleDeg(q: Quaternion, anchor4_xyzw)``
    - ``quatAngleDeg(ax, ay, az, aw, bx, by, bz, bw)``
    """
    n_args = len(args)
    if n_args == 2 and isinstance(args[0], Quaternion) and isinstance(args[1], Quaternion):
        a: Quaternion = args[0]
        b: Quaternion = args[1]
        ax, ay, az, aw = a.x, a.y, a.z, a.w
        bx, by, bz, bw = b.x, b.y, b.z, b.w
        rw = abs(aw * bw + ax * bx + ay * by + az * bz)
        rx = aw * bx - ax * bw - ay * bz + az * by
        ry = aw * by + ax * bz - ay * bw - az * bx
        rz = aw * bz - ax * by + ay * bx - az * bw
        return 2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), rw) * RAD_TO_DEG

    if n_args == 2 and isinstance(args[0], Quaternion):
        q: Quaternion = args[0]
        anc = args[1]
        ax, ay, az, aw = q.x, q.y, q.z, q.w
        bx, by, bz, bw = float(anc[0]), float(anc[1]), float(anc[2]), float(anc[3])
    elif n_args == 8:
        ax = float(args[0])
        ay = float(args[1])
        az = float(args[2])
        aw = float(args[3])
        bx = float(args[4])
        by = float(args[5])
        bz = float(args[6])
        bw = float(args[7])
    else:
        raise TypeError(
            "quatAngleDeg expects (Quaternion, Quaternion), (Quaternion, anchor4), or 8 floats"
        )

    na = ax * ax + ay * ay + az * az + aw * aw
    nb = bx * bx + by * by + bz * bz + bw * bw
    denom = math.sqrt(na * nb)
    if not math.isfinite(denom) or denom < 1e-12:
        return 0.0
    d = abs(ax * bx + ay * by + az * bz + aw * bw) / denom
    if d < 0.0:
        d = 0.0
    elif d > 1.0:
        d = 1.0
    ang = 2.0 * math.acos(d) * RAD_TO_DEG
    return ang if math.isfinite(ang) else 0.0


# ---------------------------------------------------------------------------
# Yaw extractors
# ---------------------------------------------------------------------------


def hmdYawRad(*args: Any) -> float:
    """Horizontal yaw in radians from ``Quaternion`` or ``(qx, qy, qz, qw)`` (``IkMath.kt:164-177``)."""
    if len(args) == 1 and isinstance(args[0], Quaternion):
        q: Quaternion = args[0]
        qx, qy, qz, qw = q.x, q.y, q.z, q.w
    elif len(args) == 4:
        qx, qy, qz, qw = float(args[0]), float(args[1]), float(args[2]), float(args[3])
    else:
        raise TypeError("hmdYawRad expects (Quaternion) or (qx, qy, qz, qw)")
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    inv = (1.0 / n) if n > 1e-8 else 1.0
    nx = qx * inv
    ny = qy * inv
    nz = qz * inv
    nw = qw * inv
    fx = 2.0 * (nx * nz + nw * ny)
    fz = 1.0 - 2.0 * (nx * nx + ny * ny)
    return math.atan2(fx, fz)


def hmdYawRadFromMat3(r: np.ndarray | Sequence[float], off: int = 0) -> float | np.ndarray:
    """Pitch/roll-free HMD horizontal yaw from row-major 3x3 matrix (``IkMath.kt:186-195``).

    Supports flat 9+ arrays (with ``off``), single ``(3, 3)``, or batched ``(..., 3, 3)``.
    """
    arr = np.asarray(r, dtype=np.float64)
    if arr.ndim >= 2 and arr.shape[-2:] == (3, 3) and off == 0:
        if arr.ndim == 2:
            r01, r02 = float(arr[0, 1]), float(arr[0, 2])
            r12 = float(arr[1, 2])
            r21, r22 = float(arr[2, 1]), float(arr[2, 2])
            fx = -r02
            fz = -r22
            hn = math.hypot(fx, fz)
            yf = math.atan2(-fx, -fz)
            yb = math.atan2(r01, r21) if (-r12 > 0.0) else math.atan2(-r01, -r21)
            return float(wrapRad(yf if hn >= 0.25 else yb))
        # Vectorized batch (..., 3, 3)
        fx = -arr[..., 0, 2]
        fz = -arr[..., 2, 2]
        hn = np.hypot(fx, fz)
        ux = arr[..., 0, 1]
        uz = arr[..., 2, 1]
        yf = np.arctan2(-fx, -fz)
        yb = np.where(-arr[..., 1, 2] > 0.0, np.arctan2(ux, uz), np.arctan2(-ux, -uz))
        return wrapRad(np.where(hn >= 0.25, yf, yb))

    fx = -float(arr[off + 2])
    fz = -float(arr[off + 8])
    hn = math.hypot(fx, fz)
    ux = float(arr[off + 1])
    uz = float(arr[off + 7])
    yf = math.atan2(-fx, -fz)
    yb = math.atan2(ux, uz) if (-float(arr[off + 5]) > 0.0) else math.atan2(-ux, -uz)
    return float(wrapRad(yf if hn >= 0.25 else yb))


def verticalYawRadFromMat3(r9: np.ndarray | Sequence[float], off: int = 0) -> float | np.ndarray:
    """Frobenius-guarded vertical yaw in radians from row-major 3x3 matrix (``IkMath.kt:203-207``)."""
    arr = np.asarray(r9, dtype=np.float64)
    if arr.ndim >= 2 and arr.shape[-2:] == (3, 3) and off == 0:
        if arr.ndim == 2:
            s = float(arr[0, 2] - arr[2, 0])
            c = float(arr[0, 0] + arr[2, 2])
            return 0.0 if (s * s + c * c < 1e-12) else math.atan2(s, c)
        s = arr[..., 0, 2] - arr[..., 2, 0]
        c = arr[..., 0, 0] + arr[..., 2, 2]
        return np.where(s * s + c * c < 1e-12, 0.0, np.arctan2(s, c))

    s = float(arr[off + 2]) - float(arr[off + 6])
    c = float(arr[off + 0]) + float(arr[off + 8])
    return 0.0 if (s * s + c * c < 1e-12) else math.atan2(s, c)


def verticalYawDegFromMat3(r9: np.ndarray | Sequence[float], off: int = 0) -> float | np.ndarray:
    """Frobenius-guarded vertical yaw in degrees from row-major 3x3 matrix (``IkMath.kt:212``)."""
    return verticalYawRadFromMat3(r9, off) * RAD_TO_DEG


# ---------------------------------------------------------------------------
# 2x2 Scatter SVD
# ---------------------------------------------------------------------------


def svd2x2ScatterInto(
    sxx: float,
    sxz: float,
    szz: float,
    out4: np.ndarray,
) -> np.ndarray:
    """Closed-form 2x2 symmetric scatter SVD writing ``[cos, sin, lam1, lam0]`` (``IkMath.kt:216-227``)."""
    tr = float(sxx) + float(szz)
    diff = float(sxx) - float(szz)
    disc = math.hypot(diff, 2.0 * float(sxz))
    lam1 = max(0.0, 0.5 * (tr + disc))
    lam0 = max(0.0, 0.5 * (tr - disc))
    theta = 0.5 * math.atan2(2.0 * float(sxz), diff)
    out4[0] = math.cos(theta)
    out4[1] = math.sin(theta)
    out4[2] = lam1
    out4[3] = lam0
    return out4


def svd2x2Scatter(sxx: float, sxz: float, szz: float) -> np.ndarray:
    """2x2 scatter SVD returning ``[cos(theta), sin(theta), planarity]`` (``IkMath.kt:230-235``)."""
    out4 = np.empty(4, dtype=np.float64)
    svd2x2ScatterInto(sxx, sxz, szz, out4)
    planarity = (math.sqrt(out4[2]) / max(math.sqrt(out4[3]), 1e-6)) if out4[2] > 1e-12 else 0.0
    return np.array((out4[0], out4[1], planarity), dtype=np.float64)


# ---------------------------------------------------------------------------
# Sorting, percentile, median (NumPy C implementations)
# ---------------------------------------------------------------------------


def sortInPlace(buf: np.ndarray, count: int | None = None) -> None:
    """In-place ascending sort on prefix ``buf[:count]`` (``IkMath.kt:239``)."""
    # Kotlin IkMath.sortInPlace -> np.ndarray.sort
    n = buf.size if count is None else int(count)
    if n <= 1:
        return
    buf[:n].sort(kind="quicksort")


def percentileSorted(sorted_arr: np.ndarray, count: int, pct: float) -> float:
    """Linearly interpolated percentile on pre-sorted prefix (``IkMath.kt:293-301``)."""
    n = int(count)
    if n <= 0:
        return 0.0
    if n == 1:
        return float(sorted_arr[0])
    pos = (float(pct) / 100.0) * (n - 1)
    lo = int(pos)
    if lo < 0:
        lo = 0
    elif lo > n - 1:
        lo = n - 1
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_arr[lo]) * (1.0 - frac) + float(sorted_arr[hi]) * frac


def medianInPlace(buf: np.ndarray, count: int | None = None) -> float:
    """In-place median of ``buf[:count]`` preserving Kotlin in-place sort side effect (``IkMath.kt:305``)."""
    # Kotlin IkMath.medianInPlace -> np.median (with in-place sort to match Kotlin contract)
    n = buf.size if count is None else int(count)
    if n <= 0:
        return 0.0
    if n == 1:
        return float(buf[0])
    buf[:n].sort(kind="quicksort")
    mid = n >> 1
    if (n & 1) == 1:
        return float(buf[mid])
    return 0.5 * (float(buf[mid - 1]) + float(buf[mid]))


def medianSmall(vals: np.ndarray, count: int | None = None) -> float:
    """Non-mutating median of ``vals[:count]`` (``IkMath.kt:314``)."""
    # Kotlin IkMath.medianSmall -> np.median
    n = len(vals) if count is None else int(count)
    if n <= 0:
        return 0.0
    if n == 1:
        return float(vals[0])
    return float(np.median(np.asarray(vals[:n], dtype=np.float64)))


# ---------------------------------------------------------------------------
# Huber-IRLS 2D horizontal yaw alignment (vectorized NumPy)
# ---------------------------------------------------------------------------


def _zero_out2(out_info2: np.ndarray | None) -> float:
    if out_info2 is not None:
        out_info2[0] = 0.0
        out_info2[1] = 0.0
    return 0.0


def huber2dYawAlignInto(
    tx: np.ndarray,
    tz: np.ndarray,
    sx: np.ndarray,
    sz: np.ndarray,
    count: int,
    actIdx: np.ndarray | None = None,
    w: np.ndarray | None = None,
    deltaHub: float = 0.5,
    nIter: int = 6,
    magThresh: float = 0.25,
    outInfo2: np.ndarray | None = None,
) -> float:
    """Vectorized Huber-IRLS 2D horizontal yaw alignment ``R_y(theta) * s ~= t`` (``IkMath.kt:334-383``)."""
    # Kotlin IkMath.huber2dYawAlignInto -> vectorized NumPy Huber IRLS
    n = int(count)
    if n < 8:
        return _zero_out2(outInfo2)
    safe_delta = float(deltaHub) if (math.isfinite(deltaHub) and deltaHub > 1e-6) else 0.5
    mag_thresh_sq = float(magThresh) * float(magThresh)

    tx_s = np.asarray(tx[:n], dtype=np.float64)
    tz_s = np.asarray(tz[:n], dtype=np.float64)
    sx_s = np.asarray(sx[:n], dtype=np.float64)
    sz_s = np.asarray(sz[:n], dtype=np.float64)

    finite_mask = (
        np.isfinite(tx_s) & np.isfinite(tz_s) & np.isfinite(sx_s) & np.isfinite(sz_s)
    )
    m2 = tx_s * tx_s + tz_s * tz_s + sx_s * sx_s + sz_s * sz_s
    active = finite_mask & (m2 > mag_thresh_sq)
    idx = np.flatnonzero(active)
    n_act = int(idx.size)
    if n_act < 8:
        return _zero_out2(outInfo2)

    if actIdx is not None and actIdx.size >= n_act:
        actIdx[:n_act] = idx

    tx_a = tx_s[idx]
    tz_a = tz_s[idx]
    sx_a = sx_s[idx]
    sz_a = sz_s[idx]
    dot_terms = tx_a * sx_a + tz_a * sz_a
    crs_terms = sz_a * tx_a - sx_a * tz_a

    weights = np.ones(n_act, dtype=np.float64)
    theta = 0.0
    for _ in range(int(nIter)):
        dot_val = float(np.dot(weights, dot_terms))
        crs_val = float(np.dot(weights, crs_terms))
        if not (math.isfinite(dot_val) and math.isfinite(crs_val)):
            return _zero_out2(outInfo2)
        theta = math.atan2(crs_val, dot_val)
        c = math.cos(theta)
        s = math.sin(theta)
        rx = (c * sx_a + s * sz_a) - tx_a
        rz = (-s * sx_a + c * sz_a) - tz_a
        res = np.hypot(rx, rz)
        weights = 1.0 / np.maximum(safe_delta, res)

    if w is not None and w.size >= n_act:
        w[:n_act] = weights

    c = math.cos(theta)
    s = math.sin(theta)
    info = float(
        np.dot(
            weights,
            tx_a * (c * sx_a + s * sz_a) + tz_a * (-s * sx_a + c * sz_a),
        )
    )
    if not (math.isfinite(theta) and math.isfinite(info)):
        return _zero_out2(outInfo2)
    if outInfo2 is not None:
        outInfo2[0] = theta
        outInfo2[1] = max(0.0, info)
    return theta


def huber2dYawAlign(
    tx: np.ndarray,
    tz: np.ndarray,
    sx: np.ndarray,
    sz: np.ndarray,
    count: int | None = None,
    deltaHub: float = 0.5,
    nIter: int = 6,
    magThresh: float = 0.25,
    outInfo2: np.ndarray | None = None,
) -> float:
    """Convenience Huber-IRLS 2D yaw alignment (``IkMath.kt:388-391``)."""
    n = len(tx) if count is None else int(count)
    if n < 8:
        return _zero_out2(outInfo2)
    return huber2dYawAlignInto(
        tx, tz, sx, sz, n, None, None, deltaHub, nIter, magThresh, outInfo2
    )


# ---------------------------------------------------------------------------
# Finiteness & kinematic helpers
# ---------------------------------------------------------------------------


def isFiniteVec3(v: Vector3) -> bool:
    return math.isfinite(v.x) and math.isfinite(v.y) and math.isfinite(v.z)


def isFiniteXYZ(x: float, y: float, z: float) -> bool:
    return math.isfinite(x) and math.isfinite(y) and math.isfinite(z)


def isFiniteNonZeroQuat(q: Quaternion, minNormSq: float = 1e-24) -> bool:
    n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    return math.isfinite(n2) and n2 > minNormSq


def angSpeedDegFlat(
    rA: np.ndarray,
    offA: int,
    rB: np.ndarray,
    offB: int,
    dt: float,
) -> float:
    """Angular speed in deg/s between two flat 3x3 rotation matrices (``IkMath.kt:413-426``)."""
    tr = float(
        np.dot(
            np.asarray(rA[offA : offA + 9], dtype=np.float64),
            np.asarray(rB[offB : offB + 9], dtype=np.float64),
        )
    )
    cos_a = (tr - 1.0) * 0.5
    if cos_a < -1.0:
        cos_a = -1.0
    elif cos_a > 1.0:
        cos_a = 1.0
    return math.acos(cos_a) * RAD_TO_DEG / max(float(dt), 1e-3)


def cosTiltRelativeFlat(
    curR: np.ndarray,
    offCur: int,
    refR: np.ndarray | None,
    offRef: int = 0,
) -> float:
    """Cosine of relative tilt angle (``IkMath.kt:429``)."""
    if refR is None:
        val = float(curR[offCur + 4])
    else:
        val = (
            float(curR[offCur + 3]) * float(refR[offRef + 3])
            + float(curR[offCur + 4]) * float(refR[offRef + 4])
            + float(curR[offCur + 5]) * float(refR[offRef + 5])
        )
    if val < -1.0:
        return -1.0
    if val > 1.0:
        return 1.0
    return val


# ---------------------------------------------------------------------------
# Symmetric eigensolver (np.linalg.eigh)
# ---------------------------------------------------------------------------


def _write_identity_flat(out_flat: np.ndarray, n: int) -> None:
    out_flat[: n * n] = 0.0
    out_flat[: n * n : n + 1] = 1.0


def cyclicJacobiSymmetric(
    n: int,
    aFlat: np.ndarray,
    aOff: int = 0,
    outEigs: np.ndarray | None = None,
    workA: np.ndarray | None = None,
    outVFlat: np.ndarray | None = None,
    ascending: bool = True,
    maxSweeps: int = 20,
) -> bool:
    """Symmetric ``n x n`` eigensolver ``A = V diag(outEigs) V^T`` (``IkMath.kt:445-573``).

    Writes sorted eigenvalues to ``outEigs[:n]`` (ascending if ``ascending=True``,
    descending otherwise) and column-wise unit eigenvectors to
    ``outVFlat[row * n + col]`` when provided.
    """
    # Kotlin IkMath.cyclicJacobiSymmetric -> np.linalg.eigh
    n_i = int(n)
    a_off = int(aOff)
    if n_i <= 0 or a_off < 0 or int(maxSweeps) <= 0:
        return False
    nn = n_i * n_i
    if outEigs is None or aFlat.size < a_off + nn or outEigs.size < n_i:
        return False
    if workA is not None and workA.size < nn:
        return False
    if outVFlat is not None and outVFlat.size < nn:
        return False

    a_mat = np.asarray(aFlat[a_off : a_off + nn], dtype=np.float64).reshape((n_i, n_i))
    a_sym = 0.5 * (a_mat + a_mat.T)
    if not bool(np.all(np.isfinite(a_sym))):
        outEigs[:n_i] = 0.0
        if outVFlat is not None:
            _write_identity_flat(outVFlat, n_i)
        return False

    try:
        if outVFlat is not None:
            eigs, vecs = np.linalg.eigh(a_sym)
        else:
            eigs = np.linalg.eigvalsh(a_sym)
            vecs = None
    except np.linalg.LinAlgError:
        outEigs[:n_i] = 0.0
        if outVFlat is not None:
            _write_identity_flat(outVFlat, n_i)
        return False

    if not bool(np.all(np.isfinite(eigs))):
        outEigs[:n_i] = 0.0
        if outVFlat is not None:
            _write_identity_flat(outVFlat, n_i)
        return False

    if not ascending:
        eigs = eigs[::-1]
        if vecs is not None:
            vecs = vecs[:, ::-1]

    outEigs[:n_i] = eigs
    if outVFlat is not None and vecs is not None:
        outVFlat[:nn] = vecs.reshape(nn)
    return True


# ---------------------------------------------------------------------------
# SO(3) Procrustes projection (np.linalg.svd)
# ---------------------------------------------------------------------------


def _write_identity3(out9: np.ndarray, off: int) -> None:
    out9[off + 0] = 1.0
    out9[off + 1] = 0.0
    out9[off + 2] = 0.0
    out9[off + 3] = 0.0
    out9[off + 4] = 1.0
    out9[off + 5] = 0.0
    out9[off + 6] = 0.0
    out9[off + 7] = 0.0
    out9[off + 8] = 1.0


def projectToSo3InPlace(
    m9: np.ndarray,
    mOff: int,
    out9: np.ndarray,
    outOff: int,
    workMtM9: np.ndarray | None = None,
    workA9: np.ndarray | None = None,
    workV9: np.ndarray | None = None,
    workEigs3: np.ndarray | None = None,
) -> bool:
    """Closest proper rotation in SO(3) (Kabsch / Umeyama) with rank >= 2 guard (``IkMath.kt:585-698``)."""
    # Kotlin IkMath.projectToSo3InPlace -> np.linalg.svd
    m_off = int(mOff)
    o_off = int(outOff)
    mat = np.asarray(m9[m_off : m_off + 9], dtype=np.float64).reshape((3, 3))
    if not bool(np.all(np.isfinite(mat))):
        _write_identity3(out9, o_off)
        return False
    try:
        u, s, vt = np.linalg.svd(mat)
    except np.linalg.LinAlgError:
        _write_identity3(out9, o_off)
        return False
    if s[0] <= 1e-9 or s[1] <= 1e-9:
        _write_identity3(out9, o_off)
        return False
    r = u @ vt
    if float(np.linalg.det(r)) < 0.0:
        u[:, 2] = -u[:, 2]
        r = u @ vt
    if not bool(np.all(np.isfinite(r))):
        _write_identity3(out9, o_off)
        return False
    out9[o_off : o_off + 9] = r.ravel()
    return True


def projectToSo3(m9: np.ndarray | Sequence[float]) -> np.ndarray:
    """Closest proper rotation matrix in SO(3) as flat ``(9,)`` array (``IkMath.kt:714-739``)."""
    # Kotlin IkMath.projectToSo3 -> np.linalg.svd
    mat = np.asarray(m9, dtype=np.float64).reshape((3, 3))
    u, _, vt = np.linalg.svd(mat)
    r = u @ vt
    if float(np.linalg.det(r)) < 0.0:
        u[:, 2] = -u[:, 2]
        r = u @ vt
    return r.ravel().copy()


def meanRotationSo3(mats: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    """Chordal mean rotation projected onto SO(3) (``IkMath.kt:742-749``)."""
    # Kotlin IkMath.meanRotationSo3 -> np.sum + projectToSo3
    if len(mats) == 0:
        return np.array((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), dtype=np.float64)
    arr = np.asarray(mats, dtype=np.float64)
    summed = np.sum(arr.reshape((-1, 9)), axis=0)
    return projectToSo3(summed)


# ---------------------------------------------------------------------------
# Linear & SPD Cholesky solvers (scipy.linalg)
# ---------------------------------------------------------------------------


def solveLinearSystem(
    a: np.ndarray,
    b: np.ndarray,
    fallback: np.ndarray,
) -> np.ndarray:
    """Solve ``A x = b`` via Cholesky with LU fallback (``IkMath.kt:753-765``)."""
    # Kotlin IkMath.solveLinearSystem -> scipy.linalg.cho_solve / np.linalg.solve
    a_mat = np.asarray(a, dtype=np.float64)
    b_vec = np.asarray(b, dtype=np.float64)
    try:
        cf = sp_linalg.cho_factor(a_mat, lower=True, check_finite=True)
        x = sp_linalg.cho_solve(cf, b_vec, check_finite=True)
        if bool(np.all(np.isfinite(x))):
            return x
    except (sp_linalg.LinAlgError, ValueError):
        pass
    try:
        x = np.linalg.solve(a_mat, b_vec)
        if bool(np.all(np.isfinite(x))):
            return x
    except (np.linalg.LinAlgError, ValueError):
        pass
    return np.asarray(fallback, dtype=np.float64).copy()


def _cholesky_clamped_fallback(
    n: int,
    a_sym: np.ndarray,
    b_vec: np.ndarray,
    x_out: np.ndarray,
    l_flat: np.ndarray,
    reg_eps: float,
) -> bool:
    """Exact Kotlin pivot-clamped Cholesky fallback when ``d <= regEps`` (``IkMath.kt:796-857``)."""
    l_mat = np.zeros((n, n), dtype=np.float64)
    sqrt_reg = math.sqrt(reg_eps)
    for i in range(n):
        diag_sum = float(np.dot(l_mat[i, :i], l_mat[i, :i])) if i > 0 else 0.0
        d = float(a_sym[i, i]) - diag_sum
        if not math.isfinite(d):
            x_out[:n] = 0.0
            return False
        l_ii = math.sqrt(d) if d > reg_eps else sqrt_reg
        if not math.isfinite(l_ii) or l_ii <= 0.0:
            x_out[:n] = 0.0
            return False
        l_mat[i, i] = l_ii
        if i + 1 < n:
            if i > 0:
                s = l_mat[i + 1 :, :i] @ l_mat[i, :i]
            else:
                s = 0.0
            col = (a_sym[i + 1 :, i] - s) * (1.0 / l_ii)
            if not bool(np.all(np.isfinite(col))):
                x_out[:n] = 0.0
                return False
            l_mat[i + 1 :, i] = col

    try:
        x = sp_linalg.cho_solve((l_mat, True), b_vec, check_finite=True)
    except (sp_linalg.LinAlgError, ValueError):
        x_out[:n] = 0.0
        return False
    if not bool(np.all(np.isfinite(x))):
        x_out[:n] = 0.0
        return False
    l_flat[: n * n] = l_mat.ravel()
    x_out[:n] = x
    return True


def solveSpdCholeskyInPlace(
    n: int,
    aFlat: np.ndarray,
    b: np.ndarray,
    xOut: np.ndarray,
    lFlat: np.ndarray,
    regEps: float = 1e-12,
) -> bool:
    """In-place SPD Cholesky ``A = L L^T`` solver matching Kotlin semantics (``IkMath.kt:773-858``).

    Symmetrizes ``aFlat`` internally, writes lower factor ``L`` into ``lFlat``,
    writes solution into ``xOut``, and returns ``False`` (zeroing ``xOut[:n]``)
    on invalid dims, non-positive ``regEps``, or non-finite inputs/intermediates.
    """
    # Kotlin IkMath.solveSpdCholeskyInPlace -> direct LAPACK dpotrf / dpotrs
    n_i = int(n)
    reg = float(regEps)
    if n_i <= 0 or not math.isfinite(reg) or reg <= 0.0:
        return False
    nn = n_i * n_i
    if aFlat.size < nn or b.size < n_i or xOut.size < n_i or lFlat.size < nn:
        return False

    b_vec = b[:n_i] if (isinstance(b, np.ndarray) and b.dtype == np.float64) else np.asarray(b[:n_i], dtype=np.float64)
    a_raw = aFlat[:nn] if (isinstance(aFlat, np.ndarray) and aFlat.dtype == np.float64) else np.asarray(aFlat[:nn], dtype=np.float64)
    if not (np.isfinite(b_vec).all() and np.isfinite(a_raw).all()):
        xOut[:n_i] = 0.0
        return False

    a_mat = a_raw.reshape((n_i, n_i))
    a_sym = 0.5 * (a_mat + a_mat.T)
    sqrt_reg = math.sqrt(reg)

    l_mat, info = _lapack_dpotrf(a_sym, lower=1, clean=1, overwrite_a=0)
    if info == 0 and np.isfinite(l_mat).all() and float(l_mat.diagonal().min()) > sqrt_reg:
        x, info2 = _lapack_dpotrs(l_mat, b_vec, lower=1, overwrite_b=0)
        if info2 == 0 and np.isfinite(x).all():
            lFlat[:nn] = l_mat.ravel()
            xOut[:n_i] = x
            return True
        lFlat[:nn] = 0.0
        xOut[:n_i] = 0.0
        return False

    lFlat[:nn] = 0.0
    return _cholesky_clamped_fallback(n_i, a_sym, b_vec, xOut, lFlat, reg)


def invertSpdDiagFromCholesky(
    n: int,
    lFlat: np.ndarray,
    outDiagInv: np.ndarray,
    scratchZ: np.ndarray | None = None,
) -> np.ndarray:
    """Exact inverse diagonal ``(A^{-1})_{kk}`` from lower Cholesky ``L`` (``IkMath.kt:865-885``)."""
    # Kotlin IkMath.invertSpdDiagFromCholesky -> direct LAPACK dtrtrs
    n_i = int(n)
    if n_i <= 0:
        return outDiagInv
    l_mat = (
        lFlat[: n_i * n_i]
        if (isinstance(lFlat, np.ndarray) and lFlat.dtype == np.float64)
        else np.asarray(lFlat[: n_i * n_i], dtype=np.float64)
    ).reshape((n_i, n_i))
    eye_n = _EYE_F_CACHE[n_i] if n_i < len(_EYE_F_CACHE) else np.eye(n_i, dtype=np.float64, order="F")
    l_inv, _info = _lapack_dtrtrs(l_mat, eye_n, lower=1, trans=0, unitdiag=0, overwrite_b=0)
    if _info != 0:
        raise sp_linalg.LinAlgError("Singular triangular matrix in invertSpdDiagFromCholesky")
    outDiagInv[:n_i] = np.einsum("ij,ij->j", l_inv, l_inv)
    return outDiagInv


# ---------------------------------------------------------------------------
# Zero-phase exact non-uniform-dt filters & non-uniform central differences
# ---------------------------------------------------------------------------


class ZpFilterScratch:
    """Reusable scratch workspace mirroring ``IkMath.ZpFilterScratch`` (``IkMath.kt:891-930``)."""

    __slots__ = (
        "min_cap",
        "dts",
        "t_ext",
        "t_ext_rev",
        "x_ext",
        "fwd",
        "in_slice",
        "pass1_slice",
        "filt_slice",
        "d2_slice",
        "state_y",
        "state_v",
        "_hs_plan_cache",
        "_hs_work",
    )

    def __init__(self, minCap: int = 0) -> None:
        self.min_cap: int = int(minCap)
        self.dts: np.ndarray = np.empty(0, dtype=np.float64)
        self.t_ext: np.ndarray = np.empty(0, dtype=np.float64)
        self.t_ext_rev: np.ndarray = np.empty(0, dtype=np.float64)
        self.x_ext: np.ndarray = np.empty(0, dtype=np.float64)
        self.fwd: np.ndarray = np.empty(0, dtype=np.float64)
        self.in_slice: np.ndarray = np.empty(0, dtype=np.float64)
        self.pass1_slice: np.ndarray = np.empty(0, dtype=np.float64)
        self.filt_slice: np.ndarray = np.empty(0, dtype=np.float64)
        self.d2_slice: np.ndarray = np.empty(0, dtype=np.float64)
        self.state_y: np.ndarray = np.zeros(3, dtype=np.float64)
        self.state_v: np.ndarray = np.zeros(3, dtype=np.float64)
        self._hs_plan_cache: dict[tuple[int, float, float, float], tuple[Any, ...]] = {}
        self._hs_work: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def ensureDts(self, n: int) -> np.ndarray:
        cap_dts = max(1, max(int(n), self.min_cap) - 1)
        if self.dts.size < cap_dts:
            self.dts = np.empty(cap_dts, dtype=np.float64)
        return self.dts

    def ensureExt(self, n: int, nExt: int, sliceW: int) -> None:
        self.ensureDts(n)
        cap_ext = max(int(nExt), self.min_cap + 128) if self.min_cap > 0 else int(nExt)
        if self.t_ext.size < cap_ext:
            self.t_ext = np.empty(cap_ext, dtype=np.float64)
        if self.t_ext_rev.size < cap_ext:
            self.t_ext_rev = np.empty(cap_ext, dtype=np.float64)
        need_ext = cap_ext * int(sliceW)
        if self.x_ext.size < need_ext:
            self.x_ext = np.empty(need_ext, dtype=np.float64)
        if self.fwd.size < need_ext:
            self.fwd = np.empty(need_ext, dtype=np.float64)
        if self.state_y.size < int(sliceW):
            self.state_y = np.zeros(int(sliceW), dtype=np.float64)
        if self.state_v.size < int(sliceW):
            self.state_v = np.zeros(int(sliceW), dtype=np.float64)

    def ensureSlice(self, n: int, sliceW: int, needD2: bool) -> None:
        cap_n = max(int(n), self.min_cap)
        need = cap_n * int(sliceW)
        if self.in_slice.size < need:
            self.in_slice = np.empty(need, dtype=np.float64)
        if self.pass1_slice.size < need:
            self.pass1_slice = np.empty(need, dtype=np.float64)
        if self.filt_slice.size < need:
            self.filt_slice = np.empty(need, dtype=np.float64)
        if needD2 and self.d2_slice.size < need:
            self.d2_slice = np.empty(need, dtype=np.float64)

    ensure_dts = ensureDts
    ensure_ext = ensureExt
    ensure_slice = ensureSlice


def _damp2_exact_forward_2d(
    x_2d: np.ndarray,
    t: np.ndarray,
    tau_s: float,
    zeta: float,
    gap_reset_s: float,
) -> np.ndarray:
    """Vectorized associative prefix-scan solver for Kotlin ``damp2ExactForward`` (``IkMath.kt:937-1024``).

    Exact continuous-time ZOH trapezoidal 2nd-order state transition on arbitrary
    variable ``dt`` with gap resets (``dt <= 0`` or ``dt > gap_reset_s``). Runs in
    ``O(log2(n))`` vectorized NumPy doubling steps instead of an ``O(n)`` Python loop.
    """
    # Kotlin IkMath.damp2ExactForward -> vectorized NumPy 2x2 associative prefix scan
    n, d = x_2d.shape
    if n <= 0 or d <= 0:
        return np.empty((max(0, n), max(0, d)), dtype=np.float64)
    if tau_s <= 1e-6 or n == 1:
        return x_2d.copy()

    wn = 1.0 / tau_s
    wn2 = wn * wn
    sig = zeta * wn
    underdamped = zeta < 0.999

    dt = np.diff(t[:n])
    is_gap = (dt <= 0.0) | (dt > gap_reset_s)
    dt_c = np.clip(dt, 1e-6, gap_reset_s)

    if underdamped:
        wd = wn * math.sqrt(max(1e-8, 1.0 - zeta * zeta))
        ex = np.exp(-sig * dt_c)
        cd = np.cos(wd * dt_c)
        sd = np.sin(wd * dt_c)
        sig_over_wd = sig / wd
        c_ee = ex * (cd + sig_over_wd * sd)
        c_ev = ex * (sd / wd)
        c_ve = ex * ((-sig * sig_over_wd - wd) * sd)
        c_vv = ex * (cd - sig_over_wd * sd)
    else:
        ex = np.exp(-wn * dt_c)
        wn_dt = wn * dt_c
        c_ee = ex * (1.0 + wn_dt)
        c_ev = ex * dt_c
        c_ve = ex * (-wn2 * dt_c)
        c_vv = ex * (1.0 - wn_dt)

    # Exact sequential 2x2 recurrence via LAPACK unit-diagonal lower banded solve (dtbtrs).
    # Splitting on gap indices guarantees NaN/Inf before a gap reset never propagates
    # across the reset boundary (0.0 * NaN = NaN).
    return _solve_damp2_dtbtrs(x_2d, is_gap, c_ee, c_ev, c_ve, c_vv)


def _solve_damp2_dtbtrs_contiguous(
    x_2d: np.ndarray,
    c_ee: np.ndarray,
    c_ev: np.ndarray,
    c_ve: np.ndarray,
    c_vv: np.ndarray,
) -> np.ndarray:
    """Run exact gap-free 2x2 ZOH recurrence via LAPACK ``dtbtrs`` (O(n) compiled)."""
    n, d = x_2d.shape
    if n <= 1 or d <= 0:
        return x_2d.copy()
    ab = np.zeros((4, 2 * n), dtype=np.float64, order="F")
    ab[0, :] = 1.0
    ab[2, 0 : 2 * n - 2 : 2] = -c_ee
    ab[1, 1 : 2 * n - 1 : 2] = -c_ev
    ab[3, 0 : 2 * n - 2 : 2] = -c_ve
    ab[2, 1 : 2 * n - 1 : 2] = -c_vv
    rhs = np.empty((2 * n, d), dtype=np.float64, order="F")
    rhs[0] = x_2d[0]
    rhs[1] = 0.0
    uk = 0.5 * (x_2d[:-1] + x_2d[1:])
    rhs[2::2] = (1.0 - c_ee)[:, None] * uk
    rhs[3::2] = (-c_ve)[:, None] * uk
    z, _info = _lapack_dtbtrs(ab, rhs, uplo="L", trans="N", diag="U", overwrite_b=1)
    return z[0::2]


def _solve_damp2_dtbtrs(
    x_2d: np.ndarray,
    is_gap: np.ndarray,
    c_ee: np.ndarray,
    c_ev: np.ndarray,
    c_ve: np.ndarray,
    c_vv: np.ndarray,
) -> np.ndarray:
    """Exact variable-dt 2x2 ZOH recurrence with NaN-safe gap resets via LAPACK ``dtbtrs``."""
    n, d = x_2d.shape
    if n <= 1 or d <= 0:
        return x_2d.copy()
    gaps = np.flatnonzero(is_gap)
    if gaps.size == 0:
        return _solve_damp2_dtbtrs_contiguous(x_2d, c_ee, c_ev, c_ve, c_vv)
    out = np.empty((n, d), dtype=np.float64)
    start = 0
    for g in gaps:
        end = int(g) + 1
        if end - start <= 1:
            out[start:end] = x_2d[start:end]
        else:
            out[start:end] = _solve_damp2_dtbtrs_contiguous(
                x_2d[start:end],
                c_ee[start : end - 1],
                c_ev[start : end - 1],
                c_ve[start : end - 1],
                c_vv[start : end - 1],
            )
        start = end
    if n - start <= 1:
        out[start:n] = x_2d[start:n]
    else:
        out[start:n] = _solve_damp2_dtbtrs_contiguous(
            x_2d[start:n],
            c_ee[start : n - 1],
            c_ev[start : n - 1],
            c_ve[start : n - 1],
            c_vv[start : n - 1],
        )
    return out


def _to_2d_view(arr: np.ndarray, n: int, d: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        return a[:n, :d]
    return a[: n * d].reshape((n, d))


def _write_2d_out(out: np.ndarray | None, data_2d: np.ndarray, n: int, d: int) -> np.ndarray:
    if out is None:
        return data_2d.reshape(n * d) if data_2d.ndim == 2 else data_2d
    if out.ndim == 2:
        out[:n, :d] = data_2d
    else:
        out[: n * d] = data_2d.ravel()
    return out


def zpFiltFiltExact(
    x: np.ndarray,
    n: int,
    d: int,
    t: np.ndarray,
    tauS: float,
    zeta: float = DEFAULT_ZETA,
    gapResetS: float = DEFAULT_GAP_RESET_S,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-phase continuous-state forward-backward filter (``IkMath.kt:1033-1181``).

    Accepts either flat 1D ``(n * d,)`` or 2D ``(n, d)`` arrays. Writes to ``out``
    when provided and returns the filtered array (matching input shape if ``out``
    is ``None``).
    """
    n_i = int(n)
    d_i = int(d)
    tau = float(tauS)
    z = float(zeta)
    gap = float(gapResetS)
    x_arr = np.asarray(x, dtype=np.float64)
    x_is_2d = x_arr.ndim == 2

    if n_i <= 0 or d_i <= 0:
        if out is not None:
            return out
        return np.empty((max(0, n_i), max(0, d_i)) if x_is_2d else 0, dtype=np.float64)

    x_2d = _to_2d_view(x_arr, n_i, d_i)
    if n_i < 4 or tau <= 1e-6:
        if out is not None:
            if out is not x:
                _write_2d_out(out, x_2d, n_i, d_i)
            return out
        return x_2d.copy() if x_is_2d else x_2d.ravel().copy()

    t_arr = np.asarray(t[:n_i], dtype=np.float64)
    dts = np.maximum(1e-4, np.diff(t_arr))
    dt_med = float(np.median(dts))
    # Kotlin Double.roundToInt() rounds positive ties half-up: floor(v + 0.5)
    pad = int(math.floor(3.0 * tau / dt_med + 0.5))
    if pad < 1:
        pad = 1
    elif pad > n_i - 1:
        pad = n_i - 1

    n_ext = n_i + 2 * pad
    left_idx = pad - np.arange(pad, dtype=np.intp)
    right_idx = (n_i - 2) - np.arange(pad, dtype=np.intp)

    t_ext = np.empty(n_ext, dtype=np.float64)
    t_first = t_arr[0]
    t_last = t_arr[n_i - 1]
    t_ext[:pad] = t_first - (t_arr[left_idx] - t_first)
    t_ext[pad : pad + n_i] = t_arr
    t_ext[pad + n_i :] = t_last + (t_last - t_arr[right_idx])
    t_ext_rev = -t_ext[::-1]

    x_ext = np.empty((n_ext, d_i), dtype=np.float64)
    x_ext[:pad] = 2.0 * x_2d[0:1] - x_2d[left_idx]
    x_ext[pad : pad + n_i] = x_2d
    x_ext[pad + n_i :] = 2.0 * x_2d[n_i - 1 : n_i] - x_2d[right_idx]

    fwd = _damp2_exact_forward_2d(x_ext, t_ext, tau, z, gap)
    bwd = _damp2_exact_forward_2d(fwd[::-1], t_ext_rev, tau, z, gap)
    res_2d = bwd[::-1][pad : pad + n_i]

    if out is not None:
        return _write_2d_out(out, res_2d, n_i, d_i)
    return res_2d.copy() if x_is_2d else res_2d.ravel().copy()


def _build_hillis_steele_plan(
    t: np.ndarray,
    n: int,
    tau_s: float,
    zeta: float,
    gap_reset_s: float,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]]:
    """Precompute exact 2x2 Hillis-Steele doubling transitions for fixed ``(t, tau, zeta, gap)``."""
    wn = 1.0 / tau_s
    wn2 = wn * wn
    sig = zeta * wn
    underdamped = zeta < 0.999

    dt = np.diff(t[:n])
    is_gap = (dt <= 0.0) | (dt > gap_reset_s)
    dt_c = np.clip(dt, 1e-6, gap_reset_s)

    if underdamped:
        wd = wn * math.sqrt(max(1e-8, 1.0 - zeta * zeta))
        ex = np.exp(-sig * dt_c)
        cd = np.cos(wd * dt_c)
        sd = np.sin(wd * dt_c)
        sig_over_wd = sig / wd
        c_ee = ex * (cd + sig_over_wd * sd)
        c_ev = ex * (sd / wd)
        c_ve = ex * ((-sig * sig_over_wd - wd) * sd)
        c_vv = ex * (cd - sig_over_wd * sd)
    else:
        ex = np.exp(-wn * dt_c)
        wn_dt = wn * dt_c
        c_ee = ex * (1.0 + wn_dt)
        c_ev = ex * dt_c
        c_ve = ex * (-wn2 * dt_c)
        c_vv = ex * (1.0 - wn_dt)

    has_any_gap = bool(np.any(is_gap))
    m00 = np.empty(n, dtype=np.float64)
    m01 = np.empty(n, dtype=np.float64)
    m10 = np.empty(n, dtype=np.float64)
    m11 = np.empty(n, dtype=np.float64)
    m00[0] = 0.0
    m01[0] = 0.0
    m10[0] = 0.0
    m11[0] = 0.0
    if has_any_gap:
        m00[1:] = np.where(is_gap, 0.0, c_ee)
        m01[1:] = np.where(is_gap, 0.0, c_ev)
        m10[1:] = np.where(is_gap, 0.0, c_ve)
        m11[1:] = np.where(is_gap, 0.0, c_vv)
        has_reset = np.zeros(n, dtype=bool)
        has_reset[0] = True
        has_reset[1:] = is_gap
    else:
        m00[1:] = c_ee
        m01[1:] = c_ev
        m10[1:] = c_ve
        m11[1:] = c_vv
        has_reset = None

    steps: list[
        tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]
    ] = []
    stride = 1
    while stride < n:
        a00 = m00[:-stride]
        a01 = m01[:-stride]
        a10 = m10[:-stride]
        a11 = m11[:-stride]
        b00 = m00[stride:].copy()
        b01 = m01[stride:].copy()
        b10 = m10[stride:].copy()
        b11 = m11[stride:].copy()
        if has_reset is not None:
            br_only = has_reset[stride:].copy()
            nhas_reset = br_only | has_reset[:-stride]
            has_reset[stride:] = nhas_reset
            br_col: np.ndarray | None = br_only[:, None]
        else:
            br_col = None
        if not has_any_gap:
            max_b = max(
                float(np.max(np.abs(b00))),
                float(np.max(np.abs(b01))),
                float(np.max(np.abs(b10))),
                float(np.max(np.abs(b11))),
            )
            if max_b < 1e-40:
                break
        steps.append((stride, b00[:, None], b01[:, None], b10[:, None], b11[:, None], br_col))
        nm00 = b00 * a00 + b01 * a10
        nm01 = b00 * a01 + b01 * a11
        nm10 = b10 * a00 + b11 * a10
        nm11 = b10 * a01 + b11 * a11
        m00[stride:] = nm00
        m01[stride:] = nm01
        m10[stride:] = nm10
        m11[stride:] = nm11
        stride <<= 1

    one_minus_cee = (1.0 - c_ee)[:, None]
    neg_cve = (-c_ve)[:, None]
    return has_any_gap, is_gap[:, None] if has_any_gap else is_gap, one_minus_cee, neg_cve, steps


def _apply_hillis_steele_plan(
    x_2d: np.ndarray,
    plan: tuple[bool, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]],
    scratch: ZpFilterScratch | None,
) -> np.ndarray:
    """Apply precomputed Hillis-Steele transition plan with 0-ULP parity to prefix scan."""
    n, d = x_2d.shape
    has_any_gap, gap_col, one_minus_cee, neg_cve, steps = plan

    need = n * d
    if scratch is not None:
        work = scratch._hs_work
        if work is None or work[0].size < need:
            alloc = max(need, work[0].size if work is not None else 0)
            work = (
                np.empty(alloc, dtype=np.float64),
                np.empty(alloc, dtype=np.float64),
                np.empty(alloc, dtype=np.float64),
                np.empty(alloc, dtype=np.float64),
                np.empty(alloc, dtype=np.float64),
            )
            scratch._hs_work = work
        r0 = work[0][:need].reshape((n, d))
        r1 = work[1][:need].reshape((n, d))
        nr0 = work[2][:need].reshape((n, d))
        nr1 = work[3][:need].reshape((n, d))
        tmp = work[4][:need].reshape((n, d))
    else:
        r0 = np.empty((n, d), dtype=np.float64)
        r1 = np.empty((n, d), dtype=np.float64)
        nr0 = np.empty((n, d), dtype=np.float64)
        nr1 = np.empty((n, d), dtype=np.float64)
        tmp = np.empty((n, d), dtype=np.float64)

    r0[0] = x_2d[0]
    r1[0] = 0.0
    uk = 0.5 * (x_2d[:-1] + x_2d[1:])
    if has_any_gap:
        r0[1:] = np.where(gap_col, x_2d[1:], one_minus_cee * uk)
        r1[1:] = np.where(gap_col, 0.0, neg_cve * uk)
    else:
        np.multiply(one_minus_cee, uk, out=r0[1:])
        np.multiply(neg_cve, uk, out=r1[1:])

    _mul = np.multiply
    _add = np.add
    if not has_any_gap:
        for stride, b00, b01, b10, b11, _ in steps:
            ns_l = n - stride
            ar0 = r0[:ns_l]
            ar1 = r1[:ns_l]
            br0 = r0[stride:]
            br1 = r1[stride:]
            nr0_s = nr0[:ns_l]
            nr1_s = nr1[:ns_l]
            tmp_s = tmp[:ns_l]
            _mul(b00, ar0, out=nr0_s)
            _mul(b01, ar1, out=tmp_s)
            _add(nr0_s, tmp_s, out=nr0_s)
            _add(nr0_s, br0, out=nr0_s)
            _mul(b10, ar0, out=nr1_s)
            _mul(b11, ar1, out=tmp_s)
            _add(nr1_s, tmp_s, out=nr1_s)
            _add(nr1_s, br1, out=nr1_s)
            r0[stride:] = nr0_s
            r1[stride:] = nr1_s
    else:
        for stride, b00, b01, b10, b11, br_col in steps:
            ns_l = n - stride
            ar0_s = np.where(br_col, 0.0, r0[:ns_l])
            ar1_s = np.where(br_col, 0.0, r1[:ns_l])
            br0 = r0[stride:]
            br1 = r1[stride:]
            nr0_s = nr0[:ns_l]
            nr1_s = nr1[:ns_l]
            tmp_s = tmp[:ns_l]
            _mul(b00, ar0_s, out=nr0_s)
            _mul(b01, ar1_s, out=tmp_s)
            _add(nr0_s, tmp_s, out=nr0_s)
            _add(nr0_s, br0, out=nr0_s)
            _mul(b10, ar0_s, out=nr1_s)
            _mul(b11, ar1_s, out=tmp_s)
            _add(nr1_s, tmp_s, out=nr1_s)
            _add(nr1_s, br1, out=nr1_s)
            r0[stride:] = nr0_s
            r1[stride:] = nr1_s

    return r0


def _zp_filtfilt_exact_hillis(
    x: np.ndarray,
    n: int,
    d: int,
    t: np.ndarray,
    tauS: float,
    zeta: float,
    gapResetS: float,
    out: np.ndarray | None,
    scratch: ZpFilterScratch | None,
) -> np.ndarray:
    """Zero-phase continuous-state filter using cached 0-ULP Hillis-Steele plans."""
    n_i = int(n)
    d_i = int(d)
    tau = float(tauS)
    z = float(zeta)
    gap = float(gapResetS)
    x_arr = np.asarray(x, dtype=np.float64)
    x_is_2d = x_arr.ndim == 2

    if n_i <= 0 or d_i <= 0:
        if out is not None:
            return out
        return np.empty((max(0, n_i), max(0, d_i)) if x_is_2d else 0, dtype=np.float64)

    x_2d = _to_2d_view(x_arr, n_i, d_i)
    if n_i < 4 or tau <= 1e-6:
        if out is not None:
            if out is not x:
                _write_2d_out(out, x_2d, n_i, d_i)
            return out
        return x_2d.copy() if x_is_2d else x_2d.ravel().copy()

    t_arr = np.asarray(t[:n_i], dtype=np.float64)
    cache_key = (n_i, tau, z, gap)
    cached = scratch._hs_plan_cache.get(cache_key) if scratch is not None else None
    if cached is not None and np.array_equal(t_arr, cached[0]):
        _, pad, left_idx, right_idx, fwd_plan, bwd_plan = cached
    else:
        dts = np.maximum(1e-4, np.diff(t_arr))
        dt_med = float(np.median(dts))
        pad = int(math.floor(3.0 * tau / dt_med + 0.5))
        if pad < 1:
            pad = 1
        elif pad > n_i - 1:
            pad = n_i - 1

        n_ext = n_i + 2 * pad
        left_idx = pad - np.arange(pad, dtype=np.intp)
        right_idx = (n_i - 2) - np.arange(pad, dtype=np.intp)

        t_ext = np.empty(n_ext, dtype=np.float64)
        t_first = t_arr[0]
        t_last = t_arr[n_i - 1]
        t_ext[:pad] = t_first - (t_arr[left_idx] - t_first)
        t_ext[pad : pad + n_i] = t_arr
        t_ext[pad + n_i :] = t_last + (t_last - t_arr[right_idx])
        t_ext_rev = -t_ext[::-1]

        fwd_plan = _build_hillis_steele_plan(t_ext, n_ext, tau, z, gap)
        bwd_plan = _build_hillis_steele_plan(t_ext_rev, n_ext, tau, z, gap)
        if scratch is not None:
            if len(scratch._hs_plan_cache) >= 4:
                scratch._hs_plan_cache.clear()
            scratch._hs_plan_cache[cache_key] = (
                t_arr.copy(),
                pad,
                left_idx,
                right_idx,
                fwd_plan,
                bwd_plan,
            )

    n_ext = n_i + 2 * pad
    x_ext = np.empty((n_ext, d_i), dtype=np.float64)
    x_ext[:pad] = 2.0 * x_2d[0:1] - x_2d[left_idx]
    x_ext[pad : pad + n_i] = x_2d
    x_ext[pad + n_i :] = 2.0 * x_2d[n_i - 1 : n_i] - x_2d[right_idx]

    fwd = _apply_hillis_steele_plan(x_ext, fwd_plan, scratch)
    # Copy reversed view before overwriting scratch._hs_work in backward pass
    fwd_rev = np.ascontiguousarray(fwd[::-1])
    bwd = _apply_hillis_steele_plan(fwd_rev, bwd_plan, scratch)
    res_2d = bwd[::-1][pad : pad + n_i]

    if out is not None:
        return _write_2d_out(out, res_2d, n_i, d_i)
    return res_2d.copy() if x_is_2d else res_2d.ravel().copy()


def zpFiltFiltExactWithScratch(
    x: np.ndarray,
    n: int,
    d: int,
    t: np.ndarray,
    tauS: float,
    zeta: float = DEFAULT_ZETA,
    gapResetS: float = DEFAULT_GAP_RESET_S,
    out: np.ndarray | None = None,
    scratch: ZpFilterScratch | None = None,
    pacer: Any = None,
    paceEpoch: int = 0,
    paceEpochSource: Any = None,
) -> bool:
    """Scratch/pacer-compatible signature mirroring ``IkMath.zpFiltFiltExactWithScratch`` (``IkMath.kt:1051``)."""
    _zp_filtfilt_exact_hillis(x, n, d, t, tauS, zeta, gapResetS, out, scratch)
    return True


def zpFiltFiltQuat(
    qFlat: np.ndarray,
    n: int,
    stride: int,
    offset: int,
    t: np.ndarray,
    tauS: float = DEFAULT_QUAT_TAU_S,
    gapResetS: float = DEFAULT_GAP_RESET_S,
    outQ: np.ndarray | None = None,
    outStride: int | None = None,
    outOffset: int | None = None,
) -> np.ndarray:
    """Hemisphere-aligned zero-phase quaternion smoothing on ``(x, y, z, w)`` buffers (``IkMath.kt:1190-1268``)."""
    n_i = int(n)
    st = int(stride)
    off = int(offset)
    o_st = st if outStride is None else int(outStride)
    o_off = off if outOffset is None else int(outOffset)

    if outQ is None:
        out_arr = np.zeros(max(0, n_i) * o_st, dtype=np.float64)
    else:
        out_arr = outQ
    if n_i <= 0:
        return out_arr

    q_src = np.asarray(qFlat, dtype=np.float64)[: n_i * st].reshape((n_i, st))[:, off : off + 4]
    norms = np.linalg.norm(q_src, axis=1, keepdims=True)
    valid = norms > 1e-12
    qa = np.where(valid, q_src / np.where(valid, norms, 1.0), np.array((0.0, 0.0, 0.0, 1.0)))

    # Sequential hemisphere continuity sign: flip whenever dot(q[i-1], q[i]) < 0
    if n_i > 1:
        dots = np.sum(qa[:-1] * qa[1:], axis=1)
        flips = np.cumsum(dots < 0.0) & 1
        signs = np.ones(n_i, dtype=np.float64)
        signs[1:] = np.where(flips == 1, -1.0, 1.0)
        qa = qa * signs[:, None]

    q_filt = zpFiltFiltExact(qa, n_i, 4, t, tauS, DEFAULT_ZETA, gapResetS)
    f_norms = np.linalg.norm(q_filt, axis=1, keepdims=True)
    f_valid = f_norms > 1e-12
    q_unit = np.where(
        f_valid, q_filt / np.where(f_valid, f_norms, 1.0), np.array((0.0, 0.0, 0.0, 1.0))
    )

    out_view = out_arr[: n_i * o_st].reshape((n_i, o_st))
    out_view[:, o_off : o_off + 4] = q_unit
    return out_arr


def centralDiff1NonUniform(
    y: np.ndarray,
    n: int,
    d: int,
    t: np.ndarray,
    gapResetS: float = DEFAULT_GAP_RESET_S,
    outD1: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized non-uniform centered 1st derivative ``dy/dt`` with gap awareness (``IkMath.kt:1275-1333``)."""
    # Kotlin IkMath.centralDiff1NonUniform -> vectorized NumPy array slicing
    n_i = int(n)
    d_i = int(d)
    gap = float(gapResetS)
    y_arr = np.asarray(y, dtype=np.float64)
    y_is_2d = y_arr.ndim == 2

    if n_i <= 0 or d_i <= 0:
        if outD1 is not None:
            return outD1
        return np.empty((max(0, n_i), max(0, d_i)) if y_is_2d else 0, dtype=np.float64)

    y_2d = _to_2d_view(y_arr, n_i, d_i)
    res = np.zeros((n_i, d_i), dtype=np.float64)
    if n_i == 1:
        if outD1 is not None:
            return _write_2d_out(outD1, res, n_i, d_i)
        return res if y_is_2d else res.ravel()

    t_arr = np.asarray(t[:n_i], dtype=np.float64)
    dt_first = float(t_arr[1] - t_arr[0])
    if 0.0 < dt_first <= gap:
        res[0] = (y_2d[1] - y_2d[0]) * (1.0 / max(dt_first, 1e-4))

    dt_last = float(t_arr[n_i - 1] - t_arr[n_i - 2])
    if 0.0 < dt_last <= gap:
        res[n_i - 1] = (y_2d[n_i - 1] - y_2d[n_i - 2]) * (1.0 / max(dt_last, 1e-4))

    if n_i > 2:
        dt1 = t_arr[1:-1] - t_arr[:-2]
        dt2 = t_arr[2:] - t_arr[1:-1]
        ok1 = (dt1 > 0.0) & (dt1 <= gap)
        ok2 = (dt2 > 0.0) & (dt2 <= gap)
        h1 = np.maximum(dt1, 1e-4)
        h2 = np.maximum(dt2, 1e-4)

        both = ok1 & ok2
        only2 = (~ok1) & ok2
        only1 = ok1 & (~ok2)

        y_prev = y_2d[:-2]
        y_cur = y_2d[1:-1]
        y_next = y_2d[2:]

        c0 = (-h2 / (h1 * (h1 + h2)))[:, None]
        c1 = ((h2 - h1) / (h1 * h2))[:, None]
        c2 = (h1 / (h2 * (h1 + h2)))[:, None]
        d_both = c0 * y_prev + c1 * y_cur + c2 * y_next
        d_fwd = (y_next - y_cur) * (1.0 / h2)[:, None]
        d_bwd = (y_cur - y_prev) * (1.0 / h1)[:, None]

        mid = np.where(
            both[:, None],
            d_both,
            np.where(only2[:, None], d_fwd, np.where(only1[:, None], d_bwd, 0.0)),
        )
        res[1:-1] = mid

    if outD1 is not None:
        return _write_2d_out(outD1, res, n_i, d_i)
    return res if y_is_2d else res.ravel()


def centralDiff2NonUniform(
    y: np.ndarray,
    n: int,
    d: int,
    t: np.ndarray,
    gapResetS: float = DEFAULT_GAP_RESET_S,
    outD2: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized non-uniform centered 2nd derivative ``d2y/dt2`` with gap awareness (``IkMath.kt:1340-1386``)."""
    # Kotlin IkMath.centralDiff2NonUniform -> vectorized NumPy array slicing
    n_i = int(n)
    d_i = int(d)
    gap = float(gapResetS)
    y_arr = np.asarray(y, dtype=np.float64)
    y_is_2d = y_arr.ndim == 2

    if n_i <= 0 or d_i <= 0:
        if outD2 is not None:
            return outD2
        return np.empty((max(0, n_i), max(0, d_i)) if y_is_2d else 0, dtype=np.float64)

    res = np.zeros((n_i, d_i), dtype=np.float64)
    if n_i < 3:
        if outD2 is not None:
            return _write_2d_out(outD2, res, n_i, d_i)
        return res if y_is_2d else res.ravel()

    y_2d = _to_2d_view(y_arr, n_i, d_i)
    t_arr = np.asarray(t[:n_i], dtype=np.float64)

    dt1 = t_arr[1:-1] - t_arr[:-2]
    dt2 = t_arr[2:] - t_arr[1:-1]
    ok = (dt1 > 0.0) & (dt1 <= gap) & (dt2 > 0.0) & (dt2 <= gap)
    h1 = np.maximum(dt1, 1e-4)
    h2 = np.maximum(dt2, 1e-4)
    inv_h1 = (1.0 / h1)[:, None]
    inv_h2 = (1.0 / h2)[:, None]
    inv_sum = (2.0 / (h1 + h2))[:, None]

    y0 = y_2d[1:-1]
    d2_mid = ((y_2d[2:] - y0) * inv_h2 - (y0 - y_2d[:-2]) * inv_h1) * inv_sum
    res[1:-1] = np.where(ok[:, None], d2_mid, 0.0)

    dt_first = float(t_arr[1] - t_arr[0])
    if 0.0 < dt_first <= gap:
        res[0] = res[1]
    else:
        res[0] = 0.0

    dt_last = float(t_arr[n_i - 1] - t_arr[n_i - 2])
    if 0.0 < dt_last <= gap:
        res[n_i - 1] = res[n_i - 2]
    else:
        res[n_i - 1] = 0.0

    if outD2 is not None:
        return _write_2d_out(outD2, res, n_i, d_i)
    return res if y_is_2d else res.ravel()


def zpSvf4AndAccelOptional(
    x: np.ndarray,
    n: int,
    d: int,
    t: np.ndarray,
    fcHz: float = DEFAULT_SVF4_FC_HZ,
    gapResetS: float = DEFAULT_GAP_RESET_S,
    outFilt: np.ndarray | None = None,
    outD2: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Zero-phase 8th-order critically damped SVF + central 2nd diff (``IkMath.kt:1415-1511``)."""
    n_i = int(n)
    d_i = int(d)
    if n_i <= 0 or d_i <= 0 or (outFilt is None and outD2 is None):
        return outFilt, outD2
    tau_s = 1.0 / (2.0 * math.pi * float(fcHz))
    pass1 = zpFiltFiltExact(x, n_i, d_i, t, tau_s, zeta=1.0, gapResetS=gapResetS)
    filt = zpFiltFiltExact(pass1, n_i, d_i, t, tau_s, zeta=1.0, gapResetS=gapResetS, out=outFilt)
    if outD2 is not None:
        centralDiff2NonUniform(filt, n_i, d_i, t, gapResetS=gapResetS, outD2=outD2)
    return filt, outD2


def zpSvf4AndAccel(
    x: np.ndarray,
    n: int,
    d: int,
    t: np.ndarray,
    fcHz: float = DEFAULT_SVF4_FC_HZ,
    gapResetS: float = DEFAULT_GAP_RESET_S,
    outFilt: np.ndarray | None = None,
    outD2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-phase 8th-order critically damped SVF + central 2nd diff (``IkMath.kt:1395-1406``)."""
    n_i = int(n)
    d_i = int(d)
    x_arr = np.asarray(x, dtype=np.float64)
    shape = (max(0, n_i), max(0, d_i)) if x_arr.ndim == 2 else (max(0, n_i * d_i),)
    if outFilt is None:
        outFilt = np.empty(shape, dtype=np.float64)
    if outD2 is None:
        outD2 = np.empty(shape, dtype=np.float64)
    zpSvf4AndAccelOptional(x_arr, n_i, d_i, t, fcHz, gapResetS, outFilt, outD2)
    return outFilt, outD2


def zpSvf4AndAccelWithScratch(
    x: np.ndarray,
    n: int,
    d: int,
    t: np.ndarray,
    fcHz: float = DEFAULT_SVF4_FC_HZ,
    gapResetS: float = DEFAULT_GAP_RESET_S,
    outFilt: np.ndarray | None = None,
    outD2: np.ndarray | None = None,
    scratch: ZpFilterScratch | None = None,
    pacer: Any = None,
    paceEpoch: int = 0,
    paceEpochSource: Any = None,
) -> bool:
    """Scratch/pacer-compatible signature mirroring ``IkMath.zpSvf4AndAccelWithScratch`` (``IkMath.kt:1432``)."""
    n_i = int(n)
    d_i = int(d)
    if n_i <= 0 or d_i <= 0 or (outFilt is None and outD2 is None):
        return True
    tau_s = 1.0 / (2.0 * math.pi * float(fcHz))
    pass1 = _zp_filtfilt_exact_hillis(
        x, n_i, d_i, t, tau_s, 1.0, float(gapResetS), None, scratch
    )
    filt = _zp_filtfilt_exact_hillis(
        pass1, n_i, d_i, t, tau_s, 1.0, float(gapResetS), outFilt, scratch
    )
    if outD2 is not None:
        centralDiff2NonUniform(filt, n_i, d_i, t, gapResetS=gapResetS, outD2=outD2)
    return True


# ---------------------------------------------------------------------------
# Stateless IkMath namespace class (mirroring Kotlin ``object IkMath``)
# ---------------------------------------------------------------------------


class IkMath:
    """Stateless namespace mirroring Kotlin ``object IkMath``."""

    DEG_TO_RAD = DEG_TO_RAD
    RAD_TO_DEG = RAD_TO_DEG
    DEFAULT_ZETA = DEFAULT_ZETA
    DEFAULT_GAP_RESET_S = DEFAULT_GAP_RESET_S
    DEFAULT_SVF4_FC_HZ = DEFAULT_SVF4_FC_HZ
    DEFAULT_QUAT_TAU_S = DEFAULT_QUAT_TAU_S

    ZpFilterScratch = ZpFilterScratch

    wrapDeg = staticmethod(wrapDeg)
    wrapRad = staticmethod(wrapRad)
    quatToMat3 = staticmethod(quatToMat3)
    mat3ToQuat = staticmethod(mat3ToQuat)
    quatAngleDeg = staticmethod(quatAngleDeg)
    hmdYawRad = staticmethod(hmdYawRad)
    hmdYawRadFromMat3 = staticmethod(hmdYawRadFromMat3)
    verticalYawRadFromMat3 = staticmethod(verticalYawRadFromMat3)
    verticalYawDegFromMat3 = staticmethod(verticalYawDegFromMat3)
    svd2x2ScatterInto = staticmethod(svd2x2ScatterInto)
    svd2x2Scatter = staticmethod(svd2x2Scatter)
    sortInPlace = staticmethod(sortInPlace)
    percentileSorted = staticmethod(percentileSorted)
    medianInPlace = staticmethod(medianInPlace)
    medianSmall = staticmethod(medianSmall)
    huber2dYawAlignInto = staticmethod(huber2dYawAlignInto)
    huber2dYawAlign = staticmethod(huber2dYawAlign)
    isFiniteVec3 = staticmethod(isFiniteVec3)
    isFiniteXYZ = staticmethod(isFiniteXYZ)
    isFiniteNonZeroQuat = staticmethod(isFiniteNonZeroQuat)
    angSpeedDegFlat = staticmethod(angSpeedDegFlat)
    cosTiltRelativeFlat = staticmethod(cosTiltRelativeFlat)
    cyclicJacobiSymmetric = staticmethod(cyclicJacobiSymmetric)
    projectToSo3InPlace = staticmethod(projectToSo3InPlace)
    projectToSo3 = staticmethod(projectToSo3)
    meanRotationSo3 = staticmethod(meanRotationSo3)
    solveLinearSystem = staticmethod(solveLinearSystem)
    solveSpdCholeskyInPlace = staticmethod(solveSpdCholeskyInPlace)
    invertSpdDiagFromCholesky = staticmethod(invertSpdDiagFromCholesky)
    zpFiltFiltExact = staticmethod(zpFiltFiltExact)
    zpFiltFiltExactWithScratch = staticmethod(zpFiltFiltExactWithScratch)
    zpFiltFiltQuat = staticmethod(zpFiltFiltQuat)
    centralDiff1NonUniform = staticmethod(centralDiff1NonUniform)
    centralDiff2NonUniform = staticmethod(centralDiff2NonUniform)
    zpSvf4AndAccel = staticmethod(zpSvf4AndAccel)
    zpSvf4AndAccelOptional = staticmethod(zpSvf4AndAccelOptional)
    zpSvf4AndAccelWithScratch = staticmethod(zpSvf4AndAccelWithScratch)


# Snake-case module-level aliases
wrap_deg = wrapDeg
wrap_rad = wrapRad
quat_to_mat3 = quatToMat3
mat3_to_quat = mat3ToQuat
quat_angle_deg = quatAngleDeg
hmd_yaw_rad = hmdYawRad
hmd_yaw_rad_from_mat3 = hmdYawRadFromMat3
vertical_yaw_rad_from_mat3 = verticalYawRadFromMat3
vertical_yaw_deg_from_mat3 = verticalYawDegFromMat3
svd_2x2_scatter_into = svd2x2ScatterInto
svd_2x2_scatter = svd2x2Scatter
sort_in_place = sortInPlace
percentile_sorted = percentileSorted
median_in_place = medianInPlace
median_small = medianSmall
huber_2d_yaw_align_into = huber2dYawAlignInto
huber_2d_yaw_align = huber2dYawAlign
is_finite_vec3 = isFiniteVec3
is_finite_xyz = isFiniteXYZ
is_finite_non_zero_quat = isFiniteNonZeroQuat
ang_speed_deg_flat = angSpeedDegFlat
cos_tilt_relative_flat = cosTiltRelativeFlat
cyclic_jacobi_symmetric = cyclicJacobiSymmetric
project_to_so3_in_place = projectToSo3InPlace
project_to_so3 = projectToSo3
mean_rotation_so3 = meanRotationSo3
solve_linear_system = solveLinearSystem
solve_spd_cholesky_in_place = solveSpdCholeskyInPlace
invert_spd_diag_from_cholesky = invertSpdDiagFromCholesky
zp_filtfilt_exact = zpFiltFiltExact
zp_filtfilt_exact_with_scratch = zpFiltFiltExactWithScratch
zp_filtfilt_quat = zpFiltFiltQuat
central_diff1_non_uniform = centralDiff1NonUniform
central_diff2_non_uniform = centralDiff2NonUniform
zp_svf4_and_accel = zpSvf4AndAccel
zp_svf4_and_accel_optional = zpSvf4AndAccelOptional
zp_svf4_and_accel_with_scratch = zpSvf4AndAccelWithScratch

__all__ = [
    "DEFAULT_GAP_RESET_S",
    "DEFAULT_QUAT_TAU_S",
    "DEFAULT_SVF4_FC_HZ",
    "DEFAULT_ZETA",
    "DEG_TO_RAD",
    "RAD_TO_DEG",
    "IkMath",
    "ZpFilterScratch",
    "angSpeedDegFlat",
    "ang_speed_deg_flat",
    "centralDiff1NonUniform",
    "centralDiff2NonUniform",
    "central_diff1_non_uniform",
    "central_diff2_non_uniform",
    "cosTiltRelativeFlat",
    "cos_tilt_relative_flat",
    "cyclicJacobiSymmetric",
    "cyclic_jacobi_symmetric",
    "hmdYawRad",
    "hmdYawRadFromMat3",
    "hmd_yaw_rad",
    "hmd_yaw_rad_from_mat3",
    "huber2dYawAlign",
    "huber2dYawAlignInto",
    "huber_2d_yaw_align",
    "huber_2d_yaw_align_into",
    "invertSpdDiagFromCholesky",
    "invert_spd_diag_from_cholesky",
    "isFiniteNonZeroQuat",
    "isFiniteVec3",
    "isFiniteXYZ",
    "is_finite_non_zero_quat",
    "is_finite_vec3",
    "is_finite_xyz",
    "mat3ToQuat",
    "mat3_to_quat",
    "meanRotationSo3",
    "mean_rotation_so3",
    "medianInPlace",
    "medianSmall",
    "median_in_place",
    "median_small",
    "percentileSorted",
    "percentile_sorted",
    "projectToSo3",
    "projectToSo3InPlace",
    "project_to_so3",
    "project_to_so3_in_place",
    "quatAngleDeg",
    "quatToMat3",
    "quat_angle_deg",
    "quat_to_mat3",
    "quat_to_mat3_batch_xyzw",
    "solveLinearSystem",
    "solveSpdCholeskyInPlace",
    "solve_linear_system",
    "solve_spd_cholesky_in_place",
    "sortInPlace",
    "sort_in_place",
    "svd2x2Scatter",
    "svd2x2ScatterInto",
    "svd_2x2_scatter",
    "svd_2x2_scatter_into",
    "verticalYawDegFromMat3",
    "verticalYawRadFromMat3",
    "vertical_yaw_deg_from_mat3",
    "vertical_yaw_rad_from_mat3",
    "wrapDeg",
    "wrapRad",
    "wrap_deg",
    "wrap_rad",
    "zpFiltFiltExact",
    "zpFiltFiltExactWithScratch",
    "zpFiltFiltQuat",
    "zpSvf4AndAccel",
    "zpSvf4AndAccelOptional",
    "zpSvf4AndAccelWithScratch",
    "zp_filtfilt_exact",
    "zp_filtfilt_exact_with_scratch",
    "zp_filtfilt_quat",
    "zp_svf4_and_accel",
    "zp_svf4_and_accel_optional",
    "zp_svf4_and_accel_with_scratch",
]
