"""Reusable Wave 3 test fixtures: recording resolvers, slimebin slice loader,
Kotlin-parity synthetic trajectory generators, and the 67-case real-capture registry.

Pure-ASCII, zero-SciPy, zero-torch, read-only data resolution (zero copies or symlinks).
"""
from __future__ import annotations

import inspect
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import numpy as np

from shark_py.io.slimebin_feeder import (
    HR_FLAG_IMU_CONN_BASE,
    HR_FLAG_L_HAND_CONN,
    HR_FLAG_R_HAND_CONN,
    load_slimebin,
)
from shark_py.shark.analytical_smooth_spine import compute_raw_deltas_rad_njit
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer
from shark_py.shark.ik_math import central_diff2_non_uniform, project_to_so3
from shark_py.slimevr.human_skeleton import SkeletonConfigOffsets
from shark_py.slimevr.math_quat import (
    DEG_TO_RAD,
    EulerOrder,
    RAD_TO_DEG,
    mat3_to_q_s,
    q_from_euler_s,
    qto_mat3_s,
    wrap_deg,
    wrap_rad,
)

# ---------------------------------------------------------------------------
# 1. Constants: Bones (13), Body Slots (11), Topologies, Presets, O_24 Group
# ---------------------------------------------------------------------------

NUM_BONES = 13
BONE_HEAD = 0
BONE_NECK = 1
BONE_UPPER_CHEST = 2
BONE_CHEST = 3
BONE_WAIST = 4
BONE_HIP = 5
BONE_UPPER_LEG = 6
BONE_LOWER_LEG = 7
BONE_HIPS_WIDTH = 8
BONE_SHOULDERS_WIDTH = 9
BONE_SHOULDERS_DISTANCE = 10
BONE_UPPER_ARM = 11
BONE_LOWER_ARM = 12

BONE_NAMES_13: tuple[str, ...] = (
    "headShift",
    "neckLength",
    "upperChestLength",
    "chestLength",
    "waistLength",
    "hipLength",
    "upperLegLength",
    "lowerLegLength",
    "hipsWidth",
    "shouldersWidth",
    "shouldersDistance",
    "upperArmLength",
    "lowerArmLength",
)

BONE_OFFSETS_13: tuple[SkeletonConfigOffsets, ...] = (
    SkeletonConfigOffsets.HEAD,
    SkeletonConfigOffsets.NECK,
    SkeletonConfigOffsets.UPPER_CHEST,
    SkeletonConfigOffsets.CHEST,
    SkeletonConfigOffsets.WAIST,
    SkeletonConfigOffsets.HIP,
    SkeletonConfigOffsets.UPPER_LEG,
    SkeletonConfigOffsets.LOWER_LEG,
    SkeletonConfigOffsets.HIPS_WIDTH,
    SkeletonConfigOffsets.SHOULDERS_WIDTH,
    SkeletonConfigOffsets.SHOULDERS_DISTANCE,
    SkeletonConfigOffsets.UPPER_ARM,
    SkeletonConfigOffsets.LOWER_ARM,
)

MAX_BODY_SLOTS = 11
SLOT_HMD = -1
SLOT_HIP = 0
SLOT_WAIST = 1
SLOT_CHEST = 2
SLOT_L_TH = 3
SLOT_R_TH = 4
SLOT_L_SH = 5
SLOT_R_SH = 6
SLOT_L_UA = 7
SLOT_R_UA = 8
SLOT_L_FOOT = 9
SLOT_R_FOOT = 10

SLOT_NAMES_11: tuple[str, ...] = (
    "HIP",
    "WAIST",
    "CHEST",
    "L_TH",
    "R_TH",
    "L_SH",
    "R_SH",
    "L_UA",
    "R_UA",
    "L_FOOT",
    "R_FOOT",
)

SLOTS_6T: tuple[int, ...] = (0, 2, 3, 4, 5, 6)
SLOTS_7T: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
SLOTS_8T_FEET: tuple[int, ...] = (0, 2, 3, 4, 5, 6, 9, 10)
SLOTS_9T: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8)
SLOTS_11T: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

MASK_6T = 0x7D
MASK_7T = 0x7F
MASK_9T = 0x1FF
MASK_8T_FEET = 0x67D
MASK_11T = 0x7FF

DEFAULT_HEIGHT_M = 1.58
EYE_TO_FULL_RATIO = 0.936
R_RAD_CTRL = 0.035
R_AX_CTRL = 0.13
GAP_RESET_S = 0.15

RAW_DEFAULT_BONES_13 = np.array(
    [0.10, 0.10, 0.16, 0.16, 0.20, 0.04, 0.42, 0.50, 0.26, 0.35, 0.08, 0.26, 0.26],
    dtype=np.float64,
)
RAW_DEFAULT_BONES_13.setflags(write=False)

UCST_DEFAULT_INIT_BONES_13 = np.array(
    [0.100, 0.080, 0.160, 0.160, 0.200, 0.040, 0.420, 0.500, 0.260, 0.350, 0.080, 0.280, 0.260],
    dtype=np.float64,
)
UCST_DEFAULT_INIT_BONES_13.setflags(write=False)

UCST_TRUE_BONES_SUBJECT0 = np.array(
    [0.115, 0.088, 0.180, 0.180, 0.220, 0.042, 0.415, 0.485, 0.265, 0.365, 0.092, 0.310, 0.285],
    dtype=np.float64,
)
UCST_TRUE_BONES_SUBJECT0.setflags(write=False)

NIKKI_CAL_BONES_13 = np.array(
    [0.14266, 0.07949, 0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.26, 0.35, 0.1041, 0.31701, 0.29422],
    dtype=np.float64,
)
NIKKI_CAL_BONES_13.setflags(write=False)

NIKKI_MRFT_BONES_13 = np.array(
    [0.14266, 0.07949, 0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.26, 0.35, 0.08, 0.31701, 0.29422],
    dtype=np.float64,
)
NIKKI_MRFT_BONES_13.setflags(write=False)

# IkMath O_24 ordering (0=I, 1=Rx180, 2=Ry180, 3=Rz180); distinct from Tracker.accel_polarity_op.
O24_COUNT = 24
O24_IDX_IDENTITY = 0
O24_IDX_RX180 = 1
O24_IDX_RY180 = 2
O24_IDX_RZ180 = 3


def _build_ikmath_o24_group() -> tuple[np.ndarray, tuple[str, ...]]:
    perms = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    signs = (-1.0, 1.0)
    mats: list[np.ndarray] = []
    labels: list[str] = []
    for p in perms:
        for s0 in signs:
            for s1 in signs:
                for s2 in signs:
                    m = np.zeros((3, 3), dtype=np.float64)
                    m[0, p[0]] = s0
                    m[1, p[1]] = s1
                    m[2, p[2]] = s2
                    det = (
                        m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
                        - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
                        + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0])
                    )
                    if det < 0.5:
                        continue
                    if p == (0, 1, 2):
                        if s0 > 0 and s1 > 0 and s2 > 0:
                            lbl = "I"
                        elif s0 > 0 and s1 < 0 and s2 < 0:
                            lbl = "Rx180"
                        elif s0 < 0 and s1 > 0 and s2 < 0:
                            lbl = "Ry180"
                        else:
                            lbl = "Rz180"
                    else:
                        c0 = "+" if s0 > 0 else "-"
                        c1 = "+" if s1 > 0 else "-"
                        c2 = "+" if s2 > 0 else "-"
                        lbl = f"p{p[0]}{p[1]}{p[2]}s{c0}{c1}{c2}"
                    mats.append(m)
                    labels.append(lbl)
    pinned = ("I", "Rx180", "Ry180", "Rz180")
    order = [labels.index(nm) for nm in pinned] + [i for i, nm in enumerate(labels) if nm not in pinned]
    out_mats = np.stack([mats[i] for i in order], axis=0)
    out_mats.setflags(write=False)
    out_labels = tuple(labels[i] for i in order)
    return out_mats, out_labels


OCTAHEDRAL_O24_MATS, OCTAHEDRAL_O24_LABELS = _build_ikmath_o24_group()
OCTAHEDRAL_O24_FLAT = OCTAHEDRAL_O24_MATS.reshape(-1)


# ---------------------------------------------------------------------------
# 2. Pure-FP64 Deterministic RNG & Independent SO(3) / Quaternion References
# ---------------------------------------------------------------------------

class JavaRandom:
    """Bit-exact java.util.Random (48-bit LCG + Marsaglia polar Gaussian)."""

    __slots__ = ("_seed", "_next_gauss", "_has_gauss")
    _MULT = 0x5DEECE66D
    _ADD = 0xB
    _MASK = (1 << 48) - 1

    def __init__(self, seed: int) -> None:
        self._seed = (int(seed) ^ self._MULT) & self._MASK
        self._next_gauss = 0.0
        self._has_gauss = False

    def _next(self, bits: int) -> int:
        self._seed = (self._seed * self._MULT + self._ADD) & self._MASK
        return self._seed >> (48 - bits)

    def next_double(self) -> float:
        return ((self._next(26) << 27) + self._next(27)) / float(1 << 53)

    def next_gaussian(self) -> float:
        if self._has_gauss:
            self._has_gauss = False
            return self._next_gauss
        while True:
            v1 = 2.0 * self.next_double() - 1.0
            v2 = 2.0 * self.next_double() - 1.0
            s = v1 * v1 + v2 * v2
            if 0.0 < s < 1.0:
                mult = math.sqrt(-2.0 * math.log(s) / s)
                self._next_gauss = v2 * mult
                self._has_gauss = True
                return v1 * mult


def scale_bones_13(
    base_13: Sequence[float] | np.ndarray,
    target_eye_m: float,
    *,
    scale_shoulders_width: bool = True,
) -> np.ndarray:
    """Scale a 13-bone array matching PPCT.scaleOffsets (HEAD, HIPS_WIDTH, SHOULDERS_DISTANCE fixed)."""
    arr = np.asarray(base_13, dtype=np.float64).copy()
    sc = float(target_eye_m) / DEFAULT_HEIGHT_M
    fixed = {BONE_HEAD, BONE_HIPS_WIDTH, BONE_SHOULDERS_DISTANCE}
    if not scale_shoulders_width:
        fixed.add(BONE_SHOULDERS_WIDTH)
    for j in range(NUM_BONES):
        if j not in fixed:
            arr[j] *= sc
    return arr


def bones_13_to_offsets_dict(bones_13: Sequence[float] | np.ndarray) -> dict[SkeletonConfigOffsets, float]:
    return {off: float(bones_13[i]) for i, off in enumerate(BONE_OFFSETS_13)}


def offsets_dict_to_bones_13(
    offsets: Mapping[SkeletonConfigOffsets, float] | Mapping[str, float],
    fallback: np.ndarray = RAW_DEFAULT_BONES_13,
) -> np.ndarray:
    out = np.asarray(fallback, dtype=np.float64).copy()
    for i, (off, key) in enumerate(zip(BONE_OFFSETS_13, BONE_NAMES_13)):
        if off in offsets:
            out[i] = float(offsets[off])  # type: ignore[index]
        elif key in offsets:
            out[i] = float(offsets[key])  # type: ignore[index]
    return out


def eye_height_from_bones_13(bones_13: Sequence[float] | np.ndarray) -> float:
    return float(
        bones_13[BONE_NECK]
        + bones_13[BONE_UPPER_CHEST]
        + bones_13[BONE_CHEST]
        + bones_13[BONE_WAIST]
        + bones_13[BONE_HIP]
        + bones_13[BONE_UPPER_LEG]
        + bones_13[BONE_LOWER_LEG]
    )


# Scalar SO(3) / Quaternion references (independent of calib_unified*)

def so3_exp_mat3(wx: float, wy: float, wz: float) -> np.ndarray:
    th2 = wx * wx + wy * wy + wz * wz
    if th2 < 1e-16:
        return np.array(
            ((1.0, -wz, wy), (wz, 1.0, -wx), (-wy, wx, 1.0)),
            dtype=np.float64,
        )
    th = math.sqrt(th2)
    a = math.sin(th) / th
    b = (1.0 - math.cos(th)) / th2
    return np.array(
        (
            (1.0 - b * (wy * wy + wz * wz), b * wx * wy - a * wz, b * wx * wz + a * wy),
            (b * wx * wy + a * wz, 1.0 - b * (wx * wx + wz * wz), b * wy * wz - a * wx),
            (b * wx * wz - a * wy, b * wy * wz + a * wx, 1.0 - b * (wx * wx + wy * wy)),
        ),
        dtype=np.float64,
    )


def rot_x_mat3(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)


def rot_y_mat3(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)


def rot_z_mat3(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)


def quat_wxyz_to_mat3(q: Sequence[float] | np.ndarray) -> np.ndarray:
    out = np.empty(9, dtype=np.float64)
    qto_mat3_s(float(q[0]), float(q[1]), float(q[2]), float(q[3]), out, 0)
    return out.reshape(3, 3)


def mat3_to_quat_wxyz(m: np.ndarray) -> np.ndarray:
    w, x, y, z = mat3_to_q_s(np.ascontiguousarray(m, dtype=np.float64).ravel(), 0)
    n2 = w * w + x * x + y * y + z * z
    if n2 <= 1e-24 or not math.isfinite(n2):
        return np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    inv = 1.0 / math.sqrt(n2)
    return np.array((w * inv, x * inv, y * inv, z * inv), dtype=np.float64)


def normalize_quat_batch_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    qf = np.asarray(q_wxyz, dtype=np.float64)
    n2 = np.sum(qf * qf, axis=-1, keepdims=True)
    good = np.all(np.isfinite(qf), axis=-1, keepdims=True) & (n2 > 1e-12)
    safe_n = np.sqrt(np.where(good, n2, 1.0))
    out = np.where(good, qf / safe_n, 0.0)
    bad = ~good[..., 0]
    if np.any(bad):
        out[bad] = (1.0, 0.0, 0.0, 0.0)
    return np.ascontiguousarray(out, dtype=np.float64)


def quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    qf = np.asarray(q_xyzw, dtype=np.float64)
    out = np.empty_like(qf)
    out[..., 0] = qf[..., 3]
    out[..., 1] = qf[..., 0]
    out[..., 2] = qf[..., 1]
    out[..., 3] = qf[..., 2]
    return normalize_quat_batch_wxyz(out)


def quat_wxyz_to_xyzw(q_wxyz: np.ndarray, *, dtype: Any = np.float32) -> np.ndarray:
    qf = normalize_quat_batch_wxyz(q_wxyz)
    out = np.empty(qf.shape, dtype=dtype)
    out[..., 0] = qf[..., 1]
    out[..., 1] = qf[..., 2]
    out[..., 2] = qf[..., 3]
    out[..., 3] = qf[..., 0]
    return np.ascontiguousarray(out, dtype=dtype)


def euler_yzx_deg_to_quat_wxyz(yaw_deg: float, pitch_deg: float, roll_deg: float) -> tuple[float, float, float, float]:
    """Exact ktmath EulerAngles(EulerOrder.YZX, pitch, yaw, roll).toQuaternion().unit()."""
    w, x, y, z = q_from_euler_s(
        int(EulerOrder.YZX),
        pitch_deg * DEG_TO_RAD,
        yaw_deg * DEG_TO_RAD,
        roll_deg * DEG_TO_RAD,
    )
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n <= 1e-12 or not math.isfinite(n):
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / n
    return (w * inv, x * inv, y * inv, z * inv)


def random_haar_mat3(rng: JavaRandom) -> np.ndarray:
    qx = rng.next_gaussian()
    qy = rng.next_gaussian()
    qz = rng.next_gaussian()
    qw = rng.next_gaussian()
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    return quat_wxyz_to_mat3((qw / n, qx / n, qy / n, qz / n))


def mat3_ang_deg(a: np.ndarray, b: np.ndarray) -> float:
    tr = float(np.sum(np.asarray(a, dtype=np.float64).reshape(3, 3) * np.asarray(b, dtype=np.float64).reshape(3, 3)))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.acos(c) * RAD_TO_DEG


def mat3_max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.max(np.abs(np.asarray(a, dtype=np.float64).reshape(3, 3) - np.asarray(b, dtype=np.float64).reshape(3, 3)))
    )


def smooth_window(t: float, t0: float, t1: float, ramp: float = 0.6) -> float:
    if t <= t0 or t >= t1:
        return 0.0
    u0 = max(0.0, min(1.0, (t - t0) / ramp))
    u1 = max(0.0, min(1.0, (t1 - t) / ramp))
    s0 = u0 * u0 * (3.0 - 2.0 * u0)
    s1 = u1 * u1 * (3.0 - 2.0 * u1)
    return s0 * s1


# Deduplicated batch SO(3) / quaternion helpers (independent of calib_unified*)

def smooth_windows(t: np.ndarray, t0: float, t1: float, ramp: float = 0.6) -> np.ndarray:
    ta = np.asarray(t, dtype=np.float64)
    u0 = np.clip((ta - t0) / ramp, 0.0, 1.0)
    u1 = np.clip((t1 - ta) / ramp, 0.0, 1.0)
    s0 = u0 * u0 * (3.0 - 2.0 * u0)
    s1 = u1 * u1 * (3.0 - 2.0 * u1)
    return np.where((ta <= t0) | (ta >= t1), 0.0, s0 * s1)


def so3_exp_mats(wx: Any, wy: Any, wz: Any) -> np.ndarray:
    """Batch Rodrigues exp matching so3_exp_mat3 small-angle branch (th2 < 1e-16)."""
    bx, by, bz = np.broadcast_arrays(
        np.asarray(wx, dtype=np.float64),
        np.asarray(wy, dtype=np.float64),
        np.asarray(wz, dtype=np.float64),
    )
    th2 = bx * bx + by * by + bz * bz
    small = th2 < 1e-16
    safe_th2 = np.where(small, 1.0, th2)
    th = np.sqrt(safe_th2)
    a = np.where(small, 1.0, np.sin(th) / th)
    b = np.where(small, 0.0, (1.0 - np.cos(th)) / safe_th2)
    out = np.empty(bx.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - b * (by * by + bz * bz)
    out[..., 0, 1] = b * bx * by - a * bz
    out[..., 0, 2] = b * bx * bz + a * by
    out[..., 1, 0] = b * bx * by + a * bz
    out[..., 1, 1] = 1.0 - b * (bx * bx + bz * bz)
    out[..., 1, 2] = b * by * bz - a * bx
    out[..., 2, 0] = b * bx * bz - a * by
    out[..., 2, 1] = b * by * bz + a * bx
    out[..., 2, 2] = 1.0 - b * (bx * bx + by * by)
    return out


def rot_x_mats(rad: np.ndarray) -> np.ndarray:
    r = np.asarray(rad, dtype=np.float64)
    c, s = np.cos(r), np.sin(r)
    out = np.zeros(r.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0
    out[..., 1, 1] = c
    out[..., 1, 2] = -s
    out[..., 2, 1] = s
    out[..., 2, 2] = c
    return out


def rot_y_mats(rad: np.ndarray) -> np.ndarray:
    r = np.asarray(rad, dtype=np.float64)
    c, s = np.cos(r), np.sin(r)
    out = np.zeros(r.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = c
    out[..., 0, 2] = s
    out[..., 1, 1] = 1.0
    out[..., 2, 0] = -s
    out[..., 2, 2] = c
    return out


def rot_z_mats(rad: np.ndarray) -> np.ndarray:
    r = np.asarray(rad, dtype=np.float64)
    c, s = np.cos(r), np.sin(r)
    out = np.zeros(r.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = c
    out[..., 0, 1] = -s
    out[..., 1, 0] = s
    out[..., 1, 1] = c
    out[..., 2, 2] = 1.0
    return out


def quats_wxyz_to_mats(q_wxyz: np.ndarray) -> np.ndarray:
    """Batch quaternion [w, x, y, z] -> (..., 3, 3) rotation matrix matching qto_mat3_s."""
    qf = np.asarray(q_wxyz, dtype=np.float64)
    w, x, y, z = qf[..., 0], qf[..., 1], qf[..., 2], qf[..., 3]
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    d = ww + xx + yy + zz
    good = np.all(np.isfinite(qf), axis=-1) & (d > 1e-12)
    inv = np.where(good, 1.0 / np.where(good, d, 1.0), 0.0)
    out = np.empty(qf.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = np.where(good, (ww + xx - yy - zz) * inv, 1.0)
    out[..., 0, 1] = np.where(good, 2.0 * (x * y - w * z) * inv, 0.0)
    out[..., 0, 2] = np.where(good, 2.0 * (w * y + x * z) * inv, 0.0)
    out[..., 1, 0] = np.where(good, 2.0 * (x * y + w * z) * inv, 0.0)
    out[..., 1, 1] = np.where(good, (ww - xx + yy - zz) * inv, 1.0)
    out[..., 1, 2] = np.where(good, 2.0 * (y * z - w * x) * inv, 0.0)
    out[..., 2, 0] = np.where(good, 2.0 * (x * z - w * y) * inv, 0.0)
    out[..., 2, 1] = np.where(good, 2.0 * (w * x + y * z) * inv, 0.0)
    out[..., 2, 2] = np.where(good, (ww - xx - yy + zz) * inv, 1.0)
    return out


def mats_to_quats_wxyz(m: np.ndarray) -> np.ndarray:
    """Batch (..., 3, 3) -> (..., 4) [w, x, y, z] with exact mat3_to_q_s branch & sign rules."""
    ma = np.asarray(m, dtype=np.float64)
    xx, yx, zx = ma[..., 0, 0], ma[..., 0, 1], ma[..., 0, 2]
    xy, yy, zy = ma[..., 1, 0], ma[..., 1, 1], ma[..., 1, 2]
    xz, yz, zz = ma[..., 2, 0], ma[..., 2, 1], ma[..., 2, 2]

    b0 = (yy > -zz) & (zz > -xx) & (xx > -yy)
    b1 = (~b0) & (xx > yy) & (xx > zz)
    b2 = (~b0) & (~b1) & (yy > zz)

    w = np.where(b0, 1.0 + xx + yy + zz, np.where(b1, yz - zy, np.where(b2, zx - xz, xy - yx)))
    x = np.where(b0, yz - zy, np.where(b1, 1.0 + xx - yy - zz, np.where(b2, xy + yx, xz + zx)))
    y = np.where(b0, zx - xz, np.where(b1, xy + yx, np.where(b2, 1.0 - xx + yy - zz, yz + zy)))
    z = np.where(b0, xy - yx, np.where(b1, xz + zx, np.where(b2, yz + zy, 1.0 - xx - yy + zz)))

    m1 = np.sqrt(w * w + x * x + y * y + z * z)
    ok1 = m1 != 0.0
    inv1 = np.where(ok1, 1.0 / np.where(ok1, m1, 1.0), 0.0)
    w = np.where(ok1, w * inv1, 0.0)
    x = np.where(ok1, x * inv1, 0.0)
    y = np.where(ok1, y * inv1, 0.0)
    z = np.where(ok1, z * inv1, 0.0)

    n2 = w * w + x * x + y * y + z * z
    good = np.isfinite(n2) & (n2 > 1e-24)
    inv = np.where(good, 1.0 / np.sqrt(np.where(good, n2, 1.0)), 0.0)
    out = np.empty(ma.shape[:-2] + (4,), dtype=np.float64)
    out[..., 0] = np.where(good, w * inv, 1.0)
    out[..., 1] = np.where(good, x * inv, 0.0)
    out[..., 2] = np.where(good, y * inv, 0.0)
    out[..., 3] = np.where(good, z * inv, 0.0)
    return out


def _euler_yzx_deg_to_quats_wxyz(yaw_deg: Any, pitch_deg: Any, roll_deg: Any) -> np.ndarray:
    """Batch version of euler_yzx_deg_to_quat_wxyz matching q_from_euler_s(EulerOrder.YZX, p, y, r)."""
    by, bp, br = np.broadcast_arrays(
        np.asarray(yaw_deg, dtype=np.float64),
        np.asarray(pitch_deg, dtype=np.float64),
        np.asarray(roll_deg, dtype=np.float64),
    )
    hx = bp * DEG_TO_RAD * 0.5
    hy = by * DEG_TO_RAD * 0.5
    hz = br * DEG_TO_RAD * 0.5
    cx, cy, cz = np.cos(hx), np.cos(hy), np.cos(hz)
    sx, sy, sz = np.sin(hx), np.sin(hy), np.sin(hz)
    w = cx * cy * cz - sx * sy * sz
    x = cy * cz * sx + cx * sy * sz
    y = cx * cz * sy + cy * sx * sz
    z = cx * cy * sz - cz * sx * sy
    n = np.sqrt(w * w + x * x + y * y + z * z)
    good = np.isfinite(n) & (n > 1e-12)
    inv = np.where(good, 1.0 / np.where(good, n, 1.0), 0.0)
    out = np.empty(by.shape + (4,), dtype=np.float64)
    out[..., 0] = np.where(good, w * inv, 1.0)
    out[..., 1] = np.where(good, x * inv, 0.0)
    out[..., 2] = np.where(good, y * inv, 0.0)
    out[..., 3] = np.where(good, z * inv, 0.0)
    return out


def _qmul_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Batch Hamilton product [w, x, y, z] matching qmul_s."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = aa[..., 0], aa[..., 1], aa[..., 2], aa[..., 3]
    bw, bx, by, bz = bb[..., 0], bb[..., 1], bb[..., 2], bb[..., 3]
    w = aw * bw - ax * bx - ay * by - az * bz
    x = ax * bw + aw * bx - az * by + ay * bz
    y = ay * bw + az * bx + aw * by - ax * bz
    z = az * bw - ay * bx + ax * by + aw * bz
    return np.stack((w, x, y, z), axis=-1)


def _qrot_batch(q: np.ndarray, vx: Any, vy: Any, vz: Any) -> np.ndarray:
    """Batch quaternion vector rotation matching qrot_s."""
    qa = np.asarray(q, dtype=np.float64)
    w, x, y, z = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3]
    lsq = w * w + x * x + y * y + z * z
    zero = lsq == 0.0
    inv = np.where(zero, 0.0, 1.0 / np.where(zero, 1.0, lsq))
    pw = -x * vx - y * vy - z * vz
    px = w * vx - z * vy + y * vz
    py = z * vx + w * vy - x * vz
    pz = -y * vx + x * vy + w * vz
    rx = (px * w - pw * x + pz * y - py * z) * inv
    ry = (py * w - pz * x - pw * y + px * z) * inv
    rz = (pz * w + py * x - px * y - pw * z) * inv
    return np.stack((rx, ry, rz), axis=-1)


def _inject_o24_polarity_batch(r_raw: np.ndarray, a_world: np.ndarray, o24_idx: int) -> np.ndarray:
    """Apply ik_math-ordered O_24 polarity bug in PCB frame: R (op (R^T a))."""
    if o24_idx == O24_IDX_IDENTITY:
        return a_world
    op = OCTAHEDRAL_O24_MATS[o24_idx]
    a_pcb = np.einsum("nji,nj->ni", r_raw, a_world)
    a_pcb_bug = np.einsum("ij,nj->ni", op, a_pcb)
    return np.einsum("nij,nj->ni", r_raw, a_pcb_bug)


def compute_stand_canonical_mount_ref(
    r_raw0: np.ndarray,
    psi_body0_rad: float,
    phi_world_rad: float,
    stance_dy_rad: float,
    slouch_dx_rad: float,
    slouch_dz_rad: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact algebraic SO(3) bridge reference (UnifiedCalibrationSolver.kt:235-269)."""
    alpha_eff = float(wrap_rad(psi_body0_rad - phi_world_rad))
    alpha_mount = float(wrap_rad(psi_body0_rad + stance_dy_rad - phi_world_rad))
    d_rst = so3_exp_mat3(slouch_dx_rad, 0.0, slouch_dz_rad)
    r0 = np.asarray(r_raw0, dtype=np.float64).reshape(3, 3)
    r_sb = r0.T @ rot_y_mat3(alpha_mount) @ d_rst
    r_stance_slouch = rot_y_mat3(stance_dy_rad) @ d_rst
    r_raw_stand_eff = rot_y_mat3(alpha_eff) @ r_stance_slouch.T @ rot_y_mat3(-alpha_eff) @ r0
    return alpha_eff, r_sb, r_raw_stand_eff


def extract_ground_truth_r_mount(
    capture: Wave3CaptureData,
    t_mnt_s: float,
    rc_post: int,
    win_s: float = 5.0,
) -> np.ndarray | None:
    """Exact port of CMCT.extractGroundTruthRMount using capture.t_abs_sec, rc, q_raw, q_adj."""
    if capture.q_adj_wxyz is None or capture.n_frames <= 0:
        return None
    ts = capture.t_abs_sec
    mask = (capture.rc == int(rc_post)) & (ts >= t_mnt_s + 0.08) & (ts <= t_mnt_s + win_s)
    idxs = np.flatnonzero(mask)
    if idxs.size < 25:
        return None
    k_use = min(9, capture.k_slots)
    rm_gt = np.zeros((k_use, 3, 3), dtype=np.float64)
    out9 = np.empty(9, dtype=np.float64)
    for j in range(k_use):
        rr = quats_wxyz_to_mats(capture.q_raw_wxyz[idxs, j, :])
        ra = quats_wxyz_to_mats(capture.q_adj_wxyz[idxs, j, :])
        wrx = 0.5 * (np.sum(rr[1:, 2, :] * rr[:-1, 1, :], axis=1) - np.sum(rr[1:, 1, :] * rr[:-1, 2, :], axis=1))
        wrz = 0.5 * (np.sum(rr[1:, 1, :] * rr[:-1, 0, :], axis=1) - np.sum(rr[1:, 0, :] * rr[:-1, 1, :], axis=1))
        wax = 0.5 * (np.sum(ra[1:, 2, :] * ra[:-1, 1, :], axis=1) - np.sum(ra[1:, 1, :] * ra[:-1, 2, :], axis=1))
        waz = 0.5 * (np.sum(ra[1:, 1, :] * ra[:-1, 0, :], axis=1) - np.sum(ra[1:, 0, :] * ra[:-1, 1, :], axis=1))
        psi = math.atan2(float(np.sum(wrz * wax - wrx * waz)), float(np.sum(wrx * wax + wrz * waz)))
        m_avg = np.mean(np.einsum("nji,jk,nkl->nil", rr, rot_y_mat3(-psi), ra), axis=0)
        project_to_so3(np.ascontiguousarray(m_avg, dtype=np.float64).ravel(), 0, out9, 0)
        rm_gt[j] = out9.reshape(3, 3)
    return rm_gt


def eval_mount_yaw_err_deg(
    phi_rad: Sequence[float] | np.ndarray,
    q_raw_stand_wxyz: np.ndarray,
    rm_gt: np.ndarray,
    *,
    relative_to_hip: bool = False,
) -> np.ndarray:
    """Mount yaw error (deg) matching CMCT.evalYawErrDeg (or MRFT gauge-free relative-to-HIP)."""
    k_use = min(len(phi_rad), q_raw_stand_wxyz.shape[0], rm_gt.shape[0])
    errs = np.zeros(k_use, dtype=np.float64)
    if relative_to_hip:
        r0 = quat_wxyz_to_mat3(q_raw_stand_wxyz[0])
        m0 = r0 @ rm_gt[0]
        y0 = math.atan2(float(m0[0, 2] - m0[2, 0]), float(m0[0, 0] + m0[2, 2]))
        for k in range(k_use):
            rk = quat_wxyz_to_mat3(q_raw_stand_wxyz[k])
            mk = rk @ rm_gt[k]
            yk = math.atan2(float(mk[0, 2] - mk[2, 0]), float(mk[0, 0] + mk[2, 2]))
            d_est = float(wrap_deg((float(phi_rad[k]) - float(phi_rad[0])) * RAD_TO_DEG))
            d_true = float(wrap_deg((y0 - yk) * RAD_TO_DEG))
            errs[k] = float(wrap_deg(d_est - d_true))
        return errs
    for k in range(k_use):
        rk = quat_wxyz_to_mat3(q_raw_stand_wxyz[k])
        rm_est = rk.T @ rot_y_mat3(-float(phi_rad[k]))
        d = rm_gt[k].T @ rm_est
        errs[k] = float(wrap_deg(math.atan2(float(d[0, 2] - d[2, 0]), float(d[0, 0] + d[2, 2])) * RAD_TO_DEG))
    return errs


# ---------------------------------------------------------------------------
# 3. Path Resolvers (Read-Only Ancestor Walk, Zero Copies, Zero Symlinks)
# ---------------------------------------------------------------------------

def _walk_ancestors_for_dir(dir_name: str, *, anchor: Path | None = None) -> Path | None:
    start = Path(__file__).resolve() if anchor is None else Path(anchor).resolve()
    for parent in (start, *start.parents):
        cand = parent / dir_name
        if cand.is_dir():
            return cand
    return None


def resolve_sessions_dir() -> Path | None:
    """Resolve sessions_highrate via SHARK_SESSIONS_DIR / SHARK_PY_RECORDINGS_DIR or ancestor walk."""
    for env_key in ("SHARK_SESSIONS_DIR", "SHARK_PY_RECORDINGS_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            p = Path(raw)
            if p.is_dir():
                return p
    return _walk_ancestors_for_dir("sessions_highrate")


def resolve_users_dir() -> Path | None:
    """Resolve sessions_users via SHARK_USERS_DIR or ancestor walk."""
    raw = os.environ.get("SHARK_USERS_DIR", "").strip()
    if raw:
        p = Path(raw)
        if p.is_dir():
            return p
    return _walk_ancestors_for_dir("sessions_users")


def _search_extra_recording_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_key in ("SHARK_EXTRA_RECORDINGS_DIR",):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            for tok in raw.split(os.pathsep):
                p = Path(tok.strip())
                if p.is_dir():
                    dirs.append(p)
    return dirs


def resolve_recording(key_or_name: str, *, optional: bool = False) -> Path | None:
    """Resolve a .slimebin recording by registry label, short tag, relative path, or filename."""
    token = key_or_name.strip()
    if not token:
        if optional:
            return None
        raise FileNotFoundError("Empty recording identifier")

    direct = Path(token)
    if direct.is_file():
        return direct

    # Special env overrides for optional 001619 capture (mirrors MRFT:735-736)
    if "001619" in token:
        for env_key in ("SHARK_TEST_REC001619", "SLIMEVR_TEST_REC001619"):
            ov = os.environ.get(env_key, "").strip()
            if ov and Path(ov).is_file():
                return Path(ov)

    # Check registry aliases first
    if token in REAL_SLICE_BY_ID:
        token = REAL_SLICE_BY_ID[token].file_name
    elif token in USER_SESSION_BY_ID:
        token = USER_SESSION_BY_ID[token].rel_path

    sdir = resolve_sessions_dir()
    udir = resolve_users_dir()

    # Exact relative matches in sessions_highrate, sessions_users, extra dirs
    for base in (sdir, udir, *_search_extra_recording_dirs()):
        if base is None:
            continue
        cand = base / token
        if cand.is_file():
            return cand

    # Substring match across sessions_highrate/*.slimebin and sessions_users/**/*.slimebin
    pat = token if token.endswith(".slimebin") else token
    for base, recursive in ((sdir, False), (udir, True)):
        if base is None:
            continue
        it = base.rglob("*.slimebin") if recursive else base.glob("*.slimebin")
        matches = sorted(p for p in it if pat in p.name or pat in p.as_posix())
        if matches:
            return matches[0]

    if optional:
        return None
    raise FileNotFoundError(
        f"Recording {key_or_name!r} not found (sessions_dir={sdir}, users_dir={udir})"
    )


# ---------------------------------------------------------------------------
# 4. CaptureInput-Compatible Data Container & Real-Capture Slice Loader
# ---------------------------------------------------------------------------

@dataclass
class Wave3CaptureData:
    """Canonical FP64 Wave 3 capture bundle convertible to CaptureInput or IkCaptureBuffer."""

    n_frames: int
    k_slots: int
    t_sec: np.ndarray
    t_abs_sec: np.ndarray
    t_start_s: float
    rc: np.ndarray
    flags: np.ndarray
    hmd_pos: np.ndarray
    hmd_rot_wxyz: np.ndarray
    conn_mask: np.ndarray
    fresh_mask: np.ndarray
    conn_per_slot: np.ndarray
    fresh_per_slot: np.ndarray
    q_raw_wxyz: np.ndarray
    a_raw: np.ndarray
    has_hand_l: np.ndarray
    hand_pos_l: np.ndarray
    has_hand_rot_l: np.ndarray
    hand_rot_l_wxyz: np.ndarray
    hand_need_reset_l: np.ndarray
    has_hand_r: np.ndarray
    hand_pos_r: np.ndarray
    has_hand_rot_r: np.ndarray
    hand_rot_r_wxyz: np.ndarray
    hand_need_reset_r: np.ndarray
    is_imu: np.ndarray
    has_acceleration: np.ndarray
    slot_mapping: np.ndarray
    initial_bones_m: np.ndarray
    prior_status: str = "RAW_DEFAULT"
    stand_window_s: tuple[float, float] | None = None
    q_adj_wxyz: np.ndarray | None = None
    meta: dict[str, Any] | None = None
    resets: tuple[dict[str, Any], ...] = ()
    source_label: str = ""

    def pad_slots(self, target_k: int = MAX_BODY_SLOTS) -> Wave3CaptureData:
        if target_k == self.k_slots:
            return self
        if target_k < self.k_slots:
            raise ValueError(f"Cannot shrink k_slots from {self.k_slots} to {target_k}")
        n, k0 = self.n_frames, self.k_slots
        q_raw = np.zeros((n, target_k, 4), dtype=np.float64)
        q_raw[..., 0] = 1.0
        q_raw[:, :k0, :] = self.q_raw_wxyz
        a_raw = np.zeros((n, target_k, 3), dtype=np.float64)
        a_raw[:, :k0, :] = self.a_raw
        q_adj = None
        if self.q_adj_wxyz is not None:
            q_adj = np.zeros((n, target_k, 4), dtype=np.float64)
            q_adj[..., 0] = 1.0
            q_adj[:, :k0, :] = self.q_adj_wxyz
        conn_ps = np.zeros((n, target_k), dtype=np.bool_)
        conn_ps[:, :k0] = self.conn_per_slot
        fresh_ps = np.zeros((n, target_k), dtype=np.bool_)
        fresh_ps[:, :k0] = self.fresh_per_slot
        is_imu = np.ones(target_k, dtype=np.bool_)
        is_imu[:k0] = self.is_imu
        has_acc = np.ones(target_k, dtype=np.bool_)
        has_acc[:k0] = self.has_acceleration
        slot_map = np.arange(target_k, dtype=np.int32)
        slot_map[:k0] = self.slot_mapping
        return Wave3CaptureData(
            n_frames=n,
            k_slots=target_k,
            t_sec=self.t_sec.copy(),
            t_abs_sec=self.t_abs_sec.copy(),
            t_start_s=self.t_start_s,
            rc=self.rc.copy(),
            flags=self.flags.copy(),
            hmd_pos=self.hmd_pos.copy(),
            hmd_rot_wxyz=self.hmd_rot_wxyz.copy(),
            conn_mask=self.conn_mask.copy(),
            fresh_mask=self.fresh_mask.copy(),
            conn_per_slot=conn_ps,
            fresh_per_slot=fresh_ps,
            q_raw_wxyz=q_raw,
            a_raw=a_raw,
            has_hand_l=self.has_hand_l.copy(),
            hand_pos_l=self.hand_pos_l.copy(),
            has_hand_rot_l=self.has_hand_rot_l.copy(),
            hand_rot_l_wxyz=self.hand_rot_l_wxyz.copy(),
            hand_need_reset_l=self.hand_need_reset_l.copy(),
            has_hand_r=self.has_hand_r.copy(),
            hand_pos_r=self.hand_pos_r.copy(),
            has_hand_rot_r=self.has_hand_rot_r.copy(),
            hand_rot_r_wxyz=self.hand_rot_r_wxyz.copy(),
            hand_need_reset_r=self.hand_need_reset_r.copy(),
            is_imu=is_imu,
            has_acceleration=has_acc,
            slot_mapping=slot_map,
            initial_bones_m=self.initial_bones_m.copy(),
            prior_status=self.prior_status,
            stand_window_s=self.stand_window_s,
            q_adj_wxyz=q_adj,
            meta=self.meta,
            resets=self.resets,
            source_label=self.source_label,
        )

    def to_capture_input_kwargs(
        self,
        *,
        quat_order: str = "wxyz",
        flat: bool = False,
        float_dtype: Any = np.float64,
        k_slots: int | None = None,
        include_hands: bool | None = None,
        use_bitmasks: bool = True,
    ) -> dict[str, Any]:
        """Export exact UnifiedCalibrationSolver.CaptureInput-compatible arrays.

        Default (quat_order="wxyz", flat=False, float_dtype=np.float64) matches
        shark_py.shark.calib_unified_types.CaptureInput directly. Pass
        quat_order="xyzw", flat=True, float_dtype=np.float32 for flat Kotlin layout.
        """
        src = self.pad_slots(k_slots) if (k_slots is not None and k_slots != self.k_slots) else self
        if quat_order == "xyzw":
            h_rot = quat_wxyz_to_xyzw(src.hmd_rot_wxyz, dtype=float_dtype)
            q_raw = quat_wxyz_to_xyzw(src.q_raw_wxyz, dtype=float_dtype)
            hl_rot = quat_wxyz_to_xyzw(src.hand_rot_l_wxyz, dtype=float_dtype)
            hr_rot = quat_wxyz_to_xyzw(src.hand_rot_r_wxyz, dtype=float_dtype)
        elif quat_order == "wxyz":
            h_rot = np.ascontiguousarray(src.hmd_rot_wxyz, dtype=float_dtype)
            q_raw = np.ascontiguousarray(src.q_raw_wxyz, dtype=float_dtype)
            hl_rot = np.ascontiguousarray(src.hand_rot_l_wxyz, dtype=float_dtype)
            hr_rot = np.ascontiguousarray(src.hand_rot_r_wxyz, dtype=float_dtype)
        else:
            raise ValueError(f"Unsupported quat_order={quat_order!r}")

        h_pos = np.ascontiguousarray(src.hmd_pos, dtype=float_dtype)
        a_raw = np.ascontiguousarray(src.a_raw, dtype=float_dtype)
        hl_pos = np.ascontiguousarray(src.hand_pos_l, dtype=float_dtype)
        hr_pos = np.ascontiguousarray(src.hand_pos_r, dtype=float_dtype)

        any_l = bool(np.any(src.has_hand_l)) if include_hands is None else bool(include_hands)
        any_r = bool(np.any(src.has_hand_r)) if include_hands is None else bool(include_hands)

        if flat:
            h_pos = h_pos.reshape(-1)
            h_rot = h_rot.reshape(-1)
            q_raw = q_raw.reshape(-1)
            a_raw = a_raw.reshape(-1)
            hl_pos = hl_pos.reshape(-1)
            hl_rot = hl_rot.reshape(-1)
            hr_pos = hr_pos.reshape(-1)
            hr_rot = hr_rot.reshape(-1)
            cps = src.conn_per_slot.reshape(-1) if not use_bitmasks else None
            fps = src.fresh_per_slot.reshape(-1) if not use_bitmasks else None
        else:
            cps = src.conn_per_slot.copy() if not use_bitmasks else None
            fps = src.fresh_per_slot.copy() if not use_bitmasks else None

        return {
            "n_frames": int(src.n_frames),
            "k_slots": int(src.k_slots),
            "t_sec": np.ascontiguousarray(src.t_sec, dtype=np.float64),
            "hmd_pos": h_pos,
            "hmd_rot": h_rot,
            "conn_mask": np.ascontiguousarray(src.conn_mask, dtype=np.int32) if use_bitmasks else None,
            "fresh_mask": np.ascontiguousarray(src.fresh_mask, dtype=np.int32) if use_bitmasks else None,
            "conn_per_slot": cps,
            "fresh_per_slot": fps,
            "q_raw": q_raw,
            "a_raw": a_raw,
            "has_hand_l": np.ascontiguousarray(src.has_hand_l, dtype=np.bool_) if any_l else None,
            "hand_pos_l": hl_pos if any_l else None,
            "has_hand_rot_l": np.ascontiguousarray(src.has_hand_rot_l, dtype=np.bool_) if any_l else None,
            "hand_rot_l": hl_rot if any_l else None,
            "hand_need_reset_l": np.ascontiguousarray(src.hand_need_reset_l, dtype=np.bool_) if any_l else None,
            "has_hand_r": np.ascontiguousarray(src.has_hand_r, dtype=np.bool_) if any_r else None,
            "hand_pos_r": hr_pos if any_r else None,
            "has_hand_rot_r": np.ascontiguousarray(src.has_hand_rot_r, dtype=np.bool_) if any_r else None,
            "hand_rot_r": hr_rot if any_r else None,
            "hand_need_reset_r": np.ascontiguousarray(src.hand_need_reset_r, dtype=np.bool_) if any_r else None,
            "slot_mapping": np.ascontiguousarray(src.slot_mapping, dtype=np.int32),
            "is_imu": np.ascontiguousarray(src.is_imu, dtype=np.bool_),
            "has_acceleration": np.ascontiguousarray(src.has_acceleration, dtype=np.bool_),
            "quat_order": quat_order,
        }

    def to_capture_input(
        self,
        capture_input_cls: type[Any] | None = None,
        *,
        quat_order: str = "wxyz",
        flat: bool = False,
        float_dtype: Any = np.float64,
        k_slots: int | None = None,
        include_hands: bool | None = None,
    ) -> Any:
        """Instantiate CaptureInput (defaults to shark_py.shark.calib_unified_types.CaptureInput)."""
        if capture_input_cls is None:
            from shark_py.shark.calib_unified_types import CaptureInput as _DefaultCaptureInput

            capture_input_cls = _DefaultCaptureInput
        kw = self.to_capture_input_kwargs(
            quat_order=quat_order,
            flat=flat,
            float_dtype=float_dtype,
            k_slots=k_slots,
            include_hands=include_hands,
        )
        sig = inspect.signature(capture_input_cls)
        camel_alias = {
            "nFrames": "n_frames",
            "kSlots": "k_slots",
            "tSec": "t_sec",
            "hmdPos": "hmd_pos",
            "hmdRot": "hmd_rot",
            "connMask": "conn_mask",
            "freshMask": "fresh_mask",
            "connPerSlot": "conn_per_slot",
            "freshPerSlot": "fresh_per_slot",
            "qRaw": "q_raw",
            "aRaw": "a_raw",
            "hasHandL": "has_hand_l",
            "handPosL": "hand_pos_l",
            "hasHandRotL": "has_hand_rot_l",
            "handRotL": "hand_rot_l",
            "handNeedResetL": "hand_need_reset_l",
            "hasHandR": "has_hand_r",
            "handPosR": "hand_pos_r",
            "hasHandRotR": "has_hand_rot_r",
            "handRotR": "hand_rot_r",
            "handNeedResetR": "hand_need_reset_r",
            "slotMapping": "slot_mapping",
            "isImu": "is_imu",
            "hasAcceleration": "has_acceleration",
            "quatOrder": "quat_order",
        }
        bound: dict[str, Any] = {}
        for pname in sig.parameters:
            if pname in kw:
                bound[pname] = kw[pname]
            elif pname in camel_alias and camel_alias[pname] in kw:
                bound[pname] = kw[camel_alias[pname]]
        return capture_input_cls(**bound)

    def to_ik_capture_buffer(self) -> IkCaptureBuffer:
        """Populate a canonical shark_py IkCaptureBuffer (float64 [w,x,y,z])."""
        n = self.n_frames
        buf = IkCaptureBuffer(
            k_slots=self.k_slots,
            use_bitmasks=True,
            track_fresh_mask=True,
            include_hand_rot_and_reset=True,
            initial_cap=max(1, n),
            max_frames=max(24_000, n),
        )
        buf.ensure_allocated()
        buf.count = n
        buf.t_sec[:n] = self.t_sec
        buf.hmd_pos[:n] = self.hmd_pos
        buf.hmd_rot[:n] = self.hmd_rot_wxyz
        buf.conn_mask[:n] = self.conn_mask
        buf.fresh_mask[:n] = self.fresh_mask
        buf.q_raw[:n] = self.q_raw_wxyz
        buf.a_raw[:n] = self.a_raw
        buf.has_hand_l[:n] = self.has_hand_l
        buf.hand_pos_l[:n] = self.hand_pos_l
        buf.has_hand_rot_l[:n] = self.has_hand_rot_l
        buf.hand_rot_l[:n] = self.hand_rot_l_wxyz
        buf.hand_need_reset_l[:n] = self.hand_need_reset_l
        buf.has_hand_r[:n] = self.has_hand_r
        buf.hand_pos_r[:n] = self.hand_pos_r
        buf.has_hand_rot_r[:n] = self.has_hand_rot_r
        buf.hand_rot_r[:n] = self.hand_rot_r_wxyz
        buf.hand_need_reset_r[:n] = self.hand_need_reset_r
        return buf

    def apply_floor_shift(self, y_shift_m: float) -> Wave3CaptureData:
        """Shift vertical world coordinates by y_shift_m (matching PPCT:274,281,285)."""
        dy = float(y_shift_m)
        hp = self.hmd_pos.copy()
        hp[:, 1] += dy
        hlp = self.hand_pos_l.copy()
        hlp[self.has_hand_l, 1] += dy
        hrp = self.hand_pos_r.copy()
        hrp[self.has_hand_r, 1] += dy
        return Wave3CaptureData(
            n_frames=self.n_frames,
            k_slots=self.k_slots,
            t_sec=self.t_sec.copy(),
            t_abs_sec=self.t_abs_sec.copy(),
            t_start_s=self.t_start_s,
            rc=self.rc.copy(),
            flags=self.flags.copy(),
            hmd_pos=hp,
            hmd_rot_wxyz=self.hmd_rot_wxyz.copy(),
            conn_mask=self.conn_mask.copy(),
            fresh_mask=self.fresh_mask.copy(),
            conn_per_slot=self.conn_per_slot.copy(),
            fresh_per_slot=self.fresh_per_slot.copy(),
            q_raw_wxyz=self.q_raw_wxyz.copy(),
            a_raw=self.a_raw.copy(),
            has_hand_l=self.has_hand_l.copy(),
            hand_pos_l=hlp,
            has_hand_rot_l=self.has_hand_rot_l.copy(),
            hand_rot_l_wxyz=self.hand_rot_l_wxyz.copy(),
            hand_need_reset_l=self.hand_need_reset_l.copy(),
            has_hand_r=self.has_hand_r.copy(),
            hand_pos_r=hrp,
            has_hand_rot_r=self.has_hand_rot_r.copy(),
            hand_rot_r_wxyz=self.hand_rot_r_wxyz.copy(),
            hand_need_reset_r=self.hand_need_reset_r.copy(),
            is_imu=self.is_imu.copy(),
            has_acceleration=self.has_acceleration.copy(),
            slot_mapping=self.slot_mapping.copy(),
            initial_bones_m=self.initial_bones_m.copy(),
            prior_status=self.prior_status,
            stand_window_s=self.stand_window_s,
            q_adj_wxyz=None if self.q_adj_wxyz is None else self.q_adj_wxyz.copy(),
            meta=self.meta,
            resets=self.resets,
            source_label=f"{self.source_label}_dy{dy:+.2f}",
        )

    def apply_so3_polarity_and_scramble(
        self,
        *,
        phys_for_raw: Sequence[int] = (8, 1, 5, 4, 3, 2, 6, 7, 0),
        seed: int = 4242,
        polarity_on_phys: Mapping[int, int] | None = None,
        r_rand_per_raw: np.ndarray | None = None,
    ) -> tuple[Wave3CaptureData, np.ndarray]:
        """Exact port of PPCT:3619-3725 and CMCT:3011 real-capture scramble + SO(3) + O_24 fault."""
        n, k = self.n_frames, self.k_slots
        k_perm = len(phys_for_raw)
        if polarity_on_phys is None:
            polarity_on_phys = {SLOT_HIP: O24_IDX_RZ180}
        if r_rand_per_raw is None:
            rng = JavaRandom(seed)
            r_rand = np.zeros((k, 3, 3), dtype=np.float64)
            for s in range(k):
                if s == 0:
                    r_rand[s] = so3_exp_mat3(0.0, math.pi, 0.0)
                elif s == 1:
                    r_rand[s] = so3_exp_mat3(0.0, 0.0, 0.5 * math.pi)
                elif s == 2:
                    r_rand[s] = so3_exp_mat3(math.pi, 0.0, 0.0)
                elif s < k_perm:
                    r_rand[s] = random_haar_mat3(rng)
                else:
                    r_rand[s] = np.eye(3, dtype=np.float64)
        else:
            r_rand = np.asarray(r_rand_per_raw, dtype=np.float64).reshape(k, 3, 3)

        full_phys = list(phys_for_raw) + list(range(k_perm, k))
        q_out = self.q_raw_wxyz.copy()
        a_out = self.a_raw.copy()
        conn_ps = self.conn_per_slot.copy()
        fresh_ps = self.fresh_per_slot.copy()
        is_imu = self.is_imu.copy()
        has_acc = self.has_acceleration.copy()

        for r_slot in range(k):
            p_slot = full_phys[r_slot]
            r_orig = quats_wxyz_to_mats(self.q_raw_wxyz[:, p_slot, :])
            r_new = r_orig @ r_rand[r_slot]
            q_out[:, r_slot] = mats_to_quats_wxyz(r_new)
            a_src = self.a_raw[:, p_slot, :]
            o24_idx = polarity_on_phys.get(p_slot, O24_IDX_IDENTITY)
            a_out[:, r_slot, :] = _inject_o24_polarity_batch(r_new, a_src, o24_idx)
            conn_ps[:, r_slot] = self.conn_per_slot[:, p_slot]
            fresh_ps[:, r_slot] = self.fresh_per_slot[:, p_slot]
            is_imu[r_slot] = self.is_imu[p_slot]
            has_acc[r_slot] = self.has_acceleration[p_slot]

        bits = (1 << np.arange(k, dtype=np.int32))[None, :]
        c_mask = np.sum(conn_ps.astype(np.int32) * bits, axis=1, dtype=np.int32)
        f_mask = np.sum(fresh_ps.astype(np.int32) * bits, axis=1, dtype=np.int32)

        out = Wave3CaptureData(
            n_frames=n,
            k_slots=k,
            t_sec=self.t_sec.copy(),
            t_abs_sec=self.t_abs_sec.copy(),
            t_start_s=self.t_start_s,
            rc=self.rc.copy(),
            flags=self.flags.copy(),
            hmd_pos=self.hmd_pos.copy(),
            hmd_rot_wxyz=self.hmd_rot_wxyz.copy(),
            conn_mask=c_mask,
            fresh_mask=f_mask,
            conn_per_slot=conn_ps,
            fresh_per_slot=fresh_ps,
            q_raw_wxyz=q_out,
            a_raw=a_out,
            has_hand_l=self.has_hand_l.copy(),
            hand_pos_l=self.hand_pos_l.copy(),
            has_hand_rot_l=self.has_hand_rot_l.copy(),
            hand_rot_l_wxyz=self.hand_rot_l_wxyz.copy(),
            hand_need_reset_l=self.hand_need_reset_l.copy(),
            has_hand_r=self.has_hand_r.copy(),
            hand_pos_r=self.hand_pos_r.copy(),
            has_hand_rot_r=self.has_hand_rot_r.copy(),
            hand_rot_r_wxyz=self.hand_rot_r_wxyz.copy(),
            hand_need_reset_r=self.hand_need_reset_r.copy(),
            is_imu=is_imu,
            has_acceleration=has_acc,
            slot_mapping=np.arange(k, dtype=np.int32),
            initial_bones_m=self.initial_bones_m.copy(),
            prior_status=self.prior_status,
            stand_window_s=self.stand_window_s,
            q_adj_wxyz=None,
            meta=self.meta,
            resets=self.resets,
            source_label=f"{self.source_label}_scrambled",
        )
        return out, r_rand


# Bounded in-memory slice cache matching SlimebinTestCache hygiene
_SLICE_CACHE_MAX = 16
_SLICE_CACHE: OrderedDict[tuple[Any, ...], Wave3CaptureData] = OrderedDict()


def clear_slice_cache() -> None:
    _SLICE_CACHE.clear()


def _parse_bones_from_meta(meta: dict[str, Any] | None) -> tuple[np.ndarray, str]:
    if not isinstance(meta, dict):
        return RAW_DEFAULT_BONES_13.copy(), "RAW_DEFAULT"
    bo = meta.get("boneOffsets")
    if not isinstance(bo, dict):
        return RAW_DEFAULT_BONES_13.copy(), "RAW_DEFAULT"
    bones = RAW_DEFAULT_BONES_13.copy()
    found_any = False
    for idx, key in enumerate(BONE_NAMES_13):
        val = bo.get(key)
        if val is not None and math.isfinite(float(val)):
            bones[idx] = float(val)
            found_any = True
    if not found_any:
        return RAW_DEFAULT_BONES_13.copy(), "RAW_DEFAULT"
    diff = float(np.max(np.abs(bones - RAW_DEFAULT_BONES_13)))
    status = "CALIBRATED" if diff > 1e-3 else "RAW_DEFAULT"
    return bones, status


def load_real_capture_slice(
    recording: str | Path,
    t_start_s: float = 0.0,
    t_end_s: float = math.inf,
    *,
    stride: int = 1,
    min_step_s: float = 0.0,
    k_slots: int = MAX_BODY_SLOTS,
    zero_t: bool = True,
    y_shift_m: float = 0.0,
    bones_source: str = "raw_default",
    stand_window_s: tuple[float, float] | None = None,
    use_cache: bool = True,
) -> Wave3CaptureData:
    """Load a real .slimebin + .meta.json + _resets.jsonl slice matching SlimebinTestCache/PPCT/CMCT."""
    path = recording if isinstance(recording, Path) else resolve_recording(recording, optional=False)
    assert path is not None
    eff_stride = max(1, int(stride))
    eff_min_step = float(min_step_s) if min_step_s > 0.0 else 0.0
    st = path.stat()
    cache_key = (
        str(path.resolve()),
        int(st.st_size),
        int(st.st_mtime_ns),
        float(t_start_s),
        float(t_end_s),
        eff_stride,
        eff_min_step,
        int(k_slots),
        bool(zero_t),
        float(y_shift_m),
        str(bones_source),
        stand_window_s,
    )
    if use_cache and cache_key in _SLICE_CACHE:
        _SLICE_CACHE.move_to_end(cache_key)
        return _SLICE_CACHE[cache_key]

    with load_slimebin(path, use_memmap=True, run_prescan=False) as rec:
        n_total = rec.n_frames
        meta = rec.meta
        resets_t = tuple(
            {
                "nano_time": r.nano_time,
                "wall_ms": r.wall_ms,
                "reset_counter": r.reset_counter,
                "reset_type": r.reset_type,
                "source": r.source,
            }
            for r in rec.resets
        )
        if n_total <= 0:
            raise ValueError(f"Empty SLIMEHR1 recording: {path}")

        na = rec.records["nano_time"]
        t0_ns = int(na[0])
        i0 = 0 if t_start_s <= 0.0 else int(np.searchsorted(na, t0_ns + int(t_start_s * 1e9), side="left"))
        i0 = max(0, min(i0, n_total - 1))
        if not math.isfinite(t_end_s):
            i1 = n_total
        else:
            i1 = int(np.searchsorted(na, t0_ns + int(t_end_s * 1e9), side="left"))
            i1 = max(i0 + 1, min(i1, n_total))

        sub = rec.records[i0:i1:eff_stride]
        t_abs_sub = (np.asarray(sub["nano_time"], dtype=np.int64) - t0_ns).astype(np.float64) * 1e-9
        if eff_min_step > 0.0:
            keep_list: list[int] = []
            next_t = -1e9
            for idx_i, tv in enumerate(t_abs_sub):
                fv = float(tv)
                if fv >= next_t:
                    keep_list.append(idx_i)
                    next_t = fv + eff_min_step
            keep_arr = np.asarray(keep_list, dtype=np.intp)
            sel = sub[keep_arr]
            t_abs = t_abs_sub[keep_arr]
        else:
            sel = sub
            t_abs = t_abs_sub

        n = int(sel.shape[0])
        if n == 0:
            raise ValueError(f"Empty slice [{t_start_s}, {t_end_s}] in {path}")

        t_sec = np.ascontiguousarray(t_abs - float(t_start_s) if zero_t else t_abs, dtype=np.float64)
        rc = np.ascontiguousarray(sel["reset_counter"], dtype=np.int32)
        flags = np.ascontiguousarray(sel["flags"], dtype=np.uint32)

        hmd_pos = np.ascontiguousarray(sel["native"]["pos"][:, 0, :], dtype=np.float64)
        hmd_rot_wxyz = quat_xyzw_to_wxyz(sel["native"]["rot"][:, 0, :])

        has_l = np.ascontiguousarray((flags & np.uint32(HR_FLAG_L_HAND_CONN)) != 0, dtype=np.bool_)
        has_r = np.ascontiguousarray((flags & np.uint32(HR_FLAG_R_HAND_CONN)) != 0, dtype=np.bool_)
        hand_pos_l = np.ascontiguousarray(sel["native"]["pos"][:, 1, :], dtype=np.float64)
        hand_pos_r = np.ascontiguousarray(sel["native"]["pos"][:, 2, :], dtype=np.float64)
        hand_pos_l[~has_l] = 0.0
        hand_pos_r[~has_r] = 0.0
        hand_rot_l_wxyz = quat_xyzw_to_wxyz(sel["native"]["rot"][:, 1, :])
        hand_rot_r_wxyz = quat_xyzw_to_wxyz(sel["native"]["rot"][:, 2, :])
        has_hand_rot_l = has_l.copy()
        has_hand_rot_r = has_r.copy()
        hand_need_reset_l = np.ones(n, dtype=np.bool_)
        hand_need_reset_r = np.ones(n, dtype=np.bool_)

        if y_shift_m != 0.0:
            hmd_pos[:, 1] += y_shift_m
            hand_pos_l[has_l, 1] += y_shift_m
            hand_pos_r[has_r, 1] += y_shift_m

        k_alloc = max(9, int(k_slots))
        q_raw_wxyz = np.zeros((n, k_alloc, 4), dtype=np.float64)
        q_raw_wxyz[..., 0] = 1.0
        q_raw_wxyz[:, :9, :] = quat_xyzw_to_wxyz(sel["imu"]["raw_rot"])

        q_adj_wxyz = np.zeros((n, k_alloc, 4), dtype=np.float64)
        q_adj_wxyz[..., 0] = 1.0
        q_adj_wxyz[:, :9, :] = quat_xyzw_to_wxyz(sel["imu"]["adj_rot"])

        a_raw = np.zeros((n, k_alloc, 3), dtype=np.float64)
        a_raw[:, :9, :] = np.asarray(sel["imu"]["lin_acc"], dtype=np.float64)
        a_bad = ~np.isfinite(a_raw)
        if np.any(a_bad):
            a_raw[a_bad] = 0.0

        ages = np.asarray(sel["imu"]["age_ms"], dtype=np.float64)
        conn_per_slot = np.zeros((n, k_alloc), dtype=np.bool_)
        fresh_per_slot = np.zeros((n, k_alloc), dtype=np.bool_)
        for j in range(9):
            c_j = (flags & np.uint32(1 << (HR_FLAG_IMU_CONN_BASE + j))) != 0
            conn_per_slot[:, j] = c_j
            fresh_per_slot[:, j] = c_j & (ages[:, j] > -0.5) & (ages[:, j] <= 100.0)

        bits = (1 << np.arange(k_alloc, dtype=np.int32))[None, :]
        conn_mask = np.sum(conn_per_slot.astype(np.int32) * bits, axis=1, dtype=np.int32)
        fresh_mask = np.sum(fresh_per_slot.astype(np.int32) * bits, axis=1, dtype=np.int32)

    if bones_source == "meta":
        init_bones, prior_status = _parse_bones_from_meta(meta)
    elif bones_source == "nikki":
        init_bones, prior_status = NIKKI_CAL_BONES_13.copy(), "CALIBRATED"
    else:
        init_bones, prior_status = RAW_DEFAULT_BONES_13.copy(), "RAW_DEFAULT"

    data = Wave3CaptureData(
        n_frames=n,
        k_slots=k_alloc,
        t_sec=t_sec,
        t_abs_sec=np.ascontiguousarray(t_abs, dtype=np.float64),
        t_start_s=float(t_start_s),
        rc=rc,
        flags=flags,
        hmd_pos=hmd_pos,
        hmd_rot_wxyz=hmd_rot_wxyz,
        conn_mask=conn_mask,
        fresh_mask=fresh_mask,
        conn_per_slot=conn_per_slot,
        fresh_per_slot=fresh_per_slot,
        q_raw_wxyz=q_raw_wxyz,
        a_raw=a_raw,
        has_hand_l=has_l,
        hand_pos_l=hand_pos_l,
        has_hand_rot_l=has_hand_rot_l,
        hand_rot_l_wxyz=hand_rot_l_wxyz,
        hand_need_reset_l=hand_need_reset_l,
        has_hand_r=has_r,
        hand_pos_r=hand_pos_r,
        has_hand_rot_r=has_hand_rot_r,
        hand_rot_r_wxyz=hand_rot_r_wxyz,
        hand_need_reset_r=hand_need_reset_r,
        is_imu=np.ones(k_alloc, dtype=np.bool_),
        has_acceleration=np.ones(k_alloc, dtype=np.bool_),
        slot_mapping=np.arange(k_alloc, dtype=np.int32),
        initial_bones_m=init_bones,
        prior_status=prior_status,
        stand_window_s=stand_window_s,
        q_adj_wxyz=q_adj_wxyz,
        meta=meta,
        resets=resets_t,
        source_label=f"{path.stem}[{t_start_s:.1f}..{t_end_s:.1f}]",
    )
    if use_cache:
        _SLICE_CACHE[cache_key] = data
        while len(_SLICE_CACHE) > _SLICE_CACHE_MAX:
            _SLICE_CACHE.popitem(last=False)
    return data


# ---------------------------------------------------------------------------
# 5. Synthetic Capture Bundles & Vectorized Kotlin-Parity Generators
# ---------------------------------------------------------------------------

@dataclass
class SyntheticCaptureBundle:
    """Synthetic capture with exact ground-truth proportions, floor, SO(3) mount, and drift."""

    capture: Wave3CaptureData
    true_bones_13: np.ndarray
    true_y_floor_m: float
    true_r_sensor_to_bone: np.ndarray  # (K, 3, 3)
    true_phi_world_rad: np.ndarray  # (K,)
    true_end_drift_rad: np.ndarray  # (K,)
    true_eye_m: float
    meta_truth: dict[str, Any] = field(default_factory=dict)


def _drift_profile_batch(frac: np.ndarray, curve: str) -> np.ndarray:
    if curve == "linear":
        return frac
    if curve == "quad":
        return 0.4 * frac + 0.6 * frac * frac
    if curve == "curved":
        return frac + 0.18 * np.sin(math.pi * frac)
    raise ValueError(f"Unknown drift_curve={curve!r}")


def _apply_role_swaps_in_place(
    q_raw: np.ndarray,
    a_raw: np.ndarray,
    is_imu: np.ndarray,
    has_acceleration: np.ndarray,
    role_swaps: Sequence[tuple[int, int]],
) -> None:
    for a_s, b_s in role_swaps:
        q_tmp = q_raw[:, a_s, :].copy()
        q_raw[:, a_s, :] = q_raw[:, b_s, :]
        q_raw[:, b_s, :] = q_tmp
        a_tmp = a_raw[:, a_s, :].copy()
        a_raw[:, a_s, :] = a_raw[:, b_s, :]
        a_raw[:, b_s, :] = a_tmp
        is_imu[a_s], is_imu[b_s] = is_imu[b_s], is_imu[a_s]
        has_acceleration[a_s], has_acceleration[b_s] = has_acceleration[b_s], has_acceleration[a_s]


def _rigid_body_fk_hmd_pos_batch(
    r_tor: np.ndarray,
    r_th: np.ndarray,
    r_sh: np.ndarray,
    r_h: np.ndarray,
    bones_13: np.ndarray = NIKKI_MRFT_BONES_13,
    y_floor: float = 0.0,
    hip_bx: Any = 0.0,
    hip_bz: Any = 0.0,
) -> np.ndarray:
    """Vectorized port of CMCT.rigidBodyFkHmdPos (CMCT:1668-1699)."""
    l_head = float(bones_13[BONE_HEAD])
    l_neck = float(bones_13[BONE_NECK])
    l_spine = float(bones_13[BONE_HIP] + bones_13[BONE_WAIST] + bones_13[BONE_CHEST] + bones_13[BONE_UPPER_CHEST])
    l_th = float(bones_13[BONE_UPPER_LEG])
    l_lleg = float(bones_13[BONE_LOWER_LEG])
    h_ank = 0.125 * l_lleg
    l_ti = max(0.20, l_lleg - h_ank)

    p_hip = l_ti * r_sh[:, :, 1] + l_th * r_th[:, :, 1]
    p_hip[:, 0] += hip_bx
    p_hip[:, 1] += y_floor + h_ank
    p_hip[:, 2] += hip_bz
    p_neck = p_hip + l_spine * r_tor[:, :, 1]
    return np.ascontiguousarray(p_neck + l_neck * r_h[:, :, 1] - l_head * r_h[:, :, 2], dtype=np.float64)


def generate_ucst_synthetic_capture(
    *,
    seed: int = 12345,
    dur_sec: float = 36.0,
    fs_hz: float = 80.0,
    bones: Sequence[float] | np.ndarray = UCST_TRUE_BONES_SUBJECT0,
    y_floor_m: float = 0.0,
    active_slots: Sequence[int] = SLOTS_9T,
    include_controllers: bool = True,
    mount_mode: str = "haar",
    yaw_drift_deg: float = 0.0,
    drift_curve: str = "linear",
    polarity_inject: Mapping[int, int] | None = None,
    role_swaps: Sequence[tuple[int, int]] = (),
    optical_slots: Sequence[int] = (),
    stand_only: bool = False,
    psi_body0_rad: float = 0.35,
    has_acc: bool = True,
) -> SyntheticCaptureBundle:
    """Exact port of UnifiedCalibrationSolverTest.generateSyntheticCapture (UCST:155-547).

    Supports stature 1.48..2.00 m, 6T/7T/8T+feet/9T, arbitrary SO(3) mounts, constant or curved
    yaw drift (e.g. 20 deg / 36 s = 33.3 deg/min for UCST:830), O_24 Rz180 accel flips, role swaps,
    6-DoF optical slots, stand-only unobservable captures, and kinematic-only has_acc=False mode.
    """
    rng = JavaRandom(seed)
    n = max(40, int(dur_sec * fs_hz))
    dt = 1.0 / float(fs_hz)
    t_sec = np.arange(n, dtype=np.float64) * dt
    bones_arr = np.asarray(bones, dtype=np.float64).copy()
    active_tuple = tuple(int(s) for s in active_slots)
    opt_set = {int(s) for s in optical_slots}
    pol_map = {} if polarity_inject is None else {int(k): int(v) for k, v in polarity_inject.items()}

    l_head = float(bones_arr[BONE_HEAD])
    l_neck = float(bones_arr[BONE_NECK])
    l_ch_tot = float(bones_arr[BONE_UPPER_CHEST] + bones_arr[BONE_CHEST])
    l_wa = float(bones_arr[BONE_WAIST])
    l_hip = float(bones_arr[BONE_HIP])
    w_hip = float(bones_arr[BONE_HIPS_WIDTH])
    l_th = float(bones_arr[BONE_UPPER_LEG])
    l_lleg = float(bones_arr[BONE_LOWER_LEG])
    h_ank = 0.125 * l_lleg
    l_ti = l_lleg - h_ank
    w_sh = float(bones_arr[BONE_SHOULDERS_WIDTH])
    d_sh = float(bones_arr[BONE_SHOULDERS_DISTANCE])
    l_ua = float(bones_arr[BONE_UPPER_ARM])
    l_la = float(bones_arr[BONE_LOWER_ARM])
    d_eff = math.hypot(l_la + R_AX_CTRL, R_RAD_CTRL)

    r_sb_true = np.broadcast_to(np.eye(3, dtype=np.float64), (MAX_BODY_SLOTS, 3, 3)).copy()
    phi_world_true = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    end_drift_true = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    for k in active_tuple:
        if mount_mode == "identity":
            r_sb_true[k] = np.eye(3, dtype=np.float64)
        elif mount_mode == "worstcase":
            if k == SLOT_HIP:
                r_sb_true[k] = rot_y_mat3(math.pi)
            elif k == SLOT_WAIST:
                r_sb_true[k] = rot_z_mat3(0.5 * math.pi)
            elif k in (SLOT_L_TH, SLOT_R_TH):
                r_sb_true[k] = rot_x_mat3(math.pi)
            elif k == SLOT_L_SH:
                r_sb_true[k] = rot_y_mat3(-0.5 * math.pi)
            elif k == SLOT_R_SH:
                r_sb_true[k] = rot_y_mat3(+0.5 * math.pi)
            else:
                r_sb_true[k] = random_haar_mat3(rng)
        else:
            r_sb_true[k] = random_haar_mat3(rng)
        phi_world_true[k] = (rng.next_double() * 2.0 - 1.0) * math.pi
        if k not in opt_set and abs(yaw_drift_deg) > 1e-9:
            sgn = 1.0 if (k % 2 == 0) else -1.0
            end_drift_true[k] = sgn * yaw_drift_deg * DEG_TO_RAD

    strap_rel = np.array(
        (
            (0.00, 0.02, -0.09),
            (0.00, 0.10, -0.09),
            (0.00, 0.18, -0.11),
            (-0.05, -0.20, -0.06),
            (+0.05, -0.20, -0.06),
            (-0.04, -0.21, -0.05),
            (+0.04, -0.21, -0.05),
            (-0.04, -0.15, 0.02),
            (+0.04, -0.15, 0.02),
            (0.00, -0.02, -0.08),
            (0.00, -0.02, -0.08),
        ),
        dtype=np.float64,
    )

    two_pi = 2.0 * math.pi
    zeros_n = np.zeros(n, dtype=np.float64)
    if stand_only:
        s_head = s_squat = s_arm = s_walk = zeros_n
    else:
        s_head = smooth_windows(t_sec, 3.0, 9.0, 0.7)
        s_squat = smooth_windows(t_sec, 9.5, 21.0, 0.8)
        s_arm = smooth_windows(t_sec, 21.5, 30.0, 0.8)
        s_walk = smooth_windows(t_sec, 30.5, dur_sec - 1.5, 0.7)

    body_yaw = psi_body0_rad + s_walk * 0.55 * np.sin(0.7 * (t_sec - 30.5))
    ry_body = rot_y_mats(body_yaw)

    sq_wave = s_squat * 0.5 * (1.0 - np.cos(two_pi * (t_sec - 9.5) / 3.4))
    bow_wave = s_squat * 0.5 * (1.0 - np.cos(two_pi * (t_sec - 11.2) / 4.3))
    side_wave = s_squat * np.sin(two_pi * (t_sec - 9.5) / 5.7)
    walk_ph = two_pi * 1.15 * (t_sec - 30.5)
    sin_w = np.sin(walk_ph)
    cos_w = np.cos(walk_ph)
    sin_2w = np.sin(2.0 * walk_ph)

    sh_pitch_l = 0.56 * sq_wave + s_walk * 0.35 * sin_w
    sh_pitch_r = 0.56 * sq_wave - s_walk * 0.35 * sin_w
    th_pitch_l = -1.05 * sq_wave + s_walk * (-0.30 * sin_w - 0.18 * (1.0 - cos_w))
    th_pitch_r = -1.05 * sq_wave + s_walk * (0.30 * sin_w - 0.18 * (1.0 + cos_w))
    hip_pitch = 0.38 * sq_wave + 0.52 * bow_wave + s_walk * 0.08 * sin_2w
    wa_pitch = 0.48 * sq_wave + 0.72 * bow_wave + s_walk * 0.06 * sin_2w
    ch_pitch = 0.55 * sq_wave + 0.85 * bow_wave + s_walk * 0.05 * sin_2w
    ch_roll = s_walk * 0.06 * cos_w
    upper_roll = 0.14 * side_wave
    hip_yaw = s_walk * 0.25 * sin_w

    ua_abd_l = s_arm * (1.25 * (0.5 - 0.5 * np.cos(two_pi * (t_sec - 21.5) / 4.2))) + s_walk * 0.15 * sin_w
    ua_abd_r = s_arm * (1.20 * (0.5 - 0.5 * np.cos(two_pi * (t_sec - 22.3) / 3.5))) - s_walk * 0.15 * sin_w
    ua_flx_l = s_arm * 0.55 * np.sin(two_pi * (t_sec - 21.5) / 2.9) + s_walk * 0.30 * sin_w
    ua_flx_r = s_arm * 0.55 * np.sin(two_pi * (t_sec - 21.5) / 2.3) - s_walk * 0.30 * sin_w
    foot_wave = s_walk * 0.30 * np.sin(walk_ph - 0.5)

    slot_eulers = (
        (hip_pitch, hip_yaw, 0.5 * ch_roll),
        (wa_pitch, 0.5 * hip_yaw, 0.75 * ch_roll + 0.6 * upper_roll),
        (ch_pitch, zeros_n, ch_roll + upper_roll),
        (th_pitch_l, zeros_n, zeros_n),
        (th_pitch_r, zeros_n, zeros_n),
        (sh_pitch_l, zeros_n, zeros_n),
        (sh_pitch_r, zeros_n, zeros_n),
        (ua_flx_l, zeros_n, -ua_abd_l),
        (ua_flx_r, zeros_n, +ua_abd_r),
        (foot_wave, zeros_n, zeros_n),
        (-foot_wave, zeros_n, zeros_n),
    )
    r_w_all = np.empty((MAX_BODY_SLOTS, n, 3, 3), dtype=np.float64)
    for s_idx, (rx, ry, rz) in enumerate(slot_eulers):
        r_w_all[s_idx] = ry_body @ so3_exp_mats(rx, ry, rz)

    head_yaw = s_head * 0.75 * np.sin(two_pi * (t_sec - 3.0) / 3.0)
    head_pitch = s_head * 0.45 * np.sin(two_pi * (t_sec - 3.0) / 2.1) + 0.3 * ch_pitch
    head_roll = s_head * 0.25 * np.sin(two_pi * (t_sec - 3.0) / 2.7)
    r_hmd = ry_body @ so3_exp_mats(head_pitch, head_yaw, head_roll)
    hmd_rot_wxyz = mats_to_quats_wxyz(r_hmd)

    ank_l_base_x = -0.5 * w_hip * math.cos(psi_body0_rad)
    ank_l_base_z = +0.5 * w_hip * math.sin(psi_body0_rad)
    ank_y_base = y_floor_m + h_ank
    walk_tx = s_walk * 0.45 * np.sin(0.65 * (t_sec - 30.5))
    walk_tz = s_walk * (-0.55 * (1.0 - np.cos(0.65 * (t_sec - 30.5))))
    walk_lift_l = s_walk * 0.05 * np.maximum(0.0, sin_w)
    ank_l = np.column_stack((ank_l_base_x + walk_tx, ank_y_base + walk_lift_l, ank_l_base_z + walk_tz))

    r_hip = r_w_all[SLOT_HIP]
    r_wa = r_w_all[SLOT_WAIST]
    r_ch = r_w_all[SLOT_CHEST]
    r_th_l = r_w_all[SLOT_L_TH]
    r_th_r = r_w_all[SLOT_R_TH]
    r_sh_l = r_w_all[SLOT_L_SH]
    r_sh_r = r_w_all[SLOT_R_SH]
    r_ua_l = r_w_all[SLOT_L_UA]
    r_ua_r = r_w_all[SLOT_R_UA]

    kn_l = ank_l + l_ti * r_sh_l[:, :, 1]
    hs_l = kn_l + l_th * r_th_l[:, :, 1]
    hip = hs_l + 0.5 * w_hip * r_hip[:, :, 0]
    hs_r = hip + 0.5 * w_hip * r_hip[:, :, 0]
    kn_r = hs_r - l_th * r_th_r[:, :, 1]
    ank_r = kn_r - l_ti * r_sh_r[:, :, 1]

    wa_bot = hip + l_hip * r_hip[:, :, 1]
    ch_bot = wa_bot + l_wa * r_wa[:, :, 1]
    neck = ch_bot + l_ch_tot * r_ch[:, :, 1]
    hmd_pos = np.ascontiguousarray(neck - (r_hmd @ np.array((0.0, -l_neck, l_head), dtype=np.float64)), dtype=np.float64)

    sh_l = neck - 0.5 * w_sh * r_ch[:, :, 0] - d_sh * r_ch[:, :, 1]
    sh_r = neck + 0.5 * w_sh * r_ch[:, :, 0] - d_sh * r_ch[:, :, 1]
    el_l = sh_l - l_ua * r_ua_l[:, :, 1]
    el_r = sh_r - l_ua * r_ua_r[:, :, 1]

    has_hand_l = np.full(n, include_controllers, dtype=np.bool_)
    has_hand_r = np.full(n, include_controllers, dtype=np.bool_)
    hand_pos_l = np.zeros((n, 3), dtype=np.float64)
    hand_pos_r = np.zeros((n, 3), dtype=np.float64)
    hand_rot_l_wxyz = np.zeros((n, 4), dtype=np.float64)
    hand_rot_r_wxyz = np.zeros((n, 4), dtype=np.float64)
    hand_rot_l_wxyz[:, 0] = 1.0
    hand_rot_r_wxyz[:, 0] = 1.0
    if include_controllers:
        el_bend_l = 0.25 + s_arm * (1.65 * (0.5 - 0.5 * np.cos(two_pi * (t_sec - 21.5) / 2.2))) + s_walk * 0.45
        el_bend_r = 0.25 + s_arm * (1.65 * (0.5 - 0.5 * np.cos(two_pi * (t_sec - 22.1) / 1.85))) + s_walk * 0.45
        hand_loc_l = np.column_stack((zeros_n, -d_eff * np.cos(el_bend_l), -d_eff * np.sin(el_bend_l)))
        hand_loc_r = np.column_stack((zeros_n, -d_eff * np.cos(el_bend_r), -d_eff * np.sin(el_bend_r)))
        hand_pos_l = np.ascontiguousarray(el_l + np.einsum("nij,nj->ni", r_ua_l, hand_loc_l), dtype=np.float64)
        hand_pos_r = np.ascontiguousarray(el_r + np.einsum("nij,nj->ni", r_ua_r, hand_loc_r), dtype=np.float64)

    anchors = (hip, wa_bot, ch_bot, hs_l, hs_r, kn_l, kn_r, sh_l, sh_r, ank_l, ank_r)
    p_trk_all = np.empty((MAX_BODY_SLOTS, n, 3), dtype=np.float64)
    for s_idx in range(MAX_BODY_SLOTS):
        p_trk_all[s_idx] = anchors[s_idx] + (r_w_all[s_idx] @ strap_rel[s_idx])

    k_slots = MAX_BODY_SLOTS
    q_raw_wxyz = np.zeros((n, k_slots, 4), dtype=np.float64)
    q_raw_wxyz[..., 0] = 1.0
    a_raw = np.zeros((n, k_slots, 3), dtype=np.float64)
    conn_per_slot = np.zeros((n, k_slots), dtype=np.bool_)
    is_imu = np.array([k not in opt_set for k in range(k_slots)], dtype=np.bool_)
    has_acceleration = np.array([has_acc and (k not in opt_set) for k in range(k_slots)], dtype=np.bool_)

    mask_all = 0
    for k in active_tuple:
        mask_all |= 1 << k
        conn_per_slot[:, k] = True
    conn_mask = np.full(n, mask_all, dtype=np.int32)

    frac = np.arange(n, dtype=np.float64) / float(max(1, n - 1))
    drift_prof = _drift_profile_batch(frac, drift_curve)
    a_world = np.zeros((n, 3), dtype=np.float64)
    for k in active_tuple:
        if has_acceleration[k]:
            central_diff2_non_uniform(np.ascontiguousarray(p_trk_all[k]), n, 3, t_sec, GAP_RESET_S, a_world)
        o24_bug = pol_map.get(k, O24_IDX_IDENTITY)
        gauge_yaw = -phi_world_true[k] + end_drift_true[k] * drift_prof
        ry_gauge = rot_y_mats(gauge_yaw)
        r_raw_mat = (ry_gauge @ r_w_all[k]) @ r_sb_true[k].T
        q_raw_wxyz[:, k] = mats_to_quats_wxyz(r_raw_mat)
        if has_acceleration[k]:
            aw_g = np.einsum("nij,nj->ni", ry_gauge, a_world)
            a_raw[:, k, :] = _inject_o24_polarity_batch(r_raw_mat, aw_g, o24_bug)

    _apply_role_swaps_in_place(q_raw_wxyz, a_raw, is_imu, has_acceleration, role_swaps)

    cap = Wave3CaptureData(
        n_frames=n,
        k_slots=k_slots,
        t_sec=t_sec,
        t_abs_sec=t_sec.copy(),
        t_start_s=0.0,
        rc=np.zeros(n, dtype=np.int32),
        flags=np.zeros(n, dtype=np.uint32),
        hmd_pos=hmd_pos,
        hmd_rot_wxyz=hmd_rot_wxyz,
        conn_mask=conn_mask,
        fresh_mask=conn_mask.copy(),
        conn_per_slot=conn_per_slot,
        fresh_per_slot=conn_per_slot.copy(),
        q_raw_wxyz=q_raw_wxyz,
        a_raw=a_raw,
        has_hand_l=has_hand_l,
        hand_pos_l=hand_pos_l,
        has_hand_rot_l=np.zeros(n, dtype=np.bool_),
        hand_rot_l_wxyz=hand_rot_l_wxyz,
        hand_need_reset_l=np.ones(n, dtype=np.bool_),
        has_hand_r=has_hand_r,
        hand_pos_r=hand_pos_r,
        has_hand_rot_r=np.zeros(n, dtype=np.bool_),
        hand_rot_r_wxyz=hand_rot_r_wxyz,
        hand_need_reset_r=np.ones(n, dtype=np.bool_),
        is_imu=is_imu,
        has_acceleration=has_acceleration,
        slot_mapping=np.arange(k_slots, dtype=np.int32),
        initial_bones_m=UCST_DEFAULT_INIT_BONES_13.copy(),
        prior_status="RAW_DEFAULT",
        stand_window_s=(0.0, 2.5),
        source_label=f"synth_ucst_s{seed}_{mount_mode}",
    )
    return SyntheticCaptureBundle(
        capture=cap,
        true_bones_13=bones_arr,
        true_y_floor_m=float(y_floor_m),
        true_r_sensor_to_bone=r_sb_true,
        true_phi_world_rad=phi_world_true,
        true_end_drift_rad=end_drift_true,
        true_eye_m=eye_height_from_bones_13(bones_arr),
    )


def generate_ppct_v2_synthetic_capture(
    *,
    eye_m: float = 1.76,
    bones_13: Sequence[float] | np.ndarray | None = None,
    mount_yaw_deg: Sequence[float] = (37.0, -142.0, 88.0, -63.0, 155.0, -118.0, 29.0, -95.0, 121.0),
    mount_tilt_deg: Sequence[float] = (6.0, -8.0, 10.0, -7.0, 9.0, -5.0, 7.0, -11.0, 8.0),
    connected_mask: int = MASK_9T,
    y_floor_shift_m: float = 0.0,
    include_arm_moves: bool = True,
    arm_straight_only: bool = False,
    desk_controllers: bool = False,
    stationary_arms: bool = False,
    teleport_10pct: bool = False,
    optical_zero_offset: bool = False,
    hands_have_rot: bool = True,
    noisy_hand_rot: bool = False,
    max_elbow_deg: float = 115.0,
    has_acc: bool = True,
    optical_slots: Sequence[int] = (),
    polarity_inject: Mapping[int, int] | None = None,
    role_swaps: Sequence[tuple[int, int]] = (),
    seed: int = 777,
    k_slots: int = MAX_BODY_SLOTS,
) -> SyntheticCaptureBundle:
    """Exact port of PPCT.generateSyntheticV2Sequence (PPCT:316-579) with W7/W8/W9 fixes preserved:
    - Anatomical hAnk = 0.0385 * eyeH (Short_150_6T fix)
    - Anatomical ribcage-stiff w6t = 12.5/18 = 0.694 (chP=-42, waP=-36.5, hiP=-24)
    - Smooth C1 arm curls (sEnv = sin(pi * u)) with zero 1-tick teleport spikes
    - Exact FK a_raw via central_diff2_non_uniform when has_acc=True
    """
    truth = (
        scale_bones_13(RAW_DEFAULT_BONES_13, eye_m, scale_shoulders_width=True)
        if bones_13 is None
        else np.asarray(bones_13, dtype=np.float64).copy()
    )
    l_head, l_neck = float(truth[BONE_HEAD]), float(truth[BONE_NECK])
    l_uch, l_ch = float(truth[BONE_UPPER_CHEST]), float(truth[BONE_CHEST])
    l_wa, l_hi = float(truth[BONE_WAIST]), float(truth[BONE_HIP])
    l_th, l_sn = float(truth[BONE_UPPER_LEG]), float(truth[BONE_LOWER_LEG])
    w_hip = float(truth[BONE_HIPS_WIDTH])
    sh_w, sh_d = float(truth[BONE_SHOULDERS_WIDTH]), float(truth[BONE_SHOULDERS_DISTANCE])
    l_ua, l_la = float(truth[BONE_UPPER_ARM]), float(truth[BONE_LOWER_ARM])

    eye_h = eye_height_from_bones_13(truth)
    h_ank = 0.0385 * eye_h
    l_sh_rot = l_sn - h_ank
    imu_scale = eye_h / 1.62

    rm_q = np.array(
        [
            euler_yzx_deg_to_quat_wxyz(float(mount_yaw_deg[k]), float(mount_tilt_deg[k]), -0.4 * float(mount_tilt_deg[k]))
            for k in range(9)
        ],
        dtype=np.float64,
    )
    half_horiz = np.array(euler_yzx_deg_to_quat_wxyz(180.0, 0.0, 0.0), dtype=np.float64)
    rng = JavaRandom(seed)
    opt_set = {int(s) for s in optical_slots}
    pol_map = {} if polarity_inject is None else {int(k): int(v) for k, v in polarity_inject.items()}

    n = 750  # 30 s @ 25 Hz
    k_alloc = max(9, int(k_slots))
    t_arr = np.arange(n, dtype=np.float64) * 0.04
    two_pi = 2.0 * math.pi
    zeros_n = np.zeros(n, dtype=np.float64)

    has_l_flag = (connected_mask & (1 << 7)) != 0
    has_r_flag = (connected_mask & (1 << 8)) != 0
    has_l = np.full(n, has_l_flag, dtype=np.bool_)
    has_r = np.full(n, has_r_flag, dtype=np.bool_)

    # Head waveforms
    m_head = (t_arr >= 2.5) & (t_arr <= 6.5)
    ph_h = (t_arr - 2.5) / 4.0
    h_yaw = np.where(m_head, 45.0 * np.sin(two_pi * ph_h), 0.0)
    h_pitch = np.where(m_head, 20.0 * np.sin(4.0 * math.pi * ph_h), 0.0)

    # Torso & leg waveforms
    m_sq = (t_arr >= 6.5) & (t_arr <= 15.0)
    m_lr = (t_arr > 15.0) & (t_arr <= 20.5)
    sq_sin = np.sin(math.pi * (t_arr - 6.5) / 4.25)
    sq = np.maximum(0.0, sq_sin)
    ph_sq = np.abs(sq_sin)
    side_w = np.where(t_arr < 10.75, 1.0, -1.0)
    lr = np.sin(two_pi * (t_arr - 15.0) / 5.5)

    ch_p = np.where(m_sq, -42.0 * ph_sq, np.where(m_lr, -22.0 * np.abs(lr), 0.0))
    wa_p = np.where(m_sq, -36.5 * ph_sq, np.where(m_lr, 0.68 * (-22.0 * np.abs(lr)), 0.0))
    hi_p = np.where(m_sq, -24.0 * ph_sq, 0.0)
    th_p = np.where(m_sq, 55.0 * ph_sq, 0.0)
    sh_p = np.where(m_sq, -26.0 * ph_sq, 0.0)
    ch_r = np.where(m_sq, 6.0 * side_w * sq, np.where(m_lr, 26.0 * lr, 0.0))
    wa_r = np.where(m_sq, 5.0 * side_w * sq, np.where(m_lr, 18.0 * lr, 0.0))
    hi_r = np.where(m_lr, 10.0 * lr, 0.0)

    q_hip = _euler_yzx_deg_to_quats_wxyz(0.0, hi_p, hi_r)
    q_waist = _euler_yzx_deg_to_quats_wxyz(0.0, wa_p, wa_r)
    q_chest = _euler_yzx_deg_to_quats_wxyz(0.0, ch_p, ch_r)
    q_thigh = _euler_yzx_deg_to_quats_wxyz(0.0, th_p, 0.0)
    q_shin = _euler_yzx_deg_to_quats_wxyz(0.0, sh_p, 0.0)
    q_head = _euler_yzx_deg_to_quats_wxyz(h_yaw, ch_p * 0.4 + h_pitch, ch_r * 0.4)

    s0 = _qrot_batch(q_shin, 0.0, l_sh_rot, 0.0)
    s1 = _qrot_batch(q_thigh, 0.0, l_th, 0.0)
    xh = _qrot_batch(q_hip, w_hip, 0.0, 0.0)
    s2 = _qrot_batch(q_hip, 0.0, l_hi, 0.0)
    s3 = _qrot_batch(q_waist, 0.0, l_wa, 0.0)
    s4 = _qrot_batch(q_chest, 0.0, l_uch + l_ch, 0.0)
    s5 = _qrot_batch(q_head, 0.0, l_neck, 0.0)
    s6 = _qrot_batch(q_head, 0.0, 0.0, -l_head)

    p_kn_r = s0.copy()
    p_kn_r[:, 0] += 0.5 * w_hip
    p_kn_r[:, 1] += y_floor_shift_m + h_ank
    p_hp_r = p_kn_r + s1
    p_hp_mid = p_hp_r - 0.5 * xh
    p_hp_l = p_hp_mid - 0.5 * xh
    p_kn_l = p_hp_l - s1
    p_wa_bot = p_hp_mid + s2
    p_ch_bot = p_wa_bot + s3
    p_neck = p_ch_bot + s4
    hmd_pos = np.ascontiguousarray(p_neck + s5 + s6, dtype=np.float64)
    hmd_rot = q_head

    # Arm waveforms
    ly = zeros_n.copy()
    lp = zeros_n.copy()
    lr_a = zeros_n.copy()
    el_l = zeros_n.copy()
    ry = zeros_n.copy()
    rp = zeros_n.copy()
    rr_a = zeros_n.copy()
    el_r = zeros_n.copy()
    if include_arm_moves and (not stationary_arms):
        m_a1 = (t_arr >= 20.5) & (t_arr < 24.5)
        m_a2 = (t_arr >= 24.5) & (t_arr <= 29.5)
        u1 = (t_arr - 20.5) / 4.0
        sin_pi_u1 = np.sin(math.pi * u1)
        sin_2pi_u1 = np.sin(two_pi * u1)
        u2 = (t_arr - 24.5) / 5.0
        s_env2 = np.sin(math.pi * u2)
        sin_2pi_u2 = np.sin(two_pi * u2)

        lp = np.where(m_a1, 55.0 * sin_pi_u1, np.where(m_a2, 40.0 * s_env2 + 35.0 * sin_2pi_u2, 0.0))
        rp = np.where(m_a1, 55.0 * sin_pi_u1, np.where(m_a2, 40.0 * s_env2 - 35.0 * sin_2pi_u2, 0.0))
        lr_a = np.where(m_a1, -70.0 * sin_pi_u1, np.where(m_a2, -45.0 * s_env2, 0.0))
        rr_a = np.where(m_a1, 70.0 * sin_pi_u1, np.where(m_a2, 45.0 * s_env2, 0.0))
        ly = np.where(m_a1, 25.0 * sin_2pi_u1, np.where(m_a2, 25.0 * sin_2pi_u2, 0.0))
        ry = -ly
        if not arm_straight_only:
            el_l = np.where(
                m_a1,
                min(20.0, max_elbow_deg * 0.3) * sin_pi_u1,
                np.where(m_a2, max_elbow_deg * (0.5 - 0.5 * np.cos(4.0 * math.pi * u2)), 0.0),
            )
            el_r = el_l.copy()
            lp = np.where(m_sq, -25.0 * ph_sq, lp)
            rp = np.where(m_sq, -25.0 * ph_sq, rp)

    q_ua_l = _euler_yzx_deg_to_quats_wxyz(ly, lp, lr_a)
    q_ua_r = _euler_yzx_deg_to_quats_wxyz(ry, rp, rr_a)
    q_la_l = _euler_yzx_deg_to_quats_wxyz(ly, lp + el_l, lr_a)
    q_la_r = _euler_yzx_deg_to_quats_wxyz(ry, rp + el_r, rr_a)

    q_raw = np.zeros((n, k_alloc, 4), dtype=np.float64)
    q_raw[..., 0] = 1.0
    bone_q = (q_hip, q_waist, q_chest, q_thigh, q_thigh, q_shin, q_shin, q_ua_l, q_ua_r)
    for k in range(9):
        if (connected_mask & (1 << k)) != 0:
            q_raw[:, k] = _qmul_batch(bone_q[k], rm_q[k])

    # Hands (preserving exact interleaved Left/Right JavaRandom draw order on i % 3 == 1)
    plh = np.zeros((n, 3), dtype=np.float64)
    prh = np.zeros((n, 3), dtype=np.float64)
    qlh = np.zeros((n, 4), dtype=np.float64)
    qrh = np.zeros((n, 4), dtype=np.float64)
    qlh[:, 0] = 1.0
    qrh[:, 0] = 1.0

    noisy_idx = np.arange(1, n, 3, dtype=np.intp)
    noisy_l_deg = noisy_r_deg = None
    if (not desk_controllers) and optical_zero_offset and hands_have_rot and noisy_hand_rot:
        n_noisy = noisy_idx.size
        noisy_l_deg = np.zeros((n_noisy, 3), dtype=np.float64)
        noisy_r_deg = np.zeros((n_noisy, 3), dtype=np.float64)
        for j in range(n_noisy):
            if has_l_flag:
                noisy_l_deg[j, 0] = (rng.next_double() - 0.5) * 240.0
                noisy_l_deg[j, 1] = (rng.next_double() - 0.5) * 160.0
                noisy_l_deg[j, 2] = (rng.next_double() - 0.5) * 160.0
            if has_r_flag:
                noisy_r_deg[j, 0] = (rng.next_double() - 0.5) * 240.0
                noisy_r_deg[j, 1] = (rng.next_double() - 0.5) * 160.0
                noisy_r_deg[j, 2] = (rng.next_double() - 0.5) * 160.0

    sh_o_l = _qrot_batch(q_chest, -0.5 * sh_w, -sh_d, 0.0)
    sh_o_r = _qrot_batch(q_chest, +0.5 * sh_w, -sh_d, 0.0)
    p_sh_l = p_neck + sh_o_l
    p_sh_r = p_neck + sh_o_r

    tp_mask = (np.arange(n) % 10) == 3 if teleport_10pct else None
    for side_flag, sh_o, qu, ql, p_dst, q_dst, noisy_deg in (
        (has_l_flag, sh_o_l, q_ua_l, q_la_l, plh, qlh, noisy_l_deg),
        (has_r_flag, sh_o_r, q_ua_r, q_la_r, prh, qrh, noisy_r_deg),
    ):
        if not side_flag:
            continue
        if desk_controllers:
            p_dst[:, 0] = 1.4
            p_dst[:, 1] = y_floor_shift_m + 0.78
            p_dst[:, 2] = 1.2
            q_dst[:] = euler_yzx_deg_to_quat_wxyz(20.0, 0.0, 0.0)
            continue
        ua_v = _qrot_batch(qu, 0.0, -l_ua, 0.0)
        la_v = _qrot_batch(ql, 0.0, -l_la, 0.0)
        w_pos = p_neck + sh_o + ua_v + la_v
        if optical_zero_offset:
            if not hands_have_rot:
                qc = np.zeros((n, 4), dtype=np.float64)
                qc[:, 0] = 1.0
            elif noisy_hand_rot:
                qc = _euler_yzx_deg_to_quats_wxyz(25.0 * np.sin(0.7 * t_arr), 15.0 * np.cos(0.9 * t_arr), 0.0)
                assert noisy_deg is not None
                qc[noisy_idx] = _euler_yzx_deg_to_quats_wxyz(noisy_deg[:, 0], noisy_deg[:, 1], noisy_deg[:, 2])
            else:
                qc = _euler_yzx_deg_to_quats_wxyz(
                    35.0 * np.sin(two_pi * 0.4 * t_arr),
                    20.0 * np.cos(two_pi * 0.3 * t_arr),
                    25.0 * np.sin(t_arr),
                )
            p_val = w_pos
        else:
            qc = _qmul_batch(ql, half_horiz)
            ow = _qrot_batch(qc, 0.0, R_RAD_CTRL, -R_AX_CTRL)
            p_val = w_pos - ow
        if tp_mask is not None:
            p_val = p_val.copy()
            p_val[tp_mask, 0] += 3.0
            p_val[tp_mask, 1] += 2.5
        p_dst[:] = p_val
        q_dst[:] = qc

    p_imu_world = np.empty((n, 9, 3), dtype=np.float64)
    imu_specs = (
        (0, p_hp_mid, q_hip, 0.0, 0.0, 0.06),
        (1, p_wa_bot, q_waist, 0.0, 0.5 * l_wa, 0.06),
        (2, p_ch_bot, q_chest, 0.0, 0.5 * (l_uch + l_ch), 0.06),
        (3, p_hp_l, q_thigh, -0.02, -0.21 * imu_scale, 0.0),
        (4, p_hp_r, q_thigh, +0.02, -0.21 * imu_scale, 0.0),
        (5, p_kn_l, q_shin, 0.0, -0.25 * imu_scale, 0.0),
        (6, p_kn_r, q_shin, 0.0, -0.25 * imu_scale, 0.0),
        (7, p_sh_l, q_ua_l, 0.0, -0.15 * imu_scale, 0.0),
        (8, p_sh_r, q_ua_r, 0.0, -0.15 * imu_scale, 0.0),
    )
    for s_idx, base, qs, ux, uy, uz in imu_specs:
        p_imu_world[:, s_idx] = base + _qrot_batch(qs, ux, uy, uz)

    q_raw = normalize_quat_batch_wxyz(q_raw)
    a_raw = np.zeros((n, k_alloc, 3), dtype=np.float64)
    is_imu = np.array([k not in opt_set for k in range(k_alloc)], dtype=np.bool_)
    has_acceleration = np.array([has_acc and (k not in opt_set) for k in range(k_alloc)], dtype=np.bool_)

    if has_acc:
        a_world = np.zeros((n, 27), dtype=np.float64)
        central_diff2_non_uniform(np.ascontiguousarray(p_imu_world.reshape(n, 27)), n, 27, t_arr, GAP_RESET_S, a_world)
        a_w3 = a_world.reshape(n, 9, 3)
        for k in range(9):
            if ((connected_mask & (1 << k)) == 0) or (not has_acceleration[k]):
                continue
            o24_bug = pol_map.get(k, O24_IDX_IDENTITY)
            if o24_bug != O24_IDX_IDENTITY:
                r_raw_k = quats_wxyz_to_mats(q_raw[:, k, :])
                a_raw[:, k, :] = _inject_o24_polarity_batch(r_raw_k, a_w3[:, k, :], o24_bug)
            else:
                a_raw[:, k, :] = a_w3[:, k, :]

    _apply_role_swaps_in_place(q_raw, a_raw, is_imu, has_acceleration, role_swaps)

    conn_ps = np.zeros((n, k_alloc), dtype=np.bool_)
    for k in range(min(9, k_alloc)):
        if (connected_mask & (1 << k)) != 0:
            conn_ps[:, k] = True
    c_mask = np.full(n, int(connected_mask), dtype=np.int32)

    r_sb_true = np.broadcast_to(np.eye(3, dtype=np.float64), (k_alloc, 3, 3)).copy()
    for k in range(9):
        r_sb_true[k] = quat_wxyz_to_mat3(rm_q[k]).T

    cap = Wave3CaptureData(
        n_frames=n,
        k_slots=k_alloc,
        t_sec=t_arr,
        t_abs_sec=t_arr.copy(),
        t_start_s=0.0,
        rc=np.zeros(n, dtype=np.int32),
        flags=np.zeros(n, dtype=np.uint32),
        hmd_pos=hmd_pos,
        hmd_rot_wxyz=normalize_quat_batch_wxyz(hmd_rot),
        conn_mask=c_mask,
        fresh_mask=c_mask.copy(),
        conn_per_slot=conn_ps,
        fresh_per_slot=conn_ps.copy(),
        q_raw_wxyz=q_raw,
        a_raw=a_raw,
        has_hand_l=has_l,
        hand_pos_l=plh,
        has_hand_rot_l=has_l & bool(hands_have_rot),
        hand_rot_l_wxyz=normalize_quat_batch_wxyz(qlh),
        hand_need_reset_l=np.ones(n, dtype=np.bool_),
        has_hand_r=has_r,
        hand_pos_r=prh,
        has_hand_rot_r=has_r & bool(hands_have_rot),
        hand_rot_r_wxyz=normalize_quat_batch_wxyz(qrh),
        hand_need_reset_r=np.ones(n, dtype=np.bool_),
        is_imu=is_imu,
        has_acceleration=has_acceleration,
        slot_mapping=np.arange(k_alloc, dtype=np.int32),
        initial_bones_m=RAW_DEFAULT_BONES_13.copy(),
        prior_status="RAW_DEFAULT",
        stand_window_s=(0.0, 2.5),
        source_label=f"synth_ppct_v2_eye{eye_m:.2f}_m{connected_mask:#x}",
    )
    return SyntheticCaptureBundle(
        capture=cap,
        true_bones_13=truth,
        true_y_floor_m=float(y_floor_shift_m),
        true_r_sensor_to_bone=r_sb_true,
        true_phi_world_rad=np.zeros(k_alloc, dtype=np.float64),
        true_end_drift_rad=np.zeros(k_alloc, dtype=np.float64),
        true_eye_m=eye_h,
    )


def generate_ppct_proportional_9t_capture(
    *,
    eye_m: float = 1.76,
    y_floor_m: float = 0.0,
    hz: float = 50.0,
    sh_width_override_m: float | None = None,
    sh_dist_override_m: float | None = None,
    ua_len_override_m: float | None = None,
    la_len_override_m: float | None = None,
    include_hands: bool = True,
    has_acc: bool = True,
    k_slots: int = MAX_BODY_SLOTS,
) -> SyntheticCaptureBundle:
    """Exact port of PPCT.buildProportional9TSeq (PPCT:581-837) with AnalyticalSmoothSpine deltas."""
    scale = float(eye_m) / DEFAULT_HEIGHT_M
    truth = scale_bones_13(RAW_DEFAULT_BONES_13, eye_m, scale_shoulders_width=True)
    truth[BONE_SHOULDERS_WIDTH] = float(0.35 * scale if sh_width_override_m is None else sh_width_override_m)
    truth[BONE_SHOULDERS_DISTANCE] = float(0.08 * scale if sh_dist_override_m is None else sh_dist_override_m)
    truth[BONE_HIPS_WIDTH] = float(0.26 * scale)
    if ua_len_override_m is not None:
        truth[BONE_UPPER_ARM] = float(ua_len_override_m)
    if la_len_override_m is not None:
        truth[BONE_LOWER_ARM] = float(la_len_override_m)

    l_head, l_neck = float(truth[BONE_HEAD]), float(truth[BONE_NECK])
    l_uch, l_ch = float(truth[BONE_UPPER_CHEST]), float(truth[BONE_CHEST])
    l_wa, l_hi = float(truth[BONE_WAIST]), float(truth[BONE_HIP])
    l_th, l_sn = float(truth[BONE_UPPER_LEG]), float(truth[BONE_LOWER_LEG])
    w_hip = float(truth[BONE_HIPS_WIDTH])
    sh_w, sh_d = float(truth[BONE_SHOULDERS_WIDTH]), float(truth[BONE_SHOULDERS_DISTANCE])
    l_ua, l_la = float(truth[BONE_UPPER_ARM]), float(truth[BONE_LOWER_ARM])

    stature_m = float(eye_m) / EYE_TO_FULL_RATIO
    h_ank = max(0.045, min(0.076, 0.0355 * stature_m + 0.0015))
    l_sh_rot = l_sn - h_ank
    yaws = (35.0, -120.0, 80.0, -55.0, 145.0, -100.0, 25.0, -85.0, 115.0)
    tilts = (5.0, -6.0, 7.0, -5.0, 6.0, -4.0, 5.0, -7.0, 6.0)
    rm_q = np.array([euler_yzx_deg_to_quat_wxyz(yaws[k], tilts[k], -0.4 * tilts[k]) for k in range(9)], dtype=np.float64)
    half_horiz = np.array(euler_yzx_deg_to_quat_wxyz(180.0, 0.0, 0.0), dtype=np.float64)

    dt = 1.0 / float(hz)
    n = int(38.0 / dt) + 1
    k_alloc = max(9, int(k_slots))
    t_arr = np.arange(n, dtype=np.float64) * dt
    two_pi = 2.0 * math.pi

    # Head waveforms
    m_head = (t_arr >= 2.5) & (t_arr <= 8.0)
    ph_h = (t_arr - 2.5) / 5.5
    h_yaw = np.where(m_head, 45.0 * np.sin(two_pi * ph_h), 0.0)
    h_pitch = np.where(m_head, 22.0 * np.sin(4.0 * math.pi * ph_h), 0.0)

    # Torso & leg waveforms
    m_p1 = (t_arr >= 8.0) & (t_arr <= 15.0)
    m_p2 = (t_arr > 15.0) & (t_arr <= 24.5)
    m_p3 = (t_arr > 24.5) & (t_arr <= 29.5)
    ph1 = 0.5 * (1.0 - np.cos(two_pi * (t_arr - 8.0) / 3.5))
    ph2 = 0.5 * (1.0 - np.cos(two_pi * (t_arr - 15.0) / 4.75))
    sway2 = np.sin(two_pi * (t_arr - 15.0) / 4.75)
    lr3 = np.sin(two_pi * (t_arr - 24.5) / 5.0)
    ph3 = 0.5 * (1.0 - np.cos(two_pi * (t_arr - 24.5) / 2.5))

    ch_p = np.where(m_p1, -62.0 * ph1, np.where(m_p2, -18.0 * ph2, np.where(m_p3, -12.0 * ph3, 0.0)))
    wa_p = np.where(m_p1, -46.0 * ph1, np.where(m_p2, -14.0 * ph2, 0.0))
    hi_p = np.where(m_p1, -32.0 * ph1, np.where(m_p2, -10.0 * ph2, 0.0))
    th_p = np.where(m_p1, 12.0 * ph1, np.where(m_p2, 78.0 * ph2, np.where(m_p3, 30.0 * ph3, 0.0)))
    sh_p = np.where(m_p2, -48.0 * ph2, np.where(m_p3, -18.0 * ph3, 0.0))
    ch_r = np.where(m_p2, 8.0 * sway2, np.where(m_p3, 24.0 * lr3, 0.0))
    wa_r = np.where(m_p2, 6.0 * sway2, np.where(m_p3, 18.0 * lr3, 0.0))
    hi_r = np.where(m_p3, 12.0 * lr3, 0.0)
    th_r = np.where(m_p3, 7.0 * lr3, 0.0)
    sh_r = np.where(m_p3, 12.0 * lr3, 0.0)

    q_hip = _euler_yzx_deg_to_quats_wxyz(0.0, hi_p, hi_r)
    q_waist = _euler_yzx_deg_to_quats_wxyz(0.0, wa_p, wa_r)
    q_chest = _euler_yzx_deg_to_quats_wxyz(0.0, ch_p, ch_r)
    q_thigh = _euler_yzx_deg_to_quats_wxyz(0.0, th_p, th_r)
    q_shin = _euler_yzx_deg_to_quats_wxyz(0.0, sh_p, sh_r)
    q_head = _euler_yzx_deg_to_quats_wxyz(h_yaw, ch_p * 0.4 + h_pitch, ch_r * 0.4)

    # AnalyticalSmoothSpine raw deltas via compiled scalar njit
    r_h_flat = np.ascontiguousarray(quats_wxyz_to_mats(q_head).reshape(n, 9), dtype=np.float64)
    q_sl7 = np.stack((q_hip, q_waist, q_chest, q_thigh, q_thigh, q_shin, q_shin), axis=1)
    r_sl_flat = np.ascontiguousarray(quats_wxyz_to_mats(q_sl7).reshape(n, 63), dtype=np.float64)
    out4 = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        compute_raw_deltas_rad_njit(r_h_flat[i], r_sl_flat[i], out4[i])

    q_nk_eff = _qmul_batch(q_head, _euler_yzx_deg_to_quats_wxyz(0.0, out4[:, 0] * RAD_TO_DEG, 0.0))
    q_ch_eff = _qmul_batch(q_chest, _euler_yzx_deg_to_quats_wxyz(0.0, out4[:, 2] * RAD_TO_DEG, 0.0))
    q_wa_eff = _qmul_batch(q_waist, _euler_yzx_deg_to_quats_wxyz(0.0, out4[:, 3] * RAD_TO_DEG, 0.0))

    s0 = _qrot_batch(q_shin, 0.0, l_sh_rot, 0.0)
    s1 = _qrot_batch(q_thigh, 0.0, l_th, 0.0)
    xh = _qrot_batch(q_hip, w_hip, 0.0, 0.0)
    s2 = _qrot_batch(q_hip, 0.0, l_hi, 0.0)
    s3 = _qrot_batch(q_wa_eff, 0.0, l_wa, 0.0)
    s4 = _qrot_batch(q_ch_eff, 0.0, l_uch + l_ch, 0.0)
    s5 = _qrot_batch(q_nk_eff, 0.0, l_neck, 0.0)
    s6 = _qrot_batch(q_head, 0.0, 0.0, -l_head)

    p_ank_l = np.column_stack((-0.5 * xh[:, 0], np.full(n, y_floor_m + h_ank), -0.5 * xh[:, 2]))
    p_kn_l = p_ank_l + s0
    p_hp_l = p_kn_l + s1
    p_hp_mid = p_hp_l + 0.5 * xh
    p_hp_r = p_hp_mid + 0.5 * xh
    p_kn_r = p_hp_r - s1
    p_wa_bot = p_hp_mid + s2
    p_ch_bot = p_wa_bot + s3
    p_neck = p_ch_bot + s4
    hmd_pos = np.ascontiguousarray(p_neck + s5 + s6, dtype=np.float64)
    hmd_rot = q_head

    # Arm waveforms
    m_a1 = (t_arr >= 15.0) & (t_arr <= 24.5)
    m_a2 = (~m_a1) & (t_arr >= 29.5) & (t_arr <= 33.5)
    m_a3 = (~m_a1) & (~m_a2) & (t_arr > 33.5) & (t_arr <= 38.0)
    u2 = (t_arr - 29.5) / 4.0
    sin_pi_u2 = np.sin(math.pi * u2)
    sin_2pi_u2 = np.sin(two_pi * u2)
    u3 = (t_arr - 33.5) / 4.5
    s_env3 = np.sin(math.pi * u3)
    sin_2pi_u3 = np.sin(two_pi * u3)
    cos_2pi_u3 = np.cos(two_pi * u3)
    curl3 = 0.5 - 0.5 * np.cos(4.0 * math.pi * u3)

    lp = np.where(
        m_a1,
        -22.0 * ph2,
        np.where(m_a2, 55.0 * sin_pi_u2 + 20.0 * sin_2pi_u2, np.where(m_a3, 40.0 * s_env3 + 35.0 * sin_2pi_u3, 0.0)),
    )
    rp = np.where(
        m_a1,
        -22.0 * ph2,
        np.where(
            m_a2,
            55.0 * sin_pi_u2 - 20.0 * sin_2pi_u2,
            np.where(m_a3, 40.0 * s_env3 + 35.0 * cos_2pi_u3 * s_env3, 0.0),
        ),
    )
    lr_a = np.where(m_a2, -75.0 * sin_pi_u2, np.where(m_a3, -45.0 * s_env3, 0.0))
    rr_a = np.where(m_a2, 75.0 * sin_pi_u2, np.where(m_a3, 45.0 * s_env3, 0.0))
    ly = np.where(m_a2, 35.0 * sin_2pi_u2, np.where(m_a3, 25.0 * sin_2pi_u3, 0.0))
    ry = -ly
    el_l = np.where(m_a2, 25.0 * sin_pi_u2, np.where(m_a3, 115.0 * curl3, 0.0))
    el_r = np.where(m_a2, 25.0 * sin_pi_u2, np.where(m_a3, 115.0 * s_env3 * curl3, 0.0))

    q_ua_l = _euler_yzx_deg_to_quats_wxyz(ly, lp, lr_a)
    q_ua_r = _euler_yzx_deg_to_quats_wxyz(ry, rp, rr_a)
    q_la_l = _euler_yzx_deg_to_quats_wxyz(ly, lp + el_l, lr_a)
    q_la_r = _euler_yzx_deg_to_quats_wxyz(ry, rp + el_r, rr_a)

    q_raw = np.zeros((n, k_alloc, 4), dtype=np.float64)
    q_raw[..., 0] = 1.0
    bone_q = (q_hip, q_waist, q_chest, q_thigh, q_thigh, q_shin, q_shin, q_ua_l, q_ua_r)
    for k in range(9):
        q_raw[:, k] = _qmul_batch(bone_q[k], rm_q[k])

    sh_o_l = _qrot_batch(q_ch_eff, -0.5 * sh_w, -sh_d, 0.0)
    sh_o_r = _qrot_batch(q_ch_eff, +0.5 * sh_w, -sh_d, 0.0)
    p_sh_l = p_neck + sh_o_l
    p_sh_r = p_neck + sh_o_r

    has_l = np.full(n, include_hands, dtype=np.bool_)
    has_r = np.full(n, include_hands, dtype=np.bool_)
    plh = np.zeros((n, 3), dtype=np.float64)
    prh = np.zeros((n, 3), dtype=np.float64)
    qlh = np.zeros((n, 4), dtype=np.float64)
    qrh = np.zeros((n, 4), dtype=np.float64)
    qlh[:, 0] = 1.0
    qrh[:, 0] = 1.0
    if include_hands:
        for sh_o, qu, ql, p_dst, q_dst in (
            (sh_o_l, q_ua_l, q_la_l, plh, qlh),
            (sh_o_r, q_ua_r, q_la_r, prh, qrh),
        ):
            ua_v = _qrot_batch(qu, 0.0, -l_ua, 0.0)
            la_v = _qrot_batch(ql, 0.0, -l_la, 0.0)
            qc = _qmul_batch(ql, half_horiz)
            ow = _qrot_batch(qc, 0.0, R_RAD_CTRL, -R_AX_CTRL)
            p_dst[:] = p_neck + sh_o + ua_v + la_v - ow
            q_dst[:] = qc

    p_imu_world = np.empty((n, 9, 3), dtype=np.float64)
    for s_idx, base, qs, ux, uy, uz in (
        (0, p_hp_mid, q_hip, 0.0, 0.0, 0.06),
        (1, p_wa_bot, q_wa_eff, 0.0, 0.5 * l_wa, 0.06),
        (2, p_ch_bot, q_ch_eff, 0.0, 0.5 * (l_uch + l_ch), 0.06),
        (3, p_hp_l, q_thigh, -0.02, -0.21 * scale, 0.0),
        (4, p_hp_r, q_thigh, +0.02, -0.21 * scale, 0.0),
        (5, p_kn_l, q_shin, 0.0, -0.25 * scale, 0.0),
        (6, p_kn_r, q_shin, 0.0, -0.25 * scale, 0.0),
        (7, p_sh_l, q_ua_l, 0.0, -0.15 * scale, 0.0),
        (8, p_sh_r, q_ua_r, 0.0, -0.15 * scale, 0.0),
    ):
        p_imu_world[:, s_idx] = base + _qrot_batch(qs, ux, uy, uz)

    a_raw = np.zeros((n, k_alloc, 3), dtype=np.float64)
    if has_acc:
        a_world = np.zeros((n, 27), dtype=np.float64)
        central_diff2_non_uniform(np.ascontiguousarray(p_imu_world.reshape(n, 27)), n, 27, t_arr, GAP_RESET_S, a_world)
        a_raw[:, :9, :] = a_world.reshape(n, 9, 3)

    conn_ps = np.zeros((n, k_alloc), dtype=np.bool_)
    conn_ps[:, :9] = True
    c_mask = np.full(n, MASK_9T, dtype=np.int32)
    r_sb_true = np.broadcast_to(np.eye(3, dtype=np.float64), (k_alloc, 3, 3)).copy()
    for k in range(9):
        r_sb_true[k] = quat_wxyz_to_mat3(rm_q[k]).T

    cap = Wave3CaptureData(
        n_frames=n,
        k_slots=k_alloc,
        t_sec=t_arr,
        t_abs_sec=t_arr.copy(),
        t_start_s=0.0,
        rc=np.zeros(n, dtype=np.int32),
        flags=np.zeros(n, dtype=np.uint32),
        hmd_pos=hmd_pos,
        hmd_rot_wxyz=normalize_quat_batch_wxyz(hmd_rot),
        conn_mask=c_mask,
        fresh_mask=c_mask.copy(),
        conn_per_slot=conn_ps,
        fresh_per_slot=conn_ps.copy(),
        q_raw_wxyz=normalize_quat_batch_wxyz(q_raw),
        a_raw=a_raw,
        has_hand_l=has_l,
        hand_pos_l=plh,
        has_hand_rot_l=has_l.copy(),
        hand_rot_l_wxyz=normalize_quat_batch_wxyz(qlh),
        hand_need_reset_l=np.ones(n, dtype=np.bool_),
        has_hand_r=has_r,
        hand_pos_r=prh,
        has_hand_rot_r=has_r.copy(),
        hand_rot_r_wxyz=normalize_quat_batch_wxyz(qrh),
        hand_need_reset_r=np.ones(n, dtype=np.bool_),
        is_imu=np.ones(k_alloc, dtype=np.bool_),
        has_acceleration=np.full(k_alloc, bool(has_acc), dtype=np.bool_),
        slot_mapping=np.arange(k_alloc, dtype=np.int32),
        initial_bones_m=RAW_DEFAULT_BONES_13.copy(),
        prior_status="RAW_DEFAULT",
        stand_window_s=(0.0, 2.5),
        source_label=f"synth_ppct_prop9t_eye{eye_m:.2f}",
    )
    return SyntheticCaptureBundle(
        capture=cap,
        true_bones_13=truth,
        true_y_floor_m=float(y_floor_m),
        true_r_sensor_to_bone=r_sb_true,
        true_phi_world_rad=np.zeros(k_alloc, dtype=np.float64),
        true_end_drift_rad=np.zeros(k_alloc, dtype=np.float64),
        true_eye_m=eye_height_from_bones_13(truth),
    )


def generate_static_stand_only_capture(
    *,
    dur_sec: float = 15.0,
    fs_hz: float = 25.0,
    eye_m: float = 1.72,
    y_floor_m: float = 0.0,
    connected_mask: int = MASK_7T,
    mount_mode: str = "identity",
    seed: int = 501,
    has_acc: bool = True,
    k_slots: int = MAX_BODY_SLOTS,
) -> SyntheticCaptureBundle:
    """15 s (configurable) static upright standing unobservable capture (UCST:962, PPCT:3800)."""
    n = max(25, int(round(dur_sec * fs_hz)))
    t_arr = np.arange(n, dtype=np.float64) / float(fs_hz)
    truth = scale_bones_13(RAW_DEFAULT_BONES_13, eye_m, scale_shoulders_width=True)
    k_alloc = max(9, int(k_slots))
    rng = JavaRandom(seed)
    r_sb_true = np.broadcast_to(np.eye(3, dtype=np.float64), (k_alloc, 3, 3)).copy()
    q_raw = np.zeros((n, k_alloc, 4), dtype=np.float64)
    q_raw[..., 0] = 1.0
    conn_ps = np.zeros((n, k_alloc), dtype=np.bool_)
    for k in range(k_alloc):
        if (connected_mask & (1 << k)) != 0:
            conn_ps[:, k] = True
            if mount_mode == "haar":
                r_sb_true[k] = random_haar_mat3(rng)
                q_k = mat3_to_quat_wxyz(r_sb_true[k].T)
                q_raw[:, k, :] = q_k[None, :]
    hmd_pos = np.zeros((n, 3), dtype=np.float64)
    hmd_pos[:, 1] = float(eye_m) + float(y_floor_m)
    hmd_rot = np.zeros((n, 4), dtype=np.float64)
    hmd_rot[:, 0] = 1.0
    c_mask = np.full(n, int(connected_mask), dtype=np.int32)
    cap = Wave3CaptureData(
        n_frames=n,
        k_slots=k_alloc,
        t_sec=t_arr,
        t_abs_sec=t_arr.copy(),
        t_start_s=0.0,
        rc=np.zeros(n, dtype=np.int32),
        flags=np.zeros(n, dtype=np.uint32),
        hmd_pos=hmd_pos,
        hmd_rot_wxyz=hmd_rot,
        conn_mask=c_mask,
        fresh_mask=c_mask.copy(),
        conn_per_slot=conn_ps,
        fresh_per_slot=conn_ps.copy(),
        q_raw_wxyz=q_raw,
        a_raw=np.zeros((n, k_alloc, 3), dtype=np.float64),
        has_hand_l=np.zeros(n, dtype=np.bool_),
        hand_pos_l=np.zeros((n, 3), dtype=np.float64),
        has_hand_rot_l=np.zeros(n, dtype=np.bool_),
        hand_rot_l_wxyz=hmd_rot.copy(),
        hand_need_reset_l=np.ones(n, dtype=np.bool_),
        has_hand_r=np.zeros(n, dtype=np.bool_),
        hand_pos_r=np.zeros((n, 3), dtype=np.float64),
        has_hand_rot_r=np.zeros(n, dtype=np.bool_),
        hand_rot_r_wxyz=hmd_rot.copy(),
        hand_need_reset_r=np.ones(n, dtype=np.bool_),
        is_imu=np.ones(k_alloc, dtype=np.bool_),
        has_acceleration=np.full(k_alloc, bool(has_acc), dtype=np.bool_),
        slot_mapping=np.arange(k_alloc, dtype=np.int32),
        initial_bones_m=RAW_DEFAULT_BONES_13.copy(),
        prior_status="RAW_DEFAULT",
        stand_window_s=(0.0, dur_sec),
        source_label=f"synth_static_{dur_sec:.0f}s",
    )
    return SyntheticCaptureBundle(
        capture=cap,
        true_bones_13=truth,
        true_y_floor_m=float(y_floor_m),
        true_r_sensor_to_bone=r_sb_true,
        true_phi_world_rad=np.zeros(k_alloc, dtype=np.float64),
        true_end_drift_rad=np.zeros(k_alloc, dtype=np.float64),
        true_eye_m=float(eye_m),
    )


def generate_side_glances_capture(
    *,
    case: str = "cold",
    fs_hz: float = 162.0,
    has_acc: bool = False,
    k_slots: int = MAX_BODY_SLOTS,
) -> SyntheticCaptureBundle:
    """Exact port of CMCT:1249 SideGlances head-turn & whole-body turn generator.

    case: "cold" (settling +45 deg glance, stand 0 deg, squat -35 deg glance, stop -42 deg),
          "warm" (stand 0 deg, squat +35 deg glance, stop -42 deg),
          "body_turn" (+-30 deg whole-body turns with +-40 deg independent neck turns).
    """
    true_phi_deg = np.array([35.0, -70.0, 125.0, -45.0, 95.0, -140.0, 55.0, 110.0, -115.0], dtype=np.float64)
    drift_deg = np.array([-25.0, 60.0, -110.0, 40.0, -85.0, 130.0, -45.0, 75.0, -30.0], dtype=np.float64)
    rm_true = np.stack([rot_y_mat3(-d * DEG_TO_RAD) for d in true_phi_deg], axis=0)
    rm_true_t = np.transpose(rm_true, (0, 2, 1))
    drift_mat = np.stack([rot_y_mat3(d * DEG_TO_RAD) for d in drift_deg], axis=0)
    dt = 1.0 / float(fs_hz)

    seg_t: list[np.ndarray] = []
    seg_by: list[np.ndarray] = []
    seg_hy: list[np.ndarray] = []
    seg_tp: list[np.ndarray] = []
    seg_th: list[np.ndarray] = []

    def append_phase(dur: float, fn: Any) -> None:
        t_base = float(seg_t[-1][-1]) + dt if seg_t else 0.0
        n_steps = int(dur / dt)
        tl = np.arange(n_steps, dtype=np.float64) * dt
        by_v, hy_v, tp_v, th_v = fn(tl)
        seg_t.append(t_base + tl)
        seg_by.append(np.broadcast_to(np.asarray(by_v, dtype=np.float64), (n_steps,)))
        seg_hy.append(np.broadcast_to(np.asarray(hy_v, dtype=np.float64), (n_steps,)))
        seg_tp.append(np.broadcast_to(np.asarray(tp_v, dtype=np.float64), (n_steps,)))
        seg_th.append(np.broadcast_to(np.asarray(th_v, dtype=np.float64), (n_steps,)))

    if case == "cold":
        append_phase(1.0, lambda _tl: (0.0, +45.0, 0.0, 0.0))
        append_phase(2.5, lambda _tl: (0.0, 0.0, 0.0, 0.0))
        append_phase(
            4.0,
            lambda tl: (
                0.0,
                -35.0 + 15.0 * np.sin(2.0 * math.pi * tl / 4.0),
                45.0 * np.sin(math.pi * tl / 4.0),
                60.0 * np.sin(math.pi * tl / 4.0),
            ),
        )
        append_phase(1.0, lambda _tl: (0.0, -42.0, 0.0, 0.0))
        stand_win = (1.0, 3.5)
    elif case == "warm":
        append_phase(2.5, lambda _tl: (0.0, 0.0, 0.0, 0.0))
        append_phase(
            4.0,
            lambda tl: (
                0.0,
                +35.0,
                45.0 * np.sin(math.pi * tl / 4.0),
                60.0 * np.sin(math.pi * tl / 4.0),
            ),
        )
        append_phase(1.0, lambda _tl: (0.0, -42.0, 0.0, 0.0))
        stand_win = (0.0, 2.5)
    elif case == "body_turn":
        append_phase(2.5, lambda _tl: (0.0, +35.0, 0.0, 0.0))
        append_phase(
            3.0,
            lambda tl: (0.0, -40.0, 45.0 * np.sin(math.pi * tl / 3.0), 60.0 * np.sin(math.pi * tl / 3.0)),
        )
        append_phase(
            2.0,
            lambda tl: (30.0 * np.minimum(1.0, tl / 2.0), 30.0 * np.minimum(1.0, tl / 2.0) + 25.0, 0.0, 0.0),
        )
        append_phase(
            3.0,
            lambda tl: (30.0, 30.0 - 35.0, 45.0 * np.sin(math.pi * tl / 3.0), 60.0 * np.sin(math.pi * tl / 3.0)),
        )
        append_phase(
            2.5,
            lambda tl: (30.0 - 60.0 * np.minimum(1.0, tl / 2.5), 30.0 - 60.0 * np.minimum(1.0, tl / 2.5), 0.0, 0.0),
        )
        append_phase(
            3.0,
            lambda tl: (-30.0, -30.0 + 40.0, 45.0 * np.sin(math.pi * tl / 3.0), 60.0 * np.sin(math.pi * tl / 3.0)),
        )
        append_phase(1.0, lambda _tl: (-30.0, -30.0 - 45.0, 0.0, 0.0))
        stand_win = (0.0, 2.5)
    else:
        raise ValueError(f"Unknown side_glances case={case!r}")

    t_arr = np.concatenate(seg_t)
    by_deg = np.concatenate(seg_by)
    hy_deg = np.concatenate(seg_hy)
    tp_deg = np.concatenate(seg_tp)
    th_deg = np.concatenate(seg_th)
    n = int(t_arr.shape[0])
    k_alloc = max(9, int(k_slots))

    q_h = _euler_yzx_deg_to_quats_wxyz(hy_deg, 0.0, 0.0)
    r_h = quats_wxyz_to_mats(q_h)
    body_r = rot_y_mats(by_deg * DEG_TO_RAD)
    r_tor = body_r @ rot_x_mats(-tp_deg * DEG_TO_RAD)
    r_th = body_r @ rot_x_mats(th_deg * DEG_TO_RAD)
    r_sh = body_r @ rot_x_mats(-0.5 * th_deg * DEG_TO_RAD)
    r_arm = body_r @ rot_x_mats(-0.7 * tp_deg * DEG_TO_RAD)
    hmd_pos = _rigid_body_fk_hmd_pos_batch(r_tor, r_th, r_sh, r_h, NIKKI_MRFT_BONES_13, 0.0)

    q_raw = np.zeros((n, k_alloc, 4), dtype=np.float64)
    q_raw[..., 0] = 1.0
    segs = (r_tor, r_tor, r_tor, r_th, r_th, r_sh, r_sh, r_arm, r_arm)
    for k in range(9):
        q_raw[:, k] = mats_to_quats_wxyz(drift_mat[k] @ (segs[k] @ rm_true_t[k]))

    conn_ps = np.zeros((n, k_alloc), dtype=np.bool_)
    conn_ps[:, :9] = True
    c_mask = np.full(n, MASK_9T, dtype=np.int32)
    r_sb_true = np.broadcast_to(np.eye(3, dtype=np.float64), (k_alloc, 3, 3)).copy()
    r_sb_true[:9] = rm_true
    phi_w = np.zeros(k_alloc, dtype=np.float64)
    phi_w[:9] = -drift_deg * DEG_TO_RAD

    cap = Wave3CaptureData(
        n_frames=n,
        k_slots=k_alloc,
        t_sec=t_arr,
        t_abs_sec=t_arr.copy(),
        t_start_s=0.0,
        rc=np.zeros(n, dtype=np.int32),
        flags=np.zeros(n, dtype=np.uint32),
        hmd_pos=hmd_pos,
        hmd_rot_wxyz=normalize_quat_batch_wxyz(q_h),
        conn_mask=c_mask,
        fresh_mask=c_mask.copy(),
        conn_per_slot=conn_ps,
        fresh_per_slot=conn_ps.copy(),
        q_raw_wxyz=normalize_quat_batch_wxyz(q_raw),
        a_raw=np.zeros((n, k_alloc, 3), dtype=np.float64),
        has_hand_l=np.zeros(n, dtype=np.bool_),
        hand_pos_l=np.zeros((n, 3), dtype=np.float64),
        has_hand_rot_l=np.zeros(n, dtype=np.bool_),
        hand_rot_l_wxyz=np.tile(np.array((1.0, 0.0, 0.0, 0.0)), (n, 1)),
        hand_need_reset_l=np.ones(n, dtype=np.bool_),
        has_hand_r=np.zeros(n, dtype=np.bool_),
        hand_pos_r=np.zeros((n, 3), dtype=np.float64),
        has_hand_rot_r=np.zeros(n, dtype=np.bool_),
        hand_rot_r_wxyz=np.tile(np.array((1.0, 0.0, 0.0, 0.0)), (n, 1)),
        hand_need_reset_r=np.ones(n, dtype=np.bool_),
        is_imu=np.ones(k_alloc, dtype=np.bool_),
        has_acceleration=np.full(k_alloc, bool(has_acc), dtype=np.bool_),
        slot_mapping=np.arange(k_alloc, dtype=np.int32),
        initial_bones_m=NIKKI_MRFT_BONES_13.copy(),
        prior_status="CALIBRATED",
        stand_window_s=stand_win,
        source_label=f"synth_side_glances_{case}",
    )
    return SyntheticCaptureBundle(
        capture=cap,
        true_bones_13=NIKKI_MRFT_BONES_13.copy(),
        true_y_floor_m=0.0,
        true_r_sensor_to_bone=r_sb_true,
        true_phi_world_rad=phi_w,
        true_end_drift_rad=np.zeros(k_alloc, dtype=np.float64),
        true_eye_m=eye_height_from_bones_13(NIKKI_MRFT_BONES_13),
        meta_truth={"rm_true_9": rm_true, "drift_mat_9": drift_mat, "true_phi_deg_9": true_phi_deg},
    )


def generate_biased_hand_ski_capture(
    *,
    with_hands: bool = True,
    k_slots: int = MAX_BODY_SLOTS,
) -> SyntheticCaptureBundle:
    """Exact port of CMCT:1927-1980 biased-hand TiltSVD ski sweep (CMCT:1944)."""
    true_phi_deg = np.array([25.0, -40.0, 65.0, -35.0, 50.0, -70.0, 35.0, 40.0, -45.0], dtype=np.float64)
    drift_deg = -true_phi_deg
    rm_true = np.stack([rot_y_mat3(-d * DEG_TO_RAD) for d in true_phi_deg], axis=0)
    rm_true_t = np.transpose(rm_true, (0, 2, 1))
    drift_mat = np.stack([rot_y_mat3(d * DEG_TO_RAD) for d in drift_deg], axis=0)

    n = 275
    dt = 0.02
    k_alloc = max(9, int(k_slots))
    t_arr = np.arange(n, dtype=np.float64) * dt
    idx = np.arange(n, dtype=np.float64)
    s = np.where(idx < 125.0, 0.0, np.sin(math.pi * (idx - 125.0) / 150.0))

    r_tor = rot_x_mats(-38.0 * s * DEG_TO_RAD)
    r_th = rot_x_mats(55.0 * s * DEG_TO_RAD)
    r_sh = rot_x_mats(-0.5 * 55.0 * s * DEG_TO_RAD)
    r_arm = rot_x_mats(48.0 * s * DEG_TO_RAD)
    r_eye = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3))
    hmd_pos = _rigid_body_fk_hmd_pos_batch(r_tor, r_th, r_sh, r_eye, NIKKI_MRFT_BONES_13, 0.0)
    hmd_rot = np.zeros((n, 4), dtype=np.float64)
    hmd_rot[:, 0] = 1.0

    plh = np.zeros((n, 3), dtype=np.float64)
    prh = np.zeros((n, 3), dtype=np.float64)
    if with_hands:
        plh[:, 0] = -0.35
        plh[:, 1] = 1.20 - 0.15 * s
        plh[:, 2] = -0.45 * s
        prh[:, 0] = +0.35
        prh[:, 1] = 1.20 - 0.15 * s
        prh[:, 2] = -0.45 * s

    q_raw = np.zeros((n, k_alloc, 4), dtype=np.float64)
    q_raw[..., 0] = 1.0
    segs = (r_tor, r_tor, r_tor, r_th, r_th, r_sh, r_sh, r_arm, r_arm)
    for k in range(9):
        q_raw[:, k] = mats_to_quats_wxyz(drift_mat[k] @ (segs[k] @ rm_true_t[k]))

    conn_ps = np.zeros((n, k_alloc), dtype=np.bool_)
    conn_ps[:, :9] = True
    c_mask = np.full(n, MASK_9T, dtype=np.int32)
    r_sb_true = np.broadcast_to(np.eye(3, dtype=np.float64), (k_alloc, 3, 3)).copy()
    r_sb_true[:9] = rm_true
    phi_w = np.zeros(k_alloc, dtype=np.float64)
    phi_w[:9] = -drift_deg * DEG_TO_RAD

    cap = Wave3CaptureData(
        n_frames=n,
        k_slots=k_alloc,
        t_sec=t_arr,
        t_abs_sec=t_arr.copy(),
        t_start_s=0.0,
        rc=np.zeros(n, dtype=np.int32),
        flags=np.zeros(n, dtype=np.uint32),
        hmd_pos=hmd_pos,
        hmd_rot_wxyz=hmd_rot,
        conn_mask=c_mask,
        fresh_mask=c_mask.copy(),
        conn_per_slot=conn_ps,
        fresh_per_slot=conn_ps.copy(),
        q_raw_wxyz=normalize_quat_batch_wxyz(q_raw),
        a_raw=np.zeros((n, k_alloc, 3), dtype=np.float64),
        has_hand_l=np.full(n, with_hands, dtype=np.bool_),
        hand_pos_l=plh,
        has_hand_rot_l=np.zeros(n, dtype=np.bool_),
        hand_rot_l_wxyz=hmd_rot.copy(),
        hand_need_reset_l=np.ones(n, dtype=np.bool_),
        has_hand_r=np.full(n, with_hands, dtype=np.bool_),
        hand_pos_r=prh,
        has_hand_rot_r=np.zeros(n, dtype=np.bool_),
        hand_rot_r_wxyz=hmd_rot.copy(),
        hand_need_reset_r=np.ones(n, dtype=np.bool_),
        is_imu=np.ones(k_alloc, dtype=np.bool_),
        has_acceleration=np.zeros(k_alloc, dtype=np.bool_),
        slot_mapping=np.arange(k_alloc, dtype=np.int32),
        initial_bones_m=NIKKI_MRFT_BONES_13.copy(),
        prior_status="CALIBRATED",
        stand_window_s=(0.0, 2.5),
        source_label=f"synth_biased_hand_ski_h{int(with_hands)}",
    )
    return SyntheticCaptureBundle(
        capture=cap,
        true_bones_13=NIKKI_MRFT_BONES_13.copy(),
        true_y_floor_m=0.0,
        true_r_sensor_to_bone=r_sb_true,
        true_phi_world_rad=phi_w,
        true_end_drift_rad=np.zeros(k_alloc, dtype=np.float64),
        true_eye_m=eye_height_from_bones_13(NIKKI_MRFT_BONES_13),
        meta_truth={"rm_true_9": rm_true, "drift_mat_9": drift_mat, "true_phi_deg_9": true_phi_deg},
    )


def generate_mrft_standlock_bipedal_capture(
    *,
    part: str = "C",
    fs_hz: float = 162.0,
    k_slots: int = MAX_BODY_SLOTS,
) -> SyntheticCaptureBundle:
    """Exact port of MRFT:465-730 (Parts A, B, and Part C exact two-step bipedal +30 deg turn).

    Kinematic-only IMUs (has_acceleration=False), exact NIKKI_MRFT_BONES_13 with w_hip=0.26 m.
    """
    true_phi_deg = np.array([35.0, -70.0, 125.0, -45.0, 95.0, -140.0, 55.0, 110.0, -115.0], dtype=np.float64)
    drift_deg = np.array([-25.0, 60.0, -110.0, 40.0, -85.0, 130.0, -45.0, 75.0, -30.0], dtype=np.float64)
    rm_true = np.stack([rot_y_mat3(-d * DEG_TO_RAD) for d in true_phi_deg], axis=0)
    rm_true_t = np.transpose(rm_true, (0, 2, 1))
    drift_mat = np.stack([rot_y_mat3(d * DEG_TO_RAD) for d in drift_deg], axis=0)

    dt = 1.0 / float(fs_hz)
    stand_y_m = 1.65
    l_neck = float(NIKKI_MRFT_BONES_13[BONE_NECK])
    l_spine = float(
        NIKKI_MRFT_BONES_13[BONE_HIP]
        + NIKKI_MRFT_BONES_13[BONE_WAIST]
        + NIKKI_MRFT_BONES_13[BONE_CHEST]
        + NIKKI_MRFT_BONES_13[BONE_UPPER_CHEST]
    )
    l_th = float(NIKKI_MRFT_BONES_13[BONE_UPPER_LEG])
    l_lleg = float(NIKKI_MRFT_BONES_13[BONE_LOWER_LEG])
    half_w = 0.5 * float(NIKKI_MRFT_BONES_13[BONE_HIPS_WIDTH])
    h_ank = 0.125 * l_lleg
    l_ti = max(0.20, l_lleg - h_ank)
    y_floor = stand_y_m - (h_ank + l_ti + l_th + l_spine + l_neck)

    cols: dict[str, list[np.ndarray]] = {
        k: [] for k in ("t", "by", "hy", "tp", "th_l", "sh_l", "th_r", "sh_r", "hbx", "hbz", "stance")
    }

    def append_bipedal(dur: float, fn: Any) -> None:
        t_base = float(cols["t"][-1][-1]) + dt if cols["t"] else 0.0
        n_steps = int(dur / dt)
        tl = np.arange(n_steps, dtype=np.float64) * dt
        vals = fn(tl)
        cols["t"].append(t_base + tl)
        keys = ("by", "hy", "tp", "th_l", "sh_l", "th_r", "sh_r", "hbx", "hbz", "stance")
        for key, v in zip(keys, vals):
            dt_v = np.int32 if key == "stance" else np.float64
            cols[key].append(np.broadcast_to(np.asarray(v, dtype=dt_v), (n_steps,)))

    def append_sym(dur: float, hip_bx: float, hip_bz: float, fn: Any) -> None:
        def _wrap(tl: np.ndarray) -> tuple[Any, ...]:
            by_v, hy_v, tp_v, th_v = fn(tl)
            sh_v = -0.5 * np.asarray(th_v, dtype=np.float64)
            return (by_v, hy_v, tp_v, th_v, sh_v, th_v, sh_v, hip_bx, hip_bz, 0)

        append_bipedal(dur, _wrap)

    part_u = part.upper()
    if part_u == "A":
        append_sym(2.5, 0.0, 0.0, lambda _tl: (0.0, 0.0, 0.0, 0.0))
        append_sym(2.0, 0.0, 0.0, lambda _tl: (0.0, 0.0, 0.0, 0.0))
        append_sym(
            4.0,
            0.0,
            0.0,
            lambda tl: (
                0.0,
                -4.0 * np.sin(math.pi * tl / 4.0),
                45.0 * np.sin(math.pi * tl / 4.0),
                60.0 * np.sin(math.pi * tl / 4.0),
            ),
        )
        append_sym(4.0, 0.0, 0.0, lambda _tl: (0.0, -5.3, 0.0, 0.0))
        append_sym(3.0, 0.0, 0.0, lambda _tl: (0.0, -12.0, 0.0, 0.0))
        final_body_yaw_deg = 0.0
    elif part_u == "B":
        append_sym(2.2, 0.0, 0.0, lambda _tl: (0.0, 0.0, 0.0, 0.0))
        append_sym(
            4.0,
            0.0,
            0.0,
            lambda tl: (0.0, 0.0, 45.0 * np.sin(math.pi * tl / 4.0), 60.0 * np.sin(math.pi * tl / 4.0)),
        )
        append_sym(5.0, 0.0, 0.0, lambda _tl: (0.0, -18.0, 0.0, 0.0))
        append_sym(1.5, 0.0, 0.0, lambda _tl: (0.0, -25.0, 0.0, 0.0))
        final_body_yaw_deg = 0.0
    elif part_u == "C":
        append_sym(2.5, 0.0, 0.0, lambda _tl: (0.0, 0.0, 0.0, 0.0))

        def _step1(tl: np.ndarray) -> tuple[Any, ...]:
            u = tl / 0.75
            by = 15.0 * u
            by_r = by * DEG_TO_RAD
            lift = np.sin(math.pi * u)
            hx = half_w - half_w * np.cos(by_r)
            hz = half_w * np.sin(by_r)
            return (by, by, 0.0, 55.0 * lift, -55.0 * lift, 0.0, 0.0, hx, hz, 1)

        append_bipedal(0.75, _step1)
        by15 = 15.0 * DEG_TO_RAD
        p_ank_l1_x = (half_w - half_w * math.cos(by15)) - half_w * math.cos(by15)
        p_ank_l1_z = (half_w * math.sin(by15)) + half_w * math.sin(by15)

        def _step2(tl: np.ndarray) -> tuple[Any, ...]:
            u = tl / 0.75
            by = 15.0 + 15.0 * u
            by_r = by * DEG_TO_RAD
            lift = np.sin(math.pi * u)
            hx = p_ank_l1_x + half_w * np.cos(by_r)
            hz = p_ank_l1_z - half_w * np.sin(by_r)
            return (by, by, 0.0, 0.0, 0.0, 55.0 * lift, -55.0 * lift, hx, hz, 0)

        append_bipedal(0.75, _step2)
        by30 = 30.0 * DEG_TO_RAD
        hip30_x = p_ank_l1_x + half_w * math.cos(by30)
        hip30_z = p_ank_l1_z - half_w * math.sin(by30)
        append_sym(1.0, hip30_x, hip30_z, lambda _tl: (30.0, 30.0, 0.0, 0.0))
        append_sym(
            4.0,
            hip30_x,
            hip30_z,
            lambda tl: (30.0, 30.0, 45.0 * np.sin(math.pi * tl / 4.0), 60.0 * np.sin(math.pi * tl / 4.0)),
        )
        append_sym(4.5, hip30_x, hip30_z, lambda _tl: (30.0, 15.0, 0.0, 0.0))
        append_sym(1.5, hip30_x, hip30_z, lambda _tl: (30.0, 5.0, 0.0, 0.0))
        final_body_yaw_deg = 30.0
    else:
        raise ValueError(f"Unknown MRFT StandLock part={part!r} (expected 'A', 'B', or 'C')")

    t_arr = np.concatenate(cols["t"])
    by_deg = np.concatenate(cols["by"])
    hy_deg = np.concatenate(cols["hy"])
    tp_deg = np.concatenate(cols["tp"])
    th_l_deg = np.concatenate(cols["th_l"])
    sh_l_deg = np.concatenate(cols["sh_l"])
    th_r_deg = np.concatenate(cols["th_r"])
    sh_r_deg = np.concatenate(cols["sh_r"])
    hip_bx = np.concatenate(cols["hbx"])
    hip_bz = np.concatenate(cols["hbz"])
    stance = np.concatenate(cols["stance"])

    n = int(t_arr.shape[0])
    k_alloc = max(9, int(k_slots))
    q_h = _euler_yzx_deg_to_quats_wxyz(hy_deg, 0.0, 0.0)
    r_h = quats_wxyz_to_mats(q_h)
    body_r = rot_y_mats(by_deg * DEG_TO_RAD)
    r_tor = body_r @ rot_x_mats(-tp_deg * DEG_TO_RAD)
    r_th_l = body_r @ rot_x_mats(th_l_deg * DEG_TO_RAD)
    r_sh_l = body_r @ rot_x_mats(sh_l_deg * DEG_TO_RAD)
    r_th_r = body_r @ rot_x_mats(th_r_deg * DEG_TO_RAD)
    r_sh_r = body_r @ rot_x_mats(sh_r_deg * DEG_TO_RAD)
    r_arm = body_r @ rot_x_mats(-0.7 * tp_deg * DEG_TO_RAD)

    st_r = (stance == 1)[:, None, None]
    r_th_st = np.where(st_r, r_th_r, r_th_l)
    r_sh_st = np.where(st_r, r_sh_r, r_sh_l)
    hmd_pos = _rigid_body_fk_hmd_pos_batch(r_tor, r_th_st, r_sh_st, r_h, NIKKI_MRFT_BONES_13, y_floor, hip_bx, hip_bz)

    q_raw = np.zeros((n, k_alloc, 4), dtype=np.float64)
    q_raw[..., 0] = 1.0
    segs = (r_tor, r_tor, r_tor, r_th_l, r_th_r, r_sh_l, r_sh_r, r_arm, r_arm)
    for k in range(9):
        q_raw[:, k] = mats_to_quats_wxyz(drift_mat[k] @ (segs[k] @ rm_true_t[k]))

    conn_ps = np.zeros((n, k_alloc), dtype=np.bool_)
    conn_ps[:, :9] = True
    c_mask = np.full(n, MASK_9T, dtype=np.int32)
    r_sb_true = np.broadcast_to(np.eye(3, dtype=np.float64), (k_alloc, 3, 3)).copy()
    r_sb_true[:9] = rm_true
    phi_w = np.zeros(k_alloc, dtype=np.float64)
    phi_w[:9] = -drift_deg * DEG_TO_RAD

    cap = Wave3CaptureData(
        n_frames=n,
        k_slots=k_alloc,
        t_sec=t_arr,
        t_abs_sec=t_arr.copy(),
        t_start_s=0.0,
        rc=np.zeros(n, dtype=np.int32),
        flags=np.zeros(n, dtype=np.uint32),
        hmd_pos=hmd_pos,
        hmd_rot_wxyz=normalize_quat_batch_wxyz(q_h),
        conn_mask=c_mask,
        fresh_mask=c_mask.copy(),
        conn_per_slot=conn_ps,
        fresh_per_slot=conn_ps.copy(),
        q_raw_wxyz=normalize_quat_batch_wxyz(q_raw),
        a_raw=np.zeros((n, k_alloc, 3), dtype=np.float64),
        has_hand_l=np.zeros(n, dtype=np.bool_),
        hand_pos_l=np.zeros((n, 3), dtype=np.float64),
        has_hand_rot_l=np.zeros(n, dtype=np.bool_),
        hand_rot_l_wxyz=np.tile(np.array((1.0, 0.0, 0.0, 0.0)), (n, 1)),
        hand_need_reset_l=np.ones(n, dtype=np.bool_),
        has_hand_r=np.zeros(n, dtype=np.bool_),
        hand_pos_r=np.zeros((n, 3), dtype=np.float64),
        has_hand_rot_r=np.zeros(n, dtype=np.bool_),
        hand_rot_r_wxyz=np.tile(np.array((1.0, 0.0, 0.0, 0.0)), (n, 1)),
        hand_need_reset_r=np.ones(n, dtype=np.bool_),
        is_imu=np.ones(k_alloc, dtype=np.bool_),
        has_acceleration=np.zeros(k_alloc, dtype=np.bool_),
        slot_mapping=np.arange(k_alloc, dtype=np.int32),
        initial_bones_m=NIKKI_MRFT_BONES_13.copy(),
        prior_status="CALIBRATED",
        stand_window_s=(0.0, 2.2),
        source_label=f"synth_mrft_part_{part_u}",
    )
    return SyntheticCaptureBundle(
        capture=cap,
        true_bones_13=NIKKI_MRFT_BONES_13.copy(),
        true_y_floor_m=float(y_floor),
        true_r_sensor_to_bone=r_sb_true,
        true_phi_world_rad=phi_w,
        true_end_drift_rad=np.zeros(k_alloc, dtype=np.float64),
        true_eye_m=eye_height_from_bones_13(NIKKI_MRFT_BONES_13),
        meta_truth={
            "rm_true_9": rm_true,
            "drift_mat_9": drift_mat,
            "true_phi_deg_9": true_phi_deg,
            "expected_world_yaw_deg": 0.0,
            "final_body_yaw_deg": final_body_yaw_deg,
        },
    )


def generate_streaming_60k_capture(
    *,
    n_frames: int = 60_000,
    fs_hz: float = 200.0,
    k_slots: int = 9,
) -> Wave3CaptureData:
    """Vectorized port of UCST:1123 300 s (60,000-frame @ 200 Hz) bounded-heap streaming capture."""
    n = max(40, int(n_frames))
    k_alloc = max(9, int(k_slots))
    t_sec = np.arange(n, dtype=np.float64) / float(fs_hz)
    sq = 0.5 * (1.0 - np.cos(2.0 * math.pi * t_sec / 15.0)) * ((t_sec % 30.0) < 15.0).astype(np.float64)
    pitch_th = -0.55 * sq
    pitch_sh = 0.35 * sq
    pitch_tor = 0.25 * sq
    drop = 0.42 * (1.0 - np.cos(pitch_th)) + 0.42 * (1.0 - np.cos(pitch_sh))
    dz = 0.42 * np.sin(pitch_th) + 0.42 * np.sin(pitch_sh)

    hmd_pos = np.column_stack((0.04 * np.sin(0.2 * t_sec), 1.60 - drop, dz))
    hmd_rot = np.zeros((n, 4), dtype=np.float64)
    hmd_rot[:, 0] = 1.0

    q_raw = np.zeros((n, k_alloc, 4), dtype=np.float64)
    q_raw[..., 0] = 1.0
    for k in range(9):
        ang = pitch_tor if k <= 2 else (pitch_th if k in (3, 4) else (pitch_sh if k in (5, 6) else 0.2 * sq))
        q_raw[:, k, 0] = np.cos(0.5 * ang)
        q_raw[:, k, 1] = np.sin(0.5 * ang)

    hand_l = np.column_stack((np.full(n, -0.22), 1.05 - drop, dz - 0.25))
    hand_r = np.column_stack((np.full(n, +0.22), 1.05 - drop, dz - 0.25))
    conn_ps = np.zeros((n, k_alloc), dtype=np.bool_)
    conn_ps[:, :9] = True
    c_mask = np.full(n, MASK_9T, dtype=np.int32)

    return Wave3CaptureData(
        n_frames=n,
        k_slots=k_alloc,
        t_sec=t_sec,
        t_abs_sec=t_sec.copy(),
        t_start_s=0.0,
        rc=np.zeros(n, dtype=np.int32),
        flags=np.zeros(n, dtype=np.uint32),
        hmd_pos=hmd_pos,
        hmd_rot_wxyz=hmd_rot,
        conn_mask=c_mask,
        fresh_mask=c_mask.copy(),
        conn_per_slot=conn_ps,
        fresh_per_slot=conn_ps.copy(),
        q_raw_wxyz=q_raw,
        a_raw=np.zeros((n, k_alloc, 3), dtype=np.float64),
        has_hand_l=np.ones(n, dtype=np.bool_),
        hand_pos_l=hand_l,
        has_hand_rot_l=np.zeros(n, dtype=np.bool_),
        hand_rot_l_wxyz=hmd_rot.copy(),
        hand_need_reset_l=np.ones(n, dtype=np.bool_),
        has_hand_r=np.ones(n, dtype=np.bool_),
        hand_pos_r=hand_r,
        has_hand_rot_r=np.zeros(n, dtype=np.bool_),
        hand_rot_r_wxyz=hmd_rot.copy(),
        hand_need_reset_r=np.ones(n, dtype=np.bool_),
        is_imu=np.ones(k_alloc, dtype=np.bool_),
        has_acceleration=np.zeros(k_alloc, dtype=np.bool_),
        slot_mapping=np.arange(k_alloc, dtype=np.int32),
        initial_bones_m=UCST_DEFAULT_INIT_BONES_13.copy(),
        prior_status="RAW_DEFAULT",
        stand_window_s=(0.0, 2.5),
        source_label=f"synth_streaming_{n}",
    )


# ---------------------------------------------------------------------------
# 6. Complete Registry of Real Recording Slices & Expected Physical Invariants
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PpctMatrixWindow:
    label: str
    file_name: str
    t_start_s: float
    t_end_s: float
    expect_positive: bool
    expect_floor_mismatch: bool
    min_eye_cm: float = 150.0
    max_eye_cm: float = 179.0
    in_squat_repeatability: bool = False
    max_ll_gamma_neg: float | None = None


# All 22 PPCT:1261 windows across 14 recordings (exact Kotlin PPCT:1266-1351 parity)
PPCT_MATRIX_22_WINDOWS: tuple[PpctMatrixWindow, ...] = (
    PpctMatrixWindow("034031_calib", "rec_2026-11-26_034031.slimebin", 18.6, 183.2, True, False, 150.0, 179.0, True),
    PpctMatrixWindow("074153_0..211", "rec_2026-11-26_074153.slimebin", 0.0, 211.2, True, False, 150.0, 179.0, True),
    PpctMatrixWindow("074153_70..211", "rec_2026-11-26_074153.slimebin", 70.0, 211.2, True, False, 150.0, 179.0, True),
    PpctMatrixWindow("095645_walk", "rec_2026-11-23_095645.slimebin", 0.0, 61.7, False, False, 150.0, 179.0, False, 0.55),
    PpctMatrixWindow("095834_ski", "rec_2026-11-23_095834.slimebin", 105.0, 210.0, True, True, 150.0, 179.0, True),
    PpctMatrixWindow("095834_bends", "rec_2026-11-23_095834.slimebin", 570.0, 605.0, True, True, 150.0, 179.0, False),
    PpctMatrixWindow("102938_ski", "rec_2026-11-23_102938.slimebin", 10.0, 115.0, True, True, 150.0, 179.0, True),
    PpctMatrixWindow("102938_bends_no_th", "rec_2026-11-23_102938.slimebin", 175.0, 205.0, False, False),
    PpctMatrixWindow("105837_ski", "rec_2026-11-23_105837.slimebin", 125.0, 210.0, True, True, 150.0, 179.0, True),
    PpctMatrixWindow("105837_bends", "rec_2026-11-23_105837.slimebin", 310.0, 340.0, True, True, 150.0, 179.0, False),
    PpctMatrixWindow("214714_bends", "rec_2026-11-23_214714.slimebin", 265.0, 345.0, True, True, 147.0, 179.0, False),
    PpctMatrixWindow("230708_ski", "rec_2026-11-23_230708.slimebin", 595.0, 740.0, True, True, 150.0, 179.0, True),
    PpctMatrixWindow("230708_rises", "rec_2026-11-23_230708.slimebin", 345.0, 420.0, False, False),
    PpctMatrixWindow("032604_walk", "rec_2026-11-24_032604.slimebin", 0.0, 220.0, False, False),
    PpctMatrixWindow("020547_squat", "rec_2026-11-25_020547.slimebin", 8.7, 67.8, True, True, 150.0, 179.0, True),
    PpctMatrixWindow("025130_mount1", "rec_2026-11-25_025130.slimebin", 190.0, 260.0, True, True, 150.0, 179.0, True),
    PpctMatrixWindow("031027_rc1_sq", "rec_2026-11-25_031027.slimebin", 2959.5, 2977.5, True, False, 150.0, 179.0, False),
    PpctMatrixWindow("031027_standup_kn", "rec_2026-11-25_031027.slimebin", 120.0, 280.0, False, False),
    PpctMatrixWindow("043013_mount", "rec_2026-11-25_043013.slimebin", 140.6, 197.5, True, True, 150.0, 179.0, True),
    PpctMatrixWindow("043013_sit", "rec_2026-11-25_043013.slimebin", 0.0, 75.0, False, False),
    PpctMatrixWindow("072652_early_cal", "rec_2026-11-25_072652.slimebin", 0.0, 55.0, True, False, 150.0, 179.0, False),
    PpctMatrixWindow("072652_crouch_walk", "rec_2026-11-25_072652.slimebin", 1430.0, 1620.0, False, False),
)


@dataclass(frozen=True)
class RealTestSliceSpec:
    case_id: str
    suite: str
    kotlin_ref: str
    file_name: str
    t_start_s: float
    t_end_s: float
    min_step_s: float = 0.0
    optional: bool = False
    extra_windows: tuple[tuple[str, float, float], ...] = ()
    invariants: Mapping[str, Any] = field(default_factory=dict)


# Complete 20 REAL test specs matching STEP0_KOTLIN_WAVE3_BLUEPRINT.md Sec 4 (1 MRFT + 12 CMCT + 7 PPCT)
WAVE3_REAL_TEST_REGISTRY: tuple[RealTestSliceSpec, ...] = (
    # --- MRFT (1 REAL) ---
    RealTestSliceSpec(
        case_id="mrft_001619_standlock",
        suite="MRFT",
        kotlin_ref="MRFT:734",
        file_name="rec_2026-12-02_001619.slimebin",
        t_start_s=159.111,
        t_end_s=185.951,
        optional=True,
        invariants={"valid": True, "applied_count": 9, "world_yaw_stand_deg": -0.437, "world_yaw_tol_deg": 0.5},
    ),
    # --- CMCT (12 REAL) ---
    RealTestSliceSpec(
        case_id="cmct_105837_095834_blind_parity",
        suite="CMCT",
        kotlin_ref="CMCT:389",
        file_name="rec_2026-11-23_105837.slimebin",
        t_start_s=137.4,
        t_end_s=145.6,
        min_step_s=0.0195,
        extra_windows=(("rec_2026-11-23_095834.slimebin", 114.6, 121.4),),
        invariants={
            "stand_locked": True,
            "body_applied_min": 7,
            "squat_peak_deg_min": 45.0,
            "105837_t_mnt_rc": (143.12, 3),
            "095834_t_mnt_rc": (119.80, 7),
            "live_geo_limit_deg": {"105837": 3.0, "095834": 4.0},
        },
    ),
    RealTestSliceSpec(
        case_id="cmct_105837_shallow_squat",
        suite="CMCT",
        kotlin_ref="CMCT:578",
        file_name="rec_2026-11-23_105837.slimebin",
        t_start_s=0.0,
        t_end_s=math.inf,
        min_step_s=0.0195,
        invariants={"no_180_flip": True, "buffered_frame_count_after_stop": 0, "shallow_th_tilt_deg": (5.0, 25.0)},
    ),
    RealTestSliceSpec(
        case_id="cmct_105837_ski_plus_walk",
        suite="CMCT",
        kotlin_ref="CMCT:692",
        file_name="rec_2026-11-23_105837.slimebin",
        t_start_s=137.4,
        t_end_s=145.6,
        min_step_s=0.0195,
        extra_windows=(("rec_2026-11-23_105837.slimebin", 225.0, 255.0),),
        invariants={"walk_fwd_min": 150, "clean_legs_mae_deg_max": 1.5, "mermaid_refined": False},
    ),
    RealTestSliceSpec(
        case_id="cmct_105837_fullrate_162hz",
        suite="CMCT",
        kotlin_ref="CMCT:905",
        file_name="rec_2026-11-23_105837.slimebin",
        t_start_s=136.0,
        t_end_s=260.0,
        invariants={"min_frames": 4500, "clean_legs_mae_deg_max": 1.5, "buffered_frame_count_after_stop": 0},
    ),
    RealTestSliceSpec(
        case_id="cmct_105837_095645_pure_walk",
        suite="CMCT",
        kotlin_ref="CMCT:1014",
        file_name="rec_2026-11-23_105837.slimebin",
        t_start_s=221.0,
        t_end_s=265.0,
        extra_windows=(("rec_2026-11-23_095645.slimebin", 0.0, 61.7),),
        invariants={"095645_walk_fwd_min": 400, "095645_mount_sigma_deg_range": (2.0, 20.0)},
    ),
    RealTestSliceSpec(
        case_id="cmct_120851_rc1_sideways_skew",
        suite="CMCT",
        kotlin_ref="CMCT:1464",
        file_name="rec_2026-11-28_120851.slimebin",
        t_start_s=24.0,
        t_end_s=56.0,
        invariants={
            "body_applied": 7,
            "dist_from_stop_glance_deg_min": 35.0,
            "stop_jump_deg_max": 5.0,
            "planarity_min": {0: 40.0, 1: 45.0},
        },
    ),
    RealTestSliceSpec(
        case_id="cmct_105837_095834_hand_fallback_parity",
        suite="CMCT",
        kotlin_ref="CMCT:1927",
        file_name="rec_2026-11-23_105837.slimebin",
        t_start_s=136.35,
        t_end_s=145.6,
        min_step_s=0.0195,
        extra_windows=(("rec_2026-11-23_095834.slimebin", 113.55, 121.4),),
        invariants={
            "synth_no_hand_deg_max": 2.0,
            "synth_with_hand_deg_max": 3.5,
            "real_hand_parity_max_deg": 0.5,
            "105837_mae7_deg_max": 1.5,
            "095834_torso_mae_deg_max": 1.5,
            "095834_mae7_deg_max": 3.5,
        },
    ),
    RealTestSliceSpec(
        case_id="cmct_105837_strap_warm_start_all_green",
        suite="CMCT",
        kotlin_ref="CMCT:2109",
        file_name="rec_2026-11-23_105837.slimebin",
        t_start_s=136.0,
        t_end_s=260.0,
        invariants={"otpe_all_green": True},
    ),
    RealTestSliceSpec(
        case_id="cmct_020547_glance_and_end_drift",
        suite="CMCT",
        kotlin_ref="CMCT:2199",
        file_name="rec_2026-11-25_020547.slimebin",
        t_start_s=0.0,
        t_end_s=68.0,
        invariants={
            "stop_t_s": 67.75,
            "eval_window_s": (36.0, 48.0),
            "body_applied": 7,
            "torso_vs_qadj_deg_max": 2.0,
            "torso_vs_hmd_deg_max": 3.0,
            "card6_part": "A",
        },
    ),
    RealTestSliceSpec(
        case_id="cmct_120851_mirror_glance",
        suite="CMCT",
        kotlin_ref="CMCT:2380",
        file_name="rec_2026-11-28_120851.slimebin",
        t_start_s=24.0,
        t_end_s=56.0,
        invariants={"body_applied": 7, "err_deg_max": 1.5},
    ),
    RealTestSliceSpec(
        case_id="cmct_105837_wrong_bones_invariance",
        suite="CMCT",
        kotlin_ref="CMCT:2797",
        file_name="rec_2026-11-23_105837.slimebin",
        t_start_s=137.4,
        t_end_s=145.6,
        min_step_s=0.0195,
        invariants={"body_applied": 7, "max_bone_mut_m": 0.0, "mae_deg_max": 2.0},
    ),
    RealTestSliceSpec(
        case_id="cmct_034031_120851_scramble_so3_polarity",
        suite="CMCT",
        kotlin_ref="CMCT:3011",
        file_name="rec_2026-11-26_034031.slimebin",
        t_start_s=18.6,
        t_end_s=183.2,
        extra_windows=(("rec_2026-11-28_120851.slimebin", 24.0, 56.0),),
        invariants={"phys_for_raw": (8, 1, 5, 4, 3, 2, 6, 7, 0), "polarity_slot": SLOT_HIP, "polarity_o24": O24_IDX_RZ180},
    ),
    # --- PPCT (7 REAL) ---
    RealTestSliceSpec(
        case_id="ppct_074153_034031_smart_stand_arms_floor",
        suite="PPCT",
        kotlin_ref="PPCT:1109",
        file_name="rec_2026-11-26_074153.slimebin",
        t_start_s=0.0,
        t_end_s=211.2,
        extra_windows=(("rec_2026-11-26_034031.slimebin", 18.6, 183.2),),
        invariants={"mounting_applied": 9, "not_railed": True, "074153_arm_rms_cm_max": 3.2},
    ),
    RealTestSliceSpec(
        case_id="ppct_all14_22windows_matrix",
        suite="PPCT",
        kotlin_ref="PPCT:1261",
        file_name="rec_2026-11-26_034031.slimebin",
        t_start_s=18.6,
        t_end_s=183.2,
        invariants={"n_windows": 22, "squat_eye_sd_cm_max": 5.0},
    ),
    RealTestSliceSpec(
        case_id="ppct_231106_calib1_and_calib2",
        suite="PPCT",
        kotlin_ref="PPCT:1719",
        file_name="rec_2026-11-26_231106.slimebin",
        t_start_s=10.459,
        t_end_s=71.1,
        extra_windows=(("rec_2026-11-26_231106.slimebin", 87.767, 167.653),),
        invariants={"mounting_applied": 9, "not_railed": True, "eye_cm_range": (150.0, 179.0)},
    ),
    RealTestSliceSpec(
        case_id="ppct_044516_floor_eye_9of9_8of8",
        suite="PPCT",
        kotlin_ref="PPCT:2655",
        file_name="rec_2026-11-29_044516.slimebin",
        t_start_s=10.9,
        t_end_s=87.8,
        invariants={
            "rc_all_zero": True,
            "mounting_applied": 9,
            "floor_mismatch_detected": False,
            "eye_cm_target": 159.7,
            "eye_cm_tol": 1.5,
            "full_height_cm_range": (167.0, 173.0),
            "warm_start_edges": 8,
        },
    ),
    RealTestSliceSpec(
        case_id="ppct_continuous_3cap_proportions_gate",
        suite="PPCT",
        kotlin_ref="PPCT:2711",
        file_name="rec_2026-11-29_044516.slimebin",
        t_start_s=10.9,
        t_end_s=87.8,
        extra_windows=(
            ("rec_2026-11-26_034031.slimebin", 18.6, 183.2),
            ("rec_2026-11-26_074153.slimebin", 0.0, 211.2),
        ),
        invariants={
            "eye_vs_stand_cm_max": 1.5,
            "foot_y_cm_max": 1.5,
            "lower_leg_cm_min": 47.0,
            "upper_arm_cm_range": (29.5, 35.0),
            "lower_arm_cm_range": (27.5, 32.5),
            "ul_sd_cm_max": 2.5,
            "ll_sd_cm_max": 2.5,
            "ua_sd_cm_max": 2.0,
            "la_sd_cm_max": 1.8,
            "card6_part": "B",
        },
    ),
    RealTestSliceSpec(
        case_id="ppct_074153_smooth_floor_sweep",
        suite="PPCT",
        kotlin_ref="PPCT:2878",
        file_name="rec_2026-11-26_074153.slimebin",
        t_start_s=70.0,
        t_end_s=211.2,
        invariants={
            "floor_shifts_cm": (-50.0, -10.0, -5.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 5.0, 10.0, 50.0),
            "ll_gamma_min": 0.45,
            "eye_floor_cm_max": 1.0,
        },
    ),
    RealTestSliceSpec(
        case_id="ppct_034031_074153_scramble_so3_polarity",
        suite="PPCT",
        kotlin_ref="PPCT:3504",
        file_name="rec_2026-11-26_034031.slimebin",
        t_start_s=18.6,
        t_end_s=183.2,
        extra_windows=(("rec_2026-11-26_074153.slimebin", 0.0, 211.2),),
        invariants={
            "phys_for_raw": (8, 1, 5, 4, 3, 2, 6, 7, 0),
            "polarity_slot": SLOT_HIP,
            "polarity_o24": O24_IDX_RZ180,
            "polarity_mask": 1 << SLOT_HIP,
        },
    ),
)

REAL_SLICE_BY_ID: dict[str, RealTestSliceSpec] = {s.case_id: s for s in WAVE3_REAL_TEST_REGISTRY}


@dataclass(frozen=True)
class UserSessionSpec:
    session_id: str
    user: str
    rel_path: str
    notes: str


USER_SESSION_REGISTRY: tuple[UserSessionSpec, ...] = (
    UserSessionSpec("user1_051724_01", "user1", "user1/user1_2026-12-02_051724-01.slimebin", "user1 Quest2 9T session 1 part 1"),
    UserSessionSpec("user1_051724_02", "user1", "user1/user1_2026-12-02_051724-02.slimebin", "user1 Quest2 9T session 1 part 2"),
    UserSessionSpec("user1_054027_01", "user1", "user1/user1_2026-12-02_054027-01.slimebin", "user1 Quest2 9T session 2 part 1"),
    UserSessionSpec("user1_054027_02", "user1", "user1/user1_2026-12-02_054027-02.slimebin", "user1 Quest2 9T session 2 part 2"),
    UserSessionSpec("user1_060210_01", "user1", "user1/user1_2026-12-02_060210-01.slimebin", "user1 Quest2 9T session 3 part 1"),
    UserSessionSpec("user1_060210_02", "user1", "user1/user1_2026-12-02_060210-02.slimebin", "user1 Quest2 9T session 3 part 2"),
    UserSessionSpec("user1_060210_03", "user1", "user1/user1_2026-12-02_060210-03.slimebin", "user1 Quest2 9T session 3 part 3"),
    UserSessionSpec("user1_063513_01", "user1", "user1/user1_2026-12-02_063513-01.slimebin", "user1 Quest2 9T session 4 part 1"),
    UserSessionSpec("user2_234905_init_prop_invthigh", "user2", "user2/user2_2026-12-01_234905_init_prop_invthigh-01.slimebin", "user2 init prop + inverted thigh"),
    UserSessionSpec("user2_235518_prop_dance_unapplied", "user2", "user2/user2_2026-12-01_235518_prop_dance_unapplied-01.slimebin", "user2 prop dance unapplied"),
    UserSessionSpec("user2_235908_prop_good_sit_lie", "user2", "user2/user2_2026-12-01_235908_prop_good_sit_lie-01.slimebin", "user2 good prop + sit + lie"),
    UserSessionSpec("user2_000218_walk_sit_stairs_kneel", "user2", "user2/user2_2026-12-02_000218_walk_sit_stairs_kneel-01.slimebin", "user2 walk + sit + stairs + kneel"),
    UserSessionSpec("user2_001549_hip_back_prop_lie_walk", "user2", "user2/user2_2026-12-02_001549_hip_back_prop_lie_walk-01.slimebin", "user2 hip-back prop + lie + walk"),
    UserSessionSpec("user2_003607_smooth20_bend_sit", "user2", "user2/user2_2026-12-02_003607_smooth20_bend_sit-01.slimebin", "user2 smooth20 bend + sit"),
)

USER_SESSION_BY_ID: dict[str, UserSessionSpec] = {s.session_id: s for s in USER_SESSION_REGISTRY}


def resolve_all_registered_recordings() -> dict[str, dict[str, Path | None]]:
    """Resolve all unique files across WAVE3_REAL_TEST_REGISTRY, PPCT_MATRIX_22_WINDOWS, and USER_SESSION_REGISTRY."""
    real_files: dict[str, Path | None] = {}
    for spec in WAVE3_REAL_TEST_REGISTRY:
        real_files[spec.file_name] = resolve_recording(spec.file_name, optional=True)
        for fn, _a, _b in spec.extra_windows:
            real_files[fn] = resolve_recording(fn, optional=True)
    for win in PPCT_MATRIX_22_WINDOWS:
        real_files[win.file_name] = resolve_recording(win.file_name, optional=True)

    user_files: dict[str, Path | None] = {
        u.session_id: resolve_recording(u.rel_path, optional=True) for u in USER_SESSION_REGISTRY
    }
    return {"real_highrate": real_files, "user_sessions": user_files}


def assert_capture_finite_unit_quats(cap: Wave3CaptureData, label: str = "") -> None:
    """Validate finite arrays, unit-norm quats (< 1e-6 norm err), and finite a_raw."""
    tag = label or cap.source_label or "capture"
    if cap.n_frames <= 0:
        raise AssertionError(f"{tag}: n_frames={cap.n_frames}")
    for name, arr in (
        ("t_sec", cap.t_sec),
        ("hmd_pos", cap.hmd_pos),
        ("hmd_rot_wxyz", cap.hmd_rot_wxyz),
        ("q_raw_wxyz", cap.q_raw_wxyz),
        ("a_raw", cap.a_raw),
        ("hand_pos_l", cap.hand_pos_l),
        ("hand_pos_r", cap.hand_pos_r),
        ("hand_rot_l_wxyz", cap.hand_rot_l_wxyz),
        ("hand_rot_r_wxyz", cap.hand_rot_r_wxyz),
        ("initial_bones_m", cap.initial_bones_m),
    ):
        if not bool(np.all(np.isfinite(arr))):
            raise AssertionError(f"{tag}: non-finite values in {name}")
    for qname, qarr in (
        ("hmd_rot_wxyz", cap.hmd_rot_wxyz),
        ("q_raw_wxyz", cap.q_raw_wxyz),
        ("hand_rot_l_wxyz", cap.hand_rot_l_wxyz),
        ("hand_rot_r_wxyz", cap.hand_rot_r_wxyz),
    ):
        norms = np.linalg.norm(qarr, axis=-1)
        max_err = float(np.max(np.abs(norms - 1.0)))
        if max_err > 1e-6:
            raise AssertionError(f"{tag}: {qname} max unit-norm err={max_err:.3e}")
    if cap.q_adj_wxyz is not None:
        if not bool(np.all(np.isfinite(cap.q_adj_wxyz))):
            raise AssertionError(f"{tag}: non-finite values in q_adj_wxyz")
        max_adj_err = float(np.max(np.abs(np.linalg.norm(cap.q_adj_wxyz, axis=-1) - 1.0)))
        if max_adj_err > 1e-6:
            raise AssertionError(f"{tag}: q_adj_wxyz max unit-norm err={max_adj_err:.3e}")


__all__ = [
    "BONE_CHEST",
    "BONE_HEAD",
    "BONE_HIP",
    "BONE_HIPS_WIDTH",
    "BONE_LOWER_ARM",
    "BONE_LOWER_LEG",
    "BONE_NAMES_13",
    "BONE_NECK",
    "BONE_OFFSETS_13",
    "BONE_SHOULDERS_DISTANCE",
    "BONE_SHOULDERS_WIDTH",
    "BONE_UPPER_ARM",
    "BONE_UPPER_CHEST",
    "BONE_UPPER_LEG",
    "BONE_WAIST",
    "DEFAULT_HEIGHT_M",
    "EYE_TO_FULL_RATIO",
    "GAP_RESET_S",
    "JavaRandom",
    "MASK_11T",
    "MASK_6T",
    "MASK_7T",
    "MASK_8T_FEET",
    "MASK_9T",
    "MAX_BODY_SLOTS",
    "NIKKI_CAL_BONES_13",
    "NIKKI_MRFT_BONES_13",
    "NUM_BONES",
    "O24_COUNT",
    "O24_IDX_IDENTITY",
    "O24_IDX_RX180",
    "O24_IDX_RY180",
    "O24_IDX_RZ180",
    "OCTAHEDRAL_O24_FLAT",
    "OCTAHEDRAL_O24_LABELS",
    "OCTAHEDRAL_O24_MATS",
    "PPCT_MATRIX_22_WINDOWS",
    "PpctMatrixWindow",
    "RAW_DEFAULT_BONES_13",
    "REAL_SLICE_BY_ID",
    "R_AX_CTRL",
    "R_RAD_CTRL",
    "RealTestSliceSpec",
    "SLOTS_11T",
    "SLOTS_6T",
    "SLOTS_7T",
    "SLOTS_8T_FEET",
    "SLOTS_9T",
    "SLOT_CHEST",
    "SLOT_HIP",
    "SLOT_HMD",
    "SLOT_L_FOOT",
    "SLOT_L_SH",
    "SLOT_L_TH",
    "SLOT_L_UA",
    "SLOT_NAMES_11",
    "SLOT_R_FOOT",
    "SLOT_R_SH",
    "SLOT_R_TH",
    "SLOT_R_UA",
    "SLOT_WAIST",
    "SyntheticCaptureBundle",
    "UCST_DEFAULT_INIT_BONES_13",
    "UCST_TRUE_BONES_SUBJECT0",
    "USER_SESSION_BY_ID",
    "USER_SESSION_REGISTRY",
    "UserSessionSpec",
    "WAVE3_REAL_TEST_REGISTRY",
    "Wave3CaptureData",
    "assert_capture_finite_unit_quats",
    "bones_13_to_offsets_dict",
    "clear_slice_cache",
    "compute_stand_canonical_mount_ref",
    "euler_yzx_deg_to_quat_wxyz",
    "eval_mount_yaw_err_deg",
    "extract_ground_truth_r_mount",
    "eye_height_from_bones_13",
    "generate_biased_hand_ski_capture",
    "generate_mrft_standlock_bipedal_capture",
    "generate_ppct_proportional_9t_capture",
    "generate_ppct_v2_synthetic_capture",
    "generate_side_glances_capture",
    "generate_static_stand_only_capture",
    "generate_streaming_60k_capture",
    "generate_ucst_synthetic_capture",
    "load_real_capture_slice",
    "mat3_ang_deg",
    "mat3_max_abs_diff",
    "mat3_to_quat_wxyz",
    "normalize_quat_batch_wxyz",
    "offsets_dict_to_bones_13",
    "quat_wxyz_to_mat3",
    "quat_wxyz_to_xyzw",
    "quat_xyzw_to_wxyz",
    "random_haar_mat3",
    "resolve_all_registered_recordings",
    "resolve_recording",
    "resolve_sessions_dir",
    "resolve_users_dir",
    "rot_x_mat3",
    "rot_y_mat3",
    "rot_z_mat3",
    "scale_bones_13",
    "smooth_window",
    "so3_exp_mat3",
]
