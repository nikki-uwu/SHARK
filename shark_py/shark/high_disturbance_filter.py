"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter``.

Strictly causal (0 ms lag) dual-band multi-body SO(3) disturbance observer Kalman filter
(DOB-KF) with zero-sphere edge-local velocity innovations and smooth upright leaky hold.

Strictly downstream pose-level filter sitting AFTER
``AutoHeadingRecovery.applyDownstreamToSkeleton`` and BEFORE extended knee/spine
recompute + ``AnalyticalSmoothSpine``:
- Enforces Hard Law #1 (0.000000 mm bone stretch: unit-quaternion ``setRotationRaw`` writes only).
- Enforces Hard Law #4 (never mutates raw trackers, ``OnlineTrackerPositionEstimator``,
  ``AutoHeadingRecovery``, ``HmdRecenterGuard``, or ``PhysicsProportionsCalibrator``).
- Pure Python scalar FP64 (``float``, ``math.*``, preallocated ``list[float]``) with zero
  per-tick NumPy allocations on the 200+ Hz hot loop.
- Opt-in conservative default in ``IkHeadingConfig`` is OFF
  (``DEFAULT_POSE_DISAGREEMENT_GUARD_ENABLED = False``), while standalone
  ``HighDisturbanceTrackerFilter()`` mirrors Kotlin's ``var enabled: Boolean = true``
  (accepting ``enabled=False`` in constructor or property assignment).

Architecture:
1. Dual-band edge-local velocity innovation (14 Hz / 60 ms fast + 8 Hz / 300 ms medium +
   3.0 Hz SVF4 force band) with common-mode ``min`` normalization, 65 ms post-stale mute,
   Laplace-matched bumpless span-boot initialization (``bootS = 0.05 s / 0.14 s``,
   ``warmupS = 0.360 s``), star-graph L1 coordinate-descent isolation, and 3-axis
   body-frame directional weighting.
2. Exact clean deadzone bypass (``allClean``) with 0.00 ms lag when all nodes are uncontradicted.
3. Single-pass 3x3 SPD Cholesky tree Schur-complement coupled SO(3) DOB-KF combining a
   Fossen zero-DC 6.2 Hz bandpass oscillator (``phi_osc``), bounded ``p_lying``-conditioned
   leaky hold (``phi_hold``, ``TAU_HOLD_UP = 2.40 s``), C^1 viscous velocity smoothing, and
   smooth relaxation glide cap.
"""
from __future__ import annotations

import math
import time
from typing import Any, Optional, Sequence

from ..slimevr.bone import Bone
from ..slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from ..slimevr.math_quat import Quaternion, Vector3
from ..slimevr.stay_aligned import Angle
from ..slimevr.tracker import Tracker

# ---------------------------------------------------------------------------
# Constants matching HighDisturbanceTrackerFilter.kt companion object
# ---------------------------------------------------------------------------

NUM_NODES: int = 9
NUM_KIN_EDGES: int = 9
NUM_VEL_EDGES: int = 10
EDGE_HIP_CHEST_DIRECT: int = 8  # IkDefaults.EDGE_HIP_CHEST_DIRECT
NUM_OM_SLOTS: int = 7  # OnlineMountingEstimator.NUM_SLOTS

# Mirrors IkHeadingConfig.poseDisagreementGuardEnabled = false (opt-in conservative default)
DEFAULT_POSE_DISAGREEMENT_GUARD_ENABLED: bool = False

DEG_TO_RAD: float = math.pi / 180.0
RAD_TO_DEG: float = 180.0 / math.pi

GAP_RESET_S: float = 0.15
MAX_PACKET_AGE_MS: float = 20.0
MUTE_S: float = 0.065
WARMUP_S: float = 0.360
C_ISO: float = 0.14

# Fossen 2nd-order bandpass oscillator constants (6.2 Hz, zeta = 0.38)
W0_OSC: float = 2.0 * math.pi * 6.2
ZETA_OSC: float = 0.38
ALP_OSC: float = ZETA_OSC * W0_OSC
WD_OSC: float = W0_OSC * math.sqrt(1.0 - ZETA_OSC * ZETA_OSC)
W0_OSC2: float = W0_OSC * W0_OSC

# Coupled 2x2 DOB-KF & asymmetric envelope constants
Q_TRUE: float = 1.60
P1_MIN: float = 0.015
P1_MAX: float = 0.45
P2_MAX: float = 8.0
K_TRUE_MIN: float = 0.025
Q_OSC0: float = 24.0
Q_HOLD0: float = 18.0
R_EPS: float = 1e-5

ALPHA_R: float = 26.0
RHO_MAX: float = 4.20
TAU_ATT: float = 0.008
TAU_REL_OSC: float = 0.160
TAU_REL_HOLD: float = 0.280
TAU_HOLD_UP: float = 2.40
OMEGA_REC: float = 85.0 * DEG_TO_RAD

SIGMA_ST: float = 0.045
INV_SIG2: float = 1.0 / (SIGMA_ST * SIGMA_ST)
NU_ST: float = 3.0

# Node deadzones calibrated across clean controls & FloorLie
DEADZONE_FAST: tuple[float, ...] = (0.115, 0.115, 0.115, 0.115, 0.115, 0.175, 0.175, 0.185, 0.185)
DEADZONE_MED: tuple[float, ...] = (0.130, 0.115, 0.115, 0.100, 0.100, 0.145, 0.145, 0.170, 0.170)
DEADZONE_ACC: tuple[float, ...] = (1.050, 1.050, 1.150, 1.050, 1.050, 1.250, 1.250, 1.600, 1.600)

# Kinematic edge endpoints 0..8 (matches OnlineTrackerPositionEstimator)
EDGE_P: tuple[int, ...] = (0, 1, 0, 0, 3, 4, 2, 2, 0)
EDGE_C: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 2)
EDGE_SCALE: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.75, 1.75, 1.0)
EDGE_W_DIFF: tuple[float, ...] = (8.0, 8.0, 0.40, 0.40, 0.04, 0.04, 0.03, 0.03, 6.5)
LAM_PRIOR: tuple[float, ...] = (0.25, 0.25, 0.25, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20)

# 9T and 6T tree traversals (root = 0 HIP)
TREE_TOPO_9T: tuple[int, ...] = (0, 1, 2, 7, 8, 3, 5, 4, 6)
TREE_PAR_9T: tuple[int, ...] = (-1, 0, 1, 0, 0, 3, 4, 2, 2)
TREE_EDGE_9T: tuple[int, ...] = (-1, 0, 1, 2, 3, 4, 5, 6, 7)

TREE_TOPO_6T: tuple[int, ...] = (0, 2, 7, 8, 3, 5, 4, 6)
TREE_PAR_6T: tuple[int, ...] = (-1, -1, 0, 0, 0, 3, 4, 2, 2)
TREE_EDGE_6T: tuple[int, ...] = (-1, -1, 8, 2, 3, 4, 5, 6, 7)

# Nominal proportions fallback (meters)
DEF_HEAD_SHIFT: float = 0.14266
DEF_NECK_LEN: float = 0.07949
DEF_UCH_LEN: float = 0.19991
DEF_CH_LEN: float = 0.19991
DEF_WA_LEN: float = 0.18464
DEF_HI_LEN: float = 0.041122817
DEF_HIPS_W: float = 0.26
DEF_SH_W: float = 0.35
DEF_SH_DIST: float = 0.10
DEF_UL_LEN: float = 0.41781
DEF_LL_LEN: float = 0.50828
DEF_UA_LEN: float = 0.31701

# Flush decaying IIR states below 1e-20 to 0.0 so quiet sitting/lying periods never enter
# IEEE-754 subnormal (denormal) range (~1e-308).
DENORMAL_FLUSH_THRESH: float = 1e-20


def flush_denormal(v: float) -> float:
    """Flush values below ``DENORMAL_FLUSH_THRESH`` (1e-20) to 0.0."""
    return 0.0 if abs(v) < DENORMAL_FLUSH_THRESH else v


# ---------------------------------------------------------------------------
# Pure Python scalar FP64 & SO(3) primitive helpers (zero per-tick allocation)
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _smoothstep(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _fast_hypot_non_neg(a: float, b: float) -> float:
    if a <= 0.0:
        return b
    if b <= 0.0:
        return a
    return math.sqrt(a * a + b * b)


def _norm3(arr: list[float], off: int) -> float:
    x = arr[off]
    y = arr[off + 1]
    z = arr[off + 2]
    return math.sqrt(x * x + y * y + z * z)


def _is_finite_vec3(v: Vector3) -> bool:
    return math.isfinite(v.x) and math.isfinite(v.y) and math.isfinite(v.z)


def _is_finite_non_zero_quat(q: Quaternion) -> bool:
    x = float(q.x)
    y = float(q.y)
    z = float(q.z)
    w = float(q.w)
    n2 = x * x + y * y + z * z + w * w
    return math.isfinite(n2) and n2 > 1e-24


def _is_external_6dof_optical(t: Optional[Tracker]) -> bool:
    return t is not None and bool(t.isExternal6DofOpticalFlag)


def _is_physical_imu_with_accel(t: Optional[Tracker]) -> bool:
    return t is not None and bool(t.isPhysicalImuWithAccelFlag)


def _soft_packet_age_ms(t: Optional[Tracker]) -> float:
    return float(t.softPacketAgeMs()) if t is not None else 20.0


def _hard_packet_age_ms(t: Optional[Tracker]) -> float:
    return float(t.hardPacketAgeMs()) if t is not None else 50.0


def _quat_to_mat3_into(
    x: float,
    y: float,
    z: float,
    w: float,
    out: list[float],
    off: int = 0,
) -> None:
    """Exact mirror of ``IkMath.quatToMat3(x, y, z, w, out, off)`` in pure scalar FP64."""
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
    out[off] = 1.0 - 2.0 * (yy + zz)
    out[off + 1] = 2.0 * (xy - zw)
    out[off + 2] = 2.0 * (xz + yw)
    out[off + 3] = 2.0 * (xy + zw)
    out[off + 4] = 1.0 - 2.0 * (xx + zz)
    out[off + 5] = 2.0 * (yz - xw)
    out[off + 6] = 2.0 * (xz - yw)
    out[off + 7] = 2.0 * (yz + xw)
    out[off + 8] = 1.0 - 2.0 * (xx + yy)


def _set_identity_mat3(dst: list[float], off: int) -> None:
    dst[off] = 1.0
    dst[off + 1] = 0.0
    dst[off + 2] = 0.0
    dst[off + 3] = 0.0
    dst[off + 4] = 1.0
    dst[off + 5] = 0.0
    dst[off + 6] = 0.0
    dst[off + 7] = 0.0
    dst[off + 8] = 1.0


def _exp_so3_into(vx: float, vy: float, vz: float, out: list[float]) -> None:
    th2 = vx * vx + vy * vy + vz * vz
    if th2 < 1e-12:
        a = 1.0 - th2 / 6.0
        b = 0.5 - th2 / 24.0
    else:
        th = math.sqrt(th2)
        a = math.sin(th) / th
        b = (1.0 - math.cos(th)) / th2
    xx = vx * vx
    yy = vy * vy
    zz = vz * vz
    xy = vx * vy
    xz = vx * vz
    yz = vy * vz
    ax = a * vx
    ay = a * vy
    az = a * vz
    out[0] = 1.0 - b * (yy + zz)
    out[1] = b * xy - az
    out[2] = b * xz + ay
    out[3] = b * xy + az
    out[4] = 1.0 - b * (xx + zz)
    out[5] = b * yz - ax
    out[6] = b * xz - ay
    out[7] = b * yz + ax
    out[8] = 1.0 - b * (xx + yy)


def _mul_mat3(
    a: list[float],
    a_off: int,
    b: list[float],
    b_off: int,
    out: list[float],
    out_off: int = 0,
) -> None:
    a00 = a[a_off]
    a01 = a[a_off + 1]
    a02 = a[a_off + 2]
    a10 = a[a_off + 3]
    a11 = a[a_off + 4]
    a12 = a[a_off + 5]
    a20 = a[a_off + 6]
    a21 = a[a_off + 7]
    a22 = a[a_off + 8]
    b00 = b[b_off]
    b01 = b[b_off + 1]
    b02 = b[b_off + 2]
    b10 = b[b_off + 3]
    b11 = b[b_off + 4]
    b12 = b[b_off + 5]
    b20 = b[b_off + 6]
    b21 = b[b_off + 7]
    b22 = b[b_off + 8]
    out[out_off] = a00 * b00 + a01 * b10 + a02 * b20
    out[out_off + 1] = a00 * b01 + a01 * b11 + a02 * b21
    out[out_off + 2] = a00 * b02 + a01 * b12 + a02 * b22
    out[out_off + 3] = a10 * b00 + a11 * b10 + a12 * b20
    out[out_off + 4] = a10 * b01 + a11 * b11 + a12 * b21
    out[out_off + 5] = a10 * b02 + a11 * b12 + a12 * b22
    out[out_off + 6] = a20 * b00 + a21 * b10 + a22 * b20
    out[out_off + 7] = a20 * b01 + a21 * b11 + a22 * b21
    out[out_off + 8] = a20 * b02 + a21 * b12 + a22 * b22


def _mul_mat3_abt(
    a: list[float],
    a_off: int,
    b: list[float],
    b_off: int,
    out: list[float],
) -> None:
    a00 = a[a_off]
    a01 = a[a_off + 1]
    a02 = a[a_off + 2]
    a10 = a[a_off + 3]
    a11 = a[a_off + 4]
    a12 = a[a_off + 5]
    a20 = a[a_off + 6]
    a21 = a[a_off + 7]
    a22 = a[a_off + 8]
    b00 = b[b_off]
    b01 = b[b_off + 1]
    b02 = b[b_off + 2]
    b10 = b[b_off + 3]
    b11 = b[b_off + 4]
    b12 = b[b_off + 5]
    b20 = b[b_off + 6]
    b21 = b[b_off + 7]
    b22 = b[b_off + 8]
    out[0] = a00 * b00 + a01 * b01 + a02 * b02
    out[1] = a00 * b10 + a01 * b11 + a02 * b12
    out[2] = a00 * b20 + a01 * b21 + a02 * b22
    out[3] = a10 * b00 + a11 * b01 + a12 * b02
    out[4] = a10 * b10 + a11 * b11 + a12 * b12
    out[5] = a10 * b20 + a11 * b21 + a12 * b22
    out[6] = a20 * b00 + a21 * b01 + a22 * b02
    out[7] = a20 * b10 + a21 * b11 + a22 * b12
    out[8] = a20 * b20 + a21 * b21 + a22 * b22


def _mul_mat3_atb(
    a: list[float],
    a_off: int,
    b: list[float],
    b_off: int,
    out: list[float],
) -> None:
    a00 = a[a_off]
    a01 = a[a_off + 1]
    a02 = a[a_off + 2]
    a10 = a[a_off + 3]
    a11 = a[a_off + 4]
    a12 = a[a_off + 5]
    a20 = a[a_off + 6]
    a21 = a[a_off + 7]
    a22 = a[a_off + 8]
    b00 = b[b_off]
    b01 = b[b_off + 1]
    b02 = b[b_off + 2]
    b10 = b[b_off + 3]
    b11 = b[b_off + 4]
    b12 = b[b_off + 5]
    b20 = b[b_off + 6]
    b21 = b[b_off + 7]
    b22 = b[b_off + 8]
    out[0] = a00 * b00 + a10 * b10 + a20 * b20
    out[1] = a00 * b01 + a10 * b11 + a20 * b21
    out[2] = a00 * b02 + a10 * b12 + a20 * b22
    out[3] = a01 * b00 + a11 * b10 + a21 * b20
    out[4] = a01 * b01 + a11 * b11 + a21 * b21
    out[5] = a01 * b02 + a11 * b12 + a21 * b22
    out[6] = a02 * b00 + a12 * b10 + a22 * b20
    out[7] = a02 * b01 + a12 * b11 + a22 * b21
    out[8] = a02 * b02 + a12 * b12 + a22 * b22


def _log_so3_into(r: list[float], out: list[float]) -> None:
    r00 = r[0]
    r01 = r[1]
    r02 = r[2]
    r10 = r[3]
    r11 = r[4]
    r12 = r[5]
    r20 = r[6]
    r21 = r[7]
    r22 = r[8]
    tr = r00 + r11 + r22
    vx = r21 - r12
    vy = r02 - r20
    vz = r10 - r01
    sn = math.sqrt(vx * vx + vy * vy + vz * vz) * 0.5
    cs = _clamp(0.5 * (tr - 1.0), -1.0, 1.0)
    th = math.atan2(sn, cs)
    if th < 1e-7:
        sc = 0.5 * (1.0 + th * th / 6.0)
        out[0] = sc * vx
        out[1] = sc * vy
        out[2] = sc * vz
        return
    if sn > 1e-8:
        sc = th / (2.0 * sn)
        out[0] = sc * vx
        out[1] = sc * vy
        out[2] = sc * vz
        return
    d0 = max(0.0, 0.5 * (r00 + 1.0))
    d1 = max(0.0, 0.5 * (r11 + 1.0))
    d2 = max(0.0, 0.5 * (r22 + 1.0))
    if d0 >= d1 and d0 >= d2:
        ax = math.sqrt(d0)
        inv = 0.5 / max(ax, 1e-8)
        ay = (r01 + r10) * inv
        az = (r02 + r20) * inv
    elif d1 >= d2:
        ay = math.sqrt(d1)
        inv = 0.5 / max(ay, 1e-8)
        ax = (r01 + r10) * inv
        az = (r12 + r21) * inv
    else:
        az = math.sqrt(d2)
        inv = 0.5 / max(az, 1e-8)
        ax = (r02 + r20) * inv
        ay = (r12 + r21) * inv
    nrm = math.sqrt(ax * ax + ay * ay + az * az)
    if nrm < 1e-12:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 0.0
        return
    sc = th / nrm
    out[0] = sc * ax
    out[1] = sc * ay
    out[2] = sc * az


def _rot_diag_world_into(
    r: list[float],
    r_off: int,
    g0: float,
    g1: float,
    g2: float,
    out: list[float],
) -> None:
    r00 = r[r_off]
    r01 = r[r_off + 1]
    r02 = r[r_off + 2]
    r10 = r[r_off + 3]
    r11 = r[r_off + 4]
    r12 = r[r_off + 5]
    r20 = r[r_off + 6]
    r21 = r[r_off + 7]
    r22 = r[r_off + 8]
    m00 = g0 * r00 * r00 + g1 * r01 * r01 + g2 * r02 * r02
    m01 = g0 * r00 * r10 + g1 * r01 * r11 + g2 * r02 * r12
    m02 = g0 * r00 * r20 + g1 * r01 * r21 + g2 * r02 * r22
    m11 = g0 * r10 * r10 + g1 * r11 * r11 + g2 * r12 * r12
    m12 = g0 * r10 * r20 + g1 * r11 * r21 + g2 * r12 * r22
    m22 = g0 * r20 * r20 + g1 * r21 * r21 + g2 * r22 * r22
    out[0] = m00
    out[1] = m01
    out[2] = m02
    out[3] = m01
    out[4] = m11
    out[5] = m12
    out[6] = m02
    out[7] = m12
    out[8] = m22


def _mat3_to_quat_wxyz(m: list[float], o: int, out4_wxyz: list[float]) -> None:
    m00 = m[o]
    m11 = m[o + 4]
    m22 = m[o + 8]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(max(1e-12, tr + 1.0)) * 2.0
        qw = 0.25 * s
        qx = (m[o + 7] - m[o + 5]) / s
        qy = (m[o + 2] - m[o + 6]) / s
        qz = (m[o + 3] - m[o + 1]) / s
    elif m00 >= m11 and m00 >= m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        qw = (m[o + 7] - m[o + 5]) / s
        qx = 0.25 * s
        qy = (m[o + 1] + m[o + 3]) / s
        qz = (m[o + 2] + m[o + 6]) / s
    elif m11 >= m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        qw = (m[o + 2] - m[o + 6]) / s
        qx = (m[o + 1] + m[o + 3]) / s
        qy = 0.25 * s
        qz = (m[o + 5] + m[o + 7]) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        qw = (m[o + 3] - m[o + 1]) / s
        qx = (m[o + 2] + m[o + 6]) / s
        qy = (m[o + 5] + m[o + 7]) / s
        qz = 0.25 * s
    inv = 1.0 / max(math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1e-12)
    out4_wxyz[0] = qw * inv
    out4_wxyz[1] = qx * inv
    out4_wxyz[2] = qy * inv
    out4_wxyz[3] = qz * inv


def _slerp_quats_into(
    aw: float,
    ax: float,
    ay: float,
    az: float,
    bw_in: float,
    bx_in: float,
    by_in: float,
    bz_in: float,
    t: float,
    out4_wxyz: list[float],
) -> None:
    bw = bw_in
    bx = bx_in
    by = by_in
    bz = bz_in
    dot = aw * bw + ax * bx + ay * by + az * bz
    if dot < 0.0:
        bw = -bw
        bx = -bx
        by = -by
        bz = -bz
        dot = -dot
    if dot > 0.9999995:
        s0 = 1.0 - t
        s1 = t
    else:
        th = math.acos(_clamp(dot, -1.0, 1.0))
        sin_th = math.sqrt(max(1.0 - dot * dot, 1e-24))
        s0 = math.sin((1.0 - t) * th) / sin_th
        s1 = math.sin(t * th) / sin_th
    ow = s0 * aw + s1 * bw
    ox = s0 * ax + s1 * bx
    oy = s0 * ay + s1 * by
    oz = s0 * az + s1 * bz
    inv_o = 1.0 / max(math.sqrt(ow * ow + ox * ox + oy * oy + oz * oz), 1e-12)
    out4_wxyz[0] = ow * inv_o
    out4_wxyz[1] = ox * inv_o
    out4_wxyz[2] = oy * inv_o
    out4_wxyz[3] = oz * inv_o


# ---------------------------------------------------------------------------
# Causal Span-Boot Filter Banks (1-to-1 mirror of HighDisturbanceTrackerFilter.kt L133-502)
# ---------------------------------------------------------------------------


class Crit2Bank:
    """Zero-alloc variable-dt Crit2 filter bank with bumpless secant span-boot init."""

    __slots__ = (
        "_nCh",
        "_bootS",
        "_zeroMode",
        "_wn",
        "_wn2",
        "_lag",
        "_xPrev",
        "_xB0",
        "_xMid",
        "y",
        "v",
        "aOut",
        "_tB0",
        "_tMid",
        "_hasMid",
        "_booting",
    )

    def __init__(self, nCh: int, fcHz: float, bootS: float, zeroMode: bool) -> None:
        self._nCh: int = int(nCh)
        self._bootS: float = float(bootS)
        self._zeroMode: bool = bool(zeroMode)
        wn = 2.0 * math.pi * float(fcHz)
        self._wn: float = wn
        self._wn2: float = wn * wn
        self._lag: float = 2.0 / wn

        n = self._nCh
        self._xPrev: list[float] = [0.0] * n
        self._xB0: list[float] = [0.0] * n
        self._xMid: list[float] = [0.0] * n
        self.y: list[float] = [0.0] * n
        self.v: list[float] = [0.0] * n
        self.aOut: list[float] = [0.0] * n

        self._tB0: float = 0.0
        self._tMid: float = 0.0
        self._hasMid: bool = False
        self._booting: bool = True

    def resetSpan(self, x: list[float], xOff: int, tS: float) -> None:
        n = self._nCh
        end = xOff + n
        self._xPrev[0:n] = x[xOff:end]
        self._xB0[0:n] = x[xOff:end]
        if self._zeroMode:
            self.y[0:n] = [0.0] * n
        else:
            self.y[0:n] = x[xOff:end]
        self.v[0:n] = [0.0] * n
        self.aOut[0:n] = [0.0] * n
        self._tB0 = tS
        self._tMid = tS
        self._hasMid = False
        self._booting = True

    def step(self, x: list[float], xOff: int, tS: float, dtS: float) -> None:
        n = self._nCh
        end = xOff + n
        ds = tS - self._tB0
        if self._booting:
            if not self._hasMid and ds >= 0.5 * self._bootS:
                self._xMid[0:n] = x[xOff:end]
                self._tMid = tS
                self._hasMid = True
            if ds >= self._bootS and self._hasMid:
                if self._zeroMode:
                    self.y[0:n] = [0.0] * n
                    self.v[0:n] = [0.0] * n
                else:
                    dt1 = max(self._tMid - self._tB0, 1e-4)
                    dt2 = max(tS - self._tMid, 1e-4)
                    inv1 = 1.0 / dt1
                    inv2 = 1.0 / dt2
                    ext_scale = (0.5 * dt2) / max(0.5 * (dt1 + dt2), 1e-4)
                    x_b0 = self._xB0
                    x_mid = self._xMid
                    y = self.y
                    v = self.v
                    lag = self._lag
                    for c in range(n):
                        xc = x[xOff + c]
                        xm = x_mid[c]
                        vm1 = (xm - x_b0[c]) * inv1
                        vm2 = (xc - xm) * inv2
                        ve = vm2 + (vm2 - vm1) * ext_scale
                        y[c] = xc - lag * ve
                        v[c] = ve
                self.aOut[0:n] = [0.0] * n
                self._booting = False
                self._xPrev[0:n] = x[xOff:end]
                return
            if self._zeroMode:
                self._xPrev[0:n] = x[xOff:end]
                return

        dt_c = _clamp(dtS, 1e-6, GAP_RESET_S)
        wn = self._wn
        wn2 = self._wn2
        wn_dt = wn * dt_c
        ex = math.exp(-wn_dt)
        c_ee = ex * (1.0 + wn_dt)
        c_ev = ex * dt_c
        c_ve = ex * (-wn2 * dt_c)
        c_vv = ex * (1.0 - wn_dt)
        two_wn = 2.0 * wn

        x_prev = self._xPrev
        y = self.y
        v = self.v
        a_out = self.aOut
        thresh = DENORMAL_FLUSH_THRESH
        for c in range(n):
            xn = x[xOff + c]
            u = 0.5 * (x_prev[c] + xn)
            x_prev[c] = xn
            e = y[c] - u
            vc = v[c]
            yn = u + c_ee * e + c_ev * vc
            if abs(yn) < thresh:
                yn = 0.0
            vn = c_ve * e + c_vv * vc
            if abs(vn) < thresh:
                vn = 0.0
            y[c] = yn
            v[c] = vn
            ao = wn2 * (u - yn) - two_wn * vn
            a_out[c] = 0.0 if abs(ao) < thresh else ao


class Svf4Bank:
    """Zero-alloc variable-dt 4th-order SVF bank with bumpless secant span-boot init."""

    __slots__ = (
        "_nCh",
        "_bootS",
        "_zeroMode",
        "_wn",
        "_wn2",
        "_lag1",
        "_xPrev",
        "_xB0",
        "_xMid",
        "_y1",
        "_v1",
        "y2",
        "v2",
        "a2Out",
        "_tB0",
        "_tMid",
        "_hasMid",
        "_booting",
    )

    def __init__(self, nCh: int, fcHz: float, bootS: float, zeroMode: bool) -> None:
        self._nCh: int = int(nCh)
        self._bootS: float = float(bootS)
        self._zeroMode: bool = bool(zeroMode)
        wn = 2.0 * math.pi * float(fcHz)
        self._wn: float = wn
        self._wn2: float = wn * wn
        self._lag1: float = 2.0 / wn

        n = self._nCh
        self._xPrev: list[float] = [0.0] * n
        self._xB0: list[float] = [0.0] * n
        self._xMid: list[float] = [0.0] * n
        self._y1: list[float] = [0.0] * n
        self._v1: list[float] = [0.0] * n
        self.y2: list[float] = [0.0] * n
        self.v2: list[float] = [0.0] * n
        self.a2Out: list[float] = [0.0] * n

        self._tB0: float = 0.0
        self._tMid: float = 0.0
        self._hasMid: bool = False
        self._booting: bool = True

    def resetSpan(self, x: list[float], xOff: int, tS: float) -> None:
        n = self._nCh
        end = xOff + n
        self._xPrev[0:n] = x[xOff:end]
        self._xB0[0:n] = x[xOff:end]
        if self._zeroMode:
            self._y1[0:n] = [0.0] * n
            self.y2[0:n] = [0.0] * n
        else:
            self._y1[0:n] = x[xOff:end]
            self.y2[0:n] = x[xOff:end]
        self._v1[0:n] = [0.0] * n
        self.v2[0:n] = [0.0] * n
        self.a2Out[0:n] = [0.0] * n
        self._tB0 = tS
        self._tMid = tS
        self._hasMid = False
        self._booting = True

    def step(self, x: list[float], xOff: int, tS: float, dtS: float) -> None:
        n = self._nCh
        end = xOff + n
        ds = tS - self._tB0
        if self._booting:
            if not self._hasMid and ds >= 0.5 * self._bootS:
                self._xMid[0:n] = x[xOff:end]
                self._tMid = tS
                self._hasMid = True
            if ds >= self._bootS and self._hasMid:
                if self._zeroMode:
                    self._y1[0:n] = [0.0] * n
                    self._v1[0:n] = [0.0] * n
                    self.y2[0:n] = [0.0] * n
                    self.v2[0:n] = [0.0] * n
                else:
                    dt1 = max(self._tMid - self._tB0, 1e-4)
                    dt2 = max(tS - self._tMid, 1e-4)
                    inv1 = 1.0 / dt1
                    inv2 = 1.0 / dt2
                    ext_scale = (0.5 * dt2) / max(0.5 * (dt1 + dt2), 1e-4)
                    x_b0 = self._xB0
                    x_mid = self._xMid
                    y1 = self._y1
                    v1 = self._v1
                    y2 = self.y2
                    v2 = self.v2
                    lag1 = self._lag1
                    two_lag1 = 2.0 * lag1
                    for c in range(n):
                        xc = x[xOff + c]
                        xm = x_mid[c]
                        vm1 = (xm - x_b0[c]) * inv1
                        vm2 = (xc - xm) * inv2
                        ve = vm2 + (vm2 - vm1) * ext_scale
                        y1[c] = xc - lag1 * ve
                        v1[c] = ve
                        y2[c] = xc - two_lag1 * ve
                        v2[c] = ve
                self.a2Out[0:n] = [0.0] * n
                self._booting = False
                self._xPrev[0:n] = x[xOff:end]
                return
            if self._zeroMode:
                self._xPrev[0:n] = x[xOff:end]
                return

        dt_c = _clamp(dtS, 1e-6, GAP_RESET_S)
        wn = self._wn
        wn2 = self._wn2
        wn_dt = wn * dt_c
        ex = math.exp(-wn_dt)
        c_ee = ex * (1.0 + wn_dt)
        c_ev = ex * dt_c
        c_ve = ex * (-wn2 * dt_c)
        c_vv = ex * (1.0 - wn_dt)
        two_wn = 2.0 * wn

        x_prev = self._xPrev
        y1 = self._y1
        v1 = self._v1
        y2 = self.y2
        v2 = self.v2
        a2_out = self.a2Out
        thresh = DENORMAL_FLUSH_THRESH
        for c in range(n):
            xn = x[xOff + c]
            u1 = 0.5 * (x_prev[c] + xn)
            x_prev[c] = xn

            y1p = y1[c]
            e1 = y1p - u1
            v1c = v1[c]
            y1n = u1 + c_ee * e1 + c_ev * v1c
            if abs(y1n) < thresh:
                y1n = 0.0
            v1n = c_ve * e1 + c_vv * v1c
            v1[c] = 0.0 if abs(v1n) < thresh else v1n
            y1[c] = y1n

            u2 = 0.5 * (y1p + y1n)
            e2 = y2[c] - u2
            v2c = v2[c]
            y2n = u2 + c_ee * e2 + c_ev * v2c
            if abs(y2n) < thresh:
                y2n = 0.0
            v2n = c_ve * e2 + c_vv * v2c
            if abs(v2n) < thresh:
                v2n = 0.0
            y2[c] = y2n
            v2[c] = v2n
            a2 = wn2 * (y1n - y2n) - two_wn * v2n
            a2_out[c] = 0.0 if abs(a2) < thresh else a2


class Lp1Bank:
    """Zero-alloc first-order causal LP1 tracking input directly during span boot."""

    __slots__ = ("_nCh", "_tauS", "_bootS", "_xPrev", "y", "_tStart")

    def __init__(self, nCh: int, tauS: float, bootS: float) -> None:
        self._nCh: int = int(nCh)
        self._tauS: float = float(tauS)
        self._bootS: float = float(bootS)
        self._xPrev: list[float] = [0.0] * self._nCh
        self.y: list[float] = [0.0] * self._nCh
        self._tStart: float = 0.0

    def resetSpan(self, x: list[float], xOff: int, tS: float) -> None:
        n = self._nCh
        end = xOff + n
        self._xPrev[0:n] = x[xOff:end]
        self.y[0:n] = x[xOff:end]
        self._tStart = tS

    def step(self, x: list[float], xOff: int, tS: float, dtS: float) -> None:
        n = self._nCh
        end = xOff + n
        if (tS - self._tStart) <= self._bootS:
            self.y[0:n] = x[xOff:end]
            self._xPrev[0:n] = x[xOff:end]
            return
        dt_c = _clamp(dtS, 1e-6, GAP_RESET_S)
        al = 1.0 - math.exp(-dt_c / max(self._tauS, 1e-4))
        x_prev = self._xPrev
        y = self.y
        thresh = DENORMAL_FLUSH_THRESH
        for c in range(n):
            xn = x[xOff + c]
            mid = 0.5 * (x_prev[c] + xn)
            x_prev[c] = xn
            yn = y[c] + al * (mid - y[c])
            y[c] = 0.0 if abs(yn) < thresh else yn


class LeakyIntBank:
    """Zero-alloc causal leaky velocity integrator holding 0 during span boot."""

    __slots__ = ("_nCh", "_tauS", "_bootS", "_xPrev", "y", "_tStart")

    def __init__(self, nCh: int, tauS: float, bootS: float) -> None:
        self._nCh: int = int(nCh)
        self._tauS: float = float(tauS)
        self._bootS: float = float(bootS)
        self._xPrev: list[float] = [0.0] * self._nCh
        self.y: list[float] = [0.0] * self._nCh
        self._tStart: float = 0.0

    def resetSpan(self, x: list[float], xOff: int, tS: float) -> None:
        n = self._nCh
        self._xPrev[0:n] = x[xOff : xOff + n]
        self.y[0:n] = [0.0] * n
        self._tStart = tS

    def step(self, x: list[float], xOff: int, tS: float, dtS: float) -> None:
        n = self._nCh
        if (tS - self._tStart) <= self._bootS:
            self.y[0:n] = [0.0] * n
            self._xPrev[0:n] = x[xOff : xOff + n]
            return
        dt_c = _clamp(dtS, 1e-6, GAP_RESET_S)
        tau = self._tauS
        dec = math.exp(-dt_c / tau)
        gain = (-math.expm1(-dt_c / tau)) * tau
        x_prev = self._xPrev
        y = self.y
        thresh = DENORMAL_FLUSH_THRESH
        for c in range(n):
            xn = x[xOff + c]
            mid = 0.5 * (x_prev[c] + xn)
            x_prev[c] = xn
            yn = dec * y[c] + gain * mid
            y[c] = 0.0 if abs(yn) < thresh else yn


class SlidingMaxBank:
    """Zero-alloc causal sliding-window maximum deque bank with fixed circular rings."""

    __slots__ = ("_nCh", "_holdS", "_cap", "_mask", "_ringT", "_ringV", "_head", "_tail", "_count", "out")

    def __init__(self, nCh: int, holdS: float, cap: int = 512) -> None:
        self._nCh: int = int(nCh)
        self._holdS: float = float(holdS)
        self._cap: int = int(cap)
        self._mask: int = self._cap - 1
        total = self._nCh * self._cap
        self._ringT: list[float] = [0.0] * total
        self._ringV: list[float] = [0.0] * total
        self._head: list[int] = [0] * self._nCh
        self._tail: list[int] = [0] * self._nCh
        self._count: list[int] = [0] * self._nCh
        self.out: list[float] = [0.0] * self._nCh

    def clearAll(self) -> None:
        n = self._nCh
        self._head[0:n] = [0] * n
        self._tail[0:n] = [0] * n
        self._count[0:n] = [0] * n
        self.out[0:n] = [0.0] * n

    def push(self, ch: int, tS: float, v: float) -> float:
        cap = self._cap
        mask = self._mask
        base = ch * cap
        h = self._head[ch]
        tl = self._tail[ch]
        cnt = self._count[ch]
        ring_t = self._ringT
        ring_v = self._ringV

        while cnt > 0:
            last_idx = (tl - 1) & mask
            if ring_v[base + last_idx] <= v:
                tl = last_idx
                cnt -= 1
            else:
                break
        if cnt == cap:
            h = (h + 1) & mask
            cnt -= 1
        ring_t[base + tl] = tS
        ring_v[base + tl] = v
        tl = (tl + 1) & mask
        cnt += 1

        cut = tS - self._holdS
        while cnt > 0 and ring_t[base + h] < cut:
            h = (h + 1) & mask
            cnt -= 1

        self._head[ch] = h
        self._tail[ch] = tl
        self._count[ch] = cnt
        res = ring_v[base + h] if cnt > 0 else v
        self.out[ch] = res
        return res


class PeakHoldBank:
    """Zero-alloc causal exponential peak-hold envelope bank."""

    __slots__ = ("_nCh", "_tauDecS", "cur")

    def __init__(self, nCh: int, tauDecS: float) -> None:
        self._nCh: int = int(nCh)
        self._tauDecS: float = float(tauDecS)
        self.cur: list[float] = [0.0] * self._nCh

    def resetTo(self, x: list[float]) -> None:
        n = self._nCh
        self.cur[0:n] = x[0:n]

    def step(self, x: list[float], dtS: float) -> None:
        n = self._nCh
        cur = self.cur
        if dtS >= 0.14:
            cur[0:n] = x[0:n]
            return
        dt_c = _clamp(dtS, 1e-4, 0.15)
        dec = math.exp(-dt_c / max(self._tauDecS, 1e-4))
        thresh = DENORMAL_FLUSH_THRESH
        for c in range(n):
            v = x[c]
            d = cur[c] * dec
            mv = v if v >= d else d
            cur[c] = 0.0 if abs(mv) < thresh else mv


# ---------------------------------------------------------------------------
# HighDisturbanceTrackerFilter (1-to-1 mirror of HighDisturbanceTrackerFilter.kt)
# ---------------------------------------------------------------------------


class HighDisturbanceTrackerFilter:
    """Strictly causal 0 ms-lag dual-band multi-body SO(3) DOB-KF disturbance filter."""

    NUM_NODES: int = NUM_NODES
    NUM_KIN_EDGES: int = NUM_KIN_EDGES
    NUM_VEL_EDGES: int = NUM_VEL_EDGES
    DENORMAL_FLUSH_THRESH: float = DENORMAL_FLUSH_THRESH
    DEFAULT_POSE_DISAGREEMENT_GUARD_ENABLED: bool = DEFAULT_POSE_DISAGREEMENT_GUARD_ENABLED

    Crit2Bank = Crit2Bank
    Svf4Bank = Svf4Bank
    Lp1Bank = Lp1Bank
    LeakyIntBank = LeakyIntBank
    SlidingMaxBank = SlidingMaxBank
    PeakHoldBank = PeakHoldBank

    def __init__(self, enabled: bool = True) -> None:
        self._enabled: bool = bool(enabled)
        self._pausedForCalibration: bool = False
        self._isActive: bool = False
        self._latestMinW: float = 1.0
        self._latestDampedCount: int = 0
        self._latestDampedSlot: int = -1

        # Per-tick timing, topology, and reset state
        self._lastUpdateNs: int = 0
        self._clockS: float = 0.0
        self._filtersInitialized: bool = False
        self._pendingRcReset: bool = False
        self._hasResetCounter: bool = False
        self._lastResetCounter: int = 0

        self._lastHasSeparateWaist: bool = True
        self._hasSeparateWaist: bool = True
        self._hasLeftArm: bool = True
        self._hasRightArm: bool = True

        # Body proportions (meters)
        self._headShift: float = DEF_HEAD_SHIFT
        self._neckLen: float = DEF_NECK_LEN
        self._ucLen: float = DEF_UCH_LEN
        self._chLen: float = DEF_CH_LEN
        self._waLen: float = DEF_WA_LEN
        self._hiLen: float = DEF_HI_LEN
        self._hipsWidth: float = DEF_HIPS_W
        self._shWidth: float = DEF_SH_W
        self._shDist: float = DEF_SH_DIST
        self._ulLen: float = DEF_UL_LEN
        self._llLen: float = DEF_LL_LEN
        self._uaLen: float = DEF_UA_LEN

        # Strap lever arms & precomputed per-node directional incident table (zero alloc)
        self._uEdge: list[float] = [0.0] * (NUM_KIN_EDGES * 6)
        self._u6Tmp: list[float] = [0.0] * 6
        self._uChTop: list[float] = [0.0] * 3
        self._nodeIncCount: list[int] = [0] * NUM_NODES
        self._nodeIncEdge: list[int] = [0] * (NUM_NODES * 4)
        self._nodeIncNb: list[int] = [0] * (NUM_NODES * 4)
        self._nodeIncUHat: list[float] = [0.0] * (NUM_NODES * 4 * 3)

        # Current and previous frame inputs
        self._curPh: list[float] = [0.0] * 3
        self._prevPhY: float = 0.0
        self._curRh: list[float] = [0.0] * 9
        self._curRNk: list[float] = [0.0] * 9
        self._curPc7: list[float] = [0.0] * 3
        self._curAw: list[float] = [0.0] * (NUM_NODES * 3)
        self._curRmeas: list[float] = [0.0] * (NUM_NODES * 9)
        self._prevRmeas: list[float] = [0.0] * (NUM_NODES * 9)
        self._curFresh: list[bool] = [False] * NUM_NODES
        self._curAgeMs: list[float] = [0.0] * NUM_NODES
        self._curSoftAgeLimitMs: list[float] = [MAX_PACKET_AGE_MS] * NUM_NODES
        self._curOptical: list[bool] = [False] * NUM_NODES
        self._curAccelUntrusted: list[bool] = [False] * NUM_NODES
        self._slotHasDisplayOffset: list[bool] = [False] * NUM_NODES
        self._curDispQx: list[float] = [0.0] * NUM_NODES
        self._curDispQy: list[float] = [0.0] * NUM_NODES
        self._curDispQz: list[float] = [0.0] * NUM_NODES
        self._curDispQw: list[float] = [1.0] * NUM_NODES
        self._curHmdFresh: bool = True

        # Post-stale / reset mute state
        self._lastBadTime: list[float] = [-1e9] * NUM_NODES
        self._lastResetTime: float = 0.0
        self._okMute: list[bool] = [False] * NUM_NODES
        self._okEdges: list[bool] = [False] * NUM_VEL_EDGES

        # Dual-band + SVF4 causal filter banks (allocated once)
        self._fastAw = Crit2Bank(NUM_NODES * 3, 14.0, 0.05, zeroMode=True)
        self._fastVi = LeakyIntBank(NUM_NODES * 3, 0.060, 0.14)
        self._fastR = Crit2Bank(NUM_NODES * 9, 14.0, 0.05, zeroMode=False)
        self._fastDrLp = Lp1Bank(NUM_NODES * 9, 0.060, 0.14)
        self._fastC7 = Crit2Bank(3, 14.0, 0.05, zeroMode=False)
        self._fastVc7Lp = Lp1Bank(3, 0.060, 0.14)
        self._fastMax = SlidingMaxBank(20, 0.140)
        self._prevFastVc7: list[float] = [0.0] * 3

        self._medAw = Crit2Bank(NUM_NODES * 3, 8.0, 0.05, zeroMode=True)
        self._medVi = LeakyIntBank(NUM_NODES * 3, 0.300, 0.14)
        self._medR = Crit2Bank(NUM_NODES * 9, 8.0, 0.05, zeroMode=False)
        self._medDrLp = Lp1Bank(NUM_NODES * 9, 0.300, 0.14)
        self._medC7 = Crit2Bank(3, 8.0, 0.05, zeroMode=False)
        self._medVc7Lp = Lp1Bank(3, 0.300, 0.14)
        self._medMax = SlidingMaxBank(20, 0.300)
        self._prevMedVc7: list[float] = [0.0] * 3

        self._svfAw = Svf4Bank(NUM_NODES * 3, 3.0, 0.05, zeroMode=True)
        self._svfR = Svf4Bank(NUM_NODES * 9, 3.0, 0.05, zeroMode=False)
        self._svfC7 = Svf4Bank(3, 3.0, 0.05, zeroMode=False)
        self._svfMax = SlidingMaxBank(10, 0.140)

        # Angular velocity & oscillator filters
        self._om14: list[float] = [0.0] * (NUM_NODES * 3)
        self._omCleanLp = Lp1Bank(NUM_NODES * 3, 0.035, 0.06)
        self._omLfCrit2 = Crit2Bank(NUM_NODES * 3, 2.2, 0.06, zeroMode=False)
        self._arc14Norm: list[float] = [0.0] * NUM_NODES
        self._arc14Lp = Lp1Bank(NUM_NODES, 0.140, 0.06)
        self._net14Lp = Lp1Bank(NUM_NODES * 3, 0.140, 0.06)

        # Lying & jump gates
        self._pLyingLp = Lp1Bank(1, 0.20, 0.05)
        self._pLyingBuf: list[float] = [0.0]
        self._aNormBuf: list[float] = [0.0] * NUM_NODES
        self._aLpBank = Lp1Bank(NUM_NODES, 0.08, 0.05)
        self._vyRawBuf: list[float] = [0.0]
        self._vyLpBank = Lp1Bank(1, 0.08, 0.05)
        self._pJumpRaw: list[float] = [0.0] * NUM_NODES
        self._svfRaw: list[float] = [0.0] * NUM_NODES
        self._pJumpPeak = PeakHoldBank(NUM_NODES, 0.35)
        self._svfHoldPeak = PeakHoldBank(NUM_NODES, 1.20)

        # Edge residuals, star-graph blame, directional weights, & gates
        self._fastDrHp: list[float] = [0.0] * (NUM_NODES * 9)
        self._medDrHp: list[float] = [0.0] * (NUM_NODES * 9)
        self._fastVc7Hp: list[float] = [0.0] * 3
        self._medVc7Hp: list[float] = [0.0] * 3

        self._etaFast: list[float] = [0.0] * NUM_VEL_EDGES
        self._shFast: list[float] = [0.0] * NUM_VEL_EDGES
        self._rmomFast: list[float] = [0.0] * (NUM_VEL_EDGES * 3)
        self._dminFast: list[float] = [0.0] * NUM_VEL_EDGES

        self._etaMed: list[float] = [0.0] * NUM_VEL_EDGES
        self._shMed: list[float] = [0.0] * NUM_VEL_EDGES
        self._omScratchW7: list[float] = [1.0] * NUM_OM_SLOTS
        self._omScratchY7: list[float] = [0.0] * NUM_OM_SLOTS
        self._rmomMed: list[float] = [0.0] * (NUM_VEL_EDGES * 3)
        self._dminMed: list[float] = [0.0] * NUM_VEL_EDGES

        self._etaAcc: list[float] = [0.0] * NUM_VEL_EDGES

        self._sFast: list[float] = [0.0] * NUM_NODES
        self._sMed: list[float] = [0.0] * NUM_NODES
        self._sAcc: list[float] = [0.0] * NUM_NODES
        self._cMed: list[float] = [0.0] * NUM_NODES
        self._dFastN: list[float] = [0.0] * NUM_NODES
        self._dMedN: list[float] = [0.0] * NUM_NODES
        self._dAccN: list[float] = [0.0] * NUM_NODES
        self._uWaistSpin: list[float] = [0.0]
        self._axisMult: list[float] = [0.0] * (NUM_NODES * 3)
        self._uAxis: list[float] = [0.0] * (NUM_NODES * 3)
        self._pJump: list[float] = [0.0] * NUM_NODES
        self._oscRatio: list[float] = [0.0] * NUM_NODES
        self._pLying: float = 0.0
        self._tauScaleLie: float = 1.0

        # DOB-KF per-node state
        self._rTrue: list[float] = [0.0] * (NUM_NODES * 9)
        self._omTrue: list[float] = [0.0] * (NUM_NODES * 3)
        self._phiHold: list[float] = [0.0] * (NUM_NODES * 3)
        self._phiOsc: list[float] = [0.0] * (NUM_NODES * 3)
        self._vOsc: list[float] = [0.0] * (NUM_NODES * 3)
        self._phiLp: list[float] = [0.0] * (NUM_NODES * 3)
        self._p11: list[float] = [P1_MIN] * (NUM_NODES * 3)
        self._p12: list[float] = [0.0] * (NUM_NODES * 3)
        self._p22: list[float] = [0.0] * (NUM_NODES * 3)
        self._rhoOsc: list[float] = [0.0] * (NUM_NODES * 3)
        self._rhoHold: list[float] = [0.0] * (NUM_NODES * 3)
        self._wStPrev: list[float] = [1.0] * (NUM_NODES * 3)
        self._inDz: list[bool] = [True] * NUM_NODES

        # DOB-KF per-tick Schur & prediction workspaces
        self._qOscNode: list[float] = [0.0] * (NUM_NODES * 3)
        self._qHoldNode: list[float] = [0.0] * (NUM_NODES * 3)
        self._sNode: list[float] = [0.0] * NUM_NODES
        self._nodeQDistActive: list[bool] = [False] * NUM_NODES
        self._rTruePred: list[float] = [0.0] * (NUM_NODES * 9)
        self._rTgtArr: list[float] = [0.0] * (NUM_NODES * 9)
        self._phiOscPred: list[float] = [0.0] * (NUM_NODES * 3)
        self._vOscPred: list[float] = [0.0] * (NUM_NODES * 3)
        self._phiHoldPred: list[float] = [0.0] * (NUM_NODES * 3)
        self._p11M: list[float] = [0.0] * (NUM_NODES * 3)
        self._p12M: list[float] = [0.0] * (NUM_NODES * 3)
        self._p22M: list[float] = [0.0] * (NUM_NODES * 3)
        self._kTrueArr: list[float] = [0.0] * (NUM_NODES * 3)
        self._schurA: list[float] = [0.0] * (NUM_NODES * 9)
        self._schurB: list[float] = [0.0] * (NUM_NODES * 3)
        self._schurZMsg: list[float] = [0.0] * (NUM_NODES * 3)
        self._schurMMsg: list[float] = [0.0] * (NUM_NODES * 9)
        self._schurXSol: list[float] = [0.0] * (NUM_NODES * 3)
        self._wSumNode: list[float] = [0.0] * NUM_NODES
        self._edgeWEff: list[float] = [0.0] * NUM_NODES

        # Output state (matrices + unit quaternions)
        self._curW: list[float] = [1.0] * NUM_NODES
        self._rEst: list[float] = [0.0] * (NUM_NODES * 9)
        self._qMeasX: list[float] = [0.0] * NUM_NODES
        self._qMeasY: list[float] = [0.0] * NUM_NODES
        self._qMeasZ: list[float] = [0.0] * NUM_NODES
        self._qMeasW: list[float] = [1.0] * NUM_NODES
        self._qEstX: list[float] = [0.0] * NUM_NODES
        self._qEstY: list[float] = [0.0] * NUM_NODES
        self._qEstZ: list[float] = [0.0] * NUM_NODES
        self._qEstW: list[float] = [1.0] * NUM_NODES
        self._slotDamped: list[bool] = [False] * NUM_NODES

        # Scratch buffers (zero alloc)
        self._wmV: list[float] = [0.0] * 5
        self._wmW: list[float] = [0.0] * 5
        self._tmpM3A: list[float] = [0.0] * 9
        self._tmpM3B: list[float] = [0.0] * 9
        self._tmpM3C: list[float] = [0.0] * 9
        self._tmpLam: list[float] = [0.0] * 9
        self._tmpV3A: list[float] = [0.0] * 3
        self._tmpV3B: list[float] = [0.0] * 3
        self._tmpQ4A: list[float] = [0.0] * 4
        self._tmpQ4B: list[float] = [0.0] * 4

        self._incTableInitialized: bool = False
        self._incTableSepWaist: bool = False

        self.reset()

    # --- Properties mirroring Kotlin @Volatile fields ---

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        v = bool(value)
        if self._enabled != v:
            self._enabled = v
            if not v:
                self.reset()

    @property
    def pausedForCalibration(self) -> bool:
        return self._pausedForCalibration

    @pausedForCalibration.setter
    def pausedForCalibration(self, value: bool) -> None:
        v = bool(value)
        if self._pausedForCalibration != v:
            self._pausedForCalibration = v
            if v:
                self.reset()

    @property
    def isActive(self) -> bool:
        return self._isActive

    @property
    def latestMinW(self) -> float:
        return self._latestMinW

    @property
    def latestDampedCount(self) -> int:
        return self._latestDampedCount

    @property
    def latestDampedSlot(self) -> int:
        return self._latestDampedSlot

    # --- Lifecycle & reset ---

    def reset(self) -> None:
        self._lastUpdateNs = 0
        self._hasResetCounter = False
        self._lastResetCounter = 0
        self._pendingRcReset = False
        self._incTableInitialized = False
        self._reset_continuous_state()

    def clearDampedState(self) -> None:
        """Immediately drops active hold/damping overrides across all slots."""
        self._reset_dob_kf_state()
        for k in range(NUM_NODES):
            self._curW[k] = 1.0
            self._slotDamped[k] = False
            self._qEstX[k] = self._qMeasX[k]
            self._qEstY[k] = self._qMeasY[k]
            self._qEstZ[k] = self._qMeasZ[k]
            self._qEstW[k] = self._qMeasW[k]
            m_off = k * 9
            self._rEst[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
            self._rTrue[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
        self._isActive = False
        self._latestMinW = 1.0
        self._latestDampedCount = 0
        self._latestDampedSlot = -1

    def onYawOrRecenterReset(self) -> None:
        self.clearDampedState()
        if self._filtersInitialized:
            self._pendingRcReset = True
        else:
            self.reset()

    def clearSlotState(self, slot: int) -> None:
        """Clears disturbance damping, CUSUM, and mute state for a single tracker slot."""
        if slot < 0 or slot >= NUM_NODES:
            return
        o = slot * 3
        m_off = slot * 9
        for a in range(3):
            idx = o + a
            self._omTrue[idx] = 0.0
            self._phiHold[idx] = 0.0
            self._phiOsc[idx] = 0.0
            self._vOsc[idx] = 0.0
            self._phiLp[idx] = 0.0
            self._p11[idx] = P1_MIN
            self._p12[idx] = 0.0
            self._p22[idx] = 0.0
            self._rhoOsc[idx] = 0.0
            self._rhoHold[idx] = 0.0
            self._wStPrev[idx] = 1.0
            self._uAxis[idx] = 0.0
        self._inDz[slot] = True
        self._curW[slot] = 1.0
        self._slotDamped[slot] = False
        self._nodeQDistActive[slot] = False
        self._sFast[slot] = 0.0
        self._sMed[slot] = 0.0
        self._sAcc[slot] = 0.0
        self._cMed[slot] = 0.0
        self._dFastN[slot] = 0.0
        self._dMedN[slot] = 0.0
        self._dAccN[slot] = 0.0
        self._pJump[slot] = 0.0
        self._oscRatio[slot] = 0.0
        self._qEstX[slot] = self._qMeasX[slot]
        self._qEstY[slot] = self._qMeasY[slot]
        self._qEstZ[slot] = self._qMeasZ[slot]
        self._qEstW[slot] = self._qMeasW[slot]
        self._rEst[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
        self._rTrue[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
        self._lastBadTime[slot] = self._clockS
        self._okMute[slot] = False

        min_w = 1.0
        damped_cnt = 0
        worst_slot = -1
        max_phi = -1.0
        for k in range(NUM_NODES):
            if self._curW[k] < min_w:
                min_w = self._curW[k]
            if self._slotDamped[k]:
                damped_cnt += 1
                ko = k * 3
                p_norm = _norm3(self._phiHold, ko) + _norm3(self._phiOsc, ko)
                if p_norm > max_phi:
                    max_phi = p_norm
                    worst_slot = k
        self._latestMinW = min_w
        self._latestDampedCount = damped_cnt
        self._latestDampedSlot = worst_slot if damped_cnt > 0 else -1

    def _reset_continuous_state(self) -> None:
        self._filtersInitialized = False
        self._pendingRcReset = False
        self._lastResetTime = self._clockS
        for k in range(NUM_NODES):
            self._lastBadTime[k] = -1e9
            self._okMute[k] = False
            self._curSoftAgeLimitMs[k] = MAX_PACKET_AGE_MS
            self._curOptical[k] = False
            self._curAccelUntrusted[k] = False
            self._slotHasDisplayOffset[k] = False
            self._sFast[k] = 0.0
            self._sMed[k] = 0.0
            self._sAcc[k] = 0.0
            self._cMed[k] = 0.0
            self._dFastN[k] = 0.0
            self._dMedN[k] = 0.0
            self._dAccN[k] = 0.0
            self._pJump[k] = 0.0
            self._oscRatio[k] = 0.0
            self._curW[k] = 1.0
            self._slotDamped[k] = False
            self._qMeasX[k] = 0.0
            self._qMeasY[k] = 0.0
            self._qMeasZ[k] = 0.0
            self._qMeasW[k] = 1.0
            self._qEstX[k] = 0.0
            self._qEstY[k] = 0.0
            self._qEstZ[k] = 0.0
            self._qEstW[k] = 1.0
            m_off = k * 9
            _set_identity_mat3(self._rEst, m_off)
            _set_identity_mat3(self._rTrue, m_off)
            _set_identity_mat3(self._curRmeas, m_off)
            _set_identity_mat3(self._prevRmeas, m_off)
        for e in range(NUM_VEL_EDGES):
            self._okEdges[e] = False
        self._prevPhY = 0.0
        self._prevFastVc7[0] = 0.0
        self._prevFastVc7[1] = 0.0
        self._prevFastVc7[2] = 0.0
        self._prevMedVc7[0] = 0.0
        self._prevMedVc7[1] = 0.0
        self._prevMedVc7[2] = 0.0
        self._fastMax.clearAll()
        self._medMax.clearAll()
        self._svfMax.clearAll()
        for i in range(NUM_NODES * 3):
            self._uAxis[i] = 0.0
        self._pLying = 0.0
        self._tauScaleLie = 1.0

        self._reset_dob_kf_state()

        self._isActive = False
        self._latestMinW = 1.0
        self._latestDampedCount = 0
        self._latestDampedSlot = -1

    def _reset_dob_kf_state(self) -> None:
        for i in range(NUM_NODES * 3):
            self._omTrue[i] = 0.0
            self._phiHold[i] = 0.0
            self._phiOsc[i] = 0.0
            self._vOsc[i] = 0.0
            self._phiLp[i] = 0.0
            self._p11[i] = P1_MIN
            self._p12[i] = 0.0
            self._p22[i] = 0.0
            self._rhoOsc[i] = 0.0
            self._rhoHold[i] = 0.0
            self._wStPrev[i] = 1.0
        for k in range(NUM_NODES):
            self._inDz[k] = True

    # --- Telemetry & snapshot getters ---

    def isSlotDamped(self, slot: int) -> bool:
        return (
            self._enabled
            and not self._pausedForCalibration
            and 0 <= slot < NUM_NODES
            and self._slotDamped[slot]
        )

    def getSlotWeight(self, slot: int) -> float:
        return self._curW[slot] if 0 <= slot < NUM_NODES else 1.0

    def copyWeights(self, dst9: Any) -> None:
        length = min(NUM_NODES, len(dst9))
        for k in range(length):
            dst9[k] = self._curW[k]

    def copyDNodes(self, dst9: Any) -> None:
        length = min(NUM_NODES, len(dst9))
        for k in range(length):
            df = self._dFastN[k]
            dm = self._dMedN[k]
            dst9[k] = df if df >= dm else dm

    def copyRAccs(self, dst9: Any) -> None:
        length = min(NUM_NODES, len(dst9))
        for k in range(length):
            dst9[k] = self._sAcc[k]

    def getLyingProb(self) -> float:
        return self._pLying if (self._enabled and not self._pausedForCalibration) else 0.0

    def isSlotDisturbed(self, slot: int) -> bool:
        return (
            self._enabled
            and not self._pausedForCalibration
            and 0 <= slot < NUM_NODES
            and (
                self._slotDamped[slot]
                or self._nodeQDistActive[slot]
                or self._curW[slot] < 0.85
                or max(self._dFastN[slot], self._dMedN[slot]) > 1.0
            )
        )

    def getSlotDisturbanceScore(self, slot: int) -> float:
        if self._enabled and not self._pausedForCalibration and 0 <= slot < NUM_NODES:
            df = self._dFastN[slot]
            dm = self._dMedN[slot]
            return df if df >= dm else dm
        return 0.0

    def copyDisturbanceScores(self, dst9: Any) -> None:
        length = min(NUM_NODES, len(dst9))
        if not self._enabled or self._pausedForCalibration:
            for k in range(length):
                dst9[k] = 0.0
            return
        for k in range(length):
            df = self._dFastN[k]
            dm = self._dMedN[k]
            dst9[k] = df if df >= dm else dm

    @staticmethod
    def _live_tracker(t: Optional[Tracker]) -> Optional[Tracker]:
        return t if (t is not None and t.status.sendData) else None

    def getEffectiveSlotQuat(self, slot: int) -> Quaternion:
        if slot < 0 or slot >= NUM_NODES:
            return Quaternion.IDENTITY
        if not self._slotHasDisplayOffset[slot]:
            return Quaternion(
                self._qEstW[slot],
                self._qEstX[slot],
                self._qEstY[slot],
                self._qEstZ[slot],
            ).unit()
        ew = self._qEstW[slot]
        ex = self._qEstX[slot]
        ey = self._qEstY[slot]
        ez = self._qEstZ[slot]
        en2 = ew * ew + ex * ex + ey * ey + ez * ez
        if en2 > 1e-24:
            inv_e = 1.0 / math.sqrt(en2)
            ew *= inv_e
            ex *= inv_e
            ey *= inv_e
            ez *= inv_e
        else:
            ew = 1.0
            ex = 0.0
            ey = 0.0
            ez = 0.0
        # Apply pure disturbance residual qDelta = qEst * qMeas^-1 onto filtered qDisplay
        mw = self._qMeasW[slot]
        mx = -self._qMeasX[slot]
        my = -self._qMeasY[slot]
        mz = -self._qMeasZ[slot]
        dw = ew * mw - ex * mx - ey * my - ez * mz
        dx = ew * mx + ex * mw + ey * mz - ez * my
        dy = ew * my - ex * mz + ey * mw + ez * mx
        dz = ew * mz + ex * my - ey * mx + ez * mw
        fw = self._curDispQw[slot]
        fx = self._curDispQx[slot]
        fy = self._curDispQy[slot]
        fz = self._curDispQz[slot]
        ow = dw * fw - dx * fx - dy * fy - dz * fz
        ox = dw * fx + dx * fw + dy * fz - dz * fy
        oy = dw * fy - dx * fz + dy * fw + dz * fx
        oz = dw * fz + dx * fy - dy * fx + dz * fw
        on2 = ow * ow + ox * ox + oy * oy + oz * oz
        if on2 > 1e-24:
            inv_o = 1.0 / math.sqrt(on2)
            if ow * fw + ox * fx + oy * fy + oz * fz < 0.0:
                inv_o = -inv_o
            return Quaternion(ow * inv_o, ox * inv_o, oy * inv_o, oz * inv_o)
        sign_e = -1.0 if (ew * fw + ex * fx + ey * fy + ez * fz < 0.0) else 1.0
        return Quaternion(ew * sign_e, ex * sign_e, ey * sign_e, ez * sign_e)

    def copyEffectiveSlotQuatWxyz(self, slot: int, out4: Any) -> None:
        """Zero-allocation primitive read of the normalized estimated slot quaternion (w, x, y, z)."""
        if slot < 0 or slot >= NUM_NODES:
            out4[0] = 1.0
            out4[1] = 0.0
            out4[2] = 0.0
            out4[3] = 0.0
            return
        if not self._slotHasDisplayOffset[slot]:
            w = self._qEstW[slot]
            x = self._qEstX[slot]
            y = self._qEstY[slot]
            z = self._qEstZ[slot]
            n2 = w * w + x * x + y * y + z * z
            if n2 > 1e-24:
                inv = 1.0 / math.sqrt(n2)
                out4[0] = w * inv
                out4[1] = x * inv
                out4[2] = y * inv
                out4[3] = z * inv
            else:
                out4[0] = 1.0
                out4[1] = 0.0
                out4[2] = 0.0
                out4[3] = 0.0
            return
        ew = self._qEstW[slot]
        ex = self._qEstX[slot]
        ey = self._qEstY[slot]
        ez = self._qEstZ[slot]
        en2 = ew * ew + ex * ex + ey * ey + ez * ez
        if en2 > 1e-24:
            inv_e = 1.0 / math.sqrt(en2)
            ew *= inv_e
            ex *= inv_e
            ey *= inv_e
            ez *= inv_e
        else:
            ew = 1.0
            ex = 0.0
            ey = 0.0
            ez = 0.0
        mw = self._qMeasW[slot]
        mx = -self._qMeasX[slot]
        my = -self._qMeasY[slot]
        mz = -self._qMeasZ[slot]
        dw = ew * mw - ex * mx - ey * my - ez * mz
        dx = ew * mx + ex * mw + ey * mz - ez * my
        dy = ew * my - ex * mz + ey * mw + ez * mx
        dz = ew * mz + ex * my - ey * mx + ez * mw
        fw = self._curDispQw[slot]
        fx = self._curDispQx[slot]
        fy = self._curDispQy[slot]
        fz = self._curDispQz[slot]
        ow = dw * fw - dx * fx - dy * fy - dz * fz
        ox = dw * fx + dx * fw + dy * fz - dz * fy
        oy = dw * fy - dx * fz + dy * fw + dz * fx
        oz = dw * fz + dx * fy - dy * fx + dz * fw
        on2 = ow * ow + ox * ox + oy * oy + oz * oz
        if on2 > 1e-24:
            inv_o = 1.0 / math.sqrt(on2)
            if ow * fw + ox * fx + oy * fy + oz * fz < 0.0:
                inv_o = -inv_o
            out4[0] = ow * inv_o
            out4[1] = ox * inv_o
            out4[2] = oy * inv_o
            out4[3] = oz * inv_o
        else:
            sign_e = -1.0 if (ew * fw + ex * fx + ey * fy + ez * fz < 0.0) else 1.0
            out4[0] = ew * sign_e
            out4[1] = ex * sign_e
            out4[2] = ey * sign_e
            out4[3] = ez * sign_e

    def getResolvedSlotRotation(
        self,
        slot: int,
        fallbackTracker: Optional[Tracker],
        ah: Optional[Any] = None,
    ) -> Quaternion:
        if 0 <= slot < NUM_NODES and self.isSlotDamped(slot):
            return self.getEffectiveSlotQuat(slot)
        if fallbackTracker is None:
            return Quaternion.IDENTITY
        base = fallbackTracker.getRotation()
        yaw_slot = 0 if (slot == 1 and not self._hasSeparateWaist) else slot
        yaw_rad = float(ah.getAppliedYawRad(yaw_slot)) if ah is not None else 0.0
        if abs(yaw_rad) > 1e-5:
            h = 0.5 * yaw_rad
            q_yaw = Quaternion(math.cos(h), 0.0, math.sin(h), 0.0)
            return (q_yaw * base).unit()
        return base

    # --- Live 200+ Hz entry point ---

    def update(
        self,
        skeleton: HumanSkeleton,
        trackerPositionEstimator: Optional[Any] = None,
        autoHeading: Optional[Any] = None,
        nowNs: Optional[int] = None,
        onlineMounting: Optional[Any] = None,
    ) -> None:
        """Live 200+ Hz entry point called from ``HumanSkeleton.updatePose()``."""
        if not self._enabled or self._pausedForCalibration or skeleton.getPauseTracking():
            self.clearDampedState()
            return

        now_ns = time.monotonic_ns() if nowNs is None else int(nowNs)

        head = self._live_tracker(skeleton.headTracker)
        live_hip = self._live_tracker(skeleton.hipTracker)
        live_waist = self._live_tracker(skeleton.waistTracker)
        live_chest = self._live_tracker(skeleton.chestTracker)
        live_upper_chest = self._live_tracker(skeleton.upperChestTracker)
        pelvis = live_hip or live_waist or skeleton.hipTracker or skeleton.waistTracker
        waist = live_waist
        chest = live_chest or live_upper_chest or skeleton.chestTracker or skeleton.upperChestTracker
        l_th = skeleton.leftUpperLegTracker
        r_th = skeleton.rightUpperLegTracker
        l_sh = skeleton.leftLowerLegTracker
        r_sh = skeleton.rightLowerLegTracker

        if (
            head is None
            or not head.hasPosition
            or not head.hasRotation
            or pelvis is None
            or chest is None
            or l_th is None
            or r_th is None
            or l_sh is None
            or r_sh is None
        ):
            if self._filtersInitialized:
                self.reset()
            return

        any_core_live = (
            pelvis.status.sendData
            or chest.status.sendData
            or l_th.status.sendData
            or r_th.status.sendData
            or l_sh.status.sendData
            or r_sh.status.sendData
        )
        if not any_core_live:
            if self._filtersInitialized:
                self.reset()
            return

        sep_waist = live_hip is not None and live_waist is not None
        l_ua_cand = skeleton.leftUpperArmTracker
        if (
            not skeleton.isTrackingLeftArmFromController
            and l_ua_cand is not None
            and l_ua_cand.status.sendData
            and not l_ua_cand.needReset
        ):
            l_ua = l_ua_cand
        else:
            l_ua = None
        r_ua_cand = skeleton.rightUpperArmTracker
        if (
            not skeleton.isTrackingRightArmFromController
            and r_ua_cand is not None
            and r_ua_cand.status.sendData
            and not r_ua_cand.needReset
        ):
            r_ua = r_ua_cand
        else:
            r_ua = None

        if (
            (pelvis.status.sendData and not _is_external_6dof_optical(pelvis) and pelvis.needReset)
            or (sep_waist and waist is not None and not _is_external_6dof_optical(waist) and waist.needReset)
            or (chest.status.sendData and not _is_external_6dof_optical(chest) and chest.needReset)
            or (l_th.status.sendData and not _is_external_6dof_optical(l_th) and l_th.needReset)
            or (r_th.status.sendData and not _is_external_6dof_optical(r_th) and r_th.needReset)
            or (l_sh.status.sendData and not _is_external_6dof_optical(l_sh) and l_sh.needReset)
            or (r_sh.status.sendData and not _is_external_6dof_optical(r_sh) and r_sh.needReset)
        ):
            if self._filtersInitialized:
                self.reset()
            return

        ph = head.position
        qh = head.getRotation()
        if not _is_finite_vec3(ph) or not _is_finite_non_zero_quat(qh):
            return

        dt_s = self._advance_clock_and_check_dt(now_ns)
        if dt_s < -0.5:
            # Duplicate nanosecond timestamp: apply existing state without double-stepping
            self._apply_to_skeleton_bones(skeleton, onlineMounting)
            return

        topo_changed = self._filtersInitialized and (self._lastHasSeparateWaist != sep_waist)
        is_gap = (not self._filtersInitialized) or dt_s <= 0.0 or dt_s > GAP_RESET_S or topo_changed
        is_rc = (not is_gap) and self._pendingRcReset
        self._pendingRcReset = False

        self._hasSeparateWaist = sep_waist
        self._lastHasSeparateWaist = sep_waist
        self._hasLeftArm = l_ua is not None
        self._hasRightArm = r_ua is not None

        self._load_proportions_from_skeleton(skeleton)
        self._load_edge_levers_from_estimator(trackerPositionEstimator)

        self._curPh[0] = float(ph.x)
        self._curPh[1] = float(ph.y)
        self._curPh[2] = float(ph.z)
        _quat_to_mat3_into(float(qh.x), float(qh.y), float(qh.z), float(qh.w), self._curRh, 0)

        neck_t = skeleton.neckTracker
        if neck_t is not None and self._is_tracker_ok_within(neck_t, now_ns, _hard_packet_age_ms(neck_t)):
            nq = neck_t.getRotation()
            if _is_finite_non_zero_quat(nq):
                _quat_to_mat3_into(float(nq.x), float(nq.y), float(nq.z), float(nq.w), self._curRNk, 0)
            else:
                self._curRNk[0:9] = self._curRh[0:9]
        else:
            self._curRNk[0:9] = self._curRh[0:9]
        self._curHmdFresh = self._is_tracker_ok_within(head, now_ns, _hard_packet_age_ms(head))

        self._pack_slot_from_tracker(0, pelvis, autoHeading, 0, now_ns)
        if self._hasSeparateWaist and waist is not None:
            self._pack_slot_from_tracker(1, waist, autoHeading, 1, now_ns)
        else:
            self._copy_slot_from(1, 0)
            self._curFresh[1] = False
            self._curAgeMs[1] = 1e9
        self._pack_slot_from_tracker(2, chest, autoHeading, 2, now_ns)
        self._pack_slot_from_tracker(3, l_th, autoHeading, 3, now_ns)
        self._pack_slot_from_tracker(4, r_th, autoHeading, 4, now_ns)
        self._pack_slot_from_tracker(5, l_sh, autoHeading, 5, now_ns)
        self._pack_slot_from_tracker(6, r_sh, autoHeading, 6, now_ns)
        if l_ua is not None:
            self._pack_slot_from_tracker(7, l_ua, autoHeading, 7, now_ns)
        else:
            self._pack_absent_slot(7, copy_orientation_slot=2)
        if r_ua is not None:
            self._pack_slot_from_tracker(8, r_ua, autoHeading, 8, now_ns)
        else:
            self._pack_absent_slot(8, copy_orientation_slot=2)

        self._step_core(dt_s=0.0 if is_gap else dt_s, is_gap=is_gap, is_rc=is_rc)
        self._isActive = True
        self._apply_to_skeleton_bones(skeleton, onlineMounting)

    # --- Deterministic direct step entry point ---

    def stepDirect(
        self,
        dtS: float,
        pHmd: Vector3,
        qHmd: Quaternion,
        qImu9: Sequence[Quaternion],
        aWorld9x3: Any,
        fresh9: Optional[Sequence[bool]] = None,
        hmdFresh: bool = True,
        hasSeparateWaistFlag: bool = True,
        hasLeftArmFlag: bool = True,
        hasRightArmFlag: bool = True,
        trackerPositionEstimator: Optional[Any] = None,
        proportions12: Optional[Sequence[float]] = None,
        ageMs9: Optional[Sequence[float]] = None,
        resetCounter: Optional[int] = None,
    ) -> None:
        """Deterministic direct step entry point for parity & real-capture verification."""
        if not self._enabled or self._pausedForCalibration:
            self.clearDampedState()
            return
        dt_s = float(dtS)
        if not math.isfinite(dt_s) or not _is_finite_vec3(pHmd) or not _is_finite_non_zero_quat(qHmd):
            return

        if proportions12 is not None and len(proportions12) >= 12:
            self._headShift = float(proportions12[0])
            self._neckLen = float(proportions12[1])
            self._ucLen = float(proportions12[2])
            self._chLen = float(proportions12[3])
            self._waLen = float(proportions12[4])
            self._hiLen = float(proportions12[5])
            self._hipsWidth = float(proportions12[6])
            self._shWidth = float(proportions12[7])
            self._shDist = float(proportions12[8])
            self._ulLen = float(proportions12[9])
            self._llLen = float(proportions12[10])
            self._uaLen = float(proportions12[11])

        sep_waist = bool(hasSeparateWaistFlag)
        topo_changed = self._filtersInitialized and (self._lastHasSeparateWaist != sep_waist)
        is_gap = (not self._filtersInitialized) or dt_s <= 0.0 or dt_s > GAP_RESET_S or topo_changed
        rc_jump = False
        if resetCounter is not None:
            rc_val = int(resetCounter)
            if self._hasResetCounter and rc_val != self._lastResetCounter:
                rc_jump = True
            self._lastResetCounter = rc_val
            self._hasResetCounter = True
        is_rc = (not is_gap) and (self._pendingRcReset or rc_jump)
        self._pendingRcReset = False

        self._hasSeparateWaist = sep_waist
        self._lastHasSeparateWaist = sep_waist
        self._hasLeftArm = bool(hasLeftArmFlag)
        self._hasRightArm = bool(hasRightArmFlag)

        self._load_edge_levers_from_estimator(trackerPositionEstimator)

        if is_gap:
            if self._filtersInitialized:
                self._clockS += dt_s if dt_s > 0.0 else 1.0
        else:
            self._clockS += dt_s

        self._curPh[0] = float(pHmd.x)
        self._curPh[1] = float(pHmd.y)
        self._curPh[2] = float(pHmd.z)
        _quat_to_mat3_into(float(qHmd.x), float(qHmd.y), float(qHmd.z), float(qHmd.w), self._curRh, 0)
        self._curRNk[0:9] = self._curRh[0:9]
        self._curHmdFresh = bool(hmdFresh)
        for k in range(NUM_NODES):
            self._curSoftAgeLimitMs[k] = MAX_PACKET_AGE_MS
            self._curOptical[k] = False
            self._curAccelUntrusted[k] = False
            self._slotHasDisplayOffset[k] = False

        accel_is_2d = len(aWorld9x3) == NUM_NODES
        for k in range(NUM_NODES):
            qk = qImu9[k]
            qkx = float(qk.x)
            qky = float(qk.y)
            qkz = float(qk.z)
            qkw = float(qk.w)
            nrm = math.sqrt(qkx * qkx + qky * qky + qkz * qkz + qkw * qkw)
            valid_q = (
                math.isfinite(qkx)
                and math.isfinite(qky)
                and math.isfinite(qkz)
                and math.isfinite(qkw)
                and math.isfinite(nrm)
                and nrm > 1e-12
            )
            if valid_q:
                inv = 1.0 / nrm
                self._qMeasX[k] = qkx * inv
                self._qMeasY[k] = qky * inv
                self._qMeasZ[k] = qkz * inv
                self._qMeasW[k] = qkw * inv
                _quat_to_mat3_into(
                    self._qMeasX[k],
                    self._qMeasY[k],
                    self._qMeasZ[k],
                    self._qMeasW[k],
                    self._curRmeas,
                    k * 9,
                )
            elif not self._filtersInitialized:
                self._qMeasX[k] = 0.0
                self._qMeasY[k] = 0.0
                self._qMeasZ[k] = 0.0
                self._qMeasW[k] = 1.0
                _quat_to_mat3_into(0.0, 0.0, 0.0, 1.0, self._curRmeas, k * 9)

            f = bool(fresh9[k]) if fresh9 is not None else True
            age = float(ageMs9[k]) if ageMs9 is not None else 0.0
            if k == 1:
                active = self._hasSeparateWaist
            elif k == 7:
                active = self._hasLeftArm
            elif k == 8:
                active = self._hasRightArm
            else:
                active = True
            a_off = k * 3
            if accel_is_2d:
                row = aWorld9x3[k]
                a0 = float(row[0])
                a1 = float(row[1])
                a2 = float(row[2])
            else:
                a0 = float(aWorld9x3[a_off])
                a1 = float(aWorld9x3[a_off + 1])
                a2 = float(aWorld9x3[a_off + 2])
            valid_a = math.isfinite(a0) and math.isfinite(a1) and math.isfinite(a2)
            self._curFresh[k] = active and f and valid_q and valid_a
            self._curAgeMs[k] = age if (active and valid_q and valid_a and math.isfinite(age)) else 1e9
            if self._curFresh[k]:
                self._curAw[a_off] = a0
                self._curAw[a_off + 1] = a1
                self._curAw[a_off + 2] = a2
            else:
                self._curAw[a_off] = 0.0
                self._curAw[a_off + 1] = 0.0
                self._curAw[a_off + 2] = 0.0

        if not self._hasSeparateWaist:
            self._copy_slot_from(1, 0)
            self._curFresh[1] = False
            self._curAgeMs[1] = 1e9
        if not self._hasLeftArm:
            self._pack_absent_slot(7, copy_orientation_slot=2)
        if not self._hasRightArm:
            self._pack_absent_slot(8, copy_orientation_slot=2)

        self._step_core(dt_s=0.0 if is_gap else dt_s, is_gap=is_gap, is_rc=is_rc)
        self._isActive = True

    # --- Internal input packing & kinematics setup ---

    def _advance_clock_and_check_dt(self, now_ns: int) -> float:
        if self._lastUpdateNs == 0:
            self._lastUpdateNs = now_ns
            return 0.0
        raw_dt = (now_ns - self._lastUpdateNs) * 1e-9
        if raw_dt < 0.0:
            self._lastUpdateNs = now_ns
            self._clockS += 1.0
            return 0.0
        if raw_dt < 1e-6:
            return -1.0
        self._lastUpdateNs = now_ns
        self._clockS += raw_dt
        return raw_dt

    @staticmethod
    def _is_tracker_ok_within(tracker: Tracker, now_ns: int, max_age_ms: float) -> bool:
        if not tracker.status.sendData:
            return False
        ldt = tracker.lastDataTickNs
        return ldt <= 0 or (now_ns - ldt) * 1e-6 <= max_age_ms

    def _pack_slot_from_tracker(
        self,
        slot: int,
        tracker: Tracker,
        ah: Optional[Any],
        yaw_slot: int,
        now_ns: int,
    ) -> None:
        self._slotHasDisplayOffset[slot] = False
        is_optical = _is_external_6dof_optical(tracker) or not _is_physical_imu_with_accel(tracker)
        accel_trusted = bool(tracker.accelPolarityTrusted)
        self._curOptical[slot] = is_optical
        self._curAccelUntrusted[slot] = not accel_trusted

        soft_lim = _soft_packet_age_ms(tracker)
        hard_lim = _hard_packet_age_ms(tracker)
        self._curSoftAgeLimitMs[slot] = soft_lim

        status_ok = bool(tracker.status.sendData)
        ldt = tracker.lastDataTickNs
        age_ms = 0.0 if ldt <= 0 else max(0.0, (now_ns - ldt) * 1e-6)
        f = status_ok and (not is_optical) and accel_trusted and age_ms <= hard_lim

        q_base = tracker.getPhysicsRotation()
        yaw_rad = float(ah.getAppliedYawRad(yaw_slot)) if (ah is not None and ah.isApplyingLive()) else 0.0
        a_off = slot * 3
        if not math.isfinite(yaw_rad) or not _is_finite_non_zero_quat(q_base):
            self._curFresh[slot] = False
            self._curAgeMs[slot] = 1e9
            self._curAw[a_off] = 0.0
            self._curAw[a_off + 1] = 0.0
            self._curAw[a_off + 2] = 0.0
            if not self._filtersInitialized:
                self._qMeasX[slot] = 0.0
                self._qMeasY[slot] = 0.0
                self._qMeasZ[slot] = 0.0
                self._qMeasW[slot] = 1.0
                _quat_to_mat3_into(0.0, 0.0, 0.0, 1.0, self._curRmeas, slot * 9)
            return

        has_yaw = abs(yaw_rad) > 1e-5
        yaw_cw = math.cos(0.5 * yaw_rad) if has_yaw else 1.0
        yaw_sy = math.sin(0.5 * yaw_rad) if has_yaw else 0.0
        if has_yaw:
            q_yaw = Quaternion(yaw_cw, 0.0, yaw_sy, 0.0)
            q_final = (q_yaw * q_base).unit()
        else:
            q_final = q_base
        qfx = float(q_final.x)
        qfy = float(q_final.y)
        qfz = float(q_final.z)
        qfw = float(q_final.w)
        nrm = math.sqrt(qfx * qfx + qfy * qfy + qfz * qfz + qfw * qfw)
        if (
            not math.isfinite(qfx)
            or not math.isfinite(qfy)
            or not math.isfinite(qfz)
            or not math.isfinite(qfw)
            or not math.isfinite(nrm)
            or nrm <= 1e-12
        ):
            self._curFresh[slot] = False
            self._curAgeMs[slot] = 1e9
            self._curAw[a_off] = 0.0
            self._curAw[a_off + 1] = 0.0
            self._curAw[a_off + 2] = 0.0
            if not self._filtersInitialized:
                self._qMeasX[slot] = 0.0
                self._qMeasY[slot] = 0.0
                self._qMeasZ[slot] = 0.0
                self._qMeasW[slot] = 1.0
                _quat_to_mat3_into(0.0, 0.0, 0.0, 1.0, self._curRmeas, slot * 9)
            return

        self._curFresh[slot] = f
        self._curAgeMs[slot] = age_ms if (status_ok and not is_optical and accel_trusted) else 1e9
        inv = 1.0 / nrm
        self._qMeasX[slot] = qfx * inv
        self._qMeasY[slot] = qfy * inv
        self._qMeasZ[slot] = qfz * inv
        self._qMeasW[slot] = qfw * inv
        _quat_to_mat3_into(
            self._qMeasX[slot],
            self._qMeasY[slot],
            self._qMeasZ[slot],
            self._qMeasW[slot],
            self._curRmeas,
            slot * 9,
        )

        # Capture display quaternion only when filtering, yaw-reset smoothing, or Stay Aligned is
        # active so K9 damp entry/exit applies as pure disturbance residual qDelta * qDisplay.
        if not is_optical and (
            tracker.filteringHandler.filteringEnabled
            or tracker.yawResetSmoothing.remainingTime > 0.0
            or (not tracker.stayAligned.hideCorrection and tracker.stayAligned.yawCorrection != Angle.ZERO)
        ):
            q_disp_base = tracker.getRotation()
            if _is_finite_non_zero_quat(q_disp_base):
                if has_yaw:
                    q_yaw = Quaternion(yaw_cw, 0.0, yaw_sy, 0.0)
                    q_disp_final = (q_yaw * q_disp_base).unit()
                else:
                    q_disp_final = q_disp_base
                dfx = float(q_disp_final.x)
                dfy = float(q_disp_final.y)
                dfz = float(q_disp_final.z)
                dfw = float(q_disp_final.w)
                dnrm = math.sqrt(dfx * dfx + dfy * dfy + dfz * dfz + dfw * dfw)
                if (
                    math.isfinite(dfx)
                    and math.isfinite(dfy)
                    and math.isfinite(dfz)
                    and math.isfinite(dfw)
                    and math.isfinite(dnrm)
                    and dnrm > 1e-12
                ):
                    dinv = 1.0 / dnrm
                    self._curDispQx[slot] = dfx * dinv
                    self._curDispQy[slot] = dfy * dinv
                    self._curDispQz[slot] = dfz * dinv
                    self._curDispQw[slot] = dfw * dinv
                    self._slotHasDisplayOffset[slot] = True

        if f:
            aw = tracker.resetsHandler.getWorldAdjustedAccel(tracker.getAcceleration())
            ax = float(aw.x)
            ay = float(aw.y)
            az = float(aw.z)
            if not math.isfinite(ax) or not math.isfinite(ay) or not math.isfinite(az):
                self._curFresh[slot] = False
                self._curAgeMs[slot] = 1e9
                self._curAw[a_off] = 0.0
                self._curAw[a_off + 1] = 0.0
                self._curAw[a_off + 2] = 0.0
            else:
                if has_yaw:
                    c = math.cos(yaw_rad)
                    s = math.sin(yaw_rad)
                    rx = c * ax + s * az
                    rz = -s * ax + c * az
                    ax = rx
                    az = rz
                self._curAw[a_off] = ax
                self._curAw[a_off + 1] = ay
                self._curAw[a_off + 2] = az
        else:
            self._curAw[a_off] = 0.0
            self._curAw[a_off + 1] = 0.0
            self._curAw[a_off + 2] = 0.0

    def _copy_slot_from(self, dst: int, src: int) -> None:
        self._qMeasX[dst] = self._qMeasX[src]
        self._qMeasY[dst] = self._qMeasY[src]
        self._qMeasZ[dst] = self._qMeasZ[src]
        self._qMeasW[dst] = self._qMeasW[src]
        self._curSoftAgeLimitMs[dst] = self._curSoftAgeLimitMs[src]
        self._curOptical[dst] = self._curOptical[src]
        self._curAccelUntrusted[dst] = self._curAccelUntrusted[src]
        self._slotHasDisplayOffset[dst] = self._slotHasDisplayOffset[src]
        self._curDispQx[dst] = self._curDispQx[src]
        self._curDispQy[dst] = self._curDispQy[src]
        self._curDispQz[dst] = self._curDispQz[src]
        self._curDispQw[dst] = self._curDispQw[src]
        self._curRmeas[dst * 9 : dst * 9 + 9] = self._curRmeas[src * 9 : src * 9 + 9]
        self._curAw[dst * 3 : dst * 3 + 3] = self._curAw[src * 3 : src * 3 + 3]

    def _pack_absent_slot(self, slot: int, copy_orientation_slot: int) -> None:
        self._curFresh[slot] = False
        self._curAgeMs[slot] = 1e9
        self._curSoftAgeLimitMs[slot] = MAX_PACKET_AGE_MS
        self._curOptical[slot] = False
        self._curAccelUntrusted[slot] = False
        self._slotHasDisplayOffset[slot] = False
        self._qMeasX[slot] = self._qMeasX[copy_orientation_slot]
        self._qMeasY[slot] = self._qMeasY[copy_orientation_slot]
        self._qMeasZ[slot] = self._qMeasZ[copy_orientation_slot]
        self._qMeasW[slot] = self._qMeasW[copy_orientation_slot]
        s_off = copy_orientation_slot * 9
        d_off = slot * 9
        self._curRmeas[d_off : d_off + 9] = self._curRmeas[s_off : s_off + 9]
        a_off = slot * 3
        self._curAw[a_off] = 0.0
        self._curAw[a_off + 1] = 0.0
        self._curAw[a_off + 2] = 0.0

    def _load_proportions_from_skeleton(self, skeleton: HumanSkeleton) -> None:
        hpm = skeleton.humanPoseManager
        O = SkeletonConfigOffsets
        self._headShift = max(0.0, float(hpm.getOffset(O.HEAD)))
        self._neckLen = max(0.0, float(hpm.getOffset(O.NECK)))
        self._ucLen = max(0.02, float(hpm.getOffset(O.UPPER_CHEST)))
        self._chLen = max(0.02, float(hpm.getOffset(O.CHEST)))
        self._waLen = max(0.02, float(hpm.getOffset(O.WAIST)))
        self._hiLen = max(0.01, float(hpm.getOffset(O.HIP)))
        self._hipsWidth = max(0.05, float(hpm.getOffset(O.HIPS_WIDTH)))
        self._shWidth = max(0.05, float(hpm.getOffset(O.SHOULDERS_WIDTH)))
        self._shDist = float(hpm.getOffset(O.SHOULDERS_DISTANCE))
        self._ulLen = max(0.10, float(hpm.getOffset(O.UPPER_LEG)))
        self._llLen = max(0.10, float(hpm.getOffset(O.LOWER_LEG)))
        self._uaLen = max(0.10, float(hpm.getOffset(O.UPPER_ARM)))

    def _load_edge_levers_from_estimator(self, estimator: Optional[Any]) -> None:
        l_ch = self._ucLen + self._chLen
        wh = 0.5 * self._hipsWidth
        ws = 0.5 * self._shWidth
        levers_changed = (not self._incTableInitialized) or (
            self._incTableSepWaist != self._hasSeparateWaist
        )
        u_edge = self._uEdge
        u6 = self._u6Tmp
        if estimator is not None:
            for e in range(8):
                estimator.copyEdgeUForDisturbanceFilter(e, u6)
                o = e * 6
                for i in range(6):
                    v = float(u6[i])
                    if u_edge[o + i] != v:
                        u_edge[o + i] = v
                        levers_changed = True
            e8 = EDGE_HIP_CHEST_DIRECT
            o8 = 8 * 6
            if (not self._hasSeparateWaist) or estimator.isEdgeGreen(e8):
                estimator.copyEdgeUForDisturbanceFilter(e8, u6)
                for i in range(6):
                    v = float(u6[i])
                    if u_edge[o8 + i] != v:
                        u_edge[o8 + i] = v
                        levers_changed = True
            else:
                v0 = u_edge[0]
                v1 = u_edge[1] + 0.5 * self._waLen
                v2 = u_edge[2]
                v3 = u_edge[6 + 3]
                v4 = u_edge[6 + 4] - 0.5 * self._waLen
                v5 = u_edge[6 + 5]
                if (
                    u_edge[o8] != v0
                    or u_edge[o8 + 1] != v1
                    or u_edge[o8 + 2] != v2
                    or u_edge[o8 + 3] != v3
                    or u_edge[o8 + 4] != v4
                    or u_edge[o8 + 5] != v5
                ):
                    u_edge[o8] = v0
                    u_edge[o8 + 1] = v1
                    u_edge[o8 + 2] = v2
                    u_edge[o8 + 3] = v3
                    u_edge[o8 + 4] = v4
                    u_edge[o8 + 5] = v5
                    levers_changed = True
        else:
            self._set_nominal_edge(0, 0.0, 0.5 * self._hiLen, 0.0, 0.0, -0.5 * self._waLen, 0.0)
            self._set_nominal_edge(1, 0.0, 0.5 * self._waLen, 0.0, 0.0, -0.5 * l_ch, 0.0)
            self._set_nominal_edge(2, -wh, -0.5 * self._hiLen, 0.0, 0.0, 0.5 * self._ulLen, 0.0)
            self._set_nominal_edge(3, wh, -0.5 * self._hiLen, 0.0, 0.0, 0.5 * self._ulLen, 0.0)
            self._set_nominal_edge(4, 0.0, -0.5 * self._ulLen, 0.0, 0.0, 0.5 * self._llLen, 0.0)
            self._set_nominal_edge(5, 0.0, -0.5 * self._ulLen, 0.0, 0.0, 0.5 * self._llLen, 0.0)
            self._set_nominal_edge(6, -ws, 0.25 * l_ch, 0.0, 0.0, 0.5 * self._uaLen, 0.0)
            self._set_nominal_edge(7, ws, 0.25 * l_ch, 0.0, 0.0, 0.5 * self._uaLen, 0.0)
            self._set_nominal_edge(
                8,
                0.0,
                min(0.40, 0.5 * (self._hiLen + self._waLen)),
                0.0,
                0.0,
                -min(0.40, 0.5 * (self._waLen + l_ch)),
                0.0,
            )
            levers_changed = True

        if self._hasSeparateWaist:
            ch_ux = u_edge[6 + 3]
            ch_uy = u_edge[6 + 4]
            ch_uz = u_edge[6 + 5]
        else:
            u8_off = 8 * 6
            mid_wa_offset = max(0.0, min(0.40, 0.5 * (self._waLen + l_ch)) - 0.5 * l_ch)
            ch_ux = u_edge[u8_off + 3]
            ch_uy = u_edge[u8_off + 4] + mid_wa_offset
            ch_uz = u_edge[u8_off + 5]
        top_y = l_ch + ch_uy
        u_ch_top = self._uChTop
        if u_ch_top[0] != ch_ux or u_ch_top[1] != top_y or u_ch_top[2] != ch_uz:
            u_ch_top[0] = ch_ux
            u_ch_top[1] = top_y
            u_ch_top[2] = ch_uz
            levers_changed = True

        if levers_changed:
            self._rebuild_node_incident_table()
            self._incTableSepWaist = self._hasSeparateWaist
            self._incTableInitialized = True

    def _set_nominal_edge(
        self,
        e: int,
        px: float,
        py: float,
        pz: float,
        cx: float,
        cy: float,
        cz: float,
    ) -> None:
        o = e * 6
        u_edge = self._uEdge
        u_edge[o] = px
        u_edge[o + 1] = py
        u_edge[o + 2] = pz
        u_edge[o + 3] = cx
        u_edge[o + 4] = cy
        u_edge[o + 5] = cz

    def _rebuild_node_incident_table(self) -> None:
        for k in range(NUM_NODES):
            self._nodeIncCount[k] = 0
        u_edge = self._uEdge
        for ei in range(NUM_KIN_EDGES):
            if (not self._hasSeparateWaist) and (ei == 0 or ei == 1):
                continue
            p = EDGE_P[ei]
            c = EDGE_C[ei]
            u_off = ei * 6
            if p != 2 or (ei != 6 and ei != 7):
                self._add_node_inc_edge(p, ei, c, u_edge[u_off], u_edge[u_off + 1], u_edge[u_off + 2])
            self._add_node_inc_edge(c, ei, p, -u_edge[u_off + 3], -u_edge[u_off + 4], -u_edge[u_off + 5])
        self._add_node_inc_edge(2, 9, -1, self._uChTop[0], self._uChTop[1], self._uChTop[2])

    def _add_node_inc_edge(
        self,
        k: int,
        ei: int,
        nb: int,
        ux: float,
        uy: float,
        uz: float,
    ) -> None:
        idx = self._nodeIncCount[k]
        slot = k * 4 + idx
        self._nodeIncEdge[slot] = ei
        self._nodeIncNb[slot] = nb
        inv = 1.0 / max(math.sqrt(ux * ux + uy * uy + uz * uz), 0.08)
        u_off = slot * 3
        self._nodeIncUHat[u_off] = ux * inv
        self._nodeIncUHat[u_off + 1] = uy * inv
        self._nodeIncUHat[u_off + 2] = uz * inv
        self._nodeIncCount[k] = idx + 1

    def _compute_pc7(self) -> None:
        ph = self._curPh
        rh = self._curRh
        rnk = self._curRNk
        hs = self._headShift
        nl = self._neckLen
        self._curPc7[0] = ph[0] + rh[2] * hs - rnk[1] * nl
        self._curPc7[1] = ph[1] + rh[5] * hs - rnk[4] * nl
        self._curPc7[2] = ph[2] + rh[8] * hs - rnk[7] * nl

    # --- Core tick driver ---

    def _step_core(self, dt_s: float, is_gap: bool, is_rc: bool) -> None:
        self._compute_pc7()
        t_s = self._clockS

        if is_gap or is_rc:
            reset_was_initial = not self._filtersInitialized
            self._filtersInitialized = True

            self._lastResetTime = t_s
            bad_val = -1e9 if reset_was_initial else t_s
            for k in range(NUM_NODES):
                self._lastBadTime[k] = bad_val
            self._update_stale_mute_mask()

            # Reset all causal frontend filter banks to bumpless span-boot init
            self._fastAw.resetSpan(self._curAw, 0, t_s)
            self._fastVi.resetSpan(self._fastAw.y, 0, t_s)
            self._fastR.resetSpan(self._curRmeas, 0, t_s)
            self._fastDrLp.resetSpan(self._fastR.v, 0, t_s)
            self._fastC7.resetSpan(self._curPc7, 0, t_s)
            self._fastVc7Lp.resetSpan(self._fastC7.v, 0, t_s)
            self._prevFastVc7[0:3] = self._fastC7.v[0:3]

            self._medAw.resetSpan(self._curAw, 0, t_s)
            self._medVi.resetSpan(self._medAw.y, 0, t_s)
            self._medR.resetSpan(self._curRmeas, 0, t_s)
            self._medDrLp.resetSpan(self._medR.v, 0, t_s)
            self._medC7.resetSpan(self._curPc7, 0, t_s)
            self._medVc7Lp.resetSpan(self._medC7.v, 0, t_s)
            self._prevMedVc7[0:3] = self._medC7.v[0:3]

            self._svfAw.resetSpan(self._curAw, 0, t_s)
            self._svfR.resetSpan(self._curRmeas, 0, t_s)
            self._svfC7.resetSpan(self._curPc7, 0, t_s)

            self._fastMax.clearAll()
            self._medMax.clearAll()
            self._svfMax.clearAll()
            for k in range(NUM_NODES):
                self._fastMax.push(k, t_s, 0.0)
                self._fastMax.push(NUM_NODES + k, t_s, 0.0)
                self._medMax.push(k, t_s, 0.0)
                self._medMax.push(NUM_NODES + k, t_s, 0.0)
                self._svfMax.push(k, t_s, 0.0)
            self._fastMax.push(18, t_s, 0.0)
            self._fastMax.push(19, t_s, 0.0)
            self._medMax.push(18, t_s, 0.0)
            self._medMax.push(19, t_s, 0.0)
            self._svfMax.push(9, t_s, 0.0)

            for i in range(NUM_NODES * 3):
                self._om14[i] = 0.0
            self._omCleanLp.resetSpan(self._om14, 0, t_s)
            self._omLfCrit2.resetSpan(self._om14, 0, t_s)
            for k in range(NUM_NODES):
                self._arc14Norm[k] = 0.0
            self._arc14Lp.resetSpan(self._arc14Norm, 0, t_s)
            self._net14Lp.resetSpan(self._om14, 0, t_s)

            self._pLyingBuf[0] = self._compute_raw_lying_prob(zero_accel=True)
            self._pLyingLp.resetSpan(self._pLyingBuf, 0, t_s)
            self._pLying = _clamp(self._pLyingLp.y[0], 0.0, 1.0)
            self._tauScaleLie = 1.0 / (1.0 + 14.0 * _smoothstep((self._pLying - 0.35) / 0.30))

            for k in range(NUM_NODES):
                self._aNormBuf[k] = _norm3(self._curAw, k * 3)
            self._aLpBank.resetSpan(self._aNormBuf, 0, t_s)
            if (not is_gap) and dt_s > 0.0 and dt_s <= 0.14:
                self._vyRawBuf[0] = abs(self._curPh[1] - self._prevPhY) / _clamp(dt_s, 1e-4, 0.15)
            else:
                self._vyRawBuf[0] = 0.0
            self._vyLpBank.resetSpan(self._vyRawBuf, 0, t_s)
            vy_term = (self._vyLpBank.y[0] - 0.35) / 0.50
            for k in range(NUM_NODES):
                self._pJumpRaw[k] = _clamp(max((self._aLpBank.y[k] - 1.5) / 2.5, vy_term), 0.0, 1.0)
            self._pJumpPeak.resetTo(self._pJumpRaw)
            for k in range(NUM_NODES):
                self._svfRaw[k] = 0.0
            self._svfHoldPeak.resetTo(self._svfRaw)

            for k in range(NUM_NODES):
                self._sFast[k] = 0.0
                self._sMed[k] = 0.0
                self._sAcc[k] = 0.0
                self._cMed[k] = 0.0
                self._dFastN[k] = 0.0
                self._dMedN[k] = 0.0
                self._dAccN[k] = 0.0
                self._pJump[k] = 0.0
                self._oscRatio[k] = 0.0
            for i in range(NUM_NODES * 3):
                self._uAxis[i] = 0.0

            if is_gap:
                self._reset_dob_kf_state()
                for k in range(NUM_NODES):
                    m_off = k * 9
                    self._rTrue[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
                    self._rEst[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
                    self._qEstX[k] = self._qMeasX[k]
                    self._qEstY[k] = self._qMeasY[k]
                    self._qEstZ[k] = self._qMeasZ[k]
                    self._qEstW[k] = self._qMeasW[k]
                    self._curW[k] = 1.0
                    self._slotDamped[k] = False
                if not self._hasSeparateWaist:
                    self._apply_virtual_6t_waist()
                self._latestMinW = 1.0
                self._latestDampedCount = 0
                self._latestDampedSlot = -1
            else:
                # Bumpless transport across discrete reset_counter / yaw reset jump
                self._handle_reset_counter_transition()

            self._prevRmeas[0 : NUM_NODES * 9] = self._curRmeas[0 : NUM_NODES * 9]
            self._prevPhY = self._curPh[1]
            return

        # Normal continuous frame step
        self._update_stale_mute_mask()
        self._step_frontend(dt_s)
        self._step_dob_kf(dt_s)

        self._prevRmeas[0 : NUM_NODES * 9] = self._curRmeas[0 : NUM_NODES * 9]
        self._prevPhY = self._curPh[1]

    def _update_stale_mute_mask(self) -> None:
        t_s = self._clockS
        for k in range(NUM_NODES):
            ok_raw = (
                (not self._curOptical[k])
                and (not self._curAccelUntrusted[k])
                and self._curFresh[k]
                and self._curAgeMs[k] >= -0.5
                and self._curAgeMs[k] <= self._curSoftAgeLimitMs[k]
            )
            if not ok_raw:
                self._lastBadTime[k] = t_s
        warm_ok = (t_s - self._lastResetTime) >= WARMUP_S
        ok_mute = self._okMute
        for k in range(NUM_NODES):
            ok_mute[k] = warm_ok and ((t_s - self._lastBadTime[k]) > MUTE_S)
        ok_edges = self._okEdges
        sep_w = self._hasSeparateWaist
        for ei in range(NUM_KIN_EDGES):
            if (not sep_w) and (ei == 0 or ei == 1):
                ok_edges[ei] = False
            elif sep_w and ei == 8:
                ok_edges[ei] = ok_mute[0] and ok_mute[2] and ok_mute[1]
            else:
                ok_edges[ei] = ok_mute[EDGE_P[ei]] and ok_mute[EDGE_C[ei]]
        ok_edges[9] = ok_mute[2] and self._curHmdFresh

    # --- Dual-band + SVF4 frontend & star-graph L1 blame isolation ---

    def _step_frontend(self, dt_s: float) -> None:
        dt_c = _clamp(dt_s, 1e-4, GAP_RESET_S)
        t_s = self._clockS

        # 1. Fast Band (14 Hz, 60 ms)
        self._fastAw.step(self._curAw, 0, t_s, dt_s)
        self._fastVi.step(self._fastAw.y, 0, t_s, dt_s)
        self._fastR.step(self._curRmeas, 0, t_s, dt_s)
        self._fastDrLp.step(self._fastR.v, 0, t_s, dt_s)
        fast_r_v = self._fastR.v
        fast_dr_lp_y = self._fastDrLp.y
        fast_dr_hp = self._fastDrHp
        for i in range(NUM_NODES * 9):
            fast_dr_hp[i] = fast_r_v[i] - fast_dr_lp_y[i]
        self._fastC7.step(self._curPc7, 0, t_s, dt_s)
        self._fastVc7Lp.step(self._fastC7.v, 0, t_s, dt_s)
        fast_c7_v = self._fastC7.v
        fast_vc7_lp_y = self._fastVc7Lp.y
        fast_vc7_hp = self._fastVc7Hp
        for c in range(3):
            fast_vc7_hp[c] = fast_c7_v[c] - fast_vc7_lp_y[c]
        fast_aw_y = self._fastAw.y
        fast_vi_y = self._fastVi.y
        fast_max = self._fastMax
        for k in range(NUM_NODES):
            o = k * 3
            fast_max.push(k, t_s, _norm3(fast_aw_y, o))
            fast_max.push(NUM_NODES + k, t_s, _norm3(fast_vi_y, o))
        fast_max.push(18, t_s, _norm3(fast_vc7_hp, 0))
        if dt_s > 1e-4 and dt_s < GAP_RESET_S:
            dx = fast_c7_v[0] - self._prevFastVc7[0]
            dy = fast_c7_v[1] - self._prevFastVc7[1]
            dz = fast_c7_v[2] - self._prevFastVc7[2]
            ac7_fast = min(40.0, math.sqrt(dx * dx + dy * dy + dz * dz) / dt_s)
        else:
            ac7_fast = 0.0
        self._prevFastVc7[0] = fast_c7_v[0]
        self._prevFastVc7[1] = fast_c7_v[1]
        self._prevFastVc7[2] = fast_c7_v[2]
        fast_max.push(19, t_s, ac7_fast)

        self._compute_vel_band_edges(
            d_rhp=fast_dr_hp,
            vi=fast_vi_y,
            vc7_hp=fast_vc7_hp,
            max_out=fast_max.out,
            r_mom_out=self._rmomFast,
            d_min_out=self._dminFast,
            eta_out=self._etaFast,
            share_out=self._shFast,
        )

        # 14 Hz world angular velocity + low-pass + 2.2 Hz limb band + oscillation ratio
        om14 = self._om14
        rm = self._curRmeas
        arc14_norm = self._arc14Norm
        for k in range(NUM_NODES):
            m_off = k * 9
            o = k * 3
            om14[o] = (
                fast_r_v[m_off + 6] * rm[m_off + 3]
                + fast_r_v[m_off + 7] * rm[m_off + 4]
                + fast_r_v[m_off + 8] * rm[m_off + 5]
            )
            om14[o + 1] = (
                fast_r_v[m_off] * rm[m_off + 6]
                + fast_r_v[m_off + 1] * rm[m_off + 7]
                + fast_r_v[m_off + 2] * rm[m_off + 8]
            )
            om14[o + 2] = (
                fast_r_v[m_off + 3] * rm[m_off]
                + fast_r_v[m_off + 4] * rm[m_off + 1]
                + fast_r_v[m_off + 5] * rm[m_off + 2]
            )
            arc14_norm[k] = _norm3(om14, o)
        self._omCleanLp.step(om14, 0, t_s, dt_s)
        self._omLfCrit2.step(om14, 0, t_s, dt_s)
        self._arc14Lp.step(arc14_norm, 0, t_s, dt_s)
        self._net14Lp.step(om14, 0, t_s, dt_s)
        arc14_lp_y = self._arc14Lp.y
        net14_lp_y = self._net14Lp.y
        osc_ratio = self._oscRatio
        for k in range(NUM_NODES):
            arc = arc14_lp_y[k]
            net = _norm3(net14_lp_y, k * 3)
            rev = _clamp((arc - 1.15 * net) / (net + 0.50), 0.0, 1.0)
            osc_ratio[k] = _clamp(rev * _smoothstep((arc - 1.20) / 1.00), 0.0, 1.0)

        # 2. Medium Band (8 Hz, 300 ms)
        self._medAw.step(self._curAw, 0, t_s, dt_s)
        self._medVi.step(self._medAw.y, 0, t_s, dt_s)
        self._medR.step(self._curRmeas, 0, t_s, dt_s)
        self._medDrLp.step(self._medR.v, 0, t_s, dt_s)
        med_r_v = self._medR.v
        med_dr_lp_y = self._medDrLp.y
        med_dr_hp = self._medDrHp
        for i in range(NUM_NODES * 9):
            med_dr_hp[i] = med_r_v[i] - med_dr_lp_y[i]
        self._medC7.step(self._curPc7, 0, t_s, dt_s)
        self._medVc7Lp.step(self._medC7.v, 0, t_s, dt_s)
        med_c7_v = self._medC7.v
        med_vc7_lp_y = self._medVc7Lp.y
        med_vc7_hp = self._medVc7Hp
        for c in range(3):
            med_vc7_hp[c] = med_c7_v[c] - med_vc7_lp_y[c]
        med_aw_y = self._medAw.y
        med_vi_y = self._medVi.y
        med_max = self._medMax
        for k in range(NUM_NODES):
            o = k * 3
            med_max.push(k, t_s, _norm3(med_aw_y, o))
            med_max.push(NUM_NODES + k, t_s, _norm3(med_vi_y, o))
        med_max.push(18, t_s, _norm3(med_vc7_hp, 0))
        if dt_s > 1e-4 and dt_s < GAP_RESET_S:
            dx = med_c7_v[0] - self._prevMedVc7[0]
            dy = med_c7_v[1] - self._prevMedVc7[1]
            dz = med_c7_v[2] - self._prevMedVc7[2]
            ac7_med = min(40.0, math.sqrt(dx * dx + dy * dy + dz * dz) / dt_s)
        else:
            ac7_med = 0.0
        self._prevMedVc7[0] = med_c7_v[0]
        self._prevMedVc7[1] = med_c7_v[1]
        self._prevMedVc7[2] = med_c7_v[2]
        med_max.push(19, t_s, ac7_med)

        self._compute_vel_band_edges(
            d_rhp=med_dr_hp,
            vi=med_vi_y,
            vc7_hp=med_vc7_hp,
            max_out=med_max.out,
            r_mom_out=self._rmomMed,
            d_min_out=self._dminMed,
            eta_out=self._etaMed,
            share_out=self._shMed,
        )

        # 3. Slow Force Band (3 Hz SVF4)
        self._svfAw.step(self._curAw, 0, t_s, dt_s)
        self._svfR.step(self._curRmeas, 0, t_s, dt_s)
        self._svfC7.step(self._curPc7, 0, t_s, dt_s)
        svf_aw_y2 = self._svfAw.y2
        svf_max = self._svfMax
        for k in range(NUM_NODES):
            svf_max.push(k, t_s, _norm3(svf_aw_y2, k * 3))
        svf_max.push(9, t_s, min(40.0, _norm3(self._svfC7.a2Out, 0)))
        self._compute_acc_band_edges()

        # 4. Star-graph L1 coordinate descent blame isolation
        self._solve_star_cd(self._etaFast, self._shFast, 0.05, self._sFast)
        self._solve_star_cd(self._etaMed, self._shMed, 0.05, self._sMed)
        self._solve_star_cd(self._etaAcc, self._shFast, 0.25, self._sAcc)

        # 5. Smooth lying posture p_lying in [0, 1]
        self._pLyingBuf[0] = self._compute_raw_lying_prob(zero_accel=False)
        self._pLyingLp.step(self._pLyingBuf, 0, t_s, dt_s)
        p_lying = _clamp(self._pLyingLp.y[0], 0.0, 1.0)
        self._pLying = p_lying
        g_lie_torso = 1.0 - _smoothstep((p_lying - 0.50) / 0.22)
        lie_limb_mult = 1.0 + 1.8 * _smoothstep((p_lying - 0.45) / 0.30)
        self._tauScaleLie = 1.0 / (1.0 + 14.0 * _smoothstep((p_lying - 0.35) / 0.30))

        # 6. Gated spinal differential spin detector for 9T WAIST (node 1)
        u_ws = 0.0
        if self._hasSeparateWaist and self._okMute[0] and self._okMute[1] and self._okMute[2]:
            om0 = arc14_norm[0] * RAD_TO_DEG
            om1 = arc14_norm[1] * RAD_TO_DEG
            om2 = arc14_norm[2] * RAD_TO_DEG
            df0 = self._sFast[0] / DEADZONE_FAST[0]
            df2 = self._sFast[2] / DEADZONE_FAST[2]
            if (
                om1 > max(om0, om2) + 60.0
                and self._etaFast[0] > 0.04
                and self._etaFast[1] > 0.04
                and df0 < 1.0
                and df2 < 1.0
            ):
                dx = om14[3] - 0.5 * (om14[0] + om14[6])
                dy = om14[4] - 0.5 * (om14[1] + om14[7])
                dz = om14[5] - 0.5 * (om14[2] + om14[8])
                diff_wa_deg = math.sqrt(dx * dx + dy * dy + dz * dz) * RAD_TO_DEG
                d0_wspin = 145.0 + 100.0 * p_lying
                u_ws = max(0.0, diff_wa_deg - d0_wspin) / 55.0
        self._uWaistSpin[0] = u_ws

        # 7. Leaky sub-threshold CUSUM on medium band (tau = 0.35 s) + deadzone normalization
        dec_c = math.exp(-dt_s / 0.35)
        for k in range(NUM_NODES):
            if self._curOptical[k] or self._curAccelUntrusted[k]:
                self._cMed[k] = 0.0
                self._dFastN[k] = 0.0
                self._dMedN[k] = 0.0
                self._dAccN[k] = 0.0
                continue
            dfk = self._sFast[k] / DEADZONE_FAST[k]
            dmk = self._sMed[k] / DEADZONE_MED[k]
            dak = self._sAcc[k] / DEADZONE_ACC[k]
            ck = _clamp(dec_c * self._cMed[k] + (dmk - 0.78) * dt_s / 0.18, 0.0, 2.5)
            self._cMed[k] = ck
            ldiv = lie_limb_mult if k >= 3 else 1.0
            self._dFastN[k] = dfk / ldiv
            self._dMedN[k] = (dmk if dmk >= ck else ck) / ldiv
            self._dAccN[k] = dak / ldiv

        # 8. Body-frame 3-axis directional contradiction multiplier (applied before deadzone)
        self._compute_axis_weights_dual()
        if self._hasSeparateWaist:
            u_imp1 = _fast_hypot_non_neg(
                max(0.0, (self._dFastN[1] - 1.0) / 0.45),
                max(0.0, (self._dAccN[1] - 1.0) / 0.45),
            )
            u_med1 = max(0.0, self._dMedN[1] - 1.0) / 0.38
            if u_ws > max(u_imp1, u_med1):
                self._axisMult[3] = 1.0
                self._axisMult[4] = 1.0
                self._axisMult[5] = 1.0

        axis_mult = self._axisMult
        u_axis = self._uAxis
        sep_w = self._hasSeparateWaist
        for k in range(NUM_NODES):
            g_post = g_lie_torso if k < 3 else 1.0
            o = k * 3
            dfk = self._dFastN[k]
            dmk = self._dMedN[k]
            dak = self._dAccN[k]
            for a in range(3):
                am = axis_mult[o + a]
                u_imp_a = _fast_hypot_non_neg(
                    max(0.0, (dfk * am - 1.0) / 0.45),
                    max(0.0, (dak * (0.35 + 0.65 * am) - 1.0) / 0.45),
                )
                u_med_a = max(0.0, dmk * am - 1.0) / 0.38
                ua = _fast_hypot_non_neg(u_imp_a, u_med_a)
                if k == 1 and sep_w:
                    ua = _fast_hypot_non_neg(ua, u_ws)
                u_axis[o + a] = ua * g_post

        # 9. Trunk-confirmed zero-sphere jump indicator p_jump
        for k in range(NUM_NODES):
            self._aNormBuf[k] = _norm3(self._curAw, k * 3)
        self._aLpBank.step(self._aNormBuf, 0, t_s, dt_s)
        self._vyRawBuf[0] = (abs(self._curPh[1] - self._prevPhY) / dt_c) if dt_s <= 0.14 else 0.0
        self._vyLpBank.step(self._vyRawBuf, 0, t_s, dt_s)
        vy_term = (self._vyLpBank.y[0] - 0.35) / 0.50
        a_lp_y = self._aLpBank.y
        for k in range(NUM_NODES):
            self._pJumpRaw[k] = _clamp(max((a_lp_y[k] - 1.5) / 2.5, vy_term), 0.0, 1.0)
            self._svfRaw[k] = _clamp(((self._sAcc[k] / DEADZONE_ACC[k]) - 1.30) / 0.45, 0.0, 1.0)
        self._pJumpPeak.step(self._pJumpRaw, dt_s)
        self._svfHoldPeak.step(self._svfRaw, dt_s)
        pj_cur = self._pJumpPeak.cur
        svf_cur = self._svfHoldPeak.cur
        pj_trunk = pj_cur[0] if pj_cur[0] >= pj_cur[2] else pj_cur[2]
        pj_gate = _clamp((pj_trunk - 0.40) / 0.25, 0.0, 1.0)
        for k in range(NUM_NODES):
            self._pJump[k] = pj_cur[k] * (1.0 - svf_cur[k]) * pj_gate

    def _compute_raw_lying_prob(self, zero_accel: bool) -> float:
        rm = self._curRmeas
        hp_y = abs(rm[0 * 9 + 4])
        ch_y = abs(rm[2 * 9 + 4])
        th_y = 0.5 * (abs(rm[3 * 9 + 4]) + abs(rm[4 * 9 + 4]))
        h_hip = _smoothstep((0.55 - hp_y) / 0.25)
        h_ch = _smoothstep((0.80 - ch_y) / 0.35)
        h_legs = _smoothstep((0.68 - th_y) / 0.28)
        up_veto = _smoothstep((hp_y - 0.65) / 0.15) * _smoothstep((th_y - 0.65) / 0.15)
        if zero_accel:
            a_torso = 0.0
        else:
            svf_y2 = self._svfAw.y2
            a_torso = 0.5 * (_norm3(svf_y2, 0) + _norm3(svf_y2, 6))
        ratio = a_torso / 4.5
        return h_hip * max(h_ch, 0.85 * h_legs) * (1.0 - up_veto) * math.exp(-(ratio * ratio))

    def _compute_vel_band_edges(
        self,
        d_rhp: list[float],
        vi: list[float],
        vc7_hp: list[float],
        max_out: list[float],
        r_mom_out: list[float],
        d_min_out: list[float],
        eta_out: list[float],
        share_out: list[float],
    ) -> None:
        u_edge = self._uEdge
        ok_edges = self._okEdges
        for ei in range(NUM_KIN_EDGES):
            p = EDGE_P[ei]
            c = EDGE_C[ei]
            u_off = ei * 6
            rp_off = p * 9
            rc_off = c * 9
            up0 = u_edge[u_off]
            up1 = u_edge[u_off + 1]
            up2 = u_edge[u_off + 2]
            uc0 = u_edge[u_off + 3]
            uc1 = u_edge[u_off + 4]
            uc2 = u_edge[u_off + 5]

            vrpx = d_rhp[rp_off] * up0 + d_rhp[rp_off + 1] * up1 + d_rhp[rp_off + 2] * up2
            vrpy = d_rhp[rp_off + 3] * up0 + d_rhp[rp_off + 4] * up1 + d_rhp[rp_off + 5] * up2
            vrpz = d_rhp[rp_off + 6] * up0 + d_rhp[rp_off + 7] * up1 + d_rhp[rp_off + 8] * up2

            vrcx = d_rhp[rc_off] * uc0 + d_rhp[rc_off + 1] * uc1 + d_rhp[rc_off + 2] * uc2
            vrcy = d_rhp[rc_off + 3] * uc0 + d_rhp[rc_off + 4] * uc1 + d_rhp[rc_off + 5] * uc2
            vrcz = d_rhp[rc_off + 6] * uc0 + d_rhp[rc_off + 7] * uc1 + d_rhp[rc_off + 8] * uc2

            vp_off = p * 3
            vc_off = c * 3
            inv_sc = 1.0 / EDGE_SCALE[ei]
            dvx = ((vrpx - vrcx) - (vi[vc_off] - vi[vp_off])) * inv_sc
            dvy = ((vrpy - vrcy) - (vi[vc_off + 1] - vi[vp_off + 1])) * inv_sc
            dvz = ((vrpz - vrcz) - (vi[vc_off + 2] - vi[vp_off + 2])) * inv_sc

            mp = max_out[p]
            mc = max_out[c]
            mnp = max_out[NUM_NODES + p]
            mnc = max_out[NUM_NODES + c]
            dm = 1.0 + 0.45 * (mp if mp <= mc else mc) + 3.0 * (mnp if mnp <= mnc else mnc)
            r_off = ei * 3
            r_mom_out[r_off] = dvx
            r_mom_out[r_off + 1] = dvy
            r_mom_out[r_off + 2] = dvz
            d_min_out[ei] = dm
            eta_out[ei] = (math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz) / dm) if ok_edges[ei] else 0.0
            np2 = vrpx * vrpx + vrpy * vrpy + vrpz * vrpz + 1e-4
            nc2 = vrcx * vrcx + vrcy * vrcy + vrcz * vrcz + 1e-4
            share_out[ei] = np2 / (np2 + nc2)

        # Edge 9: CHEST -> C7
        r2_off = 2 * 9
        uch = self._uChTop
        vrchx = d_rhp[r2_off] * uch[0] + d_rhp[r2_off + 1] * uch[1] + d_rhp[r2_off + 2] * uch[2]
        vrchy = d_rhp[r2_off + 3] * uch[0] + d_rhp[r2_off + 4] * uch[1] + d_rhp[r2_off + 5] * uch[2]
        vrchz = d_rhp[r2_off + 6] * uch[0] + d_rhp[r2_off + 7] * uch[1] + d_rhp[r2_off + 8] * uch[2]
        v2_off = 2 * 3
        dv9x = (vi[v2_off] + vrchx) - vc7_hp[0]
        dv9y = (vi[v2_off + 1] + vrchy) - vc7_hp[1]
        dv9z = (vi[v2_off + 2] + vrchz) - vc7_hp[2]
        dm9 = 1.0 + 0.45 * min(max_out[2], max_out[19]) + 3.0 * min(max_out[NUM_NODES + 2], max_out[18])
        r_mom_out[9 * 3] = dv9x
        r_mom_out[9 * 3 + 1] = dv9y
        r_mom_out[9 * 3 + 2] = dv9z
        d_min_out[9] = dm9
        eta_out[9] = (math.sqrt(dv9x * dv9x + dv9y * dv9y + dv9z * dv9z) / dm9) if ok_edges[9] else 0.0
        share_out[9] = 0.0

    def _compute_acc_band_edges(self) -> None:
        af = self._svfAw.y2
        kf = self._svfR.a2Out
        ac7 = self._svfC7.a2Out
        u_edge = self._uEdge
        ok_edges = self._okEdges
        svf_out = self._svfMax.out
        eta_acc = self._etaAcc

        for ei in range(NUM_KIN_EDGES):
            if not ok_edges[ei]:
                eta_acc[ei] = 0.0
                continue
            p = EDGE_P[ei]
            c = EDGE_C[ei]
            u_off = ei * 6
            up0 = u_edge[u_off]
            up1 = u_edge[u_off + 1]
            up2 = u_edge[u_off + 2]
            uc0 = u_edge[u_off + 3]
            uc1 = u_edge[u_off + 4]
            uc2 = u_edge[u_off + 5]
            ap_off = p * 3
            ac_off = c * 3
            kp_off = p * 9
            kc_off = c * 9
            err_sq = 0.0
            for row in range(3):
                kp_r = kp_off + row * 3
                kc_r = kc_off + row * 3
                ap = af[ap_off + row] + kf[kp_r] * up0 + kf[kp_r + 1] * up1 + kf[kp_r + 2] * up2
                ac = af[ac_off + row] + kf[kc_r] * uc0 + kf[kc_r + 1] * uc1 + kf[kc_r + 2] * uc2
                d = ac - ap
                err_sq += d * d
            dm3 = 1.0 + 0.15 * min(svf_out[p], svf_out[c])
            eta_acc[ei] = (math.sqrt(err_sq) / EDGE_SCALE[ei]) / dm3

        if ok_edges[9]:
            k2_off = 2 * 9
            uch = self._uChTop
            err_sq = 0.0
            for row in range(3):
                k_r = k2_off + row * 3
                ach = af[6 + row] + kf[k_r] * uch[0] + kf[k_r + 1] * uch[1] + kf[k_r + 2] * uch[2]
                d = ach - ac7[row]
                err_sq += d * d
            dm39 = 1.0 + 0.15 * min(svf_out[2], svf_out[9])
            eta_acc[9] = math.sqrt(err_sq) / dm39
        else:
            eta_acc[9] = 0.0

    def _weighted_median_n(self, n: int) -> float:
        wm_v = self._wmV
        wm_w = self._wmW
        for i in range(1, n):
            kv = wm_v[i]
            kw = wm_w[i]
            j = i - 1
            while j >= 0 and wm_v[j] > kv:
                wm_v[j + 1] = wm_v[j]
                wm_w[j + 1] = wm_w[j]
                j -= 1
            wm_v[j + 1] = kv
            wm_w[j + 1] = kw
        tot = 0.0
        for i in range(n):
            tot += wm_w[i]
        half = 0.5 * tot
        cw = 0.0
        for i in range(n):
            cw += wm_w[i]
            if cw >= half:
                return wm_v[i]
        return wm_v[n - 1]

    def _solve_star_cd(
        self,
        edge_r: list[float],
        share: list[float],
        leaf_gate_thr: float,
        s_out: list[float],
    ) -> None:
        for k in range(NUM_NODES):
            s_out[k] = 0.0
        ok = self._okEdges
        sep_w = self._hasSeparateWaist
        w0 = 1.0 if ok[0] else 0.01
        w1 = 1.0 if ok[1] else 0.01
        w2 = 0.9 if ok[2] else 0.01
        w3 = 0.9 if ok[3] else 0.01
        w4 = 1.0 if ok[4] else 0.01
        w5 = 1.0 if ok[5] else 0.01
        w8 = (1.0 if not sep_w else 0.9) if ok[8] else 0.01
        w9 = 1.0 if ok[9] else 0.01
        lam_std = 0.85
        lam_hp6 = 1.05
        wm_v = self._wmV
        wm_w = self._wmW

        for _ in range(3):
            if sep_w:
                wm_v[0] = 0.0
                wm_w[0] = lam_std
                wm_v[1] = max(0.0, edge_r[1] - s_out[1])
                wm_w[1] = w1
                wm_v[2] = max(0.0, edge_r[8] - s_out[0])
                wm_w[2] = w8
                wm_v[3] = edge_r[9]
                wm_w[3] = w9
                s_out[2] = self._weighted_median_n(4)

                wm_v[0] = 0.0
                wm_w[0] = lam_std
                wm_v[1] = max(0.0, edge_r[0] - s_out[0])
                wm_w[1] = w0
                wm_v[2] = max(0.0, edge_r[1] - s_out[2])
                wm_w[2] = w1
                s_out[1] = self._weighted_median_n(3)

                wm_v[0] = 0.0
                wm_w[0] = lam_std
                wm_v[1] = max(0.0, edge_r[0] - s_out[1])
                wm_w[1] = w0
                wm_v[2] = max(0.0, edge_r[2] - s_out[3])
                wm_w[2] = w2
                wm_v[3] = max(0.0, edge_r[3] - s_out[4])
                wm_w[3] = w3
                wm_v[4] = max(0.0, edge_r[8] - s_out[2])
                wm_w[4] = w8
                s_out[0] = self._weighted_median_n(5)
            else:
                wm_v[0] = 0.0
                wm_w[0] = lam_std
                wm_v[1] = max(0.0, edge_r[8] - s_out[0])
                wm_w[1] = w8
                wm_v[2] = edge_r[9]
                wm_w[2] = w9
                s_out[2] = self._weighted_median_n(3)

                s_out[1] = 0.0

                wm_v[0] = 0.0
                wm_w[0] = lam_hp6
                wm_v[1] = max(0.0, edge_r[2] - s_out[3])
                wm_w[1] = w2
                wm_v[2] = max(0.0, edge_r[3] - s_out[4])
                wm_w[2] = w3
                wm_v[3] = max(0.0, edge_r[8] - s_out[2])
                wm_w[3] = w8
                s_out[0] = self._weighted_median_n(4)

            wm_v[0] = 0.0
            wm_w[0] = lam_std
            wm_v[1] = max(0.0, edge_r[2] - s_out[0])
            wm_w[1] = w2
            wm_v[2] = max(0.0, edge_r[4] - s_out[5])
            wm_w[2] = w4
            s_out[3] = self._weighted_median_n(3)

            wm_v[0] = 0.0
            wm_w[0] = lam_std
            wm_v[1] = max(0.0, edge_r[3] - s_out[0])
            wm_w[1] = w3
            wm_v[2] = max(0.0, edge_r[5] - s_out[6])
            wm_w[2] = w5
            s_out[4] = self._weighted_median_n(3)

            u4 = max(0.0, edge_r[4] - s_out[3])
            u5 = max(0.0, edge_r[5] - s_out[4])
            if s_out[3] > leaf_gate_thr:
                g5 = _clamp(1.0 - s_out[3] / max(edge_r[4], 1e-3), 0.0, 1.0) * (1.0 - share[4])
            else:
                g5 = 1.0
            if s_out[4] > leaf_gate_thr:
                g6 = _clamp(1.0 - s_out[4] / max(edge_r[5], 1e-3), 0.0, 1.0) * (1.0 - share[5])
            else:
                g6 = 1.0
            s_out[5] = (u4 * _clamp(1.3 * (1.0 - share[4]), 0.15, 1.0) * g5) if ok[4] else 0.0
            s_out[6] = (u5 * _clamp(1.3 * (1.0 - share[5]), 0.15, 1.0) * g6) if ok[5] else 0.0

        s_out[7] = max(0.0, edge_r[6] - 0.5 * s_out[2]) if ok[6] else 0.0
        s_out[8] = max(0.0, edge_r[7] - 0.5 * s_out[2]) if ok[7] else 0.0

    def _compute_axis_weights_dual(self) -> None:
        axis_mult = self._axisMult
        for i in range(NUM_NODES * 3):
            axis_mult[i] = 1.0
        rm = self._curRmeas
        ok_edges = self._okEdges
        inc_cnt = self._nodeIncCount
        inc_edge = self._nodeIncEdge
        inc_nb = self._nodeIncNb
        inc_uhat = self._nodeIncUHat
        sep_w = self._hasSeparateWaist

        for k in range(NUM_NODES):
            if (not sep_w) and k == 1:
                continue
            use_fast = self._sFast[k] >= 0.85 * self._sMed[k]
            if use_fast:
                r_mom = self._rmomFast
                d_min = self._dminFast
                eta = self._etaFast
                s_use = self._sFast
            else:
                r_mom = self._rmomMed
                d_min = self._dminMed
                eta = self._etaMed
                s_use = self._sMed

            gx = 0.0
            gy = 0.0
            gz = 0.0
            e_sum = 0.0
            rm_off = k * 9
            cnt = inc_cnt[k]
            for idx in range(cnt):
                slot = k * 4 + idx
                ei = inc_edge[slot]
                if not ok_edges[ei]:
                    continue
                eta_ei = eta[ei]
                if eta_ei <= 1e-4:
                    continue
                nb = inc_nb[slot]
                s_nb = s_use[nb] if nb >= 0 else 0.0
                w_ie = _clamp((eta_ei - s_nb) / max(eta_ei, 1e-4), 0.0, 1.0)
                if w_ie <= 0.0:
                    continue

                inv_dm = 1.0 / max(d_min[ei], 1e-4)
                e_off = ei * 3
                rx = r_mom[e_off] * inv_dm
                ry = r_mom[e_off + 1] * inv_dm
                rz = r_mom[e_off + 2] * inv_dm

                # Body-frame residual r_b = R_meas[k]^T * rn[ei]
                rbx = rm[rm_off] * rx + rm[rm_off + 3] * ry + rm[rm_off + 6] * rz
                rby = rm[rm_off + 1] * rx + rm[rm_off + 4] * ry + rm[rm_off + 7] * rz
                rbz = rm[rm_off + 2] * rx + rm[rm_off + 5] * ry + rm[rm_off + 8] * rz

                u_off = slot * 3
                ux = inc_uhat[u_off]
                uy = inc_uhat[u_off + 1]
                uz = inc_uhat[u_off + 2]

                gx += w_ie * (uy * rbz - uz * rby)
                gy += w_ie * (uz * rbx - ux * rbz)
                gz += w_ie * (ux * rby - uy * rbx)
                e_sum += w_ie * eta_ei

            g_mag = math.sqrt(gx * gx + gy * gy + gz * gz)
            inv_g = 1.0 / max(g_mag, 1e-6)
            obs = _clamp(g_mag / max(e_sum, 1e-4), 0.0, 1.0)
            one_minus_obs = 1.0 - obs
            a_off = k * 3
            axis_mult[a_off] = obs * max(abs(gx) * inv_g, C_ISO) + one_minus_obs
            axis_mult[a_off + 1] = obs * max(abs(gy) * inv_g, C_ISO) + one_minus_obs
            axis_mult[a_off + 2] = obs * max(abs(gz) * inv_g, C_ISO) + one_minus_obs

    # --- Reset-counter rotation transport & coupled SO(3) DOB-KF ---

    def _handle_reset_counter_transition(self) -> None:
        topo = TREE_TOPO_9T if self._hasSeparateWaist else TREE_TOPO_6T
        damped_cnt = 0
        worst_slot = -1
        max_phi_norm = 0.0

        for k in topo:
            m_off = k * 9
            o = k * 3
            if (not self._curOptical[k]) and (not self._inDz[k]) and self._pLying < 0.50:
                # Transport R_true[k] across discrete yaw/mounting jump: (R_meas * R_meas_prev^T) * R_true
                _mul_mat3_abt(self._curRmeas, m_off, self._prevRmeas, m_off, self._tmpM3A)
                _mul_mat3(self._tmpM3A, 0, self._rTrue, m_off, self._tmpM3B)
                self._orthonormalize_mat3_into(self._tmpM3B, self._rTrue, m_off)
                self._rEst[m_off : m_off + 9] = self._rTrue[m_off : m_off + 9]
                _mat3_to_quat_wxyz(self._rTrue, m_off, self._tmpQ4A)
                self._store_aligned_quat_est(k, self._tmpQ4A)
                for a in range(3):
                    idx = o + a
                    if self._rhoOsc[idx] > 1.5:
                        self._rhoOsc[idx] = 1.5
                    if self._rhoHold[idx] > 1.5:
                        self._rhoHold[idx] = 1.5
                self._slotDamped[k] = True
                damped_cnt += 1
                p_norm = _norm3(self._phiHold, o) + _norm3(self._phiOsc, o)
                if p_norm > max_phi_norm:
                    max_phi_norm = p_norm
                    worst_slot = k
            else:
                self._rTrue[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
                self._rEst[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
                self._qEstX[k] = self._qMeasX[k]
                self._qEstY[k] = self._qMeasY[k]
                self._qEstZ[k] = self._qMeasZ[k]
                self._qEstW[k] = self._qMeasW[k]
                for a in range(3):
                    idx = o + a
                    self._phiHold[idx] = 0.0
                    self._phiOsc[idx] = 0.0
                    self._vOsc[idx] = 0.0
                    self._phiLp[idx] = 0.0
                    self._p11[idx] = P1_MIN
                    self._p12[idx] = 0.0
                    self._p22[idx] = 0.0
                    self._rhoOsc[idx] = 0.0
                    self._rhoHold[idx] = 0.0
                    self._wStPrev[idx] = 1.0
                self._inDz[k] = True
                self._slotDamped[k] = False
            self._omTrue[o] = 0.0
            self._omTrue[o + 1] = 0.0
            self._omTrue[o + 2] = 0.0
            self._curW[k] = 1.0

        if not self._hasSeparateWaist:
            self._apply_virtual_6t_waist()
        self._latestMinW = 1.0
        self._latestDampedCount = damped_cnt
        self._latestDampedSlot = worst_slot if damped_cnt > 0 else -1

    def _step_dob_kf(self, dt_s: float) -> None:
        sep_w = self._hasSeparateWaist
        topo = TREE_TOPO_9T if sep_w else TREE_TOPO_6T
        par_map = TREE_PAR_9T if sep_w else TREE_PAR_6T
        edge_map = TREE_EDGE_9T if sep_w else TREE_EDGE_6T
        topo_len = len(topo)

        # 1. Update per-axis asymmetric disturbance envelopes rhoOsc & rhoHold
        dec_att = math.exp(-dt_s / TAU_ATT)
        tau_scale_lie = self._tauScaleLie
        tau_rel_osc_base = max(0.05, TAU_REL_OSC * tau_scale_lie)
        tau_rel_hold_base = max(0.06, TAU_REL_HOLD * tau_scale_lie)
        dec_rel_osc_base = math.exp(-dt_s / tau_rel_osc_base)
        dec_rel_hold_base = math.exp(-dt_s / tau_rel_hold_base)

        arc14_lp_y = self._arc14Lp.y
        osc_ratio = self._oscRatio
        u_axis = self._uAxis
        rho_osc = self._rhoOsc
        rho_hold = self._rhoHold
        q_osc_node = self._qOscNode
        q_hold_node = self._qHoldNode
        s_node = self._sNode
        in_dz = self._inDz

        all_clean = True
        for k in topo:
            o = k * 3
            osc_k = osc_ratio[k]
            if k >= 3:
                sprint_rel = 1.0 + 7.0 * _smoothstep((arc14_lp_y[k] - 3.8) / 2.2)
                dec_rel_osc_k = math.exp(-dt_s / max(0.012, tau_rel_osc_base / sprint_rel))
                dec_rel_hold_k = math.exp(-dt_s / max(0.018, tau_rel_hold_base / sprint_rel))
            else:
                dec_rel_osc_k = dec_rel_osc_base
                dec_rel_hold_k = dec_rel_hold_base
            hold_weight = 1.0 - _smoothstep((osc_k - 0.15) / 0.45)

            r_max_k = 0.0
            for a in range(3):
                idx_a = o + a
                ua = u_axis[idx_a]
                rt = min(RHO_MAX, math.log1p(ALPHA_R * ua * ua))
                rt_osc = osc_k * rt
                rt_hold = hold_weight * rt

                prev_ro = rho_osc[idx_a]
                prev_rh = rho_hold[idx_a]
                ro = rt_osc + (prev_ro - rt_osc) * (dec_att if rt_osc > prev_ro else dec_rel_osc_k)
                rh = rt_hold + (prev_rh - rt_hold) * (dec_att if rt_hold > prev_rh else dec_rel_hold_k)
                if ro < 1e-4 and rt_osc == 0.0:
                    ro = 0.0
                if rh < 1e-4 and rt_hold == 0.0:
                    rh = 0.0
                rho_osc[idx_a] = ro
                rho_hold[idx_a] = rh

                q_osc_node[idx_a] = (Q_OSC0 * math.expm1(ro)) if ro > 0.0 else 0.0
                q_hold_node[idx_a] = (Q_HOLD0 * math.expm1(rh)) if rh > 0.0 else 0.0
                if ro > r_max_k:
                    r_max_k = ro
                if rh > r_max_k:
                    r_max_k = rh
            s_node[k] = math.exp(-r_max_k)
            if not (in_dz[k] and r_max_k == 0.0):
                all_clean = False

        # Exact 0.00 ms deadzone shortcut across whole tree when clean
        if all_clean:
            om_clean_y = self._omCleanLp.y
            for k in topo:
                m_off = k * 9
                o = k * 3
                self._rTrue[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
                self._rEst[m_off : m_off + 9] = self._curRmeas[m_off : m_off + 9]
                self._qEstX[k] = self._qMeasX[k]
                self._qEstY[k] = self._qMeasY[k]
                self._qEstZ[k] = self._qMeasZ[k]
                self._qEstW[k] = self._qMeasW[k]
                self._omTrue[o] = om_clean_y[o]
                self._omTrue[o + 1] = om_clean_y[o + 1]
                self._omTrue[o + 2] = om_clean_y[o + 2]
                self._p11[o] = P1_MIN
                self._p11[o + 1] = P1_MIN
                self._p11[o + 2] = P1_MIN
                self._p12[o] = 0.0
                self._p12[o + 1] = 0.0
                self._p12[o + 2] = 0.0
                self._p22[o] = 0.0
                self._p22[o + 1] = 0.0
                self._p22[o + 2] = 0.0
                self._wStPrev[o] = 1.0
                self._wStPrev[o + 1] = 1.0
                self._wStPrev[o + 2] = 1.0
                self._curW[k] = 1.0
                self._slotDamped[k] = False
            if not sep_w:
                self._apply_virtual_6t_waist()
            self._latestMinW = 1.0
            self._latestDampedCount = 0
            self._latestDampedSlot = -1
            return

        # 2. Predict states & build 3x3 tree information system (schurA, schurB)
        ed_osc = math.exp(-ALP_OSC * dt_s)
        cs_osc = math.cos(WD_OSC * dt_s)
        sn_osc = math.sin(WD_OSC * dt_s)
        c_pp = ed_osc * (cs_osc + (ALP_OSC / WD_OSC) * sn_osc)
        c_pv = ed_osc * (sn_osc / WD_OSC)
        c_vp = ed_osc * (-(W0_OSC2 / WD_OSC) * sn_osc)
        c_vv = ed_osc * (cs_osc - (ALP_OSC / WD_OSC) * sn_osc)

        beta_trunk = math.exp(-dt_s / 0.025)
        beta_limb = math.exp(-dt_s / 0.065)
        max_hold_step = OMEGA_REC * dt_s
        dec_po_free = math.exp(-dt_s / 0.030)
        dec_vo_free = math.exp(-dt_s / 0.020)
        limb_cov_decay = math.exp(-dt_s / 0.025)

        w_sum_node = self._wSumNode
        edge_w_eff = self._edgeWEff
        for k in range(NUM_NODES):
            w_sum_node[k] = 0.0
            edge_w_eff[k] = 0.0
        for ti in range(1, topo_len):
            c = topo[ti]
            p = par_map[c]
            ei = edge_map[c]
            if ei == 6 and not self._hasLeftArm:
                we_base = 0.0
            elif ei == 7 and not self._hasRightArm:
                we_base = 0.0
            else:
                we_base = EDGE_W_DIFF[ei]
            if ei == 0 or ei == 1 or ei == 8:
                sp = s_node[p]
                sc = s_node[c]
                we_eff = we_base * (0.20 + 0.80 * (sp if sp >= sc else sc))
            else:
                we_eff = we_base
            edge_w_eff[c] = we_eff
            w_sum_node[p] += we_eff
            w_sum_node[c] += we_eff

        om14 = self._om14
        om_clean_y = self._omCleanLp.y
        om_lf_y = self._omLfCrit2.y
        om_true = self._omTrue
        p_jump = self._pJump
        phi_osc = self._phiOsc
        v_osc = self._vOsc
        phi_hold = self._phiHold
        phi_osc_pred = self._phiOscPred
        v_osc_pred = self._vOscPred
        phi_hold_pred = self._phiHoldPred
        r_true = self._rTrue
        r_true_pred = self._rTruePred
        r_tgt_arr = self._rTgtArr
        cur_rmeas = self._curRmeas
        p11 = self._p11
        p12 = self._p12
        p22 = self._p22
        p11_m = self._p11M
        p12_m = self._p12M
        p22_m = self._p22M
        k_true_arr = self._kTrueArr
        w_st_prev = self._wStPrev
        schur_a = self._schurA
        schur_b = self._schurB
        tmp_m3a = self._tmpM3A
        tmp_m3b = self._tmpM3B
        tmp_m3c = self._tmpM3C
        tmp_lam = self._tmpLam
        tmp_v3a = self._tmpV3A
        tmp_v3b = self._tmpV3B

        for k in topo:
            o = k * 3
            m_off = k * 9
            has_q = (
                q_osc_node[o]
                + q_osc_node[o + 1]
                + q_osc_node[o + 2]
                + q_hold_node[o]
                + q_hold_node[o + 1]
                + q_hold_node[o + 2]
            ) > 0.0
            self._nodeQDistActive[k] = has_q

            om14x = om14[o]
            om14y = om14[o + 1]
            om14z = om14[o + 2]
            om_spd2 = om14x * om14x + om14y * om14y + om14z * om14z
            om14_spd = math.sqrt(om_spd2)

            if k < 3:
                bv = beta_trunk
                if in_dz[k]:
                    om_eff_x = om_clean_y[o]
                    om_eff_y = om_clean_y[o + 1]
                    om_eff_z = om_clean_y[o + 2]
                else:
                    om_eff_x = om_true[o]
                    om_eff_y = om_true[o + 1]
                    om_eff_z = om_true[o + 2]
            else:
                bv = beta_limb
                sk = s_node[k]
                if in_dz[k]:
                    om_eff_x = sk * om_clean_y[o]
                    om_eff_y = sk * om_clean_y[o + 1]
                    om_eff_z = sk * om_clean_y[o + 2]
                else:
                    one_minus_sk = 1.0 - sk
                    om_eff_x = one_minus_sk * om_true[o] + sk * om_clean_y[o]
                    om_eff_y = one_minus_sk * om_true[o + 1] + sk * om_clean_y[o + 1]
                    om_eff_z = one_minus_sk * om_true[o + 2] + sk * om_clean_y[o + 2]
                r_max_o = max(rho_osc[o], rho_osc[o + 1], rho_osc[o + 2])
                dist_osc = _smoothstep((r_max_o - 0.90) / 0.80)
                swing_guard = 1.0 - _smoothstep((max(om14_spd, arc14_lp_y[k]) - 5.5) / 2.2)
                blend_lf = p_jump[k] * osc_ratio[k] * dist_osc * swing_guard
                if blend_lf > 0.01:
                    one_minus_bl = 1.0 - blend_lf
                    om_eff_x = one_minus_bl * om_eff_x + blend_lf * om_lf_y[o]
                    om_eff_y = one_minus_bl * om_eff_y + blend_lf * om_lf_y[o + 1]
                    om_eff_z = one_minus_bl * om_eff_z + blend_lf * om_lf_y[o + 2]

            dp_x = bv * om_eff_x * dt_s
            dp_y = bv * om_eff_y * dt_s
            dp_z = bv * om_eff_z * dt_s
            _exp_so3_into(dp_x, dp_y, dp_z, tmp_m3a)
            _mul_mat3(tmp_m3a, 0, r_true, m_off, r_true_pred, m_off)

            # Fossen 2nd-order oscillator propagation when driven; critically damped decay otherwise
            for a in range(3):
                idx_a = o + a
                po = phi_osc[idx_a]
                vo = v_osc[idx_a]
                if q_osc_node[idx_a] > 0.5 and u_axis[idx_a] > 1e-6:
                    phi_osc_pred[idx_a] = c_pp * po + c_pv * vo
                    v_osc_pred[idx_a] = c_vp * po + c_vv * vo
                else:
                    phi_osc_pred[idx_a] = dec_po_free * po
                    v_osc_pred[idx_a] = dec_vo_free * vo

            # Conditioned OU static-hold propagation for phi_hold
            calm_hold = math.exp(-om_spd2 / (0.55 * 0.55))
            osc_k = osc_ratio[k]
            ph_ox = phi_hold[o]
            ph_oy = phi_hold[o + 1]
            ph_oz = phi_hold[o + 2]
            ph_nrm = math.sqrt(ph_ox * ph_ox + ph_oy * ph_oy + ph_oz * ph_oz)
            hold_gate = _smoothstep((ph_nrm - 0.12) / 0.12)
            base_hold_up = 0.22 + (TAU_HOLD_UP - 0.22) * hold_gate
            tau_hold_eff = max(
                0.08,
                base_hold_up
                * tau_scale_lie
                * (0.16 + 0.84 * calm_hold * (1.0 - 0.85 * osc_k))
                * (1.0 - 0.82 * p_jump[k]),
            )
            a_h = math.exp(-dt_s / tau_hold_eff)
            php_x = a_h * ph_ox
            php_y = a_h * ph_oy
            php_z = a_h * ph_oz
            if not has_q:
                dph_x = php_x - ph_ox
                dph_y = php_y - ph_oy
                dph_z = php_z - ph_oz
                dph_nrm = math.sqrt(dph_x * dph_x + dph_y * dph_y + dph_z * dph_z)
                if dph_nrm > max_hold_step:
                    sc_h = max_hold_step / dph_nrm
                    php_x = ph_ox + sc_h * dph_x
                    php_y = ph_oy + sc_h * dph_y
                    php_z = ph_oz + sc_h * dph_z
            phi_hold_pred[o] = php_x
            phi_hold_pred[o + 1] = php_y
            phi_hold_pred[o + 2] = php_z

            pd_x = phi_osc_pred[o] + php_x
            pd_y = phi_osc_pred[o + 1] + php_y
            pd_z = phi_osc_pred[o + 2] + php_z
            _exp_so3_into(-pd_x, -pd_y, -pd_z, tmp_m3a)
            _mul_mat3(cur_rmeas, m_off, tmp_m3a, 0, r_tgt_arr, m_off)
            _mul_mat3_abt(r_tgt_arr, m_off, r_true, m_off, tmp_m3b)
            _log_so3_into(tmp_m3b, tmp_v3a)  # e_tgt

            # 2x2 covariance predict & effective per-axis precision gam
            a_eff = 0.6 * a_h + 0.4 * ed_osc
            a_eff2 = a_eff * a_eff
            if k >= 3:
                ex_om = max(0.0, max(om14_spd, arc14_lp_y[k]) - 4.2)
                q_tr_eff = Q_TRUE + 10.0 * p_jump[k] + 0.80 * ex_om * ex_om
            else:
                q_tr_eff = Q_TRUE
            lam_p = 1.0e4 if (in_dz[k] and not has_q) else LAM_PRIOR[k]
            lam_tot_k = lam_p + w_sum_node[k]

            for a in range(3):
                idx_a = o + a
                qd_a = q_osc_node[idx_a] + q_hold_node[idx_a]
                p11ma = _clamp(p11[idx_a] + q_tr_eff * dt_s, P1_MIN, P1_MAX)
                if k >= 3 and u_axis[idx_a] <= 1e-6 and arc14_lp_y[k] > 3.8 and rho_hold[idx_a] < 0.8:
                    p22ma = _clamp(p22[idx_a] * limb_cov_decay, 0.0, P2_MAX)
                else:
                    p22ma = _clamp(a_eff2 * p22[idx_a] + qd_a * dt_s, 0.0, P2_MAX)
                lim12 = 0.85 * (p11ma if p11ma <= p22ma else p22ma)
                p12ma = _clamp(a_eff * p12[idx_a], -lim12, lim12)
                p11_m[idx_a] = p11ma
                p12_m[idx_a] = p12ma
                p22_m[idx_a] = p22ma

                if in_dz[k] and not has_q:
                    tmp_v3b[a] = 1.0e6 * dt_s
                    k_true_arr[idx_a] = 1.0
                elif qd_a == 0.0:
                    tmp_v3b[a] = max(450.0 * dt_s, 18.0 * lam_tot_k)
                    k_true_arr[idx_a] = 1.0
                else:
                    s_a = p11ma + 2.0 * p12ma + p22ma + R_EPS
                    kt_a = _clamp((p11ma + p12ma) / s_a, K_TRUE_MIN, 1.0)
                    k_true_arr[idx_a] = kt_a
                    tmp_v3b[a] = max(
                        0.35 * dt_s,
                        (kt_a / max(1.0 - kt_a, 1e-4)) * lam_tot_k * w_st_prev[idx_a],
                    )

            _rot_diag_world_into(r_true_pred, m_off, tmp_v3b[0], tmp_v3b[1], tmp_v3b[2], tmp_lam)
            schur_a[m_off] = tmp_lam[0] + lam_p
            schur_a[m_off + 1] = tmp_lam[1]
            schur_a[m_off + 2] = tmp_lam[2]
            schur_a[m_off + 3] = tmp_lam[3]
            schur_a[m_off + 4] = tmp_lam[4] + lam_p
            schur_a[m_off + 5] = tmp_lam[5]
            schur_a[m_off + 6] = tmp_lam[6]
            schur_a[m_off + 7] = tmp_lam[7]
            schur_a[m_off + 8] = tmp_lam[8] + lam_p

            et0 = tmp_v3a[0]
            et1 = tmp_v3a[1]
            et2 = tmp_v3a[2]
            schur_b[o] = lam_p * dp_x + tmp_lam[0] * et0 + tmp_lam[1] * et1 + tmp_lam[2] * et2
            schur_b[o + 1] = lam_p * dp_y + tmp_lam[3] * et0 + tmp_lam[4] * et1 + tmp_lam[5] * et2
            schur_b[o + 2] = lam_p * dp_z + tmp_lam[6] * et0 + tmp_lam[7] * et1 + tmp_lam[8] * et2

        # 3. Single-pass O(N) coupled 3x3 SPD tree elimination (Leaf->Root & Root->Leaf)
        for ti in range(1, topo_len):
            c = topo[ti]
            p = par_map[c]
            we_eff = edge_w_eff[c]
            ap_off = p * 9
            ac_off = c * 9
            schur_a[ap_off] += we_eff
            schur_a[ap_off + 4] += we_eff
            schur_a[ap_off + 8] += we_eff
            schur_a[ac_off] += we_eff
            schur_a[ac_off + 4] += we_eff
            schur_a[ac_off + 8] += we_eff

        schur_z_msg = self._schurZMsg
        schur_m_msg = self._schurMMsg
        for ti in range(topo_len - 1, 0, -1):
            c = topo[ti]
            p = par_map[c]
            we_eff = edge_w_eff[c]
            self._solve_spd3_vec_and_mat(c, we_eff)
            ap_off = p * 9
            bp_off = p * 3
            mc_off = c * 9
            zc_off = c * 3
            schur_b[bp_off] += we_eff * schur_z_msg[zc_off]
            schur_b[bp_off + 1] += we_eff * schur_z_msg[zc_off + 1]
            schur_b[bp_off + 2] += we_eff * schur_z_msg[zc_off + 2]
            for j in range(9):
                schur_a[ap_off + j] -= we_eff * schur_m_msg[mc_off + j]

        root = topo[0]
        self._solve_spd3_vec(root)
        schur_x_sol = self._schurXSol
        for ti in range(1, topo_len):
            c = topo[ti]
            p = par_map[c]
            xp_off = p * 3
            xp0 = schur_x_sol[xp_off]
            xp1 = schur_x_sol[xp_off + 1]
            xp2 = schur_x_sol[xp_off + 2]
            mc_off = c * 9
            zc_off = c * 3
            xc_off = c * 3
            schur_x_sol[xc_off] = (
                schur_z_msg[zc_off]
                + schur_m_msg[mc_off] * xp0
                + schur_m_msg[mc_off + 1] * xp1
                + schur_m_msg[mc_off + 2] * xp2
            )
            schur_x_sol[xc_off + 1] = (
                schur_z_msg[zc_off + 1]
                + schur_m_msg[mc_off + 3] * xp0
                + schur_m_msg[mc_off + 4] * xp1
                + schur_m_msg[mc_off + 5] * xp2
            )
            schur_x_sol[xc_off + 2] = (
                schur_z_msg[zc_off + 2]
                + schur_m_msg[mc_off + 6] * xp0
                + schur_m_msg[mc_off + 7] * xp1
                + schur_m_msg[mc_off + 8] * xp2
            )

        # 4. C^1 velocity smoothing, retraction, disturbance split & covariance update
        inv_dt = 1.0 / max(dt_s, 1e-4)
        al_hp = 1.0 - math.exp(-dt_s / 0.22)
        cov_decay = math.exp(-dt_s / 0.15)
        min_w = 1.0
        damped_cnt = 0
        worst_w_slot = -1
        worst_phi_slot = -1
        max_phi_norm = 0.0
        phi_lp = self._phiLp

        for k in topo:
            o = k * 3
            m_off = k * 9
            has_q = self._nodeQDistActive[k]
            if k == 1:
                active_slot = sep_w
            elif k == 7:
                active_slot = self._hasLeftArm
            elif k == 8:
                active_slot = self._hasRightArm
            else:
                active_slot = True

            if self._curOptical[k] or (in_dz[k] and not has_q):
                r_true[m_off : m_off + 9] = cur_rmeas[m_off : m_off + 9]
                self._rEst[m_off : m_off + 9] = cur_rmeas[m_off : m_off + 9]
                self._qEstX[k] = self._qMeasX[k]
                self._qEstY[k] = self._qMeasY[k]
                self._qEstZ[k] = self._qMeasZ[k]
                self._qEstW[k] = self._qMeasW[k]
                om_true[o] = om_clean_y[o]
                om_true[o + 1] = om_clean_y[o + 1]
                om_true[o + 2] = om_clean_y[o + 2]
                if self._curOptical[k]:
                    phi_hold[o] = 0.0
                    phi_hold[o + 1] = 0.0
                    phi_hold[o + 2] = 0.0
                    phi_osc[o] = 0.0
                    phi_osc[o + 1] = 0.0
                    phi_osc[o + 2] = 0.0
                    v_osc[o] = 0.0
                    v_osc[o + 1] = 0.0
                    v_osc[o + 2] = 0.0
                    phi_lp[o] = 0.0
                    phi_lp[o + 1] = 0.0
                    phi_lp[o + 2] = 0.0
                    in_dz[k] = True
                    self._nodeQDistActive[k] = False
                p11[o] = P1_MIN
                p11[o + 1] = P1_MIN
                p11[o + 2] = P1_MIN
                p12[o] = 0.0
                p12[o + 1] = 0.0
                p12[o + 2] = 0.0
                p22[o] = 0.0
                p22[o + 1] = 0.0
                p22[o + 2] = 0.0
                w_st_prev[o] = 1.0
                w_st_prev[o + 1] = 1.0
                w_st_prev[o + 2] = 1.0
                self._curW[k] = 1.0
                self._slotDamped[k] = False
                continue

            om_sol0 = schur_x_sol[o] * inv_dt
            om_sol1 = schur_x_sol[o + 1] * inv_dt
            om_sol2 = schur_x_sol[o + 2] * inv_dt
            sk = s_node[k]
            tau_v = 0.014 * (1.0 - _smoothstep((sk - 0.85) / 0.15))
            if tau_v > 1e-4 and not in_dz[k]:
                al_v = 1.0 - math.exp(-dt_s / tau_v)
                om_upd0 = om_true[o] + al_v * (om_sol0 - om_true[o])
                om_upd1 = om_true[o + 1] + al_v * (om_sol1 - om_true[o + 1])
                om_upd2 = om_true[o + 2] + al_v * (om_sol2 - om_true[o + 2])
            else:
                om_upd0 = om_sol0
                om_upd1 = om_sol1
                om_upd2 = om_sol2

            _exp_so3_into(om_upd0 * dt_s, om_upd1 * dt_s, om_upd2 * dt_s, tmp_m3a)
            _mul_mat3(tmp_m3a, 0, r_true, m_off, tmp_m3b, 0)  # R_new in tmp_m3b
            _mul_mat3_atb(tmp_m3b, 0, cur_rmeas, m_off, tmp_m3c)
            _log_so3_into(tmp_m3c, tmp_v3a)  # phi_tot

            # High-pass disturbance bleed during strong oscillation / jump-squat
            osc_strong = _smoothstep((osc_ratio[k] - 0.50) / 0.35)
            osc_bleed = max(p_jump[k] * osc_ratio[k], osc_strong)
            for a in range(3):
                phi_lp[o + a] += al_hp * (tmp_v3a[a] - phi_lp[o + a])
            if osc_bleed > 0.10 and has_q:
                b_gain = osc_bleed * (0.25 if k < 3 else 0.16)
                b0 = b_gain * phi_lp[o]
                b1 = b_gain * phi_lp[o + 1]
                b2 = b_gain * phi_lp[o + 2]
                phi_lp[o] -= b0
                phi_lp[o + 1] -= b1
                phi_lp[o + 2] -= b2
                _exp_so3_into(b0, b1, b2, tmp_m3a)
                _mul_mat3(tmp_m3b, 0, tmp_m3a, 0, tmp_m3c, 0)
                tmp_m3b[0:9] = tmp_m3c[0:9]
                _mul_mat3_atb(tmp_m3b, 0, cur_rmeas, m_off, tmp_m3c)
                _log_so3_into(tmp_m3c, tmp_v3a)

            _mul_mat3_atb(tmp_m3b, 0, r_tgt_arr, m_off, tmp_m3c)
            _log_so3_into(tmp_m3c, tmp_v3b)  # err_tgt_b

            w_min_node = 1.0
            vosc_norm2 = 0.0
            for a in range(3):
                idx_a = o + a
                qo = q_osc_node[idx_a]
                qh = q_hold_node[idx_a]
                qd_a = qo + qh
                phi_a = tmp_v3a[a]
                po_p = phi_osc_pred[idx_a]
                vo_p = v_osc_pred[idx_a]
                ph_p = phi_hold_pred[idx_a]
                if qd_a > 0.0:
                    eta_osc = qo / max(qd_a, 1e-12)
                    d_phi = phi_a - (po_p + ph_p)
                    po_n = po_p + eta_osc * d_phi
                    vo_n = vo_p + (W0_OSC * 0.45) * eta_osc * d_phi
                    ph_n = phi_a - po_n

                    kt = k_true_arr[idx_a]
                    kd = 1.0 - kt
                    p11ma = p11_m[idx_a]
                    p12ma = p12_m[idx_a]
                    p22ma = p22_m[idx_a]
                    core = kd * kd * p11ma - 2.0 * kt * kd * p12ma + kt * kt * p22ma
                    p11n = _clamp(core + kt * kt * R_EPS, P1_MIN, P1_MAX)
                    p22n = _clamp(core + kd * kd * R_EPS, 0.0, P2_MAX)
                    p12r = -core + kt * kd * R_EPS
                    limn = 0.85 * (p11n if p11n <= p22n else p22n)
                    p11[idx_a] = p11n
                    p22[idx_a] = p22n
                    p12[idx_a] = _clamp(p12r, -limn, limn)
                    if kt < w_min_node:
                        w_min_node = kt
                else:
                    tot_pred = po_p + ph_p
                    if abs(tot_pred) > 1e-9 and abs(po_p) > 1e-9:
                        po_n = phi_a * _clamp(po_p / tot_pred, 0.0, 1.0)
                    else:
                        po_n = 0.0
                    vo_n = vo_p * 0.5
                    ph_n = phi_a - po_n

                    p11n = _clamp(p11_m[idx_a] * cov_decay, P1_MIN, P1_MAX)
                    p22n = p22_m[idx_a]
                    limn = 0.85 * (p11n if p11n <= p22n else p22n)
                    p11[idx_a] = p11n
                    p22[idx_a] = p22n
                    p12[idx_a] = _clamp(p12_m[idx_a], -limn, limn)
                phi_hold[idx_a] = ph_n
                phi_osc[idx_a] = po_n
                v_osc[idx_a] = vo_n
                vosc_norm2 += vo_n * vo_n

                eb_a = tmp_v3b[a]
                if k >= 3 and u_axis[idx_a] <= 1e-6 and rho_hold[idx_a] < 0.8:
                    w_st_prev[idx_a] = 1.0
                else:
                    w_st_prev[idx_a] = (NU_ST + 1.0) / (NU_ST + (eb_a * eb_a) * INV_SIG2)

            phi_norm2 = tmp_v3a[0] * tmp_v3a[0] + tmp_v3a[1] * tmp_v3a[1] + tmp_v3a[2] * tmp_v3a[2]
            if (not has_q) and phi_norm2 < 1.2e-5 and vosc_norm2 < 1e-4:
                r_true[m_off : m_off + 9] = cur_rmeas[m_off : m_off + 9]
                self._rEst[m_off : m_off + 9] = cur_rmeas[m_off : m_off + 9]
                self._qEstX[k] = self._qMeasX[k]
                self._qEstY[k] = self._qMeasY[k]
                self._qEstZ[k] = self._qMeasZ[k]
                self._qEstW[k] = self._qMeasW[k]
                om_true[o] = om_clean_y[o]
                om_true[o + 1] = om_clean_y[o + 1]
                om_true[o + 2] = om_clean_y[o + 2]
                phi_hold[o] = 0.0
                phi_hold[o + 1] = 0.0
                phi_hold[o + 2] = 0.0
                phi_osc[o] = 0.0
                phi_osc[o + 1] = 0.0
                phi_osc[o + 2] = 0.0
                v_osc[o] = 0.0
                v_osc[o + 1] = 0.0
                v_osc[o + 2] = 0.0
                phi_lp[o] = 0.0
                phi_lp[o + 1] = 0.0
                phi_lp[o + 2] = 0.0
                p11[o] = P1_MIN
                p11[o + 1] = P1_MIN
                p11[o + 2] = P1_MIN
                p12[o] = 0.0
                p12[o + 1] = 0.0
                p12[o + 2] = 0.0
                p22[o] = 0.0
                p22[o + 1] = 0.0
                p22[o + 2] = 0.0
                w_st_prev[o] = 1.0
                w_st_prev[o + 1] = 1.0
                w_st_prev[o + 2] = 1.0
                in_dz[k] = True
                self._curW[k] = 1.0
                self._slotDamped[k] = False
            else:
                self._orthonormalize_mat3_into(tmp_m3b, r_true, m_off)
                self._rEst[m_off : m_off + 9] = r_true[m_off : m_off + 9]
                _mat3_to_quat_wxyz(r_true, m_off, self._tmpQ4A)
                self._store_aligned_quat_est(k, self._tmpQ4A)
                om_true[o] = om_upd0
                om_true[o + 1] = om_upd1
                om_true[o + 2] = om_upd2
                in_dz[k] = False
                if active_slot:
                    self._curW[k] = w_min_node
                    self._slotDamped[k] = True
                    damped_cnt += 1
                    if w_min_node < min_w:
                        min_w = w_min_node
                        worst_w_slot = k
                    if phi_norm2 > max_phi_norm:
                        max_phi_norm = phi_norm2
                        worst_phi_slot = k
                else:
                    self._curW[k] = 1.0
                    self._slotDamped[k] = False

        if not sep_w:
            self._apply_virtual_6t_waist()
        self._latestMinW = min_w
        self._latestDampedCount = damped_cnt
        if damped_cnt == 0:
            self._latestDampedSlot = -1
        elif min_w < 0.999:
            self._latestDampedSlot = worst_w_slot
        else:
            self._latestDampedSlot = worst_phi_slot

    def _apply_virtual_6t_waist(self) -> None:
        _slerp_quats_into(
            self._qEstW[2],
            self._qEstX[2],
            self._qEstY[2],
            self._qEstZ[2],
            self._qEstW[0],
            self._qEstX[0],
            self._qEstY[0],
            self._qEstZ[0],
            0.30,
            self._tmpQ4A,
        )
        self._qEstW[1] = self._tmpQ4A[0]
        self._qEstX[1] = self._tmpQ4A[1]
        self._qEstY[1] = self._tmpQ4A[2]
        self._qEstZ[1] = self._tmpQ4A[3]
        _quat_to_mat3_into(
            self._qEstX[1],
            self._qEstY[1],
            self._qEstZ[1],
            self._qEstW[1],
            self._rEst,
            9,
        )
        w2 = self._curW[2]
        w0 = self._curW[0]
        self._curW[1] = w2 if w2 <= w0 else w0
        self._slotDamped[1] = False

    def _solve_spd3_vec_and_mat(self, node: int, w_edge: float) -> None:
        a_off = node * 9
        b_off = node * 3
        z_off = node * 3
        m_off = node * 9
        sa = self._schurA
        sb = self._schurB
        sz = self._schurZMsg
        sm = self._schurMMsg

        a00 = max(sa[a_off], 1e-9)
        inv00 = 1.0 / math.sqrt(a00)
        l10 = sa[a_off + 3] * inv00
        l20 = sa[a_off + 6] * inv00
        d11 = max(sa[a_off + 4] - l10 * l10, 1e-9)
        inv11 = 1.0 / math.sqrt(d11)
        l21 = (sa[a_off + 7] - l20 * l10) * inv11
        d22 = max(sa[a_off + 8] - l20 * l20 - l21 * l21, 1e-9)
        inv22 = 1.0 / math.sqrt(d22)

        y0 = sb[b_off] * inv00
        y1 = (sb[b_off + 1] - l10 * y0) * inv11
        y2 = (sb[b_off + 2] - l20 * y0 - l21 * y1) * inv22
        z2 = y2 * inv22
        z1 = (y1 - l21 * z2) * inv11
        z0 = (y0 - l10 * z1 - l20 * z2) * inv00
        sz[z_off] = z0
        sz[z_off + 1] = z1
        sz[z_off + 2] = z2

        for col in range(3):
            c0 = w_edge if col == 0 else 0.0
            c1 = w_edge if col == 1 else 0.0
            c2 = w_edge if col == 2 else 0.0
            yc0 = c0 * inv00
            yc1 = (c1 - l10 * yc0) * inv11
            yc2 = (c2 - l20 * yc0 - l21 * yc1) * inv22
            m2 = yc2 * inv22
            m1 = (yc1 - l21 * m2) * inv11
            m0 = (yc0 - l10 * m1 - l20 * m2) * inv00
            sm[m_off + col] = m0
            sm[m_off + 3 + col] = m1
            sm[m_off + 6 + col] = m2

    def _solve_spd3_vec(self, node: int) -> None:
        a_off = node * 9
        b_off = node * 3
        x_off = node * 3
        sa = self._schurA
        sb = self._schurB
        sx = self._schurXSol

        a00 = max(sa[a_off], 1e-9)
        inv00 = 1.0 / math.sqrt(a00)
        l10 = sa[a_off + 3] * inv00
        l20 = sa[a_off + 6] * inv00
        d11 = max(sa[a_off + 4] - l10 * l10, 1e-9)
        inv11 = 1.0 / math.sqrt(d11)
        l21 = (sa[a_off + 7] - l20 * l10) * inv11
        d22 = max(sa[a_off + 8] - l20 * l20 - l21 * l21, 1e-9)
        inv22 = 1.0 / math.sqrt(d22)

        y0 = sb[b_off] * inv00
        y1 = (sb[b_off + 1] - l10 * y0) * inv11
        y2 = (sb[b_off + 2] - l20 * y0 - l21 * y1) * inv22
        x2 = y2 * inv22
        x1 = (y1 - l21 * x2) * inv11
        x0 = (y0 - l10 * x1 - l20 * x2) * inv00
        sx[x_off] = x0
        sx[x_off + 1] = x1
        sx[x_off + 2] = x2

    # --- Pure SO(3) skeleton bone application ---

    def _set_bone_world_rot_from_slot(self, bone: Bone, slot: int, om_mask: int) -> None:
        if not self._slotHasDisplayOffset[slot]:
            ew = self._qEstW[slot]
            ex = self._qEstX[slot]
            ey = self._qEstY[slot]
            ez = self._qEstZ[slot]
            en2 = ew * ew + ex * ex + ey * ey + ez * ez
            if en2 > 1e-24:
                inv_e = 1.0 / math.sqrt(en2)
                ew *= inv_e
                ex *= inv_e
                ey *= inv_e
                ez *= inv_e
            else:
                ew = 1.0
                ex = 0.0
                ey = 0.0
                ez = 0.0
        else:
            dw0 = self._qEstW[slot]
            dx0 = self._qEstX[slot]
            dy0 = self._qEstY[slot]
            dz0 = self._qEstZ[slot]
            en2 = dw0 * dw0 + dx0 * dx0 + dy0 * dy0 + dz0 * dz0
            if en2 > 1e-24:
                inv_e = 1.0 / math.sqrt(en2)
                dw0 *= inv_e
                dx0 *= inv_e
                dy0 *= inv_e
                dz0 *= inv_e
            else:
                dw0 = 1.0
                dx0 = 0.0
                dy0 = 0.0
                dz0 = 0.0
            mw = self._qMeasW[slot]
            mx = -self._qMeasX[slot]
            my = -self._qMeasY[slot]
            mz = -self._qMeasZ[slot]
            dw = dw0 * mw - dx0 * mx - dy0 * my - dz0 * mz
            dx = dw0 * mx + dx0 * mw + dy0 * mz - dz0 * my
            dy = dw0 * my - dx0 * mz + dy0 * mw + dz0 * mx
            dz = dw0 * mz + dx0 * my - dy0 * mx + dz0 * mw
            fw = self._curDispQw[slot]
            fx = self._curDispQx[slot]
            fy = self._curDispQy[slot]
            fz = self._curDispQz[slot]
            ow = dw * fw - dx * fx - dy * fy - dz * fz
            ox = dw * fx + dx * fw + dy * fz - dz * fy
            oy = dw * fy - dx * fz + dy * fw + dz * fx
            oz = dw * fz + dx * fy - dy * fx + dz * fw
            on2 = ow * ow + ox * ox + oy * oy + oz * oz
            if on2 > 1e-24:
                inv_o = 1.0 / math.sqrt(on2)
                if ow * fw + ox * fx + oy * fy + oz * fz < 0.0:
                    inv_o = -inv_o
                ew = ow * inv_o
                ex = ox * inv_o
                ey = oy * inv_o
                ez = oz * inv_o
            else:
                sign_e = -1.0 if (dw0 * fw + dx0 * fx + dy0 * fy + dz0 * fz < 0.0) else 1.0
                ew = dw0 * sign_e
                ex = dx0 * sign_e
                ey = dy0 * sign_e
                ez = dz0 * sign_e

        # Right-multiply cached pure-Y online mounting quaternion (mw, 0, my, 0) if non-identity
        if slot < NUM_OM_SLOTS and (om_mask & (1 << slot)) != 0:
            mw = self._omScratchW7[slot]
            my = self._omScratchY7[slot]
            tw = ew * mw - ey * my
            tx = ex * mw - ez * my
            ty = ey * mw + ew * my
            tz = ez * mw + ex * my
            tn2 = tw * tw + tx * tx + ty * ty + tz * tz
            inv_t = (1.0 / math.sqrt(tn2)) if tn2 > 1e-24 else 1.0
            ew = tw * inv_t
            ex = tx * inv_t
            ey = ty * inv_t
            ez = tz * inv_t

        off = bone.rotationOffset
        ow_off = float(off.w)
        ox_off = float(off.x)
        oy_off = float(off.y)
        oz_off = float(off.z)
        rw = ew * ow_off - ex * ox_off - ey * oy_off - ez * oz_off
        rx = ew * ox_off + ex * ow_off + ey * oz_off - ez * oy_off
        ry = ew * oy_off - ex * oz_off + ey * ow_off + ez * ox_off
        rz = ew * oz_off + ex * oy_off - ey * ox_off + ez * ow_off
        rn2 = rw * rw + rx * rx + ry * ry + rz * rz
        inv_r = (1.0 / math.sqrt(rn2)) if rn2 > 1e-24 else 1.0
        bone.setRotationRaw(Quaternion(rw * inv_r, rx * inv_r, ry * inv_r, rz * inv_r))

    def _apply_to_skeleton_bones(
        self,
        skeleton: HumanSkeleton,
        online_mounting: Optional[Any] = None,
    ) -> None:
        if self._latestDampedCount == 0:
            return
        om_mask = (
            int(online_mounting.copyMountSinCos7(self._omScratchW7, self._omScratchY7))
            if online_mounting is not None
            else 0
        )

        hip = skeleton.hipTracker
        waist = skeleton.waistTracker
        chest = skeleton.chestTracker
        upper_chest = skeleton.upperChestTracker
        slot_damped = self._slotDamped
        cur_optical = self._curOptical

        # 0: HIP (matches HumanSkeleton.updateSpineTransforms priority: hip -> waist -> chest -> upperChest)
        if hip is not None:
            hip_out_slot = 0
        elif waist is not None:
            hip_out_slot = 0
        elif chest is not None:
            hip_out_slot = 2
        elif upper_chest is not None:
            hip_out_slot = 2
        else:
            hip_out_slot = -1
        if hip_out_slot >= 0 and slot_damped[hip_out_slot] and not cur_optical[hip_out_slot]:
            self._set_bone_world_rot_from_slot(skeleton.hipBone, hip_out_slot, om_mask)
            self._set_bone_world_rot_from_slot(skeleton.hipTrackerBone, hip_out_slot, om_mask)
            self._set_bone_world_rot_from_slot(skeleton.leftHipBone, hip_out_slot, om_mask)
            self._set_bone_world_rot_from_slot(skeleton.rightHipBone, hip_out_slot, om_mask)

        # 1 & 2: WAIST and CHEST (matches HumanSkeleton.updateSpineTransforms priority: waist -> chest -> hip -> upperChest)
        if waist is not None:
            waist_slot = 1 if self._hasSeparateWaist else 0
        elif chest is not None:
            waist_slot = 2
        elif hip is not None:
            waist_slot = 0
        elif upper_chest is not None:
            waist_slot = 2
        else:
            waist_slot = -1
        if waist_slot >= 0 and slot_damped[waist_slot] and not cur_optical[waist_slot]:
            self._set_bone_world_rot_from_slot(skeleton.waistBone, waist_slot, om_mask)

        if (chest is not None or upper_chest is not None) and slot_damped[2] and not cur_optical[2]:
            self._set_bone_world_rot_from_slot(skeleton.chestBone, 2, om_mask)
            slot2_drives_upper_chest = (upper_chest is None) or (chest is None)
            if slot2_drives_upper_chest:
                self._set_bone_world_rot_from_slot(skeleton.upperChestBone, 2, om_mask)
                self._set_bone_world_rot_from_slot(skeleton.chestTrackerBone, 2, om_mask)
                skeleton.syncUpperChestDerivedArmBonesFromUpperChest()

        # 3, 4: L_THIGH, R_THIGH
        if slot_damped[3] and not cur_optical[3] and skeleton.leftUpperLegTracker is not None:
            self._set_bone_world_rot_from_slot(skeleton.leftUpperLegBone, 3, om_mask)
            if not skeleton.isExtendedKneeActiveForLeg(isLeft=True):
                self._set_bone_world_rot_from_slot(skeleton.leftKneeTrackerBone, 3, om_mask)
        if slot_damped[4] and not cur_optical[4] and skeleton.rightUpperLegTracker is not None:
            self._set_bone_world_rot_from_slot(skeleton.rightUpperLegBone, 4, om_mask)
            if not skeleton.isExtendedKneeActiveForLeg(isLeft=False):
                self._set_bone_world_rot_from_slot(skeleton.rightKneeTrackerBone, 4, om_mask)

        # 5, 6: L_SHIN, R_SHIN (+ foot if no dedicated foot tracker)
        if slot_damped[5] and not cur_optical[5] and skeleton.leftLowerLegTracker is not None:
            self._set_bone_world_rot_from_slot(skeleton.leftLowerLegBone, 5, om_mask)
            if skeleton.leftFootTracker is None:
                self._set_bone_world_rot_from_slot(skeleton.leftFootBone, 5, om_mask)
                self._set_bone_world_rot_from_slot(skeleton.leftFootTrackerBone, 5, om_mask)
        if slot_damped[6] and not cur_optical[6] and skeleton.rightLowerLegTracker is not None:
            self._set_bone_world_rot_from_slot(skeleton.rightLowerLegBone, 6, om_mask)
            if skeleton.rightFootTracker is None:
                self._set_bone_world_rot_from_slot(skeleton.rightFootBone, 6, om_mask)
                self._set_bone_world_rot_from_slot(skeleton.rightFootTrackerBone, 6, om_mask)

        # 7, 8: L_UA, R_UA (match HumanSkeleton.updateArmTransforms ownership in HMD and controller modes)
        if slot_damped[7] and not cur_optical[7] and skeleton.leftUpperArmTracker is not None:
            if not skeleton.isTrackingLeftArmFromController:
                self._set_bone_world_rot_from_slot(skeleton.leftUpperArmBone, 7, 0)
                self._set_bone_world_rot_from_slot(skeleton.leftElbowTrackerBone, 7, 0)
                if skeleton.leftLowerArmTracker is None:
                    self._set_bone_world_rot_from_slot(skeleton.leftLowerArmBone, 7, 0)
                    if skeleton.leftHandTracker is None:
                        self._set_bone_world_rot_from_slot(skeleton.leftHandBone, 7, 0)
                        self._set_bone_world_rot_from_slot(skeleton.leftHandTrackerBone, 7, 0)
            else:
                self._set_bone_world_rot_from_slot(skeleton.leftElbowTrackerBone, 7, 0)
                if skeleton.leftLowerArmTracker is None:
                    self._set_bone_world_rot_from_slot(skeleton.leftLowerArmBone, 7, 0)
        if slot_damped[8] and not cur_optical[8] and skeleton.rightUpperArmTracker is not None:
            if not skeleton.isTrackingRightArmFromController:
                self._set_bone_world_rot_from_slot(skeleton.rightUpperArmBone, 8, 0)
                self._set_bone_world_rot_from_slot(skeleton.rightElbowTrackerBone, 8, 0)
                if skeleton.rightLowerArmTracker is None:
                    self._set_bone_world_rot_from_slot(skeleton.rightLowerArmBone, 8, 0)
                    if skeleton.rightHandTracker is None:
                        self._set_bone_world_rot_from_slot(skeleton.rightHandBone, 8, 0)
                        self._set_bone_world_rot_from_slot(skeleton.rightHandTrackerBone, 8, 0)
            else:
                self._set_bone_world_rot_from_slot(skeleton.rightElbowTrackerBone, 8, 0)
                if skeleton.rightLowerArmTracker is None:
                    self._set_bone_world_rot_from_slot(skeleton.rightLowerArmBone, 8, 0)

    # --- Shortest-hemisphere alignment & SO(3) orthonormalization ---

    def _store_aligned_quat_est(self, k: int, q4_wxyz: list[float]) -> None:
        """Shortest-hemisphere alignment (dot(qOut, qMeas) >= 0) eliminating 6T -q waist flips."""
        qw = q4_wxyz[0]
        qx = q4_wxyz[1]
        qy = q4_wxyz[2]
        qz = q4_wxyz[3]
        if qw * self._qMeasW[k] + qx * self._qMeasX[k] + qy * self._qMeasY[k] + qz * self._qMeasZ[k] < 0.0:
            qw = -qw
            qx = -qx
            qy = -qy
            qz = -qz
        self._qEstW[k] = qw
        self._qEstX[k] = qx
        self._qEstY[k] = qy
        self._qEstZ[k] = qz

    def _orthonormalize_mat3_into(self, src: list[float], out: list[float], out_off: int) -> None:
        _mat3_to_quat_wxyz(src, 0, self._tmpQ4B)
        _quat_to_mat3_into(
            self._tmpQ4B[1],
            self._tmpQ4B[2],
            self._tmpQ4B[3],
            self._tmpQ4B[0],
            out,
            out_off,
        )


__all__ = [
    "NUM_NODES",
    "NUM_KIN_EDGES",
    "NUM_VEL_EDGES",
    "DENORMAL_FLUSH_THRESH",
    "DEFAULT_POSE_DISAGREEMENT_GUARD_ENABLED",
    "flush_denormal",
    "Crit2Bank",
    "Svf4Bank",
    "Lp1Bank",
    "LeakyIntBank",
    "SlidingMaxBank",
    "PeakHoldBank",
    "HighDisturbanceTrackerFilter",
]
