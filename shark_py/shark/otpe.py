"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator``.

Pure-math causal online 3D tracker position/offset estimation on each limb from raw motion.

Uses exact variable-dt 4-pole critically-damped State-Variable Filtering (fc = 3.0 Hz)
on world-frame linear acceleration ``a_world`` and bone-aligned rotation matrices ``R_adj``,
yielding phase-matched ``a_f = H[a_world]`` and ``K_f = (s^2 H)[R_adj]``, plus
``ah_f = (s^2 H)[p_neck]``.

Performance design:
- Tight 200 Hz ``stepPacked`` / ``stepContiguousSteadySvf4`` / SVF4 / CoM / Gram ticks use
  pure Python scalar FP64 (``float``, ``math.*``, flat ``list[float]``) with zero NumPy
  array allocations per tick.
- 1 Hz 6x6 / 3x3 eigendecomposition and SPD Cholesky solves reuse NumPy/SciPy via
  ``shark_py.shark.ik_math`` with pre-allocated scratch arrays, and batch ``zpSVF4``
  warm-start solves vectorize across samples with NumPy/SciPy.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from . import ik_math
from ..slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from ..slimevr.math_quat import Quaternion, Vector3
from ..slimevr.tracker import Tracker

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared IkDefaults / IkHeadingConfigManager constants mirrored locally
# ---------------------------------------------------------------------------

EDGE_HIP_CHEST_DIRECT: int = 8
TOTAL_EDGE_SLOTS: int = 9
MAX_SAVED_LEVER_NORM_M: float = 0.45
MAX_SAVED_RADIAL_M: float = 0.30

# ---------------------------------------------------------------------------
# OnlineTrackerPositionEstimator constants (OnlineTrackerPositionEstimator.kt:61-151)
# ---------------------------------------------------------------------------

NUM_TRACKERS: int = 9
NUM_EDGES: int = 8
CHANNELS_PER_TRACKER: int = 12  # 3 accel + 9 rot matrix
FC_HZ: float = 3.0
WC: float = 2.0 * math.pi * FC_HZ
WC2: float = WC * WC
COM_LP_FC_HZ: float = 0.90
COM_LP_WC: float = 2.0 * math.pi * COM_LP_FC_HZ
COM_LP_WC2: float = COM_LP_WC * COM_LP_WC
COM_HP_FC_HZ: float = 0.25
COM_HP_WC: float = 2.0 * math.pi * COM_HP_FC_HZ
COM_WARMUP_S: float = 2.0
AUX_E8_POST_LOCK_GRACE_S: float = 5.0
E0_DISTURB_COOLDOWN_S: float = 0.60
E0_NON_UPRIGHT_WEIGHT: float = 0.25
RESET_WARMUP_S: float = 1.5
STALE_RECOVERY_WARMUP_S: float = 0.25
MAX_DT_S: float = 0.15
MAX_ACC_MPS2: float = 35.0
MAX_K_FROB: float = 250.0
MIN_EDGE_K_FROB: float = 4.0
TORSO_K_FROB_MIN: float = 1.2
TORSO_CO_MOVE_K_MIN: float = 0.85
TORSO_K_FROB_FULL: float = 2.8
CAUCHY_FLOOR_MPS2: float = 0.30
CAUCHY_EDGE_LEN_COEFF: float = 0.85
CAUCHY_Y_ALPHA: float = 0.25
ANAT_AXIAL_FRAC: float = 0.15
MAX_AGE_MS: float = 50.0
MAX_LEVER_M: float = 0.45
COLD_LAMBDA: float = 20.0
WARM_LAMBDA: float = 150.0
SIGMA_MIN_THRESH: float = 40.0
TORSO_SIGMA_MIN_THRESH: float = 16.0
TORSO_EIG1_MIN_THRESH: float = 22.0
TORSO_EIG3_MIN_THRESH: float = 80.0
BCLS_QUIET_K_FROB_MAX: float = 0.8
BCLS_MIN_QUIET_DT_S: float = 2.0
BCLS_DEFAULT_SIGMA_K: float = 0.045
BCLS_RAW_FLOOR_FRAC: float = 0.35
_BATCH_MIN_K_FROB: float = 2.0
_BATCH_WEAK_EIG_REF: float = 25.0
_BATCH_WEAK_EIG_POW: float = 1.5
_BATCH_BCLS_RAW_MIN: float = 12.0
_BATCH_BCLS_NOISE_MULT: float = 2.5
STAB_THRESH_M: float = 0.008
STAB_WINDOW_S: float = 10.0
HIST_CAP: int = 16
VERIFY_MIN_EXC_S: float = 3.0
VERIFY_MIN_Y2: float = 1.5
VERIFY_MIN_Y_MPS2: float = 0.20
VERIFY_MIN_EIG: float = 12.0
VERIFY_MAX_REL_RMS: float = 0.95
VERIFY_MAX_DU_M: float = 0.065
MOUNT_ROT_APPLY_MIN_DEG: float = 0.5
MOUNT_ROT_INVALIDATE_DEG: float = 25.0
VERIFY_REL_DU_GATE_M: float = 0.055
SLIP_BOUT_EXC_S: float = 3.0
SLIP_BOUT_MIN_Y2: float = 1.5
SLIP_BOUT_SEP_S: float = 10.0
SLIP_MAX_REL_RMS: float = 0.65
SLIP_MIN_REL_RMS_FOR_DU: float = 0.30
SLIP_MAX_DU_M: float = 0.090
SLIP_CONSECUTIVE_BOUTS: int = 2

_RAD_TO_DEG: float = 180.0 / math.pi
_MAX_ACC_SQ: float = MAX_ACC_MPS2 * MAX_ACC_MPS2
_ZEROS_9: list[float] = [0.0] * 9
_ZEROS_81: list[float] = [0.0] * 81
_MAX_K_FROB_SQ: float = MAX_K_FROB * MAX_K_FROB
_VERIFY_MIN_Y_SQ: float = VERIFY_MIN_Y_MPS2 * VERIFY_MIN_Y_MPS2


# ---------------------------------------------------------------------------
# Dataclasses (OnlineTrackerPositionEstimator.kt:36-59)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EdgeDef:
    index: int
    parent: int
    child: int
    name: str


@dataclass
class EdgeStatusSnapshot:
    name: str
    green: bool
    minEig: float
    stabCm: float
    up: list[float]
    uc: list[float]


EdgeSnapshot = EdgeStatusSnapshot


@dataclass
class StrapSnapshot:
    enabled: bool
    warmStarted: bool
    waitingForReset: bool
    allGreen: bool
    nGreen: int
    tAccumS: float
    warmupRemainingS: float
    edges: list[EdgeStatusSnapshot]
    suspectedSlipEdges: list[str] = field(default_factory=list)


ROLE_NAMES: tuple[str, ...] = (
    "HIP",
    "WAIST",
    "CHEST",
    "L_THIGH",
    "R_THIGH",
    "L_SHIN",
    "R_SHIN",
    "L_UA",
    "R_UA",
)

EDGES: tuple[EdgeDef, ...] = (
    EdgeDef(0, 0, 1, "HIP->WAIST"),
    EdgeDef(1, 1, 2, "WAIST->CHEST"),
    EdgeDef(2, 0, 3, "HIP->L_TH"),
    EdgeDef(3, 0, 4, "HIP->R_TH"),
    EdgeDef(4, 3, 5, "L_TH->L_SH"),
    EdgeDef(5, 4, 6, "R_TH->R_SH"),
    EdgeDef(6, 2, 7, "CH->L_UA"),
    EdgeDef(7, 2, 8, "CH->R_UA"),
)

EDGE_HIP_CHEST: EdgeDef = EdgeDef(EDGE_HIP_CHEST_DIRECT, 0, 2, "HIP->CHEST")
ALL_EDGES: tuple[EdgeDef, ...] = EDGES + (EDGE_HIP_CHEST,)
_EDGES_BY_NAME: dict[str, EdgeDef] = {ed.name: ed for ed in ALL_EDGES}


# ---------------------------------------------------------------------------
# Scalar hot-path math utilities (zero NumPy allocation per tick)
# ---------------------------------------------------------------------------


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _is_finite_vec3(v: Vector3) -> bool:
    return math.isfinite(v.x) and math.isfinite(v.y) and math.isfinite(v.z)


def _is_finite_nonzero_quat(q: Quaternion, min_norm_sq: float = 1e-24) -> bool:
    x = q.x
    y = q.y
    z = q.z
    w = q.w
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(w)):
        return False
    return (x * x + y * y + z * z + w * w) > min_norm_sq


def _quat_to_mat3_into(
    x: float,
    y: float,
    z: float,
    w: float,
    out: list[float],
    off: int,
) -> None:
    """Scalar FP64 mirror of IkMath.quatToMat3 writing 9 floats into ``out[off:off+9]``."""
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


def _quat_angle_deg_8(
    ax: float,
    ay: float,
    az: float,
    aw: float,
    bx: float,
    by: float,
    bz: float,
    bw: float,
) -> float:
    """Scalar FP64 mirror of IkMath.quatAngleDeg(8 floats)."""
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
    ang = 2.0 * math.acos(d) * _RAD_TO_DEG
    return ang if math.isfinite(ang) else 0.0


def _copy6(src: Sequence[float], dst: Any) -> None:
    dst[0] = float(src[0])
    dst[1] = float(src[1])
    dst[2] = float(src[2])
    dst[3] = float(src[3])
    dst[4] = float(src[4])
    dst[5] = float(src[5])


def _copy3(src: Sequence[float], dst: Any) -> None:
    dst[0] = float(src[0])
    dst[1] = float(src[1])
    dst[2] = float(src[2])


def _set_row6(
    dst: list[float],
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    f: float,
) -> None:
    dst[0] = a
    dst[1] = b
    dst[2] = c
    dst[3] = d
    dst[4] = e
    dst[5] = f


def _fill_nominal_50_priors(
    dst: list[list[float]],
    upperChestLen: float,
    chestLen: float,
    waistLen: float,
    hipLen: float,
    upperLegLen: float,
    lowerLegLen: float,
    upperArmLen: float,
    hipsWidth: float,
    shouldersWidth: float,
) -> None:
    wh = 0.5 * hipsWidth
    ws = 0.5 * shouldersWidth
    l_ch = upperChestLen + chestLen
    _set_row6(dst[0], 0.0, +0.5 * hipLen, 0.0, 0.0, -0.5 * waistLen, 0.0)
    _set_row6(dst[1], 0.0, +0.5 * waistLen, 0.0, 0.0, -0.5 * l_ch, 0.0)
    _set_row6(dst[2], -wh, -0.5 * hipLen, 0.0, 0.0, +0.5 * upperLegLen, 0.0)
    _set_row6(dst[3], +wh, -0.5 * hipLen, 0.0, 0.0, +0.5 * upperLegLen, 0.0)
    _set_row6(dst[4], 0.0, -0.5 * upperLegLen, 0.0, 0.0, +0.5 * lowerLegLen, 0.0)
    _set_row6(dst[5], 0.0, -0.5 * upperLegLen, 0.0, 0.0, +0.5 * lowerLegLen, 0.0)
    _set_row6(dst[6], -ws, +0.25 * l_ch, 0.0, 0.0, +0.5 * upperArmLen, 0.0)
    _set_row6(dst[7], +ws, +0.25 * l_ch, 0.0, 0.0, +0.5 * upperArmLen, 0.0)
    _set_row6(
        dst[EDGE_HIP_CHEST_DIRECT],
        0.0,
        min(0.40, 0.5 * (hipLen + waistLen)),
        0.0,
        0.0,
        -min(0.40, 0.5 * (waistLen + l_ch)),
        0.0,
    )


def _fill_anat_cold_priors(
    dst: list[list[float]],
    upperChestLen: float,
    chestLen: float,
    waistLen: float,
    hipLen: float,
    upperLegLen: float,
    lowerLegLen: float,
    upperArmLen: float,
    hipsWidth: float,
    shouldersWidth: float,
) -> None:
    wh = 0.5 * hipsWidth
    ws = 0.5 * shouldersWidth
    l_ch = max(0.10, upperChestLen + chestLen)
    l_wa = max(0.05, waistLen)
    l_hp = max(0.02, hipLen)
    l_th = max(0.10, upperLegLen)
    l_sn = max(0.10, lowerLegLen)
    l_ua = max(0.10, upperArmLen)
    _set_row6(dst[0], 0.0, 0.032, -0.032, 0.0, -0.062, -0.025)
    _set_row6(dst[1], 0.0, 0.5 * l_wa, -0.055, 0.0, -0.5 * l_ch, +0.115)
    _set_row6(dst[2], -0.9 * wh, -0.065, -0.105, -0.015, 0.65 * l_th, +0.040)
    _set_row6(dst[3], +0.9 * wh, -0.065, -0.105, +0.015, 0.65 * l_th, +0.040)
    _set_row6(dst[4], -0.015, -0.26 * l_th, +0.055, 0.0, 0.70 * l_sn, -0.045)
    _set_row6(dst[5], +0.015, -0.26 * l_th, +0.055, 0.0, 0.70 * l_sn, -0.045)
    _set_row6(dst[6], -0.9 * ws, +0.22 * l_ch, +0.130, +0.055, 0.48 * l_ua, -0.025)
    _set_row6(dst[7], +0.9 * ws, +0.22 * l_ch, +0.130, -0.055, 0.48 * l_ua, -0.025)
    _set_row6(
        dst[EDGE_HIP_CHEST_DIRECT],
        0.0,
        min(0.40, 0.5 * (l_hp + l_wa)),
        -0.080,
        0.0,
        -min(0.40, 0.62 * l_ch),
        +0.100,
    )


def buildAnatColdPriors(
    upperChestLen: float = 0.16,
    chestLen: float = 0.16,
    waistLen: float = 0.20,
    hipLen: float = 0.04,
    upperLegLen: float = 0.42,
    lowerLegLen: float = 0.50,
    upperArmLen: float = 0.26,
    hipsWidth: float = 0.26,
    shouldersWidth: float = 0.35,
) -> list[list[float]]:
    """Build 9x6 anatomical cold strap priors ``[upx, upy, upz, ucx, ucy, ucz]`` in meters."""
    priors = [[0.0] * 6 for _ in range(TOTAL_EDGE_SLOTS)]
    _fill_anat_cold_priors(
        dst=priors,
        upperChestLen=float(upperChestLen),
        chestLen=float(chestLen),
        waistLen=float(waistLen),
        hipLen=float(hipLen),
        upperLegLen=float(upperLegLen),
        lowerLegLen=float(lowerLegLen),
        upperArmLen=float(upperArmLen),
        hipsWidth=float(hipsWidth),
        shouldersWidth=float(shouldersWidth),
    )
    return priors


def _is_edge_active_for_topology(
    e: int,
    has_waist: bool,
    has_left_arm: bool,
    has_right_arm: bool,
) -> bool:
    if e == 0 or e == 1:
        return has_waist
    if 2 <= e <= 5:
        return True
    if e == 6:
        return has_left_arm
    if e == 7:
        return has_right_arm
    if e == EDGE_HIP_CHEST_DIRECT:
        return not has_waist
    return False


def _is_valid_single_edge_geometry(
    e: int,
    v0: float,
    v1: float,
    v2: float,
    v3: float,
    v4: float,
    v5: float,
) -> bool:
    if not (
        math.isfinite(v0)
        and math.isfinite(v1)
        and math.isfinite(v2)
        and math.isfinite(v3)
        and math.isfinite(v4)
        and math.isfinite(v5)
    ):
        return False
    norm_p = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
    norm_c = math.sqrt(v3 * v3 + v4 * v4 + v5 * v5)
    rad_p = math.hypot(v0, v2)
    rad_c = math.hypot(v3, v5)
    if norm_p > MAX_SAVED_LEVER_NORM_M or norm_c > MAX_SAVED_LEVER_NORM_M:
        return False
    if rad_p > MAX_SAVED_RADIAL_M or rad_c > MAX_SAVED_RADIAL_M:
        return False
    if e == 1 or e == EDGE_HIP_CHEST_DIRECT:
        if v4 >= 0.0:
            return False
    elif e == 2 or e == 3:
        if v4 <= 0.0:
            return False
    elif e == 4 or e == 5:
        if v1 >= 0.0 or v4 <= 0.0:
            return False
    elif e == 6 or e == 7:
        if v4 <= 0.0:
            return False
    return True


def isValidSavedStrapOffsets(offsets: Optional[Mapping[str, Sequence[float]]]) -> bool:
    """Mirror of ``IkHeadingConfigManager.isValidSavedStrapOffsets`` (IkHeadingConfigManager.kt:143-192)."""
    if offsets is None or len(offsets) == 0:
        return False
    for k in offsets:
        if k not in _EDGES_BY_NAME:
            return False
    has_legs = (
        EDGES[2].name in offsets
        and EDGES[3].name in offsets
        and EDGES[4].name in offsets
        and EDGES[5].name in offsets
    )
    if not has_legs:
        return False
    has_waist_spine = (EDGES[0].name in offsets) and (EDGES[1].name in offsets)
    has_direct_spine = EDGE_HIP_CHEST.name in offsets
    if not has_waist_spine and not has_direct_spine:
        return False
    for name, vals in offsets.items():
        ed = _EDGES_BY_NAME.get(name)
        if ed is None or len(vals) != 6:
            return False
        v0 = float(vals[0])
        v1 = float(vals[1])
        v2 = float(vals[2])
        v3 = float(vals[3])
        v4 = float(vals[4])
        v5 = float(vals[5])
        if not _is_valid_single_edge_geometry(ed.index, v0, v1, v2, v3, v4, v5):
            return False
    return True


def _clamp_vec3_static(v: list[float] | np.ndarray, off: int, max_norm: float) -> None:
    x = float(v[off])
    y = float(v[off + 1])
    z = float(v[off + 2])
    n = math.sqrt(x * x + y * y + z * z)
    if n > max_norm and n > 1e-12:
        s = max_norm / n
        v[off] = x * s
        v[off + 1] = y * s
        v[off + 2] = z * s


def _clamp_radial_and_norm3(
    v: list[float] | np.ndarray,
    off: int,
    max_rad: float,
    max_norm: float,
) -> None:
    x = float(v[off])
    z = float(v[off + 2])
    rad = math.hypot(x, z)
    if rad > max_rad and rad > 1e-12:
        sr = max_rad / rad
        v[off] = x * sr
        v[off + 2] = z * sr
    _clamp_vec3_static(v, off, max_norm)


def _max_warm_start_radial(e: int, is_child: bool) -> float:
    if e == 0:
        return 0.13
    if e == 1 or e == EDGE_HIP_CHEST_DIRECT:
        return 0.22 if is_child else 0.14
    if e == 2 or e == 3:
        return 0.13 if is_child else 0.295
    if e == 4 or e == 5:
        return 0.11 if is_child else 0.13
    if e == 6 or e == 7:
        return 0.13 if is_child else 0.295
    return 0.295


def _clamp_endpoint_deviation3(
    v: list[float] | np.ndarray,
    off: int,
    nom: Sequence[float],
    max_dev: float,
) -> None:
    nx = float(nom[off])
    ny = float(nom[off + 1])
    nz = float(nom[off + 2])
    dx = float(v[off]) - nx
    dy = float(v[off + 1]) - ny
    dz = float(v[off + 2]) - nz
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist > max_dev and dist > 1e-12:
        s = max_dev / dist
        v[off] = nx + dx * s
        v[off + 1] = ny + dy * s
        v[off + 2] = nz + dz * s


def _clamp_edge_anatomical_static(
    e: int,
    u: list[float] | np.ndarray,
    l_hp: float,
    l_ch: float,
    l_th: float,
    l_sn: float,
    l_ua: float,
) -> None:
    if e == 0:
        u[1] = _clamp(float(u[1]), -0.02, l_hp)
        u[4] = min(float(u[4]), 0.02)
    elif e == 1 or e == EDGE_HIP_CHEST_DIRECT:
        u[1] = max(float(u[1]), -0.02)
        u[4] = min(float(u[4]), -ANAT_AXIAL_FRAC * l_ch)
    elif e == 2 or e == 3:
        u[4] = max(float(u[4]), ANAT_AXIAL_FRAC * l_th)
    elif e == 4 or e == 5:
        u[1] = min(float(u[1]), -ANAT_AXIAL_FRAC * l_th)
        u[4] = max(float(u[4]), ANAT_AXIAL_FRAC * l_sn)
    elif e == 6 or e == 7:
        u[4] = max(float(u[4]), ANAT_AXIAL_FRAC * l_ua)
    _clamp_vec3_static(u, 0, MAX_LEVER_M)
    _clamp_vec3_static(u, 3, MAX_LEVER_M)


class _FilteredTrackerSlot:
    __slots__ = ("aF", "kF", "fresh")

    def __init__(self, n: int) -> None:
        self.aF: np.ndarray = np.zeros(n * 3, dtype=np.float32)
        self.kF: np.ndarray = np.zeros(n * 9, dtype=np.float32)
        self.fresh: np.ndarray = np.zeros(n, dtype=bool)


# ---------------------------------------------------------------------------
# Batch zero-phase SVF4 warm-start solver (OnlineTrackerPositionEstimator.kt:407-954)
# ---------------------------------------------------------------------------


def solveBatchZpSvf4WarmStart(
    n: int,
    tSec: np.ndarray | Sequence[float],
    rAligned: np.ndarray | Sequence[float],
    aWorld: np.ndarray | Sequence[float],
    freshMask: np.ndarray | Sequence[int],
    hasWaist: bool,
    hasLeftArm: bool,
    hasRightArm: bool,
    upperChestLen: float,
    chestLen: float,
    waistLen: float,
    hipLen: float,
    upperLegLen: float,
    lowerLegLen: float,
    upperArmLen: float,
    hipsWidth: float,
    shouldersWidth: float,
    uPriors: Optional[Sequence[Sequence[float]]] = None,
) -> dict[str, np.ndarray]:
    """Batch zero-phase 8th-order SVF4 (fc = 4.5 Hz) 3D strap lever-arm warm-start solver."""
    n_i = int(n)
    t_arr = np.asarray(tSec, dtype=np.float64).ravel()
    r_arr = np.asarray(rAligned, dtype=np.float64).ravel()
    a_arr = np.asarray(aWorld, dtype=np.float64).ravel()
    fm_arr = np.asarray(freshMask, dtype=np.int64).ravel()
    if (
        n_i < 25
        or t_arr.size < n_i
        or r_arr.size < n_i * 81
        or a_arr.size < n_i * 27
        or fm_arr.size < n_i
    ):
        return solveBatchZpSvf4WarmStartStreaming(
            n=0,
            tSec=t_arr,
            freshMask=fm_arr,
            extractTracker=lambda _k, _r, _a, _f: None,
            hasWaist=hasWaist,
            hasLeftArm=hasLeftArm,
            hasRightArm=hasRightArm,
            upperChestLen=upperChestLen,
            chestLen=chestLen,
            waistLen=waistLen,
            hipLen=hipLen,
            upperLegLen=upperLegLen,
            lowerLegLen=lowerLegLen,
            upperArmLen=upperArmLen,
            hipsWidth=hipsWidth,
            shouldersWidth=shouldersWidth,
            uPriors=uPriors,
        )

    r_view = r_arr[: n_i * 81].reshape((n_i, NUM_TRACKERS, 9))
    a_view = a_arr[: n_i * 27].reshape((n_i, NUM_TRACKERS, 3))
    fm_view = fm_arr[:n_i]

    def _extract_tracker(
        k: int,
        outR9: np.ndarray,
        outA3: np.ndarray,
        outFresh: np.ndarray,
    ) -> None:
        # Kotlin OnlineTrackerPositionEstimator.solveBatchZpSvf4WarmStart extractTracker -> NumPy slice extraction
        bit = 1 << k
        rk = r_view[:, k, :]
        ak = a_view[:, k, :]
        ok = (
            ((fm_view & bit) != 0)
            & np.all(np.isfinite(ak), axis=1)
            & np.all(np.isfinite(rk), axis=1)
        )
        outFresh[:n_i] = ok
        out_a2 = outA3[: n_i * 3].reshape((n_i, 3))
        out_r2 = outR9[: n_i * 9].reshape((n_i, 9))
        out_a2[:] = 0.0
        out_a2[ok] = ak[ok]
        out_r2[:] = 0.0
        out_r2[:, 0] = 1.0
        out_r2[:, 4] = 1.0
        out_r2[:, 8] = 1.0
        out_r2[ok] = rk[ok]

    return solveBatchZpSvf4WarmStartStreaming(
        n=n_i,
        tSec=t_arr,
        freshMask=fm_arr,
        extractTracker=_extract_tracker,
        hasWaist=hasWaist,
        hasLeftArm=hasLeftArm,
        hasRightArm=hasRightArm,
        upperChestLen=upperChestLen,
        chestLen=chestLen,
        waistLen=waistLen,
        hipLen=hipLen,
        upperLegLen=upperLegLen,
        lowerLegLen=lowerLegLen,
        upperArmLen=upperArmLen,
        hipsWidth=hipsWidth,
        shouldersWidth=shouldersWidth,
        uPriors=uPriors,
    )


def solveBatchZpSvf4WarmStartStreaming(
    n: int,
    tSec: np.ndarray | Sequence[float],
    freshMask: np.ndarray | Sequence[int],
    extractTracker: Callable[[int, np.ndarray, np.ndarray, np.ndarray], None],
    hasWaist: bool,
    hasLeftArm: bool,
    hasRightArm: bool,
    upperChestLen: float,
    chestLen: float,
    waistLen: float,
    hipLen: float,
    upperLegLen: float,
    lowerLegLen: float,
    upperArmLen: float,
    hipsWidth: float,
    shouldersWidth: float,
    uPriors: Optional[Sequence[Sequence[float]]] = None,
) -> dict[str, np.ndarray]:
    """Memory-bounded tree-ordered batch ``zpSVF4`` (fc = 4.5 Hz) warm-start solver."""
    n_i = int(n)
    anat_cold = buildAnatColdPriors(
        upperChestLen=upperChestLen,
        chestLen=chestLen,
        waistLen=waistLen,
        hipLen=hipLen,
        upperLegLen=upperLegLen,
        lowerLegLen=lowerLegLen,
        upperArmLen=upperArmLen,
        hipsWidth=hipsWidth,
        shouldersWidth=shouldersWidth,
    )
    priors: Sequence[Sequence[float]] = (
        uPriors if (uPriors is not None and len(uPriors) >= TOTAL_EDGE_SLOTS) else anat_cold
    )
    active_edges: list[EdgeDef] = []
    if hasWaist:
        active_edges.append(EDGES[0])
        active_edges.append(EDGES[1])
    else:
        active_edges.append(EDGE_HIP_CHEST)
    active_edges.append(EDGES[2])
    active_edges.append(EDGES[3])
    active_edges.append(EDGES[4])
    active_edges.append(EDGES[5])
    if hasLeftArm:
        active_edges.append(EDGES[6])
    if hasRightArm:
        active_edges.append(EDGES[7])

    out: dict[str, np.ndarray] = {
        ed.name: np.array(anat_cold[ed.index], dtype=np.float64) for ed in active_edges
    }
    t_arr = np.asarray(tSec, dtype=np.float64).ravel()
    fm_arr = np.asarray(freshMask, dtype=np.int64).ravel()
    if n_i < 25 or t_arr.size < n_i or fm_arr.size < n_i:
        return out

    t_sub = t_arr[:n_i]
    l_hp = max(0.02, float(hipLen))
    l_ch = max(0.10, float(upperChestLen) + float(chestLen))
    l_th = max(0.10, float(upperLegLen))
    l_sn = max(0.10, float(lowerLegLen))
    l_ua = max(0.10, float(upperArmLen))

    # Kotlin OnlineTrackerPositionEstimator dtV & interior mask -> vectorized NumPy
    dt_v = np.zeros(n_i, dtype=np.float64)
    dt0 = float(t_sub[1] - t_sub[0]) if n_i >= 2 else 0.006
    dt_v[0] = _clamp(dt0, 0.0, MAX_DT_S) if math.isfinite(dt0) else 0.0
    diffs = np.diff(t_sub)
    finite_diffs = np.isfinite(diffs)
    dt_v[1:] = np.where(finite_diffs, np.clip(diffs, 0.0, MAX_DT_S), 0.0)

    t0 = float(t_sub[0])
    t_end = float(t_sub[n_i - 1])
    interior = (t_sub >= t0 + 0.35) & (t_sub <= t_end - 0.35)
    if int(np.count_nonzero(interior)) < 30:
        interior[:] = True

    r_buf = np.zeros(n_i * 9, dtype=np.float64)
    a_buf = np.zeros(n_i * 3, dtype=np.float64)
    slot_hip = _FilteredTrackerSlot(n_i)
    slot_a = _FilteredTrackerSlot(n_i)
    slot_b = _FilteredTrackerSlot(n_i)

    sig_k = np.zeros((NUM_TRACKERS, 3, 3), dtype=np.float64)
    quiet_frob_sq = BCLS_QUIET_K_FROB_MAX * BCLS_QUIET_K_FROB_MAX

    def _prepare_tracker_slot(k: int, dst: _FilteredTrackerSlot) -> None:
        extractTracker(k, r_buf, a_buf, dst.fresh)
        ik_math.zpSvf4AndAccelOptional(
            x=a_buf,
            n=n_i,
            d=3,
            t=t_sub,
            fcHz=4.5,
            gapResetS=MAX_DT_S,
            outFilt=a_buf,
            outD2=None,
        )
        ik_math.zpSvf4AndAccelOptional(
            x=r_buf,
            n=n_i,
            d=9,
            t=t_sub,
            fcHz=4.5,
            gapResetS=MAX_DT_S,
            outFilt=None,
            outD2=r_buf,
        )

        # Kotlin OnlineTrackerPositionEstimator quiet BCLS noise floor -> vectorized NumPy einsum
        k_3x3 = r_buf.reshape((n_i, 3, 3))
        k_sq = np.einsum("nij,nij->n", k_3x3, k_3x3)
        q_mask = interior & dst.fresh & np.isfinite(k_sq) & (k_sq < quiet_frob_sq) & (dt_v > 0.0)
        q_dt_sum = float(np.sum(dt_v[q_mask]))
        if q_dt_sum >= BCLS_MIN_QUIET_DT_S:
            km = k_3x3[q_mask]
            dm = dt_v[q_mask]
            sig_mat = np.einsum("n,nri,nrj->ij", dm, km, km) / q_dt_sum
            sig_k[k] = 0.5 * (sig_mat + sig_mat.T)
        else:
            sig_k[k] = 0.0
            sig_k[k, 0, 0] = BCLS_DEFAULT_SIGMA_K
            sig_k[k, 1, 1] = BCLS_DEFAULT_SIGMA_K
            sig_k[k, 2, 2] = BCLS_DEFAULT_SIGMA_K

        # Preserve Kotlin FloatArray storage rounding (OnlineTrackerPositionEstimator.kt:664-667)
        dst.aF[:] = a_buf.astype(np.float32)
        dst.kF[:] = r_buf.astype(np.float32)

    char_lens = (0.24, 0.32, 0.42, 0.42, 0.46, 0.46, 0.30, 0.30, 0.56)
    lam = COLD_LAMBDA
    work_a6 = np.empty(36, dtype=np.float64)
    v_mat6 = np.empty(36, dtype=np.float64)
    eigs6 = np.empty(6, dtype=np.float64)
    l_flat6 = np.empty(36, dtype=np.float64)
    sol6 = np.empty(6, dtype=np.float64)

    def _solve_edge(
        ed: EdgeDef,
        p_slot: _FilteredTrackerSlot,
        c_slot: _FilteredTrackerSlot,
    ) -> None:
        e = ed.index
        p = ed.parent
        c = ed.child
        nom = anat_cold[e]
        base_valid = interior & p_slot.fresh & c_slot.fresh
        if int(np.count_nonzero(base_valid)) < 25:
            out[ed.name] = np.array(nom, dtype=np.float64)
            return

        src_prior = priors[e] if len(priors[e]) == 6 else nom
        u_pr = np.array(src_prior, dtype=np.float64)
        u_cur = u_pr.copy()

        # Kotlin OnlineTrackerPositionEstimator batch IRLS inner sample filter -> vectorized NumPy
        p_af = p_slot.aF.reshape((n_i, 3)).astype(np.float64)
        c_af = c_slot.aF.reshape((n_i, 3)).astype(np.float64)
        p_kf = p_slot.kF.reshape((n_i, 3, 3)).astype(np.float64)
        c_kf = c_slot.kF.reshape((n_i, 3, 3)).astype(np.float64)

        ap_sq = np.einsum("ni,ni->n", p_af, p_af)
        ac_sq = np.einsum("ni,ni->n", c_af, c_af)
        kp_sq = np.einsum("nij,nij->n", p_kf, p_kf)
        kc_sq = np.einsum("nij,nij->n", c_kf, c_kf)

        ok_mask = (
            base_valid
            & (dt_v > 0.0)
            & np.isfinite(ap_sq)
            & np.isfinite(ac_sq)
            & (ap_sq <= _MAX_ACC_SQ)
            & (ac_sq <= _MAX_ACC_SQ)
            & np.isfinite(kp_sq)
            & np.isfinite(kc_sq)
            & (kp_sq <= _MAX_K_FROB_SQ)
            & (kc_sq <= _MAX_K_FROB_SQ)
        )
        kp = np.sqrt(np.where(ok_mask, kp_sq, 0.0))
        kc = np.sqrt(np.where(ok_mask, kc_sq, 0.0))
        ok_mask &= np.maximum(kp, kc) >= _BATCH_MIN_K_FROB
        if 2 <= e <= 5:
            ok_mask &= kc >= _BATCH_MIN_K_FROB

        y_m = c_af[ok_mask] - p_af[ok_mask]
        y_sq = np.einsum("mi,mi->m", y_m, y_m)
        fin_y = np.isfinite(y_sq)
        if not bool(np.all(fin_y)):
            idx_ok = np.flatnonzero(ok_mask)
            ok_mask[idx_ok[~fin_y]] = False
            y_m = y_m[fin_y]
            y_sq = y_sq[fin_y]

        m_cnt = int(y_m.shape[0])
        a_m = np.empty((m_cnt, 3, 6), dtype=np.float64)
        if m_cnt > 0:
            a_m[:, :, 0:3] = p_kf[ok_mask]
            a_m[:, :, 3:6] = -c_kf[ok_mask]
        dt_m = dt_v[ok_mask]

        d_base = max(CAUCHY_FLOOR_MPS2, CAUCHY_EDGE_LEN_COEFF * char_lens[e])
        d_sc = d_base + CAUCHY_Y_ALPHA * np.sqrt(y_sq)
        d_sc_sq = d_sc * d_sc

        g_raw = np.zeros((6, 6), dtype=np.float64)
        bias6 = np.zeros((6, 6), dtype=np.float64)
        for _iter in range(4):
            if m_cnt > 0:
                # Kotlin OnlineTrackerPositionEstimator batch IRLS Gram accumulation -> NumPy einsum
                pred = np.einsum("mij,j->mi", a_m, u_cur)
                diff = y_m - pred
                r_sq = np.einsum("mi,mi->m", diff, diff)
                fin_r = np.isfinite(r_sq)
                ratio_sq = np.where(fin_r, r_sq / d_sc_sq, 0.0)
                dt_c = np.where(fin_r, dt_m / (1.0 + ratio_sq * ratio_sq), 0.0)
                w_dt_sum = float(np.sum(dt_c))
                rhs_e = np.einsum("m,mij,mi->j", dt_c, a_m, y_m)
                g_raw = np.einsum("m,mij,mik->jk", dt_c, a_m, a_m)
                g_raw = 0.5 * (g_raw + g_raw.T)
            else:
                w_dt_sum = 0.0
                rhs_e = np.zeros(6, dtype=np.float64)
                g_raw.fill(0.0)

            bias6.fill(0.0)
            bias6[0:3, 0:3] = w_dt_sum * sig_k[p]
            bias6[3:6, 3:6] = w_dt_sum * sig_k[c]

            g_flat = g_raw.ravel()
            if not ik_math.cyclicJacobiSymmetric(
                6, g_flat, 0, eigs6, work_a6, v_mat6, ascending=False
            ):
                u_cur[:] = nom
                break

            # Kotlin OnlineTrackerPositionEstimator BCLS mode debiasing + Tikhonov ramp -> NumPy
            v_mat = v_mat6.reshape((6, 6))
            raw_d = np.maximum(0.0, eigs6)
            b_d = np.einsum("rk,rc,ck->k", v_mat, bias6, v_mat)
            b_pos = np.maximum(0.0, b_d)
            apply_deb = (
                (w_dt_sum > 1e-6)
                & (raw_d > _BATCH_BCLS_NOISE_MULT * b_pos)
                & (raw_d >= _BATCH_BCLS_RAW_MIN)
            )
            eb_fl = np.where(
                apply_deb,
                np.maximum(raw_d - b_pos, BCLS_RAW_FLOOR_FRAC * raw_d),
                raw_d,
            )
            lam_mode = np.where(
                eb_fl < _BATCH_WEAK_EIG_REF,
                np.minimum(
                    lam * 100.0,
                    lam * np.power(_BATCH_WEAK_EIG_REF / np.maximum(eb_fl, 0.5), _BATCH_WEAK_EIG_POW),
                ),
                lam,
            )
            mat_deb = (v_mat * (eb_fl + lam_mode)) @ v_mat.T
            mat_deb = 0.5 * (mat_deb + mat_deb.T)
            mat_bias = (v_mat * lam_mode) @ v_mat.T
            rhs_deb = rhs_e + mat_bias @ u_pr
            ok_sol = ik_math.solveSpdCholeskyInPlace(
                6, mat_deb.ravel(), rhs_deb, sol6, l_flat6
            )
            u_cur[:] = sol6 if ok_sol else u_pr
            _clamp_edge_anatomical_static(e, u_cur, l_hp, l_ch, l_th, l_sn, l_ua)

        mat_diff = g_raw - bias6
        ok_final = ik_math.cyclicJacobiSymmetric(
            6, mat_diff.ravel(), 0, eigs6, work_a6, v_mat6, ascending=True
        )
        min_eig = math.inf if ok_final else math.nan
        if ok_final:
            v_mat = v_mat6.reshape((6, 6))
            raw_diag = np.einsum("rk,rc,ck->k", v_mat, g_raw, v_mat)
            chk = np.clip(eigs6, 0.0, np.maximum(0.0, raw_diag))
            min_eig = float(np.min(chk))

        if not math.isfinite(min_eig) or min_eig < 2.0 or not bool(np.all(np.isfinite(u_cur))):
            u_cur[:] = nom

        max_p = 0.28 if (e == 6 or e == 7) else 0.15
        max_c = 0.23 if (e == 1 or e == EDGE_HIP_CHEST_DIRECT) else 0.15
        max_rad_p = _max_warm_start_radial(e, is_child=False)
        max_rad_c = _max_warm_start_radial(e, is_child=True)
        _clamp_radial_and_norm3(u_cur, 0, max_rad_p, 0.445)
        _clamp_radial_and_norm3(u_cur, 3, max_rad_c, 0.445)
        _clamp_endpoint_deviation3(u_cur, 0, nom, max_p)
        _clamp_endpoint_deviation3(u_cur, 3, nom, max_c)
        _clamp_radial_and_norm3(u_cur, 0, max_rad_p, 0.445)
        _clamp_radial_and_norm3(u_cur, 3, max_rad_c, 0.445)
        if not _is_valid_single_edge_geometry(
            e,
            float(u_cur[0]),
            float(u_cur[1]),
            float(u_cur[2]),
            float(u_cur[3]),
            float(u_cur[4]),
            float(u_cur[5]),
        ):
            u_cur[:] = nom
        out[ed.name] = u_cur.copy()

    # Tree traversal: each active tracker filtered once while holding <= 3 tracker slots.
    _prepare_tracker_slot(0, slot_hip)

    _prepare_tracker_slot(3, slot_a)
    _solve_edge(EDGES[2], slot_hip, slot_a)
    _prepare_tracker_slot(5, slot_b)
    _solve_edge(EDGES[4], slot_a, slot_b)

    _prepare_tracker_slot(4, slot_a)
    _solve_edge(EDGES[3], slot_hip, slot_a)
    _prepare_tracker_slot(6, slot_b)
    _solve_edge(EDGES[5], slot_a, slot_b)

    if hasWaist:
        _prepare_tracker_slot(1, slot_a)
        _solve_edge(EDGES[0], slot_hip, slot_a)
        _prepare_tracker_slot(2, slot_b)
        _solve_edge(EDGES[1], slot_a, slot_b)
    else:
        _prepare_tracker_slot(2, slot_b)
        _solve_edge(EDGE_HIP_CHEST, slot_hip, slot_b)

    if hasLeftArm:
        _prepare_tracker_slot(7, slot_a)
        _solve_edge(EDGES[6], slot_b, slot_a)
    if hasRightArm:
        _prepare_tracker_slot(8, slot_a)
        _solve_edge(EDGES[7], slot_b, slot_a)

    return out


# ---------------------------------------------------------------------------
# OnlineTrackerPositionEstimator (OnlineTrackerPositionEstimator.kt:33-4663)
# ---------------------------------------------------------------------------


class OnlineTrackerPositionEstimator:
    """Causal online 3D tracker strap offset estimator (mirror of Kotlin OTPE)."""

    # Companion constants mirrored as class attributes
    EdgeDef = EdgeDef
    EdgeStatusSnapshot = EdgeStatusSnapshot
    EdgeSnapshot = EdgeStatusSnapshot
    StrapSnapshot = StrapSnapshot

    NUM_TRACKERS: int = NUM_TRACKERS
    NUM_EDGES: int = NUM_EDGES
    EDGE_HIP_CHEST_DIRECT: int = EDGE_HIP_CHEST_DIRECT
    TOTAL_EDGE_SLOTS: int = TOTAL_EDGE_SLOTS
    CHANNELS_PER_TRACKER: int = CHANNELS_PER_TRACKER
    FC_HZ: float = FC_HZ
    WC: float = WC
    WC2: float = WC2
    COM_LP_FC_HZ: float = COM_LP_FC_HZ
    COM_LP_WC: float = COM_LP_WC
    COM_LP_WC2: float = COM_LP_WC2
    COM_HP_FC_HZ: float = COM_HP_FC_HZ
    COM_HP_WC: float = COM_HP_WC
    COM_WARMUP_S: float = COM_WARMUP_S
    AUX_E8_POST_LOCK_GRACE_S: float = AUX_E8_POST_LOCK_GRACE_S
    E0_DISTURB_COOLDOWN_S: float = E0_DISTURB_COOLDOWN_S
    E0_NON_UPRIGHT_WEIGHT: float = E0_NON_UPRIGHT_WEIGHT
    RESET_WARMUP_S: float = RESET_WARMUP_S
    STALE_RECOVERY_WARMUP_S: float = STALE_RECOVERY_WARMUP_S
    MAX_DT_S: float = MAX_DT_S
    MAX_ACC_MPS2: float = MAX_ACC_MPS2
    MAX_K_FROB: float = MAX_K_FROB
    MIN_EDGE_K_FROB: float = MIN_EDGE_K_FROB
    TORSO_K_FROB_MIN: float = TORSO_K_FROB_MIN
    TORSO_CO_MOVE_K_MIN: float = TORSO_CO_MOVE_K_MIN
    TORSO_K_FROB_FULL: float = TORSO_K_FROB_FULL
    CAUCHY_FLOOR_MPS2: float = CAUCHY_FLOOR_MPS2
    CAUCHY_EDGE_LEN_COEFF: float = CAUCHY_EDGE_LEN_COEFF
    CAUCHY_Y_ALPHA: float = CAUCHY_Y_ALPHA
    ANAT_AXIAL_FRAC: float = ANAT_AXIAL_FRAC
    MAX_AGE_MS: float = MAX_AGE_MS
    MAX_LEVER_M: float = MAX_LEVER_M
    COLD_LAMBDA: float = COLD_LAMBDA
    WARM_LAMBDA: float = WARM_LAMBDA
    SIGMA_MIN_THRESH: float = SIGMA_MIN_THRESH
    TORSO_SIGMA_MIN_THRESH: float = TORSO_SIGMA_MIN_THRESH
    TORSO_EIG1_MIN_THRESH: float = TORSO_EIG1_MIN_THRESH
    TORSO_EIG3_MIN_THRESH: float = TORSO_EIG3_MIN_THRESH
    BCLS_QUIET_K_FROB_MAX: float = BCLS_QUIET_K_FROB_MAX
    BCLS_MIN_QUIET_DT_S: float = BCLS_MIN_QUIET_DT_S
    BCLS_DEFAULT_SIGMA_K: float = BCLS_DEFAULT_SIGMA_K
    BCLS_RAW_FLOOR_FRAC: float = BCLS_RAW_FLOOR_FRAC
    STAB_THRESH_M: float = STAB_THRESH_M
    STAB_WINDOW_S: float = STAB_WINDOW_S
    HIST_CAP: int = HIST_CAP
    VERIFY_MIN_EXC_S: float = VERIFY_MIN_EXC_S
    VERIFY_MIN_Y2: float = VERIFY_MIN_Y2
    VERIFY_MIN_Y_MPS2: float = VERIFY_MIN_Y_MPS2
    VERIFY_MIN_EIG: float = VERIFY_MIN_EIG
    VERIFY_MAX_REL_RMS: float = VERIFY_MAX_REL_RMS
    VERIFY_MAX_DU_M: float = VERIFY_MAX_DU_M
    MOUNT_ROT_APPLY_MIN_DEG: float = MOUNT_ROT_APPLY_MIN_DEG
    MOUNT_ROT_INVALIDATE_DEG: float = MOUNT_ROT_INVALIDATE_DEG
    VERIFY_REL_DU_GATE_M: float = VERIFY_REL_DU_GATE_M
    SLIP_BOUT_EXC_S: float = SLIP_BOUT_EXC_S
    SLIP_BOUT_MIN_Y2: float = SLIP_BOUT_MIN_Y2
    SLIP_BOUT_SEP_S: float = SLIP_BOUT_SEP_S
    SLIP_MAX_REL_RMS: float = SLIP_MAX_REL_RMS
    SLIP_MIN_REL_RMS_FOR_DU: float = SLIP_MIN_REL_RMS_FOR_DU
    SLIP_MAX_DU_M: float = SLIP_MAX_DU_M
    SLIP_CONSECUTIVE_BOUTS: int = SLIP_CONSECUTIVE_BOUTS

    ROLE_NAMES = ROLE_NAMES
    EDGES = EDGES
    EDGE_HIP_CHEST = EDGE_HIP_CHEST
    ALL_EDGES = ALL_EDGES

    buildAnatColdPriors = staticmethod(buildAnatColdPriors)
    isValidSavedStrapOffsets = staticmethod(isValidSavedStrapOffsets)
    solveBatchZpSvf4WarmStart = staticmethod(solveBatchZpSvf4WarmStart)
    solveBatchZpSvf4WarmStartStreaming = staticmethod(solveBatchZpSvf4WarmStartStreaming)

    def __init__(
        self,
        onAllGreenPersist: Optional[Callable[[dict[str, list[float]]], None]] = None,
    ) -> None:
        self._onAllGreenPersist = onAllGreenPersist

        self.enabled: bool = True
        self.warmStarted: bool = False
        self.hasCleanReset: bool = False

        self._lambdaPrior: float = COLD_LAMBDA
        self._sessionLockedGreen: bool = False
        self._persistedAllGreen: bool = False
        self._loggedPersistReject: bool = False

        # Upright + live-HMD Gram accumulation guard state
        self._yStandRef: float = 0.0
        self._yStandRefSamples: int = 0
        self._yStandStepDwellS: float = 0.0
        self._yStandStepFrozenS: float = 0.0
        self._yStandStepSumY: float = 0.0
        self._yStandStepCount: int = 0

        self._externalHmdOffHead: bool = False
        self._externalE0Disturbed: bool = False
        self._e0DisturbCooldownS: float = 0.0
        self._hasHmdVelAnchor: bool = False
        self._hmdVelAnchorPos: list[float] = [0.0, 0.0, 0.0]
        self._hmdVelAnchorQ: list[float] = [0.0, 0.0, 0.0, 1.0]
        self._hmdVelAnchorClockS: float = 0.0
        self._hmdSpdLatest: float = 0.0
        self._hmdRotDegSLatest: float = 0.0
        self._hasPrevHmdOmegaQ: bool = False
        self._prevHmdOmegaQ: list[float] = [0.0, 0.0, 0.0, 1.0]
        self.hmdInstOmegaDegS: float = 0.0

        # SVF4 state for 9 trackers x 12 channels (108 contiguous float64s for vectorized 200 Hz steady step)
        self._totalCh: int = NUM_TRACKERS * CHANNELS_PER_TRACKER
        self._xNow: np.ndarray = np.zeros(self._totalCh, dtype=np.float64)
        self._xPrev: np.ndarray = np.zeros(self._totalCh, dtype=np.float64)
        self._svfY: np.ndarray = np.zeros((4, self._totalCh), dtype=np.float64)
        self._y1: np.ndarray = self._svfY[0]
        self._y2: np.ndarray = self._svfY[1]
        self._y3: np.ndarray = self._svfY[2]
        self._y4: np.ndarray = self._svfY[3]
        self._svfM: np.ndarray = np.zeros((4, 4), dtype=np.float64)
        self._svfCu: np.ndarray = np.zeros((4, 1), dtype=np.float64)
        self._svfU: np.ndarray = np.zeros(self._totalCh, dtype=np.float64)
        self._svfYTmp: np.ndarray = np.zeros((4, self._totalCh), dtype=np.float64)

        # SVF4 state for HMD neck-pivot position (3 channels -> ah_f = (s^2 H)[p_neck])
        self._phPrev: list[float] = [0.0, 0.0, 0.0]
        self._py1: list[float] = [0.0, 0.0, 0.0]
        self._py2: list[float] = [0.0, 0.0, 0.0]
        self._py3: list[float] = [0.0, 0.0, 0.0]
        self._py4: list[float] = [0.0, 0.0, 0.0]

        # Low-pass common-mode CoM band [0.25, 0.90] Hz state (15 channels: aCh(3), pNeck(3), rCh(9))
        self._comChCount: int = 15
        self._comXNow: list[float] = [0.0] * self._comChCount
        self._comXPrev: list[float] = [0.0] * self._comChCount
        self._comY1: list[float] = [0.0] * self._comChCount
        self._comY2: list[float] = [0.0] * self._comChCount
        self._comY3: list[float] = [0.0] * self._comChCount
        self._comY4: list[float] = [0.0] * self._comChCount
        self._comHp1: list[float] = [0.0] * self._comChCount
        self._comHp2: list[float] = [0.0] * self._comChCount

        # Latest filtered outputs (reused by AutoHeadingRecovery)
        self.aF: list[float] = [0.0] * (NUM_TRACKERS * 3)
        self.kF: list[float] = [0.0] * (NUM_TRACKERS * 9)
        self.rAdjLatest: list[float] = [0.0] * (NUM_TRACKERS * 9)
        self.ahF: list[float] = [0.0, 0.0, 0.0]
        self.pHmdLatest: list[float] = [0.0, 0.0, 0.0]
        self.aComCh: list[float] = [0.0, 0.0, 0.0]
        self.ahCom: list[float] = [0.0, 0.0, 0.0]
        self.kComCh: list[float] = [0.0] * 9

        self.svfValid: bool = False
        self.comValid: bool = False

        self._svfInitialized: bool = False
        self._warmupRemainingS: float = RESET_WARMUP_S
        self._comWarmupRemainingS: float = COM_WARMUP_S
        self._staleHoldDtS: float = 0.0
        self._auxE8PostLockRemainingS: float = AUX_E8_POST_LOCK_GRACE_S
        self._lastTickNs: int = 0
        self._elapsedS: float = 0.0
        self._nextSolveAtS: float = 1.0

        self.tAccumS: float = 0.0
        self.nUpdates: int = 0

        # Per-edge 6x6 Gram matrices, rhs, nominal/active prior, solved u_hat (0..7 + 8 direct HIP->CHEST)
        self._totalEdges: int = TOTAL_EDGE_SLOTS
        te = self._totalEdges
        self._gram: list[list[float]] = [[0.0] * 36 for _ in range(te)]
        self._rhs: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._uNominal: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._uMinimax: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._uPrior: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._uOnlineHat: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._uHat: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._uHeadingArmOnlineHat: list[list[float]] = [[0.0] * 6 for _ in range(2)]
        self._uHeadingArmHat: list[list[float]] = [[0.0] * 6 for _ in range(2)]
        self._armGram: list[list[float]] = [[0.0] * 36 for _ in range(2)]
        self._armRhs: list[list[float]] = [[0.0] * 6 for _ in range(2)]
        self._armWeightedDt: list[float] = [0.0, 0.0]
        self._lastUseAnatColdPriors: bool = True
        self._edgeLambda: list[float] = [COLD_LAMBDA] * te
        self._edgeGreen: list[bool] = [False] * te
        self._edgeOnlineMinEig: list[float] = [0.0] * te
        self._edgeMinEig: list[float] = [0.0] * te
        self._edgeStabCm: list[float] = [999.0] * te

        # Background Reference Estimator strap fusion state
        self.currentMountEpoch: int = 0
        self._lastAppliedBgSeq: int = -1
        self._minAllowedBgSeq: int = 0
        self._bgHasCachedRes: bool = False
        self._bgCachedMountEpoch: int = -1
        self._bgLastUBg: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._bgLastGBg: list[list[float]] = [[0.0] * 36 for _ in range(te)]
        self._bgLastRhsBg: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._bgLastHasRhs: list[bool] = [False] * te
        self._bgLastMinEig: list[float] = [0.0] * te
        self._bgLastSlipClean: list[bool] = [False] * te
        self._bgLastPrevU: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._bgHasPrevU: list[bool] = [False] * te
        self._bgUClamped: list[float] = [0.0] * 6

        self._edgeVerifying: list[bool] = [False] * te
        self._edgeVerifiedLock: list[bool] = [False] * te
        self._edgeWarmTrusted: list[bool] = [False] * te
        self._verSumY2: list[float] = [0.0] * te
        self._verExcS: list[float] = [0.0] * te
        self._verNextEigCheckS: list[float] = [0.0] * te
        self._lastVerifyRelRms: list[float] = [math.nan] * te
        self._lastVerifyDuM: list[float] = [math.nan] * te
        self._lastVerifyMinEig: list[float] = [math.nan] * te

        # Post-GREEN multi-bout slip monitor state
        self._slipSumY2: list[float] = [0.0] * te
        self._slipExcS: list[float] = [0.0] * te
        self._slipBadBouts: list[int] = [0] * te
        self._slipLastBoutClockS: list[float] = [-1e9] * te
        self._edgeSuspectedSlip: list[bool] = [False] * te

        # Bout-local 2D horizontal yaw-invariant sufficient statistics
        self._boutPpp: list[list[float]] = [[0.0] * 16 for _ in range(te)]
        self._boutPcc: list[list[float]] = [[0.0] * 16 for _ in range(te)]
        self._boutBy: list[list[float]] = [[0.0] * 16 for _ in range(te)]
        self._boutBxz: list[list[float]] = [[0.0] * 16 for _ in range(te)]
        self._boutBjxz: list[list[float]] = [[0.0] * 16 for _ in range(te)]

        # Coherence-gated rolling 2D parent-child yaw alignment
        self._coldYawAlignActive: list[bool] = [False] * te
        self._edgeEmaAc: list[float] = [0.0] * te
        self._edgeEmaAs: list[float] = [0.0] * te
        self._edgeEmaEpp: list[float] = [0.0] * te
        self._edgeEmaEcc: list[float] = [0.0] * te
        self._edgeCos: list[float] = [1.0] * te
        self._edgeSin: list[float] = [0.0] * te

        self.hasWaist: bool = True
        self.hasLeftArm: bool = True
        self.hasRightArm: bool = True

        # Per-slot RF-dropout hold/warmup tracking
        self._slotStaleHoldDtS: list[float] = [0.0] * NUM_TRACKERS
        self._slotWarmupRemainingS: list[float] = [0.0] * NUM_TRACKERS
        self._slotInitialized: list[bool] = [False] * NUM_TRACKERS
        self._slotMaxAgeMs: list[float] = [MAX_AGE_MS] * NUM_TRACKERS
        self._slotFreshScratch: list[bool] = [False] * NUM_TRACKERS
        self._slotUsableScratch: list[bool] = [False] * NUM_TRACKERS
        self._slotExcludedFromRigStale: list[bool] = [False] * NUM_TRACKERS
        self._hmdMaxAgeMs: float = MAX_AGE_MS
        self._hmdStaleHoldDtS: float = 0.0
        self._hmdWarmupRemainingS: float = 0.0
        self._hmdSvfInitialized: bool = False
        self._comStaleHoldDtS: float = 0.0
        self._comInitialized: bool = False
        self.svfUsableSlotMask: int = 0

        # CHEST->HEAD 3x3 Gram for AutoHeadingRecovery room anchor
        self._gramCh: list[float] = [0.0] * 9
        self._rhsCh: list[float] = [0.0, 0.0, 0.0]
        self._uChPrior: list[float] = [0.0, 0.329, 0.0]
        self.uChHat: list[float] = [0.0, 0.329, 0.0]

        # Synchronized heading snapshot for concurrent AutoHeadingRecovery reads
        self._headingSnapshotLock = threading.Lock()
        self._headingEdgesSnap: list[list[float]] = [[0.0] * 6 for _ in range(te)]
        self._uChSnap: list[float] = [0.0, 0.329, 0.0]

        # Per-slot last observed (mountRotFix * tposeDownFix).unit() (x,y,z,w)
        self._lastMountRotFixQ4: list[float] = [0.0] * (NUM_TRACKERS * 4)
        for k in range(NUM_TRACKERS):
            self._lastMountRotFixQ4[k * 4 + 3] = 1.0
        self._hasLastMountRotFix: list[bool] = [False] * NUM_TRACKERS
        self._mountDeltaMat9: list[float] = [0.0] * (NUM_TRACKERS * 9)
        self._mountDeltaDeg: list[float] = [0.0] * NUM_TRACKERS
        self._mountDeltaValid: list[bool] = [False] * NUM_TRACKERS

        # 1 Hz stability ring buffer (16 snapshots x 9*6 floats)
        self._histTime: list[float] = [-1e9] * HIST_CAP
        self._histU: list[list[float]] = [[0.0] * (te * 6) for _ in range(HIST_CAP)]
        self._histWrite: int = 0
        self._histCount: int = 0

        # Hot-path scalar scratch lists
        self._aEdge: list[float] = [0.0] * 18
        self._yEdge: list[float] = [0.0, 0.0, 0.0]
        self._rEdge: list[float] = [0.0, 0.0, 0.0]
        self._ageScratch: list[float] = [0.0] * NUM_TRACKERS
        self._kFrob: list[float] = [0.0] * NUM_TRACKERS
        self._quietDt: list[float] = [0.0] * NUM_TRACKERS
        self._quietKtk: list[list[float]] = [[0.0] * 9 for _ in range(NUM_TRACKERS)]
        self._edgeWeightedDt: list[float] = [0.0] * te
        self._bclsSigK: list[list[float]] = [[0.0] * 9 for _ in range(NUM_TRACKERS)]
        self._bclsBias6: list[float] = [0.0] * 36
        self._bclsG6: list[float] = [0.0] * 36
        self._bclsEigTmp: list[float] = [0.0] * 6
        self._bclsEvalAsc: list[float] = [0.0] * 6
        self._bclsRawDiag: list[float] = [0.0] * 6
        self._boutXp: list[float] = [0.0] * 12
        self._boutXc: list[float] = [0.0] * 12
        self._boutG6: list[float] = [0.0] * 36
        self._boutB6: list[float] = [0.0] * 6
        self._boutU6: list[float] = [0.0] * 6
        self._boutLastRelRms: float = 0.0
        self._boutLastDuM: float = 0.0
        self._boutLastMinEig: float = 0.0
        self._boutLastCos: float = 1.0
        self._boutLastSin: float = 0.0

        # Pre-allocated NumPy scratch buffers for 1 Hz 6x6 / 3x3 Cholesky & eigendecomp
        self._npMat6: np.ndarray = np.empty(36, dtype=np.float64)
        self._npL6: np.ndarray = np.empty(36, dtype=np.float64)
        self._npX6: np.ndarray = np.empty(6, dtype=np.float64)
        self._npRhs6: np.ndarray = np.empty(6, dtype=np.float64)
        self._npMat3: np.ndarray = np.empty(9, dtype=np.float64)
        self._npL3: np.ndarray = np.empty(9, dtype=np.float64)
        self._npX3: np.ndarray = np.empty(3, dtype=np.float64)
        self._npRhs3: np.ndarray = np.empty(3, dtype=np.float64)
        self._npDiff6: np.ndarray = np.empty(36, dtype=np.float64)
        self._npWorkA36: np.ndarray = np.empty(36, dtype=np.float64)
        self._npV36: np.ndarray = np.empty(36, dtype=np.float64)
        self._npEigs6: np.ndarray = np.empty(6, dtype=np.float64)
        self._npSym6: np.ndarray = np.empty(36, dtype=np.float64)
        self._npBgMat6: np.ndarray = np.empty(36, dtype=np.float64)
        self._npBgL6: np.ndarray = np.empty(36, dtype=np.float64)
        self._npBgRhs6: np.ndarray = np.empty(6, dtype=np.float64)
        self._npBgSol6: np.ndarray = np.empty(6, dtype=np.float64)

        # Bone lengths for anatomical axial bounds & Cauchy-4 edge scale
        self._boneHipLen: float = 0.04
        self._boneLCh: float = 0.40
        self._boneWaistLen: float = 0.18
        self._boneUpperLegLen: float = 0.42
        self._boneLowerLegLen: float = 0.50
        self._boneUpperArmLen: float = 0.30
        self._headShiftM: float = 0.10
        self._neckLengthM: float = 0.10
        self._pHmdSvf: list[float] = [0.0, 0.0, 0.0]
        self._rHmdScratch: list[float] = [0.0] * 9
        self._edgeCharLen: list[float] = [
            0.5 * (0.04 + 0.18),
            0.5 * (0.18 + 0.40),
            0.42,
            0.42,
            0.5 * (0.42 + 0.50),
            0.5 * (0.42 + 0.50),
            0.30,
            0.30,
            0.5 * (0.04 + 0.18 + 0.40),
        ]

        self.lastSnapshot: StrapSnapshot = self._buildSnapshot()

        self.setNominalPriors(
            upperChestLen=0.16,
            chestLen=0.16,
            waistLen=0.20,
            hipLen=0.04,
            upperLegLen=0.42,
            lowerLegLen=0.50,
            upperArmLen=0.26,
            hipsWidth=0.26,
            shouldersWidth=0.35,
        )

    def refreshSnapshot(self) -> StrapSnapshot:
        snap = self._buildSnapshot()
        self.lastSnapshot = snap
        return snap

    def setPersistCallback(
        self,
        cb: Optional[Callable[[dict[str, list[float]]], None]],
    ) -> None:
        self._onAllGreenPersist = cb

    def setHeadNeckOffsets(self, headShift: float, neckLength: float) -> None:
        """Set HMD-to-head (HEAD) and neck (NECK) bone offsets so SVF4 tracks cervical neck base."""
        self._headShiftM = max(0.0, float(headShift))
        self._neckLengthM = max(0.0, float(neckLength))

    def setNominalPriorsFromSkeleton(
        self,
        skeleton: HumanSkeleton,
        useAnatomicalColdPriors: bool = True,
    ) -> None:
        hpm = skeleton.humanPoseManager
        self.setHeadNeckOffsets(
            headShift=float(hpm.getOffset(SkeletonConfigOffsets.HEAD)),
            neckLength=float(hpm.getOffset(SkeletonConfigOffsets.NECK)),
        )
        has_pelvis = (skeleton.hipTracker is not None) or (skeleton.waistTracker is not None)
        has_chest = (skeleton.chestTracker is not None) or (skeleton.upperChestTracker is not None)
        has_legs = (
            skeleton.leftUpperLegTracker is not None
            and skeleton.rightUpperLegTracker is not None
            and skeleton.leftLowerLegTracker is not None
            and skeleton.rightLowerLegTracker is not None
        )
        if has_pelvis and has_chest and has_legs:
            self.hasWaist = (skeleton.hipTracker is not None) and (skeleton.waistTracker is not None)
            self.hasLeftArm = skeleton.leftUpperArmTracker is not None
            self.hasRightArm = skeleton.rightUpperArmTracker is not None
        self.setNominalPriors(
            upperChestLen=float(hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST)),
            chestLen=float(hpm.getOffset(SkeletonConfigOffsets.CHEST)),
            waistLen=float(hpm.getOffset(SkeletonConfigOffsets.WAIST)),
            hipLen=float(hpm.getOffset(SkeletonConfigOffsets.HIP)),
            upperLegLen=float(hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG)),
            lowerLegLen=float(hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG)),
            upperArmLen=float(hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM)),
            hipsWidth=float(hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH)),
            shouldersWidth=float(hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH)),
            useAnatomicalColdPriors=useAnatomicalColdPriors,
        )

    def setNominalPriors(
        self,
        upperChestLen: float,
        chestLen: float,
        waistLen: float,
        hipLen: float,
        upperLegLen: float,
        lowerLegLen: float,
        upperArmLen: float,
        hipsWidth: float,
        shouldersWidth: float,
        useAnatomicalColdPriors: bool = False,
    ) -> None:
        uc = float(upperChestLen)
        ch = float(chestLen)
        wa = float(waistLen)
        hp = float(hipLen)
        ul = float(upperLegLen)
        ll = float(lowerLegLen)
        ua = float(upperArmLen)
        hw = float(hipsWidth)
        sw = float(shouldersWidth)

        self._boneHipLen = max(0.02, hp)
        self._boneWaistLen = max(0.05, wa)
        self._boneUpperLegLen = max(0.10, ul)
        self._boneLowerLegLen = max(0.10, ll)
        self._boneUpperArmLen = max(0.10, ua)
        l_ch = uc + ch
        self._boneLCh = max(0.10, l_ch)

        self._edgeCharLen[0] = 0.5 * (self._boneHipLen + self._boneWaistLen)
        self._edgeCharLen[1] = 0.5 * (self._boneWaistLen + self._boneLCh)
        self._edgeCharLen[2] = self._boneUpperLegLen
        self._edgeCharLen[3] = self._boneUpperLegLen
        self._edgeCharLen[4] = 0.5 * (self._boneUpperLegLen + self._boneLowerLegLen)
        self._edgeCharLen[5] = 0.5 * (self._boneUpperLegLen + self._boneLowerLegLen)
        self._edgeCharLen[6] = self._boneUpperArmLen
        self._edgeCharLen[7] = self._boneUpperArmLen
        self._edgeCharLen[EDGE_HIP_CHEST_DIRECT] = 0.5 * (
            self._boneHipLen + self._boneWaistLen + self._boneLCh
        )
        self._lastUseAnatColdPriors = bool(useAnatomicalColdPriors)

        _fill_nominal_50_priors(
            dst=self._uMinimax,
            upperChestLen=uc,
            chestLen=ch,
            waistLen=wa,
            hipLen=hp,
            upperLegLen=ul,
            lowerLegLen=ll,
            upperArmLen=ua,
            hipsWidth=hw,
            shouldersWidth=sw,
        )
        if useAnatomicalColdPriors:
            _fill_anat_cold_priors(
                dst=self._uNominal,
                upperChestLen=uc,
                chestLen=ch,
                waistLen=wa,
                hipLen=hp,
                upperLegLen=ul,
                lowerLegLen=ll,
                upperArmLen=ua,
                hipsWidth=hw,
                shouldersWidth=sw,
            )
        else:
            for e in range(self._totalEdges):
                self._uNominal[e][:] = self._uMinimax[e]

        self._uChPrior[0] = 0.0
        self._uChPrior[1] = max(0.14, self._boneLCh * 0.45)
        self._uChPrior[2] = 0.0

        updated_any = False
        for e in range(self._totalEdges):
            if (
                not self.warmStarted
                and not self._edgeGreen[e]
                and not self._edgeVerifying[e]
                and not self._edgeVerifiedLock[e]
            ):
                nom = self._uNominal[e]
                self._uPrior[e][:] = nom
                self._uOnlineHat[e][:] = nom
                self._uHat[e][:] = nom
                if e == 6 or e == 7:
                    mm = self._uMinimax[e]
                    self._uHeadingArmOnlineHat[e - 6][:] = mm
                    self._uHeadingArmHat[e - 6][:] = mm
                updated_any = True
        if not self.warmStarted:
            self.uChHat[:] = self._uChPrior
        self._publishHeadingSnapshot()
        if updated_any:
            self.lastSnapshot = self._buildSnapshot()

    def _isEdgeWithinNominalDev(
        self,
        e: int,
        v0: float,
        v1: float,
        v2: float,
        v3: float,
        v4: float,
        v5: float,
    ) -> bool:
        nom = self._uNominal[e]
        dp = math.sqrt(
            (v0 - nom[0]) * (v0 - nom[0])
            + (v1 - nom[1]) * (v1 - nom[1])
            + (v2 - nom[2]) * (v2 - nom[2])
        )
        dc = math.sqrt(
            (v3 - nom[3]) * (v3 - nom[3])
            + (v4 - nom[4]) * (v4 - nom[4])
            + (v5 - nom[5]) * (v5 - nom[5])
        )
        max_dev_p = MAX_SAVED_RADIAL_M if (e == 6 or e == 7) else 0.16
        max_dev_c = 0.24 if (e == 1 or e == EDGE_HIP_CHEST_DIRECT) else 0.16
        return dp <= max_dev_p and dc <= max_dev_c

    def _applyWarmStartEdges(
        self,
        savedOffsets: Mapping[str, Sequence[float]],
        edgeOk: list[bool],
        loadedCount: int,
    ) -> None:
        self._edgeWarmTrusted = [False] * self._totalEdges
        for ed in ALL_EDGES:
            e = ed.index
            vals = savedOffsets.get(ed.name) if edgeOk[e] else None
            if vals is not None and len(vals) == 6:
                for i in range(6):
                    fv = float(vals[i])
                    self._uPrior[e][i] = fv
                    self._uOnlineHat[e][i] = fv
                    self._uHat[e][i] = fv
                self._edgeLambda[e] = WARM_LAMBDA
                self._edgeWarmTrusted[e] = True
                if e == 6 or e == 7:
                    a_idx = e - 6
                    self._uHeadingArmOnlineHat[a_idx][:] = self._uHat[e]
                    self._uHeadingArmHat[a_idx][:] = self._uHat[e]
                    self._armGram[a_idx] = [0.0] * 36
                    self._armRhs[a_idx] = [0.0] * 6
                    self._armWeightedDt[a_idx] = 0.0
            else:
                nom = self._uNominal[e]
                self._uPrior[e][:] = nom
                self._uOnlineHat[e][:] = nom
                self._uHat[e][:] = nom
                if e == 6 or e == 7:
                    a_idx = e - 6
                    mm = self._uMinimax[e]
                    self._uHeadingArmOnlineHat[a_idx][:] = mm
                    self._uHeadingArmHat[a_idx][:] = mm
                    self._armGram[a_idx] = [0.0] * 36
                    self._armRhs[a_idx] = [0.0] * 6
                    self._armWeightedDt[a_idx] = 0.0
                self._edgeLambda[e] = COLD_LAMBDA
            self._edgeGreen[e] = False
            self._edgeVerifying[e] = False
            self._edgeVerifiedLock[e] = False
            self._verSumY2[e] = 0.0
            self._verExcS[e] = 0.0
            self._verNextEigCheckS[e] = 0.0
            self._lastVerifyRelRms[e] = math.nan
            self._lastVerifyDuM[e] = math.nan
            self._lastVerifyMinEig[e] = math.nan
            self._resetSlipStateForEdge(e)
            self._resetEdgeYawAlign(e)
        self.warmStarted = loadedCount > 0
        self._lambdaPrior = WARM_LAMBDA if loadedCount > 0 else COLD_LAMBDA
        self._publishHeadingSnapshot()
        self.lastSnapshot = self._buildSnapshot()

    def loadWarmStart(self, savedOffsets: Mapping[str, Sequence[float]]) -> bool:
        if not isValidSavedStrapOffsets(savedOffsets):
            return False
        edge_ok = [False] * self._totalEdges
        loaded_count = 0
        for ed in ALL_EDGES:
            e = ed.index
            vals = savedOffsets.get(ed.name)
            if vals is None:
                continue
            if self._isEdgeWithinNominalDev(
                e,
                float(vals[0]),
                float(vals[1]),
                float(vals[2]),
                float(vals[3]),
                float(vals[4]),
                float(vals[5]),
            ):
                edge_ok[e] = True
                loaded_count += 1
        if loaded_count == 0:
            return False
        self._applyWarmStartEdges(savedOffsets, edge_ok, loaded_count)
        return True

    def loadWarmStartPerEdgeGuarded(
        self,
        savedOffsets: Mapping[str, Sequence[float]],
    ) -> int:
        """Validate and load each edge independently; invalid/missing edges fall back to uNominal."""
        edge_ok = [False] * self._totalEdges
        loaded_count = 0
        for ed in ALL_EDGES:
            e = ed.index
            vals = savedOffsets.get(ed.name)
            if vals is None or len(vals) != 6:
                continue
            v0 = float(vals[0])
            v1 = float(vals[1])
            v2 = float(vals[2])
            v3 = float(vals[3])
            v4 = float(vals[4])
            v5 = float(vals[5])
            if _is_valid_single_edge_geometry(
                e, v0, v1, v2, v3, v4, v5
            ) and self._isEdgeWithinNominalDev(e, v0, v1, v2, v3, v4, v5):
                edge_ok[e] = True
                loaded_count += 1
        self._applyWarmStartEdges(savedOffsets, edge_ok, loaded_count)
        return loaded_count

    def loadWarmStartDoubleArrays(
        self,
        savedOffsets: Mapping[str, Sequence[float]],
    ) -> int:
        as_lists = {k: [float(x) for x in v] for k, v in savedOffsets.items()}
        return self.loadWarmStartPerEdgeGuarded(as_lists)

    def exportOffsetsMap(self) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for ed in ALL_EDGES:
            if self.isEdgeActive(ed.index):
                out[ed.name] = list(self._uHat[ed.index])
        return out

    def _clearEdgeBoutStats(self, e: int) -> None:
        self._boutPpp[e] = [0.0] * 16
        self._boutPcc[e] = [0.0] * 16
        self._boutBy[e] = [0.0] * 16
        self._boutBxz[e] = [0.0] * 16
        self._boutBjxz[e] = [0.0] * 16

    def _resetEdgeYawAlign(
        self,
        e: int,
        c: float = 1.0,
        s: float = 0.0,
        weight: float = 0.0,
        active: bool = False,
    ) -> None:
        self._coldYawAlignActive[e] = active
        self._edgeCos[e] = c
        self._edgeSin[e] = s
        self._edgeEmaAc[e] = weight * c
        self._edgeEmaAs[e] = weight * s
        self._edgeEmaEpp[e] = weight
        self._edgeEmaEcc[e] = weight

    def _updateColdYawAlign(
        self,
        e: int,
        vp0: float,
        vp1: float,
        vp2: float,
        vc0: float,
        vc1: float,
        vc2: float,
        dt: float,
    ) -> None:
        vp_xz_sq = vp0 * vp0 + vp2 * vp2
        vc_xz_sq = vc0 * vc0 + vc2 * vc2
        if vp_xz_sq < 0.16 or vc_xz_sq < 0.16:
            return
        vp_mag = math.sqrt(vp_xz_sq + vp1 * vp1)
        vc_mag = math.sqrt(vc_xz_sq + vc1 * vc1)
        d_yaw_scale = (
            max(CAUCHY_FLOOR_MPS2, CAUCHY_EDGE_LEN_COEFF * self._edgeCharLen[e])
            + CAUCHY_Y_ALPHA * 0.5 * (vp_mag + vc_mag)
        )
        r_mag = abs(vp_mag - vc_mag) / d_yaw_scale
        if r_mag > 1.5:
            return
        r2 = r_mag * r_mag
        w_yaw = dt / (1.0 + r2 * r2)
        decay = math.exp(-w_yaw * (vp_xz_sq + vc_xz_sq) / 36.0)
        ac = decay * self._edgeEmaAc[e] + w_yaw * (vp0 * vc0 + vp2 * vc2)
        as_ = decay * self._edgeEmaAs[e] + w_yaw * (vp0 * vc2 - vp2 * vc0)
        epp = decay * self._edgeEmaEpp[e] + w_yaw * vp_xz_sq
        ecc = decay * self._edgeEmaEcc[e] + w_yaw * vc_xz_sq
        self._edgeEmaAc[e] = ac
        self._edgeEmaAs[e] = as_
        self._edgeEmaEpp[e] = epp
        self._edgeEmaEcc[e] = ecc
        ema_den = math.sqrt(epp * ecc)
        ema_num = math.hypot(ac, as_)
        if ema_den >= 1.2 and ema_num > 1e-6 and (ema_num / ema_den) >= 0.80:
            raw_cos = ac / ema_num
            raw_sin = as_ / ema_num
            is_zero = (self._edgeCos[e] == 1.0) and (self._edgeSin[e] == 0.0)
            if (not is_zero) or (raw_cos < 0.97815):
                if (not is_zero) and (raw_cos > 0.99452):
                    self._edgeCos[e] = 1.0
                    self._edgeSin[e] = 0.0
                else:
                    self._edgeCos[e] = raw_cos
                    self._edgeSin[e] = raw_sin

    def _resetSlipStateForEdge(self, e: int) -> None:
        self._slipSumY2[e] = 0.0
        self._slipExcS[e] = 0.0
        self._slipBadBouts[e] = 0
        self._slipLastBoutClockS[e] = -1e9
        self._edgeSuspectedSlip[e] = False
        self._clearEdgeBoutStats(e)

    def copyEdgeU(self, edgeIndex: int, dst6: Any) -> None:
        _copy6(self._uHat[edgeIndex], dst6)

    def copyEdgeUForDisturbanceFilter(self, edgeIndex: int, dst6: Any) -> None:
        """Return minimax uMinimax on unexcited cold edges, smoothly blending to uHat."""
        if self._edgeGreen[edgeIndex] or self._edgeWarmTrusted[edgeIndex]:
            _copy6(self._uHat[edgeIndex], dst6)
            return
        if not self.hasCleanReset:
            _copy6(self._uMinimax[edgeIndex], dst6)
            return
        w_eig = _clamp((self._edgeMinEig[edgeIndex] - 2.0) / 8.0, 0.0, 1.0)
        w_dt = _clamp((self._edgeWeightedDt[edgeIndex] - 1.0) / 2.0, 0.0, 1.0)
        alpha = min(w_eig, w_dt)
        if alpha <= 0.0:
            _copy6(self._uMinimax[edgeIndex], dst6)
            return
        if alpha >= 1.0:
            _copy6(self._uHat[edgeIndex], dst6)
            return
        nom = self._uMinimax[edgeIndex]
        hat = self._uHat[edgeIndex]
        oma = 1.0 - alpha
        for i in range(6):
            dst6[i] = oma * nom[i] + alpha * hat[i]

    def copyEdgeUForHeading(self, edgeIndex: int, dst6: Any) -> None:
        """Return uHat for torso/legs/warm-trusted arms, and centerline uHeadingArmHat on cold arms."""
        if (edgeIndex == 6 or edgeIndex == 7) and not self._edgeWarmTrusted[edgeIndex]:
            _copy6(self._uHeadingArmHat[edgeIndex - 6], dst6)
            return
        _copy6(self._uHat[edgeIndex], dst6)

    def _publishHeadingSnapshot(self) -> None:
        with self._headingSnapshotLock:
            for e in range(self._totalEdges):
                src = (
                    self._uHeadingArmHat[e - 6]
                    if ((e == 6 or e == 7) and not self._edgeWarmTrusted[e])
                    else self._uHat[e]
                )
                self._headingEdgesSnap[e][:] = src
            self._uChSnap[:] = self.uChHat

    def copyHeadingSnapshot(self, dstEdges6: Sequence[Any], dstUCh3: Any) -> None:
        """Thread-safe atomic copy of active heading lever edges and CHEST->HEAD vector."""
        with self._headingSnapshotLock:
            edge_count = min(len(dstEdges6), self._totalEdges)
            for e in range(edge_count):
                _copy6(self._headingEdgesSnap[e], dstEdges6[e])
            ch_len = min(len(dstUCh3), 3)
            for i in range(ch_len):
                dstUCh3[i] = self._uChSnap[i]

    def copyEdgePrior(self, edgeIndex: int, dst6: Any) -> None:
        _copy6(self._uPrior[edgeIndex], dst6)

    def isEdgeGreen(self, edgeIndex: int) -> bool:
        return self._edgeGreen[edgeIndex]

    def isEdgeWarmTrusted(self, edgeIndex: int) -> bool:
        return self._edgeWarmTrusted[edgeIndex]

    def isEdgeVerifying(self, edgeIndex: int) -> bool:
        return self._edgeVerifying[edgeIndex]

    def getLastVerifyRelRms(self, edgeIndex: int) -> float:
        return self._lastVerifyRelRms[edgeIndex]

    def getLastVerifyDuM(self, edgeIndex: int) -> float:
        return self._lastVerifyDuM[edgeIndex]

    def getLastVerifyMinEig(self, edgeIndex: int) -> float:
        return self._lastVerifyMinEig[edgeIndex]

    def isEdgeSuspectedSlip(self, edgeIndex: int) -> bool:
        return self._edgeSuspectedSlip[edgeIndex]

    def anyActiveEdgeVerifying(self) -> bool:
        ev = self._edgeVerifying
        if ev[2] or ev[3] or ev[4] or ev[5]:
            return True
        if self.hasWaist:
            if ev[0] or ev[1]:
                return True
        elif ev[8]:
            return True
        if self.hasLeftArm and ev[6]:
            return True
        if self.hasRightArm and ev[7]:
            return True
        return False

    def isEdgeActive(self, e: int) -> bool:
        return _is_edge_active_for_topology(e, self.hasWaist, self.hasLeftArm, self.hasRightArm)

    def isEdgeSolved(self, e: int) -> bool:
        if e == EDGE_HIP_CHEST_DIRECT:
            return True
        return self.isEdgeActive(e)

    def setActiveTopology(self, waist: bool, leftArm: bool, rightArm: bool) -> None:
        self.hasWaist = bool(waist)
        self.hasLeftArm = bool(leftArm)
        self.hasRightArm = bool(rightArm)
        self.lastSnapshot = self._buildSnapshot()

    def activeEdgeCount(self) -> int:
        return (6 if self.hasWaist else 5) + (1 if self.hasLeftArm else 0) + (1 if self.hasRightArm else 0)

    def nGreenEdges(self) -> int:
        eg = self._edgeGreen
        c = (1 if eg[2] else 0) + (1 if eg[3] else 0) + (1 if eg[4] else 0) + (1 if eg[5] else 0)
        if self.hasWaist:
            if eg[0]:
                c += 1
            if eg[1]:
                c += 1
        elif eg[8]:
            c += 1
        if self.hasLeftArm and eg[6]:
            c += 1
        if self.hasRightArm and eg[7]:
            c += 1
        return c

    def isAllGreen(self) -> bool:
        eg = self._edgeGreen
        if not (eg[2] and eg[3] and eg[4] and eg[5]):
            return False
        if self.hasWaist:
            if not (eg[0] and eg[1]):
                return False
        elif not eg[8]:
            return False
        if self.hasLeftArm and not eg[6]:
            return False
        if self.hasRightArm and not eg[7]:
            return False
        return True

    def isTorsoLegAllGreen(self) -> bool:
        eg = self._edgeGreen
        if not (eg[2] and eg[3] and eg[4] and eg[5]):
            return False
        if self.hasWaist:
            return bool(eg[0] and eg[1])
        return bool(eg[8])

    def isLockedGreen(self) -> bool:
        return self._sessionLockedGreen and self.isAllGreen() and not self.anyActiveEdgeVerifying()

    def getExpectedEyeHeightM(self) -> float:
        return _clamp(
            self._boneUpperLegLen
            + self._boneLowerLegLen
            + self._boneHipLen
            + self._boneWaistLen
            + self._boneLCh
            + self._neckLengthM
            + 0.02,
            1.10,
            2.20,
        )

    def getYStandRefForTest(self) -> float:
        return self._yStandRef

    def getEdgeOnlineMinEigForTest(self, edgeIndex: int) -> float:
        return self._edgeOnlineMinEig[edgeIndex]

    def _resetYStandStepCandidate(self) -> None:
        self._yStandStepDwellS = 0.0
        self._yStandStepFrozenS = 0.0
        self._yStandStepSumY = 0.0
        self._yStandStepCount = 0

    def _resetFilterState(self, warmupS: float) -> None:
        self._svfInitialized = False
        self.svfValid = False
        self.svfUsableSlotMask = 0
        self._warmupRemainingS = float(warmupS)
        self.comValid = False
        self._comInitialized = False
        self._comWarmupRemainingS = COM_WARMUP_S
        self._comStaleHoldDtS = 0.0
        self._staleHoldDtS = 0.0
        self._slotStaleHoldDtS = [0.0] * NUM_TRACKERS
        self._slotWarmupRemainingS = [0.0] * NUM_TRACKERS
        self._slotInitialized = [False] * NUM_TRACKERS
        self._slotExcludedFromRigStale = [False] * NUM_TRACKERS
        self._hmdStaleHoldDtS = 0.0
        self._hmdWarmupRemainingS = 0.0
        self._hmdSvfInitialized = False
        self._lastTickNs = 0
        self._hasHmdVelAnchor = False
        self._hmdSpdLatest = 0.0
        self._hmdRotDegSLatest = 0.0
        self._hasPrevHmdOmegaQ = False
        self.hmdInstOmegaDegS = 0.0
        self._resetYStandStepCandidate()
        for i in range(NUM_TRACKERS * 9):
            self.rAdjLatest[i] = 0.0
        self.aComCh[0] = self.aComCh[1] = self.aComCh[2] = 0.0
        self.ahCom[0] = self.ahCom[1] = self.ahCom[2] = 0.0
        for i in range(9):
            self.kComCh[i] = 0.0

    def onYawReset(self, warmupS: float = RESET_WARMUP_S) -> None:
        """Reset SVF4 warmup on yaw reset / playspace discontinuity; preserve lever arms & GREEN."""
        self._resetFilterState(warmupS)
        self._externalHmdOffHead = False
        self._externalE0Disturbed = False
        self._e0DisturbCooldownS = 0.0
        for e in range(self._totalEdges):
            self._resetEdgeYawAlign(e)
            if self._edgeGreen[e] and not self._edgeVerifying[e]:
                self._slipSumY2[e] = 0.0
                self._slipExcS[e] = 0.0
                self._verNextEigCheckS[e] = 0.0
                self._clearEdgeBoutStats(e)

    def onPauseTracking(self) -> None:
        """Pause tracking hook (matches IkHeadingManager pause -> SVF4 warmup reset)."""
        self.onYawReset()

    def onUnpauseTracking(self) -> None:
        """Unpause tracking hook (matches IkHeadingManager unpause -> SVF4 warmup reset)."""
        self.onYawReset()

    def _resolveSlotTracker(self, skeleton: HumanSkeleton, slot: int) -> Optional[Tracker]:
        if slot == 0:
            return skeleton.hipTracker if skeleton.hipTracker is not None else skeleton.waistTracker
        if slot == 1:
            if skeleton.hipTracker is not None and skeleton.waistTracker is not None:
                return skeleton.waistTracker
            return skeleton.hipTracker if skeleton.hipTracker is not None else skeleton.waistTracker
        if slot == 2:
            return skeleton.chestTracker if skeleton.chestTracker is not None else skeleton.upperChestTracker
        if slot == 3:
            return skeleton.leftUpperLegTracker
        if slot == 4:
            return skeleton.rightUpperLegTracker
        if slot == 5:
            return skeleton.leftLowerLegTracker
        if slot == 6:
            return skeleton.rightLowerLegTracker
        if slot == 7:
            return skeleton.leftUpperArmTracker
        if slot == 8:
            return skeleton.rightUpperArmTracker
        return None

    def captureSlotMountRotFix(self, slot: int, tr: Tracker) -> None:
        """Snapshot effective right-side bone transform P = (mountRotFix * tposeDownFix).unit()."""
        rh = tr.resetsHandler
        qm = rh.mountRotFix
        qt = rh.tposeDownFix
        mx = float(qm.x)
        my = float(qm.y)
        mz = float(qm.z)
        mw = float(qm.w)
        tx = float(qt.x)
        ty = float(qt.y)
        tz = float(qt.z)
        tw = float(qt.w)
        qx = mw * tx + mx * tw + my * tz - mz * ty
        qy = mw * ty - mx * tz + my * tw + mz * tx
        qz = mw * tz + mx * ty - my * tx + mz * tw
        qw = mw * tw - mx * tx - my * ty - mz * tz
        n2 = qx * qx + qy * qy + qz * qz + qw * qw
        if (not math.isfinite(n2)) or n2 < 1e-12:
            qx = 0.0
            qy = 0.0
            qz = 0.0
            qw = 1.0
        else:
            inv = 1.0 / math.sqrt(n2)
            qx *= inv
            qy *= inv
            qz *= inv
            qw *= inv
            if qw < 0.0:
                qx = -qx
                qy = -qy
                qz = -qz
                qw = -qw
        off = slot * 4
        self._lastMountRotFixQ4[off + 0] = qx
        self._lastMountRotFixQ4[off + 1] = qy
        self._lastMountRotFixQ4[off + 2] = qz
        self._lastMountRotFixQ4[off + 3] = qw
        self._hasLastMountRotFix[slot] = True

    def captureCurrentMountRotFix(self, skeleton: HumanSkeleton) -> None:
        """Snapshot every connected tracker's effective mountRotFix * tposeDownFix."""
        for k in range(NUM_TRACKERS):
            tr = self._resolveSlotTracker(skeleton, k)
            if tr is not None:
                self.captureSlotMountRotFix(k, tr)
            else:
                self._hasLastMountRotFix[k] = False
                off = k * 4
                self._lastMountRotFixQ4[off + 0] = 0.0
                self._lastMountRotFixQ4[off + 1] = 0.0
                self._lastMountRotFixQ4[off + 2] = 0.0
                self._lastMountRotFixQ4[off + 3] = 1.0

    @staticmethod
    def _rotateVec3InPlace(
        mat9: list[float],
        matOff: int,
        vec: list[float],
        vecOff: int,
    ) -> None:
        x = vec[vecOff + 0]
        y = vec[vecOff + 1]
        z = vec[vecOff + 2]
        vec[vecOff + 0] = mat9[matOff + 0] * x + mat9[matOff + 1] * y + mat9[matOff + 2] * z
        vec[vecOff + 1] = mat9[matOff + 3] * x + mat9[matOff + 4] * y + mat9[matOff + 5] * z
        vec[vecOff + 2] = mat9[matOff + 6] * x + mat9[matOff + 7] * y + mat9[matOff + 8] * z

    def computeMountRotFixDeltas(self, skeleton: HumanSkeleton) -> None:
        """Compute exact rigid-body transport dM = P_new.inv() * P_old for every slot."""
        for k in range(NUM_TRACKERS):
            self._mountDeltaDeg[k] = 0.0
            self._mountDeltaValid[k] = False
        for k in range(NUM_TRACKERS):
            if not self._hasLastMountRotFix[k]:
                continue
            tr = self._resolveSlotTracker(skeleton, k)
            if tr is None:
                continue
            rh = tr.resetsHandler
            qm = rh.mountRotFix
            qt = rh.tposeDownFix
            mx = float(qm.x)
            my = float(qm.y)
            mz = float(qm.z)
            mw = float(qm.w)
            tx = float(qt.x)
            ty = float(qt.y)
            tz = float(qt.z)
            tw = float(qt.w)
            nx = mw * tx + mx * tw + my * tz - mz * ty
            ny = mw * ty - mx * tz + my * tw + mz * tx
            nz = mw * tz + mx * ty - my * tx + mz * tw
            nw = mw * tw - mx * tx - my * ty - mz * tz
            nn2 = nx * nx + ny * ny + nz * nz + nw * nw
            if (not math.isfinite(nn2)) or nn2 < 1e-12:
                nx = 0.0
                ny = 0.0
                nz = 0.0
                nw = 1.0
            else:
                inv = 1.0 / math.sqrt(nn2)
                nx *= inv
                ny *= inv
                nz *= inv
                nw *= inv
            q_off = k * 4
            ox = self._lastMountRotFixQ4[q_off + 0]
            oy = self._lastMountRotFixQ4[q_off + 1]
            oz = self._lastMountRotFixQ4[q_off + 2]
            ow = self._lastMountRotFixQ4[q_off + 3]
            # P_new * u_new == P_old * u_old => dM = qNew.inv() * qOld, u_new = R(dM) * u_old
            ix = -nx
            iy = -ny
            iz = -nz
            iw = nw
            dx = iw * ox + ix * ow + iy * oz - iz * oy
            dy = iw * oy - ix * oz + iy * ow + iz * ox
            dz = iw * oz + ix * oy - iy * ox + iz * ow
            dw = iw * ow - ix * ox - iy * oy - iz * oz
            dn = math.sqrt(dx * dx + dy * dy + dz * dz + dw * dw)
            if dn > 1e-12:
                inv_d = 1.0 / dn
                dx *= inv_d
                dy *= inv_d
                dz *= inv_d
                dw *= inv_d
            else:
                dx = 0.0
                dy = 0.0
                dz = 0.0
                dw = 1.0
            if dw < 0.0:
                dx = -dx
                dy = -dy
                dz = -dz
                dw = -dw
            sin_half = math.sqrt(dx * dx + dy * dy + dz * dz)
            self._mountDeltaDeg[k] = 2.0 * math.atan2(sin_half, dw) * _RAD_TO_DEG
            self._mountDeltaValid[k] = True
            m_off = k * 9
            xx = dx * dx
            yy = dy * dy
            zz = dz * dz
            xy = dx * dy
            xz = dx * dz
            yz = dy * dz
            xw = dx * dw
            yw = dy * dw
            zw = dz * dw
            m = self._mountDeltaMat9
            m[m_off + 0] = 1.0 - 2.0 * (yy + zz)
            m[m_off + 1] = 2.0 * (xy - zw)
            m[m_off + 2] = 2.0 * (xz + yw)
            m[m_off + 3] = 2.0 * (xy + zw)
            m[m_off + 4] = 1.0 - 2.0 * (xx + zz)
            m[m_off + 5] = 2.0 * (yz - xw)
            m[m_off + 6] = 2.0 * (xz - yw)
            m[m_off + 7] = 2.0 * (yz + xw)
            m[m_off + 8] = 1.0 - 2.0 * (xx + yy)

    def onMountingOrFullReset(self, skeleton: Optional[HumanSkeleton] = None) -> None:
        """Handle Mounting or Full reset with exact mountRotFix*tposeDownFix uHat transport and verification."""
        had_clean_reset = self.hasCleanReset
        self.hasCleanReset = True
        self.currentMountEpoch += 1
        self._lastAppliedBgSeq = -1
        self._bgHasCachedRes = False
        self._bgCachedMountEpoch = -1
        self._bgLastSlipClean = [False] * self._totalEdges
        self._bgLastHasRhs = [False] * self._totalEdges
        self._bgLastMinEig = [0.0] * self._totalEdges
        self._bgHasPrevU = [False] * self._totalEdges
        self._resetFilterState(RESET_WARMUP_S)
        self._externalHmdOffHead = False
        self._externalE0Disturbed = False
        self._e0DisturbCooldownS = 0.0
        self._auxE8PostLockRemainingS = AUX_E8_POST_LOCK_GRACE_S
        self._histCount = 0
        self._histWrite = 0
        self._sessionLockedGreen = False
        self._persistedAllGreen = False
        self._loggedPersistReject = False

        if skeleton is not None:
            self.setNominalPriorsFromSkeleton(skeleton, self._lastUseAnatColdPriors)
            self.computeMountRotFixDeltas(skeleton)
        else:
            self._mountDeltaDeg = [0.0] * NUM_TRACKERS
            self._mountDeltaValid = [False] * NUM_TRACKERS

        tmp6 = [0.0] * 6
        any_trusted = False
        for e in range(self._totalEdges):
            trusted = self._edgeWarmTrusted[e] or (
                had_clean_reset
                and self._edgeGreen[e]
                and self._edgeOnlineMinEig[e] >= self._greenMinEigThresh(e)
            )
            p_slot = ALL_EDGES[e].parent
            c_slot = ALL_EDGES[e].child
            dp_deg = self._mountDeltaDeg[p_slot] if self._mountDeltaValid[p_slot] else 0.0
            dc_deg = self._mountDeltaDeg[c_slot] if self._mountDeltaValid[c_slot] else 0.0
            max_mount_deg = max(dp_deg, dc_deg)
            if trusted and max_mount_deg > MOUNT_ROT_APPLY_MIN_DEG:
                if max_mount_deg > MOUNT_ROT_INVALIDATE_DEG:
                    trusted = False
                    self._edgeWarmTrusted[e] = False
                else:
                    tmp6[:] = self._uHat[e]
                    if dp_deg > MOUNT_ROT_APPLY_MIN_DEG:
                        self._rotateVec3InPlace(self._mountDeltaMat9, p_slot * 9, tmp6, 0)
                    if dc_deg > MOUNT_ROT_APPLY_MIN_DEG:
                        self._rotateVec3InPlace(self._mountDeltaMat9, c_slot * 9, tmp6, 3)
                    if _is_valid_single_edge_geometry(
                        e, tmp6[0], tmp6[1], tmp6[2], tmp6[3], tmp6[4], tmp6[5]
                    ) and self._isEdgeWithinNominalDev(
                        e, tmp6[0], tmp6[1], tmp6[2], tmp6[3], tmp6[4], tmp6[5]
                    ):
                        self._uHat[e][:] = tmp6
                        if e == 6 or e == 7:
                            a_idx = e - 6
                            if self._edgeWarmTrusted[e]:
                                self._uHeadingArmOnlineHat[a_idx][:] = self._uHat[e]
                                self._uHeadingArmHat[a_idx][:] = self._uHat[e]
                            else:
                                tmp6[:] = self._uHeadingArmHat[a_idx]
                                if dp_deg > MOUNT_ROT_APPLY_MIN_DEG:
                                    self._rotateVec3InPlace(self._mountDeltaMat9, p_slot * 9, tmp6, 0)
                                if dc_deg > MOUNT_ROT_APPLY_MIN_DEG:
                                    self._rotateVec3InPlace(self._mountDeltaMat9, c_slot * 9, tmp6, 3)
                                if _is_valid_single_edge_geometry(
                                    e, tmp6[0], tmp6[1], tmp6[2], tmp6[3], tmp6[4], tmp6[5]
                                ) and self._isEdgeWithinNominalDev(
                                    e, tmp6[0], tmp6[1], tmp6[2], tmp6[3], tmp6[4], tmp6[5]
                                ):
                                    self._uHeadingArmOnlineHat[a_idx][:] = tmp6
                                    self._uHeadingArmHat[a_idx][:] = tmp6
                                else:
                                    self._uHeadingArmOnlineHat[a_idx][:] = self._uMinimax[e]
                                    self._uHeadingArmHat[a_idx][:] = self._uMinimax[e]
                    else:
                        trusted = False
                        self._edgeWarmTrusted[e] = False

            self._gram[e] = [0.0] * 36
            self._rhs[e] = [0.0] * 6
            self._edgeWeightedDt[e] = 0.0
            # Unconditional E6/E7 arm Gram clear on mounting/full reset
            if e == 6 or e == 7:
                a_idx = e - 6
                self._armGram[a_idx] = [0.0] * 36
                self._armRhs[a_idx] = [0.0] * 6
                self._armWeightedDt[a_idx] = 0.0
            self._verSumY2[e] = 0.0
            self._verExcS[e] = 0.0
            self._verNextEigCheckS[e] = 0.0
            self._lastVerifyRelRms[e] = math.nan
            self._lastVerifyDuM[e] = math.nan
            self._lastVerifyMinEig[e] = math.nan
            self._edgeVerifiedLock[e] = False
            self._resetSlipStateForEdge(e)
            self._resetEdgeYawAlign(e)
            if trusted:
                if self.isEdgeActive(e):
                    any_trusted = True
                self._uPrior[e][:] = self._uHat[e]
                self._uOnlineHat[e][:] = self._uHat[e]
                self._edgeLambda[e] = WARM_LAMBDA
                self._edgeGreen[e] = True
                self._edgeVerifying[e] = True
                eig_req = self._greenMinEigThresh(e)
                if self._edgeOnlineMinEig[e] < eig_req:
                    self._edgeOnlineMinEig[e] = eig_req
                self._edgeMinEig[e] = self._edgeOnlineMinEig[e]
                self._edgeStabCm[e] = 0.0
            else:
                self._edgeLambda[e] = COLD_LAMBDA
                self._edgeGreen[e] = False
                self._edgeVerifying[e] = False
                self._edgeOnlineMinEig[e] = 0.0
                self._edgeMinEig[e] = 0.0
                self._edgeStabCm[e] = 999.0
                nom = self._uNominal[e]
                self._uPrior[e][:] = nom
                self._uOnlineHat[e][:] = nom
                self._uHat[e][:] = nom
                if e == 6 or e == 7:
                    a_idx = e - 6
                    mm = self._uMinimax[e]
                    self._uHeadingArmOnlineHat[a_idx][:] = mm
                    self._uHeadingArmHat[a_idx][:] = mm

        ch_mount_deg = self._mountDeltaDeg[2] if self._mountDeltaValid[2] else 0.0
        if any_trusted:
            if ch_mount_deg > MOUNT_ROT_APPLY_MIN_DEG:
                self._gramCh = [0.0] * 9
                self._rhsCh = [0.0, 0.0, 0.0]
                if ch_mount_deg <= MOUNT_ROT_INVALIDATE_DEG:
                    tmp3 = list(self.uChHat)
                    self._rotateVec3InPlace(self._mountDeltaMat9, 2 * 9, tmp3, 0)
                    ch_norm = math.sqrt(tmp3[0] * tmp3[0] + tmp3[1] * tmp3[1] + tmp3[2] * tmp3[2])
                    if math.isfinite(ch_norm) and ch_norm <= MAX_LEVER_M and tmp3[1] >= 0.05:
                        self.uChHat[:] = tmp3
                    else:
                        self.uChHat[:] = self._uChPrior
                else:
                    self.uChHat[:] = self._uChPrior
            else:
                for i in range(9):
                    self._gramCh[i] *= 0.25
                for i in range(3):
                    self._rhsCh[i] *= 0.25
            self._nextSolveAtS = self._elapsedS + 1.0
        else:
            self.tAccumS = 0.0
            self.nUpdates = 0
            self._elapsedS = 0.0
            self._nextSolveAtS = 1.0
            self._gramCh = [0.0] * 9
            self._rhsCh = [0.0, 0.0, 0.0]
            self._lambdaPrior = COLD_LAMBDA
            self.uChHat[:] = self._uChPrior

        if skeleton is not None:
            self.captureCurrentMountRotFix(skeleton)
        self._publishHeadingSnapshot()
        self.lastSnapshot = self._buildSnapshot()

    def onFullReset(self, skeleton: Optional[HumanSkeleton] = None) -> None:
        """Alias delegating full reset to onMountingOrFullReset."""
        self.onMountingOrFullReset(skeleton)

    def onMountingReset(self, skeleton: Optional[HumanSkeleton] = None) -> None:
        """Alias delegating mounting reset to onMountingOrFullReset."""
        self.onMountingOrFullReset(skeleton)

    def resetCold(self, skeleton: Optional[HumanSkeleton] = None) -> None:
        """Full cold reset ('I moved my straps')."""
        self._resetFilterState(RESET_WARMUP_S)
        self._auxE8PostLockRemainingS = AUX_E8_POST_LOCK_GRACE_S
        self._yStandRef = 0.0
        self._yStandRefSamples = 0
        self._resetYStandStepCandidate()
        self._externalHmdOffHead = False
        self._externalE0Disturbed = False
        self._e0DisturbCooldownS = 0.0
        self.warmStarted = False
        self._lambdaPrior = COLD_LAMBDA
        self.tAccumS = 0.0
        self.nUpdates = 0
        self._elapsedS = 0.0
        self._nextSolveAtS = 1.0
        self._histCount = 0
        self._histWrite = 0
        self._sessionLockedGreen = False
        self._persistedAllGreen = False
        self._loggedPersistReject = False
        self._bgHasCachedRes = False
        self._bgCachedMountEpoch = -1
        self._bgLastSlipClean = [False] * self._totalEdges
        self._bgLastHasRhs = [False] * self._totalEdges
        self._bgLastMinEig = [0.0] * self._totalEdges
        self._bgHasPrevU = [False] * self._totalEdges
        if self._lastAppliedBgSeq >= 0:
            self._minAllowedBgSeq = max(self._minAllowedBgSeq, self._lastAppliedBgSeq + 1)
        self._quietDt = [0.0] * NUM_TRACKERS
        for t in range(NUM_TRACKERS):
            self._quietKtk[t] = [0.0] * 9
        for e in range(self._totalEdges):
            self._gram[e] = [0.0] * 36
            self._rhs[e] = [0.0] * 6
            self._edgeWeightedDt[e] = 0.0
            self._edgeLambda[e] = COLD_LAMBDA
            self._edgeGreen[e] = False
            self._edgeVerifying[e] = False
            self._edgeVerifiedLock[e] = False
            self._edgeWarmTrusted[e] = False
            self._verSumY2[e] = 0.0
            self._verExcS[e] = 0.0
            self._verNextEigCheckS[e] = 0.0
            self._lastVerifyRelRms[e] = math.nan
            self._lastVerifyDuM[e] = math.nan
            self._lastVerifyMinEig[e] = math.nan
            self._edgeOnlineMinEig[e] = 0.0
            self._edgeMinEig[e] = 0.0
            self._edgeStabCm[e] = 999.0
            self._resetSlipStateForEdge(e)
            self._resetEdgeYawAlign(e)
        for a_idx in range(2):
            self._armGram[a_idx] = [0.0] * 36
            self._armRhs[a_idx] = [0.0] * 6
            self._armWeightedDt[a_idx] = 0.0
        self._gramCh = [0.0] * 9
        self._rhsCh = [0.0, 0.0, 0.0]
        if skeleton is not None:
            self.setNominalPriorsFromSkeleton(skeleton, self._lastUseAnatColdPriors)
            self.captureCurrentMountRotFix(skeleton)
        else:
            for e in range(self._totalEdges):
                nom = self._uNominal[e]
                self._uPrior[e][:] = nom
                self._uOnlineHat[e][:] = nom
                self._uHat[e][:] = nom
            self._uHeadingArmOnlineHat[0][:] = self._uMinimax[6]
            self._uHeadingArmOnlineHat[1][:] = self._uMinimax[7]
            self._uHeadingArmHat[0][:] = self._uMinimax[6]
            self._uHeadingArmHat[1][:] = self._uMinimax[7]
            self.uChHat[:] = self._uChPrior
        self._publishHeadingSnapshot()
        self.lastSnapshot = self._buildSnapshot()

    def resetEdgesTouchingSlot(self, slot: int) -> None:
        """Reset only SVF4 filter state, quiet BCLS floor, and learned edge state touching slot."""
        if slot < 0 or slot >= NUM_TRACKERS:
            return
        self._slotInitialized[slot] = False
        self._slotStaleHoldDtS[slot] = 0.0
        self._slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
        self.svfUsableSlotMask &= ~(1 << slot)
        a_off = slot * 3
        self.aF[a_off + 0] = 0.0
        self.aF[a_off + 1] = 0.0
        self.aF[a_off + 2] = 0.0
        k_off = slot * 9
        for m in range(9):
            self.kF[k_off + m] = 0.0
        self._quietDt[slot] = 0.0
        self._quietKtk[slot] = [0.0] * 9
        for ed in ALL_EDGES:
            if ed.parent != slot and ed.child != slot:
                continue
            e = ed.index
            self._gram[e] = [0.0] * 36
            self._rhs[e] = [0.0] * 6
            self._edgeWeightedDt[e] = 0.0
            if e == 6 or e == 7:
                a_idx = e - 6
                self._armGram[a_idx] = [0.0] * 36
                self._armRhs[a_idx] = [0.0] * 6
                self._armWeightedDt[a_idx] = 0.0
                self._uHeadingArmOnlineHat[a_idx][:] = self._uMinimax[e]
                self._uHeadingArmHat[a_idx][:] = self._uMinimax[e]
            self._edgeLambda[e] = COLD_LAMBDA
            self._edgeGreen[e] = False
            self._edgeVerifying[e] = False
            self._edgeVerifiedLock[e] = False
            self._edgeWarmTrusted[e] = False
            self._verSumY2[e] = 0.0
            self._verExcS[e] = 0.0
            self._verNextEigCheckS[e] = 0.0
            self._lastVerifyRelRms[e] = math.nan
            self._lastVerifyDuM[e] = math.nan
            self._lastVerifyMinEig[e] = math.nan
            self._edgeOnlineMinEig[e] = 0.0
            self._edgeMinEig[e] = 0.0
            self._edgeStabCm[e] = 999.0
            self._bgLastSlipClean[e] = False
            self._bgLastHasRhs[e] = False
            self._bgLastMinEig[e] = 0.0
            self._bgHasPrevU[e] = False
            self._resetSlipStateForEdge(e)
            self._resetEdgeYawAlign(e)
            nom = self._uNominal[e]
            self._uPrior[e][:] = nom
            self._uOnlineHat[e][:] = nom
            self._uHat[e][:] = nom
        if slot == 2:
            self._gramCh = [0.0] * 9
            self._rhsCh = [0.0, 0.0, 0.0]
            self.uChHat[:] = self._uChPrior
            self._comInitialized = False
            self.comValid = False
            self._comStaleHoldDtS = 0.0
            self._comWarmupRemainingS = COM_WARMUP_S
            self.aComCh[0] = self.aComCh[1] = self.aComCh[2] = 0.0
            self.ahCom[0] = self.ahCom[1] = self.ahCom[2] = 0.0
            for i in range(9):
                self.kComCh[i] = 0.0
        self._sessionLockedGreen = False
        self._persistedAllGreen = False
        self._publishHeadingSnapshot()
        self.lastSnapshot = self._buildSnapshot()

    def bumpMountEpochForPolarityFix(self) -> None:
        """Advance currentMountEpoch when an accel polarity fix splits the BgRef window."""
        self.currentMountEpoch += 1
        self._lastAppliedBgSeq = -1
        self._bgHasCachedRes = False
        self._bgCachedMountEpoch = -1


    def updateFromSkeleton(
        self,
        skeleton: HumanSkeleton,
        nowNs: Optional[int] = None,
    ) -> bool:
        """Live tick called from ``HumanSkeleton.updatePose()`` (6, 7, or 9 physical IMUs)."""
        if skeleton.getPauseTracking():
            return False
        pelvis = skeleton.hipTracker if skeleton.hipTracker is not None else skeleton.waistTracker
        if pelvis is None:
            return False
        waist = skeleton.waistTracker
        chest = (
            skeleton.chestTracker
            if skeleton.chestTracker is not None
            else skeleton.upperChestTracker
        )
        if chest is None:
            return False
        l_th = skeleton.leftUpperLegTracker
        r_th = skeleton.rightUpperLegTracker
        l_sh = skeleton.leftLowerLegTracker
        r_sh = skeleton.rightLowerLegTracker
        if l_th is None or r_th is None or l_sh is None or r_sh is None:
            return False
        l_ua = skeleton.leftUpperArmTracker
        r_ua = skeleton.rightUpperArmTracker
        head = skeleton.headTracker

        has_separate_waist = (skeleton.hipTracker is not None) and (waist is not None)
        l_ua_ready = (l_ua is not None) and (not l_ua.needReset) and l_ua.status.sendData
        r_ua_ready = (r_ua is not None) and (not r_ua.needReset) and r_ua.status.sendData
        self.hasWaist = has_separate_waist
        self.hasLeftArm = l_ua_ready
        self.hasRightArm = r_ua_ready

        if (
            (not self.hasCleanReset)
            or (pelvis.status.sendData and pelvis.needReset)
            or (has_separate_waist and waist is not None and waist.status.sendData and waist.needReset)
            or (chest.status.sendData and chest.needReset)
            or (l_th.status.sendData and l_th.needReset)
            or (r_th.status.sendData and r_th.needReset)
            or (l_sh.status.sendData and l_sh.needReset)
            or (r_sh.status.sendData and r_sh.needReset)
        ):
            return False

        t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        if self._lastTickNs == 0:
            self._lastTickNs = t_ns
            dt = 0.0
        else:
            dt = (t_ns - self._lastTickNs) * 1e-9
            self._lastTickNs = t_ns

        self._packTracker(0, pelvis, t_ns)
        self._packTracker(1, waist if (has_separate_waist and waist is not None) else pelvis, t_ns)
        self._packTracker(2, chest, t_ns)
        self._packTracker(3, l_th, t_ns)
        self._packTracker(4, r_th, t_ns)
        self._packTracker(5, l_sh, t_ns)
        self._packTracker(6, r_sh, t_ns)
        if l_ua_ready and l_ua is not None:
            self._packTracker(7, l_ua, t_ns)
        else:
            self._packAbsentTracker(7)
        if r_ua_ready and r_ua is not None:
            self._packTracker(8, r_ua, t_ns)
        else:
            self._packAbsentTracker(8)

        self._hmdMaxAgeMs = head.hardPacketAgeMs() if head is not None else MAX_AGE_MS
        has_pos_hmd = (
            head is not None
            and head.status.sendData
            and head.hasPosition
            and head.hasRotation
        )
        if has_pos_hmd and head is not None:
            ldt = head.lastDataTickNs
            hmd_age_ms = max(0.0, (t_ns - ldt) * 1e-6) if ldt > 0 else 0.0
        else:
            hmd_age_ms = 1e9

        has_q_hmd = False
        qh_x = 0.0
        qh_y = 0.0
        qh_z = 0.0
        qh_w = 1.0
        has_invalid_input = False
        if head is not None:
            ph = head.position
            qh = head.getRotation()
            ph_valid = _is_finite_vec3(ph)
            qh_valid = _is_finite_nonzero_quat(qh)
            if qh_valid:
                has_q_hmd = True
                qh_x = float(qh.x)
                qh_y = float(qh.y)
                qh_z = float(qh.z)
                qh_w = float(qh.w)
            if has_pos_hmd:
                if (not ph_valid) or (not qh_valid):
                    hmd_age_ms = 1e9
                    has_invalid_input = True
                else:
                    self.pHmdLatest[0] = float(ph.x)
                    self.pHmdLatest[1] = float(ph.y)
                    self.pHmdLatest[2] = float(ph.z)
            else:
                if (not ph_valid) or (not qh_valid):
                    has_invalid_input = True
                else:
                    self.pHmdLatest[0] = float(ph.x)
                    self.pHmdLatest[1] = float(ph.y)
                    self.pHmdLatest[2] = float(ph.z)
        else:
            self.pHmdLatest[0] = 0.0
            self.pHmdLatest[1] = 0.0
            self.pHmdLatest[2] = 0.0

        ik_mgr = getattr(skeleton, "ikHeadingManager", None)
        if ik_mgr is not None:
            auto_h = getattr(ik_mgr, "autoHeading", None)
            self._externalHmdOffHead = (
                bool(auto_h.isHmdOffHeadLatest()) if auto_h is not None else False
            )
            hd = getattr(ik_mgr, "highDisturbanceFilter", None)
            if hd is not None:
                self._externalE0Disturbed = bool(
                    hd.enabled
                    and (not hd.pausedForCalibration)
                    and (
                        hd.isSlotDisturbed(0)
                        or hd.isSlotDisturbed(1)
                        or hd.getSlotWeight(0) < 0.95
                        or hd.getSlotWeight(1) < 0.95
                        or hd.getLyingProb() >= 0.15
                    )
                )
            else:
                self._externalE0Disturbed = False
        else:
            self._externalHmdOffHead = False
            self._externalE0Disturbed = False

        return self.stepPacked(
            dt=dt,
            agesMs=self._ageScratch,
            enforceLiveGuard=True,
            hasQHmd=has_q_hmd,
            qhX=qh_x,
            qhY=qh_y,
            qhZ=qh_z,
            qhW=qh_w,
            hmdAgeMs=hmd_age_ms,
            hasPositionalHmd=has_pos_hmd,
            hasInvalidInput=has_invalid_input,
            inputsPrevalidated=not has_invalid_input,
        )

    def _packAbsentTracker(self, idx: int) -> None:
        base = idx * CHANNELS_PER_TRACKER
        xn = self._xNow
        r_lat = self.rAdjLatest
        r_off = idx * 9
        xn[base + 0] = 0.0
        xn[base + 1] = 0.0
        xn[base + 2] = 0.0
        for i in range(9):
            v = 1.0 if (i == 0 or i == 4 or i == 8) else 0.0
            xn[base + 3 + i] = v
            r_lat[r_off + i] = v
        self._slotMaxAgeMs[idx] = MAX_AGE_MS
        self._slotExcludedFromRigStale[idx] = True
        self._ageScratch[idx] = 0.0

    def _packTracker(self, idx: int, tracker: Tracker, nowNs: int) -> None:
        off = idx * 9
        r_lat = self.rAdjLatest
        max_age = float(tracker.hardPacketAgeMs())
        self._slotMaxAgeMs[idx] = max_age
        if not tracker.status.sendData:
            self._slotExcludedFromRigStale[idx] = True
            for i in range(off, off + 9):
                r_lat[i] = 0.0
            self._ageScratch[idx] = 1e9
            return
        excluded = (not tracker.isPhysicalImuWithAccelFlag) or (not tracker.accelPolarityTrusted)
        self._slotExcludedFromRigStale[idx] = excluded
        if not self._hasLastMountRotFix[idx]:
            self.captureSlotMountRotFix(idx, tracker)
        q = tracker.getPhysicsRotation()
        if not _is_finite_nonzero_quat(q):
            for i in range(off, off + 9):
                r_lat[i] = 0.0
            self._ageScratch[idx] = 1e9
            return
        ldt = tracker.lastDataTickNs
        age_ms = max(0.0, (nowNs - ldt) * 1e-6) if ldt > 0 else 0.0
        if excluded:
            if age_ms <= max_age:
                _quat_to_mat3_into(q.x, q.y, q.z, q.w, r_lat, off)
            else:
                for i in range(off, off + 9):
                    r_lat[i] = 0.0
            self._ageScratch[idx] = 1e9
            return
        a_w = tracker.resetsHandler.getWorldAdjustedAccel(tracker.getAcceleration())
        if not _is_finite_vec3(a_w):
            for i in range(off, off + 9):
                r_lat[i] = 0.0
            self._ageScratch[idx] = 1e9
            return
        self._ageScratch[idx] = age_ms
        if not (age_ms <= max_age):
            for i in range(off, off + 9):
                r_lat[i] = 0.0
            return
        base = idx * CHANNELS_PER_TRACKER
        xn = self._xNow
        xn[base + 0] = float(a_w.x)
        xn[base + 1] = float(a_w.y)
        xn[base + 2] = float(a_w.z)
        _quat_to_mat3_into(q.x, q.y, q.z, q.w, xn, base + 3)
        r_lat[off : off + 9] = xn[base + 3 : base + 12].tolist()

    def stepDirect(
        self,
        dt: float,
        aWorld9x3: Sequence[float] | np.ndarray,
        rAdj9x9: Sequence[float] | np.ndarray,
        pHmd3: Optional[Sequence[float] | np.ndarray] = None,
        ageMs9: Optional[Sequence[float] | np.ndarray] = None,
    ) -> bool:
        """Deterministic offline/test tick taking aWorld(27), rAdj(81), optional pHmd(3) and ages(9)."""
        a_flat = aWorld9x3.ravel() if isinstance(aWorld9x3, np.ndarray) and aWorld9x3.ndim > 1 else aWorld9x3
        r_flat = rAdj9x9.ravel() if isinstance(rAdj9x9, np.ndarray) and rAdj9x9.ndim > 1 else rAdj9x9
        for k in range(NUM_TRACKERS):
            self._slotMaxAgeMs[k] = MAX_AGE_MS
            self._slotExcludedFromRigStale[k] = False
        self._hmdMaxAgeMs = MAX_AGE_MS
        self._externalHmdOffHead = False
        self._externalE0Disturbed = False
        has_invalid = False
        if pHmd3 is not None and not (
            math.isfinite(float(pHmd3[0]))
            and math.isfinite(float(pHmd3[1]))
            and math.isfinite(float(pHmd3[2]))
        ):
            has_invalid = True
        if not has_invalid:
            for i in range(NUM_TRACKERS * 3):
                if not math.isfinite(float(a_flat[i])):
                    has_invalid = True
                    break
        if not has_invalid:
            for i in range(NUM_TRACKERS * 9):
                if not math.isfinite(float(r_flat[i])):
                    has_invalid = True
                    break
        if has_invalid:
            for i in range(NUM_TRACKERS * 9):
                self.rAdjLatest[i] = 0.0
            return self.stepPacked(
                dt=float(dt),
                agesMs=self._ageScratch,
                enforceLiveGuard=False,
                hasQHmd=False,
                qhX=0.0,
                qhY=0.0,
                qhZ=0.0,
                qhW=1.0,
                hmdAgeMs=0.0,
                hasPositionalHmd=False,
                hasInvalidInput=True,
            )

        xn = self._xNow
        r_lat = self.rAdjLatest
        ages = self._ageScratch
        for i in range(NUM_TRACKERS):
            base = i * CHANNELS_PER_TRACKER
            a_off = i * 3
            r_off = i * 9
            xn[base + 0] = float(a_flat[a_off + 0])
            xn[base + 1] = float(a_flat[a_off + 1])
            xn[base + 2] = float(a_flat[a_off + 2])
            for m in range(9):
                xn[base + 3 + m] = float(r_flat[r_off + m])
            age_ms = float(ageMs9[i]) if ageMs9 is not None else 0.0
            ages[i] = age_ms
            if not (age_ms <= MAX_AGE_MS):
                for m in range(9):
                    r_lat[r_off + m] = 0.0
            else:
                for m in range(9):
                    r_lat[r_off + m] = float(xn[base + 3 + m])

        if pHmd3 is not None:
            self.pHmdLatest[0] = float(pHmd3[0])
            self.pHmdLatest[1] = float(pHmd3[1])
            self.pHmdLatest[2] = float(pHmd3[2])
        else:
            self.pHmdLatest[0] = 0.0
            self.pHmdLatest[1] = 0.0
            self.pHmdLatest[2] = 0.0

        return self.stepPacked(
            dt=float(dt),
            agesMs=ages,
            enforceLiveGuard=False,
            hasQHmd=False,
            qhX=0.0,
            qhY=0.0,
            qhZ=0.0,
            qhW=1.0,
            hmdAgeMs=0.0,
            hasPositionalHmd=False,
            inputsPrevalidated=True,
        )

    def stepDirectGuarded(
        self,
        dt: float,
        aWorld9x3: Sequence[float] | np.ndarray,
        rAdj9x9: Sequence[float] | np.ndarray,
        pHmd3: Sequence[float] | np.ndarray,
        qHmd: Quaternion,
        hmdAgeMs: float = 0.0,
        ageMs9: Optional[Sequence[float] | np.ndarray] = None,
    ) -> bool:
        """Deterministic offline/test tick with full live upright + active-HMD Gram guard enabled."""
        slot_max = self._slotMaxAgeMs
        slot_excl = self._slotExcludedFromRigStale
        for k in range(NUM_TRACKERS):
            slot_max[k] = MAX_AGE_MS
            slot_excl[k] = False
        self._hmdMaxAgeMs = MAX_AGE_MS
        self._externalHmdOffHead = False
        self._externalE0Disturbed = False

        _isfinite = math.isfinite
        px = float(pHmd3[0])
        py = float(pHmd3[1])
        pz = float(pHmd3[2])
        qx = float(qHmd.x)
        qy = float(qHmd.y)
        qz = float(qHmd.z)
        qw = float(qHmd.w)
        has_invalid = (
            (not (_isfinite(qx) and _isfinite(qy) and _isfinite(qz) and _isfinite(qw)))
            or (qx * qx + qy * qy + qz * qz + qw * qw) <= 1e-24
            or (not (_isfinite(px) and _isfinite(py) and _isfinite(pz)))
        )

        is_np_inputs = isinstance(aWorld9x3, np.ndarray) and isinstance(rAdj9x9, np.ndarray)
        if is_np_inputs:
            a_2d = aWorld9x3.reshape((NUM_TRACKERS, 3))
            r_2d = rAdj9x9.reshape((NUM_TRACKERS, 9))
            if not has_invalid:
                if (not bool(np.isfinite(a_2d).all())) or (not bool(np.isfinite(r_2d).all())):
                    has_invalid = True
        else:
            a_flat = aWorld9x3.ravel() if isinstance(aWorld9x3, np.ndarray) and aWorld9x3.ndim > 1 else aWorld9x3
            r_flat = rAdj9x9.ravel() if isinstance(rAdj9x9, np.ndarray) and rAdj9x9.ndim > 1 else rAdj9x9
            if not has_invalid:
                for i in range(NUM_TRACKERS * 3):
                    if not _isfinite(float(a_flat[i])):
                        has_invalid = True
                        break
            if not has_invalid:
                for i in range(NUM_TRACKERS * 9):
                    if not _isfinite(float(r_flat[i])):
                        has_invalid = True
                        break

        if has_invalid:
            self.rAdjLatest[:] = _ZEROS_81
            return self.stepPacked(
                dt=float(dt),
                agesMs=self._ageScratch,
                enforceLiveGuard=True,
                hasQHmd=False,
                qhX=0.0,
                qhY=0.0,
                qhZ=0.0,
                qhW=1.0,
                hmdAgeMs=1e9,
                hasPositionalHmd=True,
                hasInvalidInput=True,
            )

        xn = self._xNow
        r_lat = self.rAdjLatest
        ages = self._ageScratch
        if is_np_inputs:
            xn_2d = xn.reshape((NUM_TRACKERS, CHANNELS_PER_TRACKER))
            xn_2d[:, 0:3] = a_2d
            xn_2d[:, 3:12] = r_2d
            if ageMs9 is None:
                for i in range(NUM_TRACKERS):
                    ages[i] = 0.0
                r_lat[:] = r_2d.ravel().tolist()
            else:
                ages_list = ageMs9.tolist() if isinstance(ageMs9, np.ndarray) else ageMs9
                all_fresh = True
                for i in range(NUM_TRACKERS):
                    age_ms = float(ages_list[i])
                    ages[i] = age_ms
                    if not (age_ms <= MAX_AGE_MS):
                        all_fresh = False
                r_lat[:] = r_2d.ravel().tolist()
                if not all_fresh:
                    for i in range(NUM_TRACKERS):
                        if not (ages[i] <= MAX_AGE_MS):
                            r_off = i * 9
                            r_lat[r_off : r_off + 9] = _ZEROS_9
        else:
            for i in range(NUM_TRACKERS):
                base = i * CHANNELS_PER_TRACKER
                a_off = i * 3
                r_off = i * 9
                xn[base + 0] = float(a_flat[a_off + 0])
                xn[base + 1] = float(a_flat[a_off + 1])
                xn[base + 2] = float(a_flat[a_off + 2])
                for m in range(9):
                    xn[base + 3 + m] = float(r_flat[r_off + m])
                age_ms = float(ageMs9[i]) if ageMs9 is not None else 0.0
                ages[i] = age_ms
                if not (age_ms <= MAX_AGE_MS):
                    r_lat[r_off : r_off + 9] = _ZEROS_9
                else:
                    r_lat[r_off : r_off + 9] = xn[base + 3 : base + 12].tolist()

        self.pHmdLatest[0] = px
        self.pHmdLatest[1] = py
        self.pHmdLatest[2] = pz
        return self.stepPacked(
            dt=float(dt),
            agesMs=ages,
            enforceLiveGuard=True,
            hasQHmd=True,
            qhX=qx,
            qhY=qy,
            qhZ=qz,
            qhW=qw,
            hmdAgeMs=float(hmdAgeMs),
            hasPositionalHmd=True,
            inputsPrevalidated=True,
        )

    def _setHmdVelAnchor(
        self,
        hasQ: bool,
        qx: float,
        qy: float,
        qz: float,
        qw: float,
    ) -> None:
        self._hmdVelAnchorPos[0] = self.pHmdLatest[0]
        self._hmdVelAnchorPos[1] = self.pHmdLatest[1]
        self._hmdVelAnchorPos[2] = self.pHmdLatest[2]
        if hasQ:
            n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            inv = (1.0 / n) if n > 1e-8 else 1.0
            self._hmdVelAnchorQ[0] = qx * inv
            self._hmdVelAnchorQ[1] = qy * inv
            self._hmdVelAnchorQ[2] = qz * inv
            self._hmdVelAnchorQ[3] = qw * inv
        else:
            self._hmdVelAnchorQ[0] = 0.0
            self._hmdVelAnchorQ[1] = 0.0
            self._hmdVelAnchorQ[2] = 0.0
            self._hmdVelAnchorQ[3] = 1.0
        self._hmdVelAnchorClockS = self._elapsedS
        self._hasHmdVelAnchor = True

    def _evaluateSlotAndHmdFreshness(
        self,
        agesMs: Sequence[float],
        enforceLiveGuard: bool,
        hasQHmd: bool,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
        hmdAgeMs: float,
        hasPositionalHmd: bool,
        inputsPrevalidated: bool,
    ) -> int:
        any_core_fresh = False
        any_active_core_stale = False
        has_waist = self.hasWaist
        has_l_arm = self.hasLeftArm
        has_r_arm = self.hasRightArm
        slot_max_age = self._slotMaxAgeMs
        slot_fresh = self._slotFreshScratch
        slot_excl = self._slotExcludedFromRigStale
        xn = self._xNow
        for t in range(NUM_TRACKERS):
            active = (t < 7) or (t == 7 and has_l_arm) or (t == 8 and has_r_arm)
            fresh = active and (agesMs[t] <= slot_max_age[t])
            if fresh and not inputsPrevalidated:
                base = t * CHANNELS_PER_TRACKER
                for i in range(base, base + CHANNELS_PER_TRACKER):
                    if not math.isfinite(xn[i]):
                        fresh = False
                        break
            slot_fresh[t] = fresh
            if t < 7 and (has_waist or t != 1):
                if fresh:
                    any_core_fresh = True
                elif not slot_excl[t]:
                    any_active_core_stale = True

        ph = self.pHmdLatest
        hmd_fresh = (
            ((not enforceLiveGuard) or (not hasPositionalHmd) or (hmdAgeMs <= self._hmdMaxAgeMs))
            and math.isfinite(ph[0])
            and math.isfinite(ph[1])
            and math.isfinite(ph[2])
        )
        if hmd_fresh and hasQHmd:
            qn2 = qhX * qhX + qhY * qhY + qhZ * qhZ + qhW * qhW
            if (
                not (
                    math.isfinite(qhX)
                    and math.isfinite(qhY)
                    and math.isfinite(qhZ)
                    and math.isfinite(qhW)
                )
                or qn2 <= 1e-24
            ):
                hmd_fresh = False
        return (
            (1 if any_core_fresh else 0)
            | (2 if hmd_fresh else 0)
            | (4 if any_active_core_stale else 0)
        )

    def stepPacked(
        self,
        dt: float,
        agesMs: Sequence[float],
        enforceLiveGuard: bool,
        hasQHmd: bool,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
        hmdAgeMs: float,
        hasPositionalHmd: Optional[bool] = None,
        hasInvalidInput: bool = False,
        inputsPrevalidated: bool = False,
    ) -> bool:
        """200 Hz core SVF4 + CoM + Cauchy-4 Gram + 1 Hz solve step (pure scalar FP64 hot path)."""
        if hasPositionalHmd is None:
            hasPositionalHmd = hasQHmd
        if (not math.isfinite(dt)) or dt < 0.0:
            self._resetFilterState(RESET_WARMUP_S)
            return False

        fresh_bits = self._evaluateSlotAndHmdFreshness(
            agesMs=agesMs,
            enforceLiveGuard=enforceLiveGuard,
            hasQHmd=hasQHmd,
            qhX=qhX,
            qhY=qhY,
            qhZ=qhZ,
            qhW=qhW,
            hmdAgeMs=hmdAgeMs,
            hasPositionalHmd=hasPositionalHmd,
            inputsPrevalidated=inputsPrevalidated,
        )
        any_core_fresh = (fresh_bits & 1) != 0
        hmd_fresh = (fresh_bits & 2) != 0
        any_active_core_stale = (fresh_bits & 4) != 0
        any_active_hmd_stale = enforceLiveGuard and hasPositionalHmd and (not hmd_fresh)

        if hasInvalidInput or (not any_core_fresh) or any_active_core_stale or any_active_hmd_stale:
            if self._svfInitialized and dt > 0.0:
                self._staleHoldDtS = min(MAX_DT_S + 1.0, self._staleHoldDtS + dt)
            self.svfValid = False
            self.comValid = False
            self.svfUsableSlotMask = 0
            return False

        step_dt = (dt + self._staleHoldDtS) if self._svfInitialized else dt
        is_stale_gap_reset = (
            self._svfInitialized and dt > 0.0 and dt <= MAX_DT_S and step_dt > MAX_DT_S
        )
        self._staleHoldDtS = 0.0
        reset_filter = (not self._svfInitialized) or dt <= 0.0 or step_dt <= 0.0 or step_dt > MAX_DT_S

        if reset_filter:
            self._resetSvfAndComState(is_stale_gap_reset, hmd_fresh, hasQHmd, qhX, qhY, qhZ, qhW)
            return False

        a = WC * step_dt
        e_exp = math.exp(-a)
        a2 = 0.5 * a * a
        a3 = a2 * a / 3.0

        if self.hasLeftArm and self.hasRightArm:
            active_slots = 9
        elif self.hasLeftArm:
            active_slots = 8
        elif not self.hasRightArm:
            active_slots = 7
        else:
            active_slots = -1

        contiguous_steady = active_slots > 0
        if contiguous_steady:
            sf = self._slotFreshScratch
            si = self._slotInitialized
            sh = self._slotStaleHoldDtS
            sw = self._slotWarmupRemainingS
            for t in range(active_slots):
                if (not sf[t]) or (not si[t]) or sh[t] > 0.0 or sw[t] > 0.0:
                    contiguous_steady = False
                    break

        if contiguous_steady:
            si = self._slotInitialized
            sh = self._slotStaleHoldDtS
            for t in range(active_slots, NUM_TRACKERS):
                if si[t]:
                    sh[t] = min(MAX_DT_S + 1.0, sh[t] + step_dt)
            slot_mask = self.stepContiguousSteadySvf4(active_slots, a, e_exp, a2, a3)
        else:
            sf = self._slotFreshScratch
            si = self._slotInitialized
            sw = self._slotWarmupRemainingS
            su = self._slotUsableScratch
            for t in range(NUM_TRACKERS):
                self._stepSlotSvf4(t, sf[t], step_dt, a, e_exp, a2, a3)
            for t in range(NUM_TRACKERS):
                su[t] = sf[t] and si[t] and (sw[t] <= 0.0)
            slot_mask = self._extractSvfOutputsAndMask(False)

        self._stepHmdSvf4(hmd_fresh, step_dt, a, e_exp, a2, a3, hasQHmd, qhX, qhY, qhZ, qhW)
        hmd_usable = hmd_fresh and self._hmdSvfInitialized and (self._hmdWarmupRemainingS <= 0.0)

        self._stepComBandpassGuarded(self._slotUsableScratch[2] and hmd_usable, step_dt)

        usable_mask = slot_mask | ((1 << 9) if hmd_usable else 0)

        self._elapsedS += step_dt
        if self._warmupRemainingS > 0.0:
            self._warmupRemainingS = max(0.0, self._warmupRemainingS - step_dt)
            if self._warmupRemainingS > 0.0:
                self.svfValid = False
                self.svfUsableSlotMask = 0
                return False

        self.svfUsableSlotMask = usable_mask
        self.svfValid = (usable_mask & 0x1FF) != 0

        if not self.enabled:
            return True
        has_w = self.hasWaist
        has_la = self.hasLeftArm
        has_ra = self.hasRightArm
        edge_active = (has_w, has_w, True, True, True, True, has_la, has_ra, not has_w)
        edge_solved = (has_w, has_w, True, True, True, True, has_la, has_ra, True)
        edge_green = self._edgeGreen
        all_locked_now = self.isLockedGreen()

        upright_posture_ok = True
        if enforceLiveGuard:
            guard_mode = self._evaluateLiveUprightGuard(
                step_dt, hasQHmd, qhX, qhY, qhZ, qhW, hmdAgeMs
            )
            if guard_mode == 0:
                return True
            upright_posture_ok = guard_mode == 2

        # Per-slot outlier magnitude gates
        _isfinite = math.isfinite
        _sqrt = math.sqrt
        a_f = self.aF
        k_f = self.kF
        su = self._slotUsableScratch
        k_frob = self._kFrob
        for t in range(NUM_TRACKERS):
            if not su[t]:
                k_frob[t] = 0.0
                continue
            a_off = t * 3
            ax = a_f[a_off]
            ay = a_f[a_off + 1]
            az = a_f[a_off + 2]
            a_sq = ax * ax + ay * ay + az * az
            k_off = t * 9
            k0 = k_f[k_off]
            k1 = k_f[k_off + 1]
            k2 = k_f[k_off + 2]
            k3 = k_f[k_off + 3]
            k4 = k_f[k_off + 4]
            k5 = k_f[k_off + 5]
            k6 = k_f[k_off + 6]
            k7 = k_f[k_off + 7]
            k8 = k_f[k_off + 8]
            k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3 + k4 * k4 + k5 * k5 + k6 * k6 + k7 * k7 + k8 * k8
            if (
                (not _isfinite(a_sq))
                or a_sq > _MAX_ACC_SQ
                or (not _isfinite(k_sq))
                or k_sq > _MAX_K_FROB_SQ
            ):
                su[t] = False
                k_frob[t] = 0.0
                self.svfUsableSlotMask &= ~(1 << t)
                continue
            k_frob[t] = _sqrt(k_sq)

        # Causal quiet rotational noise floor (||K_f||_F < 0.8) for online BCLS debiasing
        if upright_posture_ok and not all_locked_now:
            q_dt = self._quietDt
            q_ktk = self._quietKtk
            for t in range(NUM_TRACKERS):
                if (not su[t]) or k_frob[t] >= BCLS_QUIET_K_FROB_MAX:
                    continue
                q_dt[t] += step_dt
                k_off = t * 9
                qk = q_ktk[t]
                k00 = k_f[k_off]
                k01 = k_f[k_off + 1]
                k02 = k_f[k_off + 2]
                k10 = k_f[k_off + 3]
                k11 = k_f[k_off + 4]
                k12 = k_f[k_off + 5]
                k20 = k_f[k_off + 6]
                k21 = k_f[k_off + 7]
                k22 = k_f[k_off + 8]
                qk[0] += step_dt * (k00 * k00 + k10 * k10 + k20 * k20)
                v01 = step_dt * (k00 * k01 + k10 * k11 + k20 * k21)
                qk[1] += v01
                qk[3] += v01
                v02 = step_dt * (k00 * k02 + k10 * k12 + k20 * k22)
                qk[2] += v02
                qk[6] += v02
                qk[4] += step_dt * (k01 * k01 + k11 * k11 + k21 * k21)
                v12 = step_dt * (k01 * k02 + k11 * k12 + k21 * k22)
                qk[5] += v12
                qk[7] += v12
                qk[8] += step_dt * (k02 * k02 + k12 * k12 + k22 * k22)

        # Rate-invariant dt-weighted Gram updates across solved edges
        a_edge = self._aEdge
        y_edge = self._yEdge
        edge_ver = self._edgeVerifying
        edge_vlock = self._edgeVerifiedLock
        edge_warm = self._edgeWarmTrusted
        cold_yaw = self._coldYawAlignActive
        e_cos = self._edgeCos
        e_sin = self._edgeSin
        u_hat = self._uHat
        gram_all = self._gram
        rhs_all = self._rhs
        edge_wdt = self._edgeWeightedDt
        edge_clen = self._edgeCharLen

        for ed in ALL_EDGES:
            edge_idx = ed.index
            if (not upright_posture_ok) and edge_idx != 0:
                continue
            if not edge_solved[edge_idx]:
                continue
            if (not su[ed.parent]) or (not su[ed.child]):
                continue
            is_reported = edge_active[edge_idx]
            if (not is_reported) and all_locked_now and self._auxE8PostLockRemainingS <= 0.0:
                continue
            locked_edge = edge_green[edge_idx] and (edge_vlock[edge_idx] or all_locked_now)
            kp = k_frob[ed.parent]
            kc = k_frob[ed.child]
            k_max = kp if kp >= kc else kc
            k_min = kc if kp >= kc else kp
            torso_learning = (
                (not locked_edge)
                and (not edge_ver[edge_idx])
                and (edge_idx == 0 or edge_idx == 1 or edge_idx == EDGE_HIP_CHEST_DIRECT)
            )
            if torso_learning:
                if k_min < TORSO_CO_MOVE_K_MIN or k_max < TORSO_K_FROB_MIN:
                    continue
                u_ramp = (k_max - TORSO_K_FROB_MIN) / (TORSO_K_FROB_FULL - TORSO_K_FROB_MIN)
                if u_ramp < 0.0:
                    u_ramp = 0.0
                elif u_ramp > 1.0:
                    u_ramp = 1.0
                snr_weight = u_ramp * u_ramp
            else:
                if k_max < MIN_EDGE_K_FROB:
                    continue
                if (2 <= edge_idx <= 5) and kc < MIN_EDGE_K_FROB:
                    continue
                snr_weight = 1.0

            p_off = ed.parent * 9
            c_off = ed.child * 9
            ap_off = ed.parent * 3
            ac_off = ed.child * 3
            u_cur = u_hat[edge_idx]

            if locked_edge or edge_ver[edge_idx]:
                self._stepEdgeBoutSlipOrVerify(
                    ed, edge_idx, locked_edge, is_reported, p_off, c_off, ap_off, ac_off, u_cur, step_dt
                )
                continue

            if cold_yaw[edge_idx]:
                u0, u1, u2, u3, u4, u5 = u_cur[0], u_cur[1], u_cur[2], u_cur[3], u_cur[4], u_cur[5]
                vp0 = a_f[ap_off] + k_f[p_off] * u0 + k_f[p_off + 1] * u1 + k_f[p_off + 2] * u2
                vp1 = a_f[ap_off + 1] + k_f[p_off + 3] * u0 + k_f[p_off + 4] * u1 + k_f[p_off + 5] * u2
                vp2 = a_f[ap_off + 2] + k_f[p_off + 6] * u0 + k_f[p_off + 7] * u1 + k_f[p_off + 8] * u2
                vc0 = a_f[ac_off] + k_f[c_off] * u3 + k_f[c_off + 1] * u4 + k_f[c_off + 2] * u5
                vc1 = a_f[ac_off + 1] + k_f[c_off + 3] * u3 + k_f[c_off + 4] * u4 + k_f[c_off + 5] * u5
                vc2 = a_f[ac_off + 2] + k_f[c_off + 6] * u3 + k_f[c_off + 7] * u4 + k_f[c_off + 8] * u5
                self._updateColdYawAlign(edge_idx, vp0, vp1, vp2, vc0, vc1, vc2, step_dt)

            ce = e_cos[edge_idx]
            se = e_sin[edge_idx]
            a_edge[0] = k_f[p_off]
            a_edge[1] = k_f[p_off + 1]
            a_edge[2] = k_f[p_off + 2]
            a_edge[6] = k_f[p_off + 3]
            a_edge[7] = k_f[p_off + 4]
            a_edge[8] = k_f[p_off + 5]
            a_edge[12] = k_f[p_off + 6]
            a_edge[13] = k_f[p_off + 7]
            a_edge[14] = k_f[p_off + 8]
            kc00 = k_f[c_off]
            kc01 = k_f[c_off + 1]
            kc02 = k_f[c_off + 2]
            kc20 = k_f[c_off + 6]
            kc21 = k_f[c_off + 7]
            kc22 = k_f[c_off + 8]
            a_edge[3] = -(ce * kc00 + se * kc20)
            a_edge[4] = -(ce * kc01 + se * kc21)
            a_edge[5] = -(ce * kc02 + se * kc22)
            a_edge[9] = -k_f[c_off + 3]
            a_edge[10] = -k_f[c_off + 4]
            a_edge[11] = -k_f[c_off + 5]
            a_edge[15] = se * kc00 - ce * kc20
            a_edge[16] = se * kc01 - ce * kc21
            a_edge[17] = se * kc02 - ce * kc22

            ac0 = a_f[ac_off]
            ac2 = a_f[ac_off + 2]
            y0 = (ce * ac0 + se * ac2) - a_f[ap_off]
            y1_v = a_f[ac_off + 1] - a_f[ap_off + 1]
            y2_v = (-se * ac0 + ce * ac2) - a_f[ap_off + 2]
            y_edge[0] = y0
            y_edge[1] = y1_v
            y_edge[2] = y2_v

            y_sq = y0 * y0 + y1_v * y1_v + y2_v * y2_v
            cl_c = CAUCHY_EDGE_LEN_COEFF * edge_clen[edge_idx]
            d_scale = (CAUCHY_FLOOR_MPS2 if CAUCHY_FLOOR_MPS2 >= cl_c else cl_c) + CAUCHY_Y_ALPHA * _sqrt(y_sq)
            posture_weight = 1.0 if upright_posture_ok else E0_NON_UPRIGHT_WEIGHT
            snr_dt = step_dt * snr_weight * posture_weight
            dt_w = self._computeCauchy4Weight(u_cur, d_scale, snr_dt, writeResidual=True)
            edge_wdt[edge_idx] += dt_w
            self._accumulateEdgeGram6(gram_all[edge_idx], rhs_all[edge_idx], dt_w)
            if (edge_idx == 6 or edge_idx == 7) and (not edge_warm[edge_idx]):
                a_idx = edge_idx - 6
                dt_w_arm = self._computeCauchy4Weight(
                    self._uHeadingArmHat[a_idx], d_scale, snr_dt, writeResidual=False
                )
                self._armWeightedDt[a_idx] += dt_w_arm
                self._accumulateEdgeGram6(self._armGram[a_idx], self._armRhs[a_idx], dt_w_arm)

        # Defer 1 Hz solves, stability history, and CHEST->HEAD updates until upright posture resumes
        if not upright_posture_ok:
            return True

        if all_locked_now and self._auxE8PostLockRemainingS > 0.0:
            self._auxE8PostLockRemainingS = max(0.0, self._auxE8PostLockRemainingS - step_dt)
        dir_idx = EDGE_HIP_CHEST_DIRECT
        aux_e8_needs_solve = (
            (not edge_active[dir_idx])
            and edge_solved[dir_idx]
            and ((not edge_green[dir_idx]) or edge_ver[dir_idx])
            and (self._auxE8PostLockRemainingS > 0.0)
        )
        if all_locked_now and not aux_e8_needs_solve:
            return True

        if not all_locked_now:
            if su[2] and hmd_usable:
                ch_k_off = 2 * 9
                ch_a_off = 2 * 3
                yh0 = self.ahF[0] - a_f[ch_a_off + 0]
                yh1 = self.ahF[1] - a_f[ch_a_off + 1]
                yh2 = self.ahF[2] - a_f[ch_a_off + 2]
                if (
                    self.hmdInstOmegaDegS <= 180.0
                    and math.isfinite(yh0)
                    and math.isfinite(yh1)
                    and math.isfinite(yh2)
                    and (yh0 * yh0 + yh1 * yh1 + yh2 * yh2) < _MAX_ACC_SQ
                ):
                    g_ch = self._gramCh
                    r_ch = self._rhsCh
                    for i in range(3):
                        k0i = k_f[ch_k_off + i]
                        k1i = k_f[ch_k_off + 3 + i]
                        k2i = k_f[ch_k_off + 6 + i]
                        r_ch[i] += step_dt * (k0i * yh0 + k1i * yh1 + k2i * yh2)
                        for j in range(i, 3):
                            v = step_dt * (
                                k0i * k_f[ch_k_off + j]
                                + k1i * k_f[ch_k_off + 3 + j]
                                + k2i * k_f[ch_k_off + 6 + j]
                            )
                            g_ch[i * 3 + j] += v
                            if j != i:
                                g_ch[j * 3 + i] += v
            self.tAccumS += step_dt
            self.nUpdates += 1

        if self._elapsedS >= self._nextSolveAtS:
            self.solveAndCheckGreen(self._elapsedS)
            self._nextSolveAtS = self._elapsedS + 1.0
        return True

    def _extractSvfOutputsAndMask(self, hmdUsable: bool) -> int:
        mask = (1 << 9) if hmdUsable else 0
        su = self._slotUsableScratch
        a_f = self.aF
        k_f = self.kF
        y2 = self._y2
        y3 = self._y3
        y4 = self._y4
        wc2 = WC2
        for t in range(NUM_TRACKERS):
            a_off = t * 3
            k_off = t * 9
            if not su[t]:
                a_f[a_off + 0] = 0.0
                a_f[a_off + 1] = 0.0
                a_f[a_off + 2] = 0.0
                for m in range(9):
                    k_f[k_off + m] = 0.0
                continue
            mask |= 1 << t
            base = t * CHANNELS_PER_TRACKER
            a_f[a_off + 0] = float(y4[base + 0])
            a_f[a_off + 1] = float(y4[base + 1])
            a_f[a_off + 2] = float(y4[base + 2])
            for m in range(9):
                c = base + 3 + m
                k_f[k_off + m] = wc2 * (float(y2[c]) - 2.0 * float(y3[c]) + float(y4[c]))
        return mask

    def stepContiguousSteadySvf4(
        self,
        activeSlots: int,
        a: float,
        e: float,
        a2: float,
        a3: float,
    ) -> int:
        """Vectorized 200 Hz contiguous steady-state SVF4 filter step (exact 4x108 transition)."""
        active_ch = activeSlots * CHANNELS_PER_TRACKER
        x_now = self._xNow[:active_ch]
        x_prev = self._xPrev[:active_ch]
        u = self._svfU[:active_ch]
        np.add(x_prev, x_now, out=u)
        u *= 0.5
        x_prev[:] = x_now

        m_mat = self._svfM
        cu = self._svfCu
        ea = e * a
        ea2 = e * a2
        ea3 = e * a3
        m_mat[0, 0] = e
        m_mat[1, 0] = ea
        m_mat[1, 1] = e
        m_mat[2, 0] = ea2
        m_mat[2, 1] = ea
        m_mat[2, 2] = e
        m_mat[3, 0] = ea3
        m_mat[3, 1] = ea2
        m_mat[3, 2] = ea
        m_mat[3, 3] = e
        cu[0, 0] = 1.0 - e
        cu[1, 0] = 1.0 - e - ea
        cu[2, 0] = 1.0 - e - ea - ea2
        cu[3, 0] = 1.0 - e - ea - ea2 - ea3

        y_view = self._svfY[:, :active_ch]
        y_tmp = self._svfYTmp[:, :active_ch]
        np.matmul(m_mat, y_view, out=y_tmp)
        np.multiply(cu, u, out=y_view)
        y_view += y_tmp

        su = self._slotUsableScratch
        for t in range(activeSlots):
            su[t] = True
        y_slots = y_view.reshape((4, activeSlots, CHANNELS_PER_TRACKER))
        self.aF[: activeSlots * 3] = y_slots[3, :, 0:3].ravel().tolist()
        k_block = WC2 * (y_slots[1, :, 3:12] - 2.0 * y_slots[2, :, 3:12] + y_slots[3, :, 3:12])
        self.kF[: activeSlots * 9] = k_block.ravel().tolist()

        if activeSlots < NUM_TRACKERS:
            for t in range(activeSlots, NUM_TRACKERS):
                su[t] = False
            rem_a = (NUM_TRACKERS - activeSlots) * 3
            rem_k = (NUM_TRACKERS - activeSlots) * 9
            self.aF[activeSlots * 3 :] = [0.0] * rem_a
            self.kF[activeSlots * 9 :] = [0.0] * rem_k
        return (1 << activeSlots) - 1

    def _updateHmdNeckPivot(
        self,
        hasQHmd: bool,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
    ) -> None:
        ph = self.pHmdLatest
        ps = self._pHmdSvf
        if hasQHmd:
            rm = self._rHmdScratch
            _quat_to_mat3_into(qhX, qhY, qhZ, qhW, rm, 0)
            hs = self._headShiftM
            nl = self._neckLengthM
            ps[0] = ph[0] + hs * rm[2] - nl * rm[1]
            ps[1] = ph[1] + hs * rm[5] - nl * rm[4]
            ps[2] = ph[2] + hs * rm[8] - nl * rm[7]
        else:
            ps[0] = ph[0]
            ps[1] = ph[1]
            ps[2] = ph[2]

    def _packComInputs(self) -> None:
        ch_base = 2 * CHANNELS_PER_TRACKER
        xn = self._xNow
        cx = self._comXNow
        ps = self._pHmdSvf
        a0 = float(xn[ch_base])
        a1 = float(xn[ch_base + 1])
        a2 = float(xn[ch_base + 2])
        _isfinite = math.isfinite
        cx[0] = a0 if _isfinite(a0) else 0.0
        cx[1] = a1 if _isfinite(a1) else 0.0
        cx[2] = a2 if _isfinite(a2) else 0.0
        cx[3] = ps[0]
        cx[4] = ps[1]
        cx[5] = ps[2]
        cx[6:15] = xn[ch_base + 3 : ch_base + 12].tolist()

    def _seedComBandpassState(self) -> None:
        cx = self._comXNow
        self._comXPrev[:] = cx
        self._comY1[:] = cx
        self._comY2[:] = cx
        self._comY3[:] = cx
        self._comY4[:] = cx
        for i in range(3):
            self._comHp1[i] = cx[i]
            self._comHp2[i] = 0.0
        for i in range(3, self._comChCount):
            self._comHp1[i] = 0.0
            self._comHp2[i] = 0.0
        self.aComCh[0] = self.aComCh[1] = self.aComCh[2] = 0.0
        self.ahCom[0] = self.ahCom[1] = self.ahCom[2] = 0.0
        for i in range(9):
            self.kComCh[i] = 0.0
        self._comInitialized = True
        self._comStaleHoldDtS = 0.0
        self._comWarmupRemainingS = COM_WARMUP_S
        self.comValid = False

    def _resetSvfAndComState(
        self,
        isStaleGapReset: bool,
        hmdFresh: bool,
        hasQHmd: bool,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
    ) -> None:
        xn = self._xNow
        for t in range(NUM_TRACKERS):
            base = t * CHANNELS_PER_TRACKER
            end = base + CHANNELS_PER_TRACKER
            if self._slotFreshScratch[t]:
                seg = xn[base:end]
                self._xPrev[base:end] = seg
                self._y1[base:end] = seg
                self._y2[base:end] = seg
                self._y3[base:end] = seg
                self._y4[base:end] = seg
                self._slotInitialized[t] = True
            else:
                self._slotInitialized[t] = False
            self._slotStaleHoldDtS[t] = 0.0
            self._slotWarmupRemainingS[t] = 0.0

        if hmdFresh:
            self._updateHmdNeckPivot(hasQHmd, qhX, qhY, qhZ, qhW)
            if hasQHmd:
                self._prevHmdOmegaQ[0] = qhX
                self._prevHmdOmegaQ[1] = qhY
                self._prevHmdOmegaQ[2] = qhZ
                self._prevHmdOmegaQ[3] = qhW
                self._hasPrevHmdOmegaQ = True
            else:
                self._hasPrevHmdOmegaQ = False
            self.hmdInstOmegaDegS = 0.0
            for i in range(3):
                v = self._pHmdSvf[i]
                self._phPrev[i] = v
                self._py1[i] = v
                self._py2[i] = v
                self._py3[i] = v
                self._py4[i] = v
                self.ahF[i] = 0.0
            self._hmdSvfInitialized = True
        else:
            self._hasPrevHmdOmegaQ = False
            self.hmdInstOmegaDegS = 0.0
            self._hmdSvfInitialized = False
        self._hmdStaleHoldDtS = 0.0
        self._hmdWarmupRemainingS = 0.0

        if hmdFresh and self._slotFreshScratch[2]:
            self._packComInputs()
            self._seedComBandpassState()
        else:
            self._comInitialized = False
            self._comStaleHoldDtS = 0.0
            self._comWarmupRemainingS = COM_WARMUP_S
            self.comValid = False
            self.aComCh[0] = self.aComCh[1] = self.aComCh[2] = 0.0
            self.ahCom[0] = self.ahCom[1] = self.ahCom[2] = 0.0
            for i in range(9):
                self.kComCh[i] = 0.0

        self._svfInitialized = True
        self.svfValid = False
        self.svfUsableSlotMask = 0
        self._hasHmdVelAnchor = False
        self._hmdSpdLatest = 0.0
        self._hmdRotDegSLatest = 0.0
        self._warmupRemainingS = STALE_RECOVERY_WARMUP_S if isStaleGapReset else RESET_WARMUP_S

    def _stepSlotSvf4(
        self,
        slot: int,
        slotFresh: bool,
        stepDt: float,
        a: float,
        e: float,
        a2: float,
        a3: float,
    ) -> None:
        base = slot * CHANNELS_PER_TRACKER
        end = base + CHANNELS_PER_TRACKER
        if not slotFresh:
            if self._slotInitialized[slot]:
                self._slotStaleHoldDtS[slot] = min(
                    MAX_DT_S + 1.0, self._slotStaleHoldDtS[slot] + stepDt
                )
            return
        if not self._slotInitialized[slot]:
            seg = self._xNow[base:end]
            self._xPrev[base:end] = seg
            self._y1[base:end] = seg
            self._y2[base:end] = seg
            self._y3[base:end] = seg
            self._y4[base:end] = seg
            self._slotInitialized[slot] = True
            self._slotStaleHoldDtS[slot] = 0.0
            self._slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
            return
        hold_dt = self._slotStaleHoldDtS[slot]
        self._slotStaleHoldDtS[slot] = 0.0
        slot_dt = (stepDt + hold_dt) if hold_dt > 0.0 else stepDt
        if hold_dt > 0.0 and slot_dt > MAX_DT_S:
            seg = self._xNow[base:end]
            self._xPrev[base:end] = seg
            self._y1[base:end] = seg
            self._y2[base:end] = seg
            self._y3[base:end] = seg
            self._y4[base:end] = seg
            self._slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
            return
        if hold_dt > 0.0:
            aa = WC * slot_dt
            ee = math.exp(-aa)
            aa2 = 0.5 * aa * aa
            aa3 = aa2 * aa / 3.0
        else:
            aa = a
            ee = e
            aa2 = a2
            aa3 = a3
        x_now = self._xNow
        x_prev = self._xPrev
        y1 = self._y1
        y2 = self._y2
        y3 = self._y3
        y4 = self._y4
        for i in range(base, end):
            xn = x_now[i]
            u = 0.5 * (x_prev[i] + xn)
            x_prev[i] = xn
            e1 = y1[i] - u
            e2 = y2[i] - u
            e3 = y3[i] - u
            e4 = y4[i] - u
            y1[i] = u + ee * e1
            y2[i] = u + ee * (e2 + aa * e1)
            y3[i] = u + ee * (e3 + aa * e2 + aa2 * e1)
            y4[i] = u + ee * (e4 + aa * e3 + aa2 * e2 + aa3 * e1)
        if self._slotWarmupRemainingS[slot] > 0.0:
            self._slotWarmupRemainingS[slot] = max(0.0, self._slotWarmupRemainingS[slot] - stepDt)

    def _stepHmdSvf4(
        self,
        hmdFresh: bool,
        stepDt: float,
        a: float,
        e: float,
        a2: float,
        a3: float,
        hasQHmd: bool,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
    ) -> None:
        if not hmdFresh:
            if self._hmdSvfInitialized:
                self._hmdStaleHoldDtS = min(MAX_DT_S + 1.0, self._hmdStaleHoldDtS + stepDt)
            return
        self._updateHmdNeckPivot(hasQHmd, qhX, qhY, qhZ, qhW)
        hold_dt = self._hmdStaleHoldDtS
        self._hmdStaleHoldDtS = 0.0
        hmd_dt = (stepDt + hold_dt) if hold_dt > 0.0 else stepDt
        need_seed = (not self._hmdSvfInitialized) or (hold_dt > 0.0 and hmd_dt > MAX_DT_S)
        if hasQHmd:
            if need_seed or not self._hasPrevHmdOmegaQ:
                self._prevHmdOmegaQ[0] = qhX
                self._prevHmdOmegaQ[1] = qhY
                self._prevHmdOmegaQ[2] = qhZ
                self._prevHmdOmegaQ[3] = qhW
                self._hasPrevHmdOmegaQ = True
                self.hmdInstOmegaDegS = 0.0
            elif hmd_dt > 1e-4:
                pq = self._prevHmdOmegaQ
                inst_deg_s = min(
                    2000.0,
                    _quat_angle_deg_8(qhX, qhY, qhZ, qhW, pq[0], pq[1], pq[2], pq[3]) / hmd_dt,
                )
                pq[0] = qhX
                pq[1] = qhY
                pq[2] = qhZ
                pq[3] = qhW
                alpha = hmd_dt / (0.04 + hmd_dt)
                self.hmdInstOmegaDegS += alpha * (inst_deg_s - self.hmdInstOmegaDegS)
        else:
            self._hasPrevHmdOmegaQ = False
            self.hmdInstOmegaDegS = 0.0

        if need_seed:
            for i in range(3):
                v = self._pHmdSvf[i]
                self._phPrev[i] = v
                self._py1[i] = v
                self._py2[i] = v
                self._py3[i] = v
                self._py4[i] = v
                self.ahF[i] = 0.0
            self._hmdSvfInitialized = True
            self._hmdWarmupRemainingS = STALE_RECOVERY_WARMUP_S
            return

        if hold_dt > 0.0:
            aa = WC * hmd_dt
            ee = math.exp(-aa)
            aa2 = 0.5 * aa * aa
            aa3 = aa2 * aa / 3.0
        else:
            aa = a
            ee = e
            aa2 = a2
            aa3 = a3

        ps = self._pHmdSvf
        ph_prev = self._phPrev
        py1 = self._py1
        py2 = self._py2
        py3 = self._py3
        py4 = self._py4
        ah_f = self.ahF
        wc2 = WC2
        for i in range(3):
            pn = ps[i]
            pu = 0.5 * (ph_prev[i] + pn)
            ph_prev[i] = pn
            pe1 = py1[i] - pu
            pe2 = py2[i] - pu
            pe3 = py3[i] - pu
            pe4 = py4[i] - pu
            py1[i] = pu + ee * pe1
            py2[i] = pu + ee * (pe2 + aa * pe1)
            py3[i] = pu + ee * (pe3 + aa * pe2 + aa2 * pe1)
            py4[i] = pu + ee * (pe4 + aa * pe3 + aa2 * pe2 + aa3 * pe1)
            ah_f[i] = wc2 * (py2[i] - 2.0 * py3[i] + py4[i])
        if self._hmdWarmupRemainingS > 0.0:
            self._hmdWarmupRemainingS = max(0.0, self._hmdWarmupRemainingS - stepDt)

    def _stepComBandpassGuarded(self, comReady: bool, stepDt: float) -> None:
        if not comReady:
            if self._comInitialized:
                self._comStaleHoldDtS = min(MAX_DT_S + 1.0, self._comStaleHoldDtS + stepDt)
            self.comValid = False
            return
        self._packComInputs()
        hold_dt = self._comStaleHoldDtS
        self._comStaleHoldDtS = 0.0
        com_dt = (stepDt + hold_dt) if hold_dt > 0.0 else stepDt
        if (not self._comInitialized) or (hold_dt > 0.0 and com_dt > MAX_DT_S):
            self._seedComBandpassState()
            return
        self._stepComBandpass(com_dt)
        if self._comWarmupRemainingS > 0.0:
            self._comWarmupRemainingS = max(0.0, self._comWarmupRemainingS - stepDt)
        self.comValid = self._comWarmupRemainingS <= 0.0

    def _stepComBandpass(self, stepDt: float) -> None:
        ac = COM_LP_WC * stepDt
        ec = math.exp(-ac)
        ac2 = 0.5 * ac * ac
        ac3 = ac2 * ac / 3.0
        eh = math.exp(-COM_HP_WC * stepDt)
        one_minus_eh = 1.0 - eh
        cx = self._comXNow
        cx_prev = self._comXPrev
        cy1 = self._comY1
        cy2 = self._comY2
        cy3 = self._comY3
        cy4 = self._comY4
        hp1_arr = self._comHp1
        hp2_arr = self._comHp2
        a_com = self.aComCh
        ah_com = self.ahCom
        k_com = self.kComCh
        wc2 = COM_LP_WC2
        for i in range(3):
            xn = cx[i]
            u = 0.5 * (cx_prev[i] + xn)
            cx_prev[i] = xn
            e1 = cy1[i] - u
            e2 = cy2[i] - u
            e3 = cy3[i] - u
            e4 = cy4[i] - u
            cy1[i] = u + ec * e1
            cy2[i] = u + ec * (e2 + ac * e1)
            cy3[i] = u + ec * (e3 + ac * e2 + ac2 * e1)
            ny4 = u + ec * (e4 + ac * e3 + ac2 * e2 + ac3 * e1)
            cy4[i] = ny4
            hp1 = eh * hp1_arr[i] + one_minus_eh * ny4
            h1 = ny4 - hp1
            hp2 = eh * hp2_arr[i] + one_minus_eh * h1
            hp1_arr[i] = hp1
            hp2_arr[i] = hp2
            a_com[i] = h1 - hp2
        for i in range(3, 6):
            xn = cx[i]
            u = 0.5 * (cx_prev[i] + xn)
            cx_prev[i] = xn
            e1 = cy1[i] - u
            e2 = cy2[i] - u
            e3 = cy3[i] - u
            e4 = cy4[i] - u
            cy1[i] = u + ec * e1
            ny2 = u + ec * (e2 + ac * e1)
            ny3 = u + ec * (e3 + ac * e2 + ac2 * e1)
            ny4 = u + ec * (e4 + ac * e3 + ac2 * e2 + ac3 * e1)
            cy2[i] = ny2
            cy3[i] = ny3
            cy4[i] = ny4
            hp_in = wc2 * (ny2 - 2.0 * ny3 + ny4)
            hp1 = eh * hp1_arr[i] + one_minus_eh * hp_in
            h1 = hp_in - hp1
            hp2 = eh * hp2_arr[i] + one_minus_eh * h1
            hp1_arr[i] = hp1
            hp2_arr[i] = hp2
            ah_com[i - 3] = h1 - hp2
        for i in range(6, 15):
            xn = cx[i]
            u = 0.5 * (cx_prev[i] + xn)
            cx_prev[i] = xn
            e1 = cy1[i] - u
            e2 = cy2[i] - u
            e3 = cy3[i] - u
            e4 = cy4[i] - u
            cy1[i] = u + ec * e1
            ny2 = u + ec * (e2 + ac * e1)
            ny3 = u + ec * (e3 + ac * e2 + ac2 * e1)
            ny4 = u + ec * (e4 + ac * e3 + ac2 * e2 + ac3 * e1)
            cy2[i] = ny2
            cy3[i] = ny3
            cy4[i] = ny4
            hp_in = wc2 * (ny2 - 2.0 * ny3 + ny4)
            hp1 = eh * hp1_arr[i] + one_minus_eh * hp_in
            h1 = hp_in - hp1
            hp2 = eh * hp2_arr[i] + one_minus_eh * h1
            hp1_arr[i] = hp1
            hp2_arr[i] = hp2
            k_com[i - 6] = h1 - hp2

    def _evaluateLiveUprightGuard(
        self,
        stepDt: float,
        hasQHmd: bool,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
        hmdAgeMs: float,
    ) -> int:
        """Returns 0 to skip Gram updates, 1 for non-upright E0-only learning, 2 for full upright."""
        if not self._hasHmdVelAnchor:
            self._setHmdVelAnchor(hasQHmd, qhX, qhY, qhZ, qhW)
            self._hmdSpdLatest = 0.0
            self._hmdRotDegSLatest = 0.0
        else:
            d_win = self._elapsedS - self._hmdVelAnchorClockS
            if d_win >= 0.20:
                dx = self.pHmdLatest[0] - self._hmdVelAnchorPos[0]
                dy = self.pHmdLatest[1] - self._hmdVelAnchorPos[1]
                dz = self.pHmdLatest[2] - self._hmdVelAnchorPos[2]
                self._hmdSpdLatest = math.sqrt(dx * dx + dy * dy + dz * dz) / d_win
                if hasQHmd:
                    aq = self._hmdVelAnchorQ
                    self._hmdRotDegSLatest = (
                        _quat_angle_deg_8(qhX, qhY, qhZ, qhW, aq[0], aq[1], aq[2], aq[3]) / d_win
                    )
                else:
                    self._hmdRotDegSLatest = 0.0
                self._setHmdVelAnchor(hasQHmd, qhX, qhY, qhZ, qhW)

        r_lat = self.rAdjLatest
        r_hip_y = r_lat[0 * 9 + 4]
        r_ch_y = r_lat[2 * 9 + 4]
        r_lth_y = r_lat[3 * 9 + 4]
        r_rth_y = r_lat[4 * 9 + 4]
        r_lsh_y = r_lat[5 * 9 + 4]
        r_rsh_y = r_lat[6 * 9 + 4]

        hmd_live = (hmdAgeMs <= self._hmdMaxAgeMs) and (
            self._hmdRotDegSLatest > 0.8 or self._hmdSpdLatest > 0.015
        )
        expected_eye_h = self.getExpectedEyeHeightM()
        ph = self.pHmdLatest
        ph_y = ph[1]
        hmd_pos_valid = (
            math.isfinite(ph_y)
            and (ph[0] * ph[0] + ph_y * ph_y + ph[2] * ph[2] > 1e-6)
            and (ph_y > 0.25 or hmd_live)
        )
        strict_upright = (
            r_hip_y > 0.90
            and r_ch_y > 0.90
            and r_lth_y > 0.88
            and r_rth_y > 0.88
            and r_lsh_y > 0.80
            and r_rsh_y > 0.80
        )
        very_upright = (
            r_hip_y > 0.92
            and r_ch_y > 0.92
            and r_lth_y > 0.92
            and r_rth_y > 0.92
            and r_lsh_y > 0.85
            and r_rsh_y > 0.85
        )

        if hmd_live and (not self._externalHmdOffHead) and hmd_pos_valid and very_upright:
            if self._yStandRefSamples < 50:
                self._yStandRef = (
                    ph_y if self._yStandRefSamples == 0 else (0.9 * self._yStandRef + 0.1 * ph_y)
                )
                self._yStandRefSamples += 1
            elif ph_y >= self._yStandRef - 0.12 * expected_eye_h:
                alpha = _clamp(1.0 - math.exp(-stepDt / 15.0), 0.0, 0.05)
                self._yStandRef += alpha * (ph_y - self._yStandRef)

        if self._yStandRefSamples >= 5:
            if (
                (not hmd_pos_valid)
                or (not strict_upright)
                or self._externalHmdOffHead
                or abs(ph_y - self._yStandRef) <= 0.12 * expected_eye_h
            ):
                self._resetYStandStepCandidate()
            elif not hmd_live:
                self._yStandStepFrozenS += stepDt
                if self._yStandStepFrozenS > 1.0:
                    self._resetYStandStepCandidate()
            else:
                self._yStandStepFrozenS = 0.0
                if very_upright:
                    if (
                        self._yStandStepCount > 0
                        and abs(ph_y - self._yStandStepSumY / self._yStandStepCount) > 0.12
                    ):
                        self._yStandStepDwellS = stepDt
                        self._yStandStepSumY = ph_y
                        self._yStandStepCount = 1
                    else:
                        self._yStandStepDwellS += stepDt
                        self._yStandStepSumY += ph_y
                        self._yStandStepCount += 1
                    if self._yStandStepDwellS >= 2.5 and self._yStandStepCount > 0:
                        self._yStandRef = self._yStandStepSumY / self._yStandStepCount
                        self._yStandRefSamples = max(self._yStandRefSamples, 50)
                        self._resetYStandStepCandidate()
        else:
            self._resetYStandStepCandidate()

        if self._externalE0Disturbed:
            self._e0DisturbCooldownS = E0_DISTURB_COOLDOWN_S
        elif self._e0DisturbCooldownS > 0.0:
            self._e0DisturbCooldownS = max(0.0, self._e0DisturbCooldownS - stepDt)

        height_ok = (self._yStandRefSamples < 5) or (
            ph_y >= self._yStandRef - 0.16 * expected_eye_h
        )
        min_upper_up = min(min(r_hip_y, r_ch_y), min(r_lth_y, r_rth_y))
        max_shin_up = max(r_lsh_y, r_rsh_y)
        upright_posture_ok = height_ok and min_upper_up >= 0.65 and max_shin_up >= 0.45
        if not hmd_live:
            return 0
        if not upright_posture_ok:
            r_waist_y = r_lat[1 * 9 + 4]
            e0_needs_learn = (
                self.isEdgeSolved(0)
                and (not self._edgeVerifying[0])
                and (not self._edgeGreen[0])
            )
            e0_bend_ok = (
                e0_needs_learn
                and (not self._externalHmdOffHead)
                and (not self._externalE0Disturbed)
                and self._e0DisturbCooldownS <= 0.0
                and r_hip_y >= 0.40
                and r_waist_y >= 0.35
                and r_ch_y >= 0.50
                and (max(r_lth_y, r_rth_y) >= 0.65 or min(r_lth_y, r_rth_y) >= 0.35)
            )
            return 1 if e0_bend_ok else 0
        return 2

    def _stepEdgeBoutSlipOrVerify(
        self,
        ed: EdgeDef,
        edgeIdx: int,
        lockedEdge: bool,
        isReportedEdge: bool,
        pOff: int,
        cOff: int,
        apOff: int,
        acOff: int,
        uCur: list[float],
        stepDt: float,
    ) -> None:
        if lockedEdge and not isReportedEdge:
            return
        a_f = self.aF
        k_f = self.kF
        y0 = a_f[acOff + 0] - a_f[apOff + 0]
        y1_r = a_f[acOff + 1] - a_f[apOff + 1]
        y2_r = a_f[acOff + 2] - a_f[apOff + 2]
        y_sq_raw = y0 * y0 + y1_r * y1_r + y2_r * y2_r
        if y_sq_raw < _VERIFY_MIN_Y_SQ or (
            lockedEdge and (self._elapsedS - self._slipLastBoutClockS[edgeIdx]) < SLIP_BOUT_SEP_S
        ):
            return
        if lockedEdge and self._slipExcS[edgeIdx] == 0.0:
            self._clearEdgeBoutStats(edgeIdx)
        elif (not lockedEdge) and self._verExcS[edgeIdx] == 0.0:
            self._clearEdgeBoutStats(edgeIdx)

        bxp = self._boutXp
        bxc = self._boutXc
        for row in range(3):
            xp_off = row * 4
            kp_row = pOff + row * 3
            kc_row = cOff + row * 3
            bxp[xp_off + 0] = a_f[apOff + row]
            bxp[xp_off + 1] = k_f[kp_row + 0]
            bxp[xp_off + 2] = k_f[kp_row + 1]
            bxp[xp_off + 3] = k_f[kp_row + 2]
            bxc[xp_off + 0] = a_f[acOff + row]
            bxc[xp_off + 1] = k_f[kc_row + 0]
            bxc[xp_off + 2] = k_f[kc_row + 1]
            bxc[xp_off + 3] = k_f[kc_row + 2]
        self._accumulateBoutStats(edgeIdx, stepDt)

        if lockedEdge:
            self._slipSumY2[edgeIdx] += stepDt * y_sq_raw
            self._slipExcS[edgeIdx] += stepDt
            if (
                self._slipExcS[edgeIdx] >= SLIP_BOUT_EXC_S
                and self._slipSumY2[edgeIdx] >= SLIP_BOUT_MIN_Y2
                and self._elapsedS >= self._verNextEigCheckS[edgeIdx]
            ):
                self._verNextEigCheckS[edgeIdx] = self._elapsedS + 1.0
                if self._evaluateBoutInnovation(edgeIdx, SLIP_BOUT_MIN_Y2, uCur):
                    bout_rel_rms = self._boutLastRelRms
                    bout_du_m = self._boutLastDuM
                    self._slipSumY2[edgeIdx] = 0.0
                    self._slipExcS[edgeIdx] = 0.0
                    self._slipLastBoutClockS[edgeIdx] = self._elapsedS
                    slip_bout_bad = (
                        bout_rel_rms >= SLIP_MIN_REL_RMS_FOR_DU and bout_du_m > SLIP_MAX_DU_M
                    ) or (bout_rel_rms > SLIP_MAX_REL_RMS and bout_du_m > VERIFY_MAX_DU_M)
                    if slip_bout_bad:
                        self._slipBadBouts[edgeIdx] += 1
                        if self._slipBadBouts[edgeIdx] >= SLIP_CONSECUTIVE_BOUTS:
                            self._edgeSuspectedSlip[edgeIdx] = True
                            self._sessionLockedGreen = False
                            self._persistedAllGreen = False
                            self._slipBadBouts[edgeIdx] = 0
                            self._resetEdgeForYawAlignedRelearn(
                                edgeIdx, self._boutLastCos, self._boutLastSin
                            )
                            self._nextSolveAtS = self._elapsedS + 1.0
                            _LOG.warning(
                                "[OnlineTrackerPositionEstimator] Strap slip suspected on %s "
                                "(2 consecutive bouts relRms=%.3f, du=%.1f cm); re-learning from nominal",
                                ed.name,
                                bout_rel_rms,
                                bout_du_m * 100.0,
                            )
                            self.lastSnapshot = self._buildSnapshot()
                    else:
                        self._slipBadBouts[edgeIdx] = 0
        else:
            self._verSumY2[edgeIdx] += stepDt * y_sq_raw
            self._verExcS[edgeIdx] += stepDt
            if (
                self._verExcS[edgeIdx] >= VERIFY_MIN_EXC_S
                and self._verSumY2[edgeIdx] >= VERIFY_MIN_Y2
                and self._elapsedS >= self._verNextEigCheckS[edgeIdx]
            ):
                self._verNextEigCheckS[edgeIdx] = self._elapsedS + 1.0
                if self._evaluateBoutInnovation(edgeIdx, VERIFY_MIN_Y2, uCur):
                    rel_rms = self._boutLastRelRms
                    du_max_m = self._boutLastDuM
                    ver_min_eig = self._boutLastMinEig
                    self._lastVerifyRelRms[edgeIdx] = rel_rms
                    self._lastVerifyDuM[edgeIdx] = du_max_m
                    self._lastVerifyMinEig[edgeIdx] = ver_min_eig
                    self._verSumY2[edgeIdx] = 0.0
                    self._verExcS[edgeIdx] = 0.0
                    verify_passed = (
                        (du_max_m <= VERIFY_MAX_DU_M)
                        and (rel_rms <= VERIFY_MAX_REL_RMS)
                        and not (rel_rms > SLIP_MAX_REL_RMS and du_max_m > VERIFY_REL_DU_GATE_M)
                    )
                    if verify_passed:
                        self._edgeVerifying[edgeIdx] = False
                        self._edgeVerifiedLock[edgeIdx] = True
                        self._edgeGreen[edgeIdx] = True
                        self._edgeSuspectedSlip[edgeIdx] = False
                        eig_req = self._greenMinEigThresh(edgeIdx)
                        if self._edgeMinEig[edgeIdx] < eig_req:
                            self._edgeMinEig[edgeIdx] = eig_req
                        self._edgeStabCm[edgeIdx] = 0.0
                        if isReportedEdge:
                            _LOG.info(
                                "[OnlineTrackerPositionEstimator] Edge %s verified unchanged "
                                "(relRms=%.3f, du=%.1f cm, minEig=%.1f)",
                                ed.name,
                                rel_rms,
                                du_max_m * 100.0,
                                ver_min_eig,
                            )
                    else:
                        self._resetEdgeForYawAlignedRelearn(
                            edgeIdx, self._boutLastCos, self._boutLastSin
                        )
                        if isReportedEdge:
                            _LOG.info(
                                "[OnlineTrackerPositionEstimator] Edge %s strap movement detected "
                                "(relRms=%.3f, du=%.1f cm, minEig=%.1f); re-learning from nominal",
                                ed.name,
                                rel_rms,
                                du_max_m * 100.0,
                                ver_min_eig,
                            )
                    if isReportedEdge:
                        self.lastSnapshot = self._buildSnapshot()

    def solveAndCheckGreen(self, tNowS: Optional[float] = None) -> StrapSnapshot:
        """Solve active and auxiliary edges via 6x6 Cholesky + eigendecomp and update GREEN flags."""
        t_now = self._elapsedS if tNowS is None else float(tNowS)
        all_locked_now = self.isLockedGreen()
        self._refreshBclsNoiseMatrices()

        np_mat6 = self._npMat6
        np_rhs6 = self._npRhs6
        np_x6 = self._npX6
        np_l6 = self._npL6
        bcls_g6 = self._bclsG6

        for ed in ALL_EDGES:
            e = ed.index
            if not self.isEdgeSolved(e):
                continue
            if self._edgeVerifying[e] or (
                self._edgeGreen[e] and (self._edgeVerifiedLock[e] or all_locked_now)
            ):
                continue
            r = self._rhs[e]
            pr = self._uPrior[e]
            lam = self._edgeLambda[e]
            self.prepareBclsDebiasedGram(ed)
            for i in range(6):
                np_rhs6[i] = r[i] + lam * pr[i]
                row_off = i * 6
                for j in range(6):
                    np_mat6[row_off + j] = bcls_g6[row_off + j] + (lam if i == j else 0.0)
            ok = ik_math.solveSpdCholeskyInPlace(6, np_mat6, np_rhs6, np_x6, np_l6)
            dst_on = self._uOnlineHat[e]
            if ok:
                for i in range(6):
                    dst_on[i] = float(np_x6[i])
            else:
                dst_on[:] = pr
            self._clampEdgeAnatomical(e, dst_on)

            if (e == 6 or e == 7) and (not self._edgeWarmTrusted[e]):
                a_idx = e - 6
                arm_nom = self._uMinimax[e]
                arm_r = self._armRhs[a_idx]
                self.prepareBclsDebiasedGram(ed, self._armGram[a_idx], self._armWeightedDt[a_idx])
                for i in range(6):
                    np_rhs6[i] = arm_r[i] + COLD_LAMBDA * arm_nom[i]
                    row_off = i * 6
                    for j in range(6):
                        np_mat6[row_off + j] = bcls_g6[row_off + j] + (
                            COLD_LAMBDA if i == j else 0.0
                        )
                ok_arm = ik_math.solveSpdCholeskyInPlace(6, np_mat6, np_rhs6, np_x6, np_l6)
                arm_dst = self._uHeadingArmOnlineHat[a_idx]
                if ok_arm:
                    for i in range(6):
                        arm_dst[i] = float(np_x6[i])
                else:
                    arm_dst[:] = arm_nom
                self._clampEdgeAnatomical(e, arm_dst)

            self._fuseEdgeWithCachedBg(e)

        # Solve CHEST->HEAD 3x3 (always COLD_LAMBDA)
        if not all_locked_now:
            np_mat3 = self._npMat3
            np_rhs3 = self._npRhs3
            np_x3 = self._npX3
            np_l3 = self._npL3
            g_ch = self._gramCh
            r_ch = self._rhsCh
            pr_ch = self._uChPrior
            for i in range(3):
                np_rhs3[i] = r_ch[i] + COLD_LAMBDA * pr_ch[i]
                row_off = i * 3
                for j in range(3):
                    np_mat3[row_off + j] = g_ch[row_off + j] + (COLD_LAMBDA if i == j else 0.0)
            ok_ch = ik_math.solveSpdCholeskyInPlace(3, np_mat3, np_rhs3, np_x3, np_l3)
            if ok_ch:
                self.uChHat[0] = float(np_x3[0])
                self.uChHat[1] = float(np_x3[1])
                self.uChHat[2] = float(np_x3[2])
            else:
                self.uChHat[:] = pr_ch
            self._clampVec3(self.uChHat, 0, 0.55)

        self._publishHeadingSnapshot()

        # Store snapshot in ring buffer
        slot = self._histWrite % HIST_CAP
        self._histTime[slot] = t_now
        h_buf = self._histU[slot]
        for e in range(self._totalEdges):
            h_buf[e * 6 : e * 6 + 6] = self._uHat[e]
        self._histWrite += 1
        if self._histCount < HIST_CAP:
            self._histCount += 1

        # Find most recent snapshot at least (STAB_WINDOW_S - 0.5) ago
        prev_slot = -1
        for back in range(1, self._histCount):
            idx = (self._histWrite - 1 - back + HIST_CAP * 16) % HIST_CAP
            if t_now - self._histTime[idx] >= STAB_WINDOW_S - 0.5:
                prev_slot = idx
                break

        all_g = True
        any_verifying = False
        b_eval = self._bclsEvalAsc
        for ed in ALL_EDGES:
            e = ed.index
            if not self.isEdgeSolved(e):
                continue
            is_rep = self.isEdgeActive(e)
            if self._edgeVerifying[e]:
                if is_rep:
                    any_verifying = True
                continue
            if self._edgeGreen[e] and (self._edgeVerifiedLock[e] or all_locked_now):
                continue
            self._computeBclsCheckEigenvalues(ed)
            min_eig = max(0.0, b_eval[0])
            self._edgeOnlineMinEig[e] = min_eig
            self._fuseEdgeWithCachedBg(e)
            if prev_slot >= 0:
                prev = self._histU[prev_slot]
                cur = self._uHat[e]
                off = e * 6
                dp = self._normDiff3(cur, 0, prev, off)
                dc = self._normDiff3(cur, 3, prev, off + 3)
                d_max_m = max(dp, dc)
            else:
                d_max_m = 9.99
            self._edgeStabCm[e] = d_max_m * 100.0
            if self._isTorsoEdge(e):
                cond_ok = (
                    b_eval[0] >= TORSO_SIGMA_MIN_THRESH
                    and b_eval[1] >= TORSO_EIG1_MIN_THRESH
                    and b_eval[3] >= TORSO_EIG3_MIN_THRESH
                )
            else:
                cond_ok = b_eval[0] >= SIGMA_MIN_THRESH
            if (not self._edgeGreen[e]) and cond_ok and d_max_m < STAB_THRESH_M:
                self._edgeGreen[e] = True
                self._edgeSuspectedSlip[e] = False
            if is_rep and not self._edgeGreen[e]:
                all_g = False

        if all_g and not any_verifying:
            self._sessionLockedGreen = True
            if not self._persistedAllGreen:
                exported = self.exportOffsetsMap()
                if isValidSavedStrapOffsets(exported):
                    self._persistedAllGreen = True
                    self._loggedPersistReject = False
                    if self._onAllGreenPersist is not None:
                        self._onAllGreenPersist(exported)
                elif not self._loggedPersistReject:
                    self._loggedPersistReject = True
                    _LOG.warning(
                        "[OnlineTrackerPositionEstimator] All edges GREEN, "
                        "but saved strap offset validation rejected persistence"
                    )

        if self._bgHasCachedRes and self._bgCachedMountEpoch == self.currentMountEpoch:
            self._publishHeadingSnapshot()

        snap = self._buildSnapshot()
        self.lastSnapshot = snap
        return snap

    def _bgFusionMinEigThresh(self, e: int) -> float:
        if e == 0 or e == 1 or e == EDGE_HIP_CHEST_DIRECT:
            return TORSO_SIGMA_MIN_THRESH
        return SIGMA_MIN_THRESH

    def applyBackgroundStrapEstimate(self, bgRes: Any) -> bool:
        """Fuse validated GREEN BackgroundReferenceResult into uHat via 6x6 SPD Cholesky."""
        if bgRes is None or not bool(bgRes.valid):
            return False
        mount_epoch = int(bgRes.mountEpoch)
        solve_seq = int(bgRes.solveSeq)
        if mount_epoch != self.currentMountEpoch or solve_seq < self._minAllowedBgSeq:
            return False
        if solve_seq == self._lastAppliedBgSeq:
            return False
        self._lastAppliedBgSeq = solve_seq
        self._bgHasCachedRes = True
        self._bgCachedMountEpoch = mount_epoch

        any_updated = False
        for ed in ALL_EDGES:
            e = ed.index
            if not self.isEdgeSolved(e):
                continue
            if e == 6 or e == 7:
                self._bgLastSlipClean[e] = False
                self._bgLastHasRhs[e] = False
                self._bgLastMinEig[e] = 0.0
                if not self._edgeVerifying[e]:
                    self._uHat[e][:] = self._uOnlineHat[e]
                    self._edgeMinEig[e] = self._edgeOnlineMinEig[e]
                    if not self._edgeWarmTrusted[e]:
                        self._uHeadingArmHat[e - 6][:] = self._uHeadingArmOnlineHat[e - 6]
                continue
            min_eig = float(bgRes.minEigBg[e])
            u_bg_src = bgRes.uBg[e]
            g_bg_src = bgRes.gBg[e]
            bg_ok = (
                bool(bgRes.slipCleanBg[e])
                and math.isfinite(min_eig)
                and min_eig >= self._bgFusionMinEigThresh(e)
                and (not self._edgeSuspectedSlip[e])
                and (not self._edgeVerifying[e])
                and self._isFiniteArray(u_bg_src, 6)
                and self._isFiniteArray(g_bg_src, 36)
            )
            if bg_ok:
                u_bg_list = [float(u_bg_src[i]) for i in range(6)]
                if self._bgHasPrevU[e]:
                    dp = self._normDiff3(u_bg_list, 0, self._bgLastPrevU[e], 0)
                    dc = self._normDiff3(u_bg_list, 3, self._bgLastPrevU[e], 3)
                    du_bg = max(dp, dc)
                else:
                    du_bg = 9.99
                self._bgLastUBg[e][:] = u_bg_list
                self._bgLastGBg[e][:] = [float(g_bg_src[i]) for i in range(36)]
                rhs_ok = bool(bgRes.hasRhsBg[e]) and self._isFiniteArray(bgRes.rhsBg[e], 6)
                if rhs_ok:
                    rhs_src = bgRes.rhsBg[e]
                    self._bgLastRhsBg[e][:] = [float(rhs_src[i]) for i in range(6)]
                self._bgLastHasRhs[e] = rhs_ok
                self._bgLastMinEig[e] = min_eig
                self._bgLastSlipClean[e] = True
                self._fuseEdgeWithCachedBg(e)
                if (
                    (not self._edgeGreen[e])
                    and self._bgHasPrevU[e]
                    and du_bg < STAB_THRESH_M
                    and min_eig >= self._greenMinEigThresh(e)
                ):
                    self._edgeGreen[e] = True
                    self._edgeSuspectedSlip[e] = False
                    self._edgeStabCm[e] = min(self._edgeStabCm[e], du_bg * 100.0)
                self._bgLastPrevU[e][:] = u_bg_list
                self._bgHasPrevU[e] = True
                any_updated = True
            else:
                self._bgLastSlipClean[e] = False
                self._bgLastHasRhs[e] = False
                self._bgLastMinEig[e] = 0.0
                if not self._edgeVerifying[e]:
                    self._uHat[e][:] = self._uOnlineHat[e]
                    self._edgeMinEig[e] = self._edgeOnlineMinEig[e]
                    if (e == 6 or e == 7) and (not self._edgeWarmTrusted[e]):
                        self._uHeadingArmHat[e - 6][:] = self._uHeadingArmOnlineHat[e - 6]

        self._publishHeadingSnapshot()
        if any_updated:
            self.lastSnapshot = self._buildSnapshot()
        return any_updated

    def clearBackgroundState(self) -> None:
        """Clear cached BackgroundReferenceEstimator fusion state and revert to online estimates."""
        self._lastAppliedBgSeq = -1
        self._bgHasCachedRes = False
        self._bgCachedMountEpoch = -1
        self._bgLastSlipClean = [False] * self._totalEdges
        self._bgLastHasRhs = [False] * self._totalEdges
        self._bgLastMinEig = [0.0] * self._totalEdges
        self._bgHasPrevU = [False] * self._totalEdges
        for ed in ALL_EDGES:
            e = ed.index
            if self.isEdgeSolved(e) and not self._edgeVerifying[e]:
                self._fuseEdgeWithCachedBg(e)
        self._publishHeadingSnapshot()
        self.lastSnapshot = self._buildSnapshot()

    def _fuseEdgeWithCachedBg(self, e: int) -> None:
        can_fuse = (
            e != 6
            and e != 7
            and self._bgHasCachedRes
            and self._bgCachedMountEpoch == self.currentMountEpoch
            and self._bgLastSlipClean[e]
            and self._bgLastMinEig[e] >= self._bgFusionMinEigThresh(e)
            and (not self._edgeSuspectedSlip[e])
            and (not self._edgeVerifying[e])
        )
        if not can_fuse:
            self._uHat[e][:] = self._uOnlineHat[e]
            self._edgeMinEig[e] = self._edgeOnlineMinEig[e]
            if (e == 6 or e == 7) and not self._edgeWarmTrusted[e]:
                self._uHeadingArmHat[e - 6][:] = self._uHeadingArmOnlineHat[e - 6]
            return

        eig_lv = max(0.0, self._edgeOnlineMinEig[e])
        g_bg = self._bgLastGBg[e]
        u_bg = self._bgLastUBg[e]
        use_rhs = self._edgeWarmTrusted[e] and self._bgLastHasRhs[e]
        rhs_bg = self._bgLastRhsBg[e]
        is_leg_edge = 2 <= e <= 5
        if use_rhs:
            w_online = max(eig_lv, WARM_LAMBDA)
        elif e == 0:
            w_online = max(eig_lv, 15.0)
        elif is_leg_edge:
            w_online = max(eig_lv, 20.0)
        else:
            w_online = eig_lv

        if is_leg_edge and eig_lv >= SIGMA_MIN_THRESH:
            max_diag = self._bgLastMinEig[e]
            for i in range(6):
                d = g_bg[i * 6 + i]
                if math.isfinite(d) and d > max_diag:
                    max_diag = d
            bg_scale = ((0.5 * eig_lv) / max_diag) if max_diag > 0.5 * eig_lv else 1.0
        else:
            bg_scale = 1.0

        if self._solvePrecisionWeighted6(
            self._uOnlineHat[e], w_online, u_bg, g_bg, use_rhs, rhs_bg, self._bgUClamped, bg_scale
        ):
            self._clampEdgeAnatomical(e, self._bgUClamped)
            self._uHat[e][:] = self._bgUClamped
            self._edgeMinEig[e] = eig_lv + self._bgLastMinEig[e] * bg_scale
        else:
            self._uHat[e][:] = self._uOnlineHat[e]
            self._edgeMinEig[e] = self._edgeOnlineMinEig[e]

    def _solvePrecisionWeighted6(
        self,
        uOn: list[float],
        wOn: float,
        uBg: list[float],
        gBg: list[float],
        useRhs: bool,
        rhsBg: list[float],
        out6: list[float],
        bgScale: float = 1.0,
    ) -> bool:
        mat6 = self._npBgMat6
        rhs6 = self._npBgRhs6
        sol6 = self._npBgSol6
        l6 = self._npBgL6
        for i in range(6):
            rhs_val = wOn * uOn[i]
            i_off = i * 6
            if useRhs:
                for j in range(6):
                    gij = 0.5 * (gBg[i_off + j] + gBg[j * 6 + i]) * bgScale
                    mat6[i_off + j] = gij + ((wOn + 1e-4) if i == j else 0.0)
                rhs_val += rhsBg[i] * bgScale
            else:
                for j in range(6):
                    gij = 0.5 * (gBg[i_off + j] + gBg[j * 6 + i]) * bgScale
                    mat6[i_off + j] = gij + ((wOn + 1e-4) if i == j else 0.0)
                    rhs_val += gij * uBg[j]
            rhs6[i] = rhs_val
        if not ik_math.solveSpdCholeskyInPlace(6, mat6, rhs6, sol6, l6):
            return False
        for i in range(6):
            v = float(sol6[i])
            if not math.isfinite(v):
                return False
            out6[i] = v
        return True

    @staticmethod
    def _isFiniteArray(arr: Any, n: int) -> bool:
        if arr is None or len(arr) < n:
            return False
        for i in range(n):
            if not math.isfinite(float(arr[i])):
                return False
        return True

    def _buildSnapshot(self) -> StrapSnapshot:
        edges_list: list[EdgeStatusSnapshot] = []
        slip_list: list[str] = []
        ng = 0
        n_active = 0
        for ed in ALL_EDGES:
            e = ed.index
            if not self.isEdgeActive(e):
                continue
            n_active += 1
            if self._edgeGreen[e]:
                ng += 1
            if self._edgeSuspectedSlip[e]:
                slip_list.append(ed.name)
            uh = self._uHat[e]
            edges_list.append(
                EdgeStatusSnapshot(
                    name=ed.name,
                    green=self._edgeGreen[e],
                    minEig=self._edgeMinEig[e],
                    stabCm=self._edgeStabCm[e],
                    up=[uh[0], uh[1], uh[2]],
                    uc=[uh[3], uh[4], uh[5]],
                )
            )
        return StrapSnapshot(
            enabled=self.enabled,
            warmStarted=self.warmStarted,
            waitingForReset=not self.hasCleanReset,
            allGreen=(n_active > 0 and ng == n_active),
            nGreen=ng,
            tAccumS=self.tAccumS,
            warmupRemainingS=self._warmupRemainingS,
            edges=edges_list,
            suspectedSlipEdges=slip_list,
        )

    def _clampEdgeAnatomical(self, e: int, u: list[float]) -> None:
        _clamp_edge_anatomical_static(
            e,
            u,
            self._boneHipLen,
            self._boneLCh,
            self._boneUpperLegLen,
            self._boneLowerLegLen,
            self._boneUpperArmLen,
        )

    @staticmethod
    def _clampVec3(v: list[float], off: int, maxNorm: float) -> None:
        _clamp_vec3_static(v, off, maxNorm)

    @staticmethod
    def _normDiff3(
        a: Sequence[float],
        aOff: int,
        b: Sequence[float],
        bOff: int,
    ) -> float:
        dx = a[aOff] - b[bOff]
        dy = a[aOff + 1] - b[bOff + 1]
        dz = a[aOff + 2] - b[bOff + 2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _evaluateBoutInnovation(self, e: int, minY2: float, uCur: list[float]) -> bool:
        hat_theta = self._solveBoutOptimalYaw(e, self._uNominal[e], uCur)
        c_hat = math.cos(hat_theta)
        s_hat = math.sin(hat_theta)
        aligned_y2 = self._evalAlignedY2(e, c_hat, s_hat)
        if aligned_y2 < minY2:
            return False
        self._buildAlignedGram6(e, c_hat, s_hat, self._boutG6)
        min_eig = max(0.0, self._symmetricMinEigenvalue6(self._boutG6))
        if min_eig < VERIFY_MIN_EIG:
            return False
        aligned_r2 = self._evalAlignedR2(e, c_hat, s_hat, uCur)
        self._boutLastRelRms = math.sqrt(aligned_r2 / aligned_y2)
        self._buildAlignedInnovRhs6(e, c_hat, s_hat, uCur, self._boutB6)
        np_mat6 = self._npMat6
        np_rhs6 = self._npRhs6
        np_x6 = self._npX6
        np_l6 = self._npL6
        bg6 = self._boutG6
        bb6 = self._boutB6
        for i in range(6):
            np_rhs6[i] = bb6[i]
            row_off = i * 6
            for j in range(6):
                np_mat6[row_off + j] = bg6[row_off + j] + (COLD_LAMBDA if i == j else 0.0)
        ik_math.solveSpdCholeskyInPlace(6, np_mat6, np_rhs6, np_x6, np_l6)
        x0, x1, x2, x3, x4, x5 = (
            float(np_x6[0]),
            float(np_x6[1]),
            float(np_x6[2]),
            float(np_x6[3]),
            float(np_x6[4]),
            float(np_x6[5]),
        )
        du_p = math.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
        du_c = math.sqrt(x3 * x3 + x4 * x4 + x5 * x5)
        self._boutLastDuM = max(du_p, du_c)
        self._boutLastMinEig = min_eig
        self._boutLastCos = c_hat
        self._boutLastSin = s_hat
        self._clearEdgeBoutStats(e)
        self._gram[e] = [0.0] * 36
        self._rhs[e] = [0.0] * 6
        self._edgeWeightedDt[e] = 0.0
        return True

    def _resetEdgeForYawAlignedRelearn(self, e: int, cHat: float, sHat: float) -> None:
        self._edgeVerifying[e] = False
        self._edgeVerifiedLock[e] = False
        self._edgeGreen[e] = False
        self._edgeWarmTrusted[e] = False
        self._edgeOnlineMinEig[e] = 0.0
        self._edgeMinEig[e] = 0.0
        self._edgeStabCm[e] = 999.0
        self._edgeLambda[e] = COLD_LAMBDA
        self._edgeWeightedDt[e] = 0.0
        self._bgLastSlipClean[e] = False
        self._bgLastHasRhs[e] = False
        self._bgLastMinEig[e] = 0.0
        self._bgHasPrevU[e] = False
        nom = self._uNominal[e]
        self._uPrior[e][:] = nom
        self._uOnlineHat[e][:] = nom
        self._uHat[e][:] = nom
        if e == 6 or e == 7:
            a_idx = e - 6
            mm = self._uMinimax[e]
            self._uHeadingArmOnlineHat[a_idx][:] = mm
            self._uHeadingArmHat[a_idx][:] = mm
            self._armGram[a_idx] = [0.0] * 36
            self._armRhs[a_idx] = [0.0] * 6
            self._armWeightedDt[a_idx] = 0.0
        if cHat < 0.97815:
            self._resetEdgeYawAlign(e, cHat, sHat, weight=4.0, active=True)
        else:
            self._resetEdgeYawAlign(e, active=True)
        self._publishHeadingSnapshot()

    def _accumulateBoutStats(self, e: int, dt: float) -> None:
        ppp = self._boutPpp[e]
        pcc = self._boutPcc[e]
        by = self._boutBy[e]
        bxz = self._boutBxz[e]
        bjxz = self._boutBjxz[e]
        xp = self._boutXp
        xc = self._boutXc
        for i in range(4):
            px0 = xp[i]
            py0 = xp[4 + i]
            pz0 = xp[8 + i]
            cx0 = xc[i]
            cy0 = xc[4 + i]
            cz0 = xc[8 + i]
            i4 = i * 4
            for j in range(i, 4):
                vpp = dt * (px0 * xp[j] + py0 * xp[4 + j] + pz0 * xp[8 + j])
                vcc = dt * (cx0 * xc[j] + cy0 * xc[4 + j] + cz0 * xc[8 + j])
                ppp[i4 + j] += vpp
                pcc[i4 + j] += vcc
                if j != i:
                    ppp[j * 4 + i] += vpp
                    pcc[j * 4 + i] += vcc
            for j in range(4):
                cxj = xc[j]
                cyj = xc[4 + j]
                czj = xc[8 + j]
                idx = i4 + j
                by[idx] += dt * (py0 * cyj)
                bxz[idx] += dt * (px0 * cxj + pz0 * czj)
                bjxz[idx] += dt * (px0 * czj - pz0 * cxj)

    @staticmethod
    def _bilinear4(
        m: list[float],
        u0: float,
        u1: float,
        u2: float,
        u3: float,
        v0: float,
        v1: float,
        v2: float,
        v3: float,
    ) -> float:
        return (
            u0 * (m[0] * v0 + m[1] * v1 + m[2] * v2 + m[3] * v3)
            + u1 * (m[4] * v0 + m[5] * v1 + m[6] * v2 + m[7] * v3)
            + u2 * (m[8] * v0 + m[9] * v1 + m[10] * v2 + m[11] * v3)
            + u3 * (m[12] * v0 + m[13] * v1 + m[14] * v2 + m[15] * v3)
        )

    def _evalAlignedY2(self, e: int, c: float, s: float) -> float:
        sum_y2 = (
            self._boutPpp[e][0]
            + self._boutPcc[e][0]
            - 2.0 * (self._boutBy[e][0] + c * self._boutBxz[e][0] + s * self._boutBjxz[e][0])
        )
        return max(0.0, sum_y2)

    def _evalAlignedR2(self, e: int, c: float, s: float, u: list[float]) -> float:
        u0, u1, u2, u3, u4, u5 = u[0], u[1], u[2], u[3], u[4], u[5]
        pp = self._bilinear4(self._boutPpp[e], 1.0, u0, u1, u2, 1.0, u0, u1, u2)
        cc = self._bilinear4(self._boutPcc[e], 1.0, u3, u4, u5, 1.0, u3, u4, u5)
        cy = self._bilinear4(self._boutBy[e], 1.0, u0, u1, u2, 1.0, u3, u4, u5)
        cxz = self._bilinear4(self._boutBxz[e], 1.0, u0, u1, u2, 1.0, u3, u4, u5)
        cjxz = self._bilinear4(self._boutBjxz[e], 1.0, u0, u1, u2, 1.0, u3, u4, u5)
        return max(0.0, pp + cc - 2.0 * (cy + c * cxz + s * cjxz))

    def _buildAlignedGram6(self, e: int, c: float, s: float, gOut: list[float]) -> None:
        ppp = self._boutPpp[e]
        pcc = self._boutPcc[e]
        by = self._boutBy[e]
        bxz = self._boutBxz[e]
        bjxz = self._boutBjxz[e]
        for a in range(3):
            ar = a + 1
            for b in range(3):
                br = b + 1
                idx = ar * 4 + br
                gOut[a * 6 + b] = ppp[idx]
                gOut[(3 + a) * 6 + (3 + b)] = pcc[idx]
                pc = -(by[idx] + c * bxz[idx] + s * bjxz[idx])
                gOut[a * 6 + (3 + b)] = pc
                gOut[(3 + b) * 6 + a] = pc

    def _buildAlignedColdRhs6(self, e: int, c: float, s: float, rOut: list[float]) -> None:
        ppp = self._boutPpp[e]
        pcc = self._boutPcc[e]
        by = self._boutBy[e]
        bxz = self._boutBxz[e]
        bjxz = self._boutBjxz[e]
        for a in range(3):
            p_idx = (a + 1) * 4
            rOut[a] = (by[p_idx] + c * bxz[p_idx] + s * bjxz[p_idx]) - ppp[p_idx]
            c_idx = a + 1
            rOut[3 + a] = (by[c_idx] + c * bxz[c_idx] + s * bjxz[c_idx]) - pcc[c_idx]

    def _buildAlignedInnovRhs6(
        self,
        e: int,
        c: float,
        s: float,
        u: list[float],
        rOut: list[float],
    ) -> None:
        self._buildAlignedColdRhs6(e, c, s, rOut)
        bg6 = self._boutG6
        for i in range(6):
            row_off = i * 6
            gu = (
                bg6[row_off + 0] * u[0]
                + bg6[row_off + 1] * u[1]
                + bg6[row_off + 2] * u[2]
                + bg6[row_off + 3] * u[3]
                + bg6[row_off + 4] * u[4]
                + bg6[row_off + 5] * u[5]
            )
            rOut[i] -= gu

    def _solveBoutOptimalYaw(self, e: int, uNomE: list[float], uCurE: list[float]) -> float:
        best_obj = math.inf
        best_c = 1.0
        best_s = 0.0
        np_mat6 = self._npMat6
        np_rhs6 = self._npRhs6
        np_x6 = self._npX6
        np_l6 = self._npL6
        bg6 = self._boutG6
        bb6 = self._boutB6
        bu6 = self._boutU6

        for seed_idx in range(2):
            u_seed = uNomE if seed_idx == 0 else uCurE
            a0 = self._bilinear4(
                self._boutBxz[e], 1.0, u_seed[0], u_seed[1], u_seed[2], 1.0, u_seed[3], u_seed[4], u_seed[5]
            )
            b0 = self._bilinear4(
                self._boutBjxz[e], 1.0, u_seed[0], u_seed[1], u_seed[2], 1.0, u_seed[3], u_seed[4], u_seed[5]
            )
            n0 = math.hypot(a0, b0)
            c = (a0 / n0) if n0 > 1e-9 else 1.0
            s = (b0 / n0) if n0 > 1e-9 else 0.0
            for _it in range(4):
                self._buildAlignedGram6(e, c, s, bg6)
                self._buildAlignedColdRhs6(e, c, s, bb6)
                for i in range(6):
                    np_rhs6[i] = bb6[i] + COLD_LAMBDA * uNomE[i]
                    row_off = i * 6
                    for j in range(6):
                        np_mat6[row_off + j] = bg6[row_off + j] + (COLD_LAMBDA if i == j else 0.0)
                ok_sol = ik_math.solveSpdCholeskyInPlace(6, np_mat6, np_rhs6, np_x6, np_l6)
                if ok_sol:
                    for i in range(6):
                        bu6[i] = float(np_x6[i])
                else:
                    bu6[:] = uNomE
                self._clampEdgeAnatomical(e, bu6)
                a1 = self._bilinear4(
                    self._boutBxz[e], 1.0, bu6[0], bu6[1], bu6[2], 1.0, bu6[3], bu6[4], bu6[5]
                )
                b1 = self._bilinear4(
                    self._boutBjxz[e], 1.0, bu6[0], bu6[1], bu6[2], 1.0, bu6[3], bu6[4], bu6[5]
                )
                n1 = math.hypot(a1, b1)
                if n1 > 1e-9:
                    c = a1 / n1
                    s = b1 / n1
            pri_sq = 0.0
            for i in range(6):
                d = bu6[i] - uNomE[i]
                pri_sq += d * d
            obj = self._evalAlignedR2(e, c, s, bu6) + COLD_LAMBDA * pri_sq
            if obj < best_obj:
                best_obj = obj
                best_c = c
                best_s = s
        return math.atan2(best_s, best_c)

    @staticmethod
    def _isTorsoEdge(e: int) -> bool:
        return e == 0 or e == 1 or e == EDGE_HIP_CHEST_DIRECT

    def _greenMinEigThresh(self, e: int) -> float:
        return TORSO_SIGMA_MIN_THRESH if self._isTorsoEdge(e) else SIGMA_MIN_THRESH

    def _refreshBclsNoiseMatrices(self) -> None:
        for t in range(NUM_TRACKERS):
            dst = self._bclsSigK[t]
            qd = self._quietDt[t]
            if qd >= BCLS_MIN_QUIET_DT_S:
                src = self._quietKtk[t]
                inv_qd = 1.0 / qd
                for i in range(9):
                    dst[i] = src[i] * inv_qd
            else:
                for i in range(9):
                    dst[i] = BCLS_DEFAULT_SIGMA_K if (i == 0 or i == 4 or i == 8) else 0.0

    def _computeCauchy4Weight(
        self,
        uVec: list[float],
        dScale: float,
        snrDt: float,
        writeResidual: bool,
    ) -> float:
        ae = self._aEdge
        ye = self._yEdge
        re = self._rEdge
        u0, u1, u2, u3, u4, u5 = uVec[0], uVec[1], uVec[2], uVec[3], uVec[4], uVec[5]
        dr0 = ye[0] - (ae[0] * u0 + ae[1] * u1 + ae[2] * u2 + ae[3] * u3 + ae[4] * u4 + ae[5] * u5)
        dr1 = ye[1] - (ae[6] * u0 + ae[7] * u1 + ae[8] * u2 + ae[9] * u3 + ae[10] * u4 + ae[11] * u5)
        dr2 = ye[2] - (ae[12] * u0 + ae[13] * u1 + ae[14] * u2 + ae[15] * u3 + ae[16] * u4 + ae[17] * u5)
        if writeResidual:
            re[0] = dr0
            re[1] = dr1
            re[2] = dr2
        r_sq = dr0 * dr0 + dr1 * dr1 + dr2 * dr2
        ratio_sq = r_sq / (dScale * dScale)
        return snrDt / (1.0 + ratio_sq * ratio_sq)

    def _accumulateEdgeGram6(self, g: list[float], r: list[float], dtW: float) -> None:
        a00, a01, a02, a03, a04, a05, a10, a11, a12, a13, a14, a15, a20, a21, a22, a23, a24, a25 = self._aEdge
        y0, y1, y2 = self._yEdge
        wy0 = dtW * y0
        wy1 = dtW * y1
        wy2 = dtW * y2
        r[0] += a00 * wy0 + a10 * wy1 + a20 * wy2
        r[1] += a01 * wy0 + a11 * wy1 + a21 * wy2
        r[2] += a02 * wy0 + a12 * wy1 + a22 * wy2
        r[3] += a03 * wy0 + a13 * wy1 + a23 * wy2
        r[4] += a04 * wy0 + a14 * wy1 + a24 * wy2
        r[5] += a05 * wy0 + a15 * wy1 + a25 * wy2

        w00 = dtW * a00
        w10 = dtW * a10
        w20 = dtW * a20
        g[0] += w00 * a00 + w10 * a10 + w20 * a20
        v = w00 * a01 + w10 * a11 + w20 * a21
        g[1] += v
        g[6] += v
        v = w00 * a02 + w10 * a12 + w20 * a22
        g[2] += v
        g[12] += v
        v = w00 * a03 + w10 * a13 + w20 * a23
        g[3] += v
        g[18] += v
        v = w00 * a04 + w10 * a14 + w20 * a24
        g[4] += v
        g[24] += v
        v = w00 * a05 + w10 * a15 + w20 * a25
        g[5] += v
        g[30] += v

        w01 = dtW * a01
        w11 = dtW * a11
        w21 = dtW * a21
        g[7] += w01 * a01 + w11 * a11 + w21 * a21
        v = w01 * a02 + w11 * a12 + w21 * a22
        g[8] += v
        g[13] += v
        v = w01 * a03 + w11 * a13 + w21 * a23
        g[9] += v
        g[19] += v
        v = w01 * a04 + w11 * a14 + w21 * a24
        g[10] += v
        g[25] += v
        v = w01 * a05 + w11 * a15 + w21 * a25
        g[11] += v
        g[31] += v

        w02 = dtW * a02
        w12 = dtW * a12
        w22 = dtW * a22
        g[14] += w02 * a02 + w12 * a12 + w22 * a22
        v = w02 * a03 + w12 * a13 + w22 * a23
        g[15] += v
        g[20] += v
        v = w02 * a04 + w12 * a14 + w22 * a24
        g[16] += v
        g[26] += v
        v = w02 * a05 + w12 * a15 + w22 * a25
        g[17] += v
        g[32] += v

        w03 = dtW * a03
        w13 = dtW * a13
        w23 = dtW * a23
        g[21] += w03 * a03 + w13 * a13 + w23 * a23
        v = w03 * a04 + w13 * a14 + w23 * a24
        g[22] += v
        g[27] += v
        v = w03 * a05 + w13 * a15 + w23 * a25
        g[23] += v
        g[33] += v

        w04 = dtW * a04
        w14 = dtW * a14
        w24 = dtW * a24
        g[28] += w04 * a04 + w14 * a14 + w24 * a24
        v = w04 * a05 + w14 * a15 + w24 * a25
        g[29] += v
        g[34] += v

        g[35] += dtW * (a05 * a05 + a15 * a15 + a25 * a25)

    def _buildEdgeNoiseBias6(self, ed: EdgeDef, wDt: Optional[float] = None) -> None:
        w = self._edgeWeightedDt[ed.index] if wDt is None else float(wDt)
        b6 = self._bclsBias6
        for i in range(36):
            b6[i] = 0.0
        sig_p = self._bclsSigK[ed.parent]
        sig_c = self._bclsSigK[ed.child]
        for i in range(3):
            for j in range(3):
                b6[i * 6 + j] = w * sig_p[i * 3 + j]
                b6[(3 + i) * 6 + (3 + j)] = w * sig_c[i * 3 + j]

    def _decomposeRawMinusBias(self, g: list[float]) -> bool:
        b6 = self._bclsBias6
        diff = self._npDiff6
        for idx in range(36):
            diff[idx] = g[idx] - b6[idx]
        if not ik_math.cyclicJacobiSymmetric(
            6, diff, 0, self._npEigs6, self._npWorkA36, self._npV36, ascending=True
        ):
            return False
        # Kotlin OnlineTrackerPositionEstimator Rayleigh diag v_k^T G v_k -> NumPy einsum
        v_mat = self._npV36.reshape((6, 6))
        g_mat = np.asarray(g, dtype=np.float64).reshape((6, 6))
        raw_diag = np.einsum("ik,ij,jk->k", v_mat, g_mat, v_mat)
        rd = self._bclsRawDiag
        for k in range(6):
            val = float(raw_diag[k])
            rd[k] = val if val > 0.0 else 0.0
        return True

    def prepareBclsDebiasedGram(
        self,
        ed: EdgeDef,
        g: Optional[list[float]] = None,
        wDt: Optional[float] = None,
    ) -> None:
        """Compute causal quiet-calibrated BCLS debiased 6x6 Gram into ``_bclsG6``."""
        g_use = self._gram[ed.index] if g is None else g
        w_use = self._edgeWeightedDt[ed.index] if wDt is None else float(wDt)
        if w_use <= 1e-6:
            self._bclsG6[:] = g_use
            return
        self._buildEdgeNoiseBias6(ed, w_use)
        me_raw = self._symmetricExtremeEigenvalue6(g_use, wantMax=False)
        me_bias = self._symmetricExtremeEigenvalue6(self._bclsBias6, wantMax=True)
        if me_raw <= 2.0 * me_bias or not self._decomposeRawMinusBias(g_use):
            self._bclsG6[:] = g_use
            return
        eigs = self._npEigs6
        rd = self._bclsRawDiag
        et = self._bclsEigTmp
        for k in range(6):
            et[k] = max(float(eigs[k]), BCLS_RAW_FLOOR_FRAC * rd[k])
        # Kotlin OnlineTrackerPositionEstimator V * diag(et) * V^T -> NumPy matmul
        v_mat = self._npV36.reshape((6, 6))
        rebuilt = (v_mat * np.asarray(et, dtype=np.float64)) @ v_mat.T
        rebuilt = 0.5 * (rebuilt + rebuilt.T)
        self._bclsG6[:] = rebuilt.ravel().tolist()

    def _computeBclsCheckEigenvalues(self, ed: EdgeDef) -> None:
        g = self._gram[ed.index]
        b_eval = self._bclsEvalAsc
        if self._edgeWeightedDt[ed.index] <= 1e-6:
            self._npSym6[:] = g
            if ik_math.cyclicJacobiSymmetric(
                6, self._npSym6, 0, self._npEigs6, self._npWorkA36, outVFlat=None, ascending=True
            ):
                for k in range(6):
                    v = float(self._npEigs6[k])
                    b_eval[k] = v if v > 0.0 else 0.0
            else:
                for k in range(6):
                    b_eval[k] = 0.0
            return
        self._buildEdgeNoiseBias6(ed)
        if not self._decomposeRawMinusBias(g):
            for k in range(6):
                b_eval[k] = 0.0
            return
        eigs = self._npEigs6
        rd = self._bclsRawDiag
        for k in range(6):
            b_eval[k] = _clamp(float(eigs[k]), 0.0, rd[k])
        b_eval.sort()

    def _symmetricExtremeEigenvalue6(self, sym: list[float], wantMax: bool) -> float:
        self._npSym6[:] = sym
        if not ik_math.cyclicJacobiSymmetric(
            6, self._npSym6, 0, self._npEigs6, self._npWorkA36, outVFlat=None, ascending=True
        ):
            return 0.0
        return float(self._npEigs6[5] if wantMax else self._npEigs6[0])

    def _symmetricMinEigenvalue6(self, sym: list[float]) -> float:
        return self._symmetricExtremeEigenvalue6(sym, wantMax=False)


__all__ = [
    "ALL_EDGES",
    "ANAT_AXIAL_FRAC",
    "AUX_E8_POST_LOCK_GRACE_S",
    "BCLS_DEFAULT_SIGMA_K",
    "BCLS_MIN_QUIET_DT_S",
    "BCLS_QUIET_K_FROB_MAX",
    "BCLS_RAW_FLOOR_FRAC",
    "CAUCHY_EDGE_LEN_COEFF",
    "CAUCHY_FLOOR_MPS2",
    "CAUCHY_Y_ALPHA",
    "CHANNELS_PER_TRACKER",
    "COLD_LAMBDA",
    "COM_HP_FC_HZ",
    "COM_HP_WC",
    "COM_LP_FC_HZ",
    "COM_LP_WC",
    "COM_LP_WC2",
    "COM_WARMUP_S",
    "E0_DISTURB_COOLDOWN_S",
    "E0_NON_UPRIGHT_WEIGHT",
    "EDGES",
    "EDGE_HIP_CHEST",
    "EDGE_HIP_CHEST_DIRECT",
    "EdgeDef",
    "EdgeSnapshot",
    "EdgeStatusSnapshot",
    "FC_HZ",
    "HIST_CAP",
    "MAX_ACC_MPS2",
    "MAX_AGE_MS",
    "MAX_DT_S",
    "MAX_K_FROB",
    "MAX_LEVER_M",
    "MAX_SAVED_LEVER_NORM_M",
    "MAX_SAVED_RADIAL_M",
    "MIN_EDGE_K_FROB",
    "MOUNT_ROT_APPLY_MIN_DEG",
    "MOUNT_ROT_INVALIDATE_DEG",
    "NUM_EDGES",
    "NUM_TRACKERS",
    "OnlineTrackerPositionEstimator",
    "RESET_WARMUP_S",
    "ROLE_NAMES",
    "SIGMA_MIN_THRESH",
    "SLIP_BOUT_EXC_S",
    "SLIP_BOUT_MIN_Y2",
    "SLIP_BOUT_SEP_S",
    "SLIP_CONSECUTIVE_BOUTS",
    "SLIP_MAX_DU_M",
    "SLIP_MAX_REL_RMS",
    "SLIP_MIN_REL_RMS_FOR_DU",
    "STAB_THRESH_M",
    "STAB_WINDOW_S",
    "STALE_RECOVERY_WARMUP_S",
    "StrapSnapshot",
    "TORSO_CO_MOVE_K_MIN",
    "TORSO_EIG1_MIN_THRESH",
    "TORSO_EIG3_MIN_THRESH",
    "TORSO_K_FROB_FULL",
    "TORSO_K_FROB_MIN",
    "TORSO_SIGMA_MIN_THRESH",
    "TOTAL_EDGE_SLOTS",
    "VERIFY_MAX_DU_M",
    "VERIFY_MAX_REL_RMS",
    "VERIFY_MIN_EIG",
    "VERIFY_MIN_EXC_S",
    "VERIFY_MIN_Y2",
    "VERIFY_MIN_Y_MPS2",
    "VERIFY_REL_DU_GATE_M",
    "WARM_LAMBDA",
    "WC",
    "WC2",
    "buildAnatColdPriors",
    "isValidSavedStrapOffsets",
    "solveBatchZpSvf4WarmStart",
    "solveBatchZpSvf4WarmStartStreaming",
]
