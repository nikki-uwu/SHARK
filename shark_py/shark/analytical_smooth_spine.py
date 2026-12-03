"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine``.

Pure-Python scalar FP64 closed-form 3D Constant-Arc-Length Cosserat Spine Curve
(``M2c``) plus legacy 1D ``Sig28`` sagittal pitch deltas (for proportions
calibration) and ``FloorDamper`` / tucked-crouch gating.

Key properties mirrored 1-to-1 from ``AnalyticalSmoothSpine.kt`` (1,451 L):
- Zero neural weights, zero per-tick NumPy/heap allocations, idle fast-exit.
- Compliance-weighted 3D C^1 cubic Hermite spline on S^2 with 2-point
  Gauss-Legendre bone quadrature:
  - S-bow branch: componentwise Fritsch-Carlson monotone PCHIP tangents
    (``comp=(1, 1, 1.3, 1.2)``).
  - C-lean branch: thoracic-stiff Catmull-Rom spline
    (``comp=(1, 1.5, 0.35, 1.5)``).
- Synthesized 6T (``HIP + CHEST``, no ``WAIST``) 4th lumbar knot
  ``slerp(CHEST, HIP, 0.06 + 0.35 * wC)``.
- Bottom-up C^2 anatomical soft curvature limits:
  ``Lumbar(42, 16)``, ``LowerThor(28, 14)``, ``UpperThor(26, 14)``,
  ``Cervical(52, 20)`` deg.
- 3D posture gate (``gNotLying`` with shin-aware ``shUp`` guard, chair
  suppression), knee-bend tucked-crouch damper, ``FloorDamper`` state, and
  20 ms causal EMA.
- Rigid-bone FK application via ``Bone.setRotationRaw`` (0.000000 mm bone
  stretch) and ``chestTrackerBone.setRotation`` for ``rotationOffset`` parity,
  with pre-Pass-1 constraint save/restore hooks.
"""
from __future__ import annotations

import logging
import math
import struct
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..slimevr.bone import Bone
from ..slimevr.math_quat import Quaternion, Vector3

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants matching IkDefaults & AnalyticalSmoothSpine.kt companion object
# ---------------------------------------------------------------------------

SPINE_OUT_DIM: int = 12
OUT_DIM: int = SPINE_OUT_DIM
SLERP_TAU_S: float = 0.020
DEG_TO_RAD: float = math.pi / 180.0
RAD_TO_DEG: float = 180.0 / math.pi
INV_SQRT3: float = 0.5773502691896257

DEFAULT_BONE_LENGTHS_5: tuple[float, float, float, float, float] = (
    0.07949,
    0.19991,
    0.19991,
    0.18464,
    0.041122817,
)

_ZEROS_12: tuple[float, ...] = (0.0,) * OUT_DIM
_ZEROS_16: tuple[float, ...] = (0.0,) * 16


# ---------------------------------------------------------------------------
# Scalar math helpers (companion object & zero-alloc internal primitives)
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def smoothstep(u: float) -> float:
    """Cubic Hermite smoothstep on ``[0, 1]`` (``AnalyticalSmoothSpine.kt:62-65``)."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def sigmoid(x: float) -> float:
    """Clamped logistic sigmoid on ``[-40, 40]`` (``AnalyticalSmoothSpine.kt:67-70``)."""
    if x < -40.0:
        c = -40.0
    elif x > 40.0:
        c = 40.0
    else:
        c = x
    return 1.0 / (1.0 + math.exp(-c))


def softplus(x: float) -> float:
    """Overflow-safe softplus ``ln(1 + exp(x))`` (``AnalyticalSmoothSpine.kt:72``)."""
    return math.log(1.0 + math.exp(-abs(x))) + (x if x > 0.0 else 0.0)


def xAxisQuat(angleRad: float) -> Quaternion:
    """Pure +X rotation quaternion (``AnalyticalSmoothSpine.kt:145-148``)."""
    half = 0.5 * float(angleRad)
    return Quaternion(math.cos(half), math.sin(half), 0.0, 0.0)


def _pchip_slope(h0: float, h1: float, s0: float, s1: float) -> float:
    """Fritsch-Carlson monotone PCHIP interior slope (``AnalyticalSmoothSpine.kt:150-158``)."""
    if s0 * s1 <= 0.0:
        return 0.0
    w1 = 2.0 * h1 + h0
    w2 = h1 + 2.0 * h0
    s1_safe = s1 if abs(s1) > 1e-12 else 1e-12
    s0_safe = s0 if abs(s0) > 1e-12 else 1e-12
    den = w1 * s1_safe + w2 * s0_safe
    return ((w1 + w2) * s0 * s1 / den) if abs(den) > 1e-12 else 0.0


def _quat_to_mat3_into(
    x: float,
    y: float,
    z: float,
    w: float,
    out: list[float],
    off: int,
) -> None:
    """Scalar FP64 quaternion ``(x, y, z, w)`` -> flat 9-element row-major Mat3.

    Mirrors ``IkMath.quatToMat3`` without per-tick NumPy array allocations.
    """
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


def _is_finite_non_zero_quat4(w: float, x: float, y: float, z: float) -> bool:
    n2 = w * w + x * x + y * y + z * z
    return math.isfinite(n2) and n2 > 1e-24


def _is_finite_non_zero_quat(q: Quaternion) -> bool:
    return _is_finite_non_zero_quat4(q.w, q.x, q.y, q.z)


def _norm_quat(
    w: float,
    x: float,
    y: float,
    z: float,
    out: list[float],
    out_off: int,
) -> bool:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if (not math.isfinite(n)) or n <= 1e-12:
        out[out_off] = 1.0
        out[out_off + 1] = 0.0
        out[out_off + 2] = 0.0
        out[out_off + 3] = 0.0
        return False
    inv = 1.0 / n
    out[out_off] = w * inv
    out[out_off + 1] = x * inv
    out[out_off + 2] = y * inv
    out[out_off + 3] = z * inv
    return True


def _slerp_quats(
    aw: float,
    ax: float,
    ay: float,
    az: float,
    bw_in: float,
    bx_in: float,
    by_in: float,
    bz_in: float,
    t: float,
    out: list[float],
    out_off: int,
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
        c = _clamp(dot, -1.0, 1.0)
        th = math.acos(c)
        sin_th = math.sqrt(max(1.0 - dot * dot, 1e-24))
        s0 = math.sin((1.0 - t) * th) / sin_th
        s1 = math.sin(t * th) / sin_th
    ow = s0 * aw + s1 * bw
    ox = s0 * ax + s1 * bx
    oy = s0 * ay + s1 * by
    oz = s0 * az + s1 * bz
    inv_o = 1.0 / max(math.sqrt(ow * ow + ox * ox + oy * oy + oz * oz), 1e-12)
    out[out_off] = ow * inv_o
    out[out_off + 1] = ox * inv_o
    out[out_off + 2] = oy * inv_o
    out[out_off + 3] = oz * inv_o


def computeRawDeltasRad(
    rHmd: Sequence[float] | np.ndarray,
    rSl: Sequence[float] | np.ndarray,
    out4Rad: Any = None,
) -> Any:
    """Legacy 1D ``Sig28`` sagittal pitch deltas (radians) ``[neck, upperChest, chest, waist]``.

    Retained for ``PhysicsProportionsCalibrator``'s 1.0 Hz ZP ``FloorDamper`` +
    ``Sig28`` calibration FK repeatability (``AnalyticalSmoothSpine.kt:79-143``).
    Writes into ``out4Rad`` when provided and returns it; allocates a length-4
    ``np.ndarray(float64)`` if ``out4Rad is None``.
    """
    if out4Rad is None:
        out4Rad = np.empty(4, dtype=np.float64)

    # hpOff = 0, waOff = 9, chOff = 18
    hp1 = float(rSl[1])
    hp2 = float(rSl[2])
    hp4 = float(rSl[4])
    hp5 = float(rSl[5])
    hp7 = float(rSl[7])
    hp8 = float(rSl[8])

    wa1 = float(rSl[10])
    wa2 = float(rSl[11])
    wa4 = float(rSl[13])
    wa5 = float(rSl[14])
    wa7 = float(rSl[16])
    wa8 = float(rSl[17])

    ch1 = float(rSl[19])
    ch2 = float(rSl[20])
    ch4 = float(rSl[22])
    ch5 = float(rSl[23])
    ch7 = float(rSl[25])
    ch8 = float(rSl[26])

    h1 = float(rHmd[1])
    h4 = float(rHmd[4])
    h5 = float(rHmd[5])
    h7 = float(rHmd[7])

    wa_ch11 = wa1 * ch1 + wa4 * ch4 + wa7 * ch7
    wa_ch21 = wa2 * ch1 + wa5 * ch4 + wa8 * ch7
    flex_thor_deg = math.atan2(-wa_ch21, wa_ch11) * RAD_TO_DEG

    hp_wa11 = hp1 * wa1 + hp4 * wa4 + hp7 * wa7
    hp_wa21 = hp2 * wa1 + hp5 * wa4 + hp8 * wa7
    flex_lumb_deg = math.atan2(-hp_wa21, hp_wa11) * RAD_TO_DEG

    ch_hmd11 = ch1 * h1 + ch4 * h4 + ch7 * h7
    ch_hmd21 = ch2 * h1 + ch5 * h4 + ch8 * h7
    ext_cerv_deg = math.atan2(ch_hmd21, ch_hmd11) * RAD_TO_DEG

    tot_spine_deg = flex_thor_deg + flex_lumb_deg

    th_ch_deg = math.atan2(ch5, ch4) * RAD_TO_DEG
    th_wa_deg = math.atan2(wa5, wa4) * RAD_TO_DEG
    th_hmd_deg = math.atan2(h5, h4) * RAD_TO_DEG

    g_fwd = smoothstep((th_ch_deg - 24.0) / 36.0)
    g_wa = smoothstep((th_wa_deg - 22.0) / 36.0)
    w_round = sigmoid((tot_spine_deg - 28.0) / 7.5)
    eff_curve = softplus((tot_spine_deg - 8.0) / 3.0) * 3.0

    raw_ch = g_fwd * (0.09 * eff_curve * (1.0 - w_round) + w_round * 0.27 * eff_curve)
    d_ch_deg = 14.5 * math.tanh(raw_ch / 14.5)

    raw_wa = g_wa * (
        0.04 * softplus((flex_lumb_deg - 10.0) / 3.0) * 3.0
        + 0.05 * w_round * softplus((flex_lumb_deg - 15.0) / 3.0) * 3.0
    )
    d_wa_deg = 5.0 * math.tanh(raw_wa / 5.0)

    g_deep = smoothstep((th_ch_deg - 55.0) / 45.0)
    raw_nk = g_deep * w_round * (
        0.10 * softplus(ext_cerv_deg / 4.0) * 4.0
        + 0.14 * softplus((th_hmd_deg - 30.0) / 4.0) * 4.0
    )
    d_nk_deg = 14.0 * math.tanh(raw_nk / 14.0)

    out4Rad[0] = d_nk_deg * DEG_TO_RAD
    out4Rad[1] = d_ch_deg * DEG_TO_RAD
    out4Rad[2] = d_ch_deg * DEG_TO_RAD
    out4Rad[3] = d_wa_deg * DEG_TO_RAD
    return out4Rad


def computeRawDeltasRadBatch(
    rHmd: np.ndarray,
    rSl: np.ndarray,
) -> np.ndarray:
    """Vectorized NumPy batch evaluation of ``Sig28`` ``computeRawDeltasRad``.

    # Kotlin AnalyticalSmoothSpine.computeRawDeltasRad loop -> vectorized NumPy batch
    Accepts ``rHmd`` of shape ``(N, 9)`` or ``(N, 3, 3)`` and ``rSl`` of shape
    ``(N, >=27)`` or ``(N, >=3, 3, 3)``. Returns ``(N, 4)`` float64 array
    ``[neck, upperChest, chest, waist]`` in radians.
    """
    rh = np.asarray(rHmd, dtype=np.float64)
    if rh.ndim == 3 and rh.shape[1:] == (3, 3):
        rh = rh.reshape(rh.shape[0], 9)
    rs = np.asarray(rSl, dtype=np.float64)
    if rs.ndim == 4 and rs.shape[2:] == (3, 3):
        rs = rs.reshape(rs.shape[0], -1)

    hp1, hp2, hp4, hp5, hp7, hp8 = rs[:, 1], rs[:, 2], rs[:, 4], rs[:, 5], rs[:, 7], rs[:, 8]
    wa1, wa2, wa4, wa5, wa7, wa8 = rs[:, 10], rs[:, 11], rs[:, 13], rs[:, 14], rs[:, 16], rs[:, 17]
    ch1, ch2, ch4, ch5, ch7, ch8 = rs[:, 19], rs[:, 20], rs[:, 22], rs[:, 23], rs[:, 25], rs[:, 26]
    h1, h4, h5, h7 = rh[:, 1], rh[:, 4], rh[:, 5], rh[:, 7]

    flex_thor_deg = np.arctan2(-(wa2 * ch1 + wa5 * ch4 + wa8 * ch7), wa1 * ch1 + wa4 * ch4 + wa7 * ch7) * RAD_TO_DEG
    flex_lumb_deg = np.arctan2(-(hp2 * wa1 + hp5 * wa4 + hp8 * wa7), hp1 * wa1 + hp4 * wa4 + hp7 * wa7) * RAD_TO_DEG
    ext_cerv_deg = np.arctan2(ch2 * h1 + ch5 * h4 + ch8 * h7, ch1 * h1 + ch4 * h4 + ch7 * h7) * RAD_TO_DEG
    tot_spine_deg = flex_thor_deg + flex_lumb_deg

    th_ch_deg = np.arctan2(ch5, ch4) * RAD_TO_DEG
    th_wa_deg = np.arctan2(wa5, wa4) * RAD_TO_DEG
    th_hmd_deg = np.arctan2(h5, h4) * RAD_TO_DEG

    def _ss(u: np.ndarray) -> np.ndarray:
        c = np.clip(u, 0.0, 1.0)
        return c * c * (3.0 - 2.0 * c)

    def _sig(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def _sp(x: np.ndarray) -> np.ndarray:
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)

    g_fwd = _ss((th_ch_deg - 24.0) / 36.0)
    g_wa = _ss((th_wa_deg - 22.0) / 36.0)
    w_round = _sig((tot_spine_deg - 28.0) / 7.5)
    eff_curve = _sp((tot_spine_deg - 8.0) / 3.0) * 3.0

    raw_ch = g_fwd * (0.09 * eff_curve * (1.0 - w_round) + w_round * 0.27 * eff_curve)
    d_ch_rad = 14.5 * np.tanh(raw_ch / 14.5) * DEG_TO_RAD

    raw_wa = g_wa * (
        0.04 * _sp((flex_lumb_deg - 10.0) / 3.0) * 3.0
        + 0.05 * w_round * _sp((flex_lumb_deg - 15.0) / 3.0) * 3.0
    )
    d_wa_rad = 5.0 * np.tanh(raw_wa / 5.0) * DEG_TO_RAD

    g_deep = _ss((th_ch_deg - 55.0) / 45.0)
    raw_nk = g_deep * w_round * (
        0.10 * _sp(ext_cerv_deg / 4.0) * 4.0
        + 0.14 * _sp((th_hmd_deg - 30.0) / 4.0) * 4.0
    )
    d_nk_rad = 14.0 * np.tanh(raw_nk / 14.0) * DEG_TO_RAD

    out = np.empty((rh.shape[0], 4), dtype=np.float64)
    out[:, 0] = d_nk_rad
    out[:, 1] = d_ch_rad
    out[:, 2] = d_ch_rad
    out[:, 3] = d_wa_rad
    return out


class Sig28:
    """Namespace for legacy 1D ``Sig28`` sagittal pitch helpers used by proportions calibration."""

    smoothstep = staticmethod(smoothstep)
    sigmoid = staticmethod(sigmoid)
    softplus = staticmethod(softplus)
    xAxisQuat = staticmethod(xAxisQuat)
    x_axis_quat = staticmethod(xAxisQuat)
    computeRawDeltasRad = staticmethod(computeRawDeltasRad)
    compute_raw_deltas_rad = staticmethod(computeRawDeltasRad)
    computeRawDeltasRadBatch = staticmethod(computeRawDeltasRadBatch)
    compute_raw_deltas_rad_batch = staticmethod(computeRawDeltasRadBatch)


# ---------------------------------------------------------------------------
# AnalyticalSmoothSpine (1-to-1 mirror of AnalyticalSmoothSpine.kt)
# ---------------------------------------------------------------------------


class AnalyticalSmoothSpine:
    """Closed-form 3D Constant-Arc-Length Cosserat Spine Curve (``M2c``)."""

    OUT_DIM: int = OUT_DIM
    SPINE_OUT_DIM: int = SPINE_OUT_DIM
    SLERP_TAU_S: float = SLERP_TAU_S
    DEFAULT_BONE_LENGTHS_5: tuple[float, float, float, float, float] = DEFAULT_BONE_LENGTHS_5

    smoothstep = staticmethod(smoothstep)
    sigmoid = staticmethod(sigmoid)
    softplus = staticmethod(softplus)
    computeRawDeltasRad = staticmethod(computeRawDeltasRad)
    compute_raw_deltas_rad = staticmethod(computeRawDeltasRad)
    computeRawDeltasRadBatch = staticmethod(computeRawDeltasRadBatch)
    compute_raw_deltas_rad_batch = staticmethod(computeRawDeltasRadBatch)
    xAxisQuat = staticmethod(xAxisQuat)
    x_axis_quat = staticmethod(xAxisQuat)

    __slots__ = (
        "_skeleton",
        "_autoHeadingProvider",
        "_disturbanceFilterProvider",
        "enabled",
        "pausedForAutoBone",
        "isActive",
        "didModifyBonesLastTick",
        "lastStepMs",
        "_loggedActive",
        "_curRh",
        "_curRsl",
        "_boneLen5",
        "_latestDeltasRad",
        "_lastSolvedQuats",
        "_sBr",
        "_cSeg",
        "_sigBr",
        "_sigAnc",
        "_hArr",
        "_uxA",
        "_uyA",
        "_uzA",
        "_sx",
        "_sy",
        "_sz",
        "_mx",
        "_my",
        "_mz",
        "_uBranchS",
        "_uBranchC",
        "_uBlended",
        "_qScratch4",
        "_qWa0Scratch4",
        "_qWaKnotScratch4",
        "_qHpYawScratch4",
        "_qChYawScratch4",
        "_spineBaseQuats12",
        "_lastUpdateNs",
        "_wSm",
        "_standingHmdY",
        "_standingHmdYSamples",
        "floorTransitionGain",
        "_lastMeanCosKnee",
        "_hasHmdMotionAnchor",
        "_hmdAnchorPos",
        "_hmdAnchorR",
        "_hmdAnchorTimeS",
        "_clockS",
        "_hmdSpeedLatest",
        "_hmdAngSpeedLatest",
        "_expectedBodyHeightM",
        "_cachedAhOffHead",
        "_damperClockS",
        "_lastHmdMoveClockS",
        "_yStepDwellS",
        "_yStepFrozenS",
        "_yStepSumY",
        "_yStepCount",
    )

    def __init__(
        self,
        skeleton: Optional[Any] = None,
        autoHeadingProvider: Optional[Callable[[], Any]] = None,
        disturbanceFilterProvider: Optional[Callable[[], Any]] = None,
        *,
        auto_heading_provider: Optional[Callable[[], Any]] = None,
        disturbance_filter_provider: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._skeleton: Optional[Any] = skeleton
        self._autoHeadingProvider: Optional[Callable[[], Any]] = (
            autoHeadingProvider if autoHeadingProvider is not None else auto_heading_provider
        )
        self._disturbanceFilterProvider: Optional[Callable[[], Any]] = (
            disturbanceFilterProvider
            if disturbanceFilterProvider is not None
            else disturbance_filter_provider
        )

        self.enabled: bool = True
        self.pausedForAutoBone: bool = False
        self.isActive: bool = False
        self.didModifyBonesLastTick: bool = False
        self.lastStepMs: float = 0.0
        self._loggedActive: bool = False

        # Preallocated zero-allocation scratch buffers (scalar Python float lists)
        self._curRh: list[float] = [0.0] * 9
        self._curRsl: list[float] = [0.0] * (7 * 9)
        self._boneLen5: list[float] = [0.0] * 5
        self._latestDeltasRad: list[float] = [0.0] * OUT_DIM
        self._lastSolvedQuats: list[float] = [0.0] * 16  # 4 x (w, x, y, z)

        self._sBr: list[float] = [0.0] * 6
        self._cSeg: list[float] = [0.0] * 5
        self._sigBr: list[float] = [0.0] * 6
        self._sigAnc: list[float] = [0.0] * 4
        self._hArr: list[float] = [0.0] * 3
        self._uxA: list[float] = [0.0] * 4
        self._uyA: list[float] = [0.0] * 4
        self._uzA: list[float] = [0.0] * 4
        self._sx: list[float] = [0.0] * 3
        self._sy: list[float] = [0.0] * 3
        self._sz: list[float] = [0.0] * 3
        self._mx: list[float] = [0.0] * 4
        self._my: list[float] = [0.0] * 4
        self._mz: list[float] = [0.0] * 4
        self._uBranchS: list[float] = [0.0] * 12
        self._uBranchC: list[float] = [0.0] * 12
        self._uBlended: list[float] = [0.0] * 12
        self._qScratch4: list[float] = [0.0] * 4
        self._qWa0Scratch4: list[float] = [0.0] * 4
        self._qWaKnotScratch4: list[float] = [0.0] * 4
        self._qHpYawScratch4: list[float] = [0.0] * 4
        self._qChYawScratch4: list[float] = [0.0] * 4
        self._spineBaseQuats12: list[float] = [0.0] * 12

        # Timing & FloorDamper state
        self._lastUpdateNs: int = 0
        self._wSm: float = 0.0
        self._standingHmdY: float = 0.0
        self._standingHmdYSamples: int = 0
        self.floorTransitionGain: float = 1.0
        self._lastMeanCosKnee: float = 1.0
        self._hasHmdMotionAnchor: bool = False
        self._hmdAnchorPos: list[float] = [0.0, 0.0, 0.0]
        self._hmdAnchorR: list[float] = [0.0] * 9
        self._hmdAnchorTimeS: float = 0.0
        self._clockS: float = 0.0
        self._hmdSpeedLatest: float = 0.0
        self._hmdAngSpeedLatest: float = 0.0
        self._expectedBodyHeightM: float = 1.60
        self._cachedAhOffHead: bool = False
        self._damperClockS: float = 0.0
        self._lastHmdMoveClockS: float = -1e9
        self._yStepDwellS: float = 0.0
        self._yStepFrozenS: float = 0.0
        self._yStepSumY: float = 0.0
        self._yStepCount: int = 0

    @property
    def currentFloorTransitionGain(self) -> float:
        return self.floorTransitionGain

    def didSpineIkModifyBones(self) -> bool:
        return self.didModifyBonesLastTick

    def getStandingHmdYForTest(self) -> float:
        return self._standingHmdY

    def getWsmForTest(self) -> float:
        return self._wSm

    def copyLastSolvedQuats(self, dst16: Any) -> None:
        src = self._lastSolvedQuats
        for i in range(16):
            dst16[i] = src[i]

    def copyLatestDeltas(self, dst12: Any) -> None:
        src = self._latestDeltasRad
        for i in range(OUT_DIM):
            dst12[i] = src[i]

    def writeSolvedDeltasTo(self, buf: Any) -> None:
        """Write 12 float32 deltas to a ByteBuffer-like object or binary buffer."""
        src = self._latestDeltasRad
        if hasattr(buf, "putFloat"):
            for i in range(OUT_DIM):
                buf.putFloat(float(src[i]))
            return
        packed = struct.pack("<12f", *src)
        if hasattr(buf, "write"):
            buf.write(packed)
        elif isinstance(buf, bytearray):
            buf.extend(packed)
        else:
            raise TypeError(f"Unsupported buffer type for writeSolvedDeltasTo: {type(buf)!r}")

    def reset(self) -> None:
        self._wSm = 0.0
        self._latestDeltasRad[:] = _ZEROS_12
        self._lastSolvedQuats[:] = _ZEROS_16
        self._lastUpdateNs = 0
        self.floorTransitionGain = 1.0
        self._lastMeanCosKnee = 1.0
        self._hasHmdMotionAnchor = False
        self._hmdAnchorTimeS = 0.0
        self._clockS = 0.0
        self._hmdSpeedLatest = 0.0
        self._hmdAngSpeedLatest = 0.0
        self._expectedBodyHeightM = 1.60
        self._cachedAhOffHead = False
        self._damperClockS = 0.0
        self._lastHmdMoveClockS = -1e9
        self._yStepDwellS = 0.0
        self._yStepFrozenS = 0.0
        self._yStepSumY = 0.0
        self._yStepCount = 0
        self.isActive = False
        self.didModifyBonesLastTick = False

    def resetAllIncludingStandingHeight(self) -> None:
        self.reset()
        self._standingHmdY = 0.0
        self._standingHmdYSamples = 0

    def stepDirect(
        self,
        pHmd: Vector3,
        qHmd: Quaternion,
        qImu7: Sequence[Quaternion],
        dtS: float = 0.02,
        applyDamper: bool = True,
        applySmooth: bool = True,
        fallbackStandY: float = 0.0,
        mode6t: bool = False,
        boneLengths5: Optional[Sequence[float]] = None,
    ) -> list[float]:
        """Deterministic single-step evaluation for parity tests & offline replay.

        Executes exact 3D ``M2c`` + ``FloorDamper`` + knee-bend crouch damper +
        causal 20 ms EMA and returns the 12-float local 3D rotvec
        ``[nk(3), uc(3), ch(3), wa(3)]`` in radians (``AnalyticalSmoothSpine.kt:298-459``).
        """
        lens = boneLengths5 if boneLengths5 is not None else DEFAULT_BONE_LENGTHS_5
        bl = self._boneLen5
        for k in range(5):
            v = float(lens[k])
            bl[k] = v if v > 1e-4 else 1e-4

        _quat_to_mat3_into(qHmd.x, qHmd.y, qHmd.z, qHmd.w, self._curRh, 0)
        cur_rsl = self._curRsl
        for j in range(7):
            qj = qImu7[j]
            _quat_to_mat3_into(qj.x, qj.y, qj.z, qj.w, cur_rsl, j * 9)

        q_hp = qImu7[0]
        q_ch = qImu7[2]
        q_hp_buf = self._qHpYawScratch4
        q_ch_buf = self._qChYawScratch4
        _norm_quat(q_hp.w, q_hp.x, q_hp.y, q_hp.z, q_hp_buf, 0)
        _norm_quat(q_ch.w, q_ch.x, q_ch.y, q_ch.z, q_ch_buf, 0)
        q_hpw, q_hpx, q_hpy, q_hpz = q_hp_buf[0], q_hp_buf[1], q_hp_buf[2], q_hp_buf[3]
        q_chw, q_chx, q_chy, q_chz = q_ch_buf[0], q_ch_buf[1], q_ch_buf[2], q_ch_buf[3]

        q_wa0_buf = self._qWa0Scratch4
        if not mode6t:
            q_wa = qImu7[1]
            _norm_quat(q_wa.w, q_wa.x, q_wa.y, q_wa.z, q_wa0_buf, 0)
        else:
            _slerp_quats(
                q_chw, q_chx, q_chy, q_chz,
                q_hpw, q_hpx, q_hpy, q_hpz,
                0.30,
                q_wa0_buf,
                0,
            )
        q_wa0w, q_wa0x, q_wa0y, q_wa0z = q_wa0_buf[0], q_wa0_buf[1], q_wa0_buf[2], q_wa0_buf[3]

        if boneLengths5 is not None:
            sum5 = bl[0] + bl[1] + bl[2] + bl[3] + bl[4]
            self._expectedBodyHeightM = _clamp((sum5 / 0.66) * 1.60, 1.10, 2.20)
        else:
            self._expectedBodyHeightM = 1.60
        self._cachedAhOffHead = False

        w_c = self._step_gate_and_damper(
            pHmd.x,
            pHmd.y,
            pHmd.z,
            float(dtS),
            applyDamper,
            applySmooth,
            float(fallbackStandY),
        )

        q_scr = self._qScratch4
        n_h = _norm_quat(qHmd.w, qHmd.x, qHmd.y, qHmd.z, q_scr, 0)
        if n_h:
            q_hkw, q_hkx, q_hky, q_hkz = q_scr[0], q_scr[1], q_scr[2], q_scr[3]
        else:
            q_hkw, q_hkx, q_hky, q_hkz = 1.0, 0.0, 0.0, 0.0

        w_sm = self._wSm
        if w_sm < 1e-6:
            self._latestDeltasRad[:] = _ZEROS_12
            self._store_quat16(0, q_hkw, q_hkx, q_hky, q_hkz)
            self._store_quat16(4, q_chw, q_chx, q_chy, q_chz)
            self._store_quat16(8, q_chw, q_chx, q_chy, q_chz)
            self._store_quat16(12, q_wa0w, q_wa0x, q_wa0y, q_wa0z)
            return self._latestDeltasRad

        if not mode6t:
            q_wakw, q_wakx, q_waky, q_wakz = q_wa0w, q_wa0x, q_wa0y, q_wa0z
        else:
            q_wak_buf = self._qWaKnotScratch4
            _slerp_quats(
                q_chw, q_chx, q_chy, q_chz,
                q_hpw, q_hpx, q_hpy, q_hpz,
                0.06 + 0.35 * w_c,
                q_wak_buf,
                0,
            )
            q_wakw, q_wakx, q_waky, q_wakz = (
                q_wak_buf[0], q_wak_buf[1], q_wak_buf[2], q_wak_buf[3]
            )

        self._solve_m2c_tangents(w_c, q_wakw, q_wakx, q_waky, q_wakz)

        ub = self._uBlended
        lsq = self._lastSolvedQuats
        ldr = self._latestDeltasRad
        self._solve_bone_target_and_delta(
            q_hkw, q_hkx, q_hky, q_hkz,
            q_hkw, q_hkx, q_hky, q_hkz,
            ub[0], ub[1], ub[2],
            w_sm,
            lsq, 0,
            ldr, 0,
        )
        self._solve_bone_target_and_delta(
            q_chw, q_chx, q_chy, q_chz,
            q_chw, q_chx, q_chy, q_chz,
            ub[3], ub[4], ub[5],
            w_sm,
            lsq, 4,
            ldr, 3,
        )
        self._solve_bone_target_and_delta(
            q_chw, q_chx, q_chy, q_chz,
            q_chw, q_chx, q_chy, q_chz,
            ub[6], ub[7], ub[8],
            w_sm,
            lsq, 8,
            ldr, 6,
        )
        self._solve_bone_target_and_delta(
            q_wa0w, q_wa0x, q_wa0y, q_wa0z,
            q_wakw, q_wakx, q_waky, q_wakz,
            ub[9], ub[10], ub[11],
            w_sm,
            lsq, 12,
            ldr, 9,
        )
        return ldr

    def update(self, nowNs: Optional[int] = None) -> None:
        """Live 200+ Hz update called from ``HumanSkeleton.updatePose()`` (``L465-737``)."""
        self.didModifyBonesLastTick = False
        skel = self._skeleton
        if skel is None:
            return

        ik_mgr = getattr(skel, "ikHeadingManager", None)
        recenter_guard = getattr(ik_mgr, "hmdRecenterGuard", None) if ik_mgr is not None else None
        hmd_lost = bool(recenter_guard.isHmdLost) if recenter_guard is not None else False
        if (not self.enabled) or self.pausedForAutoBone or skel.getPauseTracking() or hmd_lost:
            self.isActive = False
            return

        head = skel.headTracker
        hip_t = skel.hipTracker
        waist_t = skel.waistTracker
        pelvis = hip_t if hip_t is not None else waist_t
        has_waist_tracker = waist_t is not None
        waist = waist_t if waist_t is not None else pelvis
        chest = skel.chestTracker if skel.chestTracker is not None else skel.upperChestTracker
        l_th = skel.leftUpperLegTracker
        r_th = skel.rightUpperLegTracker
        l_sh = skel.leftLowerLegTracker
        r_sh = skel.rightLowerLegTracker

        if (
            head is None
            or (not head.hasPosition)
            or (not head.hasRotation)
            or pelvis is None
            or waist is None
            or chest is None
            or l_th is None
            or r_th is None
            or l_sh is None
            or r_sh is None
        ):
            self.isActive = False
            return

        ah = self._autoHeadingProvider() if self._autoHeadingProvider is not None else None
        pg = (
            self._disturbanceFilterProvider()
            if self._disturbanceFilterProvider is not None
            else None
        )
        ph = head.position
        q_head = head.getRotation()
        if (
            (not math.isfinite(ph.x))
            or (not math.isfinite(ph.y))
            or (not math.isfinite(ph.z))
            or (not _is_finite_non_zero_quat(q_head))
        ):
            self.isActive = False
            self._latestDeltasRad[:] = _ZEROS_12
            return

        has_separate_waist = (hip_t is not None) and (waist_t is not None)
        waist_slot = 1 if has_separate_waist else 0
        all_slots_valid = (
            self._pack_imu7_rot(0, pelvis, ah, 0, pg, 0, self._qHpYawScratch4)
            and self._pack_imu7_rot(1, waist, ah, waist_slot, pg, waist_slot, None)
            and self._pack_imu7_rot(2, chest, ah, 2, pg, 2, self._qChYawScratch4)
            and self._pack_imu7_rot(3, l_th, ah, 3, pg, 3, None)
            and self._pack_imu7_rot(4, r_th, ah, 4, pg, 4, None)
            and self._pack_imu7_rot(5, l_sh, ah, 5, pg, 5, None)
            and self._pack_imu7_rot(6, r_sh, ah, 6, pg, 6, None)
        )
        if not all_slots_valid:
            self.isActive = False
            self._latestDeltasRad[:] = _ZEROS_12
            return
        _quat_to_mat3_into(q_head.x, q_head.y, q_head.z, q_head.w, self._curRh, 0)

        t_now_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        t0 = time.perf_counter_ns()
        if self._lastUpdateNs == 0:
            dt_s = 0.005
        else:
            d = (t_now_ns - self._lastUpdateNs) * 1e-9
            if d > 0.25:
                self.reset()
                dt_s = 0.005
            else:
                dt_s = _clamp(d, 0.0005, 0.10)
        self._lastUpdateNs = t_now_ns

        spine_len = (
            skel.neckBone.length
            + skel.upperChestBone.length
            + skel.chestBone.length
            + skel.waistBone.length
            + skel.hipBone.length
        )
        leg_len = skel.leftUpperLegBone.length + skel.leftLowerLegBone.length
        if leg_len > 0.2:
            self._expectedBodyHeightM = _clamp(spine_len + leg_len + 0.02, 1.10, 2.20)
        else:
            self._expectedBodyHeightM = _clamp((spine_len / 0.66) * 1.60, 1.10, 2.20)

        self._cachedAhOffHead = (
            bool(ah.isHmdOffHeadLatest())
            if (ah is not None and hasattr(ah, "isHmdOffHeadLatest"))
            else False
        )

        fallback_stand_y = 0.0
        if ah is not None:
            snap = getattr(ah, "lastSnapshot", None)
            if snap is not None:
                sy = getattr(snap, "standingHmdY", None)
                if sy is not None:
                    fallback_stand_y = float(sy)

        w_c = self._step_gate_and_damper(
            ph.x,
            ph.y,
            ph.z,
            dt_s,
            True,
            True,
            fallback_stand_y,
        )

        # Idle fast-exit (< 2 us/tick in Kotlin): zero bone writes, 0.000000 mm stretch
        w_sm = self._wSm
        if w_sm < 1e-6:
            self._latestDeltasRad[:] = _ZEROS_12
            self.lastStepMs = (time.perf_counter_ns() - t0) * 1e-6
            self.isActive = True
            if not self._loggedActive:
                self._loggedActive = True
                _LOG.info(
                    "[AnalyticalSmoothSpine] Active (3D M2c Cosserat + FloorDamper, "
                    "0.000 mm bone stretch, zero weights)"
                )
            return

        bl = self._boneLen5
        bl[0] = max(skel.neckBone.length, 1e-4)
        bl[1] = max(skel.upperChestBone.length, 1e-4)
        bl[2] = max(skel.chestBone.length, 1e-4)
        bl[3] = max(skel.waistBone.length, 1e-4)
        bl[4] = max(skel.hipBone.length, 1e-4)

        q_neck_base = skel.neckBone.getLocalRotation()
        sbq = self._spineBaseQuats12
        skel.copyPreConstraintSpineRotOrCurrent(0, skel.upperChestBone, sbq, 0)
        skel.copyPreConstraintSpineRotOrCurrent(1, skel.chestBone, sbq, 4)
        skel.copyPreConstraintSpineRotOrCurrent(2, skel.waistBone, sbq, 8)
        q_uch_w, q_uch_x, q_uch_y, q_uch_z = sbq[0], sbq[1], sbq[2], sbq[3]
        q_ch_w, q_ch_x, q_ch_y, q_ch_z = sbq[4], sbq[5], sbq[6], sbq[7]
        q_wa_w, q_wa_x, q_wa_y, q_wa_z = sbq[8], sbq[9], sbq[10], sbq[11]
        if (
            (not _is_finite_non_zero_quat(q_neck_base))
            or (not _is_finite_non_zero_quat4(q_uch_w, q_uch_x, q_uch_y, q_uch_z))
            or (not _is_finite_non_zero_quat4(q_ch_w, q_ch_x, q_ch_y, q_ch_z))
            or (not _is_finite_non_zero_quat4(q_wa_w, q_wa_x, q_wa_y, q_wa_z))
        ):
            self.isActive = False
            self._latestDeltasRad[:] = _ZEROS_12
            return

        q_wak_buf = self._qWaKnotScratch4
        if has_waist_tracker:
            _norm_quat(q_wa_w, q_wa_x, q_wa_y, q_wa_z, q_wak_buf, 0)
        else:
            # 6T (HIP + CHEST, no WAIST): synthesize lumbar knot from slerp(CHEST, HIP, 0.06 + 0.35 * wC)
            q_ch_b = self._qChYawScratch4
            q_hp_b = self._qHpYawScratch4
            _slerp_quats(
                q_ch_b[0], q_ch_b[1], q_ch_b[2], q_ch_b[3],
                q_hp_b[0], q_hp_b[1], q_hp_b[2], q_hp_b[3],
                0.06 + 0.35 * w_c,
                q_wak_buf,
                0,
            )
        q_wakw, q_wakx, q_waky, q_wakz = (
            q_wak_buf[0], q_wak_buf[1], q_wak_buf[2], q_wak_buf[3]
        )

        self._solve_m2c_tangents(w_c, q_wakw, q_wakx, q_waky, q_wakz)

        has_dedicated_neck = skel.neckTracker is not None
        has_dedicated_upper_chest = (
            (skel.upperChestTracker is not None) and (skel.chestTracker is not None)
        )

        ub = self._uBlended
        lsq = self._lastSolvedQuats
        ldr = self._latestDeltasRad

        if not has_dedicated_neck:
            self._solve_bone_target_and_delta(
                q_neck_base.w, q_neck_base.x, q_neck_base.y, q_neck_base.z,
                q_neck_base.w, q_neck_base.x, q_neck_base.y, q_neck_base.z,
                ub[0], ub[1], ub[2],
                w_sm,
                lsq, 0,
                ldr, 0,
            )
            self._set_bone_raw_from_buf(skel.neckBone, lsq, 0)
        else:
            ldr[0] = 0.0
            ldr[1] = 0.0
            ldr[2] = 0.0

        if not has_dedicated_upper_chest:
            self._solve_bone_target_and_delta(
                q_uch_w, q_uch_x, q_uch_y, q_uch_z,
                q_uch_w, q_uch_x, q_uch_y, q_uch_z,
                ub[3], ub[4], ub[5],
                w_sm,
                lsq, 4,
                ldr, 3,
            )
            self._set_bone_raw_from_buf(skel.upperChestBone, lsq, 4)
            skel.syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms=True)
        else:
            skel.restorePreConstraintSpineRot(0, skel.upperChestBone)
            skel.syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms=True)
            ldr[3] = 0.0
            ldr[4] = 0.0
            ldr[5] = 0.0

        self._solve_bone_target_and_delta(
            q_ch_w, q_ch_x, q_ch_y, q_ch_z,
            q_ch_w, q_ch_x, q_ch_y, q_ch_z,
            ub[6], ub[7], ub[8],
            w_sm,
            lsq, 8,
            ldr, 6,
        )
        q_chest_solved = Quaternion(lsq[8], lsq[9], lsq[10], lsq[11])
        skel.chestBone.setRotationRaw(q_chest_solved)

        if not has_dedicated_upper_chest:
            # Apply solved chest world orientation via Bone.setRotation() so
            # chestTrackerBone.rotationOffset (non-identity when SKELETON_OFFSET != 0
            # or CHEST_OFFSET < -CHEST) is preserved cleanly.
            ch_off = skel.chestBone.rotationOffset
            if ch_off.w == 1.0 and ch_off.x == 0.0 and ch_off.y == 0.0 and ch_off.z == 0.0:
                q_chest_world = q_chest_solved
            else:
                q_chest_world = (q_chest_solved * ch_off.inv()).unit()
            skel.chestTrackerBone.setRotation(q_chest_world)

        self._solve_bone_target_and_delta(
            q_wa_w, q_wa_x, q_wa_y, q_wa_z,
            q_wakw, q_wakx, q_waky, q_wakz,
            ub[9], ub[10], ub[11],
            w_sm,
            lsq, 12,
            ldr, 9,
        )
        self._set_bone_raw_from_buf(skel.waistBone, lsq, 12)
        skel.restorePreConstraintLowerBodyRotations()

        # Re-propagate exact rigid FK from headBone root
        skel.headBone.update()
        self.didModifyBonesLastTick = True
        self.lastStepMs = (time.perf_counter_ns() - t0) * 1e-6
        self.isActive = True
        if not self._loggedActive:
            self._loggedActive = True
            _LOG.info(
                "[AnalyticalSmoothSpine] Active (3D M2c Cosserat + FloorDamper, "
                "0.000 mm bone stretch, zero weights)"
            )

    # ------------------------------------------------------------------
    # Internal M2c Cosserat spline & FloorDamper implementation
    # ------------------------------------------------------------------

    def _step_gate_and_damper(
        self,
        phx: float,
        phy: float,
        phz: float,
        dt_s: float,
        apply_damper: bool,
        apply_smooth: bool,
        fallback_stand_y: float,
    ) -> float:
        cur_rh = self._curRh
        cur_rsl = self._curRsl

        u_hd_x = cur_rh[1]
        u_hd_y = cur_rh[4]
        u_hd_z = cur_rh[7]
        u_ch_x = cur_rsl[19]
        u_ch_y = cur_rsl[22]
        u_ch_z = cur_rsl[25]
        u_hp_x = cur_rsl[1]
        u_hp_y = cur_rsl[4]
        u_hp_z = cur_rsl[7]

        inv_hd_h = 1.0 / max(math.hypot(u_hd_x, u_hd_z), 1e-12)
        inv_ch_h = 1.0 / max(math.hypot(u_ch_x, u_ch_z), 1e-12)
        same_dir = (u_hd_x * inv_hd_h) * (u_ch_x * inv_ch_h) + (u_hd_z * inv_hd_h) * (u_ch_z * inv_ch_h)
        c_ind = (u_ch_y - u_hd_y) * smoothstep((same_dir + 0.1) / 0.5)
        w_c = smoothstep((c_ind - 0.03) / 0.12)

        if apply_damper:
            raw_d = self.stepFloorDamper(phx, phy, phz, cur_rh, cur_rsl, dt_s, fallback_stand_y)
        else:
            raw_d = 1.0

        # Shin-aware anti-lying guard: suppresses horizontal/angled floor lies and kneeling
        sh_up = 0.5 * (cur_rsl[49] + cur_rsl[58])  # 5*9+4=49, 6*9+4=58
        g_not_lying = smoothstep((u_hp_y - 0.35) / 0.22) * smoothstep((sh_up - 0.30) / 0.35)

        g_act = 0.0
        tilt_ch_deg = 0.0
        if g_not_lying > 0.0:
            tilt_ch_deg = math.acos(_clamp(u_ch_y, -1.0, 1.0)) * RAD_TO_DEG
            tilt_hd_deg = math.acos(_clamp(u_hd_y, -1.0, 1.0)) * RAD_TO_DEG
            tilt_hp_deg = math.acos(_clamp(u_hp_y, -1.0, 1.0)) * RAD_TO_DEG
            dot_ch_hp = _clamp(u_ch_x * u_hp_x + u_ch_y * u_hp_y + u_ch_z * u_hp_z, -1.0, 1.0)
            dot_hd_ch = _clamp(u_hd_x * u_ch_x + u_hd_y * u_ch_y + u_hd_z * u_ch_z, -1.0, 1.0)
            ang_ch_hp_deg = math.acos(dot_ch_hp) * RAD_TO_DEG
            ang_hd_ch_deg = math.acos(dot_hd_ch) * RAD_TO_DEG

            th_up = 0.5 * (cur_rsl[31] + cur_rsl[40])  # 3*9+4=31, 4*9+4=40
            stand_leg = smoothstep((th_up - 0.65) / 0.20)
            chair_suppress = 1.0 - (1.0 - stand_leg) * (1.0 - smoothstep((tilt_ch_deg - 45.0) / 18.0))

            eff_tilt = tilt_ch_deg + 0.35 * w_c * max(tilt_hd_deg - tilt_ch_deg, 0.0)
            g_tilt = smoothstep((eff_tilt - 20.0) / 14.0)
            g_bend = smoothstep(((ang_ch_hp_deg + 0.45 * ang_hd_ch_deg) - 18.0) / 22.0)
            g_hiprot = (
                stand_leg
                * smoothstep((tilt_hp_deg - 12.0) / 16.0)
                * smoothstep((ang_ch_hp_deg - 12.0) / 14.0)
            )
            g_act = g_not_lying * chair_suppress * max(g_tilt * g_bend, g_hiprot)

        # Knee-bend tucked-crouch damper (evaluated only when gAct > 0 for idle fast-exit)
        if g_act > 0.0:
            if apply_damper:
                deep_fold = smoothstep((tilt_ch_deg - 76.0) / 16.0)
                crouch_damp = (
                    1.0
                    - 0.75 * smoothstep((0.68 - self._lastMeanCosKnee) / 0.30) * (1.0 - deep_fold)
                )
                gains = min(raw_d + (1.0 - raw_d) * deep_fold, crouch_damp)
            else:
                gains = 1.0
            w_eff = g_act * gains
        else:
            w_eff = 0.0

        if apply_smooth:
            alpha = _clamp(1.0 - math.exp(-(_clamp(dt_s, 0.0005, 0.1) / SLERP_TAU_S)), 0.01, 1.0)
        else:
            alpha = 1.0
        self._wSm += alpha * (w_eff - self._wSm)
        return w_c

    def _solve_m2c_tangents(
        self,
        w_c: float,
        q_wakw: float,
        q_wakx: float,
        q_waky: float,
        q_wakz: float,
    ) -> None:
        cur_rh = self._curRh
        cur_rsl = self._curRsl

        inv_hd = 1.0 / max(math.sqrt(cur_rh[1] * cur_rh[1] + cur_rh[4] * cur_rh[4] + cur_rh[7] * cur_rh[7]), 1e-12)
        inv_ch = 1.0 / max(math.sqrt(cur_rsl[19] * cur_rsl[19] + cur_rsl[22] * cur_rsl[22] + cur_rsl[25] * cur_rsl[25]), 1e-12)
        inv_hp = 1.0 / max(math.sqrt(cur_rsl[1] * cur_rsl[1] + cur_rsl[4] * cur_rsl[4] + cur_rsl[7] * cur_rsl[7]), 1e-12)

        wa_col1_x = 2.0 * (q_wakx * q_waky - q_wakz * q_wakw)
        wa_col1_y = 1.0 - 2.0 * (q_wakx * q_wakx + q_wakz * q_wakz)
        wa_col1_z = 2.0 * (q_waky * q_wakz + q_wakx * q_wakw)
        inv_wa = 1.0 / max(math.sqrt(wa_col1_x * wa_col1_x + wa_col1_y * wa_col1_y + wa_col1_z * wa_col1_z), 1e-12)

        ux_a = self._uxA
        uy_a = self._uyA
        uz_a = self._uzA

        ux_a[0] = cur_rh[1] * inv_hd
        uy_a[0] = cur_rh[4] * inv_hd
        uz_a[0] = cur_rh[7] * inv_hd

        ux_a[1] = cur_rsl[19] * inv_ch
        uy_a[1] = cur_rsl[22] * inv_ch
        uz_a[1] = cur_rsl[25] * inv_ch

        ux_a[2] = wa_col1_x * inv_wa
        uy_a[2] = wa_col1_y * inv_wa
        uz_a[2] = wa_col1_z * inv_wa

        ux_a[3] = cur_rsl[1] * inv_hp
        uy_a[3] = cur_rsl[4] * inv_hp
        uz_a[3] = cur_rsl[7] * inv_hp

        ub = self._uBlended
        if w_c <= 0.0:
            self._eval_hermite_branch(1.0, 1.0, 1.3, 1.2, 0.80, 0.25, 0.85, 0.0, True, ub)
        elif w_c >= 1.0:
            self._eval_hermite_branch(1.0, 1.5, 0.35, 1.5, 1.15, 0.50, 0.90, 0.65, False, ub)
        else:
            us = self._uBranchS
            uc = self._uBranchC
            self._eval_hermite_branch(1.0, 1.0, 1.3, 1.2, 0.80, 0.25, 0.85, 0.0, True, us)
            self._eval_hermite_branch(1.0, 1.5, 0.35, 1.5, 1.15, 0.50, 0.90, 0.65, False, uc)
            omw = 1.0 - w_c
            for b in range(4):
                o = b * 3
                vx = omw * us[o] + w_c * uc[o]
                vy = omw * us[o + 1] + w_c * uc[o + 1]
                vz = omw * us[o + 2] + w_c * uc[o + 2]
                inv_v = 1.0 / max(math.sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
                ub[o] = vx * inv_v
                ub[o + 1] = vy * inv_v
                ub[o + 2] = vz * inv_v

        # Bottom-up C^2 anatomical soft curvature limits: Lumbar -> LowerThor -> UpperThor -> Cervical
        self._apply_anat_limit(9, ux_a[3], uy_a[3], uz_a[3], 42.0, 16.0, ub)
        self._apply_anat_limit(6, ub[9], ub[10], ub[11], 28.0, 14.0, ub)
        self._apply_anat_limit(3, ub[6], ub[7], ub[8], 26.0, 14.0, ub)
        self._apply_anat_limit(0, ub[3], ub[4], ub[5], 52.0, 20.0, ub)

    def _s_to_sig(self, s: float) -> float:
        s_br = self._sBr
        sig_br = self._sigBr
        c_seg = self._cSeg
        for k in range(5):
            if s <= s_br[k + 1] or k == 4:
                return sig_br[k] + c_seg[k] * (s - s_br[k])
        return sig_br[5]

    def _eval_hermite_branch(
        self,
        c0: float,
        c1: float,
        c2: float,
        c3: float,
        s_ch_frac: float,
        s_wa_frac: float,
        neck_keep: float,
        chest_keep: float,
        pchip: bool,
        out12: list[float],
    ) -> None:
        bl = self._boneLen5
        l0, l1, l2, l3, l4 = bl[0], bl[1], bl[2], bl[3], bl[4]

        s_br = self._sBr
        s_br[0] = 0.0
        s_br[1] = l0
        s_br[2] = l0 + l1
        s_br[3] = l0 + l1 + l2
        s_br[4] = l0 + l1 + l2 + l3
        s_br[5] = l0 + l1 + l2 + l3 + l4

        c_seg = self._cSeg
        c_seg[0] = c0
        c_seg[1] = c1
        c_seg[2] = c2
        c_seg[3] = c3
        c_seg[4] = c3

        sig_br = self._sigBr
        sig_br[0] = 0.0
        for k in range(5):
            sig_br[k + 1] = sig_br[k] + c_seg[k] * (s_br[k + 1] - s_br[k])

        sig_anc = self._sigAnc
        sig_anc[0] = self._s_to_sig(0.0)
        sig_anc[1] = self._s_to_sig(l0 + s_ch_frac * l1)
        sig_anc[2] = self._s_to_sig(l0 + l1 + l2 + s_wa_frac * l3)
        sig_anc[3] = self._s_to_sig(l0 + l1 + l2 + l3 + 0.5 * l4)

        h_arr = self._hArr
        ux_a = self._uxA
        uy_a = self._uyA
        uz_a = self._uzA
        sx = self._sx
        sy = self._sy
        sz = self._sz
        for k in range(3):
            hk = max(sig_anc[k + 1] - sig_anc[k], 1e-6)
            h_arr[k] = hk
            inv_h = 1.0 / hk
            sx[k] = (ux_a[k + 1] - ux_a[k]) * inv_h
            sy[k] = (uy_a[k + 1] - uy_a[k]) * inv_h
            sz[k] = (uz_a[k + 1] - uz_a[k]) * inv_h

        mx = self._mx
        my = self._my
        mz = self._mz
        mx[0] = sx[0]
        my[0] = sy[0]
        mz[0] = sz[0]
        mx[3] = sx[2]
        my[3] = sy[2]
        mz[3] = sz[2]

        for k in (1, 2):
            h0 = h_arr[k - 1]
            h1 = h_arr[k]
            if pchip:
                mx[k] = _pchip_slope(h0, h1, sx[k - 1], sx[k])
                my[k] = _pchip_slope(h0, h1, sy[k - 1], sy[k])
                mz[k] = _pchip_slope(h0, h1, sz[k - 1], sz[k])
            else:
                inv_sum = 1.0 / (h0 + h1)
                mx[k] = (h1 * sx[k - 1] + h0 * sx[k]) * inv_sum
                my[k] = (h1 * sy[k - 1] + h0 * sy[k]) * inv_sum
                mz[k] = (h1 * sz[k - 1] + h0 * sz[k]) * inv_sum

        self._int_bone_gauss2(0.0, l0, out12, 0)
        self._int_bone_gauss2(l0, l0 + l1, out12, 3)
        self._int_bone_gauss2(l0 + l1, l0 + l1 + l2, out12, 6)
        self._int_bone_gauss2(l0 + l1 + l2, l0 + l1 + l2 + l3, out12, 9)

        if neck_keep > 0.0:
            om = 1.0 - neck_keep
            vx = om * out12[0] + neck_keep * ux_a[0]
            vy = om * out12[1] + neck_keep * uy_a[0]
            vz = om * out12[2] + neck_keep * uz_a[0]
            inv_n = 1.0 / max(math.sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
            out12[0] = vx * inv_n
            out12[1] = vy * inv_n
            out12[2] = vz * inv_n

        if chest_keep > 0.0:
            om = 1.0 - chest_keep
            vx = om * out12[6] + chest_keep * ux_a[1]
            vy = om * out12[7] + chest_keep * uy_a[1]
            vz = om * out12[8] + chest_keep * uz_a[1]
            inv_n = 1.0 / max(math.sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
            out12[6] = vx * inv_n
            out12[7] = vy * inv_n
            out12[8] = vz * inv_n

    def _int_bone_gauss2(self, a: float, b: float, out12: list[float], out_off: int) -> None:
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a) * INV_SQRT3
        sig_anc = self._sigAnc
        h_arr = self._hArr
        ux_a = self._uxA
        uy_a = self._uyA
        uz_a = self._uzA
        mx = self._mx
        my = self._my
        mz = self._mz

        sum_x = 0.0
        sum_y = 0.0
        sum_z = 0.0
        for gp in (0, 1):
            s_val = (mid - half) if gp == 0 else (mid + half)
            sg = self._s_to_sig(s_val)
            idx = 0
            if sg >= sig_anc[1]:
                idx = 1
            if sg >= sig_anc[2]:
                idx = 2
            h = h_arr[idx]
            tau = (sg - sig_anc[idx]) / h
            t2 = tau * tau
            t3 = t2 * tau
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = (t3 - 2.0 * t2 + tau) * h
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = (t3 - t2) * h
            px = h00 * ux_a[idx] + h10 * mx[idx] + h01 * ux_a[idx + 1] + h11 * mx[idx + 1]
            py = h00 * uy_a[idx] + h10 * my[idx] + h01 * uy_a[idx + 1] + h11 * my[idx + 1]
            pz = h00 * uz_a[idx] + h10 * mz[idx] + h01 * uz_a[idx + 1] + h11 * mz[idx + 1]
            inv_p = 1.0 / max(math.sqrt(px * px + py * py + pz * pz), 1e-12)
            sum_x += px * inv_p
            sum_y += py * inv_p
            sum_z += pz * inv_p

        inv_s = 1.0 / max(math.sqrt(sum_x * sum_x + sum_y * sum_y + sum_z * sum_z), 1e-12)
        out12[out_off] = sum_x * inv_s
        out12[out_off + 1] = sum_y * inv_s
        out12[out_off + 2] = sum_z * inv_s

    @staticmethod
    def _apply_anat_limit(
        child_off: int,
        ref_x: float,
        ref_y: float,
        ref_z: float,
        th_soft_deg: float,
        th_span_deg: float,
        arr12: list[float],
    ) -> None:
        cx = arr12[child_off]
        cy = arr12[child_off + 1]
        cz = arr12[child_off + 2]
        dot = _clamp(cx * ref_x + cy * ref_y + cz * ref_z, -1.0, 1.0)
        th_deg = math.acos(dot) * RAD_TO_DEG
        if th_deg <= th_soft_deg:
            return
        lim_rad = (th_soft_deg + th_span_deg * math.tanh((th_deg - th_soft_deg) / th_span_deg)) * DEG_TO_RAD
        kx = cx - dot * ref_x
        ky = cy - dot * ref_y
        kz = cz - dot * ref_z
        kn = math.sqrt(kx * kx + ky * ky + kz * kz)
        if kn <= 1e-9:
            return
        inv_k = 1.0 / kn
        cl = math.cos(lim_rad)
        sl = math.sin(lim_rad)
        ox = cl * ref_x + sl * kx * inv_k
        oy = cl * ref_y + sl * ky * inv_k
        oz = cl * ref_z + sl * kz * inv_k
        inv_o = 1.0 / max(math.sqrt(ox * ox + oy * oy + oz * oz), 1e-12)
        arr12[child_off] = ox * inv_o
        arr12[child_off + 1] = oy * inv_o
        arr12[child_off + 2] = oz * inv_o

    @staticmethod
    def _solve_bone_target_and_delta(
        qw0: float,
        qx0: float,
        qy0: float,
        qz0: float,
        qw_knot: float,
        qx_knot: float,
        qy_knot: float,
        qz_knot: float,
        tx: float,
        ty: float,
        tz: float,
        alpha: float,
        out_q: list[float],
        out_q_off: int,
        out_delta: Optional[list[float]],
        out_d_off: int,
    ) -> None:
        # Unit +Y column of qKnot
        ax = 2.0 * (qx_knot * qy_knot - qz_knot * qw_knot)
        ay = 1.0 - 2.0 * (qx_knot * qx_knot + qz_knot * qz_knot)
        az = 2.0 * (qy_knot * qz_knot + qx_knot * qw_knot)
        c = _clamp(ax * tx + ay * ty + az * tz, -1.0, 1.0)

        if c < -0.9999:
            ref_x = 1.0 if abs(ax) < 0.8 else 0.0
            ref_y = 0.0 if abs(ax) < 0.8 else 1.0
            ox = -az * ref_y
            oy = az * ref_x
            oz = ax * ref_y - ay * ref_x
            inv_o = 1.0 / max(math.sqrt(ox * ox + oy * oy + oz * oz), 1e-12)
            fw = 0.0
            fx = ox * inv_o
            fy = oy * inv_o
            fz = oz * inv_o
        else:
            kx = ay * tz - az * ty
            ky = az * tx - ax * tz
            kz = ax * ty - ay * tx
            rw = 1.0 + c
            inv_r = 1.0 / max(math.sqrt(rw * rw + kx * kx + ky * ky + kz * kz), 1e-12)
            fw = rw * inv_r
            fx = kx * inv_r
            fy = ky * inv_r
            fz = kz * inv_r

        cw = fw * qw_knot - fx * qx_knot - fy * qy_knot - fz * qz_knot
        cx = fw * qx_knot + fx * qw_knot + fy * qz_knot - fz * qy_knot
        cy = fw * qy_knot - fx * qz_knot + fy * qw_knot + fz * qx_knot
        cz = fw * qz_knot + fx * qy_knot - fy * qx_knot + fz * qw_knot
        inv_c = 1.0 / max(math.sqrt(cw * cw + cx * cx + cy * cy + cz * cz), 1e-12)
        cw *= inv_c
        cx *= inv_c
        cy *= inv_c
        cz *= inv_c

        _slerp_quats(qw0, qx0, qy0, qz0, cw, cx, cy, cz, alpha, out_q, out_q_off)

        if out_delta is not None:
            ow = out_q[out_q_off]
            ox = out_q[out_q_off + 1]
            oy = out_q[out_q_off + 2]
            oz = out_q[out_q_off + 3]
            dw = qw0 * ow + qx0 * ox + qy0 * oy + qz0 * oz
            dx = qw0 * ox - qx0 * ow - qy0 * oz + qz0 * oy
            dy = qw0 * oy + qx0 * oz - qy0 * ow - qz0 * ox
            dz = qw0 * oz - qx0 * oy + qy0 * ox - qz0 * ow
            if dw < 0.0:
                dw = -dw
                dx = -dx
                dy = -dy
                dz = -dz
            vn = math.sqrt(dx * dx + dy * dy + dz * dz)
            if vn > 1e-12:
                sc = 2.0 * math.atan2(vn, dw) / vn
                out_delta[out_d_off] = dx * sc
                out_delta[out_d_off + 1] = dy * sc
                out_delta[out_d_off + 2] = dz * sc
            else:
                out_delta[out_d_off] = 0.0
                out_delta[out_d_off + 1] = 0.0
                out_delta[out_d_off + 2] = 0.0

    def _store_quat16(self, off: int, w: float, x: float, y: float, z: float) -> None:
        lsq = self._lastSolvedQuats
        lsq[off] = w
        lsq[off + 1] = x
        lsq[off + 2] = y
        lsq[off + 3] = z

    @staticmethod
    def _set_bone_raw_from_buf(bone: Bone, buf: list[float], off: int) -> None:
        bone.setRotationRaw(Quaternion(buf[off], buf[off + 1], buf[off + 2], buf[off + 3]))

    def stepFloorDamper(
        self,
        phx: float,
        phy: float,
        phz: float,
        rHmd: Sequence[float] | np.ndarray,
        rSl: Sequence[float] | np.ndarray,
        dtS: float,
        fallbackStandY: float = 0.0,
    ) -> float:
        """Advance FloorDamper state and return gain in ``[0.25, 1.0]`` (``L1246-1400``)."""
        self._clockS += dtS
        self._damperClockS += dtS
        anc_pos = self._hmdAnchorPos
        anc_r = self._hmdAnchorR
        if not self._hasHmdMotionAnchor:
            anc_pos[0] = phx
            anc_pos[1] = phy
            anc_pos[2] = phz
            for m in range(9):
                anc_r[m] = float(rHmd[m])
            self._hmdAnchorTimeS = self._clockS
            self._hasHmdMotionAnchor = True
            self._hmdSpeedLatest = 0.0
            self._hmdAngSpeedLatest = 0.0
        else:
            dt_anchor = self._clockS - self._hmdAnchorTimeS
            if dt_anchor >= 0.18:
                dx = phx - anc_pos[0]
                dy = phy - anc_pos[1]
                dz = phz - anc_pos[2]
                self._hmdSpeedLatest = math.sqrt(dx * dx + dy * dy + dz * dz) / dt_anchor
                tr = (
                    anc_r[0] * float(rHmd[0])
                    + anc_r[1] * float(rHmd[1])
                    + anc_r[2] * float(rHmd[2])
                    + anc_r[3] * float(rHmd[3])
                    + anc_r[4] * float(rHmd[4])
                    + anc_r[5] * float(rHmd[5])
                    + anc_r[6] * float(rHmd[6])
                    + anc_r[7] * float(rHmd[7])
                    + anc_r[8] * float(rHmd[8])
                )
                ang_rad = math.acos(_clamp((tr - 1.0) * 0.5, -1.0, 1.0))
                self._hmdAngSpeedLatest = ang_rad / dt_anchor
                anc_pos[0] = phx
                anc_pos[1] = phy
                anc_pos[2] = phz
                for m in range(9):
                    anc_r[m] = float(rHmd[m])
                self._hmdAnchorTimeS = self._clockS

        r_hip_y = float(rSl[4])
        r_ch_y = float(rSl[22])
        r_lth_y = float(rSl[31])
        r_rth_y = float(rSl[40])
        cos_knee_l = (
            float(rSl[28]) * float(rSl[46])
            + r_lth_y * float(rSl[49])
            + float(rSl[34]) * float(rSl[52])
        )
        cos_knee_r = (
            float(rSl[37]) * float(rSl[55])
            + r_rth_y * float(rSl[58])
            + float(rSl[43]) * float(rSl[61])
        )
        mean_cos_knee = 0.5 * (cos_knee_l + cos_knee_r)
        self._lastMeanCosKnee = mean_cos_knee
        hmd_moving = (self._hmdSpeedLatest > 0.015) or (self._hmdAngSpeedLatest > 0.04)
        if hmd_moving:
            self._lastHmdMoveClockS = self._damperClockS
        hmd_moving_recently = (self._damperClockS - self._lastHmdMoveClockS) <= 0.60

        phy_ok = math.isfinite(phy) and (phx * phx + phy * phy + phz * phz > 1e-6)
        if (
            phy_ok
            and (phy > 0.25 or hmd_moving)
            and r_ch_y > 0.90
            and r_hip_y > 0.90
            and r_lth_y > 0.90
            and r_rth_y > 0.90
            and mean_cos_knee > 0.85
        ):
            if self._standingHmdYSamples < 40:
                if self._standingHmdYSamples < 5 or (
                    hmd_moving
                    and (not self._cachedAhOffHead)
                    and phy >= self._standingHmdY - 0.12 * self._expectedBodyHeightM
                ):
                    if self._standingHmdYSamples == 0:
                        self._standingHmdY = phy
                    else:
                        self._standingHmdY = 0.9 * self._standingHmdY + 0.1 * phy
                    self._standingHmdYSamples += 1
            elif (
                hmd_moving
                and (not self._cachedAhOffHead)
                and phy >= self._standingHmdY - 0.12 * self._expectedBodyHeightM
            ):
                y_alpha = _clamp(1.0 - math.exp(-(dtS / 4.0)), 0.0005, 0.02)
                self._standingHmdY += y_alpha * (phy - self._standingHmdY)

        # Sustained step-shift re-anchor (mid-session playspace floor jump)
        if (
            self._standingHmdYSamples >= 5
            and abs(phy - self._standingHmdY) > 0.12 * self._expectedBodyHeightM
        ):
            r_lsh_y = float(rSl[49])
            r_rsh_y = float(rSl[58])
            strict_upright = (
                r_ch_y > 0.88
                and r_hip_y > 0.88
                and r_lth_y > 0.85
                and r_rth_y > 0.85
                and r_lsh_y > 0.78
                and r_rsh_y > 0.78
                and mean_cos_knee > 0.80
            )
            very_upright = (
                r_ch_y > 0.90
                and r_hip_y > 0.90
                and r_lth_y > 0.90
                and r_rth_y > 0.90
                and r_lsh_y > 0.85
                and r_rsh_y > 0.85
                and mean_cos_knee > 0.85
            )
            if (not strict_upright) or self._cachedAhOffHead or (not phy_ok):
                self._yStepDwellS = 0.0
                self._yStepFrozenS = 0.0
                self._yStepSumY = 0.0
                self._yStepCount = 0
            elif not hmd_moving_recently:
                self._yStepFrozenS += dtS
                if self._yStepFrozenS > 1.0:
                    self._yStepDwellS = 0.0
                    self._yStepFrozenS = 0.0
                    self._yStepSumY = 0.0
                    self._yStepCount = 0
            else:
                self._yStepFrozenS = 0.0
                if very_upright:
                    if self._yStepCount > 0:
                        y_step_mean = self._yStepSumY / self._yStepCount
                        if abs(phy - y_step_mean) <= 0.12:
                            self._yStepSumY += phy
                            self._yStepCount += 1
                            self._yStepDwellS += dtS
                        else:
                            self._yStepSumY = phy
                            self._yStepCount = 1
                            self._yStepDwellS = dtS
                    else:
                        self._yStepSumY = phy
                        self._yStepCount = 1
                        self._yStepDwellS = dtS
                    if self._yStepDwellS >= 2.5 and self._yStepCount > 0:
                        self._standingHmdY = self._yStepSumY / self._yStepCount
                        if self._standingHmdYSamples < 40:
                            self._standingHmdYSamples = 40
                        self._yStepDwellS = 0.0
                        self._yStepFrozenS = 0.0
                        self._yStepSumY = 0.0
                        self._yStepCount = 0
        else:
            self._yStepDwellS = 0.0
            self._yStepFrozenS = 0.0
            self._yStepSumY = 0.0
            self._yStepCount = 0

        ref_stand_y = self._standingHmdY if self._standingHmdYSamples >= 5 else fallbackStandY
        has_ref_stand_y = (self._standingHmdYSamples >= 5) or (
            math.isfinite(fallbackStandY) and fallbackStandY > 0.25
        )
        floor_drop_thresh = _clamp(0.305 * self._expectedBodyHeightM, 0.42, 0.58)
        deep_floor_pose = (
            has_ref_stand_y
            and (ref_stand_y - phy) > floor_drop_thresh
            and mean_cos_knee < 0.72
        )
        target_gain = 0.25 if deep_floor_pose else 1.0
        tau = 0.15 if target_gain < self.floorTransitionGain else 0.55
        g_alpha = _clamp(1.0 - math.exp(-(dtS / tau)), 0.005, 1.0)
        self.floorTransitionGain += g_alpha * (target_gain - self.floorTransitionGain)
        return self.floorTransitionGain

    def _pack_imu7_rot(
        self,
        idx: int,
        tracker: Any,
        ah: Any,
        yaw_slot: int,
        pg: Any,
        guard_slot: int,
        out_quat4: Optional[list[float]],
    ) -> bool:
        _isfinite = math.isfinite
        _sqrt = math.sqrt
        if pg is not None and pg.isSlotDamped(guard_slot):
            q_damped = pg.getEffectiveSlotQuat(guard_slot)
            qx = q_damped.x
            qy = q_damped.y
            qz = q_damped.z
            qw = q_damped.w
            n2 = qx * qx + qy * qy + qz * qz + qw * qw
            if not (
                _isfinite(qx)
                and _isfinite(qy)
                and _isfinite(qz)
                and _isfinite(qw)
                and n2 > 1e-24
            ):
                return False
        else:
            yaw_rad = ah.getAppliedYawRad(yaw_slot) if ah is not None else 0.0
            q_base = tracker.getRotation()
            bx = q_base.x
            by = q_base.y
            bz = q_base.z
            bw = q_base.w
            bn2 = bx * bx + by * by + bz * bz + bw * bw
            if not (
                _isfinite(yaw_rad)
                and _isfinite(bx)
                and _isfinite(by)
                and _isfinite(bz)
                and _isfinite(bw)
                and bn2 > 1e-24
            ):
                return False
            if yaw_rad != 0.0:
                half = 0.5 * yaw_rad
                cw = math.cos(half)
                sy = math.sin(half)
                qw = cw * bw - sy * by
                qx = cw * bx + sy * bz
                qy = cw * by + sy * bw
                qz = cw * bz - sy * bx
                n2 = qw * qw + qx * qx + qy * qy + qz * qz
                if (not _isfinite(n2)) or n2 <= 1e-24:
                    return False
            else:
                qx, qy, qz, qw, n2 = bx, by, bz, bw, bn2

        inv = 1.0 / _sqrt(n2)
        nx = qx * inv
        ny = qy * inv
        nz = qz * inv
        nw = qw * inv
        xx = nx * nx
        yy = ny * ny
        zz = nz * nz
        xy = nx * ny
        xz = nx * nz
        yz = ny * nz
        xw = nx * nw
        yw = ny * nw
        zw = nz * nw
        rsl = self._curRsl
        off = idx * 9
        rsl[off] = 1.0 - 2.0 * (yy + zz)
        rsl[off + 1] = 2.0 * (xy - zw)
        rsl[off + 2] = 2.0 * (xz + yw)
        rsl[off + 3] = 2.0 * (xy + zw)
        rsl[off + 4] = 1.0 - 2.0 * (xx + zz)
        rsl[off + 5] = 2.0 * (yz - xw)
        rsl[off + 6] = 2.0 * (xz - yw)
        rsl[off + 7] = 2.0 * (yz + xw)
        rsl[off + 8] = 1.0 - 2.0 * (xx + yy)
        if out_quat4 is not None:
            out_quat4[0] = nw
            out_quat4[1] = nx
            out_quat4[2] = ny
            out_quat4[3] = nz
        return True

    # Snake-case method aliases matching Kotlin API
    step_direct = stepDirect
    step_floor_damper = stepFloorDamper
    did_spine_ik_modify_bones = didSpineIkModifyBones
    reset_all_including_standing_height = resetAllIncludingStandingHeight
    copy_last_solved_quats = copyLastSolvedQuats
    copy_latest_deltas = copyLatestDeltas
    write_solved_deltas_to = writeSolvedDeltasTo
    solveM2cTangents = _solve_m2c_tangents
    evalHermiteBranch = _eval_hermite_branch
    intBoneGauss2 = _int_bone_gauss2
    solveBoneTargetAndDelta = _solve_bone_target_and_delta


# Standalone FloorDamper alias for direct callers/imports
FloorDamper = AnalyticalSmoothSpine

# Module-level snake_case aliases
compute_raw_deltas_rad = computeRawDeltasRad
compute_raw_deltas_rad_batch = computeRawDeltasRadBatch
x_axis_quat = xAxisQuat

__all__ = [
    "AnalyticalSmoothSpine",
    "DEFAULT_BONE_LENGTHS_5",
    "FloorDamper",
    "OUT_DIM",
    "SLERP_TAU_S",
    "SPINE_OUT_DIM",
    "Sig28",
    "computeRawDeltasRad",
    "computeRawDeltasRadBatch",
    "compute_raw_deltas_rad",
    "compute_raw_deltas_rad_batch",
    "sigmoid",
    "smoothstep",
    "softplus",
    "xAxisQuat",
    "x_axis_quat",
]
