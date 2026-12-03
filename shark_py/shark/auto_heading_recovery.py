"""Pure-Python 1-to-1 canonical mirror of SlimeVR ``AutoHeadingRecovery.kt``.

Strictly non-feedback Fused Auto-Heading Recovery combining:
- Kinematic causal SVF4 (``OnlineTrackerPositionEstimator`` filtered bone
  accelerations, strap moments, and head-relative closure)
- Stateless 5 Hz orientation-only neural estimator (``AutoHeadingOriKotlinNet``)
- Unified 9-variable circular S^1 Cauchy-IRLS factor graph (dual-band
  ``HMD -> CHEST`` CoM + 3 Hz anchor, all 9 kinematic edges including ``E8``
  ``HIP <-> CHEST``, and safety-gated ``TinyOri`` room + relative factors)
- Upright + Non-Impact HOLD gate (``0.000 deg`` hold across ``PAUSED_POSTURE``,
  quiet standing, veto, and opposition)
- 90 s sideways-gaze veto shield (``|HMD - CHEST| > 25 deg``)
- Causal Track 1 seated/lying 3D PCB drift estimation
  (``SeatedLyingDriftEstimator``)
- Precision-weighted 9x9 ``BackgroundReferenceEstimator`` live fusion into
  ``bgDeltaDeg`` with bumpless conservation handoff and independent per-arm
  controller upright HOLD
- Strictly downstream pure-SO(3) bone yaw application (``0.000 mm`` stretch)
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple, Optional, Sequence

import numpy as np
from scipy import linalg as sp_linalg

from shark_py.shark.ik_math import IkMath
from shark_py.shark.seated_lying_drift import (
    SeatedDriftTelemetry,
    SeatedLyingDriftEstimator,
)
from shark_py.shark.tiny_ori import AutoHeadingOriKotlinNet, InferenceResult
from shark_py.slimevr.math_quat import Quaternion, Vector3

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared canonical slot / edge constants (mirroring IkDefaults.kt)
# ---------------------------------------------------------------------------
IMU_HIP = 0
IMU_WAIST = 1
IMU_CHEST = 2
IMU_L_THIGH = 3
IMU_R_THIGH = 4
IMU_L_SHIN = 5
IMU_R_SHIN = 6
IMU_L_UA = 7
IMU_R_UA = 8
NUM_IMUS = 9

NUM_EDGES = 8
EDGE_HIP_CHEST_DIRECT = 8
TOTAL_EDGE_SLOTS = 9

DEG_TO_RAD = math.pi / 180.0
RAD_TO_DEG = 180.0 / math.pi

# BackgroundReferenceEstimator observation-state and strap constants
# (mirroring BackgroundReferenceEstimator.kt L9594-9596, L9709)
OBS_UNOBSERVABLE = 0
OBS_BRIDGED = 1
OBS_OBSERVED = 2
GREEN_MIN_EIG_BG = 12.0

_UNSET = object()


class _EdgeDef(NamedTuple):
    index: int
    parent: int
    child: int
    name: str


ALL_EDGES: tuple[_EdgeDef, ...] = (
    _EdgeDef(0, IMU_HIP, IMU_WAIST, "HIP->WAIST"),
    _EdgeDef(1, IMU_WAIST, IMU_CHEST, "WAIST->CHEST"),
    _EdgeDef(2, IMU_HIP, IMU_L_THIGH, "HIP->L_TH"),
    _EdgeDef(3, IMU_HIP, IMU_R_THIGH, "HIP->R_TH"),
    _EdgeDef(4, IMU_L_THIGH, IMU_L_SHIN, "L_TH->L_SH"),
    _EdgeDef(5, IMU_R_THIGH, IMU_R_SHIN, "R_TH->R_SH"),
    _EdgeDef(6, IMU_CHEST, IMU_L_UA, "CH->L_UA"),
    _EdgeDef(7, IMU_CHEST, IMU_R_UA, "CH->R_UA"),
    _EdgeDef(8, IMU_HIP, IMU_CHEST, "HIP->CHEST"),
)


# ---------------------------------------------------------------------------
# Fast scalar FP64 helpers for 200 Hz hot paths (zero NumPy scalar allocs)
# ---------------------------------------------------------------------------
def _wrap_deg(deg: float) -> float:
    if not math.isfinite(deg):
        return 0.0
    return ((deg + 180.0) % 360.0) - 180.0


def _wrap_rad(rad: float) -> float:
    if not math.isfinite(rad):
        return 0.0
    two_pi = 2.0 * math.pi
    return ((rad + math.pi) % two_pi) - math.pi


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _sign(val: float) -> float:
    if val > 0.0:
        return 1.0
    if val < 0.0:
        return -1.0
    return 0.0


def _is_external_6dof_optical(t: Any) -> bool:
    return t is not None and bool(getattr(t, "isExternal6DofOpticalFlag", False))


def _hard_packet_age_ms(t: Any) -> float:
    if t is None:
        return 50.0
    fn = getattr(t, "hardPacketAgeMs", None)
    return float(fn()) if callable(fn) else 50.0


def _get_f64(seq: Any, idx: int, default: float = 0.0) -> float:
    if seq is None or idx < 0 or idx >= len(seq):
        return default
    return float(seq[idx])


def _get_bool(seq: Any, idx: int, default: bool = False) -> bool:
    if seq is None or idx < 0 or idx >= len(seq):
        return default
    return bool(seq[idx])


def _quat_to_mat3_list(q: Quaternion, out: list[float], off: int = 0) -> None:
    """Scalar FP64 quaternion -> 3x3 row-major matrix into preallocated list."""
    x = float(q.x)
    y = float(q.y)
    z = float(q.z)
    w = float(q.w)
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


def woodburyInfoPredict9x9(
    lPost81: np.ndarray,
    qDiag9: np.ndarray,
    outLPred81: np.ndarray,
    workM81: Optional[np.ndarray] = None,
    workLm81: Optional[np.ndarray] = None,
    workY81: Optional[np.ndarray] = None,
) -> None:
    """Propagate 9x9 precision matrix through diagonal process noise Q via Woodbury identity.

    Mirrors ``BackgroundReferenceEstimator.woodburyInfoPredict9x9`` (L9937-10005):
    ``M = I + D * L_post * D`` (``D = sqrt(Q)``), ``M = L_m L_m^T``,
    ``L_m * Y = D * L_post``, ``L_pred = L_post - Y^T * Y``.
    """
    # Kotlin BackgroundReferenceEstimator.woodburyInfoPredict9x9 -> scipy.linalg.cholesky / solve_triangular
    l_mat = np.asarray(lPost81[:81], dtype=np.float64).reshape((9, 9))
    if float(np.max(np.abs(l_mat))) < 1e-12:
        outLPred81[:81] = 0.0
        return

    l_sym = 0.5 * (l_mat + l_mat.T)
    d_vec = np.sqrt(np.maximum(0.0, np.asarray(qDiag9[:9], dtype=np.float64)))
    b_mat = d_vec[:, None] * l_sym
    m_mat = np.eye(9, dtype=np.float64) + b_mat * d_vec[None, :]
    m_sym = 0.5 * (m_mat + m_mat.T)

    try:
        lm = sp_linalg.cholesky(m_sym, lower=True, check_finite=False)
        if not bool(np.all(np.isfinite(lm))) or float(np.min(np.diag(lm))) <= 1e-6:
            raise sp_linalg.LinAlgError("clamped fallback")
        y_mat = sp_linalg.solve_triangular(lm, b_mat, lower=True, check_finite=False)
    except (sp_linalg.LinAlgError, ValueError):
        # Exact clamped Cholesky fallback matching Kotlin L9966-9993
        lm = np.zeros((9, 9), dtype=np.float64)
        for i in range(9):
            diag_sum = float(np.dot(lm[i, :i], lm[i, :i])) if i > 0 else 0.0
            lii = math.sqrt(max(1e-12, float(m_sym[i, i]) - diag_sum))
            lm[i, i] = lii
            inv_l = 1.0 / lii
            for j in range(i + 1, 9):
                s = float(np.dot(lm[j, :i], lm[i, :i])) if i > 0 else 0.0
                lm[j, i] = (float(m_sym[j, i]) - s) * inv_l
        y_mat = b_mat.copy()
        for col in range(9):
            for i in range(9):
                s = float(y_mat[i, col])
                if i > 0:
                    s -= float(np.dot(lm[i, :i], y_mat[:i, col]))
                y_mat[i, col] = s / float(lm[i, i])

    l_pred = l_sym - (y_mat.T @ y_mat)
    l_pred = 0.5 * (l_pred + l_pred.T)
    outLPred81[:81] = l_pred.ravel()
    if workM81 is not None and workM81.size >= 81:
        workM81[:81] = m_sym.ravel()
    if workLm81 is not None and workLm81.size >= 81:
        workLm81[:81] = lm.ravel()
    if workY81 is not None and workY81.size >= 81:
        workY81[:81] = y_mat.ravel()


# ---------------------------------------------------------------------------
# Public data classes / snapshots (mirroring AutoHeadingRecovery.kt L39-82)
# ---------------------------------------------------------------------------
@dataclass
class Svf4HeadingResult:
    corObsDeg: list[float]
    maskObs: list[bool]
    nodeInfo: list[float]
    chInfo: float
    uprightFrac: float
    meanEdgeR: float
    tstAcRms: float
    testNodeInfo: Optional[list[float]] = None
    edgeOk: list[bool] = field(default_factory=lambda: [False] * NUM_EDGES)
    dNetRad: list[float] = field(default_factory=lambda: [0.0] * NUM_EDGES)
    edgeCalInfo: list[float] = field(default_factory=lambda: [0.0] * TOTAL_EDGE_SLOTS)
    edgeTstInfo: list[float] = field(default_factory=lambda: [0.0] * TOTAL_EDGE_SLOTS)
    edgeR: list[float] = field(default_factory=lambda: [0.0] * TOTAL_EDGE_SLOTS)
    calChInfo: Optional[float] = None
    graphSolved: bool = False
    chComOk: bool = False
    chComYawDeg: float = 0.0
    chComInfo: float = 0.0
    chComR: float = 0.0

    def __post_init__(self) -> None:
        if self.testNodeInfo is None:
            self.testNodeInfo = list(self.nodeInfo)
        if self.calChInfo is None:
            self.calChInfo = float(self.chInfo)


@dataclass
class FusedHeadingResult:
    fusObsDeg: list[float]
    fusSafeDeg: list[float]
    maskSafe: list[bool]
    svfBandOk: bool


@dataclass
class HeadingSnapshot:
    enabled: bool
    active: bool
    state: str  # "OFF" | "WARMING" | "MONITORING" | "CORRECTING" | "PAUSED_POSTURE" | "PAUSED_CALIB" | "PAUSED_TRACKING" | "UNAVAILABLE"
    uprightFrac: float
    svfBandOk: bool
    bufferFillSec: float
    lastInferMs: float
    maxAppliedDeg: float
    appliedYawDeg: list[float]
    targetSafeDeg: list[float]
    oriObsDeg: list[float]
    svfObsDeg: list[float]
    standingHmdY: float


@dataclass
class ControlTarget:
    targetSafeDeg: list[float]
    postSitBurst: list[bool]


# Alias matching task spec naming
LiveControl = ControlTarget


@dataclass
class CouplingState:
    svfObsDeg: list[float] = field(default_factory=lambda: [0.0] * NUM_IMUS)
    svfNodeInfo: list[float] = field(default_factory=lambda: [0.0] * NUM_IMUS)
    svfTestNodeInfo: list[float] = field(default_factory=lambda: [0.0] * NUM_IMUS)
    svfBandOk: bool = False
    calLocked: bool = False
    pausedPosture: bool = False
    sidewaysGaze: bool = False


# Alias matching task spec naming
LiveCoupling = CouplingState


@dataclass
class _RawEdgeYaws:
    dE: list[float]
    infE: list[float]
    rE: list[float]
    dCh: float
    infCh: float


@dataclass
class _ComAlignResult:
    ok: bool
    dRad: float
    inf: float
    r: float


# ---------------------------------------------------------------------------
# Main AutoHeadingRecovery class
# ---------------------------------------------------------------------------
class AutoHeadingRecovery:
    """Pure-Python 1-to-1 mirror of ``AutoHeadingRecovery.kt``."""

    # Nested type aliases matching Kotlin ``AutoHeadingRecovery.*``
    Svf4HeadingResult = Svf4HeadingResult
    FusedHeadingResult = FusedHeadingResult
    HeadingSnapshot = HeadingSnapshot
    ControlTarget = ControlTarget
    LiveControl = ControlTarget
    CouplingState = CouplingState
    LiveCoupling = CouplingState

    # Companion constants (AutoHeadingRecovery.kt L84-145)
    NUM_IMUS = 9
    NUM_EDGES = 8
    SAMPLE_HZ_5 = 5.0
    SAMPLE_DT_5 = 0.2
    RING_5HZ_CAP = 600  # 120 s @ 5 Hz
    MIN_5HZ_FRAMES = 100  # 20 s @ 5 Hz minimum
    POST_SIT_MIN_5HZ_FRAMES = 30  # 6 s @ 5 Hz clean upright post-sit minimum
    SAMPLE_HZ_25 = 25.0
    SAMPLE_DT_25 = 0.04
    RING_25HZ_CAP = 750  # 30 s @ 25 Hz
    POST_SIT_MIN_25HZ_FRAMES = 150  # 6 s @ 25 Hz clean upright tail minimum
    CAL_WINDOW_MAX_S = 60.0
    WORKER_INTERVAL_MS = 3500
    WORKER_PACE_SLICE_NS = 15_000_000
    MAX_SLEW_DEG_PER_S = 0.5
    POST_SIT_BURST_SLEW_DEG_PER_S = 1.5
    POST_SIT_RESCUE_WINDOW_S = 60.0
    POST_SIT_BURST_WINDOW_S = 45.0
    POST_SIT_MIN_INFO = 340.0
    POST_SIT_MIN_DRIFT_DEG = 15.0
    SUSTAINED_NON_UPRIGHT_MIN_S = 15.0
    SUSTAINED_5HZ_SIT_MIN_S = 75.0
    RECENT_POSTURE_25HZ_FRAMES = 50  # 2.0 s @ 25 Hz
    RECENT_POSTURE_UPRIGHT_MIN = 0.30
    MHE_GAIN = 0.12
    MIN_EDGE_INFO = 180.0
    UPRIGHT_FRAC_MIN = 0.45
    MAX_PACKET_AGE_MS = 50.0  # OnlineTrackerPositionEstimator.MAX_AGE_MS
    COM_DELTA_HUB = 0.15
    COM_MAG_THRESH = 0.10
    COM_MIN_FRAMES = 75
    COM_MIN_AH_RMS = 0.15
    COM_MIN_BODY_RMS = 0.12
    COM_CH_MIN_R = 0.92
    COM_CH_MIN_INFO = 80.0
    COM_CH_INFO_WEIGHT = 2.0
    COM_CH_MAX_AGREE_DEG = 10.0
    COM_CH_SOLO_MIN_R = 0.95
    COM_CH_SOLO_MIN_INFO = 120.0
    SIDEWAYS_GAZE_THRESH_DEG = 25.0
    SIDEWAYS_GAZE_FRAC_MIN = 0.15
    SIDEWAYS_GAZE_WINDOW_FRAMES = 125  # 25 s @ 5 Hz
    DEG_TO_RAD = DEG_TO_RAD
    RAD_TO_DEG = RAD_TO_DEG

    # Background Reference Estimator live fusion constants (L130-144)
    BG_Q_PROP_DEG_RT_S = 0.70
    BG_Q_PROP_VAR_PER_S = (BG_Q_PROP_DEG_RT_S * DEG_TO_RAD) * (BG_Q_PROP_DEG_RT_S * DEG_TO_RAD)
    BG_SIGMA_SYS_DEG = 6.0
    BG_L_CAP = 1.0 / ((BG_SIGMA_SYS_DEG * DEG_TO_RAD) * (BG_SIGMA_SYS_DEG * DEG_TO_RAD))
    BG_SIGMA_FLOOR_DEG = 15.0
    BG_L_FLOOR = 1.0 / ((BG_SIGMA_FLOOR_DEG * DEG_TO_RAD) * (BG_SIGMA_FLOOR_DEG * DEG_TO_RAD))
    BG_C_SNI = 0.15
    BG_SIGMA_ANCHOR_MAX_DEG = 25.0
    BG_SLEW_MAX_DEG_S = 0.5
    BG_GAZE_THRESH_DEG = 18.0
    BG_GAZE_HOLD_S = 0.40
    BG_TAU_BLEND_S = 2.0
    NON_UPRIGHT_MHE_FREEZE_S = 0.15
    BG_SOLVE_INTERVAL_S = 0.019

    # ------------------------------------------------------------------
    # Companion static helpers & factor-graph solvers (L146-1453)
    # ------------------------------------------------------------------
    @staticmethod
    def loadNetSafely() -> Optional[AutoHeadingOriKotlinNet]:
        try:
            return AutoHeadingOriKotlinNet.loadFromClasspath()
        except Exception as exc:
            logger.error("[AutoHeading] Failed to load bundled orientation weights: %s", exc)
            return None

    @staticmethod
    def isEdgeActiveForTopology(
        e: int,
        dropWaist: bool,
        dropLeftArm: bool,
        dropRightArm: bool,
    ) -> bool:
        if e in (0, 1):
            return not dropWaist
        if e in (2, 3, 4, 5):
            return True
        if e == 6:
            return not dropLeftArm
        if e == 7:
            return not dropRightArm
        if e == EDGE_HIP_CHEST_DIRECT:
            return True
        return False

    @staticmethod
    def _isReportedMeanEdge(
        e: int,
        dropWaist: bool,
        dropLeftArm: bool,
        dropRightArm: bool,
    ) -> bool:
        if e in (0, 1):
            return not dropWaist
        if e in (2, 3, 4, 5):
            return True
        if e == 6:
            return not dropLeftArm
        if e == 7:
            return not dropRightArm
        if e == EDGE_HIP_CHEST_DIRECT:
            return dropWaist
        return False

    @staticmethod
    def _vec2dPearsonR(
        ax: Sequence[float] | np.ndarray,
        az: Sequence[float] | np.ndarray,
        bx: Sequence[float] | np.ndarray,
        bz: Sequence[float] | np.ndarray,
        n: int,
    ) -> float:
        num = 0.0
        na2 = 0.0
        nb2 = 0.0
        for i in range(n):
            axi = float(ax[i])
            azi = float(az[i])
            bxi = float(bx[i])
            bzi = float(bz[i])
            if not (
                math.isfinite(axi)
                and math.isfinite(azi)
                and math.isfinite(bxi)
                and math.isfinite(bzi)
            ):
                continue
            num += axi * bxi + azi * bzi
            na2 += axi * axi + azi * azi
            nb2 += bxi * bxi + bzi * bzi
        r = num / (math.sqrt(na2) * math.sqrt(nb2) + 1e-12)
        return r if math.isfinite(r) else 0.0

    @classmethod
    def buildPathPropSvf4Result(
        cls,
        dTst: Sequence[float],
        infTst: Sequence[float],
        rTst: Sequence[float],
        dChTst: float,
        infChTst: float,
        calLocked: bool,
        calEdgeLocked: Sequence[bool],
        calEdgeYaw: Sequence[float],
        calEdgeInfo: Sequence[float],
        calChLocked: bool,
        calChYaw: float,
        calChInfo: float,
        upFrac: float,
        tstAcRms: float,
        dropWaist: bool = False,
        dropLeftArm: bool = False,
        dropRightArm: bool = False,
        dChComRad: float = 0.0,
        infChCom: float = 0.0,
        rChCom: float = 0.0,
        chComOk: bool = False,
    ) -> Svf4HeadingResult:
        """Compatibility alias delegating directly to ``buildFactorGraphSvf4Result``."""
        return cls.buildFactorGraphSvf4Result(
            dTst=dTst,
            infTst=infTst,
            rTst=rTst,
            dChTst=dChTst,
            infChTst=infChTst,
            calLocked=calLocked,
            calEdgeLocked=calEdgeLocked,
            calEdgeYaw=calEdgeYaw,
            calEdgeInfo=calEdgeInfo,
            calChLocked=calChLocked,
            calChYaw=calChYaw,
            calChInfo=calChInfo,
            upFrac=upFrac,
            tstAcRms=tstAcRms,
            dropWaist=dropWaist,
            dropLeftArm=dropLeftArm,
            dropRightArm=dropRightArm,
            dChComRad=dChComRad,
            infChCom=infChCom,
            rChCom=rChCom,
            chComOk=chComOk,
        )

    @classmethod
    def buildFactorGraphSvf4Result(
        cls,
        dTst: Sequence[float],
        infTst: Sequence[float],
        rTst: Sequence[float],
        dChTst: float,
        infChTst: float,
        calLocked: bool,
        calEdgeLocked: Sequence[bool],
        calEdgeYaw: Sequence[float],
        calEdgeInfo: Sequence[float],
        calChLocked: bool,
        calChYaw: float,
        calChInfo: float,
        upFrac: float,
        tstAcRms: float,
        dropWaist: bool = False,
        dropLeftArm: bool = False,
        dropRightArm: bool = False,
        dChComRad: float = 0.0,
        infChCom: float = 0.0,
        rChCom: float = 0.0,
        chComOk: bool = False,
    ) -> Svf4HeadingResult:
        """Circular Weighted Least-Squares / Cauchy-IRLS Gauss-Newton SVF4 Solver on S^1."""
        n_edge_slots = len(dTst)
        d_net = [0.0] * n_edge_slots
        edge_ok = [False] * n_edge_slots
        edge_cal_copy = [0.0] * TOTAL_EDGE_SLOTS
        edge_tst_copy = [0.0] * TOTAL_EDGE_SLOTS
        edge_r_copy = [0.0] * TOTAL_EDGE_SLOTS
        inf_harm = [0.0] * n_edge_slots
        w_base = [0.0] * n_edge_slots

        min_edge_info = cls.MIN_EDGE_INFO
        n_cal_yaw = len(calEdgeYaw)
        n_cal_inf = len(calEdgeInfo)
        n_cal_lock = len(calEdgeLocked)

        for e in range(n_edge_slots):
            d_tst_e = float(dTst[e])
            inf_tst_e = float(infTst[e])
            r_tst_e = float(rTst[e])
            finite_tst_e = (
                math.isfinite(d_tst_e)
                and math.isfinite(inf_tst_e)
                and math.isfinite(r_tst_e)
            )
            if e < TOTAL_EDGE_SLOTS:
                edge_tst_copy[e] = inf_tst_e if math.isfinite(inf_tst_e) else 0.0
                edge_r_copy[e] = r_tst_e if math.isfinite(r_tst_e) else 0.0
                if e < n_cal_inf:
                    ci = float(calEdgeInfo[e])
                    if math.isfinite(ci):
                        edge_cal_copy[e] = ci
            if not cls.isEdgeActiveForTopology(e, dropWaist, dropLeftArm, dropRightArm):
                continue
            cal_yaw_e = float(calEdgeYaw[e]) if e < n_cal_yaw else 0.0
            cal_inf_e = float(calEdgeInfo[e]) if e < n_cal_inf else 0.0
            cal_ok_e = (not calLocked) or (
                e < n_cal_lock
                and bool(calEdgeLocked[e])
                and math.isfinite(cal_yaw_e)
                and math.isfinite(cal_inf_e)
                and cal_inf_e >= min_edge_info
            )
            if finite_tst_e and cal_ok_e and inf_tst_e >= min_edge_info:
                d_net[e] = _wrap_rad(d_tst_e - cal_yaw_e) if calLocked else _wrap_rad(d_tst_e)
                edge_ok[e] = True
                inf_c = cal_inf_e if (calLocked and e < n_cal_inf) else inf_tst_e
                ih = 2.0 * inf_tst_e * inf_c / max(1.0, inf_tst_e + inf_c)
                inf_harm[e] = ih
                r_c = _clamp(r_tst_e, 0.5, 0.999)
                q_r = max(0.10, (r_c - 0.50) / 0.50)
                w_base[e] = _clamp(ih / 500.0, 0.10, 3.0) * (q_r * q_r)

        d_ch_tst_f = float(dChTst)
        inf_ch_tst_f = float(infChTst)
        eff_d_ch_tst = d_ch_tst_f if math.isfinite(d_ch_tst_f) else 0.0
        eff_inf_ch_tst = (
            inf_ch_tst_f
            if (math.isfinite(d_ch_tst_f) and math.isfinite(inf_ch_tst_f))
            else 0.0
        )
        d_ch_com_f = float(dChComRad)
        inf_ch_com_f = float(infChCom)
        r_ch_com_f = float(rChCom)
        ch_com_finite = (
            math.isfinite(d_ch_com_f)
            and math.isfinite(inf_ch_com_f)
            and math.isfinite(r_ch_com_f)
        )
        ch_com_deg = _wrap_deg(d_ch_com_f * RAD_TO_DEG) if ch_com_finite else 0.0
        if (
            chComOk
            and ch_com_finite
            and inf_ch_com_f >= cls.COM_CH_MIN_INFO
            and r_ch_com_f >= cls.COM_CH_MIN_R
        ):
            w_l = inf_ch_com_f * cls.COM_CH_INFO_WEIGHT
            if eff_inf_ch_tst >= min_edge_info * 0.5:
                diff_deg = _wrap_deg((d_ch_com_f - eff_d_ch_tst) * RAD_TO_DEG)
                if abs(diff_deg) <= cls.COM_CH_MAX_AGREE_DEG:
                    eff_d_ch_tst = _wrap_rad(
                        eff_d_ch_tst
                        + (w_l / (eff_inf_ch_tst + w_l)) * (diff_deg * DEG_TO_RAD)
                    )
                    eff_inf_ch_tst += w_l
            elif (
                r_ch_com_f >= cls.COM_CH_SOLO_MIN_R
                and inf_ch_com_f >= cls.COM_CH_SOLO_MIN_INFO
            ):
                eff_d_ch_tst = d_ch_com_f
                eff_inf_ch_tst = w_l

        cal_ch_yaw_f = float(calChYaw)
        cal_ch_info_f = float(calChInfo)
        cal_ch_finite = math.isfinite(cal_ch_yaw_f) and math.isfinite(cal_ch_info_f)
        if calLocked:
            ch_ok = (
                calChLocked
                and cal_ch_finite
                and (eff_inf_ch_tst >= min_edge_info * 0.5)
                and (cal_ch_info_f >= min_edge_info * 0.5)
            )
        else:
            ch_ok = eff_inf_ch_tst >= min_edge_info * 0.5
        if ch_ok:
            d_ch_net = (
                _wrap_rad(eff_d_ch_tst - cal_ch_yaw_f)
                if calLocked
                else _wrap_rad(eff_d_ch_tst)
            )
        else:
            d_ch_net = 0.0

        room_rad = [0.0] * NUM_IMUS
        room_ok = [False] * NUM_IMUS
        node_info = [0.0] * NUM_IMUS
        test_node_info = [0.0] * NUM_IMUS

        if ch_ok:
            # 1. Widest-path Dijkstra spanning-tree initialization on S^1 rooted at CHEST(2)
            best_bot = [0.0] * NUM_IMUS
            visited = [False] * NUM_IMUS
            room_ok[IMU_CHEST] = True
            room_rad[IMU_CHEST] = d_ch_net
            best_bot[IMU_CHEST] = eff_inf_ch_tst

            for _ in range(NUM_IMUS):
                best_u = -1
                best_val = 0.0
                for k in range(NUM_IMUS):
                    if dropWaist and k == IMU_WAIST:
                        continue
                    if dropLeftArm and k == IMU_L_UA:
                        continue
                    if dropRightArm and k == IMU_R_UA:
                        continue
                    if not visited[k] and best_bot[k] > best_val:
                        best_val = best_bot[k]
                        best_u = k
                if best_u < 0:
                    break
                visited[best_u] = True

                for ed in ALL_EDGES:
                    e = ed.index
                    if e >= n_edge_slots or not edge_ok[e]:
                        continue
                    p = ed.parent
                    c = ed.child
                    if dropWaist and (p == IMU_WAIST or c == IMU_WAIST):
                        continue
                    if dropLeftArm and (p == IMU_L_UA or c == IMU_L_UA):
                        continue
                    if dropRightArm and (p == IMU_R_UA or c == IMU_R_UA):
                        continue
                    cand_bot = min(best_val, inf_harm[e])
                    if best_u == p and not visited[c] and cand_bot > best_bot[c]:
                        best_bot[c] = cand_bot
                        room_rad[c] = _wrap_rad(room_rad[p] + d_net[e])
                        room_ok[c] = True
                    elif best_u == c and not visited[p] and cand_bot > best_bot[p]:
                        best_bot[p] = cand_bot
                        room_rad[p] = _wrap_rad(room_rad[c] - d_net[e])
                        room_ok[p] = True

            # 2. 8 iterations of Cauchy-IRLS Circular Gauss-Newton on (S^1)^9
            # (CHEST(2) gauge anchored to d_ch_net)
            h_mat = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
            l_mat = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
            rhs_vec = np.zeros(NUM_IMUS, dtype=np.float64)
            dx_vec = np.zeros(NUM_IMUS, dtype=np.float64)
            is_free = [
                (
                    k != IMU_CHEST
                    and room_ok[k]
                    and not (dropWaist and k == IMU_WAIST)
                    and not (dropLeftArm and k == IMU_L_UA)
                    and not (dropRightArm and k == IMU_R_UA)
                )
                for k in range(NUM_IMUS)
            ]
            delta_cauchy_rad = 6.0 * DEG_TO_RAD

            for _ in range(8):
                h_mat.fill(0.0)
                rhs_vec.fill(0.0)
                for k in range(NUM_IMUS):
                    if not is_free[k]:
                        h_mat[k * NUM_IMUS + k] = 1.0
                for ed in ALL_EDGES:
                    e = ed.index
                    if e >= n_edge_slots or not edge_ok[e]:
                        continue
                    p = ed.parent
                    c = ed.child
                    if not room_ok[p] or not room_ok[c]:
                        continue
                    if dropWaist and (p == IMU_WAIST or c == IMU_WAIST):
                        continue
                    if dropLeftArm and (p == IMU_L_UA or c == IMU_L_UA):
                        continue
                    if dropRightArm and (p == IMU_R_UA or c == IMU_R_UA):
                        continue
                    res = _wrap_rad(room_rad[c] - room_rad[p] - d_net[e])
                    r_rat = res / delta_cauchy_rad
                    w = w_base[e] / (1.0 + r_rat * r_rat)
                    if is_free[c]:
                        rhs_vec[c] -= w * res
                        h_mat[c * NUM_IMUS + c] += w
                    if is_free[p]:
                        rhs_vec[p] += w * res
                        h_mat[p * NUM_IMUS + p] += w
                    if is_free[p] and is_free[c]:
                        h_mat[p * NUM_IMUS + c] -= w
                        h_mat[c * NUM_IMUS + p] -= w
                # Kotlin IkMath.solveSpdCholeskyInPlace -> scipy.linalg.cholesky / cho_solve
                if not IkMath.solveSpdCholeskyInPlace(
                    NUM_IMUS, h_mat, rhs_vec, dx_vec, l_mat, regEps=1e-9
                ):
                    break
                max_step = 0.0
                for k in range(NUM_IMUS):
                    if is_free[k]:
                        d = _clamp(float(dx_vec[k]), -0.35, 0.35)
                        room_rad[k] = _wrap_rad(room_rad[k] + d)
                        ad = abs(d)
                        if ad > max_step:
                            max_step = ad
                if max_step < 1e-7:
                    break

            # 3. Monotonic cycle-aware node precision (E8 // (E0 + E1) boost on torso cycle)
            node_info[IMU_CHEST] = eff_inf_ch_tst
            test_node_info[IMU_CHEST] = eff_inf_ch_tst

            e_dir = EDGE_HIP_CHEST_DIRECT
            has_dir = e_dir < n_edge_slots and edge_ok[e_dir]
            if dropWaist:
                if room_ok[IMU_HIP] and has_dir:
                    inf_dir = float(infTst[e_dir])
                    node_info[IMU_HIP] = inf_dir
                    test_node_info[IMU_HIP] = inf_dir
                    room_ok[IMU_WAIST] = True
                    room_rad[IMU_WAIST] = room_rad[IMU_HIP]
                    node_info[IMU_WAIST] = inf_dir
                    test_node_info[IMU_WAIST] = inf_dir
            else:
                has_01 = n_edge_slots >= 2 and edge_ok[0] and edge_ok[1]
                two_hop_hip = min(float(infTst[0]), float(infTst[1])) if has_01 else 0.0
                dir_hip = float(infTst[e_dir]) if has_dir else 0.0
                if room_ok[IMU_HIP]:
                    if dir_hip > 0.0 and two_hop_hip > 0.0:
                        hip_inf = max(dir_hip, two_hop_hip) + 0.5 * min(dir_hip, two_hop_hip)
                    else:
                        hip_inf = max(dir_hip, two_hop_hip)
                    node_info[IMU_HIP] = hip_inf
                    test_node_info[IMU_HIP] = hip_inf
                if room_ok[IMU_WAIST]:
                    dir_waist = float(infTst[1]) if (n_edge_slots > 1 and edge_ok[1]) else 0.0
                    via_hip_waist = (
                        min(float(infTst[0]), float(infTst[e_dir]))
                        if (n_edge_slots > 0 and edge_ok[0] and has_dir)
                        else 0.0
                    )
                    waist_inf = dir_waist if dir_waist > 0.0 else via_hip_waist
                    node_info[IMU_WAIST] = waist_inf
                    test_node_info[IMU_WAIST] = waist_inf

            if not dropLeftArm and room_ok[IMU_L_UA] and n_edge_slots > 6 and edge_ok[6]:
                ua_inf = min(float(infTst[6]), node_info[IMU_CHEST])
                node_info[IMU_L_UA] = ua_inf
                test_node_info[IMU_L_UA] = ua_inf
            if not dropRightArm and room_ok[IMU_R_UA] and n_edge_slots > 7 and edge_ok[7]:
                ua_inf = min(float(infTst[7]), node_info[IMU_CHEST])
                node_info[IMU_R_UA] = ua_inf
                test_node_info[IMU_R_UA] = ua_inf
            if room_ok[IMU_HIP]:
                if room_ok[IMU_L_THIGH] and n_edge_slots > 2 and edge_ok[2]:
                    i2 = float(infTst[2])
                    node_info[IMU_L_THIGH] = i2
                    test_node_info[IMU_L_THIGH] = i2
                    if room_ok[IMU_L_SHIN] and n_edge_slots > 4 and edge_ok[4]:
                        i4 = float(infTst[4])
                        node_info[IMU_L_SHIN] = i4
                        test_node_info[IMU_L_SHIN] = i4
                if room_ok[IMU_R_THIGH] and n_edge_slots > 3 and edge_ok[3]:
                    i3 = float(infTst[3])
                    node_info[IMU_R_THIGH] = i3
                    test_node_info[IMU_R_THIGH] = i3
                    if room_ok[IMU_R_SHIN] and n_edge_slots > 5 and edge_ok[5]:
                        i5 = float(infTst[5])
                        node_info[IMU_R_SHIN] = i5
                        test_node_info[IMU_R_SHIN] = i5

        cor_obs_deg = [0.0] * NUM_IMUS
        for k in range(NUM_IMUS):
            if room_ok[k] and math.isfinite(room_rad[k]):
                cor_obs_deg[k] = _wrap_deg(room_rad[k] * RAD_TO_DEG)
            else:
                room_ok[k] = False
                cor_obs_deg[k] = 0.0

        mean_r = 0.0
        active_count = 0
        for e in range(n_edge_slots):
            re_val = float(rTst[e])
            if cls._isReportedMeanEdge(e, dropWaist, dropLeftArm, dropRightArm) and math.isfinite(re_val):
                mean_r += re_val
                active_count += 1
        if active_count > 0:
            mean_r /= active_count
        ch_info_out = eff_inf_ch_tst if (room_ok[0] and math.isfinite(eff_inf_ch_tst)) else 0.0
        up_frac_f = float(upFrac)
        tst_ac_f = float(tstAcRms)

        return Svf4HeadingResult(
            corObsDeg=cor_obs_deg,
            maskObs=room_ok,
            nodeInfo=node_info,
            chInfo=ch_info_out,
            uprightFrac=up_frac_f if math.isfinite(up_frac_f) else 0.0,
            meanEdgeR=mean_r if math.isfinite(mean_r) else 0.0,
            tstAcRms=tst_ac_f if math.isfinite(tst_ac_f) else 0.0,
            testNodeInfo=test_node_info,
            edgeOk=edge_ok,
            dNetRad=d_net,
            edgeCalInfo=edge_cal_copy,
            edgeTstInfo=edge_tst_copy,
            edgeR=edge_r_copy,
            calChInfo=(cal_ch_info_f if cal_ch_finite else 0.0) if calLocked else eff_inf_ch_tst,
            graphSolved=True,
            chComOk=bool(chComOk and ch_com_finite),
            chComYawDeg=ch_com_deg if (chComOk and ch_com_finite) else 0.0,
            chComInfo=inf_ch_com_f if ch_com_finite else 0.0,
            chComR=r_ch_com_f if ch_com_finite else 0.0,
        )

    @classmethod
    def fuseSvf4AndTinyOri(
        cls,
        svf: Svf4HeadingResult,
        ori: InferenceResult,
        upFrac: float,
        calAcRms: float,
        tstAcRms: float,
        calLocked: bool = False,
        recentSvfVeto: Optional[Sequence[bool]] = None,
        timeSinceUprightS: float = 999.0,
        edgeLocalOppose: Optional[Sequence[bool]] = None,
        dropWaist: bool = False,
        dropLeftArm: bool = False,
        dropRightArm: bool = False,
        appliedYawDeg: Optional[Sequence[float]] = None,
        sidewaysGazeActive: bool = False,
        strapAllGreen: bool = True,
    ) -> FusedHeadingResult:
        """Fuse physical SVF4 yaw estimates with the 5 Hz orientation model (``AutoHeadingOriKotlinNet``)."""
        up_f = float(upFrac)
        cal_ac_f = float(calAcRms)
        tst_ac_f = float(tstAcRms)
        if (
            not math.isfinite(up_f)
            or up_f < cls.UPRIGHT_FRAC_MIN
            or not math.isfinite(tst_ac_f)
            or not math.isfinite(cal_ac_f)
        ):
            hold_safe = [0.0] * NUM_IMUS
            for k in range(NUM_IMUS):
                raw = _get_f64(appliedYawDeg, k, 0.0)
                if dropLeftArm and k == IMU_L_UA:
                    v = 0.0
                elif dropRightArm and k == IMU_R_UA:
                    v = 0.0
                elif dropWaist and k == IMU_WAIST:
                    v = _get_f64(appliedYawDeg, IMU_HIP, 0.0)
                else:
                    v = raw
                hold_safe[k] = v if math.isfinite(v) else 0.0
            return FusedHeadingResult(
                fusObsDeg=[0.0] * NUM_IMUS,
                fusSafeDeg=hold_safe,
                maskSafe=[abs(hold_safe[k]) > 0.25 for k in range(NUM_IMUS)],
                svfBandOk=False,
            )

        svf_yaw_deg = [0.0] * NUM_IMUS
        svf_valid = [False] * NUM_IMUS
        svf_node_info = [0.0] * NUM_IMUS
        svf_test_node_info = [0.0] * NUM_IMUS
        ori_yaw_deg = [0.0] * NUM_IMUS
        ori_zero_firm_deg = [0.0] * NUM_IMUS
        ori_zero_firm_mask = [False] * NUM_IMUS

        for k in range(NUM_IMUS):
            sv = _get_f64(svf.corObsDeg, k, math.nan)
            ni = _get_f64(svf.nodeInfo, k, math.nan)
            tni = _get_f64(svf.testNodeInfo, k, 0.0)
            svf_yaw_deg[k] = sv if math.isfinite(sv) else 0.0
            svf_valid[k] = _get_bool(svf.maskObs, k, False) and math.isfinite(sv) and math.isfinite(ni)
            svf_node_info[k] = ni if math.isfinite(ni) else 0.0
            svf_test_node_info[k] = tni if math.isfinite(tni) else 0.0

            ov = _get_f64(ori.corObsDeg, k, math.nan)
            oz = _get_f64(ori.corZfirmDeg, k, math.nan)
            ori_yaw_deg[k] = ov if math.isfinite(ov) else 0.0
            ori_zero_firm_deg[k] = oz if math.isfinite(oz) else 0.0
            ori_zero_firm_mask[k] = (
                _get_bool(ori.maskZfirm, k, False)
                and math.isfinite(ov)
                and math.isfinite(oz)
            )

        ori_active = ori.activeMask
        n_ori_active = len(ori_active)
        room_sig_raw = float(ori.roomSigDeg)
        room_sig_safe = room_sig_raw if (math.isfinite(room_sig_raw) and room_sig_raw > 0.0) else 120.0
        ori_sigma_deg = [0.0] * NUM_IMUS
        ori_sigma_deg[0] = room_sig_safe
        for idx in range(1, NUM_IMUS):
            raw_s = _get_f64(ori.relSigDeg, idx - 1, 120.0)
            ori_sigma_deg[idx] = raw_s if (math.isfinite(raw_s) and raw_s > 0.0) else 120.0

        svf_mean_edge_r = float(svf.meanEdgeR) if math.isfinite(float(svf.meanEdgeR)) else 0.0
        svf_ch_info = float(svf.chInfo) if math.isfinite(float(svf.chInfo)) else 0.0
        svf_band_ok = (0.20 <= cal_ac_f <= 1.25) and (0.20 <= tst_ac_f <= 1.25) and (svf_mean_edge_r >= 0.85)
        ori_room_zero_firm_deg = ori_zero_firm_deg[0]

        def is_slot_active(j: int) -> bool:
            if j == IMU_WAIST and dropWaist:
                return False
            if j == IMU_L_UA and dropLeftArm:
                return False
            if j == IMU_R_UA and dropRightArm:
                return False
            return j >= n_ori_active or bool(ori_active[j])

        # Room-yaw consensus strictly across active physical trackers
        active_svf_vals = np.zeros(NUM_IMUS, dtype=np.float64)
        active_count = 0
        active_ori_zf_vals = np.zeros(NUM_IMUS, dtype=np.float64)
        active_ori_count = 0
        min_edge_info = cls.MIN_EDGE_INFO
        for j in range(NUM_IMUS):
            if not is_slot_active(j):
                continue
            active_ori_zf_vals[active_ori_count] = ori_zero_firm_deg[j]
            active_ori_count += 1
            n_info = max(svf_node_info[j], svf_ch_info) if j == IMU_CHEST else svf_node_info[j]
            if svf_valid[j] and svf_band_ok and n_info >= min_edge_info:
                n_w = 0.50 * min(1.0, max(0.0, (n_info - min_edge_info) / 500.0))
            else:
                n_w = 0.0
            if n_w >= 0.18:
                active_svf_vals[active_count] = svf_yaw_deg[j]
                active_count += 1

        ch_room_info = max(svf_node_info[IMU_CHEST], svf_ch_info)
        has_svf_room = (active_count >= 2) or (
            svf_valid[IMU_CHEST] and svf_band_ok and ch_room_info >= 90.0
        )
        svf_room_med = (
            IkMath.medianInPlace(active_svf_vals, active_count)
            if active_count > 0
            else svf_yaw_deg[IMU_CHEST]
        )
        ori_median_zf_deg = (
            IkMath.medianInPlace(active_ori_zf_vals, active_ori_count)
            if active_ori_count > 0
            else 0.0
        )

        if svf.graphSolved:
            return cls.fuseUnifiedFactorGraph(
                svf=svf,
                ori=ori,
                svfYawDeg=svf_yaw_deg,
                svfValid=svf_valid,
                svfNodeInfo=svf_node_info,
                svfTestNodeInfo=svf_test_node_info,
                oriYawDeg=ori_yaw_deg,
                oriZeroFirmDeg=ori_zero_firm_deg,
                oriZeroFirmMask=ori_zero_firm_mask,
                oriSigmaDeg=ori_sigma_deg,
                oriRoomZeroFirmDeg=ori_room_zero_firm_deg,
                oriMedianZeroFirmDeg=ori_median_zf_deg,
                svfBandOk=svf_band_ok,
                hasSvfRoom=has_svf_room,
                activeCount=active_count,
                svfRoomMed=svf_room_med,
                tstAcRms=tst_ac_f,
                calLocked=calLocked,
                recentSvfVeto=recentSvfVeto,
                timeSinceUprightS=timeSinceUprightS,
                edgeLocalOppose=edgeLocalOppose,
                dropWaist=dropWaist,
                dropLeftArm=dropLeftArm,
                dropRightArm=dropRightArm,
                appliedYawDeg=appliedYawDeg,
                sidewaysGazeActive=sidewaysGazeActive,
                strapAllGreen=strapAllGreen,
                isSlotActive=is_slot_active,
            )

        # Fallback scalar fusion for hand-constructed Svf4HeadingResult (graphSolved = False)
        fus_obs = [0.0] * NUM_IMUS
        fus_safe = [0.0] * NUM_IMUS
        mask_safe = [False] * NUM_IMUS

        for k in range(NUM_IMUS):
            if dropLeftArm and k == IMU_L_UA:
                continue
            if dropRightArm and k == IMU_R_UA:
                continue
            if dropWaist and k == IMU_WAIST:
                continue
            raw_hold = _get_f64(appliedYawDeg, k, 0.0)
            hold_yaw = raw_hold if math.isfinite(raw_hold) else 0.0

            edge_info = max(svf_node_info[k], svf_ch_info) if k == IMU_CHEST else svf_node_info[k]
            test_edge_info = (
                max(svf_test_node_info[k], svf_ch_info)
                if k == IMU_CHEST
                else svf_test_node_info[k]
            )
            svf_edge_valid = (
                svf_valid[k]
                and svf_band_ok
                and (edge_info >= min_edge_info)
                and (k != IMU_HIP or svf_ch_info >= min_edge_info * 0.5)
            )
            eff_edge_info = edge_info * 1.45 if (k == 0 or k == 2) else edge_info
            svf_weight = (
                0.80 * min(1.0, max(0.0, (eff_edge_info - min_edge_info) / 450.0))
                if svf_edge_valid
                else 0.0
            )

            agree_deg = abs(_wrap_deg(svf_yaw_deg[k] - ori_yaw_deg[k]))
            same_sign = (svf_yaw_deg[k] * ori_yaw_deg[k]) > 0.0
            if svf_edge_valid and abs(svf_yaw_deg[k]) >= 18.0 and ori_sigma_deg[k] > 14.0:
                blended_yaw_deg = svf_yaw_deg[k]
            else:
                blended_yaw_deg = _wrap_deg(
                    ori_yaw_deg[k] + svf_weight * _wrap_deg(svf_yaw_deg[k] - ori_yaw_deg[k])
                )
            if (
                svf_edge_valid
                and svf_weight >= 0.18
                and agree_deg > 8.0
                and same_sign
                and abs(ori_yaw_deg[k]) > abs(svf_yaw_deg[k])
            ):
                fused_yaw_deg = svf_yaw_deg[k]
            else:
                fused_yaw_deg = blended_yaw_deg
            fus_obs[k] = fused_yaw_deg

            vetoed_k = _get_bool(recentSvfVeto, k, False)
            edge_opp_k = _get_bool(edgeLocalOppose, k, False)
            direct_svf_oppose = (svf_edge_valid and agree_deg > 8.0) or edge_opp_k
            quiet_standing = (not svf_band_ok) and tst_ac_f < 0.20

            if svf_edge_valid and svf_weight >= 0.18:
                if (
                    agree_deg <= 8.0 and (ori_zero_firm_mask[k] or abs(svf_yaw_deg[k]) >= 3.2)
                ) or (same_sign and min(abs(svf_yaw_deg[k]), abs(ori_yaw_deg[k])) >= 4.0):
                    r = cls.softRampDeg(fused_yaw_deg)
                    if (
                        abs(r) < 1e-6
                        and abs(hold_yaw) > 0.25
                        and not (abs(svf_yaw_deg[k]) <= 2.5 and abs(ori_yaw_deg[k]) <= 2.5)
                    ):
                        fus_safe[k] = hold_yaw
                    else:
                        fus_safe[k] = r
                elif abs(svf_yaw_deg[k]) >= 18.0 and (
                    ori_sigma_deg[k] > 12.0 or abs(ori_yaw_deg[k]) > 12.0
                ):
                    fus_safe[k] = svf_yaw_deg[k]
                elif (
                    calLocked
                    and timeSinceUprightS <= cls.POST_SIT_RESCUE_WINDOW_S
                    and test_edge_info >= cls.POST_SIT_MIN_INFO
                    and abs(svf_yaw_deg[k]) >= cls.POST_SIT_MIN_DRIFT_DEG
                ):
                    fus_safe[k] = svf_yaw_deg[k]
                elif (
                    ori_zero_firm_mask[k]
                    and (svf_yaw_deg[k] * ori_zero_firm_deg[k] > 0.0)
                    and abs(svf_yaw_deg[k]) >= 3.2
                ):
                    capped = (
                        svf_yaw_deg[k]
                        if abs(ori_zero_firm_deg[k]) > abs(svf_yaw_deg[k])
                        else ori_zero_firm_deg[k]
                    )
                    ramped = cls.softRampDeg(capped)
                    fus_safe[k] = hold_yaw if (abs(ramped) < 1e-6 and abs(hold_yaw) > 0.25) else ramped
                else:
                    fus_safe[k] = hold_yaw
            else:
                if (
                    not svf_band_ok
                    or not has_svf_room
                    or abs(_wrap_deg(ori_room_zero_firm_deg - svf_room_med)) > 8.0
                ):
                    if quiet_standing or vetoed_k or direct_svf_oppose:
                        fus_safe[k] = hold_yaw
                    else:
                        svf_strong_corroborated = (
                            svf_band_ok
                            and active_count >= 2
                            and abs(svf_room_med) >= 12.0
                            and (svf_room_med * ori_room_zero_firm_deg > 0.0)
                        )
                        base_room = svf_room_med if svf_strong_corroborated else 0.0
                        rel_only = _wrap_deg(ori_zero_firm_deg[k] - ori_median_zf_deg)
                        cand = _wrap_deg(base_room + rel_only) if abs(rel_only) > 0.25 else base_room
                        accept_cand = (
                            abs(cand) > 0.25
                            and (abs(rel_only) > 0.25 or abs(base_room) >= 3.2)
                            and not (base_room == 0.0 and abs(rel_only) <= 2.5)
                        )
                        fus_safe[k] = cand if accept_cand else hold_yaw
                elif ori_zero_firm_mask[k] and not vetoed_k and not direct_svf_oppose:
                    fus_safe[k] = ori_zero_firm_deg[k]
                else:
                    fus_safe[k] = hold_yaw
            mask_safe[k] = abs(fus_safe[k]) > 0.25

        if dropWaist:
            fus_obs[IMU_WAIST] = fus_obs[IMU_HIP]
            fus_safe[IMU_WAIST] = fus_safe[IMU_HIP]
        for k in range(NUM_IMUS):
            if not math.isfinite(fus_obs[k]):
                fus_obs[k] = 0.0
            if not math.isfinite(fus_safe[k]):
                raw = _get_f64(appliedYawDeg, k, 0.0)
                fus_safe[k] = raw if math.isfinite(raw) else 0.0
            mask_safe[k] = abs(fus_safe[k]) > 0.25
        return FusedHeadingResult(fus_obs, fus_safe, mask_safe, svf_band_ok)

    @staticmethod
    def softRampDeg(yawDeg: float) -> float:
        mag = abs(yawDeg)
        if mag <= 3.2:
            return 0.0
        r_low = min(1.0, (mag - 3.2) / 4.5)
        y_low = (mag - 2.4 * (1.0 - 0.5 * r_low)) * r_low
        t_high = _clamp((mag - 13.5) / 7.0, 0.0, 1.0)
        s_high = t_high * t_high * (3.0 - 2.0 * t_high)
        return _sign(yawDeg) * (y_low + s_high * (mag - y_low))

    @staticmethod
    def softRampHighConfDeg(yawDeg: float) -> float:
        mag = abs(yawDeg)
        if mag <= 3.0:
            return 0.0
        t = _clamp((mag - 3.0) / 3.0, 0.0, 1.0)
        s = t * t * (3.0 - 2.0 * t)
        return _sign(yawDeg) * (mag * s)

    @classmethod
    def softRampBlendDeg(cls, yawDeg: float, strongConf: float) -> float:
        r_low = cls.softRampDeg(yawDeg)
        if strongConf <= 1e-6:
            return r_low
        r_high = cls.softRampHighConfDeg(yawDeg)
        return r_low + _clamp(strongConf, 0.0, 1.0) * (r_high - r_low)

    @classmethod
    def rampOrHold(
        cls,
        yawDeg: float,
        holdYaw: float,
        allowClearZero: bool,
        strongConf: float = 0.0,
    ) -> float:
        r = cls.softRampBlendDeg(yawDeg, strongConf)
        hold_floor = 0.35
        return holdYaw if (abs(r) < hold_floor and abs(holdYaw) > 0.25 and not allowClearZero) else r

    @classmethod
    def fuseUnifiedFactorGraph(
        cls,
        svf: Svf4HeadingResult,
        ori: InferenceResult,
        svfYawDeg: list[float],
        svfValid: list[bool],
        svfNodeInfo: list[float],
        svfTestNodeInfo: list[float],
        oriYawDeg: list[float],
        oriZeroFirmDeg: list[float],
        oriZeroFirmMask: list[bool],
        oriSigmaDeg: list[float],
        oriRoomZeroFirmDeg: float,
        oriMedianZeroFirmDeg: float,
        svfBandOk: bool,
        hasSvfRoom: bool,
        activeCount: int,
        svfRoomMed: float,
        tstAcRms: float,
        calLocked: bool,
        recentSvfVeto: Optional[Sequence[bool]],
        timeSinceUprightS: float,
        edgeLocalOppose: Optional[Sequence[bool]],
        dropWaist: bool,
        dropLeftArm: bool,
        dropRightArm: bool,
        appliedYawDeg: Optional[Sequence[float]],
        sidewaysGazeActive: bool,
        strapAllGreen: bool,
        isSlotActive: Callable[[int], bool],
    ) -> FusedHeadingResult:
        quiet_standing = (not svfBandOk) and tstAcRms < 0.20
        svf_strong_corroborated = (
            svfBandOk
            and activeCount >= 2
            and abs(svfRoomMed) >= 12.0
            and (svfRoomMed * oriRoomZeroFirmDeg > 0.0)
        )
        room_uncorr = (
            not svfBandOk
            or not hasSvfRoom
            or abs(_wrap_deg(oriRoomZeroFirmDeg - svfRoomMed)) > 8.0
        )

        node_edge_info = [0.0] * NUM_IMUS
        node_test_info = [0.0] * NUM_IMUS
        svf_edge_valid = [False] * NUM_IMUS
        svf_strong_conf = [0.0] * NUM_IMUS
        vetoed = [False] * NUM_IMUS
        edge_opp = [False] * NUM_IMUS
        agree_deg = [0.0] * NUM_IMUS
        same_sign = [False] * NUM_IMUS
        agree_ok = [False] * NUM_IMUS
        same_sign_min4 = [False] * NUM_IMUS
        ori_agrees = [False] * NUM_IMUS
        is_post_sit_rescue = [False] * NUM_IMUS
        ori_room_w = [0.0] * NUM_IMUS
        ori_room_target = [0.0] * NUM_IMUS
        zero_prior_w = [1e-4] * NUM_IMUS

        svf_edge_ok = svf.edgeOk
        n_svf_edge_ok = len(svf_edge_ok)
        svf_edge_cal = svf.edgeCalInfo
        n_svf_edge_cal = len(svf_edge_cal)
        svf_edge_r = svf.edgeR
        n_svf_edge_r = len(svf_edge_r)

        def edge_ok_at(e: int) -> bool:
            return e < n_svf_edge_ok and bool(svf_edge_ok[e])

        def edge_cal_at(e: int) -> float:
            if e < n_svf_edge_cal:
                v = float(svf_edge_cal[e])
                if math.isfinite(v):
                    return v
            return 0.0

        def edge_r_at(e: int) -> float:
            if e < n_svf_edge_r:
                v = float(svf_edge_r[e])
                if math.isfinite(v):
                    return v
            return 0.0

        n_ori_room_svf_nodes = 0
        ch_info_safe = float(svf.chInfo) if math.isfinite(float(svf.chInfo)) else 0.0
        cal_ch_raw = float(svf.calChInfo) if svf.calChInfo is not None else ch_info_safe
        cal_ch_info_safe = cal_ch_raw if math.isfinite(cal_ch_raw) else 0.0
        mean_edge_r_safe = float(svf.meanEdgeR) if math.isfinite(float(svf.meanEdgeR)) else 0.0
        ch_com_r_safe = float(svf.chComR) if math.isfinite(float(svf.chComR)) else 0.0
        room_sig_raw = float(ori.roomSigDeg)
        room_sig_eff = max(room_sig_raw if (math.isfinite(room_sig_raw) and room_sig_raw > 0.0) else 120.0, 2.5)
        ori_rel_sig_safe = [0.0] * (NUM_IMUS - 1)
        for j in range(NUM_IMUS - 1):
            s = _get_f64(ori.relSigDeg, j, 120.0)
            ori_rel_sig_safe[j] = s if (math.isfinite(s) and s > 0.0) else 120.0
        ori_finite = [math.isfinite(_get_f64(ori.corObsDeg, k, math.nan)) for k in range(NUM_IMUS)]

        min_edge_info = cls.MIN_EDGE_INFO
        for k in range(NUM_IMUS):
            e_info = max(svfNodeInfo[k], ch_info_safe) if k == IMU_CHEST else svfNodeInfo[k]
            t_info = max(svfTestNodeInfo[k], ch_info_safe) if k == IMU_CHEST else svfTestNodeInfo[k]
            node_edge_info[k] = e_info
            node_test_info[k] = t_info
            svf_edge_valid[k] = (
                svfValid[k]
                and svfBandOk
                and (e_info >= min_edge_info)
                and (k != IMU_HIP or ch_info_safe >= min_edge_info * 0.5)
            )
            if k <= 6 and svf_edge_valid[k] and calLocked:
                t_eff = min(t_info, ch_info_safe) if k == IMU_HIP else t_info
                if k == IMU_CHEST:
                    c_info = ch_info_safe
                elif k == IMU_HIP:
                    c8 = edge_cal_at(EDGE_HIP_CHEST_DIRECT) if edge_ok_at(EDGE_HIP_CHEST_DIRECT) else 0.0
                    c01 = min(edge_cal_at(0), edge_cal_at(1)) if (edge_ok_at(0) and edge_ok_at(1)) else 0.0
                    c_info = max(c8, c01)
                elif k == IMU_WAIST:
                    if edge_ok_at(1):
                        c_info = edge_cal_at(1)
                    elif edge_ok_at(0) and edge_ok_at(EDGE_HIP_CHEST_DIRECT):
                        c_info = min(edge_cal_at(0), edge_cal_at(EDGE_HIP_CHEST_DIRECT))
                    else:
                        c_info = 0.0
                elif k == IMU_L_THIGH:
                    c_info = edge_cal_at(2)
                elif k == IMU_R_THIGH:
                    c_info = edge_cal_at(3)
                elif k == IMU_L_SHIN:
                    c_info = edge_cal_at(4)
                elif k == IMU_R_SHIN:
                    c_info = edge_cal_at(5)
                elif k == IMU_L_UA:
                    c_info = edge_cal_at(6)
                elif k == IMU_R_UA:
                    c_info = edge_cal_at(7)
                else:
                    c_info = 0.0

                if k == IMU_CHEST:
                    r_dir = edge_r_at(EDGE_HIP_CHEST_DIRECT) if edge_ok_at(EDGE_HIP_CHEST_DIRECT) else mean_edge_r_safe
                    r_node = max(r_dir, ch_com_r_safe) if (svf.chComOk and ch_com_r_safe >= cls.COM_CH_MIN_R) else r_dir
                elif k == IMU_HIP:
                    r8 = edge_r_at(EDGE_HIP_CHEST_DIRECT) if edge_ok_at(EDGE_HIP_CHEST_DIRECT) else 0.0
                    r01 = min(edge_r_at(0), edge_r_at(1)) if (edge_ok_at(0) and edge_ok_at(1)) else 0.0
                    r_node = max(r8, r01)
                elif k == IMU_WAIST:
                    if edge_ok_at(1):
                        r_node = edge_r_at(1)
                    elif edge_ok_at(0) and edge_ok_at(EDGE_HIP_CHEST_DIRECT):
                        r_node = min(edge_r_at(0), edge_r_at(EDGE_HIP_CHEST_DIRECT))
                    else:
                        r_node = 0.0
                elif k == IMU_L_THIGH:
                    r_node = edge_r_at(2)
                elif k == IMU_R_THIGH:
                    r_node = edge_r_at(3)
                elif k == IMU_L_SHIN:
                    r_node = edge_r_at(4)
                elif k == IMU_R_SHIN:
                    r_node = edge_r_at(5)
                elif k == IMU_L_UA:
                    r_node = edge_r_at(6)
                elif k == IMU_R_UA:
                    r_node = edge_r_at(7)
                else:
                    r_node = 0.0

                if k == IMU_CHEST:
                    harm_inf = t_eff
                elif c_info > 0.0:
                    harm_inf = 2.0 * t_eff * c_info / max(1.0, t_eff + c_info)
                else:
                    harm_inf = 0.0
                q_inf = _clamp((harm_inf - 190.0) / 140.0, 0.0, 1.0)
                q_ac = _clamp((tstAcRms - 0.23) / 0.14, 0.0, 1.0)
                q_r = _clamp((r_node - 0.85) / 0.05, 0.0, 1.0)
                svf_strong_conf[k] = q_inf * q_ac * q_r

            vetoed[k] = _get_bool(recentSvfVeto, k, False)
            edge_opp[k] = _get_bool(edgeLocalOppose, k, False)
            agree_deg[k] = abs(_wrap_deg(svfYawDeg[k] - oriYawDeg[k]))
            same_sign[k] = (svfYawDeg[k] * oriYawDeg[k]) > 0.0
            agree_ok[k] = agree_deg[k] <= 8.0 and (oriZeroFirmMask[k] or abs(svfYawDeg[k]) >= 3.2)
            same_sign_min4[k] = same_sign[k] and min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) >= 4.0
            ori_agrees[k] = ori_finite[k] and (agree_ok[k] or same_sign_min4[k])
            is_post_sit_rescue[k] = (
                (not ori_agrees[k])
                and calLocked
                and svf_edge_valid[k]
                and timeSinceUprightS <= cls.POST_SIT_RESCUE_WINDOW_S
                and t_info >= cls.POST_SIT_MIN_INFO
                and abs(svfYawDeg[k]) >= cls.POST_SIT_MIN_DRIFT_DEG
            )

            if not isSlotActive(k):
                zero_prior_w[k] = 1.0
                continue
            if svf_edge_valid[k]:
                tempering_toward_zero = (
                    ori_agrees[k]
                    and abs(oriYawDeg[k]) < abs(svfYawDeg[k])
                    and ((not strapAllGreen) or sidewaysGazeActive or svf_strong_conf[k] < 0.50)
                )
                veto_block_ori = (vetoed[k] or edge_opp[k]) and not tempering_toward_zero
                allow_ori = (
                    ori_finite[k]
                    and (not veto_block_ori)
                    and (not is_post_sit_rescue[k])
                    and not (abs(svfYawDeg[k]) >= 18.0 and oriSigmaDeg[k] > 14.0)
                    and (
                        ori_agrees[k]
                        or (
                            same_sign[k]
                            and min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) >= 3.0
                            and abs(oriYawDeg[k]) <= abs(svfYawDeg[k]) + 2.0
                        )
                    )
                )
                if allow_ori:
                    sig_eff = max(oriSigmaDeg[k], 2.5)
                    a_rat = agree_deg[k] / 8.0
                    base_gain = 7.5 if k >= 7 else 5.5
                    atten = 0.15 if (k >= 7 and same_sign_min4[k]) else 0.50
                    if (not same_sign_min4[k]) and agree_deg[k] > 6.0:
                        edge_fade = _clamp((8.0 - agree_deg[k]) / 2.0, 0.0, 1.0)
                    else:
                        edge_fade = 1.0
                    ori_room_w[k] = (
                        _clamp(base_gain / (sig_eff * sig_eff), 0.10, 0.95)
                        * edge_fade
                        / (1.0 + atten * a_rat * a_rat)
                    )
                    ori_room_target[k] = oriYawDeg[k]
                    n_ori_room_svf_nodes += 1
            elif (not quiet_standing) and (not vetoed[k]) and (not edge_opp[k]):
                direct_opp = (svf_edge_valid[k] and agree_deg[k] > 8.0) or edge_opp[k]
                if not direct_opp:
                    if (not room_uncorr) and oriZeroFirmMask[k]:
                        sig_eff = max(oriSigmaDeg[k], 2.5)
                        ori_room_w[k] = _clamp(4.5 / (sig_eff * sig_eff), 0.15, 0.70)
                        ori_room_target[k] = oriZeroFirmDeg[k]
                    elif svf_strong_corroborated:
                        ori_room_w[k] = 0.70
                        ori_room_target[k] = svfRoomMed
                    elif (not svfBandOk) and tstAcRms > 1.25 and oriZeroFirmMask[k]:
                        ori_room_w[k] = 1.0
                        ori_room_target[k] = oriZeroFirmDeg[k]
                    elif (
                        k == IMU_CHEST
                        and svfBandOk
                        and svfValid[k]
                        and svfNodeInfo[k] >= min_edge_info * 0.5
                        and ori_agrees[k]
                    ):
                        zero_prior_w[k] = 1e-4
                    else:
                        zero_prior_w[k] = 0.80
                else:
                    zero_prior_w[k] = 1.0
            else:
                zero_prior_w[k] = 1.0

        # Precompute SVF4 anchor & edge precision weights inside the joint graph
        ch_node_info = svfNodeInfo[IMU_CHEST]
        svf_ch_active = svfBandOk and svfValid[IMU_CHEST] and ch_node_info >= min_edge_info * 0.5
        if svf_ch_active:
            if calLocked and cal_ch_info_safe > 0.0:
                ch_inf_eff = 2.0 * ch_node_info * cal_ch_info_safe / max(1.0, ch_node_info + cal_ch_info_safe)
            else:
                ch_inf_eff = ch_node_info
            svf_ch_w = _clamp(ch_inf_eff / 240.0, 0.35, 3.0)
        else:
            svf_ch_w = 0.0

        n_edges = min(n_svf_edge_ok, TOTAL_EDGE_SLOTS)
        svf_edge_w = [0.0] * n_edges
        svf_edge_deg = [0.0] * n_edges
        if svfBandOk:
            d_net_rad = svf.dNetRad
            n_d_net = len(d_net_rad)
            edge_tst_info = svf.edgeTstInfo
            n_e_tst = len(edge_tst_info)
            for e in range(n_edges):
                if not svf_edge_ok[e]:
                    continue
                if not cls.isEdgeActiveForTopology(e, dropWaist, dropLeftArm, dropRightArm):
                    continue
                if e >= n_d_net:
                    continue
                d_rad = float(d_net_rad[e])
                if not math.isfinite(d_rad):
                    continue
                t_inf_raw = float(edge_tst_info[e]) if e < n_e_tst else math.nan
                t_inf = t_inf_raw if (math.isfinite(t_inf_raw) and t_inf_raw > 0.0) else 500.0
                c_inf_raw = float(svf_edge_cal[e]) if e < n_svf_edge_cal else math.nan
                c_inf = c_inf_raw if (math.isfinite(c_inf_raw) and c_inf_raw > 0.0) else t_inf
                ih = (2.0 * t_inf * c_inf / max(1.0, t_inf + c_inf)) if calLocked else t_inf
                r_raw = float(svf_edge_r[e]) if e < n_svf_edge_r else math.nan
                r_e = _clamp(r_raw if (math.isfinite(r_raw) and r_raw > 0.0) else 0.90, 0.5, 0.999)
                q_r = _clamp((r_e - 0.50) / 0.45, 0.35, 1.0)
                if e in (6, 7):
                    svf_edge_w[e] = _clamp(ih / 620.0, 0.20, 0.90) * q_r
                elif e in (4, 5):
                    svf_edge_w[e] = _clamp(ih / 220.0, 0.45, 3.2) * q_r
                else:
                    svf_edge_w[e] = _clamp(ih / 220.0, 0.45, 3.8) * q_r
                svf_edge_deg[e] = _wrap_deg(d_rad * RAD_TO_DEG)

        # Normalize correlated TinyOri unary room weights on torso+legs (0..6) vs arms (7..8)
        if n_ori_room_svf_nodes > 0:
            sum_torso_leg_w = 0.0
            for k in range(7):
                if svf_edge_valid[k] and ori_room_w[k] > 0.0:
                    sum_torso_leg_w += ori_room_w[k]
            max_torso_leg_room_w = _clamp(3.6 / (room_sig_eff * room_sig_eff), 0.10, 0.55)
            if sum_torso_leg_w > max_torso_leg_room_w and sum_torso_leg_w > 1e-9:
                scale = max_torso_leg_room_w / sum_torso_leg_w
                for k in range(7):
                    if svf_edge_valid[k] and ori_room_w[k] > 0.0:
                        ori_room_w[k] *= scale
            if (
                svf_ch_active
                and svf_edge_valid[IMU_CHEST]
                and ori_room_w[IMU_CHEST] > 0.0
                and ori_agrees[IMU_CHEST]
            ):
                if strapAllGreen and (not sidewaysGazeActive) and agree_deg[IMU_CHEST] < 30.0:
                    ch_target_ratio_w = _clamp(
                        0.19 * svf_ch_w * (1.0 - 0.70 * svf_strong_conf[IMU_CHEST]), 0.0, 0.55
                    )
                else:
                    q_drift_ch = _clamp((abs(svfYawDeg[IMU_CHEST]) - 14.5) / 6.0, 0.0, 1.0)
                    ch_target_ratio_w = _clamp(
                        0.19 * svf_ch_w * (1.0 - 0.60 * svf_strong_conf[IMU_CHEST] * q_drift_ch),
                        0.0,
                        0.55,
                    )
                if ori_room_w[IMU_CHEST] < ch_target_ratio_w:
                    ori_room_w[IMU_CHEST] = ch_target_ratio_w
            max_per_arm_room_w = 0.5 * _clamp(max(1.10, 7.0 / (room_sig_eff * room_sig_eff)), 1.10, 1.80)
            for k in (7, 8):
                if svf_edge_valid[k] and ori_room_w[k] > 0.0:
                    if same_sign_min4[k]:
                        e_arm = k - 1
                        w_edge_arm = svf_edge_w[e_arm] if e_arm < n_edges else 0.0
                        svf_frac = 0.80 * _clamp((node_edge_info[k] - min_edge_info) / 450.0, 0.0, 1.0)
                        if w_edge_arm > 0.0 and svf_frac > 1e-3:
                            ratio = _clamp((1.0 - svf_frac) / svf_frac, 0.25, 1.25)
                            arm_want = _clamp(w_edge_arm * ratio, 0.15, 1.15)
                            if ori_room_w[k] < arm_want:
                                ori_room_w[k] = arm_want
                    if ori_room_w[k] > max_per_arm_room_w:
                        ori_room_w[k] = max_per_arm_room_w
            for k in range(7):
                if svf_edge_valid[k] and svf_strong_conf[k] > 0.0 and ori_room_w[k] > 0.0:
                    if strapAllGreen and k <= 4 and (not sidewaysGazeActive) and agree_deg[k] < 30.0:
                        ori_room_w[k] *= 1.0 - 0.75 * svf_strong_conf[k]
                    else:
                        q_drift_k = _clamp((abs(svfYawDeg[k]) - 14.5) / 6.0, 0.0, 1.0)
                        eff_strong_k = svf_strong_conf[k] * q_drift_k
                        if eff_strong_k > 0.0:
                            ori_room_w[k] *= 1.0 - 0.65 * eff_strong_k

        # Safety-gated & correlation-normalized TinyOri relative-to-HIP factors (j in 1..8)
        ori_rel_w = [0.0] * NUM_IMUS
        ori_rel_target = [0.0] * NUM_IMUS
        if not quiet_standing:
            sum_rel_w = 0.0
            for j in range(1, NUM_IMUS):
                if (
                    not isSlotActive(j)
                    or vetoed[j]
                    or vetoed[0]
                    or edge_opp[j]
                    or is_post_sit_rescue[j]
                    or is_post_sit_rescue[0]
                ):
                    continue
                if not ori_finite[j] or not ori_finite[0]:
                    continue
                rel_ori = _wrap_deg(oriYawDeg[j] - oriYawDeg[0])
                if svfBandOk:
                    if svfValid[j] and svfValid[0] and node_edge_info[j] >= min_edge_info:
                        rel_svf = _wrap_deg(svfYawDeg[j] - svfYawDeg[0])
                        rel_diff = abs(_wrap_deg(rel_ori - rel_svf))
                        if rel_diff <= 8.0 and (oriZeroFirmMask[j] or abs(svfYawDeg[j]) >= 3.2):
                            sig_rel = max(ori_rel_sig_safe[j - 1], 2.5)
                            r_rat = rel_diff / 8.0
                            w_rel = _clamp(2.0 / (sig_rel * sig_rel), 0.03, 0.25) / (1.0 + 0.5 * r_rat * r_rat)
                            ori_rel_w[j] = w_rel
                            ori_rel_target[j] = rel_ori
                            sum_rel_w += w_rel
                elif tstAcRms > 1.25 and (oriZeroFirmMask[j] or oriZeroFirmMask[0]):
                    rel_zf = _wrap_deg(oriZeroFirmDeg[j] - oriZeroFirmDeg[0])
                    sig_rel = max(ori_rel_sig_safe[j - 1], 2.5)
                    ori_rel_w[j] = _clamp(3.5 / (sig_rel * sig_rel), 0.06, 0.55)
                    ori_rel_target[j] = rel_zf

            if svfBandOk and sum_rel_w > 1e-9:
                max_total_rel_w = _clamp(3.0 / (room_sig_eff * room_sig_eff), 0.08, 0.45)
                if sum_rel_w > max_total_rel_w:
                    rel_scale = max_total_rel_w / sum_rel_w
                    for j in range(1, NUM_IMUS):
                        ori_rel_w[j] *= rel_scale
                for j in range(1, 7):
                    if ori_rel_w[j] <= 0.0:
                        continue
                    if (
                        strapAllGreen
                        and j <= 4
                        and (not sidewaysGazeActive)
                        and agree_deg[j] < 30.0
                        and agree_deg[0] < 30.0
                    ):
                        pair_strong = min(svf_strong_conf[j], svf_strong_conf[0])
                        if pair_strong > 0.0:
                            ori_rel_w[j] *= 1.0 - 0.70 * pair_strong
                    else:
                        q_drift_pair = _clamp((max(abs(svfYawDeg[j]), abs(svfYawDeg[0])) - 14.5) / 6.0, 0.0, 1.0)
                        pair_strong = min(svf_strong_conf[j], svf_strong_conf[0]) * q_drift_pair
                        if pair_strong > 0.0:
                            ori_rel_w[j] *= 1.0 - 0.65 * pair_strong

        # Solve Unified 9-Variable Circular Factor Graph on S^1 (6 Cauchy-IRLS Gauss-Newton steps)
        slot_active = [isSlotActive(k) for k in range(NUM_IMUS)]
        theta = [0.0] * NUM_IMUS
        for k in range(NUM_IMUS):
            if not slot_active[k]:
                theta[k] = 0.0
            elif svfBandOk and _get_bool(svf.maskObs, k, False):
                theta[k] = svfYawDeg[k]
            elif ori_room_w[k] > 0.0:
                theta[k] = ori_room_target[k]
            else:
                theta[k] = 0.0

        h_mat = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        l_mat = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        rhs_vec = np.zeros(NUM_IMUS, dtype=np.float64)
        dx_vec = np.zeros(NUM_IMUS, dtype=np.float64)

        for _ in range(6):
            h_mat.fill(0.0)
            rhs_vec.fill(0.0)

            # Weak gauge & dropped-slot constraints
            for k in range(NUM_IMUS):
                if not slot_active[k]:
                    h_mat[k * NUM_IMUS + k] = 1.0
                else:
                    wz = zero_prior_w[k]
                    rz = _wrap_deg(theta[k])
                    h_mat[k * NUM_IMUS + k] += wz
                    rhs_vec[k] -= wz * rz

            # 1. SVF4 dual-band CHEST(2) -> HMD anchor factor
            if svf_ch_active:
                r = _wrap_deg(theta[IMU_CHEST] - svfYawDeg[IMU_CHEST])
                w = svf_ch_w / (1.0 + (r / 8.0) * (r / 8.0))
                h_mat[IMU_CHEST * NUM_IMUS + IMU_CHEST] += w
                rhs_vec[IMU_CHEST] -= w * r

            # 2. SVF4 kinematic edges connecting anchored components (including simultaneous E8 HIP<->CHEST)
            for ed in ALL_EDGES:
                e = ed.index
                if e >= n_edges or svf_edge_w[e] <= 0.0:
                    continue
                p = ed.parent
                c = ed.child
                if not slot_active[p] or not slot_active[c] or not svfValid[p] or not svfValid[c]:
                    continue
                r = _wrap_deg(theta[c] - theta[p] - svf_edge_deg[e])
                w = svf_edge_w[e] / (1.0 + (r / 6.0) * (r / 6.0))
                h_mat[c * NUM_IMUS + c] += w
                h_mat[p * NUM_IMUS + p] += w
                h_mat[p * NUM_IMUS + c] -= w
                h_mat[c * NUM_IMUS + p] -= w
                rhs_vec[c] -= w * r
                rhs_vec[p] += w * r

            # 3. Safety-gated TinyOri unary room factors
            for k in range(NUM_IMUS):
                base_w = ori_room_w[k]
                if base_w <= 0.0 or not slot_active[k]:
                    continue
                r = _wrap_deg(theta[k] - ori_room_target[k])
                ori_scale = 16.0 if ((k == IMU_CHEST or k >= 7) and ori_agrees[k]) else 8.0
                w = base_w / (1.0 + (r / ori_scale) * (r / ori_scale))
                h_mat[k * NUM_IMUS + k] += w
                rhs_vec[k] -= w * r

            # 4. Safety-gated TinyOri relative-to-HIP factors
            for j in range(1, NUM_IMUS):
                base_w = ori_rel_w[j]
                if base_w <= 0.0 or not slot_active[j] or not slot_active[0]:
                    continue
                r = _wrap_deg(theta[j] - theta[0] - ori_rel_target[j])
                w = base_w / (1.0 + (r / 6.0) * (r / 6.0))
                h_mat[j * NUM_IMUS + j] += w
                h_mat[0] += w
                h_mat[0 * NUM_IMUS + j] -= w
                h_mat[j * NUM_IMUS + 0] -= w
                rhs_vec[j] -= w * r
                rhs_vec[0] += w * r

            # Kotlin IkMath.solveSpdCholeskyInPlace -> scipy.linalg.cholesky / cho_solve
            if not IkMath.solveSpdCholeskyInPlace(
                NUM_IMUS, h_mat, rhs_vec, dx_vec, l_mat, regEps=1e-9
            ):
                break
            max_step = 0.0
            for k in range(NUM_IMUS):
                if slot_active[k]:
                    d = _clamp(float(dx_vec[k]), -20.0, 20.0)
                    theta[k] = _wrap_deg(theta[k] + d)
                    ad = abs(d)
                    if ad > max_step:
                        max_step = ad
            if max_step < 1e-4:
                break

        if dropWaist:
            theta[IMU_WAIST] = theta[IMU_HIP]

        fus_obs = list(theta)
        fus_safe = [0.0] * NUM_IMUS
        mask_safe = [False] * NUM_IMUS

        # Post-graph C1-continuous safety & deadband envelope (HOLD appliedYawDeg instead of bleeding to 0.0)
        for k in range(NUM_IMUS):
            if dropWaist and k == IMU_WAIST:
                continue
            if dropLeftArm and k == IMU_L_UA:
                continue
            if dropRightArm and k == IMU_R_UA:
                continue

            raw_hold = _get_f64(appliedYawDeg, k, 0.0)
            hold_yaw = raw_hold if math.isfinite(raw_hold) else 0.0
            direct_svf_oppose = (
                (svf_edge_valid[k] and agree_deg[k] > 8.0)
                or (k == IMU_CHEST and svfValid[k] and svfBandOk and node_edge_info[k] >= 60.0 and agree_deg[k] > 8.0)
                or edge_opp[k]
            )
            chest_zf_oppose = (
                k == IMU_CHEST
                and svfValid[k]
                and svfBandOk
                and node_edge_info[k] >= 60.0
                and abs(_wrap_deg(svfYawDeg[k] - oriZeroFirmDeg[k])) > 8.0
            )
            if room_uncorr:
                if (
                    (not quiet_standing)
                    and (not vetoed[k])
                    and (not direct_svf_oppose)
                    and not (k == IMU_CHEST and sidewaysGazeActive)
                ):
                    base_room = svfRoomMed if svf_strong_corroborated else 0.0
                    rel_only = _wrap_deg(oriZeroFirmDeg[k] - oriMedianZeroFirmDeg)
                    cand_fb = _wrap_deg(base_room + rel_only) if abs(rel_only) > 0.25 else base_room
                    chest_cand_oppose = (
                        k == IMU_CHEST
                        and svfValid[k]
                        and svfBandOk
                        and node_edge_info[k] >= 60.0
                        and abs(_wrap_deg(svfYawDeg[k] - cand_fb)) > 8.0
                    )
                    accept_cand = (
                        (not chest_cand_oppose)
                        and abs(cand_fb) > 0.25
                        and (abs(rel_only) > 0.25 or abs(base_room) >= 3.2)
                        and not (base_room == 0.0 and abs(rel_only) <= 2.5)
                    )
                    anti_unwind = (
                        abs(hold_yaw) >= 8.0
                        and hasSvfRoom
                        and (svfRoomMed * hold_yaw > 0.0)
                        and abs(svfRoomMed) >= abs(hold_yaw)
                        and (cand_fb * hold_yaw <= 0.0 or abs(cand_fb) < abs(hold_yaw))
                    )
                    ori_fallback_safe = cand_fb if (accept_cand and not anti_unwind) else hold_yaw
                else:
                    ori_fallback_safe = hold_yaw
            elif oriZeroFirmMask[k] and (not vetoed[k]) and (not direct_svf_oppose) and (not chest_zf_oppose):
                ori_fallback_safe = oriZeroFirmDeg[k]
            else:
                ori_fallback_safe = hold_yaw

            if svf_edge_valid[k]:
                e_info = node_edge_info[k]
                eff_info = e_info * 1.45 if (k == 0 or k == 2) else e_info
                base_svf_conf = _clamp((eff_info - min_edge_info) / 101.25, 0.0, 1.0)
                svf_conf = base_svf_conf if k <= 6 else (base_svf_conf * base_svf_conf * base_svf_conf)
                strong_k = svf_strong_conf[k]
                cand = fus_obs[k]
                if agree_deg[k] > 8.0 and same_sign[k] and abs(cand) > abs(svfYawDeg[k]):
                    cand = svfYawDeg[k]
                pulling_toward_zero = abs(hold_yaw) > 3.0 and (
                    abs(cand) < abs(hold_yaw) or cand * hold_yaw <= 0.0
                )
                strap_ok_k = strapAllGreen or k == IMU_CHEST
                if (
                    strap_ok_k
                    and k <= 4
                    and (not sidewaysGazeActive)
                    and (not pulling_toward_zero)
                    and strong_k >= 0.45
                    and node_test_info[k] >= 600.0
                ):
                    ramp_conf = _clamp((strong_k - 0.45) / 0.55, 0.0, 1.0)
                else:
                    ramp_conf = 0.0
                svf_cleared_zero = strong_k >= 0.35 and (
                    abs(svfYawDeg[k]) <= 2.5
                    or (hold_yaw * svfYawDeg[k] <= 0.0 and abs(svfYawDeg[k]) <= 3.2)
                )
                ori_near_zero_k = abs(oriYawDeg[k]) <= 2.5 and (
                    (not oriZeroFirmMask[k]) or abs(oriZeroFirmDeg[k]) <= 2.5
                )
                ori_weak_same_sign_k = (
                    same_sign[k]
                    and abs(oriYawDeg[k]) <= abs(svfYawDeg[k]) + 2.0
                    and (
                        (not oriZeroFirmMask[k])
                        or svfYawDeg[k] * oriZeroFirmDeg[k] > 0.0
                        or abs(oriZeroFirmDeg[k]) <= 2.5
                    )
                )

                if ori_agrees[k]:
                    svf_safe_k = cls.rampOrHold(cand, hold_yaw, svf_cleared_zero, ramp_conf)
                elif is_post_sit_rescue[k] and svf_conf >= 0.99:
                    svf_safe_k = cand
                elif (
                    svf_conf >= 0.99
                    and abs(svfYawDeg[k]) >= 18.0
                    and (oriSigmaDeg[k] > 12.0 or abs(oriYawDeg[k]) > 12.0)
                ):
                    svf_safe_k = svfYawDeg[k]
                elif (
                    k <= 6
                    and strong_k >= 0.50
                    and node_test_info[k] >= 1500.0
                    and timeSinceUprightS > cls.POST_SIT_RESCUE_WINDOW_S
                    and abs(svfYawDeg[k]) >= 10.0
                    and ori_near_zero_k
                ):
                    svf_safe_k = cls.rampOrHold(cand, hold_yaw, svf_cleared_zero, ramp_conf)
                elif (
                    k == IMU_CHEST
                    and (not sidewaysGazeActive)
                    and (not pulling_toward_zero)
                    and strong_k >= 0.60
                    and node_test_info[k] >= 650.0
                    and timeSinceUprightS > cls.POST_SIT_RESCUE_WINDOW_S
                    and abs(svfYawDeg[k]) >= 5.5
                    and agree_deg[k] < 30.0
                    and (ori_near_zero_k or ori_weak_same_sign_k)
                ):
                    svf_safe_k = cls.rampOrHold(cand, hold_yaw, svf_cleared_zero, ramp_conf)
                elif same_sign[k] and min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) >= 3.0:
                    base_min = _clamp((min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) - 3.0) / 1.0, 0.0, 1.0)
                    ramped = cls.softRampBlendDeg(cand, ramp_conf)
                    hold_floor = 0.35
                    if abs(ramped) < hold_floor and not svf_cleared_zero:
                        svf_safe_k = hold_yaw
                    else:
                        svf_safe_k = hold_yaw + base_min * (ramped - hold_yaw)
                elif (
                    oriZeroFirmMask[k]
                    and (svfYawDeg[k] * oriZeroFirmDeg[k] > 0.0)
                    and abs(svfYawDeg[k]) >= 3.2
                ):
                    capped = (
                        svfYawDeg[k]
                        if abs(oriZeroFirmDeg[k]) > abs(svfYawDeg[k])
                        else oriZeroFirmDeg[k]
                    )
                    if (
                        strap_ok_k
                        and k <= 4
                        and (not sidewaysGazeActive)
                        and (not pulling_toward_zero)
                        and agree_deg[k] < 30.0
                        and strong_k >= 0.45
                    ):
                        target_yaw = capped + strong_k * (cand - capped)
                    else:
                        target_yaw = capped
                    r = cls.rampOrHold(target_yaw, hold_yaw, svf_cleared_zero, ramp_conf)
                    if (
                        abs(hold_yaw) >= 8.0
                        and (not svf_cleared_zero)
                        and (hold_yaw * svfYawDeg[k] > 0.0)
                        and abs(svfYawDeg[k]) >= abs(hold_yaw)
                        and abs(r) < abs(hold_yaw)
                    ):
                        svf_safe_k = hold_yaw
                    else:
                        svf_safe_k = r
                else:
                    svf_safe_k = 0.0 if svf_cleared_zero else hold_yaw
                fus_safe[k] = (1.0 - svf_conf) * ori_fallback_safe + svf_conf * svf_safe_k
            else:
                fus_safe[k] = ori_fallback_safe

        if dropWaist:
            fus_obs[IMU_WAIST] = fus_obs[IMU_HIP]
            fus_safe[IMU_WAIST] = fus_safe[IMU_HIP]
        for k in range(NUM_IMUS):
            if not math.isfinite(fus_obs[k]):
                fus_obs[k] = 0.0
            if not math.isfinite(fus_safe[k]):
                raw = _get_f64(appliedYawDeg, k, 0.0)
                fus_safe[k] = raw if math.isfinite(raw) else 0.0
            mask_safe[k] = abs(fus_safe[k]) > 0.25
        return FusedHeadingResult(fus_obs, fus_safe, mask_safe, svfBandOk)

    # ------------------------------------------------------------------
    # Constructor & instance state (AutoHeadingRecovery.kt L1455-1752)
    # ------------------------------------------------------------------
    def __init__(
        self,
        trackerPositionEstimator: Any,
        net: Any = _UNSET,
    ) -> None:
        self._trackerPositionEstimator = trackerPositionEstimator
        self._net: Optional[AutoHeadingOriKotlinNet] = (
            self.loadNetSafely() if net is _UNSET else net
        )

        self.enabled: bool = True
        self.pausedForCalibration: bool = False
        self.pausedForTracking: bool = False
        self.seatedDriftEnabled: bool = True
        self.hmdStabilizing: bool = False

        self.seatedLyingDrift: SeatedLyingDriftEstimator = SeatedLyingDriftEstimator(
            staggerBlocks=True
        )

        # Strictly ordered locks: inferScratchLock -> ringLock -> applyStateLock
        self._inferScratchLock = threading.RLock()
        self._ringLock = threading.RLock()
        self._applyStateLock = threading.RLock()

        # Non-feedback applied yaw state (deg & rad):
        # appliedYawDeg[k] = wrapDeg(onlineAppliedYawDeg[k] + bgDeltaDeg[k])
        self._onlineAppliedYawDeg: list[float] = [0.0] * NUM_IMUS
        self._bgDeltaDeg: list[float] = [0.0] * NUM_IMUS
        self._bgDeltaTargetDeg: list[float] = [0.0] * NUM_IMUS
        self._bgAnchored: list[bool] = [False] * NUM_IMUS
        self._armCtrlAnchored: list[bool] = [False, False]
        self._appliedYawDeg: list[float] = [0.0] * NUM_IMUS
        self._appliedYawRad: list[float] = [0.0] * NUM_IMUS
        self._combinedTargetYawDeg: list[float] = [0.0] * NUM_IMUS
        self._targetSafeDeg: list[float] = [0.0] * NUM_IMUS
        self._lastOriObsDeg: list[float] = [0.0] * NUM_IMUS
        self._lastSvfObsDeg: list[float] = [0.0] * NUM_IMUS

        # Background Reference Estimator live fusion scratch (pose-thread owned)
        self.currentRc: int = 0
        self._liveUprightNow: bool = False
        self._bgFusionActive: bool = False
        self._lastBgBodyAllowed: bool = False
        self._lastBgArmCtrlMask: int = 0
        self._liveSidewaysGazeHoldS: float = 0.0
        self._bgSidewaysGazeHoldS: float = 0.0
        self._lastHmdYawDeg: float = math.nan
        self._lastChRawYawDeg: float = math.nan
        self._lastOnlineStepDeg: list[float] = [0.0] * NUM_IMUS
        self._hasBgTarget: bool = False
        self._lastBgSolvedSeq: int = -1
        self._bgFuseAccumDtS: float = 0.0
        self._bgLsMasked: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        self._bgLbgProp: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        self._bgMatA: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        self._bgMatB: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        self._bgMatC: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        self._bgFuseMat: np.ndarray = np.zeros(NUM_IMUS * NUM_IMUS, dtype=np.float64)
        self._bgVecQDiag: np.ndarray = np.zeros(NUM_IMUS, dtype=np.float64)
        self._bgVecRhs: np.ndarray = np.zeros(NUM_IMUS, dtype=np.float64)
        self._bgVecSol: np.ndarray = np.zeros(NUM_IMUS, dtype=np.float64)
        self._bgVecRes: np.ndarray = np.zeros(NUM_IMUS, dtype=np.float64)
        self._bgLiveDiag: np.ndarray = np.zeros(NUM_IMUS, dtype=np.float64)
        self._bgOnlineSnap: list[float] = [0.0] * NUM_IMUS

        # Standing HMD height tracker
        self._yStandM: float = 1.60
        self._yStandSamples: int = 0
        self._lastStandTickNs: int = 0
        self._hasHmdStandAnchor: bool = False
        self._hmdStandAnchorPos: list[float] = [0.0, 0.0, 0.0]
        self._hmdStandAnchorQ: list[float] = [0.0, 0.0, 0.0, 1.0]
        self._hmdMoveClockS: float = 0.0
        self._lastHmdMoveClockS: float = -1e9
        self._yStepDwellS: float = 0.0
        self._yStepSumY: float = 0.0
        self._yStepCount: int = 0
        self._yStepDistinctMoves: int = 0
        self._lastHmdOffHead: bool = False

        # Per-tracker recent SVF4 disagreement memory (90 s veto window)
        self._lastSvfVetoClockS: list[float] = [-1e9] * NUM_IMUS
        self._recentSvfVetoBuf: list[bool] = [False] * NUM_IMUS
        self._edgeLocalOpposeBuf: list[bool] = [False] * NUM_IMUS

        # Post-sit stand-up transition state
        self._nonUprightAccumS: float = 0.0
        self._lastNonUpDurS: float = 0.0
        self._hadNonUprightStretch: bool = False
        self._standSeenClockS: float = math.nan

        self._zeroBurstFlags: list[bool] = [False] * NUM_IMUS
        self.liveControl: ControlTarget = ControlTarget([0.0] * NUM_IMUS, self._zeroBurstFlags)

        self._couplingSlots: list[CouplingState] = [CouplingState(), CouplingState()]
        self._couplingWriteIdx: int = 0
        self.liveCoupling: CouplingState = self._couplingSlots[0]

        # 5 Hz rolling ring buffer (synchronized by ringLock)
        self._ringQ5: np.ndarray = np.zeros(self.RING_5HZ_CAP * NUM_IMUS * 4, dtype=np.float32)
        self._ringV5: np.ndarray = np.zeros(self.RING_5HZ_CAP * 21, dtype=np.float32)
        self._ring5Write: int = 0
        self._ring5Count: int = 0
        self._ring5Gen: int = 0
        self._monotonic5HzTicks: int = 0

        # 25 Hz SVF4 rolling ring buffer (30 s)
        self._ringAf: list[float] = [0.0] * (self.RING_25HZ_CAP * 27)
        self._ringKf: list[float] = [0.0] * (self.RING_25HZ_CAP * 81)
        self._ringFwd25: list[float] = [0.0] * (self.RING_25HZ_CAP * 4)
        self._ringAhf: list[float] = [0.0] * (self.RING_25HZ_CAP * 3)
        self._ringAComCh: list[float] = [0.0] * (self.RING_25HZ_CAP * 3)
        self._ringKComCh: list[float] = [0.0] * (self.RING_25HZ_CAP * 9)
        self._ringAhCom: list[float] = [0.0] * (self.RING_25HZ_CAP * 3)
        self._ringUp: list[bool] = [False] * self.RING_25HZ_CAP
        self._ringWh: list[float] = [0.0] * self.RING_25HZ_CAP
        self._ringComOk: list[bool] = [False] * self.RING_25HZ_CAP
        self._ring25SlotMask: list[int] = [0x3FF] * self.RING_25HZ_CAP
        self._ring25Write: int = 0
        self._ring25Count: int = 0
        self._ring25ReadyForHold: bool = False

        # Post-reset baseline lock b0
        self._totalEdges: int = TOTAL_EDGE_SLOTS
        self._calEdgeYaw: list[float] = [0.0] * self._totalEdges
        self._calEdgeInfo: list[float] = [0.0] * self._totalEdges
        self._calEdgeLocked: list[bool] = [False] * self._totalEdges
        self._calChYaw: float = 0.0
        self._calChInfo: float = 0.0
        self._calChLocked: bool = False
        self._calAcRms: float = 0.0
        self._calLocked: bool = False
        self._calN25Locked: int = 0
        self.calLockedByMountOnly: bool = False
        self._elapsedSinceResetS: float = 0.0

        self.hasWaist: bool = True
        self.hasLeftArm: bool = True
        self.hasRightArm: bool = True
        self.optical6DofMask: int = 0

        # Timing & worker lifecycle
        self._last5HzNs: int = 0
        self._last25HzNs: int = 0
        self._lastMheNs: int = 0
        self._lastWorkerInferMs: float = 0.0
        self._lastUprightFrac: float = 0.0
        self._lastSvfBandOk: bool = False
        self._recentPostureHold: bool = False
        self._liveSidewaysGazeActive: bool = False
        self._bgSidewaysGazeActive: bool = False
        self._workerStopEvent = threading.Event()
        self._workerRunning: bool = False
        self._workerThread: Optional[threading.Thread] = None

        # Stationary skip state + preallocated worker scratch
        self._motionSinceLastInfer: bool = True
        self._hasEvaluatedSinceReset: bool = False
        self._hasPrev5HzMotionSample: bool = False
        self._prev5HzQ: np.ndarray = np.zeros(NUM_IMUS * 4, dtype=np.float32)
        self._prev5HzHmdPos: list[float] = [0.0, 0.0, 0.0]
        self._wsQ: np.ndarray = np.zeros(self.RING_5HZ_CAP * NUM_IMUS * 4, dtype=np.float32)
        self._wsV: np.ndarray = np.zeros(self.RING_5HZ_CAP * 21, dtype=np.float32)
        self._wsAf: list[float] = [0.0] * (self.RING_25HZ_CAP * 27)
        self._wsKf: list[float] = [0.0] * (self.RING_25HZ_CAP * 81)
        self._wsFwd25: list[float] = [0.0] * (self.RING_25HZ_CAP * 4)
        self._wsPFwdX: list[float] = [0.0] * self.RING_25HZ_CAP
        self._wsPFwdZ: list[float] = [0.0] * self.RING_25HZ_CAP
        self._wsAhf: list[float] = [0.0] * (self.RING_25HZ_CAP * 3)
        self._wsAComCh: list[float] = [0.0] * (self.RING_25HZ_CAP * 3)
        self._wsKComCh: list[float] = [0.0] * (self.RING_25HZ_CAP * 9)
        self._wsAhCom: list[float] = [0.0] * (self.RING_25HZ_CAP * 3)
        self._wsUp: list[bool] = [False] * self.RING_25HZ_CAP
        self._wsWh: list[float] = [0.0] * self.RING_25HZ_CAP
        self._wsComOk: list[bool] = [False] * self.RING_25HZ_CAP
        self._wsSlotMask: list[int] = [0x3FF] * self.RING_25HZ_CAP
        self._wsMb: list[bool] = [False] * self.RING_25HZ_CAP
        self._wsAcXz2: list[float] = [0.0] * self.RING_25HZ_CAP
        self._wsApX: np.ndarray = np.zeros(self.RING_25HZ_CAP, dtype=np.float64)
        self._wsApY: np.ndarray = np.zeros(self.RING_25HZ_CAP, dtype=np.float64)
        self._wsApZ: np.ndarray = np.zeros(self.RING_25HZ_CAP, dtype=np.float64)
        self._wsAcX: np.ndarray = np.zeros(self.RING_25HZ_CAP, dtype=np.float64)
        self._wsAcY: np.ndarray = np.zeros(self.RING_25HZ_CAP, dtype=np.float64)
        self._wsAcZ: np.ndarray = np.zeros(self.RING_25HZ_CAP, dtype=np.float64)
        self._wsActIdx: np.ndarray = np.zeros(self.RING_25HZ_CAP, dtype=np.int64)
        self._wsHubW: np.ndarray = np.zeros(self.RING_25HZ_CAP, dtype=np.float64)
        self._wsHubOut2: np.ndarray = np.zeros(2, dtype=np.float64)
        self._wsEdgesU6: list[list[float]] = [[0.0] * 6 for _ in range(self._totalEdges)]
        self._wsUCh3: list[float] = [0.0, 0.0, 0.0]
        self._wsCurApplied: list[float] = [0.0] * NUM_IMUS
        self._wsCalEdgeYaw: list[float] = [0.0] * self._totalEdges
        self._wsCalEdgeInfo: list[float] = [0.0] * self._totalEdges
        self._wsCalEdgeLocked: list[bool] = [False] * self._totalEdges
        self._wsLastSvfVetoClockS: list[float] = [-1e9] * NUM_IMUS

        self._wsImuDropMask: list[bool] = [False] * NUM_IMUS
        self._wsGenStart: int = 0
        self._wsBurstUseMb: bool = False
        self._wsRawDE: list[float] = [0.0] * self._totalEdges
        self._wsRawInfE: list[float] = [0.0] * self._totalEdges
        self._wsRawRE: list[float] = [0.0] * self._totalEdges

        # Cached Y-axis yaw quaternions (avoid 18x sin/cos per 200 Hz tick)
        self._cachedYawRad: list[float] = [0.0] * NUM_IMUS
        self._cachedYawQuatW: list[float] = [1.0] * NUM_IMUS
        self._cachedYawQuatY: list[float] = [0.0] * NUM_IMUS
        self._downstreamYawW7: np.ndarray = np.ones(7, dtype=np.float32)
        self._downstreamYawY7: np.ndarray = np.zeros(7, dtype=np.float32)

        # Preallocated scratch for zero-allocation SeatedLyingDriftEstimator stepping
        self._sdRawQx: list[float] = [0.0] * NUM_IMUS
        self._sdRawQy: list[float] = [0.0] * NUM_IMUS
        self._sdRawQz: list[float] = [0.0] * NUM_IMUS
        self._sdRawQw: list[float] = [1.0] * NUM_IMUS
        self._sdAccNorm: list[float] = [0.0] * NUM_IMUS
        self._sdFresh: list[bool] = [False] * NUM_IMUS
        self._sdAdjYawDeg: list[float] = [0.0] * NUM_IMUS
        self._sdAdjUpY: list[float] = [1.0] * NUM_IMUS
        self._sdCurApplied: list[float] = [0.0] * NUM_IMUS
        self._sdDeltaAppliedDeg: list[float] = [0.0] * NUM_IMUS
        self._sdRAdjTmp: list[float] = [0.0] * 9
        self._lastSeatedTickNs: int = 0
        self._bodyNonUprightAccumS: float = 0.0
        self._wasInSeatedMode: bool = False
        self._pendingSeatedSyncDeg: float = 0.0

        self.lastSnapshot: HeadingSnapshot = self._buildSnapshot()

    def _wsAbortCheck(self) -> bool:
        return (
            self._ring5Gen != self._wsGenStart
            or not self.enabled
            or self.pausedForCalibration
            or self.pausedForTracking
            or self.hmdStabilizing
        )

    # ------------------------------------------------------------------
    # Operational queries, getters, and worker lifecycle (L1753-1987)
    # ------------------------------------------------------------------
    def isApplyingLive(self) -> bool:
        return self.enabled and (not self.pausedForCalibration) and (self._net is not None)

    @staticmethod
    def _liveTracker(t: Any) -> Any:
        return t if (t is not None and t.status.sendData) else None

    def hasRequiredTrackers(self, skeleton: Any) -> bool:
        head = self._liveTracker(skeleton.headTracker)
        if head is None or not head.hasPosition or not head.hasRotation:
            return False
        pelvis = self._liveTracker(skeleton.hipTracker) or self._liveTracker(skeleton.waistTracker)
        if pelvis is None:
            return False
        chest = self._liveTracker(skeleton.chestTracker) or self._liveTracker(skeleton.upperChestTracker)
        if chest is None:
            return False
        l_th = self._liveTracker(skeleton.leftUpperLegTracker)
        r_th = self._liveTracker(skeleton.rightUpperLegTracker)
        l_sh = self._liveTracker(skeleton.leftLowerLegTracker)
        r_sh = self._liveTracker(skeleton.rightLowerLegTracker)
        if l_th is None or r_th is None or l_sh is None or r_sh is None:
            return False
        if (
            not pelvis.hasRotation
            or not chest.hasRotation
            or not l_th.hasRotation
            or not r_th.hasRotation
            or not l_sh.hasRotation
            or not r_sh.hasRotation
        ):
            return False
        all_core_optical = (
            _is_external_6dof_optical(pelvis)
            and _is_external_6dof_optical(chest)
            and _is_external_6dof_optical(l_th)
            and _is_external_6dof_optical(r_th)
            and _is_external_6dof_optical(l_sh)
            and _is_external_6dof_optical(r_sh)
        )
        return not all_core_optical

    def isOperational(self, skeleton: Any) -> bool:
        return self.isApplyingLive() and self.hasRequiredTrackers(skeleton)

    def setActiveTopologyForTest(self, waist: bool, leftArm: bool, rightArm: bool) -> None:
        with self._ringLock:
            self.hasWaist = waist
            self.hasLeftArm = leftArm
            self.hasRightArm = rightArm
            if not leftArm or not rightArm:
                target_cleared = False
                if not leftArm and (
                    self._targetSafeDeg[IMU_L_UA] != 0.0
                    or self.liveControl.targetSafeDeg[IMU_L_UA] != 0.0
                ):
                    self._targetSafeDeg[IMU_L_UA] = 0.0
                    target_cleared = True
                if not rightArm and (
                    self._targetSafeDeg[IMU_R_UA] != 0.0
                    or self.liveControl.targetSafeDeg[IMU_R_UA] != 0.0
                ):
                    self._targetSafeDeg[IMU_R_UA] = 0.0
                    target_cleared = True
                if target_cleared:
                    self._publishControlLocked()
                with self._applyStateLock:
                    if not leftArm:
                        self._armCtrlAnchored[0] = False
                        self._onlineAppliedYawDeg[IMU_L_UA] = 0.0
                        self._lastOnlineStepDeg[IMU_L_UA] = 0.0
                        self._bgDeltaDeg[IMU_L_UA] = 0.0
                        self._bgDeltaTargetDeg[IMU_L_UA] = 0.0
                        self._bgAnchored[IMU_L_UA] = False
                    if not rightArm:
                        self._armCtrlAnchored[1] = False
                        self._onlineAppliedYawDeg[IMU_R_UA] = 0.0
                        self._lastOnlineStepDeg[IMU_R_UA] = 0.0
                        self._bgDeltaDeg[IMU_R_UA] = 0.0
                        self._bgDeltaTargetDeg[IMU_R_UA] = 0.0
                        self._bgAnchored[IMU_R_UA] = False
                    self._recomputeCombinedAppliedLocked()
        self._trackerPositionEstimator.setActiveTopology(waist, leftArm, rightArm)

    def getAppliedYawRad(self, imuIdx: int) -> float:
        if self.enabled and (not self.pausedForCalibration) and (self._net is not None) and 0 <= imuIdx < NUM_IMUS:
            return self._appliedYawRad[imuIdx]
        return 0.0

    def getAppliedYawDeg(self, slot: int) -> float:
        if self.enabled and (not self.pausedForCalibration) and (self._net is not None) and 0 <= slot < NUM_IMUS:
            return self._appliedYawDeg[slot]
        return 0.0

    def getOnlineAppliedYawDeg(self, slot: int) -> float:
        """Return pure pre-background causal online applied yaw (excluding BgRef delta, deg)."""
        if self.isApplyingLive() and 0 <= slot < NUM_IMUS:
            with self._applyStateLock:
                return float(self._onlineAppliedYawDeg[slot])
        return 0.0

    def getSvfObsDeg(self, slot: int) -> float:
        if self.enabled and (not self.pausedForCalibration) and 0 <= slot < NUM_IMUS:
            return float(self.liveCoupling.svfObsDeg[slot])
        return 0.0

    def getSvfNodeInfo(self, slot: int) -> float:
        if self.enabled and (not self.pausedForCalibration) and 0 <= slot < NUM_IMUS:
            return float(self.liveCoupling.svfNodeInfo[slot])
        return 0.0

    def getSvfTestNodeInfo(self, slot: int) -> float:
        if self.enabled and (not self.pausedForCalibration) and 0 <= slot < NUM_IMUS:
            return float(self.liveCoupling.svfTestNodeInfo[slot])
        return 0.0

    def isSvfBandOk(self) -> bool:
        return self.enabled and (not self.pausedForCalibration) and self.liveCoupling.svfBandOk

    def isCalLocked(self) -> bool:
        return self.enabled and (not self.pausedForCalibration) and self.liveCoupling.calLocked

    def isPausedPosture(self) -> bool:
        return (
            (not self.enabled)
            or self.pausedForCalibration
            or self.pausedForTracking
            or self._recentPostureHold
            or self.liveCoupling.pausedPosture
        )

    def isSidewaysGaze(self) -> bool:
        return self.enabled and (not self.pausedForCalibration) and self.liveCoupling.sidewaysGaze

    def isHmdOffHeadLatest(self) -> bool:
        return self._lastHmdOffHead

    def getAppliedYawDegCopy(self) -> list[float]:
        with self._applyStateLock:
            return list(self._appliedYawDeg)

    def getSeatedDriftTelemetry(self) -> SeatedDriftTelemetry:
        return self.seatedLyingDrift.getTelemetry()

    def getLatestSeatedDriftTelemetry(self) -> SeatedDriftTelemetry:
        return self.seatedLyingDrift.latestTelemetry

    def setSeatedDriftEnabledState(self, enable: bool) -> None:
        self.seatedDriftEnabled = enable
        self.seatedLyingDrift.enabled = self.enabled and enable
        if not enable:
            self._wasInSeatedMode = False
            self._pendingSeatedSyncDeg = 0.0

    def onHmdStabilizing(self, isStabilizing: bool) -> None:
        changed = self.hmdStabilizing != isStabilizing
        self.hmdStabilizing = isStabilizing
        if changed:
            self._lastMheNs = 0
            if isStabilizing:
                self._last5HzNs = 0
                self._last25HzNs = 0
                self._liveUprightNow = False
                self._bgFusionActive = False
                self._liveSidewaysGazeActive = False
                self._liveSidewaysGazeHoldS = 0.0
                self._bgSidewaysGazeActive = False
                self._bgSidewaysGazeHoldS = 0.0
                self._lastHmdYawDeg = math.nan
                self._lastChRawYawDeg = math.nan
                with self._applyStateLock:
                    for i in range(NUM_IMUS):
                        self._lastOnlineStepDeg[i] = 0.0

    def startWorker(self) -> None:
        if self._net is None:
            return
        if self._workerRunning:
            return
        self._workerRunning = True
        self._workerStopEvent.clear()
        t = threading.Thread(target=self._workerLoop, name="AutoHeading-Worker", daemon=True)
        self._workerThread = t
        t.start()
        logger.info("[AutoHeading] Background worker started (0.29 Hz, 3.5s cadence)")

    def stopWorker(self) -> None:
        self._workerRunning = False
        self._workerStopEvent.set()
        self._workerThread = None

    def _workerLoop(self) -> None:
        interval_s = self.WORKER_INTERVAL_MS * 1e-3
        while self._workerRunning:
            if self._workerStopEvent.wait(timeout=interval_s):
                break
            if not self._workerRunning:
                break
            if (
                not self.enabled
                or self.pausedForCalibration
                or self.pausedForTracking
                or self.hmdStabilizing
            ):
                continue
            try:
                self.runInferenceCycleOnce(paceSliceNs=0, allowStationarySkip=True)
            except Exception as exc:
                logger.warning("[AutoHeading] Worker cycle warning: %s", exc)

    def _publishControlLocked(self, burst: Optional[list[bool]] = None) -> None:
        burst_arr = self._zeroBurstFlags if burst is None else list(burst)
        self.liveControl = ControlTarget(list(self._targetSafeDeg), burst_arr)

    def _publishCouplingLocked(
        self,
        svfInfo: Optional[Sequence[float]],
        svfTestInfo: Optional[Sequence[float]],
        svfBandOk: bool,
        calLockedVal: bool,
        pausedPostureVal: bool,
        sidewaysGazeVal: bool,
        preserveInfo: bool = False,
    ) -> None:
        prev = self.liveCoupling
        dst = self._couplingSlots[self._couplingWriteIdx]
        self._couplingWriteIdx ^= 1
        dst.svfObsDeg[:] = self._lastSvfObsDeg
        if svfInfo is not None:
            dst.svfNodeInfo[:] = [float(svfInfo[i]) for i in range(NUM_IMUS)]
        elif preserveInfo:
            dst.svfNodeInfo[:] = prev.svfNodeInfo
        else:
            dst.svfNodeInfo[:] = [0.0] * NUM_IMUS
        if svfTestInfo is not None:
            dst.svfTestNodeInfo[:] = [float(svfTestInfo[i]) for i in range(NUM_IMUS)]
        elif preserveInfo:
            dst.svfTestNodeInfo[:] = prev.svfTestNodeInfo
        else:
            dst.svfTestNodeInfo[:] = [0.0] * NUM_IMUS
        dst.svfBandOk = svfBandOk
        dst.calLocked = calLockedVal
        dst.pausedPosture = pausedPostureVal
        dst.sidewaysGaze = sidewaysGazeVal
        self.liveCoupling = dst

    def _resetYStepCandidate(self) -> None:
        self._yStepDwellS = 0.0
        self._yStepSumY = 0.0
        self._yStepCount = 0
        self._yStepDistinctMoves = 0

    # ------------------------------------------------------------------
    # Reset & pause tiers (AutoHeadingRecovery.kt L1988-2394)
    # ------------------------------------------------------------------
    def clearAutoHeadingCoreLocked(self) -> None:
        self._ring5Write = 0
        self._ring5Count = 0
        self._ring5Gen += 1
        self._monotonic5HzTicks = 0
        self._ring25Write = 0
        self._ring25Count = 0
        self._ring25ReadyForHold = False
        self._calLocked = False
        for e in range(self._totalEdges):
            self._calEdgeLocked[e] = False
            self._calEdgeYaw[e] = 0.0
            self._calEdgeInfo[e] = 0.0
        self._calChLocked = False
        self._calN25Locked = 0
        self.calLockedByMountOnly = False
        self._calChYaw = 0.0
        self._calChInfo = 0.0
        self._calAcRms = 0.0
        self._elapsedSinceResetS = 0.0
        for i in range(NUM_IMUS):
            self._targetSafeDeg[i] = 0.0
        with self._applyStateLock:
            for i in range(NUM_IMUS):
                self._onlineAppliedYawDeg[i] = 0.0
                self._bgDeltaDeg[i] = 0.0
                self._bgDeltaTargetDeg[i] = 0.0
                self._bgAnchored[i] = False
                self._lastOnlineStepDeg[i] = 0.0
                self._appliedYawDeg[i] = 0.0
                self._appliedYawRad[i] = 0.0
                self._combinedTargetYawDeg[i] = 0.0
            self._armCtrlAnchored[0] = False
            self._armCtrlAnchored[1] = False
            self._hasBgTarget = False
            self._bgFusionActive = False
            self._lastBgBodyAllowed = False
            self._lastBgArmCtrlMask = 0
            self._lastBgSolvedSeq = -1
            self._bgFuseAccumDtS = 0.0
        for i in range(NUM_IMUS):
            self._lastOriObsDeg[i] = 0.0
            self._lastSvfObsDeg[i] = 0.0
            self._lastSvfVetoClockS[i] = -1e9
        self._lastUprightFrac = 0.0
        self._lastSvfBandOk = False
        self._motionSinceLastInfer = True
        self._hasEvaluatedSinceReset = False
        self._hasPrev5HzMotionSample = False
        self._hasHmdStandAnchor = False
        self._lastHmdMoveClockS = -1e9
        self._lastHmdOffHead = False
        self._resetYStepCandidate()
        self._nonUprightAccumS = 0.0
        self._lastNonUpDurS = 0.0
        self._hadNonUprightStretch = False
        self._recentPostureHold = False
        self._liveUprightNow = False
        self._liveSidewaysGazeActive = False
        self._liveSidewaysGazeHoldS = 0.0
        self._bgSidewaysGazeActive = False
        self._bgSidewaysGazeHoldS = 0.0
        self._lastHmdYawDeg = math.nan
        self._lastChRawYawDeg = math.nan
        self._standSeenClockS = math.nan
        self._publishControlLocked()
        self._publishCouplingLocked(None, None, False, False, False, False)

    def _clearSeatedTickClocks(self) -> None:
        self._last5HzNs = 0
        self._last25HzNs = 0
        self._lastMheNs = 0
        self._lastStandTickNs = 0
        self._lastSeatedTickNs = 0
        self._bodyNonUprightAccumS = 0.0
        self._wasInSeatedMode = False
        self._pendingSeatedSyncDeg = 0.0

    def onFullReset(self) -> None:
        """Full cold reset: clears AutoHeading state AND wipes learned seated 3D PCB RLS biases."""
        with self._ringLock:
            self.currentRc += 1
            self.clearAutoHeadingCoreLocked()
        self.seatedLyingDrift.onFullReset()
        self._clearSeatedTickClocks()
        self.lastSnapshot = self._buildSnapshot()

    def onYawReset(self) -> None:
        """Yaw reset: clears applied yaw and rolling buffers while preserving learned seated 3D PCB biases."""
        with self._ringLock:
            self.currentRc += 1
            self.clearAutoHeadingCoreLocked()
        self.seatedLyingDrift.onYawReset()
        self._clearSeatedTickClocks()
        self.lastSnapshot = self._buildSnapshot()

    def onMountingReset(self, yawResetIncluded: bool = True) -> None:
        """Mounting reset: full yaw-clear when ``yawResetIncluded=True``, bumpless HOLD when ``False``."""
        if yawResetIncluded:
            with self._ringLock:
                self.currentRc += 1
                self.clearAutoHeadingCoreLocked()
            self.seatedLyingDrift.onMountingReset()
            self._clearSeatedTickClocks()
            self.lastSnapshot = self._buildSnapshot()
            return
        with self._ringLock:
            self.currentRc += 1
            self.clearAutoHeadingForMountOnlyLocked()
        self.seatedLyingDrift.onRecenterShift()
        self._last5HzNs = 0
        self._last25HzNs = 0
        self._lastMheNs = 0
        self._lastSeatedTickNs = 0
        self._bodyNonUprightAccumS = 0.0
        self._wasInSeatedMode = False
        self._pendingSeatedSyncDeg = 0.0
        self.lastSnapshot = self._buildSnapshot()

    def clearAutoHeadingForMountOnlyLocked(self) -> None:
        self.calLockedByMountOnly = True
        self._ring5Write = 0
        self._ring5Count = 0
        self._ring5Gen += 1
        self._ring25Write = 0
        self._ring25Count = 0
        self._ring25ReadyForHold = False
        self._lastUprightFrac = 1.0
        self._hasPrev5HzMotionSample = False
        self._hasHmdStandAnchor = False
        self._lastHmdMoveClockS = -1e9
        self._resetYStepCandidate()
        self._recentPostureHold = False
        self._liveUprightNow = False
        self._liveSidewaysGazeActive = False
        self._liveSidewaysGazeHoldS = 0.0
        self._bgSidewaysGazeActive = False
        self._bgSidewaysGazeHoldS = 0.0
        self._lastHmdYawDeg = math.nan
        self._lastChRawYawDeg = math.nan
        self._lastHmdOffHead = False
        self._motionSinceLastInfer = True
        with self._applyStateLock:
            for i in range(NUM_IMUS):
                hold = self._appliedYawDeg[i] if math.isfinite(self._appliedYawDeg[i]) else 0.0
                self._onlineAppliedYawDeg[i] = hold
                self._targetSafeDeg[i] = hold
                self._combinedTargetYawDeg[i] = hold
                self._bgDeltaDeg[i] = 0.0
                self._bgDeltaTargetDeg[i] = 0.0
                self._bgAnchored[i] = False
                self._lastOnlineStepDeg[i] = 0.0
            self._armCtrlAnchored[0] = False
            self._armCtrlAnchored[1] = False
            self._hasBgTarget = False
            self._bgFusionActive = False
            self._lastBgBodyAllowed = False
            self._lastBgArmCtrlMask = 0
            self._lastBgSolvedSeq = -1
            self._bgFuseAccumDtS = 0.0
            self._recomputeCombinedAppliedLocked()
        self._publishControlLocked()
        self._publishCouplingLocked(None, None, False, self._calLocked, False, False)

    def onUserReset(self) -> None:
        self.onFullReset()

    def reset(self) -> None:
        """Convenience alias matching full cold reset."""
        self.onFullReset()

    def onPlayspaceYawShift(self) -> None:
        with self._ringLock:
            self._ring5Write = 0
            self._ring5Count = 0
            self._ring5Gen += 1
            self._ring25Write = 0
            self._ring25Count = 0
            self._ring25ReadyForHold = False
            self._hasPrev5HzMotionSample = False
            self._hasHmdStandAnchor = False
            self._lastHmdMoveClockS = -1e9
            self._resetYStepCandidate()
            self._recentPostureHold = False
            self._liveUprightNow = False
            self._bgFusionActive = False
            self._liveSidewaysGazeActive = False
            self._liveSidewaysGazeHoldS = 0.0
            self._bgSidewaysGazeActive = False
            self._bgSidewaysGazeHoldS = 0.0
            self._lastHmdYawDeg = math.nan
            self._lastChRawYawDeg = math.nan
            self._lastHmdOffHead = False
            self._motionSinceLastInfer = True
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
                    self._targetSafeDeg[i] = self._onlineAppliedYawDeg[i]
            self._publishControlLocked()
            self._publishCouplingLocked(None, None, False, self._calLocked, False, False)
        self.seatedLyingDrift.onRecenterShift()
        self._last5HzNs = 0
        self._last25HzNs = 0
        self._lastSeatedTickNs = 0

    def onRecenterShift(self) -> None:
        self.onPlayspaceYawShift()

    def setEnabledState(self, enable: bool) -> None:
        changed = self.enabled != enable
        if not changed:
            self.seatedLyingDrift.enabled = enable and self.seatedDriftEnabled
            return
        self.enabled = enable
        self.seatedLyingDrift.enabled = enable and self.seatedDriftEnabled
        if not enable:
            with self._ringLock:
                self.clearAutoHeadingCoreLocked()
                self._lastWorkerInferMs = 0.0
            self.seatedLyingDrift.onFullReset()
            self._clearSeatedTickClocks()
        else:
            with self._ringLock:
                self._motionSinceLastInfer = True
                self._hasEvaluatedSinceReset = False
        self.lastSnapshot = self._buildSnapshot()

    def setPausedForCalibrationState(self, paused: bool) -> None:
        if self.pausedForCalibration == paused:
            return
        self.pausedForCalibration = paused
        self.seatedLyingDrift.setPausedForCalibration(paused)
        if paused:
            with self._ringLock:
                self._ring5Gen += 1
                self._recentPostureHold = False
                self._liveUprightNow = False
                self._liveSidewaysGazeActive = False
                self._liveSidewaysGazeHoldS = 0.0
                self._bgSidewaysGazeActive = False
                self._bgSidewaysGazeHoldS = 0.0
                self._lastHmdYawDeg = math.nan
                self._lastChRawYawDeg = math.nan
                for i in range(NUM_IMUS):
                    self._targetSafeDeg[i] = 0.0
                with self._applyStateLock:
                    for i in range(NUM_IMUS):
                        self._onlineAppliedYawDeg[i] = 0.0
                        self._bgDeltaDeg[i] = 0.0
                        self._bgDeltaTargetDeg[i] = 0.0
                        self._bgAnchored[i] = False
                        self._lastOnlineStepDeg[i] = 0.0
                        self._appliedYawDeg[i] = 0.0
                        self._appliedYawRad[i] = 0.0
                        self._combinedTargetYawDeg[i] = 0.0
                    self._armCtrlAnchored[0] = False
                    self._armCtrlAnchored[1] = False
                    self._hasBgTarget = False
                    self._bgFusionActive = False
                    self._lastBgBodyAllowed = False
                    self._lastBgArmCtrlMask = 0
                    self._lastBgSolvedSeq = -1
                    self._bgFuseAccumDtS = 0.0
                self._publishControlLocked()
                self._publishCouplingLocked(None, None, False, self._calLocked, True, False)
            self._lastSeatedTickNs = 0
            self._wasInSeatedMode = False
            self._pendingSeatedSyncDeg = 0.0
        else:
            with self._ringLock:
                self._publishCouplingLocked(
                    None,
                    None,
                    self._lastSvfBandOk,
                    self._calLocked,
                    self._recentPostureHold or self._lastUprightFrac < self.UPRIGHT_FRAC_MIN,
                    False,
                    preserveInfo=True,
                )
        self.lastSnapshot = self._buildSnapshot()

    def setPausedForTrackingState(self, paused: bool) -> None:
        changed = self.pausedForTracking != paused
        self.pausedForTracking = paused
        self.seatedLyingDrift.setPausedForTracking(paused)
        if not changed:
            return
        if paused:
            with self._ringLock:
                self._ring5Gen += 1
                self._recentPostureHold = False
                self._liveUprightNow = False
                self._bgFusionActive = False
                self._liveSidewaysGazeActive = False
                self._liveSidewaysGazeHoldS = 0.0
                self._bgSidewaysGazeActive = False
                self._bgSidewaysGazeHoldS = 0.0
                self._lastHmdYawDeg = math.nan
                self._lastChRawYawDeg = math.nan
                self._motionSinceLastInfer = False
                with self._applyStateLock:
                    for i in range(NUM_IMUS):
                        self._lastOnlineStepDeg[i] = 0.0
                        self._targetSafeDeg[i] = self._onlineAppliedYawDeg[i]
                self._publishControlLocked()
                self._publishCouplingLocked(
                    None,
                    None,
                    self._lastSvfBandOk,
                    self._calLocked,
                    True,
                    False,
                    preserveInfo=True,
                )
            self._last5HzNs = 0
            self._last25HzNs = 0
            self._lastMheNs = 0
            self._lastStandTickNs = 0
            self._lastSeatedTickNs = 0
            self._bodyNonUprightAccumS = 0.0
            self._pendingSeatedSyncDeg = 0.0
        self.lastSnapshot = self._buildSnapshot()

    def onUnpauseTracking(self) -> None:
        self.pausedForTracking = False
        self.seatedLyingDrift.onUnpauseTracking()
        with self._ringLock:
            self._ring5Write = 0
            self._ring5Count = 0
            self._ring5Gen += 1
            self._ring25Write = 0
            self._ring25Count = 0
            self._ring25ReadyForHold = False
            self._hasPrev5HzMotionSample = False
            self._hasHmdStandAnchor = False
            self._lastHmdMoveClockS = -1e9
            self._resetYStepCandidate()
            self._recentPostureHold = False
            self._liveUprightNow = False
            self._bgFusionActive = False
            self._liveSidewaysGazeActive = False
            self._liveSidewaysGazeHoldS = 0.0
            self._bgSidewaysGazeActive = False
            self._bgSidewaysGazeHoldS = 0.0
            self._lastHmdYawDeg = math.nan
            self._lastChRawYawDeg = math.nan
            self._lastHmdOffHead = False
            self._motionSinceLastInfer = True
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
                    self._targetSafeDeg[i] = self._onlineAppliedYawDeg[i]
            self._publishControlLocked()
            self._publishCouplingLocked(None, None, False, self._calLocked, False, False)
        self._last5HzNs = 0
        self._last25HzNs = 0
        self._lastMheNs = 0
        self._lastStandTickNs = 0
        self._lastSeatedTickNs = 0
        self._bodyNonUprightAccumS = 0.0
        self._pendingSeatedSyncDeg = 0.0
        self.lastSnapshot = self._buildSnapshot()

    # ------------------------------------------------------------------
    # Seated/lying seam & 200 Hz ingestion (AutoHeadingRecovery.kt L2395-3614)
    # ------------------------------------------------------------------
    @staticmethod
    def _isBodyUprightByImus(
        rChY: float,
        rHipY: float,
        rLthY: float,
        rRthY: float,
        rLshY: float,
        rRshY: float,
    ) -> bool:
        if rChY < 0.78 or rHipY < 0.78:
            return False
        both_legs = (min(rLthY, rRthY) >= 0.65) and (max(rLshY, rRshY) >= 0.45)
        one_leg_stance = (rLthY >= 0.80 and rLshY >= 0.65) or (rRthY >= 0.80 and rRshY >= 0.65)
        return both_legs or one_leg_stance

    @staticmethod
    def _isFiniteNonZeroQuat(q: Quaternion) -> bool:
        qx = float(q.x)
        qy = float(q.y)
        qz = float(q.z)
        qw = float(q.w)
        n2 = qx * qx + qy * qy + qz * qz + qw * qw
        return (
            math.isfinite(qx)
            and math.isfinite(qy)
            and math.isfinite(qz)
            and math.isfinite(qw)
            and math.isfinite(n2)
            and n2 > 1e-12
        )

    @staticmethod
    def _isFiniteVec3(v: Vector3) -> bool:
        return math.isfinite(float(v.x)) and math.isfinite(float(v.y)) and math.isfinite(float(v.z))

    def packSeatedBodySlotFromTracker(
        self,
        slot: int,
        tracker: Any,
        nowNs: int,
        useRAdjLatest: bool,
    ) -> None:
        sd_fresh = self._sdFresh
        sd_qx = self._sdRawQx
        sd_qy = self._sdRawQy
        sd_qz = self._sdRawQz
        sd_qw = self._sdRawQw
        sd_acc = self._sdAccNorm
        sd_yaw = self._sdAdjYawDeg
        sd_upy = self._sdAdjUpY
        if tracker is None:
            sd_fresh[slot] = False
            sd_qx[slot] = 0.0
            sd_qy[slot] = 0.0
            sd_qz[slot] = 0.0
            sd_qw[slot] = 1.0
            sd_acc[slot] = 0.0
            sd_yaw[slot] = 0.0
            sd_upy[slot] = 1.0
            return

        _isfinite = math.isfinite
        _sqrt = math.sqrt
        q_raw = tracker.getRawRotation()
        rqx = q_raw.x
        rqy = q_raw.y
        rqz = q_raw.z
        rqw = q_raw.w
        rn2 = rqx * rqx + rqy * rqy + rqz * rqz + rqw * rqw
        q_raw_ok = (
            _isfinite(rqx)
            and _isfinite(rqy)
            and _isfinite(rqz)
            and _isfinite(rqw)
            and _isfinite(rn2)
            and rn2 > 1e-12
        )
        if tracker.status.sendData and q_raw_ok:
            ldt = tracker.lastDataTickNs
            fresh = ldt <= 0 or (nowNs - ldt) * 1e-6 <= tracker.hardPacketAgeMs()
        else:
            fresh = False
        sd_fresh[slot] = fresh
        if q_raw_ok:
            sd_qx[slot] = rqx
            sd_qy[slot] = rqy
            sd_qz[slot] = rqz
            sd_qw[slot] = rqw
        else:
            sd_qx[slot] = 0.0
            sd_qy[slot] = 0.0
            sd_qz[slot] = 0.0
            sd_qw[slot] = 1.0

        acc = tracker.getAcceleration()
        ax = acc.x
        ay = acc.y
        az = acc.z
        if _isfinite(ax) and _isfinite(ay) and _isfinite(az):
            acc_len = _sqrt(ax * ax + ay * ay + az * az)
            sd_acc[slot] = acc_len if _isfinite(acc_len) else 0.0
        else:
            sd_acc[slot] = 0.0

        r_off = slot * 9
        r_adj = self._trackerPositionEstimator.rAdjLatest
        r2 = r_adj[r_off + 2]
        r5 = r_adj[r_off + 5]
        r8 = r_adj[r_off + 8]
        if (
            useRAdjLatest
            and _isfinite(r2)
            and _isfinite(r5)
            and _isfinite(r8)
            and (r2 != 0.0 or r5 != 0.0 or r8 != 0.0)
        ):
            up_y = r_adj[r_off + 4]
            s_v = r2 - r_adj[r_off + 6]
            c_v = r_adj[r_off] + r8
            yaw_deg = 0.0 if (s_v * s_v + c_v * c_v < 1e-12) else math.atan2(s_v, c_v) * RAD_TO_DEG
            if _isfinite(up_y) and _isfinite(yaw_deg):
                sd_upy[slot] = up_y
                sd_yaw[slot] = yaw_deg
            else:
                sd_upy[slot] = 1.0
                sd_yaw[slot] = 0.0
                sd_fresh[slot] = False
        else:
            q_adj = tracker.getPhysicsRotation()
            aqx = q_adj.x
            aqy = q_adj.y
            aqz = q_adj.z
            aqw = q_adj.w
            an2 = aqx * aqx + aqy * aqy + aqz * aqz + aqw * aqw
            if (
                _isfinite(aqx)
                and _isfinite(aqy)
                and _isfinite(aqz)
                and _isfinite(aqw)
                and _isfinite(an2)
                and an2 > 1e-12
            ):
                inv_a = 1.0 / _sqrt(an2)
                nx = aqx * inv_a
                ny = aqy * inv_a
                nz = aqz * inv_a
                nw = aqw * inv_a
                xx = nx * nx
                yy = ny * ny
                zz = nz * nz
                r0 = 1.0 - 2.0 * (yy + zz)
                r2_q = 2.0 * (nx * nz + ny * nw)
                up_y = 1.0 - 2.0 * (xx + zz)
                r6_q = 2.0 * (nx * nz - ny * nw)
                r8_q = 1.0 - 2.0 * (xx + yy)
                s_v = r2_q - r6_q
                c_v = r0 + r8_q
                yaw_deg = 0.0 if (s_v * s_v + c_v * c_v < 1e-12) else math.atan2(s_v, c_v) * RAD_TO_DEG
                if _isfinite(up_y) and _isfinite(yaw_deg):
                    sd_upy[slot] = up_y
                    sd_yaw[slot] = yaw_deg
                else:
                    sd_upy[slot] = 1.0
                    sd_yaw[slot] = 0.0
                    sd_fresh[slot] = False
            else:
                sd_upy[slot] = 1.0
                sd_yaw[slot] = 0.0
                sd_fresh[slot] = False

    def stepSeatedDriftAndApply(
        self,
        dtS: float,
        inSeatedMode: bool,
        hasSeparateWaist: bool,
        hasLeft: bool,
        hasRight: bool,
        anyFresh: bool,
    ) -> None:
        seated_active = self.enabled and self.seatedDriftEnabled
        self.seatedLyingDrift.enabled = seated_active
        if (not seated_active) or (not anyFresh) or (not math.isfinite(dtS)) or dtS <= 0.0:
            if not seated_active:
                self._wasInSeatedMode = False
                self._pendingSeatedSyncDeg = 0.0
            return

        opt_mask = self.optical6DofMask
        with self._applyStateLock:
            for i in range(NUM_IMUS):
                self._sdCurApplied[i] = self._onlineAppliedYawDeg[i]
        self.seatedLyingDrift.stepTick(
            dtS=dtS,
            seatedPosture=inSeatedMode,
            hasWaist=hasSeparateWaist,
            hasLeftArm=hasLeft,
            hasRightArm=hasRight,
            rawQx=self._sdRawQx,
            rawQy=self._sdRawQy,
            rawQz=self._sdRawQz,
            rawQw=self._sdRawQw,
            accNormMps2=self._sdAccNorm,
            freshMask=self._sdFresh,
            adjYawDeg=self._sdAdjYawDeg,
            adjUpY=self._sdAdjUpY,
            curAppliedYawDeg=self._sdCurApplied,
            outDeltaAppliedDeg=self._sdDeltaAppliedDeg,
            opticalSlotMask=opt_mask,
        )

        max_delta = 0.0
        if inSeatedMode and self.isApplyingLive():
            with self._applyStateLock:
                for k in range(NUM_IMUS):
                    if (opt_mask & (1 << k)) != 0:
                        continue
                    if (not hasSeparateWaist) and k == IMU_WAIST:
                        continue
                    if (not hasLeft) and k == IMU_L_UA:
                        continue
                    if (not hasRight) and k == IMU_R_UA:
                        continue
                    d = self._sdDeltaAppliedDeg[k]
                    if math.isfinite(d) and d != 0.0:
                        cur = self._onlineAppliedYawDeg[k]
                        cur_safe = cur if math.isfinite(cur) else 0.0
                        nxt = _wrap_deg(cur_safe + d)
                        if math.isfinite(nxt):
                            self._onlineAppliedYawDeg[k] = nxt
                            ad = abs(d)
                            if ad > max_delta:
                                max_delta = ad
                if not hasSeparateWaist:
                    self._onlineAppliedYawDeg[IMU_WAIST] = self._onlineAppliedYawDeg[IMU_HIP]
                    self._bgDeltaDeg[IMU_WAIST] = self._bgDeltaDeg[IMU_HIP]
                if not hasLeft:
                    self._onlineAppliedYawDeg[IMU_L_UA] = 0.0
                    self._bgDeltaDeg[IMU_L_UA] = 0.0
                    self._bgDeltaTargetDeg[IMU_L_UA] = 0.0
                    self._bgAnchored[IMU_L_UA] = False
                    self._armCtrlAnchored[0] = False
                if not hasRight:
                    self._onlineAppliedYawDeg[IMU_R_UA] = 0.0
                    self._bgDeltaDeg[IMU_R_UA] = 0.0
                    self._bgDeltaTargetDeg[IMU_R_UA] = 0.0
                    self._bgAnchored[IMU_R_UA] = False
                    self._armCtrlAnchored[1] = False
                self._recomputeCombinedAppliedLocked()
            self._pendingSeatedSyncDeg += max_delta

        exiting_seated = self._wasInSeatedMode and (not inSeatedMode)
        if exiting_seated or (inSeatedMode and self._pendingSeatedSyncDeg >= 0.1):
            with self._ringLock:
                with self._applyStateLock:
                    for i in range(NUM_IMUS):
                        self._targetSafeDeg[i] = self._onlineAppliedYawDeg[i]
                self._publishControlLocked()
            self._pendingSeatedSyncDeg = 0.0
        self._wasInSeatedMode = inSeatedMode

    def ingestPreHeadingFromSkeleton(
        self,
        skeleton: Any,
        nowNs: Optional[int] = None,
    ) -> None:
        """Called at 200 Hz BEFORE any AutoHeading yaw is applied (strictly non-feedback)."""
        if nowNs is None:
            nowNs = time.perf_counter_ns()
        if (not self.enabled) or self.pausedForTracking or skeleton.getPauseTracking():
            self._liveUprightNow = False
            self._bgFusionActive = False
            self._lastMheNs = 0
            self._lastSeatedTickNs = 0
            return
        pelvis = skeleton.hipTracker if skeleton.hipTracker is not None else skeleton.waistTracker
        if pelvis is None:
            return
        waist = skeleton.waistTracker
        chest = skeleton.chestTracker if skeleton.chestTracker is not None else skeleton.upperChestTracker
        if chest is None:
            return
        l_th = skeleton.leftUpperLegTracker
        r_th = skeleton.rightUpperLegTracker
        l_sh = skeleton.leftLowerLegTracker
        r_sh = skeleton.rightLowerLegTracker
        if l_th is None or r_th is None or l_sh is None or r_sh is None:
            return
        l_ua = skeleton.leftUpperArmTracker
        r_ua = skeleton.rightUpperArmTracker
        head = skeleton.headTracker

        has_separate_waist = (skeleton.hipTracker is not None) and (waist is not None)
        has_l = (l_ua is not None) and (not l_ua.needReset) and bool(l_ua.status.sendData)
        has_r = (r_ua is not None) and (not r_ua.needReset) and bool(r_ua.status.sendData)

        opt_mask = 0
        if _is_external_6dof_optical(pelvis):
            opt_mask |= 1 << IMU_HIP
        if has_separate_waist:
            if _is_external_6dof_optical(waist):
                opt_mask |= 1 << IMU_WAIST
        elif (opt_mask & (1 << IMU_HIP)) != 0:
            opt_mask |= 1 << IMU_WAIST
        if _is_external_6dof_optical(chest):
            opt_mask |= 1 << IMU_CHEST
        if _is_external_6dof_optical(l_th):
            opt_mask |= 1 << IMU_L_THIGH
        if _is_external_6dof_optical(r_th):
            opt_mask |= 1 << IMU_R_THIGH
        if _is_external_6dof_optical(l_sh):
            opt_mask |= 1 << IMU_L_SHIN
        if _is_external_6dof_optical(r_sh):
            opt_mask |= 1 << IMU_R_SHIN
        if has_l and _is_external_6dof_optical(l_ua):
            opt_mask |= 1 << IMU_L_UA
        if has_r and _is_external_6dof_optical(r_ua):
            opt_mask |= 1 << IMU_R_UA
        opt_mask_changed = self.optical6DofMask != opt_mask
        if opt_mask_changed:
            self.optical6DofMask = opt_mask
            self.seatedLyingDrift.setOpticalSlotMask(opt_mask)

        if (
            opt_mask_changed
            or self.hasWaist != has_separate_waist
            or self.hasLeftArm != has_l
            or self.hasRightArm != has_r
        ):
            with self._ringLock:
                self.hasWaist = has_separate_waist
                self.hasLeftArm = has_l
                self.hasRightArm = has_r
                if opt_mask_changed or (not has_l) or (not has_r):
                    target_cleared = False
                    if (not has_l) and (
                        self._targetSafeDeg[IMU_L_UA] != 0.0
                        or self.liveControl.targetSafeDeg[IMU_L_UA] != 0.0
                    ):
                        self._targetSafeDeg[IMU_L_UA] = 0.0
                        target_cleared = True
                    if (not has_r) and (
                        self._targetSafeDeg[IMU_R_UA] != 0.0
                        or self.liveControl.targetSafeDeg[IMU_R_UA] != 0.0
                    ):
                        self._targetSafeDeg[IMU_R_UA] = 0.0
                        target_cleared = True
                    if target_cleared:
                        self._publishControlLocked()
                    with self._applyStateLock:
                        if not has_l:
                            self._armCtrlAnchored[0] = False
                            self._onlineAppliedYawDeg[IMU_L_UA] = 0.0
                            self._lastOnlineStepDeg[IMU_L_UA] = 0.0
                            self._bgDeltaDeg[IMU_L_UA] = 0.0
                            self._bgDeltaTargetDeg[IMU_L_UA] = 0.0
                            self._bgAnchored[IMU_L_UA] = False
                        if not has_r:
                            self._armCtrlAnchored[1] = False
                            self._onlineAppliedYawDeg[IMU_R_UA] = 0.0
                            self._lastOnlineStepDeg[IMU_R_UA] = 0.0
                            self._bgDeltaDeg[IMU_R_UA] = 0.0
                            self._bgDeltaTargetDeg[IMU_R_UA] = 0.0
                            self._bgAnchored[IMU_R_UA] = False
                        self._recomputeCombinedAppliedLocked()

        l_hand = skeleton.leftHandTracker
        r_hand = skeleton.rightHandTracker

        if (
            (not self._trackerPositionEstimator.hasCleanReset)
            or (pelvis.status.sendData and (not _is_external_6dof_optical(pelvis)) and pelvis.needReset)
            or (has_separate_waist and waist.status.sendData and (not _is_external_6dof_optical(waist)) and waist.needReset)
            or (chest.status.sendData and (not _is_external_6dof_optical(chest)) and chest.needReset)
            or (l_th.status.sendData and (not _is_external_6dof_optical(l_th)) and l_th.needReset)
            or (r_th.status.sendData and (not _is_external_6dof_optical(r_th)) and r_th.needReset)
            or (l_sh.status.sendData and (not _is_external_6dof_optical(l_sh)) and l_sh.needReset)
            or (r_sh.status.sendData and (not _is_external_6dof_optical(r_sh)) and r_sh.needReset)
        ):
            self._liveUprightNow = False
            self._bgFusionActive = False
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
            self._lastMheNs = 0
            self._lastSeatedTickNs = 0
            return

        if self._lastSeatedTickNs == 0:
            self._lastSeatedTickNs = nowNs
            dt_seated = 0.0
        else:
            d = (nowNs - self._lastSeatedTickNs) * 1e-9
            self._lastSeatedTickNs = nowNs
            dt_seated = _clamp(d, 0.0, 0.25)

        ph_x = 0.0
        ph_y = 0.0
        ph_z = 0.0
        qh_x = 0.0
        qh_y = 0.0
        qh_z = 0.0
        qh_w = 1.0
        hmd_ok_and_fresh = False
        if (
            head is not None
            and head.hasPosition
            and head.hasRotation
            and head.status.sendData
            and self._isFreshPacket(head, nowNs)
        ):
            ph = head.position
            qh = head.getRotation()
            if self._isFiniteVec3(ph) and self._isFiniteNonZeroQuat(qh):
                ph_x = float(ph.x)
                ph_y = float(ph.y)
                ph_z = float(ph.z)
                qh_x = float(qh.x)
                qh_y = float(qh.y)
                qh_z = float(qh.z)
                qh_w = float(qh.w)
                hmd_ok_and_fresh = True
        hmd_live = hmd_ok_and_fresh and (not self.hmdStabilizing)
        r_adj_latest = self._trackerPositionEstimator.rAdjLatest
        r2_0 = float(r_adj_latest[2])
        r5_0 = float(r_adj_latest[5])
        r8_0 = float(r_adj_latest[8])
        use_r_adj_latest = (
            hmd_live
            and math.isfinite(r2_0)
            and math.isfinite(r5_0)
            and math.isfinite(r8_0)
            and (r2_0 != 0.0 or r5_0 != 0.0 or r8_0 != 0.0)
        )

        self.packSeatedBodySlotFromTracker(0, pelvis, nowNs, use_r_adj_latest)
        self.packSeatedBodySlotFromTracker(1, waist if has_separate_waist else pelvis, nowNs, use_r_adj_latest)
        self.packSeatedBodySlotFromTracker(2, chest, nowNs, use_r_adj_latest)
        self.packSeatedBodySlotFromTracker(3, l_th, nowNs, use_r_adj_latest)
        self.packSeatedBodySlotFromTracker(4, r_th, nowNs, use_r_adj_latest)
        self.packSeatedBodySlotFromTracker(5, l_sh, nowNs, use_r_adj_latest)
        self.packSeatedBodySlotFromTracker(6, r_sh, nowNs, use_r_adj_latest)
        self.packSeatedBodySlotFromTracker(7, l_ua if has_l else None, nowNs, use_r_adj_latest)
        self.packSeatedBodySlotFromTracker(8, r_ua if has_r else None, nowNs, use_r_adj_latest)

        sd_fresh = self._sdFresh
        any_body_fresh = (
            sd_fresh[0]
            or (has_separate_waist and sd_fresh[1])
            or sd_fresh[2]
            or sd_fresh[3]
            or sd_fresh[4]
            or sd_fresh[5]
            or sd_fresh[6]
            or (has_l and sd_fresh[7])
            or (has_r and sd_fresh[8])
        )
        if hmd_live and sd_fresh[IMU_CHEST]:
            hfx = -2.0 * (qh_x * qh_z + qh_w * qh_y)
            hfz = -(1.0 - 2.0 * (qh_x * qh_x + qh_y * qh_y))
            ch_off = IMU_CHEST * 9
            cr2 = float(r_adj_latest[ch_off + 2])
            cr5 = float(r_adj_latest[ch_off + 5])
            cr8 = float(r_adj_latest[ch_off + 8])
            if (
                use_r_adj_latest
                and math.isfinite(cr2)
                and math.isfinite(cr5)
                and math.isfinite(cr8)
                and (cr2 != 0.0 or cr5 != 0.0 or cr8 != 0.0)
            ):
                cfx = -cr2
                cfz = -cr8
            else:
                cq = chest.getPhysicsRotation()
                cx = float(cq.x)
                cy = float(cq.y)
                cz = float(cq.z)
                cw = float(cq.w)
                cfx = -2.0 * (cx * cz + cw * cy)
                cfz = -(1.0 - 2.0 * (cx * cx + cy * cy))
            if hfx * hfx + hfz * hfz >= 0.03 and cfx * cfx + cfz * cfz >= 0.03:
                hmd_yaw = math.atan2(-hfx, -hfz) * RAD_TO_DEG
                ch_raw_yaw = math.atan2(-cfx, -cfz) * RAD_TO_DEG
                self._lastHmdYawDeg = hmd_yaw
                self._lastChRawYawDeg = ch_raw_yaw
                app_chest = self._appliedYawRad[IMU_CHEST] * RAD_TO_DEG
                on_chest_raw = self._onlineAppliedYawDeg[IMU_CHEST]
                on_chest = on_chest_raw if math.isfinite(on_chest_raw) else app_chest
                gaze_now = (
                    abs(_wrap_deg(hmd_yaw - (ch_raw_yaw + app_chest))) > self.BG_GAZE_THRESH_DEG
                    or abs(_wrap_deg(hmd_yaw - (ch_raw_yaw + on_chest))) > self.BG_GAZE_THRESH_DEG
                )
            else:
                self._lastHmdYawDeg = math.nan
                self._lastChRawYawDeg = math.nan
                gaze_now = True
            if gaze_now:
                self._liveSidewaysGazeHoldS = self.BG_GAZE_HOLD_S
                self._liveSidewaysGazeActive = True
            else:
                self._liveSidewaysGazeHoldS = max(0.0, self._liveSidewaysGazeHoldS - dt_seated)
                self._liveSidewaysGazeActive = self._liveSidewaysGazeHoldS > 0.0
        elif not hmd_live:
            self._lastHmdYawDeg = math.nan
            self._lastChRawYawDeg = math.nan
            self._liveSidewaysGazeHoldS = 0.0
            self._liveSidewaysGazeActive = False
            self._bgSidewaysGazeHoldS = 0.0
            self._bgSidewaysGazeActive = False

        all_body_fresh = (
            sd_fresh[0]
            and ((not has_separate_waist) or sd_fresh[1])
            and sd_fresh[2]
            and sd_fresh[3]
            and sd_fresh[4]
            and sd_fresh[5]
            and sd_fresh[6]
        )

        r_hip_y = self._sdAdjUpY[0]
        r_ch_y = self._sdAdjUpY[2]
        r_lth_y = self._sdAdjUpY[3]
        r_rth_y = self._sdAdjUpY[4]
        r_lsh_y = self._sdAdjUpY[5]
        r_rsh_y = self._sdAdjUpY[6]
        body_upright_now = self._isBodyUprightByImus(r_ch_y, r_hip_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y)
        if any_body_fresh and dt_seated > 0.0:
            if not body_upright_now:
                self._bodyNonUprightAccumS = min(10.0, self._bodyNonUprightAccumS + dt_seated)
            else:
                self._bodyNonUprightAccumS = 0.0

        seated_by_ring25 = (self._ring25ReadyForHold and self._recentPostureHold) or (
            self._hasEvaluatedSinceReset and self._lastUprightFrac < self.UPRIGHT_FRAC_MIN
        )
        if hmd_live:
            in_seated_mode = (not self.pausedForCalibration) and seated_by_ring25
        else:
            in_seated_mode = (not self.pausedForCalibration) and (
                self._bodyNonUprightAccumS >= 2.0 or (seated_by_ring25 and (not body_upright_now))
            )

        self.stepSeatedDriftAndApply(
            dtS=dt_seated,
            inSeatedMode=in_seated_mode,
            hasSeparateWaist=has_separate_waist,
            hasLeft=has_l,
            hasRight=has_r,
            anyFresh=any_body_fresh,
        )

        if head is None or (not hmd_live) or (not all_body_fresh):
            self._liveUprightNow = False
            self._bgFusionActive = False
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
            self._lastMheNs = 0
            return

        # Advance smooth <= 0.5 deg/s MHE state when upright
        self._stepMhe(nowNs)

        # Update standing height estimate on upright active-HMD standing frames
        if self._lastStandTickNs == 0:
            self._lastStandTickNs = nowNs
            dt_stand = 0.005
        else:
            d = (nowNs - self._lastStandTickNs) * 1e-9
            self._lastStandTickNs = nowNs
            dt_stand = _clamp(d, 0.0, 0.25)
        if not self.pausedForCalibration:
            self._elapsedSinceResetS += dt_stand
        self._updateStandingHmdY(
            ph_x, ph_y, ph_z, qh_x, qh_y, qh_z, qh_w,
            r_hip_y, r_ch_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y,
            dt_stand,
        )
        self._liveUprightNow = self._isUprightPosture(
            ph_y, r_ch_y, r_hip_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y
        )

        # 5 Hz orientation buffer capture
        if self._last5HzNs == 0 or (nowNs - self._last5HzNs) >= 195_000_000:
            self._last5HzNs = nowNs
            q_pelvis = pelvis.getPhysicsRotation()
            q_waist = waist.getPhysicsRotation() if has_separate_waist else q_pelvis
            if has_l:
                q_tmp = l_ua.getPhysicsRotation()
                q_l_ua = q_tmp if self._isFiniteNonZeroQuat(q_tmp) else Quaternion.IDENTITY
            else:
                q_l_ua = Quaternion.IDENTITY
            if has_r:
                q_tmp = r_ua.getPhysicsRotation()
                q_r_ua = q_tmp if self._isFiniteNonZeroQuat(q_tmp) else Quaternion.IDENTITY
            else:
                q_r_ua = Quaternion.IDENTITY
            p_h = Vector3(ph_x, ph_y, ph_z)
            q_h = Quaternion(qh_w, qh_x, qh_y, qh_z)
            l_hand_live = (
                l_hand is not None
                and l_hand.status.sendData
                and l_hand.hasPosition
                and self._isFreshPacket(l_hand, nowNs)
            )
            if l_hand_live:
                p_tmp = l_hand.position
                p_l = p_tmp if self._isFiniteVec3(p_tmp) else p_h
            else:
                p_l = p_h
            if l_hand_live and l_hand.hasRotation:
                q_tmp = l_hand.getRotation()
                q_l = q_tmp if self._isFiniteNonZeroQuat(q_tmp) else Quaternion.IDENTITY
            else:
                q_l = Quaternion.IDENTITY
            r_hand_live = (
                r_hand is not None
                and r_hand.status.sendData
                and r_hand.hasPosition
                and self._isFreshPacket(r_hand, nowNs)
            )
            if r_hand_live:
                p_tmp = r_hand.position
                p_r = p_tmp if self._isFiniteVec3(p_tmp) else p_h
            else:
                p_r = p_h
            if r_hand_live and r_hand.hasRotation:
                q_tmp = r_hand.getRotation()
                q_r = q_tmp if self._isFiniteNonZeroQuat(q_tmp) else Quaternion.IDENTITY
            else:
                q_r = Quaternion.IDENTITY
            self._push5HzFrame(
                q_pelvis,
                q_waist,
                chest.getPhysicsRotation(),
                l_th.getPhysicsRotation(),
                r_th.getPhysicsRotation(),
                l_sh.getPhysicsRotation(),
                r_sh.getPhysicsRotation(),
                q_l_ua,
                q_r_ua,
                p_h,
                q_h,
                p_l,
                q_l,
                p_r,
                q_r,
            )

        # 25 Hz SVF4 buffer capture
        tpe = self._trackerPositionEstimator
        if tpe.svfValid and (self._last25HzNs == 0 or (nowNs - self._last25HzNs) >= 39_000_000):
            self._last25HzNs = nowNs
            af = tpe.aF
            acx = float(af[2 * 3 + 0])
            acy = float(af[2 * 3 + 1])
            acz = float(af[2 * 3 + 2])
            if math.isfinite(acx) and math.isfinite(acy) and math.isfinite(acz):
                ac_mag = math.sqrt(acx * acx + acy * acy + acz * acz)
                upright = (
                    self._isUprightPosture(ph_y, r_ch_y, r_hip_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y)
                    and (ac_mag <= 3.2)
                    and (abs(acy) <= 2.8)
                )
                untrusted_mask = 0
                if not pelvis.accelPolarityTrusted:
                    untrusted_mask |= 1 << IMU_HIP
                if has_separate_waist:
                    if not waist.accelPolarityTrusted:
                        untrusted_mask |= 1 << IMU_WAIST
                elif not pelvis.accelPolarityTrusted:
                    untrusted_mask |= 1 << IMU_WAIST
                if not chest.accelPolarityTrusted:
                    untrusted_mask |= 1 << IMU_CHEST
                if not l_th.accelPolarityTrusted:
                    untrusted_mask |= 1 << IMU_L_THIGH
                if not r_th.accelPolarityTrusted:
                    untrusted_mask |= 1 << IMU_R_THIGH
                if not l_sh.accelPolarityTrusted:
                    untrusted_mask |= 1 << IMU_L_SHIN
                if not r_sh.accelPolarityTrusted:
                    untrusted_mask |= 1 << IMU_R_SHIN
                if has_l and (not l_ua.accelPolarityTrusted):
                    untrusted_mask |= 1 << IMU_L_UA
                if has_r and (not r_ua.accelPolarityTrusted):
                    untrusted_mask |= 1 << IMU_R_UA
                slot_mask = int(tpe.svfUsableSlotMask) & (~opt_mask) & (~untrusted_mask)
                self._push25HzSvfFrame(
                    tpe.aF,
                    tpe.kF,
                    tpe.ahF,
                    upright,
                    float(tpe.hmdInstOmegaDegS),
                    slot_mask,
                )

    def ingestDirect5HzAnd25Hz(
        self,
        qImu9: Sequence[Quaternion],
        pHmd: Vector3,
        qHmd: Quaternion,
        pLHand: Vector3,
        qLHand: Quaternion,
        pRHand: Vector3,
        qRHand: Quaternion,
        push5Hz: bool,
        push25Hz: bool,
        dtS: float,
        qRaw9: Optional[Sequence[Quaternion]] = None,
        aWorld27: Optional[Sequence[float]] = None,
        hmdFresh: bool = True,
        bodyFresh9: Optional[Sequence[bool]] = None,
    ) -> None:
        """Direct deterministic ingestion for offline replay / unit tests."""
        tpe = self._trackerPositionEstimator
        r_adj_latest = tpe.rAdjLatest
        r2_0 = float(r_adj_latest[2])
        r5_0 = float(r_adj_latest[5])
        r8_0 = float(r_adj_latest[8])
        has_r_adj = (
            math.isfinite(r2_0)
            and math.isfinite(r5_0)
            and math.isfinite(r8_0)
            and (r2_0 != 0.0 or r5_0 != 0.0 or r8_0 != 0.0)
        )
        raw_source = qRaw9 if qRaw9 is not None else qImu9
        n_raw = len(raw_source)
        n_imu = len(qImu9)
        any_body_fresh = False
        for k in range(NUM_IMUS):
            raw_ok = k < n_raw and self._isFiniteNonZeroQuat(raw_source[k])
            adj_ok = k < n_imu and self._isFiniteNonZeroQuat(qImu9[k])
            fresh_k = (
                (bodyFresh9 is None or (k < len(bodyFresh9) and bool(bodyFresh9[k])))
                and (k >= n_raw or raw_ok)
                and (k >= n_imu or adj_ok)
            )
            self._sdFresh[k] = fresh_k
            if fresh_k:
                any_body_fresh = True
            qr = raw_source[k] if raw_ok else Quaternion.IDENTITY
            self._sdRawQx[k] = float(qr.x)
            self._sdRawQy[k] = float(qr.y)
            self._sdRawQz[k] = float(qr.z)
            self._sdRawQw[k] = float(qr.w)
            if aWorld27 is not None and k * 3 + 2 < len(aWorld27):
                ax = float(aWorld27[k * 3 + 0])
                ay = float(aWorld27[k * 3 + 1])
                az = float(aWorld27[k * 3 + 2])
                acc_raw = (
                    math.sqrt(ax * ax + ay * ay + az * az)
                    if (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az))
                    else 0.0
                )
            elif tpe.svfValid:
                af = tpe.aF
                ax = float(af[k * 3 + 0])
                ay = float(af[k * 3 + 1])
                az = float(af[k * 3 + 2])
                acc_raw = (
                    math.sqrt(ax * ax + ay * ay + az * az)
                    if (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az))
                    else 0.0
                )
            else:
                acc_raw = 0.0
            self._sdAccNorm[k] = acc_raw if math.isfinite(acc_raw) else 0.0
            r_off = k * 9
            rk2 = float(r_adj_latest[r_off + 2])
            rk5 = float(r_adj_latest[r_off + 5])
            rk8 = float(r_adj_latest[r_off + 8])
            slot_has_r_adj = (
                has_r_adj
                and math.isfinite(rk2)
                and math.isfinite(rk5)
                and math.isfinite(rk8)
                and (rk2 != 0.0 or rk5 != 0.0 or rk8 != 0.0)
            )
            if slot_has_r_adj:
                up_y = float(r_adj_latest[r_off + 4])
                yaw_deg = SeatedLyingDriftEstimator.verticalYawDegFromMat3(r_adj_latest, r_off)
                if math.isfinite(up_y) and math.isfinite(yaw_deg):
                    self._sdAdjUpY[k] = up_y
                    self._sdAdjYawDeg[k] = yaw_deg
                else:
                    self._sdAdjUpY[k] = 1.0
                    self._sdAdjYawDeg[k] = 0.0
                    self._sdFresh[k] = False
            elif adj_ok:
                _quat_to_mat3_list(qImu9[k], self._sdRAdjTmp, 0)
                up_y = self._sdRAdjTmp[4]
                yaw_deg = SeatedLyingDriftEstimator.verticalYawDegFromMat3(self._sdRAdjTmp, 0)
                if math.isfinite(up_y) and math.isfinite(yaw_deg):
                    self._sdAdjUpY[k] = up_y
                    self._sdAdjYawDeg[k] = yaw_deg
                else:
                    self._sdAdjUpY[k] = 1.0
                    self._sdAdjYawDeg[k] = 0.0
                    self._sdFresh[k] = False
            else:
                self._sdAdjUpY[k] = 1.0
                self._sdAdjYawDeg[k] = 0.0

        r_hip_y = self._sdAdjUpY[0]
        r_ch_y = self._sdAdjUpY[2]
        r_lth_y = self._sdAdjUpY[3]
        r_rth_y = self._sdAdjUpY[4]
        r_lsh_y = self._sdAdjUpY[5]
        r_rsh_y = self._sdAdjUpY[6]
        hmd_pose_finite = self._isFiniteVec3(pHmd) and self._isFiniteNonZeroQuat(qHmd)
        hmd_live = hmdFresh and (not self.hmdStabilizing) and hmd_pose_finite
        safe_dt_s = _clamp(float(dtS), 0.0, 0.25) if math.isfinite(float(dtS)) else 0.0
        if hmd_live and self._sdFresh[IMU_CHEST] and IMU_CHEST < n_imu:
            hx = float(qHmd.x)
            hy = float(qHmd.y)
            hz = float(qHmd.z)
            hw = float(qHmd.w)
            hfx = -2.0 * (hx * hz + hw * hy)
            hfz = -(1.0 - 2.0 * (hx * hx + hy * hy))
            cq = qImu9[IMU_CHEST]
            cx = float(cq.x)
            cy = float(cq.y)
            cz = float(cq.z)
            cw = float(cq.w)
            cfx = -2.0 * (cx * cz + cw * cy)
            cfz = -(1.0 - 2.0 * (cx * cx + cy * cy))
            if hfx * hfx + hfz * hfz >= 0.03 and cfx * cfx + cfz * cfz >= 0.03:
                hmd_yaw = math.atan2(-hfx, -hfz) * RAD_TO_DEG
                ch_raw_yaw = math.atan2(-cfx, -cfz) * RAD_TO_DEG
                self._lastHmdYawDeg = hmd_yaw
                self._lastChRawYawDeg = ch_raw_yaw
                app_chest = self._appliedYawRad[IMU_CHEST] * RAD_TO_DEG
                on_chest_raw = self._onlineAppliedYawDeg[IMU_CHEST]
                on_chest = on_chest_raw if math.isfinite(on_chest_raw) else app_chest
                gaze_now = (
                    abs(_wrap_deg(hmd_yaw - (ch_raw_yaw + app_chest))) > self.BG_GAZE_THRESH_DEG
                    or abs(_wrap_deg(hmd_yaw - (ch_raw_yaw + on_chest))) > self.BG_GAZE_THRESH_DEG
                )
            else:
                self._lastHmdYawDeg = math.nan
                self._lastChRawYawDeg = math.nan
                gaze_now = True
            if gaze_now:
                self._liveSidewaysGazeHoldS = self.BG_GAZE_HOLD_S
                self._liveSidewaysGazeActive = True
            else:
                self._liveSidewaysGazeHoldS = max(0.0, self._liveSidewaysGazeHoldS - safe_dt_s)
                self._liveSidewaysGazeActive = self._liveSidewaysGazeHoldS > 0.0
        elif not hmd_live:
            self._lastHmdYawDeg = math.nan
            self._lastChRawYawDeg = math.nan
            self._liveSidewaysGazeHoldS = 0.0
            self._liveSidewaysGazeActive = False
            self._bgSidewaysGazeHoldS = 0.0
            self._bgSidewaysGazeActive = False

        sd_fresh = self._sdFresh
        all_body_fresh = (
            sd_fresh[0]
            and ((not self.hasWaist) or sd_fresh[1])
            and sd_fresh[2]
            and sd_fresh[3]
            and sd_fresh[4]
            and sd_fresh[5]
            and sd_fresh[6]
        )
        body_upright_now = self._isBodyUprightByImus(r_ch_y, r_hip_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y)
        if any_body_fresh and safe_dt_s > 0.0:
            if not body_upright_now:
                self._bodyNonUprightAccumS = min(10.0, self._bodyNonUprightAccumS + safe_dt_s)
            else:
                self._bodyNonUprightAccumS = 0.0

        seated_by_ring25 = (self._ring25ReadyForHold and self._recentPostureHold) or (
            self._hasEvaluatedSinceReset and self._lastUprightFrac < self.UPRIGHT_FRAC_MIN
        )
        if hmd_live:
            in_seated_mode = (not self.pausedForCalibration) and seated_by_ring25
        else:
            in_seated_mode = (not self.pausedForCalibration) and (
                self._bodyNonUprightAccumS >= 2.0 or (seated_by_ring25 and (not body_upright_now))
            )

        self.stepSeatedDriftAndApply(
            dtS=safe_dt_s,
            inSeatedMode=in_seated_mode,
            hasSeparateWaist=self.hasWaist,
            hasLeft=self.hasLeftArm,
            hasRight=self.hasRightArm,
            anyFresh=any_body_fresh,
        )

        if (not hmd_live) or (not math.isfinite(float(dtS))):
            self._liveUprightNow = False
            self._bgFusionActive = False
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
            return
        if not self.pausedForCalibration:
            self._elapsedSinceResetS += safe_dt_s
        self._updateStandingHmdY(
            float(pHmd.x), float(pHmd.y), float(pHmd.z),
            float(qHmd.x), float(qHmd.y), float(qHmd.z), float(qHmd.w),
            r_hip_y, r_ch_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y,
            float(dtS),
        )
        self._liveUprightNow = all_body_fresh and self._isUprightPosture(
            float(pHmd.y), r_ch_y, r_hip_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y
        )
        if push5Hz:
            safe_q7 = qImu9[7] if self._isFiniteNonZeroQuat(qImu9[7]) else Quaternion.IDENTITY
            safe_q8 = qImu9[8] if self._isFiniteNonZeroQuat(qImu9[8]) else Quaternion.IDENTITY
            safe_pl = pLHand if self._isFiniteVec3(pLHand) else pHmd
            safe_ql = qLHand if self._isFiniteNonZeroQuat(qLHand) else Quaternion.IDENTITY
            safe_pr = pRHand if self._isFiniteVec3(pRHand) else pHmd
            safe_qr = qRHand if self._isFiniteNonZeroQuat(qRHand) else Quaternion.IDENTITY
            self._push5HzFrame(
                qImu9[0], qImu9[1], qImu9[2], qImu9[3], qImu9[4], qImu9[5], qImu9[6], safe_q7, safe_q8,
                pHmd, qHmd, safe_pl, safe_ql, safe_pr, safe_qr,
            )
        if push25Hz and tpe.svfValid:
            af = tpe.aF
            acx = float(af[2 * 3 + 0])
            acy = float(af[2 * 3 + 1])
            acz = float(af[2 * 3 + 2])
            if math.isfinite(acx) and math.isfinite(acy) and math.isfinite(acz):
                ac_mag = math.sqrt(acx * acx + acy * acy + acz * acz)
                upright = (
                    self._isUprightPosture(
                        float(pHmd.y), r_ch_y, r_hip_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y
                    )
                    and (ac_mag <= 3.2)
                    and (abs(acy) <= 2.8)
                )
                self._push25HzSvfFrame(
                    tpe.aF,
                    tpe.kF,
                    tpe.ahF,
                    upright,
                    float(tpe.hmdInstOmegaDegS),
                    int(tpe.svfUsableSlotMask) & (~self.optical6DofMask),
                )
        self.stepMheDt(float(dtS))

    def _isUprightPosture(
        self,
        phY: float,
        rChY: float,
        rHipY: float,
        rLthY: float,
        rRthY: float,
        rLshY: float,
        rRshY: float,
    ) -> bool:
        if not (math.isfinite(phY) and math.isfinite(rChY) and math.isfinite(rHipY)):
            return False
        expected_eye_h = float(self._trackerPositionEstimator.getExpectedEyeHeightM())
        if phY < self._yStandM - 0.22 * expected_eye_h or rChY < 0.78 or rHipY < 0.78:
            return False
        both_legs = (min(rLthY, rRthY) >= 0.65) and (max(rLshY, rRshY) >= 0.45)
        one_leg_stance = (phY >= self._yStandM - 0.12 * expected_eye_h) and (
            (rLthY >= 0.80 and rLshY >= 0.65) or (rRthY >= 0.80 and rRshY >= 0.65)
        )
        return both_legs or one_leg_stance

    @staticmethod
    def _isFreshPacket(tracker: Any, nowNs: int) -> bool:
        ldt = int(getattr(tracker, "lastDataTickNs", 0))
        return ldt <= 0 or (nowNs - ldt) * 1e-6 <= _hard_packet_age_ms(tracker)

    def _updateStandingHmdY(
        self,
        phX: float,
        phY: float,
        phZ: float,
        qhX: float,
        qhY: float,
        qhZ: float,
        qhW: float,
        rHipY: float,
        rChY: float,
        rLthY: float,
        rRthY: float,
        rLshY: float,
        rRshY: float,
        dtS: float,
    ) -> None:
        qn2 = qhX * qhX + qhY * qhY + qhZ * qhZ + qhW * qhW
        if not (
            math.isfinite(phX)
            and math.isfinite(phY)
            and math.isfinite(phZ)
            and math.isfinite(qhX)
            and math.isfinite(qhY)
            and math.isfinite(qhZ)
            and math.isfinite(qhW)
            and math.isfinite(qn2)
            and qn2 > 1e-12
            and math.isfinite(dtS)
        ):
            return
        dt = _clamp(dtS, 0.0, 0.5)
        self._hmdMoveClockS += dt
        anchor_moved = False
        if not self._hasHmdStandAnchor:
            self._hmdStandAnchorPos[0] = phX
            self._hmdStandAnchorPos[1] = phY
            self._hmdStandAnchorPos[2] = phZ
            self._hmdStandAnchorQ[0] = qhX
            self._hmdStandAnchorQ[1] = qhY
            self._hmdStandAnchorQ[2] = qhZ
            self._hmdStandAnchorQ[3] = qhW
            self._hasHmdStandAnchor = True
        else:
            dx = phX - self._hmdStandAnchorPos[0]
            dy = phY - self._hmdStandAnchorPos[1]
            dz = phZ - self._hmdStandAnchorPos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            n0 = math.sqrt(qn2)
            aq = self._hmdStandAnchorQ
            n1 = math.sqrt(aq[0] * aq[0] + aq[1] * aq[1] + aq[2] * aq[2] + aq[3] * aq[3])
            inv = (1.0 / (n0 * n1)) if (n0 > 1e-8 and n1 > 1e-8) else 1.0
            dot = _clamp(abs((qhX * aq[0] + qhY * aq[1] + qhZ * aq[2] + qhW * aq[3]) * inv), 0.0, 1.0)
            ang_deg = 2.0 * math.acos(dot) * RAD_TO_DEG
            if dist > 0.002 or ang_deg > 0.5:
                self._hmdStandAnchorPos[0] = phX
                self._hmdStandAnchorPos[1] = phY
                self._hmdStandAnchorPos[2] = phZ
                aq[0] = qhX
                aq[1] = qhY
                aq[2] = qhZ
                aq[3] = qhW
                self._lastHmdMoveClockS = self._hmdMoveClockS
                anchor_moved = True

        hmd_moved_recently = (self._hmdMoveClockS - self._lastHmdMoveClockS) <= 2.0
        hmd_moving_now = (self._hmdMoveClockS - self._lastHmdMoveClockS) <= 0.60
        expected_eye_h = float(self._trackerPositionEstimator.getExpectedEyeHeightM())
        hmd_pos_valid = (
            math.isfinite(phY)
            and (phX * phX + phY * phY + phZ * phZ > 1e-6)
            and (phY > 0.8 or hmd_moved_recently)
        )
        strict_upright = (
            rChY > 0.90
            and rHipY > 0.90
            and rLthY > 0.88
            and rRthY > 0.88
            and rLshY > 0.80
            and rRshY > 0.80
        )
        very_upright = (
            rChY > 0.94
            and rHipY > 0.94
            and rLthY > 0.94
            and rRthY > 0.94
            and rLshY > 0.85
            and rRshY > 0.85
        )

        if hmd_pos_valid and (not self._lastHmdOffHead) and very_upright:
            if self._yStandSamples < 50:
                if (self._yStandSamples < 5 and phY > 0.8) or hmd_moved_recently:
                    self._yStandM = phY if self._yStandSamples == 0 else (0.9 * self._yStandM + 0.1 * phY)
                    self._yStandSamples += 1
            elif hmd_moved_recently and phY >= self._yStandM - 0.12 * expected_eye_h:
                alpha = _clamp(1.0 - math.exp(-dt / 15.0), 0.0, 0.05)
                self._yStandM += alpha * (phY - self._yStandM)

        if self._yStandSamples >= 5:
            if (
                (not hmd_pos_valid)
                or (not strict_upright)
                or self._lastHmdOffHead
                or abs(phY - self._yStandM) <= 0.12 * expected_eye_h
            ):
                self._resetYStepCandidate()
            elif not hmd_moving_now:
                if self._hmdMoveClockS - self._lastHmdMoveClockS > 1.0:
                    self._resetYStepCandidate()
            elif very_upright:
                if self._yStepCount > 0 and abs(phY - self._yStepSumY / self._yStepCount) > 0.12:
                    self._yStepDwellS = dt
                    self._yStepSumY = phY
                    self._yStepCount = 1
                    self._yStepDistinctMoves = 1 if anchor_moved else 0
                else:
                    self._yStepDwellS += dt
                    self._yStepSumY += phY
                    self._yStepCount += 1
                    if anchor_moved:
                        self._yStepDistinctMoves += 1
                if self._yStepDwellS >= 2.5 and self._yStepDistinctMoves >= 2 and self._yStepCount > 0:
                    self._yStandM = self._yStepSumY / self._yStepCount
                    self._yStandSamples = max(self._yStandSamples, 50)
                    self._resetYStepCandidate()
        else:
            self._resetYStepCandidate()

    def _push5HzFrame(
        self,
        q0: Quaternion,
        q1: Quaternion,
        q2: Quaternion,
        q3: Quaternion,
        q4: Quaternion,
        q5: Quaternion,
        q6: Quaternion,
        q7: Quaternion,
        q8: Quaternion,
        pH: Vector3,
        qH: Quaternion,
        pL: Vector3,
        qL: Quaternion,
        pR: Vector3,
        qR: Quaternion,
    ) -> None:
        if (
            not self._isFiniteVec3(pH)
            or not self._isFiniteNonZeroQuat(qH)
            or not self._isFiniteNonZeroQuat(q0)
            or not self._isFiniteNonZeroQuat(q1)
            or not self._isFiniteNonZeroQuat(q2)
            or not self._isFiniteNonZeroQuat(q3)
            or not self._isFiniteNonZeroQuat(q4)
            or not self._isFiniteNonZeroQuat(q5)
            or not self._isFiniteNonZeroQuat(q6)
            or not self._isFiniteNonZeroQuat(q7)
            or not self._isFiniteNonZeroQuat(q8)
        ):
            return
        safe_pl = pL if self._isFiniteVec3(pL) else pH
        safe_ql = qL if self._isFiniteNonZeroQuat(qL) else Quaternion.IDENTITY
        safe_pr = pR if self._isFiniteVec3(pR) else pH
        safe_qr = qR if self._isFiniteNonZeroQuat(qR) else Quaternion.IDENTITY

        with self._ringLock:
            slot = self._ring5Write % self.RING_5HZ_CAP
            q_off = slot * 36
            rq = self._ringQ5
            self._putQuat(rq, q_off + 0, q0)
            self._putQuat(rq, q_off + 4, q1)
            self._putQuat(rq, q_off + 8, q2)
            self._putQuat(rq, q_off + 12, q3)
            self._putQuat(rq, q_off + 16, q4)
            self._putQuat(rq, q_off + 20, q5)
            self._putQuat(rq, q_off + 24, q6)
            self._putQuat(rq, q_off + 28, q7)
            self._putQuat(rq, q_off + 32, q8)

            v_off = slot * 21
            rv = self._ringV5
            self._putPose(rv, v_off + 0, pH, qH)
            self._putPose(rv, v_off + 7, safe_pl, safe_ql)
            self._putPose(rv, v_off + 14, safe_pr, safe_qr)

            if not self._hasPrev5HzMotionSample:
                self._prev5HzQ[:] = rq[q_off : q_off + 36]
                self._prev5HzHmdPos[0] = float(pH.x)
                self._prev5HzHmdPos[1] = float(pH.y)
                self._prev5HzHmdPos[2] = float(pH.z)
                self._hasPrev5HzMotionSample = True
                self._motionSinceLastInfer = True
            elif not self._motionSinceLastInfer:
                moved = (
                    abs(float(pH.x) - self._prev5HzHmdPos[0]) > 0.005
                    or abs(float(pH.y) - self._prev5HzHmdPos[1]) > 0.005
                    or abs(float(pH.z) - self._prev5HzHmdPos[2]) > 0.005
                )
                if not moved:
                    pq = self._prev5HzQ
                    for i in range(NUM_IMUS):
                        o = i * 4
                        dot = abs(
                            float(rq[q_off + o]) * float(pq[o])
                            + float(rq[q_off + o + 1]) * float(pq[o + 1])
                            + float(rq[q_off + o + 2]) * float(pq[o + 2])
                            + float(rq[q_off + o + 3]) * float(pq[o + 3])
                        )
                        if 1.0 - dot > 1.4e-5:
                            moved = True
                            break
                if moved:
                    self._motionSinceLastInfer = True
                self._prev5HzQ[:] = rq[q_off : q_off + 36]
                self._prev5HzHmdPos[0] = float(pH.x)
                self._prev5HzHmdPos[1] = float(pH.y)
                self._prev5HzHmdPos[2] = float(pH.z)
            else:
                self._prev5HzQ[:] = rq[q_off : q_off + 36]
                self._prev5HzHmdPos[0] = float(pH.x)
                self._prev5HzHmdPos[1] = float(pH.y)
                self._prev5HzHmdPos[2] = float(pH.z)

            self._ring5Write += 1
            self._monotonic5HzTicks += 1
            if self._ring5Count < self.RING_5HZ_CAP:
                self._ring5Count += 1

    def _push25HzSvfFrame(
        self,
        af: Sequence[float],
        kf: Sequence[float],
        ahf: Sequence[float],
        upright: bool,
        hmdOmegaDegS: float = 0.0,
        slotMask: int = 0x3FF,
    ) -> None:
        for i in range(27):
            if not math.isfinite(float(af[i])):
                return
        for i in range(81):
            if not math.isfinite(float(kf[i])):
                return
        for i in range(3):
            if not math.isfinite(float(ahf[i])):
                return
        safe_omega = float(hmdOmegaDegS) if math.isfinite(float(hmdOmegaDegS)) else 0.0
        entered_recent_hold = False
        tpe = self._trackerPositionEstimator
        with self._ringLock:
            slot = self._ring25Write % self.RING_25HZ_CAP
            self._ringAf[slot * 27 : slot * 27 + 27] = af[0:27]
            self._ringKf[slot * 81 : slot * 81 + 81] = kf[0:81]
            r_latest = tpe.rAdjLatest
            fwd_base = slot * 4
            for t_idx in range(2):
                j = IMU_L_THIGH + t_idx
                fx = -float(r_latest[j * 9 + 2])
                fz = -float(r_latest[j * 9 + 8])
                fn = math.sqrt(fx * fx + fz * fz)
                if math.isfinite(fn) and fn > 1e-4:
                    self._ringFwd25[fwd_base + t_idx * 2 + 0] = fx / fn
                    self._ringFwd25[fwd_base + t_idx * 2 + 1] = fz / fn
                else:
                    self._ringFwd25[fwd_base + t_idx * 2 + 0] = 0.0
                    self._ringFwd25[fwd_base + t_idx * 2 + 1] = -1.0
            self._ringAhf[slot * 3 : slot * 3 + 3] = ahf[0:3]
            self._ringAComCh[slot * 3 : slot * 3 + 3] = tpe.aComCh[0:3]
            self._ringKComCh[slot * 9 : slot * 9 + 9] = tpe.kComCh[0:9]
            self._ringAhCom[slot * 3 : slot * 3 + 3] = tpe.ahCom[0:3]
            self._ringUp[slot] = upright
            self._ringWh[slot] = safe_omega
            self._ringComOk[slot] = bool(tpe.comValid)
            self._ring25SlotMask[slot] = slotMask
            self._ring25Write += 1
            if self._ring25Count < self.RING_25HZ_CAP:
                self._ring25Count += 1
            if (not self._ring25ReadyForHold) and self._ring25Count >= self.RECENT_POSTURE_25HZ_FRAMES:
                self._ring25ReadyForHold = True

            # Fast 2 s posture-entry HOLD (~2 Hz)
            if (
                self._ring25Count >= self.RECENT_POSTURE_25HZ_FRAMES
                and (self._ring25Write % 12 == 0)
            ):
                n_up50 = 0
                base50 = self._ring25Write - self.RECENT_POSTURE_25HZ_FRAMES + self.RING_25HZ_CAP * 16
                for i in range(self.RECENT_POSTURE_25HZ_FRAMES):
                    if self._ringUp[(base50 + i) % self.RING_25HZ_CAP]:
                        n_up50 += 1
                recent_2s_frac = n_up50 / float(self.RECENT_POSTURE_25HZ_FRAMES)
                if recent_2s_frac < self.RECENT_POSTURE_UPRIGHT_MIN:
                    if (not self._recentPostureHold) and (not self.pausedForCalibration):
                        self._recentPostureHold = True
                        with self._applyStateLock:
                            for i in range(NUM_IMUS):
                                self._targetSafeDeg[i] = self._onlineAppliedYawDeg[i]
                        self._lastUprightFrac = min(self._lastUprightFrac, recent_2s_frac)
                        self._lastSvfBandOk = False
                        self._lastWorkerInferMs = 0.0
                        self._publishControlLocked()
                        entered_recent_hold = True
                else:
                    self._recentPostureHold = False

            # Track sustained non-upright (>= 15 s) -> upright transitions (~2 Hz)
            if self._ring25Count >= 75 and (self._ring25Write % 12 == 0):
                n_up75 = 0
                base25 = self._ring25Write - 75 + self.RING_25HZ_CAP * 16
                for i in range(75):
                    if self._ringUp[(base25 + i) % self.RING_25HZ_CAP]:
                        n_up75 += 1
                frac_3s = n_up75 / 75.0
                if frac_3s < 0.20:
                    self._nonUprightAccumS += 12.0 * self.SAMPLE_DT_25
                    if self._nonUprightAccumS >= self.SUSTAINED_NON_UPRIGHT_MIN_S:
                        self._hadNonUprightStretch = True
                        self._lastNonUpDurS = self._nonUprightAccumS
                        self._standSeenClockS = math.nan
                        self._publishControlLocked()
                elif frac_3s >= 0.80:
                    self._nonUprightAccumS = 0.0
                    if self._hadNonUprightStretch and math.isnan(self._standSeenClockS):
                        self._standSeenClockS = self._monotonic5HzTicks * self.SAMPLE_DT_5

        if entered_recent_hold:
            self.lastSnapshot = self._buildSnapshot()

    @staticmethod
    def _putQuat(arr: np.ndarray, off: int, q: Quaternion) -> None:
        arr[off + 0] = q.x
        arr[off + 1] = q.y
        arr[off + 2] = q.z
        arr[off + 3] = q.w

    @staticmethod
    def _putPose(arr: np.ndarray, off: int, p: Vector3, q: Quaternion) -> None:
        arr[off + 0] = p.x
        arr[off + 1] = p.y
        arr[off + 2] = p.z
        arr[off + 3] = q.x
        arr[off + 4] = q.y
        arr[off + 5] = q.z
        arr[off + 6] = q.w

    # ------------------------------------------------------------------
    # Synchronous inference & SVF4 fusion cycle (AutoHeadingRecovery.kt L3615-4655)
    # ------------------------------------------------------------------
    def runInferenceCycleOnce(
        self,
        paceSliceNs: int = 0,
        allowStationarySkip: bool = False,
    ) -> HeadingSnapshot:
        """Execute one inference + SVF4 fusion pass (synchronous, deterministic)."""
        model = self._net
        if model is None:
            return self.lastSnapshot
        with self._inferScratchLock:
            with self._ringLock:
                if (
                    (not self.enabled)
                    or self.pausedForCalibration
                    or self.pausedForTracking
                    or self.hmdStabilizing
                ):
                    snap = self._buildSnapshotLocked()
                    self.lastSnapshot = snap
                    return snap
                t_len = self._ring5Count
                gen_start = self._ring5Gen
                if t_len < self.MIN_5HZ_FRAMES:
                    snap = self._buildSnapshotLocked()
                    self.lastSnapshot = snap
                    return snap
                start5 = (self._ring5Write - t_len + self.RING_5HZ_CAP * 16) % self.RING_5HZ_CAP
                for i in range(t_len):
                    s = (start5 + i) % self.RING_5HZ_CAP
                    self._wsQ[i * 36 : (i + 1) * 36] = self._ringQ5[s * 36 : (s + 1) * 36]
                    self._wsV[i * 21 : (i + 1) * 21] = self._ringV5[s * 21 : (s + 1) * 21]

                n25 = self._ring25Count
                start25 = (self._ring25Write - n25 + self.RING_25HZ_CAP * 16) % self.RING_25HZ_CAP
                for i in range(n25):
                    s = (start25 + i) % self.RING_25HZ_CAP
                    self._wsAf[i * 27 : (i + 1) * 27] = self._ringAf[s * 27 : (s + 1) * 27]
                    self._wsKf[i * 81 : (i + 1) * 81] = self._ringKf[s * 81 : (s + 1) * 81]
                    self._wsFwd25[i * 4 : (i + 1) * 4] = self._ringFwd25[s * 4 : (s + 1) * 4]
                    self._wsAhf[i * 3 : (i + 1) * 3] = self._ringAhf[s * 3 : (s + 1) * 3]
                    self._wsAComCh[i * 3 : (i + 1) * 3] = self._ringAComCh[s * 3 : (s + 1) * 3]
                    self._wsKComCh[i * 9 : (i + 1) * 9] = self._ringKComCh[s * 9 : (s + 1) * 9]
                    self._wsAhCom[i * 3 : (i + 1) * 3] = self._ringAhCom[s * 3 : (s + 1) * 3]
                    self._wsUp[i] = self._ringUp[s]
                    self._wsWh[i] = self._ringWh[s]
                    self._wsComOk[i] = self._ringComOk[s]
                    self._wsSlotMask[i] = self._ring25SlotMask[s]

                had_motion = self._motionSinceLastInfer
                eval_done_snap = self._hasEvaluatedSinceReset
                now_ring_snap_s = self._monotonic5HzTicks * self.SAMPLE_DT_5
                stand_seen_snap_s = self._standSeenClockS
                last_non_up_snap_s = self._lastNonUpDurS
                drop_waist_snap = not self.hasWaist
                drop_left_arm_snap = not self.hasLeftArm
                drop_right_arm_snap = not self.hasRightArm
                opt_mask_snap = self.optical6DofMask

            time_since_upright_s = (
                max(0.0, now_ring_snap_s - stand_seen_snap_s)
                if not math.isnan(stand_seen_snap_s)
                else 999.0
            )

            eff_n25 = n25
            if n25 >= 25:
                n_up25 = 0
                for i in range(n25):
                    if self._wsUp[i]:
                        n_up25 += 1
                up_frac = n_up25 / float(n25)
            else:
                up_frac = self._estimateUprightFrom5Hz(self._wsQ, self._wsV, t_len)

            # Post-sit fast SVF4 tail mode
            if (
                (not math.isnan(stand_seen_snap_s))
                and time_since_upright_s <= 30.0
                and n25 >= self.POST_SIT_MIN_25HZ_FRAMES
            ):
                post_len25 = min(n25, int((time_since_upright_s + 2.0) * self.SAMPLE_HZ_25))
                if self.POST_SIT_MIN_25HZ_FRAMES <= post_len25 < n25:
                    off25 = n25 - post_len25
                    n_up_tail = 0
                    for i in range(off25, n25):
                        if self._wsUp[i]:
                            n_up_tail += 1
                    tail_up_frac = n_up_tail / float(post_len25)
                    if tail_up_frac >= 0.70:
                        self._wsAf[0 : post_len25 * 27] = self._wsAf[off25 * 27 : n25 * 27]
                        self._wsKf[0 : post_len25 * 81] = self._wsKf[off25 * 81 : n25 * 81]
                        self._wsFwd25[0 : post_len25 * 4] = self._wsFwd25[off25 * 4 : n25 * 4]
                        self._wsAhf[0 : post_len25 * 3] = self._wsAhf[off25 * 3 : n25 * 3]
                        self._wsAComCh[0 : post_len25 * 3] = self._wsAComCh[off25 * 3 : n25 * 3]
                        self._wsKComCh[0 : post_len25 * 9] = self._wsKComCh[off25 * 9 : n25 * 9]
                        self._wsAhCom[0 : post_len25 * 3] = self._wsAhCom[off25 * 3 : n25 * 3]
                        self._wsUp[0:post_len25] = self._wsUp[off25:n25]
                        self._wsWh[0:post_len25] = self._wsWh[off25:n25]
                        self._wsComOk[0:post_len25] = self._wsComOk[off25:n25]
                        self._wsSlotMask[0:post_len25] = self._wsSlotMask[off25:n25]
                        eff_n25 = post_len25
                        up_frac = tail_up_frac

            if eff_n25 >= self.RECENT_POSTURE_25HZ_FRAMES:
                n_up_recent = 0
                off_recent = eff_n25 - self.RECENT_POSTURE_25HZ_FRAMES
                for i in range(off_recent, eff_n25):
                    if self._wsUp[i]:
                        n_up_recent += 1
                recent_2s_up_frac = n_up_recent / float(self.RECENT_POSTURE_25HZ_FRAMES)
            else:
                recent_2s_up_frac = up_frac

            hmd_off_head = self.isHmdOffHead(
                self._wsQ, self._wsV, t_len, self._wsAf, self._wsAhf, eff_n25
            )

            if up_frac < self.UPRIGHT_FRAC_MIN or recent_2s_up_frac < self.RECENT_POSTURE_UPRIGHT_MIN:
                eff_up_frac = min(up_frac, recent_2s_up_frac)
                with self._ringLock:
                    if (
                        gen_start != self._ring5Gen
                        or (not self.enabled)
                        or self.pausedForCalibration
                        or self.pausedForTracking
                        or self.hmdStabilizing
                    ):
                        return self.lastSnapshot
                    self._lastHmdOffHead = hmd_off_head
                    with self._applyStateLock:
                        for i in range(NUM_IMUS):
                            self._targetSafeDeg[i] = self._onlineAppliedYawDeg[i]
                    self._lastUprightFrac = eff_up_frac
                    self._lastSvfBandOk = False
                    self._lastWorkerInferMs = 0.0
                    self._publishControlLocked()
                    self._publishCouplingLocked(None, None, False, self._calLocked, True, False)
                    snap = self._buildSnapshotLocked()
                    self.lastSnapshot = snap
                    return snap

            if hmd_off_head:
                with self._ringLock:
                    if (
                        gen_start != self._ring5Gen
                        or (not self.enabled)
                        or self.pausedForCalibration
                        or self.pausedForTracking
                        or self.hmdStabilizing
                    ):
                        return self.lastSnapshot
                    self._lastHmdOffHead = True
                    with self._applyStateLock:
                        for i in range(NUM_IMUS):
                            self._targetSafeDeg[i] = self._onlineAppliedYawDeg[i]
                    self._lastUprightFrac = 0.0
                    self._lastSvfBandOk = False
                    self._lastWorkerInferMs = 0.0
                    self._publishControlLocked()
                    self._publishCouplingLocked(None, None, False, self._calLocked, True, False)
                    snap = self._buildSnapshotLocked()
                    self.lastSnapshot = snap
                    return snap

            if allowStationarySkip and eval_done_snap and (not had_motion):
                with self._ringLock:
                    if (
                        gen_start != self._ring5Gen
                        or (not self.enabled)
                        or self.pausedForCalibration
                        or self.pausedForTracking
                        or self.hmdStabilizing
                    ):
                        return self.lastSnapshot
                    self._lastHmdOffHead = False
                    with self._applyStateLock:
                        for i in range(NUM_IMUS):
                            self._targetSafeDeg[i] = self._onlineAppliedYawDeg[i]
                    self._publishControlLocked()
                    self._lastUprightFrac = up_frac
                    self._lastWorkerInferMs = 0.0
                    self._publishCouplingLocked(
                        None,
                        None,
                        self._lastSvfBandOk,
                        self._calLocked,
                        self._recentPostureHold or up_frac < self.UPRIGHT_FRAC_MIN,
                        self.liveCoupling.sidewaysGaze,
                        preserveInfo=True,
                    )
                    snap = self._buildSnapshotLocked()
                    self.lastSnapshot = snap
                    return snap

            # Post-sit clean TinyOri tail crop
            eff_t_len = t_len
            if (
                (not math.isnan(stand_seen_snap_s))
                and last_non_up_snap_s >= self.SUSTAINED_5HZ_SIT_MIN_S
                and time_since_upright_s < (self.RING_5HZ_CAP * self.SAMPLE_DT_5)
            ):
                post_len5 = min(t_len, int((time_since_upright_s + 2.0) * self.SAMPLE_HZ_5))
                if self.POST_SIT_MIN_5HZ_FRAMES <= post_len5 < t_len:
                    off5 = t_len - post_len5
                    self._wsQ[0 : post_len5 * 36] = self._wsQ[off5 * 36 : t_len * 36].copy()
                    self._wsV[0 : post_len5 * 21] = self._wsV[off5 * 21 : t_len * 21].copy()
                    eff_t_len = post_len5

            if drop_left_arm_snap or drop_right_arm_snap:
                for i in range(NUM_IMUS):
                    self._wsImuDropMask[i] = False
                self._wsImuDropMask[IMU_L_UA] = drop_left_arm_snap
                self._wsImuDropMask[IMU_R_UA] = drop_right_arm_snap
                imu_drop_mask: Optional[list[bool]] = self._wsImuDropMask
            else:
                imu_drop_mask = None

            if (
                self._ring5Gen != gen_start
                or (not self.enabled)
                or self.pausedForCalibration
                or self.pausedForTracking
                or self.hmdStabilizing
            ):
                return self.lastSnapshot

            self._wsGenStart = gen_start
            t0 = time.perf_counter_ns()
            ori = model.infer(
                self._wsQ,
                self._wsV,
                eff_t_len,
                maskHmd=False,
                paceSliceNs=paceSliceNs,
                shouldAbort=self._wsAbortCheck,
                imuDropMask=imu_drop_mask,
                dropWaist=drop_waist_snap,
            )
            if (
                self._ring5Gen != gen_start
                or (not self.enabled)
                or self.pausedForCalibration
                or self.pausedForTracking
                or self.hmdStabilizing
            ):
                return self.lastSnapshot

            if eff_n25 >= 25:
                self._trackerPositionEstimator.copyHeadingSnapshot(self._wsEdgesU6, self._wsUCh3)
                tst_ac_rms = self._burstTrimmedMaskAndAcRms(eff_n25, self._wsAf, self._wsUp)
                eff_mask = self._wsMb if self._wsBurstUseMb else self._wsUp
                raw_edge: Optional[_RawEdgeYaws] = self.computeRawEdgeYaws(
                    n25=eff_n25,
                    af=self._wsAf,
                    kf=self._wsKf,
                    ahf=self._wsAhf,
                    up=eff_mask,
                    edgesU6=self._wsEdgesU6,
                    uch=self._wsUCh3,
                    dropWaist=drop_waist_snap,
                    dropLeftArm=drop_left_arm_snap,
                    dropRightArm=drop_right_arm_snap,
                    wh=self._wsWh,
                    fwd25=self._wsFwd25,
                    slotMask25=self._wsSlotMask,
                )
                raw_com: Optional[_ComAlignResult] = self.computeRawChestCoMYaw(
                    eff_n25, eff_mask, self._wsUCh3
                )
            else:
                tst_ac_rms = 0.0
                raw_edge = None
                raw_com = None
            infer_ms = (time.perf_counter_ns() - t0) * 1e-6

            # Brief ringLock #2: lock/refine cal* baseline in [0..CAL_WINDOW_MAX_S]
            with self._ringLock:
                if (
                    gen_start != self._ring5Gen
                    or (not self.enabled)
                    or self.pausedForCalibration
                    or self.pausedForTracking
                    or self.hmdStabilizing
                ):
                    return self.lastSnapshot
                self._lastHmdOffHead = False
                if self._recentPostureHold:
                    return self.lastSnapshot

                now_ring_s = self._monotonic5HzTicks * self.SAMPLE_DT_5
                in_cal_window = (not self.calLockedByMountOnly) and (
                    self._elapsedSinceResetS <= self.CAL_WINDOW_MAX_S
                )
                if in_cal_window and raw_edge is not None and (0.20 <= tst_ac_rms <= 1.25):
                    if not self._calLocked:
                        if eff_n25 >= 250 and up_frac >= self.UPRIGHT_FRAC_MIN:
                            for e in range(self._totalEdges):
                                if not self.isEdgeActiveForTopology(
                                    e, drop_waist_snap, drop_left_arm_snap, drop_right_arm_snap
                                ):
                                    continue
                                if raw_edge.infE[e] >= self.MIN_EDGE_INFO:
                                    self._calEdgeYaw[e] = raw_edge.dE[e]
                                    self._calEdgeInfo[e] = raw_edge.infE[e]
                                    self._calEdgeLocked[e] = True
                            if raw_edge.infCh >= self.MIN_EDGE_INFO * 0.5:
                                self._calChYaw = 0.0
                                self._calChInfo = raw_edge.infCh
                                self._calChLocked = True
                            self._calAcRms = tst_ac_rms
                            self._calLocked = True
                            self._calN25Locked = eff_n25
                    else:
                        can_refine_early = (
                            in_cal_window
                            and self._calN25Locked < 650
                            and eff_n25 >= self._calN25Locked + 100
                        )
                        any_unlocked = not self._calChLocked
                        if not any_unlocked:
                            for e in range(self._totalEdges):
                                if (
                                    self.isEdgeActiveForTopology(
                                        e, drop_waist_snap, drop_left_arm_snap, drop_right_arm_snap
                                    )
                                    and not self._calEdgeLocked[e]
                                ):
                                    any_unlocked = True
                                    break
                        if can_refine_early or any_unlocked:
                            for e in range(self._totalEdges):
                                if not self.isEdgeActiveForTopology(
                                    e, drop_waist_snap, drop_left_arm_snap, drop_right_arm_snap
                                ):
                                    continue
                                if (
                                    (not self._calEdgeLocked[e]) or can_refine_early
                                ) and raw_edge.infE[e] >= self.MIN_EDGE_INFO:
                                    self._calEdgeYaw[e] = raw_edge.dE[e]
                                    self._calEdgeInfo[e] = raw_edge.infE[e]
                                    self._calEdgeLocked[e] = True
                            if (
                                (not self._calChLocked) or can_refine_early
                            ) and raw_edge.infCh >= self.MIN_EDGE_INFO * 0.5:
                                self._calChYaw = 0.0
                                self._calChInfo = raw_edge.infCh
                                self._calChLocked = True
                            if can_refine_early:
                                self._calAcRms = tst_ac_rms
                                self._calN25Locked = eff_n25
                elif not in_cal_window:
                    for e in range(self._totalEdges):
                        if e == 6 or e == 7:
                            continue
                        if not self._calEdgeLocked[e]:
                            self._calEdgeYaw[e] = 0.0
                            self._calEdgeInfo[e] = 1000.0
                            self._calEdgeLocked[e] = True
                    if not self._calChLocked:
                        self._calChYaw = 0.0
                        self._calChInfo = 1000.0
                        self._calChLocked = True
                    if not self._calLocked:
                        self._calAcRms = 0.50
                        self._calLocked = True

                snap_cal_locked = self._calLocked
                snap_cal_ch_locked = self._calChLocked
                snap_cal_ch_yaw = self._calChYaw
                snap_cal_ch_info = self._calChInfo
                snap_cal_ac_rms = self._calAcRms
                self._wsCalEdgeLocked[:] = self._calEdgeLocked
                self._wsCalEdgeYaw[:] = self._calEdgeYaw
                self._wsCalEdgeInfo[:] = self._calEdgeInfo
                self._wsLastSvfVetoClockS[:] = self._lastSvfVetoClockS
                with self._applyStateLock:
                    self._wsCurApplied[:] = self._onlineAppliedYawDeg

            # SVF4 factor graph + sideways gaze check + TinyOri fusion outside ringLock
            if raw_edge is not None:
                svf = self.buildFactorGraphSvf4Result(
                    dTst=raw_edge.dE,
                    infTst=raw_edge.infE,
                    rTst=raw_edge.rE,
                    dChTst=raw_edge.dCh,
                    infChTst=raw_edge.infCh,
                    calLocked=snap_cal_locked,
                    calEdgeLocked=self._wsCalEdgeLocked,
                    calEdgeYaw=self._wsCalEdgeYaw,
                    calEdgeInfo=self._wsCalEdgeInfo,
                    calChLocked=snap_cal_ch_locked,
                    calChYaw=snap_cal_ch_yaw,
                    calChInfo=snap_cal_ch_info,
                    upFrac=up_frac,
                    tstAcRms=tst_ac_rms,
                    dropWaist=drop_waist_snap,
                    dropLeftArm=drop_left_arm_snap,
                    dropRightArm=drop_right_arm_snap,
                    dChComRad=raw_com.dRad if raw_com is not None else 0.0,
                    infChCom=raw_com.inf if raw_com is not None else 0.0,
                    rChCom=raw_com.r if raw_com is not None else 0.0,
                    chComOk=raw_com.ok if raw_com is not None else False,
                )
            else:
                svf = Svf4HeadingResult(
                    [0.0] * NUM_IMUS, [False] * NUM_IMUS, [0.0] * NUM_IMUS, 0.0, 0.0, 0.0, 0.0
                )

            sideways_gaze_active = self.hasSidewaysGazeInWindow(
                self._wsQ, self._wsV, eff_t_len, self._wsCurApplied[IMU_CHEST]
            )
            eff_cal_ac = snap_cal_ac_rms if snap_cal_locked else svf.tstAcRms
            svf_band_active = (
                (0.20 <= eff_cal_ac <= 1.25)
                and (0.20 <= svf.tstAcRms <= 1.25)
                and (svf.meanEdgeR >= 0.85)
            )
            for i in range(NUM_IMUS):
                self._edgeLocalOpposeBuf[i] = False
            if svf_band_active:
                for k in range(NUM_IMUS):
                    inf_k = max(svf.nodeInfo[k], svf.chInfo) if k == IMU_CHEST else svf.nodeInfo[k]
                    acc_valid_k = svf.maskObs[k] and (inf_k >= self.MIN_EDGE_INFO)
                    if acc_valid_k:
                        ori_k = float(ori.corObsDeg[k])
                        gap_deg = abs(_wrap_deg(ori_k - svf.corObsDeg[k]))
                        if gap_deg > 8.0:
                            is_extreme_opp = gap_deg > 25.0 or (
                                (ori_k * svf.corObsDeg[k] < 0.0) and gap_deg > 16.0
                            )
                            if (not sideways_gaze_active) or is_extreme_opp:
                                self._wsLastSvfVetoClockS[k] = now_ring_s
                        else:
                            self._wsLastSvfVetoClockS[k] = -1e9

                for ed in ALL_EDGES:
                    if not self.isEdgeActiveForTopology(
                        ed.index, drop_waist_snap, drop_left_arm_snap, drop_right_arm_snap
                    ):
                        continue
                    if ed.index == EDGE_HIP_CHEST_DIRECT and (not drop_waist_snap) and svf.edgeOk[0]:
                        continue
                    if ed.index < len(svf.edgeOk) and svf.edgeOk[ed.index]:
                        if ed.index == EDGE_HIP_CHEST_DIRECT:
                            opp_node = IMU_HIP
                        elif ed.index == 1:
                            opp_node = IMU_WAIST
                        else:
                            opp_node = ed.child
                        rel_ori = _wrap_deg(float(ori.corObsDeg[ed.child]) - float(ori.corObsDeg[ed.parent]))
                        rel_svf = _wrap_deg(svf.dNetRad[ed.index] * RAD_TO_DEG)
                        rel_gap = abs(_wrap_deg(rel_ori - rel_svf))
                        if rel_gap > 8.0:
                            self._edgeLocalOpposeBuf[opp_node] = True
                            is_extreme_rel = rel_gap > 25.0 or (
                                (rel_ori * rel_svf < 0.0) and rel_gap > 16.0
                            )
                            if (not sideways_gaze_active) or is_extreme_rel:
                                self._wsLastSvfVetoClockS[opp_node] = now_ring_s
                        elif (not svf.maskObs[opp_node]) and abs(float(ori.corObsDeg[opp_node])) <= 8.0:
                            self._wsLastSvfVetoClockS[opp_node] = -1e9

            for k in range(NUM_IMUS):
                self._recentSvfVetoBuf[k] = (now_ring_s - self._wsLastSvfVetoClockS[k]) <= 90.0

            with self._applyStateLock:
                self._wsCurApplied[:] = self._onlineAppliedYawDeg
            fused = self.fuseSvf4AndTinyOri(
                svf=svf,
                ori=ori,
                upFrac=up_frac,
                calAcRms=eff_cal_ac,
                tstAcRms=svf.tstAcRms,
                calLocked=snap_cal_locked,
                recentSvfVeto=self._recentSvfVetoBuf,
                timeSinceUprightS=time_since_upright_s,
                edgeLocalOppose=self._edgeLocalOpposeBuf,
                dropWaist=drop_waist_snap,
                dropLeftArm=drop_left_arm_snap,
                dropRightArm=drop_right_arm_snap,
                appliedYawDeg=self._wsCurApplied,
                sidewaysGazeActive=sideways_gaze_active,
                strapAllGreen=bool(self._trackerPositionEstimator.isTorsoLegAllGreen()),
            )
            if drop_left_arm_snap:
                fused.fusSafeDeg[IMU_L_UA] = 0.0
            if drop_right_arm_snap:
                fused.fusSafeDeg[IMU_R_UA] = 0.0
            if drop_waist_snap:
                fused.fusSafeDeg[IMU_WAIST] = fused.fusSafeDeg[IMU_HIP]
            if opt_mask_snap != 0:
                for k in range(NUM_IMUS):
                    if (opt_mask_snap & (1 << k)) != 0:
                        fused.fusSafeDeg[k] = 0.0

            # Bounded 1.5 deg/s per-tracker post-sit burst slew gate
            burst_flags = [False] * NUM_IMUS
            if snap_cal_locked and fused.svfBandOk and time_since_upright_s <= self.POST_SIT_BURST_WINDOW_S:
                test_ni = svf.testNodeInfo if svf.testNodeInfo is not None else svf.nodeInfo
                for k in range(NUM_IMUS):
                    if (opt_mask_snap & (1 << k)) != 0:
                        continue
                    inf_k = max(svf.nodeInfo[k], svf.chInfo) if k == IMU_CHEST else svf.nodeInfo[k]
                    tst_inf_k = max(test_ni[k], svf.chInfo) if k == IMU_CHEST else test_ni[k]
                    if (
                        svf.maskObs[k]
                        and inf_k >= 360.0
                        and tst_inf_k >= self.POST_SIT_MIN_INFO
                        and abs(svf.corObsDeg[k]) >= self.POST_SIT_MIN_DRIFT_DEG
                    ):
                        burst_flags[k] = True
                if drop_waist_snap:
                    burst_flags[IMU_WAIST] = burst_flags[IMU_HIP]
                if drop_left_arm_snap:
                    burst_flags[IMU_L_UA] = False
                if drop_right_arm_snap:
                    burst_flags[IMU_R_UA] = False
                if opt_mask_snap != 0:
                    for k in range(NUM_IMUS):
                        if (opt_mask_snap & (1 << k)) != 0:
                            burst_flags[k] = False

            # Brief ringLock #3: commit converged targets, telemetry & coupling
            committed = False
            with self._ringLock:
                if (
                    gen_start == self._ring5Gen
                    and self.enabled
                    and (not self.pausedForCalibration)
                    and (not self.pausedForTracking)
                    and (not self.hmdStabilizing)
                    and (not self._recentPostureHold)
                ):
                    self._lastSvfVetoClockS[:] = self._wsLastSvfVetoClockS
                    for i in range(NUM_IMUS):
                        self._lastOriObsDeg[i] = float(ori.corObsDeg[i])
                        self._lastSvfObsDeg[i] = float(svf.corObsDeg[i])
                        self._targetSafeDeg[i] = float(fused.fusSafeDeg[i])
                    self._publishControlLocked(burst_flags)
                    self._lastUprightFrac = up_frac
                    self._lastSvfBandOk = fused.svfBandOk
                    self._lastWorkerInferMs = infer_ms
                    self._hasEvaluatedSinceReset = True
                    self._motionSinceLastInfer = False
                    self._publishCouplingLocked(
                        svfInfo=svf.nodeInfo,
                        svfTestInfo=svf.testNodeInfo,
                        svfBandOk=fused.svfBandOk,
                        calLockedVal=snap_cal_locked,
                        pausedPostureVal=self._recentPostureHold or up_frac < self.UPRIGHT_FRAC_MIN,
                        sidewaysGazeVal=sideways_gaze_active,
                    )
                    committed = True
            if not committed:
                return self.lastSnapshot

            # Feed SVF4 anchors outside ringLock
            if (
                self.seatedDriftEnabled
                and (not self.hmdStabilizing)
                and snap_cal_locked
                and fused.svfBandOk
                and svf.graphSolved
                and up_frac >= self.UPRIGHT_FRAC_MIN
            ):
                self.seatedLyingDrift.feedSvfAnchors(
                    svfCorObsDeg=svf.corObsDeg,
                    svfMaskObs=svf.maskObs,
                    svfNodeInfo=svf.nodeInfo,
                    svfChInfo=svf.chInfo,
                    minEdgeInfo=self.MIN_EDGE_INFO,
                    dropWaist=drop_waist_snap,
                    dropLeftArm=drop_left_arm_snap,
                    dropRightArm=drop_right_arm_snap,
                    opticalSlotMask=opt_mask_snap,
                )

            snap = self._buildSnapshot()
            self.lastSnapshot = snap
            return snap

    def hasSidewaysGazeInWindow(
        self,
        qCopy: Sequence[float] | np.ndarray,
        vCopy: Sequence[float] | np.ndarray,
        tLen: int,
        chestAppliedDeg: float,
    ) -> bool:
        if tLen <= 0:
            return False
        start = max(0, tLen - self.SIDEWAYS_GAZE_WINDOW_FRAMES)
        valid_cnt = 0
        side_cnt = 0
        latest_abs_gaze = 0.0
        for i in range(start, tLen):
            h_off = i * 21 + 3
            hx = float(vCopy[h_off])
            hy = float(vCopy[h_off + 1])
            hz = float(vCopy[h_off + 2])
            hw = float(vCopy[h_off + 3])
            hfx = -2.0 * (hx * hz + hw * hy)
            hfz = -(1.0 - 2.0 * (hx * hx + hy * hy))
            if hfx * hfx + hfz * hfz < 0.03:
                continue

            c_off = (i * NUM_IMUS + IMU_CHEST) * 4
            cx = float(qCopy[c_off])
            cy = float(qCopy[c_off + 1])
            cz = float(qCopy[c_off + 2])
            cw = float(qCopy[c_off + 3])
            cfx = -2.0 * (cx * cz + cw * cy)
            cfz = -(1.0 - 2.0 * (cx * cx + cy * cy))
            if cfx * cfx + cfz * cfz < 0.03:
                continue

            hmd_yaw = math.atan2(-hfx, -hfz) * RAD_TO_DEG
            ch_yaw = math.atan2(-cfx, -cfz) * RAD_TO_DEG + chestAppliedDeg
            abs_gaze = abs(_wrap_deg(hmd_yaw - ch_yaw))
            latest_abs_gaze = abs_gaze
            valid_cnt += 1
            if abs_gaze > self.SIDEWAYS_GAZE_THRESH_DEG:
                side_cnt += 1
        if valid_cnt == 0:
            return False
        return (
            latest_abs_gaze > self.SIDEWAYS_GAZE_THRESH_DEG
            or (side_cnt / float(valid_cnt)) >= self.SIDEWAYS_GAZE_FRAC_MIN
        )

    def isHmdOffHead(
        self,
        qCopy: Sequence[float] | np.ndarray,
        vCopy: Sequence[float] | np.ndarray,
        tLen: int,
        afCopy: Sequence[float],
        ahfCopy: Sequence[float],
        n25: int,
    ) -> bool:
        w5 = min(tLen, 75)  # last 15 s @ 5 Hz
        if w5 < 25:
            return False
        i5_start = tLen - w5
        p0_off = i5_start * 21
        px0 = float(vCopy[p0_off])
        py0 = float(vCopy[p0_off + 1])
        pz0 = float(vCopy[p0_off + 2])
        hmd_disp = 0.0
        hmd_rot_deg = 0.0
        body_rot_deg = 0.0
        body_idx = (0, 2, 3, 4)  # HIP, CHEST, L_THIGH, R_THIGH
        for i in range(i5_start + 1, tLen):
            v_off = i * 21
            dx = float(vCopy[v_off]) - px0
            dy = float(vCopy[v_off + 1]) - py0
            dz = float(vCopy[v_off + 2]) - pz0
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d > hmd_disp:
                hmd_disp = d
            hr = self._quatAngleDegBetween(vCopy, p0_off + 3, v_off + 3)
            if hr > hmd_rot_deg:
                hmd_rot_deg = hr
            for b in body_idx:
                br = self._quatAngleDegBetween(qCopy, (i5_start * 9 + b) * 4, (i * 9 + b) * 4)
                if br > body_rot_deg:
                    body_rot_deg = br

        w25 = min(n25, 375)
        chest_ac_rms = 0.0
        ah_rms = 0.0
        if w25 >= 25:
            i25_start = n25 - w25
            ch_sum = 0.0
            ah_sum = 0.0
            for i in range(i25_start, n25):
                c_off = i * 27 + 2 * 3
                cx = float(afCopy[c_off])
                cy = float(afCopy[c_off + 1])
                cz = float(afCopy[c_off + 2])
                ch_sum += cx * cx + cy * cy + cz * cz
                h_off = i * 3
                hx = float(ahfCopy[h_off])
                hy = float(ahfCopy[h_off + 1])
                hz = float(ahfCopy[h_off + 2])
                ah_sum += hx * hx + hy * hy + hz * hz
            chest_ac_rms = math.sqrt(ch_sum / w25)
            ah_rms = math.sqrt(ah_sum / w25)

        if hmd_disp < 0.03 and hmd_rot_deg < 2.0 and (chest_ac_rms >= 0.18 or body_rot_deg > 12.0):
            return True
        if w25 >= 25 and chest_ac_rms >= 0.25 and ah_rms < 0.04:
            return True
        return False

    @staticmethod
    def _quatAngleDegBetween(
        arr: Sequence[float] | np.ndarray,
        offA: int,
        offB: int,
    ) -> float:
        ax = float(arr[offA])
        ay = float(arr[offA + 1])
        az = float(arr[offA + 2])
        aw = float(arr[offA + 3])
        bx = float(arr[offB])
        by = float(arr[offB + 1])
        bz = float(arr[offB + 2])
        bw = float(arr[offB + 3])
        na = math.sqrt(ax * ax + ay * ay + az * az + aw * aw)
        nb = math.sqrt(bx * bx + by * by + bz * bz + bw * bw)
        if not (math.isfinite(na) and math.isfinite(nb)) or na <= 1e-8 or nb <= 1e-8:
            return 0.0
        dot = _clamp(abs((ax * bx + ay * by + az * bz + aw * bw) / (na * nb)), 0.0, 1.0)
        ang = 2.0 * math.acos(dot) * RAD_TO_DEG
        return ang if math.isfinite(ang) else 0.0

    def _estimateUprightFrom5Hz(
        self,
        qCopy: Sequence[float] | np.ndarray,
        vCopy: Sequence[float] | np.ndarray,
        tLen: int,
    ) -> float:
        up_count = 0
        for t in range(tLen):
            yh = float(vCopy[t * 21 + 1])
            r_ch_y = self._quatR11(qCopy, (t * 9 + 2) * 4)
            r_hip_y = self._quatR11(qCopy, (t * 9 + 0) * 4)
            r_lth_y = self._quatR11(qCopy, (t * 9 + 3) * 4)
            r_rth_y = self._quatR11(qCopy, (t * 9 + 4) * 4)
            r_lsh_y = self._quatR11(qCopy, (t * 9 + 5) * 4)
            r_rsh_y = self._quatR11(qCopy, (t * 9 + 6) * 4)
            if self._isUprightPosture(yh, r_ch_y, r_hip_y, r_lth_y, r_rth_y, r_lsh_y, r_rsh_y):
                up_count += 1
        return (up_count / float(tLen)) if tLen > 0 else 0.0

    @staticmethod
    def _quatR11(q: Sequence[float] | np.ndarray, off: int) -> float:
        x = float(q[off])
        y = float(q[off + 1])
        z = float(q[off + 2])
        w = float(q[off + 3])
        n2 = x * x + y * y + z * z + w * w
        inv = (1.0 / n2) if n2 > 1e-12 else 1.0
        return 1.0 - 2.0 * (x * x + z * z) * inv

    def _burstTrimmedMaskAndAcRms(
        self,
        n25: int,
        af: Sequence[float],
        up: Sequence[bool],
    ) -> float:
        n_up = 0
        ac_xz_sum = 0.0
        for i in range(n25):
            ax = float(af[i * 27 + 2 * 3 + 0])
            az = float(af[i * 27 + 2 * 3 + 2])
            a2 = ax * ax + az * az
            self._wsAcXz2[i] = a2
            if up[i]:
                n_up += 1
                ac_xz_sum += math.sqrt(a2)
        raw_ac_rms = (ac_xz_sum / n_up) if n_up > 0 else 0.0
        if raw_ac_rms <= 0.95 or n25 < 25:
            self._wsBurstUseMb = False
            return raw_ac_rms
        win = 25
        half = win >> 1
        mb_count = 0
        mb_ac_sum = 0.0
        for i in range(n25):
            lo = max(0, i - half)
            hi = min(n25 - 1, i + (win - 1 - half))
            s = 0.0
            for k in range(lo, hi + 1):
                s += self._wsAcXz2[k]
            ac1s = math.sqrt(max(0.0, s / win))
            ok = bool(up[i]) and ac1s <= 1.35
            self._wsMb[i] = ok
            if ok:
                mb_count += 1
                mb_ac_sum += math.sqrt(self._wsAcXz2[i])
        if mb_count >= 150:
            self._wsBurstUseMb = True
            return mb_ac_sum / mb_count
        self._wsBurstUseMb = False
        return raw_ac_rms

    def computeRawChestCoMYaw(
        self,
        n25: int,
        up: Sequence[bool],
        uch: Sequence[float],
    ) -> _ComAlignResult:
        if n25 < self.COM_MIN_FRAMES:
            return _ComAlignResult(False, 0.0, 0.0, 0.0)
        ch_hmd_bits = (1 << IMU_CHEST) | (1 << 9)
        u0 = float(uch[0])
        u1 = float(uch[1])
        u2 = float(uch[2])
        k = 0
        for i in range(n25):
            if (
                (not up[i])
                or (not self._wsComOk[i])
                or self._wsWh[i] > 180.0
                or (self._wsSlotMask[i] & ch_hmd_bits) != ch_hmd_bits
            ):
                continue
            a_off = i * 3
            k_off = i * 9
            self._wsApX[k] = self._wsAhCom[a_off + 0]
            self._wsApZ[k] = self._wsAhCom[a_off + 2]
            self._wsAcX[k] = (
                self._wsAComCh[a_off + 0]
                + self._wsKComCh[k_off + 0] * u0
                + self._wsKComCh[k_off + 1] * u1
                + self._wsKComCh[k_off + 2] * u2
            )
            self._wsAcZ[k] = (
                self._wsAComCh[a_off + 2]
                + self._wsKComCh[k_off + 6] * u0
                + self._wsKComCh[k_off + 7] * u1
                + self._wsKComCh[k_off + 8] * u2
            )
            k += 1
        if k < self.COM_MIN_FRAMES:
            return _ComAlignResult(False, 0.0, 0.0, 0.0)
        ah_sum = 0.0
        body_sum = 0.0
        for i in range(k):
            px = float(self._wsApX[i])
            pz = float(self._wsApZ[i])
            cx = float(self._wsAcX[i])
            cz = float(self._wsAcZ[i])
            ah_sum += px * px + pz * pz
            body_sum += cx * cx + cz * cz
        if math.sqrt(ah_sum / k) < self.COM_MIN_AH_RMS or math.sqrt(body_sum / k) < self.COM_MIN_BODY_RMS:
            return _ComAlignResult(False, 0.0, 0.0, 0.0)
        IkMath.huber2dYawAlignInto(
            self._wsApX,
            self._wsApZ,
            self._wsAcX,
            self._wsAcZ,
            k,
            self._wsActIdx,
            self._wsHubW,
            deltaHub=self.COM_DELTA_HUB,
            nIter=6,
            magThresh=self.COM_MAG_THRESH,
            outInfo2=self._wsHubOut2,
        )
        th = float(self._wsHubOut2[0])
        inf = float(self._wsHubOut2[1])
        ct = math.cos(th)
        st = math.sin(th)
        for m in range(k):
            bx = float(self._wsAcX[m])
            bz = float(self._wsAcZ[m])
            self._wsAcX[m] = ct * bx + st * bz
            self._wsAcZ[m] = -st * bx + ct * bz
        r = self._vec2dPearsonR(self._wsApX, self._wsApZ, self._wsAcX, self._wsAcZ, k)
        return _ComAlignResult(inf >= self.COM_CH_MIN_INFO and r >= self.COM_CH_MIN_R, th, inf, r)

    def computeRawEdgeYaws(
        self,
        n25: int,
        af: Sequence[float],
        kf: Sequence[float],
        ahf: Sequence[float],
        up: Sequence[bool],
        edgesU6: Sequence[Sequence[float]],
        uch: Sequence[float],
        dropWaist: bool = False,
        dropLeftArm: bool = False,
        dropRightArm: bool = False,
        wh: Optional[Sequence[float]] = None,
        fwd25: Optional[Sequence[float]] = None,
        slotMask25: Optional[Sequence[int]] = None,
    ) -> _RawEdgeYaws:
        up_arr = np.asarray(up[:n25], dtype=np.bool_)
        n_up = int(np.count_nonzero(up_arr))
        d_e = self._wsRawDE
        inf_e = self._wsRawInfE
        r_e = self._wsRawRE
        for i in range(self._totalEdges):
            d_e[i] = 0.0
            inf_e[i] = 0.0
            r_e[i] = 0.0
        if n_up < 25:
            return _RawEdgeYaws(d_e, inf_e, r_e, 0.0, 0.0)

        af_arr = np.asarray(af, dtype=np.float64)[: n25 * 27].reshape((n25, NUM_IMUS, 3))
        kf_arr = np.asarray(kf, dtype=np.float64)[: n25 * 81].reshape((n25, NUM_IMUS, 3, 3))
        sm_arr = np.asarray(slotMask25[:n25], dtype=np.int32) if slotMask25 is not None else None
        fwd_arr = (
            np.asarray(fwd25, dtype=np.float64)[: n25 * 4].reshape((n25, 2, 2))
            if fwd25 is not None
            else None
        )
        mag_thresh_sq = 0.25 * 0.25

        for ed in ALL_EDGES:
            if not self.isEdgeActiveForTopology(ed.index, dropWaist, dropLeftArm, dropRightArm):
                continue
            req_bits = (1 << ed.parent) | (1 << ed.child)
            if sm_arr is not None:
                mask = up_arr & ((sm_arr & req_bits) == req_bits)
            else:
                mask = up_arr
            idx = np.flatnonzero(mask)
            k = int(idx.size)
            if k < 25:
                d_e[ed.index] = 0.0
                inf_e[ed.index] = 0.0
                r_e[ed.index] = 0.0
                continue

            u6 = edgesU6[ed.index]
            u_p = np.array([float(u6[0]), float(u6[1]), float(u6[2])], dtype=np.float64)
            u_c = np.array([float(u6[3]), float(u6[4]), float(u6[5])], dtype=np.float64)
            ap = af_arr[idx, ed.parent] + kf_arr[idx, ed.parent] @ u_p  # (k, 3)
            ac = af_arr[idx, ed.child] + kf_arr[idx, ed.child] @ u_c  # (k, 3)

            px = ap[:, 0]
            py = ap[:, 1]
            pz = ap[:, 2]
            cx = ac[:, 0]
            cy = ac[:, 1]
            cz = ac[:, 2]

            IkMath.huber2dYawAlignInto(
                px,
                pz,
                cx,
                cz,
                k,
                self._wsActIdx,
                self._wsHubW,
                deltaHub=0.5,
                nIter=6,
                magThresh=0.25,
                outInfo2=self._wsHubOut2,
            )
            th = float(self._wsHubOut2[0])
            inf = float(self._wsHubOut2[1])
            d_e[ed.index] = th
            ct = math.cos(th)
            st = math.sin(th)

            rx = ct * cx + st * cz
            rz = -st * cx + ct * cz
            num = float(np.dot(px, rx) + np.dot(py, cy) + np.dot(pz, rz))
            np2 = float(np.dot(px, px) + np.dot(py, py) + np.dot(pz, pz))
            nc2 = float(np.dot(rx, rx) + np.dot(cy, cy) + np.dot(rz, rz))

            eff_inf = inf
            thigh_sub_idx = ed.parent - IMU_L_THIGH
            if (
                eff_inf > 0.0
                and fwd_arr is not None
                and (ed.index == 4 or ed.index == 5)
                and (thigh_sub_idx == 0 or thigh_sub_idx == 1)
            ):
                act = (px * px + pz * pz + cx * cx + cz * cz) > mag_thresh_sq
                if bool(np.any(act)):
                    px_a = px[act]
                    pz_a = pz[act]
                    rx_a = rx[act]
                    rz_a = rz[act]
                    ex = rx_a - px_a
                    ez = rz_a - pz_a
                    w_h = 1.0 / np.maximum(0.5, np.sqrt(ex * ex + ez * ez))
                    mx = 0.5 * (px_a + rx_a)
                    mz = 0.5 * (pz_a + rz_a)
                    fx = fwd_arr[idx[act], thigh_sub_idx, 0]
                    fz = fwd_arr[idx[act], thigh_sub_idx, 1]
                    b_fwd = mx * fx + mz * fz
                    b_lat = -mx * fz + mz * fx
                    s_fwd = float(np.dot(w_h, b_fwd * b_fwd))
                    s_lat = float(np.dot(w_h, b_lat * b_lat))
                else:
                    s_fwd = 0.0
                    s_lat = 0.0
                tr = s_fwd + s_lat
                if tr > 1e-12:
                    e_fwd = s_fwd / tr
                    t_fwd = _clamp((e_fwd - 0.10) / 0.16, 0.0, 1.0)
                    cond_fwd = t_fwd * t_fwd * (3.0 - 2.0 * t_fwd)
                else:
                    cond_fwd = 0.0
                eff_inf *= cond_fwd

            inf_e[ed.index] = eff_inf
            r_edge_val = num / (math.sqrt(np2) * math.sqrt(nc2) + 1e-12)
            r_e[ed.index] = r_edge_val if math.isfinite(r_edge_val) else 0.0

        # CHEST(2) -> HEAD
        ch_hmd_bits = (1 << IMU_CHEST) | (1 << 9)
        ch_mask = up_arr
        if wh is not None:
            wh_arr = np.asarray(wh[:n25], dtype=np.float64)
            ch_mask = ch_mask & (wh_arr <= 180.0)
        if sm_arr is not None:
            ch_mask = ch_mask & ((sm_arr & ch_hmd_bits) == ch_hmd_bits)
        idx_ch = np.flatnonzero(ch_mask)
        k_ch = int(idx_ch.size)
        if k_ch < 25:
            d_ch = 0.0
            inf_ch = 0.0
        else:
            u_ch = np.array([float(uch[0]), float(uch[1]), float(uch[2])], dtype=np.float64)
            ac_ch = af_arr[idx_ch, IMU_CHEST] + kf_arr[idx_ch, IMU_CHEST] @ u_ch
            ahf_arr = np.asarray(ahf, dtype=np.float64)[: n25 * 3].reshape((n25, 3))[idx_ch]
            IkMath.huber2dYawAlignInto(
                ahf_arr[:, 0],
                ahf_arr[:, 2],
                ac_ch[:, 0],
                ac_ch[:, 2],
                k_ch,
                self._wsActIdx,
                self._wsHubW,
                deltaHub=0.5,
                nIter=6,
                magThresh=0.25,
                outInfo2=self._wsHubOut2,
            )
            d_ch = float(self._wsHubOut2[0])
            inf_ch = float(self._wsHubOut2[1])
        return _RawEdgeYaws(d_e, inf_e, r_e, d_ch, inf_ch)

    # ------------------------------------------------------------------
    # MHE, BgRef fusion, conservation handoff, and test hooks (L4656-5358)
    # ------------------------------------------------------------------
    def _stepMhe(self, nowNs: int) -> None:
        if self._lastMheNs == 0:
            self._lastMheNs = nowNs
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
            return
        d = (nowNs - self._lastMheNs) * 1e-9
        self._lastMheNs = nowNs
        self.stepMheDt(_clamp(d, 0.0, 0.25))

    def setAppliedYawDegForTest(self, deg9: Sequence[float]) -> None:
        with self._applyStateLock:
            n = min(NUM_IMUS, len(deg9))
            for i in range(n):
                v = float(deg9[i])
                if math.isfinite(v):
                    self._onlineAppliedYawDeg[i] = v
                    self._bgDeltaDeg[i] = 0.0
                    self._appliedYawDeg[i] = v
                    self._appliedYawRad[i] = v * DEG_TO_RAD
                    self._combinedTargetYawDeg[i] = v

    def computeCombinedTargetLocked(self, i: int, tgtOnI: float) -> float:
        _isfinite = math.isfinite
        on_raw = self._onlineAppliedYawDeg[i]
        on_i = on_raw if _isfinite(on_raw) else 0.0
        bg_raw = self._bgDeltaDeg[i]
        bg_i = bg_raw if _isfinite(bg_raw) else 0.0
        bg_tgt_i = self._bgDeltaTargetDeg[i]
        bg_active_for_slot = (
            self._bgFusionActive
            and self._hasBgTarget
            and self._bgAnchored[i]
            and (i >= 7 or not self.liveControl.postSitBurst[i])
            and _isfinite(bg_tgt_i)
        )
        if bg_active_for_slot:
            v = on_i + bg_tgt_i
            comb = (((v + 180.0) % 360.0) - 180.0) if _isfinite(v) else 0.0
        elif i >= 7 and self._armCtrlAnchored[i - 7]:
            comb = bg_i
        else:
            v_d = tgtOnI - on_i
            delta_on = (((v_d + 180.0) % 360.0) - 180.0) if _isfinite(v_d) else 0.0
            if bg_i != 0.0 and delta_on * bg_i > 0.0:
                handoff = (delta_on if delta_on < bg_i else bg_i) if delta_on > 0.0 else (delta_on if delta_on > bg_i else bg_i)
                v_r = bg_i - handoff
                bg_rem = (((v_r + 180.0) % 360.0) - 180.0) if _isfinite(v_r) else 0.0
            else:
                bg_rem = bg_i
            v_c = tgtOnI + bg_rem
            comb = (((v_c + 180.0) % 360.0) - 180.0) if _isfinite(v_c) else 0.0
        if not _isfinite(comb):
            return bg_i if (i >= 7 and self._armCtrlAnchored[i - 7]) else tgtOnI
        if i < 7 and (bg_active_for_slot or abs(bg_i) > 1e-6):
            cur_raw = self._appliedYawDeg[i]
            cur_app = cur_raw if _isfinite(cur_raw) else 0.0
            if abs(cur_app) > 1.5 and abs(comb) < 0.15:
                comb = 0.15 if cur_app >= 0.0 else -0.15
        return comb

    def getCombinedTargetYawDegCopy(self) -> list[float]:
        _isfinite = math.isfinite
        with self._applyStateLock:
            ctrl = self.liveControl
            tgt_on_arr = ctrl.targetSafeDeg
            burst_arr = ctrl.postSitBurst
            on_arr = self._onlineAppliedYawDeg
            bg_arr = self._bgDeltaDeg
            bg_tgt_arr = self._bgDeltaTargetDeg
            bg_anc = self._bgAnchored
            arm_anc = self._armCtrlAnchored
            app_deg = self._appliedYawDeg
            bg_active_global = self._bgFusionActive and self._hasBgTarget
            out = [0.0] * NUM_IMUS
            for i in range(NUM_IMUS):
                tgt_r = tgt_on_arr[i]
                tgt_on_i = tgt_r if _isfinite(tgt_r) else 0.0
                on_r = on_arr[i]
                on_i = on_r if _isfinite(on_r) else 0.0
                bg_r = bg_arr[i]
                bg_i = bg_r if _isfinite(bg_r) else 0.0
                bg_t_i = bg_tgt_arr[i]
                bg_slot = (
                    bg_active_global
                    and bg_anc[i]
                    and (i >= 7 or not burst_arr[i])
                    and _isfinite(bg_t_i)
                )
                if bg_slot:
                    vc = on_i + bg_t_i
                    comb = (((vc + 180.0) % 360.0) - 180.0) if _isfinite(vc) else 0.0
                elif i >= 7 and arm_anc[i - 7]:
                    comb = bg_i
                else:
                    vd = tgt_on_i - on_i
                    delta_on = (((vd + 180.0) % 360.0) - 180.0) if _isfinite(vd) else 0.0
                    if bg_i != 0.0 and delta_on * bg_i > 0.0:
                        handoff = (
                            (delta_on if delta_on < bg_i else bg_i)
                            if delta_on > 0.0
                            else (delta_on if delta_on > bg_i else bg_i)
                        )
                        vr = bg_i - handoff
                        bg_rem = (((vr + 180.0) % 360.0) - 180.0) if _isfinite(vr) else 0.0
                    else:
                        bg_rem = bg_i
                    vc = tgt_on_i + bg_rem
                    comb = (((vc + 180.0) % 360.0) - 180.0) if _isfinite(vc) else 0.0
                if not _isfinite(comb):
                    comb = bg_i if (i >= 7 and arm_anc[i - 7]) else tgt_on_i
                elif i < 7 and (bg_slot or abs(bg_i) > 1e-6):
                    cur_r = app_deg[i]
                    cur_app = cur_r if _isfinite(cur_r) else 0.0
                    if abs(cur_app) > 1.5 and abs(comb) < 0.15:
                        comb = 0.15 if cur_app >= 0.0 else -0.15
                out[i] = comb
            return out

    def getBgDeltaDegCopyForTest(self) -> list[float]:
        with self._applyStateLock:
            return list(self._bgDeltaDeg)

    def getOnlineAppliedYawDegCopyForTest(self) -> list[float]:
        with self._applyStateLock:
            return list(self._onlineAppliedYawDeg)

    def isArmCtrlAnchoredForTest(self, side: int) -> bool:
        with self._applyStateLock:
            return bool(self._armCtrlAnchored[side])

    def setCouplingForBgTest(
        self,
        svfBandOk: bool,
        pausedPosture: bool,
        svfNodeInfo9: Optional[Sequence[float]] = None,
        uprightFrac: Optional[float] = None,
        seated: bool = False,
        hmdOffHead: bool = False,
        sidewaysGaze: bool = False,
        liveSidewaysGaze: Optional[bool] = None,
    ) -> None:
        up_f = (0.0 if pausedPosture else 1.0) if uprightFrac is None else float(uprightFrac)
        live_gaze = sidewaysGaze if liveSidewaysGaze is None else bool(liveSidewaysGaze)
        with self._ringLock:
            self._lastSvfBandOk = svfBandOk
            self._lastUprightFrac = up_f
            self._recentPostureHold = pausedPosture
            self._liveUprightNow = not pausedPosture
            self._bgFusionActive = False
            self._liveSidewaysGazeActive = live_gaze
            self._liveSidewaysGazeHoldS = self.BG_GAZE_HOLD_S if live_gaze else 0.0
            self._bgSidewaysGazeActive = live_gaze
            self._bgSidewaysGazeHoldS = self.BG_GAZE_HOLD_S if live_gaze else 0.0
            self._lastHmdYawDeg = math.nan
            self._lastChRawYawDeg = math.nan
            self._wasInSeatedMode = seated
            self._lastHmdOffHead = hmdOffHead
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
            sni = [
                float(svfNodeInfo9[idx]) if (svfNodeInfo9 is not None and idx < len(svfNodeInfo9)) else 0.0
                for idx in range(NUM_IMUS)
            ]
            slot = self._couplingSlots[self._couplingWriteIdx]
            self._couplingWriteIdx = 1 - self._couplingWriteIdx
            slot.svfObsDeg[:] = [0.0] * NUM_IMUS
            slot.svfNodeInfo[:] = sni
            slot.svfTestNodeInfo[:] = sni
            slot.svfBandOk = svfBandOk
            slot.calLocked = True
            slot.pausedPosture = pausedPosture
            slot.sidewaysGaze = sidewaysGaze
            self.liveCoupling = slot

    def setTargetSafeDegForTest(self, deg9: Sequence[float]) -> None:
        with self._ringLock:
            for i in range(min(NUM_IMUS, len(deg9))):
                self._targetSafeDeg[i] = float(deg9[i])
            self._publishControlLocked(self.liveControl.postSitBurst)

    def setPostSitBurstForTest(self, burst9: Sequence[bool]) -> None:
        with self._ringLock:
            copy = [bool(burst9[idx]) if idx < len(burst9) else False for idx in range(NUM_IMUS)]
            self._publishControlLocked(copy)

    def stepMheDtForTest(self, dtS: float) -> None:
        self.stepMheDt(dtS)

    def getCalEdgeInfoForTest(self) -> list[float]:
        with self._ringLock:
            return list(self._calEdgeInfo)

    def getCalEdgeLockedForTest(self) -> list[bool]:
        with self._ringLock:
            return list(self._calEdgeLocked)

    def isCalChLockedForTest(self) -> bool:
        with self._ringLock:
            return self._calChLocked

    def getCalChYawForTest(self) -> float:
        with self._ringLock:
            return self._calChYaw

    def getRing5CountForTest(self) -> int:
        with self._ringLock:
            return self._ring5Count

    def getTargetSafeDegForTest(self) -> list[float]:
        return list(self.liveControl.targetSafeDeg)

    def getMonotonicClockSForTest(self) -> float:
        with self._ringLock:
            return self._monotonic5HzTicks * self.SAMPLE_DT_5

    def getLastSvfVetoClockSForTest(self) -> list[float]:
        with self._ringLock:
            return list(self._lastSvfVetoClockS)

    def setLastSvfVetoClockSForTest(self, idx: int, clockS: float) -> None:
        with self._ringLock:
            self._lastSvfVetoClockS[idx] = float(clockS)

    def getTimeSinceUprightForTest(self) -> float:
        with self._ringLock:
            now_s = self._monotonic5HzTicks * self.SAMPLE_DT_5
            return max(0.0, now_s - self._standSeenClockS) if not math.isnan(self._standSeenClockS) else 999.0

    def _recomputeCombinedAppliedLocked(self) -> None:
        _isfinite = math.isfinite
        ctrl = self.liveControl
        tgt_on_arr = ctrl.targetSafeDeg
        burst_arr = ctrl.postSitBurst
        opt_mask = self.optical6DofMask
        left_arm_ok = self.hasLeftArm
        right_arm_ok = self.hasRightArm
        on_arr = self._onlineAppliedYawDeg
        step_arr = self._lastOnlineStepDeg
        bg_arr = self._bgDeltaDeg
        bg_tgt_arr = self._bgDeltaTargetDeg
        bg_anc = self._bgAnchored
        arm_anc = self._armCtrlAnchored
        app_deg = self._appliedYawDeg
        app_rad = self._appliedYawRad
        comb_tgt = self._combinedTargetYawDeg
        bg_active_global = self._bgFusionActive and self._hasBgTarget
        for i in range(NUM_IMUS):
            if (
                ((opt_mask & (1 << i)) != 0)
                or (i == IMU_L_UA and (not left_arm_ok))
                or (i == IMU_R_UA and (not right_arm_ok))
            ):
                on_arr[i] = 0.0
                step_arr[i] = 0.0
                bg_arr[i] = 0.0
                bg_tgt_arr[i] = 0.0
                bg_anc[i] = False
                if i >= 7:
                    arm_anc[i - 7] = False
                app_deg[i] = 0.0
                app_rad[i] = 0.0
                comb_tgt[i] = 0.0
                continue
            on_r = on_arr[i]
            on_i = on_r if _isfinite(on_r) else 0.0
            bg_r = bg_arr[i]
            bg_i = bg_r if _isfinite(bg_r) else 0.0
            v_sum = on_i + bg_i
            safe = (((v_sum + 180.0) % 360.0) - 180.0) if _isfinite(v_sum) else 0.0
            app_deg[i] = safe
            app_rad[i] = safe * DEG_TO_RAD
            tgt_r = tgt_on_arr[i]
            tgt_on_i = tgt_r if _isfinite(tgt_r) else 0.0
            bg_t_i = bg_tgt_arr[i]
            bg_slot = (
                bg_active_global
                and bg_anc[i]
                and (i >= 7 or not burst_arr[i])
                and _isfinite(bg_t_i)
            )
            if bg_slot:
                vc = on_i + bg_t_i
                comb = (((vc + 180.0) % 360.0) - 180.0) if _isfinite(vc) else 0.0
            elif i >= 7 and arm_anc[i - 7]:
                comb = bg_i
            else:
                vd = tgt_on_i - on_i
                delta_on = (((vd + 180.0) % 360.0) - 180.0) if _isfinite(vd) else 0.0
                if bg_i != 0.0 and delta_on * bg_i > 0.0:
                    handoff = (delta_on if delta_on < bg_i else bg_i) if delta_on > 0.0 else (delta_on if delta_on > bg_i else bg_i)
                    vr = bg_i - handoff
                    bg_rem = (((vr + 180.0) % 360.0) - 180.0) if _isfinite(vr) else 0.0
                else:
                    bg_rem = bg_i
                vc = tgt_on_i + bg_rem
                comb = (((vc + 180.0) % 360.0) - 180.0) if _isfinite(vc) else 0.0
            if not _isfinite(comb):
                comb = bg_i if (i >= 7 and arm_anc[i - 7]) else tgt_on_i
            elif i < 7 and (bg_slot or abs(bg_i) > 1e-6):
                if abs(safe) > 1.5 and abs(comb) < 0.15:
                    comb = 0.15 if safe >= 0.0 else -0.15
            comb_tgt[i] = comb

    def clearBackgroundDelta(self) -> None:
        with self._applyStateLock:
            for i in range(NUM_IMUS):
                self._bgDeltaDeg[i] = 0.0
                self._bgDeltaTargetDeg[i] = 0.0
                self._bgAnchored[i] = False
                self._lastOnlineStepDeg[i] = 0.0
            self._armCtrlAnchored[0] = False
            self._armCtrlAnchored[1] = False
            self._hasBgTarget = False
            self._bgFusionActive = False
            self._lastBgBodyAllowed = False
            self._lastBgArmCtrlMask = 0
            self._bgSidewaysGazeActive = False
            self._bgSidewaysGazeHoldS = 0.0
            self._lastBgSolvedSeq = -1
            self._bgFuseAccumDtS = 0.0
            self._recomputeCombinedAppliedLocked()

    def _deactivateBgFusionOnHold(self) -> None:
        self._lastBgBodyAllowed = False
        self._lastBgArmCtrlMask = 0
        if self._bgFusionActive:
            self._bgFusionActive = False
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
                self._recomputeCombinedAppliedLocked()
        else:
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0

    def stepBackgroundHeadingFusion(
        self,
        bgRes: Any,
        nowSec: float,
        dtS: float,
        expectedRc: Optional[int] = None,
    ) -> bool:
        """Precision-weighted 9x9 live fusion of BackgroundReferenceEstimator output into bgDeltaDeg."""
        exp_rc = self.currentRc if expectedRc is None else int(expectedRc)
        if (
            bgRes is None
            or (not bgRes.valid)
            or (not math.isfinite(nowSec))
            or (not math.isfinite(dtS))
            or dtS <= 0.0
        ):
            self._deactivateBgFusionOnHold()
            return False
        if bgRes.rc != self.currentRc or bgRes.rc != exp_rc:
            self._deactivateBgFusionOnHold()
            return False

        dt_clamped = _clamp(dtS, 0.0, 0.25)
        psi_bg = bgRes.psiBgDeg
        obs_state = bgRes.obsState
        sigma_bg = bgRes.sigmaBgDeg
        min_eig_bg = bgRes.minEigBg
        ls_raw = bgRes.lsPub9x9
        ls_pub = (
            np.asarray(ls_raw, dtype=np.float64).ravel()
            if (isinstance(ls_raw, np.ndarray) and ls_raw.ndim != 1)
            or (not isinstance(ls_raw, np.ndarray) and len(ls_raw) == NUM_IMUS)
            else ls_raw
        )

        psi_ch = float(psi_bg[IMU_CHEST])
        has_bg_chest_obs = (
            int(obs_state[IMU_CHEST]) > OBS_UNOBSERVABLE
            and math.isfinite(psi_ch)
            and math.isfinite(self._lastHmdYawDeg)
            and math.isfinite(self._lastChRawYawDeg)
        )
        if has_bg_chest_obs:
            bg_gaze_now = abs(_wrap_deg(self._lastHmdYawDeg - (self._lastChRawYawDeg + psi_ch))) > self.BG_GAZE_THRESH_DEG
        else:
            bg_gaze_now = self._liveSidewaysGazeActive
        if bg_gaze_now:
            self._bgSidewaysGazeHoldS = self.BG_GAZE_HOLD_S
            self._bgSidewaysGazeActive = True
        else:
            self._bgSidewaysGazeHoldS = max(0.0, self._bgSidewaysGazeHoldS - dt_clamped)
            self._bgSidewaysGazeActive = self._bgSidewaysGazeHoldS > 0.0

        coup = self.liveCoupling
        hold_gate = (
            (not self.isApplyingLive())
            or self.pausedForTracking
            or self.pausedForCalibration
            or self._wasInSeatedMode
            or self.hmdStabilizing
            or self._lastHmdOffHead
            or (not self._liveUprightNow)
            or (self._bodyNonUprightAccumS > 0.0)
            or self._recentPostureHold
            or coup.pausedPosture
            or self._bgSidewaysGazeActive
            or (not coup.svfBandOk)
            or (not self._lastSvfBandOk)
            or (self._lastUprightFrac < self.UPRIGHT_FRAC_MIN)
        )
        body_allowed = not hold_gate

        cur_ch_app = self._appliedYawDeg[IMU_CHEST]
        sig_ch = float(sigma_bg[IMU_CHEST])
        chest_ready = (
            int(obs_state[IMU_CHEST]) != OBS_UNOBSERVABLE
            and math.isfinite(psi_ch)
            and math.isfinite(sig_ch)
            and sig_ch <= 15.0
            and abs(_wrap_deg(psi_ch - cur_ch_app)) <= 35.0
        )
        arm_ctrl_global_ok = (
            self.isApplyingLive()
            and (not self.pausedForTracking)
            and (not self.pausedForCalibration)
            and (not self._wasInSeatedMode)
            and (not self.hmdStabilizing)
            and (not self._lastHmdOffHead)
            and self._liveUprightNow
            and (self._bodyNonUprightAccumS == 0.0)
            and (not self._recentPostureHold)
            and (not coup.pausedPosture)
            and chest_ready
        )
        l_arm_diag = float(ls_pub[IMU_L_UA * NUM_IMUS + IMU_L_UA])
        r_arm_diag = float(ls_pub[IMU_R_UA * NUM_IMUS + IMU_R_UA])
        arm_mask_in = int(bgRes.armCtrlActiveMask)
        arm_ctrl_l_now = (
            arm_ctrl_global_ok
            and self.hasLeftArm
            and ((arm_mask_in & 1) != 0)
            and math.isfinite(float(psi_bg[IMU_L_UA]))
            and math.isfinite(l_arm_diag)
            and l_arm_diag > 1e-6
        )
        arm_ctrl_r_now = (
            arm_ctrl_global_ok
            and self.hasRightArm
            and ((arm_mask_in & 2) != 0)
            and math.isfinite(float(psi_bg[IMU_R_UA]))
            and math.isfinite(r_arm_diag)
            and r_arm_diag > 1e-6
        )
        arm_ctrl_mask_now = (1 if arm_ctrl_l_now else 0) | (2 if arm_ctrl_r_now else 0)

        if (not body_allowed) and arm_ctrl_mask_now == 0:
            self._deactivateBgFusionOnHold()
            return False

        self._bgFuseAccumDtS += dt_clamped
        need_resolve = (
            (not self._hasBgTarget)
            or (bgRes.solveSeq != self._lastBgSolvedSeq)
            or (self._bgFuseAccumDtS >= self.BG_SOLVE_INTERVAL_S)
            or (body_allowed != self._lastBgBodyAllowed)
            or (arm_ctrl_mask_now != self._lastBgArmCtrlMask)
        )
        if need_resolve:
            self._bgFuseAccumDtS = 0.0
            any_strap_eig = False
            if body_allowed:
                for e in range(TOTAL_EDGE_SLOTS):
                    me = float(min_eig_bg[e])
                    if math.isfinite(me) and me > 1e-6:
                        any_strap_eig = True
                        break
            e0_eig = float(min_eig_bg[0]) if math.isfinite(float(min_eig_bg[0])) else 0.0
            e1_eig = float(min_eig_bg[1]) if math.isfinite(float(min_eig_bg[1])) else 0.0
            e8_raw = float(min_eig_bg[EDGE_HIP_CHEST_DIRECT])
            e8_eig = e8_raw if math.isfinite(e8_raw) else 0.0
            torso_eig_max = max(e0_eig, e1_eig, e8_eig)
            opt_mask = self.optical6DofMask
            any_anchored = False
            for k in range(NUM_IMUS):
                if (opt_mask & (1 << k)) != 0:
                    ok = False
                elif k < 7:
                    if not body_allowed:
                        ok = False
                    else:
                        active_slot = self.hasWaist if k == IMU_WAIST else True
                        if not any_strap_eig:
                            strap_ready = True
                        else:
                            min_eig_req = GREEN_MIN_EIG_BG
                            if k in (IMU_HIP, IMU_WAIST, IMU_CHEST):
                                strap_ready = torso_eig_max >= min_eig_req
                            elif k == IMU_L_THIGH:
                                m2 = float(min_eig_bg[2])
                                strap_ready = math.isfinite(m2) and m2 >= min_eig_req
                            elif k == IMU_R_THIGH:
                                m3 = float(min_eig_bg[3])
                                strap_ready = math.isfinite(m3) and m3 >= min_eig_req
                            elif k == IMU_L_SHIN:
                                m2 = float(min_eig_bg[2])
                                m4 = float(min_eig_bg[4])
                                strap_ready = (
                                    math.isfinite(m2)
                                    and m2 >= min_eig_req
                                    and math.isfinite(m4)
                                    and m4 >= min_eig_req
                                )
                            elif k == IMU_R_SHIN:
                                m3 = float(min_eig_bg[3])
                                m5 = float(min_eig_bg[5])
                                strap_ready = (
                                    math.isfinite(m3)
                                    and m3 >= min_eig_req
                                    and math.isfinite(m5)
                                    and m5 >= min_eig_req
                                )
                            else:
                                strap_ready = False
                        sig = float(sigma_bg[k])
                        psi = float(psi_bg[k])
                        obs_k = int(obs_state[k])
                        obs_ok = (obs_k == OBS_OBSERVED) or (
                            obs_k == OBS_BRIDGED and math.isfinite(sig) and sig <= 12.0
                        )
                        ok = active_slot and strap_ready and math.isfinite(psi) and obs_ok
                elif k == IMU_L_UA:
                    ok = arm_ctrl_l_now
                else:
                    ok = arm_ctrl_r_now
                self._bgAnchored[k] = ok
                if ok:
                    any_anchored = True
            if not any_anchored:
                self._hasBgTarget = False
                self._lastBgSolvedSeq = int(bgRes.solveSeq)
                self._deactivateBgFusionOnHold()
                return False

            for k in range(NUM_IMUS):
                if k >= 7:
                    self._bgLiveDiag[k] = 0.0 if self._bgAnchored[k] else self.BG_L_FLOOR
                else:
                    sni = max(0.0, coup.svfNodeInfo[k]) if math.isfinite(coup.svfNodeInfo[k]) else 0.0
                    l_raw = self.BG_L_FLOOR + self.BG_C_SNI * sni
                    self._bgLiveDiag[k] = (self.BG_L_CAP * l_raw) / (self.BG_L_CAP + l_raw)

            for i in range(NUM_IMUS):
                i_off = i * NUM_IMUS
                if not self._bgAnchored[i]:
                    for j in range(NUM_IMUS):
                        self._bgLsMasked[i_off + j] = 0.0
                else:
                    for j in range(NUM_IMUS):
                        if (not self._bgAnchored[j]) or ((i >= 7 or j >= 7) and i != j):
                            self._bgLsMasked[i_off + j] = 0.0
                        else:
                            v1 = float(ls_pub[i_off + j])
                            v2 = float(ls_pub[j * NUM_IMUS + i])
                            self._bgLsMasked[i_off + j] = (
                                0.5 * (v1 + v2) if (math.isfinite(v1) and math.isfinite(v2)) else 0.0
                            )

            t_pub = float(bgRes.tPubSec)
            dt_stale = max(0.0, nowSec - t_pub) if math.isfinite(t_pub) else 0.0
            if dt_stale <= 1e-9:
                self._bgLbgProp[:] = self._bgLsMasked
            else:
                qdt = self.BG_Q_PROP_VAR_PER_S * dt_stale
                self._bgVecQDiag.fill(qdt)
                woodburyInfoPredict9x9(
                    lPost81=self._bgLsMasked,
                    qDiag9=self._bgVecQDiag,
                    outLPred81=self._bgLbgProp,
                    workM81=self._bgMatA,
                    workLm81=self._bgMatB,
                    workY81=self._bgMatC,
                )
            for i in range(NUM_IMUS):
                i_off = i * NUM_IMUS
                if not self._bgAnchored[i]:
                    for j in range(NUM_IMUS):
                        self._bgLbgProp[i_off + j] = 0.0
                else:
                    for j in range(NUM_IMUS):
                        if (not self._bgAnchored[j]) or ((i >= 7 or j >= 7) and i != j):
                            self._bgLbgProp[i_off + j] = 0.0

            # Guard SPD Cholesky when bgLiveDiag[7..8] = 0.0 against degenerate propagated arm precision
            for k in range(7, NUM_IMUS):
                if self._bgAnchored[k]:
                    d_prop = float(self._bgLbgProp[k * NUM_IMUS + k])
                    if (not math.isfinite(d_prop)) or d_prop <= 1e-9:
                        self._bgAnchored[k] = False
                        self._bgLiveDiag[k] = self.BG_L_FLOOR
                        self._bgLbgProp[k * NUM_IMUS + k] = 0.0

            # Bumpless conservation handoff for controller-anchored arms BEFORE reading bgOnlineSnap
            with self._applyStateLock:
                for side in range(2):
                    k = 7 + side
                    if self._bgAnchored[k]:
                        self._armCtrlAnchored[side] = True
                        on_k = (
                            self._onlineAppliedYawDeg[k]
                            if math.isfinite(self._onlineAppliedYawDeg[k])
                            else 0.0
                        )
                        if on_k != 0.0:
                            cur_bg = self._bgDeltaDeg[k] if math.isfinite(self._bgDeltaDeg[k]) else 0.0
                            self._bgDeltaDeg[k] = _wrap_deg(cur_bg + on_k)
                            if math.isfinite(self._bgDeltaTargetDeg[k]):
                                self._bgDeltaTargetDeg[k] = _wrap_deg(self._bgDeltaTargetDeg[k] + on_k)
                            self._onlineAppliedYawDeg[k] = 0.0
                            self._lastOnlineStepDeg[k] = 0.0
                self._bgOnlineSnap[:] = self._onlineAppliedYawDeg

            for k in range(NUM_IMUS):
                if self._bgAnchored[k]:
                    on_k = self._bgOnlineSnap[k] if math.isfinite(self._bgOnlineSnap[k]) else 0.0
                    self._bgVecRes[k] = _wrap_rad((float(psi_bg[k]) - on_k) * DEG_TO_RAD)
                else:
                    self._bgVecRes[k] = 0.0

            for i in range(NUM_IMUS):
                i_off = i * NUM_IMUS
                rhs_sum = 0.0
                for j in range(NUM_IMUS):
                    lij = 0.5 * (float(self._bgLbgProp[i_off + j]) + float(self._bgLbgProp[j * NUM_IMUS + i]))
                    self._bgFuseMat[i_off + j] = lij + (float(self._bgLiveDiag[i]) if i == j else 0.0)
                    rhs_sum += lij * float(self._bgVecRes[j])
                self._bgVecRhs[i] = rhs_sum

            # Kotlin IkMath.solveSpdCholeskyInPlace -> scipy.linalg.cholesky / cho_solve
            if not IkMath.solveSpdCholeskyInPlace(
                NUM_IMUS, self._bgFuseMat, self._bgVecRhs, self._bgVecSol, self._bgMatA
            ):
                self._deactivateBgFusionOnHold()
                return False

            with self._applyStateLock:
                for k in range(NUM_IMUS):
                    sol_k = float(self._bgVecSol[k])
                    if self._bgAnchored[k] and math.isfinite(sol_k):
                        raw_bg_delta_tgt = _wrap_deg(sol_k * RAD_TO_DEG)
                        on_k = self._bgOnlineSnap[k] if math.isfinite(self._bgOnlineSnap[k]) else 0.0
                        cur_app = self._appliedYawDeg[k] if math.isfinite(self._appliedYawDeg[k]) else 0.0
                        fused_tgt = _wrap_deg(on_k + raw_bg_delta_tgt)
                        if k < 7 and abs(cur_app) > 1.5 and abs(fused_tgt) < 0.15:
                            sig_k = float(sigma_bg[k])
                            if (
                                int(obs_state[k]) != OBS_OBSERVED
                                or (not math.isfinite(sig_k))
                                or sig_k > 4.0
                            ):
                                cur_bg = self._bgDeltaDeg[k] if math.isfinite(self._bgDeltaDeg[k]) else 0.0
                                self._bgDeltaTargetDeg[k] = cur_bg
                            else:
                                clamped_fused = 0.15 if cur_app >= 0.0 else -0.15
                                self._bgDeltaTargetDeg[k] = _wrap_deg(clamped_fused - on_k)
                        else:
                            self._bgDeltaTargetDeg[k] = raw_bg_delta_tgt
                self._hasBgTarget = True
                self._lastBgSolvedSeq = int(bgRes.solveSeq)
                self._lastBgBodyAllowed = body_allowed
                self._lastBgArmCtrlMask = arm_ctrl_mask_now

        if not self._hasBgTarget:
            self._deactivateBgFusionOnHold()
            return False

        alpha = 1.0 - math.exp(-dt_clamped / self.BG_TAU_BLEND_S)
        lim = self.BG_SLEW_MAX_DEG_S * dt_clamped
        burst_arr = self.liveControl.postSitBurst
        with self._applyStateLock:
            for k in range(NUM_IMUS):
                on_step = self._lastOnlineStepDeg[k]
                self._lastOnlineStepDeg[k] = 0.0
                if (not self._bgAnchored[k]) or (k < 7 and burst_arr[k]):
                    continue
                cur = self._bgDeltaDeg[k] if math.isfinite(self._bgDeltaDeg[k]) else 0.0
                tgt = self._bgDeltaTargetDeg[k]
                if not math.isfinite(tgt):
                    continue
                err = _wrap_deg(tgt - cur)
                raw_bg_step = _clamp(err * alpha, -lim, lim)
                net_lim = self.MAX_SLEW_DEG_PER_S * dt_clamped
                safe_on_step = on_step if math.isfinite(on_step) else 0.0
                lo = min(0.0, -net_lim - safe_on_step)
                hi = max(0.0, net_lim - safe_on_step)
                bg_step = _clamp(raw_bg_step, lo, hi)
                nxt = _wrap_deg(cur + bg_step)
                if math.isfinite(nxt):
                    self._bgDeltaDeg[k] = nxt
            if not self.hasWaist:
                self._bgDeltaDeg[IMU_WAIST] = self._bgDeltaDeg[IMU_HIP]
            if not self.hasLeftArm:
                self._bgDeltaDeg[IMU_L_UA] = 0.0
                self._bgDeltaTargetDeg[IMU_L_UA] = 0.0
                self._bgAnchored[IMU_L_UA] = False
                self._armCtrlAnchored[0] = False
            if not self.hasRightArm:
                self._bgDeltaDeg[IMU_R_UA] = 0.0
                self._bgDeltaTargetDeg[IMU_R_UA] = 0.0
                self._bgAnchored[IMU_R_UA] = False
                self._armCtrlAnchored[1] = False
            self._bgFusionActive = True
            self._recomputeCombinedAppliedLocked()
        return True

    def stepMheDt(self, dtS: float) -> None:
        if (
            self.pausedForTracking
            or (self._wasInSeatedMode and self.seatedDriftEnabled)
            or self._bodyNonUprightAccumS >= self.NON_UPRIGHT_MHE_FREEZE_S
        ):
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
            return
        if not self.isApplyingLive():
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._onlineAppliedYawDeg[i] = 0.0
                    self._bgDeltaDeg[i] = 0.0
                    self._bgDeltaTargetDeg[i] = 0.0
                    self._bgAnchored[i] = False
                    self._lastOnlineStepDeg[i] = 0.0
                    self._appliedYawDeg[i] = 0.0
                    self._appliedYawRad[i] = 0.0
                    self._combinedTargetYawDeg[i] = 0.0
                self._armCtrlAnchored[0] = False
                self._armCtrlAnchored[1] = False
                self._hasBgTarget = False
                self._bgFusionActive = False
                self._lastBgBodyAllowed = False
                self._lastBgArmCtrlMask = 0
            return
        if (not math.isfinite(dtS)) or dtS <= 0.0:
            with self._applyStateLock:
                for i in range(NUM_IMUS):
                    self._lastOnlineStepDeg[i] = 0.0
            return

        ctrl = self.liveControl
        tgt = ctrl.targetSafeDeg
        burst = ctrl.postSitBurst
        _isfinite = math.isfinite
        on_arr = self._onlineAppliedYawDeg
        step_arr = self._lastOnlineStepDeg
        bg_arr = self._bgDeltaDeg
        bg_tgt_arr = self._bgDeltaTargetDeg
        arm_anc = self._armCtrlAnchored
        live_gaze = self._liveSidewaysGazeActive
        burst_slew = self.POST_SIT_BURST_SLEW_DEG_PER_S
        max_slew = self.MAX_SLEW_DEG_PER_S
        mhe_gain_dt = self.MHE_GAIN * dtS
        with self._applyStateLock:
            for i in range(NUM_IMUS):
                if i >= 7 and arm_anc[i - 7]:
                    on_r = on_arr[i]
                    on_i = on_r if _isfinite(on_r) else 0.0
                    if on_i != 0.0:
                        bg_r = bg_arr[i]
                        cur_bg = bg_r if _isfinite(bg_r) else 0.0
                        v = cur_bg + on_i
                        bg_arr[i] = (((v + 180.0) % 360.0) - 180.0) if _isfinite(v) else 0.0
                        bgt = bg_tgt_arr[i]
                        if _isfinite(bgt):
                            vt = bgt + on_i
                            bg_tgt_arr[i] = (((vt + 180.0) % 360.0) - 180.0) if _isfinite(vt) else 0.0
                        on_arr[i] = 0.0
                    step_arr[i] = 0.0
                    continue
                cur = on_arr[i]
                cur_safe = cur if _isfinite(cur) else 0.0
                tgt_i = tgt[i]
                if not _isfinite(tgt_i):
                    on_arr[i] = cur_safe
                    step_arr[i] = 0.0
                    continue
                vd = tgt_i - cur_safe
                diff = (((vd + 180.0) % 360.0) - 180.0) if _isfinite(vd) else 0.0
                if (
                    burst[i]
                    and (not live_gaze)
                    and abs(diff) >= 6.0
                    and abs(tgt_i) >= 12.0
                ):
                    max_step = burst_slew * dtS
                else:
                    max_step = max_slew * dtS
                raw_step = mhe_gain_dt * diff
                if raw_step < -max_step:
                    step = -max_step
                elif raw_step > max_step:
                    step = max_step
                else:
                    step = raw_step
                vn = cur_safe + step
                nxt = (((vn + 180.0) % 360.0) - 180.0) if _isfinite(vn) else 0.0
                if not _isfinite(nxt):
                    on_arr[i] = cur_safe
                    step_arr[i] = 0.0
                else:
                    snap_zero = abs(tgt_i) <= 1e-6 and abs(nxt) < 0.05
                    new_on = 0.0 if snap_zero else nxt
                    if snap_zero:
                        vs = -cur_safe
                        actual_step = (((vs + 180.0) % 360.0) - 180.0) if _isfinite(vs) else 0.0
                    else:
                        actual_step = step
                    on_arr[i] = new_on
                    bg_r = bg_arr[i]
                    cur_bg = bg_r if _isfinite(bg_r) else 0.0
                    if cur_bg != 0.0 and actual_step * cur_bg > 0.0:
                        handoff = (
                            (actual_step if actual_step < cur_bg else cur_bg)
                            if actual_step > 0.0
                            else (actual_step if actual_step > cur_bg else cur_bg)
                        )
                        vb = cur_bg - handoff
                        bg_arr[i] = (((vb + 180.0) % 360.0) - 180.0) if _isfinite(vb) else 0.0
                        bgt = bg_tgt_arr[i]
                        if _isfinite(bgt):
                            vt = bgt - handoff
                            bg_tgt_arr[i] = (((vt + 180.0) % 360.0) - 180.0) if _isfinite(vt) else 0.0
                        step_arr[i] = actual_step - handoff
                    else:
                        step_arr[i] = actual_step
            self._recomputeCombinedAppliedLocked()

    # ------------------------------------------------------------------
    # Strictly downstream skeleton application & snapshots (L5359-5666)
    # ------------------------------------------------------------------
    def applyDownstreamToSkeleton(self, skeleton: Any) -> None:
        """Pure unit-quaternion downstream yaw application (0.000 mm bone stretch)."""
        if not self.applyDownstreamBonesOnly(skeleton):
            return
        has_separate_waist_assigned = (
            skeleton.hipTracker is not None and skeleton.waistTracker is not None
        )
        self.copyYawSinCos7(has_separate_waist_assigned, self._downstreamYawW7, self._downstreamYawY7)
        skeleton.recomputeExtendedModelsPostAutoHeadingPrimitive(
            useAhYaw=True,
            yawW7=self._downstreamYawW7,
            yawY7=self._downstreamYawY7,
        )

    def applyDownstreamWithDisturbanceFilter(
        self,
        skeleton: Any,
        disturbanceFilter: Any,
        trackerPositionEstimator: Any = None,
        nowNs: Optional[int] = None,
        runDisturbanceFilter: bool = True,
        onlineMounting: Any = None,
    ) -> None:
        if nowNs is None:
            nowNs = time.perf_counter_ns()
        if skeleton.getPauseTracking():
            return
        ah_applied = self.applyDownstreamBonesOnly(skeleton)
        om_applied = (
            bool(onlineMounting.applyDownstreamToBones(skeleton))
            if onlineMounting is not None
            else False
        )
        if disturbanceFilter is not None:
            if runDisturbanceFilter:
                disturbanceFilter.update(
                    skeleton, trackerPositionEstimator, self, nowNs, onlineMounting
                )
            elif disturbanceFilter.latestDampedCount > 0 or disturbanceFilter.isActive:
                disturbanceFilter.clearDampedState()
            damped_active = disturbanceFilter.latestDampedCount > 0
        else:
            damped_active = False

        if ah_applied or om_applied or damped_active:
            use_ah = ah_applied and self.isApplyingLive()
            if use_ah:
                has_separate_waist_assigned = (
                    skeleton.hipTracker is not None and skeleton.waistTracker is not None
                )
                self.copyYawSinCos7(
                    has_separate_waist_assigned, self._downstreamYawW7, self._downstreamYawY7
                )
            skeleton.recomputeExtendedModelsPostAutoHeadingPrimitive(
                useAhYaw=use_ah,
                yawW7=self._downstreamYawW7,
                yawY7=self._downstreamYawY7,
                disturbanceFilter=disturbanceFilter if damped_active else None,
                onlineMounting=onlineMounting if om_applied else None,
            )

    def applyDownstreamBonesOnly(self, skeleton: Any) -> bool:
        if (not self.isApplyingLive()) or skeleton.getPauseTracking():
            return False
        with self._applyStateLock:
            any_non_zero = False
            opt_mask = self.optical6DofMask
            for i in range(NUM_IMUS):
                if (opt_mask & (1 << i)) == 0 and abs(self._appliedYawRad[i]) > 1e-5:
                    any_non_zero = True
                    break
            if not any_non_zero:
                return False

            hip = skeleton.hipTracker
            waist = skeleton.waistTracker
            chest = skeleton.chestTracker
            upper_chest = skeleton.upperChestTracker
            l_th = skeleton.leftUpperLegTracker
            r_th = skeleton.rightUpperLegTracker
            l_sh = skeleton.leftLowerLegTracker
            r_sh = skeleton.rightLowerLegTracker
            l_foot = skeleton.leftFootTracker
            r_foot = skeleton.rightFootTracker
            l_ua = skeleton.leftUpperArmTracker
            r_ua = skeleton.rightUpperArmTracker
            l_la = skeleton.leftLowerArmTracker
            r_la = skeleton.rightLowerArmTracker
            l_hand = skeleton.leftHandTracker
            r_hand = skeleton.rightHandTracker

            # 0: HIP (priority: hip -> waist -> chest -> upperChest)
            if hip is not None:
                hip_out_slot = 0
            elif waist is not None:
                hip_out_slot = 0
            elif chest is not None:
                hip_out_slot = 2
            elif upper_chest is not None:
                hip_out_slot = 2
            else:
                hip_out_slot = 0
            self.rotateBoneYaw(skeleton.hipBone, hip_out_slot)
            self.rotateBoneYaw(skeleton.hipTrackerBone, hip_out_slot)
            self.rotateBoneYaw(skeleton.leftHipBone, hip_out_slot)
            self.rotateBoneYaw(skeleton.rightHipBone, hip_out_slot)

            # 1: WAIST (stock-FK priority: waist -> chest -> hip -> upperChest)
            if waist is not None:
                waist_slot = 1 if hip is not None else 0
            elif chest is not None:
                waist_slot = 2
            elif hip is not None:
                waist_slot = 0
            elif upper_chest is not None:
                waist_slot = 2
            else:
                waist_slot = 0
            self.rotateBoneYaw(skeleton.waistBone, waist_slot)

            # 2: CHEST / UPPER CHEST
            if (
                (chest is not None or upper_chest is not None)
                and (opt_mask & (1 << 2)) == 0
                and abs(self._appliedYawRad[2]) > 1e-5
            ):
                self.rotateBoneYaw(skeleton.chestBone, 2)
                slot2_drives_upper_chest = (upper_chest is None) or (chest is None)
                if slot2_drives_upper_chest:
                    self.rotateBoneYaw(skeleton.upperChestBone, 2)
                    self.rotateBoneYaw(skeleton.chestTrackerBone, 2)
                    skeleton.syncUpperChestDerivedArmBonesFromUpperChest()

            # 3, 4: L_THIGH, R_THIGH
            l_th_slot = 3 if l_th is not None else hip_out_slot
            self.rotateBoneYaw(skeleton.leftUpperLegBone, l_th_slot)
            if not skeleton.isExtendedKneeActiveForLeg(isLeft=True):
                self.rotateBoneYaw(skeleton.leftKneeTrackerBone, l_th_slot)
            r_th_slot = 4 if r_th is not None else hip_out_slot
            self.rotateBoneYaw(skeleton.rightUpperLegBone, r_th_slot)
            if not skeleton.isExtendedKneeActiveForLeg(isLeft=False):
                self.rotateBoneYaw(skeleton.rightKneeTrackerBone, r_th_slot)

            # 5, 6: L_SHIN, R_SHIN (+ foot if no dedicated foot tracker)
            l_sh_slot = 5 if l_sh is not None else l_th_slot
            self.rotateBoneYaw(skeleton.leftLowerLegBone, l_sh_slot)
            if l_foot is None:
                self.rotateBoneYaw(skeleton.leftFootBone, l_sh_slot)
                self.rotateBoneYaw(skeleton.leftFootTrackerBone, l_sh_slot)
            r_sh_slot = 6 if r_sh is not None else r_th_slot
            self.rotateBoneYaw(skeleton.rightLowerLegBone, r_sh_slot)
            if r_foot is None:
                self.rotateBoneYaw(skeleton.rightFootBone, r_sh_slot)
                self.rotateBoneYaw(skeleton.rightFootTrackerBone, r_sh_slot)

            # 7, 8: L_UA, R_UA
            if l_ua is not None and self.hasLeftArm and (not l_ua.needReset):
                if not skeleton.isTrackingLeftArmFromController:
                    self.rotateBoneYaw(skeleton.leftUpperArmBone, 7)
                    self.rotateBoneYaw(skeleton.leftElbowTrackerBone, 7)
                    if l_la is None:
                        self.rotateBoneYaw(skeleton.leftLowerArmBone, 7)
                        if l_hand is None:
                            self.rotateBoneYaw(skeleton.leftHandBone, 7)
                            self.rotateBoneYaw(skeleton.leftHandTrackerBone, 7)
                else:
                    self.rotateBoneYaw(skeleton.leftElbowTrackerBone, 7)
                    if l_la is None:
                        self.rotateBoneYaw(skeleton.leftLowerArmBone, 7)

            if r_ua is not None and self.hasRightArm and (not r_ua.needReset):
                if not skeleton.isTrackingRightArmFromController:
                    self.rotateBoneYaw(skeleton.rightUpperArmBone, 8)
                    self.rotateBoneYaw(skeleton.rightElbowTrackerBone, 8)
                    if r_la is None:
                        self.rotateBoneYaw(skeleton.rightLowerArmBone, 8)
                        if r_hand is None:
                            self.rotateBoneYaw(skeleton.rightHandBone, 8)
                            self.rotateBoneYaw(skeleton.rightHandTrackerBone, 8)
                else:
                    self.rotateBoneYaw(skeleton.rightElbowTrackerBone, 8)
                    if r_la is None:
                        self.rotateBoneYaw(skeleton.rightLowerArmBone, 8)

            return True

    def _ensureYawSinCosLocked(self, imuIdx: int) -> None:
        rad = self._appliedYawRad[imuIdx]
        if rad != self._cachedYawRad[imuIdx]:
            self._cachedYawRad[imuIdx] = rad
            h = 0.5 * rad
            self._cachedYawQuatW[imuIdx] = math.cos(h)
            self._cachedYawQuatY[imuIdx] = math.sin(h)

    def copyYawSinCos7(
        self,
        hasSeparateWaist: bool,
        outW7: Any,
        outY7: Any,
    ) -> None:
        with self._applyStateLock:
            self._ensureYawSinCosLocked(0)
            outW7[0] = self._cachedYawQuatW[0]
            outY7[0] = self._cachedYawQuatY[0]
            waist_idx = 1 if hasSeparateWaist else 0
            if hasSeparateWaist:
                self._ensureYawSinCosLocked(1)
            outW7[1] = self._cachedYawQuatW[waist_idx]
            outY7[1] = self._cachedYawQuatY[waist_idx]
            for i in range(2, 7):
                self._ensureYawSinCosLocked(i)
                outW7[i] = self._cachedYawQuatW[i]
                outY7[i] = self._cachedYawQuatY[i]

    def getYawQuat(self, imuIdx: int) -> Quaternion:
        with self._applyStateLock:
            self._ensureYawSinCosLocked(imuIdx)
            return Quaternion(self._cachedYawQuatW[imuIdx], 0.0, self._cachedYawQuatY[imuIdx], 0.0)

    def rotateBoneYaw(self, bone: Any, imuIdx: int) -> None:
        if (self.optical6DofMask & (1 << imuIdx)) != 0:
            return
        yaw_rad = self._appliedYawRad[imuIdx]
        if abs(yaw_rad) <= 1e-5:
            return
        self._ensureYawSinCosLocked(imuIdx)
        yw = self._cachedYawQuatW[imuIdx]
        yy = self._cachedYawQuatY[imuIdx]
        # getLocalRotation() already includes * bone.rotationOffset -> MUST use setRotationRaw()!
        cur = bone.getLocalRotation()
        cw = float(cur.w)
        cx = float(cur.x)
        cy = float(cur.y)
        cz = float(cur.z)
        tw = yw * cw - yy * cy
        tx = yw * cx + yy * cz
        ty = yw * cy + yy * cw
        tz = yw * cz - yy * cx
        n2 = tw * tw + tx * tx + ty * ty + tz * tz
        inv = (1.0 / math.sqrt(n2)) if n2 > 1e-24 else 1.0
        bone.setRotationRaw(Quaternion(tw * inv, tx * inv, ty * inv, tz * inv))

    def refreshSnapshot(self) -> HeadingSnapshot:
        snap = self._buildSnapshot()
        self.lastSnapshot = snap
        return snap

    def _buildSnapshot(self) -> HeadingSnapshot:
        with self._ringLock:
            return self._buildSnapshotLocked()

    def _buildSnapshotLocked(self) -> HeadingSnapshot:
        fill_sec = self._ring5Count * self.SAMPLE_DT_5
        with self._applyStateLock:
            app_copy = list(self._appliedYawDeg)
            tgt_copy = [
                self.computeCombinedTargetLocked(
                    i, self._targetSafeDeg[i] if math.isfinite(self._targetSafeDeg[i]) else 0.0
                )
                for i in range(NUM_IMUS)
            ]
        ori_copy = list(self._lastOriObsDeg)
        svf_copy = list(self._lastSvfObsDeg)
        up_frac = self._lastUprightFrac
        svf_band = self._lastSvfBandOk
        infer_ms = self._lastWorkerInferMs
        max_app = 0.0
        max_tgt = 0.0
        for i in range(NUM_IMUS):
            aa = abs(app_copy[i])
            at = abs(tgt_copy[i])
            if aa > max_app:
                max_app = aa
            if at > max_tgt:
                max_tgt = at
        if not self.enabled:
            state_str = "OFF"
        elif self.pausedForCalibration:
            state_str = "PAUSED_CALIB"
        elif self.pausedForTracking:
            state_str = "PAUSED_TRACKING"
        elif self._net is None:
            state_str = "UNAVAILABLE"
        elif fill_sec < self.MIN_5HZ_FRAMES * self.SAMPLE_DT_5:
            state_str = "WARMING"
        elif up_frac < self.UPRIGHT_FRAC_MIN:
            state_str = "PAUSED_POSTURE"
        elif max_app > 0.5 or max_tgt > 0.5:
            state_str = "CORRECTING"
        else:
            state_str = "MONITORING"
        return HeadingSnapshot(
            enabled=self.enabled,
            active=self.isApplyingLive(),
            state=state_str,
            uprightFrac=up_frac,
            svfBandOk=svf_band,
            bufferFillSec=fill_sec,
            lastInferMs=infer_ms,
            maxAppliedDeg=max_app,
            appliedYawDeg=app_copy,
            targetSafeDeg=tgt_copy,
            oriObsDeg=ori_copy,
            svfObsDeg=svf_copy,
            standingHmdY=self._yStandM,
        )


__all__ = [
    "ALL_EDGES",
    "AutoHeadingRecovery",
    "ControlTarget",
    "CouplingState",
    "FusedHeadingResult",
    "GREEN_MIN_EIG_BG",
    "HeadingSnapshot",
    "LiveControl",
    "LiveCoupling",
    "OBS_BRIDGED",
    "OBS_OBSERVED",
    "OBS_UNOBSERVABLE",
    "Svf4HeadingResult",
    "woodburyInfoPredict9x9",
]
