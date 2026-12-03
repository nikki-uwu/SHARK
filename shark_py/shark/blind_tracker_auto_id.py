"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.BlindTrackerAutoId``.

Covers ``BlindTrackerAutoId.kt`` lines 1..3660 (excluding ``LiveSwapMonitor``,
which lives in ``live_swap_monitor.py``).

All dense array math, quaternion-to-matrix conversion, gap interpolation,
SO(3) projection, zero-phase SVF filtering, 6-DOF yaw coupling, active hand
sphere Gauss-Newton fitting, and turning-lock IRLS run on vectorized NumPy /
SciPy FP64 arrays while preserving exact mathematical parity with Kotlin
commit ``0b6adc1a4``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Sequence

import numpy as np

from .ik_math import IkMath, ZpFilterScratch, quat_to_mat3_batch_xyzw

# Cross-track canonical IkDefaults import (Track C lands ik_heading_manager.py).
try:
    from .ik_heading_manager import IkDefaults  # type: ignore[import-not-found]
except ImportError:

    class IkDefaults:  # type: ignore[no-redef]
        """Fallback constants matching ``IkDefaults.kt`` (``0b6adc1a4``)."""

        IMU_HIP: int = 0
        IMU_WAIST: int = 1
        IMU_CHEST: int = 2
        IMU_L_THIGH: int = 3
        IMU_R_THIGH: int = 4
        IMU_L_SHIN: int = 5
        IMU_R_SHIN: int = 6
        IMU_L_UA: int = 7
        IMU_R_UA: int = 8
        NUM_IMUS: int = 9

        NUM_EDGES: int = 8
        EDGE_HIP_CHEST_DIRECT: int = 8
        TOTAL_EDGE_SLOTS: int = 9
        SPINE_OUT_DIM: int = 12

        DEG_TO_RAD: float = math.pi / 180.0
        RAD_TO_DEG: float = 180.0 / math.pi


# Cross-track canonical CooperativePacer import (Track C lands bg_reference_estimator.py).
try:
    from .bg_reference_estimator import CooperativePacer  # type: ignore[import-not-found]
except ImportError:
    CooperativePacer = Any  # type: ignore[misc, assignment]


# ---------------------------------------------------------------------------
# Public enums & data classes (BlindTrackerAutoId.kt:20-70)
# ---------------------------------------------------------------------------


class Topology(Enum):
    T6 = "T6"
    T7 = "T7"
    T9 = "T9"


class BoneTier(Enum):
    CHEST = "CHEST"
    WAIST = "WAIST"
    HIP = "HIP"
    THIGH = "THIGH"
    SHIN = "SHIN"
    UPPER_ARM = "UPPER_ARM"


@dataclass(frozen=True)
class SwapCandidate:
    roleA: int
    roleB: int
    label: str
    gapScore: float
    reason: str


@dataclass
class AutoIdResult:
    ok: bool
    topology: Topology
    predictedRoles: np.ndarray
    boneTiers: list[BoneTier]
    lrConfident: bool
    armLrConfident: bool
    snrLr: float
    wSignedCm: float
    snrUa: float
    wUaCm: float
    treeScore: float
    promptMessage: str | None
    swapCandidates: list[SwapCandidate]


@dataclass(frozen=True)
class SwapAlert:
    candidates: list[SwapCandidate]
    primary: SwapCandidate
    message: str
    timestampS: float
    snrLr: float
    wSignedCm: float
    snrUa: float
    wUaCm: float
    treeGapScore: float


@dataclass
class SwapEvalResult:
    autoId: AutoIdResult
    bestTreeGap: float
    bestNormResDrop: float
    assignedTreeScore: float = math.nan


# ---------------------------------------------------------------------------
# Private internal structs (BlindTrackerAutoId.kt:77-118, 470-481)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PairFit:
    ok: bool
    rms: float
    normRes: float
    uiX: float
    uiY: float
    uiZ: float
    ujX: float
    ujY: float
    ujZ: float
    uSum: float
    th: float


@dataclass(slots=True)
class _HmdFit:
    ok: bool
    rms: float
    normRes: float
    uHmdX: float
    uHmdY: float
    uHmdZ: float
    th: float


@dataclass(slots=True)
class _HandFit:
    ok: bool
    stdCm: float
    excCm: float


@dataclass(slots=True)
class _LrLockEval:
    wSignedCm: float
    sUDotCm: float
    snrLr: float
    scoreBIsRight: float


@dataclass(slots=True)
class _UaLockEval:
    wUaCm: float
    snrUa: float


@dataclass(slots=True)
class _PreparedHmdSubsampled:
    ns: int
    idxList: np.ndarray
    dtS: float
    useHmdMaskForImus: bool
    ahS: np.ndarray
    khS: np.ndarray
    phS: np.ndarray
    rhS: np.ndarray
    vhS: np.ndarray
    pnkS: np.ndarray


# ---------------------------------------------------------------------------
# Constants (BlindTrackerAutoId.kt:126-198)
# ---------------------------------------------------------------------------

SVF_FC_HZ: float = 4.2
GAP_RESET_S: float = 0.15
EDGE_TRIM_S: float = 0.40
TARGET_SAMPLE_DT_S: float = 0.025
MAX_SUBSAMPLED_FRAMES: int = 6_000
MIN_FIT_SAMPLES: int = 25
MAX_PAIR_FIT_SAMPLES: int = 700
MIN_HAND_FIT_SAMPLES: int = 30
MAX_HAND_FIT_SAMPLES: int = 300
N_YAW_GRID: int = 18
PROMPT_LOW_TURN: str = "Take 2 steps or turn slightly"

SNR_LR_CONFIDENT: float = 15.0
SWAP_W_SIGNED_MIN_CM: float = 8.0
SWAP_SNR_UA_MIN: float = 20.0
SWAP_W_UA_MIN_CM: float = 12.0
SWAP_TREE_GAP_MIN: float = 0.45
SWAP_NORM_RES_DROP_MIN: float = 0.15
SWAP_HIP_WAIST_GAP_MIN: float = 0.35
SWAP_STRONG_TREE_GAP_MIN: float = 1.50
SWAP_STRONG_NORM_RES_DROP_MIN: float = 0.08
SWAP_TURN_TREE_GAP_FLOOR: float = -0.35
SWAP_ARM_HAND_NORM_DROP_MIN: float = 0.08
HMD_UPRIGHT_Y_MIN: float = 0.45

_SLOTS_6T: np.ndarray = np.array(
    [
        IkDefaults.IMU_HIP,
        IkDefaults.IMU_CHEST,
        IkDefaults.IMU_L_THIGH,
        IkDefaults.IMU_R_THIGH,
        IkDefaults.IMU_L_SHIN,
        IkDefaults.IMU_R_SHIN,
    ],
    dtype=np.int32,
)
_SLOTS_7T: np.ndarray = np.array(
    [
        IkDefaults.IMU_HIP,
        IkDefaults.IMU_WAIST,
        IkDefaults.IMU_CHEST,
        IkDefaults.IMU_L_THIGH,
        IkDefaults.IMU_R_THIGH,
        IkDefaults.IMU_L_SHIN,
        IkDefaults.IMU_R_SHIN,
    ],
    dtype=np.int32,
)
_SLOTS_9T: np.ndarray = np.array(
    [
        IkDefaults.IMU_HIP,
        IkDefaults.IMU_WAIST,
        IkDefaults.IMU_CHEST,
        IkDefaults.IMU_L_THIGH,
        IkDefaults.IMU_R_THIGH,
        IkDefaults.IMU_L_SHIN,
        IkDefaults.IMU_R_SHIN,
        IkDefaults.IMU_L_UA,
        IkDefaults.IMU_R_UA,
    ],
    dtype=np.int32,
)

_DFS_ORDER_ALL: np.ndarray = np.array(
    [
        IkDefaults.IMU_CHEST,
        IkDefaults.IMU_WAIST,
        IkDefaults.IMU_HIP,
        IkDefaults.IMU_L_THIGH,
        IkDefaults.IMU_R_THIGH,
        IkDefaults.IMU_L_SHIN,
        IkDefaults.IMU_R_SHIN,
        IkDefaults.IMU_L_UA,
        IkDefaults.IMU_R_UA,
    ],
    dtype=np.int32,
)

_TH_GRID: np.ndarray = -math.pi + np.arange(N_YAW_GRID, dtype=np.float64) * (
    2.0 * math.pi / N_YAW_GRID
)
_COS_GRID: np.ndarray = np.cos(_TH_GRID)
_SIN_GRID: np.ndarray = np.sin(_TH_GRID)
_HAND_DIAG_REG: np.ndarray = np.array(
    [15.0, 15.0, 15.0, 3.0, 3.0, 3.0, 1.0], dtype=np.float64
)
_EYE3_FLAT: np.ndarray = np.array(
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64
)


# ---------------------------------------------------------------------------
# Pooled scratch workspace (BlindTrackerAutoId.kt:236-444)
# ---------------------------------------------------------------------------


class EvalWorkspace:
    """Reusable NumPy FP64/FP32 scratch workspace mirroring ``BlindTrackerAutoId.EvalWorkspace``."""

    def __init__(self, minCap: int = 0) -> None:
        self.minCap: int = int(minCap)

        # Full-rate n-length buffers shared sequentially across prepareHmdSubsampled -> extractTrackersSubsampled
        self.tmpN3A: np.ndarray = np.empty(0, dtype=np.float64)
        self.tmpN3B: np.ndarray = np.empty(0, dtype=np.float64)
        self.tmpN3C: np.ndarray = np.empty(0, dtype=np.float64)
        self.tmpN3D: np.ndarray = np.empty(0, dtype=np.float64)
        self.tmpN9A: np.ndarray = np.empty(0, dtype=np.float64)
        self.tmpN9B: np.ndarray = np.empty(0, dtype=np.float64)
        self.tmpN9C: np.ndarray = np.empty(0, dtype=np.float64)
        self.dpH: np.ndarray = np.empty(0, dtype=np.float64)
        self.dqH: np.ndarray = np.empty(0, dtype=np.float64)
        self.dts: np.ndarray = np.empty(0, dtype=np.float64)
        self.tmpNBoolA: np.ndarray = np.empty(0, dtype=np.bool_)
        self.frStep: np.ndarray = np.empty(0, dtype=np.bool_)
        self.hFrozen: np.ndarray = np.empty(0, dtype=np.bool_)
        self.hOk: np.ndarray = np.empty(0, dtype=np.bool_)
        self.ivScratch: np.ndarray = np.empty(0, dtype=np.int32)
        self.idxBuf: np.ndarray = np.empty(0, dtype=np.int32)
        self.polBackupSlotA: np.ndarray = np.empty(0, dtype=np.float32)

        # Subsampled ns-length HMD and tracker arrays
        self.ts: np.ndarray = np.empty(0, dtype=np.float64)
        self.dtSub: np.ndarray = np.empty(0, dtype=np.float64)
        self.ahS: np.ndarray = np.empty(0, dtype=np.float64)
        self.khS: np.ndarray = np.empty(0, dtype=np.float64)
        self.phS: np.ndarray = np.empty(0, dtype=np.float64)
        self.rhS: np.ndarray = np.empty(0, dtype=np.float64)
        self.vhS: np.ndarray = np.empty(0, dtype=np.bool_)
        self.pnkS: np.ndarray = np.empty(0, dtype=np.float64)
        self.phYBuf: np.ndarray = np.empty(0, dtype=np.float64)
        self.upS: np.ndarray = np.empty(0, dtype=np.bool_)
        self.aS: list[np.ndarray] = [
            np.empty(0, dtype=np.float64) for _ in range(IkDefaults.NUM_IMUS)
        ]
        self.rS: list[np.ndarray] = [
            np.empty(0, dtype=np.float64) for _ in range(IkDefaults.NUM_IMUS)
        ]
        self.kS: list[np.ndarray] = [
            np.empty(0, dtype=np.float64) for _ in range(IkDefaults.NUM_IMUS)
        ]
        self.vS: list[np.ndarray] = [
            np.empty(0, dtype=np.bool_) for _ in range(IkDefaults.NUM_IMUS)
        ]
        self.lhPosS: np.ndarray = np.empty(0, dtype=np.float64)
        self.lhValidS: np.ndarray = np.empty(0, dtype=np.bool_)
        self.rhPosS: np.ndarray = np.empty(0, dtype=np.float64)
        self.rhValidS: np.ndarray = np.empty(0, dtype=np.bool_)
        self.handValidI: np.ndarray = np.empty(0, dtype=np.bool_)

        # Zero-phase filter, SO(3) projection, and pairwise coupling scratch
        self.zpScratch: ZpFilterScratch = ZpFilterScratch(self.minCap)
        self.so3MtM9: np.ndarray = np.zeros(9, dtype=np.float64)
        self.so3A9: np.ndarray = np.zeros(9, dtype=np.float64)
        self.so3V9: np.ndarray = np.zeros(9, dtype=np.float64)
        self.so3Eigs3: np.ndarray = np.zeros(3, dtype=np.float64)
        self.so3Tmp9: np.ndarray = np.zeros(9, dtype=np.float64)
        self.rawIdx: np.ndarray = np.empty(0, dtype=np.int32)
        self.actIdx: np.ndarray = np.empty(0, dtype=np.int32)
        self.subIdx: np.ndarray = np.zeros(MAX_PAIR_FIT_SAMPLES, dtype=np.int32)
        self.ata: np.ndarray = np.zeros(36, dtype=np.float64)
        self.aty: np.ndarray = np.zeros(6, dtype=np.float64)
        self.lFlat: np.ndarray = np.zeros(36, dtype=np.float64)
        self.uCur: np.ndarray = np.zeros(6, dtype=np.float64)
        self.bestU: np.ndarray = np.zeros(6, dtype=np.float64)
        self.aRow: np.ndarray = np.zeros(18, dtype=np.float64)
        self.out9: np.ndarray = np.zeros(9, dtype=np.float64)
        self.p1x: np.ndarray = np.empty(0, dtype=np.float64)
        self.p1z: np.ndarray = np.empty(0, dtype=np.float64)
        self.p2x: np.ndarray = np.empty(0, dtype=np.float64)
        self.p2z: np.ndarray = np.empty(0, dtype=np.float64)
        self.cwArr: np.ndarray = np.empty(0, dtype=np.float64)
        self.rn: np.ndarray = np.empty(0, dtype=np.float64)
        self.rnSorted: np.ndarray = np.empty(0, dtype=np.float64)
        self.huberActIdx: np.ndarray = np.empty(0, dtype=np.int32)
        self.huberW: np.ndarray = np.empty(0, dtype=np.float64)

        # Hand active-sphere fit scratch
        self.handIdx0: np.ndarray = np.empty(0, dtype=np.int32)
        self.handIdxDesp: np.ndarray = np.empty(0, dtype=np.int32)
        self.handActLocal: np.ndarray = np.empty(0, dtype=np.int32)
        self.handSelIdx: np.ndarray = np.empty(0, dtype=np.int32)
        self.handSubIdx: np.ndarray = np.zeros(MAX_HAND_FIT_SAMPLES, dtype=np.int32)
        self.handRelAll: np.ndarray = np.empty(0, dtype=np.float64)
        self.handRxBuf: np.ndarray = np.empty(0, dtype=np.float64)
        self.handRyBuf: np.ndarray = np.empty(0, dtype=np.float64)
        self.handRzBuf: np.ndarray = np.empty(0, dtype=np.float64)
        self.handSelRel: np.ndarray = np.empty(0, dtype=np.float64)
        self.handSubRel: np.ndarray = np.zeros(MAX_HAND_FIT_SAMPLES * 3, dtype=np.float64)
        self.handRcW: np.ndarray = np.zeros(MAX_HAND_FIT_SAMPLES * 9, dtype=np.float64)
        self.handRi: np.ndarray = np.zeros(MAX_HAND_FIT_SAMPLES * 9, dtype=np.float64)
        self.handHFlat: np.ndarray = np.zeros(49, dtype=np.float64)
        self.handLFlat: np.ndarray = np.zeros(49, dtype=np.float64)
        self.handGVec: np.ndarray = np.zeros(7, dtype=np.float64)
        self.handStOut: np.ndarray = np.zeros(7, dtype=np.float64)
        self.handJRow: np.ndarray = np.zeros(7, dtype=np.float64)
        self.handResCm: np.ndarray = np.zeros(MAX_HAND_FIT_SAMPLES, dtype=np.float64)
        self.handResSorted: np.ndarray = np.zeros(MAX_HAND_FIT_SAMPLES, dtype=np.float64)

        # Turning L/R lock scratch
        self.xRightHmd: np.ndarray = np.empty(0, dtype=np.float64)
        self.lockMaskA: np.ndarray = np.empty(0, dtype=np.bool_)
        self.lockMaskB: np.ndarray = np.empty(0, dtype=np.bool_)
        self.lockGVec: np.ndarray = np.empty(0, dtype=np.float64)
        self.lockYDiff: np.ndarray = np.empty(0, dtype=np.float64)
        self.lockValidIdx: np.ndarray = np.empty(0, dtype=np.int32)
        self.lockResBuf: np.ndarray = np.empty(0, dtype=np.float64)
        self.lockWWt: np.ndarray = np.empty(0, dtype=np.float64)

    def ensureFull(self, n: int) -> None:
        cap = max(int(n), self.minCap)
        n3 = cap * 3
        n9 = cap * 9
        nDts = max(1, cap - 1)
        if self.tmpN3A.size < n3:
            self.tmpN3A = np.empty(n3, dtype=np.float64)
        if self.tmpN3B.size < n3:
            self.tmpN3B = np.empty(n3, dtype=np.float64)
        if self.tmpN3C.size < n3:
            self.tmpN3C = np.empty(n3, dtype=np.float64)
        if self.tmpN3D.size < n3:
            self.tmpN3D = np.empty(n3, dtype=np.float64)
        if self.tmpN9A.size < n9:
            self.tmpN9A = np.empty(n9, dtype=np.float64)
        if self.tmpN9B.size < n9:
            self.tmpN9B = np.empty(n9, dtype=np.float64)
        if self.tmpN9C.size < n9:
            self.tmpN9C = np.empty(n9, dtype=np.float64)
        if self.dpH.size < cap:
            self.dpH = np.empty(cap, dtype=np.float64)
        if self.dqH.size < cap:
            self.dqH = np.empty(cap, dtype=np.float64)
        if self.dts.size < nDts:
            self.dts = np.empty(nDts, dtype=np.float64)
        if self.tmpNBoolA.size < cap:
            self.tmpNBoolA = np.empty(cap, dtype=np.bool_)
        if self.frStep.size < cap:
            self.frStep = np.empty(cap, dtype=np.bool_)
        if self.hFrozen.size < cap:
            self.hFrozen = np.empty(cap, dtype=np.bool_)
        if self.hOk.size < cap:
            self.hOk = np.empty(cap, dtype=np.bool_)
        if self.ivScratch.size < cap:
            self.ivScratch = np.empty(cap, dtype=np.int32)
        if self.idxBuf.size < cap:
            self.idxBuf = np.empty(cap, dtype=np.int32)
        if self.polBackupSlotA.size < n3:
            self.polBackupSlotA = np.empty(n3, dtype=np.float32)

    def ensureSubsampledHmd(self, ns: int) -> None:
        cap = max(int(ns), self.minCap)
        ns3 = cap * 3
        ns9 = cap * 9
        nDt = max(1, cap - 1)
        if self.ts.size < cap:
            self.ts = np.empty(cap, dtype=np.float64)
        if self.dtSub.size < nDt:
            self.dtSub = np.empty(nDt, dtype=np.float64)
        if self.ahS.size < ns3:
            self.ahS = np.empty(ns3, dtype=np.float64)
        if self.khS.size < ns9:
            self.khS = np.empty(ns9, dtype=np.float64)
        if self.phS.size < ns3:
            self.phS = np.empty(ns3, dtype=np.float64)
        if self.rhS.size < ns9:
            self.rhS = np.empty(ns9, dtype=np.float64)
        if self.vhS.size < cap:
            self.vhS = np.empty(cap, dtype=np.bool_)
        if self.pnkS.size < ns3:
            self.pnkS = np.empty(ns3, dtype=np.float64)
        if self.phYBuf.size < cap:
            self.phYBuf = np.empty(cap, dtype=np.float64)
        if self.upS.size < cap:
            self.upS = np.empty(cap, dtype=np.bool_)

    def ensureSubsampledTrackers(self, k: int, ns: int) -> None:
        cap = max(int(ns), self.minCap)
        ns3 = cap * 3
        ns9 = cap * 9
        for bi in range(int(k)):
            if self.aS[bi].size < ns3:
                self.aS[bi] = np.empty(ns3, dtype=np.float64)
            if self.rS[bi].size < ns9:
                self.rS[bi] = np.empty(ns9, dtype=np.float64)
            if self.kS[bi].size < ns9:
                self.kS[bi] = np.empty(ns9, dtype=np.float64)
            if self.vS[bi].size < cap:
                self.vS[bi] = np.empty(cap, dtype=np.bool_)

    def ensureHands(self, ns: int) -> None:
        cap = max(int(ns), self.minCap)
        ns3 = cap * 3
        if self.lhPosS.size < ns3:
            self.lhPosS = np.empty(ns3, dtype=np.float64)
        if self.lhValidS.size < cap:
            self.lhValidS = np.empty(cap, dtype=np.bool_)
        if self.rhPosS.size < ns3:
            self.rhPosS = np.empty(ns3, dtype=np.float64)
        if self.rhValidS.size < cap:
            self.rhValidS = np.empty(cap, dtype=np.bool_)
        if self.handValidI.size < cap:
            self.handValidI = np.empty(cap, dtype=np.bool_)

    def ensurePairIndex(self, ns: int) -> None:
        cap = max(int(ns), self.minCap)
        if self.rawIdx.size < cap:
            self.rawIdx = np.empty(cap, dtype=np.int32)
        if self.actIdx.size < cap:
            self.actIdx = np.empty(cap, dtype=np.int32)

    def ensurePairSamples(self, m: int) -> None:
        cap = max(int(m), MAX_PAIR_FIT_SAMPLES) if self.minCap > 0 else int(m)
        if self.p1x.size < cap:
            self.p1x = np.empty(cap, dtype=np.float64)
        if self.p1z.size < cap:
            self.p1z = np.empty(cap, dtype=np.float64)
        if self.p2x.size < cap:
            self.p2x = np.empty(cap, dtype=np.float64)
        if self.p2z.size < cap:
            self.p2z = np.empty(cap, dtype=np.float64)
        if self.cwArr.size < cap:
            self.cwArr = np.empty(cap, dtype=np.float64)
        if self.rn.size < cap:
            self.rn = np.empty(cap, dtype=np.float64)
        if self.rnSorted.size < cap:
            self.rnSorted = np.empty(cap, dtype=np.float64)
        if self.huberActIdx.size < cap:
            self.huberActIdx = np.empty(cap, dtype=np.int32)
        if self.huberW.size < cap:
            self.huberW = np.empty(cap, dtype=np.float64)

    def ensureHandFit(self, ns: int) -> None:
        cap = max(int(ns), self.minCap)
        ns3 = cap * 3
        if self.handIdx0.size < cap:
            self.handIdx0 = np.empty(cap, dtype=np.int32)
        if self.handIdxDesp.size < cap:
            self.handIdxDesp = np.empty(cap, dtype=np.int32)
        if self.handActLocal.size < cap:
            self.handActLocal = np.empty(cap, dtype=np.int32)
        if self.handSelIdx.size < cap:
            self.handSelIdx = np.empty(cap, dtype=np.int32)
        if self.handRelAll.size < ns3:
            self.handRelAll = np.empty(ns3, dtype=np.float64)
        if self.handRxBuf.size < cap:
            self.handRxBuf = np.empty(cap, dtype=np.float64)
        if self.handRyBuf.size < cap:
            self.handRyBuf = np.empty(cap, dtype=np.float64)
        if self.handRzBuf.size < cap:
            self.handRzBuf = np.empty(cap, dtype=np.float64)
        if self.handSelRel.size < ns3:
            self.handSelRel = np.empty(ns3, dtype=np.float64)

    def ensureTurnLock(self, ns: int) -> None:
        cap = max(int(ns), self.minCap)
        ns3 = cap * 3
        if self.xRightHmd.size < ns3:
            self.xRightHmd = np.empty(ns3, dtype=np.float64)
        if self.lockMaskA.size < cap:
            self.lockMaskA = np.empty(cap, dtype=np.bool_)
        if self.lockMaskB.size < cap:
            self.lockMaskB = np.empty(cap, dtype=np.bool_)
        if self.lockGVec.size < ns3:
            self.lockGVec = np.empty(ns3, dtype=np.float64)
        if self.lockYDiff.size < ns3:
            self.lockYDiff = np.empty(ns3, dtype=np.float64)
        if self.lockValidIdx.size < cap:
            self.lockValidIdx = np.empty(cap, dtype=np.int32)
        if self.lockResBuf.size < cap:
            self.lockResBuf = np.empty(cap, dtype=np.float64)
        if self.lockWWt.size < cap:
            self.lockWWt = np.empty(cap, dtype=np.float64)


# ---------------------------------------------------------------------------
# Internal vectorized math helpers
# ---------------------------------------------------------------------------


def _paceMaybeYield(
    pacer: Any,
    paceEpoch: int,
    paceEpochSource: Any,
) -> bool:
    if pacer is None:
        return False
    if hasattr(pacer, "maybeYield"):
        if paceEpochSource is not None:
            return bool(pacer.maybeYield(paceEpochSource))
        return bool(pacer.maybeYield(paceEpoch))
    if hasattr(pacer, "shouldAbort"):
        if paceEpochSource is not None:
            return bool(pacer.shouldAbort(paceEpochSource))
        return bool(pacer.shouldAbort(paceEpoch))
    return False


def _paceShouldAbort(
    pacer: Any,
    paceEpoch: int,
    paceEpochSource: Any,
) -> bool:
    if pacer is None:
        return False
    if hasattr(pacer, "shouldAbort"):
        if paceEpochSource is not None:
            return bool(pacer.shouldAbort(paceEpochSource))
        return bool(pacer.shouldAbort(paceEpoch))
    return False


def _project_to_so3_batch(mats_n33: np.ndarray) -> np.ndarray:
    """Vectorized batch SO(3) projection matching ``IkMath.projectToSo3InPlace``."""
    # Kotlin BlindTrackerAutoId loop over IkMath.projectToSo3InPlace -> batched np.linalg.svd
    n = mats_n33.shape[0]
    if n == 0:
        return np.empty((0, 3, 3), dtype=np.float64)

    out = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    finite_ok = np.all(np.isfinite(mats_n33), axis=(1, 2))
    if not bool(np.any(finite_ok)):
        return out

    valid_idx = np.flatnonzero(finite_ok)
    sub = mats_n33[valid_idx]
    try:
        u, s, vt = np.linalg.svd(sub)
    except np.linalg.LinAlgError:
        # Per-item fallback if a single matrix fails LAPACK convergence
        for idx in valid_idx:
            tmp = np.empty(9, dtype=np.float64)
            IkMath.projectToSo3InPlace(mats_n33[idx].ravel(), 0, tmp, 0)
            out[idx] = tmp.reshape((3, 3))
        return out

    rank_ok = (s[:, 0] > 1e-9) & (s[:, 1] > 1e-9)
    if not bool(np.any(rank_ok)):
        return out

    u_ok = u[rank_ok]
    vt_ok = vt[rank_ok]
    r = u_ok @ vt_ok
    dets = np.linalg.det(r)
    neg = dets < 0.0
    if bool(np.any(neg)):
        u_neg = u_ok[neg].copy()
        u_neg[:, :, 2] = -u_neg[:, :, 2]
        r[neg] = u_neg @ vt_ok[neg]

    r_fin = np.all(np.isfinite(r), axis=(1, 2))
    keep_idx = valid_idx[rank_ok][r_fin]
    out[keep_idx] = r[r_fin]
    return out


def _clampLeverVec3(u: np.ndarray, off: int, maxNorm: float) -> None:
    x = float(u[off + 0])
    y = float(u[off + 1])
    z = float(u[off + 2])
    n = math.sqrt(x * x + y * y + z * z)
    if n > maxNorm:
        sc = maxNorm / n
        u[off + 0] = x * sc
        u[off + 1] = y * sc
        u[off + 2] = z * sc


def _hypot3(x: float, y: float, z: float) -> float:
    return math.sqrt(x * x + y * y + z * z)


def _geodesicDeg(ra: np.ndarray, offA: int, rb: np.ndarray, offB: int) -> float:
    # Kotlin BlindTrackerAutoId.geodesicDeg -> np.dot
    tr = float(np.dot(ra[offA : offA + 9], rb[offB : offB + 9]))
    c = (tr - 1.0) * 0.5
    if c < -1.0:
        c = -1.0
    elif c > 1.0:
        c = 1.0
    return math.acos(c) * IkDefaults.RAD_TO_DEG


def _interpolate_bracket_indices(
    n: int,
    t: np.ndarray,
    valid: np.ndarray,
    iv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute exact Kotlin gap-interpolation brackets for all invalid indices."""
    # Kotlin BlindTrackerAutoId.interpolateGaps* -> vectorized np.flatnonzero + np.searchsorted
    valid_slice = valid[:n]
    iv_valid = np.flatnonzero(valid_slice)
    nValid = int(iv_valid.size)
    if nValid > 0 and iv.size >= nValid:
        iv[:nValid] = iv_valid
    if nValid == n or nValid < 2:
        return None

    inv_idx = np.flatnonzero(~valid_slice)
    t_arr = np.asarray(t[:n], dtype=np.float64)
    t_valid = t_arr[iv_valid]
    ti = t_arr[inv_idx]

    i_first = int(iv_valid[0])
    i_last = int(iv_valid[nValid - 1])
    t_first = float(t_valid[0])
    t_last = float(t_valid[nValid - 1])

    left_mask = (inv_idx <= i_first) | (ti <= t_first)
    right_mask = (~left_mask) & ((inv_idx >= i_last) | (ti >= t_last))
    mid_mask = (~left_mask) & (~right_mask)

    i0 = np.empty(inv_idx.size, dtype=np.intp)
    i1 = np.empty(inv_idx.size, dtype=np.intp)
    alpha = np.zeros(inv_idx.size, dtype=np.float64)

    i0[left_mask] = i_first
    i1[left_mask] = i_first
    i0[right_mask] = i_last
    i1[right_mask] = i_last

    if bool(np.any(mid_mask)):
        ti_mid = ti[mid_mask]
        if bool(np.all(np.diff(t_valid) >= 0.0)):
            # Exact equivalence to Kotlin: while (curK + 1 < nValid && t[iv[curK + 1]] < ti) curK++
            pos = np.searchsorted(t_valid, ti_mid, side="left") - 1
            cur_k = np.clip(pos, 0, nValid - 2)
        else:
            # Non-monotonic timestamp fallback matching Kotlin forward scan
            cur_k = np.empty(ti_mid.size, dtype=np.intp)
            ck = 0
            for q in range(ti_mid.size):
                t_val = float(ti_mid[q])
                while ck + 1 < nValid and float(t_valid[ck + 1]) < t_val:
                    ck += 1
                cur_k[q] = ck
        idx0 = iv_valid[cur_k]
        idx1 = iv_valid[np.minimum(nValid - 1, cur_k + 1)]
        dt = t_arr[idx1] - t_arr[idx0]
        al = np.where(
            dt > 1e-12,
            np.clip((ti_mid - t_arr[idx0]) / np.where(dt > 1e-12, dt, 1.0), 0.0, 1.0),
            0.0,
        )
        i0[mid_mask] = idx0
        i1[mid_mask] = idx1
        alpha[mid_mask] = al

    return inv_idx, i0, i1, alpha


def _interpolateGapsVecInPlace(
    n: int,
    d: int,
    t: np.ndarray,
    v: np.ndarray,
    valid: np.ndarray,
    iv: np.ndarray,
) -> None:
    """Vectorized linear gap interpolation mirroring ``BlindTrackerAutoId.interpolateGapsVecInPlace``."""
    # Kotlin BlindTrackerAutoId.interpolateGapsVecInPlace -> vectorized NumPy linear lerp
    brackets = _interpolate_bracket_indices(n, t, valid, iv)
    if brackets is None:
        return
    inv_idx, i0, i1, alpha = brackets
    v2 = v[: n * d].reshape((n, d))
    v2[inv_idx] = v2[i0] + alpha[:, None] * (v2[i1] - v2[i0])


def _interpolateGapsSo3InPlace(
    n: int,
    t: np.ndarray,
    r: np.ndarray,
    valid: np.ndarray,
    iv: np.ndarray,
    mTmp: np.ndarray,
    so3MtM9: np.ndarray,
    so3A9: np.ndarray,
    so3V9: np.ndarray,
    so3Eigs3: np.ndarray,
) -> None:
    """Vectorized chordal SO(3) gap interpolation mirroring ``BlindTrackerAutoId.interpolateGapsSo3InPlace``."""
    # Kotlin BlindTrackerAutoId.interpolateGapsSo3InPlace -> vectorized lerp + batched np.linalg.svd SO(3) projection
    brackets = _interpolate_bracket_indices(n, t, valid, iv)
    if brackets is None:
        return
    inv_idx, i0, i1, alpha = brackets
    r2 = r[: n * 9].reshape((n, 9))
    # Endpoints (alpha == 0 and i0 == i1) copy exact matrix; interior blends & projects to SO(3)
    same = i0 == i1
    if bool(np.any(same)):
        r2[inv_idx[same]] = r2[i0[same]]
    interp_mask = ~same
    if bool(np.any(interp_mask)):
        ii = inv_idx[interp_mask]
        blended = r2[i0[interp_mask]] + alpha[interp_mask, None] * (
            r2[i1[interp_mask]] - r2[i0[interp_mask]]
        )
        proj = _project_to_so3_batch(blended.reshape((-1, 3, 3)))
        r2[ii] = proj.reshape((-1, 9))


# ---------------------------------------------------------------------------
# Main BlindTrackerAutoId class (BlindTrackerAutoId.kt:75-3652)
# ---------------------------------------------------------------------------


class BlindTrackerAutoId:
    """Pure-physics SO(3)- and world-yaw-invariant blind tracker role identification
    and swap verification across 6T, 7T, and 9T topologies.
    """

    # Export nested types & constants mirroring Kotlin companion object
    Topology = Topology
    BoneTier = BoneTier
    SwapCandidate = SwapCandidate
    AutoIdResult = AutoIdResult
    SwapAlert = SwapAlert
    SwapEvalResult = SwapEvalResult
    EvalWorkspace = EvalWorkspace

    SVF_FC_HZ = SVF_FC_HZ
    GAP_RESET_S = GAP_RESET_S
    EDGE_TRIM_S = EDGE_TRIM_S
    TARGET_SAMPLE_DT_S = TARGET_SAMPLE_DT_S
    MAX_SUBSAMPLED_FRAMES = MAX_SUBSAMPLED_FRAMES
    MIN_FIT_SAMPLES = MIN_FIT_SAMPLES
    MAX_PAIR_FIT_SAMPLES = MAX_PAIR_FIT_SAMPLES
    MIN_HAND_FIT_SAMPLES = MIN_HAND_FIT_SAMPLES
    MAX_HAND_FIT_SAMPLES = MAX_HAND_FIT_SAMPLES
    N_YAW_GRID = N_YAW_GRID
    PROMPT_LOW_TURN = PROMPT_LOW_TURN

    SNR_LR_CONFIDENT = SNR_LR_CONFIDENT
    SWAP_W_SIGNED_MIN_CM = SWAP_W_SIGNED_MIN_CM
    SWAP_SNR_UA_MIN = SWAP_SNR_UA_MIN
    SWAP_W_UA_MIN_CM = SWAP_W_UA_MIN_CM
    SWAP_TREE_GAP_MIN = SWAP_TREE_GAP_MIN
    SWAP_NORM_RES_DROP_MIN = SWAP_NORM_RES_DROP_MIN
    SWAP_HIP_WAIST_GAP_MIN = SWAP_HIP_WAIST_GAP_MIN
    SWAP_STRONG_TREE_GAP_MIN = SWAP_STRONG_TREE_GAP_MIN
    SWAP_STRONG_NORM_RES_DROP_MIN = SWAP_STRONG_NORM_RES_DROP_MIN
    SWAP_TURN_TREE_GAP_FLOOR = SWAP_TURN_TREE_GAP_FLOOR
    SWAP_ARM_HAND_NORM_DROP_MIN = SWAP_ARM_HAND_NORM_DROP_MIN
    HMD_UPRIGHT_Y_MIN = HMD_UPRIGHT_Y_MIN

    # ------------------------------------------------------------------
    # Role & topology helpers (L200-227, L907-928)
    # ------------------------------------------------------------------

    @staticmethod
    def roleToBoneTier(role: int) -> BoneTier:
        r = int(role)
        if r == IkDefaults.IMU_HIP:
            return BoneTier.HIP
        if r == IkDefaults.IMU_WAIST:
            return BoneTier.WAIST
        if r == IkDefaults.IMU_CHEST:
            return BoneTier.CHEST
        if r in (IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH):
            return BoneTier.THIGH
        if r in (IkDefaults.IMU_L_SHIN, IkDefaults.IMU_R_SHIN):
            return BoneTier.SHIN
        if r in (IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA):
            return BoneTier.UPPER_ARM
        raise ValueError(f"Invalid role index: {r}")

    @staticmethod
    def roleLabel(role: int) -> str:
        r = int(role)
        if r == IkDefaults.IMU_HIP:
            return "HIP"
        if r == IkDefaults.IMU_WAIST:
            return "WAIST"
        if r == IkDefaults.IMU_CHEST:
            return "CHEST"
        if r == IkDefaults.IMU_L_THIGH:
            return "L_TH"
        if r == IkDefaults.IMU_R_THIGH:
            return "R_TH"
        if r == IkDefaults.IMU_L_SHIN:
            return "L_SH"
        if r == IkDefaults.IMU_R_SHIN:
            return "R_SH"
        if r == IkDefaults.IMU_L_UA:
            return "L_UA"
        if r == IkDefaults.IMU_R_UA:
            return "R_UA"
        return f"ROLE_{r}"

    @staticmethod
    def slotsForTopology(topology: Topology) -> np.ndarray:
        if topology is Topology.T6:
            return _SLOTS_6T.copy()
        if topology is Topology.T7:
            return _SLOTS_7T.copy()
        if topology is Topology.T9:
            return _SLOTS_9T.copy()
        raise ValueError(f"Unsupported topology: {topology!r}")

    @staticmethod
    def _topologyForCount(k: int) -> Topology | None:
        if k == 6:
            return Topology.T6
        if k == 7:
            return Topology.T7
        if k == 9:
            return Topology.T9
        return None

    @staticmethod
    def _failResult(topology: Topology, msg: str) -> AutoIdResult:
        return AutoIdResult(
            ok=False,
            topology=topology,
            predictedRoles=np.empty(0, dtype=np.int32),
            boneTiers=[],
            lrConfident=False,
            armLrConfident=False,
            snrLr=0.0,
            wSignedCm=0.0,
            snrUa=0.0,
            wUaCm=0.0,
            treeScore=0.0,
            promptMessage=msg,
            swapCandidates=[],
        )

    # ------------------------------------------------------------------
    # Public entry points (L484-905)
    # ------------------------------------------------------------------

    @classmethod
    def solveFromCapture(
        cls,
        n: int,
        k: int,
        tSec: np.ndarray,
        ph: np.ndarray,
        hmdRot: np.ndarray,
        qBlind: np.ndarray,
        aBlind: np.ndarray,
        freshBlind: np.ndarray,
        hasHandL: np.ndarray | None = None,
        handPosL: np.ndarray | None = None,
        hasHandR: np.ndarray | None = None,
        handPosR: np.ndarray | None = None,
        yFloorM: float = 0.0,
        assignedRoles: np.ndarray | Sequence[int] | None = None,
        workspace: EvalWorkspace | None = None,
        pacer: CooperativePacer | None = None,
        paceEpoch: int = 0,
        paceEpochSource: Any = None,
    ) -> AutoIdResult:
        n_i = int(n)
        k_i = int(k)
        topology = cls._topologyForCount(k_i)
        if topology is None:
            return cls._failResult(Topology.T7, f"Unsupported tracker count: {k_i}")

        t_arr = np.asarray(tSec, dtype=np.float64).ravel()
        ph_arr = np.asarray(ph, dtype=np.float64).ravel()
        hmd_rot_arr = np.asarray(hmdRot, dtype=np.float64).ravel()
        q_blind_arr = np.asarray(qBlind, dtype=np.float64).ravel()
        a_blind_arr = np.asarray(aBlind, dtype=np.float64).ravel()
        fresh_arr = np.asarray(freshBlind, dtype=np.bool_).ravel()

        if (
            n_i < 25
            or t_arr.size < n_i
            or ph_arr.size < n_i * 3
            or hmd_rot_arr.size < n_i * 4
            or q_blind_arr.size < n_i * k_i * 4
            or a_blind_arr.size < n_i * k_i * 3
            or fresh_arr.size < n_i * k_i
        ):
            return cls._failResult(topology, f"Insufficient capture frames: {n_i}")

        ph_2d = ph_arr[: n_i * 3].reshape((n_i, 3))
        hmd_q_2d = hmd_rot_arr[: n_i * 4].reshape((n_i, 4))
        q_b_3d = q_blind_arr[: n_i * k_i * 4].reshape((n_i, k_i, 4))
        a_b_3d = a_blind_arr[: n_i * k_i * 3].reshape((n_i, k_i, 3))
        fresh_2d = fresh_arr[: n_i * k_i].reshape((n_i, k_i))

        def extract_hmd(
            phOut: np.ndarray, rhOut: np.ndarray, hmdValidOut: np.ndarray
        ) -> None:
            # Kotlin BlindTrackerAutoId.solveFromCapture extractHmd -> vectorized NumPy
            q_norm2 = np.sum(hmd_q_2d * hmd_q_2d, axis=1)
            p_ok = np.all(np.isfinite(ph_2d), axis=1)
            q_ok = np.all(np.isfinite(hmd_q_2d), axis=1) & (q_norm2 > 1e-12)
            ok = p_ok & q_ok
            hmdValidOut[:n_i] = ok

            ph_dst = phOut[: n_i * 3].reshape((n_i, 3))
            rh_dst = rhOut[: n_i * 9].reshape((n_i, 9))
            ph_dst[:] = 0.0
            rh_dst[:] = _EYE3_FLAT
            if bool(np.any(ok)):
                ph_dst[ok] = ph_2d[ok]
                mats = quat_to_mat3_batch_xyzw(hmd_q_2d[ok])
                rh_dst[ok] = mats.reshape((-1, 9))

        def extract_tracker(
            bi: int, outR9: np.ndarray, outA3: np.ndarray, outFresh: np.ndarray
        ) -> bool:
            # Kotlin BlindTrackerAutoId.solveFromCapture extractTracker -> vectorized NumPy
            q_col = q_b_3d[:, bi, :]
            a_col = a_b_3d[:, bi, :]
            fr_col = fresh_2d[:, bi]
            q_norm2 = np.sum(q_col * q_col, axis=1)
            ok = (
                fr_col
                & np.all(np.isfinite(q_col), axis=1)
                & (q_norm2 > 1e-12)
                & np.all(np.isfinite(a_col), axis=1)
            )
            outFresh[:n_i] = ok
            r_dst = outR9[: n_i * 9].reshape((n_i, 9))
            a_dst = outA3[: n_i * 3].reshape((n_i, 3))
            r_dst[:] = _EYE3_FLAT
            a_dst[:] = 0.0
            if bool(np.any(ok)):
                r_dst[ok] = quat_to_mat3_batch_xyzw(q_col[ok]).reshape((-1, 9))
                a_dst[ok] = a_col[ok]
            return bool(np.all(ok))

        hl_mask = None
        hl_pos = None
        if hasHandL is not None and handPosL is not None:
            hl_m = np.asarray(hasHandL, dtype=np.bool_).ravel()
            hl_p = np.asarray(handPosL, dtype=np.float64).ravel()
            if hl_m.size >= n_i and hl_p.size >= n_i * 3:
                hl_mask = hl_m
                hl_pos = hl_p

        hr_mask = None
        hr_pos = None
        if hasHandR is not None and handPosR is not None:
            hr_m = np.asarray(hasHandR, dtype=np.bool_).ravel()
            hr_p = np.asarray(handPosR, dtype=np.float64).ravel()
            if hr_m.size >= n_i and hr_p.size >= n_i * 3:
                hr_mask = hr_m
                hr_pos = hr_p

        assigned_arr = (
            np.asarray(assignedRoles, dtype=np.int32).ravel()
            if assignedRoles is not None
            else None
        )

        res = cls.solveCore(
            n=n_i,
            k=k_i,
            topology=topology,
            tSec=t_arr,
            extractHmd=extract_hmd,
            extractTracker=extract_tracker,
            hasHandL=hl_mask,
            handPosLFloat=None,
            handPosLDouble=hl_pos,
            hasHandR=hr_mask,
            handPosRFloat=None,
            handPosRDouble=hr_pos,
            assignedRoles=assigned_arr,
            workspace=workspace,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )
        return res.autoId if res is not None else cls._failResult(topology, "Solve aborted")

    @classmethod
    def solveFromCaptureRotMats(
        cls,
        n: int,
        k: int,
        tSec: np.ndarray,
        ph: np.ndarray,
        rh: np.ndarray,
        rBlind: np.ndarray,
        aBlind: np.ndarray,
        freshBlind: np.ndarray,
        hasHandL: np.ndarray | None = None,
        handPosL: np.ndarray | None = None,
        hasHandR: np.ndarray | None = None,
        handPosR: np.ndarray | None = None,
        yFloorM: float = 0.0,
        assignedRoles: np.ndarray | Sequence[int] | None = None,
        workspace: EvalWorkspace | None = None,
        pacer: CooperativePacer | None = None,
        paceEpoch: int = 0,
        paceEpochSource: Any = None,
    ) -> AutoIdResult:
        n_i = int(n)
        k_i = int(k)
        topology = cls._topologyForCount(k_i)
        if topology is None:
            return cls._failResult(Topology.T7, f"Unsupported tracker count: {k_i}")

        t_arr = np.asarray(tSec, dtype=np.float64).ravel()
        ph_arr = np.asarray(ph, dtype=np.float64).ravel()
        rh_arr = np.asarray(rh, dtype=np.float64).ravel()
        r_blind_arr = np.asarray(rBlind, dtype=np.float64).ravel()
        a_blind_arr = np.asarray(aBlind, dtype=np.float64).ravel()
        fresh_arr = np.asarray(freshBlind, dtype=np.bool_).ravel()

        if (
            n_i < 25
            or t_arr.size < n_i
            or ph_arr.size < n_i * 3
            or rh_arr.size < n_i * 9
            or r_blind_arr.size < n_i * k_i * 9
            or a_blind_arr.size < n_i * k_i * 3
            or fresh_arr.size < n_i * k_i
        ):
            return cls._failResult(topology, f"Insufficient capture frames: {n_i}")

        ph_2d = ph_arr[: n_i * 3].reshape((n_i, 3))
        rh_2d = rh_arr[: n_i * 9].reshape((n_i, 9))
        r_b_3d = r_blind_arr[: n_i * k_i * 9].reshape((n_i, k_i, 9))
        a_b_3d = a_blind_arr[: n_i * k_i * 3].reshape((n_i, k_i, 3))
        fresh_2d = fresh_arr[: n_i * k_i].reshape((n_i, k_i))

        def extract_hmd(
            phOut: np.ndarray, rhOut: np.ndarray, hmdValidOut: np.ndarray
        ) -> None:
            # Kotlin BlindTrackerAutoId.solveFromCaptureRotMats extractHmd -> vectorized NumPy
            ok = np.all(np.isfinite(ph_2d), axis=1) & np.all(np.isfinite(rh_2d), axis=1)
            hmdValidOut[:n_i] = ok
            ph_dst = phOut[: n_i * 3].reshape((n_i, 3))
            rh_dst = rhOut[: n_i * 9].reshape((n_i, 9))
            ph_dst[:] = 0.0
            rh_dst[:] = _EYE3_FLAT
            if bool(np.any(ok)):
                ph_dst[ok] = ph_2d[ok]
                rh_dst[ok] = rh_2d[ok]

        def extract_tracker(
            bi: int, outR9: np.ndarray, outA3: np.ndarray, outFresh: np.ndarray
        ) -> bool:
            # Kotlin BlindTrackerAutoId.solveFromCaptureRotMats extractTracker -> vectorized NumPy
            r_col = r_b_3d[:, bi, :]
            a_col = a_b_3d[:, bi, :]
            fr_col = fresh_2d[:, bi]
            ok = (
                fr_col
                & np.all(np.isfinite(a_col), axis=1)
                & np.all(np.isfinite(r_col), axis=1)
            )
            outFresh[:n_i] = ok
            r_dst = outR9[: n_i * 9].reshape((n_i, 9))
            a_dst = outA3[: n_i * 3].reshape((n_i, 3))
            r_dst[:] = _EYE3_FLAT
            a_dst[:] = 0.0
            if bool(np.any(ok)):
                r_dst[ok] = r_col[ok]
                a_dst[ok] = a_col[ok]
            return bool(np.all(ok))

        hl_mask = None
        hl_pos = None
        if hasHandL is not None and handPosL is not None:
            hl_m = np.asarray(hasHandL, dtype=np.bool_).ravel()
            hl_p = np.asarray(handPosL, dtype=np.float64).ravel()
            if hl_m.size >= n_i and hl_p.size >= n_i * 3:
                hl_mask = hl_m
                hl_pos = hl_p

        hr_mask = None
        hr_pos = None
        if hasHandR is not None and handPosR is not None:
            hr_m = np.asarray(hasHandR, dtype=np.bool_).ravel()
            hr_p = np.asarray(handPosR, dtype=np.float64).ravel()
            if hr_m.size >= n_i and hr_p.size >= n_i * 3:
                hr_mask = hr_m
                hr_pos = hr_p

        assigned_arr = (
            np.asarray(assignedRoles, dtype=np.int32).ravel()
            if assignedRoles is not None
            else None
        )

        res = cls.solveCore(
            n=n_i,
            k=k_i,
            topology=topology,
            tSec=t_arr,
            extractHmd=extract_hmd,
            extractTracker=extract_tracker,
            hasHandL=hl_mask,
            handPosLFloat=None,
            handPosLDouble=hl_pos,
            hasHandR=hr_mask,
            handPosRFloat=None,
            handPosRDouble=hr_pos,
            assignedRoles=assigned_arr,
            workspace=workspace,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )
        return res.autoId if res is not None else cls._failResult(topology, "Solve aborted")

    @classmethod
    def checkAssignedSwapsFromSoa(
        cls,
        n: int,
        tSec: np.ndarray,
        ph: np.ndarray,
        hmdRot: np.ndarray,
        connMask: np.ndarray,
        freshMask: np.ndarray,
        qRaw: np.ndarray,
        aRaw: np.ndarray,
        hasHandL: np.ndarray | None = None,
        handPosL: np.ndarray | None = None,
        hasHandR: np.ndarray | None = None,
        handPosR: np.ndarray | None = None,
        yFloorM: float = 0.0,
    ) -> list[SwapCandidate]:
        res = cls.checkAssignedSwapsFromSoaDetailed(
            n=n,
            tSec=tSec,
            ph=ph,
            hmdRot=hmdRot,
            connMask=connMask,
            freshMask=freshMask,
            qRaw=qRaw,
            aRaw=aRaw,
            hasHandL=hasHandL,
            handPosL=handPosL,
            hasHandR=hasHandR,
            handPosR=handPosR,
            yFloorM=yFloorM,
        )
        return res.autoId.swapCandidates if res is not None else []

    @classmethod
    def checkAssignedSwapsFromSoaDetailed(
        cls,
        n: int,
        tSec: np.ndarray,
        ph: np.ndarray,
        hmdRot: np.ndarray,
        connMask: np.ndarray,
        freshMask: np.ndarray,
        qRaw: np.ndarray,
        aRaw: np.ndarray,
        hasHandL: np.ndarray | None = None,
        handPosL: np.ndarray | None = None,
        hasHandR: np.ndarray | None = None,
        handPosR: np.ndarray | None = None,
        yFloorM: float = 0.0,
        workspace: EvalWorkspace | None = None,
        pacer: CooperativePacer | None = None,
        paceEpoch: int = 0,
        paceEpochSource: Any = None,
    ) -> SwapEvalResult | None:
        n_i = int(n)
        t_arr = np.asarray(tSec, dtype=np.float64).ravel()
        ph_arr = np.asarray(ph, dtype=np.float64).ravel()
        hmd_rot_arr = np.asarray(hmdRot, dtype=np.float64).ravel()
        conn_arr = np.asarray(connMask, dtype=np.int32).ravel()
        fresh_arr = np.asarray(freshMask, dtype=np.int32).ravel()
        q_raw_arr = np.asarray(qRaw, dtype=np.float64).ravel()
        a_raw_arr = np.asarray(aRaw, dtype=np.float64).ravel()

        if (
            n_i < 25
            or t_arr.size < n_i
            or ph_arr.size < n_i * 3
            or hmd_rot_arr.size < n_i * 4
            or conn_arr.size < n_i
            or fresh_arr.size < n_i
            or q_raw_arr.size < n_i * 36
            or a_raw_arr.size < n_i * 27
        ):
            return None

        # Kotlin BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed slot presence -> vectorized bitmask count
        active_masks = conn_arr[:n_i] & fresh_arr[:n_i]
        bits = (1 << np.arange(IkDefaults.NUM_IMUS, dtype=np.int32))[None, :]
        slot_counts = np.count_nonzero((active_masks[:, None] & bits) != 0, axis=0)
        min_present = min(25, max(1, n_i // 20))
        present = slot_counts >= min_present

        if not (
            present[IkDefaults.IMU_HIP]
            and present[IkDefaults.IMU_CHEST]
            and present[IkDefaults.IMU_L_THIGH]
            and present[IkDefaults.IMU_R_THIGH]
            and present[IkDefaults.IMU_L_SHIN]
            and present[IkDefaults.IMU_R_SHIN]
        ):
            return None

        if (
            present[IkDefaults.IMU_WAIST]
            and present[IkDefaults.IMU_L_UA]
            and present[IkDefaults.IMU_R_UA]
        ):
            slots = _SLOTS_9T
        elif present[IkDefaults.IMU_WAIST]:
            slots = _SLOTS_7T
        else:
            slots = _SLOTS_6T

        k_i = int(slots.size)
        topology = cls._topologyForCount(k_i)
        if topology is None:
            return None

        ph_2d = ph_arr[: n_i * 3].reshape((n_i, 3))
        hmd_q_2d = hmd_rot_arr[: n_i * 4].reshape((n_i, 4))
        q_raw_3d = q_raw_arr[: n_i * 36].reshape((n_i, IkDefaults.NUM_IMUS, 4))
        a_raw_3d = a_raw_arr[: n_i * 27].reshape((n_i, IkDefaults.NUM_IMUS, 3))

        def extract_hmd(
            phOut: np.ndarray, rhOut: np.ndarray, hmdValidOut: np.ndarray
        ) -> None:
            q_norm2 = np.sum(hmd_q_2d * hmd_q_2d, axis=1)
            p_ok = np.all(np.isfinite(ph_2d), axis=1)
            q_ok = np.all(np.isfinite(hmd_q_2d), axis=1) & (q_norm2 > 1e-12)
            ok = p_ok & q_ok
            hmdValidOut[:n_i] = ok
            ph_dst = phOut[: n_i * 3].reshape((n_i, 3))
            rh_dst = rhOut[: n_i * 9].reshape((n_i, 9))
            ph_dst[:] = 0.0
            rh_dst[:] = _EYE3_FLAT
            if bool(np.any(ok)):
                ph_dst[ok] = ph_2d[ok]
                rh_dst[ok] = quat_to_mat3_batch_xyzw(hmd_q_2d[ok]).reshape((-1, 9))

        def extract_tracker(
            bi: int, outR9: np.ndarray, outA3: np.ndarray, outFresh: np.ndarray
        ) -> bool:
            slot = int(slots[bi])
            slot_bit = 1 << slot
            q_col = q_raw_3d[:, slot, :]
            a_col = a_raw_3d[:, slot, :]
            q_norm2 = np.sum(q_col * q_col, axis=1)
            ok = (
                ((active_masks & slot_bit) != 0)
                & np.all(np.isfinite(q_col), axis=1)
                & (q_norm2 > 1e-12)
                & np.all(np.isfinite(a_col), axis=1)
            )
            outFresh[:n_i] = ok
            r_dst = outR9[: n_i * 9].reshape((n_i, 9))
            a_dst = outA3[: n_i * 3].reshape((n_i, 3))
            r_dst[:] = _EYE3_FLAT
            a_dst[:] = 0.0
            if bool(np.any(ok)):
                r_dst[ok] = quat_to_mat3_batch_xyzw(q_col[ok]).reshape((-1, 9))
                a_dst[ok] = a_col[ok]
            return bool(np.all(ok))

        hl_mask = None
        hl_pos = None
        if hasHandL is not None and handPosL is not None:
            hl_m = np.asarray(hasHandL, dtype=np.bool_).ravel()
            hl_p = np.asarray(handPosL, dtype=np.float64).ravel()
            if hl_m.size >= n_i and hl_p.size >= n_i * 3:
                hl_mask = hl_m
                hl_pos = hl_p

        hr_mask = None
        hr_pos = None
        if hasHandR is not None and handPosR is not None:
            hr_m = np.asarray(hasHandR, dtype=np.bool_).ravel()
            hr_p = np.asarray(handPosR, dtype=np.float64).ravel()
            if hr_m.size >= n_i and hr_p.size >= n_i * 3:
                hr_mask = hr_m
                hr_pos = hr_p

        return cls.solveCore(
            n=n_i,
            k=k_i,
            topology=topology,
            tSec=t_arr,
            extractHmd=extract_hmd,
            extractTracker=extract_tracker,
            hasHandL=hl_mask,
            handPosLFloat=None,
            handPosLDouble=hl_pos,
            hasHandR=hr_mask,
            handPosRFloat=None,
            handPosRDouble=hr_pos,
            assignedRoles=slots,
            workspace=workspace,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )

    # ------------------------------------------------------------------
    # Subsampling & preprocessing (L930-1156)
    # ------------------------------------------------------------------

    @classmethod
    def _prepareHmdSubsampled(
        cls,
        n: int,
        tSec: np.ndarray,
        extractHmd: Callable[[np.ndarray, np.ndarray, np.ndarray], None],
        workspace: EvalWorkspace | None,
        zpScratch: ZpFilterScratch,
        so3MtM9: np.ndarray,
        so3A9: np.ndarray,
        so3V9: np.ndarray,
        so3Eigs3: np.ndarray,
        so3Tmp9: np.ndarray,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
    ) -> _PreparedHmdSubsampled | None:
        if workspace is not None:
            workspace.ensureFull(n)
            phRaw = workspace.tmpN3A
            rhRaw = workspace.tmpN9A
            hmdValidInput = workspace.tmpNBoolA
            dpH = workspace.dpH
            dqH = workspace.dqH
            frStep = workspace.frStep
            hFrozen = workspace.hFrozen
            hOk = workspace.hOk
            ivScratch = workspace.ivScratch
            pNk = workspace.tmpN3B
            pnkF = workspace.tmpN3C
            ahF = workspace.tmpN3D
            rhFilt = workspace.tmpN9B
            kHmd = workspace.tmpN9C
            dts = workspace.dts
            idxBuf = workspace.idxBuf
        else:
            phRaw = np.empty(n * 3, dtype=np.float64)
            rhRaw = np.empty(n * 9, dtype=np.float64)
            hmdValidInput = np.empty(n, dtype=np.bool_)
            dpH = np.zeros(n, dtype=np.float64)
            dqH = np.zeros(n, dtype=np.float64)
            frStep = np.zeros(n, dtype=np.bool_)
            hFrozen = np.zeros(n, dtype=np.bool_)
            hOk = np.empty(n, dtype=np.bool_)
            ivScratch = np.empty(n, dtype=np.int32)
            pNk = np.empty(n * 3, dtype=np.float64)
            pnkF = np.empty(n * 3, dtype=np.float64)
            ahF = np.empty(n * 3, dtype=np.float64)
            rhFilt = np.empty(n * 9, dtype=np.float64)
            kHmd = np.empty(n * 9, dtype=np.float64)
            dts = np.empty(max(1, n - 1), dtype=np.float64)
            idxBuf = np.empty(n, dtype=np.int32)

        extractHmd(phRaw, rhRaw, hmdValidInput)
        if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return None

        # 1. HMD freeze (>= 3 consecutive zero-delta steps) & jump masking
        # Kotlin BlindTrackerAutoId.prepareHmdSubsampled freeze/jump mask -> vectorized NumPy
        dpH[:n] = 0.0
        dqH[:n] = 0.0
        frStep[:n] = False
        frStep[0] = bool(hmdValidInput[0])
        if n > 1:
            ph_2d = phRaw[: n * 3].reshape((n, 3))
            rh_2d = rhRaw[: n * 9].reshape((n, 9))
            both_v = hmdValidInput[1:n] & hmdValidInput[0 : n - 1]
            dp = np.linalg.norm(ph_2d[1:n] - ph_2d[0 : n - 1], axis=1)
            tr = np.sum(rh_2d[1:n] * rh_2d[0 : n - 1], axis=1)
            dq = np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)) * IkDefaults.RAD_TO_DEG
            dpH[1:n] = np.where(both_v, dp, 0.0)
            dqH[1:n] = np.where(both_v, dq, 0.0)
            frStep[1:n] = both_v & (dp < 1e-7) & (dq < 1e-7)

        hFrozen[:n] = False
        if n >= 3:
            run3 = frStep[0 : n - 2] & frStep[1 : n - 1] & frStep[2:n]
            hFrozen[0 : n - 2] |= run3
            hFrozen[1 : n - 1] |= run3
            hFrozen[2:n] |= run3

        hOk[:n] = (
            hmdValidInput[:n]
            & (~hFrozen[:n])
            & (dpH[:n] <= 0.25)
            & (dqH[:n] <= 30.0)
        )
        hOkCount = int(np.count_nonzero(hOk[:n]))
        allHmdFinite = bool(np.all(hmdValidInput[:n]))
        useHmdMaskForImus = (hOkCount >= MIN_FIT_SAMPLES) or (not allHmdFinite)

        if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return None
        _interpolateGapsVecInPlace(n, 3, tSec, phRaw, hOk, ivScratch)
        _interpolateGapsSo3InPlace(
            n, tSec, rhRaw, hOk, ivScratch, so3Tmp9, so3MtM9, so3A9, so3V9, so3Eigs3
        )
        if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return None

        # 3. Neck position & 4.2 Hz zero-phase filtering
        # Kotlin BlindTrackerAutoId.prepareHmdSubsampled neck offset -> vectorized NumPy
        ph_2d = phRaw[: n * 3].reshape((n, 3))
        rh_3d = rhRaw[: n * 9].reshape((n, 3, 3))
        pNk_2d = pNk[: n * 3].reshape((n, 3))
        pNk_2d[:] = ph_2d + 0.13 * rh_3d[:, :, 2] - 0.08 * rh_3d[:, :, 1]

        if not IkMath.zpSvf4AndAccelWithScratch(
            pNk,
            n,
            3,
            tSec,
            SVF_FC_HZ,
            GAP_RESET_S,
            pnkF,
            ahF,
            zpScratch,
            pacer,
            paceEpoch,
            paceEpochSource,
        ):
            return None

        tau42 = 1.0 / (2.0 * math.pi * SVF_FC_HZ)
        if not IkMath.zpFiltFiltExactWithScratch(
            rhRaw,
            n,
            9,
            tSec,
            tau42,
            0.7071067811865476,
            GAP_RESET_S,
            rhFilt,
            zpScratch,
            pacer,
            paceEpoch,
            paceEpochSource,
        ):
            return None

        if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return None
        rh_filt_3d = rhFilt[: n * 9].reshape((n, 3, 3))
        rh_filt_3d[:] = _project_to_so3_batch(rh_filt_3d)
        IkMath.centralDiff2NonUniform(rhFilt, n, 9, tSec, GAP_RESET_S, kHmd)
        if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return None

        # 4. 0.40 s interior trim & ~40 Hz strided subsampling
        if n >= 2:
            dts[: n - 1] = np.maximum(1e-4, np.diff(tSec[:n]))
            dtMed = IkMath.medianInPlace(dts, n - 1)
        else:
            dtMed = 0.00625
        # Kotlin Double.roundToInt() rounds positive half-way up: floor(x + 0.5)
        stride = max(1, int(math.floor(TARGET_SAMPLE_DT_S / max(dtMed, 1e-4) + 0.5)))
        tStart = float(tSec[0])
        tEnd = float(tSec[n - 1])
        t_lo = tStart + EDGE_TRIM_S
        t_hi = tEnd - EDGE_TRIM_S

        t_slice = tSec[:n]
        if n >= 2 and bool(np.all(np.diff(t_slice) >= 0.0)):
            in_win = np.flatnonzero((t_slice >= t_lo) & (t_slice <= t_hi))
            if in_win.size > 0:
                sel = np.arange(int(in_win[0]), int(in_win[-1]) + 1, stride, dtype=np.int32)
            else:
                sel = np.empty(0, dtype=np.int32)
        else:
            sel_buf = np.empty(n, dtype=np.int32)
            ns_tmp = 0
            i = 0
            while i < n:
                tv = float(t_slice[i])
                if tv >= t_lo and tv <= t_hi:
                    sel_buf[ns_tmp] = i
                    ns_tmp += 1
                    i += stride
                else:
                    i += 1
            sel = sel_buf[:ns_tmp]

        if sel.size < MIN_FIT_SAMPLES:
            sel = np.arange(0, n, stride, dtype=np.int32)

        ns = int(sel.size)
        if ns > MAX_SUBSAMPLED_FRAMES:
            step = (ns + MAX_SUBSAMPLED_FRAMES - 1) // MAX_SUBSAMPLED_FRAMES
            sel = sel[0:ns:step]
            ns = int(sel.size)

        idxBuf[:ns] = sel
        idxList = idxBuf if workspace is not None else sel.copy()

        if workspace is not None:
            workspace.ensureSubsampledHmd(ns)
            ts = workspace.ts
            dtSub = workspace.dtSub
            ahS = workspace.ahS
            khS = workspace.khS
            phS = workspace.phS
            rhS = workspace.rhS
            vhS = workspace.vhS
            pnkS = workspace.pnkS
        else:
            ts = np.empty(ns, dtype=np.float64)
            dtSub = np.empty(max(1, ns - 1), dtype=np.float64)
            ahS = np.empty(ns * 3, dtype=np.float64)
            khS = np.empty(ns * 9, dtype=np.float64)
            phS = np.empty(ns * 3, dtype=np.float64)
            rhS = np.empty(ns * 9, dtype=np.float64)
            vhS = np.empty(ns, dtype=np.bool_)
            pnkS = np.empty(ns * 3, dtype=np.float64)

        idx_s = idxList[:ns]
        ts[:ns] = tSec[idx_s]
        if ns >= 2:
            dtSub[: ns - 1] = np.maximum(1e-4, np.diff(ts[:ns]))
            dtS = IkMath.medianInPlace(dtSub, ns - 1)
        else:
            dtS = 0.025

        vhS[:ns] = hOk[idx_s]
        ahS[: ns * 3].reshape((ns, 3))[:] = ahF[: n * 3].reshape((n, 3))[idx_s]
        khS[: ns * 9].reshape((ns, 9))[:] = kHmd[: n * 9].reshape((n, 9))[idx_s]
        phS[: ns * 3].reshape((ns, 3))[:] = phRaw[: n * 3].reshape((n, 3))[idx_s]
        rhS[: ns * 9].reshape((ns, 9))[:] = rhFilt[: n * 9].reshape((n, 9))[idx_s]
        pnkS[: ns * 3].reshape((ns, 3))[:] = pnkF[: n * 3].reshape((n, 3))[idx_s]

        return _PreparedHmdSubsampled(
            ns=ns,
            idxList=idxList,
            dtS=dtS,
            useHmdMaskForImus=useHmdMaskForImus,
            ahS=ahS,
            khS=khS,
            phS=phS,
            rhS=rhS,
            vhS=vhS,
            pnkS=pnkS,
        )

    @classmethod
    def _extractTrackersSubsampled(
        cls,
        n: int,
        k: int,
        ns: int,
        idxList: np.ndarray,
        tSec: np.ndarray,
        useHmdMaskForImus: bool,
        vhS: np.ndarray,
        extractTracker: Callable[[int, np.ndarray, np.ndarray, np.ndarray], bool],
        aS: list[np.ndarray],
        rS: list[np.ndarray],
        kS: list[np.ndarray],
        vS: list[np.ndarray],
        workspace: EvalWorkspace | None,
        zpScratch: ZpFilterScratch,
        so3MtM9: np.ndarray,
        so3A9: np.ndarray,
        so3V9: np.ndarray,
        so3Eigs3: np.ndarray,
        so3Tmp9: np.ndarray,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
    ) -> bool:
        if workspace is not None:
            rTrackerTmp = workspace.tmpN9A
            aTrackerTmp = workspace.tmpN3A
            rFiltTmp = workspace.tmpN9B
            kOutTmp = workspace.tmpN9C
            validTrackerCol = workspace.tmpNBoolA
            ivScratch = workspace.ivScratch
        else:
            rTrackerTmp = np.empty(n * 9, dtype=np.float64)
            aTrackerTmp = np.empty(n * 3, dtype=np.float64)
            rFiltTmp = np.empty(n * 9, dtype=np.float64)
            kOutTmp = np.empty(n * 9, dtype=np.float64)
            validTrackerCol = np.empty(n, dtype=np.bool_)
            ivScratch = np.empty(n, dtype=np.int32)

        idx_s = idxList[:ns]
        vh_s = vhS[:ns]
        if k <= 0:
            return True

        # Batch all k trackers' accel (3*k cols) + rotation (9*k cols) into one 0-ULP SVF pass
        a_cols = 3 * k
        r_cols = 9 * k
        tot_cols = a_cols + r_cols
        batch_in = np.empty((n, tot_cols), dtype=np.float64)
        for bi in range(k):
            if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
                return False
            allFresh = extractTracker(bi, rTrackerTmp, aTrackerTmp, validTrackerCol)
            if not allFresh:
                _interpolateGapsSo3InPlace(
                    n,
                    tSec,
                    rTrackerTmp,
                    validTrackerCol,
                    ivScratch,
                    so3Tmp9,
                    so3MtM9,
                    so3A9,
                    so3V9,
                    so3Eigs3,
                )
                _interpolateGapsVecInPlace(n, 3, tSec, aTrackerTmp, validTrackerCol, ivScratch)
            batch_in[:, bi * 3 : (bi + 1) * 3] = aTrackerTmp[: n * 3].reshape((n, 3))
            r_off = a_cols + bi * 9
            batch_in[:, r_off : r_off + 9] = rTrackerTmp[: n * 9].reshape((n, 9))
            v_dst = vS[bi]
            if useHmdMaskForImus:
                v_dst[:ns] = validTrackerCol[idx_s] & vh_s
            else:
                v_dst[:ns] = validTrackerCol[idx_s]

        if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return False
        batch_filt = np.empty((n, tot_cols), dtype=np.float64)
        if not IkMath.zpSvf4AndAccelWithScratch(
            batch_in,
            n,
            tot_cols,
            tSec,
            SVF_FC_HZ,
            GAP_RESET_S,
            outFilt=batch_filt,
            outD2=None,
            scratch=zpScratch,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        ):
            return False

        batch_r_filt = np.ascontiguousarray(batch_filt[:, a_cols:])
        batch_k_out = np.empty((n, r_cols), dtype=np.float64)
        IkMath.centralDiff2NonUniform(
            batch_r_filt, n, r_cols, tSec, GAP_RESET_S, outD2=batch_k_out
        )

        a_sub = batch_filt[idx_s, :a_cols]
        r_sub = batch_r_filt[idx_s]
        k_sub = batch_k_out[idx_s]
        for bi in range(k):
            aS[bi][: ns * 3].reshape((ns, 3))[:] = a_sub[:, bi * 3 : (bi + 1) * 3]
            rS[bi][: ns * 9].reshape((ns, 9))[:] = r_sub[:, bi * 9 : (bi + 1) * 9]
            kS[bi][: ns * 9].reshape((ns, 9))[:] = k_sub[:, bi * 9 : (bi + 1) * 9]

        return True

    # ------------------------------------------------------------------
    # Core solver (L1158-1886)
    # ------------------------------------------------------------------

    @classmethod
    def solveCore(
        cls,
        n: int,
        k: int,
        topology: Topology,
        tSec: np.ndarray,
        extractHmd: Callable[[np.ndarray, np.ndarray, np.ndarray], None],
        extractTracker: Callable[[int, np.ndarray, np.ndarray, np.ndarray], bool],
        hasHandL: np.ndarray | None,
        handPosLFloat: np.ndarray | None,
        handPosLDouble: np.ndarray | None,
        hasHandR: np.ndarray | None,
        handPosRFloat: np.ndarray | None,
        handPosRDouble: np.ndarray | None,
        assignedRoles: np.ndarray | None,
        workspace: EvalWorkspace | None = None,
        pacer: CooperativePacer | None = None,
        paceEpoch: int = 0,
        paceEpochSource: Any = None,
    ) -> SwapEvalResult | None:
        zpScratch = workspace.zpScratch if workspace is not None else ZpFilterScratch()
        so3MtM9 = workspace.so3MtM9 if workspace is not None else np.zeros(9, dtype=np.float64)
        so3A9 = workspace.so3A9 if workspace is not None else np.zeros(9, dtype=np.float64)
        so3V9 = workspace.so3V9 if workspace is not None else np.zeros(9, dtype=np.float64)
        so3Eigs3 = workspace.so3Eigs3 if workspace is not None else np.zeros(3, dtype=np.float64)
        so3Tmp9 = workspace.so3Tmp9 if workspace is not None else np.zeros(9, dtype=np.float64)

        prep = cls._prepareHmdSubsampled(
            n=n,
            tSec=tSec,
            extractHmd=extractHmd,
            workspace=workspace,
            zpScratch=zpScratch,
            so3MtM9=so3MtM9,
            so3A9=so3A9,
            so3V9=so3V9,
            so3Eigs3=so3Eigs3,
            so3Tmp9=so3Tmp9,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )
        if prep is None:
            return None

        ns = prep.ns
        if ns < MIN_FIT_SAMPLES:
            return SwapEvalResult(
                cls._failResult(topology, f"Too few interior samples: {ns}"), 0.0, 0.0
            )

        idxList = prep.idxList
        dtS = prep.dtS
        useHmdMaskForImus = prep.useHmdMaskForImus
        ahS = prep.ahS
        khS = prep.khS
        phS = prep.phS
        rhS = prep.rhS
        vhS = prep.vhS
        pnkS = prep.pnkS

        if workspace is not None:
            workspace.ensureSubsampledTrackers(k, ns)
            aS = workspace.aS
            rS = workspace.rS
            kS = workspace.kS
            vS = workspace.vS
        else:
            aS = [np.empty(ns * 3, dtype=np.float64) for _ in range(k)]
            rS = [np.empty(ns * 9, dtype=np.float64) for _ in range(k)]
            kS = [np.empty(ns * 9, dtype=np.float64) for _ in range(k)]
            vS = [np.empty(ns, dtype=np.bool_) for _ in range(k)]

        if not cls._extractTrackersSubsampled(
            n=n,
            k=k,
            ns=ns,
            idxList=idxList,
            tSec=tSec,
            useHmdMaskForImus=useHmdMaskForImus,
            vhS=vhS,
            extractTracker=extractTracker,
            aS=aS,
            rS=rS,
            kS=kS,
            vS=vS,
            workspace=workspace,
            zpScratch=zpScratch,
            so3MtM9=so3MtM9,
            so3A9=so3A9,
            so3V9=so3V9,
            so3Eigs3=so3Eigs3,
            so3Tmp9=so3Tmp9,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        ):
            return None

        # 5. Floor-shift-invariant upright mask for gravity order penalty (with <10 fallback)
        # Kotlin BlindTrackerAutoId.solveCore upright mask -> vectorized NumPy
        phYBuf = workspace.phYBuf if workspace is not None else np.empty(ns, dtype=np.float64)
        ph_s2 = phS[: ns * 3].reshape((ns, 3))
        rh_s2 = rhS[: ns * 9].reshape((ns, 9))
        vh_s = vhS[:ns]
        phy_all = ph_s2[:, 1]
        rhy_all = rh_s2[:, 4]

        m_up_y = vh_s & (rhy_all >= HMD_UPRIGHT_Y_MIN)
        phYCount = int(np.count_nonzero(m_up_y))
        if phYCount >= 10:
            phYBuf[:phYCount] = phy_all[m_up_y]
        else:
            phYCount = int(np.count_nonzero(vh_s))
            if phYCount > 0:
                phYBuf[:phYCount] = phy_all[vh_s]
            else:
                phYCount = ns
                phYBuf[:phYCount] = phy_all

        IkMath.sortInPlace(phYBuf, phYCount)
        hyThr = IkMath.percentileSorted(phYBuf, phYCount, 85.0) - 0.12
        upS = workspace.upS if workspace is not None else np.empty(ns, dtype=np.bool_)
        up_mask = vh_s & (phy_all >= hyThr) & (rhy_all >= HMD_UPRIGHT_Y_MIN)
        nUp = int(np.count_nonzero(up_mask))
        if nUp < 10:
            if useHmdMaskForImus:
                up_mask = vh_s & (phy_all >= hyThr)
            else:
                up_mask = phy_all >= hyThr
            nUp = int(np.count_nonzero(up_mask))
        upS[:ns] = up_mask

        # 6. Pairwise SO(3) coupling + gravity order penalty
        pairWs = workspace if workspace is not None else EvalWorkspace()
        default_pair = _PairFit(False, 99.0, 9.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        pairFits: list[_PairFit] = [default_pair] * (k * k)
        costMat = np.full(k * k, 99.0, dtype=np.float64)
        normResMat = np.full(k * k, 9.9, dtype=np.float64)
        uDotG = np.zeros(k * k, dtype=np.float64)

        gMean = np.zeros((k, 3), dtype=np.float64)
        if nUp >= 10:
            for bi in range(k):
                r_arr = rS[bi][: ns * 9].reshape((ns, 9))
                # World +Y in sensor bi frame is row 1 of rS[bi] (cols 3, 4, 5)
                gMean[bi] = np.mean(r_arr[up_mask, 3:6], axis=0)

        for i in range(k):
            for j in range(i + 1, k):
                fit = cls._fitPairCoupling(
                    ns,
                    aS[i],
                    kS[i],
                    aS[j],
                    kS[j],
                    vS[i],
                    vS[j],
                    pairWs,
                    pacer,
                    paceEpoch,
                    paceEpochSource,
                )
                if fit is None:
                    return None
                pairFits[i * k + j] = fit
                pairFits[j * k + i] = _PairFit(
                    ok=fit.ok,
                    rms=fit.rms,
                    normRes=fit.normRes,
                    uiX=fit.ujX,
                    uiY=fit.ujY,
                    uiZ=fit.ujZ,
                    ujX=fit.uiX,
                    ujY=fit.uiY,
                    ujZ=fit.uiZ,
                    uSum=fit.uSum,
                    th=-fit.th,
                )
                if fit.ok:
                    cIj = fit.rms + 0.6 * fit.normRes + 0.35 * max(0.0, fit.uSum - 0.35)
                    costMat[i * k + j] = cIj
                    costMat[j * k + i] = cIj
                    normResMat[i * k + j] = fit.normRes
                    normResMat[j * k + i] = fit.normRes
                    if nUp >= 10:
                        uDotG[i * k + j] = (
                            fit.uiX * float(gMean[i, 0])
                            + fit.uiY * float(gMean[i, 1])
                            + fit.uiZ * float(gMean[i, 2])
                        )
                        uDotG[j * k + i] = (
                            fit.ujX * float(gMean[j, 0])
                            + fit.ujY * float(gMean[j, 1])
                            + fit.ujZ * float(gMean[j, 2])
                        )

        # 7. HMD coupling
        default_hmd = _HmdFit(False, 99.0, 9.9, 0.0, 0.0, 0.0, 0.0)
        hmdFits: list[_HmdFit] = [default_hmd] * k
        for i in range(k):
            hf = cls._fitHmdCoupling(
                ns,
                ahS,
                khS,
                aS[i],
                kS[i],
                vhS,
                vS[i],
                pairWs,
                pacer,
                paceEpoch,
                paceEpochSource,
            )
            if hf is None:
                return None
            hmdFits[i] = hf

        hmdCosts = np.empty(k, dtype=np.float64)
        for i in range(k):
            hf = hmdFits[i]
            if not hf.ok:
                hmdCosts[i] = 99.0
            else:
                hmdCosts[i] = hf.rms + 0.6 * hf.normRes + (1.0 if hf.uHmdY > 0.02 else 0.0)

        chestPrelim = 0
        for i in range(1, k):
            if hmdCosts[i] < hmdCosts[chestPrelim]:
                chestPrelim = i
        psiChPrelim = hmdFits[chestPrelim].th

        # 8. Active-motion hand sphere fit (9T with hands)
        hasArms = topology is Topology.T9
        default_hand = _HandFit(False, 99.0, 0.0)
        lhFits: list[_HandFit] = [default_hand] * k
        rhFits: list[_HandFit] = [default_hand] * k
        hasLhExc = False
        hasRhExc = False

        handPosL_src = (
            np.asarray(handPosLFloat, dtype=np.float64).ravel()
            if handPosLFloat is not None
            else (
                np.asarray(handPosLDouble, dtype=np.float64).ravel()
                if handPosLDouble is not None
                else None
            )
        )
        handPosR_src = (
            np.asarray(handPosRFloat, dtype=np.float64).ravel()
            if handPosRFloat is not None
            else (
                np.asarray(handPosRDouble, dtype=np.float64).ravel()
                if handPosRDouble is not None
                else None
            )
        )
        hasHandsL = hasHandL is not None and handPosL_src is not None
        hasHandsR = hasHandR is not None and handPosR_src is not None

        if hasArms and (hasHandsL or hasHandsR) and workspace is not None:
            workspace.ensureHands(ns)

        idx_s = idxList[:ns]

        if hasArms and hasHandsL and hasHandL is not None and handPosL_src is not None:
            lhPosS = workspace.lhPosS if workspace is not None else np.empty(ns * 3, dtype=np.float64)
            lhValidS = workspace.lhValidS if workspace is not None else np.empty(ns, dtype=np.bool_)
            hp_all = handPosL_src[: n * 3].reshape((n, 3))[idx_s]
            hp_norm2 = np.sum(hp_all * hp_all, axis=1)
            ok_l = vh_s & hasHandL[idx_s] & np.all(np.isfinite(hp_all), axis=1) & (hp_norm2 > 1e-8)
            lhValidS[:ns] = ok_l
            lh_dst = lhPosS[: ns * 3].reshape((ns, 3))
            lh_dst[ok_l] = hp_all[ok_l]
            validCountL = int(np.count_nonzero(ok_l))
            if validCountL >= MIN_HAND_FIT_SAMPLES:
                validI = workspace.handValidI if workspace is not None else np.empty(ns, dtype=np.bool_)
                for i in range(k):
                    validI[:ns] = ok_l & vS[i][:ns]
                    fit_h = cls._fitHandActiveSphere(
                        ns,
                        pnkS,
                        rS[chestPrelim],
                        rS[i],
                        lhPosS,
                        validI,
                        psiChPrelim,
                        dtS,
                        pairWs,
                        pacer,
                        paceEpoch,
                        paceEpochSource,
                    )
                    if fit_h is None:
                        return None
                    lhFits[i] = fit_h
                    if fit_h.ok and fit_h.excCm >= 6.0:
                        hasLhExc = True

        if hasArms and hasHandsR and hasHandR is not None and handPosR_src is not None:
            rhPosS = workspace.rhPosS if workspace is not None else np.empty(ns * 3, dtype=np.float64)
            rhValidS = workspace.rhValidS if workspace is not None else np.empty(ns, dtype=np.bool_)
            hp_all = handPosR_src[: n * 3].reshape((n, 3))[idx_s]
            hp_norm2 = np.sum(hp_all * hp_all, axis=1)
            ok_r = vh_s & hasHandR[idx_s] & np.all(np.isfinite(hp_all), axis=1) & (hp_norm2 > 1e-8)
            rhValidS[:ns] = ok_r
            rh_dst = rhPosS[: ns * 3].reshape((ns, 3))
            rh_dst[ok_r] = hp_all[ok_r]
            validCountR = int(np.count_nonzero(ok_r))
            if validCountR >= MIN_HAND_FIT_SAMPLES:
                validI = workspace.handValidI if workspace is not None else np.empty(ns, dtype=np.bool_)
                for i in range(k):
                    validI[:ns] = ok_r & vS[i][:ns]
                    fit_h = cls._fitHandActiveSphere(
                        ns,
                        pnkS,
                        rS[chestPrelim],
                        rS[i],
                        rhPosS,
                        validI,
                        psiChPrelim,
                        dtS,
                        pairWs,
                        pacer,
                        paceEpoch,
                        paceEpochSource,
                    )
                    if fit_h is None:
                        return None
                    rhFits[i] = fit_h
                    if fit_h.ok and fit_h.excCm >= 6.0:
                        hasRhExc = True

        # 9. Pruned DFS over topology tree
        slots = cls.slotsForTopology(topology)
        roleToLocal = np.full(IkDefaults.NUM_IMUS, -1, dtype=np.int32)
        for li in range(k):
            roleToLocal[int(slots[li])] = li
        orderRoles = np.array(
            [int(r) for r in _DFS_ORDER_ALL if roleToLocal[int(r)] >= 0],
            dtype=np.int32,
        )
        chL = int(roleToLocal[IkDefaults.IMU_CHEST])
        hpL = int(roleToLocal[IkDefaults.IMU_HIP])
        waL = int(roleToLocal[IkDefaults.IMU_WAIST])
        lthL = int(roleToLocal[IkDefaults.IMU_L_THIGH])
        rthL = int(roleToLocal[IkDefaults.IMU_R_THIGH])
        lshL = int(roleToLocal[IkDefaults.IMU_L_SHIN])
        rshL = int(roleToLocal[IkDefaults.IMU_R_SHIN])
        luaL = int(roleToLocal[IkDefaults.IMU_L_UA])
        ruaL = int(roleToLocal[IkDefaults.IMU_R_UA])

        # Exact Kotlin nested-swap tie-breaking order for sortedByHmd
        sortedByHmd = np.arange(k, dtype=np.int32)
        for i in range(k - 1):
            for j in range(i + 1, k):
                if hmdCosts[sortedByHmd[j]] < hmdCosts[sortedByHmd[i]]:
                    tmp = int(sortedByHmd[i])
                    sortedByHmd[i] = sortedByHmd[j]
                    sortedByHmd[j] = tmp
        nTopHmd = min(4, k)

        bestScore = 1e18
        bestAssign = np.zeros(k, dtype=np.int32)
        bestAssignList: list[int] = [0] * k
        assign: list[int] = [-1] * k
        used: list[bool] = [False] * k
        dfsNodes = 0
        dfsAborted = False

        # Precompute exact 0-ULP edge costs in plain Python lists for tight DFS recursion (k <= 9)
        hmd_costs_f = hmdCosts
        cost_mat_f = costMat
        udotg_f = uDotG
        imu_chest = IkDefaults.IMU_CHEST
        imu_waist = IkDefaults.IMU_WAIST
        imu_hip = IkDefaults.IMU_HIP
        imu_l_th = IkDefaults.IMU_L_THIGH
        imu_r_th = IkDefaults.IMU_R_THIGH
        imu_l_sh = IkDefaults.IMU_L_SHIN
        imu_r_sh = IkDefaults.IMU_R_SHIN
        imu_l_ua = IkDefaults.IMU_L_UA
        imu_r_ua = IkDefaults.IMU_R_UA

        chest_cost: list[float] = [float(hmd_costs_f[bi]) * 1.4 for bi in range(k)]
        grav_cost: list[list[float]] = []
        arm_cost: list[list[float]] = []
        zero_cost: list[list[float]] = [[0.0] * k for _ in range(k)]
        has_hand_exc = bool(hasLhExc or hasRhExc)
        hand_pen: list[float] = [0.0] * k
        if has_hand_exc:
            for bi in range(k):
                scL = lhFits[bi].stdCm if hasLhExc else 99.0
                scR = rhFits[bi].stdCm if hasRhExc else 99.0
                hand_pen[bi] = 0.12 * min(30.0, min(scL, scR))
        for par in range(k):
            g_row: list[float] = []
            a_row: list[float] = []
            par_off = par * k
            for bi in range(k):
                base_c = float(cost_mat_f[par_off + bi])
                gc = base_c
                if udotg_f[par_off + bi] > 0.02:
                    gc += 0.35
                if udotg_f[bi * k + par] < -0.02:
                    gc += 0.35
                g_row.append(gc)
                a_row.append(base_c + hand_pen[bi] if has_hand_exc else base_c)
            grav_cost.append(g_row)
            arm_cost.append(a_row)

        sorted_hmd_top: tuple[int, ...] = tuple(int(sortedByHmd[ci]) for ci in range(nTopHmd))
        all_bi: tuple[int, ...] = tuple(range(k))
        depth_rl: list[int] = []
        depth_par_rl: list[int] = []
        depth_sym_rl: list[int] = []
        depth_is_chest: list[bool] = []
        depth_table: list[list[list[float]]] = []
        for d_i in range(k):
            rId = int(orderRoles[d_i])
            depth_rl.append(int(roleToLocal[rId]))
            if rId == imu_chest:
                depth_is_chest.append(True)
                depth_par_rl.append(-1)
                depth_sym_rl.append(-1)
                depth_table.append(zero_cost)
            else:
                depth_is_chest.append(False)
                if rId == imu_waist:
                    depth_par_rl.append(chL)
                    depth_sym_rl.append(-1)
                    depth_table.append(grav_cost)
                elif rId == imu_hip:
                    depth_par_rl.append(waL if waL >= 0 else chL)
                    depth_sym_rl.append(-1)
                    depth_table.append(grav_cost)
                elif rId == imu_l_th:
                    depth_par_rl.append(hpL)
                    depth_sym_rl.append(-1)
                    depth_table.append(grav_cost)
                elif rId == imu_r_th:
                    depth_par_rl.append(hpL)
                    depth_sym_rl.append(lthL)
                    depth_table.append(grav_cost)
                elif rId == imu_l_sh:
                    depth_par_rl.append(lthL)
                    depth_sym_rl.append(-1)
                    depth_table.append(grav_cost)
                elif rId == imu_r_sh:
                    depth_par_rl.append(rthL)
                    depth_sym_rl.append(-1)
                    depth_table.append(grav_cost)
                elif rId == imu_l_ua:
                    depth_par_rl.append(chL)
                    depth_sym_rl.append(-1)
                    depth_table.append(arm_cost)
                elif rId == imu_r_ua:
                    depth_par_rl.append(chL)
                    depth_sym_rl.append(luaL)
                    depth_table.append(arm_cost)
                else:
                    depth_par_rl.append(-1)
                    depth_sym_rl.append(-1)
                    depth_table.append(zero_cost)

        has_pacer = pacer is not None

        def dfs(depth: int, curSc: float) -> None:
            nonlocal bestScore, dfsNodes, dfsAborted
            if dfsAborted:
                return
            if has_pacer:
                dfsNodes += 1
                if (dfsNodes & 63) == 0 and _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
                    dfsAborted = True
                    return
            if curSc >= bestScore:
                return
            if depth == k:
                bestScore = curSc
                bestAssignList[:] = assign
                return
            rL = depth_rl[depth]
            if depth_is_chest[depth]:
                for bi in sorted_hmd_top:
                    if used[bi]:
                        continue
                    nxtSc = curSc + chest_cost[bi]
                    if nxtSc >= bestScore:
                        continue
                    used[bi] = True
                    assign[rL] = bi
                    dfs(depth + 1, nxtSc)
                    used[bi] = False
                    assign[rL] = -1
            else:
                par_rl = depth_par_rl[depth]
                cost_row = depth_table[depth][assign[par_rl]] if par_rl >= 0 else zero_cost[0]
                sym_rl = depth_sym_rl[depth]
                min_bi = assign[sym_rl] if sym_rl >= 0 else 0
                for bi in all_bi:
                    if bi < min_bi or used[bi]:
                        continue
                    nxtSc = curSc + cost_row[bi]
                    if nxtSc >= bestScore:
                        continue
                    used[bi] = True
                    assign[rL] = bi
                    dfs(depth + 1, nxtSc)
                    used[bi] = False
                    assign[rL] = -1

        dfs(0, 0.0)
        if dfsAborted:
            return None
        bestAssign[:] = bestAssignList

        # 10. Precompute HMD yaw & right-axis trajectory for symmetry breaking
        # Kotlin BlindTrackerAutoId.solveCore HMD right axis -> IkMath.hmdYawRadFromMat3 batch
        pairWs.ensureTurnLock(ns)
        xRightHmd = pairWs.xRightHmd
        rh_s3 = rhS[: ns * 9].reshape((ns, 3, 3))
        hy_arr = np.asarray(IkMath.hmdYawRadFromMat3(rh_s3), dtype=np.float64)
        xr_2d = xRightHmd[: ns * 3].reshape((ns, 3))
        xr_2d[:, 0] = np.cos(hy_arr)
        xr_2d[:, 1] = 0.0
        xr_2d[:, 2] = -np.sin(hy_arr)

        bHip = int(bestAssign[hpL])
        bCh = int(bestAssign[chL])
        psiCh = hmdFits[bCh].th
        if waL >= 0:
            bWa = int(bestAssign[waL])
            psiHip = psiCh + pairFits[bCh * k + bWa].th + pairFits[bWa * k + bHip].th
        else:
            psiHip = psiCh + pairFits[bCh * k + bHip].th

        # Turning L/R symmetry lock for legs
        bThA = int(bestAssign[lthL])
        bThB = int(bestAssign[rthL])
        bShA = int(bestAssign[lshL])
        bShB = int(bestAssign[rshL])
        legEval = cls._evalLegTurningLock(
            ns=ns,
            k=k,
            bHip=bHip,
            bThL=bThA,
            bThR=bThB,
            psiHip=psiHip,
            rS=rS,
            kS=kS,
            aS=aS,
            vS=vS,
            vhS=vhS,
            phS=phS,
            rhS=rhS,
            hyThr=hyThr,
            xRightHmd=xRightHmd,
            pairFits=pairFits,
            ws=pairWs,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )
        if legEval is None:
            return None
        wSignedCmOut = legEval.wSignedCm
        snrLrOut = legEval.snrLr
        if legEval.scoreBIsRight < 0.0:
            bestAssign[lthL] = bThB
            bestAssign[rthL] = bThA
            bestAssign[lshL] = bShB
            bestAssign[rshL] = bShA
            wSignedCmOut = -wSignedCmOut

        # Shoulder turning lock + active hand-sphere lock for arms (9T)
        wUaCmOut = 0.0
        snrUaOut = 0.0
        armLrConfidentOut = False
        if hasArms:
            bUaA = int(bestAssign[luaL])
            bUaB = int(bestAssign[ruaL])
            armEval = cls._evalArmTurningLock(
                ns=ns,
                k=k,
                bCh=bCh,
                bUaL=bUaA,
                bUaR=bUaB,
                psiCh=psiCh,
                rS=rS,
                kS=kS,
                aS=aS,
                vS=vS,
                vhS=vhS,
                phS=phS,
                rhS=rhS,
                hyThr=hyThr,
                xRightHmd=xRightHmd,
                pairFits=pairFits,
                ws=pairWs,
                pacer=pacer,
                paceEpoch=paceEpoch,
                paceEpochSource=paceEpochSource,
            )
            if armEval is None:
                return None
            wUaCmOut = armEval.wUaCm
            snrUaOut = armEval.snrUa

            handMarginAB = 0.0
            minHandStd = 99.0
            if hasLhExc:
                handMarginAB += lhFits[bUaB].stdCm - lhFits[bUaA].stdCm
                minHandStd = min(minHandStd, min(lhFits[bUaA].stdCm, lhFits[bUaB].stdCm))
            if hasRhExc:
                handMarginAB += rhFits[bUaA].stdCm - rhFits[bUaB].stdCm
                minHandStd = min(minHandStd, min(rhFits[bUaA].stdCm, rhFits[bUaB].stdCm))
            strongShoulderTurn = (
                snrUaOut >= SWAP_SNR_UA_MIN and abs(wUaCmOut) >= SWAP_W_UA_MIN_CM
            )
            strongHandSphere = (
                (hasLhExc or hasRhExc) and minHandStd < 6.0 and abs(handMarginAB) > 0.5
            )
            armLrConfidentOut = strongShoulderTurn or strongHandSphere
            if strongShoulderTurn:
                swapArms = wUaCmOut < 0.0
            elif strongHandSphere:
                swapArms = handMarginAB < 0.0
            else:
                swapArms = wUaCmOut < 0.0
            if swapArms:
                bestAssign[luaL] = bUaB
                bestAssign[ruaL] = bUaA
                wUaCmOut = -wUaCmOut

        # 11. Build physics tree score definition (top-down anatomical edges matching DFS)
        edgeUList: list[int] = []
        edgeVList: list[int] = []
        edgeGravList: list[bool] = []
        if waL >= 0:
            edgeUList.extend((chL, waL))
            edgeVList.extend((waL, hpL))
            edgeGravList.extend((True, True))
        else:
            edgeUList.append(chL)
            edgeVList.append(hpL)
            edgeGravList.append(True)
        edgeUList.extend((hpL, hpL, lthL, rthL))
        edgeVList.extend((lthL, rthL, lshL, rshL))
        edgeGravList.extend((True, True, True, True))
        if hasArms:
            edgeUList.extend((chL, chL))
            edgeVList.extend((luaL, ruaL))
            edgeGravList.extend((False, False))

        nTreeEdges = len(edgeUList)
        treeEdgeU = np.array(edgeUList, dtype=np.int32)
        treeEdgeV = np.array(edgeVList, dtype=np.int32)
        treeEdgeGrav = np.array(edgeGravList, dtype=np.bool_)

        bestTreeScore = cls._physTreeScore(
            aByRl=bestAssign,
            k=k,
            chL=chL,
            hasArms=hasArms,
            luaL=luaL,
            ruaL=ruaL,
            hasLhExc=hasLhExc,
            hasRhExc=hasRhExc,
            nTreeEdges=nTreeEdges,
            treeEdgeU=treeEdgeU,
            treeEdgeV=treeEdgeV,
            treeEdgeGrav=treeEdgeGrav,
            hmdCosts=hmdCosts,
            costMat=costMat,
            uDotG=uDotG,
            lhFits=lhFits,
            rhFits=rhFits,
        )

        # 12. Predicted role per blind tracker & BoneTiers
        predictedRoles = np.zeros(k, dtype=np.int32)
        for rl in range(k):
            predictedRoles[int(bestAssign[rl])] = int(slots[rl])
        boneTiers = [cls.roleToBoneTier(int(predictedRoles[bi])) for bi in range(k)]

        # 13. Swap verification when assignedRoles is provided
        swapCandidates: list[SwapCandidate] = []
        bestReportedGap = 0.0
        bestReportedNormResDrop = 0.0
        reportedAssignedTreeScore = math.nan
        reportedSnrLr = snrLrOut
        reportedWSignedCm = wSignedCmOut
        reportedSnrUa = snrUaOut
        reportedWUaCm = wUaCmOut

        if assignedRoles is not None and len(assignedRoles) == k:
            swapMetrics = np.array(
                [
                    bestReportedGap,
                    bestReportedNormResDrop,
                    reportedAssignedTreeScore,
                    reportedSnrLr,
                    reportedWSignedCm,
                    reportedSnrUa,
                    reportedWUaCm,
                ],
                dtype=np.float64,
            )
            verifyOk = cls._verifyAssignedSwapCandidates(
                assignedRoles=np.asarray(assignedRoles, dtype=np.int32),
                ns=ns,
                k=k,
                roleToLocal=roleToLocal,
                bestAssign=bestAssign,
                chL=chL,
                waL=waL,
                hpL=hpL,
                lthL=lthL,
                rthL=rthL,
                lshL=lshL,
                rshL=rshL,
                luaL=luaL,
                ruaL=ruaL,
                bCh=bCh,
                hasArms=hasArms,
                hasLhExc=hasLhExc,
                hasRhExc=hasRhExc,
                nTreeEdges=nTreeEdges,
                treeEdgeU=treeEdgeU,
                treeEdgeV=treeEdgeV,
                treeEdgeGrav=treeEdgeGrav,
                hmdFits=hmdFits,
                hmdCosts=hmdCosts,
                pairFits=pairFits,
                costMat=costMat,
                normResMat=normResMat,
                uDotG=uDotG,
                lhFits=lhFits,
                rhFits=rhFits,
                rS=rS,
                kS=kS,
                aS=aS,
                vS=vS,
                vhS=vhS,
                phS=phS,
                rhS=rhS,
                hyThr=hyThr,
                xRightHmd=xRightHmd,
                pairWs=pairWs,
                pacer=pacer,
                paceEpoch=paceEpoch,
                paceEpochSource=paceEpochSource,
                outSwapCandidates=swapCandidates,
                outMetrics7=swapMetrics,
            )
            if not verifyOk:
                return None
            bestReportedGap = float(swapMetrics[0])
            bestReportedNormResDrop = float(swapMetrics[1])
            reportedAssignedTreeScore = float(swapMetrics[2])
            reportedSnrLr = float(swapMetrics[3])
            reportedWSignedCm = float(swapMetrics[4])
            reportedSnrUa = float(swapMetrics[5])
            reportedWUaCm = float(swapMetrics[6])

        lrConfident = reportedSnrLr >= SNR_LR_CONFIDENT
        promptMsg = PROMPT_LOW_TURN if not lrConfident else None

        result = AutoIdResult(
            ok=True,
            topology=topology,
            predictedRoles=predictedRoles,
            boneTiers=boneTiers,
            lrConfident=lrConfident,
            armLrConfident=armLrConfidentOut,
            snrLr=reportedSnrLr,
            wSignedCm=reportedWSignedCm,
            snrUa=reportedSnrUa,
            wUaCm=reportedWUaCm,
            treeScore=bestTreeScore,
            promptMessage=promptMsg,
            swapCandidates=swapCandidates,
        )
        return SwapEvalResult(
            autoId=result,
            bestTreeGap=bestReportedGap,
            bestNormResDrop=bestReportedNormResDrop,
            assignedTreeScore=reportedAssignedTreeScore,
        )

    # ------------------------------------------------------------------
    # Tree scoring & swap verification (L1888-2336)
    # ------------------------------------------------------------------

    @staticmethod
    def _physTreeScore(
        aByRl: np.ndarray,
        k: int,
        chL: int,
        hasArms: bool,
        luaL: int,
        ruaL: int,
        hasLhExc: bool,
        hasRhExc: bool,
        nTreeEdges: int,
        treeEdgeU: np.ndarray,
        treeEdgeV: np.ndarray,
        treeEdgeGrav: np.ndarray,
        hmdCosts: np.ndarray,
        costMat: np.ndarray,
        uDotG: np.ndarray,
        lhFits: list[_HandFit],
        rhFits: list[_HandFit],
    ) -> float:
        chB = int(aByRl[chL])
        sVal = -1.5 * min(12.0, float(hmdCosts[chB]))
        for ei in range(nTreeEdges):
            bu = int(aByRl[int(treeEdgeU[ei])])
            bv = int(aByRl[int(treeEdgeV[ei])])
            cClamped = min(12.0, float(costMat[bu * k + bv]))
            sVal -= 2.5 * math.log1p(cClamped)
            if bool(treeEdgeGrav[ei]) and float(uDotG[bu * k + bv]) > 0.02:
                sVal -= 0.50
        if hasArms:
            luB = int(aByRl[luaL])
            ruB = int(aByRl[ruaL])
            if hasLhExc:
                sVal -= 0.30 * min(30.0, lhFits[luB].stdCm)
            if hasRhExc:
                sVal -= 0.30 * min(30.0, rhFits[ruB].stdCm)
        return sVal

    @staticmethod
    def _maxAffectedNormResDrop(
        aCur: np.ndarray,
        aAlt: np.ndarray,
        rlA: int,
        rlB: int,
        k: int,
        chL: int,
        nTreeEdges: int,
        treeEdgeU: np.ndarray,
        treeEdgeV: np.ndarray,
        hmdFits: list[_HmdFit],
        normResMat: np.ndarray,
    ) -> float:
        maxDrop = -99.0
        if rlA == chL or rlB == chL:
            hfCur = hmdFits[int(aCur[chL])]
            hfAlt = hmdFits[int(aAlt[chL])]
            nrCur = min(4.0, hfCur.normRes) if hfCur.ok else 4.0
            nrAlt = min(4.0, hfAlt.normRes) if hfAlt.ok else 4.0
            maxDrop = max(maxDrop, nrCur - nrAlt)
        for ei in range(nTreeEdges):
            uL = int(treeEdgeU[ei])
            vL = int(treeEdgeV[ei])
            if uL == rlA or vL == rlA or uL == rlB or vL == rlB:
                nrCur = min(4.0, float(normResMat[int(aCur[uL]) * k + int(aCur[vL])]))
                nrAlt = min(4.0, float(normResMat[int(aAlt[uL]) * k + int(aAlt[vL])]))
                maxDrop = max(maxDrop, nrCur - nrAlt)
        return maxDrop if maxDrop > -90.0 else 0.0

    @staticmethod
    def _countGravityViolations(
        aByRl: np.ndarray,
        k: int,
        nTreeEdges: int,
        treeEdgeU: np.ndarray,
        treeEdgeV: np.ndarray,
        treeEdgeGrav: np.ndarray,
        uDotG: np.ndarray,
    ) -> int:
        cnt = 0
        for ei in range(nTreeEdges):
            if bool(treeEdgeGrav[ei]):
                bu = int(aByRl[int(treeEdgeU[ei])])
                bv = int(aByRl[int(treeEdgeV[ei])])
                if float(uDotG[bu * k + bv]) > 0.02:
                    cnt += 1
                if float(uDotG[bv * k + bu]) < -0.02:
                    cnt += 1
        return cnt

    @classmethod
    def _verifyAssignedSwapCandidates(
        cls,
        assignedRoles: np.ndarray,
        ns: int,
        k: int,
        roleToLocal: np.ndarray,
        bestAssign: np.ndarray,
        chL: int,
        waL: int,
        hpL: int,
        lthL: int,
        rthL: int,
        lshL: int,
        rshL: int,
        luaL: int,
        ruaL: int,
        bCh: int,
        hasArms: bool,
        hasLhExc: bool,
        hasRhExc: bool,
        nTreeEdges: int,
        treeEdgeU: np.ndarray,
        treeEdgeV: np.ndarray,
        treeEdgeGrav: np.ndarray,
        hmdFits: list[_HmdFit],
        hmdCosts: np.ndarray,
        pairFits: list[_PairFit],
        costMat: np.ndarray,
        normResMat: np.ndarray,
        uDotG: np.ndarray,
        lhFits: list[_HandFit],
        rhFits: list[_HandFit],
        rS: list[np.ndarray],
        kS: list[np.ndarray],
        aS: list[np.ndarray],
        vS: list[np.ndarray],
        vhS: np.ndarray,
        phS: np.ndarray,
        rhS: np.ndarray,
        hyThr: float,
        xRightHmd: np.ndarray,
        pairWs: EvalWorkspace,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
        outSwapCandidates: list[SwapCandidate],
        outMetrics7: np.ndarray,
    ) -> bool:
        invAssigned = np.full(k, -1, dtype=np.int32)
        validAssigned = True
        for bi in range(k):
            r = int(assignedRoles[bi])
            rl = int(roleToLocal[r]) if 0 <= r < IkDefaults.NUM_IMUS else -1
            if rl < 0 or int(invAssigned[rl]) >= 0:
                validAssigned = False
                break
            invAssigned[rl] = bi
        if not validAssigned:
            return True

        scAssigned = cls._physTreeScore(
            aByRl=invAssigned,
            k=k,
            chL=chL,
            hasArms=hasArms,
            luaL=luaL,
            ruaL=ruaL,
            hasLhExc=hasLhExc,
            hasRhExc=hasRhExc,
            nTreeEdges=nTreeEdges,
            treeEdgeU=treeEdgeU,
            treeEdgeV=treeEdgeV,
            treeEdgeGrav=treeEdgeGrav,
            hmdCosts=hmdCosts,
            costMat=costMat,
            uDotG=uDotG,
            lhFits=lhFits,
            rhFits=rhFits,
        )
        outMetrics7[2] = scAssigned
        gravViolAssigned = cls._countGravityViolations(
            aByRl=invAssigned,
            k=k,
            nTreeEdges=nTreeEdges,
            treeEdgeU=treeEdgeU,
            treeEdgeV=treeEdgeV,
            treeEdgeGrav=treeEdgeGrav,
            uDotG=uDotG,
        )

        # Evaluate L/R turning locks directly on the assigned thigh & arm trackers
        bHipUse = int(bestAssign[hpL])
        if waL >= 0:
            bWaUse = int(bestAssign[waL])
            psiHipUse = (
                hmdFits[bCh].th
                + pairFits[bCh * k + bWaUse].th
                + pairFits[bWaUse * k + bHipUse].th
            )
        else:
            psiHipUse = hmdFits[bCh].th + pairFits[bCh * k + bHipUse].th

        legAssignedEval = cls._evalLegTurningLock(
            ns=ns,
            k=k,
            bHip=bHipUse,
            bThL=int(invAssigned[lthL]),
            bThR=int(invAssigned[rthL]),
            psiHip=psiHipUse,
            rS=rS,
            kS=kS,
            aS=aS,
            vS=vS,
            vhS=vhS,
            phS=phS,
            rhS=rhS,
            hyThr=hyThr,
            xRightHmd=xRightHmd,
            pairFits=pairFits,
            ws=pairWs,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )
        if legAssignedEval is None:
            return False
        reportedSnrLr = legAssignedEval.snrLr
        reportedWSignedCm = legAssignedEval.wSignedCm
        outMetrics7[3] = reportedSnrLr
        outMetrics7[4] = reportedWSignedCm

        reportedSnrUa = float(outMetrics7[5])
        reportedWUaCm = float(outMetrics7[6])
        armHandMarginAssigned = 0.0
        armMinHandStd = 99.0
        if hasArms:
            armAssignedEval = cls._evalArmTurningLock(
                ns=ns,
                k=k,
                bCh=bCh,
                bUaL=int(invAssigned[luaL]),
                bUaR=int(invAssigned[ruaL]),
                psiCh=hmdFits[bCh].th,
                rS=rS,
                kS=kS,
                aS=aS,
                vS=vS,
                vhS=vhS,
                phS=phS,
                rhS=rhS,
                hyThr=hyThr,
                xRightHmd=xRightHmd,
                pairFits=pairFits,
                ws=pairWs,
                pacer=pacer,
                paceEpoch=paceEpoch,
                paceEpochSource=paceEpochSource,
            )
            if armAssignedEval is None:
                return False
            reportedSnrUa = armAssignedEval.snrUa
            reportedWUaCm = armAssignedEval.wUaCm
            outMetrics7[5] = reportedSnrUa
            outMetrics7[6] = reportedWUaCm
            if hasLhExc:
                armHandMarginAssigned += (
                    lhFits[int(invAssigned[ruaL])].stdCm - lhFits[int(invAssigned[luaL])].stdCm
                )
                armMinHandStd = min(
                    armMinHandStd,
                    min(
                        lhFits[int(invAssigned[luaL])].stdCm,
                        lhFits[int(invAssigned[ruaL])].stdCm,
                    ),
                )
            if hasRhExc:
                armHandMarginAssigned += (
                    rhFits[int(invAssigned[luaL])].stdCm - rhFits[int(invAssigned[ruaL])].stdCm
                )
                armMinHandStd = min(
                    armMinHandStd,
                    min(
                        rhFits[int(invAssigned[luaL])].stdCm,
                        rhFits[int(invAssigned[ruaL])].stdCm,
                    ),
                )

        sameThighPair = (
            int(invAssigned[lthL]) == int(bestAssign[lthL])
            and int(invAssigned[rthL]) == int(bestAssign[rthL])
        ) or (
            int(invAssigned[lthL]) == int(bestAssign[rthL])
            and int(invAssigned[rthL]) == int(bestAssign[lthL])
        )
        sameArmPair = hasArms and (
            (
                int(invAssigned[luaL]) == int(bestAssign[luaL])
                and int(invAssigned[ruaL]) == int(bestAssign[ruaL])
            )
            or (
                int(invAssigned[luaL]) == int(bestAssign[ruaL])
                and int(invAssigned[ruaL]) == int(bestAssign[luaL])
            )
        )

        checkPairs: list[tuple[int, int]] = [
            (IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH),
            (IkDefaults.IMU_L_SHIN, IkDefaults.IMU_R_SHIN),
            (IkDefaults.IMU_HIP, IkDefaults.IMU_CHEST),
        ]
        if waL >= 0:
            checkPairs.append((IkDefaults.IMU_HIP, IkDefaults.IMU_WAIST))
            checkPairs.append((IkDefaults.IMU_WAIST, IkDefaults.IMU_CHEST))
        if hasArms:
            checkPairs.append((IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA))
        checkPairs.append((IkDefaults.IMU_L_THIGH, IkDefaults.IMU_L_SHIN))
        checkPairs.append((IkDefaults.IMU_R_THIGH, IkDefaults.IMU_R_SHIN))

        bestReportedGap = float(outMetrics7[0])
        bestReportedNormResDrop = float(outMetrics7[1])
        lthRthTriggered = False
        thighConfirmedRight = (
            reportedSnrLr >= SNR_LR_CONFIDENT and reportedWSignedCm > SWAP_W_SIGNED_MIN_CM
        )
        shoulderConfirmedRight = (
            reportedSnrUa >= 12.0 and reportedWUaCm > SWAP_W_UA_MIN_CM
        )
        shinsMatchBest = (
            int(invAssigned[lshL]) == int(bestAssign[lshL])
            and int(invAssigned[rshL]) == int(bestAssign[rshL])
        )
        candWork = invAssigned.copy()

        for ra0, rb0 in checkPairs:
            ra = min(ra0, rb0)
            rb = max(ra0, rb0)
            rlA = int(roleToLocal[ra])
            rlB = int(roleToLocal[rb])
            if rlA < 0 or rlB < 0:
                continue

            candWork[:] = invAssigned
            candWork[rlA] = invAssigned[rlB]
            candWork[rlB] = invAssigned[rlA]

            scAlt = cls._physTreeScore(
                aByRl=candWork,
                k=k,
                chL=chL,
                hasArms=hasArms,
                luaL=luaL,
                ruaL=ruaL,
                hasLhExc=hasLhExc,
                hasRhExc=hasRhExc,
                nTreeEdges=nTreeEdges,
                treeEdgeU=treeEdgeU,
                treeEdgeV=treeEdgeV,
                treeEdgeGrav=treeEdgeGrav,
                hmdCosts=hmdCosts,
                costMat=costMat,
                uDotG=uDotG,
                lhFits=lhFits,
                rhFits=rhFits,
            )
            gap = scAlt - scAssigned
            normResDrop = cls._maxAffectedNormResDrop(
                aCur=invAssigned,
                aAlt=candWork,
                rlA=rlA,
                rlB=rlB,
                k=k,
                chL=chL,
                nTreeEdges=nTreeEdges,
                treeEdgeU=treeEdgeU,
                treeEdgeV=treeEdgeV,
                hmdFits=hmdFits,
                normResMat=normResMat,
            )
            if gap > bestReportedGap:
                bestReportedGap = gap
                bestReportedNormResDrop = normResDrop

            label = f"{cls.roleLabel(ra)}<->{cls.roleLabel(rb)}"
            if ra == IkDefaults.IMU_L_THIGH and rb == IkDefaults.IMU_R_THIGH:
                lrLock = (
                    sameThighPair
                    and reportedSnrLr >= SNR_LR_CONFIDENT
                    and reportedWSignedCm < -SWAP_W_SIGNED_MIN_CM
                    and gap >= SWAP_TURN_TREE_GAP_FLOOR
                )
                treeSwap = (
                    gap >= SWAP_TREE_GAP_MIN
                    and normResDrop >= SWAP_NORM_RES_DROP_MIN
                    and not (thighConfirmedRight and not shinsMatchBest)
                )
                if lrLock or treeSwap:
                    lthRthTriggered = True
                    if lrLock:
                        reason = (
                            f"Turning L/R lock (snrLr={reportedSnrLr:.1f}, "
                            f"wSigned={reportedWSignedCm:.1f} cm, treeGap={gap:.2f})"
                        )
                    else:
                        reason = (
                            f"Kinematic tree gap={gap:.2f}, normResDrop={normResDrop:.2f}"
                        )
                    outSwapCandidates.append(SwapCandidate(ra, rb, label, gap, reason))
            elif ra == IkDefaults.IMU_L_SHIN and rb == IkDefaults.IMU_R_SHIN:
                pairedFullLegSwap = (
                    lthRthTriggered
                    and int(invAssigned[lshL]) == int(bestAssign[rshL])
                    and int(invAssigned[rshL]) == int(bestAssign[lshL])
                )
                treeSwap = (
                    gap >= SWAP_TREE_GAP_MIN
                    and normResDrop >= SWAP_NORM_RES_DROP_MIN
                    and not (lthRthTriggered and shinsMatchBest)
                )
                if treeSwap or pairedFullLegSwap:
                    if pairedFullLegSwap:
                        reason = (
                            f"Paired full-leg L/R swap with thighs (snrLr={reportedSnrLr:.1f})"
                        )
                    else:
                        reason = (
                            f"Kinematic tree gap={gap:.2f}, normResDrop={normResDrop:.2f}"
                        )
                    outSwapCandidates.append(SwapCandidate(ra, rb, label, gap, reason))
            elif ra == IkDefaults.IMU_L_UA and rb == IkDefaults.IMU_R_UA:
                shoulderLock = (
                    sameArmPair
                    and reportedSnrUa >= SWAP_SNR_UA_MIN
                    and reportedWUaCm < -SWAP_W_UA_MIN_CM
                    and gap >= SWAP_TURN_TREE_GAP_FLOOR
                )
                handSphereLock = (
                    sameArmPair
                    and (not shoulderConfirmedRight)
                    and (hasLhExc or hasRhExc)
                    and armMinHandStd < 6.0
                    and armHandMarginAssigned < -0.5
                    and gap >= 0.35
                    and normResDrop >= SWAP_ARM_HAND_NORM_DROP_MIN
                )
                if shoulderLock or handSphereLock:
                    if shoulderLock:
                        reason = (
                            f"Shoulder turning lock (snrUa={reportedSnrUa:.1f}, "
                            f"wUa={reportedWUaCm:.1f} cm, treeGap={gap:.2f})"
                        )
                    else:
                        reason = (
                            f"Active hand-sphere L/R mismatch (minStd={armMinHandStd:.2f} cm, "
                            f"treeGap={gap:.2f})"
                        )
                    outSwapCandidates.append(SwapCandidate(ra, rb, label, gap, reason))
            elif ra == IkDefaults.IMU_HIP and rb == IkDefaults.IMU_WAIST:
                gravImproved = (
                    cls._countGravityViolations(
                        aByRl=candWork,
                        k=k,
                        nTreeEdges=nTreeEdges,
                        treeEdgeU=treeEdgeU,
                        treeEdgeV=treeEdgeV,
                        treeEdgeGrav=treeEdgeGrav,
                        uDotG=uDotG,
                    )
                    < gravViolAssigned
                )
                if (gap >= SWAP_TREE_GAP_MIN and normResDrop >= SWAP_NORM_RES_DROP_MIN) or (
                    gap >= SWAP_HIP_WAIST_GAP_MIN and gravImproved
                ):
                    grav_str = "true" if gravImproved else "false"
                    reason = (
                        f"Kinematic tree gap={gap:.2f}, normResDrop={normResDrop:.2f}, "
                        f"gravImproved={grav_str}"
                    )
                    outSwapCandidates.append(SwapCandidate(ra, rb, label, gap, reason))
            else:
                gravImproved = (
                    cls._countGravityViolations(
                        aByRl=candWork,
                        k=k,
                        nTreeEdges=nTreeEdges,
                        treeEdgeU=treeEdgeU,
                        treeEdgeV=treeEdgeV,
                        treeEdgeGrav=treeEdgeGrav,
                        uDotG=uDotG,
                    )
                    < gravViolAssigned
                )
                clearDrop = gap >= SWAP_TREE_GAP_MIN and normResDrop >= SWAP_NORM_RES_DROP_MIN
                strongGapConfirm = gap >= SWAP_STRONG_TREE_GAP_MIN and (
                    normResDrop >= SWAP_STRONG_NORM_RES_DROP_MIN or gravImproved
                )
                if clearDrop or strongGapConfirm:
                    reason = f"Kinematic tree gap={gap:.2f}, normResDrop={normResDrop:.2f}"
                    outSwapCandidates.append(SwapCandidate(ra, rb, label, gap, reason))

        if len(outSwapCandidates) > 1:
            outSwapCandidates.sort(key=lambda c: c.gapScore, reverse=True)
        outMetrics7[0] = bestReportedGap
        outMetrics7[1] = bestReportedNormResDrop
        return True

    # ------------------------------------------------------------------
    # Turning-lock symmetry breakers (L2338-2735)
    # ------------------------------------------------------------------

    @classmethod
    def _evalTurningLockCommon(
        cls,
        ns: int,
        k: int,
        bParent: int,
        bLeft: int,
        bRight: int,
        psiParent: float,
        rS: list[np.ndarray],
        kS: list[np.ndarray],
        aS: list[np.ndarray],
        vS: list[np.ndarray],
        vhS: np.ndarray,
        phS: np.ndarray,
        rhS: np.ndarray,
        hyThr: float,
        xRightHmd: np.ndarray,
        pairFits: list[_PairFit],
        ws: EvalWorkspace,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
    ) -> tuple[float, float, float] | None:
        """Shared vectorized turning-lock core for legs and arms (exact match L2360-2730)."""
        # Kotlin BlindTrackerAutoId.evalLegTurningLock / evalArmTurningLock -> vectorized NumPy IRLS
        ws.ensureTurnLock(ns)
        fitL = pairFits[bParent * k + bLeft]
        fitR = pairFits[bParent * k + bRight]
        psiL = psiParent + fitL.th
        psiR = psiParent + fitR.th

        cP = math.cos(psiParent)
        sP = math.sin(psiParent)
        cL = math.cos(psiL)
        sL = math.sin(psiL)
        cR = math.cos(psiR)
        sR = math.sin(psiR)

        rP = rS[bParent][: ns * 9].reshape((ns, 3, 3))
        kP = kS[bParent][: ns * 9].reshape((ns, 3, 3))
        aL = aS[bLeft][: ns * 3].reshape((ns, 3))
        kL = kS[bLeft][: ns * 9].reshape((ns, 3, 3))
        aR = aS[bRight][: ns * 3].reshape((ns, 3))
        kR = kS[bRight][: ns * 9].reshape((ns, 3, 3))

        if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return None

        mMask = vhS[:ns] & vS[bParent][:ns] & vS[bLeft][:ns] & vS[bRight][:ns]
        ph_y = phS[: ns * 3].reshape((ns, 3))[:, 1]
        rh_y = rhS[: ns * 9].reshape((ns, 9))[:, 4]
        upMask = mMask & (ph_y >= hyThr) & (rh_y >= HMD_UPRIGHT_Y_MIN)

        ws.lockMaskA[:ns] = mMask
        ws.lockMaskB[:ns] = upMask

        nM = int(np.count_nonzero(mMask))
        nUp = int(np.count_nonzero(upMask))
        useMask = upMask if nUp >= 12 else mMask
        useCount = nUp if nUp >= 12 else nM

        xr0, xr1, xr2 = 1.0, 0.0, 0.0
        if useCount >= 12:
            xr_hmd = xRightHmd[: ns * 3].reshape((ns, 3))[useMask]
            hx = xr_hmd[:, 0]
            hz = xr_hmd[:, 2]
            rx = cP * hx - sP * hz
            rz = sP * hx + cP * hz
            r_use = rP[useMask]
            sx = float(np.sum(r_use[:, 0, 0] * rx + r_use[:, 2, 0] * rz))
            sy = float(np.sum(r_use[:, 0, 1] * rx + r_use[:, 2, 1] * rz))
            sz = float(np.sum(r_use[:, 0, 2] * rx + r_use[:, 2, 2] * rz))
            nrm = math.sqrt(sx * sx + sy * sy + sz * sz)
            if nrm > 1e-6:
                xr0 = sx / nrm
                xr1 = sy / nrm
                xr2 = sz / nrm

        uDot = (
            (fitR.uiX - fitL.uiX) * xr0
            + (fitR.uiY - fitL.uiY) * xr1
            + (fitR.uiZ - fitL.uiZ) * xr2
        )

        if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return None

        kf2 = np.sum(kP * kP, axis=(1, 2))
        valid_mask = mMask & (kf2 > 0.25)
        valid_idx = np.flatnonzero(valid_mask)
        nValid = int(valid_idx.size)
        ws.lockValidIdx[:nValid] = valid_idx

        wSigned = 0.0
        snr = 0.0
        if nValid >= 10:
            xr_vec = np.array([xr0, xr1, xr2], dtype=np.float64)
            uL_vec = np.array([fitL.ujX, fitL.ujY, fitL.ujZ], dtype=np.float64)
            uR_vec = np.array([fitR.ujX, fitR.ujY, fitR.ujZ], dtype=np.float64)

            gL = kP[valid_idx] @ xr_vec
            gVec = ws.lockGVec[: nValid * 3].reshape((nValid, 3))
            gVec[:, 0] = cP * gL[:, 0] + sP * gL[:, 2]
            gVec[:, 1] = gL[:, 1]
            gVec[:, 2] = -sP * gL[:, 0] + cP * gL[:, 2]

            pAL = aL[valid_idx] + kL[valid_idx] @ uL_vec
            pAxW = cL * pAL[:, 0] + sL * pAL[:, 2]
            pAzW = -sL * pAL[:, 0] + cL * pAL[:, 2]

            pBL = aR[valid_idx] + kR[valid_idx] @ uR_vec
            pBxW = cR * pBL[:, 0] + sR * pBL[:, 2]
            pBzW = -sR * pBL[:, 0] + cR * pBL[:, 2]

            yDiff = ws.lockYDiff[: nValid * 3].reshape((nValid, 3))
            yDiff[:, 0] = pBxW - pAxW
            yDiff[:, 1] = pBL[:, 1] - pAL[:, 1]
            yDiff[:, 2] = pBzW - pAzW

            resBuf = ws.lockResBuf[:nValid]
            wWt = ws.lockWWt[:nValid]
            wWt[:] = 1.0

            g_dot_g = np.sum(gVec * gVec, axis=1)
            g_dot_y = np.sum(gVec * yDiff, axis=1)
            gSumSq = float(np.sum(g_dot_g))

            for _ in range(5):
                if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
                    return None
                num = float(np.dot(wWt, g_dot_y))
                den = 1e-6 + float(np.dot(wWt, g_dot_g))
                wSigned = num / den
                res = yDiff - wSigned * gVec
                rn = np.linalg.norm(res, axis=1)
                resBuf[:] = rn
                wWt[:] = 1.0 / np.maximum(0.5, rn)

            medRes = IkMath.medianInPlace(resBuf, nValid)
            snr = abs(wSigned) * math.sqrt(gSumSq) / max(0.3, medRes)

        return wSigned, uDot, snr

    @classmethod
    def _evalLegTurningLock(
        cls,
        ns: int,
        k: int,
        bHip: int,
        bThL: int,
        bThR: int,
        psiHip: float,
        rS: list[np.ndarray],
        kS: list[np.ndarray],
        aS: list[np.ndarray],
        vS: list[np.ndarray],
        vhS: np.ndarray,
        phS: np.ndarray,
        rhS: np.ndarray,
        hyThr: float,
        xRightHmd: np.ndarray,
        pairFits: list[_PairFit],
        ws: EvalWorkspace,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
    ) -> _LrLockEval | None:
        out = cls._evalTurningLockCommon(
            ns=ns,
            k=k,
            bParent=bHip,
            bLeft=bThL,
            bRight=bThR,
            psiParent=psiHip,
            rS=rS,
            kS=kS,
            aS=aS,
            vS=vS,
            vhS=vhS,
            phS=phS,
            rhS=rhS,
            hyThr=hyThr,
            xRightHmd=xRightHmd,
            pairFits=pairFits,
            ws=ws,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )
        if out is None:
            return None
        wSigned, sUDot, snrLr = out
        scoreBIsRight = wSigned if abs(wSigned) > 1e-3 else sUDot
        return _LrLockEval(
            wSignedCm=wSigned * 100.0,
            sUDotCm=sUDot * 100.0,
            snrLr=snrLr,
            scoreBIsRight=scoreBIsRight,
        )

    @classmethod
    def _evalArmTurningLock(
        cls,
        ns: int,
        k: int,
        bCh: int,
        bUaL: int,
        bUaR: int,
        psiCh: float,
        rS: list[np.ndarray],
        kS: list[np.ndarray],
        aS: list[np.ndarray],
        vS: list[np.ndarray],
        vhS: np.ndarray,
        phS: np.ndarray,
        rhS: np.ndarray,
        hyThr: float,
        xRightHmd: np.ndarray,
        pairFits: list[_PairFit],
        ws: EvalWorkspace,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
    ) -> _UaLockEval | None:
        out = cls._evalTurningLockCommon(
            ns=ns,
            k=k,
            bParent=bCh,
            bLeft=bUaL,
            bRight=bUaR,
            psiParent=psiCh,
            rS=rS,
            kS=kS,
            aS=aS,
            vS=vS,
            vhS=vhS,
            phS=phS,
            rhS=rhS,
            hyThr=hyThr,
            xRightHmd=xRightHmd,
            pairFits=pairFits,
            ws=ws,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )
        if out is None:
            return None
        wUa, uUaDot, snrUa = out
        wUaSig = wUa if abs(wUa) > 1e-3 else uUaDot
        return _UaLockEval(
            wUaCm=wUaSig * 100.0,
            snrUa=snrUa,
        )

    # ------------------------------------------------------------------
    # Pairwise & HMD 6-DOF yaw coupling (L2737-3227)
    # ------------------------------------------------------------------

    @classmethod
    def _fitPairCoupling(
        cls,
        ns: int,
        ai: np.ndarray,
        ki: np.ndarray,
        aj: np.ndarray,
        kj: np.ndarray,
        vi: np.ndarray,
        vj: np.ndarray,
        ws: EvalWorkspace,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
    ) -> _PairFit | None:
        # Kotlin BlindTrackerAutoId.fitPairCoupling sample selection -> vectorized NumPy
        ws.ensurePairIndex(ns)
        raw_idx = np.flatnonzero(vi[:ns] & vj[:ns])
        nRaw = int(raw_idx.size)
        if nRaw < MIN_FIT_SAMPLES:
            return _PairFit(False, 99.0, 9.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        ws.rawIdx[:nRaw] = raw_idx

        ai_r = ai[: ns * 3].reshape((ns, 3))[raw_idx]
        aj_r = aj[: ns * 3].reshape((ns, 3))[raw_idx]
        ki_r = ki[: ns * 9].reshape((ns, 9))[raw_idx]
        kj_r = kj[: ns * 9].reshape((ns, 9))[raw_idx]

        na1 = np.sum(ai_r * ai_r, axis=1)
        na2 = np.sum(aj_r * aj_r, axis=1)
        fk1 = np.sum(ki_r * ki_r, axis=1)
        fk2 = np.sum(kj_r * kj_r, axis=1)
        eSig = np.maximum(np.sqrt(na1 + na2), 0.15 * np.sqrt(np.maximum(fk1, fk2)))
        act_local = np.flatnonzero(eSig > 0.25)
        nAct = int(act_local.size)
        if nAct > 0:
            ws.actIdx[:nAct] = raw_idx[act_local]

        if nAct >= MIN_FIT_SAMPLES:
            useSrc = ws.actIdx[:nAct]
            useCount = nAct
        else:
            useSrc = ws.rawIdx[:nRaw]
            useCount = nRaw

        if useCount > MAX_PAIR_FIT_SAMPLES:
            m = MAX_PAIR_FIT_SAMPLES
            q_arr = np.arange(m, dtype=np.int64)
            src_pos = (q_arr * (useCount - 1)) // (MAX_PAIR_FIT_SAMPLES - 1)
            ws.subIdx[:m] = useSrc[src_pos]
            idx = ws.subIdx[:m]
        else:
            m = useCount
            idx = useSrc

        lam = 0.02 * m
        out = cls._solve6DofYawCoupling(
            m=m,
            idx=idx,
            ns=ns,
            a1Src=ai,
            k1Src=ki,
            a2Src=aj,
            k2Src=kj,
            lam=lam,
            leverMax1=0.45,
            leverMax2=0.45,
            dScaleBase=0.20,
            dScaleSlope=0.20,
            isHmd=False,
            ws=ws,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )
        if out is None:
            return None
        uSum = _hypot3(float(out[2]), float(out[3]), float(out[4])) + _hypot3(
            float(out[5]), float(out[6]), float(out[7])
        )
        return _PairFit(
            ok=True,
            rms=float(out[0]),
            normRes=float(out[1]),
            uiX=float(out[2]),
            uiY=float(out[3]),
            uiZ=float(out[4]),
            ujX=float(out[5]),
            ujY=float(out[6]),
            ujZ=float(out[7]),
            uSum=uSum,
            th=float(out[8]),
        )

    @classmethod
    def _fitHmdCoupling(
        cls,
        ns: int,
        aHmd: np.ndarray,
        kHmd: np.ndarray,
        aj: np.ndarray,
        kj: np.ndarray,
        vHmd: np.ndarray,
        vj: np.ndarray,
        ws: EvalWorkspace,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
    ) -> _HmdFit | None:
        # Kotlin BlindTrackerAutoId.fitHmdCoupling sample selection -> vectorized NumPy
        ws.ensurePairIndex(ns)
        raw_idx = np.flatnonzero(vHmd[:ns] & vj[:ns])
        nRaw = int(raw_idx.size)
        if nRaw < MIN_FIT_SAMPLES:
            return _HmdFit(False, 99.0, 9.9, 0.0, 0.0, 0.0, 0.0)
        ws.rawIdx[:nRaw] = raw_idx

        ah_r = aHmd[: ns * 3].reshape((ns, 3))[raw_idx]
        kh_r = kHmd[: ns * 9].reshape((ns, 9))[raw_idx]
        kj_r = kj[: ns * 9].reshape((ns, 9))[raw_idx]

        nah = np.linalg.norm(ah_r, axis=1)
        fkh = np.sum(kh_r * kh_r, axis=1)
        fkj = np.sum(kj_r * kj_r, axis=1)
        eSig = np.maximum(nah, 0.15 * np.sqrt(np.maximum(fkh, fkj)))
        act_local = np.flatnonzero(eSig > 0.25)
        nAct = int(act_local.size)
        if nAct > 0:
            ws.actIdx[:nAct] = raw_idx[act_local]

        if nAct >= MIN_FIT_SAMPLES:
            useSrc = ws.actIdx[:nAct]
            useCount = nAct
        else:
            useSrc = ws.rawIdx[:nRaw]
            useCount = nRaw

        if useCount > MAX_PAIR_FIT_SAMPLES:
            m = MAX_PAIR_FIT_SAMPLES
            q_arr = np.arange(m, dtype=np.int64)
            src_pos = (q_arr * (useCount - 1)) // (MAX_PAIR_FIT_SAMPLES - 1)
            ws.subIdx[:m] = useSrc[src_pos]
            idx = ws.subIdx[:m]
        else:
            m = useCount
            idx = useSrc

        lam = 0.03 * m
        out = cls._solve6DofYawCoupling(
            m=m,
            idx=idx,
            ns=ns,
            a1Src=aHmd,
            k1Src=kHmd,
            a2Src=aj,
            k2Src=kj,
            lam=lam,
            leverMax1=0.35,
            leverMax2=0.35,
            dScaleBase=0.25,
            dScaleSlope=0.25,
            isHmd=True,
            ws=ws,
            pacer=pacer,
            paceEpoch=paceEpoch,
            paceEpochSource=paceEpochSource,
        )
        if out is None:
            return None
        return _HmdFit(
            ok=True,
            rms=float(out[0]),
            normRes=float(out[1]),
            uHmdX=float(out[2]),
            uHmdY=float(out[3]),
            uHmdZ=float(out[4]),
            th=float(out[8]),
        )

    @classmethod
    def _solve6DofYawCoupling(
        cls,
        m: int,
        idx: np.ndarray,
        ns: int,
        a1Src: np.ndarray,
        k1Src: np.ndarray,
        a2Src: np.ndarray,
        k2Src: np.ndarray,
        lam: float,
        leverMax1: float,
        leverMax2: float,
        dScaleBase: float,
        dScaleSlope: float,
        isHmd: bool,
        ws: EvalWorkspace,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
    ) -> np.ndarray | None:
        # Kotlin BlindTrackerAutoId.solve6DofYawCoupling -> batched 18-yaw NumPy BLAS normal equations
        ws.ensurePairSamples(m)
        uCur = ws.uCur
        p1x = ws.p1x
        p1z = ws.p1z
        p2x = ws.p2x
        p2z = ws.p2z

        a1 = a1Src[: ns * 3].reshape((ns, 3))[idx]  # (m, 3)
        k1 = k1Src[: ns * 9].reshape((ns, 3, 3))[idx]  # (m, 3, 3)
        a2 = a2Src[: ns * 3].reshape((ns, 3))[idx]  # (m, 3)
        k2 = k2Src[: ns * 9].reshape((ns, 3, 3))[idx]  # (m, 3, 3)

        if pacer is not None and _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return None

        # Precompute yaw-invariant normal-equation blocks across all 18 coarse yaws:
        # B11 = sum K1^T K1, B22 = sum K2^T K2, B12(c,s) = -(C0 + c*Cc + s*Cs)
        k1_2d = k1.reshape((m * 3, 3))
        k2_2d = k2.reshape((m * 3, 3))
        k1_0 = k1[:, 0, :]
        k1_1 = k1[:, 1, :]
        k1_2 = k1[:, 2, :]
        k2_0 = k2[:, 0, :]
        k2_1 = k2[:, 1, :]
        k2_2 = k2[:, 2, :]
        a1_0 = a1[:, 0]
        a1_1 = a1[:, 1]
        a1_2 = a1[:, 2]
        a2_0 = a2[:, 0]
        a2_1 = a2[:, 1]
        a2_2 = a2[:, 2]

        b11 = k1_2d.T @ k1_2d
        b22 = k2_2d.T @ k2_2d
        b11[0, 0] += lam
        b11[1, 1] += lam
        b11[2, 2] += lam
        b22[0, 0] += lam
        b22[1, 1] += lam
        b22[2, 2] += lam

        c0 = k1_1.T @ k2_1
        cc = k1_0.T @ k2_0 + k1_2.T @ k2_2
        cs = k1_0.T @ k2_2 - k1_2.T @ k2_0

        g1_0 = k1_1.T @ a2_1 - k1_2d.T @ a1.ravel()
        g1_c = k1_0.T @ a2_0 + k1_2.T @ a2_2
        g1_s = k1_0.T @ a2_2 - k1_2.T @ a2_0

        g2_0 = k2_1.T @ a1_1 - k2_2d.T @ a2.ravel()
        g2_c = k2_0.T @ a1_0 + k2_2.T @ a1_2
        g2_s = k2_2.T @ a1_0 - k2_0.T @ a1_2

        ata_all = np.empty((N_YAW_GRID, 6, 6), dtype=np.float64)
        ata_all[:, 0:3, 0:3] = b11
        ata_all[:, 3:6, 3:6] = b22
        b12_all = -(c0[None, :, :] + _COS_GRID[:, None, None] * cc[None, :, :] + _SIN_GRID[:, None, None] * cs[None, :, :])
        ata_all[:, 0:3, 3:6] = b12_all
        ata_all[:, 3:6, 0:3] = b12_all.transpose((0, 2, 1))

        aty_all = np.empty((N_YAW_GRID, 6), dtype=np.float64)
        aty_all[:, 0:3] = g1_0[None, :] + _COS_GRID[:, None] * g1_c[None, :] + _SIN_GRID[:, None] * g1_s[None, :]
        aty_all[:, 3:6] = g2_0[None, :] + _COS_GRID[:, None] * g2_c[None, :] + _SIN_GRID[:, None] * g2_s[None, :]

        try:
            u_all = np.linalg.solve(ata_all, aty_all[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            u_all = np.zeros((N_YAW_GRID, 6), dtype=np.float64)
            for ti in range(N_YAW_GRID):
                ws.ata[:] = ata_all[ti].ravel()
                ws.aty[:] = aty_all[ti]
                IkMath.solveSpdCholeskyInPlace(6, ws.ata, ws.aty, uCur, ws.lFlat)
                u_all[ti] = uCur

        # Clamp 3D levers across all 18 candidates
        u1_all = u_all[:, 0:3]
        u2_all = u_all[:, 3:6]
        n1_all = np.sqrt(np.sum(u1_all * u1_all, axis=1))
        m1_clip = n1_all > leverMax1
        if bool(np.any(m1_clip)):
            u1_all[m1_clip] *= (leverMax1 / n1_all[m1_clip])[:, None]
        n2_all = np.sqrt(np.sum(u2_all * u2_all, axis=1))
        m2_clip = n2_all > leverMax2
        if bool(np.any(m2_clip)):
            u2_all[m2_clip] *= (leverMax2 / n2_all[m2_clip])[:, None]

        # Evaluate all 18 coarse yaw costs via 2 batched DGEMMs
        p1_all = a1[:, :, None] + (k1_2d @ u1_all.T).reshape((m, 3, N_YAW_GRID))
        p2_all = a2[:, :, None] + (k2_2d @ u2_all.T).reshape((m, 3, N_YAW_GRID))
        dx_all = (_COS_GRID[None, :] * p2_all[:, 0, :] + _SIN_GRID[None, :] * p2_all[:, 2, :]) - p1_all[:, 0, :]
        dy_all = p2_all[:, 1, :] - p1_all[:, 1, :]
        dz_all = (-_SIN_GRID[None, :] * p2_all[:, 0, :] + _COS_GRID[None, :] * p2_all[:, 2, :]) - p1_all[:, 2, :]
        costs = np.mean(dx_all * dx_all + dy_all * dy_all + dz_all * dz_all, axis=0)

        best_ti = int(np.argmin(costs))
        if float(costs[best_ti]) < 1e18:
            bestTh = float(_TH_GRID[best_ti])
            # Recompute winning coarse yaw via exact a_2d.T @ a_2d + Cholesky for 0-ULP parity
            c_b = float(_COS_GRID[best_ti])
            s_b = float(_SIN_GRID[best_ti])
            a_mat = np.empty((m, 3, 6), dtype=np.float64)
            a_mat[:, :, 0:3] = k1
            a_mat[:, 1, 3:6] = -k2_1
            a_mat[:, 0, 3:6] = -(c_b * k2_0 + s_b * k2_2)
            a_mat[:, 2, 3:6] = -(-s_b * k2_0 + c_b * k2_2)
            y_mat = np.empty((m, 3), dtype=np.float64)
            y_mat[:, 0] = (c_b * a2_0 + s_b * a2_2) - a1_0
            y_mat[:, 1] = a2_1 - a1_1
            y_mat[:, 2] = (-s_b * a2_0 + c_b * a2_2) - a1_2
            a_2d = a_mat.reshape((m * 3, 6))
            y_1d = y_mat.reshape((m * 3,))
            ata_2d = a_2d.T @ a_2d
            ata_2d[0, 0] += lam
            ata_2d[1, 1] += lam
            ata_2d[2, 2] += lam
            ata_2d[3, 3] += lam
            ata_2d[4, 4] += lam
            ata_2d[5, 5] += lam
            ws.ata[:] = ata_2d.ravel()
            ws.aty[:] = a_2d.T @ y_1d
            IkMath.solveSpdCholeskyInPlace(6, ws.ata, ws.aty, uCur, ws.lFlat)
            _clampLeverVec3(uCur, 0, leverMax1)
            _clampLeverVec3(uCur, 3, leverMax2)
        else:
            bestTh = 0.0
            uCur[:] = ws.bestU
            a_mat = np.empty((m, 3, 6), dtype=np.float64)
            a_mat[:, :, 0:3] = k1
            a_mat[:, 1, 3:6] = -k2_1
            y_mat = np.empty((m, 3), dtype=np.float64)
            y_mat[:, 1] = a2_1 - a1_1
            a_2d = a_mat.reshape((m * 3, 6))
            y_1d = y_mat.reshape((m * 3,))

        # 4x Cauchy-4 IRLS + Huber 2D yaw alignment (exact summation order & SPD Cholesky)
        th = bestTh
        cwArr = ws.cwArr[:m]
        ata = ws.ata
        aty = ws.aty
        lFlat = ws.lFlat
        two_pi = 2.0 * math.pi

        for _ in range(4):
            if pacer is not None and _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
                return None
            c = math.cos(th)
            s = math.sin(th)

            y_mat[:, 0] = (c * a2_0 + s * a2_2) - a1_0
            y_mat[:, 2] = (-s * a2_0 + c * a2_2) - a1_2

            p1L = a1 + k1 @ uCur[0:3]
            p2L = a2 + k2 @ uCur[3:6]
            rx = (c * p2L[:, 0] + s * p2L[:, 2]) - p1L[:, 0]
            ry = p2L[:, 1] - p1L[:, 1]
            rz = (-s * p2L[:, 0] + c * p2L[:, 2]) - p1L[:, 2]
            rn2 = rx * rx + ry * ry + rz * rz
            y_norm = np.linalg.norm(y_mat, axis=1)
            dSc = dScaleBase + dScaleSlope * y_norm
            ratio = rn2 / (dSc * dSc)
            cwArr[:] = 1.0 / (1.0 + ratio * ratio)

            a_mat[:, 0, 3:6] = -(c * k2_0 + s * k2_2)
            a_mat[:, 2, 3:6] = -(-s * k2_0 + c * k2_2)

            w_rep = np.repeat(cwArr, 3)
            aw_2d = a_2d * w_rep[:, None]
            ata_2d = aw_2d.T @ a_2d
            ata_2d[0, 0] += lam
            ata_2d[1, 1] += lam
            ata_2d[2, 2] += lam
            ata_2d[3, 3] += lam
            ata_2d[4, 4] += lam
            ata_2d[5, 5] += lam
            ata[:] = ata_2d.ravel()
            aty[:] = aw_2d.T @ y_1d

            IkMath.solveSpdCholeskyInPlace(6, ata, aty, uCur, lFlat)
            _clampLeverVec3(uCur, 0, leverMax1)
            _clampLeverVec3(uCur, 3, leverMax2)

            p1L = a1 + k1 @ uCur[0:3]
            p2L = a2 + k2 @ uCur[3:6]

            if pacer is not None and _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
                return None

            # Inline 4-iter Huber 2D yaw align (deltaHub=0.4, magThresh=0.10)
            tx_s = p1L[:, 0]
            tz_s = p1L[:, 2]
            sx_s = p2L[:, 0]
            sz_s = p2L[:, 2]
            h_mask = (
                np.isfinite(tx_s)
                & np.isfinite(tz_s)
                & np.isfinite(sx_s)
                & np.isfinite(sz_s)
                & ((tx_s * tx_s + tz_s * tz_s + sx_s * sx_s + sz_s * sz_s) > 0.01)
            )
            h_idx = np.flatnonzero(h_mask)
            n_act = int(h_idx.size)
            if n_act < 8:
                th = 0.0
            else:
                tx_a = tx_s[h_idx]
                tz_a = tz_s[h_idx]
                sx_a = sx_s[h_idx]
                sz_a = sz_s[h_idx]
                dot_terms = tx_a * sx_a + tz_a * sz_a
                crs_terms = sz_a * tx_a - sx_a * tz_a
                hw = np.ones(n_act, dtype=np.float64)
                theta_h = 0.0
                ok_h = True
                for _hi in range(4):
                    dv = float(np.dot(hw, dot_terms))
                    cv = float(np.dot(hw, crs_terms))
                    if not (math.isfinite(dv) and math.isfinite(cv)):
                        ok_h = False
                        break
                    theta_h = math.atan2(cv, dv)
                    ch = math.cos(theta_h)
                    sh = math.sin(theta_h)
                    hrx = (ch * sx_a + sh * sz_a) - tx_a
                    hrz = (-sh * sx_a + ch * sz_a) - tz_a
                    hw = 1.0 / np.maximum(0.4, np.hypot(hrx, hrz))
                if ok_h and math.isfinite(theta_h):
                    th = ((theta_h + math.pi) % two_pi) - math.pi
                else:
                    th = 0.0

        cF = math.cos(th)
        sF = math.sin(th)
        p1 = a1 + k1 @ uCur[0:3]
        p2L = a2 + k2 @ uCur[3:6]
        p2 = np.empty_like(p2L)
        p2[:, 0] = cF * p2L[:, 0] + sF * p2L[:, 2]
        p2[:, 1] = p2L[:, 1]
        p2[:, 2] = -sF * p2L[:, 0] + cF * p2L[:, 2]

        rn = ws.rn[:m]
        rn[:] = np.linalg.norm(p1 - p2, axis=1)
        sumP1Sq = float(np.sum(p1 * p1))
        sumP2Sq = float(np.sum(p2 * p2))

        rnSorted = ws.rnSorted
        rnSorted[:m] = rn
        IkMath.sortInPlace(rnSorted, m)
        q85 = max(1e-6, IkMath.percentileSorted(rnSorted, m, 85.0))
        in_mask = rn <= q85
        inCnt = int(np.count_nonzero(in_mask))
        if inCnt > 0:
            rms = math.sqrt(float(np.mean(rn[in_mask] * rn[in_mask])))
        else:
            rms = math.sqrt(float(np.mean(rn * rn)))

        if isHmd:
            refScale = max(0.30, math.sqrt(sumP1Sq / m))
        else:
            refScale = max(0.30, math.sqrt(0.5 * (sumP1Sq + sumP2Sq) / m))
        normRes = rms / refScale

        out9 = ws.out9
        out9[0] = rms
        out9[1] = normRes
        out9[2:8] = uCur[0:6]
        out9[8] = th
        return out9

    # ------------------------------------------------------------------
    # Active-motion hand sphere fit (L3229-3544)
    # ------------------------------------------------------------------

    @classmethod
    def _fitHandActiveSphere(
        cls,
        ns: int,
        pnkS: np.ndarray,
        rcBlind: np.ndarray,
        riBlind: np.ndarray,
        pHandS: np.ndarray,
        valid: np.ndarray,
        psiC: float,
        dtS: float,
        ws: EvalWorkspace,
        pacer: Any,
        paceEpoch: int,
        paceEpochSource: Any,
    ) -> _HandFit | None:
        # Kotlin BlindTrackerAutoId.fitHandActiveSphere -> vectorized NumPy Gauss-Newton + IkMath Cholesky
        ws.ensureHandFit(ns)
        idx0 = np.flatnonzero(valid[:ns])
        n0 = int(idx0.size)
        if n0 < MIN_HAND_FIT_SAMPLES:
            return _HandFit(False, 99.0, 0.0)
        ws.handIdx0[:n0] = idx0

        pHand_2d = pHandS[: ns * 3].reshape((ns, 3))
        pnk_2d = pnkS[: ns * 3].reshape((ns, 3))

        # Despike optical hand tracking jumps (< 0.08 m per step)
        step_d = np.linalg.norm(pHand_2d[idx0[1:]] - pHand_2d[idx0[:-1]], axis=1)
        keep = step_d < 0.08
        idxDesp = np.concatenate((idx0[:1], idx0[1:][keep]))
        nDesp = int(idxDesp.size)
        if nDesp < MIN_HAND_FIT_SAMPLES:
            return _HandFit(False, 99.0, 0.0)
        ws.handIdxDesp[:nDesp] = idxDesp

        relAll = ws.handRelAll[: nDesp * 3].reshape((nDesp, 3))
        relAll[:] = pHand_2d[idxDesp] - pnk_2d[idxDesp]
        ws.handRxBuf[:nDesp] = relAll[:, 0]
        ws.handRyBuf[:nDesp] = relAll[:, 1]
        ws.handRzBuf[:nDesp] = relAll[:, 2]
        medX = IkMath.medianInPlace(ws.handRxBuf, nDesp)
        medY = IkMath.medianInPlace(ws.handRyBuf, nDesp)
        medZ = IkMath.medianInPlace(ws.handRzBuf, nDesp)

        dtSafe = max(dtS, 0.01)
        drel = np.zeros(nDesp, dtype=np.float64)
        drel[1:] = np.linalg.norm(relAll[1:] - relAll[:-1], axis=1) / dtSafe
        dev = np.linalg.norm(
            relAll - np.array([medX, medY, medZ], dtype=np.float64), axis=1
        )
        actLocal = np.flatnonzero((drel > 0.15) | (dev > 0.09))
        nAct = int(actLocal.size)
        if nAct > 0:
            ws.handActLocal[:nAct] = actLocal

        if nAct >= 25:
            selN = nAct
            selIdx = idxDesp[actLocal]
            selRel = relAll[actLocal]
            ws.handSelIdx[:selN] = selIdx
            ws.handSelRel[: selN * 3].reshape((selN, 3))[:] = selRel
        else:
            selN = nDesp
            selIdx = idxDesp
            selRel = relAll

        if selN > MAX_HAND_FIT_SAMPLES:
            m = MAX_HAND_FIT_SAMPLES
            q_arr = np.arange(m, dtype=np.int64)
            src_pos = (q_arr * (selN - 1)) // (MAX_HAND_FIT_SAMPLES - 1)
            idx = selIdx[src_pos]
            rel = selRel[src_pos]
            ws.handSubIdx[:m] = idx
            ws.handSubRel[: m * 3].reshape((m, 3))[:] = rel
        else:
            m = selN
            idx = selIdx
            rel = selRel

        rel_mean = np.mean(rel, axis=0)
        rel_diff = rel - rel_mean
        excCm = math.sqrt(float(np.mean(np.sum(rel_diff * rel_diff, axis=1)))) * 100.0
        if excCm < 5.0:
            return _HandFit(False, 99.0, excCm)
        if _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
            return None

        cC = math.cos(psiC)
        sC = math.sin(psiC)
        ry_c = np.array([[cC, 0.0, sC], [0.0, 1.0, 0.0], [-sC, 0.0, cC]], dtype=np.float64)
        rc_sub = rcBlind[: ns * 9].reshape((ns, 3, 3))[idx]
        rcW = ry_c[None, :, :] @ rc_sub  # (m, 3, 3)
        ri_sub = riBlind[: ns * 9].reshape((ns, 3, 3))[idx]  # (m, 3, 3)

        # Batched 18-yaw Gauss-Newton sphere fit with contiguous (n_yaw, 7, m) Jacobian layout
        n_yaw = N_YAW_GRID
        rel_x = rel[:, 0]
        rel_y = rel[:, 1]
        rel_z = rel[:, 2]

        # Initial md_all[ti] = mean_m( (R_y(th_ti) * ri_sub_m)^T @ rel_m )
        s0 = ri_sub[:, 0, :].T @ rel_x
        s1 = ri_sub[:, 1, :].T @ rel_y
        s2 = ri_sub[:, 2, :].T @ rel_z
        s02 = ri_sub[:, 0, :].T @ rel_z
        s20 = ri_sub[:, 2, :].T @ rel_x
        md_all = (
            s1[None, :]
            + _COS_GRID[:, None] * (s0 + s2)[None, :]
            + _SIN_GRID[:, None] * (s20 - s02)[None, :]
        ) / float(m)
        md_norm = np.maximum(np.sqrt(np.sum(md_all * md_all, axis=1)), 1e-6)

        vc = np.zeros((n_yaw, 3), dtype=np.float64)
        vi = (0.25 / md_norm)[:, None] * md_all
        lLa = np.full(n_yaw, 0.28, dtype=np.float64)

        # Precompute contiguous (3, m) row blocks and negated element vectors for zero-transpose SIMD
        rcW_row_t = np.ascontiguousarray(rcW.transpose((2, 1, 0)).reshape((3, 3 * m)))
        ri_row_t = np.ascontiguousarray(ri_sub.transpose((2, 1, 0)).reshape((3, 3 * m)))
        r00 = np.ascontiguousarray(-rcW[:, 0, 0])
        r01 = np.ascontiguousarray(-rcW[:, 0, 1])
        r02 = np.ascontiguousarray(-rcW[:, 0, 2])
        r10 = np.ascontiguousarray(-rcW[:, 1, 0])
        r11 = np.ascontiguousarray(-rcW[:, 1, 1])
        r12 = np.ascontiguousarray(-rcW[:, 1, 2])
        r20 = np.ascontiguousarray(-rcW[:, 2, 0])
        r21 = np.ascontiguousarray(-rcW[:, 2, 1])
        r22 = np.ascontiguousarray(-rcW[:, 2, 2])
        i00 = np.ascontiguousarray(-ri_sub[:, 0, 0])
        i01 = np.ascontiguousarray(-ri_sub[:, 0, 1])
        i02 = np.ascontiguousarray(-ri_sub[:, 0, 2])
        i10 = np.ascontiguousarray(-ri_sub[:, 1, 0])
        i11 = np.ascontiguousarray(-ri_sub[:, 1, 1])
        i12 = np.ascontiguousarray(-ri_sub[:, 1, 2])
        i20 = np.ascontiguousarray(-ri_sub[:, 2, 0])
        i21 = np.ascontiguousarray(-ri_sub[:, 2, 1])
        i22 = np.ascontiguousarray(-ri_sub[:, 2, 2])

        jt = np.empty((n_yaw, 7, m), dtype=np.float64)
        jt[:, 6, :] = -1.0
        t2d = np.empty((n_yaw, m), dtype=np.float64)
        urx = np.empty((n_yaw, m), dtype=np.float64)
        urz = np.empty((n_yaw, m), dtype=np.float64)
        diag7 = np.arange(7)
        cos_col = _COS_GRID[:, None]
        sin_col = _SIN_GRID[:, None]
        rel_x_r = rel_x[None, :]
        rel_y_r = rel_y[None, :]
        rel_z_r = rel_z[None, :]
        _mul = np.multiply
        _add = np.add
        _sub = np.subtract

        for _ in range(10):
            if pacer is not None and _paceMaybeYield(pacer, paceEpoch, paceEpochSource):
                return None
            p_c = (vc @ rcW_row_t).reshape((n_yaw, 3, m))
            p_i0 = (vi @ ri_row_t).reshape((n_yaw, 3, m))
            p_i0_x = p_i0[:, 0, :]
            p_i0_z = p_i0[:, 2, :]
            p_ix = cos_col * p_i0_x + sin_col * p_i0_z
            p_iz = -sin_col * p_i0_x + cos_col * p_i0_z

            df_x = rel_x_r - p_c[:, 0, :] - p_ix
            df_y = rel_y_r - p_c[:, 1, :] - p_i0[:, 1, :]
            df_z = rel_z_r - p_c[:, 2, :] - p_iz
            dist = np.maximum(np.sqrt(df_x * df_x + df_y * df_y + df_z * df_z), 1e-4)
            inv_d = 1.0 / dist
            ux = df_x * inv_d
            uy = df_y * inv_d
            uz = df_z * inv_d
            res = dist - lLa[:, None]  # (n_yaw, m)

            j0 = jt[:, 0, :]
            _mul(ux, r00, out=j0); _mul(uy, r10, out=t2d); _add(j0, t2d, out=j0); _mul(uz, r20, out=t2d); _add(j0, t2d, out=j0)
            j1 = jt[:, 1, :]
            _mul(ux, r01, out=j1); _mul(uy, r11, out=t2d); _add(j1, t2d, out=j1); _mul(uz, r21, out=t2d); _add(j1, t2d, out=j1)
            j2 = jt[:, 2, :]
            _mul(ux, r02, out=j2); _mul(uy, r12, out=t2d); _add(j2, t2d, out=j2); _mul(uz, r22, out=t2d); _add(j2, t2d, out=j2)

            _mul(cos_col, ux, out=urx); _mul(sin_col, uz, out=t2d); _sub(urx, t2d, out=urx)
            _mul(sin_col, ux, out=urz); _mul(cos_col, uz, out=t2d); _add(urz, t2d, out=urz)

            j3 = jt[:, 3, :]
            _mul(urx, i00, out=j3); _mul(uy, i10, out=t2d); _add(j3, t2d, out=j3); _mul(urz, i20, out=t2d); _add(j3, t2d, out=j3)
            j4 = jt[:, 4, :]
            _mul(urx, i01, out=j4); _mul(uy, i11, out=t2d); _add(j4, t2d, out=j4); _mul(urz, i21, out=t2d); _add(j4, t2d, out=j4)
            j5 = jt[:, 5, :]
            _mul(urx, i02, out=j5); _mul(uy, i12, out=t2d); _add(j5, t2d, out=j5); _mul(urz, i22, out=t2d); _add(j5, t2d, out=j5)

            h_mat = np.matmul(jt, jt.transpose((0, 2, 1)))
            h_mat[:, diag7, diag7] += _HAND_DIAG_REG

            g_tmp = np.matmul(jt, res[:, :, None])[:, :, 0]
            g_tmp[:, 0:3] += 15.0 * vc
            g_tmp[:, 6] += lLa - 0.28

            try:
                st_out = np.linalg.solve(h_mat, -g_tmp[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                st_out = np.zeros((n_yaw, 7), dtype=np.float64)
                for ti in range(n_yaw):
                    ws.handHFlat[:] = h_mat[ti].ravel()
                    ws.handGVec[:] = -g_tmp[ti]
                    IkMath.solveSpdCholeskyInPlace(7, ws.handHFlat, ws.handGVec, ws.handStOut, ws.handLFlat)
                    st_out[ti] = ws.handStOut

            st_c = np.clip(st_out, -0.05, 0.05)
            vc += st_c[:, 0:3]
            vi += st_c[:, 3:6]
            lLa = np.clip(lLa + st_c[:, 6], 0.14, 0.42)

            nVc = np.sqrt(np.sum(vc * vc, axis=1))
            m_vc = nVc > 0.35
            if bool(np.any(m_vc)):
                vc[m_vc] *= (0.35 / nVc[m_vc])[:, None]
            nVi = np.sqrt(np.sum(vi * vi, axis=1))
            m_vi = nVi > 0.42
            if bool(np.any(m_vi)):
                vi[m_vi] *= (0.42 / nVi[m_vi])[:, None]

        p_c = (vc @ rcW_row_t).reshape((n_yaw, 3, m))
        p_i0 = (vi @ ri_row_t).reshape((n_yaw, 3, m))
        p_i0_x = p_i0[:, 0, :]
        p_i0_z = p_i0[:, 2, :]
        p_ix = cos_col * p_i0_x + sin_col * p_i0_z
        p_iz = -sin_col * p_i0_x + cos_col * p_i0_z
        df_x = rel_x_r - p_c[:, 0, :] - p_ix
        df_y = rel_y_r - p_c[:, 1, :] - p_i0[:, 1, :]
        df_z = rel_z_r - p_c[:, 2, :] - p_iz
        dist = np.sqrt(df_x * df_x + df_y * df_y + df_z * df_z)

        res_cm = np.abs(dist - lLa[:, None]) * 100.0  # (n_yaw, m)
        res_sorted = np.sort(res_cm, axis=1)
        pos = 0.9 * (m - 1)
        lo = min(max(int(pos), 0), m - 1)
        hi = min(m - 1, lo + 1)
        frac = pos - lo
        q90 = np.maximum(1.0, res_sorted[:, lo] * (1.0 - frac) + res_sorted[:, hi] * frac)

        in_mask = res_cm <= q90[:, None]
        in_cnt = np.count_nonzero(in_mask, axis=1)
        sq_in = np.sum(np.where(in_mask, res_cm * res_cm, 0.0), axis=1)
        sq_all = np.mean(res_cm * res_cm, axis=1)
        rms_all = np.sqrt(np.where(in_cnt > 0, sq_in / np.maximum(in_cnt, 1), sq_all))
        bestStd = float(np.min(rms_all))

        return _HandFit(True, bestStd, excCm)

    # Alias for Kotlin-style nested Companion access (`BlindTrackerAutoId.Companion.EvalWorkspace`)
    Companion: type[BlindTrackerAutoId]


BlindTrackerAutoId.Companion = BlindTrackerAutoId


__all__ = [
    "AutoIdResult",
    "BlindTrackerAutoId",
    "BoneTier",
    "EDGE_TRIM_S",
    "EvalWorkspace",
    "GAP_RESET_S",
    "HMD_UPRIGHT_Y_MIN",
    "MAX_HAND_FIT_SAMPLES",
    "MAX_PAIR_FIT_SAMPLES",
    "MAX_SUBSAMPLED_FRAMES",
    "MIN_FIT_SAMPLES",
    "MIN_HAND_FIT_SAMPLES",
    "N_YAW_GRID",
    "PROMPT_LOW_TURN",
    "SNR_LR_CONFIDENT",
    "SVF_FC_HZ",
    "SWAP_ARM_HAND_NORM_DROP_MIN",
    "SWAP_HIP_WAIST_GAP_MIN",
    "SWAP_NORM_RES_DROP_MIN",
    "SWAP_SNR_UA_MIN",
    "SWAP_STRONG_NORM_RES_DROP_MIN",
    "SWAP_STRONG_TREE_GAP_MIN",
    "SWAP_TREE_GAP_MIN",
    "SWAP_TURN_TREE_GAP_FLOOR",
    "SWAP_W_SIGNED_MIN_CM",
    "SWAP_W_UA_MIN_CM",
    "SwapAlert",
    "SwapCandidate",
    "SwapEvalResult",
    "TARGET_SAMPLE_DT_S",
    "Topology",
]
