"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.TrackerAccelPolarityMonitor``.

Runtime 50 Hz, yaw-invariant accelerometer polarity verifier over the proper
octahedral rotation group ``O_24`` (``det = +1``).

Mirrors SlimeVR-Server ``TrackerAccelPolarityMonitor.kt`` (1,954 L) and the
supporting ``O_24`` / tracker predicates from ``IkDefaults.kt`` (254 L).
All per-tick 50/200 Hz inner loops operate on pre-allocated Python scalar FP64
buffers with zero tiny NumPy array allocations per tick.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Optional, Sequence

from ..slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from ..slimevr.math_quat import Vector3
from ..slimevr.tracker import (
    O24_COUNT,
    O24_PERM,
    O24_SIGN,
    Tracker,
    apply_o24_to_vec3,
)
from . import ik_math

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# O_24 & IkDefaults constants/helpers (IkDefaults.kt L9-254)
# ---------------------------------------------------------------------------

NUM_IMUS: int = 9
O24_IDENTITY: int = 0
O24_RZ_90: int = 1
O24_RZ_180: int = 2
O24_RZ_270: int = 3

# Flattened pure-Python tuples derived from shark_py.slimevr.tracker O24 tables
# so inner loops never box np.int8 scalars.
_O24_PERM_FLAT: tuple[int, ...] = tuple(int(v) for v in O24_PERM.reshape(-1))
_O24_SIGN_FLAT: tuple[float, ...] = tuple(float(v) for v in O24_SIGN.reshape(-1))

O24_LABELS: tuple[str, ...] = (
    "I",
    "Rz(+90)",
    "Rz(180)",
    "Rz(270)",
    "Rx(180)",
    "Ry(180)",
    "O24(+y,+z,+x)",
    "O24(+y,-z,-x)",
    "O24(-y,+z,-x)",
    "O24(-y,-z,+x)",
    "O24(+z,+x,+y)",
    "O24(+z,-x,-y)",
    "O24(-z,+x,-y)",
    "O24(-z,-x,+y)",
    "O24(+y,+x,-z)",
    "O24(-y,-x,-z)",
    "Rx(+90)",
    "Rx(270)",
    "O24(-x,+z,+y)",
    "O24(-x,-z,-y)",
    "Ry(+90)",
    "Ry(270)",
    "O24(+z,-y,+x)",
    "O24(-z,-y,-x)",
)


def o24_label(op: int) -> str:
    """Human-readable label for ``O_24`` group element ``op`` (``IkDefaults.kt:154``)."""
    return O24_LABELS[op] if 0 <= op < O24_COUNT else "I"


def apply_o24_into(
    op: int,
    ax: float,
    ay: float,
    az: float,
    out: list[float],
    off: int = 0,
) -> None:
    """Zero-allocation ``O_24`` application into ``out[off:off+3]`` (``IkDefaults.kt:189-222``)."""
    if op <= 0 or op >= O24_COUNT:
        out[off] = ax
        out[off + 1] = ay
        out[off + 2] = az
        return
    base = op * 3
    p0 = _O24_PERM_FLAT[base]
    p1 = _O24_PERM_FLAT[base + 1]
    p2 = _O24_PERM_FLAT[base + 2]
    v0 = ax if p0 == 0 else (ay if p0 == 1 else az)
    v1 = ax if p1 == 0 else (ay if p1 == 1 else az)
    v2 = ax if p2 == 0 else (ay if p2 == 1 else az)
    out[off] = v0 * _O24_SIGN_FLAT[base]
    out[off + 1] = v1 * _O24_SIGN_FLAT[base + 1]
    out[off + 2] = v2 * _O24_SIGN_FLAT[base + 2]


def is_tracker_live(t: Optional[Tracker]) -> bool:
    """True iff ``t`` is non-None and actively sending data (``IkDefaults.kt:226``)."""
    return t is not None and t.status.sendData


def is_physical_imu_with_accel(t: Optional[Tracker]) -> bool:
    """Physical body rotation IMU that provides linear acceleration (``IkDefaults.kt:245``)."""
    return t is not None and bool(t.isPhysicalImuWithAccelFlag)


def soft_packet_age_ms(tracker: Optional[Tracker]) -> float:
    """Rate-adaptive soft packet-age threshold in ms (``IkDefaults.kt:249``)."""
    return 20.0 if tracker is None else float(tracker.softPacketAgeMs())


def hard_packet_age_ms(tracker: Optional[Tracker]) -> float:
    """Rate-adaptive hard packet-age threshold in ms (``IkDefaults.kt:253``)."""
    return 50.0 if tracker is None else float(tracker.hardPacketAgeMs())


# Kotlin camelCase helper aliases
o24Label = o24_label
applyO24 = apply_o24_to_vec3
applyO24ToVec3 = apply_o24_to_vec3
applyO24Into = apply_o24_into


def _build_tri_idx() -> tuple[int, ...]:
    tbl = [0] * 81
    u = 0
    for a in range(9):
        for b in range(a, 9):
            tbl[a * 9 + b] = u
            tbl[b * 9 + a] = u
            u += 1
    return tuple(tbl)


@dataclass(frozen=True)
class AccelPolaritySlotStatus:
    """Read-only per-slot status snapshot for diagnostics."""

    slot: int
    label: str
    stage: int
    trusted: bool
    resolvedOp: int
    resolvedOpLabel: str
    candidateOp: int
    candidateOpLabel: str
    lastIdentityCorr: float
    lastBestCorr: float


@dataclass(frozen=True)
class AccelPolaritySnapshot:
    """Read-only monitor snapshot across all 9 IMU slots."""

    enabled: bool
    accelTrustedMask: int
    quarantinedCount: int
    activeStage2Slot: int
    simTimeS: float
    slots: tuple[AccelPolaritySlotStatus, ...]


class TrackerAccelPolarityMonitor:
    """Runtime 50 Hz, zero-allocation, yaw-invariant ``O_24`` accel polarity verifier.

    Mirrors ``dev.slimevr.tracking.processor.ik.TrackerAccelPolarityMonitor``.
    """

    NUM_SLOTS: int = NUM_IMUS
    STAGE_MONITORING: int = 0
    STAGE_QUARANTINED: int = 1
    STAGE_CONFIRMED: int = 2
    STAGE_UNRESOLVABLE: int = 3

    MIN_DT_NS: int = 19_000_000  # ~50 Hz decimation
    MAX_DT_S: float = 0.25
    FC_HZ: float = 3.0
    WC: float = 2.0 * math.pi * FC_HZ
    WC2: float = WC * WC
    HP_FC_HZ: float = 0.30
    HP_WC: float = 2.0 * math.pi * HP_FC_HZ
    SVF_WARMUP_S: float = 0.60

    # Stage-1 thresholds (strict 0-FP floor on healthy trackers)
    EVAL_INTERVAL_S: float = 1.0
    EXC_AY_HMD_MIN: float = 0.35
    MAX_W_HMD_DEG_S: float = 180.0
    MAX_A_SENS_MPS2: float = 40.0
    MAG_GATE_MPS2: float = 0.20
    MIN_MAG_FRAMES: int = 50
    MIN_CORR_MAG: float = 0.35
    MIN_EXC_FRAMES: int = 100  # 2.0 s excited @ 50 Hz
    MIN_BOUTS: int = 2
    MIN_BOUT_FRAMES: int = 35  # 0.7 s excited per bout
    BOUT_SEP_S: float = 2.0
    HEALTHY_R0_SKIP: float = 0.25
    HEALTHY_PEER_R0_MIN: float = 0.50
    MIN_MEAN_GXY: float = 0.45
    GXY_TIER_A_MIN: float = 0.70

    # Strictly-gated Stage-1 3D peer anti-correlation fast path (R_z(k*90), >= 2 peers agree)
    PEER3D_MIN_FRAMES: int = 100  # 2.0 s mutually excited @ 50 Hz
    PEER3D_MIN_EXC: float = 0.45
    PEER3D_RATIO_MIN: float = 0.40
    PEER3D_RATIO_MAX: float = 2.50
    PEER3D_MAX_R0: float = 0.05
    PEER3D_MIN_R: float = 0.72
    PEER3D_MIN_GAIN: float = 0.65
    PEER3D_MIN_MARGIN: float = 0.30
    PEER3D_MIN_RMS_DROP: float = 0.40
    PEER3D_HEALTHY_NEIGHBOR_R0: float = 0.65

    # Tier A (R_z(k*90))
    RZ180_MAX_R0: float = -0.25
    RZ180_MIN_R: float = 0.60
    RZ180_MIN_GAIN: float = 0.50
    RZ180_MIN_MARGIN: float = 0.25
    RZ90_MAX_R0: float = 0.25
    RZ90_MIN_R: float = 0.70
    RZ90_MIN_GAIN: float = 0.50
    RZ90_MIN_MARGIN: float = 0.30

    # Tier B (general O_24)
    O24_MAX_R0: float = -0.25
    O24_MIN_R: float = 0.70
    O24_MIN_GAIN: float = 0.55
    O24_MIN_MARGIN: float = 0.25

    # Stage-2 3D peer-edge confirmation
    STAGE2_MIN_FRAMES: int = 100  # 2.0 s excited @ 50 Hz
    STAGE2_MAX_FRAMES: int = 300  # 6.0 s timeout
    STAGE2_MIN_PEER_EXC: float = 0.50
    STAGE2_MIN_R3D: float = 0.65
    STAGE2_MIN_R3D_GAIN: float = 0.40
    STAGE2_MIN_RMS_DROP: float = 0.35
    STAGE2_FALSE_ALARM_R0: float = 0.55

    BASIS_DIM: int = 9
    TRI_DIM: int = 45  # 9 * 10 / 2 upper triangular
    MAX_NEIGHBORS: int = 4
    STAGE2_PEERS: int = MAX_NEIGHBORS + 1  # 0..3 body neighbors, 4 = HMD fallback

    TRI_IDX: tuple[int, ...] = _build_tri_idx()

    # Adjacent kinematic tree neighbors per slot (padded with -1)
    PEER_NEIGHBORS: tuple[tuple[int, int, int, int], ...] = (
        (2, 1, 3, 4),    # 0 HIP -> CHEST, WAIST, L_TH, R_TH
        (2, 0, -1, -1),  # 1 WAIST -> CHEST, HIP
        (0, 1, 7, 8),    # 2 CHEST -> HIP, WAIST, L_UA, R_UA
        (0, 5, -1, -1),  # 3 L_TH -> HIP, L_SH
        (0, 6, -1, -1),  # 4 R_TH -> HIP, R_SH
        (3, -1, -1, -1), # 5 L_SH -> L_TH
        (4, -1, -1, -1), # 6 R_SH -> R_TH
        (2, -1, -1, -1), # 7 L_UA -> CHEST
        (2, -1, -1, -1), # 8 R_UA -> CHEST
    )

    SLOT_LABELS: tuple[str, ...] = (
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

    def __init__(self) -> None:
        self.enabled: bool = True
        self._accel_trusted_mask: int = 0x1FF

        self._head_shift_m: float = 0.10
        self._neck_length_m: float = 0.10
        self._last_step_ns: int = 0
        self._sim_time_s: float = 0.0
        self._last_eval_s: float = 0.0

        n = self.NUM_SLOTS
        # Per-slot lifecycle & identity tracking (live skeleton mode)
        self._bound_tracker: list[Optional[Tracker]] = [None] * n
        self._bound_proto_ver: list[int] = [-1] * n
        self._resolved_op: list[int] = [0] * n
        self._candidate_op: list[int] = [0] * n
        self._slot_stage: list[int] = [self.STAGE_MONITORING] * n
        self._slot_trusted: list[bool] = [True] * n
        self._last_r0: list[float] = [math.nan] * n
        self._last_r_best: list[float] = [math.nan] * n

        # HMD SVF4 + HPF state (3 channels: cervical p_neck)
        self._hmd_svf_init: bool = False
        self._hmd_warmup_s: float = self.SVF_WARMUP_S
        self._ph_prev: list[float] = [0.0, 0.0, 0.0]
        self._py1: list[float] = [0.0, 0.0, 0.0]
        self._py2: list[float] = [0.0, 0.0, 0.0]
        self._py3: list[float] = [0.0, 0.0, 0.0]
        self._py4: list[float] = [0.0, 0.0, 0.0]
        self._ah_hp1: list[float] = [0.0, 0.0, 0.0]
        self._a_hmd_bp: list[float] = [0.0, 0.0, 0.0]
        self._has_prev_hmd_q: bool = False
        self._prev_hmd_q: list[float] = [0.0, 0.0, 0.0, 1.0]
        self._w_hmd_ema_deg_s: float = 0.0
        self._r_hmd_scratch: list[float] = [0.0] * 9
        self._p_neck_scratch: list[float] = [0.0, 0.0, 0.0]

        # Per-slot SVF4 + HPF state (21 channels per slot):
        #  0..8:   9 basis B_{p,q}
        #  9..11:  3 raw sensor a_sens
        #  12..14: 3 aligned world u_0 = R_full * (ax, ay, 0)
        #  15..17: 3 aligned world u_90 = R_full * (-ay, ax, 0)
        #  18..20: 3 aligned world u_z = R_full * (0, 0, az)
        self._slot_ch_stride: int = 21
        slot_total_ch = n * self._slot_ch_stride
        self._slot_svf_init: list[bool] = [False] * n
        self._slot_world_svf_init: list[bool] = [False] * n
        self._slot_warmup_s: list[float] = [self.SVF_WARMUP_S] * n
        self._slot_world_warmup_s: list[float] = [self.SVF_WARMUP_S] * n
        self._s_x_prev: list[float] = [0.0] * slot_total_ch
        self._s_y1: list[float] = [0.0] * slot_total_ch
        self._s_y2: list[float] = [0.0] * slot_total_ch
        self._s_y3: list[float] = [0.0] * slot_total_ch
        self._s_y4: list[float] = [0.0] * slot_total_ch
        self._s_hp1: list[float] = [0.0] * slot_total_ch
        self._s_bp_out: list[float] = [0.0] * slot_total_ch

        # Per-slot Stage-1 sufficient statistics (all-orientation O_24 basis)
        self._n_exc: list[int] = [0] * n
        self._s_h: list[float] = [0.0] * n
        self._sum_gxy: list[float] = [0.0] * n
        self._c_basis: list[float] = [0.0] * (n * self.BASIS_DIM)
        self._g_tri: list[float] = [0.0] * (n * self.TRI_DIM)
        self._n_bouts: list[int] = [0] * n
        self._cur_bout_frames: list[int] = [0] * n
        self._last_bout_end_s: list[float] = [-1e9] * n

        # Per-slot Tier-A g_xy >= 0.70 observable 3-basis stats
        self._rz_n_exc: list[int] = [0] * n
        self._rz_s_h: list[float] = [0.0] * n
        self._rz_c: list[float] = [0.0] * (n * 3)
        self._rz_g: list[float] = [0.0] * (n * 6)
        self._rz_n_bouts: list[int] = [0] * n
        self._rz_cur_bout: list[int] = [0] * n
        self._rz_last_bout_end_s: list[float] = [-1e9] * n

        # Per-slot Stage-1 3D peer anti-correlation accumulators
        peer_pair_total = n * self.MAX_NEIGHBORS
        self._p1_count: list[int] = [0] * peer_pair_total
        self._p1_norm_p: list[float] = [0.0] * peer_pair_total
        self._p1_dot: list[float] = [0.0] * (peer_pair_total * 4)
        self._p1_norm_j: list[float] = [0.0] * (peer_pair_total * 4)
        self._p1_diff: list[float] = [0.0] * (peer_pair_total * 4)

        # Per-slot magnitude correlation stats
        self._mag_n: list[int] = [0] * n
        self._mag_sum_h: list[float] = [0.0] * n
        self._mag_sum_s: list[float] = [0.0] * n
        self._mag_sum_hh: list[float] = [0.0] * n
        self._mag_sum_ss: list[float] = [0.0] * n
        self._mag_sum_hs: list[float] = [0.0] * n

        # Stage-2 active slot 3D verification state (single slot peeled at a time)
        self._active_stage2_slot: int = -1
        self._s2_svf_init: bool = False
        self._s2_warmup_s: float = self.SVF_WARMUP_S
        self._s2_x_prev: list[float] = [0.0, 0.0, 0.0]
        self._s2_y1: list[float] = [0.0, 0.0, 0.0]
        self._s2_y2: list[float] = [0.0, 0.0, 0.0]
        self._s2_y3: list[float] = [0.0, 0.0, 0.0]
        self._s2_y4: list[float] = [0.0, 0.0, 0.0]
        self._s2_hp1: list[float] = [0.0, 0.0, 0.0]
        self._s2_cand_bp: list[float] = [0.0, 0.0, 0.0]
        sp = self.STAGE2_PEERS
        self._s2_count: list[int] = [0] * sp
        self._s2_dot0: list[float] = [0.0] * sp
        self._s2_norm_j0: list[float] = [0.0] * sp
        self._s2_norm_p: list[float] = [0.0] * sp
        self._s2_diff0: list[float] = [0.0] * sp
        self._s2_dot_c: list[float] = [0.0] * sp
        self._s2_norm_jc: list[float] = [0.0] * sp
        self._s2_diff_c: list[float] = [0.0] * sp

        # Pre-allocated scratch buffers for live skeleton packing & Stage-1 peeling
        self._live_p_hmd3: list[float] = [0.0, 0.0, 0.0]
        self._live_q_hmd4: list[float] = [0.0, 0.0, 0.0, 1.0]
        self._live_q_raw36: list[float] = [0.0] * (n * 4)
        self._live_a_sens27: list[float] = [0.0] * (n * 3)
        self._live_q_world_fix36: list[float] = [0.0] * (n * 4)
        self._live_trackers: list[Optional[Tracker]] = [None] * n
        self._scratch_in21: list[float] = [0.0] * self._slot_ch_stride
        self._scratch_rot3: list[float] = [0.0, 0.0, 0.0]
        self._scratch_cand3: list[float] = [0.0, 0.0, 0.0]
        self._scratch_r24: list[float] = [0.0] * O24_COUNT
        self._scratch_peer_r4: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._scratch_peer_votes: list[int] = [0, 0, 0, 0]
        self._scratch_peer_sum_r0: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._scratch_peer_sum_r_best: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._peel_slots: list[int] = [0] * n
        self._peel_cands: list[int] = [0] * n
        self._peel_r0: list[float] = [0.0] * n
        self._peel_r_best: list[float] = [0.0] * n

    @property
    def accelTrustedMask(self) -> int:
        """9-bit mask: bit ``k`` is 1 iff slot ``k``'s accel polarity is trusted."""
        return self._accel_trusted_mask

    def setHeadNeckOffsets(self, headShift: float, neckLength: float) -> None:
        hs = float(headShift)
        nl = float(neckLength)
        if math.isfinite(hs) and hs >= 0.0:
            self._head_shift_m = hs
        if math.isfinite(nl) and nl >= 0.0:
            self._neck_length_m = nl

    def getResolvedOp(self, slot: int) -> int:
        return self._resolved_op[slot] if 0 <= slot < self.NUM_SLOTS else 0

    def isSlotTrusted(self, slot: int) -> bool:
        return self._slot_trusted[slot] if 0 <= slot < self.NUM_SLOTS else True

    def getStage(self, slot: int) -> int:
        return self._slot_stage[slot] if 0 <= slot < self.NUM_SLOTS else self.STAGE_MONITORING

    def getCandidateOp(self, slot: int) -> int:
        return self._candidate_op[slot] if 0 <= slot < self.NUM_SLOTS else 0

    def getLastIdentityCorr(self, slot: int) -> float:
        return self._last_r0[slot] if 0 <= slot < self.NUM_SLOTS else math.nan

    def snapshot(self) -> AccelPolaritySnapshot:
        """Return an immutable status snapshot of all 9 slots."""
        slots = tuple(
            AccelPolaritySlotStatus(
                slot=j,
                label=self.SLOT_LABELS[j],
                stage=self._slot_stage[j],
                trusted=self._slot_trusted[j],
                resolvedOp=self._resolved_op[j],
                resolvedOpLabel=o24_label(self._resolved_op[j]),
                candidateOp=self._candidate_op[j],
                candidateOpLabel=o24_label(self._candidate_op[j]),
                lastIdentityCorr=self._last_r0[j],
                lastBestCorr=self._last_r_best[j],
            )
            for j in range(self.NUM_SLOTS)
        )
        quarantined = bin((~self._accel_trusted_mask) & 0x1FF).count("1")
        return AccelPolaritySnapshot(
            enabled=self.enabled,
            accelTrustedMask=self._accel_trusted_mask,
            quarantinedCount=quarantined,
            activeStage2Slot=self._active_stage2_slot,
            simTimeS=self._sim_time_s,
            slots=slots,
        )

    def onPauseTracking(self) -> None:
        """Reset causal SVF4 continuity without discarding stats or confirmed ops."""
        self._clear_svf_continuity()

    def onFullReset(self) -> None:
        """Reset SVF4 continuity and any in-progress Stage-2 verification buffer."""
        self._clear_svf_continuity()
        if self._active_stage2_slot >= 0:
            self._clear_stage2_accumulators()

    def reset(self) -> None:
        """Full cold reset returning all slots to identity and trusted."""
        self._last_step_ns = 0
        self._sim_time_s = 0.0
        self._last_eval_s = 0.0
        self._clear_svf_continuity()
        for j in range(self.NUM_SLOTS):
            self._bound_tracker[j] = None
            self._bound_proto_ver[j] = -1
            self._resolved_op[j] = 0
            self._candidate_op[j] = 0
            self._slot_stage[j] = self.STAGE_MONITORING
            self._slot_trusted[j] = True
            self._last_r0[j] = math.nan
            self._last_r_best[j] = math.nan
            self._clear_slot_stage1_stats(j)
        self._active_stage2_slot = -1
        self._clear_stage2_accumulators()
        self._accel_trusted_mask = 0x1FF

    def _clear_svf_continuity(self) -> None:
        self._last_step_ns = 0
        self._hmd_svf_init = False
        self._hmd_warmup_s = self.SVF_WARMUP_S
        self._has_prev_hmd_q = False
        self._w_hmd_ema_deg_s = 0.0
        self._a_hmd_bp[0] = 0.0
        self._a_hmd_bp[1] = 0.0
        self._a_hmd_bp[2] = 0.0
        for j in range(self.NUM_SLOTS):
            self._slot_svf_init[j] = False
            self._slot_world_svf_init[j] = False
            self._slot_warmup_s[j] = self.SVF_WARMUP_S
            self._slot_world_warmup_s[j] = self.SVF_WARMUP_S
        self._s2_svf_init = False
        self._s2_warmup_s = self.SVF_WARMUP_S

    def _clear_slot_stage1_stats(self, j: int) -> None:
        self._n_exc[j] = 0
        self._s_h[j] = 0.0
        self._sum_gxy[j] = 0.0
        c_start = j * self.BASIS_DIM
        for i in range(c_start, c_start + self.BASIS_DIM):
            self._c_basis[i] = 0.0
        g_start = j * self.TRI_DIM
        for i in range(g_start, g_start + self.TRI_DIM):
            self._g_tri[i] = 0.0
        self._n_bouts[j] = 0
        self._cur_bout_frames[j] = 0
        self._last_bout_end_s[j] = -1e9

        self._rz_n_exc[j] = 0
        self._rz_s_h[j] = 0.0
        rzc = j * 3
        self._rz_c[rzc] = 0.0
        self._rz_c[rzc + 1] = 0.0
        self._rz_c[rzc + 2] = 0.0
        rzg = j * 6
        for i in range(rzg, rzg + 6):
            self._rz_g[i] = 0.0
        self._rz_n_bouts[j] = 0
        self._rz_cur_bout[j] = 0
        self._rz_last_bout_end_s[j] = -1e9

        self._clear_slot_peer3d_stats(j)

        self._mag_n[j] = 0
        self._mag_sum_h[j] = 0.0
        self._mag_sum_s[j] = 0.0
        self._mag_sum_hh[j] = 0.0
        self._mag_sum_ss[j] = 0.0
        self._mag_sum_hs[j] = 0.0

    def _clear_slot_peer3d_stats(self, j: int) -> None:
        p_start = j * self.MAX_NEIGHBORS
        p_end = p_start + self.MAX_NEIGHBORS
        for idx in range(p_start, p_end):
            self._p1_count[idx] = 0
            self._p1_norm_p[idx] = 0.0
        for idx in range(p_start * 4, p_end * 4):
            self._p1_dot[idx] = 0.0
            self._p1_norm_j[idx] = 0.0
            self._p1_diff[idx] = 0.0
        # Also clear reverse references where slot j is a neighbor of another slot
        for s in range(self.NUM_SLOTS):
            nbrs = self.PEER_NEIGHBORS[s]
            for pi in range(self.MAX_NEIGHBORS):
                if nbrs[pi] == j:
                    idx = s * self.MAX_NEIGHBORS + pi
                    self._p1_count[idx] = 0
                    self._p1_norm_p[idx] = 0.0
                    o4 = idx * 4
                    for k in range(o4, o4 + 4):
                        self._p1_dot[k] = 0.0
                        self._p1_norm_j[k] = 0.0
                        self._p1_diff[k] = 0.0

    def _clear_stage2_accumulators(self) -> None:
        self._s2_svf_init = False
        self._s2_warmup_s = self.SVF_WARMUP_S
        for i in range(self.STAGE2_PEERS):
            self._s2_count[i] = 0
            self._s2_dot0[i] = 0.0
            self._s2_norm_j0[i] = 0.0
            self._s2_norm_p[i] = 0.0
            self._s2_diff0[i] = 0.0
            self._s2_dot_c[i] = 0.0
            self._s2_norm_jc[i] = 0.0
            self._s2_diff_c[i] = 0.0

    def _rebuild_trusted_mask(self) -> None:
        mask = 0
        for j in range(self.NUM_SLOTS):
            if self._slot_trusted[j]:
                mask |= 1 << j
        self._accel_trusted_mask = mask

    def _start_stage2(self, slot: int) -> None:
        self._active_stage2_slot = slot
        self._clear_stage2_accumulators()

    def _select_next_stage2_slot(self) -> None:
        best_slot = -1
        best_r0 = math.inf
        for j in range(self.NUM_SLOTS):
            if self._slot_stage[j] == self.STAGE_QUARANTINED:
                r = self._last_r0[j] if math.isfinite(self._last_r0[j]) else 0.0
                if r < best_r0:
                    best_r0 = r
                    best_slot = j
        if best_slot >= 0:
            self._start_stage2(best_slot)
        else:
            self._active_stage2_slot = -1
            self._clear_stage2_accumulators()

    @staticmethod
    def _device_proto_version(tr: Optional[Tracker]) -> int:
        if tr is None or tr.device is None:
            return -1
        pv = getattr(tr.device, "protocolVersion", None)
        if isinstance(pv, int) and not isinstance(pv, bool):
            return pv
        return -1

    @staticmethod
    def _live_physical_imu(t: Optional[Tracker]) -> Optional[Tracker]:
        if t is not None and t.status.sendData and is_physical_imu_with_accel(t):
            return t
        return None

    def ingestFromSkeleton(
        self,
        skeleton: HumanSkeleton,
        nowNs: Optional[int] = None,
    ) -> int:
        """Alias of ``updateFromSkeleton``."""
        return self.updateFromSkeleton(skeleton, nowNs)

    def updateFromSkeleton(
        self,
        skeleton: HumanSkeleton,
        nowNs: Optional[int] = None,
    ) -> int:
        """Live 200+ Hz entry point (internally decimated to 50 Hz).

        Reads ONLY raw sensor rotation and raw sensor-local acceleration
        (``getRawSensorAcceleration()``) so committed polarity fixes never cause
        self-feedback.

        Returns 9-bit mask of slots whose ``(accelPolarityOp, accelPolarityTrusted)``
        transitioned on this tick.
        """
        if not self.enabled or skeleton.getPauseTracking():
            return 0
        t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        if self._last_step_ns != 0:
            d_ns = t_ns - self._last_step_ns
            if 0 <= d_ns < self.MIN_DT_NS:
                return 0

        hpm = skeleton.humanPoseManager
        self.setHeadNeckOffsets(
            headShift=float(hpm.getOffset(SkeletonConfigOffsets.HEAD)),
            neckLength=float(hpm.getOffset(SkeletonConfigOffsets.NECK)),
        )

        hip_live = self._live_physical_imu(skeleton.hipTracker)
        waist_live = self._live_physical_imu(skeleton.waistTracker)
        chest_live = self._live_physical_imu(skeleton.chestTracker)
        upper_chest_live = self._live_physical_imu(skeleton.upperChestTracker)
        live_trackers = self._live_trackers
        live_trackers[0] = hip_live if hip_live is not None else waist_live
        live_trackers[1] = waist_live if hip_live is not None else None
        live_trackers[2] = chest_live if chest_live is not None else upper_chest_live
        live_trackers[3] = self._live_physical_imu(skeleton.leftUpperLegTracker)
        live_trackers[4] = self._live_physical_imu(skeleton.rightUpperLegTracker)
        live_trackers[5] = self._live_physical_imu(skeleton.leftLowerLegTracker)
        live_trackers[6] = self._live_physical_imu(skeleton.rightLowerLegTracker)
        live_trackers[7] = self._live_physical_imu(skeleton.leftUpperArmTracker)
        live_trackers[8] = self._live_physical_imu(skeleton.rightUpperArmTracker)

        sync_changed_mask = 0
        conn_mask = 0
        fresh_mask = 0
        world_fix_mask = 0

        live_q_raw = self._live_q_raw36
        live_a_sens = self._live_a_sens27
        live_q_wf = self._live_q_world_fix36

        for j in range(self.NUM_SLOTS):
            tr = live_trackers[j]
            if tr is not self._bound_tracker[j]:
                sync_changed_mask |= self._on_slot_tracker_bound(j, tr)
            elif tr is not None:
                proto = self._device_proto_version(tr)
                if self._bound_proto_ver[j] > 0 and proto > 0 and self._bound_proto_ver[j] != proto:
                    self._bound_proto_ver[j] = proto
                    tr.resetAccelPolarity()
                    self._reset_single_slot(j)
                    sync_changed_mask |= 1 << j
                elif self._bound_proto_ver[j] <= 0 and proto > 0:
                    self._bound_proto_ver[j] = proto

            if tr is None:
                continue
            conn_mask |= 1 << j
            ldt = tr.lastDataTickNs
            age_ms = max(0.0, (t_ns - ldt) * 1e-6) if ldt > 0 else 0.0
            if age_ms > hard_packet_age_ms(tr):
                continue
            q_raw = tr.getRawRotation()
            a_sens = tr.getRawSensorAcceleration()
            if (not ik_math.isFiniteNonZeroQuat(q_raw)) or (not ik_math.isFiniteVec3(a_sens)):
                continue
            q_off = j * 4
            live_q_raw[q_off] = float(q_raw.x)
            live_q_raw[q_off + 1] = float(q_raw.y)
            live_q_raw[q_off + 2] = float(q_raw.z)
            live_q_raw[q_off + 3] = float(q_raw.w)
            a_off = j * 3
            live_a_sens[a_off] = float(a_sens.x)
            live_a_sens[a_off + 1] = float(a_sens.y)
            live_a_sens[a_off + 2] = float(a_sens.z)
            fresh_mask |= 1 << j

            if tr.allowReset and (not tr.needReset):
                q_wf = tr.resetsHandler.getWorldHeadingFix()
                if ik_math.isFiniteNonZeroQuat(q_wf):
                    live_q_wf[q_off] = float(q_wf.x)
                    live_q_wf[q_off + 1] = float(q_wf.y)
                    live_q_wf[q_off + 2] = float(q_wf.z)
                    live_q_wf[q_off + 3] = float(q_wf.w)
                    world_fix_mask |= 1 << j

        head = skeleton.headTracker
        hmd_fresh = False
        if head is not None and head.status.sendData and head.hasPosition and head.hasRotation:
            h_ldt = head.lastDataTickNs
            h_age_ms = max(0.0, (t_ns - h_ldt) * 1e-6) if h_ldt > 0 else 0.0
            if h_age_ms <= hard_packet_age_ms(head):
                ph = head.position
                qh = head.getRotation()
                if ik_math.isFiniteVec3(ph) and ik_math.isFiniteNonZeroQuat(qh):
                    self._live_p_hmd3[0] = float(ph.x)
                    self._live_p_hmd3[1] = float(ph.y)
                    self._live_p_hmd3[2] = float(ph.z)
                    self._live_q_hmd4[0] = float(qh.x)
                    self._live_q_hmd4[1] = float(qh.y)
                    self._live_q_hmd4[2] = float(qh.z)
                    self._live_q_hmd4[3] = float(qh.w)
                    hmd_fresh = True

        step_changed = self.ingestDirect(
            nowNs=t_ns,
            pHmd3=self._live_p_hmd3,
            qHmd4=self._live_q_hmd4,
            hmdFresh=hmd_fresh,
            qRaw36=live_q_raw,
            aSens27=live_a_sens,
            freshMask=fresh_mask,
            connMask=conn_mask,
            qWorldFix36=live_q_wf,
            worldFixMask=world_fix_mask,
        )

        total_changed = sync_changed_mask | step_changed
        if total_changed != 0:
            for j in range(self.NUM_SLOTS):
                if (total_changed & (1 << j)) == 0:
                    continue
                tr = live_trackers[j]
                if tr is None:
                    continue
                op = self._resolved_op[j]
                trusted = self._slot_trusted[j]
                if tr.accelPolarityOp != op:
                    tr.accelPolarityOp = op
                if tr.accelPolarityTrusted != trusted:
                    tr.accelPolarityTrusted = trusted
        return total_changed

    def _on_slot_tracker_bound(self, slot: int, tr: Optional[Tracker]) -> int:
        self._bound_tracker[slot] = tr
        self._bound_proto_ver[slot] = self._device_proto_version(tr)
        self._clear_slot_stage1_stats(slot)
        self._slot_svf_init[slot] = False
        self._slot_world_svf_init[slot] = False
        self._slot_warmup_s[slot] = self.SVF_WARMUP_S
        self._slot_world_warmup_s[slot] = self.SVF_WARMUP_S
        self._last_r0[slot] = math.nan
        self._last_r_best[slot] = math.nan
        if tr is None:
            self._resolved_op[slot] = 0
            self._candidate_op[slot] = 0
            self._slot_stage[slot] = self.STAGE_MONITORING
            self._slot_trusted[slot] = True
            if self._active_stage2_slot == slot:
                self._select_next_stage2_slot()
            self._rebuild_trusted_mask()
            return 0
        op = int(tr.accelPolarityOp)
        if op < 0:
            op = 0
        elif op >= O24_COUNT:
            op = O24_COUNT - 1
        trusted = bool(tr.accelPolarityTrusted)
        if op == 0 and (not trusted):
            # Unconfirmed quarantine rebind after brief timeout: restore trusted monitoring
            # so downstream modules resync and Stage 1 can re-detect cleanly.
            self._resolved_op[slot] = 0
            self._candidate_op[slot] = 0
            self._slot_stage[slot] = self.STAGE_MONITORING
            self._slot_trusted[slot] = True
            tr.accelPolarityTrusted = True
            if self._active_stage2_slot == slot:
                self._select_next_stage2_slot()
            self._rebuild_trusted_mask()
            return 1 << slot
        self._resolved_op[slot] = op
        self._candidate_op[slot] = op
        self._slot_trusted[slot] = trusted
        self._slot_stage[slot] = self.STAGE_CONFIRMED if op != 0 else self.STAGE_MONITORING
        if self._active_stage2_slot == slot:
            self._select_next_stage2_slot()
        self._rebuild_trusted_mask()
        return 0

    def _reset_single_slot(self, slot: int) -> None:
        self._clear_slot_stage1_stats(slot)
        self._slot_svf_init[slot] = False
        self._slot_world_svf_init[slot] = False
        self._slot_warmup_s[slot] = self.SVF_WARMUP_S
        self._slot_world_warmup_s[slot] = self.SVF_WARMUP_S
        self._resolved_op[slot] = 0
        self._candidate_op[slot] = 0
        self._slot_stage[slot] = self.STAGE_MONITORING
        self._slot_trusted[slot] = True
        self._last_r0[slot] = math.nan
        self._last_r_best[slot] = math.nan
        if self._active_stage2_slot == slot:
            self._select_next_stage2_slot()
        self._rebuild_trusted_mask()

    def ingestDirect(
        self,
        nowNs: int,
        pHmd3: Sequence[float],
        qHmd4: Sequence[float],
        hmdFresh: bool,
        qRaw36: Sequence[float],
        aSens27: Sequence[float],
        freshMask: int,
        connMask: int,
        qWorldFix36: Optional[Sequence[float]] = None,
        worldFixMask: Optional[int] = None,
    ) -> int:
        """Deterministic direct ingest for offline replay and unit tests.

        Quaternions (``qHmd4``, ``qRaw36``, ``qWorldFix36``) use ``[x, y, z, w]``
        layout matching ``TrackerAccelPolarityMonitor.kt:668-988``.
        """
        if not self.enabled:
            return 0
        t_ns = int(nowNs)
        wf_mask = int(connMask) if worldFixMask is None else int(worldFixMask)

        if self._last_step_ns == 0:
            self._last_step_ns = t_ns
            dt = 0.02
        else:
            d_ns = t_ns - self._last_step_ns
            if 0 <= d_ns < self.MIN_DT_NS:
                return 0
            self._last_step_ns = t_ns
            dt = d_ns * 1e-9

        if (not math.isfinite(dt)) or dt <= 0.0 or dt > self.MAX_DT_S:
            self._clear_svf_continuity()
            self._last_step_ns = t_ns
            return 0
        self._sim_time_s += dt

        a = self.WC * dt
        e = math.exp(-a)
        a2 = 0.5 * a * a
        a3 = a2 * a / 3.0
        eh = math.exp(-self.HP_WC * dt)
        one_minus_eh = 1.0 - eh

        # Step HMD cervical neck pivot SVF4 + HPF
        hmd_usable = False
        if (
            hmdFresh
            and len(pHmd3) >= 3
            and len(qHmd4) >= 4
            and math.isfinite(float(pHmd3[0]))
            and math.isfinite(float(pHmd3[1]))
            and math.isfinite(float(pHmd3[2]))
            and self._is_finite_non_zero_quat4(qHmd4, 0)
        ):
            hqx = float(qHmd4[0])
            hqy = float(qHmd4[1])
            hqz = float(qHmd4[2])
            hqw = float(qHmd4[3])
            r_hmd = self._r_hmd_scratch
            ik_math.quatToMat3(hqx, hqy, hqz, hqw, r_hmd, 0)
            hs = self._head_shift_m
            nl = self._neck_length_m
            p_neck = self._p_neck_scratch
            p_neck[0] = float(pHmd3[0]) + hs * r_hmd[2] - nl * r_hmd[1]
            p_neck[1] = float(pHmd3[1]) + hs * r_hmd[5] - nl * r_hmd[4]
            p_neck[2] = float(pHmd3[2]) + hs * r_hmd[8] - nl * r_hmd[7]

            prev_hq = self._prev_hmd_q
            if not self._has_prev_hmd_q:
                prev_hq[0] = hqx
                prev_hq[1] = hqy
                prev_hq[2] = hqz
                prev_hq[3] = hqw
                self._has_prev_hmd_q = True
                self._w_hmd_ema_deg_s = 0.0
            else:
                ang_deg = self._quat_angle_deg_8(
                    hqx, hqy, hqz, hqw,
                    prev_hq[0], prev_hq[1], prev_hq[2], prev_hq[3],
                )
                inst_w = min(2000.0, ang_deg / dt)
                prev_hq[0] = hqx
                prev_hq[1] = hqy
                prev_hq[2] = hqz
                prev_hq[3] = hqw
                alpha = dt / (0.04 + dt)
                self._w_hmd_ema_deg_s += alpha * (inst_w - self._w_hmd_ema_deg_s)

            if not self._hmd_svf_init:
                for i in range(3):
                    v = p_neck[i]
                    self._ph_prev[i] = v
                    self._py1[i] = v
                    self._py2[i] = v
                    self._py3[i] = v
                    self._py4[i] = v
                    self._ah_hp1[i] = 0.0
                    self._a_hmd_bp[i] = 0.0
                self._hmd_svf_init = True
                self._hmd_warmup_s = self.SVF_WARMUP_S
            else:
                wc2 = self.WC2
                ph_prev = self._ph_prev
                py1 = self._py1
                py2 = self._py2
                py3 = self._py3
                py4 = self._py4
                ah_hp1 = self._ah_hp1
                a_hmd_bp = self._a_hmd_bp
                for i in range(3):
                    pn = p_neck[i]
                    pu = 0.5 * (ph_prev[i] + pn)
                    ph_prev[i] = pn
                    pe1 = py1[i] - pu
                    pe2 = py2[i] - pu
                    pe3 = py3[i] - pu
                    pe4 = py4[i] - pu
                    ny1 = pu + e * pe1
                    ny2 = pu + e * (pe2 + a * pe1)
                    ny3 = pu + e * (pe3 + a * pe2 + a2 * pe1)
                    ny4 = pu + e * (pe4 + a * pe3 + a2 * pe2 + a3 * pe1)
                    py1[i] = ny1
                    py2[i] = ny2
                    py3[i] = ny3
                    py4[i] = ny4
                    ah_raw = wc2 * (ny2 - 2.0 * ny3 + ny4)
                    hp = eh * ah_hp1[i] + one_minus_eh * ah_raw
                    ah_hp1[i] = hp
                    a_hmd_bp[i] = ah_raw - hp
                if self._hmd_warmup_s > 0.0:
                    self._hmd_warmup_s = max(0.0, self._hmd_warmup_s - dt)
                hmd_usable = self._hmd_warmup_s <= 0.0
        else:
            self._hmd_svf_init = False
            self._hmd_warmup_s = self.SVF_WARMUP_S
            self._has_prev_hmd_q = False
            self._w_hmd_ema_deg_s = 0.0

        ay_hmd = self._a_hmd_bp[1]
        m_hmd = math.sqrt(
            self._a_hmd_bp[0] * self._a_hmd_bp[0]
            + ay_hmd * ay_hmd
            + self._a_hmd_bp[2] * self._a_hmd_bp[2]
        )
        hmd_calm = hmd_usable and (self._w_hmd_ema_deg_s <= self.MAX_W_HMD_DEG_S)
        hmd_excited_y = hmd_calm and (abs(ay_hmd) > self.EXC_AY_HMD_MIN)

        # Step per-slot SVF4 (9 basis B_{p,q} + 3 a_sens + 9 linear world channels)
        stage2_active = self._active_stage2_slot >= 0
        slot_warmed_mask = 0
        slot_world_warmed_mask = 0
        max_a_sq = self.MAX_A_SENS_MPS2 * self.MAX_A_SENS_MPS2
        stride = self._slot_ch_stride
        scratch_in = self._scratch_in21
        s_bp = self._s_bp_out

        for j in range(self.NUM_SLOTS):
            bit = 1 << j
            ok = (
                (connMask & bit) != 0
                and (freshMask & bit) != 0
                and self._is_finite_non_zero_quat4(qRaw36, j * 4)
                and self._is_finite_vec3_arr(aSens27, j * 3)
            )
            if not ok:
                self._slot_svf_init[j] = False
                self._slot_world_svf_init[j] = False
                self._slot_warmup_s[j] = self.SVF_WARMUP_S
                self._slot_world_warmup_s[j] = self.SVF_WARMUP_S
                continue

            a_off = j * 3
            ax = float(aSens27[a_off])
            ay = float(aSens27[a_off + 1])
            az = float(aSens27[a_off + 2])
            if (ax * ax + ay * ay + az * az) > max_a_sq:
                self._slot_svf_init[j] = False
                self._slot_world_svf_init[j] = False
                self._slot_warmup_s[j] = self.SVF_WARMUP_S
                self._slot_world_warmup_s[j] = self.SVF_WARMUP_S
                continue

            q_off = j * 4
            qx = float(qRaw36[q_off])
            qy = float(qRaw36[q_off + 1])
            qz = float(qRaw36[q_off + 2])
            qw = float(qRaw36[q_off + 3])
            q_inv = 1.0 / math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            qx *= q_inv
            qy *= q_inv
            qz *= q_inv
            qw *= q_inv

            # Row 1 of R(q_raw) = g_hat_sens = q_raw.inv().sandwich((0, 1, 0)) (yaw-invariant)
            gx = 2.0 * (qx * qy + qw * qz)
            gy = 1.0 - 2.0 * (qx * qx + qz * qz)
            gz = 2.0 * (qy * qz - qw * qx)

            # 9 basis products B_{p,q} = g_p * a_q
            scratch_in[0] = gx * ax
            scratch_in[1] = gx * ay
            scratch_in[2] = gx * az
            scratch_in[3] = gy * ax
            scratch_in[4] = gy * ay
            scratch_in[5] = gy * az
            scratch_in[6] = gz * ax
            scratch_in[7] = gz * ay
            scratch_in[8] = gz * az

            # 3 raw sensor channels (for O_24-invariant norm correlation)
            scratch_in[9] = ax
            scratch_in[10] = ay
            scratch_in[11] = az

            has_world_fix = (wf_mask & bit) != 0 and (
                qWorldFix36 is None or self._is_finite_non_zero_quat4(qWorldFix36, q_off)
            )
            want_world = has_world_fix and (stage2_active or qWorldFix36 is not None)
            if want_world:
                self._pack_slot_world_linear(j, qx, qy, qz, qw, ax, ay, az, qWorldFix36, q_off)

            ch_base = j * stride
            if not self._slot_svf_init[j]:
                self._seed_slot_channels(ch_base, 0, 12)
                self._slot_svf_init[j] = True
                self._slot_warmup_s[j] = self.SVF_WARMUP_S
                if want_world:
                    self._seed_slot_channels(ch_base, 12, stride)
                    self._slot_world_svf_init[j] = True
                    self._slot_world_warmup_s[j] = self.SVF_WARMUP_S
                else:
                    self._slot_world_svf_init[j] = False
                    self._slot_world_warmup_s[j] = self.SVF_WARMUP_S
                continue

            self._step_slot_channels(ch_base, 0, 12, a, e, a2, a3, eh, one_minus_eh)
            if want_world:
                if not self._slot_world_svf_init[j]:
                    self._seed_slot_channels(ch_base, 12, stride)
                    self._slot_world_svf_init[j] = True
                    self._slot_world_warmup_s[j] = self.SVF_WARMUP_S
                else:
                    self._step_slot_channels(ch_base, 12, stride, a, e, a2, a3, eh, one_minus_eh)
                    if self._slot_world_warmup_s[j] > 0.0:
                        self._slot_world_warmup_s[j] = max(0.0, self._slot_world_warmup_s[j] - dt)
                    if self._slot_world_warmup_s[j] <= 0.0:
                        slot_world_warmed_mask |= bit
            else:
                self._slot_world_svf_init[j] = False
                self._slot_world_warmup_s[j] = self.SVF_WARMUP_S

            if self._slot_warmup_s[j] > 0.0:
                self._slot_warmup_s[j] = max(0.0, self._slot_warmup_s[j] - dt)
                continue
            slot_warmed_mask |= bit

            # Accumulate Stage-1 basis stats for MONITORING and CONFIRMED slots
            stage_j = self._slot_stage[j]
            if hmd_calm and (stage_j == self.STAGE_MONITORING or stage_j == self.STAGE_CONFIRMED):
                sx = s_bp[ch_base + 9]
                sy = s_bp[ch_base + 10]
                sz = s_bp[ch_base + 11]
                m_sens = math.sqrt(sx * sx + sy * sy + sz * sz)
                if m_hmd > self.MAG_GATE_MPS2 or m_sens > self.MAG_GATE_MPS2:
                    self._mag_n[j] += 1
                    self._mag_sum_h[j] += m_hmd
                    self._mag_sum_s[j] += m_sens
                    self._mag_sum_hh[j] += m_hmd * m_hmd
                    self._mag_sum_ss[j] += m_sens * m_sens
                    self._mag_sum_hs[j] += m_hmd * m_sens

                if hmd_excited_y:
                    gxy = math.hypot(gx, gy)
                    self._n_exc[j] += 1
                    self._s_h[j] += ay_hmd * ay_hmd
                    self._sum_gxy[j] += gxy
                    c_off = j * self.BASIS_DIM
                    c_basis = self._c_basis
                    for m in range(self.BASIS_DIM):
                        c_basis[c_off + m] += ay_hmd * s_bp[ch_base + m]
                    g_off = j * self.TRI_DIM
                    g_tri = self._g_tri
                    u = 0
                    for p in range(self.BASIS_DIM):
                        bp = s_bp[ch_base + p]
                        for q in range(p, self.BASIS_DIM):
                            g_tri[g_off + u] += bp * s_bp[ch_base + q]
                            u += 1
                    if self._n_bouts[j] == 0 or (self._sim_time_s - self._last_bout_end_s[j]) >= self.BOUT_SEP_S:
                        self._cur_bout_frames[j] += 1
                        if self._cur_bout_frames[j] >= self.MIN_BOUT_FRAMES:
                            self._n_bouts[j] += 1
                            self._last_bout_end_s[j] = self._sim_time_s
                            self._cur_bout_frames[j] = 0
                    if gxy >= self.GXY_TIER_A_MIN:
                        self._accumulate_tier_a_rz_stats(j, ch_base, ay_hmd)

        # Accumulate strictly-gated Stage-1 3D peer anti-correlation stats when world fixes are present
        if hmd_calm and qWorldFix36 is not None and slot_world_warmed_mask != 0:
            self._accumulate_stage1_peer3d(slot_world_warmed_mask)

        # Step active Stage-2 3D peer-edge verification (if a slot is currently quarantined)
        active_world_mask = slot_warmed_mask & slot_world_warmed_mask & wf_mask
        if self._active_stage2_slot >= 0:
            self._step_stage2(
                slot=self._active_stage2_slot,
                dt=dt,
                a=a,
                e=e,
                a2=a2,
                a3=a3,
                eh=eh,
                one_minus_eh=one_minus_eh,
                q_raw36=qRaw36,
                a_sens27=aSens27,
                q_world_fix36=qWorldFix36,
                world_fix_mask=wf_mask,
                slot_warmed_mask=slot_warmed_mask & slot_world_warmed_mask,
                hmd_calm=hmd_calm,
                m_hmd=m_hmd,
                ay_hmd=ay_hmd,
            )

        # Evaluate Stage-1 & Stage-2 decision gates at 1.0 Hz
        if (self._sim_time_s - self._last_eval_s) >= self.EVAL_INTERVAL_S:
            self._last_eval_s = self._sim_time_s
            return self._evaluate_decision_gates(active_world_mask)
        return 0

    def _step_stage2(
        self,
        slot: int,
        dt: float,
        a: float,
        e: float,
        a2: float,
        a3: float,
        eh: float,
        one_minus_eh: float,
        q_raw36: Sequence[float],
        a_sens27: Sequence[float],
        q_world_fix36: Optional[Sequence[float]],
        world_fix_mask: int,
        slot_warmed_mask: int,
        hmd_calm: bool,
        m_hmd: float,
        ay_hmd: float,
    ) -> None:
        bit = 1 << slot
        has_wf = (world_fix_mask & bit) != 0 and (
            q_world_fix36 is None or self._is_finite_non_zero_quat4(q_world_fix36, slot * 4)
        )
        if (slot_warmed_mask & bit) == 0 or (not has_wf):
            self._s2_svf_init = False
            self._s2_warmup_s = self.SVF_WARMUP_S
            return

        cand_op = self._candidate_op[slot]
        a_off = slot * 3
        apply_o24_into(
            cand_op,
            float(a_sens27[a_off]),
            float(a_sens27[a_off + 1]),
            float(a_sens27[a_off + 2]),
            self._scratch_cand3,
            0,
        )
        q_off = slot * 4
        self._rotate_vec_by_quat_norm_into(
            float(q_raw36[q_off]),
            float(q_raw36[q_off + 1]),
            float(q_raw36[q_off + 2]),
            float(q_raw36[q_off + 3]),
            self._scratch_cand3[0],
            self._scratch_cand3[1],
            self._scratch_cand3[2],
            self._scratch_rot3,
        )
        if q_world_fix36 is not None:
            self._rotate_vec_by_quat_norm_into(
                float(q_world_fix36[q_off]),
                float(q_world_fix36[q_off + 1]),
                float(q_world_fix36[q_off + 2]),
                float(q_world_fix36[q_off + 3]),
                self._scratch_rot3[0],
                self._scratch_rot3[1],
                self._scratch_rot3[2],
                self._scratch_rot3,
            )

        if not self._s2_svf_init:
            for i in range(3):
                v = self._scratch_rot3[i]
                self._s2_x_prev[i] = v
                self._s2_y1[i] = v
                self._s2_y2[i] = v
                self._s2_y3[i] = v
                self._s2_y4[i] = v
                self._s2_hp1[i] = v
                self._s2_cand_bp[i] = 0.0
            self._s2_svf_init = True
            self._s2_warmup_s = self.SVF_WARMUP_S
            return

        for i in range(3):
            xn = self._scratch_rot3[i]
            u = 0.5 * (self._s2_x_prev[i] + xn)
            self._s2_x_prev[i] = xn
            e1 = self._s2_y1[i] - u
            e2 = self._s2_y2[i] - u
            e3 = self._s2_y3[i] - u
            e4 = self._s2_y4[i] - u
            ny1 = u + e * e1
            ny2 = u + e * (e2 + a * e1)
            ny3 = u + e * (e3 + a * e2 + a2 * e1)
            ny4 = u + e * (e4 + a * e3 + a2 * e2 + a3 * e1)
            self._s2_y1[i] = ny1
            self._s2_y2[i] = ny2
            self._s2_y3[i] = ny3
            self._s2_y4[i] = ny4
            hp = eh * self._s2_hp1[i] + one_minus_eh * ny4
            self._s2_hp1[i] = hp
            self._s2_cand_bp[i] = ny4 - hp

        if self._s2_warmup_s > 0.0:
            self._s2_warmup_s = max(0.0, self._s2_warmup_s - dt)
            return
        if not hmd_calm:
            return

        s_bp = self._s_bp_out
        j_base = slot * self._slot_ch_stride + 12
        j0x = s_bp[j_base] + s_bp[j_base + 6]
        j0y = s_bp[j_base + 1] + s_bp[j_base + 7]
        j0z = s_bp[j_base + 2] + s_bp[j_base + 8]
        jcx = self._s2_cand_bp[0]
        jcy = self._s2_cand_bp[1]
        jcz = self._s2_cand_bp[2]
        n_j0 = j0x * j0x + j0y * j0y + j0z * j0z
        n_jc = jcx * jcx + jcy * jcy + jcz * jcz

        active_world_mask = slot_warmed_mask & world_fix_mask
        neighbors = self.PEER_NEIGHBORS[slot]
        min_peer_exc_sq = self.STAGE2_MIN_PEER_EXC * self.STAGE2_MIN_PEER_EXC
        for pi in range(self.MAX_NEIGHBORS):
            p_slot = neighbors[pi]
            if p_slot < 0:
                continue
            if not self._is_healthy_stage2_peer(p_slot, slot, active_world_mask):
                continue
            p_base = p_slot * self._slot_ch_stride + 12
            px = s_bp[p_base] + s_bp[p_base + 6]
            py = s_bp[p_base + 1] + s_bp[p_base + 7]
            pz = s_bp[p_base + 2] + s_bp[p_base + 8]
            n_p = px * px + py * py + pz * pz
            if n_p < min_peer_exc_sq and abs(ay_hmd) <= self.EXC_AY_HMD_MIN:
                continue
            self._accumulate_stage2_peer(
                pi, j0x, j0y, j0z, n_j0, jcx, jcy, jcz, n_jc, px, py, pz, n_p
            )

        # Peer index 4: HMD cervical-neck fallback when all body neighbors are quarantined
        if m_hmd >= self.EXC_AY_HMD_MIN:
            px = self._a_hmd_bp[0]
            py = self._a_hmd_bp[1]
            pz = self._a_hmd_bp[2]
            self._accumulate_stage2_peer(
                self.MAX_NEIGHBORS,
                j0x, j0y, j0z, n_j0, jcx, jcy, jcz, n_jc,
                px, py, pz, m_hmd * m_hmd,
            )

    def _accumulate_stage2_peer(
        self,
        pi: int,
        j0x: float,
        j0y: float,
        j0z: float,
        n_j0: float,
        jcx: float,
        jcy: float,
        jcz: float,
        n_jc: float,
        px: float,
        py: float,
        pz: float,
        n_p: float,
    ) -> None:
        self._s2_count[pi] += 1
        self._s2_dot0[pi] += j0x * px + j0y * py + j0z * pz
        self._s2_norm_j0[pi] += n_j0
        self._s2_norm_p[pi] += n_p
        d0x = j0x - px
        d0y = j0y - py
        d0z = j0z - pz
        self._s2_diff0[pi] += d0x * d0x + d0y * d0y + d0z * d0z

        self._s2_dot_c[pi] += jcx * px + jcy * py + jcz * pz
        self._s2_norm_jc[pi] += n_jc
        dcx = jcx - px
        dcy = jcy - py
        dcz = jcz - pz
        self._s2_diff_c[pi] += dcx * dcx + dcy * dcy + dcz * dcz

    def _evaluate_decision_gates(self, active_world_mask: int) -> int:
        changed_mask = 0

        # 1. Update r(0) estimates and evaluate Stage-1 triggers across monitoring slots
        n_peel = 0
        for j in range(self.NUM_SLOTS):
            if self._n_exc[j] >= 50:
                self._last_r0[j] = self._eval_op_corr(j, self._resolved_op[j])
            if self._slot_stage[j] != self.STAGE_MONITORING:
                continue

            cand = 0
            cand_r0 = 0.0
            cand_r_best = 0.0

            # Path 1 & 2: Yaw-invariant HMD vertical acceleration basis
            mag_corr = self._compute_corr_mag(j) if self._mag_n[j] >= self.MIN_MAG_FRAMES else 0.0
            mag_ok = (
                self._mag_n[j] >= self.MIN_MAG_FRAMES
                and math.isfinite(mag_corr)
                and mag_corr >= self.MIN_CORR_MAG
            )
            if mag_ok:
                # Path 1: g_xy >= 0.70 observable Tier-A R_z(k*90) basis
                if self._rz_n_exc[j] >= self.MIN_EXC_FRAMES and self._rz_n_bouts[j] >= self.MIN_BOUTS:
                    r_rz0 = self._eval_rz_op_corr(j, 0)
                    if math.isfinite(r_rz0) and r_rz0 < self.HEALTHY_R0_SKIP:
                        rz_cand = self._select_stage1_rz_candidate(j, r_rz0)
                        if rz_cand > 0:
                            cand = rz_cand
                            cand_r0 = r_rz0
                            cand_r_best = self._scratch_r24[rz_cand]

                # Path 2: All-orientation Tier-A / Tier-B O_24 fallback
                if cand == 0 and self._n_exc[j] >= self.MIN_EXC_FRAMES and self._n_bouts[j] >= self.MIN_BOUTS:
                    r0 = self._last_r0[j]
                    if math.isfinite(r0) and r0 < self.HEALTHY_R0_SKIP:
                        o24_cand = self._select_stage1_candidate(j, r0)
                        if o24_cand > 0:
                            cand = o24_cand
                            cand_r0 = r0
                            cand_r_best = self._scratch_r24[o24_cand]

            # Path 3: Strictly-gated Stage-1 3D peer anti-correlation fast path
            if cand == 0:
                vertical_healthy_shield = (
                    (self._n_exc[j] >= 50 and math.isfinite(self._last_r0[j]) and self._last_r0[j] >= self.HEALTHY_R0_SKIP)
                    or (self._rz_n_exc[j] >= 50 and self._eval_rz_op_corr(j, 0) >= self.HEALTHY_R0_SKIP)
                )
                if not vertical_healthy_shield:
                    peer_cand = self._select_stage1_peer3d_candidate(j)
                    if peer_cand > 0:
                        cand = peer_cand
                        cand_r0 = self._scratch_peer_sum_r0[peer_cand]
                        cand_r_best = self._scratch_peer_sum_r_best[peer_cand]

            if cand > 0:
                self._peel_slots[n_peel] = j
                self._peel_cands[n_peel] = cand
                self._peel_r0[n_peel] = cand_r0
                self._peel_r_best[n_peel] = cand_r_best
                n_peel += 1

        # Iterative sparse peeling: stable insertion sort ascending by r(0)
        if n_peel > 1:
            for i in range(1, n_peel):
                s_key = self._peel_slots[i]
                c_key = self._peel_cands[i]
                r0_key = self._peel_r0[i]
                rb_key = self._peel_r_best[i]
                p = i - 1
                while p >= 0 and self._peel_r0[p] > r0_key:
                    self._peel_slots[p + 1] = self._peel_slots[p]
                    self._peel_cands[p + 1] = self._peel_cands[p]
                    self._peel_r0[p + 1] = self._peel_r0[p]
                    self._peel_r_best[p + 1] = self._peel_r_best[p]
                    p -= 1
                self._peel_slots[p + 1] = s_key
                self._peel_cands[p + 1] = c_key
                self._peel_r0[p + 1] = r0_key
                self._peel_r_best[p + 1] = rb_key

        for i in range(n_peel):
            j = self._peel_slots[i]
            cand = self._peel_cands[i]
            self._slot_stage[j] = self.STAGE_QUARANTINED
            self._candidate_op[j] = cand
            self._slot_trusted[j] = False
            self._last_r_best[j] = self._peel_r_best[i]
            changed_mask |= 1 << j
            self._log_stage1_quarantine(j, cand, self._peel_r0[i], self._peel_r_best[i])

        if n_peel > 0:
            self._rebuild_trusted_mask()
            if self._active_stage2_slot < 0:
                self._select_next_stage2_slot()

        # 2. Evaluate active Stage-2 3D peer-edge verification
        if self._active_stage2_slot >= 0:
            changed_mask |= self._evaluate_stage2(self._active_stage2_slot, active_world_mask)

        return changed_mask

    def _select_stage1_candidate(self, slot: int, r0: float) -> int:
        mean_gxy = self._sum_gxy[slot] / max(1, self._n_exc[slot])
        r24 = self._scratch_r24
        r24[0] = r0

        # Tier A: R_z(k*90) physical PCB group (k in 0..3)
        if mean_gxy >= self.MIN_MEAN_GXY:
            best_rz_op = 0
            best_rz_val = -2.0
            for k in range(1, 4):
                rk = self._eval_op_corr(slot, k)
                r24[k] = rk
                if rk > best_rz_val:
                    best_rz_val = rk
                    best_rz_op = k
            second_rz_val = -2.0
            for k in range(4):
                if k != best_rz_op and r24[k] > second_rz_val:
                    second_rz_val = r24[k]
            if best_rz_op == O24_RZ_180:
                if (
                    r0 < self.RZ180_MAX_R0
                    and best_rz_val >= self.RZ180_MIN_R
                    and (best_rz_val - r0) >= self.RZ180_MIN_GAIN
                    and (best_rz_val - second_rz_val) >= self.RZ180_MIN_MARGIN
                ):
                    return best_rz_op
            elif best_rz_op == O24_RZ_90 or best_rz_op == O24_RZ_270:
                if (
                    r0 < self.RZ90_MAX_R0
                    and best_rz_val >= self.RZ90_MIN_R
                    and (best_rz_val - r0) >= self.RZ90_MIN_GAIN
                    and (best_rz_val - second_rz_val) >= self.RZ90_MIN_MARGIN
                ):
                    return best_rz_op
        else:
            for k in range(1, 4):
                r24[k] = self._eval_op_corr(slot, k)

        # Tier B: General O_24 (op in 4..23) requiring strict global uniqueness across all 24 ops
        best_all_op = 0
        best_all_val = r24[0]
        for op in range(1, O24_COUNT):
            r = r24[op] if op <= 3 else self._eval_op_corr(slot, op)
            r24[op] = r
            if r > best_all_val:
                best_all_val = r
                best_all_op = op
        if best_all_op < 4:
            return 0
        second_all_val = -2.0
        for op in range(O24_COUNT):
            if op != best_all_op and r24[op] > second_all_val:
                second_all_val = r24[op]
        if (
            r0 < self.O24_MAX_R0
            and best_all_val >= self.O24_MIN_R
            and (best_all_val - r0) >= self.O24_MIN_GAIN
            and (best_all_val - second_all_val) >= self.O24_MIN_MARGIN
        ):
            return best_all_op
        return 0

    def _evaluate_stage2(self, slot: int, active_world_mask: int) -> int:
        any_healthy_neighbor = False
        neighbors = self.PEER_NEIGHBORS[slot]
        for pi in range(self.MAX_NEIGHBORS):
            p_slot = neighbors[pi]
            if p_slot >= 0 and self._is_healthy_stage2_peer(p_slot, slot, active_world_mask):
                any_healthy_neighbor = True
                break

        best_pi = -1
        best_rc = -2.0
        best_r0 = 0.0
        best_rms0 = 0.0
        best_rmsc = 0.0
        max_count = 0

        start_pi = 0 if any_healthy_neighbor else self.MAX_NEIGHBORS
        end_pi = self.MAX_NEIGHBORS if any_healthy_neighbor else self.STAGE2_PEERS
        for pi in range(start_pi, end_pi):
            cnt = self._s2_count[pi]
            if cnt > max_count:
                max_count = cnt
            if cnt < self.STAGE2_MIN_FRAMES:
                continue
            r0 = self._s2_dot0[pi] / math.sqrt(max(1e-12, self._s2_norm_j0[pi] * self._s2_norm_p[pi]))
            rc = self._s2_dot_c[pi] / math.sqrt(max(1e-12, self._s2_norm_jc[pi] * self._s2_norm_p[pi]))
            if math.isfinite(rc) and math.isfinite(r0) and rc > best_rc:
                best_rc = rc
                best_r0 = r0
                best_rms0 = math.sqrt(self._s2_diff0[pi] / cnt)
                best_rmsc = math.sqrt(self._s2_diff_c[pi] / cnt)
                best_pi = pi

        if best_pi >= 0:
            rms_drop = (1.0 - best_rmsc / best_rms0) if best_rms0 > 1e-6 else 0.0
            if (
                best_rc >= self.STAGE2_MIN_R3D
                and (best_rc - best_r0) >= self.STAGE2_MIN_R3D_GAIN
                and rms_drop >= self.STAGE2_MIN_RMS_DROP
            ):
                op = self._candidate_op[slot]
                self._resolved_op[slot] = op
                self._slot_trusted[slot] = True
                self._slot_stage[slot] = self.STAGE_CONFIRMED
                self._rebuild_trusted_mask()
                self._log_stage2_commit(slot, op, best_r0, best_rc, rms_drop)
                self._select_next_stage2_slot()
                return 1 << slot

        if max_count >= self.STAGE2_MAX_FRAMES:
            if best_pi >= 0 and best_r0 >= self.STAGE2_FALSE_ALARM_R0 and best_rms0 < best_rmsc:
                # Stage-2 3D peers confirm identity accel is healthy -> lift quarantine
                self._resolved_op[slot] = 0
                self._candidate_op[slot] = 0
                self._slot_trusted[slot] = True
                self._slot_stage[slot] = self.STAGE_MONITORING
                self._clear_slot_stage1_stats(slot)
                self._rebuild_trusted_mask()
                self._select_next_stage2_slot()
                return 1 << slot
            # Confirmed unresolvable accel anomaly -> keep quarantined, advance peeling
            self._resolved_op[slot] = 0
            self._slot_trusted[slot] = False
            self._slot_stage[slot] = self.STAGE_UNRESOLVABLE
            self._rebuild_trusted_mask()
            self._select_next_stage2_slot()
        return 0

    def _pack_slot_world_linear(
        self,
        j: int,
        qx: float,
        qy: float,
        qz: float,
        qw: float,
        ax: float,
        ay: float,
        az: float,
        q_world_fix36: Optional[Sequence[float]],
        q_off: int,
    ) -> None:
        peer_op = self._resolved_op[j]
        if peer_op == 0:
            lx, ly, lz = ax, ay, az
        else:
            apply_o24_into(peer_op, ax, ay, az, self._scratch_cand3, 0)
            lx = self._scratch_cand3[0]
            ly = self._scratch_cand3[1]
            lz = self._scratch_cand3[2]

        apply_wf = q_world_fix36 is not None and self._is_finite_non_zero_quat4(q_world_fix36, q_off)
        if apply_wf and q_world_fix36 is not None:
            wfx = float(q_world_fix36[q_off])
            wfy = float(q_world_fix36[q_off + 1])
            wfz = float(q_world_fix36[q_off + 2])
            wfw = float(q_world_fix36[q_off + 3])
        else:
            wfx = wfy = wfz = 0.0
            wfw = 1.0

        rot3 = self._scratch_rot3
        scratch_in = self._scratch_in21

        # u_0 = R_full * (lx, ly, 0)
        self._rotate_vec_by_quat_into(qx, qy, qz, qw, lx, ly, 0.0, rot3)
        if apply_wf:
            self._rotate_vec_by_quat_norm_into(wfx, wfy, wfz, wfw, rot3[0], rot3[1], rot3[2], rot3)
        scratch_in[12] = rot3[0]
        scratch_in[13] = rot3[1]
        scratch_in[14] = rot3[2]

        # u_90 = R_full * (-ly, lx, 0)
        self._rotate_vec_by_quat_into(qx, qy, qz, qw, -ly, lx, 0.0, rot3)
        if apply_wf:
            self._rotate_vec_by_quat_norm_into(wfx, wfy, wfz, wfw, rot3[0], rot3[1], rot3[2], rot3)
        scratch_in[15] = rot3[0]
        scratch_in[16] = rot3[1]
        scratch_in[17] = rot3[2]

        # u_z = R_full * (0, 0, lz)
        self._rotate_vec_by_quat_into(qx, qy, qz, qw, 0.0, 0.0, lz, rot3)
        if apply_wf:
            self._rotate_vec_by_quat_norm_into(wfx, wfy, wfz, wfw, rot3[0], rot3[1], rot3[2], rot3)
        scratch_in[18] = rot3[0]
        scratch_in[19] = rot3[1]
        scratch_in[20] = rot3[2]

    def _seed_slot_channels(self, ch_base: int, c_start: int, c_end: int) -> None:
        scratch_in = self._scratch_in21
        s_x_prev = self._s_x_prev
        s_y1 = self._s_y1
        s_y2 = self._s_y2
        s_y3 = self._s_y3
        s_y4 = self._s_y4
        s_hp1 = self._s_hp1
        s_bp = self._s_bp_out
        for c in range(c_start, c_end):
            v = scratch_in[c]
            idx = ch_base + c
            s_x_prev[idx] = v
            s_y1[idx] = v
            s_y2[idx] = v
            s_y3[idx] = v
            s_y4[idx] = v
            s_hp1[idx] = v
            s_bp[idx] = 0.0

    def _step_slot_channels(
        self,
        ch_base: int,
        c_start: int,
        c_end: int,
        a: float,
        e: float,
        a2: float,
        a3: float,
        eh: float,
        one_minus_eh: float,
    ) -> None:
        scratch_in = self._scratch_in21
        s_x_prev = self._s_x_prev
        s_y1 = self._s_y1
        s_y2 = self._s_y2
        s_y3 = self._s_y3
        s_y4 = self._s_y4
        s_hp1 = self._s_hp1
        s_bp = self._s_bp_out
        for c in range(c_start, c_end):
            idx = ch_base + c
            xn = scratch_in[c]
            u = 0.5 * (s_x_prev[idx] + xn)
            s_x_prev[idx] = xn
            e1 = s_y1[idx] - u
            e2 = s_y2[idx] - u
            e3 = s_y3[idx] - u
            e4 = s_y4[idx] - u
            ny1 = u + e * e1
            ny2 = u + e * (e2 + a * e1)
            ny3 = u + e * (e3 + a * e2 + a2 * e1)
            ny4 = u + e * (e4 + a * e3 + a2 * e2 + a3 * e1)
            s_y1[idx] = ny1
            s_y2[idx] = ny2
            s_y3[idx] = ny3
            s_y4[idx] = ny4
            hp = eh * s_hp1[idx] + one_minus_eh * ny4
            s_hp1[idx] = hp
            s_bp[idx] = ny4 - hp

    def _accumulate_tier_a_rz_stats(self, j: int, ch_base: int, ay_hmd: float) -> None:
        # Exact linear projections for R_z(k*90) on vertical accel:
        #  b0 = BP(gx*ax + gy*ay), b1 = BP(-gx*ay + gy*ax), b2 = BP(gz*az)
        s_bp = self._s_bp_out
        b0 = s_bp[ch_base] + s_bp[ch_base + 4]
        b1 = -s_bp[ch_base + 1] + s_bp[ch_base + 3]
        b2 = s_bp[ch_base + 8]
        self._rz_n_exc[j] += 1
        self._rz_s_h[j] += ay_hmd * ay_hmd
        c_off = j * 3
        self._rz_c[c_off] += ay_hmd * b0
        self._rz_c[c_off + 1] += ay_hmd * b1
        self._rz_c[c_off + 2] += ay_hmd * b2
        g_off = j * 6
        self._rz_g[g_off] += b0 * b0
        self._rz_g[g_off + 1] += b0 * b1
        self._rz_g[g_off + 2] += b0 * b2
        self._rz_g[g_off + 3] += b1 * b1
        self._rz_g[g_off + 4] += b1 * b2
        self._rz_g[g_off + 5] += b2 * b2
        if self._rz_n_bouts[j] == 0 or (self._sim_time_s - self._rz_last_bout_end_s[j]) >= self.BOUT_SEP_S:
            self._rz_cur_bout[j] += 1
            if self._rz_cur_bout[j] >= self.MIN_BOUT_FRAMES:
                self._rz_n_bouts[j] += 1
                self._rz_last_bout_end_s[j] = self._sim_time_s
                self._rz_cur_bout[j] = 0

    def _accumulate_stage1_peer3d(self, slot_world_warmed_mask: int) -> None:
        min_exc2 = self.PEER3D_MIN_EXC * self.PEER3D_MIN_EXC
        s_bp = self._s_bp_out
        stride = self._slot_ch_stride
        p1_count = self._p1_count
        p1_norm_p = self._p1_norm_p
        p1_dot = self._p1_dot
        p1_norm_j = self._p1_norm_j
        p1_diff = self._p1_diff

        for j in range(self.NUM_SLOTS):
            stage_j = self._slot_stage[j]
            if stage_j != self.STAGE_MONITORING and stage_j != self.STAGE_CONFIRMED:
                continue
            if (slot_world_warmed_mask & (1 << j)) == 0:
                continue
            j_base = j * stride + 12
            u0x = s_bp[j_base]
            u0y = s_bp[j_base + 1]
            u0z = s_bp[j_base + 2]
            u90x = s_bp[j_base + 3]
            u90y = s_bp[j_base + 4]
            u90z = s_bp[j_base + 5]
            uzx = s_bp[j_base + 6]
            uzy = s_bp[j_base + 7]
            uzz = s_bp[j_base + 8]

            a0x = u0x + uzx
            a0y = u0y + uzy
            a0z = u0z + uzz
            n0_sq = a0x * a0x + a0y * a0y + a0z * a0z
            if n0_sq < min_exc2:
                continue
            n0 = math.sqrt(n0_sq)

            a1x = u90x + uzx
            a1y = u90y + uzy
            a1z = u90z + uzz
            n1_sq = a1x * a1x + a1y * a1y + a1z * a1z

            a2x = -u0x + uzx
            a2y = -u0y + uzy
            a2z = -u0z + uzz
            n2_sq = a2x * a2x + a2y * a2y + a2z * a2z

            a3x = -u90x + uzx
            a3y = -u90y + uzy
            a3z = -u90z + uzz
            n3_sq = a3x * a3x + a3y * a3y + a3z * a3z

            neighbors = self.PEER_NEIGHBORS[j]
            for pi in range(self.MAX_NEIGHBORS):
                p_slot = neighbors[pi]
                if p_slot < 0:
                    continue
                if (slot_world_warmed_mask & (1 << p_slot)) == 0:
                    continue
                if not self._slot_trusted[p_slot]:
                    continue
                p_base = p_slot * stride + 12
                px = s_bp[p_base] + s_bp[p_base + 6]
                py = s_bp[p_base + 1] + s_bp[p_base + 7]
                pz = s_bp[p_base + 2] + s_bp[p_base + 8]
                np_sq = px * px + py * py + pz * pz
                if np_sq < min_exc2:
                    continue
                ratio = n0 / math.sqrt(np_sq)
                if ratio < self.PEER3D_RATIO_MIN or ratio > self.PEER3D_RATIO_MAX:
                    continue

                idx = j * self.MAX_NEIGHBORS + pi
                o4 = idx * 4
                p1_count[idx] += 1
                p1_norm_p[idx] += np_sq

                p1_dot[o4] += a0x * px + a0y * py + a0z * pz
                p1_norm_j[o4] += n0_sq
                d0x = a0x - px
                d0y = a0y - py
                d0z = a0z - pz
                p1_diff[o4] += d0x * d0x + d0y * d0y + d0z * d0z

                p1_dot[o4 + 1] += a1x * px + a1y * py + a1z * pz
                p1_norm_j[o4 + 1] += n1_sq
                d1x = a1x - px
                d1y = a1y - py
                d1z = a1z - pz
                p1_diff[o4 + 1] += d1x * d1x + d1y * d1y + d1z * d1z

                p1_dot[o4 + 2] += a2x * px + a2y * py + a2z * pz
                p1_norm_j[o4 + 2] += n2_sq
                d2x = a2x - px
                d2y = a2y - py
                d2z = a2z - pz
                p1_diff[o4 + 2] += d2x * d2x + d2y * d2y + d2z * d2z

                p1_dot[o4 + 3] += a3x * px + a3y * py + a3z * pz
                p1_norm_j[o4 + 3] += n3_sq
                d3x = a3x - px
                d3y = a3y - py
                d3z = a3z - pz
                p1_diff[o4 + 3] += d3x * d3x + d3y * d3y + d3z * d3z

    def _eval_rz_op_corr(self, slot: int, k: int) -> float:
        sh = self._rz_s_h[slot]
        if sh <= 1e-12:
            return 0.0
        c_off = slot * 3
        g_off = slot * 6
        rz_c = self._rz_c
        rz_g = self._rz_g
        if k == 0:
            num = rz_c[c_off] + rz_c[c_off + 2]
            den = rz_g[g_off] + rz_g[g_off + 5] + 2.0 * rz_g[g_off + 2]
        elif k == 1:
            num = rz_c[c_off + 1] + rz_c[c_off + 2]
            den = rz_g[g_off + 3] + rz_g[g_off + 5] + 2.0 * rz_g[g_off + 4]
        elif k == 2:
            num = -rz_c[c_off] + rz_c[c_off + 2]
            den = rz_g[g_off] + rz_g[g_off + 5] - 2.0 * rz_g[g_off + 2]
        else:
            num = -rz_c[c_off + 1] + rz_c[c_off + 2]
            den = rz_g[g_off + 3] + rz_g[g_off + 5] - 2.0 * rz_g[g_off + 4]
        if den <= 1e-12:
            return 0.0
        r = num / math.sqrt(sh * den)
        if not math.isfinite(r):
            return 0.0
        if r < -1.0:
            return -1.0
        if r > 1.0:
            return 1.0
        return r

    def _select_stage1_rz_candidate(self, slot: int, r0: float) -> int:
        r24 = self._scratch_r24
        r24[0] = r0
        best_op = 0
        best_val = -2.0
        for k in range(1, 4):
            rk = self._eval_rz_op_corr(slot, k)
            r24[k] = rk
            if rk > best_val:
                best_val = rk
                best_op = k
        second_val = -2.0
        for k in range(4):
            if k != best_op and r24[k] > second_val:
                second_val = r24[k]
        if best_op == O24_RZ_180:
            if (
                r0 < self.RZ180_MAX_R0
                and best_val >= self.RZ180_MIN_R
                and (best_val - r0) >= self.RZ180_MIN_GAIN
                and (best_val - second_val) >= self.RZ180_MIN_MARGIN
            ):
                return best_op
        elif best_op == O24_RZ_90 or best_op == O24_RZ_270:
            if (
                r0 < self.RZ90_MAX_R0
                and best_val >= self.RZ90_MIN_R
                and (best_val - r0) >= self.RZ90_MIN_GAIN
                and (best_val - second_val) >= self.RZ90_MIN_MARGIN
            ):
                return best_op
        return 0

    def _select_stage1_peer3d_candidate(self, slot: int) -> int:
        votes = self._scratch_peer_votes
        sum_r0 = self._scratch_peer_sum_r0
        sum_rb = self._scratch_peer_sum_r_best
        r4 = self._scratch_peer_r4
        for k in range(4):
            votes[k] = 0
            sum_r0[k] = 0.0
            sum_rb[k] = 0.0

        neighbors = self.PEER_NEIGHBORS[slot]
        for pi in range(self.MAX_NEIGHBORS):
            p_slot = neighbors[pi]
            if p_slot < 0 or (not self._slot_trusted[p_slot]):
                continue
            if self._n_exc[p_slot] >= 50 and math.isfinite(self._last_r0[p_slot]) and self._last_r0[p_slot] < self.HEALTHY_R0_SKIP:
                continue
            idx = slot * self.MAX_NEIGHBORS + pi
            cnt = self._p1_count[idx]
            if cnt < self.PEER3D_MIN_FRAMES:
                continue
            n_p = self._p1_norm_p[idx]
            if n_p <= 1e-12:
                continue
            o4 = idx * 4
            for k in range(4):
                denom = math.sqrt(max(1e-12, self._p1_norm_j[o4 + k] * n_p))
                rk = self._p1_dot[o4 + k] / denom
                if not math.isfinite(rk):
                    r4[k] = 0.0
                elif rk < -1.0:
                    r4[k] = -1.0
                elif rk > 1.0:
                    r4[k] = 1.0
                else:
                    r4[k] = rk
            r0 = r4[0]
            if r0 >= self.PEER3D_MAX_R0:
                continue
            best_op = 1
            best_val = r4[1]
            for k in range(2, 4):
                if r4[k] > best_val:
                    best_val = r4[k]
                    best_op = k
            second_val = -2.0
            for k in range(4):
                if k != best_op and r4[k] > second_val:
                    second_val = r4[k]
            rms0 = math.sqrt(self._p1_diff[o4] / cnt)
            rms_b = math.sqrt(self._p1_diff[o4 + best_op] / cnt)
            rms_drop = (1.0 - rms_b / rms0) if rms0 > 1e-6 else 0.0
            if (
                best_val >= self.PEER3D_MIN_R
                and (best_val - r0) >= self.PEER3D_MIN_GAIN
                and (best_val - second_val) >= self.PEER3D_MIN_MARGIN
                and rms_drop >= self.PEER3D_MIN_RMS_DROP
            ):
                votes[best_op] += 1
                sum_r0[best_op] += r0
                sum_rb[best_op] += best_val

        win_op = 0
        win_votes = 1
        for k in range(1, 4):
            if votes[k] > win_votes:
                win_votes = votes[k]
                win_op = k
        if win_op > 0:
            inv_v = 1.0 / float(win_votes)
            sum_r0[win_op] *= inv_v
            sum_rb[win_op] *= inv_v
        return win_op

    def _is_healthy_stage2_peer(self, p_slot: int, exclude_slot: int, active_world_mask: int) -> bool:
        if (active_world_mask & (1 << p_slot)) == 0:
            return False
        if not self._slot_trusted[p_slot]:
            return False
        p_r0 = self._last_r0[p_slot]
        if math.isfinite(p_r0) and p_r0 >= self.HEALTHY_PEER_R0_MIN:
            return True
        if self._n_exc[p_slot] < 50 and self._has_healthy_peer3d_neighbor(p_slot, exclude_slot):
            return True
        return False

    def _has_healthy_peer3d_neighbor(self, p_slot: int, exclude_slot: int) -> bool:
        neighbors = self.PEER_NEIGHBORS[p_slot]
        for pi in range(self.MAX_NEIGHBORS):
            o_slot = neighbors[pi]
            if o_slot < 0 or o_slot == exclude_slot or (not self._slot_trusted[o_slot]):
                continue
            idx = p_slot * self.MAX_NEIGHBORS + pi
            if self._p1_count[idx] < self.PEER3D_MIN_FRAMES:
                continue
            n_p = self._p1_norm_p[idx]
            o4 = idx * 4
            r0 = self._p1_dot[o4] / math.sqrt(max(1e-12, self._p1_norm_j[o4] * n_p))
            if math.isfinite(r0) and r0 >= self.PEER3D_HEALTHY_NEIGHBOR_R0:
                return True
        return False

    def _eval_op_corr(self, slot: int, op: int) -> float:
        sh = self._s_h[slot]
        if sh <= 1e-12:
            return 0.0
        o_base = op * 3
        pi0 = _O24_PERM_FLAT[o_base]
        pi1 = _O24_PERM_FLAT[o_base + 1]
        pi2 = _O24_PERM_FLAT[o_base + 2]
        s0 = _O24_SIGN_FLAT[o_base]
        s1 = _O24_SIGN_FLAT[o_base + 1]
        s2 = _O24_SIGN_FLAT[o_base + 2]

        m0 = pi0
        m1 = 3 + pi1
        m2 = 6 + pi2

        c_off = slot * self.BASIS_DIM
        c_basis = self._c_basis
        num = s0 * c_basis[c_off + m0] + s1 * c_basis[c_off + m1] + s2 * c_basis[c_off + m2]

        g_off = slot * self.TRI_DIM
        g_tri = self._g_tri
        tri = self.TRI_IDX
        den = (
            g_tri[g_off + tri[m0 * 9 + m0]]
            + g_tri[g_off + tri[m1 * 9 + m1]]
            + g_tri[g_off + tri[m2 * 9 + m2]]
            + 2.0
            * (
                s0 * s1 * g_tri[g_off + tri[m0 * 9 + m1]]
                + s0 * s2 * g_tri[g_off + tri[m0 * 9 + m2]]
                + s1 * s2 * g_tri[g_off + tri[m1 * 9 + m2]]
            )
        )
        if den <= 1e-12:
            return 0.0
        r = num / math.sqrt(sh * den)
        if not math.isfinite(r):
            return 0.0
        if r < -1.0:
            return -1.0
        if r > 1.0:
            return 1.0
        return r

    def _compute_corr_mag(self, slot: int) -> float:
        n = self._mag_n[slot]
        if n < 2:
            return 0.0
        inv_n = 1.0 / float(n)
        mean_h = self._mag_sum_h[slot] * inv_n
        mean_s = self._mag_sum_s[slot] * inv_n
        var_h = self._mag_sum_hh[slot] - n * mean_h * mean_h
        var_s = self._mag_sum_ss[slot] - n * mean_s * mean_s
        if var_h <= 1e-12 or var_s <= 1e-12:
            return 0.0
        cov = self._mag_sum_hs[slot] - n * mean_h * mean_s
        r = cov / math.sqrt(var_h * var_s)
        if not math.isfinite(r):
            return 0.0
        if r < -1.0:
            return -1.0
        if r > 1.0:
            return 1.0
        return r

    def _log_stage1_quarantine(self, slot: int, cand_op: int, r0: float, r_best: float) -> None:
        label = self.SLOT_LABELS[slot]
        op_name = o24_label(cand_op)
        tr = self._bound_tracker[slot]
        proto = self._device_proto_version(tr)
        if tr is not None and 1 <= proto <= 21:
            proto_suffix = f" (UDP protocolVersion={proto} < 22, trackerNum={tr.trackerNum})"
        else:
            proto_suffix = ""
        _LOG.warning(
            "[TrackerAccelPolarityMonitor] Quarantined slot %s: candidate=%s "
            "(r_I=%s, r_cand=%s)%s - awaiting 3D peer confirmation",
            label,
            op_name,
            self._fmt3(r0),
            self._fmt3(r_best),
            proto_suffix,
        )

    def _log_stage2_commit(
        self, slot: int, op: int, r3d0: float, r3dc: float, rms_drop: float
    ) -> None:
        label = self.SLOT_LABELS[slot]
        op_name = o24_label(op)
        tr = self._bound_tracker[slot]
        proto = self._device_proto_version(tr)
        if tr is not None and 1 <= proto <= 21:
            proto_suffix = f" (UDP protocolVersion={proto} < 22, trackerNum={tr.trackerNum})"
        else:
            proto_suffix = ""
        _LOG.info(
            "[TrackerAccelPolarityMonitor] Committed O_24 accel polarity fix on %s: op=%s "
            "(r_3d %s -> %s, rmsDrop=%s%%)%s",
            label,
            op_name,
            self._fmt3(r3d0),
            self._fmt3(r3dc),
            self._fmt3(rms_drop * 100.0),
            proto_suffix,
        )

    @staticmethod
    def _fmt3(v: float) -> str:
        if not math.isfinite(v):
            return str(v)
        return str(round(v * 1000.0) / 1000.0)

    @staticmethod
    def _is_finite_non_zero_quat4(arr: Sequence[float], off: int) -> bool:
        if off + 3 >= len(arr):
            return False
        x = float(arr[off])
        y = float(arr[off + 1])
        z = float(arr[off + 2])
        w = float(arr[off + 3])
        n2 = x * x + y * y + z * z + w * w
        return (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(z)
            and math.isfinite(w)
            and math.isfinite(n2)
            and n2 > 1e-12
        )

    @staticmethod
    def _is_finite_vec3_arr(arr: Sequence[float], off: int) -> bool:
        if off + 2 >= len(arr):
            return False
        return (
            math.isfinite(float(arr[off]))
            and math.isfinite(float(arr[off + 1]))
            and math.isfinite(float(arr[off + 2]))
        )

    @staticmethod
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
        na = ax * ax + ay * ay + az * az + aw * aw
        nb = bx * bx + by * by + bz * bz + bw * bw
        denom = math.sqrt(na * nb)
        if (not math.isfinite(denom)) or denom < 1e-12:
            return 0.0
        d = abs(ax * bx + ay * by + az * bz + aw * bw) / denom
        if d < 0.0:
            d = 0.0
        elif d > 1.0:
            d = 1.0
        ang = 2.0 * math.acos(d) * ik_math.RAD_TO_DEG
        return ang if math.isfinite(ang) else 0.0

    @staticmethod
    def _rotate_vec_by_quat_norm_into(
        qx_in: float,
        qy_in: float,
        qz_in: float,
        qw_in: float,
        vx: float,
        vy: float,
        vz: float,
        out: list[float],
    ) -> None:
        inv = 1.0 / math.sqrt(qx_in * qx_in + qy_in * qy_in + qz_in * qz_in + qw_in * qw_in)
        qx = qx_in * inv
        qy = qy_in * inv
        qz = qz_in * inv
        qw = qw_in * inv
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)
        out[0] = vx + qw * tx + (qy * tz - qz * ty)
        out[1] = vy + qw * ty + (qz * tx - qx * tz)
        out[2] = vz + qw * tz + (qx * ty - qy * tx)

    @staticmethod
    def _rotate_vec_by_quat_into(
        qx: float,
        qy: float,
        qz: float,
        qw: float,
        vx: float,
        vy: float,
        vz: float,
        out: list[float],
    ) -> None:
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)
        out[0] = vx + qw * tx + (qy * tz - qz * ty)
        out[1] = vy + qw * ty + (qz * tx - qx * tz)
        out[2] = vz + qw * tz + (qx * ty - qy * tx)


__all__ = [
    "AccelPolaritySlotStatus",
    "AccelPolaritySnapshot",
    "NUM_IMUS",
    "O24_COUNT",
    "O24_IDENTITY",
    "O24_LABELS",
    "O24_PERM",
    "O24_RZ_90",
    "O24_RZ_180",
    "O24_RZ_270",
    "O24_SIGN",
    "TrackerAccelPolarityMonitor",
    "applyO24",
    "applyO24Into",
    "applyO24ToVec3",
    "apply_o24_into",
    "apply_o24_to_vec3",
    "hard_packet_age_ms",
    "is_physical_imu_with_accel",
    "is_tracker_live",
    "o24Label",
    "o24_label",
    "soft_packet_age_ms",
]
