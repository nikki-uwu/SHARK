"""Runtime 50 Hz, yaw-invariant 4-op R_z(k*90) accelerometer polarity monitor (Layer 1).

Purified for verified SlimeVR hardware faults: TrackersUDPServer protocol < 22 aux-IMU
sensorId=1 R_z(180 deg) and general PCB yaw rotations R_z(0, 90, 180, 270). Preserves
tracker.py O_24 op indices (0=I, 1=Rz+90, 2=Rz180, 3=Rz270) for 100% downstream ABI
compatibility with TrackerSoA and BlindTrackerAutoId, while eliminating the 24-op O_24
9x9 Gram search and redundant private HMD SVF4 bank (delegating HMD SVF4 strictly to
FrontEndSignalBus).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence

import numpy as np
from numba import njit

from shark_py.shark.front_end_signal_bus import (
    FEB_F_W_HMD_EMA as _FEB_F_W_HMD_EMA,
    FEB_I_HMD_FRESH as _FEB_I_HMD_FRESH,
    FEB_I_HMD_USABLE as _FEB_I_HMD_USABLE,
    FrontEndBusState,
    FrontEndSignalBus,
    front_end_bus_step_hmd_njit,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import clamp, qrot_s
from shark_py.slimevr.tracker import NUM_IMUS, O24_COUNT, O24_PERM, O24_SIGN, Tracker, TrackerDataType, apply_o24_vec3

O24_IDENTITY, O24_RZ_90, O24_RZ_180, O24_RZ_270 = 0, 1, 2, 3
RZ_OP_COUNT = 4
STAGE_MONITORING, STAGE_QUARANTINED, STAGE_CONFIRMED, STAGE_UNRESOLVABLE = 0, 1, 2, 3
MIN_DT_NS, MAX_DT_S, SVF_WARMUP_S = 19_000_000, 0.25, 0.60
STAGE1_MIN_MAG_SENS = 0.20
STAGE1_MIN_MAG_RATIO = 0.25
STAGE2_MIN_EXC = 0.20
STAGE2_MIN_EXC2 = STAGE2_MIN_EXC * STAGE2_MIN_EXC
STAGE2_HMD_MIN_EXC = 0.35
STAGE2_RATIO_MIN, STAGE2_RATIO_MAX = 0.40, 2.50
STAGE2_REPROBE_COOLDOWN_S = 10.0
WC, HP_WC = 2.0 * math.pi * 3.0, 2.0 * math.pi * 0.30

O24_LABELS = (
    "I", "Rz(+90)", "Rz(180)", "Rz(270)", "Rx(180)", "Ry(180)",
    "O24(+y,+z,+x)", "O24(+y,-z,-x)", "O24(-y,+z,-x)", "O24(-y,-z,+x)",
    "O24(+z,+x,+y)", "O24(+z,-x,-y)", "O24(-z,+x,-y)", "O24(-z,-x,+y)",
    "O24(+y,+x,-z)", "O24(-y,-x,-z)", "Rx(+90)", "Rx(270)",
    "O24(-x,+z,+y)", "O24(-x,-z,-y)", "Ry(+90)", "Ry(270)",
    "O24(+z,-y,+x)", "O24(-z,-y,-x)",
)
SLOT_LABELS = ("HIP", "WAIST", "CHEST", "L_THIGH", "R_THIGH", "L_SHIN", "R_SHIN", "L_UA", "R_UA")
PEER_NEIGHBORS = np.array(
    ((2, 1, 3, 4), (2, 0, -1, -1), (0, 1, 7, 8), (0, 5, -1, -1), (0, 6, -1, -1),
     (3, -1, -1, -1), (4, -1, -1, -1), (2, -1, -1, -1), (2, -1, -1, -1)),
    dtype=np.int8,
)

# AccelPolarityState global float64 layout (8,)
AP_F64_HEAD_SHIFT: int = 0
AP_F64_NECK_LEN: int = 1
AP_F64_SIM_TIME_S: int = 2
AP_F64_LAST_EVAL_S: int = 3
AP_F64_HMD_WARMUP_S: int = 4
AP_F64_HMD_ANG_DPS: int = 5
AP_F64_S2_WARMUP_S: int = 6

# AccelPolarityState global int64 layout (16,) - slot 2 reserved; AP_I64_S2_CNT_BASE kept at 6 for test parity
AP_I64_LAST_NS: int = 0
AP_I64_HMD_SVF_INIT: int = 1
AP_I64_ACTIVE_S2_SLOT: int = 3
AP_I64_S2_SVF_INIT: int = 4
AP_I64_TRUSTED_MASK: int = 5
AP_I64_S2_CNT_BASE: int = 6  # slot 2 reserved (legacy HMD_Q_INIT removed)
AP_I64_S2_CNT_END: int = 11

AP_U8_ENABLED: int = 0

# Compact hsvf (9, 3): rows 0..1 = HMD 0.30 Hz HPF state + output, rows 2..8 = Stage-2 SVF4
AP_HSVF_HP_ROW: int = 0
AP_HSVF_OUT_ROW: int = 1
AP_HSVF_S2_R0: int = 2
AP_HSVF_S2_OUT_ROW: int = 8
AP_SVF_OUT_ROW: int = 6

# Per-slot integer state columns: si (9, 13)
AP_SI_RESOLVED_OP: int = 0
AP_SI_CANDIDATE_OP: int = 1
AP_SI_STAGE: int = 2
AP_SI_TRUSTED: int = 3
AP_SI_SVF0_INIT: int = 4
AP_SI_SVFW_INIT: int = 5
AP_SI_RZ_ALL_CNT: int = 6
AP_SI_RZ_ALL_BOUTS: int = 7
AP_SI_RZ_ALL_BOUT_RUN: int = 8
AP_SI_RZ_HI_CNT: int = 9
AP_SI_RZ_HI_BOUTS: int = 10
AP_SI_RZ_HI_BOUT_RUN: int = 11
AP_SI_MAG_CNT: int = 12
AP_SI_COLS: int = 13

# Per-slot float64 accumulator columns: sf (9, 33) - down from 78 with 4-op R_z basis
AP_SF_WARMUP0_S: int = 0
AP_SF_WARMUPW_S: int = 1
AP_SF_LAST_ID_CORR: int = 2
AP_SF_LAST_BEST_CORR: int = 3
AP_SF_RZ_ALL_SUM_H2: int = 4
AP_SF_RZ_ALL_SUM_GXY: int = 5
AP_SF_RZ_ALL_LAST_BOUT_S: int = 6
AP_SF_RZ_HI_SUM_H2: int = 7
AP_SF_RZ_HI_LAST_BOUT_S: int = 8
AP_SF_MAG_SUM_H: int = 9
AP_SF_MAG_SUM_S: int = 10
AP_SF_MAG_SUM_H2: int = 11
AP_SF_MAG_SUM_S2: int = 12
AP_SF_MAG_SUM_HS: int = 13
AP_SF_RZ_ALL_BASE: int = 14   # 9 floats: [hy0, hy1, hy2, g00, g01, g02, g11, g12, g22]
AP_SF_RZ_HI_BASE: int = 23    # 9 floats: [hy0, hy1, hy2, g00, g01, g02, g11, g12, g22]
AP_SF_S2_RETRY_AFTER_S: int = 32
SF_S2_RETRY_AFTER_S: int = AP_SF_S2_RETRY_AFTER_S
AP_SF_COLS: int = 33

# Stage-1 peer accumulator columns: p1f (9, 4, 13)
AP_P1F_SUM_P2: int = 0
AP_P1F_DOT_BASE: int = 1
AP_P1F_N2_BASE: int = 5
AP_P1F_DIFF2_BASE: int = 9
AP_P1F_COLS: int = 13

# Stage-2 peer/HMD accumulator columns: s2f (5, 7)
AP_S2F_DOT0: int = 0
AP_S2F_NJ0: int = 1
AP_S2F_NPS: int = 2
AP_S2F_DIFF0: int = 3
AP_S2F_DOTC: int = 4
AP_S2F_NJC: int = 5
AP_S2F_DIFFC: int = 6
AP_S2F_COLS: int = 7


class AccelPolarityState(NamedTuple):
    pol_op: np.ndarray       # (9,) int8: resolved R_z op in {0,1,2,3}
    stage: np.ndarray        # (9,) int8: stage per slot
    f64: np.ndarray          # (8,) float64: global floats
    i64: np.ndarray          # (16,) int64: global ints/masks/Stage-2 counts
    u8: np.ndarray           # (1,) uint8: [ENABLED]
    hsvf: np.ndarray         # (9, 3) float64: HMD HPF (2 rows) + Stage-2 SVF (7 rows)
    ssvf: np.ndarray         # (9, 7, 15) float64: per-slot SVF (3 Rz + 3 sens + 9 world)
    si: np.ndarray           # (9, 13) int64: per-slot integer state
    sf: np.ndarray           # (9, 33) float64: per-slot 4-op R_z accumulators
    p1c: np.ndarray          # (9, 4) int64: Stage-1 peer sample counts
    p1f: np.ndarray          # (9, 4, 13) float64: Stage-1 peer accumulators
    s2f: np.ndarray          # (5, 7) float64: Stage-2 accumulators
    bound_proto: np.ndarray  # (9,) int64: protocol versions for bound slots
    live_qr: np.ndarray      # (9, 4) float64 live wrapper scratch
    live_acc: np.ndarray     # (9, 3) float64 live wrapper scratch
    live_qwf: np.ndarray     # (9, 4) float64 live wrapper scratch
    work_inp: np.ndarray     # (15,) float64 ingest SVF input scratch
    work_a4: np.ndarray      # (4, 3) float64 Stage-1 peer candidate accel scratch
    work_n4: np.ndarray      # (4,) float64 Stage-1 peer candidate norm2 scratch
    work_ps: np.ndarray      # (9,) int64 gate-eval peel slot scratch
    work_pc: np.ndarray      # (9,) int64 gate-eval peel candidate scratch
    work_pr0: np.ndarray     # (9,) float64 gate-eval peel r0 scratch
    work_prb: np.ndarray     # (9,) float64 gate-eval peel rbest scratch
    work_r4: np.ndarray      # (4,) float64 gate-eval 4-op R_z correlation scratch
    work_votes: np.ndarray   # (4,) int64 gate-eval peer votes scratch
    work_sr0: np.ndarray     # (4,) float64 gate-eval peer r0 sum scratch
    work_srb: np.ndarray     # (4,) float64 gate-eval peer rbest sum scratch


def make_accel_polarity_state(enabled: bool = True) -> AccelPolarityState:
    pol_op = np.zeros(9, dtype=np.int8)
    stage = np.zeros(9, dtype=np.int8)
    f64 = np.array((0.10, 0.10, 0.0, 0.0, SVF_WARMUP_S, 0.0, SVF_WARMUP_S, 0.0), dtype=np.float64)
    i64 = np.zeros(16, dtype=np.int64)
    i64[AP_I64_ACTIVE_S2_SLOT] = -1
    i64[AP_I64_TRUSTED_MASK] = 0x1FF
    u8 = np.array((1 if enabled else 0,), dtype=np.uint8)
    hsvf = np.zeros((9, 3), dtype=np.float64)
    ssvf = np.zeros((9, 7, 15), dtype=np.float64)
    si = np.zeros((9, AP_SI_COLS), dtype=np.int64)
    si[:, AP_SI_TRUSTED] = 1
    sf = np.zeros((9, AP_SF_COLS), dtype=np.float64)
    sf[:, AP_SF_WARMUP0_S : AP_SF_WARMUPW_S + 1] = SVF_WARMUP_S
    sf[:, AP_SF_LAST_ID_CORR : AP_SF_LAST_BEST_CORR + 1] = math.nan
    sf[:, AP_SF_RZ_ALL_LAST_BOUT_S] = -1e9
    sf[:, AP_SF_RZ_HI_LAST_BOUT_S] = -1e9
    p1c = np.zeros((9, 4), dtype=np.int64)
    p1f = np.zeros((9, 4, AP_P1F_COLS), dtype=np.float64)
    s2f = np.zeros((5, AP_S2F_COLS), dtype=np.float64)
    bound_proto = np.full(9, -1, dtype=np.int64)
    return AccelPolarityState(
        pol_op, stage, f64, i64, u8, hsvf, ssvf, si, sf, p1c, p1f, s2f,
        bound_proto,
        np.zeros((9, 4), dtype=np.float64),
        np.zeros((9, 3), dtype=np.float64),
        np.zeros((9, 4), dtype=np.float64),
        np.zeros(15, dtype=np.float64),
        np.zeros((4, 3), dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        np.zeros(9, dtype=np.int64),
        np.zeros(9, dtype=np.int64),
        np.zeros(9, dtype=np.float64),
        np.zeros(9, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        np.zeros(4, dtype=np.int64),
        np.zeros(4, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
    )


def o24_label(op: int) -> str:
    return O24_LABELS[op] if 0 <= op < O24_COUNT else "I"


def is_tracker_live(t: Optional[Tracker]) -> bool:
    return t is not None and t.send_data


def is_physical_imu_with_accel(t: Optional[Tracker]) -> bool:
    return bool(
        t is not None
        and (not t.is_internal)
        and (not t.is_hmd)
        and (not t.is_computed)
        and (not t.has_pos)
        and t.has_rot
        and t.data_type == TrackerDataType.ROTATION
        and t.has_acc
    )


@dataclass(frozen=True, slots=True)
class AccelPolaritySlotStatus:
    slot: int
    label: str
    stage: int
    trusted: bool
    resolved_op: int
    resolved_op_label: str
    candidate_op: int
    candidate_op_label: str
    last_identity_corr: float
    last_best_corr: float


@dataclass(frozen=True, slots=True)
class AccelPolaritySnapshot:
    enabled: bool
    accel_trusted_mask: int
    quarantined_count: int
    active_stage2_slot: int
    sim_time_s: float
    slots: tuple[AccelPolaritySlotStatus, ...]


@njit(nogil=True, cache=True)
def _fin_q(q: np.ndarray) -> bool:
    n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
    return math.isfinite(n2) and n2 > 1e-12


@njit(nogil=True, cache=True)
def _top2_rz(r: np.ndarray):
    bo = 1
    if r[2] > r[bo]:
        bo = 2
    if r[3] > r[bo]:
        bo = 3
    bv = r[bo]
    sec = -2.0
    for k in range(4):
        if k != bo and r[k] > sec:
            sec = r[k]
    return bo, bv, sec


@njit(nogil=True, cache=True)
def _svf(svf: np.ndarray, r0: int, inp: np.ndarray, c0: int, c1: int, seed: bool, a: float, e: float, a2: float, a3: float, eh: float, omeh: float) -> None:
    for c in range(c0, c1):
        xn = inp[c]
        if seed:
            svf[r0 : r0 + 5, c] = xn
            svf[r0 + 5, c] = xn
            svf[r0 + 6, c] = 0.0
        else:
            u = 0.5 * (svf[r0, c] + xn)
            svf[r0, c] = xn
            e1, e2, e3, e4 = svf[r0 + 1, c] - u, svf[r0 + 2, c] - u, svf[r0 + 3, c] - u, svf[r0 + 4, c] - u
            svf[r0 + 1, c] = u + e * e1
            ny2 = u + e * (e2 + a * e1)
            ny3 = u + e * (e3 + a * e2 + a2 * e1)
            ny4 = u + e * (e4 + a * e3 + a2 * e2 + a3 * e1)
            svf[r0 + 2, c], svf[r0 + 3, c], svf[r0 + 4, c] = ny2, ny3, ny4
            hp = eh * svf[r0 + 5, c] + omeh * ny4
            svf[r0 + 5, c], svf[r0 + 6, c] = hp, ny4 - hp


@njit(nogil=True, cache=True)
def _clear_s1(j: int, si: np.ndarray, sf: np.ndarray, p1c: np.ndarray, p1f: np.ndarray) -> None:
    si[j, AP_SI_RZ_ALL_CNT:AP_SI_COLS] = 0
    sf[j, AP_SF_RZ_ALL_SUM_H2:AP_SF_S2_RETRY_AFTER_S] = 0.0
    sf[j, AP_SF_RZ_ALL_LAST_BOUT_S] = -1e9
    sf[j, AP_SF_RZ_HI_LAST_BOUT_S] = -1e9
    p1c[j] = 0
    p1f[j] = 0.0
    for s in range(9):
        for pi in range(4):
            if PEER_NEIGHBORS[s, pi] == j:
                p1c[s, pi] = 0
                p1f[s, pi] = 0.0


@njit(nogil=True, cache=True)
def _sync_s2(
    gi: np.ndarray,
    gf: np.ndarray,
    si: np.ndarray,
    sf: np.ndarray,
    s2f: np.ndarray,
    pol_op: np.ndarray,
    stage: np.ndarray,
    pick: bool,
) -> None:
    trusted_mask = 0
    best = -1
    best_r0 = math.inf
    for j in range(9):
        pol_op[j] = np.int8(si[j, AP_SI_RESOLVED_OP])
        stage[j] = np.int8(si[j, AP_SI_STAGE])
        if si[j, AP_SI_TRUSTED] != 0:
            trusted_mask |= 1 << j
        if pick and si[j, AP_SI_STAGE] == STAGE_QUARANTINED:
            r = sf[j, AP_SF_LAST_ID_CORR] if math.isfinite(sf[j, AP_SF_LAST_ID_CORR]) else 0.0
            if r < best_r0:
                best_r0 = r
                best = j
    if pick and best < 0:
        sim_t = gf[AP_F64_SIM_TIME_S]
        best_retry_t = math.inf
        for j in range(9):
            if (
                si[j, AP_SI_STAGE] == STAGE_UNRESOLVABLE
                and si[j, AP_SI_CANDIDATE_OP] > 0
                and sim_t >= sf[j, AP_SF_S2_RETRY_AFTER_S]
            ):
                if sf[j, AP_SF_S2_RETRY_AFTER_S] < best_retry_t:
                    best_retry_t = sf[j, AP_SF_S2_RETRY_AFTER_S]
                    best = j
    gi[AP_I64_TRUSTED_MASK] = trusted_mask
    if pick:
        gi[AP_I64_ACTIVE_S2_SLOT] = best
        gi[AP_I64_S2_SVF_INIT] = 0
        gf[AP_F64_S2_WARMUP_S] = SVF_WARMUP_S
        gi[AP_I64_S2_CNT_BASE:AP_I64_S2_CNT_END] = 0
        s2f[:] = 0.0


@njit(nogil=True, cache=True)
def _rz_corr_at(j: int, k: int, sf: np.ndarray, sum_h2_col: int, base: int) -> float:
    """Exact Pearson correlation for R_z(k*90) on (b0, b1, b2) = (gx*ax+gy*ay, -gx*ay+gy*ax, gz*az)."""
    sh = sf[j, sum_h2_col]
    s = 1.0 if k < 2 else -1.0
    b = k & 1
    num = s * sf[j, base + b] + sf[j, base + 2]
    den = sf[j, base + 3 + 3 * b] + sf[j, base + 8] + 2.0 * s * sf[j, base + 5 + 2 * b]
    r = (num / math.sqrt(sh * den)) if (sh > 1e-12 and den > 1e-12) else 0.0
    return clamp(r, -1.0, 1.0) if math.isfinite(r) else 0.0


@njit(nogil=True, cache=True)
def _accum_rz_block(j: int, sf: np.ndarray, sum_h2_col: int, base: int, ay_h: float, b0: float, b1: float, b2: float) -> None:
    sf[j, sum_h2_col] += ay_h * ay_h
    sf[j, base + 0] += ay_h * b0
    sf[j, base + 1] += ay_h * b1
    sf[j, base + 2] += ay_h * b2
    sf[j, base + 3] += b0 * b0
    sf[j, base + 4] += b0 * b1
    sf[j, base + 5] += b0 * b2
    sf[j, base + 6] += b1 * b1
    sf[j, base + 7] += b1 * b2
    sf[j, base + 8] += b2 * b2


@njit(nogil=True, cache=True)
def _healthy_peer(
    p: int,
    excl: int,
    awm: int,
    si: np.ndarray,
    sf: np.ndarray,
    p1c: np.ndarray,
    p1f: np.ndarray,
) -> bool:
    if (awm & (1 << p)) == 0 or si[p, AP_SI_TRUSTED] == 0:
        return False
    if math.isfinite(sf[p, AP_SF_LAST_ID_CORR]) and sf[p, AP_SF_LAST_ID_CORR] >= 0.50:
        return True
    if si[p, AP_SI_RZ_ALL_CNT] < 50:
        for pi in range(4):
            o = int(PEER_NEIGHBORS[p, pi])
            if (
                o >= 0
                and o != excl
                and si[o, AP_SI_TRUSTED] != 0
                and p1c[p, pi] >= 100
                and (
                    p1f[p, pi, AP_P1F_DOT_BASE]
                    / math.sqrt(max(1e-12, p1f[p, pi, AP_P1F_N2_BASE] * p1f[p, pi, AP_P1F_SUM_P2]))
                ) >= 0.65
            ):
                return True
    return False


@njit(nogil=True, cache=True)
def _eval_rz_candidate(j: int, sf: np.ndarray, sum_h2_col: int, base: int, r4: np.ndarray):
    r0 = _rz_corr_at(j, 0, sf, sum_h2_col, base)
    if (not math.isfinite(r0)) or r0 >= 0.25:
        return 0, 0.0, 0.0
    r4[0] = r0
    r4[1] = _rz_corr_at(j, 1, sf, sum_h2_col, base)
    r4[2] = _rz_corr_at(j, 2, sf, sum_h2_col, base)
    r4[3] = _rz_corr_at(j, 3, sf, sum_h2_col, base)
    bo, bv, sec = _top2_rz(r4)
    if (
        (bo == 2 and r0 < -0.25 and bv >= 0.60 and bv - r0 >= 0.50 and bv - sec >= 0.25)
        or ((bo == 1 or bo == 3) and bv >= 0.70 and bv - r0 >= 0.50 and bv - sec >= 0.30)
    ):
        return bo, r0, bv
    return 0, 0.0, 0.0


@njit(nogil=True, cache=True)
def _eval_gates(
    awm: int,
    gf: np.ndarray,
    gi: np.ndarray,
    si: np.ndarray,
    sf: np.ndarray,
    p1c: np.ndarray,
    p1f: np.ndarray,
    s2f: np.ndarray,
    pol_op: np.ndarray,
    stage: np.ndarray,
    ps: np.ndarray,
    pc: np.ndarray,
    pr0: np.ndarray,
    prb: np.ndarray,
    r4: np.ndarray,
    votes: np.ndarray,
    sr0: np.ndarray,
    srb: np.ndarray,
) -> int:
    changed = 0
    n_peel = 0
    for j in range(9):
        if si[j, AP_SI_RZ_ALL_CNT] >= 50:
            rop = int(si[j, AP_SI_RESOLVED_OP])
            sf[j, AP_SF_LAST_ID_CORR] = _rz_corr_at(j, rop if 0 <= rop < 4 else 0, sf, AP_SF_RZ_ALL_SUM_H2, AP_SF_RZ_ALL_BASE)
        if si[j, AP_SI_STAGE] != STAGE_MONITORING:
            continue
        cand = 0
        cr0 = 0.0
        crb = 0.0
        mn = si[j, AP_SI_MAG_CNT]
        mag_ok = False
        if mn >= 50:
            mh = sf[j, AP_SF_MAG_SUM_H] / mn
            ms = sf[j, AP_SF_MAG_SUM_S] / mn
            vh = sf[j, AP_SF_MAG_SUM_H2] - mn * mh * mh
            vs = sf[j, AP_SF_MAG_SUM_S2] - mn * ms * ms
            if (
                vh > 1e-12
                and vs > 1e-12
                and ms >= STAGE1_MIN_MAG_SENS
                and ms >= STAGE1_MIN_MAG_RATIO * mh
            ):
                mc = (sf[j, AP_SF_MAG_SUM_HS] - mn * mh * ms) / math.sqrt(vh * vs)
                mag_ok = math.isfinite(mc) and clamp(mc, -1.0, 1.0) >= 0.35
        if mag_ok:
            if si[j, AP_SI_RZ_HI_CNT] >= 100 and si[j, AP_SI_RZ_HI_BOUTS] >= 2:
                cand, cr0, crb = _eval_rz_candidate(j, sf, AP_SF_RZ_HI_SUM_H2, AP_SF_RZ_HI_BASE, r4)
            if (
                cand == 0
                and si[j, AP_SI_RZ_ALL_CNT] >= 100
                and si[j, AP_SI_RZ_ALL_BOUTS] >= 2
                and (sf[j, AP_SF_RZ_ALL_SUM_GXY] / max(1, si[j, AP_SI_RZ_ALL_CNT])) >= 0.45
            ):
                cand, cr0, crb = _eval_rz_candidate(j, sf, AP_SF_RZ_ALL_SUM_H2, AP_SF_RZ_ALL_BASE, r4)
        id_healthy = (
            (si[j, AP_SI_RZ_ALL_CNT] >= 50 and math.isfinite(sf[j, AP_SF_LAST_ID_CORR]) and sf[j, AP_SF_LAST_ID_CORR] >= 0.25)
            or (si[j, AP_SI_RZ_HI_CNT] >= 50 and _rz_corr_at(j, 0, sf, AP_SF_RZ_HI_SUM_H2, AP_SF_RZ_HI_BASE) >= 0.25)
        )
        if cand == 0 and (not id_healthy):
            votes[:] = 0
            sr0[:] = 0.0
            srb[:] = 0.0
            for pi in range(4):
                p = int(PEER_NEIGHBORS[j, pi])
                if (
                    p < 0
                    or si[p, AP_SI_TRUSTED] == 0
                    or (si[p, AP_SI_RZ_ALL_CNT] >= 50 and math.isfinite(sf[p, AP_SF_LAST_ID_CORR]) and sf[p, AP_SF_LAST_ID_CORR] < 0.25)
                    or p1c[j, pi] < 100
                    or p1f[j, pi, AP_P1F_SUM_P2] <= 1e-12
                ):
                    continue
                for k in range(4):
                    rk = p1f[j, pi, AP_P1F_DOT_BASE + k] / math.sqrt(
                        max(1e-12, p1f[j, pi, AP_P1F_N2_BASE + k] * p1f[j, pi, AP_P1F_SUM_P2])
                    )
                    r4[k] = clamp(rk, -1.0, 1.0) if math.isfinite(rk) else 0.0
                if r4[0] >= 0.05:
                    continue
                bo, bv, sec = _top2_rz(r4)
                rms0 = math.sqrt(p1f[j, pi, AP_P1F_DIFF2_BASE] / p1c[j, pi])
                rmsb = math.sqrt(p1f[j, pi, AP_P1F_DIFF2_BASE + bo] / p1c[j, pi])
                rms_impr = (1.0 - rmsb / rms0) if rms0 > 1e-6 else 0.0
                if bv >= 0.72 and bv - r4[0] >= 0.65 and bv - sec >= 0.30 and rms_impr >= 0.40:
                    votes[bo] += 1
                    sr0[bo] += r4[0]
                    srb[bo] += bv
            wo = 1
            if votes[2] > votes[wo]:
                wo = 2
            if votes[3] > votes[wo]:
                wo = 3
            if votes[wo] > 1:
                cand = wo
                cr0 = sr0[wo] / votes[wo]
                crb = srb[wo] / votes[wo]
        if cand > 0:
            ps[n_peel] = j
            pc[n_peel] = cand
            pr0[n_peel] = cr0
            prb[n_peel] = crb
            n_peel += 1
    for i in range(1, n_peel):
        ks, kc, kr0, krb = ps[i], pc[i], pr0[i], prb[i]
        m = i - 1
        while m >= 0 and pr0[m] > kr0:
            ps[m + 1] = ps[m]
            pc[m + 1] = pc[m]
            pr0[m + 1] = pr0[m]
            prb[m + 1] = prb[m]
            m -= 1
        ps[m + 1] = ks
        pc[m + 1] = kc
        pr0[m + 1] = kr0
        prb[m + 1] = krb
    for i in range(n_peel):
        j = ps[i]
        si[j, AP_SI_STAGE] = STAGE_QUARANTINED
        si[j, AP_SI_CANDIDATE_OP] = pc[i]
        si[j, AP_SI_TRUSTED] = 0
        sf[j, AP_SF_LAST_BEST_CORR] = prb[i]
        changed |= 1 << j
    if n_peel > 0:
        cur_s2 = int(gi[AP_I64_ACTIVE_S2_SLOT])
        _sync_s2(gi, gf, si, sf, s2f, pol_op, stage, cur_s2 < 0 or si[cur_s2, AP_SI_STAGE] == STAGE_UNRESOLVABLE)
    elif gi[AP_I64_ACTIVE_S2_SLOT] < 0:
        sim_t = gf[AP_F64_SIM_TIME_S]
        for j in range(9):
            if (
                si[j, AP_SI_STAGE] == STAGE_UNRESOLVABLE
                and si[j, AP_SI_CANDIDATE_OP] > 0
                and sim_t >= sf[j, AP_SF_S2_RETRY_AFTER_S]
            ):
                _sync_s2(gi, gf, si, sf, s2f, pol_op, stage, True)
                break
    if gi[AP_I64_ACTIVE_S2_SLOT] >= 0:
        s2 = int(gi[AP_I64_ACTIVE_S2_SLOT])
        any_h = False
        for pi in range(4):
            if PEER_NEIGHBORS[s2, pi] >= 0 and _healthy_peer(int(PEER_NEIGHBORS[s2, pi]), s2, awm, si, sf, p1c, p1f):
                any_h = True
                break
        b_pi = -1
        b_rc = -2.0
        b_r0 = 0.0
        b_rms0 = 0.0
        b_rmsc = 0.0
        max_c = 0
        pi_start = 0 if any_h else 4
        pi_end = 4 if any_h else 5
        for pi in range(pi_start, pi_end):
            cnt = int(gi[AP_I64_S2_CNT_BASE + pi])
            max_c = max(max_c, cnt)
            if cnt < 100:
                continue
            r0 = s2f[pi, AP_S2F_DOT0] / math.sqrt(max(1e-12, s2f[pi, AP_S2F_NJ0] * s2f[pi, AP_S2F_NPS]))
            rc = s2f[pi, AP_S2F_DOTC] / math.sqrt(max(1e-12, s2f[pi, AP_S2F_NJC] * s2f[pi, AP_S2F_NPS]))
            if math.isfinite(rc) and math.isfinite(r0) and rc > b_rc:
                b_rc = rc
                b_r0 = r0
                b_rms0 = math.sqrt(s2f[pi, AP_S2F_DIFF0] / cnt)
                b_rmsc = math.sqrt(s2f[pi, AP_S2F_DIFFC] / cnt)
                b_pi = pi
        rms_impr_s2 = (1.0 - b_rmsc / b_rms0) if b_rms0 > 1e-6 else 0.0
        if b_pi >= 0 and b_rc >= 0.65 and b_rc - b_r0 >= 0.40 and rms_impr_s2 >= 0.35:
            si[s2, AP_SI_RESOLVED_OP] = si[s2, AP_SI_CANDIDATE_OP]
            si[s2, AP_SI_TRUSTED] = 1
            si[s2, AP_SI_STAGE] = STAGE_CONFIRMED
            _sync_s2(gi, gf, si, sf, s2f, pol_op, stage, True)
            changed |= 1 << s2
        elif max_c >= 300:
            if b_pi >= 0 and b_r0 >= 0.55 and b_rms0 < b_rmsc:
                si[s2, AP_SI_RESOLVED_OP] = 0
                si[s2, AP_SI_CANDIDATE_OP] = 0
                si[s2, AP_SI_TRUSTED] = 1
                si[s2, AP_SI_STAGE] = STAGE_MONITORING
                sf[s2, AP_SF_S2_RETRY_AFTER_S] = 0.0
                _clear_s1(s2, si, sf, p1c, p1f)
                changed |= 1 << s2
            else:
                si[s2, AP_SI_RESOLVED_OP] = 0
                si[s2, AP_SI_TRUSTED] = 0
                si[s2, AP_SI_STAGE] = STAGE_UNRESOLVABLE
                sf[s2, AP_SF_S2_RETRY_AFTER_S] = gf[AP_F64_SIM_TIME_S] + STAGE2_REPROBE_COOLDOWN_S
            _sync_s2(gi, gf, si, sf, s2f, pol_op, stage, True)
    return changed


@njit(nogil=True, cache=True)
def _step1_hmd_from_bus(
    dt: float,
    bus_f64: np.ndarray,
    bus_i64: np.ndarray,
    bus_ah_f: np.ndarray,
    gf: np.ndarray,
    gi: np.ndarray,
    hsvf: np.ndarray,
    eh: float,
    omeh: float,
) -> bool:
    """Apply only the 3-ch 0.30 Hz HPF on shared FrontEndSignalBus HMD ah_f."""
    if (
        bus_i64[_FEB_I_HMD_FRESH] != 0
        and bus_i64[_FEB_I_HMD_USABLE] != 0
        and math.isfinite(bus_ah_f[0] + bus_ah_f[1] + bus_ah_f[2])
    ):
        w_ema = bus_f64[_FEB_F_W_HMD_EMA]
        gf[AP_F64_HMD_ANG_DPS] = w_ema if math.isfinite(w_ema) else 0.0
        if gi[AP_I64_HMD_SVF_INIT] == 0:
            for c in range(3):
                hsvf[AP_HSVF_HP_ROW, c] = 0.0
                hsvf[AP_HSVF_OUT_ROW, c] = 0.0
            gi[AP_I64_HMD_SVF_INIT] = 1
            gf[AP_F64_HMD_WARMUP_S] = SVF_WARMUP_S
            return False
        for c in range(3):
            y = bus_ah_f[c]
            hp = eh * hsvf[AP_HSVF_HP_ROW, c] + omeh * y
            hsvf[AP_HSVF_HP_ROW, c] = 0.0 if abs(hp) < 1e-20 else hp
            hsvf[AP_HSVF_OUT_ROW, c] = y - hsvf[AP_HSVF_HP_ROW, c]
        gf[AP_F64_HMD_WARMUP_S] = max(0.0, gf[AP_F64_HMD_WARMUP_S] - dt)
        return gf[AP_F64_HMD_WARMUP_S] <= 0.0
    gi[AP_I64_HMD_SVF_INIT] = 0
    gf[AP_F64_HMD_WARMUP_S] = SVF_WARMUP_S
    gf[AP_F64_HMD_ANG_DPS] = 0.0
    hsvf[AP_HSVF_OUT_ROW, 0] = 0.0
    hsvf[AP_HSVF_OUT_ROW, 1] = 0.0
    hsvf[AP_HSVF_OUT_ROW, 2] = 0.0
    return False


@njit(nogil=True, cache=True)
def _step2_slots_svf_and_s1_hmd(
    dt: float,
    q_raw: np.ndarray,
    a_sens: np.ndarray,
    fresh_m: int,
    conn_m: int,
    q_wf: np.ndarray,
    has_qwf: bool,
    wf_m: int,
    h_calm: bool,
    h_excy: bool,
    ay_h: float,
    m_h: float,
    s2_act: bool,
    gf: np.ndarray,
    si: np.ndarray,
    sf: np.ndarray,
    ssvf: np.ndarray,
    inp: np.ndarray,
    a: float,
    e: float,
    a2: float,
    a3: float,
    eh: float,
    omeh: float,
) -> tuple[int, int]:
    sw_m = 0
    sww_m = 0
    sim_t = gf[AP_F64_SIM_TIME_S]
    for j in range(9):
        bit = 1 << j
        ax = a_sens[j, 0]
        ay = a_sens[j, 1]
        az = a_sens[j, 2]
        if (
            (conn_m & bit) == 0
            or (fresh_m & bit) == 0
            or (not _fin_q(q_raw[j]))
            or (not math.isfinite(ax + ay + az))
            or (ax * ax + ay * ay + az * az) > 1600.0
        ):
            si[j, AP_SI_SVF0_INIT : AP_SI_SVFW_INIT + 1] = 0
            sf[j, AP_SF_WARMUP0_S : AP_SF_WARMUPW_S + 1] = SVF_WARMUP_S
            continue
        qw, qx, qy, qz = q_raw[j, 0], q_raw[j, 1], q_raw[j, 2], q_raw[j, 3]
        qi = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        qw *= qi; qx *= qi; qy *= qi; qz *= qi
        gx = 2.0 * (qx * qy + qw * qz)
        gy = 1.0 - 2.0 * (qx * qx + qz * qz)
        gz = 2.0 * (qy * qz - qw * qx)
        # Compact 3-ch linear R_z basis (exact by SVF4 linearity) + 3-ch sensor accel.
        # For calibration-seeded non-R_z O_24 ops (4..23), pre-apply resolved_op so
        # AP_SF_LAST_ID_CORR and peer health checks evaluate the compensated stream.
        rop = int(si[j, AP_SI_RESOLVED_OP])
        if RZ_OP_COUNT <= rop < O24_COUNT:
            bx, by, bz = apply_o24_vec3(rop, ax, ay, az)
        else:
            bx, by, bz = ax, ay, az
        inp[0] = gx * bx + gy * by
        inp[1] = -gx * by + gy * bx
        inp[2] = gz * bz
        inp[3] = bx
        inp[4] = by
        inp[5] = bz
        want_w = (wf_m & bit) != 0 and ((not has_qwf) or _fin_q(q_wf[j])) and (s2_act or has_qwf)
        if want_w:
            lx, ly, lz = apply_o24_vec3(int(si[j, AP_SI_RESOLVED_OP]), ax, ay, az)
            awf = has_qwf and _fin_q(q_wf[j])
            for c0, vx, vy, vz in ((6, lx, ly, 0.0), (9, -ly, lx, 0.0), (12, 0.0, 0.0, lz)):
                rx, ry, rz = qrot_s(qw, qx, qy, qz, vx, vy, vz)
                if awf:
                    rx, ry, rz = qrot_s(q_wf[j, 0], q_wf[j, 1], q_wf[j, 2], q_wf[j, 3], rx, ry, rz)
                inp[c0] = rx
                inp[c0 + 1] = ry
                inp[c0 + 2] = rz
        seed0 = si[j, AP_SI_SVF0_INIT] == 0
        _svf(ssvf[j], 0, inp, 0, 6, seed0, a, e, a2, a3, eh, omeh)
        if seed0:
            si[j, AP_SI_SVF0_INIT] = 1
            sf[j, AP_SF_WARMUP0_S] = SVF_WARMUP_S
        if want_w:
            seedw = seed0 or si[j, AP_SI_SVFW_INIT] == 0
            _svf(ssvf[j], 0, inp, 6, 15, seedw, a, e, a2, a3, eh, omeh)
            if seedw:
                si[j, AP_SI_SVFW_INIT] = 1
                sf[j, AP_SF_WARMUPW_S] = SVF_WARMUP_S
            else:
                sf[j, AP_SF_WARMUPW_S] = max(0.0, sf[j, AP_SF_WARMUPW_S] - dt)
                if sf[j, AP_SF_WARMUPW_S] <= 0.0:
                    sww_m |= bit
        else:
            si[j, AP_SI_SVFW_INIT] = 0
            sf[j, AP_SF_WARMUPW_S] = SVF_WARMUP_S
        if seed0 or sf[j, AP_SF_WARMUP0_S] > 0.0:
            if not seed0:
                sf[j, AP_SF_WARMUP0_S] = max(0.0, sf[j, AP_SF_WARMUP0_S] - dt)
            continue
        sw_m |= bit
        bp = ssvf[j, AP_SVF_OUT_ROW]
        if h_calm and (si[j, AP_SI_STAGE] == STAGE_MONITORING or si[j, AP_SI_STAGE] == STAGE_CONFIRMED):
            ms = math.sqrt(bp[3] * bp[3] + bp[4] * bp[4] + bp[5] * bp[5])
            if m_h > 0.20 or ms > 0.20:
                si[j, AP_SI_MAG_CNT] += 1
                sf[j, AP_SF_MAG_SUM_H] += m_h
                sf[j, AP_SF_MAG_SUM_S] += ms
                sf[j, AP_SF_MAG_SUM_H2] += m_h * m_h
                sf[j, AP_SF_MAG_SUM_S2] += ms * ms
                sf[j, AP_SF_MAG_SUM_HS] += m_h * ms
            if h_excy:
                gxy = math.hypot(gx, gy)
                b0, b1, b2 = bp[0], bp[1], bp[2]
                si[j, AP_SI_RZ_ALL_CNT] += 1
                sf[j, AP_SF_RZ_ALL_SUM_GXY] += gxy
                _accum_rz_block(j, sf, AP_SF_RZ_ALL_SUM_H2, AP_SF_RZ_ALL_BASE, ay_h, b0, b1, b2)
                if si[j, AP_SI_RZ_ALL_BOUTS] == 0 or (sim_t - sf[j, AP_SF_RZ_ALL_LAST_BOUT_S]) >= 2.0:
                    si[j, AP_SI_RZ_ALL_BOUT_RUN] += 1
                    if si[j, AP_SI_RZ_ALL_BOUT_RUN] >= 35:
                        si[j, AP_SI_RZ_ALL_BOUTS] += 1
                        sf[j, AP_SF_RZ_ALL_LAST_BOUT_S] = sim_t
                        si[j, AP_SI_RZ_ALL_BOUT_RUN] = 0
                if gxy >= 0.70:
                    si[j, AP_SI_RZ_HI_CNT] += 1
                    _accum_rz_block(j, sf, AP_SF_RZ_HI_SUM_H2, AP_SF_RZ_HI_BASE, ay_h, b0, b1, b2)
                    if si[j, AP_SI_RZ_HI_BOUTS] == 0 or (sim_t - sf[j, AP_SF_RZ_HI_LAST_BOUT_S]) >= 2.0:
                        si[j, AP_SI_RZ_HI_BOUT_RUN] += 1
                        if si[j, AP_SI_RZ_HI_BOUT_RUN] >= 35:
                            si[j, AP_SI_RZ_HI_BOUTS] += 1
                            sf[j, AP_SF_RZ_HI_LAST_BOUT_S] = sim_t
                            si[j, AP_SI_RZ_HI_BOUT_RUN] = 0
    return sw_m, sww_m


@njit(nogil=True, cache=True)
def _step3_s1_peer_accum(
    sww_m: int,
    si: np.ndarray,
    ssvf: np.ndarray,
    p1c: np.ndarray,
    p1f: np.ndarray,
    a4: np.ndarray,
    n4: np.ndarray,
) -> None:
    for j in range(9):
        if (
            (si[j, AP_SI_STAGE] != STAGE_MONITORING and si[j, AP_SI_STAGE] != STAGE_CONFIRMED)
            or (sww_m & (1 << j)) == 0
        ):
            continue
        u0 = ssvf[j, AP_SVF_OUT_ROW, 6:9]
        u9 = ssvf[j, AP_SVF_OUT_ROW, 9:12]
        uz = ssvf[j, AP_SVF_OUT_ROW, 12:15]
        a4[0] = u0 + uz
        a4[1] = u9 + uz
        a4[2] = -u0 + uz
        a4[3] = -u9 + uz
        for k in range(4):
            n4[k] = float(np.dot(a4[k], a4[k]))
        if n4[0] < 0.2025:
            continue
        n0 = math.sqrt(n4[0])
        for pi in range(4):
            p = int(PEER_NEIGHBORS[j, pi])
            if p < 0 or (sww_m & (1 << p)) == 0 or si[p, AP_SI_TRUSTED] == 0:
                continue
            pv = ssvf[p, AP_SVF_OUT_ROW, 6:9] + ssvf[p, AP_SVF_OUT_ROW, 12:15]
            nps = float(np.dot(pv, pv))
            if nps < 0.2025 or not (0.40 <= n0 / math.sqrt(nps) <= 2.50):
                continue
            p1c[j, pi] += 1
            p1f[j, pi, AP_P1F_SUM_P2] += nps
            for k in range(4):
                d = a4[k] - pv
                p1f[j, pi, AP_P1F_DOT_BASE + k] += float(np.dot(a4[k], pv))
                p1f[j, pi, AP_P1F_N2_BASE + k] += n4[k]
                p1f[j, pi, AP_P1F_DIFF2_BASE + k] += float(np.dot(d, d))


@njit(nogil=True, cache=True)
def _step4_s2_confirm_accum(
    dt: float,
    s2: int,
    awm: int,
    sw_m: int,
    sww_m: int,
    wf_m: int,
    q_raw: np.ndarray,
    a_sens: np.ndarray,
    q_wf: np.ndarray,
    has_qwf: bool,
    h_calm: bool,
    ay_h: float,
    m_h: float,
    gf: np.ndarray,
    gi: np.ndarray,
    hsvf: np.ndarray,
    ssvf: np.ndarray,
    si: np.ndarray,
    sf: np.ndarray,
    p1c: np.ndarray,
    p1f: np.ndarray,
    s2f: np.ndarray,
    inp: np.ndarray,
    a: float,
    e: float,
    a2: float,
    a3: float,
    eh: float,
    omeh: float,
) -> None:
    if (
        ((sw_m & sww_m) & (1 << s2)) == 0
        or (wf_m & (1 << s2)) == 0
        or (has_qwf and not _fin_q(q_wf[s2]))
    ):
        gi[AP_I64_S2_SVF_INIT] = 0
        gf[AP_F64_S2_WARMUP_S] = SVF_WARMUP_S
        return
    cx, cy, cz = apply_o24_vec3(int(si[s2, AP_SI_CANDIDATE_OP]), a_sens[s2, 0], a_sens[s2, 1], a_sens[s2, 2])
    rx, ry, rz = qrot_s(q_raw[s2, 0], q_raw[s2, 1], q_raw[s2, 2], q_raw[s2, 3], cx, cy, cz)
    if has_qwf:
        rx, ry, rz = qrot_s(q_wf[s2, 0], q_wf[s2, 1], q_wf[s2, 2], q_wf[s2, 3], rx, ry, rz)
    inp[0], inp[1], inp[2] = rx, ry, rz
    seed2 = gi[AP_I64_S2_SVF_INIT] == 0
    _svf(hsvf, AP_HSVF_S2_R0, inp, 0, 3, seed2, a, e, a2, a3, eh, omeh)
    if seed2:
        gi[AP_I64_S2_SVF_INIT] = 1
        gf[AP_F64_S2_WARMUP_S] = SVF_WARMUP_S
    elif gf[AP_F64_S2_WARMUP_S] > 0.0:
        gf[AP_F64_S2_WARMUP_S] = max(0.0, gf[AP_F64_S2_WARMUP_S] - dt)
    elif h_calm:
        j0 = ssvf[s2, AP_SVF_OUT_ROW, 6:9] + ssvf[s2, AP_SVF_OUT_ROW, 12:15]
        jc = hsvf[AP_HSVF_S2_OUT_ROW]
        nj0 = float(np.dot(j0, j0))
        njc = float(np.dot(jc, jc))
        nj = nj0 if nj0 >= njc else njc
        for pi in range(5):
            if pi < 4:
                p = int(PEER_NEIGHBORS[s2, pi])
                if p < 0 or not _healthy_peer(p, s2, awm, si, sf, p1c, p1f):
                    continue
                pv = ssvf[p, AP_SVF_OUT_ROW, 6:9] + ssvf[p, AP_SVF_OUT_ROW, 12:15]
                nps = float(np.dot(pv, pv))
                if nps < 0.25 and abs(ay_h) <= 0.35:
                    continue
                if nps < STAGE2_MIN_EXC2 or nj < STAGE2_MIN_EXC2:
                    continue
                ratio = math.sqrt(nj / nps)
                if ratio < STAGE2_RATIO_MIN or ratio > STAGE2_RATIO_MAX:
                    continue
            else:
                if m_h < STAGE2_HMD_MIN_EXC or nj < STAGE2_MIN_EXC2:
                    continue
                pv = hsvf[AP_HSVF_OUT_ROW]
                nps = m_h * m_h
                ratio = math.sqrt(nj / nps)
                if ratio < STAGE2_RATIO_MIN or ratio > STAGE2_RATIO_MAX:
                    continue
            d0 = j0 - pv
            dc = jc - pv
            gi[AP_I64_S2_CNT_BASE + pi] += 1
            s2f[pi, AP_S2F_DOT0] += float(np.dot(j0, pv))
            s2f[pi, AP_S2F_NJ0] += nj0
            s2f[pi, AP_S2F_NPS] += nps
            s2f[pi, AP_S2F_DIFF0] += float(np.dot(d0, d0))
            s2f[pi, AP_S2F_DOTC] += float(np.dot(jc, pv))
            s2f[pi, AP_S2F_NJC] += njc
            s2f[pi, AP_S2F_DIFFC] += float(np.dot(dc, dc))


@njit(nogil=True, cache=True)
def accel_polarity_step_with_bus_njit(
    ap: AccelPolarityState,
    now_ns: int,
    bus: FrontEndBusState,
    q_raw: np.ndarray,
    a_sens: np.ndarray,
    fresh_m: int,
    conn_m: int,
    q_wf: np.ndarray,
    has_qwf: bool,
    wf_m: int,
) -> int:
    if ap.u8[AP_U8_ENABLED] == 0:
        return 0
    gf, gi = ap.f64, ap.i64
    hsvf, ssvf, si, sf = ap.hsvf, ap.ssvf, ap.si, ap.sf
    p1c, p1f, s2f = ap.p1c, ap.p1f, ap.s2f
    if gi[AP_I64_LAST_NS] != 0 and 0 <= (now_ns - gi[AP_I64_LAST_NS]) < MIN_DT_NS:
        return 0
    dt = 0.02 if gi[AP_I64_LAST_NS] == 0 else (now_ns - gi[AP_I64_LAST_NS]) * 1e-9
    gi[AP_I64_LAST_NS] = now_ns
    if (not math.isfinite(dt)) or dt <= 0.0 or dt > MAX_DT_S:
        gi[AP_I64_HMD_SVF_INIT] = 0
        gi[AP_I64_S2_SVF_INIT] = 0
        gf[AP_F64_HMD_WARMUP_S] = SVF_WARMUP_S
        gf[AP_F64_S2_WARMUP_S] = SVF_WARMUP_S
        gf[AP_F64_HMD_ANG_DPS] = 0.0
        hsvf[AP_HSVF_OUT_ROW] = 0.0
        si[:, AP_SI_SVF0_INIT : AP_SI_SVFW_INIT + 1] = 0
        sf[:, AP_SF_WARMUP0_S : AP_SF_WARMUPW_S + 1] = SVF_WARMUP_S
        return 0
    gf[AP_F64_SIM_TIME_S] += dt
    a = WC * dt
    e = math.exp(-a)
    a2 = 0.5 * a * a
    a3 = a2 * a / 3.0
    eh = math.exp(-HP_WC * dt)
    omeh = 1.0 - eh

    hmd_ok = _step1_hmd_from_bus(dt, bus.f64, bus.i64, bus.ah_f, gf, gi, hsvf, eh, omeh)
    ay_h = hsvf[AP_HSVF_OUT_ROW, 1]
    m_h = math.sqrt(float(np.dot(hsvf[AP_HSVF_OUT_ROW], hsvf[AP_HSVF_OUT_ROW])))
    h_calm = hmd_ok and gf[AP_F64_HMD_ANG_DPS] <= 180.0
    h_excy = h_calm and abs(ay_h) > 0.35
    s2 = int(gi[AP_I64_ACTIVE_S2_SLOT])

    sw_m, sww_m = _step2_slots_svf_and_s1_hmd(
        dt, q_raw, a_sens, fresh_m, conn_m, q_wf, has_qwf, wf_m,
        h_calm, h_excy, ay_h, m_h, s2 >= 0, gf, si, sf, ssvf, ap.work_inp,
        a, e, a2, a3, eh, omeh,
    )
    if h_calm and has_qwf and sww_m != 0:
        _step3_s1_peer_accum(sww_m, si, ssvf, p1c, p1f, ap.work_a4, ap.work_n4)
    awm = sw_m & sww_m & wf_m
    if s2 >= 0:
        _step4_s2_confirm_accum(
            dt, s2, awm, sw_m, sww_m, wf_m, q_raw, a_sens, q_wf, has_qwf,
            h_calm, ay_h, m_h, gf, gi, hsvf, ssvf, si, sf, p1c, p1f, s2f, ap.work_inp,
            a, e, a2, a3, eh, omeh,
        )
    if (gf[AP_F64_SIM_TIME_S] - gf[AP_F64_LAST_EVAL_S]) >= 1.0:
        gf[AP_F64_LAST_EVAL_S] = gf[AP_F64_SIM_TIME_S]
        return _eval_gates(
            awm, gf, gi, si, sf, p1c, p1f, s2f, ap.pol_op, ap.stage,
            ap.work_ps, ap.work_pc, ap.work_pr0, ap.work_prb, ap.work_r4,
            ap.work_votes, ap.work_sr0, ap.work_srb,
        )
    return 0


@njit(nogil=True, cache=True)
def accel_polarity_pause_njit(ap: AccelPolarityState) -> None:
    ap.i64[AP_I64_LAST_NS] = 0
    ap.i64[AP_I64_HMD_SVF_INIT] = 0
    ap.i64[AP_I64_S2_SVF_INIT] = 0
    ap.f64[AP_F64_HMD_WARMUP_S] = SVF_WARMUP_S
    ap.f64[AP_F64_S2_WARMUP_S] = SVF_WARMUP_S
    ap.f64[AP_F64_HMD_ANG_DPS] = 0.0
    ap.hsvf[AP_HSVF_OUT_ROW, :] = 0.0
    ap.si[:, AP_SI_SVF0_INIT : AP_SI_SVFW_INIT + 1] = 0
    ap.sf[:, AP_SF_WARMUP0_S : AP_SF_WARMUPW_S + 1] = SVF_WARMUP_S


@njit(nogil=True, cache=True)
def accel_polarity_full_reset_njit(ap: AccelPolarityState) -> None:
    accel_polarity_pause_njit(ap)
    for j in range(9):
        if ap.si[j, AP_SI_STAGE] == STAGE_UNRESOLVABLE:
            ap.sf[j, AP_SF_S2_RETRY_AFTER_S] = ap.f64[AP_F64_SIM_TIME_S]
    if ap.i64[AP_I64_ACTIVE_S2_SLOT] >= 0:
        ap.i64[AP_I64_S2_SVF_INIT] = 0
        ap.f64[AP_F64_S2_WARMUP_S] = SVF_WARMUP_S
        ap.i64[AP_I64_S2_CNT_BASE:AP_I64_S2_CNT_END] = 0
        ap.s2f[:] = 0.0


@njit(nogil=True, cache=True)
def accel_polarity_reset_njit(ap: AccelPolarityState) -> None:
    ap.bound_proto[:] = -1
    ap.f64[AP_F64_SIM_TIME_S] = 0.0
    ap.f64[AP_F64_LAST_EVAL_S] = 0.0
    ap.i64[:] = 0
    ap.i64[AP_I64_ACTIVE_S2_SLOT] = -1
    ap.i64[AP_I64_TRUSTED_MASK] = 0x1FF
    ap.pol_op[:] = 0
    ap.stage[:] = STAGE_MONITORING
    ap.si[:] = 0
    ap.si[:, AP_SI_TRUSTED] = 1
    ap.sf[:] = 0.0
    ap.sf[:, AP_SF_LAST_ID_CORR : AP_SF_LAST_BEST_CORR + 1] = math.nan
    ap.sf[:, AP_SF_RZ_ALL_LAST_BOUT_S] = -1e9
    ap.sf[:, AP_SF_RZ_HI_LAST_BOUT_S] = -1e9
    ap.p1c[:] = 0
    ap.p1f[:] = 0.0
    ap.s2f[:] = 0.0
    accel_polarity_pause_njit(ap)


@njit(nogil=True, cache=True)
def accel_polarity_set_head_neck_njit(ap: AccelPolarityState, hs: float, nl: float) -> None:
    if math.isfinite(hs) and hs >= 0.0:
        ap.f64[AP_F64_HEAD_SHIFT] = hs
    if math.isfinite(nl) and nl >= 0.0:
        ap.f64[AP_F64_NECK_LEN] = nl


@njit(nogil=True, cache=True)
def accel_polarity_rebind_slot_njit(
    ap: AccelPolarityState,
    j: int,
    is_none: bool,
    p_chg: bool,
    tr_op: int,
    tr_trusted: bool,
    tr_confirmed_quar: bool = False,
) -> int:
    prev_op = int(ap.si[j, AP_SI_RESOLVED_OP])
    prev_trusted = ap.si[j, AP_SI_TRUSTED] != 0
    _clear_s1(j, ap.si, ap.sf, ap.p1c, ap.p1f)
    ap.si[j, AP_SI_SVF0_INIT] = 0
    ap.si[j, AP_SI_SVFW_INIT] = 0
    ap.sf[j, AP_SF_WARMUP0_S] = SVF_WARMUP_S
    ap.sf[j, AP_SF_WARMUPW_S] = SVF_WARMUP_S
    ap.sf[j, AP_SF_LAST_ID_CORR] = math.nan
    ap.sf[j, AP_SF_LAST_BEST_CORR] = math.nan
    ap.sf[j, AP_SF_S2_RETRY_AFTER_S] = 0.0
    sync_bit = 0
    if p_chg and (not is_none):
        ap.si[j, AP_SI_RESOLVED_OP] = 0
        ap.si[j, AP_SI_CANDIDATE_OP] = 0
        ap.si[j, AP_SI_STAGE] = STAGE_MONITORING
        ap.si[j, AP_SI_TRUSTED] = 1
        sync_bit = 1 << j
    elif is_none:
        ap.si[j, AP_SI_RESOLVED_OP] = 0
        ap.si[j, AP_SI_CANDIDATE_OP] = 0
        ap.si[j, AP_SI_STAGE] = STAGE_MONITORING
        ap.si[j, AP_SI_TRUSTED] = 1
        if prev_op != 0 or (not prev_trusted):
            sync_bit = 1 << j
    else:
        op = tr_op if 0 <= tr_op < O24_COUNT else 0
        if tr_confirmed_quar:
            ap.si[j, AP_SI_RESOLVED_OP] = 0
            ap.si[j, AP_SI_CANDIDATE_OP] = 0
            ap.si[j, AP_SI_STAGE] = STAGE_UNRESOLVABLE
            ap.si[j, AP_SI_TRUSTED] = 0
        elif op == 0 and (not tr_trusted):
            ap.si[j, AP_SI_RESOLVED_OP] = 0
            ap.si[j, AP_SI_CANDIDATE_OP] = 0
            ap.si[j, AP_SI_STAGE] = STAGE_MONITORING
            ap.si[j, AP_SI_TRUSTED] = 1
        else:
            ap.si[j, AP_SI_RESOLVED_OP] = op
            ap.si[j, AP_SI_CANDIDATE_OP] = op
            ap.si[j, AP_SI_TRUSTED] = 1 if (op != 0 or tr_trusted) else 0
            ap.si[j, AP_SI_STAGE] = STAGE_CONFIRMED if op != 0 else STAGE_MONITORING
        new_op = int(ap.si[j, AP_SI_RESOLVED_OP])
        new_trusted = ap.si[j, AP_SI_TRUSTED] != 0
        if prev_op != new_op or prev_trusted != new_trusted:
            sync_bit = 1 << j
    _sync_s2(ap.i64, ap.f64, ap.si, ap.sf, ap.s2f, ap.pol_op, ap.stage, ap.i64[AP_I64_ACTIVE_S2_SLOT] == j)
    return sync_bit


@njit(nogil=True, cache=True)
def accel_polarity_seed_slot_njit(ap: AccelPolarityState, j: int, ik_defaults_op: int, quarantined: bool) -> None:
    if j < 0 or j >= 9:
        return
    _clear_s1(j, ap.si, ap.sf, ap.p1c, ap.p1f)
    ap.si[j, AP_SI_SVF0_INIT] = 0
    ap.si[j, AP_SI_SVFW_INIT] = 0
    ap.sf[j, AP_SF_WARMUP0_S] = SVF_WARMUP_S
    ap.sf[j, AP_SF_WARMUPW_S] = SVF_WARMUP_S
    ap.sf[j, AP_SF_LAST_ID_CORR] = math.nan
    ap.sf[j, AP_SF_LAST_BEST_CORR] = math.nan
    ap.sf[j, AP_SF_S2_RETRY_AFTER_S] = 0.0
    if quarantined:
        ap.si[j, AP_SI_RESOLVED_OP] = 0
        ap.si[j, AP_SI_CANDIDATE_OP] = 0
        ap.si[j, AP_SI_STAGE] = STAGE_UNRESOLVABLE
        ap.si[j, AP_SI_TRUSTED] = 0
    else:
        op = ik_defaults_op if 0 <= ik_defaults_op < O24_COUNT else 0
        ap.si[j, AP_SI_RESOLVED_OP] = op
        ap.si[j, AP_SI_CANDIDATE_OP] = op
        ap.si[j, AP_SI_TRUSTED] = 1
        ap.si[j, AP_SI_STAGE] = STAGE_CONFIRMED if op != 0 else STAGE_MONITORING
    _sync_s2(ap.i64, ap.f64, ap.si, ap.sf, ap.s2f, ap.pol_op, ap.stage, ap.i64[AP_I64_ACTIVE_S2_SLOT] == j)


class TrackerAccelPolarityMonitor:
    """Thin facade owning AccelPolarityState and delegating HMD SVF4 strictly to FrontEndSignalBus."""

    __slots__ = ("state", "_bound", "_bound_hw_gen", "_fallback_bus", "_fb_last_ns")
    NUM_SLOTS = NUM_IMUS
    STAGE_MONITORING = STAGE_MONITORING
    STAGE_QUARANTINED = STAGE_QUARANTINED
    STAGE_CONFIRMED = STAGE_CONFIRMED
    STAGE_UNRESOLVABLE = STAGE_UNRESOLVABLE

    def __init__(self, enabled: bool = True) -> None:
        self.state: AccelPolarityState = make_accel_polarity_state(enabled=enabled)
        self._bound: list[Optional[Tracker]] = [None] * 9
        self._bound_hw_gen: list[int] = [-1] * 9
        self._fallback_bus: Optional[FrontEndSignalBus] = None
        self._fb_last_ns: int = 0

    def _get_fallback_bus(self) -> FrontEndSignalBus:
        if self._fallback_bus is None:
            fb = FrontEndSignalBus()
            fb.set_head_neck_offsets(float(self.state.f64[AP_F64_HEAD_SHIFT]), float(self.state.f64[AP_F64_NECK_LEN]))
            self._fallback_bus = fb
        return self._fallback_bus

    def _reset_fallback_bus(self) -> None:
        self._fb_last_ns = 0
        if self._fallback_bus is not None:
            self._fallback_bus.reset_continuity()

    @property
    def enabled(self) -> bool:
        return bool(self.state.u8[AP_U8_ENABLED])

    @enabled.setter
    def enabled(self, v: bool) -> None:
        self.state.u8[AP_U8_ENABLED] = 1 if v else 0

    @property
    def accel_trusted_mask(self) -> int:
        return int(self.state.i64[AP_I64_TRUSTED_MASK])

    @property
    def _gf(self) -> np.ndarray:
        return self.state.f64

    @property
    def _gi(self) -> np.ndarray:
        return self.state.i64

    @property
    def _si(self) -> np.ndarray:
        return self.state.si

    @property
    def _sf(self) -> np.ndarray:
        return self.state.sf

    def set_head_neck_offsets(self, hs: float, nl: float) -> None:
        accel_polarity_set_head_neck_njit(self.state, float(hs), float(nl))
        if self._fallback_bus is not None:
            self._fallback_bus.set_head_neck_offsets(float(hs), float(nl))

    def get_resolved_op(self, s: int) -> int:
        return int(self.state.pol_op[s]) if 0 <= s < 9 else 0

    def is_slot_trusted(self, s: int) -> bool:
        return bool(self.state.si[s, AP_SI_TRUSTED]) if 0 <= s < 9 else True

    def get_stage(self, s: int) -> int:
        return int(self.state.stage[s]) if 0 <= s < 9 else STAGE_MONITORING

    def get_candidate_op(self, s: int) -> int:
        return int(self.state.si[s, AP_SI_CANDIDATE_OP]) if 0 <= s < 9 else 0

    def get_last_identity_corr(self, s: int) -> float:
        return float(self.state.sf[s, AP_SF_LAST_ID_CORR]) if 0 <= s < 9 else math.nan

    def snapshot(self) -> AccelPolaritySnapshot:
        ap = self.state
        m = int(ap.i64[AP_I64_TRUSTED_MASK])
        return AccelPolaritySnapshot(
            bool(ap.u8[AP_U8_ENABLED]),
            m,
            bin((~m) & 0x1FF).count("1"),
            int(ap.i64[AP_I64_ACTIVE_S2_SLOT]),
            float(ap.f64[AP_F64_SIM_TIME_S]),
            tuple(
                AccelPolaritySlotStatus(
                    j, SLOT_LABELS[j], int(ap.stage[j]), bool(ap.si[j, AP_SI_TRUSTED]),
                    int(ap.pol_op[j]), o24_label(int(ap.pol_op[j])),
                    int(ap.si[j, AP_SI_CANDIDATE_OP]), o24_label(int(ap.si[j, AP_SI_CANDIDATE_OP])),
                    float(ap.sf[j, AP_SF_LAST_ID_CORR]), float(ap.sf[j, AP_SF_LAST_BEST_CORR]),
                )
                for j in range(9)
            ),
        )

    def on_pause_tracking(self) -> None:
        self._reset_fallback_bus()
        accel_polarity_pause_njit(self.state)

    on_unpause_tracking = on_pause_tracking

    def set_paused_for_tracking(self, paused: bool) -> None:
        if paused:
            self.on_pause_tracking()

    def on_full_reset(self) -> None:
        self._reset_fallback_bus()
        accel_polarity_full_reset_njit(self.state)

    on_yaw_reset = on_recenter_shift = on_full_reset

    def on_mounting_reset(self, yaw_reset_included: bool = False) -> None:
        self.on_full_reset()

    def reset(self) -> None:
        self._bound[:] = [None] * 9
        self._bound_hw_gen[:] = [-1] * 9
        self._reset_fallback_bus()
        accel_polarity_reset_njit(self.state)

    def seed_calibrated_polarity(
        self,
        slot: int,
        tracker: Optional[Tracker],
        ik_defaults_op: int,
        quarantined: bool = False,
    ) -> None:
        j = int(slot)
        if not (0 <= j < 9):
            return
        q_flag = bool(quarantined)
        op = 0 if q_flag else (int(ik_defaults_op) if 0 <= int(ik_defaults_op) < O24_COUNT else 0)
        trusted = not q_flag
        accel_polarity_seed_slot_njit(self.state, j, op, q_flag)
        if tracker is not None:
            self._bound[j] = tracker
            self._bound_hw_gen[j] = int(tracker.accel_polarity_hw_gen)
            pv = getattr(getattr(tracker, "device", None), "protocolVersion", -1)
            self.state.bound_proto[j] = pv if (isinstance(pv, int) and not isinstance(pv, bool)) else -1
            tracker.accel_polarity_op = op
            tracker.accel_polarity_trusted = trusted
            tracker.accel_polarity_confirmed_quarantine = q_flag

    seedCalibratedPolarity = seed_calibrated_polarity

    def ingest_direct(
        self,
        now_ns: int,
        p_hmd3: Sequence[float] | np.ndarray,
        q_hmd4: Sequence[float] | np.ndarray,
        hmd_fresh: bool,
        q_raw9x4: np.ndarray,
        a_sens9x3: np.ndarray,
        fresh_mask: int,
        conn_mask: int,
        q_world_fix9x4: Optional[np.ndarray] = None,
        world_fix_mask: Optional[int] = None,
    ) -> int:
        ap = self.state
        if ap.u8[AP_U8_ENABLED] == 0:
            return 0
        t_ns = int(now_ns)
        fb = self._get_fallback_bus()
        if self._fb_last_ns == 0 or self._fb_last_ns != t_ns:
            dt = 0.02 if self._fb_last_ns == 0 else (t_ns - self._fb_last_ns) * 1e-9
            self._fb_last_ns = t_ns
            if (not math.isfinite(dt)) or dt < 0.0 or dt > MAX_DT_S:
                fb.reset_continuity()
                dt = 0.0
            ph = np.asarray(p_hmd3, dtype=np.float64).ravel()
            qh = np.asarray(q_hmd4, dtype=np.float64).ravel()
            front_end_bus_step_hmd_njit(
                fb.state, dt, float(ph[0]), float(ph[1]), float(ph[2]),
                True, float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3]),
                bool(hmd_fresh), 0.0 if hmd_fresh else 1e9,
            )
        return self.ingest_direct_with_bus(
            t_ns, fb, q_raw9x4, a_sens9x3, fresh_mask, conn_mask, q_world_fix9x4, world_fix_mask,
        )

    def ingest_direct_with_bus(
        self,
        now_ns: int,
        shared_bus: object,
        q_raw9x4: np.ndarray,
        a_sens9x3: np.ndarray,
        fresh_mask: int,
        conn_mask: int,
        q_world_fix9x4: Optional[np.ndarray] = None,
        world_fix_mask: Optional[int] = None,
    ) -> int:
        ap = self.state
        if ap.u8[AP_U8_ENABLED] == 0:
            return 0
        bus_st = shared_bus.state if hasattr(shared_bus, "state") else shared_bus
        qwf = ap.live_qwf if q_world_fix9x4 is None else np.ascontiguousarray(q_world_fix9x4, dtype=np.float64).reshape(9, 4)
        return int(accel_polarity_step_with_bus_njit(
            ap,
            int(now_ns),
            bus_st,
            np.ascontiguousarray(q_raw9x4, dtype=np.float64).reshape(9, 4),
            np.ascontiguousarray(a_sens9x3, dtype=np.float64).reshape(9, 3),
            int(fresh_mask),
            int(conn_mask),
            qwf,
            q_world_fix9x4 is not None,
            int(conn_mask if world_fix_mask is None else world_fix_mask),
        ))

    @staticmethod
    def _live_slot_trackers(skeleton: HumanSkeleton) -> tuple[Optional[Tracker], ...]:
        pt = skeleton.pos_trackers
        _l = lambda t: t if (t is not None and t.send_data and is_physical_imu_with_accel(t)) else None
        hi, wa, ch, uch = _l(pt[6]), _l(pt[5]), _l(pt[4]), _l(pt[3])
        return (hi or wa, wa if hi is not None else None, ch or uch, _l(pt[7]), _l(pt[8]), _l(pt[9]), _l(pt[10]), _l(pt[15]), _l(pt[16]))

    def sync_bindings_from_skeleton(self, skeleton: HumanSkeleton) -> int:
        """Immediately sync per-slot tracker bindings from skeleton without stepping filters."""
        ap = self.state
        if ap.u8[AP_U8_ENABLED] == 0:
            return 0
        live = self._live_slot_trackers(skeleton)
        changed = 0
        for j, tr in enumerate(live):
            if tr is not self._bound[j]:
                pv = getattr(getattr(tr, "device", None), "protocolVersion", -1) if tr is not None else -1
                pv = pv if (isinstance(pv, int) and not isinstance(pv, bool)) else -1
                hw_gen = int(tr.accel_polarity_hw_gen) if tr is not None else -1
                self._bound[j] = tr
                self._bound_hw_gen[j] = hw_gen
                ap.bound_proto[j] = pv
                op = int(tr.accel_polarity_op) if tr is not None else 0
                ok = bool(tr.accel_polarity_trusted) if tr is not None else True
                c_quar = bool(tr.accel_polarity_confirmed_quarantine) if tr is not None else False
                sb = int(accel_polarity_rebind_slot_njit(ap, j, tr is None, False, op, ok, c_quar))
                if sb != 0:
                    changed |= sb
                if tr is not None:
                    if c_quar:
                        tr.accel_polarity_op = 0
                        tr.accel_polarity_trusted = False
                    elif op == 0 and (not ok):
                        tr.accel_polarity_trusted = True
                    elif op != 0 and (not ok):
                        tr.accel_polarity_trusted = True
        return changed

    syncBindingsFromSkeleton = sync_bindings_from_skeleton

    def update_from_skeleton(
        self,
        skeleton: HumanSkeleton,
        now_ns: Optional[int] = None,
        shared_bus: Optional[object] = None,
    ) -> int:
        ap = self.state
        if ap.u8[AP_U8_ENABLED] == 0 or skeleton.pause_tracking:
            return 0
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        last_ns = int(ap.i64[AP_I64_LAST_NS])
        if last_ns != 0 and 0 <= (t_ns - last_ns) < MIN_DT_NS:
            return 0
        self.set_head_neck_offsets(float(skeleton.offsets[0]), float(skeleton.offsets[1]))
        live = self._live_slot_trackers(skeleton)
        qr, as_, qwf = ap.live_qr, ap.live_acc, ap.live_qwf
        sync_m = conn_m = fresh_m = wf_m = 0
        for j, tr in enumerate(live):
            pv = getattr(getattr(tr, "device", None), "protocolVersion", -1) if tr is not None else -1
            pv = pv if (isinstance(pv, int) and not isinstance(pv, bool)) else -1
            prev_pv = int(ap.bound_proto[j])
            hw_gen = int(tr.accel_polarity_hw_gen) if tr is not None else -1
            same_obj = (tr is self._bound[j]) and (tr is not None)
            rebind = tr is not self._bound[j]
            p_chg = same_obj and pv > 0 and prev_pv > 0 and prev_pv != pv
            hw_chg = same_obj and self._bound_hw_gen[j] != hw_gen
            if rebind or p_chg or hw_chg:
                if p_chg and (not hw_chg) and tr is not None:
                    tr.reset_accel_polarity()
                    hw_gen = int(tr.accel_polarity_hw_gen)
                self._bound[j] = tr
                self._bound_hw_gen[j] = hw_gen
                ap.bound_proto[j] = pv
                op = int(tr.accel_polarity_op) if tr is not None else 0
                ok = bool(tr.accel_polarity_trusted) if tr is not None else True
                c_quar = bool(tr.accel_polarity_confirmed_quarantine) if tr is not None else False
                reset_chg = p_chg or hw_chg
                sb = int(accel_polarity_rebind_slot_njit(ap, j, tr is None, reset_chg, op, ok, c_quar))
                if sb != 0:
                    sync_m |= sb
                if (not reset_chg) and tr is not None:
                    if c_quar:
                        tr.accel_polarity_op = 0
                        tr.accel_polarity_trusted = False
                    elif op == 0 and (not ok):
                        tr.accel_polarity_trusted = True
                    elif op != 0 and (not ok):
                        tr.accel_polarity_trusted = True
            elif tr is not None and prev_pv <= 0 and pv > 0:
                ap.bound_proto[j] = pv
            if tr is None:
                continue
            conn_m |= 1 << j
            if (tr.last_data_tick_ns <= 0 or max(0.0, (t_ns - tr.last_data_tick_ns) * 1e-6) <= tr.hard_packet_age_ms()) and _fin_q(tr.raw_rot) and math.isfinite(float(tr.acc[0] + tr.acc[1] + tr.acc[2])):
                qr[j] = tr.raw_rot
                as_[j] = tr.acc
                fresh_m |= 1 << j
                if tr.allow_reset and (not tr.needs_reset) and _fin_q(tr.world_heading_fix):
                    qwf[j] = tr.world_heading_fix
                    wf_m |= 1 << j
        if shared_bus is not None and int(getattr(shared_bus, "step_seq", 0)) > 0:
            bus_st = shared_bus.state if hasattr(shared_bus, "state") else shared_bus
        else:
            fb = self._get_fallback_bus()
            fb.update_from_skeleton(skeleton, t_ns)
            bus_st = fb.state
        step_m = int(accel_polarity_step_with_bus_njit(ap, t_ns, bus_st, qr, as_, fresh_m, conn_m, qwf, True, wf_m))
        tot = sync_m | step_m
        for j, tr in enumerate(live):
            if tr is not None and (tot & (1 << j)) != 0:
                tr.accel_polarity_op = int(ap.pol_op[j])
                tr.accel_polarity_trusted = bool(ap.si[j, AP_SI_TRUSTED])
                if (step_m & (1 << j)) != 0:
                    st_j = int(ap.stage[j])
                    if st_j == STAGE_CONFIRMED or st_j == STAGE_MONITORING:
                        tr.accel_polarity_confirmed_quarantine = False
        return tot

    ingest_from_skeleton = update_from_skeleton


__all__ = [
    "AP_F64_HEAD_SHIFT",
    "AP_F64_HMD_ANG_DPS",
    "AP_F64_HMD_WARMUP_S",
    "AP_F64_LAST_EVAL_S",
    "AP_F64_NECK_LEN",
    "AP_F64_S2_WARMUP_S",
    "AP_F64_SIM_TIME_S",
    "AP_I64_ACTIVE_S2_SLOT",
    "AP_I64_HMD_SVF_INIT",
    "AP_I64_LAST_NS",
    "AP_I64_S2_CNT_BASE",
    "AP_I64_S2_SVF_INIT",
    "AP_I64_TRUSTED_MASK",
    "AP_U8_ENABLED",
    "AccelPolaritySlotStatus",
    "AccelPolaritySnapshot",
    "AccelPolarityState",
    "NUM_IMUS",
    "O24_COUNT",
    "O24_IDENTITY",
    "O24_LABELS",
    "O24_PERM",
    "O24_RZ_90",
    "O24_RZ_180",
    "O24_RZ_270",
    "O24_SIGN",
    "RZ_OP_COUNT",
    "SLOT_LABELS",
    "STAGE_CONFIRMED",
    "STAGE_MONITORING",
    "STAGE_QUARANTINED",
    "STAGE_UNRESOLVABLE",
    "TrackerAccelPolarityMonitor",
    "accel_polarity_full_reset_njit",
    "accel_polarity_pause_njit",
    "accel_polarity_rebind_slot_njit",
    "accel_polarity_reset_njit",
    "accel_polarity_seed_slot_njit",
    "accel_polarity_set_head_neck_njit",
    "accel_polarity_step_with_bus_njit",
    "apply_o24_vec3",
    "is_physical_imu_with_accel",
    "is_tracker_live",
    "make_accel_polarity_state",
    "o24_label",
]

