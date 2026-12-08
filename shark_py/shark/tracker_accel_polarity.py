"""Runtime 50 Hz, yaw-invariant O_24 accelerometer polarity monitor (SlimeVR @ 0b6adc1a4)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence

import numpy as np
from numba import njit

from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import RAD_TO_DEG, clamp, qrot_s, qto_mat3_s
from shark_py.slimevr.tracker import NUM_IMUS, O24_COUNT, O24_PERM, O24_SIGN, Tracker, TrackerDataType, apply_o24_vec3

O24_IDENTITY, O24_RZ_90, O24_RZ_180, O24_RZ_270 = 0, 1, 2, 3
STAGE_MONITORING, STAGE_QUARANTINED, STAGE_CONFIRMED, STAGE_UNRESOLVABLE = 0, 1, 2, 3
MIN_DT_NS, MAX_DT_S, SVF_WARMUP_S = 19_000_000, 0.25, 0.60
STAGE1_MIN_MAG_SENS = 0.20
STAGE1_MIN_MAG_RATIO = 0.25
STAGE2_MIN_EXC = 0.20
STAGE2_MIN_EXC2 = STAGE2_MIN_EXC * STAGE2_MIN_EXC
STAGE2_HMD_MIN_EXC = 0.35
STAGE2_RATIO_MIN, STAGE2_RATIO_MAX = 0.40, 2.50
STAGE2_REPROBE_COOLDOWN_S = 10.0
SF_S2_RETRY_AFTER_S: int = 77
WC, HP_WC = 2.0 * math.pi * 3.0, 2.0 * math.pi * 0.30
WC2 = WC * WC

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

# AccelPolarityState scalar index constants
AP_F64_HEAD_SHIFT: int = 0
AP_F64_NECK_LEN: int = 1
AP_F64_SIM_TIME_S: int = 2
AP_F64_LAST_EVAL_S: int = 3
AP_F64_HMD_WARMUP_S: int = 4
AP_F64_HMD_ANG_DPS: int = 5
AP_F64_S2_WARMUP_S: int = 6

AP_I64_LAST_NS: int = 0
AP_I64_HMD_SVF_INIT: int = 1
AP_I64_HMD_Q_INIT: int = 2
AP_I64_ACTIVE_S2_SLOT: int = 3
AP_I64_S2_SVF_INIT: int = 4
AP_I64_TRUSTED_MASK: int = 5
AP_I64_S2_CNT_BASE: int = 6

AP_U8_ENABLED: int = 0


class AccelPolarityState(NamedTuple):
    pol_op: np.ndarray       # (9,) int8: resolved O_24 op per slot (mirrors si[:, 0])
    stage: np.ndarray        # (9,) int8: stage per slot (mirrors si[:, 2])
    f64: np.ndarray          # (12,) float64: global floats + prev HMD quat [8:12]
    i64: np.ndarray          # (16,) int64: global ints/masks/Stage-2 counts
    u8: np.ndarray           # (1,) uint8: [ENABLED]
    hsvf: np.ndarray         # (14, 3) float64: HMD + Stage-2 SVF buffers
    ssvf: np.ndarray         # (9, 7, 21) float64: per-slot SVF buffers
    si: np.ndarray           # (9, 13) int64: per-slot integer state
    sf: np.ndarray           # (9, 78) float64: per-slot float accumulators + [77]=s2_retry_after_s
    p1c: np.ndarray          # (9, 4) int64: Stage-1 peer sample counts
    p1f: np.ndarray          # (9, 4, 13) float64: Stage-1 peer accumulators
    s2f: np.ndarray          # (5, 7) float64: Stage-2 accumulators
    bound_proto: np.ndarray  # (9,) int64: protocol versions for bound slots
    live_ph3: np.ndarray     # (3,) float64 scratch
    live_qh4: np.ndarray     # (4,) float64 scratch
    live_qr: np.ndarray      # (9, 4) float64 scratch
    live_acc: np.ndarray     # (9, 3) float64 scratch
    live_qwf: np.ndarray     # (9, 4) float64 scratch


def make_accel_polarity_state(enabled: bool = True) -> AccelPolarityState:
    pol_op = np.zeros(9, dtype=np.int8)
    stage = np.zeros(9, dtype=np.int8)
    f64 = np.array((0.10, 0.10, 0.0, 0.0, SVF_WARMUP_S, 0.0, SVF_WARMUP_S, 0.0, 1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    i64 = np.zeros(16, dtype=np.int64)
    i64[AP_I64_ACTIVE_S2_SLOT] = -1
    i64[AP_I64_TRUSTED_MASK] = 0x1FF
    u8 = np.array((1 if enabled else 0,), dtype=np.uint8)
    hsvf = np.zeros((14, 3), dtype=np.float64)
    ssvf = np.zeros((9, 7, 21), dtype=np.float64)
    si = np.zeros((9, 13), dtype=np.int64)
    si[:, 3] = 1
    sf = np.zeros((9, 78), dtype=np.float64)
    sf[:, 0:2] = SVF_WARMUP_S
    sf[:, 2:4] = math.nan
    sf[:, 6] = -1e9
    sf[:, 8] = -1e9
    p1c = np.zeros((9, 4), dtype=np.int64)
    p1f = np.zeros((9, 4, 13), dtype=np.float64)
    s2f = np.zeros((5, 7), dtype=np.float64)
    bound_proto = np.full(9, -1, dtype=np.int64)
    live_ph3 = np.zeros(3, dtype=np.float64)
    live_qh4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    live_qr = np.zeros((9, 4), dtype=np.float64)
    live_acc = np.zeros((9, 3), dtype=np.float64)
    live_qwf = np.zeros((9, 4), dtype=np.float64)
    return AccelPolarityState(
        pol_op, stage, f64, i64, u8, hsvf, ssvf, si, sf, p1c, p1f, s2f,
        bound_proto, live_ph3, live_qh4, live_qr, live_acc, live_qwf,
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
def _top2(r: np.ndarray, start: int, n: int):
    bo = int(np.argmax(r[start:n])) + start
    bv, sec = r[bo], -2.0
    for k in range(n):
        if k != bo and r[k] > sec:
            sec = r[k]
    return bo, bv, sec


@njit(nogil=True, cache=True)
def _svf(svf: np.ndarray, r0: int, inp: np.ndarray, c0: int, c1: int, seed: bool, wc2: float, a: float, e: float, a2: float, a3: float, eh: float, omeh: float) -> None:
    for c in range(c0, c1):
        xn = inp[c]
        if seed:
            svf[r0 : r0 + 5, c] = xn
            svf[r0 + 5, c] = 0.0 if wc2 > 0.0 else xn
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
            sig = wc2 * (ny2 - 2.0 * ny3 + ny4) if wc2 > 0.0 else ny4
            hp = eh * svf[r0 + 5, c] + omeh * sig
            svf[r0 + 5, c], svf[r0 + 6, c] = hp, sig - hp


@njit(nogil=True, cache=True)
def _clear_s1(j: int, si: np.ndarray, sf: np.ndarray, p1c: np.ndarray, p1f: np.ndarray) -> None:
    si[j, 6:13] = 0
    sf[j, 4:77] = 0.0
    sf[j, 6] = sf[j, 8] = -1e9
    p1c[j] = 0
    p1f[j] = 0.0
    for s in range(9):
        for pi in range(4):
            if PEER_NEIGHBORS[s, pi] == j:
                p1c[s, pi] = 0
                p1f[s, pi] = 0.0


@njit(nogil=True, cache=True)
def _sync_s2(gi: np.ndarray, gf: np.ndarray, si: np.ndarray, sf: np.ndarray, s2f: np.ndarray, pol_op: np.ndarray, stage: np.ndarray, pick: bool) -> None:
    m, best, br0 = 0, -1, math.inf
    for j in range(9):
        pol_op[j] = np.int8(si[j, 0])
        stage[j] = np.int8(si[j, 2])
        if si[j, 3] != 0:
            m |= 1 << j
        if pick and si[j, 2] == STAGE_QUARANTINED:
            r = sf[j, 2] if math.isfinite(sf[j, 2]) else 0.0
            if r < br0:
                br0, best = r, j
    if pick and best < 0:
        sim_t, bt = gf[AP_F64_SIM_TIME_S], math.inf
        for j in range(9):
            if si[j, 2] == STAGE_UNRESOLVABLE and si[j, 1] > 0 and sim_t >= sf[j, SF_S2_RETRY_AFTER_S]:
                if sf[j, SF_S2_RETRY_AFTER_S] < bt:
                    bt, best = sf[j, SF_S2_RETRY_AFTER_S], j
    gi[AP_I64_TRUSTED_MASK] = m
    if pick:
        gi[AP_I64_ACTIVE_S2_SLOT] = best
        gi[AP_I64_S2_SVF_INIT] = 0
        gf[AP_F64_S2_WARMUP_S] = SVF_WARMUP_S
        gi[6:11] = 0
        s2f[:] = 0.0


@njit(nogil=True, cache=True)
def _op_corr(j: int, op: int, sf: np.ndarray) -> float:
    sh = sf[j, 4]
    m0, m1, m2 = int(O24_PERM[op, 0]), 3 + int(O24_PERM[op, 1]), 6 + int(O24_PERM[op, 2])
    s0, s1, s2 = np.float64(O24_SIGN[op, 0]), np.float64(O24_SIGN[op, 1]), np.float64(O24_SIGN[op, 2])
    a0, b0 = min(m0, m1), max(m0, m1)
    a1, b1 = min(m0, m2), max(m0, m2)
    a2, b2 = min(m1, m2), max(m1, m2)
    num = s0 * sf[j, 14 + m0] + s1 * sf[j, 14 + m1] + s2 * sf[j, 14 + m2]
    den = (
        sf[j, 23 + ((m0 * (17 - m0)) >> 1) + m0]
        + sf[j, 23 + ((m1 * (17 - m1)) >> 1) + m1]
        + sf[j, 23 + ((m2 * (17 - m2)) >> 1) + m2]
        + 2.0 * (
            s0 * s1 * sf[j, 23 + ((a0 * (17 - a0)) >> 1) + b0]
            + s0 * s2 * sf[j, 23 + ((a1 * (17 - a1)) >> 1) + b1]
            + s1 * s2 * sf[j, 23 + ((a2 * (17 - a2)) >> 1) + b2]
        )
    )
    r = (num / math.sqrt(sh * den)) if (sh > 1e-12 and den > 1e-12) else 0.0
    return clamp(r, -1.0, 1.0) if math.isfinite(r) else 0.0


@njit(nogil=True, cache=True)
def _rz_corr(j: int, k: int, sf: np.ndarray) -> float:
    sh, s, b = sf[j, 7], (1.0 if k < 2 else -1.0), (k & 1)
    num = s * sf[j, 68 + b] + sf[j, 70]
    den = sf[j, 71 + 3 * b] + sf[j, 76] + 2.0 * s * sf[j, 73 + 2 * b]
    r = (num / math.sqrt(sh * den)) if (sh > 1e-12 and den > 1e-12) else 0.0
    return clamp(r, -1.0, 1.0) if math.isfinite(r) else 0.0


@njit(nogil=True, cache=True)
def _healthy_peer(p: int, excl: int, awm: int, si: np.ndarray, sf: np.ndarray, p1c: np.ndarray, p1f: np.ndarray) -> bool:
    if (awm & (1 << p)) == 0 or si[p, 3] == 0:
        return False
    if math.isfinite(sf[p, 2]) and sf[p, 2] >= 0.50:
        return True
    if si[p, 6] < 50:
        for pi in range(4):
            o = int(PEER_NEIGHBORS[p, pi])
            if o >= 0 and o != excl and si[o, 3] != 0 and p1c[p, pi] >= 100 and (p1f[p, pi, 1] / math.sqrt(max(1e-12, p1f[p, pi, 5] * p1f[p, pi, 0]))) >= 0.65:
                return True
    return False


@njit(nogil=True, cache=True)
def _eval_gates(awm: int, gf: np.ndarray, gi: np.ndarray, si: np.ndarray, sf: np.ndarray, p1c: np.ndarray, p1f: np.ndarray, s2f: np.ndarray, pol_op: np.ndarray, stage: np.ndarray) -> int:
    changed, n_peel = 0, 0
    ps, pc, pr0, prb, r24 = np.empty(9, dtype=np.int64), np.empty(9, dtype=np.int64), np.empty(9), np.empty(9), np.empty(24)
    for j in range(9):
        if si[j, 6] >= 50:
            sf[j, 2] = _op_corr(j, int(si[j, 0]), sf)
        if si[j, 2] != STAGE_MONITORING:
            continue
        cand, cr0, crb, mn, mag_ok = 0, 0.0, 0.0, si[j, 12], False
        if mn >= 50:
            mh, ms = sf[j, 9] / mn, sf[j, 10] / mn
            vh, vs = sf[j, 11] - mn * mh * mh, sf[j, 12] - mn * ms * ms
            if vh > 1e-12 and vs > 1e-12 and ms >= STAGE1_MIN_MAG_SENS and ms >= STAGE1_MIN_MAG_RATIO * mh:
                mc = (sf[j, 13] - mn * mh * ms) / math.sqrt(vh * vs)
                mag_ok = math.isfinite(mc) and clamp(mc, -1.0, 1.0) >= 0.35
        if mag_ok:
            if si[j, 9] >= 100 and si[j, 10] >= 2:
                r0 = _rz_corr(j, 0, sf)
                if math.isfinite(r0) and r0 < 0.25:
                    r24[0], r24[1], r24[2], r24[3] = r0, _rz_corr(j, 1, sf), _rz_corr(j, 2, sf), _rz_corr(j, 3, sf)
                    bo, bv, sec = _top2(r24, 1, 4)
                    if (bo == 2 and r0 < -0.25 and bv >= 0.60 and bv - r0 >= 0.50 and bv - sec >= 0.25) or ((bo == 1 or bo == 3) and bv >= 0.70 and bv - r0 >= 0.50 and bv - sec >= 0.30):
                        cand, cr0, crb = bo, r0, bv
            if cand == 0 and si[j, 6] >= 100 and si[j, 7] >= 2 and math.isfinite(sf[j, 2]) and sf[j, 2] < 0.25:
                r0 = sf[j, 2]
                r24[0], r24[1], r24[2], r24[3] = r0, _op_corr(j, 1, sf), _op_corr(j, 2, sf), _op_corr(j, 3, sf)
                if sf[j, 5] / max(1, si[j, 6]) >= 0.45:
                    bo, bv, sec = _top2(r24, 1, 4)
                    if (bo == 2 and r0 < -0.25 and bv >= 0.60 and bv - r0 >= 0.50 and bv - sec >= 0.25) or ((bo == 1 or bo == 3) and bv >= 0.70 and bv - r0 >= 0.50 and bv - sec >= 0.30):
                        cand, cr0, crb = bo, r0, bv
                if cand == 0:
                    for op in range(4, 24):
                        r24[op] = _op_corr(j, op, sf)
                    bo, bv, sec = _top2(r24, 0, 24)
                    if bo >= 4 and r0 < -0.25 and bv >= 0.70 and bv - r0 >= 0.55 and bv - sec >= 0.25:
                        cand, cr0, crb = bo, r0, bv
        if cand == 0 and not ((si[j, 6] >= 50 and math.isfinite(sf[j, 2]) and sf[j, 2] >= 0.25) or (si[j, 9] >= 50 and _rz_corr(j, 0, sf) >= 0.25)):
            votes, sr0, srb = np.zeros(4, dtype=np.int64), np.zeros(4), np.zeros(4)
            for pi in range(4):
                p = int(PEER_NEIGHBORS[j, pi])
                if p < 0 or si[p, 3] == 0 or (si[p, 6] >= 50 and math.isfinite(sf[p, 2]) and sf[p, 2] < 0.25) or p1c[j, pi] < 100 or p1f[j, pi, 0] <= 1e-12:
                    continue
                for k in range(4):
                    rk = p1f[j, pi, 1 + k] / math.sqrt(max(1e-12, p1f[j, pi, 5 + k] * p1f[j, pi, 0]))
                    r24[k] = clamp(rk, -1.0, 1.0) if math.isfinite(rk) else 0.0
                if r24[0] >= 0.05:
                    continue
                bo, bv, sec = _top2(r24, 1, 4)
                rms0, rmsb = math.sqrt(p1f[j, pi, 9] / p1c[j, pi]), math.sqrt(p1f[j, pi, 9 + bo] / p1c[j, pi])
                if bv >= 0.72 and bv - r24[0] >= 0.65 and bv - sec >= 0.30 and ((1.0 - rmsb / rms0) if rms0 > 1e-6 else 0.0) >= 0.40:
                    votes[bo] += 1
                    sr0[bo] += r24[0]
                    srb[bo] += bv
            wo = int(np.argmax(votes[1:4])) + 1
            if votes[wo] > 1:
                cand, cr0, crb = wo, sr0[wo] / votes[wo], srb[wo] / votes[wo]
        if cand > 0:
            ps[n_peel], pc[n_peel], pr0[n_peel], prb[n_peel] = j, cand, cr0, crb
            n_peel += 1
    # Stable insertion sort by pr0 ascending (preserves slot index order on ties)
    for i in range(1, n_peel):
        ks, kc, kr0, krb, m = ps[i], pc[i], pr0[i], prb[i], i - 1
        while m >= 0 and pr0[m] > kr0:
            ps[m + 1], pc[m + 1], pr0[m + 1], prb[m + 1] = ps[m], pc[m], pr0[m], prb[m]
            m -= 1
        ps[m + 1], pc[m + 1], pr0[m + 1], prb[m + 1] = ks, kc, kr0, krb
    for i in range(n_peel):
        j = ps[i]
        si[j, 2], si[j, 1], si[j, 3], sf[j, 3] = STAGE_QUARANTINED, pc[i], 0, prb[i]
        changed |= 1 << j
    if n_peel > 0:
        cur_s2 = int(gi[AP_I64_ACTIVE_S2_SLOT])
        _sync_s2(gi, gf, si, sf, s2f, pol_op, stage, cur_s2 < 0 or si[cur_s2, 2] == STAGE_UNRESOLVABLE)
    elif gi[AP_I64_ACTIVE_S2_SLOT] < 0:
        sim_t = gf[AP_F64_SIM_TIME_S]
        for j in range(9):
            if si[j, 2] == STAGE_UNRESOLVABLE and si[j, 1] > 0 and sim_t >= sf[j, SF_S2_RETRY_AFTER_S]:
                _sync_s2(gi, gf, si, sf, s2f, pol_op, stage, True)
                break
    if gi[AP_I64_ACTIVE_S2_SLOT] >= 0:
        s2, any_h = int(gi[AP_I64_ACTIVE_S2_SLOT]), False
        for pi in range(4):
            if PEER_NEIGHBORS[s2, pi] >= 0 and _healthy_peer(int(PEER_NEIGHBORS[s2, pi]), s2, awm, si, sf, p1c, p1f):
                any_h = True
                break
        b_pi, b_rc, b_r0, b_rms0, b_rmsc, max_c = -1, -2.0, 0.0, 0.0, 0.0, 0
        for pi in range(0 if any_h else 4, 4 if any_h else 5):
            cnt = int(gi[6 + pi])
            max_c = max(max_c, cnt)
            if cnt < 100:
                continue
            r0 = s2f[pi, 0] / math.sqrt(max(1e-12, s2f[pi, 1] * s2f[pi, 2]))
            rc = s2f[pi, 4] / math.sqrt(max(1e-12, s2f[pi, 5] * s2f[pi, 2]))
            if math.isfinite(rc) and math.isfinite(r0) and rc > b_rc:
                b_rc, b_r0, b_rms0, b_rmsc, b_pi = rc, r0, math.sqrt(s2f[pi, 3] / cnt), math.sqrt(s2f[pi, 6] / cnt), pi
        if b_pi >= 0 and b_rc >= 0.65 and b_rc - b_r0 >= 0.40 and ((1.0 - b_rmsc / b_rms0) if b_rms0 > 1e-6 else 0.0) >= 0.35:
            si[s2, 0], si[s2, 3], si[s2, 2] = si[s2, 1], 1, STAGE_CONFIRMED
            _sync_s2(gi, gf, si, sf, s2f, pol_op, stage, True)
            changed |= 1 << s2
        elif max_c >= 300:
            if b_pi >= 0 and b_r0 >= 0.55 and b_rms0 < b_rmsc:
                si[s2, 0] = si[s2, 1] = 0
                si[s2, 3], si[s2, 2] = 1, STAGE_MONITORING
                sf[s2, SF_S2_RETRY_AFTER_S] = 0.0
                _clear_s1(s2, si, sf, p1c, p1f)
                changed |= 1 << s2
            else:
                si[s2, 0], si[s2, 3], si[s2, 2] = 0, 0, STAGE_UNRESOLVABLE
                sf[s2, SF_S2_RETRY_AFTER_S] = gf[AP_F64_SIM_TIME_S] + STAGE2_REPROBE_COOLDOWN_S
            _sync_s2(gi, gf, si, sf, s2f, pol_op, stage, True)
    return changed


@njit(nogil=True, cache=True)
def _polarity_ingest_core(
    now_ns: int, ph3: np.ndarray, qh4: np.ndarray, hmd_fresh: bool,
    q_raw: np.ndarray, a_sens: np.ndarray, fresh_m: int, conn_m: int,
    q_wf: np.ndarray, has_qwf: bool, wf_m: int,
    gf: np.ndarray, gi: np.ndarray, hsvf: np.ndarray, ssvf: np.ndarray,
    si: np.ndarray, sf: np.ndarray, p1c: np.ndarray, p1f: np.ndarray, s2f: np.ndarray,
    pol_op: np.ndarray, stage: np.ndarray,
) -> int:
    if gi[0] != 0 and 0 <= (now_ns - gi[0]) < MIN_DT_NS:
        return 0
    dt = 0.02 if gi[0] == 0 else (now_ns - gi[0]) * 1e-9
    gi[0] = now_ns
    if (not math.isfinite(dt)) or dt <= 0.0 or dt > MAX_DT_S:
        gi[1] = gi[2] = gi[4] = 0
        gf[4] = gf[6] = SVF_WARMUP_S
        gf[5] = 0.0
        hsvf[6] = 0.0
        si[:, 4:6] = 0
        sf[:, 0:2] = SVF_WARMUP_S
        return 0
    gf[2] += dt
    a = WC * dt
    e, a2, eh = math.exp(-a), 0.5 * a * a, math.exp(-HP_WC * dt)
    a3, omeh, hmd_ok, inp = a2 * a / 3.0, 1.0 - eh, False, np.empty(21)
    if hmd_fresh and math.isfinite(ph3[0] + ph3[1] + ph3[2]) and _fin_q(qh4):
        rh = np.empty(9)
        qto_mat3_s(qh4[0], qh4[1], qh4[2], qh4[3], rh, 0)
        inp[0] = ph3[0] + gf[0] * rh[2] - gf[1] * rh[1]
        inp[1] = ph3[1] + gf[0] * rh[5] - gf[1] * rh[4]
        inp[2] = ph3[2] + gf[0] * rh[8] - gf[1] * rh[7]
        if gi[2] == 0:
            gf[8:12] = qh4
            gi[2] = 1
            gf[5] = 0.0
        else:
            den = math.sqrt(float(np.dot(qh4, qh4)) * float(np.dot(gf[8:12], gf[8:12])))
            ang = 0.0 if ((not math.isfinite(den)) or den < 1e-12) else 2.0 * math.acos(clamp(abs(float(np.dot(qh4, gf[8:12]))) / den, 0.0, 1.0)) * RAD_TO_DEG
            gf[8:12] = qh4
            gf[5] += (dt / (0.04 + dt)) * (min(2000.0, (ang if math.isfinite(ang) else 0.0) / dt) - gf[5])
        seedh = gi[1] == 0
        _svf(hsvf, 0, inp, 0, 3, seedh, WC2, a, e, a2, a3, eh, omeh)
        if seedh:
            gi[1] = 1
            gf[4] = SVF_WARMUP_S
        else:
            gf[4] = max(0.0, gf[4] - dt)
            hmd_ok = gf[4] <= 0.0
    else:
        gi[1] = gi[2] = 0
        gf[4] = SVF_WARMUP_S
        gf[5] = 0.0
    ay_h, m_h = hsvf[6, 1], math.sqrt(float(np.dot(hsvf[6], hsvf[6])))
    h_calm, sw_m, sww_m, s2_act = (hmd_ok and gf[5] <= 180.0), 0, 0, (gi[3] >= 0)
    h_excy = h_calm and abs(ay_h) > 0.35
    for j in range(9):
        bit, ax, ay, az = 1 << j, a_sens[j, 0], a_sens[j, 1], a_sens[j, 2]
        if (conn_m & bit) == 0 or (fresh_m & bit) == 0 or (not _fin_q(q_raw[j])) or (not math.isfinite(ax + ay + az)) or (ax * ax + ay * ay + az * az) > 1600.0:
            si[j, 4:6] = 0
            sf[j, 0:2] = SVF_WARMUP_S
            continue
        qw, qx, qy, qz = q_raw[j, 0], q_raw[j, 1], q_raw[j, 2], q_raw[j, 3]
        qi = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        qw, qx, qy, qz = qw * qi, qx * qi, qy * qi, qz * qi
        gx, gy, gz = 2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)
        inp[0], inp[1], inp[2] = gx * ax, gx * ay, gx * az
        inp[3], inp[4], inp[5] = gy * ax, gy * ay, gy * az
        inp[6], inp[7], inp[8] = gz * ax, gz * ay, gz * az
        inp[9], inp[10], inp[11] = ax, ay, az
        want_w = (wf_m & bit) != 0 and ((not has_qwf) or _fin_q(q_wf[j])) and (s2_act or has_qwf)
        if want_w:
            lx, ly, lz = apply_o24_vec3(int(si[j, 0]), ax, ay, az)
            awf = has_qwf and _fin_q(q_wf[j])
            for c0, vx, vy, vz in ((12, lx, ly, 0.0), (15, -ly, lx, 0.0), (18, 0.0, 0.0, lz)):
                rx, ry, rz = qrot_s(qw, qx, qy, qz, vx, vy, vz)
                inp[c0], inp[c0 + 1], inp[c0 + 2] = qrot_s(q_wf[j, 0], q_wf[j, 1], q_wf[j, 2], q_wf[j, 3], rx, ry, rz) if awf else (rx, ry, rz)
        seed0 = si[j, 4] == 0
        _svf(ssvf[j], 0, inp, 0, 12, seed0, 0.0, a, e, a2, a3, eh, omeh)
        if seed0:
            si[j, 4] = 1
            sf[j, 0] = SVF_WARMUP_S
        if want_w:
            seedw = seed0 or si[j, 5] == 0
            _svf(ssvf[j], 0, inp, 12, 21, seedw, 0.0, a, e, a2, a3, eh, omeh)
            if seedw:
                si[j, 5] = 1
                sf[j, 1] = SVF_WARMUP_S
            else:
                sf[j, 1] = max(0.0, sf[j, 1] - dt)
                sww_m |= bit if sf[j, 1] <= 0.0 else 0
        else:
            si[j, 5] = 0
            sf[j, 1] = SVF_WARMUP_S
        if seed0 or sf[j, 0] > 0.0:
            sf[j, 0] = sf[j, 0] if seed0 else max(0.0, sf[j, 0] - dt)
            continue
        sw_m |= bit
        bp = ssvf[j, 6]
        if h_calm and (si[j, 2] == STAGE_MONITORING or si[j, 2] == STAGE_CONFIRMED):
            ms = math.sqrt(bp[9] * bp[9] + bp[10] * bp[10] + bp[11] * bp[11])
            if m_h > 0.20 or ms > 0.20:
                si[j, 12] += 1
                sf[j, 9] += m_h
                sf[j, 10] += ms
                sf[j, 11] += m_h * m_h
                sf[j, 12] += ms * ms
                sf[j, 13] += m_h * ms
            if h_excy:
                gxy = math.hypot(gx, gy)
                si[j, 6] += 1
                sf[j, 4] += ay_h * ay_h
                sf[j, 5] += gxy
                u = 23
                for p in range(9):
                    sf[j, 14 + p] += ay_h * bp[p]
                    for q in range(p, 9):
                        sf[j, u] += bp[p] * bp[q]
                        u += 1
                if si[j, 7] == 0 or (gf[2] - sf[j, 6]) >= 2.0:
                    si[j, 8] += 1
                    if si[j, 8] >= 35:
                        si[j, 7] += 1
                        sf[j, 6] = gf[2]
                        si[j, 8] = 0
                if gxy >= 0.70:
                    b0, b1, b2 = bp[0] + bp[4], -bp[1] + bp[3], bp[8]
                    si[j, 9] += 1
                    sf[j, 7] += ay_h * ay_h
                    sf[j, 68] += ay_h * b0
                    sf[j, 69] += ay_h * b1
                    sf[j, 70] += ay_h * b2
                    sf[j, 71] += b0 * b0
                    sf[j, 72] += b0 * b1
                    sf[j, 73] += b0 * b2
                    sf[j, 74] += b1 * b1
                    sf[j, 75] += b1 * b2
                    sf[j, 76] += b2 * b2
                    if si[j, 10] == 0 or (gf[2] - sf[j, 8]) >= 2.0:
                        si[j, 11] += 1
                        if si[j, 11] >= 35:
                            si[j, 10] += 1
                            sf[j, 8] = gf[2]
                            si[j, 11] = 0
    if h_calm and has_qwf and sww_m != 0:
        a4, n4 = np.empty((4, 3)), np.empty(4)
        for j in range(9):
            if (si[j, 2] != STAGE_MONITORING and si[j, 2] != STAGE_CONFIRMED) or (sww_m & (1 << j)) == 0:
                continue
            u0, u9, uz = ssvf[j, 6, 12:15], ssvf[j, 6, 15:18], ssvf[j, 6, 18:21]
            a4[0], a4[1], a4[2], a4[3] = u0 + uz, u9 + uz, -u0 + uz, -u9 + uz
            for k in range(4):
                n4[k] = float(np.dot(a4[k], a4[k]))
            if n4[0] < 0.2025:
                continue
            n0 = math.sqrt(n4[0])
            for pi in range(4):
                p = int(PEER_NEIGHBORS[j, pi])
                if p < 0 or (sww_m & (1 << p)) == 0 or si[p, 3] == 0:
                    continue
                pv = ssvf[p, 6, 12:15] + ssvf[p, 6, 18:21]
                nps = float(np.dot(pv, pv))
                if nps < 0.2025 or not (0.40 <= n0 / math.sqrt(nps) <= 2.50):
                    continue
                p1c[j, pi] += 1
                p1f[j, pi, 0] += nps
                for k in range(4):
                    d = a4[k] - pv
                    p1f[j, pi, 1 + k] += float(np.dot(a4[k], pv))
                    p1f[j, pi, 5 + k] += n4[k]
                    p1f[j, pi, 9 + k] += float(np.dot(d, d))
    awm, s2 = (sw_m & sww_m & wf_m), int(gi[3])
    if s2 >= 0:
        if ((sw_m & sww_m) & (1 << s2)) == 0 or (wf_m & (1 << s2)) == 0 or (has_qwf and not _fin_q(q_wf[s2])):
            gi[4] = 0
            gf[6] = SVF_WARMUP_S
        else:
            rx, ry, rz = qrot_s(q_raw[s2, 0], q_raw[s2, 1], q_raw[s2, 2], q_raw[s2, 3], *apply_o24_vec3(int(si[s2, 1]), a_sens[s2, 0], a_sens[s2, 1], a_sens[s2, 2]))
            inp[0], inp[1], inp[2] = qrot_s(q_wf[s2, 0], q_wf[s2, 1], q_wf[s2, 2], q_wf[s2, 3], rx, ry, rz) if has_qwf else (rx, ry, rz)
            seed2 = gi[4] == 0
            _svf(hsvf, 7, inp, 0, 3, seed2, 0.0, a, e, a2, a3, eh, omeh)
            if seed2:
                gi[4] = 1
                gf[6] = SVF_WARMUP_S
            elif gf[6] > 0.0:
                gf[6] = max(0.0, gf[6] - dt)
            elif h_calm:
                j0, jc = ssvf[s2, 6, 12:15] + ssvf[s2, 6, 18:21], hsvf[13]
                nj0, njc = float(np.dot(j0, j0)), float(np.dot(jc, jc))
                nj = nj0 if nj0 >= njc else njc
                for pi in range(5):
                    if pi < 4:
                        p = int(PEER_NEIGHBORS[s2, pi])
                        if p < 0 or not _healthy_peer(p, s2, awm, si, sf, p1c, p1f):
                            continue
                        pv = ssvf[p, 6, 12:15] + ssvf[p, 6, 18:21]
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
                        pv, nps = hsvf[6], m_h * m_h
                        ratio = math.sqrt(nj / nps)
                        if ratio < STAGE2_RATIO_MIN or ratio > STAGE2_RATIO_MAX:
                            continue
                    d0, dc = j0 - pv, jc - pv
                    gi[6 + pi] += 1
                    s2f[pi, 0] += float(np.dot(j0, pv))
                    s2f[pi, 1] += nj0
                    s2f[pi, 2] += nps
                    s2f[pi, 3] += float(np.dot(d0, d0))
                    s2f[pi, 4] += float(np.dot(jc, pv))
                    s2f[pi, 5] += njc
                    s2f[pi, 6] += float(np.dot(dc, dc))
    if (gf[2] - gf[3]) >= 1.0:
        gf[3] = gf[2]
        return _eval_gates(awm, gf, gi, si, sf, p1c, p1f, s2f, pol_op, stage)
    return 0


@njit(nogil=True, cache=True)
def accel_polarity_step_njit(
    ap: AccelPolarityState,
    now_ns: int,
    ph3: np.ndarray,
    qh4: np.ndarray,
    hmd_fresh: bool,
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
    return _polarity_ingest_core(
        now_ns, ph3, qh4, hmd_fresh, q_raw, a_sens, fresh_m, conn_m,
        q_wf, has_qwf, wf_m,
        ap.f64, ap.i64, ap.hsvf, ap.ssvf, ap.si, ap.sf, ap.p1c, ap.p1f, ap.s2f,
        ap.pol_op, ap.stage,
    )


@njit(nogil=True, cache=True)
def polarity_ingest_njit(
    now_ns: int, ph3: np.ndarray, qh4: np.ndarray, hmd_fresh: bool,
    q_raw: np.ndarray, a_sens: np.ndarray, fresh_m: int, conn_m: int,
    q_wf: np.ndarray, has_qwf: bool, wf_m: int,
    gf: np.ndarray, gi: np.ndarray, hsvf: np.ndarray, ssvf: np.ndarray,
    si: np.ndarray, sf: np.ndarray, p1c: np.ndarray, p1f: np.ndarray, s2f: np.ndarray,
) -> int:
    pol_tmp = np.zeros(9, dtype=np.int8)
    stg_tmp = np.zeros(9, dtype=np.int8)
    return _polarity_ingest_core(
        now_ns, ph3, qh4, hmd_fresh, q_raw, a_sens, fresh_m, conn_m,
        q_wf, has_qwf, wf_m,
        gf, gi, hsvf, ssvf, si, sf, p1c, p1f, s2f,
        pol_tmp, stg_tmp,
    )


@njit(nogil=True, cache=True)
def accel_polarity_pause_njit(ap: AccelPolarityState) -> None:
    ap.i64[AP_I64_LAST_NS] = 0
    ap.i64[AP_I64_HMD_SVF_INIT] = 0
    ap.i64[AP_I64_HMD_Q_INIT] = 0
    ap.i64[AP_I64_S2_SVF_INIT] = 0
    ap.f64[AP_F64_HMD_WARMUP_S] = SVF_WARMUP_S
    ap.f64[AP_F64_S2_WARMUP_S] = SVF_WARMUP_S
    ap.f64[AP_F64_HMD_ANG_DPS] = 0.0
    ap.hsvf[6, 0] = 0.0
    ap.hsvf[6, 1] = 0.0
    ap.hsvf[6, 2] = 0.0
    ap.si[:, 4:6] = 0
    ap.sf[:, 0:2] = SVF_WARMUP_S


@njit(nogil=True, cache=True)
def accel_polarity_full_reset_njit(ap: AccelPolarityState) -> None:
    accel_polarity_pause_njit(ap)
    for j in range(9):
        if ap.si[j, 2] == STAGE_UNRESOLVABLE:
            ap.sf[j, SF_S2_RETRY_AFTER_S] = ap.f64[AP_F64_SIM_TIME_S]
    if ap.i64[AP_I64_ACTIVE_S2_SLOT] >= 0:
        ap.i64[AP_I64_S2_SVF_INIT] = 0
        ap.f64[AP_F64_S2_WARMUP_S] = SVF_WARMUP_S
        ap.i64[6:11] = 0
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
    ap.si[:, 3] = 1
    ap.sf[:] = 0.0
    ap.sf[:, 2:4] = math.nan
    ap.sf[:, 6] = -1e9
    ap.sf[:, 8] = -1e9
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
def accel_polarity_rebind_slot_njit(ap: AccelPolarityState, j: int, is_none: bool, p_chg: bool, tr_op: int, tr_trusted: bool) -> int:
    _clear_s1(j, ap.si, ap.sf, ap.p1c, ap.p1f)
    ap.si[j, 4] = 0
    ap.si[j, 5] = 0
    ap.sf[j, 0] = SVF_WARMUP_S
    ap.sf[j, 1] = SVF_WARMUP_S
    ap.sf[j, 2] = math.nan
    ap.sf[j, 3] = math.nan
    ap.sf[j, SF_S2_RETRY_AFTER_S] = 0.0
    sync_bit = 0
    if p_chg and (not is_none):
        ap.si[j, 0] = 0
        ap.si[j, 1] = 0
        ap.si[j, 2] = 0
        ap.si[j, 3] = 1
        sync_bit = 1 << j
    elif is_none:
        ap.si[j, 0] = 0
        ap.si[j, 1] = 0
        ap.si[j, 2] = 0
        ap.si[j, 3] = 1
    else:
        op = 0 if tr_op < 0 else (O24_COUNT - 1 if tr_op >= O24_COUNT else tr_op)
        if op == 0 and (not tr_trusted):
            ap.si[j, 0] = 0
            ap.si[j, 1] = 0
            ap.si[j, 2] = 0
            ap.si[j, 3] = 1
            sync_bit = 1 << j
        else:
            ap.si[j, 0] = op
            ap.si[j, 1] = op
            ap.si[j, 3] = 1 if tr_trusted else 0
            ap.si[j, 2] = STAGE_CONFIRMED if op != 0 else STAGE_MONITORING
    _sync_s2(ap.i64, ap.f64, ap.si, ap.sf, ap.s2f, ap.pol_op, ap.stage, ap.i64[AP_I64_ACTIVE_S2_SLOT] == j)
    return sync_bit


class TrackerAccelPolarityMonitor:
    """Thin facade owning AccelPolarityState and delegating hot ticks to accel_polarity_step_njit."""

    __slots__ = ("state", "_bound")
    NUM_SLOTS = NUM_IMUS
    STAGE_MONITORING = STAGE_MONITORING
    STAGE_QUARANTINED = STAGE_QUARANTINED
    STAGE_CONFIRMED = STAGE_CONFIRMED
    STAGE_UNRESOLVABLE = STAGE_UNRESOLVABLE

    def __init__(self, enabled: bool = True) -> None:
        self.state: AccelPolarityState = make_accel_polarity_state(enabled=enabled)
        self._bound: list[Optional[Tracker]] = [None] * 9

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

    def get_resolved_op(self, s: int) -> int:
        return int(self.state.pol_op[s]) if 0 <= s < 9 else 0

    def is_slot_trusted(self, s: int) -> bool:
        return bool(self.state.si[s, 3]) if 0 <= s < 9 else True

    def get_stage(self, s: int) -> int:
        return int(self.state.stage[s]) if 0 <= s < 9 else STAGE_MONITORING

    def get_candidate_op(self, s: int) -> int:
        return int(self.state.si[s, 1]) if 0 <= s < 9 else 0

    def get_last_identity_corr(self, s: int) -> float:
        return float(self.state.sf[s, 2]) if 0 <= s < 9 else math.nan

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
                    j, SLOT_LABELS[j], int(ap.stage[j]), bool(ap.si[j, 3]),
                    int(ap.pol_op[j]), o24_label(int(ap.pol_op[j])),
                    int(ap.si[j, 1]), o24_label(int(ap.si[j, 1])),
                    float(ap.sf[j, 2]), float(ap.sf[j, 3]),
                )
                for j in range(9)
            ),
        )

    def on_pause_tracking(self) -> None:
        accel_polarity_pause_njit(self.state)

    on_unpause_tracking = on_pause_tracking

    def set_paused_for_tracking(self, paused: bool) -> None:
        if paused:
            accel_polarity_pause_njit(self.state)

    def on_full_reset(self) -> None:
        accel_polarity_full_reset_njit(self.state)

    on_yaw_reset = on_recenter_shift = on_full_reset

    def on_mounting_reset(self, yaw_reset_included: bool = False) -> None:
        accel_polarity_full_reset_njit(self.state)

    def reset(self) -> None:
        self._bound[:] = [None] * 9
        accel_polarity_reset_njit(self.state)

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
        qwf = ap.live_qwf if q_world_fix9x4 is None else np.ascontiguousarray(q_world_fix9x4, dtype=np.float64).reshape(9, 4)
        return int(accel_polarity_step_njit(
            ap,
            int(now_ns),
            np.asarray(p_hmd3, dtype=np.float64).ravel(),
            np.asarray(q_hmd4, dtype=np.float64).ravel(),
            bool(hmd_fresh),
            np.ascontiguousarray(q_raw9x4, dtype=np.float64).reshape(9, 4),
            np.ascontiguousarray(a_sens9x3, dtype=np.float64).reshape(9, 3),
            int(fresh_mask),
            int(conn_mask),
            qwf,
            q_world_fix9x4 is not None,
            int(conn_mask if world_fix_mask is None else world_fix_mask),
        ))

    def update_from_skeleton(self, skeleton: HumanSkeleton, now_ns: Optional[int] = None) -> int:
        ap = self.state
        if ap.u8[AP_U8_ENABLED] == 0 or skeleton.pause_tracking:
            return 0
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        last_ns = int(ap.i64[AP_I64_LAST_NS])
        if last_ns != 0 and 0 <= (t_ns - last_ns) < MIN_DT_NS:
            return 0
        accel_polarity_set_head_neck_njit(ap, float(skeleton.offsets[0]), float(skeleton.offsets[1]))
        pt = skeleton.pos_trackers
        _l = lambda t: t if (t is not None and t.send_data and is_physical_imu_with_accel(t)) else None
        hi, wa, ch, uch = _l(pt[6]), _l(pt[5]), _l(pt[4]), _l(pt[3])
        live = (hi or wa, wa if hi is not None else None, ch or uch, _l(pt[7]), _l(pt[8]), _l(pt[9]), _l(pt[10]), _l(pt[15]), _l(pt[16]))
        ph3, qh4, qr, as_, qwf = ap.live_ph3, ap.live_qh4, ap.live_qr, ap.live_acc, ap.live_qwf
        sync_m = conn_m = fresh_m = wf_m = 0
        for j, tr in enumerate(live):
            pv = getattr(getattr(tr, "device", None), "protocolVersion", -1) if tr is not None else -1
            pv = pv if (isinstance(pv, int) and not isinstance(pv, bool)) else -1
            prev_pv = int(ap.bound_proto[j])
            rebind = tr is not self._bound[j]
            p_chg = (tr is self._bound[j]) and (tr is not None) and pv > 0 and prev_pv > 0 and prev_pv != pv
            if rebind or p_chg:
                self._bound[j] = tr
                ap.bound_proto[j] = pv
                if p_chg and tr is not None:
                    tr.reset_accel_polarity()
                op = int(tr.accel_polarity_op) if tr is not None else 0
                ok = bool(tr.accel_polarity_trusted) if tr is not None else True
                sb = int(accel_polarity_rebind_slot_njit(ap, j, tr is None, p_chg, op, ok))
                if sb != 0:
                    sync_m |= sb
                    if (not p_chg) and tr is not None and op == 0 and (not ok):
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
        hd, hmd_fresh = skeleton.head_tracker, False
        if hd is not None and hd.send_data and hd.has_pos and hd.has_rot and (hd.last_data_tick_ns <= 0 or max(0.0, (t_ns - hd.last_data_tick_ns) * 1e-6) <= hd.hard_packet_age_ms()):
            hd.get_adjusted_rot(qh4)
            if math.isfinite(float(hd.pos[0] + hd.pos[1] + hd.pos[2])) and _fin_q(qh4):
                ph3[:] = hd.pos
                hmd_fresh = True
        tot = sync_m | int(accel_polarity_step_njit(ap, t_ns, ph3, qh4, hmd_fresh, qr, as_, fresh_m, conn_m, qwf, True, wf_m))
        for j, tr in enumerate(live):
            if tr is not None and (tot & (1 << j)) != 0:
                tr.accel_polarity_op = int(ap.pol_op[j])
                tr.accel_polarity_trusted = bool(ap.si[j, 3])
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
    "AP_I64_HMD_Q_INIT",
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
    "accel_polarity_set_head_neck_njit",
    "accel_polarity_step_njit",
    "apply_o24_vec3",
    "is_physical_imu_with_accel",
    "is_tracker_live",
    "make_accel_polarity_state",
    "o24_label",
    "polarity_ingest_njit",
]
