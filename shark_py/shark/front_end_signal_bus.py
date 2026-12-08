"""Shared 200 Hz strictly pre-heading front-end signal bus (Batch 2 B2.2 + B2.4 partial).

Pure leaf module (imports ZERO seamed SHARK modules -> 0 import cycles, 0 @cfunc ABI leaks).
Computes once per 200 Hz tick (zero per-tick heap allocations):
  - Cervical neck pivot p_neck = p_hmd + head_shift * R_h[:,2] - neck_len * R_h[:,1]
  - 40 ms HMD angular-rate EMA w_hmd_ema_deg_s and hmd_turn_ok = (w_hmd_ema_deg_s <= 180 deg/s)
  - Exact 4-pole critically-damped 3.0 Hz SVF4 on HMD p_neck (ah_f[3])
  - Exact 4-pole critically-damped 3.0 Hz SVF4 on 9 pre-heading body slots (a_f[27], k_f[81])

Physics boundaries (STRICT):
  - HMD p_neck SVF4 and w_hmd_ema_deg_s step independently of body-slot staleness so a stale
    body tracker never starves TrackerAccelPolarityMonitor.
  - Strictly pre-heading (get_physics_rot + get_world_adjusted_accel):
    HighDisturbanceTrackerFilter (post-heading K9Svf4Bank + curRNk), OnlineMountingEstimator
    (50 Hz Butterworth TPT-SVF), and BackgroundReferenceEstimator (lazy arena p_nk) stay decoupled.
"""
from __future__ import annotations

import math
import time
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np
from numba import njit

from shark_py.slimevr.math_quat import RAD_TO_DEG as _RAD_TO_DEG, qangle_r_s, qto_mat3_s

NUM_SLOTS: int = 9
CHANNELS_PER_SLOT: int = 12
TOTAL_CHANNELS: int = NUM_SLOTS * CHANNELS_PER_SLOT

FC_HZ: float = 3.0
WC: float = 2.0 * math.pi * FC_HZ
WC2: float = WC * WC

MAX_DT_S: float = 0.25
MAX_AGE_MS: float = 50.0
STALE_RECOVERY_WARMUP_S: float = 0.25
MAX_W_HMD_DEG_S: float = 180.0
DENORMAL_FLUSH_THRESH: float = 1e-20

# f64 (16,) indices
FEB_F_HEAD_SHIFT: int = 0
FEB_F_NECK_LEN: int = 1
FEB_F_W_HMD_EMA: int = 2
FEB_F_HMD_STALE: int = 3
FEB_F_HMD_WARMUP: int = 4
FEB_F_HMD_MAX_AGE: int = 5
FEB_F_HMD_AGE: int = 6
FEB_F_RIG_STALE: int = 7
FEB_F_RIG_WARMUP: int = 8
FEB_F_LAST_DT: int = 9
FEB_F_LEN: int = 16

# i64 (16,) indices
FEB_I_LAST_NS: int = 0
FEB_I_HMD_INIT: int = 1
FEB_I_HAS_PREV_Q: int = 2
FEB_I_HMD_TURN_OK: int = 3
FEB_I_HMD_USABLE: int = 4
FEB_I_USABLE_MASK: int = 5
FEB_I_HMD_FRESH: int = 6
FEB_I_STEP_SEQ: int = 7
FEB_I_HAS_Q_HMD: int = 8
FEB_I_HAS_POS_HMD: int = 9
FEB_I_HMD_INVALID: int = 10
FEB_I_HAS_WAIST: int = 11
FEB_I_HAS_LA: int = 12
FEB_I_HAS_RA: int = 13
FEB_I_ANY_CORE_FRESH: int = 14
FEB_I_ANY_ACTIVE_CORE_STALE: int = 15
FEB_I_LEN: int = 16


class FrontEndBusState(NamedTuple):
    """Pre-allocated C-contiguous SoA state for FrontEndSignalBus (zero Python objects)."""
    f64: np.ndarray              # (16,) float64
    i64: np.ndarray              # (16,) int64
    r_hmd: np.ndarray            # (9,) float64
    p_hmd: np.ndarray            # (3,) float64
    p_neck: np.ndarray           # (3,) float64
    q_hmd: np.ndarray            # (4,) float64 [w, x, y, z]
    prev_hmd_q: np.ndarray       # (4,) float64 [w, x, y, z]
    ph_svf: np.ndarray           # (6, 3) float64 [x, x_prev, y1..y4]
    ah_f: np.ndarray             # (3,) float64
    svf: np.ndarray              # (6, 108) float64 [x, x_prev, y1..y4]
    a_f: np.ndarray              # (27,) float64
    k_f: np.ndarray              # (81,) float64
    r_adj_latest: np.ndarray     # (81,) float64
    slot_age_ms: np.ndarray      # (9,) float64
    slot_max_age_ms: np.ndarray  # (9,) float64
    slot_stale_hold: np.ndarray  # (9,) float64
    slot_warmup_rem: np.ndarray  # (9,) float64
    slot_init: np.ndarray        # (9,) bool_
    slot_fresh: np.ndarray       # (9,) bool_
    slot_usable: np.ndarray      # (9,) bool_
    slot_excl: np.ndarray        # (9,) bool_


@njit(nogil=True, cache=True)
def _ftz(v: float) -> float:
    return 0.0 if abs(v) < DENORMAL_FLUSH_THRESH else v


@njit(nogil=True, cache=True)
def rate_adaptive_hard_age_ms(dt_s: float) -> float:
    if (not math.isfinite(dt_s)) or dt_s <= 0.0 or dt_s > MAX_DT_S:
        return MAX_AGE_MS
    v = 3.0 * (dt_s * 1000.0) + 20.0
    if v < MAX_AGE_MS:
        return MAX_AGE_MS
    return 120.0 if v > 120.0 else v


@njit(nogil=True, cache=True)
def step_svf4_channel_range_njit(svf: np.ndarray, i0: int, i1: int, a: float, e: float) -> None:
    """Exact 4-pole critically-damped SVF4 step over channels [i0, i1) with FTZ."""
    a2 = 0.5 * a * a
    a3 = a2 * a / 3.0
    for i in range(i0, i1):
        xn = svf[0, i]
        u = 0.5 * (svf[1, i] + xn)
        svf[1, i] = xn
        e1 = svf[2, i] - u
        e2 = svf[3, i] - u
        e3 = svf[4, i] - u
        e4 = svf[5, i] - u
        svf[2, i] = _ftz(u + e * e1)
        svf[3, i] = _ftz(u + e * (e2 + a * e1))
        svf[4, i] = _ftz(u + e * (e3 + a * e2 + a2 * e1))
        svf[5, i] = _ftz(u + e * (e4 + a * e3 + a2 * e2 + a3 * e1))


@njit(nogil=True, cache=True)
def compute_hmd_neck_pivot_njit(
    has_q: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    ph: np.ndarray,
    head_shift: float,
    neck_len: float,
    r_hmd: np.ndarray,
    p_neck: np.ndarray,
) -> None:
    """Compute r_hmd (9,) and cervical neck pivot p_neck = p_hmd + head_shift * R[:,2] - neck_len * R[:,1]."""
    if has_q:
        qto_mat3_s(qw, qx, qy, qz, r_hmd, 0)
        p_neck[0] = ph[0] + head_shift * r_hmd[2] - neck_len * r_hmd[1]
        p_neck[1] = ph[1] + head_shift * r_hmd[5] - neck_len * r_hmd[4]
        p_neck[2] = ph[2] + head_shift * r_hmd[8] - neck_len * r_hmd[7]
    else:
        for i in range(9):
            r_hmd[i] = 1.0 if (i == 0 or i == 4 or i == 8) else 0.0
        p_neck[0] = ph[0]
        p_neck[1] = ph[1]
        p_neck[2] = ph[2]


@njit(nogil=True, cache=True)
def front_end_bus_set_head_neck_njit(bus: FrontEndBusState, head_shift: float, neck_len: float) -> None:
    if math.isfinite(head_shift) and 0.0 <= head_shift <= 0.25:
        bus.f64[FEB_F_HEAD_SHIFT] = head_shift
    if math.isfinite(neck_len) and 0.0 <= neck_len <= 0.25:
        bus.f64[FEB_F_NECK_LEN] = neck_len


@njit(nogil=True, cache=True)
def front_end_bus_reset_continuity_njit(bus: FrontEndBusState) -> None:
    hs = bus.f64[FEB_F_HEAD_SHIFT]
    nl = bus.f64[FEB_F_NECK_LEN]
    hw = bus.i64[FEB_I_HAS_WAIST]
    hla = bus.i64[FEB_I_HAS_LA]
    hra = bus.i64[FEB_I_HAS_RA]
    bus.f64[:] = 0.0
    bus.f64[FEB_F_HEAD_SHIFT] = hs
    bus.f64[FEB_F_NECK_LEN] = nl
    bus.f64[FEB_F_HMD_MAX_AGE] = MAX_AGE_MS
    bus.i64[:] = 0
    bus.i64[FEB_I_HAS_WAIST] = hw
    bus.i64[FEB_I_HAS_LA] = hla
    bus.i64[FEB_I_HAS_RA] = hra
    for i in range(9):
        bus.r_hmd[i] = 1.0 if (i == 0 or i == 4 or i == 8) else 0.0
    bus.p_hmd[:] = 0.0
    bus.p_neck[:] = 0.0
    bus.q_hmd[0] = 1.0; bus.q_hmd[1] = 0.0; bus.q_hmd[2] = 0.0; bus.q_hmd[3] = 0.0
    bus.prev_hmd_q[0] = 1.0; bus.prev_hmd_q[1] = 0.0; bus.prev_hmd_q[2] = 0.0; bus.prev_hmd_q[3] = 0.0
    bus.ph_svf[:, :] = 0.0
    bus.ah_f[:] = 0.0
    bus.svf[:, :] = 0.0
    bus.a_f[:] = 0.0
    bus.k_f[:] = 0.0
    bus.r_adj_latest[:] = 0.0
    bus.slot_age_ms[:] = 0.0
    bus.slot_max_age_ms[:] = MAX_AGE_MS
    bus.slot_stale_hold[:] = 0.0
    bus.slot_warmup_rem[:] = 0.0
    bus.slot_init[:] = False
    bus.slot_fresh[:] = False
    bus.slot_usable[:] = False
    bus.slot_excl[:] = False


@njit(nogil=True, cache=True)
def front_end_bus_reset_njit(bus: FrontEndBusState) -> None:
    bus.f64[FEB_F_HEAD_SHIFT] = 0.10
    bus.f64[FEB_F_NECK_LEN] = 0.10
    bus.i64[FEB_I_HAS_WAIST] = 1
    bus.i64[FEB_I_HAS_LA] = 0
    bus.i64[FEB_I_HAS_RA] = 0
    front_end_bus_reset_continuity_njit(bus)


@njit(nogil=True, cache=True)
def front_end_bus_reset_slot_njit(bus: FrontEndBusState, slot: int) -> None:
    """Reset SVF4 continuity and outputs for a single body slot (1-to-1 with FrontEndSignalBus.kt)."""
    if slot < 0 or slot >= NUM_SLOTS:
        return
    base = slot * CHANNELS_PER_SLOT
    for r in range(6):
        for c in range(CHANNELS_PER_SLOT):
            bus.svf[r, base + c] = 0.0
    ao = slot * 3
    bus.a_f[ao] = 0.0
    bus.a_f[ao + 1] = 0.0
    bus.a_f[ao + 2] = 0.0
    ko = slot * 9
    for m in range(9):
        bus.k_f[ko + m] = 0.0
    bus.slot_init[slot] = False
    bus.slot_stale_hold[slot] = 0.0
    bus.slot_warmup_rem[slot] = STALE_RECOVERY_WARMUP_S
    bus.slot_usable[slot] = False
    bus.i64[FEB_I_USABLE_MASK] = int(bus.i64[FEB_I_USABLE_MASK]) & (~(1 << slot))


@njit(nogil=True, cache=True)
def front_end_bus_step_hmd_njit(
    bus: FrontEndBusState,
    dt_s: float,
    phx: float,
    phy: float,
    phz: float,
    has_q_in: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hmd_fresh_in: bool,
    hmd_age_ms_in: float,
) -> bool:
    """Step ONLY HMD cervical p_neck, 40 ms omega EMA, and 3.0 Hz Crit4 SVF4.

    Runs independently of body-slot staleness so stale body slots never starve PolarityMonitor.
    """
    f64 = bus.f64
    i64 = bus.i64
    f64[FEB_F_HMD_AGE] = hmd_age_ms_in
    p_valid = math.isfinite(phx) and math.isfinite(phy) and math.isfinite(phz)
    if has_q_in:
        qn2 = qw * qw + qx * qx + qy * qy + qz * qz
        q_valid = (
            math.isfinite(qw)
            and math.isfinite(qx)
            and math.isfinite(qy)
            and math.isfinite(qz)
            and math.isfinite(qn2)
            and qn2 > 1e-24
        )
    else:
        q_valid = True
    fresh_ok = hmd_fresh_in and p_valid and q_valid and math.isfinite(dt_s) and dt_s >= 0.0
    i64[FEB_I_HMD_FRESH] = 1 if fresh_ok else 0
    has_q = has_q_in and q_valid
    i64[FEB_I_HAS_Q_HMD] = 1 if has_q else 0

    if not fresh_ok:
        if i64[FEB_I_HMD_INIT] != 0 and math.isfinite(dt_s) and dt_s > 0.0:
            f64[FEB_F_HMD_STALE] = min(MAX_DT_S + 1.0, f64[FEB_F_HMD_STALE] + dt_s)
        if f64[FEB_F_HMD_STALE] > MAX_DT_S or (not math.isfinite(dt_s)) or dt_s < 0.0:
            i64[FEB_I_HMD_INIT] = 0
            i64[FEB_I_HAS_PREV_Q] = 0
            f64[FEB_F_W_HMD_EMA] = 0.0
            f64[FEB_F_HMD_WARMUP] = STALE_RECOVERY_WARMUP_S
        i64[FEB_I_HMD_USABLE] = 0
        i64[FEB_I_HMD_TURN_OK] = 0
        bus.ah_f[0] = 0.0; bus.ah_f[1] = 0.0; bus.ah_f[2] = 0.0
        return False

    bus.p_hmd[0] = phx
    bus.p_hmd[1] = phy
    bus.p_hmd[2] = phz
    if has_q:
        bus.q_hmd[0] = qw
        bus.q_hmd[1] = qx
        bus.q_hmd[2] = qy
        bus.q_hmd[3] = qz
    compute_hmd_neck_pivot_njit(
        has_q, qw, qx, qy, qz, bus.p_hmd,
        f64[FEB_F_HEAD_SHIFT], f64[FEB_F_NECK_LEN],
        bus.r_hmd, bus.p_neck,
    )
    bus.ph_svf[0, 0] = bus.p_neck[0]
    bus.ph_svf[0, 1] = bus.p_neck[1]
    bus.ph_svf[0, 2] = bus.p_neck[2]

    hold_dt = f64[FEB_F_HMD_STALE]
    f64[FEB_F_HMD_STALE] = 0.0
    hmd_dt = (dt_s + hold_dt) if hold_dt > 0.0 else dt_s
    need_seed = (i64[FEB_I_HMD_INIT] == 0) or (hmd_dt <= 0.0) or (hmd_dt > MAX_DT_S)

    if has_q:
        if need_seed or i64[FEB_I_HAS_PREV_Q] == 0:
            bus.prev_hmd_q[0] = qw
            bus.prev_hmd_q[1] = qx
            bus.prev_hmd_q[2] = qy
            bus.prev_hmd_q[3] = qz
            i64[FEB_I_HAS_PREV_Q] = 1
            f64[FEB_F_W_HMD_EMA] = 0.0
        elif hmd_dt > 1e-4:
            ang_deg = qangle_r_s(
                qw, qx, qy, qz,
                bus.prev_hmd_q[0], bus.prev_hmd_q[1], bus.prev_hmd_q[2], bus.prev_hmd_q[3],
            ) * _RAD_TO_DEG
            inst_deg_s = min(2000.0, ang_deg / hmd_dt)
            bus.prev_hmd_q[0] = qw
            bus.prev_hmd_q[1] = qx
            bus.prev_hmd_q[2] = qy
            bus.prev_hmd_q[3] = qz
            alpha = hmd_dt / (0.04 + hmd_dt)
            f64[FEB_F_W_HMD_EMA] = _ftz(f64[FEB_F_W_HMD_EMA] + alpha * (inst_deg_s - f64[FEB_F_W_HMD_EMA]))
        i64[FEB_I_HMD_TURN_OK] = 1 if f64[FEB_F_W_HMD_EMA] <= MAX_W_HMD_DEG_S else 0
    else:
        i64[FEB_I_HAS_PREV_Q] = 0
        f64[FEB_F_W_HMD_EMA] = 0.0
        i64[FEB_I_HMD_TURN_OK] = 1

    if need_seed:
        for i in range(3):
            v = bus.p_neck[i]
            bus.ph_svf[1, i] = v
            bus.ph_svf[2, i] = v
            bus.ph_svf[3, i] = v
            bus.ph_svf[4, i] = v
            bus.ph_svf[5, i] = v
            bus.ah_f[i] = 0.0
        i64[FEB_I_HMD_INIT] = 1
        f64[FEB_F_HMD_WARMUP] = STALE_RECOVERY_WARMUP_S
        i64[FEB_I_HMD_USABLE] = 0
        return False

    a = WC * hmd_dt
    e = math.exp(-a)
    step_svf4_channel_range_njit(bus.ph_svf, 0, 3, a, e)
    for i in range(3):
        bus.ah_f[i] = _ftz(WC2 * (bus.ph_svf[3, i] - 2.0 * bus.ph_svf[4, i] + bus.ph_svf[5, i]))
    if f64[FEB_F_HMD_WARMUP] > 0.0:
        f64[FEB_F_HMD_WARMUP] = max(0.0, f64[FEB_F_HMD_WARMUP] - dt_s)
    usable = f64[FEB_F_HMD_WARMUP] <= 0.0
    i64[FEB_I_HMD_USABLE] = 1 if usable else 0
    return usable


@njit(nogil=True, cache=True)
def front_end_bus_step_body_slots_njit(bus: FrontEndBusState, dt_s: float, inputs_prevalidated: bool) -> int:
    """Step 9 pre-heading body slots through exact 4-pole Crit4 3.0 Hz SVF4."""
    i64 = bus.i64
    svf = bus.svf
    af = bus.a_f
    kf = bus.k_f
    s_age = bus.slot_age_ms
    s_max = bus.slot_max_age_ms
    s_hold = bus.slot_stale_hold
    s_warm = bus.slot_warmup_rem
    s_init = bus.slot_init
    s_fresh = bus.slot_fresh
    s_usable = bus.slot_usable
    s_excl = bus.slot_excl

    hw = i64[FEB_I_HAS_WAIST] != 0
    hla = i64[FEB_I_HAS_LA] != 0
    hra = i64[FEB_I_HAS_RA] != 0

    core_fresh = False
    active_core_stale = False
    for t in range(NUM_SLOTS):
        if t == 1:
            active = hw
        elif t == 7:
            active = hla
        elif t == 8:
            active = hra
        else:
            active = True
        age = s_age[t]
        f = active and math.isfinite(age) and (age <= s_max[t])
        if f and (not inputs_prevalidated):
            base = t * CHANNELS_PER_SLOT
            for c in range(CHANNELS_PER_SLOT):
                if not math.isfinite(svf[0, base + c]):
                    f = False
                    break
        s_fresh[t] = f
        if t < 7 and active:
            if f:
                core_fresh = True
            elif not s_excl[t]:
                active_core_stale = True

    i64[FEB_I_ANY_CORE_FRESH] = 1 if core_fresh else 0
    i64[FEB_I_ANY_ACTIVE_CORE_STALE] = 1 if active_core_stale else 0

    valid_dt = math.isfinite(dt_s) and dt_s > 0.0 and dt_s <= MAX_DT_S
    a = (WC * dt_s) if valid_dt else 0.0
    e = math.exp(-a) if valid_dt else 1.0

    active_slots = -1
    if hw:
        if hla and hra:
            active_slots = 9
        elif hla:
            active_slots = 8
        elif not hra:
            active_slots = 7

    contiguous_steady = valid_dt and active_slots > 0
    if contiguous_steady:
        for t in range(active_slots):
            if (not s_fresh[t]) or (not s_init[t]) or (s_hold[t] > 0.0) or (s_warm[t] > 0.0):
                contiguous_steady = False
                break

    mask = 0
    if contiguous_steady:
        for t in range(active_slots, NUM_SLOTS):
            if s_init[t]:
                s_hold[t] = min(MAX_DT_S + 1.0, s_hold[t] + dt_s)
            s_usable[t] = False
            ao = t * 3
            ko = t * 9
            af[ao] = 0.0; af[ao + 1] = 0.0; af[ao + 2] = 0.0
            for m in range(9):
                kf[ko + m] = 0.0
        step_svf4_channel_range_njit(svf, 0, active_slots * CHANNELS_PER_SLOT, a, e)
        for t in range(active_slots):
            s_usable[t] = True
            base = t * CHANNELS_PER_SLOT
            ao = t * 3
            ko = t * 9
            af[ao] = svf[5, base]
            af[ao + 1] = svf[5, base + 1]
            af[ao + 2] = svf[5, base + 2]
            for m in range(9):
                ci = base + 3 + m
                kf[ko + m] = _ftz(WC2 * (svf[3, ci] - 2.0 * svf[4, ci] + svf[5, ci]))
        mask = (1 << active_slots) - 1
    else:
        for t in range(NUM_SLOTS):
            base = t * CHANNELS_PER_SLOT
            end = base + CHANNELS_PER_SLOT
            if not s_fresh[t]:
                if s_init[t] and math.isfinite(dt_s) and dt_s > 0.0:
                    s_hold[t] = min(MAX_DT_S + 1.0, s_hold[t] + dt_s)
            elif (not s_init[t]) or (not valid_dt):
                for c in range(base, end):
                    v = svf[0, c]
                    svf[1, c] = v; svf[2, c] = v; svf[3, c] = v; svf[4, c] = v; svf[5, c] = v
                s_init[t] = True
                s_hold[t] = 0.0
                s_warm[t] = STALE_RECOVERY_WARMUP_S
            else:
                hdt = s_hold[t]
                s_hold[t] = 0.0
                slot_dt = (dt_s + hdt) if hdt > 0.0 else dt_s
                if hdt > 0.0 and slot_dt > MAX_DT_S:
                    for c in range(base, end):
                        v = svf[0, c]
                        svf[1, c] = v; svf[2, c] = v; svf[3, c] = v; svf[4, c] = v; svf[5, c] = v
                    s_warm[t] = STALE_RECOVERY_WARMUP_S
                else:
                    if hdt > 0.0:
                        aa = WC * slot_dt
                        step_svf4_channel_range_njit(svf, base, end, aa, math.exp(-aa))
                    else:
                        step_svf4_channel_range_njit(svf, base, end, a, e)
                    if s_warm[t] > 0.0:
                        s_warm[t] = max(0.0, s_warm[t] - dt_s)
            u = bool(s_fresh[t] and s_init[t] and s_warm[t] <= 0.0 and valid_dt)
            s_usable[t] = u
            ao = t * 3
            ko = t * 9
            if u:
                mask |= 1 << t
                af[ao] = svf[5, base]
                af[ao + 1] = svf[5, base + 1]
                af[ao + 2] = svf[5, base + 2]
                for m in range(9):
                    ci = base + 3 + m
                    kf[ko + m] = _ftz(WC2 * (svf[3, ci] - 2.0 * svf[4, ci] + svf[5, ci]))
            else:
                af[ao] = 0.0; af[ao + 1] = 0.0; af[ao + 2] = 0.0
                for m in range(9):
                    kf[ko + m] = 0.0

    if i64[FEB_I_HMD_USABLE] != 0:
        mask |= 1 << 9
    i64[FEB_I_USABLE_MASK] = mask
    return mask


@njit(nogil=True, cache=True)
def front_end_bus_step_direct_njit(
    bus: FrontEndBusState,
    dt_s: float,
    a_world27: np.ndarray,
    r_adj81: np.ndarray,
    has_phmd: bool,
    phx: float,
    phy: float,
    phz: float,
    has_qhmd: bool,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
    hmd_fresh_in: bool,
    has_ages: bool,
    age_ms9: np.ndarray,
    hmd_age_ms_in: float,
    has_max_ages: bool,
    hmd_max_age_in: float,
    max_age_ms9: np.ndarray,
    has_waist: bool,
    has_left_arm: bool,
    has_right_arm: bool,
    excl_mask: int = 0,
) -> bool:
    """Deterministic direct step for replay_loop_kernel and unit tests (zero heap allocs)."""
    bus.f64[FEB_F_LAST_DT] = dt_s
    if (not math.isfinite(dt_s)) or dt_s < 0.0:
        front_end_bus_reset_continuity_njit(bus)
        return False
    i64 = bus.i64
    i64[FEB_I_HAS_WAIST] = 1 if has_waist else 0
    i64[FEB_I_HAS_LA] = 1 if has_left_arm else 0
    i64[FEB_I_HAS_RA] = 1 if has_right_arm else 0
    eff_max = rate_adaptive_hard_age_ms(dt_s)
    if has_max_ages and math.isfinite(hmd_max_age_in) and hmd_max_age_in > eff_max:
        bus.f64[FEB_F_HMD_MAX_AGE] = hmd_max_age_in
    else:
        bus.f64[FEB_F_HMD_MAX_AGE] = eff_max
    for k in range(NUM_SLOTS):
        if has_max_ages:
            mv = np.float64(max_age_ms9[k])
            bus.slot_max_age_ms[k] = mv if (math.isfinite(mv) and mv > eff_max) else eff_max
        else:
            bus.slot_max_age_ms[k] = eff_max
        bus.slot_excl[k] = (excl_mask & (1 << k)) != 0

    h_inv = False
    if has_phmd and (not (math.isfinite(phx) and math.isfinite(phy) and math.isfinite(phz))):
        h_inv = True
    if has_qhmd:
        qn2 = qw * qw + qx * qx + qy * qy + qz * qz
        if not (math.isfinite(qw + qx + qy + qz) and math.isfinite(qn2) and qn2 > 1e-24):
            h_inv = True
    i64[FEB_I_HMD_INVALID] = 1 if h_inv else 0
    i64[FEB_I_HAS_POS_HMD] = 1 if has_phmd else 0
    h_fresh = hmd_fresh_in and has_phmd and (not h_inv) and (hmd_age_ms_in <= bus.f64[FEB_F_HMD_MAX_AGE])
    front_end_bus_step_hmd_njit(
        bus, dt_s, phx if has_phmd else 0.0, phy if has_phmd else 0.0, phz if has_phmd else 0.0,
        has_qhmd, qw, qx, qy, qz, h_fresh, hmd_age_ms_in if has_phmd else 1e9,
    )

    any_inv = h_inv
    for k in range(NUM_SLOTS):
        ao = k * 3
        ro = k * 9
        base = k * CHANNELS_PER_SLOT
        age = np.float64(age_ms9[k]) if has_ages else 0.0
        r_fin = True
        for m in range(9):
            if not math.isfinite(np.float64(r_adj81[ro + m])):
                r_fin = False
                break
        if bus.slot_excl[k]:
            if r_fin and (age <= bus.slot_max_age_ms[k]):
                for m in range(9):
                    bus.r_adj_latest[ro + m] = np.float64(r_adj81[ro + m])
            else:
                for m in range(9):
                    bus.r_adj_latest[ro + m] = 0.0
            bus.slot_age_ms[k] = 1e9
            continue
        bus.slot_age_ms[k] = age
        ax = np.float64(a_world27[ao])
        ay = np.float64(a_world27[ao + 1])
        az = np.float64(a_world27[ao + 2])
        fin_ok = r_fin and math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)
        if not fin_ok:
            any_inv = True
            bus.slot_age_ms[k] = 1e9
            for m in range(9):
                bus.r_adj_latest[ro + m] = 0.0
        elif not (age <= bus.slot_max_age_ms[k]):
            for m in range(9):
                bus.r_adj_latest[ro + m] = 0.0
        else:
            bus.svf[0, base] = ax
            bus.svf[0, base + 1] = ay
            bus.svf[0, base + 2] = az
            for m in range(9):
                rv = np.float64(r_adj81[ro + m])
                bus.svf[0, base + 3 + m] = rv
                bus.r_adj_latest[ro + m] = rv

    mask = front_end_bus_step_body_slots_njit(bus, dt_s, not any_inv)
    i64[FEB_I_STEP_SEQ] += 1
    return mask != 0


def make_front_end_bus_state() -> FrontEndBusState:
    """Allocate and initialize a clean C-contiguous FrontEndBusState."""
    bus = FrontEndBusState(
        f64=np.zeros(FEB_F_LEN, dtype=np.float64),
        i64=np.zeros(FEB_I_LEN, dtype=np.int64),
        r_hmd=np.zeros(9, dtype=np.float64),
        p_hmd=np.zeros(3, dtype=np.float64),
        p_neck=np.zeros(3, dtype=np.float64),
        q_hmd=np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64),
        prev_hmd_q=np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64),
        ph_svf=np.zeros((6, 3), dtype=np.float64),
        ah_f=np.zeros(3, dtype=np.float64),
        svf=np.zeros((6, TOTAL_CHANNELS), dtype=np.float64),
        a_f=np.zeros(NUM_SLOTS * 3, dtype=np.float64),
        k_f=np.zeros(NUM_SLOTS * 9, dtype=np.float64),
        r_adj_latest=np.zeros(NUM_SLOTS * 9, dtype=np.float64),
        slot_age_ms=np.zeros(NUM_SLOTS, dtype=np.float64),
        slot_max_age_ms=np.full(NUM_SLOTS, MAX_AGE_MS, dtype=np.float64),
        slot_stale_hold=np.zeros(NUM_SLOTS, dtype=np.float64),
        slot_warmup_rem=np.zeros(NUM_SLOTS, dtype=np.float64),
        slot_init=np.zeros(NUM_SLOTS, dtype=np.bool_),
        slot_fresh=np.zeros(NUM_SLOTS, dtype=np.bool_),
        slot_usable=np.zeros(NUM_SLOTS, dtype=np.bool_),
        slot_excl=np.zeros(NUM_SLOTS, dtype=np.bool_),
    )
    front_end_bus_reset_njit(bus)
    return bus


class FrontEndSignalBus:
    """Thin Python facade around FrontEndBusState (1-to-1 mirror of FrontEndSignalBus.kt)."""

    __slots__ = ("state", "_tmp_q4", "_tmp_v3", "_tmp_a9", "_tmp_m9")

    def __init__(self) -> None:
        self.state = make_front_end_bus_state()
        self._tmp_q4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
        self._tmp_v3 = np.zeros(3, dtype=np.float64)
        self._tmp_a9 = np.zeros(9, dtype=np.float64)
        self._tmp_m9 = np.full(9, MAX_AGE_MS, dtype=np.float64)

    @property
    def head_shift_m(self) -> float: return float(self.state.f64[FEB_F_HEAD_SHIFT])
    @property
    def neck_length_m(self) -> float: return float(self.state.f64[FEB_F_NECK_LEN])
    @property
    def w_hmd_ema_deg_s(self) -> float: return float(self.state.f64[FEB_F_W_HMD_EMA])
    @property
    def hmd_turn_ok(self) -> bool: return bool(self.state.i64[FEB_I_HMD_TURN_OK] != 0)
    @property
    def hmd_svf_usable(self) -> bool: return bool(self.state.i64[FEB_I_HMD_USABLE] != 0)
    @property
    def hmd_fresh(self) -> bool: return bool(self.state.i64[FEB_I_HMD_FRESH] != 0)
    @property
    def has_q_hmd(self) -> bool: return bool(self.state.i64[FEB_I_HAS_Q_HMD] != 0)
    @property
    def svf_usable_slot_mask(self) -> int: return int(self.state.i64[FEB_I_USABLE_MASK])
    @property
    def step_seq(self) -> int: return int(self.state.i64[FEB_I_STEP_SEQ])
    @property
    def p_hmd(self) -> np.ndarray: return self.state.p_hmd
    @property
    def p_neck(self) -> np.ndarray: return self.state.p_neck
    @property
    def r_hmd(self) -> np.ndarray: return self.state.r_hmd
    @property
    def q_hmd(self) -> np.ndarray: return self.state.q_hmd
    @property
    def ah_f(self) -> np.ndarray: return self.state.ah_f
    @property
    def a_f(self) -> np.ndarray: return self.state.a_f
    @property
    def k_f(self) -> np.ndarray: return self.state.k_f
    @property
    def r_adj_latest(self) -> np.ndarray: return self.state.r_adj_latest
    @property
    def slot_usable(self) -> np.ndarray: return self.state.slot_usable
    @property
    def slot_fresh(self) -> np.ndarray: return self.state.slot_fresh

    def set_head_neck_offsets(self, head_shift: float, neck_length: float) -> None:
        front_end_bus_set_head_neck_njit(self.state, float(head_shift), float(neck_length))

    def reset_continuity(self) -> None:
        front_end_bus_reset_continuity_njit(self.state)

    def reset(self) -> None:
        front_end_bus_reset_njit(self.state)

    def reset_slot(self, slot: int) -> None:
        front_end_bus_reset_slot_njit(self.state, int(slot))

    def step_hmd_only(
        self,
        dt: float,
        p_hmd3: Sequence[float] | np.ndarray,
        has_q_hmd: bool = False,
        q_hmd4: Optional[Sequence[float] | np.ndarray] = None,
        hmd_fresh: bool = True,
        hmd_age_ms: float = 0.0,
    ) -> bool:
        qw, qx, qy, qz = (
            (float(q_hmd4[0]), float(q_hmd4[1]), float(q_hmd4[2]), float(q_hmd4[3]))
            if (has_q_hmd and q_hmd4 is not None)
            else (1.0, 0.0, 0.0, 0.0)
        )
        return bool(
            front_end_bus_step_hmd_njit(
                self.state,
                float(dt),
                float(p_hmd3[0]),
                float(p_hmd3[1]),
                float(p_hmd3[2]),
                bool(has_q_hmd and q_hmd4 is not None),
                qw, qx, qy, qz,
                bool(hmd_fresh),
                float(hmd_age_ms),
            )
        )

    def step_direct(
        self,
        dt: float,
        a_world_9x3: Any,
        r_adj_9x9: Any,
        p_hmd_3: Optional[Any] = None,
        q_hmd_4: Optional[Any] = None,
        hmd_fresh: Optional[bool] = None,
        age_ms_9: Optional[Any] = None,
        hmd_age_ms: float = 0.0,
        has_waist: bool = True,
        has_left_arm: bool = True,
        has_right_arm: bool = True,
        excl_mask: int = 0,
    ) -> bool:
        a27 = np.ascontiguousarray(a_world_9x3, dtype=np.float64).ravel()
        r81 = np.ascontiguousarray(r_adj_9x9, dtype=np.float64).ravel()
        has_p = p_hmd_3 is not None
        px, py, pz = (float(p_hmd_3[0]), float(p_hmd_3[1]), float(p_hmd_3[2])) if has_p else (0.0, 0.0, 0.0)
        has_q = q_hmd_4 is not None
        qw, qx, qy, qz = (float(q_hmd_4[0]), float(q_hmd_4[1]), float(q_hmd_4[2]), float(q_hmd_4[3])) if has_q else (1.0, 0.0, 0.0, 0.0)
        hf = has_p if hmd_fresh is None else bool(hmd_fresh)
        ag9 = np.ascontiguousarray(age_ms_9, dtype=np.float64).ravel() if age_ms_9 is not None else self._tmp_a9
        return bool(
            front_end_bus_step_direct_njit(
                self.state, float(dt), a27, r81,
                has_p, px, py, pz, has_q, qw, qx, qy, qz, hf,
                age_ms_9 is not None, ag9, float(hmd_age_ms),
                False, MAX_AGE_MS, self._tmp_m9,
                bool(has_waist), bool(has_left_arm), bool(has_right_arm),
                int(excl_mask),
            )
        )

    def update_from_skeleton(self, skeleton: Any, now_ns: Optional[int] = None) -> bool:
        if skeleton.pause_tracking:
            return False
        st = self.state
        offs = skeleton.offsets
        self.set_head_neck_offsets(float(offs[0]), float(offs[1]))
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        lns = int(st.i64[FEB_I_LAST_NS])
        if lns == 0:
            st.i64[FEB_I_LAST_NS] = t_ns
            dt = 0.0
        else:
            dt = (t_ns - lns) * 1e-9
            st.i64[FEB_I_LAST_NS] = t_ns
        st.f64[FEB_F_LAST_DT] = dt
        if (not math.isfinite(dt)) or dt < 0.0:
            self.reset_continuity()
            st.i64[FEB_I_LAST_NS] = t_ns
            return False

        # 1. HMD stepped independently of body-slot staleness
        head = skeleton.head_tracker
        hmd_max_age = float(head.hard_packet_age_ms()) if head is not None else MAX_AGE_MS
        st.f64[FEB_F_HMD_MAX_AGE] = hmd_max_age
        has_pos_hmd = bool(head is not None and head.send_data and head.has_pos and head.has_rot)
        st.i64[FEB_I_HAS_POS_HMD] = 1 if has_pos_hmd else 0
        h_age = (
            max(0.0, (t_ns - int(head.last_data_tick_ns)) * 1e-6)
            if (has_pos_hmd and int(head.last_data_tick_ns) > 0)
            else (0.0 if has_pos_hmd else 1e9)
        )
        has_q = False
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        px, py, pz = 0.0, 0.0, 0.0
        h_inv = False
        if head is not None:
            ph = head.pos
            qh = head.get_adjusted_rot(self._tmp_q4)
            px, py, pz = float(ph[0]), float(ph[1]), float(ph[2])
            qw, qx, qy, qz = float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3])
            p_ok = math.isfinite(px + py + pz)
            qn2 = qw * qw + qx * qx + qy * qy + qz * qz
            q_ok = math.isfinite(qw + qx + qy + qz) and math.isfinite(qn2) and qn2 > 1e-24
            if q_ok:
                has_q = True
            if not (p_ok and q_ok):
                h_inv = True
                if has_pos_hmd:
                    h_age = 1e9
        st.i64[FEB_I_HMD_INVALID] = 1 if h_inv else 0
        h_fresh = has_pos_hmd and (not h_inv) and (h_age <= hmd_max_age)
        front_end_bus_step_hmd_njit(st, dt, px, py, pz, has_q, qw, qx, qy, qz, h_fresh, h_age)

        # 2. Body 9 slots (B2.7 live send_data guard on WAIST disconnect)
        pt = skeleton.pos_trackers
        hip, waist = pt[6], pt[5]
        hip_l = hip if (hip is not None and hip.send_data) else None
        waist_l = waist if (waist is not None and waist.send_data) else None
        pelvis = hip_l or waist_l or hip or waist
        chest = pt[4] or pt[3]
        l_th, r_th, l_sh, r_sh, l_ua, r_ua = pt[7], pt[8], pt[9], pt[10], pt[15], pt[16]
        sep_w = (hip_l is not None) and (waist_l is not None)
        l_ua_ok = l_ua is not None and (not l_ua.needs_reset) and l_ua.send_data
        r_ua_ok = r_ua is not None and (not r_ua.needs_reset) and r_ua.send_data
        st.i64[FEB_I_HAS_WAIST] = 1 if sep_w else 0
        st.i64[FEB_I_HAS_LA] = 1 if l_ua_ok else 0
        st.i64[FEB_I_HAS_RA] = 1 if r_ua_ok else 0

        if any(x is None for x in (pelvis, chest, l_th, r_th, l_sh, r_sh)):
            st.i64[FEB_I_ANY_CORE_FRESH] = 0
            st.i64[FEB_I_ANY_ACTIVE_CORE_STALE] = 0
            st.slot_fresh[:] = False
            st.slot_usable[:] = False
            st.i64[FEB_I_USABLE_MASK] = (1 << 9) if st.i64[FEB_I_HMD_USABLE] != 0 else 0
            st.i64[FEB_I_STEP_SEQ] += 1
            return st.i64[FEB_I_HMD_USABLE] != 0

        trs = (pelvis, waist_l if sep_w else pelvis, chest, l_th, r_th, l_sh, r_sh, l_ua if l_ua_ok else None, r_ua if r_ua_ok else None)
        for idx, tr in enumerate(trs):
            base = idx * CHANNELS_PER_SLOT
            ro = idx * 9
            if tr is None:
                st.svf[0, base : base + 3] = 0.0
                for m in range(9):
                    v = 1.0 if (m == 0 or m == 4 or m == 8) else 0.0
                    st.svf[0, base + 3 + m] = v
                    st.r_adj_latest[ro + m] = v
                st.slot_max_age_ms[idx] = MAX_AGE_MS
                st.slot_excl[idx] = True
                st.slot_age_ms[idx] = 0.0
                continue
            max_age = float(tr.hard_packet_age_ms())
            st.slot_max_age_ms[idx] = max_age
            if not tr.send_data:
                st.slot_excl[idx] = True
                st.r_adj_latest[ro : ro + 9] = 0.0
                st.slot_age_ms[idx] = 1e9
                continue
            elig = (
                (not tr.is_internal)
                and (not tr.is_hmd)
                and (not tr.is_computed)
                and (not tr.has_pos)
                and tr.has_rot
                and tr.has_acc
                and tr.is_imu
                and tr.accel_polarity_trusted
            )
            st.slot_excl[idx] = not elig
            q = tr.get_physics_rot(self._tmp_q4)
            qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            qn2 = qw * qw + qx * qx + qy * qy + qz * qz
            if not (math.isfinite(qw + qx + qy + qz) and math.isfinite(qn2) and qn2 > 1e-24):
                st.r_adj_latest[ro : ro + 9] = 0.0
                st.slot_age_ms[idx] = 1e9
                continue
            ldt = int(tr.last_data_tick_ns)
            age_ms = max(0.0, (t_ns - ldt) * 1e-6) if ldt > 0 else 0.0
            if not elig:
                if age_ms <= max_age:
                    qto_mat3_s(qw, qx, qy, qz, st.r_adj_latest, ro)
                else:
                    st.r_adj_latest[ro : ro + 9] = 0.0
                st.slot_age_ms[idx] = 1e9
                continue
            aw = tr.get_world_adjusted_accel(self._tmp_v3)
            ax, ay, az = float(aw[0]), float(aw[1]), float(aw[2])
            if not math.isfinite(ax + ay + az):
                st.r_adj_latest[ro : ro + 9] = 0.0
                st.slot_age_ms[idx] = 1e9
                continue
            st.slot_age_ms[idx] = age_ms
            if not (age_ms <= max_age):
                st.r_adj_latest[ro : ro + 9] = 0.0
                continue
            st.svf[0, base] = ax
            st.svf[0, base + 1] = ay
            st.svf[0, base + 2] = az
            qto_mat3_s(qw, qx, qy, qz, st.svf[0], base + 3)
            st.r_adj_latest[ro : ro + 9] = st.svf[0, base + 3 : base + 12]

        mask = front_end_bus_step_body_slots_njit(st, dt, True)
        st.i64[FEB_I_STEP_SEQ] += 1
        return mask != 0


__all__ = [
    "CHANNELS_PER_SLOT",
    "DENORMAL_FLUSH_THRESH",
    "FC_HZ",
    "FEB_F_HEAD_SHIFT",
    "FEB_F_HMD_AGE",
    "FEB_F_HMD_MAX_AGE",
    "FEB_F_HMD_STALE",
    "FEB_F_HMD_WARMUP",
    "FEB_F_LAST_DT",
    "FEB_F_LEN",
    "FEB_F_NECK_LEN",
    "FEB_F_RIG_STALE",
    "FEB_F_RIG_WARMUP",
    "FEB_F_W_HMD_EMA",
    "FEB_I_ANY_ACTIVE_CORE_STALE",
    "FEB_I_ANY_CORE_FRESH",
    "FEB_I_HAS_LA",
    "FEB_I_HAS_POS_HMD",
    "FEB_I_HAS_PREV_Q",
    "FEB_I_HAS_Q_HMD",
    "FEB_I_HAS_RA",
    "FEB_I_HAS_WAIST",
    "FEB_I_HMD_FRESH",
    "FEB_I_HMD_INIT",
    "FEB_I_HMD_INVALID",
    "FEB_I_HMD_TURN_OK",
    "FEB_I_HMD_USABLE",
    "FEB_I_LAST_NS",
    "FEB_I_LEN",
    "FEB_I_STEP_SEQ",
    "FEB_I_USABLE_MASK",
    "FrontEndBusState",
    "FrontEndSignalBus",
    "MAX_AGE_MS",
    "MAX_DT_S",
    "MAX_W_HMD_DEG_S",
    "NUM_SLOTS",
    "STALE_RECOVERY_WARMUP_S",
    "TOTAL_CHANNELS",
    "WC",
    "WC2",
    "compute_hmd_neck_pivot_njit",
    "front_end_bus_reset_continuity_njit",
    "front_end_bus_reset_njit",
    "front_end_bus_reset_slot_njit",
    "front_end_bus_set_head_neck_njit",
    "front_end_bus_step_body_slots_njit",
    "front_end_bus_step_direct_njit",
    "front_end_bus_step_hmd_njit",
    "make_front_end_bus_state",
    "rate_adaptive_hard_age_ms",
    "step_svf4_channel_range_njit",
]
