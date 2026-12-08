"""Rolling-window live tracker swap monitor (SlimeVR-Server @ 0b6adc1a4).

Canonical quaternions are [w, x, y, z] float64 throughout.
"""
from __future__ import annotations

import math, threading, time
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Sequence
import numpy as np
from numba import njit
from .blind_tracker_auto_id import BlindTrackerAutoId, EvalWorkspace, SwapAlert, SwapCandidate, Topology
from .ik_capture_buffer import HandFallbackCache, resolve_controller_tracker as resolveControllerTracker, resolve_fallback_controller as resolveFallbackController

_CAP, _NUM_IMUS, _CORE_MASK_6T = 1800, 9, 0x7D
_STALE_IMU_NS = 100_000_000
_LEGACY_SYNC = ("headTracker", "neckTracker", "upperChestTracker", "chestTracker", "waistTracker", "hipTracker", "leftUpperLegTracker", "rightUpperLegTracker", "leftLowerLegTracker", "rightLowerLegTracker", "leftFootTracker", "rightFootTracker", "leftShoulderTracker", "rightShoulderTracker", "leftUpperArmTracker", "rightUpperArmTracker", "leftLowerArmTracker", "rightLowerArmTracker", "leftHandTracker", "rightHandTracker")

# LiveSwapState.f64 (8,) float64 index constants
SW_F64_MIN_DT_S = 0
SW_F64_LAST_INGEST_S = 1
SW_F64_LAST_EVAL_S = 2
SW_F64_LAST_EVAL_FLOOR_Y = 3
SW_F64_SNAP_NOW_S = 4
SW_F64_SNAP_FLOOR_Y = 5

# LiveSwapState.i64 (16,) int64 index constants
SW_I64_HEAD = 0
SW_I64_COUNT = 1
SW_I64_MOT_COUNT = 2
SW_I64_RING_SEQ = 3
SW_I64_STATE_GEN = 4
SW_I64_Q_MASK = 5
SW_I64_START_NS = 6
SW_I64_LAST_SKEL_NS = 7
SW_I64_MIN_DT_NS = 8
SW_I64_LAST_EVAL_SEQ = 9
SW_I64_LAST_EVAL_EPOCH = 10
SW_I64_SNAP_N = 11
SW_I64_SNAP_SEQ = 12
SW_I64_SNAP_EPOCH = 13
SW_I64_SNAP_QMASK = 14

# LiveSwapState.u8 (8,) uint8 index constants
SW_U8_HAS_PREV = 0
SW_U8_IS_DISMISSED = 1
SW_U8_ACTIVE_ALERT = 2
SW_U8_CLEAR_ALERT_PENDING = 3


class LiveSwapState(NamedTuple):
    # 11 live ring arrays (Thread-1 write; canonical [w, x, y, z] float64)
    r_t: np.ndarray      # (1800,) float64
    r_ph: np.ndarray     # (5400,) float64
    r_hq: np.ndarray     # (7200,) float64 [w, x, y, z]
    r_cm: np.ndarray     # (1800,) int32
    r_fm: np.ndarray     # (1800,) int32
    r_q: np.ndarray      # (64800,) float64 [w, x, y, z]
    r_a: np.ndarray      # (48600,) float64
    r_hl: np.ndarray     # (1800,) bool_
    r_pl: np.ndarray     # (5400,) float64
    r_hr: np.ndarray     # (1800,) bool_
    r_pr: np.ndarray     # (5400,) float64
    # Ring motion/prev/scratch arrays (Thread-1)
    r_mot: np.ndarray    # (1800,) uint8
    p43: np.ndarray      # (43,) float64
    sq: np.ndarray       # (36,) float64
    sa: np.ndarray       # (27,) float64
    input_hmd_quat: np.ndarray  # (4,) Kotlin tracker packet scratch, Thread-1
    input_valid: np.ndarray  # (9,) uint8, Thread-1 ingest scratch
    input_pol_ok: np.ndarray # (9,) uint8, Thread-1 ingest scratch
    # 11 double-buffered eval snapshot arrays (Thread-3 read-only evaluation)
    eval_t: np.ndarray   # (1800,) float64
    eval_ph: np.ndarray  # (5400,) float64
    eval_hq: np.ndarray  # (7200,) float64 [w, x, y, z]
    eval_cm: np.ndarray  # (1800,) int32
    eval_fm: np.ndarray  # (1800,) int32
    eval_q: np.ndarray   # (64800,) float64 [w, x, y, z]
    eval_a: np.ndarray   # (48600,) float64
    eval_hl: np.ndarray  # (1800,) bool_
    eval_pl: np.ndarray  # (5400,) float64
    eval_hr: np.ndarray  # (1800,) bool_
    eval_pr: np.ndarray  # (5400,) float64
    # Scalar state banks
    f64: np.ndarray      # (8,) float64
    i64: np.ndarray      # (16,) int64
    u8: np.ndarray       # (8,) uint8


def make_live_swap_state(min_dt_s: float = 0.024) -> LiveSwapState:
    c = _CAP
    f64 = np.zeros(8, dtype=np.float64)
    f64[SW_F64_MIN_DT_S] = float(min_dt_s)
    f64[SW_F64_LAST_INGEST_S] = -1e9
    f64[SW_F64_LAST_EVAL_S] = -1e9
    f64[SW_F64_LAST_EVAL_FLOOR_Y] = math.nan
    i64 = np.zeros(16, dtype=np.int64)
    i64[SW_I64_MIN_DT_NS] = int(float(min_dt_s) * 1e9)
    i64[SW_I64_LAST_EVAL_SEQ] = -1
    i64[SW_I64_LAST_EVAL_EPOCH] = -1
    i64[SW_I64_SNAP_SEQ] = -1
    i64[SW_I64_SNAP_EPOCH] = -1
    u8 = np.zeros(8, dtype=np.uint8)
    return LiveSwapState(
        r_t=np.zeros(c, dtype=np.float64),
        r_ph=np.zeros(c * 3, dtype=np.float64),
        r_hq=np.zeros(c * 4, dtype=np.float64),
        r_cm=np.zeros(c, dtype=np.int32),
        r_fm=np.zeros(c, dtype=np.int32),
        r_q=np.zeros(c * 36, dtype=np.float64),
        r_a=np.zeros(c * 27, dtype=np.float64),
        r_hl=np.zeros(c, dtype=np.bool_),
        r_pl=np.zeros(c * 3, dtype=np.float64),
        r_hr=np.zeros(c, dtype=np.bool_),
        r_pr=np.zeros(c * 3, dtype=np.float64),
        r_mot=np.zeros(c, dtype=np.uint8),
        p43=np.zeros(43, dtype=np.float64),
        sq=np.zeros(36, dtype=np.float64),
        sa=np.zeros(27, dtype=np.float64),
        input_hmd_quat=np.empty(4, dtype=np.float64),
        input_valid=np.zeros(9, dtype=np.uint8),
        input_pol_ok=np.zeros(9, dtype=np.uint8),
        eval_t=np.zeros(c, dtype=np.float64),
        eval_ph=np.zeros(c * 3, dtype=np.float64),
        eval_hq=np.zeros(c * 4, dtype=np.float64),
        eval_cm=np.zeros(c, dtype=np.int32),
        eval_fm=np.zeros(c, dtype=np.int32),
        eval_q=np.zeros(c * 36, dtype=np.float64),
        eval_a=np.zeros(c * 27, dtype=np.float64),
        eval_hl=np.zeros(c, dtype=np.bool_),
        eval_pl=np.zeros(c * 3, dtype=np.float64),
        eval_hr=np.zeros(c, dtype=np.bool_),
        eval_pr=np.zeros(c * 3, dtype=np.float64),
        f64=f64,
        i64=i64,
        u8=u8,
    )


@njit(nogil=True, cache=True)
def live_swap_reset_njit(sw: LiveSwapState) -> None:
    i64, f64, u8 = sw.i64, sw.f64, sw.u8
    i64[SW_I64_STATE_GEN] += 1
    i64[SW_I64_RING_SEQ] += 1
    i64[SW_I64_HEAD] = 0
    i64[SW_I64_COUNT] = 0
    i64[SW_I64_MOT_COUNT] = 0
    i64[SW_I64_Q_MASK] = 0
    i64[SW_I64_START_NS] = 0
    i64[SW_I64_LAST_SKEL_NS] = 0
    i64[SW_I64_SNAP_N] = 0
    f64[SW_F64_LAST_INGEST_S] = -1e9
    f64[SW_F64_LAST_EVAL_S] = -1e9
    u8[SW_U8_IS_DISMISSED] = np.uint8(0)
    u8[SW_U8_HAS_PREV] = np.uint8(0)
    u8[SW_U8_ACTIVE_ALERT] = np.uint8(0)
    u8[SW_U8_CLEAR_ALERT_PENDING] = np.uint8(1)


@njit(nogil=True, cache=True)
def live_swap_flush_ring_njit(sw: LiveSwapState) -> None:
    """Flush ring history across pause/gap boundaries without clearing dismiss/alert state."""
    i64, f64, u8 = sw.i64, sw.f64, sw.u8
    i64[SW_I64_STATE_GEN] += 1
    i64[SW_I64_RING_SEQ] += 1
    i64[SW_I64_HEAD] = 0
    i64[SW_I64_COUNT] = 0
    i64[SW_I64_MOT_COUNT] = 0
    i64[SW_I64_Q_MASK] = 0
    i64[SW_I64_LAST_SKEL_NS] = 0
    i64[SW_I64_SNAP_N] = 0
    f64[SW_F64_LAST_INGEST_S] = -1e9
    u8[SW_U8_HAS_PREV] = np.uint8(0)


@njit(nogil=True, cache=True)
def live_swap_dismiss_njit(sw: LiveSwapState) -> None:
    sw.i64[SW_I64_STATE_GEN] += 1
    sw.u8[SW_U8_IS_DISMISSED] = np.uint8(1)
    sw.u8[SW_U8_ACTIVE_ALERT] = np.uint8(0)
    sw.u8[SW_U8_CLEAR_ALERT_PENDING] = np.uint8(1)


@njit(nogil=True, cache=True)
def live_swap_ingest_sample_njit(
    sw: LiveSwapState,
    t_s: float,
    ph_x: float, ph_y: float, ph_z: float,
    qh_w: float, qh_x: float, qh_y: float, qh_z: float,
    conn: int, fresh: int,
    q36: np.ndarray, a27: np.ndarray,
    has_l: bool, lh_x: float, lh_y: float, lh_z: float,
    has_r: bool, rh_x: float, rh_y: float, rh_z: float,
    allow_backstep_reset: bool = True,
) -> bool:
    if (not math.isfinite(t_s)) or q36.size < 36 or a27.size < 27:
        return False
    i64, f64, u8 = sw.i64, sw.f64, sw.u8
    if i64[SW_I64_COUNT] > 0:
        last_s = f64[SW_F64_LAST_INGEST_S]
        if t_s < last_s - 0.1:
            if not allow_backstep_reset:
                return False
            live_swap_reset_njit(sw)
        elif (t_s - last_s) > 5.0:
            live_swap_flush_ring_njit(sw)
        elif (t_s - last_s) < f64[SW_F64_MIN_DT_S]:
            return False
    slot = int(i64[SW_I64_HEAD])
    count = int(i64[SW_I64_COUNT])
    mot_n = int(i64[SW_I64_MOT_COUNT])
    has_prev = u8[SW_U8_HAS_PREV] != 0
    if count == _CAP and sw.r_mot[slot] != 0:
        mot_n -= 1
    s3, s4, qd, ad = slot * 3, slot * 4, slot * 36, slot * 27
    sw.r_t[slot] = t_s
    sw.r_cm[slot] = np.int32(conn)
    sw.r_fm[slot] = np.int32(fresh)
    sw.r_hl[slot] = has_l
    sw.r_hr[slot] = has_r
    sw.r_ph[s3], sw.r_ph[s3 + 1], sw.r_ph[s3 + 2] = ph_x, ph_y, ph_z
    sw.r_pl[s3], sw.r_pl[s3 + 1], sw.r_pl[s3 + 2] = lh_x, lh_y, lh_z
    sw.r_pr[s3], sw.r_pr[s3 + 1], sw.r_pr[s3 + 2] = rh_x, rh_y, rh_z
    sw.r_hq[s4], sw.r_hq[s4 + 1], sw.r_hq[s4 + 2], sw.r_hq[s4 + 3] = qh_w, qh_x, qh_y, qh_z
    for j in range(36):
        sw.r_q[qd + j] = np.float64(q36[j])
    for j in range(27):
        sw.r_a[ad + j] = np.float64(a27[j])
    p43 = sw.p43
    moving = False
    if has_prev:
        dx, dy, dz = ph_x - p43[0], ph_y - p43[1], ph_z - p43[2]
        if dx * dx + dy * dy + dz * dz > 1.6e-5 or 1.0 - abs(qh_w * p43[3] + qh_x * p43[4] + qh_y * p43[5] + qh_z * p43[6]) > 5.0e-6:
            moving = True
    active = conn & fresh
    for k in range(9):
        qo = k * 4; po = 7 + qo
        qw, qx, qy, qz = np.float64(q36[qo]), np.float64(q36[qo + 1]), np.float64(q36[qo + 2]), np.float64(q36[qo + 3])
        if (active & (1 << k)) != 0 and not moving:
            ao = k * 3
            ax, ay, az = np.float64(a27[ao]), np.float64(a27[ao + 1]), np.float64(a27[ao + 2])
            if ax * ax + ay * ay + az * az > 0.09 or (has_prev and 1.0 - abs(qw * p43[po] + qx * p43[po + 1] + qy * p43[po + 2] + qz * p43[po + 3]) > 5.0e-6):
                moving = True
        p43[po], p43[po + 1], p43[po + 2], p43[po + 3] = qw, qx, qy, qz
    p43[0], p43[1], p43[2], p43[3], p43[4], p43[5], p43[6] = ph_x, ph_y, ph_z, qh_w, qh_x, qh_y, qh_z
    sw.r_mot[slot] = np.uint8(1) if moving else np.uint8(0)
    i64[SW_I64_HEAD] = 0 if slot + 1 >= _CAP else slot + 1
    i64[SW_I64_COUNT] = count + 1 if count < _CAP else count
    i64[SW_I64_MOT_COUNT] = mot_n + 1 if moving else mot_n
    u8[SW_U8_HAS_PREV] = np.uint8(1)
    f64[SW_F64_LAST_INGEST_S] = t_s
    i64[SW_I64_RING_SEQ] += 1
    return True


@njit(nogil=True, cache=True)
def live_swap_ingest_njit(
    sw: LiveSwapState,
    now_ns: int,
    hmd_ok: bool,
    hmd_last_ns: int,
    hmd_pos3: np.ndarray,
    hmd_rot_wxyz: np.ndarray,
    imu_valid: np.ndarray,
    imu_pol_ok: np.ndarray,
    imu_last_ns: np.ndarray,
    imu_hard_age_ms: np.ndarray,
    imu_raw_q_wxyz: np.ndarray,
    imu_ref_acc: np.ndarray,
    has_l: bool,
    lh_pos3: np.ndarray,
    has_r: bool,
    rh_pos3: np.ndarray,
    allow_backstep_reset: bool = True,
) -> bool:
    i64 = sw.i64
    last_sk = i64[SW_I64_LAST_SKEL_NS]
    if last_sk != 0 and (now_ns - last_sk) < i64[SW_I64_MIN_DT_NS]:
        return False
    if (not hmd_ok) or (hmd_last_ns != 0 and (now_ns - hmd_last_ns) > _STALE_IMU_NS):
        return False
    if i64[SW_I64_START_NS] == 0:
        i64[SW_I64_START_NS] = now_ns
    t_s = float(now_ns - i64[SW_I64_START_NS]) * 1e-9
    conn = 0; fresh = 0; q_mask = 0
    sq, sa = sw.sq, sw.sa
    for k in range(9):
        qo = k * 4; ao = k * 3
        if imu_valid[k] != 0:
            if imu_pol_ok[k] == 0:
                q_mask |= 1 << k
            conn |= 1 << k
            tk = int(imu_last_ns[k])
            age_lim = int(np.float64(imu_hard_age_ms[k]) * 1_000_000.0)
            if age_lim < _STALE_IMU_NS:
                age_lim = _STALE_IMU_NS
            if tk == 0 or (now_ns - tk) <= age_lim:
                fresh |= 1 << k
            sq[qo] = np.float64(imu_raw_q_wxyz[k, 0])
            sq[qo + 1] = np.float64(imu_raw_q_wxyz[k, 1])
            sq[qo + 2] = np.float64(imu_raw_q_wxyz[k, 2])
            sq[qo + 3] = np.float64(imu_raw_q_wxyz[k, 3])
            sa[ao] = np.float64(imu_ref_acc[k, 0])
            sa[ao + 1] = np.float64(imu_ref_acc[k, 1])
            sa[ao + 2] = np.float64(imu_ref_acc[k, 2])
        else:
            sq[qo] = 1.0; sq[qo + 1] = 0.0; sq[qo + 2] = 0.0; sq[qo + 3] = 0.0
            sa[ao] = 0.0; sa[ao + 1] = 0.0; sa[ao + 2] = 0.0
    i64[SW_I64_Q_MASK] = q_mask
    lhx = np.float64(lh_pos3[0]) if has_l else 0.0
    lhy = np.float64(lh_pos3[1]) if has_l else 0.0
    lhz = np.float64(lh_pos3[2]) if has_l else 0.0
    rhx = np.float64(rh_pos3[0]) if has_r else 0.0
    rhy = np.float64(rh_pos3[1]) if has_r else 0.0
    rhz = np.float64(rh_pos3[2]) if has_r else 0.0
    ok = live_swap_ingest_sample_njit(
        sw, t_s,
        np.float64(hmd_pos3[0]), np.float64(hmd_pos3[1]), np.float64(hmd_pos3[2]),
        np.float64(hmd_rot_wxyz[0]), np.float64(hmd_rot_wxyz[1]), np.float64(hmd_rot_wxyz[2]), np.float64(hmd_rot_wxyz[3]),
        conn, fresh, sq, sa,
        has_l, lhx, lhy, lhz,
        has_r, rhx, rhy, rhz,
        allow_backstep_reset,
    )
    if ok:
        i64[SW_I64_LAST_SKEL_NS] = now_ns
    return ok


@njit(nogil=True, cache=True)
def live_swap_snapshot_njit(
    sw: LiveSwapState,
    now_s: float = math.nan,
    min_eval_interval_s: float = 0.0,
    min_motion_frames: int = 400,
    y_floor_m: float = 0.0,
) -> int:
    i64, f64, u8 = sw.i64, sw.f64, sw.u8
    if u8[SW_U8_IS_DISMISSED] != 0:
        return 0
    ts = (f64[SW_F64_LAST_INGEST_S] if i64[SW_I64_COUNT] > 0 else 0.0) if math.isnan(now_s) else now_s
    qm = int(i64[SW_I64_Q_MASK])
    if (qm & (qm - 1)) != 0:
        u8[SW_U8_ACTIVE_ALERT] = np.uint8(0)
        u8[SW_U8_CLEAR_ALERT_PENDING] = np.uint8(1)
        f64[SW_F64_LAST_EVAL_S] = ts
        return 0
    cnt = int(i64[SW_I64_COUNT])
    mot = int(i64[SW_I64_MOT_COUNT])
    if (f64[SW_F64_LAST_EVAL_S] > -1e8 and (ts - f64[SW_F64_LAST_EVAL_S]) < min_eval_interval_s) or cnt < min_motion_frames or mot < min_motion_frames:
        return 0
    seq = int(i64[SW_I64_RING_SEQ])
    ep = int(i64[SW_I64_STATE_GEN])
    if i64[SW_I64_LAST_EVAL_EPOCH] == ep and i64[SW_I64_LAST_EVAL_SEQ] == seq and f64[SW_F64_LAST_EVAL_FLOOR_Y] == y_floor_m:
        f64[SW_F64_LAST_EVAL_S] = ts
        return 0
    f64[SW_F64_LAST_EVAL_S] = ts
    n = cnt
    s0 = 0 if n < _CAP else int(i64[SW_I64_HEAD])
    n1 = n if n < (_CAP - s0) else (_CAP - s0)
    n2 = n - n1
    sw.eval_t[:n1] = sw.r_t[s0 : s0 + n1]
    sw.eval_ph[: n1 * 3] = sw.r_ph[s0 * 3 : (s0 + n1) * 3]
    sw.eval_hq[: n1 * 4] = sw.r_hq[s0 * 4 : (s0 + n1) * 4]
    sw.eval_cm[:n1] = sw.r_cm[s0 : s0 + n1]
    sw.eval_fm[:n1] = sw.r_fm[s0 : s0 + n1]
    sw.eval_q[: n1 * 36] = sw.r_q[s0 * 36 : (s0 + n1) * 36]
    sw.eval_a[: n1 * 27] = sw.r_a[s0 * 27 : (s0 + n1) * 27]
    sw.eval_hl[:n1] = sw.r_hl[s0 : s0 + n1]
    sw.eval_pl[: n1 * 3] = sw.r_pl[s0 * 3 : (s0 + n1) * 3]
    sw.eval_hr[:n1] = sw.r_hr[s0 : s0 + n1]
    sw.eval_pr[: n1 * 3] = sw.r_pr[s0 * 3 : (s0 + n1) * 3]
    if n2 > 0:
        sw.eval_t[n1:n] = sw.r_t[:n2]
        sw.eval_ph[n1 * 3 : n * 3] = sw.r_ph[: n2 * 3]
        sw.eval_hq[n1 * 4 : n * 4] = sw.r_hq[: n2 * 4]
        sw.eval_cm[n1:n] = sw.r_cm[:n2]
        sw.eval_fm[n1:n] = sw.r_fm[:n2]
        sw.eval_q[n1 * 36 : n * 36] = sw.r_q[: n2 * 36]
        sw.eval_a[n1 * 27 : n * 27] = sw.r_a[: n2 * 27]
        sw.eval_hl[n1:n] = sw.r_hl[:n2]
        sw.eval_pl[n1 * 3 : n * 3] = sw.r_pl[: n2 * 3]
        sw.eval_hr[n1:n] = sw.r_hr[:n2]
        sw.eval_pr[n1 * 3 : n * 3] = sw.r_pr[: n2 * 3]
    i64[SW_I64_SNAP_N] = n
    i64[SW_I64_SNAP_SEQ] = seq
    i64[SW_I64_SNAP_EPOCH] = ep
    i64[SW_I64_SNAP_QMASK] = qm
    f64[SW_F64_SNAP_NOW_S] = ts
    f64[SW_F64_SNAP_FLOOR_Y] = y_floor_m
    return n


@njit(nogil=True, cache=True)
def _apply_slot_rz_op_njit(n: int, slot: int, op: int, q_eval: np.ndarray, bak_a: np.ndarray, a_eval: np.ndarray) -> None:
    q_off, a_off = slot * 4, slot * 3
    for i in range(n):
        b3 = i * 3; ax, ay, az = np.float64(bak_a[b3]), np.float64(bak_a[b3 + 1]), np.float64(bak_a[b3 + 2])
        qi, ai = i * 36 + q_off, i * 27 + a_off
        qw, qx, qy, qz = q_eval[qi], q_eval[qi + 1], q_eval[qi + 2], q_eval[qi + 3]
        qn2 = qx * qx + qy * qy + qz * qz + qw * qw
        if math.isfinite(qn2) and qn2 > 1e-12 and math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az):
            inv = 1.0 / math.sqrt(qn2); nqx, nqy, nqz, nqw = qx * inv, qy * inv, qz * inv, qw * inv
            ix, iy, iz = -nqx, -nqy, -nqz
            t1x, t1y, t1z = 2.0 * (iy * az - iz * ay), 2.0 * (iz * ax - ix * az), 2.0 * (ix * ay - iy * ax)
            sx, sy, sz = ax + nqw * t1x + (iy * t1z - iz * t1y), ay + nqw * t1y + (iz * t1x - ix * t1z), az + nqw * t1z + (ix * t1y - iy * t1x)
            rx, ry = (-sx, -sy) if op == 2 else ((-sy, sx) if op == 1 else (sy, -sx))
            t2x, t2y, t2z = 2.0 * (nqy * sz - nqz * ry), 2.0 * (nqz * rx - nqx * sz), 2.0 * (nqx * ry - nqy * rx)
            a_eval[ai] = np.float32(rx + nqw * t2x + (nqy * t2z - nqz * t2y))
            a_eval[ai + 1] = np.float32(ry + nqw * t2y + (nqz * t2x - nqx * t2z))
            a_eval[ai + 2] = np.float32(sz + nqw * t2z + (nqx * t2y - nqy * t2x))
        else:
            a_eval[ai], a_eval[ai + 1], a_eval[ai + 2] = ax, ay, az


class AtomicLong:
    __slots__ = ("_lock", "_val")
    def __init__(self, initial: int = 0) -> None: self._lock, self._val = threading.Lock(), int(initial)
    def get(self) -> int:
        with self._lock: return self._val
    def set(self, v: int) -> None:
        with self._lock: self._val = int(v)
    def addAndGet(self, d: int) -> int:
        with self._lock: self._val += int(d); return self._val
    def incrementAndGet(self) -> int: return self.addAndGet(1)


def _is_live(t: Any) -> bool: return t is not None and bool(getattr(t, "send_data", False) or getattr(getattr(t, "status", None), "send_data", False) or getattr(getattr(t, "status", None), "sendData", False))
def _is_ext6(t: Any) -> bool: return bool(getattr(t, "is_external_6dof", getattr(t, "isExternal6DofOpticalFlag", False)))
def _is_phys_imu_acc(t: Any) -> bool: return bool(t.isPhysicalImuWithAccelFlag) if hasattr(t, "isPhysicalImuWithAccelFlag") else bool((not getattr(t, "is_internal", False)) and (not getattr(t, "is_hmd", False)) and getattr(t, "is_imu", False) and getattr(t, "has_rot", False) and getattr(t, "has_acc", False))
def _hard_age_ms(t: Any) -> float: fn = getattr(t, "hard_packet_age_ms", getattr(t, "hardPacketAgeMs", None)); return float(fn()) if callable(fn) else 50.0
def _vec3_xyz(v: Any) -> tuple[float, float, float]: return (float(v[0]), float(v[1]), float(v[2])) if isinstance(v, np.ndarray) else (float(v.x), float(v.y), float(v.z))
def fillSkeletonTrackers(skeleton: Any, dst: list[Any]) -> None:
    pt = getattr(skeleton, "pos_trackers", None)
    if pt is not None: h, w, c = pt[6], pt[5], pt[4]; dst[:] = (h if h is not None else w, w if h is not None else None, c if c is not None else pt[3], pt[7], pt[8], pt[9], pt[10], pt[15], pt[16])
    else: h, w, c = skeleton.hipTracker, skeleton.waistTracker, skeleton.chestTracker; dst[:] = (h if h is not None else w, w if h is not None else None, c if c is not None else skeleton.upperChestTracker, skeleton.leftUpperLegTracker, skeleton.rightUpperLegTracker, skeleton.leftLowerLegTracker, skeleton.rightLowerLegTracker, skeleton.leftUpperArmTracker, skeleton.rightUpperArmTracker)
def getSkeletonTrackers(skeleton: Any) -> list[Any]: dst: list[Any] = [None] * _NUM_IMUS; fillSkeletonTrackers(skeleton, dst); return dst


def applySwapToSkeleton(skeleton: Any, roleA: int, roleB: int, allTrackers: Optional[Sequence[Any]] = None) -> bool:
    if not (0 <= roleA < _NUM_IMUS and 0 <= roleB < _NUM_IMUS) or roleA == roleB: return False
    trs = getSkeletonTrackers(skeleton); ta, tb = trs[roleA], trs[roleB]
    if ta is None or tb is None or ta is tb or not (_is_live(ta) and _is_live(tb) and _is_phys_imu_acc(ta) and _is_phys_imu_acc(tb)): return False
    if hasattr(ta, "trackerPosition"): ta.trackerPosition, tb.trackerPosition = tb.trackerPosition, ta.trackerPosition
    else: ta.position, tb.position = tb.position, ta.position
    srv = getattr(getattr(skeleton, "humanPoseManager", None), "server", None)
    fb = getattr(getattr(skeleton, "highRateRecorder", None), "fallbackTrackersOverride", getattr(skeleton, "fallback_trackers_override", None))
    sync_list: Sequence[Any] = allTrackers if allTrackers is not None else (srv.allTrackers if (srv is not None and getattr(srv, "allTrackers", None) is not None) else (fb if fb is not None else list({id(tr): tr for tr in list(getattr(skeleton, "pos_trackers", None) or [getattr(skeleton, a, None) for a in _LEGACY_SYNC]) + [ta, tb] if tr is not None}.values())))
    set_fn = getattr(skeleton, "setTrackersFromList", getattr(skeleton, "set_trackers", None))
    if callable(set_fn): set_fn(sync_list)
    if srv is not None:
        cfg = getattr(srv, "configManager", None)
        for fn in (getattr(getattr(srv, "humanPoseManager", None), "trackerUpdated", None), getattr(getattr(cfg, "vrConfig", None), "writeTrackerConfig", None)):
            if callable(fn): fn(ta); fn(tb)
        for fn in (getattr(srv, "refreshTrackersDriftCompensationEnabled", None) if cfg is not None else None, getattr(cfg, "saveConfig", None) if cfg is not None else None, getattr(srv, "updateSkeletonModel", None)):
            if callable(fn): fn()
    return True


@dataclass(frozen=True, slots=True)
class LiveSwapSnapshot:
    sampleCount: int; motionSampleCount: int; isDismissed: bool; activeAlert: Optional[SwapAlert]
    quarantinedSlotMask: int; hasAllocatedWorkspace: bool; ringSeq: int; stateGen: int


class LiveSwapMonitor:
    CAP, NUM_TRACKERS, STALE_IMU_NS, DEFAULT_MIN_DT_S, DEFAULT_MIN_EVAL_INTERVAL_S, DEFAULT_MIN_MOTION_FRAMES = _CAP, _NUM_IMUS, _STALE_IMU_NS, 0.024, 5.0, 400
    DEFAULT_PACE_BUDGET_NS, DEFAULT_PACE_PARK_NS, DEFAULT_PACE_CHECK_STRIDE, CORE_MASK_6T = 400_000, 6_000_000, 1, _CORE_MASK_6T
    SNR_LR_ALERT, W_SIGNED_ALERT_CM, TREE_GAP_ALERT, NORM_RES_DROP_ALERT, STRONG_TREE_GAP_ALERT, STRONG_NORM_RES_DROP_ALERT, HIP_WAIST_GAP_ALERT, SNR_UA_ALERT, W_UA_ALERT_CM = 15.0, 8.0, 0.45, 0.15, 1.50, 0.08, 0.35, 20.0, 12.0
    __slots__ = (
        "state", "_scratch_tr", "_tmp_q4", "_tmp_a3", "_tmp_hp", "_tmp_hq", "_tmp_lh", "_tmp_rh",
        "_tmp_imu_valid", "_tmp_imu_pol", "_tmp_imu_ns", "_tmp_imu_age", "_tmp_imu_q", "_tmp_imu_a",
        "_hand_cache", "_ring_lock", "_eval_lock", "_ws", "_ws_rel_req", "_eval_pacer",
        "_state_gen", "_active_alert",
    )

    def __init__(self, minDtS: float = DEFAULT_MIN_DT_S) -> None:
        self.state: LiveSwapState = make_live_swap_state(float(minDtS))
        self._scratch_tr = [None] * 9
        self._tmp_q4 = np.zeros(4, dtype=np.float64)
        self._tmp_a3 = np.zeros(3, dtype=np.float64)
        self._tmp_hp = np.zeros(3, dtype=np.float64)
        self._tmp_hq = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
        self._tmp_lh = np.zeros(3, dtype=np.float64)
        self._tmp_rh = np.zeros(3, dtype=np.float64)
        self._tmp_imu_valid = np.zeros(9, dtype=np.uint8)
        self._tmp_imu_pol = np.zeros(9, dtype=np.uint8)
        self._tmp_imu_ns = np.zeros(9, dtype=np.int64)
        self._tmp_imu_age = np.zeros(9, dtype=np.float64)
        self._tmp_imu_q = np.zeros((9, 4), dtype=np.float64)
        self._tmp_imu_a = np.zeros((9, 3), dtype=np.float64)
        self._hand_cache = HandFallbackCache()
        self._ring_lock, self._eval_lock = threading.RLock(), threading.RLock()
        self._ws: Optional[EvalWorkspace] = None
        self._ws_rel_req = False
        self._eval_pacer: Any = None
        self._state_gen = AtomicLong(0)
        self._active_alert: Optional[SwapAlert] = None

    isDismissed = is_dismissed = property(lambda self: bool(self.state.u8[SW_U8_IS_DISMISSED]))
    activeAlert = active_alert = property(lambda self: None if self.state.u8[SW_U8_CLEAR_ALERT_PENDING] != 0 else self._active_alert)
    sampleCount = sample_count = property(lambda self: int(self.state.i64[SW_I64_COUNT]))
    motionSampleCount = motion_sample_count = property(lambda self: int(self.state.i64[SW_I64_MOT_COUNT]))

    @property
    def evalPacer(self) -> Any:
        if self._eval_pacer is None:
            from .cooperative_pacer import CooperativePacer
            self._eval_pacer = CooperativePacer(budgetNs=self.DEFAULT_PACE_BUDGET_NS, parkNs=self.DEFAULT_PACE_PARK_NS, checkStride=self.DEFAULT_PACE_CHECK_STRIDE)
        return self._eval_pacer

    def hasAllocatedWorkspace(self) -> bool: return self._ws is not None

    def snapshot(self) -> LiveSwapSnapshot:
        with self._ring_lock:
            st = self.state; i64, u8 = st.i64, st.u8
            al = None if u8[SW_U8_CLEAR_ALERT_PENDING] != 0 else self._active_alert
            return LiveSwapSnapshot(int(i64[SW_I64_COUNT]), int(i64[SW_I64_MOT_COUNT]), bool(u8[SW_U8_IS_DISMISSED]), al, int(i64[SW_I64_Q_MASK]), self._ws is not None, int(i64[SW_I64_RING_SEQ]), int(i64[SW_I64_STATE_GEN]))

    def releaseWorkspace(self) -> None:
        self._ws_rel_req = True
        with self._eval_lock: self._ws = None; self._ws_rel_req = False

    def _try_release_ws_nb(self) -> None:
        self._ws_rel_req = True
        if self._eval_lock.acquire(blocking=False):
            try: self._ws = None; self._ws_rel_req = False
            finally: self._eval_lock.release()

    def _sync_clear_locked(self) -> None:
        if self.state.u8[SW_U8_CLEAR_ALERT_PENDING] != 0:
            self._active_alert = None
            self.state.u8[SW_U8_CLEAR_ALERT_PENDING] = np.uint8(0)
            self._state_gen.set(int(self.state.i64[SW_I64_STATE_GEN]))

    def _reset_locked(self) -> None:
        live_swap_reset_njit(self.state)
        self._active_alert = None
        self.state.u8[SW_U8_CLEAR_ALERT_PENDING] = np.uint8(0)
        self._state_gen.set(int(self.state.i64[SW_I64_STATE_GEN]))
        self._hand_cache.clear()

    def reset(self) -> None:
        with self._ring_lock: self._reset_locked()
        self._try_release_ws_nb()

    def dismiss(self) -> None:
        with self._ring_lock:
            live_swap_dismiss_njit(self.state)
            self._active_alert = None
            self.state.u8[SW_U8_CLEAR_ALERT_PENDING] = np.uint8(0)
            self._state_gen.set(int(self.state.i64[SW_I64_STATE_GEN]))
        self._try_release_ws_nb()

    def on_mounting_reset(self, yaw_reset_included: bool = False) -> None: self.reset()

    def on_pause_tracking(self) -> None:
        with self._ring_lock:
            live_swap_flush_ring_njit(self.state)
            self._state_gen.set(int(self.state.i64[SW_I64_STATE_GEN]))
            self._hand_cache.clear()

    def set_paused_for_tracking(self, paused: bool) -> None:
        self.on_pause_tracking()

    def on_unpause_tracking(self) -> None:
        self.on_pause_tracking()

    def _noop(self, *_: Any, **__: Any) -> None: pass

    def ingestSample(self, *args: Any, **kwargs: Any) -> bool:
        return (self._ingest_arrays if ("ph" in kwargs or "hmdRot" in kwargs or "handPosL" in kwargs or "handPosR" in kwargs or (len(args) >= 2 and not isinstance(args[1], (int, float, np.floating, np.integer)))) else self._ingest_scalars)(*args, **kwargs)

    def _ingest_scalars(self, tSec: float, phX: float, phY: float, phZ: float, qhW: float, qhX: float, qhY: float, qhZ: float, connMask: int, freshMask: int, qRaw36: Any, aRaw27: Any, hasHandL: bool = False, lhX: float = 0.0, lhY: float = 0.0, lhZ: float = 0.0, hasHandR: bool = False, rhX: float = 0.0, rhY: float = 0.0, rhZ: float = 0.0) -> bool:
        with self._ring_lock: return self._ingest_locked(float(tSec), float(phX), float(phY), float(phZ), float(qhW), float(qhX), float(qhY), float(qhZ), int(connMask), int(freshMask), qRaw36, aRaw27, bool(hasHandL), float(lhX), float(lhY), float(lhZ), bool(hasHandR), float(rhX), float(rhY), float(rhZ))

    def _ingest_arrays(self, tSec: float, ph: Any, hmdRot: Any, connMask: int, freshMask: int, qRaw36: Any, aRaw27: Any, hasHandL: bool = False, handPosL: Any = None, hasHandR: bool = False, handPosR: Any = None) -> bool:
        if len(ph) < 3 or len(hmdRot) < 4: return False
        lo, ro = bool(hasHandL) and handPosL is not None and len(handPosL) >= 3, bool(hasHandR) and handPosR is not None and len(handPosR) >= 3
        with self._ring_lock: return self._ingest_locked(float(tSec), float(ph[0]), float(ph[1]), float(ph[2]), float(hmdRot[0]), float(hmdRot[1]), float(hmdRot[2]), float(hmdRot[3]), int(connMask), int(freshMask), qRaw36, aRaw27, lo, float(handPosL[0]) if lo else 0.0, float(handPosL[1]) if lo else 0.0, float(handPosL[2]) if lo else 0.0, ro, float(handPosR[0]) if ro else 0.0, float(handPosR[1]) if ro else 0.0, float(handPosR[2]) if ro else 0.0)

    def _ingest_locked(self, t_s: float, ph_x: float, ph_y: float, ph_z: float, qh_w: float, qh_x: float, qh_y: float, qh_z: float, conn: int, fresh: int, q36_in: Any, a27_in: Any, has_l: bool, lh_x: float, lh_y: float, lh_z: float, has_r: bool, rh_x: float, rh_y: float, rh_z: float) -> bool:
        if (not math.isfinite(t_s)) or len(q36_in) < 36 or len(a27_in) < 27: return False
        st = self.state
        q36 = q36_in if (isinstance(q36_in, np.ndarray) and q36_in.dtype == np.float64 and q36_in.ndim == 1 and q36_in.flags.c_contiguous) else st.sq
        a27 = a27_in if (isinstance(a27_in, np.ndarray) and a27_in.dtype == np.float64 and a27_in.ndim == 1 and a27_in.flags.c_contiguous) else st.sa
        if q36 is not q36_in: st.sq[:] = q36_in[:36]
        if a27 is not a27_in: st.sa[:] = a27_in[:27]
        ok = bool(live_swap_ingest_sample_njit(st, t_s, ph_x, ph_y, ph_z, qh_w, qh_x, qh_y, qh_z, conn, fresh, q36, a27, has_l, lh_x, lh_y, lh_z, has_r, rh_x, rh_y, rh_z))
        if st.u8[SW_U8_CLEAR_ALERT_PENDING] != 0:
            self._sync_clear_locked()
            self._hand_cache.clear()
        return ok

    def ingestFromSkeleton(self, skeleton: Any, nowNs: Optional[int] = None) -> bool:
        t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        st = self.state; i64 = st.i64
        last_sk = int(i64[SW_I64_LAST_SKEL_NS])
        if last_sk != 0 and (t_ns - last_sk) < int(i64[SW_I64_MIN_DT_NS]): return False
        with self._ring_lock:
            last_sk = int(i64[SW_I64_LAST_SKEL_NS])
            if last_sk != 0 and (t_ns - last_sk) < int(i64[SW_I64_MIN_DT_NS]): return False
            hd = getattr(skeleton, "head_tracker", getattr(skeleton, "headTracker", None))
            htk = int(getattr(hd, "last_data_tick_ns", getattr(hd, "lastDataTickNs", 0))) if hd is not None else 0
            hmd_ok = hd is not None and _is_live(hd) and bool(getattr(hd, "has_pos", getattr(hd, "hasPosition", False))) and bool(getattr(hd, "has_rot", getattr(hd, "hasRotation", False)))
            if (not hmd_ok) or (htk != 0 and (t_ns - htk) > _STALE_IMU_NS): return False
            fillSkeletonTrackers(skeleton, self._scratch_tr); self._hand_cache.resolve(skeleton, t_ns)
            lh, rh = (self._hand_cache.resolved_l or getattr(skeleton, "leftHandTracker", None)), (self._hand_cache.resolved_r or getattr(skeleton, "rightHandTracker", None))
            iv, ip, ins, iage, iq, ia = self._tmp_imu_valid, self._tmp_imu_pol, self._tmp_imu_ns, self._tmp_imu_age, self._tmp_imu_q, self._tmp_imu_a
            for k, tr in enumerate(self._scratch_tr):
                if tr is not None and hasattr(tr, "raw_rot"):
                    if tr.send_data and (not tr.is_external_6dof) and tr.is_imu and tr.has_rot and tr.has_acc and (not tr.is_internal) and (not tr.is_hmd):
                        iv[k] = 1
                        ip[k] = 1 if tr.accel_polarity_trusted else 0
                        ins[k] = tr.last_data_tick_ns; iage[k] = float(tr.hard_packet_age_ms())
                        qr = tr.raw_rot; ac = tr.get_reference_adjusted_accel(self._tmp_a3) if tr.allow_reset else tr.acc
                        iq[k, 0], iq[k, 1], iq[k, 2], iq[k, 3] = qr[0], qr[1], qr[2], qr[3]
                        ia[k, 0], ia[k, 1], ia[k, 2] = ac[0], ac[1], ac[2]
                        continue
                elif tr is not None and _is_live(tr) and (not _is_ext6(tr)) and _is_phys_imu_acc(tr):
                    iv[k] = 1
                    ip[k] = 1 if getattr(tr, "accelPolarityTrusted", True) else 0
                    ins[k] = int(getattr(tr, "lastDataTickNs", 0)); iage[k] = _hard_age_ms(tr)
                    qr, ac = tr.getRawRotation(), tr.getAcceleration()
                    iq[k, 0], iq[k, 1], iq[k, 2], iq[k, 3] = qr.w, qr.x, qr.y, qr.z
                    ia[k, 0], ia[k, 1], ia[k, 2] = ac.x, ac.y, ac.z
                    continue
                iv[k] = 0; ip[k] = 0
            px, py, pz = _vec3_xyz(hd.pos if hasattr(hd, "pos") else hd.position)
            self._tmp_hp[0], self._tmp_hp[1], self._tmp_hp[2] = px, py, pz
            qh = hd.get_adjusted_rot(self._tmp_q4) if hasattr(hd, "get_adjusted_rot") else hd.getRotation()
            if isinstance(qh, np.ndarray):
                self._tmp_hq[0], self._tmp_hq[1], self._tmp_hq[2], self._tmp_hq[3] = float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3])
            else:
                self._tmp_hq[0], self._tmp_hq[1], self._tmp_hq[2], self._tmp_hq[3] = float(qh.w), float(qh.x), float(qh.y), float(qh.z)
            hl = _is_live(lh) and bool(getattr(lh, "has_pos", getattr(lh, "hasPosition", False)))
            hr = _is_live(rh) and bool(getattr(rh, "has_pos", getattr(rh, "hasPosition", False)))
            if hl: self._tmp_lh[0], self._tmp_lh[1], self._tmp_lh[2] = _vec3_xyz(lh.pos if hasattr(lh, "pos") else lh.position)
            if hr: self._tmp_rh[0], self._tmp_rh[1], self._tmp_rh[2] = _vec3_xyz(rh.pos if hasattr(rh, "pos") else rh.position)
            ok = bool(live_swap_ingest_njit(st, t_ns, True, htk, self._tmp_hp, self._tmp_hq, iv, ip, ins, iage, iq, ia, hl, self._tmp_lh, hr, self._tmp_rh))
            if st.u8[SW_U8_CLEAR_ALERT_PENDING] != 0:
                self._sync_clear_locked()
                self._hand_cache.clear()
            return ok

    def _eval_soa(self, n: int, yf: float, ws: EvalWorkspace, pacer: Any, ep: int) -> Any:
        st = self.state
        return BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(
            n=n, tSec=st.eval_t, ph=st.eval_ph, hmdRot=st.eval_hq,
            connMask=st.eval_cm, freshMask=st.eval_fm, qRaw=st.eval_q, aRaw=st.eval_a,
            hasHandL=st.eval_hl, handPosL=st.eval_pl, hasHandR=st.eval_hr, handPosR=st.eval_pr,
            yFloorM=yf, workspace=ws, pacer=pacer, paceEpoch=ep,
            paceEpochSource=self._state_gen if pacer is not None else None,
        )

    def _eval_snapshot_locked(
        self,
        n: int,
        yf: float,
        now_s: float,
        qm: int,
        seq: int,
        ep: int,
        pace: bool,
        commit: bool,
    ) -> Optional[SwapAlert]:
        """Run swap verification strictly on self.state.eval_* (caller holds self._eval_lock)."""
        st = self.state
        ws = self._ws if self._ws is not None else EvalWorkspace(self.CAP); self._ws = ws
        pacer = self.evalPacer if pace else None
        if pacer is not None:
            if self._state_gen.get() != ep and int(st.i64[SW_I64_STATE_GEN]) == ep:
                self._state_gen.set(ep)
            pacer.beginPass(ep)
        cand_alert, det, aborted = None, None, False
        q_slot = -1
        if qm != 0 and (qm & (qm - 1)) == 0:
            for s in range(_NUM_IMUS):
                if (qm & (1 << s)) != 0:
                    q_slot = s
                    break
        q_bak_view = None
        ea2_q = None
        try:
            if q_slot >= 0:
                ws.ensureFull(n)
                bak_q = ws.polBackupSlotQ
                ea2_q = st.eval_a[: n * 27].reshape(n, 27)
                q_bak_view = bak_q[: n * 3].reshape(n, 3)
                q_off = q_slot * 3
                q_bak_view[:] = ea2_q[:, q_off : q_off + 3]
                best_det = self._eval_soa(n, yf, ws, pacer, ep)
                best_op = 0
                best_sc = float(best_det.autoId.treeScore) if (best_det is not None and best_det.autoId.ok and math.isfinite(best_det.autoId.treeScore)) else -1e18
                for op in (2, 1, 3):
                    if pacer is not None and pacer.shouldAbort(self._state_gen):
                        best_det = None
                        break
                    _apply_slot_rz_op_njit(n, q_slot, op, st.eval_q, bak_q, st.eval_a)
                    alt_d = self._eval_soa(n, yf, ws, pacer, ep)
                    if alt_d is None:
                        best_det = None
                        break
                    if alt_d.autoId.ok and math.isfinite(alt_d.autoId.treeScore) and float(alt_d.autoId.treeScore) > best_sc + 0.15:
                        best_sc = float(alt_d.autoId.treeScore)
                        best_op = op
                        best_det = alt_d
                if best_op == 0:
                    ea2_q[:, q_off : q_off + 3] = q_bak_view
                else:
                    _apply_slot_rz_op_njit(n, q_slot, best_op, st.eval_q, bak_q, st.eval_a)
                det = best_det
            else:
                det = self._eval_soa(n, yf, ws, pacer, ep)
            aborted = pacer is not None and pacer.shouldAbort(self._state_gen)
            if det is not None and not aborted:
                res = det.autoId
                cands = list(res.swapCandidates) if (qm == 0 or not res.swapCandidates) else [c for c in res.swapCandidates if (qm & ((1 << c.roleA) | (1 << c.roleB))) == 0]
                if res.ok and cands:
                    has_lr, has_ua = any(c.roleA == 3 and c.roleB == 4 for c in cands), any(c.roleA == 7 and c.roleB == 8 for c in cands)
                    lr_f = res.snrLr >= self.SNR_LR_ALERT and res.wSignedCm < -self.W_SIGNED_ALERT_CM and has_lr
                    ua_f = res.snrUa >= self.SNR_UA_ALERT and res.wUaCm < -self.W_UA_ALERT_CM and has_ua
                    eff_gap = float(cands[0].gapScore) if qm != 0 else float(det.bestTreeGap)
                    tr_f = (eff_gap >= self.TREE_GAP_ALERT and det.bestNormResDrop >= self.NORM_RES_DROP_ALERT) or (eff_gap >= self.STRONG_TREE_GAP_ALERT and det.bestNormResDrop >= self.STRONG_NORM_RES_DROP_ALERT)
                    ha_f = has_ua and res.snrLr >= 12.0 and det.bestNormResDrop >= self.STRONG_NORM_RES_DROP_ALERT
                    hw_f = any(c.roleA == 0 and c.roleB == 1 and c.gapScore >= self.HIP_WAIST_GAP_ALERT for c in cands)
                    if lr_f or ua_f or tr_f or ha_f or hw_f:
                        pri = cands[0]; is_pol = self._is_explained_by_polarity(n, yf, ws, pacer, ep, det, pri, lr_f, ua_f)
                        aborted = pacer is not None and pacer.shouldAbort(self._state_gen)
                        if not (aborted or is_pol):
                            cand_alert = SwapAlert(cands, pri, f"Possible tracker swap detected: {pri.label}", now_s, float(res.snrLr), float(res.wSignedCm), float(res.snrUa), float(res.wUaCm), eff_gap)
        finally:
            if q_slot >= 0 and ea2_q is not None and q_bak_view is not None:
                ea2_q[:, q_slot * 3 : q_slot * 3 + 3] = q_bak_view
            if pacer is not None: pacer.endPass()
        if not commit:
            return None if (det is None or aborted) else cand_alert
        with self._ring_lock:
            if int(st.i64[SW_I64_STATE_GEN]) != ep or st.u8[SW_U8_IS_DISMISSED] != 0:
                return None
            if not aborted:
                st.i64[SW_I64_LAST_EVAL_EPOCH] = ep
                st.i64[SW_I64_LAST_EVAL_SEQ] = seq
                st.f64[SW_F64_LAST_EVAL_FLOOR_Y] = yf
            if det is None or aborted:
                return self._active_alert
            self._active_alert = cand_alert
            st.u8[SW_U8_ACTIVE_ALERT] = np.uint8(1 if cand_alert is not None else 0)
            st.u8[SW_U8_CLEAR_ALERT_PENDING] = np.uint8(0)
            return cand_alert

    def evaluate_snapshot_arrays(
        self,
        n: Optional[int] = None,
        y_floor_m: Optional[float] = None,
        now_s: Optional[float] = None,
        q_mask: Optional[int] = None,
        snap_seq: Optional[int] = None,
        snap_epoch: Optional[int] = None,
        pace_enabled: bool = False,
        commit: bool = True,
    ) -> Optional[SwapAlert]:
        """Thread-3 entrypoint: evaluates self.state.eval_* without touching live ring r_*."""
        st = self.state
        ni = int(st.i64[SW_I64_SNAP_N]) if n is None else int(n)
        if ni <= 0:
            if commit and st.u8[SW_U8_CLEAR_ALERT_PENDING] != 0:
                with self._ring_lock: self._sync_clear_locked()
            return None
        yf = float(st.f64[SW_F64_SNAP_FLOOR_Y]) if y_floor_m is None else float(y_floor_m)
        ts = float(st.f64[SW_F64_SNAP_NOW_S]) if now_s is None else float(now_s)
        qm = int(st.i64[SW_I64_SNAP_QMASK]) if q_mask is None else int(q_mask)
        seq = int(st.i64[SW_I64_SNAP_SEQ]) if snap_seq is None else int(snap_seq)
        ep = int(st.i64[SW_I64_SNAP_EPOCH]) if snap_epoch is None else int(snap_epoch)
        self._eval_lock.acquire()
        try:
            return self._eval_snapshot_locked(ni, yf, ts, qm, seq, ep, bool(pace_enabled), bool(commit))
        finally:
            if self._ws_rel_req or st.u8[SW_U8_IS_DISMISSED] != 0: self._ws = None; self._ws_rel_req = False
            self._eval_lock.release()
            if self._ws_rel_req: self._try_release_ws_nb()

    def evaluateNow(self, nowS: Optional[float] = None, minMotionFrames: int = DEFAULT_MIN_MOTION_FRAMES, yFloorM: float = 0.0, paceEnabled: bool = False) -> Optional[SwapAlert]:
        st = self.state
        ts = (float(st.f64[SW_F64_LAST_INGEST_S]) if int(st.i64[SW_I64_COUNT]) > 0 else 0.0) if nowS is None else float(nowS)
        return self.evaluateIfDue(ts, 0.0, minMotionFrames, yFloorM, paceEnabled)

    def evaluateIfDue(self, nowS: float, minEvalIntervalS: float = DEFAULT_MIN_EVAL_INTERVAL_S, minMotionFrames: int = DEFAULT_MIN_MOTION_FRAMES, yFloorM: float = 0.0, paceEnabled: bool = False) -> Optional[SwapAlert]:
        now_s, min_iv, min_m, yf, pace = float(nowS), float(minEvalIntervalS), int(minMotionFrames), float(yFloorM), bool(paceEnabled)
        st = self.state
        self._eval_lock.acquire()
        try:
            with self._ring_lock:
                if st.u8[SW_U8_IS_DISMISSED] != 0:
                    self._ws = None; self._ws_rel_req = False; self._active_alert = None; st.u8[SW_U8_ACTIVE_ALERT] = np.uint8(0); return None
                n = int(live_swap_snapshot_njit(st, now_s, min_iv, min_m, yf))
                if n <= 0:
                    if st.u8[SW_U8_CLEAR_ALERT_PENDING] != 0:
                        self._sync_clear_locked(); return None
                    return self._active_alert
                qm = int(st.i64[SW_I64_SNAP_QMASK])
                seq = int(st.i64[SW_I64_SNAP_SEQ])
                ep = int(st.i64[SW_I64_SNAP_EPOCH])
            return self._eval_snapshot_locked(n, yf, now_s, qm, seq, ep, pace, commit=True)
        finally:
            if self._ws_rel_req or st.u8[SW_U8_IS_DISMISSED] != 0: self._ws = None; self._ws_rel_req = False
            self._eval_lock.release()
            if self._ws_rel_req: self._try_release_ws_nb()

    def applySwap(self, skeleton: Any, alert: Optional[SwapAlert] = None, allTrackers: Optional[Sequence[Any]] = None) -> bool:
        use = self.activeAlert if alert is None else alert
        if use is None or not applySwapToSkeleton(skeleton, int(use.primary.roleA), int(use.primary.roleB), allTrackers): return False
        self.reset(); return True

    def _is_explained_by_polarity(self, n: int, yf: float, ws: EvalWorkspace, pacer: Any, ep: int, det: Any, pri: SwapCandidate, lr_f: bool, ua_f: bool) -> bool:
        sc0, ra, rb = float(det.assignedTreeScore), int(pri.roleA), int(pri.roleB)
        if (not math.isfinite(sc0)) or not (0 <= ra < _NUM_IMUS and 0 <= rb < _NUM_IMUS): return False
        sc_sw, st = sc0 + float(pri.gapScore), self.state; ws.ensureFull(n); bak = ws.polBackupSlotA
        ea2, b2 = st.eval_a[: n * 27].reshape(n, 27), bak[: n * 3].reshape(n, 3)
        for slot in ((ra,) if rb == ra else (ra, rb)):
            off = slot * 3; b2[:] = ea2[:, off : off + 3]
            try:
                for op in (2, 1, 3):
                    _apply_slot_rz_op_njit(n, slot, op, st.eval_q, bak, st.eval_a); alt = self._eval_soa(n, yf, ws, pacer, ep)
                    if alt is None: return False
                    sc_a = float(alt.assignedTreeScore)
                    if (not alt.autoId.ok) or (not math.isfinite(sc_a)) or (sc_a - sc0) < 0.35 or sc_a < (sc_sw - 0.15) or any((c.roleA == ra and c.roleB == rb) or (c.roleA == rb and c.roleB == ra) for c in alt.autoId.swapCandidates) or (lr_f and alt.autoId.snrLr >= self.SNR_LR_ALERT and alt.autoId.wSignedCm < -self.W_SIGNED_ALERT_CM) or (ua_f and alt.autoId.snrUa >= self.SNR_UA_ALERT and alt.autoId.wUaCm < -self.W_UA_ALERT_CM): continue
                    return True
            finally: ea2[:, off : off + 3] = b2
        return False

    ingest = ingest_from_skeleton = ingestFromSkeleton
    ingest_sample, evaluate_if_due, evaluate_now, apply_swap, release_workspace, has_allocated_workspace = ingestSample, evaluateIfDue, evaluateNow, applySwap, releaseWorkspace, hasAllocatedWorkspace
    evaluateSnapshotArrays = evaluate_snapshot_arrays
    on_full_reset = onFullReset = reset; onMountingReset = on_mounting_reset
    onPauseTracking = on_pause_tracking; setPausedForTracking = set_paused_for_tracking; onUnpauseTracking = on_unpause_tracking
    on_yaw_reset = onYawReset = on_recenter_shift = onRecenterShift = _noop


apply_swap_to_skeleton, fill_skeleton_trackers, get_skeleton_trackers = applySwapToSkeleton, fillSkeletonTrackers, getSkeletonTrackers

__all__ = [
    "AtomicLong", "HandFallbackCache", "LiveSwapMonitor", "LiveSwapSnapshot", "LiveSwapState",
    "SW_F64_LAST_EVAL_FLOOR_Y", "SW_F64_LAST_EVAL_S", "SW_F64_LAST_INGEST_S", "SW_F64_MIN_DT_S",
    "SW_F64_SNAP_FLOOR_Y", "SW_F64_SNAP_NOW_S",
    "SW_I64_COUNT", "SW_I64_HEAD", "SW_I64_LAST_EVAL_EPOCH", "SW_I64_LAST_EVAL_SEQ",
    "SW_I64_LAST_SKEL_NS", "SW_I64_MIN_DT_NS", "SW_I64_MOT_COUNT", "SW_I64_Q_MASK",
    "SW_I64_RING_SEQ", "SW_I64_SNAP_EPOCH", "SW_I64_SNAP_N", "SW_I64_SNAP_QMASK",
    "SW_I64_SNAP_SEQ", "SW_I64_START_NS", "SW_I64_STATE_GEN",
    "SW_U8_ACTIVE_ALERT", "SW_U8_CLEAR_ALERT_PENDING", "SW_U8_HAS_PREV", "SW_U8_IS_DISMISSED",
    "SwapAlert", "SwapCandidate", "Topology",
    "applySwapToSkeleton", "apply_swap_to_skeleton", "fillSkeletonTrackers", "fill_skeleton_trackers",
    "getSkeletonTrackers", "get_skeleton_trackers",
    "live_swap_dismiss_njit", "live_swap_flush_ring_njit", "live_swap_ingest_njit", "live_swap_ingest_sample_njit",
    "live_swap_reset_njit", "live_swap_snapshot_njit", "make_live_swap_state",
    "resolveControllerTracker", "resolveFallbackController",
]
