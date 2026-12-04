"""Playspace Recenter Auto-Yaw-Shift and HMD Tracking-Loss / Glitch Guard (SlimeVR @ 0b6adc1a4)."""
from __future__ import annotations

import math
import time
from enum import IntEnum
from typing import NamedTuple, Optional, Sequence

import numpy as np
from numba import njit

from shark_py.slimevr.math_quat import RAD_TO_DEG, clamp, qangle_r_s, qinv_s, qmul_s, qnorm_s, vertical_yaw_rad
from shark_py.slimevr.tracker import Tracker, TrackerDataType

JUMP_POS_M, JUMP_ROT_DEG, JUMP_ACCEL_MPS2, ACCEL_MIN_DP_M, ACCEL_NO_VEL_MIN_DP_M = 0.15, 15.0, 50.0, 0.05, 0.10
IMU_STILL_MAX_ROT_DEG, MAX_HMD_AGE_MS, VEL_SILENCE_S, PRECUT_FROZEN_S = 10.0, 50.0, 0.10, 0.25
BIT_FREEZE_STALL_S, RETURN_DEBOUNCE_S, HOST_STALL_DT_S, STALL_MEDIAN_MULT, STALL_MIN_DT_S = 0.05, 0.25, 0.10, 10.0, 0.04
MICRO_DRIFT_POS_M, MICRO_DRIFT_ROT_DEG, MICRO_DRIFT_ANCHOR_STEP_S, _DT_CAP, _SNAP_CAP = 0.0005, 0.06, 0.15, 15, 24

# HmdRecenterState scalar index constants
HRG_F64_LAST_DYAW_RAD: int = 0
HRG_F64_TOTAL_SHIFT_DEG: int = 1
HRG_F64_VEL_FROZEN_S: int = 2
HRG_F64_LOST_FROZEN_S: int = 3
HRG_F64_DEBOUNCE_S: int = 4

HRG_I64_LAST_NS: int = 0
HRG_I64_LAST_CHANGE_NS: int = 1
HRG_I64_ANCHOR_NS: int = 2
HRG_I64_DT_IDX: int = 3
HRG_I64_DT_CNT: int = 4
HRG_I64_SNAP0_CNT: int = 5
HRG_I64_SNAP1_CNT: int = 6
HRG_I64_RECENTER_COUNT: int = 7
HRG_I64_RECENTER_EPOCH: int = 8
HRG_I64_LAST_EVENT: int = 9

HRG_U8_IS_STABILIZING: int = 0
HRG_U8_IS_HMD_LOST: int = 1
HRG_U8_HAS_PREV: int = 2
HRG_U8_HAS_PREV_VEL: int = 3
HRG_U8_HAS_FD_VEL: int = 4
HRG_U8_HAS_NZ_VEL: int = 5
HRG_U8_WAS_LOST: int = 6


class Event(IntEnum):
    NONE = 0
    RECENTER_SHIFT = 1
    HMD_LOST = 2
    STALL_HOLD = 3
    GLITCH_HOLD = 4


_EVENTS = tuple(Event)


class HmdRecenterState(NamedTuple):
    prev_pos: np.ndarray     # (3,) float64
    prev_rot: np.ndarray     # (4,) float64 [w, x, y, z]
    prev_vel: np.ndarray     # (3,) float64
    prev_fd_vel: np.ndarray  # (3,) float64
    last_nz_vel: np.ndarray  # (3,) float64
    dt_hist: np.ndarray      # (15,) float64
    s_ids: np.ndarray        # (3, 24) int64
    s_q4: np.ndarray         # (3, 24, 4) float64
    f64: np.ndarray          # (5,) float64: [LAST_DYAW_RAD, TOTAL_SHIFT_DEG, VEL_FROZEN_S, LOST_FROZEN_S, DEBOUNCE_S]
    i64: np.ndarray          # (10,) int64: [LAST_NS, LAST_CHANGE_NS, ANCHOR_NS, DT_IDX, DT_CNT, SNAP0_CNT, SNAP1_CNT, RECENTER_COUNT, RECENTER_EPOCH, LAST_EVENT]
    u8: np.ndarray           # (7,) uint8: [IS_STABILIZING, IS_HMD_LOST, HAS_PREV, HAS_PREV_VEL, HAS_FD_VEL, HAS_NZ_VEL, WAS_LOST]
    tmp_q: np.ndarray        # (4,) float64 scratch
    zero3: np.ndarray        # (3,) float64 scratch


def make_hmd_recenter_state() -> HmdRecenterState:
    return HmdRecenterState(
        np.zeros(3, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.zeros(_DT_CAP, dtype=np.float64),
        np.full((3, _SNAP_CAP), -1, dtype=np.int64),
        np.zeros((3, _SNAP_CAP, 4), dtype=np.float64),
        np.zeros(5, dtype=np.float64),
        np.zeros(10, dtype=np.int64),
        np.zeros(7, dtype=np.uint8),
        np.zeros(4, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
    )


@njit(nogil=True, cache=True)
def extract_vertical_yaw_rad_s(pw: float, px: float, py: float, pz: float, nw: float, nx: float, ny: float, nz: float) -> float:
    return vertical_yaw_rad(*qnorm_s(*qmul_s(nw, nx, ny, nz, *qinv_s(pw, px, py, pz))))


@njit(nogil=True, cache=True)
def extract_vertical_yaw_rad(q_prev: np.ndarray, q_now: np.ndarray) -> float:
    return extract_vertical_yaw_rad_s(q_prev[0], q_prev[1], q_prev[2], q_prev[3], q_now[0], q_now[1], q_now[2], q_now[3])


@njit(nogil=True, cache=True)
def _beq(a: float, b: float) -> bool:
    return a == b and (a != 0.0 or math.copysign(1.0, a) == math.copysign(1.0, b))


@njit(nogil=True, cache=True)
def _snap_state(
    hrg: HmdRecenterState,
    px: float, py: float, pz: float,
    qw: float, qx: float, qy: float, qz: float,
    v_fin: bool, vx: float, vy: float, vz: float,
    n_cur: int, now_ns: int,
) -> None:
    hrg.prev_pos[0], hrg.prev_pos[1], hrg.prev_pos[2] = px, py, pz
    hrg.prev_rot[0], hrg.prev_rot[1], hrg.prev_rot[2], hrg.prev_rot[3] = qw, qx, qy, qz
    if v_fin:
        hrg.prev_vel[0], hrg.prev_vel[1], hrg.prev_vel[2] = vx, vy, vz
        hrg.u8[HRG_U8_HAS_PREV_VEL] = 1
    else:
        hrg.u8[HRG_U8_HAS_PREV_VEL] = 0
    for i in range(n_cur):
        hrg.s_ids[0, i] = hrg.s_ids[2, i]
        for c in range(4):
            hrg.s_q4[0, i, c] = hrg.s_q4[2, i, c]
    hrg.i64[HRG_I64_SNAP0_CNT] = n_cur
    hrg.i64[HRG_I64_SNAP1_CNT] = 0
    hrg.i64[HRG_I64_ANCHOR_NS] = now_ns


@njit(nogil=True, cache=True)
def hrg_reset_njit(hrg: HmdRecenterState) -> None:
    rc = hrg.i64[HRG_I64_RECENTER_COUNT]
    ep = hrg.i64[HRG_I64_RECENTER_EPOCH]
    tsd = hrg.f64[HRG_F64_TOTAL_SHIFT_DEG]
    for i in range(3):
        hrg.prev_pos[i] = 0.0
        hrg.prev_vel[i] = 0.0
        hrg.prev_fd_vel[i] = 0.0
        hrg.last_nz_vel[i] = 0.0
    for i in range(4):
        hrg.prev_rot[i] = 0.0
    for i in range(_DT_CAP):
        hrg.dt_hist[i] = 0.0
    for r in range(3):
        for j in range(_SNAP_CAP):
            hrg.s_ids[r, j] = -1
            for c in range(4):
                hrg.s_q4[r, j, c] = 0.0
    for i in range(5):
        hrg.f64[i] = 0.0
    for i in range(10):
        hrg.i64[i] = 0
    for i in range(7):
        hrg.u8[i] = 0
    hrg.f64[HRG_F64_TOTAL_SHIFT_DEG] = tsd
    hrg.i64[HRG_I64_RECENTER_COUNT] = rc
    hrg.i64[HRG_I64_RECENTER_EPOCH] = ep


@njit(nogil=True, cache=True)
def hrg_update_njit(
    hrg: HmdRecenterState,
    hmd_ok: bool,
    p_now: np.ndarray,
    q_now: np.ndarray,
    has_vel: bool,
    v_now: np.ndarray,
    cur_ids: np.ndarray,
    cur_q4: np.ndarray,
    n_cur: int,
    now_ns: int,
) -> int:
    f64 = hrg.f64
    i64 = hrg.i64
    u8 = hrg.u8
    f64[HRG_F64_LAST_DYAW_RAD] = 0.0
    prev_ns = i64[HRG_I64_LAST_NS]
    dt_s = 0.0 if (prev_ns == 0 or now_ns <= prev_ns) else (now_ns - prev_ns) * 1e-9
    i64[HRG_I64_LAST_NS] = now_ns

    px, py, pz = p_now[0], p_now[1], p_now[2]
    qw, qx, qy, qz = q_now[0], q_now[1], q_now[2], q_now[3]
    q_n2 = qw * qw + qx * qx + qy * qy + qz * qz
    lost = (not hmd_ok) or (not math.isfinite(px + py + pz)) or (not math.isfinite(q_n2)) or q_n2 <= 1e-8
    vx, vy, vz = v_now[0], v_now[1], v_now[2]
    has_vel = has_vel and (vx != 0.0 or vy != 0.0 or vz != 0.0)
    v_fin = has_vel and math.isfinite(vx + vy + vz)

    lim = n_cur if n_cur < _SNAP_CAP else _SNAP_CAP
    nc = 0
    for i in range(lim):
        q0, q1, q2, q3 = cur_q4[i, 0], cur_q4[i, 1], cur_q4[i, 2], cur_q4[i, 3]
        n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
        if math.isfinite(n2) and n2 > 1e-8:
            hrg.s_ids[2, nc] = cur_ids[i]
            hrg.s_q4[2, nc, 0], hrg.s_q4[2, nc, 1], hrg.s_q4[2, nc, 2], hrg.s_q4[2, nc, 3] = q0, q1, q2, q3
            nc += 1
    n_cur = nc

    if not lost:
        if qw < 0.0 or (qw == 0.0 and (qx < 0.0 or (qx == 0.0 and (qy < 0.0 or (qy == 0.0 and qz < 0.0))))):
            qw, qx, qy, qz = -qw, -qx, -qy, -qz
        if v_fin and (vx * vx + vy * vy + vz * vz) > 1e-10:
            if (
                u8[HRG_U8_HAS_NZ_VEL] == 1
                and _beq(vx, hrg.last_nz_vel[0])
                and _beq(vy, hrg.last_nz_vel[1])
                and _beq(vz, hrg.last_nz_vel[2])
            ):
                f64[HRG_F64_VEL_FROZEN_S] += clamp(dt_s, 0.0, 1.0)
            else:
                f64[HRG_F64_VEL_FROZEN_S] = 0.0
                hrg.last_nz_vel[0], hrg.last_nz_vel[1], hrg.last_nz_vel[2] = vx, vy, vz
                u8[HRG_U8_HAS_NZ_VEL] = 1
            if f64[HRG_F64_VEL_FROZEN_S] >= VEL_SILENCE_S:
                lost = True
        else:
            f64[HRG_F64_VEL_FROZEN_S] = 0.0
            u8[HRG_U8_HAS_NZ_VEL] = 0

    if lost:
        u8[HRG_U8_WAS_LOST] = 1
        f64[HRG_F64_LOST_FROZEN_S] += clamp(dt_s, 0.0, 1.0)
        f64[HRG_F64_DEBOUNCE_S] = RETURN_DEBOUNCE_S
        u8[HRG_U8_HAS_FD_VEL] = 0
        u8[HRG_U8_IS_HMD_LOST] = 1
        u8[HRG_U8_IS_STABILIZING] = 1
        i64[HRG_I64_LAST_EVENT] = 2
        i64[HRG_I64_RECENTER_EPOCH] += 1
        return 2

    is_stall = dt_s > HOST_STALL_DT_S
    if (not is_stall) and u8[HRG_U8_HAS_PREV] == 1 and u8[HRG_U8_WAS_LOST] == 0 and i64[HRG_I64_DT_CNT] >= 5 and dt_s > STALL_MIN_DT_S:
        med = float(np.median(hrg.dt_hist[: i64[HRG_I64_DT_CNT]]))
        is_stall = med > 0.0 and dt_s > STALL_MEDIAN_MULT * med

    if u8[HRG_U8_HAS_PREV] == 0 or u8[HRG_U8_WAS_LOST] == 1 or is_stall:
        ev = 0 if u8[HRG_U8_HAS_PREV] == 0 else (4 if u8[HRG_U8_WAS_LOST] == 1 else 3)
        _snap_state(hrg, px, py, pz, qw, qx, qy, qz, v_fin, vx, vy, vz, n_cur, now_ns)
        u8[HRG_U8_HAS_PREV] = 1
        i64[HRG_I64_LAST_CHANGE_NS] = now_ns
        f64[HRG_F64_LOST_FROZEN_S] = 0.0
        u8[HRG_U8_WAS_LOST] = 0
        u8[HRG_U8_IS_HMD_LOST] = 0
        i64[HRG_I64_LAST_EVENT] = ev
        if ev == 0:
            u8[HRG_U8_IS_STABILIZING] = 0
        else:
            f64[HRG_F64_DEBOUNCE_S] = RETURN_DEBOUNCE_S
            u8[HRG_U8_HAS_FD_VEL] = 0
            u8[HRG_U8_IS_STABILIZING] = 1
            i64[HRG_I64_RECENTER_EPOCH] += 1
        return ev

    pre_frozen = max(f64[HRG_F64_LOST_FROZEN_S], (now_ns - i64[HRG_I64_LAST_CHANGE_NS]) * 1e-9)
    p0, p1, p2 = hrg.prev_pos[0], hrg.prev_pos[1], hrg.prev_pos[2]
    r0, r1, r2, r3 = hrg.prev_rot[0], hrg.prev_rot[1], hrg.prev_rot[2], hrg.prev_rot[3]
    dx, dy, dz = px - p0, py - p1, pz - p2
    dp = math.sqrt(dx * dx + dy * dy + dz * dz)
    d_rot = qangle_r_s(qw, qx, qy, qz, r0, r1, r2, r3) * RAD_TO_DEG
    changed = not (
        _beq(px, p0) and _beq(py, p1) and _beq(pz, p2)
        and _beq(qw, r0) and _beq(qx, r1) and _beq(qy, r2) and _beq(qz, r3)
    )
    if changed:
        i64[HRG_I64_LAST_CHANGE_NS] = now_ns

    accel_jump = False
    if dt_s >= 0.004:
        if v_fin and u8[HRG_U8_HAS_PREV_VEL] == 1 and dp > ACCEL_MIN_DP_M:
            accel_jump = math.sqrt((vx - hrg.prev_vel[0]) ** 2 + (vy - hrg.prev_vel[1]) ** 2 + (vz - hrg.prev_vel[2]) ** 2) / dt_s > JUMP_ACCEL_MPS2
        elif (not has_vel) and dp > ACCEL_NO_VEL_MIN_DP_M and u8[HRG_U8_HAS_FD_VEL] == 1:
            accel_jump = math.sqrt((dx / dt_s - hrg.prev_fd_vel[0]) ** 2 + (dy / dt_s - hrg.prev_fd_vel[1]) ** 2 + (dz / dt_s - hrg.prev_fd_vel[2]) ** 2) / dt_s > JUMP_ACCEL_MPS2
        hrg.prev_fd_vel[0], hrg.prev_fd_vel[1], hrg.prev_fd_vel[2] = dx / dt_s, dy / dt_s, dz / dt_s
        u8[HRG_U8_HAS_FD_VEL] = 1

    if dp > JUMP_POS_M or d_rot > JUMP_ROT_DEG or accel_jump:
        f64[HRG_F64_DEBOUNCE_S] = RETURN_DEBOUNCE_S
        f64[HRG_F64_LOST_FROZEN_S] = 0.0
        u8[HRG_U8_HAS_FD_VEL] = 0
        u8[HRG_U8_IS_HMD_LOST] = 0
        u8[HRG_U8_IS_STABILIZING] = 1
        ev = 4 if pre_frozen >= PRECUT_FROZEN_S else (3 if pre_frozen >= BIT_FREEZE_STALL_S else 1)
        if ev == 1:
            max_deg, matched = 0.0, 0
            for i in range(n_cur):
                tid = hrg.s_ids[2, i]
                m_i = False
                a0, a1, a2, a3 = hrg.s_q4[2, i, 0], hrg.s_q4[2, i, 1], hrg.s_q4[2, i, 2], hrg.s_q4[2, i, 3]
                na = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3
                for b in range(2):
                    bcnt = i64[HRG_I64_SNAP0_CNT] if b == 0 else i64[HRG_I64_SNAP1_CNT]
                    for j in range(bcnt):
                        if hrg.s_ids[b, j] == tid:
                            b0, b1, b2, b3 = hrg.s_q4[b, j, 0], hrg.s_q4[b, j, 1], hrg.s_q4[b, j, 2], hrg.s_q4[b, j, 3]
                            den = math.sqrt(na * (b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3))
                            ang = 0.0 if ((not math.isfinite(den)) or den < 1e-12) else 2.0 * math.acos(clamp(abs(a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3) / den, 0.0, 1.0)) * RAD_TO_DEG
                            if math.isfinite(ang) and ang > max_deg:
                                max_deg = ang
                            m_i = True
                            break
                if m_i:
                    matched += 1
            if matched == 0 or (not math.isfinite(max_deg)) or max_deg >= IMU_STILL_MAX_ROT_DEG:
                ev = 3
            else:
                dyaw = extract_vertical_yaw_rad_s(r0, r1, r2, r3, qw, qx, qy, qz)
                f64[HRG_F64_LAST_DYAW_RAD] = dyaw
                i64[HRG_I64_RECENTER_COUNT] += 1
                f64[HRG_F64_TOTAL_SHIFT_DEG] += dyaw * RAD_TO_DEG
        i64[HRG_I64_RECENTER_EPOCH] += 1
        _snap_state(hrg, px, py, pz, qw, qx, qy, qz, v_fin, vx, vy, vz, n_cur, now_ns)
        i64[HRG_I64_LAST_EVENT] = ev
        return ev

    if 0.0005 <= dt_s <= HOST_STALL_DT_S:
        hrg.dt_hist[i64[HRG_I64_DT_IDX]] = dt_s
        i64[HRG_I64_DT_IDX] = (i64[HRG_I64_DT_IDX] + 1) % _DT_CAP
        i64[HRG_I64_DT_CNT] = min(_DT_CAP, i64[HRG_I64_DT_CNT] + 1)
    f64[HRG_F64_LOST_FROZEN_S] = 0.0
    if f64[HRG_F64_DEBOUNCE_S] > 0.0:
        f64[HRG_F64_DEBOUNCE_S] = max(0.0, f64[HRG_F64_DEBOUNCE_S] - clamp(dt_s, 0.0, HOST_STALL_DT_S))

    if ((not changed) or ((not has_vel) and dp < MICRO_DRIFT_POS_M and d_rot < MICRO_DRIFT_ROT_DEG)) and i64[HRG_I64_SNAP0_CNT] > 0:
        hrg.prev_pos[0], hrg.prev_pos[1], hrg.prev_pos[2] = px, py, pz
        hrg.prev_rot[0], hrg.prev_rot[1], hrg.prev_rot[2], hrg.prev_rot[3] = qw, qx, qy, qz
        if v_fin:
            hrg.prev_vel[0], hrg.prev_vel[1], hrg.prev_vel[2] = vx, vy, vz
            u8[HRG_U8_HAS_PREV_VEL] = 1
        else:
            u8[HRG_U8_HAS_PREV_VEL] = 0
        anc_ns = i64[HRG_I64_ANCHOR_NS]
        if anc_ns > 0 and now_ns > anc_ns and (now_ns - anc_ns) * 1e-9 >= MICRO_DRIFT_ANCHOR_STEP_S:
            sc = i64[HRG_I64_SNAP0_CNT]
            for i in range(sc):
                hrg.s_ids[1, i] = hrg.s_ids[0, i]
                for c in range(4):
                    hrg.s_q4[1, i, c] = hrg.s_q4[0, i, c]
            i64[HRG_I64_SNAP1_CNT] = sc
            for i in range(n_cur):
                hrg.s_ids[0, i] = hrg.s_ids[2, i]
                for c in range(4):
                    hrg.s_q4[0, i, c] = hrg.s_q4[2, i, c]
            i64[HRG_I64_SNAP0_CNT] = n_cur
            i64[HRG_I64_ANCHOR_NS] = now_ns
    else:
        _snap_state(hrg, px, py, pz, qw, qx, qy, qz, v_fin, vx, vy, vz, n_cur, now_ns)

    u8[HRG_U8_IS_HMD_LOST] = 0
    u8[HRG_U8_IS_STABILIZING] = 1 if f64[HRG_F64_DEBOUNCE_S] > 0.0 else 0
    i64[HRG_I64_LAST_EVENT] = 0
    return 0


hmd_recenter_guard_tick_njit = hrg_update_njit


def _is_phys_imu(t: Tracker) -> bool:
    return bool(
        t.allow_reset
        and t.send_data
        and (not t.is_internal)
        and (not t.is_hmd)
        and (not t.is_computed)
        and (not t.has_pos)
        and t.has_rot
        and t.data_type == TrackerDataType.ROTATION
    )


class HmdRecenterGuard:
    """Thin facade owning HmdRecenterState and delegating hot ticks to hrg_update_njit."""

    __slots__ = ("state",)
    Event = Event
    RETURN_DEBOUNCE_S = RETURN_DEBOUNCE_S

    def __init__(self) -> None:
        self.state: HmdRecenterState = make_hmd_recenter_state()

    @property
    def last_event(self) -> Event:
        return _EVENTS[int(self.state.i64[HRG_I64_LAST_EVENT])]

    @property
    def last_delta_yaw_rad(self) -> float:
        return float(self.state.f64[HRG_F64_LAST_DYAW_RAD])

    @property
    def total_shift_deg(self) -> float:
        return float(self.state.f64[HRG_F64_TOTAL_SHIFT_DEG])

    @property
    def is_stabilizing(self) -> bool:
        return bool(self.state.u8[HRG_U8_IS_STABILIZING])

    @property
    def is_hmd_lost(self) -> bool:
        return bool(self.state.u8[HRG_U8_IS_HMD_LOST])

    @property
    def recenter_count(self) -> int:
        return int(self.state.i64[HRG_I64_RECENTER_COUNT])

    @property
    def recenter_epoch(self) -> int:
        return int(self.state.i64[HRG_I64_RECENTER_EPOCH])

    def reset(self) -> None:
        hrg_reset_njit(self.state)

    def on_unpause_tracking(self) -> None:
        hrg_reset_njit(self.state)

    def set_paused_for_tracking(self, paused: bool) -> None:
        if paused:
            hrg_reset_njit(self.state)

    def update(self, head_tracker: Optional[Tracker], body_trackers: Sequence[Tracker], now_ns: Optional[int] = None) -> Event:
        hrg = self.state
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        hmd_ok = (
            head_tracker is not None
            and head_tracker.send_data
            and head_tracker.has_pos
            and head_tracker.has_rot
            and (head_tracker.last_data_tick_ns <= 0 or (t_ns - head_tracker.last_data_tick_ns) * 1e-6 <= MAX_HMD_AGE_MS)
        )
        if hmd_ok:
            p_now = head_tracker.pos
            q_now = head_tracker.get_adjusted_rot(hrg.tmp_q)
            v_now = head_tracker.vel
            has_vel = bool(head_tracker.allow_velocity)
        else:
            p_now = hrg.zero3
            q_now = hrg.tmp_q
            v_now = hrg.zero3
            has_vel = False
        n_cur = 0
        s_ids2 = hrg.s_ids[2]
        s_q4_2 = hrg.s_q4[2]
        for t in body_trackers:
            if n_cur >= _SNAP_CAP:
                break
            if _is_phys_imu(t) and (t.last_data_tick_ns <= 0 or (t_ns - t.last_data_tick_ns) * 1e-6 <= t.hard_packet_age_ms()):
                s_ids2[n_cur] = t.id
                s_q4_2[n_cur] = t.raw_rot
                n_cur += 1
        ev_code = int(hrg_update_njit(hrg, hmd_ok, p_now, q_now, has_vel, v_now, s_ids2, s_q4_2, n_cur, t_ns))
        ev = _EVENTS[ev_code]
        if ev == Event.RECENTER_SHIFT:
            dyaw = float(hrg.f64[HRG_F64_LAST_DYAW_RAD])
            for t in body_trackers:
                if _is_phys_imu(t):
                    t.apply_playspace_yaw_shift(dyaw)
        return ev


__all__ = [
    "Event",
    "HRG_F64_DEBOUNCE_S",
    "HRG_F64_LAST_DYAW_RAD",
    "HRG_F64_LOST_FROZEN_S",
    "HRG_F64_TOTAL_SHIFT_DEG",
    "HRG_F64_VEL_FROZEN_S",
    "HRG_I64_ANCHOR_NS",
    "HRG_I64_DT_CNT",
    "HRG_I64_DT_IDX",
    "HRG_I64_LAST_CHANGE_NS",
    "HRG_I64_LAST_EVENT",
    "HRG_I64_LAST_NS",
    "HRG_I64_RECENTER_COUNT",
    "HRG_I64_RECENTER_EPOCH",
    "HRG_I64_SNAP0_CNT",
    "HRG_I64_SNAP1_CNT",
    "HRG_U8_HAS_FD_VEL",
    "HRG_U8_HAS_NZ_VEL",
    "HRG_U8_HAS_PREV",
    "HRG_U8_HAS_PREV_VEL",
    "HRG_U8_IS_HMD_LOST",
    "HRG_U8_IS_STABILIZING",
    "HRG_U8_WAS_LOST",
    "HmdRecenterGuard",
    "HmdRecenterState",
    "RETURN_DEBOUNCE_S",
    "extract_vertical_yaw_rad",
    "extract_vertical_yaw_rad_s",
    "hmd_recenter_guard_tick_njit",
    "hrg_reset_njit",
    "hrg_update_njit",
    "make_hmd_recenter_state",
]
