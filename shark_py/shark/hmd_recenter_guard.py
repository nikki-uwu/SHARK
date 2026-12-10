"""Playspace Recenter Auto-Yaw-Shift and HMD Tracking-Loss / Glitch Guard.

First-principles physical model:
- A real playspace recenter is a sustained rigid gravity-aligned SE(2) step
  transform (pure world-Y yaw Ry(dyaw) + translation) of the optical tracking
  frame while physical body IMUs stay steady.
- Pre-cut optical hold integrates both 0th-order hold (bit-identical freeze)
  and 1st-order hold (6-DoF constant-screw linear dead-reckoning) into one
  unified timer `optical_hold_s`, catching wireless VRLink catch-up snaps with
  zero reliance on HMD velocity or controllers.
- Post-cut rigid SE(2) settlement confirms candidate cuts over a short 90 ms
  window in STALL_HOLD against the hypothesized rigid orientation
  `q_hyp = Ry(dyaw) * q_pre` (continuous envelope 6.0 + 35.0 * t deg), optical
  smoothness (rejecting snapback impulses > 250 deg/s), and optional live
  non-frozen controller SE(2) rigidity (with 25 ms pipe-stagger grace), while
  naturally composing multi-cut recenters before committing yawFix.
"""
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

# Unified optical-hold (1st-order dead-reckoning) & SE(2) settlement filter constants
DR_HOLD_STALL_S: float = 0.055            # >= 55 ms continuous 6-DoF dead-reckoning/hold -> STALL_HOLD
DR_MIN_DP_M: float = 0.0001               # 0.1 mm translation floor for 6-DoF screw-motion tracking
DR_MIN_DROT_DEG: float = 0.025            # 0.025 deg rotation floor for 6-DoF screw-motion tracking
DR_COS_THRESH: float = 0.999657           # cos(1.5 deg) collinear cone for v_hat and omega_hat
DR_RATIO_REL_TOL: float = 0.08            # 8% relative tolerance on screw pitch ||dp|| / dRot
SE2_TILT_MAX_DEG: float = 6.0             # Max initial non-yaw (pitch/roll) SE(2) residual at cut
SE2_SETTLE_RATE_DEG_S: float = 35.0       # Continuous linear envelope slope over settlement (6.0 -> 9.15 deg @ 90 ms)
CONFIRM_WINDOW_S: float = 0.090           # Rigid SE(2) settlement confirmation window before committing yawFix
SNAPBACK_STEP_DEG: float = 1.5            # Min single-step rotation for optical snapback impulse rejection
SNAPBACK_OMEGA_DEG_S: float = 250.0       # Angular rate ceiling for smooth post-cut settlement
CTRL_G1_FREEZE_S: float = 0.10            # Bit-identical controller freeze exclusion (G1)
CTRL_SE2_MAX_POS_M: float = 0.08          # Max rigid SE(2) relative position residual for live controllers
CTRL_SE2_MAX_ROT_DEG: float = 15.0        # Max rigid SE(2) orientation residual for live controllers
CTRL_STAGGER_S: float = 0.025             # Named-pipe HMD/controller arrival stagger grace window

# HmdRecenterState scalar index constants (existing 0..4 / 0..9 / 0..6 preserved)
HRG_F64_LAST_DYAW_RAD: int = 0
HRG_F64_TOTAL_SHIFT_DEG: int = 1
HRG_F64_VEL_FROZEN_S: int = 2
HRG_F64_LOST_FROZEN_S: int = 3
HRG_F64_DEBOUNCE_S: int = 4
HRG_F64_OPTICAL_HOLD_S: int = 5
HRG_F64_DR_REF_RAT: int = 6
HRG_F64_PEND_DYAW_RAD: int = 7
HRG_F64_PEND_CUT_DYAW_RAD: int = 8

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
HRG_I64_PEND_START_NS: int = 10
HRG_I64_PEND_CTRL_MASK: int = 11

HRG_U8_IS_STABILIZING: int = 0
HRG_U8_IS_HMD_LOST: int = 1
HRG_U8_HAS_PREV: int = 2
HRG_U8_HAS_PREV_VEL: int = 3
HRG_U8_HAS_FD_VEL: int = 4
HRG_U8_HAS_NZ_VEL: int = 5
HRG_U8_WAS_LOST: int = 6
HRG_U8_DR_HAS_REF: int = 7
HRG_U8_PEND_ACTIVE: int = 8
HRG_U8_PEND_CTRL_OK: int = 9


class Event(IntEnum):
    NONE = 0
    RECENTER_SHIFT = 1
    HMD_LOST = 2
    STALL_HOLD = 3
    GLITCH_HOLD = 4


_EVENTS = tuple(Event)


class HmdRecenterState(NamedTuple):
    prev_pos: np.ndarray            # (3,) float64
    prev_rot: np.ndarray            # (4,) float64 [w, x, y, z]
    prev_vel: np.ndarray            # (3,) float64
    prev_fd_vel: np.ndarray         # (3,) float64
    last_nz_vel: np.ndarray         # (3,) float64
    dt_hist: np.ndarray             # (15,) float64
    s_ids: np.ndarray               # (3, 24) int64
    s_q4: np.ndarray                # (3, 24, 4) float64
    f64: np.ndarray                 # (9,) float64
    i64: np.ndarray                 # (12,) int64
    u8: np.ndarray                  # (10,) uint8
    tmp_q: np.ndarray               # (4,) float64 scratch
    zero3: np.ndarray               # (3,) float64 scratch
    dr_ref_v: np.ndarray            # (3,) float64
    dr_ref_w: np.ndarray            # (3,) float64
    pend_p_pre: np.ndarray          # (3,) float64
    pend_q_hyp: np.ndarray          # (4,) float64 Ry(cut_dyaw) * q_pre
    ctrl_pos: np.ndarray            # (2, 3) float64 caller-filled scratch
    ctrl_rot: np.ndarray            # (2, 4) float64 caller-filled scratch
    ctrl_prev_pos: np.ndarray       # (2, 3) float64
    ctrl_prev_rot: np.ndarray       # (2, 4) float64
    ctrl_frz_s: np.ndarray          # (2,) float64
    ctrl_has_prev: np.ndarray       # (2,) uint8
    pend_ctrl_pre_pos: np.ndarray   # (2, 3) float64
    pend_ctrl_pre_rot: np.ndarray   # (2, 4) float64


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
        np.zeros(9, dtype=np.float64),
        np.zeros(12, dtype=np.int64),
        np.zeros(10, dtype=np.uint8),
        np.zeros(4, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        np.zeros((2, 3), dtype=np.float64),
        np.zeros((2, 4), dtype=np.float64),
        np.zeros((2, 3), dtype=np.float64),
        np.zeros((2, 4), dtype=np.float64),
        np.zeros(2, dtype=np.float64),
        np.zeros(2, dtype=np.uint8),
        np.zeros((2, 3), dtype=np.float64),
        np.zeros((2, 4), dtype=np.float64),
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
def _wrap_rad_s(a: float) -> float:
    twopi = 2.0 * math.pi
    while a > math.pi:
        a -= twopi
    while a < -math.pi:
        a += twopi
    return a


@njit(nogil=True, cache=True)
def _check_ctrl_se2_njit(
    hrg: HmdRecenterState,
    px: float, py: float, pz: float,
    p_pre_x: float, p_pre_y: float, p_pre_z: float,
    dyaw_rad: float,
    ctrl_mask_now: int,
    pre_mask: int,
) -> bool:
    if pre_mask == 0:
        return True
    if (pre_mask & ctrl_mask_now) != pre_mask:
        return False
    cy = math.cos(dyaw_rad)
    sy = math.sin(dyaw_rad)
    hy = 0.5 * dyaw_rad
    ryw = math.cos(hy)
    ryy = math.sin(hy)
    pre_pos = hrg.pend_ctrl_pre_pos
    pre_rot = hrg.pend_ctrl_pre_rot
    checked = 0
    for c in range(2):
        bit = 1 << c
        if (pre_mask & bit) != 0:
            checked += 1
            rx0 = pre_pos[c, 0] - p_pre_x
            ry0 = pre_pos[c, 1] - p_pre_y
            rz0 = pre_pos[c, 2] - p_pre_z
            dx = (hrg.ctrl_pos[c, 0] - px) - (cy * rx0 + sy * rz0)
            dy = (hrg.ctrl_pos[c, 1] - py) - ry0
            dz = (hrg.ctrl_pos[c, 2] - pz) - (-sy * rx0 + cy * rz0)
            if math.sqrt(dx * dx + dy * dy + dz * dz) > CTRL_SE2_MAX_POS_M:
                return False
            ew, e1, e2, e3 = qmul_s(ryw, 0.0, ryy, 0.0, pre_rot[c, 0], pre_rot[c, 1], pre_rot[c, 2], pre_rot[c, 3])
            rot_err = qangle_r_s(
                hrg.ctrl_rot[c, 0], hrg.ctrl_rot[c, 1], hrg.ctrl_rot[c, 2], hrg.ctrl_rot[c, 3],
                ew, e1, e2, e3,
            ) * RAD_TO_DEG
            if rot_err > CTRL_SE2_MAX_ROT_DEG:
                return False
    return checked > 0


@njit(nogil=True, cache=True)
def _update_ctrl_g1_njit(hrg: HmdRecenterState, valid_ctrl_mask: int, dt_s: float) -> None:
    dt_c = clamp(dt_s, 0.0, 1.0)
    for c in range(2):
        if (valid_ctrl_mask & (1 << c)) != 0:
            c_same = (
                hrg.ctrl_has_prev[c] != 0
                and _beq(hrg.ctrl_pos[c, 0], hrg.ctrl_prev_pos[c, 0])
                and _beq(hrg.ctrl_pos[c, 1], hrg.ctrl_prev_pos[c, 1])
                and _beq(hrg.ctrl_pos[c, 2], hrg.ctrl_prev_pos[c, 2])
                and _beq(hrg.ctrl_rot[c, 0], hrg.ctrl_prev_rot[c, 0])
                and _beq(hrg.ctrl_rot[c, 1], hrg.ctrl_prev_rot[c, 1])
                and _beq(hrg.ctrl_rot[c, 2], hrg.ctrl_prev_rot[c, 2])
                and _beq(hrg.ctrl_rot[c, 3], hrg.ctrl_prev_rot[c, 3])
            )
            hrg.ctrl_frz_s[c] = (hrg.ctrl_frz_s[c] + dt_c) if c_same else 0.0
            hrg.ctrl_prev_pos[c, 0], hrg.ctrl_prev_pos[c, 1], hrg.ctrl_prev_pos[c, 2] = hrg.ctrl_pos[c, 0], hrg.ctrl_pos[c, 1], hrg.ctrl_pos[c, 2]
            hrg.ctrl_prev_rot[c, 0], hrg.ctrl_prev_rot[c, 1], hrg.ctrl_prev_rot[c, 2], hrg.ctrl_prev_rot[c, 3] = hrg.ctrl_rot[c, 0], hrg.ctrl_rot[c, 1], hrg.ctrl_rot[c, 2], hrg.ctrl_rot[c, 3]
            hrg.ctrl_has_prev[c] = 1
        else:
            hrg.ctrl_has_prev[c] = 0
            hrg.ctrl_frz_s[c] = 0.0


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
        hrg.dr_ref_v[i] = 0.0
        hrg.dr_ref_w[i] = 0.0
        hrg.pend_p_pre[i] = 0.0
    for i in range(4):
        hrg.prev_rot[i] = 0.0
        hrg.pend_q_hyp[i] = 0.0
    for c in range(2):
        hrg.ctrl_frz_s[c] = 0.0
        hrg.ctrl_has_prev[c] = 0
        for k in range(3):
            hrg.ctrl_pos[c, k] = 0.0
            hrg.ctrl_prev_pos[c, k] = 0.0
            hrg.pend_ctrl_pre_pos[c, k] = 0.0
        for k in range(4):
            hrg.ctrl_rot[c, k] = 0.0
            hrg.ctrl_prev_rot[c, k] = 0.0
            hrg.pend_ctrl_pre_rot[c, k] = 0.0
    for i in range(_DT_CAP):
        hrg.dt_hist[i] = 0.0
    for r in range(3):
        for j in range(_SNAP_CAP):
            hrg.s_ids[r, j] = -1
            for c in range(4):
                hrg.s_q4[r, j, c] = 0.0
    for i in range(9):
        hrg.f64[i] = 0.0
    for i in range(12):
        hrg.i64[i] = 0
    for i in range(10):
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
    ctrl_mask: int,
) -> int:
    f64 = hrg.f64
    i64 = hrg.i64
    u8 = hrg.u8
    f64[HRG_F64_LAST_DYAW_RAD] = 0.0
    prev_ns = i64[HRG_I64_LAST_NS]
    dt_s = 0.0 if (prev_ns == 0 or now_ns <= prev_ns) else (now_ns - prev_ns) * 1e-9
    i64[HRG_I64_LAST_NS] = now_ns

    # Capture pre-tick non-frozen controller availability before updating G1 freeze timers
    pre_ctrl_mask = 0
    for c in range(2):
        if hrg.ctrl_has_prev[c] != 0 and hrg.ctrl_frz_s[c] < CTRL_G1_FREEZE_S:
            pre_ctrl_mask |= (1 << c)

    valid_ctrl_mask = 0
    for c in range(2):
        bit = 1 << c
        if (ctrl_mask & bit) != 0:
            cpx, cpy, cpz = hrg.ctrl_pos[c, 0], hrg.ctrl_pos[c, 1], hrg.ctrl_pos[c, 2]
            cw, cx, cy, cz = hrg.ctrl_rot[c, 0], hrg.ctrl_rot[c, 1], hrg.ctrl_rot[c, 2], hrg.ctrl_rot[c, 3]
            cn2 = cw * cw + cx * cx + cy * cy + cz * cz
            if math.isfinite(cpx + cpy + cpz) and math.isfinite(cn2) and cn2 > 1e-8:
                invn = 1.0 / math.sqrt(cn2)
                cw, cx, cy, cz = cw * invn, cx * invn, cy * invn, cz * invn
                if cw < 0.0 or (cw == 0.0 and (cx < 0.0 or (cx == 0.0 and (cy < 0.0 or (cy == 0.0 and cz < 0.0))))):
                    cw, cx, cy, cz = -cw, -cx, -cy, -cz
                hrg.ctrl_rot[c, 0], hrg.ctrl_rot[c, 1], hrg.ctrl_rot[c, 2], hrg.ctrl_rot[c, 3] = cw, cx, cy, cz
                valid_ctrl_mask |= bit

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
        u8[HRG_U8_PEND_ACTIVE] = 0
        u8[HRG_U8_DR_HAS_REF] = 0
        f64[HRG_F64_OPTICAL_HOLD_S] = 0.0
        f64[HRG_F64_LOST_FROZEN_S] += clamp(dt_s, 0.0, 1.0)
        f64[HRG_F64_DEBOUNCE_S] = RETURN_DEBOUNCE_S
        u8[HRG_U8_HAS_FD_VEL] = 0
        u8[HRG_U8_IS_HMD_LOST] = 1
        u8[HRG_U8_IS_STABILIZING] = 1
        i64[HRG_I64_LAST_EVENT] = 2
        i64[HRG_I64_RECENTER_EPOCH] += 1
        _update_ctrl_g1_njit(hrg, 0, dt_s)
        return 2

    is_stall = dt_s > HOST_STALL_DT_S
    if (not is_stall) and u8[HRG_U8_HAS_PREV] == 1 and u8[HRG_U8_WAS_LOST] == 0 and i64[HRG_I64_DT_CNT] >= 5 and dt_s > STALL_MIN_DT_S:
        med = float(np.median(hrg.dt_hist[: i64[HRG_I64_DT_CNT]]))
        is_stall = med > 0.0 and dt_s > STALL_MEDIAN_MULT * med

    if u8[HRG_U8_HAS_PREV] == 0 or u8[HRG_U8_WAS_LOST] == 1 or is_stall:
        ev = 0 if u8[HRG_U8_HAS_PREV] == 0 else (4 if u8[HRG_U8_WAS_LOST] == 1 else 3)
        _snap_state(hrg, px, py, pz, qw, qx, qy, qz, v_fin, vx, vy, vz, n_cur, now_ns)
        u8[HRG_U8_HAS_PREV] = 1
        u8[HRG_U8_PEND_ACTIVE] = 0
        u8[HRG_U8_DR_HAS_REF] = 0
        f64[HRG_F64_OPTICAL_HOLD_S] = 0.0
        i64[HRG_I64_LAST_CHANGE_NS] = now_ns
        f64[HRG_F64_LOST_FROZEN_S] = 0.0
        u8[HRG_U8_WAS_LOST] = 0
        u8[HRG_U8_IS_HMD_LOST] = 0
        i64[HRG_I64_LAST_EVENT] = ev
        _update_ctrl_g1_njit(hrg, valid_ctrl_mask, 0.0)
        if ev == 0:
            u8[HRG_U8_IS_STABILIZING] = 0
        else:
            f64[HRG_F64_DEBOUNCE_S] = RETURN_DEBOUNCE_S
            u8[HRG_U8_HAS_FD_VEL] = 0
            u8[HRG_U8_IS_STABILIZING] = 1
            i64[HRG_I64_RECENTER_EPOCH] += 1
        return ev

    pre_frozen = max(f64[HRG_F64_LOST_FROZEN_S], (now_ns - i64[HRG_I64_LAST_CHANGE_NS]) * 1e-9)
    pre_hold = max(pre_frozen, f64[HRG_F64_OPTICAL_HOLD_S])
    p0, p1, p2 = hrg.prev_pos[0], hrg.prev_pos[1], hrg.prev_pos[2]
    r0, r1, r2, r3 = hrg.prev_rot[0], hrg.prev_rot[1], hrg.prev_rot[2], hrg.prev_rot[3]
    dx, dy, dz = px - p0, py - p1, pz - p2
    dp = math.sqrt(dx * dx + dy * dy + dz * dz)
    d_rot = qangle_r_s(qw, qx, qy, qz, r0, r1, r2, r3) * RAD_TO_DEG
    changed = not (
        _beq(px, p0) and _beq(py, p1) and _beq(pz, p2)
        and _beq(qw, r0) and _beq(qx, r1) and _beq(qy, r2) and _beq(qz, r3)
    )
    dt_chg_s = max((now_ns - i64[HRG_I64_LAST_CHANGE_NS]) * 1e-9, 0.004) if changed else max(dt_s, 0.004)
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

    is_jump = dp > JUMP_POS_M or d_rot > JUMP_ROT_DEG or accel_jump

    # Unified 0th-order (bit-freeze) + 1st-order (6-DoF constant-screw dead-reckoning) optical-hold integrator
    in_optical_hold = False
    if not is_jump:
        if not changed:
            if u8[HRG_U8_DR_HAS_REF] == 1:
                f64[HRG_F64_OPTICAL_HOLD_S] += clamp(dt_s, 0.0, 1.0)
            in_optical_hold = True
        else:
            qdw, qdx, qdy, qdz = qmul_s(qw, qx, qy, qz, r0, -r1, -r2, -r3)
            if qdw < 0.0:
                qdw, qdx, qdy, qdz = -qdw, -qdx, -qdy, -qdz
            vn = math.sqrt(qdx * qdx + qdy * qdy + qdz * qdz)
            if dp > DR_MIN_DP_M and d_rot > DR_MIN_DROT_DEG and vn > 1e-12:
                vhx, vhy, vhz = dx / dp, dy / dp, dz / dp
                whx, why, whz = qdx / vn, qdy / vn, qdz / vn
                rat = dp / d_rot
                same_screw = False
                if u8[HRG_U8_DR_HAS_REF] == 1:
                    c1 = vhx * hrg.dr_ref_v[0] + vhy * hrg.dr_ref_v[1] + vhz * hrg.dr_ref_v[2]
                    c2 = whx * hrg.dr_ref_w[0] + why * hrg.dr_ref_w[1] + whz * hrg.dr_ref_w[2]
                    r_ref = f64[HRG_F64_DR_REF_RAT]
                    if c1 >= DR_COS_THRESH and c2 >= DR_COS_THRESH and abs(rat - r_ref) <= DR_RATIO_REL_TOL * max(r_ref, 1e-9):
                        same_screw = True
                if same_screw:
                    f64[HRG_F64_OPTICAL_HOLD_S] += clamp(dt_s, 0.0, 1.0)
                    in_optical_hold = True
                else:
                    f64[HRG_F64_OPTICAL_HOLD_S] = 0.0
                    u8[HRG_U8_DR_HAS_REF] = 1
                    hrg.dr_ref_v[0], hrg.dr_ref_v[1], hrg.dr_ref_v[2] = vhx, vhy, vhz
                    hrg.dr_ref_w[0], hrg.dr_ref_w[1], hrg.dr_ref_w[2] = whx, why, whz
                    f64[HRG_F64_DR_REF_RAT] = rat
            else:
                f64[HRG_F64_OPTICAL_HOLD_S] = 0.0
                u8[HRG_U8_DR_HAS_REF] = 0

    if is_jump:
        f64[HRG_F64_DEBOUNCE_S] = RETURN_DEBOUNCE_S
        f64[HRG_F64_LOST_FROZEN_S] = 0.0
        f64[HRG_F64_OPTICAL_HOLD_S] = 0.0
        u8[HRG_U8_DR_HAS_REF] = 0
        u8[HRG_U8_HAS_FD_VEL] = 0
        u8[HRG_U8_IS_HMD_LOST] = 0
        u8[HRG_U8_IS_STABILIZING] = 1

        dyaw = extract_vertical_yaw_rad_s(r0, r1, r2, r3, qw, qx, qy, qz)
        hy = 0.5 * dyaw
        qhw, qhx, qhy, qhz = qmul_s(math.cos(hy), 0.0, math.sin(hy), 0.0, r0, r1, r2, r3)
        se2_err0 = qangle_r_s(qw, qx, qy, qz, qhw, qhx, qhy, qhz) * RAD_TO_DEG

        ev = 4 if pre_frozen >= PRECUT_FROZEN_S else (3 if (pre_hold >= DR_HOLD_STALL_S or pre_frozen >= BIT_FREEZE_STALL_S or se2_err0 > SE2_TILT_MAX_DEG) else 1)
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

        if ev == 1:
            if u8[HRG_U8_PEND_ACTIVE] == 1:
                if u8[HRG_U8_PEND_CTRL_OK] == 0:
                    u8[HRG_U8_PEND_ACTIVE] = 0
                    ev = 3
                else:
                    prev_tot = f64[HRG_F64_PEND_DYAW_RAD]
                    new_tot = _wrap_rad_s(prev_tot + dyaw)
                    if abs(prev_tot) > math.radians(10.0) and abs(new_tot) < 0.5 * abs(prev_tot):
                        u8[HRG_U8_PEND_ACTIVE] = 0
                        ev = 4
                    else:
                        f64[HRG_F64_PEND_DYAW_RAD] = new_tot
            else:
                f64[HRG_F64_PEND_DYAW_RAD] = dyaw

            if ev == 1:
                u8[HRG_U8_PEND_ACTIVE] = 1
                i64[HRG_I64_PEND_START_NS] = now_ns
                f64[HRG_F64_PEND_CUT_DYAW_RAD] = dyaw
                hrg.pend_p_pre[0], hrg.pend_p_pre[1], hrg.pend_p_pre[2] = p0, p1, p2
                hrg.pend_q_hyp[0], hrg.pend_q_hyp[1], hrg.pend_q_hyp[2], hrg.pend_q_hyp[3] = qhw, qhx, qhy, qhz
                i64[HRG_I64_PEND_CTRL_MASK] = pre_ctrl_mask
                for c in range(2):
                    for k in range(3):
                        hrg.pend_ctrl_pre_pos[c, k] = hrg.ctrl_prev_pos[c, k]
                    for k in range(4):
                        hrg.pend_ctrl_pre_rot[c, k] = hrg.ctrl_prev_rot[c, k]
                ctrl_ok = (pre_ctrl_mask == 0) or _check_ctrl_se2_njit(
                    hrg, px, py, pz, p0, p1, p2, dyaw, valid_ctrl_mask, pre_ctrl_mask,
                )
                u8[HRG_U8_PEND_CTRL_OK] = 1 if ctrl_ok else 0
                ev = 3
        else:
            u8[HRG_U8_PEND_ACTIVE] = 0

        _update_ctrl_g1_njit(hrg, valid_ctrl_mask, dt_s)
        i64[HRG_I64_RECENTER_EPOCH] += 1
        _snap_state(hrg, px, py, pz, qw, qx, qy, qz, v_fin, vx, vy, vz, n_cur, now_ns)
        i64[HRG_I64_LAST_EVENT] = ev
        return ev

    _update_ctrl_g1_njit(hrg, valid_ctrl_mask, dt_s)

    if 0.0005 <= dt_s <= HOST_STALL_DT_S:
        hrg.dt_hist[i64[HRG_I64_DT_IDX]] = dt_s
        i64[HRG_I64_DT_IDX] = (i64[HRG_I64_DT_IDX] + 1) % _DT_CAP
        i64[HRG_I64_DT_CNT] = min(_DT_CAP, i64[HRG_I64_DT_CNT] + 1)
    f64[HRG_F64_LOST_FROZEN_S] = 0.0

    # Rigid SE(2) settlement filter: confirm candidate cut over CONFIRM_WINDOW_S before committing yawFix
    if u8[HRG_U8_PEND_ACTIVE] == 1:
        f64[HRG_F64_DEBOUNCE_S] = RETURN_DEBOUNCE_S
        elapsed_s = (now_ns - i64[HRG_I64_PEND_START_NS]) * 1e-9
        if u8[HRG_U8_PEND_CTRL_OK] == 0 and elapsed_s <= CTRL_STAGGER_S:
            if _check_ctrl_se2_njit(
                hrg, px, py, pz,
                hrg.pend_p_pre[0], hrg.pend_p_pre[1], hrg.pend_p_pre[2],
                f64[HRG_F64_PEND_CUT_DYAW_RAD],
                valid_ctrl_mask, int(i64[HRG_I64_PEND_CTRL_MASK]),
            ):
                u8[HRG_U8_PEND_CTRL_OK] = 1

        se2_err = qangle_r_s(
            qw, qx, qy, qz,
            hrg.pend_q_hyp[0], hrg.pend_q_hyp[1], hrg.pend_q_hyp[2], hrg.pend_q_hyp[3],
        ) * RAD_TO_DEG
        step_omega = d_rot / dt_chg_s

        abort_ev = 0
        if u8[HRG_U8_PEND_CTRL_OK] == 0 and elapsed_s > CTRL_STAGGER_S:
            abort_ev = 3
        elif d_rot > SNAPBACK_STEP_DEG and step_omega > SNAPBACK_OMEGA_DEG_S:
            abort_ev = 4
        elif se2_err > SE2_TILT_MAX_DEG + SE2_SETTLE_RATE_DEG_S * elapsed_s:
            abort_ev = 3
        elif f64[HRG_F64_OPTICAL_HOLD_S] >= DR_HOLD_STALL_S:
            abort_ev = 3

        if abort_ev != 0:
            u8[HRG_U8_PEND_ACTIVE] = 0
            u8[HRG_U8_HAS_FD_VEL] = 0
            u8[HRG_U8_IS_HMD_LOST] = 0
            u8[HRG_U8_IS_STABILIZING] = 1
            i64[HRG_I64_RECENTER_EPOCH] += 1
            _snap_state(hrg, px, py, pz, qw, qx, qy, qz, v_fin, vx, vy, vz, n_cur, now_ns)
            i64[HRG_I64_LAST_EVENT] = abort_ev
            return abort_ev

        if elapsed_s >= CONFIRM_WINDOW_S:
            u8[HRG_U8_PEND_ACTIVE] = 0
            pend_dyaw = f64[HRG_F64_PEND_DYAW_RAD]
            f64[HRG_F64_LAST_DYAW_RAD] = pend_dyaw
            i64[HRG_I64_RECENTER_COUNT] += 1
            f64[HRG_F64_TOTAL_SHIFT_DEG] += pend_dyaw * RAD_TO_DEG
            i64[HRG_I64_RECENTER_EPOCH] += 1
            u8[HRG_U8_IS_HMD_LOST] = 0
            u8[HRG_U8_IS_STABILIZING] = 1
            _snap_state(hrg, px, py, pz, qw, qx, qy, qz, v_fin, vx, vy, vz, n_cur, now_ns)
            i64[HRG_I64_LAST_EVENT] = 1
            return 1

    if f64[HRG_F64_DEBOUNCE_S] > 0.0 and u8[HRG_U8_PEND_ACTIVE] == 0:
        f64[HRG_F64_DEBOUNCE_S] = max(0.0, f64[HRG_F64_DEBOUNCE_S] - clamp(dt_s, 0.0, HOST_STALL_DT_S))

    if (in_optical_hold or ((not has_vel) and dp < MICRO_DRIFT_POS_M and d_rot < MICRO_DRIFT_ROT_DEG)) and i64[HRG_I64_SNAP0_CNT] > 0:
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
    u8[HRG_U8_IS_STABILIZING] = 1 if (f64[HRG_F64_DEBOUNCE_S] > 0.0 or u8[HRG_U8_PEND_ACTIVE] == 1) else 0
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


def _fill_ctrl_slot(hrg: HmdRecenterState, slot: int, trk: Optional[Tracker], t_ns: int) -> int:
    if (
        trk is None
        or (not trk.send_data)
        or (not trk.has_pos)
        or (not trk.has_rot)
        or (trk.last_data_tick_ns > 0 and (t_ns - trk.last_data_tick_ns) * 1e-6 > MAX_HMD_AGE_MS)
    ):
        return 0
    p = trk.pos
    q = trk.get_adjusted_rot(hrg.tmp_q)
    hrg.ctrl_pos[slot, 0], hrg.ctrl_pos[slot, 1], hrg.ctrl_pos[slot, 2] = p[0], p[1], p[2]
    hrg.ctrl_rot[slot, 0], hrg.ctrl_rot[slot, 1], hrg.ctrl_rot[slot, 2], hrg.ctrl_rot[slot, 3] = q[0], q[1], q[2], q[3]
    return 1 << slot


class HmdRecenterGuard:
    """Thin facade owning HmdRecenterState and delegating hot ticks to hrg_update_njit."""

    __slots__ = ("state",)
    Event = Event
    RETURN_DEBOUNCE_S = RETURN_DEBOUNCE_S
    CONFIRM_WINDOW_S = CONFIRM_WINDOW_S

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
    def is_pending_recenter(self) -> bool:
        return bool(self.state.u8[HRG_U8_PEND_ACTIVE])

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

    def update(
        self,
        head_tracker: Optional[Tracker],
        body_trackers: Sequence[Tracker],
        now_ns: Optional[int] = None,
        left_hand: Optional[Tracker] = None,
        right_hand: Optional[Tracker] = None,
    ) -> Event:
        hrg = self.state
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        ctrl_mask = _fill_ctrl_slot(hrg, 0, left_hand, t_ns) | _fill_ctrl_slot(hrg, 1, right_hand, t_ns)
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
        ev_code = int(hrg_update_njit(hrg, hmd_ok, p_now, q_now, has_vel, v_now, s_ids2, s_q4_2, n_cur, t_ns, ctrl_mask))
        ev = _EVENTS[ev_code]
        if ev == Event.RECENTER_SHIFT:
            dyaw = float(hrg.f64[HRG_F64_LAST_DYAW_RAD])
            for t in body_trackers:
                if _is_phys_imu(t):
                    t.apply_playspace_yaw_shift(dyaw)
        return ev


__all__ = [
    "CONFIRM_WINDOW_S",
    "CTRL_G1_FREEZE_S",
    "CTRL_SE2_MAX_POS_M",
    "CTRL_SE2_MAX_ROT_DEG",
    "CTRL_STAGGER_S",
    "DR_COS_THRESH",
    "DR_HOLD_STALL_S",
    "DR_MIN_DP_M",
    "DR_MIN_DROT_DEG",
    "DR_RATIO_REL_TOL",
    "Event",
    "HRG_F64_DEBOUNCE_S",
    "HRG_F64_DR_REF_RAT",
    "HRG_F64_LAST_DYAW_RAD",
    "HRG_F64_LOST_FROZEN_S",
    "HRG_F64_OPTICAL_HOLD_S",
    "HRG_F64_PEND_CUT_DYAW_RAD",
    "HRG_F64_PEND_DYAW_RAD",
    "HRG_F64_TOTAL_SHIFT_DEG",
    "HRG_F64_VEL_FROZEN_S",
    "HRG_I64_ANCHOR_NS",
    "HRG_I64_DT_CNT",
    "HRG_I64_DT_IDX",
    "HRG_I64_LAST_CHANGE_NS",
    "HRG_I64_LAST_EVENT",
    "HRG_I64_LAST_NS",
    "HRG_I64_PEND_CTRL_MASK",
    "HRG_I64_PEND_START_NS",
    "HRG_I64_RECENTER_COUNT",
    "HRG_I64_RECENTER_EPOCH",
    "HRG_I64_SNAP0_CNT",
    "HRG_I64_SNAP1_CNT",
    "HRG_U8_DR_HAS_REF",
    "HRG_U8_HAS_FD_VEL",
    "HRG_U8_HAS_NZ_VEL",
    "HRG_U8_HAS_PREV",
    "HRG_U8_HAS_PREV_VEL",
    "HRG_U8_IS_HMD_LOST",
    "HRG_U8_IS_STABILIZING",
    "HRG_U8_PEND_ACTIVE",
    "HRG_U8_PEND_CTRL_OK",
    "HRG_U8_WAS_LOST",
    "HmdRecenterGuard",
    "HmdRecenterState",
    "RETURN_DEBOUNCE_S",
    "SE2_SETTLE_RATE_DEG_S",
    "SE2_TILT_MAX_DEG",
    "SNAPBACK_OMEGA_DEG_S",
    "SNAPBACK_STEP_DEG",
    "extract_vertical_yaw_rad",
    "extract_vertical_yaw_rad_s",
    "hmd_recenter_guard_tick_njit",
    "hrg_reset_njit",
    "hrg_update_njit",
    "make_hmd_recenter_state",
]
