"""StayAligned yaw-drift correction and SHARK slot gating (SlimeVR @ 0b6adc1a4)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple, Optional

import numpy as np
from numba import njit
from numba.extending import register_jitable

from shark_py.slimevr.math_quat import (
    EulerOrder,
    mat3_to_euler_s,
    qangle_r_s,
    qmul_s,
    qrot_s,
    qrot_y_s,
    qto_mat3_s,
    wrap_rad,
)
from shark_py.slimevr.tracker import (
    F3_MAG_ENABLED,
    F_EXT6,
    F_IMU,
    F_SEND,
    TrackerSoA,
    tracker_get_adjusted_rot_s_njit,
)

_EULER_YZX: int = int(EulerOrder.YZX)
_D2R: float = math.pi / 180.0
_MIN_ON_SIDE_RAD: float = 30.0 * _D2R
_REST_MAX_ROT_RAD: float = 2.0 * _D2R
_REST_ENTER_NS: int = 1_000_000_000
_REST_MOVE_NS: int = 3_000_000_000

W_CENTER_HEAD: float = 0.5
W_CENTER_UB: float = 1.0
W_CENTER_UL: float = 0.4
W_CENTER_LL: float = 0.3

W_ERR_LOCKED: float = 10.0
W_ERR_CENTER: float = 2.0
W_ERR_NEIGHBOR: float = 1.0

TP_NONE, TP_TOP_UP, TP_TOP_DOWN, TP_FRONT_UP, TP_FRONT_DOWN, TP_ON_SIDE = 0, 1, 2, 3, 4, 5
PP_UNKNOWN, PP_STANDING, PP_SITTING_CHAIR, PP_SITTING_GROUND, PP_LYING_BACK, PP_KNEELING = 0, 1, 2, 3, 4, 5
RS_MOVING, RS_AT_REST, RS_RECENTLY_AT_REST = 0, 1, 2

_RATE_GOOD: float = 0.15 * _D2R
_RATE_OK: float = 0.20 * _D2R
_RATE_BAD: float = 0.40 * _D2R
_IMU_YAW_RATE_RAD_S: dict[str, float] = {
    "MPU9250": 0.0,
    "MPU6500": _RATE_BAD,
    "BNO080": _RATE_GOOD,
    "BNO085": _RATE_GOOD,
    "BNO055": _RATE_BAD,
    "MPU6050": _RATE_BAD,
    "BNO086": _RATE_GOOD,
    "BMI160": _RATE_BAD,
    "ICM20948": _RATE_BAD,
    "ICM42688": _RATE_OK,
    "BMI270": _RATE_OK,
    "LSM6DS3TRC": _RATE_BAD,
    "LSM6DSV": _RATE_GOOD,
    "LSM6DSO": _RATE_OK,
    "LSM6DSR": _RATE_GOOD,
    "ICM45686": _RATE_GOOD,
    "ICM45605": _RATE_GOOD,
    "ICM55686": _RATE_GOOD,
}

_IMU_HIP, _IMU_WAIST, _IMU_CHEST, _IMU_L_THIGH, _IMU_R_THIGH, _IMU_L_SHIN, _IMU_R_SHIN, _IMU_L_UA, _IMU_R_UA = range(9)

# StayAlignedState fixed TrackerPosition slot count (0..50) and typed scalar indices
N_SA_SLOTS: int = 51

SA_F64_STAND_UL_DEG: int = 0
SA_F64_STAND_LL_DEG: int = 1
SA_F64_STAND_FT_DEG: int = 2
SA_F64_SIT_UL_DEG: int = 3
SA_F64_SIT_LL_DEG: int = 4
SA_F64_SIT_FT_DEG: int = 5
SA_F64_FLAT_UL_DEG: int = 6
SA_F64_FLAT_LL_DEG: int = 7
SA_F64_FLAT_FT_DEG: int = 8
SA_F64_LEN: int = 9

SA_I64_NEXT_IDX: int = 0
SA_I64_LAST_NOW_NS: int = 1
SA_I64_LEN: int = 2

SA_U8_ENABLED: int = 0
SA_U8_EXTRA_YAW: int = 1
SA_U8_HIDE_YAW: int = 2
SA_U8_SETUP_COMPLETE: int = 3
SA_U8_STAND_EN: int = 4
SA_U8_SIT_EN: int = 5
SA_U8_FLAT_EN: int = 6
SA_U8_PAUSE_STOCK: int = 7
SA_U8_LEN: int = 8


class StayAlignedState(NamedTuple):
    """Numba-native flat SoA state for StayAligned indexed by TrackerPosition (0..50)."""
    yaw_corr: np.ndarray          # (51,) float64
    rest_s: np.ndarray            # (51,) float64
    yaw_err: np.ndarray           # (51, 3) float64
    state_vec: np.ndarray         # (51, 5) float64
    last_rot: np.ndarray          # (51, 4) float64
    locked_rot: np.ndarray        # (51, 4) float64
    extra_yaw_rad: np.ndarray     # (51,) float64 - SHARK downstream yaw rad
    pose_params: np.ndarray       # (9,) float64
    rest_state: np.ndarray        # (51,) int32
    pose_kind: np.ndarray         # (51,) int32
    start_time_ns: np.ndarray     # (51,) int64
    last_rot_time_ns: np.ndarray  # (51,) int64
    locked: np.ndarray            # (51,) uint8
    hide_corr: np.ndarray         # (51,) uint8
    has_sa: np.ndarray            # (51,) uint8
    f64: np.ndarray               # (SA_F64_LEN,) float64
    i64: np.ndarray               # (SA_I64_LEN,) int64
    u8: np.ndarray                # (SA_U8_LEN,) uint8
    work_q4: np.ndarray           # (4,) float64
    work_m9: np.ndarray           # (9,) float64
    work_all_tpos: np.ndarray     # (51,) int32
    work_ub_tpos: np.ndarray      # (5,) int32
    work_live_ub_tpos: np.ndarray # (5,) int32


def make_stay_aligned_state(
    *,
    enabled: bool = False,
    extra_yaw_correction: bool = False,
    hide_yaw_correction: bool = False,
    setup_complete: bool = False,
    standing_enabled: bool = False,
    standing_ul_deg: float = 0.0,
    standing_ll_deg: float = 0.0,
    standing_ft_deg: float = 0.0,
    sitting_enabled: bool = False,
    sitting_ul_deg: float = 0.0,
    sitting_ll_deg: float = 0.0,
    sitting_ft_deg: float = 0.0,
    flat_enabled: bool = False,
    flat_ul_deg: float = 0.0,
    flat_ll_deg: float = 0.0,
    flat_ft_deg: float = 0.0,
) -> StayAlignedState:
    """Allocate a clean C-contiguous StayAlignedState with zero Python objects."""
    last_rot = np.zeros((N_SA_SLOTS, 4), dtype=np.float64)
    last_rot[:, 0] = 1.0
    locked_rot = np.zeros((N_SA_SLOTS, 4), dtype=np.float64)
    locked_rot[:, 0] = 1.0
    f64 = np.array(
        [
            float(standing_ul_deg), float(standing_ll_deg), float(standing_ft_deg),
            float(sitting_ul_deg), float(sitting_ll_deg), float(sitting_ft_deg),
            float(flat_ul_deg), float(flat_ll_deg), float(flat_ft_deg),
        ],
        dtype=np.float64,
    )
    i64 = np.zeros(SA_I64_LEN, dtype=np.int64)
    u8 = np.array(
        [
            1 if enabled else 0,
            1 if extra_yaw_correction else 0,
            1 if hide_yaw_correction else 0,
            1 if setup_complete else 0,
            1 if standing_enabled else 0,
            1 if sitting_enabled else 0,
            1 if flat_enabled else 0,
            0,
        ],
        dtype=np.uint8,
    )
    return StayAlignedState(
        yaw_corr=np.zeros(N_SA_SLOTS, dtype=np.float64),
        rest_s=np.zeros(N_SA_SLOTS, dtype=np.float64),
        yaw_err=np.zeros((N_SA_SLOTS, 3), dtype=np.float64),
        state_vec=np.zeros((N_SA_SLOTS, 5), dtype=np.float64),
        last_rot=last_rot,
        locked_rot=locked_rot,
        extra_yaw_rad=np.zeros(N_SA_SLOTS, dtype=np.float64),
        pose_params=np.zeros(9, dtype=np.float64),
        rest_state=np.zeros(N_SA_SLOTS, dtype=np.int32),
        pose_kind=np.zeros(N_SA_SLOTS, dtype=np.int32),
        start_time_ns=np.zeros(N_SA_SLOTS, dtype=np.int64),
        last_rot_time_ns=np.zeros(N_SA_SLOTS, dtype=np.int64),
        locked=np.zeros(N_SA_SLOTS, dtype=np.uint8),
        hide_corr=np.zeros(N_SA_SLOTS, dtype=np.uint8),
        has_sa=np.zeros(N_SA_SLOTS, dtype=np.uint8),
        f64=f64,
        i64=i64,
        u8=u8,
        work_q4=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        work_m9=np.zeros(9, dtype=np.float64),
        work_all_tpos=np.zeros(N_SA_SLOTS, dtype=np.int32),
        work_ub_tpos=np.zeros(5, dtype=np.int32),
        work_live_ub_tpos=np.zeros(5, dtype=np.int32),
    )


@njit(nogil=True, cache=True)
def _tracker_pose_i(qw: float, qx: float, qy: float, qz: float) -> int:
    _, xd, _ = qrot_s(qw, qx, qy, qz, 1.0, 0.0, 0.0)
    _, yd, _ = qrot_s(qw, qx, qy, qz, 0.0, 1.0, 0.0)
    _, zd, _ = qrot_s(qw, qx, qy, qz, 0.0, 0.0, 1.0)
    xa, ya, za = abs(xd), abs(yd), abs(zd)
    if xa >= ya and xa >= za:
        return TP_ON_SIDE
    if ya >= xa and ya >= za:
        return TP_TOP_UP if yd >= 0.0 else TP_TOP_DOWN
    return TP_FRONT_DOWN if zd >= 0.0 else TP_FRONT_UP


@njit(nogil=True, cache=True)
def _has_tracker_yaw(qw: float, qx: float, qy: float, qz: float) -> bool:
    ux, uy, uz = qrot_s(qw, qx, qy, qz, 1.0, 0.0, 0.0)
    return math.atan2(math.hypot(ux, uz), uy) > _MIN_ON_SIDE_RAD


@njit(nogil=True, cache=True)
def _tracker_yaw_yzx(qw: float, qx: float, qy: float, qz: float, extra_rad: float, m9: np.ndarray) -> float:
    qto_mat3_s(qw, qx, qy, qz, m9, 0)
    _, ey, _ = mat3_to_euler_s(_EULER_YZX, m9, 0)
    b = wrap_rad(ey)
    return wrap_rad(b + wrap_rad(extra_rad)) if extra_rad != 0.0 else b


@njit(nogil=True, cache=True)
def _locked_yaw_err(
    qw: float, qx: float, qy: float, qz: float,
    rw: float, rx: float, ry: float, rz: float,
) -> float:
    txx, txy, txz = qrot_s(rw, rx, ry, rz, 1.0, 0.0, 0.0)
    tyx, tyy, tyz = qrot_s(rw, rx, ry, rz, 0.0, 1.0, 0.0)
    tzx, tzy, tzz = qrot_s(rw, rx, ry, rz, 0.0, 0.0, 1.0)
    xs, ys, zs = abs(txy), abs(tyy), abs(tzy)
    if xs <= ys and xs <= zs:
        ax, _, az = qrot_s(qw, qx, qy, qz, 1.0, 0.0, 0.0)
        tx, tz = txx, txz
    elif ys <= xs and ys <= zs:
        ax, _, az = qrot_s(qw, qx, qy, qz, 0.0, 1.0, 0.0)
        tx, tz = tyx, tyz
    else:
        ax, _, az = qrot_s(qw, qx, qy, qz, 0.0, 0.0, 1.0)
        tx, tz = tzx, tzz
    return wrap_rad(wrap_rad(math.atan2(tz, tx)) - wrap_rad(math.atan2(az, ax)))


@njit(nogil=True, cache=True)
def _rest_detector_step(
    raw_q4: np.ndarray, adj_q4: np.ndarray, now_ns: int,
    rstate: int, start_ns: int, last_ns: int,
    last_q4: np.ndarray, locked_q4: np.ndarray, locked: bool,
):
    if rstate == RS_RECENTLY_AT_REST and now_ns > start_ns + _REST_MOVE_NS:
        rstate = RS_MOVING
        start_ns = now_ns
        last_ns = now_ns
        last_q4[0], last_q4[1], last_q4[2], last_q4[3] = raw_q4[0], raw_q4[1], raw_q4[2], raw_q4[3]
    ang = qangle_r_s(
        last_q4[0], last_q4[1], last_q4[2], last_q4[3],
        raw_q4[0], raw_q4[1], raw_q4[2], raw_q4[3],
    )
    if rstate == RS_MOVING or rstate == RS_RECENTLY_AT_REST:
        if ang > _REST_MAX_ROT_RAD:
            last_q4[0], last_q4[1], last_q4[2], last_q4[3] = raw_q4[0], raw_q4[1], raw_q4[2], raw_q4[3]
            last_ns = now_ns
        elif now_ns > last_ns + _REST_ENTER_NS:
            rstate = RS_AT_REST
            start_ns = now_ns
            last_ns = now_ns
            last_q4[0], last_q4[1], last_q4[2], last_q4[3] = raw_q4[0], raw_q4[1], raw_q4[2], raw_q4[3]
    elif rstate == RS_AT_REST and ang > _REST_MAX_ROT_RAD:
        rstate = RS_RECENTLY_AT_REST
        start_ns = now_ns
        last_ns = now_ns
        last_q4[0], last_q4[1], last_q4[2], last_q4[3] = raw_q4[0], raw_q4[1], raw_q4[2], raw_q4[3]
    if rstate == RS_AT_REST:
        if not locked:
            locked_q4[0], locked_q4[1], locked_q4[2], locked_q4[3] = adj_q4[0], adj_q4[1], adj_q4[2], adj_q4[3]
            locked = True
    else:
        locked = False
    dt_rest = (now_ns - last_ns) * 1e-9
    return rstate, start_ns, last_ns, locked, (dt_rest if dt_rest > 0.0 else 0.0)


@njit(nogil=True, cache=True)
def _eval_cand_errs(
    cand: float,
    bw: float, bx: float, by: float, bz: float,
    rw: float, rx: float, ry: float, rz: float,
    mode: int, extra_self: float, has_c: bool, c_tgt: float,
    n_nb: int, pose_params: np.ndarray, m9: np.ndarray,
):
    yw, yx, yy, yz = qrot_y_s(cand)
    qw, qx, qy, qz = qmul_s(yw, yx, yy, yz, bw, bx, by, bz)
    e0 = 0.0
    e1 = 0.0
    e2 = 0.0
    if mode == 2:
        e0 = wrap_rad(abs(_locked_yaw_err(qw, qx, qy, qz, rw, rx, ry, rz)))
    elif mode == 1:
        sy = _tracker_yaw_yzx(qw, qx, qy, qz, extra_self, m9)
        if has_c:
            e1 = wrap_rad(abs(wrap_rad(c_tgt - sy)))
        s2 = 0.0
        for k in range(n_nb):
            e = wrap_rad(pose_params[6 + k] - sy)
            s2 += e * e
        e2 = wrap_rad(math.sqrt(s2))
    return e0, e1, e2


@njit(nogil=True, cache=True)
def _stay_aligned_adjust_tick_core(
    bw: float, bx: float, by: float, bz: float,
    rw: float, rx: float, ry: float, rz: float,
    pose_params: np.ndarray, dt_s: float, state_vec: np.ndarray, m9: np.ndarray,
) -> float:
    mode = int(pose_params[0])
    step = wrap_rad(pose_params[1] * dt_s)
    extra_self = pose_params[2]
    has_c = pose_params[3] > 0.5
    c_tgt = pose_params[4]
    n_nb = int(pose_params[5])
    cur_yc = state_vec[0]
    c0 = cur_yc
    c1 = wrap_rad(cur_yc + step)
    c2 = wrap_rad(cur_yc - step)
    e00, e01, e02 = _eval_cand_errs(c0, bw, bx, by, bz, rw, rx, ry, rz, mode, extra_self, has_c, c_tgt, n_nb, pose_params, m9)
    e10, e11, e12 = _eval_cand_errs(c1, bw, bx, by, bz, rw, rx, ry, rz, mode, extra_self, has_c, c_tgt, n_nb, pose_params, m9)
    e20, e21, e22 = _eval_cand_errs(c2, bw, bx, by, bz, rw, rx, ry, rz, mode, extra_self, has_c, c_tgt, n_nb, pose_params, m9)
    pos_d = wrap_rad(
        wrap_rad(
            wrap_rad(wrap_rad(e10 - e00) * W_ERR_LOCKED)
            + wrap_rad(wrap_rad(e11 - e01) * W_ERR_CENTER)
        )
        + wrap_rad(wrap_rad(e12 - e02) * W_ERR_NEIGHBOR)
    )
    neg_d = wrap_rad(
        wrap_rad(
            wrap_rad(wrap_rad(e20 - e00) * W_ERR_LOCKED)
            + wrap_rad(wrap_rad(e21 - e01) * W_ERR_CENTER)
        )
        + wrap_rad(wrap_rad(e22 - e02) * W_ERR_NEIGHBOR)
    )
    if pos_d < 0.0 and pos_d < neg_d:
        best_c, b0, b1, b2 = c1, e10, e11, e12
    elif neg_d < 0.0:
        best_c, b0, b1, b2 = c2, e20, e21, e22
    else:
        best_c, b0, b1, b2 = c0, e00, e01, e02
    state_vec[0] = best_c
    state_vec[1] = b0
    state_vec[2] = b1
    state_vec[3] = b2
    return wrap_rad(best_c - cur_yc)


@njit(nogil=True, cache=True)
def stay_aligned_adjust_tick(
    q_rot4: np.ndarray, q_ref4: np.ndarray, pose_params: np.ndarray, dt_s: float, state_vec: np.ndarray
) -> float:
    """Gradient-descent StayAligned yaw step (AdjustTrackerYaw.kt). Returns yaw delta rad."""
    m9 = np.empty(9, dtype=np.float64)
    return _stay_aligned_adjust_tick_core(
        q_rot4[0], q_rot4[1], q_rot4[2], q_rot4[3],
        q_ref4[0], q_ref4[1], q_ref4[2], q_ref4[3],
        pose_params, dt_s, state_vec, m9,
    )


@njit(nogil=True, cache=True)
def _tracker_rot4_impl(
    sa: StayAlignedState, trk: TrackerSoA, tpos: int, slot: int, force_sa: bool, out4: np.ndarray
) -> None:
    has_sa = sa.has_sa[tpos] != 0
    if has_sa:
        trk.sa_hide[slot] = sa.hide_corr[tpos]
        trk.sa_yaw_rad[slot] = sa.yaw_corr[tpos]
    w, x, y, z = tracker_get_adjusted_rot_s_njit(trk, slot)
    if has_sa:
        yc = sa.yaw_corr[tpos]
        hide = sa.hide_corr[tpos] != 0
        if yc != 0.0 and (hide if force_sa else (not hide)):
            yw, yx, yy, yz = qrot_y_s(yc if force_sa else -yc)
            w, x, y, z = qmul_s(yw, yx, yy, yz, w, x, y, z)
    out4[0], out4[1], out4[2], out4[3] = w, x, y, z


@register_jitable
def _tracker_rot4_njit(
    sa: StayAlignedState, trk: TrackerSoA, tpos: int, slot: int, force_sa: bool, out4: np.ndarray
) -> None:
    _tracker_rot4_impl(sa, trk, np.int64(tpos), np.int64(slot), bool(force_sa), out4)


@njit(nogil=True, cache=True)
def _tyaw_impl(sa: StayAlignedState, trk: TrackerSoA, tpos: int, slot: int) -> float:
    _tracker_rot4_njit(sa, trk, tpos, slot, True, sa.work_q4)
    q = sa.work_q4
    return _tracker_yaw_yzx(q[0], q[1], q[2], q[3], sa.extra_yaw_rad[tpos], sa.work_m9)


@register_jitable
def _tyaw_njit(sa: StayAlignedState, trk: TrackerSoA, tpos: int, slot: int) -> float:
    return _tyaw_impl(sa, trk, np.int64(tpos), np.int64(slot))


@njit(nogil=True, cache=True)
def _tpose_njit(sa: StayAlignedState, trk: TrackerSoA, tpos: int, slot: int) -> int:
    if slot < 0:
        return TP_NONE
    _tracker_rot4_njit(sa, trk, tpos, slot, True, sa.work_q4)
    q = sa.work_q4
    return _tracker_pose_i(q[0], q[1], q[2], q[3])


@njit(nogil=True, cache=True)
def _player_pose_njit(
    sa: StayAlignedState, trk: TrackerSoA, skel,
    n_ub: int, lul_s: int, rul_s: int, lll_s: int, rll_s: int,
) -> int:
    all_ub_top_up = True
    all_ub_front_up = True
    all_ub_top_or_front = True
    ub0_top_up = False
    for i in range(n_ub):
        utp = int(sa.work_ub_tpos[i])
        usl = int(skel.pos_slot_map[utp])
        p = _tpose_njit(sa, trk, utp, usl)
        if i == 0:
            ub0_top_up = (p == TP_TOP_UP)
        if p != TP_TOP_UP:
            all_ub_top_up = False
        if p != TP_FRONT_UP:
            all_ub_front_up = False
        if p != TP_TOP_UP and p != TP_FRONT_UP:
            all_ub_top_or_front = False
    pl = _tpose_njit(sa, trk, 7, lul_s)
    pr = _tpose_njit(sa, trk, 8, rul_s)
    sl = _tpose_njit(sa, trk, 9, lll_s)
    sr = _tpose_njit(sa, trk, 10, rll_s)
    if all_ub_top_up and pl == TP_TOP_UP and pr == TP_TOP_UP and sl == TP_TOP_UP and sr == TP_TOP_UP:
        return PP_STANDING
    ub_ok = (n_ub > 0) and ub0_top_up and all_ub_top_or_front
    if ub_ok and pl == TP_FRONT_UP and pr == TP_FRONT_UP and sl == TP_TOP_UP and sr == TP_TOP_UP:
        return PP_SITTING_CHAIR
    flat_legs = (
        (pl == TP_FRONT_UP or pl == TP_TOP_DOWN)
        and (pr == TP_FRONT_UP or pr == TP_TOP_DOWN)
        and (sl == TP_FRONT_UP or sl == TP_TOP_UP)
        and (sr == TP_FRONT_UP or sr == TP_TOP_UP)
    )
    if ub_ok and flat_legs:
        return PP_SITTING_GROUND
    if all_ub_front_up and flat_legs:
        return PP_LYING_BACK
    if (
        (pl == TP_TOP_UP or pl == TP_FRONT_UP)
        and (pr == TP_TOP_UP or pr == TP_FRONT_UP)
        and sl == TP_FRONT_DOWN
        and sr == TP_FRONT_DOWN
    ):
        return PP_KNEELING
    return PP_UNKNOWN


@njit(nogil=True, cache=True)
def _add_nb_impl(
    sa: StayAlignedState, trk: TrackerSoA, skel, nb_tpos: int, off: float, n_nb: int
) -> int:
    if nb_tpos <= 0 or n_nb >= 3:
        return n_nb
    nb_s = int(skel.pos_slot_map[nb_tpos])
    if nb_s >= 0 and (int(trk.flags[nb_s]) & F_SEND) != 0:
        sa.pose_params[6 + n_nb] = wrap_rad(_tyaw_njit(sa, trk, nb_tpos, nb_s) + off)
        return n_nb + 1
    return n_nb


@register_jitable
def _add_nb_njit(
    sa: StayAlignedState, trk: TrackerSoA, skel, nb_tpos: int, off: float, n_nb: int
) -> int:
    return _add_nb_impl(sa, trk, skel, np.int64(nb_tpos), float(off), np.int64(n_nb))


@njit(nogil=True, cache=True)
def _build_moving_params_njit(
    sa: StayAlignedState, trk: TrackerSoA, skel, tpos: int, slot: int
) -> bool:
    pm = skel.pos_slot_map
    n_ub = 0
    n_live_ub = 0
    for utp in range(2, 7):
        usl = int(pm[utp])
        if usl >= 0:
            sa.work_ub_tpos[n_ub] = utp
            n_ub += 1
            if (int(trk.flags[usl]) & F_SEND) != 0:
                sa.work_live_ub_tpos[n_live_ub] = utp
                n_live_ub += 1
    lul_s = int(pm[7])
    rul_s = int(pm[8])
    lll_s = int(pm[9])
    rll_s = int(pm[10])
    if (
        n_live_ub == 0
        or lul_s < 0 or (int(trk.flags[lul_s]) & F_SEND) == 0
        or rul_s < 0 or (int(trk.flags[rul_s]) & F_SEND) == 0
        or lll_s < 0 or (int(trk.flags[lll_s]) & F_SEND) == 0
        or rll_s < 0 or (int(trk.flags[rll_s]) & F_SEND) == 0
    ):
        return False
    q = sa.work_q4
    for i in range(n_live_ub):
        utp = int(sa.work_live_ub_tpos[i])
        _tracker_rot4_njit(sa, trk, utp, int(pm[utp]), True, q)
        if not _has_tracker_yaw(q[0], q[1], q[2], q[3]):
            return False
    for leg_tp in range(7, 11):
        _tracker_rot4_njit(sa, trk, leg_tp, int(pm[leg_tp]), True, q)
        if not _has_tracker_yaw(q[0], q[1], q[2], q[3]):
            return False

    sx = 0.0
    sy = 0.0
    head_s = int(pm[1])
    if head_s >= 0 and (int(trk.flags[head_s]) & F_SEND) != 0:
        _tracker_rot4_njit(sa, trk, 1, head_s, True, q)
        if _has_tracker_yaw(q[0], q[1], q[2], q[3]):
            a = _tyaw_njit(sa, trk, 1, head_s)
            sx += math.cos(a) * W_CENTER_HEAD
            sy += math.sin(a) * W_CENTER_HEAD
    for i in range(n_live_ub):
        utp = int(sa.work_live_ub_tpos[i])
        a = _tyaw_njit(sa, trk, utp, int(pm[utp]))
        sx += math.cos(a) * W_CENTER_UB
        sy += math.sin(a) * W_CENTER_UB
    a = _tyaw_njit(sa, trk, 7, lul_s)
    sx += math.cos(a) * W_CENTER_UL
    sy += math.sin(a) * W_CENTER_UL
    a = _tyaw_njit(sa, trk, 8, rul_s)
    sx += math.cos(a) * W_CENTER_UL
    sy += math.sin(a) * W_CENTER_UL
    a = _tyaw_njit(sa, trk, 9, lll_s)
    sx += math.cos(a) * W_CENTER_LL
    sy += math.sin(a) * W_CENTER_LL
    a = _tyaw_njit(sa, trk, 10, rll_s)
    sx += math.cos(a) * W_CENTER_LL
    sy += math.sin(a) * W_CENTER_LL
    if sx == 0.0 and sy == 0.0:
        return False

    cyaw = wrap_rad(math.atan2(sy, sx))
    pose = _player_pose_njit(sa, trk, skel, n_ub, lul_s, rul_s, lll_s, rll_s)
    if pose == PP_KNEELING:
        r_ul = 0.0
        r_ll = 0.0
        r_ft = 0.0
    elif pose == PP_STANDING:
        if sa.u8[SA_U8_STAND_EN] == 0:
            return False
        r_ul = wrap_rad(sa.f64[SA_F64_STAND_UL_DEG] * _D2R)
        r_ll = wrap_rad(sa.f64[SA_F64_STAND_LL_DEG] * _D2R)
        r_ft = wrap_rad(sa.f64[SA_F64_STAND_FT_DEG] * _D2R)
    elif pose == PP_SITTING_CHAIR:
        if sa.u8[SA_U8_SIT_EN] == 0:
            return False
        r_ul = wrap_rad(sa.f64[SA_F64_SIT_UL_DEG] * _D2R)
        r_ll = wrap_rad(sa.f64[SA_F64_SIT_LL_DEG] * _D2R)
        r_ft = wrap_rad(sa.f64[SA_F64_SIT_FT_DEG] * _D2R)
    elif pose == PP_SITTING_GROUND or pose == PP_LYING_BACK:
        if sa.u8[SA_U8_FLAT_EN] == 0:
            return False
        r_ul = wrap_rad(sa.f64[SA_F64_FLAT_UL_DEG] * _D2R)
        r_ll = wrap_rad(sa.f64[SA_F64_FLAT_LL_DEG] * _D2R)
        r_ft = wrap_rad(sa.f64[SA_F64_FLAT_FT_DEG] * _D2R)
    else:
        return False

    pp = sa.pose_params
    pp[2] = sa.extra_yaw_rad[tpos]
    n_nb = 0
    if tpos == 1 and slot == head_s:
        pp[3] = 1.0
        pp[4] = cyaw
        n_nb = _add_nb_njit(sa, trk, skel, int(sa.work_ub_tpos[0]), 0.0, n_nb)
    elif 2 <= tpos <= 6:
        ub_idx = -1
        for i in range(n_ub):
            if int(sa.work_ub_tpos[i]) == tpos:
                ub_idx = i
                break
        if ub_idx >= 0:
            pp[3] = 1.0
            pp[4] = cyaw
            ab_tp = 1 if ub_idx == 0 else int(sa.work_ub_tpos[ub_idx - 1])
            if ab_tp != 1:
                n_nb = _add_nb_njit(sa, trk, skel, ab_tp, 0.0, n_nb)
            if ub_idx < n_ub - 1:
                n_nb = _add_nb_njit(sa, trk, skel, int(sa.work_ub_tpos[ub_idx + 1]), 0.0, n_nb)
            elif (int(trk.flags[lul_s]) & F_SEND) != 0 and (int(trk.flags[rul_s]) & F_SEND) != 0:
                n_nb = _add_nb_njit(sa, trk, skel, 7, -r_ul, n_nb)
                n_nb = _add_nb_njit(sa, trk, skel, 8, r_ul, n_nb)
    elif tpos == 7 or tpos == 8:
        s = 1.0 if tpos == 7 else -1.0
        pp[3] = 1.0
        pp[4] = wrap_rad(cyaw + s * r_ul)
        n_nb = _add_nb_njit(sa, trk, skel, int(sa.work_ub_tpos[n_ub - 1]), s * r_ul, n_nb)
        n_nb = _add_nb_njit(sa, trk, skel, 9 if s > 0.0 else 10, s * (r_ul - r_ll), n_nb)
    elif tpos == 9 or tpos == 10:
        s = 1.0 if tpos == 9 else -1.0
        pp[3] = 1.0
        pp[4] = wrap_rad(cyaw + s * r_ll)
        n_nb = _add_nb_njit(sa, trk, skel, 7 if s > 0.0 else 8, s * (r_ll - r_ul), n_nb)
        n_nb = _add_nb_njit(sa, trk, skel, 11 if s > 0.0 else 12, s * (r_ll - r_ft), n_nb)
    elif tpos == 11 or tpos == 12:
        s = 1.0 if tpos == 11 else -1.0
        pp[3] = 1.0
        pp[4] = wrap_rad(cyaw + s * r_ft)
        n_nb = _add_nb_njit(sa, trk, skel, 9 if s > 0.0 else 10, s * (r_ft - r_ll), n_nb)
    pp[5] = float(n_nb)
    return True


@njit(nogil=True, cache=True)
def stay_aligned_rest_update_njit(
    sa: StayAlignedState, trk: TrackerSoA, tpos: int, slot: int, now_ns: int
) -> None:
    """Update StayAligned rest detector and pose kind for TrackerPosition `tpos` at `slot`."""
    if tpos <= 0 or tpos >= N_SA_SLOTS or slot < 0:
        return
    if sa.start_time_ns[tpos] == 0 and sa.last_rot_time_ns[tpos] == 0:
        sa.start_time_ns[tpos] = now_ns
        sa.last_rot_time_ns[tpos] = now_ns
    _tracker_rot4_njit(sa, trk, tpos, slot, True, sa.work_q4)
    rs, s_ns, l_ns, lkd, r_s = _rest_detector_step(
        trk.raw_rot[slot],
        sa.work_q4,
        now_ns,
        int(sa.rest_state[tpos]),
        int(sa.start_time_ns[tpos]),
        int(sa.last_rot_time_ns[tpos]),
        sa.last_rot[tpos],
        sa.locked_rot[tpos],
        sa.locked[tpos] != 0,
    )
    sa.rest_state[tpos] = np.int32(rs)
    sa.start_time_ns[tpos] = s_ns
    sa.last_rot_time_ns[tpos] = l_ns
    sa.locked[tpos] = np.uint8(1 if lkd else 0)
    sa.rest_s[tpos] = r_s
    sa.state_vec[tpos, 4] = r_s
    q = sa.work_q4
    sa.pose_kind[tpos] = np.int32(_tracker_pose_i(q[0], q[1], q[2], q[3]))


@njit(nogil=True, cache=True)
def stay_aligned_reset_tracker_njit(
    sa: StayAlignedState, trk: TrackerSoA, tpos: int, slot: int, now_ns: int
) -> None:
    """Reset StayAligned per-tracker state for TrackerPosition `tpos`."""
    if tpos <= 0 or tpos >= N_SA_SLOTS:
        return
    sa.yaw_corr[tpos] = 0.0
    sa.rest_s[tpos] = 0.0
    sa.locked[tpos] = np.uint8(0)
    sa.pose_kind[tpos] = np.int32(TP_NONE)
    sa.rest_state[tpos] = np.int32(RS_MOVING)
    sa.start_time_ns[tpos] = now_ns
    sa.last_rot_time_ns[tpos] = now_ns
    sa.last_rot[tpos, 0], sa.last_rot[tpos, 1], sa.last_rot[tpos, 2], sa.last_rot[tpos, 3] = 1.0, 0.0, 0.0, 0.0
    sa.locked_rot[tpos, 0], sa.locked_rot[tpos, 1], sa.locked_rot[tpos, 2], sa.locked_rot[tpos, 3] = 1.0, 0.0, 0.0, 0.0
    sa.yaw_err[tpos, 0], sa.yaw_err[tpos, 1], sa.yaw_err[tpos, 2] = 0.0, 0.0, 0.0
    for k in range(5):
        sa.state_vec[tpos, k] = 0.0
    if slot >= 0:
        trk.sa_yaw_rad[slot] = 0.0


@njit(nogil=True, cache=True)
def stay_aligned_reset_njit(sa: StayAlignedState) -> None:
    """Reset round-robin StayAligned cursor."""
    sa.i64[SA_I64_NEXT_IDX] = 0


@njit(nogil=True, cache=True)
def stay_aligned_step_njit(
    sa: StayAlignedState, trk: TrackerSoA, skel, shark_ctrl_mask: int, dt_s: float
) -> None:
    """Full @njit StayAligned step: SHARK mask clearing + round-robin gradient-descent tick."""
    pm = skel.pos_slot_map
    if shark_ctrl_mask != 0:
        for tpos in range(1, N_SA_SLOTS):
            if ((shark_ctrl_mask >> tpos) & 1) != 0 and sa.has_sa[tpos] != 0:
                slot = int(pm[tpos])
                if slot >= 0:
                    if sa.hide_corr[tpos] == 0 or sa.yaw_corr[tpos] != 0.0:
                        sa.hide_corr[tpos] = np.uint8(1)
                        sa.yaw_corr[tpos] = 0.0
                        sa.state_vec[tpos, 0] = 0.0
                    trk.sa_hide[slot] = np.uint8(1)
                    trk.sa_yaw_rad[slot] = 0.0
    if sa.u8[SA_U8_ENABLED] == 0:
        return
    n = 0
    for tpos in range(1, N_SA_SLOTS):
        if sa.has_sa[tpos] != 0 and int(pm[tpos]) >= 0:
            sa.work_all_tpos[n] = tpos
            n += 1
    if n == 0:
        return
    nxt = int(sa.i64[SA_I64_NEXT_IDX])
    sa.i64[SA_I64_NEXT_IDX] = nxt + 1
    tpos = int(sa.work_all_tpos[nxt % n])
    slot = int(pm[tpos])
    if slot < 0:
        return
    f1 = int(trk.flags[slot])
    if (f1 & F_SEND) == 0:
        return
    if ((shark_ctrl_mask >> tpos) & 1) != 0:
        sa.hide_corr[tpos] = np.uint8(1)
        sa.yaw_corr[tpos] = 0.0
        sa.state_vec[tpos, 0] = 0.0
        trk.sa_hide[slot] = np.uint8(1)
        trk.sa_yaw_rad[slot] = 0.0
        return
    f3 = int(trk.flags3[slot])
    if (f1 & F_IMU) == 0 or (f1 & F_EXT6) != 0 or (f3 & F3_MAG_ENABLED) != 0:
        return
    sa.hide_corr[tpos] = sa.u8[SA_U8_HIDE_YAW]
    trk.sa_hide[slot] = sa.hide_corr[tpos]
    rate = trk.imu_yaw_rate_rad_s[slot]
    if rate == 0.0:
        return
    sa.yaw_err[tpos, 0] = 0.0
    sa.yaw_err[tpos, 1] = 0.0
    sa.yaw_err[tpos, 2] = 0.0
    sa.state_vec[tpos, 0] = sa.yaw_corr[tpos]
    pp = sa.pose_params
    for k in range(9):
        pp[k] = 0.0
    pp[1] = rate * float(n)
    rs = int(sa.rest_state[tpos])
    if rs == RS_AT_REST:
        if sa.locked[tpos] == 0:
            return
        pp[0] = 2.0
    elif rs == RS_MOVING:
        if not _build_moving_params_njit(sa, trk, skel, tpos, slot):
            return
        pp[0] = 1.0
    else:
        return
    _tracker_rot4_njit(sa, trk, tpos, slot, False, sa.work_q4)
    q = sa.work_q4
    lr = sa.locked_rot[tpos]
    _stay_aligned_adjust_tick_core(
        q[0], q[1], q[2], q[3],
        lr[0], lr[1], lr[2], lr[3],
        pp, dt_s, sa.state_vec[tpos], sa.work_m9,
    )
    sa.yaw_corr[tpos] = sa.state_vec[tpos, 0]
    sa.yaw_err[tpos, 0] = sa.state_vec[tpos, 1]
    sa.yaw_err[tpos, 1] = sa.state_vec[tpos, 2]
    sa.yaw_err[tpos, 2] = sa.state_vec[tpos, 3]
    trk.sa_yaw_rad[slot] = sa.yaw_corr[tpos]
    trk.sa_hide[slot] = sa.hide_corr[tpos]


@dataclass(slots=True)
class RelaxedPoseConfig:
    enabled: bool = False
    upper_leg_deg: float = 0.0
    lower_leg_deg: float = 0.0
    foot_deg: float = 0.0


@dataclass(slots=True)
class StayAlignedConfig:
    enabled: bool = False
    extra_yaw_correction: bool = False
    hide_yaw_correction: bool = False
    setup_complete: bool = False
    standing_relaxed_pose: RelaxedPoseConfig = field(default_factory=RelaxedPoseConfig)
    sitting_relaxed_pose: RelaxedPoseConfig = field(default_factory=RelaxedPoseConfig)
    flat_relaxed_pose: RelaxedPoseConfig = field(default_factory=RelaxedPoseConfig)


@dataclass(slots=True)
class StayAlignedTrackerState:
    yaw_correction_rad: float = 0.0
    rest_timer_s: float = 0.0
    locked: bool = False
    pose_kind: int = TP_NONE
    hide_correction: bool = False
    rest_state: int = RS_MOVING
    start_time_ns: int = 0
    last_rot_time_ns: int = 0
    yaw_errors: np.ndarray = field(init=False)
    last_rot: np.ndarray = field(init=False)
    locked_rot: np.ndarray = field(init=False)
    state_vec: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.yaw_errors = np.zeros(3, dtype=np.float64)
        self.state_vec = np.zeros(5, dtype=np.float64)
        self.last_rot = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.locked_rot = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def update(self, raw_rot4: np.ndarray, adj_force_rot4: np.ndarray, now_ns: Optional[int] = None) -> None:
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        if self.start_time_ns == 0 and self.last_rot_time_ns == 0:
            self.start_time_ns = t_ns
            self.last_rot_time_ns = t_ns
        self.rest_state, self.start_time_ns, self.last_rot_time_ns, self.locked, self.rest_timer_s = _rest_detector_step(
            raw_rot4, adj_force_rot4, t_ns,
            self.rest_state, self.start_time_ns, self.last_rot_time_ns,
            self.last_rot, self.locked_rot, self.locked,
        )
        self.pose_kind = int(_tracker_pose_i(adj_force_rot4[0], adj_force_rot4[1], adj_force_rot4[2], adj_force_rot4[3]))
        self.state_vec[4] = self.rest_timer_s

    def reset(self, now_ns: Optional[int] = None) -> None:
        t_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        self.yaw_correction_rad = 0.0
        self.rest_timer_s = 0.0
        self.locked = False
        self.pose_kind = TP_NONE
        self.rest_state = RS_MOVING
        self.start_time_ns = t_ns
        self.last_rot_time_ns = t_ns
        self.last_rot[:] = (1.0, 0.0, 0.0, 0.0)
        self.locked_rot[:] = (1.0, 0.0, 0.0, 0.0)
        self.yaw_errors[:] = 0.0
        self.state_vec[:] = 0.0


def _sync_config_to_state(cfg: Optional[StayAlignedConfig], sa: StayAlignedState) -> None:
    if cfg is None:
        sa.u8[SA_U8_ENABLED] = np.uint8(0)
        return
    sa.u8[SA_U8_ENABLED] = np.uint8(1 if cfg.enabled else 0)
    sa.u8[SA_U8_EXTRA_YAW] = np.uint8(1 if cfg.extra_yaw_correction else 0)
    sa.u8[SA_U8_HIDE_YAW] = np.uint8(1 if cfg.hide_yaw_correction else 0)
    sa.u8[SA_U8_SETUP_COMPLETE] = np.uint8(1 if cfg.setup_complete else 0)
    sp = cfg.standing_relaxed_pose
    sa.u8[SA_U8_STAND_EN] = np.uint8(1 if sp.enabled else 0)
    sa.f64[SA_F64_STAND_UL_DEG] = float(sp.upper_leg_deg)
    sa.f64[SA_F64_STAND_LL_DEG] = float(sp.lower_leg_deg)
    sa.f64[SA_F64_STAND_FT_DEG] = float(sp.foot_deg)
    si = cfg.sitting_relaxed_pose
    sa.u8[SA_U8_SIT_EN] = np.uint8(1 if si.enabled else 0)
    sa.f64[SA_F64_SIT_UL_DEG] = float(si.upper_leg_deg)
    sa.f64[SA_F64_SIT_LL_DEG] = float(si.lower_leg_deg)
    sa.f64[SA_F64_SIT_FT_DEG] = float(si.foot_deg)
    fl = cfg.flat_relaxed_pose
    sa.u8[SA_U8_FLAT_EN] = np.uint8(1 if fl.enabled else 0)
    sa.f64[SA_F64_FLAT_UL_DEG] = float(fl.upper_leg_deg)
    sa.f64[SA_F64_FLAT_LL_DEG] = float(fl.lower_leg_deg)
    sa.f64[SA_F64_FLAT_FT_DEG] = float(fl.foot_deg)


def _sync_trackers_to_state(
    skeleton: Any,
    sa: StayAlignedState,
    skel_state: Any,
    trk: TrackerSoA,
    skip_tracker: Optional[Callable[[Any], bool]],
    extra_yaw_rad: Optional[Callable[[Any], float]],
    clear_mask: int = 0,
) -> int:
    sa.has_sa[:] = 0
    sa.extra_yaw_rad[:] = 0.0
    mask = int(clear_mask)
    pt = skeleton.pos_trackers
    pm = skel_state.pos_slot_map
    for tpos in range(1, N_SA_SLOTS):
        t = pt[tpos]
        if t is None:
            continue
        slot = int(pm[tpos])
        if slot >= 0:
            imu_name = getattr(getattr(t, "imu_type", None), "name", "")
            if imu_name:
                trk.imu_yaw_rate_rad_s[slot] = _IMU_YAW_RATE_RAD_S.get(imu_name, _RATE_OK)
            if getattr(getattr(t, "mag_status", None), "name", None) == "ENABLED":
                trk.flags3[slot] = np.uint8(int(trk.flags3[slot]) | F3_MAG_ENABLED)
        if extra_yaw_rad is not None:
            sa.extra_yaw_rad[tpos] = float(extra_yaw_rad(t))
        tsa = t.stay_aligned
        if tsa is None:
            continue
        sa.has_sa[tpos] = np.uint8(1)
        sa.yaw_corr[tpos] = float(tsa.yaw_correction_rad)
        sa.rest_s[tpos] = float(tsa.rest_timer_s)
        sa.yaw_err[tpos, :] = tsa.yaw_errors
        sa.state_vec[tpos, :] = tsa.state_vec
        sa.last_rot[tpos, :] = tsa.last_rot
        sa.locked_rot[tpos, :] = tsa.locked_rot
        sa.rest_state[tpos] = np.int32(tsa.rest_state)
        sa.pose_kind[tpos] = np.int32(tsa.pose_kind)
        sa.start_time_ns[tpos] = int(tsa.start_time_ns)
        sa.last_rot_time_ns[tpos] = int(tsa.last_rot_time_ns)
        sa.locked[tpos] = np.uint8(1 if tsa.locked else 0)
        sa.hide_corr[tpos] = np.uint8(1 if tsa.hide_correction else 0)
        if slot >= 0:
            trk.sa_yaw_rad[slot] = sa.yaw_corr[tpos]
            trk.sa_hide[slot] = sa.hide_corr[tpos]
        if skip_tracker is not None and skip_tracker(t):
            mask |= (1 << tpos)
    return mask


def _sync_state_to_trackers(skeleton: Any, sa: StayAlignedState) -> None:
    pt = skeleton.pos_trackers
    for tpos in range(1, N_SA_SLOTS):
        if sa.has_sa[tpos] == 0:
            continue
        t = pt[tpos]
        if t is None or t.stay_aligned is None:
            continue
        tsa = t.stay_aligned
        tsa.yaw_correction_rad = float(sa.yaw_corr[tpos])
        tsa.hide_correction = bool(sa.hide_corr[tpos] != 0)
        tsa.yaw_errors[:] = sa.yaw_err[tpos]
        tsa.state_vec[:] = sa.state_vec[tpos]
        tsa.rest_timer_s = float(sa.rest_s[tpos])
        tsa.rest_state = int(sa.rest_state[tpos])
        tsa.pose_kind = int(sa.pose_kind[tpos])
        tsa.locked = bool(sa.locked[tpos] != 0)
        tsa.start_time_ns = int(sa.start_time_ns[tpos])
        tsa.last_rot_time_ns = int(sa.last_rot_time_ns[tpos])
        tsa.last_rot[:] = sa.last_rot[tpos]
        tsa.locked_rot[:] = sa.locked_rot[tpos]


def _resolve_skel_and_trk(skeleton: Any) -> tuple[Any, TrackerSoA]:
    skel_state = getattr(skeleton, "state", None)
    trk = getattr(skeleton, "trk_soa", None)
    if trk is None:
        trk = getattr(skeleton, "trk", None)
    if trk is None:
        trk = getattr(skeleton, "tracker_soa", None)
    if skel_state is None or trk is None:
        raise AttributeError("HumanSkeleton must expose .state (SkeletonState) and .trk_soa (TrackerSoA)")
    return skel_state, trk


class StayAligned:
    """Thin Python facade over StayAlignedState delegating hot ticks to stay_aligned_step_njit."""
    __slots__ = ("state", "config")

    def __init__(
        self,
        next_idx: int = 0,
        config: Optional[StayAlignedConfig] = None,
        *,
        state: Optional[StayAlignedState] = None,
    ) -> None:
        self.state: StayAlignedState = make_stay_aligned_state() if state is None else state
        self.config: Optional[StayAlignedConfig] = config
        if next_idx != 0:
            self.state.i64[SA_I64_NEXT_IDX] = int(next_idx)
        if config is not None:
            _sync_config_to_state(config, self.state)

    @property
    def next_idx(self) -> int:
        return int(self.state.i64[SA_I64_NEXT_IDX])

    @next_idx.setter
    def next_idx(self, val: int) -> None:
        self.state.i64[SA_I64_NEXT_IDX] = int(val)

    def reset(self) -> None:
        stay_aligned_reset_njit(self.state)

    def step_skeleton(self, skeleton: Any, dt_s: float = 0.001) -> None:
        step_stay_aligned_for_skeleton(skeleton, self, dt_s)

    def adjust_next_tracker(
        self,
        skeleton: Any,
        config: StayAlignedConfig,
        skip_tracker: Optional[Callable[[Any], bool]] = None,
        extra_yaw_rad: Optional[Callable[[Any], float]] = None,
        dt_s: float = 0.001,
    ) -> None:
        if not config.enabled:
            return
        skel_state, trk = _resolve_skel_and_trk(skeleton)
        _sync_config_to_state(config, self.state)
        mask = _sync_trackers_to_state(skeleton, self.state, skel_state, trk, skip_tracker, extra_yaw_rad)
        stay_aligned_step_njit(self.state, trk, skel_state, np.int64(mask), float(dt_s))
        _sync_state_to_trackers(skeleton, self.state)


def is_tracker_controlled_by_shark_operational(skeleton: Any, tracker: Any, auto_heading: Any = None) -> bool:
    if (not tracker.send_data) or tracker.is_external_6dof:
        return False
    if tracker in (
        skeleton.hip_tracker, skeleton.waist_tracker, skeleton.chest_tracker,
        skeleton.left_upper_leg_tracker, skeleton.right_upper_leg_tracker,
        skeleton.left_lower_leg_tracker, skeleton.right_lower_leg_tracker,
    ):
        return True
    if (skeleton.chest_tracker is None or not skeleton.chest_tracker.send_data) and tracker is skeleton.upper_chest_tracker:
        return True
    if auto_heading is not None and not tracker.needs_reset:
        return (
            tracker is skeleton.left_upper_arm_tracker
            and bool(getattr(auto_heading, "has_left_arm", getattr(auto_heading, "hasLeftArm", False)))
        ) or (
            tracker is skeleton.right_upper_arm_tracker
            and bool(getattr(auto_heading, "has_right_arm", getattr(auto_heading, "hasRightArm", False)))
        )
    return False


def is_tracker_controlled_by_shark(skeleton: Any, tracker: Any, ik_mgr: Any = None) -> bool:
    return bool(
        tracker is not None
        and tracker.send_data
        and ik_mgr is not None
        and ik_mgr.should_pause_stock_stay_aligned()
        and ik_mgr.is_tracker_controlled_by_shark_operational(tracker)
    )


def get_downstream_yaw_rad_for_tracker(skeleton: Any, tracker: Any, ik_mgr: Any = None) -> float:
    if (
        ik_mgr is None
        or tracker is None
        or (not tracker.send_data)
        or tracker.is_external_6dof
        or (not getattr(ik_mgr, "shark_master_enabled", False))
    ):
        return 0.0
    ah = getattr(ik_mgr, "auto_heading", None)
    if ah is None or not ah.is_applying_live():
        return 0.0
    hip_ok = skeleton.hip_tracker is not None and skeleton.hip_tracker.send_data
    ch_ok = skeleton.chest_tracker is not None and skeleton.chest_tracker.send_data
    slot = (
        _IMU_HIP if tracker is skeleton.hip_tracker
        else (_IMU_WAIST if hip_ok else _IMU_HIP) if tracker is skeleton.waist_tracker
        else _IMU_CHEST if (tracker is skeleton.chest_tracker or ((not ch_ok) and tracker is skeleton.upper_chest_tracker))
        else _IMU_L_THIGH if tracker is skeleton.left_upper_leg_tracker
        else _IMU_R_THIGH if tracker is skeleton.right_upper_leg_tracker
        else _IMU_L_SHIN if tracker is skeleton.left_lower_leg_tracker
        else _IMU_R_SHIN if tracker is skeleton.right_lower_leg_tracker
        else _IMU_L_UA if (tracker is skeleton.left_upper_arm_tracker and getattr(ah, "has_left_arm", False))
        else _IMU_R_UA if (tracker is skeleton.right_upper_arm_tracker and getattr(ah, "has_right_arm", False))
        else -1
    )
    return float(ah.get_applied_yaw_rad(slot)) if slot >= 0 else 0.0


def step_stay_aligned_for_skeleton(skeleton: Any, stay_aligned: StayAligned, dt_s: float = 0.001) -> None:
    ik_mgr = getattr(skeleton, "ik_heading_manager", None)
    cfg = getattr(skeleton, "stay_aligned_config", None) or stay_aligned.config
    pause_stock = bool(ik_mgr is not None and ik_mgr.should_pause_stock_stay_aligned())
    if (not pause_stock) and (cfg is None or not cfg.enabled):
        return
    skel_state, trk = _resolve_skel_and_trk(skeleton)
    _sync_config_to_state(cfg, stay_aligned.state)
    stay_aligned.state.u8[SA_U8_PAUSE_STOCK] = np.uint8(1 if pause_stock else 0)
    clear_mask = 0
    if pause_stock:
        for t in skeleton.all_stay_aligned_trackers():
            if t.stay_aligned is not None and ik_mgr.is_tracker_controlled_by_shark_operational(t):
                clear_mask |= (1 << int(t.position))
    skip_fn = (lambda trk_obj: is_tracker_controlled_by_shark(skeleton, trk_obj, ik_mgr)) if pause_stock else None
    extra_fn = (lambda trk_obj: get_downstream_yaw_rad_for_tracker(skeleton, trk_obj, ik_mgr)) if pause_stock else None
    mask = _sync_trackers_to_state(skeleton, stay_aligned.state, skel_state, trk, skip_fn, extra_fn, clear_mask=clear_mask)
    stay_aligned_step_njit(stay_aligned.state, trk, skel_state, np.int64(mask), float(dt_s))
    _sync_state_to_trackers(skeleton, stay_aligned.state)


StayAlignedRelaxedPoseConfig = RelaxedPoseConfig
stepStayAlignedForSkeleton = step_stay_aligned_for_skeleton
isTrackerControlledByShark = is_tracker_controlled_by_shark
isTrackerControlledBySharkOperational = is_tracker_controlled_by_shark_operational
getDownstreamYawRadForTracker = get_downstream_yaw_rad_for_tracker

__all__ = [
    "N_SA_SLOTS",
    "SA_F64_STAND_UL_DEG", "SA_F64_STAND_LL_DEG", "SA_F64_STAND_FT_DEG",
    "SA_F64_SIT_UL_DEG", "SA_F64_SIT_LL_DEG", "SA_F64_SIT_FT_DEG",
    "SA_F64_FLAT_UL_DEG", "SA_F64_FLAT_LL_DEG", "SA_F64_FLAT_FT_DEG", "SA_F64_LEN",
    "SA_I64_NEXT_IDX", "SA_I64_LAST_NOW_NS", "SA_I64_LEN",
    "SA_U8_ENABLED", "SA_U8_EXTRA_YAW", "SA_U8_HIDE_YAW", "SA_U8_SETUP_COMPLETE",
    "SA_U8_STAND_EN", "SA_U8_SIT_EN", "SA_U8_FLAT_EN", "SA_U8_PAUSE_STOCK", "SA_U8_LEN",
    "RelaxedPoseConfig", "StayAligned", "StayAlignedConfig", "StayAlignedRelaxedPoseConfig",
    "StayAlignedState", "StayAlignedTrackerState",
    "get_downstream_yaw_rad_for_tracker", "is_tracker_controlled_by_shark",
    "is_tracker_controlled_by_shark_operational", "make_stay_aligned_state",
    "stay_aligned_adjust_tick", "stay_aligned_reset_njit", "stay_aligned_reset_tracker_njit",
    "stay_aligned_rest_update_njit", "stay_aligned_step_njit",
    "step_stay_aligned_for_skeleton", "stepStayAlignedForSkeleton",
]
