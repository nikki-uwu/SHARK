"""LegTweaks floor-clip, skating, foot-plant, toe-snap, and floor-jump recovery (SlimeVR @ 0b6adc1a4)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import numpy as np
from numba import njit

from shark_py.slimevr.math_quat import (
    EulerOrder,
    clamp,
    mat3_to_euler_s,
    q_from_euler_s,
    qangle_r_s,
    qinterp_r_s,
    qrot_y_s,
    qto_mat3_s,
)
from shark_py.slimevr.tracker import F_POS, F_ROT, F_SEND, TrackerSoA

_EULER_YZX: int = int(EulerOrder.YZX)
_TWO_PI: float = 2.0 * math.pi
_RAD_TO_DEG: float = 180.0 / math.pi

BUF_LEN: int = 10
LIVE_FLAGS_BIT_STANDING_ACTIVE: int = 23
STATE_UNKNOWN, LOCKED, UNLOCKED, FOOT_ACCEL, ANKLE_ACCEL = 0, 1, 2, 3, 4

SKATING_DISTANCE_CUTOFF: float = 0.5
SKATING_ROTVELOCITY_THRESHOLD: float = 4.5
SKATING_LOCK_ENGAGE_PERCENT: float = 1.1
FLOOR_DISTANCE_CUTOFF: float = 0.065
SIX_TRACKER_TOLERANCE: float = -0.10
SKATING_VELOCITY_THRESHOLD: float = 2.4
SKATING_ACCELERATION_THRESHOLD: float = 0.8
FLOOR_CALIBRATION_OFFSET: float = 0.0025
DYNAMIC_DISPLACEMENT_CUTOFF: float = 1.0
NEARLY_ZERO: float = 0.001
MIN_ACCEPTABLE_ERROR: float = 0.01
MAX_ACCEPTABLE_ERROR: float = 0.05
CORRECTION_WEIGHT_MIN: float = 0.55
CORRECTION_WEIGHT_MAX: float = 0.70
CONTINUOUS_CORRECTION_DIST: float = 0.5
CONTINUOUS_CORRECTION_WARMUP: int = 175
KNEE_LATERAL_WEIGHT: float = 0.8
WAIST_PUSH_WEIGHT: float = 0.2
ROTATION_CORRECTION_VERTICAL: float = 0.1
MAXIMUM_CORRECTION_ANGLE: float = 0.4
MAXIMUM_CORRECTION_ANGLE_DELTA: float = 0.7
MAXIMUM_TOE_DOWN_ANGLE: float = 0.8
TOE_SNAP_COOLDOWN: float = 3.0
MIN_DISTANCE_FOR_PLANT: float = 0.025
MAX_DISTANCE_FOR_PLANT: float = 0.075
STANDING_CUTOFF_VERTICAL: float = 0.65
MAX_DISENGAGEMENT_OFFSET: float = 0.30
DEFAULT_ARM_DISTANCE: float = 0.15
MAX_CORRECTION_STRENGTH_DELTA: float = 1.0
CHAIR_MAX_THIGH_UP_Y: float = 0.42
CHAIR_MAX_HIP_RATIO: float = 0.65
CROSS_MIN_THIGH_UP_Y: float = 0.40
CROSS_MIN_SHIN_UP_Y: float = 0.58
CROSS_FOOT_LIFT_M: float = 0.12
KNEEL_MAX_SHIN_UP_Y: float = 0.35
KNEEL_MAX_HIP_RATIO: float = 0.82
LIE_MAX_TORSO_UP_Y: float = 0.55
LIE_MAX_HIP_RATIO: float = 0.75
LIE_MAX_SHIN_UP_Y: float = 0.45
MIN_CALIBRATED_HIP_DIST_M: float = 0.10
POSTURE_DISENGAGE_TAU_S: float = 0.25
POSTURE_REENGAGE_TAU_S: float = 0.25
POSTURE_ACTIVE_THRESH: float = 0.50
FLOOR_JUMP_MIN_DIFF_M: float = 0.25
FLOOR_AUTO_REFINE_DIFF_M: float = 0.015
FLOOR_JUMP_DWELL_S: float = 1.5
FLOOR_BASELINE_WARMUP_S: float = 0.5
FLOOR_BASELINE_EMA_TAU_S: float = 2.0
FLOOR_JUMP_TARGET_TOL_M: float = 0.12
FLOOR_JUMP_BRIEF_SWAY_S: float = 0.25
FLOOR_FOOT_SPREAD_MAX_M: float = 0.06
FLOOR_STRICT_SPREAD_MAX_M: float = 0.12
HMD_TABLE_DISP_M: float = 0.025
HMD_TABLE_ANG_DEG: float = 2.0
HMD_TABLE_MIN_STILL_S: float = 0.40
BODY_ROT_WHILE_HMD_FROZEN_DEG: float = 10.0
BODY_TURN_DECAY_DEG_S: float = 3.0
BODY_TURN_CAP_DEG: float = 24.0
BODY_STEP_SLEW_CAP_DEG_S: float = 360.0

_B_HEAD, _B_UCHEST, _B_CHEST, _B_WAIST, _B_HIP, _B_HIP_TRK = 0, 3, 5, 6, 7, 8
_B_L_UL, _B_R_UL, _B_L_LL, _B_R_LL, _B_L_FT, _B_L_LA, _B_R_LA, _B_L_UA, _B_R_UA = 11, 12, 15, 16, 17, 21, 22, 25, 26

# Locked SkeletonState u8 indices (human_skeleton.py)
_SKEL_U_HAS_KNEES: int = 3
_SKEL_U_HAS_LEFT_ARM: int = 7
_SKEL_U_HAS_RIGHT_ARM: int = 8

# LegTweaksState f64 indices (0..53 mirror exact core state layout; 54..55 hold config scalars)
LT_F64_HEAD: int = 0
LT_F64_HAS_PREV: int = 1
LT_F64_RESET_BUF: int = 2
LT_F64_FLOOR_INITED: int = 3
LT_F64_FLOOR_LEVEL: int = 4
LT_F64_HIP_TO_FLOOR: int = 5
LT_F64_DISENG_OFFSET: int = 6
LT_F64_STANDING_BLEND: int = 7
LT_F64_PREV_STANDING_BLEND: int = 8
LT_F64_STANDING_ACTIVE: int = 9
LT_F64_LOCKED_L: int = 10
LT_F64_LOCKED_R: int = 11
LT_F64_LOCK_METRIC_L: int = 12
LT_F64_LOCK_METRIC_R: int = 13
LT_F64_PRESSURE_VALID: int = 14
LT_F64_FRAMES_LOCKED_L: int = 15
LT_F64_FRAMES_LOCKED_R: int = 16
LT_F64_FRAMES_UNLOCKED_L: int = 17
LT_F64_FRAMES_UNLOCKED_R: int = 18
LT_F64_TOE_W_L: int = 19
LT_F64_TOE_READY_L: int = 20
LT_F64_TOE_W_R: int = 21
LT_F64_TOE_READY_R: int = 22
LT_F64_INV_DT: int = 23
LT_F64_VEL_THRESH: int = 24
LT_F64_ACC_THRESH: int = 25
LT_F64_HMD_ANCHOR_VALID: int = 26
LT_F64_HMD_POS_BASE: int = 27
LT_F64_HMD_ROT_BASE: int = 30
LT_F64_CHEST_ROT_BASE: int = 34
LT_F64_HIP_ROT_BASE: int = 38
LT_F64_HMD_STILL_S: int = 42
LT_F64_BODY_TURN_DEG: int = 43
LT_F64_BASELINE_VALID: int = 44
LT_F64_BASELINE_Y: int = 45
LT_F64_BASELINE_WARMUP_S: int = 46
LT_F64_BASELINE_DOWN_DWELL_S: int = 47
LT_F64_AUTO_REFINED: int = 48
LT_F64_JUMP_DWELL_S: int = 49
LT_F64_JUMP_SWAY_S: int = 50
LT_F64_JUMP_SUM_Y: int = 51
LT_F64_JUMP_CNT: int = 52
LT_F64_JUMP_END: int = 53
LT_F64_CORR_STRENGTH: int = 54
LT_F64_STEP_DT_OVERRIDE: int = 55
LT_F64_LEN: int = 64

LT_I64_HEAD: int = 0
LT_I64_COUNT: int = 1
LT_I64_LAST_POSTURE_NS: int = 2
LT_I64_LAST_FLOOR_NS: int = 3
LT_I64_LAST_BUF_NS: int = 4
LT_I64_LAST_NOW_NS: int = 5
LT_I64_LEN: int = 6

LT_U8_ENABLED: int = 0
LT_U8_ALWAYS_FLOORCLIP: int = 1
LT_U8_FLOOR_CLIP: int = 2
LT_U8_SKATING_CORR: int = 3
LT_U8_TOE_SNAP: int = 4
LT_U8_FOOT_PLANT: int = 5
LT_U8_LOCALIZER_MODE: int = 6
LT_U8_STANDING_ACTIVE: int = 7
LT_U8_LOCKED_L: int = 8
LT_U8_LOCKED_R: int = 9
LT_U8_HMD_OFF_HEAD: int = 10
LT_U8_HAS_PREV: int = 11
LT_U8_LEN: int = 12


class LegTweaksState(NamedTuple):
    """Numba-native flat SoA state for LegTweaks (zero Python objects)."""
    buf_pos: np.ndarray   # (BUF_LEN, 5, 3) float64 - raw computed lower-body positions
    buf_cpos: np.ndarray  # (BUF_LEN, 5, 3) float64 - corrected computed lower-body positions
    buf_rot: np.ndarray   # (BUF_LEN, 2, 4) float64 - raw foot rotations [L, R]
    buf_crot: np.ndarray  # (BUF_LEN, 2, 4) float64 - corrected foot rotations [L, R]
    vel: np.ndarray       # (BUF_LEN, 2, 3) float64 - foot frame deltas [L, R]
    acc: np.ndarray       # (BUF_LEN, 3, 3) float64 - COM [pos, vel, acc] ring buffer
    f64: np.ndarray       # (LT_F64_LEN,) float64
    i64: np.ndarray       # (LT_I64_LEN,) int64
    u8: np.ndarray        # (LT_U8_LEN,) uint8
    cur_pos: np.ndarray   # (5, 3) float64 - scratch current lower-body pos
    cur_rot: np.ndarray   # (5, 4) float64 - scratch current lower-body rot
    params: np.ndarray    # (40,) float64 - scratch pre-update params
    tflags: np.ndarray    # (6,) int32 - scratch tweak flags
    tparams: np.ndarray   # (4,) float64 - scratch tweak params
    work_m9: np.ndarray   # (9,) float64 - scratch 3x3 matrix


def make_leg_tweaks_state(
    *,
    correction_strength: float = 0.3,
    always_use_floorclip: bool = False,
    enabled: bool = True,
    floor_clip_enabled: bool = False,
    skating_correction_enabled: bool = False,
    toe_snap_enabled: bool = False,
    foot_plant_enabled: bool = False,
    localizer_mode: bool = False,
    step_dt_override_s: float = -1.0,
) -> LegTweaksState:
    """Allocate a clean C-contiguous LegTweaksState with zero Python objects."""
    buf_rot = np.zeros((BUF_LEN, 2, 4), dtype=np.float64)
    buf_rot[:, :, 0] = 1.0
    buf_crot = np.zeros((BUF_LEN, 2, 4), dtype=np.float64)
    buf_crot[:, :, 0] = 1.0
    cur_rot = np.zeros((5, 4), dtype=np.float64)
    cur_rot[:, 0] = 1.0
    f64 = np.zeros(LT_F64_LEN, dtype=np.float64)
    f64[LT_F64_RESET_BUF] = 1.0
    f64[LT_F64_FLOOR_INITED] = 1.0
    f64[LT_F64_STANDING_BLEND] = 1.0
    f64[LT_F64_PREV_STANDING_BLEND] = 1.0
    cs = float(correction_strength)
    d = (cs - 0.3) * MAX_CORRECTION_STRENGTH_DELTA
    f64[LT_F64_VEL_THRESH] = SKATING_VELOCITY_THRESHOLD + d
    f64[LT_F64_ACC_THRESH] = SKATING_ACCELERATION_THRESHOLD + d
    f64[LT_F64_CORR_STRENGTH] = cs
    f64[LT_F64_STEP_DT_OVERRIDE] = float(step_dt_override_s)
    i64 = np.zeros(LT_I64_LEN, dtype=np.int64)
    i64[LT_I64_LAST_BUF_NS] = time.perf_counter_ns()
    u8 = np.zeros(LT_U8_LEN, dtype=np.uint8)
    u8[LT_U8_ENABLED] = np.uint8(1 if enabled else 0)
    u8[LT_U8_ALWAYS_FLOORCLIP] = np.uint8(1 if always_use_floorclip else 0)
    u8[LT_U8_FLOOR_CLIP] = np.uint8(1 if floor_clip_enabled else 0)
    u8[LT_U8_SKATING_CORR] = np.uint8(1 if skating_correction_enabled else 0)
    u8[LT_U8_TOE_SNAP] = np.uint8(1 if toe_snap_enabled else 0)
    u8[LT_U8_FOOT_PLANT] = np.uint8(1 if foot_plant_enabled else 0)
    u8[LT_U8_LOCALIZER_MODE] = np.uint8(1 if localizer_mode else 0)
    return LegTweaksState(
        buf_pos=np.zeros((BUF_LEN, 5, 3), dtype=np.float64),
        buf_cpos=np.zeros((BUF_LEN, 5, 3), dtype=np.float64),
        buf_rot=buf_rot,
        buf_crot=buf_crot,
        vel=np.zeros((BUF_LEN, 2, 3), dtype=np.float64),
        acc=np.zeros((BUF_LEN, 3, 3), dtype=np.float64),
        f64=f64,
        i64=i64,
        u8=u8,
        cur_pos=np.zeros((5, 3), dtype=np.float64),
        cur_rot=cur_rot,
        params=np.zeros(40, dtype=np.float64),
        tflags=np.zeros(6, dtype=np.int32),
        tparams=np.zeros(4, dtype=np.float64),
        work_m9=np.zeros(9, dtype=np.float64),
    )


@njit(nogil=True, cache=True)
def _ieee_div(a: float, b: float) -> float:
    return (a / b) if b != 0.0 else (math.nan if (a == 0.0 or math.isnan(a)) else (math.inf if a > 0.0 else -math.inf))


@njit(nogil=True, cache=True)
def _col_z_unit(w: float, x: float, y: float, z: float):
    d = w * w + x * x + y * y + z * z
    if d == 0.0:
        return 0.0, 0.0, 0.0
    inv = 1.0 / d
    zx = 2.0 * (w * y + x * z) * inv
    zy = 2.0 * (y * z - w * x) * inv
    zz = (w * w - x * x - y * y + z * z) * inv
    m = math.sqrt(zx * zx + zy * zy + zz * zz)
    return (0.0, 0.0, 0.0) if m == 0.0 else (zx / m, zy / m, zz / m)


@njit(nogil=True, cache=True)
def _quat_up_y(w: float, x: float, y: float, z: float) -> float:
    n2 = w * w + x * x + y * y + z * z
    return 1.0 if n2 <= 1e-12 else 1.0 - 2.0 * (x * x + z * z) / n2


@njit(nogil=True, cache=True)
def _is_finite_q(w: float, x: float, y: float, z: float) -> bool:
    return (
        math.isfinite(w) and math.isfinite(x) and math.isfinite(y) and math.isfinite(z)
        and (w * w + x * x + y * y + z * z) > 1e-12
    )


@njit(nogil=True, cache=True)
def _quat_ang_deg(
    aw: float, ax: float, ay: float, az: float,
    bw: float, bx: float, by: float, bz: float,
) -> float:
    n0 = aw * aw + ax * ax + ay * ay + az * az
    n1 = bw * bw + bx * bx + by * by + bz * bz
    if (not math.isfinite(n0)) or (not math.isfinite(n1)) or n0 <= 1e-12 or n1 <= 1e-12:
        return 0.0
    ch = abs(ax * bx + ay * by + az * bz + aw * bw)
    vx = -aw * bx + ax * bw - ay * bz + az * by
    vy = -aw * by + ax * bz + ay * bw - az * bx
    vz = -aw * bz - ax * by + ay * bx + az * bw
    sh = math.sqrt(vx * vx + vy * vy + vz * vz)
    ang = 2.0 * math.atan2(sh, ch) * _RAD_TO_DEG if (math.isfinite(sh) and math.isfinite(ch)) else 0.0
    return ang if math.isfinite(ang) else 0.0


@njit(nogil=True, cache=True)
def _pressure_pred(
    com: np.ndarray, lf: np.ndarray, rf: np.ndarray, cma: np.ndarray, l_fl: float, r_fl: float
):
    ldx, ldy, ldz = lf[0] - com[0], lf[1] - com[1], lf[2] - com[2]
    lm = math.sqrt(ldx * ldx + ldy * ldy + ldz * ldz)
    lvx, lvy, lvz = (0.0, 0.0, 0.0) if lm == 0.0 else (ldx / lm, ldy / lm, ldz / lm)
    rdx, rdy, rdz = rf[0] - com[0], rf[1] - com[1], rf[2] - com[2]
    rm = math.sqrt(rdx * rdx + rdy * rdy + rdz * rdz)
    rvx, rvy, rvz = (0.0, 0.0, 0.0) if rm == 0.0 else (rdx / rm, rdy / rm, rdz / rm)
    lmh = _ieee_div(9.81 * lvy, 0.0 if lm == 0.0 else math.sqrt(lvx * lvx + lvy * lvy + lvz * lvz)) * 0.5
    rmh = _ieee_div(9.81 * rvy, 0.0 if rm == 0.0 else math.sqrt(rvx * rvx + rvy * rvy + rvz * rvz)) * 0.5
    lx, ly, lz, rx, ry, rz = lvx * lmh, lvy * lmh, lvz * lmh, rvx * rmh, rvy * rmh, rvz * rmh
    tx, ty, tz = cma[0], cma[1] + 9.81, cma[2]
    ll = lx * lx + ly * ly + lz * lz
    rr = rx * rx + ry * ry + rz * rz
    lr = lx * rx + ly * ry + lz * rz
    tl = tx * lx + ty * ly + tz * lz
    tr = tx * rx + ty * ry + tz * rz
    a = 1.0
    b = 1.0
    for _ in range(100):
        rl = tl - b * lr
        rr_r = tr - a * lr
        chg = False
        if a * 1.005 * ll < rl:
            na = a * 1.01
            chg = True
        elif a * 0.995 * ll > rl:
            na = a * 0.99
            chg = True
        else:
            na = a
        if b * 1.005 * rr < rr_r:
            b *= 1.01
            chg = True
        elif b * 0.995 * rr > rr_r:
            b *= 0.99
            chg = True
        if not chg:
            break
        a = na
    lx, ly, lz, rx, ry, rz = lx * a, ly * a, lz * a, rx * b, ry * b, rz * b
    ex, ey, ez = cma[0] - (lx + rx), cma[1] - (-9.81 + ly + ry), cma[2] - (lz + rz)
    if ex * ex + ey * ey + ez * ez > 16.0:
        return 0.1, 0.1, 0.0
    lp = math.sqrt((lx * 0.25) ** 2 + ly * ly + (lz * 0.25) ** 2) * _ieee_div(
        1.0, (lf[1] - l_fl - FLOOR_DISTANCE_CUTOFF) if lf[1] > l_fl + FLOOR_DISTANCE_CUTOFF else NEARLY_ZERO
    )
    rp = math.sqrt((rx * 0.25) ** 2 + ry * ry + (rz * 0.25) ** 2) * _ieee_div(
        1.0, (rf[1] - r_fl - FLOOR_DISTANCE_CUTOFF) if rf[1] > r_fl + FLOOR_DISTANCE_CUTOFF else NEARLY_ZERO
    )
    s = lp + rp
    return _ieee_div(lp, s), _ieee_div(rp, s), 1.0


@njit(nogil=True, cache=True)
def _is_non_standing(hy: float, lfy: float, rfy: float, fl: float, h2f: float, leg_len: float, up6: np.ndarray) -> bool:
    cal = h2f > MIN_CALIBRATED_HIP_DIST_M
    ref_h = max(h2f if cal else 0.0, leg_len)
    efl = fl if cal else min(lfy, rfy)
    hr = ((hy - efl) / ref_h) if ref_h > MIN_CALIBRATED_HIP_DIST_M else 1.0
    mx_th = max(up6[0], up6[1])
    mn_th = min(up6[0], up6[1])
    mx_sh = max(up6[2], up6[3])
    mn_sh = min(up6[2], up6[3])
    mx_tr = max(up6[4], up6[5])
    if ref_h <= MIN_CALIBRATED_HIP_DIST_M:
        return (mx_th < 0.25) or (mx_sh < 0.25) or (mx_tr < 0.45)
    return (
        (cal and hy < fl + h2f - h2f * STANDING_CUTOFF_VERTICAL)
        or ((mx_th < CHAIR_MAX_THIGH_UP_Y) and (hr < CHAIR_MAX_HIP_RATIO))
        or (
            (mn_th < CROSS_MIN_THIGH_UP_Y)
            and ((mn_sh < CROSS_MIN_SHIN_UP_Y) or (max(lfy, rfy) > efl + CROSS_FOOT_LIFT_M))
            and (hr < CHAIR_MAX_HIP_RATIO)
        )
        or ((mx_sh < KNEEL_MAX_SHIN_UP_Y) and (hr < KNEEL_MAX_HIP_RATIO))
        or ((mx_tr < LIE_MAX_TORSO_UP_Y) and ((hr < LIE_MAX_HIP_RATIO) or (mx_sh < LIE_MAX_SHIN_UP_Y)))
    )


@njit(nogil=True, cache=True)
def _update_standing(st: np.ndarray, pos: np.ndarray, leg_len: float, up6: np.ndarray, dt_s: float) -> bool:
    st[LT_F64_PREV_STANDING_BLEND] = st[LT_F64_STANDING_BLEND]
    ns = _is_non_standing(
        pos[0, 1], pos[3, 1], pos[4, 1],
        st[LT_F64_FLOOR_LEVEL], st[LT_F64_HIP_TO_FLOOR], leg_len, up6,
    )
    if dt_s > 0.0:
        if ns:
            st[LT_F64_STANDING_BLEND] = max(0.0, st[LT_F64_STANDING_BLEND] - dt_s / POSTURE_DISENGAGE_TAU_S)
        else:
            st[LT_F64_STANDING_BLEND] = min(1.0, st[LT_F64_STANDING_BLEND] + dt_s / POSTURE_REENGAGE_TAU_S)
    fl, h2f = st[LT_F64_FLOOR_LEVEL], st[LT_F64_HIP_TO_FLOOR]
    cutoff = fl + h2f - h2f * STANDING_CUTOFF_VERTICAL
    if h2f > MIN_CALIBRATED_HIP_DIST_M and pos[0, 1] < cutoff and (fl - cutoff) < -1e-4:
        st[LT_F64_DISENG_OFFSET] = clamp((1.0 - (fl - pos[0, 1]) / (fl - cutoff)) * MAX_DISENGAGEMENT_OFFSET, 0.0, MAX_DISENGAGEMENT_OFFSET)
    else:
        st[LT_F64_DISENG_OFFSET] = 0.0
    act = st[LT_F64_STANDING_BLEND] > POSTURE_ACTIVE_THRESH
    st[LT_F64_STANDING_ACTIVE] = 1.0 if act else 0.0
    return act


@njit(nogil=True, cache=True)
def _clip_pos(pos: np.ndarray, lq: np.ndarray, rq: np.ndarray, fl: float, flen: float, diseng: float, blend: float) -> None:
    if blend <= 0.0:
        return
    _, lo, _ = _col_z_unit(lq[0], lq[1], lq[2], lq[3])
    _, ro, _ = _col_z_unit(rq[0], rq[1], rq[2], rq[3])
    lf = fl + flen * clamp(lo, 0.0, DYNAMIC_DISPLACEMENT_CUTOFF) - diseng
    rf = fl + flen * clamp(ro, 0.0, DYNAMIC_DISPLACEMENT_CUTOFF) - diseng
    if pos[3, 1] >= lf and pos[4, 1] >= rf:
        return
    avg = 0.0
    if pos[3, 1] < lf:
        d = abs(lf - pos[3, 1]) * blend
        pos[3, 1] += d
        pos[1, 1] += d
        avg += d
    if pos[4, 1] < rf:
        d = abs(rf - pos[4, 1]) * blend
        pos[4, 1] += d
        pos[2, 1] += d
        avg += d
    pos[0, 1] += (avg * 0.5) * WAIST_PUSH_WEIGHT


@njit(nogil=True, cache=True)
def _floor_jump_step(st: np.ndarray, pos: np.ndarray, leg_len: float, up6: np.ndarray, p: np.ndarray) -> None:
    dt_s = p[20]
    if p[22] < 0.5:
        st[LT_F64_HMD_ANCHOR_VALID] = 0.0
        st[LT_F64_HMD_STILL_S] = 0.0
        st[LT_F64_BODY_TURN_DEG] = 0.0
        st[LT_F64_BASELINE_WARMUP_S] = 0.0
        st[LT_F64_BASELINE_DOWN_DWELL_S] = 0.0
        st[LT_F64_JUMP_DWELL_S:LT_F64_JUMP_END] = 0.0
        return
    reset_a = st[LT_F64_HMD_ANCHOR_VALID] < 0.5
    if not reset_a:
        disp = math.sqrt(
            (p[24] - st[LT_F64_HMD_POS_BASE]) ** 2
            + (p[25] - st[LT_F64_HMD_POS_BASE + 1]) ** 2
            + (p[26] - st[LT_F64_HMD_POS_BASE + 2]) ** 2
        )
        reset_a = (
            disp > HMD_TABLE_DISP_M
            or _quat_ang_deg(
                p[27], p[28], p[29], p[30],
                st[LT_F64_HMD_ROT_BASE], st[LT_F64_HMD_ROT_BASE + 1], st[LT_F64_HMD_ROT_BASE + 2], st[LT_F64_HMD_ROT_BASE + 3],
            ) > HMD_TABLE_ANG_DEG
        )
    if reset_a:
        st[LT_F64_HMD_POS_BASE : LT_F64_HMD_POS_BASE + 3] = p[24:27]
        st[LT_F64_HMD_ROT_BASE : LT_F64_HMD_ROT_BASE + 4] = p[27:31]
        st[LT_F64_CHEST_ROT_BASE : LT_F64_CHEST_ROT_BASE + 4] = p[31:35]
        st[LT_F64_HIP_ROT_BASE : LT_F64_HIP_ROT_BASE + 4] = p[35:39]
        st[LT_F64_HMD_STILL_S] = 0.0
        st[LT_F64_BODY_TURN_DEG] = 0.0
        st[LT_F64_HMD_ANCHOR_VALID] = 1.0
    elif dt_s > 0.0:
        st[LT_F64_HMD_STILL_S] += dt_s
        cs = _quat_ang_deg(
            p[31], p[32], p[33], p[34],
            st[LT_F64_CHEST_ROT_BASE], st[LT_F64_CHEST_ROT_BASE + 1], st[LT_F64_CHEST_ROT_BASE + 2], st[LT_F64_CHEST_ROT_BASE + 3],
        )
        hs = _quat_ang_deg(
            p[35], p[36], p[37], p[38],
            st[LT_F64_HIP_ROT_BASE], st[LT_F64_HIP_ROT_BASE + 1], st[LT_F64_HIP_ROT_BASE + 2], st[LT_F64_HIP_ROT_BASE + 3],
        )
        st[LT_F64_CHEST_ROT_BASE : LT_F64_CHEST_ROT_BASE + 4] = p[31:35]
        st[LT_F64_HIP_ROT_BASE : LT_F64_HIP_ROT_BASE + 4] = p[35:39]
        st[LT_F64_BODY_TURN_DEG] = clamp(
            st[LT_F64_BODY_TURN_DEG] - BODY_TURN_DECAY_DEG_S * dt_s + min(max(cs, hs), BODY_STEP_SLEW_CAP_DEG_S * dt_s),
            0.0,
            BODY_TURN_CAP_DEG,
        )
    hmd_ok = (p[23] < 0.5) and (
        not (st[LT_F64_HMD_STILL_S] >= HMD_TABLE_MIN_STILL_S and st[LT_F64_BODY_TURN_DEG] > BODY_ROT_WHILE_HMD_FROZEN_DEG)
    )
    mfy = min(pos[3, 1], pos[4, 1])
    fsp = abs(pos[3, 1] - pos[4, 1])
    h2f = pos[0, 1] - mfy
    if (not math.isfinite(mfy)) or (not math.isfinite(fsp)) or (not math.isfinite(h2f)):
        st[LT_F64_BASELINE_WARMUP_S] = 0.0
        st[LT_F64_BASELINE_DOWN_DWELL_S] = 0.0
        st[LT_F64_JUMP_DWELL_S:LT_F64_JUMP_END] = 0.0
        return
    very = (
        up6[0] > 0.96 and up6[1] > 0.96 and up6[2] > 0.94 and up6[3] > 0.94
        and up6[4] > 0.93 and up6[5] > 0.93 and fsp < FLOOR_FOOT_SPREAD_MAX_M
        and (leg_len <= 0.10 or h2f >= 0.94 * leg_len)
    )
    strict = (
        up6[0] > 0.90 and up6[1] > 0.90 and up6[2] > 0.85 and up6[3] > 0.85
        and up6[4] > 0.90 and up6[5] > 0.90 and fsp < FLOOR_STRICT_SPREAD_MAX_M
        and (leg_len <= 0.10 or h2f >= 0.88 * leg_len)
    )
    if (not hmd_ok) or (not strict):
        st[LT_F64_BASELINE_WARMUP_S] = 0.0
        st[LT_F64_BASELINE_DOWN_DWELL_S] = 0.0
        st[LT_F64_JUMP_DWELL_S:LT_F64_JUMP_END] = 0.0
        return
    fl = st[LT_F64_FLOOR_LEVEL]
    trig = (
        (mfy <= fl - FLOOR_JUMP_MIN_DIFF_M)
        or (
            st[LT_F64_BASELINE_VALID] > 0.5
            and mfy >= fl + FLOOR_JUMP_MIN_DIFF_M
            and mfy >= st[LT_F64_BASELINE_Y] + FLOOR_JUMP_MIN_DIFF_M
        )
        or (st[LT_F64_AUTO_REFINED] > 0.5 and mfy <= fl - FLOOR_AUTO_REFINE_DIFF_M)
    )
    if trig:
        st[LT_F64_BASELINE_WARMUP_S] = 0.0
        st[LT_F64_BASELINE_DOWN_DWELL_S] = 0.0
        if very:
            st[LT_F64_JUMP_SWAY_S] = 0.0
            if dt_s > 0.0:
                if st[LT_F64_JUMP_CNT] > 0.0 and abs(mfy - st[LT_F64_JUMP_SUM_Y] / st[LT_F64_JUMP_CNT]) > FLOOR_JUMP_TARGET_TOL_M:
                    st[LT_F64_JUMP_DWELL_S] = dt_s
                    st[LT_F64_JUMP_SUM_Y] = mfy
                    st[LT_F64_JUMP_CNT] = 1.0
                else:
                    st[LT_F64_JUMP_DWELL_S] += dt_s
                    st[LT_F64_JUMP_SUM_Y] += mfy
                    st[LT_F64_JUMP_CNT] += 1.0
                if st[LT_F64_JUMP_DWELL_S] >= FLOOR_JUMP_DWELL_S and st[LT_F64_JUMP_CNT] > 0.0:
                    nf = st[LT_F64_JUMP_SUM_Y] / st[LT_F64_JUMP_CNT]
                    st[LT_F64_FLOOR_LEVEL] = nf
                    st[LT_F64_HIP_TO_FLOOR] = pos[0, 1] - nf
                    st[LT_F64_AUTO_REFINED] = 1.0
                    st[LT_F64_BASELINE_VALID] = 1.0
                    st[LT_F64_BASELINE_Y] = nf
                    st[LT_F64_RESET_BUF] = 1.0
                    st[LT_F64_JUMP_DWELL_S:LT_F64_JUMP_END] = 0.0
        elif dt_s > 0.0:
            st[LT_F64_JUMP_SWAY_S] += dt_s
            if st[LT_F64_JUMP_SWAY_S] > FLOOR_JUMP_BRIEF_SWAY_S:
                st[LT_F64_JUMP_DWELL_S:LT_F64_JUMP_END] = 0.0
    else:
        st[LT_F64_JUMP_DWELL_S:LT_F64_JUMP_END] = 0.0
        if very and dt_s > 0.0:
            if st[LT_F64_BASELINE_VALID] < 0.5:
                st[LT_F64_BASELINE_WARMUP_S] += dt_s
                if st[LT_F64_BASELINE_WARMUP_S] >= FLOOR_BASELINE_WARMUP_S:
                    st[LT_F64_BASELINE_VALID] = 1.0
                    st[LT_F64_BASELINE_Y] = mfy
            elif abs(mfy - st[LT_F64_BASELINE_Y]) < FLOOR_JUMP_MIN_DIFF_M:
                st[LT_F64_BASELINE_DOWN_DWELL_S] = 0.0
                st[LT_F64_BASELINE_Y] += clamp(dt_s / FLOOR_BASELINE_EMA_TAU_S, 0.0, 0.25) * (mfy - st[LT_F64_BASELINE_Y])
            elif mfy <= st[LT_F64_BASELINE_Y] - FLOOR_JUMP_MIN_DIFF_M:
                st[LT_F64_BASELINE_DOWN_DWELL_S] += dt_s
                if st[LT_F64_BASELINE_DOWN_DWELL_S] >= FLOOR_JUMP_DWELL_S:
                    st[LT_F64_BASELINE_Y] = mfy
                    st[LT_F64_BASELINE_DOWN_DWELL_S] = 0.0
        elif not very:
            st[LT_F64_BASELINE_WARMUP_S] = 0.0
            st[LT_F64_BASELINE_DOWN_DWELL_S] = 0.0


@njit(nogil=True, cache=True)
def _leg_tweaks_pre_update_core(
    b_pos: np.ndarray, b_cpos: np.ndarray, b_frot: np.ndarray,
    b_vel: np.ndarray, b_com: np.ndarray, st: np.ndarray,
    cur_pos5x3: np.ndarray, cur_rot5x4: np.ndarray, dt_s: float, params: np.ndarray,
):
    up6 = params[0:6]
    leg_len = params[6]
    flen = params[7]
    loc_mode = params[18] > 0.5
    if st[LT_F64_FLOOR_INITED] < 0.5:
        nf = (cur_pos5x3[3, 1] + cur_pos5x3[4, 1]) * 0.5 + FLOOR_CALIBRATION_OFFSET
        st[LT_F64_FLOOR_LEVEL] = nf
        st[LT_F64_HIP_TO_FLOOR] = cur_pos5x3[0, 1] - nf
        st[LT_F64_RESET_BUF] = 1.0
        st[LT_F64_FLOOR_INITED] = 1.0
    if st[LT_F64_FLOOR_INITED] > 0.5 and (not loc_mode):
        _floor_jump_step(st, cur_pos5x3, leg_len, up6, params)
    hd = int(st[LT_F64_HEAD])
    if st[LT_F64_RESET_BUF] > 0.5 and (not loc_mode):
        b_pos[hd] = cur_pos5x3
        init_bl = (
            0.0
            if _is_non_standing(
                cur_pos5x3[0, 1], cur_pos5x3[3, 1], cur_pos5x3[4, 1],
                st[LT_F64_FLOOR_LEVEL], st[LT_F64_HIP_TO_FLOOR], leg_len, up6,
            )
            else 1.0
        )
        st[LT_F64_STANDING_BLEND] = init_bl
        st[LT_F64_PREV_STANDING_BLEND] = init_bl
        act = _update_standing(st, cur_pos5x3, leg_len, up6, 0.0)
        if act:
            _clip_pos(
                cur_pos5x3, cur_rot5x4[3], cur_rot5x4[4],
                st[LT_F64_FLOOR_LEVEL], flen, st[LT_F64_DISENG_OFFSET], st[LT_F64_STANDING_BLEND],
            )
        b_cpos[hd] = cur_pos5x3
        st[LT_F64_LOCKED_L] = float(UNLOCKED)
        st[LT_F64_LOCKED_R] = float(UNLOCKED)
        st[LT_F64_RESET_BUF] = 0.0
    else:
        act = _update_standing(st, cur_pos5x3, leg_len, up6, params[19])
    prev = hd
    hd = (hd + 1) % BUF_LEN
    st[LT_F64_HEAD] = float(hd)
    st[LT_F64_HAS_PREV] = 1.0
    b_pos[hd] = cur_pos5x3
    b_frot[hd, 0] = cur_rot5x4[3]
    b_frot[hd, 1] = cur_rot5x4[4]
    b_com[hd, 0] = params[14:17]
    b_vel[hd, 0] = cur_pos5x3[3] - b_pos[prev, 3]
    b_vel[hd, 1] = cur_pos5x3[4] - b_pos[prev, 4]
    lvm = math.sqrt(b_vel[hd, 0, 0] ** 2 + b_vel[hd, 0, 1] ** 2 + b_vel[hd, 0, 2] ** 2)
    rvm = math.sqrt(b_vel[hd, 1, 0] ** 2 + b_vel[hd, 1, 1] ** 2 + b_vel[hd, 1, 2] ** 2)
    u0, u1, u2 = _col_z_unit(cur_rot5x4[3, 0], cur_rot5x4[3, 1], cur_rot5x4[3, 2], cur_rot5x4[3, 3])
    o0, o1, o2 = _col_z_unit(b_frot[prev, 0, 0], b_frot[prev, 0, 1], b_frot[prev, 0, 2], b_frot[prev, 0, 3])
    lad = math.sqrt((u0 - o0) ** 2 + (u1 - o1) ** 2 + (u2 - o2) ** 2)
    l_fl = st[LT_F64_FLOOR_LEVEL] + flen * clamp(u1, 0.0, DYNAMIC_DISPLACEMENT_CUTOFF) - st[LT_F64_DISENG_OFFSET]
    u0, u1, u2 = _col_z_unit(cur_rot5x4[4, 0], cur_rot5x4[4, 1], cur_rot5x4[4, 2], cur_rot5x4[4, 3])
    o0, o1, o2 = _col_z_unit(b_frot[prev, 1, 0], b_frot[prev, 1, 1], b_frot[prev, 1, 2], b_frot[prev, 1, 3])
    rad = math.sqrt((u0 - o0) ** 2 + (u1 - o1) ** 2 + (u2 - o2) ** 2)
    r_fl = st[LT_F64_FLOOR_LEVEL] + flen * clamp(u1, 0.0, DYNAMIC_DISPLACEMENT_CUTOFF) - st[LT_F64_DISENG_OFFSET]
    lam = math.sqrt(params[8] ** 2 + params[9] ** 2 + params[10] ** 2)
    ram = math.sqrt(params[11] ** 2 + params[12] ** 2 + params[13] ** 2)
    b_com[hd, 1] = b_com[hd, 0] - b_com[prev, 0]
    b_com[hd, 2] = b_com[hd, 1] - b_com[prev, 1]
    a_th = (
        st[LT_F64_ACC_THRESH] * SKATING_LOCK_ENGAGE_PERCENT
        if int(params[17]) == FOOT_ACCEL
        else st[LT_F64_ACC_THRESH] + SIX_TRACKER_TOLERANCE
    )
    dv = abs(lvm - rvm)
    sv = 0.25 if dv > 1.75 else (3.2 if dv < 0.1 else 3.2 * (dv - 1.75) / (0.1 - 1.75) - 1.0)
    pl, pr, st[LT_F64_PRESSURE_VALID] = _pressure_pred(b_com[hd, 0], cur_pos5x3[3], cur_pos5x3[4], b_com[hd, 2], l_fl, r_fl)
    l_sv = (1.0 + sv * 0.5) * clamp(pl * 2.0, 0.1, 1.9)
    r_sv = (1.0 + sv * 0.5) * clamp(pr * 2.0, 0.1, 1.9)
    inv_dt = _ieee_div(1.0, params[21] if params[21] > 0.0 else dt_s)
    st[LT_F64_INV_DT] = inv_dt
    if not act:
        st[LT_F64_LOCKED_L] = float(UNLOCKED)
        st[LT_F64_LOCKED_R] = float(UNLOCKED)
    else:
        for s in range(2):
            if s == 0:
                vm, ad, am, sv_i, fl_i = lvm, lad, lam, l_sv, l_fl
            else:
                vm, ad, am, sv_i, fl_i = rvm, rad, ram, r_sv, r_fl
            fi = 3 + s
            sc = SKATING_LOCK_ENGAGE_PERCENT if int(st[LT_F64_LOCKED_L + s]) == UNLOCKED else 1.0
            hd_i = math.hypot(b_cpos[prev, fi, 0] - cur_pos5x3[fi, 0], b_cpos[prev, fi, 2] - cur_pos5x3[fi, 2])
            unl = (
                hd_i > SKATING_DISTANCE_CUTOFF * sc
                or vm * inv_dt > st[LT_F64_VEL_THRESH] * sc * sv_i
                or ad * inv_dt > SKATING_ROTVELOCITY_THRESHOLD * sc * sv_i
                or cur_pos5x3[fi, 1] > fl_i + FLOOR_DISTANCE_CUTOFF
                or am > a_th
            )
            st[LT_F64_LOCKED_L + s] = float(UNLOCKED if unl else LOCKED)
            st[LT_F64_LOCK_METRIC_L + s] = (
                _ieee_div(vm * inv_dt, st[LT_F64_VEL_THRESH] * sv_i)
                + _ieee_div(am, st[LT_F64_ACC_THRESH] * sv)
            ) * 0.5
    for s in range(2):
        if int(st[LT_F64_LOCKED_L + s]) == LOCKED:
            st[LT_F64_FRAMES_UNLOCKED_L + s] = 0.0
            st[LT_F64_FRAMES_LOCKED_L + s] += 1.0
        else:
            st[LT_F64_FRAMES_LOCKED_L + s] = 0.0
            st[LT_F64_FRAMES_UNLOCKED_L + s] += 1.0
    return st[LT_F64_STANDING_BLEND], act


@njit(nogil=True, cache=True)
def leg_tweaks_pre_update(buf_arrays, cur_pos5x3: np.ndarray, cur_rot5x4: np.ndarray, dt_s: float, params: np.ndarray):
    """Ingest skeleton state, update floor-jump/posture, and push ring buffer (LegTweaks.kt)."""
    b_pos, b_cpos, b_frot, _, b_vel, b_com, st = buf_arrays
    return _leg_tweaks_pre_update_core(b_pos, b_cpos, b_frot, b_vel, b_com, st, cur_pos5x3, cur_rot5x4, dt_s, params)


@njit(nogil=True, cache=True)
def leg_tweaks_solve_lower_body(
    hip_p3: np.ndarray, foot_p3: np.ndarray, knee_p3: np.ndarray,
    u_len: float, l_len: float, out_knee_p3: np.ndarray,
) -> None:
    """Analytical 2-bone knee IK in the hip-knee-foot plane preserving (u_len, l_len)."""
    dx = foot_p3[0] - hip_p3[0]
    dy = foot_p3[1] - hip_p3[1]
    dz = foot_p3[2] - hip_p3[2]
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d < 1e-9 or u_len <= 0.0 or l_len <= 0.0:
        out_knee_p3[0], out_knee_p3[1], out_knee_p3[2] = knee_p3[0], knee_p3[1], knee_p3[2]
        return
    dc = clamp(d, abs(u_len - l_len) + 1e-6, u_len + l_len - 1e-6)
    ex, ey, ez = dx / d, dy / d, dz / d
    kx = knee_p3[0] - hip_p3[0]
    ky = knee_p3[1] - hip_p3[1]
    kz = knee_p3[2] - hip_p3[2]
    pr = kx * ex + ky * ey + kz * ez
    px, py, pz = kx - pr * ex, ky - pr * ey, kz - pr * ez
    pm = math.sqrt(px * px + py * py + pz * pz)
    if pm < 1e-9:
        px, py, pz = -ez, 0.0, ex
        pm = math.hypot(px, pz)
    px, py, pz = (px / pm, py / pm, pz / pm) if pm > 1e-9 else (0.0, 0.0, 1.0)
    a = (u_len * u_len - l_len * l_len + dc * dc) / (2.0 * dc)
    h = math.sqrt(max(0.0, u_len * u_len - a * a))
    out_knee_p3[0] = hip_p3[0] + a * ex + h * px
    out_knee_p3[1] = hip_p3[1] + a * ey + h * py
    out_knee_p3[2] = hip_p3[2] + a * ez + h * pz


@njit(nogil=True, cache=True)
def _corr_unlocked_foot(
    fx: float, fz: float, pfx: float, pfz: float, pcfx: float, pcfz: float,
    vx: float, vz: float, fr_unl: float, l_unl: float, inv_dt: float,
):
    dx, dz = fx - pcfx, fz - pcfz
    if math.hypot(dx, dz) <= NEARLY_ZERO:
        return fx, fz
    nx, nz = pcfx - (pfx - fx), pcfz - (pfz - fz)
    dl = math.hypot(nx - pcfx, nz - pcfz)
    if dl < MIN_ACCEPTABLE_ERROR:
        w = CORRECTION_WEIGHT_MIN
    elif dl > MAX_ACCEPTABLE_ERROR:
        w = CORRECTION_WEIGHT_MAX
    else:
        w = CORRECTION_WEIGHT_MIN + (dl - MIN_ACCEPTABLE_ERROR) / (MAX_ACCEPTABLE_ERROR - MIN_ACCEPTABLE_ERROR) * (
            CORRECTION_WEIGHT_MAX - CORRECTION_WEIGHT_MIN
        )
    cc = CONTINUOUS_CORRECTION_DIST if fr_unl >= CONTINUOUS_CORRECTION_WARMUP else CONTINUOUS_CORRECTION_DIST * (
        l_unl / CONTINUOUS_CORRECTION_WARMUP
    )
    if vx * dx > 0.0:
        nx += vx * w + _ieee_div(cc * (1.0 if vx > 0.0 else -1.0), inv_dt)
    elif vx * dx < 0.0:
        nx -= vx * w + _ieee_div(cc * (1.0 if vx > 0.0 else -1.0), inv_dt)
    if vz * dz > 0.0:
        nz += vz * w + _ieee_div(cc * (1.0 if vz > 0.0 else -1.0), inv_dt)
    elif vz * dz < 0.0:
        nz -= vz * w + _ieee_div(cc * (1.0 if vz > 0.0 else -1.0), inv_dt)
    return (fx if (fx - pcfx) * (fx - nx) < 0.0 else nx), (fz if (fz - pcfz) * (fz - nz) < 0.0 else nz)


@njit(nogil=True, cache=True)
def _leg_tweaks_tweak_legs_core(
    b_pos: np.ndarray, b_cpos: np.ndarray, b_frot: np.ndarray, b_cfrot: np.ndarray,
    b_vel: np.ndarray, st: np.ndarray,
    out_pos5x3: np.ndarray, out_rot5x4: np.ndarray,
    floor_lvl: float, flags: np.ndarray, params: np.ndarray, m9: np.ndarray,
) -> None:
    hd = int(st[LT_F64_HEAD])
    prev = (hd - 1) % BUF_LEN
    has_prev = st[LT_F64_HAS_PREV] > 0.5
    flen = params[0]
    loc_mode = params[1] > 0.5
    inited = params[2] > 0.5
    if (flags[0] != 0 or flags[1] != 0) and has_prev:
        for s in range(2):
            fi = 3 + s
            ki = 1 + s
            has_ft = flags[4 + s] != 0
            qw, qx, qy, qz = b_frot[hd, s, 0], b_frot[hd, s, 1], b_frot[hd, s, 2], b_frot[hd, s, 3]
            vx = out_pos5x3[fi, 0] - out_pos5x3[ki, 0]
            vy = out_pos5x3[fi, 1] - out_pos5x3[ki, 1]
            vz = out_pos5x3[fi, 2] - out_pos5x3[ki, 2]
            vm = math.sqrt(vx * vx + vy * vy + vz * vz)
            ka = 0.0 if vm == 0.0 else math.hypot(vx / vm, vz / vm)
            if ka < MAXIMUM_CORRECTION_ANGLE:
                mw = 1.0
            elif ka < MAXIMUM_CORRECTION_ANGLE_DELTA:
                mw = 1.0 - (ka - MAXIMUM_CORRECTION_ANGLE) / (MAXIMUM_CORRECTION_ANGLE_DELTA - MAXIMUM_CORRECTION_ANGLE)
            else:
                mw = 0.0
            fy = out_pos5x3[fi, 1]
            if flags[0] != 0:
                pw = 0.0 if fy - floor_lvl > ROTATION_CORRECTION_VERTICAL else clamp(
                    1.0 - (fy - floor_lvl) / ROTATION_CORRECTION_VERTICAL, 0.0, 1.0
                )
                qto_mat3_s(qw, qx, qy, qz, m9, 0)
                _, ey, _ = mat3_to_euler_s(_EULER_YZX, m9, 0)
                yw, yx, yy, yz = qrot_y_s(ey)
                if has_ft:
                    pw *= 1.0 - (
                        clamp(qangle_r_s(qw, qx, qy, qz, yw, yx, yy, yz) / _TWO_PI, MIN_DISTANCE_FOR_PLANT, MAX_DISTANCE_FOR_PLANT)
                        - MIN_DISTANCE_FOR_PLANT
                    ) / (MAX_DISTANCE_FOR_PLANT - MIN_DISTANCE_FOR_PLANT)
                qw, qx, qy, qz = qinterp_r_s(qw, qx, qy, qz, yw, yx, yy, yz, pw * mw)
            if flags[1] != 0 and not (flags[4] != 0 and flags[5] != 0):
                ah = clamp(fy - floor_lvl, 0.0, flen)
                r_a = _ieee_div(ah, flen)
                if ah > flen * MAXIMUM_TOE_DOWN_ANGLE:
                    t_ang = math.asin(MAXIMUM_TOE_DOWN_ANGLE)
                elif abs(r_a) <= 1.0:
                    t_ang = math.asin(r_a)
                else:
                    t_ang = math.nan
                if fy - floor_lvl > flen * TOE_SNAP_COOLDOWN:
                    tw = 0.0
                else:
                    tw = clamp(1.0 - _ieee_div(fy - floor_lvl - flen, flen * (TOE_SNAP_COOLDOWN - 1.0)), 0.0, 1.0)
                ti = LT_F64_TOE_W_L + 2 * s
                if st[ti + 1] < 0.5:
                    tw = min(tw, st[ti])
                if not has_ft:
                    qto_mat3_s(qw, qx, qy, qz, m9, 0)
                    _, ey, ez = mat3_to_euler_s(_EULER_YZX, m9, 0)
                    rw, rx, ry, rz = q_from_euler_s(_EULER_YZX, -t_ang, ey, ez)
                    qw, qx, qy, qz = qinterp_r_s(qw, qx, qy, qz, rw, rx, ry, rz, tw * mw)
                if fy - floor_lvl > flen * MAXIMUM_TOE_DOWN_ANGLE:
                    st[ti + 1] = 0.0
                    st[ti] = tw
                elif fy - floor_lvl <= 0.0:
                    st[ti + 1] = 1.0
                    st[ti] = 1.0
            b_cfrot[hd, s, 0], b_cfrot[hd, s, 1], b_cfrot[hd, s, 2], b_cfrot[hd, s, 3] = qw, qx, qy, qz
            out_rot5x4[fi, 0], out_rot5x4[fi, 1], out_rot5x4[fi, 2], out_rot5x4[fi, 3] = qw, qx, qy, qz
    # CRITICAL INVARIANT: pass raw foot rotations b_frot[hd] (never post-plant out_rot5x4) to _clip_pos
    if flags[2] != 0 and (not loc_mode):
        _clip_pos(
            out_pos5x3, b_frot[hd, 0], b_frot[hd, 1], floor_lvl, flen,
            st[LT_F64_DISENG_OFFSET], st[LT_F64_STANDING_BLEND],
        )
    if flags[3] != 0 and has_prev and st[LT_F64_STANDING_BLEND] > 0.0:
        rlx, rlz, rrx, rrz = out_pos5x3[3, 0], out_pos5x3[3, 2], out_pos5x3[4, 0], out_pos5x3[4, 2]
        for s in range(2):
            fi = 3 + s
            if int(st[LT_F64_LOCKED_L + s]) == LOCKED:
                out_pos5x3[fi, 0] = b_cpos[prev, fi, 0]
                out_pos5x3[fi, 2] = b_cpos[prev, fi, 2]
            else:
                out_pos5x3[fi, 0], out_pos5x3[fi, 2] = _corr_unlocked_foot(
                    out_pos5x3[fi, 0], out_pos5x3[fi, 2],
                    b_pos[prev, fi, 0], b_pos[prev, fi, 2],
                    b_cpos[prev, fi, 0], b_cpos[prev, fi, 2],
                    b_vel[hd, s, 0], b_vel[hd, s, 2],
                    st[LT_F64_FRAMES_UNLOCKED_L + s], st[LT_F64_FRAMES_UNLOCKED_L], st[LT_F64_INV_DT],
                )
        if st[LT_F64_STANDING_BLEND] < st[LT_F64_PREV_STANDING_BLEND] and st[LT_F64_PREV_STANDING_BLEND] > 1e-4:
            sr = st[LT_F64_STANDING_BLEND] / st[LT_F64_PREV_STANDING_BLEND]
            out_pos5x3[3, 0] = rlx + sr * (out_pos5x3[3, 0] - rlx)
            out_pos5x3[3, 2] = rlz + sr * (out_pos5x3[3, 2] - rlz)
            out_pos5x3[4, 0] = rrx + sr * (out_pos5x3[4, 0] - rrx)
            out_pos5x3[4, 2] = rrz + sr * (out_pos5x3[4, 2] - rrz)
    if inited and st[LT_F64_STANDING_BLEND] > 0.0:
        for s in range(2):
            fi = 3 + s
            ki = 1 + s
            out_pos5x3[ki, 0] += (out_pos5x3[fi, 0] - b_pos[hd, fi, 0]) * KNEE_LATERAL_WEIGHT
            out_pos5x3[ki, 2] += (out_pos5x3[fi, 2] - b_pos[hd, fi, 2]) * KNEE_LATERAL_WEIGHT
    b_cpos[hd] = out_pos5x3


@njit(nogil=True, cache=True)
def leg_tweaks_tweak_legs(
    buf_arrays, out_pos5x3: np.ndarray, out_rot5x4: np.ndarray,
    floor_lvl: float, flags: np.ndarray, params: np.ndarray,
) -> None:
    """Apply foot-rotations, floor-clip, skating (linear release), and knee shift (LegTweaks.kt)."""
    b_pos, b_cpos, b_frot, b_cfrot, b_vel, _, st = buf_arrays
    m9 = np.empty(9, dtype=np.float64)
    _leg_tweaks_tweak_legs_core(b_pos, b_cpos, b_frot, b_cfrot, b_vel, st, out_pos5x3, out_rot5x4, floor_lvl, flags, params, m9)


@njit(nogil=True, cache=True)
def _compute_com_soa(
    hp: np.ndarray, tp: np.ndarray, gr: np.ndarray, hip_p3: np.ndarray, arms: bool, out3: np.ndarray
) -> None:
    ux, uy, uz = _col_z_unit(gr[_B_UCHEST, 0], gr[_B_UCHEST, 1], gr[_B_UCHEST, 2], gr[_B_UCHEST, 3])
    am = 2.0 * (0.0263 + 0.0224)
    for c in range(3):
        uc = ux if c == 0 else (uy if c == 1 else uz)
        v = (
            hp[_B_HEAD, c] * 0.0827
            + (hp[_B_CHEST, c] + tp[_B_CHEST, c]) * 0.0935
            + hp[_B_WAIST, c] * 0.1320
            + hp[_B_HIP, c] * 0.1530
            + ((hp[_B_L_LL, c] + tp[_B_L_LL, c]) + (hp[_B_R_LL, c] + tp[_B_R_LL, c])) * 0.0310
            + ((hp[_B_L_UL, c] + tp[_B_L_UL, c]) + (hp[_B_R_UL, c] + tp[_B_R_UL, c])) * 0.0561
        )
        if arms:
            v += (
                ((hp[_B_L_UA, c] + tp[_B_L_UA, c]) + (hp[_B_R_UA, c] + tp[_B_R_UA, c])) * 0.01315
                + ((hp[_B_L_LA, c] + tp[_B_L_LA, c]) + (hp[_B_R_LA, c] + tp[_B_R_LA, c])) * 0.0112
            )
        else:
            v += (hp[_B_WAIST, c] + uc * DEFAULT_ARM_DISTANCE) * am
        out3[c] = hip_p3[c] + (v - hp[_B_HIP_TRK, c])


@njit(nogil=True, cache=True)
def _reset_floor_mon_njit(lt: LegTweaksState) -> None:
    lt.i64[LT_I64_LAST_FLOOR_NS] = 0
    for k in range(LT_F64_HMD_ANCHOR_VALID, LT_F64_BASELINE_VALID):
        lt.f64[k] = 0.0
    lt.f64[LT_F64_BASELINE_WARMUP_S] = 0.0
    lt.f64[LT_F64_BASELINE_DOWN_DWELL_S] = 0.0
    for k in range(LT_F64_JUMP_DWELL_S, LT_F64_JUMP_END):
        lt.f64[k] = 0.0


@njit(nogil=True, cache=True)
def leg_tweaks_reset_floor_njit(lt: LegTweaksState) -> None:
    """Reset floor calibration and floor-jump monitor state."""
    lt.f64[LT_F64_FLOOR_INITED] = 0.0
    lt.i64[LT_I64_LAST_POSTURE_NS] = 0
    lt.f64[LT_F64_BASELINE_VALID] = 0.0
    lt.f64[LT_F64_BASELINE_Y] = 0.0
    lt.f64[LT_F64_AUTO_REFINED] = 0.0
    _reset_floor_mon_njit(lt)


@njit(nogil=True, cache=True)
def leg_tweaks_reset_buffer_njit(lt: LegTweaksState) -> None:
    """Mark ring buffer for re-initialization on next step and reset floor monitor."""
    lt.f64[LT_F64_RESET_BUF] = 1.0
    lt.i64[LT_I64_LAST_POSTURE_NS] = 0
    _reset_floor_mon_njit(lt)


@njit(nogil=True, cache=True)
def leg_tweaks_clear_ring_njit(lt: LegTweaksState) -> None:
    """Clear ring history flags after toggling floor-clip or skating correction."""
    lt.f64[LT_F64_HAS_PREV] = 0.0
    lt.f64[LT_F64_RESET_BUF] = 1.0
    lt.f64[LT_F64_LOCKED_L] = float(STATE_UNKNOWN)
    lt.f64[LT_F64_LOCKED_R] = float(STATE_UNKNOWN)
    lt.u8[LT_U8_HAS_PREV] = np.uint8(0)
    lt.u8[LT_U8_LOCKED_L] = np.uint8(STATE_UNKNOWN)
    lt.u8[LT_U8_LOCKED_R] = np.uint8(STATE_UNKNOWN)
    lt.i64[LT_I64_COUNT] = 0


@njit(nogil=True, cache=True)
def leg_tweaks_set_correction_strength_njit(lt: LegTweaksState, val: float) -> None:
    """Update skating correction strength and thresholds in place."""
    d = (val - lt.f64[LT_F64_CORR_STRENGTH]) * MAX_CORRECTION_STRENGTH_DELTA
    lt.f64[LT_F64_VEL_THRESH] += d
    lt.f64[LT_F64_ACC_THRESH] += d
    lt.f64[LT_F64_CORR_STRENGTH] = val


@njit(nogil=True, cache=True)
def leg_tweaks_set_localizer_mode_njit(lt: LegTweaksState, enabled: bool) -> None:
    """Toggle localizer mode and re-anchor floor to 0.0 when enabled."""
    lt.u8[LT_U8_LOCALIZER_MODE] = np.uint8(1 if enabled else 0)
    if enabled:
        lt.f64[LT_F64_FLOOR_LEVEL] = 0.0
        lt.f64[LT_F64_HIP_TO_FLOOR] = lt.cur_pos[0, 1]
        lt.f64[LT_F64_BASELINE_VALID] = 0.0
        lt.f64[LT_F64_BASELINE_Y] = 0.0
        lt.f64[LT_F64_AUTO_REFINED] = 0.0
        _reset_floor_mon_njit(lt)


@njit(nogil=True, cache=True)
def _leg_tweaks_step_core_njit(
    lt: LegTweaksState, skel, trk: TrackerSoA,
    posture_dt: float, floor_dt: float, buf_dt: float,
) -> None:
    """Core @njit LegTweaks step mutating ONLY skel.comp_pos/comp_rot (NEVER any bone array)."""
    has_knees = skel.u8[_SKEL_U_HAS_KNEES] != 0
    if ((not has_knees) and lt.u8[LT_U8_ALWAYS_FLOORCLIP] == 0) or lt.u8[LT_U8_ENABLED] == 0:
        return
    cp = lt.cur_pos
    cr = lt.cur_rot
    p = lt.params
    for i in range(5):
        if skel.comp_present[i] != 0:
            cp[i, 0] = skel.comp_pos[i, 0]
            cp[i, 1] = skel.comp_pos[i, 1]
            cp[i, 2] = skel.comp_pos[i, 2]
            cr[i, 0] = skel.comp_rot[i, 0]
            cr[i, 1] = skel.comp_rot[i, 1]
            cr[i, 2] = skel.comp_rot[i, 2]
            cr[i, 3] = skel.comp_rot[i, 3]
        else:
            cp[i, 0], cp[i, 1], cp[i, 2] = 0.0, 0.0, 0.0
            cr[i, 0], cr[i, 1], cr[i, 2], cr[i, 3] = 1.0, 0.0, 0.0, 0.0
    for k in range(40):
        p[k] = 0.0

    gr = skel.bone_global_rot
    p[0] = _quat_up_y(gr[_B_L_UL, 0], gr[_B_L_UL, 1], gr[_B_L_UL, 2], gr[_B_L_UL, 3])
    p[1] = _quat_up_y(gr[_B_R_UL, 0], gr[_B_R_UL, 1], gr[_B_R_UL, 2], gr[_B_R_UL, 3])
    p[2] = _quat_up_y(gr[_B_L_LL, 0], gr[_B_L_LL, 1], gr[_B_L_LL, 2], gr[_B_L_LL, 3])
    p[3] = _quat_up_y(gr[_B_R_LL, 0], gr[_B_R_LL, 1], gr[_B_R_LL, 2], gr[_B_R_LL, 3])
    p[4] = _quat_up_y(gr[_B_HIP, 0], gr[_B_HIP, 1], gr[_B_HIP, 2], gr[_B_HIP, 3])
    p[5] = _quat_up_y(gr[_B_CHEST, 0], gr[_B_CHEST, 1], gr[_B_CHEST, 2], gr[_B_CHEST, 3])
    p[6] = skel.bone_len[_B_L_UL] + skel.bone_len[_B_L_LL]
    p[7] = skel.bone_len[_B_L_FT]

    pm = skel.pos_slot_map
    lf_s = int(pm[11])
    rf_s = int(pm[12])
    ll_s = int(pm[9])
    rl_s = int(pm[10])
    la_s = lf_s if lf_s >= 0 else ll_s
    ra_s = rf_s if rf_s >= 0 else rl_s
    if la_s >= 0:
        p[8] = trk.acc[la_s, 0]
        p[9] = trk.acc[la_s, 1]
        p[10] = trk.acc[la_s, 2]
    if ra_s >= 0:
        p[11] = trk.acc[ra_s, 0]
        p[12] = trk.acc[ra_s, 1]
        p[13] = trk.acc[ra_s, 2]

    has_arms = (skel.u8[_SKEL_U_HAS_LEFT_ARM] != 0) and (skel.u8[_SKEL_U_HAS_RIGHT_ARM] != 0)
    _compute_com_soa(skel.bone_head, skel.bone_tail, gr, cp[0], has_arms, p[14:17])
    p[17] = float(FOOT_ACCEL if (lf_s >= 0 and rf_s >= 0) else ANKLE_ACCEL)
    p[18] = 1.0 if lt.u8[LT_U8_LOCALIZER_MODE] != 0 else 0.0
    p[19] = posture_dt
    p[20] = floor_dt
    p[21] = buf_dt

    # Pack floor-jump monitor inputs directly from TrackerSoA & bone_global_rot
    hip_s = int(pm[6])
    wst_s = int(pm[5])
    if hip_s >= 0 and (int(trk.flags[hip_s]) & F_SEND) != 0:
        th_s = hip_s
    elif wst_s >= 0 and (int(trk.flags[wst_s]) & F_SEND) != 0:
        th_s = wst_s
    else:
        th_s = -1
    ch_s = int(pm[4])
    uch_s = int(pm[3])
    if ch_s >= 0 and (int(trk.flags[ch_s]) & F_SEND) != 0:
        tc_s = ch_s
    elif uch_s >= 0 and (int(trk.flags[uch_s]) & F_SEND) != 0:
        tc_s = uch_s
    else:
        tc_s = -1
    hd_s = int(pm[1])
    lul_s = int(pm[7])
    rul_s = int(pm[8])
    if (
        has_knees
        and lul_s >= 0 and (int(trk.flags[lul_s]) & F_SEND) != 0
        and rul_s >= 0 and (int(trk.flags[rul_s]) & F_SEND) != 0
        and ll_s >= 0 and (int(trk.flags[ll_s]) & F_SEND) != 0
        and rl_s >= 0 and (int(trk.flags[rl_s]) & F_SEND) != 0
        and th_s >= 0
        and tc_s >= 0
        and hd_s >= 0
        and (int(trk.flags[hd_s]) & (F_SEND | F_POS | F_ROT)) == (F_SEND | F_POS | F_ROT)
    ):
        hp0, hp1, hp2 = trk.pos[hd_s, 0], trk.pos[hd_s, 1], trk.pos[hd_s, 2]
        hr0, hr1, hr2, hr3 = trk.rot[hd_s, 0], trk.rot[hd_s, 1], trk.rot[hd_s, 2], trk.rot[hd_s, 3]
        cq0, cq1, cq2, cq3 = trk.rot[tc_s, 0], trk.rot[tc_s, 1], trk.rot[tc_s, 2], trk.rot[tc_s, 3]
        hq0, hq1, hq2, hq3 = trk.rot[th_s, 0], trk.rot[th_s, 1], trk.rot[th_s, 2], trk.rot[th_s, 3]
        if (
            math.isfinite(hp0) and math.isfinite(hp1) and math.isfinite(hp2)
            and (hp0 != 0.0 or hp1 != 0.0 or hp2 != 0.0)
            and _is_finite_q(hr0, hr1, hr2, hr3)
            and _is_finite_q(cq0, cq1, cq2, cq3)
            and _is_finite_q(hq0, hq1, hq2, hq3)
            and _is_finite_q(gr[_B_CHEST, 0], gr[_B_CHEST, 1], gr[_B_CHEST, 2], gr[_B_CHEST, 3])
            and _is_finite_q(gr[_B_HIP, 0], gr[_B_HIP, 1], gr[_B_HIP, 2], gr[_B_HIP, 3])
        ):
            p[22] = 1.0
            p[23] = 1.0 if lt.u8[LT_U8_HMD_OFF_HEAD] != 0 else 0.0
            p[24], p[25], p[26] = hp0, hp1, hp2
            p[27], p[28], p[29], p[30] = hr0, hr1, hr2, hr3
            p[31], p[32], p[33], p[34] = cq0, cq1, cq2, cq3
            p[35], p[36], p[37], p[38] = hq0, hq1, hq2, hq3

    _leg_tweaks_pre_update_core(
        lt.buf_pos, lt.buf_cpos, lt.buf_rot, lt.vel, lt.acc, lt.f64, cp, cr, buf_dt, p
    )

    tf = lt.tflags
    tp = lt.tparams
    tf[0] = 1 if lt.u8[LT_U8_FOOT_PLANT] != 0 else 0
    tf[1] = 1 if lt.u8[LT_U8_TOE_SNAP] != 0 else 0
    tf[2] = 1 if lt.u8[LT_U8_FLOOR_CLIP] != 0 else 0
    tf[3] = 1 if lt.u8[LT_U8_SKATING_CORR] != 0 else 0
    tf[4] = 1 if lf_s >= 0 else 0
    tf[5] = 1 if rf_s >= 0 else 0
    tp[0] = p[7]
    tp[1] = p[18]
    tp[2] = lt.f64[LT_F64_FLOOR_INITED]

    _leg_tweaks_tweak_legs_core(
        lt.buf_pos, lt.buf_cpos, lt.buf_rot, lt.buf_crot, lt.vel, lt.f64,
        cp, cr, lt.f64[LT_F64_FLOOR_LEVEL], tf, tp, lt.work_m9,
    )

    # CRITICAL INVARIANT: mutate ONLY the 5 computed lower-body slots, NEVER any bone array
    if (tf[0] != 0 or tf[1] != 0) and lt.f64[LT_F64_HAS_PREV] > 0.5:
        if skel.comp_present[3] != 0:
            skel.comp_rot[3, 0], skel.comp_rot[3, 1], skel.comp_rot[3, 2], skel.comp_rot[3, 3] = cr[3, 0], cr[3, 1], cr[3, 2], cr[3, 3]
        if skel.comp_present[4] != 0:
            skel.comp_rot[4, 0], skel.comp_rot[4, 1], skel.comp_rot[4, 2], skel.comp_rot[4, 3] = cr[4, 0], cr[4, 1], cr[4, 2], cr[4, 3]
    for i in range(5):
        if skel.comp_present[i] != 0:
            skel.comp_pos[i, 0], skel.comp_pos[i, 1], skel.comp_pos[i, 2] = cp[i, 0], cp[i, 1], cp[i, 2]

    lt.i64[LT_I64_HEAD] = int(lt.f64[LT_F64_HEAD])
    if lt.i64[LT_I64_COUNT] < BUF_LEN:
        lt.i64[LT_I64_COUNT] += 1
    lt.u8[LT_U8_HAS_PREV] = np.uint8(1 if lt.f64[LT_F64_HAS_PREV] > 0.5 else 0)
    lt.u8[LT_U8_STANDING_ACTIVE] = np.uint8(1 if lt.f64[LT_F64_STANDING_ACTIVE] > 0.5 else 0)
    lt.u8[LT_U8_LOCKED_L] = np.uint8(int(lt.f64[LT_F64_LOCKED_L]))
    lt.u8[LT_U8_LOCKED_R] = np.uint8(int(lt.f64[LT_F64_LOCKED_R]))


@njit(nogil=True, cache=True)
def leg_tweaks_step_njit(lt: LegTweaksState, skel, trk: TrackerSoA, dt_s: float) -> None:
    """Full @njit LegTweaks step using deterministic dt_s (or step_dt_override when dt_s <= 0)."""
    eff_dt = dt_s if dt_s > 0.0 else (lt.f64[LT_F64_STEP_DT_OVERRIDE] if lt.f64[LT_F64_STEP_DT_OVERRIDE] > 0.0 else 0.0)
    if eff_dt > 0.0:
        dt_ns = int(eff_dt * 1_000_000_000.0)
        if dt_ns < 1:
            dt_ns = 1
        lt.i64[LT_I64_LAST_BUF_NS] += dt_ns
        buf_dt = float(dt_ns) * 1e-9
        posture_dt = eff_dt
        floor_dt = eff_dt
    else:
        posture_dt = 0.0
        floor_dt = 0.0
        buf_dt = 0.001
    _leg_tweaks_step_core_njit(lt, skel, trk, posture_dt, floor_dt, buf_dt)


@dataclass(slots=True)
class LegTweaksConfig:
    correction_strength: float = 0.3
    always_use_floorclip: bool = False


class LegTweaks:
    """Thin Python facade over LegTweaksState delegating hot ticks to @njit(nogil=True) kernels."""
    __slots__ = ("skeleton", "config", "state")

    def __init__(
        self,
        skeleton: Any,
        config: Optional[LegTweaksConfig] = None,
        *,
        state: Optional[LegTweaksState] = None,
    ) -> None:
        self.skeleton: Any = skeleton
        self.config: Optional[LegTweaksConfig] = config
        self.state: LegTweaksState = make_leg_tweaks_state() if state is None else state
        if self.config is not None:
            self.update_config()

    @property
    def buf_arrays(self) -> tuple[np.ndarray, ...]:
        st = self.state
        return (st.buf_pos, st.buf_cpos, st.buf_rot, st.buf_crot, st.vel, st.acc, st.f64[:54])

    @property
    def enabled(self) -> bool:
        return bool(self.state.u8[LT_U8_ENABLED] != 0)

    @enabled.setter
    def enabled(self, v: bool) -> None:
        self.state.u8[LT_U8_ENABLED] = np.uint8(1 if v else 0)

    @property
    def always_use_floorclip(self) -> bool:
        return bool(self.state.u8[LT_U8_ALWAYS_FLOORCLIP] != 0)

    @always_use_floorclip.setter
    def always_use_floorclip(self, v: bool) -> None:
        self.state.u8[LT_U8_ALWAYS_FLOORCLIP] = np.uint8(1 if v else 0)

    @property
    def floor_clip_enabled(self) -> bool:
        return bool(self.state.u8[LT_U8_FLOOR_CLIP] != 0)

    @floor_clip_enabled.setter
    def floor_clip_enabled(self, v: bool) -> None:
        self.state.u8[LT_U8_FLOOR_CLIP] = np.uint8(1 if v else 0)

    @property
    def skating_correction_enabled(self) -> bool:
        return bool(self.state.u8[LT_U8_SKATING_CORR] != 0)

    @skating_correction_enabled.setter
    def skating_correction_enabled(self, v: bool) -> None:
        self.state.u8[LT_U8_SKATING_CORR] = np.uint8(1 if v else 0)

    @property
    def toe_snap_enabled(self) -> bool:
        return bool(self.state.u8[LT_U8_TOE_SNAP] != 0)

    @toe_snap_enabled.setter
    def toe_snap_enabled(self, v: bool) -> None:
        self.state.u8[LT_U8_TOE_SNAP] = np.uint8(1 if v else 0)

    @property
    def foot_plant_enabled(self) -> bool:
        return bool(self.state.u8[LT_U8_FOOT_PLANT] != 0)

    @foot_plant_enabled.setter
    def foot_plant_enabled(self, v: bool) -> None:
        self.state.u8[LT_U8_FOOT_PLANT] = np.uint8(1 if v else 0)

    @property
    def localizer_mode(self) -> bool:
        return bool(self.state.u8[LT_U8_LOCALIZER_MODE] != 0)

    @localizer_mode.setter
    def localizer_mode(self, v: bool) -> None:
        self.state.u8[LT_U8_LOCALIZER_MODE] = np.uint8(1 if v else 0)

    @property
    def correction_strength(self) -> float:
        return float(self.state.f64[LT_F64_CORR_STRENGTH])

    @correction_strength.setter
    def correction_strength(self, v: float) -> None:
        self.state.f64[LT_F64_CORR_STRENGTH] = float(v)

    @property
    def step_dt_override_s(self) -> float:
        return float(self.state.f64[LT_F64_STEP_DT_OVERRIDE])

    @step_dt_override_s.setter
    def step_dt_override_s(self, v: float) -> None:
        self.state.f64[LT_F64_STEP_DT_OVERRIDE] = float(v)

    @property
    def floor_level(self) -> float:
        return float(self.state.f64[LT_F64_FLOOR_LEVEL])

    @property
    def standing_blend(self) -> float:
        return float(self.state.f64[LT_F64_STANDING_BLEND])

    @property
    def is_standing_active(self) -> bool:
        return bool(self.state.f64[LT_F64_STANDING_ACTIVE] > 0.5)

    @property
    def left_foot_locked(self) -> bool:
        return int(self.state.f64[LT_F64_LOCKED_L]) == LOCKED

    @property
    def right_foot_locked(self) -> bool:
        return int(self.state.f64[LT_F64_LOCKED_R]) == LOCKED

    def set_correction_strength(self, val: float) -> None:
        leg_tweaks_set_correction_strength_njit(self.state, float(val))

    def set_config(self, cfg: LegTweaksConfig) -> None:
        self.config = cfg
        self.update_config()

    def update_config(self) -> None:
        if self.config is None:
            return
        self.set_correction_strength(self.config.correction_strength)
        self.always_use_floorclip = bool(self.config.always_use_floorclip)
        t = getattr(self.skeleton, "toggles", None)
        if t is not None and len(t) >= 8:
            self.floor_clip_enabled = bool(t[4])
            self.skating_correction_enabled = bool(t[5])
            self.toe_snap_enabled = bool(t[6])
            self.foot_plant_enabled = bool(t[7])

    def reset_floor_level(self) -> None:
        leg_tweaks_reset_floor_njit(self.state)

    def reset_buffer(self) -> None:
        leg_tweaks_reset_buffer_njit(self.state)

    def set_floor_clip_enabled(self, v: bool) -> None:
        self.floor_clip_enabled = bool(v)
        leg_tweaks_clear_ring_njit(self.state)

    def set_skating_correction_enabled(self, v: bool) -> None:
        self.skating_correction_enabled = bool(v)
        leg_tweaks_clear_ring_njit(self.state)

    def set_step_dt_override(self, dt_s: float) -> None:
        self.state.f64[LT_F64_STEP_DT_OVERRIDE] = float(dt_s)

    def set_enabled(self, v: bool) -> None:
        self.enabled = bool(v)

    def live_flags_standing_bit(self) -> int:
        return (1 << LIVE_FLAGS_BIT_STANDING_ACTIVE) if self.is_standing_active else 0

    def set_localizer_mode(self, v: bool) -> None:
        leg_tweaks_set_localizer_mode_njit(self.state, bool(v))

    def _tick_dt(self, idx: int) -> float:
        ov = float(self.state.f64[LT_F64_STEP_DT_OVERRIDE])
        if ov > 0.0:
            return ov
        now = time.perf_counter_ns()
        last_ns = int(self.state.i64[idx])
        self.state.i64[idx] = now
        return 0.0 if last_ns == 0 else clamp((now - last_ns) * 1e-9, 0.001, 0.05)

    def tweak_legs(self) -> None:
        """Apply leg tweaks mutating ONLY the 5 computed lower-body trackers (NEVER any bone)."""
        s = self.skeleton
        skel_state = getattr(s, "state", None)
        trk = getattr(s, "trk_soa", None)
        if trk is None:
            trk = getattr(s, "trk", None)
        if trk is None:
            trk = getattr(s, "tracker_soa", None)
        if skel_state is None or trk is None:
            raise AttributeError("HumanSkeleton must expose .state (SkeletonState) and .trk_soa (TrackerSoA)")
        if ((not bool(skel_state.u8[_SKEL_U_HAS_KNEES])) and (not self.always_use_floorclip)) or (not self.enabled):
            return
        ik = getattr(s, "ik_heading_manager", None)
        ps = getattr(ik, "posture_state", None) if ik is not None else None
        if ps is not None and int(getattr(ps, "step_seq", 0)) > 0:
            hmd_off = bool(getattr(ik, "shark_master_enabled", True)) and bool(getattr(ps, "hmd_off_head", False))
        else:
            ah = getattr(ik, "auto_heading", None) if ik is not None else None
            hmd_off = bool(ah is not None and getattr(ah, "enabled", False) and ah.is_hmd_off_head_latest())
        self.state.u8[LT_U8_HMD_OFF_HEAD] = np.uint8(1 if hmd_off else 0)

        # Sync computed_trackers if they are not already zero-copy views over skel_state.comp_pos/comp_rot
        ct = s.computed_lower_trackers()
        need_sync = False
        for i in range(5):
            if ct[i] is not None:
                if not np.shares_memory(ct[i].pos, skel_state.comp_pos):
                    need_sync = True
                    break
        if need_sync:
            for i in range(5):
                if ct[i] is not None:
                    skel_state.comp_present[i] = np.uint8(1)
                    skel_state.comp_pos[i, :] = ct[i].pos
                    skel_state.comp_rot[i, :] = ct[i].rot
                else:
                    skel_state.comp_present[i] = np.uint8(0)

        ov = float(self.state.f64[LT_F64_STEP_DT_OVERRIDE])
        if ov > 0.0:
            leg_tweaks_step_njit(self.state, skel_state, trk, ov)
        else:
            p_dt = self._tick_dt(LT_I64_LAST_POSTURE_NS)
            f_dt = self._tick_dt(LT_I64_LAST_FLOOR_NS)
            now = time.perf_counter_ns()
            b_dt = (now - int(self.state.i64[LT_I64_LAST_BUF_NS])) * 1e-9
            self.state.i64[LT_I64_LAST_BUF_NS] = now
            _leg_tweaks_step_core_njit(self.state, skel_state, trk, p_dt, f_dt, b_dt)

        if need_sync:
            rot_updated = (self.foot_plant_enabled or self.toe_snap_enabled) and (self.state.f64[LT_F64_HAS_PREV] > 0.5)
            if rot_updated:
                if ct[3] is not None:
                    ct[3].rot[:] = skel_state.comp_rot[3]
                if ct[4] is not None:
                    ct[4].rot[:] = skel_state.comp_rot[4]
            for i in range(5):
                if ct[i] is not None:
                    ct[i].pos[:] = skel_state.comp_pos[i]

    tweakLegs = tweak_legs
    setConfig = set_config
    updateConfig = update_config
    resetFloorLevel = reset_floor_level
    resetBuffer = reset_buffer
    setFloorClipEnabled = set_floor_clip_enabled
    setSkatingCorrectionEnabled = set_skating_correction_enabled
    setLocalizerMode = set_localizer_mode
    setStepDtOverrideForTest = set_step_dt_override
    setEnabled = set_enabled
    isStandingActiveForTest = lambda self: self.is_standing_active
    getStandingBlendForTest = lambda self: self.standing_blend
    getFloorLevel = lambda self: self.floor_level


__all__ = [
    "BUF_LEN", "LIVE_FLAGS_BIT_STANDING_ACTIVE", "STATE_UNKNOWN", "LOCKED", "UNLOCKED", "FOOT_ACCEL", "ANKLE_ACCEL",
    "LT_F64_HEAD", "LT_F64_HAS_PREV", "LT_F64_RESET_BUF", "LT_F64_FLOOR_INITED", "LT_F64_FLOOR_LEVEL",
    "LT_F64_HIP_TO_FLOOR", "LT_F64_DISENG_OFFSET", "LT_F64_STANDING_BLEND", "LT_F64_PREV_STANDING_BLEND",
    "LT_F64_STANDING_ACTIVE", "LT_F64_LOCKED_L", "LT_F64_LOCKED_R", "LT_F64_LOCK_METRIC_L", "LT_F64_LOCK_METRIC_R",
    "LT_F64_PRESSURE_VALID", "LT_F64_FRAMES_LOCKED_L", "LT_F64_FRAMES_LOCKED_R",
    "LT_F64_FRAMES_UNLOCKED_L", "LT_F64_FRAMES_UNLOCKED_R", "LT_F64_TOE_W_L", "LT_F64_TOE_READY_L",
    "LT_F64_TOE_W_R", "LT_F64_TOE_READY_R", "LT_F64_INV_DT", "LT_F64_VEL_THRESH", "LT_F64_ACC_THRESH",
    "LT_F64_CORR_STRENGTH", "LT_F64_STEP_DT_OVERRIDE", "LT_F64_LEN",
    "LT_I64_HEAD", "LT_I64_COUNT", "LT_I64_LAST_POSTURE_NS", "LT_I64_LAST_FLOOR_NS",
    "LT_I64_LAST_BUF_NS", "LT_I64_LAST_NOW_NS", "LT_I64_LEN",
    "LT_U8_ENABLED", "LT_U8_ALWAYS_FLOORCLIP", "LT_U8_FLOOR_CLIP", "LT_U8_SKATING_CORR",
    "LT_U8_TOE_SNAP", "LT_U8_FOOT_PLANT", "LT_U8_LOCALIZER_MODE", "LT_U8_STANDING_ACTIVE",
    "LT_U8_LOCKED_L", "LT_U8_LOCKED_R", "LT_U8_HMD_OFF_HEAD", "LT_U8_HAS_PREV", "LT_U8_LEN",
    "LegTweaks", "LegTweaksConfig", "LegTweaksState",
    "leg_tweaks_clear_ring_njit", "leg_tweaks_pre_update", "leg_tweaks_reset_buffer_njit",
    "leg_tweaks_reset_floor_njit", "leg_tweaks_set_correction_strength_njit",
    "leg_tweaks_set_localizer_mode_njit", "leg_tweaks_solve_lower_body",
    "leg_tweaks_step_njit", "leg_tweaks_tweak_legs",
    "make_leg_tweaks_state",
]
