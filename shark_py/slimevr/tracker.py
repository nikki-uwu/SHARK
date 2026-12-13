# Flat SoA TrackerSoA, O_24 table, and @njit(nogil=True) kernels (SlimeVR @ 0b6adc1a4).

from __future__ import annotations

import math
from enum import IntEnum
from typing import Iterable, NamedTuple, Optional

import numpy as np
from numba import njit

from shark_py.slimevr.bone import _FINGER_PART_NAMES
from shark_py.slimevr.math_quat import (
    EulerOrder, _proj_y_unit_s, mat3_to_euler_s, q_from_euler_s, qinv_s, qmul_s, qnorm_s,
    qrot_s, qrot_y_s, qto_mat3_s, qtwin_nearest_s,
)

_EULER_YZX: int = int(EulerOrder.YZX)
_HALF_PI, _PI = 0.5 * math.pi, math.pi
_DEFAULT_IMU_YAW_RATE_RAD_S: float = 0.20 * math.pi / 180.0
TIMEOUT_MS, DISCONNECT_MS = 2_000, 5_000

SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_UA, SLOT_R_UA = range(9)
SLOT_HEAD, SLOT_L_HAND, SLOT_R_HAND = 9, 10, 11
N_SLOTS: int = 12
IMU_SLOTS: dict[str, int] = {"HIP": 0, "WAIST": 1, "CHEST": 2, "L_TH": 3, "R_TH": 4, "L_SH": 5, "R_SH": 6, "L_UA": 7, "R_UA": 8}
NUM_IMUS, NUM_EDGES, EDGE_HIP_CHEST_DIRECT, TOTAL_EDGE_SLOTS, SPINE_OUT_DIM = 9, 8, 8, 9, 12

# Slot -> TrackerPosition int mapping (0..8 IMUs, 9=HEAD, 10=L_HAND, 11=R_HAND)
SLOT_TO_TPOS: tuple[int, ...] = (6, 5, 4, 7, 8, 9, 10, 15, 16, 1, 17, 18)
SLOT_TO_TPOS_ARR: np.ndarray = np.array(SLOT_TO_TPOS, dtype=np.int32)
TPOS_TO_SLOT: dict[int, int] = {tp: s for s, tp in enumerate(SLOT_TO_TPOS)}
TPOS_TO_SLOT_ARR: np.ndarray = np.full(51, -1, dtype=np.int32)
for _s_i, _tp_i in enumerate(SLOT_TO_TPOS):
    TPOS_TO_SLOT_ARR[_tp_i] = _s_i

# TrackerSoA uint8 bitmask constants
F_SEND: int = 1 << 0
F_ROT: int = 1 << 1
F_POS: int = 1 << 2
F_ACC: int = 1 << 3
F_IMU: int = 1 << 4
F_EXT6: int = 1 << 5
F_NEED_RST: int = 1 << 6
F_POL_OK: int = 1 << 7

F2_COMPUTED: int = 1 << 0
F2_INTERNAL: int = 1 << 1
F2_HMD: int = 1 << 2
F2_ALLOW_RST: int = 1 << 3
F2_ALLOW_MNT: int = 1 << 4
F2_ALLOW_VEL: int = 1 << 5
F2_NEED_MNT: int = 1 << 6
F2_LEFT_IS_ID: int = 1 << 7

F3_RST_HMD_PITCH: int = 1 << 0
F3_USES_TIMEOUT: int = 1 << 1
F3_USES_SLEEP: int = 1 << 2
F3_HAS_RST_APPLIED: int = 1 << 3
F3_MAG_ENABLED: int = 1 << 4
F3_PRESENT: int = 1 << 5
F3_POL_CONFIRMED_QUAR: int = 1 << 6

# Proper octahedral rotation group O_24 (IkDefaults.kt L56-123)
O24_COUNT: int = 24
O24_PERM: np.ndarray = np.array([
    [0,1,2],[1,0,2],[0,1,2],[1,0,2],[0,1,2],[0,1,2],[1,2,0],[1,2,0],[1,2,0],[1,2,0],[2,0,1],[2,0,1],
    [2,0,1],[2,0,1],[1,0,2],[1,0,2],[0,2,1],[0,2,1],[0,2,1],[0,2,1],[2,1,0],[2,1,0],[2,1,0],[2,1,0],
], dtype=np.int8)
O24_SIGN: np.ndarray = np.array([
    [1,1,1],[-1,1,1],[-1,-1,1],[1,-1,1],[1,-1,-1],[-1,1,-1],[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1],[1,1,1],[1,-1,-1],
    [-1,1,-1],[-1,-1,1],[1,1,-1],[-1,-1,-1],[1,-1,1],[1,1,-1],[-1,1,1],[-1,-1,-1],[1,1,-1],[-1,1,1],[1,-1,1],[-1,-1,-1],
], dtype=np.int8)

ALL_BODY_PARTS_BUT_FINGERS: tuple[int, ...] = (1, 2, 22, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17, 18, 19, 20, 21, 10, 11)
ALL_BODY_PARTS_BUT_FINGERS_AND_FEET: tuple[int, ...] = (1, 2, 22, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17, 18, 19, 20, 21)
FEET_BODY_PARTS: tuple[int, ...] = (10, 11)

_MOUNT_FRONT, _MOUNT_FRONT_LEFT, _MOUNT_LEFT = (0.0, 0.0, 1.0, 0.0), (0.383, 0.0, 0.924, 0.0), (0.707, 0.0, 0.707, 0.0)
_MOUNT_FRONT_RIGHT, _MOUNT_RIGHT = (0.383, 0.0, -0.924, 0.0), (0.707, 0.0, -0.707, 0.0)

ArmsResetModes = IntEnum("ArmsResetModes", ["BACK", "FORWARD", "TPOSE_UP", "TPOSE_DOWN"], start=0)
TrackerDataType = IntEnum("TrackerDataType", ["ROTATION", "FLEX_RESISTANCE", "FLEX_ANGLE"], start=0)


class _TrackerStatusBase(IntEnum):
    @property
    def send_data(self) -> bool: return self == 1 or self == 2
    @property
    def reset(self) -> bool: return self == 0 or self == 3


TrackerStatus = _TrackerStatusBase("TrackerStatus", ["DISCONNECTED", "OK", "BUSY", "ERROR", "OCCLUDED", "TIMED_OUT"], start=0)

TRACKER_POS_BODY_PART: np.ndarray = np.array(
    [0, 1, 2, 22, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 20, 21, *range(25, 55)], dtype=np.int8
)


class _TrackerPositionBase(IntEnum):
    @property
    def body_part(self) -> int: return int(TRACKER_POS_BODY_PART[self])
    def is_thigh(self) -> bool: return self == 7 or self == 8
    def is_left_arm(self) -> bool: return self in (13, 15, 17, 19)
    def is_right_arm(self) -> bool: return self in (14, 16, 18, 20)
    def is_left_lower_arm(self) -> bool: return self == 13 or self == 17
    def is_right_lower_arm(self) -> bool: return self == 14 or self == 18
    def is_foot(self) -> bool: return self == 11 or self == 12
    def is_left_finger(self) -> bool: return 21 <= self <= 35
    def is_right_finger(self) -> bool: return 36 <= self <= 50
    def default_mounting(self) -> tuple[float, float, float, float]:
        if self in (13, 17) or (24 <= self <= 35): return _MOUNT_LEFT
        if self in (14, 18) or (39 <= self <= 50): return _MOUNT_RIGHT
        if self in (15, 9): return _MOUNT_FRONT_LEFT
        return _MOUNT_FRONT_RIGHT if self in (16, 10) else _MOUNT_FRONT


_TP_NAMES = (
    "NONE", "HEAD", "NECK", "UPPER_CHEST", "CHEST", "WAIST", "HIP",
    "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG",
    "LEFT_FOOT", "RIGHT_FOOT", "LEFT_LOWER_ARM", "RIGHT_LOWER_ARM",
    "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM", "LEFT_HAND", "RIGHT_HAND", "LEFT_SHOULDER", "RIGHT_SHOULDER",
    *(f"LEFT_{n}" for n in _FINGER_PART_NAMES), *(f"RIGHT_{n}" for n in _FINGER_PART_NAMES),
)
TrackerPosition = _TrackerPositionBase(
    "TrackerPosition", {**{n: i for i, n in enumerate(_TP_NAMES)}, "LEFT_CONTROLLER": 17, "RIGHT_CONTROLLER": 18}
)

_STATUS_ENUM: tuple[TrackerStatus, ...] = tuple(TrackerStatus)
_TPOS_ENUM: tuple[TrackerPosition, ...] = tuple(TrackerPosition)
_ARMS_ENUM: tuple[ArmsResetModes, ...] = tuple(ArmsResetModes)
_DTYPE_ENUM: tuple[TrackerDataType, ...] = tuple(TrackerDataType)


class TrackerSoA(NamedTuple):
    """Numba-native flat SoA for 12 tracker slots (0..8 IMUs, 9=HEAD, 10=L_HAND, 11=R_HAND) + 9 raw body slots."""
    rot: np.ndarray              # (N, 4) float64
    phys_rot: np.ndarray         # (N, 4) float64
    raw_rot: np.ndarray          # (N, 4) float64
    left_fix: np.ndarray         # (N, 4) float64
    mount_fix: np.ndarray        # (N, 4) float64
    yaw_fix: np.ndarray          # (N, 4) float64
    gyro_fix: np.ndarray         # (N, 4) float64
    tpose_fix: np.ndarray        # (N, 4) float64
    constraint_fix: np.ndarray   # (N, 4) float64
    world_fix: np.ndarray        # (N, 4) float64
    attach_fix: np.ndarray       # (N, 4) float64
    mount_ori: np.ndarray        # (N, 4) float64
    last_reset_rot: np.ndarray   # (N, 4) float64
    nm_fixes: np.ndarray         # (N, 3, 4) float64
    phys_raw_cache: np.ndarray   # (N, 4) float64
    acc: np.ndarray              # (N, 3) float64
    pos: np.ndarray              # (N, 3) float64
    vel: np.ndarray              # (N, 3) float64
    vel_prev_pos: np.ndarray     # (N, 3) float64
    age_ms: np.ndarray           # (N,) float64
    nom_dt_ms: np.ndarray        # (N,) float64
    sa_yaw_rad: np.ndarray       # (N,) float64
    yaw_reset_offset_rad: np.ndarray  # (N,) float64 calibrated anatomical resting yaw offset (upper arms)
    imu_yaw_rate_rad_s: np.ndarray  # (N,) float64
    last_ns: np.ndarray          # (N,) int64
    rc: np.ndarray               # (N,) int64
    prev_nom_ns: np.ndarray      # (N,) int64
    last_upd_ms: np.ndarray      # (N,) int64
    sleep_ms: np.ndarray         # (N,) int64
    vel_prev_ns: np.ndarray      # (N,) int64
    fix_gen: np.ndarray          # (N,) int64
    phys_fix_gen: np.ndarray     # (N,) int64
    tpos: np.ndarray             # (N,) int32
    tid: np.ndarray              # (N,) int32
    pol_op: np.ndarray           # (N,) int8
    arms_mode: np.ndarray        # (N,) int8
    data_type: np.ndarray        # (N,) int8
    status: np.ndarray           # (N,) uint8
    sa_hide: np.ndarray          # (N,) uint8
    flags: np.ndarray            # (N,) uint8
    flags2: np.ndarray           # (N,) uint8
    flags3: np.ndarray           # (N,) uint8
    raw_body_rot: np.ndarray     # (9, 4) float64
    raw_body_acc: np.ndarray     # (9, 3) float64
    raw_body_last_ns: np.ndarray # (9,) int64
    raw_body_flags: np.ndarray   # (9,) uint8


def _id_q(n: int) -> np.ndarray:
    a = np.zeros((n, 4), dtype=np.float64)
    a[:, 0] = 1.0
    return a


def make_tracker_soa(n_slots: int = N_SLOTS) -> TrackerSoA:
    """Allocate a clean C-contiguous TrackerSoA (n_slots >= 1; 0..8 IMUs, 9=HEAD, 10=L_HAND, 11=R_HAND, 12.. extra)."""
    n = int(n_slots)
    mount_ori = np.zeros((n, 4), dtype=np.float64)
    mount_ori[:, 2] = 1.0
    nm = np.zeros((n, 3, 4), dtype=np.float64)
    nm[:, :, 0] = 1.0
    tpos = np.zeros(n, dtype=np.int32)
    if n >= N_SLOTS:
        tpos[:N_SLOTS] = SLOT_TO_TPOS_ARR
    return TrackerSoA(
        rot=_id_q(n),
        phys_rot=_id_q(n),
        raw_rot=_id_q(n),
        left_fix=_id_q(n),
        mount_fix=_id_q(n),
        yaw_fix=_id_q(n),
        gyro_fix=_id_q(n),
        tpose_fix=_id_q(n),
        constraint_fix=_id_q(n),
        world_fix=_id_q(n),
        attach_fix=_id_q(n),
        mount_ori=mount_ori,
        last_reset_rot=_id_q(n),
        nm_fixes=nm,
        phys_raw_cache=_id_q(n),
        acc=np.zeros((n, 3), dtype=np.float64),
        pos=np.zeros((n, 3), dtype=np.float64),
        vel=np.zeros((n, 3), dtype=np.float64),
        vel_prev_pos=np.zeros((n, 3), dtype=np.float64),
        age_ms=np.zeros(n, dtype=np.float64),
        nom_dt_ms=np.zeros(n, dtype=np.float64),
        sa_yaw_rad=np.zeros(n, dtype=np.float64),
        yaw_reset_offset_rad=np.zeros(n, dtype=np.float64),
        imu_yaw_rate_rad_s=np.full(n, _DEFAULT_IMU_YAW_RATE_RAD_S, dtype=np.float64),
        last_ns=np.zeros(n, dtype=np.int64),
        rc=np.zeros(n, dtype=np.int64),
        prev_nom_ns=np.zeros(n, dtype=np.int64),
        last_upd_ms=np.zeros(n, dtype=np.int64),
        sleep_ms=np.full(n, 1 << 62, dtype=np.int64),
        vel_prev_ns=np.full(n, -1, dtype=np.int64),
        fix_gen=np.zeros(n, dtype=np.int64),
        phys_fix_gen=np.full(n, -1, dtype=np.int64),
        tpos=tpos,
        tid=np.zeros(n, dtype=np.int32),
        pol_op=np.zeros(n, dtype=np.int8),
        arms_mode=np.zeros(n, dtype=np.int8),
        data_type=np.zeros(n, dtype=np.int8),
        status=np.zeros(n, dtype=np.uint8),
        sa_hide=np.zeros(n, dtype=np.uint8),
        flags=np.full(n, F_POL_OK, dtype=np.uint8),
        flags2=np.full(n, F2_LEFT_IS_ID, dtype=np.uint8),
        flags3=np.zeros(n, dtype=np.uint8),
        raw_body_rot=_id_q(NUM_IMUS),
        raw_body_acc=np.zeros((NUM_IMUS, 3), dtype=np.float64),
        raw_body_last_ns=np.zeros(NUM_IMUS, dtype=np.int64),
        raw_body_flags=np.zeros(NUM_IMUS, dtype=np.uint8),
    )


def _copy_soa_slot(src: TrackerSoA, s0: int, dst: TrackerSoA, s1: int) -> None:
    dst.rot[s1] = src.rot[s0]
    dst.phys_rot[s1] = src.phys_rot[s0]
    dst.raw_rot[s1] = src.raw_rot[s0]
    dst.left_fix[s1] = src.left_fix[s0]
    dst.mount_fix[s1] = src.mount_fix[s0]
    dst.yaw_fix[s1] = src.yaw_fix[s0]
    dst.gyro_fix[s1] = src.gyro_fix[s0]
    dst.tpose_fix[s1] = src.tpose_fix[s0]
    dst.constraint_fix[s1] = src.constraint_fix[s0]
    dst.world_fix[s1] = src.world_fix[s0]
    dst.attach_fix[s1] = src.attach_fix[s0]
    dst.mount_ori[s1] = src.mount_ori[s0]
    dst.last_reset_rot[s1] = src.last_reset_rot[s0]
    dst.nm_fixes[s1] = src.nm_fixes[s0]
    dst.phys_raw_cache[s1] = src.phys_raw_cache[s0]
    dst.acc[s1] = src.acc[s0]
    dst.pos[s1] = src.pos[s0]
    dst.vel[s1] = src.vel[s0]
    dst.vel_prev_pos[s1] = src.vel_prev_pos[s0]
    dst.age_ms[s1] = src.age_ms[s0]
    dst.nom_dt_ms[s1] = src.nom_dt_ms[s0]
    dst.sa_yaw_rad[s1] = src.sa_yaw_rad[s0]
    dst.yaw_reset_offset_rad[s1] = src.yaw_reset_offset_rad[s0]
    dst.imu_yaw_rate_rad_s[s1] = src.imu_yaw_rate_rad_s[s0]
    dst.last_ns[s1] = src.last_ns[s0]
    dst.rc[s1] = src.rc[s0]
    dst.prev_nom_ns[s1] = src.prev_nom_ns[s0]
    dst.last_upd_ms[s1] = src.last_upd_ms[s0]
    dst.sleep_ms[s1] = src.sleep_ms[s0]
    dst.vel_prev_ns[s1] = src.vel_prev_ns[s0]
    dst.fix_gen[s1] = src.fix_gen[s0]
    dst.phys_fix_gen[s1] = src.phys_fix_gen[s0]
    dst.tpos[s1] = src.tpos[s0]
    dst.tid[s1] = src.tid[s0]
    dst.pol_op[s1] = src.pol_op[s0]
    dst.arms_mode[s1] = src.arms_mode[s0]
    dst.data_type[s1] = src.data_type[s0]
    dst.status[s1] = src.status[s0]
    dst.sa_hide[s1] = src.sa_hide[s0]
    dst.flags[s1] = src.flags[s0]
    dst.flags2[s1] = src.flags2[s0]
    dst.flags3[s1] = src.flags3[s0]


@njit(nogil=True, cache=True)
def apply_o24_vec3(op, vx, vy, vz):
    if op <= 0 or op >= 24: return vx, vy, vz
    p0, p1, p2 = O24_PERM[op, 0], O24_PERM[op, 1], O24_PERM[op, 2]
    s0, s1, s2 = float(O24_SIGN[op, 0]), float(O24_SIGN[op, 1]), float(O24_SIGN[op, 2])
    c0 = vx if p0 == 0 else (vy if p0 == 1 else vz)
    c1 = vx if p1 == 0 else (vy if p1 == 1 else vz)
    c2 = vx if p2 == 0 else (vy if p2 == 1 else vz)
    return c0 * s0, c1 * s1, c2 * s2


@njit(nogil=True, cache=True)
def _yaw_quat_yzx_s(rw, rx, ry, rz):
    m9 = np.empty(9, dtype=np.float64)
    qto_mat3_s(rw, rx, ry, rz, m9, 0)
    _, ey, _ = mat3_to_euler_s(_EULER_YZX, m9, 0)
    yw, yx, yy, yz = qrot_y_s(ey)
    return qtwin_nearest_s(yw, yx, yy, yz, rw, rx, ry, rz)


@njit(nogil=True, cache=True)
def _update_left_fix_slot_njit(trk: TrackerSoA, slot: int) -> None:
    imw, imx, imy, imz = qinv_s(
        trk.mount_fix[slot, 0], trk.mount_fix[slot, 1], trk.mount_fix[slot, 2], trk.mount_fix[slot, 3]
    )
    w, x, y, z = qmul_s(
        trk.constraint_fix[slot, 0], trk.constraint_fix[slot, 1], trk.constraint_fix[slot, 2], trk.constraint_fix[slot, 3],
        trk.yaw_fix[slot, 0], trk.yaw_fix[slot, 1], trk.yaw_fix[slot, 2], trk.yaw_fix[slot, 3],
    )
    w, x, y, z = qmul_s(w, x, y, z, imw, imx, imy, imz)
    w, x, y, z = qmul_s(
        w, x, y, z,
        trk.gyro_fix[slot, 0], trk.gyro_fix[slot, 1], trk.gyro_fix[slot, 2], trk.gyro_fix[slot, 3],
    )
    trk.left_fix[slot, 0], trk.left_fix[slot, 1], trk.left_fix[slot, 2], trk.left_fix[slot, 3] = w, x, y, z
    trk.world_fix[slot, 0], trk.world_fix[slot, 1], trk.world_fix[slot, 2], trk.world_fix[slot, 3] = w, x, y, z
    f2 = int(trk.flags2[slot])
    if w == 1.0 and x == 0.0 and y == 0.0 and z == 0.0:
        trk.flags2[slot] = np.uint8(f2 | F2_LEFT_IS_ID)
    else:
        trk.flags2[slot] = np.uint8(f2 & (0xFF ^ F2_LEFT_IS_ID))
    trk.fix_gen[slot] += 1


@njit(nogil=True, cache=True)
def tracker_sync_left_fix_njit(trk: TrackerSoA, slot: int) -> None:
    _update_left_fix_slot_njit(trk, slot)


@njit(nogil=True, cache=True)
def _adjust_rot_core_s(trk: TrackerSoA, slot: int, sa_yaw_rad: float):
    rw, rx, ry, rz = trk.raw_rot[slot, 0], trk.raw_rot[slot, 1], trk.raw_rot[slot, 2], trk.raw_rot[slot, 3]
    f2 = int(trk.flags2[slot])
    allow_rst = (f2 & F2_ALLOW_RST) != 0
    is_comp_int = ((f2 & F2_COMPUTED) != 0) and ((f2 & F2_INTERNAL) != 0)
    if allow_rst and (not is_comp_int) and trk.data_type[slot] == 0:
        if sa_yaw_rad != 0.0:
            sw, sx, sy, sz = qrot_y_s(sa_yaw_rad)
            rw, rx, ry, rz = qmul_s(sw, sx, sy, sz, rw, rx, ry, rz)
        if not (((f2 & F2_HMD) != 0) and trk.tpos[slot] == 1):
            rw, rx, ry, rz = qmul_s(
                rw, rx, ry, rz,
                trk.mount_ori[slot, 0], trk.mount_ori[slot, 1], trk.mount_ori[slot, 2], trk.mount_ori[slot, 3],
            )
        rw, rx, ry, rz = qmul_s(
            trk.gyro_fix[slot, 0], trk.gyro_fix[slot, 1], trk.gyro_fix[slot, 2], trk.gyro_fix[slot, 3],
            rw, rx, ry, rz,
        )
        rw, rx, ry, rz = qmul_s(
            rw, rx, ry, rz,
            trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3],
        )
        mfw, mfx, mfy, mfz = trk.mount_fix[slot, 0], trk.mount_fix[slot, 1], trk.mount_fix[slot, 2], trk.mount_fix[slot, 3]
        imw, imx, imy, imz = qinv_s(mfw, mfx, mfy, mfz)
        tw, tx, ty, tz = qmul_s(rw, rx, ry, rz, mfw, mfx, mfy, mfz)
        rw, rx, ry, rz = qmul_s(imw, imx, imy, imz, tw, tx, ty, tz)
        rw, rx, ry, rz = qmul_s(
            rw, rx, ry, rz,
            trk.tpose_fix[slot, 0], trk.tpose_fix[slot, 1], trk.tpose_fix[slot, 2], trk.tpose_fix[slot, 3],
        )
        rw, rx, ry, rz = qmul_s(
            trk.yaw_fix[slot, 0], trk.yaw_fix[slot, 1], trk.yaw_fix[slot, 2], trk.yaw_fix[slot, 3],
            rw, rx, ry, rz,
        )
        rw, rx, ry, rz = qmul_s(
            trk.constraint_fix[slot, 0], trk.constraint_fix[slot, 1], trk.constraint_fix[slot, 2], trk.constraint_fix[slot, 3],
            rw, rx, ry, rz,
        )
    elif sa_yaw_rad != 0.0:
        sw, sx, sy, sz = qrot_y_s(sa_yaw_rad)
        rw, rx, ry, rz = qmul_s(sw, sx, sy, sz, rw, rx, ry, rz)
    return rw, rx, ry, rz


@njit(nogil=True, cache=True)
def _pre_yaw_rot_slot_s(trk: TrackerSoA, slot: int, mw: float, mx: float, my: float, mz: float):
    rw, rx, ry, rz = qmul_s(
        trk.gyro_fix[slot, 0], trk.gyro_fix[slot, 1], trk.gyro_fix[slot, 2], trk.gyro_fix[slot, 3],
        mw, mx, my, mz,
    )
    rw, rx, ry, rz = qmul_s(
        rw, rx, ry, rz,
        trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3],
    )
    mfw, mfx, mfy, mfz = trk.mount_fix[slot, 0], trk.mount_fix[slot, 1], trk.mount_fix[slot, 2], trk.mount_fix[slot, 3]
    imw, imx, imy, imz = qinv_s(mfw, mfx, mfy, mfz)
    tw, tx, ty, tz = qmul_s(rw, rx, ry, rz, mfw, mfx, mfy, mfz)
    return qmul_s(imw, imx, imy, imz, tw, tx, ty, tz)


@njit(nogil=True, cache=True)
def _fix_yaw_from_pre_yaw_s(rw: float, rx: float, ry: float, rz: float, ref_w: float, ref_x: float, ref_y: float, ref_z: float):
    yw, yx, yy, yz = _yaw_quat_yzx_s(rw, rx, ry, rz)
    iyw, iyx, iyy, iyz = qinv_s(yw, yx, yy, yz)
    pw, px, py, pz = _proj_y_unit_s(ref_w, ref_x, ref_y, ref_z)
    return qmul_s(iyw, iyx, iyy, iyz, pw, px, py, pz)


@njit(nogil=True, cache=True)
def _fix_yaw_slot_s(trk: TrackerSoA, slot: int, mw: float, mx: float, my: float, mz: float, ref_w: float, ref_x: float, ref_y: float, ref_z: float):
    rw, rx, ry, rz = _pre_yaw_rot_slot_s(trk, slot, mw, mx, my, mz)
    return _fix_yaw_from_pre_yaw_s(rw, rx, ry, rz, ref_w, ref_x, ref_y, ref_z)


@njit(nogil=True, cache=True)
def _set_nm_fixes_slot_njit(trk: TrackerSoA, slot: int, sw: float, sx: float, sy: float, sz: float) -> None:
    yw, yx, yy, yz = _yaw_quat_yzx_s(sw, sx, sy, sz)
    n0w, n0x, n0y, n0z = qinv_s(yw, yx, yy, yz)
    trk.nm_fixes[slot, 0, 0], trk.nm_fixes[slot, 0, 1], trk.nm_fixes[slot, 0, 2], trk.nm_fixes[slot, 0, 3] = n0w, n0x, n0y, n0z
    tw, tx, ty, tz = qmul_s(n0w, n0x, n0y, n0z, sw, sx, sy, sz)
    trk.nm_fixes[slot, 1, 0], trk.nm_fixes[slot, 1, 1], trk.nm_fixes[slot, 1, 2], trk.nm_fixes[slot, 1, 3] = qinv_s(tw, tx, ty, tz)
    trk.nm_fixes[slot, 2, 0], trk.nm_fixes[slot, 2, 1], trk.nm_fixes[slot, 2, 2], trk.nm_fixes[slot, 2, 3] = 1.0, 0.0, 0.0, 0.0


@njit(nogil=True, cache=True)
def tracker_get_adjusted_rot_s_njit(trk: TrackerSoA, slot: int):
    sa_yaw = 0.0 if trk.sa_hide[slot] != 0 else trk.sa_yaw_rad[slot]
    w, x, y, z = _adjust_rot_core_s(trk, slot, sa_yaw)
    trk.rot[slot, 0], trk.rot[slot, 1], trk.rot[slot, 2], trk.rot[slot, 3] = w, x, y, z
    return w, x, y, z


@njit(nogil=True, cache=True)
def tracker_get_adjusted_rot_njit(trk: TrackerSoA, slot: int, out4: np.ndarray) -> None:
    w, x, y, z = tracker_get_adjusted_rot_s_njit(trk, slot)
    out4[0], out4[1], out4[2], out4[3] = w, x, y, z


@njit(nogil=True, cache=True)
def tracker_get_phys_rot_s_njit(trk: TrackerSoA, slot: int):
    f2 = int(trk.flags2[slot])
    allow_rst = (f2 & F2_ALLOW_RST) != 0
    is_comp_int = ((f2 & F2_COMPUTED) != 0) and ((f2 & F2_INTERNAL) != 0)
    rw, rx, ry, rz = trk.raw_rot[slot, 0], trk.raw_rot[slot, 1], trk.raw_rot[slot, 2], trk.raw_rot[slot, 3]
    if (not allow_rst) or is_comp_int or trk.data_type[slot] != 0:
        trk.phys_rot[slot, 0], trk.phys_rot[slot, 1], trk.phys_rot[slot, 2], trk.phys_rot[slot, 3] = rw, rx, ry, rz
        return rw, rx, ry, rz
    if (
        trk.phys_fix_gen[slot] != trk.fix_gen[slot]
        or rw != trk.phys_raw_cache[slot, 0]
        or rx != trk.phys_raw_cache[slot, 1]
        or ry != trk.phys_raw_cache[slot, 2]
        or rz != trk.phys_raw_cache[slot, 3]
    ):
        w, x, y, z = _adjust_rot_core_s(trk, slot, 0.0)
        trk.phys_rot[slot, 0], trk.phys_rot[slot, 1], trk.phys_rot[slot, 2], trk.phys_rot[slot, 3] = w, x, y, z
        trk.phys_raw_cache[slot, 0], trk.phys_raw_cache[slot, 1], trk.phys_raw_cache[slot, 2], trk.phys_raw_cache[slot, 3] = rw, rx, ry, rz
        trk.phys_fix_gen[slot] = trk.fix_gen[slot]
        return w, x, y, z
    return trk.phys_rot[slot, 0], trk.phys_rot[slot, 1], trk.phys_rot[slot, 2], trk.phys_rot[slot, 3]


@njit(nogil=True, cache=True)
def tracker_get_phys_rot_njit(trk: TrackerSoA, slot: int, out4: np.ndarray) -> None:
    w, x, y, z = tracker_get_phys_rot_s_njit(trk, slot)
    out4[0], out4[1], out4[2], out4[3] = w, x, y, z


@njit(nogil=True, cache=True)
def tracker_get_right_mount_rot_s_njit(trk: TrackerSoA, slot: int):
    """Full right-side sensor-to-bone frame R_right matching _adjust_rot_core_s:
    R_right = mountingOrientation * attachmentFix * mountRotFix * tposeDownFix (omits mount_ori for HMD).
    Eliminates gyroFix room-turn leak because q_phys = L_world * q_raw * R_right.
    """
    f2 = int(trk.flags2[slot])
    allow_rst = (f2 & F2_ALLOW_RST) != 0
    is_comp_int = ((f2 & F2_COMPUTED) != 0) and ((f2 & F2_INTERNAL) != 0)
    if (not allow_rst) or is_comp_int or trk.data_type[slot] != 0:
        return 1.0, 0.0, 0.0, 0.0
    if not (((f2 & F2_HMD) != 0) and trk.tpos[slot] == 1):
        w, x, y, z = qmul_s(
            trk.mount_ori[slot, 0], trk.mount_ori[slot, 1], trk.mount_ori[slot, 2], trk.mount_ori[slot, 3],
            trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3],
        )
    else:
        w, x, y, z = (
            trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3],
        )
    w, x, y, z = qmul_s(
        w, x, y, z,
        trk.mount_fix[slot, 0], trk.mount_fix[slot, 1], trk.mount_fix[slot, 2], trk.mount_fix[slot, 3],
    )
    w, x, y, z = qmul_s(
        w, x, y, z,
        trk.tpose_fix[slot, 0], trk.tpose_fix[slot, 1], trk.tpose_fix[slot, 2], trk.tpose_fix[slot, 3],
    )
    return qnorm_s(w, x, y, z)


@njit(nogil=True, cache=True)
def tracker_get_right_mount_rot_njit(trk: TrackerSoA, slot: int, out4: np.ndarray) -> None:
    w, x, y, z = tracker_get_right_mount_rot_s_njit(trk, slot)
    out4[0], out4[1], out4[2], out4[3] = w, x, y, z


@njit(nogil=True, cache=True)
def tracker_get_ref_accel_njit(trk: TrackerSoA, slot: int, out3: np.ndarray, apply_pol: bool = True) -> None:
    ax, ay, az = trk.acc[slot, 0], trk.acc[slot, 1], trk.acc[slot, 2]
    if (int(trk.flags2[slot]) & F2_ALLOW_RST) == 0:
        out3[0], out3[1], out3[2] = ax, ay, az
        return
    if ax == 0.0 and ay == 0.0 and az == 0.0:
        out3[0], out3[1], out3[2] = 0.0, 0.0, 0.0
        return
    op = int(trk.pol_op[slot])
    if apply_pol and op != 0:
        ax, ay, az = apply_o24_vec3(op, ax, ay, az)
    out3[0], out3[1], out3[2] = qrot_s(
        trk.raw_rot[slot, 0], trk.raw_rot[slot, 1], trk.raw_rot[slot, 2], trk.raw_rot[slot, 3],
        ax, ay, az,
    )


@njit(nogil=True, cache=True)
def tracker_get_world_accel_njit(trk: TrackerSoA, slot: int, out3: np.ndarray) -> None:
    tracker_get_ref_accel_njit(trk, slot, out3, True)
    if ((int(trk.flags2[slot]) & F2_LEFT_IS_ID) == 0) and not (out3[0] == 0.0 and out3[1] == 0.0 and out3[2] == 0.0):
        out3[0], out3[1], out3[2] = qrot_s(
            trk.world_fix[slot, 0], trk.world_fix[slot, 1], trk.world_fix[slot, 2], trk.world_fix[slot, 3],
            out3[0], out3[1], out3[2],
        )


@njit(nogil=True, cache=True)
def tracker_is_phys_imu_njit(trk: TrackerSoA, slot: int) -> bool:
    f1 = int(trk.flags[slot])
    f2 = int(trk.flags2[slot])
    return (
        ((f2 & F2_ALLOW_RST) != 0)
        and ((f1 & F_SEND) != 0)
        and ((f2 & F2_INTERNAL) == 0)
        and ((f2 & F2_HMD) == 0)
        and ((f2 & F2_COMPUTED) == 0)
        and ((f1 & F_POS) == 0)
        and ((f1 & F_ROT) != 0)
        and trk.data_type[slot] == 0
    )


@njit(nogil=True, cache=True)
def tracker_apply_playspace_yaw_njit(trk: TrackerSoA, slot: int, dyaw_rad: float) -> None:
    if (not math.isfinite(dyaw_rad)) or abs(dyaw_rad) < 1e-6 or trk.data_type[slot] != 0:
        return
    sw, sx, sy, sz = qrot_y_s(dyaw_rad)
    yw, yx, yy, yz = qmul_s(
        sw, sx, sy, sz,
        trk.yaw_fix[slot, 0], trk.yaw_fix[slot, 1], trk.yaw_fix[slot, 2], trk.yaw_fix[slot, 3],
    )
    nw, nx, ny, nz = qnorm_s(yw, yx, yy, yz)
    trk.yaw_fix[slot, 0], trk.yaw_fix[slot, 1], trk.yaw_fix[slot, 2], trk.yaw_fix[slot, 3] = nw, nx, ny, nz
    _update_left_fix_slot_njit(trk, slot)


@njit(nogil=True, cache=True)
def tracker_reset_full_njit(trk: TrackerSoA, slot: int, ref_w: float, ref_x: float, ref_y: float, ref_z: float) -> None:
    if trk.data_type[slot] != 0:
        trk.flags[slot] = np.uint8(int(trk.flags[slot]) & (0xFF ^ F_NEED_RST))
        return
    pw0, px0, py0, pz0 = tracker_get_phys_rot_s_njit(trk, slot)
    trk.last_reset_rot[slot, 0], trk.last_reset_rot[slot, 1], trk.last_reset_rot[slot, 2], trk.last_reset_rot[slot, 3] = pw0, px0, py0, pz0
    trk.constraint_fix[slot, 0], trk.constraint_fix[slot, 1], trk.constraint_fix[slot, 2], trk.constraint_fix[slot, 3] = 1.0, 0.0, 0.0, 0.0
    pos_i = int(trk.tpos[slot])
    arms_mode = int(trk.arms_mode[slot])
    f2 = int(trk.flags2[slot])
    is_hmd = (f2 & F2_HMD) != 0
    is_comp = (f2 & F2_COMPUTED) != 0
    allow_mnt = (f2 & F2_ALLOW_MNT) != 0
    reset_pitch = (int(trk.flags3[slot]) & F3_RST_HMD_PITCH) != 0
    is_la = (pos_i == 13 or pos_i == 15 or pos_i == 17 or pos_i == 19 or (21 <= pos_i <= 35))
    is_ra = (pos_i == 14 or pos_i == 16 or pos_i == 18 or pos_i == 20 or (36 <= pos_i <= 50))
    if arms_mode == 3 and is_la:
        tw, tx, ty, tz = q_from_euler_s(_EULER_YZX, 0.0, 0.0, -_HALF_PI)
    elif arms_mode == 3 and is_ra:
        tw, tx, ty, tz = q_from_euler_s(_EULER_YZX, 0.0, 0.0, _HALF_PI)
    else:
        tw, tx, ty, tz = 1.0, 0.0, 0.0, 0.0
    trk.tpose_fix[slot, 0], trk.tpose_fix[slot, 1], trk.tpose_fix[slot, 2], trk.tpose_fix[slot, 3] = tw, tx, ty, tz
    rw, rx, ry, rz = trk.raw_rot[slot, 0], trk.raw_rot[slot, 1], trk.raw_rot[slot, 2], trk.raw_rot[slot, 3]
    mw, mx, my, mz = qmul_s(
        rw, rx, ry, rz,
        trk.mount_ori[slot, 0], trk.mount_ori[slot, 1], trk.mount_ori[slot, 2], trk.mount_ori[slot, 3],
    )
    if allow_mnt or (pos_i == 1 and not is_hmd):
        if is_comp:
            yw, yx, yy, yz = _yaw_quat_yzx_s(rw, rx, ry, rz)
        else:
            pw, px, py, pz = qmul_s(mw, mx, my, mz, tw, tx, ty, tz)
            yw, yx, yy, yz = _yaw_quat_yzx_s(pw, px, py, pz)
        trk.gyro_fix[slot, 0], trk.gyro_fix[slot, 1], trk.gyro_fix[slot, 2], trk.gyro_fix[slot, 3] = qinv_s(yw, yx, yy, yz)
    if is_comp and pos_i != 1:
        trk.mount_fix[slot, 0], trk.mount_fix[slot, 1], trk.mount_fix[slot, 2], trk.mount_fix[slot, 3] = _yaw_quat_yzx_s(ref_w, ref_x, ref_y, ref_z)
    if pos_i == 1 and is_hmd:
        if reset_pitch:
            yw, yx, yy, yz = _yaw_quat_yzx_s(rw, rx, ry, rz)
            iyw, iyx, iyy, iyz = qinv_s(yw, yx, yy, yz)
            rbw, rbx, _, _ = qmul_s(iyw, iyx, iyy, iyz, rw, rx, ry, rz)
            trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3] = qnorm_s(rbw, -rbx, 0.0, 0.0)
        else:
            trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3] = 1.0, 0.0, 0.0, 0.0
    else:
        gw, gx, gy, gz = qmul_s(
            trk.gyro_fix[slot, 0], trk.gyro_fix[slot, 1], trk.gyro_fix[slot, 2], trk.gyro_fix[slot, 3],
            mw, mx, my, mz,
        )
        trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3] = qinv_s(gw, gx, gy, gz)
    if not (tw == 1.0 and tx == 0.0 and ty == 0.0 and tz == 0.0) and allow_mnt:
        hhw, hhx, hhy, hhz = qrot_y_s(_PI)
        aw, ax, ay, az = qmul_s(
            trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3],
            hhw, hhx, hhy, hhz,
        )
        trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3] = aw, ax, ay, az
    _set_nm_fixes_slot_njit(trk, slot, rw, rx, ry, rz)
    if pos_i != 1 or not is_comp:
        trk.yaw_fix[slot, 0], trk.yaw_fix[slot, 1], trk.yaw_fix[slot, 2], trk.yaw_fix[slot, 3] = _fix_yaw_slot_s(
            trk, slot, mw, mx, my, mz, ref_w, ref_x, ref_y, ref_z
        )
    _update_left_fix_slot_njit(trk, slot)
    trk.flags3[slot] = np.uint8(int(trk.flags3[slot]) | F3_HAS_RST_APPLIED)
    trk.flags[slot] = np.uint8(int(trk.flags[slot]) & (0xFF ^ F_NEED_RST))
    trk.rc[slot] += 1
    trk.sa_yaw_rad[slot] = 0.0
    trk.yaw_reset_offset_rad[slot] = 0.0


@njit(nogil=True, cache=True)
def tracker_reset_yaw_njit(
    trk: TrackerSoA, slot: int, ref_w: float, ref_x: float, ref_y: float, ref_z: float, extra_yaw_offset_rad: float = 0.0
) -> None:
    if trk.data_type[slot] != 0:
        return
    pw0, px0, py0, pz0 = tracker_get_phys_rot_s_njit(trk, slot)
    trk.last_reset_rot[slot, 0], trk.last_reset_rot[slot, 1], trk.last_reset_rot[slot, 2], trk.last_reset_rot[slot, 3] = pw0, px0, py0, pz0
    trk.constraint_fix[slot, 0], trk.constraint_fix[slot, 1], trk.constraint_fix[slot, 2], trk.constraint_fix[slot, 3] = 1.0, 0.0, 0.0, 0.0
    rw, rx, ry, rz = trk.raw_rot[slot, 0], trk.raw_rot[slot, 1], trk.raw_rot[slot, 2], trk.raw_rot[slot, 3]
    mw, mx, my, mz = qmul_s(
        rw, rx, ry, rz,
        trk.mount_ori[slot, 0], trk.mount_ori[slot, 1], trk.mount_ori[slot, 2], trk.mount_ori[slot, 3],
    )
    prw, prx, pry, prz = _pre_yaw_rot_slot_s(trk, slot, mw, mx, my, mz)
    eff_rw, eff_rx, eff_ry, eff_rz = ref_w, ref_x, ref_y, ref_z
    extra_off = extra_yaw_offset_rad if math.isfinite(extra_yaw_offset_rad) else 0.0
    raw_base_off = trk.yaw_reset_offset_rad[slot]
    base_off = raw_base_off if math.isfinite(raw_base_off) else 0.0
    eff_base_off = 0.0
    if abs(base_off) > 1e-6:
        len_sq = prw * prw + prx * prx + pry * pry + prz * prz
        arm_up_y = (1.0 - 2.0 * (prx * prx + prz * prz) / len_sq) if (math.isfinite(len_sq) and len_sq > 1e-12) else 1.0
        u = (arm_up_y - 0.50) / 0.35
        if u <= 0.0:
            w_up = 0.0
        elif u >= 1.0:
            w_up = 1.0
        else:
            w_up = u * u * (3.0 - 2.0 * u)
        eff_base_off = base_off * w_up
    yr_off = eff_base_off + extra_off
    if abs(yr_off) > 1e-6:
        ow, ox, oy, oz = qrot_y_s(yr_off)
        eff_rw, eff_rx, eff_ry, eff_rz = qmul_s(ref_w, ref_x, ref_y, ref_z, ow, ox, oy, oz)
    trk.yaw_fix[slot, 0], trk.yaw_fix[slot, 1], trk.yaw_fix[slot, 2], trk.yaw_fix[slot, 3] = _fix_yaw_from_pre_yaw_s(
        prw, prx, pry, prz, eff_rw, eff_rx, eff_ry, eff_rz
    )
    sw, sx, sy, sz = qmul_s(
        trk.nm_fixes[slot, 0, 0], trk.nm_fixes[slot, 0, 1], trk.nm_fixes[slot, 0, 2], trk.nm_fixes[slot, 0, 3],
        rw, rx, ry, rz,
    )
    sw, sx, sy, sz = qmul_s(
        sw, sx, sy, sz,
        trk.nm_fixes[slot, 1, 0], trk.nm_fixes[slot, 1, 1], trk.nm_fixes[slot, 1, 2], trk.nm_fixes[slot, 1, 3],
    )
    yw, yx, yy, yz = _yaw_quat_yzx_s(sw, sx, sy, sz)
    trk.nm_fixes[slot, 2, 0], trk.nm_fixes[slot, 2, 1], trk.nm_fixes[slot, 2, 2], trk.nm_fixes[slot, 2, 3] = qinv_s(yw, yx, yy, yz)
    _update_left_fix_slot_njit(trk, slot)
    trk.flags3[slot] = np.uint8(int(trk.flags3[slot]) | F3_HAS_RST_APPLIED)
    trk.rc[slot] += 1
    trk.sa_yaw_rad[slot] = 0.0


@njit(nogil=True, cache=True)
def tracker_reset_mounting_njit(trk: TrackerSoA, slot: int, ref_w: float, ref_x: float, ref_y: float, ref_z: float) -> None:
    if trk.data_type[slot] != 0:
        return
    trk.constraint_fix[slot, 0], trk.constraint_fix[slot, 1], trk.constraint_fix[slot, 2], trk.constraint_fix[slot, 3] = 1.0, 0.0, 0.0, 0.0
    rw, rx, ry, rz = qmul_s(
        trk.raw_rot[slot, 0], trk.raw_rot[slot, 1], trk.raw_rot[slot, 2], trk.raw_rot[slot, 3],
        trk.mount_ori[slot, 0], trk.mount_ori[slot, 1], trk.mount_ori[slot, 2], trk.mount_ori[slot, 3],
    )
    rw, rx, ry, rz = qmul_s(
        trk.gyro_fix[slot, 0], trk.gyro_fix[slot, 1], trk.gyro_fix[slot, 2], trk.gyro_fix[slot, 3],
        rw, rx, ry, rz,
    )
    rw, rx, ry, rz = qmul_s(
        rw, rx, ry, rz,
        trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3],
    )
    rw, rx, ry, rz = qmul_s(
        trk.yaw_fix[slot, 0], trk.yaw_fix[slot, 1], trk.yaw_fix[slot, 2], trk.yaw_fix[slot, 3],
        rw, rx, ry, rz,
    )
    pw, px, py, pz = _proj_y_unit_s(ref_w, ref_x, ref_y, ref_z)
    ipw, ipx, ipy, ipz = qinv_s(pw, px, py, pz)
    rw, rx, ry, rz = qmul_s(ipw, ipx, ipy, ipz, rw, rx, ry, rz)
    vx, _, vz = qrot_s(rw, rx, ry, rz, 0.0, 1.0, 0.0)
    yaw = math.atan2(vx, vz)
    pos_i = int(trk.tpos[slot])
    arms_mode = int(trk.arms_mode[slot])
    is_la = (pos_i == 13 or pos_i == 15 or pos_i == 17 or pos_i == 19)
    is_ra = (pos_i == 14 or pos_i == 16 or pos_i == 18 or pos_i == 20)
    is_lla = (pos_i == 13 or pos_i == 17)
    is_rla = (pos_i == 14 or pos_i == 18)
    is_lf = (21 <= pos_i <= 35)
    is_rf = (36 <= pos_i <= 50)
    is_th = (pos_i == 7 or pos_i == 8)
    if (is_la and arms_mode == 3) or (is_ra and arms_mode == 2) or is_lf:
        yaw -= _HALF_PI
    if (is_la and arms_mode == 2) or (is_ra and arms_mode == 3) or is_rf:
        yaw += _HALF_PI
    if not is_th and not (arms_mode == 1 and (is_la or is_ra)) and not (arms_mode == 0 and (is_lla or is_rla)):
        yaw -= _PI
    trk.mount_fix[slot, 0], trk.mount_fix[slot, 1], trk.mount_fix[slot, 2], trk.mount_fix[slot, 3] = qrot_y_s(yaw)
    trk.yaw_reset_offset_rad[slot] = 0.0
    _update_left_fix_slot_njit(trk, slot)


@njit(nogil=True, cache=True)
def tracker_continuous_mount_njit(
    trk: TrackerSoA, slot: int,
    q_stand_w: float, q_stand_x: float, q_stand_y: float, q_stand_z: float,
    hmd_yaw_rad: float, mount_phi_rad: float,
    yaw_reset_offset_rad: float = 0.0,
) -> None:
    if trk.data_type[slot] != 0:
        return
    trk.constraint_fix[slot, 0], trk.constraint_fix[slot, 1], trk.constraint_fix[slot, 2], trk.constraint_fix[slot, 3] = 1.0, 0.0, 0.0, 0.0
    trk.tpose_fix[slot, 0], trk.tpose_fix[slot, 1], trk.tpose_fix[slot, 2], trk.tpose_fix[slot, 3] = 1.0, 0.0, 0.0, 0.0
    sw, sx, sy, sz = qnorm_s(q_stand_w, q_stand_x, q_stand_y, q_stand_z)
    mw, mx, my, mz = qmul_s(
        sw, sx, sy, sz,
        trk.mount_ori[slot, 0], trk.mount_ori[slot, 1], trk.mount_ori[slot, 2], trk.mount_ori[slot, 3],
    )
    pos_i = int(trk.tpos[slot])
    f2 = int(trk.flags2[slot])
    is_hmd = (f2 & F2_HMD) != 0
    is_comp = (f2 & F2_COMPUTED) != 0
    allow_mnt = (f2 & F2_ALLOW_MNT) != 0
    if allow_mnt or (pos_i == 1 and not is_hmd):
        if is_comp:
            yw, yx, yy, yz = _yaw_quat_yzx_s(sw, sx, sy, sz)
        else:
            yw, yx, yy, yz = _yaw_quat_yzx_s(mw, mx, my, mz)
        trk.gyro_fix[slot, 0], trk.gyro_fix[slot, 1], trk.gyro_fix[slot, 2], trk.gyro_fix[slot, 3] = qinv_s(yw, yx, yy, yz)
    tw, tx, ty, tz = qmul_s(
        trk.gyro_fix[slot, 0], trk.gyro_fix[slot, 1], trk.gyro_fix[slot, 2], trk.gyro_fix[slot, 3],
        mw, mx, my, mz,
    )
    trk.attach_fix[slot, 0], trk.attach_fix[slot, 1], trk.attach_fix[slot, 2], trk.attach_fix[slot, 3] = qinv_s(tw, tx, ty, tz)
    pw, px, py, pz = qrot_y_s(-mount_phi_rad)
    m0w, m0x, m0y, m0z = qmul_s(
        trk.gyro_fix[slot, 0], trk.gyro_fix[slot, 1], trk.gyro_fix[slot, 2], trk.gyro_fix[slot, 3],
        pw, px, py, pz,
    )
    trk.mount_fix[slot, 0], trk.mount_fix[slot, 1], trk.mount_fix[slot, 2], trk.mount_fix[slot, 3] = qnorm_s(m0w, m0x, m0y, m0z)
    _set_nm_fixes_slot_njit(trk, slot, sw, sx, sy, sz)
    ref_w, ref_x, ref_y, ref_z = qrot_y_s(hmd_yaw_rad)
    if pos_i != 1 or not is_comp:
        trk.yaw_fix[slot, 0], trk.yaw_fix[slot, 1], trk.yaw_fix[slot, 2], trk.yaw_fix[slot, 3] = _fix_yaw_slot_s(
            trk, slot, mw, mx, my, mz, ref_w, ref_x, ref_y, ref_z
        )
    _update_left_fix_slot_njit(trk, slot)
    pw0, px0, py0, pz0 = tracker_get_phys_rot_s_njit(trk, slot)
    trk.last_reset_rot[slot, 0], trk.last_reset_rot[slot, 1], trk.last_reset_rot[slot, 2], trk.last_reset_rot[slot, 3] = pw0, px0, py0, pz0
    trk.flags3[slot] = np.uint8(int(trk.flags3[slot]) | F3_HAS_RST_APPLIED)
    trk.flags[slot] = np.uint8(int(trk.flags[slot]) & (0xFF ^ F_NEED_RST))
    trk.rc[slot] += 1
    trk.sa_yaw_rad[slot] = 0.0
    trk.yaw_reset_offset_rad[slot] = yaw_reset_offset_rad if math.isfinite(yaw_reset_offset_rad) else 0.0


@njit(nogil=True, cache=True)
def tracker_clear_mounting_njit(trk: TrackerSoA, slot: int) -> None:
    trk.mount_fix[slot, 0], trk.mount_fix[slot, 1], trk.mount_fix[slot, 2], trk.mount_fix[slot, 3] = 1.0, 0.0, 0.0, 0.0
    trk.yaw_reset_offset_rad[slot] = 0.0
    _update_left_fix_slot_njit(trk, slot)


@njit(nogil=True, cache=True)
def tracker_update_constraint_fix_njit(trk: TrackerSoA, slot: int, dw: float, dx: float, dy: float, dz: float) -> None:
    w, x, y, z = qmul_s(
        trk.constraint_fix[slot, 0], trk.constraint_fix[slot, 1], trk.constraint_fix[slot, 2], trk.constraint_fix[slot, 3],
        dw, dx, dy, dz,
    )
    trk.constraint_fix[slot, 0], trk.constraint_fix[slot, 1], trk.constraint_fix[slot, 2], trk.constraint_fix[slot, 3] = w, x, y, z
    _update_left_fix_slot_njit(trk, slot)


@njit(nogil=True, cache=True)
def tracker_set_status_njit(trk: TrackerSoA, slot: int, new_status: int) -> None:
    old = int(trk.status[slot])
    if old == new_status:
        return
    trk.status[slot] = np.uint8(new_status)
    f = int(trk.flags[slot])
    if new_status == 1 or new_status == 2:
        f = f | F_SEND
    else:
        f = f & (0xFF ^ F_SEND)
    old_rst = (old == 0) or (old == 3)
    new_rst = (new_status == 0) or (new_status == 3)
    if ((int(trk.flags2[slot]) & F2_ALLOW_RST) != 0) and (not old_rst) and new_rst and ((f & F_NEED_RST) == 0):
        f = f | F_NEED_RST
    trk.flags[slot] = np.uint8(f)


@njit(nogil=True, cache=True)
def tracker_tick_njit(trk: TrackerSoA, slot: int, now_ns: int) -> None:
    f3 = int(trk.flags3[slot])
    use_to = (f3 & F3_USES_TIMEOUT) != 0
    use_sl = (f3 & F3_USES_SLEEP) != 0
    if not (use_to or use_sl):
        return
    t_ms = now_ns // 1_000_000
    last_ms = trk.last_upd_ms[slot]
    if use_to:
        if t_ms - last_ms > DISCONNECT_MS:
            tracker_set_status_njit(trk, slot, 0)
        elif t_ms - last_ms > TIMEOUT_MS:
            tracker_set_status_njit(trk, slot, 5)
    if use_sl and trk.status[slot] != 0:
        if t_ms > trk.sleep_ms[slot] or t_ms - last_ms > TIMEOUT_MS:
            tracker_set_status_njit(trk, slot, 5)


@njit(nogil=True, cache=True)
def tracker_data_tick_njit(trk: TrackerSoA, slot: int, now_ns: int) -> None:
    trk.last_upd_ms[slot] = now_ns // 1_000_000
    prev = trk.prev_nom_ns[slot]
    trk.prev_nom_ns[slot] = now_ns
    trk.last_ns[slot] = now_ns
    if prev > 0:
        dt_ms = (now_ns - prev) * 1e-6
        if 1.0 <= dt_ms <= 40.0:
            cur = trk.nom_dt_ms[slot]
            trk.nom_dt_ms[slot] = dt_ms if cur <= 0.0 else cur + 0.05 * (dt_ms - cur)


@njit(nogil=True, cache=True)
def tracker_soft_packet_age_ms_njit(trk: TrackerSoA, slot: int) -> float:
    dt = trk.nom_dt_ms[slot]
    if dt <= 0.0:
        return 20.0
    v = 1.8 * dt + 8.0
    if v < 20.0:
        return 20.0
    return 55.0 if v > 55.0 else v


@njit(nogil=True, cache=True)
def tracker_hard_packet_age_ms_njit(trk: TrackerSoA, slot: int) -> float:
    dt = trk.nom_dt_ms[slot]
    if dt <= 0.0:
        return 50.0
    v = 3.0 * dt + 20.0
    if v < 50.0:
        return 50.0
    return 120.0 if v > 120.0 else v


@njit(nogil=True, cache=True)
def tracker_has_fresh_data_njit(trk: TrackerSoA, slot: int, now_ns: int, max_age_ms: float = -1.0) -> bool:
    if (int(trk.flags[slot]) & F_SEND) == 0:
        return False
    lns = trk.last_ns[slot]
    if lns <= 0:
        return False
    lim = tracker_hard_packet_age_ms_njit(trk, slot) if max_age_ms < 0.0 else max_age_ms
    return (now_ns - lns) * 1e-6 <= lim


@njit(nogil=True, cache=True)
def tracker_update_derived_velocity_njit(trk: TrackerSoA, slot: int, now_ns: int) -> None:
    if ((int(trk.flags2[slot]) & F2_ALLOW_VEL) == 0) or ((int(trk.flags[slot]) & F_POS) == 0):
        trk.vel_prev_ns[slot] = -1
        trk.vel[slot, 0], trk.vel[slot, 1], trk.vel[slot, 2] = 0.0, 0.0, 0.0
        return
    prev = trk.vel_prev_ns[slot]
    if prev >= 0:
        dt_ns = now_ns - prev
        if 100_000 <= dt_ns <= 250_000_000:
            inv = 1e9 / float(dt_ns)
            trk.vel[slot, 0] = (trk.pos[slot, 0] - trk.vel_prev_pos[slot, 0]) * inv
            trk.vel[slot, 1] = (trk.pos[slot, 1] - trk.vel_prev_pos[slot, 1]) * inv
            trk.vel[slot, 2] = (trk.pos[slot, 2] - trk.vel_prev_pos[slot, 2]) * inv
        else:
            trk.vel[slot, 0], trk.vel[slot, 1], trk.vel[slot, 2] = 0.0, 0.0, 0.0
    trk.vel_prev_ns[slot] = now_ns
    trk.vel_prev_pos[slot, 0] = trk.pos[slot, 0]
    trk.vel_prev_pos[slot, 1] = trk.pos[slot, 1]
    trk.vel_prev_pos[slot, 2] = trk.pos[slot, 2]


def _set_flag_bit(arr: np.ndarray, slot: int, bit: int, val: bool) -> None:
    cur = int(arr[slot])
    arr[slot] = np.uint8((cur | bit) if val else (cur & (0xFF ^ bit)))


class Tracker:
    """Thin slot-backed facade over TrackerSoA delegating hot math to @njit(nogil=True) kernels."""
    __slots__ = (
        "_soa", "_slot", "name", "stay_aligned", "_pol_hw_gen",
        "_v_rot", "_v_phys_rot", "_v_raw_rot", "_v_acc", "_v_pos", "_v_vel",
        "_v_mount_fix", "_v_tpose_fix", "_v_yaw_fix", "_v_gyro_fix",
        "_v_constraint_fix", "_v_world_fix", "_v_attach_fix", "_v_left_fix",
        "_v_mount_ori", "_v_last_reset_rot", "_v_nm_fixes",
        "_v_phys_raw_cache", "_v_vel_prev_pos",
    )

    def __init__(
        self,
        id: int = 0,
        name: str = "",
        position: TrackerPosition = TrackerPosition.NONE,
        status: TrackerStatus = TrackerStatus.DISCONNECTED,
        has_rot: bool = False,
        has_pos: bool = False,
        has_acc: bool = False,
        is_imu: bool = False,
        is_external_6dof: Optional[bool] = None,
        is_computed: bool = False,
        is_internal: bool = False,
        is_hmd: bool = False,
        allow_reset: bool = False,
        allow_mounting: bool = False,
        allow_velocity: bool = False,
        send_data: Optional[bool] = None,
        needs_reset: bool = False,
        needs_mounting: bool = False,
        age_ms: float = 0.0,
        last_data_tick_ns: int = 0,
        nominal_data_interval_ms: float = 0.0,
        reset_counter: int = 0,
        accel_polarity_op: int = 0,
        accel_polarity_trusted: bool = True,
        accel_polarity_confirmed_quarantine: bool = False,
        arms_reset_mode: ArmsResetModes = ArmsResetModes.BACK,
        reset_hmd_pitch: bool = False,
        data_type: TrackerDataType = TrackerDataType.ROTATION,
        uses_timeout: bool = False,
        uses_sleep: bool = False,
        has_reset_applied: bool = False,
        stay_aligned: Optional[object] = None,
        *,
        soa: Optional[TrackerSoA] = None,
        slot: int = 0,
        _init_slot: bool = True,
    ) -> None:
        self.name: str = str(name)
        self.stay_aligned: Optional[object] = stay_aligned
        self._pol_hw_gen: int = 0
        self._soa: TrackerSoA = make_tracker_soa(1) if soa is None else soa
        self._slot: int = int(slot)
        self._refresh_views()
        if not _init_slot:
            return
        s = self._slot
        st_enum = _STATUS_ENUM[int(status)]
        send_ok = st_enum.send_data if send_data is None else bool(send_data)
        if is_external_6dof is None:
            ext6 = (not is_internal) and (not is_hmd) and bool(has_rot) and (bool(has_pos) or bool(is_computed)) and (not is_imu)
        else:
            ext6 = bool(is_external_6dof)
        f1 = (
            (F_SEND if send_ok else 0)
            | (F_ROT if has_rot else 0)
            | (F_POS if has_pos else 0)
            | (F_ACC if has_acc else 0)
            | (F_IMU if is_imu else 0)
            | (F_EXT6 if ext6 else 0)
            | (F_NEED_RST if needs_reset else 0)
            | (F_POL_OK if accel_polarity_trusted else 0)
        )
        f2 = (
            (F2_COMPUTED if is_computed else 0)
            | (F2_INTERNAL if is_internal else 0)
            | (F2_HMD if is_hmd else 0)
            | (F2_ALLOW_RST if allow_reset else 0)
            | (F2_ALLOW_MNT if allow_mounting else 0)
            | (F2_ALLOW_VEL if allow_velocity else 0)
            | (F2_NEED_MNT if needs_mounting else 0)
            | F2_LEFT_IS_ID
        )
        f3 = (
            (F3_RST_HMD_PITCH if reset_hmd_pitch else 0)
            | (F3_USES_TIMEOUT if uses_timeout else 0)
            | (F3_USES_SLEEP if uses_sleep else 0)
            | (F3_HAS_RST_APPLIED if has_reset_applied else 0)
            | F3_PRESENT
            | (F3_POL_CONFIRMED_QUAR if accel_polarity_confirmed_quarantine else 0)
        )
        soa_ref = self._soa
        soa_ref.tid[s] = int(id)
        soa_ref.tpos[s] = int(position)
        soa_ref.status[s] = np.uint8(int(st_enum))
        soa_ref.flags[s] = np.uint8(f1)
        soa_ref.flags2[s] = np.uint8(f2)
        soa_ref.flags3[s] = np.uint8(f3)
        soa_ref.age_ms[s] = float(age_ms)
        soa_ref.last_ns[s] = int(last_data_tick_ns)
        soa_ref.nom_dt_ms[s] = float(nominal_data_interval_ms)
        soa_ref.rc[s] = int(reset_counter)
        soa_ref.pol_op[s] = np.int8(int(accel_polarity_op))
        soa_ref.arms_mode[s] = np.int8(int(arms_reset_mode))
        soa_ref.data_type[s] = np.int8(int(data_type))
        soa_ref.sa_yaw_rad[s] = 0.0
        soa_ref.sa_hide[s] = np.uint8(0)
        soa_ref.imu_yaw_rate_rad_s[s] = _DEFAULT_IMU_YAW_RATE_RAD_S

    @classmethod
    def from_soa(cls, soa: TrackerSoA, slot: int, name: str = "", stay_aligned: Optional[object] = None) -> Tracker:
        """Create a thin Tracker view over an already-initialized slot in a shared TrackerSoA."""
        return cls(name=name, stay_aligned=stay_aligned, soa=soa, slot=slot, _init_slot=False)

    def _refresh_views(self) -> None:
        a, s = self._soa, self._slot
        self._v_rot = a.rot[s]
        self._v_phys_rot = a.phys_rot[s]
        self._v_raw_rot = a.raw_rot[s]
        self._v_acc = a.acc[s]
        self._v_pos = a.pos[s]
        self._v_vel = a.vel[s]
        self._v_mount_fix = a.mount_fix[s]
        self._v_tpose_fix = a.tpose_fix[s]
        self._v_yaw_fix = a.yaw_fix[s]
        self._v_gyro_fix = a.gyro_fix[s]
        self._v_constraint_fix = a.constraint_fix[s]
        self._v_world_fix = a.world_fix[s]
        self._v_attach_fix = a.attach_fix[s]
        self._v_left_fix = a.left_fix[s]
        self._v_mount_ori = a.mount_ori[s]
        self._v_last_reset_rot = a.last_reset_rot[s]
        self._v_nm_fixes = a.nm_fixes[s]
        self._v_phys_raw_cache = a.phys_raw_cache[s]
        self._v_vel_prev_pos = a.vel_prev_pos[s]

    def bind_to_soa(self, soa: TrackerSoA, slot: int, *, copy_existing: bool = True) -> None:
        """Rebind this Tracker facade to slot `slot` of `soa` (copying state by default)."""
        dst_slot = int(slot)
        if self._soa is soa and self._slot == dst_slot:
            _set_flag_bit(soa.flags3, dst_slot, F3_PRESENT, True)
            return
        if copy_existing:
            _copy_soa_slot(self._soa, self._slot, soa, dst_slot)
        _set_flag_bit(soa.flags3, dst_slot, F3_PRESENT, True)
        self._soa = soa
        self._slot = dst_slot
        self._refresh_views()

    bind_slot = bind_to_soa

    @property
    def soa(self) -> TrackerSoA: return self._soa
    @property
    def slot(self) -> int: return self._slot

    # Array view properties (in-place mutations write directly into self._soa[self._slot])
    @property
    def rot(self) -> np.ndarray: return self._v_rot
    @rot.setter
    def rot(self, v: np.ndarray) -> None: self._v_rot[:] = v
    @property
    def physics_rot(self) -> np.ndarray: return self._v_phys_rot
    @physics_rot.setter
    def physics_rot(self, v: np.ndarray) -> None: self._v_phys_rot[:] = v
    @property
    def raw_rot(self) -> np.ndarray: return self._v_raw_rot
    @raw_rot.setter
    def raw_rot(self, v: np.ndarray) -> None: self._v_raw_rot[:] = v
    @property
    def acc(self) -> np.ndarray: return self._v_acc
    @acc.setter
    def acc(self, v: np.ndarray) -> None: self._v_acc[:] = v
    @property
    def pos(self) -> np.ndarray: return self._v_pos
    @pos.setter
    def pos(self, v: np.ndarray) -> None: self._v_pos[:] = v
    @property
    def vel(self) -> np.ndarray: return self._v_vel
    @vel.setter
    def vel(self, v: np.ndarray) -> None: self._v_vel[:] = v
    @property
    def mount_rot_fix(self) -> np.ndarray: return self._v_mount_fix
    @mount_rot_fix.setter
    def mount_rot_fix(self, v: np.ndarray) -> None: self._v_mount_fix[:] = v
    @property
    def tpose_down_fix(self) -> np.ndarray: return self._v_tpose_fix
    @tpose_down_fix.setter
    def tpose_down_fix(self, v: np.ndarray) -> None: self._v_tpose_fix[:] = v
    @property
    def yaw_fix(self) -> np.ndarray: return self._v_yaw_fix
    @yaw_fix.setter
    def yaw_fix(self, v: np.ndarray) -> None: self._v_yaw_fix[:] = v
    @property
    def gyro_fix(self) -> np.ndarray: return self._v_gyro_fix
    @gyro_fix.setter
    def gyro_fix(self, v: np.ndarray) -> None: self._v_gyro_fix[:] = v
    @property
    def constraint_fix(self) -> np.ndarray: return self._v_constraint_fix
    @constraint_fix.setter
    def constraint_fix(self, v: np.ndarray) -> None: self._v_constraint_fix[:] = v
    @property
    def world_heading_fix(self) -> np.ndarray: return self._v_world_fix
    @world_heading_fix.setter
    def world_heading_fix(self, v: np.ndarray) -> None: self._v_world_fix[:] = v
    @property
    def attachment_fix(self) -> np.ndarray: return self._v_attach_fix
    @attachment_fix.setter
    def attachment_fix(self, v: np.ndarray) -> None: self._v_attach_fix[:] = v
    @property
    def left_fix(self) -> np.ndarray: return self._v_left_fix
    @left_fix.setter
    def left_fix(self, v: np.ndarray) -> None: self._v_left_fix[:] = v
    @property
    def mounting_orientation(self) -> np.ndarray: return self._v_mount_ori
    @mounting_orientation.setter
    def mounting_orientation(self, v: np.ndarray) -> None: self._v_mount_ori[:] = v
    @property
    def last_reset_rot(self) -> np.ndarray: return self._v_last_reset_rot
    @last_reset_rot.setter
    def last_reset_rot(self, v: np.ndarray) -> None: self._v_last_reset_rot[:] = v
    @property
    def _nm_fixes(self) -> np.ndarray: return self._v_nm_fixes
    @_nm_fixes.setter
    def _nm_fixes(self, v: np.ndarray) -> None: self._v_nm_fixes[:] = v
    @property
    def _phys_raw_cache(self) -> np.ndarray: return self._v_phys_raw_cache
    @property
    def _vel_prev_pos(self) -> np.ndarray: return self._v_vel_prev_pos

    # Scalar / enum / flag properties backed by TrackerSoA
    @property
    def id(self) -> int: return int(self._soa.tid[self._slot])
    @id.setter
    def id(self, v: int) -> None: self._soa.tid[self._slot] = int(v)
    @property
    def position(self) -> TrackerPosition: return _TPOS_ENUM[int(self._soa.tpos[self._slot])]
    @position.setter
    def position(self, v: TrackerPosition) -> None: self._soa.tpos[self._slot] = int(v)
    @property
    def status(self) -> TrackerStatus: return _STATUS_ENUM[int(self._soa.status[self._slot])]
    @status.setter
    def status(self, v: TrackerStatus) -> None:
        self._soa.status[self._slot] = np.uint8(int(v))
        _set_flag_bit(self._soa.flags, self._slot, F_SEND, bool(v.send_data))
    @property
    def arms_reset_mode(self) -> ArmsResetModes: return _ARMS_ENUM[int(self._soa.arms_mode[self._slot])]
    @arms_reset_mode.setter
    def arms_reset_mode(self, v: ArmsResetModes) -> None: self._soa.arms_mode[self._slot] = np.int8(int(v))
    @property
    def data_type(self) -> TrackerDataType: return _DTYPE_ENUM[int(self._soa.data_type[self._slot])]
    @data_type.setter
    def data_type(self, v: TrackerDataType) -> None: self._soa.data_type[self._slot] = np.int8(int(v))

    @property
    def send_data(self) -> bool: return (int(self._soa.flags[self._slot]) & F_SEND) != 0
    @send_data.setter
    def send_data(self, v: bool) -> None: _set_flag_bit(self._soa.flags, self._slot, F_SEND, bool(v))
    @property
    def has_rot(self) -> bool: return (int(self._soa.flags[self._slot]) & F_ROT) != 0
    @has_rot.setter
    def has_rot(self, v: bool) -> None: _set_flag_bit(self._soa.flags, self._slot, F_ROT, bool(v))
    @property
    def has_pos(self) -> bool: return (int(self._soa.flags[self._slot]) & F_POS) != 0
    @has_pos.setter
    def has_pos(self, v: bool) -> None: _set_flag_bit(self._soa.flags, self._slot, F_POS, bool(v))
    @property
    def has_acc(self) -> bool: return (int(self._soa.flags[self._slot]) & F_ACC) != 0
    @has_acc.setter
    def has_acc(self, v: bool) -> None: _set_flag_bit(self._soa.flags, self._slot, F_ACC, bool(v))
    @property
    def is_imu(self) -> bool: return (int(self._soa.flags[self._slot]) & F_IMU) != 0
    @is_imu.setter
    def is_imu(self, v: bool) -> None: _set_flag_bit(self._soa.flags, self._slot, F_IMU, bool(v))
    @property
    def is_external_6dof(self) -> bool: return (int(self._soa.flags[self._slot]) & F_EXT6) != 0
    @is_external_6dof.setter
    def is_external_6dof(self, v: bool) -> None: _set_flag_bit(self._soa.flags, self._slot, F_EXT6, bool(v))
    @property
    def needs_reset(self) -> bool: return (int(self._soa.flags[self._slot]) & F_NEED_RST) != 0
    @needs_reset.setter
    def needs_reset(self, v: bool) -> None: _set_flag_bit(self._soa.flags, self._slot, F_NEED_RST, bool(v))
    @property
    def accel_polarity_trusted(self) -> bool: return (int(self._soa.flags[self._slot]) & F_POL_OK) != 0
    @accel_polarity_trusted.setter
    def accel_polarity_trusted(self, v: bool) -> None: _set_flag_bit(self._soa.flags, self._slot, F_POL_OK, bool(v))

    @property
    def is_computed(self) -> bool: return (int(self._soa.flags2[self._slot]) & F2_COMPUTED) != 0
    @is_computed.setter
    def is_computed(self, v: bool) -> None: _set_flag_bit(self._soa.flags2, self._slot, F2_COMPUTED, bool(v))
    @property
    def is_internal(self) -> bool: return (int(self._soa.flags2[self._slot]) & F2_INTERNAL) != 0
    @is_internal.setter
    def is_internal(self, v: bool) -> None: _set_flag_bit(self._soa.flags2, self._slot, F2_INTERNAL, bool(v))
    @property
    def is_hmd(self) -> bool: return (int(self._soa.flags2[self._slot]) & F2_HMD) != 0
    @is_hmd.setter
    def is_hmd(self, v: bool) -> None: _set_flag_bit(self._soa.flags2, self._slot, F2_HMD, bool(v))
    @property
    def allow_reset(self) -> bool: return (int(self._soa.flags2[self._slot]) & F2_ALLOW_RST) != 0
    @allow_reset.setter
    def allow_reset(self, v: bool) -> None: _set_flag_bit(self._soa.flags2, self._slot, F2_ALLOW_RST, bool(v))
    @property
    def allow_mounting(self) -> bool: return (int(self._soa.flags2[self._slot]) & F2_ALLOW_MNT) != 0
    @allow_mounting.setter
    def allow_mounting(self, v: bool) -> None: _set_flag_bit(self._soa.flags2, self._slot, F2_ALLOW_MNT, bool(v))
    @property
    def allow_velocity(self) -> bool: return (int(self._soa.flags2[self._slot]) & F2_ALLOW_VEL) != 0
    @allow_velocity.setter
    def allow_velocity(self, v: bool) -> None: _set_flag_bit(self._soa.flags2, self._slot, F2_ALLOW_VEL, bool(v))
    @property
    def needs_mounting(self) -> bool: return (int(self._soa.flags2[self._slot]) & F2_NEED_MNT) != 0
    @needs_mounting.setter
    def needs_mounting(self, v: bool) -> None: _set_flag_bit(self._soa.flags2, self._slot, F2_NEED_MNT, bool(v))
    @property
    def _left_is_id(self) -> bool: return (int(self._soa.flags2[self._slot]) & F2_LEFT_IS_ID) != 0
    @_left_is_id.setter
    def _left_is_id(self, v: bool) -> None: _set_flag_bit(self._soa.flags2, self._slot, F2_LEFT_IS_ID, bool(v))

    @property
    def reset_hmd_pitch(self) -> bool: return (int(self._soa.flags3[self._slot]) & F3_RST_HMD_PITCH) != 0
    @reset_hmd_pitch.setter
    def reset_hmd_pitch(self, v: bool) -> None: _set_flag_bit(self._soa.flags3, self._slot, F3_RST_HMD_PITCH, bool(v))
    @property
    def uses_timeout(self) -> bool: return (int(self._soa.flags3[self._slot]) & F3_USES_TIMEOUT) != 0
    @uses_timeout.setter
    def uses_timeout(self, v: bool) -> None: _set_flag_bit(self._soa.flags3, self._slot, F3_USES_TIMEOUT, bool(v))
    @property
    def uses_sleep(self) -> bool: return (int(self._soa.flags3[self._slot]) & F3_USES_SLEEP) != 0
    @uses_sleep.setter
    def uses_sleep(self, v: bool) -> None: _set_flag_bit(self._soa.flags3, self._slot, F3_USES_SLEEP, bool(v))
    @property
    def has_reset_applied(self) -> bool: return (int(self._soa.flags3[self._slot]) & F3_HAS_RST_APPLIED) != 0
    @has_reset_applied.setter
    def has_reset_applied(self, v: bool) -> None: _set_flag_bit(self._soa.flags3, self._slot, F3_HAS_RST_APPLIED, bool(v))
    @property
    def mag_enabled(self) -> bool: return (int(self._soa.flags3[self._slot]) & F3_MAG_ENABLED) != 0
    @mag_enabled.setter
    def mag_enabled(self, v: bool) -> None: _set_flag_bit(self._soa.flags3, self._slot, F3_MAG_ENABLED, bool(v))
    @property
    def accel_polarity_confirmed_quarantine(self) -> bool: return (int(self._soa.flags3[self._slot]) & F3_POL_CONFIRMED_QUAR) != 0
    @accel_polarity_confirmed_quarantine.setter
    def accel_polarity_confirmed_quarantine(self, v: bool) -> None: _set_flag_bit(self._soa.flags3, self._slot, F3_POL_CONFIRMED_QUAR, bool(v))
    @property
    def accel_polarity_hw_gen(self) -> int: return int(self._pol_hw_gen)
    @property
    def sa_yaw_rad(self) -> float: return float(self._soa.sa_yaw_rad[self._slot])
    @sa_yaw_rad.setter
    def sa_yaw_rad(self, v: float) -> None: self._soa.sa_yaw_rad[self._slot] = float(v)
    @property
    def sa_hide(self) -> bool: return bool(self._soa.sa_hide[self._slot] != 0)
    @sa_hide.setter
    def sa_hide(self, v: bool) -> None: self._soa.sa_hide[self._slot] = np.uint8(1 if v else 0)
    @property
    def imu_yaw_rate_rad_s(self) -> float: return float(self._soa.imu_yaw_rate_rad_s[self._slot])
    @imu_yaw_rate_rad_s.setter
    def imu_yaw_rate_rad_s(self, v: float) -> None: self._soa.imu_yaw_rate_rad_s[self._slot] = float(v)

    @property
    def age_ms(self) -> float: return float(self._soa.age_ms[self._slot])
    @age_ms.setter
    def age_ms(self, v: float) -> None: self._soa.age_ms[self._slot] = float(v)
    @property
    def last_data_tick_ns(self) -> int: return int(self._soa.last_ns[self._slot])
    @last_data_tick_ns.setter
    def last_data_tick_ns(self, v: int) -> None: self._soa.last_ns[self._slot] = int(v)
    @property
    def nominal_data_interval_ms(self) -> float: return float(self._soa.nom_dt_ms[self._slot])
    @nominal_data_interval_ms.setter
    def nominal_data_interval_ms(self, v: float) -> None: self._soa.nom_dt_ms[self._slot] = float(v)
    @property
    def reset_counter(self) -> int: return int(self._soa.rc[self._slot])
    @reset_counter.setter
    def reset_counter(self, v: int) -> None: self._soa.rc[self._slot] = int(v)
    @property
    def accel_polarity_op(self) -> int: return int(self._soa.pol_op[self._slot])
    @accel_polarity_op.setter
    def accel_polarity_op(self, v: int) -> None: self._soa.pol_op[self._slot] = np.int8(int(v))
    @property
    def _fix_gen(self) -> int: return int(self._soa.fix_gen[self._slot])
    @_fix_gen.setter
    def _fix_gen(self, v: int) -> None: self._soa.fix_gen[self._slot] = int(v)
    @property
    def _phys_fix_gen(self) -> int: return int(self._soa.phys_fix_gen[self._slot])
    @_phys_fix_gen.setter
    def _phys_fix_gen(self, v: int) -> None: self._soa.phys_fix_gen[self._slot] = int(v)
    @property
    def _prev_nominal_tick_ns(self) -> int: return int(self._soa.prev_nom_ns[self._slot])
    @_prev_nominal_tick_ns.setter
    def _prev_nominal_tick_ns(self, v: int) -> None: self._soa.prev_nom_ns[self._slot] = int(v)
    @property
    def _last_update_ms(self) -> int: return int(self._soa.last_upd_ms[self._slot])
    @_last_update_ms.setter
    def _last_update_ms(self, v: int) -> None: self._soa.last_upd_ms[self._slot] = int(v)
    @property
    def _scheduled_sleep_ms(self) -> int: return int(self._soa.sleep_ms[self._slot])
    @_scheduled_sleep_ms.setter
    def _scheduled_sleep_ms(self, v: int) -> None: self._soa.sleep_ms[self._slot] = int(v)
    @property
    def _vel_prev_ns(self) -> int: return int(self._soa.vel_prev_ns[self._slot])
    @_vel_prev_ns.setter
    def _vel_prev_ns(self, v: int) -> None: self._soa.vel_prev_ns[self._slot] = int(v)

    def set_status(self, new_status: TrackerStatus) -> None:
        tracker_set_status_njit(self._soa, self._slot, int(new_status))

    def set_position_role(self, new_pos: TrackerPosition) -> None:
        s = self._slot
        if int(self._soa.tpos[s]) == int(new_pos):
            return
        self._soa.tpos[s] = int(new_pos)
        if self.allow_reset and not self.needs_reset:
            self.needs_reset = True
        if (not self.is_internal) and new_pos != TrackerPosition.NONE:
            self._v_mount_ori[:] = new_pos.default_mounting()
            self._soa.fix_gen[s] += 1

    def set_raw_rot(self, w: float, x: float, y: float, z: float) -> None:
        self._v_raw_rot[0], self._v_raw_rot[1], self._v_raw_rot[2], self._v_raw_rot[3] = w, x, y, z

    def set_pos(self, x: float, y: float, z: float) -> None:
        self._v_pos[0], self._v_pos[1], self._v_pos[2] = x, y, z

    def set_acc(self, x: float, y: float, z: float) -> None:
        self._v_acc[0], self._v_acc[1], self._v_acc[2] = x, y, z

    def tick(self, now_ns: int) -> None:
        tracker_tick_njit(self._soa, self._slot, int(now_ns))

    def data_tick(self, now_ns: int) -> None:
        tracker_data_tick_njit(self._soa, self._slot, int(now_ns))

    def heartbeat(self, now_ns: int) -> None:
        self._soa.last_upd_ms[self._slot] = int(now_ns) // 1_000_000

    def soft_packet_age_ms(self) -> float:
        return float(tracker_soft_packet_age_ms_njit(self._soa, self._slot))

    def hard_packet_age_ms(self) -> float:
        return float(tracker_hard_packet_age_ms_njit(self._soa, self._slot))

    def has_fresh_data(self, now_ns: int, max_age_ms: Optional[float] = None) -> bool:
        return bool(tracker_has_fresh_data_njit(self._soa, self._slot, int(now_ns), -1.0 if max_age_ms is None else float(max_age_ms)))

    def update_derived_velocity(self, now_ns: int) -> None:
        tracker_update_derived_velocity_njit(self._soa, self._slot, int(now_ns))

    def get_adjusted_rot(self, out4: Optional[np.ndarray] = None) -> np.ndarray:
        sa = self.stay_aligned
        if sa is not None:
            s = self._slot
            self._soa.sa_hide[s] = np.uint8(1 if getattr(sa, "hide_correction", False) else 0)
            self._soa.sa_yaw_rad[s] = float(getattr(sa, "yaw_correction_rad", 0.0))
        dst = self._v_rot if out4 is None else out4
        tracker_get_adjusted_rot_njit(self._soa, self._slot, dst)
        return dst

    def get_physics_rot(self, out4: Optional[np.ndarray] = None) -> np.ndarray:
        dst = self._v_phys_rot if out4 is None else out4
        tracker_get_phys_rot_njit(self._soa, self._slot, dst)
        return dst

    def get_right_mount_rot(self, out4: Optional[np.ndarray] = None) -> np.ndarray:
        """Full right-side mounting frame R_right = mount_ori * attach_fix * mount_fix * tpose_fix."""
        dst = np.empty(4, dtype=np.float64) if out4 is None else out4
        tracker_get_right_mount_rot_njit(self._soa, self._slot, dst)
        return dst

    getRightMountRot = get_right_mount_rot

    def get_reference_adjusted_accel(self, out3: np.ndarray, apply_polarity: bool = True) -> np.ndarray:
        tracker_get_ref_accel_njit(self._soa, self._slot, out3, bool(apply_polarity))
        return out3

    def get_world_adjusted_accel(self, out3: np.ndarray) -> np.ndarray:
        tracker_get_world_accel_njit(self._soa, self._slot, out3)
        return out3

    def _sync_left_fix(self) -> None:
        tracker_sync_left_fix_njit(self._soa, self._slot)

    def reset_full(self, ref_q4: np.ndarray, now_ms: Optional[int] = None) -> None:
        tracker_reset_full_njit(self._soa, self._slot, float(ref_q4[0]), float(ref_q4[1]), float(ref_q4[2]), float(ref_q4[3]))
        if self.data_type == TrackerDataType.ROTATION and self.stay_aligned is not None and hasattr(self.stay_aligned, "reset"):
            self.stay_aligned.reset()

    def reset_yaw(self, ref_q4: np.ndarray, now_ms: Optional[int] = None, extra_yaw_offset_rad: float = 0.0) -> None:
        tracker_reset_yaw_njit(
            self._soa, self._slot, float(ref_q4[0]), float(ref_q4[1]), float(ref_q4[2]), float(ref_q4[3]), float(extra_yaw_offset_rad)
        )
        if self.data_type == TrackerDataType.ROTATION and self.stay_aligned is not None and hasattr(self.stay_aligned, "reset"):
            self.stay_aligned.reset()

    def reset_mounting(self, ref_q4: np.ndarray, now_ms: Optional[int] = None) -> None:
        tracker_reset_mounting_njit(self._soa, self._slot, float(ref_q4[0]), float(ref_q4[1]), float(ref_q4[2]), float(ref_q4[3]))

    def apply_continuous_mounting_from_stand(
        self,
        q_raw_stand4: np.ndarray,
        hmd_yaw_stand_rad: float,
        mount_phi_rad: float,
        now_ms: Optional[int] = None,
        yaw_reset_offset_rad: float = 0.0,
    ) -> None:
        tracker_continuous_mount_njit(
            self._soa, self._slot,
            float(q_raw_stand4[0]), float(q_raw_stand4[1]), float(q_raw_stand4[2]), float(q_raw_stand4[3]),
            float(hmd_yaw_stand_rad), float(mount_phi_rad),
            float(yaw_reset_offset_rad),
        )
        if self.data_type == TrackerDataType.ROTATION and self.stay_aligned is not None and hasattr(self.stay_aligned, "reset"):
            self.stay_aligned.reset()

    def clear_mounting(self) -> None:
        tracker_clear_mounting_njit(self._soa, self._slot)

    def update_constraint_fix(self, delta_q4: np.ndarray) -> None:
        tracker_update_constraint_fix_njit(self._soa, self._slot, float(delta_q4[0]), float(delta_q4[1]), float(delta_q4[2]), float(delta_q4[3]))

    def apply_playspace_yaw_shift(self, dyaw_rad: float) -> None:
        tracker_apply_playspace_yaw_njit(self._soa, self._slot, float(dyaw_rad))

    def reset_accel_polarity(self) -> None:
        self._soa.pol_op[self._slot] = np.int8(0)
        _set_flag_bit(self._soa.flags, self._slot, F_POL_OK, True)
        _set_flag_bit(self._soa.flags3, self._slot, F3_POL_CONFIRMED_QUAR, False)
        self._pol_hw_gen += 1


def get_tracker_for_skeleton(trackers: Iterable[Tracker], position: TrackerPosition) -> Optional[Tracker]:
    first_timed_out: Optional[Tracker] = None
    for t in trackers:
        if t.position == position and (not t.is_internal) and (not t.status.reset):
            if t.status != TrackerStatus.TIMED_OUT: return t
            if first_timed_out is None: first_timed_out = t
    return first_timed_out


def get_non_internal_non_imu_tracker(trackers: Iterable[Tracker], position: TrackerPosition) -> Optional[Tracker]:
    first_timed_out: Optional[Tracker] = None
    for t in trackers:
        if t.position == position and (not t.is_imu) and (not t.is_internal) and (not t.status.reset):
            if t.status != TrackerStatus.TIMED_OUT: return t
            if first_timed_out is None: first_timed_out = t
    return first_timed_out


def get_first_available_tracker(*trackers: Optional[Tracker]) -> Optional[Tracker]:
    for t in trackers:
        if t is not None: return t
    return None
