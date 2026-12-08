# Flat SoA 65-bone SkeletonState, HumanSkeleton facade & @njit(nogil=True) kernels (SlimeVR @ 0b6adc1a4).

from __future__ import annotations

import math
import time
from enum import IntEnum
from typing import Mapping, NamedTuple, Optional, Sequence

import numpy as np
from numba import njit
from numba.extending import register_jitable

from shark_py.slimevr.bone import (
    BONE_IS_UPPER_CHEST, LEFT_FINGER_BONES_15, N_BONES, RIGHT_FINGER_BONES_15,
    SPINE_LOWER_BONES_12, BodyPart, BoneType, build_default_constraints,
    build_topology, copy_local_rots_njit, fk_constraints_njit, fk_update_njit,
    quat_from_neg_y_to_njit, restore_local_rots_njit, set_bone_rot_njit,
    set_bone_rot_raw_njit, set_bones_rot_batch_njit,
)
from shark_py.slimevr.math_quat import qinterp_r_s, qinv_s, qlerp_r_s, qmul_s, qnorm_s, qpow_s
from shark_py.slimevr.tracker import (
    ALL_BODY_PARTS_BUT_FINGERS, F_POS, F_ROT, F_SEND, N_SLOTS, TPOS_TO_SLOT,
    Tracker, TrackerDataType, TrackerPosition, TrackerSoA, TrackerStatus,
    _copy_soa_slot, get_first_available_tracker, get_tracker_for_skeleton,
    make_tracker_soa, tracker_get_adjusted_rot_s_njit,
    tracker_update_constraint_fix_njit,
)

_monotonic_ns = time.monotonic_ns
_NUM_OM_SLOTS: int = 7
_PHALANX_SUM: float = 4.6
_SHARK_BODY_PARTS: frozenset[int] = frozenset((3, 4, 5, 6, 7, 8, 9, 16, 17, 22))

# Lower-body computed tracker indices (matching SkeletonState.comp_pos (5,3) / comp_rot (5,4))
COMP_HIP: int = 0
COMP_L_KNEE: int = 1
COMP_R_KNEE: int = 2
COMP_L_FOOT: int = 3
COMP_R_FOOT: int = 4
N_COMP_LOWER: int = 5
N_COMP_TOTAL: int = 11

# Ordered so indices 0..4 are the 5 lower-body computed trackers (HIP, L_KNEE, R_KNEE, L_FOOT, R_FOOT)
# and indices 5..10 are the 6 extra computed trackers (HEAD, UCHEST, L_UA, R_UA, L_HAND, R_HAND).
_COMPUTED_SLOTS: tuple[tuple[int, int], ...] = (
    (6, 8), (7, 13), (8, 14), (11, 19), (12, 20),
    (1, 1), (3, 4), (15, 23), (16, 24), (17, 33), (18, 34),
)
_COMP_BONES_11: tuple[int, ...] = (8, 13, 14, 19, 20, 1, 4, 23, 24, 33, 34)
_IMU_POSITIONS: tuple[int, ...] = (6, 5, 4, 7, 8, 9, 10, 15, 16)
_BONE_TO_TPOS: dict[int, int] = {
    0: 1, 2: 2, 3: 3, 5: 4, 6: 5, 7: 6, 11: 7, 12: 8, 15: 9, 16: 10,
    17: 11, 18: 12, 27: 19, 28: 20, 25: 15, 26: 16, 21: 13, 22: 14, 31: 17, 32: 18,
}

# SkeletonState.i64 scalar indices
I_N_HEAD_BONES: int = 0
I_PRE_ARM_MASK: int = 1
I_WAIST_SLOT: int = 2
I_HIP_SLOT: int = 3
N_SKEL_I64: int = 8

# SkeletonState.u8 flag indices
U_PAUSE_TRACKING: int = 0
U_PRE_SPINE_SAVED: int = 1
U_HAS_SPINE: int = 2
U_HAS_KNEES: int = 3
U_HAS_WAIST: int = 4
U_HAS_UPPER_CHEST: int = 5
U_HAS_SEPARATE_WAIST: int = 6
U_HAS_LEFT_ARM: int = 7
U_HAS_RIGHT_ARM: int = 8
U_HAS_LEFT_FINGERS: int = 9
U_HAS_RIGHT_FINGERS: int = 10
U_ASSEMBLED_L_CTRL: int = 11
U_ASSEMBLED_R_CTRL: int = 12
U_ENFORCE_C: int = 13
N_SKEL_U8: int = 16

OFFSET_DEFAULTS: np.ndarray = np.array([
    0.1, 0.1, 0.16, 0.16, 0.0, 0.20, 0.04, 0.0, 0.26, 0.42, 0.50,
    0.05, -0.05, 0.0, 0.08, 0.35, 0.26, 0.26, 0.035, 0.13, 0.0,
], dtype=np.float64)
OFFSET_KEYS: tuple[str, ...] = (
    "headShift", "neckLength", "upperChestLength", "chestLength", "chestOffset", "waistLength",
    "hipLength", "hipOffset", "hipsWidth", "upperLegLength", "lowerLegLength", "footLength",
    "footShift", "skeletonOffset", "shouldersDistance", "shouldersWidth", "upperArmLength",
    "lowerArmLength", "handDistanceY", "handDistanceZ", "elbowOffset",
)
TOGGLE_DEFAULTS: np.ndarray = np.array([1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1], dtype=np.uint8)
TOGGLE_KEYS: tuple[str, ...] = (
    "extendedSpine", "extendedPelvis", "extendedKnee", "forceArmsFromHMD", "floorClip", "skatingCorrection",
    "toeSnap", "footPlant", "selfLocalization", "usePosition", "enforceConstraints", "correctConstraints",
)
VALUE_DEFAULTS: np.ndarray = np.array([0.30, 0.30, 0.50, 0.40, 0.25, 0.85, 0.00], dtype=np.float64)
VALUE_KEYS: tuple[str, ...] = (
    "waistFromChestHipAveraging", "waistFromChestLegsAveraging", "hipFromChestLegsAveraging",
    "hipFromWaistLegsAveraging", "hipLegsAveraging", "kneeTrackerAnkleAveraging", "kneeAnkleAveraging",
)


class _OffBase(IntEnum):
    @property
    def config_key(self) -> str: return OFFSET_KEYS[self]
    @property
    def default_value(self) -> float: return float(OFFSET_DEFAULTS[self])


class _TogBase(IntEnum):
    @property
    def config_key(self) -> str: return TOGGLE_KEYS[self]
    @property
    def default_value(self) -> bool: return bool(TOGGLE_DEFAULTS[self])


class _ValBase(IntEnum):
    @property
    def config_key(self) -> str: return VALUE_KEYS[self]
    @property
    def default_value(self) -> float: return float(VALUE_DEFAULTS[self])


SkeletonConfigOffsets = _OffBase("SkeletonConfigOffsets", [
    "HEAD", "NECK", "UPPER_CHEST", "CHEST", "CHEST_OFFSET", "WAIST", "HIP", "HIP_OFFSET",
    "HIPS_WIDTH", "UPPER_LEG", "LOWER_LEG", "FOOT_LENGTH", "FOOT_SHIFT", "SKELETON_OFFSET",
    "SHOULDERS_DISTANCE", "SHOULDERS_WIDTH", "UPPER_ARM", "LOWER_ARM", "HAND_Y", "HAND_Z", "ELBOW_OFFSET",
], start=0)
SkeletonConfigToggles = _TogBase("SkeletonConfigToggles", [
    "EXTENDED_SPINE_MODEL", "EXTENDED_PELVIS_MODEL", "EXTENDED_KNEE_MODEL", "FORCE_ARMS_FROM_HMD",
    "FLOOR_CLIP", "SKATING_CORRECTION", "TOE_SNAP", "FOOT_PLANT",
    "SELF_LOCALIZATION", "USE_POSITION", "ENFORCE_CONSTRAINTS", "CORRECT_CONSTRAINTS",
], start=0)
SkeletonConfigValues = _ValBase("SkeletonConfigValues", [
    "WAIST_FROM_CHEST_HIP_AVERAGING", "WAIST_FROM_CHEST_LEGS_AVERAGING", "HIP_FROM_CHEST_LEGS_AVERAGING",
    "HIP_FROM_WAIST_LEGS_AVERAGING", "HIP_LEGS_AVERAGING", "KNEE_TRACKER_ANKLE_AVERAGING", "KNEE_ANKLE_AVERAGING",
], start=0)
OFFSET_BY_KEY: dict[str, SkeletonConfigOffsets] = {k: SkeletonConfigOffsets(i) for i, k in enumerate(OFFSET_KEYS)}
TOGGLE_BY_KEY: dict[str, SkeletonConfigToggles] = {k: SkeletonConfigToggles(i) for i, k in enumerate(TOGGLE_KEYS)}
VALUE_BY_KEY: dict[str, SkeletonConfigValues] = {k: SkeletonConfigValues(i) for i, k in enumerate(VALUE_KEYS)}


class SkeletonState(NamedTuple):
    """Numba-native flat SoA for the 65-bone SlimeVR HumanSkeleton (C-contiguous arrays only)."""
    bone_local_rot: np.ndarray     # (65, 4) float64
    bone_rot_offset: np.ndarray    # (65, 4) float64
    bone_global_rot: np.ndarray    # (65, 4) float64
    bone_head: np.ndarray          # (65, 3) float64
    bone_tail: np.ndarray          # (65, 3) float64
    bone_local_pos: np.ndarray     # (65, 3) float64
    bone_len: np.ndarray           # (65,) float64
    bone_parent: np.ndarray        # (65,) int32
    bone_order: np.ndarray         # (65,) int32
    bone_attach: np.ndarray        # (65,) int8
    bone_ctype: np.ndarray         # (65,) int8
    bone_is_uc: np.ndarray         # (65,) bool_
    cparams: np.ndarray            # (65, 8) float64
    pre_spine_rot: np.ndarray      # (12, 4) float64
    pre_arm_rot: np.ndarray        # (12, 4) float64
    spine_save_idx: np.ndarray     # (12,) int32
    corr_idx: np.ndarray           # (65,) int32
    corr_delta: np.ndarray         # (65, 4) float64
    comp_pos: np.ndarray           # (5, 3) float64  [HIP, L_KNEE, R_KNEE, L_FOOT, R_FOOT]
    comp_rot: np.ndarray           # (5, 4) float64  [HIP, L_KNEE, R_KNEE, L_FOOT, R_FOOT]
    comp_extra_pos: np.ndarray     # (6, 3) float64  [HEAD, UCHEST, L_UA, R_UA, L_HAND, R_HAND]
    comp_extra_rot: np.ndarray     # (6, 4) float64  [HEAD, UCHEST, L_UA, R_UA, L_HAND, R_HAND]
    comp_raw_rot: np.ndarray       # (11, 4) float64
    comp_vel: np.ndarray           # (11, 3) float64
    comp_prev_pos: np.ndarray      # (11, 3) float64
    comp_prev_ns: np.ndarray       # (11,) int64
    comp_last_ns: np.ndarray       # (11,) int64
    comp_prev_nom_ns: np.ndarray   # (11,) int64
    comp_last_upd_ms: np.ndarray   # (11,) int64
    comp_nom_ms: np.ndarray        # (11,) float64
    comp_present: np.ndarray       # (11,) uint8
    offsets: np.ndarray            # (21,) float64
    values: np.ndarray             # (7,) float64
    toggles: np.ndarray            # (12,) uint8
    pos_slot_map: np.ndarray       # (51,) int32
    om_w7: np.ndarray              # (7,) float64
    om_y7: np.ndarray              # (7,) float64
    k9_eff_scratch: np.ndarray     # (9, 4) float64
    i64: np.ndarray                # (8,) int64
    u8: np.ndarray                 # (16,) uint8


def _make_skeleton_state_with_comp_soa(comp_soa: Optional[TrackerSoA] = None) -> tuple[SkeletonState, TrackerSoA]:
    """Allocate a clean C-contiguous SkeletonState backed by an 11-slot computed TrackerSoA."""
    csoa = make_tracker_soa(N_COMP_TOTAL) if comp_soa is None else comp_soa
    bone_local_rot = np.zeros((N_BONES, 4), dtype=np.float64); bone_local_rot[:, 0] = 1.0
    bone_rot_offset = np.zeros((N_BONES, 4), dtype=np.float64); bone_rot_offset[:, 0] = 1.0
    bone_global_rot = np.zeros((N_BONES, 4), dtype=np.float64); bone_global_rot[:, 0] = 1.0
    ctype, cparams = build_default_constraints()
    parent, attach, order, n_head = build_topology(False, False)
    i64 = np.zeros(N_SKEL_I64, dtype=np.int64)
    i64[I_N_HEAD_BONES] = int(n_head)
    u8 = np.zeros(N_SKEL_U8, dtype=np.uint8)
    u8[U_ENFORCE_C] = np.uint8(TOGGLE_DEFAULTS[10])
    state = SkeletonState(
        bone_local_rot=bone_local_rot,
        bone_rot_offset=bone_rot_offset,
        bone_global_rot=bone_global_rot,
        bone_head=np.zeros((N_BONES, 3), dtype=np.float64),
        bone_tail=np.zeros((N_BONES, 3), dtype=np.float64),
        bone_local_pos=np.zeros((N_BONES, 3), dtype=np.float64),
        bone_len=np.zeros(N_BONES, dtype=np.float64),
        bone_parent=np.ascontiguousarray(parent, dtype=np.int32),
        bone_order=np.ascontiguousarray(order, dtype=np.int32),
        bone_attach=np.ascontiguousarray(attach, dtype=np.int8),
        bone_ctype=np.ascontiguousarray(ctype, dtype=np.int8),
        bone_is_uc=np.ascontiguousarray(BONE_IS_UPPER_CHEST.copy(), dtype=np.bool_),
        cparams=np.ascontiguousarray(cparams, dtype=np.float64),
        pre_spine_rot=np.zeros((12, 4), dtype=np.float64),
        pre_arm_rot=np.zeros((12, 4), dtype=np.float64),
        spine_save_idx=np.ascontiguousarray(SPINE_LOWER_BONES_12.copy(), dtype=np.int32),
        corr_idx=np.zeros(N_BONES, dtype=np.int32),
        corr_delta=np.zeros((N_BONES, 4), dtype=np.float64),
        comp_pos=csoa.pos[:N_COMP_LOWER],
        comp_rot=csoa.rot[:N_COMP_LOWER],
        comp_extra_pos=csoa.pos[N_COMP_LOWER:],
        comp_extra_rot=csoa.rot[N_COMP_LOWER:],
        comp_raw_rot=csoa.raw_rot,
        comp_vel=csoa.vel,
        comp_prev_pos=csoa.vel_prev_pos,
        comp_prev_ns=csoa.vel_prev_ns,
        comp_last_ns=csoa.last_ns,
        comp_prev_nom_ns=csoa.prev_nom_ns,
        comp_last_upd_ms=csoa.last_upd_ms,
        comp_nom_ms=csoa.nom_dt_ms,
        comp_present=np.ones(N_COMP_TOTAL, dtype=np.uint8),
        offsets=OFFSET_DEFAULTS.copy(),
        values=VALUE_DEFAULTS.copy(),
        toggles=TOGGLE_DEFAULTS.copy(),
        pos_slot_map=np.full(51, -1, dtype=np.int32),
        om_w7=np.ones(_NUM_OM_SLOTS, dtype=np.float64),
        om_y7=np.zeros(_NUM_OM_SLOTS, dtype=np.float64),
        k9_eff_scratch=np.zeros((9, 4), dtype=np.float64),
        i64=i64,
        u8=u8,
    )
    return state, csoa


def make_skeleton_state() -> SkeletonState:
    """Allocate a standalone C-contiguous SkeletonState for @njit pipelines."""
    state, _ = _make_skeleton_state_with_comp_soa()
    compute_all_node_offsets_njit(state.offsets, False, False, False, state.bone_len, state.bone_rot_offset)
    return state


@njit(nogil=True, cache=True)
def _proj_y_unit_s(w: float, x: float, y: float, z: float):
    m = math.sqrt(w * w + y * y)
    return (0.0, 0.0, 0.0, 0.0) if m == 0.0 else (w / m, 0.0, y / m, 0.0)


@njit(nogil=True, cache=True)
def _qinterp_q_s(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float, t: float):
    if t == 0.0:
        return aw, ax, ay, az
    if t == 1.0:
        return bw, bx, by, bz
    if t < 0.5:
        iw, ix, iy, iz = qinv_s(aw, ax, ay, az)
        dw, dx, dy, dz = qmul_s(bw, bx, by, bz, iw, ix, iy, iz)
        pw, px, py, pz = qpow_s(dw, dx, dy, dz, t)
        return qmul_s(pw, px, py, pz, aw, ax, ay, az)
    iw, ix, iy, iz = qinv_s(bw, bx, by, bz)
    dw, dx, dy, dz = qmul_s(aw, ax, ay, az, iw, ix, iy, iz)
    pw, px, py, pz = qpow_s(dw, dx, dy, dz, 1.0 - t)
    return qmul_s(pw, px, py, pz, bw, bx, by, bz)


@njit(nogil=True, cache=True)
def extended_knee_yaw_roll_njit(kw: float, kx: float, ky: float, kz: float, aw: float, ax: float, ay: float, az: float):
    klsq = kw * kw + kx * kx + ky * ky + kz * kz
    if klsq == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    rw, rx, ry, rz = qmul_s(kw / klsq, -kx / klsq, -ky / klsq, -kz / klsq, aw, ax, ay, az)
    krw, krx, kry, krz = qmul_s(kw, kx, ky, kz, rw, rx, ry, rz)
    cx = -rx
    return qnorm_s(krw * rw - krx * cx, krx * rw + krw * cx, kry * rw + krz * cx, krz * rw - kry * cx)


@njit(nogil=True, cache=True)
def extended_pelvis_yaw_roll_njit(
    lw: float, lx: float, ly: float, lz: float,
    rw0: float, rx0: float, ry0: float, rz0: float,
    hw: float, hx: float, hy: float, hz: float,
):
    if (rw0 * lw + rx0 * lx + ry0 * ly + rz0 * lz) < 0.0:
        aw, ax, ay, az = lw - rw0, lx - rx0, ly - ry0, lz - rz0
    else:
        aw, ax, ay, az = lw + rw0, lx + rx0, ly + ry0, lz + rz0
    hlsq = hw * hw + hx * hx + hy * hy + hz * hz
    if hlsq == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    rw, rx, ry, rz = qmul_s(hw / hlsq, -hx / hlsq, -hy / hlsq, -hz / hlsq, aw, ax, ay, az)
    hrw, hrx, hry, hrz = qmul_s(hw, hx, hy, hz, rw, rx, ry, rz)
    cx = -rx
    return qnorm_s(hrw * rw - hrx * cx, hrx * rw + hrw * cx, hry * rw + hrz * cx, hrz * rw - hry * cx)


@njit(nogil=True, cache=True)
def _apply_slot_yaw_mount_impl(
    w: float, x: float, y: float, z: float,
    slot: int, yaw_slot: int, use_ah_yaw: bool,
    yaw_w7: np.ndarray, yaw_y7: np.ndarray,
    om_mask: int, om_w7: np.ndarray, om_y7: np.ndarray, damped: bool,
):
    if 0 <= slot < _NUM_OM_SLOTS and (om_mask & (1 << slot)) != 0:
        mw, my = np.float64(om_w7[slot]), np.float64(om_y7[slot])
        tw, tx, ty, tz = w * mw - y * my, x * mw - z * my, y * mw + w * my, z * mw + x * my
        n2 = tw * tw + tx * tx + ty * ty + tz * tz
        inv = (1.0 / math.sqrt(n2)) if n2 > 1e-24 else 1.0
        w, x, y, z = tw * inv, tx * inv, ty * inv, tz * inv
    if (not damped) and use_ah_yaw and 0 <= yaw_slot < yaw_w7.shape[0]:
        yw, yy = np.float64(yaw_w7[yaw_slot]), np.float64(yaw_y7[yaw_slot])
        if yw != 1.0 or yy != 0.0:
            tw, tx, ty, tz = yw * w - yy * y, yw * x + yy * z, yw * y + yy * w, yw * z - yy * x
            n2 = tw * tw + tx * tx + ty * ty + tz * tz
            inv = (1.0 / math.sqrt(n2)) if n2 > 1e-24 else 1.0
            w, x, y, z = tw * inv, tx * inv, ty * inv, tz * inv
    return w, x, y, z


@register_jitable
def _apply_slot_yaw_mount_njit(
    w: float, x: float, y: float, z: float,
    slot: int, yaw_slot: int, use_ah_yaw: bool,
    yaw_w7: np.ndarray, yaw_y7: np.ndarray,
    om_mask: int, om_w7: np.ndarray, om_y7: np.ndarray, damped: bool,
):
    return _apply_slot_yaw_mount_impl(
        w, x, y, z,
        int(slot), int(yaw_slot), bool(use_ah_yaw),
        yaw_w7, yaw_y7,
        int(om_mask), om_w7, om_y7, bool(damped),
    )


@njit(nogil=True, cache=True)
def _set_off_b_impl(b: int, vx: float, vy: float, vz: float, blen: np.ndarray, roff: np.ndarray) -> None:
    length, rw, rx, ry, rz = quat_from_neg_y_to_njit(vx, vy, vz)
    blen[b] = length
    roff[b, 0], roff[b, 1], roff[b, 2], roff[b, 3] = rw, rx, ry, rz


@register_jitable
def _set_off_b(b: int, vx: float, vy: float, vz: float, blen: np.ndarray, roff: np.ndarray) -> None:
    _set_off_b_impl(int(b), vx, vy, vz, blen, roff)


@njit(nogil=True, cache=True)
def compute_all_node_offsets_njit(
    o: np.ndarray, head_has_pos_rot: bool, left_ctrl: bool, right_ctrl: bool,
    blen: np.ndarray, roff: np.ndarray,
) -> None:
    for i in range(N_BONES):
        blen[i] = 0.0
        roff[i, 0], roff[i, 1], roff[i, 2], roff[i, 3] = 1.0, 0.0, 0.0, 0.0
    if head_has_pos_rot:
        _set_off_b(0, 0.0, 0.0, o[0], blen, roff)
        _set_off_b(2, 0.0, -o[1], 0.0, blen, roff)
    _set_off_b(3, 0.0, -o[2], 0.0, blen, roff)
    _set_off_b(4, 0.0, -o[4] - o[3], -o[13], blen, roff)
    _set_off_b(5, 0.0, -o[3], 0.0, blen, roff)
    _set_off_b(6, 0.0, -o[5], 0.0, blen, roff)
    _set_off_b(7, 0.0, -o[6], 0.0, blen, roff)
    _set_off_b(8, 0.0, -o[7], -o[13], blen, roff)
    _set_off_b(9, -o[8] * 0.5, 0.0, 0.0, blen, roff)
    _set_off_b(10, o[8] * 0.5, 0.0, 0.0, blen, roff)
    _set_off_b(11, 0.0, -o[9], 0.0, blen, roff)
    _set_off_b(12, 0.0, -o[9], 0.0, blen, roff)
    for b in (13, 14, 19, 20):
        _set_off_b(b, 0.0, 0.0, -o[13], blen, roff)
    _set_off_b(15, 0.0, -o[10], -o[12], blen, roff)
    _set_off_b(16, 0.0, -o[10], -o[12], blen, roff)
    _set_off_b(17, 0.0, 0.0, -o[11], blen, roff)
    _set_off_b(18, 0.0, 0.0, -o[11], blen, roff)
    _set_off_b(27, -o[15] * 0.5, -o[14], 0.0, blen, roff)
    _set_off_b(28, o[15] * 0.5, -o[14], 0.0, blen, roff)
    _set_off_b(25, 0.0, -o[16], 0.0, blen, roff)
    _set_off_b(26, 0.0, -o[16], 0.0, blen, roff)
    ls = -1.0 if left_ctrl else 1.0
    rs = -1.0 if right_ctrl else 1.0
    _set_off_b(21, 0.0, -o[17] * ls, 0.0, blen, roff)
    _set_off_b(22, 0.0, -o[17] * rs, 0.0, blen, roff)
    _set_off_b(23, 0.0, -o[20], 0.0, blen, roff)
    _set_off_b(24, 0.0, -o[20], 0.0, blen, roff)
    _set_off_b(31, 0.0, -o[18] * ls, -o[19] * ls, blen, roff)
    _set_off_b(32, 0.0, -o[18] * rs, -o[19] * rs, blen, roff)
    hy = o[18]
    scales = (0.2, 0.25, 0.3, 0.28, 0.2)
    ratios = (2.3, 1.3, 1.0)
    for side_base in (35, 50):
        for f_i in range(5):
            unit = (hy * scales[f_i] * 3.0) / _PHALANX_SUM
            for seg in range(3):
                sy = unit * ratios[seg]
                _set_off_b(side_base + f_i * 3 + seg, 0.0, -sy, -(sy * 0.5) if f_i == 0 else 0.0, blen, roff)


_BASE_TOPO_LINKS = np.array(
    (
        (0, 2), (2, 3), (3, 5), (5, 6), (6, 7), (7, 9), (7, 10),
        (9, 11), (10, 12), (11, 15), (12, 16), (15, 17), (16, 18),
        (2, 1), (3, 4), (7, 8), (11, 13), (12, 14), (17, 19), (18, 20),
    ),
    dtype=np.int32,
)
_L_ARM_PRE_LINKS = np.array(((2, 29), (29, 27), (27, 25)), dtype=np.int32)
_L_ARM_CTRL_LINKS = np.array(((33, 31), (31, 21), (21, 23)), dtype=np.int32)
_L_ARM_NOCTRL_LINKS = np.array(((25, 21), (25, 23), (21, 31), (31, 33)), dtype=np.int32)
_R_ARM_PRE_LINKS = np.array(((2, 30), (30, 28), (28, 26)), dtype=np.int32)
_R_ARM_CTRL_LINKS = np.array(((34, 32), (32, 22), (22, 24)), dtype=np.int32)
_R_ARM_NOCTRL_LINKS = np.array(((26, 22), (26, 24), (22, 32), (32, 34)), dtype=np.int32)


@njit(nogil=True, cache=True)
def _link_topo_impl(p: int, c: int, parent: np.ndarray, attach: np.ndarray, ch: np.ndarray, cnt: np.ndarray) -> None:
    parent[c] = p
    attach[c] = np.int8(1)
    k = cnt[p]
    ch[p, k] = c
    cnt[p] = k + 1


@register_jitable
def _link_topo(p: int, c: int, parent: np.ndarray, attach: np.ndarray, ch: np.ndarray, cnt: np.ndarray) -> None:
    _link_topo_impl(np.int64(p), np.int64(c), parent, attach, ch, cnt)


@njit(nogil=True, cache=True)
def skel_rebuild_topology_njit(skel: SkeletonState, left_ctrl: bool, right_ctrl: bool) -> None:
    """Rebuild bone_parent, bone_attach, bone_order, and n_head_bones in-place matching bone.build_topology."""
    parent = skel.bone_parent
    attach = skel.bone_attach
    order = skel.bone_order
    for i in range(N_BONES):
        parent[i] = -1
        attach[i] = np.int8(0)
    ch = np.empty((N_BONES, 8), dtype=np.int32)
    cnt = np.zeros(N_BONES, dtype=np.int32)

    # BASE_SKELETON_LINKS (exact order from bone.py)
    for i in range(_BASE_TOPO_LINKS.shape[0]):
        _link_topo(_BASE_TOPO_LINKS[i, 0], _BASE_TOPO_LINKS[i, 1], parent, attach, ch, cnt)

    roots = np.empty(3, dtype=np.int32)
    roots[0] = 0
    n_roots = 1

    # Left arm (29, 27, 25, 21, 23, 31, 33, 35)
    for i in range(_L_ARM_PRE_LINKS.shape[0]):
        _link_topo(_L_ARM_PRE_LINKS[i, 0], _L_ARM_PRE_LINKS[i, 1], parent, attach, ch, cnt)
    if left_ctrl:
        roots[n_roots] = 33
        n_roots += 1
        for i in range(_L_ARM_CTRL_LINKS.shape[0]):
            _link_topo(_L_ARM_CTRL_LINKS[i, 0], _L_ARM_CTRL_LINKS[i, 1], parent, attach, ch, cnt)
    else:
        for i in range(_L_ARM_NOCTRL_LINKS.shape[0]):
            _link_topo(_L_ARM_NOCTRL_LINKS[i, 0], _L_ARM_NOCTRL_LINKS[i, 1], parent, attach, ch, cnt)
    for k in range(0, 15, 3):
        _link_topo(31, 35 + k, parent, attach, ch, cnt)
        _link_topo(35 + k, 36 + k, parent, attach, ch, cnt)
        _link_topo(36 + k, 37 + k, parent, attach, ch, cnt)

    # Right arm (30, 28, 26, 22, 24, 32, 34, 50)
    for i in range(_R_ARM_PRE_LINKS.shape[0]):
        _link_topo(_R_ARM_PRE_LINKS[i, 0], _R_ARM_PRE_LINKS[i, 1], parent, attach, ch, cnt)
    if right_ctrl:
        roots[n_roots] = 34
        n_roots += 1
        for i in range(_R_ARM_CTRL_LINKS.shape[0]):
            _link_topo(_R_ARM_CTRL_LINKS[i, 0], _R_ARM_CTRL_LINKS[i, 1], parent, attach, ch, cnt)
    else:
        for i in range(_R_ARM_NOCTRL_LINKS.shape[0]):
            _link_topo(_R_ARM_NOCTRL_LINKS[i, 0], _R_ARM_NOCTRL_LINKS[i, 1], parent, attach, ch, cnt)
    for k in range(0, 15, 3):
        _link_topo(32, 50 + k, parent, attach, ch, cnt)
        _link_topo(50 + k, 51 + k, parent, attach, ch, cnt)
        _link_topo(51 + k, 52 + k, parent, attach, ch, cnt)

    stack = np.empty(N_BONES, dtype=np.int32)
    pos = 0
    n_head = 0
    for r_i in range(n_roots):
        sp = 1
        stack[0] = roots[r_i]
        while sp > 0:
            sp -= 1
            u = stack[sp]
            order[pos] = u
            pos += 1
            c_n = cnt[u]
            for j in range(c_n - 1, -1, -1):
                stack[sp] = ch[u, j]
                sp += 1
        if r_i == 0:
            n_head = pos
    skel.i64[I_N_HEAD_BONES] = n_head
    skel.u8[U_ASSEMBLED_L_CTRL] = np.uint8(1 if left_ctrl else 0)
    skel.u8[U_ASSEMBLED_R_CTRL] = np.uint8(1 if right_ctrl else 0)


@njit(nogil=True, cache=True)
def skel_is_ctrl_arm_njit(skel: SkeletonState, trk: TrackerSoA, is_left: bool) -> bool:
    s = int(skel.pos_slot_map[17 if is_left else 18])
    if s < 0 or skel.toggles[3] != 0:
        return False
    f = int(trk.flags[s])
    return ((f & F_POS) != 0) and ((f & F_SEND) != 0)


@njit(nogil=True, cache=True)
def skel_resolve_waist_slot_njit(skel: SkeletonState) -> int:
    """Stock-FK waist slot priority: waist -> chest -> hip -> upperChest."""
    psm = skel.pos_slot_map
    if psm[5] >= 0:
        return 1 if psm[6] >= 0 else 0
    if psm[4] >= 0:
        return 2
    if psm[6] >= 0:
        return 0
    return 2 if psm[3] >= 0 else 0


@njit(nogil=True, cache=True)
def skel_sync_tracker_flags_njit(skel: SkeletonState) -> None:
    """Recompute cached presence flags and stock-FK waist/hip slot indices from pos_slot_map."""
    psm = skel.pos_slot_map
    u8 = skel.u8
    has_spine = (psm[3] >= 0) or (psm[4] >= 0) or (psm[5] >= 0) or (psm[6] >= 0)
    has_knees = (psm[7] >= 0) and (psm[8] >= 0)
    has_waist = psm[5] >= 0
    has_uc = psm[3] >= 0
    has_sep_w = (psm[5] >= 0) and (psm[6] >= 0)
    has_la = (psm[13] >= 0) or (psm[15] >= 0)
    has_ra = (psm[14] >= 0) or (psm[16] >= 0)
    has_lf = False
    for p in range(21, 36):
        if psm[p] >= 0:
            has_lf = True
            break
    has_rf = False
    for p in range(36, 51):
        if psm[p] >= 0:
            has_rf = True
            break
    u8[U_HAS_SPINE] = np.uint8(1 if has_spine else 0)
    u8[U_HAS_KNEES] = np.uint8(1 if has_knees else 0)
    u8[U_HAS_WAIST] = np.uint8(1 if has_waist else 0)
    u8[U_HAS_UPPER_CHEST] = np.uint8(1 if has_uc else 0)
    u8[U_HAS_SEPARATE_WAIST] = np.uint8(1 if has_sep_w else 0)
    u8[U_HAS_LEFT_ARM] = np.uint8(1 if has_la else 0)
    u8[U_HAS_RIGHT_ARM] = np.uint8(1 if has_ra else 0)
    u8[U_HAS_LEFT_FINGERS] = np.uint8(1 if has_lf else 0)
    u8[U_HAS_RIGHT_FINGERS] = np.uint8(1 if has_rf else 0)
    u8[U_ENFORCE_C] = np.uint8(1 if skel.toggles[10] != 0 else 0)
    skel.i64[I_WAIST_SLOT] = skel_resolve_waist_slot_njit(skel)
    if psm[6] >= 0 or psm[5] >= 0:
        skel.i64[I_HIP_SLOT] = 0
    elif psm[4] >= 0 or psm[3] >= 0:
        skel.i64[I_HIP_SLOT] = 2
    else:
        skel.i64[I_HIP_SLOT] = 0


@njit(nogil=True, cache=True)
def _first_slot4(a: int, b: int, c: int, d: int) -> int:
    if a >= 0: return a
    if b >= 0: return b
    if c >= 0: return c
    return d


@njit(nogil=True, cache=True)
def _first_slot5(a: int, b: int, c: int, d: int, e: int) -> int:
    if a >= 0: return a
    if b >= 0: return b
    if c >= 0: return c
    if d >= 0: return d
    return e


@njit(nogil=True, cache=True)
def _resolve_slot_impl(
    trk: TrackerSoA, t_slot: int, slot: int, yslot: int,
    use_ah: bool, yw7: np.ndarray, yy7: np.ndarray,
    k9_damped_mask: int, k9_eff: np.ndarray,
    om_mask: int, om_w7: np.ndarray, om_y7: np.ndarray,
):
    damped = (0 <= slot < 9) and ((k9_damped_mask & (1 << slot)) != 0)
    if damped:
        w = np.float64(k9_eff[slot, 0])
        x = np.float64(k9_eff[slot, 1])
        y = np.float64(k9_eff[slot, 2])
        z = np.float64(k9_eff[slot, 3])
    else:
        if t_slot < 0:
            return 1.0, 0.0, 0.0, 0.0
        w, x, y, z = tracker_get_adjusted_rot_s_njit(trk, t_slot)
    return _apply_slot_yaw_mount_njit(w, x, y, z, slot, yslot, use_ah, yw7, yy7, om_mask, om_w7, om_y7, damped)


@register_jitable
def _resolve_slot_njit(
    trk: TrackerSoA, t_slot: int, slot: int, yslot: int,
    use_ah: bool, yw7: np.ndarray, yy7: np.ndarray,
    k9_damped_mask: int, k9_eff: np.ndarray,
    om_mask: int, om_w7: np.ndarray, om_y7: np.ndarray,
):
    return _resolve_slot_impl(
        trk, int(t_slot), int(slot), int(yslot),
        bool(use_ah), yw7, yy7,
        int(k9_damped_mask), k9_eff,
        int(om_mask), om_w7, om_y7,
    )


@njit(nogil=True, cache=True)
def _apply_extended_spine_pelvis_njit(
    skel: SkeletonState, trk: TrackerSoA,
    use_ah: bool, yw7: np.ndarray, yy7: np.ndarray,
    k9_damped_mask: int, k9_eff: np.ndarray,
    om_mask: int, om_w7: np.ndarray, om_y7: np.ndarray, pre_ah: bool,
) -> None:
    psm = skel.pos_slot_map
    t = skel.toggles
    v = skel.values
    lrot = skel.bone_local_rot
    roff = skel.bone_rot_offset
    lu, ru, wa, hi, ch, uch = int(psm[7]), int(psm[8]), int(psm[5]), int(psm[6]), int(psm[4]), int(psm[3])
    has_spine = skel.u8[U_HAS_SPINE] != 0
    has_knees = skel.u8[U_HAS_KNEES] != 0

    if lu >= 0:
        lw, lx, ly, lz = _resolve_slot_njit(trk, lu, 3, 3, use_ah, yw7, yy7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7)
    else:
        lw, lx, ly, lz = 1.0, 0.0, 0.0, 0.0
    if ru >= 0:
        rw, rx, ry, rz = _resolve_slot_njit(trk, ru, 4, 4, use_ah, yw7, yy7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7)
    else:
        rw, rx, ry, rz = 1.0, 0.0, 0.0, 0.0

    hip_recomp = False
    if t[0] != 0 and has_spine:
        if wa < 0:
            chest = ch if ch >= 0 else uch
            if chest >= 0:
                cw, cx, cy, cz = _resolve_slot_njit(trk, chest, 2, 2, use_ah, yw7, yy7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7)
                if hi >= 0:
                    hw, hx, hy, hz = _resolve_slot_njit(trk, hi, 0, 0, use_ah, yw7, yy7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7)
                    qw, qx, qy, qz = qinterp_r_s(cw, cx, cy, cz, hw, hx, hy, hz, v[0])
                    set_bone_rot_njit(lrot, roff, 6, qw, qx, qy, qz)
                elif has_knees:
                    aw, ax, ay, az = qlerp_r_s(lw, lx, ly, lz, rw, rx, ry, rz, 0.5)
                    iw, ix, iy, iz = qinterp_r_s(cw, cx, cy, cz, aw, ax, ay, az, v[1])
                    qw, qx, qy, qz = qnorm_s(iw, ix, iy, iz)
                    set_bone_rot_njit(lrot, roff, 6, qw, qx, qy, qz)
        if hi < 0 and has_knees:
            aw, ax, ay, az = qlerp_r_s(lw, lx, ly, lz, rw, rx, ry, rz, 0.5)
            if wa >= 0:
                ww, wx, wy, wz = _resolve_slot_njit(trk, wa, 0, 1, use_ah, yw7, yy7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7)
                iw, ix, iy, iz = qinterp_r_s(ww, wx, wy, wz, aw, ax, ay, az, v[3])
                qw, qx, qy, qz = qnorm_s(iw, ix, iy, iz)
                set_bone_rot_njit(lrot, roff, 7, qw, qx, qy, qz)
                set_bone_rot_njit(lrot, roff, 8, qw, qx, qy, qz)
                hip_recomp = True
            else:
                chest = ch if ch >= 0 else uch
                if chest >= 0:
                    cw, cx, cy, cz = _resolve_slot_njit(trk, chest, 2, 2, use_ah, yw7, yy7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7)
                    iw, ix, iy, iz = qinterp_r_s(cw, cx, cy, cz, aw, ax, ay, az, v[2])
                    qw, qx, qy, qz = qnorm_s(iw, ix, iy, iz)
                    set_bone_rot_njit(lrot, roff, 7, qw, qx, qy, qz)
                    set_bone_rot_njit(lrot, roff, 8, qw, qx, qy, qz)
                    hip_recomp = True

    if t[1] != 0 and has_knees and hi < 0:
        hlw, hlx, hly, hlz = lrot[7, 0], lrot[7, 1], lrot[7, 2], lrot[7, 3]
        how, hox, hoy, hoz = roff[7, 0], roff[7, 1], roff[7, 2], roff[7, 3]
        if pre_ah:
            hw, hx, hy, hz = hlw, hlx, hly, hlz
        elif hip_recomp or (not has_spine):
            iow, iox, ioy, ioz = qinv_s(how, hox, hoy, hoz)
            mw, mx, my, mz = qmul_s(hlw, hlx, hly, hlz, iow, iox, ioy, ioz)
            hw, hx, hy, hz = qnorm_s(mw, mx, my, mz)
        else:
            base_s = wa if wa >= 0 else (ch if ch >= 0 else uch)
            if base_s >= 0:
                is_w = base_s == wa
                hw, hx, hy, hz = _resolve_slot_njit(
                    trk, base_s, 0 if is_w else 2, 1 if is_w else 2,
                    use_ah, yw7, yy7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7,
                )
            else:
                iow, iox, ioy, ioz = qinv_s(how, hox, hoy, hoz)
                mw, mx, my, mz = qmul_s(hlw, hlx, hly, hlz, iow, iox, ioy, ioz)
                hw, hx, hy, hz = qnorm_s(mw, mx, my, mz)
        ew, ex, ey, ez = extended_pelvis_yaw_roll_njit(lw, lx, ly, lz, rw, rx, ry, rz, hw, hx, hy, hz)
        if ew == 0.0 and ex == 0.0 and ey == 0.0 and ez == 0.0:
            ew = 1.0
        qw, qx, qy, qz = qinterp_r_s(hw, hx, hy, hz, ew, ex, ey, ez, v[4])
        set_bone_rot_njit(lrot, roff, 7, qw, qx, qy, qz)
        set_bone_rot_njit(lrot, roff, 8, qw, qx, qy, qz)
        hip_recomp = True

    if pre_ah or hip_recomp:
        hlw, hlx, hly, hlz = lrot[7, 0], lrot[7, 1], lrot[7, 2], lrot[7, 3]
        set_bone_rot_njit(lrot, roff, 9, hlw, hlx, hly, hlz)
        set_bone_rot_njit(lrot, roff, 10, hlw, hlx, hly, hlz)


@njit(nogil=True, cache=True)
def _apply_extended_knee_impl(
    skel: SkeletonState, trk: TrackerSoA,
    ul_b: int, kt_b: int, ul_t: int, ll_t: int, u_s: int, l_s: int,
    use_ah: bool, yw7: np.ndarray, yy7: np.ndarray,
    k9_damped_mask: int, k9_eff: np.ndarray,
    om_mask: int, om_w7: np.ndarray, om_y7: np.ndarray, only_rot: bool,
) -> None:
    if skel.toggles[2] == 0 or ul_t < 0 or ll_t < 0:
        return
    if only_rot:
        ah_rot = use_ah and (yw7[u_s] != 1.0 or yy7[u_s] != 0.0 or yw7[l_s] != 1.0 or yy7[l_s] != 0.0)
        bit_ul = (1 << u_s) | (1 << l_s)
        if not (ah_rot or ((om_mask & bit_ul) != 0) or ((k9_damped_mask & bit_ul) != 0)):
            return
    uw, ux, uy, uz = _resolve_slot_njit(trk, ul_t, u_s, u_s, use_ah, yw7, yy7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7)
    lw, lx, ly, lz = _resolve_slot_njit(trk, ll_t, l_s, l_s, use_ah, yw7, yy7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7)
    ew, ex, ey, ez = extended_knee_yaw_roll_njit(uw, ux, uy, uz, lw, lx, ly, lz)
    lrot, roff, vals = skel.bone_local_rot, skel.bone_rot_offset, skel.values
    q0w, q0x, q0y, q0z = qinterp_r_s(uw, ux, uy, uz, ew, ex, ey, ez, vals[6])
    q1w, q1x, q1y, q1z = qinterp_r_s(uw, ux, uy, uz, ew, ex, ey, ez, vals[5])
    set_bone_rot_njit(lrot, roff, ul_b, q0w, q0x, q0y, q0z)
    set_bone_rot_njit(lrot, roff, kt_b, q1w, q1x, q1y, q1z)


@register_jitable
def _apply_extended_knee_njit(
    skel: SkeletonState, trk: TrackerSoA,
    ul_b: int, kt_b: int, ul_t: int, ll_t: int, u_s: int, l_s: int,
    use_ah: bool, yw7: np.ndarray, yy7: np.ndarray,
    k9_damped_mask: int, k9_eff: np.ndarray,
    om_mask: int, om_w7: np.ndarray, om_y7: np.ndarray, only_rot: bool,
) -> None:
    _apply_extended_knee_impl(
        skel, trk,
        int(ul_b), int(kt_b), int(ul_t), int(ll_t), int(u_s), int(l_s),
        bool(use_ah), yw7, yy7,
        int(k9_damped_mask), k9_eff,
        int(om_mask), om_w7, om_y7, bool(only_rot),
    )


@njit(nogil=True, cache=True)
def _update_leg_njit(
    skel: SkeletonState, trk: TrackerSoA,
    ul_b: int, kt_b: int, ll_b: int, f_b: int, ft_b: int,
    ul_t: int, ll_t: int, f_t: int,
) -> None:
    lrot, roff = skel.bone_local_rot, skel.bone_rot_offset
    if ul_t >= 0:
        qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, ul_t)
    else:
        qw, qx, qy, qz = _proj_y_unit_s(lrot[7, 0], lrot[7, 1], lrot[7, 2], lrot[7, 3])
    set_bone_rot_njit(lrot, roff, ul_b, qw, qx, qy, qz)
    set_bone_rot_njit(lrot, roff, kt_b, qw, qx, qy, qz)
    if ll_t >= 0:
        qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, ll_t)
    else:
        qw, qx, qy, qz = _proj_y_unit_s(qw, qx, qy, qz)
    set_bone_rot_njit(lrot, roff, ll_b, qw, qx, qy, qz)
    if f_t >= 0:
        qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, f_t)
    set_bone_rot_njit(lrot, roff, f_b, qw, qx, qy, qz)
    set_bone_rot_njit(lrot, roff, ft_b, qw, qx, qy, qz)
    _apply_extended_knee_njit(
        skel, trk, ul_b, kt_b, ul_t, ll_t, -1, -1,
        False, skel.om_w7, skel.om_y7, 0, skel.k9_eff_scratch, 0, skel.om_w7, skel.om_y7, False,
    )


@njit(nogil=True, cache=True)
def _update_arm_njit(
    skel: SkeletonState, trk: TrackerSoA, from_ctrl: bool,
    us_b: int, sh_b: int, ua_b: int, el_b: int, la_b: int, ha_b: int, ht_b: int,
    sh_t: int, ua_t: int, la_t: int, ha_t: int,
) -> None:
    lrot, roff = skel.bone_local_rot, skel.bone_rot_offset
    if from_ctrl:
        if ha_t >= 0:
            skel.bone_local_pos[ht_b, 0] = trk.pos[ha_t, 0]
            skel.bone_local_pos[ht_b, 1] = trk.pos[ha_t, 1]
            skel.bone_local_pos[ht_b, 2] = trk.pos[ha_t, 2]
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, ha_t)
            set_bone_rot_njit(lrot, roff, ht_b, qw, qx, qy, qz)
            set_bone_rot_njit(lrot, roff, ha_b, qw, qx, qy, qz)
        tr = la_t if la_t >= 0 else ua_t
        if tr >= 0:
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, tr)
        else:
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        set_bone_rot_njit(lrot, roff, la_b, qw, qx, qy, qz)
        tr = ua_t if ua_t >= 0 else la_t
        if tr >= 0:
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, tr)
        else:
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        set_bone_rot_njit(lrot, roff, el_b, qw, qx, qy, qz)
        return

    uqw, uqx, uqy, uqz = lrot[3, 0], lrot[3, 1], lrot[3, 2], lrot[3, 3]
    set_bone_rot_njit(lrot, roff, us_b, uqw, uqx, uqy, uqz)
    if sh_t >= 0:
        qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, sh_t)
    else:
        qw, qx, qy, qz = uqw, uqx, uqy, uqz
    set_bone_rot_njit(lrot, roff, sh_b, qw, qx, qy, qz)
    if ua_t >= 0 or la_t >= 0:
        tr = ua_t if ua_t >= 0 else la_t
        if tr >= 0:
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, tr)
        set_bone_rot_njit(lrot, roff, ua_b, qw, qx, qy, qz)
        set_bone_rot_njit(lrot, roff, el_b, qw, qx, qy, qz)
        tr = la_t if la_t >= 0 else ua_t
        if tr >= 0:
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, tr)
        set_bone_rot_njit(lrot, roff, la_b, qw, qx, qy, qz)
    else:
        qw, qx, qy, qz = uqw, uqx, uqy, uqz
        set_bone_rot_njit(lrot, roff, ua_b, qw, qx, qy, qz)
        set_bone_rot_njit(lrot, roff, el_b, qw, qx, qy, qz)
        set_bone_rot_njit(lrot, roff, la_b, qw, qx, qy, qz)
    if ha_t >= 0:
        qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, ha_t)
    set_bone_rot_njit(lrot, roff, ha_b, qw, qx, qy, qz)
    set_bone_rot_njit(lrot, roff, ht_b, qw, qx, qy, qz)


@njit(nogil=True, cache=True)
def _update_fingers_njit(
    skel: SkeletonState, trk: TrackerSoA,
    ht_b: int, pos0: int, bone0: int, has_any: bool,
) -> None:
    lrot, roff = skel.bone_local_rot, skel.bone_rot_offset
    hw = skel.bone_global_rot[ht_b, 0]
    hx = skel.bone_global_rot[ht_b, 1]
    hy = skel.bone_global_rot[ht_b, 2]
    hz = skel.bone_global_rot[ht_b, 3]
    if not has_any:
        for k in range(15):
            set_bone_rot_njit(lrot, roff, bone0 + k, hw, hx, hy, hz)
        return
    psm = skel.pos_slot_map
    for k in range(0, 15, 3):
        b0, b1, b2 = bone0 + k, bone0 + k + 1, bone0 + k + 2
        t0, t1, t2 = int(psm[pos0 + k]), int(psm[pos0 + k + 1]), int(psm[pos0 + k + 2])
        if t0 < 0 and t1 < 0 and t2 < 0:
            set_bone_rot_njit(lrot, roff, b0, hw, hx, hy, hz)
            set_bone_rot_njit(lrot, roff, b1, hw, hx, hy, hz)
            set_bone_rot_njit(lrot, roff, b2, hw, hx, hy, hz)
            continue
        if t0 >= 0:
            rw, rx, ry, rz = tracker_get_adjusted_rot_s_njit(trk, t0)
            if trk.data_type[t0] != 0:
                rw, rx, ry, rz = qmul_s(hw, hx, hy, hz, rw, rx, ry, rz)
            set_bone_rot_njit(lrot, roff, b0, rw, rx, ry, rz)
            if t1 < 0:
                q1w, q1x, q1y, q1z = _qinterp_q_s(hw, hx, hy, hz, rw, rx, ry, rz, 2.12)
                set_bone_rot_njit(lrot, roff, b1, q1w, q1x, q1y, q1z)
            if t2 < 0:
                q2w, q2x, q2y, q2z = _qinterp_q_s(hw, hx, hy, hz, rw, rx, ry, rz, 3.03)
                set_bone_rot_njit(lrot, roff, b2, q2w, q2x, q2y, q2z)
        if t1 >= 0:
            rw, rx, ry, rz = tracker_get_adjusted_rot_s_njit(trk, t1)
            if trk.data_type[t1] != 0:
                rw, rx, ry, rz = qmul_s(hw, hx, hy, hz, rw, rx, ry, rz)
            if t0 < 0:
                q0w, q0x, q0y, q0z = _qinterp_q_s(hw, hx, hy, hz, rw, rx, ry, rz, 0.47)
                set_bone_rot_njit(lrot, roff, b0, q0w, q0x, q0y, q0z)
            set_bone_rot_njit(lrot, roff, b1, rw, rx, ry, rz)
            if t2 < 0:
                q2w, q2x, q2y, q2z = _qinterp_q_s(hw, hx, hy, hz, rw, rx, ry, rz, 1.43)
                set_bone_rot_njit(lrot, roff, b2, q2w, q2x, q2y, q2z)
        if t2 >= 0:
            rw, rx, ry, rz = tracker_get_adjusted_rot_s_njit(trk, t2)
            if trk.data_type[t2] != 0:
                rw, rx, ry, rz = qmul_s(hw, hx, hy, hz, rw, rx, ry, rz)
            if t0 < 0 and t1 < 0:
                q0w, q0x, q0y, q0z = _qinterp_q_s(hw, hx, hy, hz, rw, rx, ry, rz, 0.33)
                set_bone_rot_njit(lrot, roff, b0, q0w, q0x, q0y, q0z)
            if t1 < 0:
                q1w, q1x, q1y, q1z = _qinterp_q_s(hw, hx, hy, hz, rw, rx, ry, rz, 0.7)
                set_bone_rot_njit(lrot, roff, b1, q1w, q1x, q1y, q1z)
            set_bone_rot_njit(lrot, roff, b2, rw, rx, ry, rz)


@njit(nogil=True, cache=True)
def skel_update_transforms_njit(skel: SkeletonState, trk: TrackerSoA) -> None:
    """Update all 65 bone local transforms from TrackerSoA (HumanSkeleton.updateTransforms)."""
    skel.i64[I_PRE_ARM_MASK] = 0
    skel.u8[U_PRE_SPINE_SAVED] = np.uint8(0)
    skel.u8[U_ENFORCE_C] = np.uint8(1 if skel.toggles[10] != 0 else 0)

    lc = skel_is_ctrl_arm_njit(skel, trk, True)
    rc = skel_is_ctrl_arm_njit(skel, trk, False)
    if (skel.u8[U_ASSEMBLED_L_CTRL] != 0) != lc or (skel.u8[U_ASSEMBLED_R_CTRL] != 0) != rc:
        skel_rebuild_topology_njit(skel, lc, rc)
        h_s = int(skel.pos_slot_map[1])
        h_pr = (h_s >= 0) and ((int(trk.flags[h_s]) & F_POS) != 0) and ((int(trk.flags[h_s]) & F_ROT) != 0)
        compute_all_node_offsets_njit(skel.offsets, h_pr, lc, rc, skel.bone_len, skel.bone_rot_offset)

    psm = skel.pos_slot_map
    lrot, roff = skel.bone_local_rot, skel.bone_rot_offset

    # Head
    ht = int(psm[1])
    if ht >= 0:
        if (int(trk.flags[ht]) & F_POS) != 0:
            skel.bone_local_pos[0, 0] = trk.pos[ht, 0]
            skel.bone_local_pos[0, 1] = trk.pos[ht, 1]
            skel.bone_local_pos[0, 2] = trk.pos[ht, 2]
        qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, ht)
        set_bone_rot_njit(lrot, roff, 0, qw, qx, qy, qz)
        set_bone_rot_njit(lrot, roff, 1, qw, qx, qy, qz)
        nt = int(psm[2])
        if nt >= 0:
            nw, nx, ny, nz = tracker_get_adjusted_rot_s_njit(trk, nt)
            set_bone_rot_njit(lrot, roff, 2, nw, nx, ny, nz)
        else:
            set_bone_rot_njit(lrot, roff, 2, qw, qx, qy, qz)
    else:
        skel.bone_local_pos[0, 0], skel.bone_local_pos[0, 1], skel.bone_local_pos[0, 2] = 0.0, 0.0, 0.0
        tr = _first_slot5(int(psm[2]), int(psm[3]), int(psm[4]), int(psm[5]), int(psm[6]))
        if tr >= 0:
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, tr)
        else:
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        set_bone_rot_njit(lrot, roff, 0, qw, qx, qy, qz)
        set_bone_rot_njit(lrot, roff, 1, qw, qx, qy, qz)
        set_bone_rot_njit(lrot, roff, 2, qw, qx, qy, qz)

    if skel.u8[U_PAUSE_TRACKING] != 0:
        return

    # Spine (with exact HIP->WAIST dropout logic)
    uch, ch, wa, hi = int(psm[3]), int(psm[4]), int(psm[5]), int(psm[6])
    if skel.u8[U_HAS_SPINE] != 0:
        tr = _first_slot4(uch, ch, wa, hi)
        if tr >= 0:
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, tr)
            set_bone_rot_njit(lrot, roff, 3, qw, qx, qy, qz)
            set_bone_rot_njit(lrot, roff, 4, qw, qx, qy, qz)
        tr = _first_slot4(ch, uch, wa, hi)
        if tr >= 0:
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, tr)
            set_bone_rot_njit(lrot, roff, 5, qw, qx, qy, qz)
        tr = _first_slot4(wa, ch, hi, uch)
        if tr >= 0:
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, tr)
            set_bone_rot_njit(lrot, roff, 6, qw, qx, qy, qz)
        if hi >= 0 and ((int(trk.flags[hi]) & F_SEND) == 0) and wa >= 0 and ((int(trk.flags[wa]) & F_SEND) != 0):
            active_hip = wa
        else:
            active_hip = _first_slot4(hi, wa, ch, uch)
        if active_hip >= 0:
            qw, qx, qy, qz = tracker_get_adjusted_rot_s_njit(trk, active_hip)
            set_bone_rot_njit(lrot, roff, 7, qw, qx, qy, qz)
            set_bone_rot_njit(lrot, roff, 8, qw, qx, qy, qz)
    elif ht >= 0:
        g2 = skel.bone_global_rot
        qw, qx, qy, qz = _proj_y_unit_s(g2[2, 0], g2[2, 1], g2[2, 2], g2[2, 3])
        for b in range(3, 9):
            set_bone_rot_njit(lrot, roff, b, qw, qx, qy, qz)

    _apply_extended_spine_pelvis_njit(
        skel, trk, False, skel.om_w7, skel.om_y7, 0, skel.k9_eff_scratch, 0, skel.om_w7, skel.om_y7, True,
    )

    # Legs
    _update_leg_njit(skel, trk, 11, 13, 15, 17, 19, int(psm[7]), int(psm[9]), int(psm[11]))
    _update_leg_njit(skel, trk, 12, 14, 16, 18, 20, int(psm[8]), int(psm[10]), int(psm[12]))

    # Arms
    _update_arm_njit(skel, trk, lc, 29, 27, 25, 23, 21, 31, 33, int(psm[19]), int(psm[15]), int(psm[13]), int(psm[17]))
    _update_arm_njit(skel, trk, rc, 30, 28, 26, 24, 22, 32, 34, int(psm[20]), int(psm[16]), int(psm[14]), int(psm[18]))

    # Fingers
    _update_fingers_njit(skel, trk, 33, 21, 35, skel.u8[U_HAS_LEFT_FINGERS] != 0)
    _update_fingers_njit(skel, trk, 34, 36, 50, skel.u8[U_HAS_RIGHT_FINGERS] != 0)


@njit(nogil=True, cache=True)
def skel_recompute_post_ah_raw_njit(
    skel: SkeletonState, trk: TrackerSoA,
    use_ah: bool, yaw_w7: np.ndarray, yaw_y7: np.ndarray,
    k9_damped_mask: int, k9_eff: np.ndarray,
    om_mask: int, om_w7: np.ndarray, om_y7: np.ndarray,
) -> None:
    """Recompute extended spine/pelvis/knee models post-AH/K9/OM using precomputed masks & sin/cos."""
    if skel.u8[U_PAUSE_TRACKING] != 0:
        return
    psm = skel.pos_slot_map
    t = skel.toggles
    if skel.u8[U_HAS_SPINE] != 0 and (t[0] != 0 or t[1] != 0) and (psm[5] < 0 or psm[6] < 0):
        need_sp = ((om_mask & 0x1F) != 0) or ((k9_damped_mask & 0x1F) != 0)
        if (not need_sp) and use_ah:
            for s in range(5):
                if yaw_w7[s] != 1.0 or yaw_y7[s] != 0.0:
                    need_sp = True
                    break
        if need_sp:
            _apply_extended_spine_pelvis_njit(
                skel, trk, use_ah, yaw_w7, yaw_y7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7, False,
            )
    _apply_extended_knee_njit(
        skel, trk, 11, 13, int(psm[7]), int(psm[9]), 3, 5,
        use_ah, yaw_w7, yaw_y7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7, True,
    )
    _apply_extended_knee_njit(
        skel, trk, 12, 14, int(psm[8]), int(psm[10]), 4, 6,
        use_ah, yaw_w7, yaw_y7, k9_damped_mask, k9_eff, om_mask, om_w7, om_y7, True,
    )


@njit(nogil=True, cache=True)
def skel_recompute_post_ah_njit(
    skel: SkeletonState, trk: TrackerSoA,
    use_ah: bool, yaw_w7: np.ndarray, yaw_y7: np.ndarray,
    k9_eff: np.ndarray, om_off: np.ndarray,
) -> None:
    """Recompute extended models post-AH/K9/OM (CONTRACT_V3 Sec 2 entrypoint).

    Conventions:
    - k9_eff: float64 (9, 4) [w, x, y, z]; damped slots have norm2 > 0.5, undamped slots are [0, 0, 0, 0].
    - om_off: float64 (7,) applied mount offset in radians (online_mounting.sf[s, 3]; 0.0 = inactive).
      Compensated downstream by right-multiplying qrot_y(-om_off[s]) when abs(om_off[s]) > 1e-5.
    """
    if skel.u8[U_PAUSE_TRACKING] != 0:
        return
    k9_mask = 0
    if k9_eff.shape[0] >= 7:
        for s in range(7):
            w0, x0, y0, z0 = np.float64(k9_eff[s, 0]), np.float64(k9_eff[s, 1]), np.float64(k9_eff[s, 2]), np.float64(k9_eff[s, 3])
            if w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0 > 0.5:
                k9_mask |= (1 << s)
    om_mask = 0
    om_w7 = skel.om_w7
    om_y7 = skel.om_y7
    if om_off.shape[0] >= _NUM_OM_SLOTS:
        for s in range(_NUM_OM_SLOTS):
            off_rad = np.float64(om_off[s])
            if abs(off_rad) > 1e-5:
                rad = -off_rad
                om_w7[s] = math.cos(0.5 * rad)
                om_y7[s] = math.sin(0.5 * rad)
                om_mask |= (1 << s)
            else:
                om_w7[s] = 1.0
                om_y7[s] = 0.0
    else:
        for s in range(_NUM_OM_SLOTS):
            om_w7[s] = 1.0
            om_y7[s] = 0.0
    skel_recompute_post_ah_raw_njit(skel, trk, use_ah, yaw_w7, yaw_y7, k9_mask, k9_eff, om_mask, om_w7, om_y7)


@njit(nogil=True, cache=True)
def _save_pre_constraint_arms_njit(skel: SkeletonState) -> None:
    mask = 0
    psm = skel.pos_slot_map
    dst = skel.pre_arm_rot
    lr = skel.bone_local_rot
    # Left arm (base=0)
    if skel.u8[U_ASSEMBLED_L_CTRL] == 0:
        if psm[19] >= 0:
            dst[0, 0], dst[0, 1], dst[0, 2], dst[0, 3] = lr[27, 0], lr[27, 1], lr[27, 2], lr[27, 3]
            mask |= 1
        if psm[15] >= 0 or psm[13] >= 0:
            dst[1, 0], dst[1, 1], dst[1, 2], dst[1, 3] = lr[25, 0], lr[25, 1], lr[25, 2], lr[25, 3]
            dst[2, 0], dst[2, 1], dst[2, 2], dst[2, 3] = lr[21, 0], lr[21, 1], lr[21, 2], lr[21, 3]
            dst[3, 0], dst[3, 1], dst[3, 2], dst[3, 3] = lr[31, 0], lr[31, 1], lr[31, 2], lr[31, 3]
            mask |= (1 << 1) | (1 << 2) | (1 << 3)
        elif psm[17] >= 0:
            dst[3, 0], dst[3, 1], dst[3, 2], dst[3, 3] = lr[31, 0], lr[31, 1], lr[31, 2], lr[31, 3]
            mask |= (1 << 3)
    # Right arm (base=4)
    if skel.u8[U_ASSEMBLED_R_CTRL] == 0:
        if psm[20] >= 0:
            dst[4, 0], dst[4, 1], dst[4, 2], dst[4, 3] = lr[28, 0], lr[28, 1], lr[28, 2], lr[28, 3]
            mask |= (1 << 4)
        if psm[16] >= 0 or psm[14] >= 0:
            dst[5, 0], dst[5, 1], dst[5, 2], dst[5, 3] = lr[26, 0], lr[26, 1], lr[26, 2], lr[26, 3]
            dst[6, 0], dst[6, 1], dst[6, 2], dst[6, 3] = lr[22, 0], lr[22, 1], lr[22, 2], lr[22, 3]
            dst[7, 0], dst[7, 1], dst[7, 2], dst[7, 3] = lr[32, 0], lr[32, 1], lr[32, 2], lr[32, 3]
            mask |= (1 << 5) | (1 << 6) | (1 << 7)
        elif psm[18] >= 0:
            dst[7, 0], dst[7, 1], dst[7, 2], dst[7, 3] = lr[32, 0], lr[32, 1], lr[32, 2], lr[32, 3]
            mask |= (1 << 7)
    skel.i64[I_PRE_ARM_MASK] = mask


@njit(nogil=True, cache=True)
def skel_update_bones_njit(skel: SkeletonState) -> None:
    """Save pre-Pass-1 spine/arm rotations if constraints enabled, then run 65-bone FK propagation."""
    if skel.toggles[10] != 0:
        _save_pre_constraint_arms_njit(skel)
        copy_local_rots_njit(skel.bone_local_rot, skel.spine_save_idx, skel.pre_spine_rot)
        skel.u8[U_PRE_SPINE_SAVED] = np.uint8(1)
    else:
        skel.i64[I_PRE_ARM_MASK] = 0
        skel.u8[U_PRE_SPINE_SAVED] = np.uint8(0)
    fk_update_njit(
        skel.bone_order, 0, N_BONES, skel.bone_parent, skel.bone_attach,
        skel.bone_local_rot, skel.bone_global_rot, skel.bone_head,
        skel.bone_tail, skel.bone_local_pos, skel.bone_len,
    )


@njit(nogil=True, cache=True)
def skel_update_head_bones_njit(skel: SkeletonState) -> None:
    """Propagate FK over the head-rooted bone tree (0 .. n_head_bones)."""
    fk_update_njit(
        skel.bone_order, 0, int(skel.i64[I_N_HEAD_BONES]), skel.bone_parent, skel.bone_attach,
        skel.bone_local_rot, skel.bone_global_rot, skel.bone_head,
        skel.bone_tail, skel.bone_local_pos, skel.bone_len,
    )


@njit(nogil=True, cache=True)
def skel_apply_constraints_njit(skel: SkeletonState, to_init: bool) -> int:
    """Apply SlimeVR bone constraints over the head-rooted tree. Returns n_corr."""
    return fk_constraints_njit(
        skel.bone_order, 0, int(skel.i64[I_N_HEAD_BONES]), skel.bone_parent, skel.bone_attach,
        skel.bone_ctype, skel.cparams, skel.bone_local_rot, skel.bone_rot_offset,
        skel.bone_global_rot, skel.bone_head, skel.bone_tail,
        skel.bone_local_pos, skel.bone_len, to_init, skel.bone_is_uc,
        skel.corr_idx, skel.corr_delta,
    )


@njit(nogil=True, cache=True)
def _bone_to_tpos_njit(b: int) -> int:
    if b == 0: return 1
    if b == 2: return 2
    if b == 3: return 3
    if b == 5: return 4
    if b == 6: return 5
    if b == 7: return 6
    if b == 11: return 7
    if b == 12: return 8
    if b == 15: return 9
    if b == 16: return 10
    if b == 17: return 11
    if b == 18: return 12
    if b == 27: return 19
    if b == 28: return 20
    if b == 25: return 15
    if b == 26: return 16
    if b == 21: return 13
    if b == 22: return 14
    if b == 31: return 17
    if b == 32: return 18
    return -1


@njit(nogil=True, cache=True)
def skel_apply_constraints_to_trackers_njit(skel: SkeletonState, trk: TrackerSoA, n_corr: int) -> None:
    """Apply recorded constraint-to-init deltas to bound TrackerSoA slots."""
    psm = skel.pos_slot_map
    for k in range(n_corr):
        tp = _bone_to_tpos_njit(int(skel.corr_idx[k]))
        if tp >= 0:
            s = int(psm[tp])
            if s >= 0:
                tracker_update_constraint_fix_njit(
                    trk, s,
                    skel.corr_delta[k, 0], skel.corr_delta[k, 1],
                    skel.corr_delta[k, 2], skel.corr_delta[k, 3],
                )


@njit(nogil=True, cache=True)
def skel_copy_pre_spine_rot_njit(skel: SkeletonState, slot: int, bone_i: int, out4: np.ndarray, off: int = 0) -> None:
    if skel.toggles[10] != 0 and skel.u8[U_PRE_SPINE_SAVED] != 0:
        out4[off + 0] = skel.pre_spine_rot[slot, 0]
        out4[off + 1] = skel.pre_spine_rot[slot, 1]
        out4[off + 2] = skel.pre_spine_rot[slot, 2]
        out4[off + 3] = skel.pre_spine_rot[slot, 3]
    else:
        out4[off + 0] = skel.bone_local_rot[bone_i, 0]
        out4[off + 1] = skel.bone_local_rot[bone_i, 1]
        out4[off + 2] = skel.bone_local_rot[bone_i, 2]
        out4[off + 3] = skel.bone_local_rot[bone_i, 3]


@njit(nogil=True, cache=True)
def skel_restore_pre_spine_rot_njit(skel: SkeletonState, slot: int, bone_i: int) -> None:
    if skel.toggles[10] != 0 and skel.u8[U_PRE_SPINE_SAVED] != 0:
        skel.bone_local_rot[bone_i, 0] = skel.pre_spine_rot[slot, 0]
        skel.bone_local_rot[bone_i, 1] = skel.pre_spine_rot[slot, 1]
        skel.bone_local_rot[bone_i, 2] = skel.pre_spine_rot[slot, 2]
        skel.bone_local_rot[bone_i, 3] = skel.pre_spine_rot[slot, 3]


@njit(nogil=True, cache=True)
def skel_restore_pre_lower_body_njit(skel: SkeletonState) -> None:
    if skel.toggles[10] == 0 or skel.u8[U_PRE_SPINE_SAVED] == 0:
        return
    skel.u8[U_PRE_SPINE_SAVED] = np.uint8(0)
    restore_local_rots_njit(skel.bone_local_rot, skel.spine_save_idx, skel.pre_spine_rot, 3)


@njit(nogil=True, cache=True)
def skel_sync_upper_chest_arms_njit(skel: SkeletonState, trk: TrackerSoA, restore_pre_arms: bool = False) -> None:
    lr = skel.bone_local_rot
    roff = skel.bone_rot_offset
    ulw, ulx, uly, ulz = lr[3, 0], lr[3, 1], lr[3, 2], lr[3, 3]
    uow, uox, uoy, uoz = roff[3, 0], roff[3, 1], roff[3, 2], roff[3, 3]
    if uow == 1.0 and uox == 0.0 and uoy == 0.0 and uoz == 0.0:
        uqw, uqx, uqy, uqz = ulw, ulx, uly, ulz
    else:
        iow, iox, ioy, ioz = qinv_s(uow, uox, uoy, uoz)
        mw, mx, my, mz = qmul_s(ulw, ulx, uly, ulz, iow, iox, ioy, ioz)
        uqw, uqx, uqy, uqz = qnorm_s(mw, mx, my, mz)

    cur_mask = int(skel.i64[I_PRE_ARM_MASK])
    rmask = cur_mask if (restore_pre_arms and skel.toggles[10] != 0 and cur_mask != 0) else 0
    if rmask != 0:
        skel.i64[I_PRE_ARM_MASK] = 0

    psm = skel.pos_slot_map
    pa = skel.pre_arm_rot

    # Left arm (base=0: sh=19, ua=15, la=13, ha=17; bones us=29, sh=27, ua=25, el=23, la=21, ha=31, ht=33)
    if not skel_is_ctrl_arm_njit(skel, trk, True):
        set_bone_rot_njit(lr, roff, 29, uqw, uqx, uqy, uqz)
        if psm[19] < 0:
            set_bone_rot_njit(lr, roff, 27, uqw, uqx, uqy, uqz)
        elif (rmask & 1) != 0:
            lr[27, 0], lr[27, 1], lr[27, 2], lr[27, 3] = pa[0, 0], pa[0, 1], pa[0, 2], pa[0, 3]
        if psm[15] < 0 and psm[13] < 0:
            set_bone_rot_njit(lr, roff, 25, uqw, uqx, uqy, uqz)
            set_bone_rot_njit(lr, roff, 23, uqw, uqx, uqy, uqz)
            set_bone_rot_njit(lr, roff, 21, uqw, uqx, uqy, uqz)
            if psm[17] < 0:
                set_bone_rot_njit(lr, roff, 31, uqw, uqx, uqy, uqz)
                set_bone_rot_njit(lr, roff, 33, uqw, uqx, uqy, uqz)
            elif (rmask & (1 << 3)) != 0:
                lr[31, 0], lr[31, 1], lr[31, 2], lr[31, 3] = pa[3, 0], pa[3, 1], pa[3, 2], pa[3, 3]
        else:
            if (rmask & (1 << 1)) != 0:
                lr[25, 0], lr[25, 1], lr[25, 2], lr[25, 3] = pa[1, 0], pa[1, 1], pa[1, 2], pa[1, 3]
            if (rmask & (1 << 2)) != 0:
                lr[21, 0], lr[21, 1], lr[21, 2], lr[21, 3] = pa[2, 0], pa[2, 1], pa[2, 2], pa[2, 3]
            if (rmask & (1 << 3)) != 0:
                lr[31, 0], lr[31, 1], lr[31, 2], lr[31, 3] = pa[3, 0], pa[3, 1], pa[3, 2], pa[3, 3]

    # Right arm (base=4: sh=20, ua=16, la=14, ha=18; bones us=30, sh=28, ua=26, el=24, la=22, ha=32, ht=34)
    if not skel_is_ctrl_arm_njit(skel, trk, False):
        set_bone_rot_njit(lr, roff, 30, uqw, uqx, uqy, uqz)
        if psm[20] < 0:
            set_bone_rot_njit(lr, roff, 28, uqw, uqx, uqy, uqz)
        elif (rmask & (1 << 4)) != 0:
            lr[28, 0], lr[28, 1], lr[28, 2], lr[28, 3] = pa[4, 0], pa[4, 1], pa[4, 2], pa[4, 3]
        if psm[16] < 0 and psm[14] < 0:
            set_bone_rot_njit(lr, roff, 26, uqw, uqx, uqy, uqz)
            set_bone_rot_njit(lr, roff, 24, uqw, uqx, uqy, uqz)
            set_bone_rot_njit(lr, roff, 22, uqw, uqx, uqy, uqz)
            if psm[18] < 0:
                set_bone_rot_njit(lr, roff, 32, uqw, uqx, uqy, uqz)
                set_bone_rot_njit(lr, roff, 34, uqw, uqx, uqy, uqz)
            elif (rmask & (1 << 7)) != 0:
                lr[32, 0], lr[32, 1], lr[32, 2], lr[32, 3] = pa[7, 0], pa[7, 1], pa[7, 2], pa[7, 3]
        else:
            if (rmask & (1 << 5)) != 0:
                lr[26, 0], lr[26, 1], lr[26, 2], lr[26, 3] = pa[5, 0], pa[5, 1], pa[5, 2], pa[5, 3]
            if (rmask & (1 << 6)) != 0:
                lr[22, 0], lr[22, 1], lr[22, 2], lr[22, 3] = pa[6, 0], pa[6, 1], pa[6, 2], pa[6, 3]
            if (rmask & (1 << 7)) != 0:
                lr[32, 0], lr[32, 1], lr[32, 2], lr[32, 3] = pa[7, 0], pa[7, 1], pa[7, 2], pa[7, 3]


@njit(nogil=True, cache=True)
def _comp_bone_for_slot(k: int) -> int:
    if k == 0: return 8
    if k == 1: return 13
    if k == 2: return 14
    if k == 3: return 19
    if k == 4: return 20
    if k == 5: return 1
    if k == 6: return 4
    if k == 7: return 23
    if k == 8: return 24
    if k == 9: return 33
    return 34


@njit(nogil=True, cache=True)
def skel_update_computed_njit(skel: SkeletonState, now_ns: int) -> None:
    """Update all 11 computed tracker positions, rotations, ticks, and derived velocities."""
    skel.i64[I_PRE_ARM_MASK] = 0
    skel.u8[U_PRE_SPINE_SAVED] = np.uint8(0)
    gr = skel.bone_global_rot
    ro = skel.bone_rot_offset
    tp = skel.bone_tail
    t_ms = now_ns // 1_000_000

    for k in range(N_COMP_TOTAL):
        if skel.comp_present[k] == 0:
            continue
        b_i = _comp_bone_for_slot(k)
        px, py, pz = tp[b_i, 0], tp[b_i, 1], tp[b_i, 2]
        ow, ox, oy, oz = ro[b_i, 0], ro[b_i, 1], ro[b_i, 2], ro[b_i, 3]
        gw, gx, gy, gz = gr[b_i, 0], gr[b_i, 1], gr[b_i, 2], gr[b_i, 3]
        if ow == 1.0 and ox == 0.0 and oy == 0.0 and oz == 0.0:
            rw, rx, ry, rz = gw, gx, gy, gz
        else:
            iow, iox, ioy, ioz = qinv_s(ow, ox, oy, oz)
            rw, rx, ry, rz = qmul_s(gw, gx, gy, gz, iow, iox, ioy, ioz)
        skel.comp_raw_rot[k, 0], skel.comp_raw_rot[k, 1], skel.comp_raw_rot[k, 2], skel.comp_raw_rot[k, 3] = rw, rx, ry, rz
        if k < N_COMP_LOWER:
            skel.comp_pos[k, 0], skel.comp_pos[k, 1], skel.comp_pos[k, 2] = px, py, pz
            skel.comp_rot[k, 0], skel.comp_rot[k, 1], skel.comp_rot[k, 2], skel.comp_rot[k, 3] = rw, rx, ry, rz
        else:
            ek = k - N_COMP_LOWER
            skel.comp_extra_pos[ek, 0], skel.comp_extra_pos[ek, 1], skel.comp_extra_pos[ek, 2] = px, py, pz
            skel.comp_extra_rot[ek, 0], skel.comp_extra_rot[ek, 1], skel.comp_extra_rot[ek, 2], skel.comp_extra_rot[ek, 3] = rw, rx, ry, rz

        # data_tick
        skel.comp_last_upd_ms[k] = t_ms
        prev_nom = skel.comp_prev_nom_ns[k]
        skel.comp_prev_nom_ns[k] = now_ns
        skel.comp_last_ns[k] = now_ns
        if prev_nom > 0:
            dt_ms = (now_ns - prev_nom) * 1e-6
            if 1.0 <= dt_ms <= 40.0:
                cur = skel.comp_nom_ms[k]
                skel.comp_nom_ms[k] = dt_ms if cur <= 0.0 else cur + 0.05 * (dt_ms - cur)

        # update_derived_velocity (computed trackers always have allow_velocity=True and has_pos=True)
        prev_v = skel.comp_prev_ns[k]
        if prev_v >= 0:
            dt_ns = now_ns - prev_v
            if 100_000 <= dt_ns <= 250_000_000:
                inv = 1e9 / float(dt_ns)
                skel.comp_vel[k, 0] = (px - skel.comp_prev_pos[k, 0]) * inv
                skel.comp_vel[k, 1] = (py - skel.comp_prev_pos[k, 1]) * inv
                skel.comp_vel[k, 2] = (pz - skel.comp_prev_pos[k, 2]) * inv
            else:
                skel.comp_vel[k, 0], skel.comp_vel[k, 1], skel.comp_vel[k, 2] = 0.0, 0.0, 0.0
        skel.comp_prev_ns[k] = now_ns
        skel.comp_prev_pos[k, 0], skel.comp_prev_pos[k, 1], skel.comp_prev_pos[k, 2] = px, py, pz


class HumanSkeleton:
    """Thin Python facade owning SkeletonState + TrackerSoA and delegating hot ticks to @njit kernels."""

    def __init__(
        self, trackers: Optional[Sequence[Tracker]] = None,
        offsets: Optional[Mapping[SkeletonConfigOffsets | str, float]] = None, *,
        ik_heading_manager: Optional[object] = None, leg_tweaks: Optional[object] = None,
        stay_aligned: Optional[object] = None, stay_aligned_config: Optional[object] = None,
        trk_soa: Optional[TrackerSoA] = None,
    ) -> None:
        self.state, self._comp_soa = _make_skeleton_state_with_comp_soa()
        self.trk_soa: TrackerSoA = make_tracker_soa(N_SLOTS) if trk_soa is None else trk_soa

        # Direct zero-copy array aliases into self.state
        s = self.state
        self.bone_local_rot = s.bone_local_rot
        self.bone_rot_offset = s.bone_rot_offset
        self.bone_global_rot = s.bone_global_rot
        self.bone_head_pos = s.bone_head
        self.bone_tail_pos = s.bone_tail
        self.bone_head = s.bone_head
        self.bone_tail = s.bone_tail
        self.bone_local_pos = s.bone_local_pos
        self.bone_len = s.bone_len
        self.bone_parent = s.bone_parent
        self.bone_attach = s.bone_attach
        self.bone_order = s.bone_order
        self.ctype = s.bone_ctype
        self.cparams = s.cparams
        self.pre_spine_rot = s.pre_spine_rot
        self.pre_arm_rot = s.pre_arm_rot
        self.offsets = s.offsets
        self.toggles = s.toggles
        self.values = s.values
        self.pos_slot_map = s.pos_slot_map
        self._corr_idx = s.corr_idx
        self._corr_delta = s.corr_delta
        self._om_w7 = s.om_w7
        self._om_y7 = s.om_y7

        self.pos_trackers: list[Optional[Tracker]] = [None] * 51
        self.imu_trackers: list[Optional[Tracker]] = [None] * 9
        self._bound_slots: list[tuple[int, Tracker]] = []
        self.head_tracker: Optional[Tracker] = None
        self.l_hand_tracker: Optional[Tracker] = None
        self.r_hand_tracker: Optional[Tracker] = None

        self.computed_trackers: dict[int, Tracker] = {
            tp: Tracker(
                id=-(i + 1), name=f"human://{TrackerPosition(tp).name}", position=TrackerPosition(tp),
                status=TrackerStatus.OK, has_rot=True, has_pos=True, is_computed=True, is_internal=True,
                allow_velocity=True, soa=self._comp_soa, slot=i, _init_slot=True,
            )
            for i, (tp, _) in enumerate(_COMPUTED_SLOTS)
        }
        self.ik_heading_manager = ik_heading_manager
        self.leg_tweaks = leg_tweaks
        self.stay_aligned = stay_aligned
        self.stay_aligned_config = stay_aligned_config
        self._id_q4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)

        if offsets is not None:
            self.set_offsets(offsets, recompute=False)
        if trackers is not None:
            self.set_trackers(trackers, trk_soa=trk_soa)
        else:
            self.compute_all_node_offsets()

    @property
    def trk(self) -> TrackerSoA: return self.trk_soa
    @trk.setter
    def trk(self, v: TrackerSoA) -> None: self.trk_soa = v
    @property
    def tracker_soa(self) -> TrackerSoA: return self.trk_soa
    @tracker_soa.setter
    def tracker_soa(self, v: TrackerSoA) -> None: self.trk_soa = v

    # Scalar/flag properties backed directly by self.state.i64 / self.state.u8
    @property
    def n_head_bones(self) -> int: return int(self.state.i64[I_N_HEAD_BONES])
    @n_head_bones.setter
    def n_head_bones(self, v: int) -> None: self.state.i64[I_N_HEAD_BONES] = int(v)
    @property
    def pre_arm_mask(self) -> int: return int(self.state.i64[I_PRE_ARM_MASK])
    @pre_arm_mask.setter
    def pre_arm_mask(self, v: int) -> None: self.state.i64[I_PRE_ARM_MASK] = int(v)
    @property
    def pre_spine_saved(self) -> bool: return bool(self.state.u8[U_PRE_SPINE_SAVED] != 0)
    @pre_spine_saved.setter
    def pre_spine_saved(self, v: bool) -> None: self.state.u8[U_PRE_SPINE_SAVED] = np.uint8(1 if v else 0)
    @property
    def pause_tracking(self) -> bool: return bool(self.state.u8[U_PAUSE_TRACKING] != 0)
    @pause_tracking.setter
    def pause_tracking(self, v: bool) -> None: self.state.u8[U_PAUSE_TRACKING] = np.uint8(1 if v else 0)
    @property
    def has_spine_tracker(self) -> bool: return bool(self.state.u8[U_HAS_SPINE] != 0)
    @property
    def has_knee_trackers(self) -> bool: return bool(self.state.u8[U_HAS_KNEES] != 0)
    @property
    def has_waist(self) -> bool: return bool(self.state.u8[U_HAS_WAIST] != 0)
    @property
    def has_upper_chest(self) -> bool: return bool(self.state.u8[U_HAS_UPPER_CHEST] != 0)
    @property
    def has_separate_waist(self) -> bool: return bool(self.state.u8[U_HAS_SEPARATE_WAIST] != 0)
    @property
    def has_left_arm_tracker(self) -> bool: return bool(self.state.u8[U_HAS_LEFT_ARM] != 0)
    @property
    def has_right_arm_tracker(self) -> bool: return bool(self.state.u8[U_HAS_RIGHT_ARM] != 0)
    @property
    def has_left_finger_tracker(self) -> bool: return bool(self.state.u8[U_HAS_LEFT_FINGERS] != 0)
    @property
    def has_right_finger_tracker(self) -> bool: return bool(self.state.u8[U_HAS_RIGHT_FINGERS] != 0)
    @property
    def _assembled_l_ctrl(self) -> bool: return bool(self.state.u8[U_ASSEMBLED_L_CTRL] != 0)
    @property
    def _assembled_r_ctrl(self) -> bool: return bool(self.state.u8[U_ASSEMBLED_R_CTRL] != 0)

    @property
    def is_tracking_left_arm_from_controller(self) -> bool:
        t = self.l_hand_tracker
        return t is not None and t.has_pos and t.send_data and (not bool(self.toggles[3]))

    @property
    def is_tracking_right_arm_from_controller(self) -> bool:
        t = self.r_hand_tracker
        return t is not None and t.has_pos and t.send_data and (not bool(self.toggles[3]))

    neck_tracker = property(lambda self: self.pos_trackers[2])
    upper_chest_tracker = property(lambda self: self.pos_trackers[3])
    chest_tracker = property(lambda self: self.pos_trackers[4])
    waist_tracker = property(lambda self: self.pos_trackers[5])
    hip_tracker = property(lambda self: self.pos_trackers[6])
    left_upper_leg_tracker = property(lambda self: self.pos_trackers[7])
    right_upper_leg_tracker = property(lambda self: self.pos_trackers[8])
    left_lower_leg_tracker = property(lambda self: self.pos_trackers[9])
    right_lower_leg_tracker = property(lambda self: self.pos_trackers[10])
    left_foot_tracker = property(lambda self: self.pos_trackers[11])
    right_foot_tracker = property(lambda self: self.pos_trackers[12])
    left_upper_arm_tracker = property(lambda self: self.pos_trackers[15])
    right_upper_arm_tracker = property(lambda self: self.pos_trackers[16])

    def computed_lower_trackers(self) -> tuple[Optional[Tracker], ...]:
        ct = self.computed_trackers
        return (ct.get(6), ct.get(7), ct.get(8), ct.get(11), ct.get(12))

    def all_stay_aligned_trackers(self) -> list[Tracker]:
        return [t for t in self.pos_trackers[1:] if t is not None and t.stay_aligned is not None]

    def resolve_waist_slot(self) -> int:
        return int(skel_resolve_waist_slot_njit(self.state))

    def set_offsets(self, offsets: Mapping[SkeletonConfigOffsets | str, float], recompute: bool = True) -> None:
        for k, v in offsets.items():
            self.offsets[OFFSET_BY_KEY[k] if isinstance(k, str) else int(k)] = float(v)
        if recompute:
            self.compute_all_node_offsets()

    def set_toggle(self, toggle: SkeletonConfigToggles | str, val: bool) -> None:
        idx = TOGGLE_BY_KEY[toggle] if isinstance(toggle, str) else int(toggle)
        bval = bool(val)
        self.toggles[idx] = np.uint8(1 if bval else 0)
        if idx == 10:
            self.state.u8[U_ENFORCE_C] = np.uint8(1 if bval else 0)
        if idx == 3:
            self._rebuild_topology()
            self.compute_all_node_offsets()
        elif self.leg_tweaks is not None:
            lt = self.leg_tweaks
            if idx == 5 and hasattr(lt, "set_skating_correction_enabled"): lt.set_skating_correction_enabled(bval)
            elif idx == 4 and hasattr(lt, "set_floor_clip_enabled"): lt.set_floor_clip_enabled(bval)
            elif idx == 6 and hasattr(lt, "toe_snap_enabled"): lt.toe_snap_enabled = bval
            elif idx == 7 and hasattr(lt, "foot_plant_enabled"): lt.foot_plant_enabled = bval

    def set_value(self, key: SkeletonConfigValues | str, val: float) -> None:
        self.values[VALUE_BY_KEY[key] if isinstance(key, str) else int(key)] = float(val)

    def user_height_from_offsets(self) -> float:
        o = self.offsets
        return float(o[1] + o[2] + o[3] + o[5] + o[6] + o[9] + o[10])

    def _rebuild_topology(self) -> None:
        skel_rebuild_topology_njit(
            self.state,
            self.is_tracking_left_arm_from_controller,
            self.is_tracking_right_arm_from_controller,
        )

    def compute_all_node_offsets(self) -> None:
        ht = self.head_tracker
        compute_all_node_offsets_njit(
            self.offsets, ht is not None and ht.has_pos and ht.has_rot,
            self.is_tracking_left_arm_from_controller, self.is_tracking_right_arm_from_controller,
            self.bone_len, self.bone_rot_offset,
        )

    def set_trackers(self, trackers: Sequence[Tracker], *, trk_soa: Optional[TrackerSoA] = None) -> None:
        pt = self.pos_trackers
        for i in range(51):
            pt[i] = None
        self.pos_slot_map[:] = -1
        for tp in TrackerPosition:
            if tp > 0:
                pt[tp] = get_tracker_for_skeleton(trackers, tp)

        extra_tps = [tp for tp in range(1, 51) if pt[tp] is not None and tp not in TPOS_TO_SLOT]
        need_slots = N_SLOTS + len(extra_tps)
        if trk_soa is not None and trk_soa.tpos.shape[0] >= need_slots:
            self.trk_soa = trk_soa
        else:
            self.trk_soa = make_tracker_soa(need_slots)

        bound: list[tuple[int, Tracker]] = []
        next_extra = N_SLOTS
        for tp in range(1, 51):
            tr = pt[tp]
            if tr is None:
                continue
            slot = TPOS_TO_SLOT[tp] if tp in TPOS_TO_SLOT else next_extra
            if tp not in TPOS_TO_SLOT:
                next_extra += 1
            tr.bind_to_soa(self.trk_soa, slot, copy_existing=True)
            self.pos_slot_map[tp] = slot
            bound.append((slot, tr))
        self._bound_slots = bound

        self.head_tracker, self.l_hand_tracker, self.r_hand_tracker = pt[1], pt[17], pt[18]
        for s_i, tp in enumerate(_IMU_POSITIONS):
            self.imu_trackers[s_i] = pt[tp]
        skel_sync_tracker_flags_njit(self.state)
        self._rebuild_topology()
        self.compute_all_node_offsets()

    def _sync_python_trackers_to_soa(self) -> None:
        """Keep self.trk_soa synced when Python callers mutate StayAligned or reuse Trackers."""
        soa = self.trk_soa
        for slot, tr in self._bound_slots:
            if tr._soa is not soa:
                _copy_soa_slot(tr._soa, tr._slot, soa, slot)
            sa = tr.stay_aligned
            if sa is not None:
                soa.sa_hide[slot] = np.uint8(1 if getattr(sa, "hide_correction", False) else 0)
                soa.sa_yaw_rad[slot] = float(getattr(sa, "yaw_correction_rad", 0.0))

    def set_bone_rot(self, bone_i: int, q4: np.ndarray) -> None:
        set_bone_rot_njit(self.bone_local_rot, self.bone_rot_offset, int(bone_i), float(q4[0]), float(q4[1]), float(q4[2]), float(q4[3]))

    def set_bone_rot_raw(self, bone_i: int, q4: np.ndarray) -> None:
        set_bone_rot_raw_njit(self.bone_local_rot, int(bone_i), float(q4[0]), float(q4[1]), float(q4[2]), float(q4[3]))

    def update_pose(self, now_ns: int, dt_s: float = 0.001) -> None:
        """Exact 10-step HumanSkeleton.updatePose pipeline (HumanSkeleton.kt L592-649)."""
        if self.stay_aligned is not None and hasattr(self.stay_aligned, "step_skeleton"):
            self.stay_aligned.step_skeleton(self, dt_s)
        ik = self.ik_heading_manager
        if ik is not None:
            ik.pre_update_pose(now_ns)
        self.update_transforms()
        if (not self.pause_tracking) and ik is not None:
            ik.apply_auto_heading_downstream(now_ns)
        self.update_bones()
        enforce = bool(self.toggles[10])
        if enforce and (not self.pause_tracking):
            self.apply_constraints(False)
        if (not self.pause_tracking) and ik is not None:
            ik.apply_spine_ik(now_ns)
            if enforce and ik.did_spine_ik_modify_bones():
                self.apply_constraints(False)
        self.update_computed_trackers(now_ns)
        if self.pause_tracking:
            if ik is not None:
                ik.post_update_pose(now_ns)
            return
        if self.leg_tweaks is not None:
            self.leg_tweaks.tweak_legs()
        if ik is not None:
            ik.post_update_pose(now_ns)

    def update_transforms(self) -> None:
        self._sync_python_trackers_to_soa()
        skel_update_transforms_njit(self.state, self.trk_soa)

    def recompute_extended_models_post_auto_heading(
        self, use_ah_yaw: bool, yaw_w7: np.ndarray, yaw_y7: np.ndarray,
        dist_filter: Optional[object] = None, online_mount: Optional[object] = None,
    ) -> None:
        if self.pause_tracking:
            return
        self._sync_python_trackers_to_soa()
        om_mask = int((getattr(online_mount, "copy_mount_sin_cos7", None) or online_mount.copyMountSinCos7)(self._om_w7, self._om_y7)) if online_mount is not None else 0
        k9_mask = 0
        k9_eff = self.state.k9_eff_scratch
        if dist_filter is not None:
            fn_d = getattr(dist_filter, "is_slot_damped", None) or getattr(dist_filter, "isSlotDamped", None)
            fn_c = getattr(dist_filter, "copy_effective_slot_quat_wxyz", None) or getattr(dist_filter, "copyEffectiveSlotQuatWxyz", None)
            if fn_d is not None and fn_c is not None:
                for s_i in range(7):
                    if fn_d(s_i):
                        fn_c(s_i, k9_eff[s_i])
                        k9_mask |= (1 << s_i)
                    else:
                        k9_eff[s_i, 0] = k9_eff[s_i, 1] = k9_eff[s_i, 2] = k9_eff[s_i, 3] = 0.0
        skel_recompute_post_ah_raw_njit(
            self.state, self.trk_soa, bool(use_ah_yaw), yaw_w7, yaw_y7,
            k9_mask, k9_eff, om_mask, self._om_w7, self._om_y7,
        )

    def update_bones(self) -> None:
        skel_update_bones_njit(self.state)

    def apply_constraints(self, constrain_to_init: bool = False) -> None:
        n_corr = int(skel_apply_constraints_njit(self.state, bool(constrain_to_init)))
        if constrain_to_init and n_corr > 0:
            skel_apply_constraints_to_trackers_njit(self.state, self.trk_soa, n_corr)

    def copy_pre_constraint_spine_rot_or_current(self, slot: int, bone_i: int, out4: np.ndarray, off: int = 0) -> None:
        skel_copy_pre_spine_rot_njit(self.state, int(slot), int(bone_i), out4, int(off))

    def restore_pre_constraint_spine_rot(self, slot: int, bone_i: int) -> None:
        skel_restore_pre_spine_rot_njit(self.state, int(slot), int(bone_i))

    def restore_pre_constraint_lower_body(self) -> None:
        skel_restore_pre_lower_body_njit(self.state)

    def sync_upper_chest_derived_arm_bones(self, restore_pre_arms: bool = False) -> None:
        skel_sync_upper_chest_arms_njit(self.state, self.trk_soa, bool(restore_pre_arms))

    def update_computed_trackers(self, now_ns: Optional[int] = None) -> None:
        t_ns = _monotonic_ns() if now_ns is None else int(now_ns)
        skel_update_computed_njit(self.state, t_ns)

    def _iter_reset_trackers(self):
        pt = self.pos_trackers
        for i in range(2, 51):
            if pt[i] is not None:
                yield pt[i]

    def reset_trackers_full(self, src: Optional[str] = None, parts: Sequence[int] = (), now_ms: Optional[int] = None) -> None:
        ref = self._id_q4.copy()
        ht = self.head_tracker
        if ht is not None:
            if (not parts) or (int(BodyPart.HEAD) in parts):
                ht.reset_full(ref, now_ms=now_ms)
            ht.get_adjusted_rot(ref)
        for tr in self._iter_reset_trackers():
            if tr.send_data and (tr.allow_reset or tr.is_hmd) and ((not parts) or (tr.position.body_part in parts)):
                tr.reset_full(ref, now_ms=now_ms)
        if self.leg_tweaks is not None:
            if hasattr(self.leg_tweaks, "reset_floor_level"): self.leg_tweaks.reset_floor_level()
            if hasattr(self.leg_tweaks, "reset_buffer"): self.leg_tweaks.reset_buffer()
        if self.ik_heading_manager is not None:
            self.ik_heading_manager.on_full_reset()

    def reset_trackers_yaw(self, src: Optional[str] = None, parts: Sequence[int] = ALL_BODY_PARTS_BUT_FINGERS, now_ms: Optional[int] = None) -> None:
        ref = self._id_q4.copy()
        ht = self.head_tracker
        if ht is not None:
            if ((not parts) or (int(BodyPart.HEAD) in parts)) and ht.allow_reset and (not ht.is_computed):
                ht.reset_yaw(ref, now_ms=now_ms)
            ht.get_adjusted_rot(ref)
        ik = self.ik_heading_manager
        cal_mode = False
        if ik is not None:
            fn_cal = getattr(ik, "is_shark_mounting_calibrated", None) or getattr(ik, "isSharkMountingCalibrated", None)
            cal_mode = bool(fn_cal()) if fn_cal is not None else False
        fn_off = (
            (getattr(ik, "get_online_mount_yaw_reset_offset_rad", None) or getattr(ik, "getOnlineMountYawResetOffsetRad", None))
            if cal_mode
            else None
        )
        for tr in self._iter_reset_trackers():
            if tr.send_data and tr.allow_reset and ((not parts) or (tr.position.body_part in parts)):
                extra = float(fn_off(tr)) if fn_off is not None else 0.0
                tr.reset_yaw(ref, now_ms=now_ms, extra_yaw_offset_rad=extra)
        if ik is not None:
            ik.on_yaw_reset()
        if self.leg_tweaks is not None and hasattr(self.leg_tweaks, "reset_buffer"):
            self.leg_tweaks.reset_buffer()

    def reset_trackers_mounting(self, src: Optional[str] = None, parts: Sequence[int] = (), now_ms: Optional[int] = None) -> None:
        ref = self._id_q4.copy()
        ht = self.head_tracker
        if ht is not None:
            if ((not parts) or (int(BodyPart.HEAD) in parts)) and (ht.allow_mounting or (ht.is_computed and (not ht.is_hmd) and ht.position != TrackerPosition.HEAD)):
                ht.reset_mounting(ref, now_ms=now_ms)
            ht.get_adjusted_rot(ref)
        any_shark = False
        for tr in self._iter_reset_trackers():
            bp = tr.position.body_part
            if tr.send_data and tr.allow_mounting and ((not parts) or (bp in parts)):
                tr.reset_mounting(ref, now_ms=now_ms)
                if bp in _SHARK_BODY_PARTS:
                    any_shark = True
        if any_shark and self.ik_heading_manager is not None:
            self.ik_heading_manager.on_mounting_reset(yaw_reset_included=False)
        if self.leg_tweaks is not None and hasattr(self.leg_tweaks, "reset_buffer"):
            self.leg_tweaks.reset_buffer()

    def clear_trackers_mounting(self, src: Optional[str] = None) -> None:
        if self.head_tracker is not None and self.head_tracker.allow_mounting:
            self.head_tracker.clear_mounting()
        for tr in self._iter_reset_trackers():
            if tr.allow_mounting:
                tr.clear_mounting()
        if self.leg_tweaks is not None and hasattr(self.leg_tweaks, "reset_buffer"):
            self.leg_tweaks.reset_buffer()
        if self.ik_heading_manager is not None:
            self.ik_heading_manager.on_mounting_reset(yaw_reset_included=False)

    def set_pause_tracking(self, paused: bool) -> None:
        was_paused = self.pause_tracking
        if paused and (not was_paused) and self.ik_heading_manager is not None:
            self.ik_heading_manager.set_paused_for_tracking(True)
        elif (not paused) and was_paused:
            if self.leg_tweaks is not None and hasattr(self.leg_tweaks, "reset_buffer"):
                self.leg_tweaks.reset_buffer()
            if self.ik_heading_manager is not None:
                self.ik_heading_manager.set_paused_for_tracking(False)
                self.ik_heading_manager.on_unpause_tracking()
        self.pause_tracking = bool(paused)


__all__ = [
    "COMP_HIP", "COMP_L_FOOT", "COMP_L_KNEE", "COMP_R_FOOT", "COMP_R_KNEE",
    "I_HIP_SLOT", "I_N_HEAD_BONES", "I_PRE_ARM_MASK", "I_WAIST_SLOT",
    "N_COMP_LOWER", "N_COMP_TOTAL", "N_SKEL_I64", "N_SKEL_U8",
    "OFFSET_BY_KEY", "OFFSET_DEFAULTS", "OFFSET_KEYS",
    "TOGGLE_BY_KEY", "TOGGLE_DEFAULTS", "TOGGLE_KEYS",
    "U_ASSEMBLED_L_CTRL", "U_ASSEMBLED_R_CTRL", "U_ENFORCE_C",
    "U_HAS_KNEES", "U_HAS_LEFT_ARM", "U_HAS_LEFT_FINGERS",
    "U_HAS_RIGHT_ARM", "U_HAS_RIGHT_FINGERS", "U_HAS_SEPARATE_WAIST",
    "U_HAS_SPINE", "U_HAS_UPPER_CHEST", "U_HAS_WAIST",
    "U_PAUSE_TRACKING", "U_PRE_SPINE_SAVED",
    "VALUE_BY_KEY", "VALUE_DEFAULTS", "VALUE_KEYS",
    "HumanSkeleton", "SkeletonConfigOffsets", "SkeletonConfigToggles",
    "SkeletonConfigValues", "SkeletonState",
    "compute_all_node_offsets_njit", "extended_knee_yaw_roll_njit",
    "extended_pelvis_yaw_roll_njit", "make_skeleton_state",
    "skel_apply_constraints_njit", "skel_apply_constraints_to_trackers_njit",
    "skel_copy_pre_spine_rot_njit", "skel_is_ctrl_arm_njit",
    "skel_rebuild_topology_njit", "skel_recompute_post_ah_njit",
    "skel_recompute_post_ah_raw_njit", "skel_resolve_waist_slot_njit",
    "skel_restore_pre_lower_body_njit", "skel_restore_pre_spine_rot_njit",
    "skel_sync_tracker_flags_njit", "skel_sync_upper_chest_arms_njit",
    "skel_update_bones_njit", "skel_update_computed_njit",
    "skel_update_head_bones_njit", "skel_update_transforms_njit",
]
