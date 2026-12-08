# Flat SoA bone tables and @njit FK / constraint kernels (SlimeVR @ 0b6adc1a4).

from __future__ import annotations

import math
from enum import IntEnum

import numpy as np
from numba import njit
from numba.extending import register_jitable

from shark_py.slimevr.math_quat import qfrom_to_s, qinv_s, qmul_s, qnorm_s

N_BONES: int = 65
_DEG_TO_RAD: float = math.pi / 180.0
CTYPE_COMPLETE, CTYPE_TWIST_SWING, CTYPE_HINGE, CTYPE_LOOSE_HINGE = 0, 1, 2, 3
CONSTRAINT_ANGLE_THRESHOLD: float = 0.004  # ~0.25 deg

ConstraintType = IntEnum("ConstraintType", {"COMPLETE": 0, "NONE": 0, "TWIST_SWING": 1, "HINGE": 2, "LOOSE_HINGE": 3})

_FINGER_PART_NAMES = (
    "THUMB_METACARPAL", "THUMB_PROXIMAL", "THUMB_DISTAL",
    "INDEX_PROXIMAL", "INDEX_INTERMEDIATE", "INDEX_DISTAL",
    "MIDDLE_PROXIMAL", "MIDDLE_INTERMEDIATE", "MIDDLE_DISTAL",
    "RING_PROXIMAL", "RING_INTERMEDIATE", "RING_DISTAL",
    "LITTLE_PROXIMAL", "LITTLE_INTERMEDIATE", "LITTLE_DISTAL",
)

BodyPart = IntEnum(
    "BodyPart",
    {
        "NONE": 0, "HEAD": 1, "NECK": 2, "CHEST": 3, "WAIST": 4, "HIP": 5,
        "LEFT_UPPER_LEG": 6, "RIGHT_UPPER_LEG": 7, "LEFT_LOWER_LEG": 8,
        "RIGHT_LOWER_LEG": 9, "LEFT_FOOT": 10, "RIGHT_FOOT": 11,
        "LEFT_LOWER_ARM": 14, "RIGHT_LOWER_ARM": 15, "LEFT_UPPER_ARM": 16,
        "RIGHT_UPPER_ARM": 17, "LEFT_HAND": 18, "RIGHT_HAND": 19,
        "LEFT_SHOULDER": 20, "RIGHT_SHOULDER": 21, "UPPER_CHEST": 22,
        "LEFT_HIP": 23, "RIGHT_HIP": 24,
        **{f"LEFT_{n}": 25 + i for i, n in enumerate(_FINGER_PART_NAMES)},
        **{f"RIGHT_{n}": 40 + i for i, n in enumerate(_FINGER_PART_NAMES)},
    },
)

BoneType = IntEnum(
    "BoneType",
    [
        "HEAD", "HEAD_TRACKER", "NECK", "UPPER_CHEST", "CHEST_TRACKER", "CHEST",
        "WAIST", "HIP", "HIP_TRACKER", "LEFT_HIP", "RIGHT_HIP",
        "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_KNEE_TRACKER", "RIGHT_KNEE_TRACKER",
        "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG", "LEFT_FOOT", "RIGHT_FOOT",
        "LEFT_FOOT_TRACKER", "RIGHT_FOOT_TRACKER", "LEFT_LOWER_ARM", "RIGHT_LOWER_ARM",
        "LEFT_ELBOW_TRACKER", "RIGHT_ELBOW_TRACKER", "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM",
        "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_UPPER_SHOULDER", "RIGHT_UPPER_SHOULDER",
        "LEFT_HAND", "RIGHT_HAND", "LEFT_HAND_TRACKER", "RIGHT_HAND_TRACKER",
        *(f"LEFT_{n}" for n in _FINGER_PART_NAMES),
        *(f"RIGHT_{n}" for n in _FINGER_PART_NAMES),
    ],
    start=0,
)

BONE_BODY_PART: np.ndarray = np.array(
    [1, 0, 2, 22, 0, 3, 4, 5, 0, 23, 24, 6, 7, 0, 0, 8, 9, 10, 11, 10, 11,
     14, 15, 0, 0, 16, 17, 20, 21, 0, 0, 18, 19, 0, 0, *range(25, 55)],
    dtype=np.int8,
)
BONE_IS_UPPER_CHEST: np.ndarray = BONE_BODY_PART == int(BodyPart.UPPER_CHEST)
SPINE_LOWER_BONES_12: np.ndarray = np.array([3, 5, 6, 7, 9, 10, 11, 12, 15, 16, 17, 18], dtype=np.int32)
LEFT_FINGER_BONES_15: np.ndarray = np.arange(35, 50, dtype=np.int32)
RIGHT_FINGER_BONES_15: np.ndarray = np.arange(50, 65, dtype=np.int32)

BASE_SKELETON_LINKS: tuple[tuple[int, int], ...] = (
    (0, 2), (2, 3), (3, 5), (5, 6), (6, 7), (7, 9), (7, 10), (9, 11), (10, 12),
    (11, 15), (12, 16), (15, 17), (16, 18), (2, 1), (3, 4), (7, 8), (11, 13),
    (12, 14), (17, 19), (18, 20),
)

DEFAULT_BONE_CONSTRAINTS: tuple[tuple[int, int, float, float, float], ...] = (
    (3, 1, 90.0, 120.0, 0.0), (5, 1, 60.0, 120.0, 0.0), (6, 1, 60.0, 120.0, 0.0),
    (7, 1, 60.0, 120.0, 0.0), (9, 1, 0.0, 15.0, 0.0), (10, 1, 0.0, 15.0, 0.0),
    (11, 1, 120.0, 180.0, 0.0), (12, 1, 120.0, 180.0, 0.0),
    (15, 3, 180.0, 0.0, 50.0), (16, 3, 180.0, 0.0, 50.0),
    (17, 1, 60.0, 60.0, 0.0), (18, 1, 60.0, 60.0, 0.0),
    (27, 1, 0.0, 30.0, 0.0), (28, 1, 0.0, 30.0, 0.0),
    (25, 1, 120.0, 180.0, 0.0), (26, 1, 120.0, 180.0, 0.0),
    (21, 3, 0.0, -180.0, 40.0), (22, 3, 0.0, -180.0, 40.0),
    (31, 1, 120.0, 120.0, 0.0), (32, 1, 120.0, 120.0, 0.0),
)

def make_cparams(twist_deg: float, swing_deg: float, allowed_dev_deg: float = 0.0) -> np.ndarray:
    """Build 8-float constraint vector (sm, sm2, sm2s, tm, tm2, tm2s, dm, dm2)."""
    tr, sr, dr = twist_deg * _DEG_TO_RAD, swing_deg * _DEG_TO_RAD, allowed_dev_deg * _DEG_TO_RAD
    sm, tm, dm = math.sin(sr * 0.5), math.sin(tr * 0.5), math.sin(dr * 0.5)
    sm2, tm2 = sm * sm, tm * tm
    return np.array((sm, sm2, sm2 if sr >= 0.0 else -sm2, tm, tm2, tm2 if tr >= 0.0 else -tm2, dm, dm * dm), dtype=np.float64)

def build_default_constraints() -> tuple[np.ndarray, np.ndarray]:
    ctype = np.zeros(N_BONES, dtype=np.int8)
    cparams = np.zeros((N_BONES, 8), dtype=np.float64)
    for b, ct, tw, sw, dev in DEFAULT_BONE_CONSTRAINTS:
        ctype[b] = ct
        cparams[b] = make_cparams(tw, sw, dev)
    return ctype, cparams

def build_topology(left_from_ctrl: bool, right_from_ctrl: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (bone_parent[65], bone_attach[65], bone_order[65], n_head_bones)."""
    parent = np.full(N_BONES, -1, dtype=np.int32)
    attach = np.zeros(N_BONES, dtype=np.int8)
    children: list[list[int]] = [[] for _ in range(N_BONES)]

    def link(p: int, c: int) -> None:
        parent[c] = p; attach[c] = 1; children[p].append(c)

    for p, c in BASE_SKELETON_LINKS:
        link(p, c)
    roots = [0]
    for from_ctrl, us, sh, ua, la, el, ha, ht, f0 in (
        (left_from_ctrl, 29, 27, 25, 21, 23, 31, 33, 35),
        (right_from_ctrl, 30, 28, 26, 22, 24, 32, 34, 50),
    ):
        link(2, us); link(us, sh); link(sh, ua)
        if from_ctrl:
            roots.append(ht); link(ht, ha); link(ha, la); link(la, el)
        else:
            link(ua, la); link(ua, el); link(la, ha); link(ha, ht)
        for k in range(0, 15, 3):
            link(ha, f0 + k); link(f0 + k, f0 + k + 1); link(f0 + k + 1, f0 + k + 2)

    order = np.empty(N_BONES, dtype=np.int32)
    pos = n_head = 0
    for r_i, root in enumerate(roots):
        stack = [root]
        while stack:
            u = stack.pop(); order[pos] = u; pos += 1
            ch = children[u]
            for j in range(len(ch) - 1, -1, -1):
                stack.append(ch[j])
        if r_i == 0:
            n_head = pos
    return parent, attach, order, n_head

@njit(nogil=True, cache=True)
def decompose_axis_njit(rw, rx, ry, rz, axis_x):
    """Swing-twist decomposition around NEG_X (axis_x=True) or NEG_Y (axis_x=False)."""
    a = rx if axis_x else ry
    pm = math.sqrt(rw * rw + a * a)
    pa = (a / pm) if pm != 0.0 else 0.0
    w_sq = 1.0 - pa * pa
    w_val = math.sqrt(w_sq) if w_sq > 0.0 else 0.0
    tw0 = w_val if rw >= 0.0 else -w_val
    tm = math.sqrt(tw0 * tw0 + pa * pa)
    if tm == 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    itm = 1.0 / tm
    tw, ta = tw0 * itm, pa * itm
    tx, ty = (ta, 0.0) if axis_x else (0.0, ta)
    tlsq = tw * tw + ta * ta
    sw0, sx0, sy0, sz0 = qmul_s(rw, rx, ry, rz, tw / tlsq, -tx / tlsq, -ty / tlsq, 0.0)
    sm = math.sqrt(sw0 * sw0 + sx0 * sx0 + sy0 * sy0 + sz0 * sz0)
    if sm == 0.0:
        return 0.0, 0.0, 0.0, 0.0, tw, tx, ty, 0.0
    ism = 1.0 / sm
    return sw0 * ism, sx0 * ism, sy0 * ism, sz0 * ism, tw, tx, ty, 0.0

@njit(nogil=True, cache=True)
def constrain_angle_njit(w, x, y, z, mag, mag_sq):
    v_lsq = x * x + y * y + z * z
    if v_lsq > mag_sq:
        vm = math.sqrt(v_lsq)
        if vm == 0.0:
            x = y = z = 0.0
        else:
            s = mag / vm
            x, y, z = x * s, y * s, z * s
        w_sq = 1.0 - mag_sq
        w_val = math.sqrt(w_sq) if w_sq > 0.0 else 0.0
        w = w_val if w >= 0.0 else -w_val
    m = math.sqrt(w * w + x * x + y * y + z * z)
    if m == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    im = 1.0 / m
    return w * im, x * im, y * im, z * im

@njit(nogil=True, cache=True)
def constrain_range_neg_x_njit(w, x, y, z, mag_min, mag_max, mag_sq_min, mag_sq_max):
    v_lsq = x * x + y * y + z * z
    sign_w = 1.0 if w > 0.0 else (-1.0 if w < 0.0 else 0.0)
    rot_mag = -v_lsq if ((-x) * sign_w < 0.0) else v_lsq
    if rot_mag < mag_sq_min or rot_mag > mag_sq_max:
        dmin = min(abs(rot_mag - mag_sq_min), abs(rot_mag + mag_sq_min))
        dmax = min(abs(rot_mag - mag_sq_max), abs(rot_mag + mag_sq_max))
        mag, mag_sq = (mag_min, abs(mag_sq_min)) if dmin < dmax else (mag_max, abs(mag_sq_max))
        vm = math.sqrt(v_lsq)
        if vm == 0.0:
            x = y = z = 0.0
        else:
            s = (-mag) / vm
            x, y, z = x * s, y * s, z * s
        w_sq = 1.0 - mag_sq
        w = math.sqrt(w_sq) if w_sq > 0.0 else 0.0
    m = math.sqrt(w * w + x * x + y * y + z * z)
    if m == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    im = 1.0 / m
    return w * im, x * im, y * im, z * im

@njit(nogil=True, cache=True)
def apply_constraint_njit(ctype, iw, ix, iy, iz, pw, px, py, pz, pow_, pox, poy, poz, bow, box, boy, boz, cp):
    bw, bx, by, bz = pw, px, py, pz
    if not (pow_ == 1.0 and pox == 0.0 and poy == 0.0 and poz == 0.0 and bow == 1.0 and box == 0.0 and boy == 0.0 and boz == 0.0):
        plsq = pow_ * pow_ + pox * pox + poy * poy + poz * poz
        ow, ox, oy, oz = qmul_s(pow_ / plsq, -pox / plsq, -poy / plsq, -poz / plsq, bow, box, boy, boz) if plsq != 0.0 else (0.0, 0.0, 0.0, 0.0)
        bw, bx, by, bz = qmul_s(bw, bx, by, bz, ow, ox, oy, oz)
    blsq = bw * bw + bx * bx + by * by + bz * bz
    lw, lx, ly, lz = qmul_s(bw / blsq, -bx / blsq, -by / blsq, -bz / blsq, iw, ix, iy, iz) if blsq != 0.0 else (0.0, 0.0, 0.0, 0.0)
    sm, sm2, sm2s, tm, tm2, tm2s, dm, dm2 = cp[0], cp[1], cp[2], cp[3], cp[4], cp[5], cp[6], cp[7]
    if ctype == CTYPE_TWIST_SWING:
        sw, sx, sy, sz, tw, tx, ty, tz = decompose_axis_njit(lw, lx, ly, lz, False)
        sw, sx, sy, sz = constrain_angle_njit(sw, sx, sy, sz, sm, sm2)
        tw, tx, ty, tz = constrain_angle_njit(tw, tx, ty, tz, tm, tm2)
        cw, cx, cy, cz = qmul_s(sw, sx, sy, sz, tw, tx, ty, tz)
    elif ctype == CTYPE_LOOSE_HINGE:
        nw, nx, ny, nz, hw, hx, hy, hz = decompose_axis_njit(lw, lx, ly, lz, True)
        hw, hx, hy, hz = constrain_range_neg_x_njit(hw, hx, hy, hz, sm, tm, sm2s, tm2s)
        nw, nx, ny, nz = constrain_angle_njit(nw, nx, ny, nz, dm, dm2)
        cw, cx, cy, cz = qmul_s(nw, nx, ny, nz, hw, hx, hy, hz)
    else:
        _, _, _, _, hw, hx, hy, hz = decompose_axis_njit(lw, lx, ly, lz, True)
        cw, cx, cy, cz = constrain_range_neg_x_njit(hw, hx, hy, hz, sm, tm, sm2s, tm2s)
    ww, wx, wy, wz = qmul_s(bw, bx, by, bz, cw, cx, cy, cz)
    wm = math.sqrt(ww * ww + wx * wx + wy * wy + wz * wz)
    if wm == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    iwm = 1.0 / wm
    return ww * iwm, wx * iwm, wy * iwm, wz * iwm

@njit(nogil=True, cache=True)
def _propagate_bone_njit(i, p, attach, rw, rx, ry, rz, grot, hpos, tpos, lpos, blen):
    if p < 0:
        hx, hy, hz = lpos[i, 0], lpos[i, 1], lpos[i, 2]
    elif attach == 0:
        hx, hy, hz = hpos[p, 0] + lpos[i, 0], hpos[p, 1] + lpos[i, 1], hpos[p, 2] + lpos[i, 2]
    else:
        hx, hy, hz = tpos[p, 0] + lpos[i, 0], tpos[p, 1] + lpos[i, 1], tpos[p, 2] + lpos[i, 2]
    grot[i, 0], grot[i, 1], grot[i, 2], grot[i, 3] = rw, rx, ry, rz
    hpos[i, 0], hpos[i, 1], hpos[i, 2] = hx, hy, hz
    ty = -blen[i]
    lsq = rw * rw + rx * rx + ry * ry + rz * rz
    if ty == 0.0 or lsq == 0.0:
        tpos[i, 0], tpos[i, 1], tpos[i, 2] = hx, hy, hz
        return
    s = ty / lsq
    tpos[i, 0] = hx + 2.0 * (rx * ry - rw * rz) * s
    tpos[i, 1] = hy + (rw * rw - rx * rx + ry * ry - rz * rz) * s
    tpos[i, 2] = hz + 2.0 * (ry * rz + rw * rx) * s

@njit(nogil=True, cache=True)
def fk_update_njit(order, start, end, parent, attach, lrot, grot, hpos, tpos, lpos, blen):
    for k in range(start, end):
        i = order[k]
        _propagate_bone_njit(i, parent[i], attach[i], lrot[i, 0], lrot[i, 1], lrot[i, 2], lrot[i, 3], grot, hpos, tpos, lpos, blen)

@njit(nogil=True, cache=True)
def fk_constraints_njit(order, start, end, parent, attach, ctype, cparams, lrot, roff, grot, hpos, tpos, lpos, blen, check_corr, is_uc, corr_idx, corr_delta):
    n_corr = 0
    for k in range(start, end):
        i = order[k]
        iw, ix, iy, iz = grot[i, 0], grot[i, 1], grot[i, 2], grot[i, 3]
        ct, p = ctype[i], parent[i]
        if ct == CTYPE_COMPLETE or p < 0:
            nw, nx, ny, nz = iw, ix, iy, iz
        else:
            nw, nx, ny, nz = apply_constraint_njit(
                ct, iw, ix, iy, iz, grot[p, 0], grot[p, 1], grot[p, 2], grot[p, 3],
                roff[p, 0], roff[p, 1], roff[p, 2], roff[p, 3],
                roff[i, 0], roff[i, 1], roff[i, 2], roff[i, 3], cparams[i],
            )
        lrot[i, 0], lrot[i, 1], lrot[i, 2], lrot[i, 3] = nw, nx, ny, nz
        _propagate_bone_njit(i, p, attach[i], nw, nx, ny, nz, grot, hpos, tpos, lpos, blen)
        if check_corr and ct != CTYPE_HINGE and ct != CTYPE_LOOSE_HINGE and not is_uc[i]:
            ilsq = iw * iw + ix * ix + iy * iy + iz * iz
            dw, dx, dy, dz = qmul_s(nw, nx, ny, nz, iw / ilsq, -ix / ilsq, -iy / ilsq, -iz / ilsq) if ilsq != 0.0 else (0.0, 0.0, 0.0, 0.0)
            if 2.0 * math.atan2(math.sqrt(dx * dx + dy * dy + dz * dz), abs(dw)) > CONSTRAINT_ANGLE_THRESHOLD:
                corr_idx[n_corr] = i
                corr_delta[n_corr, 0], corr_delta[n_corr, 1], corr_delta[n_corr, 2], corr_delta[n_corr, 3] = dw, dx, dy, dz
                n_corr += 1
    return n_corr

@njit(nogil=True, cache=True)
def _set_bone_rot_impl(lrot, roff, bone_i, rw, rx, ry, rz):
    ow, ox, oy, oz = roff[bone_i, 0], roff[bone_i, 1], roff[bone_i, 2], roff[bone_i, 3]
    if ow == 1.0 and ox == 0.0 and oy == 0.0 and oz == 0.0:
        lrot[bone_i, 0], lrot[bone_i, 1], lrot[bone_i, 2], lrot[bone_i, 3] = rw, rx, ry, rz
    else:
        w, x, y, z = qmul_s(rw, rx, ry, rz, ow, ox, oy, oz)
        lrot[bone_i, 0], lrot[bone_i, 1], lrot[bone_i, 2], lrot[bone_i, 3] = w, x, y, z


@register_jitable
def set_bone_rot_njit(lrot, roff, bone_i, rw, rx, ry, rz):
    _set_bone_rot_impl(lrot, roff, int(bone_i), rw, rx, ry, rz)


@njit(nogil=True, cache=True)
def _set_bone_rot_raw_impl(lrot, bone_i, rw, rx, ry, rz):
    lrot[bone_i, 0], lrot[bone_i, 1], lrot[bone_i, 2], lrot[bone_i, 3] = rw, rx, ry, rz


@register_jitable
def set_bone_rot_raw_njit(lrot, bone_i, rw, rx, ry, rz):
    _set_bone_rot_raw_impl(lrot, int(bone_i), rw, rx, ry, rz)

@njit(nogil=True, cache=True)
def sync_upper_chest_arms_njit(
    lrot: np.ndarray,
    roff: np.ndarray,
    pres_mask: int,
    l_from_ctrl: bool,
    r_from_ctrl: bool,
) -> None:
    """Sync upper-chest-derived shoulder/arm bones when not driven by controllers or trackers."""
    ul0, ul1, ul2, ul3 = lrot[3, 0], lrot[3, 1], lrot[3, 2], lrot[3, 3]
    uo0, uo1, uo2, uo3 = roff[3, 0], roff[3, 1], roff[3, 2], roff[3, 3]
    if uo0 == 1.0 and uo1 == 0.0 and uo2 == 0.0 and uo3 == 0.0:
        uw, ux, uy, uz = ul0, ul1, ul2, ul3
    else:
        iw, ix, iy, iz = qinv_s(uo0, uo1, uo2, uo3)
        mw, mx, my, mz = qmul_s(ul0, ul1, ul2, ul3, iw, ix, iy, iz)
        uw, ux, uy, uz = qnorm_s(mw, mx, my, mz)
    if not l_from_ctrl:
        set_bone_rot_njit(lrot, roff, 29, uw, ux, uy, uz)
        if (pres_mask & (1 << 19)) == 0:
            set_bone_rot_njit(lrot, roff, 27, uw, ux, uy, uz)
        if (pres_mask & ((1 << 15) | (1 << 13))) == 0:
            set_bone_rot_njit(lrot, roff, 25, uw, ux, uy, uz)
            set_bone_rot_njit(lrot, roff, 23, uw, ux, uy, uz)
            set_bone_rot_njit(lrot, roff, 21, uw, ux, uy, uz)
            if (pres_mask & (1 << 17)) == 0:
                set_bone_rot_njit(lrot, roff, 31, uw, ux, uy, uz)
                set_bone_rot_njit(lrot, roff, 33, uw, ux, uy, uz)
    if not r_from_ctrl:
        set_bone_rot_njit(lrot, roff, 30, uw, ux, uy, uz)
        if (pres_mask & (1 << 20)) == 0:
            set_bone_rot_njit(lrot, roff, 28, uw, ux, uy, uz)
        if (pres_mask & ((1 << 16) | (1 << 14))) == 0:
            set_bone_rot_njit(lrot, roff, 26, uw, ux, uy, uz)
            set_bone_rot_njit(lrot, roff, 24, uw, ux, uy, uz)
            set_bone_rot_njit(lrot, roff, 22, uw, ux, uy, uz)
            if (pres_mask & (1 << 18)) == 0:
                set_bone_rot_njit(lrot, roff, 32, uw, ux, uy, uz)
                set_bone_rot_njit(lrot, roff, 34, uw, ux, uy, uz)

@njit(nogil=True, cache=True)
def sync_upper_chest_arms_restore_njit(
    lrot: np.ndarray,
    roff: np.ndarray,
    pre_arm_rot: np.ndarray,
    rmask: int,
    pres_mask: int,
    l_from_ctrl: bool,
    r_from_ctrl: bool,
) -> None:
    """Sync upper-chest-derived arm bones with optional pre-constraint rotation restore."""
    sync_upper_chest_arms_njit(lrot, roff, pres_mask, l_from_ctrl, r_from_ctrl)
    if rmask == 0:
        return
    if not l_from_ctrl:
        if (pres_mask & (1 << 19)) != 0 and (rmask & 1) != 0:
            lrot[27, 0], lrot[27, 1], lrot[27, 2], lrot[27, 3] = pre_arm_rot[0, 0], pre_arm_rot[0, 1], pre_arm_rot[0, 2], pre_arm_rot[0, 3]
        if (pres_mask & ((1 << 15) | (1 << 13))) == 0:
            if (pres_mask & (1 << 17)) != 0 and (rmask & (1 << 3)) != 0:
                lrot[31, 0], lrot[31, 1], lrot[31, 2], lrot[31, 3] = pre_arm_rot[3, 0], pre_arm_rot[3, 1], pre_arm_rot[3, 2], pre_arm_rot[3, 3]
        else:
            if (rmask & (1 << 1)) != 0:
                lrot[25, 0], lrot[25, 1], lrot[25, 2], lrot[25, 3] = pre_arm_rot[1, 0], pre_arm_rot[1, 1], pre_arm_rot[1, 2], pre_arm_rot[1, 3]
            if (rmask & (1 << 2)) != 0:
                lrot[21, 0], lrot[21, 1], lrot[21, 2], lrot[21, 3] = pre_arm_rot[2, 0], pre_arm_rot[2, 1], pre_arm_rot[2, 2], pre_arm_rot[2, 3]
            if (rmask & (1 << 3)) != 0:
                lrot[31, 0], lrot[31, 1], lrot[31, 2], lrot[31, 3] = pre_arm_rot[3, 0], pre_arm_rot[3, 1], pre_arm_rot[3, 2], pre_arm_rot[3, 3]
    if not r_from_ctrl:
        if (pres_mask & (1 << 20)) != 0 and (rmask & (1 << 4)) != 0:
            lrot[28, 0], lrot[28, 1], lrot[28, 2], lrot[28, 3] = pre_arm_rot[4, 0], pre_arm_rot[4, 1], pre_arm_rot[4, 2], pre_arm_rot[4, 3]
        if (pres_mask & ((1 << 16) | (1 << 14))) == 0:
            if (pres_mask & (1 << 18)) != 0 and (rmask & (1 << 7)) != 0:
                lrot[32, 0], lrot[32, 1], lrot[32, 2], lrot[32, 3] = pre_arm_rot[7, 0], pre_arm_rot[7, 1], pre_arm_rot[7, 2], pre_arm_rot[7, 3]
        else:
            if (rmask & (1 << 5)) != 0:
                lrot[26, 0], lrot[26, 1], lrot[26, 2], lrot[26, 3] = pre_arm_rot[5, 0], pre_arm_rot[5, 1], pre_arm_rot[5, 2], pre_arm_rot[5, 3]
            if (rmask & (1 << 6)) != 0:
                lrot[22, 0], lrot[22, 1], lrot[22, 2], lrot[22, 3] = pre_arm_rot[6, 0], pre_arm_rot[6, 1], pre_arm_rot[6, 2], pre_arm_rot[6, 3]
            if (rmask & (1 << 7)) != 0:
                lrot[32, 0], lrot[32, 1], lrot[32, 2], lrot[32, 3] = pre_arm_rot[7, 0], pre_arm_rot[7, 1], pre_arm_rot[7, 2], pre_arm_rot[7, 3]

@njit(nogil=True, cache=True)
def copy_local_rots_njit(lrot, idxs, out):
    for k in range(idxs.shape[0]):
        i = idxs[k]
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = lrot[i, 0], lrot[i, 1], lrot[i, 2], lrot[i, 3]

@njit(nogil=True, cache=True)
def restore_local_rots_njit(lrot, idxs, src, start_k):
    for k in range(start_k, idxs.shape[0]):
        i = idxs[k]
        lrot[i, 0], lrot[i, 1], lrot[i, 2], lrot[i, 3] = src[k, 0], src[k, 1], src[k, 2], src[k, 3]

@njit(nogil=True, cache=True)
def quat_from_neg_y_to_njit(vx, vy, vz):
    """Return (length, rw, rx, ry, rz) aligning NEG_Y to (vx, vy, vz)."""
    length = math.sqrt(vx * vx + vy * vy + vz * vz)
    if length <= 0.0:
        return 0.0, 1.0, 0.0, 0.0, 0.0
    if vy / length == 1.0:
        return length, 0.0, 1.0, 0.0, 0.0
    rw, rx, ry, rz = qfrom_to_s(0.0, -1.0, 0.0, vx, vy, vz)
    return length, rw, rx, ry, rz
