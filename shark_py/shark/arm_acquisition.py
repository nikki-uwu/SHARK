"""First controller-arm acquisition check for the Python replay heading consumer.

A single upper-arm yaw can trade against an unknown elbow-to-controller radius.
Only challenge a weak first unilateral correction, and preserve the original target
when the completed solve cannot be reproduced from its native arm workspace.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from shark_py.shark import bg_reference_estimator as bgref


@njit(cache=True, nogil=True)
def heading_consumer_yaw(bg, identity, alternate_yaw):
    """Match the native publication and epoch before handing AHR a separate vector."""
    if (identity[0] and bg.pub_u8[bgref.BG_PU_VALID]
            and bg.pub_i64[bgref.BG_PI_SOLVE_SEQ] == identity[1]
            and bg.pub_i64[bgref.BG_PI_RC] == identity[2]
            and bg.pub_i64[bgref.BG_PI_MOUNT_EPOCH] == identity[3]
            and bg.ingest_i64[bgref.BG_I_CURRENT_RC] == identity[2]
            and bg.ingest_i64[bgref.BG_I_CURRENT_MOUNT_EPOCH] == identity[3]
            and bg.ingest_i64[bgref.BG_I_SOLVE_EPOCH] == identity[4]
            and bg.ingest_i64[bgref.BG_I_RECENTER_EPOCH] == identity[5]):
        return alternate_yaw
    return bg.pub_psi


def _pending_key(bg):
    i = bg.pend_i64
    return tuple(int(i[k]) for k in (
        bgref.BG_DI_SOLVE_SEQ, bgref.BG_DI_RC, bgref.BG_DI_MOUNT_EPOCH,
        bgref.BG_DI_SOLVE_EPOCH, bgref.BG_DI_RECENTER_EPOCH))


def _wrap(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def _possible_radius_switch(bg, count):
    # The native G6 check needs two consecutive low-scatter residual excursions.
    obs = bg.arena_grid_obs
    weights = bg.arena_grid_locw
    first_clean = None
    last_absolute = last_relative = 0
    absolute_count = relative_count = 0
    for j in range(count):
        off = bgref.HMM_BIN_META_OFF + j * bgref.HMM_BIN_META_STRIDE
        quality = weights[bgref.LOCW_BIN_HAS_RES + j]
        if (quality < 0.5 or weights[bgref.LOCW_BIN_SWAP + j] > 0.5
                or obs[off + bgref.BM_MAD_RES] > 0.015):
            absolute_count = relative_count = last_absolute = last_relative = 0
            continue
        median = obs[off + bgref.BM_MED_RES]
        suspect = weights[bgref.LOCW_BIN_MED_ABS + j] > 0.055 or quality >= 1.5
        absolute = int(np.sign(median)) if suspect and abs(median) > 0.05 else 0
        absolute_count = (absolute_count + 1 if absolute == last_absolute else 1) if absolute else 0
        last_absolute = absolute
        if absolute_count >= 2:
            return True
        if first_clean is None:
            if not suspect:
                first_clean = median
            continue
        delta = median - first_clean
        relative = int(np.sign(delta)) if suspect and abs(delta) > 0.05 else 0
        relative_count = (relative_count + 1 if relative == last_relative else 1) if relative else 0
        last_relative = relative
        if relative_count >= 2:
            return True
    return False


def _left_workspace(bg, last, n_segments, start, end_time, lag):
    # The native routine packs the right side last. Re-run the unmodified left-arm
    # routine on private working arrays. Both optical controllers remain available
    # to its swap check. All published fields and the real priors remain untouched.
    clone = bgref.BgRefState(**{
        name: getattr(bg, name).copy(order="K") if name.startswith("arena_") else getattr(bg, name)
        for name in bg._fields})
    work = clone.arena_work_f64
    snap = clone.arena_grid_locw
    size = 2 * bgref.ARM_HMM_K
    work[bgref.WK_LOG_P_EXIT_ARM:bgref.WK_LOG_P_EXIT_ARM + size] = snap[
        bgref.LOCW_ARM_PRIOR_SNAP:bgref.LOCW_ARM_PRIOR_SNAP + size]
    for side in range(2):
        pos = bgref.LOCW_ARM_SNAP_META + side
        clone.arena_work_bool[bgref.WKB_ARM_PRIOR_V + side] = snap[pos] > 0.5
        clone.arena_work_i32[bgref.WKI_ARM_PRIOR_RC + side] = round(snap[pos + 2])
        work[bgref.WK_ARM_PRIOR_T + side] = snap[pos + 4]
        work[bgref.WK_ARM_DEFF_PREV + side] = snap[pos + 6]
    epoch_start = last
    while epoch_start > 0:
        if clone.arena_seg_bool[0, epoch_start] and clone.arena_seg_i32[3, epoch_start] in (2, 3, 6):
            break
        epoch_start -= 1
    stride = bg.solve_f64[bgref.BG_SF_SOLVE_STRIDE_S]
    mask = bgref._bgref_run_arm_hmm_njit(
        clone, epoch_start, n_segments, start, end_time, lag,
        max(0.0, end_time + stride - bgref.WINDOW_S),
        bool(bg.solve_u8[bgref.BG_SU_WARM_START]), True, False,
        work[bgref.WK_VEC9_I:bgref.WK_VEC9_I + 9].copy(), work[bgref.WK_VEC9_J:bgref.WK_VEC9_J + 9].copy())
    return clone if mask & 1 else None


@njit(cache=True, nogil=True)
def _collect(bg, side, count, latest, length, radius, width, distance):
    """Use exactly MAIN's physical frame gates, bin weights and selected samples."""
    weights = np.zeros(count)
    centers = np.zeros((count, 4))
    ids = np.empty((count, 128), np.int32)
    used = np.zeros(count, np.int32)
    data = bg.arena_trk_a
    for j in range(count):
        off = bgref.HMM_BIN_META_OFF + j * bgref.HMM_BIN_META_STRIDE
        obs = bg.arena_grid_obs
        segment = int(round(obs[off + bgref.BM_SEG]))
        w = obs[off + bgref.BM_WEFF]
        if w <= 0.0 or bg.arena_seg_i32[2, segment] != bg.arena_seg_i32[2, latest]:
            continue
        first = int(round(obs[off + bgref.BM_Q0]))
        end = int(round(obs[off + bgref.BM_Q1]))
        valid = np.empty(end - first, np.int32)
        selected = np.empty(bgref.HUBER_CAP, np.int32)
        lower = max(0.10, abs(length - radius) + 0.04)
        upper = min(math.sqrt(length**2 + radius**2 + 2 * length * radius * bgref.COS_40_DEG),
                    length + radius + 0.15)
        _, n = bgref._arm_sub_ok(data, first, end, lower, upper, True, radius, 60, valid, selected)
        if n < 5 or n > ids.shape[1]:
            continue
        weights[j] = w
        used[j] = n
        for h in range(n):
            ids[j, h] = selected[h]
            pos = selected[h] * bgref.ARM_PACK_STRIDE
            ij = 3 * int(data[pos + 9])
            tb = bg.arena_trk_b
            sx, sy, sz = bgref._arm_sh_pos(bg.arena_hmd_ahf, tb, ij, width * (2 * side - 1), distance)
            x, y, z = data[pos + 6] - sx, data[pos + 7] - sy, data[pos + 8] - sz
            ax, ay, az = tb[ij], tb[ij + 1], tb[ij + 2]
            c = bgref.ARM_CH_COL1_OFF + ij
            bx, by, bz = tb[c], tb[c + 1], tb[c + 2]
            rx = ax*x + ay*y + az*z
            ry = bx*x + by*y + bz*z
            rz = (ay*bz - az*by)*x + (az*bx - ax*bz)*y + (ax*by - ay*bx)*z
            centers[j, 0] += rx / n
            centers[j, 1] += ry / n
            centers[j, 2] += rz / n
            centers[j, 3] += (rx*rx + ry*ry + rz*rz) / n
        centers[j, 3] = max(0.0, (centers[j, 3] - np.sum(centers[j, :3]**2)) / 3.0)
    return weights, centers, ids, used


@njit(cache=True, nogil=True)
def _length_scores(data, ids, used, length, angles, radii, weights, unpooled):
    # The first two angles are the current and proposed corrections. The remainder
    # describe the local competing yaw modes at unknown elbow-to-controller radius.
    scores = np.zeros((len(angles), len(radii)))
    base_scores = np.zeros((2, len(radii)))
    tau2 = bgref.ARM_HMM_CAUCHY_DELTA_M ** 2
    for j, n in enumerate(used):
        if n == 0:
            continue
        for index, angle in enumerate(angles):
            a = math.radians(angle)
            co, si = math.cos(a), math.sin(a)
            for k, radius in enumerate(radii):
                loss = 0.0
                for h in range(n):
                    pos = ids[j, h] * bgref.ARM_PACK_STRIDE
                    r2 = data[pos + 3] - 2*length*(data[pos + 1]*co + data[pos + 2]*si)
                    residual = math.sqrt(max(1.e-12, r2)) - radius
                    loss += math.log1p(residual*residual / tau2)
                val = -loss * tau2 / (2 * bgref.ARM_HMM_SIGMA_GEOM_M**2 * n)
                scores[index, k] += weights[j] * val
                if index < 2:
                    base_scores[index, k] += unpooled[j] * val
    return scores, base_scores


def _log_sum_exp(x, axis):
    peak = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(peak + np.log(np.exp(x - peak).sum(axis=axis, keepdims=True)), axis=axis)


def _prefers_current(bg, side, latest, count, held, requested, radius, bones):
    length = float(bones[bgref.BONE_UARM_LEN])
    forearm = float(bones[bgref.BONE_LARM_LEN])
    w, centers, ids, used = _collect(bg, side, count, latest, length, radius,
                                    0.5*bones[bgref.BONE_SH_W], bones[bgref.BONE_SH_DIST])
    if np.count_nonzero(w) < 2:
        return False
    ca, sa = math.cos(math.radians(held)), math.sin(math.radians(held))
    first = second = 0.0
    for j in np.flatnonzero(w):
        p = ids[j, :used[j]] * bgref.ARM_PACK_STRIDE
        a, b, c = (bg.arena_trk_a[p + k].astype(np.float64) for k in (1, 2, 3))
        separation = np.sqrt(np.maximum(1.e-12, c - 2*length*(a*ca + b*sa)))
        slope = length*(a*sa - b*ca)/separation
        first += w[j]*slope.mean()
        second += w[j]*np.square(slope).mean()
    if first**2 <= 0.5 * w.sum() * max(second, 1.e-18):
        return False

    position = centers[:, :3]
    distance2 = np.sum((position[:, None] - position[None, :])**2, axis=2)
    variance = 0.10**2 + centers[:, 3, None] + centers[None, :, 3]
    overlap = (0.10**2 / variance)**1.5 * np.exp(-0.5 * distance2 / variance)
    np.fill_diagonal(overlap, 0.0)
    decorrelated = w / np.maximum(1.0, w + 0.5*(overlap @ w))
    radii = np.arange(max(0.05, forearm - 0.06), forearm + 0.1451, 0.005)
    angles = np.r_[held, requested, held + np.arange(-60.0, 60.1, 2.0)]
    score, base = _length_scores(bg.arena_trk_a, ids, used, length, angles, radii, decorrelated, w)
    prior = -np.minimum(0.5*((radii - forearm - 0.095)/0.025)**2,
                        0.5*((radii - forearm - 0.015)/0.025)**2 + 2.5)
    score += prior
    base += prior
    if np.diff(_log_sum_exp(score[:2], 1))[0] > 0.0 or np.diff(_log_sum_exp(base, 1))[0] > 0.0:
        return False
    profile = score[2:]
    modes = angles[2:][profile.argmax(axis=0)]
    length_weights = _log_sum_exp(profile, 0)
    length_weights = np.exp(length_weights - _log_sum_exp(length_weights, 0))
    opposite = _wrap(modes - held) * _wrap(requested - held) <= 0.0
    return float(length_weights[opposite].sum()) >= 0.05


def _check_window(bg, side, held, target, sigma):
    if abs(_wrap(target - held)) > 1.6448536269514722 * sigma:
        return False
    i = bg.solve_i64
    start, end = int(i[bgref.BG_SI_START_SEQ]), int(i[bgref.BG_SI_END_SEQ])
    ends = np.flatnonzero(bg.arena_seg_i32[1] == i[bgref.BG_SI_N_WIN])
    if not len(ends):
        return False
    n_segments = int(ends[0]) + 1
    valid = bg.arena_seg_bool[1, :n_segments]
    indices = np.flatnonzero(valid)
    if not len(indices):
        return False
    latest = int(indices[-1])
    first = latest
    while first > 0 and bg.arena_seg_i32[6, first-1] == bg.arena_seg_i32[6, latest]:
        first -= 1
    duration = bg.arena_seg_f64[1, first:n_segments] - bg.arena_seg_f64[0, first:n_segments]
    count = min(bgref.ARM_HMM_MAX_BINS, int(np.maximum(1, np.ceil(
        duration[valid[first:n_segments]] / bgref.ARM_HMM_DT_BIN_S)).sum()))
    if count == 0:
        return False
    t = float(bg.snap_t[(end-1) & bgref.RING_MASK])
    lag = float(bg.solve_f64[bgref.BG_SF_LAG_S])
    read = bg if side else _left_workspace(bg, n_segments-1, n_segments, start, t, lag)
    if read is None:
        return False
    work = read.arena_work_f64
    obs = read.arena_grid_obs
    stride = bgref.HMM_BIN_META_STRIDE
    offsets = bgref.HMM_BIN_META_OFF + np.arange(count)*stride
    last_bins = offsets[obs[offsets + bgref.BM_SEG].round().astype(int) == latest]
    if not len(last_bins):
        return False
    t_rel = max(0.0, t - lag - bg.arena_seg_f64[0, latest])
    nearest = last_bins[np.argmin(abs(obs[last_bins + bgref.BM_TREL] - t_rel))]
    raw_yaw = math.degrees(bgref._interp_strided_yaw(
        obs, int(last_bins[0]+bgref.BM_TREL), stride,
        obs, int(last_bins[0]+bgref.BM_THSM), stride, len(last_bins), t_rel))
    if abs(_wrap(raw_yaw-target)) > 0.001 or abs(obs[nearest+bgref.BM_SIGLOC] - sigma) > 0.001:
        return False
    if _possible_radius_switch(read, count):
        return False
    bones = bg.priors_f64[bgref.PR_BONES_SNAP:bgref.PR_BONES_SNAP+13]
    radius = float(work[bgref.WK_ARM_CAND_DEFF+side])
    # After an accepted grip-mode switch the old bins can use another radius.
    # Preserve the native target in that case, even if the refitted residuals look clean.
    gl = read.arena_grid_locw
    n_ok = int(round(gl[bgref.LOCW_SEG_OK_END+n_segments-1]))
    ri = (start + np.arange(int(bg.arena_seg_i32[1, n_segments-1]))) & bgref.RING_MASK
    flag = bgref.RFLAG_HAS_L_ARM if side == 0 else bgref.RFLAG_HAS_R_ARM
    presence = (bg.snap_flags[ri] & flag) != 0
    hotplug = np.any(presence[1:] & ~presence[:-1] & (bg.snap_t[ri[1:]] >= bg.arena_seg_f64[0, first]))
    hard = bg.arena_seg_bool[0, first] and int(bg.arena_seg_i32[3, first]) in (2, 3, 6)
    prev = gl[bgref.LOCW_ARM_SNAP_META+6+side] if bg.solve_u8[bgref.BG_SU_WARM_START] and not hard and not hotplug else 0.0
    original = bgref._arm_estimate_deff_njit(
        read.arena_trk_a, 0, n_ok, float(bones[bgref.BONE_UARM_LEN]), float(bones[bgref.BONE_LARM_LEN]), float(prev), True)
    if abs(original - radius) > 1.e-7:
        return False
    return _prefers_current(read, side, latest, count, held, target, radius, bones)


class ArmAcquisition:
    """One scheduler-owned pending/active sidecar; the BgRef worker evaluates the frozen input."""
    def __init__(self):
        self.identity = np.zeros(6, np.int64)
        self.yaw = np.zeros(9)
        self._acquired_epoch = None
        self._dispatch = None
        self._pending = None

    def snapshot(self, bg, applied):
        epoch = tuple(int(bg.ingest_i64[k]) for k in (
            bgref.BG_I_CURRENT_RC, bgref.BG_I_CURRENT_MOUNT_EPOCH,
            bgref.BG_I_SOLVE_EPOCH, bgref.BG_I_RECENTER_EPOCH))
        self._dispatch = (epoch, float(applied[7]), float(applied[8]))
        self._pending = None

    def assess(self, bg):
        dispatch = self._dispatch
        self._dispatch = self._pending = None
        if dispatch is None or not bg.pend_u8[bgref.BG_DU_VALID]:
            return
        key = _pending_key(bg)
        mask = int(bg.pend_i64[bgref.BG_DI_ARM_MASK])
        if not mask or key[1:] != dispatch[0]:
            return
        slot, held = -1, 0.0
        if key[1:] != self._acquired_epoch and mask in (1, 2):
            side = int(mask == 2)
            held = dispatch[side+1]
            if _check_window(bg, side, held, float(bg.pend_psi[7+side]), float(bg.pend_sig[7+side])):
                slot = 7+side
        self._pending = (key, slot, held)

    def publish(self, bg):
        # Called only after the actual native publisher accepts the raw result and
        # after the worker finishes. Invalid/replaced pending decisions cannot activate.
        self.identity[0] = 0
        pending = self._pending
        self._pending = None
        if pending is None:
            return
        key, slot, held = pending
        if key != _pending_key(bg) or tuple(bg.pub_i64[:3]) != key[:3]:
            return
        if slot < 0:
            self._acquired_epoch = key[1:]
        else:
            self.yaw[:] = bg.pub_psi
            self.yaw[slot] = held
            self.identity[1:6] = key
            self.identity[0] = 1
