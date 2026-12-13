"""Stage 0-2 Unified SysID pipeline (Preprocess, O_24 Polarity, Stand Anchor, Roles, Coresets, S^1 Init).

Idiomatic NumPy implementation with coarse compiled kernels (`calib_unified_s012_kernels.py`,
K1-K3) for stateful 40 Hz stream scans, branch-and-bound role DFS, and greedy FPS coresets.
Canonical internal quaternions are [w, x, y, z] float64 (CaptureInput.quat_order converted at
Stage 0A entry). Pure ASCII.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit

from shark_py.shark.analytical_smooth_spine import compute_raw_deltas_rad_njit
from shark_py.shark.blind_tracker_auto_id import SwapCandidate
from shark_py.shark.calib_unified_s012_kernels import (
    bin_and_despike_accel,
    detect_hmd_step_and_splice,
    fps_white_balls_kernel,
    prep_ctrl_pos,
    prep_ctrl_rot,
    role_bnb_dfs,
    stream_resample_map,
    zero_phase_filter_chunks,
)
from shark_py.shark.calib_unified_types import (
    BONE_HEAD,
    BONE_LOWER_ARM,
    BONE_NECK,
    BONE_SHOULDERS_DISTANCE,
    BONE_SHOULDERS_WIDTH,
    BONE_UPPER_ARM,
    FC_WORK_HZ,
    GAP_RESET_S,
    MAX_BODY_SLOTS,
    NR_NULL_CTRL,
    NR_NULL_EDGE,
    NR_NULL_HINGE,
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_L_FOOT,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_L_UA,
    SLOT_NAMES,
    SLOT_R_FOOT,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_R_UA,
    SLOT_WAIST,
    AccelPolarityFault,
    ArmCoresetData,
    CaptureInput,
    PreprocessedCapture,
    SolveConfig,
    Stage0PolarityResult,
    Stage0To2Output,
    Stage1AnchorResult,
    Stage1AzimuthResult,
    Stage1RoleResult,
    Stage2CoresetResult,
    StandAnchorInput,
    TridiagVarPro,
    active_tree_edges,
    compute_stance_episodes,
    is_custom_calibrated_shoulders_width,
    is_live_stand_lock,
    maybe_yield as _maybe_yield,
    quats_to_mats,
    rot_y_batch,
    so3_exp_batch,
    so3_log_batch,
    tridiag_varpro_eval_cost_xz,
    tridiag_varpro_factor,
    tridiag_varpro_solve_xz,
    xyzw_to_wxyz,
)
from shark_py.shark.ik_math import (
    DEG_TO_RAD,
    O24_COUNT,
    O24_IDX_IDENTITY,
    O24_IDX_RX180,
    O24_IDX_RY180,
    O24_IDX_RZ180,
    OCTAHEDRAL_O24_LABELS,
    OCTAHEDRAL_O24_MATS,
    RAD_TO_DEG,
    cyclic_jacobi_symmetric,
    hmd_yaw_rad_from_mat3,
    is_finite_quat,
    median_small,
    percentile_sorted,
    project_to_so3,
    quat_to_mat3_wxyz,
    rot_y_mat3,
    solve_spd_cholesky,
    svd_2x2_scatter,
    wrap_deg,
    wrap_rad,
    zp_filtfilt_exact,
)

_TWO_PI: float = 2.0 * math.pi
_O24_MATS_3X3: np.ndarray = OCTAHEDRAL_O24_MATS.reshape(O24_COUNT, 3, 3)


def _round_to_int(x: float) -> int:
    return int(math.floor(x + 0.5))


# ---------------------------------------------------------------------------
# Explicit-order NumPy 3x3 / vector helpers (R1: bit-identical to ik_math)
# ---------------------------------------------------------------------------


def _mm_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Batch 3x3 matrix multiply A @ B in exact left-to-right 3-term sum order."""
    out = np.empty(np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (3, 3), dtype=np.float64)
    for r in range(3):
        a0, a1, a2 = a[..., r, 0], a[..., r, 1], a[..., r, 2]
        for c in range(3):
            out[..., r, c] = a0 * b[..., 0, c] + a1 * b[..., 1, c] + a2 * b[..., 2, c]
    return out


def _mm_tb_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Batch 3x3 multiply A @ B^T in exact ik_math.mat3_mul_trans_b order."""
    out = np.empty(np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (3, 3), dtype=np.float64)
    for r in range(3):
        a0, a1, a2 = a[..., r, 0], a[..., r, 1], a[..., r, 2]
        for c in range(3):
            out[..., r, c] = a0 * b[..., c, 0] + a1 * b[..., c, 1] + a2 * b[..., c, 2]
    return out


def _mv_batch(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Batch 3x3 matrix-vector product R @ v in exact ik_math.mat3_mul_vec order."""
    out = np.empty(np.broadcast_shapes(r.shape[:-2], v.shape[:-1]) + (3,), dtype=np.float64)
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    out[..., 0] = r[..., 0, 0] * vx + r[..., 0, 1] * vy + r[..., 0, 2] * vz
    out[..., 1] = r[..., 1, 0] * vx + r[..., 1, 1] * vy + r[..., 1, 2] * vz
    out[..., 2] = r[..., 2, 0] * vx + r[..., 2, 1] * vy + r[..., 2, 2] * vz
    return out


def _mtv_batch(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Batch 3x3 matrix-transpose-vector product R^T @ v in exact ik_math.mat3_mul_trans_vec order."""
    out = np.empty(np.broadcast_shapes(r.shape[:-2], v.shape[:-1]) + (3,), dtype=np.float64)
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    out[..., 0] = r[..., 0, 0] * vx + r[..., 1, 0] * vy + r[..., 2, 0] * vz
    out[..., 1] = r[..., 0, 1] * vx + r[..., 1, 1] * vy + r[..., 2, 1] * vz
    out[..., 2] = r[..., 0, 2] * vx + r[..., 1, 2] * vy + r[..., 2, 2] * vz
    return out


def _build_k_world_batch(r: np.ndarray, w: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Batch K_w * R = ([alpha]_x + [omega]_x^2) * R matching build_k_world_on_mat3 bit-for-bit."""
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    ax, ay, az = alpha[..., 0], alpha[..., 1], alpha[..., 2]
    kw0 = -(wy * wy + wz * wz)
    kw1 = -az + wx * wy
    kw2 = ay + wx * wz
    kw3 = az + wx * wy
    kw4 = -(wx * wx + wz * wz)
    kw5 = -ax + wy * wz
    kw6 = -ay + wx * wz
    kw7 = ax + wy * wz
    kw8 = -(wx * wx + wy * wy)
    r0, r1, r2 = r[..., 0, 0], r[..., 0, 1], r[..., 0, 2]
    r3, r4, r5 = r[..., 1, 0], r[..., 1, 1], r[..., 1, 2]
    r6, r7, r8 = r[..., 2, 0], r[..., 2, 1], r[..., 2, 2]
    out = np.empty(r.shape, dtype=np.float64)
    out[..., 0, 0] = kw0 * r0 + kw1 * r3 + kw2 * r6
    out[..., 0, 1] = kw0 * r1 + kw1 * r4 + kw2 * r7
    out[..., 0, 2] = kw0 * r2 + kw1 * r5 + kw2 * r8
    out[..., 1, 0] = kw3 * r0 + kw4 * r3 + kw5 * r6
    out[..., 1, 1] = kw3 * r1 + kw4 * r4 + kw5 * r7
    out[..., 1, 2] = kw3 * r2 + kw4 * r5 + kw5 * r8
    out[..., 2, 0] = kw6 * r0 + kw7 * r3 + kw8 * r6
    out[..., 2, 1] = kw6 * r1 + kw7 * r4 + kw8 * r7
    out[..., 2, 2] = kw6 * r2 + kw7 * r5 + kw8 * r8
    return out


def _seq_sum_1d(a: np.ndarray, init: float = 0.0) -> float:
    """Left-to-right sequential float64 sum (R1: avoids NumPy pairwise reordering)."""
    flat = a.ravel()
    if flat.size == 0:
        return init
    if init == 0.0:
        return float(np.cumsum(flat, dtype=np.float64)[-1])
    buf = np.empty(flat.size + 1, dtype=np.float64)
    buf[0] = init
    buf[1:] = flat
    return float(np.cumsum(buf, dtype=np.float64)[-1])


def _seq_sum_axis(a: np.ndarray, axis: int = -1) -> np.ndarray:
    """Left-to-right sequential float64 sum along one axis (R1)."""
    if a.shape[axis] == 0:
        shape = list(a.shape)
        shape.pop(axis)
        return np.zeros(shape, dtype=np.float64)
    cs = np.cumsum(a, axis=axis, dtype=np.float64)
    return np.take(cs, -1, axis=axis)


def _renorm_quats_inplace(q_wxyz: np.ndarray) -> None:
    """Renormalize (n, 4) canonical [w, x, y, z] quaternions in place (fallback to identity)."""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        qw, qx, qy, qz = q_wxyz[:, 0], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3]
        nm = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        ok = np.isfinite(nm) & (nm > 1e-12)
        inv = np.where(ok, 1.0 / np.where(ok, nm, 1.0), 0.0)
        q_wxyz[:, 0] = np.where(ok, qw * inv, 1.0)
        q_wxyz[:, 1] = np.where(ok, qx * inv, 0.0)
        q_wxyz[:, 2] = np.where(ok, qy * inv, 0.0)
        q_wxyz[:, 3] = np.where(ok, qz * inv, 0.0)


def _align_quat_hemisphere_inplace(q_wxyz: np.ndarray) -> np.ndarray:
    """Ensure dot(q[u-1], q[u]) >= 0 along axis 0 in place; returns |dot(q[u-1], q[u])| for u >= 1."""
    n = q_wxyz.shape[0]
    if n <= 1:
        return np.empty(0, dtype=np.float64)
    dots = (
        q_wxyz[:-1, 0] * q_wxyz[1:, 0]
        + q_wxyz[:-1, 1] * q_wxyz[1:, 1]
        + q_wxyz[:-1, 2] * q_wxyz[1:, 2]
        + q_wxyz[:-1, 3] * q_wxyz[1:, 3]
    )
    abs_dots = np.abs(dots)
    if not np.any(dots == 0.0):
        flips = (np.cumsum(dots < 0.0, dtype=np.int64) & 1) != 0
        q_wxyz[1:][flips] *= -1.0
    else:
        sign = 1.0
        for u in range(1, n):
            if sign * float(dots[u - 1]) < 0.0:
                sign = -1.0
                q_wxyz[u] *= -1.0
            else:
                sign = 1.0
    return abs_dots


# ---------------------------------------------------------------------------
# Shared Signal & Algebraic Helpers (UCS:368-576, 7446-7462)
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def rolling_mean_same(src: np.ndarray, win: int, out: np.ndarray) -> None:
    """Frozen API: centered rolling mean over window `win` (padded with 0 outside [0, n))."""
    n = src.size
    if n == 0:
        return
    w = win if win > 1 else 1
    half_l = w >> 1
    half_r = w - 1 - half_l
    psum = np.empty(n + 1, np.float64)
    psum[0] = 0.0
    for i in range(n):
        psum[i + 1] = psum[i] + np.float64(src[i])
    inv_w = 1.0 / float(w)
    for i in range(n):
        lo = i - half_l
        if lo < 0:
            lo = 0
        hi = i + half_r + 1
        if hi > n:
            hi = n
        out[i] = (psum[hi] - psum[lo]) * inv_w


def percentile_copy(src: np.ndarray, pct: float) -> float:
    """Compute exact ik_math.percentile_sorted on a sorted copy of `src`."""
    arr = np.asarray(src, dtype=np.float64).ravel()
    if arr.size <= 0:
        return 0.0
    tmp = np.sort(arr)
    return float(percentile_sorted(tmp, tmp.size, float(pct)))


def omega_world_from_quats(
    q_wxyz: np.ndarray,
    dt: float,
    out_w: np.ndarray,
    valid: np.ndarray | None = None,
) -> None:
    """Compute world-frame angular velocity via central/one-sided SO(3) log differences."""
    q = np.ascontiguousarray(q_wxyz, dtype=np.float64).reshape(-1, 4)
    n = q.shape[0]
    out = out_w.reshape(n, 3)
    out.fill(0.0)
    if valid is None:
        if n < 3:
            return
    elif n <= 1:
        return
    inv_dt = 1.0 / (float(dt) if float(dt) > 1e-4 else 1e-4)
    inv_2dt = 0.5 * inv_dt
    mats = quats_to_mats(q)
    if valid is None:
        d_r = _mm_tb_batch(mats[2:], mats[:-2])
        out[1:-1] = so3_log_batch(d_r) * inv_2dt
        out[0] = out[1]
        out[-1] = out[-2]
        return
    v = np.ascontiguousarray(valid, dtype=np.bool_).ravel()[:n]
    has_prev = np.zeros(n, dtype=np.bool_)
    has_next = np.zeros(n, dtype=np.bool_)
    has_prev[1:] = v[:-1]
    has_next[:-1] = v[1:]
    both = v & has_prev & has_next
    only_next = v & (~has_prev) & has_next
    only_prev = v & has_prev & (~has_next)
    active = both | only_next | only_prev
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return
    p_idx = np.where(both[idx] | only_prev[idx], idx - 1, idx)
    n_idx = np.where(both[idx] | only_next[idx], idx + 1, idx)
    scale = np.where(both[idx], inv_2dt, inv_dt)
    d_r = _mm_tb_batch(mats[n_idx], mats[p_idx])
    out[idx] = so3_log_batch(d_r) * scale[:, None]


def uniform_grad(
    src: np.ndarray,
    dt: float,
    out: np.ndarray,
    valid: np.ndarray | None = None,
    d: int | None = None,
) -> None:
    """Compute central/one-sided uniform-dt time derivative respecting optional valid mask."""
    arr = np.ascontiguousarray(src, dtype=np.float64)
    d_eff = (arr.shape[-1] if arr.ndim >= 2 else 1) if d is None else int(d)
    s2 = arr.reshape(-1, d_eff)
    n = s2.shape[0]
    o2 = out.reshape(n, d_eff)
    if n <= 1:
        o2.fill(0.0)
        return
    inv_dt = 1.0 / (float(dt) if float(dt) > 1e-4 else 1e-4)
    inv_2dt = 0.5 * inv_dt
    if valid is None:
        o2[0] = (s2[1] - s2[0]) * inv_dt
        if n > 2:
            o2[1:-1] = (s2[2:] - s2[:-2]) * inv_2dt
        o2[-1] = (s2[-1] - s2[-2]) * inv_dt
        return
    v = np.ascontiguousarray(valid, dtype=np.bool_).ravel()[:n]
    o2.fill(0.0)
    has_prev = np.zeros(n, dtype=np.bool_)
    has_next = np.zeros(n, dtype=np.bool_)
    has_prev[1:] = v[:-1]
    has_next[:-1] = v[1:]
    both = np.flatnonzero(v & has_prev & has_next)
    only_next = np.flatnonzero(v & (~has_prev) & has_next)
    only_prev = np.flatnonzero(v & has_prev & (~has_next))
    if both.size:
        o2[both] = (s2[both + 1] - s2[both - 1]) * inv_2dt
    if only_next.size:
        o2[only_next] = (s2[only_next + 1] - s2[only_next]) * inv_dt
    if only_prev.size:
        o2[only_prev] = (s2[only_prev] - s2[only_prev - 1]) * inv_dt


# ---------------------------------------------------------------------------
# Stage 0A: Zero-Phase 40 Hz Streaming Preprocessing (UCS:732-1835)
# ---------------------------------------------------------------------------


def _compute_max_hmd_norm(hmd_pos: np.ndarray) -> float:
    fin = np.isfinite(hmd_pos[:, 0]) & np.isfinite(hmd_pos[:, 1]) & np.isfinite(hmd_pos[:, 2])
    if not np.any(fin):
        return 0.0
    p = hmd_pos[fin]
    n2 = p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1] + p[:, 2] * p[:, 2]
    return math.sqrt(float(np.max(n2)))


def _hmd_uninit_mask(hmd_pos: np.ndarray, max_hmd_norm: float) -> np.ndarray:
    fin = np.isfinite(hmd_pos[:, 0]) & np.isfinite(hmd_pos[:, 1]) & np.isfinite(hmd_pos[:, 2])
    if max_hmd_norm > 0.25:
        near_zero = (
            (np.abs(hmd_pos[:, 0]) < 1e-6)
            & (np.abs(hmd_pos[:, 1]) < 1e-6)
            & (np.abs(hmd_pos[:, 2]) < 1e-6)
        )
        return (~fin) | near_zero
    return ~fin


def _build_startup_uninit_imu_mask(
    hmd_pos: np.ndarray,
    q_raw: np.ndarray,
    conn_mat: np.ndarray,
    active_slots: np.ndarray,
    raw_idx_for_slot: np.ndarray,
    max_hmd_norm: float,
) -> np.ndarray:
    n_raw = hmd_pos.shape[0]
    uninit = np.zeros(n_raw, dtype=np.bool_)
    n_act = active_slots.size
    if n_act < 3 or n_raw < 2:
        return uninit
    act_bi = raw_idx_for_slot[active_slots]
    q_act = q_raw[:, act_bi, :]
    c_act = conn_mat[:, act_bi]
    qv2 = q_act[..., 1] * q_act[..., 1] + q_act[..., 2] * q_act[..., 2] + q_act[..., 3] * q_act[..., 3]
    is_ident = c_act & (np.abs(np.abs(q_act[..., 0]) - 1.0) < 1e-6) & (qv2 < 1e-12)
    ident_cnt = np.sum(is_ident, axis=1)
    below3 = ident_cnt < 3
    if not np.any(below3):
        return uninit
    prefix_end = int(np.argmax(below3))
    if prefix_end <= 0 or prefix_end >= n_raw:
        return uninit

    hmd_was_uninit = bool(np.any(_hmd_uninit_mask(hmd_pos[:prefix_end], max_hmd_norm)))
    jump_cnt = 0
    for ai in range(n_act):
        bi = int(act_bi[ai])
        non_ident_conn = c_act[:, ai] & (~is_ident[:, ai])
        if not np.any(non_ident_conn):
            continue
        s_end = int(np.argmax(non_ident_conn))
        if s_end <= 0 or (not np.any(is_ident[:s_end, ai])):
            continue
        ri_check_end = min(n_raw - 1, s_end + 4)
        jumped = False
        for ri1 in range(s_end, ri_check_end + 1):
            if not conn_mat[ri1, bi]:
                continue
            bw, bx, by, bz = (
                float(q_raw[ri1, bi, 0]),
                float(q_raw[ri1, bi, 1]),
                float(q_raw[ri1, bi, 2]),
                float(q_raw[ri1, bi, 3]),
            )
            nb = math.sqrt(bw * bw + bx * bx + by * by + bz * bz)
            if nb <= 1e-9:
                continue
            if conn_mat[ri1 - 1, bi]:
                aw, ax, ay, az = (
                    float(q_raw[ri1 - 1, bi, 0]),
                    float(q_raw[ri1 - 1, bi, 1]),
                    float(q_raw[ri1 - 1, bi, 2]),
                    float(q_raw[ri1 - 1, bi, 3]),
                )
                na = math.sqrt(aw * aw + ax * ax + ay * ay + az * az)
                if na <= 1e-9:
                    continue
                dot_i = abs(aw * bw + ax * bx + ay * by + az * bz) / (na * nb)
            elif ri1 == s_end:
                dot_i = abs(bw) / nb
            else:
                continue
            if dot_i < 0.0:
                dot_i = 0.0
            elif dot_i > 1.0:
                dot_i = 1.0
            if dot_i < 0.9962:
                jumped = True
                break
        if jumped:
            jump_cnt += 1
    if jump_cnt >= 3 or hmd_was_uninit:
        uninit[:prefix_end] = True
    return uninit


def mask_per_slot_startup_identity_prefix(
    q_wxyz_u: np.ndarray,
    ok_u: np.ndarray,
    had_global_uninit: bool,
) -> None:
    """Mask per-slot uninitialized identity-quat startup prefix before zero-phase filtering (UCS:862-916)."""
    n_u = ok_u.size
    if n_u == 0:
        return
    qv2 = (
        q_wxyz_u[:, 1] * q_wxyz_u[:, 1]
        + q_wxyz_u[:, 2] * q_wxyz_u[:, 2]
        + q_wxyz_u[:, 3] * q_wxyz_u[:, 3]
    )
    is_ident = ok_u & (np.abs(np.abs(q_wxyz_u[:, 0]) - 1.0) < 1e-6) & (qv2 < 1e-12)
    non_ident_ok = ok_u & (~is_ident)
    if not np.any(non_ident_ok):
        return
    slot_prefix_end = int(np.argmax(non_ident_ok))
    if slot_prefix_end <= 0 or (not np.any(is_ident[:slot_prefix_end])):
        return
    slot_connect_jump = had_global_uninit
    if not slot_connect_jump:
        check_end = min(n_u - 1, slot_prefix_end + 3)
        for uj in range(slot_prefix_end, check_end + 1):
            if not ok_u[uj]:
                continue
            if ok_u[uj - 1]:
                dot_step = abs(
                    float(q_wxyz_u[uj - 1, 0]) * float(q_wxyz_u[uj, 0])
                    + float(q_wxyz_u[uj - 1, 1]) * float(q_wxyz_u[uj, 1])
                    + float(q_wxyz_u[uj - 1, 2]) * float(q_wxyz_u[uj, 2])
                    + float(q_wxyz_u[uj - 1, 3]) * float(q_wxyz_u[uj, 3])
                )
            elif uj == slot_prefix_end:
                dot_step = abs(float(q_wxyz_u[uj, 0]))
            else:
                dot_step = 1.0
            if dot_step < 0.9962:
                slot_connect_jump = True
                break
    if slot_connect_jump:
        ok_u[:slot_prefix_end] = False


def _prep_hmd_inputs(
    hmd_pos: np.ndarray,
    hmd_rot: np.ndarray,
    near_idx: np.ndarray,
    gap_ok: np.ndarray,
    y_step_corr: np.ndarray,
    max_hmd_norm: float,
    out_pos_u: np.ndarray,
    out_quat_u: np.ndarray,
    out_hmd_ok_u: np.ndarray,
) -> None:
    hp = hmd_pos[near_idx]
    hmd_valid = ~_hmd_uninit_mask(hp, max_hmd_norm)
    out_hmd_ok_u[:] = gap_ok & hmd_valid
    out_pos_u[:, 0] = np.where(hmd_valid, hp[:, 0], 0.0)
    out_pos_u[:, 1] = np.where(hmd_valid, hp[:, 1] - y_step_corr[near_idx], 0.0)
    out_pos_u[:, 2] = np.where(hmd_valid, hp[:, 2], 0.0)
    out_quat_u[:] = hmd_rot[near_idx]
    _renorm_quats_inplace(out_quat_u)
    _align_quat_hemisphere_inplace(out_quat_u)


def _prep_slot_quat(
    q_raw: np.ndarray,
    conn_mat: np.ndarray,
    bi: int,
    near_idx: np.ndarray,
    gap_ok: np.ndarray,
    uninit_imu_mask: np.ndarray,
    had_global_uninit: bool,
    work4_a: np.ndarray,
    ok_u: np.ndarray,
    q_ok_u: np.ndarray,
) -> None:
    ok_u[:] = gap_ok & (~uninit_imu_mask[near_idx]) & conn_mat[near_idx, bi]
    work4_a[:] = q_raw[near_idx, bi, :]
    _renorm_quats_inplace(work4_a)
    mask_per_slot_startup_identity_prefix(work4_a, ok_u, had_global_uninit)
    q_ok_u[:] = ok_u
    abs_dots = _align_quat_hemisphere_inplace(work4_a)
    if abs_dots.size:
        jump = ok_u[1:] & ok_u[:-1] & (abs_dots < 0.9537)
        q_ok_u[1:][jump] = False


def _build_conn_matrix(cap: CaptureInput, n_raw: int, k_slots: int) -> np.ndarray:
    if cap.conn_mask is not None:
        cm = np.ascontiguousarray(cap.conn_mask, dtype=np.int64).ravel()[:n_raw]
        bits = (1 << np.arange(k_slots, dtype=np.int64))[None, :]
        return np.ascontiguousarray((cm[:, None] & bits) != 0, dtype=np.bool_)
    if cap.conn_per_slot is not None:
        cp = np.ascontiguousarray(cap.conn_per_slot, dtype=np.bool_)
        if cp.ndim == 1:
            cp = cp[: n_raw * k_slots].reshape((n_raw, k_slots))
        else:
            cp = cp[:n_raw, :k_slots]
        return np.ascontiguousarray(cp, dtype=np.bool_)
    return np.ones((n_raw, k_slots), dtype=np.bool_)


def _build_fresh_matrix(
    cap: CaptureInput,
    n_raw: int,
    k_slots: int,
    conn_mat: np.ndarray,
) -> np.ndarray:
    """Build per-frame freshness mask intersected with connectivity, guarding all-False synthetic inputs."""
    fresh_mat: np.ndarray | None = None
    if cap.fresh_mask is not None:
        fm = np.ascontiguousarray(cap.fresh_mask, dtype=np.int64).ravel()[:n_raw]
        bits = (1 << np.arange(k_slots, dtype=np.int64))[None, :]
        fresh_mat = np.ascontiguousarray((fm[:, None] & bits) != 0, dtype=np.bool_)
    elif cap.fresh_per_slot is not None:
        fp = np.ascontiguousarray(cap.fresh_per_slot, dtype=np.bool_)
        if fp.ndim == 1:
            fp = fp[: n_raw * k_slots].reshape((n_raw, k_slots))
        else:
            fp = fp[:n_raw, :k_slots]
        fresh_mat = np.ascontiguousarray(fp, dtype=np.bool_)
    if fresh_mat is None:
        return conn_mat
    if bool(np.any(conn_mat)) and (not bool(np.any(fresh_mat))):
        return conn_mat
    return np.ascontiguousarray(conn_mat & fresh_mat, dtype=np.bool_)


def _normalize_hand_pos(arr: np.ndarray | None, n_raw: int) -> np.ndarray | None:
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype=np.float64)
    if a.ndim == 1:
        m = a.size // 3
        a = a[: m * 3].reshape((m, 3))
    return a[:n_raw]


def _normalize_hand_rot(arr: np.ndarray | None, n_raw: int, is_xyzw: bool) -> np.ndarray | None:
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype=np.float64)
    if a.ndim == 1:
        m = a.size // 4
        a = a[: m * 4].reshape((m, 4))
    a = a[:n_raw]
    return xyzw_to_wxyz(a) if is_xyzw else a


def preprocess_capture(cap: CaptureInput, cfg: SolveConfig) -> PreprocessedCapture | None:
    """Stage 0A: Zero-phase 40 Hz streaming preprocessing (UCS:1053-1835)."""
    n_raw = int(cap.n_frames)
    k_slots = int(cap.k_slots)
    if n_raw < 8 or k_slots <= 0:
        return None
    t_raw = np.ascontiguousarray(cap.t_sec, dtype=np.float64).ravel()[:n_raw]
    t0_raw = float(t_raw[0])
    t_end_raw = float(t_raw[n_raw - 1])
    dur = t_end_raw - t0_raw
    if (not math.isfinite(dur)) or dur < 0.25:
        return None

    is_xyzw = str(cap.quat_order).strip().lower() == "xyzw"
    hmd_pos = np.ascontiguousarray(cap.hmd_pos, dtype=np.float64).ravel()[: n_raw * 3].reshape((n_raw, 3))
    hmd_rot = np.ascontiguousarray(cap.hmd_rot, dtype=np.float64).ravel()[: n_raw * 4].reshape((n_raw, 4))
    if is_xyzw:
        hmd_rot = xyzw_to_wxyz(hmd_rot)
    q_raw = np.ascontiguousarray(cap.q_raw, dtype=np.float64).ravel()[: n_raw * k_slots * 4].reshape((n_raw, k_slots, 4))
    if is_xyzw:
        q_raw = xyzw_to_wxyz(q_raw)
    a_raw = np.ascontiguousarray(cap.a_raw, dtype=np.float64).ravel()[: n_raw * k_slots * 3].reshape((n_raw, k_slots, 3))
    conn_mat = _build_conn_matrix(cap, n_raw, k_slots)
    valid_mat = _build_fresh_matrix(cap, n_raw, k_slots, conn_mat)

    fs_work = min(50.0, max(20.0, float(cfg.fs_work)))
    dt = 1.0 / fs_work
    n_u = max(12, int(dur * fs_work) + 1)
    t_u = np.arange(n_u, dtype=np.float64) * dt
    near_idx, bin_start, bin_end, gap_ok = stream_resample_map(t_raw, t0_raw, t_u, dt)

    slot_mapping = None if cap.slot_mapping is None else np.asarray(cap.slot_mapping, dtype=np.int32).ravel()
    k_in = min(k_slots, slot_mapping.size) if slot_mapping is not None else min(k_slots, MAX_BODY_SLOTS)
    raw_idx_for_slot = np.full(MAX_BODY_SLOTS, -1, dtype=np.int32)
    slot_is_imu = np.ones(MAX_BODY_SLOTS, dtype=np.bool_)
    slot_has_accel = np.ones(MAX_BODY_SLOTS, dtype=np.bool_)
    is_imu_in = None if cap.is_imu is None else np.asarray(cap.is_imu, dtype=np.bool_).ravel()
    has_acc_in = None if cap.has_acceleration is None else np.asarray(cap.has_acceleration, dtype=np.bool_).ravel()

    active_list: list[int] = []
    for bi in range(k_in):
        can_slot = int(slot_mapping[bi]) if (slot_mapping is not None and bi < slot_mapping.size) else bi
        if can_slot < 0 or can_slot >= MAX_BODY_SLOTS or raw_idx_for_slot[can_slot] >= 0:
            continue
        conn_cnt = int(np.count_nonzero(valid_mat[near_idx, bi]))
        if float(conn_cnt) / float(n_u) > 0.5:
            raw_idx_for_slot[can_slot] = bi
            imu_flag = bool(is_imu_in[bi]) if (is_imu_in is not None and bi < is_imu_in.size) else True
            acc_flag = bool(has_acc_in[bi]) if (has_acc_in is not None and bi < has_acc_in.size) else True
            slot_is_imu[can_slot] = imu_flag
            slot_has_accel[can_slot] = imu_flag and acc_flag
            active_list.append(can_slot)
    active_list.sort()
    active_slots = np.array(active_list, dtype=np.int32)
    if active_slots.size == 0:
        return None

    fc_eff = min(FC_WORK_HZ, 0.45 * fs_work)
    tau_s = 1.0 / (_TWO_PI * fc_eff)
    work4_a = np.empty((n_u, 4), dtype=np.float64)
    work4_b = np.empty((n_u, 4), dtype=np.float64)
    work3_a = np.empty((n_u, 3), dtype=np.float64)
    work3_b = np.empty((n_u, 3), dtype=np.float64)
    work3_c = np.empty((n_u, 3), dtype=np.float64)

    raw_trim = min(16, n_u // 10)
    trim = raw_trim if (n_u - 2 * raw_trim >= 20) else 0
    n_trim = n_u - 2 * trim
    t_trim = np.ascontiguousarray(t_u[trim : trim + n_trim] - t_u[trim], dtype=np.float64)

    def copy_trim(src: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(src[trim : trim + n_trim].copy(), dtype=np.float64)

    max_hmd_norm = _compute_max_hmd_norm(hmd_pos)
    uninit_imu_mask = _build_startup_uninit_imu_mask(
        hmd_pos, q_raw, conn_mat, active_slots, raw_idx_for_slot, max_hmd_norm
    )
    had_global_uninit = bool(np.any(uninit_imu_mask))
    y_step_corr, splice_breaks_buf, n_breaks = detect_hmd_step_and_splice(
        t_raw,
        hmd_pos,
        hmd_rot,
        q_raw,
        conn_mat,
        active_slots,
        raw_idx_for_slot,
        near_idx,
        t_u,
        trim,
        max_hmd_norm,
        uninit_imu_mask,
        gap_ok,
    )
    splice_break_times = np.ascontiguousarray(splice_breaks_buf[:n_breaks].copy(), dtype=np.float64)

    # 1. HMD pose & kinematics
    hmd_ok_u = np.empty(n_u, dtype=np.bool_)
    _prep_hmd_inputs(hmd_pos, hmd_rot, near_idx, gap_ok, y_step_corr, max_hmd_norm, work3_a, work4_a, hmd_ok_u)
    zero_phase_filter_chunks(work3_a, n_u, 3, t_u, hmd_ok_u, tau_s, work3_b)
    hmd_pos_out = copy_trim(work3_b)

    uniform_grad(work3_b, dt, work3_a, hmd_ok_u)
    zero_phase_filter_chunks(work3_a, n_u, 3, t_u, hmd_ok_u, tau_s, work3_c)
    hmd_vel_out = copy_trim(work3_c)

    uniform_grad(work3_c, dt, work3_a, hmd_ok_u)
    zero_phase_filter_chunks(work3_a, n_u, 3, t_u, hmd_ok_u, tau_s, work3_b)
    hmd_acc_out = copy_trim(work3_b)

    zero_phase_filter_chunks(work4_a, n_u, 4, t_u, hmd_ok_u, tau_s, work4_b)
    _renorm_quats_inplace(work4_b)
    hmd_quat_out = copy_trim(work4_b)

    omega_world_from_quats(work4_b, dt, work3_a, hmd_ok_u)
    zero_phase_filter_chunks(work3_a, n_u, 3, t_u, hmd_ok_u, tau_s, work3_b)
    hmd_w_out = copy_trim(work3_b)

    uniform_grad(work3_b, dt, work3_a, hmd_ok_u)
    zero_phase_filter_chunks(work3_a, n_u, 3, t_u, hmd_ok_u, tau_s, work3_c)
    hmd_alpha_out = copy_trim(work3_c)
    hmd_ok_out = np.ascontiguousarray(hmd_ok_u[trim : trim + n_trim].copy(), dtype=np.bool_)

    # 2. Controllers with G1 freeze, G2 jump despiker & optional hand-rotation filtering
    ctrl_pos_out: list[np.ndarray | None] = [None, None]
    ctrl_acc_out: list[np.ndarray | None] = [None, None]
    ctrl_valid_out = np.zeros((2, n_trim), dtype=np.bool_)
    has_hand_rot_input = (cap.has_hand_rot_l is not None) or (cap.has_hand_rot_r is not None)
    ctrl_rot_out: list[np.ndarray | None] = [None, None]
    ctrl_need_reset_out: list[np.ndarray | None] = [None, None]
    ctrl_rot_usable_out = np.zeros(2, dtype=np.bool_)

    has_hands = (cap.has_hand_l, cap.has_hand_r)
    hand_poss = (_normalize_hand_pos(cap.hand_pos_l, n_raw), _normalize_hand_pos(cap.hand_pos_r, n_raw))
    has_hand_rots = (cap.has_hand_rot_l, cap.has_hand_rot_r)
    hand_rots = (
        _normalize_hand_rot(cap.hand_rot_l, n_raw, is_xyzw),
        _normalize_hand_rot(cap.hand_rot_r, n_raw, is_xyzw),
    )
    hand_need_rsts = (cap.hand_need_reset_l, cap.hand_need_reset_r)
    valid_u = np.empty(n_u, dtype=np.bool_)
    filt_valid_u = np.empty(n_u, dtype=np.bool_)
    coreset_valid_u = np.empty(n_u, dtype=np.bool_)

    for s in range(2):
        hh_raw = has_hands[s]
        hp = hand_poss[s]
        if hh_raw is None or hp is None:
            continue
        hh = np.ascontiguousarray(hh_raw, dtype=np.bool_).ravel()[:n_raw]
        has_enough = prep_ctrl_pos(
            t_raw,
            t_u,
            near_idx,
            gap_ok,
            y_step_corr,
            hh,
            hp,
            hmd_pos,
            hmd_pos_out,
            trim,
            n_trim,
            fs_work,
            work3_a,
            valid_u,
            filt_valid_u,
            coreset_valid_u,
        )
        if has_enough == 0:
            continue
        zero_phase_filter_chunks(work3_a, n_u, 3, t_u, filt_valid_u, tau_s, work3_b)
        ctrl_pos_out[s] = copy_trim(work3_b)

        uniform_grad(work3_b, dt, work3_a, filt_valid_u)
        zero_phase_filter_chunks(work3_a, n_u, 3, t_u, filt_valid_u, tau_s, work3_c)
        uniform_grad(work3_c, dt, work3_a, filt_valid_u)
        zero_phase_filter_chunks(work3_a, n_u, 3, t_u, filt_valid_u, tau_s, work3_b)
        ctrl_acc_out[s] = copy_trim(work3_b)
        ctrl_valid_out[s, :] = coreset_valid_u[trim : trim + n_trim]

        hhr_raw = has_hand_rots[s]
        hr = hand_rots[s]
        if has_hand_rot_input and hhr_raw is not None and hr is not None:
            hhr = np.ascontiguousarray(hhr_raw, dtype=np.bool_).ravel()[:n_raw]
            ua_bi = int(raw_idx_for_slot[SLOT_L_UA if s == 0 else SLOT_R_UA])
            usable = prep_ctrl_rot(t_u, near_idx, valid_u, filt_valid_u, hhr, hr, ua_bi, q_raw, work4_a)
            ctrl_rot_usable_out[s] = usable
            if usable:
                zero_phase_filter_chunks(work4_a, n_u, 4, t_u, filt_valid_u, tau_s, work4_b)
                _renorm_quats_inplace(work4_b)
                ctrl_rot_out[s] = copy_trim(work4_b)
                hnr_raw = hand_need_rsts[s]
                if hnr_raw is not None:
                    hnr = np.ascontiguousarray(hnr_raw, dtype=np.bool_).ravel()
                    nr_out = np.ones(n_trim, dtype=np.bool_)
                    idx_trim = near_idx[trim : trim + n_trim]
                    in_b = idx_trim < hnr.size
                    nr_out[in_b] = hnr[idx_trim[in_b]]
                    ctrl_need_reset_out[s] = nr_out
                else:
                    ctrl_need_reset_out[s] = np.ones(n_trim, dtype=np.bool_)

    # 3. Active body trackers (streamed one tracker at a time)
    q_filt: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    a_filt: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    w_filt: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    alpha_filt: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    imu_ok_out: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    tracker_pos_opt: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS

    ok_u = np.empty(n_u, dtype=np.bool_)
    q_ok_u = np.empty(n_u, dtype=np.bool_)
    t_pos_all = None
    if cap.tracker_world_pos is not None:
        t_pos_all = (
            np.ascontiguousarray(cap.tracker_world_pos, dtype=np.float64)
            .ravel()[: n_raw * k_slots * 3]
            .reshape((n_raw, k_slots, 3))
        )
    has_t_pos = None if cap.has_tracker_world_pos is None else np.asarray(cap.has_tracker_world_pos, dtype=np.bool_).ravel()

    for k in active_slots:
        k_i = int(k)
        _maybe_yield(cfg.pacer)
        bi = int(raw_idx_for_slot[k_i])
        _prep_slot_quat(
            q_raw, valid_mat, bi, near_idx, gap_ok, uninit_imu_mask, had_global_uninit, work4_a, ok_u, q_ok_u
        )
        zero_phase_filter_chunks(work4_a, n_u, 4, t_u, q_ok_u, tau_s, work4_b)
        _renorm_quats_inplace(work4_b)
        q_filt[k_i] = copy_trim(work4_b)

        omega_world_from_quats(work4_b, dt, work3_a, q_ok_u)
        zero_phase_filter_chunks(work3_a, n_u, 3, t_u, q_ok_u, tau_s, work3_b)
        w_filt[k_i] = copy_trim(work3_b)

        uniform_grad(work3_b, dt, work3_a, q_ok_u)
        zero_phase_filter_chunks(work3_a, n_u, 3, t_u, q_ok_u, tau_s, work3_c)
        alpha_filt[k_i] = copy_trim(work3_c)

        if slot_has_accel[k_i]:
            rms_a = bin_and_despike_accel(a_raw, valid_mat, bi, bin_start, bin_end, ok_u, work3_a)
            if rms_a < 0.01:
                slot_has_accel[k_i] = False
                a_filt[k_i] = None
            else:
                zero_phase_filter_chunks(work3_a, n_u, 3, t_u, q_ok_u, tau_s, work3_b)
                a_filt[k_i] = copy_trim(work3_b)

        if t_pos_all is not None and has_t_pos is not None and bi < has_t_pos.size and has_t_pos[bi]:
            raw_p = t_pos_all[near_idx, bi, :]
            work3_a[:, :] = np.where(np.isfinite(raw_p), raw_p, 0.0)
            zero_phase_filter_chunks(work3_a, n_u, 3, t_u, ok_u, tau_s, work3_b)
            tracker_pos_opt[k_i] = copy_trim(work3_b)

        imu_ok_out[k_i] = np.ascontiguousarray(q_ok_u[trim : trim + n_trim].copy(), dtype=np.bool_)

    arms_modes_out = np.zeros(MAX_BODY_SLOTS, dtype=np.int32)
    if cap.arms_reset_modes is not None:
        am_arr = np.asarray(cap.arms_reset_modes, dtype=np.int32).ravel()
        for k_i in range(MAX_BODY_SLOTS):
            bi = int(raw_idx_for_slot[k_i])
            if 0 <= bi < am_arr.size:
                arms_modes_out[k_i] = int(am_arr[bi])

    prior_pol_o24 = np.zeros(MAX_BODY_SLOTS, dtype=np.int32)
    prior_pol_quar = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    prior_o24_in = None if cap.prior_polarity_o24_idx is None else np.asarray(cap.prior_polarity_o24_idx, dtype=np.int32).ravel()
    prior_quar_in = None if cap.prior_polarity_quarantined is None else np.asarray(cap.prior_polarity_quarantined, dtype=np.bool_).ravel()
    if prior_o24_in is not None or prior_quar_in is not None:
        for k in active_slots:
            k_i = int(k)
            if not (slot_is_imu[k_i] and slot_has_accel[k_i]):
                continue
            bi = int(raw_idx_for_slot[k_i])
            if bi < 0:
                continue
            q_flag = bool(prior_quar_in[bi]) if (prior_quar_in is not None and bi < prior_quar_in.size) else False
            prior_pol_quar[k_i] = q_flag
            raw_op = 0 if q_flag else (int(prior_o24_in[bi]) if (prior_o24_in is not None and bi < prior_o24_in.size) else 0)
            prior_pol_o24[k_i] = raw_op if 1 <= raw_op < O24_COUNT else 0

    return PreprocessedCapture(
        fs=fs_work,
        dt=dt,
        n=n_trim,
        t_sec=t_trim,
        active_slots=active_slots,
        raw_idx_for_slot=raw_idx_for_slot,
        slot_is_imu=slot_is_imu,
        slot_has_accel=slot_has_accel,
        hmd_pos=hmd_pos_out,
        hmd_vel=hmd_vel_out,
        hmd_acc=hmd_acc_out,
        hmd_quat=hmd_quat_out,
        hmd_w=hmd_w_out,
        hmd_alpha=hmd_alpha_out,
        hmd_ok=hmd_ok_out,
        ctrl_pos=ctrl_pos_out,
        ctrl_acc=ctrl_acc_out,
        ctrl_valid=ctrl_valid_out,
        has_hand_rot_input=has_hand_rot_input,
        ctrl_rot=ctrl_rot_out,
        ctrl_need_reset=ctrl_need_reset_out,
        ctrl_rot_usable=ctrl_rot_usable_out,
        q_filt=q_filt,
        a_filt=a_filt,
        w_filt=w_filt,
        alpha_filt=alpha_filt,
        imu_ok=imu_ok_out,
        tracker_pos_opt=tracker_pos_opt,
        arms_reset_modes=arms_modes_out,
        splice_break_times=splice_break_times,
        prior_polarity_o24_idx=prior_pol_o24,
        prior_polarity_quarantined=prior_pol_quar,
    )


# ---------------------------------------------------------------------------
# Pairwise 6-DoF Joint-Center Accel Coupling Fit (UCS:1841-2245)
# ---------------------------------------------------------------------------


def _build_ktk_3x3(k_mat: np.ndarray, r_diag: float, w: np.ndarray | None) -> np.ndarray:
    """Build 3x3 normal block K^T W K + r_diag * I with exact sequential accumulation order."""
    k0 = k_mat[:, :, 0]
    k1 = k_mat[:, :, 1]
    k2 = k_mat[:, :, 2]
    wt = w[:, None] if w is not None else 1.0
    out = np.zeros((3, 3), dtype=np.float64)
    out[0, 0] = _seq_sum_1d(wt * k0 * k0, r_diag)
    out[0, 1] = _seq_sum_1d(wt * k0 * k1)
    out[0, 2] = _seq_sum_1d(wt * k0 * k2)
    out[1, 1] = _seq_sum_1d(wt * k1 * k1, r_diag)
    out[1, 2] = _seq_sum_1d(wt * k1 * k2)
    out[2, 2] = _seq_sum_1d(wt * k2 * k2, r_diag)
    out[1, 0] = out[0, 1]
    out[2, 0] = out[0, 2]
    out[2, 1] = out[1, 2]
    return out


def _solve_pair_yaw_batch(
    psis: np.ndarray,
    ai: np.ndarray,
    ki: np.ndarray,
    aj: np.ndarray,
    kj: np.ndarray | None,
    zero_kj: bool,
    u_cap: float,
    robust_cauchy: bool,
    cauchy_c2: float,
    w: np.ndarray | None,
    ktk_i: np.ndarray,
    ktk_j: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate pairwise accel fit across a batch of yaw angles (G,) via vectorized NumPy + ik_math Cholesky."""
    g_cnt = psis.size
    m = ai.shape[0]
    cp = np.cos(psis)[:, None]
    sp = np.sin(psis)[:, None]
    wt = w[None, :] if w is not None else 1.0

    aj0 = aj[:, 0][None, :]
    aj1 = aj[:, 1][None, :]
    aj2 = aj[:, 2][None, :]
    ajr0 = cp * aj0 + sp * aj2
    ajr1 = np.broadcast_to(aj1, (g_cnt, m))
    ajr2 = -sp * aj0 + cp * aj2
    d0 = (ajr0 - ai[:, 0][None, :]) * wt
    d1 = (ajr1 - ai[:, 1][None, :]) * wt
    d2 = (ajr2 - ai[:, 2][None, :]) * wt

    g6 = np.zeros((g_cnt, 6), dtype=np.float64)
    for col in range(3):
        g6[:, col] = _seq_sum_axis(
            ki[:, 0, col][None, :] * d0 + ki[:, 1, col][None, :] * d1 + ki[:, 2, col][None, :] * d2,
            axis=1,
        )

    u_all = np.zeros((g_cnt, 6), dtype=np.float64)
    ok_all = np.zeros(g_cnt, dtype=np.bool_)
    l_buf = np.empty(36, dtype=np.float64)
    u_tmp = np.empty(6, dtype=np.float64)

    if zero_kj:
        ktk_i_flat = np.ascontiguousarray(ktk_i.ravel(), dtype=np.float64)
        for gi in range(g_cnt):
            g_vec = np.ascontiguousarray(g6[gi, :3], dtype=np.float64)
            u_tmp[:3] = 0.0
            ok = bool(solve_spd_cholesky(3, ktk_i_flat, g_vec, u_tmp, l_buf, 1e-12, False))
            ok_all[gi] = ok
            if ok:
                u_all[gi, :3] = np.clip(u_tmp[:3], -u_cap, u_cap)
    else:
        assert kj is not None
        cp3 = cp[:, :, None]
        sp3 = sp[:, :, None]
        kj0 = kj[:, 0, :][None, :, :]
        kj1 = kj[:, 1, :][None, :, :]
        kj2 = kj[:, 2, :][None, :, :]
        kjr0 = cp3 * kj0 + sp3 * kj2
        kjr1 = np.broadcast_to(kj1, (g_cnt, m, 3))
        kjr2 = -sp3 * kj0 + cp3 * kj2

        for col in range(3):
            g6[:, 3 + col] = -_seq_sum_axis(
                kjr0[:, :, col] * d0 + kjr1[:, :, col] * d1 + kjr2[:, :, col] * d2,
                axis=1,
            )

        h6 = np.zeros((g_cnt, 6, 6), dtype=np.float64)
        h6[:, :3, :3] = ktk_i
        h6[:, 3:, 3:] = ktk_j
        for ci in range(3):
            ki_c0 = ki[:, 0, ci][None, :]
            ki_c1 = ki[:, 1, ci][None, :]
            ki_c2 = ki[:, 2, ci][None, :]
            for cj in range(3):
                cross = _seq_sum_axis(
                    wt * (ki_c0 * kjr0[:, :, cj] + ki_c1 * kjr1[:, :, cj] + ki_c2 * kjr2[:, :, cj]),
                    axis=1,
                )
                h6[:, ci, 3 + cj] = -cross
                h6[:, 3 + cj, ci] = -cross

        for gi in range(g_cnt):
            h_flat = np.ascontiguousarray(h6[gi].ravel(), dtype=np.float64)
            g_vec = np.ascontiguousarray(g6[gi], dtype=np.float64)
            ok = bool(solve_spd_cholesky(6, h_flat, g_vec, u_tmp, l_buf, 1e-12, False))
            ok_all[gi] = ok
            if ok:
                u_all[gi] = np.clip(u_tmp, -u_cap, u_cap)

    e_all = np.full(g_cnt, 1e18, dtype=np.float64)
    if not np.any(ok_all):
        return e_all, u_all

    u0, u1, u2 = u_all[:, 0:1], u_all[:, 1:2], u_all[:, 2:3]
    r0 = ai[:, 0][None, :] + ki[:, 0, 0][None, :] * u0 + ki[:, 0, 1][None, :] * u1 + ki[:, 0, 2][None, :] * u2
    r1 = ai[:, 1][None, :] + ki[:, 1, 0][None, :] * u0 + ki[:, 1, 1][None, :] * u1 + ki[:, 1, 2][None, :] * u2
    r2 = ai[:, 2][None, :] + ki[:, 2, 0][None, :] * u0 + ki[:, 2, 1][None, :] * u1 + ki[:, 2, 2][None, :] * u2
    if zero_kj:
        aj_e0, aj_e1, aj_e2 = aj0, aj1, aj2
    else:
        assert kj is not None
        u3, u4, u5 = u_all[:, 3:4], u_all[:, 4:5], u_all[:, 5:6]
        aj_e0 = aj0 + kj[:, 0, 0][None, :] * u3 + kj[:, 0, 1][None, :] * u4 + kj[:, 0, 2][None, :] * u5
        aj_e1 = aj1 + kj[:, 1, 0][None, :] * u3 + kj[:, 1, 1][None, :] * u4 + kj[:, 1, 2][None, :] * u5
        aj_e2 = aj2 + kj[:, 2, 0][None, :] * u3 + kj[:, 2, 1][None, :] * u4 + kj[:, 2, 2][None, :] * u5
    r0 = r0 - (cp * aj_e0 + sp * aj_e2)
    r1 = r1 - aj_e1
    r2 = r2 - (-sp * aj_e0 + cp * aj_e2)
    r2t = r0 * r0 + r1 * r1 + r2 * r2
    loss = (cauchy_c2 * np.log1p(r2t / cauchy_c2)) if robust_cauchy else r2t
    e_calc = _seq_sum_axis(loss, axis=1) / float(m)
    e_all[ok_all] = e_calc[ok_all]
    return e_all, u_all


def pair_accel_fit_fast(
    ai: np.ndarray,
    ki: np.ndarray,
    aj: np.ndarray,
    kj: np.ndarray | None,
    m: int,
    *,
    zero_kj: bool = False,
    n_yaw: int = 12,
    ridge: float = 0.05,
    u_cap: float = 0.45,
    robust_cauchy: bool = False,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Pairwise 6-DoF joint-center acceleration coupling fit over yaw grid + local refinement."""
    m_i = int(m)
    if m_i <= 0:
        return 1e9, 0.0, np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    ai_m = np.ascontiguousarray(ai, dtype=np.float64).reshape(m_i, 3)
    ki_m = np.ascontiguousarray(ki, dtype=np.float64).reshape(m_i, 3, 3)
    aj_m = np.ascontiguousarray(aj, dtype=np.float64).reshape(m_i, 3)
    kj_m = None if (zero_kj or kj is None) else np.ascontiguousarray(kj, dtype=np.float64).reshape(m_i, 3, 3)

    w_frame: np.ndarray | None = None
    cauchy_c2 = 0.0
    if robust_cauchy:
        ni = np.sqrt(ai_m[:, 0] ** 2 + ai_m[:, 1] ** 2 + ai_m[:, 2] ** 2)
        nj = np.sqrt(aj_m[:, 0] ** 2 + aj_m[:, 1] ** 2 + aj_m[:, 2] ** 2)
        norm_max = np.maximum(ni, nj)
        p75 = percentile_copy(norm_max, 75.0)
        cap = max(2.5, 2.5 * p75)
        c_cauchy = max(0.35, p75)
        cauchy_c2 = c_cauchy * c_cauchy
        w_frame = np.ones(m_i, dtype=np.float64)
        over = norm_max > cap
        if np.any(over):
            r = cap / norm_max[over]
            w_frame[over] = r * r

    r_diag = float(ridge) * float(m_i)
    ktk_i = _build_ktk_3x3(ki_m, r_diag, w_frame)
    ktk_j = np.zeros((3, 3), dtype=np.float64) if zero_kj else _build_ktk_3x3(kj_m, r_diag, w_frame)  # type: ignore[arg-type]

    psis_grid = -math.pi + _TWO_PI * np.arange(int(n_yaw), dtype=np.float64) / float(n_yaw)
    e_grid, u_grid = _solve_pair_yaw_batch(
        psis_grid, ai_m, ki_m, aj_m, kj_m, zero_kj, u_cap, robust_cauchy, cauchy_c2, w_frame, ktk_i, ktk_j
    )
    best_idx = int(np.argmin(e_grid))
    best_e = float(e_grid[best_idx])
    best_psi = float(psis_grid[best_idx]) if best_e < 1e18 else 0.0
    best_u = u_grid[best_idx].copy() if best_e < 1e18 else np.zeros(6, dtype=np.float64)

    offsets = (-0.13, 0.13, -0.05, 0.05)
    psis_ref = np.array([float(wrap_rad(best_psi + off)) for off in offsets], dtype=np.float64)
    e_ref, u_ref = _solve_pair_yaw_batch(
        psis_ref, ai_m, ki_m, aj_m, kj_m, zero_kj, u_cap, robust_cauchy, cauchy_c2, w_frame, ktk_i, ktk_j
    )
    for k in range(4):
        if float(e_ref[k]) < best_e:
            best_e = float(e_ref[k])
            best_psi = float(psis_ref[k])
            best_u = u_ref[k].copy()

    if robust_cauchy and best_e < 1e17:
        cp = math.cos(best_psi)
        sp = math.sin(best_psi)
        psi_one = np.array([best_psi], dtype=np.float64)
        for _ in range(2):
            u0, u1, u2, u3, u4, u5 = (
                float(best_u[0]),
                float(best_u[1]),
                float(best_u[2]),
                float(best_u[3]),
                float(best_u[4]),
                float(best_u[5]),
            )
            r0 = ai_m[:, 0] + ki_m[:, 0, 0] * u0 + ki_m[:, 0, 1] * u1 + ki_m[:, 0, 2] * u2
            r1 = ai_m[:, 1] + ki_m[:, 1, 0] * u0 + ki_m[:, 1, 1] * u1 + ki_m[:, 1, 2] * u2
            r2 = ai_m[:, 2] + ki_m[:, 2, 0] * u0 + ki_m[:, 2, 1] * u1 + ki_m[:, 2, 2] * u2
            if zero_kj:
                aj0, aj1, aj2 = aj_m[:, 0], aj_m[:, 1], aj_m[:, 2]
            else:
                assert kj_m is not None
                aj0 = aj_m[:, 0] + kj_m[:, 0, 0] * u3 + kj_m[:, 0, 1] * u4 + kj_m[:, 0, 2] * u5
                aj1 = aj_m[:, 1] + kj_m[:, 1, 0] * u3 + kj_m[:, 1, 1] * u4 + kj_m[:, 1, 2] * u5
                aj2 = aj_m[:, 2] + kj_m[:, 2, 0] * u3 + kj_m[:, 2, 1] * u4 + kj_m[:, 2, 2] * u5
            r0 = r0 - (cp * aj0 + sp * aj2)
            r1 = r1 - aj1
            r2 = r2 - (-sp * aj0 + cp * aj2)
            w_irls = 1.0 / (1.0 + (r0 * r0 + r1 * r1 + r2 * r2) / cauchy_c2)
            ktk_i = _build_ktk_3x3(ki_m, r_diag, w_irls)
            ktk_j = np.zeros((3, 3), dtype=np.float64) if zero_kj else _build_ktk_3x3(kj_m, r_diag, w_irls)  # type: ignore[arg-type]
            e_one, u_one = _solve_pair_yaw_batch(
                psi_one, ai_m, ki_m, aj_m, kj_m, zero_kj, u_cap, True, cauchy_c2, w_irls, ktk_i, ktk_j
            )
            if float(e_one[0]) < best_e:
                best_e = float(e_one[0])
                best_u = u_one[0].copy()

    return best_e, best_psi, best_u[:3].copy(), best_u[3:6].copy()


def slice_slot_matrices_and_k(
    proc: PreprocessedCapture,
    slot: int,
    sel: np.ndarray,
    r_raw0: np.ndarray | None,
    out_r: np.ndarray,
    out_k: np.ndarray,
    out_a: np.ndarray | None = None,
) -> None:
    """Slice rotation matrices (optional stand-relative R * R_raw0^T), K_w * R, and accel at `sel`."""
    qf = proc.q_filt[slot]
    wf = proc.w_filt[slot]
    alf = proc.alpha_filt[slot]
    assert qf is not None and wf is not None and alf is not None
    idx = np.asarray(sel, dtype=np.int32)
    r_m = quats_to_mats(qf[idx])
    if r_raw0 is not None:
        r0 = np.asarray(r_raw0, dtype=np.float64).reshape(3, 3)
        r_m = _mm_tb_batch(r_m, r0[None, :, :])
    k_m = _build_k_world_batch(r_m, wf[idx], alf[idx])
    out_r.reshape(-1, 3, 3)[:] = r_m
    out_k.reshape(-1, 3, 3)[:] = k_m
    if out_a is not None:
        af = proc.a_filt[slot]
        if af is not None:
            out_a.reshape(-1, 3)[:] = af[idx]
        else:
            out_a.reshape(-1, 3).fill(0.0)


def slice_hmd_k_and_a(
    hmd_quat: np.ndarray,
    hmd_w: np.ndarray,
    hmd_alpha: np.ndarray,
    hmd_acc: np.ndarray,
    sel: np.ndarray,
    out_r: np.ndarray,
    out_k: np.ndarray,
    out_a: np.ndarray,
) -> None:
    """Slice HMD rotation matrices, K_w * R, and linear accelerations at `sel`."""
    idx = np.asarray(sel, dtype=np.int32)
    r_m = quats_to_mats(hmd_quat[idx])
    k_m = _build_k_world_batch(r_m, hmd_w[idx], hmd_alpha[idx])
    out_r.reshape(-1, 3, 3)[:] = r_m
    out_k.reshape(-1, 3, 3)[:] = k_m
    out_a.reshape(-1, 3)[:] = hmd_acc[idx]


def select_excited_indices(
    exc: np.ndarray,
    thresh: float,
    min_count: int,
    max_count: int,
    fallback_top: int,
) -> np.ndarray:
    n = exc.size
    if n == 0:
        return np.empty(0, dtype=np.int32)
    raw_sel = np.flatnonzero(exc > thresh).astype(np.int32)
    cnt = raw_sel.size
    if cnt < min_count:
        take = min(int(fallback_top), n)
        order = np.argsort(exc, kind="mergesort")
        return np.sort(order[n - take :]).astype(np.int32)
    if cnt <= max_count:
        return raw_sel
    if max_count <= 1:
        return raw_sel[:1].copy()
    pos = (np.arange(max_count, dtype=np.int64) * (cnt - 1)) // (max_count - 1)
    return raw_sel[pos].astype(np.int32)


# ---------------------------------------------------------------------------
# Stage 0B: O_24 Accel Polarity Verification via Iterative Sparse Peeling (UCS:2257-2561)
# ---------------------------------------------------------------------------


def _o24_exc_scores(a_stack: np.ndarray, hmd_acc: np.ndarray) -> np.ndarray:
    norms = np.sqrt(a_stack[..., 0] ** 2 + a_stack[..., 1] ** 2 + a_stack[..., 2] ** 2)
    med_a = np.median(norms, axis=0)
    ha = np.sqrt(hmd_acc[:, 0] ** 2 + hmd_acc[:, 1] ** 2 + hmd_acc[:, 2] ** 2)
    return np.maximum(med_a, ha)


def _o24_pcb_and_rms(rk: np.ndarray, ak: np.ndarray) -> tuple[np.ndarray, float]:
    rk3 = rk.reshape(-1, 3, 3)
    apk = _mtv_batch(rk3, ak)
    sum2 = _seq_sum_1d(ak[:, 0] ** 2 + ak[:, 1] ** 2 + ak[:, 2] ** 2)
    return apk, math.sqrt(sum2 / float(ak.shape[0]))


def _o24_transform_all(rk: np.ndarray, apk: np.ndarray) -> np.ndarray:
    """Transform sensor-frame accelerations apk (m, 3) by all 24 O_24 ops -> (24, m, 3)."""
    rk3 = rk.reshape(-1, 3, 3)
    mp = _mv_batch(_O24_MATS_3X3[:, None, :, :], apk[None, :, :])
    return _mv_batch(rk3[None, :, :, :], mp)


def _o24_prescreen(ac_all: np.ndarray, ar: np.ndarray) -> np.ndarray:
    """Fast yaw-aligned L2 prescreen across all 24 O_24 candidates."""
    ax, ay, az = ac_all[:, :, 0], ac_all[:, :, 1], ac_all[:, :, 2]
    rx, ry, rz = ar[:, 0][None, :], ar[:, 1][None, :], ar[:, 2][None, :]
    c_sum = _seq_sum_axis(ax * rx + az * rz, axis=1)
    s_sum = _seq_sum_axis(ax * rz - az * rx, axis=1)
    psi_pre = np.arctan2(s_sum, c_sum)
    cp = np.cos(psi_pre)[:, None]
    sp = np.sin(psi_pre)[:, None]
    dx = ax - (cp * rx + sp * rz)
    dy = ay - ry
    dz = az - (-sp * rx + cp * rz)
    return _seq_sum_axis(dx * dx + dy * dy + dz * dz, axis=1) * (1.0 / float(ar.shape[0]))


def _apply_o24_to_slot_stream_in_place(
    proc: PreprocessedCapture,
    k: int,
    o24_op: int,
    a_sel_k: np.ndarray | None = None,
    r_sel_k: np.ndarray | None = None,
    sel: np.ndarray | None = None,
) -> np.ndarray | None:
    """Apply proper O_24 op in-place to proc.a_filt[k] (R * M_o * R^T * a_full) once."""
    a_full = proc.a_filt[k]
    q_full = proc.q_filt[k]
    if a_full is None or q_full is None:
        return None
    r_full = quats_to_mats(q_full)
    a_pcb_full = _mtv_batch(r_full, a_full)
    a_rot_full = _mv_batch(_O24_MATS_3X3[o24_op][None, :, :], a_pcb_full)
    a_full[:, :] = _mv_batch(r_full, a_rot_full)
    if a_sel_k is not None and r_sel_k is not None and sel is not None:
        a_sel_k[:, :] = a_full[sel, :]
        apk, _ = _o24_pcb_and_rms(r_sel_k, a_sel_k)
        return apk
    return None


def detect_and_handle_accel_polarity(
    proc: PreprocessedCapture,
    mode: str = "auto",
    pacer: Any = None,
) -> Stage0PolarityResult:
    """Stage 0B: O_24 accel polarity verification via iterative sparse peeling (UCS:2257-2561)."""
    o24_idx = np.zeros(MAX_BODY_SLOTS, dtype=np.int32)
    quarantined = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    decided_identity = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    faults: list[AccelPolarityFault] = []
    imu_accel_slots = [
        int(k)
        for k in proc.active_slots
        if proc.slot_is_imu[int(k)] and proc.slot_has_accel[int(k)] and proc.a_filt[int(k)] is not None
    ]
    if mode == "off":
        return Stage0PolarityResult(o24_idx, faults, quarantined, 0, 0)

    unresolved = list(imu_accel_slots)
    fault_mask = 0
    evaluated_mask = 0

    def _finalize_unpeeled_slots_and_surviving_priors() -> None:
        nonlocal fault_mask, evaluated_mask
        for k in unresolved:
            if decided_identity[k]:
                o24_idx[k] = O24_IDX_IDENTITY
                quarantined[k] = False
                evaluated_mask |= 1 << k
            else:
                prior_quar = bool(proc.prior_polarity_quarantined[k])
                p_op = int(proc.prior_polarity_o24_idx[k])
                if prior_quar:
                    o24_idx[k] = O24_IDX_IDENTITY
                    quarantined[k] = True
                    fault_mask |= 1 << k
                elif 1 <= p_op < O24_COUNT:
                    o24_idx[k] = p_op
                    fault_mask |= 1 << k
                    if mode == "auto":
                        _apply_o24_to_slot_stream_in_place(proc, k, p_op)
                        quarantined[k] = False
                    else:
                        quarantined[k] = True
                else:
                    o24_idx[k] = O24_IDX_IDENTITY
                    quarantined[k] = False

    if len(imu_accel_slots) < 2:
        _finalize_unpeeled_slots_and_surviving_priors()
        return Stage0PolarityResult(o24_idx, faults, quarantined, fault_mask, evaluated_mask)

    a_stack = np.stack([proc.a_filt[k] for k in imu_accel_slots], axis=0)
    exc = _o24_exc_scores(a_stack, proc.hmd_acc)
    sel = select_excited_indices(exc, thresh=0.35, min_count=30, max_count=220, fallback_top=120)
    m = int(sel.size)
    if m < 10:
        _finalize_unpeeled_slots_and_surviving_priors()
        return Stage0PolarityResult(o24_idx, faults, quarantined, fault_mask, evaluated_mask)

    r_hmd_sel = np.empty((m, 9), dtype=np.float64)
    k_hmd_sel = np.empty((m, 9), dtype=np.float64)
    a_hmd_sel = np.empty((m, 3), dtype=np.float64)
    slice_hmd_k_and_a(proc.hmd_quat, proc.hmd_w, proc.hmd_alpha, proc.hmd_acc, sel, r_hmd_sel, k_hmd_sel, a_hmd_sel)

    r_sel: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    k_sel: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    a_sel: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    a_pcb_sel: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    rms_a = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    for k in imu_accel_slots:
        rk = np.empty((m, 9), dtype=np.float64)
        kk = np.empty((m, 9), dtype=np.float64)
        ak = np.empty((m, 3), dtype=np.float64)
        slice_slot_matrices_and_k(proc, k, sel, None, rk, kk, ak)
        apk, rms_k = _o24_pcb_and_rms(rk, ak)
        rms_a[k] = rms_k
        r_sel[k] = rk
        k_sel[k] = kk
        a_sel[k] = ak
        a_pcb_sel[k] = apk

    valid_refs = set(imu_accel_slots)
    princ180 = (O24_IDX_RX180, O24_IDX_RY180, O24_IDX_RZ180)
    imp_core = (O24_IDX_IDENTITY, O24_IDX_RX180, O24_IDX_RY180, O24_IDX_RZ180)

    def _vert_corr(ay1: np.ndarray, ay2: np.ndarray) -> float:
        d1 = float(np.dot(ay1, ay1))
        d2 = float(np.dot(ay2, ay2))
        return float(np.dot(ay1, ay2)) / math.sqrt(d1 * d2) if (d1 > 1e-12 and d2 > 1e-12) else 0.0

    def score_slot(k: int) -> tuple[int, int, list[tuple[float, float, float]], int] | None:
        decided_identity[k] = False
        if rms_a[k] < 0.16:
            return None
        rk = r_sel[k]
        apk = a_pcb_sel[k]
        kk = k_sel[k]
        ak = a_sel[k]
        assert rk is not None and apk is not None and kk is not None and ak is not None
        prior_op = int(proc.prior_polarity_o24_idx[k])
        prior_quar = bool(proc.prior_polarity_quarantined[k])
        has_prior_op = (1 <= prior_op < O24_COUNT) and (not prior_quar)
        var_k = float(np.sum(ak * ak)) / float(m) + 1e-6
        ac_all = _o24_transform_all(rk, apk)
        neg_ac_all = -ac_all

        ref_as: list[np.ndarray] = [a_hmd_sel]
        ref_ks: list[np.ndarray] = [k_hmd_sel]
        for j in imu_accel_slots:
            if j != k and j in valid_refs:
                aj_arr = a_sel[j]
                kj_arr = k_sel[j]
                assert aj_arr is not None and kj_arr is not None
                ref_as.append(aj_arr)
                ref_ks.append(kj_arr)

        votes_by_o: dict[int, list[tuple[float, float, float]]] = {}
        strong_id_agree = 0
        max_strong_id_r2 = 0.0
        aff_id_agree = 0
        max_aff_id_r2 = 0.0
        total_fault_votes = 0
        ref_eval_count = 0
        for ri in range(len(ref_as)):
            _maybe_yield(pacer)
            ar = ref_as[ri]
            kr = ref_ks[ri]
            var_r = float(np.sum(ar * ar)) / float(m) + 1e-6
            if math.sqrt(var_r) < 0.16:
                continue
            ref_eval_count += 1
            e_i, _, _, _ = pair_accel_fit_fast(ak, kk, ar, kr, m, n_yaw=12, ridge=0.05, u_cap=0.45)
            pre_e = _o24_prescreen(ac_all, ar)
            order = np.argsort(pre_e, kind="mergesort")
            top_cands: list[int] = []
            seen: set[int] = set()
            for j in range(min(8, O24_COUNT)):
                oj = int(order[j])
                if oj not in seen:
                    seen.add(oj)
                    top_cands.append(oj)
            for p_op in princ180:
                if p_op not in seen:
                    seen.add(p_op)
                    top_cands.append(p_op)
            if has_prior_op and prior_op not in seen:
                seen.add(prior_op)
                top_cands.append(prior_op)
            best_o = O24_IDX_IDENTITY
            best_e = e_i
            e_prior = 1e30
            for o in top_cands:
                if o == O24_IDX_IDENTITY:
                    continue
                e_o, _, _, _ = pair_accel_fit_fast(ac_all[o], kk, ar, kr, m, n_yaw=12, ridge=0.05, u_cap=0.45)
                if has_prior_op and o == prior_op:
                    e_prior = e_o
                if e_o < best_e:
                    best_e = e_o
                    best_o = o

            # Improper -O_24 (det = -1) reflection guard (quarantine-only, reuses -ac_all)
            pre_imp = _o24_prescreen(neg_ac_all, ar)
            imp_order = np.argsort(pre_imp, kind="mergesort")
            imp_cands: list[int] = []
            imp_seen: set[int] = set()
            for j in range(min(4, O24_COUNT)):
                oj = int(imp_order[j])
                if oj not in imp_seen:
                    imp_seen.add(oj)
                    imp_cands.append(oj)
            for p_op in imp_core:
                if p_op not in imp_seen:
                    imp_seen.add(p_op)
                    imp_cands.append(p_op)
            best_imp_o = O24_IDX_IDENTITY
            best_imp_e = 1e30
            for o in imp_cands:
                e_imp, _, _, _ = pair_accel_fit_fast(neg_ac_all[o], kk, ar, kr, m, n_yaw=12, ridge=0.05, u_cap=0.45)
                if e_imp < best_imp_e:
                    best_imp_e = e_imp
                    best_imp_o = o

            ratio = best_e / (e_i + 1e-12)
            r2_b = 1.0 - best_e / var_r
            r2_imp = 1.0 - best_imp_e / var_r
            ratio_imp = best_imp_e / (e_i + 1e-12)
            r2_i_both = 1.0 - e_i / min(var_k, var_r)

            prop_ay = ak[:, 1] if best_o == O24_IDX_IDENTITY else ac_all[best_o, :, 1]
            vc_proper = _vert_corr(prop_ay, ar[:, 1])
            vc_imp = _vert_corr(neg_ac_all[best_imp_o, :, 1], ar[:, 1])
            imp_beats_proper = (
                r2_imp >= 0.35
                and ratio_imp < 0.55
                and best_imp_e < best_e
                and (
                    (r2_imp > r2_b + 0.10 and (r2_imp >= 0.70 or vc_imp > 0.0))
                    or (best_imp_e < 0.50 * best_e and vc_imp > 0.35)
                    or (vc_proper < -0.25 and vc_imp > 0.35)
                )
            )

            if imp_beats_proper:
                votes_by_o.setdefault(-(best_imp_o + 1), []).append((ratio_imp, r2_imp, vc_imp))
                total_fault_votes += 1
            elif best_o != O24_IDX_IDENTITY and ratio < 0.55 and r2_b > 0.25:
                votes_by_o.setdefault(best_o, []).append((ratio, r2_b, vc_proper))
                total_fault_votes += 1
            elif r2_i_both > 0.65 and ratio >= 0.80:
                strong_id_agree += 1
                if r2_i_both > max_strong_id_r2:
                    max_strong_id_r2 = r2_i_both
                if ratio_imp >= 0.80:
                    prior_beaten = True
                    if has_prior_op and not (e_i < 0.55 * e_prior):
                        prior_beaten = False
                    if prior_quar and not (e_i < 0.70 * best_imp_e):
                        prior_beaten = False
                    if prior_beaten:
                        aff_id_agree += 1
                        if r2_i_both > max_aff_id_r2:
                            max_aff_id_r2 = r2_i_both

        decided_identity[k] = (
            (aff_id_agree >= 2 and aff_id_agree > total_fault_votes)
            or (ref_eval_count == 1 and aff_id_agree == 1 and total_fault_votes == 0 and max_aff_id_r2 >= 0.75)
        )

        if not votes_by_o:
            return None
        top_cand_r2 = max(max(v[1] for v in vl) for vl in votes_by_o.values())
        anchor_r2 = max(top_cand_r2, max_strong_id_r2)
        min_keep_r2 = (anchor_r2 - 0.15) if anchor_r2 >= 0.80 else -1e9
        best_o = O24_IDX_IDENTITY
        best_list: list[tuple[float, float, float]] = []
        best_mean_rat = 1e9
        for o, vlist in votes_by_o.items():
            if max(v[1] for v in vlist) < min_keep_r2:
                continue
            mean_rat = sum(v[0] for v in vlist) / float(len(vlist))
            if len(vlist) > len(best_list) or (len(vlist) == len(best_list) and mean_rat < best_mean_rat):
                best_o = o
                best_list = vlist
                best_mean_rat = mean_rat
        if not best_list:
            return None
        return k, best_o, best_list, strong_id_agree

    for _ in range(len(imu_accel_slots)):
        cands = []
        for k in unresolved:
            sc = score_slot(k)
            if sc is not None:
                cands.append(sc)
        if not cands:
            break
        multi = [c for c in cands if len(c[2]) >= 2 and len(c[2]) > c[3]]
        if multi:
            chosen = max(
                multi,
                key=lambda c: (len(c[2]) - c[3], len(c[2]), -(sum(v[0] for v in c[2]) / float(len(c[2])))),
            )
        else:
            leaf = [c for c in cands if len(c[2]) == 1 and c[3] == 0 and c[2][0][0] < 0.32 and c[2][0][1] > 0.55]
            chosen = max(leaf, key=lambda c: (-c[2][0][0], c[2][0][1])) if leaf else None
        if chosen is None:
            break

        k, best_o, vlist, _ = chosen
        max_r2 = max(v[1] for v in vlist)
        mean_vert = sum(v[2] for v in vlist) / float(len(vlist))
        unresolved.remove(k)
        fault_mask |= 1 << k
        evaluated_mask |= 1 << k

        if best_o < 0:
            # Improper det = -1 reflection cannot be fixed by SO(3): quarantine strictly
            o24_idx[k] = O24_IDX_IDENTITY
            valid_refs.discard(k)
            quarantined[k] = True
            faults.append(
                AccelPolarityFault(
                    slot=k,
                    o24_index=O24_IDX_IDENTITY,
                    label="IMPROPER_REFLECTION",
                    votes=len(vlist),
                    r2=max_r2,
                    vert_corr=mean_vert,
                )
            )
            continue

        o24_idx[k] = best_o
        faults.append(
            AccelPolarityFault(
                slot=k,
                o24_index=best_o,
                label=OCTAHEDRAL_O24_LABELS[best_o],
                votes=len(vlist),
                r2=max_r2,
                vert_corr=mean_vert,
            )
        )

        if mode == "auto" and max_r2 >= 0.42:
            a_pcb_sel[k] = _apply_o24_to_slot_stream_in_place(proc, k, best_o, a_sel[k], r_sel[k], sel)
        else:
            valid_refs.discard(k)
            quarantined[k] = True

    _finalize_unpeeled_slots_and_surviving_priors()
    return Stage0PolarityResult(o24_idx, faults, quarantined, fault_mask, evaluated_mask)


# ---------------------------------------------------------------------------
# Stage 1A: Floor-Invariant Stand Anchor t_0 (UCS:2577-2748)
# ---------------------------------------------------------------------------


def _avg_quat_window_to_so3(q_arr: np.ndarray, lo: int, hi: int) -> np.ndarray:
    out9 = np.empty(9, dtype=np.float64)
    if hi > lo:
        mats = quats_to_mats(q_arr[lo:hi]).reshape(-1, 9)
        sum9 = _seq_sum_axis(mats, axis=0) * (1.0 / float(hi - lo))
    else:
        sum9 = np.zeros(9, dtype=np.float64)
    project_to_so3(sum9, 0, out9, 0)
    return out9


def select_stand_anchor(
    proc: PreprocessedCapture,
    stand_anchor: StandAnchorInput | None = None,
) -> Stage1AnchorResult:
    """Stage 1A: Floor-invariant quiet-standing anchor t_0 or StandLock passthrough (UCS:2577-2748)."""
    n = proc.n
    hy = np.ascontiguousarray(proc.hmd_pos[:, 1], dtype=np.float64)
    hmd_vxz = np.hypot(proc.hmd_vel[:, 0], proc.hmd_vel[:, 2])

    s2 = np.zeros(n, dtype=np.float64)
    for k in proc.active_slots:
        wf = proc.w_filt[int(k)]
        assert wf is not None
        s2 += wf[:, 0] * wf[:, 0] + wf[:, 1] * wf[:, 1] + wf[:, 2] * wf[:, 2]
    w_body = np.sqrt(s2 * (1.0 / float(proc.active_slots.size)))
    hmd_tilt = np.arccos(np.clip(quats_to_mats(proc.hmd_quat)[:, 1, 1], -1.0, 1.0))

    win = max(3, _round_to_int(0.35 * proc.fs))
    w_sm = np.empty(n, dtype=np.float64)
    v_sm = np.empty(n, dtype=np.float64)
    y_sm = np.empty(n, dtype=np.float64)
    tilt_sm = np.empty(n, dtype=np.float64)
    rolling_mean_same(w_body, win, w_sm)
    rolling_mean_same(hmd_vxz, win, v_sm)
    rolling_mean_same(hy, win, y_sm)
    rolling_mean_same(hmd_tilt, win, tilt_sm)

    level_mask = tilt_sm <= 0.314159265
    if int(np.count_nonzero(level_mask)) >= 10:
        y_high = percentile_copy(y_sm[level_mask], 95.0)
    else:
        y_high = percentile_copy(y_sm, 95.0)

    is_live = (stand_anchor is not None) and (not stand_anchor.has_explicit_stand_window)
    edge = max(4, win // 2)

    dy_down = np.maximum(0.0, y_high - y_sm)
    tilt_pen = tilt_sm / 0.18
    sc = (dy_down / 0.05) ** 2 + (w_sm / 0.12) ** 2 + (v_sm / 0.12) ** 2 + tilt_pen * tilt_pen
    if not is_live:
        for side in range(2):
            cp = proc.ctrl_pos[side]
            if cp is not None:
                cv = proc.ctrl_valid[side]
                drop = hy - cp[:, 1]
                pen_m = cv & (drop < 0.55)
                if np.any(pen_m):
                    r = (0.55 - drop[pen_m]) / 0.18
                    sc[pen_m] += 0.5 * r * r
    if n > 2 * edge + 4:
        sc[:edge] += 1e3
        sc[n - edge :] += 1e3
    best_i0 = int(np.argmin(sc))

    hw = max(1, _round_to_int(0.15 * proc.fs))
    lo = max(0, best_i0 - hw)
    hi = min(n, best_i0 + hw + 1)

    r_raw0 = np.zeros((MAX_BODY_SLOTS, 9), dtype=np.float64)
    r_raw0[:, 0] = 1.0
    r_raw0[:, 4] = 1.0
    r_raw0[:, 8] = 1.0

    ext_q_arr = None
    if stand_anchor is not None and stand_anchor.q_raw_stand is not None:
        ext_q_arr = np.ascontiguousarray(stand_anchor.q_raw_stand, dtype=np.float64)
        if ext_q_arr.ndim == 1 and ext_q_arr.size % 4 == 0:
            ext_q_arr = ext_q_arr.reshape((-1, 4))

    for k in proc.active_slots:
        k_i = int(k)
        used_ext = False
        if ext_q_arr is not None and k_i < ext_q_arr.shape[0]:
            qw, qx, qy, qz = (
                float(ext_q_arr[k_i, 0]),
                float(ext_q_arr[k_i, 1]),
                float(ext_q_arr[k_i, 2]),
                float(ext_q_arr[k_i, 3]),
            )
            if is_finite_quat(qw, qx, qy, qz, 1e-24):
                quat_to_mat3_wxyz(qw, qx, qy, qz, r_raw0[k_i], 0)
                used_ext = True
        if not used_ext:
            qf = proc.q_filt[k_i]
            assert qf is not None
            r_raw0[k_i] = _avg_quat_window_to_so3(qf, lo, hi)

    r_hmd0 = _avg_quat_window_to_so3(proc.hmd_quat, lo, hi)
    y_mean = float(np.mean(hy[lo:hi])) if hi > lo else float(hy[best_i0])

    if stand_anchor is not None and math.isfinite(stand_anchor.y_stand_m) and stand_anchor.y_stand_m > 0.3:
        y_stand = float(stand_anchor.y_stand_m)
    else:
        y_stand = y_mean
    if stand_anchor is not None and math.isfinite(stand_anchor.hmd_yaw_stand_rad):
        psi_hmd0 = float(wrap_rad(float(stand_anchor.hmd_yaw_stand_rad)))
    else:
        psi_hmd0 = float(hmd_yaw_rad_from_mat3(r_hmd0, 0))

    return Stage1AnchorResult(
        i0=best_i0,
        t0_sec=float(proc.t_sec[0] if is_live else proc.t_sec[best_i0]),
        y_stand_hmd=y_stand,
        y_high_p95=y_high,
        r_hmd0=r_hmd0,
        psi_hmd0=psi_hmd0,
        r_raw0=r_raw0,
    )


# ---------------------------------------------------------------------------
# Stage 1B helpers (vectorized NumPy; B&B DFS in calib_unified_s012_kernels.py K2)
# ---------------------------------------------------------------------------


def _wrap_rad_batch(rad: np.ndarray) -> np.ndarray:
    return ((rad + math.pi) % _TWO_PI) - math.pi


def _sigmoid_batch(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore"):
        return np.where(x >= 20.0, 1.0, np.where(x <= -20.0, 0.0, 1.0 / (1.0 + np.exp(-x))))


def _softplus_batch(x: np.ndarray, beta: float) -> np.ndarray:
    z = beta * x
    with np.errstate(over="ignore", under="ignore"):
        return np.where(z > 20.0, z / beta, np.where(z < -30.0, 0.0, np.log1p(np.exp(z)) / beta))


def _percentile_sorted_axis0(arr_2d: np.ndarray, pct: float) -> np.ndarray:
    """Column-wise ik_math.percentile_sorted along axis 0 of a (k, n) array."""
    s = np.sort(arr_2d, axis=0)
    cnt = s.shape[0]
    if cnt <= 0:
        return np.zeros(s.shape[1], dtype=np.float64)
    if cnt == 1:
        return s[0].copy()
    p = min(100.0, max(0.0, float(pct)))
    pos = p * 0.01 * float(cnt - 1)
    lo = int(pos)
    hi = cnt - 1 if (lo + 1) >= cnt else (lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def hinge_axis_residual(w1: np.ndarray, w2: np.ndarray) -> float:
    """Measure hinge-axis agreement between two angular-velocity streams (UCS:2778-2865)."""
    x1, y1, z1 = w1[:, 0], w1[:, 1], w1[:, 2]
    x2, y2, z2 = w2[:, 0], w2[:, 1], w2[:, 2]
    n1 = np.sqrt(x1 * x1 + y1 * y1 + z1 * z1)
    n2 = np.sqrt(x2 * x2 + y2 * y2 + z2 * z2)
    act = (n1 + n2) > 0.6
    act_cnt = int(np.count_nonzero(act))
    if act_cnt < 20:
        return 0.5
    ax1, ay1, az1 = x1[act], y1[act], z1[act]
    ax2, ay2, az2 = x2[act], y2[act], z2[act]
    g1 = np.zeros(9, dtype=np.float64)
    g2 = np.zeros(9, dtype=np.float64)
    g1[0] = _seq_sum_1d(ax1 * ax1)
    g1[1] = _seq_sum_1d(ax1 * ay1)
    g1[2] = _seq_sum_1d(ax1 * az1)
    g1[4] = _seq_sum_1d(ay1 * ay1)
    g1[5] = _seq_sum_1d(ay1 * az1)
    g1[8] = _seq_sum_1d(az1 * az1)
    g1[3], g1[6], g1[7] = g1[1], g1[2], g1[5]
    g2[0] = _seq_sum_1d(ax2 * ax2)
    g2[1] = _seq_sum_1d(ax2 * ay2)
    g2[2] = _seq_sum_1d(ax2 * az2)
    g2[4] = _seq_sum_1d(ay2 * ay2)
    g2[5] = _seq_sum_1d(ay2 * az2)
    g2[8] = _seq_sum_1d(az2 * az2)
    g2[3], g2[6], g2[7] = g2[1], g2[2], g2[5]

    eigs = np.empty(3, dtype=np.float64)
    work_a = np.empty(9, dtype=np.float64)
    v1 = np.empty(9, dtype=np.float64)
    v2 = np.empty(9, dtype=np.float64)
    if cyclic_jacobi_symmetric(3, g1, 0, eigs, work_a, v1, False, 20) == 0:
        return 0.5
    if cyclic_jacobi_symmetric(3, g2, 0, eigs, work_a, v2, False, 20) == 0:
        return 0.5
    j1x, j1y, j1z = float(v1[0]), float(v1[3]), float(v1[6])
    j2x, j2y, j2z = float(v2[0]), float(v2[3]), float(v2[6])
    cx1 = ay1 * j1z - az1 * j1y
    cy1 = az1 * j1x - ax1 * j1z
    cz1 = ax1 * j1y - ay1 * j1x
    c1 = np.sqrt(cx1 * cx1 + cy1 * cy1 + cz1 * cz1)
    cx2 = ay2 * j2z - az2 * j2y
    cy2 = az2 * j2x - ax2 * j2z
    cz2 = ax2 * j2y - ay2 * j2x
    c2 = np.sqrt(cx2 * cx2 + cy2 * cy2 + cz2 * cz2)
    sum_c1 = _seq_sum_1d(c1 * c1)
    sum_c2 = _seq_sum_1d(c2 * c2)
    d = c1 - c2
    sum_diff2 = _seq_sum_1d(d * d)
    inv_cnt = 1.0 / float(act_cnt)
    denom = math.sqrt((sum_c1 + sum_c2) * inv_cnt) + 0.1
    return math.sqrt(sum_diff2 * inv_cnt) / denom


def _compute_robust_body_heading_chest(
    q_ch: np.ndarray,
    r0_ch: np.ndarray,
    hmd_quat: np.ndarray,
    hmd_ok: np.ndarray,
    phi_ch: float,
    psi_hmd0: float,
) -> float:
    ok_idx = np.flatnonzero(hmd_ok)
    if ok_idx.size < 15:
        return psi_hmd0
    r_ch = quats_to_mats(q_ch[ok_idx])
    r0 = r0_ch.reshape(3, 3)
    rt11 = r_ch[:, 1, 0] * r0[1, 0] + r_ch[:, 1, 1] * r0[1, 1] + r_ch[:, 1, 2] * r0[1, 2]
    up = np.isfinite(rt11) & (rt11 > 0.85)
    if int(np.count_nonzero(up)) < 15:
        return psi_hmd0
    idx_u = ok_idx[up]
    rt = _mm_tb_batch(r_ch[up], r0[None, :, :])
    cp = math.cos(phi_ch)
    sp = math.sin(phi_ch)
    r02 = cp * rt[:, 0, 2] + sp * rt[:, 2, 2]
    r22 = -sp * rt[:, 0, 2] + cp * rt[:, 2, 2]
    ok_r = np.isfinite(r02) & np.isfinite(r22) & ((r02 * r02 + r22 * r22) >= 1e-12)
    if int(np.count_nonzero(ok_r)) < 15:
        return psi_hmd0
    dpsi = _wrap_rad_batch(np.arctan2(r02[ok_r], r22[ok_r]) - phi_ch)
    r_h = quats_to_mats(hmd_quat[idx_u[ok_r]])
    hmd_yaw = _hmd_yaw_batch(r_h)
    ok_h = np.isfinite(hmd_yaw)
    if int(np.count_nonzero(ok_h)) < 15:
        return psi_hmd0
    cand = _wrap_rad_batch(hmd_yaw[ok_h] - dpsi[ok_h])
    med_s = float(np.median(np.sin(cand)))
    med_c = float(np.median(np.cos(cand)))
    if (not math.isfinite(med_s)) or (not math.isfinite(med_c)) or (med_s * med_s + med_c * med_c) < 1e-12:
        return psi_hmd0
    return math.atan2(med_s, med_c)


def _compute_sphere_scores(
    q_ch: np.ndarray,
    r0_ch: np.ndarray,
    hmd_pos: np.ndarray,
    hmd_quat: np.ndarray,
    ctrl_pos: np.ndarray,
    sub: np.ndarray,
    phi_ch: float,
    psi_b0: float,
    side_s: int,
    active_slots: np.ndarray,
    q_all_sub: np.ndarray,
    r0_all: np.ndarray,
    sph_cos24: np.ndarray,
    sph_sin24: np.ndarray,
) -> np.ndarray:
    scores = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    ms = int(sub.size)
    if ms <= 0:
        return scores
    ry_l = rot_y_batch(np.float64(phi_ch))[None, :, :]
    ry_r = rot_y_batch(np.float64(psi_b0 - phi_ch))[None, :, :]
    sign_s = -1.0 if side_s == 0 else 1.0
    inv_ms = 1.0 / float(ms)

    r_hmd = quats_to_mats(hmd_quat[sub])
    v_neck = _mv_batch(r_hmd, np.array((0.0, -0.085, 0.11), dtype=np.float64)[None, :])
    p_neck = hmd_pos[sub] + v_neck

    rt_ch = _mm_tb_batch(quats_to_mats(q_ch[sub]), r0_ch.reshape(1, 3, 3))
    r_ch_w = _mm_batch(_mm_batch(ry_l, rt_ch), ry_r)
    p_sh = p_neck + (0.18 * sign_s) * r_ch_w[:, :, 0] - 0.09 * r_ch_w[:, :, 1]
    dp_sh = ctrl_pos[sub] - p_sh

    mu_x = _seq_sum_1d(dp_sh[:, 0]) * inv_ms
    mu_y = _seq_sum_1d(dp_sh[:, 1]) * inv_ms
    mu_z = _seq_sum_1d(dp_sh[:, 2]) * inv_ms
    dp_var = _seq_sum_1d((dp_sh[:, 0] - mu_x) ** 2 + (dp_sh[:, 1] - mu_y) ** 2 + (dp_sh[:, 2] - mu_z) ** 2)
    dp_std = math.sqrt(dp_var * inv_ms)
    w_sph = (dp_std * dp_std) / (dp_std * dp_std + 0.12 * 0.12)

    null_d = np.sqrt(dp_sh[:, 0] ** 2 + dp_sh[:, 1] ** 2 + dp_sh[:, 2] ** 2)
    null_mu = _seq_sum_1d(null_d) * inv_ms
    null_var = _seq_sum_1d((null_d - null_mu) ** 2)
    pen_null = max(0.0, 0.22 - null_mu) + max(0.0, null_mu - 0.58)
    null_err = math.sqrt(null_var * inv_ms) + 0.8 * pen_null
    denom = max(null_err, 0.05)

    cg = sph_cos24[:, None]
    sg = sph_sin24[:, None]
    dpx = dp_sh[:, 0][None, :]
    dpy = dp_sh[:, 1][None, :]
    dpz = dp_sh[:, 2][None, :]

    for k in active_slots:
        k_i = int(k)
        rt_k = _mm_tb_batch(quats_to_mats(q_all_sub[k_i]), r0_all[k_i].reshape(1, 3, 3))
        u0 = rt_k[:, 0, 1][None, :]
        u1 = rt_k[:, 1, 1][None, :]
        u2 = rt_k[:, 2, 1][None, :]
        vx = (cg * u0 + sg * u2) * (-0.30)
        vy = u1 * (-0.30)
        vz = (-sg * u0 + cg * u2) * (-0.30)
        ex = dpx - vx
        ey = dpy - vy
        ez = dpz - vz
        dists = np.sqrt(ex * ex + ey * ey + ez * ez)
        mu_d = _seq_sum_axis(dists, axis=1) * inv_ms
        var_d = _seq_sum_axis((dists - mu_d[:, None]) ** 2, axis=1)
        pen = np.maximum(0.0, 0.22 - mu_d) + np.maximum(0.0, mu_d - 0.58)
        err_g = np.sqrt(var_d * inv_ms) + 0.8 * pen
        best_err = float(np.min(err_g))
        rel_imp = (best_err - null_err) / denom
        if rel_imp < -0.8:
            rel_imp = -0.8
        elif rel_imp > 0.4:
            rel_imp = 0.4
        scores[k_i] = w_sph * rel_imp
    return scores


def verify_and_reassign_roles(
    proc: PreprocessedCapture,
    stand: Stage1AnchorResult,
    quarantined: np.ndarray,
    enable: bool = True,
    blind_mode: bool = False,
    pacer: Any = None,
    exclude_mask: np.ndarray | None = None,
) -> Stage1RoleResult:
    """Stage 1B: Centered Bayes-factor role verification + forearm-sphere constancy (UCS:2867-3881)."""
    active = proc.active_slots
    id_map = np.full(MAX_BODY_SLOTS, -1, dtype=np.int32)
    for k in active:
        id_map[int(k)] = int(k)
    if (not enable) or active.size < 4:
        return Stage1RoleResult(False, id_map, 0.0, 0.0, 0.0, 0.0, [])

    accel_ok = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    for k in range(MAX_BODY_SLOTS):
        accel_ok[k] = (
            bool(proc.slot_is_imu[k])
            and bool(proc.slot_has_accel[k])
            and (proc.a_filt[k] is not None)
            and (not bool(quarantined[k]))
        )
    clean_accel_slots = [int(k) for k in active if accel_ok[int(k)]]
    n = proc.n
    if clean_accel_slots:
        a_stack = np.stack([proc.a_filt[k] for k in clean_accel_slots], axis=0)
        exc = _o24_exc_scores(a_stack, proc.hmd_acc)
    else:
        exc = np.linalg.norm(proc.hmd_acc, axis=1)
    if exclude_mask is not None:
        exc = np.where(exclude_mask, 0.0, exc)

    sel = select_excited_indices(exc, thresh=0.30, min_count=40, max_count=260, fallback_top=180)
    m = int(sel.size)
    if m < 10 or ((not blind_mode) and (n < 60 or m < 30)):
        return Stage1RoleResult(False, id_map, 0.0, 0.0, 0.0, 0.0, [])

    rt_sel: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    kt_sel: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    a_sel: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
    rms_a = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    rms_w = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    c_acc = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    c_ang = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)

    for k in active:
        k_i = int(k)
        rtk = np.empty((m, 9), dtype=np.float64)
        ktk = np.empty((m, 9), dtype=np.float64)
        ak = np.empty((m, 3), dtype=np.float64)
        slice_slot_matrices_and_k(proc, k_i, sel, stand.r_raw0[k_i], rtk, ktk, ak)
        rt_sel[k_i] = rtk
        kt_sel[k_i] = ktk
        a_sel[k_i] = ak
        wf = proc.w_filt[k_i]
        assert wf is not None
        w_sub = wf[sel]
        rms_w[k_i] = math.sqrt(float(np.sum(w_sub * w_sub)) / float(m))
        if accel_ok[k_i]:
            a_norm = np.sqrt(np.sum(ak * ak, axis=1))
            p75 = float(percentile_copy(np.ascontiguousarray(a_norm, dtype=np.float64), 75.0))
            cap_a = max(2.5, 3.0 * p75)
            v_clip = np.minimum(a_norm, cap_a)
            rms_a[k_i] = math.sqrt(float(np.dot(v_clip, v_clip)) / float(m))
            ra2 = rms_a[k_i] * rms_a[k_i]
            c_acc[k_i] = ra2 / (ra2 + 0.09 * 0.09)
        rw2 = rms_w[k_i] * rms_w[k_i]
        c_ang[k_i] = rw2 / (rw2 + 0.12 * 0.12)

    pair_acc_w_mat = np.zeros((MAX_BODY_SLOTS, MAX_BODY_SLOTS), dtype=np.float64)
    for i in active:
        ii = int(i)
        for j in active:
            jj = int(j)
            if accel_ok[ii] and accel_ok[jj]:
                p2 = 0.5 * (rms_a[ii] * rms_a[ii] + rms_a[jj] * rms_a[jj])
                pair_acc_w_mat[ii, jj] = p2 / (p2 + 0.10 * 0.10)

    nres = np.full((MAX_BODY_SLOTS, MAX_BODY_SLOTS), NR_NULL_EDGE, dtype=np.float64)
    pair_psi = np.zeros((MAX_BODY_SLOTS, MAX_BODY_SLOTS), dtype=np.float64)
    pair_ui = np.zeros((MAX_BODY_SLOTS, MAX_BODY_SLOTS, 3), dtype=np.float64)
    pair_uj = np.zeros((MAX_BODY_SLOTS, MAX_BODY_SLOTS, 3), dtype=np.float64)

    for ai_idx in range(active.size):
        i = int(active[ai_idx])
        for aj_idx in range(ai_idx + 1, active.size):
            j = int(active[aj_idx])
            _maybe_yield(pacer)
            if (not accel_ok[i]) or (not accel_ok[j]):
                continue
            ai_a, ki_a, aj_a, kj_a = a_sel[i], kt_sel[i], a_sel[j], kt_sel[j]
            assert ai_a is not None and ki_a is not None and aj_a is not None and kj_a is not None
            err, psi, ui, uj = pair_accel_fit_fast(
                ai_a, ki_a, aj_a, kj_a, m, n_yaw=12, ridge=0.04, u_cap=0.45, robust_cauchy=True
            )
            scale = math.sqrt(0.5 * (rms_a[i] * rms_a[i] + rms_a[j] * rms_a[j]) + 0.08 * 0.08)
            nr = math.sqrt(err) / scale
            nres[i, j] = nr
            nres[j, i] = nr
            pair_psi[i, j] = psi
            pair_psi[j, i] = float(wrap_rad(-psi))
            pair_ui[i, j] = ui
            pair_uj[i, j] = uj
            pair_ui[j, i] = uj
            pair_uj[j, i] = ui

    # HMD -> node coupling
    r_hmd_sel = np.empty((m, 9), dtype=np.float64)
    k_hmd_sel = np.empty((m, 9), dtype=np.float64)
    a_hmd_sel = np.empty((m, 3), dtype=np.float64)
    slice_hmd_k_and_a(proc.hmd_quat, proc.hmd_w, proc.hmd_alpha, proc.hmd_acc, sel, r_hmd_sel, k_hmd_sel, a_hmd_sel)
    k_hmd_33 = k_hmd_sel.reshape((m, 3, 3))
    a_neck_nom = np.ascontiguousarray(
        a_hmd_sel + k_hmd_33 @ np.array((0.0, -0.085, 0.11), dtype=np.float64), dtype=np.float64
    )
    rms_h = math.sqrt(float(np.sum(a_hmd_sel * a_hmd_sel)) / float(m))
    c_acc_hmd = (rms_h * rms_h) / (rms_h * rms_h + 0.09 * 0.09)
    hmd_nres = np.full(MAX_BODY_SLOTS, NR_NULL_EDGE, dtype=np.float64)
    hmd_psi = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    hmd_u = np.zeros((MAX_BODY_SLOTS, 3), dtype=np.float64)
    for i in active:
        ii = int(i)
        if not accel_ok[ii]:
            continue
        ai_a, ki_a = a_sel[ii], kt_sel[ii]
        assert ai_a is not None and ki_a is not None
        err, psi, ui, _ = pair_accel_fit_fast(
            ai_a, ki_a, a_neck_nom, None, m, zero_kj=True, n_yaw=12, ridge=0.06, u_cap=0.45, robust_cauchy=True
        )
        scale = math.sqrt(0.5 * (rms_a[ii] * rms_a[ii] + rms_h * rms_h) + 0.08 * 0.08)
        hmd_nres[ii] = math.sqrt(err) / scale
        hmd_psi[ii] = psi
        hmd_u[ii] = ui

    # Hinge coupling matrix
    hinge_mat = np.full((MAX_BODY_SLOTS, MAX_BODY_SLOTS), 0.5, dtype=np.float64)
    for ai_idx in range(active.size):
        i = int(active[ai_idx])
        wi = proc.w_filt[i]
        assert wi is not None
        for aj_idx in range(ai_idx + 1, active.size):
            j = int(active[aj_idx])
            wj = proc.w_filt[j]
            assert wj is not None
            hr = float(hinge_axis_residual(wi, wj))
            hinge_mat[i, j] = hr
            hinge_mat[j, i] = hr

    # Controller-to-arm coupling
    ctrl_nres = np.full((MAX_BODY_SLOTS, 2), NR_NULL_CTRL, dtype=np.float64)
    ctrl_obs_w = np.zeros((MAX_BODY_SLOTS, 2), dtype=np.float64)
    has_ctrl = np.zeros(2, dtype=np.bool_)
    for s in range(2):
        if proc.ctrl_pos[s] is not None:
            has_ctrl[s] = (float(np.count_nonzero(proc.ctrl_valid[s])) / float(n)) > 0.25
    for s in range(2):
        if not has_ctrl[s]:
            continue
        valid_idx = np.flatnonzero(proc.ctrl_valid[s]).astype(np.int32)
        if valid_idx.size < 25:
            continue
        ca = proc.ctrl_acc[s]
        assert ca is not None
        exc_c = np.sqrt(np.sum(ca[valid_idx] ** 2, axis=1))
        local_sel = select_excited_indices(exc_c, thresh=0.35, min_count=35, max_count=220, fallback_top=160)
        csel = valid_idx[local_sel]
        mc = int(csel.size)
        ac = np.ascontiguousarray(ca[csel], dtype=np.float64)
        rms_c = math.sqrt(float(np.sum(ac * ac)) / float(mc))
        c_ctrl_s = (rms_c * rms_c) / (rms_c * rms_c + 0.35 * 0.35)
        rt_tmp = np.empty((mc, 9), dtype=np.float64)
        kt_tmp = np.empty((mc, 9), dtype=np.float64)
        ai_tmp = np.empty((mc, 3), dtype=np.float64)
        for i in active:
            ii = int(i)
            if not accel_ok[ii]:
                continue
            slice_slot_matrices_and_k(proc, ii, csel, stand.r_raw0[ii], rt_tmp, kt_tmp, ai_tmp)
            rms_ai_c = math.sqrt(float(np.sum(ai_tmp * ai_tmp)) / float(mc))
            c_ai_c = (rms_ai_c * rms_ai_c) / (rms_ai_c * rms_ai_c + 0.09 * 0.09)
            err, _, _, _ = pair_accel_fit_fast(
                ai_tmp, kt_tmp, ac, None, mc, zero_kj=True, n_yaw=12, ridge=0.05, u_cap=0.55, robust_cauchy=True
            )
            scale = math.sqrt(0.5 * (rms_ai_c * rms_ai_c + rms_c * rms_c) + 0.10 * 0.10)
            ctrl_nres[ii, s] = math.sqrt(err) / scale
            ctrl_obs_w[ii, s] = math.sqrt(c_ctrl_s * c_ai_c)

    # Forearm-sphere distance-constancy Bayes factor table (precomputed cleanly for active accel_ok chest candidates)
    ctrl_sub: list[np.ndarray | None] = [None, None]
    for s in range(2):
        if not has_ctrl[s]:
            continue
        vs = np.flatnonzero(proc.ctrl_valid[s] & proc.hmd_ok).astype(np.int32)
        if vs.size >= 25:
            take = min(160, int(vs.size))
            pos = (np.arange(take, dtype=np.int64) * (vs.size - 1)) // (take - 1) if take > 1 else np.zeros(1, np.int64)
            ctrl_sub[s] = np.ascontiguousarray(vs[pos], dtype=np.int32)

    sph_angles = -math.pi + _TWO_PI * np.arange(24, dtype=np.float64) / 24.0
    sph_cos24 = np.cos(sph_angles)
    sph_sin24 = np.sin(sph_angles)
    sphere_table = np.zeros((MAX_BODY_SLOTS, 2, MAX_BODY_SLOTS), dtype=np.float64)
    active_set = {int(k) for k in active}
    need_sphere = (SLOT_CHEST in active_set) and (
        (SLOT_L_UA in active_set and bool(has_ctrl[0])) or (SLOT_R_UA in active_set and bool(has_ctrl[1]))
    )
    if need_sphere:
        psi_b0_cache: dict[int, float] = {}
        for s in range(2):
            sub = ctrl_sub[s]
            cp_s = proc.ctrl_pos[s]
            if sub is None or cp_s is None:
                continue
            q_all_sub = np.zeros((MAX_BODY_SLOTS, sub.size, 4), dtype=np.float64)
            q_all_sub[:, :, 0] = 1.0
            for k in active:
                kk = int(k)
                qk = proc.q_filt[kk]
                assert qk is not None
                q_all_sub[kk] = qk[sub]
            for rch in active:
                rch_i = int(rch)
                if not accel_ok[rch_i]:
                    continue
                phi_ch = float(wrap_rad(-hmd_psi[rch_i]))
                if rch_i not in psi_b0_cache:
                    q_ch = proc.q_filt[rch_i]
                    assert q_ch is not None
                    psi_b0_cache[rch_i] = float(
                        _compute_robust_body_heading_chest(
                            q_ch, stand.r_raw0[rch_i], proc.hmd_quat, proc.hmd_ok, phi_ch, stand.psi_hmd0
                        )
                    )
                q_ch = proc.q_filt[rch_i]
                assert q_ch is not None
                sphere_table[rch_i, s] = _compute_sphere_scores(
                    q_ch,
                    stand.r_raw0[rch_i],
                    proc.hmd_pos,
                    proc.hmd_quat,
                    cp_s,
                    sub,
                    phi_ch,
                    psi_b0_cache[rch_i],
                    s,
                    active,
                    q_all_sub,
                    stand.r_raw0,
                    sph_cos24,
                    sph_sin24,
                )

    tree_edges = active_tree_edges(active)

    def score_assignment(assign: np.ndarray) -> float:
        total = 0.0
        if SLOT_CHEST in active_set:
            rc = int(assign[SLOT_CHEST])
            w_hc = math.sqrt(c_acc[rc] * c_acc_hmd)
            total += 1.8 * w_hc * (hmd_nres[rc] - NR_NULL_EDGE)
            uc_y = float(hmd_u[rc, 1])
            if uc_y < -0.06:
                total += 0.6 * w_hc * c_ang[rc] * (-uc_y - 0.06)
        for p_slot, c_slot in tree_edges:
            rp = int(assign[p_slot])
            rc = int(assign[c_slot])
            nr = float(nres[rp, rc])
            w_acc_pc = float(pair_acc_w_mat[rp, rc])
            w_ang_pc = math.sqrt(c_ang[rp] * c_ang[rc])
            w_e = 1.6 if p_slot in (SLOT_CHEST, SLOT_WAIST, SLOT_HIP) else 1.4
            if (quarantined[rp] or quarantined[rc]) and proc.slot_is_imu[rp] and proc.slot_is_imu[rc]:
                total -= 0.35 * w_e * w_ang_pc
            else:
                total += w_e * w_acc_pc * (nr - NR_NULL_EDGE)
            if c_slot != SLOT_L_UA and c_slot != SLOT_R_UA:
                up_y = float(pair_ui[rp, rc, 1])
                uc_y = float(pair_uj[rp, rc, 1])
                w_vert = math.sqrt(w_acc_pc * w_ang_pc)
                vert_sep = uc_y - up_y
                if vert_sep < -0.02:
                    total += 2.5 * w_vert * (-vert_sep - 0.02)
                if up_y > 0.06:
                    total += 1.5 * w_vert * (up_y - 0.06)
                if uc_y < -0.06:
                    total += 1.5 * w_vert * (-uc_y - 0.06)
            if (p_slot == SLOT_L_TH and c_slot == SLOT_L_SH) or (p_slot == SLOT_R_TH and c_slot == SLOT_R_SH):
                w_hinge = w_ang_pc if (blind_mode or quarantined[rp] or quarantined[rc]) else (w_ang_pc * w_acc_pc)
                total += 0.6 * w_hinge * (hinge_mat[rp, rc] - NR_NULL_HINGE)
        if {SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH}.issubset(active_set):
            rlt, rrt = int(assign[SLOT_L_TH]), int(assign[SLOT_R_TH])
            rls, rrs = int(assign[SLOT_L_SH]), int(assign[SLOT_R_SH])
            w_leg_sep = math.sqrt(pair_acc_w_mat[rlt, rls] * pair_acc_w_mat[rrt, rrs])
            total += 0.8 * w_leg_sep * ((nres[rlt, rls] + nres[rrt, rrs]) - (nres[rlt, rrs] + nres[rrt, rls]))
        rch_cur = int(assign[SLOT_CHEST]) if SLOT_CHEST in active_set else -1
        if SLOT_L_UA in active_set and has_ctrl[0]:
            rl = int(assign[SLOT_L_UA])
            total += 1.2 * ctrl_obs_w[rl, 0] * (ctrl_nres[rl, 0] - NR_NULL_CTRL)
            if has_ctrl[1]:
                total -= 0.4 * ctrl_obs_w[rl, 1] * (ctrl_nres[rl, 1] - NR_NULL_CTRL)
            if rch_cur >= 0 and accel_ok[rch_cur]:
                total += float(sphere_table[rch_cur, 0, rl])
        if SLOT_R_UA in active_set and has_ctrl[1]:
            rr = int(assign[SLOT_R_UA])
            total += 1.2 * ctrl_obs_w[rr, 1] * (ctrl_nres[rr, 1] - NR_NULL_CTRL)
            if has_ctrl[0]:
                total -= 0.4 * ctrl_obs_w[rr, 0] * (ctrl_nres[rr, 0] - NR_NULL_CTRL)
            if rch_cur >= 0 and accel_ok[rch_cur]:
                total += float(sphere_table[rch_cur, 1, rr])
        return total

    def compute_lr_signed(assign: np.ndarray) -> float:
        if not {SLOT_HIP, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH}.issubset(active_set):
            return 0.0
        rhp, rch = int(assign[SLOT_HIP]), int(assign[SLOT_CHEST])
        rlt, rrt = int(assign[SLOT_L_TH]), int(assign[SLOT_R_TH])
        if (not accel_ok[rlt]) or (not accel_ok[rrt]) or (not accel_ok[rch]):
            return 0.0
        phi_ch = float(wrap_rad(-hmd_psi[rch]))
        if accel_ok[rhp]:
            r_ref = rhp
            if SLOT_WAIST in active_set and accel_ok[int(assign[SLOT_WAIST])]:
                rwa = int(assign[SLOT_WAIST])
                phi_ref = float(wrap_rad(phi_ch + pair_psi[rch, rwa] + pair_psi[rwa, rhp]))
            else:
                phi_ref = float(wrap_rad(phi_ch + pair_psi[rch, rhp]))
        elif SLOT_WAIST in active_set and accel_ok[int(assign[SLOT_WAIST])]:
            rwa = int(assign[SLOT_WAIST])
            r_ref = rwa
            phi_ref = float(wrap_rad(phi_ch + pair_psi[rch, rwa]))
        else:
            r_ref = rch
            phi_ref = phi_ch
        u_ref_lt = pair_ui[r_ref, rlt]
        u_ref_rt = pair_ui[r_ref, rrt]
        q_ch = proc.q_filt[rch]
        assert q_ch is not None
        psi_body_rob = float(
            _compute_robust_body_heading_chest(
                q_ch, stand.r_raw0[rch], proc.hmd_quat, proc.hmd_ok, phi_ch, stand.psi_hmd0
            )
        )
        right_x = math.cos(psi_body_rob)
        right_z = -math.sin(psi_body_rob)
        dux = float(u_ref_rt[0] - u_ref_lt[0])
        duz = float(u_ref_rt[2] - u_ref_lt[2])
        cp = math.cos(phi_ref)
        sp = math.sin(phi_ref)
        du_vr_x = cp * dux + sp * duz
        du_vr_z = -sp * dux + cp * duz
        prod = c_ang[r_ref] * min(c_ang[rlt], c_ang[rrt]) * c_acc[r_ref] * min(c_acc[rlt], c_acc[rrt])
        w_lr_exc = math.sqrt(math.sqrt(max(0.0, prod)))
        return (du_vr_x * right_x + du_vr_z * right_z) * w_lr_exc

    def agree_count(a: np.ndarray) -> int:
        return int(np.count_nonzero(a[active] == id_map[active]))

    user_score = score_assignment(id_map)
    id_lr_signed = compute_lr_signed(id_map)
    best_assign = id_map.copy()
    best_score = user_score
    best_agree = int(active.size)

    # Warm-start with all single-pair IMU swaps
    for i_idx in range(active.size):
        a = int(active[i_idx])
        if not proc.slot_is_imu[a]:
            continue
        for j_idx in range(i_idx + 1, active.size):
            b = int(active[j_idx])
            if not proc.slot_is_imu[b]:
                continue
            cand = id_map.copy()
            cand[a] = id_map[b]
            cand[b] = id_map[a]
            sc = score_assignment(cand)
            if sc < best_score - 1e-9:
                best_score = sc
                best_assign = cand
                best_agree = agree_count(cand)

    canonical_tree_order = (
        SLOT_CHEST,
        SLOT_WAIST,
        SLOT_HIP,
        SLOT_L_TH,
        SLOT_L_SH,
        SLOT_R_TH,
        SLOT_R_SH,
        SLOT_L_UA,
        SLOT_R_UA,
        SLOT_L_FOOT,
        SLOT_R_FOOT,
    )
    order = np.array([c for c in canonical_tree_order if c in active_set], dtype=np.int32)
    k_ord = int(order.size)
    pos_of = np.full(MAX_BODY_SLOTS, -1, dtype=np.int32)
    for d in range(k_ord):
        pos_of[int(order[d])] = d
    parent_depth = np.full(k_ord, -1, dtype=np.int32)
    parent_canon = np.full(k_ord, -1, dtype=np.int32)
    for p_slot, c_slot in tree_edges:
        dc = int(pos_of[c_slot])
        dp = int(pos_of[p_slot])
        if dc >= 0 and 0 <= dp < dc:
            parent_depth[dc] = dp
            parent_canon[dc] = p_slot

    unary_cost = np.zeros((k_ord, MAX_BODY_SLOTS), dtype=np.float64)
    edge_cost = np.full((k_ord, MAX_BODY_SLOTS * MAX_BODY_SLOTS), 1e9, dtype=np.float64)
    has_sphere_side = np.full(k_ord, -1, dtype=np.int32)
    for d in range(k_ord):
        c_slot = int(order[d])
        for r in active:
            ri = int(r)
            u = 0.0
            if c_slot == SLOT_CHEST:
                w_hc = math.sqrt(c_acc[ri] * c_acc_hmd)
                u += 1.8 * w_hc * (hmd_nres[ri] - NR_NULL_EDGE)
                uc_y = float(hmd_u[ri, 1])
                if uc_y < -0.06:
                    u += 0.6 * w_hc * c_ang[ri] * (-uc_y - 0.06)
            elif c_slot == SLOT_L_UA and has_ctrl[0]:
                u += 1.2 * ctrl_obs_w[ri, 0] * (ctrl_nres[ri, 0] - NR_NULL_CTRL)
                if has_ctrl[1]:
                    u -= 0.4 * ctrl_obs_w[ri, 1] * (ctrl_nres[ri, 1] - NR_NULL_CTRL)
            elif c_slot == SLOT_R_UA and has_ctrl[1]:
                u += 1.2 * ctrl_obs_w[ri, 1] * (ctrl_nres[ri, 1] - NR_NULL_CTRL)
                if has_ctrl[0]:
                    u -= 0.4 * ctrl_obs_w[ri, 0] * (ctrl_nres[ri, 0] - NR_NULL_CTRL)
            unary_cost[d, ri] = u
        if c_slot == SLOT_L_UA and has_ctrl[0] and SLOT_CHEST in active_set:
            has_sphere_side[d] = 0
        if c_slot == SLOT_R_UA and has_ctrl[1] and SLOT_CHEST in active_set:
            has_sphere_side[d] = 1

        p_slot = int(parent_canon[d])
        if p_slot >= 0:
            w_e = 1.6 if p_slot in (SLOT_CHEST, SLOT_WAIST, SLOT_HIP) else 1.4
            is_vert = (c_slot != SLOT_L_UA) and (c_slot != SLOT_R_UA)
            is_knee = (p_slot == SLOT_L_TH and c_slot == SLOT_L_SH) or (p_slot == SLOT_R_TH and c_slot == SLOT_R_SH)
            for rp in active:
                rpi = int(rp)
                for rc in active:
                    rci = int(rc)
                    if rpi == rci:
                        continue
                    w_acc_pc = float(pair_acc_w_mat[rpi, rci])
                    w_ang_pc = math.sqrt(c_ang[rpi] * c_ang[rci])
                    if (quarantined[rpi] or quarantined[rci]) and proc.slot_is_imu[rpi] and proc.slot_is_imu[rci]:
                        e = -0.35 * w_e * w_ang_pc
                    else:
                        e = w_e * w_acc_pc * (nres[rpi, rci] - NR_NULL_EDGE)
                    if is_vert:
                        up_y = float(pair_ui[rpi, rci, 1])
                        uc_y = float(pair_uj[rpi, rci, 1])
                        w_vert = math.sqrt(w_acc_pc * w_ang_pc)
                        vert_sep = uc_y - up_y
                        if vert_sep < -0.02:
                            e += 2.5 * w_vert * (-vert_sep - 0.02)
                        if up_y > 0.06:
                            e += 1.5 * w_vert * (up_y - 0.06)
                        if uc_y < -0.06:
                            e += 1.5 * w_vert * (-uc_y - 0.06)
                    if is_knee:
                        w_hinge = w_ang_pc if (blind_mode or quarantined[rpi] or quarantined[rci]) else (w_ang_pc * w_acc_pc)
                        e += 0.6 * w_hinge * (hinge_mat[rpi, rci] - NR_NULL_HINGE)
                    edge_cost[d, rpi * MAX_BODY_SLOTS + rci] = e

    active_imu_slots = np.array([int(k) for k in active if proc.slot_is_imu[int(k)]], dtype=np.int32)
    min_from_parent = np.zeros((k_ord, MAX_BODY_SLOTS), dtype=np.float64)
    min_node_unbound = np.zeros(k_ord, dtype=np.float64)
    for d in range(k_ord):
        c_slot = int(order[d])
        c_pinned = not bool(proc.slot_is_imu[c_slot])
        p_slot = int(parent_canon[d])
        sph_lb = -0.8 if has_sphere_side[d] >= 0 else 0.0
        best_all = math.inf
        if p_slot >= 0:
            p_pinned = not bool(proc.slot_is_imu[p_slot])
            for rp in active:
                rpi = int(rp)
                if p_pinned and rpi != p_slot:
                    continue
                if (not p_pinned) and (not proc.slot_is_imu[rpi]):
                    continue
                best_for_rp = math.inf
                for rc in active:
                    rci = int(rc)
                    if rci == rpi:
                        continue
                    if c_pinned and rci != c_slot:
                        continue
                    if (not c_pinned) and (not proc.slot_is_imu[rci]):
                        continue
                    v = unary_cost[d, rci] + edge_cost[d, rpi * MAX_BODY_SLOTS + rci] + sph_lb
                    if v < best_for_rp:
                        best_for_rp = v
                min_from_parent[d, rpi] = best_for_rp if math.isfinite(best_for_rp) else 0.0
                if best_for_rp < best_all:
                    best_all = best_for_rp
        else:
            for rc in active:
                rci = int(rc)
                if c_pinned and rci != c_slot:
                    continue
                if (not c_pinned) and (not proc.slot_is_imu[rci]):
                    continue
                v = unary_cost[d, rci] + sph_lb
                if v < best_all:
                    best_all = v
        min_node_unbound[d] = best_all if math.isfinite(best_all) else 0.0

    has_leg_sep = {SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH}.issubset(active_set)
    d_lth = int(pos_of[SLOT_L_TH])
    d_lsh = int(pos_of[SLOT_L_SH])
    d_rth = int(pos_of[SLOT_R_TH])
    d_rsh = int(pos_of[SLOT_R_SH])
    leg_half_lb = np.zeros((MAX_BODY_SLOTS, MAX_BODY_SLOTS), dtype=np.float64)
    min_leg_half_lb = 0.0
    if has_leg_sep:
        max_nres_from = np.full(MAX_BODY_SLOTS, NR_NULL_EDGE, dtype=np.float64)
        for a in active:
            ai = int(a)
            mx = -math.inf
            for b in active:
                bi = int(b)
                if bi != ai and nres[ai, bi] > mx:
                    mx = float(nres[ai, bi])
            max_nres_from[ai] = mx if math.isfinite(mx) else NR_NULL_EDGE
        for a in active:
            ai = int(a)
            for b in active:
                bi = int(b)
                if ai == bi:
                    continue
                diff_ab = min(0.0, float(nres[ai, bi] - max_nres_from[ai]))
                lb = 0.8 * math.sqrt(pair_acc_w_mat[ai, bi]) * diff_ab
                leg_half_lb[ai, bi] = lb
                if lb < min_leg_half_lb:
                    min_leg_half_lb = lb

    has_both_imu_feet = (
        SLOT_L_FOOT in active_set
        and SLOT_R_FOOT in active_set
        and bool(proc.slot_is_imu[SLOT_L_FOOT])
        and bool(proc.slot_is_imu[SLOT_R_FOOT])
    )
    has_no_feet = (SLOT_L_FOOT not in active_set) and (SLOT_R_FOOT not in active_set)
    can_break_leg_sym = (
        has_leg_sep
        and bool(proc.slot_is_imu[SLOT_L_TH])
        and bool(proc.slot_is_imu[SLOT_R_TH])
        and bool(proc.slot_is_imu[SLOT_L_SH])
        and bool(proc.slot_is_imu[SLOT_R_SH])
        and (has_no_feet or has_both_imu_feet)
    )

    bnb_cutoff = min(best_score, user_score - 0.64) if ((not blind_mode) and id_lr_signed >= -0.12) else best_score
    best_assign, best_score, best_agree = role_bnb_dfs(
        active,
        active_imu_slots,
        proc.slot_is_imu,
        accel_ok,
        id_map,
        order,
        parent_depth,
        parent_canon,
        unary_cost,
        edge_cost,
        has_sphere_side,
        sphere_table,
        min_from_parent,
        min_node_unbound,
        has_leg_sep,
        d_lth,
        d_lsh,
        d_rth,
        d_rsh,
        can_break_leg_sym,
        leg_half_lb,
        min_leg_half_lb,
        nres,
        pair_acc_w_mat,
        best_assign,
        best_score,
        best_agree,
        bnb_cutoff,
        150_000,
    )
    lr_signed_m = compute_lr_signed(best_assign)

    # Resolve full-leg L<->R mirror symmetry
    if can_break_leg_sym:
        b_lt, b_rt = int(best_assign[SLOT_L_TH]), int(best_assign[SLOT_R_TH])
        b_ls, b_rs = int(best_assign[SLOT_L_SH]), int(best_assign[SLOT_R_SH])
        mirror = best_assign.copy()
        mirror[SLOT_L_TH], mirror[SLOT_R_TH] = b_rt, b_lt
        mirror[SLOT_L_SH], mirror[SLOT_R_SH] = b_rs, b_ls
        if has_both_imu_feet:
            mirror[SLOT_L_FOOT] = best_assign[SLOT_R_FOOT]
            mirror[SLOT_R_FOOT] = best_assign[SLOT_L_FOOT]
        sc_mirr = score_assignment(mirror)
        lr_mirr = -lr_signed_m
        agree_best = (
            int(b_lt == id_map[SLOT_L_TH])
            + int(b_rt == id_map[SLOT_R_TH])
            + int(b_ls == id_map[SLOT_L_SH])
            + int(b_rs == id_map[SLOT_R_SH])
        )
        agree_mirr = (
            int(b_rt == id_map[SLOT_L_TH])
            + int(b_lt == id_map[SLOT_R_TH])
            + int(b_rs == id_map[SLOT_L_SH])
            + int(b_ls == id_map[SLOT_R_SH])
        )
        if has_both_imu_feet:
            agree_best += int(best_assign[SLOT_L_FOOT] == id_map[SLOT_L_FOOT]) + int(
                best_assign[SLOT_R_FOOT] == id_map[SLOT_R_FOOT]
            )
            agree_mirr += int(mirror[SLOT_L_FOOT] == id_map[SLOT_L_FOOT]) + int(
                mirror[SLOT_R_FOOT] == id_map[SLOT_R_FOOT]
            )
        if abs(sc_mirr - best_score) < 0.10:
            if lr_mirr > 0.06 and lr_signed_m < -0.06:
                best_assign, best_score, lr_signed_m = mirror, sc_mirr, lr_mirr
            elif (not blind_mode) and abs(lr_signed_m) <= 0.06 and agree_mirr > agree_best:
                best_assign, best_score, lr_signed_m = mirror, sc_mirr, lr_mirr

    # Tie-break symmetric L_UA<->R_UA and L_FT<->R_FT in assigned mode when unobservable
    if (
        (not blind_mode)
        and SLOT_L_UA in active_set
        and SLOT_R_UA in active_set
        and bool(proc.slot_is_imu[SLOT_L_UA])
        and bool(proc.slot_is_imu[SLOT_R_UA])
    ):
        arm_mirr = best_assign.copy()
        arm_mirr[SLOT_L_UA], arm_mirr[SLOT_R_UA] = best_assign[SLOT_R_UA], best_assign[SLOT_L_UA]
        sc_arm = score_assignment(arm_mirr)
        ag_cur = int(best_assign[SLOT_L_UA] == id_map[SLOT_L_UA]) + int(best_assign[SLOT_R_UA] == id_map[SLOT_R_UA])
        ag_mir = int(arm_mirr[SLOT_L_UA] == id_map[SLOT_L_UA]) + int(arm_mirr[SLOT_R_UA] == id_map[SLOT_R_UA])
        if abs(sc_arm - best_score) < 0.10 and ag_mir > ag_cur:
            best_assign, best_score = arm_mirr, sc_arm

    if (not blind_mode) and has_both_imu_feet:
        ft_mirr = best_assign.copy()
        ft_mirr[SLOT_L_FOOT], ft_mirr[SLOT_R_FOOT] = best_assign[SLOT_R_FOOT], best_assign[SLOT_L_FOOT]
        sc_ft = score_assignment(ft_mirr)
        ag_cur = int(best_assign[SLOT_L_FOOT] == id_map[SLOT_L_FOOT]) + int(best_assign[SLOT_R_FOOT] == id_map[SLOT_R_FOOT])
        ag_mir = int(ft_mirr[SLOT_L_FOOT] == id_map[SLOT_L_FOOT]) + int(ft_mirr[SLOT_R_FOOT] == id_map[SLOT_R_FOOT])
        if abs(sc_ft - best_score) < 0.10 and ag_mir > ag_cur:
            best_assign, best_score = ft_mirr, sc_ft

    # Per-cycle ablation pruning in assigned mode
    if not blind_mode:
        cyc_vis = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
        cycles: list[list[int]] = []
        for c in active:
            ci = int(c)
            if cyc_vis[ci] or best_assign[ci] == ci:
                continue
            cyc: list[int] = []
            cur = ci
            while not cyc_vis[cur]:
                cyc_vis[cur] = True
                cyc.append(cur)
                cur = int(best_assign[cur])
            if len(cyc) >= 2:
                cycles.append(cyc)
        if len(cycles) >= 2:
            for cyc in cycles:
                rev = best_assign.copy()
                for s in cyc:
                    rev[s] = id_map[s]
                sc_rev = score_assignment(rev)
                lr_rev = compute_lr_signed(rev)
                breaks_lr = lr_signed_m > 0.12 and lr_rev < -0.06
                if (not breaks_lr) and (sc_rev - best_score < 0.40):
                    best_assign, best_score, lr_signed_m = rev, sc_rev, lr_rev

    margin = float(user_score - best_score)
    diff_from_id = bool(np.any(best_assign[active] != id_map[active]))
    if blind_mode:
        accept = diff_from_id
    else:
        accept = diff_from_id and (margin > 0.65 or (margin >= -0.05 and lr_signed_m > 0.12 and id_lr_signed < -0.12))
    final_map = best_assign if accept else id_map

    swap_list: list[SwapCandidate] = []
    if accept:
        visited = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
        reason = "UnifiedSysID Bayes+LR" if abs(lr_signed_m) > 0.12 else "UnifiedSysID Bayes-Factor"
        for c in active:
            ci = int(c)
            if visited[ci] or final_map[ci] == ci:
                continue
            cyc = []
            cur = ci
            while not visited[cur]:
                visited[cur] = True
                cyc.append(cur)
                cur = int(final_map[cur])
            for idx in range(len(cyc) - 1):
                a, b = cyc[idx], cyc[idx + 1]
                swap_list.append(
                    SwapCandidate(
                        roleA=a,
                        roleB=b,
                        label=f"{SLOT_NAMES[a]}<->{SLOT_NAMES[b]}",
                        gapScore=margin,
                        reason=reason,
                    )
                )

    return Stage1RoleResult(
        swapped=accept,
        perm_to_canonical=final_map,
        score_user=float(user_score),
        score_best=float(best_score),
        margin=margin,
        lr_signed_m=float(lr_signed_m),
        swap_candidates=swap_list,
    )


def apply_role_permutation_in_place(
    proc: PreprocessedCapture,
    stand: Stage1AnchorResult,
    pol: Stage0PolarityResult,
    perm: np.ndarray,
) -> None:
    """Apply canonical <- raw role permutation in place across proc, stand, and pol (UCS:3883-3927)."""
    orig_q = list(proc.q_filt)
    orig_a = list(proc.a_filt)
    orig_w = list(proc.w_filt)
    orig_al = list(proc.alpha_filt)
    orig_ok = list(proc.imu_ok)
    orig_pos = list(proc.tracker_pos_opt)
    orig_is_imu = proc.slot_is_imu.copy()
    orig_has_acc = proc.slot_has_accel.copy()
    orig_raw_idx = proc.raw_idx_for_slot.copy()
    orig_arms_modes = proc.arms_reset_modes.copy()
    orig_prior_o24 = proc.prior_polarity_o24_idx.copy()
    orig_prior_quar = proc.prior_polarity_quarantined.copy()
    orig_r0 = stand.r_raw0.copy()
    orig_quar = pol.quarantined_for_solver.copy()
    orig_o24 = pol.o24_idx.copy()
    orig_eval_mask = int(pol.evaluated_mask)
    raw_to_canon = np.arange(MAX_BODY_SLOTS, dtype=np.int32)
    new_eval_mask = 0
    new_fault_mask = 0

    for c in proc.active_slots:
        ci = int(c)
        r = int(perm[ci])
        raw_to_canon[r] = ci
        proc.q_filt[ci] = orig_q[r]
        proc.a_filt[ci] = orig_a[r]
        proc.w_filt[ci] = orig_w[r]
        proc.alpha_filt[ci] = orig_al[r]
        proc.imu_ok[ci] = orig_ok[r]
        proc.tracker_pos_opt[ci] = orig_pos[r]
        proc.slot_is_imu[ci] = orig_is_imu[r]
        proc.slot_has_accel[ci] = orig_has_acc[r]
        proc.raw_idx_for_slot[ci] = orig_raw_idx[r]
        proc.arms_reset_modes[ci] = orig_arms_modes[r]
        proc.prior_polarity_o24_idx[ci] = orig_prior_o24[r]
        proc.prior_polarity_quarantined[ci] = orig_prior_quar[r]
        stand.r_raw0[ci] = orig_r0[r]
        pol.quarantined_for_solver[ci] = orig_quar[r]
        pol.o24_idx[ci] = orig_o24[r]
        if (orig_eval_mask & (1 << r)) != 0:
            new_eval_mask |= 1 << ci
        if int(pol.o24_idx[ci]) != O24_IDX_IDENTITY or bool(pol.quarantined_for_solver[ci]):
            new_fault_mask |= 1 << ci
    pol.evaluated_mask = new_eval_mask
    pol.fault_detected_mask = new_fault_mask

    if pol.faults:
        pol.faults = [
            AccelPolarityFault(
                slot=int(raw_to_canon[f.slot]) if 0 <= f.slot < MAX_BODY_SLOTS else f.slot,
                o24_index=f.o24_index,
                label=f.label,
                votes=f.votes,
                r2=f.r2,
                vert_corr=f.vert_corr,
            )
            for f in pol.faults
        ]


# ---------------------------------------------------------------------------
# Stage 2: Independent Per-Chain Pose-Space FPS Coresets (UCS:3933-5018)
# ---------------------------------------------------------------------------


def fps_white_balls(
    z: np.ndarray,
    valid_w: np.ndarray,
    h: float,
    max_balls: int,
    uniform_sampling: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    z_c = np.ascontiguousarray(z, dtype=np.float64)
    n = z_c.shape[0]
    d = z_c.shape[1] if z_c.ndim >= 2 else 1
    return fps_white_balls_kernel(
        z_c.ravel(),
        int(n),
        int(d),
        np.ascontiguousarray(valid_w, dtype=np.float64),
        float(h),
        int(max_balls),
        bool(uniform_sampling),
    )


def _compute_planted_side(
    q_sh: np.ndarray,
    r0_sh: np.ndarray,
    w_sh: np.ndarray,
    a_sh: np.ndarray | None,
    sh_ok: np.ndarray | None,
    q_th: np.ndarray | None,
    r0_th: np.ndarray | None,
    th_ok: np.ndarray | None,
    ch_ok: np.ndarray | None,
    hp_ok: np.ndarray | None,
    hmd_ok: np.ndarray,
    hmd_vel: np.ndarray,
    sm_win: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = hmd_ok.size
    sh_i = np.ones(n, dtype=np.bool_) if sh_ok is None else sh_ok
    a_buf = np.zeros(n, dtype=np.float64)
    if a_sh is not None:
        a_norm = np.sqrt(a_sh[:, 0] ** 2 + a_sh[:, 1] ** 2 + a_sh[:, 2] ** 2)
        a_buf[sh_i] = a_norm[sh_i]
    w_norm = np.sqrt(w_sh[:, 0] ** 2 + w_sh[:, 1] ** 2 + w_sh[:, 2] ** 2)
    w_buf = np.where(sh_i, w_norm, 0.0)
    wy_buf = np.where(sh_i, np.abs(w_sh[:, 1]), 0.0)

    a_sm = np.empty(n, dtype=np.float64)
    w_sm = np.empty(n, dtype=np.float64)
    wy_sm = np.empty(n, dtype=np.float64)
    rolling_mean_same(a_buf, sm_win, a_sm)
    rolling_mean_same(w_buf, sm_win, w_sm)
    rolling_mean_same(wy_buf, sm_win, wy_sm)

    leg_ok = sh_i.copy()
    if th_ok is not None:
        leg_ok &= th_ok
    if ch_ok is not None:
        leg_ok &= ch_ok
    if hp_ok is not None:
        leg_ok &= hp_ok

    r_sh = quats_to_mats(q_sh)
    r0s = r0_sh.reshape(3, 3)
    r_sh_y = np.clip(r_sh[:, 1, 0] * r0s[1, 0] + r_sh[:, 1, 1] * r0s[1, 1] + r_sh[:, 1, 2] * r0s[1, 2], -1.0, 1.0)
    if q_th is not None and r0_th is not None:
        r_th = quats_to_mats(q_th)
        r0t = r0_th.reshape(3, 3)
        r_th_y = np.clip(r_th[:, 1, 0] * r0t[1, 0] + r_th[:, 1, 1] * r0t[1, 1] + r_th[:, 1, 2] * r0t[1, 2], -1.0, 1.0)
    else:
        r_th_y = np.ones(n, dtype=np.float64)

    w_up = _sigmoid_batch((r_sh_y - 0.52) / 0.08)
    w_th_not_inv = _sigmoid_batch((r_th_y + 0.15) / 0.15)
    ex_w_pl = np.maximum(0.0, w_sm - 0.85)
    sp = np.where(
        hmd_ok & leg_ok,
        np.exp(-0.5 * (a_sm / 1.15) ** 2) * np.exp(-0.5 * (ex_w_pl / 1.45) ** 2) * w_up * w_th_not_inv,
        0.0,
    )

    ex_a = _softplus_batch(a_sm - 0.80, 7.0)
    ex_w = _softplus_batch(w_sm - 0.95, 6.0)
    ex_wy = _softplus_batch(wy_sm - 0.55, 7.0)
    ex_up = _softplus_batch(0.68 - r_sh_y, 12.0)
    mr = (ex_a / 0.80) ** 2 + (ex_w / 1.05) ** 2 + (ex_wy / 0.70) ** 2 + (ex_up / 0.20) ** 2

    vx = np.where(hmd_ok, np.hypot(hmd_vel[:, 0], hmd_vel[:, 2]), 0.0)
    v_walk = (vx * vx) / (vx * vx + 0.20 * 0.20)
    r_rock_sq = (0.050 * 0.050) * v_walk
    rock = np.where(sh_i, r_rock_sq * w_buf + (0.040 * 0.040) * wy_buf, 0.0)
    return sp, mr, rock, leg_ok


def compute_planted_and_rocker_rates(
    proc: PreprocessedCapture,
    stand: Stage1AnchorResult,
    active_set: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute shin-driven s_plant, shuffle mobility rate, single-support rocker rate, and leg_imu_ok (UCS:4187-4297)."""
    n = proc.n
    sm_win = max(3, _round_to_int(0.18 * proc.fs))
    s_plant_l = np.zeros(n, dtype=np.float64)
    s_plant_r = np.zeros(n, dtype=np.float64)
    m_foot_rate_l = np.zeros(n, dtype=np.float64)
    m_foot_rate_r = np.zeros(n, dtype=np.float64)
    rock_rate_l = np.zeros(n, dtype=np.float64)
    rock_rate_r = np.zeros(n, dtype=np.float64)
    leg_imu_ok_l = np.ones(n, dtype=np.bool_)
    leg_imu_ok_r = np.ones(n, dtype=np.bool_)

    ch_ok = proc.imu_ok[SLOT_CHEST] if SLOT_CHEST in active_set else None
    hp_ok = proc.imu_ok[SLOT_HIP] if SLOT_HIP in active_set else None
    sh_slots = (SLOT_L_SH, SLOT_R_SH)
    th_slots = (SLOT_L_TH, SLOT_R_TH)
    for s_idx in range(2):
        sh_k = sh_slots[s_idx]
        th_k = th_slots[s_idx]
        if sh_k not in active_set:
            continue
        q_sh = proc.q_filt[sh_k]
        w_sh = proc.w_filt[sh_k]
        assert q_sh is not None and w_sh is not None
        has_th = th_k in active_set
        sp, mr, rock, leg_ok = _compute_planted_side(
            q_sh,
            stand.r_raw0[sh_k],
            w_sh,
            proc.a_filt[sh_k],
            proc.imu_ok[sh_k],
            proc.q_filt[th_k] if has_th else None,
            stand.r_raw0[th_k] if has_th else None,
            proc.imu_ok[th_k] if has_th else None,
            ch_ok,
            hp_ok,
            proc.hmd_ok,
            proc.hmd_vel,
            sm_win,
        )
        if s_idx == 0:
            s_plant_l, m_foot_rate_l, rock_rate_l, leg_imu_ok_l = sp, mr, rock, leg_ok
        else:
            s_plant_r, m_foot_rate_r, rock_rate_r, leg_imu_ok_r = sp, mr, rock, leg_ok

    if SLOT_L_SH in active_set and SLOT_R_SH in active_set:
        rock_rate_l *= _sigmoid_batch((0.55 - s_plant_r) / 0.06)
        rock_rate_r *= _sigmoid_batch((0.55 - s_plant_l) / 0.06)
    return (
        s_plant_l,
        s_plant_r,
        m_foot_rate_l,
        m_foot_rate_r,
        rock_rate_l,
        rock_rate_r,
        leg_imu_ok_l,
        leg_imu_ok_r,
    )


def build_lower_valid_imu_mask(proc: PreprocessedCapture, active_set: set[int]) -> np.ndarray:
    n = proc.n
    core_ok = np.ones(n, dtype=np.bool_)
    for s in (SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH):
        if s not in active_set:
            continue
        ok_arr = proc.imu_ok[s]
        if ok_arr is not None:
            core_ok &= ok_arr
    has_foot_mask = any((s in active_set and proc.imu_ok[s] is not None) for s in (SLOT_L_FOOT, SLOT_R_FOOT))
    if not has_foot_mask:
        return core_ok
    all_ok = core_ok.copy()
    for s in (SLOT_L_FOOT, SLOT_R_FOOT):
        if s not in active_set:
            continue
        ok_arr = proc.imu_ok[s]
        if ok_arr is not None:
            all_ok &= ok_arr
    return all_ok if int(np.count_nonzero(all_ok)) >= 10 else core_ok


def _head_still_and_z(
    hmd_quat: np.ndarray,
    hmd_ok: np.ndarray,
    r_hmd0: np.ndarray,
    w_ch: np.ndarray | None,
    w_hp: np.ndarray | None,
    a_ch: np.ndarray | None,
    ch_ok: np.ndarray | None,
    hp_ok: np.ndarray | None,
    min_head_gap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n = hmd_ok.size
    ok = hmd_ok.copy()
    if ch_ok is not None:
        ok &= ch_ok
    if hp_ok is not None:
        ok &= hp_ok
    wc = np.sqrt(w_ch[:, 0] ** 2 + w_ch[:, 1] ** 2 + w_ch[:, 2] ** 2) if w_ch is not None else np.zeros(n, dtype=np.float64)
    wh = np.sqrt(w_hp[:, 0] ** 2 + w_hp[:, 1] ** 2 + w_hp[:, 2] ** 2) if w_hp is not None else np.zeros(n, dtype=np.float64)
    ac = np.sqrt(a_ch[:, 0] ** 2 + a_ch[:, 1] ** 2 + a_ch[:, 2] ** 2) if a_ch is not None else np.zeros(n, dtype=np.float64)
    s_body_still = np.where(
        ok,
        np.exp(-0.5 * (wc / 0.30) ** 2) * np.exp(-0.5 * (wh / 0.30) ** 2) * np.exp(-0.5 * (ac / 0.60) ** 2),
        0.0,
    )

    is_gap = s_body_still < 0.25
    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1 : n + 1] = is_gap
    padded[n + 1] = False
    starts = np.flatnonzero((~padded[:-1]) & padded[1:])
    ends = np.flatnonzero(padded[:-1] & (~padded[1:]))
    long_ends = ends[((ends - starts) >= min_head_gap) & (ends < n)]
    inc = np.zeros(n, dtype=np.int32)
    if long_ends.size:
        inc[long_ends] = 1
    head_ep_all = np.cumsum(inc, dtype=np.int32)

    rt_hmd = _mm_tb_batch(quats_to_mats(hmd_quat), r_hmd0.reshape(1, 3, 3))
    z_head = so3_log_batch(rt_hmd)
    ang = np.sqrt(z_head[:, 0] ** 2 + z_head[:, 1] ** 2 + z_head[:, 2] ** 2)
    head_turn_frames = int(np.count_nonzero((s_body_still > 0.35) & (ang > 0.20)))
    return s_body_still, head_ep_all, z_head, head_turn_frames


def _compute_slot_diag(
    qf: np.ndarray,
    r0: np.ndarray,
    k_ok: np.ndarray | None,
    is_upright_walk: np.ndarray,
) -> tuple[float, float, bool]:
    n = qf.shape[0]
    ok = np.ones(n, dtype=np.bool_) if k_ok is None else k_ok
    rt = _mm_tb_batch(quats_to_mats(qf), r0.reshape(1, 3, 3))
    uy = np.clip(rt[:, 1, 1], -1.0, 1.0)
    tilt = np.where(ok, np.arccos(uy) * RAD_TO_DEG, -1.0)
    gx = np.where(ok, rt[:, 1, 0], 0.0)
    gz = np.where(ok, rt[:, 1, 2], 0.0)

    pk = float(np.max(tilt[ok])) if np.any(ok) else 0.0
    sxx_all = _seq_sum_1d(gx[ok] * gx[ok])
    sxz_all = _seq_sum_1d(gx[ok] * gz[ok])
    szz_all = _seq_sum_1d(gz[ok] * gz[ok])

    act = ok & (tilt >= 3.0)
    n_act = int(np.count_nonzero(act))
    sxx_act = _seq_sum_1d(gx[act] * gx[act])
    sxz_act = _seq_sum_1d(gx[act] * gz[act])
    szz_act = _seq_sum_1d(gz[act] * gz[act])

    in_bout = ok & (~is_upright_walk) & (tilt >= 5.0)
    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1 : n + 1] = in_bout
    padded[n + 1] = False
    b_starts = np.flatnonzero((~padded[:-1]) & padded[1:])
    b_ends = np.flatnonzero(padded[:-1] & (~padded[1:]))

    best_bout_plan = 0.0
    for s_i, e_i in zip(b_starts, b_ends):
        if (e_i - s_i) >= 5 and float(np.max(tilt[s_i:e_i])) >= 15.0:
            bgx = gx[s_i:e_i]
            bgz = gz[s_i:e_i]
            _, _, l1, l0 = svd_2x2_scatter(_seq_sum_1d(bgx * bgx), _seq_sum_1d(bgx * bgz), _seq_sum_1d(bgz * bgz))
            if l1 > 1e-12:
                sl0 = math.sqrt(l0)
                bp = math.sqrt(l1) / (sl0 if sl0 > 1e-6 else 1e-6)
                if bp > best_bout_plan:
                    best_bout_plan = bp

    if best_bout_plan > 0.0:
        plan = best_bout_plan
    else:
        if n_act >= 5:
            _, _, l1, l0 = svd_2x2_scatter(sxx_act, sxz_act, szz_act)
        else:
            _, _, l1, l0 = svd_2x2_scatter(sxx_all, sxz_all, szz_all)
        if l1 > 1e-12:
            sl0 = math.sqrt(l0)
            plan = math.sqrt(l1) / (sl0 if sl0 > 1e-6 else 1e-6)
        else:
            plan = 0.0

    cancelled = False
    if pk >= 10.0 and n_act >= 5:
        deep = tilt >= (0.70 * pk)
        n_d = int(np.count_nonzero(deep))
        if n_d > 0:
            sx_d = _seq_sum_1d(gx[deep])
            sz_d = _seq_sum_1d(gz[deep])
            sign_norm = math.hypot(sx_d / float(n_d), sz_d / float(n_d))
            v_rms = (sxx_act + szz_act) / float(n_act)
            rms_tilt = math.sqrt(v_rms if v_rms > 0.0 else 0.0)
            thr = max(0.08, 0.25 * rms_tilt)
            if sign_norm < thr:
                cancelled = True
    return pk, plan, cancelled


def build_chain_coresets(
    proc: PreprocessedCapture,
    stand: Stage1AnchorResult,
    uniform_sampling: bool = True,
    pacer: Any = None,
    exclude_mask: np.ndarray | None = None,
) -> Stage2CoresetResult:
    """Stage 2: Independent per-chain pose-space FPS coresets (UCS:4335-5018)."""
    n = proc.n
    active_set = {int(k) for k in proc.active_slots}

    # 1. Head-Neck R1 coreset
    w_ch = proc.w_filt[SLOT_CHEST]
    w_hp = proc.w_filt[SLOT_HIP]
    a_ch = proc.a_filt[SLOT_CHEST]
    min_head_gap = max(1, _round_to_int(0.35 * proc.fs))
    s_body_still, head_ep_all, z_head, head_turn_frames = _head_still_and_z(
        proc.hmd_quat,
        proc.hmd_ok,
        stand.r_hmd0,
        w_ch,
        w_hp,
        a_ch,
        proc.imu_ok[SLOT_CHEST],
        proc.imu_ok[SLOT_HIP],
        min_head_gap,
    )
    head_idx, head_w, _ = fps_white_balls(z_head, s_body_still, h=0.14, max_balls=180, uniform_sampling=uniform_sampling)

    # 2. Shin-driven s_plant, shuffle mobility, rocker rates
    dt_work = 1.0 / max(proc.fs, 1.0)
    (
        s_plant_l,
        s_plant_r,
        m_foot_rate_l,
        m_foot_rate_r,
        rock_rate_l,
        rock_rate_r,
        leg_imu_ok_l,
        leg_imu_ok_r,
    ) = compute_planted_and_rocker_rates(proc, stand, active_set)

    # Per-tracker diagnostics
    th_tilt_avg = np.zeros(n, dtype=np.float64)
    if SLOT_L_TH in active_set or SLOT_R_TH in active_set:
        th_cnt = np.zeros(n, dtype=np.int32)
        for th_k in (SLOT_L_TH, SLOT_R_TH):
            if th_k not in active_set:
                continue
            q_th = proc.q_filt[th_k]
            assert q_th is not None
            th_ok = proc.imu_ok[th_k]
            r_th = quats_to_mats(q_th)
            r0 = stand.r_raw0[th_k].reshape(3, 3)
            uy = np.clip(r_th[:, 1, 0] * r0[1, 0] + r_th[:, 1, 1] * r0[1, 1] + r_th[:, 1, 2] * r0[1, 2], -1.0, 1.0)
            td = np.arccos(uy) * RAD_TO_DEG
            if th_ok is None:
                th_tilt_avg += td
                th_cnt += 1
            else:
                th_tilt_avg[th_ok] += td[th_ok]
                th_cnt[th_ok] += 1
        nz = th_cnt > 0
        th_tilt_avg[nz] /= th_cnt[nz]

    vxz_all = np.hypot(proc.hmd_vel[:, 0], proc.hmd_vel[:, 2])
    is_upright_walk = (
        proc.hmd_ok & (vxz_all > 0.35) & (proc.hmd_pos[:, 1] >= stand.y_high_p95 - 0.24) & (th_tilt_avg < 25.0)
    )

    peak_tilt_deg = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    planarity = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    tilt_sign_cancelled = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    for k in proc.active_slots:
        k_i = int(k)
        qf = proc.q_filt[k_i]
        assert qf is not None
        pk, plan, canc = _compute_slot_diag(qf, stand.r_raw0[k_i], proc.imu_ok[k_i], is_upright_walk)
        peak_tilt_deg[k_i] = pk
        planarity[k_i] = plan
        tilt_sign_cancelled[k_i] = canc

    walk_fwd_samples = int(np.count_nonzero(proc.hmd_ok & (vxz_all > 0.20)))
    squat_bend_frames = int(
        np.count_nonzero(proc.hmd_ok & ((stand.y_high_p95 - proc.hmd_pos[:, 1]) > 0.08) & (np.maximum(s_plant_l, s_plant_r) > 0.3))
    )

    # Lower-body pose feature for FPS
    lower_feature_slots = [
        s for s in (SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH) if s in active_set
    ]
    has_ch = SLOT_CHEST in active_set
    d_low = len(lower_feature_slots) + 1 + (2 if has_ch else 0)
    inv_scale_low = 1.0 / math.sqrt(float(len(lower_feature_slots) + 1))
    z_lower = np.empty((n, d_low), dtype=np.float64)
    r_ch_mats: np.ndarray | None = None
    for si, k_s in enumerate(lower_feature_slots):
        qf = proc.q_filt[k_s]
        assert qf is not None
        r_m = quats_to_mats(qf)
        if k_s == SLOT_CHEST:
            r_ch_mats = r_m
        r0 = stand.r_raw0[k_s].reshape(3, 3)
        rt11 = np.clip(r_m[:, 1, 0] * r0[1, 0] + r_m[:, 1, 1] * r0[1, 1] + r_m[:, 1, 2] * r0[1, 2], -1.0, 1.0)
        z_lower[:, si] = np.arccos(rt11) * inv_scale_low
    base_col = len(lower_feature_slots)
    z_lower[:, base_col] = ((stand.y_high_p95 - proc.hmd_pos[:, 1]) / 0.35) * inv_scale_low
    if has_ch:
        assert r_ch_mats is not None
        r0c = stand.r_raw0[SLOT_CHEST].reshape(3, 3)
        rt01 = r_ch_mats[:, 0, 0] * r0c[1, 0] + r_ch_mats[:, 0, 1] * r0c[1, 1] + r_ch_mats[:, 0, 2] * r0c[1, 2]
        rt21 = r_ch_mats[:, 2, 0] * r0c[1, 0] + r_ch_mats[:, 2, 1] * r0c[1, 1] + r_ch_mats[:, 2, 2] * r0c[1, 2]
        z_lower[:, base_col + 1] = 0.15 * rt01 * inv_scale_low
        z_lower[:, base_col + 2] = 0.15 * rt21 * inv_scale_low

    lower_imu_ok = build_lower_valid_imu_mask(proc, active_set)
    has_any_shin = (SLOT_L_SH in active_set) or (SLOT_R_SH in active_set)
    bad_low = (~proc.hmd_ok) | (~lower_imu_ok)
    if exclude_mask is not None:
        bad_low |= exclude_mask
    s_plant_l[bad_low] = 0.0
    s_plant_r[bad_low] = 0.0
    s_lower_valid = np.where(bad_low, 0.0, np.maximum(s_plant_l, s_plant_r) if has_any_shin else 1.0)

    lower_idx, lower_w, _ = fps_white_balls(
        z_lower, s_lower_valid, h=0.055, max_balls=220, uniform_sampling=uniform_sampling
    )
    if not np.any(lower_idx == stand.i0):
        ins = int(np.searchsorted(lower_idx, stand.i0))
        lower_idx = np.insert(lower_idx, ins, np.int32(stand.i0))
        lower_w = np.insert(lower_w, ins, 1.0)
    m_lower = int(lower_idx.size)

    foot_q_l = np.full(max(0, m_lower - 1), 1e-4, dtype=np.float64)
    foot_q_r = np.full(max(0, m_lower - 1), 1e-4, dtype=np.float64)
    if m_lower > 1:
        csum_l = np.empty(n + 1, dtype=np.float64)
        csum_r = np.empty(n + 1, dtype=np.float64)
        csum_rl = np.empty(n + 1, dtype=np.float64)
        csum_rr = np.empty(n + 1, dtype=np.float64)
        csum_bl = np.empty(n + 1, dtype=np.int32)
        csum_br = np.empty(n + 1, dtype=np.int32)
        csum_l[0] = csum_r[0] = csum_rl[0] = csum_rr[0] = 0.0
        csum_bl[0] = csum_br[0] = 0
        np.cumsum(m_foot_rate_l * dt_work, out=csum_l[1:])
        np.cumsum(m_foot_rate_r * dt_work, out=csum_r[1:])
        np.cumsum(rock_rate_l * dt_work, out=csum_rl[1:])
        np.cumsum(rock_rate_r * dt_work, out=csum_rr[1:])
        np.cumsum((~(proc.hmd_ok & leg_imu_ok_l)).astype(np.int32), out=csum_bl[1:])
        np.cumsum((~(proc.hmd_ok & leg_imu_ok_r)).astype(np.int32), out=csum_br[1:])

        i_a = lower_idx[:-1]
        i_b = lower_idx[1:]
        dt_l = np.maximum(proc.t_sec[i_b] - proc.t_sec[i_a], dt_work)
        s_l = np.maximum(0.0, csum_l[i_b] - csum_l[i_a])
        s_r = np.maximum(0.0, csum_r[i_b] - csum_r[i_a])
        rk_l = np.maximum(0.0, csum_rl[i_b] - csum_rl[i_a])
        rk_r = np.maximum(0.0, csum_rr[i_b] - csum_rr[i_a])
        gap_l = np.where(csum_bl[i_b] > csum_bl[i_a], 4.0, 0.0)
        gap_r = np.where(csum_br[i_b] > csum_br[i_a], 4.0, 0.0)
        foot_q_l = np.ascontiguousarray((0.0025 * 0.0025) * dt_l + (0.30 * 0.30) * s_l + rk_l + gap_l, dtype=np.float64)
        foot_q_r = np.ascontiguousarray((0.0025 * 0.0025) * dt_l + (0.30 * 0.30) * s_r + rk_r + gap_r, dtype=np.float64)

    lower_t = np.ascontiguousarray(proc.t_sec[lower_idx], dtype=np.float64)
    lower_sp_l = np.ascontiguousarray(s_plant_l[lower_idx], dtype=np.float64)
    lower_sp_r = np.ascontiguousarray(s_plant_r[lower_idx], dtype=np.float64)
    p_hmd_lower = np.ascontiguousarray(proc.hmd_pos[lower_idx], dtype=np.float64)
    r_hmd_lower = np.ascontiguousarray(quats_to_mats(proc.hmd_quat[lower_idx]).reshape(m_lower, 9), dtype=np.float64)
    v_hmd_lower_xz = np.ascontiguousarray(vxz_all[lower_idx], dtype=np.float64)
    v_hmd_lower_y = np.ascontiguousarray(np.abs(proc.hmd_vel[lower_idx, 1]), dtype=np.float64)

    has_rt_lower = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    rt_lower = np.zeros((MAX_BODY_SLOTS, m_lower, 9), dtype=np.float64)
    has_w_lower = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    w_lower = np.zeros((MAX_BODY_SLOTS, m_lower, 3), dtype=np.float64)
    has_opt_pos_lower = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    opt_pos_lower = np.zeros((MAX_BODY_SLOTS, m_lower, 3), dtype=np.float64)
    for k in proc.active_slots:
        k_i = int(k)
        qf = proc.q_filt[k_i]
        wf = proc.w_filt[k_i]
        assert qf is not None and wf is not None
        rt_lower[k_i] = _mm_tb_batch(quats_to_mats(qf[lower_idx]), stand.r_raw0[k_i].reshape(1, 3, 3)).reshape(m_lower, 9)
        has_rt_lower[k_i] = True
        w_lower[k_i] = wf[lower_idx]
        has_w_lower[k_i] = True
        op = proc.tracker_pos_opt[k_i]
        if op is not None:
            opt_pos_lower[k_i] = op[lower_idx]
            has_opt_pos_lower[k_i] = True

    # Head chain arrays
    m_head = int(head_idx.size)
    head_ep = np.ascontiguousarray(head_ep_all[head_idx], dtype=np.int32)
    p_hmd_head = np.ascontiguousarray(proc.hmd_pos[head_idx], dtype=np.float64)
    r_hmd_head = np.ascontiguousarray(quats_to_mats(proc.hmd_quat[head_idx]).reshape(m_head, 9), dtype=np.float64)
    head_t = np.ascontiguousarray(proc.t_sec[head_idx], dtype=np.float64)
    has_rt_head = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    rt_head = np.zeros((MAX_BODY_SLOTS, m_head, 9), dtype=np.float64)
    if m_head > 0:
        for k in (SLOT_HIP, SLOT_WAIST, SLOT_CHEST):
            if k in active_set and proc.q_filt[k] is not None:
                rt_head[k] = _mm_tb_batch(
                    quats_to_mats(proc.q_filt[k][head_idx]), stand.r_raw0[k].reshape(1, 3, 3)
                ).reshape(m_head, 9)
                has_rt_head[k] = True

    # 3. Independent arm coresets
    arms: list[ArmCoresetData] = []
    total_arm_frames = 0
    ua_slots = (SLOT_L_UA, SLOT_R_UA)
    ch_ok_a = proc.imu_ok[SLOT_CHEST]
    inv_s2 = 1.0 / math.sqrt(2.0)
    for side_idx in range(2):
        ua_k = ua_slots[side_idx]
        if (ua_k not in active_set) or (SLOT_CHEST not in active_set):
            continue
        cp = proc.ctrl_pos[side_idx]
        if cp is None:
            continue
        ua_ok_a = proc.imu_ok[ua_k]
        cv_mask = proc.ctrl_valid[side_idx] & proc.hmd_ok
        if ch_ok_a is not None:
            cv_mask = cv_mask & ch_ok_a
        if ua_ok_a is not None:
            cv_mask = cv_mask & ua_ok_a
        cv_cnt = int(np.count_nonzero(cv_mask))
        if cv_cnt < 25:
            continue
        total_arm_frames += cv_cnt
        cv = cv_mask.astype(np.float64)
        q_ch_a = proc.q_filt[SLOT_CHEST]
        q_ua_a = proc.q_filt[ua_k]
        assert q_ch_a is not None and q_ua_a is not None and r_ch_mats is not None
        r0c = stand.r_raw0[SLOT_CHEST].reshape(3, 3)
        r0u = stand.r_raw0[ua_k].reshape(3, 3)
        r_ua_m = quats_to_mats(q_ua_a)
        rt_ch11 = np.clip(r_ch_mats[:, 1, 0] * r0c[1, 0] + r_ch_mats[:, 1, 1] * r0c[1, 1] + r_ch_mats[:, 1, 2] * r0c[1, 2], -1.0, 1.0)
        rt_ua11 = np.clip(r_ua_m[:, 1, 0] * r0u[1, 0] + r_ua_m[:, 1, 1] * r0u[1, 1] + r_ua_m[:, 1, 2] * r0u[1, 2], -1.0, 1.0)
        d_arm = (cp - proc.hmd_pos) / 0.45
        z_arm = np.empty((n, 6), dtype=np.float64)
        z_arm[:, 0] = np.arccos(rt_ua11) * inv_s2
        z_arm[:, 1] = np.arccos(rt_ch11) * inv_s2
        z_arm[:, 2] = np.sqrt(d_arm[:, 0] ** 2 + d_arm[:, 1] ** 2 + d_arm[:, 2] ** 2) * inv_s2
        z_arm[:, 3] = d_arm[:, 0] * inv_s2
        z_arm[:, 4] = d_arm[:, 1] * inv_s2
        z_arm[:, 5] = d_arm[:, 2] * inv_s2

        a_idx, a_w, _ = fps_white_balls(z_arm, cv, h=0.14, max_balls=160, uniform_sampling=uniform_sampling)
        if int(a_idx.size) >= 160:
            stand_h = max(1.10, float(stand.y_stand_hmd))
            dx_sh = cp[:, 0] - proc.hmd_pos[:, 0]
            dy_sh = cp[:, 1] - (proc.hmd_pos[:, 1] - 0.14 * stand_h)
            dz_sh = cp[:, 2] - proc.hmd_pos[:, 2]
            d_rel = np.sqrt(dx_sh * dx_sh + dy_sh * dy_sh + dz_sh * dz_sh) / stand_h
            bent_mask = cv_mask & (d_rel < 0.38)
            n_bent_sel = int(np.count_nonzero(bent_mask[a_idx]))
            n_bent_all = int(np.count_nonzero(bent_mask))
            rest_mask = cv_mask & (~bent_mask)
            n_rest_all = int(np.count_nonzero(rest_mask))
            if n_bent_sel < 32 and n_bent_all > 0 and n_rest_all > 0:
                idx_b, w_b, _ = fps_white_balls(
                    z_arm, bent_mask.astype(np.float64), h=0.14, max_balls=40, uniform_sampling=uniform_sampling
                )
                rem_balls = max(1, 160 - int(idx_b.size))
                idx_r, w_r, _ = fps_white_balls(
                    z_arm, rest_mask.astype(np.float64), h=0.14, max_balls=rem_balls, uniform_sampling=uniform_sampling
                )
                idx_all = np.concatenate((idx_b, idx_r))
                w_all = np.concatenate((w_b, w_r))
                order = np.argsort(idx_all, kind="mergesort")
                a_idx = np.ascontiguousarray(idx_all[order], dtype=np.int32)
                a_w = np.ascontiguousarray(w_all[order], dtype=np.float64)
        ma = int(a_idx.size)
        t_arm = np.ascontiguousarray(proc.t_sec[a_idx], dtype=np.float64)
        p_hmd_a = np.ascontiguousarray(proc.hmd_pos[a_idx], dtype=np.float64)
        r_hmd_a = np.ascontiguousarray(quats_to_mats(proc.hmd_quat[a_idx]).reshape(ma, 9), dtype=np.float64)
        p_hand_a = np.ascontiguousarray(cp[a_idx], dtype=np.float64)
        rt_ch_a = np.ascontiguousarray(_mm_tb_batch(r_ch_mats[a_idx], r0c[None, :, :]).reshape(ma, 9), dtype=np.float64)
        rt_ua_a = np.ascontiguousarray(_mm_tb_batch(r_ua_m[a_idx], r0u[None, :, :]).reshape(ma, 9), dtype=np.float64)
        has_rt_hip_a = bool(SLOT_HIP in active_set and proc.q_filt[SLOT_HIP] is not None)
        rt_hip_a = (
            np.ascontiguousarray(
                _mm_tb_batch(quats_to_mats(proc.q_filt[SLOT_HIP][a_idx]), stand.r_raw0[SLOT_HIP].reshape(1, 3, 3)).reshape(ma, 9),
                dtype=np.float64,
            )
            if has_rt_hip_a
            else None
        )
        has_rt_wa_a = bool(SLOT_WAIST in active_set and proc.q_filt[SLOT_WAIST] is not None)
        rt_wa_a = (
            np.ascontiguousarray(
                _mm_tb_batch(quats_to_mats(proc.q_filt[SLOT_WAIST][a_idx]), stand.r_raw0[SLOT_WAIST].reshape(1, 3, 3)).reshape(ma, 9),
                dtype=np.float64,
            )
            if has_rt_wa_a
            else None
        )

        rot_usable = bool(proc.has_hand_rot_input and proc.ctrl_rot_usable[side_idx] and proc.ctrl_rot[side_idx] is not None)
        r_hand_a: np.ndarray | None = None
        nr_a: np.ndarray | None = None
        if rot_usable:
            c_rot = proc.ctrl_rot[side_idx]
            assert c_rot is not None
            r_hand_a = np.ascontiguousarray(quats_to_mats(c_rot[a_idx]).reshape(ma, 9), dtype=np.float64)
            c_nr = proc.ctrl_need_reset[side_idx]
            if c_nr is not None:
                nr_a = np.ones(ma, dtype=np.bool_)
                in_b = a_idx < c_nr.size
                nr_a[in_b] = c_nr[a_idx[in_b]]
            else:
                nr_a = np.ones(ma, dtype=np.bool_)

        arms.append(
            ArmCoresetData(
                side=side_idx,
                sign=-1.0 if side_idx == 0 else 1.0,
                slot=ua_k,
                m=ma,
                t_sec=t_arm,
                w=a_w,
                p_hmd=p_hmd_a,
                r_hmd=r_hmd_a,
                p_hand=p_hand_a,
                rt_ch=rt_ch_a,
                rt_ua=rt_ua_a,
                r_hand=r_hand_a,
                need_reset=nr_a,
                hand_rot_usable=rot_usable,
                uses_wrist_pos=False,
                arm_idx=np.ascontiguousarray(a_idx, dtype=np.int32),
                has_rt_hip=has_rt_hip_a,
                rt_hip=rt_hip_a,
                has_rt_wa=has_rt_wa_a,
                rt_wa=rt_wa_a,
                damper_gain=np.ones(ma, dtype=np.float64),
            )
        )

    # 4. zpSVF4 excited motion coreset
    accel_slots = [int(k) for k in proc.active_slots if proc.slot_has_accel[int(k)] and proc.a_filt[int(k)] is not None]
    n_act_svf = int(proc.active_slots.size)
    min_half_ok = max(1, (n_act_svf + 1) // 2)
    ok_cnt = np.zeros(n, dtype=np.int32)
    for k in proc.active_slots:
        ok_arr = proc.imu_ok[int(k)]
        ok_cnt += 1 if ok_arr is None else ok_arr.astype(np.int32)
    all_imu_ok_frame = ok_cnt == n_act_svf
    half_imu_ok_frame = ok_cnt >= min_half_ok
    imu_exc_ok = all_imu_ok_frame if int(np.count_nonzero(all_imu_ok_frame)) >= 20 else half_imu_ok_frame

    if accel_slots:
        a_stack_svf = np.stack([proc.a_filt[k] for k in accel_slots], axis=0)
        an_svf = np.sqrt(a_stack_svf[..., 0] ** 2 + a_stack_svf[..., 1] ** 2 + a_stack_svf[..., 2] ** 2)
        exc_a = _percentile_sorted_axis0(an_svf, 75.0)
    else:
        exc_a = np.sqrt(proc.hmd_acc[:, 0] ** 2 + proc.hmd_acc[:, 1] ** 2 + proc.hmd_acc[:, 2] ** 2)
    w_stack_svf = np.stack([proc.w_filt[int(k)] for k in proc.active_slots], axis=0)
    wn_svf = np.sqrt(w_stack_svf[..., 0] ** 2 + w_stack_svf[..., 1] ** 2 + w_stack_svf[..., 2] ** 2)
    exc_w = _percentile_sorted_axis0(wn_svf, 75.0)

    exc_ok = proc.hmd_ok & imu_exc_ok
    if exclude_mask is not None:
        exc_ok = exc_ok & (~exclude_mask)
    s_exc = np.where(
        exc_ok,
        ((exc_a * exc_a) / (exc_a * exc_a + 0.35 * 0.35)) * 0.7
        + ((exc_w * exc_w) / (exc_w * exc_w + 0.80 * 0.80)) * 0.3,
        0.0,
    )

    inv_s3 = 1.0 / math.sqrt(3.0)
    z_svf = np.zeros((n, 7), dtype=np.float64)
    ahn = np.sqrt(proc.hmd_acc[:, 0] ** 2 + proc.hmd_acc[:, 1] ** 2 + proc.hmd_acc[:, 2] ** 2) + 0.3
    z_svf[:, 0:3] = (proc.hmd_acc / ahn[:, None]) * inv_s3
    if w_ch is not None:
        wcn = np.sqrt(w_ch[:, 0] ** 2 + w_ch[:, 1] ** 2 + w_ch[:, 2] ** 2) + 0.3
        z_svf[:, 3:6] = (w_ch / wcn[:, None]) * inv_s3
    z_svf[:, 6] = np.tanh(exc_a / 2.0) * inv_s3

    svf_idx, svf_w, _ = fps_white_balls(z_svf, s_exc, h=0.22, max_balls=180, uniform_sampling=uniform_sampling)
    m_svf = int(svf_idx.size)
    svf_t = np.ascontiguousarray(proc.t_sec[svf_idx], dtype=np.float64)
    svf_is_walk = np.ascontiguousarray(
        proc.hmd_ok[svf_idx] & (vxz_all[svf_idx] > 0.20) & (th_tilt_avg[svf_idx] < 35.0), dtype=np.bool_
    )

    r_hmd_svf = np.empty((m_svf, 9), dtype=np.float64)
    k_hmd_svf = np.empty((m_svf, 9), dtype=np.float64)
    a_hmd_svf = np.empty((m_svf, 3), dtype=np.float64)
    slice_hmd_k_and_a(proc.hmd_quat, proc.hmd_w, proc.hmd_alpha, proc.hmd_acc, svf_idx, r_hmd_svf, k_hmd_svf, a_hmd_svf)

    has_a_svf = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    a_svf = np.zeros((MAX_BODY_SLOTS, m_svf, 3), dtype=np.float64)
    has_kt_svf = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    kt_svf = np.zeros((MAX_BODY_SLOTS, m_svf, 9), dtype=np.float64)
    rt_svf_tmp = np.empty((m_svf, 9), dtype=np.float64)
    for k in proc.active_slots:
        k_i = int(k)
        _maybe_yield(pacer)
        slice_slot_matrices_and_k(proc, k_i, svf_idx, stand.r_raw0[k_i], rt_svf_tmp, kt_svf[k_i], a_svf[k_i])
        has_a_svf[k_i] = True
        has_kt_svf[k_i] = True

    return Stage2CoresetResult(
        m_head=m_head,
        head_w=head_w,
        head_ep=head_ep,
        p_hmd_head=p_hmd_head,
        r_hmd_head=r_hmd_head,
        head_turn_frames=int(head_turn_frames),
        m_lower=m_lower,
        lower_idx=lower_idx,
        lower_t=lower_t,
        lower_w=lower_w,
        lower_sp_l=lower_sp_l,
        lower_sp_r=lower_sp_r,
        foot_q_l=foot_q_l,
        foot_q_r=foot_q_r,
        p_hmd_lower=p_hmd_lower,
        r_hmd_lower=r_hmd_lower,
        v_hmd_lower_xz=v_hmd_lower_xz,
        v_hmd_lower_y=v_hmd_lower_y,
        has_rt_lower=has_rt_lower,
        rt_lower=rt_lower,
        has_w_lower=has_w_lower,
        w_lower=w_lower,
        has_opt_pos_lower=has_opt_pos_lower,
        opt_pos_lower=opt_pos_lower,
        squat_bend_frames=squat_bend_frames,
        arms=arms,
        total_arm_frames=total_arm_frames,
        m_svf=m_svf,
        svf_t=svf_t,
        svf_w=svf_w,
        a_hmd_svf=a_hmd_svf,
        k_hmd_svf=k_hmd_svf,
        has_a_svf=has_a_svf,
        a_svf=a_svf,
        has_kt_svf=has_kt_svf,
        kt_svf=kt_svf,
        svf_is_walk=svf_is_walk,
        peak_tilt_deg=peak_tilt_deg,
        planarity=planarity,
        tilt_sign_cancelled=tilt_sign_cancelled,
        walk_fwd_samples=walk_fwd_samples,
        robust_psi_body0_for_chest=None,
        head_t=head_t,
        has_rt_head=has_rt_head,
        rt_head=rt_head,
    )


# ---------------------------------------------------------------------------
# Stage 1C: Exact Global S^1 Basin Search, Damper Gain & Wrist Selector (UCS:5052-6852)
# ---------------------------------------------------------------------------


def _wrap_deg_batch(deg: np.ndarray) -> np.ndarray:
    return ((deg + 180.0) % 360.0) - 180.0


def _hmd_yaw_batch(r: np.ndarray) -> np.ndarray:
    """Batch ik_math.hmd_yaw_rad_from_mat3 on (n, 3, 3) rotation matrices."""
    fx = -r[:, 0, 2]
    fz = -r[:, 2, 2]
    ux = r[:, 0, 1]
    uz = r[:, 2, 1]
    yf = np.arctan2(-fx, -fz)
    yb = np.where(-r[:, 1, 2] > 0.0, np.arctan2(ux, uz), np.arctan2(-ux, -uz))
    return _wrap_rad_batch(np.where(np.hypot(fx, fz) >= 0.25, yf, yb))


def _eval_hmd_to_slot_acc_s1(
    a_neck_s: np.ndarray,
    a_slot: np.ndarray,
    svf_t: np.ndarray,
    m_s: int,
    use_pre_break: bool,
    first_break: float,
    grid36: np.ndarray,
    out_c_acc: np.ndarray,
) -> tuple[float, float, float, float]:
    if use_pre_break:
        mask = svf_t[:m_s] < first_break
        an = a_neck_s[:m_s][mask]
        asl = a_slot[:m_s][mask]
    else:
        an = a_neck_s[:m_s]
        asl = a_slot[:m_s]
    m_use = an.shape[0]
    if m_use < 6:
        out_c_acc[:36] = 0.0
        return 0.0, 1.0, 0.0, 0.0
    s_hmd2 = _seq_sum_1d(an[:, 0] ** 2 + an[:, 1] ** 2 + an[:, 2] ** 2)
    s_sl2 = _seq_sum_1d(asl[:, 0] ** 2 + asl[:, 1] ** 2 + asl[:, 2] ** 2)
    inv_m = 1.0 / float(m_use)
    avg_pow = 0.5 * (s_hmd2 + s_sl2) * inv_m
    cg = np.cos(grid36)[:, None]
    sg = np.sin(grid36)[:, None]
    dx = (cg * asl[:, 0][None, :] + sg * asl[:, 2][None, :]) - an[:, 0][None, :]
    dy = asl[:, 1][None, :] - an[:, 1][None, :]
    dz = (-sg * asl[:, 0][None, :] + cg * asl[:, 2][None, :]) - an[:, 2][None, :]
    out_c_acc[:36] = _seq_sum_axis(dx * dx + dy * dy + dz * dz, axis=1) * inv_m
    best_g = int(np.argmin(out_c_acc[:36]))
    min_acc = float(out_c_acc[best_g])
    med_acc = float(np.median(out_c_acc[:36])) + 1e-6
    r2 = 0.0 if avg_pow < 0.02 else max(0.0, 1.0 - min_acc / (avg_pow + 0.01))
    return r2, med_acc, float(grid36[best_g]), avg_pow


def _eval_chest_fk_grid36(
    rt_ch: np.ndarray,
    p_neck_l: np.ndarray,
    len_torso: float,
    grid36: np.ndarray,
    fac_any: TridiagVarPro,
) -> np.ndarray:
    m_l = p_neck_l.shape[0]
    cg = np.cos(grid36)[:, None]
    sg = np.sin(grid36)[:, None]
    u0 = rt_ch[:m_l, 1][None, :]
    u2 = rt_ch[:m_l, 7][None, :]
    px_all = np.ascontiguousarray(p_neck_l[:, 0][None, :] - (cg * u0 + sg * u2) * len_torso, dtype=np.float64)
    pz_all = np.ascontiguousarray(p_neck_l[:, 2][None, :] - (-sg * u0 + cg * u2) * len_torso, dtype=np.float64)
    cx = np.empty(m_l, dtype=np.float64)
    cz = np.empty(m_l, dtype=np.float64)
    yx = np.empty(m_l, dtype=np.float64)
    yz = np.empty(m_l, dtype=np.float64)
    c_fk = np.empty(36, dtype=np.float64)
    for g in range(36):
        c_fk[g] = tridiag_varpro_eval_cost_xz(fac_any, px_all[g], pz_all[g], cx, cz, yx, yz)
    return c_fk


def _eval_torso_child_grid36(
    rt_slot: np.ndarray,
    uy_par_w: np.ndarray,
    uy_ch_w: np.ndarray,
    p_neck_l: np.ndarray,
    w_planted_any: np.ndarray,
    use_fk: bool,
    c_ch_len: float,
    c_sl_len: float,
    grid36: np.ndarray,
    fac_any: TridiagVarPro,
) -> tuple[np.ndarray, np.ndarray]:
    m_l = p_neck_l.shape[0]
    inv_ml = 1.0 / float(max(m_l, 1))
    cg = np.cos(grid36)[:, None]
    sg = np.sin(grid36)[:, None]
    u0 = rt_slot[:m_l, 1][None, :]
    u1 = rt_slot[:m_l, 4][None, :]
    u2 = rt_slot[:m_l, 7][None, :]
    wx = cg * u0 + sg * u2
    wy = np.broadcast_to(u1, (36, m_l))
    wz = -sg * u0 + cg * u2
    dots = (wx * uy_par_w[:, 0][None, :] + wy * uy_par_w[:, 1][None, :] + wz * uy_par_w[:, 2][None, :]) * w_planted_any[None, :]
    c_ori = -_seq_sum_axis(dots, axis=1) * inv_ml
    c_fk = np.zeros(36, dtype=np.float64)
    if use_fk:
        px_all = np.ascontiguousarray(p_neck_l[:, 0][None, :] - c_ch_len * uy_ch_w[:, 0][None, :] - c_sl_len * wx, dtype=np.float64)
        pz_all = np.ascontiguousarray(p_neck_l[:, 2][None, :] - c_ch_len * uy_ch_w[:, 2][None, :] - c_sl_len * wz, dtype=np.float64)
        cx = np.empty(m_l, dtype=np.float64)
        cz = np.empty(m_l, dtype=np.float64)
        yx = np.empty(m_l, dtype=np.float64)
        yz = np.empty(m_l, dtype=np.float64)
        for g in range(36):
            c_fk[g] = tridiag_varpro_eval_cost_xz(fac_any, px_all[g], pz_all[g], cx, cz, yx, yz)
    return c_ori, c_fk


def _rot_slot_up(rt_slot: np.ndarray, phi: float, out_u: np.ndarray) -> None:
    cp = math.cos(phi)
    sp = math.sin(phi)
    u0 = rt_slot[:, 1]
    u1 = rt_slot[:, 4]
    u2 = rt_slot[:, 7]
    out_u[:, 0] = cp * u0 + sp * u2
    out_u[:, 1] = u1
    out_u[:, 2] = -sp * u0 + cp * u2


def _leg_24x24_search(
    rt_th: np.ndarray,
    rt_sh: np.ndarray,
    p_hip_x: np.ndarray,
    p_hip_z: np.ndarray,
    l_th_n: float,
    l_ti_n: float,
    grid24: np.ndarray,
    fac_side: TridiagVarPro,
    phi_th_acc: float,
    r2_ht: float,
    psi_ts: float,
    r2_ts: float,
) -> tuple[float, float]:
    m_l = p_hip_x.size
    cg = np.cos(grid24)[:, None]
    sg = np.sin(grid24)[:, None]
    tu0, tu2 = rt_th[:m_l, 1][None, :], rt_th[:m_l, 7][None, :]
    su0, su2 = rt_sh[:m_l, 1][None, :], rt_sh[:m_l, 7][None, :]
    v_th_x = (cg * tu0 + sg * tu2) * (-l_th_n)
    v_th_z = (-sg * tu0 + cg * tu2) * (-l_th_n)
    v_sh_x = (cg * su0 + sg * su2) * (-l_ti_n)
    v_sh_z = (-sg * su0 + cg * su2) * (-l_ti_n)

    cost_fk2d = np.empty((24, 24), dtype=np.float64)
    cx = np.empty(m_l, dtype=np.float64)
    cz = np.empty(m_l, dtype=np.float64)
    yx = np.empty(m_l, dtype=np.float64)
    yz = np.empty(m_l, dtype=np.float64)
    base_x = p_hip_x[None, :] + v_th_x
    base_z = p_hip_z[None, :] + v_th_z
    for g_th in range(24):
        px_g = np.ascontiguousarray(base_x[g_th][None, :] + v_sh_x, dtype=np.float64)
        pz_g = np.ascontiguousarray(base_z[g_th][None, :] + v_sh_z, dtype=np.float64)
        for g_sh in range(24):
            cost_fk2d[g_th, g_sh] = tridiag_varpro_eval_cost_xz(fac_side, px_g[g_sh], pz_g[g_sh], cx, cz, yx, yz)

    min_fk = float(np.min(cost_fk2d))
    med_fk = float(np.median(cost_fk2d))
    denom_fk = (med_fk - min_fk) + 1e-6
    inv_dot_denom = 1.0 / (float(m_l) * l_th_n * l_ti_n + 1e-9)

    dot_mat = _seq_sum_axis(
        v_th_x[:, None, :] * v_sh_x[None, :, :] + v_th_z[:, None, :] * v_sh_z[None, :, :],
        axis=2,
    )
    dot_ts = dot_mat * inv_dot_denom
    c_fk_n = (cost_fk2d - min_fk) / denom_fk
    c_acc_th = 0.5 * (1.0 - np.cos(grid24 - phi_th_acc))[:, None]
    c_acc_ts = 0.5 * (1.0 - np.cos((grid24[None, :] - grid24[:, None]) - psi_ts))
    c_knee = np.where(dot_ts > 0.0, dot_ts * 3.0, 0.0)
    tot = 2.0 * c_fk_n + (1.2 * r2_ht) * c_acc_th + (1.2 * r2_ts) * c_acc_ts + c_knee
    best_flat = int(np.argmin(tot.ravel()))
    return float(grid24[best_flat // 24]), float(grid24[best_flat % 24])


def _foot_36_search(
    w_sh: np.ndarray,
    w_ft: np.ndarray,
    lower_w: np.ndarray,
    phi_sh: float,
    phi_ft_acc: float,
    r2_ft: float,
    grid36: np.ndarray,
) -> float:
    cp_sh = math.cos(phi_sh)
    sp_sh = math.sin(phi_sh)
    shx = cp_sh * w_sh[:, 0] + sp_sh * w_sh[:, 2]
    shz = -sp_sh * w_sh[:, 0] + cp_sh * w_sh[:, 2]
    cg = np.cos(grid36)[:, None]
    sg = np.sin(grid36)[:, None]
    ftx = cg * w_ft[:, 0][None, :] + sg * w_ft[:, 2][None, :]
    ftz = -sg * w_ft[:, 0][None, :] + cg * w_ft[:, 2][None, :]
    c_ang = -_seq_sum_axis((shx[None, :] * ftx + shz[None, :] * ftz) * lower_w[None, :], axis=1)
    min_a = float(np.min(c_ang))
    max_a = float(np.max(c_ang))
    ptp_a = (max_a - min_a) + 1e-6
    tot = ((c_ang - min_a) / ptp_a) + (2.0 * r2_ft) * (0.5 * (1.0 - np.cos(grid36 - phi_ft_acc)))
    return float(grid36[int(np.argmin(tot))])


def _weighted_circ_med(indices: np.ndarray, diff_yaw: np.ndarray, frame_dt: np.ndarray, fallback: float) -> float:
    raw_cnt = int(indices.size)
    if raw_cnt <= 0:
        return fallback
    max_bins = 240
    step = max(1, (raw_cnt + max_bins - 1) // max_bins)
    cap = min(raw_cnt, max_bins + 1)
    angs = np.empty(cap, dtype=np.float64)
    wts = np.empty(cap, dtype=np.float64)
    m = 0
    s = 0
    while s < raw_cnt and m < cap:
        e = min(raw_cnt, s + step)
        wts[m] = _seq_sum_1d(frame_dt[indices[s:e]])
        angs[m] = diff_yaw[indices[(s + e) >> 1]]
        m += 1
        s = e
    a_m = angs[:m]
    w_m = wts[:m]
    costs = _seq_sum_axis(w_m[None, :] * np.abs(_wrap_rad_batch(a_m[None, :] - a_m[:, None])), axis=1)
    return float(wrap_rad(float(a_m[int(np.argmin(costs))])))


def _inlier_dur(indices: np.ndarray, diff_yaw: np.ndarray, frame_dt: np.ndarray, med: float, tol_deg: float) -> float:
    if indices.size == 0:
        return 0.0
    inl = np.abs(_wrap_deg_batch((diff_yaw[indices] - med) * RAD_TO_DEG)) <= tol_deg
    return _seq_sum_1d(frame_dt[indices[inl]])


def _live_standlock_psi_body0(
    t_arr: np.ndarray,
    dt_proc: float,
    hmd_pos: np.ndarray,
    hmd_vel: np.ndarray,
    hmd_quat: np.ndarray,
    hmd_ok: np.ndarray,
    q_torso: np.ndarray,
    ok_torso: np.ndarray,
    r0_torso: np.ndarray,
    phi_torso: np.ndarray,
    q_lth: np.ndarray | None,
    ok_lth: np.ndarray | None,
    r0_lth: np.ndarray | None,
    q_rth: np.ndarray | None,
    ok_rth: np.ndarray | None,
    r0_rth: np.ndarray | None,
    y_stand_hmd: float,
    psi_hmd0: float,
    exp_body_h: float,
    stand_i0: int = 0,
) -> float:
    n = t_arr.size
    n_t = q_torso.shape[0]
    if n < 3 or n_t <= 0:
        return psi_hmd0
    total_dur = float(t_arr[n - 1] - t_arr[0])
    trim_margin = 2.2 if total_dur >= 4.0 else min(1.5, 0.35 * total_dur)
    trim_cut = float(t_arr[n - 1]) - trim_margin

    hy_arr = np.zeros(n, dtype=np.float64)
    if np.any(hmd_ok):
        yaw_ok = _hmd_yaw_batch(quats_to_mats(hmd_quat[hmd_ok]))
        hy_arr[hmd_ok] = np.where(np.isfinite(yaw_ok), yaw_ok, 0.0)

    i0 = max(0, min(n - 1, int(stand_i0)))
    torso_yaw = np.zeros((n_t, n), dtype=np.float64)
    max_torso_tilt = np.zeros(n, dtype=np.float64)
    torso_ok_all = np.ones(n, dtype=np.bool_)
    for ti in range(n_t):
        ok_ti = ok_torso[ti]
        torso_ok_all &= ok_ti
        rt = _mm_tb_batch(quats_to_mats(q_torso[ti]), r0_torso[ti].reshape(1, 3, 3))
        tilt_deg = np.arccos(np.clip(rt[:, 1, 1], -1.0, 1.0)) * RAD_TO_DEG
        valid_tilt = ok_ti & np.isfinite(tilt_deg)
        max_torso_tilt = np.where(valid_tilt & (tilt_deg > max_torso_tilt), tilt_deg, max_torso_tilt)

        cp = math.cos(float(phi_torso[ti]))
        sp = math.sin(float(phi_torso[ti]))
        r02 = cp * rt[:, 0, 2] + sp * rt[:, 2, 2]
        r22 = -sp * rt[:, 0, 2] + cp * rt[:, 2, 2]
        good_y = ok_ti & np.isfinite(r02) & np.isfinite(r22) & ((r02 * r02 + r22 * r22) >= 1e-12)
        torso_ok_all &= good_y
        raw_y = _wrap_rad_batch(np.arctan2(r02, r22) - float(phi_torso[ti]))
        # Anchor unwrap at stand_i0 (where R_tilde ~ I -> raw_y ~ 0) and unwrap both directions
        y0 = float(raw_y[i0]) if good_y[i0] else 0.0
        torso_yaw[ti, i0] = y0
        prev_yaw = y0
        for i in range(i0 + 1, n):
            if good_y[i]:
                prev_yaw = prev_yaw + float(wrap_rad(float(raw_y[i]) - prev_yaw))
            torso_yaw[ti, i] = prev_yaw
        prev_yaw = y0
        for i in range(i0 - 1, -1, -1):
            if good_y[i]:
                prev_yaw = prev_yaw + float(wrap_rad(float(raw_y[i]) - prev_yaw))
            torso_yaw[ti, i] = prev_yaw

    th_tilt = np.zeros(n, dtype=np.float64)
    th_cnt = np.zeros(n, dtype=np.int32)
    for q_th, ok_th, r0_th in ((q_lth, ok_lth, r0_lth), (q_rth, ok_rth, r0_rth)):
        if q_th is not None and ok_th is not None and r0_th is not None:
            r_th = quats_to_mats(q_th)
            r0 = r0_th.reshape(3, 3)
            rt11 = np.clip(r_th[:, 1, 0] * r0[1, 0] + r_th[:, 1, 1] * r0[1, 1] + r_th[:, 1, 2] * r0[1, 2], -1.0, 1.0)
            td = np.arccos(rt11) * RAD_TO_DEG
            th_tilt[ok_th] += td[ok_th]
            th_cnt[ok_th] += 1
    nz_th = th_cnt > 0
    th_tilt[nz_th] /= th_cnt[nz_th]

    sq_idx = np.flatnonzero((th_tilt >= 12.0) | (max_torso_tilt >= 12.0))
    if sq_idx.size >= 8:
        first_sq = int(sq_idx[0])
        last_sq = int(sq_idx[-1])
    else:
        first_sq = -1
        last_sq = -1

    y_min_up = y_stand_hmd - 0.10 * exp_body_h
    hy_pos = hmd_pos[:, 1]
    valid_up = hmd_ok & torso_ok_all & np.isfinite(hy_pos) & (max_torso_tilt <= 8.0) & (hy_pos >= y_min_up)
    body_yaw = np.zeros(n, dtype=np.float64)
    if n_t == 1:
        body_yaw = np.where(valid_up, torso_yaw[0], 0.0)
    elif n_t == 2:
        # Circular delta avoids 180-deg flip if branches ever differ by 2*pi
        body_yaw = np.where(valid_up, torso_yaw[0] + 0.5 * _wrap_rad_batch(torso_yaw[1] - torso_yaw[0]), 0.0)
    else:
        a = torso_yaw[0]
        db = _wrap_rad_batch(torso_yaw[1] - a)
        dc = _wrap_rad_batch(torso_yaw[2] - a)
        lo_d = np.minimum(0.0, np.minimum(db, dc))
        hi_d = np.maximum(0.0, np.maximum(db, dc))
        med_d = (db + dc) - lo_d - hi_d
        body_yaw = np.where(valid_up, a + med_d, 0.0)

    keep = valid_up & (t_arr < trim_cut)
    # Interior central-diff yaw-rate gates for 1 <= i < n - 1
    dt2 = t_arr[2:] - t_arr[:-2]
    h_wy_bad = (
        (~hmd_ok[:-2])
        | (~hmd_ok[2:])
        | (dt2 <= 1e-3)
        | ((t_arr[1:-1] - t_arr[:-2]) > GAP_RESET_S)
        | ((t_arr[2:] - t_arr[1:-1]) > GAP_RESET_S)
    )
    dt2_safe = np.where(h_wy_bad, 1.0, dt2)
    h_rate_bad = np.abs(_wrap_deg_batch((hy_arr[2:] - hy_arr[:-2]) * RAD_TO_DEG)) / dt2_safe > 12.0
    keep[1:-1] &= (~h_wy_bad) & (~h_rate_bad)

    b_check = valid_up[:-2] & valid_up[2:] & (dt2 > 1e-3)
    dt_b_safe = np.where(b_check, dt2, 1.0)
    b_rate_bad = b_check & (np.abs(_wrap_deg_batch((body_yaw[2:] - body_yaw[:-2]) * RAD_TO_DEG)) / dt_b_safe > 15.0)
    keep[1:-1] &= ~b_rate_bad

    diff_yaw = _wrap_rad_batch(hy_arr - body_yaw)
    frame_dt = np.empty(n, dtype=np.float64)
    frame_dt[:-1] = np.clip(t_arr[1:] - t_arr[:-1], 0.004, 0.20)
    frame_dt[-1] = dt_proc

    all_idx = np.flatnonzero(keep).astype(np.int32)
    pre_end = first_sq if first_sq > 0 else 0
    post_start = (last_sq + 1) if last_sq >= 0 else n
    pre_idx = all_idx[all_idx < pre_end]
    post_idx = all_idx[all_idx >= post_start]
    vxz_post = np.hypot(hmd_vel[post_idx, 0], hmd_vel[post_idx, 2]) if post_idx.size else np.empty(0, dtype=np.float64)
    walk_idx = post_idx[vxz_post > 0.18] if post_idx.size else np.empty(0, dtype=np.int32)

    pre_dur = _seq_sum_1d(frame_dt[pre_idx])
    post_dur = _seq_sum_1d(frame_dt[post_idx])
    walk_dur = _seq_sum_1d(frame_dt[walk_idx])

    psi_body0 = psi_hmd0
    overrode = False
    if pre_dur >= 1.5 and pre_idx.size >= 5 and post_dur >= 2.0 and post_idx.size >= 5:
        med_pre = _weighted_circ_med(pre_idx, diff_yaw, frame_dt, psi_hmd0)
        pre_inl = _inlier_dur(pre_idx, diff_yaw, frame_dt, med_pre, 5.0)
        med_post = _weighted_circ_med(post_idx, diff_yaw, frame_dt, psi_hmd0)
        post_inl = _inlier_dur(post_idx, diff_yaw, frame_dt, med_post, 5.0)
        if (
            pre_inl >= 0.65 * pre_dur
            and post_inl >= 0.65 * post_dur
            and abs(float(wrap_deg((med_pre - med_post) * RAD_TO_DEG))) <= 4.0
            and abs(float(wrap_deg((med_pre - psi_hmd0) * RAD_TO_DEG))) > 3.5
            and abs(float(wrap_deg((med_post - psi_hmd0) * RAD_TO_DEG))) > 3.5
        ):
            psi_body0 = med_post if post_dur >= 3.0 else _weighted_circ_med(all_idx, diff_yaw, frame_dt, psi_hmd0)
            overrode = True
    if (not overrode) and walk_dur >= 3.0 and walk_idx.size >= 5:
        med_walk = _weighted_circ_med(walk_idx, diff_yaw, frame_dt, psi_hmd0)
        walk_inl = _inlier_dur(walk_idx, diff_yaw, frame_dt, med_walk, 6.0)
        if (
            walk_inl >= 3.0
            and walk_inl >= 0.65 * walk_dur
            and abs(float(wrap_deg((med_walk - psi_hmd0) * RAD_TO_DEG))) > 4.0
        ):
            psi_body0 = med_walk
    return psi_body0


def _nonlive_chest_psi_body0(
    q_ch: np.ndarray,
    ok_ch: np.ndarray | None,
    r0_ch: np.ndarray,
    hmd_quat: np.ndarray,
    hmd_ok: np.ndarray,
    phi_ch: float,
    psi_hmd0: float,
) -> float:
    mask = hmd_ok if ok_ch is None else (hmd_ok & ok_ch)
    idx = np.flatnonzero(mask)
    if idx.size < 15:
        return psi_hmd0
    r_ch = quats_to_mats(q_ch[idx])
    r0 = r0_ch.reshape(3, 3)
    rt11 = r_ch[:, 1, 0] * r0[1, 0] + r_ch[:, 1, 1] * r0[1, 1] + r_ch[:, 1, 2] * r0[1, 2]
    up = np.isfinite(rt11) & (rt11 > 0.85)
    if int(np.count_nonzero(up)) < 15:
        return psi_hmd0
    idx_u = idx[up]
    rt = _mm_tb_batch(r_ch[up], r0[None, :, :])
    cp = math.cos(phi_ch)
    sp = math.sin(phi_ch)
    r02 = cp * rt[:, 0, 2] + sp * rt[:, 2, 2]
    r22 = -sp * rt[:, 0, 2] + cp * rt[:, 2, 2]
    ok_r = np.isfinite(r02) & np.isfinite(r22) & ((r02 * r02 + r22 * r22) >= 1e-12)
    if int(np.count_nonzero(ok_r)) < 15:
        return psi_hmd0
    dpsi = _wrap_rad_batch(np.arctan2(r02[ok_r], r22[ok_r]) - phi_ch)
    hmd_yaw = _hmd_yaw_batch(quats_to_mats(hmd_quat[idx_u[ok_r]]))
    ok_h = np.isfinite(hmd_yaw)
    if int(np.count_nonzero(ok_h)) < 15:
        return psi_hmd0
    cand = _wrap_rad_batch(hmd_yaw[ok_h] - dpsi[ok_h])
    med_sin = float(np.median(np.sin(cand)))
    med_cos = float(np.median(np.cos(cand)))
    if math.isfinite(med_sin) and math.isfinite(med_cos) and (med_sin * med_sin + med_cos * med_cos >= 1e-12):
        return math.atan2(med_sin, med_cos)
    return psi_hmd0


def _search_arm_dy_grid36(
    p_hand: np.ndarray,
    p_sh: np.ndarray,
    rt_ua: np.ndarray,
    w_arm: np.ndarray,
    l_ua: float,
    phi_ua: float,
    psi_body0: float,
    fallback_dy: float,
    grid36: np.ndarray,
) -> float:
    """36-grid search for upper-arm stance_dy minimizing forearm-elbow orthogonality + backward bend."""
    cp_u = math.cos(phi_ua)
    sp_u = math.sin(phi_ua)
    u0, u1, u2 = rt_ua[:, 1], rt_ua[:, 4], rt_ua[:, 7]
    uwx = cp_u * u0 + sp_u * u2
    uwy = u1
    uwz = -sp_u * u0 + cp_u * u2
    fx = p_hand[:, 0] - (p_sh[:, 0] - uwx * l_ua)
    fy = p_hand[:, 1] - (p_sh[:, 1] - uwy * l_ua)
    fz = p_hand[:, 2] - (p_sh[:, 2] - uwz * l_ua)
    fn = np.sqrt(fx * fx + fy * fy + fz * fz) + 1e-9
    fhx, fhy, fhz = fx / fn, fy / fn, fz / fn
    cos_el = np.clip((-uwx) * fhx + (-uwy) * fhy + (-uwz) * fhz, -1.0, 1.0)
    w_bend = (1.0 - cos_el * cos_el) * w_arm
    if _seq_sum_1d(w_bend) <= 0.2:
        return fallback_dy

    ry_ua_l = rot_y_batch(np.float64(phi_ua))[None, :, :]
    r_ua_base = _mm_batch(ry_ua_l, rt_ua.reshape(-1, 3, 3))
    ry_ua_r = rot_y_batch(psi_body0 + grid36 - phi_ua)
    rx = np.stack((ry_ua_r[:, 0, 0], ry_ua_r[:, 1, 0], ry_ua_r[:, 2, 0]), axis=1)
    nz = np.stack((-ry_ua_r[:, 0, 2], -ry_ua_r[:, 1, 2], -ry_ua_r[:, 2, 2]), axis=1)
    v_rx = _mv_batch(r_ua_base[None, :, :, :], rx[:, None, :])
    v_nz = _mv_batch(r_ua_base[None, :, :, :], nz[:, None, :])
    orth = v_rx[:, :, 0] * fhx[None, :] + v_rx[:, :, 1] * fhy[None, :] + v_rx[:, :, 2] * fhz[None, :]
    bp_raw = -(v_nz[:, :, 0] * fhx[None, :] + v_nz[:, :, 1] * fhy[None, :] + v_nz[:, :, 2] * fhz[None, :])
    back_pen = np.maximum(0.0, bp_raw)
    c_val = _seq_sum_axis(w_bend[None, :] * (orth * orth + 1.5 * back_pen * back_pen), axis=1)
    return float(grid36[int(np.argmin(c_val))])


def _arm_s1_sphere_and_dy(
    p_hmd: np.ndarray,
    r_hmd: np.ndarray,
    p_hand: np.ndarray,
    rt_ch: np.ndarray,
    rt_ua: np.ndarray,
    w_arm: np.ndarray,
    sign: float,
    phi_ch: float,
    psi_body0: float,
    l_neck_n: float,
    l_head_n: float,
    w_sh_n: float,
    d_sh_n: float,
    l_ua_n: float,
    grid36: np.ndarray,
) -> tuple[float, float]:
    ry_ch_l = rot_y_batch(np.float64(phi_ch))[None, :, :]
    ry_ch_r = rot_y_batch(np.float64(psi_body0 - phi_ch))[None, :, :]
    r_ch_a = _mm_batch(_mm_batch(ry_ch_l, rt_ch.reshape(-1, 3, 3)), ry_ch_r)
    v_neck = _mv_batch(r_hmd.reshape(-1, 3, 3), np.array((0.0, -l_neck_n, l_head_n), dtype=np.float64)[None, :])
    v_sh = _mv_batch(r_ch_a, np.array((0.5 * sign * w_sh_n, -d_sh_n, 0.0), dtype=np.float64)[None, :])
    p_sh_a = (p_hmd + v_neck) + v_sh
    sw = _seq_sum_1d(w_arm, 1e-9)

    cg = np.cos(grid36)[:, None]
    sg = np.sin(grid36)[:, None]
    u0, u1, u2 = rt_ua[:, 1][None, :], rt_ua[:, 4][None, :], rt_ua[:, 7][None, :]
    dx = p_hand[:, 0][None, :] - (p_sh_a[:, 0][None, :] - (cg * u0 + sg * u2) * l_ua_n)
    dy = p_hand[:, 1][None, :] - (p_sh_a[:, 1][None, :] - u1 * l_ua_n)
    dz = p_hand[:, 2][None, :] - (p_sh_a[:, 2][None, :] - (-sg * u0 + cg * u2) * l_ua_n)
    dists = np.sqrt(dx * dx + dy * dy + dz * dz)
    mu_d = _seq_sum_axis(dists * w_arm[None, :], axis=1) / sw
    var_d = _seq_sum_axis(((dists - mu_d[:, None]) ** 2) * w_arm[None, :], axis=1) / sw
    p_lo = np.maximum(0.0, 0.18 - mu_d)
    p_hi = np.maximum(0.0, mu_d - 0.55)
    sc = var_d + 2.0 * (p_lo * p_lo + p_hi * p_hi)
    phi_ua = float(grid36[int(np.argmin(sc))])

    best_dy = _search_arm_dy_grid36(p_hand, p_sh_a, rt_ua, w_arm, l_ua_n, phi_ua, psi_body0, 0.0, grid36)
    return phi_ua, best_dy


def _knee_flexion_damper_raw(
    q_lt: np.ndarray,
    q_rt: np.ndarray,
    q_ls: np.ndarray,
    q_rs: np.ndarray,
    ok_lt: np.ndarray | None,
    ok_rt: np.ndarray | None,
    ok_ls: np.ndarray | None,
    ok_rs: np.ndarray | None,
    r0_lt: np.ndarray,
    r0_rt: np.ndarray,
    r0_ls: np.ndarray,
    r0_rs: np.ndarray,
    phi_lt: float,
    phi_rt: float,
    phi_ls: float,
    phi_rs: float,
) -> np.ndarray:
    n_full = q_lt.shape[0]
    ok = np.ones(n_full, dtype=np.bool_)
    for arr in (ok_lt, ok_rt, ok_ls, ok_rs):
        if arr is not None:
            ok &= arr
    raw_damper = np.ones(n_full, dtype=np.float64)
    if not np.any(ok):
        return raw_damper

    def _rot_up(q: np.ndarray, r0: np.ndarray, phi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rt = _mm_tb_batch(quats_to_mats(q[ok]), r0.reshape(1, 3, 3))
        c, s = math.cos(phi), math.sin(phi)
        return c * rt[:, 0, 1] + s * rt[:, 2, 1], rt[:, 1, 1], -s * rt[:, 0, 1] + c * rt[:, 2, 1]

    ltx, lty, ltz = _rot_up(q_lt, r0_lt, phi_lt)
    lsx, lsy, lsz = _rot_up(q_ls, r0_ls, phi_ls)
    rtx, rty, rtz = _rot_up(q_rt, r0_rt, phi_rt)
    rsx, rsy, rsz = _rot_up(q_rs, r0_rs, phi_rs)
    mean_cos_k = 0.5 * ((ltx * lsx + lty * lsy + ltz * lsz) + (rtx * rsx + rty * rsy + rtz * rsz))
    fin = np.isfinite(mean_cos_k)
    u = np.clip((mean_cos_k - 0.70) * (1.0 / (0.94 - 0.70)), 0.0, 1.0)
    ss = u * u * (3.0 - 2.0 * u)
    vals = np.where(fin, 0.15 + 0.85 * ss, 1.0)
    raw_damper[ok] = vals
    return raw_damper


def compute_knee_flexion_damper_gain(
    proc: PreprocessedCapture,
    stand: Stage1AnchorResult,
    coresets: Stage2CoresetResult,
    active_set: set[int],
    phi_init: np.ndarray,
) -> np.ndarray:
    """Dimensionless 1.0 Hz ZP Crit2 leg-IMU-only knee-flexion damper gain (UCS:6187-6289)."""
    m_l = coresets.m_lower
    lower_damper_gain = np.ones(m_l, dtype=np.float64)
    if (
        m_l <= 0
        or proc.n <= 0
        or SLOT_L_TH not in active_set
        or SLOT_R_TH not in active_set
        or SLOT_L_SH not in active_set
        or SLOT_R_SH not in active_set
    ):
        return lower_damper_gain
    q_lt = proc.q_filt[SLOT_L_TH]
    q_rt = proc.q_filt[SLOT_R_TH]
    q_ls = proc.q_filt[SLOT_L_SH]
    q_rs = proc.q_filt[SLOT_R_SH]
    assert q_lt is not None and q_rt is not None and q_ls is not None and q_rs is not None
    ok_lt = proc.imu_ok[SLOT_L_TH]
    ok_rt = proc.imu_ok[SLOT_R_TH]
    ok_ls = proc.imu_ok[SLOT_L_SH]
    ok_rs = proc.imu_ok[SLOT_R_SH]
    raw_damper = _knee_flexion_damper_raw(
        q_lt,
        q_rt,
        q_ls,
        q_rs,
        ok_lt,
        ok_rt,
        ok_ls,
        ok_rs,
        stand.r_raw0[SLOT_L_TH],
        stand.r_raw0[SLOT_R_TH],
        stand.r_raw0[SLOT_L_SH],
        stand.r_raw0[SLOT_R_SH],
        float(phi_init[SLOT_L_TH]),
        float(phi_init[SLOT_R_TH]),
        float(phi_init[SLOT_L_SH]),
        float(phi_init[SLOT_R_SH]),
    )
    n_full = proc.n
    smooth_damper = np.empty(n_full, dtype=np.float64)
    damper_tau_s = 1.0 / (_TWO_PI * 1.0)
    zp_filtfilt_exact(raw_damper, n_full, 1, proc.t_sec, damper_tau_s, 1.0, GAP_RESET_S, smooth_damper)
    g_min = 0.15
    for m in range(m_l):
        idx = int(coresets.lower_idx[m])
        g = float(smooth_damper[idx]) if 0 <= idx < n_full else 1.0
        lower_damper_gain[m] = min(1.0, max(g_min, g)) if math.isfinite(g) else 1.0
    for ad in coresets.arms:
        if ad.arm_idx is not None and ad.m > 0:
            dg_a = np.ones(ad.m, dtype=np.float64)
            for m in range(ad.m):
                idx = int(ad.arm_idx[m])
                g = float(smooth_damper[idx]) if 0 <= idx < n_full else 1.0
                dg_a[m] = min(1.0, max(g_min, g)) if math.isfinite(g) else 1.0
            ad.damper_gain = dg_a
    return lower_damper_gain


def global_s1_azimuth_init(
    proc: PreprocessedCapture,
    stand: Stage1AnchorResult,
    coresets: Stage2CoresetResult,
    quarantined: np.ndarray,
    cfg: SolveConfig,
) -> Stage1AzimuthResult:
    """Stage 1C: Exact global S^1 azimuth basin search for phi_i, dy_i, psi_body0 (UCS:5401-6178)."""
    active_set = {int(k) for k in proc.active_slots}
    m_l = coresets.m_lower
    m_s = coresets.m_svf

    h_nom = 1.62
    l_neck_n = 0.055 * h_nom
    l_head_n = 0.11
    l_sp_n = 0.365 * h_nom
    l_hip_n = 0.04
    l_th_n = 0.255 * h_nom
    l_ti_n = 0.255 * h_nom
    w_sh_n = 0.220 * h_nom
    d_sh_n = 0.055 * h_nom
    l_ua_n = 0.195 * h_nom

    grid24 = -math.pi + _TWO_PI * np.arange(24, dtype=np.float64) / 24.0
    grid36 = -math.pi + _TWO_PI * np.arange(36, dtype=np.float64) / 36.0
    phi_init = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    dy_init = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)

    neck_off = np.array((0.0, -l_neck_n, l_head_n), dtype=np.float64)
    p_neck_l = np.ascontiguousarray(
        coresets.p_hmd_lower + coresets.r_hmd_lower.reshape((m_l, 3, 3)) @ neck_off, dtype=np.float64
    )
    a_neck_s = (
        np.ascontiguousarray(
            coresets.a_hmd_svf + coresets.k_hmd_svf.reshape((m_s, 3, 3)) @ neck_off, dtype=np.float64
        )
        if m_s > 0
        else np.empty((0, 3), dtype=np.float64)
    )

    w_planted_any = np.ascontiguousarray(
        coresets.lower_w * np.maximum(coresets.lower_sp_l, coresets.lower_sp_r), dtype=np.float64
    )
    q_any = (
        np.ascontiguousarray(np.minimum(coresets.foot_q_l, coresets.foot_q_r), dtype=np.float64)
        if m_l > 1
        else np.empty(0, dtype=np.float64)
    )

    def build_varpro_fac(w: np.ndarray, q_side: np.ndarray) -> TridiagVarPro:
        inv_sig2 = 1.0 / (0.020 * 0.020)
        lam = np.ascontiguousarray(w * inv_sig2, dtype=np.float64)
        kap = (
            np.ascontiguousarray(1.0 / np.maximum(q_side, 1e-8), dtype=np.float64)
            if m_l > 1
            else np.empty(0, dtype=np.float64)
        )
        return tridiag_varpro_factor(lam, kap)

    fac_any = build_varpro_fac(w_planted_any, q_any)

    def accel_usable(k: int) -> bool:
        return (
            k in active_set
            and bool(proc.slot_is_imu[k])
            and bool(proc.slot_has_accel[k])
            and (not bool(quarantined[k]))
            and bool(coresets.has_a_svf[k])
        )

    first_break = float(proc.splice_break_times[0]) if (cfg.fixed_bone_lengths and proc.splice_break_times.size > 0) else math.inf
    pre_mask = coresets.svf_t < first_break if math.isfinite(first_break) else None
    m_s_pre = int(np.count_nonzero(pre_mask)) if pre_mask is not None else 0
    use_pre_break = math.isfinite(first_break) and m_s_pre >= 6

    def svf_rel_yaw(parent_k: int, child_k: int) -> tuple[float, float]:
        if (not accel_usable(parent_k)) or (not accel_usable(child_k)) or m_s < 6:
            return 0.0, 0.0
        if use_pre_break and pre_mask is not None:
            ap = np.ascontiguousarray(coresets.a_svf[parent_k][pre_mask], dtype=np.float64)
            kp = np.ascontiguousarray(coresets.kt_svf[parent_k][pre_mask], dtype=np.float64)
            ac = np.ascontiguousarray(coresets.a_svf[child_k][pre_mask], dtype=np.float64)
            kc = np.ascontiguousarray(coresets.kt_svf[child_k][pre_mask], dtype=np.float64)
            m_use = m_s_pre
        else:
            ap = coresets.a_svf[parent_k]
            kp = coresets.kt_svf[parent_k]
            ac = coresets.a_svf[child_k]
            kc = coresets.kt_svf[child_k]
            m_use = m_s
        err, psi, _, _ = pair_accel_fit_fast(ap, kp, ac, kc, m_use, n_yaw=18, ridge=0.05)
        avg_pow = 0.5 * (float(np.sum(ap * ap)) + float(np.sum(ac * ac))) / float(m_use)
        r2 = 0.0 if avg_pow < 0.02 else max(0.0, 1.0 - err / (avg_pow + 0.01))
        return float(wrap_rad(float(phi_init[parent_k]) + psi)), r2

    # 1. CHEST phi_CH
    if SLOT_CHEST in active_set:
        c_fk = _eval_chest_fk_grid36(coresets.rt_lower[SLOT_CHEST], p_neck_l, l_sp_n + l_hip_n, grid36, fac_any)
        med_fk = float(median_small(c_fk, 36)) + 1e-6
        c_acc = np.zeros(36, dtype=np.float64)
        med_acc = 1.0
        w_acc_ch = 0.0
        if accel_usable(SLOT_CHEST) and m_s >= 6:
            r2_hmd_ch, med_acc, _, avg_pow_ch = _eval_hmd_to_slot_acc_s1(
                a_neck_s, coresets.a_svf[SLOT_CHEST], coresets.svf_t, m_s, use_pre_break, first_break, grid36, c_acc
            )
            if avg_pow_ch >= 0.02:
                w_acc_ch = 1.0 + 1.5 * r2_hmd_ch
        tot = 1.4 * (c_fk / med_fk) + w_acc_ch * (c_acc / med_acc)
        phi_init[SLOT_CHEST] = grid36[int(np.argmin(tot))]

    uy_ch_w = np.zeros((m_l, 3), dtype=np.float64)
    if SLOT_CHEST in active_set:
        _rot_slot_up(coresets.rt_lower[SLOT_CHEST], float(phi_init[SLOT_CHEST]), uy_ch_w)
    else:
        uy_ch_w[:, 1] = 1.0

    # 2. WAIST phi_WA
    if SLOT_WAIST in active_set:
        if accel_usable(SLOT_CHEST) and accel_usable(SLOT_WAIST):
            phi_wa_acc, r2_wa = svf_rel_yaw(SLOT_CHEST, SLOT_WAIST)
        elif accel_usable(SLOT_WAIST) and m_s >= 6:
            tmp_acc = np.zeros(36, dtype=np.float64)
            r2_wa, _, phi_wa_acc, _ = _eval_hmd_to_slot_acc_s1(
                a_neck_s, coresets.a_svf[SLOT_WAIST], coresets.svf_t, m_s, use_pre_break, first_break, grid36, tmp_acc
            )
        else:
            phi_wa_acc, r2_wa = 0.0, 0.0
        c_ori, c_fk = _eval_torso_child_grid36(
            coresets.rt_lower[SLOT_WAIST],
            uy_ch_w,
            uy_ch_w,
            p_neck_l,
            w_planted_any,
            True,
            0.615 * l_sp_n,
            0.385 * l_sp_n + l_hip_n,
            grid36,
            fac_any,
        )
        min_ori = float(np.min(c_ori))
        ptp_ori_raw = max(0.0, float(np.max(c_ori)) - min_ori)
        ptp_ori = ptp_ori_raw + 1e-6
        w_tilt_gate = (ptp_ori_raw * ptp_ori_raw) / (ptp_ori_raw * ptp_ori_raw + 0.05 * 0.05)
        min_fk = float(np.min(c_fk))
        ptp_fk = float(np.max(c_fk)) - min_fk + 1e-6
        tot = (
            (2.2 * w_tilt_gate) * ((c_ori - min_ori) / ptp_ori)
            + 0.5 * ((c_fk - min_fk) / ptp_fk)
            + (1.5 * r2_wa) * (0.5 * (1.0 - np.cos(grid36 - phi_wa_acc)))
        )
        phi_init[SLOT_WAIST] = grid36[int(np.argmin(tot))]

    # 3. HIP phi_HIP
    if SLOT_HIP in active_set:
        par_k = SLOT_WAIST if SLOT_WAIST in active_set else SLOT_CHEST
        if accel_usable(par_k) and accel_usable(SLOT_HIP):
            phi_hp_acc, r2_hp = svf_rel_yaw(par_k, SLOT_HIP)
        elif accel_usable(SLOT_HIP) and m_s >= 6:
            tmp_acc = np.zeros(36, dtype=np.float64)
            r2_hp, _, phi_hp_acc, _ = _eval_hmd_to_slot_acc_s1(
                a_neck_s, coresets.a_svf[SLOT_HIP], coresets.svf_t, m_s, use_pre_break, first_break, grid36, tmp_acc
            )
        else:
            phi_hp_acc, r2_hp = 0.0, 0.0
        uy_par_w = np.zeros((m_l, 3), dtype=np.float64)
        if par_k in active_set:
            _rot_slot_up(coresets.rt_lower[par_k], float(phi_init[par_k]), uy_par_w)
        else:
            uy_par_w[:, 1] = 1.0
        has_waist = SLOT_WAIST in active_set
        c_ori, c_fk = _eval_torso_child_grid36(
            coresets.rt_lower[SLOT_HIP],
            uy_par_w,
            uy_ch_w,
            p_neck_l,
            w_planted_any,
            not has_waist,
            0.72 * l_sp_n,
            0.28 * l_sp_n + l_hip_n,
            grid36,
            fac_any,
        )
        min_ori = float(np.min(c_ori))
        ptp_ori_raw = max(0.0, float(np.max(c_ori)) - min_ori)
        ptp_ori = ptp_ori_raw + 1e-6
        w_tilt_gate = (ptp_ori_raw * ptp_ori_raw) / (ptp_ori_raw * ptp_ori_raw + 0.05 * 0.05)
        if not has_waist:
            min_fk = float(np.min(c_fk))
            ptp_fk = float(np.max(c_fk)) - min_fk + 1e-6
            c_fk_n = (c_fk - min_fk) / ptp_fk
        else:
            c_fk_n = np.zeros(36, dtype=np.float64)
        tot = (
            (2.2 * w_tilt_gate) * ((c_ori - min_ori) / ptp_ori)
            + 0.5 * c_fk_n
            + (2.0 * r2_hp) * (0.5 * (1.0 - np.cos(grid36 - phi_hp_acc)))
        )
        phi_init[SLOT_HIP] = grid36[int(np.argmin(tot))]

    # Estimated p_hip trajectory on lower balls
    uy_hp_w = np.empty((m_l, 3), dtype=np.float64)
    if SLOT_HIP in active_set:
        _rot_slot_up(coresets.rt_lower[SLOT_HIP], float(phi_init[SLOT_HIP]), uy_hp_w)
    else:
        uy_hp_w[:, :] = uy_ch_w
    uy_wa_w = np.empty((m_l, 3), dtype=np.float64)
    if SLOT_WAIST in active_set:
        _rot_slot_up(coresets.rt_lower[SLOT_WAIST], float(phi_init[SLOT_WAIST]), uy_wa_w)
    else:
        blend = 0.82 * uy_ch_w + 0.18 * uy_hp_w
        nrm = np.sqrt(np.sum(blend * blend, axis=1, keepdims=True)) + 1e-12
        uy_wa_w[:, :] = blend / nrm

    p_hip_l_x = np.ascontiguousarray(
        p_neck_l[:, 0] - 0.6154 * l_sp_n * uy_ch_w[:, 0] - 0.3846 * l_sp_n * uy_wa_w[:, 0] - l_hip_n * uy_hp_w[:, 0],
        dtype=np.float64,
    )
    p_hip_l_z = np.ascontiguousarray(
        p_neck_l[:, 2] - 0.6154 * l_sp_n * uy_ch_w[:, 2] - 0.3846 * l_sp_n * uy_wa_w[:, 2] - l_hip_n * uy_hp_w[:, 2],
        dtype=np.float64,
    )

    # 4. LEGS: 24x24 Joint Planted-Foot FK + zpSVF4 + Knee-Forward Sign
    for side_idx, (th_k, sh_k) in enumerate(((SLOT_L_TH, SLOT_L_SH), (SLOT_R_TH, SLOT_R_SH))):
        if th_k not in active_set or sh_k not in active_set:
            continue
        sp_side = coresets.lower_sp_l if side_idx == 0 else coresets.lower_sp_r
        q_side = coresets.foot_q_l if side_idx == 0 else coresets.foot_q_r
        fac_side = build_varpro_fac(coresets.lower_w * sp_side, q_side)
        phi_th_acc, r2_ht = svf_rel_yaw(SLOT_HIP, th_k) if SLOT_HIP in active_set else (0.0, 0.0)
        psi_ts = 0.0
        r2_ts = 0.0
        if accel_usable(th_k) and accel_usable(sh_k) and m_s >= 6:
            if use_pre_break and pre_mask is not None:
                a1 = np.ascontiguousarray(coresets.a_svf[th_k][pre_mask], dtype=np.float64)
                k1 = np.ascontiguousarray(coresets.kt_svf[th_k][pre_mask], dtype=np.float64)
                a2 = np.ascontiguousarray(coresets.a_svf[sh_k][pre_mask], dtype=np.float64)
                k2 = np.ascontiguousarray(coresets.kt_svf[sh_k][pre_mask], dtype=np.float64)
                m_use = m_s_pre
            else:
                a1 = coresets.a_svf[th_k]
                k1 = coresets.kt_svf[th_k]
                a2 = coresets.a_svf[sh_k]
                k2 = coresets.kt_svf[sh_k]
                m_use = m_s
            err, psi_ts, _, _ = pair_accel_fit_fast(a1, k1, a2, k2, m_use, n_yaw=18, ridge=0.05)
            avg_pow_ts = 0.5 * (float(np.sum(a1 * a1)) + float(np.sum(a2 * a2))) / float(m_use)
            r2_ts = 0.0 if avg_pow_ts < 0.02 else max(0.0, 1.0 - err / (avg_pow_ts + 0.01))
        phi_th, phi_sh = _leg_24x24_search(
            coresets.rt_lower[th_k],
            coresets.rt_lower[sh_k],
            p_hip_l_x,
            p_hip_l_z,
            l_th_n,
            l_ti_n,
            grid24,
            fac_side,
            phi_th_acc,
            r2_ht,
            psi_ts,
            r2_ts,
        )
        phi_init[th_k] = phi_th
        phi_init[sh_k] = phi_sh

    # 5. Optional FEET (8T / 11T)
    for sh_k, ft_k in ((SLOT_L_SH, SLOT_L_FOOT), (SLOT_R_SH, SLOT_R_FOOT)):
        if ft_k not in active_set:
            continue
        phi_ft_acc, r2_ft = svf_rel_yaw(sh_k, ft_k) if sh_k in active_set else (0.0, 0.0)
        if sh_k in active_set:
            phi_init[ft_k] = _foot_36_search(
                coresets.w_lower[sh_k],
                coresets.w_lower[ft_k],
                coresets.lower_w,
                float(phi_init[sh_k]),
                phi_ft_acc,
                r2_ft,
                grid36,
            )
        else:
            phi_init[ft_k] = phi_ft_acc

    # 6. Robust standing body heading psi_body0
    psi_body0 = stand.psi_hmd0
    if is_live_stand_lock(cfg):
        torso_slots = [s for s in (SLOT_HIP, SLOT_WAIST, SLOT_CHEST) if s in active_set]
        if torso_slots and proc.n >= 3:
            n_full = proc.n
            exp_body_h = min(2.20, max(1.10, l_neck_n + l_sp_n + l_hip_n + l_th_n + l_ti_n + 0.06))
            q_torso = np.stack([proc.q_filt[s] for s in torso_slots], axis=0)
            ok_torso = np.stack(
                [proc.imu_ok[s] if proc.imu_ok[s] is not None else np.ones(n_full, dtype=np.bool_) for s in torso_slots],
                axis=0,
            )
            r0_torso = np.stack([stand.r_raw0[s] for s in torso_slots], axis=0)
            phi_torso = np.array([phi_init[s] for s in torso_slots], dtype=np.float64)
            has_lth = SLOT_L_TH in active_set and proc.q_filt[SLOT_L_TH] is not None
            has_rth = SLOT_R_TH in active_set and proc.q_filt[SLOT_R_TH] is not None
            ok_lth = (
                (proc.imu_ok[SLOT_L_TH] if proc.imu_ok[SLOT_L_TH] is not None else np.ones(n_full, dtype=np.bool_))
                if has_lth
                else None
            )
            ok_rth = (
                (proc.imu_ok[SLOT_R_TH] if proc.imu_ok[SLOT_R_TH] is not None else np.ones(n_full, dtype=np.bool_))
                if has_rth
                else None
            )
            psi_body0 = float(
                _live_standlock_psi_body0(
                    proc.t_sec,
                    proc.dt,
                    proc.hmd_pos,
                    proc.hmd_vel,
                    proc.hmd_quat,
                    proc.hmd_ok,
                    q_torso,
                    ok_torso,
                    r0_torso,
                    phi_torso,
                    proc.q_filt[SLOT_L_TH] if has_lth else None,
                    ok_lth,
                    stand.r_raw0[SLOT_L_TH] if has_lth else None,
                    proc.q_filt[SLOT_R_TH] if has_rth else None,
                    ok_rth,
                    stand.r_raw0[SLOT_R_TH] if has_rth else None,
                    stand.y_stand_hmd,
                    stand.psi_hmd0,
                    exp_body_h,
                    stand.i0,
                )
            )
    elif SLOT_CHEST in active_set:
        q_ch = proc.q_filt[SLOT_CHEST]
        assert q_ch is not None
        psi_body0 = float(
            _nonlive_chest_psi_body0(
                q_ch,
                proc.imu_ok[SLOT_CHEST],
                stand.r_raw0[SLOT_CHEST],
                proc.hmd_quat,
                proc.hmd_ok,
                float(phi_init[SLOT_CHEST]),
                stand.psi_hmd0,
            )
        )

    # 7. UPPER ARMS: 36-pt Forearm-Sphere Closure + 36-pt Bent-Elbow Humeral Roll
    arm_by_side: list[ArmCoresetData | None] = [None, None]
    for ad in coresets.arms:
        arm_by_side[ad.side] = ad
    for side_idx, ua_k in enumerate((SLOT_L_UA, SLOT_R_UA)):
        if ua_k not in active_set:
            continue
        ad = arm_by_side[side_idx]
        if ad is not None and ad.m >= 5 and SLOT_CHEST in active_set:
            phi_ua, dy_ua = _arm_s1_sphere_and_dy(
                ad.p_hmd,
                ad.r_hmd,
                ad.p_hand,
                ad.rt_ch,
                ad.rt_ua,
                ad.w,
                ad.sign,
                float(phi_init[SLOT_CHEST]),
                psi_body0,
                l_neck_n,
                l_head_n,
                w_sh_n,
                d_sh_n,
                l_ua_n,
                grid36,
            )
            phi_init[ua_k] = phi_ua
            dy_init[ua_k] = dy_ua
        elif SLOT_CHEST in active_set:
            phi_init[ua_k] = svf_rel_yaw(SLOT_CHEST, ua_k)[0]

    # 8. Zero-phase 1.0 Hz Crit2 knee-flexion damper gain
    lower_damper_gain = compute_knee_flexion_damper_gain(proc, stand, coresets, active_set, phi_init)
    return Stage1AzimuthResult(
        psi_body0=psi_body0,
        phi_init=phi_init,
        dy_init=dy_init,
        lower_damper_gain=lower_damper_gain,
    )


# ---------------------------------------------------------------------------
# 3-Candidate Arm Wrist Target Selector (UCS:6298-6852)
# ---------------------------------------------------------------------------


def _precompute_arm_shoulder(
    p_hmd: np.ndarray,
    r_hmd: np.ndarray,
    rt_ch: np.ndarray,
    sign: float,
    l_neck_n: float,
    l_head_n: float,
    w_sh_n: float,
    ry_ch_l: np.ndarray,
    ry_ch_r: np.ndarray,
    ad: ArmCoresetData | None = None,
    s1_init: Stage1AzimuthResult | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_ch_a = _mm_batch(_mm_batch(ry_ch_l.reshape(1, 3, 3), rt_ch.reshape(-1, 3, 3)), ry_ch_r.reshape(1, 3, 3))
    rh_m = r_hmd.reshape(-1, 3, 3)
    ma = rh_m.shape[0]
    if ad is not None and ad.has_rt_hip and ad.rt_hip is not None and s1_init is not None and ma > 0:
        psi0 = float(s1_init.psi_body0)
        phi_hp = float(s1_init.phi_init[SLOT_HIP])
        ry_hp_l, ry_hp_r = np.empty(9, dtype=np.float64), np.empty(9, dtype=np.float64)
        rot_y_mat3(phi_hp, ry_hp_l, 0)
        rot_y_mat3(psi0 - phi_hp, ry_hp_r, 0)
        r_hp_a = _mm_batch(_mm_batch(ry_hp_l.reshape(1, 3, 3), ad.rt_hip.reshape(-1, 3, 3)), ry_hp_r.reshape(1, 3, 3))
        if ad.has_rt_wa and ad.rt_wa is not None:
            phi_wa = float(s1_init.phi_init[SLOT_WAIST])
            ry_wa_l, ry_wa_r = np.empty(9, dtype=np.float64), np.empty(9, dtype=np.float64)
            rot_y_mat3(phi_wa, ry_wa_l, 0)
            rot_y_mat3(psi0 - phi_wa, ry_wa_r, 0)
            r_wa_a = _mm_batch(_mm_batch(ry_wa_l.reshape(1, 3, 3), ad.rt_wa.reshape(-1, 3, 3)), ry_wa_r.reshape(1, 3, 3))
        else:
            r_rel = np.einsum("nji,njk->nik", r_hp_a, r_ch_a)
            r_wa_a = np.einsum("nij,njk->nik", r_hp_a, so3_exp_batch(0.68 * so3_log_batch(r_rel)))
        dg_arr = ad.damper_gain if (ad.damper_gain is not None and ad.damper_gain.size == ma) else np.ones(ma, dtype=np.float64)
        rh9 = np.empty(9, dtype=np.float64)
        rsl63 = np.zeros(63, dtype=np.float64)
        out4 = np.empty(4, dtype=np.float64)
        p_neck = np.empty((ma, 3), dtype=np.float64)
        col1 = np.empty((ma, 3), dtype=np.float64)
        for m in range(ma):
            rh9[:] = rh_m[m].ravel()
            rsl63[0:9] = r_hp_a[m].ravel()
            rsl63[9:18] = r_wa_a[m].ravel()
            rsl63[18:27] = r_ch_a[m].ravel()
            compute_raw_deltas_rad_njit(rh9, rsl63, out4)
            dg = float(dg_arr[m])
            dn, dc = float(out4[0]) * dg, float(out4[2]) * dg
            cn, sn, cc, sc = math.cos(dn), math.sin(dn), math.cos(dc), math.sin(dc)
            nk_y = rh_m[m, :, 1] * cn + rh_m[m, :, 2] * sn
            p_neck[m] = p_hmd[m] + l_head_n * rh_m[m, :, 2] - l_neck_n * nk_y
            col1[m] = r_ch_a[m, :, 1] * cc + r_ch_a[m, :, 2] * sc
    else:
        v_neck = _mv_batch(rh_m, np.array((0.0, -l_neck_n, l_head_n), dtype=np.float64)[None, :])
        p_neck = p_hmd + v_neck
        col1 = r_ch_a[:, :, 1]
    hw = 0.5 * sign * w_sh_n
    hs = 0.5 * sign
    col0 = r_ch_a[:, :, 0]
    p_sh0 = np.ascontiguousarray(p_neck + hw * col0, dtype=np.float64)
    r_ch_y = np.ascontiguousarray(col1, dtype=np.float64)
    r_ch_x = np.ascontiguousarray(hs * col0, dtype=np.float64)
    return p_sh0, r_ch_y, r_ch_x


def _eval_wrist_phi_grid(
    phis: np.ndarray,
    pw: np.ndarray,
    p_sh: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    w_arm: np.ndarray,
    sw: float,
    s1_phi: float,
    l_ua_n: float,
    mu_d_max: float,
) -> np.ndarray:
    cg = np.cos(phis)[:, None]
    sg = np.sin(phis)[:, None]
    dx = pw[:, 0][None, :] - (p_sh[:, 0][None, :] - (cg * u0[None, :] + sg * u2[None, :]) * l_ua_n)
    dy = pw[:, 1][None, :] - (p_sh[:, 1][None, :] - u1[None, :] * l_ua_n)
    dz = pw[:, 2][None, :] - (p_sh[:, 2][None, :] - (-sg * u0[None, :] + cg * u2[None, :]) * l_ua_n)
    dists = np.sqrt(dx * dx + dy * dy + dz * dz)
    mu_d = _seq_sum_axis(dists * w_arm[None, :], axis=1) / sw
    var_d = _seq_sum_axis(((dists - mu_d[:, None]) ** 2) * w_arm[None, :], axis=1) / sw
    p_lo = np.maximum(0.0, 0.16 - mu_d)
    p_hi = np.maximum(0.0, mu_d - mu_d_max)
    d_phi = _wrap_rad_batch(phis - s1_phi)
    return var_d + 2.0 * (p_lo * p_lo + p_hi * p_hi) + 0.002 * d_phi * d_phi


def _refine_arm_phi_for_wrist(
    pw: np.ndarray,
    p_sh0: np.ndarray,
    r_ch_y: np.ndarray,
    rt_ua_y0: np.ndarray,
    rt_ua_y1: np.ndarray,
    rt_ua_y2: np.ndarray,
    w_arm: np.ndarray,
    sw: float,
    s1_phi: float,
    d_sh_n: float,
    l_ua_n: float,
    mu_d_max: float,
    grid36: np.ndarray,
) -> float:
    p_sh = p_sh0 - d_sh_n * r_ch_y
    sc_coarse = _eval_wrist_phi_grid(grid36, pw, p_sh, rt_ua_y0, rt_ua_y1, rt_ua_y2, w_arm, sw, s1_phi, l_ua_n, mu_d_max)
    best_idx = int(np.argmin(sc_coarse))
    best_sc = float(sc_coarse[best_idx])
    best_phi = float(grid36[best_idx])

    fine_phis = _wrap_rad_batch(best_phi + np.arange(-9, 10, dtype=np.float64) * DEG_TO_RAD)
    sc_fine = _eval_wrist_phi_grid(fine_phis, pw, p_sh, rt_ua_y0, rt_ua_y1, rt_ua_y2, w_arm, sw, s1_phi, l_ua_n, mu_d_max)
    f_idx = int(np.argmin(sc_fine))
    if float(sc_fine[f_idx]) < best_sc:
        best_phi = float(fine_phis[f_idx])
    return best_phi


def _wrist_irls_gn(
    n_g: int,
    m_obs: int,
    p_sh0_a: np.ndarray,
    r_ch_y_a: np.ndarray,
    r_ch_x_a: np.ndarray,
    rt_ua_y0_a: np.ndarray,
    rt_ua_y1_a: np.ndarray,
    rt_ua_y2_a: np.ndarray,
    arm_of_obs: np.ndarray,
    pw_a: np.ndarray,
    phi_per_arm: np.ndarray,
    l_ua_n: float,
    l_la_n: float,
    d_sh_n: float,
    w_sh_n: float,
    h_y: float,
    h_z: float,
    use_unproj_ctrl: bool,
    sig_w_sh_cm: float,
) -> tuple[float, float, float, float, bool]:
    lua = l_ua_n
    lla = l_la_n
    sd = d_sh_n
    d_wsh = 0.0
    n_dim = 4 + n_g
    l_n = np.empty(n_dim * n_dim, dtype=np.float64)
    step_n = np.empty(n_dim, dtype=np.float64)
    p_sd = ((0.15 * float(m_obs)) / (4.5 * 4.5)) * 100.0 * 100.0
    p_wsh = ((0.15 * float(m_obs)) / (sig_w_sh_cm * sig_w_sh_cm)) * 100.0 * 100.0

    for it in range(20):
        cp_arm = np.cos(phi_per_arm)
        sp_arm = np.sin(phi_per_arm)
        cp_i = cp_arm[arm_of_obs]
        sp_i = sp_arm[arm_of_obs]
        ry0 = cp_i * rt_ua_y0_a + sp_i * rt_ua_y2_a
        ry1 = rt_ua_y1_a
        ry2 = -sp_i * rt_ua_y0_a + cp_i * rt_ua_y2_a

        d_eff_cur = math.hypot(lla + h_z, h_y) if use_unproj_ctrl else lla
        j1_lla = (-100.0 * (lla + h_z) / max(d_eff_cur, 1e-6)) if use_unproj_ctrl else -100.0

        vx = pw_a[:, 0] - (p_sh0_a[:, 0] + d_wsh * r_ch_x_a[:, 0] - sd * r_ch_y_a[:, 0] - lua * ry0)
        vy = pw_a[:, 1] - (p_sh0_a[:, 1] + d_wsh * r_ch_x_a[:, 1] - sd * r_ch_y_a[:, 1] - lua * ry1)
        vz = pw_a[:, 2] - (p_sh0_a[:, 2] + d_wsh * r_ch_x_a[:, 2] - sd * r_ch_y_a[:, 2] - lua * ry2)
        norm = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-6)
        ux, uy, uz = vx / norm, vy / norm, vz / norm
        res_arr = (norm - d_eff_cur) * 100.0
        abs_res = np.abs(res_arr)

        j_mat = np.zeros((m_obs, n_dim), dtype=np.float64)
        j_mat[:, 0] = (ux * ry0 + uy * ry1 + uz * ry2) * 100.0
        j_mat[:, 1] = j1_lla
        j_mat[:, 2] = (ux * r_ch_y_a[:, 0] + uy * r_ch_y_a[:, 1] + uz * r_ch_y_a[:, 2]) * 100.0
        j_mat[:, 3] = -(ux * r_ch_x_a[:, 0] + uy * r_ch_x_a[:, 1] + uz * r_ch_x_a[:, 2]) * 100.0
        j_mat[np.arange(m_obs), 4 + arm_of_obs] = lua * (ux * ry2 - uz * ry0) * 100.0

        med_abs = float(np.median(abs_res))
        scale_c = max(2.8, 2.0 * 1.4826 * med_abs)
        if it < 4:
            wt = 1.0 / np.sqrt(1.0 + (res_arr / 2.5) ** 2)
        else:
            u = res_arr / scale_c
            wt = 1.0 / (1.0 + u * u)

        h_mat = np.zeros((n_dim, n_dim), dtype=np.float64)
        g_vec = np.zeros(n_dim, dtype=np.float64)
        for a in range(n_dim):
            wja = wt * j_mat[:, a]
            g_init = (p_sd * (sd - d_sh_n)) if a == 2 else ((p_wsh * d_wsh) if a == 3 else 0.0)
            g_vec[a] = _seq_sum_1d(wja * res_arr, g_init)
            for b in range(a, n_dim):
                h_init = p_sd if (a == 2 and b == 2) else (p_wsh if (a == 3 and b == 3) else 0.0)
                val = _seq_sum_1d(wja * j_mat[:, b], h_init)
                h_mat[a, b] = val
                h_mat[b, a] = val
        for a in range(4):
            h_mat[a, a] += 1e-2
        for a in range(4, n_dim):
            h_mat[a, a] += 1.0
        if not solve_spd_cholesky(n_dim, np.ascontiguousarray(h_mat.ravel()), g_vec, step_n, l_n, 1e-12, False):
            break

        s0 = max(-0.04, min(0.04, float(step_n[0])))
        s1 = max(-0.04, min(0.04, float(step_n[1])))
        s2 = max(-0.04, min(0.04, float(step_n[2])))
        s3 = max(-0.04, min(0.04, float(step_n[3])))
        n_ua = min(0.45, max(0.15, lua - s0))
        n_la = min(0.45, max(0.15, lla - s1))
        n_sd = min(0.16, max(0.04, sd - s2))
        n_dwsh = min(0.55 - w_sh_n, max(0.22 - w_sh_n, d_wsh - s3))
        diff = max(abs(n_ua - lua), abs(n_la - lla), abs(n_sd - sd), abs(n_dwsh - d_wsh))
        lua, lla, sd, d_wsh = n_ua, n_la, n_sd, n_dwsh
        for a_idx in range(n_g):
            d_phi = max(-0.25, min(0.25, float(step_n[4 + a_idx])))
            phi_per_arm[a_idx] = float(wrap_rad(float(phi_per_arm[a_idx]) - d_phi))
            diff = max(diff, abs(d_phi) * 0.25)
        if diff < 1e-5:
            break

    cp_i = np.cos(phi_per_arm)[arm_of_obs]
    sp_i = np.sin(phi_per_arm)[arm_of_obs]
    ry0 = cp_i * rt_ua_y0_a + sp_i * rt_ua_y2_a
    ry1 = rt_ua_y1_a
    ry2 = -sp_i * rt_ua_y0_a + cp_i * rt_ua_y2_a

    d_eff_fin = math.hypot(lla + h_z, h_y) if use_unproj_ctrl else lla
    j1_fin = (-100.0 * (lla + h_z) / max(d_eff_fin, 1e-6)) if use_unproj_ctrl else -100.0
    vx = pw_a[:, 0] - (p_sh0_a[:, 0] + d_wsh * r_ch_x_a[:, 0] - sd * r_ch_y_a[:, 0] - lua * ry0)
    vy = pw_a[:, 1] - (p_sh0_a[:, 1] + d_wsh * r_ch_x_a[:, 1] - sd * r_ch_y_a[:, 1] - lua * ry1)
    vz = pw_a[:, 2] - (p_sh0_a[:, 2] + d_wsh * r_ch_x_a[:, 2] - sd * r_ch_y_a[:, 2] - lua * ry2)
    norm = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-6)
    res_arr = (norm - d_eff_fin) * 100.0
    abs_res = np.abs(res_arr)
    dot_ua = (vx * ry0 + vy * ry1 + vz * ry2) / norm
    flex_deg = np.arccos(np.clip(-dot_ua, -1.0, 1.0)) * RAD_TO_DEG
    bent_cnt = int(np.count_nonzero((flex_deg >= 65.0) & (flex_deg <= 135.0)))
    j0 = dot_ua * 100.0
    g00 = _seq_sum_1d(j0 * j0)
    g01 = _seq_sum_1d(j0 * j1_fin)
    g11 = _seq_sum_1d(np.full(m_obs, j1_fin * j1_fin, dtype=np.float64))

    inv_m = 1.0 / float(max(m_obs, 1))
    m00, m01, m11 = g00 * inv_m, g01 * inv_m, g11 * inv_m
    tr = m00 + m11
    df = m00 - m11
    disc = math.sqrt(max(0.0, df * df + 4.0 * m01 * m01))
    sv0 = math.sqrt(max(0.0, 0.5 * (tr + disc)))
    sv1 = math.sqrt(max(0.0, 0.5 * (tr - disc)))
    cond = (sv0 / sv1) if sv1 > 1e-6 else 999.0

    med_abs = float(np.median(abs_res))
    inlier_cut = max(6.0, 3.0 * med_abs)
    inl = abs_res <= inlier_cut
    in_cnt = int(np.count_nonzero(inl))
    if in_cnt > 0:
        rms_in_cm = math.sqrt(_seq_sum_1d(res_arr[inl] ** 2) / float(in_cnt))
    else:
        rms_in_cm = math.sqrt(_seq_sum_1d(res_arr ** 2) * inv_m)
    sv_ok_cond = cond if (sv1 >= 12.0 and cond <= 12.0) else (1000.0 + cond)
    floor_bent = 8 if n_g >= 2 else 6
    cap_bent = 12 if n_g >= 2 else 6
    req_bent = min(cap_bent, max(floor_bent, int(math.ceil(0.10 * m_obs))))
    return lua, lla, rms_in_cm, sv_ok_cond, bent_cnt >= req_bent


def _refresh_arm_dy(
    p_hand: np.ndarray,
    p_sh0: np.ndarray,
    r_ch_y: np.ndarray,
    rt_ua: np.ndarray,
    w_arm: np.ndarray,
    d_sh_n: float,
    winner_lua: float,
    phi_ua: float,
    psi_body0: float,
    cur_dy: float,
    grid36: np.ndarray,
) -> float:
    p_sh = p_sh0 - d_sh_n * r_ch_y
    return _search_arm_dy_grid36(p_hand, p_sh, rt_ua, w_arm, winner_lua, phi_ua, psi_body0, cur_dy, grid36)


def resolve_arm_wrist_targets(
    coresets: Stage2CoresetResult,
    s1_init: Stage1AzimuthResult,
    cfg: SolveConfig,
) -> None:
    """3-candidate wrist selector updating ad.p_hand / ad.uses_wrist_pos / s1_init in place (UCS:6298-6852)."""
    for ad in coresets.arms:
        ad.uses_wrist_pos = False
    if not coresets.arms:
        return

    bones_n = np.asarray(cfg.initial_bone_lengths_m, dtype=np.float64).ravel()

    def _bone(idx: int, default: float) -> float:
        return float(bones_n[idx]) if idx < bones_n.size else default

    l_head_n = _bone(BONE_HEAD, 0.10)
    l_neck_n = _bone(BONE_NECK, 0.10)
    w_sh_n = _bone(BONE_SHOULDERS_WIDTH, 0.35)
    d_sh_n = _bone(BONE_SHOULDERS_DISTANCE, 0.08)
    l_ua_n = min(0.44, max(0.16, _bone(BONE_UPPER_ARM, 0.26)))
    l_la_n = min(0.44, max(0.16, _bone(BONE_LOWER_ARM, 0.26)))
    h_y = float(cfg.hand_offset_y)
    h_z = float(cfg.hand_offset_z)
    if abs(h_z) <= 1e-6 and abs(h_y) <= 1e-6:
        for ad in coresets.arms:
            ad.uses_wrist_pos = True
        return

    psi_body0 = float(s1_init.psi_body0)
    phi_ch = float(s1_init.phi_init[SLOT_CHEST])
    ry_ch_l = np.empty(9, dtype=np.float64)
    ry_ch_r = np.empty(9, dtype=np.float64)
    rot_y_mat3(phi_ch, ry_ch_l, 0)
    rot_y_mat3(psi_body0 - phi_ch, ry_ch_r, 0)
    grid36 = -math.pi + _TWO_PI * np.arange(36, dtype=np.float64) / 36.0
    sig_w_sh_cm = 0.25 if is_custom_calibrated_shoulders_width(cfg.prior_status, w_sh_n) else 7.0

    def is_geom_valid(c: tuple[float, float, float, float, bool, list[np.ndarray], np.ndarray]) -> bool:
        lua, lla, rms_in_cm, _, _, _, phi_arr = c
        return (
            math.isfinite(rms_in_cm)
            and math.isfinite(lua)
            and math.isfinite(lla)
            and bool(np.all(np.isfinite(phi_arr)))
            and rms_in_cm <= 4.0
            and (0.152 <= lua <= 0.448)
            and (0.152 <= lla <= 0.448)
        )

    def is_valid(c: tuple[float, float, float, float, bool, list[np.ndarray], np.ndarray]) -> bool:
        return is_geom_valid(c) and (c[3] < 1000.0) and c[4]

    rot_arms = [ad for ad in coresets.arms if ad.m >= 6 and ad.hand_rot_usable and ad.r_hand is not None and ad.need_reset is not None]
    arm_groups: list[list[ArmCoresetData]] = []
    if len(rot_arms) >= 2:
        arm_groups.append(rot_arms)
        for ad in coresets.arms:
            if ad.m >= 6 and ad not in rot_arms:
                arm_groups.append([ad])
    else:
        for ad in coresets.arms:
            if ad.m >= 6:
                arm_groups.append([ad])

    for group in arm_groups:
        n_g = len(group)
        total_m = sum(ad.m for ad in group)
        if total_m < 6:
            continue
        has_rot = all((ad.hand_rot_usable and ad.r_hand is not None and ad.need_reset is not None) for ad in group)

        p_sh0_per: list[np.ndarray] = []
        r_ch_y_per: list[np.ndarray] = []
        r_ch_x_per: list[np.ndarray] = []
        rt_ua_y0_per: list[np.ndarray] = []
        rt_ua_y1_per: list[np.ndarray] = []
        rt_ua_y2_per: list[np.ndarray] = []
        sw_per: list[float] = []
        s1_phi_per: list[float] = []
        for ad in group:
            p_sh0, r_ch_y, r_ch_x = _precompute_arm_shoulder(
                ad.p_hmd, ad.r_hmd, ad.rt_ch, ad.sign, l_neck_n, l_head_n, w_sh_n, ry_ch_l, ry_ch_r,
                ad=ad, s1_init=s1_init,
            )
            p_sh0_per.append(p_sh0)
            r_ch_y_per.append(r_ch_y)
            r_ch_x_per.append(r_ch_x)
            rt_ua_y0_per.append(np.ascontiguousarray(ad.rt_ua[:, 1], dtype=np.float64))
            rt_ua_y1_per.append(np.ascontiguousarray(ad.rt_ua[:, 4], dtype=np.float64))
            rt_ua_y2_per.append(np.ascontiguousarray(ad.rt_ua[:, 7], dtype=np.float64))
            sw_per.append(float(np.sum(ad.w)) + 1e-9)
            s1_phi_per.append(float(s1_init.phi_init[ad.slot]))

        p_sh0_a = np.ascontiguousarray(np.concatenate(p_sh0_per, axis=0), dtype=np.float64)
        r_ch_y_a = np.ascontiguousarray(np.concatenate(r_ch_y_per, axis=0), dtype=np.float64)
        r_ch_x_a = np.ascontiguousarray(np.concatenate(r_ch_x_per, axis=0), dtype=np.float64)
        rt_ua_y0_a = np.ascontiguousarray(np.concatenate(rt_ua_y0_per, axis=0), dtype=np.float64)
        rt_ua_y1_a = np.ascontiguousarray(np.concatenate(rt_ua_y1_per, axis=0), dtype=np.float64)
        rt_ua_y2_a = np.ascontiguousarray(np.concatenate(rt_ua_y2_per, axis=0), dtype=np.float64)
        arm_of_obs = np.concatenate([np.full(ad.m, a_idx, dtype=np.int32) for a_idx, ad in enumerate(group)])

        def eval_cand(
            flip_expected_z: bool, use_optical_zero: bool, use_unproj_ctrl: bool = False
        ) -> tuple[float, float, float, float, bool, list[np.ndarray], np.ndarray]:
            pw_per: list[np.ndarray] = []
            phi_per = np.empty(n_g, dtype=np.float64)
            mu_d_max = 0.62 if use_unproj_ctrl else 0.50
            for a_idx, ad in enumerate(group):
                if use_optical_zero or use_unproj_ctrl or ad.r_hand is None or ad.need_reset is None:
                    pw = ad.p_hand.copy()
                else:
                    use_neg_z = (~ad.need_reset) if flip_expected_z else ad.need_reset
                    oz = np.where(use_neg_z, -h_z, h_z)
                    rh = ad.r_hand
                    pw = np.empty_like(ad.p_hand)
                    pw[:, 0] = ad.p_hand[:, 0] + rh[:, 1] * h_y + rh[:, 2] * oz
                    pw[:, 1] = ad.p_hand[:, 1] + rh[:, 4] * h_y + rh[:, 5] * oz
                    pw[:, 2] = ad.p_hand[:, 2] + rh[:, 7] * h_y + rh[:, 8] * oz
                pw_per.append(pw)
                phi_per[a_idx] = _refine_arm_phi_for_wrist(
                    pw,
                    p_sh0_per[a_idx],
                    r_ch_y_per[a_idx],
                    rt_ua_y0_per[a_idx],
                    rt_ua_y1_per[a_idx],
                    rt_ua_y2_per[a_idx],
                    ad.w,
                    sw_per[a_idx],
                    s1_phi_per[a_idx],
                    d_sh_n,
                    l_ua_n,
                    mu_d_max,
                    grid36,
                )
            pw_a = np.ascontiguousarray(np.concatenate(pw_per, axis=0), dtype=np.float64)
            lua, lla, rms_in_cm, sv_ok_cond, flex_ok = _wrist_irls_gn(
                n_g,
                total_m,
                p_sh0_a,
                r_ch_y_a,
                r_ch_x_a,
                rt_ua_y0_a,
                rt_ua_y1_a,
                rt_ua_y2_a,
                arm_of_obs,
                pw_a,
                phi_per,
                l_ua_n,
                l_la_n,
                d_sh_n,
                w_sh_n,
                h_y,
                h_z,
                use_unproj_ctrl,
                sig_w_sh_cm,
            )
            return float(lua), float(lla), float(rms_in_cm), float(sv_ok_cond), bool(flex_ok), pw_per, phi_per

        picked_ctrl_with_rot = False
        picked_flip_z = False
        if not has_rot:
            cand_opt = eval_cand(False, True, False)
            cand_ctrl = eval_cand(False, False, True)
            opt_ratio = cand_opt[1] / max(cand_opt[0], 1e-6)
            ctrl_ratio = cand_ctrl[1] / max(cand_ctrl[0], 1e-6)
            pick_opt = (
                is_geom_valid(cand_opt)
                and (0.55 <= opt_ratio <= 1.25)
                and (
                    (not is_geom_valid(cand_ctrl))
                    or ((not (0.65 <= ctrl_ratio <= 1.25)) and cand_opt[2] <= cand_ctrl[2] + 0.3)
                    or (cand_opt[2] + 0.25 < cand_ctrl[2])
                )
            )
            if not pick_opt:
                continue
            winner = cand_opt
        else:
            cand_exp = eval_cand(False, False, False)
            cand_flip = eval_cand(True, False, False)
            exp_ratio = cand_exp[1] / max(cand_exp[0], 1e-6)
            flip_ratio = cand_flip[1] / max(cand_flip[0], 1e-6)
            pick_flip = (
                is_geom_valid(cand_flip)
                and (0.65 <= flip_ratio <= 1.25)
                and (
                    (not is_geom_valid(cand_exp))
                    or ((not (0.60 <= exp_ratio <= 1.25)) and cand_flip[2] <= cand_exp[2] + 0.3)
                    or (cand_flip[2] + 0.25 < cand_exp[2])
                )
            )
            best_ctrl = cand_flip if pick_flip else cand_exp
            cand_opt = eval_cand(False, True, False)
            ctrl_ratio = best_ctrl[1] / max(best_ctrl[0], 1e-6)
            opt_ratio = cand_opt[1] / max(cand_opt[0], 1e-6)
            if not is_geom_valid(best_ctrl):
                winner = cand_opt if (is_valid(cand_opt) or cand_opt[2] + 0.5 < best_ctrl[2]) else best_ctrl
            else:
                pick_opt = (
                    is_valid(cand_opt)
                    and (0.55 <= opt_ratio <= 1.25)
                    and (
                        ((not (0.68 <= ctrl_ratio <= 1.18)) and cand_opt[2] <= best_ctrl[2] + 0.3)
                        or (cand_opt[2] + 0.8 < best_ctrl[2])
                        or (best_ctrl[2] > 1.0 and cand_opt[2] < 0.6 * best_ctrl[2])
                    )
                )
                winner = cand_opt if pick_opt else best_ctrl
            if winner is best_ctrl:
                picked_ctrl_with_rot = True
                picked_flip_z = bool(pick_flip)

        if not is_geom_valid(winner):
            continue
        if not all(bool(np.all(np.isfinite(pw))) for pw in winner[5]):
            continue

        # Hardware-agnostic ergonomic grip-direction refinement for handheld VR controllers:
        # controllers with angled pistol grips (e.g. Quest Pro/2/3, Index) pitch +20..35 deg
        # relative to the Vive-wand (0, +h_y, -h_z) axis, shifting T-pose wrists downward.
        # Estimate the mirror-symmetric controller-frame forearm direction from winner's rough
        # elbow kinematics and validate through the same IRLS-GN geometry gate.
        d_hand = math.hypot(h_y, h_z)
        if picked_ctrl_with_rot and d_hand > 1e-4:
            sum_u = np.zeros(3, dtype=np.float64)
            w_lua_init = float(winner[0])
            for a_idx, ad in enumerate(group):
                if ad.r_hand is None or ad.need_reset is None:
                    continue
                phi_u = float(winner[6][a_idx])
                cp, sp = math.cos(phi_u), math.sin(phi_u)
                ry0 = cp * rt_ua_y0_per[a_idx] + sp * rt_ua_y2_per[a_idx]
                ry1 = rt_ua_y1_per[a_idx]
                ry2 = -sp * rt_ua_y0_per[a_idx] + cp * rt_ua_y2_per[a_idx]
                p_sh = p_sh0_per[a_idx] - d_sh_n * r_ch_y_per[a_idx]
                vx = (p_sh[:, 0] - w_lua_init * ry0) - ad.p_hand[:, 0]
                vy = (p_sh[:, 1] - w_lua_init * ry1) - ad.p_hand[:, 1]
                vz = (p_sh[:, 2] - w_lua_init * ry2) - ad.p_hand[:, 2]
                vn = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-6)
                ux, uy, uz = vx / vn, vy / vn, vz / vn
                rh = ad.r_hand
                lx = rh[:, 0] * ux + rh[:, 3] * uy + rh[:, 6] * uz
                ly = rh[:, 1] * ux + rh[:, 4] * uy + rh[:, 7] * uz
                lz = rh[:, 2] * ux + rh[:, 5] * uy + rh[:, 8] * uz
                use_neg_z = (~ad.need_reset) if picked_flip_z else ad.need_reset
                sgn_z = np.where(use_neg_z, 1.0, -1.0)
                wa = ad.w
                sum_u[0] += float(np.sum((-ad.sign * lx) * wa))
                sum_u[1] += float(np.sum(ly * wa))
                sum_u[2] += float(np.sum((sgn_z * lz) * wa))
            unorm = float(np.linalg.norm(sum_u))
            if unorm > 1e-6:
                c_hat = sum_u / unorm
                nom_dir = np.array((0.0, h_y / d_hand, -h_z / d_hand), dtype=np.float64)
                cos_ang = float(np.clip(np.dot(c_hat, nom_dir), -1.0, 1.0))
                ang_deg = math.degrees(math.acos(cos_ang))
                if 5.0 <= ang_deg <= 40.0 and c_hat[2] < -0.35:
                    pw_adpt: list[np.ndarray] = []
                    phi_adpt = np.empty(n_g, dtype=np.float64)
                    for a_idx, ad in enumerate(group):
                        rh = ad.r_hand
                        use_neg_z = (~ad.need_reset) if picked_flip_z else ad.need_reset
                        ox = -ad.sign * float(c_hat[0]) * d_hand
                        oy = float(c_hat[1]) * d_hand
                        oz = np.where(use_neg_z, float(c_hat[2]) * d_hand, -float(c_hat[2]) * d_hand)
                        pw = np.empty_like(ad.p_hand)
                        pw[:, 0] = ad.p_hand[:, 0] + rh[:, 0] * ox + rh[:, 1] * oy + rh[:, 2] * oz
                        pw[:, 1] = ad.p_hand[:, 1] + rh[:, 3] * ox + rh[:, 4] * oy + rh[:, 5] * oz
                        pw[:, 2] = ad.p_hand[:, 2] + rh[:, 6] * ox + rh[:, 7] * oy + rh[:, 8] * oz
                        pw_adpt.append(pw)
                        phi_adpt[a_idx] = _refine_arm_phi_for_wrist(
                            pw,
                            p_sh0_per[a_idx],
                            r_ch_y_per[a_idx],
                            rt_ua_y0_per[a_idx],
                            rt_ua_y1_per[a_idx],
                            rt_ua_y2_per[a_idx],
                            ad.w,
                            sw_per[a_idx],
                            s1_phi_per[a_idx],
                            d_sh_n,
                            l_ua_n,
                            0.50,
                            grid36,
                        )
                    pw_adpt_a = np.ascontiguousarray(np.concatenate(pw_adpt, axis=0), dtype=np.float64)
                    lua_a, lla_a, rms_a, sv_a, fl_a = _wrist_irls_gn(
                        n_g,
                        total_m,
                        p_sh0_a,
                        r_ch_y_a,
                        r_ch_x_a,
                        rt_ua_y0_a,
                        rt_ua_y1_a,
                        rt_ua_y2_a,
                        arm_of_obs,
                        pw_adpt_a,
                        phi_adpt,
                        l_ua_n,
                        l_la_n,
                        d_sh_n,
                        w_sh_n,
                        h_y,
                        h_z,
                        False,
                        sig_w_sh_cm,
                    )
                    cand_adpt = (float(lua_a), float(lla_a), float(rms_a), float(sv_a), bool(fl_a), pw_adpt, phi_adpt)
                    adpt_ratio = cand_adpt[1] / max(cand_adpt[0], 1e-6)
                    if (
                        (is_valid(cand_adpt) if is_valid(winner) else is_geom_valid(cand_adpt))
                        and (0.62 <= adpt_ratio <= 1.25)
                        and (cand_adpt[2] < winner[2] - 1e-4)
                        and all(bool(np.all(np.isfinite(pw))) for pw in cand_adpt[5])
                    ):
                        winner = cand_adpt

        winner_lua = winner[0]
        for a_idx, ad in enumerate(group):
            ad.p_hand[:, :] = winner[5][a_idx]
            ad.uses_wrist_pos = True
            phi_ua = float(winner[6][a_idx])
            s1_init.phi_init[ad.slot] = phi_ua
            s1_init.dy_init[ad.slot] = _refresh_arm_dy(
                ad.p_hand,
                p_sh0_per[a_idx],
                r_ch_y_per[a_idx],
                ad.rt_ua,
                ad.w,
                d_sh_n,
                winner_lua,
                phi_ua,
                psi_body0,
                float(s1_init.dy_init[ad.slot]),
                grid36,
            )


# ---------------------------------------------------------------------------
# End-to-End Stage 0-2 Orchestrator (UCS:12092-12145)
# ---------------------------------------------------------------------------


def compute_torso_yaw_travel_deg(proc: PreprocessedCapture) -> float:
    """Accumulate cumulative world-Y torso yaw travel (deg) from CHEST -> HIP -> WAIST -> HMD."""
    n = int(proc.n)
    if n < 2:
        return 0.0
    w_arr: np.ndarray | None = None
    ok_arr: np.ndarray | None = None
    for sl in (SLOT_CHEST, SLOT_HIP, SLOT_WAIST):
        if proc.w_filt[sl] is not None and proc.imu_ok[sl] is not None:
            w_arr = proc.w_filt[sl]
            ok_arr = proc.imu_ok[sl]
            break
    if w_arr is None:
        w_arr = proc.hmd_w
        ok_arr = proc.hmd_ok
    if w_arr is None or ok_arr is None:
        return 0.0
    dt_arr = np.diff(proc.t_sec)
    valid = ok_arr[:-1] & ok_arr[1:] & np.isfinite(dt_arr) & (dt_arr > 0.0) & (dt_arr <= 0.15)
    wy = w_arr[1:, 1]
    valid = valid & np.isfinite(wy)
    if not np.any(valid):
        return 0.0
    return float(np.sum(np.abs(wy[valid]) * dt_arr[valid]) * RAD_TO_DEG)


def run_stages_0_to_2(
    cap: CaptureInput,
    cfg: SolveConfig,
    *,
    release_proc: bool = True,
) -> Stage0To2Output | None:
    """Execute UnifiedCalibrationSolver Stages 0A -> 0B -> 1A -> 1B -> 2 -> 1C -> Wrist in exact Kotlin order."""
    proc: PreprocessedCapture | None = None
    try:
        proc = preprocess_capture(cap, cfg)
        if proc is None:
            return None

        pol_mode = cfg.polarity_mode if cfg.enable_o24_polarity_check else "off"
        pol = detect_and_handle_accel_polarity(proc, pol_mode, cfg.pacer)

        stand = select_stand_anchor(proc, cfg.stand_anchor)

        role = verify_and_reassign_roles(
            proc=proc,
            stand=stand,
            quarantined=pol.quarantined_for_solver,
            enable=cfg.enable_role_verification,
            blind_mode=cfg.blind_unassigned_mode,
            pacer=cfg.pacer,
        )
        if role.swapped:
            apply_role_permutation_in_place(proc, stand, pol, role.perm_to_canonical)

        coresets = build_chain_coresets(proc, stand, cfg.uniform_sampling, cfg.pacer)

        s1_init = global_s1_azimuth_init(proc, stand, coresets, pol.quarantined_for_solver, cfg)

        active_slots = proc.active_slots.copy()
        slot_is_imu = proc.slot_is_imu.copy()
        slot_has_accel = proc.slot_has_accel.copy()
        raw_idx_for_slot = proc.raw_idx_for_slot.copy()
        dur_sec = max(float(proc.t_sec[proc.n - 1] - proc.t_sec[0]), proc.dt)
        t_start_sec = float(proc.t_sec[0])
        t_end_sec = float(proc.t_sec[proc.n - 1])
        splice_break_times = proc.splice_break_times.copy()
        torso_yaw_travel_deg = compute_torso_yaw_travel_deg(proc)

        if release_proc:
            proc.release()
            proc = None

        if coresets.arms:
            resolve_arm_wrist_targets(coresets, s1_init, cfg)

        post_fault_mask = 0
        post_quarantined_mask = 0
        post_evaluated_mask = 0
        pol_eval = int(pol.evaluated_mask)
        for k in active_slots:
            ki = int(k)
            is_q = bool(pol.quarantined_for_solver[ki])
            if int(pol.o24_idx[ki]) != O24_IDX_IDENTITY or is_q:
                post_fault_mask |= 1 << ki
            if is_q:
                post_quarantined_mask |= 1 << ki
            if (pol_eval & (1 << ki)) != 0:
                post_evaluated_mask |= 1 << ki

        return Stage0To2Output(
            active_slots=active_slots,
            slot_is_imu=slot_is_imu,
            slot_has_accel=slot_has_accel,
            raw_idx_for_slot=raw_idx_for_slot,
            dur_sec=dur_sec,
            t_start_sec=t_start_sec,
            t_end_sec=t_end_sec,
            splice_break_times=splice_break_times,
            post_fault_mask=post_fault_mask,
            pol=pol,
            stand=stand,
            role=role,
            coresets=coresets,
            s1_init=s1_init,
            proc=proc,
            post_quarantined_mask=post_quarantined_mask,
            post_evaluated_mask=post_evaluated_mask,
            torso_yaw_travel_deg=torso_yaw_travel_deg,
        )
    finally:
        if release_proc and proc is not None:
            proc.release()


__all__ = [
    "Stage0To2Output",
    "TridiagVarPro",
    "active_tree_edges",
    "apply_role_permutation_in_place",
    "build_chain_coresets",
    "build_lower_valid_imu_mask",
    "compute_knee_flexion_damper_gain",
    "compute_planted_and_rocker_rates",
    "compute_stance_episodes",
    "compute_torso_yaw_travel_deg",
    "detect_and_handle_accel_polarity",
    "fps_white_balls",
    "global_s1_azimuth_init",
    "hinge_axis_residual",
    "mask_per_slot_startup_identity_prefix",
    "omega_world_from_quats",
    "pair_accel_fit_fast",
    "percentile_copy",
    "preprocess_capture",
    "resolve_arm_wrist_targets",
    "rolling_mean_same",
    "run_stages_0_to_2",
    "select_excited_indices",
    "select_stand_anchor",
    "slice_hmd_k_and_a",
    "slice_slot_matrices_and_k",
    "tridiag_varpro_eval_cost_xz",
    "tridiag_varpro_factor",
    "tridiag_varpro_solve_xz",
    "uniform_grad",
    "verify_and_reassign_roles",
    "zero_phase_filter_chunks",
]
