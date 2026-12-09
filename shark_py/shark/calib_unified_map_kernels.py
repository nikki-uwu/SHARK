"""Compiled K5 hot-loop kernels for Wave 3 Unified Lie-Group MAP Bundle Adjustment.

Contains read-only NamedTuple problem containers (MapLayout, MapData, MapPriors, MapProblem),
outer-loop IRLS state (FrozenWeights), and compiled @njit(nogil=True, cache=True) MAP residual,
box-LM, central-difference Jacobian/Hessian, and Z_2 deviance kernels.

Pure ASCII. Never uses parallel=True, fastmath, or jitclass.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from shark_py.shark.analytical_smooth_spine import compute_raw_deltas_rad_njit
from shark_py.shark.calib_unified_types import (
    BIT_ALL,
    BIT_PRIOR,
    BIT_R1,
    BIT_R236,
    BIT_R4,
    BIT_R5,
    DEFAULT_R8_ARM_USE_PSEUDO_HUBER,
    MAX_BODY_SLOTS,
    PRIOR_ANKLE_RATIO,
    PRIOR_ANKLE_SIGMA,
    PRIOR_CRURAL_RATIO,
    PRIOR_CRURAL_SIGMA,
    PRIOR_D_SH_RATIO,
    PRIOR_D_SH_SIGMA,
    PRIOR_EYE_HEIGHT_M,
    PRIOR_EYE_HEIGHT_SIGMA_M,
    PRIOR_HIP_RATIO,
    PRIOR_HIP_SIGMA,
    PRIOR_LA_RATIO,
    PRIOR_LA_SIGMA,
    PRIOR_NECK_RATIO,
    PRIOR_NECK_SIGMA,
    PRIOR_SPINE_RATIO,
    PRIOR_SPINE_SIGMA,
    PRIOR_THIGH_RATIO,
    PRIOR_THIGH_SIGMA,
    PRIOR_TIBIA_RATIO,
    PRIOR_TIBIA_SIGMA,
    PRIOR_UA_RATIO,
    PRIOR_UA_SIGMA,
    PRIOR_W_HIP_RATIO,
    PRIOR_W_HIP_SIGMA,
    PRIOR_W_SH_RATIO,
    ARM_KSTA_PRIOR_MU,
    ARM_KSTA_PRIOR_SIG,
    PRIOR_W_SH_SIGMA,
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_HMD,
    SLOT_L_FOOT,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_L_UA,
    SLOT_R_FOOT,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_R_UA,
    SLOT_WAIST,
    STAGE_ALL,
    STAGE_ARM,
    STAGE_BODY,
    TridiagVarPro,
    pseudo_huber_residual,
    student_t1_residual,
    tridiag_varpro_solve_xz,
)
from shark_py.shark.ik_math import (
    rot_y_mat3,
    so3_exp,
    so3_log,
    solve_spd_cholesky,
    wrap_rad,
)


# ---------------------------------------------------------------------------
# Immutable Problem Containers & Outer-Loop FrozenWeights
# ---------------------------------------------------------------------------


class MapLayout(NamedTuple):
    """Read-only parameter layout, residual block offsets, and sparsity masks."""

    k: int
    p_dim: int
    n_data: int
    n_tot: int
    n_knots: int
    n_free_k: int
    n_drift_slots: int
    n_svf_edges: int
    n_arms: int
    m_h: int
    m_l: int
    m_s: int
    solve_bones: bool
    has_waist: bool
    enable_drift: bool
    has_leg_l: bool
    has_leg_r: bool
    has_foot_l: bool
    has_foot_r: bool
    has_hip_width_r5: bool
    idx_floor: int
    idx_psi0: int
    idx_w6t: int
    idx_arm_ksta: int
    phi_start: int
    dy_start: int
    dxz_start: int
    u_edges_start: int
    drift_start: int
    r1_start: int
    r1_len: int
    r236_start: int
    r236_len: int
    r4_start: int
    r4_len: int
    r5_start: int
    r5_len: int
    active_slots: np.ndarray  # (k,) int32
    slot_pos: np.ndarray  # (11,) int32
    drift_slot_index: np.ndarray  # (k,) int32
    param_mask: np.ndarray  # (p_dim,) int32
    is_arm_param: np.ndarray  # (p_dim,) bool
    svf_edge_p: np.ndarray  # (n_svf_edges,) int32
    svf_edge_c: np.ndarray  # (n_svf_edges,) int32
    svf_edge_is_arm: np.ndarray  # (n_svf_edges,) bool
    arm_svf_slot_mask: int
    has_hmd_arm_svf_edge: bool
    block_starts: np.ndarray  # (5,) int32
    block_lens: np.ndarray  # (5,) int32
    block_bits: np.ndarray  # (5,) int32


class MapData(NamedTuple):
    """Read-only coreset array views in (..., 3) / (..., 3, 3) layout and spline bases."""

    head_w: np.ndarray  # (m_h,)
    p_hmd_head: np.ndarray  # (m_h, 3)
    r_hmd_head: np.ndarray  # (m_h, 3, 3)
    head_ep_offsets: np.ndarray  # (n_ep + 1,) int32
    head_ep_indices: np.ndarray  # (m_h,) int32
    has_rt_head: np.ndarray  # (11,) bool
    rt_head: np.ndarray  # (11, m_h, 3, 3)
    b_h: np.ndarray  # (m_h, n_free_k)
    lower_t: np.ndarray  # (m_l,)
    sqrt_lower_w: np.ndarray  # (m_l,)
    sqrt_w_sp_l: np.ndarray  # (m_l,)
    sqrt_w_sp_r: np.ndarray  # (m_l,)
    r3_weight_common: np.ndarray  # (m_l,)
    r3_frac_l: np.ndarray  # (m_l,)
    p_hmd_lower: np.ndarray  # (m_l, 3)
    r_hmd_lower: np.ndarray  # (m_l, 3, 3)
    has_rt_lower: np.ndarray  # (11,) bool
    rt_lower: np.ndarray  # (11, m_l, 3, 3)
    has_w_lower: np.ndarray  # (11,) bool
    w_lower: np.ndarray  # (11, m_l, 3)
    lower_damper_gain: np.ndarray  # (m_l,)
    b_l: np.ndarray  # (m_l, n_free_k)
    foot_l: TridiagVarPro
    foot_r: TridiagVarPro
    arm_offsets: np.ndarray  # (n_arms + 1,) int32
    arm_slots: np.ndarray  # (n_arms,) int32
    arm_signs: np.ndarray  # (n_arms,)
    arm_uses_wrist: np.ndarray  # (n_arms,) bool
    arm_p_hmd: np.ndarray  # (tot_arm, 3)
    arm_r_hmd: np.ndarray  # (tot_arm, 3, 3)
    arm_p_hand: np.ndarray  # (tot_arm, 3)
    arm_rt_ch: np.ndarray  # (tot_arm, 3, 3)
    arm_rt_ua: np.ndarray  # (tot_arm, 3, 3)
    arm_has_hip: np.ndarray  # (n_arms,) bool
    arm_has_wa: np.ndarray  # (n_arms,) bool
    arm_rt_hip: np.ndarray  # (tot_arm, 3, 3)
    arm_rt_wa: np.ndarray  # (tot_arm, 3, 3)
    arm_damper_gain: np.ndarray  # (tot_arm,)
    arm_b: np.ndarray  # (tot_arm, n_free_k)
    arm_sqrt_w: np.ndarray  # (tot_arm,)
    inv_sig_arm_dist: np.ndarray  # (n_arms,)
    inv_sig_arm_orth: np.ndarray  # (n_arms,)
    inv_sig_arm_fwd: np.ndarray  # (n_arms,)
    hand_offset_y: float
    hand_offset_z: float
    a_hmd_svf: np.ndarray  # (m_s, 3)
    k_hmd_svf: np.ndarray  # (m_s, 3, 3)
    has_a_svf: np.ndarray  # (11,) bool
    a_svf: np.ndarray  # (11, m_s, 3)
    has_kt_svf: np.ndarray  # (11,) bool
    kt_svf: np.ndarray  # (11, m_s, 3, 3)
    b_s: np.ndarray  # (m_s, n_free_k)
    sw_s: np.ndarray  # (m_s,)


class MapPriors(NamedTuple):
    """Read-only anatomical, mount, Card-6 torso, R8 drift priors, and box bounds."""

    fixed_bone_lengths: bool
    use_calibrated_fixed_ratios: bool
    has_fixed_bones_ref: bool
    fixed_bones_ref: np.ndarray  # (13,)
    bones_fixed_vec: np.ndarray  # (13,)
    fixed_height_ref: float
    l_head_ref: float
    sig_head: float
    calibrated_w_sh_m: float
    y_ref_kin: float
    psi_body0_init: float
    phi_init: np.ndarray  # (11,)
    sig_dy_arr: np.ndarray  # (k,)
    sig_dx_arr: np.ndarray  # (k,)
    sig_dz_arr: np.ndarray  # (k,)
    knot_t: np.ndarray  # (n_knots,)
    free_cols: np.ndarray  # (n_free_k,) int32
    drift_knot_dt: np.ndarray  # (max(0, n_knots - 1),)
    drift_is_break: np.ndarray  # (max(0, n_knots - 1),) bool
    drift_inv_sig_bias: float
    drift_inv_q_bi: float
    drift_inv_sig_jump: float
    r8_use_pseudo_huber: bool
    r8_pseudo_huber_d: float
    torso_dy_coh_pairs: np.ndarray  # (n_tp, 2) int32
    leg_dy_coh_slots: np.ndarray  # (n_lg,) int32
    n_torso_twist_pairs: int
    has_chest_sag_roll: bool
    n_spine_copl_slots: int
    inv_copl_sig: float
    twist_norm_inv: float
    sag_roll_norm_inv: float
    copl_norm_inv: np.ndarray  # (2,)
    first_splice_break_map: float
    u_edge_prior: np.ndarray  # (3 * n_u_vecs,) float64
    lb: np.ndarray  # (p_dim,)
    ub: np.ndarray  # (p_dim,)
    r8_arm_use_pseudo_huber: bool = DEFAULT_R8_ARM_USE_PSEUDO_HUBER


class MapProblem(NamedTuple):
    """Immutable MAP problem definition passed to K5 kernels."""

    layout: MapLayout
    data: MapData
    priors: MapPriors


class FrozenWeights(NamedTuple):
    """Mutable outer-loop frozen weights updated strictly outside LM runs."""

    r3_roll_scale: np.ndarray  # (m_l,)
    sw_kn: np.ndarray  # (2, m_l)
    inv_sig_r6z: np.ndarray  # (2, m_l)
    inv_sig_r6tw: np.ndarray  # (2, m_l)
    sw_ank: np.ndarray  # (2, m_l)
    arm_w_bend: np.ndarray  # (tot_arm,)
    p_c7_head: np.ndarray  # (m_h, 3)


# ---------------------------------------------------------------------------
# Private Stack-Tuple & (3, 3) Matrix Helpers (exact ik_math summation order)
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def _col(r: np.ndarray, j: int) -> tuple[float, float, float]:
    return (r[0, j], r[1, j], r[2, j])


@njit(nogil=True, cache=True)
def _dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(nogil=True, cache=True)
def _mv(r: np.ndarray, vx: float, vy: float, vz: float) -> tuple[float, float, float]:
    return (
        r[0, 0] * vx + r[0, 1] * vy + r[0, 2] * vz,
        r[1, 0] * vx + r[1, 1] * vy + r[1, 2] * vz,
        r[2, 0] * vx + r[2, 1] * vy + r[2, 2] * vz,
    )


@njit(nogil=True, cache=True)
def _mm_into(a: np.ndarray, b: np.ndarray, out: np.ndarray) -> None:
    for r in range(3):
        a0 = a[r, 0]
        a1 = a[r, 1]
        a2 = a[r, 2]
        out[r, 0] = a0 * b[0, 0] + a1 * b[1, 0] + a2 * b[2, 0]
        out[r, 1] = a0 * b[0, 1] + a1 * b[1, 1] + a2 * b[2, 1]
        out[r, 2] = a0 * b[0, 2] + a1 * b[1, 2] + a2 * b[2, 2]


@njit(nogil=True, cache=True)
def _mt_m_into(a: np.ndarray, b: np.ndarray, out: np.ndarray) -> None:
    for r in range(3):
        a0 = a[0, r]
        a1 = a[1, r]
        a2 = a[2, r]
        out[r, 0] = a0 * b[0, 0] + a1 * b[1, 0] + a2 * b[2, 0]
        out[r, 1] = a0 * b[0, 1] + a1 * b[1, 1] + a2 * b[2, 1]
        out[r, 2] = a0 * b[0, 2] + a1 * b[1, 2] + a2 * b[2, 2]


@njit(nogil=True, cache=True)
def _world_rot_into(
    rt: np.ndarray,
    r_right_i: np.ndarray,
    ang: float,
    m_tmp: np.ndarray,
    ry9: np.ndarray,
    ry33: np.ndarray,
    out: np.ndarray,
) -> None:
    _mm_into(rt, r_right_i, m_tmp)
    rot_y_mat3(ang, ry9, 0)
    _mm_into(ry33, m_tmp, out)


@njit(nogil=True, cache=True)
def _slerp_mat3_into(
    r0: np.ndarray,
    r1: np.ndarray,
    alpha: float,
    out: np.ndarray,
    work9: np.ndarray,
    work33: np.ndarray,
    work3: np.ndarray,
) -> None:
    _mt_m_into(r0, r1, work33)
    so3_log(work9, 0, work3, 0)
    so3_exp(work3[0] * alpha, work3[1] * alpha, work3[2] * alpha, work9, 0)
    _mm_into(r0, work33, out)


@njit(nogil=True, cache=True)
def _eval_drift(
    lay: MapLayout,
    slot_idx: int,
    basis_2d: np.ndarray,
    row_off: int,
    m_len: int,
    x: np.ndarray,
    out_dpsi: np.ndarray,
) -> None:
    dsi = lay.drift_slot_index[slot_idx]
    n_free_k = lay.n_free_k
    if dsi < 0 or n_free_k == 0:
        for m in range(m_len):
            out_dpsi[m] = 0.0
        return
    base = lay.drift_start + dsi * n_free_k
    for m in range(m_len):
        s = 0.0
        row = row_off + m
        for c in range(n_free_k):
            s += basis_2d[row, c] * x[base + c]
        out_dpsi[m] = s


@njit(nogil=True, cache=True)
def _compute_slot_r_right(lay: MapLayout, x: np.ndarray) -> np.ndarray:
    k = lay.k
    r_right = np.empty((k, 3, 3), np.float64)
    d_rst9 = np.empty(9, np.float64)
    d_rst33 = d_rst9.reshape((3, 3))
    ry9 = np.empty(9, np.float64)
    ry33 = ry9.reshape((3, 3))
    psi0 = x[lay.idx_psi0]
    for i in range(k):
        phi = x[lay.phi_start + i]
        dy = x[lay.dy_start + i]
        dx = x[lay.dxz_start + 2 * i]
        dz = x[lay.dxz_start + 2 * i + 1]
        so3_exp(dx, 0.0, dz, d_rst9, 0)
        rot_y_mat3(psi0 + dy - phi, ry9, 0)
        _mm_into(ry33, d_rst33, r_right[i])
    return r_right


# ---------------------------------------------------------------------------
# Frozen Outer-Loop Weights Kernel
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def update_frozen_weights(
    prob: MapProblem,
    fw: FrozenWeights,
    x_src: np.ndarray,
    update_r3_roll: bool,
    arms_only: bool,
) -> None:
    """Recompute frozen outer-loop residual weights strictly outside LM (UCS:8229-8399)."""
    lay = prob.layout
    dat = prob.data
    pri = prob.priors
    m_l = lay.m_l
    r_right = _compute_slot_r_right(lay, x_src)

    m_tmp = np.empty((3, 3), np.float64)
    m_tmp2 = np.empty((3, 3), np.float64)
    ry9 = np.empty(9, np.float64)
    ry33 = ry9.reshape((3, 3))

    if not arms_only:
        m_h = lay.m_h
        if m_h > 0:
            for m in range(m_h):
                fw.p_c7_head[m, 0] = 0.0
                fw.p_c7_head[m, 1] = 0.0
                fw.p_c7_head[m, 2] = 0.0
            i_ch_h = lay.slot_pos[SLOT_CHEST]
            if i_ch_h >= 0 and dat.has_rt_head[SLOT_CHEST]:
                b_h_vec = x_src if lay.solve_bones else pri.bones_fixed_vec
                l_ch_tot_h = 0.6154 * b_h_vec[2] + b_h_vec[3]
                l_wa_h = 0.3846 * b_h_vec[2] - b_h_vec[3]
                l_hip_h = b_h_vec[4]
                w6t_h = x_src[lay.idx_w6t]
                r_wh = np.empty((3, m_h, 3, 3), np.float64)
                dpsi_h = np.empty(m_h, np.float64)
                for sl_h in range(3):
                    i_sl_h = lay.slot_pos[sl_h]
                    if i_sl_h < 0 or (not dat.has_rt_head[sl_h]):
                        continue
                    _eval_drift(lay, i_sl_h, dat.b_h, 0, m_h, x_src, dpsi_h)
                    phi_h = x_src[lay.phi_start + i_sl_h]
                    rt_sh = dat.rt_head[sl_h]
                    rr_sh = r_right[i_sl_h]
                    for m in range(m_h):
                        _world_rot_into(rt_sh[m], rr_sh, phi_h - dpsi_h[m], m_tmp, ry9, ry33, r_wh[sl_h, m])
                has_hp_h = lay.slot_pos[SLOT_HIP] >= 0 and dat.has_rt_head[SLOT_HIP]
                has_wa_h = lay.has_waist and lay.slot_pos[SLOT_WAIST] >= 0 and dat.has_rt_head[SLOT_WAIST]
                sw9_h = np.empty(9, np.float64)
                sw33_h = sw9_h.reshape((3, 3))
                sw3_h = np.empty(3, np.float64)
                wa_m_h = np.empty((3, 3), np.float64)
                for m in range(m_h):
                    cx = l_ch_tot_h * r_wh[SLOT_CHEST, m, 0, 1]
                    cy = l_ch_tot_h * r_wh[SLOT_CHEST, m, 1, 1]
                    cz = l_ch_tot_h * r_wh[SLOT_CHEST, m, 2, 1]
                    if has_hp_h:
                        if has_wa_h:
                            wx_h, wy_h, wz_h = r_wh[SLOT_WAIST, m, 0, 1], r_wh[SLOT_WAIST, m, 1, 1], r_wh[SLOT_WAIST, m, 2, 1]
                        else:
                            _slerp_mat3_into(r_wh[SLOT_HIP, m], r_wh[SLOT_CHEST, m], w6t_h, wa_m_h, sw9_h, sw33_h, sw3_h)
                            wx_h, wy_h, wz_h = wa_m_h[0, 1], wa_m_h[1, 1], wa_m_h[2, 1]
                        cx += l_wa_h * wx_h + l_hip_h * r_wh[SLOT_HIP, m, 0, 1]
                        cy += l_wa_h * wy_h + l_hip_h * r_wh[SLOT_HIP, m, 1, 1]
                        cz += l_wa_h * wz_h + l_hip_h * r_wh[SLOT_HIP, m, 2, 1]
                    fw.p_c7_head[m, 0] = cx
                    fw.p_c7_head[m, 1] = cy
                    fw.p_c7_head[m, 2] = cz
        i_hp = lay.slot_pos[SLOT_HIP]
        if (not update_r3_roll) or (not dat.has_rt_lower[SLOT_HIP]) or i_hp < 0 or m_l <= 0:
            for m in range(m_l):
                fw.r3_roll_scale[m] = 1.0
        else:
            rr_hp = r_right[i_hp]
            rr0 = rr_hp[0, 0]
            rr3 = rr_hp[1, 0]
            rr6 = rr_hp[2, 0]
            rt_hp = dat.rt_lower[SLOT_HIP]
            for m in range(m_l):
                r_hp10 = rt_hp[m, 1, 0] * rr0 + rt_hp[m, 1, 1] * rr3 + rt_hp[m, 1, 2] * rr6
                q = (0.28 * r_hp10) / 0.013
                fw.r3_roll_scale[m] = 1.0 / math.sqrt(1.0 + q * q)

        if m_l > 0 and (lay.has_leg_l or lay.has_leg_r):
            r_wl = np.empty((MAX_BODY_SLOTS, m_l, 3, 3), np.float64)
            dpsi_l = np.empty(m_l, np.float64)
            for i in range(lay.k):
                slot = lay.active_slots[i]
                if (
                    slot != SLOT_L_TH
                    and slot != SLOT_R_TH
                    and slot != SLOT_L_SH
                    and slot != SLOT_R_SH
                    and slot != SLOT_L_FOOT
                    and slot != SLOT_R_FOOT
                ):
                    continue
                if not dat.has_rt_lower[slot]:
                    continue
                _eval_drift(lay, i, dat.b_l, 0, m_l, x_src, dpsi_l)
                phi = x_src[lay.phi_start + i]
                rt_s = dat.rt_lower[slot]
                dst_s = r_wl[slot]
                rr_i = r_right[i]
                for m in range(m_l):
                    _world_rot_into(rt_s[m], rr_i, phi - dpsi_l[m], m_tmp, ry9, ry33, dst_s[m])

            dpsi_th = np.empty(m_l, np.float64)
            dpsi_sh = np.empty(m_l, np.float64)
            for side_i in range(2):
                has_leg = lay.has_leg_l if side_i == 0 else lay.has_leg_r
                if not has_leg:
                    continue
                th_k = SLOT_L_TH if side_i == 0 else SLOT_R_TH
                sh_k = SLOT_L_SH if side_i == 0 else SLOT_R_SH
                if (not dat.has_rt_lower[th_k]) or (not dat.has_rt_lower[sh_k]):
                    continue
                r_th = r_wl[th_k]
                r_sh = r_wl[sh_k]
                has_w_pair = dat.has_w_lower[th_k] and dat.has_w_lower[sh_k]
                w_th = dat.w_lower[th_k]
                w_sh = dat.w_lower[sh_k]
                i_th = lay.slot_pos[th_k]
                i_sh = lay.slot_pos[sh_k]
                phi_th = x_src[lay.phi_start + i_th]
                phi_sh = x_src[lay.phi_start + i_sh]
                _eval_drift(lay, i_th, dat.b_l, 0, m_l, x_src, dpsi_th)
                _eval_drift(lay, i_sh, dat.b_l, 0, m_l, x_src, dpsi_sh)
                for m in range(m_l):
                    cos_kn = _dot3(_col(r_th[m], 1), _col(r_sh[m], 1))
                    if cos_kn < -1.0:
                        cos_kn = -1.0
                    elif cos_kn > 1.0:
                        cos_kn = 1.0
                    phi_kn = math.acos(cos_kn)
                    g_kn = (phi_kn - 0.85) / 0.55
                    fw.sw_kn[side_i, m] = math.sqrt(math.exp(-0.5 * g_kn * g_kn)) * dat.sqrt_lower_w[m]
                    if has_w_pair:
                        a_th = phi_th - dpsi_th[m]
                        c_th = math.cos(a_th)
                        s_th = math.sin(a_th)
                        a_sh = phi_sh - dpsi_sh[m]
                        c_sh = math.cos(a_sh)
                        s_sh = math.sin(a_sh)
                        dwx = (c_th * w_th[m, 0] + s_th * w_th[m, 2]) - (c_sh * w_sh[m, 0] + s_sh * w_sh[m, 2])
                        dwy = w_th[m, 1] - w_sh[m, 1]
                        dwz = (-s_th * w_th[m, 0] + c_th * w_th[m, 2]) - (-s_sh * w_sh[m, 0] + c_sh * w_sh[m, 2])
                        dw_norm_sq = dwx * dwx + dwy * dwy + dwz * dwz
                        fw.inv_sig_r6z[side_i, m] = 1.0 / math.sqrt(0.45 * 0.45 + (0.25 * 0.25) * dw_norm_sq)
                    else:
                        fw.inv_sig_r6z[side_i, m] = 1.0 / 0.45
                    sta_tw = 0.15 * phi_kn
                    fw.inv_sig_r6tw[side_i, m] = 1.0 / math.sqrt(0.30 * 0.30 + sta_tw * sta_tw)

                has_foot = lay.has_foot_l if side_i == 0 else lay.has_foot_r
                if has_foot:
                    ft_k = SLOT_L_FOOT if side_i == 0 else SLOT_R_FOOT
                    if dat.has_rt_lower[ft_k]:
                        r_ft = r_wl[ft_k]
                        for m in range(m_l):
                            cos_ank = _dot3(_col(r_sh[m], 1), _col(r_ft[m], 1))
                            if cos_ank < -1.0:
                                cos_ank = -1.0
                            elif cos_ank > 1.0:
                                cos_ank = 1.0
                            phi_ank = math.acos(cos_ank)
                            g_ank = (phi_ank - 0.35) / 0.35
                            fw.sw_ank[side_i, m] = math.sqrt(math.exp(-0.5 * g_ank * g_ank)) * dat.sqrt_lower_w[m]

    i_ch = lay.slot_pos[SLOT_CHEST]
    if lay.n_arms > 0 and i_ch >= 0:
        b = x_src if lay.solve_bones else pri.bones_fixed_vec
        l_head = b[0]
        l_neck = b[1]
        w_sh = b[9]
        d_sh = b[10]
        l_ua = b[11]
        phi_ch = x_src[lay.phi_start + i_ch]
        rr_ch = r_right[i_ch]
        i_hp_a = lay.slot_pos[SLOT_HIP]
        i_wa_a = lay.slot_pos[SLOT_WAIST]
        w6t_a = x_src[lay.idx_w6t]
        k_sta_w = x_src[lay.idx_arm_ksta] if lay.idx_arm_ksta >= 0 else 1.0
        r_hp_m = np.empty((3, 3), np.float64)
        r_wa_m = np.empty((3, 3), np.float64)
        r_ua_m = np.empty((3, 3), np.float64)
        rh9_a = np.empty(9, np.float64)
        rsl63_a = np.zeros(63, np.float64)
        sp4_a = np.empty(4, np.float64)
        sw9_a = np.empty(9, np.float64)
        sw33_a = sw9_a.reshape((3, 3))
        sw3_a = np.empty(3, np.float64)
        for a_idx in range(lay.n_arms):
            s0 = dat.arm_offsets[a_idx]
            s1 = dat.arm_offsets[a_idx + 1]
            ma = s1 - s0
            i_ua = lay.slot_pos[dat.arm_slots[a_idx]]
            if i_ua < 0 or ma <= 0:
                continue
            phi_ua = x_src[lay.phi_start + i_ua]
            rr_ua = r_right[i_ua]
            dpsi_ch = np.empty(ma, np.float64)
            dpsi_ua = np.empty(ma, np.float64)
            _eval_drift(lay, i_ch, dat.arm_b, s0, ma, x_src, dpsi_ch)
            _eval_drift(lay, i_ua, dat.arm_b, s0, ma, x_src, dpsi_ua)
            use_cs = dat.arm_has_hip[a_idx] and i_hp_a >= 0
            use_wa_cs = use_cs and lay.has_waist and dat.arm_has_wa[a_idx] and i_wa_a >= 0
            dpsi_hp = np.empty(ma, np.float64)
            dpsi_wa = np.empty(ma, np.float64)
            if use_cs:
                _eval_drift(lay, i_hp_a, dat.arm_b, s0, ma, x_src, dpsi_hp)
                phi_hp_a = x_src[lay.phi_start + i_hp_a]
                rr_hp_a = r_right[i_hp_a]
                if use_wa_cs:
                    _eval_drift(lay, i_wa_a, dat.arm_b, s0, ma, x_src, dpsi_wa)
                    phi_wa_a = x_src[lay.phi_start + i_wa_a]
                    rr_wa_a = r_right[i_wa_a]
            half_w_sh = 0.5 * dat.arm_signs[a_idx] * w_sh
            for m in range(ma):
                g_m = s0 + m
                _world_rot_into(dat.arm_rt_ch[g_m], rr_ch, phi_ch - dpsi_ch[m], m_tmp, ry9, ry33, m_tmp2)
                rh_m = dat.arm_r_hmd[g_m]
                if use_cs:
                    _world_rot_into(dat.arm_rt_hip[g_m], rr_hp_a, phi_hp_a - dpsi_hp[m], m_tmp, ry9, ry33, r_hp_m)
                    if use_wa_cs:
                        _world_rot_into(dat.arm_rt_wa[g_m], rr_wa_a, phi_wa_a - dpsi_wa[m], m_tmp, ry9, ry33, r_wa_m)
                    else:
                        _slerp_mat3_into(r_hp_m, m_tmp2, w6t_a, r_wa_m, sw9_a, sw33_a, sw3_a)
                    for r_i in range(3):
                        for c_i in range(3):
                            rh9_a[r_i * 3 + c_i] = rh_m[r_i, c_i]
                            rsl63_a[r_i * 3 + c_i] = r_hp_m[r_i, c_i]
                            rsl63_a[9 + r_i * 3 + c_i] = r_wa_m[r_i, c_i]
                            rsl63_a[18 + r_i * 3 + c_i] = m_tmp2[r_i, c_i]
                    compute_raw_deltas_rad_njit(rh9_a, rsl63_a, sp4_a)
                    dg_m = dat.arm_damper_gain[g_m]
                    dn_m = sp4_a[0] * dg_m
                    dc_m = sp4_a[2] * dg_m
                    cn_m = math.cos(dn_m)
                    sn_m = math.sin(dn_m)
                    cc_m = math.cos(dc_m)
                    sc_m = math.sin(dc_m)
                    nky0 = rh_m[0, 1] * cn_m + rh_m[0, 2] * sn_m
                    nky1 = rh_m[1, 1] * cn_m + rh_m[1, 2] * sn_m
                    nky2 = rh_m[2, 1] * cn_m + rh_m[2, 2] * sn_m
                    pnx = dat.arm_p_hmd[g_m, 0] + l_head * rh_m[0, 2] - l_neck * nky0
                    pny = dat.arm_p_hmd[g_m, 1] + l_head * rh_m[1, 2] - l_neck * nky1
                    pnz = dat.arm_p_hmd[g_m, 2] + l_head * rh_m[2, 2] - l_neck * nky2
                    ucy0 = m_tmp2[0, 1] * cc_m + m_tmp2[0, 2] * sc_m
                    ucy1 = m_tmp2[1, 1] * cc_m + m_tmp2[1, 2] * sc_m
                    ucy2 = m_tmp2[2, 1] * cc_m + m_tmp2[2, 2] * sc_m
                else:
                    vnx, vny, vnz = _mv(rh_m, 0.0, -l_neck, l_head)
                    pnx = dat.arm_p_hmd[g_m, 0] + vnx
                    pny = dat.arm_p_hmd[g_m, 1] + vny
                    pnz = dat.arm_p_hmd[g_m, 2] + vnz
                    ucy0, ucy1, ucy2 = m_tmp2[0, 1], m_tmp2[1, 1], m_tmp2[2, 1]
                pshx = pnx + half_w_sh * m_tmp2[0, 0] - d_sh * ucy0
                pshy = pny + half_w_sh * m_tmp2[1, 0] - d_sh * ucy1
                pshz = pnz + half_w_sh * m_tmp2[2, 0] - d_sh * ucy2

                _world_rot_into(dat.arm_rt_ua[g_m], rr_ua, phi_ua - dpsi_ua[m], m_tmp, ry9, ry33, r_ua_m)
                uax, uay, uaz = r_ua_m[0, 1], r_ua_m[1, 1], r_ua_m[2, 1]
                if abs(k_sta_w - 1.0) > 1e-6:
                    ct = uax * ucy0 + uay * ucy1 + uaz * ucy2
                    if ct < -1.0:
                        ct = -1.0
                    elif ct > 1.0:
                        ct = 1.0
                    th_e = math.acos(ct) / k_sta_w
                    if th_e > 3.08:
                        th_e = 3.08
                    px = uax - ct * ucy0
                    py = uay - ct * ucy1
                    pz = uaz - ct * ucy2
                    pn = math.sqrt(px * px + py * py + pz * pz)
                    if pn > 1e-9:
                        ce = math.cos(th_e)
                        se = math.sin(th_e) / pn
                        uax = ce * ucy0 + se * px
                        uay = ce * ucy1 + se * py
                        uaz = ce * ucy2 + se * pz
                vfx = dat.arm_p_hand[g_m, 0] - (pshx - l_ua * uax)
                vfy = dat.arm_p_hand[g_m, 1] - (pshy - l_ua * uay)
                vfz = dat.arm_p_hand[g_m, 2] - (pshz - l_ua * uaz)
                inv_fa = 1.0 / (math.sqrt(vfx * vfx + vfy * vfy + vfz * vfz) + 1e-9)
                cos_el = (
                    (-uax) * (vfx * inv_fa)
                    + (-uay) * (vfy * inv_fa)
                    + (-uaz) * (vfz * inv_fa)
                )
                if cos_el < -1.0:
                    cos_el = -1.0
                elif cos_el > 1.0:
                    cos_el = 1.0
                s2 = 1.0 - cos_el * cos_el
                fw.arm_w_bend[g_m] = math.sqrt(s2 if s2 > 0.0 else 0.0) * dat.arm_sqrt_w[g_m]


# ---------------------------------------------------------------------------
# Private MAP Residual Block Evaluators (R1, R236, R4, R5, Priors)
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def _eval_head(
    lay: MapLayout,
    dat: MapData,
    fw: FrozenWeights,
    l_head: float,
    l_neck: float,
    use_w: bool,
    data_w: np.ndarray,
    out_res: np.ndarray,
) -> None:
    m_h = lay.m_h
    p_neck = np.empty((m_h, 3), np.float64)
    for m in range(m_h):
        vx, vy, vz = _mv(dat.r_hmd_head[m], 0.0, -l_neck, l_head)
        p_neck[m, 0] = dat.p_hmd_head[m, 0] - fw.p_c7_head[m, 0] + vx
        p_neck[m, 1] = dat.p_hmd_head[m, 1] - fw.p_c7_head[m, 1] + vy
        p_neck[m, 2] = dat.p_hmd_head[m, 2] - fw.p_c7_head[m, 2] + vz
    inv_sig1 = 1.0 / 0.014
    n_ep = dat.head_ep_offsets.size - 1
    for g in range(n_ep):
        st = dat.head_ep_offsets[g]
        en = dat.head_ep_offsets[g + 1]
        sw = 0.0
        mx = 0.0
        my = 0.0
        mz = 0.0
        for p in range(st, en):
            idx = dat.head_ep_indices[p]
            w = dat.head_w[idx]
            sw += w
            mx += p_neck[idx, 0] * w
            my += p_neck[idx, 1] * w
            mz += p_neck[idx, 2] * w
        if sw > 1e-6:
            mx /= sw
            my /= sw
            mz /= sw
            for p in range(st, en):
                idx = dat.head_ep_indices[p]
                scale = math.sqrt(dat.head_w[idx]) * inv_sig1
                o = lay.r1_start + idx * 3
                out_res[o + 0] = (p_neck[idx, 0] - mx) * scale
                out_res[o + 1] = (p_neck[idx, 1] - my) * scale
                out_res[o + 2] = (p_neck[idx, 2] - mz) * scale
        else:
            for p in range(st, en):
                idx = dat.head_ep_indices[p]
                o = lay.r1_start + idx * 3
                out_res[o + 0] = 0.0
                out_res[o + 1] = 0.0
                out_res[o + 2] = 0.0
    if use_w:
        for i in range(lay.r1_start, lay.r1_start + lay.r1_len):
            out_res[i] *= data_w[i]


@njit(nogil=True, cache=True)
def _eval_single_leg(
    lay: MapLayout,
    dat: MapData,
    pri: MapPriors,
    fw: FrozenWeights,
    x: np.ndarray,
    r_wl: np.ndarray,
    p_hip_l: np.ndarray,
    p_sole_side: np.ndarray,
    side_i: int,
    w_hip: float,
    l_th: float,
    l_ti: float,
    h_ank: float,
    y_floor: float,
    start_ptr: int,
    out_res: np.ndarray,
) -> int:
    m_l = lay.m_l
    th_k = SLOT_L_TH if side_i == 0 else SLOT_R_TH
    sh_k = SLOT_L_SH if side_i == 0 else SLOT_R_SH
    ft_k = SLOT_L_FOOT if side_i == 0 else SLOT_R_FOOT
    sign_s = -1.0 if side_i == 0 else 1.0
    has_foot = lay.has_foot_l if side_i == 0 else lay.has_foot_r
    m_diff = m_l - 1 if m_l > 1 else 0
    expected_len = (m_l * 2) + (m_diff * 2) + (m_l * 3) + ((m_l * 3) if has_foot else 0)

    if (
        (not dat.has_rt_lower[th_k])
        or (not dat.has_rt_lower[sh_k])
        or (not dat.has_w_lower[th_k])
        or (not dat.has_w_lower[sh_k])
    ):
        for m in range(m_l):
            p_sole_side[m] = y_floor
        for idx in range(start_ptr, start_ptr + expected_len):
            out_res[idx] = 0.0
        return start_ptr + expected_len

    r_hp = r_wl[SLOT_HIP]
    r_th = r_wl[th_k]
    r_sh = r_wl[sh_k]
    w_th = dat.w_lower[th_k]
    w_sh = dat.w_lower[sh_k]

    px_ank = np.empty(m_l, np.float64)
    pz_ank = np.empty(m_l, np.float64)
    cx_ank = np.empty(m_l, np.float64)
    cz_ank = np.empty(m_l, np.float64)
    yx_ank = np.empty(m_l, np.float64)
    yz_ank = np.empty(m_l, np.float64)

    ptr = start_ptr
    half_w = 0.5 * sign_s * w_hip
    for m in range(m_l):
        hsx = p_hip_l[m, 0] + half_w * r_hp[m, 0, 0]
        hsy = p_hip_l[m, 1] + half_w * r_hp[m, 1, 0]
        hsz = p_hip_l[m, 2] + half_w * r_hp[m, 2, 0]
        px_ank[m] = hsx - l_th * r_th[m, 0, 1] - l_ti * r_sh[m, 0, 1]
        p_sole_side[m] = (hsy - l_th * r_th[m, 1, 1] - l_ti * r_sh[m, 1, 1]) - h_ank
        pz_ank[m] = hsz - l_th * r_th[m, 2, 1] - l_ti * r_sh[m, 2, 1]

    fac = dat.foot_l if side_i == 0 else dat.foot_r
    tridiag_varpro_solve_xz(fac, px_ank, pz_ank, cx_ank, cz_ank, yx_ank, yz_ank)
    for m in range(m_l):
        sl = fac.sqrt_lam[m]
        out_res[ptr] = sl * (px_ank[m] - cx_ank[m])
        out_res[ptr + 1] = sl * (pz_ank[m] - cz_ank[m])
        ptr += 2
    for m in range(m_diff):
        sk = fac.sqrt_kap[m]
        out_res[ptr] = sk * (cx_ank[m + 1] - cx_ank[m])
        out_res[ptr + 1] = sk * (cz_ank[m + 1] - cz_ank[m])
        ptr += 2

    i_th = lay.slot_pos[th_k]
    i_sh = lay.slot_pos[sh_k]
    phi_th = x[lay.phi_start + i_th]
    phi_sh = x[lay.phi_start + i_sh]
    dpsi_th = cx_ank
    dpsi_sh = cz_ank
    _eval_drift(lay, i_th, dat.b_l, 0, m_l, x, dpsi_th)
    _eval_drift(lay, i_sh, dat.b_l, 0, m_l, x, dpsi_sh)
    r6y_off = ptr
    r6z_off = ptr + m_l
    r6tw_off = ptr + 2 * m_l
    inv045 = 1.0 / 0.45
    for m in range(m_l):
        sw_k = fw.sw_kn[side_i, m]
        a_th = phi_th - dpsi_th[m]
        c_th = math.cos(a_th)
        s_th = math.sin(a_th)
        a_sh = phi_sh - dpsi_sh[m]
        c_sh = math.cos(a_sh)
        s_sh = math.sin(a_sh)
        dwx = (c_th * w_th[m, 0] + s_th * w_th[m, 2]) - (c_sh * w_sh[m, 0] + s_sh * w_sh[m, 2])
        dwy = w_th[m, 1] - w_sh[m, 1]
        dwz = (-s_th * w_th[m, 0] + c_th * w_th[m, 2]) - (-s_sh * w_sh[m, 0] + c_sh * w_sh[m, 2])
        dw = (dwx, dwy, dwz)
        out_res[r6y_off + m] = _dot3(dw, _col(r_th[m], 1)) * sw_k * inv045
        out_res[r6z_off + m] = _dot3(dw, _col(r_th[m], 2)) * sw_k * fw.inv_sig_r6z[side_i, m]
        if dat.lower_t[m] < pri.first_splice_break_map:
            out_res[r6tw_off + m] = _dot3(_col(r_th[m], 0), _col(r_sh[m], 2)) * sw_k * fw.inv_sig_r6tw[side_i, m]
        else:
            out_res[r6tw_off + m] = 0.0
    ptr += 3 * m_l

    if has_foot:
        if dat.has_rt_lower[ft_k] and dat.has_w_lower[ft_k]:
            r_ft = r_wl[ft_k]
            w_ft = dat.w_lower[ft_k]
            i_ft = lay.slot_pos[ft_k]
            phi_ft = x[lay.phi_start + i_ft]
            dpsi_ft = yx_ank
            _eval_drift(lay, i_ft, dat.b_l, 0, m_l, x, dpsi_ft)
            fy_off = ptr
            fz_off = ptr + m_l
            ftw_off = ptr + 2 * m_l
            inv065 = 1.0 / 0.65
            inv040 = 1.0 / 0.40
            for m in range(m_l):
                sw_a = fw.sw_ank[side_i, m]
                a_sh = phi_sh - dpsi_sh[m]
                c_sh = math.cos(a_sh)
                s_sh = math.sin(a_sh)
                a_ft = phi_ft - dpsi_ft[m]
                c_ft = math.cos(a_ft)
                s_ft = math.sin(a_ft)
                dwx = (c_sh * w_sh[m, 0] + s_sh * w_sh[m, 2]) - (c_ft * w_ft[m, 0] + s_ft * w_ft[m, 2])
                dwy = w_sh[m, 1] - w_ft[m, 1]
                dwz = (-s_sh * w_sh[m, 0] + c_sh * w_sh[m, 2]) - (-s_ft * w_ft[m, 0] + c_ft * w_ft[m, 2])
                dw = (dwx, dwy, dwz)
                out_res[fy_off + m] = _dot3(dw, _col(r_sh[m], 1)) * sw_a * inv065
                out_res[fz_off + m] = _dot3(dw, _col(r_sh[m], 2)) * sw_a * inv065
                out_res[ftw_off + m] = _dot3(_col(r_sh[m], 0), _col(r_ft[m], 2)) * sw_a * inv040
        else:
            for idx in range(ptr, ptr + 3 * m_l):
                out_res[idx] = 0.0
        ptr += 3 * m_l
    return ptr


@njit(nogil=True, cache=True)
def _eval_torso_leg(
    lay: MapLayout,
    dat: MapData,
    pri: MapPriors,
    fw: FrozenWeights,
    x: np.ndarray,
    b: np.ndarray,
    r_right: np.ndarray,
    r_wl: np.ndarray,
    use_w: bool,
    data_w: np.ndarray,
    out_res: np.ndarray,
) -> None:
    m_l = lay.m_l
    m_tmp = np.empty((3, 3), np.float64)
    ry9 = np.empty(9, np.float64)
    ry33 = ry9.reshape((3, 3))
    dpsi_l = np.empty(m_l, np.float64)

    for i in range(lay.k):
        slot = lay.active_slots[i]
        if slot == SLOT_L_UA or slot == SLOT_R_UA or (not dat.has_rt_lower[slot]):
            continue
        _eval_drift(lay, i, dat.b_l, 0, m_l, x, dpsi_l)
        phi = x[lay.phi_start + i]
        rt_s = dat.rt_lower[slot]
        dst_s = r_wl[slot]
        rr_i = r_right[i]
        for m in range(m_l):
            _world_rot_into(rt_s[m], rr_i, phi - dpsi_l[m], m_tmp, ry9, ry33, dst_s[m])

    has_ch = lay.slot_pos[SLOT_CHEST] >= 0 and dat.has_rt_lower[SLOT_CHEST]
    if not has_ch:
        for idx in range(lay.r236_start, lay.r236_start + lay.r236_len):
            out_res[idx] = 0.0
        return

    l_head = b[0]
    l_neck = b[1]
    l_sp = b[2]
    d_spl = b[3]
    l_hip = b[4]
    w_hip = b[5]
    l_th = b[6]
    l_ti = b[7]
    h_ank = b[8]
    y_floor = x[lay.idx_floor]
    w6t = x[lay.idx_w6t]

    ptr = lay.r236_start
    has_hp = lay.slot_pos[SLOT_HIP] >= 0 and dat.has_rt_lower[SLOT_HIP]
    if has_hp:
        r_ch = r_wl[SLOT_CHEST]
        r_hp = r_wl[SLOT_HIP]
        l_ch_tot = 0.6154 * l_sp + d_spl
        l_wa = 0.3846 * l_sp - d_spl
        has_wa_src = lay.has_waist and lay.slot_pos[SLOT_WAIST] >= 0 and dat.has_rt_lower[SLOT_WAIST]
        if has_wa_src:
            r_wa_src = r_wl[SLOT_WAIST]
        else:
            r_wa_src = np.empty((m_l, 3, 3), np.float64)
            s_work9 = np.empty(9, np.float64)
            s_work33 = s_work9.reshape((3, 3))
            s_work3 = np.empty(3, np.float64)
            for m in range(m_l):
                _slerp_mat3_into(r_hp[m], r_ch[m], w6t, r_wa_src[m], s_work9, s_work33, s_work3)

        has_lt = lay.slot_pos[SLOT_L_TH] >= 0 and dat.has_rt_lower[SLOT_L_TH]
        has_rt = lay.slot_pos[SLOT_R_TH] >= 0 and dat.has_rt_lower[SLOT_R_TH]
        has_ls = lay.slot_pos[SLOT_L_SH] >= 0 and dat.has_rt_lower[SLOT_L_SH]
        has_rs = lay.slot_pos[SLOT_R_SH] >= 0 and dat.has_rt_lower[SLOT_R_SH]
        r_lt = r_wl[SLOT_L_TH]
        r_rt = r_wl[SLOT_R_TH]
        r_ls = r_wl[SLOT_L_SH]
        r_rs = r_wl[SLOT_R_SH]

        r_hmd9 = np.empty(9, np.float64)
        r_hmd33 = r_hmd9.reshape((3, 3))
        r_sl63 = np.empty(63, np.float64)
        r_sl7 = r_sl63.reshape((7, 3, 3))
        spine_out4 = np.empty(4, np.float64)
        p_hip_l = np.empty((m_l, 3), np.float64)

        for m in range(m_l):
            rh_m = dat.r_hmd_lower[m]
            hp_m = r_hp[m]
            wa_m = r_wa_src[m]
            ch_m = r_ch[m]
            lt_m = r_lt[m] if has_lt else hp_m
            rt_m = r_rt[m] if has_rt else hp_m
            ls_m = r_ls[m] if has_ls else hp_m
            rs_m = r_rs[m] if has_rs else hp_m
            for r in range(3):
                for c in range(3):
                    r_hmd33[r, c] = rh_m[r, c]
                    r_sl7[0, r, c] = hp_m[r, c]
                    r_sl7[1, r, c] = wa_m[r, c]
                    r_sl7[2, r, c] = ch_m[r, c]
                    r_sl7[3, r, c] = lt_m[r, c]
                    r_sl7[4, r, c] = rt_m[r, c]
                    r_sl7[5, r, c] = ls_m[r, c]
                    r_sl7[6, r, c] = rs_m[r, c]
            compute_raw_deltas_rad_njit(r_hmd9, r_sl63, spine_out4)
            dg = dat.lower_damper_gain[m]
            d_nk = spine_out4[0] * dg
            d_ch = spine_out4[2] * dg
            d_wa = spine_out4[3] * dg
            c_nk = math.cos(d_nk)
            s_nk = math.sin(d_nk)
            c_ch = math.cos(d_ch)
            s_ch = math.sin(d_ch)
            c_wa = math.cos(d_wa)
            s_wa = math.sin(d_wa)

            nk_y0 = rh_m[0, 1] * c_nk + rh_m[0, 2] * s_nk
            nk_y1 = rh_m[1, 1] * c_nk + rh_m[1, 2] * s_nk
            nk_y2 = rh_m[2, 1] * c_nk + rh_m[2, 2] * s_nk
            pnx = dat.p_hmd_lower[m, 0] + l_head * rh_m[0, 2] - l_neck * nk_y0
            pny = dat.p_hmd_lower[m, 1] + l_head * rh_m[1, 2] - l_neck * nk_y1
            pnz = dat.p_hmd_lower[m, 2] + l_head * rh_m[2, 2] - l_neck * nk_y2

            ch_y0 = ch_m[0, 1] * c_ch + ch_m[0, 2] * s_ch
            ch_y1 = ch_m[1, 1] * c_ch + ch_m[1, 2] * s_ch
            ch_y2 = ch_m[2, 1] * c_ch + ch_m[2, 2] * s_ch
            wa_y0 = wa_m[0, 1] * c_wa + wa_m[0, 2] * s_wa
            wa_y1 = wa_m[1, 1] * c_wa + wa_m[1, 2] * s_wa
            wa_y2 = wa_m[2, 1] * c_wa + wa_m[2, 2] * s_wa

            p_hip_l[m, 0] = pnx - l_ch_tot * ch_y0 - l_wa * wa_y0 - l_hip * hp_m[0, 1]
            p_hip_l[m, 1] = pny - l_ch_tot * ch_y1 - l_wa * wa_y1 - l_hip * hp_m[1, 1]
            p_hip_l[m, 2] = pnz - l_ch_tot * ch_y2 - l_wa * wa_y2 - l_hip * hp_m[2, 1]

        p_sole_y_l = np.empty(m_l, np.float64)
        p_sole_y_r = np.empty(m_l, np.float64)
        if lay.has_leg_l:
            ptr = _eval_single_leg(
                lay, dat, pri, fw, x, r_wl, p_hip_l, p_sole_y_l, 0, w_hip, l_th, l_ti, h_ank, y_floor, ptr, out_res
            )
        if lay.has_leg_r:
            ptr = _eval_single_leg(
                lay, dat, pri, fw, x, r_wl, p_hip_l, p_sole_y_r, 1, w_hip, l_th, l_ti, h_ank, y_floor, ptr, out_res
            )
        if lay.has_leg_l and lay.has_leg_r:
            for m in range(m_l):
                f_l = dat.r3_frac_l[m]
                y_bar = f_l * p_sole_y_l[m] + (1.0 - f_l) * p_sole_y_r[m]
                out_res[ptr] = (y_bar - y_floor) * (dat.r3_weight_common[m] * fw.r3_roll_scale[m])
                ptr += 1
        elif lay.has_leg_l:
            for m in range(m_l):
                out_res[ptr] = (p_sole_y_l[m] - y_floor) * (dat.sqrt_w_sp_l[m] * fw.r3_roll_scale[m])
                ptr += 1
        elif lay.has_leg_r:
            for m in range(m_l):
                out_res[ptr] = (p_sole_y_r[m] - y_floor) * (dat.sqrt_w_sp_r[m] * fw.r3_roll_scale[m])
                ptr += 1

    if use_w:
        for i in range(lay.r236_start, lay.r236_start + lay.r236_len):
            out_res[i] *= data_w[i]


@njit(nogil=True, cache=True)
def _eval_arms(
    lay: MapLayout,
    dat: MapData,
    fw: FrozenWeights,
    x: np.ndarray,
    b: np.ndarray,
    r_right: np.ndarray,
    use_w: bool,
    data_w: np.ndarray,
    out_res: np.ndarray,
) -> None:
    i_ch = lay.slot_pos[SLOT_CHEST]
    if i_ch < 0:
        for idx in range(lay.r4_start, lay.r4_start + lay.r4_len):
            out_res[idx] = 0.0
        return
    l_head = b[0]
    l_neck = b[1]
    w_sh = b[9]
    d_sh = b[10]
    l_ua = b[11]
    l_la = b[12]
    dz_c = l_la + dat.hand_offset_z
    d_eff_ctrl = math.sqrt(dz_c * dz_c + dat.hand_offset_y * dat.hand_offset_y)
    phi_ch = x[lay.phi_start + i_ch]
    rr_ch = r_right[i_ch]

    m_tmp = np.empty((3, 3), np.float64)
    m_tmp2 = np.empty((3, 3), np.float64)
    r_hp_m = np.empty((3, 3), np.float64)
    r_wa_m = np.empty((3, 3), np.float64)
    r_ua_m = np.empty((3, 3), np.float64)
    ry9 = np.empty(9, np.float64)
    ry33 = ry9.reshape((3, 3))
    rh9_a = np.empty(9, np.float64)
    rsl63_a = np.zeros(63, np.float64)
    sp4_a = np.empty(4, np.float64)
    sw9_a = np.empty(9, np.float64)
    sw33_a = sw9_a.reshape((3, 3))
    sw3_a = np.empty(3, np.float64)
    i_hp_a = lay.slot_pos[SLOT_HIP]
    i_wa_a = lay.slot_pos[SLOT_WAIST]
    w6t_a = x[lay.idx_w6t]
    k_sta = x[lay.idx_arm_ksta] if lay.idx_arm_ksta >= 0 else 1.0

    ptr = lay.r4_start
    for a_idx in range(lay.n_arms):
        s0 = dat.arm_offsets[a_idx]
        s1 = dat.arm_offsets[a_idx + 1]
        ma = s1 - s0
        i_ua = lay.slot_pos[dat.arm_slots[a_idx]]
        if i_ua < 0:
            for idx in range(ptr, ptr + 3 * ma):
                out_res[idx] = 0.0
            ptr += 3 * ma
            continue
        d_eff = l_la if dat.arm_uses_wrist[a_idx] else d_eff_ctrl
        inv_sig_dist = dat.inv_sig_arm_dist[a_idx]
        inv_sig_orth = dat.inv_sig_arm_orth[a_idx]
        inv_sig_fwd = dat.inv_sig_arm_fwd[a_idx]
        phi_ua = x[lay.phi_start + i_ua]
        rr_ua = r_right[i_ua]
        dpsi_ch = np.empty(ma, np.float64)
        dpsi_ua = np.empty(ma, np.float64)
        _eval_drift(lay, i_ch, dat.arm_b, s0, ma, x, dpsi_ch)
        _eval_drift(lay, i_ua, dat.arm_b, s0, ma, x, dpsi_ua)
        use_cs = dat.arm_has_hip[a_idx] and i_hp_a >= 0
        use_wa_cs = use_cs and lay.has_waist and dat.arm_has_wa[a_idx] and i_wa_a >= 0
        dpsi_hp = np.empty(ma, np.float64)
        dpsi_wa = np.empty(ma, np.float64)
        if use_cs:
            _eval_drift(lay, i_hp_a, dat.arm_b, s0, ma, x, dpsi_hp)
            phi_hp_a = x[lay.phi_start + i_hp_a]
            rr_hp_a = r_right[i_hp_a]
            if use_wa_cs:
                _eval_drift(lay, i_wa_a, dat.arm_b, s0, ma, x, dpsi_wa)
                phi_wa_a = x[lay.phi_start + i_wa_a]
                rr_wa_a = r_right[i_wa_a]
        r4a_off = ptr
        r4b_orth_off = ptr + ma
        r4b_fwd_off = ptr + 2 * ma
        half_w_sh = 0.5 * dat.arm_signs[a_idx] * w_sh
        for m in range(ma):
            g_m = s0 + m
            _world_rot_into(dat.arm_rt_ch[g_m], rr_ch, phi_ch - dpsi_ch[m], m_tmp, ry9, ry33, m_tmp2)
            rh_m = dat.arm_r_hmd[g_m]
            if use_cs:
                _world_rot_into(dat.arm_rt_hip[g_m], rr_hp_a, phi_hp_a - dpsi_hp[m], m_tmp, ry9, ry33, r_hp_m)
                if use_wa_cs:
                    _world_rot_into(dat.arm_rt_wa[g_m], rr_wa_a, phi_wa_a - dpsi_wa[m], m_tmp, ry9, ry33, r_wa_m)
                else:
                    _slerp_mat3_into(r_hp_m, m_tmp2, w6t_a, r_wa_m, sw9_a, sw33_a, sw3_a)
                for r_i in range(3):
                    for c_i in range(3):
                        rh9_a[r_i * 3 + c_i] = rh_m[r_i, c_i]
                        rsl63_a[r_i * 3 + c_i] = r_hp_m[r_i, c_i]
                        rsl63_a[9 + r_i * 3 + c_i] = r_wa_m[r_i, c_i]
                        rsl63_a[18 + r_i * 3 + c_i] = m_tmp2[r_i, c_i]
                compute_raw_deltas_rad_njit(rh9_a, rsl63_a, sp4_a)
                dg_m = dat.arm_damper_gain[g_m]
                dn_m = sp4_a[0] * dg_m
                dc_m = sp4_a[2] * dg_m
                cn_m = math.cos(dn_m)
                sn_m = math.sin(dn_m)
                cc_m = math.cos(dc_m)
                sc_m = math.sin(dc_m)
                nky0 = rh_m[0, 1] * cn_m + rh_m[0, 2] * sn_m
                nky1 = rh_m[1, 1] * cn_m + rh_m[1, 2] * sn_m
                nky2 = rh_m[2, 1] * cn_m + rh_m[2, 2] * sn_m
                pnx = dat.arm_p_hmd[g_m, 0] + l_head * rh_m[0, 2] - l_neck * nky0
                pny = dat.arm_p_hmd[g_m, 1] + l_head * rh_m[1, 2] - l_neck * nky1
                pnz = dat.arm_p_hmd[g_m, 2] + l_head * rh_m[2, 2] - l_neck * nky2
                ucy0 = m_tmp2[0, 1] * cc_m + m_tmp2[0, 2] * sc_m
                ucy1 = m_tmp2[1, 1] * cc_m + m_tmp2[1, 2] * sc_m
                ucy2 = m_tmp2[2, 1] * cc_m + m_tmp2[2, 2] * sc_m
            else:
                vnx, vny, vnz = _mv(rh_m, 0.0, -l_neck, l_head)
                pnx = dat.arm_p_hmd[g_m, 0] + vnx
                pny = dat.arm_p_hmd[g_m, 1] + vny
                pnz = dat.arm_p_hmd[g_m, 2] + vnz
                ucy0, ucy1, ucy2 = m_tmp2[0, 1], m_tmp2[1, 1], m_tmp2[2, 1]
            pshx = pnx + half_w_sh * m_tmp2[0, 0] - d_sh * ucy0
            pshy = pny + half_w_sh * m_tmp2[1, 0] - d_sh * ucy1
            pshz = pnz + half_w_sh * m_tmp2[2, 0] - d_sh * ucy2

            _world_rot_into(dat.arm_rt_ua[g_m], rr_ua, phi_ua - dpsi_ua[m], m_tmp, ry9, ry33, r_ua_m)
            uax, uay, uaz = r_ua_m[0, 1], r_ua_m[1, 1], r_ua_m[2, 1]
            if abs(k_sta - 1.0) > 1e-6:
                ct = uax * ucy0 + uay * ucy1 + uaz * ucy2
                if ct < -1.0:
                    ct = -1.0
                elif ct > 1.0:
                    ct = 1.0
                th_e = math.acos(ct) / k_sta
                if th_e > 3.08:
                    th_e = 3.08
                px = uax - ct * ucy0
                py = uay - ct * ucy1
                pz = uaz - ct * ucy2
                pn = math.sqrt(px * px + py * py + pz * pz)
                if pn > 1e-9:
                    ce = math.cos(th_e)
                    se = math.sin(th_e) / pn
                    uax = ce * ucy0 + se * px
                    uay = ce * ucy1 + se * py
                    uaz = ce * ucy2 + se * pz
            pelx = pshx - l_ua * uax
            pely = pshy - l_ua * uay
            pelz = pshz - l_ua * uaz
            vfx = dat.arm_p_hand[g_m, 0] - pelx
            vfy = dat.arm_p_hand[g_m, 1] - pely
            vfz = dat.arm_p_hand[g_m, 2] - pelz
            fa_d = math.sqrt(vfx * vfx + vfy * vfy + vfz * vfz)
            out_res[r4a_off + m] = (fa_d - d_eff) * (dat.arm_sqrt_w[g_m] * inv_sig_dist)
            inv_fa = 1.0 / (fa_d + 1e-9)
            fhx = vfx * inv_fa
            fhy = vfy * inv_fa
            fhz = vfz * inv_fa
            wb = fw.arm_w_bend[g_m]
            out_res[r4b_orth_off + m] = (r_ua_m[0, 0] * fhx + r_ua_m[1, 0] * fhy + r_ua_m[2, 0] * fhz) * (
                wb * inv_sig_orth
            )
            fwd_dot = (-r_ua_m[0, 2]) * fhx + (-r_ua_m[1, 2]) * fhy + (-r_ua_m[2, 2]) * fhz
            neg_fwd = -fwd_dot if fwd_dot < 0.0 else 0.0
            out_res[r4b_fwd_off + m] = neg_fwd * (wb * inv_sig_fwd)
        ptr += 3 * ma
    if use_w:
        for i in range(lay.r4_start, lay.r4_start + lay.r4_len):
            out_res[i] *= data_w[i]


@njit(nogil=True, cache=True)
def _eval_svf(
    lay: MapLayout,
    dat: MapData,
    x: np.ndarray,
    b: np.ndarray,
    r_right: np.ndarray,
    use_w: bool,
    data_w: np.ndarray,
    out_res: np.ndarray,
    stage_mode: int,
) -> None:
    m_s = lay.m_s
    l_head = b[0]
    l_neck = b[1]
    w_hip = b[5]

    ry_cos = np.empty((lay.k, m_s), np.float64)
    ry_sin = np.empty((lay.k, m_s), np.float64)
    dpsi_s = np.empty(m_s, np.float64)
    for i in range(lay.k):
        slot = lay.active_slots[i]
        if stage_mode == STAGE_ARM and (lay.arm_svf_slot_mask & (1 << slot)) == 0:
            continue
        _eval_drift(lay, i, dat.b_s, 0, m_s, x, dpsi_s)
        phi = x[lay.phi_start + i]
        for m in range(m_s):
            ang = phi - dpsi_s[m]
            ry_cos[i, m] = math.cos(ang)
            ry_sin[i, m] = math.sin(ang)

    need_hmd_neck = (stage_mode != STAGE_ARM) or lay.has_hmd_arm_svf_edge
    a_hmd_neck = np.empty((m_s, 3), np.float64) if need_hmd_neck else np.empty((0, 3), np.float64)
    if need_hmd_neck:
        for m in range(m_s):
            vx, vy, vz = _mv(dat.k_hmd_svf[m], 0.0, -l_neck, l_head)
            a_hmd_neck[m, 0] = dat.a_hmd_svf[m, 0] + vx
            a_hmd_neck[m, 1] = dat.a_hmd_svf[m, 1] + vy
            a_hmd_neck[m, 2] = dat.a_hmd_svf[m, 2] + vz

    ptr = lay.r5_start
    u_ptr = lay.u_edges_start
    u_hp_lth_x = 0.0
    u_hp_rth_x = 0.0
    for e in range(lay.n_svf_edges):
        p_k = lay.svf_edge_p[e]
        c_k = lay.svf_edge_c[e]
        is_arm_edge = lay.svf_edge_is_arm[e]
        skip_edge = (stage_mode == STAGE_BODY and is_arm_edge) or (stage_mode == STAGE_ARM and not is_arm_edge)
        up_t0 = 0.0
        up_t1 = 0.0
        up_t2 = 0.0
        ip = -1 if p_k == SLOT_HMD else lay.slot_pos[p_k]
        if p_k != SLOT_HMD:
            up0 = x[u_ptr + 0]
            up1 = x[u_ptr + 1]
            up2 = x[u_ptr + 2]
            if stage_mode != STAGE_ARM:
                if p_k == SLOT_HIP and c_k == SLOT_L_TH:
                    u_hp_lth_x = up0
                if p_k == SLOT_HIP and c_k == SLOT_R_TH:
                    u_hp_rth_x = up0
            u_ptr += 3
            if not skip_edge:
                up_t0, up_t1, up_t2 = _mv(r_right[ip], up0, up1, up2)
        ic = lay.slot_pos[c_k]
        uc0 = x[u_ptr + 0]
        uc1 = x[u_ptr + 1]
        uc2 = x[u_ptr + 2]
        u_ptr += 3
        if skip_edge:
            for idx in range(ptr, ptr + m_s * 3):
                out_res[idx] = 0.0
            ptr += m_s * 3
            continue
        uc_t0, uc_t1, uc_t2 = _mv(r_right[ic], uc0, uc1, uc2)

        if (not dat.has_a_svf[c_k]) or (not dat.has_kt_svf[c_k]):
            for idx in range(ptr, ptr + m_s * 3):
                out_res[idx] = 0.0
            ptr += m_s * 3
            continue
        a_c = dat.a_svf[c_k]
        kt_c = dat.kt_svf[c_k]

        if p_k == SLOT_HMD:
            for m in range(m_s):
                kc = kt_c[m]
                cr0 = a_c[m, 0] + kc[0, 0] * uc_t0 + kc[0, 1] * uc_t1 + kc[0, 2] * uc_t2
                cr1 = a_c[m, 1] + kc[1, 0] * uc_t0 + kc[1, 1] * uc_t1 + kc[1, 2] * uc_t2
                cr2 = a_c[m, 2] + kc[2, 0] * uc_t0 + kc[2, 1] * uc_t1 + kc[2, 2] * uc_t2
                cc = ry_cos[ic, m]
                cs = ry_sin[ic, m]
                ajc0 = cc * cr0 + cs * cr2
                ajc2 = -cs * cr0 + cc * cr2
                w = dat.sw_s[m]
                out_res[ptr + 0] = (a_hmd_neck[m, 0] - ajc0) * w
                out_res[ptr + 1] = (a_hmd_neck[m, 1] - cr1) * w
                out_res[ptr + 2] = (a_hmd_neck[m, 2] - ajc2) * w
                ptr += 3
        else:
            if (not dat.has_a_svf[p_k]) or (not dat.has_kt_svf[p_k]):
                for idx in range(ptr, ptr + m_s * 3):
                    out_res[idx] = 0.0
                ptr += m_s * 3
                continue
            a_p = dat.a_svf[p_k]
            kt_p = dat.kt_svf[p_k]
            for m in range(m_s):
                kp = kt_p[m]
                pr0 = a_p[m, 0] + kp[0, 0] * up_t0 + kp[0, 1] * up_t1 + kp[0, 2] * up_t2
                pr1 = a_p[m, 1] + kp[1, 0] * up_t0 + kp[1, 1] * up_t1 + kp[1, 2] * up_t2
                pr2 = a_p[m, 2] + kp[2, 0] * up_t0 + kp[2, 1] * up_t1 + kp[2, 2] * up_t2
                pc = ry_cos[ip, m]
                ps = ry_sin[ip, m]
                ajp0 = pc * pr0 + ps * pr2
                ajp2 = -ps * pr0 + pc * pr2

                kc = kt_c[m]
                cr0 = a_c[m, 0] + kc[0, 0] * uc_t0 + kc[0, 1] * uc_t1 + kc[0, 2] * uc_t2
                cr1 = a_c[m, 1] + kc[1, 0] * uc_t0 + kc[1, 1] * uc_t1 + kc[1, 2] * uc_t2
                cr2 = a_c[m, 2] + kc[2, 0] * uc_t0 + kc[2, 1] * uc_t1 + kc[2, 2] * uc_t2
                cc = ry_cos[ic, m]
                cs = ry_sin[ic, m]
                ajc0 = cc * cr0 + cs * cr2
                ajc2 = -cs * cr0 + cc * cr2

                w = dat.sw_s[m]
                out_res[ptr + 0] = (ajp0 - ajc0) * w
                out_res[ptr + 1] = (pr1 - cr1) * w
                out_res[ptr + 2] = (ajp2 - ajc2) * w
                ptr += 3
    if lay.has_hip_width_r5:
        out_res[ptr] = 0.0 if stage_mode == STAGE_ARM else ((u_hp_rth_x - u_hp_lth_x) - w_hip) / 0.10
        ptr += 1
    if use_w:
        for i in range(lay.r5_start, lay.r5_start + lay.r5_len):
            out_res[i] *= data_w[i]


@njit(nogil=True, cache=True)
def _eval_torso_priors(
    lay: MapLayout,
    dat: MapData,
    pri: MapPriors,
    x: np.ndarray,
    r_right: np.ndarray,
    r_wl: np.ndarray,
    refresh_torso_rwl: bool,
    start_ptr: int,
    out_res: np.ndarray,
) -> int:
    """Card-6 non-redescending anatomical spine twist, sagittal-roll, and coplanarity priors."""
    n_torso_twist = pri.n_torso_twist_pairs
    has_sag_roll = pri.has_chest_sag_roll
    n_copl = pri.n_spine_copl_slots
    if n_torso_twist == 0 and (not has_sag_roll) and n_copl == 0:
        return start_ptr
    m_l = lay.m_l
    if refresh_torso_rwl and m_l > 0:
        m_tmp = np.empty((3, 3), np.float64)
        ry9 = np.empty(9, np.float64)
        ry33 = ry9.reshape((3, 3))
        dpsi_l = np.empty(m_l, np.float64)
        for sl in (SLOT_CHEST, SLOT_WAIST, SLOT_HIP):
            i = lay.slot_pos[sl]
            if i < 0 or (not dat.has_rt_lower[sl]):
                continue
            _eval_drift(lay, i, dat.b_l, 0, m_l, x, dpsi_l)
            phi = x[lay.phi_start + i]
            rt_s = dat.rt_lower[sl]
            dst_s = r_wl[sl]
            rr_i = r_right[i]
            for m in range(m_l):
                _world_rot_into(rt_s[m], rr_i, phi - dpsi_l[m], m_tmp, ry9, ry33, dst_s[m])

    ptr = start_ptr
    has_ch = lay.slot_pos[SLOT_CHEST] >= 0 and dat.has_rt_lower[SLOT_CHEST]
    has_hp = lay.slot_pos[SLOT_HIP] >= 0 and dat.has_rt_lower[SLOT_HIP]
    has_wa = lay.has_waist and lay.slot_pos[SLOT_WAIST] >= 0 and dat.has_rt_lower[SLOT_WAIST]
    r_ch = r_wl[SLOT_CHEST]
    r_hp = r_wl[SLOT_HIP]
    r_wa = r_wl[SLOT_WAIST]

    if n_torso_twist > 0:
        if has_ch and has_hp:
            tw_scale = (1.0 / 0.48) * pri.twist_norm_inv
            if n_torso_twist == 2 and has_wa:
                for m in range(m_l):
                    sin_tw = _dot3(_col(r_ch[m], 0), _col(r_wa[m], 2))
                    cos_tw = _dot3(_col(r_ch[m], 0), _col(r_wa[m], 0))
                    tw_ch_wa = math.atan2(sin_tw, cos_tw) if (sin_tw * sin_tw + cos_tw * cos_tw > 1e-12) else 0.0
                    out_res[ptr] = tw_ch_wa * (dat.sqrt_lower_w[m] * tw_scale)
                    ptr += 1
                for m in range(m_l):
                    sin_tw = _dot3(_col(r_wa[m], 0), _col(r_hp[m], 2))
                    cos_tw = _dot3(_col(r_wa[m], 0), _col(r_hp[m], 0))
                    tw_wa_hp = math.atan2(sin_tw, cos_tw) if (sin_tw * sin_tw + cos_tw * cos_tw > 1e-12) else 0.0
                    out_res[ptr] = tw_wa_hp * (dat.sqrt_lower_w[m] * tw_scale)
                    ptr += 1
            else:
                for m in range(m_l):
                    sin_tw = _dot3(_col(r_ch[m], 0), _col(r_hp[m], 2))
                    cos_tw = _dot3(_col(r_ch[m], 0), _col(r_hp[m], 0))
                    tw_ch_hp = math.atan2(sin_tw, cos_tw) if (sin_tw * sin_tw + cos_tw * cos_tw > 1e-12) else 0.0
                    out_res[ptr] = tw_ch_hp * (dat.sqrt_lower_w[m] * tw_scale)
                    ptr += 1
        else:
            n_zero = n_torso_twist * m_l
            for idx in range(ptr, ptr + n_zero):
                out_res[idx] = 0.0
            ptr += n_zero

    if has_sag_roll:
        if has_ch:
            rt_ch0 = dat.rt_lower[SLOT_CHEST]
            sag_scale = (1.0 / 0.065) * pri.sag_roll_norm_inv
            for m in range(m_l):
                c0 = rt_ch0[m, 1, 1]
                if c0 < -1.0:
                    c0 = -1.0
                elif c0 > 1.0:
                    c0 = 1.0
                sin_t0 = math.sqrt(max(0.0, 1.0 - c0 * c0))
                gate = (sin_t0 - 0.18) / 0.18
                if gate < 0.0:
                    gate = 0.0
                elif gate > 1.0:
                    gate = 1.0
                out_res[ptr] = r_ch[m, 1, 0] * (dat.sqrt_lower_w[m] * gate * sag_scale)
                ptr += 1
        else:
            for idx in range(ptr, ptr + m_l):
                out_res[idx] = 0.0
            ptr += m_l

    if n_copl > 0:
        i_ch = lay.slot_pos[SLOT_CHEST]
        if i_ch >= 0 and dat.has_rt_lower[SLOT_CHEST]:
            rt_ch0 = dat.rt_lower[SLOT_CHEST]
            inv_copl_sig = pri.inv_copl_sig
            phi_ch = x[lay.phi_start + i_ch]
            dpsi_ch = np.empty(m_l, np.float64)
            dpsi_sl = np.empty(m_l, np.float64)
            _eval_drift(lay, i_ch, dat.b_l, 0, m_l, x, dpsi_ch)
            for si in range(2):
                sl = SLOT_HIP if si == 0 else SLOT_WAIST
                i_sl = lay.slot_pos[sl]
                active_slot = (
                    (i_sl >= 0 and dat.has_rt_lower[SLOT_HIP])
                    if si == 0
                    else (lay.has_waist and i_sl >= 0 and dat.has_rt_lower[SLOT_WAIST])
                )
                if not active_slot:
                    continue
                rt_sl0 = dat.rt_lower[sl]
                phi_sl = x[lay.phi_start + i_sl]
                _eval_drift(lay, i_sl, dat.b_l, 0, m_l, x, dpsi_sl)
                copl_sc = inv_copl_sig * pri.copl_norm_inv[si]
                for m in range(m_l):
                    c_ch0 = rt_ch0[m, 1, 1]
                    if c_ch0 < -1.0:
                        c_ch0 = -1.0
                    elif c_ch0 > 1.0:
                        c_ch0 = 1.0
                    sin_ch0 = math.sqrt(max(0.0, 1.0 - c_ch0 * c_ch0))
                    c_sl0 = rt_sl0[m, 1, 1]
                    if c_sl0 < -1.0:
                        c_sl0 = -1.0
                    elif c_sl0 > 1.0:
                        c_sl0 = 1.0
                    sin_sl0 = math.sqrt(max(0.0, 1.0 - c_sl0 * c_sl0))
                    w_ch = (sin_ch0 - 0.34) / 0.14
                    if w_ch < 0.0:
                        w_ch = 0.0
                    elif w_ch > 1.0:
                        w_ch = 1.0
                    w_sl = (sin_sl0 - 0.18) / 0.16
                    if w_sl < 0.0:
                        w_sl = 0.0
                    elif w_sl > 1.0:
                        w_sl = 1.0
                    u_ch0x = rt_ch0[m, 0, 1]
                    u_ch0z = rt_ch0[m, 2, 1]
                    sin_ch = math.hypot(u_ch0x, u_ch0z)
                    u_sl0x = rt_sl0[m, 0, 1]
                    u_sl0z = rt_sl0[m, 2, 1]
                    sin_sl = math.hypot(u_sl0x, u_sl0z)
                    if sin_ch <= 1e-6 or sin_sl <= 1e-6 or w_ch <= 0.0 or w_sl <= 0.0:
                        out_res[ptr] = 0.0
                        out_res[ptr + 1] = 0.0
                        ptr += 2
                    else:
                        a_ch = phi_ch - dpsi_ch[m]
                        c_ch = math.cos(a_ch)
                        s_ch = math.sin(a_ch)
                        ux_ch = (c_ch * u_ch0x + s_ch * u_ch0z) / sin_ch
                        uz_ch = (-s_ch * u_ch0x + c_ch * u_ch0z) / sin_ch
                        a_sl = phi_sl - dpsi_sl[m]
                        c_sl = math.cos(a_sl)
                        s_sl = math.sin(a_sl)
                        ux_sl = (c_sl * u_sl0x + s_sl * u_sl0z) / sin_sl
                        uz_sl = (-s_sl * u_sl0x + c_sl * u_sl0z) / sin_sl
                        sc = dat.sqrt_lower_w[m] * w_ch * w_sl * copl_sc
                        out_res[ptr] = (ux_sl - ux_ch) * sc
                        out_res[ptr + 1] = (uz_sl - uz_ch) * sc
                        ptr += 2
        else:
            n_extra = n_copl * 2 * m_l
            for idx in range(ptr, ptr + n_extra):
                out_res[idx] = 0.0
            ptr += n_extra
    return ptr


@njit(nogil=True, cache=True)
def _eval_bone_priors(
    lay: MapLayout,
    pri: MapPriors,
    b: np.ndarray,
    start_ptr: int,
    out_res: np.ndarray,
    stage_mode: int,
) -> int:
    ptr = start_ptr
    l_head = b[0]
    l_neck = b[1]
    l_sp = b[2]
    d_spl = b[3]
    l_hip = b[4]
    w_hip = b[5]
    l_th = b[6]
    l_ti = b[7]
    h_ank = b[8]
    w_sh = b[9]
    d_sh = b[10]
    l_ua = b[11]
    l_la = b[12]
    h_est = l_neck + l_sp + l_hip + l_th + l_ti + h_ank
    if h_est < 0.80:
        h_est = 0.80
    sig_d_spl = 0.018 if lay.has_waist else 0.005
    th_den = l_th if l_th > 0.15 else 0.15

    if pri.fixed_bone_lengths and pri.has_fixed_bones_ref and pri.use_calibrated_fixed_ratios:
        bf = pri.fixed_bones_ref
        h_fix = pri.fixed_height_ref
        if stage_mode == STAGE_ARM:
            for idx in range(ptr, ptr + 11):
                out_res[idx] = 0.0
            ptr += 11
        else:
            bf6_den = bf[6] if bf[6] > 0.15 else 0.15
            out_res[ptr + 0] = (h_est - h_fix) / PRIOR_EYE_HEIGHT_SIGMA_M
            out_res[ptr + 1] = (l_head - pri.l_head_ref) / pri.sig_head
            out_res[ptr + 2] = (l_neck / h_est - bf[1] / h_fix) / PRIOR_NECK_SIGMA
            out_res[ptr + 3] = (l_sp / h_est - bf[2] / h_fix) / PRIOR_SPINE_SIGMA
            out_res[ptr + 4] = (d_spl - bf[3]) / sig_d_spl
            out_res[ptr + 5] = (l_hip / h_est - bf[4] / h_fix) / PRIOR_HIP_SIGMA
            out_res[ptr + 6] = (w_hip / h_est - bf[5] / h_fix) / PRIOR_W_HIP_SIGMA
            out_res[ptr + 7] = (l_th / h_est - bf[6] / h_fix) / PRIOR_THIGH_SIGMA
            out_res[ptr + 8] = (l_ti / h_est - bf[7] / h_fix) / PRIOR_TIBIA_SIGMA
            out_res[ptr + 9] = (h_ank / h_est - bf[8] / h_fix) / PRIOR_ANKLE_SIGMA
            out_res[ptr + 10] = (l_ti / th_den - bf[7] / bf6_den) / PRIOR_CRURAL_SIGMA
            ptr += 11
        if stage_mode == STAGE_BODY:
            for idx in range(ptr, ptr + 4):
                out_res[idx] = 0.0
            return ptr + 4
        if math.isfinite(pri.calibrated_w_sh_m):
            out_res[ptr + 0] = (w_sh - pri.calibrated_w_sh_m) / 0.002
        else:
            out_res[ptr + 0] = (w_sh / h_est - bf[9] / h_fix) / PRIOR_W_SH_SIGMA
        out_res[ptr + 1] = (d_sh / h_est - bf[10] / h_fix) / PRIOR_D_SH_SIGMA
        out_res[ptr + 2] = (l_ua / h_est - bf[11] / h_fix) / PRIOR_UA_SIGMA
        out_res[ptr + 3] = (l_la / h_est - bf[12] / h_fix) / PRIOR_LA_SIGMA
        return ptr + 4

    if stage_mode == STAGE_ARM:
        for idx in range(ptr, ptr + 11):
            out_res[idx] = 0.0
        ptr += 11
    else:
        out_res[ptr + 0] = (h_est - PRIOR_EYE_HEIGHT_M) / PRIOR_EYE_HEIGHT_SIGMA_M
        out_res[ptr + 1] = (l_head - pri.l_head_ref) / pri.sig_head
        out_res[ptr + 2] = (l_neck / h_est - PRIOR_NECK_RATIO) / PRIOR_NECK_SIGMA
        out_res[ptr + 3] = (l_sp / h_est - PRIOR_SPINE_RATIO) / PRIOR_SPINE_SIGMA
        out_res[ptr + 4] = d_spl / sig_d_spl
        out_res[ptr + 5] = (l_hip / h_est - PRIOR_HIP_RATIO) / PRIOR_HIP_SIGMA
        out_res[ptr + 6] = (w_hip / h_est - PRIOR_W_HIP_RATIO) / PRIOR_W_HIP_SIGMA
        out_res[ptr + 7] = (l_th / h_est - PRIOR_THIGH_RATIO) / PRIOR_THIGH_SIGMA
        out_res[ptr + 8] = (l_ti / h_est - PRIOR_TIBIA_RATIO) / PRIOR_TIBIA_SIGMA
        out_res[ptr + 9] = (h_ank / h_est - PRIOR_ANKLE_RATIO) / PRIOR_ANKLE_SIGMA
        out_res[ptr + 10] = (l_ti / th_den - PRIOR_CRURAL_RATIO) / PRIOR_CRURAL_SIGMA
        ptr += 11
    if stage_mode == STAGE_BODY:
        for idx in range(ptr, ptr + 4):
            out_res[idx] = 0.0
        return ptr + 4
    if math.isfinite(pri.calibrated_w_sh_m):
        out_res[ptr + 0] = (w_sh - pri.calibrated_w_sh_m) / 0.002
    else:
        out_res[ptr + 0] = (w_sh / h_est - PRIOR_W_SH_RATIO) / PRIOR_W_SH_SIGMA
    out_res[ptr + 1] = (d_sh / h_est - PRIOR_D_SH_RATIO) / PRIOR_D_SH_SIGMA
    out_res[ptr + 2] = (l_ua / h_est - PRIOR_UA_RATIO) / PRIOR_UA_SIGMA
    out_res[ptr + 3] = (l_la / h_est - PRIOR_LA_RATIO) / PRIOR_LA_SIGMA
    return ptr + 4


@njit(nogil=True, cache=True)
def _eval_priors(
    lay: MapLayout,
    dat: MapData,
    pri: MapPriors,
    x: np.ndarray,
    b: np.ndarray,
    r_right: np.ndarray,
    r_wl: np.ndarray,
    refresh_torso_rwl: bool,
    out_res: np.ndarray,
    stage_mode: int,
) -> None:
    y_floor = x[lay.idx_floor]
    psi0 = x[lay.idx_psi0]
    w6t = x[lay.idx_w6t]

    ptr = lay.n_data
    if lay.solve_bones:
        ptr = _eval_bone_priors(lay, pri, b, ptr, out_res, stage_mode)

    if stage_mode == STAGE_ARM:
        out_res[ptr + 0] = 0.0
        out_res[ptr + 1] = 0.0
        out_res[ptr + 2] = 0.0
        ptr += 3
    else:
        out_res[ptr + 0] = (y_floor - pri.y_ref_kin) / 3.0
        out_res[ptr + 1] = wrap_rad(psi0 - pri.psi_body0_init) / 1.50
        out_res[ptr + 2] = (w6t - 0.68) / 0.045
        ptr += 3

    for i in range(lay.k):
        slot = lay.active_slots[i]
        is_arm = (slot == SLOT_L_UA) or (slot == SLOT_R_UA)
        active = (stage_mode == STAGE_ALL) or ((stage_mode == STAGE_ARM) == is_arm)
        out_res[ptr] = (wrap_rad(x[lay.dy_start + i]) / pri.sig_dy_arr[i]) if active else 0.0
        ptr += 1
    for i in range(lay.k):
        slot = lay.active_slots[i]
        is_arm = (slot == SLOT_L_UA) or (slot == SLOT_R_UA)
        active = (stage_mode == STAGE_ALL) or ((stage_mode == STAGE_ARM) == is_arm)
        if active:
            out_res[ptr + 0] = x[lay.dxz_start + 2 * i] / pri.sig_dx_arr[i]
            out_res[ptr + 1] = x[lay.dxz_start + 2 * i + 1] / pri.sig_dz_arr[i]
        else:
            out_res[ptr + 0] = 0.0
            out_res[ptr + 1] = 0.0
        ptr += 2
    for i in range(lay.k):
        slot = lay.active_slots[i]
        is_arm = (slot == SLOT_L_UA) or (slot == SLOT_R_UA)
        active = (stage_mode == STAGE_ALL) or ((stage_mode == STAGE_ARM) == is_arm)
        out_res[ptr] = (wrap_rad(x[lay.phi_start + i] - pri.phi_init[slot]) / 2.5) if active else 0.0
        ptr += 1

    inv_ux = 1.0 / 0.07
    inv_uy = 1.0 / 0.20
    inv_uz = 1.0 / 0.09

    u_idx = lay.u_edges_start
    u_off = 0
    for e in range(lay.n_svf_edges):
        p_k = lay.svf_edge_p[e]
        active = (stage_mode == STAGE_ALL) or ((stage_mode == STAGE_ARM) == lay.svf_edge_is_arm[e])
        if p_k != SLOT_HMD:
            if active:
                out_res[ptr + 0] = (x[u_idx + 0] - pri.u_edge_prior[u_off + 0]) * inv_ux
                out_res[ptr + 1] = (x[u_idx + 1] - pri.u_edge_prior[u_off + 1]) * inv_uy
                out_res[ptr + 2] = (x[u_idx + 2] - pri.u_edge_prior[u_off + 2]) * inv_uz
            else:
                out_res[ptr + 0] = 0.0
                out_res[ptr + 1] = 0.0
                out_res[ptr + 2] = 0.0
            u_idx += 3
            u_off += 3
            ptr += 3
        if active:
            out_res[ptr + 0] = (x[u_idx + 0] - pri.u_edge_prior[u_off + 0]) * inv_ux
            out_res[ptr + 1] = (x[u_idx + 1] - pri.u_edge_prior[u_off + 1]) * inv_uy
            out_res[ptr + 2] = (x[u_idx + 2] - pri.u_edge_prior[u_off + 2]) * inv_uz
        else:
            out_res[ptr + 0] = 0.0
            out_res[ptr + 1] = 0.0
            out_res[ptr + 2] = 0.0
        u_idx += 3
        u_off += 3
        ptr += 3

    # R8: Physical MEMS yaw-drift prior (Card-6: Pseudo-Huber or Student-t(1))
    if lay.enable_drift and lay.n_free_k > 0:
        n_knots = lay.n_knots
        n_seg = n_knots - 1
        inv_sig_bias = pri.drift_inv_sig_bias
        inv_q_bi = pri.drift_inv_q_bi
        inv_sig_jump = pri.drift_inv_sig_jump
        full_drift_c = np.empty(n_knots, np.float64)
        for dsi in range(lay.n_drift_slots):
            base = lay.drift_start + dsi * lay.n_free_k
            is_arm_drift = lay.is_arm_param[base]
            if (stage_mode == STAGE_BODY and is_arm_drift) or (stage_mode == STAGE_ARM and not is_arm_drift):
                for idx in range(ptr, ptr + n_seg):
                    out_res[idx] = 0.0
                ptr += n_seg
                continue
            for j in range(n_knots):
                full_drift_c[j] = 0.0
            for c in range(lay.n_free_k):
                full_drift_c[pri.free_cols[c]] = x[base + c]
            j = 0
            while j < n_seg:
                if pri.drift_is_break[j]:
                    out_res[ptr] = (full_drift_c[j + 1] - full_drift_c[j]) * inv_sig_jump
                    ptr += 1
                    j += 1
                else:
                    seg_start = j
                    while j < n_seg and (not pri.drift_is_break[j]):
                        j += 1
                    seg_end = j
                    seg_dur = pri.knot_t[seg_end] - pri.knot_t[seg_start]
                    if seg_dur < 1.0:
                        seg_dur = 1.0
                    z_rate = ((full_drift_c[seg_end] - full_drift_c[seg_start]) / seg_dur) * inv_sig_bias
                    if pri.r8_use_pseudo_huber or (is_arm_drift and pri.r8_arm_use_pseudo_huber):
                        out_res[ptr] = pseudo_huber_residual(z_rate, pri.r8_pseudo_huber_d)
                    else:
                        out_res[ptr] = student_t1_residual(z_rate, 1.0)
                    ptr += 1
                    for k_seg in range(seg_start, seg_end - 1):
                        r_cur = (full_drift_c[k_seg + 1] - full_drift_c[k_seg]) / pri.drift_knot_dt[k_seg]
                        r_next = (full_drift_c[k_seg + 2] - full_drift_c[k_seg + 1]) / pri.drift_knot_dt[k_seg + 1]
                        dt_mid = 0.5 * (pri.drift_knot_dt[k_seg] + pri.drift_knot_dt[k_seg + 1])
                        if dt_mid < 1.0:
                            dt_mid = 1.0
                        out_res[ptr] = (r_next - r_cur) * inv_q_bi / math.sqrt(dt_mid)
                        ptr += 1

    if lay.idx_arm_ksta >= 0:
        out_res[ptr] = ((x[lay.idx_arm_ksta] - ARM_KSTA_PRIOR_MU) / ARM_KSTA_PRIOR_SIG) if stage_mode != STAGE_BODY else 0.0
        ptr += 1
    if stage_mode == STAGE_ARM:
        for idx in range(ptr, lay.n_tot):
            out_res[idx] = 0.0
        return

    n_tp = pri.torso_dy_coh_pairs.shape[0]
    for pi in range(n_tp):
        out_res[ptr] = (
            wrap_rad(x[lay.dy_start + pri.torso_dy_coh_pairs[pi, 0]] - x[lay.dy_start + pri.torso_dy_coh_pairs[pi, 1]])
            / 0.12
        )
        ptr += 1
    n_lg = pri.leg_dy_coh_slots.size
    if n_lg > 0:
        i_hp_coh = lay.slot_pos[SLOT_HIP]
        dy_hp = x[lay.dy_start + i_hp_coh] if i_hp_coh >= 0 else 0.0
        for li in range(n_lg):
            out_res[ptr] = wrap_rad(x[lay.dy_start + pri.leg_dy_coh_slots[li]] - dy_hp) / 0.15
            ptr += 1
    _eval_torso_priors(lay, dat, pri, x, r_right, r_wl, refresh_torso_rwl, ptr, out_res)


# ---------------------------------------------------------------------------
# Public K5 Entry Points
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def residuals(
    prob: MapProblem,
    fw: FrozenWeights,
    x: np.ndarray,
    data_w: np.ndarray,
    use_w: bool,
    chain_mask: int,
    stage_mode: int,
    out_res: np.ndarray,
) -> None:
    """Evaluate active MAP residual blocks respecting stage_mode and chain_mask (UCS:9392-9459)."""
    lay = prob.layout
    dat = prob.data
    pri = prob.priors
    b = x if lay.solve_bones else pri.bones_fixed_vec

    if stage_mode == STAGE_BODY:
        if (chain_mask & BIT_R4) != 0 and lay.r4_len > 0:
            for idx in range(lay.r4_start, lay.r4_start + lay.r4_len):
                out_res[idx] = 0.0
        eff_mask = chain_mask & (~BIT_R4)
    elif stage_mode == STAGE_ARM:
        if (chain_mask & BIT_R1) != 0 and lay.r1_len > 0:
            for idx in range(lay.r1_start, lay.r1_start + lay.r1_len):
                out_res[idx] = 0.0
        if (chain_mask & BIT_R236) != 0 and lay.r236_len > 0:
            for idx in range(lay.r236_start, lay.r236_start + lay.r236_len):
                out_res[idx] = 0.0
        eff_mask = chain_mask & (BIT_R4 | BIT_R5 | BIT_PRIOR)
    else:
        eff_mask = chain_mask

    need_r_right_for_torso_prior = (
        (stage_mode != STAGE_ARM)
        and ((eff_mask & BIT_PRIOR) != 0)
        and (pri.n_torso_twist_pairs > 0 or pri.has_chest_sag_roll or pri.n_spine_copl_slots > 0)
        and (((eff_mask & BIT_R236) == 0) or (lay.r236_len == 0))
    )
    need_r_right = ((eff_mask & (BIT_R236 | BIT_R4 | BIT_R5)) != 0) or need_r_right_for_torso_prior
    r_right = _compute_slot_r_right(lay, x) if need_r_right else np.empty((0, 3, 3), np.float64)

    need_r_wl = ((eff_mask & BIT_R236) != 0 and lay.r236_len > 0) or need_r_right_for_torso_prior
    r_wl = np.empty((MAX_BODY_SLOTS, lay.m_l, 3, 3), np.float64) if need_r_wl else np.empty((0, 0, 3, 3), np.float64)

    if (eff_mask & BIT_R1) != 0 and lay.r1_len > 0:
        _eval_head(lay, dat, fw, b[0], b[1], use_w, data_w, out_res)
    if (eff_mask & BIT_R236) != 0 and lay.r236_len > 0:
        _eval_torso_leg(lay, dat, pri, fw, x, b, r_right, r_wl, use_w, data_w, out_res)
    if (eff_mask & BIT_R4) != 0 and lay.r4_len > 0:
        _eval_arms(lay, dat, fw, x, b, r_right, use_w, data_w, out_res)
    if (eff_mask & BIT_R5) != 0 and lay.r5_len > 0:
        _eval_svf(lay, dat, x, b, r_right, use_w, data_w, out_res, stage_mode)
    if (eff_mask & BIT_PRIOR) != 0:
        _eval_priors(lay, dat, pri, x, b, r_right, r_wl, need_r_right_for_torso_prior, out_res, stage_mode)


@njit(nogil=True, cache=True)
def objective(r: np.ndarray, n_tot: int, huber_k: float) -> float:
    """Evaluate L2 (huber_k <= 0) or Huber (huber_k > 0) MAP objective."""
    cost = 0.0
    if huber_k > 0.0:
        k2 = huber_k * huber_k
        for i in range(n_tot):
            v = r[i]
            z = v * v
            cost += (0.5 * z) if (z <= k2) else (huber_k * abs(v) - 0.5 * k2)
    else:
        for i in range(n_tot):
            v = r[i]
            cost += 0.5 * v * v
    return cost


@njit(nogil=True, cache=True)
def jacobian_normal_eq(
    prob: MapProblem,
    fw: FrozenWeights,
    x: np.ndarray,
    data_w: np.ndarray,
    use_w: bool,
    huber_k: float,
    stage_mode: int,
    r0: np.ndarray,
    jac: np.ndarray,
    hess: np.ndarray,
    g_vec: np.ndarray,
) -> None:
    """Block-sparse forward-difference Jacobian (p_dim, n_tot) and normal equations H, g (UCS:9479-9592)."""
    lay = prob.layout
    pri = prob.priors
    p_dim = lay.p_dim
    n_tot = lay.n_tot

    if stage_mode == STAGE_BODY:
        stage_block_mask = BIT_R1 | BIT_R236 | BIT_R5 | BIT_PRIOR
    elif stage_mode == STAGE_ARM:
        stage_block_mask = BIT_R4 | BIT_R5 | BIT_PRIOR
    else:
        stage_block_mask = BIT_ALL

    w_loss = np.empty(n_tot, np.float64)
    if huber_k > 0.0:
        for i in range(n_tot):
            av = abs(r0[i])
            w_loss[i] = 1.0 if av <= huber_k else (huber_k / av)
    else:
        for i in range(n_tot):
            w_loss[i] = 1.0

    r_pert = np.empty(n_tot, np.float64)
    for j in range(p_dim):
        if (stage_mode == STAGE_BODY and lay.is_arm_param[j]) or (stage_mode == STAGE_ARM and not lay.is_arm_param[j]):
            continue
        xj = x[j]
        base_eps = 1e-6 if ((lay.solve_bones and j < 13) or j == lay.idx_floor) else 1e-5
        axj = abs(xj)
        h_step = base_eps * (axj if axj > 1.0 else 1.0)
        if xj + h_step > pri.ub[j]:
            h_step = -h_step
        x_next = xj + h_step
        if x_next < pri.lb[j]:
            x_next = pri.lb[j]
        elif x_next > pri.ub[j]:
            x_next = pri.ub[j]
        actual_h = x_next - xj
        mask_j = lay.param_mask[j] & stage_block_mask
        if abs(actual_h) < 1e-12:
            for b_i in range(5):
                if (mask_j & lay.block_bits[b_i]) != 0 and lay.block_lens[b_i] > 0:
                    st = lay.block_starts[b_i]
                    en = st + lay.block_lens[b_i]
                    for i in range(st, en):
                        jac[j, i] = 0.0
            continue
        x[j] = x_next
        residuals(prob, fw, x, data_w, use_w, mask_j, stage_mode, r_pert)
        x[j] = xj
        inv_h = 1.0 / actual_h
        for b_i in range(5):
            if (mask_j & lay.block_bits[b_i]) != 0:
                st = lay.block_starts[b_i]
                en = st + lay.block_lens[b_i]
                for i in range(st, en):
                    jac[j, i] = (r_pert[i] - r0[i]) * inv_h

    for a in range(p_dim):
        g_vec[a] = 0.0
        for c in range(p_dim):
            hess[a, c] = 0.0

    for a in range(p_dim):
        if (stage_mode == STAGE_BODY and lay.is_arm_param[a]) or (stage_mode == STAGE_ARM and not lay.is_arm_param[a]):
            continue
        mask_a = lay.param_mask[a] & stage_block_mask
        ga = 0.0
        for b_i in range(5):
            if (mask_a & lay.block_bits[b_i]) != 0:
                st = lay.block_starts[b_i]
                en = st + lay.block_lens[b_i]
                for i in range(st, en):
                    ga += jac[a, i] * w_loss[i] * r0[i]
        g_vec[a] = ga
        for c in range(a, p_dim):
            if (stage_mode == STAGE_BODY and lay.is_arm_param[c]) or (
                stage_mode == STAGE_ARM and not lay.is_arm_param[c]
            ):
                continue
            shared = mask_a & lay.param_mask[c]
            if shared == 0:
                continue
            s = 0.0
            for b_i in range(5):
                if (shared & lay.block_bits[b_i]) != 0:
                    st = lay.block_starts[b_i]
                    en = st + lay.block_lens[b_i]
                    for i in range(st, en):
                        s += jac[a, i] * w_loss[i] * jac[c, i]
            hess[a, c] = s
            hess[c, a] = s


@njit(nogil=True, cache=True)
def box_lm_step(
    prob: MapProblem,
    fw: FrozenWeights,
    x: np.ndarray,
    data_w: np.ndarray,
    use_w: bool,
    huber_k: float,
    ftol: float,
    xtol: float,
    stage_mode: int,
    f0: float,
    lam: float,
    r0: np.ndarray,
    jac: np.ndarray,
    hess: np.ndarray,
) -> tuple[int, float, float]:
    """Execute one projected box-constrained LM iteration (UCS:9622-9719).

    Returns (status, f0_new, lam_new): status 0=rejected/stop, 1=accepted_continue, 2=converged.
    """
    lay = prob.layout
    pri = prob.priors
    p_dim = lay.p_dim
    n_tot = lay.n_tot

    g_vec = np.empty(p_dim, np.float64)
    jacobian_normal_eq(prob, fw, x, data_w, use_w, huber_k, stage_mode, r0, jac, hess, g_vec)

    d_scale = np.empty(p_dim, np.float64)
    fixed = np.empty(p_dim, np.bool_)
    max_proj_grad = 0.0
    for j in range(p_dim):
        frozen_by_stage = (stage_mode == STAGE_BODY and lay.is_arm_param[j]) or (
            stage_mode == STAGE_ARM and not lay.is_arm_param[j]
        )
        if frozen_by_stage:
            d_scale[j] = 1.0
            fixed[j] = True
            continue
        hd = hess[j, j]
        sd = math.sqrt(hd if hd > 0.0 else 0.0)
        d_scale[j] = sd if sd > 1e-3 else 1e-3
        at_lb = (x[j] <= pri.lb[j] + 1e-12) and (g_vec[j] > 0.0)
        at_ub = (x[j] >= pri.ub[j] - 1e-12) and (g_vec[j] < 0.0)
        fixed[j] = at_lb or at_ub
        if not fixed[j]:
            ag = abs(g_vec[j])
            if ag > max_proj_grad:
                max_proj_grad = ag
    if max_proj_grad < 1e-9:
        return 2, f0, lam

    a_flat = np.empty(p_dim * p_dim, np.float64)
    l_flat = np.empty(p_dim * p_dim, np.float64)
    rhs = np.empty(p_dim, np.float64)
    dx = np.empty(p_dim, np.float64)
    x_trial = np.empty(p_dim, np.float64)
    s_step = np.empty(p_dim, np.float64)
    r_trial = np.empty(n_tot, np.float64)

    for _ in range(14):
        for a in range(p_dim):
            a_off = a * p_dim
            for c in range(p_dim):
                a_flat[a_off + c] = hess[a, c]
        for j in range(p_dim):
            if fixed[j]:
                j_off = j * p_dim
                for c in range(p_dim):
                    a_flat[j_off + c] = 0.0
                    a_flat[c * p_dim + j] = 0.0
                a_flat[j_off + j] = 1.0
                rhs[j] = 0.0
            else:
                a_flat[j * p_dim + j] += lam * d_scale[j] * d_scale[j] + 1e-10
                rhs[j] = -g_vec[j]
        ok_chol = solve_spd_cholesky(p_dim, a_flat, rhs, dx, l_flat, 1e-12, True)
        if not ok_chol:
            lam = lam * 10.0
            if lam < 1e-4:
                lam = 1e-4
            if lam > 1e8:
                lam = 1e8
            continue
        max_step = 0.0
        max_x = 1.0
        for j in range(p_dim):
            if fixed[j]:
                xt = x[j]
            else:
                xt = x[j] + dx[j]
                if xt < pri.lb[j]:
                    xt = pri.lb[j]
                elif xt > pri.ub[j]:
                    xt = pri.ub[j]
            x_trial[j] = xt
            s_step[j] = xt - x[j]
            asv = abs(s_step[j])
            if asv > max_step:
                max_step = asv
            axv = abs(x[j])
            if axv > max_x:
                max_x = axv
        if max_step < 1e-13:
            break

        residuals(prob, fw, x_trial, data_w, use_w, BIT_ALL, stage_mode, r_trial)
        f_trial = objective(r_trial, n_tot, huber_k)
        if math.isfinite(f_trial) and f_trial < f0:
            act_red = f0 - f_trial
            pred_lin = 0.0
            pred_quad = 0.0
            for a in range(p_dim):
                pred_lin += g_vec[a] * s_step[a]
                hs = 0.0
                for c in range(p_dim):
                    hs += hess[a, c] * s_step[c]
                pred_quad += s_step[a] * hs
            pred_red = -(pred_lin + 0.5 * pred_quad)
            rho = (act_red / pred_red) if pred_red > 1e-15 else 1.0
            for j in range(p_dim):
                x[j] = x_trial[j]
            for i in range(n_tot):
                r0[i] = r_trial[i]
            f0 = f_trial
            if rho > 0.75:
                lam = max(1e-7, lam * 0.3)
            elif rho < 0.25:
                lam = min(1e7, lam * 2.0)
            f_scale = f0 if f0 > 1.0 else 1.0
            if act_red <= ftol * f_scale and max_step <= xtol * max_x:
                return 2, f0, lam
            return 1, f0, lam
        else:
            lam = lam * 5.0
            if lam < 1e-4:
                lam = 1e-4
            if lam > 1e8:
                lam = 1e8
            if lam >= 1e8:
                break
    return 0, f0, lam


# ---------------------------------------------------------------------------
# Stage 4 Central-Difference Jacobian, Decoupled Hessians, & Z_2 Deviance
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def central_diff_jacobian(
    prob: MapProblem,
    fw: FrozenWeights,
    x_eval: np.ndarray,
    w_irls_eval: np.ndarray,
    jac: np.ndarray,
) -> None:
    """Compute central-difference weighted Jacobian into jac (p_dim, n_tot) (UCS:10643-10669)."""
    lay = prob.layout
    pri = prob.priors
    p_dim = lay.p_dim
    n_tot = lay.n_tot
    for j in range(p_dim):
        for i in range(n_tot):
            jac[j, i] = 0.0
    r_plus = np.empty(n_tot, np.float64)
    r_minus = np.empty(n_tot, np.float64)
    for j in range(p_dim):
        eps = 1e-5 if ((lay.solve_bones and j < 14) or j == lay.idx_floor) else 1e-4
        xj = x_eval[j]
        xp = xj + eps
        if xp > pri.ub[j]:
            xp = pri.ub[j]
        xm = xj - eps
        if xm < pri.lb[j]:
            xm = pri.lb[j]
        step = xp - xm
        if step < 1e-9:
            continue
        mask_j = lay.param_mask[j]
        x_eval[j] = xp
        residuals(prob, fw, x_eval, w_irls_eval, True, mask_j, STAGE_ALL, r_plus)
        x_eval[j] = xm
        residuals(prob, fw, x_eval, w_irls_eval, True, mask_j, STAGE_ALL, r_minus)
        x_eval[j] = xj
        inv_step = 1.0 / step
        for b_i in range(5):
            if (mask_j & lay.block_bits[b_i]) != 0:
                st = lay.block_starts[b_i]
                en = st + lay.block_lens[b_i]
                for i in range(st, en):
                    jac[j, i] = (r_plus[i] - r_minus[i]) * inv_step


@njit(nogil=True, cache=True)
def _dot_jac_range(jac: np.ndarray, a: int, c: int, st: int, en: int) -> float:
    s = 0.0
    for i in range(st, en):
        s += jac[a, i] * jac[c, i]
    return s


@njit(nogil=True, cache=True)
def _r236_sub_block_dots(
    lay: MapLayout,
    jac: np.ndarray,
    a: int,
    c: int,
    block_inflate: np.ndarray,
) -> tuple[float, float]:
    m_l = lay.m_l
    m_diff = m_l - 1 if m_l > 1 else 0
    r2_len = m_l * 2 + m_diff * 2
    ptr = lay.r236_start
    sd = 0.0
    sd_disp = 0.0
    if lay.has_leg_l:
        s_r2l = _dot_jac_range(jac, a, c, ptr, ptr + r2_len)
        sd += s_r2l
        sd_disp += block_inflate[1] * s_r2l
        ptr += r2_len
        r6_len_l = m_l * 3 + (m_l * 3 if lay.has_foot_l else 0)
        s_r6l = _dot_jac_range(jac, a, c, ptr, ptr + r6_len_l)
        sd += s_r6l
        sd_disp += block_inflate[3] * s_r6l
        ptr += r6_len_l
    if lay.has_leg_r:
        s_r2r = _dot_jac_range(jac, a, c, ptr, ptr + r2_len)
        sd += s_r2r
        sd_disp += block_inflate[2] * s_r2r
        ptr += r2_len
        r6_len_r = m_l * 3 + (m_l * 3 if lay.has_foot_r else 0)
        s_r6r = _dot_jac_range(jac, a, c, ptr, ptr + r6_len_r)
        sd += s_r6r
        sd_disp += block_inflate[3] * s_r6r
        ptr += r6_len_r
    if lay.has_leg_l or lay.has_leg_r:
        s_r3 = _dot_jac_range(jac, a, c, ptr, ptr + m_l)
        sd += s_r3
        sd_disp += block_inflate[4] * s_r3
    return sd, sd_disp


@njit(nogil=True, cache=True)
def central_diff_hessians(
    prob: MapProblem,
    jac: np.ndarray,
    block_inflate: np.ndarray,
    svf_edge_kappa: np.ndarray,
    svf_edge_inflate: np.ndarray,
    body_idx: np.ndarray,
    arm_idx: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Accumulate decoupled BB, AA, and AB Hessians with split 7-block dispersion (UCS:10350-10507)."""
    lay = prob.layout
    p_b = body_idx.size
    p_a = arm_idx.size
    n_data = lay.n_data
    n_tot = lay.n_tot
    m_s = lay.m_s
    n_svf_edges = lay.n_svf_edges
    arm_bone_prior_start = (n_data + 11) if lay.solve_bones else n_tot
    arm_bone_prior_end = (n_data + 15) if lay.solve_bones else n_tot

    h_data_bb = np.zeros(p_b * p_b, np.float64)
    h_data_disp_bb = np.zeros(p_b * p_b, np.float64)
    h_prior_bb = np.zeros(p_b * p_b, np.float64)
    h_data_aa = np.zeros(p_a * p_a, np.float64)
    h_data_disp_aa = np.zeros(p_a * p_a, np.float64)
    h_prior_aa = np.zeros(p_a * p_a, np.float64)
    h_tot_ab = np.zeros(p_a * p_b, np.float64)
    h_prior_ab = np.zeros(p_a * p_b, np.float64)

    # 1) Body-Body blocks (zero R4, zero arm R5, zero arm-bone priors)
    for bi in range(p_b):
        a = body_idx[bi]
        mask_a = lay.param_mask[a]
        for ci in range(bi, p_b):
            c = body_idx[ci]
            shared = mask_a & lay.param_mask[c]
            if shared == 0:
                continue
            sd = 0.0
            sd_disp = 0.0
            if (shared & BIT_R1) != 0 and lay.block_lens[0] > 0:
                sb = _dot_jac_range(jac, a, c, lay.block_starts[0], lay.block_starts[0] + lay.block_lens[0])
                sd += sb
                sd_disp += block_inflate[0] * sb
            if (shared & BIT_R236) != 0 and lay.block_lens[1] > 0:
                d0, d1 = _r236_sub_block_dots(lay, jac, a, c, block_inflate)
                sd += d0
                sd_disp += d1
            if (shared & BIT_R5) != 0 and lay.block_lens[3] > 0:
                st = lay.block_starts[3]
                en = st + lay.block_lens[3]
                if n_svf_edges > 0 and m_s > 0:
                    for e in range(n_svf_edges):
                        if lay.svf_edge_is_arm[e]:
                            continue
                        e_st = st + e * m_s * 3
                        se = _dot_jac_range(jac, a, c, e_st, e_st + m_s * 3)
                        sd += svf_edge_kappa[e] * se
                        sd_disp += svf_edge_inflate[e] * se
                if lay.has_hip_width_r5:
                    hw_idx = st + n_svf_edges * m_s * 3
                    if hw_idx < en:
                        shw = jac[a, hw_idx] * jac[c, hw_idx]
                        sd += shw
                        sd_disp += shw
            h_data_bb[bi * p_b + ci] = sd
            h_data_bb[ci * p_b + bi] = sd
            h_data_disp_bb[bi * p_b + ci] = sd_disp
            h_data_disp_bb[ci * p_b + bi] = sd_disp
            if (shared & BIT_PRIOR) != 0:
                sp = _dot_jac_range(jac, a, c, n_data, arm_bone_prior_start)
                if arm_bone_prior_end < n_tot:
                    sp += _dot_jac_range(jac, a, c, arm_bone_prior_end, n_tot)
                h_prior_bb[bi * p_b + ci] = sp
                h_prior_bb[ci * p_b + bi] = sp

    # 2) Arm-Arm blocks (R4 + arm R5 + arm priors)
    for ai in range(p_a):
        a = arm_idx[ai]
        mask_a = lay.param_mask[a]
        for ci in range(ai, p_a):
            c = arm_idx[ci]
            shared = mask_a & lay.param_mask[c]
            if shared == 0:
                continue
            sd = 0.0
            sd_disp = 0.0
            if (shared & BIT_R4) != 0 and lay.block_lens[2] > 0:
                sb = _dot_jac_range(jac, a, c, lay.block_starts[2], lay.block_starts[2] + lay.block_lens[2])
                sd += sb
                sd_disp += block_inflate[5] * sb
            if (shared & BIT_R5) != 0 and lay.block_lens[3] > 0 and n_svf_edges > 0 and m_s > 0:
                st = lay.block_starts[3]
                for e in range(n_svf_edges):
                    if not lay.svf_edge_is_arm[e]:
                        continue
                    e_st = st + e * m_s * 3
                    se = _dot_jac_range(jac, a, c, e_st, e_st + m_s * 3)
                    sd += svf_edge_kappa[e] * se
                    sd_disp += svf_edge_inflate[e] * se
            h_data_aa[ai * p_a + ci] = sd
            h_data_aa[ci * p_a + ai] = sd
            h_data_disp_aa[ai * p_a + ci] = sd_disp
            h_data_disp_aa[ci * p_a + ai] = sd_disp
            if (shared & BIT_PRIOR) != 0:
                sp = _dot_jac_range(jac, a, c, n_data, n_tot)
                h_prior_aa[ai * p_a + ci] = sp
                h_prior_aa[ci * p_a + ai] = sp

    # 3) Arm-Body cross-Hessian H_AB (p_a x p_b)
    for ai in range(p_a):
        a = arm_idx[ai]
        mask_a = lay.param_mask[a]
        for bi in range(p_b):
            c = body_idx[bi]
            shared = mask_a & lay.param_mask[c]
            if shared == 0:
                continue
            sd = 0.0
            if (shared & BIT_R4) != 0 and lay.block_lens[2] > 0:
                sd += _dot_jac_range(jac, a, c, lay.block_starts[2], lay.block_starts[2] + lay.block_lens[2])
            if (shared & BIT_R5) != 0 and lay.block_lens[3] > 0 and n_svf_edges > 0 and m_s > 0:
                st = lay.block_starts[3]
                for e in range(n_svf_edges):
                    if not lay.svf_edge_is_arm[e]:
                        continue
                    e_st = st + e * m_s * 3
                    sd += svf_edge_kappa[e] * _dot_jac_range(jac, a, c, e_st, e_st + m_s * 3)
            sp = (
                _dot_jac_range(jac, a, c, arm_bone_prior_start, arm_bone_prior_end)
                if (lay.solve_bones and (shared & BIT_PRIOR) != 0)
                else 0.0
            )
            h_prior_ab[ai * p_b + bi] = sp
            h_tot_ab[ai * p_b + bi] = sd + sp

    return (
        h_data_bb,
        h_data_disp_bb,
        h_prior_bb,
        h_data_aa,
        h_data_disp_aa,
        h_prior_aa,
        h_tot_ab,
        h_prior_ab,
    )


@njit(nogil=True, cache=True)
def data_deviance(prob: MapProblem, res: np.ndarray, block_mask: int) -> float:
    """Evaluate Cauchy (c=2.5) pure data deviance across selected data blocks."""
    lay = prob.layout
    c2 = 2.5 * 2.5
    r5_data_len = lay.n_svf_edges * lay.m_s * 3
    d = 0.0
    for b_i in range(4):
        if (block_mask & lay.block_bits[b_i]) == 0:
            continue
        st = lay.block_starts[b_i]
        blen = lay.block_lens[b_i]
        if b_i == 3 and r5_data_len < blen:
            blen = r5_data_len
        en = st + blen
        for r_idx in range(st, en):
            r = res[r_idx]
            d += c2 * math.log1p((r * r) / c2)
    return d
