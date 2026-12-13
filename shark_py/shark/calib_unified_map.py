"""Stage 3-4 Unified Lie-Group MAP Bundle Adjustment, Laplace Covariance, Z_2 Check, and Floor Tie-In.

Orchestrates the MAP problem builder, Stage 3A (body) & Stage 3B (arms) Huber -> Cauchy IRLS
box-LM solvers (delegating hot residual/LM loops to calib_unified_map_kernels.py), Stage 4
dispersion/sandwich Laplace covariance, connected-subtree Z_2 ambiguity check, exogenous floor
tie-in, OTPE strap warm-start export, and SolveResult assembly.

Pure ASCII.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from shark_py.shark.calib_unified_map_kernels import (
    FrozenWeights,
    MapData,
    MapLayout,
    MapPriors,
    MapProblem,
    box_lm_step,
    central_diff_hessians,
    central_diff_jacobian,
    data_deviance,
    objective,
    residuals,
    update_frozen_weights,
)
from shark_py.shark.analytical_smooth_spine import compute_raw_deltas_rad_njit
from shark_py.shark.calib_unified_types import (
    ARM_KSTA_LB,
    ARM_KSTA_PRIOR_MU,
    ARM_KSTA_UB,
    BIT_ALL,
    BIT_PRIOR,
    BIT_R1,
    BIT_R236,
    BIT_R4,
    BIT_R5,
    BONE_CHEST,
    BONE_HEAD,
    BONE_HIP,
    BONE_HIPS_WIDTH,
    BONE_INTERNAL_LB,
    BONE_INTERNAL_UB,
    BONE_LOWER_ARM,
    BONE_LOWER_LEG,
    BONE_NECK,
    BONE_SHOULDERS_DISTANCE,
    BONE_SHOULDERS_WIDTH,
    BONE_UPPER_ARM,
    BONE_UPPER_CHEST,
    BONE_UPPER_LEG,
    BONE_WAIST,
    DRIFT_BOUND_RAD,
    SHORT_CAPTURE_ARM_DRIFT_MIN_SEC,
    SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG,
    max_physical_drift_rad,
    EYE_TO_FULL_RATIO,
    FLOOR_BOUND_PAD_M,
    MAX_BODY_SLOTS,
    NUM_BONES,
    PRIOR_EYE_HEIGHT_M,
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
    STRAP_GAMMA_OVERWRITE_THRESH,
    TOTAL_EDGE_SLOTS,
    U_EDGE_BOUND_M,
    W6T_LB,
    W6T_UB,
    ArmCoresetData,
    CaptureInput,
    PreprocessedCapture,
    SolveConfig,
    SolveResult,
    Stage0PolarityResult,
    Stage1AnchorResult,
    maybe_yield as _maybe_yield,
    Stage1AzimuthResult,
    Stage1RoleResult,
    Stage2CoresetResult,
    StrapFitCode,
    StrapPriorFitReport,
    TridiagVarPro,
    active_tree_edges,
    compute_stance_episodes,
    compute_stand_canonical_mount,
    is_calibrated_prior,
    is_custom_calibrated_shoulders_width,
    is_live_stand_lock,
    rot_y_batch,
    so3_exp_batch,
    so3_log_batch,
    tridiag_varpro_factor,
)
from shark_py.shark.ik_math import (
    DEG_TO_RAD,
    O24_IDX_IDENTITY,
    RAD_TO_DEG,
    mat3_to_quat_wxyz,
    solve_from_cholesky_in_place,
    solve_spd_cholesky,
    wrap_rad,
)
from shark_py.shark.otpe import (
    ALL_EDGES,
    EDGE_CHILD,
    EDGE_HIP_CHEST_DIRECT,
    EDGE_PARENT,
    MOUNT_ROT_INVALIDATE_DEG,
    _valid_geom,
    build_anat_cold_priors,
)
from shark_py.slimevr.math_quat import qto_mat3_s

_EMPTY_F64 = np.empty(0, dtype=np.float64)
_EMPTY_F64.setflags(write=False)

_SVF_EDGE_TO_OTPE: dict[tuple[int, int], tuple[int, bool]] = {
    (SLOT_WAIST, SLOT_HIP): (0, True),
    (SLOT_CHEST, SLOT_WAIST): (1, True),
    (SLOT_CHEST, SLOT_HIP): (EDGE_HIP_CHEST_DIRECT, True),
    (SLOT_HIP, SLOT_L_TH): (2, False),
    (SLOT_HIP, SLOT_R_TH): (3, False),
    (SLOT_L_TH, SLOT_L_SH): (4, False),
    (SLOT_R_TH, SLOT_R_SH): (5, False),
    (SLOT_CHEST, SLOT_L_UA): (6, False),
    (SLOT_CHEST, SLOT_R_UA): (7, False),
}


def _build_u_edge_prior_vec(
    layout: StateLayout,
    init_b: np.ndarray,
    u_nom_priors: np.ndarray | None,
) -> np.ndarray:
    """Build MAP prior mean vector aligned with x[u_edges_start:drift_start].

    Uses config.u_nom_priors across all active OTPE edges 0..8 when finite, non-zero,
    and geometrically valid; falls back per-edge to build_anat_cold_priors (never (0,0,0)).
    """
    n_u_params = 3 * layout.n_u_vecs
    if n_u_params <= 0:
        return np.empty(0, dtype=np.float64)
    uc = _finite_bone(init_b, BONE_UPPER_CHEST, 0.180)
    ch = _finite_bone(init_b, BONE_CHEST, 0.180)
    wa = _finite_bone(init_b, BONE_WAIST, 0.215)
    hp = _finite_bone(init_b, BONE_HIP, 0.040)
    ul = _finite_bone(init_b, BONE_UPPER_LEG, 0.410)
    ll = _finite_bone(init_b, BONE_LOWER_LEG, 0.495)
    ua = _finite_bone(init_b, BONE_UPPER_ARM, 0.310)
    hw = _finite_bone(init_b, BONE_HIPS_WIDTH, 0.260)
    sw = _finite_bone(init_b, BONE_SHOULDERS_WIDTH, 0.360)

    eff_priors = build_anat_cold_priors(
        upper_chest_len=uc,
        chest_len=ch,
        waist_len=wa,
        hip_len=hp,
        upper_leg_len=ul,
        lower_leg_len=ll,
        upper_arm_len=ua,
        hips_width=hw,
        shoulders_width=sw,
    )
    if u_nom_priors is not None:
        u_arr = np.asarray(u_nom_priors, dtype=np.float64)
        if u_arr.ndim == 2 and u_arr.shape[1] >= 6:
            n_rows = min(TOTAL_EDGE_SLOTS, int(u_arr.shape[0]))
            for e_idx in range(n_rows):
                r = u_arr[e_idx, :6]
                v0, v1, v2, v3, v4, v5 = (
                    float(r[0]), float(r[1]), float(r[2]),
                    float(r[3]), float(r[4]), float(r[5]),
                )
                norm_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5
                if math.isfinite(norm_sq) and norm_sq > 1e-8 and _valid_geom(e_idx, v0, v1, v2, v3, v4, v5):
                    eff_priors[e_idx, :] = (v0, v1, v2, v3, v4, v5)

    out = np.zeros(n_u_params, dtype=np.float64)
    u_ptr = 0
    for p_k, c_k in layout.svf_edges:
        if p_k == SLOT_HMD:
            out[u_ptr + 0] = 0.0
            out[u_ptr + 1] = max(0.14, 0.45 * (uc + ch))
            out[u_ptr + 2] = 0.0
            u_ptr += 3
            continue
        spec = _SVF_EDGE_TO_OTPE.get((p_k, c_k))
        if spec is not None:
            e_idx, swap_pc = spec
            u6 = eff_priors[e_idx]
            if swap_pc:
                out[u_ptr : u_ptr + 3] = u6[3:6]
                out[u_ptr + 3 : u_ptr + 6] = u6[0:3]
            else:
                out[u_ptr : u_ptr + 3] = u6[0:3]
                out[u_ptr + 3 : u_ptr + 6] = u6[3:6]
        else:
            # Foot SVF edges (SLOT_L_SH->SLOT_L_FOOT, SLOT_R_SH->SLOT_R_FOOT): anatomical shin-to-ankle prior
            out[u_ptr : u_ptr + 3] = (0.0, -0.30 * ll, 0.0)
            out[u_ptr + 3 : u_ptr + 6] = (0.0, 0.05, 0.0)
        u_ptr += 6
    lim = U_EDGE_BOUND_M - 1e-4
    np.clip(out, -lim, +lim, out=out)
    return out


# ---------------------------------------------------------------------------
# Private Helpers & Frozen Spline Basis Kernel
# ---------------------------------------------------------------------------


def _finite_bone(b: np.ndarray, idx: int, default: float) -> float:
    if idx < b.size:
        v = float(b[idx])
        if math.isfinite(v):
            return v
    return default


def _slimevr_bones_to_internal(bones13: np.ndarray) -> np.ndarray:
    """Convert 13 SlimeVR bone lengths into the internal 13-element MAP bone parameterization."""
    b = np.asarray(bones13, dtype=np.float64).ravel()
    l_head = _finite_bone(b, BONE_HEAD, 0.10)
    l_neck = _finite_bone(b, BONE_NECK, 0.085)
    l_uch = _finite_bone(b, BONE_UPPER_CHEST, 0.180)
    l_ch = _finite_bone(b, BONE_CHEST, 0.180)
    l_wa = _finite_bone(b, BONE_WAIST, 0.215)
    l_sp = l_uch + l_ch + l_wa
    d_spl = (l_uch + l_ch) - 0.6154 * l_sp
    l_hip = _finite_bone(b, BONE_HIP, 0.040)
    w_hip = _finite_bone(b, BONE_HIPS_WIDTH, 0.260)
    l_th = _finite_bone(b, BONE_UPPER_LEG, 0.410)
    l_lleg = _finite_bone(b, BONE_LOWER_LEG, 0.495)
    h_ank = 0.125 * l_lleg
    l_ti = max(0.20, l_lleg - h_ank)
    w_sh = _finite_bone(b, BONE_SHOULDERS_WIDTH, 0.360)
    d_sh = _finite_bone(b, BONE_SHOULDERS_DISTANCE, 0.090)
    l_ua = _finite_bone(b, BONE_UPPER_ARM, 0.310)
    l_la = _finite_bone(b, BONE_LOWER_ARM, 0.290)
    return np.array(
        (l_head, l_neck, l_sp, d_spl, l_hip, w_hip, l_th, l_ti, h_ank, w_sh, d_sh, l_ua, l_la),
        dtype=np.float64,
    )


_DEFAULT_INTERNAL_BONES13 = _slimevr_bones_to_internal(_EMPTY_F64)
_DEFAULT_INTERNAL_BONES13.setflags(write=False)


def _factor_spd(mat_flat: np.ndarray, n: int) -> tuple[np.ndarray, bool]:
    """Cholesky factorize flat (n*n,) matrix using exact ik_math non-strict clamp semantics."""
    l_flat = np.zeros(n * n, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)
    x_tmp = np.empty(n, dtype=np.float64)
    ok = bool(solve_spd_cholesky(n, mat_flat, zeros, x_tmp, l_flat, 1e-12, False))
    return l_flat, ok


def _compute_slot_r_right_np(layout: StateLayout, x: np.ndarray) -> np.ndarray:
    """Compute (k, 3, 3) R_right matrices via bit-exact batch SO(3) helpers."""
    k = layout.k
    if k == 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    psi0 = float(x[layout.idx_psi0])
    phi = x[layout.phi_start : layout.phi_start + k]
    dy = x[layout.dy_start : layout.dy_start + k]
    dxz = x[layout.dxz_start : layout.dxz_start + 2 * k].reshape(k, 2)
    w = np.zeros((k, 3), dtype=np.float64)
    w[:, 0] = dxz[:, 0]
    w[:, 2] = dxz[:, 1]
    return rot_y_batch(psi0 + dy - phi) @ so3_exp_batch(w)


def _eval_drift_np(layout: StateLayout, slot_idx: int, basis_2d: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate drift spline (m,) for a single active slot index."""
    m = basis_2d.shape[0]
    dsi = int(layout.drift_slot_index[slot_idx])
    nf = layout.n_free_knots
    if dsi < 0 or nf == 0 or m == 0:
        return np.zeros(m, dtype=np.float64)
    base = layout.drift_start + dsi * nf
    return basis_2d @ x[base : base + nf]


@njit(nogil=True, cache=True)
def build_spline_basis_njit(t_eval: np.ndarray, knot_t: np.ndarray, fixed_knot_idx: int) -> np.ndarray:
    """Piecewise-linear drift spline basis pinned to zero at fixed_knot_idx (UCS:6858-6892)."""
    m = t_eval.size
    n_k = knot_t.size
    n_free = n_k - 1 if n_k > 1 else 0
    if n_free == 0 or m == 0:
        return np.empty(0, np.float64)
    out = np.zeros(m * n_free, np.float64)
    free_cols = np.empty(n_free, np.int32)
    fp = 0
    for j in range(n_k):
        if j != fixed_knot_idx:
            free_cols[fp] = j
            fp += 1
    full_row = np.zeros(n_k, np.float64)
    for i in range(m):
        tv = np.float64(t_eval[i])
        for j in range(n_k):
            full_row[j] = 0.0
        if tv <= knot_t[0]:
            full_row[0] = 1.0
        elif tv >= knot_t[n_k - 1]:
            full_row[n_k - 1] = 1.0
        else:
            for k in range(n_k - 1):
                t0 = knot_t[k]
                t1 = knot_t[k + 1]
                in_seg = (tv >= t0 and tv <= t1) if (k == n_k - 2) else (tv >= t0 and tv < t1)
                if in_seg:
                    denom = t1 - t0
                    if denom < 1e-9:
                        denom = 1e-9
                    w = (tv - t0) / denom
                    full_row[k] += 1.0 - w
                    full_row[k + 1] += w
                    break
        base = i * n_free
        for c in range(n_free):
            out[base + c] = full_row[free_cols[c]]
    return out


def build_spline_basis(t_eval: np.ndarray, knot_t: np.ndarray, fixed_knot_idx: int) -> np.ndarray:
    return build_spline_basis_njit(
        np.ascontiguousarray(t_eval, dtype=np.float64),
        np.ascontiguousarray(knot_t, dtype=np.float64),
        int(fixed_knot_idx),
    )


# ---------------------------------------------------------------------------
# Layout, Context, and Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class StateLayout:
    """MAP parameter vector indexing, block-sparse masks, and body/arm partition."""

    active_slots: np.ndarray
    slot_pos: np.ndarray
    svf_edges: tuple[tuple[int, int], ...]
    has_waist: bool
    n_knots: int
    knot_t: np.ndarray
    fixed_knot_idx: int
    enable_drift: bool
    solve_bones: bool
    drift_slot_index: np.ndarray
    n_drift_slots: int
    k: int
    bones_start: int
    bones_end: int
    idx_floor: int
    idx_psi0: int
    idx_w6t: int
    idx_arm_ksta: int
    phi_start: int
    dy_start: int
    dxz_start: int
    u_edges_start: int
    n_u_vecs: int
    drift_start: int
    n_free_knots: int
    n_params: int
    param_mask: np.ndarray
    svf_edge_p: np.ndarray
    svf_edge_c: np.ndarray
    svf_edge_is_arm: np.ndarray
    arm_svf_slot_mask: int
    has_hmd_arm_svf_edge: bool
    is_arm_param: np.ndarray
    body_idx: np.ndarray
    arm_idx: np.ndarray
    p_b: int
    p_a: int
    param_to_sub_idx: np.ndarray


@dataclass(slots=True)
class ResidualLayout:
    """Residual block offsets and decoupled body/arm cluster IDs."""

    r1_start: int
    r1_len: int
    r236_start: int
    r236_len: int
    r4_start: int
    r4_len: int
    r5_start: int
    r5_len: int
    n_data: int
    n_prior: int
    cluster_ids: np.ndarray
    n_clusters: int
    cluster_family_id: np.ndarray
    cluster_is_arm: np.ndarray
    cluster_local_id: np.ndarray
    body_cluster_family_id: np.ndarray
    arm_cluster_family_id: np.ndarray
    n_clust_b: int
    n_clust_a: int
    n_families: int

    @property
    def n_total(self) -> int:
        return self.n_data + self.n_prior


@dataclass(slots=True)
class MapContext:
    """Compact Stage 3-4 orchestration context holding immutable MapProblem and outer-loop state."""

    problem: MapProblem
    fw: FrozenWeights
    layout: StateLayout
    r_layout: ResidualLayout
    active_slots: np.ndarray
    slot_is_imu: np.ndarray
    slot_has_accel: np.ndarray
    quarantined_mask: int
    stand: Stage1AnchorResult
    coresets: Stage2CoresetResult
    s1_init: Stage1AzimuthResult
    config: SolveConfig
    active_arms: list[ArmCoresetData]
    sqrt_w_arms: list[np.ndarray]
    ep_r2_l: np.ndarray
    n_ep_r2_l: int
    ep_r2_r: np.ndarray
    n_ep_r2_r: int
    y_floor_hint: float
    y_ref_kin: float
    calibrated_w_sh_m: float
    has_leg_l: bool
    has_leg_r: bool
    has_foot_l: bool
    has_foot_r: bool
    has_hip_width_r5: bool
    total_lm_iters: int = 0


@dataclass(slots=True)
class IrlsResult:
    x: np.ndarray
    cost_map: float
    w_irls: np.ndarray


@dataclass(slots=True)
class Stage3Result:
    x_opt: np.ndarray
    w_irls_opt: np.ndarray
    floor_branch: str
    raw_floor_offset_m: float
    foot_slide_old_cm: float


@dataclass(slots=True)
class FloorTieInState:
    alpha_fl: float
    u_disp: np.ndarray
    v_disp: float
    active: bool


@dataclass(slots=True)
class LaplaceState:
    """Decoupled block-triangular body/arm Stage 4 Laplace covariance state."""

    p_dim: int
    p_b: int
    p_a: int
    body_idx: np.ndarray
    arm_idx: np.ndarray
    h_data_bb: np.ndarray
    h_data_disp_bb: np.ndarray
    h_data_disp_ll_bb: np.ndarray
    h_prior_bb: np.ndarray
    h_data_aa: np.ndarray
    h_data_disp_aa: np.ndarray
    h_prior_aa: np.ndarray
    h_tot_ab: np.ndarray
    h_prior_ab: np.ndarray
    g_cluster_b: np.ndarray
    cluster_scale_b: np.ndarray
    active_cluster_idx_b: np.ndarray
    active_clusters_b: int
    g_cluster_a: np.ndarray
    cluster_scale_a: np.ndarray
    active_cluster_idx_a: np.ndarray
    active_clusters_a: int
    l_post_bb: np.ndarray
    ok_l_post_bb: bool
    l_post_bb_cond: np.ndarray
    ok_l_post_bb_cond: bool
    l_prior_bb: np.ndarray
    ok_l_prior_bb: bool
    l_prior_bb_cond: np.ndarray
    ok_l_prior_bb_cond: bool
    l_post_aa: np.ndarray
    ok_l_post_aa: bool
    l_prior_aa: np.ndarray
    ok_l_prior_aa: bool
    g_eye: np.ndarray
    g_eye_b: np.ndarray
    w_eye_cond: float
    r0_weighted: np.ndarray


@dataclass(slots=True)
class MapSolveOutput:
    """Internal Stage 3-4 solver output before SolveResult assembly."""

    bones13: np.ndarray
    bones_sigma13: np.ndarray
    bones_gamma13: np.ndarray
    eye_height_m: float
    eye_height_sigma_m: float
    eye_height_gamma: float
    y_floor_m: float
    raw_floor_offset_m: float
    y_floor_sigma_m: float
    y_floor_raw_sigma_m: float
    z_floor: float
    floor_branch: str
    w6t: float
    psi_body0: float
    phi_world: np.ndarray
    stance_dy: np.ndarray
    slouch_xz: np.ndarray
    end_drift: np.ndarray
    mount_sigma_deg: np.ndarray
    mount_gamma: np.ndarray
    strap_warm_start: dict[str, np.ndarray] | None
    strap_gamma: np.ndarray
    foot_slide_old_cm: float
    foot_slide_new_cm: float
    arm_rms_cm: float
    arm_bent_elbow_ok: bool
    chi2_per_dof: float
    lm_iterations: int


# ---------------------------------------------------------------------------
# Problem & Layout Builders
# ---------------------------------------------------------------------------


def _is_svf_slot_usable(
    slot: int,
    slot_pos: np.ndarray,
    slot_is_imu: np.ndarray,
    slot_has_accel: np.ndarray,
    quarantined: np.ndarray,
    coresets: Stage2CoresetResult,
) -> bool:
    return bool(
        slot_pos[slot] >= 0
        and slot_is_imu[slot]
        and slot_has_accel[slot]
        and (not quarantined[slot])
        and coresets.has_a_svf[slot]
        and coresets.has_kt_svf[slot]
    )


def build_state_layout(
    active_slots: np.ndarray,
    slot_is_imu: np.ndarray,
    slot_has_accel: np.ndarray,
    quarantined: np.ndarray,
    dur_sec: float,
    t_start_sec: float,
    t_end_sec: float,
    splice_break_times: np.ndarray,
    stand: Stage1AnchorResult,
    coresets: Stage2CoresetResult,
    config: SolveConfig,
    torso_yaw_travel_deg: float = 0.0,
) -> StateLayout:
    """Construct MAP StateLayout with block-sparse param masks and body/arm partition."""
    active_arr = np.ascontiguousarray(active_slots, dtype=np.int32)
    k = int(active_arr.size)
    slot_pos = np.full(MAX_BODY_SLOTS, -1, dtype=np.int32)
    slot_pos[active_arr] = np.arange(k, dtype=np.int32)
    has_waist = bool(slot_pos[SLOT_WAIST] >= 0 and coresets.has_rt_lower[SLOT_WAIST])
    solve_bones = True

    svf_edges_list: list[tuple[int, int]] = []
    if _is_svf_slot_usable(SLOT_CHEST, slot_pos, slot_is_imu, slot_has_accel, quarantined, coresets):
        svf_edges_list.append((SLOT_HMD, SLOT_CHEST))
    for p_k, c_k in active_tree_edges(active_arr):
        if _is_svf_slot_usable(p_k, slot_pos, slot_is_imu, slot_has_accel, quarantined, coresets) and _is_svf_slot_usable(
            c_k, slot_pos, slot_is_imu, slot_has_accel, quarantined, coresets
        ):
            svf_edges_list.append((p_k, c_k))
    svf_edges = tuple(svf_edges_list)

    base_knots = max(2, min(7, int(math.floor(dur_sec / 18.0 + 0.5)) + 1)) if config.enable_drift_splines else 1
    if base_knots <= 1:
        knot_list = [float(t_start_sec)]
    else:
        knot_list = [
            float(t_start_sec + (t_end_sec - t_start_sec) * float(j) / float(base_knots - 1))
            for j in range(base_knots)
        ]
    if config.fixed_bone_lengths and config.enable_drift_splines and splice_break_times.size > 0 and dur_sec > 1.0:
        for tb_raw in splice_break_times:
            tb = float(tb_raw)
            if tb <= t_start_sec + 0.5 or tb >= t_end_sec - 0.5:
                continue
            knot_list = [
                v
                for v in knot_list
                if not (v > t_start_sec + 0.01 and v < t_end_sec - 0.01 and abs(v - tb) < 1.0)
            ]
            knot_list.extend((tb - 0.001, tb + 0.001))
        knot_list.sort()
    n_knots = len(knot_list)
    knot_t = np.array(knot_list, dtype=np.float64)
    fixed_k = int(np.argmin(np.abs(knot_t - float(stand.t0_sec))))

    drift_slot_index = np.full(k, -1, dtype=np.int32)
    imu_active = np.asarray(slot_is_imu[active_arr], dtype=np.bool_)
    trav_ok = float(torso_yaw_travel_deg) if math.isfinite(float(torso_yaw_travel_deg)) else 0.0
    if (
        config.fixed_bone_lengths
        and splice_break_times.size == 0
        and dur_sec < SHORT_CAPTURE_ARM_DRIFT_MIN_SEC
        and trav_ok < SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG
    ):
        # In Auto-Mount mode (fixed_bone_lengths=True), upper-arm drift splines are unobservable
        # on calm short < 60 s captures (< 720 deg torso yaw travel) and collinear with unmodeled
        # scapula protraction between early arm swings and late Stop-click postures. Fast-spinning
        # captures (>= 720 deg torso yaw travel) and Proportions/SysID mode keep arm drift splines
        # active under strictly convex Pseudo-Huber regularization.
        arm_mask = (active_arr == SLOT_L_UA) | (active_arr == SLOT_R_UA)
        imu_active = imu_active & (~arm_mask)
    n_drift_slots = int(np.count_nonzero(imu_active))
    drift_slot_index[imu_active] = np.arange(n_drift_slots, dtype=np.int32)
    enable_drift = bool(config.enable_drift_splines and n_drift_slots > 0)

    bones_end = 13 if solve_bones else 0
    idx_floor = bones_end
    idx_psi0 = idx_floor + 1
    idx_w6t = idx_psi0 + 1
    phi_start = idx_w6t + 1
    dy_start = phi_start + k
    dxz_start = dy_start + k
    u_edges_start = dxz_start + 2 * k
    n_u_vecs = sum(1 if p_k == SLOT_HMD else 2 for p_k, _ in svf_edges)
    drift_start = u_edges_start + 3 * n_u_vecs
    n_free_knots = (n_knots - 1) if (enable_drift and n_knots > 1) else 0
    cur_extra = drift_start + n_drift_slots * n_free_knots
    has_any_arm = any(slot_pos[ad.slot] >= 0 and ad.m > 0 for ad in coresets.arms) and slot_pos[SLOT_CHEST] >= 0
    idx_arm_ksta = -1
    if has_any_arm and not config.fixed_bone_lengths:
        idx_arm_ksta = cur_extra
        cur_extra += 1
    n_params = cur_extra

    param_mask = np.zeros(n_params, dtype=np.int32)
    if solve_bones:
        param_mask[:13] = (
            BIT_ALL,
            BIT_ALL,
            BIT_R236 | BIT_PRIOR,
            BIT_R236 | BIT_PRIOR,
            BIT_R236 | BIT_PRIOR,
            BIT_R236 | BIT_R5 | BIT_PRIOR,
            BIT_R236 | BIT_PRIOR,
            BIT_R236 | BIT_PRIOR,
            BIT_R236 | BIT_PRIOR,
            BIT_R4 | BIT_PRIOR,
            BIT_R4 | BIT_PRIOR,
            BIT_R4 | BIT_PRIOR,
            BIT_R4 | BIT_PRIOR,
        )
    param_mask[idx_floor] = BIT_R236 | BIT_PRIOR
    param_mask[idx_psi0] = BIT_R236 | BIT_R4 | BIT_R5 | BIT_PRIOR
    param_mask[idx_w6t] = ((BIT_R236 | BIT_R4) if not has_waist else 0) | BIT_PRIOR
    param_mask[u_edges_start:drift_start] = BIT_R5 | BIT_PRIOR

    is_arm_param = np.zeros(n_params, dtype=np.bool_)
    if solve_bones:
        is_arm_param[9:13] = True
    if idx_arm_ksta >= 0:
        param_mask[idx_arm_ksta] = BIT_R4 | BIT_PRIOR
        is_arm_param[idx_arm_ksta] = True

    for i in range(k):
        slot = int(active_arr[i])
        is_arm_slot = slot in (SLOT_L_UA, SLOT_R_UA)
        if slot in (SLOT_CHEST, SLOT_HIP, SLOT_WAIST):
            sm = BIT_R236 | BIT_R4 | BIT_R5 | BIT_PRIOR
        elif is_arm_slot:
            sm = BIT_R4 | BIT_R5 | BIT_PRIOR
        else:
            sm = BIT_R236 | BIT_R5 | BIT_PRIOR
        param_mask[phi_start + i] = sm
        param_mask[dy_start + i] = sm
        param_mask[dxz_start + 2 * i : dxz_start + 2 * i + 2] = sm
        dsi = int(drift_slot_index[i])
        if dsi >= 0 and n_free_knots > 0:
            base = drift_start + dsi * n_free_knots
            param_mask[base : base + n_free_knots] = sm
            if is_arm_slot:
                is_arm_param[base : base + n_free_knots] = True
        if is_arm_slot:
            is_arm_param[phi_start + i] = True
            is_arm_param[dy_start + i] = True
            is_arm_param[dxz_start + 2 * i : dxz_start + 2 * i + 2] = True

    svf_edge_p = np.array([p_k for p_k, _ in svf_edges], dtype=np.int32)
    svf_edge_c = np.array([c_k for _, c_k in svf_edges], dtype=np.int32)
    svf_edge_is_arm = (svf_edge_c == SLOT_L_UA) | (svf_edge_c == SLOT_R_UA)
    arm_svf_slot_mask = 0
    has_hmd_arm_svf_edge = False
    u_ptr = u_edges_start
    for e, (p_k, c_k) in enumerate(svf_edges):
        n_u = 3 if p_k == SLOT_HMD else 6
        if svf_edge_is_arm[e]:
            is_arm_param[u_ptr : u_ptr + n_u] = True
            if p_k == SLOT_HMD:
                has_hmd_arm_svf_edge = True
            elif p_k >= 0:
                arm_svf_slot_mask |= 1 << p_k
            if c_k >= 0:
                arm_svf_slot_mask |= 1 << c_k
        u_ptr += n_u

    arm_idx = np.flatnonzero(is_arm_param).astype(np.int32)
    body_idx = np.flatnonzero(~is_arm_param).astype(np.int32)
    p_a = int(arm_idx.size)
    p_b = int(body_idx.size)
    param_to_sub_idx = np.empty(n_params, dtype=np.int32)
    param_to_sub_idx[body_idx] = np.arange(p_b, dtype=np.int32)
    param_to_sub_idx[arm_idx] = np.arange(p_a, dtype=np.int32)

    return StateLayout(
        active_slots=active_arr,
        slot_pos=slot_pos,
        svf_edges=svf_edges,
        has_waist=has_waist,
        n_knots=n_knots,
        knot_t=knot_t,
        fixed_knot_idx=fixed_k,
        enable_drift=enable_drift,
        solve_bones=solve_bones,
        drift_slot_index=drift_slot_index,
        n_drift_slots=n_drift_slots,
        k=k,
        bones_start=0,
        bones_end=bones_end,
        idx_floor=idx_floor,
        idx_psi0=idx_psi0,
        idx_w6t=idx_w6t,
        idx_arm_ksta=idx_arm_ksta,
        phi_start=phi_start,
        dy_start=dy_start,
        dxz_start=dxz_start,
        u_edges_start=u_edges_start,
        n_u_vecs=n_u_vecs,
        drift_start=drift_start,
        n_free_knots=n_free_knots,
        n_params=n_params,
        param_mask=param_mask,
        svf_edge_p=svf_edge_p,
        svf_edge_c=svf_edge_c,
        svf_edge_is_arm=svf_edge_is_arm,
        arm_svf_slot_mask=arm_svf_slot_mask,
        has_hmd_arm_svf_edge=has_hmd_arm_svf_edge,
        is_arm_param=is_arm_param,
        body_idx=body_idx,
        arm_idx=arm_idx,
        p_b=p_b,
        p_a=p_a,
        param_to_sub_idx=param_to_sub_idx,
    )


def _leg_cluster_ids_block(
    c_off_r2: int,
    ep_r2: np.ndarray,
    n_ep_r2: int,
    c_off_r6: int,
    m_l: int,
    nb_l: int,
    has_foot: bool,
) -> np.ndarray:
    idx_m = np.arange(m_l, dtype=np.int32)
    bins_m = (idx_m * nb_l) // m_l if m_l > 0 else np.empty(0, dtype=np.int32)
    r2_per_m = (c_off_r2 + ep_r2[:m_l]) if n_ep_r2 >= 2 else (c_off_r2 + bins_m)
    m_diff = max(0, m_l - 1)
    r2_diff = r2_per_m[:m_diff]
    r6_block = np.tile(c_off_r6 + bins_m, 6 if has_foot else 3)
    return np.concatenate((np.repeat(r2_per_m, 2), np.repeat(r2_diff, 2), r6_block)).astype(np.int32, copy=False)


def build_residual_layout(
    layout: StateLayout,
    coresets: Stage2CoresetResult,
    active_arms: list[ArmCoresetData],
    has_leg_l: bool,
    has_leg_r: bool,
    has_foot_l: bool,
    has_foot_r: bool,
    ep_r2_l: np.ndarray,
    n_ep_r2_l: int,
    ep_r2_r: np.ndarray,
    n_ep_r2_r: int,
    n_torso_twist_pairs: int,
    has_chest_sag_roll: bool,
    n_spine_copl_slots: int,
    n_torso_dy_coh: int,
    n_leg_dy_coh: int,
    has_hip_width_r5: bool,
) -> ResidualLayout:
    """Build MAP residual block offsets and decoupled body/arm cluster IDs."""
    m_h = coresets.m_head
    m_l = coresets.m_lower
    m_s = coresets.m_svf
    k = layout.k
    n_free_k = layout.n_free_knots
    active_arm_counts = [int(ad.m) for ad in active_arms]

    per_leg_len = (m_l * 2) + (max(0, m_l - 1) * 2) + (m_l * 3)
    per_foot_len = m_l * 3
    n_r3 = m_l if (has_leg_l or has_leg_r) else 0
    r1_len = (m_h * 3) if m_h >= 5 else 0
    r236_len = (
        (per_leg_len if has_leg_l else 0)
        + (per_leg_len if has_leg_r else 0)
        + (per_foot_len if has_foot_l else 0)
        + (per_foot_len if has_foot_r else 0)
        + n_r3
    )
    r4_len = sum(ma * 3 for ma in active_arm_counts)
    r5_len = len(layout.svf_edges) * m_s * 3 + (1 if has_hip_width_r5 else 0)
    n_data = r1_len + r236_len + r4_len + r5_len
    n_torso_prior = (
        (n_torso_twist_pairs * m_l)
        + (m_l if has_chest_sag_roll else 0)
        + (n_spine_copl_slots * 2 * m_l)
    )
    n_prior = (
        (15 if layout.solve_bones else 0)
        + 3
        + 4 * k
        + (3 * layout.n_u_vecs)
        + ((layout.n_drift_slots * n_free_k) if (layout.enable_drift and n_free_k > 0) else 0)
        + (1 if layout.idx_arm_ksta >= 0 else 0)
        + n_torso_dy_coh
        + n_leg_dy_coh
        + n_torso_prior
    )

    id_parts: list[np.ndarray] = []
    fam_list: list[int] = []
    arm_list: list[bool] = []
    c_off = 0
    fam_off = 0

    def _add_clusters(count: int, is_arm: bool) -> int:
        nonlocal c_off, fam_off
        start = c_off
        fam_id = fam_off
        fam_off += 1
        fam_list.extend([fam_id] * count)
        arm_list.extend([is_arm] * count)
        c_off += count
        return start

    if r1_len > 0:
        nb_h = max(1, min(4, m_h))
        c_h = _add_clusters(nb_h, False)
        bins_h = (np.arange(m_h, dtype=np.int32) * nb_h) // m_h
        id_parts.append(np.repeat(c_h + bins_h, 3))

    if r236_len > 0:
        nb_l = max(1, min(8, m_l))
        c_off_r2_l = _add_clusters(n_ep_r2_l if n_ep_r2_l >= 2 else nb_l, False) if has_leg_l else 0
        c_off_r2_r = _add_clusters(n_ep_r2_r if n_ep_r2_r >= 2 else nb_l, False) if has_leg_r else 0
        c_off_r63 = _add_clusters(nb_l, False)
        if has_leg_l:
            id_parts.append(_leg_cluster_ids_block(c_off_r2_l, ep_r2_l, n_ep_r2_l, c_off_r63, m_l, nb_l, has_foot_l))
        if has_leg_r:
            id_parts.append(_leg_cluster_ids_block(c_off_r2_r, ep_r2_r, n_ep_r2_r, c_off_r63, m_l, nb_l, has_foot_r))
        if n_r3 > 0:
            bins_l = (np.arange(m_l, dtype=np.int32) * nb_l) // m_l
            id_parts.append((c_off_r63 + bins_l).astype(np.int32, copy=False))

    for ma in active_arm_counts:
        nb_a = max(1, min(4, ma))
        c_a = _add_clusters(nb_a, True)
        bins_a = (np.arange(ma, dtype=np.int32) * nb_a) // ma
        id_parts.append(np.tile(c_a + bins_a, 3).astype(np.int32, copy=False))

    if len(layout.svf_edges) > 0 and m_s > 0:
        has_body_r5 = bool(np.any(~layout.svf_edge_is_arm))
        has_arm_r5 = bool(np.any(layout.svf_edge_is_arm))
        nb_s = max(1, min(6, m_s))
        c_off_r5_body = _add_clusters(nb_s, False) if has_body_r5 else -1
        c_off_r5_arm = _add_clusters(nb_s, True) if has_arm_r5 else -1
        bins_s = np.repeat((np.arange(m_s, dtype=np.int32) * nb_s) // m_s, 3)
        for e in range(len(layout.svf_edges)):
            base_c = c_off_r5_arm if bool(layout.svf_edge_is_arm[e]) else c_off_r5_body
            id_parts.append((base_c + bins_s).astype(np.int32, copy=False))

    if has_hip_width_r5:
        c_hw = _add_clusters(1, False)
        id_parts.append(np.array((c_hw,), dtype=np.int32))

    cluster_ids = np.concatenate(id_parts).astype(np.int32, copy=False) if id_parts else np.zeros(0, dtype=np.int32)
    cluster_family_id = np.array(fam_list, dtype=np.int32)
    cluster_is_arm = np.array(arm_list, dtype=np.bool_)
    n_clust_a = int(np.count_nonzero(cluster_is_arm))
    n_clust_b = c_off - n_clust_a
    cluster_local_id = np.empty(c_off, dtype=np.int32)
    cluster_local_id[~cluster_is_arm] = np.arange(n_clust_b, dtype=np.int32)
    cluster_local_id[cluster_is_arm] = np.arange(n_clust_a, dtype=np.int32)
    body_cluster_family_id = cluster_family_id[~cluster_is_arm].copy()
    arm_cluster_family_id = cluster_family_id[cluster_is_arm].copy()

    return ResidualLayout(
        r1_start=0,
        r1_len=r1_len,
        r236_start=r1_len,
        r236_len=r236_len,
        r4_start=r1_len + r236_len,
        r4_len=r4_len,
        r5_start=r1_len + r236_len + r4_len,
        r5_len=r5_len,
        n_data=n_data,
        n_prior=n_prior,
        cluster_ids=cluster_ids,
        n_clusters=c_off,
        cluster_family_id=cluster_family_id,
        cluster_is_arm=cluster_is_arm,
        cluster_local_id=cluster_local_id,
        body_cluster_family_id=body_cluster_family_id,
        arm_cluster_family_id=arm_cluster_family_id,
        n_clust_b=n_clust_b,
        n_clust_a=n_clust_a,
        n_families=fam_off,
    )


def _sigmoid_vec(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    hi = x >= 20.0
    lo = x <= -20.0
    mid = ~(hi | lo)
    out[hi] = 1.0
    out[lo] = 0.0
    out[mid] = 1.0 / (1.0 + np.exp(-x[mid]))
    return out


def _softplus_vec(x: np.ndarray, beta: float) -> np.ndarray:
    z = beta * x
    out = np.empty_like(z, dtype=np.float64)
    hi = z > 20.0
    lo = z < -30.0
    mid = ~(hi | lo)
    out[hi] = z[hi] / beta
    out[lo] = 0.0
    out[mid] = np.log1p(np.exp(z[mid])) / beta
    return out


def _compute_lower_noise_sigmas(coresets: Stage2CoresetResult, has_waist: bool) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized per-frame heteroscedastic R2/R3 noise sigmas (UCS:7715-7764)."""
    m_l = coresets.m_lower
    if m_l == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    tau_lag_s = 0.012
    vx = np.asarray(coresets.v_hmd_lower_xz[:m_l], dtype=np.float64)
    vy = np.asarray(coresets.v_hmd_lower_y[:m_l], dtype=np.float64)
    s_walk = (vx * vx) / (vx * vx + 0.25 * 0.25)
    sp_l = np.asarray(coresets.lower_sp_l[:m_l], dtype=np.float64)
    sp_r = np.asarray(coresets.lower_sp_r[:m_l], dtype=np.float64)
    has_lsh = bool(coresets.has_rt_lower[SLOT_L_SH])
    has_rsh = bool(coresets.has_rt_lower[SLOT_R_SH])
    s_single = _sigmoid_vec((0.55 - np.minimum(sp_l, sp_r)) / 0.06) if (has_lsh and has_rsh) else np.ones(m_l)
    s_walk_rocker = s_walk * s_single

    sin_l = (
        np.sqrt(np.maximum(0.0, 1.0 - np.asarray(coresets.rt_lower[SLOT_L_SH, :m_l, 4], dtype=np.float64) ** 2))
        if has_lsh
        else np.zeros(m_l, dtype=np.float64)
    )
    sin_r = (
        np.sqrt(np.maximum(0.0, 1.0 - np.asarray(coresets.rt_lower[SLOT_R_SH, :m_l, 4], dtype=np.float64) ** 2))
        if has_rsh
        else np.zeros(m_l, dtype=np.float64)
    )
    sp_sum = sp_l + sp_r
    sin_sh_planted = np.where(sp_sum > 1e-6, (sp_l * sin_l + sp_r * sin_r) / np.where(sp_sum > 1e-6, sp_sum, 1.0), np.maximum(sin_l, sin_r))
    sig_walk_contact = 0.025 * s_walk_rocker
    sig_rocker = 0.080 * sin_sh_planted * s_walk_rocker
    rock_var = sig_walk_contact * sig_walk_contact + sig_rocker * sig_rocker

    has_ch = bool(coresets.has_rt_lower[SLOT_CHEST])
    has_hp = bool(coresets.has_rt_lower[SLOT_HIP])
    if has_waist or (not has_ch) or (not has_hp):
        sigma_r2 = np.sqrt(0.016 * 0.016 + (tau_lag_s * vx) ** 2 + rock_var)
        sigma_r3 = np.sqrt(0.013 * 0.013 + (tau_lag_s * vy) ** 2)
    else:
        tilt_ch = np.arccos(np.clip(np.asarray(coresets.rt_lower[SLOT_CHEST, :m_l, 4], dtype=np.float64), -1.0, 1.0))
        tilt_hp = np.arccos(np.clip(np.asarray(coresets.rt_lower[SLOT_HIP, :m_l, 4], dtype=np.float64), -1.0, 1.0))
        lag_ch_hp = np.maximum(0.0, tilt_ch - tilt_hp)
        ex_ch = _softplus_vec(tilt_ch - 1.13, 1.0 / 0.14)
        ex_lag = _softplus_vec(lag_ch_hp - 0.62, 1.0 / 0.14)
        kyph_ex = np.sqrt(ex_ch * ex_lag)
        sigma_r2 = np.sqrt(0.017 * 0.017 + (tau_lag_s * vx) ** 2 + (0.20 * kyph_ex) ** 2 + rock_var)
        sigma_r3 = np.sqrt(0.014 * 0.014 + (tau_lag_s * vy) ** 2 + (0.22 * kyph_ex) ** 2)
    return np.ascontiguousarray(sigma_r2, dtype=np.float64), np.ascontiguousarray(sigma_r3, dtype=np.float64)


def _build_box_bounds(
    layout: StateLayout,
    quarantined: np.ndarray,
    quarantined_mask: int,
    y_floor_hint: float,
    y_ref_kin: float,
    has_splice_breaks: bool = False,
    fixed_bone_lengths: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    p_dim = layout.n_params
    lb = np.full(p_dim, -1e9, dtype=np.float64)
    ub = np.full(p_dim, +1e9, dtype=np.float64)
    if layout.solve_bones:
        lb[:13] = BONE_INTERNAL_LB
        ub[:13] = BONE_INTERNAL_UB
    lb[layout.idx_floor] = min(y_floor_hint, y_ref_kin) - FLOOR_BOUND_PAD_M
    ub[layout.idx_floor] = max(y_floor_hint, y_ref_kin) + FLOOR_BOUND_PAD_M
    lb[layout.idx_w6t] = W6T_LB
    ub[layout.idx_w6t] = W6T_UB
    for i in range(layout.k):
        slot = int(layout.active_slots[i])
        hip_fault = (slot == SLOT_HIP) and (bool(quarantined[slot]) or ((quarantined_mask & (1 << slot)) != 0))
        if hip_fault:
            lim = 0.0175
        elif slot == SLOT_HIP and not layout.has_waist:
            lim = 0.05
        elif slot in (SLOT_L_UA, SLOT_R_UA):
            lim = 0.31
        else:
            lim = 0.175
        lb[layout.dxz_start + 2 * i : layout.dxz_start + 2 * i + 2] = -lim
        ub[layout.dxz_start + 2 * i : layout.dxz_start + 2 * i + 2] = +lim
    lb[layout.u_edges_start : layout.drift_start] = -U_EDGE_BOUND_M
    ub[layout.u_edges_start : layout.drift_start] = +U_EDGE_BOUND_M
    drift_end = layout.drift_start + layout.n_drift_slots * layout.n_free_knots
    lb[layout.drift_start : drift_end] = -DRIFT_BOUND_RAD
    ub[layout.drift_start : drift_end] = +DRIFT_BOUND_RAD
    if layout.idx_arm_ksta >= 0:
        lb[layout.idx_arm_ksta] = ARM_KSTA_LB
        ub[layout.idx_arm_ksta] = ARM_KSTA_UB
    if (not has_splice_breaks) and layout.enable_drift and layout.n_free_knots > 0:
        free_cols = [j for j in range(layout.n_knots) if j != layout.fixed_knot_idx][: layout.n_free_knots]
        t_fixed = float(layout.knot_t[layout.fixed_knot_idx])
        for i in range(layout.k):
            dsi = int(layout.drift_slot_index[i])
            if dsi < 0:
                continue
            use_tight_arm_bound = bool(fixed_bone_lengths) and (int(layout.active_slots[i]) in (SLOT_L_UA, SLOT_R_UA))
            base = layout.drift_start + dsi * layout.n_free_knots
            for c, fc in enumerate(free_cols):
                dt_k = abs(float(layout.knot_t[fc]) - t_fixed)
                lim_d = max_physical_drift_rad(dt_k, use_tight_arm_bound)
                lb[base + c] = -lim_d
                ub[base + c] = +lim_d
    return lb, ub


def build_map_problem(
    active_slots: np.ndarray,
    slot_is_imu: np.ndarray,
    slot_has_accel: np.ndarray,
    quarantined: np.ndarray,
    quarantined_mask: int,
    dur_sec: float,
    t_start_sec: float,
    t_end_sec: float,
    splice_break_times: np.ndarray,
    stand: Stage1AnchorResult,
    coresets: Stage2CoresetResult,
    s1_init: Stage1AzimuthResult,
    config: SolveConfig,
    torso_yaw_travel_deg: float = 0.0,
) -> MapContext:
    """Build immutable MapProblem + FrozenWeights + compact MapContext (UCS:7811-8141)."""
    layout = build_state_layout(
        active_slots=active_slots,
        slot_is_imu=slot_is_imu,
        slot_has_accel=slot_has_accel,
        quarantined=quarantined,
        dur_sec=dur_sec,
        t_start_sec=t_start_sec,
        t_end_sec=t_end_sec,
        splice_break_times=splice_break_times,
        stand=stand,
        coresets=coresets,
        config=config,
        torso_yaw_travel_deg=torso_yaw_travel_deg,
    )
    slot_pos = layout.slot_pos
    k = layout.k
    init_b = np.ascontiguousarray(config.initial_bone_lengths_m, dtype=np.float64).ravel()
    bones_fixed_vec = None if layout.solve_bones else _slimevr_bones_to_internal(init_b)
    fixed_bones_ref = _slimevr_bones_to_internal(init_b) if config.fixed_bone_lengths else None
    if fixed_bones_ref is not None:
        fixed_height_ref = max(
            0.80,
            float(
                fixed_bones_ref[1]
                + fixed_bones_ref[2]
                + fixed_bones_ref[4]
                + fixed_bones_ref[6]
                + fixed_bones_ref[7]
                + fixed_bones_ref[8]
            ),
        )
    else:
        fixed_height_ref = PRIOR_EYE_HEIGHT_M
    use_calibrated_fixed_ratios = bool(
        config.fixed_bone_lengths and is_calibrated_prior(config.prior_status) and (fixed_bones_ref is not None)
    )

    m_h = coresets.m_head
    head_ep_groups: list[np.ndarray] = []
    if m_h >= 5:
        by_ep: dict[int, list[int]] = {}
        for i in range(m_h):
            by_ep.setdefault(int(coresets.head_ep[i]), []).append(i)
        head_ep_groups = [np.array(grp, dtype=np.int32) for grp in by_ep.values()]

    live_stand_lock = is_live_stand_lock(config)
    m_l = coresets.m_lower
    n_free_k = layout.n_free_knots
    b_l_flat = build_spline_basis(coresets.lower_t, layout.knot_t, layout.fixed_knot_idx)
    b_l_2d = (
        b_l_flat.reshape(m_l, n_free_k)
        if (m_l > 0 and n_free_k > 0)
        else np.zeros((m_l, n_free_k), dtype=np.float64)
    )
    sigma_r2_t, sigma_r3_t = _compute_lower_noise_sigmas(coresets, layout.has_waist)
    if m_l > 0:
        lw = np.ascontiguousarray(coresets.lower_w[:m_l], dtype=np.float64)
        sp_l = np.ascontiguousarray(coresets.lower_sp_l[:m_l], dtype=np.float64)
        sp_r = np.ascontiguousarray(coresets.lower_sp_r[:m_l], dtype=np.float64)
        sqrt_lower_w = np.sqrt(lw)
        sqrt_w_sp_l = np.sqrt(lw * sp_l) / sigma_r3_t
        sqrt_w_sp_r = np.sqrt(lw * sp_r) / sigma_r3_t
        sp_sum = sp_l + sp_r
        pos_sp = sp_sum > 1e-12
        r3_weight_common = np.where(pos_sp, np.sqrt(lw * np.where(pos_sp, sp_sum, 0.0)) / sigma_r3_t, 0.0)
        r3_frac_l = np.where(pos_sp, sp_l / np.where(pos_sp, sp_sum, 1.0), 0.5)
    else:
        sqrt_lower_w = np.empty(0, dtype=np.float64)
        sqrt_w_sp_l = np.empty(0, dtype=np.float64)
        sqrt_w_sp_r = np.empty(0, dtype=np.float64)
        r3_weight_common = np.empty(0, dtype=np.float64)
        r3_frac_l = np.empty(0, dtype=np.float64)

    m_s = coresets.m_svf
    b_s_flat = build_spline_basis(coresets.svf_t, layout.knot_t, layout.fixed_knot_idx)
    b_s_2d = (
        b_s_flat.reshape(m_s, n_free_k)
        if (m_s > 0 and n_free_k > 0)
        else np.zeros((m_s, n_free_k), dtype=np.float64)
    )
    sw_s = np.sqrt(np.ascontiguousarray(coresets.svf_w[:m_s], dtype=np.float64)) / 0.70 if m_s > 0 else np.empty(0, dtype=np.float64)

    has_chest_lower = bool(slot_pos[SLOT_CHEST] >= 0 and coresets.has_rt_lower[SLOT_CHEST])
    has_hip_lower = bool(slot_pos[SLOT_HIP] >= 0 and coresets.has_rt_lower[SLOT_HIP])
    has_leg_l = bool(
        m_l > 0
        and has_chest_lower
        and has_hip_lower
        and slot_pos[SLOT_L_TH] >= 0
        and coresets.has_rt_lower[SLOT_L_TH]
        and coresets.has_w_lower[SLOT_L_TH]
        and slot_pos[SLOT_L_SH] >= 0
        and coresets.has_rt_lower[SLOT_L_SH]
        and coresets.has_w_lower[SLOT_L_SH]
    )
    has_leg_r = bool(
        m_l > 0
        and has_chest_lower
        and has_hip_lower
        and slot_pos[SLOT_R_TH] >= 0
        and coresets.has_rt_lower[SLOT_R_TH]
        and coresets.has_w_lower[SLOT_R_TH]
        and slot_pos[SLOT_R_SH] >= 0
        and coresets.has_rt_lower[SLOT_R_SH]
        and coresets.has_w_lower[SLOT_R_SH]
    )
    has_foot_l = bool(has_leg_l and slot_pos[SLOT_L_FOOT] >= 0 and coresets.has_rt_lower[SLOT_L_FOOT] and coresets.has_w_lower[SLOT_L_FOOT])
    has_foot_r = bool(has_leg_r and slot_pos[SLOT_R_FOOT] >= 0 and coresets.has_rt_lower[SLOT_R_FOOT] and coresets.has_w_lower[SLOT_R_FOOT])
    n_torso_twist_pairs = (2 if layout.has_waist else 1) if ((has_leg_l or has_leg_r) and has_chest_lower and has_hip_lower) else 0
    has_waist_lower = bool(layout.has_waist and slot_pos[SLOT_WAIST] >= 0 and coresets.has_rt_lower[SLOT_WAIST])
    has_chest_sag_roll = bool(config.fixed_bone_lengths and live_stand_lock and m_l > 0 and has_chest_lower)
    n_spine_copl_slots = ((1 if has_hip_lower else 0) + (1 if has_waist_lower else 0)) if (m_l > 0 and has_chest_lower) else 0

    # Card-6 Part A: unified spineCopl sigma + N_eff normalization on squat-gated priors
    inv_copl_sig = 1.0 / max(1e-6, float(config.spine_copl_sigma_rad))
    copl_norm_inv = np.ones(2, dtype=np.float64)
    twist_norm_inv = 1.0
    sag_roll_norm_inv = 1.0
    if config.spine_prior_neff_norm and m_l > 0 and has_chest_lower:
        c_ch0 = np.clip(np.asarray(coresets.rt_lower[SLOT_CHEST, :m_l, 4], dtype=np.float64), -1.0, 1.0)
        sin_ch0 = np.sqrt(np.maximum(0.0, 1.0 - c_ch0 * c_ch0))
        gate_sag = np.clip((sin_ch0 - 0.18) / 0.18, 0.0, 1.0)
        lw_m = np.asarray(coresets.lower_w[:m_l], dtype=np.float64)
        sag_neff = float(np.cumsum(lw_m * gate_sag * gate_sag)[-1])
        sag_roll_norm_inv = 1.0 / math.sqrt(max(1.0, sag_neff))
        w_ch = np.clip((sin_ch0 - 0.34) / 0.14, 0.0, 1.0)
        for si, (sl, active_sl) in enumerate(((SLOT_HIP, has_hip_lower), (SLOT_WAIST, has_waist_lower))):
            if not active_sl:
                continue
            c_sl0 = np.clip(np.asarray(coresets.rt_lower[sl, :m_l, 4], dtype=np.float64), -1.0, 1.0)
            sin_sl0 = np.sqrt(np.maximum(0.0, 1.0 - c_sl0 * c_sl0))
            w_sl = np.clip((sin_sl0 - 0.18) / 0.16, 0.0, 1.0)
            w_prod = w_ch * w_sl
            copl_neff = float(np.cumsum(lw_m * w_prod * w_prod)[-1])
            copl_norm_inv[si] = 1.0 / math.sqrt(max(1.0, copl_neff))

    torso_dy_pairs_list: list[tuple[int, int]] = []
    if config.fixed_bone_lengths:
        i_ch_p, i_wa_p, i_hp_p = int(slot_pos[SLOT_CHEST]), int(slot_pos[SLOT_WAIST]), int(slot_pos[SLOT_HIP])
        if i_ch_p >= 0 and i_wa_p >= 0 and i_hp_p >= 0:
            torso_dy_pairs_list.extend(((i_ch_p, i_wa_p), (i_wa_p, i_hp_p)))
        elif i_ch_p >= 0 and i_hp_p >= 0:
            torso_dy_pairs_list.append((i_ch_p, i_hp_p))
        elif i_ch_p >= 0 and i_wa_p >= 0:
            torso_dy_pairs_list.append((i_ch_p, i_wa_p))
        elif i_wa_p >= 0 and i_hp_p >= 0:
            torso_dy_pairs_list.append((i_wa_p, i_hp_p))
    torso_dy_coh_pairs = np.array(torso_dy_pairs_list, dtype=np.int32).reshape(-1, 2)

    leg_dy_list: list[int] = []
    if config.fixed_bone_lengths and splice_break_times.size == 0 and slot_pos[SLOT_HIP] >= 0:
        for sl in (SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT):
            pos = int(slot_pos[sl])
            if pos >= 0:
                leg_dy_list.append(pos)
    leg_dy_coh_slots = np.array(leg_dy_list, dtype=np.int32)

    active_arms = [ad for ad in coresets.arms if slot_pos[ad.slot] >= 0 and ad.m > 0] if slot_pos[SLOT_CHEST] >= 0 else []
    has_hip_width_r5 = any(p_k == SLOT_HIP and c_k == SLOT_L_TH for p_k, c_k in layout.svf_edges) and any(
        p_k == SLOT_HIP and c_k == SLOT_R_TH for p_k, c_k in layout.svf_edges
    )

    ep_r2_l, n_ep_r2_l = compute_stance_episodes(coresets.foot_q_l, coresets.lower_sp_l, m_l) if has_leg_l else (np.empty(0, dtype=np.int32), 0)
    ep_r2_r, n_ep_r2_r = compute_stance_episodes(coresets.foot_q_r, coresets.lower_sp_r, m_l) if has_leg_r else (np.empty(0, dtype=np.int32), 0)

    r_layout = build_residual_layout(
        layout=layout,
        coresets=coresets,
        active_arms=active_arms,
        has_leg_l=has_leg_l,
        has_leg_r=has_leg_r,
        has_foot_l=has_foot_l,
        has_foot_r=has_foot_r,
        ep_r2_l=ep_r2_l,
        n_ep_r2_l=n_ep_r2_l,
        ep_r2_r=ep_r2_r,
        n_ep_r2_r=n_ep_r2_r,
        n_torso_twist_pairs=n_torso_twist_pairs,
        has_chest_sag_roll=has_chest_sag_roll,
        n_spine_copl_slots=n_spine_copl_slots,
        n_torso_dy_coh=int(torso_dy_coh_pairs.shape[0]),
        n_leg_dy_coh=int(leg_dy_coh_slots.size),
        has_hip_width_r5=has_hip_width_r5,
    )

    y_floor_hint = float(config.y_floor_hint_m)
    if bones_fixed_vec is not None:
        h_fix = float(bones_fixed_vec[1] + bones_fixed_vec[2] + bones_fixed_vec[4] + bones_fixed_vec[6] + bones_fixed_vec[7] + bones_fixed_vec[8])
        y_ref_kin = float(stand.y_stand_hmd) - h_fix
    elif use_calibrated_fixed_ratios:
        y_ref_kin = float(stand.y_stand_hmd) - fixed_height_ref
    else:
        y_ref_kin = float(stand.y_stand_hmd) - PRIOR_EYE_HEIGHT_M

    lb, ub = _build_box_bounds(
        layout,
        quarantined,
        quarantined_mask,
        y_floor_hint,
        y_ref_kin,
        has_splice_breaks=bool(config.fixed_bone_lengths and splice_break_times.size > 0),
        fixed_bone_lengths=bool(config.fixed_bone_lengths),
    )
    if (
        init_b.size > BONE_SHOULDERS_WIDTH
        and is_custom_calibrated_shoulders_width(config.prior_status, float(init_b[BONE_SHOULDERS_WIDTH]))
    ):
        calibrated_w_sh_m = float(init_b[BONE_SHOULDERS_WIDTH])
    else:
        calibrated_w_sh_m = float("nan")
    first_splice_break_map = float(splice_break_times[0]) if (config.fixed_bone_lengths and splice_break_times.size > 0) else float("inf")

    sig_dy_arr = np.empty(k, dtype=np.float64)
    sig_dx_arr = np.empty(k, dtype=np.float64)
    sig_dz_arr = np.empty(k, dtype=np.float64)
    for i in range(k):
        sl = int(layout.active_slots[i])
        if sl in (SLOT_L_UA, SLOT_R_UA):
            sig_dy_arr[i] = 0.78
        elif sl in (SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT):
            sig_dy_arr[i] = 0.31
        else:
            sig_dy_arr[i] = 0.21
        hip_fault = (sl == SLOT_HIP) and (bool(quarantined[sl]) or ((quarantined_mask & (1 << sl)) != 0))
        if hip_fault:
            sig_dx_arr[i], sig_dz_arr[i] = 0.005, 0.005
        elif sl == SLOT_HIP and not layout.has_waist:
            sig_dx_arr[i], sig_dz_arr[i] = 0.010, 0.010
        elif sl in (SLOT_L_UA, SLOT_R_UA):
            sig_dx_arr[i], sig_dz_arr[i] = 0.025, 0.055
        elif sl in (SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH):
            sig_dx_arr[i], sig_dz_arr[i] = 0.014, 0.022
        else:
            sig_dx_arr[i], sig_dz_arr[i] = 0.022, 0.022

    free_cols = np.array([j for j in range(layout.n_knots) if j != layout.fixed_knot_idx][:n_free_k], dtype=np.int32)
    n_drift_segs = max(0, layout.n_knots - 1)
    if n_drift_segs > 0:
        dt_raw = np.diff(layout.knot_t)
        drift_knot_dt = np.maximum(dt_raw, 1e-6)
        drift_is_break = np.asarray((dt_raw <= 0.01) & bool(config.fixed_bone_lengths), dtype=np.bool_)
    else:
        drift_knot_dt = np.empty(0, dtype=np.float64)
        drift_is_break = np.empty(0, dtype=np.bool_)

    drift_inv_sig_bias = 1.0 / (max(1e-6, float(config.r8_sigma_bias_deg)) * DEG_TO_RAD)
    drift_inv_q_bi = 1.0 / (max(1e-6, float(config.r8_q_bi_deg)) * DEG_TO_RAD)
    drift_inv_sig_jump = 1.0 / (25.0 * DEG_TO_RAD)

    sig_ctrl_off = math.hypot(0.35 * float(config.hand_offset_z), 0.60 * float(config.hand_offset_y))
    sig_ctrl_ang = sig_ctrl_off / 0.30
    sig_dist_base = max(1e-6, float(config.arm_sig_dist_m))
    b_arms: list[np.ndarray] = []
    sqrt_w_arms: list[np.ndarray] = []
    inv_sig_arm_dist = np.empty(len(active_arms), dtype=np.float64)
    inv_sig_arm_orth = np.empty(len(active_arms), dtype=np.float64)
    inv_sig_arm_fwd = np.empty(len(active_arms), dtype=np.float64)
    for a_idx, ad in enumerate(active_arms):
        b_arms.append(build_spline_basis(ad.t_sec, layout.knot_t, layout.fixed_knot_idx))
        cos_ch = np.clip(np.ascontiguousarray(ad.rt_ch, dtype=np.float64).reshape(ad.m, 9)[:, 4], -1.0, 1.0)
        ch_tilt_deg = np.arccos(cos_ch) * RAD_TO_DEG
        u_sq = np.clip((ch_tilt_deg - 30.0) / 30.0, 0.0, 1.0)
        w_sq = 1.0 - 0.80 * (u_sq * u_sq * (3.0 - 2.0 * u_sq))
        sqrt_w_arms.append(np.sqrt(np.ascontiguousarray(ad.w, dtype=np.float64) * w_sq))
        sig_dist = sig_dist_base if ad.uses_wrist_pos else math.hypot(sig_dist_base, sig_ctrl_off)
        sig_orth = 0.16 if ad.uses_wrist_pos else math.hypot(0.16, sig_ctrl_ang)
        sig_fwd = 0.12 if ad.uses_wrist_pos else math.hypot(0.12, sig_ctrl_ang)
        inv_sig_arm_dist[a_idx] = 1.0 / sig_dist
        inv_sig_arm_orth[a_idx] = 1.0 / sig_orth
        inv_sig_arm_fwd[a_idx] = 1.0 / sig_fwd

    # VarPro foot-anchor Cholesky factors
    r2_facs: list[TridiagVarPro] = []
    for sp_side, q_side in ((coresets.lower_sp_l, coresets.foot_q_l), (coresets.lower_sp_r, coresets.foot_q_r)):
        lam = (coresets.lower_w[:m_l] * sp_side[:m_l]) / (sigma_r2_t * sigma_r2_t) if m_l > 0 else np.empty(0, dtype=np.float64)
        kap = 1.0 / np.maximum(q_side[: m_l - 1], 1e-8) if m_l > 1 else np.empty(0, dtype=np.float64)
        r2_facs.append(tridiag_varpro_factor(np.ascontiguousarray(lam, dtype=np.float64), np.ascontiguousarray(kap, dtype=np.float64)))

    # CSR packing for head episodes and arms
    head_ep_lens = [int(g.size) for g in head_ep_groups]
    head_ep_offsets = np.zeros(len(head_ep_groups) + 1, dtype=np.int32)
    if head_ep_lens:
        head_ep_offsets[1:] = np.cumsum(head_ep_lens, dtype=np.int32)
    head_ep_indices = np.concatenate(head_ep_groups).astype(np.int32, copy=False) if head_ep_groups else np.empty(0, dtype=np.int32)

    n_arms = len(active_arms)
    arm_offsets = np.zeros(n_arms + 1, dtype=np.int32)
    if n_arms > 0:
        arm_offsets[1:] = np.cumsum([int(ad.m) for ad in active_arms], dtype=np.int32)
    arm_slots = np.array([int(ad.slot) for ad in active_arms], dtype=np.int32)
    arm_signs = np.array([float(ad.sign) for ad in active_arms], dtype=np.float64)
    arm_uses_wrist = np.array([bool(ad.uses_wrist_pos) for ad in active_arms], dtype=np.bool_)
    tot_arm = int(arm_offsets[n_arms])
    arm_p_hmd = np.concatenate([np.ascontiguousarray(ad.p_hmd, dtype=np.float64).reshape(ad.m, 3) for ad in active_arms], axis=0) if tot_arm > 0 else np.zeros((0, 3), dtype=np.float64)
    arm_r_hmd = np.concatenate([np.ascontiguousarray(ad.r_hmd, dtype=np.float64).reshape(ad.m, 3, 3) for ad in active_arms], axis=0) if tot_arm > 0 else np.zeros((0, 3, 3), dtype=np.float64)
    arm_p_hand = np.concatenate([np.ascontiguousarray(ad.p_hand, dtype=np.float64).reshape(ad.m, 3) for ad in active_arms], axis=0) if tot_arm > 0 else np.zeros((0, 3), dtype=np.float64)
    arm_rt_ch = np.concatenate([np.ascontiguousarray(ad.rt_ch, dtype=np.float64).reshape(ad.m, 3, 3) for ad in active_arms], axis=0) if tot_arm > 0 else np.zeros((0, 3, 3), dtype=np.float64)
    arm_rt_ua = np.concatenate([np.ascontiguousarray(ad.rt_ua, dtype=np.float64).reshape(ad.m, 3, 3) for ad in active_arms], axis=0) if tot_arm > 0 else np.zeros((0, 3, 3), dtype=np.float64)
    arm_has_hip = np.array([bool(ad.has_rt_hip and ad.rt_hip is not None) for ad in active_arms], dtype=np.bool_)
    arm_has_wa = np.array([bool(ad.has_rt_wa and ad.rt_wa is not None) for ad in active_arms], dtype=np.bool_)
    arm_rt_hip = (
        np.concatenate(
            [
                np.ascontiguousarray(ad.rt_hip, dtype=np.float64).reshape(ad.m, 3, 3)
                if (ad.has_rt_hip and ad.rt_hip is not None)
                else np.zeros((ad.m, 3, 3), dtype=np.float64)
                for ad in active_arms
            ],
            axis=0,
        )
        if tot_arm > 0
        else np.zeros((0, 3, 3), dtype=np.float64)
    )
    arm_rt_wa = (
        np.concatenate(
            [
                np.ascontiguousarray(ad.rt_wa, dtype=np.float64).reshape(ad.m, 3, 3)
                if (ad.has_rt_wa and ad.rt_wa is not None)
                else np.zeros((ad.m, 3, 3), dtype=np.float64)
                for ad in active_arms
            ],
            axis=0,
        )
        if tot_arm > 0
        else np.zeros((0, 3, 3), dtype=np.float64)
    )
    arm_damper_gain = (
        np.concatenate(
            [
                np.ascontiguousarray(ad.damper_gain, dtype=np.float64).ravel()
                if (ad.damper_gain is not None and ad.damper_gain.size == ad.m)
                else np.ones(ad.m, dtype=np.float64)
                for ad in active_arms
            ],
            axis=0,
        )
        if tot_arm > 0
        else np.zeros(0, dtype=np.float64)
    )
    if tot_arm > 0 and n_free_k > 0:
        arm_b = np.concatenate([b_arms[ai].reshape(active_arms[ai].m, n_free_k) for ai in range(n_arms)], axis=0)
    else:
        arm_b = np.zeros((tot_arm, n_free_k), dtype=np.float64)
    arm_sqrt_w = np.concatenate(sqrt_w_arms) if tot_arm > 0 else np.zeros(0, dtype=np.float64)

    # Contiguous (..., 3) / (..., 3, 3) views of coreset arrays
    p_hmd_head = np.ascontiguousarray(coresets.p_hmd_head, dtype=np.float64).reshape(m_h, 3) if m_h > 0 else np.zeros((0, 3), dtype=np.float64)
    has_rt_head = (
        np.ascontiguousarray(coresets.has_rt_head, dtype=np.bool_)
        if coresets.has_rt_head is not None
        else np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    )
    rt_head = (
        np.ascontiguousarray(coresets.rt_head, dtype=np.float64).reshape(MAX_BODY_SLOTS, m_h, 3, 3)
        if (m_h > 0 and coresets.rt_head is not None)
        else np.zeros((MAX_BODY_SLOTS, m_h, 3, 3), dtype=np.float64)
    )
    b_h_2d = (
        build_spline_basis(coresets.head_t, layout.knot_t, layout.fixed_knot_idx).reshape(m_h, n_free_k)
        if (m_h > 0 and n_free_k > 0 and coresets.head_t is not None)
        else np.zeros((m_h, n_free_k), dtype=np.float64)
    )
    r_hmd_head = np.ascontiguousarray(coresets.r_hmd_head, dtype=np.float64).reshape(m_h, 3, 3) if m_h > 0 else np.zeros((0, 3, 3), dtype=np.float64)
    p_hmd_lower = np.ascontiguousarray(coresets.p_hmd_lower, dtype=np.float64).reshape(m_l, 3) if m_l > 0 else np.zeros((0, 3), dtype=np.float64)
    r_hmd_lower = np.ascontiguousarray(coresets.r_hmd_lower, dtype=np.float64).reshape(m_l, 3, 3) if m_l > 0 else np.zeros((0, 3, 3), dtype=np.float64)
    rt_lower = np.ascontiguousarray(coresets.rt_lower, dtype=np.float64).reshape(MAX_BODY_SLOTS, m_l, 3, 3) if m_l > 0 else np.zeros((MAX_BODY_SLOTS, 0, 3, 3), dtype=np.float64)
    w_lower = np.ascontiguousarray(coresets.w_lower, dtype=np.float64).reshape(MAX_BODY_SLOTS, m_l, 3) if m_l > 0 else np.zeros((MAX_BODY_SLOTS, 0, 3), dtype=np.float64)
    a_hmd_svf = np.ascontiguousarray(coresets.a_hmd_svf, dtype=np.float64).reshape(m_s, 3) if m_s > 0 else np.zeros((0, 3), dtype=np.float64)
    k_hmd_svf = np.ascontiguousarray(coresets.k_hmd_svf, dtype=np.float64).reshape(m_s, 3, 3) if m_s > 0 else np.zeros((0, 3, 3), dtype=np.float64)
    a_svf = np.ascontiguousarray(coresets.a_svf, dtype=np.float64).reshape(MAX_BODY_SLOTS, m_s, 3) if m_s > 0 else np.zeros((MAX_BODY_SLOTS, 0, 3), dtype=np.float64)
    kt_svf = np.ascontiguousarray(coresets.kt_svf, dtype=np.float64).reshape(MAX_BODY_SLOTS, m_s, 3, 3) if m_s > 0 else np.zeros((MAX_BODY_SLOTS, 0, 3, 3), dtype=np.float64)

    raw_head_init = float(init_b[BONE_HEAD]) if init_b.size > BONE_HEAD else 0.10
    l_head_ref = min(0.25, max(0.02, raw_head_init if math.isfinite(raw_head_init) else 0.10))
    sig_head = 0.020 if is_calibrated_prior(config.prior_status) else 0.08

    map_layout = MapLayout(
        k=k,
        p_dim=layout.n_params,
        n_data=r_layout.n_data,
        n_tot=r_layout.n_total,
        n_knots=layout.n_knots,
        n_free_k=n_free_k,
        n_drift_slots=layout.n_drift_slots,
        n_svf_edges=len(layout.svf_edges),
        n_arms=n_arms,
        m_h=m_h,
        m_l=m_l,
        m_s=m_s,
        solve_bones=layout.solve_bones,
        has_waist=layout.has_waist,
        enable_drift=layout.enable_drift,
        has_leg_l=has_leg_l,
        has_leg_r=has_leg_r,
        has_foot_l=has_foot_l,
        has_foot_r=has_foot_r,
        has_hip_width_r5=has_hip_width_r5,
        idx_floor=layout.idx_floor,
        idx_psi0=layout.idx_psi0,
        idx_w6t=layout.idx_w6t,
        idx_arm_ksta=layout.idx_arm_ksta,
        phi_start=layout.phi_start,
        dy_start=layout.dy_start,
        dxz_start=layout.dxz_start,
        u_edges_start=layout.u_edges_start,
        drift_start=layout.drift_start,
        r1_start=r_layout.r1_start,
        r1_len=r_layout.r1_len,
        r236_start=r_layout.r236_start,
        r236_len=r_layout.r236_len,
        r4_start=r_layout.r4_start,
        r4_len=r_layout.r4_len,
        r5_start=r_layout.r5_start,
        r5_len=r_layout.r5_len,
        active_slots=layout.active_slots,
        slot_pos=layout.slot_pos,
        drift_slot_index=layout.drift_slot_index,
        param_mask=layout.param_mask,
        is_arm_param=layout.is_arm_param,
        svf_edge_p=layout.svf_edge_p,
        svf_edge_c=layout.svf_edge_c,
        svf_edge_is_arm=layout.svf_edge_is_arm,
        arm_svf_slot_mask=layout.arm_svf_slot_mask,
        has_hmd_arm_svf_edge=layout.has_hmd_arm_svf_edge,
        block_starts=np.array((r_layout.r1_start, r_layout.r236_start, r_layout.r4_start, r_layout.r5_start, r_layout.n_data), dtype=np.int32),
        block_lens=np.array((r_layout.r1_len, r_layout.r236_len, r_layout.r4_len, r_layout.r5_len, r_layout.n_prior), dtype=np.int32),
        block_bits=np.array((BIT_R1, BIT_R236, BIT_R4, BIT_R5, BIT_PRIOR), dtype=np.int32),
    )

    map_data = MapData(
        head_w=np.ascontiguousarray(coresets.head_w, dtype=np.float64).ravel(),
        p_hmd_head=p_hmd_head,
        r_hmd_head=r_hmd_head,
        head_ep_offsets=head_ep_offsets,
        head_ep_indices=head_ep_indices,
        has_rt_head=has_rt_head,
        rt_head=rt_head,
        b_h=np.ascontiguousarray(b_h_2d, dtype=np.float64),
        lower_t=np.ascontiguousarray(coresets.lower_t, dtype=np.float64).ravel(),
        sqrt_lower_w=np.ascontiguousarray(sqrt_lower_w, dtype=np.float64),
        sqrt_w_sp_l=np.ascontiguousarray(sqrt_w_sp_l, dtype=np.float64),
        sqrt_w_sp_r=np.ascontiguousarray(sqrt_w_sp_r, dtype=np.float64),
        r3_weight_common=np.ascontiguousarray(r3_weight_common, dtype=np.float64),
        r3_frac_l=np.ascontiguousarray(r3_frac_l, dtype=np.float64),
        p_hmd_lower=p_hmd_lower,
        r_hmd_lower=r_hmd_lower,
        has_rt_lower=np.ascontiguousarray(coresets.has_rt_lower, dtype=np.bool_),
        rt_lower=rt_lower,
        has_w_lower=np.ascontiguousarray(coresets.has_w_lower, dtype=np.bool_),
        w_lower=w_lower,
        lower_damper_gain=np.ascontiguousarray(s1_init.lower_damper_gain, dtype=np.float64).ravel(),
        b_l=np.ascontiguousarray(b_l_2d, dtype=np.float64),
        foot_l=r2_facs[0],
        foot_r=r2_facs[1],
        arm_offsets=arm_offsets,
        arm_slots=arm_slots,
        arm_signs=arm_signs,
        arm_uses_wrist=arm_uses_wrist,
        arm_p_hmd=np.ascontiguousarray(arm_p_hmd, dtype=np.float64),
        arm_r_hmd=np.ascontiguousarray(arm_r_hmd, dtype=np.float64),
        arm_p_hand=np.ascontiguousarray(arm_p_hand, dtype=np.float64),
        arm_rt_ch=np.ascontiguousarray(arm_rt_ch, dtype=np.float64),
        arm_rt_ua=np.ascontiguousarray(arm_rt_ua, dtype=np.float64),
        arm_has_hip=arm_has_hip,
        arm_has_wa=arm_has_wa,
        arm_rt_hip=np.ascontiguousarray(arm_rt_hip, dtype=np.float64),
        arm_rt_wa=np.ascontiguousarray(arm_rt_wa, dtype=np.float64),
        arm_damper_gain=np.ascontiguousarray(arm_damper_gain, dtype=np.float64),
        arm_b=np.ascontiguousarray(arm_b, dtype=np.float64),
        arm_sqrt_w=np.ascontiguousarray(arm_sqrt_w, dtype=np.float64),
        inv_sig_arm_dist=inv_sig_arm_dist,
        inv_sig_arm_orth=inv_sig_arm_orth,
        inv_sig_arm_fwd=inv_sig_arm_fwd,
        hand_offset_y=float(config.hand_offset_y),
        hand_offset_z=float(config.hand_offset_z),
        a_hmd_svf=a_hmd_svf,
        k_hmd_svf=k_hmd_svf,
        has_a_svf=np.ascontiguousarray(coresets.has_a_svf, dtype=np.bool_),
        a_svf=a_svf,
        has_kt_svf=np.ascontiguousarray(coresets.has_kt_svf, dtype=np.bool_),
        kt_svf=kt_svf,
        b_s=np.ascontiguousarray(b_s_2d, dtype=np.float64),
        sw_s=np.ascontiguousarray(sw_s, dtype=np.float64),
    )

    u_edge_prior = _build_u_edge_prior_vec(layout, init_b, config.u_nom_priors)

    map_priors = MapPriors(
        fixed_bone_lengths=bool(config.fixed_bone_lengths),
        use_calibrated_fixed_ratios=use_calibrated_fixed_ratios,
        has_fixed_bones_ref=(fixed_bones_ref is not None),
        fixed_bones_ref=np.ascontiguousarray(fixed_bones_ref, dtype=np.float64) if fixed_bones_ref is not None else np.zeros(NUM_BONES, dtype=np.float64),
        bones_fixed_vec=np.ascontiguousarray(bones_fixed_vec, dtype=np.float64) if bones_fixed_vec is not None else np.zeros(NUM_BONES, dtype=np.float64),
        fixed_height_ref=fixed_height_ref,
        l_head_ref=l_head_ref,
        sig_head=sig_head,
        calibrated_w_sh_m=calibrated_w_sh_m,
        y_ref_kin=y_ref_kin,
        psi_body0_init=float(s1_init.psi_body0),
        phi_init=np.ascontiguousarray(s1_init.phi_init, dtype=np.float64),
        sig_dy_arr=sig_dy_arr,
        sig_dx_arr=sig_dx_arr,
        sig_dz_arr=sig_dz_arr,
        knot_t=layout.knot_t,
        free_cols=free_cols,
        drift_knot_dt=np.ascontiguousarray(drift_knot_dt, dtype=np.float64),
        drift_is_break=np.ascontiguousarray(drift_is_break, dtype=np.bool_),
        drift_inv_sig_bias=drift_inv_sig_bias,
        drift_inv_q_bi=drift_inv_q_bi,
        drift_inv_sig_jump=drift_inv_sig_jump,
        r8_use_pseudo_huber=bool(config.r8_use_pseudo_huber),
        r8_pseudo_huber_d=max(1e-6, float(config.r8_pseudo_huber_d)),
        torso_dy_coh_pairs=np.ascontiguousarray(torso_dy_coh_pairs, dtype=np.int32),
        leg_dy_coh_slots=np.ascontiguousarray(leg_dy_coh_slots, dtype=np.int32),
        n_torso_twist_pairs=n_torso_twist_pairs,
        has_chest_sag_roll=has_chest_sag_roll,
        n_spine_copl_slots=n_spine_copl_slots,
        inv_copl_sig=inv_copl_sig,
        twist_norm_inv=twist_norm_inv,
        sag_roll_norm_inv=sag_roll_norm_inv,
        copl_norm_inv=copl_norm_inv,
        first_splice_break_map=first_splice_break_map,
        u_edge_prior=np.ascontiguousarray(u_edge_prior, dtype=np.float64),
        lb=lb,
        ub=ub,
        r8_arm_use_pseudo_huber=bool(config.r8_arm_use_pseudo_huber),
    )

    fw = FrozenWeights(
        r3_roll_scale=np.ones(m_l, dtype=np.float64),
        sw_kn=np.zeros((2, m_l), dtype=np.float64),
        inv_sig_r6z=np.full((2, m_l), 1.0 / 0.45, dtype=np.float64),
        inv_sig_r6tw=np.full((2, m_l), 1.0 / 0.30, dtype=np.float64),
        sw_ank=np.zeros((2, m_l), dtype=np.float64),
        arm_w_bend=np.zeros(tot_arm, dtype=np.float64),
        p_c7_head=np.zeros((m_h, 3), dtype=np.float64),
    )

    quarantined_mask_out = int(quarantined_mask)
    for sl_v in layout.active_slots:
        sl = int(sl_v)
        if sl < quarantined.size and bool(quarantined[sl]):
            quarantined_mask_out |= 1 << sl

    return MapContext(
        problem=MapProblem(map_layout, map_data, map_priors),
        fw=fw,
        layout=layout,
        r_layout=r_layout,
        active_slots=layout.active_slots,
        slot_is_imu=np.ascontiguousarray(slot_is_imu, dtype=np.bool_),
        slot_has_accel=np.ascontiguousarray(slot_has_accel, dtype=np.bool_),
        quarantined_mask=quarantined_mask_out,
        stand=stand,
        coresets=coresets,
        s1_init=s1_init,
        config=config,
        active_arms=active_arms,
        sqrt_w_arms=sqrt_w_arms,
        ep_r2_l=ep_r2_l,
        n_ep_r2_l=n_ep_r2_l,
        ep_r2_r=ep_r2_r,
        n_ep_r2_r=n_ep_r2_r,
        y_floor_hint=y_floor_hint,
        y_ref_kin=y_ref_kin,
        calibrated_w_sh_m=calibrated_w_sh_m,
        has_leg_l=has_leg_l,
        has_leg_r=has_leg_r,
        has_foot_l=has_foot_l,
        has_foot_r=has_foot_r,
        has_hip_width_r5=has_hip_width_r5,
    )


def make_map_x0(ctx: MapContext, y_floor_init: float) -> np.ndarray:
    """Build initial MAP state vector x0 (UCS:8143-8188)."""
    layout = ctx.layout
    pri = ctx.problem.priors
    lb, ub = pri.lb, pri.ub
    x0 = np.zeros(layout.n_params, dtype=np.float64)
    fl_min = float(lb[layout.idx_floor]) + 0.1
    fl_max = float(ub[layout.idx_floor]) - 0.1
    if layout.solve_bones:
        if pri.use_calibrated_fixed_ratios and pri.has_fixed_bones_ref:
            ref_b = np.where(np.isfinite(pri.fixed_bones_ref), pri.fixed_bones_ref, _DEFAULT_INTERNAL_BONES13)
            x0[:13] = np.clip(ref_b, lb[:13], ub[:13])
            if math.isfinite(ctx.calibrated_w_sh_m):
                x0[9] = max(float(lb[9]), min(float(ub[9]), ctx.calibrated_w_sh_m))
        else:
            h0 = max(1.25, min(2.05, float(ctx.stand.y_stand_hmd) - y_floor_init))
            init_b = ctx.config.initial_bone_lengths_m
            init_head = float(init_b[BONE_HEAD]) if init_b.size > BONE_HEAD else 0.10
            h_clamped = init_head if math.isfinite(init_head) else 0.10
            x0[0] = max(float(lb[0]), min(float(ub[0]), h_clamped))
            x0[1] = 0.055 * h0
            x0[2] = 0.365 * h0
            x0[3] = 0.0
            x0[4] = 0.040
            x0[5] = 0.160 * h0
            x0[6] = 0.255 * h0
            x0[7] = 0.255 * h0
            x0[8] = 0.038 * h0
            x0[9] = max(float(lb[9]), min(float(ub[9]), ctx.calibrated_w_sh_m)) if math.isfinite(ctx.calibrated_w_sh_m) else 0.220 * h0
            x0[10] = 0.055 * h0
            x0[11] = 0.195 * h0
            x0[12] = 0.180 * h0
        x0[layout.idx_floor] = max(fl_min, min(fl_max, y_floor_init))
    else:
        bf = pri.bones_fixed_vec
        h_fix = float(bf[1] + bf[2] + bf[4] + bf[6] + bf[7] + bf[8])
        x0[layout.idx_floor] = max(fl_min, min(fl_max, float(ctx.stand.y_stand_hmd) - h_fix))
    x0[layout.idx_psi0] = float(ctx.s1_init.psi_body0)
    x0[layout.idx_w6t] = 0.68
    x0[layout.phi_start : layout.phi_start + layout.k] = ctx.s1_init.phi_init[ctx.active_slots]
    x0[layout.dy_start : layout.dy_start + layout.k] = ctx.s1_init.dy_init[ctx.active_slots]
    if layout.n_u_vecs > 0:
        u_end = layout.drift_start
        x0[layout.u_edges_start : u_end] = np.clip(
            pri.u_edge_prior,
            lb[layout.u_edges_start : u_end],
            ub[layout.u_edges_start : u_end],
        )
    if layout.idx_arm_ksta >= 0:
        x0[layout.idx_arm_ksta] = ARM_KSTA_PRIOR_MU
    return x0


# ---------------------------------------------------------------------------
# Stage 3A (Body) & Stage 3B (Arms) Drivers
# ---------------------------------------------------------------------------


def _stage_frozen_mask(layout: StateLayout, stage_mode: int) -> np.ndarray:
    if stage_mode == STAGE_BODY:
        return layout.is_arm_param
    if stage_mode == STAGE_ARM:
        return ~layout.is_arm_param
    return np.zeros(layout.n_params, dtype=np.bool_)


def run_box_lm(
    ctx: MapContext,
    x_init: np.ndarray,
    data_weights: np.ndarray | None,
    huber_k: float,
    max_iter: int,
    ftol: float,
    xtol: float,
    stage_mode: int = STAGE_ALL,
) -> np.ndarray:
    """Projected box-constrained Levenberg-Marquardt driver with cooperative pacing (UCS:9594-9722)."""
    prob = ctx.problem
    lay = prob.layout
    pri = prob.priors
    frozen = _stage_frozen_mask(ctx.layout, stage_mode)
    x = np.where(frozen, x_init, np.clip(x_init, pri.lb, pri.ub)).astype(np.float64, copy=True)

    use_w = data_weights is not None
    dw = np.ascontiguousarray(data_weights, dtype=np.float64) if use_w else _EMPTY_F64
    r0 = np.zeros(lay.n_tot, dtype=np.float64)
    jac = np.zeros((lay.p_dim, lay.n_tot), dtype=np.float64)
    hess = np.zeros((lay.p_dim, lay.p_dim), dtype=np.float64)

    residuals(prob, ctx.fw, x, dw, use_w, BIT_ALL, stage_mode, r0)
    f0 = float(objective(r0, lay.n_tot, huber_k))
    lam = 1e-3
    pacer = ctx.config.pacer

    for _ in range(max_iter):
        _maybe_yield(pacer)
        ctx.total_lm_iters += 1
        status, f0, lam = box_lm_step(
            prob, ctx.fw, x, dw, use_w, huber_k, ftol, xtol, stage_mode, f0, lam, r0, jac, hess
        )
        if status != 1:
            break
    return x


def run_cauchy_irls(
    ctx: MapContext,
    x_start: np.ndarray,
    n_outer: int,
    stage_mode: int = STAGE_ALL,
    base_w_irls: np.ndarray | None = None,
) -> IrlsResult:
    """Cauchy (c=2.5) IRLS on active data rows only; priors remain non-redescending L2 (UCS:9724-9809)."""
    prob = ctx.problem
    lay = prob.layout
    pri = prob.priors
    layout = ctx.layout
    r_layout = ctx.r_layout
    n_data = lay.n_data

    row_active = np.zeros(n_data, dtype=np.bool_)
    if stage_mode == STAGE_ALL:
        row_active[:] = True
    elif stage_mode == STAGE_BODY:
        if r_layout.r4_start > 0:
            row_active[: r_layout.r4_start] = True
        p5 = r_layout.r5_start
        for e in range(len(layout.svf_edges)):
            nxt = p5 + lay.m_s * 3
            if not bool(layout.svf_edge_is_arm[e]):
                row_active[p5:nxt] = True
            p5 = nxt
        if ctx.has_hip_width_r5 and p5 < n_data:
            row_active[p5] = True
    elif stage_mode == STAGE_ARM:
        if r_layout.r4_len > 0:
            row_active[r_layout.r4_start : r_layout.r4_start + r_layout.r4_len] = True
        p5 = r_layout.r5_start
        for e in range(len(layout.svf_edges)):
            nxt = p5 + lay.m_s * 3
            if bool(layout.svf_edge_is_arm[e]):
                row_active[p5:nxt] = True
            p5 = nxt

    frozen = _stage_frozen_mask(layout, stage_mode)
    x_cur = np.where(frozen, x_start, np.clip(x_start, pri.lb + 1e-9, pri.ub - 1e-9)).astype(np.float64, copy=True)

    r_buf = np.zeros(lay.n_tot, dtype=np.float64)
    update_frozen_weights(prob, ctx.fw, x_cur, stage_mode != STAGE_ARM, stage_mode == STAGE_ARM)
    residuals(prob, ctx.fw, x_cur, _EMPTY_F64, False, BIT_ALL, stage_mode, r_buf)

    w_irls = base_w_irls.copy() if base_w_irls is not None else np.ones(n_data, dtype=np.float64)
    ar = np.abs(r_buf[:n_data])
    w_init = np.where(ar <= 2.0, 1.0, np.sqrt(2.0 / np.maximum(ar, 1e-12)))
    w_irls = np.where(row_active, w_init, w_irls)

    for it in range(n_outer):
        x_cur = run_box_lm(
            ctx=ctx,
            x_init=x_cur,
            data_weights=w_irls,
            huber_k=0.0,
            max_iter=25 if it < n_outer - 1 else 35,
            ftol=1e-6,
            xtol=1e-6,
            stage_mode=stage_mode,
        )
        update_frozen_weights(prob, ctx.fw, x_cur, stage_mode != STAGE_ARM, stage_mode == STAGE_ARM)
        residuals(prob, ctx.fw, x_cur, _EMPTY_F64, False, BIT_ALL, stage_mode, r_buf)
        u = r_buf[:n_data] / 2.5
        w_irls = np.where(row_active, 1.0 / np.sqrt(1.0 + u * u), w_irls)

    residuals(prob, ctx.fw, x_cur, _EMPTY_F64, False, BIT_ALL, stage_mode, r_buf)
    u = r_buf[:n_data] / 2.5
    cost_data = float(np.sum(0.5 * (2.5 * 2.5) * np.log1p(u * u)))
    r_pr = r_buf[n_data : lay.n_tot]
    cost_prior = float(0.5 * np.dot(r_pr, r_pr))
    return IrlsResult(x=x_cur, cost_map=cost_data + cost_prior, w_irls=w_irls)


def run_stage3_arms(ctx: MapContext, x_body_opt: np.ndarray, w_irls_body: np.ndarray) -> IrlsResult:
    """Stage 3B: Solve floating arms conditioned strictly on frozen Stage 3A body x_free."""
    if ctx.layout.p_a == 0:
        return IrlsResult(x=x_body_opt, cost_map=0.0, w_irls=w_irls_body)
    update_frozen_weights(ctx.problem, ctx.fw, x_body_opt, False, True)
    x_arm_huber = run_box_lm(
        ctx=ctx,
        x_init=x_body_opt,
        data_weights=None,
        huber_k=2.0,
        max_iter=35,
        ftol=1e-5,
        xtol=1e-5,
        stage_mode=STAGE_ARM,
    )
    return run_cauchy_irls(ctx, x_arm_huber, n_outer=3, stage_mode=STAGE_ARM, base_w_irls=w_irls_body)


def run_stage3_floor_free(ctx: MapContext) -> Stage3Result:
    """Stage 3A (floor-free body, zero arm feedback) -> Stage 3B (arms on frozen x_free)."""
    prob = ctx.problem
    x_free0 = make_map_x0(ctx, ctx.y_ref_kin)
    update_frozen_weights(prob, ctx.fw, x_free0, False, False)
    r_init = np.zeros(prob.layout.n_tot, dtype=np.float64)
    residuals(prob, ctx.fw, x_free0, _EMPTY_F64, False, BIT_R236, STAGE_BODY, r_init)
    foot_slide_old_cm = compute_foot_slide_cm(
        r_init,
        ctx.r_layout,
        prob.layout.m_l,
        ctx.has_leg_l,
        ctx.has_leg_r,
        ctx.has_foot_l,
        ctx.has_foot_r,
        (prob.data.foot_l, prob.data.foot_r),
    )
    x_body_huber = run_box_lm(
        ctx=ctx,
        x_init=x_free0,
        data_weights=None,
        huber_k=2.0,
        max_iter=45,
        ftol=1e-5,
        xtol=1e-5,
        stage_mode=STAGE_BODY,
    )
    body_irls = run_cauchy_irls(ctx, x_body_huber, n_outer=3, stage_mode=STAGE_BODY)
    final_irls = run_stage3_arms(ctx, body_irls.x, body_irls.w_irls)
    raw_floor_offset_m = float(final_irls.x[ctx.layout.idx_floor]) - ctx.y_floor_hint
    floor_branch = "fixed_bones_automount" if ctx.config.fixed_bone_lengths else "floor_free"
    return Stage3Result(
        x_opt=final_irls.x,
        w_irls_opt=final_irls.w_irls,
        floor_branch=floor_branch,
        raw_floor_offset_m=raw_floor_offset_m,
        foot_slide_old_cm=foot_slide_old_cm,
    )


def compute_arm_bent_elbow_ok(ctx: MapContext, x_opt: np.ndarray) -> bool:
    """Vectorized bent-elbow conditioning & motion-excitation check for arm observability (UCS:9870-9993)."""
    layout = ctx.layout
    i_ch = int(layout.slot_pos[SLOT_CHEST])
    if not ctx.active_arms or ctx.r_layout.r4_len <= 0 or i_ch < 0:
        return False
    dat = ctx.problem.data
    b_f = x_opt if layout.solve_bones else ctx.problem.priors.bones_fixed_vec
    l_head, l_neck, w_sh, d_sh, l_ua = float(b_f[0]), float(b_f[1]), float(b_f[9]), float(b_f[10]), float(b_f[11])
    phi_ch = float(x_opt[layout.phi_start + i_ch])
    r_right = _compute_slot_r_right_np(layout, x_opt)
    v_neck_local = np.array((0.0, -l_neck, l_head), dtype=np.float64)

    total_arm_balls = 0
    n_active_arms = 0
    bent_count = 0
    g00 = 0.0
    g01 = 0.0
    g11 = 0.0
    any_arm_excited = False

    for a_idx, ad in enumerate(ctx.active_arms):
        s0 = int(dat.arm_offsets[a_idx])
        s1 = int(dat.arm_offsets[a_idx + 1])
        ma = s1 - s0
        i_ua = int(layout.slot_pos[ad.slot])
        if i_ua < 0 or ma <= 0:
            continue
        n_active_arms += 1
        phi_ua = float(x_opt[layout.phi_start + i_ua])
        arm_b_slice = dat.arm_b[s0:s1]
        dpsi_ch = _eval_drift_np(layout, i_ch, arm_b_slice, x_opt)
        dpsi_ua = _eval_drift_np(layout, i_ua, arm_b_slice, x_opt)

        r_ch_w = rot_y_batch(phi_ch - dpsi_ch) @ (dat.arm_rt_ch[s0:s1] @ r_right[i_ch])
        r_ua_w = rot_y_batch(phi_ua - dpsi_ua) @ (dat.arm_rt_ua[s0:s1] @ r_right[i_ua])
        i_hp_a = int(layout.slot_pos[SLOT_HIP])
        i_wa_a = int(layout.slot_pos[SLOT_WAIST])
        use_cs = bool(dat.arm_has_hip[a_idx] and i_hp_a >= 0)
        if use_cs:
            dpsi_hp = _eval_drift_np(layout, i_hp_a, arm_b_slice, x_opt)
            r_hp_w = rot_y_batch(float(x_opt[layout.phi_start + i_hp_a]) - dpsi_hp) @ (dat.arm_rt_hip[s0:s1] @ r_right[i_hp_a])
            if layout.has_waist and bool(dat.arm_has_wa[a_idx]) and i_wa_a >= 0:
                dpsi_wa = _eval_drift_np(layout, i_wa_a, arm_b_slice, x_opt)
                r_wa_w = rot_y_batch(float(x_opt[layout.phi_start + i_wa_a]) - dpsi_wa) @ (dat.arm_rt_wa[s0:s1] @ r_right[i_wa_a])
            else:
                r_rel = np.einsum("nji,njk->nik", r_hp_w, r_ch_w)
                r_wa_w = np.einsum("nij,njk->nik", r_hp_w, so3_exp_batch(float(x_opt[layout.idx_w6t]) * so3_log_batch(r_rel)))
            rh9 = np.empty(9, dtype=np.float64)
            rsl63 = np.zeros(63, dtype=np.float64)
            sp4 = np.empty(4, dtype=np.float64)
            p_neck = np.empty((ma, 3), dtype=np.float64)
            ucy = np.empty((ma, 3), dtype=np.float64)
            rh_s = dat.arm_r_hmd[s0:s1]
            ph_s = dat.arm_p_hmd[s0:s1]
            dg_s = dat.arm_damper_gain[s0:s1]
            for m in range(ma):
                rh9[:] = rh_s[m].ravel()
                rsl63[0:9] = r_hp_w[m].ravel()
                rsl63[9:18] = r_wa_w[m].ravel()
                rsl63[18:27] = r_ch_w[m].ravel()
                compute_raw_deltas_rad_njit(rh9, rsl63, sp4)
                dg = float(dg_s[m])
                dn, dc = float(sp4[0]) * dg, float(sp4[2]) * dg
                cn, sn, cc, sc = math.cos(dn), math.sin(dn), math.cos(dc), math.sin(dc)
                p_neck[m] = ph_s[m] + l_head * rh_s[m, :, 2] - l_neck * (rh_s[m, :, 1] * cn + rh_s[m, :, 2] * sn)
                ucy[m] = r_ch_w[m, :, 1] * cc + r_ch_w[m, :, 2] * sc
        else:
            p_neck = dat.arm_p_hmd[s0:s1] + dat.arm_r_hmd[s0:s1] @ v_neck_local
            ucy = r_ch_w[:, :, 1]
        half_w_sh = 0.5 * float(ad.sign) * w_sh
        p_sh = p_neck + half_w_sh * r_ch_w[:, :, 0] - d_sh * ucy

        r_ua_y = r_ua_w[:, :, 1].copy()
        k_sta = float(x_opt[layout.idx_arm_ksta]) if layout.idx_arm_ksta >= 0 else 1.0
        if abs(k_sta - 1.0) > 1e-6:
            ct = np.clip(np.sum(r_ua_y * ucy, axis=1), -1.0, 1.0)
            th_e = np.minimum(3.08, np.arccos(ct) / k_sta)
            perp = r_ua_y - ct[:, None] * ucy
            pn = np.sqrt(np.sum(perp * perp, axis=1))
            ok_p = pn > 1e-9
            r_ua_y[ok_p] = np.cos(th_e[ok_p])[:, None] * ucy[ok_p] + (np.sin(th_e[ok_p]) / pn[ok_p])[:, None] * perp[ok_p]
        p_hand = dat.arm_p_hand[s0:s1]
        vf = p_hand - (p_sh - l_ua * r_ua_y)
        fa_d = np.maximum(1e-6, np.sqrt(np.sum(vf * vf, axis=1)))
        dot_ua = np.sum(vf * r_ua_y, axis=1) / fa_d
        flex_deg = np.arccos(np.clip(-dot_ua, -1.0, 1.0)) * RAD_TO_DEG
        bent_count += int(np.count_nonzero((flex_deg >= 65.0) & (flex_deg <= 135.0)))
        j0 = dot_ua * 100.0
        g00 += float(np.sum(j0 * j0))
        g01 += float(np.sum(j0 * (-100.0)))
        g11 += 10000.0 * ma
        total_arm_balls += ma

        if ma >= 8:
            mu = np.mean(r_ua_y, axis=0)
            mu_n = max(1e-6, float(np.linalg.norm(mu)))
            n_hat = mu / mu_n
            angs = np.arccos(np.clip(r_ua_y @ n_hat, -1.0, 1.0)) * RAD_TO_DEG
            angs.sort()
            ang95 = float(angs[((ma - 1) * 95) // 100])
            mp = np.mean(p_hand, axis=0)
            dp_h = p_hand - mp
            pos_std_m = math.sqrt(float(np.sum(dp_h * dp_h)) / float(ma))
            if ang95 >= 20.0 and pos_std_m >= 0.05:
                any_arm_excited = True

    if total_arm_balls < 12 or not any_arm_excited:
        return False
    inv_t = 1.0 / float(total_arm_balls)
    m00, m01, m11 = g00 * inv_t, g01 * inv_t, g11 * inv_t
    tr = m00 + m11
    df = m00 - m11
    disc = math.sqrt(max(0.0, df * df + 4.0 * m01 * m01))
    sv0 = math.sqrt(max(0.0, 0.5 * (tr + disc)))
    sv1 = math.sqrt(max(0.0, 0.5 * (tr - disc)))
    cond = (sv0 / sv1) if sv1 > 1e-6 else 999.0
    cap_bent = 12 if n_active_arms >= 2 else 8
    req_bent = min(cap_bent, max(8, int(math.ceil(0.10 * total_arm_balls))))
    return bool(bent_count >= req_bent and sv1 >= 12.0 and cond <= 12.0)


# ---------------------------------------------------------------------------
# Stage 4 Dispersion, Sandwich Laplace Covariance, & Schur Queries
# ---------------------------------------------------------------------------


def _acc_series_disp(r0: np.ndarray, offset: int, n_steps: int, n_ch: int, acc: np.ndarray) -> None:
    if n_steps <= 0 or n_ch <= 0:
        return
    seg = r0[offset : offset + n_steps * n_ch].reshape(n_steps, n_ch)
    acc[0] += float(np.sum(seg * seg))
    if n_steps >= 2:
        acc[1] += float(np.sum(seg[1:] * seg[:-1]))
    if n_steps >= 3:
        acc[2] += float(np.sum(seg[2:] * seg[:-2]))
    acc[3] += float(np.count_nonzero(np.abs(seg) > 1e-9))


def _finalize_block_inflate(acc: np.ndarray, len_b: int, dof_ratio: float) -> float:
    if len_b <= 0:
        return 1.0
    denom = float(acc[0])
    n_eff = float(acc[3]) if acc[3] > 1.0 else 1.0
    ms_b = denom / n_eff
    rho1 = float(acc[1]) / (denom + 1e-12)
    rho2 = float(acc[2]) / (denom + 1e-12)
    r1_pos = rho1 if rho1 > 0.0 else 0.0
    r2_pos = rho2 if rho2 > 0.0 else 0.0
    bartlett = max(1.0, min(4.0, 1.0 + 2.0 * ((2.0 / 3.0) * r1_pos + (1.0 / 3.0) * r2_pos)))
    return max(1.0, min(12.0, ms_b * dof_ratio * bartlett))


def _finalize_edge_rao_dispersion(
    acc: np.ndarray,
    len_b: int,
    dof_ratio: float,
    sum_w_eff: float = 0.0,
) -> float:
    """Weighted empirical dispersion s2_hat * tau_autocorr for saved-strap Rao-score test."""
    if len_b <= 0 or float(acc[3]) < 6.0:
        return 1.0
    denom = float(acc[0])
    if denom <= 1e-12:
        return 1.0
    n_eff = float(sum_w_eff) if sum_w_eff >= 6.0 else float(acc[3])
    ms_b = denom / n_eff
    rho1 = float(acc[1]) / (denom + 1e-12)
    rho2 = float(acc[2]) / (denom + 1e-12)
    r1_pos = rho1 if rho1 > 0.0 else 0.0
    r2_pos = rho2 if rho2 > 0.0 else 0.0
    bartlett = max(1.0, min(4.0, 1.0 + 2.0 * ((2.0 / 3.0) * r1_pos + (1.0 / 3.0) * r2_pos)))
    # Physical soft-tissue + IMU SVF4 floor: sigma_min = 0.70 * sqrt(0.50) ~= 0.495 m/s^2
    return max(0.50, min(12.0, ms_b * dof_ratio * bartlett))


def _compute_episode_dof_scale(ep: np.ndarray, n_ep: int, weights: np.ndarray, m_l: int) -> float:
    if m_l <= 1 or n_ep < 2:
        return 1.0
    ep_w = np.bincount(ep[:m_l], weights=weights[:m_l], minlength=n_ep).astype(np.float64, copy=False)
    sum_w = float(np.sum(ep_w))
    if sum_w <= 1e-12:
        return 1.0
    sum_w2 = float(np.dot(ep_w, ep_w))
    g_eff = (sum_w * sum_w) / max(sum_w2, 1e-18)
    if g_eff < 1.5:
        return 1.0
    df_eff = max(1.0, g_eff - 1.0)
    dof_scale = g_eff / df_eff
    t_quant_sq = 1.0 + 1.5 / df_eff + 0.87 / (df_eff * df_eff)
    return max(1.0, min(8.0, dof_scale * t_quant_sq))


def compute_block_dispersion_and_autocorr(
    ctx: MapContext, r0: np.ndarray, include_r2_episode_dof: bool = True
) -> np.ndarray:
    """Split 7-block residual dispersion + lag-2 Bartlett Newey-West inflation (UCS:10040-10151)."""
    lay = ctx.problem.layout
    r_layout = ctx.r_layout
    dof_ratio = float(lay.n_data) / float(max(1, lay.n_data - lay.p_dim))
    inflate = np.ones(7, dtype=np.float64)

    if r_layout.r1_len > 0:
        acc = np.zeros(4, dtype=np.float64)
        _acc_series_disp(r0, r_layout.r1_start, lay.m_h, 3, acc)
        inflate[0] = _finalize_block_inflate(acc, r_layout.r1_len, dof_ratio)

    if r_layout.r236_len > 0:
        m_l = lay.m_l
        m_diff = max(0, m_l - 1)
        acc_r2l = np.zeros(4, dtype=np.float64)
        acc_r2r = np.zeros(4, dtype=np.float64)
        acc_r6 = np.zeros(4, dtype=np.float64)
        acc_r3 = np.zeros(4, dtype=np.float64)
        len_r2l = len_r2r = len_r6 = len_r3 = 0
        ptr = r_layout.r236_start
        for side_i, (has_leg, has_foot, acc_r2) in enumerate(
            ((ctx.has_leg_l, ctx.has_foot_l, acc_r2l), (ctx.has_leg_r, ctx.has_foot_r, acc_r2r))
        ):
            if not has_leg:
                continue
            _acc_series_disp(r0, ptr, m_l, 2, acc_r2)
            ptr += m_l * 2
            _acc_series_disp(r0, ptr, m_diff, 2, acc_r2)
            ptr += m_diff * 2
            if side_i == 0:
                len_r2l += m_l * 2 + m_diff * 2
            else:
                len_r2r += m_l * 2 + m_diff * 2
            n_r6_ch = 6 if has_foot else 3
            for _ in range(n_r6_ch):
                _acc_series_disp(r0, ptr, m_l, 1, acc_r6)
                ptr += m_l
            len_r6 += m_l * n_r6_ch
        if ctx.has_leg_l or ctx.has_leg_r:
            _acc_series_disp(r0, ptr, m_l, 1, acc_r3)
            len_r3 += m_l
        if len_r2l > 0:
            base_l = _finalize_block_inflate(acc_r2l, len_r2l, dof_ratio)
            ep_scale_l = (
                _compute_episode_dof_scale(ctx.ep_r2_l, ctx.n_ep_r2_l, ctx.coresets.lower_w * ctx.coresets.lower_sp_l, m_l)
                if include_r2_episode_dof
                else 1.0
            )
            inflate[1] = max(1.0, min(12.0, base_l * ep_scale_l))
        if len_r2r > 0:
            base_r = _finalize_block_inflate(acc_r2r, len_r2r, dof_ratio)
            ep_scale_r = (
                _compute_episode_dof_scale(ctx.ep_r2_r, ctx.n_ep_r2_r, ctx.coresets.lower_w * ctx.coresets.lower_sp_r, m_l)
                if include_r2_episode_dof
                else 1.0
            )
            inflate[2] = max(1.0, min(12.0, base_r * ep_scale_r))
        if len_r6 > 0:
            inflate[3] = _finalize_block_inflate(acc_r6, len_r6, dof_ratio)
        if len_r3 > 0:
            inflate[4] = _finalize_block_inflate(acc_r3, len_r3, dof_ratio)

    if r_layout.r4_len > 0:
        acc = np.zeros(4, dtype=np.float64)
        ptr = r_layout.r4_start
        for ad in ctx.active_arms:
            ma = int(ad.m)
            for _ in range(3):
                _acc_series_disp(r0, ptr, ma, 1, acc)
                ptr += ma
        inflate[5] = _finalize_block_inflate(acc, r_layout.r4_len, dof_ratio)

    if r_layout.r5_len > 0:
        acc = np.zeros(4, dtype=np.float64)
        m_s = lay.m_s
        ptr = r_layout.r5_start
        for _ in range(len(ctx.layout.svf_edges)):
            _acc_series_disp(r0, ptr, m_s, 3, acc)
            ptr += m_s * 3
        if ctx.has_hip_width_r5 and ptr < r_layout.r5_start + r_layout.r5_len:
            v = float(r0[ptr])
            if abs(v) > 1e-9:
                acc[3] += 1.0
            acc[0] += v * v
        inflate[6] = _finalize_block_inflate(acc, r_layout.r5_len, dof_ratio)
    return inflate


def compute_svf_edge_curvature_and_inflate(
    ctx: MapContext,
    r0: np.ndarray,
    x_eval: np.ndarray,
    w_irls_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized R5 cross-energy curvature ratio kappa_e and per-edge dispersion (UCS:10168-10286)."""
    lay = ctx.problem.layout
    dat = ctx.problem.data
    n_edges = lay.n_svf_edges
    m_s = lay.m_s
    out_kappa = np.ones(n_edges, dtype=np.float64)
    out_inflate = np.ones(n_edges, dtype=np.float64)
    if n_edges == 0 or m_s <= 0 or lay.r5_len <= 0:
        return out_kappa, out_inflate

    r_right = _compute_slot_r_right_np(ctx.layout, x_eval)
    ry_cos = np.empty((lay.k, m_s), dtype=np.float64)
    ry_sin = np.empty((lay.k, m_s), dtype=np.float64)
    for i in range(lay.k):
        ang = float(x_eval[lay.phi_start + i]) - _eval_drift_np(ctx.layout, i, dat.b_s, x_eval)
        ry_cos[i] = np.cos(ang)
        ry_sin[i] = np.sin(ang)

    b = x_eval if lay.solve_bones else ctx.problem.priors.bones_fixed_vec
    v_neck_local = np.array((0.0, -float(b[1]), float(b[0])), dtype=np.float64)
    a_hmd_neck = dat.a_hmd_svf + dat.k_hmd_svf @ v_neck_local
    dof_ratio = float(lay.n_data) / float(max(1, lay.n_data - lay.p_dim))

    u_ptr = lay.u_edges_start
    r_ptr = lay.r5_start
    sw_s = dat.sw_s
    for e in range(n_edges):
        p_k = int(lay.svf_edge_p[e])
        c_k = int(lay.svf_edge_c[e])
        ip = -1 if p_k == SLOT_HMD else int(lay.slot_pos[p_k])
        up_t = None
        if p_k != SLOT_HMD:
            up_t = r_right[ip] @ x_eval[u_ptr : u_ptr + 3]
            u_ptr += 3
        ic = int(lay.slot_pos[c_k])
        uc_t = r_right[ic] @ x_eval[u_ptr : u_ptr + 3]
        u_ptr += 3

        acc = np.zeros(4, dtype=np.float64)
        _acc_series_disp(r0, r_ptr, m_s, 3, acc)
        out_inflate[e] = _finalize_block_inflate(acc, m_s * 3, dof_ratio)

        if (not dat.has_a_svf[c_k]) or (not dat.has_kt_svf[c_k]) or (
            p_k != SLOT_HMD and ((not dat.has_a_svf[p_k]) or (not dat.has_kt_svf[p_k]))
        ):
            out_kappa[e] = 0.0
            r_ptr += m_s * 3
            continue

        w_edge = w_irls_eval[r_ptr : r_ptr + m_s * 3].reshape(m_s, 3)
        wx2 = (sw_s * w_edge[:, 0]) ** 2
        wz2 = (sw_s * w_edge[:, 2]) ** 2

        kc = dat.kt_svf[c_k]
        cr0 = dat.a_svf[c_k, :, 0] + kc[:, 0, 0] * uc_t[0] + kc[:, 0, 1] * uc_t[1] + kc[:, 0, 2] * uc_t[2]
        cr2 = dat.a_svf[c_k, :, 2] + kc[:, 2, 0] * uc_t[0] + kc[:, 2, 1] * uc_t[1] + kc[:, 2, 2] * uc_t[2]
        cc, cs = ry_cos[ic], ry_sin[ic]
        ajc0 = cc * cr0 + cs * cr2
        ajc2 = -cs * cr0 + cc * cr2

        if p_k == SLOT_HMD:
            ajp0 = a_hmd_neck[:, 0]
            ajp2 = a_hmd_neck[:, 2]
        else:
            assert up_t is not None
            kp = dat.kt_svf[p_k]
            pr0 = dat.a_svf[p_k, :, 0] + kp[:, 0, 0] * up_t[0] + kp[:, 0, 1] * up_t[1] + kp[:, 0, 2] * up_t[2]
            pr2 = dat.a_svf[p_k, :, 2] + kp[:, 2, 0] * up_t[0] + kp[:, 2, 1] * up_t[1] + kp[:, 2, 2] * up_t[2]
            pc, ps = ry_cos[ip], ry_sin[ip]
            ajp0 = pc * pr0 + ps * pr2
            ajp2 = -ps * pr0 + pc * pr2

        cross_e = float(np.sum(wx2 * (ajp0 * ajc0) + wz2 * (ajp2 * ajc2)))
        self_p = float(np.sum(wx2 * (ajp0 * ajp0) + wz2 * (ajp2 * ajp2)))
        self_c = float(np.sum(wx2 * (ajc0 * ajc0) + wz2 * (ajc2 * ajc2)))
        self_mean = 0.5 * (self_p + self_c)
        out_kappa[e] = min(1.0, max(0.0, cross_e) / self_mean) if self_mean > 1e-9 else 0.0
        r_ptr += m_s * 3
    return out_kappa, out_inflate


def _accumulate_cluster_scores(
    ctx: MapContext,
    jac: np.ndarray,
    r0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate decoupled body and arm block-cluster score vectors via sequential bincount."""
    lay = ctx.problem.layout
    layout = ctx.layout
    r_layout = ctx.r_layout
    lids_all = r_layout.cluster_local_id[r_layout.cluster_ids]
    n_clust_b, n_clust_a = r_layout.n_clust_b, r_layout.n_clust_a
    p_b, p_a = layout.p_b, layout.p_a
    g_cluster_b = np.zeros((n_clust_b, p_b), dtype=np.float64)
    g_cluster_a = np.zeros((n_clust_a, p_a), dtype=np.float64)
    m_s = lay.m_s
    n_edges = lay.n_svf_edges
    r5_st = int(lay.block_starts[3])
    r5_en = r5_st + int(lay.block_lens[3])

    for bi in range(p_b):
        j = int(layout.body_idx[bi])
        mask_j = int(lay.param_mask[j])
        acc = np.zeros(n_clust_b, dtype=np.float64)
        for b_i in range(2):
            if (mask_j & int(lay.block_bits[b_i])) != 0 and int(lay.block_lens[b_i]) > 0:
                st = int(lay.block_starts[b_i])
                en = st + int(lay.block_lens[b_i])
                acc += np.bincount(lids_all[st:en], weights=jac[j, st:en] * r0[st:en], minlength=n_clust_b)
        if (mask_j & BIT_R5) != 0 and int(lay.block_lens[3]) > 0:
            if n_edges > 0 and m_s > 0:
                for e in range(n_edges):
                    if bool(lay.svf_edge_is_arm[e]):
                        continue
                    e_st = r5_st + e * m_s * 3
                    e_en = e_st + m_s * 3
                    acc += np.bincount(lids_all[e_st:e_en], weights=jac[j, e_st:e_en] * r0[e_st:e_en], minlength=n_clust_b)
            if lay.has_hip_width_r5:
                hw_idx = r5_st + n_edges * m_s * 3
                if hw_idx < r5_en:
                    acc[int(lids_all[hw_idx])] += float(jac[j, hw_idx] * r0[hw_idx])
        g_cluster_b[:, bi] = acc

    for ai in range(p_a):
        j = int(layout.arm_idx[ai])
        mask_j = int(lay.param_mask[j])
        acc = np.zeros(n_clust_a, dtype=np.float64)
        if (mask_j & BIT_R4) != 0 and int(lay.block_lens[2]) > 0:
            st = int(lay.block_starts[2])
            en = st + int(lay.block_lens[2])
            acc += np.bincount(lids_all[st:en], weights=jac[j, st:en] * r0[st:en], minlength=n_clust_a)
        if (mask_j & BIT_R5) != 0 and int(lay.block_lens[3]) > 0 and n_edges > 0 and m_s > 0:
            for e in range(n_edges):
                if not bool(lay.svf_edge_is_arm[e]):
                    continue
                e_st = r5_st + e * m_s * 3
                e_en = e_st + m_s * 3
                acc += np.bincount(lids_all[e_st:e_en], weights=jac[j, e_st:e_en] * r0[e_st:e_en], minlength=n_clust_a)
        g_cluster_a[:, ai] = acc
    return g_cluster_b, g_cluster_a


def _build_cluster_meat_scales(
    n_clust: int,
    dim: int,
    n_families: int,
    g_cluster: np.ndarray,
    family_id: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray]:
    if n_clust == 0 or dim == 0:
        return 0, np.zeros(n_clust, dtype=np.int32), np.ones(n_clust, dtype=np.float64)
    norm2 = np.sum(g_cluster * g_cluster, axis=1)
    active_mask = norm2 > 1e-18
    active_ids = np.flatnonzero(active_mask).astype(np.int32)
    active_cnt = int(active_ids.size)
    active_idx = np.zeros(n_clust, dtype=np.int32)
    active_idx[:active_cnt] = active_ids
    fam_active = np.bincount(family_id[active_ids], minlength=n_families).astype(np.int32, copy=False)
    scales = np.ones(n_clust, dtype=np.float64)
    if active_cnt > 0:
        g_f = fam_active[family_id[active_ids]]
        scales[active_ids] = np.where(g_f > 1, g_f.astype(np.float64) / np.maximum(g_f - 1, 1), 1.0)
    return active_cnt, active_idx, scales


def compute_laplace_covariance(
    ctx: MapContext,
    x_eval: np.ndarray,
    w_irls_eval: np.ndarray,
    factor_eye_cond: bool = True,
) -> LaplaceState:
    """Stage 4: Block-clustered Huber-White sandwich + split 7-block dispersion Laplace (UCS:10673-10843)."""
    prob = ctx.problem
    lay = prob.layout
    layout = ctx.layout
    r_layout = ctx.r_layout

    x_buf = np.ascontiguousarray(x_eval, dtype=np.float64).copy()
    w_buf = np.ascontiguousarray(w_irls_eval, dtype=np.float64)
    r0 = np.zeros(lay.n_tot, dtype=np.float64)
    residuals(prob, ctx.fw, x_buf, w_buf, True, BIT_ALL, STAGE_ALL, r0)

    block_inflate = compute_block_dispersion_and_autocorr(ctx, r0, include_r2_episode_dof=True)
    block_inflate_ll = compute_block_dispersion_and_autocorr(ctx, r0, include_r2_episode_dof=False)
    svf_edge_kappa, svf_edge_inflate = compute_svf_edge_curvature_and_inflate(ctx, r0, x_buf, w_buf)

    jac = np.zeros((lay.p_dim, lay.n_tot), dtype=np.float64)
    central_diff_jacobian(prob, ctx.fw, x_buf, w_buf, jac)

    (
        h_data_bb,
        h_data_disp_bb,
        h_prior_bb,
        h_data_aa,
        h_data_disp_aa,
        h_prior_aa,
        h_tot_ab,
        h_prior_ab,
    ) = central_diff_hessians(
        prob, jac, block_inflate, svf_edge_kappa, svf_edge_inflate, layout.body_idx, layout.arm_idx
    )
    if (
        r_layout.r236_len > 0
        and (abs(block_inflate[1] - block_inflate_ll[1]) > 1e-12 or abs(block_inflate[2] - block_inflate_ll[2]) > 1e-12)
    ):
        h_data_disp_ll_bb = h_data_disp_bb.copy()
        m_l_r2 = lay.m_l
        m_diff_r2 = max(0, m_l_r2 - 1)
        r2_len_side = m_l_r2 * 2 + m_diff_r2 * 2
        ptr_r2 = r_layout.r236_start
        for side_i, (has_leg, has_foot) in enumerate(((ctx.has_leg_l, ctx.has_foot_l), (ctx.has_leg_r, ctx.has_foot_r))):
            if not has_leg:
                continue
            delta_inf = float(block_inflate[1 + side_i] - block_inflate_ll[1 + side_i])
            if abs(delta_inf) > 1e-12 and r2_len_side > 0:
                jb_side = jac[layout.body_idx, ptr_r2 : ptr_r2 + r2_len_side]
                h_data_disp_ll_bb -= delta_inf * (jb_side @ jb_side.T).ravel()
            ptr_r2 += r2_len_side + m_l_r2 * (6 if has_foot else 3)
    else:
        h_data_disp_ll_bb = h_data_disp_bb

    g_cluster_b, g_cluster_a = _accumulate_cluster_scores(ctx, jac, r0)
    active_clusters_b, active_cluster_idx_b, cluster_scale_b = _build_cluster_meat_scales(
        r_layout.n_clust_b, layout.p_b, r_layout.n_families, g_cluster_b, r_layout.body_cluster_family_id
    )
    active_clusters_a, active_cluster_idx_a, cluster_scale_a = _build_cluster_meat_scales(
        r_layout.n_clust_a, layout.p_a, r_layout.n_families, g_cluster_a, r_layout.arm_cluster_family_id
    )

    p_dim, p_b, p_a = lay.p_dim, layout.p_b, layout.p_a
    g_eye = np.zeros(p_dim, dtype=np.float64)
    g_eye_b = np.zeros(p_b, dtype=np.float64)
    w_eye_cond = 1.0 / (1e-4 * 1e-4)
    if layout.solve_bones:
        eye_idx = np.array((1, 2, 4, 6, 7, 8), dtype=np.int32)
        g_eye[eye_idx] = 1.0
        g_eye_b[layout.param_to_sub_idx[eye_idx]] = 1.0
    eye_rank1 = w_eye_cond * np.outer(g_eye_b, g_eye_b).ravel() if (factor_eye_cond and layout.solve_bones) else None

    diag_b = np.arange(p_b, dtype=np.int32) * (p_b + 1)
    hw_post_b = h_data_bb + h_prior_bb
    hw_post_b[diag_b] += 1e-8
    l_post_bb, ok_l_post_bb = _factor_spd(hw_post_b, p_b)

    if factor_eye_cond:
        if layout.solve_bones and eye_rank1 is not None:
            l_post_bb_cond, ok_l_post_bb_cond = _factor_spd(hw_post_b + eye_rank1, p_b)
        else:
            l_post_bb_cond, ok_l_post_bb_cond = l_post_bb.copy(), ok_l_post_bb

        hw_prior_b = h_prior_bb.copy()
        hw_prior_b[diag_b] += 1e-8
        l_prior_bb, ok_l_prior_bb = _factor_spd(hw_prior_b, p_b)
        if layout.solve_bones and eye_rank1 is not None:
            l_prior_bb_cond, ok_l_prior_bb_cond = _factor_spd(hw_prior_b + eye_rank1, p_b)
        else:
            l_prior_bb_cond, ok_l_prior_bb_cond = l_prior_bb.copy(), ok_l_prior_bb
    else:
        l_post_bb_cond = np.zeros(p_b * p_b, dtype=np.float64)
        l_prior_bb = np.zeros(p_b * p_b, dtype=np.float64)
        l_prior_bb_cond = np.zeros(p_b * p_b, dtype=np.float64)
        ok_l_post_bb_cond = ok_l_post_bb
        ok_l_prior_bb = False
        ok_l_prior_bb_cond = False

    l_post_aa = np.zeros(p_a * p_a, dtype=np.float64)
    l_prior_aa = np.zeros(p_a * p_a, dtype=np.float64)
    ok_l_post_aa = True
    ok_l_prior_aa = True
    if p_a > 0:
        diag_a = np.arange(p_a, dtype=np.int32) * (p_a + 1)
        hw_post_a = h_data_aa + h_prior_aa
        hw_post_a[diag_a] += 1e-8
        l_post_aa, ok_l_post_aa = _factor_spd(hw_post_a, p_a)
        if factor_eye_cond:
            hw_prior_a = h_prior_aa.copy()
            hw_prior_a[diag_a] += 1e-8
            l_prior_aa, ok_l_prior_aa = _factor_spd(hw_prior_a, p_a)

    return LaplaceState(
        p_dim=p_dim,
        p_b=p_b,
        p_a=p_a,
        body_idx=layout.body_idx,
        arm_idx=layout.arm_idx,
        h_data_bb=h_data_bb,
        h_data_disp_bb=h_data_disp_bb,
        h_data_disp_ll_bb=h_data_disp_ll_bb,
        h_prior_bb=h_prior_bb,
        h_data_aa=h_data_aa,
        h_data_disp_aa=h_data_disp_aa,
        h_prior_aa=h_prior_aa,
        h_tot_ab=h_tot_ab,
        h_prior_ab=h_prior_ab,
        g_cluster_b=g_cluster_b,
        cluster_scale_b=cluster_scale_b,
        active_cluster_idx_b=active_cluster_idx_b,
        active_clusters_b=active_clusters_b,
        g_cluster_a=g_cluster_a,
        cluster_scale_a=cluster_scale_a,
        active_cluster_idx_a=active_cluster_idx_a,
        active_clusters_a=active_clusters_a,
        l_post_bb=l_post_bb,
        ok_l_post_bb=ok_l_post_bb,
        l_post_bb_cond=l_post_bb_cond,
        ok_l_post_bb_cond=ok_l_post_bb_cond,
        l_prior_bb=l_prior_bb,
        ok_l_prior_bb=ok_l_prior_bb,
        l_prior_bb_cond=l_prior_bb_cond,
        ok_l_prior_bb_cond=ok_l_prior_bb_cond,
        l_post_aa=l_post_aa,
        ok_l_post_aa=ok_l_post_aa,
        l_prior_aa=l_prior_aa,
        ok_l_prior_aa=ok_l_prior_aa,
        g_eye=g_eye,
        g_eye_b=g_eye_b,
        w_eye_cond=w_eye_cond,
        r0_weighted=r0,
    )


def eval_laplace_post_var(
    lap: LaplaceState,
    v: np.ndarray,
    l_fac_bb: np.ndarray,
    ok_fac_bb: bool,
    add_eye_cond: bool,
    floor_tie: FloorTieInState | None = None,
) -> float:
    """Block-triangular Schur posterior variance query with optional rank-1 floor downdate."""
    p_b, p_a = lap.p_b, lap.p_a
    v_b = np.ascontiguousarray(v[lap.body_idx], dtype=np.float64)
    v_a = np.ascontiguousarray(v[lap.arm_idx], dtype=np.float64) if p_a > 0 else np.empty(0, dtype=np.float64)
    any_a = bool(p_a > 0 and np.any(np.abs(v_a) > 1e-18))

    var_naive_a = meat_quad_a = var_disp_a = 0.0
    if any_a:
        z_a = np.empty(p_a, dtype=np.float64)
        ok_a = lap.ok_l_post_aa and bool(solve_from_cholesky_in_place(p_a, lap.l_post_aa, v_a, z_a))
        if ok_a:
            var_naive_a = max(0.0, float(np.dot(v_a, z_a)))
            v_b = v_b - lap.h_tot_ab.reshape(p_a, p_b).T @ z_a
            if lap.active_clusters_a > 0:
                act_a = lap.active_cluster_idx_a[: lap.active_clusters_a]
                d_a = lap.g_cluster_a[act_a] @ z_a
                meat_quad_a = float(np.sum(lap.cluster_scale_a[act_a] * (d_a * d_a)))
            pq_a = max(0.0, float(z_a @ (lap.h_prior_aa.reshape(p_a, p_a) @ z_a)))
            dq_a = max(0.0, float(z_a @ (lap.h_data_disp_aa.reshape(p_a, p_a) @ z_a)))
            meat_quad_a += pq_a
            var_disp_a = dq_a + pq_a
        else:
            var_naive_a = meat_quad_a = var_disp_a = 1e-4

    ft_active = bool(floor_tie is not None and floor_tie.active and (not add_eye_cond))
    dot_fl = float(np.dot(v_b, floor_tie.u_disp)) if (ft_active and floor_tie is not None) else 0.0

    z_b = np.empty(p_b, dtype=np.float64)
    ok_b = ok_fac_bb and bool(solve_from_cholesky_in_place(p_b, l_fac_bb, np.ascontiguousarray(v_b, dtype=np.float64), z_b))
    var_naive_b = meat_quad_b = var_disp_b = 0.0
    if ok_b:
        var_naive_b = max(0.0, float(np.dot(v_b, z_b)))
        if lap.active_clusters_b > 0:
            act_b = lap.active_cluster_idx_b[: lap.active_clusters_b]
            d_b = lap.g_cluster_b[act_b] @ z_b
            meat_quad_b = float(np.sum(lap.cluster_scale_b[act_b] * (d_b * d_b)))
        prior_quad_b = float(z_b @ (lap.h_prior_bb.reshape(p_b, p_b) @ z_b))
        disp_quad_b = float(z_b @ (lap.h_data_disp_bb.reshape(p_b, p_b) @ z_b))
        if add_eye_cond:
            gz = float(np.dot(lap.g_eye_b, z_b))
            prior_quad_b += lap.w_eye_cond * gz * gz
        pq_b = max(0.0, prior_quad_b)
        meat_quad_b += pq_b
        var_disp_b = max(0.0, disp_quad_b) + pq_b
    else:
        var_naive_b = 1e-4

    var_free = max(max(1e-12, var_naive_b + var_naive_a), meat_quad_b + meat_quad_a, var_disp_b + var_disp_a)
    if ft_active and floor_tie is not None:
        return max(1e-12, var_free - floor_tie.alpha_fl * (dot_fl * dot_fl) / floor_tie.v_disp)
    return var_free


def query_laplace_obs(
    lap: LaplaceState,
    solve_bones: bool,
    v: np.ndarray,
    cond_on_height: bool,
    floor_tie: FloorTieInState | None = None,
) -> tuple[float, float]:
    """Query posterior std sigma and observability gamma in [0, 1] for linear functional v^T x."""
    if float(np.dot(v, v)) < 1e-18:
        return 0.0, 1.0
    var_post = eval_laplace_post_var(lap, v, lap.l_post_bb, lap.ok_l_post_bb, False, floor_tie)
    if cond_on_height and solve_bones:
        var_post_for_gamma = eval_laplace_post_var(lap, v, lap.l_post_bb_cond, lap.ok_l_post_bb_cond, True, None)
    else:
        var_post_for_gamma = var_post

    p_b, p_a = lap.p_b, lap.p_a
    v_b = np.ascontiguousarray(v[lap.body_idx], dtype=np.float64)
    v_a = np.ascontiguousarray(v[lap.arm_idx], dtype=np.float64) if p_a > 0 else np.empty(0, dtype=np.float64)
    any_a = bool(p_a > 0 and np.any(np.abs(v_a) > 1e-18))

    ok0 = True
    var0_a = 0.0
    if any_a:
        z_a = np.empty(p_a, dtype=np.float64)
        ok0 = bool(lap.ok_l_prior_aa and solve_from_cholesky_in_place(p_a, lap.l_prior_aa, v_a, z_a))
        if ok0:
            var0_a = max(0.0, float(np.dot(v_a, z_a)))
            v_b = v_b - lap.h_prior_ab.reshape(p_a, p_b).T @ z_a

    l0_bb = lap.l_prior_bb_cond if cond_on_height else lap.l_prior_bb
    ok_l0_bb = lap.ok_l_prior_bb_cond if cond_on_height else lap.ok_l_prior_bb
    z_b = np.empty(p_b, dtype=np.float64)
    if ok0 and ok_l0_bb and solve_from_cholesky_in_place(p_b, l0_bb, np.ascontiguousarray(v_b, dtype=np.float64), z_b):
        var0 = max(1e-12, var0_a + max(0.0, float(np.dot(v_b, z_b))))
    else:
        var0 = max(var_post_for_gamma, 1e-4)
    capped = min(var_post_for_gamma, var0)
    gamma = max(0.0, min(1.0, 1.0 - capped / var0))
    return math.sqrt(var_post), gamma


def compute_lower_leg_obs_from_laplace(ctx: MapContext, lap: LaplaceState) -> float:
    """Upper-chain-conditioned lower-leg observability gLl from floor-free body Laplace Hessians."""
    layout = ctx.layout
    if not layout.solve_bones:
        return 1.0
    p_b = lap.p_b
    up_sub = np.array([int(layout.param_to_sub_idx[idx]) for idx in (1, 2, 4, 6)], dtype=np.int32)
    b7, b8 = int(layout.param_to_sub_idx[7]), int(layout.param_to_sub_idx[8])
    w_up_cond = 1.0 / (1e-4 * 1e-4)
    diag_b = np.arange(p_b, dtype=np.int32) * (p_b + 1)

    hw_post = lap.h_data_bb + lap.h_prior_bb
    hw_post[diag_b] += 1e-8
    hw_post[up_sub * (p_b + 1)] += w_up_cond
    l_post_up, ok_l_post_up = _factor_spd(hw_post, p_b)

    hw_prior = lap.h_prior_bb.copy()
    hw_prior[diag_b] += 1e-8
    hw_prior[up_sub * (p_b + 1)] += w_up_cond
    l_prior_up, ok_l_prior_up = _factor_spd(hw_prior, p_b)

    qv_b = np.zeros(p_b, dtype=np.float64)
    qv_b[b7] = 1.0
    qv_b[b8] = 1.0
    z_b = np.empty(p_b, dtype=np.float64)

    if ok_l_post_up and solve_from_cholesky_in_place(p_b, l_post_up, qv_b, z_b):
        var_naive = max(1e-12, float(np.dot(qv_b, z_b)))
        meat_quad = 0.0
        if lap.active_clusters_b > 0:
            act_b = lap.active_cluster_idx_b[: lap.active_clusters_b]
            d_b = lap.g_cluster_b[act_b] @ z_b
            meat_quad = float(np.sum(lap.cluster_scale_b[act_b] * (d_b * d_b)))
        prior_quad = float(z_b @ (lap.h_prior_bb.reshape(p_b, p_b) @ z_b)) + w_up_cond * float(np.sum(z_b[up_sub] ** 2))
        disp_quad = float(z_b @ (lap.h_data_disp_ll_bb.reshape(p_b, p_b) @ z_b))
        pq = max(0.0, prior_quad)
        var_ll_kin = max(var_naive, meat_quad + pq, max(0.0, disp_quad) + pq)
    else:
        q_full = np.zeros(lap.p_dim, dtype=np.float64)
        q_full[lap.body_idx] = qv_b
        var_ll_kin = eval_laplace_post_var(lap, q_full, lap.l_post_bb, lap.ok_l_post_bb, False)

    if ok_l_prior_up and solve_from_cholesky_in_place(p_b, l_prior_up, qv_b, z_b):
        var_ll_prior = max(1e-12, float(np.dot(qv_b, z_b)))
    else:
        var_ll_prior = max(var_ll_kin, 1e-4)
    return max(0.0, min(1.0, 1.0 - min(var_ll_kin, var_ll_prior) / var_ll_prior))


# ---------------------------------------------------------------------------
# Coupled Z_2 Basin Ambiguity Check (UCS:11178-11327)
# ---------------------------------------------------------------------------


def build_connected_z2_cut_masks(active_slots: np.ndarray) -> np.ndarray:
    """Single-slot and connected body-subtree Z_2 cut masks in fixed contract order (R6)."""
    active_mask = 0
    raw_cuts: list[int] = []
    for sl in active_slots:
        bit = 1 << int(sl)
        active_mask |= bit
        raw_cuts.append(bit)
    bit_hip = 1 << SLOT_HIP
    bit_wa = 1 << SLOT_WAIST
    bit_ch = 1 << SLOT_CHEST
    bit_leg_l = (1 << SLOT_L_TH) | (1 << SLOT_L_SH) | (1 << SLOT_L_FOOT)
    bit_leg_r = (1 << SLOT_R_TH) | (1 << SLOT_R_SH) | (1 << SLOT_R_FOOT)
    bit_legs = bit_leg_l | bit_leg_r
    body_mask = active_mask & (bit_ch | bit_wa | bit_hip | bit_legs)
    coupled = (
        bit_hip | bit_wa,
        bit_wa | bit_ch,
        bit_hip | bit_wa | bit_ch,
        bit_leg_l,
        bit_leg_r,
        bit_legs,
        bit_hip | bit_legs,
        bit_wa | bit_hip | bit_legs,
    )
    for cand in coupled:
        m = cand & active_mask
        if m.bit_count() >= 2 and m != body_mask and m not in raw_cuts:
            raw_cuts.append(m)
    return np.array(raw_cuts, dtype=np.int32)


def apply_subtree_z2_ambiguity_check(
    ctx: MapContext,
    x_opt: np.ndarray,
    chi2_per_dof: float,
    mount_sigma_deg: np.ndarray,
    mount_gamma: np.ndarray,
) -> None:
    """Sequential single-slot & subtree Z_2 flip check (VarA & VarB) + tilt-sign cancellation (R6)."""
    prob = ctx.problem
    lay = prob.layout
    layout = ctx.layout
    data_bit_mask = BIT_R1 | BIT_R236 | BIT_R4 | BIT_R5
    s2_eff = max(1.0, float(chi2_per_dof))

    r_trial = np.zeros(lay.n_tot, dtype=np.float64)
    residuals(prob, ctx.fw, x_opt, _EMPTY_F64, False, data_bit_mask, STAGE_ALL, r_trial)
    block_d_opt = np.array(
        [float(data_deviance(prob, r_trial, int(lay.block_bits[b_i]))) for b_i in range(4)],
        dtype=np.float64,
    )

    cut_masks = build_connected_z2_cut_masks(ctx.active_slots)
    x_work = np.empty(lay.p_dim, dtype=np.float64)
    arm_bits = (1 << SLOT_L_UA) | (1 << SLOT_R_UA)
    for cut_mask_v in cut_masks:
        cut_mask = int(cut_mask_v)
        any_conf = False
        mask_s = 0
        for i in range(layout.k):
            slot = int(ctx.active_slots[i])
            if (cut_mask & (1 << slot)) == 0:
                continue
            if float(mount_gamma[slot]) >= 0.35 and float(mount_sigma_deg[slot]) <= 20.0:
                any_conf = True
            mask_s |= int(layout.param_mask[layout.phi_start + i]) & data_bit_mask
        if (cut_mask & arm_bits) == 0:
            mask_s &= ~BIT_R4
        if (not any_conf) or mask_s == 0:
            continue

        d_opt_s = sum(float(block_d_opt[b_i]) for b_i in range(4) if (mask_s & int(lay.block_bits[b_i])) != 0)

        # Variant A: phi += pi, negate (dx, dz) and (ux, uz)
        x_work[:] = x_opt
        for i in range(layout.k):
            slot = int(ctx.active_slots[i])
            if (cut_mask & (1 << slot)) == 0:
                continue
            p_idx = layout.phi_start + i
            dx_idx = layout.dxz_start + 2 * i
            x_work[p_idx] = float(wrap_rad(float(x_opt[p_idx]) + math.pi))
            x_work[dx_idx] = -float(x_opt[dx_idx])
            x_work[dx_idx + 1] = -float(x_opt[dx_idx + 1])
        u_ptr = layout.u_edges_start
        for p_k, c_k in layout.svf_edges:
            if p_k != SLOT_HMD:
                if (cut_mask & (1 << p_k)) != 0:
                    x_work[u_ptr] = -float(x_opt[u_ptr])
                    x_work[u_ptr + 2] = -float(x_opt[u_ptr + 2])
                u_ptr += 3
            if (cut_mask & (1 << c_k)) != 0:
                x_work[u_ptr] = -float(x_opt[u_ptr])
                x_work[u_ptr + 2] = -float(x_opt[u_ptr + 2])
            u_ptr += 3
        residuals(prob, ctx.fw, x_work, _EMPTY_F64, False, mask_s, STAGE_ALL, r_trial)
        d_var_a = float(data_deviance(prob, r_trial, mask_s))

        # Variant B: restore (dx, dz), keep flipped (ux, uz)
        for i in range(layout.k):
            slot = int(ctx.active_slots[i])
            if (cut_mask & (1 << slot)) == 0:
                continue
            dx_idx = layout.dxz_start + 2 * i
            x_work[dx_idx] = float(x_opt[dx_idx])
            x_work[dx_idx + 1] = float(x_opt[dx_idx + 1])
        residuals(prob, ctx.fw, x_work, _EMPTY_F64, False, mask_s, STAGE_ALL, r_trial)
        d_var_b = float(data_deviance(prob, r_trial, mask_s))

        if (min(d_var_a, d_var_b) - d_opt_s) / s2_eff < 4.0:
            for i in range(layout.k):
                slot = int(ctx.active_slots[i])
                if (cut_mask & (1 << slot)) != 0:
                    mount_gamma[slot] = 0.0
                    mount_sigma_deg[slot] = 180.0

    for i in range(layout.k):
        slot = int(ctx.active_slots[i])
        has_hand_arm = slot in (SLOT_L_UA, SLOT_R_UA) and any(ad.slot == slot for ad in ctx.active_arms)
        if (not has_hand_arm) and bool(ctx.coresets.tilt_sign_cancelled[slot]):
            mount_gamma[slot] = 0.0
            mount_sigma_deg[slot] = 180.0


# ---------------------------------------------------------------------------
# OTPE Strap Warm-Start Export (UCS:11329-11548)
# ---------------------------------------------------------------------------


def _clamp_vec3_norm(v: np.ndarray, off: int, max_norm: float) -> None:
    nrm = math.sqrt(float(v[off]) ** 2 + float(v[off + 1]) ** 2 + float(v[off + 2]) ** 2)
    if nrm > max_norm and nrm > 1e-12:
        sc = max_norm / nrm
        v[off : off + 3] *= sc


def _clamp_strap_radial(v: np.ndarray, off: int, max_rad: float) -> None:
    rad = math.hypot(float(v[off]), float(v[off + 2]))
    if rad > max_rad and rad > 1e-12:
        sr = max_rad / rad
        v[off] *= sr
        v[off + 2] *= sr


def _project_strap_edge_warm_start(
    e_idx: int,
    raw6: np.ndarray,
    bones_out: np.ndarray,
) -> np.ndarray:
    """Project MAP-solved strap lever arms into clean anatomical bone-length and radial bounds.

    MAP already applies Bayesian shrinkage toward u_edge_prior (u_nom_priors or anat_cold),
    so no second g6 blend or 15 cm midpoint deviation clamp is applied here.
    """
    l_hp_b = max(0.02, float(bones_out[BONE_HIP]))
    l_wa_b = max(0.05, float(bones_out[BONE_WAIST]))
    l_ch_b = max(0.10, float(bones_out[BONE_UPPER_CHEST] + bones_out[BONE_CHEST]))
    l_th_b = max(0.10, float(bones_out[BONE_UPPER_LEG]))
    l_sn_b = max(0.10, float(bones_out[BONE_LOWER_LEG]))
    l_ua_b = max(0.10, float(bones_out[BONE_UPPER_ARM]))
    arr6 = np.asarray(raw6, dtype=np.float64).copy()

    is_chest_edge = (e_idx == 1) or (e_idx == EDGE_HIP_CHEST_DIRECT)
    max_rad_p = 0.14 if is_chest_edge else (0.295 if e_idx in (2, 3, 6, 7) else 0.13)
    max_rad_c = 0.22 if is_chest_edge else (0.11 if e_idx in (4, 5) else 0.13)

    _clamp_strap_radial(arr6, 0, max_rad_p)
    _clamp_strap_radial(arr6, 3, max_rad_c)

    if e_idx == 0:
        arr6[1] = max(-0.02, min(l_hp_b, float(arr6[1])))
        arr6[4] = max(-0.95 * l_wa_b, min(0.02, float(arr6[4])))
    elif e_idx == 1:
        arr6[1] = max(-0.02, min(0.95 * l_wa_b, float(arr6[1])))
        arr6[4] = max(-0.95 * l_ch_b, min(-0.10 * l_ch_b, float(arr6[4])))
    elif e_idx == EDGE_HIP_CHEST_DIRECT:
        l_hp_wa = max(0.05, l_hp_b + l_wa_b)
        l_wa_ch = max(0.10, l_wa_b + l_ch_b)
        arr6[1] = max(-0.02, min(min(0.42, 0.95 * l_hp_wa), float(arr6[1])))
        arr6[4] = max(-min(0.42, 0.95 * l_wa_ch), min(-0.10 * l_ch_b, float(arr6[4])))
    elif e_idx in (2, 3):
        arr6[1] = max(-0.18, min(0.10, float(arr6[1])))
        arr6[4] = max(0.10 * l_th_b, min(0.95 * l_th_b, float(arr6[4])))
    elif e_idx in (4, 5):
        arr6[1] = max(-0.95 * l_th_b, min(-0.10 * l_th_b, float(arr6[1])))
        arr6[4] = max(0.10 * l_sn_b, min(0.95 * l_sn_b, float(arr6[4])))
    elif e_idx in (6, 7):
        arr6[1] = max(-0.05, min(0.95 * l_ch_b, float(arr6[1])))
        arr6[4] = max(0.10 * l_ua_b, min(0.95 * l_ua_b, float(arr6[4])))

    _clamp_vec3_norm(arr6, 0, 0.44)
    _clamp_vec3_norm(arr6, 3, 0.44)

    if is_chest_edge:
        if arr6[4] >= -1e-3:
            arr6[4] = -max(1e-2, 0.10 * l_ch_b)
    elif e_idx in (2, 3):
        if arr6[4] <= 1e-3:
            arr6[4] = max(1e-2, 0.10 * l_th_b)
    elif e_idx in (4, 5):
        if arr6[1] >= -1e-3:
            arr6[1] = -max(1e-2, 0.10 * l_th_b)
        if arr6[4] <= 1e-3:
            arr6[4] = max(1e-2, 0.10 * l_sn_b)
    elif e_idx in (6, 7):
        if arr6[4] <= 1e-3:
            arr6[4] = max(1e-2, 0.10 * l_ua_b)
    return arr6


def build_strap_warm_start(
    ctx: MapContext,
    x_opt: np.ndarray,
    bones_out: np.ndarray,
    lap: LaplaceState,
    strap_gamma: np.ndarray,
    min_comp_gamma: np.ndarray | None = None,
) -> dict[str, np.ndarray] | None:
    """Project solved R5 strap lever arms to OTPE ALL_EDGES map and populate per-edge strap_gamma."""
    layout = ctx.layout
    if (not ctx.config.compute_strap_warm_start) or (not layout.svf_edges):
        return None

    out_map: dict[str, np.ndarray] = {}
    q_slot = np.zeros(layout.n_params, dtype=np.float64)
    g_comp = np.zeros(6, dtype=np.float64)
    u_ptr = layout.u_edges_start
    for p_k, c_k in layout.svf_edges:
        if p_k == SLOT_HMD:
            u_ptr += 3
            continue
        up = x_opt[u_ptr : u_ptr + 3].copy()
        uc = x_opt[u_ptr + 3 : u_ptr + 6].copy()
        for c in range(6):
            q_slot.fill(0.0)
            q_slot[u_ptr + c] = 1.0
            _, g_val = query_laplace_obs(lap, layout.solve_bones, q_slot, False)
            g_comp[c] = max(0.0, min(1.0, g_val))
        edge_gam = float(np.sum(g_comp)) / 6.0
        min_gam = float(np.min(g_comp))
        u_ptr += 6

        if not (ctx.slot_is_imu[p_k] and ctx.slot_has_accel[p_k] and ctx.slot_is_imu[c_k] and ctx.slot_has_accel[c_k]):
            continue
        if ((ctx.quarantined_mask & (1 << p_k)) != 0) or ((ctx.quarantined_mask & (1 << c_k)) != 0):
            continue
        spec = _SVF_EDGE_TO_OTPE.get((p_k, c_k))
        if spec is None:
            continue
        e_idx, swap_pc = spec
        raw6 = np.concatenate((uc, up)) if swap_pc else np.concatenate((up, uc))
        strap_gamma[e_idx] = edge_gam
        if min_comp_gamma is not None:
            min_comp_gamma[e_idx] = min_gam
        out_map[ALL_EDGES[e_idx].name] = _project_strap_edge_warm_start(e_idx, raw6, bones_out)
    return out_map if out_map else None


_RAO_LAMBDA_PRIOR_DIAG = np.array(
    (
        1.0 / (0.07**2),
        1.0 / (0.20**2),
        1.0 / (0.09**2),
        1.0 / (0.07**2),
        1.0 / (0.20**2),
        1.0 / (0.09**2),
    ),
    dtype=np.float64,
)
_RAO_LAMBDA_PRIOR_6 = np.diag(_RAO_LAMBDA_PRIOR_DIAG)
_RAO_LAMBDA_PRIOR_DIAG.setflags(write=False)
_RAO_LAMBDA_PRIOR_6.setflags(write=False)


def build_empty_strap_fit_report(
    strap_gamma: np.ndarray | None = None,
    min_comp_gamma: np.ndarray | None = None,
) -> StrapPriorFitReport:
    """Build an all-COLD_UNOBSERVED StrapPriorFitReport."""
    sg = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    if strap_gamma is not None:
        n_c = min(TOTAL_EDGE_SLOTS, strap_gamma.size)
        sg[:n_c] = np.asarray(strap_gamma, dtype=np.float64).ravel()[:n_c]
    mcg = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    if min_comp_gamma is not None:
        n_c = min(TOTAL_EDGE_SLOTS, min_comp_gamma.size)
        mcg[:n_c] = np.asarray(min_comp_gamma, dtype=np.float64).ravel()[:n_c]
    return StrapPriorFitReport(
        status_code=np.full(TOTAL_EDGE_SLOTS, int(StrapFitCode.COLD_UNOBSERVED), dtype=np.int32),
        strap_gamma=sg,
        min_comp_gamma=mcg,
        d_eff=np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64),
        rel_rms_prior=np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64),
        rel_rms_map=np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64),
        du_max_m=np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64),
        t2_score=np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64),
        t2_crit=np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64),
        verified_mask=0,
        shifted_mask=0,
        u_resolved={},
    )


def _unpack_prior_r_right_old_mat3(prior_r_right_old: np.ndarray, k: int) -> np.ndarray:
    """Convert prior_r_right_old[k] from wxyz quat (4,), flat mat3 (9,), or (3,3) to (3,3)."""
    if prior_r_right_old.ndim == 3 and prior_r_right_old.shape[1:] == (3, 3):
        return np.asarray(prior_r_right_old[k], dtype=np.float64).copy()
    row = np.asarray(prior_r_right_old[k], dtype=np.float64).ravel()
    if row.size == 9:
        return row.reshape(3, 3).copy()
    if row.size == 4:
        w, x, y, z = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        n2 = w * w + x * x + y * y + z * z
        if (not math.isfinite(n2)) or n2 < 1e-12:
            return np.eye(3, dtype=np.float64)
        inv = 1.0 / math.sqrt(n2)
        m9 = np.empty(9, dtype=np.float64)
        qto_mat3_s(w * inv, x * inv, y * inv, z * inv, m9, 0)
        return m9.reshape(3, 3)
    return np.eye(3, dtype=np.float64)


def evaluate_strap_prior_fit_report(
    ctx: MapContext,
    stage3: Stage3Result,
    lap: LaplaceState,
    bones_out: np.ndarray,
    strap_gamma: np.ndarray,
    min_comp_gamma: np.ndarray,
    strap_warm_start: dict[str, np.ndarray] | None,
    r_sensor_to_bone: np.ndarray,
    raw_slot_for_canonical: np.ndarray,
    *,
    mount_confident: np.ndarray | None = None,
    prior_u_in_bnew: np.ndarray | dict[str, np.ndarray] | None = None,
    prior_valid_mask: int = 0,
    prior_r_right_old: np.ndarray | None = None,
    prior_has_mnt: np.ndarray | None = None,
) -> StrapPriorFitReport:
    """Evaluate dispersion-calibrated Rao-score saved-strap fit verification across edges 0..8."""
    lay = ctx.problem.layout
    dat = ctx.problem.data
    layout = ctx.layout
    x_opt = stage3.x_opt
    w_irls = stage3.w_irls_opt
    r0 = lap.r0_weighted
    m_s = int(lay.m_s)

    status_code = np.full(TOTAL_EDGE_SLOTS, int(StrapFitCode.COLD_UNOBSERVED), dtype=np.int32)
    sg_out = np.asarray(strap_gamma, dtype=np.float64).copy()
    mcg_out = np.asarray(min_comp_gamma, dtype=np.float64).copy()
    d_eff_arr = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    rel_rms_prior_arr = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    rel_rms_map_arr = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    du_max_arr = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    t2_score_arr = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    t2_crit_arr = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    verified_mask = 0
    shifted_mask = 0
    u_resolved: dict[str, np.ndarray] = {}

    # Normalize prior_u_in_bnew into a (9, 6) array if provided
    prior_arr: np.ndarray | None = None
    eff_prior_mask = int(prior_valid_mask)
    if isinstance(prior_u_in_bnew, dict):
        prior_arr = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
        dict_mask = 0
        for ed in ALL_EDGES:
            v = prior_u_in_bnew.get(ed.name)
            if v is not None:
                arr_v = np.asarray(v, dtype=np.float64).ravel()
                if arr_v.size == 6 and bool(np.all(np.isfinite(arr_v))) and float(np.dot(arr_v, arr_v)) > 1e-8:
                    prior_arr[ed.index] = arr_v
                    dict_mask |= 1 << ed.index
        if eff_prior_mask == 0:
            eff_prior_mask = dict_mask
        else:
            eff_prior_mask &= dict_mask
    elif prior_u_in_bnew is not None:
        arr_in = np.asarray(prior_u_in_bnew, dtype=np.float64)
        if arr_in.ndim == 2 and arr_in.shape[1] == 6 and arr_in.shape[0] >= 1:
            prior_arr = np.zeros((TOTAL_EDGE_SLOTS, 6), dtype=np.float64)
            nc_e = min(TOTAL_EDGE_SLOTS, arr_in.shape[0])
            prior_arr[:nc_e] = arr_in[:nc_e]

    # Build per-slot transport dM_k = R_right_new^T @ R_right_old when prior_has_mnt is provided.
    # Unconfident trackers stay on R_right_old during applyOutcomeToSkeleton, so keep dM_k = I, dm_deg = 0.0.
    mnt_conf_arr: np.ndarray | None = (
        None if mount_confident is None else np.asarray(mount_confident, dtype=np.bool_).ravel()
    )
    dm_slot = np.broadcast_to(np.eye(3, dtype=np.float64), (9, 3, 3)).copy()
    dm_deg = np.zeros(9, dtype=np.float64)
    use_transport = (prior_has_mnt is not None) and (prior_r_right_old is not None)
    if use_transport:
        has_mnt_arr = np.asarray(prior_has_mnt, dtype=np.bool_).ravel()
        r_old_arr = np.asarray(prior_r_right_old, dtype=np.float64)
        for k in range(min(9, has_mnt_arr.size, r_old_arr.shape[0])):
            if mnt_conf_arr is not None and k < mnt_conf_arr.size and (not bool(mnt_conf_arr[k])):
                continue
            if bool(has_mnt_arr[k]):
                r_old_k = _unpack_prior_r_right_old_mat3(r_old_arr, k)
                r_new_k = np.asarray(r_sensor_to_bone[k], dtype=np.float64).reshape(3, 3)
                dm_k = r_new_k.T @ r_old_k
                tr_val = max(-1.0, min(1.0, 0.5 * (float(np.trace(dm_k)) - 1.0)))
                dm_slot[k] = dm_k
                dm_deg[k] = math.acos(tr_val) * RAD_TO_DEG

    # Precompute cold anatomical priors for 1-step unbiased refit on CONVERGED_SOLVE with stale prior
    u_anat_all = build_anat_cold_priors(
        upper_chest_len=float(bones_out[BONE_UPPER_CHEST]),
        chest_len=float(bones_out[BONE_CHEST]),
        waist_len=float(bones_out[BONE_WAIST]),
        hip_len=float(bones_out[BONE_HIP]),
        upper_leg_len=float(bones_out[BONE_UPPER_LEG]),
        lower_leg_len=float(bones_out[BONE_LOWER_LEG]),
        upper_arm_len=float(bones_out[BONE_UPPER_ARM]),
        hips_width=float(bones_out[BONE_HIPS_WIDTH]),
        shoulders_width=float(bones_out[BONE_SHOULDERS_WIDTH]),
    )

    # Precompute Stage-3 R_right and per-frame yaw cosines for exact data-only R5 normal equations
    r_right = _compute_slot_r_right_np(layout, x_opt)
    ry_cos = np.empty((lay.k, m_s), dtype=np.float64)
    ry_sin = np.empty((lay.k, m_s), dtype=np.float64)
    if m_s > 0:
        for i in range(lay.k):
            ang = float(x_opt[lay.phi_start + i]) - _eval_drift_np(layout, i, dat.b_s, x_opt)
            ry_cos[i] = np.cos(ang)
            ry_sin[i] = np.sin(ang)

    dof_ratio = float(lay.n_data) / float(max(1, lay.n_data - lay.p_dim))
    perm_swap = np.array((3, 4, 5, 0, 1, 2), dtype=np.int32)
    sw_s = dat.sw_s

    edge_data: dict[int, tuple[np.ndarray, np.ndarray, float, float, np.ndarray]] = {}
    u_ptr = int(lay.u_edges_start)
    r_ptr = int(lay.r5_start)
    for e_svf in range(lay.n_svf_edges):
        p_k = int(lay.svf_edge_p[e_svf])
        c_k = int(lay.svf_edge_c[e_svf])
        if p_k == SLOT_HMD:
            u_ptr += 3
            r_ptr += m_s * 3
            continue

        u_opt_raw = x_opt[u_ptr : u_ptr + 6].copy()
        spec_otpe = _SVF_EDGE_TO_OTPE.get((p_k, c_k))
        if spec_otpe is None:
            u_ptr += 6
            r_ptr += m_s * 3
            continue

        e_idx, swap_pc = spec_otpe
        ip = int(lay.slot_pos[p_k])
        ic = int(lay.slot_pos[c_k])

        has_data = bool(
            m_s > 0
            and lay.r5_len > 0
            and dat.has_a_svf[p_k]
            and dat.has_kt_svf[p_k]
            and dat.has_a_svf[c_k]
            and dat.has_kt_svf[c_k]
            and ctx.slot_is_imu[p_k]
            and ctx.slot_has_accel[p_k]
            and ctx.slot_is_imu[c_k]
            and ctx.slot_has_accel[c_k]
            and ((ctx.quarantined_mask & (1 << p_k)) == 0)
            and ((ctx.quarantined_mask & (1 << c_k)) == 0)
        )

        if has_data:
            w_edge = w_irls[r_ptr : r_ptr + m_s * 3].reshape(m_s, 3)
            w_tot = sw_s[:, None] * w_edge
            acc_disp = np.zeros(4, dtype=np.float64)
            _acc_series_disp(r0, r_ptr, m_s, 3, acc_disp)
            svf_w_est = (sw_s * 0.70) ** 2
            sum_w_eff = float(np.sum(svf_w_est[:, None] * (w_edge * w_edge)))
            infl_rao = _finalize_edge_rao_dispersion(acc_disp, m_s * 3, dof_ratio, sum_w_eff=sum_w_eff)

            ry_p = np.zeros((m_s, 3, 3), dtype=np.float64)
            ry_p[:, 0, 0] = ry_cos[ip]
            ry_p[:, 0, 2] = ry_sin[ip]
            ry_p[:, 1, 1] = 1.0
            ry_p[:, 2, 0] = -ry_sin[ip]
            ry_p[:, 2, 2] = ry_cos[ip]

            ry_c = np.zeros((m_s, 3, 3), dtype=np.float64)
            ry_c[:, 0, 0] = ry_cos[ic]
            ry_c[:, 0, 2] = ry_sin[ic]
            ry_c[:, 1, 1] = 1.0
            ry_c[:, 2, 0] = -ry_sin[ic]
            ry_c[:, 2, 2] = ry_cos[ic]

            a_p_mat = np.einsum("mij,mjk,kl->mil", ry_p, dat.kt_svf[p_k], r_right[ip])
            a_c_mat = np.einsum("mij,mjk,kl->mil", ry_c, dat.kt_svf[c_k], r_right[ic])
            a_full = np.concatenate((a_p_mat, -a_c_mat), axis=2)

            ap_rot = np.einsum("mij,mj->mi", ry_p, dat.a_svf[p_k])
            ac_rot = np.einsum("mij,mj->mi", ry_c, dat.a_svf[c_k])
            y_full = ac_rot - ap_rot

            aw_2d = (a_full * w_tot[:, :, None]).reshape(m_s * 3, 6)
            yw_1d = (y_full * w_tot).reshape(m_s * 3)

            g_raw = aw_2d.T @ aw_2d
            b_raw = aw_2d.T @ yw_1d
            y2_val = float(np.dot(yw_1d, yw_1d))

            if swap_pc:
                g_mat = g_raw[np.ix_(perm_swap, perm_swap)]
                b_vec = b_raw[perm_swap]
                u_opt_otpe = u_opt_raw[perm_swap].copy()
            else:
                g_mat = g_raw
                b_vec = b_raw
                u_opt_otpe = u_opt_raw.copy()
            g_mat = 0.5 * (g_mat + g_mat.T)
            edge_data[e_idx] = (g_mat, b_vec, y2_val, infl_rao, u_opt_otpe)

        u_ptr += 6
        r_ptr += m_s * 3

    for ed in ALL_EDGES:
        e_idx = ed.index
        ps = int(EDGE_PARENT[e_idx])
        cs = int(EDGE_CHILD[e_idx])
        edge_name = ed.name

        # Determine whether a valid saved prior exists for this canonical edge
        has_valid_prior = bool(prior_arr is not None and ((eff_prior_mask & (1 << e_idx)) != 0))
        if has_valid_prior:
            if (ctx.quarantined_mask & ((1 << ps) | (1 << cs))) != 0:
                has_valid_prior = False
            elif (
                ps < raw_slot_for_canonical.size
                and cs < raw_slot_for_canonical.size
                and (int(raw_slot_for_canonical[ps]) != ps or int(raw_slot_for_canonical[cs]) != cs)
            ):
                has_valid_prior = False

        u_prior_e: np.ndarray | None = None
        if has_valid_prior and prior_arr is not None:
            if use_transport and max(float(dm_deg[ps]), float(dm_deg[cs])) > MOUNT_ROT_INVALIDATE_DEG:
                has_valid_prior = False
            else:
                up_raw = prior_arr[e_idx]
                if use_transport:
                    u_tr = np.empty(6, dtype=np.float64)
                    u_tr[:3] = dm_slot[ps] @ up_raw[:3]
                    u_tr[3:6] = dm_slot[cs] @ up_raw[3:6]
                    u_prior_e = u_tr
                else:
                    u_prior_e = up_raw.copy()
                if not (
                    bool(np.all(np.isfinite(u_prior_e)))
                    and float(np.dot(u_prior_e, u_prior_e)) > 1e-8
                    and _valid_geom(
                        e_idx,
                        float(u_prior_e[0]),
                        float(u_prior_e[1]),
                        float(u_prior_e[2]),
                        float(u_prior_e[3]),
                        float(u_prior_e[4]),
                        float(u_prior_e[5]),
                    )
                ):
                    has_valid_prior = False
                    u_prior_e = None

        rec = edge_data.get(e_idx)
        if rec is None:
            if has_valid_prior and u_prior_e is not None:
                status_code[e_idx] = int(StrapFitCode.REUSED_UNVERIFIED)
                u_resolved[edge_name] = u_prior_e
            continue

        g_mat, b_vec, y2_e, infl_rao, u_opt_otpe = rec
        h_eff = g_mat / infl_rao
        a_sys = h_eff + _RAO_LAMBDA_PRIOR_6
        try:
            m_mat = np.linalg.solve(a_sys, h_eff)
            d_eff_e = max(0.0, float(np.trace(m_mat)))
        except np.linalg.LinAlgError:
            d_eff_e = 0.0
        d_eff_arr[e_idx] = d_eff_e

        rss_map = max(0.0, float(u_opt_otpe @ (g_mat @ u_opt_otpe) - 2.0 * np.dot(b_vec, u_opt_otpe) + y2_e))
        rel_rms_map_e = math.sqrt(rss_map / max(1e-12, y2_e)) if y2_e > 1e-12 else 0.0
        rel_rms_map_arr[e_idx] = rel_rms_map_e

        t2_crit_e = d_eff_e + 3.5 * math.sqrt(2.0 * max(d_eff_e, 1e-6))
        t2_crit_arr[e_idx] = t2_crit_e

        fit_ok = True
        if has_valid_prior and u_prior_e is not None:
            grad_raw = b_vec - g_mat @ u_prior_e
            g_eff_e = grad_raw / infl_rao
            try:
                du_rao_e = np.linalg.solve(a_sys, g_eff_e)
            except np.linalg.LinAlgError:
                du_rao_e = np.zeros(6, dtype=np.float64)
            try:
                du_map_e = np.linalg.solve(g_mat + _RAO_LAMBDA_PRIOR_6, grad_raw)
            except np.linalg.LinAlgError:
                du_map_e = np.zeros(6, dtype=np.float64)
            du_max_e = max(float(np.linalg.norm(du_map_e[:3])), float(np.linalg.norm(du_map_e[3:6])))
            t2_score_e = max(0.0, float(np.dot(g_eff_e, du_rao_e)))
            rss_prior = max(0.0, float(u_prior_e @ (g_mat @ u_prior_e) - 2.0 * np.dot(b_vec, u_prior_e) + y2_e))
            rel_rms_prior_e = math.sqrt(rss_prior / max(1e-12, y2_e)) if y2_e > 1e-12 else 0.0

            du_max_arr[e_idx] = du_max_e
            t2_score_arr[e_idx] = t2_score_e
            rel_rms_prior_arr[e_idx] = rel_rms_prior_e
            stat_fail = bool(t2_score_e > t2_crit_e)
            phys_fail = bool(
                (du_max_e > 0.055)
                or (rel_rms_prior_e > max(0.65, rel_rms_map_e + 0.12))
            )
            fit_ok = bool(not (stat_fail and phys_fail))

        y2_ok = y2_e >= 3.0
        all_axes_verified = bool(mcg_out[e_idx] >= 0.50 and d_eff_e >= 3.0 and y2_ok)
        partial_axes_testable = bool(d_eff_e >= 1.5 and y2_ok)

        u_map_proj = strap_warm_start.get(edge_name) if strap_warm_start is not None else None
        if u_map_proj is None:
            u_map_proj = _project_strap_edge_warm_start(e_idx, u_opt_otpe, bones_out)
        valid_u_map = bool(
            u_map_proj is not None
            and u_map_proj.size == 6
            and bool(np.all(np.isfinite(u_map_proj)))
            and _valid_geom(
                e_idx,
                float(u_map_proj[0]),
                float(u_map_proj[1]),
                float(u_map_proj[2]),
                float(u_map_proj[3]),
                float(u_map_proj[4]),
                float(u_map_proj[5]),
            )
        )

        mount_ok = True
        if mnt_conf_arr is not None:
            if ps < mnt_conf_arr.size and (not bool(mnt_conf_arr[ps])):
                mount_ok = False
            if cs < mnt_conf_arr.size and (not bool(mnt_conf_arr[cs])):
                mount_ok = False

        # 5-way mutually exclusive classification
        if (
            mount_ok
            and sg_out[e_idx] >= STRAP_GAMMA_OVERWRITE_THRESH
            and mcg_out[e_idx] >= 0.35
            and y2_ok
            and valid_u_map
        ):
            status_code[e_idx] = int(StrapFitCode.CONVERGED_SOLVE)
            verified_mask |= 1 << e_idx
            need_cold_refit = bool(
                (has_valid_prior and (not fit_ok))
                or (
                    (not has_valid_prior)
                    and bool(ctx.config.using_learned_u)
                    and (ctx.config.u_nom_priors is not None)
                )
            )
            need_transport_refit = bool(
                has_valid_prior
                and fit_ok
                and use_transport
                and (u_prior_e is not None)
                and max(float(dm_deg[ps]), float(dm_deg[cs])) > 1.0
            )
            if need_cold_refit or need_transport_refit:
                u_ref_prior = u_anat_all[e_idx] if need_cold_refit else u_prior_e
                a_refit = np.ascontiguousarray(g_mat + _RAO_LAMBDA_PRIOR_6, dtype=np.float64).ravel()
                r_refit = np.ascontiguousarray(b_vec + _RAO_LAMBDA_PRIOR_DIAG * u_ref_prior, dtype=np.float64)
                u_clean = np.empty(6, dtype=np.float64)
                l_work = np.empty(36, dtype=np.float64)
                if solve_spd_cholesky(6, a_refit, r_refit, u_clean, l_work, 1e-12) and bool(np.all(np.isfinite(u_clean))):
                    u_resolved[edge_name] = _project_strap_edge_warm_start(e_idx, u_clean, bones_out)
                else:
                    u_resolved[edge_name] = u_map_proj.copy()
            else:
                u_resolved[edge_name] = u_map_proj.copy()
        elif mount_ok and has_valid_prior and u_prior_e is not None and all_axes_verified and fit_ok:
            status_code[e_idx] = int(StrapFitCode.VERIFIED_PRIOR)
            verified_mask |= 1 << e_idx
            u_resolved[edge_name] = u_prior_e.copy()
        elif mount_ok and has_valid_prior and u_prior_e is not None and partial_axes_testable and (not fit_ok):
            status_code[e_idx] = int(StrapFitCode.PRIOR_MISMATCH_SHIFTED)
            shifted_mask |= 1 << e_idx
        elif has_valid_prior and u_prior_e is not None and ((not mount_ok) or ((not all_axes_verified) and ((not partial_axes_testable) or fit_ok))):
            status_code[e_idx] = int(StrapFitCode.REUSED_UNVERIFIED)
            u_resolved[edge_name] = u_prior_e.copy()
        else:
            status_code[e_idx] = int(StrapFitCode.COLD_UNOBSERVED)

    return StrapPriorFitReport(
        status_code=status_code,
        strap_gamma=sg_out,
        min_comp_gamma=mcg_out,
        d_eff=d_eff_arr,
        rel_rms_prior=rel_rms_prior_arr,
        rel_rms_map=rel_rms_map_arr,
        du_max_m=du_max_arr,
        t2_score=t2_score_arr,
        t2_crit=t2_crit_arr,
        verified_mask=int(verified_mask),
        shifted_mask=int(shifted_mask),
        u_resolved=u_resolved,
    )


# ---------------------------------------------------------------------------
# Exogenous Floor Tie-In, Output Assembly, & Public Entrypoints
# ---------------------------------------------------------------------------


def compute_floor_tie_in_state(
    ctx: MapContext,
    lap: LaplaceState,
    z_floor_raw: float,
) -> FloorTieInState:
    """Exogenous 1-step dispersion-corrected Kalman floor tie-in gated by Tukey Biweight z_c=2.5."""
    h_stand_m = float(ctx.stand.y_stand_hmd) - ctx.y_floor_hint
    if (
        ctx.config.fixed_bone_lengths
        or (not ctx.layout.solve_bones)
        or (not (0.80 <= h_stand_m <= 2.30))
        or z_floor_raw >= 2.5
        or (not lap.ok_l_post_bb)
    ):
        return FloorTieInState(0.0, np.empty(0, dtype=np.float64), 0.0, False)
    u_z = z_floor_raw / 2.5
    om = 1.0 - u_z * u_z
    alpha_fl = om * om
    if alpha_fl <= 1e-6:
        return FloorTieInState(0.0, np.empty(0, dtype=np.float64), 0.0, False)
    p_b = lap.p_b
    sub_fl = int(ctx.layout.param_to_sub_idx[ctx.layout.idx_floor])
    if not (0 <= sub_fl < p_b):
        return FloorTieInState(0.0, np.empty(0, dtype=np.float64), 0.0, False)
    e_fl = np.zeros(p_b, dtype=np.float64)
    e_fl[sub_fl] = 1.0
    u_naive = np.zeros(p_b, dtype=np.float64)
    if not solve_from_cholesky_in_place(p_b, lap.l_post_bb, e_fl, u_naive):
        return FloorTieInState(0.0, np.empty(0, dtype=np.float64), 0.0, False)
    m_b = (lap.h_data_disp_bb + lap.h_prior_bb).reshape(p_b, p_b) @ u_naive
    u_disp = np.zeros(p_b, dtype=np.float64)
    if not solve_from_cholesky_in_place(p_b, lap.l_post_bb, np.ascontiguousarray(m_b, dtype=np.float64), u_disp):
        return FloorTieInState(0.0, np.empty(0, dtype=np.float64), 0.0, False)
    v_disp = float(u_disp[sub_fl])
    if (not math.isfinite(v_disp)) or v_disp <= 1e-12:
        return FloorTieInState(0.0, np.empty(0, dtype=np.float64), 0.0, False)
    return FloorTieInState(alpha_fl, u_disp, v_disp, True)


def populate_solved_bones(
    ctx: MapContext,
    x_opt: np.ndarray,
    g_ll: float,
    lap: LaplaceState,
    floor_tie: FloorTieInState,
    bones_out: np.ndarray,
    bones_sigma: np.ndarray,
    bones_gamma: np.ndarray,
) -> None:
    """Populate 13 SlimeVR bone lengths, sigmas, and gammas."""
    init_b = ctx.config.initial_bone_lengths_m
    if ctx.config.fixed_bone_lengths:
        n_copy = min(NUM_BONES, init_b.size)
        bones_out[:n_copy] = init_b[:n_copy]
        bones_out[n_copy:] = 0.0
        bones_sigma[:] = 0.0
        bones_gamma[:] = 1.0
        return

    l_head, l_neck, l_sp, d_spl, l_hip, w_hip, l_th, l_ti, h_ank, w_sh, d_sh, l_ua, l_la = (
        float(x_opt[j]) for j in range(13)
    )
    l_ch_tot = 0.6154 * l_sp + d_spl
    init_uch = float(init_b[BONE_UPPER_CHEST]) if init_b.size > BONE_UPPER_CHEST else 0.0
    init_ch = float(init_b[BONE_CHEST]) if init_b.size > BONE_CHEST else 0.0
    init_ch_sum = init_uch + init_ch
    uch_ratio = max(0.15, min(0.85, init_uch / init_ch_sum)) if (math.isfinite(init_uch) and math.isfinite(init_ch) and init_ch_sum > 1e-4) else 0.5
    ch_ratio = 1.0 - uch_ratio

    bones_out[BONE_HEAD] = l_head
    bones_out[BONE_NECK] = l_neck
    bones_out[BONE_UPPER_CHEST] = uch_ratio * l_ch_tot
    bones_out[BONE_CHEST] = ch_ratio * l_ch_tot
    bones_out[BONE_WAIST] = 0.3846 * l_sp - d_spl
    bones_out[BONE_HIP] = l_hip
    bones_out[BONE_UPPER_LEG] = l_th
    bones_out[BONE_LOWER_LEG] = l_ti + h_ank
    bones_out[BONE_HIPS_WIDTH] = w_hip
    bones_out[BONE_SHOULDERS_WIDTH] = w_sh
    bones_out[BONE_SHOULDERS_DISTANCE] = d_sh
    bones_out[BONE_UPPER_ARM] = l_ua
    bones_out[BONE_LOWER_ARM] = l_la

    qv = np.zeros(ctx.layout.n_params, dtype=np.float64)
    for bone_idx, p_idx in (
        (BONE_HEAD, 0),
        (BONE_NECK, 1),
        (BONE_HIP, 4),
        (BONE_UPPER_LEG, 6),
        (BONE_HIPS_WIDTH, 5),
        (BONE_SHOULDERS_WIDTH, 9),
        (BONE_SHOULDERS_DISTANCE, 10),
        (BONE_UPPER_ARM, 11),
        (BONE_LOWER_ARM, 12),
    ):
        qv.fill(0.0)
        qv[p_idx] = 1.0
        bones_sigma[bone_idx], bones_gamma[bone_idx] = query_laplace_obs(
            lap, True, qv, True, floor_tie if p_idx <= 8 else None
        )

    for bone_idx, c2, c3 in (
        (BONE_UPPER_CHEST, uch_ratio * 0.6154, uch_ratio),
        (BONE_CHEST, ch_ratio * 0.6154, ch_ratio),
        (BONE_WAIST, 0.3846, -1.0),
    ):
        qv.fill(0.0)
        qv[2] = c2
        qv[3] = c3
        bones_sigma[bone_idx], bones_gamma[bone_idx] = query_laplace_obs(lap, True, qv, True, floor_tie)

    qv.fill(0.0)
    qv[7] = 1.0
    qv[8] = 1.0
    bones_sigma[BONE_LOWER_LEG], _ = query_laplace_obs(lap, True, qv, True, floor_tie)
    bones_gamma[BONE_LOWER_LEG] = g_ll


def apply_convex_stand_height_fallback(
    ctx: MapContext,
    eye_height_m: float,
    eye_gam: float,
    y_floor_raw_sig: float,
    bones_out: np.ndarray,
    bones_gamma: np.ndarray,
) -> float:
    """Convex exogenous standing-height fallback strictly for unobservable captures."""
    if ctx.config.fixed_bone_lengths:
        return eye_height_m
    u_gam = max(0.0, min(1.0, (0.35 - eye_gam) / 0.25))
    u_sig = max(0.0, min(1.0, (y_floor_raw_sig - 0.09) / 0.08))
    u_leg = max(0.0, min(1.0, (0.30 - max(float(bones_gamma[BONE_UPPER_LEG]), float(bones_gamma[BONE_LOWER_LEG]))) / 0.20))
    s_gam = u_gam * u_gam * (3.0 - 2.0 * u_gam)
    s_sig = u_sig * u_sig * (3.0 - 2.0 * u_sig)
    s_leg = u_leg * u_leg * (3.0 - 2.0 * u_leg)
    w_unobs = s_sig * max(s_gam, s_leg)
    h_stand_m = float(ctx.stand.y_stand_hmd) - ctx.y_floor_hint
    if w_unobs <= 1e-4 or not (1.00 <= h_stand_m <= 2.25):
        return eye_height_m
    h_target = eye_height_m + w_unobs * (h_stand_m - eye_height_m)
    scale_h = max(0.75, min(1.35, h_target / max(eye_height_m, 0.80)))
    scale_idx = [
        BONE_NECK,
        BONE_UPPER_CHEST,
        BONE_CHEST,
        BONE_WAIST,
        BONE_HIP,
        BONE_UPPER_LEG,
        BONE_LOWER_LEG,
        BONE_HIPS_WIDTH,
        BONE_SHOULDERS_DISTANCE,
        BONE_UPPER_ARM,
        BONE_LOWER_ARM,
    ]
    if not math.isfinite(ctx.calibrated_w_sh_m):
        scale_idx.append(BONE_SHOULDERS_WIDTH)
    bones_out[scale_idx] *= scale_h
    return float(
        bones_out[BONE_NECK]
        + bones_out[BONE_UPPER_CHEST]
        + bones_out[BONE_CHEST]
        + bones_out[BONE_WAIST]
        + bones_out[BONE_HIP]
        + bones_out[BONE_UPPER_LEG]
        + bones_out[BONE_LOWER_LEG]
    )


def compute_foot_slide_cm(
    res: np.ndarray,
    r_layout: ResidualLayout,
    m_l: int,
    has_leg_l: bool,
    has_leg_r: bool,
    has_foot_l: bool,
    has_foot_r: bool,
    r2_fac: tuple[TridiagVarPro, TridiagVarPro],
) -> float:
    """Precision-weighted planted foot-slide RMS in centimeters."""
    if r_layout.r236_len == 0 or m_l == 0:
        return 0.0
    ptr = r_layout.r236_start
    sum_sq_m2 = 0.0
    sum_w = 0.0
    for side_i, (has_leg, has_foot) in enumerate(((has_leg_l, has_foot_l), (has_leg_r, has_foot_r))):
        if not has_leg:
            continue
        r2_xy = res[ptr : ptr + 2 * m_l].reshape(m_l, 2)
        sl = r2_fac[side_i].sqrt_lam[:m_l]
        mask = sl > 1e-3
        if np.any(mask):
            sum_sq_m2 += float(np.sum(r2_xy[mask, 0] ** 2 + r2_xy[mask, 1] ** 2))
            sum_w += float(np.sum(sl[mask] ** 2))
        ptr += 2 * m_l + max(0, m_l - 1) * 2 + m_l * 3 + (m_l * 3 if has_foot else 0)
    return (math.sqrt(sum_sq_m2 / sum_w) * 100.0) if sum_w > 1e-9 else 0.0


def compute_arm_rms_cm(
    res: np.ndarray,
    r_layout: ResidualLayout,
    arms: list[ArmCoresetData],
    sqrt_w_arms: list[np.ndarray],
    inv_sig_arm_dist: np.ndarray,
) -> float:
    """Physical forearm distance RMS in centimeters using inv_sig_arm_dist (Card-6 Part B)."""
    if not arms or r_layout.r4_len == 0:
        return 0.0
    ptr = r_layout.r4_start
    sum_sq = 0.0
    cnt = 0
    for a_idx, ad in enumerate(arms):
        ma = int(ad.m)
        scale = sqrt_w_arms[a_idx] * float(inv_sig_arm_dist[a_idx])
        mask = scale > 1e-4
        if np.any(mask):
            d = res[ptr : ptr + ma][mask] / scale[mask]
            sum_sq += float(np.sum(d * d))
            cnt += int(np.count_nonzero(mask))
        ptr += 3 * ma
    return (math.sqrt(sum_sq / float(cnt)) * 100.0) if cnt > 0 else 0.0


def assemble_map_solve_output(
    ctx: MapContext,
    stage3: Stage3Result,
    g_ll: float,
    lap: LaplaceState,
    min_comp_gamma_out: np.ndarray | None = None,
) -> MapSolveOutput:
    """Assemble floor tie-in, bones, mounts, Z_2 ambiguity check, and OTPE warm start."""
    prob = ctx.problem
    lay = prob.layout
    pri = prob.priors
    layout = ctx.layout
    x_opt = stage3.x_opt

    r0_w = lap.r0_weighted
    sum_data_sq = float(np.dot(r0_w[: lay.n_data], r0_w[: lay.n_data])) if lay.n_data > 0 else 0.0
    chi2_per_dof = sum_data_sq / float(max(1, lay.n_data - lay.p_dim))

    r_unw = np.zeros(lay.n_tot, dtype=np.float64)
    residuals(prob, ctx.fw, x_opt, _EMPTY_F64, False, BIT_ALL, STAGE_ALL, r_unw)
    foot_slide_new_cm = compute_foot_slide_cm(
        r_unw, ctx.r_layout, lay.m_l, ctx.has_leg_l, ctx.has_leg_r, ctx.has_foot_l, ctx.has_foot_r, (prob.data.foot_l, prob.data.foot_r)
    )
    arm_rms_cm = compute_arm_rms_cm(r_unw, ctx.r_layout, ctx.active_arms, ctx.sqrt_w_arms, prob.data.inv_sig_arm_dist)
    arm_bent_elbow_ok = compute_arm_bent_elbow_ok(ctx, x_opt)

    q_fl = np.zeros(lay.p_dim, dtype=np.float64)
    q_fl[layout.idx_floor] = 1.0
    y_floor_raw_sig, _ = query_laplace_obs(lap, layout.solve_bones, q_fl, False)
    r_fl = stage3.raw_floor_offset_m
    z_floor = abs(r_fl) / max(y_floor_raw_sig, 1e-4)

    # Call module global compute_floor_tie_in_state (golden hook R14)
    floor_tie = compute_floor_tie_in_state(ctx, lap, z_floor)
    if floor_tie.active:
        x_post = x_opt.copy()
        scale = floor_tie.alpha_fl * r_fl / floor_tie.v_disp
        for j in range(9):
            sub_j = int(layout.param_to_sub_idx[j])
            if 0 <= sub_j < lap.p_b:
                val = float(x_opt[j]) - scale * float(floor_tie.u_disp[sub_j])
                x_post[j] = max(float(pri.lb[j]), min(float(pri.ub[j]), val))
        x_post[layout.idx_floor] = float(x_opt[layout.idx_floor]) - floor_tie.alpha_fl * r_fl
    else:
        x_post = x_opt

    bones_out = np.zeros(NUM_BONES, dtype=np.float64)
    bones_sigma = np.zeros(NUM_BONES, dtype=np.float64)
    bones_gamma = np.zeros(NUM_BONES, dtype=np.float64)
    populate_solved_bones(ctx, x_post, g_ll, lap, floor_tie, bones_out, bones_sigma, bones_gamma)

    eye_height_raw_m = float(
        bones_out[BONE_NECK]
        + bones_out[BONE_UPPER_CHEST]
        + bones_out[BONE_CHEST]
        + bones_out[BONE_WAIST]
        + bones_out[BONE_HIP]
        + bones_out[BONE_UPPER_LEG]
        + bones_out[BONE_LOWER_LEG]
    )
    if not ctx.config.fixed_bone_lengths:
        eye_sig, eye_gam = query_laplace_obs(lap, True, lap.g_eye, False, floor_tie)
    else:
        eye_sig, eye_gam = 0.0, 1.0

    y_floor_sig = query_laplace_obs(lap, layout.solve_bones, q_fl, False, floor_tie)[0] if floor_tie.active else y_floor_raw_sig
    y_floor_hat = float(x_post[layout.idx_floor])
    eye_height_m = apply_convex_stand_height_fallback(
        ctx=ctx,
        eye_height_m=eye_height_raw_m,
        eye_gam=eye_gam,
        y_floor_raw_sig=y_floor_raw_sig,
        bones_out=bones_out,
        bones_gamma=bones_gamma,
    )

    phi_world = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    stance_dy = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    slouch_xz = np.zeros(MAX_BODY_SLOTS * 2, dtype=np.float64)
    end_drift = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    mount_sigma_deg = np.full(MAX_BODY_SLOTS, 180.0, dtype=np.float64)
    mount_gamma = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    q_slot = np.zeros(lay.p_dim, dtype=np.float64)
    var_ref_mount = (35.0 * DEG_TO_RAD) ** 2
    full_drift_c = np.zeros(layout.n_knots, dtype=np.float64)

    for i in range(layout.k):
        slot = int(ctx.active_slots[i])
        phi_world[slot] = float(wrap_rad(float(x_opt[layout.phi_start + i])))
        stance_dy[slot] = float(wrap_rad(float(x_opt[layout.dy_start + i])))
        slouch_xz[slot * 2 + 0] = float(x_opt[layout.dxz_start + 2 * i])
        slouch_xz[slot * 2 + 1] = float(x_opt[layout.dxz_start + 2 * i + 1])
        dsi = int(layout.drift_slot_index[i])
        if dsi >= 0 and layout.enable_drift and layout.n_free_knots > 0:
            full_drift_c.fill(0.0)
            base = layout.drift_start + dsi * layout.n_free_knots
            full_drift_c[pri.free_cols] = x_opt[base : base + layout.n_free_knots]
            ed_val = float(full_drift_c[layout.n_knots - 1])
            if not math.isfinite(ed_val):
                ed_val = 0.0
            elif not bool(np.any(pri.drift_is_break)):
                dt_end = abs(float(layout.knot_t[layout.n_knots - 1]) - float(layout.knot_t[layout.fixed_knot_idx]))
                use_tight_arm_bound = bool(pri.fixed_bone_lengths) and (slot in (SLOT_L_UA, SLOT_R_UA))
                lim_end = max_physical_drift_rad(dt_end, use_tight_arm_bound)
                ed_val = max(-lim_end, min(lim_end, ed_val))
            end_drift[slot] = ed_val
        q_slot.fill(0.0)
        q_slot[layout.phi_start + i] = 1.0
        q_slot[layout.idx_psi0] = -1.0
        q_slot[layout.dy_start + i] = -1.0
        sig_phi, _ = query_laplace_obs(lap, layout.solve_bones, q_slot, False)
        var_phi = sig_phi * sig_phi
        mount_sigma_deg[slot] = sig_phi * RAD_TO_DEG
        mount_gamma[slot] = max(0.0, min(1.0, 1.0 - min(var_phi, var_ref_mount) / var_ref_mount))

    apply_subtree_z2_ambiguity_check(ctx, x_opt, chi2_per_dof, mount_sigma_deg, mount_gamma)

    strap_gamma = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    strap_warm_start = build_strap_warm_start(ctx, x_opt, bones_out, lap, strap_gamma, min_comp_gamma=min_comp_gamma_out)

    return MapSolveOutput(
        bones13=bones_out,
        bones_sigma13=bones_sigma,
        bones_gamma13=bones_gamma,
        eye_height_m=eye_height_m,
        eye_height_sigma_m=eye_sig,
        eye_height_gamma=eye_gam,
        y_floor_m=y_floor_hat,
        raw_floor_offset_m=stage3.raw_floor_offset_m,
        y_floor_sigma_m=y_floor_sig,
        y_floor_raw_sigma_m=y_floor_raw_sig,
        z_floor=z_floor,
        floor_branch=stage3.floor_branch,
        w6t=float(x_opt[layout.idx_w6t]),
        psi_body0=float(wrap_rad(float(x_opt[layout.idx_psi0]))),
        phi_world=phi_world,
        stance_dy=stance_dy,
        slouch_xz=slouch_xz,
        end_drift=end_drift,
        mount_sigma_deg=mount_sigma_deg,
        mount_gamma=mount_gamma,
        strap_warm_start=strap_warm_start,
        strap_gamma=strap_gamma,
        foot_slide_old_cm=stage3.foot_slide_old_cm,
        foot_slide_new_cm=foot_slide_new_cm,
        arm_rms_cm=arm_rms_cm,
        arm_bent_elbow_ok=arm_bent_elbow_ok,
        chi2_per_dof=chi2_per_dof,
        lm_iterations=ctx.total_lm_iters,
    )


def _solve_unified_map_internal(
    active_slots: np.ndarray,
    slot_is_imu: np.ndarray,
    slot_has_accel: np.ndarray,
    quarantined: np.ndarray,
    quarantined_mask: int,
    dur_sec: float,
    t_start_sec: float,
    t_end_sec: float,
    splice_break_times: np.ndarray,
    stand: Stage1AnchorResult,
    coresets: Stage2CoresetResult,
    s1_init: Stage1AzimuthResult,
    config: SolveConfig,
    torso_yaw_travel_deg: float = 0.0,
) -> tuple[MapContext, Stage3Result, LaplaceState, MapSolveOutput, np.ndarray]:
    """Execute Stage 3A/3B MAP solve + Stage 4 Laplace + Z_2 check + floor tie-in, returning internals."""
    ctx = build_map_problem(
        active_slots=active_slots,
        slot_is_imu=slot_is_imu,
        slot_has_accel=slot_has_accel,
        quarantined=quarantined,
        quarantined_mask=quarantined_mask,
        dur_sec=dur_sec,
        t_start_sec=t_start_sec,
        t_end_sec=t_end_sec,
        splice_break_times=splice_break_times,
        stand=stand,
        coresets=coresets,
        s1_init=s1_init,
        config=config,
        torso_yaw_travel_deg=torso_yaw_travel_deg,
    )
    stage3 = run_stage3_floor_free(ctx)
    update_frozen_weights(ctx.problem, ctx.fw, stage3.x_opt, True, False)
    lap = compute_laplace_covariance(ctx, stage3.x_opt, stage3.w_irls_opt, factor_eye_cond=True)
    g_ll = compute_lower_leg_obs_from_laplace(ctx, lap)
    min_comp_gamma = np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64)
    map_out = assemble_map_solve_output(ctx, stage3, g_ll, lap, min_comp_gamma_out=min_comp_gamma)
    return ctx, stage3, lap, map_out, min_comp_gamma


def solve_unified_map(
    active_slots: np.ndarray,
    slot_is_imu: np.ndarray,
    slot_has_accel: np.ndarray,
    quarantined: np.ndarray,
    quarantined_mask: int,
    dur_sec: float,
    t_start_sec: float,
    t_end_sec: float,
    splice_break_times: np.ndarray,
    stand: Stage1AnchorResult,
    coresets: Stage2CoresetResult,
    s1_init: Stage1AzimuthResult,
    config: SolveConfig,
    torso_yaw_travel_deg: float = 0.0,
) -> MapSolveOutput:
    """Execute Stage 3A/3B MAP solve + Stage 4 Laplace + Z_2 check + floor tie-in."""
    _, _, _, map_out, _ = _solve_unified_map_internal(
        active_slots=active_slots,
        slot_is_imu=slot_is_imu,
        slot_has_accel=slot_has_accel,
        quarantined=quarantined,
        quarantined_mask=quarantined_mask,
        dur_sec=dur_sec,
        t_start_sec=t_start_sec,
        t_end_sec=t_end_sec,
        splice_break_times=splice_break_times,
        stand=stand,
        coresets=coresets,
        s1_init=s1_init,
        config=config,
        torso_yaw_travel_deg=torso_yaw_travel_deg,
    )
    return map_out


def _run_stages_3_to_4_core_with_strap_fit(
    k_slots: int,
    cfg: SolveConfig,
    active_slots: np.ndarray,
    slot_is_imu: np.ndarray,
    slot_has_accel: np.ndarray,
    raw_idx_for_slot: np.ndarray,
    dur_sec: float,
    t_start_sec: float,
    t_end_sec: float,
    splice_break_times: np.ndarray,
    post_fault_mask: int,
    pol: Stage0PolarityResult,
    anchor: Stage1AnchorResult,
    role: Stage1RoleResult,
    s2: Stage2CoresetResult,
    s1c: Stage1AzimuthResult,
    *,
    compute_fit_report: bool = True,
    prior_u_in_bnew: np.ndarray | dict[str, np.ndarray] | None = None,
    prior_valid_mask: int = 0,
    prior_r_right_old: np.ndarray | None = None,
    prior_has_mnt: np.ndarray | None = None,
    torso_yaw_travel_deg: float = 0.0,
) -> tuple[SolveResult, StrapPriorFitReport]:
    """Shared Stage 3-4 solver + SolveResult + StrapPriorFitReport assembly (UCS:12147-12280)."""
    post_quarantined_mask = 0
    post_evaluated_mask = 0
    pol_eval = int(getattr(pol, "evaluated_mask", 0))
    for sl_v in active_slots:
        sl = int(sl_v)
        if sl < pol.quarantined_for_solver.size and bool(pol.quarantined_for_solver[sl]):
            post_quarantined_mask |= 1 << sl
        if (pol_eval & (1 << sl)) != 0:
            post_evaluated_mask |= 1 << sl

    ctx, stage3, lap, map_out, min_comp_gamma = _solve_unified_map_internal(
        active_slots=active_slots,
        slot_is_imu=slot_is_imu,
        slot_has_accel=slot_has_accel,
        quarantined=pol.quarantined_for_solver,
        quarantined_mask=post_quarantined_mask,
        dur_sec=dur_sec,
        t_start_sec=t_start_sec,
        t_end_sec=t_end_sec,
        splice_break_times=splice_break_times,
        stand=anchor,
        coresets=s2,
        s1_init=s1c,
        config=cfg,
        torso_yaw_travel_deg=torso_yaw_travel_deg,
    )

    connected = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    r_sensor_to_bone = np.zeros((MAX_BODY_SLOTS, 9), dtype=np.float64)
    r_sensor_to_bone[:, 0] = 1.0
    r_sensor_to_bone[:, 4] = 1.0
    r_sensor_to_bone[:, 8] = 1.0
    q_raw_stand_eff = np.zeros((MAX_BODY_SLOTS, 4), dtype=np.float64)
    q_raw_stand_eff[:, 0] = 1.0
    alpha_rad = np.zeros(MAX_BODY_SLOTS, dtype=np.float64)
    mount_confident = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    r_stand_eff9 = np.empty(9, dtype=np.float64)
    r_sb_tmp = np.empty(9, dtype=np.float64)

    for sl_v in active_slots:
        k = int(sl_v)
        connected[k] = True
        alpha_rad[k] = float(
            compute_stand_canonical_mount(
                np.ascontiguousarray(anchor.r_raw0[k], dtype=np.float64),
                map_out.psi_body0,
                float(map_out.phi_world[k]),
                float(map_out.stance_dy[k]),
                float(map_out.slouch_xz[k * 2 + 0]),
                float(map_out.slouch_xz[k * 2 + 1]),
                r_sb_tmp,
                r_stand_eff9,
            )
        )
        r_sensor_to_bone[k] = r_sb_tmp
        qw, qx, qy, qz = mat3_to_quat_wxyz(r_stand_eff9, 0)
        q_raw_stand_eff[k] = (qw, qx, qy, qz)
        gamma_k = float(map_out.mount_gamma[k])
        sigma_deg_k = float(map_out.mount_sigma_deg[k])
        mount_confident[k] = bool(
            connected[k]
            and math.isfinite(gamma_k)
            and math.isfinite(sigma_deg_k)
            and gamma_k >= 0.35
            and 0.0 <= sigma_deg_k <= 20.0
        )

    arm_gamma_min = min(float(map_out.bones_gamma13[BONE_UPPER_ARM]), float(map_out.bones_gamma13[BONE_LOWER_ARM]))
    arms_solved = bool(
        len(s2.arms) > 0
        and (True if cfg.fixed_bone_lengths else arm_gamma_min >= 0.25)
        and map_out.arm_rms_cm <= 5.0
        and map_out.arm_bent_elbow_ok
    )
    z_floor_raw = abs(map_out.raw_floor_offset_m) / max(map_out.y_floor_raw_sigma_m, 1e-4)
    floor_mismatch = bool(abs(map_out.raw_floor_offset_m) >= 0.05 and z_floor_raw >= 2.5)

    k_in = int(k_slots)
    predicted_slots = np.full(k_in, -1, dtype=np.int32)
    raw_slot_for_canonical = np.full(MAX_BODY_SLOTS, -1, dtype=np.int32)
    for can_v in active_slots:
        can_slot = int(can_v)
        orig_raw = int(raw_idx_for_slot[can_slot])
        if 0 <= orig_raw < k_in:
            predicted_slots[orig_raw] = can_slot
            raw_slot_for_canonical[can_slot] = orig_raw
    lr_snr = abs(float(role.lr_signed_m)) / 0.004
    if arms_solved:
        arm_summary = f"Arms solved ({len(s2.arms)} side(s), RMS {map_out.arm_rms_cm:.2f} cm)"
    elif not s2.arms:
        arm_summary = "No active arm controllers"
    else:
        arm_summary = f"Arm motion insufficient for confident length solve (RMS {map_out.arm_rms_cm:.2f} cm)"

    solve_res = SolveResult(
        solved=True,
        message=f"Unified SysID converged ({map_out.lm_iterations} LM iters, branch={map_out.floor_branch})",
        bone_lengths_m=map_out.bones13,
        bone_sigma_m=map_out.bones_sigma13,
        bone_gamma=map_out.bones_gamma13,
        eye_height_m=map_out.eye_height_m,
        eye_height_sigma_m=map_out.eye_height_sigma_m,
        eye_height_gamma=map_out.eye_height_gamma,
        estimated_full_height_m=map_out.eye_height_m / EYE_TO_FULL_RATIO,
        hmd_stand_y_m=float(anchor.y_stand_hmd),
        y_floor_m=map_out.y_floor_m,
        y_floor_sigma_m=map_out.y_floor_sigma_m,
        z_floor=map_out.z_floor,
        floor_mismatch_detected=floor_mismatch,
        foot_slide_old_cm=map_out.foot_slide_old_cm,
        foot_slide_new_cm=map_out.foot_slide_new_cm,
        floor_branch=map_out.floor_branch,
        w6t=map_out.w6t,
        stand_locked=True,
        stand_ref_idx=int(anchor.i0),
        world_yaw_stand_rad=map_out.psi_body0,
        q_raw_stand_eff=q_raw_stand_eff,
        r_sensor_to_bone=r_sensor_to_bone,
        alpha_rad=alpha_rad,
        phi_world_rad=map_out.phi_world,
        stance_dy_rad=map_out.stance_dy,
        slouch_xz_rad=map_out.slouch_xz,
        end_drift_rad=map_out.end_drift,
        mount_sigma_deg=map_out.mount_sigma_deg,
        mount_gamma=map_out.mount_gamma,
        mount_confident=mount_confident,
        connected=connected,
        peak_tilt_deg=s2.peak_tilt_deg.copy(),
        planarity=s2.planarity.copy(),
        mermaid_refined=False,
        mermaid_delta_deg=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        walk_fwd_samples=int(s2.walk_fwd_samples),
        arms_solved=arms_solved,
        arm_frames=int(s2.total_arm_frames),
        arm_rms_cm=map_out.arm_rms_cm,
        arm_summary=arm_summary,
        head_turn_frames=int(s2.head_turn_frames),
        squat_bend_frames=int(s2.squat_bend_frames),
        strap_warm_start=map_out.strap_warm_start,
        strap_gamma=map_out.strap_gamma,
        accel_polarity_o24_idx=pol.o24_idx.copy(),
        accel_polarity_quarantined_mask=post_quarantined_mask,
        accel_polarity_faults=list(pol.faults),
        predicted_slots=predicted_slots,
        swap_candidates=list(role.swap_candidates),
        swap_snr_lr=lr_snr,
        swap_lr_confident=abs(float(role.lr_signed_m)) > 0.06,
        swap_bayes_log_factor=float(role.margin),
        chi2_per_dof=map_out.chi2_per_dof,
        lm_iterations=map_out.lm_iterations,
        raw_floor_offset_m=map_out.raw_floor_offset_m,
        raw_slot_for_canonical=raw_slot_for_canonical,
        accel_polarity_fault_mask=int(post_fault_mask) | post_quarantined_mask,
        accel_polarity_evaluated_mask=post_evaluated_mask,
    )
    if compute_fit_report:
        fit_report = evaluate_strap_prior_fit_report(
            ctx=ctx,
            stage3=stage3,
            lap=lap,
            bones_out=map_out.bones13,
            strap_gamma=map_out.strap_gamma,
            min_comp_gamma=min_comp_gamma,
            strap_warm_start=map_out.strap_warm_start,
            r_sensor_to_bone=r_sensor_to_bone,
            raw_slot_for_canonical=raw_slot_for_canonical,
            mount_confident=mount_confident,
            prior_u_in_bnew=prior_u_in_bnew,
            prior_valid_mask=prior_valid_mask,
            prior_r_right_old=prior_r_right_old,
            prior_has_mnt=prior_has_mnt,
        )
    else:
        fit_report = build_empty_strap_fit_report(map_out.strap_gamma, min_comp_gamma)
    return solve_res, fit_report


def _run_stages_3_to_4_core(
    k_slots: int,
    cfg: SolveConfig,
    active_slots: np.ndarray,
    slot_is_imu: np.ndarray,
    slot_has_accel: np.ndarray,
    raw_idx_for_slot: np.ndarray,
    dur_sec: float,
    t_start_sec: float,
    t_end_sec: float,
    splice_break_times: np.ndarray,
    post_fault_mask: int,
    pol: Stage0PolarityResult,
    anchor: Stage1AnchorResult,
    role: Stage1RoleResult,
    s2: Stage2CoresetResult,
    s1c: Stage1AzimuthResult,
    torso_yaw_travel_deg: float = 0.0,
) -> SolveResult:
    res, _ = _run_stages_3_to_4_core_with_strap_fit(
        k_slots=k_slots,
        cfg=cfg,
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
        anchor=anchor,
        role=role,
        s2=s2,
        s1c=s1c,
        compute_fit_report=False,
        torso_yaw_travel_deg=torso_yaw_travel_deg,
    )
    return res


def run_stages_3_to_4_from_s012_with_strap_fit(
    cap: CaptureInput,
    cfg: SolveConfig,
    s012: object,
    *,
    prior_u_in_bnew: np.ndarray | dict[str, np.ndarray] | None = None,
    prior_valid_mask: int = 0,
    prior_r_right_old: np.ndarray | None = None,
    prior_has_mnt: np.ndarray | None = None,
) -> tuple[SolveResult, StrapPriorFitReport]:
    """Execute Stage 3-4 from Stage0To2Output and return (SolveResult, StrapPriorFitReport)."""
    return _run_stages_3_to_4_core_with_strap_fit(
        k_slots=int(cap.k_slots),
        cfg=cfg,
        active_slots=np.ascontiguousarray(getattr(s012, "active_slots"), dtype=np.int32),
        slot_is_imu=np.ascontiguousarray(getattr(s012, "slot_is_imu"), dtype=np.bool_),
        slot_has_accel=np.ascontiguousarray(getattr(s012, "slot_has_accel"), dtype=np.bool_),
        raw_idx_for_slot=np.ascontiguousarray(getattr(s012, "raw_idx_for_slot"), dtype=np.int32),
        dur_sec=float(getattr(s012, "dur_sec")),
        t_start_sec=float(getattr(s012, "t_start_sec")),
        t_end_sec=float(getattr(s012, "t_end_sec")),
        splice_break_times=np.ascontiguousarray(getattr(s012, "splice_break_times"), dtype=np.float64),
        post_fault_mask=int(getattr(s012, "post_fault_mask")),
        pol=getattr(s012, "pol"),
        anchor=getattr(s012, "stand"),
        role=getattr(s012, "role"),
        s2=getattr(s012, "coresets"),
        s1c=getattr(s012, "s1_init"),
        compute_fit_report=True,
        prior_u_in_bnew=prior_u_in_bnew,
        prior_valid_mask=prior_valid_mask,
        prior_r_right_old=prior_r_right_old,
        prior_has_mnt=prior_has_mnt,
        torso_yaw_travel_deg=float(getattr(s012, "torso_yaw_travel_deg", 0.0)),
    )


def run_stages_3_to_4_from_s012(
    cap: CaptureInput,
    cfg: SolveConfig,
    s012: object,
) -> SolveResult:
    """Execute Stage 3-4 directly from a released Stage0To2Output (zero retained stream arrays)."""
    return _run_stages_3_to_4_core(
        k_slots=int(cap.k_slots),
        cfg=cfg,
        active_slots=np.ascontiguousarray(getattr(s012, "active_slots"), dtype=np.int32),
        slot_is_imu=np.ascontiguousarray(getattr(s012, "slot_is_imu"), dtype=np.bool_),
        slot_has_accel=np.ascontiguousarray(getattr(s012, "slot_has_accel"), dtype=np.bool_),
        raw_idx_for_slot=np.ascontiguousarray(getattr(s012, "raw_idx_for_slot"), dtype=np.int32),
        dur_sec=float(getattr(s012, "dur_sec")),
        t_start_sec=float(getattr(s012, "t_start_sec")),
        t_end_sec=float(getattr(s012, "t_end_sec")),
        splice_break_times=np.ascontiguousarray(getattr(s012, "splice_break_times"), dtype=np.float64),
        post_fault_mask=int(getattr(s012, "post_fault_mask")),
        pol=getattr(s012, "pol"),
        anchor=getattr(s012, "stand"),
        role=getattr(s012, "role"),
        s2=getattr(s012, "coresets"),
        s1c=getattr(s012, "s1_init"),
        torso_yaw_travel_deg=float(getattr(s012, "torso_yaw_travel_deg", 0.0)),
    )


def run_stages_3_to_4(
    cap: CaptureInput,
    cfg: SolveConfig,
    proc: PreprocessedCapture,
    pol: Stage0PolarityResult,
    anchor: Stage1AnchorResult,
    role: Stage1RoleResult,
    s2: Stage2CoresetResult,
    s1c: Stage1AzimuthResult,
) -> SolveResult:
    """Internal convenience entrypoint accepting Stage 0-2 outputs directly."""
    dur_sec = float(proc.t_sec[proc.n - 1] - proc.t_sec[0]) if proc.n > 1 else 0.0
    t_start_sec = float(proc.t_sec[0]) if proc.n > 0 else 0.0
    t_end_sec = float(proc.t_sec[proc.n - 1]) if proc.n > 0 else 0.0
    post_fault_mask = 0
    for sl_v in proc.active_slots:
        sl = int(sl_v)
        if int(pol.o24_idx[sl]) != O24_IDX_IDENTITY or bool(pol.quarantined_for_solver[sl]):
            post_fault_mask |= 1 << sl
    from shark_py.shark.calib_unified_s012 import compute_torso_yaw_travel_deg
    return _run_stages_3_to_4_core(
        k_slots=int(cap.k_slots),
        cfg=cfg,
        active_slots=proc.active_slots,
        slot_is_imu=proc.slot_is_imu,
        slot_has_accel=proc.slot_has_accel,
        raw_idx_for_slot=proc.raw_idx_for_slot,
        dur_sec=dur_sec,
        t_start_sec=t_start_sec,
        t_end_sec=t_end_sec,
        splice_break_times=proc.splice_break_times,
        post_fault_mask=post_fault_mask,
        pol=pol,
        anchor=anchor,
        role=role,
        s2=s2,
        s1c=s1c,
        torso_yaw_travel_deg=compute_torso_yaw_travel_deg(proc),
    )


__all__ = [
    "FloorTieInState",
    "IrlsResult",
    "LaplaceState",
    "MapContext",
    "MapSolveOutput",
    "ResidualLayout",
    "Stage3Result",
    "StateLayout",
    "active_tree_edges",
    "apply_convex_stand_height_fallback",
    "apply_subtree_z2_ambiguity_check",
    "assemble_map_solve_output",
    "build_connected_z2_cut_masks",
    "build_empty_strap_fit_report",
    "build_map_problem",
    "build_residual_layout",
    "build_spline_basis",
    "build_spline_basis_njit",
    "build_state_layout",
    "build_strap_warm_start",
    "compute_arm_bent_elbow_ok",
    "compute_arm_rms_cm",
    "compute_block_dispersion_and_autocorr",
    "compute_floor_tie_in_state",
    "compute_foot_slide_cm",
    "compute_laplace_covariance",
    "compute_lower_leg_obs_from_laplace",
    "compute_stance_episodes",
    "compute_svf_edge_curvature_and_inflate",
    "eval_laplace_post_var",
    "evaluate_strap_prior_fit_report",
    "make_map_x0",
    "populate_solved_bones",
    "query_laplace_obs",
    "run_box_lm",
    "run_cauchy_irls",
    "run_stage3_arms",
    "run_stage3_floor_free",
    "run_stages_3_to_4",
    "run_stages_3_to_4_from_s012",
    "run_stages_3_to_4_from_s012_with_strap_fit",
    "solve_unified_map",
]
