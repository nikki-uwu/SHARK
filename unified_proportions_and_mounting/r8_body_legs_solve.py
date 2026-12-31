"""Prototype v3.1 Stage R8: Body and Legs Multi-Chain Kinematic/Dynamic Solver.

Consumes R1..R7 outputs additively without mutating any upstream arrays:
- Exact rigid SO(3) forward kinematics: HEAD <-> NECK <-> CHEST <-> WAIST <-> HIP
  (curved spine via CalibrationSig28 + exact hipBone along R_hp[:, 1]) and
  HIP -> hip_offset_L/R -> THIGH -> SHIN -> (lTi, footShift, hAnk) -> sole.
- Dual-mode scale anchor:
  * Auto-Mount (calibrated_bones_m is not None): freeze bones strictly to saved values.
  * Uncalibrated FTS (calibrated_bones_m is None): anchor stature explicitly to
    r5["stand_anchor"]["y_stand_hmd_m"] with dimensionless anthropometric ratios and
    completely free y_floor (zero 1.62 m nominal prior, zero silent alphaFl floor pull).
- Uses unprojected copies["body_3_5hz"][s]["R_lin"] strictly for d^2/dt^2 SVF terms,
  and copies["geom"][s]["R_so3"] strictly for 3D FK geometry and angular velocity omega.
- Uses ALL clean R6 pose-balanced 100 Hz frames (no 180-ball FPS cap).
- Exact SO(2) equivariance: zero phi - phi_init prior; weak gauge tie on psi_body0 only
  (tagged separately so R12 excludes it from pure H_data FIM).
- Variable Projection (VarPro): analytical per-episode horizontal contact pivots c_xz
  via np.bincount and VP_b4 torso bend-plane elimination.
- Clean A/B toggles for Microscope verification: knee_hinge_mode, use_chest_sag_guard,
  use_bilateral_dy_coh, use_coupled_foot_shift, allow_coronal_bow.
- Reusable helpers for R9 (compute_body_fk), R10 (per-channel whitened residuals and
  segment_mask), R11 (evaluate_r8_residuals and init_state re-polish), and R12
  (state_vector, state_meta, residual_slices, decoupled data vs prior evaluation).

Pure NumPy/SciPy (MIT/BSD-3-Clause primitives only; no GPL/AGPL code).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.sparse import lil_matrix

from pelvis_motion import moving_pelvis
from r3_filter_bank import _apply_sos_chunked, _build_band_sos, d2_uniform_chunked

_EPS = 1e-12
_RAD2DEG = 180.0 / math.pi


def _nan_safe_spline_interp(t_grid: np.ndarray, y: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    from scipy.interpolate import CubicSpline

    fin = np.isfinite(y)
    out = np.full(t_q.shape, np.nan, dtype=np.float64)
    if int(np.sum(fin)) < 4:
        if int(np.sum(fin)) >= 2:
            out[:] = np.interp(t_q, t_grid[fin], y[fin])
        return out
    cs = CubicSpline(t_grid[fin], y[fin], bc_type="natural", extrapolate=True)
    vals = cs(t_q)
    idx_n = np.clip(np.round(np.interp(t_q, t_grid, np.arange(t_grid.size))).astype(np.int64), 0, t_grid.size - 1)
    vals[~fin[idx_n]] = np.nan
    return vals


def _nan_safe_slerp_mat3(t_grid: np.ndarray, R_arr: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    """Exact SO(3) Slerp interpolation over finite rotation matrices (matching pipeline_r1_r12)."""
    from scipy.spatial.transform import Rotation, Slerp

    fin = np.all(np.isfinite(R_arr), axis=(1, 2))
    out = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], t_q.size, axis=0)
    if int(np.sum(fin)) < 2:
        if int(np.sum(fin)) == 1:
            out[:] = R_arr[fin][0]
        return out
    t_f = t_grid[fin]
    t_qc = np.clip(t_q, t_f[0], t_f[-1])
    slp = Slerp(t_f, Rotation.from_matrix(R_arr[fin]))
    out[:] = slp(t_qc).as_matrix()
    return out
_DEG2RAD = math.pi / 180.0

BODY_IMUS = ("CHEST", "WAIST", "HIP", "L_TH", "R_TH", "L_SH", "R_SH")
TORSO_IMUS = ("CHEST", "WAIST", "HIP")

# Candidate IMU-IMU SVF edges in canonical parent->child order.
_BODY_SVF_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("CHEST", "WAIST"),
    ("WAIST", "HIP"),
    ("CHEST", "HIP"),
    ("HIP", "L_TH"),
    ("HIP", "R_TH"),
    ("L_TH", "L_SH"),
    ("R_TH", "R_SH"),
)

# Live v2 constants (UnifiedCalibrationSolver.kt / CalibMapResiduals.kt)
_DEFAULT_R5_SIGMA_MPS2 = 0.25  # Uniform default (shared by HC and INT unless overridden)
_DEFAULT_R5_HC_SIGMA_MPS2 = 0.25
_DEFAULT_R5_INT_SIGMA_MPS2 = 0.25
_DEFAULT_R8_SIGMA_BIAS_DEG = 0.04
_DEFAULT_R8_Q_BI_DEG = 0.02
_DEFAULT_R8_DRIFT_SHORT_MAX_S = 150.0
_DEFAULT_R8_DRIFT_RATE_PRIOR_DPM = 1.5
_DEFAULT_R2_SOFT_SIGMA_RAD = 0.35
_DEFAULT_R2_BOUND_RAD = 20.0 * _DEG2RAD
_DEFAULT_R3_COM_SINTH = 0.02
_DEFAULT_R3_DIFF_SINTH = 0.10
_DEFAULT_R8_DRIFT_BOUND_RAD = 1.2
_DEFAULT_SPINE_COPL_SIGMA_RAD = 0.065
_DEFAULT_FOOT_SHIFT_M = 0.0
_DEFAULT_BASE_R2_M = 0.040  # diag_ll_blowup: zero-prior sweet spot (0/31 UB, LL bias -0.85 cm)
_DEFAULT_H_AK_M = 0.062  # Fixed FTS ankle-to-sole height (breaks exact [h_ak, -y_fl] nullspace)
_DEFAULT_L_HP_M = 0.042  # Fixed FTS pelvis vertical offset (avoids 9T collapse and 6T runaway)
_DEFAULT_D_SP_M = 0.0    # Fixed FTS 0.6154/0.3846 spine split (breaks 6T exact nullspace and 9T WA/CH trade-off)
_HIPS_WIDTH_MIN_M = 0.10
_HIPS_WIDTH_MAX_M = 0.45
_HIPS_WIDTH_MIN_ROWS = 20
# Dedicated full-band 4.5 Hz butter2x2 rigid-body pelvis-thigh band with normalized
# 10-DOF bilateral symmetric pelvis parameterization (u_L = u_mid - half_w * x_hip,
# u_R = u_mid + half_w * x_hip), uniform-grid 1.0 s bilateral sliding residual envelope,
# active-frame lower-quantile scale p25(E_env) / kappa_25 on E_meas > 0.15 m/s^2,
# Beaton-Tukey biweight IRLS (c = 4.685 * s, sig_floor = 0), equal X/Y/Z weights per
# instant, zero forced priors, and zero R5/HEAD walking-mask dependency.
_HIPS_WIDTH_LP_HZ = 4.5
_HIPS_WIDTH_ENV_WIN_S = 1.00
_HIPS_WIDTH_ACT_THRESH_MPS2 = 0.15
_HIPS_WIDTH_KAPPA_25 = 1.6045  # Empirical butter2x2 4.5 Hz, 1.0 s 6-axis bilateral @ 100 Hz
_HIPS_WIDTH_TUKEY_K = 4.685
_HIPS_WIDTH_TUKEY_SIG_FLOOR = 0.0
_HIPS_WIDTH_TUKEY_N_ITER = 30
_HIPS_WIDTH_TUKEY_RLX_MULT = 1.35
_HIPS_WIDTH_TUKEY_MAX_ATTEMPTS = 4
_HIPS_WIDTH_CAUCHY_INIT_C = 1.5  # Row-coupled 3D Cauchy IRLS warm-start scale (m/s^2)
_HIPS_WIDTH_COND_MAX = 35.0
_HIPS_WIDTH_MIN_NEFF = 200
_HIPS_WIDTH_MIN_TUKEY_POS = 80
_HIPS_WIDTH_MIN_BILAT_ROWS = 40
_HIPS_WIDTH_MIN_ACT_ROWS = 80
_DEFAULT_H_ANK_RATIO = 0.125  # hAnk = 0.125 * lowerLegLength (AM fallback when h_ank absent)
_VALID_DRIFT_MODELS = ("linear_short", "spline_t0", "spline_old", "zero")
_VALID_R2_YAW_MODES = ("coupled", "decouple_free", "decouple_soft")
_VALID_R6_MODES = ("default", "bend_only", "walk_only", "walk_preferred", "downweight_walk_05", "off")
_R6_WALK_PREF_MIN_S = 3.0  # Symmetric clean walking excitation per active leg (~2-3 gait strides)
# Effective correlation-time scaling at 100 Hz (0.30 s -> 30 samples per independent pose)
# keeps ALL 100 Hz clean frames while giving honest O(100-400) total effective weight vs O(1) priors.
_EFF_CORR_TIME_S = 0.30
_MIN_W_BAL_REL = 1e-3  # relative to active mean w_bal
_PLANTED_EP_THRESH = 0.15
_VALID_BLOCK_MODES = ("all", "block1_heading", "block2_mounts", "block3_bones")
_VALID_SCHEDULE_MODES = ("decoupled_v32", "as_is_v31", "legacy_coupled")
_VALID_TORSO_HINGE_MODES = ("pt_sag", "pt_sag_plus_whinge", "q_lean")
_VALID_P2A_LEG_MODES = ("p8_3d", "r6_only")
_TORSO_PRIOR_NAMES = ("PT_twist", "PT_sag", "PT_copl", "PT_whinge", "PT_qlean")
_DEFAULT_P1_ISO_U_RIDGE_M = 0.25
_DEFAULT_P1_MIN_HC_YAW_INFO = 5.0
_DEFAULT_V32_PHI_TOL_DEG = 0.10
_DEFAULT_V32_U_TOL_MM = 2.0
_DEFAULT_V32_L_TOL_MM = 2.0
_DEFAULT_GTOL = 1e-7
_DEFAULT_DRIFT_GATE_H_RATIO = 1.0
_DEFAULT_DRIFT_GATE_DC = 0.75
_DEFAULT_DRIFT_GATE_MIN_SPAN_DEG = 2.5
_DEFAULT_DRIFT_GATE_ALPHA = 0.01
_DEFAULT_DRIFT_PRIOR_RELAX_ALPHA = 1e-4
_DEFAULT_DRIFT_EMP_SIG_FLOOR_MPS2 = 0.15
_VALID_HEAD_OPTICAL_LEAD_MODES = ("off", "head_svf", "head_r8")
_DEFAULT_DRIFT_KNOT_SPACING_S = 40.0
_DEFAULT_DRIFT_KNOT_MAX = 21
_DEFAULT_DRIFT_QBI_DT_REF_S = 40.0
_DEFAULT_DRIFT_LOW_INFO_REL_FRAC = 0.30
_DEFAULT_DRIFT_LOW_INFO_CURV_DAMP = 3.0
_DEFAULT_B2_W_CAP = 2.5
_DEFAULT_DECOUPLED_MAX_PASSES = 3
_DEFAULT_DECOUPLED_ANG_TOL_DEG = 0.05
_DEFAULT_DECOUPLED_BONE_TOL_MM = 0.5
_ARM_RATIOS_EXPORT = {
    "shouldersWidth": 0.220,
    "shouldersDistance": 0.052,
    "upperArmLength": 0.168,
    "lowerArmLength": 0.158,
}

# Dimensionless anthropometric ratios relative to standing eye height (h_est),
# explicitly anchored to y_stand_hmd_m in FTS mode (ZERO 1.62 m nominal prior).
_ANAT_RATIOS = {
    "neck": 0.055,
    "spine": 0.352,
    "hip": 0.025,
    "hips_width": 0.1646,
    "thigh": 0.260,
    "lower_leg": 0.260 + 0.0385,  # knee-to-sole = lTi + hAnk
    "ank_of_lleg": _DEFAULT_H_ANK_RATIO,
}


# ---------------------------------------------------------------------------
# Rotation & math helpers (exact right-handed Y-up convention matching R7)
# ---------------------------------------------------------------------------
def _wrap_rad(x: float | np.ndarray) -> float | np.ndarray:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _rot_y_mat(psi: float) -> np.ndarray:
    c = math.cos(psi)
    s = math.sin(psi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_y_vec_batch(psi: float | np.ndarray, v: np.ndarray) -> np.ndarray:
    """Apply R_y(psi) to (M, 3) vectors without allocating (M, 3, 3) matrices."""
    c = np.cos(psi)
    s = np.sin(psi)
    out = np.empty_like(v)
    out[:, 0] = c * v[:, 0] + s * v[:, 2]
    out[:, 1] = v[:, 1]
    out[:, 2] = -s * v[:, 0] + c * v[:, 2]
    return out


def _rot_y_mat_batch(psi: float | np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply R_y(psi) @ M for (N, 3, 3) matrices M."""
    c = np.cos(psi)
    s = np.sin(psi)
    out = np.empty_like(M)
    if np.ndim(psi) == 0:
        out[:, 0, :] = c * M[:, 0, :] + s * M[:, 2, :]
        out[:, 1, :] = M[:, 1, :]
        out[:, 2, :] = -s * M[:, 0, :] + c * M[:, 2, :]
    else:
        c = c[:, None]
        s = s[:, None]
        out[:, 0, :] = c * M[:, 0, :] + s * M[:, 2, :]
        out[:, 1, :] = M[:, 1, :]
        out[:, 2, :] = -s * M[:, 0, :] + c * M[:, 2, :]
    return out


def _so3_exp_dxz(dx: float, dz: float) -> np.ndarray:
    """Rodrigues exp([dx, 0, dz]) for small standing tilt/slouch."""
    th = math.hypot(dx, dz)
    if th < 1e-10:
        return np.array(
            [[1.0, -dz, 0.0], [dz, 1.0, -dx], [0.0, dx, 1.0]],
            dtype=np.float64,
        )
    kx = dx / th
    kz = dz / th
    c = math.cos(th)
    s = math.sin(th)
    om = 1.0 - c
    # K = [[0, -kz, 0], [kz, 0, -kx], [0, kx, 0]]
    return np.array(
        [
            [c + om * kx * kx, -s * kz, om * kx * kz],
            [s * kz, c, -s * kx],
            [om * kx * kz, s * kx, c + om * kz * kz],
        ],
        dtype=np.float64,
    )


def _smoothstep(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -40.0, 30.0))))


def _compute_world_omega_from_so3(
    R_so3: np.ndarray,
    chunk_ok: np.ndarray,
    dt_s: float,
) -> np.ndarray:
    """Spatial (world-frame) angular velocity w from SO(3) sequence via centered diff.

    w_hat = (R_{t+1} - R_{t-1}) / (2*dt) @ R_t.T  (exact skew projection).
    """
    n = R_so3.shape[0]
    w = np.zeros((n, 3), dtype=np.float64)
    if n < 3:
        return w
    # Contiguous runs of chunk_ok
    pad = np.concatenate(([False], chunk_ok, [False]))
    starts = np.where(pad[1:] & ~pad[:-1])[0]
    ends = np.where(~pad[1:] & pad[:-1])[0]
    inv_2dt = 0.5 / dt_s
    for s, e in zip(starts, ends):
        if e - s < 3:
            continue
        dR = (R_so3[s + 2:e] - R_so3[s:e - 2]) * inv_2dt
        S = np.einsum("tij,tkj->tik", dR, R_so3[s + 1:e - 1])
        S = 0.5 * (S - np.swapaxes(S, 1, 2))
        w[s + 1:e - 1, 0] = S[:, 2, 1]
        w[s + 1:e - 1, 1] = S[:, 0, 2]
        w[s + 1:e - 1, 2] = S[:, 1, 0]
        w[s] = w[s + 1]
        w[e - 1] = w[e - 2]
    return w


def _curved_spine_deltas_rad(
    R_hmd: np.ndarray,
    R_hp: np.ndarray,
    R_wa: np.ndarray,
    R_ch: np.ndarray,
    damper_gain: np.ndarray | float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lumbar-only smooth spine curvature (ribcage CHEST-WAIST pitches rigidly).

    Returns (d_nk, d_ch, d_wa) in radians, shape (M,), with d_nk = d_ch = 0.
    """
    z = np.zeros(R_ch.shape[0], dtype=np.float64)
    hp_wa_11 = np.sum(R_hp[:, :, 1] * R_wa[:, :, 1], axis=1)
    hp_wa_21 = np.sum(R_hp[:, :, 2] * R_wa[:, :, 1], axis=1)
    flex_lumb_deg = np.degrees(np.arctan2(-hp_wa_21, hp_wa_11))

    th_wa_deg = np.degrees(np.arctan2(R_wa[:, 1, 2], R_wa[:, 1, 1]))
    g_wa = _smoothstep((th_wa_deg - 22.0) / 36.0)
    raw_wa = g_wa * 0.05 * _softplus((flex_lumb_deg - 10.0) / 3.0) * 3.0
    d_wa_deg = 5.0 * np.tanh(raw_wa / 5.0)
    return z, z, (d_wa_deg * _DEG2RAD) * damper_gain


def _slerp_mat3_batch(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Fast vectorized geodesic slerp between (M, 3, 3) R0 and R1 at scalar alpha in [0, 1]."""
    Rrel = np.einsum("tji,tjk->tik", R0, R1)
    tr = np.clip(Rrel[:, 0, 0] + Rrel[:, 1, 1] + Rrel[:, 2, 2], -1.0, 3.0)
    cos_th = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    th = np.arccos(cos_th)
    sin_th = np.sin(th)
    # Skew vector v = [R21-R12, R02-R20, R10-R01] / (2 * sin_th)
    v = np.stack(
        [
            Rrel[:, 2, 1] - Rrel[:, 1, 2],
            Rrel[:, 0, 2] - Rrel[:, 2, 0],
            Rrel[:, 1, 0] - Rrel[:, 0, 1],
        ],
        axis=1,
    )
    small = sin_th < 1e-6
    inv_2s = np.where(small, 0.5, 0.5 / np.maximum(sin_th, 1e-12))
    k = v * inv_2s[:, None]
    ang = th * alpha
    ca = np.cos(ang)[:, None, None]
    sa = np.sin(ang)[:, None, None]
    om = (1.0 - np.cos(ang))[:, None, None]
    K = np.zeros_like(Rrel)
    K[:, 0, 1] = -k[:, 2]
    K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2]
    K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]
    K[:, 2, 1] = k[:, 0]
    I = np.eye(3, dtype=np.float64)[None, :, :]
    R_step = np.where(
        small[:, None, None],
        I + alpha * K,
        I + sa * K + om * np.einsum("tij,tjk->tik", K, K),
    )
    return np.einsum("tij,tjk->tik", R0, R_step)


def _waist_without_tracker(r_hp: np.ndarray, r_ch: np.ndarray) -> np.ndarray:
    """Parameter-free missing-waist orientation (flex_w68).

    Fixed 0.68 upright blend, then follow chest flexion only in a forward bend
    (22..58 deg chest pitch around the blended X axis).
    """
    mixed = _slerp_mat3_batch(r_hp, r_ch, 0.68)
    pitch = np.degrees(np.arcsin(np.clip(r_ch[:, 1, 2], -1.0, 1.0)))
    gain = _smoothstep((pitch - 22.0) / 36.0)
    y = mixed[:, :, 1].copy()
    z = mixed[:, :, 2].copy()
    target = r_ch[:, :, 1]
    angle = gain * np.arcsin(np.clip(np.sum(z * target, axis=1), -1.0, 1.0))
    ca = np.cos(angle)[:, None]
    sa = np.sin(angle)[:, None]
    mixed[:, :, 1] = ca * y + sa * z
    mixed[:, :, 2] = ca * z - sa * y
    return mixed


def _whp_sliding_rms_env(
    sq_obs: np.ndarray,
    idx_obs: np.ndarray,
    n_tot: int,
    k_win: int,
    den: np.ndarray,
) -> np.ndarray:
    """Compute uniform-grid sliding RMS envelope mapped back to observed sample indices."""
    buf = np.zeros(n_tot, dtype=np.float64)
    buf[idx_obs] = sq_obs
    return np.sqrt(np.maximum(uniform_filter1d(buf, size=k_win, mode="nearest")[idx_obs] / den, 0.0))


def _bartlett_cov_mat(
    S_obs: np.ndarray,
    idx_obs: np.ndarray,
    n_tot: int,
    lag_L: int,
) -> np.ndarray:
    """Newey-West / Bartlett long-run covariance Omega on the uniform time grid."""
    d = int(S_obs.shape[1])
    buf = np.zeros((n_tot, d), dtype=np.float64)
    buf[idx_obs] = S_obs
    Om = buf.T @ buf
    L = min(int(lag_L), n_tot - 2)
    if L <= 0:
        return Om
    for lag in range(1, L + 1):
        w = 1.0 - float(lag) / float(L + 1)
        gl = buf[lag:].T @ buf[:-lag]
        Om += w * (gl + gl.T)
    return 0.5 * (Om + Om.T)


def _solve_c3d_init_edge(
    A3: np.ndarray,
    b3: np.ndarray,
    sw: np.ndarray,
    c: float = _HIPS_WIDTH_CAUCHY_INIT_C,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Row-coupled 3D Cauchy IRLS warm-start for one 6-DOF SCoRE edge."""
    if len(b3) < 30:
        return None
    Af = (A3 * sw[:, None, None]).reshape(-1, 6)
    bf = (b3 * sw[:, None]).reshape(-1)
    H0 = Af.T @ Af
    ev0 = np.linalg.eigvalsh(H0)
    if (not np.all(np.isfinite(ev0))) or float(ev0[0]) <= 1e-10:
        return None
    u = np.linalg.solve(H0, Af.T @ bf)
    for _ in range(20):
        rm = np.einsum("mki,i->mk", A3, u) - b3
        rn = np.linalg.norm(rm, axis=1)
        wm = (1.0 / (1.0 + (rn / c) ** 2)) * (sw * sw)
        Aw = (A3 * np.sqrt(wm)[:, None, None]).reshape(-1, 6)
        bw = (b3 * np.sqrt(wm)[:, None]).reshape(-1)
        H = Aw.T @ Aw
        if float(np.linalg.eigvalsh(H)[0]) <= 1e-10:
            break
        u_new = np.linalg.solve(H, Aw.T @ bw)
        if float(np.linalg.norm(u_new - u)) < 1e-8:
            u = u_new
            break
        u = u_new
    return u[:3], u[3:]


def _estimate_hips_width_strap_score(
    ctx: dict[str, Any],
    x_cur: np.ndarray,
    x0_fallback_m: float,
) -> tuple[float, dict[str, Any]]:
    """Estimate bilateral symmetric hipsWidth = 2 * half_w on full-band 4.5 Hz butter2x2.

    Parameterizes u_L = u_mid - half_w * x_hip and u_R = u_mid + half_w * x_hip in the
    10-DOF vector theta = [u_mid(3), half_w(1), u_cL(3), u_cR(3)] using exact Pass 1
    headings/drift, zero PRIOR_U_ISO ridge, equal X/Y/Z weights per instant, a uniform-grid
    1.0 s bilateral sliding residual envelope, active-frame lower-quantile scale
    p25(E_env) / kappa_25 on E_meas > 0.15 m/s^2, Beaton-Tukey biweight IRLS (k = 4.685,
    sig_floor = 0), and Newey-West / Bartlett autocorrelation-aware sandwich covariance.
    Falls back cleanly to x0_fallback_m when edges are missing, under-excited, singular,
    or outside [_HIPS_WIDTH_MIN_M, _HIPS_WIDTH_MAX_M].
    """
    fb_val = float(np.clip(float(x0_fallback_m), _HIPS_WIDTH_MIN_M, _HIPS_WIDTH_MAX_M))
    base_meta: dict[str, Any] = {
        "hips_width_source": "x0_fallback",
        "hips_width_svf_m": None,
        "hips_width_n_rows": {"L": 0, "R": 0},
        "hips_width_sigma_m": None,
        "hips_width_sigma_formal_m": None,
        "hips_width_fallback_reason": None,
        "hips_width_used_m": fb_val,
        "hips_width_cond10": None,
        "hips_width_r2_u": None,
        "hips_width_w0_pct": None,
        "hips_width_relaxed": False,
        "hips_width_n_rlx": 0,
        "hips_width_du_m": None,
        "hips_width_u_mid_m": None,
        "hips_width_n_active": 0,
        "hips_width_n_eff": 0,
        "hips_width_s_scale": None,
        "hips_width_c_cutoff": None,
    }
    swd = ctx.get("strap_whp_data")
    if not swd or ctx.get("mS", 0) <= 0:
        base_meta["hips_width_fallback_reason"] = "strap_whp_data_unavailable"
        return fb_val, base_meta
    a_d = swd["a_S"]
    k_d = swd["kt_S"]
    dok_d = swd["deriv_ok_S"]
    if ("HIP" not in a_d) or ("L_TH" not in a_d) or ("R_TH" not in a_d):
        base_meta["hips_width_fallback_reason"] = "missing_hip_or_thigh_imu"
        return fb_val, base_meta
    if (("HIP", "L_TH") not in ctx["edge_obs_S"]) or (("HIP", "R_TH") not in ctx["edge_obs_S"]):
        base_meta["hips_width_fallback_reason"] = "missing_hip_thigh_edges"
        return fb_val, base_meta

    im = ctx["idx_map"]
    r_right = _compute_r_right(ctx, x_cur)
    sig_r5 = float(_svf_edge_sigma(ctx, "HIP"))
    inv_r5 = 1.0 / max(sig_r5, 1e-6)
    sqrt_wS = np.asarray(ctx.get("sqrt_wS_orig", ctx["sqrt_wS"]), dtype=np.float64)
    idx_S = np.asarray(ctx["idx_S"], dtype=np.int64)
    t_grid = np.asarray(ctx["t_grid_s"], dtype=np.float64)
    n_tot = int(len(t_grid))
    dt_s = float(ctx["dt_s"])

    obs_L = np.asarray(ctx["edge_obs_S"][("HIP", "L_TH")], dtype=bool)
    obs_R = np.asarray(ctx["edge_obs_S"][("HIP", "R_TH")], dtype=bool)
    n_rows = {
        "L": int(np.sum(obs_L & dok_d["HIP"] & dok_d["L_TH"] & (sqrt_wS > 0.0))),
        "R": int(np.sum(obs_R & dok_d["HIP"] & dok_d["R_TH"] & (sqrt_wS > 0.0))),
    }
    obs_b = obs_L & obs_R & dok_d["HIP"] & dok_d["L_TH"] & dok_d["R_TH"] & (sqrt_wS > 0.0)
    n_bilat = int(np.sum(obs_b))
    base_meta["hips_width_n_rows"] = n_rows
    if n_bilat < _HIPS_WIDTH_MIN_BILAT_ROWS:
        base_meta["hips_width_fallback_reason"] = f"too_few_bilat_rows_{n_bilat}"
        return fb_val, base_meta

    Ry_cache: dict[str, np.ndarray] = {}
    for s in ("HIP", "L_TH", "R_TH"):
        i_s = ctx["slot_idx"][s]
        ang_s = float(x_cur[im["phi_start"] + i_s]) - _eval_drift(ctx, i_s, ctx["b_S"], x_cur)
        c = np.cos(ang_s)
        sn = np.sin(ang_s)
        R = np.zeros((len(ang_s), 3, 3), dtype=np.float64)
        R[:, 0, 0] = c
        R[:, 0, 2] = sn
        R[:, 1, 1] = 1.0
        R[:, 2, 0] = -sn
        R[:, 2, 2] = c
        Ry_cache[s] = R

    KH = np.einsum("tij,tjk,kl->til", Ry_cache["HIP"][obs_b], k_d["HIP"][obs_b], r_right["HIP"])
    KL = np.einsum("tij,tjk,kl->til", Ry_cache["L_TH"][obs_b], k_d["L_TH"][obs_b], r_right["L_TH"])
    KR = np.einsum("tij,tjk,kl->til", Ry_cache["R_TH"][obs_b], k_d["R_TH"][obs_b], r_right["R_TH"])
    aH = np.einsum("tij,tj->ti", Ry_cache["HIP"][obs_b], a_d["HIP"][obs_b])
    aL = np.einsum("tij,tj->ti", Ry_cache["L_TH"][obs_b], a_d["L_TH"][obs_b])
    aR = np.einsum("tij,tj->ti", Ry_cache["R_TH"][obs_b], a_d["R_TH"][obs_b])
    bL = aL - aH
    bR = aR - aH
    sw0 = sqrt_wS[obs_b] * inv_r5
    if not (
        np.all(np.isfinite(KH)) and np.all(np.isfinite(KL)) and np.all(np.isfinite(KR))
        and np.all(np.isfinite(bL)) and np.all(np.isfinite(bR)) and np.all(np.isfinite(sw0))
    ):
        base_meta["hips_width_fallback_reason"] = "non_finite_design"
        return fb_val, base_meta

    AL6 = np.concatenate([KH, -KL], axis=2)
    AR6 = np.concatenate([KH, -KR], axis=2)
    initL = _solve_c3d_init_edge(AL6, bL, sw0, c=_HIPS_WIDTH_CAUCHY_INIT_C)
    initR = _solve_c3d_init_edge(AR6, bR, sw0, c=_HIPS_WIDTH_CAUCHY_INIT_C)
    if initL is None or initR is None:
        base_meta["hips_width_fallback_reason"] = "cauchy_init_failed"
        return fb_val, base_meta

    uLp0, uLc0 = initL
    uRp0, uRc0 = initR
    th_cur = np.concatenate([
        0.5 * (uLp0 + uRp0),
        np.array([0.5 * float(uRp0[0] - uLp0[0])], dtype=np.float64),
        uLc0,
        uRc0,
    ])

    z3 = np.zeros((n_bilat, 3, 3), dtype=np.float64)
    kx = KH[:, :, 0:1]
    A10L = np.concatenate([KH, -kx, -KL, z3], axis=2)
    A10R = np.concatenate([KH, +kx, z3, -KR], axis=2)

    idx_obs = idx_S[obs_b]
    k_win = max(5, int(round(_HIPS_WIDTH_ENV_WIN_S / max(dt_s, 1e-4))))
    lag_L = max(10, int(round(_HIPS_WIDTH_ENV_WIN_S / max(dt_s, 1e-4))))
    mf = np.zeros(n_tot, dtype=np.float64)
    mf[idx_obs] = 1.0
    den = np.maximum(uniform_filter1d(mf, size=k_win, mode="nearest"), 1e-6)[idx_obs]
    e_meas_sq = 0.5 * (np.sum(bL * bL, axis=1) + np.sum(bR * bR, axis=1))
    emb = _whp_sliding_rms_env(e_meas_sq, idx_obs, n_tot, k_win, den)
    act_b = emb > _HIPS_WIDTH_ACT_THRESH_MPS2
    n_active = int(np.sum(act_b))
    base_meta["hips_width_n_active"] = n_active

    k_eff = _HIPS_WIDTH_TUKEY_K
    relaxed = False
    n_rlx = 0
    w_tuk = np.ones(n_bilat, dtype=np.float64)
    s_last = 0.0
    c_last = 0.0
    cond_last = 0.0
    n_eff = 0
    H_last: np.ndarray | None = None

    for _att in range(_HIPS_WIDTH_TUKEY_MAX_ATTEMPTS):
        th_a = th_cur.copy()
        ok_att = True
        for _ in range(_HIPS_WIDTH_TUKEY_N_ITER):
            rL = np.einsum("mki,i->mk", A10L, th_a) - bL
            rR = np.einsum("mki,i->mk", A10R, th_a) - bR
            env = _whp_sliding_rms_env(
                0.5 * (np.sum(rL * rL, axis=1) + np.sum(rR * rR, axis=1)),
                idx_obs,
                n_tot,
                k_win,
                den,
            )
            sub = env[act_b] if n_active >= _HIPS_WIDTH_MIN_ACT_ROWS else env
            s_last = max(float(np.percentile(sub, 25)) / _HIPS_WIDTH_KAPPA_25, 1e-4)
            c_last = max(k_eff * s_last, _HIPS_WIDTH_TUKEY_SIG_FLOOR)
            u_t = env / max(c_last, 1e-12)
            w_tuk = np.where(u_t < 1.0, (1.0 - u_t * u_t) ** 2, 0.0)
            if int(np.sum(w_tuk > 0.0)) < _HIPS_WIDTH_MIN_TUKEY_POS:
                ok_att = False
                break
            sw = sw0 * np.sqrt(w_tuk)
            AfL = (A10L * sw[:, None, None]).reshape(-1, 10)
            bfL = (bL * sw[:, None]).reshape(-1)
            AfR = (A10R * sw[:, None, None]).reshape(-1, 10)
            bfR = (bR * sw[:, None]).reshape(-1)
            H = (AfL.T @ AfL) + (AfR.T @ AfR)
            g = (AfL.T @ bfL) + (AfR.T @ bfR)
            ev = np.linalg.eigvalsh(H)
            if (not np.all(np.isfinite(ev))) or float(ev[0]) <= 1e-10:
                ok_att = False
                break
            th_n = np.linalg.solve(H, g)
            cond_last = float(ev[-1] / ev[0])
            H_last = H
            n_eff = int(np.sum(w_tuk > 1e-3))
            if float(np.linalg.norm(th_n - th_a)) < 1e-8:
                th_a = th_n
                break
            th_a = th_n

        if ok_att and cond_last <= _HIPS_WIDTH_COND_MAX and n_eff >= _HIPS_WIDTH_MIN_NEFF:
            th_cur = th_a
            break
        k_eff *= _HIPS_WIDTH_TUKEY_RLX_MULT
        relaxed = True
        n_rlx += 1
        th_cur = th_a

    if (H_last is None) or (not np.all(np.isfinite(th_cur))):
        base_meta["hips_width_fallback_reason"] = "tukey_10dof_failed"
        return fb_val, base_meta

    half_w = float(th_cur[3])
    norm_m = 2.0 * half_w
    u_mid = th_cur[:3]
    du_m = np.array([norm_m, 0.0, 0.0], dtype=np.float64)

    rL = np.einsum("mki,i->mk", A10L, th_cur) - bL
    rR = np.einsum("mki,i->mk", A10R, th_cur) - bR
    r2_u = 0.5 * (
        1.0 - float(np.sum(rL * rL)) / max(float(np.sum(bL * bL)), 1e-12)
        + 1.0 - float(np.sum(rR * rR)) / max(float(np.sum(bR * bR)), 1e-12)
    )
    sw2 = (sw0 * sw0) * w_tuk
    S_obs = sw2[:, None] * (
        np.einsum("mki,mk->mi", A10L, rL) + np.einsum("mki,mk->mi", A10R, rR)
    )
    Om = _bartlett_cov_mat(S_obs, idx_obs, n_tot, lag_L)
    Hinv = np.linalg.inv(H_last)
    cov10 = Hinv @ Om @ Hinv
    sig_e = 2.0 * math.sqrt(max(float(cov10[3, 3]), 0.0))
    sig_f = 2.0 * math.sqrt(max(float(Hinv[3, 3]), 0.0))
    w0_pct = float(np.mean(w_tuk == 0.0)) * 100.0

    meta_common = {
        "hips_width_svf_m": norm_m if math.isfinite(norm_m) else None,
        "hips_width_n_rows": n_rows,
        "hips_width_sigma_m": sig_e if math.isfinite(sig_e) else None,
        "hips_width_sigma_formal_m": sig_f if math.isfinite(sig_f) else None,
        "hips_width_cond10": cond_last if math.isfinite(cond_last) else None,
        "hips_width_r2_u": r2_u if math.isfinite(r2_u) else None,
        "hips_width_w0_pct": w0_pct if math.isfinite(w0_pct) else None,
        "hips_width_relaxed": bool(relaxed),
        "hips_width_n_rlx": int(n_rlx),
        "hips_width_du_m": [float(v) for v in du_m] if np.all(np.isfinite(du_m)) else None,
        "hips_width_u_mid_m": [float(v) for v in u_mid] if np.all(np.isfinite(u_mid)) else None,
        "hips_width_n_active": n_active,
        "hips_width_n_eff": n_eff,
        "hips_width_s_scale": s_last if math.isfinite(s_last) else None,
        "hips_width_c_cutoff": c_last if math.isfinite(c_last) else None,
    }
    if (not math.isfinite(norm_m)) or norm_m < _HIPS_WIDTH_MIN_M or norm_m > _HIPS_WIDTH_MAX_M:
        base_meta.update(meta_common)
        base_meta["hips_width_fallback_reason"] = f"out_of_range_{norm_m:.4f}m"
        return fb_val, base_meta

    return norm_m, {
        "hips_width_source": str(swd.get("source", "whp_4dof_T2_45_100")),
        "hips_width_fallback_reason": None,
        "hips_width_used_m": norm_m,
        **meta_common,
    }


def _build_spline_basis(
    t_eval: np.ndarray,
    knot_t: np.ndarray,
    fixed_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear drift spline basis with knot fixed_idx pinned to 0.

    Returns (basis (M, n_free), free_cols (n_free,)).
    """
    n_knots = len(knot_t)
    free_cols = np.array([j for j in range(n_knots) if j != fixed_idx], dtype=np.int64)
    n_free = len(free_cols)
    m = len(t_eval)
    if n_free == 0 or m == 0:
        return np.zeros((m, n_free), dtype=np.float64), free_cols
    full = np.zeros((m, n_knots), dtype=np.float64)
    if n_knots == 1:
        full[:, 0] = 1.0
    else:
        seg = np.clip(np.searchsorted(knot_t, t_eval, side="right") - 1, 0, n_knots - 2)
        t0 = knot_t[seg]
        t1 = knot_t[seg + 1]
        dt = np.maximum(t1 - t0, 1e-9)
        u = np.clip((t_eval - t0) / dt, 0.0, 1.0)
        rows = np.arange(m)
        full[rows, seg] = 1.0 - u
        full[rows, seg + 1] = u
    return full[:, free_cols], free_cols


def _compute_r8_seg_low_info(
    knot_t: np.ndarray,
    t_S: np.ndarray,
    a_S: dict[str, np.ndarray],
    active_imus: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (seg_low_info (n_seg,), seg_info_frac (n_seg,)) from SVF horizontal accel energy."""
    n_knots = len(knot_t)
    mS = len(t_S)
    if n_knots < 2 or mS <= 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    n_seg = n_knots - 1
    a2 = np.zeros(mS, dtype=np.float64)
    for s in active_imus:
        a_s = a_S[s]
        a2 += a_s[:, 0] ** 2 + a_s[:, 2] ** 2
    seg = np.clip(np.searchsorted(knot_t, t_S, side="right") - 1, 0, n_seg - 1)
    w_seg = np.bincount(seg, weights=a2, minlength=n_seg)
    tot = float(np.sum(w_seg))
    if tot <= 1e-12:
        return np.ones(n_seg, dtype=bool), np.zeros(n_seg, dtype=np.float64)
    frac = w_seg / tot
    return (frac * n_seg) < _DEFAULT_DRIFT_LOW_INFO_REL_FRAC, frac


def _compute_stance_episodes(
    planted_w: np.ndarray,
    t_s: np.ndarray,
    thresh: float = _PLANTED_EP_THRESH,
    max_gap_s: float = 0.25,
) -> tuple[np.ndarray, int]:
    """Assign continuous episode IDs to samples where planted_w > thresh.

    Samples with planted_w <= thresh receive episode id -1.
    Returns (ep_id (M,), n_ep).
    """
    m = len(planted_w)
    ep = np.full(m, -1, dtype=np.int64)
    active = np.where(planted_w > thresh)[0]
    if active.size == 0:
        return ep, 0
    ep_cur = 0
    ep[active[0]] = ep_cur
    for k in range(1, active.size):
        prev = active[k - 1]
        cur = active[k]
        if (t_s[cur] - t_s[prev]) > max_gap_s:
            ep_cur += 1
        ep[cur] = ep_cur
    return ep, ep_cur + 1


def _build_anat_u_prior(
    edge: tuple[str, str],
    bones: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Anatomical cold strap priors (u_p, u_c) matching OnlineTrackerPositionEstimator.kt."""
    p, c = edge
    l_ch = max(0.10, bones["upperChestLength"] + bones["chestLength"])
    l_wa = max(0.05, bones["waistLength"])
    l_hp = max(0.02, bones["hipLength"])
    l_th = max(0.10, bones["upperLegLength"])
    l_ll = max(0.10, bones["lowerLegLength"])
    wh = 0.5 * bones["hipsWidth"]
    if (p, c) == ("HEAD", "CHEST"):
        return np.zeros(3), np.array([0.0, max(0.14, 0.45 * l_ch), 0.0])
    if (p, c) == ("CHEST", "WAIST"):
        return np.array([0.0, -0.5 * l_ch, 0.115]), np.array([0.0, 0.5 * l_wa, -0.055])
    if (p, c) == ("WAIST", "HIP"):
        return np.array([0.0, -0.062, -0.025]), np.array([0.0, 0.032, -0.032])
    if (p, c) == ("CHEST", "HIP"):
        return np.array([0.0, -min(0.40, 0.5 * (l_wa + l_ch)), 0.0]), np.array(
            [0.0, min(0.40, 0.5 * (l_hp + l_wa)), 0.0]
        )
    if (p, c) == ("HIP", "L_TH"):
        return np.array([-0.9 * wh, -0.065, -0.105]), np.array([0.0, 0.65 * l_th, 0.040])
    if (p, c) == ("HIP", "R_TH"):
        return np.array([+0.9 * wh, -0.065, -0.105]), np.array([0.0, 0.65 * l_th, 0.040])
    if (p, c) == ("L_TH", "L_SH"):
        return np.array([0.0, -0.26 * l_th, 0.055]), np.array([0.0, 0.70 * l_ll, -0.045])
    if (p, c) == ("R_TH", "R_SH"):
        return np.array([0.0, -0.26 * l_th, 0.055]), np.array([0.0, 0.70 * l_ll, -0.045])
    return np.zeros(3), np.zeros(3)


def _bones_dict_from_ratios(h_est: float) -> dict[str, float]:
    """Scale dimensionless anthropometric ratios strictly to h_est (ZERO 1.62 m)."""
    l_ll = _ANAT_RATIOS["lower_leg"] * h_est
    l_sp = _ANAT_RATIOS["spine"] * h_est
    l_ch_tot = 0.6154 * l_sp
    l_wa = 0.3846 * l_sp
    return {
        "headShift": 0.115,
        "neckLength": _ANAT_RATIOS["neck"] * h_est,
        "upperChestLength": 0.5 * l_ch_tot,
        "chestLength": 0.5 * l_ch_tot,
        "waistLength": l_wa,
        "hipLength": _ANAT_RATIOS["hip"] * h_est,
        "hipsWidth": _ANAT_RATIOS["hips_width"] * h_est,
        "upperLegLength": _ANAT_RATIOS["thigh"] * h_est,
        "lowerLegLength": l_ll,
        "footShift": _DEFAULT_FOOT_SHIFT_M,
        "footLength": 0.05,
        "chestOffset": 0.0,
        "hipOffset": 0.0,
    }


def _extract_locked_bones(calibrated_bones_m: dict[str, float]) -> dict[str, float]:
    """Copy saved bones cleanly for Auto-Mount lockCalBones=True."""
    b = dict(calibrated_bones_m)
    for k, dv in (
        ("headShift", 0.115),
        ("neckLength", 0.085),
        ("upperChestLength", 0.18),
        ("chestLength", 0.18),
        ("waistLength", 0.20),
        ("hipLength", 0.04),
        ("hipsWidth", 0.25),
        ("upperLegLength", 0.41),
        ("lowerLegLength", 0.49),
        ("footShift", _DEFAULT_FOOT_SHIFT_M),
        ("footLength", 0.05),
    ):
        if k not in b or not np.isfinite(b[k]):
            b[k] = dv
        else:
            b[k] = float(b[k])
    return b


def _eye_height_from_bones(b: dict[str, float]) -> float:
    return float(
        b["neckLength"]
        + b["upperChestLength"]
        + b["chestLength"]
        + b["waistLength"]
        + b["hipLength"]
        + b["upperLegLength"]
        + b["lowerLegLength"]
    )


def _compute_varpro_c_xz(
    p_xz: np.ndarray,
    w_ep: np.ndarray,
    ep_id: np.ndarray,
    n_ep: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized per-episode weighted-mean contact pivot c_xz (VarPro).

    Returns (c_at_sample (M, 2), c_per_ep (n_ep, 2)).
    """
    m = len(p_xz)
    if n_ep == 0 or m == 0:
        return np.zeros((m, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    valid = ep_id >= 0
    ep_v = ep_id[valid]
    w_v = w_ep[valid]
    sw = np.bincount(ep_v, weights=w_v, minlength=n_ep)
    sx = np.bincount(ep_v, weights=w_v * p_xz[valid, 0], minlength=n_ep)
    sz = np.bincount(ep_v, weights=w_v * p_xz[valid, 1], minlength=n_ep)
    c_ep = np.zeros((n_ep, 2), dtype=np.float64)
    good = sw > 1e-12
    c_ep[good, 0] = sx[good] / sw[good]
    c_ep[good, 1] = sz[good] / sw[good]
    c_at = np.zeros((m, 2), dtype=np.float64)
    c_at[valid] = c_ep[ep_v]
    return c_at, c_ep


_R_STAND_MEAN_SHIFT_SIGMA_DEG = 2.0
_R_STAND_MEAN_SHIFT_ITERS = 10
_R_STAND_MEDIAN_ITERS = 10
_R_STAND_MIN_CALM_S = 1.0


def _is_lying_only_clip(r5: dict[str, Any]) -> bool:
    diag5 = r5.get("diagnostics") or {}
    clean5 = r5.get("clean") or {}
    return bool(diag5.get("lying_only_clip", False) or clean5.get("lying_only_clip", False))


def _resolve_r_stand_anchor(
    pipe: dict[str, Any],
    n_grid: int,
    fallback_i0: int,
) -> tuple[int, str, bool, Any]:
    r5 = pipe.get("r5") or {}
    lying_only = _is_lying_only_clip(r5)
    sa_leg = r5.get("stand_anchor") or {}
    sa_cln = r5.get("stand_anchor_clean")
    use_clean = (
        (not lying_only)
        and isinstance(sa_cln, dict)
        and ("i0" in sa_cln)
        and (not bool(sa_cln.get("used_fallback", False)))
    )
    if use_clean:
        i0_cand = int(sa_cln["i0"])
        if 0 <= i0_cand < n_grid:
            score_ts = sa_cln.get("anchor_score_ts")
            if score_ts is None:
                score_ts = sa_leg.get("anchor_score_ts")
            return i0_cand, "stand_anchor_clean", False, score_ts
    i0_fb = int(np.clip(int(fallback_i0), 0, max(0, n_grid - 1)))
    return i0_fb, "stand_anchor", lying_only, sa_leg.get("anchor_score_ts")


def _build_calm_upright_mask(pipe: dict[str, Any], n_grid: int) -> np.ndarray:
    r5 = pipe.get("r5") or {}
    if n_grid <= 0 or _is_lying_only_clip(r5):
        return np.zeros(max(0, n_grid), dtype=bool)
    m_geom = ((pipe.get("r6") or {}).get("band_masks") or {}).get("masks", {}).get("geom", {})
    if "HEAD" in m_geom and "obs_ok" in m_geom["HEAD"]:
        head_ok = np.asarray(m_geom["HEAD"]["obs_ok"], dtype=bool)
        if head_ok.shape != (n_grid,):
            head_ok = np.ones(n_grid, dtype=bool)
    else:
        head_ok = np.ones(n_grid, dtype=bool)

    diag5 = r5.get("diagnostics") or {}
    for qs_key, ns_key in (
        ("quiet_stand_clean_w", "non_seated_clean_w"),
        ("quiet_stand_w", "non_seated_w"),
    ):
        if qs_key not in r5:
            continue
        qs = np.asarray(r5[qs_key], dtype=np.float64)
        if qs.shape != (n_grid,):
            continue
        base = head_ok & np.isfinite(qs) & (qs >= 0.50)
        if ns_key in r5:
            ns = np.asarray(r5[ns_key], dtype=np.float64)
            if ns.shape == (n_grid,):
                base &= np.isfinite(ns) & (ns >= 0.80)
        if "drop_frac" in diag5:
            df = np.asarray(diag5["drop_frac"], dtype=np.float64)
            if df.shape == (n_grid,):
                base &= np.isfinite(df) & (df <= 0.06) & (df >= -0.06)
        return base
    return np.zeros(n_grid, dtype=bool)


def _mean_shift_s2_up(
    U: np.ndarray,
    sigma_deg: float = _R_STAND_MEAN_SHIFT_SIGMA_DEG,
) -> np.ndarray | None:
    """Gaussian Mean Shift mode on S^2 initialized from Weiszfeld spherical median."""
    U_arr = np.asarray(U, dtype=np.float64)
    if U_arr.ndim != 2 or U_arr.shape[1] != 3 or U_arr.shape[0] == 0:
        return None
    norms = np.linalg.norm(U_arr, axis=1)
    keep = np.isfinite(norms) & (norms > 1e-9)
    if not np.any(keep):
        return None
    U_unit = U_arr[keep] / norms[keep, None]
    m0 = np.mean(U_unit, axis=0)
    n0 = float(np.linalg.norm(m0))
    if not math.isfinite(n0) or n0 < 1e-9:
        return None
    mu = m0 / n0

    for _ in range(_R_STAND_MEDIAN_ITERS):
        dots = np.clip(U_unit @ mu, -1.0, 1.0)
        d = np.sqrt(np.maximum(2.0 * (1.0 - dots), 1e-12))
        m_new = (1.0 / d) @ U_unit
        nm = float(np.linalg.norm(m_new))
        if not math.isfinite(nm) or nm < 1e-12:
            break
        mu = m_new / nm

    sigma_rad = math.radians(float(sigma_deg))
    inv_2sig2 = 0.5 / (sigma_rad * sigma_rad)
    for _ in range(_R_STAND_MEAN_SHIFT_ITERS):
        cos_th = np.clip(U_unit @ mu, -1.0, 1.0)
        theta = np.arccos(cos_th)
        w = np.exp(-(theta * theta) * inv_2sig2)
        m_new = w @ U_unit
        nm = float(np.linalg.norm(m_new))
        if not math.isfinite(nm) or nm < 1e-12:
            break
        mu_next = m_new / nm
        if float(np.dot(mu_next, mu)) > 1.0 - 1e-14:
            mu = mu_next
            break
        mu = mu_next
    return mu


def _align_up_minimal_world(
    R_raw0: np.ndarray,
    mu_sensor: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Minimal-angle SO(3) world-frame tilt aligning R_raw0 @ mu_sensor to +Y (yaw-invariant)."""
    R0 = np.asarray(R_raw0, dtype=np.float64)
    v = R0 @ np.asarray(mu_sensor, dtype=np.float64)
    vn = float(np.linalg.norm(v))
    if not math.isfinite(vn) or vn < 1e-12:
        return R0.copy(), 0.0
    v = v / vn
    c = float(np.clip(v[1], -1.0, 1.0))
    s = float(math.hypot(float(v[0]), float(v[2])))
    if s < 1e-12:
        if c >= 0.0:
            return R0.copy(), 0.0
        R_flip = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
        return R_flip @ R0, 180.0
    kx = -float(v[2]) / s
    kz = float(v[0]) / s
    K = np.array(
        [[0.0, -kz, 0.0], [kz, 0.0, -kx], [0.0, kx, 0.0]],
        dtype=np.float64,
    )
    R_tilt = np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)
    return R_tilt @ R0, float(math.degrees(math.atan2(s, c)))


def _get_r_stand_with_meta(
    pipe: dict[str, Any],
    active_imus: list[str],
    i0: int,
    segment_mask: dict[str, np.ndarray] | None = None,
    *,
    anchor_source: str | None = None,
    score_ts: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Standing reference rotation R_stand[s] via yaw anchor i0 + S^2 Gaussian Mean Shift upright mode."""
    geom = pipe["copies"]["geom"]
    m_geom = pipe["r6"]["band_masks"]["masks"]["geom"]
    r5 = pipe.get("r5") or {}
    if score_ts is None:
        score_ts = (r5.get("stand_anchor") or {}).get("anchor_score_ts")
    dt_s = float((pipe.get("r6") or {}).get("dt_s", 0.01))
    n_min_calm = max(1, int(round(_R_STAND_MIN_CALM_S / max(dt_s, 1e-6))))
    lying_only = _is_lying_only_clip(r5)

    n_grid = 0
    for s in active_imus:
        if s in geom and "R_so3" in geom[s]:
            n_grid = int(len(geom[s]["R_so3"]))
            break
    calm_base = np.zeros(n_grid, dtype=bool) if lying_only else _build_calm_upright_mask(pipe, n_grid)

    out: dict[str, np.ndarray] = {}
    per_slot_meta: dict[str, dict[str, Any]] = {}
    for s in active_imus:
        R = np.asarray(geom[s]["R_so3"], dtype=np.float64)
        ok = np.asarray(m_geom[s]["obs_ok"], dtype=bool)
        fin = np.all(np.isfinite(R), axis=(1, 2))
        ok_fin = ok & fin

        seg_ok: np.ndarray | None = None
        stable = (segment_mask or {}).get("REFERENCE_" + s)
        if stable is not None:
            st_arr = np.asarray(stable, dtype=bool)
            if st_arr.shape == ok_fin.shape:
                seg_ok = st_arr

        j_yaw = int(np.clip(int(i0), 0, max(0, ok_fin.size - 1)))
        R_raw0: np.ndarray | None = None
        if seg_ok is not None and (not bool(seg_ok[j_yaw]) or not bool(ok_fin[j_yaw])):
            usable = ok_fin & seg_ok
            if np.any(usable):
                if score_ts is not None and len(score_ts) == ok_fin.size:
                    sc = np.asarray(score_ts, dtype=np.float64)
                    usable_sc = usable & np.isfinite(sc)
                    if np.any(usable_sc):
                        j_yaw = int(np.argmax(np.where(usable_sc, sc, -np.inf)))
                    else:
                        idx_u = np.where(usable)[0]
                        j_yaw = int(idx_u[np.argmin(np.abs(idx_u - i0))])
                else:
                    idx_u = np.where(usable)[0]
                    j_yaw = int(idx_u[np.argmin(np.abs(idx_u - i0))])
                R_raw0 = R[j_yaw].copy()

        if R_raw0 is None:
            if ok_fin.size > 0 and bool(ok_fin[j_yaw]):
                R_raw0 = R[j_yaw].copy()
            else:
                idx = np.where(ok_fin)[0]
                if idx.size == 0:
                    R_raw0 = np.eye(3, dtype=np.float64)
                else:
                    j_yaw = int(idx[np.argmin(np.abs(idx - i0))])
                    R_raw0 = R[j_yaw].copy()

        if lying_only:
            out[s] = R_raw0
            per_slot_meta[s] = {
                "yaw_idx": int(j_yaw),
                "n_calm": 0,
                "tilt_corr_deg": 0.0,
                "fallback": "lying_only_clip",
            }
            continue

        slot_calm = calm_base & ok_fin
        if seg_ok is not None:
            slot_calm = slot_calm & seg_ok
        n_calm = int(np.sum(slot_calm))
        if n_calm < n_min_calm:
            out[s] = R_raw0
            per_slot_meta[s] = {
                "yaw_idx": int(j_yaw),
                "n_calm": n_calm,
                "tilt_corr_deg": 0.0,
                "fallback": "insufficient_calm",
            }
            continue

        # Local-up unit vector in sensor frame: R_so3^T @ [0, 1, 0] == row 1 of R_so3
        mu = _mean_shift_s2_up(R[slot_calm, 1, :])
        if mu is None:
            out[s] = R_raw0
            per_slot_meta[s] = {
                "yaw_idx": int(j_yaw),
                "n_calm": n_calm,
                "tilt_corr_deg": 0.0,
                "fallback": "degenerate_u",
            }
            continue

        R_stand_s, tilt_corr_deg = _align_up_minimal_world(R_raw0, mu)
        out[s] = R_stand_s
        per_slot_meta[s] = {
            "yaw_idx": int(j_yaw),
            "n_calm": n_calm,
            "tilt_corr_deg": float(tilt_corr_deg),
            "fallback": None,
        }

    meta = {
        "anchor_source": str(anchor_source or "stand_anchor"),
        "i0": int(i0),
        "lying_only_clip": bool(lying_only),
        "method": "s2_gaussian_mean_shift",
        "sigma_deg": float(_R_STAND_MEAN_SHIFT_SIGMA_DEG),
        "n_min_calm": int(n_min_calm),
        "per_slot": per_slot_meta,
    }
    return out, meta


def _get_r_stand(
    pipe: dict[str, Any],
    active_imus: list[str],
    i0: int,
    segment_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Standing reference rotation R_stand[s] at yaw anchor i0 (R10 REFERENCE_<slot> aware)."""
    r_stand, _ = _get_r_stand_with_meta(pipe, active_imus, i0, segment_mask=segment_mask)
    return r_stand


# ---------------------------------------------------------------------------
# Internal packed problem context (shared across solver, R10, R11, R12)
# ---------------------------------------------------------------------------
def _svf_edge_sigma(ctx: dict[str, Any], p: str) -> float:
    return float(ctx["r5_hc_sigma_mps2"]) if p == "HEAD" else float(ctx["r5_int_sigma_mps2"])


def _apply_r2_global_yaw_xz(
    p_ank_xz: np.ndarray,
    p_nk_xz: np.ndarray,
    d_r2: float,
) -> np.ndarray:
    """Rotate horizontal (p_ank - p_nk) by Ry(d_r2) inside R2_LEG only."""
    if d_r2 == 0.0:
        return p_ank_xz
    vx = p_ank_xz[:, 0] - p_nk_xz[:, 0]
    vz = p_ank_xz[:, 1] - p_nk_xz[:, 1]
    c = math.cos(d_r2)
    s = math.sin(d_r2)
    out = np.empty_like(p_ank_xz)
    out[:, 0] = p_nk_xz[:, 0] + (c * vx + s * vz)
    out[:, 1] = p_nk_xz[:, 1] + (-s * vx + c * vz)
    return out


def _effective_r6_enabled(ctx: dict[str, Any]) -> bool:
    return (ctx["knee_hinge_mode"] != "off") and (ctx["r6_mode_effective"] != "off")


def _apply_r8_pins(
    ctx: dict[str, Any],
    *,
    fix_fts_foot_shift_m: float | None,
    pin_init_fl0: bool,
) -> None:
    """Apply equality pins (lb == ub == x0) consistently across solve and rebuilds."""
    if (not ctx["lock_cal_bones"]) and ctx["use_coupled_foot_shift"] and (fix_fts_foot_shift_m is not None):
        ifs = ctx["idx_map"]["bones_start"] + 9
        fs_val = float(fix_fts_foot_shift_m)
        ctx["lb"][ifs] = fs_val
        ctx["ub"][ifs] = fs_val
        ctx["x0"][ifs] = fs_val
    if pin_init_fl0:
        ifl = ctx["idx_map"]["y_floor"]
        ctx["lb"][ifl] = 0.0
        ctx["ub"][ifl] = 0.0
        ctx["x0"][ifl] = 0.0


def _extract_explicit_h_ank_m(calibrated_bones_m: dict[str, float] | None) -> float | None:
    if calibrated_bones_m is None:
        return None
    for k in ("h_ank", "ankleHeight"):
        if k in calibrated_bones_m and calibrated_bones_m[k] is not None:
            v = float(calibrated_bones_m[k])
            if np.isfinite(v) and v > 0.0:
                return v
    return None


def _blk_scale(ctx: dict[str, Any], name: str) -> float:
    bs = ctx.get("block_scales")
    if bs is None:
        return 1.0
    if name in bs:
        return float(bs[name])
    if name.startswith("SVF_") and "SVF_*" in bs:
        return float(bs["SVF_*"])
    if name.startswith("R2_LEG_") and "R2_LEG_*" in bs:
        return float(bs["R2_LEG_*"])
    if name.startswith("R3_FLOOR_") and "R3_FLOOR_*" in bs:
        return float(bs["R3_FLOOR_*"])
    if name.startswith("R6_KNEE_") and "R6_KNEE_*" in bs:
        return float(bs["R6_KNEE_*"])
    return float(bs.get("*", 1.0))


def _build_problem_context(
    pipe: dict[str, Any],
    *,
    calibrated_bones_m: dict[str, float] | None,
    knee_hinge_mode: str,
    use_chest_sag_guard: bool,
    use_bilateral_dy_coh: bool,
    use_coupled_foot_shift: bool,
    allow_coronal_bow: bool,
    r1_head_coupled: bool = False,
    r1_curved_bones: bool = False,
    vp_b4_with_dxdz: bool = True,
    fix_r3_partial_ds: bool = True,
    iso_cauchy_svf: bool = True,
    r8_drift_model: str = "linear_short",
    r8_drift_short_max_s: float = _DEFAULT_R8_DRIFT_SHORT_MAX_S,
    r8_drift_rate_prior_dpm: float = _DEFAULT_R8_DRIFT_RATE_PRIOR_DPM,
    r5_hc_sigma_mps2: float = _DEFAULT_R5_HC_SIGMA_MPS2,
    r5_int_sigma_mps2: float = _DEFAULT_R5_INT_SIGMA_MPS2,
    r2_global_yaw_mode: str = "coupled",
    r6_mode: str = "default",
    optical_tau_s: float = 0.0,
    head_optical_lead_mode: str = "head_r8",
    schedule_mode: str = "decoupled_v32",
    use_ch_rot_scale: bool = True,
    p1_iso_u_ridge_m: float | None = _DEFAULT_P1_ISO_U_RIDGE_M,
    p2a_lock_torso_tilt: bool = True,
    p2a_torso_hinge_mode: str = "pt_sag_plus_whinge",
    p2a_leg_mode: str = "p8_3d",
    p2b_r1_head_coupled: bool = False,
    gtol: float = _DEFAULT_GTOL,
    p1_min_hc_yaw_info: float = _DEFAULT_P1_MIN_HC_YAW_INFO,
    segment_mask: dict[str, np.ndarray] | None,
    init_state: dict[str, Any] | None,
) -> dict[str, Any]:
    r5 = pipe["r5"]
    r6 = pipe["r6"]
    r7 = pipe["r7"]
    pol = pipe.get("polarity", {})
    geom = pipe["copies"]["geom"]
    body_b = pipe["copies"]["body_3_5hz"]
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n_grid = len(t_grid)
    dt_s = float(r6["dt_s"])
    stand = r5["stand_anchor"]
    i0 = int(stand["i0"])
    t0_s = float(stand["t0_s"])
    y_stand_hmd_m = float(stand["y_stand_hmd_m"])

    lock_cal_bones = calibrated_bones_m is not None
    explicit_h_ank_m = _extract_explicit_h_ank_m(calibrated_bones_m)
    mode = "auto_mount" if lock_cal_bones else "fts"
    if lock_cal_bones:
        init_bones = _extract_locked_bones(calibrated_bones_m)
    else:
        # Anchor strictly to y_stand_hmd_m (ZERO 1.62 m nominal prior!)
        h0 = float(np.clip(y_stand_hmd_m, 0.90, 2.30))
        init_bones = _bones_dict_from_ratios(h0)

    # Active non-quarantined body IMUs matching R4 and R7
    r7_active = set(r7["active_imus"])
    active_imus = [
        s for s in BODY_IMUS
        if s in r7_active and not bool(pol.get(s, {}).get("quarantined", False))
        and s in geom and int(np.sum(r6["band_masks"]["masks"]["geom"][s]["obs_ok"])) >= 10
    ]
    slot_idx = {s: i for i, s in enumerate(active_imus)}
    k_imu = len(active_imus)
    has_chest = "CHEST" in slot_idx
    has_waist = "WAIST" in slot_idx
    has_hip = "HIP" in slot_idx
    has_leg_l = has_chest and has_hip and ("L_TH" in slot_idx) and ("L_SH" in slot_idx)
    has_leg_r = has_chest and has_hip and ("R_TH" in slot_idx) and ("R_SH" in slot_idx)

    # R_stand (yaw anchor at stand_anchor_clean when valid + S^2 Gaussian Mean Shift upright mode)
    i0_rstand, rstand_anchor_src, _rstand_lying, rstand_score_ts = _resolve_r_stand_anchor(pipe, n_grid, i0)
    R_stand, r_stand_meta = _get_r_stand_with_meta(
        pipe,
        active_imus,
        i0_rstand,
        segment_mask=segment_mask,
        anchor_source=rstand_anchor_src,
        score_ts=rstand_score_ts,
    )

    # Optional R10 segment mask helper (per sensor or channel boolean array over n_grid)
    def _seg_ok(key: str) -> np.ndarray:
        if segment_mask is None:
            return np.ones(n_grid, dtype=bool)
        if key in segment_mask:
            arr = np.asarray(segment_mask[key], dtype=bool)
            if arr.shape == (n_grid,):
                return arr
        return np.ones(n_grid, dtype=bool)

    m_geom = r6["band_masks"]["masks"]["geom"]
    m_body = r6["band_masks"]["masks"]["body_3_5hz"]

    # Lower-body mask over ALL clean R6 frames (NO 180-ball cap!)
    # R6 w_bal is in pose-density units (sum ~ 10-40 across 10k samples); normalize relative
    # weights so active mean == 1.0, then divide by tau_corr_samples (= 0.30 s * fs) for honest
    # statistical weight against O(1) priors while retaining EVERY clean 100 Hz frame.
    corr_n = max(1.0, _EFF_CORR_TIME_S / max(dt_s, 1e-6))

    def _norm_r6_weights(raw_w: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        out = np.zeros(n_grid, dtype=np.float64)
        nz = valid_mask & np.isfinite(raw_w) & (raw_w > 0.0)
        if not np.any(nz):
            return out
        mean_nz = float(np.mean(raw_w[nz]))
        if mean_nz <= 1e-18:
            return out
        rel = raw_w / mean_nz
        keep = nz & (rel > _MIN_W_BAL_REL)
        if not np.any(keep):
            return out
        # Preserve exact R6 pose-balance ratios; normalize kept mean to 1 / corr_n
        kept_mean = float(np.mean(rel[keep]))
        out[keep] = (rel[keep] / kept_mean) / corr_n
        return out

    if head_optical_lead_mode not in _VALID_HEAD_OPTICAL_LEAD_MODES:
        raise ValueError(f"Unknown head_optical_lead_mode: {head_optical_lead_mode!r}")

    # Resolve HEAD-only optical lead tau and 4-point spline/Slerp bracket masks
    # BEFORE idx_L / idx_H / idx_S row selection so zero unsupported bracket queries
    # enter any residual block and R1..R7 / public FK remain untouched.
    tau_h_eff = 0.0
    if head_optical_lead_mode != "off" and not bool(pipe.get("openvr_pipe_shifted", False)):
        tau_info = pipe.get("openvr_pose_lead_tau") or {}
        head_det = (tau_info.get("details") or {}).get("HEAD")
        if head_det is None or bool(head_det.get("used", True)):
            tau_h_eff = float((tau_info.get("tau_s_by_slot") or {}).get("HEAD", 0.0))

    def _shift_bracket_ok(ok_mask: np.ndarray, tau_s: float) -> np.ndarray:
        t_q_raw = t_grid + tau_s
        in_b = (t_q_raw >= t_grid[0] - 1e-9) & (t_q_raw <= t_grid[-1] + 1e-9)
        t_q = np.clip(t_q_raw, t_grid[0], t_grid[-1])
        idx_f = np.interp(t_q, t_grid, np.arange(n_grid, dtype=np.float64))
        i_fl = np.floor(idx_f).astype(np.int64)
        i_ce = np.ceil(idx_f).astype(np.int64)
        i_m1 = np.clip(i_fl - 1, 0, n_grid - 1)
        i_0 = np.clip(i_fl, 0, n_grid - 1)
        i_1 = np.clip(i_ce, 0, n_grid - 1)
        i_p2 = np.clip(i_ce + 1, 0, n_grid - 1)
        sup_ok = (
            (i_fl >= 1)
            & (i_ce <= n_grid - 2)
            & ok_mask[i_m1]
            & ok_mask[i_0]
            & ok_mask[i_1]
            & ok_mask[i_p2]
        )
        return in_b & sup_ok

    head_geom_ok_raw = np.asarray(m_geom["HEAD"]["obs_ok"], dtype=bool)
    head_dok_raw = np.asarray(m_body["HEAD"]["deriv_ok"], dtype=bool)
    r1_shift_ok_full: np.ndarray | None = None
    hc_shift_ok_full: np.ndarray | None = None
    if head_optical_lead_mode == "head_r8" and abs(tau_h_eff) >= 1e-12 and n_grid >= 4:
        r1_shift_ok_full = _shift_bracket_ok(head_geom_ok_raw, tau_h_eff)
    if head_optical_lead_mode in ("head_svf", "head_r8") and abs(tau_h_eff) >= 1e-12 and n_grid >= 4:
        hc_shift_ok_full = _shift_bracket_ok(head_dok_raw, tau_h_eff)
    head_geom_ok_eff = (head_geom_ok_raw & r1_shift_ok_full) if r1_shift_ok_full is not None else head_geom_ok_raw
    head_dok_eff = (head_dok_raw & hc_shift_ok_full) if hc_shift_ok_full is not None else head_dok_raw

    sub_lower = r6["subsystems"]["lower"]
    w_lower_raw = np.asarray(sub_lower["w_bal"], dtype=np.float64) if sub_lower["available"] else np.zeros(n_grid)
    ok_lower_base = head_geom_ok_eff & _seg_ok("HEAD")
    leg_slot_set = ("L_TH", "R_TH", "L_SH", "R_SH")
    for s in active_imus:
        if s not in leg_slot_set:
            ok_lower_base &= m_geom[s]["obs_ok"] & _seg_ok(s)
    left_leg_obs_ok = (
        m_geom["L_TH"]["obs_ok"] & m_geom["L_SH"]["obs_ok"] & _seg_ok("L_TH") & _seg_ok("L_SH")
    ) if has_leg_l else np.zeros(n_grid, dtype=bool)
    right_leg_obs_ok = (
        m_geom["R_TH"]["obs_ok"] & m_geom["R_SH"]["obs_ok"] & _seg_ok("R_TH") & _seg_ok("R_SH")
    ) if has_leg_r else np.zeros(n_grid, dtype=bool)
    if has_leg_l or has_leg_r:
        ok_lower_base &= (left_leg_obs_ok | right_leg_obs_ok)
    else:
        for s in active_imus:
            if s in leg_slot_set:
                ok_lower_base &= m_geom[s]["obs_ok"] & _seg_ok(s)
    w_lower_full = _norm_r6_weights(w_lower_raw, ok_lower_base)
    idx_L = np.where(w_lower_full > 0.0)[0]

    # Head-torso R1 mask over ALL clean R6 head frames (isolated R1_HEAD + corroborated HEAD)
    sub_head = r6["subsystems"]["head"]
    w_head_raw = np.asarray(sub_head["w_bal"], dtype=np.float64) if sub_head["available"] else np.zeros(n_grid)
    ok_head_base = (
        has_chest
        & head_geom_ok_eff
        & m_geom["CHEST"]["obs_ok"]
        & _seg_ok("HEAD")
        & _seg_ok("R1_HEAD")
        & _seg_ok("CHEST")
    )
    w_head_full = _norm_r6_weights(w_head_raw, ok_head_base) if has_chest else np.zeros(n_grid)
    idx_H = np.where(w_head_full > 0.0)[0] if has_chest else np.zeros(0, dtype=np.int64)

    # SVF body edges (strictly non-quarantined IMUs + optical HEAD-CHEST)
    svf_edges: list[tuple[str, str]] = []
    if has_chest and int(np.sum(head_dok_eff & m_body["CHEST"]["deriv_ok"])) >= 20:
        svf_edges.append(("HEAD", "CHEST"))
    for p, c in _BODY_SVF_CANDIDATES:
        if p in slot_idx and c in slot_idx:
            if (p, c) == ("CHEST", "HIP") and has_waist:
                continue
            dok = m_body[p]["deriv_ok"] & m_body[c]["deriv_ok"]
            if int(np.sum(dok)) >= 20:
                svf_edges.append((p, c))

    # SVF sample subset over ALL clean R6 svf_body frames (union with lower for legs)
    sub_svf = r6["subsystems"]["svf_body"]
    w_svf_raw = np.asarray(sub_svf["w_bal"], dtype=np.float64) if sub_svf["available"] else np.zeros(n_grid)
    w_svf_comb_raw = np.maximum(w_svf_raw, 0.5 * w_lower_raw)
    any_edge_ok = np.zeros(n_grid, dtype=bool)
    for p, c in svf_edges:
        p_dok = head_dok_eff if p == "HEAD" else m_body[p]["deriv_ok"]
        c_dok = head_dok_eff if c == "HEAD" else m_body[c]["deriv_ok"]
        edge_ok = p_dok & c_dok & _seg_ok(p) & _seg_ok(c) & _seg_ok(f"SVF_{p}_{c}")
        any_edge_ok |= edge_ok
    w_svf_eff = _norm_r6_weights(w_svf_comb_raw, any_edge_ok)
    idx_S = np.where(w_svf_eff > 0.0)[0]

    # Drift model: linear_short (1-DOF rate anchored at t0_s for T <= max_s),
    # spline_t0 (spline strictly anchored at t0_s), spline_old (legacy), or zero.
    if r8_drift_model not in _VALID_DRIFT_MODELS:
        raise ValueError(f"Unknown r8_drift_model: {r8_drift_model!r}")
    if r2_global_yaw_mode not in _VALID_R2_YAW_MODES:
        raise ValueError(f"Unknown r2_global_yaw_mode: {r2_global_yaw_mode!r}")
    if r6_mode not in _VALID_R6_MODES:
        raise ValueError(f"Unknown r6_mode: {r6_mode!r}")

    t_start = float(t_grid[0])
    t_end = float(t_grid[-1])
    dur_s = max(0.0, t_end - t_start)
    if r8_drift_model == "zero":
        eff_drift_mode = "zero"
    elif r8_drift_model == "linear_short":
        eff_drift_mode = "linear" if dur_s <= float(r8_drift_short_max_s) else "spline_t0"
    else:
        eff_drift_mode = r8_drift_model

    t_ref_drift = float(np.clip(t0_s, t_start, t_end))
    b_ref_drift = np.zeros(0, dtype=np.float64)
    if eff_drift_mode == "zero":
        knot_t = np.array([t_start, t_end], dtype=np.float64) if t_end > t_start else np.array([t_ref_drift], dtype=np.float64)
        fixed_k = 0
        free_cols = np.zeros(0, dtype=np.int64)
        b_L = np.zeros((len(idx_L), 0), dtype=np.float64)
        b_H = np.zeros((len(idx_H), 0), dtype=np.float64)
        b_S = np.zeros((len(idx_S), 0), dtype=np.float64)
    elif eff_drift_mode == "linear":
        knot_t = np.array([min(t_start, t0_s), max(t_end, t0_s)], dtype=np.float64)
        fixed_k = 0
        free_cols = np.array([0], dtype=np.int64)
        b_L = (t_grid[idx_L] - t0_s)[:, None]
        b_H = (t_grid[idx_H] - t0_s)[:, None]
        b_S = (t_grid[idx_S] - t0_s)[:, None]
    elif eff_drift_mode == "spline_t0":
        n_knots = int(np.clip(round(dur_s / _DEFAULT_DRIFT_KNOT_SPACING_S) + 1, 2, _DEFAULT_DRIFT_KNOT_MAX))
        knot_t = np.linspace(t_start, t_end, n_knots) if n_knots > 1 else np.array([t_ref_drift])
        fixed_k = int(np.argmin(np.abs(knot_t - t_ref_drift)))
        b_L_raw, free_cols = _build_spline_basis(t_grid[idx_L], knot_t, fixed_k)
        b_H_raw, _ = _build_spline_basis(t_grid[idx_H], knot_t, fixed_k)
        b_S_raw, _ = _build_spline_basis(t_grid[idx_S], knot_t, fixed_k)
        b_ref_mat, _ = _build_spline_basis(np.array([t_ref_drift], dtype=np.float64), knot_t, fixed_k)
        b_ref_drift = b_ref_mat[0].copy()
        b_L = b_L_raw - b_ref_mat
        b_H = b_H_raw - b_ref_mat
        b_S = b_S_raw - b_ref_mat
    else:
        n_knots = int(np.clip(round(dur_s / _DEFAULT_DRIFT_KNOT_SPACING_S) + 1, 2, _DEFAULT_DRIFT_KNOT_MAX))
        knot_t = np.linspace(t_start, t_end, n_knots) if n_knots > 1 else np.array([t0_s])
        fixed_k = int(np.argmin(np.abs(knot_t - t0_s)))
        b_L, free_cols = _build_spline_basis(t_grid[idx_L], knot_t, fixed_k)
        b_H, _ = _build_spline_basis(t_grid[idx_H], knot_t, fixed_k)
        b_S, _ = _build_spline_basis(t_grid[idx_S], knot_t, fixed_k)
    n_free_k = len(free_cols)

    # Precompute stand-relative geom rotations, world omegas, and unprojected body_3_5hz K_rt
    rt_L: dict[str, np.ndarray] = {}
    rt_H: dict[str, np.ndarray] = {}
    w_L: dict[str, np.ndarray] = {}
    a_S: dict[str, np.ndarray] = {}
    kt_S: dict[str, np.ndarray] = {}
    a_H_hip: np.ndarray | None = None
    kt_H_hip: np.ndarray | None = None
    hip_acc_ok_H: np.ndarray | None = None
    edge_obs_S: dict[tuple[str, str], np.ndarray] = {}
    accel_bias = pipe.get("accel_bias") or (pipe.get("r1_r4") or {}).get("accel_bias") or {}
    imu_y_bias_mps2: dict[str, float] = {}

    eye3 = np.eye(3, dtype=np.float64)
    for s in active_imus:
        R_g = geom[s]["R_so3"]
        Rt_all = np.einsum("tij,kj->tik", R_g, R_stand[s])  # R_raw @ R_stand.T
        rt_l_s = Rt_all[idx_L].copy()
        w_all = _compute_world_omega_from_so3(R_g, geom[s]["chunk_ok"], dt_s)
        w_l_s = w_all[idx_L].copy()
        if s in leg_slot_set and idx_L.size > 0:
            bad_l = ~(m_geom[s]["obs_ok"][idx_L] & np.all(np.isfinite(rt_l_s), axis=(1, 2)) & np.all(np.isfinite(w_l_s), axis=1))
            if np.any(bad_l):
                rt_l_s[bad_l] = eye3
                w_l_s[bad_l] = 0.0
        rt_L[s] = rt_l_s
        w_L[s] = w_l_s
        if idx_H.size > 0 and (s in TORSO_IMUS or s in leg_slot_set):
            rt_h_s = Rt_all[idx_H].copy()
            if s in leg_slot_set:
                bad_h = ~(m_geom[s]["obs_ok"][idx_H] & np.all(np.isfinite(rt_h_s), axis=(1, 2)))
                if np.any(bad_h):
                    rt_h_s[bad_h] = eye3
            rt_H[s] = rt_h_s

        # MANDATORY: unprojected R_lin strictly for d^2/dt^2!
        R_lin = body_b[s]["R_lin"]
        K_raw = d2_uniform_chunked(R_lin, body_b[s]["chunk_ok"], dt=dt_s)
        kt_S[s] = np.einsum("tij,kj->tik", K_raw[idx_S], R_stand[s])
        a_raw = np.asarray(body_b[s]["lin_acc"], dtype=np.float64)
        s_bias = accel_bias.get(s) if isinstance(accel_bias, dict) else None
        val_by = s_bias.get("applied_y", 0.0) if isinstance(s_bias, dict) else 0.0
        try:
            b_y_s = float(val_by)
            if not math.isfinite(b_y_s):
                b_y_s = 0.0
        except (TypeError, ValueError):
            b_y_s = 0.0
        imu_y_bias_mps2[s] = b_y_s
        a_S[s] = a_raw[idx_S].copy()
        if s == "HIP" and idx_H.size > 0:
            kt_H_hip = np.einsum("tij,kj->tik", K_raw[idx_H], R_stand[s])
            a_H_hip = a_raw[idx_H]
            hip_acc_ok_H = np.asarray(m_body[s]["deriv_ok"][idx_H] & _seg_ok(s)[idx_H], dtype=bool)

    # Optical HEAD data (tau_h_eff and r1_shift_ok_full/hc_shift_ok_full resolved before row selection)
    p_hmd_L = np.asarray(geom["HEAD"]["pos_xyz_m"], dtype=np.float64)[idx_L]
    R_hmd_L = geom["HEAD"]["R_so3"][idx_L]
    p_hmd_H = np.asarray(geom["HEAD"]["pos_xyz_m"], dtype=np.float64)[idx_H]
    R_hmd_H = geom["HEAD"]["R_so3"][idx_H]
    r8_hc_tau_s = 0.0
    r8_r1_tau_s = 0.0
    r8_hmd_oob_H = np.zeros(len(idx_H), dtype=bool)
    hc_shift_ok_S: np.ndarray | None = None

    if r1_shift_ok_full is not None:
        r8_r1_tau_s = tau_h_eff
        p_hmd_full = np.asarray(geom["HEAD"]["pos_xyz_m"], dtype=np.float64)
        R_hmd_full = np.asarray(geom["HEAD"]["R_so3"], dtype=np.float64)
        if len(idx_H) > 0:
            t_q_H = np.clip(t_grid[idx_H] + tau_h_eff, t_grid[0], t_grid[-1])
            p_hmd_H = np.column_stack([_nan_safe_spline_interp(t_grid, p_hmd_full[:, j], t_q_H) for j in range(3)])
            R_hmd_H = _nan_safe_slerp_mat3(t_grid, R_hmd_full, t_q_H)
            r8_hmd_oob_H = (
                (~r1_shift_ok_full[idx_H])
                | (~np.all(np.isfinite(p_hmd_H), axis=1))
                | (~np.all(np.isfinite(R_hmd_H), axis=(1, 2)))
            )
            if np.any(r8_hmd_oob_H):
                p_hmd_H = p_hmd_H.copy()
                p_hmd_H[r8_hmd_oob_H] = 0.0
                R_hmd_H = R_hmd_H.copy()
                R_hmd_H[r8_hmd_oob_H] = eye3
        if len(idx_L) > 0:
            t_q_L = np.clip(t_grid[idx_L] + tau_h_eff, t_grid[0], t_grid[-1])
            p_hmd_L_s = np.column_stack([_nan_safe_spline_interp(t_grid, p_hmd_full[:, j], t_q_L) for j in range(3)])
            R_hmd_L_s = _nan_safe_slerp_mat3(t_grid, R_hmd_full, t_q_L)
            bad_l_h = (
                (~r1_shift_ok_full[idx_L])
                | (~np.all(np.isfinite(p_hmd_L_s), axis=1))
                | (~np.all(np.isfinite(R_hmd_L_s), axis=(1, 2)))
            )
            if np.any(bad_l_h):
                p_hmd_L_s[bad_l_h] = 0.0
                R_hmd_L_s[bad_l_h] = eye3
            p_hmd_L = p_hmd_L_s
            R_hmd_L = R_hmd_L_s

    if ("HEAD", "CHEST") in svf_edges:
        R_lin_hmd = body_b["HEAD"]["R_lin"]
        K_hmd_raw = d2_uniform_chunked(R_lin_hmd, body_b["HEAD"]["chunk_ok"], dt=dt_s)
        a_hmd_raw = np.asarray(body_b["HEAD"]["lin_acc"], dtype=np.float64)
        if hc_shift_ok_full is not None and len(idx_S) > 0:
            r8_hc_tau_s = tau_h_eff
            t_q_S = np.clip(t_grid[idx_S] + tau_h_eff, t_grid[0], t_grid[-1])
            a_h_shift = np.empty((len(idx_S), 3), dtype=np.float64)
            for j in range(3):
                a_h_shift[:, j] = _nan_safe_spline_interp(t_grid, a_hmd_raw[:, j], t_q_S)
            K_h_shift = np.empty((len(idx_S), 3, 3), dtype=np.float64)
            for j in range(3):
                for l in range(3):
                    K_h_shift[:, j, l] = _nan_safe_spline_interp(t_grid, K_hmd_raw[:, j, l], t_q_S)
            fin_ok = np.all(np.isfinite(a_h_shift), axis=1) & np.all(np.isfinite(K_h_shift), axis=(1, 2))
            hc_shift_ok_S = hc_shift_ok_full[idx_S] & fin_ok
            if np.any(~fin_ok):
                a_h_shift[~fin_ok] = 0.0
                K_h_shift[~fin_ok] = 0.0
            kt_S["HEAD"] = K_h_shift
            a_S["HEAD"] = a_h_shift
        else:
            kt_S["HEAD"] = K_hmd_raw[idx_S]
            a_S["HEAD"] = a_hmd_raw[idx_S].copy()

    for p, c in svf_edges:
        edge_obs_S[(p, c)] = (
            m_body[p]["deriv_ok"][idx_S]
            & m_body[c]["deriv_ok"][idx_S]
            & _seg_ok(p)[idx_S]
            & _seg_ok(c)[idx_S]
            & _seg_ok(f"SVF_{p}_{c}")[idx_S]
        )
    if ("HEAD", "CHEST") in edge_obs_S and hc_shift_ok_S is not None:
        edge_obs_S[("HEAD", "CHEST")] = edge_obs_S[("HEAD", "CHEST")] & hc_shift_ok_S
    if ("HEAD", "CHEST") in edge_obs_S and "HEAD" in geom and len(idx_S) > 0:
        p_hd_s = np.asarray(geom["HEAD"]["pos_xyz_m"], dtype=np.float64)[idx_S]
        hd_fin = np.all(np.isfinite(p_hd_s), axis=1)
        hand_near = np.zeros(len(idx_S), dtype=bool)
        for h_slot in ("L_CTRL", "R_CTRL"):
            if h_slot not in geom:
                continue
            h_d = geom[h_slot]
            p_hs_full = np.asarray(h_d.get("pos_xyz_m", np.zeros((0, 3))), dtype=np.float64)
            if p_hs_full.shape != (n_grid, 3):
                continue
            p_hs_s = p_hs_full[idx_S]
            h_obs_full = h_d.get("observed_mask")
            if h_obs_full is not None and len(h_obs_full) == n_grid:
                h_obs = np.asarray(h_obs_full, dtype=bool)[idx_S]
            else:
                h_obs = np.ones(len(idx_S), dtype=bool)
            ok_pair = hd_fin & h_obs & np.all(np.isfinite(p_hs_s), axis=1)
            if np.any(ok_pair):
                dist = np.linalg.norm(p_hs_s[ok_pair] - p_hd_s[ok_pair], axis=1)
                near_idx = np.flatnonzero(ok_pair)[dist < 0.25]
                hand_near[near_idx] = True
        if np.any(hand_near):
            edge_obs_S[("HEAD", "CHEST")] = edge_obs_S[("HEAD", "CHEST")] & (~hand_near)

    # Regime weights on idx_L (clipped [0, 1])
    t_L = t_grid[idx_L]
    w_L_bal = w_lower_full[idx_L]
    sqrt_wL = np.sqrt(np.maximum(w_L_bal, 0.0))
    w_H_bal = w_head_full[idx_H]
    sqrt_wH = np.sqrt(np.maximum(w_H_bal, 0.0))
    w_S_bal = w_svf_eff[idx_S]
    sqrt_wS = np.sqrt(np.maximum(w_S_bal, 0.0))
    # Uniform dynamic SVF weights for Block 1 (eliminates static-bend w_bal blowup)
    w_S_unif = np.full(len(idx_S), 1.0 / corr_n, dtype=np.float64)
    sqrt_wS_unif = np.sqrt(w_S_unif)

    non_seated_L = np.clip(np.asarray(r5["non_seated_w"], dtype=np.float64)[idx_L], 0.0, 1.0)
    planted_L_L = np.clip(np.asarray(r5["planted_L_w"], dtype=np.float64)[idx_L], 0.0, 1.0) * non_seated_L
    planted_R_L = np.clip(np.asarray(r5["planted_R_w"], dtype=np.float64)[idx_L], 0.0, 1.0) * non_seated_L
    walk_swing_L = np.clip(np.asarray(r5["walk_swing_w"], dtype=np.float64)[idx_L], 0.0, 1.0)
    bend_exc_L = np.clip(np.asarray(r5.get("bend_exc_w", np.zeros(n_grid)), dtype=np.float64)[idx_L], 0.0, 1.0)
    chest_sag_guard_L = np.clip(np.asarray(r5["chest_sag_guard_w"], dtype=np.float64)[idx_L], 0.0, 1.0)
    # Clean sit/lie/chair/couch/kneel-aware posture gates strictly for Pass 2A torso priors
    # (PT_sag, PT_whinge, PT_qlean). Legacy non_seated_L / planted_* stay untouched for Pass 2B.
    non_seated_clean_L = np.clip(
        np.asarray(r5.get("non_seated_clean_w", r5["non_seated_w"]), dtype=np.float64)[idx_L],
        0.0,
        1.0,
    )
    bend_exc_clean_L = np.clip(
        np.asarray(r5.get("bend_exc_clean_w", r5.get("bend_exc_w", np.zeros(n_grid))), dtype=np.float64)[idx_L],
        0.0,
        1.0,
    )
    chest_sag_guard_clean_L = np.clip(
        np.asarray(r5.get("chest_sag_guard_clean_w", r5["chest_sag_guard_w"]), dtype=np.float64)[idx_L],
        0.0,
        1.0,
    )

    # Channel masks for R10 isolation + per-leg sensor availability (KNEE_L/R decoupled from LEG_L/R!)
    leg_L_obs_L = left_leg_obs_ok[idx_L] if has_leg_l else np.zeros(len(idx_L), dtype=bool)
    leg_R_obs_L = right_leg_obs_ok[idx_L] if has_leg_r else np.zeros(len(idx_L), dtype=bool)
    leg_L_mask = _seg_ok("LEG_L")[idx_L] & leg_L_obs_L
    leg_R_mask = _seg_ok("LEG_R")[idx_L] & leg_R_obs_L
    pivot_L_mask = _seg_ok("R2_LEG_L")[idx_L]
    pivot_R_mask = _seg_ok("R2_LEG_R")[idx_L]
    floor_L_mask = leg_L_mask & _seg_ok("R3_FLOOR_L")[idx_L]
    floor_R_mask = leg_R_mask & _seg_ok("R3_FLOOR_R")[idx_L]
    knee_L_mask = _seg_ok("KNEE_L")[idx_L] & leg_L_obs_L
    knee_R_mask = _seg_ok("KNEE_R")[idx_L] & leg_R_obs_L

    # Rate-invariant symmetric per-leg walking check for r6_mode="walk_preferred"
    dt_eff = float(np.median(np.diff(t_grid))) if n_grid >= 2 else float(dt_s)
    m_walk_w = (walk_swing_L >= 0.25) & (w_L_bal > 0.0)
    r6_walk_s_L = float(np.sum(m_walk_w & knee_L_mask)) * dt_eff if has_leg_l else 0.0
    r6_walk_s_R = float(np.sum(m_walk_w & knee_R_mask)) * dt_eff if has_leg_r else 0.0
    if r6_mode == "walk_preferred":
        has_any_leg = bool(has_leg_l or has_leg_r)
        ok_L = (not has_leg_l) or (r6_walk_s_L >= _R6_WALK_PREF_MIN_S)
        ok_R = (not has_leg_r) or (r6_walk_s_R >= _R6_WALK_PREF_MIN_S)
        r6_mode_effective = "walk_only" if (has_any_leg and ok_L and ok_R) else "default"
    else:
        r6_mode_effective = str(r6_mode)

    # Stance episodes for VarPro horizontal pivots c_{L,R}_xz (per-leg guarded so single-leg dropout splits cleanly)
    pl_L_ep_in = np.where(leg_L_mask, planted_L_L, 0.0)
    pl_R_ep_in = np.where(leg_R_mask, planted_R_L, 0.0)
    ep_L, n_ep_L = _compute_stance_episodes(pl_L_ep_in * pivot_L_mask, t_L) if has_leg_l else (np.zeros(0, np.int64), 0)
    ep_R, n_ep_R = _compute_stance_episodes(pl_R_ep_in * pivot_R_mask, t_L) if has_leg_r else (np.zeros(0, np.int64), 0)
    # Head-neck R1 episodes: require planted & non-seated & low HMD horizontal drift,
    # and cap episode duration to 3.0 s so walking/steps/sitting never poison R1_HEAD.
    head_dbl_eps: list[np.ndarray] = []
    if idx_H.size > 0:
        t_H = t_grid[idx_H]
        ns_H = np.clip(np.asarray(r5["non_seated_w"], dtype=np.float64)[idx_H], 0.0, 1.0)
        pl_L_H = np.clip(np.asarray(r5["planted_L_w"], dtype=np.float64)[idx_H], 0.0, 1.0)
        pl_R_H = np.clip(np.asarray(r5["planted_R_w"], dtype=np.float64)[idx_H], 0.0, 1.0)
        pl_H = np.maximum(pl_L_H, pl_R_H)
        v_xz_H = np.abs(np.asarray(r5["diagnostics"]["v_xz_mps"], dtype=np.float64)[idx_H])
        v_xz_H = np.where(np.isfinite(v_xz_H), v_xz_H, 0.0)
        v_y_raw = np.asarray(r5["diagnostics"]["v_y_mps"], dtype=np.float64)[idx_H]
        v_y_fin = np.isfinite(v_y_raw)
        v_y_H = np.where(v_y_fin, np.abs(v_y_raw), np.inf)
        drop_raw = np.asarray(r5["diagnostics"].get("drop_frac", np.zeros(n_grid)), dtype=np.float64)[idx_H]
        drop_fin = np.isfinite(drop_raw)
        drop_H = np.where(drop_fin, drop_raw, np.inf)
        h_base = (ns_H > 0.5) & (pl_H > 0.5) & (v_xz_H < 0.35) & (~r8_hmd_oob_H)
        # Keep R1_HEAD consistent with XZ-only moving_pelvis by excluding vertical knee-squat drops.
        h_upright = h_base & v_y_fin & (v_y_H < 0.25) & drop_fin & (drop_H < 0.09)
        h_ok = h_upright if int(np.sum(h_upright)) >= 30 else h_base
        raw_ep_H, raw_n_H = _compute_stance_episodes(h_ok.astype(np.float64), t_H, thresh=0.5, max_gap_s=0.30)
        # Split long continuous head episodes into <= 3.0 s windows (matches CalibCoresets headEpGroups)
        head_ep = np.full(len(idx_H), -1, dtype=np.int64)
        cur_ep = 0
        for e0 in range(raw_n_H):
            sel = np.where(raw_ep_H == e0)[0]
            if sel.size < 5:
                continue
            t_start_e = float(t_H[sel[0]])
            for k_i in sel:
                if (float(t_H[k_i]) - t_start_e) > 3.0:
                    cur_ep += 1
                    t_start_e = float(t_H[k_i])
                head_ep[k_i] = cur_ep
            cur_ep += 1
        n_ep_H = cur_ep
        # Precompute episodes eligible for double-planted leg-estimated pelvis displacement:
        # require BOTH legs obs_ok + unmasked on every row of the episode AND >= 80% double-planted.
        if has_leg_l and has_leg_r and n_ep_H > 0:
            both_legs_ok_H = (
                left_leg_obs_ok[idx_H]
                & right_leg_obs_ok[idx_H]
                & _seg_ok("LEG_L")[idx_H]
                & _seg_ok("LEG_R")[idx_H]
            )
            dbl_pl_H = (pl_L_H > 0.5) & (pl_R_H > 0.5)
            for e_i in range(n_ep_H):
                all_e = np.where(head_ep == e_i)[0]
                if all_e.size >= 5 and bool(np.all(both_legs_ok_H[all_e])):
                    if int(np.sum(dbl_pl_H[all_e])) >= 0.8 * all_e.size:
                        head_dbl_eps.append(all_e)
    else:
        head_ep, n_ep_H = np.zeros(0, np.int64), 0

    # HMD speeds for live v2-matching R2/R3 noise sigmas
    d5 = r5["diagnostics"]
    v_xz_L = np.abs(np.asarray(d5["v_xz_mps"], dtype=np.float64)[idx_L])
    v_y_L = np.abs(np.asarray(d5["v_y_mps"], dtype=np.float64)[idx_L])
    v_xz_L = np.where(np.isfinite(v_xz_L), v_xz_L, 0.0)
    v_y_L = np.where(np.isfinite(v_y_L), v_y_L, 0.0)
    tau_lag_s = 0.012
    s_single = _sigmoid((0.55 - np.minimum(pl_L_ep_in, pl_R_ep_in)) / 0.06) if (has_leg_l and has_leg_r) else np.ones(len(idx_L))
    sin_l = np.where(leg_L_mask, np.sqrt(np.maximum(0.0, 1.0 - np.clip(rt_L["L_SH"][:, 1, 1], -1.0, 1.0) ** 2)), 0.0) if "L_SH" in rt_L else np.zeros(len(idx_L))
    sin_r = np.where(leg_R_mask, np.sqrt(np.maximum(0.0, 1.0 - np.clip(rt_L["R_SH"][:, 1, 1], -1.0, 1.0) ** 2)), 0.0) if "R_SH" in rt_L else np.zeros(len(idx_L))
    sp_sum = pl_L_ep_in + pl_R_ep_in
    sin_sh = np.where(sp_sum > 1e-6, (pl_L_ep_in * sin_l + pl_R_ep_in * sin_r) / np.maximum(sp_sum, 1e-6), np.maximum(sin_l, sin_r))
    base_r2 = _DEFAULT_BASE_R2_M
    base_r3 = 0.013 if has_waist else 0.015
    sin_th_l = np.where(leg_L_mask, np.sqrt(np.maximum(0.0, 1.0 - np.clip(rt_L["L_TH"][:, 1, 1], -1.0, 1.0) ** 2)), 0.0) if "L_TH" in rt_L else np.zeros(len(idx_L))
    sin_th_r = np.where(leg_R_mask, np.sqrt(np.maximum(0.0, 1.0 - np.clip(rt_L["R_TH"][:, 1, 1], -1.0, 1.0) ** 2)), 0.0) if "R_TH" in rt_L else np.zeros(len(idx_L))
    sin_th_max_L = np.maximum(sin_th_l, sin_th_r)
    sgl_var = (0.040 * s_single) ** 2 + (0.080 * sin_sh * s_single) ** 2
    flex_var = (0.030 * sin_sh) ** 2 + (0.030 * sin_th_max_L) ** 2
    sigma_r2_L = np.sqrt(base_r2 ** 2 + (tau_lag_s * v_xz_L) ** 2 + sgl_var + flex_var)
    sigma_r3_L = np.sqrt(base_r3 ** 2 + (tau_lag_s * v_y_L) ** 2)
    sigma_r3_com_L = np.sqrt(sigma_r3_L ** 2 + (_DEFAULT_R3_COM_SINTH * sin_th_max_L) ** 2)
    sigma_r3_diff_L = np.sqrt(sigma_r3_L ** 2 + (_DEFAULT_R3_DIFF_SINTH * sin_th_max_L) ** 2)

    # State vector layout (clean, contiguous, deterministic for R11 & R12)
    # Free bone params only in FTS mode (lock_cal_bones=False)
    idx_map: dict[str, Any] = {}
    ptr = 0
    if not lock_cal_bones:
        # [l_head, l_neck, l_spine, d_spl, l_hip, w_hip, l_th, l_ti, h_ank] (+ optional foot_shift)
        idx_map["bones_start"] = ptr
        n_b = 9 + (1 if use_coupled_foot_shift else 0)
        ptr += n_b
        idx_map["n_bones"] = n_b
    else:
        idx_map["bones_start"] = -1
        idx_map["n_bones"] = 0

    idx_map["y_floor"] = ptr
    ptr += 1
    idx_map["psi0"] = ptr
    ptr += 1
    if not has_waist:
        idx_map["w6t"] = -1  # flex_w68: parameter-free missing-waist curve (zero w6t param/bounds/prior)
    else:
        idx_map["w6t"] = -1
    if allow_coronal_bow:
        idx_map["coronal_bow_rad"] = ptr
        ptr += 1
    else:
        idx_map["coronal_bow_rad"] = -1
    if r2_global_yaw_mode in ("decouple_free", "decouple_soft"):
        idx_map["d_r2"] = ptr
        ptr += 1
    else:
        idx_map["d_r2"] = -1

    idx_map["phi_start"] = ptr
    ptr += k_imu
    idx_map["dy_start"] = ptr
    ptr += k_imu
    idx_map["dxz_start"] = ptr
    ptr += 2 * k_imu

    idx_map["u_start"] = ptr
    u_slices: dict[tuple[str, str], tuple[int, int]] = {}
    for p, c in svf_edges:
        nv = 1 if p == "HEAD" else 2
        u_slices[(p, c)] = (ptr, ptr + 3 * nv)
        ptr += 3 * nv
    idx_map["u_end"] = ptr
    idx_map["u_slices"] = u_slices

    idx_map["drift_start"] = ptr
    ptr += k_imu * n_free_k
    idx_map["drift_end"] = ptr
    n_params = ptr

    # Parameter bounds
    lb = np.full(n_params, -1e6, dtype=np.float64)
    ub = np.full(n_params, +1e6, dtype=np.float64)
    if not lock_cal_bones:
        bs = idx_map["bones_start"]
        lb[bs:bs + 9] = [0.02, 0.03, 0.25, _DEFAULT_D_SP_M, _DEFAULT_L_HP_M, _HIPS_WIDTH_MIN_M, 0.20, 0.18, _DEFAULT_H_AK_M]
        ub[bs:bs + 9] = [0.25, 0.16, 0.85, _DEFAULT_D_SP_M, _DEFAULT_L_HP_M, _HIPS_WIDTH_MAX_M, 0.60, 0.56, _DEFAULT_H_AK_M]
        if use_coupled_foot_shift:
            lb[bs + 9] = -0.10
            ub[bs + 9] = +0.02

    # y_floor completely free over generous physical range (never biased to 0 or 1.62 m!)
    lb[idx_map["y_floor"]] = y_stand_hmd_m - 3.5
    ub[idx_map["y_floor"]] = y_stand_hmd_m + 1.5
    lb[idx_map["psi0"]] = -20.0
    ub[idx_map["psi0"]] = +20.0
    if idx_map["coronal_bow_rad"] >= 0:
        lim_b = 8.0 * _DEG2RAD
        lb[idx_map["coronal_bow_rad"]] = -lim_b
        ub[idx_map["coronal_bow_rad"]] = +lim_b
    if idx_map["d_r2"] >= 0:
        lb[idx_map["d_r2"]] = -_DEFAULT_R2_BOUND_RAD
        ub[idx_map["d_r2"]] = +_DEFAULT_R2_BOUND_RAD

    for i, s in enumerate(active_imus):
        lim_dxz = 0.05 if (s == "HIP" and not has_waist) else 0.175
        lb[idx_map["dxz_start"] + 2 * i:idx_map["dxz_start"] + 2 * i + 2] = -lim_dxz
        ub[idx_map["dxz_start"] + 2 * i:idx_map["dxz_start"] + 2 * i + 2] = +lim_dxz

    # Strap levers completely unconstrained laterally (zero u_c.x prior bias!)
    lb[idx_map["u_start"]:idx_map["u_end"]] = -0.45
    ub[idx_map["u_start"]:idx_map["u_end"]] = +0.45

    # Physical drift bounds matching live v2 (or rate bound for linear mode)
    if eff_drift_mode == "linear":
        lim_r = min(0.5, max(0.005, 10.0 * float(r8_drift_rate_prior_dpm) / 60.0)) * _DEG2RAD
        for i in range(k_imu):
            base = idx_map["drift_start"] + i * n_free_k
            lb[base] = -lim_r
            ub[base] = +lim_r
    elif eff_drift_mode == "spline_t0":
        for i in range(k_imu):
            base = idx_map["drift_start"] + i * n_free_k
            for c, k_idx in enumerate(free_cols):
                dt_k = abs(float(knot_t[k_idx]) - t_ref_drift)
                lim_d = min(_DEFAULT_R8_DRIFT_BOUND_RAD, (12.0 + 18.0 * (dt_k / 60.0)) * _DEG2RAD)
                lb[base + c] = -lim_d
                ub[base + c] = +lim_d
    elif n_free_k > 0:
        t_fixed = float(knot_t[fixed_k])
        for i in range(k_imu):
            base = idx_map["drift_start"] + i * n_free_k
            for c, k_idx in enumerate(free_cols):
                dt_k = abs(float(knot_t[k_idx]) - t_fixed)
                lim_d = min(_DEFAULT_R8_DRIFT_BOUND_RAD, (12.0 + 18.0 * (dt_k / 60.0)) * _DEG2RAD)
                lb[base + c] = -lim_d
                ub[base + c] = +lim_d

    # Anatomical cold u priors (strictly zero u_c.x lateral bias for shins!)
    u_prior_vec = np.zeros(idx_map["u_end"] - idx_map["u_start"], dtype=np.float64)
    u_off = 0
    for edge in svf_edges:
        up, uc = _build_anat_u_prior(edge, init_bones)
        if edge[0] == "HEAD":
            u_prior_vec[u_off:u_off + 3] = np.clip(uc, -0.449, 0.449)
            u_off += 3
        else:
            u_prior_vec[u_off:u_off + 3] = np.clip(up, -0.449, 0.449)
            u_prior_vec[u_off + 3:u_off + 6] = np.clip(uc, -0.449, 0.449)
            u_off += 6

    # Initial state x0 from R7 (or init_state hook for R11 flip-escape re-polish)
    x0 = np.zeros(n_params, dtype=np.float64)
    if not lock_cal_bones:
        bs = idx_map["bones_start"]
        l_sp0 = init_bones["upperChestLength"] + init_bones["chestLength"] + init_bones["waistLength"]
        l_ll0 = init_bones["lowerLegLength"]
        h_ank0 = _DEFAULT_H_AK_M
        l_ti0 = max(0.05, l_ll0 - h_ank0)
        x0[bs:bs + 9] = [
            init_bones["headShift"],
            init_bones["neckLength"],
            l_sp0,
            _DEFAULT_D_SP_M,
            _DEFAULT_L_HP_M,
            float(np.clip(init_bones["hipsWidth"], _HIPS_WIDTH_MIN_M, _HIPS_WIDTH_MAX_M)),
            init_bones["upperLegLength"],
            l_ti0,
            h_ank0,
        ]
        if use_coupled_foot_shift:
            x0[bs + 9] = _DEFAULT_FOOT_SHIFT_M
        h_init = float(init_bones["neckLength"] + l_sp0 + _DEFAULT_L_HP_M + init_bones["upperLegLength"] + l_ti0 + h_ank0)
    else:
        h_init = _eye_height_from_bones(init_bones)

    # Free y_floor initialized from standing headset minus initial stature (not 1.62 m!)
    x0[idx_map["y_floor"]] = float(np.clip(y_stand_hmd_m - h_init, lb[idx_map["y_floor"]] + 0.1, ub[idx_map["y_floor"]] - 0.1))
    psi0_init = float(r7["psi_body0_rad"])
    x0[idx_map["psi0"]] = psi0_init
    for i, s in enumerate(active_imus):
        x0[idx_map["phi_start"] + i] = float(r7["phi_init_rad"].get(s, 0.0))
        x0[idx_map["dy_start"] + i] = 0.0
    x0[idx_map["u_start"]:idx_map["u_end"]] = u_prior_vec

    # Override from init_state (for R11 basin-escape re-polish)
    if init_state is not None:
        if "state_vector" in init_state and len(init_state["state_vector"]) == n_params:
            x0 = np.asarray(init_state["state_vector"], dtype=np.float64).copy()
        else:
            if "y_floor_m" in init_state:
                x0[idx_map["y_floor"]] = float(init_state["y_floor_m"])
            if "psi_body0_rad" in init_state:
                x0[idx_map["psi0"]] = float(init_state["psi_body0_rad"])
            phi_in = init_state.get("phi_rad", {})
            dy_in = init_state.get("dy_rad", {})
            dxz_in = init_state.get("dxz_rad", {})
            for i, s in enumerate(active_imus):
                if s in phi_in:
                    x0[idx_map["phi_start"] + i] = float(phi_in[s])
                if s in dy_in:
                    x0[idx_map["dy_start"] + i] = float(dy_in[s])
                if s in dxz_in:
                    x0[idx_map["dxz_start"] + 2 * i:idx_map["dxz_start"] + 2 * i + 2] = np.asarray(dxz_in[s], dtype=np.float64)[:2]
    x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)

    # Prior sigma tables (matching live v2 CalibMapResiduals.kt)
    sig_dy = np.array([0.31 if s in ("L_TH", "R_TH", "L_SH", "R_SH") else 0.21 for s in active_imus])
    sig_dx = np.array([0.010 if (s == "HIP" and not has_waist) else (0.014 if s in ("L_TH", "R_TH", "L_SH", "R_SH") else 0.022) for s in active_imus])
    sig_dz = np.array([0.010 if (s == "HIP" and not has_waist) else 0.022 for s in active_imus])

    # Frozen outer-loop weights (initialized neutral, refreshed between Stage A and B)
    mL = len(idx_L)
    mH = len(idx_H)
    if eff_drift_mode == "spline_t0":
        seg_low_info, seg_info_frac = _compute_r8_seg_low_info(knot_t, t_grid[idx_S], a_S, active_imus)
    else:
        seg_low_info = np.zeros(0, dtype=bool)
        seg_info_frac = np.zeros(0, dtype=np.float64)
    # Precompute dedicated full-band 4.5 Hz butter2x2 rigid-body pelvis-thigh arrays
    # for bilateral 10-DOF Beaton-Tukey hipsWidth (FTS only; leaves strap_4_2hz
    # untouched for all other edges and Stage R12).
    strap_whp_data: dict[str, Any] | None = None
    geom_b = (pipe.get("copies") or {}).get("geom")
    strap_b = (pipe.get("copies") or {}).get("strap_4_2hz")
    m_strap = ((r6.get("band_masks") or {}).get("masks") or {}).get("strap_4_2hz")
    if (
        (not lock_cal_bones)
        and (geom_b is not None or strap_b is not None)
        and m_strap is not None
        and len(idx_S) > 0
        and ("HIP" in R_stand)
        and ("L_TH" in R_stand)
        and ("R_TH" in R_stand)
        and (("HIP", "L_TH") in edge_obs_S)
        and (("HIP", "R_TH") in edge_obs_S)
    ):
        sw_a: dict[str, np.ndarray] = {}
        sw_kt: dict[str, np.ndarray] = {}
        sw_dok: dict[str, np.ndarray] = {}
        use_geom = geom_b is not None and all(
            (s in geom_b) and ("R_lin" in geom_b[s]) and ("lin_acc" in geom_b[s]) and ("chunk_ok" in geom_b[s])
            for s in ("HIP", "L_TH", "R_TH")
        )
        if use_geom:
            sos_whp = _build_band_sos("butter2x2", _HIPS_WIDTH_LP_HZ, 1.0 / dt_s)
            for s in ("HIP", "L_TH", "R_TH"):
                if s not in m_strap:
                    sw_a = {}
                    break
                R_in = np.asarray(geom_b[s]["R_lin"], dtype=np.float64)
                a_in = np.asarray(geom_b[s]["lin_acc"], dtype=np.float64)
                cok = np.asarray(geom_b[s]["chunk_ok"], dtype=bool)
                n_all = len(a_in)
                packed = np.concatenate([R_in.reshape(n_all, 9), a_in], axis=1)
                pf = _apply_sos_chunked(packed, cok, sos_whp, _HIPS_WIDTH_LP_HZ)
                K_st = d2_uniform_chunked(pf[:, :9].reshape(n_all, 3, 3), cok, dt=dt_s)
                a_f_S = pf[idx_S, 9:12].copy()
                kt_S_s = np.einsum("tij,kj->tik", K_st[idx_S], R_stand[s])
                dok_s = (
                    np.asarray(m_strap[s]["deriv_ok"][idx_S], dtype=bool)
                    & cok[idx_S]
                    & np.all(np.isfinite(a_f_S), axis=1)
                    & np.all(np.isfinite(kt_S_s), axis=(1, 2))
                )
                sw_kt[s] = kt_S_s
                sw_a[s] = a_f_S
                sw_dok[s] = dok_s
            if sw_a:
                strap_whp_data = {
                    "a_S": sw_a,
                    "kt_S": sw_kt,
                    "deriv_ok_S": sw_dok,
                    "source": "whp_4dof_T2_45_100",
                }
        elif strap_b is not None:
            for s in ("HIP", "L_TH", "R_TH"):
                if s not in strap_b or s not in m_strap:
                    sw_a = {}
                    break
                K_st = d2_uniform_chunked(strap_b[s]["R_lin"], strap_b[s]["chunk_ok"], dt=dt_s)
                sw_kt[s] = np.einsum("tij,kj->tik", K_st[idx_S], R_stand[s])
                sw_a[s] = np.asarray(strap_b[s]["lin_acc"], dtype=np.float64)[idx_S].copy()
                sw_dok[s] = np.asarray(m_strap[s]["deriv_ok"][idx_S], dtype=bool)
            if sw_a:
                strap_whp_data = {"a_S": sw_a, "kt_S": sw_kt, "deriv_ok_S": sw_dok, "source": "strap_4_2hz_score"}

    ctx: dict[str, Any] = {
        "mode": mode,
        "strap_whp_data": strap_whp_data,
        "lock_cal_bones": lock_cal_bones,
        "explicit_h_ank_m": explicit_h_ank_m,
        "init_bones": init_bones,
        "y_stand_hmd_m": y_stand_hmd_m,
        "psi0_init": psi0_init,
        "t_grid_s": t_grid,
        "dt_s": dt_s,
        "t0_s": t0_s,
        "i0": i0,
        "active_imus": active_imus,
        "slot_idx": slot_idx,
        "k_imu": k_imu,
        "has_chest": has_chest,
        "has_waist": has_waist,
        "has_hip": has_hip,
        "has_leg_l": has_leg_l,
        "has_leg_r": has_leg_r,
        "R_stand": R_stand,
        "r_stand_meta": r_stand_meta,
        "geom_knee": {s: geom[s] for s in ("L_TH", "R_TH", "L_SH", "R_SH") if s in geom},
        "idx_L": idx_L,
        "idx_H": idx_H,
        "idx_S": idx_S,
        "t_L": t_L,
        "t_H": t_grid[idx_H],
        "t_S": t_grid[idx_S],
        "mL": mL,
        "mH": mH,
        "mS": len(idx_S),
        "rt_L": rt_L,
        "rt_H": rt_H,
        "w_L": w_L,
        "a_S": a_S,
        "kt_S": kt_S,
        "svf_edges": svf_edges,
        "edge_obs_S": edge_obs_S,
        "p_hmd_L": p_hmd_L,
        "R_hmd_L": R_hmd_L,
        "p_hmd_H": p_hmd_H,
        "R_hmd_H": R_hmd_H,
        "w_L_bal": w_L_bal,
        "sqrt_wL": sqrt_wL,
        "w_L_bal_orig": w_L_bal,
        "sqrt_wL_orig": sqrt_wL,
        "corr_n": float(corr_n),
        "w_H_bal": w_H_bal,
        "sqrt_wH": sqrt_wH,
        "w_S_bal": w_S_bal,
        "sqrt_wS": sqrt_wS,
        "w_S_bal_orig": w_S_bal,
        "sqrt_wS_orig": sqrt_wS,
        "w_S_unif": w_S_unif,
        "sqrt_wS_unif": sqrt_wS_unif,
        "block_mode": "all",
        "block_scales": None,
        "non_seated_L": non_seated_L,
        "planted_L_L": planted_L_L,
        "planted_R_L": planted_R_L,
        "walk_swing_L": walk_swing_L,
        "bend_exc_L": bend_exc_L,
        "chest_sag_guard_L": chest_sag_guard_L,
        "non_seated_clean_L": non_seated_clean_L,
        "bend_exc_clean_L": bend_exc_clean_L,
        "chest_sag_guard_clean_L": chest_sag_guard_clean_L,
        "leg_L_mask": leg_L_mask,
        "pivot_L_mask": pivot_L_mask,
        "floor_L_mask": floor_L_mask,
        "leg_R_mask": leg_R_mask,
        "pivot_R_mask": pivot_R_mask,
        "floor_R_mask": floor_R_mask,
        "knee_L_mask": knee_L_mask,
        "knee_R_mask": knee_R_mask,
        "a_H_hip": a_H_hip,
        "kt_H_hip": kt_H_hip,
        "hip_acc_ok_H": hip_acc_ok_H,
        "ep_L": ep_L,
        "n_ep_L": n_ep_L,
        "ep_R": ep_R,
        "n_ep_R": n_ep_R,
        "head_ep": head_ep,
        "n_ep_H": n_ep_H,
        "head_dbl_eps": head_dbl_eps,
        "sigma_r2_L": sigma_r2_L,
        "sigma_r3_L": sigma_r3_L,
        "sigma_r3_com_L": sigma_r3_com_L,
        "sigma_r3_diff_L": sigma_r3_diff_L,
        "sin_th_max_L": sin_th_max_L,
        "knot_t": knot_t,
        "fixed_k": fixed_k,
        "free_cols": free_cols,
        "n_free_k": n_free_k,
        "eff_drift_mode": eff_drift_mode,
        "t_ref_drift": t_ref_drift,
        "b_ref_drift": b_ref_drift,
        "b_L": b_L,
        "b_H": b_H,
        "b_S": b_S,
        "seg_low_info": seg_low_info,
        "seg_info_frac": seg_info_frac,
        "idx_map": idx_map,
        "n_params": n_params,
        "lb": lb,
        "ub": ub,
        "x0": x0,
        "u_prior_vec": u_prior_vec,
        "sig_dy": sig_dy,
        "sig_dx": sig_dx,
        "sig_dz": sig_dz,
        # Switches
        "knee_hinge_mode": knee_hinge_mode,
        "use_chest_sag_guard": use_chest_sag_guard,
        "use_bilateral_dy_coh": use_bilateral_dy_coh,
        "use_coupled_foot_shift": use_coupled_foot_shift,
        "allow_coronal_bow": allow_coronal_bow,
        "r1_head_coupled": bool(r1_head_coupled),
        "vp_b4_with_dxdz": bool(vp_b4_with_dxdz),
        "fix_r3_partial_ds": bool(fix_r3_partial_ds),
        "iso_cauchy_svf": bool(iso_cauchy_svf),
        "r8_drift_model": str(r8_drift_model),
        "r8_drift_short_max_s": float(r8_drift_short_max_s),
        "r8_drift_rate_prior_dpm": float(r8_drift_rate_prior_dpm),
        "r5_hc_sigma_mps2": float(r5_hc_sigma_mps2),
        "r5_int_sigma_mps2": float(r5_int_sigma_mps2),
        "r2_global_yaw_mode": str(r2_global_yaw_mode),
        "r6_mode": str(r6_mode),
        "r6_mode_effective": str(r6_mode_effective),
        "r6_walk_s_L": float(r6_walk_s_L),
        "r6_walk_s_R": float(r6_walk_s_R),
        "optical_tau_s": float(optical_tau_s),
        "head_optical_lead_mode": str(head_optical_lead_mode),
        "r8_hc_tau_s": float(r8_hc_tau_s),
        "r8_r1_tau_s": float(r8_r1_tau_s),
        "imu_y_bias_mps2": dict(imu_y_bias_mps2),
        "schedule_mode": str(schedule_mode),
        "use_ch_rot_scale": bool(use_ch_rot_scale),
        "eff_ch_rot_scale": bool(use_ch_rot_scale and schedule_mode == "decoupled_v32"),
        "p1_iso_u_ridge_m": float(p1_iso_u_ridge_m) if p1_iso_u_ridge_m is not None else None,
        "p2a_lock_torso_tilt": bool(p2a_lock_torso_tilt),
        "p2a_torso_hinge_mode": str(p2a_torso_hinge_mode),
        "p2a_leg_mode": str(p2a_leg_mode),
        "p2b_r1_head_coupled": bool(p2b_r1_head_coupled),
        "r1_curved_bones": bool(r1_curved_bones),
        "gtol": float(gtol),
        "p1_min_hc_yaw_info": float(p1_min_hc_yaw_info),
        "ch_rot_scale_S": np.ones(len(idx_S), dtype=np.float64),
        "ch_sqrt_rot_scale_S": np.ones(len(idx_S), dtype=np.float64),
        "p8_inputs": {
            "R_g_full": {s: geom[s]["R_so3"] for s in active_imus},
            "obs_ok_full": {s: m_geom[s]["obs_ok"] for s in active_imus},
            "seg_ok_full": {
                s: (
                    _seg_ok(s) & _seg_ok("KNEE_L")
                    if s in ("L_TH", "L_SH")
                    else (
                        _seg_ok(s) & _seg_ok("KNEE_R")
                        if s in ("R_TH", "R_SH")
                        else _seg_ok(s)
                    )
                )
                for s in active_imus
            },
            "non_seated_full": np.asarray(r5["non_seated_w"], dtype=np.float64),
        },
        "_last_g_inf": 0.0,
        "p1_hc_yaw_info": 0.0,
        "hc_yaw_obs": True,
        # Frozen outer-loop buffers
        "p_c7_H": np.zeros((mH, 3), dtype=np.float64),
        "p_hip_ank_H": np.zeros((mH, 3), dtype=np.float64),
        "r3_roll_scale_L": np.ones(mL, dtype=np.float64),
        "sw_kn_L": np.ones(mL, dtype=np.float64),
        "sw_kn_R": np.ones(mL, dtype=np.float64),
        "inv_sig_r6_tw_L": np.full(mL, 1.0 / 0.30, dtype=np.float64),
        "inv_sig_r6_tw_R": np.full(mL, 1.0 / 0.30, dtype=np.float64),
        "inv_sig_r6_z_L": np.full(mL, 1.0 / 0.45, dtype=np.float64),
        "inv_sig_r6_z_R": np.full(mL, 1.0 / 0.45, dtype=np.float64),
        "copl_norm_inv": {
            "HIP": 1.0,
            "WAIST": 1.0,
        },
        "sag_norm_inv": 1.0,
        "twist_norm_inv": 1.0,
        "whinge_norm_inv": {s: 1.0 for s in TORSO_IMUS},
        "qlean_norm_inv": {s: 1.0 for s in TORSO_IMUS},
        "qlean_plan_gate": {s: 0.0 for s in TORSO_IMUS},
        "leg_grav_obsc_rows": {},
    }

    # Normalization factors matching live v2 buildTorsoPriorConfig
    if mL > 0 and has_chest:
        rt_ch = rt_L["CHEST"]
        c_ch0 = np.clip(rt_ch[:, 1, 1], -1.0, 1.0)
        gate_sag = np.clip((np.sqrt(np.maximum(0.0, 1.0 - c_ch0 * c_ch0)) - 0.18) / 0.18, 0.0, 1.0) * non_seated_clean_L
        if use_chest_sag_guard:
            gate_sag = gate_sag * chest_sag_guard_clean_L
        sag_neff = float(np.sum(w_L_bal * gate_sag * gate_sag))
        ctx["sag_norm_inv"] = 1.0 / math.sqrt(max(1.0, sag_neff))
        tw_neff = float(np.sum(w_L_bal))
        ctx["twist_norm_inv"] = 1.0 / math.sqrt(max(1.0, tw_neff))
        w_ch_copl = np.clip((np.sqrt(np.maximum(0.0, 1.0 - c_ch0 * c_ch0)) - 0.34) / 0.14, 0.0, 1.0)
        for sl in ("HIP", "WAIST"):
            if sl in rt_L:
                c_sl0 = np.clip(rt_L[sl][:, 1, 1], -1.0, 1.0)
                w_sl = np.clip((np.sqrt(np.maximum(0.0, 1.0 - c_sl0 * c_sl0)) - 0.18) / 0.16, 0.0, 1.0)
                wp = w_ch_copl * w_sl
                ctx["copl_norm_inv"][sl] = 1.0 / math.sqrt(max(1.0, float(np.sum(w_L_bal * wp * wp))))

        # Symmetric-bend pitch-hinge & Q_lean normalization + SO(3)-invariant planarity gate
        sym_be = _smoothstep((bend_exc_clean_L - 0.20) / 0.15) * _smoothstep((chest_sag_guard_clean_L - 0.45) / 0.15)
        for sl in TORSO_IMUS:
            if sl not in rt_L:
                continue
            w_bd = np.einsum("tji,tj->ti", rt_L[sl], w_L[sl])
            w_xz = np.hypot(w_bd[:, 0], w_bd[:, 2])
            w_wy = np.abs(w_L[sl][:, 1])
            w_xz_w = np.hypot(w_L[sl][:, 0], w_L[sl][:, 2])
            g_pure_wy = 1.0 - _smoothstep((w_wy - 10.0 * _DEG2RAD) / (10.0 * _DEG2RAD))
            g_pure_dir = _smoothstep((w_xz_w / np.maximum(np.hypot(w_xz_w, w_wy), 1e-6) - 0.85) / 0.12)
            gw = sym_be * _smoothstep((w_xz - 12.0 * _DEG2RAD) / (10.0 * _DEG2RAD)) * g_pure_wy * g_pure_dir
            ctx["whinge_norm_inv"][sl] = 1.0 / math.sqrt(max(1.0, float(np.sum(w_L_bal * gw * gw))))

            c_sl = np.clip(rt_L[sl][:, 1, 1], -1.0, 1.0)
            sin_sl = np.sqrt(np.maximum(0.0, 1.0 - c_sl * c_sl))
            gq = sym_be * _smoothstep((sin_sl - 0.16) / 0.14)
            neff_q = float(np.sum(w_L_bal * gq * gq))
            ctx["qlean_norm_inv"][sl] = 1.0 / math.sqrt(max(1.0, neff_q))
            sel_q = (bend_exc_clean_L > 0.25) & (chest_sag_guard_clean_L > 0.5) & (sin_sl > 0.18) & (w_L_bal > 0.0)
            if int(np.sum(sel_q)) >= 10:
                uxz = rt_L[sl][sel_q][:, [0, 2], 1]
                wq = np.sqrt(w_L_bal[sel_q])
                sv = np.linalg.svd(uxz * wq[:, None], compute_uv=False)
                plan_a = float(sv[0] / max(sv[1], 1e-6)) if sv.size >= 2 else 0.0
                ctx["qlean_plan_gate"][sl] = float(_smoothstep((plan_a - 2.0) / 1.0))

    # Bilateral calm straight-stance gravity Obs C weights for r6_only leg mode
    if mL > 0 and all(s in rt_L for s in ("HIP", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH")):
        both_leg_ok_L = leg_L_mask & leg_R_mask
        R_g_L = {}
        for s in ("HIP", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH"):
            rg_s = geom[s]["R_so3"][idx_L]
            if s in leg_slot_set:
                bad_rg = ~(m_geom[s]["obs_ok"][idx_L] & np.all(np.isfinite(rg_s), axis=(1, 2)))
                if np.any(bad_rg):
                    rg_s = rg_s.copy()
                    rg_s[bad_rg] = eye3
            R_g_L[s] = rg_s
        ry_min_L = np.minimum.reduce([R_g_L[s][:, 1, 1] for s in R_g_L])
        q_up_L = _smoothstep((ry_min_L - 0.955) / 0.030)
        spd_L = np.maximum.reduce([np.linalg.norm(w_L[s], axis=1) for s in ("L_TH", "R_TH", "L_SH", "R_SH")])
        q_w_L = 1.0 - _smoothstep((np.degrees(spd_L) - 10.0) / 8.0)
        phi_l_d = np.degrees(np.arccos(np.clip(np.sum(R_g_L["L_TH"][:, :, 1] * R_g_L["L_SH"][:, :, 1], axis=1), -1.0, 1.0)))
        phi_r_d = np.degrees(np.arccos(np.clip(np.sum(R_g_L["R_TH"][:, :, 1] * R_g_L["R_SH"][:, :, 1], axis=1), -1.0, 1.0)))
        q_phi_L = (1.0 - _smoothstep((phi_l_d - 10.0) / 3.0)) * (1.0 - _smoothstep((phi_r_d - 10.0) / 3.0))
        w_bi = np.where(both_leg_ok_L, non_seated_L * q_up_L * q_w_L * q_phi_L, 0.0)
        w_bi_sum = float(np.sum(w_bi))
        if w_bi_sum > 1e-6:
            w_bi_n = w_bi / w_bi_sum
            for s in ("L_TH", "R_TH", "L_SH", "R_SH"):
                sig_p = (4.0 if s in ("L_SH", "R_SH") else 4.5) * _DEG2RAD
                sig_r = (4.5 if s in ("L_SH", "R_SH") else 6.0) * _DEG2RAD
                g_m = np.sum((-rt_L[s][:, 1, :]) * w_bi_n[:, None], axis=0)
                ctx["leg_grav_obsc_rows"][s] = (g_m, sig_r, sig_p)

    return ctx


def _unpack_bones_from_x(ctx: dict[str, Any], x: np.ndarray) -> tuple[float, float, float, float, float, float, float, float, float, float]:
    """Return (l_head, l_neck, l_ch_tot, l_wa, l_hip, w_hip, l_th, l_ti, h_ank, foot_shift)."""
    if ctx["lock_cal_bones"]:
        b = ctx["init_bones"]
        l_head = float(b["headShift"])
        l_neck = float(b["neckLength"])
        l_ch_tot = float(b["upperChestLength"] + b["chestLength"])
        l_wa = float(b["waistLength"])
        l_hip = float(b["hipLength"])
        w_hip = float(b["hipsWidth"])
        l_th = float(b["upperLegLength"])
        l_ll = float(b["lowerLegLength"])
        h_ank = float(ctx["explicit_h_ank_m"]) if ctx.get("explicit_h_ank_m") is not None else (_DEFAULT_H_ANK_RATIO * l_ll)
        l_ti = max(0.05, l_ll - h_ank)
        foot_shift = float(b["footShift"]) if ctx["use_coupled_foot_shift"] else 0.0
        return l_head, l_neck, l_ch_tot, l_wa, l_hip, w_hip, l_th, l_ti, h_ank, foot_shift
    bs = ctx["idx_map"]["bones_start"]
    l_head, l_neck, l_sp, d_spl, l_hip, w_hip, l_th, l_ti, h_ank = [float(v) for v in x[bs:bs + 9]]
    l_ch_tot = 0.6154 * l_sp + d_spl
    l_wa = 0.3846 * l_sp - d_spl
    foot_shift = float(x[bs + 9]) if ctx["use_coupled_foot_shift"] else 0.0
    return l_head, l_neck, l_ch_tot, l_wa, l_hip, w_hip, l_th, l_ti, h_ank, foot_shift


def _eval_drift(ctx: dict[str, Any], i_slot: int, basis: np.ndarray, x: np.ndarray) -> np.ndarray:
    n_fk = ctx["n_free_k"]
    if n_fk == 0 or basis.shape[0] == 0:
        return np.zeros(basis.shape[0], dtype=np.float64)
    base = ctx["idx_map"]["drift_start"] + i_slot * n_fk
    return basis @ x[base:base + n_fk]


def _compute_r_right(ctx: dict[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
    im = ctx["idx_map"]
    psi0 = float(x[im["psi0"]])
    out: dict[str, np.ndarray] = {}
    for i, s in enumerate(ctx["active_imus"]):
        phi = float(x[im["phi_start"] + i])
        dy = float(x[im["dy_start"] + i])
        dx = float(x[im["dxz_start"] + 2 * i])
        dz = float(x[im["dxz_start"] + 2 * i + 1])
        out[s] = _rot_y_mat(psi0 + dy - phi) @ _so3_exp_dxz(dx, dz)
    return out


def _eval_slot_world_rots(
    ctx: dict[str, Any],
    x: np.ndarray,
    r_right: dict[str, np.ndarray],
    rt_dict: dict[str, np.ndarray],
    basis: np.ndarray,
    slots: tuple[str, ...] | list[str],
) -> dict[str, np.ndarray]:
    im = ctx["idx_map"]
    out: dict[str, np.ndarray] = {}
    for s in slots:
        i = ctx["slot_idx"].get(s, -1)
        if i < 0 or s not in rt_dict:
            continue
        phi = float(x[im["phi_start"] + i])
        dpsi = _eval_drift(ctx, i, basis, x)
        M = rt_dict[s] @ r_right[s]
        out[s] = _rot_y_mat_batch(phi - dpsi, M)
    return out


def _compute_ch_rot_scale_S(ctx: dict[str, Any], x: np.ndarray, r_right: dict[str, np.ndarray]) -> np.ndarray:
    """Compute ref_v5-style ch_rot_scale precision factor on idx_S (OPR:6237-6255).

    Uses a centered 1.5 s rolling window RMS over horizontal XZ accelerations:
      ch_rot_scale = 1 / (1 + ((rho_ch^2 + rho_hd^2) / 0.45)^2)
    where rho_ch = ||K_ch u_ch||_xz / ||a_ch||_xz and
          rho_hd = ||K_hmd u_hd||_xz / ||a_neck_hmd||_xz.
    """
    mS = int(ctx["mS"])
    if mS <= 0 or not ctx.get("eff_ch_rot_scale", False):
        return np.ones(mS, dtype=np.float64)
    if ("HEAD", "CHEST") not in ctx["idx_map"]["u_slices"]:
        return np.ones(mS, dtype=np.float64)

    im = ctx["idx_map"]
    us, ue = im["u_slices"][("HEAD", "CHEST")]
    u_ch_rt = r_right["CHEST"] @ x[us:ue]
    l_head, l_neck = _unpack_bones_from_x(ctx, x)[:2]
    u_hd = np.array([0.0, -l_neck, l_head], dtype=np.float64)

    ac_xz = ctx["a_S"]["CHEST"][:, [0, 2]]
    ku_ch_xz = (ctx["kt_S"]["CHEST"] @ u_ch_rt)[:, [0, 2]]
    ah_xz = ctx["a_S"]["HEAD"][:, [0, 2]]
    ku_hd_xz = (ctx["kt_S"]["HEAD"] @ u_hd)[:, [0, 2]]
    ah_nk_xz = ah_xz + ku_hd_xz

    ac2 = ac_xz[:, 0] ** 2 + ac_xz[:, 1] ** 2
    kuc2 = ku_ch_xz[:, 0] ** 2 + ku_ch_xz[:, 1] ** 2
    ahn2 = ah_nk_xz[:, 0] ** 2 + ah_nk_xz[:, 1] ** 2
    kuh2 = ku_hd_xz[:, 0] ** 2 + ku_hd_xz[:, 1] ** 2

    t_S = np.asarray(ctx["t_S"], dtype=np.float64)
    half_w = 0.75
    lo = np.searchsorted(t_S, t_S - half_w, side="left")
    hi = np.searchsorted(t_S, t_S + half_w, side="right")
    cnt = np.maximum(hi - lo, 1).astype(np.float64)

    def _win_rms(sq: np.ndarray) -> np.ndarray:
        cs = np.concatenate(([0.0], np.cumsum(np.where(np.isfinite(sq), sq, 0.0))))
        return np.sqrt(np.maximum(0.0, (cs[hi] - cs[lo]) / cnt))

    rho_ch = _win_rms(kuc2) / np.maximum(_win_rms(ac2), 1e-4)
    rho_hd = _win_rms(kuh2) / np.maximum(_win_rms(ahn2), 1e-4)
    rho_rot2 = rho_ch * rho_ch + rho_hd * rho_hd
    sc = 1.0 / (1.0 + (rho_rot2 / 0.45) ** 2)
    return np.where(np.isfinite(sc), np.clip(sc, 0.0, 1.0), 1.0)


def _update_frozen_weights(ctx: dict[str, Any], x: np.ndarray) -> None:
    """Refresh frozen outer-loop weights (p_c7_H, r3_roll_scale, knee hinge weights, ch_rot_scale)."""
    r_right = _compute_r_right(ctx, x)
    _, _, l_ch_tot, l_wa, l_hip, _, _, _, _, _ = _unpack_bones_from_x(ctx, x)
    im = ctx["idx_map"]

    # 0. ref_v5-style rotational-lever precision downweight on SVF_HEAD_CHEST
    if ctx.get("eff_ch_rot_scale", False):
        ch_sc = _compute_ch_rot_scale_S(ctx, x, r_right)
        ctx["ch_rot_scale_S"] = ch_sc
        ctx["ch_sqrt_rot_scale_S"] = np.sqrt(ch_sc)
    else:
        ctx["ch_rot_scale_S"] = np.ones(ctx["mS"], dtype=np.float64)
        ctx["ch_sqrt_rot_scale_S"] = np.ones(ctx["mS"], dtype=np.float64)

    # 1. Head torso counter-sway p_c7_H (+ double-planted leg-estimated pelvis motion)
    if ctx["mH"] > 0 and ctx["has_chest"]:
        rW_H = _eval_slot_world_rots(ctx, x, r_right, ctx["rt_H"], ctx["b_H"], ("CHEST", "WAIST", "HIP"))
        pc7 = l_ch_tot * rW_H["CHEST"][:, :, 1]
        if "HIP" in rW_H:
            r_wa_h = rW_H["WAIST"] if "WAIST" in rW_H else _waist_without_tracker(rW_H["HIP"], rW_H["CHEST"])
            pc7 = pc7 + l_wa * r_wa_h[:, :, 1] + l_hip * rW_H["HIP"][:, :, 1]
        p_hip_ank_H = np.zeros((ctx["mH"], 3), dtype=np.float64)
        if (
            ctx["mL"] > 0
            and ctx["has_leg_l"]
            and ctx["has_leg_r"]
            and "HIP" in rW_H
            and _blk_scale(ctx, "R1_HEAD") != 0.0
        ):
            legs_mp = _eval_slot_world_rots(
                ctx, x, r_right, ctx["rt_L"], ctx["b_L"], ("L_TH", "L_SH", "R_TH", "R_SH")
            )
            hw_mp, th_mp, ti_mp, _, fs_mp = _unpack_bones_from_x(ctx, x)[5:]
            hip_acc_xz = None
            hip_ok = ctx.get("hip_acc_ok_H")
            if ctx.get("a_H_hip") is not None and ctx.get("kt_H_hip") is not None:
                i_hp = ctx["slot_idx"]["HIP"]
                ang_hp = float(x[im["phi_start"] + i_hp]) - _eval_drift(ctx, i_hp, ctx["b_H"], x)
                u_mids = []
                for ec_hp in ("L_TH", "R_TH"):
                    sl_u = im["u_slices"].get(("HIP", ec_hp))
                    if sl_u is not None:
                        u_mids.append(x[sl_u[0]:sl_u[0] + 3])
                u_mid_b = np.mean(u_mids, axis=0) if u_mids else np.zeros(3, dtype=np.float64)
                a_hp_rt = ctx["a_H_hip"] + ctx["kt_H_hip"] @ (r_right["HIP"] @ u_mid_b)
                hip_acc_xz = _rot_y_vec_batch(ang_hp, a_hp_rt)[:, [0, 2]]
            p_hip_ank_H = moving_pelvis(
                ctx,
                legs_mp,
                rW_H["HIP"],
                th_mp,
                ti_mp,
                hw_mp,
                fs_mp,
                _PLANTED_EP_THRESH,
                hip_acc_xz=hip_acc_xz,
                hip_ok=hip_ok,
                dt_s=ctx["dt_s"],
            )
        ctx["p_hip_ank_H"] = p_hip_ank_H
        ctx["p_c7_H"] = pc7 + p_hip_ank_H

    # 2. R3 hip roll scale
    if ctx["mL"] > 0 and ctx["has_hip"]:
        rr_hp = r_right["HIP"][:, 0]
        roll_y = 0.28 * (ctx["rt_L"]["HIP"][:, 1, :] @ rr_hp)
        ctx["r3_roll_scale_L"] = 1.0 / np.sqrt(1.0 + (roll_y / 0.013) ** 2)
    else:
        ctx["r3_roll_scale_L"] = np.ones(ctx["mL"], dtype=np.float64)

    # 3. Knee hinge frozen phase & angular-rate weights
    if ctx["mL"] > 0 and _effective_r6_enabled(ctx):
        rW_L = _eval_slot_world_rots(ctx, x, r_right, ctx["rt_L"], ctx["b_L"], ("L_TH", "R_TH", "L_SH", "R_SH"))
        r6_mode = ctx["r6_mode_effective"]
        if r6_mode == "bend_only":
            r6_mult = ((ctx["walk_swing_L"] < 0.25) & (ctx["bend_exc_L"] > 0.15)).astype(np.float64)
        elif r6_mode == "walk_only":
            r6_mult = (ctx["walk_swing_L"] >= 0.25).astype(np.float64)
        elif r6_mode == "downweight_walk_05":
            r6_mult = np.where(ctx["walk_swing_L"] >= 0.25, math.sqrt(0.5), 1.0)
        else:
            r6_mult = np.ones(ctx["mL"], dtype=np.float64)
        for side, th, sh in (("L", "L_TH", "L_SH"), ("R", "R_TH", "R_SH")):
            if th not in rW_L or sh not in rW_L:
                continue
            r_th = rW_L[th]
            r_sh = rW_L[sh]
            cos_k = np.clip(np.sum(r_th[:, :, 1] * r_sh[:, :, 1], axis=1), -1.0, 1.0)
            phi_kn = np.arccos(cos_k)
            i_th = ctx["slot_idx"][th]
            i_sh = ctx["slot_idx"][sh]
            ang_th = float(x[im["phi_start"] + i_th]) - _eval_drift(ctx, i_th, ctx["b_L"], x)
            ang_sh = float(x[im["phi_start"] + i_sh]) - _eval_drift(ctx, i_sh, ctx["b_L"], x)
            dw = _rot_y_vec_batch(ang_th, ctx["w_L"][th]) - _rot_y_vec_batch(ang_sh, ctx["w_L"][sh])
            dw2 = np.sum(dw * dw, axis=1)
            if ctx["knee_hinge_mode"] == "v2_r6":
                g = (phi_kn - 0.85) / 0.55
                sw = np.sqrt(np.exp(-0.5 * g * g)) * ctx["sqrt_wL"]
                inv_z = 1.0 / np.sqrt(0.45 ** 2 + (0.25 ** 2) * dw2)
                inv_tw = 1.0 / np.sqrt(0.30 ** 2 + (0.15 * phi_kn) ** 2)
            else:
                # olsson_sym: down-weight < 20 deg screw-home and > 50 deg quad STA + gait IR/ER
                phi_deg = np.degrees(phi_kn)
                g_lo = _smoothstep((phi_deg - 10.0) / 14.0)
                g_hi = 1.0 - _smoothstep((phi_deg - 48.0) / 22.0)
                sw = np.sqrt(np.maximum(0.0, g_lo * g_hi)) * ctx["sqrt_wL"]
                inv_z = 1.0 / np.sqrt(0.55 ** 2 + (0.30 ** 2) * dw2)
                # Gentle zero-twist guard suppressed during gait swing & deep flexion
                swing_atten = 1.0 - 0.75 * ctx["walk_swing_L"]
                inv_tw = swing_atten / np.sqrt(0.65 ** 2 + (0.30 * phi_kn) ** 2)
            ctx[f"sw_kn_{side}"] = sw * r6_mult
            ctx[f"inv_sig_r6_z_{side}"] = inv_z
            ctx[f"inv_sig_r6_tw_{side}"] = inv_tw


# ---------------------------------------------------------------------------
# Residual evaluator (returns concatenated vector AND optional structured dict)
# ---------------------------------------------------------------------------
def _eval_r1_head(
    ctx: dict[str, Any],
    x: np.ndarray,
    *,
    return_meta: bool = False,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    mH = ctx["mH"]
    if mH <= 0 or not ctx["has_chest"]:
        return np.zeros(0, dtype=np.float64), None
    l_head, l_neck, l_ch_tot, l_wa, l_hip = _unpack_bones_from_x(ctx, x)[:5]
    R_hmd_h = ctx["R_hmd_H"]
    if ctx["r1_head_coupled"] or ctx.get("r1_curved_bones", False):
        im = ctx["idx_map"]
        r_right = _compute_r_right(ctx, x)
        rW_H = _eval_slot_world_rots(ctx, x, r_right, ctx["rt_H"], ctx["b_H"], ("CHEST", "WAIST", "HIP"))
        r_ch = rW_H["CHEST"]
        if "HIP" in rW_H:
            r_hp = rW_H["HIP"]
            r_wa_h = rW_H["WAIST"] if "WAIST" in rW_H else _waist_without_tracker(r_hp, r_ch)
            d_nk, d_ch, d_wa = _curved_spine_deltas_rad(R_hmd_h, r_hp, r_wa_h, r_ch, 1.0)
            c_nk, s_nk = np.cos(d_nk)[:, None], np.sin(d_nk)[:, None]
            c_ch, s_ch = np.cos(d_ch)[:, None], np.sin(d_ch)[:, None]
            c_wa, s_wa = np.cos(d_wa)[:, None], np.sin(d_wa)[:, None]
            p_nk_h = (
                ctx["p_hmd_H"]
                + l_head * R_hmd_h[:, :, 2]
                - l_neck * (R_hmd_h[:, :, 1] * c_nk + R_hmd_h[:, :, 2] * s_nk)
                - l_ch_tot * (r_ch[:, :, 1] * c_ch + r_ch[:, :, 2] * s_ch)
                - l_wa * (r_wa_h[:, :, 1] * c_wa + r_wa_h[:, :, 2] * s_wa)
                - l_hip * r_hp[:, :, 1]
                - ctx["p_hip_ank_H"]
            )
        else:
            pc7 = l_ch_tot * r_ch[:, :, 1]
            if "WAIST" in rW_H:
                pc7 = pc7 + l_wa * rW_H["WAIST"][:, :, 1]
            p_nk_h = ctx["p_hmd_H"] - pc7 - ctx["p_hip_ank_H"] + (-l_neck) * R_hmd_h[:, :, 1] + l_head * R_hmd_h[:, :, 2]
    else:
        p_nk_h = ctx["p_hmd_H"] - ctx["p_c7_H"] + (-l_neck) * R_hmd_h[:, :, 1] + l_head * R_hmd_h[:, :, 2]
    w_h = ctx["w_H_bal"]
    c_nk_h, _ = _compute_varpro_c_xz(p_nk_h[:, [0, 2]], w_h, ctx["head_ep"], ctx["n_ep_H"])
    ep_h = ctx["head_ep"]
    val_h = ep_h >= 0
    sw_h = np.bincount(ep_h[val_h], weights=w_h[val_h], minlength=ctx["n_ep_H"])
    sy_h = np.bincount(ep_h[val_h], weights=w_h[val_h] * p_nk_h[val_h, 1], minlength=ctx["n_ep_H"])
    my_ep = np.where(sw_h > 1e-12, sy_h / np.maximum(sw_h, 1e-12), 0.0)
    my_h = np.zeros(mH, dtype=np.float64)
    my_h[val_h] = my_ep[ep_h[val_h]]
    diff_h = np.column_stack([p_nk_h[:, 0] - c_nk_h[:, 0], p_nk_h[:, 1] - my_h, p_nk_h[:, 2] - c_nk_h[:, 1]])
    raw_r1 = np.where(val_h[:, None], diff_h / 0.014, 0.0)
    w_r1 = np.where(val_h, ctx["sqrt_wH"], 0.0)
    r1 = (raw_r1 * w_r1[:, None]).ravel()
    meta = {"raw_whitened": raw_r1, "w_bal": w_r1 ** 2, "t_s": ctx["t_H"], "sigma": 0.014, "is_data": True} if return_meta else None
    return r1, meta


def _r3_per_side_weights(ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Double-stance-normalized per-side R3 weights.

    Single stance (other=0): w_this = sqrt(w_L * pl_this) * roll_scale.
    Equal double stance (1,1): w_L^2 + w_R^2 = w_L (prevents 2x R3 energy inflation!).
    """
    fl_L = ctx.get("floor_L_mask", ctx["leg_L_mask"])
    fl_R = ctx.get("floor_R_mask", ctx["leg_R_mask"])
    pl_L = np.where(fl_L, ctx["planted_L_L"], 0.0) if ctx["has_leg_l"] else np.zeros(ctx["mL"], dtype=np.float64)
    pl_R = np.where(fl_R, ctx["planted_R_L"], 0.0) if ctx["has_leg_r"] else np.zeros(ctx["mL"], dtype=np.float64)
    pl_tot = np.maximum(pl_L + pl_R, 1e-9)
    eff_L = (pl_L * pl_L) / pl_tot
    eff_R = (pl_R * pl_R) / pl_tot
    w3_L = ctx["sqrt_wL"] * np.sqrt(eff_L) * ctx["r3_roll_scale_L"] * fl_L
    w3_R = ctx["sqrt_wL"] * np.sqrt(eff_R) * ctx["r3_roll_scale_L"] * fl_R
    return w3_L, w3_R


def _r3_orth_apply(
    ctx: dict[str, Any],
    e_L: np.ndarray,
    e_R: np.ndarray,
    *,
    return_raw: bool = False,
) -> Any:
    """Exact orthogonal common/differential whitening for per-side R3 residuals.

    Decomposes weighted stance errors (u_L*e_L, u_R*e_R) along:
    - common mode c = (u_L, u_R) with sigma_r3_com_L (vertical leg-length ruler)
    - diff mode   d = (-u_R, u_L) with sigma_r3_diff_L (L-R squat asymmetry)
    When fix_r3_partial_ds=True, matches _r3_per_side_weights identically for all
    (pl_L, pl_R) whenever sigma_com == sigma_diff.
    """
    fl_L = ctx.get("floor_L_mask", ctx["leg_L_mask"])
    fl_R = ctx.get("floor_R_mask", ctx["leg_R_mask"])
    pl_L = np.where(fl_L, ctx["planted_L_L"], 0.0) if ctx["has_leg_l"] else np.zeros(ctx["mL"], dtype=np.float64)
    pl_R = np.where(fl_R, ctx["planted_R_L"], 0.0) if ctx["has_leg_r"] else np.zeros(ctx["mL"], dtype=np.float64)
    pl_sum = pl_L + pl_R
    if ctx["fix_r3_partial_ds"]:
        pl2_sum = pl_L * pl_L + pl_R * pl_R
        eff_sum = pl2_sum / np.maximum(pl_sum, 1e-12)
        scale = ctx["sqrt_wL"] * np.sqrt(eff_sum) * ctx["r3_roll_scale_L"]
        inv_norm = np.where(pl2_sum > 1e-24, 1.0 / np.sqrt(np.maximum(pl2_sum, 1e-24)), 0.0)
        u_L = pl_L * inv_norm
        u_R = pl_R * inv_norm
    else:
        scale = ctx["sqrt_wL"] * np.sqrt(np.minimum(pl_sum, 1.0)) * ctx["r3_roll_scale_L"]
        inv_sqrt = np.where(pl_sum > 1e-12, 1.0 / np.sqrt(np.maximum(pl_sum, 1e-12)), 0.0)
        u_L = np.sqrt(np.maximum(pl_L, 0.0)) * inv_sqrt
        u_R = np.sqrt(np.maximum(pl_R, 0.0)) * inv_sqrt
    z_L = u_L * e_L
    z_R = u_R * e_R
    dot = u_L * z_L + u_R * z_R
    inv_c = 1.0 / ctx["sigma_r3_com_L"]
    inv_d = 1.0 / ctx["sigma_r3_diff_L"]
    delta = inv_c - inv_d
    r_L = (inv_d * z_L + delta * dot * u_L) * scale
    r_R = (inv_d * z_R + delta * dot * u_R) * scale
    if return_raw:
        # Exact cancellation: raw_L * w3_L == r_L and raw_R * w3_R == r_R for all (pl_L, pl_R).
        raw_L = inv_d * e_L + delta * dot
        raw_R = inv_d * e_R + delta * dot
        return r_L, r_R, raw_L, raw_R
    return r_L, r_R


def _eval_torso_prior_block(
    ctx: dict[str, Any],
    x: np.ndarray,
    rW_L: dict[str, np.ndarray],
) -> list[tuple[str, np.ndarray]]:
    """Evaluate split torso priors: PT_twist, PT_sag, PT_copl, plus optional PT_whinge / PT_qlean."""
    im = ctx["idx_map"]
    out: list[tuple[str, np.ndarray]] = []
    has_bs = ctx.get("block_scales") is not None

    sc_tw = _blk_scale(ctx, "PT_twist")
    if sc_tw != 0.0 and (ctx["has_leg_l"] or ctx["has_leg_r"]):
        tw_parts: list[np.ndarray] = []
        tw_sc = (1.0 / 0.48) * ctx["twist_norm_inv"] * sc_tw
        pairs = [("CHEST", "WAIST"), ("WAIST", "HIP")] if has_w_check(ctx) else [("CHEST", "HIP")]
        for pa, pb in pairs:
            ra = rW_L[pa]
            rb = rW_L[pb]
            s_tw = np.sum(ra[:, :, 0] * rb[:, :, 2], axis=1)
            c_tw = np.sum(ra[:, :, 0] * rb[:, :, 0], axis=1)
            tw = np.where(s_tw * s_tw + c_tw * c_tw > 1e-12, np.arctan2(s_tw, c_tw), 0.0)
            tw_parts.append(tw * (ctx["sqrt_wL"] * tw_sc))
        if tw_parts:
            out.append(("PT_twist", np.concatenate(tw_parts)))

    rt_ch = ctx["rt_L"]["CHEST"]
    c_ch0 = np.clip(rt_ch[:, 1, 1], -1.0, 1.0)
    sc_sag = _blk_scale(ctx, "PT_sag")
    if sc_sag != 0.0:
        gate_sag = (
            np.clip((np.sqrt(np.maximum(0.0, 1.0 - c_ch0 * c_ch0)) - 0.18) / 0.18, 0.0, 1.0)
            * ctx["non_seated_clean_L"]
        )
        if ctx["use_chest_sag_guard"]:
            gate_sag = gate_sag * ctx["chest_sag_guard_clean_L"]
        sag_sc = (1.0 / 0.065) * ctx["sag_norm_inv"] * sc_sag
        out.append(("PT_sag", rW_L["CHEST"][:, 1, 0] * (ctx["sqrt_wL"] * gate_sag * sag_sc)))

    sc_copl = _blk_scale(ctx, "PT_copl")
    if sc_copl != 0.0:
        copl_parts: list[np.ndarray] = []
        inv_beta_sig = 1.0 / (4.0 * _DEG2RAD)
        w_ch_copl = np.clip((np.sqrt(np.maximum(0.0, 1.0 - c_ch0 * c_ch0)) - 0.34) / 0.14, 0.0, 1.0)
        if ctx["vp_b4_with_dxdz"]:
            u_ch_xz = np.column_stack([rW_L["CHEST"][:, 0, 1], rW_L["CHEST"][:, 2, 1]])
            sin_ch = np.hypot(u_ch_xz[:, 0], u_ch_xz[:, 1])
            ok_ch_c = (sin_ch > 1e-6) & (w_ch_copl > 0.0)
            ch_n = np.zeros_like(u_ch_xz)
            ch_n[ok_ch_c] = u_ch_xz[ok_ch_c] / sin_ch[ok_ch_c, None]
            ch_wx, ch_wz = ch_n[:, 0], ch_n[:, 1]
        else:
            i_ch = ctx["slot_idx"]["CHEST"]
            a_ch = float(x[im["phi_start"] + i_ch]) - _eval_drift(ctx, i_ch, ctx["b_L"], x)
            u_ch_xz = np.column_stack([rt_ch[:, 0, 1], rt_ch[:, 2, 1]])
            sin_ch = np.hypot(u_ch_xz[:, 0], u_ch_xz[:, 1])
            ok_ch_c = (sin_ch > 1e-6) & (w_ch_copl > 0.0)
            ch_n = np.zeros_like(u_ch_xz)
            ch_n[ok_ch_c] = u_ch_xz[ok_ch_c] / sin_ch[ok_ch_c, None]
            cc_ch, ss_ch = np.cos(a_ch), np.sin(a_ch)
            ch_wx = cc_ch * ch_n[:, 0] + ss_ch * ch_n[:, 1]
            ch_wz = -ss_ch * ch_n[:, 0] + cc_ch * ch_n[:, 1]

        for sl in ("HIP", "WAIST"):
            if sl not in ctx["rt_L"]:
                continue
            rt_sl = ctx["rt_L"][sl]
            c_sl0 = np.clip(rt_sl[:, 1, 1], -1.0, 1.0)
            w_sl = np.clip((np.sqrt(np.maximum(0.0, 1.0 - c_sl0 * c_sl0)) - 0.18) / 0.16, 0.0, 1.0)
            if ctx["vp_b4_with_dxdz"]:
                u_sl_xz = np.column_stack([rW_L[sl][:, 0, 1], rW_L[sl][:, 2, 1]])
                sin_sl = np.hypot(u_sl_xz[:, 0], u_sl_xz[:, 1])
                ok_pair = ok_ch_c & (sin_sl > 1e-6) & (w_sl > 0.0)
                if not np.any(ok_pair):
                    continue
                sl_n = np.zeros_like(u_sl_xz)
                sl_n[ok_pair] = u_sl_xz[ok_pair] / sin_sl[ok_pair, None]
                sl_wx, sl_wz = sl_n[:, 0], sl_n[:, 1]
            else:
                u_sl_xz = np.column_stack([rt_sl[:, 0, 1], rt_sl[:, 2, 1]])
                sin_sl = np.hypot(u_sl_xz[:, 0], u_sl_xz[:, 1])
                ok_pair = ok_ch_c & (sin_sl > 1e-6) & (w_sl > 0.0)
                if not np.any(ok_pair):
                    continue
                sl_n = np.zeros_like(u_sl_xz)
                sl_n[ok_pair] = u_sl_xz[ok_pair] / sin_sl[ok_pair, None]
                i_sl = ctx["slot_idx"][sl]
                a_sl = float(x[im["phi_start"] + i_sl]) - _eval_drift(ctx, i_sl, ctx["b_L"], x)
                cc_sl, ss_sl = np.cos(a_sl), np.sin(a_sl)
                sl_wx = cc_sl * sl_n[:, 0] + ss_sl * sl_n[:, 1]
                sl_wz = -ss_sl * sl_n[:, 0] + cc_sl * sl_n[:, 1]
            copl_sc = (1.0 / _DEFAULT_SPINE_COPL_SIGMA_RAD) * ctx["copl_norm_inv"][sl]
            w_m = np.where(ok_pair, ctx["sqrt_wL"] * w_ch_copl * w_sl, 0.0)
            w2 = w_m * w_m
            c_sum = float(np.sum(w2 * (ch_wx * sl_wx + ch_wz * sl_wz)))
            s_sum = float(np.sum(w2 * (ch_wz * sl_wx - ch_wx * sl_wz)))
            prior_k = (inv_beta_sig / max(copl_sc, 1e-12)) ** 2
            c_reg = c_sum + prior_k
            rn = math.hypot(c_reg, s_sum)
            if rn > 1e-12:
                cb, sb = c_reg / rn, s_sum / rn
                sc = w_m * copl_sc * sc_copl
                copl_parts.append(((cb * sl_wx - sb * sl_wz) - ch_wx) * sc)
                copl_parts.append(((sb * sl_wx + cb * sl_wz) - ch_wz) * sc)
                copl_parts.append(np.array([(cb - 1.0) * inv_beta_sig * sc_copl, sb * inv_beta_sig * sc_copl]))
        if copl_parts:
            out.append(("PT_copl", np.concatenate(copl_parts)))

    if has_bs:
        sc_wh = _blk_scale(ctx, "PT_whinge")
        if sc_wh != 0.0:
            sym_be = _smoothstep((ctx["bend_exc_clean_L"] - 0.20) / 0.15) * _smoothstep((ctx["chest_sag_guard_clean_L"] - 0.45) / 0.15)
            wh_parts: list[np.ndarray] = []
            for sl in TORSO_IMUS:
                if sl not in rW_L:
                    continue
                i_sl = ctx["slot_idx"][sl]
                a_sl = float(x[im["phi_start"] + i_sl]) - _eval_drift(ctx, i_sl, ctx["b_L"], x)
                w_w = _rot_y_vec_batch(a_sl, ctx["w_L"][sl])
                w_bone = np.einsum("tji,tj->ti", rW_L[sl], w_w)
                w_xz = np.hypot(w_bone[:, 0], w_bone[:, 2])
                w_wy = np.abs(w_w[:, 1])
                w_xz_w = np.hypot(w_w[:, 0], w_w[:, 2])
                g_pure_wy = 1.0 - _smoothstep((w_wy - 10.0 * _DEG2RAD) / (10.0 * _DEG2RAD))
                g_pure_dir = _smoothstep((w_xz_w / np.maximum(np.hypot(w_xz_w, w_wy), 1e-6) - 0.85) / 0.12)
                gw = sym_be * _smoothstep((w_xz - 12.0 * _DEG2RAD) / (10.0 * _DEG2RAD)) * g_pure_wy * g_pure_dir
                sin_err = np.where(w_xz > 1e-6, w_bone[:, 2] / np.maximum(w_xz, 1e-6), 0.0)
                wh_sc = (1.0 / 0.065) * ctx["whinge_norm_inv"][sl] * sc_wh
                wh_parts.append(sin_err * (ctx["sqrt_wL"] * gw * wh_sc))
            if wh_parts:
                out.append(("PT_whinge", np.concatenate(wh_parts)))

        sc_ql = _blk_scale(ctx, "PT_qlean")
        if sc_ql != 0.0:
            sym_be = _smoothstep((ctx["bend_exc_clean_L"] - 0.20) / 0.15) * _smoothstep((ctx["chest_sag_guard_clean_L"] - 0.45) / 0.15)
            ql_parts: list[np.ndarray] = []
            for sl in TORSO_IMUS:
                if sl not in rW_L:
                    continue
                pg = float(ctx["qlean_plan_gate"].get(sl, 0.0))
                if pg <= 1e-6:
                    continue
                c_sl = np.clip(ctx["rt_L"][sl][:, 1, 1], -1.0, 1.0)
                sin_sl = np.sqrt(np.maximum(0.0, 1.0 - c_sl * c_sl))
                gq = sym_be * _smoothstep((sin_sl - 0.16) / 0.14) * pg
                ql_sc = (1.0 / 0.065) * ctx["qlean_norm_inv"][sl] * sc_ql
                ql_parts.append(rW_L[sl][:, 1, 0] * (ctx["sqrt_wL"] * gq * ql_sc))
            if ql_parts:
                out.append(("PT_qlean", np.concatenate(ql_parts)))
    return out


def _eval_lower_block(
    ctx: dict[str, Any],
    x: np.ndarray,
    r_right: dict[str, np.ndarray],
    *,
    return_meta: bool = False,
) -> tuple[list[tuple[str, np.ndarray, dict[str, Any] | None]], np.ndarray, np.ndarray]:
    """Evaluate R2, R3, R6, and split torso priors (PT_twist/PT_sag/PT_copl/PT_whinge/PT_qlean)."""
    im = ctx["idx_map"]
    mL = ctx["mL"]
    bm = ctx.get("block_mode", "all")
    has_bs = ctx.get("block_scales") is not None
    do_r2_r3 = bm in ("all", "block3_bones")
    do_r6_torso = bm in ("all", "block2_mounts")
    if has_bs:
        do_r2_r3 = any(_blk_scale(ctx, nm) != 0.0 for nm in ("R2_LEG_L", "R2_LEG_R", "R3_FLOOR_L", "R3_FLOOR_R"))
        do_r6_torso = any(_blk_scale(ctx, nm) != 0.0 for nm in ("R6_KNEE_L", "R6_KNEE_R") + _TORSO_PRIOR_NAMES)
    items: list[tuple[str, np.ndarray, dict[str, Any] | None]] = []
    episodes_L = np.zeros((0, 2), dtype=np.float64)
    episodes_R = np.zeros((0, 2), dtype=np.float64)
    if mL <= 0 or not (ctx["has_chest"] and ctx["has_hip"]) or not (do_r2_r3 or do_r6_torso):
        return items, episodes_L, episodes_R

    l_head, l_neck, l_ch_tot, l_wa, l_hip, w_hip, l_th, l_ti, h_ank, foot_shift = _unpack_bones_from_x(ctx, x)
    y_floor = float(x[im["y_floor"]])
    cor_bow = float(x[im["coronal_bow_rad"]]) if im["coronal_bow_rad"] >= 0 else 0.0
    d_r2 = float(x[im["d_r2"]]) if im["d_r2"] >= 0 else 0.0

    rW_L = _eval_slot_world_rots(ctx, x, r_right, ctx["rt_L"], ctx["b_L"], ctx["active_imus"])
    r_ch = rW_L["CHEST"]
    r_hp = rW_L["HIP"]
    r_wa = rW_L["WAIST"] if "WAIST" in rW_L else _waist_without_tracker(r_hp, r_ch)

    if do_r2_r3:
        d_nk, d_ch, d_wa = _curved_spine_deltas_rad(ctx["R_hmd_L"], r_hp, r_wa, r_ch, 1.0)
        c_nk, s_nk = np.cos(d_nk)[:, None], np.sin(d_nk)[:, None]
        c_ch, s_ch = np.cos(d_ch)[:, None], np.sin(d_ch)[:, None]
        c_wa, s_wa = np.cos(d_wa)[:, None], np.sin(d_wa)[:, None]

        R_hmd_L = ctx["R_hmd_L"]
        p_nk_L = ctx["p_hmd_L"] + l_head * R_hmd_L[:, :, 2] - l_neck * (R_hmd_L[:, :, 1] * c_nk + R_hmd_L[:, :, 2] * s_nk)
        p_nk_xz = p_nk_L[:, [0, 2]]
        p_hip_L = (
            p_nk_L
            - l_ch_tot * (r_ch[:, :, 1] * c_ch + r_ch[:, :, 2] * s_ch)
            - l_wa * (r_wa[:, :, 1] * c_wa + r_wa[:, :, 2] * s_wa)
            - l_hip * r_hp[:, :, 1]
        )

    p_sole_y: dict[str, np.ndarray] = {}
    for side, th, sh, sign_h, planted, ep_id, n_ep, leg_ok, piv_ok, kn_ok in (
        ("L", "L_TH", "L_SH", -0.5, ctx["planted_L_L"], ctx["ep_L"], ctx["n_ep_L"], ctx["leg_L_mask"], ctx.get("pivot_L_mask", ctx["leg_L_mask"]), ctx["knee_L_mask"]),
        ("R", "R_TH", "R_SH", +0.5, ctx["planted_R_L"], ctx["ep_R"], ctx["n_ep_R"], ctx["leg_R_mask"], ctx.get("pivot_R_mask", ctx["leg_R_mask"]), ctx["knee_R_mask"]),
    ):
        if th not in rW_L or sh not in rW_L:
            continue
        r_th = rW_L[th]
        r_sh = rW_L[sh]
        if do_r2_r3:
            p_hip_side = p_hip_L + (sign_h * w_hip) * r_hp[:, :, 0]
            p_knee = p_hip_side - l_th * r_th[:, :, 1]
            if cor_bow != 0.0:
                lat_sh = (-1.0 if side == "L" else +1.0) * math.sin(cor_bow) * l_ti * r_sh[:, :, 0]
                ax_sh = math.cos(cor_bow) * l_ti * r_sh[:, :, 1]
                p_ank_joint = p_knee - ax_sh + lat_sh
            else:
                p_ank_joint = p_knee - l_ti * r_sh[:, :, 1]
            p_ank = p_ank_joint - foot_shift * r_sh[:, :, 2]
            p_sole_y[side] = p_ank_joint[:, 1] - h_ank

            r2_ok = leg_ok & piv_ok
            p_ank_r2_xz = _apply_r2_global_yaw_xz(p_ank[:, [0, 2]], p_nk_xz, d_r2)
            w_ep = ctx["w_L_bal"] * planted * r2_ok.astype(np.float64) / np.maximum(ctx["sigma_r2_L"] ** 2, 1e-12)
            c_at, c_ep = _compute_varpro_c_xz(p_ank_r2_xz, w_ep, ep_id, n_ep)
            if side == "L":
                episodes_L = c_ep
            else:
                episodes_R = c_ep
            active_r2 = (ep_id >= 0) & r2_ok
            raw_r2 = (p_ank_r2_xz - c_at) / ctx["sigma_r2_L"][:, None]
            w_r2 = np.where(active_r2, ctx["sqrt_wL"] * np.sqrt(planted), 0.0)
            sc_r2 = _blk_scale(ctx, f"R2_LEG_{side}")
            if sc_r2 != 0.0:
                items.append((
                    f"R2_LEG_{side}",
                    (raw_r2 * w_r2[:, None]).ravel() * sc_r2,
                    {"raw_whitened": np.where(active_r2[:, None], raw_r2, 0.0), "w_bal": (w_r2 * sc_r2) ** 2, "t_s": ctx["t_L"], "sigma": ctx["sigma_r2_L"], "is_data": True} if return_meta else None,
                ))

        sc_r6 = _blk_scale(ctx, f"R6_KNEE_{side}")
        if do_r6_torso and _effective_r6_enabled(ctx) and sc_r6 != 0.0:
            i_th = ctx["slot_idx"][th]
            i_sh = ctx["slot_idx"][sh]
            ang_th = float(x[im["phi_start"] + i_th]) - _eval_drift(ctx, i_th, ctx["b_L"], x)
            ang_sh = float(x[im["phi_start"] + i_sh]) - _eval_drift(ctx, i_sh, ctx["b_L"], x)
            dw = _rot_y_vec_batch(ang_th, ctx["w_L"][th]) - _rot_y_vec_batch(ang_sh, ctx["w_L"][sh])
            sw = np.where(kn_ok, ctx[f"sw_kn_{side}"], 0.0)
            inv_z = ctx[f"inv_sig_r6_z_{side}"]
            inv_tw = ctx[f"inv_sig_r6_tw_{side}"]
            tw_dot = np.sum(r_th[:, :, 0] * r_sh[:, :, 2], axis=1)
            if ctx["knee_hinge_mode"] == "v2_r6":
                wy = np.sum(dw * r_th[:, :, 1], axis=1) / 0.45
                wz = np.sum(dw * r_th[:, :, 2], axis=1) * inv_z
                wt = tw_dot * inv_tw
                raw_kn = np.column_stack([wy, wz, wt])
                sig_kn = 0.45
            else:
                s2 = 0.7071067811865475
                wy_p = np.sum(dw * r_th[:, :, 1], axis=1) * inv_z * s2
                wz_p = np.sum(dw * r_th[:, :, 2], axis=1) * inv_z * s2
                wy_c = np.sum(dw * r_sh[:, :, 1], axis=1) * inv_z * s2
                wz_c = np.sum(dw * r_sh[:, :, 2], axis=1) * inv_z * s2
                wt = tw_dot * inv_tw
                raw_kn = np.column_stack([wy_p, wz_p, wy_c, wz_c, wt])
                sig_kn = 0.55
            items.append((
                f"R6_KNEE_{side}",
                (raw_kn * sw[:, None]).ravel() * sc_r6,
                {"raw_whitened": np.where(kn_ok[:, None], raw_kn, 0.0), "w_bal": (sw * sc_r6) ** 2, "t_s": ctx["t_L"], "sigma": sig_kn, "is_data": True} if return_meta else None,
            ))

    if do_r2_r3:
        # Single flat physical floor y_floor with decoupled common/differential contact (Option B)
        has_l = "L" in p_sole_y
        has_r = "R" in p_sole_y
        e_L = (p_sole_y["L"] - y_floor) if has_l else np.zeros(mL, dtype=np.float64)
        e_R = (p_sole_y["R"] - y_floor) if has_r else np.zeros(mL, dtype=np.float64)
        use_orth_r3 = bool(np.any(ctx["sigma_r3_com_L"] != ctx["sigma_r3_diff_L"]))
        w3_L, w3_R = _r3_per_side_weights(ctx)
        if use_orth_r3 and has_l and has_r:
            if ctx["fix_r3_partial_ds"]:
                r3_L_vec, r3_R_vec, raw_r3_L, raw_r3_R = _r3_orth_apply(ctx, e_L, e_R, return_raw=True)
                sig_r3_meta = ctx["sigma_r3_com_L"]
            else:
                r3_L_vec, r3_R_vec = _r3_orth_apply(ctx, e_L, e_R)
                raw_r3_L = e_L / ctx["sigma_r3_L"]
                raw_r3_R = e_R / ctx["sigma_r3_L"]
                sig_r3_meta = ctx["sigma_r3_L"]
        else:
            r3_L_vec = (e_L / ctx["sigma_r3_L"]) * w3_L
            r3_R_vec = (e_R / ctx["sigma_r3_L"]) * w3_R
            raw_r3_L = e_L / ctx["sigma_r3_L"]
            raw_r3_R = e_R / ctx["sigma_r3_L"]
            sig_r3_meta = ctx["sigma_r3_L"]
        sc_r3_l = _blk_scale(ctx, "R3_FLOOR_L")
        sc_r3_r = _blk_scale(ctx, "R3_FLOOR_R")
        fl_L = ctx.get("floor_L_mask", ctx["leg_L_mask"])
        fl_R = ctx.get("floor_R_mask", ctx["leg_R_mask"])
        if has_l and sc_r3_l != 0.0:
            m_r3_L = {"raw_whitened": np.where(fl_L, raw_r3_L, 0.0), "w_bal": (w3_L * sc_r3_l) ** 2, "t_s": ctx["t_L"], "sigma": sig_r3_meta, "is_data": True}
            if ctx["fix_r3_partial_ds"] and use_orth_r3 and has_r:
                m_r3_L["sigma_com"] = ctx["sigma_r3_com_L"]
                m_r3_L["sigma_diff"] = ctx["sigma_r3_diff_L"]
            items.append(("R3_FLOOR_L", r3_L_vec * sc_r3_l, m_r3_L if return_meta else None))
        if has_r and sc_r3_r != 0.0:
            m_r3_R = {"raw_whitened": np.where(fl_R, raw_r3_R, 0.0), "w_bal": (w3_R * sc_r3_r) ** 2, "t_s": ctx["t_L"], "sigma": sig_r3_meta, "is_data": True}
            if ctx["fix_r3_partial_ds"] and use_orth_r3 and has_l:
                m_r3_R["sigma_com"] = ctx["sigma_r3_com_L"]
                m_r3_R["sigma_diff"] = ctx["sigma_r3_diff_L"]
            items.append(("R3_FLOOR_R", r3_R_vec * sc_r3_r, m_r3_R if return_meta else None))

    if do_r6_torso:
        # Split torso priors: PT_twist, PT_sag, PT_copl, plus optional PT_whinge / PT_qlean
        for pt_name, pt_arr in _eval_torso_prior_block(ctx, x, rW_L):
            items.append((pt_name, pt_arr, None))
    return items, episodes_L, episodes_R


def _eval_svf_edge(
    ctx: dict[str, Any],
    x: np.ndarray,
    r_right: dict[str, np.ndarray],
    p: str,
    c: str,
    ry_ang_S: dict[str, np.ndarray],
    *,
    return_meta: bool = False,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    im = ctx["idx_map"]
    sig_r5 = _svf_edge_sigma(ctx, p)
    inv_r5 = 1.0 / sig_r5
    us, ue = im["u_slices"][(p, c)]
    obs = ctx["edge_obs_S"][(p, c)]
    uc_b = x[us:ue] if p == "HEAD" else x[us + 3:ue]
    uc_rt = r_right[c] @ uc_b
    ac_rt = ctx["a_S"][c] + ctx["kt_S"][c] @ uc_rt
    ac_w = _rot_y_vec_batch(ry_ang_S[c], ac_rt)
    if p == "HEAD":
        l_head, l_neck = _unpack_bones_from_x(ctx, x)[:2]
        a_neck_h = ctx["a_S"]["HEAD"] + ctx["kt_S"]["HEAD"] @ np.array([0.0, -l_neck, l_head])
        raw_e = (a_neck_h - ac_w) * inv_r5
    else:
        up_b = x[us:us + 3]
        up_rt = r_right[p] @ up_b
        ap_rt = ctx["a_S"][p] + ctx["kt_S"][p] @ up_rt
        ap_w = _rot_y_vec_batch(ry_ang_S[p], ap_rt)
        raw_e = (ap_w - ac_w) * inv_r5
    if p == "HEAD" and ctx.get("eff_ch_rot_scale", False):
        sw_hc = ctx["sqrt_wS"] * ctx["ch_sqrt_rot_scale_S"]
        wb_hc = ctx["w_S_bal"] * ctx["ch_rot_scale_S"]
    else:
        sw_hc = ctx["sqrt_wS"]
        wb_hc = ctx["w_S_bal"]
    sc_svf = _blk_scale(ctx, f"SVF_{p}_{c}")
    r_flat = (raw_e * np.where(obs, sw_hc, 0.0)[:, None]).ravel() * sc_svf
    if return_meta:
        if p == "HEAD":
            ap_w_m = a_neck_h
        else:
            ap_w_m = ap_w
        e_mag_p = np.sum(ap_w_m * ap_w_m, axis=1)
        e_mag_c = np.sum(ac_w * ac_w, axis=1)
        sig_drive = np.sqrt(0.5 * (e_mag_p + e_mag_c))
        meta = {
            "raw_whitened": np.where(obs[:, None], raw_e, 0.0),
            "drive_mps2": np.where(obs, sig_drive, 0.0),
            "w_bal": np.where(obs, wb_hc * (sc_svf * sc_svf), 0.0),
            "t_s": ctx["t_S"],
            "sigma": sig_r5,
            "is_data": True,
        }
    else:
        meta = None
    return r_flat, meta


def _eval_small_priors(
    ctx: dict[str, Any],
    x: np.ndarray,
    r_right: dict[str, np.ndarray] | None = None,
) -> list[tuple[str, np.ndarray]]:
    im = ctx["idx_map"]
    bm = ctx.get("block_mode", "all")
    has_bs = ctx.get("block_scales") is not None
    out: list[tuple[str, np.ndarray]] = []
    _, _, _, _, _, w_hip, _, _, _, _ = _unpack_bones_from_x(ctx, x)

    def _emit(nm: str, arr: np.ndarray) -> None:
        sc = _blk_scale(ctx, nm)
        if sc != 0.0:
            out.append((nm, arr * sc))

    if bm in ("all", "block1_heading", "block3_bones"):
        if _blk_scale(ctx, "PRIOR_HIP_WIDTH_R5") != 0.0:
            if ctx["mS"] > 0 and ("HIP", "L_TH") in im["u_slices"] and ("HIP", "R_TH") in im["u_slices"]:
                ul_s, _ = im["u_slices"][("HIP", "L_TH")]
                ur_s, _ = im["u_slices"][("HIP", "R_TH")]
                _emit("PRIOR_HIP_WIDTH_R5", np.array([((x[ur_s] - x[ul_s]) - w_hip) / 0.10]))

    if bm in ("all", "block3_bones") and _blk_scale(ctx, "PRIOR_BONES") != 0.0:
        # Zero forced proportion priors in FTS: generic SlimeVR ratios stay in x0 only,
        # structural constants (h_ak=0.062, l_hp=0.042, d_sp=0.0) are fixed, and w_hp
        # comes from Pass 1 strap_4_2hz pure SCoRE ||u_HIP_R_TH - u_HIP_L_TH||.
        _emit("PRIOR_BONES", np.zeros(0, dtype=np.float64))

    psi0 = float(x[im["psi0"]])
    cor_bow = float(x[im["coronal_bow_rad"]]) if im["coronal_bow_rad"] >= 0 else 0.0
    if _blk_scale(ctx, "PRIOR_GAUGE") != 0.0:
        gauge_list: list[float] = []
        if bm in ("all", "block1_heading"):
            gauge_list.append(_wrap_rad(psi0 - ctx["psi0_init"]) / 1.50)
        # Missing waist uses parameter-free flex_w68 (no w6t parameter or prior).
        if bm in ("all", "block3_bones"):
            if im["coronal_bow_rad"] >= 0:
                gauge_list.append(cor_bow / (3.0 * _DEG2RAD))
            if im["d_r2"] >= 0 and ctx["r2_global_yaw_mode"] == "decouple_soft":
                gauge_list.append(float(x[im["d_r2"]]) / _DEFAULT_R2_SOFT_SIGMA_RAD)
        if gauge_list:
            _emit("PRIOR_GAUGE", np.array(gauge_list, dtype=np.float64))

    if has_bs and _blk_scale(ctx, "PRIOR_GAUGE_BONES") != 0.0:
        gb_list: list[float] = []
        if im["coronal_bow_rad"] >= 0:
            gb_list.append(cor_bow / (3.0 * _DEG2RAD))
        if im["d_r2"] >= 0 and ctx["r2_global_yaw_mode"] == "decouple_soft":
            gb_list.append(float(x[im["d_r2"]]) / _DEFAULT_R2_SOFT_SIGMA_RAD)
        if gb_list:
            _emit("PRIOR_GAUGE_BONES", np.array(gb_list, dtype=np.float64))

    dy_vec = x[im["dy_start"]:im["dy_start"] + ctx["k_imu"]]
    dxz_vec = x[im["dxz_start"]:im["dxz_start"] + 2 * ctx["k_imu"]].reshape(-1, 2)
    if bm in ("all", "block2_mounts"):
        if _blk_scale(ctx, "PRIOR_DY") != 0.0:
            _emit("PRIOR_DY", _wrap_rad(dy_vec) / ctx["sig_dy"])
        if _blk_scale(ctx, "PRIOR_DXZ") != 0.0:
            _emit("PRIOR_DXZ", np.column_stack([dxz_vec[:, 0] / ctx["sig_dx"], dxz_vec[:, 1] / ctx["sig_dz"]]).ravel())
        if bm == "block2_mounts" and dy_vec.size > 0 and _blk_scale(ctx, "PRIOR_DY_MEAN_GAUGE") != 0.0:
            # Exact orthogonal gauge pin: mean(dy) = 0 inside Block 2 so R6/sag_CH only
            # adjust relative azimuths and never pump v_gauge = [-1 on psi0, +1 on dy].
            _emit("PRIOR_DY_MEAN_GAUGE", np.array([float(np.mean(_wrap_rad(dy_vec))) / 1e-3]))

    if has_bs:
        si = ctx["slot_idx"]
        t_idx = [si[s] for s in TORSO_IMUS if s in si]
        l_idx = [si[s] for s in ("L_TH", "R_TH", "L_SH", "R_SH") if s in si]
        if t_idx and _blk_scale(ctx, "PRIOR_DY_TORSO_ZERO") != 0.0:
            _emit("PRIOR_DY_TORSO_ZERO", np.array([float(np.mean(_wrap_rad(dy_vec[t_idx]))) / 1e-3]))
        if t_idx and _blk_scale(ctx, "PRIOR_DXZ_TORSO") != 0.0:
            ti = np.asarray(t_idx, dtype=np.int64)
            _emit("PRIOR_DXZ_TORSO", np.column_stack([dxz_vec[ti, 0] / ctx["sig_dx"][ti], dxz_vec[ti, 1] / ctx["sig_dz"][ti]]).ravel())
        if l_idx and _blk_scale(ctx, "PRIOR_DXZ_LEGS") != 0.0:
            li = np.asarray(l_idx, dtype=np.int64)
            _emit("PRIOR_DXZ_LEGS", np.column_stack([dxz_vec[li, 0] / ctx["sig_dx"][li], dxz_vec[li, 1] / ctx["sig_dz"][li]]).ravel())
        if _blk_scale(ctx, "PRIOR_DY_COH_TORSO") != 0.0:
            tc_list: list[float] = []
            if "CHEST" in si and "WAIST" in si and "HIP" in si:
                tc_list.append(_wrap_rad(dy_vec[si["CHEST"]] - dy_vec[si["WAIST"]]) / 0.12)
                tc_list.append(_wrap_rad(dy_vec[si["WAIST"]] - dy_vec[si["HIP"]]) / 0.12)
            elif "CHEST" in si and "HIP" in si:
                tc_list.append(_wrap_rad(dy_vec[si["CHEST"]] - dy_vec[si["HIP"]]) / 0.12)
            if tc_list:
                _emit("PRIOR_DY_COH_TORSO", np.array(tc_list, dtype=np.float64))
        if _blk_scale(ctx, "PRIOR_DY_COH_LEGS") != 0.0 and "HIP" in si:
            lc_list: list[float] = []
            dy_hp = dy_vec[si["HIP"]]
            inv_bilat = math.sqrt(2.0) / 0.15
            for sl_l, sl_r in (("L_TH", "R_TH"), ("L_SH", "R_SH")):
                if sl_l in si and sl_r in si:
                    d_l = _wrap_rad(dy_vec[si[sl_l]] - dy_hp)
                    d_r = _wrap_rad(dy_vec[si[sl_r]] - dy_hp)
                    lc_list.append(0.5 * (d_l + d_r) * inv_bilat)
            if lc_list:
                _emit("PRIOR_DY_COH_LEGS", np.array(lc_list, dtype=np.float64))
        if _blk_scale(ctx, "PRIOR_LEG_GRAV_OBSC") != 0.0 and ctx.get("leg_grav_obsc_rows"):
            rr_use = _compute_r_right(ctx, x) if r_right is None else r_right
            lg_list: list[float] = []
            for sl in ("L_TH", "R_TH", "L_SH", "R_SH"):
                if sl in ctx["leg_grav_obsc_rows"] and sl in rr_use:
                    g_m, sig_r, sig_p = ctx["leg_grav_obsc_rows"][sl]
                    g_b = rr_use[sl].T @ g_m
                    lg_list.append(float(g_b[0]) / sig_r)
                    lg_list.append(float(g_b[2]) / sig_p)
            if lg_list:
                _emit("PRIOR_LEG_GRAV_OBSC", np.array(lg_list, dtype=np.float64))

    if bm in ("all", "block1_heading") and _blk_scale(ctx, "PRIOR_U") != 0.0:
        u_diff = x[im["u_start"]:im["u_end"]] - ctx["u_prior_vec"]
        u_inv_sig = np.tile(np.array([1.0 / 0.07, 1.0 / 0.20, 1.0 / 0.09]), u_diff.size // 3)
        for (p, c), (us, ue) in im["u_slices"].items():
            if c in ("L_SH", "R_SH"):
                rel_cx = (us - im["u_start"]) + 3
                if rel_cx < u_inv_sig.size:
                    u_inv_sig[rel_cx] = 0.0
        _emit("PRIOR_U", u_diff * u_inv_sig)

    if has_bs and _blk_scale(ctx, "PRIOR_U_ISO") != 0.0 and ctx.get("p1_iso_u_ridge_m") is not None:
        # Exact SO(3) norm equivalence: ||r_right @ u_b||_2 == ||u_b||_2 with zero phi/dy coupling.
        sig_iso = float(ctx["p1_iso_u_ridge_m"])
        if sig_iso > 1e-6 and im["u_end"] > im["u_start"]:
            _emit("PRIOR_U_ISO", x[im["u_start"]:im["u_end"]] / sig_iso)

    if bm in ("all", "block2_mounts") and _blk_scale(ctx, "PRIOR_DY_COH") != 0.0:
        coh_list: list[float] = []
        si = ctx["slot_idx"]
        if "CHEST" in si and "WAIST" in si and "HIP" in si:
            coh_list.append(_wrap_rad(dy_vec[si["CHEST"]] - dy_vec[si["WAIST"]]) / 0.12)
            coh_list.append(_wrap_rad(dy_vec[si["WAIST"]] - dy_vec[si["HIP"]]) / 0.12)
        elif "CHEST" in si and "HIP" in si:
            coh_list.append(_wrap_rad(dy_vec[si["CHEST"]] - dy_vec[si["HIP"]]) / 0.12)
        if "HIP" in si:
            dy_hp = dy_vec[si["HIP"]]
            if ctx["use_bilateral_dy_coh"]:
                inv_bilat = math.sqrt(2.0) / 0.15
                for sl_l, sl_r in (("L_TH", "R_TH"), ("L_SH", "R_SH")):
                    if sl_l in si and sl_r in si:
                        d_l = _wrap_rad(dy_vec[si[sl_l]] - dy_hp)
                        d_r = _wrap_rad(dy_vec[si[sl_r]] - dy_hp)
                        coh_list.append(0.5 * (d_l + d_r) * inv_bilat)
            else:
                for sl in ("L_TH", "R_TH", "L_SH", "R_SH"):
                    if sl in si:
                        coh_list.append(_wrap_rad(dy_vec[si[sl]] - dy_hp) / 0.15)
        _emit("PRIOR_DY_COH", np.array(coh_list, dtype=np.float64))

    if bm in ("all", "block1_heading") and _blk_scale(ctx, "PRIOR_DRIFT") != 0.0:
        n_fk = ctx["n_free_k"]
        n_knots = len(ctx["knot_t"])
        eff_dm = ctx["eff_drift_mode"]
        drift_priors: list[float] = []
        if eff_dm == "linear" and n_fk == 1:
            sig_rate_rps = (float(ctx["r8_drift_rate_prior_dpm"]) / 60.0) * _DEG2RAD
            inv_rate = 1.0 / max(sig_rate_rps, 1e-9)
            for i in range(ctx["k_imu"]):
                base = im["drift_start"] + i * n_fk
                drift_priors.append(float(x[base]) * inv_rate)
        elif eff_dm == "spline_t0" and n_fk > 0 and n_knots >= 2:
            sig_rate_rps = (float(ctx["r8_drift_rate_prior_dpm"]) / 60.0) * _DEG2RAD
            sig_rate_rps = max(sig_rate_rps, 1e-9)
            sig_qbi_rps = max(0.25 * sig_rate_rps, 0.005 * _DEG2RAD)
            dt_seg = np.maximum(np.diff(ctx["knot_t"]), 1e-6)
            tot_dt = max(float(ctx["knot_t"][-1] - ctx["knot_t"][0]), 1.0)
            sig_seg = sig_rate_rps * np.sqrt(tot_dt / dt_seg)
            if n_knots >= 3:
                mid_dt = np.maximum(0.5 * (dt_seg[:-1] + dt_seg[1:]), 1.0)
                sig_qbi_vec = sig_qbi_rps * np.sqrt(mid_dt / _DEFAULT_DRIFT_QBI_DT_REF_S)
                low_info = ctx.get("seg_low_info", np.zeros(dt_seg.size, dtype=bool))
                if len(low_info) == dt_seg.size:
                    curv_mult = np.where(low_info[:-1] | low_info[1:], _DEFAULT_DRIFT_LOW_INFO_CURV_DAMP, 1.0)
                else:
                    curv_mult = np.ones(n_knots - 2, dtype=np.float64)
            else:
                sig_qbi_vec = np.zeros(0, dtype=np.float64)
                curv_mult = np.zeros(0, dtype=np.float64)
            for i in range(ctx["k_imu"]):
                full_c = np.zeros(n_knots, dtype=np.float64)
                base = im["drift_start"] + i * n_fk
                full_c[ctx["free_cols"]] = x[base:base + n_fk]
                rates = np.diff(full_c) / dt_seg
                drift_priors.extend((rates / sig_seg).tolist())
                if n_knots >= 3:
                    drift_priors.extend((((rates[1:] - rates[:-1]) / sig_qbi_vec) * curv_mult).tolist())
        elif eff_dm == "spline_old" and n_fk > 0 and n_knots >= 2:
            inv_bias = 1.0 / (_DEFAULT_R8_SIGMA_BIAS_DEG * _DEG2RAD)
            inv_qbi = 1.0 / (_DEFAULT_R8_Q_BI_DEG * _DEG2RAD)
            dt_seg = np.maximum(np.diff(ctx["knot_t"]), 1e-6)
            tot_dt = max(float(ctx["knot_t"][-1] - ctx["knot_t"][0]), 1.0)
            for i in range(ctx["k_imu"]):
                full_c = np.zeros(n_knots, dtype=np.float64)
                base = im["drift_start"] + i * n_fk
                full_c[ctx["free_cols"]] = x[base:base + n_fk]
                z_rate = ((full_c[-1] - full_c[0]) / tot_dt) * inv_bias
                drift_priors.append(z_rate)
                if n_knots >= 3:
                    rates = np.diff(full_c) / dt_seg
                    mid_dt = np.maximum(0.5 * (dt_seg[:-1] + dt_seg[1:]), 1.0)
                    drift_priors.extend(((rates[1:] - rates[:-1]) * inv_qbi / np.sqrt(mid_dt)).tolist())
        _emit("PRIOR_DRIFT", np.array(drift_priors, dtype=np.float64))
    return out


def _eval_residuals_core(
    ctx: dict[str, Any],
    x: np.ndarray,
    *,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    im = ctx["idx_map"]
    bm = ctx.get("block_mode", "all")
    r_right = _compute_r_right(ctx, x)
    parts: list[np.ndarray] = []
    slices: dict[str, tuple[int, int]] = {}
    channels: dict[str, dict[str, Any]] = {}
    offset = 0

    def _push(name: str, arr: np.ndarray, meta: dict[str, Any] | None = None) -> None:
        nonlocal offset
        flat = np.asarray(arr, dtype=np.float64).ravel()
        parts.append(flat)
        slices[name] = (offset, offset + flat.size)
        if return_details and meta is not None:
            channels[name] = meta
        offset += flat.size

    sc_r1 = _blk_scale(ctx, "R1_HEAD")
    if bm in ("all", "block3_bones") and sc_r1 != 0.0:
        r1, m1 = _eval_r1_head(ctx, x, return_meta=return_details)
        if r1.size > 0:
            if return_details and m1 is not None and sc_r1 != 1.0:
                m1 = dict(m1, w_bal=m1["w_bal"] * (sc_r1 * sc_r1))
            _push("R1_HEAD", r1 * sc_r1, m1)

    episodes_L = np.zeros((0, 2), dtype=np.float64)
    episodes_R = np.zeros((0, 2), dtype=np.float64)
    if bm in ("all", "block2_mounts", "block3_bones"):
        low_items, episodes_L, episodes_R = _eval_lower_block(ctx, x, r_right, return_meta=return_details)
        for name, arr, meta in low_items:
            _push(name, arr, meta)

    if bm in ("all", "block1_heading") and ctx["mS"] > 0 and ctx["svf_edges"]:
        ry_ang_S = None
        for p, c in ctx["svf_edges"]:
            nm = f"SVF_{p}_{c}"
            if _blk_scale(ctx, nm) == 0.0:
                continue
            if ry_ang_S is None:
                ry_ang_S = {
                    s: float(x[im["phi_start"] + i]) - _eval_drift(ctx, i, ctx["b_S"], x)
                    for i, s in enumerate(ctx["active_imus"])
                }
            arr, meta = _eval_svf_edge(ctx, x, r_right, p, c, ry_ang_S, return_meta=return_details)
            _push(nm, arr, meta)

    for name, arr in _eval_small_priors(ctx, x, r_right=r_right):
        _push(name, arr, None)

    r_all = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
    if return_details:
        return r_all, {
            "slices": slices,
            "channels": channels,
            "episodes_L": episodes_L,
            "episodes_R": episodes_R,
        }
    return r_all


def _eval_ry_ang_S(ctx: dict[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
    im = ctx["idx_map"]
    return {
        s: float(x[im["phi_start"] + i]) - _eval_drift(ctx, i, ctx["b_S"], x)
        for i, s in enumerate(ctx["active_imus"])
    }


def _build_svf_outer_sw(
    ctx: dict[str, Any],
    slices: dict[str, tuple[int, int]] | None,
) -> dict[str, np.ndarray]:
    """Return per-SVF-block per-tick outer sqrt-weights matching _eval_svf_edge."""
    if slices is None:
        return {}
    out: dict[str, np.ndarray] = {}
    for p, c in ctx["svf_edges"]:
        nm = f"SVF_{p}_{c}"
        if nm not in slices:
            continue
        obs = ctx["edge_obs_S"][(p, c)]
        if p == "HEAD" and ctx.get("eff_ch_rot_scale", False):
            sw_hc = ctx["sqrt_wS"] * ctx["ch_sqrt_rot_scale_S"]
        else:
            sw_hc = ctx["sqrt_wS"]
        sc_svf = _blk_scale(ctx, nm)
        out[nm] = np.where(obs, sw_hc, 0.0) * sc_svf
    return out


def _irls_weights_and_cost(
    r: np.ndarray,
    loss: str,
    f_scale: float,
    slices: dict[str, tuple[int, int]] | None = None,
    iso_cauchy_svf: bool = False,
    ctx: dict[str, Any] | None = None,
    svf_outer_sw: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Return IRLS weights and robust cost.

    Applies Huber/Cauchy strictly to data channels; keeps MAP PRIOR_* blocks
    quadratic (w = 1.0) so Gaussian priors never flatten and allow dy/dxz runaway.
    When iso_cauchy_svf=True, applies loss to the 3D vector norm ||r||_2 on SVF_*
    channels for exact SO(2) rigidity (finite at ||r|| = 0). When svf_outer_sw
    or ctx is provided, evaluates SVF_* isotropic loss on the un-diluted physical
    residual using per-tick f_eff = sw_t * c_svf while preserving exact outer w_t.
    """
    z = (r / f_scale) ** 2
    if loss == "soft_l1":
        sq = np.sqrt(1.0 + z)
        w = 1.0 / sq
        c_vec = (f_scale * f_scale) * (sq - 1.0)
    elif loss == "cauchy":
        w = 1.0 / (1.0 + z)
        c_vec = 0.5 * (f_scale * f_scale) * np.log1p(z)
    else:
        return np.ones_like(r), float(0.5 * np.sum(r * r))

    sw_map: dict[str, np.ndarray] | None = None
    if iso_cauchy_svf and slices is not None:
        if svf_outer_sw is not None:
            sw_map = svf_outer_sw
        elif ctx is not None:
            sw_map = _build_svf_outer_sw(ctx, slices)
    c_svf = 3.0 if loss == "cauchy" else (2.0 if loss == "soft_l1" else float(f_scale))

    cost_adj = 0.0
    if slices is not None:
        fs2 = f_scale * f_scale
        for nm, (rs, re) in slices.items():
            if nm.startswith("PRIOR_"):
                w[rs:re] = 1.0
                c_vec[rs:re] = 0.5 * (r[rs:re] * r[rs:re])
            elif iso_cauchy_svf and nm.startswith("SVF_") and (re > rs) and ((re - rs) % 3 == 0):
                r3 = r[rs:re].reshape(-1, 3)
                r3_n2 = np.sum(r3 * r3, axis=1)
                sw_t = sw_map.get(nm) if sw_map is not None else None
                if sw_t is not None and sw_t.shape[0] == r3.shape[0]:
                    pos = sw_t > 1e-12
                    f_eff = np.where(pos, sw_t * c_svf, 1.0)
                    fs2_t = f_eff * f_eff
                    z3 = np.where(pos, r3_n2 / fs2_t, 0.0)
                    if loss == "soft_l1":
                        sq3 = np.sqrt(1.0 + z3)
                        w3 = np.where(pos, 1.0 / sq3, 1.0)
                        c3 = np.where(pos, fs2_t * (sq3 - 1.0), 0.5 * r3_n2)
                    else:
                        w3 = np.where(pos, 1.0 / (1.0 + z3), 1.0)
                        c3 = np.where(pos, 0.5 * fs2_t * np.log1p(z3), 0.5 * r3_n2)
                else:
                    z3 = r3_n2 / fs2
                    if loss == "soft_l1":
                        sq3 = np.sqrt(1.0 + z3)
                        w3 = 1.0 / sq3
                        c3 = fs2 * (sq3 - 1.0)
                    else:
                        w3 = 1.0 / (1.0 + z3)
                        c3 = 0.5 * fs2 * np.log1p(z3)
                w[rs:re] = np.repeat(w3, 3)
                cost_adj += float(np.sum(c3)) - float(np.sum(c_vec[rs:re]))
    return w, float(np.sum(c_vec) + cost_adj)


def _slot_cols(ctx: dict[str, Any], s: str) -> list[int]:
    im = ctx["idx_map"]
    i = ctx["slot_idx"][s]
    cols = [im["phi_start"] + i, im["dy_start"] + i, im["dxz_start"] + 2 * i, im["dxz_start"] + 2 * i + 1]
    if ctx["n_free_k"] > 0:
        base = im["drift_start"] + i * ctx["n_free_k"]
        cols.extend(range(base, base + ctx["n_free_k"]))
    return cols


def _accumulate_block_normal_eqs(
    ctx: dict[str, Any],
    x: np.ndarray,
    r_base: np.ndarray,
    w_base: np.ndarray,
    slices: dict[str, tuple[int, int]],
    H: np.ndarray,
    g: np.ndarray,
) -> None:
    """Fast exact block-sparse J^T W J and J^T W r accumulation (never allocates 450k x 122!).

    Uses:
    - Exact analytical Jacobian for all SVF u_p, u_c, phi_p, phi_c, and drift spline columns.
    - Exact analytical Jacobian for y_floor in R3 (single flat floor, Option B).
    - Drift spline chain rule in R2/R3/R6: d/d(drift[s,c]) = -b_L[:,c] * d/d(ang_s(t)).
    - Single-slot rotation caching for non-SVF FD columns.
    """
    im = ctx["idx_map"]
    eps_fd = 1e-6

    def _add_dense_block(cols: list[int], r_slice: np.ndarray, w_slice: np.ndarray, eval_fn) -> None:
        m = r_slice.size
        nc = len(cols)
        if m == 0 or nc == 0:
            return
        J = np.zeros((m, nc), dtype=np.float64)
        for a, j in enumerate(cols):
            if (ctx["ub"][j] - ctx["lb"][j]) <= 1e-12:
                continue
            h = eps_fd * max(1.0, abs(float(x[j])))
            if x[j] + h > ctx["ub"][j]:
                h = -h
            xp = x.copy()
            xp[j] = x[j] + h
            J[:, a] = (eval_fn(xp) - r_slice) / h
        wJ = J * w_slice[:, None]
        idx = np.asarray(cols, dtype=np.int64)
        H[np.ix_(idx, idx)] += J.T @ wJ
        g[idx] += wJ.T @ r_slice

    bone_cols = list(range(im["bones_start"], im["bones_start"] + im["n_bones"])) if not ctx["lock_cal_bones"] else []

    # 1. R1_HEAD (bones only when frozen; full torso coupling when r1_head_coupled=True)
    if "R1_HEAD" in slices:
        sc_r1 = _blk_scale(ctx, "R1_HEAD")
        if ctx["r1_head_coupled"]:
            r1_cols = list(bone_cols) + [im["psi0"]]
            if im["w6t"] >= 0:
                r1_cols.append(im["w6t"])
            for s in ("CHEST", "WAIST", "HIP"):
                if s in ctx["slot_idx"]:
                    r1_cols.extend(_slot_cols(ctx, s))
        else:
            r1_cols = bone_cols
        if r1_cols and sc_r1 != 0.0:
            rs, re = slices["R1_HEAD"]
            _add_dense_block(
                r1_cols,
                r_base[rs:re],
                w_base[rs:re],
                lambda xp, _sc=sc_r1: _eval_r1_head(ctx, xp)[0] * _sc,
            )

    # 2. Lower kinematics block (R2/R3/R6/PT_*) with fast analytical floor/drift handling
    low_names = [
        nm for nm in (
            ("R2_LEG_L", "R6_KNEE_L", "R2_LEG_R", "R6_KNEE_R", "R3_FLOOR_L", "R3_FLOOR_R") + _TORSO_PRIOR_NAMES
        ) if nm in slices
    ]
    if low_names and ctx["mL"] > 0 and ctx["has_chest"] and ctx["has_hip"]:
        bm = ctx.get("block_mode", "all")
        has_bs = ctx.get("block_scales") is not None
        do_r2_r3 = any(nm in slices for nm in ("R2_LEG_L", "R2_LEG_R", "R3_FLOOR_L", "R3_FLOOR_R")) if has_bs else (bm in ("all", "block3_bones"))
        do_r6_torso = any(nm in slices for nm in ("R6_KNEE_L", "R6_KNEE_R") + _TORSO_PRIOR_NAMES) if has_bs else (bm in ("all", "block2_mounts"))
        mL = ctx["mL"]
        r_right_0 = _compute_r_right(ctx, x)
        # Precompute baseline per-slot M_s = rt_L[s] @ r_right[s], ang_s, and rW_L[s]
        M_0 = {s: ctx["rt_L"][s] @ r_right_0[s] for s in ctx["active_imus"]}
        ang_0 = {
            s: float(x[im["phi_start"] + i]) - _eval_drift(ctx, i, ctx["b_L"], x)
            for i, s in enumerate(ctx["active_imus"])
        }
        rW_0 = {s: _rot_y_mat_batch(ang_0[s], M_0[s]) for s in ctx["active_imus"]}

        # Separate non-drift columns (evaluated cleanly) and drift columns (chain rule from ang_s!)
        y_floor_col = im["y_floor"]
        base_cols = list(bone_cols) + [im["psi0"]]
        if im["w6t"] >= 0:
            base_cols.append(im["w6t"])
        if im["coronal_bow_rad"] >= 0:
            base_cols.append(im["coronal_bow_rad"])
        if im["d_r2"] >= 0:
            base_cols.append(im["d_r2"])
        for i, s in enumerate(ctx["active_imus"]):
            base_cols.extend([im["phi_start"] + i, im["dy_start"] + i, im["dxz_start"] + 2 * i, im["dxz_start"] + 2 * i + 1])

        # Exact analytical R3 floor column + FD for active base_cols + active drift cols only
        low_cols = [j for j in base_cols if (ctx["ub"][j] - ctx["lb"][j]) > 1e-12]
        low_cols.append(y_floor_col)
        n_fk = ctx["n_free_k"]
        if n_fk > 0:
            for i in range(ctx["k_imu"]):
                b0 = im["drift_start"] + i * n_fk
                for c_k in range(n_fk):
                    if (ctx["ub"][b0 + c_k] - ctx["lb"][b0 + c_k]) > 1e-12:
                        low_cols.append(b0 + c_k)
        col_pos = {j: a for a, j in enumerate(low_cols)}

        r_low = np.concatenate([r_base[slices[nm][0]:slices[nm][1]] for nm in low_names])
        w_low = np.concatenate([w_base[slices[nm][0]:slices[nm][1]] for nm in low_names])
        m_low = r_low.size
        J_low = np.zeros((m_low, len(low_cols)), dtype=np.float64)

        # Row offsets inside r_low
        l_off: dict[str, tuple[int, int]] = {}
        cur = 0
        for nm in low_names:
            ln = slices[nm][1] - slices[nm][0]
            l_off[nm] = (cur, cur + ln)
            cur += ln

        # Analytical y_floor in R3 (exact for both isotropic & orthogonal common/diff!)
        w3_L_an, w3_R_an = _r3_per_side_weights(ctx)
        use_orth_r3 = bool(np.any(ctx["sigma_r3_com_L"] != ctx["sigma_r3_diff_L"]))
        sc_r3l_an = _blk_scale(ctx, "R3_FLOOR_L")
        sc_r3r_an = _blk_scale(ctx, "R3_FLOOR_R")
        if use_orth_r3 and "R3_FLOOR_L" in l_off and "R3_FLOOR_R" in l_off:
            aL0, aL1 = l_off["R3_FLOOR_L"]
            aR0, aR1 = l_off["R3_FLOOR_R"]
            ones_m = np.ones(mL, dtype=np.float64)
            jy_L, jy_R = _r3_orth_apply(ctx, -ones_m, -ones_m)
            J_low[aL0:aL1, col_pos[y_floor_col]] = jy_L * sc_r3l_an
            J_low[aR0:aR1, col_pos[y_floor_col]] = jy_R * sc_r3r_an
        else:
            if "R3_FLOOR_L" in l_off:
                a0, a1 = l_off["R3_FLOOR_L"]
                wl = w3_L_an / ctx["sigma_r3_L"]
                J_low[a0:a1, col_pos[y_floor_col]] = -wl * sc_r3l_an
            if "R3_FLOOR_R" in l_off:
                a0, a1 = l_off["R3_FLOOR_R"]
                wr = w3_R_an / ctx["sigma_r3_L"]
                J_low[a0:a1, col_pos[y_floor_col]] = -wr * sc_r3r_an

        # Cache uncentered ankle XZ derivatives d(p_ank_xz)/d(ang_s) for exact R2 VarPro drift coupling
        p_ank_0: dict[str, np.ndarray] = {}
        w_ep_0: dict[str, np.ndarray] = {}
        ep_info_0: dict[str, tuple[np.ndarray, int, np.ndarray, np.ndarray]] = {}
        if do_r2_r3:
            r_ch_0 = rW_0["CHEST"]
            r_hp_0 = rW_0["HIP"]
            r_wa_0 = rW_0["WAIST"] if "WAIST" in rW_0 else _waist_without_tracker(r_hp_0, r_ch_0)
            d_nk_0, d_ch_0, d_wa_0 = _curved_spine_deltas_rad(ctx["R_hmd_L"], r_hp_0, r_wa_0, r_ch_0, 1.0)
            l_hd0, l_nk0, l_ch0, l_wa0, l_hp0, w_hp0, l_th0, l_ti0, h_ak0, fs0 = _unpack_bones_from_x(ctx, x)
            cbow0 = float(x[im["coronal_bow_rad"]]) if im["coronal_bow_rad"] >= 0 else 0.0
            d_r2_0 = float(x[im["d_r2"]]) if im["d_r2"] >= 0 else 0.0
            p_nk_0 = ctx["p_hmd_L"] + l_hd0 * ctx["R_hmd_L"][:, :, 2] - l_nk0 * (
                ctx["R_hmd_L"][:, :, 1] * np.cos(d_nk_0)[:, None] + ctx["R_hmd_L"][:, :, 2] * np.sin(d_nk_0)[:, None]
            )
            p_nk_0_xz = p_nk_0[:, [0, 2]]
            p_hp_0 = (
                p_nk_0
                - l_ch0 * (r_ch_0[:, :, 1] * np.cos(d_ch_0)[:, None] + r_ch_0[:, :, 2] * np.sin(d_ch_0)[:, None])
                - l_wa0 * (r_wa_0[:, :, 1] * np.cos(d_wa_0)[:, None] + r_wa_0[:, :, 2] * np.sin(d_wa_0)[:, None])
                - l_hp0 * r_hp_0[:, :, 1]
            )
            for side, th, sh, sign_h, planted, ep_id, n_ep, leg_ok in (
                ("L", "L_TH", "L_SH", -0.5, ctx["planted_L_L"], ctx["ep_L"], ctx["n_ep_L"], ctx["leg_L_mask"] & ctx.get("pivot_L_mask", ctx["leg_L_mask"])),
                ("R", "R_TH", "R_SH", +0.5, ctx["planted_R_L"], ctx["ep_R"], ctx["n_ep_R"], ctx["leg_R_mask"] & ctx.get("pivot_R_mask", ctx["leg_R_mask"])),
            ):
                if th not in rW_0 or sh not in rW_0:
                    continue
                r_th, r_sh = rW_0[th], rW_0[sh]
                p_kn = p_hp_0 + (sign_h * w_hp0) * r_hp_0[:, :, 0] - l_th0 * r_th[:, :, 1]
                if cbow0 != 0.0:
                    lat_sh = (-1.0 if side == "L" else +1.0) * math.sin(cbow0) * l_ti0 * r_sh[:, :, 0]
                    ax_sh = math.cos(cbow0) * l_ti0 * r_sh[:, :, 1]
                    p_ak = p_kn - ax_sh + lat_sh - fs0 * r_sh[:, :, 2]
                else:
                    p_ak = p_kn - l_ti0 * r_sh[:, :, 1] - fs0 * r_sh[:, :, 2]
                p_ank_0[side] = _apply_r2_global_yaw_xz(p_ak[:, [0, 2]], p_nk_0_xz, d_r2_0)
                w_ep_0[side] = ctx["w_L_bal"] * planted * leg_ok.astype(np.float64) / np.maximum(ctx["sigma_r2_L"] ** 2, 1e-12)
                act = (ep_id >= 0) & leg_ok
                w_r2 = np.where(act, ctx["sqrt_wL"] * np.sqrt(planted), 0.0)
                ep_info_0[side] = (ep_id, n_ep, w_r2, ctx["sigma_r2_L"])

        # Fast per-subset lower block evaluator reusing cached rW_0 where unaffected
        def _eval_low_fast(
            xp: np.ndarray,
            dirty_slots: set[str] | None = None,
            return_p_ank: bool = False,
        ) -> Any:
            rr_p = _compute_r_right(ctx, xp)
            l_hd, l_nk, l_ch_t, l_wa, l_hp, w_hp, l_th, l_ti, h_ak, fs = _unpack_bones_from_x(ctx, xp)
            y_fl = float(xp[y_floor_col])
            cbow = float(xp[im["coronal_bow_rad"]]) if im["coronal_bow_rad"] >= 0 else 0.0
            d_r2 = float(xp[im["d_r2"]]) if im["d_r2"] >= 0 else 0.0
            rW = dict(rW_0)
            ang = dict(ang_0)
            upd = ctx["active_imus"] if dirty_slots is None else dirty_slots
            for s in upd:
                i = ctx["slot_idx"][s]
                ang[s] = float(xp[im["phi_start"] + i]) - _eval_drift(ctx, i, ctx["b_L"], xp)
                rW[s] = _rot_y_mat_batch(ang[s], ctx["rt_L"][s] @ rr_p[s])
            r_ch = rW["CHEST"]
            r_hp = rW["HIP"]
            r_wa = rW["WAIST"] if "WAIST" in rW else _waist_without_tracker(r_hp, r_ch)
            if do_r2_r3:
                d_nk, d_ch, d_wa = _curved_spine_deltas_rad(ctx["R_hmd_L"], r_hp, r_wa, r_ch, 1.0)
                c_nk, s_nk = np.cos(d_nk)[:, None], np.sin(d_nk)[:, None]
                c_ch, s_ch = np.cos(d_ch)[:, None], np.sin(d_ch)[:, None]
                c_wa, s_wa = np.cos(d_wa)[:, None], np.sin(d_wa)[:, None]
                Rh = ctx["R_hmd_L"]
                p_nk = ctx["p_hmd_L"] + l_hd * Rh[:, :, 2] - l_nk * (Rh[:, :, 1] * c_nk + Rh[:, :, 2] * s_nk)
                p_nk_xz = p_nk[:, [0, 2]]
                p_hp = (
                    p_nk
                    - l_ch_t * (r_ch[:, :, 1] * c_ch + r_ch[:, :, 2] * s_ch)
                    - l_wa * (r_wa[:, :, 1] * c_wa + r_wa[:, :, 2] * s_wa)
                    - l_hp * r_hp[:, :, 1]
                )
            parts: list[np.ndarray] = []
            p_sole_y: dict[str, np.ndarray] = {}
            p_ank_xz_out: dict[str, np.ndarray] = {}
            for side, th, sh, sign_h, planted, ep_id, n_ep, leg_ok, kn_ok in (
                ("L", "L_TH", "L_SH", -0.5, ctx["planted_L_L"], ctx["ep_L"], ctx["n_ep_L"], ctx["leg_L_mask"] & ctx.get("pivot_L_mask", ctx["leg_L_mask"]), ctx["knee_L_mask"]),
                ("R", "R_TH", "R_SH", +0.5, ctx["planted_R_L"], ctx["ep_R"], ctx["n_ep_R"], ctx["leg_R_mask"] & ctx.get("pivot_R_mask", ctx["leg_R_mask"]), ctx["knee_R_mask"]),
            ):
                if th not in rW or sh not in rW:
                    continue
                r_th, r_sh = rW[th], rW[sh]
                if do_r2_r3:
                    p_kn = p_hp + (sign_h * w_hp) * r_hp[:, :, 0] - l_th * r_th[:, :, 1]
                    if cbow != 0.0:
                        lat_sh = (-1.0 if side == "L" else +1.0) * math.sin(cbow) * l_ti * r_sh[:, :, 0]
                        ax_sh = math.cos(cbow) * l_ti * r_sh[:, :, 1]
                        p_ak_joint = p_kn - ax_sh + lat_sh
                    else:
                        p_ak_joint = p_kn - l_ti * r_sh[:, :, 1]
                    p_ak = p_ak_joint - fs * r_sh[:, :, 2]
                    p_sole_y[side] = p_ak_joint[:, 1] - h_ak
                    p_ak_xz = _apply_r2_global_yaw_xz(p_ak[:, [0, 2]], p_nk_xz, d_r2)
                    p_ank_xz_out[side] = p_ak_xz
                    w_ep = ctx["w_L_bal"] * planted * leg_ok.astype(np.float64) / np.maximum(ctx["sigma_r2_L"] ** 2, 1e-12)
                    c_at, _ = _compute_varpro_c_xz(p_ak_xz, w_ep, ep_id, n_ep)
                    act = (ep_id >= 0) & leg_ok
                    raw_r2 = (p_ak_xz - c_at) / ctx["sigma_r2_L"][:, None]
                    w_r2 = np.where(act, ctx["sqrt_wL"] * np.sqrt(planted), 0.0)
                    nm_r2 = f"R2_LEG_{side}"
                    if nm_r2 in l_off:
                        parts.append((raw_r2 * w_r2[:, None]).ravel() * _blk_scale(ctx, nm_r2))
                nm_r6 = f"R6_KNEE_{side}"
                if do_r6_torso and _effective_r6_enabled(ctx) and nm_r6 in l_off:
                    dw = _rot_y_vec_batch(ang[th], ctx["w_L"][th]) - _rot_y_vec_batch(ang[sh], ctx["w_L"][sh])
                    sw = np.where(kn_ok, ctx[f"sw_kn_{side}"], 0.0)
                    inv_z = ctx[f"inv_sig_r6_z_{side}"]
                    inv_tw = ctx[f"inv_sig_r6_tw_{side}"]
                    tw_dot = np.sum(r_th[:, :, 0] * r_sh[:, :, 2], axis=1)
                    if ctx["knee_hinge_mode"] == "v2_r6":
                        raw_kn = np.column_stack([np.sum(dw * r_th[:, :, 1], axis=1) / 0.45, np.sum(dw * r_th[:, :, 2], axis=1) * inv_z, tw_dot * inv_tw])
                    else:
                        s2 = 0.7071067811865475
                        raw_kn = np.column_stack([
                            np.sum(dw * r_th[:, :, 1], axis=1) * inv_z * s2,
                            np.sum(dw * r_th[:, :, 2], axis=1) * inv_z * s2,
                            np.sum(dw * r_sh[:, :, 1], axis=1) * inv_z * s2,
                            np.sum(dw * r_sh[:, :, 2], axis=1) * inv_z * s2,
                            tw_dot * inv_tw,
                        ])
                    parts.append((raw_kn * sw[:, None]).ravel() * _blk_scale(ctx, nm_r6))
            if do_r2_r3:
                if use_orth_r3 and "L" in p_sole_y and "R" in p_sole_y:
                    r3l_v, r3r_v = _r3_orth_apply(ctx, p_sole_y["L"] - y_fl, p_sole_y["R"] - y_fl)
                    if "R3_FLOOR_L" in l_off:
                        parts.append(r3l_v * sc_r3l_an)
                    if "R3_FLOOR_R" in l_off:
                        parts.append(r3r_v * sc_r3r_an)
                else:
                    if "L" in p_sole_y and "R3_FLOOR_L" in l_off:
                        parts.append(((p_sole_y["L"] - y_fl) / ctx["sigma_r3_L"]) * w3_L_an * sc_r3l_an)
                    if "R" in p_sole_y and "R3_FLOOR_R" in l_off:
                        parts.append(((p_sole_y["R"] - y_fl) / ctx["sigma_r3_L"]) * w3_R_an * sc_r3r_an)
            if do_r6_torso:
                pt_present = [nm for nm in _TORSO_PRIOR_NAMES if nm in l_off]
                if pt_present:
                    if dirty_slots is None or any(s in TORSO_IMUS for s in dirty_slots):
                        tp_map = dict(_eval_torso_prior_block(ctx, xp, rW))
                        for nm in pt_present:
                            if nm in tp_map:
                                parts.append(tp_map[nm])
                    else:
                        for nm in pt_present:
                            a0, a1 = l_off[nm]
                            parts.append(r_low[a0:a1])
            res_vec = np.concatenate(parts)
            if return_p_ank:
                return res_vec, p_ank_xz_out
            return res_vec

        # Map each non-drift col to its dirty slot set
        slot_of_col: dict[int, set[str] | None] = {}
        for j in bone_cols:
            slot_of_col[j] = set()
        slot_of_col[im["psi0"]] = None
        if im["w6t"] >= 0:
            slot_of_col[im["w6t"]] = set()
        if im["coronal_bow_rad"] >= 0:
            slot_of_col[im["coronal_bow_rad"]] = set()
        if im["d_r2"] >= 0:
            slot_of_col[im["d_r2"]] = set()
        for i, s in enumerate(ctx["active_imus"]):
            for j in (im["phi_start"] + i, im["dy_start"] + i, im["dxz_start"] + 2 * i, im["dxz_start"] + 2 * i + 1):
                slot_of_col[j] = {s}

        phi_set = {im["phi_start"] + i for i in range(ctx["k_imu"])}
        dy_set = {im["dy_start"] + i for i in range(ctx["k_imu"])}
        dp_ank_phi: dict[int, dict[str, np.ndarray]] = {}
        dp_ank_dy: dict[int, dict[str, np.ndarray]] = {}

        for j in base_cols:
            if (ctx["ub"][j] - ctx["lb"][j]) <= 1e-12:
                continue
            h = eps_fd * max(1.0, abs(float(x[j])))
            if x[j] + h > ctx["ub"][j]:
                h = -h
            xp = x.copy()
            xp[j] = x[j] + h
            if j in phi_set or j in dy_set:
                vec_p, p_ak_p = _eval_low_fast(xp, dirty_slots=slot_of_col[j], return_p_ank=True)
                J_low[:, col_pos[j]] = (vec_p - r_low) / h
                d_pa = {sd: (p_ak_p[sd] - p_ank_0[sd]) / h for sd in p_ank_0}
                if j in phi_set:
                    dp_ank_phi[j] = d_pa
                else:
                    dp_ank_dy[j] = d_pa
            else:
                J_low[:, col_pos[j]] = (_eval_low_fast(xp, dirty_slots=slot_of_col[j]) - r_low) / h

        # Drift spline chain rule in R2/R3/R6/PRIOR_TORSO:
        # Bug A fix: d/d(ang_s) = d/d(phi_s) + d/d(dy_s) (since phi shifts BOTH ang and -R_right!).
        # Bug B fix: R2_LEG_L/R applies VarPro episode projection (I - P_ep) AFTER multiplying by -b_L[:,c],
        #            and PRIOR_TORSO uses exact FD on TORSO_IMUS drift knots (capturing VP_b4 beta!).
        # Pinned-col fix: guard dp_ank_phi / dp_ank_dy when phi or dy is pinned (lb == ub).
        if n_fk > 0:
            bL = ctx["b_L"]
            for i, s in enumerate(ctx["active_imus"]):
                b0 = im["drift_start"] + i * n_fk
                free_c_list = [c for c in range(n_fk) if (ctx["ub"][b0 + c] - ctx["lb"][b0 + c]) > 1e-12]
                if not free_c_list:
                    continue
                j_phi = im["phi_start"] + i
                j_dy = im["dy_start"] + i
                if (j_phi in dp_ank_phi) and (j_dy in dp_ank_dy):
                    d_ang = J_low[:, col_pos[j_phi]] + J_low[:, col_pos[j_dy]]
                    d_pa_ang = {sd: dp_ank_phi[j_phi][sd] + dp_ank_dy[j_dy][sd] for sd in p_ank_0}
                else:
                    h_ang = eps_fd
                    xp_ang = x.copy()
                    xp_ang[j_phi] = x[j_phi] + h_ang
                    xp_ang[j_dy] = x[j_dy] + h_ang
                    vec_ang, p_ak_ang = _eval_low_fast(xp_ang, dirty_slots={s}, return_p_ank=True)
                    d_ang = (vec_ang - r_low) / h_ang
                    d_pa_ang = {sd: (p_ak_ang[sd] - p_ank_0[sd]) / h_ang for sd in p_ank_0}
                for c in free_c_list:
                    col = col_pos[b0 + c]
                    bc = -bL[:, c]
                    for nm, (a0, a1) in l_off.items():
                        ln = a1 - a0
                        if nm in _TORSO_PRIOR_NAMES:
                            continue
                        if nm in ("R2_LEG_L", "R2_LEG_R"):
                            sd = nm[-1]
                            if sd in p_ank_0:
                                ep_id, n_ep, w_r2, sig_r2 = ep_info_0[sd]
                                v = d_pa_ang[sd] * bc[:, None]
                                c_v, _ = _compute_varpro_c_xz(v, w_ep_0[sd], ep_id, n_ep)
                                J_low[a0:a1, col] = (((v - c_v) / sig_r2[:, None]) * w_r2[:, None]).ravel() * _blk_scale(ctx, nm)
                            continue
                        if ln == mL:
                            J_low[a0:a1, col] = d_ang[a0:a1] * bc
                        elif ln % mL == 0:
                            nc_blk = ln // mL
                            J_low[a0:a1, col] = (d_ang[a0:a1].reshape(mL, nc_blk) * bc[:, None]).ravel()
                    # Exact FD for split PT_* torso priors on TORSO_IMUS drift knots (includes VP_b4 beta!)
                    pt_in_low = [nm for nm in _TORSO_PRIOR_NAMES if nm in l_off]
                    if pt_in_low and s in TORSO_IMUS:
                        j_d = b0 + c
                        h = eps_fd * max(1.0, abs(float(x[j_d])))
                        if x[j_d] + h > ctx["ub"][j_d]:
                            h = -h
                        xp = x.copy()
                        xp[j_d] = x[j_d] + h
                        ang_s_p = float(xp[j_phi]) - _eval_drift(ctx, i, ctx["b_L"], xp)
                        rW_tp = dict(rW_0)
                        rW_tp[s] = _rot_y_mat_batch(ang_s_p, M_0[s])
                        tp_map = dict(_eval_torso_prior_block(ctx, xp, rW_tp))
                        for nm in pt_in_low:
                            if nm in tp_map:
                                a0, a1 = l_off[nm]
                                J_low[a0:a1, col] = (tp_map[nm] - r_low[a0:a1]) / h

        wJ = J_low * w_low[:, None]
        idx = np.asarray(low_cols, dtype=np.int64)
        H[np.ix_(idx, idx)] += J_low.T @ wJ
        g[idx] += wJ.T @ r_low

    # 3. SVF edges: 100% analytical for u_p, u_c, phi_p, phi_c, and drift spline knots!
    if ctx["mS"] > 0 and ctx["svf_edges"]:
        r_right_0 = _compute_r_right(ctx, x)
        ry_0 = _eval_ry_ang_S(ctx, x)
        bS = ctx["b_S"]
        n_fk = ctx["n_free_k"]
        for p, c in ctx["svf_edges"]:
            nm = f"SVF_{p}_{c}"
            if nm not in slices:
                continue
            rs, re = slices[nm]
            us, ue = im["u_slices"][(p, c)]
            r_e = r_base[rs:re]
            w_e = w_base[rs:re]
            obs = ctx["edge_obs_S"][(p, c)]
            sig_r5 = _svf_edge_sigma(ctx, p)
            sc_svf = _blk_scale(ctx, nm)
            sw_src = (ctx["sqrt_wS"] * ctx["ch_sqrt_rot_scale_S"]) if (p == "HEAD" and ctx.get("eff_ch_rot_scale", False)) else ctx["sqrt_wS"]
            sw_e = np.where(obs, sw_src / sig_r5, 0.0) * sc_svf
            mS = ctx["mS"]
            m_e = r_e.size

            def _active_svf_slot_cols(sl: str) -> list[int]:
                i_sl = ctx["slot_idx"][sl]
                cols_s = [
                    im["phi_start"] + i_sl,
                    im["dy_start"] + i_sl,
                    im["dxz_start"] + 2 * i_sl,
                    im["dxz_start"] + 2 * i_sl + 1,
                ]
                if n_fk > 0:
                    b_sl = im["drift_start"] + i_sl * n_fk
                    for k_sl in range(n_fk):
                        if (ctx["ub"][b_sl + k_sl] - ctx["lb"][b_sl + k_sl]) > 1e-12:
                            cols_s.append(b_sl + k_sl)
                return cols_s

            ecols = list(range(us, ue)) + _active_svf_slot_cols(c) + [im["psi0"]]
            if p == "HEAD":
                ecols.extend(bone_cols)
            else:
                ecols.extend(_active_svf_slot_cols(p))
            J_e = np.zeros((m_e, len(ecols)), dtype=np.float64)
            epos = {j: a for a, j in enumerate(ecols)}

            # Precompute rotated accelerations & analytical u Jacobians
            uc_b = x[us:ue] if p == "HEAD" else x[us + 3:ue]
            ac_rt = ctx["a_S"][c] + ctx["kt_S"][c] @ (r_right_0[c] @ uc_b)
            ac_w = _rot_y_vec_batch(ry_0[c], ac_rt)
            J_uc_base = -np.einsum("tij,jk->tik", _rot_y_mat_batch(ry_0[c], ctx["kt_S"][c]), r_right_0[c])
            J_uc = (J_uc_base * sw_e[:, None, None]).reshape(m_e, 3)

            # FD FIRST for remaining cols (dy, dx, dz, psi0, HEAD bone_cols) so Bug C fix
            # can subtract J_e[:, dy_s] cleanly to obtain exact total d/d(phi_s)!
            # IMPORTANT: keep dy_s FD whenever phi_s is free even if dy_s itself is pinned.
            ic = ctx["slot_idx"][c]
            phi_c_free = (ctx["ub"][im["phi_start"] + ic] - ctx["lb"][im["phi_start"] + ic]) > 1e-12
            dy_cols_needed: set[int] = set()
            if phi_c_free:
                dy_cols_needed.add(im["dy_start"] + ic)
            fd_cols = [im["psi0"], im["dy_start"] + ic, im["dxz_start"] + 2 * ic, im["dxz_start"] + 2 * ic + 1]
            if p == "HEAD":
                fd_cols.extend(bone_cols)
            else:
                ip = ctx["slot_idx"][p]
                phi_p_free = (ctx["ub"][im["phi_start"] + ip] - ctx["lb"][im["phi_start"] + ip]) > 1e-12
                if phi_p_free:
                    dy_cols_needed.add(im["dy_start"] + ip)
                fd_cols.extend([im["dy_start"] + ip, im["dxz_start"] + 2 * ip, im["dxz_start"] + 2 * ip + 1])
            for j in fd_cols:
                if (j not in dy_cols_needed) and (ctx["ub"][j] - ctx["lb"][j]) <= 1e-12:
                    continue
                h = eps_fd * max(1.0, abs(float(x[j])))
                if (j not in dy_cols_needed) and x[j] + h > ctx["ub"][j]:
                    h = -h
                xp = x.copy()
                xp[j] = x[j] + h
                rr_p = _compute_r_right(ctx, xp)
                arr_p, _ = _eval_svf_edge(ctx, xp, rr_p, p, c, ry_0, return_meta=False)
                J_e[:, epos[j]] = (arr_p - r_e) / h

            # Analytical d/d(ang_c) = -sw_e * [ac_w_z, 0, -ac_w_x]
            # Bug C fix: d/d(phi_c) = d/d(ang_c) - d/d(dy_c); d/d(drift_c[k]) = -bS[:,k] * d/d(ang_c)
            dac_w = np.column_stack([-ac_w[:, 2], np.zeros(mS), ac_w[:, 0]]) * sw_e[:, None]
            J_e[:, epos[im["phi_start"] + ic]] = dac_w.ravel() - J_e[:, epos[im["dy_start"] + ic]]
            if n_fk > 0:
                b0 = im["drift_start"] + ic * n_fk
                for k_c in range(n_fk):
                    if (b0 + k_c) in epos:
                        J_e[:, epos[b0 + k_c]] = -(dac_w * bS[:, k_c:k_c + 1]).ravel()
            if p == "HEAD":
                for off in range(3):
                    J_e[:, epos[us + off]] = J_uc[:, off]
            else:
                up_b = x[us:us + 3]
                ap_rt = ctx["a_S"][p] + ctx["kt_S"][p] @ (r_right_0[p] @ up_b)
                ap_w = _rot_y_vec_batch(ry_0[p], ap_rt)
                J_up_base = np.einsum("tij,jk->tik", _rot_y_mat_batch(ry_0[p], ctx["kt_S"][p]), r_right_0[p])
                J_up = (J_up_base * sw_e[:, None, None]).reshape(m_e, 3)
                for off in range(3):
                    J_e[:, epos[us + off]] = J_up[:, off]
                    J_e[:, epos[us + 3 + off]] = J_uc[:, off]
                dap_w = np.column_stack([ap_w[:, 2], np.zeros(mS), -ap_w[:, 0]]) * sw_e[:, None]
                ip = ctx["slot_idx"][p]
                J_e[:, epos[im["phi_start"] + ip]] = dap_w.ravel() - J_e[:, epos[im["dy_start"] + ip]]
                if n_fk > 0:
                    b0 = im["drift_start"] + ip * n_fk
                    for k_c in range(n_fk):
                        if (b0 + k_c) in epos:
                            J_e[:, epos[b0 + k_c]] = -(dap_w * bS[:, k_c:k_c + 1]).ravel()

            wJ = J_e * w_e[:, None]
            idx = np.asarray(ecols, dtype=np.int64)
            H[np.ix_(idx, idx)] += J_e.T @ wJ
            g[idx] += wJ.T @ r_e

    # 4. Small priors block (tiny: ~100 rows total)
    pr_names = [
        nm for nm in (
            "PRIOR_HIP_WIDTH_R5",
            "PRIOR_BONES",
            "PRIOR_GAUGE",
            "PRIOR_GAUGE_BONES",
            "PRIOR_DY",
            "PRIOR_DXZ",
            "PRIOR_DY_MEAN_GAUGE",
            "PRIOR_DY_TORSO_ZERO",
            "PRIOR_DXZ_TORSO",
            "PRIOR_DXZ_LEGS",
            "PRIOR_DY_COH_TORSO",
            "PRIOR_DY_COH_LEGS",
            "PRIOR_LEG_GRAV_OBSC",
            "PRIOR_U",
            "PRIOR_U_ISO",
            "PRIOR_DY_COH",
            "PRIOR_DRIFT",
        ) if nm in slices
    ]
    if pr_names:
        pr_set = set(pr_names)
        r_pr = np.concatenate([r_base[slices[nm][0]:slices[nm][1]] for nm in pr_names])
        w_pr = np.concatenate([w_base[slices[nm][0]:slices[nm][1]] for nm in pr_names])
        all_cols = list(range(ctx["n_params"]))
        _add_dense_block(
            all_cols,
            r_pr,
            w_pr,
            lambda xp: np.concatenate([arr for nm, arr in _eval_small_priors(ctx, xp) if nm in pr_set]),
        )


def _run_boxed_lm(
    ctx: dict[str, Any],
    x_init: np.ndarray,
    *,
    loss: str,
    f_scale: float,
    max_iter: int,
    ftol: float = 1e-6,
    xtol: float = 1e-6,
    gtol: float = _DEFAULT_GTOL,
) -> tuple[np.ndarray, int]:
    """Projected boxed Levenberg-Marquardt with exact block-sparse J^T W J (no dense 450k x 122!)."""
    lb = ctx["lb"]
    ub = ctx["ub"]
    n_p = ctx["n_params"]
    x = np.clip(x_init.copy(), lb, ub)
    lam = 1e-3
    nfev = 1
    last_g_inf = 0.0

    r, det = _eval_residuals_core(ctx, x, return_details=True)
    slices = det["slices"]
    svf_outer_sw = _build_svf_outer_sw(ctx, slices)
    w, cost = _irls_weights_and_cost(
        r, loss, f_scale, slices=slices, iso_cauchy_svf=ctx["iso_cauchy_svf"], svf_outer_sw=svf_outer_sw,
    )

    for _it in range(max_iter):
        H = np.zeros((n_p, n_p), dtype=np.float64)
        g = np.zeros(n_p, dtype=np.float64)
        _accumulate_block_normal_eqs(ctx, x, r, w, slices, H, g)
        # Active-set projected-box mask (also exclude equality-pinned params lb == ub)
        pinned = (ub - lb) <= 1e-12
        at_lb = (x <= lb + 1e-12) & (g > 0.0)
        at_ub = (x >= ub - 1e-12) & (g < 0.0)
        free = ~(at_lb | at_ub | pinned)
        if not np.any(free):
            last_g_inf = 0.0
            break
        H_f = H[np.ix_(free, free)]
        g_f = g[free]
        last_g_inf = float(np.linalg.norm(g_f, ord=np.inf))
        if last_g_inf < gtol:
            break
        diag = np.maximum(np.diag(H_f), 1e-6)
        accepted = False
        for _try in range(10):
            A = H_f + np.diag(lam * diag + 1e-9)
            try:
                dx_f = -np.linalg.solve(A, g_f)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e8)
                continue
            dx = np.zeros(n_p, dtype=np.float64)
            dx[free] = dx_f
            x_new = np.clip(x + dx, lb, ub)
            step_norm = float(np.linalg.norm(x_new - x))
            if step_norm < xtol * (1.0 + float(np.linalg.norm(x))):
                r_chk = _eval_residuals_core(ctx, x_new, return_details=False)
                nfev += 1
                _, cost_chk = _irls_weights_and_cost(
                    r_chk, loss, f_scale, slices=slices, iso_cauchy_svf=ctx["iso_cauchy_svf"], svf_outer_sw=svf_outer_sw,
                )
                ctx["_last_g_inf"] = last_g_inf
                if cost_chk < cost:
                    return x_new, nfev
                return x, nfev
            r_new = _eval_residuals_core(ctx, x_new, return_details=False)
            nfev += 1
            w_new, cost_new = _irls_weights_and_cost(
                r_new, loss, f_scale, slices=slices, iso_cauchy_svf=ctx["iso_cauchy_svf"], svf_outer_sw=svf_outer_sw,
            )
            if cost_new < cost:
                rel_impr = (cost - cost_new) / max(1.0, cost)
                x = x_new
                r = r_new
                w = w_new
                cost = cost_new
                lam = max(lam * 0.35, 1e-8)
                accepted = True
                if rel_impr < ftol:
                    ctx["_last_g_inf"] = last_g_inf
                    return x, nfev
                break
            lam = min(lam * 4.0, 1e8)
        if not accepted:
            break
    ctx["_last_g_inf"] = last_g_inf
    return x, nfev


def has_w_check(ctx: dict[str, Any]) -> bool:
    return bool(ctx["has_waist"])


def _build_jac_sparsity(ctx: dict[str, Any], slices: dict[str, tuple[int, int]], n_res: int) -> lil_matrix:
    """Build exact block sparsity pattern (exported for R12 if using scipy coloring)."""
    im = ctx["idx_map"]
    n_p = ctx["n_params"]
    S = lil_matrix((n_res, n_p), dtype=np.int8)

    def _mark(row_name: str, cols: list[int] | np.ndarray | range) -> None:
        if row_name not in slices:
            return
        rs, re = slices[row_name]
        if re <= rs:
            return
        c_arr = list(cols)
        if not c_arr:
            return
        S[rs:re, c_arr] = 1

    bone_cols = list(range(im["bones_start"], im["bones_start"] + im["n_bones"])) if not ctx["lock_cal_bones"] else []
    common_torso = bone_cols + [im["psi0"]]
    if im["w6t"] >= 0:
        common_torso.append(im["w6t"])

    torso_cols = list(common_torso)
    for s in ("CHEST", "WAIST", "HIP"):
        if s in ctx["slot_idx"]:
            torso_cols.extend(_slot_cols(ctx, s))

    _mark("R1_HEAD", torso_cols if ctx["r1_head_coupled"] else bone_cols)

    leg_l_cols = list(torso_cols)
    leg_r_cols = list(torso_cols)
    if im["coronal_bow_rad"] >= 0:
        leg_l_cols.append(im["coronal_bow_rad"])
        leg_r_cols.append(im["coronal_bow_rad"])
    r2_l_cols = list(leg_l_cols)
    r2_r_cols = list(leg_r_cols)
    if im["d_r2"] >= 0:
        r2_l_cols.append(im["d_r2"])
        r2_r_cols.append(im["d_r2"])
    for s in ("L_TH", "L_SH"):
        if s in ctx["slot_idx"]:
            leg_l_cols.extend(_slot_cols(ctx, s))
            r2_l_cols.extend(_slot_cols(ctx, s))
    for s in ("R_TH", "R_SH"):
        if s in ctx["slot_idx"]:
            leg_r_cols.extend(_slot_cols(ctx, s))
            r2_r_cols.extend(_slot_cols(ctx, s))

    _mark("R2_LEG_L", r2_l_cols)
    _mark("R2_LEG_R", r2_r_cols)
    fl_extra = [im["y_floor"]]
    _mark("R3_FLOOR_L", leg_l_cols + leg_r_cols + fl_extra)
    _mark("R3_FLOOR_R", leg_l_cols + leg_r_cols + fl_extra)

    kn_l_cols = [im["psi0"]]
    for s in ("L_TH", "L_SH"):
        if s in ctx["slot_idx"]:
            kn_l_cols.extend(_slot_cols(ctx, s))
    kn_r_cols = [im["psi0"]]
    for s in ("R_TH", "R_SH"):
        if s in ctx["slot_idx"]:
            kn_r_cols.extend(_slot_cols(ctx, s))
    _mark("R6_KNEE_L", kn_l_cols)
    _mark("R6_KNEE_R", kn_r_cols)
    for pt_nm in _TORSO_PRIOR_NAMES:
        _mark(pt_nm, torso_cols)

    for p, c in ctx["svf_edges"]:
        us, ue = im["u_slices"][(p, c)]
        ecols = list(range(us, ue)) + _slot_cols(ctx, c) + [im["psi0"]]
        if p == "HEAD":
            ecols.extend(bone_cols)
        else:
            ecols.extend(_slot_cols(ctx, p))
        _mark(f"SVF_{p}_{c}", ecols)

    if ("HIP", "L_TH") in im["u_slices"] and ("HIP", "R_TH") in im["u_slices"]:
        ul_s, _ = im["u_slices"][("HIP", "L_TH")]
        ur_s, _ = im["u_slices"][("HIP", "R_TH")]
        hw_cols = [ul_s, ur_s] + ([im["bones_start"] + 5] if not ctx["lock_cal_bones"] else [])
        _mark("PRIOR_HIP_WIDTH_R5", hw_cols)
    _mark("PRIOR_BONES", list(bone_cols))
    _mark("PRIOR_GAUGE", [im["psi0"]] + ([im["w6t"]] if im["w6t"] >= 0 else []) + ([im["coronal_bow_rad"]] if im["coronal_bow_rad"] >= 0 else []) + ([im["d_r2"]] if im["d_r2"] >= 0 else []))
    _mark("PRIOR_DY", range(im["dy_start"], im["dy_start"] + ctx["k_imu"]))
    _mark("PRIOR_DXZ", range(im["dxz_start"], im["dxz_start"] + 2 * ctx["k_imu"]))
    _mark("PRIOR_U", range(im["u_start"], im["u_end"]))
    _mark("PRIOR_DY_COH", range(im["dy_start"], im["dy_start"] + ctx["k_imu"]))
    if ctx["n_free_k"] > 0:
        _mark("PRIOR_DRIFT", range(im["drift_start"], im["drift_end"]))
    return S


def _extract_state_dict(ctx: dict[str, Any], x: np.ndarray) -> dict[str, Any]:
    im = ctx["idx_map"]
    l_head, l_neck, l_ch_tot, l_wa, l_hip, w_hip, l_th, l_ti, h_ank, foot_shift = _unpack_bones_from_x(ctx, x)
    bones = dict(ctx["init_bones"])
    if not ctx["lock_cal_bones"]:
        bones.update({
            "headShift": l_head,
            "neckLength": l_neck,
            "upperChestLength": 0.5 * l_ch_tot,
            "chestLength": 0.5 * l_ch_tot,
            "waistLength": l_wa,
            "hipLength": l_hip,
            "hipsWidth": w_hip,
            "upperLegLength": l_th,
            "lowerLegLength": l_ti + h_ank,
            "footShift": foot_shift,
        })
    elif ctx["use_coupled_foot_shift"]:
        bones["footShift"] = foot_shift

    # Export all 4 arm keys safely (AM preserves calibrated_bones_m verbatim; FTS uses eye ratios;
    # r9 still receives calibrated_bones_m=None in FTS so lock_arm_bones remains False).
    h_eye = _eye_height_from_bones(bones)
    for ak, ratio in _ARM_RATIOS_EXPORT.items():
        if ak not in bones or not np.isfinite(float(bones[ak])):
            bones[ak] = float(ratio * h_eye)

    phi_rad = {s: float(_wrap_rad(x[im["phi_start"] + i])) for i, s in enumerate(ctx["active_imus"])}
    dy_rad = {s: float(_wrap_rad(x[im["dy_start"] + i])) for i, s in enumerate(ctx["active_imus"])}
    dxz_rad = {
        s: np.array([float(x[im["dxz_start"] + 2 * i]), float(x[im["dxz_start"] + 2 * i + 1])], dtype=np.float64)
        for i, s in enumerate(ctx["active_imus"])
    }
    n_knots = len(ctx["knot_t"])
    n_fk = ctx["n_free_k"]
    eff_dm = ctx["eff_drift_mode"]
    drift_rad: dict[str, np.ndarray] = {}
    drift_end_rad: dict[str, float] = {}
    drift_rate_dpm: dict[str, float] = {}
    for i, s in enumerate(ctx["active_imus"]):
        if eff_dm == "linear" and n_fk == 1:
            base = im["drift_start"] + i * n_fk
            rate_rps = float(x[base])
            full_c = rate_rps * (ctx["knot_t"] - float(ctx["t0_s"]))
            drift_rate_dpm[s] = float(rate_rps * _RAD2DEG * 60.0)
        elif eff_dm == "spline_t0" and n_fk > 0:
            full_c = np.zeros(n_knots, dtype=np.float64)
            base = im["drift_start"] + i * n_fk
            th_d = x[base:base + n_fk]
            full_c[ctx["free_cols"]] = th_d
            full_c = full_c - float(ctx["b_ref_drift"] @ th_d)
            span_s = max(float(ctx["knot_t"][-1] - ctx["knot_t"][0]), 1e-6)
            drift_rate_dpm[s] = float((full_c[-1] - full_c[0]) / span_s * _RAD2DEG * 60.0)
        else:
            full_c = np.zeros(n_knots, dtype=np.float64)
            if n_fk > 0:
                base = im["drift_start"] + i * n_fk
                full_c[ctx["free_cols"]] = x[base:base + n_fk]
            span_s = max(float(ctx["knot_t"][-1] - ctx["knot_t"][0]), 1e-6)
            drift_rate_dpm[s] = float((full_c[-1] - full_c[0]) / span_s * _RAD2DEG * 60.0) if n_knots >= 2 else 0.0
        drift_rad[s] = full_c
        drift_end_rad[s] = float(full_c[-1]) if n_knots > 0 else 0.0

    u_edges_m: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for edge, (us, ue) in im["u_slices"].items():
        if edge[0] == "HEAD":
            u_edges_m[edge] = (np.zeros(3, dtype=np.float64), x[us:ue].copy())
        else:
            u_edges_m[edge] = (x[us:us + 3].copy(), x[us + 3:ue].copy())

    psi0_rad = float(_wrap_rad(x[im["psi0"]]))
    return {
        "bones_m": bones,
        "eye_height_m": _eye_height_from_bones(bones),
        "y_floor_m": float(x[im["y_floor"]]),
        "foot_shift_m": foot_shift,
        "h_ank_m": h_ank,
        "l_ti_m": l_ti,
        "w6t": 0.68,
        "coronal_bow_rad": float(x[im["coronal_bow_rad"]]) if im["coronal_bow_rad"] >= 0 else 0.0,
        "d_r2_rad": float(x[im["d_r2"]]) if im["d_r2"] >= 0 else 0.0,
        "d_r2_deg": float(x[im["d_r2"]] * _RAD2DEG) if im["d_r2"] >= 0 else 0.0,
        "psi_body0_rad": psi0_rad,
        "psi_body0_deg": float(psi0_rad * _RAD2DEG),
        "phi_rad": phi_rad,
        "phi_deg": {s: float(v * _RAD2DEG) for s, v in phi_rad.items()},
        "dy_rad": dy_rad,
        "dy_deg": {s: float(v * _RAD2DEG) for s, v in dy_rad.items()},
        "dxz_rad": dxz_rad,
        "drift_knots_t_s": ctx["knot_t"].copy(),
        "drift_rad": drift_rad,
        "drift_end_rad": drift_end_rad,
        "drift_rate_dpm": drift_rate_dpm,
        "drift_model_effective": ctx["eff_drift_mode"],
        "u_edges_m": u_edges_m,
    }


def _summarize_residuals(
    r_all: np.ndarray,
    details: dict[str, Any],
    n_params: int,
    nfev: int,
    wall_s: float,
) -> dict[str, Any]:
    slices = details["slices"]
    channels = details["channels"]
    rms_by_channel: dict[str, float] = {}
    raw_rms_by_channel: dict[str, float] = {}
    data_sq = 0.0
    data_n = 0
    w_data_n = 0.0
    slide_list: list[float] = []
    for name, (rs, re) in slices.items():
        seg = r_all[rs:re]
        if seg.size == 0:
            continue
        rms_by_channel[name] = float(np.sqrt(np.mean(seg * seg)))
        if name in channels and channels[name].get("is_data", False):
            rw = np.asarray(channels[name]["raw_whitened"], dtype=np.float64)
            wb = np.asarray(channels[name]["w_bal"], dtype=np.float64)
            w_sum = float(np.sum(wb))
            ndim = 1 if rw.ndim == 1 else rw.shape[1]
            data_sq += float(np.sum(seg * seg))
            data_n += int(seg.size)
            w_data_n += w_sum * ndim
            if w_sum > 1e-12:
                if rw.ndim == 1:
                    raw_rms_by_channel[name] = float(np.sqrt(np.sum(wb * rw * rw) / w_sum))
                else:
                    raw_rms_by_channel[name] = float(np.sqrt(np.sum(wb[:, None] * rw * rw) / (w_sum * ndim)))
            if name.startswith("R2_LEG_"):
                sig = np.asarray(channels[name]["sigma"], dtype=np.float64)
                act = wb > 1e-12
                if np.any(act):
                    dxz_m = rw[act] * sig[act, None]
                    slide_list.append(float(np.sqrt(np.sum(wb[act] * np.sum(dxz_m * dxz_m, axis=1)) / np.sum(wb[act])) * 100.0))
    dof = max(1.0, w_data_n - n_params)
    return {
        "rms_by_channel": rms_by_channel,
        "raw_rms_by_channel": raw_rms_by_channel,
        "chi2_per_dof": float(data_sq / dof),
        "data_n": data_n,
        "eff_data_n": float(w_data_n),
        "n_params": n_params,
        "foot_slide_cm": float(np.mean(slide_list)) if slide_list else 0.0,
        "nfev": int(nfev),
        "wall_s": float(wall_s),
    }


# ---------------------------------------------------------------------------
# Public API: Solver, Residual Evaluator (R10/R11/R12), and Full FK (R9/Plot)
# ---------------------------------------------------------------------------
def _compute_deep_25p_sole_y_cm(ctx: dict[str, Any], x: np.ndarray) -> float | None:
    """Median signed sole_y - y_floor (cm) across planted frames with drop >= 0.25 m."""
    if ctx["mL"] <= 0 or not (ctx["has_chest"] and ctx["has_hip"]):
        return None
    im = ctx["idx_map"]
    l_head, l_neck, l_ch_tot, l_wa, l_hip, w_hip, l_th, l_ti, h_ank, foot_shift = _unpack_bones_from_x(ctx, x)
    y_floor = float(x[im["y_floor"]])
    cor_bow = float(x[im["coronal_bow_rad"]]) if im["coronal_bow_rad"] >= 0 else 0.0
    r_right = _compute_r_right(ctx, x)
    rW_L = _eval_slot_world_rots(ctx, x, r_right, ctx["rt_L"], ctx["b_L"], ctx["active_imus"])
    r_ch = rW_L["CHEST"]
    r_hp = rW_L["HIP"]
    r_wa = rW_L["WAIST"] if "WAIST" in rW_L else _waist_without_tracker(r_hp, r_ch)
    d_nk, d_ch, d_wa = _curved_spine_deltas_rad(ctx["R_hmd_L"], r_hp, r_wa, r_ch, 1.0)
    c_nk, s_nk = np.cos(d_nk)[:, None], np.sin(d_nk)[:, None]
    c_ch, s_ch = np.cos(d_ch)[:, None], np.sin(d_ch)[:, None]
    c_wa, s_wa = np.cos(d_wa)[:, None], np.sin(d_wa)[:, None]
    R_hmd_L = ctx["R_hmd_L"]
    p_nk_L = ctx["p_hmd_L"] + l_head * R_hmd_L[:, :, 2] - l_neck * (R_hmd_L[:, :, 1] * c_nk + R_hmd_L[:, :, 2] * s_nk)
    p_hip_L = (
        p_nk_L
        - l_ch_tot * (r_ch[:, :, 1] * c_ch + r_ch[:, :, 2] * s_ch)
        - l_wa * (r_wa[:, :, 1] * c_wa + r_wa[:, :, 2] * s_wa)
        - l_hip * r_hp[:, :, 1]
    )
    deep_m = (ctx["y_stand_hmd_m"] - ctx["p_hmd_L"][:, 1]) >= 0.25
    if not np.any(deep_m):
        return None
    vals: list[np.ndarray] = []
    for side, th, sh, sign_h, pl, lmsk in (
        ("L", "L_TH", "L_SH", -0.5, ctx["planted_L_L"], ctx.get("floor_L_mask", ctx["leg_L_mask"])),
        ("R", "R_TH", "R_SH", +0.5, ctx["planted_R_L"], ctx.get("floor_R_mask", ctx["leg_R_mask"])),
    ):
        if th not in rW_L or sh not in rW_L:
            continue
        m = deep_m & lmsk & (pl > _PLANTED_EP_THRESH)
        if not np.any(m):
            continue
        r_th = rW_L[th][m]
        r_sh = rW_L[sh][m]
        p_knee = p_hip_L[m] + (sign_h * w_hip) * r_hp[m, :, 0] - l_th * r_th[:, :, 1]
        if cor_bow != 0.0:
            lat_sh = (-1.0 if side == "L" else +1.0) * math.sin(cor_bow) * l_ti * r_sh[:, :, 0]
            ax_sh = math.cos(cor_bow) * l_ti * r_sh[:, :, 1]
            p_ank_joint = p_knee - ax_sh + lat_sh
        else:
            p_ank_joint = p_knee - l_ti * r_sh[:, :, 1]
        vals.append((p_ank_joint[:, 1] - h_ank) - y_floor)
    if not vals:
        return None
    all_v = np.concatenate(vals)
    if all_v.size < 20:
        return None
    return float(np.median(all_v) * 100.0)


def _solve_ctx_two_stage(
    ctx: dict[str, Any],
    x_start: np.ndarray,
    max_nfev: int,
) -> tuple[np.ndarray, int]:
    """Run Stage A (soft_l1 k=2.0) -> frozen-weight refresh -> Stage B (Cauchy c=2.5)."""
    x_cur = np.clip(x_start.copy(), ctx["lb"], ctx["ub"])
    _update_frozen_weights(ctx, x_cur)
    it_a = max(15, int(max_nfev))
    x_cur, nfev_a = _run_boxed_lm(
        ctx,
        x_cur,
        loss="soft_l1",
        f_scale=2.0,
        max_iter=it_a,
        ftol=1e-5,
        xtol=1e-5,
    )
    total_nfev = int(nfev_a)
    _update_frozen_weights(ctx, x_cur)
    it_b = max(10, int(max_nfev) // 2)
    x_opt, nfev_b = _run_boxed_lm(
        ctx,
        x_cur,
        loss="cauchy",
        f_scale=2.5,
        max_iter=it_b,
        ftol=1e-9,
        xtol=1e-8,
        gtol=float(ctx.get("gtol", _DEFAULT_GTOL)),
    )
    total_nfev += int(nfev_b)
    return x_opt, total_nfev


def _make_capped_lower_weights(ctx: dict[str, Any], w_cap: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Return capped pose-balance weights for Block 2 (or original weights if w_cap is None)."""
    w_orig = ctx["w_L_bal_orig"]
    if w_cap is None:
        return w_orig, ctx["sqrt_wL_orig"]
    cap = float(w_cap)
    nz = w_orig > 0.0
    if not np.any(nz) or cap <= 0.0:
        return w_orig, ctx["sqrt_wL_orig"]
    corr_n = float(ctx["corr_n"])
    rel = w_orig * corr_n
    rel_c = np.zeros_like(rel)
    rel_c[nz] = np.minimum(rel[nz], cap)
    mean_c = float(np.mean(rel_c[nz]))
    if mean_c <= 1e-18:
        return w_orig, ctx["sqrt_wL_orig"]
    w_out = (rel_c / mean_c) / corr_n
    return w_out, np.sqrt(np.maximum(w_out, 0.0))


def _set_block_context(ctx: dict[str, Any], block_mode: str, *, b2_w_cap: float | None = None) -> None:
    """Switch active block mode and associated weighting cleanly (single source of truth)."""
    if block_mode not in _VALID_BLOCK_MODES:
        raise ValueError(f"Unknown block_mode: {block_mode!r}")
    ctx["block_mode"] = block_mode
    if block_mode == "block1_heading":
        ctx["w_S_bal"] = ctx["w_S_unif"]
        ctx["sqrt_wS"] = ctx["sqrt_wS_unif"]
        ctx["w_L_bal"] = ctx["w_L_bal_orig"]
        ctx["sqrt_wL"] = ctx["sqrt_wL_orig"]
    elif block_mode == "block2_mounts":
        ctx["w_S_bal"] = ctx["w_S_bal_orig"]
        ctx["sqrt_wS"] = ctx["sqrt_wS_orig"]
        w_l, sq_l = _make_capped_lower_weights(ctx, b2_w_cap)
        ctx["w_L_bal"] = w_l
        ctx["sqrt_wL"] = sq_l
    else:
        ctx["w_S_bal"] = ctx["w_S_bal_orig"]
        ctx["sqrt_wS"] = ctx["sqrt_wS_orig"]
        ctx["w_L_bal"] = ctx["w_L_bal_orig"]
        ctx["sqrt_wL"] = ctx["sqrt_wL_orig"]


def _apply_block_pins(
    ctx: dict[str, Any],
    lb_perm: np.ndarray,
    ub_perm: np.ndarray,
    x_cur: np.ndarray,
    block_mode: str,
    drift_active: np.ndarray,
) -> None:
    """Start from permanent bounds and pin all columns outside the active block."""
    im = ctx["idx_map"]
    lb = lb_perm.copy()
    ub = ub_perm.copy()
    xc = np.clip(x_cur, lb_perm, ub_perm)

    def _pin(j: int) -> None:
        v = float(xc[j])
        lb[j] = v
        ub[j] = v

    def _pin_range(a: int, b: int) -> None:
        for j in range(a, b):
            _pin(j)

    k_imu = ctx["k_imu"]
    n_fk = ctx["n_free_k"]
    bone_cols = range(im["bones_start"], im["bones_start"] + im["n_bones"]) if not ctx["lock_cal_bones"] else range(0)

    if block_mode == "block1_heading":
        # Free: (psi0, phi_i, u_edges, gated dpsi_i)
        for j in bone_cols:
            _pin(j)
        _pin(im["y_floor"])
        if im["w6t"] >= 0:
            _pin(im["w6t"])
        if im["coronal_bow_rad"] >= 0:
            _pin(im["coronal_bow_rad"])
        if im["d_r2"] >= 0:
            _pin(im["d_r2"])
        _pin_range(im["dy_start"], im["dy_start"] + k_imu)
        _pin_range(im["dxz_start"], im["dxz_start"] + 2 * k_imu)
        if n_fk > 0:
            for i in range(k_imu):
                if not bool(drift_active[i]):
                    b0 = im["drift_start"] + i * n_fk
                    _pin_range(b0, b0 + n_fk)
    elif block_mode == "block2_mounts":
        # Free: (dy_i, dx_i, dz_i)
        for j in bone_cols:
            _pin(j)
        _pin(im["y_floor"])
        _pin(im["psi0"])
        if im["coronal_bow_rad"] >= 0:
            _pin(im["coronal_bow_rad"])
        if im["d_r2"] >= 0:
            _pin(im["d_r2"])
        _pin_range(im["phi_start"], im["phi_start"] + k_imu)
        _pin_range(im["u_start"], im["u_end"])
        if n_fk > 0:
            _pin_range(im["drift_start"], im["drift_end"])
    elif block_mode == "block3_bones":
        # Free: (bones, foot_shift [if unpinned], y_floor, coronal_bow, d_r2)
        _pin(im["psi0"])
        if im["w6t"] >= 0:
            _pin(im["w6t"])
        _pin_range(im["phi_start"], im["phi_start"] + k_imu)
        _pin_range(im["dy_start"], im["dy_start"] + k_imu)
        _pin_range(im["dxz_start"], im["dxz_start"] + 2 * k_imu)
        _pin_range(im["u_start"], im["u_end"])
        if n_fk > 0:
            _pin_range(im["drift_start"], im["drift_end"])

    ctx["lb"] = lb
    ctx["ub"] = ub


def _compute_svf_drift_gate(
    ctx: dict[str, Any],
    x_zero: np.ndarray,
    lb_perm: np.ndarray,
    ub_perm: np.ndarray,
    *,
    h_ratio_thresh: float = _DEFAULT_DRIFT_GATE_H_RATIO,
    dc_thresh: float = _DEFAULT_DRIFT_GATE_DC,
    min_span_deg: float = _DEFAULT_DRIFT_GATE_MIN_SPAN_DEG,
    emp_sig_floor_mps2: float = _DEFAULT_DRIFT_EMP_SIG_FLOOR_MPS2,
    use_df_chi2: bool = False,
    chi2_alpha: float = _DEFAULT_DRIFT_GATE_ALPHA,
    loss: str = "cauchy",
    f_scale: float = 2.5,
) -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
    """Dynamic-only SVF drift gate evaluated at dpsi = 0 with empirical active noise.

    Calibrates per-edge SVF noise using active-motion-weighted residual RMS and
    the shared masked Bartlett lag-2 autocorrelation factor (floored at
    emp_sig_floor_mps2). Unpins dpsi_s strictly per-slot (FIX-3 marginal, zero
    neighbor cross-unlock) when H_svf / H_prior >= h_ratio_thresh AND
    svf_dC >= dc_thresh_eff AND 1-step MAP est_span_deg >= min_span_deg.
    When use_df_chi2=True, dc_thresh_eff = max(dc_thresh, 0.5 * chi2.isf(chi2_alpha, max(1, df_eff)))
    using the exact penalized Bayesian effective DOF df_eff = tr((H_s + H_p)^-1 H_s).
    """
    from scipy.stats import chi2 as _chi2
    k_imu = ctx["k_imu"]
    n_fk = ctx["n_free_k"]
    im = ctx["idx_map"]
    active = np.zeros(k_imu, dtype=bool)
    report: dict[str, dict[str, Any]] = {}
    if n_fk == 0 or ctx["mS"] <= 0 or not ctx["svf_edges"]:
        for s in ctx["active_imus"]:
            report[s] = {
                "active": False,
                "h_svf": 0.0,
                "h_prior": 0.0,
                "h_ratio": 0.0,
                "svf_dC": 0.0,
                "est_span_deg": 0.0,
            }
        return active, report

    saved_lb, saved_ub = ctx["lb"], ctx["ub"]
    try:
        # Unpin drift cols temporarily so PRIOR_DRIFT FD populates H_prior cleanly
        ctx["lb"] = lb_perm.copy()
        ctx["ub"] = ub_perm.copy()
        x_z = np.clip(x_zero.copy(), lb_perm, ub_perm)
        x_z[im["drift_start"]:im["drift_end"]] = 0.0
        r_z, det_z = _eval_residuals_core(ctx, x_z, return_details=True)
        slices = det_z["slices"]
        channels = det_z["channels"]
        w_z, _ = _irls_weights_and_cost(r_z, loss, f_scale, slices=slices, iso_cauchy_svf=ctx["iso_cauchy_svf"])
        svf_slices = {k: v for k, v in slices.items() if k.startswith("SVF_")}
        pr_slices = {k: v for k, v in slices.items() if k == "PRIOR_DRIFT"}

        # Active-motion-weighted empirical SVF noise + shared masked Bartlett lag-2
        corr_n = max(1, int(round(_EFF_CORR_TIME_S / max(float(ctx["dt_s"]), 1e-6))))
        w_svf_cal = w_z.copy()
        for p, c in ctx["svf_edges"]:
            nm = f"SVF_{p}_{c}"
            if nm not in svf_slices or nm not in channels:
                continue
            rs, re = svf_slices[nm]
            cd = channels[nm]
            rw = np.asarray(cd["raw_whitened"], dtype=np.float64)
            sig_nom = float(cd["sigma"])
            obs = ctx["edge_obs_S"][(p, c)]
            ac_xz2 = ctx["a_S"][c][:, 0] ** 2 + ctx["a_S"][c][:, 2] ** 2
            ap_xz2 = ctx["a_S"][p][:, 0] ** 2 + ctx["a_S"][p][:, 2] ** 2
            a_w = np.where(obs, 0.5 * (ac_xz2 + ap_xz2), 0.0)
            w_sum = float(np.sum(a_w))
            if w_sum > 1e-6:
                e2 = np.mean((rw * sig_nom) ** 2, axis=1)
                rms_act = math.sqrt(float(np.sum(a_w * e2) / w_sum))
                rw_d = rw[::corr_n]
                g_ac = bartlett_lag2_inflation(rw_d.ravel(), rw_d.shape[0])
                sig_eff = float(np.clip(rms_act * math.sqrt(g_ac), emp_sig_floor_mps2, 0.50))
                w_svf_cal[rs:re] *= (sig_nom / sig_eff) ** 2

        n_p = ctx["n_params"]
        H_svf = np.zeros((n_p, n_p), dtype=np.float64)
        g_svf = np.zeros(n_p, dtype=np.float64)
        H_pr = np.zeros((n_p, n_p), dtype=np.float64)
        g_pr = np.zeros(n_p, dtype=np.float64)
        if svf_slices:
            _accumulate_block_normal_eqs(ctx, x_z, r_z, w_svf_cal, svf_slices, H_svf, g_svf)
        if pr_slices:
            _accumulate_block_normal_eqs(ctx, x_z, r_z, w_z, pr_slices, H_pr, g_pr)

        # Also compute exact Schur-complemented joint drift cost drop profiling out (psi0, phi, u_edges)
        d_all = np.arange(im["drift_start"], im["drift_end"], dtype=np.int64)
        nuis = np.array(
            [im["psi0"]]
            + list(range(im["phi_start"], im["phi_start"] + k_imu))
            + list(range(im["u_start"], im["u_end"])),
            dtype=np.int64,
        )
        H_nn = 0.5 * (H_svf[np.ix_(nuis, nuis)] + H_svf[np.ix_(nuis, nuis)].T)
        H_nd = H_svf[np.ix_(nuis, d_all)]
        H_dd = 0.5 * (H_svf[np.ix_(d_all, d_all)] + H_svf[np.ix_(d_all, d_all)].T)
        H_pd = 0.5 * (H_pr[np.ix_(d_all, d_all)] + H_pr[np.ix_(d_all, d_all)].T)
        g_n = g_svf[nuis]
        g_d = g_svf[d_all]
        try:
            H_nn_reg = H_nn + 1e-9 * np.eye(nuis.size)
            H_sch = H_dd - H_nd.T @ np.linalg.solve(H_nn_reg, H_nd)
            g_sch = g_d - H_nd.T @ np.linalg.solve(H_nn_reg, g_n)
            H_sch = 0.5 * (H_sch + H_sch.T)
            d_step = np.linalg.solve(H_sch + H_pd + 1e-9 * np.eye(d_all.size), g_sch)
            dc_joint = float(max(0.0, 0.5 * float(g_sch @ d_step)))
            df_joint = float(max(1.0, np.trace(np.linalg.solve(H_sch + H_pd + 1e-12 * np.eye(d_all.size), H_sch))))
            p_joint = float(_chi2.sf(2.0 * dc_joint, df_joint))
        except np.linalg.LinAlgError:
            H_sch = H_dd
            g_sch = g_d
            dc_joint = 0.0
            df_joint = 1.0
            p_joint = 1.0

        t_grid_s = ctx["t_grid_s"]
        dur_s = max(0.0, float(t_grid_s[-1] - t_grid_s[0])) if len(t_grid_s) >= 2 else 0.0

        for i, s in enumerate(ctx["active_imus"]):
            loc_cols = np.arange(i * n_fk, (i + 1) * n_fk, dtype=np.int64)
            Hs = 0.5 * (H_sch[np.ix_(loc_cols, loc_cols)] + H_sch[np.ix_(loc_cols, loc_cols)].T)
            Hp = 0.5 * (H_pd[np.ix_(loc_cols, loc_cols)] + H_pd[np.ix_(loc_cols, loc_cols)].T)
            gs = g_sch[loc_cols]
            if n_fk == 1:
                hs_val = float(Hs[0, 0])
                hp_val = max(float(Hp[0, 0]), 1e-12)
                ratio = hs_val / hp_val
                dc_val = 0.5 * float(gs[0] * gs[0]) / max(hs_val + hp_val, 1e-12)
                r_map_rps = math.sqrt(max(2.0 * dc_val, 0.0) / max(hs_val + hp_val, 1e-12))
                est_span_deg = float(r_map_rps * dur_s * _RAD2DEG)
                df_eff = float(hs_val / max(hs_val + hp_val, 1e-12))
                df_chi = max(1.0, df_eff)
                p_val = float(_chi2.sf(2.0 * dc_val, df_chi))
                dc_thresh_eff = float(max(dc_thresh, 0.5 * float(_chi2.isf(chi2_alpha, df_chi)))) if use_df_chi2 else float(dc_thresh)
                entry = {
                    "active": bool(
                        (ratio >= h_ratio_thresh)
                        and (dc_val >= dc_thresh_eff)
                        and (est_span_deg >= min_span_deg)
                    ),
                    "h_svf": hs_val,
                    "h_prior": hp_val,
                    "h_ratio": ratio,
                    "svf_dC": dc_val,
                    "dc_thresh_eff": dc_thresh_eff,
                    "df_eff": df_eff,
                    "p_val": p_val,
                    "est_span_deg": est_span_deg,
                    "svf_dC_joint": dc_joint,
                    "df_joint": df_joint,
                    "p_joint": p_joint,
                }
            else:
                # Project spline knots onto pure linear drift rate mode (rad/s) for scale-invariant ratio
                e_rate = ctx["knot_t"][ctx["free_cols"]] - float(ctx["knot_t"][ctx["fixed_k"]])
                en = float(np.dot(e_rate, e_rate))
                if en > 1e-12:
                    hs_rate = float(e_rate @ Hs @ e_rate)
                    hp_rate = max(float(e_rate @ Hp @ e_rate), 1e-12)
                    ratio_rate = hs_rate / hp_rate
                else:
                    hs_rate = float(np.trace(Hs))
                    hp_rate = max(float(np.trace(Hp)), 1e-12)
                    ratio_rate = hs_rate / hp_rate
                try:
                    d_map = np.linalg.solve(Hs + Hp + 1e-12 * np.eye(n_fk), gs)
                    dc_val = max(0.0, 0.5 * float(gs @ d_map))
                    df_eff = float(max(0.0, np.trace(np.linalg.solve(Hs + Hp + 1e-12 * np.eye(n_fk), Hs))))
                    full_d = np.zeros(len(ctx["knot_t"]), dtype=np.float64)
                    full_d[ctx["free_cols"]] = d_map
                    est_span_deg = float(np.ptp(full_d) * _RAD2DEG)
                except np.linalg.LinAlgError:
                    dc_val = 0.0
                    df_eff = 1.0
                    est_span_deg = 0.0
                df_chi = max(1.0, df_eff)
                p_val = float(_chi2.sf(2.0 * dc_val, df_chi))
                dc_thresh_eff = float(max(dc_thresh, 0.5 * float(_chi2.isf(chi2_alpha, df_chi)))) if use_df_chi2 else float(dc_thresh)
                ratio = ratio_rate
                entry = {
                    "active": bool(
                        (ratio >= h_ratio_thresh)
                        and (dc_val >= dc_thresh_eff)
                        and (est_span_deg >= min_span_deg)
                    ),
                    "h_svf": hs_rate,
                    "h_prior": hp_rate,
                    "h_ratio": ratio,
                    "svf_dC": dc_val,
                    "dc_thresh_eff": dc_thresh_eff,
                    "df_eff": df_eff,
                    "p_val": p_val,
                    "est_span_deg": est_span_deg,
                    "svf_dC_joint": dc_joint,
                    "df_joint": df_joint,
                    "p_joint": p_joint,
                }
            active[i] = entry["active"]
            report[s] = entry

        if n_fk > 1:
            pin_phi_ch_eff = not bool(ctx.get("hc_yaw_obs", True))
            unlocked_imu = {
                s for i, s in enumerate(ctx["active_imus"])
                if active[i] and not (s == "CHEST" and pin_phi_ch_eff)
            }
            if len(unlocked_imu) >= 2:
                adj: dict[str, list[str]] = {s: [] for s in ctx["active_imus"]}
                for p, c in ctx["svf_edges"]:
                    if p != "HEAD" and c != "HEAD" and p in adj and c in adj:
                        adj[p].append(c)
                        adj[c].append(p)

                def _bfs_imu(start: str, skip: str | None = None) -> set[str]:
                    vis = {start}
                    stk = [start]
                    while stk:
                        cur = stk.pop()
                        for nb in adj[cur]:
                            if nb != skip and nb not in vis:
                                vis.add(nb)
                                stk.append(nb)
                    return vis

                for i, s in enumerate(ctx["active_imus"]):
                    if active[i] or len(adj[s]) < 2 or (s == "CHEST" and pin_phi_ch_eff):
                        continue
                    if float(report[s].get("h_ratio", 0.0)) < h_ratio_thresh:
                        continue
                    u_comp = unlocked_imu & _bfs_imu(s)
                    if len(u_comp) >= 2 and not u_comp.issubset(_bfs_imu(next(iter(u_comp)), skip=s)):
                        active[i] = True
                        report[s]["active"] = True
                        report[s]["unlocked_by_bridge"] = True
    finally:
        ctx["lb"] = saved_lb
        ctx["ub"] = saved_ub
    return active, report


def _solve_ctx_decoupled(
    ctx: dict[str, Any],
    x_start: np.ndarray,
    max_nfev: int,
    *,
    b2_w_cap: float | None = _DEFAULT_B2_W_CAP,
    max_passes: int = _DEFAULT_DECOUPLED_MAX_PASSES,
    drift_gate_h_ratio: float = _DEFAULT_DRIFT_GATE_H_RATIO,
    drift_gate_dc: float = _DEFAULT_DRIFT_GATE_DC,
    ang_tol_deg: float = _DEFAULT_DECOUPLED_ANG_TOL_DEG,
    bone_tol_mm: float = _DEFAULT_DECOUPLED_BONE_TOL_MM,
) -> tuple[np.ndarray, int, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Hybrid A + B 3-block decoupled outer loop with dynamic-only drift gating."""
    im = ctx["idx_map"]
    lb_perm = ctx["lb"].copy()
    ub_perm = ctx["ub"].copy()
    x_cur = np.clip(x_start.copy(), lb_perm, ub_perm)
    k_imu = ctx["k_imu"]
    n_fk = ctx["n_free_k"]
    total_nfev = 0
    drift_active = np.zeros(k_imu, dtype=bool)
    drift_report: dict[str, dict[str, Any]] = {}
    conv_log: list[dict[str, Any]] = []

    try:
        for p_idx in range(max(1, int(max_passes))):
            t_pass = time.perf_counter()
            x_prev = x_cur.copy()

            # Block 1: Bone-independent dynamic heading, u_edges & gated drift (uniform SVF)
            _set_block_context(ctx, "block1_heading")
            if p_idx == 0:
                if n_fk > 0:
                    x_cur[im["drift_start"]:im["drift_end"]] = 0.0
                _apply_block_pins(ctx, lb_perm, ub_perm, x_cur, "block1_heading", np.zeros(k_imu, dtype=bool))
                x_cur, nf1 = _solve_ctx_two_stage(ctx, x_cur, max_nfev)
                total_nfev += nf1
                drift_active, drift_report = _compute_svf_drift_gate(
                    ctx,
                    x_cur,
                    lb_perm,
                    ub_perm,
                    h_ratio_thresh=drift_gate_h_ratio,
                    dc_thresh=drift_gate_dc,
                )
                if np.any(drift_active):
                    _apply_block_pins(ctx, lb_perm, ub_perm, x_cur, "block1_heading", drift_active)
                    x_cur, nf1d = _solve_ctx_two_stage(ctx, x_cur, max_nfev)
                    total_nfev += nf1d
            else:
                _apply_block_pins(ctx, lb_perm, ub_perm, x_cur, "block1_heading", drift_active)
                x_cur, nf1 = _solve_ctx_two_stage(ctx, x_cur, max_nfev)
                total_nfev += nf1

            # Block 2: Local 3D mounting & hinges (psi0, phi_i, dpsi_i pinned; capped w_bal)
            _set_block_context(ctx, "block2_mounts", b2_w_cap=b2_w_cap)
            _apply_block_pins(ctx, lb_perm, ub_perm, x_cur, "block2_mounts", drift_active)
            x_cur, nf2 = _solve_ctx_two_stage(ctx, x_cur, max_nfev)
            total_nfev += nf2

            # Block 3: Closed-chain proportions & single flat floor (psi0, phi, dy, dxz, dpsi pinned; w_bal ON)
            _set_block_context(ctx, "block3_bones")
            _apply_block_pins(ctx, lb_perm, ub_perm, x_cur, "block3_bones", drift_active)
            x_cur, nf3 = _solve_ctx_two_stage(ctx, x_cur, max_nfev)
            total_nfev += nf3

            d_psi0_deg = float(abs(_wrap_rad(x_cur[im["psi0"]] - x_prev[im["psi0"]])) * _RAD2DEG)
            d_dy_deg = float(np.max(np.abs(_wrap_rad(
                x_cur[im["dy_start"]:im["dy_start"] + k_imu] - x_prev[im["dy_start"]:im["dy_start"] + k_imu]
            ))) * _RAD2DEG) if k_imu > 0 else 0.0
            d_dxz_deg = float(np.max(np.abs(
                x_cur[im["dxz_start"]:im["dxz_start"] + 2 * k_imu] - x_prev[im["dxz_start"]:im["dxz_start"] + 2 * k_imu]
            )) * _RAD2DEG) if k_imu > 0 else 0.0
            if not ctx["lock_cal_bones"] and im["n_bones"] > 0:
                bs = im["bones_start"]
                be = bs + im["n_bones"]
                d_bone_mm = float(np.max(np.abs(x_cur[bs:be] - x_prev[bs:be])) * 1000.0)
            else:
                d_bone_mm = 0.0

            conv_log.append({
                "pass": int(p_idx + 1),
                "psi0_R_deg": float(-_wrap_rad(x_cur[im["psi0"]]) * _RAD2DEG),
                "max_d_psi0_deg": d_psi0_deg,
                "max_d_dy_deg": d_dy_deg,
                "max_d_dxz_deg": d_dxz_deg,
                "max_d_bone_mm": d_bone_mm,
                "wall_s": float(time.perf_counter() - t_pass),
                "drift_gated_active": [s for i, s in enumerate(ctx["active_imus"]) if bool(drift_active[i])],
            })

            if (
                max(d_psi0_deg, d_dy_deg, d_dxz_deg) < float(ang_tol_deg)
                and d_bone_mm < float(bone_tol_mm)
            ):
                break
    finally:
        ctx["lb"] = lb_perm
        ctx["ub"] = ub_perm
        _set_block_context(ctx, "all")

    return x_cur, total_nfev, conv_log, drift_report


def _capture_u_rt(ctx: dict[str, Any], x: np.ndarray) -> dict[tuple[str, str], tuple[np.ndarray | None, np.ndarray]]:
    r_right = _compute_r_right(ctx, x)
    im = ctx["idx_map"]
    out: dict[tuple[str, str], tuple[np.ndarray | None, np.ndarray]] = {}
    for (p, c), (us, ue) in im["u_slices"].items():
        if p == "HEAD":
            out[(p, c)] = (None, r_right[c] @ x[us:ue])
        else:
            out[(p, c)] = (r_right[p] @ x[us:us + 3], r_right[c] @ x[us + 3:ue])
    return out


def _restore_u_rt(
    ctx: dict[str, Any],
    x: np.ndarray,
    u_rt_map: dict[tuple[str, str], tuple[np.ndarray | None, np.ndarray]],
    lb_perm: np.ndarray,
    ub_perm: np.ndarray,
) -> float:
    """Keep sensor-frame u_rt_i bit-exact invariant across B_i updates."""
    r_right = _compute_r_right(ctx, x)
    im = ctx["idx_map"]
    max_err_m = 0.0
    for (p, c), (us, ue) in im["u_slices"].items():
        up_rt, uc_rt = u_rt_map[(p, c)]
        if p == "HEAD":
            uc_new = np.clip(r_right[c].T @ uc_rt, lb_perm[us:ue], ub_perm[us:ue])
            x[us:ue] = uc_new
            max_err_m = max(max_err_m, float(np.max(np.abs((r_right[c] @ uc_new) - uc_rt))))
        else:
            up_new = np.clip(r_right[p].T @ up_rt, lb_perm[us:us + 3], ub_perm[us:us + 3])
            uc_new = np.clip(r_right[c].T @ uc_rt, lb_perm[us + 3:ue], ub_perm[us + 3:ue])
            x[us:us + 3] = up_new
            x[us + 3:ue] = uc_new
            max_err_m = max(
                max_err_m,
                float(np.max(np.abs((r_right[p] @ up_new) - up_rt))),
                float(np.max(np.abs((r_right[c] @ uc_new) - uc_rt))),
            )
    return max_err_m


def _max_u_rt_diff_mm(
    u_a: dict[tuple[str, str], tuple[np.ndarray | None, np.ndarray]],
    u_b: dict[tuple[str, str], tuple[np.ndarray | None, np.ndarray]],
) -> float:
    mx = 0.0
    for k, (ap, ac) in u_a.items():
        bp, bc = u_b[k]
        mx = max(mx, float(np.linalg.norm(ac - bc) * 1000.0))
        if ap is not None and bp is not None:
            mx = max(mx, float(np.linalg.norm(ap - bp) * 1000.0))
    return mx


def bartlett_lag2_inflation(
    res: np.ndarray,
    n_samples: int,
    *,
    lo: float = 1.0,
    hi: float = 12.0,
) -> float:
    """Shared masked Bartlett lag-2 Newey-West autocorrelation inflation factor g_ac.

    Excludes identically-zero masked rows so gaps do not distort ACF, requires m >= 4
    active rows, and uses standard lag-1 (2/3) and lag-2 (1/3) Bartlett weights.
    """
    r = np.asarray(res, dtype=np.float64)
    if r.size == 0 or n_samples < 4:
        return 1.0
    if r.size % n_samples == 0:
        ndim = r.size // n_samples
        rm = r.reshape(n_samples, ndim)
        act = np.sum(np.abs(rm), axis=1) > 1e-15
        rm = rm[act]
    else:
        rm = r[:, None]
        rm = rm[np.abs(rm[:, 0]) > 1e-15]
    m = rm.shape[0]
    if m < 4:
        return 1.0
    c0 = float(np.mean(rm * rm))
    if not np.isfinite(c0) or c0 <= 1e-18:
        return 1.0
    r1 = float(np.mean(rm[1:] * rm[:-1])) / c0
    r2 = float(np.mean(rm[2:] * rm[:-2])) / c0
    g = 1.0 + 2.0 * ((2.0 / 3.0) * r1 + (1.0 / 3.0) * r2)
    return float(np.clip(g, lo, hi)) if np.isfinite(g) else 1.0


def _compute_hc_yaw_info(ctx: dict[str, Any], x: np.ndarray) -> float:
    """Compute Bartlett-inflated Schur-complemented SVF_HEAD_CHEST Fisher yaw info on phi_CH."""
    if ctx["mS"] <= 0 or ("HEAD", "CHEST") not in ctx["svf_edges"] or "CHEST" not in ctx["slot_idx"]:
        return 0.0
    obs = ctx["edge_obs_S"].get(("HEAD", "CHEST"))
    if obs is None or int(np.sum(obs)) < 10:
        return 0.0
    im = ctx["idx_map"]
    if ctx.get("eff_ch_rot_scale", False):
        ch_sc = _compute_ch_rot_scale_S(ctx, x, _compute_r_right(ctx, x))
        ctx["ch_rot_scale_S"] = ch_sc
        ctx["ch_sqrt_rot_scale_S"] = np.sqrt(np.clip(ch_sc, 0.0, 1.0))
    r_vec, det = _eval_residuals_core(ctx, x, return_details=True)
    if "SVF_HEAD_CHEST" not in det["slices"]:
        return 0.0
    raw_hc = det["channels"]["SVF_HEAD_CHEST"]["raw_whitened"]
    corr_n = max(1, int(round(_EFF_CORR_TIME_S / max(float(ctx["dt_s"]), 1e-6))))
    raw_d = raw_hc[::corr_n]
    g_ac = bartlett_lag2_inflation(raw_d.ravel(), raw_d.shape[0])
    w_vec, _ = _irls_weights_and_cost(
        r_vec, "cauchy", 2.5, slices=det["slices"], iso_cauchy_svf=ctx["iso_cauchy_svf"], ctx=ctx,
    )
    w_vec = w_vec / g_ac
    n_p = ctx["n_params"]
    ic = ctx["slot_idx"]["CHEST"]
    j_phi = im["phi_start"] + ic
    us, ue = im["u_slices"][("HEAD", "CHEST")]
    # Temporarily ensure [phi_CH, u_ch] are unpinned so true physical Fisher info is evaluated
    saved_lb = ctx["lb"]
    saved_ub = ctx["ub"]
    lb_eval = saved_lb.copy()
    ub_eval = saved_ub.copy()
    for j in (j_phi, *range(us, ue)):
        if (ub_eval[j] - lb_eval[j]) <= 1e-12:
            lb_eval[j] = float(x[j]) - 1.0
            ub_eval[j] = float(x[j]) + 1.0
    ctx["lb"] = lb_eval
    ctx["ub"] = ub_eval
    try:
        H = np.zeros((n_p, n_p), dtype=np.float64)
        g = np.zeros(n_p, dtype=np.float64)
        _accumulate_block_normal_eqs(ctx, x, r_vec, w_vec, {"SVF_HEAD_CHEST": det["slices"]["SVF_HEAD_CHEST"]}, H, g)
    finally:
        ctx["lb"] = saved_lb
        ctx["ub"] = saved_ub
    h_pp = float(H[j_phi, j_phi])
    h_pu = H[j_phi, us:ue]
    iso_r = float(ctx.get("p1_iso_u_ridge_m") or _DEFAULT_P1_ISO_U_RIDGE_M)
    h_uu = 0.5 * (H[us:ue, us:ue] + H[us:ue, us:ue].T) + (1.0 / (iso_r ** 2)) * np.eye(ue - us)
    try:
        info = h_pp - float(h_pu @ np.linalg.solve(h_uu, h_pu))
    except np.linalg.LinAlgError:
        info = 0.0
    return max(0.0, float(info)) if np.isfinite(info) else 0.0


def _apply_v32_pins(
    ctx: dict[str, Any],
    lb_perm: np.ndarray,
    ub_perm: np.ndarray,
    x_cur: np.ndarray,
    sub_mode: str,
    *,
    drift_active: np.ndarray | None = None,
    pin_phi_ch: bool = False,
    pin_y_floor_zero: bool = False,
) -> None:
    """Apply exact lb == ub equality pins for one decoupled_v32 sub-block."""
    im = ctx["idx_map"]
    lb = lb_perm.copy()
    ub = ub_perm.copy()
    xc = np.clip(x_cur, lb_perm, ub_perm)

    def _pin(j: int, val: float | None = None) -> None:
        v = float(xc[j]) if val is None else float(val)
        lb[j] = v
        ub[j] = v

    def _pin_range(a: int, b: int) -> None:
        for j in range(a, b):
            _pin(j)

    k_imu = ctx["k_imu"]
    n_fk = ctx["n_free_k"]
    bone_cols = range(im["bones_start"], im["bones_start"] + im["n_bones"]) if not ctx["lock_cal_bones"] else range(0)
    si = ctx["slot_idx"]

    if sub_mode == "p1_heading":
        for j in bone_cols:
            _pin(j)
        _pin(im["y_floor"])
        if im["w6t"] >= 0:
            _pin(im["w6t"])
        if im["coronal_bow_rad"] >= 0:
            _pin(im["coronal_bow_rad"])
        if im["d_r2"] >= 0:
            _pin(im["d_r2"])
        _pin(im["psi0"])
        _pin_range(im["dy_start"], im["dy_start"] + k_imu)
        _pin_range(im["dxz_start"], im["dxz_start"] + 2 * k_imu)
        if pin_phi_ch and "CHEST" in si:
            i_ch = int(si["CHEST"])
            _pin(im["phi_start"] + i_ch)
            if n_fk > 0:
                b_ch = im["drift_start"] + i_ch * n_fk
                for k_d in range(n_fk):
                    _pin(b_ch + k_d, 0.0)
        if n_fk > 0:
            for i in range(k_imu):
                if drift_active is None or not bool(drift_active[i]):
                    b0 = im["drift_start"] + i * n_fk
                    _pin_range(b0, b0 + n_fk)
    if sub_mode == "p2a_torso":
        for j in bone_cols:
            _pin(j)
        _pin(im["y_floor"])
        if im["w6t"] >= 0:
            _pin(im["w6t"])
        if im["coronal_bow_rad"] >= 0:
            _pin(im["coronal_bow_rad"])
        if im["d_r2"] >= 0:
            _pin(im["d_r2"])
        _pin_range(im["phi_start"], im["phi_start"] + k_imu)
        _pin_range(im["u_start"], im["u_end"])
        if n_fk > 0:
            _pin_range(im["drift_start"], im["drift_end"])
        lb_locked_slots = set(ctx.get("_lb_locked_slots") or ())
        if lb_locked_slots:
            _pin(im["psi0"])
        for i, s in enumerate(ctx["active_imus"]):
            if s in lb_locked_slots:
                _pin(im["dy_start"] + i)
                _pin(im["dxz_start"] + 2 * i)
                _pin(im["dxz_start"] + 2 * i + 1)
            elif s in TORSO_IMUS:
                if ctx.get("p2a_lock_torso_tilt", True):
                    _pin(im["dxz_start"] + 2 * i, 0.0)
                    _pin(im["dxz_start"] + 2 * i + 1, 0.0)
            else:
                _pin(im["dy_start"] + i)
                _pin(im["dxz_start"] + 2 * i)
                _pin(im["dxz_start"] + 2 * i + 1)
    elif sub_mode == "p2a_legs_r6":
        for j in bone_cols:
            _pin(j)
        _pin(im["y_floor"])
        _pin(im["psi0"])
        if im["w6t"] >= 0:
            _pin(im["w6t"])
        if im["coronal_bow_rad"] >= 0:
            _pin(im["coronal_bow_rad"])
        if im["d_r2"] >= 0:
            _pin(im["d_r2"])
        _pin_range(im["phi_start"], im["phi_start"] + k_imu)
        _pin_range(im["u_start"], im["u_end"])
        if n_fk > 0:
            _pin_range(im["drift_start"], im["drift_end"])
        for i, s in enumerate(ctx["active_imus"]):
            if s in TORSO_IMUS:
                _pin(im["dy_start"] + i)
                _pin(im["dxz_start"] + 2 * i)
                _pin(im["dxz_start"] + 2 * i + 1)
    elif sub_mode == "p2b_bones":
        _pin(im["psi0"])
        _pin_range(im["phi_start"], im["phi_start"] + k_imu)
        _pin_range(im["dy_start"], im["dy_start"] + k_imu)
        _pin_range(im["dxz_start"], im["dxz_start"] + 2 * k_imu)
        _pin_range(im["u_start"], im["u_end"])
        if (not ctx["lock_cal_bones"]) and ("HEAD", "CHEST") in im["u_slices"]:
            hc0, hc1 = im["u_slices"][("HEAD", "CHEST")]
            lb[hc0:hc1] = lb_perm[hc0:hc1]
            ub[hc0:hc1] = ub_perm[hc0:hc1]
        if n_fk > 0:
            _pin_range(im["drift_start"], im["drift_end"])
        if pin_y_floor_zero:
            _pin(im["y_floor"], 0.0)

    ctx["lb"] = lb
    ctx["ub"] = ub


def _solve_ctx_decoupled_v32(
    ctx: dict[str, Any],
    x_start: np.ndarray,
    max_nfev: int,
    *,
    enforce_floor_zero: bool,
    floor_warn_thresh_m: float,
    pin_init_fl0: bool,
    init_state: dict[str, Any] | None,
    b2_w_cap: float | None = _DEFAULT_B2_W_CAP,
    max_passes: int = _DEFAULT_DECOUPLED_MAX_PASSES,
    drift_gate_h_ratio: float = _DEFAULT_DRIFT_GATE_H_RATIO,
    drift_gate_dc: float = _DEFAULT_DRIFT_GATE_DC,
    drift_gate_use_df_chi2: bool = True,
    drift_gate_alpha: float = _DEFAULT_DRIFT_GATE_ALPHA,
    drift_prior_relax_on_strong: bool = True,
) -> tuple[np.ndarray, int, list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Decoupled v3.2 architecture: Pass 1 (dyn) -> Pass 2A (mounts) -> Pass 2B (bones) -> [Pass 3]."""
    im = ctx["idx_map"]
    lb_perm = ctx["lb"].copy()
    ub_perm = ctx["ub"].copy()
    orig_r1_coupled = bool(ctx["r1_head_coupled"])
    orig_eff_ch_rot = bool(ctx.get("eff_ch_rot_scale", False))
    x_cur = np.clip(x_start.copy(), lb_perm, ub_perm)
    if ctx.get("p2a_lock_torso_tilt", True):
        for i, s in enumerate(ctx["active_imus"]):
            if s in TORSO_IMUS:
                x_cur[im["dxz_start"] + 2 * i] = 0.0
                x_cur[im["dxz_start"] + 2 * i + 1] = 0.0
    k_imu = ctx["k_imu"]
    n_fk = ctx["n_free_k"]
    ifl = im["y_floor"]
    total_nfev = 0
    drift_active = np.zeros(k_imu, dtype=bool)
    drift_report: dict[str, dict[str, Any]] = {}
    conv_log: list[dict[str, Any]] = []
    pin_phi_ch = False
    floor_enforced_zero = False
    floor_height_warning = False
    suggested_floor_offset_m = 0.0
    floor_warning_message = ""
    floor_status = "FREE_FLOOR_AM" if ctx["mode"] == "auto_mount" else "FLOOR_OK"
    raw_y_floor_m = float(x_cur[ifl])
    free_eye_height_m = float(_eye_height_from_bones(ctx["init_bones"])) if ctx["lock_cal_bones"] else float("nan")
    x0_whp_fallback = float(x_cur[im["bones_start"] + 5]) if (not ctx["lock_cal_bones"]) else float(ctx["init_bones"]["hipsWidth"])
    hw_meta: dict[str, Any] = {
        "hips_width_source": "locked_cal_bones" if ctx["lock_cal_bones"] else "x0_fallback",
        "hips_width_svf_m": None,
        "hips_width_n_rows": {"L": 0, "R": 0},
        "hips_width_sigma_m": None,
        "hips_width_sigma_formal_m": None,
        "hips_width_fallback_reason": None,
        "hips_width_used_m": x0_whp_fallback,
    }
    p1_scales = {
        "*": 0.0,
        "SVF_*": 1.0,
        "PRIOR_U_ISO": 1.0 if (ctx.get("p1_iso_u_ridge_m") is not None) else 0.0,
        "PRIOR_DRIFT": 1.0,
    }
    from knee_solver import solve_knee_offsets_10hz
    from leg_mount_p8_adapter import decompose_ry_exp_dxz
    from lower_body_solver import run_lower_body_stages_1_to_5

    gk = ctx.get("geom_knee", {})
    si_all = ctx["slot_idx"]
    knee_standalone: dict[str, dict[str, Any]] = {}
    knee_solved_legs: list[tuple[str, str, str, int, int, dict[str, Any]]] = []
    for side_k, th_k, sh_k in (("L", "L_TH", "L_SH"), ("R", "R_TH", "R_SH")):
        if th_k in gk and sh_k in gk and th_k in si_all and sh_k in si_all and (th_k, sh_k) in im["u_slices"]:
            i_th_k, i_sh_k = int(si_all[th_k]), int(si_all[sh_k])
            dphi_0 = float(x_cur[im["phi_start"] + i_sh_k] - x_cur[im["phi_start"] + i_th_k])
            k_res = solve_knee_offsets_10hz(gk[th_k], gk[sh_k], float(ctx["dt_s"]), dphi_init=dphi_0)
            knee_standalone[side_k] = k_res
            if k_res.get("available", False):
                p1_scales[f"SVF_{th_k}_{sh_k}"] = 0.0
                knee_solved_legs.append((side_k, th_k, sh_k, i_th_k, i_sh_k, k_res))
    ctx["knee_standalone"] = knee_standalone

    # Run decoupled lower-body solver Stages 1-5 on locked Stage 0 knees
    pipe_ref = ctx.get("_pipe_ref")
    seg_mask_ref = ctx.get("_segment_mask_ref")
    lb_res: dict[str, Any] = {"available": False, "obs": {}, "obs_reasons": {}, "locked_params": {}}
    if pipe_ref is not None and knee_standalone:
        lb_res = run_lower_body_stages_1_to_5(
            pipe_ref,
            knee_standalone,
            segment_mask=seg_mask_ref,
        )
    ctx["lower_body_result"] = lb_res
    lb_obs = dict(lb_res.get("obs", {}))
    lb_lp = dict(lb_res.get("locked_params", {}))
    lb_slots_req = ("HIP", "L_TH", "R_TH", "L_SH", "R_SH")
    lb_edges_req = (("HIP", "L_TH"), ("HIP", "R_TH"), ("L_TH", "L_SH"), ("R_TH", "R_SH"))
    lb_mount_locked = bool(
        lb_res.get("available")
        and lb_obs.get("lower_body_mount_locked", False)
        and all(s in si_all for s in lb_slots_req)
        and all(e in im["u_slices"] for e in lb_edges_req)
    )
    lb_hips_width_locked = bool(
        lb_res.get("available")
        and lb_obs.get("hips_width_locked", False)
        and (not ctx["lock_cal_bones"])
        and lb_lp.get("hips_width_m") is not None
    )
    lb_upper_leg_locked = bool(
        lb_res.get("available")
        and lb_obs.get("upper_leg_locked", False)
        and (not ctx["lock_cal_bones"])
        and lb_lp.get("upper_leg_m") is not None
    )
    lb_lower_leg_locked = bool(
        lb_res.get("available")
        and lb_obs.get("lower_leg_locked", False)
        and (not ctx["lock_cal_bones"])
        and lb_lp.get("lower_leg_rot_m") is not None
    )
    lb_yaw_slots: tuple[str, ...] = lb_slots_req if lb_mount_locked else ()
    # Lock ONLY M_hip (HIP dy/dx/dz); p8 (leg_evidence.py) owns M_th and M_an for L_TH/R_TH/L_SH/R_SH!
    lb_locked_slots: tuple[str, ...] = ("HIP",) if lb_mount_locked else ()
    lb_locked_edges: tuple[tuple[str, str], ...] = lb_edges_req if lb_mount_locked else ()
    ctx["_lb_locked_slots"] = lb_locked_slots
    ctx["_lb_locked_edges"] = lb_locked_edges
    lb_locks = {
        "available": bool(lb_res.get("available")),
        "obs": lb_obs,
        "obs_reasons": dict(lb_res.get("obs_reasons", {})),
        "mount_locked": lb_mount_locked,
        "hips_width_locked": lb_hips_width_locked,
        "upper_leg_locked": lb_upper_leg_locked,
        "lower_leg_locked": lb_lower_leg_locked,
        "locked_slots": list(lb_locked_slots),
        "locked_yaw_slots": list(lb_yaw_slots),
        "locked_edges": [list(e) for e in lb_locked_edges],
        "p8_owns_leg_mounts": True,
        "hips_width_m": float(lb_lp["hips_width_m"]) if lb_hips_width_locked else None,
        "upper_leg_m": float(lb_lp["upper_leg_m"]) if lb_upper_leg_locked else None,
        "lower_leg_rot_m": float(lb_lp["lower_leg_rot_m"]) if lb_lower_leg_locked else None,
        "u_mid_pelv_m": lb_lp["u_mid_pelv_m"].copy() if (lb_mount_locked and "u_mid_pelv_m" in lb_lp) else None,
        "u_mid_board_m": lb_lp["u_mid_board_m"].copy() if (lb_mount_locked and "u_mid_board_m" in lb_lp) else None,
    }
    ctx["lower_body_locks"] = lb_locks

    # Freeze locked lower-body SVF edges in Pass 1 (only torso edges solve against HIP)
    if lb_mount_locked:
        for p_e, c_e in lb_locked_edges:
            p1_scales[f"SVF_{p_e}_{c_e}"] = 0.0

    # Lock lower-body bone lengths cleanly inside lb_perm/ub_perm (zero clamping!)
    if not ctx["lock_cal_bones"]:
        bs_lb = im["bones_start"]
        if lb_hips_width_locked:
            w_val = float(lb_lp["hips_width_m"])
            lb_perm[bs_lb + 5] = ub_perm[bs_lb + 5] = x_cur[bs_lb + 5] = w_val
            hw_meta = {
                "hips_width_source": "lower_body_solver_stage4",
                "hips_width_svf_m": w_val,
                "hips_width_n_rows": {
                    "L": int(lb_res.get("stage4", {}).get("primary", {}).get("n", 0)),
                    "R": int(lb_res.get("stage4", {}).get("primary", {}).get("n", 0)),
                },
                "hips_width_sigma_m": None,
                "hips_width_sigma_formal_m": None,
                "hips_width_fallback_reason": None,
                "hips_width_used_m": w_val,
            }
        if lb_upper_leg_locked:
            ul_val = float(lb_lp["upper_leg_m"])
            lb_perm[bs_lb + 6] = ub_perm[bs_lb + 6] = x_cur[bs_lb + 6] = ul_val
        if lb_lower_leg_locked:
            ll_rot_val = float(lb_lp["lower_leg_rot_m"])
            lb_perm[bs_lb + 7] = ub_perm[bs_lb + 7] = x_cur[bs_lb + 7] = ll_rot_val

    def _apply_lb_state_at_phi_hip(xc: np.ndarray, phi_hip_val: float) -> None:
        if not lb_mount_locked:
            return
        psi0_v = float(xc[im["psi0"]])
        dphi_rel = lb_lp["dphi_rel_rad"]
        B_map = lb_lp["B_by_slot"]
        u_anat_map = lb_lp["u_edges_anat"]
        # Lock shared relative yaws for all 5 lower-body slots (HIP + L/R TH/SH).
        for sl in lb_yaw_slots:
            i_s = int(si_all[sl])
            phi_s = float(_wrap_rad(phi_hip_val + float(dphi_rel[sl])))
            xc[im["phi_start"] + i_s] = phi_s
            if n_fk > 0:
                b_s = im["drift_start"] + i_s * n_fk
                xc[b_s:b_s + n_fk] = 0.0
        # Lock ONLY M_hip (HIP dy/dx/dz); p8 owns M_th and M_an for L_TH/R_TH/L_SH/R_SH!
        for sl in lb_locked_slots:
            i_s = int(si_all[sl])
            phi_s = float(_wrap_rad(phi_hip_val + float(dphi_rel[sl])))
            Q_s = _rot_y_mat(phi_s - psi0_v) @ (ctx["R_stand"][sl] @ B_map[sl])
            alpha_s, dx_s, dz_s = decompose_ry_exp_dxz(Q_s)
            dy_s = float(_wrap_rad(alpha_s))
            xc[im["dy_start"] + i_s] = dy_s
            xc[im["dxz_start"] + 2 * i_s] = dx_s
            xc[im["dxz_start"] + 2 * i_s + 1] = dz_s
            j_dy = im["dy_start"] + i_s
            j_dx = im["dxz_start"] + 2 * i_s
            j_dz = j_dx + 1
            lb_perm[j_dy] = min(lb_perm[j_dy], dy_s)
            ub_perm[j_dy] = max(ub_perm[j_dy], dy_s)
            lb_perm[j_dx] = min(lb_perm[j_dx], dx_s)
            ub_perm[j_dx] = max(ub_perm[j_dx], dx_s)
            lb_perm[j_dz] = min(lb_perm[j_dz], dz_s)
            ub_perm[j_dz] = max(ub_perm[j_dz], dz_s)
        for p_e, c_e in lb_locked_edges:
            us_e, ue_e = im["u_slices"][(p_e, c_e)]
            u_cat = np.concatenate((u_anat_map[(p_e, c_e)][0], u_anat_map[(p_e, c_e)][1]))
            xc[us_e:ue_e] = u_cat
            lb_perm[us_e:ue_e] = np.minimum(lb_perm[us_e:ue_e], u_cat)
            ub_perm[us_e:ue_e] = np.maximum(ub_perm[us_e:ue_e], u_cat)

    def _pin_lb_p1(xc: np.ndarray) -> None:
        if not lb_mount_locked:
            return
        for sl in lb_yaw_slots:
            i_s = int(si_all[sl])
            j_phi = im["phi_start"] + i_s
            ctx["lb"][j_phi] = ctx["ub"][j_phi] = float(xc[j_phi])
            if n_fk > 0:
                b_s = im["drift_start"] + i_s * n_fk
                xc[b_s:b_s + n_fk] = 0.0
                ctx["lb"][b_s:b_s + n_fk] = 0.0
                ctx["ub"][b_s:b_s + n_fk] = 0.0
        for sl in lb_locked_slots:
            i_s = int(si_all[sl])
            for j in (
                im["dy_start"] + i_s,
                im["dxz_start"] + 2 * i_s,
                im["dxz_start"] + 2 * i_s + 1,
            ):
                v = float(xc[j])
                ctx["lb"][j] = ctx["ub"][j] = v
        for p_e, c_e in lb_locked_edges:
            us_e, ue_e = im["u_slices"][(p_e, c_e)]
            for j in range(us_e, ue_e):
                v = float(xc[j])
                ctx["lb"][j] = ctx["ub"][j] = v

    def _optimize_shared_phi_hip(xc: np.ndarray) -> float:
        """Optimize the single shared room yaw phi_hip linking locked lower body to torso."""
        if not lb_mount_locked:
            return 0.0
        # Find torso edge directly attached to HIP
        conn_edge = None
        for cand_p in ("WAIST", "CHEST"):
            if (cand_p, "HIP") in ctx["svf_edges"]:
                conn_edge = (cand_p, "HIP")
                break
        if conn_edge is None:
            return float(xc[im["phi_start"] + int(si_all["HIP"])])
        i_hip = int(si_all["HIP"])
        phi_hip_cur = float(xc[im["phi_start"] + i_hip])
        rr_base = _compute_r_right(ctx, xc)
        sig_e = _svf_edge_sigma(ctx, conn_edge[0])
        p_e, c_e = conn_edge
        us_e, ue_e = im["u_slices"][conn_edge]
        obs_e = ctx["edge_obs_S"][conn_edge]
        w_e = ctx["w_S_unif"]
        if not np.any(obs_e & (w_e > 0)):
            return phi_hip_cur
        up_rt = rr_base[p_e] @ xc[us_e:us_e + 3]
        uc_rt = rr_base[c_e] @ xc[us_e + 3:ue_e]
        ap_rt = (ctx["a_S"][p_e] + ctx["kt_S"][p_e] @ up_rt)[obs_e]
        ac_rt = (ctx["a_S"][c_e] + ctx["kt_S"][c_e] @ uc_rt)[obs_e]
        wb = w_e[obs_e]
        ang_p = float(xc[im["phi_start"] + int(si_all[p_e])]) - _eval_drift(ctx, int(si_all[p_e]), ctx["b_S"], xc)
        ap_w = _rot_y_vec_batch(ang_p[obs_e], ap_rt)
        f_sc = 2.5 * sig_e

        def _obj(phi_try: float) -> float:
            ac_w = _rot_y_vec_batch(float(phi_try), ac_rt)
            r = ap_w - ac_w
            r2 = np.sum(r * r, axis=1)
            return float(np.sum(wb * np.log1p(r2 / (f_sc * f_sc))))

        grid = np.linspace(-np.pi, np.pi, 36, endpoint=False)
        vals = [_obj(float(g)) for g in grid]
        best_g = float(grid[int(np.argmin(vals))])
        # Include current value in comparison
        if _obj(phi_hip_cur) < min(vals):
            best_g = phi_hip_cur
        from scipy.optimize import minimize_scalar
        res_1d = minimize_scalar(_obj, bounds=(best_g - 0.25, best_g + 0.25), method="bounded")
        phi_best = float(_wrap_rad(float(res_1d.x)))
        if _obj(phi_best) < _obj(phi_hip_cur):
            _apply_lb_state_at_phi_hip(xc, phi_best)
            return phi_best
        return phi_hip_cur

    def _pin_knee_p1(xc: np.ndarray) -> None:
        if lb_mount_locked:
            _pin_lb_p1(xc)
            return
        for _, th_k, sh_k, _, i_sh_k, _ in knee_solved_legs:
            us_k, ue_k = im["u_slices"][(th_k, sh_k)]
            for j in range(us_k, ue_k):
                v = float(xc[j])
                ctx["lb"][j] = ctx["ub"][j] = v
            j_phi = im["phi_start"] + i_sh_k
            v_phi = float(xc[j_phi])
            ctx["lb"][j_phi] = ctx["ub"][j_phi] = v_phi
            if n_fk > 0:
                b_sh = im["drift_start"] + i_sh_k * n_fk
                xc[b_sh:b_sh + n_fk] = 0.0
                ctx["lb"][b_sh:b_sh + n_fk] = 0.0
                ctx["ub"][b_sh:b_sh + n_fk] = 0.0

    def _sync_knee_p1(xc: np.ndarray) -> None:
        if lb_mount_locked:
            phi_hip_now = float(xc[im["phi_start"] + int(si_all["HIP"])])
            _apply_lb_state_at_phi_hip(xc, phi_hip_now)
            ctx["_pass1_x_synced"] = xc.copy()
            return
        for side_k, th_k, sh_k, i_th_k, i_sh_k, k_res in knee_solved_legs:
            xc[im["phi_start"] + i_sh_k] = float(_wrap_rad(xc[im["phi_start"] + i_th_k] + k_res["dphi_rad"]))
            if n_fk > 0:
                b_sh = im["drift_start"] + i_sh_k * n_fk
                b_th = im["drift_start"] + i_th_k * n_fk
                xc[b_sh:b_sh + n_fk] = xc[b_th:b_th + n_fk] if bool(drift_active[i_th_k]) else 0.0
        if knee_solved_legs:
            rr_k = _compute_r_right(ctx, xc)
            for side_k, th_k, sh_k, _, _, k_res in knee_solved_legs:
                us_k, ue_k = im["u_slices"][(th_k, sh_k)]
                u_th_b = rr_k[th_k].T @ (ctx["R_stand"][th_k] @ k_res["u_th_board"])
                u_an_b = rr_k[sh_k].T @ (ctx["R_stand"][sh_k] @ k_res["u_an_board"])
                u_cat = np.concatenate((u_th_b, u_an_b))
                clipped = bool(np.any((u_cat < lb_perm[us_k:ue_k]) | (u_cat > ub_perm[us_k:ue_k])))
                k_res["perm_bound_clipped"] = clipped
                xc[us_k:ue_k] = np.clip(u_cat, lb_perm[us_k:ue_k], ub_perm[us_k:ue_k])
        ctx["_pass1_x_synced"] = xc.copy()

    # Initialize locked lower-body state cleanly at R7's initial phi_hip
    if lb_mount_locked:
        _apply_lb_state_at_phi_hip(x_cur, float(x_cur[im["phi_start"] + int(si_all["HIP"])]))
    hinge_mode = str(ctx.get("p2a_torso_hinge_mode", "pt_sag_plus_whinge"))
    p2a_torso_scales = {
        "*": 0.0,
        "PT_twist": 1.0,
        "PT_sag": 0.0 if hinge_mode == "q_lean" else 1.0,
        "PT_copl": 0.0 if ctx.get("p2a_lock_torso_tilt", True) else 1.0,
        "PT_whinge": 1.0 if hinge_mode == "pt_sag_plus_whinge" else 0.0,
        "PT_qlean": 1.0 if hinge_mode == "q_lean" else 0.0,
        "PRIOR_DY_TORSO_ZERO": 1.0,
        "PRIOR_DY_COH_TORSO": 1.0,
        "PRIOR_DXZ_TORSO": 0.0 if ctx.get("p2a_lock_torso_tilt", True) else 1.0,
    }
    p2a_leg_r6_scales = {
        "*": 0.0,
        "R6_KNEE_L": 1.0,
        "R6_KNEE_R": 1.0,
        "PRIOR_LEG_GRAV_OBSC": 1.0,
        "PRIOR_DY_COH_LEGS": 1.0,
        "PRIOR_DXZ_LEGS": 1.0,
    }
    p2b_scales = {
        "*": 0.0,
        "R1_HEAD": 1.0,
        "R2_LEG_L": 1.0,
        "R2_LEG_R": 1.0,
        "R3_FLOOR_L": 1.0,
        "R3_FLOOR_R": 1.0,
        "SVF_HEAD_CHEST": 1.0,
        "PRIOR_BONES": 0.0,
        "PRIOR_GAUGE_BONES": 1.0,
    }

    def _run_pass1(cycle_idx: int, x_in: np.ndarray) -> tuple[np.ndarray, int, float]:
        nonlocal drift_active, drift_report, pin_phi_ch
        ctx["block_mode"] = "all"
        ctx["block_scales"] = p1_scales
        ctx["w_S_bal"] = ctx["w_S_unif"]
        ctx["sqrt_wS"] = ctx["sqrt_wS_unif"]
        ctx["w_L_bal"] = ctx["w_L_bal_orig"]
        ctx["sqrt_wL"] = ctx["sqrt_wL_orig"]
        ctx["r1_head_coupled"] = False
        xc = x_in.copy()
        nf = 0
        if cycle_idx == 0:
            if n_fk > 0:
                xc[im["drift_start"]:im["drift_end"]] = 0.0
            hc_thresh = float(ctx.get("p1_min_hc_yaw_info", _DEFAULT_P1_MIN_HC_YAW_INFO))
            hc_info = _compute_hc_yaw_info(ctx, xc)
            ctx["p1_hc_yaw_info"] = hc_info
            pin_phi_ch = bool(("HEAD", "CHEST") not in ctx["svf_edges"] or hc_info < hc_thresh)
            _apply_v32_pins(ctx, lb_perm, ub_perm, xc, "p1_heading", drift_active=np.zeros(k_imu, dtype=bool), pin_phi_ch=pin_phi_ch)
            _pin_knee_p1(xc)
            xc, nfa = _solve_ctx_two_stage(ctx, xc, max_nfev)
            nf += nfa
            if lb_mount_locked:
                _optimize_shared_phi_hip(xc)
                _apply_v32_pins(ctx, lb_perm, ub_perm, xc, "p1_heading", drift_active=np.zeros(k_imu, dtype=bool), pin_phi_ch=pin_phi_ch)
                _pin_knee_p1(xc)
                xc, nfa2 = _solve_ctx_two_stage(ctx, xc, max(20, max_nfev // 2))
                nf += nfa2
            hc_info_post = _compute_hc_yaw_info(ctx, xc)
            ctx["p1_hc_yaw_info"] = hc_info_post
            pin_phi_ch = bool(pin_phi_ch or ("HEAD", "CHEST") not in ctx["svf_edges"] or hc_info_post < hc_thresh)
            ctx["hc_yaw_obs"] = not pin_phi_ch
            drift_active, drift_report = _compute_svf_drift_gate(
                ctx, xc, lb_perm, ub_perm,
                h_ratio_thresh=drift_gate_h_ratio,
                dc_thresh=drift_gate_dc,
                use_df_chi2=drift_gate_use_df_chi2,
                chi2_alpha=drift_gate_alpha,
            )
            if lb_mount_locked:
                for sl_lb in lb_yaw_slots:
                    i_lb = int(si_all[sl_lb])
                    drift_active[i_lb] = False
                    if n_fk > 0:
                        b_lb = im["drift_start"] + i_lb * n_fk
                        xc[b_lb:b_lb + n_fk] = 0.0
                    if sl_lb in drift_report:
                        drift_report[sl_lb]["active"] = False
            for _, _, sh_k, _, i_sh_k, _ in knee_solved_legs:
                drift_active[i_sh_k] = False
                if n_fk > 0:
                    b_sh = im["drift_start"] + i_sh_k * n_fk
                    xc[b_sh:b_sh + n_fk] = 0.0
                if sh_k in drift_report:
                    drift_report[sh_k]["active"] = False
            if pin_phi_ch and "CHEST" in ctx["slot_idx"]:
                i_ch = int(ctx["slot_idx"]["CHEST"])
                drift_active[i_ch] = False
                if n_fk > 0:
                    b_ch = im["drift_start"] + i_ch * n_fk
                    xc[b_ch:b_ch + n_fk] = 0.0
                if "CHEST" in drift_report:
                    drift_report["CHEST"]["active"] = False
                    drift_report["CHEST"]["pinned_by_hc_yaw_obs"] = True
            p_joint_dr = float(next(iter(drift_report.values())).get("p_joint", 1.0)) if drift_report else 1.0
            relax_dpm_ok = bool(
                ctx.get("eff_drift_mode") == "spline_t0"
                and n_fk > 1
                and np.any(drift_active)
                and ((not drift_prior_relax_on_strong) or (p_joint_dr < _DEFAULT_DRIFT_PRIOR_RELAX_ALPHA))
            )
            if np.any(drift_active):
                _apply_v32_pins(ctx, lb_perm, ub_perm, xc, "p1_heading", drift_active=drift_active, pin_phi_ch=pin_phi_ch)
                _pin_knee_p1(xc)
                saved_dpm = float(ctx["r8_drift_rate_prior_dpm"])
                if relax_dpm_ok:
                    ctx["r8_drift_rate_prior_dpm"] = 4.5
                try:
                    xc, nfd = _solve_ctx_two_stage(ctx, xc, max_nfev)
                finally:
                    ctx["r8_drift_rate_prior_dpm"] = saved_dpm
                nf += nfd
        else:
            _apply_v32_pins(ctx, lb_perm, ub_perm, xc, "p1_heading", drift_active=drift_active, pin_phi_ch=pin_phi_ch)
            _pin_knee_p1(xc)
            xc = np.clip(xc, ctx["lb"], ctx["ub"])
            _update_frozen_weights(ctx, xc)
            it_b = max(10, int(max_nfev) // 2)
            saved_dpm = float(ctx["r8_drift_rate_prior_dpm"])
            p_joint_dr = float(next(iter(drift_report.values())).get("p_joint", 1.0)) if drift_report else 1.0
            relax_dpm_ok = bool(
                ctx.get("eff_drift_mode") == "spline_t0"
                and n_fk > 1
                and np.any(drift_active)
                and ((not drift_prior_relax_on_strong) or (p_joint_dr < _DEFAULT_DRIFT_PRIOR_RELAX_ALPHA))
            )
            if relax_dpm_ok:
                ctx["r8_drift_rate_prior_dpm"] = 4.5
            try:
                xc, nfb = _run_boxed_lm(
                    ctx,
                    xc,
                    loss="cauchy",
                    f_scale=2.5,
                    max_iter=it_b,
                    ftol=1e-9,
                    xtol=1e-8,
                    gtol=float(ctx.get("gtol", _DEFAULT_GTOL)),
                )
            finally:
                ctx["r8_drift_rate_prior_dpm"] = saved_dpm
            nf += int(nfb)
        _sync_knee_p1(xc)
        return xc, nf, float(ctx.get("_last_g_inf", 0.0))

    def _run_pass2a(x_in: np.ndarray) -> tuple[np.ndarray, int, float, float, dict[str, Any]]:
        xc = x_in.copy()
        u_rt_locked = _capture_u_rt(ctx, xc)
        nf = 0
        # 1) Torso sub-step
        ctx["block_mode"] = "all"
        ctx["block_scales"] = p2a_torso_scales
        ctx["w_S_bal"] = ctx["w_S_bal_orig"]
        ctx["sqrt_wS"] = ctx["sqrt_wS_orig"]
        w_l, sq_l = _make_capped_lower_weights(ctx, b2_w_cap)
        ctx["w_L_bal"] = w_l
        ctx["sqrt_wL"] = sq_l
        ctx["r1_head_coupled"] = False
        _apply_v32_pins(ctx, lb_perm, ub_perm, xc, "p2a_torso")
        xc, nft = _solve_ctx_two_stage(ctx, xc, max_nfev)
        nf += nft
        g_inf_t = float(ctx.get("_last_g_inf", 0.0))
        max_u_err = _restore_u_rt(ctx, xc, u_rt_locked, lb_perm, ub_perm)

        # 2) Legs sub-step: ALWAYS run p8 (Untwist + Refit in leg_evidence.py) intact for M_th & M_an!
        #    When lower-body solver is active, refresh Stage 3 (M_hip ONLY) using p8's M_th[0,:]
        #    and re-express locked board-frame offsets through M_hip and p8's M_th/M_an.
        nonlocal lb_res, lb_obs, lb_lp, lb_mount_locked, lb_hips_width_locked, lb_upper_leg_locked, lb_lower_leg_locked
        nonlocal lb_locked_slots, lb_yaw_slots, lb_locked_edges, lb_locks, hw_meta
        leg_diag: dict[str, Any] = {}
        leg_mode = str(ctx.get("p2a_leg_mode", "p8_3d"))
        if leg_mode == "p8_3d":
            from leg_mount_p8_adapter import clip_refit_alpha, solve_leg_mounts_p8

            rr_t = _compute_r_right(ctx, xc)
            psi0 = float(xc[im["psi0"]])
            si = ctx["slot_idx"]
            pre_rr = {s: rr_t[s] for s in ("HIP", "CHEST") if s in rr_t}
            # Pre-rotate legs by Ry(psi0 - phi_s) so all legs enter P8 upright facing psi0
            # (prevents 180-deg antipodal flips e.g. user1_134508 L_SH and keeps obs_dyn=0 legs at dy=0).
            for s in ("L_TH", "R_TH", "L_SH", "R_SH"):
                if s in si:
                    pre_rr[s] = _rot_y_mat(psi0 - float(xc[im["phi_start"] + int(si[s])]))
            p8_res = solve_leg_mounts_p8(ctx, xc, torso_r_right=pre_rr)
            leg_diag = p8_res.get("diag", {})
            for sl, vals in p8_res.get("slots", {}).items():
                if sl not in si:
                    continue
                i_s = int(si[sl])
                dx_raw = float(vals["dx_rad"])
                dz_raw = float(vals["dz_rad"])
                dx_c = float(np.clip(dx_raw, lb_perm[im["dxz_start"] + 2 * i_s], ub_perm[im["dxz_start"] + 2 * i_s]))
                dz_c = float(np.clip(dz_raw, lb_perm[im["dxz_start"] + 2 * i_s + 1], ub_perm[im["dxz_start"] + 2 * i_s + 1]))
                # With leg pre-rotation Ry(psi0 - phi_s), total yaw is (psi0 - phi_s) + alpha_pre -> dy = alpha_pre.
                if dx_c != dx_raw or dz_c != dz_raw:
                    alpha_use = clip_refit_alpha(vals["M"], dx_c, dz_c)
                else:
                    alpha_use = float(vals["alpha_rad"])
                dy_new = float(_wrap_rad(alpha_use))
                xc[im["dxz_start"] + 2 * i_s] = dx_c
                xc[im["dxz_start"] + 2 * i_s + 1] = dz_c
                xc[im["dy_start"] + i_s] = float(np.clip(dy_new, lb_perm[im["dy_start"] + i_s], ub_perm[im["dy_start"] + i_s]))
            g_inf_out = g_inf_t

            # Refresh lower-body Stage 3 (M_hip ONLY) & locked board-frame offsets using p8's exact M_th/M_an.
            if pipe_ref is not None and knee_standalone and all(s in si for s in ("L_TH", "R_TH", "L_SH", "R_SH")):
                rr_p8 = _compute_r_right(ctx, xc)
                p8_M_by_slot = {
                    sl: (ctx["R_stand"][sl].T @ rr_p8[sl]).T
                    for sl in ("L_TH", "R_TH", "L_SH", "R_SH")
                    if sl in rr_p8
                }
                if len(p8_M_by_slot) == 4:
                    lb_res = run_lower_body_stages_1_to_5(
                        pipe_ref,
                        knee_standalone,
                        segment_mask=seg_mask_ref,
                        p8_M_by_slot=p8_M_by_slot,
                    )
                    ctx["lower_body_result"] = lb_res
                    lb_obs = dict(lb_res.get("obs", {}))
                    lb_lp = dict(lb_res.get("locked_params", {}))
                    lb_mount_locked = bool(
                        lb_res.get("available")
                        and lb_obs.get("lower_body_mount_locked", False)
                        and all(s in si_all for s in lb_slots_req)
                        and all(e in im["u_slices"] for e in lb_edges_req)
                    )
                    lb_hips_width_locked = bool(
                        lb_res.get("available")
                        and lb_obs.get("hips_width_locked", False)
                        and (not ctx["lock_cal_bones"])
                        and lb_lp.get("hips_width_m") is not None
                    )
                    lb_upper_leg_locked = bool(
                        lb_res.get("available")
                        and lb_obs.get("upper_leg_locked", False)
                        and (not ctx["lock_cal_bones"])
                        and lb_lp.get("upper_leg_m") is not None
                    )
                    lb_lower_leg_locked = bool(
                        lb_res.get("available")
                        and lb_obs.get("lower_leg_locked", False)
                        and (not ctx["lock_cal_bones"])
                        and lb_lp.get("lower_leg_rot_m") is not None
                    )
                    lb_yaw_slots = lb_slots_req if lb_mount_locked else ()
                    lb_locked_slots = ("HIP",) if lb_mount_locked else ()
                    lb_locked_edges = lb_edges_req if lb_mount_locked else ()
                    ctx["_lb_locked_slots"] = lb_locked_slots
                    ctx["_lb_locked_edges"] = lb_locked_edges
                    lb_locks = {
                        "available": bool(lb_res.get("available")),
                        "obs": lb_obs,
                        "obs_reasons": dict(lb_res.get("obs_reasons", {})),
                        "mount_locked": lb_mount_locked,
                        "hips_width_locked": lb_hips_width_locked,
                        "upper_leg_locked": lb_upper_leg_locked,
                        "lower_leg_locked": lb_lower_leg_locked,
                        "locked_slots": list(lb_locked_slots),
                        "locked_yaw_slots": list(lb_yaw_slots),
                        "locked_edges": [list(e) for e in lb_locked_edges],
                        "p8_owns_leg_mounts": True,
                        "hips_width_m": float(lb_lp["hips_width_m"]) if lb_hips_width_locked else None,
                        "upper_leg_m": float(lb_lp["upper_leg_m"]) if lb_upper_leg_locked else None,
                        "lower_leg_rot_m": float(lb_lp["lower_leg_rot_m"]) if lb_lower_leg_locked else None,
                        "u_mid_pelv_m": lb_lp["u_mid_pelv_m"].copy() if (lb_mount_locked and "u_mid_pelv_m" in lb_lp) else None,
                        "u_mid_board_m": lb_lp["u_mid_board_m"].copy() if (lb_mount_locked and "u_mid_board_m" in lb_lp) else None,
                    }
                    ctx["lower_body_locks"] = lb_locks
                    if not ctx["lock_cal_bones"]:
                        bs_lb2 = im["bones_start"]
                        if lb_hips_width_locked:
                            w_v = float(lb_lp["hips_width_m"])
                            lb_perm[bs_lb2 + 5] = ub_perm[bs_lb2 + 5] = xc[bs_lb2 + 5] = w_v
                            hw_meta = {
                                "hips_width_source": "lower_body_solver_stage4",
                                "hips_width_svf_m": w_v,
                                "hips_width_n_rows": {
                                    "L": int(lb_res.get("stage4", {}).get("primary", {}).get("n", 0)),
                                    "R": int(lb_res.get("stage4", {}).get("primary", {}).get("n", 0)),
                                },
                                "hips_width_sigma_m": None,
                                "hips_width_sigma_formal_m": None,
                                "hips_width_fallback_reason": None,
                                "hips_width_used_m": w_v,
                            }
                        if lb_upper_leg_locked:
                            ul_v = float(lb_lp["upper_leg_m"])
                            lb_perm[bs_lb2 + 6] = ub_perm[bs_lb2 + 6] = xc[bs_lb2 + 6] = ul_v
                        if lb_lower_leg_locked:
                            ll_v = float(lb_lp["lower_leg_rot_m"])
                            lb_perm[bs_lb2 + 7] = ub_perm[bs_lb2 + 7] = xc[bs_lb2 + 7] = ll_v
                    if lb_mount_locked:
                        # Update ONLY HIP's M_hip; keep p8's exact dy/dx/dz for L_TH/R_TH/L_SH/R_SH!
                        phi_hip_cur = float(xc[im["phi_start"] + int(si_all["HIP"])])
                        _apply_lb_state_at_phi_hip(xc, phi_hip_cur)
                        # Refresh u_rt_locked for the 4 lower-body edges so _restore_u_rt keeps them exact.
                        rr_after = _compute_r_right(ctx, xc)
                        for p_e, c_e in lb_locked_edges:
                            us_e, ue_e = im["u_slices"][(p_e, c_e)]
                            u_rt_locked[(p_e, c_e)] = (
                                rr_after[p_e] @ xc[us_e:us_e + 3],
                                rr_after[c_e] @ xc[us_e + 3:ue_e],
                            )
                        leg_diag["lb_refreshed_with_p8"] = True
        else:
            ctx["block_scales"] = p2a_leg_r6_scales
            _apply_v32_pins(ctx, lb_perm, ub_perm, xc, "p2a_legs_r6")
            xc, nfl = _solve_ctx_two_stage(ctx, xc, max_nfev)
            nf += nfl
            g_inf_out = max(g_inf_t, float(ctx.get("_last_g_inf", 0.0)))
        max_u_err = max(max_u_err, _restore_u_rt(ctx, xc, u_rt_locked, lb_perm, ub_perm))
        return xc, nf, g_inf_out, max_u_err, leg_diag

    def _run_pass2b(cycle_idx: int, x_in: np.ndarray) -> tuple[np.ndarray, int, float]:
        nonlocal hw_meta
        xc = x_in.copy()
        if not ctx["lock_cal_bones"]:
            bs_i = im["bones_start"]
            if lb_hips_width_locked:
                w_hp_use = float(lb_lp["hips_width_m"])
                lb_perm[bs_i + 5] = ub_perm[bs_i + 5] = xc[bs_i + 5] = w_hp_use
            else:
                w_hp_use, hw_meta = _estimate_hips_width_strap_score(ctx, xc, x0_whp_fallback)
                lb_perm[bs_i + 5] = w_hp_use
                ub_perm[bs_i + 5] = w_hp_use
                xc[bs_i + 5] = w_hp_use
            if lb_upper_leg_locked:
                ul_use = float(lb_lp["upper_leg_m"])
                lb_perm[bs_i + 6] = ub_perm[bs_i + 6] = xc[bs_i + 6] = ul_use
            if lb_lower_leg_locked:
                ll_use = float(lb_lp["lower_leg_rot_m"])
                lb_perm[bs_i + 7] = ub_perm[bs_i + 7] = xc[bs_i + 7] = ll_use
        ctx["block_mode"] = "all"
        ctx["block_scales"] = p2b_scales
        ctx["w_S_bal"] = ctx["w_S_unif"]
        ctx["sqrt_wS"] = ctx["sqrt_wS_unif"]
        ctx["w_L_bal"] = ctx["w_L_bal_orig"]
        ctx["sqrt_wL"] = ctx["sqrt_wL_orig"]
        ctx["r1_head_coupled"] = bool(ctx.get("p2b_r1_head_coupled", False))
        ctx["eff_ch_rot_scale"] = False
        nf = 0
        try:
            # Solve Pass 2B ONCE per cycle with y_floor completely free (never pin y_floor=0).
            _apply_v32_pins(ctx, lb_perm, ub_perm, xc, "p2b_bones", pin_y_floor_zero=False)
            xc, nfb = _solve_ctx_two_stage(ctx, xc, max_nfev)
            nf += nfb
        finally:
            ctx["r1_head_coupled"] = orig_r1_coupled
            ctx["eff_ch_rot_scale"] = orig_eff_ch_rot
        return xc, nf, float(ctx.get("_last_g_inf", 0.0))

    def _delta_stats(x_old: np.ndarray, x_new: np.ndarray, u_old: dict, u_new: dict) -> dict[str, float]:
        d_phi = float(np.max(np.abs(_wrap_rad(
            x_new[im["phi_start"]:im["phi_start"] + k_imu] - x_old[im["phi_start"]:im["phi_start"] + k_imu]
        ))) * _RAD2DEG) if k_imu > 0 else 0.0
        d_u_mm = _max_u_rt_diff_mm(u_old, u_new)
        d_psi0 = float(abs(_wrap_rad(x_new[im["psi0"]] - x_old[im["psi0"]])) * _RAD2DEG)
        d_dy = float(np.max(np.abs(_wrap_rad(
            x_new[im["dy_start"]:im["dy_start"] + k_imu] - x_old[im["dy_start"]:im["dy_start"] + k_imu]
        ))) * _RAD2DEG) if k_imu > 0 else 0.0
        d_dxz = float(np.max(np.abs(
            x_new[im["dxz_start"]:im["dxz_start"] + 2 * k_imu] - x_old[im["dxz_start"]:im["dxz_start"] + 2 * k_imu]
        )) * _RAD2DEG) if k_imu > 0 else 0.0
        if (not ctx["lock_cal_bones"]) and im["n_bones"] > 0:
            bs = im["bones_start"]
            d_bone = float(np.max(np.abs(x_new[bs:bs + im["n_bones"]] - x_old[bs:bs + im["n_bones"]])) * 1000.0)
        else:
            d_bone = 0.0
        return {
            "max_d_phi_deg": d_phi,
            "max_d_u_mm": d_u_mm,
            "max_d_psi0_deg": d_psi0,
            "max_d_dy_deg": d_dy,
            "max_d_dxz_deg": d_dxz,
            "max_d_bone_mm": d_bone,
        }

    cap_passes = min(3, max(1, int(max_passes)))
    try:
        for cycle_idx in range(cap_passes):
            t_pass = time.perf_counter()
            x_prev = x_cur.copy()
            u_prev = _capture_u_rt(ctx, x_prev)

            x_p1, nf1, g1 = _run_pass1(cycle_idx, x_cur)
            total_nfev += nf1
            u_p1 = _capture_u_rt(ctx, x_p1)
            ds1 = _delta_stats(x_prev, x_p1, u_prev, u_p1)

            if cycle_idx >= 1 and (ds1["max_d_phi_deg"] <= _DEFAULT_V32_PHI_TOL_DEG and ds1["max_d_u_mm"] <= _DEFAULT_V32_U_TOL_MM):
                x_cur = x_p1
                conv_log.append({
                    "pass": int(cycle_idx + 1),
                    "stage": "p1_verify_converged",
                    "psi0_R_deg": float(-_wrap_rad(x_cur[im["psi0"]]) * _RAD2DEG),
                    **ds1,
                    "max_u_rt_err_m": 0.0,
                    "g_inf_active": g1,
                    "hc_yaw_info": float(ctx.get("p1_hc_yaw_info", 0.0)),
                    "wall_s": float(time.perf_counter() - t_pass),
                    "drift_gated_active": [s for i, s in enumerate(ctx["active_imus"]) if bool(drift_active[i])],
                })
                break

            x_p2a, nf2a, g2a, max_u_err, leg_diag = _run_pass2a(x_p1)
            total_nfev += nf2a

            x_p2b, nf2b, g2b = _run_pass2b(cycle_idx, x_p2a)
            total_nfev += nf2b

            x_cur = x_p2b
            u_cur = _capture_u_rt(ctx, x_cur)
            ds = _delta_stats(x_prev, x_cur, u_prev, u_cur)
            conv_log.append({
                "pass": int(cycle_idx + 1),
                "stage": "p1_p2a_p2b",
                "psi0_R_deg": float(-_wrap_rad(x_cur[im["psi0"]]) * _RAD2DEG),
                **ds,
                "max_u_rt_err_m": float(max_u_err),
                "g_inf_active": float(max(g1, g2a, g2b)),
                "hc_yaw_info": float(ctx.get("p1_hc_yaw_info", 0.0)),
                "pin_phi_ch": bool(pin_phi_ch),
                "wall_s": float(time.perf_counter() - t_pass),
                "drift_gated_active": [s for i, s in enumerate(ctx["active_imus"]) if bool(drift_active[i])],
                "p8_diag": leg_diag if leg_diag else None,
            })

            # AM is strictly acyclic (1 cycle = dynamics -> mounts -> bones diag).
            if ctx["lock_cal_bones"]:
                break
            if cycle_idx >= 1 and ds["max_d_bone_mm"] <= _DEFAULT_V32_L_TOL_MM:
                break

        # Read-only post-convergence floor check: body proportions are solved ONCE with
        # y_floor completely free. Guardian y = 0 is strictly a diagnostic reference.
        raw_y_floor_m = float(x_cur[ifl])
        st_f = _extract_state_dict(ctx, x_cur)
        free_eye_height_m = float(st_f["eye_height_m"])
        floor_enforced_zero = False
        if ctx["mode"] == "fts" and (not ctx["lock_cal_bones"]):
            _apply_v32_pins(ctx, lb_perm, ub_perm, x_cur, "p2b_bones", pin_y_floor_zero=False)
            ctx["floor_probe"] = {
                "x_free": x_cur.copy(),
                "lb_free": ctx["lb"].copy(),
                "ub_free": ctx["ub"].copy(),
                "block_scales": dict(p2b_scales),
                "r1_head_coupled": bool(ctx.get("p2b_r1_head_coupled", False)),
                "max_nfev": int(min(max_nfev, 100)),
                "floor_warn_thresh_m": float(floor_warn_thresh_m),
                "raw_y_floor_m": float(raw_y_floor_m),
                "use_w_S_unif": True,
            }
            if abs(raw_y_floor_m) >= float(floor_warn_thresh_m):
                floor_status = "FLOOR_HEIGHT_SUSPECT"
                floor_height_warning = True
                suggested_floor_offset_m = raw_y_floor_m
                floor_warning_message = (
                    f"Headset floor height appears off by {raw_y_floor_m * 100.0:+.1f} cm; "
                    "body proportions were solved free of the headset floor origin. "
                    "Re-run headset floor calibration before trusting standing height."
                )
            else:
                floor_status = "FLOOR_OK"
                floor_height_warning = False
                suggested_floor_offset_m = 0.0
                floor_warning_message = ""
        else:
            floor_status = "FREE_FLOOR_AM" if ctx["mode"] == "auto_mount" else "FREE_FLOOR_DISABLED"
            floor_height_warning = False
            suggested_floor_offset_m = 0.0
            floor_warning_message = ""
    finally:
        ctx["lb"] = lb_perm.copy()
        ctx["ub"] = ub_perm.copy()
        ctx["block_scales"] = None
        ctx["r1_head_coupled"] = orig_r1_coupled
        ctx["eff_ch_rot_scale"] = orig_eff_ch_rot
        _set_block_context(ctx, "all")

    floor_info = {
        "raw_y_floor_m": raw_y_floor_m,
        "free_eye_height_m": free_eye_height_m,
        "floor_enforced_zero": False,
        "floor_status": floor_status,
        "floor_height_warning": floor_height_warning,
        "suggested_floor_offset_m": suggested_floor_offset_m,
        "floor_warning_message": floor_warning_message,
        "hips_width_meta": hw_meta,
    }
    return x_cur, total_nfev, conv_log, drift_report, floor_info


def run_r8_body_legs_solve(
    pipe: dict[str, Any],
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    knee_hinge_mode: str = "olsson_sym",
    use_chest_sag_guard: bool = True,
    use_bilateral_dy_coh: bool = True,
    use_coupled_foot_shift: bool = True,
    allow_coronal_bow: bool = False,
    r1_head_coupled: bool = False,
    r1_curved_bones: bool = False,
    vp_b4_with_dxdz: bool = True,
    fix_r3_partial_ds: bool = True,
    iso_cauchy_svf: bool = True,
    r8_drift_model: str = "linear_short",
    r8_drift_short_max_s: float = _DEFAULT_R8_DRIFT_SHORT_MAX_S,
    r8_drift_rate_prior_dpm: float = _DEFAULT_R8_DRIFT_RATE_PRIOR_DPM,
    r5_hc_sigma_mps2: float = _DEFAULT_R5_HC_SIGMA_MPS2,
    r5_int_sigma_mps2: float = _DEFAULT_R5_INT_SIGMA_MPS2,
    r2_global_yaw_mode: str = "coupled",
    r6_mode: str = "default",
    optical_tau_s: float = 0.0,
    head_optical_lead_mode: str = "head_r8",
    enforce_floor_zero: bool = True,
    floor_warn_thresh_m: float = 0.075,
    fix_fts_foot_shift_m: float | None = 0.0,
    decoupled_r8: bool = True,
    schedule_mode: str = "decoupled_v32",
    use_ch_rot_scale: bool = True,
    p1_iso_u_ridge_m: float | None = _DEFAULT_P1_ISO_U_RIDGE_M,
    p2a_lock_torso_tilt: bool = True,
    p2a_torso_hinge_mode: str = "pt_sag_plus_whinge",
    p2a_leg_mode: str = "p8_3d",
    p2b_r1_head_coupled: bool = False,
    gtol: float = _DEFAULT_GTOL,
    p1_min_hc_yaw_info: float = _DEFAULT_P1_MIN_HC_YAW_INFO,
    b2_w_cap: float | None = _DEFAULT_B2_W_CAP,
    decoupled_max_passes: int = _DEFAULT_DECOUPLED_MAX_PASSES,
    drift_gate_h_ratio: float = _DEFAULT_DRIFT_GATE_H_RATIO,
    drift_gate_dc: float = _DEFAULT_DRIFT_GATE_DC,
    drift_gate_use_df_chi2: bool = True,
    drift_gate_alpha: float = _DEFAULT_DRIFT_GATE_ALPHA,
    drift_prior_relax_on_strong: bool = True,
    segment_mask: dict[str, np.ndarray] | None = None,
    init_state: dict[str, Any] | None = None,
    max_nfev: int = 80,
) -> dict[str, Any]:
    """Run Stage R8 Body and Legs joint manifold-like NLLS solve with VarPro.

    schedule_mode:
    - "decoupled_v32" (default when decoupled_r8=True): Pass 1 (pure SVF dynamics,
      psi0 pinned, isotropic u_rt ridge, ch_rot_scale) -> Pass 2A (torso zero-sum dy
      & gravity-locked tilt + P8 Ry-invariant 3D legs, u_rt bit-exact invariant) ->
      Pass 2B (free-floor proportions with zero bone priors, fixed h_ak/l_hp/d_sp,
      and strap_4_2hz SCoRE hipsWidth) -> [Pass 3].
    - "as_is_v31" (decoupled_r8=True): earlier 3-block decoupled solver.
    - "legacy_coupled" (or decoupled_r8=False): original coupled two-stage solver.

    enforce_floor_zero is retained strictly for API compatibility. Guardian y = 0
    is now strictly a read-only offset check: FTS proportions are solved once with
    y_floor free and are never pinned or re-solved onto Guardian y = 0.
    """
    if knee_hinge_mode not in ("olsson_sym", "v2_r6", "off"):
        raise ValueError(f"Unknown knee_hinge_mode: {knee_hinge_mode}")
    if schedule_mode not in _VALID_SCHEDULE_MODES:
        raise ValueError(f"Unknown schedule_mode: {schedule_mode!r}")
    if p2a_torso_hinge_mode not in _VALID_TORSO_HINGE_MODES:
        raise ValueError(f"Unknown p2a_torso_hinge_mode: {p2a_torso_hinge_mode!r}")
    if p2a_leg_mode not in _VALID_P2A_LEG_MODES:
        raise ValueError(f"Unknown p2a_leg_mode: {p2a_leg_mode!r}")
    eff_sched = "legacy_coupled" if (not decoupled_r8) else str(schedule_mode)
    t0 = time.perf_counter()

    ctx = _build_problem_context(
        pipe,
        calibrated_bones_m=calibrated_bones_m,
        knee_hinge_mode=knee_hinge_mode,
        use_chest_sag_guard=use_chest_sag_guard,
        use_bilateral_dy_coh=use_bilateral_dy_coh,
        use_coupled_foot_shift=use_coupled_foot_shift,
        allow_coronal_bow=allow_coronal_bow,
        r1_head_coupled=r1_head_coupled,
        r1_curved_bones=r1_curved_bones,
        vp_b4_with_dxdz=vp_b4_with_dxdz,
        fix_r3_partial_ds=fix_r3_partial_ds,
        iso_cauchy_svf=iso_cauchy_svf,
        r8_drift_model=r8_drift_model,
        r8_drift_short_max_s=r8_drift_short_max_s,
        r8_drift_rate_prior_dpm=r8_drift_rate_prior_dpm,
        r5_hc_sigma_mps2=r5_hc_sigma_mps2,
        r5_int_sigma_mps2=r5_int_sigma_mps2,
        r2_global_yaw_mode=r2_global_yaw_mode,
        r6_mode=r6_mode,
        optical_tau_s=optical_tau_s,
        head_optical_lead_mode=head_optical_lead_mode,
        schedule_mode=eff_sched,
        use_ch_rot_scale=use_ch_rot_scale,
        p1_iso_u_ridge_m=p1_iso_u_ridge_m,
        p2a_lock_torso_tilt=p2a_lock_torso_tilt,
        p2a_torso_hinge_mode=p2a_torso_hinge_mode,
        p2a_leg_mode=p2a_leg_mode,
        p2b_r1_head_coupled=p2b_r1_head_coupled,
        gtol=gtol,
        p1_min_hc_yaw_info=p1_min_hc_yaw_info,
        segment_mask=segment_mask,
        init_state=init_state,
    )

    ifl = ctx["idx_map"]["y_floor"]
    pin_init_fl0 = False  # Guardian y = 0 is strictly a read-only offset check; never pin y_floor = 0
    _apply_r8_pins(ctx, fix_fts_foot_shift_m=fix_fts_foot_shift_m, pin_init_fl0=False)
    lb_expected = ctx["lb"].copy()
    ub_expected = ctx["ub"].copy()

    floor_enforced_zero = False
    floor_height_warning = False
    suggested_floor_offset_m = 0.0
    floor_warning_message = ""
    hips_width_meta: dict[str, Any] = {
        "hips_width_source": "locked_cal_bones" if ctx["lock_cal_bones"] else "x0_fallback",
        "hips_width_svf_m": None,
        "hips_width_n_rows": {"L": 0, "R": 0},
        "hips_width_sigma_m": None,
        "hips_width_sigma_formal_m": None,
        "hips_width_fallback_reason": None,
        "hips_width_used_m": float(ctx["init_bones"]["hipsWidth"]) if ctx["lock_cal_bones"] else float(ctx["x0"][ctx["idx_map"]["bones_start"] + 5]),
    }

    if eff_sched == "decoupled_v32":
        ctx["_pipe_ref"] = pipe
        ctx["_segment_mask_ref"] = segment_mask
        try:
            x_opt, total_nfev, conv_log, drift_report, fl_info = _solve_ctx_decoupled_v32(
                ctx,
                ctx["x0"],
                max_nfev,
                enforce_floor_zero=enforce_floor_zero,
                floor_warn_thresh_m=floor_warn_thresh_m,
                pin_init_fl0=False,
                init_state=init_state,
                b2_w_cap=b2_w_cap,
                max_passes=decoupled_max_passes,
                drift_gate_h_ratio=drift_gate_h_ratio,
                drift_gate_dc=drift_gate_dc,
                drift_gate_use_df_chi2=drift_gate_use_df_chi2,
                drift_gate_alpha=drift_gate_alpha,
                drift_prior_relax_on_strong=drift_prior_relax_on_strong,
            )
        finally:
            ctx.pop("_pipe_ref", None)
            ctx.pop("_segment_mask_ref", None)
        raw_y_floor_m = float(fl_info["raw_y_floor_m"])
        free_eye_height_m = float(fl_info["free_eye_height_m"])
        floor_enforced_zero = False
        floor_status = str(fl_info["floor_status"])
        floor_height_warning = bool(fl_info["floor_height_warning"])
        suggested_floor_offset_m = float(fl_info["suggested_floor_offset_m"])
        floor_warning_message = str(fl_info["floor_warning_message"])
        hips_width_meta = dict(fl_info["hips_width_meta"])
        # Sync expanded bounds from pure-physics locked lower-body mountings/offsets/bones
        lb_expected = ctx["lb"].copy()
        ub_expected = ctx["ub"].copy()
        if not ctx["lock_cal_bones"]:
            whp_col = int(ctx["idx_map"]["bones_start"]) + 5
            w_used = float(hips_width_meta["hips_width_used_m"])
            lb_expected[whp_col] = w_used
            ub_expected[whp_col] = w_used
            ctx["x0"][whp_col] = w_used
    else:
        def _run_solver(x_start: np.ndarray) -> tuple[np.ndarray, int, list[dict[str, Any]], dict[str, dict[str, Any]]]:
            if eff_sched == "as_is_v31":
                return _solve_ctx_decoupled(
                    ctx,
                    x_start,
                    max_nfev,
                    b2_w_cap=b2_w_cap,
                    max_passes=decoupled_max_passes,
                    drift_gate_h_ratio=drift_gate_h_ratio,
                    drift_gate_dc=drift_gate_dc,
                )
            x_s, nf_s = _solve_ctx_two_stage(ctx, x_start, max_nfev)
            return x_s, nf_s, [], {}

        # Single free-floor solve (Y-translation invariant); never pin y_floor = 0
        x_free, total_nfev, conv_log, drift_report = _run_solver(ctx["x0"])
        raw_y_floor_m = float(x_free[ifl])
        state_free = _extract_state_dict(ctx, x_free)
        free_eye_height_m = float(state_free["eye_height_m"])
        x_opt = x_free
        floor_enforced_zero = False
        if ctx["mode"] == "fts":
            if abs(raw_y_floor_m) >= float(floor_warn_thresh_m):
                floor_status = "FLOOR_HEIGHT_SUSPECT"
                floor_height_warning = True
                suggested_floor_offset_m = raw_y_floor_m
                floor_warning_message = (
                    f"Headset floor height appears off by {raw_y_floor_m * 100.0:+.1f} cm; "
                    "body proportions were solved free of the headset floor origin. "
                    "Re-run headset floor calibration before trusting standing height."
                )
            else:
                floor_status = "FLOOR_OK"
        else:
            floor_status = "FREE_FLOOR_AM" if ctx["mode"] == "auto_mount" else "FREE_FLOOR_DISABLED"

    ctx["block_scales"] = None
    _set_block_context(ctx, "all")
    assert ctx.get("block_scales") is None, "block_scales leaked after R8 solve"
    assert ctx.get("block_mode") == "all", "block_mode leaked after R8 solve"
    assert np.allclose(ctx["lb"], lb_expected, atol=1e-12, rtol=0.0), "lb pins leaked after R8 solve"
    assert np.allclose(ctx["ub"], ub_expected, atol=1e-12, rtol=0.0), "ub pins leaked after R8 solve"
    _update_frozen_weights(ctx, x_opt)
    r_opt, det_opt = _eval_residuals_core(ctx, x_opt, return_details=True)
    deep_25p_sole_y_cm = _compute_deep_25p_sole_y_cm(ctx, x_opt)
    wall_s = time.perf_counter() - t0

    state = _extract_state_dict(ctx, x_opt)
    summary = _summarize_residuals(r_opt, det_opt, ctx["n_params"], total_nfev, wall_s)

    return {
        "mode": ctx["mode"],
        "lock_cal_bones": ctx["lock_cal_bones"],
        "y_stand_hmd_m": ctx["y_stand_hmd_m"],
        "raw_y_floor_m": raw_y_floor_m,
        "free_eye_height_m": free_eye_height_m,
        "floor_enforced_zero": floor_enforced_zero,
        "floor_status": floor_status,
        "floor_height_warning": floor_height_warning,
        "suggested_floor_offset_m": suggested_floor_offset_m,
        "floor_warning_message": floor_warning_message,
        "hips_width_source": str(hips_width_meta["hips_width_source"]),
        "hips_width_svf_m": hips_width_meta["hips_width_svf_m"],
        "hips_width_n_rows": dict(hips_width_meta["hips_width_n_rows"]),
        "hips_width_sigma_m": hips_width_meta["hips_width_sigma_m"],
        "hips_width_sigma_formal_m": hips_width_meta["hips_width_sigma_formal_m"],
        "hips_width_fallback_reason": hips_width_meta["hips_width_fallback_reason"],
        "hips_width_meta": dict(hips_width_meta),
        "deep_25p_sole_y_cm": deep_25p_sole_y_cm,
        "decoupled_convergence_log": conv_log,
        "drift_gate_report": drift_report,
        "hc_yaw_obs": bool(ctx.get("hc_yaw_obs", True)),
        "hc_yaw_info": float(ctx.get("p1_hc_yaw_info", 0.0)),
        "r8_head_tau_mode": str(ctx.get("head_optical_lead_mode", "head_svf")),
        "r8_hc_tau_s": float(ctx.get("r8_hc_tau_s", 0.0)),
        "r8_r1_tau_s": float(ctx.get("r8_r1_tau_s", 0.0)),
        "imu_y_bias_mps2": dict(ctx.get("imu_y_bias_mps2", {})),
        "r_stand_meta": dict(ctx.get("r_stand_meta", {})),
        "knee_standalone": dict(ctx.get("knee_standalone", {})),
        "lower_body_solver": dict(ctx.get("lower_body_result", {})),
        "lower_body_locks": dict(ctx.get("lower_body_locks", {})),
        "active_imus": list(ctx["active_imus"]),
        "svf_edges": list(ctx["svf_edges"]),
        "r6_mode_effective": str(ctx["r6_mode_effective"]),
        "r6_walk_s": {"L": float(ctx["r6_walk_s_L"]), "R": float(ctx["r6_walk_s_R"])},
        "r6_walk_pref_min_s": float(_R6_WALK_PREF_MIN_S),
        "options": {
            "knee_hinge_mode": knee_hinge_mode,
            "use_chest_sag_guard": use_chest_sag_guard,
            "use_bilateral_dy_coh": use_bilateral_dy_coh,
            "use_coupled_foot_shift": use_coupled_foot_shift,
            "allow_coronal_bow": allow_coronal_bow,
            "r1_head_coupled": bool(r1_head_coupled),
            "r1_curved_bones": bool(r1_curved_bones),
            "vp_b4_with_dxdz": bool(vp_b4_with_dxdz),
            "fix_r3_partial_ds": bool(fix_r3_partial_ds),
            "iso_cauchy_svf": bool(iso_cauchy_svf),
            "r8_drift_model": str(r8_drift_model),
            "r8_drift_short_max_s": float(r8_drift_short_max_s),
            "r8_drift_rate_prior_dpm": float(r8_drift_rate_prior_dpm),
            "r5_hc_sigma_mps2": float(r5_hc_sigma_mps2),
            "r5_int_sigma_mps2": float(r5_int_sigma_mps2),
            "r2_global_yaw_mode": str(r2_global_yaw_mode),
            "r6_mode": str(r6_mode),
            "optical_tau_s": float(optical_tau_s),
            "enforce_floor_zero": bool(enforce_floor_zero),
            "floor_warn_thresh_m": float(floor_warn_thresh_m),
            "fix_fts_foot_shift_m": float(fix_fts_foot_shift_m) if fix_fts_foot_shift_m is not None else None,
            "decoupled_r8": bool(decoupled_r8),
            "schedule_mode": str(eff_sched),
            "use_ch_rot_scale": bool(use_ch_rot_scale),
            "p1_iso_u_ridge_m": float(p1_iso_u_ridge_m) if p1_iso_u_ridge_m is not None else None,
            "p2a_lock_torso_tilt": bool(p2a_lock_torso_tilt),
            "p2a_torso_hinge_mode": str(p2a_torso_hinge_mode),
            "p2a_leg_mode": str(p2a_leg_mode),
            "p2b_r1_head_coupled": bool(p2b_r1_head_coupled),
            "gtol": float(gtol),
            "p1_min_hc_yaw_info": float(p1_min_hc_yaw_info),
            "b2_w_cap": float(b2_w_cap) if b2_w_cap is not None else None,
            "decoupled_max_passes": int(decoupled_max_passes),
            "drift_gate_h_ratio": float(drift_gate_h_ratio),
            "drift_gate_dc": float(drift_gate_dc),
            "drift_gate_use_df_chi2": bool(drift_gate_use_df_chi2),
            "drift_gate_alpha": float(drift_gate_alpha),
            "drift_prior_relax_on_strong": bool(drift_prior_relax_on_strong),
            "head_optical_lead_mode": str(head_optical_lead_mode),
        },
        **state,
        "episodes_L": det_opt["episodes_L"],
        "episodes_R": det_opt["episodes_R"],
        "residuals": {
            "vector": r_opt,
            "slices": det_opt["slices"],
            "channels": det_opt["channels"],
        },
        "residual_summary": summary,
        "state_vector": x_opt,
        "state_meta": {
            "idx_map": ctx["idx_map"],
            "n_params": ctx["n_params"],
            "lb": ctx["lb"].copy(),
            "ub": ctx["ub"].copy(),
            "active_imus": list(ctx["active_imus"]),
            "svf_edges": list(ctx["svf_edges"]),
            "knot_t": ctx["knot_t"].copy(),
            "fixed_k": ctx["fixed_k"],
            "free_cols": ctx["free_cols"].copy(),
            "n_free_k": ctx["n_free_k"],
            "lock_cal_bones": ctx["lock_cal_bones"],
            "init_bones": dict(ctx["init_bones"]),
            "R_stand": {s: v.copy() for s, v in ctx["R_stand"].items()},
            "has_waist": ctx["has_waist"],
            "has_chest": ctx["has_chest"],
            "has_hip": ctx["has_hip"],
            "has_leg_l": ctx["has_leg_l"],
            "has_leg_r": ctx["has_leg_r"],
            "jac_sparsity": None,
            "ctx": ctx,  # cached context for zero-rebuild R10/R11/R12 calls
        },
    }


def _has_active_segment_mask(segment_mask: dict[str, np.ndarray] | None) -> bool:
    """Return True only when segment_mask actually masks at least one sample."""
    if not segment_mask:
        return False
    for arr in segment_mask.values():
        if arr is not None and not bool(np.all(np.asarray(arr, dtype=bool))):
            return True
    return False


def build_r8_eval_ctx(
    pipe: dict[str, Any],
    state_dict: dict[str, Any],
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    knee_hinge_mode: str = "olsson_sym",
    use_chest_sag_guard: bool = True,
    use_bilateral_dy_coh: bool = True,
    use_coupled_foot_shift: bool = True,
    allow_coronal_bow: bool = False,
    r1_head_coupled: bool = False,
    r1_curved_bones: bool = False,
    vp_b4_with_dxdz: bool = True,
    fix_r3_partial_ds: bool = True,
    iso_cauchy_svf: bool = True,
    r8_drift_model: str = "linear_short",
    r8_drift_short_max_s: float = _DEFAULT_R8_DRIFT_SHORT_MAX_S,
    r8_drift_rate_prior_dpm: float = _DEFAULT_R8_DRIFT_RATE_PRIOR_DPM,
    r5_hc_sigma_mps2: float = _DEFAULT_R5_HC_SIGMA_MPS2,
    r5_int_sigma_mps2: float = _DEFAULT_R5_INT_SIGMA_MPS2,
    r2_global_yaw_mode: str = "coupled",
    r6_mode: str = "default",
    optical_tau_s: float = 0.0,
    head_optical_lead_mode: str = "head_r8",
    schedule_mode: str = "decoupled_v32",
    use_ch_rot_scale: bool = True,
    p1_iso_u_ridge_m: float | None = _DEFAULT_P1_ISO_U_RIDGE_M,
    p2a_lock_torso_tilt: bool = True,
    p2a_torso_hinge_mode: str = "pt_sag_plus_whinge",
    p2a_leg_mode: str = "p8_3d",
    p2b_r1_head_coupled: bool = False,
    gtol: float = _DEFAULT_GTOL,
    p1_min_hc_yaw_info: float = _DEFAULT_P1_MIN_HC_YAW_INFO,
    segment_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Build a reusable R8 evaluation context matching evaluate_r8_residuals."""
    opt = state_dict.get("options", {})
    cal_b = calibrated_bones_m
    if cal_b is None and state_dict.get("lock_cal_bones", False):
        cal_b = state_dict.get("bones_m")
    eff_mask = segment_mask if _has_active_segment_mask(segment_mask) else None
    ctx = _build_problem_context(
        pipe,
        calibrated_bones_m=cal_b,
        knee_hinge_mode=opt.get("knee_hinge_mode", knee_hinge_mode),
        use_chest_sag_guard=opt.get("use_chest_sag_guard", use_chest_sag_guard),
        use_bilateral_dy_coh=opt.get("use_bilateral_dy_coh", use_bilateral_dy_coh),
        use_coupled_foot_shift=opt.get("use_coupled_foot_shift", use_coupled_foot_shift),
        allow_coronal_bow=opt.get("allow_coronal_bow", allow_coronal_bow),
        r1_head_coupled=opt.get("r1_head_coupled", r1_head_coupled),
        r1_curved_bones=bool(opt.get("r1_curved_bones", r1_curved_bones)),
        vp_b4_with_dxdz=opt.get("vp_b4_with_dxdz", vp_b4_with_dxdz),
        fix_r3_partial_ds=opt.get("fix_r3_partial_ds", fix_r3_partial_ds),
        iso_cauchy_svf=opt.get("iso_cauchy_svf", iso_cauchy_svf),
        r8_drift_model=opt.get("r8_drift_model", r8_drift_model),
        r8_drift_short_max_s=opt.get("r8_drift_short_max_s", r8_drift_short_max_s),
        r8_drift_rate_prior_dpm=opt.get("r8_drift_rate_prior_dpm", r8_drift_rate_prior_dpm),
        r5_hc_sigma_mps2=opt.get("r5_hc_sigma_mps2", r5_hc_sigma_mps2),
        r5_int_sigma_mps2=opt.get("r5_int_sigma_mps2", r5_int_sigma_mps2),
        r2_global_yaw_mode=opt.get("r2_global_yaw_mode", r2_global_yaw_mode),
        r6_mode=opt.get("r6_mode", r6_mode),
        optical_tau_s=opt.get("optical_tau_s", optical_tau_s),
        head_optical_lead_mode=opt.get("head_optical_lead_mode", head_optical_lead_mode),
        schedule_mode=opt.get("schedule_mode", schedule_mode),
        use_ch_rot_scale=opt.get("use_ch_rot_scale", use_ch_rot_scale),
        p1_iso_u_ridge_m=opt.get("p1_iso_u_ridge_m", p1_iso_u_ridge_m),
        p2a_lock_torso_tilt=opt.get("p2a_lock_torso_tilt", p2a_lock_torso_tilt),
        p2a_torso_hinge_mode=opt.get("p2a_torso_hinge_mode", p2a_torso_hinge_mode),
        p2a_leg_mode=opt.get("p2a_leg_mode", p2a_leg_mode),
        p2b_r1_head_coupled=opt.get("p2b_r1_head_coupled", p2b_r1_head_coupled),
        gtol=opt.get("gtol", gtol),
        p1_min_hc_yaw_info=opt.get("p1_min_hc_yaw_info", p1_min_hc_yaw_info),
        segment_mask=eff_mask,
        init_state=state_dict,
    )
    pin_fl0 = False  # Guardian y = 0 is strictly read-only; never pin y_floor = 0
    _apply_r8_pins(
        ctx,
        fix_fts_foot_shift_m=opt.get("fix_fts_foot_shift_m", 0.0),
        pin_init_fl0=pin_fl0,
    )
    if (not ctx["lock_cal_bones"]) and str(opt.get("schedule_mode", schedule_mode)) == "decoupled_v32":
        w_used = state_dict.get("bones_m", {}).get("hipsWidth")
        if w_used is not None and math.isfinite(float(w_used)):
            whp_col = int(ctx["idx_map"]["bones_start"]) + 5
            ctx["lb"][whp_col] = float(w_used)
            ctx["ub"][whp_col] = float(w_used)
            ctx["x0"][whp_col] = float(w_used)
    return ctx


def evaluate_r8_residuals(
    pipe: dict[str, Any],
    state_dict: dict[str, Any],
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    knee_hinge_mode: str = "olsson_sym",
    use_chest_sag_guard: bool = True,
    use_bilateral_dy_coh: bool = True,
    use_coupled_foot_shift: bool = True,
    allow_coronal_bow: bool = False,
    r1_head_coupled: bool = False,
    r1_curved_bones: bool = False,
    vp_b4_with_dxdz: bool = True,
    fix_r3_partial_ds: bool = True,
    iso_cauchy_svf: bool = True,
    r8_drift_model: str = "linear_short",
    r8_drift_short_max_s: float = _DEFAULT_R8_DRIFT_SHORT_MAX_S,
    r8_drift_rate_prior_dpm: float = _DEFAULT_R8_DRIFT_RATE_PRIOR_DPM,
    r5_hc_sigma_mps2: float = _DEFAULT_R5_HC_SIGMA_MPS2,
    r5_int_sigma_mps2: float = _DEFAULT_R5_INT_SIGMA_MPS2,
    r2_global_yaw_mode: str = "coupled",
    r6_mode: str = "default",
    optical_tau_s: float = 0.0,
    head_optical_lead_mode: str = "head_r8",
    schedule_mode: str = "decoupled_v32",
    use_ch_rot_scale: bool = True,
    p1_iso_u_ridge_m: float | None = _DEFAULT_P1_ISO_U_RIDGE_M,
    p2a_lock_torso_tilt: bool = True,
    p2a_torso_hinge_mode: str = "pt_sag_plus_whinge",
    p2a_leg_mode: str = "p8_3d",
    p2b_r1_head_coupled: bool = False,
    gtol: float = _DEFAULT_GTOL,
    p1_min_hc_yaw_info: float = _DEFAULT_P1_MIN_HC_YAW_INFO,
    segment_mask: dict[str, np.ndarray] | None = None,
    refresh_frozen_weights: bool = True,
    state_vector: np.ndarray | None = None,
    cached_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-evaluate R8 residuals on any candidate state (for R10, R11, and R12).

    Reuses cached_ctx when segment_mask has no masked samples and options match.
    """
    eff_mask = segment_mask if _has_active_segment_mask(segment_mask) else None
    if cached_ctx is not None and eff_mask is None:
        ctx = cached_ctx
    else:
        ctx = build_r8_eval_ctx(
            pipe,
            state_dict,
            calibrated_bones_m=calibrated_bones_m,
            knee_hinge_mode=knee_hinge_mode,
            use_chest_sag_guard=use_chest_sag_guard,
            use_bilateral_dy_coh=use_bilateral_dy_coh,
            use_coupled_foot_shift=use_coupled_foot_shift,
            allow_coronal_bow=allow_coronal_bow,
            r1_head_coupled=r1_head_coupled,
            r1_curved_bones=r1_curved_bones,
            vp_b4_with_dxdz=vp_b4_with_dxdz,
            fix_r3_partial_ds=fix_r3_partial_ds,
            iso_cauchy_svf=iso_cauchy_svf,
            r8_drift_model=r8_drift_model,
            r8_drift_short_max_s=r8_drift_short_max_s,
            r8_drift_rate_prior_dpm=r8_drift_rate_prior_dpm,
            r5_hc_sigma_mps2=r5_hc_sigma_mps2,
            r5_int_sigma_mps2=r5_int_sigma_mps2,
            r2_global_yaw_mode=r2_global_yaw_mode,
            r6_mode=r6_mode,
            optical_tau_s=optical_tau_s,
            schedule_mode=schedule_mode,
            use_ch_rot_scale=use_ch_rot_scale,
            p1_iso_u_ridge_m=p1_iso_u_ridge_m,
            p2a_lock_torso_tilt=p2a_lock_torso_tilt,
            p2a_torso_hinge_mode=p2a_torso_hinge_mode,
            p2a_leg_mode=p2a_leg_mode,
            p2b_r1_head_coupled=p2b_r1_head_coupled,
            gtol=gtol,
            p1_min_hc_yaw_info=p1_min_hc_yaw_info,
            segment_mask=eff_mask,
        )

    if state_vector is not None and len(state_vector) == ctx["n_params"]:
        x = np.asarray(state_vector, dtype=np.float64)
    elif "state_vector" in state_dict and len(state_dict["state_vector"]) == ctx["n_params"]:
        x = np.asarray(state_dict["state_vector"], dtype=np.float64)
    else:
        x = ctx["x0"].copy()

    if refresh_frozen_weights:
        _update_frozen_weights(ctx, x)
    r_vec, det = _eval_residuals_core(ctx, x, return_details=True)
    return {
        "vector": r_vec,
        "slices": det["slices"],
        "channels": det["channels"],
        "episodes_L": det["episodes_L"],
        "episodes_R": det["episodes_R"],
        "state_vector": x,
        "idx_map": ctx["idx_map"],
    }


def compute_body_fk(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
) -> dict[str, Any]:
    """Compute full 100 Hz rigid body FK joint positions and world rotations.

    Used by Stage R9 (shoulder attachment) and plotting/Microscope diagnostics.
    Guarantees 0.000000 mm bone stretch across all frames.
    """
    geom = pipe["copies"]["geom"]
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n = len(t_grid)
    bones = r8_out["bones_m"]
    l_head = float(bones["headShift"])
    l_neck = float(bones["neckLength"])
    l_ch_tot = float(bones["upperChestLength"] + bones["chestLength"])
    l_wa = float(bones["waistLength"])
    l_hip = float(bones["hipLength"])
    w_hip = float(bones["hipsWidth"])
    l_th = float(bones["upperLegLength"])
    l_ll = float(bones["lowerLegLength"])
    h_ank = float(r8_out["h_ank_m"])
    l_ti = float(r8_out["l_ti_m"])
    foot_shift = float(r8_out["foot_shift_m"])
    cor_bow = float(r8_out.get("coronal_bow_rad", 0.0))
    psi0 = float(r8_out["psi_body0_rad"])
    knot_t = np.asarray(r8_out["drift_knots_t_s"], dtype=np.float64)
    R_stand = r8_out["state_meta"]["R_stand"]
    active_imus = r8_out["active_imus"]

    R_world: dict[str, np.ndarray] = {}
    for s in active_imus:
        R_g = geom[s]["R_so3"]
        Rt = np.einsum("tij,kj->tik", R_g, R_stand[s])
        phi = float(r8_out["phi_rad"][s])
        dy = float(r8_out["dy_rad"][s])
        dx, dz = [float(v) for v in r8_out["dxz_rad"][s]]
        r_right = _rot_y_mat(psi0 + dy - phi) @ _so3_exp_dxz(dx, dz)
        dpsi = np.interp(t_grid, knot_t, r8_out["drift_rad"][s]) if knot_t.size > 0 else np.zeros(n)
        R_world[s] = _rot_y_mat_batch(phi - dpsi, Rt @ r_right)

    p_hmd = np.asarray(geom["HEAD"]["pos_xyz_m"], dtype=np.float64)
    R_hmd = geom["HEAD"]["R_so3"]
    joints: dict[str, np.ndarray] = {"head": p_hmd.copy()}

    if "CHEST" in R_world and "HIP" in R_world:
        r_ch = R_world["CHEST"]
        r_hp = R_world["HIP"]
        r_wa = R_world["WAIST"] if "WAIST" in R_world else _waist_without_tracker(r_hp, r_ch)
        R_world["WAIST_EFF"] = r_wa

        d_nk, d_ch, d_wa = _curved_spine_deltas_rad(R_hmd, r_hp, r_wa, r_ch, 1.0)
        c_nk, s_nk = np.cos(d_nk)[:, None], np.sin(d_nk)[:, None]
        c_ch, s_ch = np.cos(d_ch)[:, None], np.sin(d_ch)[:, None]
        c_wa, s_wa = np.cos(d_wa)[:, None], np.sin(d_wa)[:, None]

        p_neck = p_hmd + l_head * R_hmd[:, :, 2] - l_neck * (R_hmd[:, :, 1] * c_nk + R_hmd[:, :, 2] * s_nk)
        p_chest = p_neck - l_ch_tot * (r_ch[:, :, 1] * c_ch + r_ch[:, :, 2] * s_ch)
        p_waist = p_chest - l_wa * (r_wa[:, :, 1] * c_wa + r_wa[:, :, 2] * s_wa)
        p_hip = p_waist - l_hip * r_hp[:, :, 1]
        joints.update({
            "neck": p_neck,
            "chest": p_chest,
            "waist": p_waist,
            "hip": p_hip,
        })

        for side, th, sh, sign_h in (("L", "L_TH", "L_SH", -0.5), ("R", "R_TH", "R_SH", +0.5)):
            if th not in R_world or sh not in R_world:
                continue
            r_th = R_world[th]
            r_sh = R_world[sh]
            p_hip_s = p_hip + (sign_h * w_hip) * r_hp[:, :, 0]
            p_knee = p_hip_s - l_th * r_th[:, :, 1]
            if cor_bow != 0.0:
                lat_sh = (-1.0 if side == "L" else +1.0) * math.sin(cor_bow) * l_ti * r_sh[:, :, 0]
                ax_sh = math.cos(cor_bow) * l_ti * r_sh[:, :, 1]
                p_ank_joint = p_knee - ax_sh + lat_sh
            else:
                p_ank_joint = p_knee - l_ti * r_sh[:, :, 1]
            p_ank = p_ank_joint - foot_shift * r_sh[:, :, 2]
            p_sole = p_ank.copy()
            p_sole[:, 1] = p_ank_joint[:, 1] - h_ank
            joints[f"hip_{side}"] = p_hip_s
            joints[f"knee_{side}"] = p_knee
            joints[f"ankle_{side}"] = p_ank
            joints[f"sole_{side}"] = p_sole

    return {
        "t_grid_s": t_grid,
        "joints_m": joints,
        "R_world": R_world,
        "R_hmd": R_hmd,
        "bone_lengths_m": {
            "neck": l_neck,
            "chest_tot": l_ch_tot,
            "waist": l_wa,
            "hip": l_hip,
            "hips_width": w_hip,
            "thigh": l_th,
            "lower_leg": l_ll,
            "l_ti": l_ti,
            "h_ank": h_ank,
            "foot_shift": foot_shift,
        },
    }
