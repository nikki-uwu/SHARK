"""Prototype v3.1 Stage R9: Decoupled Left/Right Arms Solver.

Consumes R1..R7 and R8 outputs additively without mutating any upstream arrays
and with ZERO leakage back into R8 body/legs:
- Solves LEFT (L_UA + L_CTRL) and RIGHT (R_UA + R_CTRL) completely independently
  (gracefully handles 0, 1, or 2 arms present, and skips quarantined UA IMUs).
- Uses R8's compute_body_fk(pipe, r8_out) for exact curved-spine shoulder trajectories
  and neck/chest reference frames.
- Strict signal hygiene:
  * tau = 0 locked.
  * ChA elbow acceleration strictly on arm_1_5hz: unprojected R_lin'' and centered
    d^2(pos)/dt^2 (ZERO SteamVR lin_vel / ang_vel).
  * 3D position/geometry closure strictly on geom (40 Hz BW, R_so3) so 1.5 Hz fast-curl
    arc shortening (2-4 cm) never biases lengths.
  * Uses ALL clean 100 Hz R6 arm_L / arm_R w_bal frames (zero 160-ball greedy drop).
  * Zero hardcoded 13.46 cm grip sphere and zero 41.94 cm fallback (except when
    explicitly disabled via use_varpro_grip=False for clean A/B comparison).
  * Zero 1.62 m nominal height prior: FTS mode anchors arm lengths to r8_out["eye_height_m"]
    anthropometric ratios; Auto-Mount mode freezes calibrated bones and k_sta = 1.0.
- Joint VarPro / SCoRE free 3D controller-to-elbow grip vector g in controller local frame,
  naturally adapting to Quest Pro off-axis grip, Index, and Touch 2.
- Laidig (2022) 2-DOF elbow carry-axis angular-velocity residual (from R_so3 omega only).
- Balanced bent-elbow plane (48..108 deg flexion bell, D2a chest-tilt squat attenuation
  30..60 deg, and safe-pocket humeral-STA attenuation outside |axTwist| <= 15 deg).
- Strictly convex Pseudo-Huber arm drift spline (3 deg + 15 deg/min, pinned at t0_s).
- Conditioning gate for b10 (shoulders_distance) <-> b11 (upper_arm) ridge (e.g. 225542).

Pure NumPy/SciPy (MIT/BSD-3-Clause primitives only; no GPL/AGPL code).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d

from r2_precond import HALF_WIN_S
from r3_filter_bank import d2_uniform_chunked
from shoulder_inertia import observe as observe_shoulders
from r8_body_legs_solve import (
    _compute_world_omega_from_so3,
    _curved_spine_deltas_rad,
    _rot_y_mat,
    _rot_y_mat_batch,
    _rot_y_vec_batch,
    _smoothstep,
    _so3_exp_dxz,
    _wrap_rad,
    _build_spline_basis,
    compute_body_fk,
)

_EPS = 1e-12
_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0

_EFF_CORR_TIME_S = 0.30
_MIN_W_BAL_REL = 1e-3
_MIN_CLEAN_FRAMES = 12

# Physical bounds for controller-to-elbow 3D grip vector g (meters)
_G_NORM_MIN_M = 0.18
_G_NORM_MAX_M = 0.50

# Live v2 fallback constants ONLY used when use_varpro_grip=False (for A/B testing)
_V2_FALLBACK_HAND_Z = 0.13
_V2_FALLBACK_HAND_Y = 0.035

# FTS humeral-STA scaling nuisance bounds (unlocked; _ARM_KSTA_MU is x0 init only, zero soft prior)
_ARM_KSTA_MU = 0.955
_ARM_KSTA_SIG = 0.025
_ARM_KSTA_LB = 0.65
_ARM_KSTA_UB = 1.15

# Residual sigmas (calibrated by Step 3 multi-capture sweep; rigid-shoulder terms
# are clavicle-shrug attenuated while 1.5 Hz ARM_CHA is shoulder-independent).
_SIG_EL_CLOSURE_M = 0.045
_SIG_DIST_FALLBACK_M = 0.045
_SIG_FWD_BASE = 0.16
_SIG_CHA_MPS2 = 0.50
_SIG_CARRY_BASE_RPS = 0.75

# True-sign clavicle-shrug elevation attenuation (applied ONLY to rigid-shoulder terms:
# ARM_pos, ARM_PLANE, ARM_CARRY; NEVER to 1.5 Hz ARM_CHA).
# cos_elev_t = dot(u_ua, +u_ch_y_G) (+1 hanging neutral, 0 horizontal).
# Biomechanical scapular upward-rotation onset ramp: 35..75 deg down to 0.05 floor.
_ELEV_SHRUG_START_DEG = 35.0
_ELEV_SHRUG_SPAN_DEG = 40.0
_ELEV_SHRUG_ATTEN = 0.95

# Fix D: pure-kinematic bilateral Pass 2 and 3x3 bone Fisher (Chain I #6-OUT compliant)
_BILAT_SIG_W_SH_M = 0.020
_BILAT_SIG_L_UA_M = 0.020
_BILAT_SIG_D_SH_M = 0.018
_BILAT_SIG_S_Z_M = 0.020
_W_SH_FISHER_THRESH_M = 0.022
_W_SH_FISHER_RATIO_MAX = 4.0
_W_SH_PRIOR_SIG_M = 0.035
_DEFAULT_USE_BILATERAL_WIDTH_PRIOR = True
_W_SH_BOUNDS_M = (0.20, 0.50)
_S_Z_BOUNDS_M = (-0.15, 0.15)
_SI40_MAX_STD_M = 0.10

# Direct anatomical elbow-hinge mounting M2 = (u_ua_shaft, h_pcb) constants
# Matching SlimeVR HumanSkeleton.kt:73-74 & Constraint.kt:20-23,59,175-183:
#   bone -Y = u_ua_shaft, bone -X = physical elbow hinge axis (LOOSE_HINGE min=-180, max=0).
_M2_FLEX_MIN_DEG = 35.0
_M2_FLEX_MAX_DEG = 120.0
_M2_ELEV_MAX_DEG = 40.0
_M2_DW_MIN_DPS = 40.0
_M2_ROLL_MAX_DPS = 30.0
_M2_S21_MAX = 0.40
_M2_MIN_SAMPLES = 30

# 2-pass decoupled R9 defaults & dynamic ARM_CHA Fisher drift gate
_PASS1_POS_SCALE = 0.50
_DECOUPLED_MAX_OUTER = 2
_DECOUPLED_PHI_TOL_DEG = 0.10
_DECOUPLED_LUA_TOL_MM = 2.0
_DRIFT_CHA_FISHER_RATIO_MIN = 2.0
_DRIFT_CHA_DC_MIN = 1.5

# Arm tilt & drift spline prior constants (relaxed _SIG_DZ_RAD removes rigid 1.43 deg lock
# that pinned real 6.4-13.2 deg calm hang abduction into w_sh bloat)
_SIG_DX_RAD = 0.025
_SIG_DZ_RAD = 0.25
_DRIFT_HUBER_D = 3.0
_DRIFT_SIGMA_BIAS_DEG_S = 0.07
_DRIFT_Q_BI_DEG = 0.06
_DRIFT_BOUND_RAD = 1.2
_DEFAULT_R9_DRIFT_SHORT_MAX_S = 150.0
_DEFAULT_R9_DRIFT_RATE_PRIOR_DPM = 1.5
_VALID_R9_DRIFT_MODELS = ("linear_short", "spline_t0", "spline_old", "zero")
_DEFAULT_R9_DRIFT_KNOT_SPACING_S = 40.0
_DEFAULT_R9_DRIFT_KNOT_MAX = 21
_DEFAULT_R9_QBI_DT_REF_S = 40.0
_LOW_INFO_REL_FRAC = 0.30
_LOW_INFO_CURV_DAMP = 3.0

# Ridge conditioning gate thresholds (b10 shoulders_distance <-> b11 upper_arm)
_RIDGE_COND_THRESH = 10.0
_RIDGE_SV_MIN_THRESH = 0.06

# Directional scapulohumeral S-curve constants (smooth 1 - cos(elev_ch) from 0 deg)
_SCURVE_LO_DEG = 30.0
_SCURVE_HI_DEG = 90.0
_SCURVE_MIN_EXCIT_S = 0.40
_SCURVE_MIN_FRAMES_60 = 30
_SCURVE_COV_EIG_FLOOR_M2 = 1e-8
_SCURVE_NAMES = ("c_up_abd", "c_in_abd", "c_bk_abd", "c_up_flx")
_SCURVE_BOUNDS_M = {
    "c_up_abd": (0.0, 0.16),
    "c_in_abd": (0.0, 0.08),
    "c_bk_abd": (0.0, 0.14),
    "c_up_flx": (0.0, 0.12),
}
_BILAT_SIG_SCURVE_M = 0.012

# Dimensionless anthropometric ratios relative to standing eye height (r8_out["eye_height_m"]).
# Generic eye-height ratios serve ONLY as initial starting guess x0 (zero forced w_sh prior!).
_ARM_RATIOS = {
    "shoulders_width": 0.220,
    "shoulders_distance": 0.052,
    "upper_arm": 0.168,
    "lower_arm": 0.158,
}

_SIDE_SPECS: dict[str, tuple[str, str, float]] = {
    "L": ("L_UA", "L_CTRL", -1.0),
    "R": ("R_UA", "R_CTRL", +1.0),
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _norm_r6_weights(raw_w: np.ndarray, valid_mask: np.ndarray, dt_s: float) -> np.ndarray:
    """Normalize R6 pose-balanced weights identically to R8 (all clean 100 Hz frames)."""
    n = raw_w.shape[0]
    out = np.zeros(n, dtype=np.float64)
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
    kept_mean = float(np.mean(rel[keep]))
    corr_n = max(1.0, _EFF_CORR_TIME_S / max(dt_s, 1e-6))
    out[keep] = (rel[keep] / kept_mean) / corr_n
    return out


def _get_r_stand_single(R_so3: np.ndarray, obs_ok: np.ndarray, i0: int) -> np.ndarray:
    if 0 <= i0 < len(obs_ok) and obs_ok[i0]:
        return R_so3[i0].copy()
    idx = np.where(obs_ok)[0]
    if idx.size == 0:
        return np.eye(3, dtype=np.float64)
    j = int(idx[np.argmin(np.abs(idx - i0))])
    return R_so3[j].copy()


def _min_angle_rot_vec(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal-angle SO(3) rotation matrix mapping unit vector v_from onto unit vector v_to."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / na
    b = b / nb
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    if c < -1.0 + 1e-9:
        # Antiparallel: pick any orthogonal unit axis
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        ax = np.cross(a, ref)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        return 2.0 * np.outer(ax, ax) - np.eye(3, dtype=np.float64)
    vx = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / (1.0 + c)


def _get_r_stand_ua_calm_hang(
    R_ua: np.ndarray,
    obs_ok: np.ndarray,
    w_ua_dps: np.ndarray,
    rel_y_m: np.ndarray,
    i0: int,
    *,
    ok_i0: np.ndarray | None = None,
    shared_yaw: bool = True,
    min_ticks: int = 50,
    sigma_deg: float = 2.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select calm relaxed hanging upper-arm R_stand_ua via S^2 Gaussian mean shift on row R_ua[:, 1, :].

    Uses the yaw-invariant tracker-local gravity row R_ua[cand, 1, :] (= R_ua^T @ [0,1,0]).
    When shared_yaw=True (C1c_sharedYaw), preserves the shared yaw at i0 by applying only
    the minimal-angle SO(3) tilt mapping R_i0 @ mu onto world up [0, 1, 0].
    Falls back cleanly to _get_r_stand_single(i0) if insufficient calm hanging ticks exist.
    """
    R_i0 = _get_r_stand_single(R_ua, obs_ok if ok_i0 is None else ok_i0, i0)
    base_ok = np.asarray(obs_ok, dtype=bool) & np.all(np.isfinite(R_ua), axis=(1, 2))
    base_ok &= np.isfinite(w_ua_dps) & (w_ua_dps < 10.0) & np.isfinite(rel_y_m)
    cand = np.flatnonzero(base_ok & (rel_y_m < -0.55))
    tier = "hang_55"
    if cand.size < min_ticks:
        cand = np.flatnonzero(base_ok & (rel_y_m < -0.45))
        tier = "hang_45"
    if cand.size < min_ticks:
        return R_i0, {"tier": "fallback_i0", "shared_yaw": bool(shared_yaw), "n_cand": int(cand.size), "chosen_idx": int(i0)}

    # S^2 Gaussian mean shift on yaw-invariant tracker-local world-up row R_ua^T @ [0,1,0]
    u = np.asarray(R_ua[cand, 1, :], dtype=np.float64)
    un = np.linalg.norm(u, axis=1, keepdims=True)
    u = u / np.maximum(un, 1e-12)
    mu = np.mean(u, axis=0)
    mu_n = float(np.linalg.norm(mu))
    mu = mu / mu_n if mu_n > 1e-9 else u[0].copy()
    inv_2s2 = 0.5 / ((sigma_deg * _DEG2RAD) ** 2)
    for _ in range(10):
        dots = np.clip(u @ mu, -1.0, 1.0)
        ang = np.arccos(dots)
        w = np.exp(-(ang * ang) * inv_2s2)
        sw = float(np.sum(w))
        if sw <= 1e-12:
            break
        mu_new = np.sum(u * w[:, None], axis=0) / sw
        mn = float(np.linalg.norm(mu_new))
        if mn <= 1e-9:
            break
        mu = mu_new / mn
    best_local = int(np.argmax(u @ mu))
    chosen = int(cand[best_local])
    ang_deg = float(np.degrees(np.arccos(np.clip(float(u[best_local] @ mu), -1.0, 1.0))))
    if shared_yaw:
        e_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        R_tilt = _min_angle_rot_vec(R_i0 @ mu, e_y)
        tilt_deg = float(np.degrees(np.arccos(np.clip((np.trace(R_tilt) - 1.0) * 0.5, -1.0, 1.0))))
        return R_tilt @ R_i0, {
            "tier": tier,
            "shared_yaw": True,
            "n_cand": int(cand.size),
            "chosen_idx": int(i0),
            "mode_tick_idx": chosen,
            "mode_up_y": round(float((R_i0 @ mu)[1]), 4),
            "mode_loc_y": round(float(mu[1]), 4),
            "tilt_applied_deg": round(tilt_deg, 3),
            "chosen_ang_to_mode_deg": round(ang_deg, 3),
        }
    return R_ua[chosen].copy(), {
        "tier": tier,
        "shared_yaw": False,
        "n_cand": int(cand.size),
        "chosen_idx": chosen,
        "mode_up_y": round(float(mu[1]), 4),
        "chosen_ang_to_mode_deg": round(ang_deg, 3),
    }


def _decompose_ry_exp_dxz(S: np.ndarray) -> tuple[float, float, float]:
    """Exact swing-twist decomposition S = R_y(dy) @ exp([dx, 0, dz]_x).

    Preserves the rotated humerus shaft column S[:, 1] exactly to machine precision.
    """
    dy = math.atan2(float(S[0, 2] - S[2, 0]), float(S[0, 0] + S[2, 2]))
    E = _rot_y_mat(-dy) @ S
    tr = float(np.clip((np.trace(E) - 1.0) * 0.5, -1.0, 1.0))
    th = math.acos(tr)
    if th < 1e-8:
        dx = 0.5 * float(E[2, 1] - E[1, 2])
        dz = 0.5 * float(E[1, 0] - E[0, 1])
    elif th > math.pi - 1e-4:
        dx = 0.0
        dz = 0.0
    else:
        scale = 0.5 * th / math.sin(th)
        dx = float(E[2, 1] - E[1, 2]) * scale
        dz = float(E[1, 0] - E[0, 1]) * scale
    return _wrap_rad(dy), dx, dz


def _extract_elbow_hinge_pcb(
    t_s: np.ndarray,
    R_ua_raw: np.ndarray,
    w_ua_raw: np.ndarray,
    w_ctrl_w: np.ndarray,
    u_ch_y: np.ndarray,
    ang_rad: np.ndarray | float,
    u_ua_shaft_pcb: np.ndarray,
    d_fa_w: np.ndarray,
    ok_base: np.ndarray,
    ok_omega: np.ndarray,
    *,
    flex_min_deg: float = _M2_FLEX_MIN_DEG,
    flex_max_deg: float = _M2_FLEX_MAX_DEG,
    elev_max_deg: float = _M2_ELEV_MAX_DEG,
    dw_min_dps: float = _M2_DW_MIN_DPS,
    roll_max_dps: float = _M2_ROLL_MAX_DPS,
    s21_max: float = _M2_S21_MAX,
    min_samples: int = _M2_MIN_SAMPLES,
) -> dict[str, Any]:
    """Extract physical elbow flexion hinge axis h_pcb in raw UA PCB frame (M2).

    Uses unit-vectorized low-roll bent-curl dw_ua = w_ctrl_in_ua - w_ua SVD,
    preserving bend+return runs split at flexion extrema. Matches SlimeVR
    HumanSkeleton.kt:73-74 and Constraint.kt:20-23,59,175-183:
      bone -Y = u_ua_shaft_pcb (shoulder -> elbow)
      bone +X = positive flexion axis (-X = LOOSE_HINGE axis min=-180, max=0)
      ray_x > 0 sign enforcement via u_ua_shaft_pcb x d_fa_pcb.
    """
    u_n = float(np.linalg.norm(u_ua_shaft_pcb))
    if not math.isfinite(u_n) or u_n <= 1e-12:
        return {"ok": False, "reason": "bad_shaft", "n": 0, "n_runs": 0, "s21": float("nan")}
    u_shaft = np.asarray(u_ua_shaft_pcb, dtype=np.float64) / u_n
    y_pcb = -u_shaft

    # Rotate UA orientation and angular velocity into aligned world frame before comparing
    # against world-frame w_ctrl_w, d_fa_w, and u_ch_y.
    R_ua_w = _rot_y_mat_batch(ang_rad, R_ua_raw)
    w_ua_w = _rot_y_vec_batch(ang_rad, w_ua_raw)
    u_ua_w = R_ua_w @ u_shaft

    f_norm = np.linalg.norm(d_fa_w, axis=1, keepdims=True)
    ok_f = (f_norm[:, 0] > 1e-6) & np.all(np.isfinite(d_fa_w), axis=1)
    d_fa_n = np.where(ok_f[:, None], d_fa_w / np.maximum(f_norm, 1e-12), 0.0)

    cos_el = np.clip(np.sum(u_ua_w * d_fa_n, axis=1), -1.0, 1.0)
    flex_deg = np.degrees(np.arccos(cos_el))
    cos_elev = np.clip(np.sum((-u_ua_w) * u_ch_y, axis=1), -1.0, 1.0)
    elev_deg = np.degrees(np.arccos(cos_elev))

    dw_w = w_ctrl_w - w_ua_w
    dw_ua = np.einsum("tji,tj->ti", R_ua_w, dw_w)
    dw_mag_dps = np.degrees(np.linalg.norm(dw_w, axis=1))
    w_roll_dps = np.abs(np.degrees(np.sum(dw_w * d_fa_n, axis=1)))

    # Time derivative of flexion angle to split bend vs return runs at flexion extrema
    dt = np.diff(t_s)
    dflex = np.full_like(flex_deg, np.nan)
    good_dt = np.r_[False, (dt > 0.002) & (dt < 0.05)]
    dflex[1:] = np.where(good_dt[1:], np.diff(flex_deg) / np.maximum(np.r_[1.0, dt][1:], 1e-6), np.nan)

    m_cand = (
        np.asarray(ok_base, dtype=bool)
        & np.asarray(ok_omega, dtype=bool)
        & ok_f
        & np.isfinite(flex_deg)
        & np.isfinite(elev_deg)
        & np.all(np.isfinite(dw_ua), axis=1)
        & (flex_deg >= float(flex_min_deg))
        & (flex_deg <= float(flex_max_deg))
        & (elev_deg <= float(elev_max_deg))
        & (dw_mag_dps >= float(dw_min_dps))
        & (w_roll_dps <= float(roll_max_dps))
    )
    idx_cand = np.flatnonzero(m_cand)
    selected_idx: list[int] = []
    n_runs = 0
    if idx_cand.size >= 15:
        gaps = np.flatnonzero(np.diff(t_s[idx_cand]) > 0.5) + 1
        for grp in np.split(idx_cand, gaps):
            if grp.size < 8:
                continue
            df_g = np.nan_to_num(dflex[grp], nan=0.0)
            sgn = np.zeros(grp.size, dtype=np.int8)
            sgn[df_g > 15.0] = 1
            sgn[df_g < -15.0] = -1
            last = 0
            for k in range(sgn.size):
                if sgn[k] != 0:
                    last = int(sgn[k])
                else:
                    sgn[k] = last
            cuts = [0]
            for k in range(1, sgn.size):
                if sgn[k] != 0 and sgn[k - 1] != 0 and sgn[k] != sgn[k - 1]:
                    cuts.append(k)
            cuts.append(sgn.size)
            for a_i, b_i in zip(cuts[:-1], cuts[1:]):
                sub = grp[a_i:b_i]
                if sub.size < 6:
                    continue
                n_runs += 1
                selected_idx.extend(sub.tolist())

    use_idx = np.array(selected_idx, dtype=np.int64) if len(selected_idx) >= int(min_samples) else idx_cand
    if use_idx.size < int(min_samples):
        return {"ok": False, "reason": "few_samples", "n": int(use_idx.size), "n_runs": int(n_runs), "s21": float("nan")}

    # Unit-vectorized SVD prevents single high-speed transients (e.g. 042708 R w0) from dominating X^T X
    dw_sel = dw_ua[use_idx]
    dn = np.linalg.norm(dw_sel, axis=1, keepdims=True)
    ok_u = (dn[:, 0] > 1e-6) & np.all(np.isfinite(dw_sel), axis=1)
    dw_u = dw_sel[ok_u] / dn[ok_u]
    use_idx = use_idx[ok_u]
    if dw_u.shape[0] < int(min_samples):
        return {"ok": False, "reason": "few_unit_samples", "n": int(dw_u.shape[0]), "n_runs": int(n_runs), "s21": float("nan")}

    vals, vecs = np.linalg.eigh(dw_u.T @ dw_u)
    s = np.sqrt(np.maximum(vals, 0.0))
    if not np.all(np.isfinite(s)) or float(s[2]) <= 1e-9:
        return {"ok": False, "reason": "zero_sv", "n": int(dw_u.shape[0]), "n_runs": int(n_runs), "s21": float("nan")}
    s21 = float(s[1] / s[2])

    # On long wide-range captures, non-collinear bouts (humeral swing/twist) can inflate
    # pooled s2/s1 above threshold even when clean 1-DOF curl windows exist. If pooled
    # s2/s1 > s21_max, keep only collinear curl windows (per-window s2/s1 <= 0.35, n >= 15).
    if s21 > float(s21_max):
        gaps_w = np.flatnonzero(np.diff(t_s[use_idx]) > 0.5) + 1
        good_local: list[np.ndarray] = []
        n_win_clean = 0
        for grp_l in np.split(np.arange(dw_u.shape[0]), gaps_w):
            if grp_l.size < 15:
                continue
            d_g = dw_u[grp_l]
            ev_g, _ = np.linalg.eigh(d_g.T @ d_g)
            sv_g = np.sqrt(np.maximum(ev_g, 0.0))
            if float(sv_g[2]) > 1e-9 and (float(sv_g[1]) / float(sv_g[2])) <= 0.35:
                good_local.append(grp_l)
                n_win_clean += 1
        if good_local:
            sel_l = np.concatenate(good_local)
            if sel_l.size >= int(min_samples):
                dw_w_clean = dw_u[sel_l]
                vals_c, vecs_c = np.linalg.eigh(dw_w_clean.T @ dw_w_clean)
                s_c = np.sqrt(np.maximum(vals_c, 0.0))
                if np.all(np.isfinite(s_c)) and float(s_c[2]) > 1e-9:
                    s21_c = float(s_c[1] / s_c[2])
                    if s21_c <= float(s21_max):
                        dw_u = dw_w_clean
                        use_idx = use_idx[sel_l]
                        vals, vecs, s, s21 = vals_c, vecs_c, s_c, s21_c
                        n_runs = int(n_win_clean)

    h_pcb = vecs[:, 2].copy()

    # Project perpendicular to y_pcb = -u_ua_shaft_pcb
    x_pcb = h_pcb - float(np.dot(h_pcb, y_pcb)) * y_pcb
    xn = float(np.linalg.norm(x_pcb))
    if not math.isfinite(xn) or xn <= 1e-6:
        return {"ok": False, "reason": "parallel_to_shaft", "n": int(dw_u.shape[0]), "n_runs": int(n_runs), "s21": s21}
    x_pcb /= xn

    # Enforce ray_x > 0 sign using physical forearm ray normal (u_ua_shaft_pcb x d_fa_pcb)
    d_fa_pcb = np.einsum("tji,tj->ti", R_ua_w[use_idx], d_fa_n[use_idx])
    h_ray = np.cross(u_shaft[None, :], d_fa_pcb)
    ray_proj = h_ray @ x_pcb
    if float(np.median(ray_proj)) < 0.0:
        x_pcb = -x_pcb
        h_pcb = -h_pcb
        ray_proj = -ray_proj
    ray_x_pos = float(np.mean(ray_proj > 0.0))

    # Cross-check flexion rate sign agreement
    df_s = dflex[use_idx]
    proj_dw = dw_u @ x_pcb
    ok_df = np.isfinite(df_s) & (np.abs(df_s) > 10.0) & (np.abs(proj_dw) > 0.25)
    df_agree = float(np.mean(np.sign(proj_dw[ok_df]) * np.sign(df_s[ok_df]))) if int(np.sum(ok_df)) >= 5 else float("nan")

    if s21 > float(s21_max):
        return {
            "ok": False,
            "reason": "poor_collinearity",
            "n": int(dw_u.shape[0]),
            "n_runs": int(n_runs),
            "s21": float(s21),
            "h_pcb": h_pcb,
            "x_pcb": x_pcb,
            "ray_x_pos": float(ray_x_pos),
            "df_agree": float(df_agree),
        }
    return {
        "ok": True,
        "reason": "ok",
        "n": int(dw_u.shape[0]),
        "n_runs": int(n_runs),
        "s21": float(s21),
        "h_pcb": h_pcb,
        "x_pcb": x_pcb,
        "ray_x_pos": float(ray_x_pos),
        "df_agree": float(df_agree),
    }


def _apply_m2_hinge_twist(ctx: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """Apply direct M2 = (u_ua_shaft, h_pcb) mounting to set axial twist dy (and fallback).

    Preserves the solved humerus shaft axis u_ua_shaft while aligning bone -X to the
    physical elbow hinge axis. Records explicit mount_twist_source in ctx:
      - "hinge_m2": unit-vectorized low-roll bent-curl SVD passed s2/s1 <= 0.40
      - "calm_hang_fallback": fell back to calm_hang (shared_yaw=True)
      - "single_tick_fallback": calm_hang had insufficient hang ticks and used i0
    """
    im = ctx["idx_map"]
    phi, dy, dx, dz, l_ua, w_sh, d_sh, k_sta, g = _unpack_arm_params(ctx, x)
    s_z = _get_s_z(ctx, x)
    sign = ctx["sign"]
    dpsi = _eval_drift(ctx, x)
    ang = phi - dpsi

    R_stand_ua = ctx["R_stand_ua"]
    r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
    M_cur = R_stand_ua.T @ r_right
    y_pcb = M_cur[:, 1].copy()
    y_n = float(np.linalg.norm(y_pcb))
    if y_n > 1e-12:
        y_pcb /= y_n
    u_shaft_pcb = -y_pcb

    # Forearm ray in world frame: prefer calibrated controller grip vector when available
    g_norm = float(np.linalg.norm(g))
    if ctx["use_varpro_grip"] and g_norm > 0.15:
        d_fa_w = -np.einsum("tij,j->ti", ctx["R_ctrl_G"], g / g_norm)
    else:
        p_sh = (
            ctx["p_neck_G"]
            + (0.5 * sign * w_sh) * ctx["u_ch_x_G"]
            - d_sh * ctx["u_ch_y_G"]
            + s_z * ctx["u_ch_z_G"]
        )
        r_ua = _rot_y_mat_batch(ang, ctx["rt_ua_G"] @ r_right)
        u_ua = _apply_ksta_lag_batch(r_ua, ctx["u_ch_y_G"], k_sta)
        p_el = p_sh - l_ua * u_ua
        d_fa_w = ctx["p_ctrl_G"] - p_el

    ok_base = np.asarray(ctx["w_G"], dtype=bool)
    m2 = _extract_elbow_hinge_pcb(
        ctx["t_G"],
        ctx["R_ua_raw_G"],
        ctx["w_ua_G"],
        ctx["w_ctrl_G"],
        ctx["u_ch_y_G"],
        ang,
        u_shaft_pcb,
        d_fa_w,
        ok_base,
        ctx["ok_omega_G"],
    )

    x_out = x.copy()
    calm_tier = str(ctx.get("r_stand_ua_meta", {}).get("tier", "fallback_i0"))
    info: dict[str, Any] = {
        "ok": bool(m2["ok"]),
        "reason": str(m2["reason"]),
        "n": int(m2.get("n", 0)),
        "n_runs": int(m2.get("n_runs", 0)),
        "s21": round(float(m2["s21"]), 4) if math.isfinite(float(m2.get("s21", float("nan")))) else None,
        "ray_x_pos": round(float(m2["ray_x_pos"]), 4) if "ray_x_pos" in m2 else None,
        "df_agree": round(float(m2["df_agree"]), 4) if ("df_agree" in m2 and math.isfinite(float(m2["df_agree"]))) else None,
    }
    if m2["ok"]:
        x_pcb = m2["x_pcb"]
        z_pcb = np.cross(x_pcb, y_pcb)
        zn = float(np.linalg.norm(z_pcb))
        if zn > 1e-9:
            z_pcb /= zn
            M2 = np.column_stack([x_pcb, y_pcb, z_pcb])
            S = _rot_y_mat(phi - ctx["psi0"]) @ R_stand_ua @ M2
            dy_m2, dx_m2, dz_m2 = _decompose_ry_exp_dxz(S)
            # Clip dx, dz only if outside box bounds; never pull dy_m2 back toward 0!
            x_out[im["dy"]] = float(dy_m2)
            x_out[im["dx"]] = float(np.clip(dx_m2, ctx["lb"][im["dx"]], ctx["ub"][im["dx"]]))
            x_out[im["dz"]] = float(np.clip(dz_m2, ctx["lb"][im["dz"]], ctx["ub"][im["dz"]]))
            ctx["mount_twist_source"] = "hinge_m2"
            ctx["m2_dy_rad"] = float(dy_m2)
            info["dy_m2_deg"] = round(float(dy_m2 * _RAD2DEG), 3)
            ctx["mount_twist_info"] = info
            return x_out

    # Clean fallback when curls lack collinearity (s2/s1 > 0.40) or too few curl samples:
    # align axial twist directly from instantaneous R_ch(t)^T @ R_ua(t) over calm-hang ticks
    # so zero single-tick i0 twist (e.g. +52.9 deg on 083107 R) ever survives!
    if calm_tier not in ("fallback_i0", "legacy_i0"):
        ctx["mount_twist_source"] = "calm_hang_fallback"
        r_ua_cur = _rot_y_mat_batch(ang, ctx["rt_ua_G"] @ r_right)
        u_ua_cur = _apply_ksta_lag_batch(r_ua_cur, ctx["u_ch_y_G"], k_sta)
        fn_d = np.maximum(np.linalg.norm(d_fa_w, axis=1, keepdims=True), 1e-12)
        d_fa_u = d_fa_w / fn_d
        elev_cur = np.degrees(np.arccos(np.clip(np.sum(u_ua_cur * ctx["u_ch_y_G"], axis=1), -1.0, 1.0)))
        flex_cur = np.degrees(np.arccos(np.clip(np.sum((-u_ua_cur) * d_fa_u, axis=1), -1.0, 1.0)))
        w_ua_dps_cur = np.degrees(np.linalg.norm(ctx["w_ua_G"], axis=1))
        mc = ok_base & (elev_cur < 25.0) & (flex_cur < 35.0) & (w_ua_dps_cur < 15.0)
        if int(np.sum(mc)) < 20:
            mc = ok_base & (elev_cur < 30.0) & (w_ua_dps_cur < 20.0)
        if int(np.sum(mc)) >= 15:
            u_ch_z = ctx["u_ch_z_G"][mc]
            R_ch_eff = np.stack([ctx["u_ch_x_G"][mc], ctx["u_ch_y_G"][mc], u_ch_z], axis=2)
            R_rel = np.einsum("tji,tjk->tik", R_ch_eff, r_ua_cur[mc])
            tw_rad = np.arctan2(R_rel[:, 0, 2] - R_rel[:, 2, 0], R_rel[:, 0, 0] + R_rel[:, 2, 2])
            mu_tw = math.atan2(float(np.mean(np.sin(tw_rad))), float(np.mean(np.cos(tw_rad))))
            tw_med = _wrap_rad(mu_tw + float(np.median([_wrap_rad(float(v) - mu_tw) for v in tw_rad])))
            dy_calm = _wrap_rad(float(dy) - tw_med)
            x_out[im["dy"]] = float(dy_calm)
            ctx["m2_dy_rad"] = float(dy_calm)
            info["dy_calm_deg"] = round(float(dy_calm * _RAD2DEG), 3)
            info["n_calm_ticks"] = int(np.sum(mc))
        else:
            x_out[im["dy"]] = 0.0
            ctx["m2_dy_rad"] = 0.0
            info["dy_calm_deg"] = 0.0
            info["n_calm_ticks"] = int(np.sum(mc))
    else:
        ctx["mount_twist_source"] = "single_tick_fallback"
        ctx["m2_dy_rad"] = None
    info["dy_m2_deg"] = None
    ctx["mount_twist_info"] = info
    return x_out


def _detect_ctrl_glide_mask(
    pipe: dict[str, Any],
    ctrl_slot: str,
    dt_s: float,
    *,
    dv_thresh_mps: float = 0.35,
    ratio_thresh: float = 1.5,
    min_disp_m: float = 0.06,
    reacq_window_s: float = 2.0,
    pad_s: float = 0.35,
    raw_lin_vel_cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect controller 3DoF/glide-back tracking loss as a hygiene fault mask.

    Strictly a data-hygiene flag: native lin_vel_mps NEVER enters solver kinematics.
    Primary rule: contiguous runs where ||dp/dt - lv|| > dv_thresh AND
    ||dp/dt|| > ratio_thresh * ||lv|| + 0.15 with integrated discrepancy sum(dv*dt) >= min_disp_m.
    Post-reacquisition edge rule: within reacq_window_s after any chunk_ok False->True edge
    (t > 0.5 s), contiguous runs where ||dp/dt - lv|| > dv_thresh with sum(dv*dt) >= min_disp_m
    (catches opposite-direction S-curve glide-backs like 223204 L_GLIDE during fast hand swings).
    Returns True = clean, False = fault.
    """
    from scipy.ndimage import uniform_filter1d
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n = len(t_grid)
    keep = np.ones(n, dtype=bool)
    geom = pipe.get("copies", {}).get("geom", {}).get(ctrl_slot)
    if not isinstance(geom, dict):
        return keep, {"active": False, "reason": "missing_geom", "n_flagged": 0}
    lv_raw = None
    ts_raw = None
    upd = None
    if isinstance(raw_lin_vel_cache, dict) and ctrl_slot in raw_lin_vel_cache:
        entry = raw_lin_vel_cache[ctrl_slot]
        if entry is not None:
            ts_raw, lv_raw, upd = entry
    else:
        raw = pipe.get("raw", {}).get(ctrl_slot)
        if isinstance(raw, dict) and raw.get("lin_vel_mps") is not None and raw.get("t_sample_s") is not None:
            ts_raw = raw["t_sample_s"]
            lv_raw = raw["lin_vel_mps"]
            upd = raw.get("updated")
        else:
            # Zero .slimebin reopen in R9: use precomputed boolean mask from R4 if present.
            cfm = pipe.get("ctrl_fault_mask")
            if isinstance(cfm, dict) and ctrl_slot in cfm:
                mk = np.asarray(cfm[ctrl_slot], dtype=bool)
                if mk.shape == keep.shape:
                    cfi = pipe.get("ctrl_fault_info", {}).get(ctrl_slot)
                    return mk.copy(), dict(cfi) if isinstance(cfi, dict) else {"active": True, "n_flagged": int(np.sum(~mk))}
    if lv_raw is None or ts_raw is None:
        return keep, {"active": False, "reason": "no_lin_vel", "n_flagged": 0}
    lv_raw = np.asarray(lv_raw, dtype=np.float64)
    ts_raw = np.asarray(ts_raw, dtype=np.float64)
    upd = np.ones(len(ts_raw), dtype=bool) if upd is None else np.asarray(upd, dtype=bool)
    upd = upd & np.isfinite(ts_raw) & np.all(np.isfinite(lv_raw), axis=1)
    if int(np.sum(upd)) < 20:
        return keep, {"active": False, "reason": "insufficient_lv", "n_flagged": 0}
    t_u = ts_raw[upd]
    lv_u = lv_raw[upd]
    order = np.argsort(t_u)
    t_u = t_u[order]
    lv_u = lv_u[order]
    uniq = np.concatenate(([True], np.diff(t_u) > 1e-6))
    t_u = t_u[uniq]
    lv_u = lv_u[uniq]
    lv_g = np.column_stack([np.interp(t_grid, t_u, lv_u[:, j]) for j in range(3)])
    win = max(5, int(round(0.11 / max(dt_s, 1e-4))))
    lv_sm = uniform_filter1d(lv_g, size=win, axis=0, mode="nearest")

    pg = np.asarray(geom["pos_xyz_m"], dtype=np.float64)
    ck = np.asarray(geom["chunk_ok"], dtype=bool) & np.all(np.isfinite(pg), axis=1)
    half = max(2, int(round(0.05 / max(dt_s, 1e-4))))
    dp = np.zeros_like(pg)
    valid_dp = np.zeros(n, dtype=bool)
    if n > 2 * half:
        dp[half:-half] = (pg[2 * half:] - pg[:-2 * half]) / (2.0 * half * dt_s)
        valid_dp[half:-half] = ck[2 * half:] & ck[:-2 * half] & ck[half:-half]

    dv = np.linalg.norm(dp - lv_sm, axis=1)
    dp_n = np.linalg.norm(dp, axis=1)
    lv_n = np.linalg.norm(lv_sm, axis=1)
    raw_bad = valid_dp & (dv > dv_thresh_mps) & (dp_n > (ratio_thresh * lv_n + 0.15))

    # Post-reacquisition window (after chunk_ok False->True edges beyond t > 0.5 s)
    in_reacq = np.zeros(n, dtype=bool)
    if reacq_window_s > 0.0 and n > 1:
        pad_ck = np.concatenate(([True], ck))
        reacq_idx = np.where(~pad_ck[:-1] & pad_ck[1:])[0]
        for r_i in reacq_idx:
            t_r = float(t_grid[r_i])
            if t_r > 0.5:
                in_reacq |= (t_grid >= t_r) & (t_grid <= t_r + reacq_window_s)
    raw_reacq_bad = valid_dp & in_reacq & (dv > dv_thresh_mps)

    def _filter_disp(mask_in: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=bool)
        i = 0
        while i < n:
            if mask_in[i]:
                j = i + 1
                while j < n and mask_in[j]:
                    j += 1
                if float(np.sum(dv[i:j]) * dt_s) >= float(min_disp_m):
                    out[i:j] = True
                i = j
            else:
                i += 1
        return out

    run_ok = _filter_disp(raw_bad) | _filter_disp(raw_reacq_bad)
    if np.any(run_ok):
        pad_n = max(1, int(round(pad_s / max(dt_s, 1e-4))))
        bad = maximum_filter1d(run_ok, size=2 * pad_n + 1, mode="constant", cval=0)
        keep = ~bad
        idx_bad = np.flatnonzero(bad)
        spans = []
        s0 = int(idx_bad[0])
        prev = s0
        for ii in idx_bad[1:]:
            if int(ii) > prev + 1:
                spans.append([round(float(t_grid[s0]), 2), round(float(t_grid[prev]), 2)])
                s0 = int(ii)
            prev = int(ii)
        spans.append([round(float(t_grid[s0]), 2), round(float(t_grid[prev]), 2)])
        return keep, {
            "active": True,
            "n_raw_bad": int(np.sum(raw_bad)),
            "n_reacq_bad": int(np.sum(raw_reacq_bad)),
            "n_flagged": int(np.sum(bad)),
            "spans_s": spans,
        }
    return keep, {
        "active": True,
        "n_raw_bad": int(np.sum(raw_bad)),
        "n_reacq_bad": int(np.sum(raw_reacq_bad)),
        "n_flagged": 0,
        "spans_s": [],
    }


def _pseudo_huber_res(z: float, d: float = _DRIFT_HUBER_D) -> float:
    """Signed strictly convex pseudo-Huber residual: sqrt(2*d^2*(sqrt(1+(z/d)^2)-1))."""
    if abs(z) < 1e-12:
        return 0.0
    u = z / d
    val = math.sqrt(max(0.0, 2.0 * d * d * (math.sqrt(1.0 + u * u) - 1.0)))
    return math.copysign(val, z)


def _clamp_g_box(g: np.ndarray, r_min: float = _G_NORM_MIN_M, r_max: float = _G_NORM_MAX_M) -> np.ndarray:
    n = float(np.linalg.norm(g))
    if not np.isfinite(n) or n < 1e-9:
        return np.array([0.0, 0.0, 0.35], dtype=np.float64)
    if n < r_min:
        return g * (r_min / n)
    if n > r_max:
        return g * (r_max / n)
    return g.copy()


def _irls_weights_and_cost(
    r: np.ndarray,
    loss: str,
    f_scale: float,
    slices: dict[str, tuple[int, int]] | None = None,
) -> tuple[np.ndarray, float]:
    z = (r / f_scale) ** 2
    if loss == "soft_l1":
        sq = np.sqrt(1.0 + z)
        w = 1.0 / sq
        c_vec = (f_scale * f_scale) * (sq - 1.0)
    elif loss == "cauchy":
        w = 1.0 / (1.0 + z)
        c_vec = 0.5 * (f_scale * f_scale) * np.log1p(z)
    else:
        w = np.ones_like(r)
        c_vec = 0.5 * (r * r)
    # Keep all PRIOR_* rows (including Pseudo-Huber drift spline) strictly convex
    # quadratic/Pseudo-Huber MAP priors, never flattened by robust IRLS losses.
    if slices is not None:
        for nm, (rs, re) in slices.items():
            if nm.startswith("PRIOR_"):
                w[rs:re] = 1.0
                c_vec[rs:re] = 0.5 * (r[rs:re] ** 2)
    return w, float(np.sum(c_vec))


def _check_ctrl_rot_usable(R_ctrl: np.ndarray, valid_mask: np.ndarray) -> bool:
    """Verify controller orientation is finite, non-constant, and well-conditioned."""
    idx = np.where(valid_mask)[0]
    if idx.size < _MIN_CLEAN_FRAMES:
        return False
    Rs = R_ctrl[idx]
    if not np.all(np.isfinite(Rs)):
        return False
    # Check determinant sanity and minimum angular variation (frozen controller guard)
    dets = np.linalg.det(Rs[::max(1, idx.size // 200)])
    if np.any(np.abs(dets - 1.0) > 0.15):
        return False
    # Spread of local Z and Y columns in world frame
    z_std = float(np.linalg.norm(np.std(Rs[:, :, 2], axis=0)))
    y_std = float(np.linalg.norm(np.std(Rs[:, :, 1], axis=0)))
    return (z_std > 0.08) or (y_std > 0.08)


def _extract_arm_bones_anchor(
    r8_out: dict[str, Any],
    calibrated_bones_m: dict[str, float] | None,
) -> tuple[dict[str, float], bool]:
    """Return (arm_bones, lock_arm_bones). Zero 1.62 m prior."""
    h_ref = float(r8_out.get("eye_height_m", 0.0))
    if not np.isfinite(h_ref) or h_ref < 0.80:
        h_ref = float(r8_out.get("y_stand_hmd_m", 1.60))
    anc = {
        "shoulders_width": _ARM_RATIOS["shoulders_width"] * h_ref,
        "shoulders_distance": _ARM_RATIOS["shoulders_distance"] * h_ref,
        "shoulders_z": 0.0,
        "upper_arm": _ARM_RATIOS["upper_arm"] * h_ref,
        "lower_arm": _ARM_RATIOS["lower_arm"] * h_ref,
        "c_up_abd": 0.0,
        "c_in_abd": 0.0,
        "c_bk_abd": 0.0,
        "c_up_flx": 0.0,
    }
    if calibrated_bones_m is None:
        return anc, False

    key_aliases = {
        "shoulders_width": ("shouldersWidth", "shoulders_width"),
        "shoulders_distance": ("shouldersDistance", "shoulders_distance"),
        "shoulders_z": ("shouldersZ", "shoulders_z"),
        "upper_arm": ("upperArmLength", "upper_arm", "upperArm"),
        "lower_arm": ("lowerArmLength", "lower_arm", "lowerArm"),
        "c_up_abd": ("cUpAbd", "c_up_abd"),
        "c_in_abd": ("cInAbd", "c_in_abd"),
        "c_bk_abd": ("cBkAbd", "c_bk_abd"),
        "c_up_flx": ("cUpFlx", "c_up_flx"),
    }
    sc_nested = calibrated_bones_m.get("scurve_m") if isinstance(calibrated_bones_m.get("scurve_m"), dict) else {}
    out = dict(anc)
    for dst_k, aliases in key_aliases.items():
        for ak in aliases:
            val_raw = calibrated_bones_m.get(ak, sc_nested.get(ak) if dst_k in _SCURVE_NAMES else None)
            if val_raw is not None and np.isfinite(val_raw):
                val = float(val_raw)
                if dst_k == "shoulders_z" or dst_k in _SCURVE_NAMES or val > 0.0:
                    out[dst_k] = val
                    break
    return out, True


def _apply_ksta_lag_batch(r_ua: np.ndarray, u_cy: np.ndarray, k_sta: float) -> np.ndarray:
    """Vectorized match to live v2 applyArmKstaLagInto (clamped elevation gain)."""
    u_ua = r_ua[:, :, 1]
    if abs(k_sta - 1.0) <= 1e-6:
        return u_ua
    ct = np.clip(np.sum(u_ua * u_cy, axis=1), -1.0, 1.0)
    th_e = np.minimum(3.08, np.arccos(ct) / max(k_sta, 1e-3))
    proj = u_ua - ct[:, None] * u_cy
    pn = np.linalg.norm(proj, axis=1)
    good = pn > 1e-9
    out = u_ua.copy()
    if np.any(good):
        ce = np.cos(th_e[good])[:, None]
        se = (np.sin(th_e[good]) / pn[good])[:, None]
        out[good] = ce * u_cy[good] + se * proj[good]
    return out


def _empty_arm_result(side: str, mode: str, reason: str, wall_s: float = 0.0) -> dict[str, Any]:
    ua_slot, ctrl_slot, _ = _SIDE_SPECS[side]
    return {
        "side": side,
        "ua_slot": ua_slot,
        "ctrl_slot": ctrl_slot,
        "available": False,
        "solved": False,
        "reason": reason,
        "mode": mode,
        "phi_rad": None,
        "phi_deg": None,
        "dy_rad": None,
        "dy_deg": None,
        "dxz_rad": None,
        "drift_knots_t_s": np.zeros(0, dtype=np.float64),
        "drift_rad": np.zeros(0, dtype=np.float64),
        "drift_end_rad": 0.0,
        "g_ctrl_to_el_m": None,
        "g_norm_m": None,
        "g_off_axis_cm": None,
        "u_ua_m": None,
        "upper_arm_m": None,
        "lower_arm_m": None,
        "shoulders_width_m": None,
        "shoulders_width_source": "unavailable",
        "shoulders_width_status": "UNAVAILABLE",
        "shoulders_distance_m": None,
        "shoulders_z_m": None,
        "mount_twist_source": "unavailable",
        "mount_twist_info": {},
        "k_sta": 1.0,
        "cond_number": float("nan"),
        "sv_min": float("nan"),
        "ridge_gated": False,
        "arm_rms_cm": float("nan"),
        "arm_p_ctrl_rms_cm": float("nan"),
        "el_3d_rms_cm": float("nan"),
        "el_axis_rms_cm": float("nan"),
        "cha_rms_mps2": float("nan"),
        "carry_rms_rps": float("nan"),
        "bent_elbow_ok": False,
        "ctrl_rot_usable": False,
        "n_clean_geom": 0,
        "n_clean_cha": 0,
        "pass_log": [],
        "drift_gate": {},
        "residuals": {
            "vector": np.zeros(0, dtype=np.float64),
            "slices": {},
            "channels": {},
        },
        "state_vector": np.zeros(0, dtype=np.float64),
        "state_meta": {},
        "wall_s": float(wall_s),
    }


# ---------------------------------------------------------------------------
# Problem context builder (per side, strictly decoupled from R8)
# ---------------------------------------------------------------------------
def _compute_arm_seg_low_info(ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (seg_low_info (n_seg,), seg_info_frac (n_seg,)) from active arm yaw weights."""
    n_knots = len(ctx["knot_t"])
    if n_knots < 2 or ctx["mG"] == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    n_seg = n_knots - 1
    w_info = ctx["w_bend_G"] ** 2 + ctx["w_carry_G"] ** 2
    if float(np.sum(w_info)) <= 1e-12:
        w_info = ctx["w_G"]
    seg = np.clip(np.searchsorted(ctx["knot_t"], ctx["t_G"], side="right") - 1, 0, n_seg - 1)
    w_seg = np.bincount(seg, weights=w_info, minlength=n_seg)
    tot = float(np.sum(w_seg))
    if tot <= 1e-12:
        return np.ones(n_seg, dtype=bool), np.zeros(n_seg, dtype=np.float64)
    frac = w_seg / tot
    return (frac * n_seg) < _LOW_INFO_REL_FRAC, frac


def _build_arm_context(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    fk: dict[str, Any],
    side: str,
    *,
    calibrated_bones_m: dict[str, float] | None,
    use_laidig_carry: bool,
    use_varpro_grip: bool,
    use_safe_pocket_sta: bool,
    r9_drift_model: str = "linear_short",
    r9_drift_short_max_s: float = _DEFAULT_R9_DRIFT_SHORT_MAX_S,
    r9_drift_rate_prior_dpm: float = _DEFAULT_R9_DRIFT_RATE_PRIOR_DPM,
    segment_mask: dict[str, np.ndarray] | None,
    init_state: dict[str, Any] | None,
    gate_shoulders_distance: bool = False,
    c1a_elbow_plane_mode: str = "off",
    c1a_orth_sigma: float = 0.25,
    c1c_calm_hang_r_stand_ua: bool = True,
    c1c_shared_yaw: bool = True,
    c1d_sig_dz_rad: float | None = None,
    c1d_sig_dx_rad: float | None = None,
    ctrl_fault_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, Any] | str:
    ua_slot, ctrl_slot, sign = _SIDE_SPECS[side]
    r5 = pipe["r5"]
    r6 = pipe["r6"]
    r7 = pipe["r7"]
    pol = pipe.get("polarity", {})
    geom = pipe["copies"]["geom"]
    arm_b = pipe["copies"]["arm_1_5hz"]
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n_grid = len(t_grid)
    dt_s = float(r6["dt_s"])
    # R8 can move the chest reference when the nominal stand was masked.
    # The arm shares its physical yaw epoch, independently of the drift origin.
    stand_meta = r8_out.get("r_stand_meta", {})
    chest_meta = stand_meta.get("per_slot", {}).get("CHEST", {})
    i0 = int(chest_meta.get("yaw_idx", stand_meta.get("i0", r5["stand_anchor"]["i0"])))
    t0_s = float(r5["stand_anchor"]["t0_s"])

    # Presence & quarantine checks
    if "neck" not in fk["joints_m"] or "CHEST" not in fk["R_world"]:
        return "missing_r8_torso_fk"
    if ua_slot not in geom or ctrl_slot not in geom:
        return "missing_sensor_streams"
    if bool(pol.get(ua_slot, {}).get("quarantined", False)):
        return "ua_quarantined"
    if "CHEST" not in r8_out.get("phi_rad", {}):
        return "missing_r8_chest_state"

    sub_arm = r6["subsystems"].get(f"arm_{side}", {})
    if not sub_arm.get("available", False):
        return "r6_arm_unavailable"

    def _seg_ok(key: str) -> np.ndarray:
        if segment_mask is None:
            return np.ones(n_grid, dtype=bool)
        if key in segment_mask:
            arr = np.asarray(segment_mask[key], dtype=bool)
            if arr.shape == (n_grid,):
                return arr
        return np.ones(n_grid, dtype=bool)

    m_geom = r6["band_masks"]["masks"]["geom"]
    m_arm = r6["band_masks"]["masks"]["arm_1_5hz"]
    paired = r6["band_masks"]["paired"]

    # Keep direct positions separate from the slow acceleration filter in FTS.
    cloud = np.asarray(sub_arm["valid_mask"], dtype=bool)
    free_geometry = calibrated_bones_m is None
    if free_geometry:
        radius = int(np.ceil(HALF_WIN_S / dt_s)) + 2
        complete = np.logical_and.reduce([
            geom[key]["chunk_ok"] for key in ("HEAD", "CHEST", ua_slot, ctrl_slot)
        ])
        safe = ~maximum_filter1d(~complete, size=2 * radius + 1, mode="constant", cval=0)
        cloud = cloud | safe

    # Geometry valid mask (40 Hz BW geom, R_so3) - ALL clean 100 Hz frames
    ctrl_cf = (
        np.asarray(ctrl_fault_mask[ctrl_slot], dtype=bool)
        if (ctrl_fault_mask is not None and ctrl_slot in ctrl_fault_mask)
        else np.ones(n_grid, dtype=bool)
    )
    ok_geom = (
        m_geom["HEAD"]["obs_ok"]
        & m_geom["CHEST"]["obs_ok"]
        & m_geom[ua_slot]["obs_ok"]
        & m_geom[ctrl_slot]["obs_ok"]
        & cloud
        & ctrl_cf
        & np.all(np.isfinite(geom[ctrl_slot]["pos_xyz_m"]), axis=1)
        & _seg_ok("HEAD")
        & _seg_ok("CHEST")
        & _seg_ok(ua_slot)
        & _seg_ok(ctrl_slot)
        & _seg_ok(f"ARM_{side}")
    )
    w_arm_raw = np.asarray(sub_arm["w_bal"], dtype=np.float64)
    if free_geometry:
        # Geometric mean of time weighting and inverse pose density in FTS.
        known = w_arm_raw[ok_geom & (w_arm_raw > 0.0)]
        if len(known):
            w_arm_raw = np.sqrt(np.where(w_arm_raw > 0.0, w_arm_raw, float(np.mean(known))))
    w_geom_full = _norm_r6_weights(w_arm_raw, ok_geom, dt_s)
    idx_G = np.where(w_geom_full > 0.0)[0]
    if idx_G.size < _MIN_CLEAN_FRAMES:
        return "insufficient_clean_geom_frames"

    # ChA valid mask (arm_1_5hz, unprojected R_lin'', centered d^2(pos)/dt^2)
    ch_a_pair = np.asarray(paired.get(f"arm_{side}_ch_a_deriv_ok", np.zeros(n_grid, dtype=bool)), dtype=bool)
    ok_cha_full = (
        ch_a_pair
        & m_arm["HEAD"]["deriv_ok"]
        & m_arm["CHEST"]["deriv_ok"]
        & ok_geom
        & np.all(np.isfinite(arm_b[ctrl_slot]["lin_acc"]), axis=1)
        & np.all(np.isfinite(arm_b[ua_slot]["lin_acc"]), axis=1)
        & np.all(np.isfinite(arm_b["HEAD"]["lin_acc"]), axis=1)
    )
    ok_cha_G = ok_cha_full[idx_G]

    # Guard reacquired optical packets near a broken stream or rejected ARM bout (223204 hygiene).
    adjacent = None
    arm_ok = _seg_ok(f"ARM_{side}")
    if free_geometry and not np.all(arm_ok):
        edge = ~arm_ok | ~m_geom[ctrl_slot]["obs_ok"]
        tail = int(r6["band_masks"]["tail_info"]["arm_1_5hz"]["tail_n"])
        adjacent = maximum_filter1d(edge, size=2 * tail + 1)[idx_G]

    # Controller rotation usability (geom 40 Hz BW)
    R_ctrl_G = np.asarray(geom[ctrl_slot]["R_so3"], dtype=np.float64)[idx_G]
    ctrl_rot_usable = _check_ctrl_rot_usable(np.asarray(geom[ctrl_slot]["R_so3"], dtype=np.float64), ok_geom)

    # Bones & mode
    anc_bones, lock_bones = _extract_arm_bones_anchor(r8_out, calibrated_bones_m)
    mode = "auto_mount" if lock_bones else "fts"
    r8_bones = r8_out["bones_m"]
    l_head_r8 = float(r8_bones["headShift"])
    l_neck_r8 = float(r8_bones["neckLength"])
    psi0 = float(r8_out["psi_body0_rad"])

    # R_stand for UA & CHEST
    R_ua_geom_all = np.asarray(geom[ua_slot]["R_so3"], dtype=np.float64)
    R_stand_ch = np.asarray(r8_out["state_meta"]["R_stand"]["CHEST"], dtype=np.float64)
    # World angular velocities from R_so3 ONLY (zero SteamVR ang_vel!)
    w_ua_all = _compute_world_omega_from_so3(R_ua_geom_all, np.asarray(geom[ua_slot]["chunk_ok"], dtype=bool), dt_s)
    ok_yaw = (
        m_geom[ua_slot]["obs_ok"] & np.all(np.isfinite(R_ua_geom_all), axis=(1, 2))
        & _seg_ok(ua_slot) & _seg_ok("REFERENCE_" + ua_slot)
        & m_geom["CHEST"]["obs_ok"] & _seg_ok("REFERENCE_CHEST")
    )
    yaw_ref = int(i0)
    if not (0 <= i0 < n_grid and ok_yaw[i0]):
        valid = np.flatnonzero(ok_yaw)
        if not valid.size:
            return "no_shared_arm_yaw_reference"
        i0 = int(valid[np.argmin(np.abs(valid - i0))])
    r_stand_ua_meta: dict[str, Any] = {"tier": "legacy_i0", "chosen_idx": int(i0)}
    if c1c_calm_hang_r_stand_ua:
        p_nk_all = np.asarray(fk["joints_m"]["neck"], dtype=np.float64)
        p_ct_all = np.asarray(geom[ctrl_slot]["pos_xyz_m"], dtype=np.float64)
        rel_y_all = p_ct_all[:, 1] - p_nk_all[:, 1]
        w_ua_dps_all = np.degrees(np.linalg.norm(w_ua_all, axis=1))
        ok_hang = np.asarray(m_geom[ua_slot]["obs_ok"], dtype=bool) & np.asarray(m_geom[ctrl_slot]["obs_ok"], dtype=bool) & ctrl_cf & _seg_ok(ua_slot) & _seg_ok(ctrl_slot)
        R_stand_ua, r_stand_ua_meta = _get_r_stand_ua_calm_hang(
            R_ua_geom_all,
            ok_hang,
            w_ua_dps_all,
            rel_y_all,
            i0,
            ok_i0=ok_yaw,
            shared_yaw=bool(c1c_shared_yaw),
        )
    else:
        R_stand_ua = _get_r_stand_single(R_ua_geom_all, ok_yaw, i0)

    # A missing arm sample can put the nearest valid tick across a turn.
    # Transport its heading back with the measured chest rotation, retaining tilt.
    if yaw_ref != i0 and (c1c_shared_yaw or not c1c_calm_hang_r_stand_ua):
        if not (
            0 <= yaw_ref < n_grid
            and m_geom["CHEST"]["obs_ok"][yaw_ref]
            and _seg_ok("REFERENCE_CHEST")[yaw_ref]
        ):
            return "undefined_arm_yaw_transport"
        chest = fk["R_world"]["CHEST"]
        if not (np.all(np.isfinite(chest[i0])) and np.all(np.isfinite(chest[yaw_ref]))):
            return "undefined_arm_yaw_transport"
        turn = chest[i0] @ chest[yaw_ref].T
        a, b = turn[0, 2] - turn[2, 0], turn[0, 0] + turn[2, 2]
        if not np.isfinite(a + b) or math.hypot(a, b) <= np.finfo(float).eps:
            return "undefined_arm_yaw_transport"
        R_stand_ua = _rot_y_mat(-math.atan2(a, b)) @ R_stand_ua
    r_stand_ua_meta["yaw_reference_idx"] = yaw_ref

    # Stand-relative UA rotation on idx_G
    rt_ua_G = np.einsum("tij,kj->tik", R_ua_geom_all[idx_G], R_stand_ua)

    # World chest trajectory from R8 compute_body_fk (curved-spine chest-Y delta exact match)
    p_neck_G = np.asarray(fk["joints_m"]["neck"], dtype=np.float64)[idx_G]
    R_ch_G = np.asarray(fk["R_world"]["CHEST"], dtype=np.float64)[idx_G]
    R_hmd_G = np.asarray(fk["R_hmd"], dtype=np.float64)[idx_G]
    R_hp_G = np.asarray(fk["R_world"].get("HIP", fk["R_world"]["CHEST"]), dtype=np.float64)[idx_G]
    R_wa_G = np.asarray(fk["R_world"].get("WAIST_EFF", fk["R_world"]["CHEST"]), dtype=np.float64)[idx_G]
    _, d_ch_G, _ = _curved_spine_deltas_rad(R_hmd_G, R_hp_G, R_wa_G, R_ch_G, 1.0)
    u_ch_y_G = R_ch_G[:, :, 1] * np.cos(d_ch_G)[:, None] + R_ch_G[:, :, 2] * np.sin(d_ch_G)[:, None]
    u_ch_x_G = R_ch_G[:, :, 0]
    u_ch_z_raw = np.cross(u_ch_x_G, u_ch_y_G)
    u_ch_z_G = u_ch_z_raw / np.maximum(np.linalg.norm(u_ch_z_raw, axis=1, keepdims=True), 1e-12)

    # Controller geom positions (40 Hz BW)
    p_ctrl_G = np.asarray(geom[ctrl_slot]["pos_xyz_m"], dtype=np.float64)[idx_G]

    # World angular velocities from R_so3 ONLY (zero SteamVR ang_vel!) - w_ua_all computed above
    w_ctrl_all = _compute_world_omega_from_so3(
        np.asarray(geom[ctrl_slot]["R_so3"], dtype=np.float64),
        np.asarray(geom[ctrl_slot]["chunk_ok"], dtype=bool),
        dt_s,
    )
    w_ua_G = w_ua_all[idx_G]
    w_ctrl_G = w_ctrl_all[idx_G]
    ok_omega_G = m_geom[ua_slot]["deriv_ok"][idx_G] & m_geom[ctrl_slot]["deriv_ok"][idx_G] & ctrl_rot_usable

    # ChA kinematics on arm_1_5hz (unprojected R_lin'' and centered d^2(pos)/dt^2)
    # ZERO SteamVR velocity!
    K_hmd_15 = d2_uniform_chunked(
        np.asarray(arm_b["HEAD"]["R_lin"], dtype=np.float64),
        np.asarray(arm_b["HEAD"]["chunk_ok"], dtype=bool),
        dt=dt_s,
    )[idx_G]
    a_hmd_15 = np.asarray(arm_b["HEAD"]["lin_acc"], dtype=np.float64)[idx_G]
    a_neck_15 = a_hmd_15 + K_hmd_15 @ np.array([0.0, -l_neck_r8, l_head_r8], dtype=np.float64)

    K_ch_raw = d2_uniform_chunked(
        np.asarray(arm_b["CHEST"]["R_lin"], dtype=np.float64),
        np.asarray(arm_b["CHEST"]["chunk_ok"], dtype=bool),
        dt=dt_s,
    )[idx_G]
    Kt_ch_15 = np.einsum("tij,kj->tik", K_ch_raw, R_stand_ch)
    phi_ch = float(r8_out["phi_rad"]["CHEST"])
    dy_ch = float(r8_out["dy_rad"]["CHEST"])
    dx_ch, dz_ch = [float(v) for v in r8_out["dxz_rad"]["CHEST"]]
    r_right_ch = _rot_y_mat(psi0 + dy_ch - phi_ch) @ _so3_exp_dxz(dx_ch, dz_ch)
    knot_t_r8 = np.asarray(r8_out["drift_knots_t_s"], dtype=np.float64)
    dpsi_ch_G = np.interp(t_grid[idx_G], knot_t_r8, r8_out["drift_rad"]["CHEST"]) if knot_t_r8.size > 0 else np.zeros(idx_G.size)
    ang_ch_15 = phi_ch - dpsi_ch_G
    # Precompute K_ch_world_15 = R_y(ang_ch_15) @ Kt_ch_15 @ r_right_ch so shoulder offset is linear in (w_sh, d_sh)
    K_ch_w_15 = np.einsum("tij,jk->tik", _rot_y_mat_batch(ang_ch_15, Kt_ch_15), r_right_ch)

    K_ua_raw = d2_uniform_chunked(
        np.asarray(arm_b[ua_slot]["R_lin"], dtype=np.float64),
        np.asarray(arm_b[ua_slot]["chunk_ok"], dtype=bool),
        dt=dt_s,
    )[idx_G]
    Kt_ua_15 = np.einsum("tij,kj->tik", K_ua_raw, R_stand_ua)
    a_ctrl_15 = np.asarray(arm_b[ctrl_slot]["lin_acc"], dtype=np.float64)[idx_G]
    K_ctrl_15 = d2_uniform_chunked(
        np.asarray(arm_b[ctrl_slot]["R_lin"], dtype=np.float64),
        np.asarray(arm_b[ctrl_slot]["chunk_ok"], dtype=bool),
        dt=dt_s,
    )[idx_G]

    # D2a chest-tilt squat attenuation (30..60 deg -> 1.0..0.20)
    ch_tilt_deg = np.degrees(np.arccos(np.clip(R_ch_G[:, 1, 1], -1.0, 1.0)))
    w_sq_G = 1.0 - 0.80 * _smoothstep((ch_tilt_deg - 30.0) / 30.0)

    t_G = t_grid[idx_G]
    w_G_nosq = w_geom_full[idx_G]
    w_G = w_G_nosq * w_sq_G
    fixed_loss = (init_state or {}).get("recovery_excluded_grid")
    if adjacent is not None and fixed_loss is not None:
        lost = np.isin(idx_G, fixed_loss)
        w_G = np.where(lost, 0.0, w_G)
        ok_cha_G = ok_cha_G & ~lost
        adjacent = None
    sqrt_wG = np.sqrt(np.maximum(w_G, 0.0))
    sqrt_wG_nosq = np.sqrt(np.maximum(w_G_nosq, 0.0))

    # Drift model: linear_short (1-DOF rate anchored at t0_s for T <= max_s),
    # spline_t0 (spline strictly anchored at t0_s with L2 rate/curvature prior),
    # spline_old (legacy Pseudo-Huber), or zero.
    if r9_drift_model not in _VALID_R9_DRIFT_MODELS:
        raise ValueError(f"Unknown r9_drift_model: {r9_drift_model!r}")
    t_obs0 = float(t_G[0])
    t_obs1 = float(t_G[-1])
    dur_s = max(0.0, t_obs1 - t_obs0)
    if r9_drift_model == "zero":
        eff_drift_mode = "zero"
    elif r9_drift_model == "linear_short":
        eff_drift_mode = "linear" if dur_s <= float(r9_drift_short_max_s) else "spline_t0"
    else:
        eff_drift_mode = r9_drift_model

    t_ref_drift = float(np.clip(t0_s, t_obs0, t_obs1))
    b_ref_drift = np.zeros(0, dtype=np.float64)
    if eff_drift_mode == "zero":
        knot_t = np.array([t_obs0, t_obs1], dtype=np.float64) if t_obs1 > t_obs0 else np.array([t_obs0], dtype=np.float64)
        fixed_k = 0
        free_cols = np.zeros(0, dtype=np.int64)
        b_G = np.zeros((t_G.size, 0), dtype=np.float64)
    elif eff_drift_mode == "linear":
        knot_t = np.array([min(t_obs0, t0_s), max(t_obs1, t0_s)], dtype=np.float64)
        fixed_k = 0
        free_cols = np.array([0], dtype=np.int64)
        b_G = (t_G - t0_s)[:, None]
    elif eff_drift_mode == "spline_t0":
        n_knots = int(np.clip(round(dur_s / _DEFAULT_R9_DRIFT_KNOT_SPACING_S) + 1, 2, _DEFAULT_R9_DRIFT_KNOT_MAX))
        knot_t = np.linspace(t_obs0, t_obs1, n_knots) if n_knots > 1 else np.array([t_obs0])
        fixed_k = int(np.argmin(np.abs(knot_t - t_ref_drift)))
        b_G_raw, free_cols = _build_spline_basis(t_G, knot_t, fixed_k)
        b_ref_mat, _ = _build_spline_basis(np.array([t_ref_drift], dtype=np.float64), knot_t, fixed_k)
        b_ref_drift = b_ref_mat[0].copy()
        b_G = b_G_raw - b_ref_mat
    else:
        n_knots = int(np.clip(round(dur_s / _DEFAULT_R9_DRIFT_KNOT_SPACING_S) + 1, 2, _DEFAULT_R9_DRIFT_KNOT_MAX))
        knot_t = np.linspace(t_obs0, t_obs1, n_knots) if n_knots > 1 else np.array([t_obs0])
        fixed_k = int(np.argmin(np.abs(knot_t - t0_s)))
        b_G, free_cols = _build_spline_basis(t_G, knot_t, fixed_k)
    n_free_k = len(free_cols)

    # State vector layout (clean, contiguous, deterministic for R10/R11/R12)
    # [phi, dy, dx, dz, (l_ua, w_sh, d_sh, k_sta, s_z if FTS), (gx, gy, gz if varpro_grip), drift_free...]
    im: dict[str, int] = {}
    ptr = 0
    im["phi"] = ptr; ptr += 1
    im["dy"] = ptr; ptr += 1
    im["dx"] = ptr; ptr += 1
    im["dz"] = ptr; ptr += 1
    if not lock_bones:
        im["l_ua"] = ptr; ptr += 1
        im["w_sh"] = ptr; ptr += 1
        im["d_sh"] = ptr; ptr += 1
        im["k_sta"] = ptr; ptr += 1
        im["s_z"] = ptr; ptr += 1
        for sc_nm in _SCURVE_NAMES:
            im[sc_nm] = ptr; ptr += 1
    else:
        im["l_ua"] = -1
        im["w_sh"] = -1
        im["d_sh"] = -1
        im["k_sta"] = -1
        im["s_z"] = -1
        for sc_nm in _SCURVE_NAMES:
            im[sc_nm] = -1
    if use_varpro_grip and ctrl_rot_usable:
        im["g_start"] = ptr; ptr += 3
    else:
        im["g_start"] = -1
    im["drift_start"] = ptr
    ptr += n_free_k
    im["drift_end"] = ptr
    n_params = ptr

    # Bounds (w_sh uses wide physical box so eye-height ratio serves ONLY as x0!)
    lb = np.full(n_params, -1e6, dtype=np.float64)
    ub = np.full(n_params, +1e6, dtype=np.float64)
    lb[im["dx"]] = -0.35; ub[im["dx"]] = +0.35
    lb[im["dz"]] = -0.45; ub[im["dz"]] = +0.45
    if not lock_bones:
        lb[im["l_ua"]] = 0.16; ub[im["l_ua"]] = 0.44
        lb[im["w_sh"]] = _W_SH_BOUNDS_M[0]
        ub[im["w_sh"]] = _W_SH_BOUNDS_M[1]
        if gate_shoulders_distance:
            lb[im["d_sh"]] = anc_bones["shoulders_distance"] - 1e-6
            ub[im["d_sh"]] = anc_bones["shoulders_distance"] + 1e-6
        else:
            lb[im["d_sh"]] = max(0.01, 0.35 * anc_bones["shoulders_distance"])
            ub[im["d_sh"]] = min(0.22, 2.20 * anc_bones["shoulders_distance"])
        lb[im["k_sta"]] = _ARM_KSTA_LB
        ub[im["k_sta"]] = _ARM_KSTA_UB
        lb[im["s_z"]] = _S_Z_BOUNDS_M[0]
        ub[im["s_z"]] = _S_Z_BOUNDS_M[1]
        for sc_nm in _SCURVE_NAMES:
            lo_sc, hi_sc = _SCURVE_BOUNDS_M[sc_nm]
            lb[im[sc_nm]] = lo_sc
            ub[im[sc_nm]] = hi_sc
    if im["g_start"] >= 0:
        gs = im["g_start"]
        lb[gs:gs + 3] = -_G_NORM_MAX_M
        ub[gs:gs + 3] = +_G_NORM_MAX_M

    if eff_drift_mode == "linear":
        lim_r = min(0.5, max(0.005, 10.0 * float(r9_drift_rate_prior_dpm) / 60.0)) * _DEG2RAD
        lb[im["drift_start"]] = -lim_r
        ub[im["drift_start"]] = +lim_r
    elif eff_drift_mode == "spline_t0":
        for c, k_idx in enumerate(free_cols):
            dt_k = abs(float(knot_t[k_idx]) - t_ref_drift)
            lim_d = min(_DRIFT_BOUND_RAD, (12.0 + 18.0 * (dt_k / 60.0)) * _DEG2RAD)
            lb[im["drift_start"] + c] = -lim_d
            ub[im["drift_start"] + c] = +lim_d
    elif n_free_k > 0:
        t_fixed = float(knot_t[fixed_k])
        for c, k_idx in enumerate(free_cols):
            dt_k = abs(float(knot_t[k_idx]) - t_fixed)
            lim_d = min(_DRIFT_BOUND_RAD, (12.0 + 18.0 * (dt_k / 60.0)) * _DEG2RAD)
            lb[im["drift_start"] + c] = -lim_d
            ub[im["drift_start"] + c] = +lim_d

    # Effective flags
    eff_varpro_grip = bool(use_varpro_grip and ctrl_rot_usable)
    eff_laidig_carry = bool(use_laidig_carry and ctrl_rot_usable and np.any(ok_omega_G))

    ctx: dict[str, Any] = {
        "side": side,
        "ua_slot": ua_slot,
        "ctrl_slot": ctrl_slot,
        "sign": sign,
        "mode": mode,
        "lock_bones": lock_bones,
        "anc_bones": anc_bones,
        "psi0": psi0,
        "dt_s": dt_s,
        "t0_s": t0_s,
        "t_G": t_G,
        "mG": int(idx_G.size),
        "idx_G": idx_G,
        "R_stand_ua": R_stand_ua,
        "R_ua_raw_G": R_ua_geom_all[idx_G],
        "rt_ua_G": rt_ua_G,
        "p_neck_G": p_neck_G,
        "R_ch_G": R_ch_G,
        "u_ch_x_G": u_ch_x_G,
        "u_ch_y_G": u_ch_y_G,
        "u_ch_z_G": u_ch_z_G,
        "p_ctrl_G": p_ctrl_G,
        "R_ctrl_G": R_ctrl_G,
        "w_ua_G": w_ua_G,
        "w_ctrl_G": w_ctrl_G,
        "ok_omega_G": ok_omega_G,
        "ok_cha_G": ok_cha_G,
        "recovery_edge": adjacent,
        "original_arm_weight": None if adjacent is None else w_G.copy(),
        "original_cha_ok": None if adjacent is None else ok_cha_G.copy(),
        "n_clean_geom": int(np.count_nonzero(w_G > 0.0)),
        "n_clean_cha": int(np.sum(ok_cha_G)),
        "a_neck_15": a_neck_15,
        "K_ch_w_15": K_ch_w_15,
        "Kt_ua_15": Kt_ua_15,
        "a_ctrl_15": a_ctrl_15,
        "K_ctrl_15": K_ctrl_15,
        "w_sq_G": w_sq_G,
        "w_G": w_G,
        "sqrt_wG": sqrt_wG,
        "sqrt_wG_nosq": sqrt_wG_nosq,
        "pos_scale": 1.0,
        "knot_t": knot_t,
        "fixed_k": fixed_k,
        "free_cols": free_cols,
        "n_free_k": n_free_k,
        "eff_drift_mode": eff_drift_mode,
        "t_ref_drift": t_ref_drift,
        "b_ref_drift": b_ref_drift,
        "r9_drift_model": str(r9_drift_model),
        "r9_drift_short_max_s": float(r9_drift_short_max_s),
        "r9_drift_rate_prior_dpm": float(r9_drift_rate_prior_dpm),
        "seg_low_info": np.zeros(max(0, len(knot_t) - 1), dtype=bool),
        "seg_info_frac": np.zeros(max(0, len(knot_t) - 1), dtype=np.float64),
        "b_G": b_G,
        "dur_s": dur_s,
        "idx_map": im,
        "n_params": n_params,
        "lb": lb,
        "ub": ub,
        "ctrl_rot_usable": ctrl_rot_usable,
        "use_laidig_carry": eff_laidig_carry,
        "use_varpro_grip": eff_varpro_grip,
        "use_safe_pocket_sta": bool(use_safe_pocket_sta),
        "gate_shoulders_distance": bool(gate_shoulders_distance),
        "phi_r7_init": float(r7.get("phi_init_rad", {}).get(ua_slot, 0.0)),
        # Frozen outer-loop weights (refreshed strictly outside LM)
        "w_elev_G": np.ones(idx_G.size, dtype=np.float64),
        "w_bend_G": np.zeros(idx_G.size, dtype=np.float64),
        "w_c1a_G": np.zeros(idx_G.size, dtype=np.float64),
        "w_sta_G": np.ones(idx_G.size, dtype=np.float64),
        "w_carry_G": np.zeros(idx_G.size, dtype=np.float64),
        "inv_sig_carry_G": np.full(idx_G.size, 1.0 / _SIG_CARRY_BASE_RPS, dtype=np.float64),
        "g_varpro_fixed": np.array([0.0, 0.0, 0.35], dtype=np.float64),
        "shoulder_evidence": pipe.get("_shoulder_evidence"),
        "c1a_elbow_plane_mode": str(c1a_elbow_plane_mode),
        "c1a_orth_sigma": float(c1a_orth_sigma),
        "c1c_calm_hang_r_stand_ua": bool(c1c_calm_hang_r_stand_ua),
        "r_stand_ua_meta": r_stand_ua_meta,
        "mount_twist_source": (
            "calm_hang_fallback"
            if str(r_stand_ua_meta.get("tier", "fallback_i0")) not in ("fallback_i0", "legacy_i0")
            else "single_tick_fallback"
        ),
        "mount_twist_info": {},
        "m2_dy_rad": None,
        "sig_dx_rad": _SIG_DX_RAD if c1d_sig_dx_rad is None else float(c1d_sig_dx_rad),
        "sig_dz_rad": _SIG_DZ_RAD if c1d_sig_dz_rad is None else float(c1d_sig_dz_rad),
    }

    # Initialize x0 (from SCoRE / 36-pt search or init_state hook for R11)
    ctx["scurve_imu_gls"] = _prepare_scurve_imu_gls(ctx)
    ctx["x0"] = _initialize_arm_state(ctx, init_state)
    ctx["scurve_obs_ok"] = {"abd": not lock_bones, "flx": not lock_bones}
    return ctx


def _prepare_scurve_imu_gls(
    ctx: dict[str, Any],
) -> tuple[list[int], np.ndarray, np.ndarray] | None:
    """Precompute half-weighted GLS inverse-sqrt operator for matched-filter IMU S-curve.

    Returns (active_idx, L_sc_half, c_hat_vec) where L_sc_half uses sqrt(0.5) per side so
    L + R sum to exact 1x GLS propagation from the Bartlett/ACF-scaled BCLS covariance.
    """
    im = ctx["idx_map"]
    if ctx["lock_bones"] or im.get("c_up_abd", -1) < 0:
        return None
    evidence = ctx.get("shoulder_evidence")
    imu_sc = evidence.get("scurve_obs") if isinstance(evidence, dict) else None
    if not isinstance(imu_sc, dict):
        return None
    act_raw = imu_sc.get("sc_active_idx")
    cov_full = imu_sc.get("cov_sc")
    c_hat_map = imu_sc.get("c_hat_m")
    if not act_raw or cov_full is None or not isinstance(c_hat_map, dict):
        return None
    act_idx = [int(i) for i in act_raw if 0 <= int(i) < len(_SCURVE_NAMES)]
    if not act_idx:
        return None
    cov_arr = np.asarray(cov_full, dtype=np.float64)
    if cov_arr.shape != (4, 4):
        return None
    cov_sub = cov_arr[np.ix_(act_idx, act_idx)].copy()
    if not np.all(np.isfinite(cov_sub)):
        return None
    cov_sub = 0.5 * (cov_sub + cov_sub.T)
    ev, evec = np.linalg.eigh(cov_sub)
    if not (np.all(np.isfinite(ev)) and np.all(np.isfinite(evec))):
        return None
    ev = np.maximum(ev, _SCURVE_COV_EIG_FLOOR_M2)
    dt_sc = float(imu_sc.get("dt_s", ctx.get("dt_s", 0.01)))
    corr_s = float(imu_sc.get("corr_s", _EFF_CORR_TIME_S))
    corr_scale = math.sqrt(max(corr_s / max(dt_sc, 1e-4), 1.0))
    L_sc = (evec @ np.diag(1.0 / np.sqrt(ev)) @ evec.T) * corr_scale
    L_sc_half = math.sqrt(0.5) * L_sc
    c_hat_vec = np.array([float(c_hat_map[_SCURVE_NAMES[i]]) for i in act_idx], dtype=np.float64)
    if not (np.all(np.isfinite(L_sc_half)) and np.all(np.isfinite(c_hat_vec))):
        return None
    return act_idx, L_sc_half, c_hat_vec


def _gate_unexcited_scurve(
    ctx: dict[str, Any],
    x_ref: np.ndarray,
    *,
    base_lb: np.ndarray | None = None,
    base_ub: np.ndarray | None = None,
) -> dict[str, bool]:
    """Hold unexcited directional S-curve components at 0.0 (zero bound-slamming).

    Evaluated after Pass-1 azimuth/hinge-twist alignment so forward raises are never
    misclassified as side abduction.
    """
    im = ctx["idx_map"]
    if ctx["lock_bones"] or im.get("c_up_abd", -1) < 0:
        return {"abd": False, "flx": False}
    phi, dy, dx, dz, _, _, _, k_sta, _ = _unpack_arm_params(ctx, x_ref)
    r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
    dpsi = _eval_drift(ctx, x_ref)
    ang = phi - dpsi
    r_ua = _rot_y_mat_batch(ang, ctx["rt_ua_G"] @ r_right)
    u_ua_lag = _apply_ksta_lag_batch(r_ua, ctx["u_ch_y_G"], k_sta)
    d_dn = -u_ua_lag
    sgn = ctx["sign"]
    d_lat = sgn * np.sum(d_dn * ctx["u_ch_x_G"], axis=1)
    d_up = np.sum(d_dn * ctx["u_ch_y_G"], axis=1)
    d_bk = np.sum(d_dn * ctx["u_ch_z_G"], axis=1)
    elev_deg = np.degrees(np.arccos(np.clip(-d_up, -1.0, 1.0)))
    s_el = np.clip(1.0 + d_up, 0.0, 2.0)  # 1 - cos(elev_ch), smooth from 0 deg
    h2 = np.maximum(d_lat * d_lat + d_bk * d_bk, 1e-6)
    f_abd = np.where(d_lat > 0.0, (d_lat * d_lat) / h2, 0.0)
    f_flx = np.where(d_bk < 0.0, (d_bk * d_bk) / h2, 0.0)
    ok = np.asarray(ctx["ok_cha_G"], dtype=bool)
    dt_g = float(np.median(np.diff(ctx["t_G"]))) if len(ctx["t_G"]) > 1 else 0.02
    e_abd_s = float(np.sum((s_el[ok] * f_abd[ok]) ** 2)) * dt_g
    e_flx_s = float(np.sum((s_el[ok] * f_flx[ok]) ** 2)) * dt_g
    n_abd_60 = int(np.sum(ok & (elev_deg >= 60.0) & (f_abd >= 0.5)))
    n_flx_60 = int(np.sum(ok & (elev_deg >= 60.0) & (f_flx >= 0.5)))
    evidence = ctx.get("shoulder_evidence")
    imu_sc = evidence.get("scurve_obs") if isinstance(evidence, dict) else None
    if isinstance(imu_sc, dict):
        abd_ok = (n_abd_60 >= _SCURVE_MIN_FRAMES_60) and bool(imu_sc.get("abd_active", False))
        flx_ok = (n_flx_60 >= _SCURVE_MIN_FRAMES_60) and bool(imu_sc.get("flx_active", False))
    else:
        abd_ok = (e_abd_s >= _SCURVE_MIN_EXCIT_S) and (n_abd_60 >= _SCURVE_MIN_FRAMES_60)
        flx_ok = (e_flx_s >= _SCURVE_MIN_EXCIT_S) and (n_flx_60 >= _SCURVE_MIN_FRAMES_60)
    for sc_nm in _SCURVE_NAMES:
        j = im[sc_nm]
        active = abd_ok if sc_nm != "c_up_flx" else flx_ok
        lo_v, hi_v = _SCURVE_BOUNDS_M[sc_nm] if active else (0.0, 0.0)
        ctx["lb"][j] = lo_v
        ctx["ub"][j] = hi_v
        if base_lb is not None:
            base_lb[j] = lo_v
        if base_ub is not None:
            base_ub[j] = hi_v
        if not active:
            x_ref[j] = 0.0
    return {"abd": bool(abd_ok), "flx": bool(flx_ok)}


# ---------------------------------------------------------------------------
# Unpacking & SCoRE linear initialization
# ---------------------------------------------------------------------------
def _unpack_arm_params(ctx: dict[str, Any], x: np.ndarray) -> tuple[float, float, float, float, float, float, float, float, np.ndarray]:
    im = ctx["idx_map"]
    phi = float(x[im["phi"]])
    dy = float(x[im["dy"]])
    dx = float(x[im["dx"]])
    dz = float(x[im["dz"]])
    if ctx["lock_bones"]:
        ab = ctx["anc_bones"]
        l_ua = float(ab["upper_arm"])
        w_sh = float(ab["shoulders_width"])
        d_sh = float(ab["shoulders_distance"])
        k_sta = 1.0
    else:
        l_ua = float(x[im["l_ua"]])
        w_sh = float(x[im["w_sh"]])
        d_sh = float(x[im["d_sh"]])
        k_sta = float(x[im["k_sta"]])
    if im["g_start"] >= 0:
        gs = im["g_start"]
        g = x[gs:gs + 3].copy()
    else:
        g = ctx["g_varpro_fixed"].copy()
    return phi, dy, dx, dz, l_ua, w_sh, d_sh, k_sta, g


def _get_s_z(ctx: dict[str, Any], x: np.ndarray) -> float:
    if ctx["lock_bones"] or ctx["idx_map"].get("s_z", -1) < 0:
        return float(ctx["anc_bones"].get("shoulders_z", 0.0))
    return float(x[ctx["idx_map"]["s_z"]])


def _unpack_scurve_params(ctx: dict[str, Any], x: np.ndarray) -> tuple[float, float, float, float]:
    im = ctx["idx_map"]
    if ctx["lock_bones"] or im.get("c_up_abd", -1) < 0:
        ab = ctx["anc_bones"]
        return (
            float(ab.get("c_up_abd", 0.0)),
            float(ab.get("c_in_abd", 0.0)),
            float(ab.get("c_bk_abd", 0.0)),
            float(ab.get("c_up_flx", 0.0)),
        )
    return (
        float(x[im["c_up_abd"]]),
        float(x[im["c_in_abd"]]),
        float(x[im["c_bk_abd"]]),
        float(x[im["c_up_flx"]]),
    )


def _eval_scurve_delta(
    ctx: dict[str, Any],
    u_ua: np.ndarray,
    c_up_abd: float,
    c_in_abd: float,
    c_bk_abd: float,
    c_up_flx: float,
) -> np.ndarray:
    """Smooth directional scapulohumeral offset in world frame (1 - cos(elev_ch) from 0 deg)."""
    if (
        abs(c_up_abd) <= 1e-12
        and abs(c_in_abd) <= 1e-12
        and abs(c_bk_abd) <= 1e-12
        and abs(c_up_flx) <= 1e-12
    ):
        return np.zeros_like(u_ua)
    d_dn = -u_ua
    sgn = ctx["sign"]
    d_lat = sgn * np.sum(d_dn * ctx["u_ch_x_G"], axis=1)
    d_up = np.sum(d_dn * ctx["u_ch_y_G"], axis=1)
    d_bk = np.sum(d_dn * ctx["u_ch_z_G"], axis=1)
    s_el = np.clip(1.0 + d_up, 0.0, 2.0)  # 1 - cos(elev_ch), where cos(elev_ch) = -d_up
    h2 = np.maximum(d_lat * d_lat + d_bk * d_bk, 1e-6)
    f_abd = np.where(d_lat > 0.0, (d_lat * d_lat) / h2, 0.0)
    f_flx = np.where(d_bk < 0.0, (d_bk * d_bk) / h2, 0.0)
    off_x = -sgn * s_el * f_abd * c_in_abd
    off_y = s_el * (f_abd * c_up_abd + f_flx * c_up_flx)
    off_z = s_el * f_abd * c_bk_abd
    return off_x[:, None] * ctx["u_ch_x_G"] + off_y[:, None] * ctx["u_ch_y_G"] + off_z[:, None] * ctx["u_ch_z_G"]


def _eval_drift(ctx: dict[str, Any], x: np.ndarray) -> np.ndarray:
    n_fk = ctx["n_free_k"]
    if n_fk == 0:
        return np.zeros(ctx["mG"], dtype=np.float64)
    st = ctx["idx_map"]["drift_start"]
    return ctx["b_G"] @ x[st:st + n_fk]


def _solve_score_g_linear(
    ctx: dict[str, Any],
    p_el_sh: np.ndarray,
    a_el_sh: np.ndarray,
    *,
    use_accel: bool = True,
) -> np.ndarray:
    """Linear rigid-body SCoRE + ChA accel complementarity solve for g in controller local frame.

    Solves min_g sum_t w_t * ||(p_ctrl + R_ctrl @ g) - p_el_sh||^2 / sig_pos^2
                + sum_t w_t * ||(a_ctrl + K_ctrl @ g) - a_el_sh||^2 / sig_acc^2
    with gentle isotropic ridge and clamping to ||g|| in [0.18, 0.50] m.
    """
    mG = ctx["mG"]
    w = ctx["w_G"]
    # Position block: R_ctrl @ g = p_el_sh - p_ctrl
    sp = np.sqrt(np.maximum(w, 0.0)) / 0.040
    Ap = ctx["R_ctrl_G"] * sp[:, None, None]
    bp = (p_el_sh - ctx["p_ctrl_G"]) * sp[:, None]
    Ap2 = Ap.reshape(mG * 3, 3)
    bp2 = bp.reshape(mG * 3)
    H = Ap2.T @ Ap2 + 1e-3 * np.eye(3)
    rhs = Ap2.T @ bp2

    if use_accel and ctx["n_clean_cha"] >= 10:
        # Acceleration block on arm_1_5hz (unprojected R_lin'' & centered d^2(pos)/dt^2)
        sa = np.where(ctx["ok_cha_G"], np.sqrt(np.maximum(w, 0.0)) / _SIG_CHA_MPS2, 0.0)
        Aa = ctx["K_ctrl_15"] * sa[:, None, None]
        ba = (a_el_sh - ctx["a_ctrl_15"]) * sa[:, None]
        Aa2 = Aa.reshape(mG * 3, 3)
        ba2 = ba.reshape(mG * 3)
        H += Aa2.T @ Aa2
        rhs += Aa2.T @ ba2

    try:
        g = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        g, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
    return _clamp_g_box(g)


def _search_initial_phi_dy(ctx: dict[str, Any]) -> tuple[float, float]:
    """36-pt S^1 azimuth search + +-9 deg fine sweep for phi_ua, then bent-elbow dy search."""
    ab = ctx["anc_bones"]
    l_ua = float(ab["upper_arm"])
    w_sh = float(ab["shoulders_width"])
    d_sh = float(ab["shoulders_distance"])
    sign = ctx["sign"]
    p_sh0 = ctx["p_neck_G"] + (0.5 * sign * w_sh) * ctx["u_ch_x_G"] - d_sh * ctx["u_ch_y_G"]
    p_ctrl = ctx["p_ctrl_G"]
    u_rt_y = ctx["rt_ua_G"][:, :, 1]
    w = ctx["w_G"]
    sw = max(float(np.sum(w)), 1e-9)

    def _phi_score(phi_c: float) -> float:
        uw = _rot_y_vec_batch(phi_c, u_rt_y)
        p_el = p_sh0 - l_ua * uw
        d = np.linalg.norm(p_ctrl - p_el, axis=1)
        mu = float(np.sum(w * d) / sw)
        var = float(np.sum(w * (d - mu) ** 2) / sw)
        pen_lo = max(0.0, 0.18 - mu)
        pen_hi = max(0.0, mu - 0.52)
        return var + 2.0 * (pen_lo * pen_lo + pen_hi * pen_hi)

    grid36 = np.linspace(-math.pi, math.pi, 36, endpoint=False)
    scores = np.array([_phi_score(float(ph)) for ph in grid36])
    best_i = int(np.argmin(scores))
    coarse = float(grid36[best_i])
    fine = coarse + np.arange(-9, 10, dtype=np.float64) * _DEG2RAD
    f_scores = np.array([_phi_score(float(ph)) for ph in fine])
    phi0 = float(_wrap_rad(fine[int(np.argmin(f_scores))]))

    # Bent-elbow humeral roll dy0 search (36-pt)
    uw0 = _rot_y_vec_batch(phi0, u_rt_y)
    f_vec = p_ctrl - (p_sh0 - l_ua * uw0)
    f_norm = np.maximum(np.linalg.norm(f_vec, axis=1), 1e-9)
    fh = f_vec / f_norm[:, None]
    cos_el = np.clip(np.sum((-uw0) * fh, axis=1), -1.0, 1.0)
    wb = (1.0 - cos_el * cos_el) * w
    if float(np.sum(wb)) > 1e-6:
        R_base = _rot_y_mat_batch(phi0, ctx["rt_ua_G"])
        d0 = np.sum(R_base[:, :, 0] * fh, axis=1)
        d2 = np.sum(R_base[:, :, 2] * fh, axis=1)
        best_dy = 0.0
        best_c = float("inf")
        for dy_g in grid36:
            ang = ctx["psi0"] + float(dy_g) - phi0
            cR, sR = math.cos(ang), math.sin(ang)
            orth = d0 * cR - d2 * sR
            back = np.maximum(0.0, d0 * sR + d2 * cR)
            c_val = float(np.sum(wb * (orth * orth + 1.5 * back * back)))
            if c_val < best_c:
                best_c = c_val
                best_dy = float(dy_g)
        dy0 = float(_wrap_rad(best_dy))
    else:
        dy0 = 0.0
    return phi0, dy0


def _initialize_arm_state(ctx: dict[str, Any], init_state: dict[str, Any] | None) -> np.ndarray:
    im = ctx["idx_map"]
    x0 = np.zeros(ctx["n_params"], dtype=np.float64)
    ab = ctx["anc_bones"]
    if not ctx["lock_bones"]:
        x0[im["l_ua"]] = float(ab["upper_arm"])
        x0[im["w_sh"]] = float(ab["shoulders_width"])
        x0[im["d_sh"]] = float(ab["shoulders_distance"])
        x0[im["k_sta"]] = _ARM_KSTA_MU
        if im.get("s_z", -1) >= 0:
            x0[im["s_z"]] = float(ab.get("shoulders_z", 0.0))
        for sc_nm in _SCURVE_NAMES:
            if im.get(sc_nm, -1) >= 0:
                x0[im[sc_nm]] = 0.0

    if init_state is not None and "state_vector" in init_state and len(init_state["state_vector"]) == ctx["n_params"]:
        x0 = np.asarray(init_state["state_vector"], dtype=np.float64).copy()
        return np.clip(x0, ctx["lb"] + 1e-9, ctx["ub"] - 1e-9)

    if init_state is not None and init_state.get("phi_rad") is not None:
        phi0 = float(init_state["phi_rad"])
        dy0 = float(init_state.get("dy_rad", 0.0) or 0.0)
        if init_state.get("dxz_rad") is not None:
            dxz = np.asarray(init_state["dxz_rad"], dtype=np.float64)
            x0[im["dx"]] = float(dxz[0])
            x0[im["dz"]] = float(dxz[1])
    else:
        phi0, dy0 = _search_initial_phi_dy(ctx)

    x0[im["phi"]] = phi0
    x0[im["dy"]] = dy0

    if im["g_start"] >= 0:
        if init_state is not None and init_state.get("g_ctrl_to_el_m") is not None:
            g0 = _clamp_g_box(np.asarray(init_state["g_ctrl_to_el_m"], dtype=np.float64))
        else:
            p_sh, p_el, a_el = _eval_sh_el_kinematics(ctx, x0)
            g0 = _solve_score_g_linear(ctx, p_el, a_el, use_accel=True)
        x0[im["g_start"]:im["g_start"] + 3] = g0

    return np.clip(x0, ctx["lb"] + 1e-9, ctx["ub"] - 1e-9)


# ---------------------------------------------------------------------------
# Forward kinematics & frozen weight updates
# ---------------------------------------------------------------------------
def _eval_sh_el_kinematics(
    ctx: dict[str, Any],
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (p_sh, p_el_sh, a_el_sh) on idx_G."""
    phi, dy, dx, dz, l_ua, w_sh, d_sh, k_sta, _ = _unpack_arm_params(ctx, x)
    s_z = _get_s_z(ctx, x)
    sign = ctx["sign"]
    p_sh = (
        ctx["p_neck_G"]
        + (0.5 * sign * w_sh) * ctx["u_ch_x_G"]
        - d_sh * ctx["u_ch_y_G"]
        + s_z * ctx["u_ch_z_G"]
    )
    r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
    dpsi = _eval_drift(ctx, x)
    ang = phi - dpsi
    r_ua = _rot_y_mat_batch(ang, ctx["rt_ua_G"] @ r_right)
    u_ua_lag = _apply_ksta_lag_batch(r_ua, ctx["u_ch_y_G"], k_sta)
    c_up_a, c_in_a, c_bk_a, c_up_f = _unpack_scurve_params(ctx, x)
    delta_sh = _eval_scurve_delta(ctx, u_ua_lag, c_up_a, c_in_a, c_bk_a, c_up_f)
    p_el_sh = p_sh + delta_sh - l_ua * u_ua_lag

    # ChA elbow acceleration on arm_1_5hz (unprojected R_lin'')
    sh_vec = np.array([0.5 * sign * w_sh, -d_sh, s_z], dtype=np.float64)
    a_sh_15 = ctx["a_neck_15"] + ctx["K_ch_w_15"] @ sh_vec
    ua_rt = r_right @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    a_el_ua_rt = ctx["Kt_ua_15"] @ ua_rt
    a_el_sh = a_sh_15 - l_ua * _rot_y_vec_batch(ang, a_el_ua_rt)
    return p_sh, p_el_sh, a_el_sh


def _update_arm_frozen_weights(ctx: dict[str, Any], x: np.ndarray) -> None:
    """Refresh bent-elbow plane, safe-pocket STA, and Laidig carry weights outside LM."""
    phi, dy, dx, dz, l_ua, w_sh, d_sh, k_sta, g = _unpack_arm_params(ctx, x)
    s_z = _get_s_z(ctx, x)
    sign = ctx["sign"]
    p_sh = (
        ctx["p_neck_G"]
        + (0.5 * sign * w_sh) * ctx["u_ch_x_G"]
        - d_sh * ctx["u_ch_y_G"]
        + s_z * ctx["u_ch_z_G"]
    )
    r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
    dpsi = _eval_drift(ctx, x)
    ang = phi - dpsi
    r_ua = _rot_y_mat_batch(ang, ctx["rt_ua_G"] @ r_right)
    u_ua = _apply_ksta_lag_batch(r_ua, ctx["u_ch_y_G"], k_sta)
    c_up_a, c_in_a, c_bk_a, c_up_f = _unpack_scurve_params(ctx, x)
    delta_sh = _eval_scurve_delta(ctx, u_ua, c_up_a, c_in_a, c_bk_a, c_up_f)
    p_el = p_sh + delta_sh - l_ua * u_ua

    f_vec = ctx["p_ctrl_G"] - p_el
    f_norm = np.maximum(np.linalg.norm(f_vec, axis=1), 1e-9)
    fh = f_vec / f_norm[:, None]

    if ctx.get("recovery_edge") is not None and ctx["use_varpro_grip"]:
        err = p_el - ctx["p_ctrl_G"] - np.einsum("tij,j->ti", ctx["R_ctrl_G"], g)
        rms_axis = np.sqrt(np.mean(err * err, axis=1))
        bad = ctx["recovery_edge"] & (rms_axis > 2.5 * _SIG_EL_CLOSURE_M)
        ctx["w_G"] = np.where(bad, 0.0, ctx["original_arm_weight"])
        ctx["sqrt_wG"] = np.sqrt(np.maximum(ctx["w_G"], 0.0))
        ctx["ok_cha_G"] = ctx["original_cha_ok"] & ~bad
        ctx["n_clean_geom"] = int(np.count_nonzero(ctx["w_G"] > 0.0))
        ctx["n_clean_cha"] = int(np.count_nonzero(ctx["ok_cha_G"]))

    # Elbow flexion angle: 0 deg = straight down, 90 deg = L-bend
    cos_el = np.clip(np.sum((-u_ua) * fh, axis=1), -1.0, 1.0)
    flex_deg = np.degrees(np.arccos(cos_el))
    # Balanced bent-elbow bell (full weight ~48..108 deg, smooth ramp in/out)
    g_lo = _smoothstep((flex_deg - 24.0) / 24.0)
    g_hi = 1.0 - _smoothstep((flex_deg - 108.0) / 32.0)
    w_bell = g_lo * g_hi

    # Safe-pocket humeral-STA weighting: |axTwist| <= 15 deg full weight, ~35% outside
    if ctx["use_safe_pocket_sta"]:
        R_rel = np.einsum("tji,tjk->tik", ctx["R_ch_G"], r_ua)
        ax_twist_deg = np.abs(np.degrees(np.arctan2(R_rel[:, 0, 2] - R_rel[:, 2, 0], R_rel[:, 0, 0] + R_rel[:, 2, 2])))
        w_sta = 1.0 - 0.65 * _smoothstep((ax_twist_deg - 15.0) / 30.0)
    else:
        w_sta = np.ones(ctx["mG"], dtype=np.float64)

    # With the moving-pivot scapulohumeral S-curve active, high-elevation / T-pose frames
    # inform clavicle elevation, retraction, and inward contraction instead of being attenuated.
    w_elev = np.ones(ctx["mG"], dtype=np.float64)
    ctx["w_elev_G"] = w_elev
    cos_elev_t = np.clip(np.sum(u_ua * ctx["u_ch_y_G"], axis=1), -1.0, 1.0)
    elev_deg = np.degrees(np.arccos(cos_elev_t))

    ctx["w_sta_G"] = w_sta
    ctx["w_bend_G"] = np.sqrt(np.maximum(0.0, w_bell * w_sta)) * ctx["sqrt_wG"] * w_elev

    # C1a gated signed bent-elbow plane weight (only active when c1a_elbow_plane_mode != "off")
    if ctx.get("c1a_elbow_plane_mode", "off") != "off":
        g_norm_c = float(np.linalg.norm(g))
        elev_low = 1.0 - _smoothstep((elev_deg - 30.0) / 15.0)
        jb_n = np.linalg.norm(np.cross(u_ua, fh), axis=1)
        g_col = np.where(jb_n > 0.35, 1.0, 0.0)
        if ctx["ok_omega_G"].any() and g_norm_c > 0.15:
            u_fa_c = -np.einsum("tij,j->ti", ctx["R_ctrl_G"], g / g_norm_c)
            dw_c = ctx["w_ctrl_G"] - _rot_y_vec_batch(ang, ctx["w_ua_G"])
            w_roll_dps = np.abs(np.degrees(np.sum(dw_c * u_fa_c, axis=1)))
            g_wrist = np.where(ctx["ok_omega_G"], 1.0 - _smoothstep((w_roll_dps - 35.0) / 30.0), 0.5)
        else:
            g_wrist = np.ones(ctx["mG"], dtype=np.float64)
        ctx["w_c1a_G"] = np.sqrt(np.maximum(0.0, w_bell * w_sta * elev_low * g_wrist)) * g_col * ctx["sqrt_wG"]
    else:
        ctx["w_c1a_G"] = np.zeros(ctx["mG"], dtype=np.float64)

    # Laidig (2022) 2-DOF elbow carry-axis weight (valid flexion + R_so3 omega)
    if ctx["use_laidig_carry"]:
        sin_fl = np.sqrt(np.maximum(0.0, 1.0 - cos_el * cos_el))
        g_fl = _smoothstep((sin_fl - 0.30) / 0.25)
        w_ua_w = _rot_y_vec_batch(ang, ctx["w_ua_G"])
        dw = w_ua_w - ctx["w_ctrl_G"]
        dw2 = np.sum(dw * dw, axis=1)
        ctx["w_carry_G"] = np.where(
            ctx["ok_omega_G"],
            np.sqrt(np.maximum(0.0, g_fl)) * ctx["sqrt_wG"] * w_elev,
            0.0,
        )
        ctx["inv_sig_carry_G"] = 1.0 / np.sqrt(_SIG_CARRY_BASE_RPS ** 2 + (0.20 ** 2) * dw2)
    else:
        ctx["w_carry_G"] = np.zeros(ctx["mG"], dtype=np.float64)

    # Refresh inner VarPro g cleanly outside LM when enabled
    if ctx["use_varpro_grip"] and ctx["idx_map"]["g_start"] < 0:
        _, p_el_s, a_el_s = _eval_sh_el_kinematics(ctx, x)
        ctx["g_varpro_fixed"] = _solve_score_g_linear(ctx, p_el_s, a_el_s, use_accel=True)


# ---------------------------------------------------------------------------
# Residual evaluation (returns vector + structured channel dict for R10/R11/R12)
# ---------------------------------------------------------------------------
def _eval_arm_residuals_core(
    ctx: dict[str, Any],
    x: np.ndarray,
    *,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    side = ctx["side"]
    im = ctx["idx_map"]
    phi, dy, dx, dz, l_ua, w_sh, d_sh, k_sta, g = _unpack_arm_params(ctx, x)
    s_z = _get_s_z(ctx, x)
    sign = ctx["sign"]
    ab = ctx["anc_bones"]
    l_la = float(ab["lower_arm"])

    p_sh = (
        ctx["p_neck_G"]
        + (0.5 * sign * w_sh) * ctx["u_ch_x_G"]
        - d_sh * ctx["u_ch_y_G"]
        + s_z * ctx["u_ch_z_G"]
    )
    r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
    dpsi = _eval_drift(ctx, x)
    ang = phi - dpsi
    r_ua = _rot_y_mat_batch(ang, ctx["rt_ua_G"] @ r_right)
    u_ua = _apply_ksta_lag_batch(r_ua, ctx["u_ch_y_G"], k_sta)
    c_up_a, c_in_a, c_bk_a, c_up_f = _unpack_scurve_params(ctx, x)
    delta_sh = _eval_scurve_delta(ctx, u_ua, c_up_a, c_in_a, c_bk_a, c_up_f)
    p_el_sh = p_sh + delta_sh - l_ua * u_ua

    parts: list[np.ndarray] = []
    slices: dict[str, tuple[int, int]] = {}
    channels: dict[str, dict[str, Any]] = {}
    off = 0

    def _push(name: str, arr: np.ndarray, meta: dict[str, Any] | None = None) -> None:
        nonlocal off
        flat = np.asarray(arr, dtype=np.float64).ravel()
        parts.append(flat)
        slices[name] = (off, off + flat.size)
        if return_details and meta is not None:
            channels[name] = meta
        off += flat.size

    swG_pos = ctx["sqrt_wG"] * ctx["w_elev_G"] * float(ctx.get("pos_scale", 1.0))
    swG_cha = ctx["sqrt_wG_nosq"]
    # 1. Primary geometry closure on geom (40 Hz BW, R_so3, clavicle-shrug attenuated)
    if ctx["use_varpro_grip"]:
        p_el_ctrl = ctx["p_ctrl_G"] + np.einsum("tij,j->ti", ctx["R_ctrl_G"], g)
        diff_el = p_el_sh - p_el_ctrl
        raw_cl = diff_el / _SIG_EL_CLOSURE_M
        res_cl = raw_cl * swG_pos[:, None]
        _push(
            f"ARM_{side}",
            res_cl,
            {
                "raw_whitened": raw_cl,
                "w_bal": swG_pos ** 2,
                "t_s": ctx["t_G"],
                "sigma": _SIG_EL_CLOSURE_M,
                "is_data": True,
            } if return_details else None,
        )
    else:
        # Live v2 fixed-axial fallback (for clean A/B comparison ONLY)
        d_eff_ctrl = math.hypot(l_la + _V2_FALLBACK_HAND_Z, _V2_FALLBACK_HAND_Y)
        fa_d = np.linalg.norm(ctx["p_ctrl_G"] - p_el_sh, axis=1)
        raw_cl = (fa_d - d_eff_ctrl) / _SIG_DIST_FALLBACK_M
        res_cl = raw_cl * swG_pos
        _push(
            f"ARM_{side}",
            res_cl,
            {
                "raw_whitened": raw_cl,
                "w_bal": swG_pos ** 2,
                "t_s": ctx["t_G"],
                "sigma": _SIG_DIST_FALLBACK_M,
                "is_data": True,
            } if return_details else None,
        )

    # 2. Balanced bent-elbow anti-hyperextension guard (48..108 deg bell + D2a + safe-pocket STA
    # + clavicle-shrug elevation weight). raw_orth is removed because forcing the forearm into
    # the standing humerus sagittal plane twisted dy outward by 17..42 deg across arm captures.
    f_vec = ctx["p_ctrl_G"] - p_el_sh
    f_norm = np.maximum(np.linalg.norm(f_vec, axis=1), 1e-9)
    fh = f_vec / f_norm[:, None]
    w_bend = ctx["w_bend_G"]
    fwd_dot = np.sum((-r_ua[:, :, 2]) * fh, axis=1)
    raw_fwd = np.maximum(0.0, -fwd_dot) / _SIG_FWD_BASE
    c1a_mode = ctx.get("c1a_elbow_plane_mode", "off")
    if c1a_mode == "orth_gated":
        orth_sig = float(ctx.get("c1a_orth_sigma", 0.25))
        raw_orth = np.sum(r_ua[:, :, 0] * fh, axis=1) / max(orth_sig, 1e-4)
        w_c1a = ctx.get("w_c1a_G", np.zeros_like(w_bend))
        plane_res = np.column_stack([raw_fwd * w_bend, raw_orth * w_c1a])
        _push(
            f"ARM_{side}_PLANE",
            plane_res,
            {
                "raw_whitened": np.column_stack([raw_fwd, raw_orth]),
                "w_bal": (w_bend ** 2),
                "t_s": ctx["t_G"],
                "sigma": orth_sig,
                "is_data": True,
            } if return_details else None,
        )
    elif c1a_mode == "rot_hinge_gated":
        rot_sig = float(ctx.get("c1a_orth_sigma", 0.25))
        dw_rh = _rot_y_vec_batch(ang, ctx["w_ua_G"]) - ctx["w_ctrl_G"]
        dw_m = np.linalg.norm(dw_rh, axis=1)
        ok_rh = ctx["ok_omega_G"] & (dw_m >= 1.0)
        u_dw_w = np.where(ok_rh[:, None], dw_rh / np.maximum(dw_m, 1e-9)[:, None], 0.0)
        # Pure HumanSkeleton LOOSE_HINGE rotates around local -X -> Y and Z components vanish
        hinge_y = np.sum(r_ua[:, :, 1] * u_dw_w, axis=1) / max(rot_sig, 1e-4)
        hinge_z = np.sum(r_ua[:, :, 2] * u_dw_w, axis=1) / max(rot_sig, 1e-4)
        w_c1a_rh = np.where(ok_rh, ctx.get("w_c1a_G", np.zeros_like(w_bend)), 0.0)
        plane_res = np.column_stack([raw_fwd * w_bend, hinge_y * w_c1a_rh, hinge_z * w_c1a_rh])
        _push(
            f"ARM_{side}_PLANE",
            plane_res,
            {
                "raw_whitened": np.column_stack([raw_fwd, hinge_y, hinge_z]),
                "w_bal": (w_c1a_rh ** 2),
                "t_s": ctx["t_G"],
                "sigma": rot_sig,
                "is_data": True,
            } if return_details else None,
        )
    else:
        raw_plane = raw_fwd[:, None]
        _push(
            f"ARM_{side}_PLANE",
            raw_plane * w_bend[:, None],
            {
                "raw_whitened": raw_plane,
                "w_bal": w_bend ** 2,
                "t_s": ctx["t_G"],
                "sigma": _SIG_FWD_BASE,
                "is_data": True,
            } if return_details else None,
        )

    # 3. ChA elbow acceleration on arm_1_5hz (unprojected R_lin'', centered d^2p/dt^2).
    # Shoulder-independent at 1.5 Hz: NOT attenuated by clavicle elevation or chest tilt.
    if ctx["n_clean_cha"] > 0:
        sh_vec = np.array([0.5 * sign * w_sh, -d_sh, s_z], dtype=np.float64)
        a_sh_15 = ctx["a_neck_15"] + ctx["K_ch_w_15"] @ sh_vec
        ua_rt = r_right @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        a_el_sh = a_sh_15 - l_ua * _rot_y_vec_batch(ang, ctx["Kt_ua_15"] @ ua_rt)
        if ctx["use_varpro_grip"]:
            a_el_ctrl = ctx["a_ctrl_15"] + np.einsum("tij,j->ti", ctx["K_ctrl_15"], g)
        else:
            a_el_ctrl = ctx["a_ctrl_15"]
        raw_cha = np.where(ctx["ok_cha_G"][:, None], (a_el_sh - a_el_ctrl) / _SIG_CHA_MPS2, 0.0)
        w_cha = np.where(ctx["ok_cha_G"], swG_cha, 0.0)
        _push(
            f"ARM_{side}_CHA",
            raw_cha * w_cha[:, None],
            {
                "raw_whitened": raw_cha,
                "w_bal": w_cha ** 2,
                "t_s": ctx["t_G"],
                "sigma": _SIG_CHA_MPS2,
                "is_data": True,
            } if return_details else None,
        )

    # 4. Laidig (2022) 2-DOF elbow carry-axis angular-velocity residual (R_so3 omega only!)
    if ctx["use_laidig_carry"]:
        g_norm = float(np.linalg.norm(g))
        if g_norm > 0.15:
            u_fa = -np.einsum("tij,j->ti", ctx["R_ctrl_G"], g / g_norm)
        else:
            u_fa = fh
        j_bend = np.cross(u_ua, u_fa)
        jb_norm = np.linalg.norm(j_bend, axis=1)
        valid_j = ctx["ok_omega_G"] & (jb_norm > 0.18)
        j_carry = np.zeros_like(u_ua)
        if np.any(valid_j):
            jb_u = j_bend[valid_j] / jb_norm[valid_j, None]
            jc_raw = np.cross(jb_u, u_fa[valid_j])
            jc_n = np.maximum(np.linalg.norm(jc_raw, axis=1), 1e-9)
            j_carry[valid_j] = jc_raw / jc_n[:, None]
        dw = _rot_y_vec_batch(ang, ctx["w_ua_G"]) - ctx["w_ctrl_G"]
        raw_carry = np.where(valid_j, np.sum(dw * j_carry, axis=1) * ctx["inv_sig_carry_G"], 0.0)
        w_carry = np.where(valid_j, ctx["w_carry_G"], 0.0)
        _push(
            f"ARM_{side}_CARRY",
            raw_carry * w_carry,
            {
                "raw_whitened": raw_carry,
                "w_bal": w_carry ** 2,
                "t_s": ctx["t_G"],
                "sigma": _SIG_CARRY_BASE_RPS,
                "is_data": True,
            } if return_details else None,
        )

    # 5. Priors (zero phi - phi_init prior -> exact SO(2) equivariance;
    # zero forced w_sh eye-height prior; zero dy->0 pull when M2 or calm_hang_fallback sets twist!)
    dy_prior = (
        0.0
        if ctx.get("mount_twist_source") in ("hinge_m2", "calm_hang_fallback")
        else (_wrap_rad(dy) / 0.35)
    )
    pr_list: list[float] = [
        dy_prior,
        dx / float(ctx.get("sig_dx_rad", _SIG_DX_RAD)),
        dz / float(ctx.get("sig_dz_rad", _SIG_DZ_RAD)),
    ]
    evidence_pre = ctx.get("shoulder_evidence")
    lua_obs_pre = (
        evidence_pre.get("l_ua_obs", {}).get(side)
        if isinstance(evidence_pre, dict) and isinstance(evidence_pre.get("l_ua_obs"), dict)
        else None
    )
    has_lua_imu = (
        isinstance(lua_obs_pre, dict)
        and lua_obs_pre.get("l_ua_m") is not None
        and lua_obs_pre.get("l_ua_std_m") is not None
    )
    if not ctx["lock_bones"]:
        pr_list.extend([
            0.0 if has_lua_imu else (l_ua - float(ab["upper_arm"])) / 0.045,
            0.0,  # d_sh prior removed (x0 init only; well-conditioned on all 12 Setups)
            0.0,  # k_sta unlocked in [0.65, 1.15] with zero soft 0.955 prior
        ])
    if im["g_start"] >= 0:
        g_norm = float(np.linalg.norm(g))
        # Gentle physical-range penalty outside [0.18, 0.50] m (zero directional bias!)
        if g_norm < _G_NORM_MIN_M:
            pr_list.append((_G_NORM_MIN_M - g_norm) / 0.015)
        elif g_norm > _G_NORM_MAX_M:
            pr_list.append((g_norm - _G_NORM_MAX_M) / 0.015)
        else:
            pr_list.append(0.0)
    _push(f"PRIOR_ARM_{side}", np.array(pr_list, dtype=np.float64), None)

    # Per-arm 1.5 Hz UA <-> CTRL inertial elbow grip & yaw MAP priors (FTS only).
    # Excluded from R12 pure-data observability and 3x3 bone Fisher via PRIOR_ prefix.
    evidence = ctx.get("shoulder_evidence")
    if isinstance(evidence, dict) and not ctx["lock_bones"]:
        obs = evidence.get(side)
        if isinstance(obs, dict):
            if "grip" in obs and "grip_std" in obs and im["g_start"] >= 0:
                _push(
                    f"PRIOR_ELBOW_{side}",
                    (g - np.asarray(obs["grip"], dtype=np.float64)) / float(obs["grip_std"]),
                    None,
                )
            if "phi" in obs and "yaw_std" in obs:
                _push(
                    f"PRIOR_YAW_{side}",
                    np.array([_wrap_rad(phi - float(obs["phi"])) / float(obs["yaw_std"])], dtype=np.float64),
                    None,
                )
        lua_obs_map = evidence.get("l_ua_obs")
        lua_obs = lua_obs_map.get(side) if isinstance(lua_obs_map, dict) else None
        if isinstance(lua_obs, dict) and lua_obs.get("l_ua_m") is not None and lua_obs.get("l_ua_std_m") is not None:
            # Match 0.30 s moving-block BCLS uncertainty to 100 Hz correlated optical rows (GLS)
            dt_lua = float(ctx.get("dt_s", 0.01))
            corr_scale_lua = math.sqrt(max(_EFF_CORR_TIME_S / max(dt_lua, 1e-4), 1.0))
            sig_lua = max(float(lua_obs["l_ua_std_m"]) / corr_scale_lua, 0.002)
            _push(
                f"PRIOR_LUA_IMU_{side}",
                np.array([(l_ua - float(lua_obs["l_ua_m"])) / sig_lua], dtype=np.float64),
                None,
            )
        sc_gls = ctx.get("scurve_imu_gls")
        if sc_gls is not None and im.get("c_up_abd", -1) >= 0:
            act_idx_sc, L_sc_half, c_hat_sc = sc_gls
            c_all_sc = _unpack_scurve_params(ctx, x)
            c_act_sc = np.array([c_all_sc[i] for i in act_idx_sc], dtype=np.float64)
            _push(
                f"PRIOR_SCURVE_IMU_{side}",
                (L_sc_half @ (c_act_sc - c_hat_sc)).astype(np.float64),
                None,
            )

    # 6. Drift prior: convex L2 quadratic at physical ICM-45686 rate for linear_short /
    # spline_t0 (prevents ARM + CARRY dragging dpsi to +/-20 deg), or legacy Pseudo-Huber
    # when r9_drift_model="spline_old". Low-info spline_t0 intervals (< 5% info) damped flat.
    n_fk = ctx["n_free_k"]
    n_knots = len(ctx["knot_t"])
    eff_dm = ctx["eff_drift_mode"]
    drift_pr: list[float] = []
    if eff_dm == "linear" and n_fk == 1:
        sig_rate_rps = max((float(ctx["r9_drift_rate_prior_dpm"]) / 60.0) * _DEG2RAD, 1e-9)
        drift_pr.append(float(x[im["drift_start"]]) / sig_rate_rps)
    elif eff_dm == "spline_t0" and n_fk > 0 and n_knots >= 2:
        full_c = np.zeros(n_knots, dtype=np.float64)
        st = im["drift_start"]
        full_c[ctx["free_cols"]] = x[st:st + n_fk]
        tot_dt = max(float(ctx["knot_t"][-1] - ctx["knot_t"][0]), 1.0)
        sig_rate_rps = max((float(ctx["r9_drift_rate_prior_dpm"]) / 60.0) * _DEG2RAD, 1e-9)
        sig_qbi_rps = max(0.25 * sig_rate_rps, 0.005 * _DEG2RAD)
        dt_seg = np.maximum(np.diff(ctx["knot_t"]), 1e-6)
        rates = np.diff(full_c) / dt_seg
        sig_seg = sig_rate_rps * np.sqrt(tot_dt / dt_seg)
        low_info = ctx.get("seg_low_info", np.zeros(rates.size, dtype=bool))
        drift_pr.extend((rates / sig_seg).tolist())
        if n_knots >= 3:
            mid_dt = np.maximum(0.5 * (dt_seg[:-1] + dt_seg[1:]), 1.0)
            sig_qbi_vec = sig_qbi_rps * np.sqrt(mid_dt / _DEFAULT_R9_QBI_DT_REF_S)
            if len(low_info) == rates.size:
                curv_mult = np.where(low_info[:-1] | low_info[1:], _LOW_INFO_CURV_DAMP, 1.0)
            else:
                curv_mult = np.ones(n_knots - 2, dtype=np.float64)
            drift_pr.extend((((rates[1:] - rates[:-1]) / sig_qbi_vec) * curv_mult).tolist())
    elif eff_dm == "spline_old" and n_fk > 0 and n_knots >= 2:
        full_c = np.zeros(n_knots, dtype=np.float64)
        st = im["drift_start"]
        full_c[ctx["free_cols"]] = x[st:st + n_fk]
        tot_dt = max(float(ctx["knot_t"][-1] - ctx["knot_t"][0]), 1.0)
        inv_bias = 1.0 / (_DRIFT_SIGMA_BIAS_DEG_S * _DEG2RAD)
        z_rate = ((full_c[-1] - full_c[0]) / tot_dt) * inv_bias
        drift_pr.append(_pseudo_huber_res(z_rate, _DRIFT_HUBER_D))
        dt_seg = np.maximum(np.diff(ctx["knot_t"]), 1e-6)
        rates = np.diff(full_c) / dt_seg
        sig_seg = (_DRIFT_SIGMA_BIAS_DEG_S * _DEG2RAD) * np.sqrt(tot_dt / dt_seg)
        for seg_r, seg_s in zip(rates, sig_seg):
            drift_pr.append(_pseudo_huber_res(float(seg_r / seg_s), _DRIFT_HUBER_D))
        if n_knots >= 3:
            mid_dt = np.maximum(0.5 * (dt_seg[:-1] + dt_seg[1:]), 1.0)
            inv_qbi = 1.0 / (_DRIFT_Q_BI_DEG * _DEG2RAD)
            drift_pr.extend(((rates[1:] - rates[:-1]) * inv_qbi / np.sqrt(mid_dt)).tolist())
    _push(f"PRIOR_ARM_DRIFT_{side}", np.array(drift_pr, dtype=np.float64), None)

    r_all = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
    if return_details:
        return r_all, {"slices": slices, "channels": channels}
    return r_all


# ---------------------------------------------------------------------------
# Fast projected boxed LM with exact g / drift Jacobians
# ---------------------------------------------------------------------------
def _eval_arm_carry_vec(
    ctx: dict[str, Any],
    u_ua: np.ndarray,
    dw: np.ndarray,
    g: np.ndarray,
    fh: np.ndarray | None = None,
) -> np.ndarray:
    g_norm = float(np.linalg.norm(g))
    if g_norm > 0.15:
        u_fa = -np.einsum("tij,j->ti", ctx["R_ctrl_G"], g / g_norm)
    elif fh is not None:
        u_fa = fh
    else:
        return np.zeros(ctx["mG"], dtype=np.float64)
    j_bend = np.cross(u_ua, u_fa)
    jb_norm = np.linalg.norm(j_bend, axis=1)
    valid_j = ctx["ok_omega_G"] & (jb_norm > 0.18)
    j_carry = np.zeros_like(u_ua)
    if np.any(valid_j):
        jb_u = j_bend[valid_j] / jb_norm[valid_j, None]
        jc_raw = np.cross(jb_u, u_fa[valid_j])
        jc_n = np.maximum(np.linalg.norm(jc_raw, axis=1), 1e-9)
        j_carry[valid_j] = jc_raw / jc_n[:, None]
    raw_carry = np.where(valid_j, np.sum(dw * j_carry, axis=1) * ctx["inv_sig_carry_G"], 0.0)
    w_carry = np.where(valid_j, ctx["w_carry_G"], 0.0)
    return raw_carry * w_carry


def _compute_arm_jacobian(
    ctx: dict[str, Any],
    x: np.ndarray,
    r0: np.ndarray,
    slices: dict[str, tuple[int, int]],
) -> np.ndarray:
    """Compute exact-hybrid Jacobian: analytical for g in R^3 + drift chain rule, FD for rest."""
    im = ctx["idx_map"]
    n_p = ctx["n_params"]
    m_r = r0.size
    J = np.zeros((m_r, n_p), dtype=np.float64)
    side = ctx["side"]
    eps = 1e-6

    # Analytical g columns (huge speedup + exactness!)
    g_cols = list(range(im["g_start"], im["g_start"] + 3)) if im["g_start"] >= 0 else []
    drift_cols = list(range(im["drift_start"], im["drift_end"]))
    fd_cols = [j for j in range(n_p) if j not in g_cols and j not in drift_cols]

    for j in fd_cols:
        if (ctx["ub"][j] - ctx["lb"][j]) <= 1e-12:
            continue
        h = eps * max(1.0, abs(float(x[j])))
        if (x[j] - h >= ctx["lb"][j]) and (x[j] + h <= ctx["ub"][j]):
            # Central FD on pose & bone columns preserves exact X -> -X mirror symmetry
            xp = x.copy(); xp[j] = x[j] + h
            xm = x.copy(); xm[j] = x[j] - h
            J[:, j] = (
                _eval_arm_residuals_core(ctx, xp, return_details=False)
                - _eval_arm_residuals_core(ctx, xm, return_details=False)
            ) / (2.0 * h)
            continue
        if x[j] + h > ctx["ub"][j]:
            h = -h
        if x[j] + h < ctx["lb"][j]:
            continue
        xp = x.copy()
        xp[j] = x[j] + h
        J[:, j] = (_eval_arm_residuals_core(ctx, xp, return_details=False) - r0) / h

    if f"PRIOR_YAW_{side}" in slices:
        rs, re = slices[f"PRIOR_YAW_{side}"]
        J[rs:re, :] = 0.0
        if (ctx["ub"][im["phi"]] - ctx["lb"][im["phi"]]) > 1e-12:
            J[rs:re, im["phi"]] = 1.0 / float(ctx["shoulder_evidence"][side]["yaw_std"])
    if f"PRIOR_LUA_IMU_{side}" in slices:
        rs, re = slices[f"PRIOR_LUA_IMU_{side}"]
        J[rs:re, :] = 0.0
        il = im.get("l_ua", -1)
        if il >= 0 and (ctx["ub"][il] - ctx["lb"][il]) > 1e-12:
            dt_lua = float(ctx.get("dt_s", 0.01))
            corr_scale_lua = math.sqrt(max(_EFF_CORR_TIME_S / max(dt_lua, 1e-4), 1.0))
            sig_lua = max(float(ctx["shoulder_evidence"]["l_ua_obs"][side]["l_ua_std_m"]) / corr_scale_lua, 0.002)
            J[rs:re, il] = 1.0 / sig_lua
    if f"PRIOR_SCURVE_IMU_{side}" in slices and ctx.get("scurve_imu_gls") is not None:
        rs, re = slices[f"PRIOR_SCURVE_IMU_{side}"]
        J[rs:re, :] = 0.0
        act_idx_sc, L_sc_half, _ = ctx["scurve_imu_gls"]
        for k_sc, i_sc in enumerate(act_idx_sc):
            j_col = im.get(_SCURVE_NAMES[i_sc], -1)
            if j_col >= 0 and (ctx["ub"][j_col] - ctx["lb"][j_col]) > 1e-12:
                J[rs:re, j_col] = L_sc_half[:, k_sc]

    if g_cols:
        gs = im["g_start"]
        swG_pos = ctx["sqrt_wG"] * ctx["w_elev_G"] * float(ctx.get("pos_scale", 1.0))
        swG_cha = ctx["sqrt_wG_nosq"]
        if f"ARM_{side}" in slices and ctx["use_varpro_grip"]:
            rs, re = slices[f"ARM_{side}"]
            J[rs:re, gs:gs + 3] = (-ctx["R_ctrl_G"] * (swG_pos[:, None, None] / _SIG_EL_CLOSURE_M)).reshape(re - rs, 3)
        if f"ARM_{side}_CHA" in slices and ctx["use_varpro_grip"]:
            rs, re = slices[f"ARM_{side}_CHA"]
            w_cha = np.where(ctx["ok_cha_G"], swG_cha, 0.0)
            J[rs:re, gs:gs + 3] = (-ctx["K_ctrl_15"] * (w_cha[:, None, None] / _SIG_CHA_MPS2)).reshape(re - rs, 3)
        if f"ARM_{side}_CARRY" in slices:
            rs, re = slices[f"ARM_{side}_CARRY"]
            phi_0, dy_0, dx_0, dz_0, _lua0, _wsh0, _dsh0, k_sta_0, g_0 = _unpack_arm_params(ctx, x)
            if float(np.linalg.norm(g_0)) > 0.15 + 1e-4:
                r_right_0 = _rot_y_mat(ctx["psi0"] + dy_0 - phi_0) @ _so3_exp_dxz(dx_0, dz_0)
                ang_0 = phi_0 - _eval_drift(ctx, x)
                r_ua_0 = _rot_y_mat_batch(ang_0, ctx["rt_ua_G"] @ r_right_0)
                u_ua_0 = _apply_ksta_lag_batch(r_ua_0, ctx["u_ch_y_G"], k_sta_0)
                dw_0 = _rot_y_vec_batch(ang_0, ctx["w_ua_G"]) - ctx["w_ctrl_G"]
                for k_g, j in enumerate(g_cols):
                    if (ctx["ub"][j] - ctx["lb"][j]) <= 1e-12:
                        continue
                    h = 1e-5
                    if (x[j] - h >= ctx["lb"][j]) and (x[j] + h <= ctx["ub"][j]):
                        gp = g_0.copy(); gp[k_g] += h
                        gm = g_0.copy(); gm[k_g] -= h
                        c_p = _eval_arm_carry_vec(ctx, u_ua_0, dw_0, gp)
                        c_m = _eval_arm_carry_vec(ctx, u_ua_0, dw_0, gm)
                        J[rs:re, j] = (c_p - c_m) / (2.0 * h)
                    else:
                        if x[j] + h > ctx["ub"][j]:
                            h = -h
                        if x[j] + h < ctx["lb"][j]:
                            continue
                        gp = g_0.copy(); gp[k_g] += h
                        c_p = _eval_arm_carry_vec(ctx, u_ua_0, dw_0, gp)
                        J[rs:re, j] = (c_p - r0[rs:re]) / h
            else:
                for j in g_cols:
                    if (ctx["ub"][j] - ctx["lb"][j]) <= 1e-12:
                        continue
                    h = 1e-5
                    if (x[j] - h >= ctx["lb"][j]) and (x[j] + h <= ctx["ub"][j]):
                        xp = x.copy(); xp[j] = x[j] + h
                        xm = x.copy(); xm[j] = x[j] - h
                        r_p = _eval_arm_residuals_core(ctx, xp, return_details=False)
                        r_m = _eval_arm_residuals_core(ctx, xm, return_details=False)
                        J[rs:re, j] = (r_p[rs:re] - r_m[rs:re]) / (2.0 * h)
                    else:
                        if x[j] + h > ctx["ub"][j]:
                            h = -h
                        if x[j] + h < ctx["lb"][j]:
                            continue
                        xp = x.copy(); xp[j] = x[j] + h
                        r_p = _eval_arm_residuals_core(ctx, xp, return_details=False)
                        J[rs:re, j] = (r_p[rs:re] - r0[rs:re]) / h
        if f"PRIOR_ELBOW_{side}" in slices:
            rs, re = slices[f"PRIOR_ELBOW_{side}"]
            inv_gs = 1.0 / float(ctx["shoulder_evidence"][side]["grip_std"])
            J[rs:re, gs:gs + 3] = np.eye(3, dtype=np.float64) * inv_gs
        if f"PRIOR_ARM_{side}" in slices:
            rs, re = slices[f"PRIOR_ARM_{side}"]
            g = x[gs:gs + 3]
            gn = float(np.linalg.norm(g))
            if gn > 1e-9 and (gn < _G_NORM_MIN_M or gn > _G_NORM_MAX_M):
                sgn = -1.0 if gn < _G_NORM_MIN_M else +1.0
                J[re - 1, gs:gs + 3] = (sgn / 0.015) * (g / gn)

    # Drift spline chain rule on time-indexed blocks (exact: d/d(ang) = d/d(phi) + d/d(dy)
    # because phi appears in both r_right = R_y(psi0+dy-phi) and ang = phi-dpsi, whereas
    # dpsi appears solely in ang = phi-dpsi).
    n_fk = ctx["n_free_k"]
    if n_fk > 0:
        bG = ctx["b_G"]
        mG = ctx["mG"]
        d_ang = J[:, im["phi"]] + J[:, im["dy"]]
        for c in range(n_fk):
            col = im["drift_start"] + c
            bc = -bG[:, c]
            for nm, (rs, re) in slices.items():
                if nm.startswith("PRIOR_"):
                    continue
                ln = re - rs
                if ln == mG:
                    J[rs:re, col] = d_ang[rs:re] * bc
                elif ln > 0 and ln % mG == 0:
                    nc_blk = ln // mG
                    J[rs:re, col] = (d_ang[rs:re].reshape(mG, nc_blk) * bc[:, None]).ravel()
        # Drift prior rows (tiny FD, only n_fk calls on tiny vector)
        if f"PRIOR_ARM_DRIFT_{side}" in slices:
            rs, re = slices[f"PRIOR_ARM_DRIFT_{side}"]
            for c in range(n_fk):
                j = im["drift_start"] + c
                h = 1e-5
                if x[j] + h > ctx["ub"][j]:
                    h = -h
                xp = x.copy()
                xp[j] = x[j] + h
                r_p = _eval_arm_residuals_core(ctx, xp, return_details=False)
                J[rs:re, j] = (r_p[rs:re] - r0[rs:re]) / h

    return J


def _run_arm_boxed_lm(
    ctx: dict[str, Any],
    x_init: np.ndarray,
    *,
    loss: str,
    f_scale: float,
    max_iter: int,
    ftol: float = 1e-6,
    xtol: float = 1e-6,
) -> tuple[np.ndarray, int]:
    lb = ctx["lb"]
    ub = ctx["ub"]
    n_p = ctx["n_params"]
    x = np.clip(x_init.copy(), lb, ub)
    lam = 1e-3
    nfev = 1

    r, det = _eval_arm_residuals_core(ctx, x, return_details=True)
    slices = det["slices"]
    w, cost = _irls_weights_and_cost(r, loss, f_scale, slices=slices)

    prev_dx: np.ndarray | None = None
    flat_streak = 0
    for _it in range(max_iter):
        J = _compute_arm_jacobian(ctx, x, r, slices)
        wJ = J * w[:, None]
        H = J.T @ wJ
        g = wJ.T @ r

        pinned = (ub - lb) <= 1e-12
        at_lb = (x <= lb + 1e-12) & (g > 0.0)
        at_ub = (x >= ub - 1e-12) & (g < 0.0)
        free = ~(at_lb | at_ub | pinned)
        if not np.any(free):
            break
        H_f = H[np.ix_(free, free)]
        g_f = g[free]
        g_inf = float(np.max(np.abs(g_f)))
        if ftol < 1e-6 and g_inf < 1e-3:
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
            if ctx["idx_map"]["g_start"] >= 0:
                gs = ctx["idx_map"]["g_start"]
                x_new[gs:gs + 3] = _clamp_g_box(x_new[gs:gs + 3])
            step_vec = x_new - x
            step_norm = float(np.linalg.norm(step_vec))
            if step_norm < xtol * (1.0 + float(np.linalg.norm(x))):
                return x_new, nfev
            r_new = _eval_arm_residuals_core(ctx, x_new, return_details=False)
            nfev += 1
            w_new, cost_new = _irls_weights_and_cost(r_new, loss, f_scale, slices=slices)
            if cost_new < cost:
                cost_prev = cost
                x_prev = x
                rel_impr = (cost_prev - cost_new) / max(1.0, cost_prev)
                x, r, w, cost = x_new, r_new, w_new, cost_new
                lam = max(lam * 0.35, 1e-8)
                accepted = True
                # Collinear Aitken acceleration for large-residual IRLS flat valleys
                if prev_dx is not None and lam <= 1e-3:
                    n_prev = float(np.linalg.norm(prev_dx))
                    if n_prev > 1e-9 and step_norm > 1e-7:
                        cos_a = float(np.dot(step_vec, prev_dx)) / (step_norm * n_prev)
                        ratio = step_norm / n_prev
                        if cos_a > 0.95 and 0.45 < ratio < 0.96:
                            alpha0 = min(ratio / (1.0 - ratio), 8.0)
                            jumped = False
                            for alpha in (alpha0, 0.5 * alpha0) if alpha0 > 1.5 else (alpha0,):
                                x_ex = np.clip(x + alpha * step_vec, lb, ub)
                                if ctx["idx_map"]["g_start"] >= 0:
                                    gs = ctx["idx_map"]["g_start"]
                                    x_ex[gs:gs + 3] = _clamp_g_box(x_ex[gs:gs + 3])
                                r_ex = _eval_arm_residuals_core(ctx, x_ex, return_details=False)
                                nfev += 1
                                w_ex, cost_ex = _irls_weights_and_cost(r_ex, loss, f_scale, slices=slices)
                                if cost_ex < cost:
                                    rel_impr = (cost_prev - cost_ex) / max(1.0, cost_prev)
                                    step_norm = float(np.linalg.norm(x_ex - x_prev))
                                    x, r, w, cost = x_ex, r_ex, w_ex, cost_ex
                                    prev_dx = None
                                    flat_streak = 0
                                    jumped = True
                                    break
                            if not jumped:
                                prev_dx = step_vec
                        else:
                            prev_dx = step_vec
                    else:
                        prev_dx = step_vec
                else:
                    prev_dx = step_vec

                if ftol >= 1e-6:
                    if rel_impr < ftol:
                        return x, nfev
                else:
                    if rel_impr < ftol and step_norm < 2e-5 and g_inf < 5e-3:
                        flat_streak += 1
                    else:
                        flat_streak = 0
                    if g_inf < 5e-3 and (
                        (rel_impr < ftol and step_norm < max(1e-5, 10.0 * xtol))
                        or rel_impr < 1e-12
                        or flat_streak >= 3
                    ):
                        return x, nfev
                break
            lam = min(lam * 4.0, 1e8)
        if not accepted:
            break
    return x, nfev


def _compute_arm_ridge_conditioning(
    ctx: dict[str, Any],
    x: np.ndarray,
    r: np.ndarray,
    det: dict[str, Any],
) -> tuple[float, float]:
    """Compute exact Schur-complemented conditioning of (d_sh, l_ua) ridge (or full bone block)."""
    im = ctx["idx_map"]
    J = _compute_arm_jacobian(ctx, x, r, det["slices"])
    # Pure data rows only (exclude PRIOR_*) for honest physical observability check!
    data_mask = np.ones(r.size, dtype=bool)
    for nm, (rs, re) in det["slices"].items():
        if nm.startswith("PRIOR_"):
            data_mask[rs:re] = False
    Jd = J[data_mask]
    if Jd.shape[0] < 4:
        return 999.0, 0.0

    H = Jd.T @ Jd
    if not ctx["lock_bones"] and not ctx["gate_shoulders_distance"]:
        target = [im["l_ua"], im["d_sh"]]
        others = [j for j in range(ctx["n_params"]) if j not in target]
        H_aa = H[np.ix_(target, target)]
        if others:
            H_bb = H[np.ix_(others, others)] + 1e-6 * np.eye(len(others))
            H_ab = H[np.ix_(target, others)]
            try:
                H_eff = H_aa - H_ab @ np.linalg.solve(H_bb, H_ab.T)
            except np.linalg.LinAlgError:
                H_eff = H_aa
        else:
            H_eff = H_aa
        # Normalize to unit diagonal scale? Keep physical meter-sensitivity SVD (scaled to 1 cm = 0.01 m)
        H_cm = H_eff * (0.01 * 0.01)
        eigvals = np.linalg.eigvalsh(0.5 * (H_cm + H_cm.T))
        sv = np.sqrt(np.maximum(eigvals, 0.0))
        sv_min = float(sv[0])
        sv_max = float(sv[-1])
        cond = float(sv_max / max(sv_min, 1e-12)) if sv_min > 1e-12 else 999.0
        return cond, sv_min

    # In AM mode or already-gated mode, report local arm pose Jacobian conditioning
    pose_cols = [im["phi"], im["dy"]]
    if im["g_start"] >= 0:
        pose_cols.extend(range(im["g_start"], im["g_start"] + 3))
    Hp = H[np.ix_(pose_cols, pose_cols)]
    d_scale = np.sqrt(np.maximum(np.diag(Hp), 1e-12))
    Hn = Hp / (d_scale[:, None] * d_scale[None, :])
    eigvals = np.linalg.eigvalsh(0.5 * (Hn + Hn.T))
    sv = np.sqrt(np.maximum(eigvals, 0.0))
    sv_min = float(sv[0])
    sv_max = float(sv[-1])
    cond = float(sv_max / max(sv_min, 1e-12)) if sv_min > 1e-12 else 999.0
    return cond, sv_min


def _compute_arm_3d_bone_fisher(
    ctx: dict[str, Any],
    x: np.ndarray,
    r: np.ndarray,
    det: dict[str, Any],
) -> dict[str, float]:
    """Full 3x3 (l_ua, d_sh, w_sh) Schur-complemented Fisher on IRLS-weighted data rows.

    Marginalizes out grip g, pose (phi, dy, dx, dz), k_sta, and drift on pure data rows
    (PRIOR_* excluded) to report honest data-only uncertainty sig_w_m, cond_3d, and sv_min_3d.
    """
    im = ctx["idx_map"]
    if ctx["lock_bones"]:
        return {"sig_ua_m": 0.0, "sig_d_m": 0.0, "sig_w_m": 0.0, "cond_3d": 1.0, "sv_min_3d": 1.0}

    J = _compute_arm_jacobian(ctx, x, r, det["slices"])
    w_irls, _ = _irls_weights_and_cost(r, "cauchy", 2.5, slices=det["slices"])
    data_mask = np.ones(r.size, dtype=bool)
    for nm, (rs, re) in det["slices"].items():
        if nm.startswith("PRIOR_"):
            data_mask[rs:re] = False
    Jd = J[data_mask]
    wd = w_irls[data_mask]
    if Jd.shape[0] < 4:
        return {"sig_ua_m": 999.0, "sig_d_m": 999.0, "sig_w_m": 999.0, "cond_3d": 999.0, "sv_min_3d": 0.0}

    H = Jd.T @ (Jd * wd[:, None])
    d_sh_gated = bool(ctx.get("gate_shoulders_distance", False))
    if d_sh_gated:
        target = [im["l_ua"], im["w_sh"]]
    else:
        target = [im["l_ua"], im["d_sh"], im["w_sh"]]
    excluded = set(target)
    if d_sh_gated:
        excluded.add(im["d_sh"])
    others = [
        j for j in range(ctx["n_params"])
        if j not in excluded and (ctx["ub"][j] - ctx["lb"][j]) > 1e-12
    ]
    H_aa = H[np.ix_(target, target)]
    if others:
        H_bb = H[np.ix_(others, others)] + 1e-6 * np.eye(len(others))
        H_ab = H[np.ix_(target, others)]
        try:
            H_eff = H_aa - H_ab @ np.linalg.solve(H_bb, H_ab.T)
        except np.linalg.LinAlgError:
            H_eff = H_aa
    else:
        H_eff = H_aa

    H_eff = 0.5 * (H_eff + H_eff.T)
    eigs = np.linalg.eigvalsh(H_eff * 1e-4)
    sv = np.sqrt(np.maximum(eigs, 0.0))
    sv_min = float(sv[0])
    cond = float(sv[-1] / max(sv_min, 1e-12)) if sv_min > 1e-12 else 999.0
    try:
        cov = np.linalg.inv(H_eff + 1e-6 * np.eye(len(target)))
    except np.linalg.LinAlgError:
        cov = np.diag(np.full(len(target), 1e6, dtype=np.float64))

    if d_sh_gated:
        sig_ua_m = math.sqrt(max(float(cov[0, 0]), 0.0))
        sig_d_m = 0.0
        sig_w_m = math.sqrt(max(float(cov[1, 1]), 0.0))
    else:
        sig_ua_m = math.sqrt(max(float(cov[0, 0]), 0.0))
        sig_d_m = math.sqrt(max(float(cov[1, 1]), 0.0))
        sig_w_m = math.sqrt(max(float(cov[2, 2]), 0.0))
    return {
        "sig_ua_m": sig_ua_m,
        "sig_d_m": sig_d_m,
        "sig_w_m": sig_w_m,
        "cond_3d": cond,
        "sv_min_3d": sv_min,
    }


def _compute_w_sh_extra_sigma(sig_w_data_m: float) -> float | None:
    """Continuous excess-uncertainty anchor sigma when data-only sig_w exceeds threshold."""
    if (not np.isfinite(sig_w_data_m)) or sig_w_data_m <= _W_SH_FISHER_THRESH_M:
        return None
    ratio = min(_W_SH_FISHER_RATIO_MAX, float(sig_w_data_m) / _W_SH_FISHER_THRESH_M)
    return _W_SH_PRIOR_SIG_M / math.sqrt(max(ratio * ratio - 1.0, 1e-6))


def _forearm_evidence(
    ctx: dict[str, Any], x: np.ndarray, p_sh: np.ndarray, p_el: np.ndarray, grip: np.ndarray,
) -> dict[str, Any]:
    """Does the wrist predict articulated motion better than a fixed endpoint?

    A moving hand seen from the upper arm must trace the same 3D arc from
    position and from rotation. Compare closure to the measured excursion
    of each ray, so a large unrelated motion cannot create its own evidence.
    Transfer the grip fitted in each half to the other, conditional on the
    solved shoulder and arm. No body ratios or length bounds enter this test.
    """
    used = ctx["w_G"] > 0.0
    w = ctx["w_G"][used]
    if w.size < 2 or not np.all(np.isfinite(w)):
        return {"ok": False, "reason": "no_wrist_motion" if w.size < 2 else "nonfinite_forearm_evidence"}
    w_sum = float(np.sum(w))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        return {"ok": False, "reason": "nonfinite_forearm_evidence"}
    w = w / w_sum
    w3 = w[:, None]
    phi = float(x[ctx["idx_map"]["phi"]])
    board = _rot_y_mat_batch(phi - _eval_drift(ctx, x), ctx["R_ua_raw_G"])[used]
    ctrl = ctx["R_ctrl_G"][used]
    wrist = ctx["p_ctrl_G"][used]
    el = p_el[used]
    sh = p_sh[used]
    if not (
        np.isfinite(phi)
        and np.all(np.isfinite(board))
        and np.all(np.isfinite(ctrl))
        and np.all(np.isfinite(wrist))
        and np.all(np.isfinite(el))
        and np.all(np.isfinite(sh))
        and np.all(np.isfinite(grip))
    ):
        return {"ok": False, "reason": "nonfinite_forearm_evidence"}
    ray = wrist - el

    def power(v: np.ndarray) -> float:
        return float(np.sum(w3 * v * v))

    def excursion(v: np.ndarray) -> float:
        return power(v - np.sum(w3 * v, axis=0))

    # Keep position-only evidence separate. A smaller spread alone does not prove a joint.
    radius = np.linalg.norm(ray, axis=1, keepdims=True)
    shoulder_radius = np.linalg.norm(wrist - sh, axis=1, keepdims=True)
    radius_spread = excursion(radius)
    shoulder_spread = excursion(shoulder_radius)
    result = {"radius_spread_m2": radius_spread, "shoulder_spread_m2": shoulder_spread}
    if not (np.isfinite(radius_spread) and np.isfinite(shoulder_spread)):
        return dict(result, ok=False, reason="nonfinite_forearm_evidence")
    if not ctx["use_varpro_grip"]:
        return dict(result, ok=False, reason="unobserved_wrist_rotation")

    observed = np.einsum("tji,tj->ti", board, ray)
    modeled = np.einsum("tji,tj->ti", board, -(ctrl @ grip))
    local_grip = -np.einsum("tji,tj->ti", ctrl, ray)
    before, after = np.array_split(np.arange(len(w)), 2)
    transferred = np.empty_like(ray)
    for train, test in ((before, after), (after, before)):
        other_grip = np.average(local_grip[train], axis=0, weights=w[train])
        transferred[test] = local_grip[test] - other_grip

    measured = excursion(observed)
    predicted = excursion(modeled)
    residual = power(observed - modeled)
    transfer = power(transferred)
    if not (np.isfinite(measured) and np.isfinite(predicted) and np.isfinite(residual) and np.isfinite(transfer)):
        return dict(result, ok=False, reason="nonfinite_forearm_evidence",
                    measured_m2=measured, predicted_m2=predicted,
                    closure_m2=residual, transfer_m2=transfer)
    supported = max(residual, transfer) < min(measured, predicted)
    return dict(result, ok=bool(supported),
                reason="ok" if supported else "unresolved_forearm_motion",
                measured_m2=measured, predicted_m2=predicted,
                closure_m2=residual, transfer_m2=transfer)


def _summarize_arm(
    ctx: dict[str, Any],
    x: np.ndarray,
    r: np.ndarray,
    det: dict[str, Any],
    *,
    cond_number: float,
    sv_min: float,
    ridge_gated: bool,
    wall_s: float,
    nfev: int,
    pass_log: list[dict[str, Any]] | None = None,
    drift_gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    side = ctx["side"]
    im = ctx["idx_map"]
    phi, dy, dx, dz, l_ua, w_sh, d_sh, k_sta, g = _unpack_arm_params(ctx, x)
    s_z = _get_s_z(ctx, x)
    n_knots = len(ctx["knot_t"])
    eff_dm = ctx["eff_drift_mode"]
    if eff_dm == "linear" and ctx["n_free_k"] == 1:
        rate_rps = float(x[im["drift_start"]])
        drift_full = rate_rps * (ctx["knot_t"] - float(ctx["t0_s"]))
        drift_rate_dpm = float(rate_rps * _RAD2DEG * 60.0)
    elif eff_dm == "spline_t0" and ctx["n_free_k"] > 0:
        drift_full = np.zeros(n_knots, dtype=np.float64)
        th_d = x[im["drift_start"]:im["drift_end"]]
        drift_full[ctx["free_cols"]] = th_d
        drift_full = drift_full - float(ctx["b_ref_drift"] @ th_d)
        span_s = max(float(ctx["knot_t"][-1] - ctx["knot_t"][0]), 1e-6)
        drift_rate_dpm = float((drift_full[-1] - drift_full[0]) / span_s * _RAD2DEG * 60.0)
    else:
        drift_full = np.zeros(n_knots, dtype=np.float64)
        if ctx["n_free_k"] > 0:
            drift_full[ctx["free_cols"]] = x[im["drift_start"]:im["drift_end"]]
        span_s = max(float(ctx["knot_t"][-1] - ctx["knot_t"][0]), 1e-6)
        drift_rate_dpm = float((drift_full[-1] - drift_full[0]) / span_s * _RAD2DEG * 60.0) if n_knots >= 2 else 0.0

    # Metrics (weighted RMS in physical units)
    p_sh, p_el, _ = _eval_sh_el_kinematics(ctx, x)
    forearm = _forearm_evidence(ctx, x, p_sh, p_el, g)
    w_m = ctx["w_G"]
    w_m_sum = max(float(np.sum(w_m)), 1e-12)
    ch = det["channels"]
    arm_rms_cm = float("nan")
    arm_p_ctrl_rms_cm = float("nan")
    el_3d_rms_cm = float("nan")
    el_axis_rms_cm = float("nan")
    # Apples-to-apples 1D controller-to-elbow radial spread: ||p_ctrl - p_el_sh|| - d_mu
    d_pc = np.linalg.norm(ctx["p_ctrl_G"] - p_el, axis=1)
    d_pc_mu = float(np.sum(w_m * d_pc) / w_m_sum)
    arm_p_ctrl_rms_cm = float(math.sqrt(np.sum(w_m * (d_pc - d_pc_mu) ** 2) / w_m_sum) * 100.0)
    if f"ARM_{side}" in ch:
        rw = ch[f"ARM_{side}"]["raw_whitened"]
        wb = ch[f"ARM_{side}"]["w_bal"]
        sig = float(ch[f"ARM_{side}"]["sigma"])
        w_sum = float(np.sum(wb))
        if w_sum > 1e-12:
            if rw.ndim == 2:
                err_m2 = np.sum((rw * sig) ** 2, axis=1)
                el_3d_rms_cm = float(math.sqrt(np.sum(wb * err_m2) / w_sum) * 100.0)
                el_axis_rms_cm = el_3d_rms_cm / math.sqrt(3.0)
                # Apples-to-apples 1D radial residual: ||(p_ctrl + R_ctrl @ g) - p_sh|| - l_ua
                p_el_ctrl = ctx["p_ctrl_G"] + np.einsum("tij,j->ti", ctx["R_ctrl_G"], g)
                d_rad = np.linalg.norm(p_el_ctrl - p_sh, axis=1) - l_ua
                arm_rms_cm = float(math.sqrt(np.sum(w_m * d_rad * d_rad) / w_m_sum) * 100.0)
            else:
                err_m2 = (rw * sig) ** 2
                arm_rms_cm = float(math.sqrt(np.sum(wb * err_m2) / w_sum) * 100.0)

    cha_rms_mps2 = float("nan")
    if f"ARM_{side}_CHA" in ch:
        rw = ch[f"ARM_{side}_CHA"]["raw_whitened"]
        wb = ch[f"ARM_{side}_CHA"]["w_bal"]
        sig = float(ch[f"ARM_{side}_CHA"]["sigma"])
        w_sum = float(np.sum(wb))
        if w_sum > 1e-12:
            err2 = np.sum((rw * sig) ** 2, axis=1) / 3.0
            cha_rms_mps2 = float(math.sqrt(np.sum(wb * err2) / w_sum))

    carry_rms_rps = float("nan")
    if f"ARM_{side}_CARRY" in ch:
        rw = ch[f"ARM_{side}_CARRY"]["raw_whitened"]
        wb = ch[f"ARM_{side}_CARRY"]["w_bal"]
        w_sum = float(np.sum(wb))
        if w_sum > 1e-12:
            # Recover physical rad/s RMS via inv_sig_carry_G
            err_rps = rw / np.maximum(ctx["inv_sig_carry_G"], 1e-9)
            carry_rms_rps = float(math.sqrt(np.sum(wb * err_rps * err_rps) / w_sum))

    # Bent-elbow fraction check (matches live v2 arm_bent_elbow_ok)
    r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
    u_ua = (p_sh - p_el) / max(l_ua, 1e-6)
    f_vec = ctx["p_ctrl_G"] - p_el
    fh = f_vec / np.maximum(np.linalg.norm(f_vec, axis=1), 1e-9)[:, None]
    flex_deg = np.degrees(np.arccos(np.clip(np.sum((-u_ua) * fh, axis=1), -1.0, 1.0)))
    used = w_m > 0.0
    n_bent = int(np.count_nonzero(used & (flex_deg >= 45.0) & (flex_deg <= 135.0)))
    bent_frac = float(n_bent / max(1, int(np.count_nonzero(used))))
    bent_elbow_ok = bool(bent_frac >= 0.08 and n_bent >= 15)

    g_norm_m = float(np.linalg.norm(g)) if ctx["use_varpro_grip"] else float(math.hypot(ctx["anc_bones"]["lower_arm"] + _V2_FALLBACK_HAND_Z, _V2_FALLBACK_HAND_Y))
    g_off_axis_cm = float(math.hypot(g[0], g[1]) * 100.0) if ctx["use_varpro_grip"] else float(_V2_FALLBACK_HAND_Y * 100.0)
    u_ua_m = -l_ua * (r_right @ np.array([0.0, 1.0, 0.0], dtype=np.float64))

    return {
        "side": side,
        "ua_slot": ctx["ua_slot"],
        "ctrl_slot": ctx["ctrl_slot"],
        "available": True,
        "solved": forearm["ok"],
        "reason": forearm["reason"],
        "forearm_evidence": forearm,
        "mode": ctx["mode"],
        "phi_rad": float(_wrap_rad(phi)),
        "phi_deg": float(_wrap_rad(phi) * _RAD2DEG),
        "dy_rad": float(_wrap_rad(dy)),
        "dy_deg": float(_wrap_rad(dy) * _RAD2DEG),
        "dxz_rad": np.array([dx, dz], dtype=np.float64),
        "drift_knots_t_s": ctx["knot_t"].copy(),
        "drift_rad": drift_full,
        "drift_end_rad": float(drift_full[-1]) if n_knots > 0 else 0.0,
        "drift_rate_dpm": drift_rate_dpm,
        "drift_model_effective": eff_dm,
        "seg_info_frac": ctx.get("seg_info_frac", np.zeros(0, dtype=np.float64)).copy(),
        "g_ctrl_to_el_m": g.copy() if ctx["use_varpro_grip"] else np.array([0.0, _V2_FALLBACK_HAND_Y, g_norm_m], dtype=np.float64),
        "g_norm_m": g_norm_m,
        "g_off_axis_cm": g_off_axis_cm,
        "u_ua_m": u_ua_m,
        "upper_arm_m": float(l_ua),
        "lower_arm_m": float(ctx["anc_bones"]["lower_arm"]),
        "shoulders_width_m": float(w_sh),
        "shoulders_width_source": "calibrated_bones" if ctx["lock_bones"] else "optical_only_low_obs",
        "shoulders_width_status": "LOCKED" if ctx["lock_bones"] else "LOW_OBS",
        "shoulders_distance_m": float(d_sh),
        "shoulders_z_m": float(s_z),
        "scurve_m": {
            "c_up_abd": float(_unpack_scurve_params(ctx, x)[0]),
            "c_in_abd": float(_unpack_scurve_params(ctx, x)[1]),
            "c_bk_abd": float(_unpack_scurve_params(ctx, x)[2]),
            "c_up_flx": float(_unpack_scurve_params(ctx, x)[3]),
        },
        "scurve_obs_ok": dict(ctx.get("scurve_obs_ok", {})),
        "mount_twist_source": str(ctx.get("mount_twist_source", "calm_hang_fallback")),
        "mount_twist_info": dict(ctx.get("mount_twist_info", {})),
        "k_sta": float(k_sta),
        "cond_number": float(cond_number),
        "sv_min": float(sv_min),
        "ridge_gated": bool(ridge_gated),
        "arm_rms_cm": arm_rms_cm,
        "arm_p_ctrl_rms_cm": arm_p_ctrl_rms_cm,
        "el_3d_rms_cm": el_3d_rms_cm,
        "el_axis_rms_cm": el_axis_rms_cm,
        "cha_rms_mps2": cha_rms_mps2,
        "carry_rms_rps": carry_rms_rps,
        "bent_elbow_ok": bent_elbow_ok,
        "bent_frac": bent_frac,
        "recovery_excluded_grid": ctx["idx_G"][~used].copy(),
        "ctrl_rot_usable": bool(ctx["ctrl_rot_usable"]),
        "n_clean_geom": int(ctx["n_clean_geom"]),
        "n_clean_cha": int(ctx["n_clean_cha"]),
        "nfev": int(nfev),
        "pass_log": list(pass_log) if pass_log is not None else [],
        "drift_gate": dict(drift_gate) if drift_gate is not None else {},
        "residuals": {
            "vector": r,
            "slices": det["slices"],
            "channels": det["channels"],
        },
        "state_vector": x.copy(),
        "state_meta": {
            "idx_map": dict(ctx["idx_map"]),
            "n_params": int(ctx["n_params"]),
            "lb": ctx["lb"].copy(),
            "ub": ctx["ub"].copy(),
            "knot_t": ctx["knot_t"].copy(),
            "fixed_k": int(ctx["fixed_k"]),
            "free_cols": ctx["free_cols"].copy(),
            "n_free_k": int(ctx["n_free_k"]),
            "lock_bones": bool(ctx["lock_bones"]),
            "anc_bones": dict(ctx["anc_bones"]),
            "use_laidig_carry": bool(ctx["use_laidig_carry"]),
            "use_varpro_grip": bool(ctx["use_varpro_grip"]),
            "use_safe_pocket_sta": bool(ctx["use_safe_pocket_sta"]),
            "r9_drift_model": str(ctx["r9_drift_model"]),
            "r9_drift_short_max_s": float(ctx["r9_drift_short_max_s"]),
            "r9_drift_rate_prior_dpm": float(ctx["r9_drift_rate_prior_dpm"]),
            "eff_drift_mode": str(ctx["eff_drift_mode"]),
            "seg_low_info": ctx.get("seg_low_info", np.zeros(0, dtype=bool)).copy(),
            "seg_info_frac": ctx.get("seg_info_frac", np.zeros(0, dtype=np.float64)).copy(),
            "R_stand_ua": ctx["R_stand_ua"].copy(),
            "mount_twist_source": str(ctx.get("mount_twist_source", "calm_hang_fallback")),
            "mount_twist_info": dict(ctx.get("mount_twist_info", {})),
            "shoulder_evidence": ctx.get("shoulder_evidence"),
            "ctx": ctx,
        },
        "wall_s": float(wall_s),
    }


def _pass_snapshot(
    ctx: dict[str, Any],
    x: np.ndarray,
    *,
    outer: int,
    stage: str,
    nfev: int,
    d_phi_deg: float = 0.0,
    d_dy_deg: float = 0.0,
    d_l_ua_mm: float = 0.0,
) -> dict[str, Any]:
    phi, dy, dx, dz, l_ua, w_sh, d_sh, k_sta, g = _unpack_arm_params(ctx, x)
    dv = _eval_drift(ctx, x)
    return {
        "outer": int(outer),
        "stage": stage,
        "phi_deg": round(float(_wrap_rad(phi) * _RAD2DEG), 3),
        "dy_deg": round(float(_wrap_rad(dy) * _RAD2DEG), 3),
        "dx_deg": round(float(dx * _RAD2DEG), 3),
        "dz_deg": round(float(dz * _RAD2DEG), 3),
        "l_ua_cm": round(float(l_ua * 100.0), 3),
        "w_sh_cm": round(float(w_sh * 100.0), 3),
        "d_sh_cm": round(float(d_sh * 100.0), 3),
        "k_sta": round(float(k_sta), 4),
        "g_norm_cm": round(float(np.linalg.norm(g) * 100.0), 2),
        "drift_span_deg": round(float((np.max(dv) - np.min(dv)) * _RAD2DEG) if dv.size else 0.0, 3),
        "d_phi_deg": round(float(d_phi_deg), 4),
        "d_dy_deg": round(float(d_dy_deg), 4),
        "d_l_ua_mm": round(float(d_l_ua_mm), 3),
        "nfev": int(nfev),
    }


def _cha_block_cost(r: np.ndarray, slices: dict[str, tuple[int, int]], side: str, loss: str, f_scale: float) -> float:
    nm = f"ARM_{side}_CHA"
    if nm not in slices:
        return 0.0
    rs, re = slices[nm]
    rb = r[rs:re]
    if rb.size == 0:
        return 0.0
    z = (rb / f_scale) ** 2
    if loss == "cauchy":
        return float(0.5 * (f_scale * f_scale) * np.sum(np.log1p(z)))
    if loss == "soft_l1":
        return float((f_scale * f_scale) * np.sum(np.sqrt(1.0 + z) - 1.0))
    return float(0.5 * np.sum(rb * rb))


def _eval_linear_drift_cha_gate(
    ctx: dict[str, Any],
    x_zero: np.ndarray,
    *,
    loss: str,
    f_scale: float,
    max_iter: int,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
) -> tuple[np.ndarray, int, bool, dict[str, Any]]:
    """Gate linear or spline_t0 arm drift using dynamic ARM_CHA Fisher ratio & cost drop.

    Accepts nonzero arm drift ONLY when:
      H_cha / H_prior >= _DRIFT_CHA_FISHER_RATIO_MIN
      AND cha_dC = cost_cha(drift=0) - cost_cha(drift=fit) >= _DRIFT_CHA_DC_MIN
    """
    side = ctx["side"]
    im = ctx["idx_map"]
    n_fk = ctx["n_free_k"]
    d0, d1 = im["drift_start"], im["drift_end"]
    if ctx["eff_drift_mode"] not in ("linear", "spline_t0") or n_fk <= 0:
        return x_zero, 0, False, {"active": False, "accepted": False, "reason": "drift_disabled"}

    sig_rate_rps = max((float(ctx["r9_drift_rate_prior_dpm"]) / 60.0) * _DEG2RAD, 1e-9)
    h_prior = 1.0 / (sig_rate_rps * sig_rate_rps)

    r0, det0 = _eval_arm_residuals_core(ctx, x_zero, return_details=True)
    slices0 = det0["slices"]
    nm_cha = f"ARM_{side}_CHA"
    if nm_cha not in slices0 or ctx["n_clean_cha"] < 10:
        return x_zero, 0, False, {
            "active": True, "accepted": False, "reason": "insufficient_cha",
            "fisher_ratio": 0.0, "cha_dC": 0.0,
        }
    w0, _ = _irls_weights_and_cost(r0, loss, f_scale, slices=slices0)
    J0 = _compute_arm_jacobian(ctx, x_zero, r0, slices0)
    rs, re = slices0[nm_cha]
    J_d = J0[rs:re, d0:d1]
    H_cha_d = J_d.T @ (J_d * w0[rs:re, None])
    if n_fk == 1:
        h_cha = float(H_cha_d[0, 0])
    else:
        e_rate = ctx["knot_t"][ctx["free_cols"]] - float(ctx["knot_t"][ctx["fixed_k"]])
        h_cha = float(e_rate @ H_cha_d @ e_rate)
    fisher_ratio = h_cha / max(h_prior, 1e-12)
    cha_c0 = _cha_block_cost(r0, slices0, side, loss, f_scale)

    if fisher_ratio < _DRIFT_CHA_FISHER_RATIO_MIN:
        return x_zero, 0, False, {
            "active": True, "accepted": False, "reason": "low_fisher_ratio",
            "fisher_ratio": round(fisher_ratio, 4), "cha_dC": 0.0,
            "h_cha": round(h_cha, 2), "h_prior": round(h_prior, 2),
        }

    # Test candidate refit with drift unpinned (bones still pinned as caller set them)
    x_cand, nfev_c = _run_arm_boxed_lm(ctx, x_zero, loss=loss, f_scale=f_scale, max_iter=max_iter, ftol=ftol, xtol=xtol)
    r1, det1 = _eval_arm_residuals_core(ctx, x_cand, return_details=True)
    cha_c1 = _cha_block_cost(r1, det1["slices"], side, loss, f_scale)
    cha_dC = cha_c0 - cha_c1
    tot_dt = max(float(ctx["knot_t"][-1] - ctx["knot_t"][0]), 1.0) if len(ctx["knot_t"]) >= 2 else 1.0
    if n_fk == 1:
        rate_dpm = float(x_cand[d0] * _RAD2DEG * 60.0)
        span_deg = float(abs(x_cand[d0]) * tot_dt * _RAD2DEG)
    else:
        full_c = np.zeros(len(ctx["knot_t"]), dtype=np.float64)
        full_c[ctx["free_cols"]] = x_cand[d0:d1]
        rate_dpm = float(((full_c[-1] - full_c[0]) / tot_dt) * _RAD2DEG * 60.0)
        span_deg = float(np.ptp(full_c) * _RAD2DEG)
    if cha_dC >= _DRIFT_CHA_DC_MIN:
        return x_cand, nfev_c, True, {
            "active": True, "accepted": True, "reason": "accepted",
            "fisher_ratio": round(fisher_ratio, 4), "cha_dC": round(cha_dC, 4),
            "h_cha": round(h_cha, 2), "h_prior": round(h_prior, 2),
            "rate_dpm": round(rate_dpm, 4), "span_deg": round(span_deg, 3),
        }
    return x_zero, nfev_c, False, {
        "active": True, "accepted": False, "reason": "low_cha_dC",
        "fisher_ratio": round(fisher_ratio, 4), "cha_dC": round(cha_dC, 4),
        "h_cha": round(h_cha, 2), "h_prior": round(h_prior, 2),
        "cand_rate_dpm": round(rate_dpm, 4), "cand_span_deg": round(span_deg, 3),
    }


def _solve_single_arm(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    fk: dict[str, Any],
    side: str,
    *,
    calibrated_bones_m: dict[str, float] | None,
    use_laidig_carry: bool,
    use_varpro_grip: bool,
    use_safe_pocket_sta: bool,
    r9_drift_model: str,
    r9_drift_short_max_s: float,
    r9_drift_rate_prior_dpm: float,
    decoupled_r9: bool,
    segment_mask: dict[str, np.ndarray] | None,
    init_state: dict[str, Any] | None,
    max_nfev: int,
    c1a_elbow_plane_mode: str = "off",
    c1a_orth_sigma: float = 0.25,
    c1c_calm_hang_r_stand_ua: bool = True,
    c1c_shared_yaw: bool = True,
    c1d_sig_dz_rad: float | None = None,
    c1d_sig_dx_rad: float | None = None,
    ctrl_fault_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mode = "auto_mount" if calibrated_bones_m is not None else "fts"

    ctx = _build_arm_context(
        pipe, r8_out, fk, side,
        calibrated_bones_m=calibrated_bones_m,
        use_laidig_carry=use_laidig_carry,
        use_varpro_grip=use_varpro_grip,
        use_safe_pocket_sta=use_safe_pocket_sta,
        r9_drift_model=r9_drift_model,
        r9_drift_short_max_s=r9_drift_short_max_s,
        r9_drift_rate_prior_dpm=r9_drift_rate_prior_dpm,
        segment_mask=segment_mask,
        init_state=init_state,
        gate_shoulders_distance=False,
        c1a_elbow_plane_mode=c1a_elbow_plane_mode,
        c1a_orth_sigma=c1a_orth_sigma,
        c1c_calm_hang_r_stand_ua=c1c_calm_hang_r_stand_ua,
        c1c_shared_yaw=c1c_shared_yaw,
        c1d_sig_dz_rad=c1d_sig_dz_rad,
        c1d_sig_dx_rad=c1d_sig_dx_rad,
        ctrl_fault_mask=ctrl_fault_mask,
    )
    if isinstance(ctx, str):
        return _empty_arm_result(side, mode, ctx, time.perf_counter() - t0)

    x_cur = ctx["x0"].copy()
    _update_arm_frozen_weights(ctx, x_cur)
    if ctx["eff_drift_mode"] == "spline_t0":
        ctx["seg_low_info"], ctx["seg_info_frac"] = _compute_arm_seg_low_info(ctx)

    it_a = max(15, int(max_nfev))
    it_b = max(10, int(max_nfev) // 2)
    total_nfev = 0
    pass_log: list[dict[str, Any]] = []
    drift_gate_info: dict[str, Any] = {"active": False, "accepted": False, "reason": "drift_disabled"}
    ridge_gated = False
    cond_num = float("nan")
    sv_min = float("nan")

    if not decoupled_r9:
        # Legacy coupled solve (retained for clean A/B comparison)
        ctx["scurve_obs_ok"] = _gate_unexcited_scurve(ctx, x_cur)
        x_cur, nfev_a = _run_arm_boxed_lm(ctx, x_cur, loss="soft_l1", f_scale=2.0, max_iter=it_a, ftol=1e-5, xtol=1e-5)
        _update_arm_frozen_weights(ctx, x_cur)
        x_opt, nfev_b = _run_arm_boxed_lm(ctx, x_cur, loss="cauchy", f_scale=2.5, max_iter=it_b, ftol=1e-8, xtol=1e-8)
        total_nfev = nfev_a + nfev_b

        _update_arm_frozen_weights(ctx, x_opt)
        r_opt, det_opt = _eval_arm_residuals_core(ctx, x_opt, return_details=True)

        # Conditioning gate for b10 (shoulders_distance) <-> b11 (upper_arm) ridge (e.g. 225542)
        cond_num, sv_min = _compute_arm_ridge_conditioning(ctx, x_opt, r_opt, det_opt)
        if (not ctx["lock_bones"]) and (cond_num > _RIDGE_COND_THRESH or sv_min < _RIDGE_SV_MIN_THRESH):
            ridge_gated = True
            ctx_g = _build_arm_context(
                pipe, r8_out, fk, side,
                calibrated_bones_m=calibrated_bones_m,
                use_laidig_carry=use_laidig_carry,
                use_varpro_grip=use_varpro_grip,
                use_safe_pocket_sta=use_safe_pocket_sta,
                r9_drift_model=r9_drift_model,
                r9_drift_short_max_s=r9_drift_short_max_s,
                r9_drift_rate_prior_dpm=r9_drift_rate_prior_dpm,
                segment_mask=segment_mask,
                init_state=init_state,
                gate_shoulders_distance=True,
                c1a_elbow_plane_mode=c1a_elbow_plane_mode,
                c1a_orth_sigma=c1a_orth_sigma,
                c1c_calm_hang_r_stand_ua=c1c_calm_hang_r_stand_ua,
                c1c_shared_yaw=c1c_shared_yaw,
                c1d_sig_dz_rad=c1d_sig_dz_rad,
                c1d_sig_dx_rad=c1d_sig_dx_rad,
                ctrl_fault_mask=ctrl_fault_mask,
            )
            if not isinstance(ctx_g, str):
                x_warm = np.clip(x_opt.copy(), ctx_g["lb"], ctx_g["ub"])
                _update_arm_frozen_weights(ctx_g, x_warm)
                if ctx_g["eff_drift_mode"] == "spline_t0":
                    ctx_g["seg_low_info"], ctx_g["seg_info_frac"] = _compute_arm_seg_low_info(ctx_g)
                x_g, nfev_g = _run_arm_boxed_lm(ctx_g, x_warm, loss="cauchy", f_scale=2.5, max_iter=it_b, ftol=1e-8, xtol=1e-8)
                total_nfev += nfev_g
                _update_arm_frozen_weights(ctx_g, x_g)
                r_opt, det_opt = _eval_arm_residuals_core(ctx_g, x_g, return_details=True)
                ctx, x_opt = ctx_g, x_g
        x_opt = _apply_m2_hinge_twist(ctx, x_opt)
        _update_arm_frozen_weights(ctx, x_opt)
        r_opt, det_opt = _eval_arm_residuals_core(ctx, x_opt, return_details=True)
        pass_log.append(_pass_snapshot(ctx, x_opt, outer=0, stage="coupled", nfev=total_nfev))
    else:
        # 2-Pass Decoupled R9 with exact pos_scale = 1.0 final pose polish in BOTH AM and FTS:
        # Pass 1 (Dynamic Azimuth & Grip): solve (phi, dy, dx, dz, g, [gated linear drift])
        #   with (l_ua, w_sh, d_sh, k_sta) pinned. Outer 0 uses p1_pos_scale (0.50 if
        #   n_clean_cha >= 10 else 1.0) so dynamic ChA/CARRY steer azimuth cleanly;
        #   outer >= 1 and final pose polish run at full pos_scale = 1.0 (ZERO ARM_POS=0 pass).
        # Pass 2 (Rigid-Shoulder Bones & STA, FTS only): solve (l_ua, w_sh, d_sh, k_sta, g)
        #   with (phi, dy, dx, dz, drift) pinned at pos_scale = 1.0.
        im = ctx["idx_map"]
        base_lb = ctx["lb"].copy()
        base_ub = ctx["ub"].copy()
        bone_cols = (
            [im["l_ua"], im["w_sh"], im["d_sh"], im["k_sta"]]
            + ([im["s_z"]] if im.get("s_z", -1) >= 0 else [])
            + [im[nm] for nm in _SCURVE_NAMES if im.get(nm, -1) >= 0]
            if not ctx["lock_bones"]
            else []
        )
        pose_cols = [im["phi"], im["dy"], im["dx"], im["dz"]]
        drift_cols = list(range(im["drift_start"], im["drift_end"]))
        p1_pos_scale = float(_PASS1_POS_SCALE) if ctx["n_clean_cha"] >= 10 else 1.0
        use_linear_gate = bool(ctx["eff_drift_mode"] in ("linear", "spline_t0") and ctx["n_free_k"] > 0)
        drift_locked_zero = False
        prev_p1_phi = float(x_cur[im["phi"]])
        prev_p1_dy = float(x_cur[im["dy"]])

        def _pin(cols: list[int], vals: np.ndarray) -> None:
            for c in cols:
                v = float(np.clip(vals[c], base_lb[c], base_ub[c]))
                ctx["lb"][c] = v
                ctx["ub"][c] = v

        def _restore_bounds() -> None:
            ctx["lb"][:] = base_lb
            ctx["ub"][:] = base_ub
            if drift_locked_zero and drift_cols:
                for c in drift_cols:
                    ctx["lb"][c] = 0.0
                    ctx["ub"][c] = 0.0

        def _run_pose_polish(outer_idx: int, stage_name: str) -> None:
            nonlocal x_cur, total_nfev
            _restore_bounds()
            if bone_cols:
                _pin(bone_cols, x_cur)
            if ctx.get("mount_twist_source") in ("hinge_m2", "calm_hang_fallback") and ctx.get("m2_dy_rad") is not None:
                dy_lock = float(ctx["m2_dy_rad"])
                x_cur[im["dy"]] = dy_lock
                ctx["lb"][im["dy"]] = dy_lock
                ctx["ub"][im["dy"]] = dy_lock
            if drift_locked_zero and drift_cols:
                for c in drift_cols:
                    x_cur[c] = 0.0
            ctx["pos_scale"] = 1.0
            _update_arm_frozen_weights(ctx, x_cur)
            x_pol, nf_pol = _run_arm_boxed_lm(
                ctx, x_cur, loss="cauchy", f_scale=2.5, max_iter=it_b, ftol=1e-8, xtol=1e-8,
            )
            total_nfev += nf_pol
            d_phi_pol = abs(_wrap_rad(float(x_pol[im["phi"]]) - float(x_cur[im["phi"]]))) * _RAD2DEG
            d_dy_pol = abs(_wrap_rad(float(x_pol[im["dy"]]) - float(x_cur[im["dy"]]))) * _RAD2DEG
            x_cur = x_pol
            pass_log.append(_pass_snapshot(
                ctx, x_cur, outer=outer_idx, stage=stage_name, nfev=nf_pol,
                d_phi_deg=d_phi_pol, d_dy_deg=d_dy_pol,
            ))

        max_outer = max(1, _DECOUPLED_MAX_OUTER)
        for outer in range(max_outer):
            # --- Pass 1: Dynamic Azimuth & Grip (bones/STA pinned) ---
            _restore_bounds()
            if bone_cols:
                _pin(bone_cols, x_cur)
            if use_linear_gate and (outer == 0 or drift_locked_zero):
                for c in drift_cols:
                    x_cur[c] = 0.0
                    ctx["lb"][c] = 0.0
                    ctx["ub"][c] = 0.0

            if outer == 0:
                ctx["pos_scale"] = p1_pos_scale
                p1_tol = 1e-6 if p1_pos_scale < 1.0 else 1e-8
                _update_arm_frozen_weights(ctx, x_cur)
                x_p1, nf1a = _run_arm_boxed_lm(ctx, x_cur, loss="soft_l1", f_scale=2.0, max_iter=it_a, ftol=1e-6, xtol=1e-6)
                _update_arm_frozen_weights(ctx, x_p1)
                x_p1, nf1b = _run_arm_boxed_lm(ctx, x_p1, loss="cauchy", f_scale=2.5, max_iter=it_b, ftol=p1_tol, xtol=p1_tol)
                nf1 = nf1a + nf1b

                if use_linear_gate:
                    # Restore drift bounds temporarily inside gate evaluation (bones remain pinned)
                    for c in drift_cols:
                        ctx["lb"][c] = base_lb[c]
                        ctx["ub"][c] = base_ub[c]
                    x_p1, nf_g, accepted, drift_gate_info = _eval_linear_drift_cha_gate(
                        ctx, x_p1, loss="cauchy", f_scale=2.5, max_iter=it_b, ftol=p1_tol, xtol=p1_tol,
                    )
                    nf1 += nf_g
                    drift_locked_zero = not accepted
                    if drift_locked_zero:
                        for c in drift_cols:
                            x_p1[c] = 0.0
            else:
                ctx["pos_scale"] = 1.0
                _update_arm_frozen_weights(ctx, x_cur)
                x_p1, nf1 = _run_arm_boxed_lm(ctx, x_cur, loss="cauchy", f_scale=2.5, max_iter=it_b, ftol=1e-8, xtol=1e-8)

            total_nfev += nf1
            d_phi_deg = abs(_wrap_rad(float(x_p1[im["phi"]]) - prev_p1_phi)) * _RAD2DEG if outer > 0 else 0.0
            d_dy_deg = abs(_wrap_rad(float(x_p1[im["dy"]]) - prev_p1_dy)) * _RAD2DEG if outer > 0 else 0.0
            prev_p1_phi = float(x_p1[im["phi"]])
            prev_p1_dy = float(x_p1[im["dy"]])
            x_cur = x_p1
            ctx["pos_scale"] = 1.0
            # Direct anatomical elbow-hinge mounting M2 = (u_ua_shaft, h_pcb)
            x_cur = _apply_m2_hinge_twist(ctx, x_cur)
            pass_log.append(_pass_snapshot(
                ctx, x_cur, outer=outer, stage="pass1_dyn", nfev=nf1,
                d_phi_deg=d_phi_deg, d_dy_deg=d_dy_deg,
            ))

            if ctx["lock_bones"]:
                # AM: polish pose at exact pos_scale = 1.0 with M2 / calm_hang twist locked (if active)
                if p1_pos_scale < 1.0 or ctx.get("mount_twist_source") in ("hinge_m2", "calm_hang_fallback"):
                    _run_pose_polish(outer, "pass1_pose_polish")
                break

            # --- Pass 2: Rigid-Shoulder Bones & STA (pose/drift pinned) ---
            if outer == 0:
                ctx["scurve_obs_ok"] = _gate_unexcited_scurve(ctx, x_cur, base_lb=base_lb, base_ub=base_ub)
            bones_before = x_cur[bone_cols].copy()
            _restore_bounds()
            _pin(pose_cols + drift_cols, x_cur)
            ctx["pos_scale"] = 1.0
            _update_arm_frozen_weights(ctx, x_cur)
            x_p2, nf2 = _run_arm_boxed_lm(ctx, x_cur, loss="cauchy", f_scale=2.5, max_iter=it_b, ftol=1e-8, xtol=1e-8)
            total_nfev += nf2
            x_cur = x_p2

            # Evaluate ridge conditioning on full unpinned data Jacobian once on outer == 0
            if outer == 0:
                _restore_bounds()
                _update_arm_frozen_weights(ctx, x_cur)
                r_chk, det_chk = _eval_arm_residuals_core(ctx, x_cur, return_details=True)
                cond_num, sv_min = _compute_arm_ridge_conditioning(ctx, x_cur, r_chk, det_chk)
                if cond_num > _RIDGE_COND_THRESH or sv_min < _RIDGE_SV_MIN_THRESH:
                    ridge_gated = True
                    d_sh_pin = float(ctx["anc_bones"]["shoulders_distance"])
                    base_lb[im["d_sh"]] = d_sh_pin - 1e-6
                    base_ub[im["d_sh"]] = d_sh_pin + 1e-6
                    ctx["gate_shoulders_distance"] = True
                    x_cur[im["d_sh"]] = d_sh_pin
                    _restore_bounds()
                    _pin(pose_cols + drift_cols, x_cur)
                    _update_arm_frozen_weights(ctx, x_cur)
                    x_p2g, nf2g = _run_arm_boxed_lm(ctx, x_cur, loss="cauchy", f_scale=2.5, max_iter=it_b, ftol=1e-8, xtol=1e-8)
                    nf2 += nf2g
                    total_nfev += nf2g
                    x_cur = x_p2g

            d_l_ua_mm = abs(float(x_cur[im["l_ua"]]) - float(bones_before[0])) * 1000.0
            max_d_bone_mm = max(
                abs(float(x_cur[im["l_ua"]]) - float(bones_before[0])),
                abs(float(x_cur[im["w_sh"]]) - float(bones_before[1])),
                abs(float(x_cur[im["d_sh"]]) - float(bones_before[2])),
            ) * 1000.0
            d_k_sta = abs(float(x_cur[im["k_sta"]]) - float(bones_before[3]))
            bones_moved = (max_d_bone_mm > 0.25) or (d_k_sta > 1e-3)
            pass_log.append(_pass_snapshot(
                ctx, x_cur, outer=outer, stage="pass2_bones", nfev=nf2,
                d_l_ua_mm=d_l_ua_mm,
            ))

            if outer == 0:
                if (not ridge_gated) and d_l_ua_mm <= _DECOUPLED_LUA_TOL_MM:
                    if (p1_pos_scale < 1.0) or bones_moved:
                        _run_pose_polish(outer, "pass_final_pose")
                    break
            else:
                if (
                    (max(d_phi_deg, d_dy_deg) <= _DECOUPLED_PHI_TOL_DEG and d_l_ua_mm <= _DECOUPLED_LUA_TOL_MM)
                    or outer == max_outer - 1
                ):
                    if bones_moved:
                        _run_pose_polish(outer, "pass_final_pose")
                    break

        # Restore unpinned bounds (except ridge_gated d_sh, zero-gated drift, and locked twist dy) for R12 compatibility
        _restore_bounds()
        if ctx.get("mount_twist_source") in ("hinge_m2", "calm_hang_fallback") and ctx.get("m2_dy_rad") is not None:
            dy_lock = float(ctx["m2_dy_rad"])
            ctx["lb"][im["dy"]] = dy_lock
            ctx["ub"][im["dy"]] = dy_lock
            x_cur[im["dy"]] = dy_lock
        ctx["pos_scale"] = 1.0
        x_opt = np.clip(x_cur, ctx["lb"], ctx["ub"])
        _update_arm_frozen_weights(ctx, x_opt)
        r_opt, det_opt = _eval_arm_residuals_core(ctx, x_opt, return_details=True)
        if not np.isfinite(cond_num):
            cond_num, sv_min = _compute_arm_ridge_conditioning(ctx, x_opt, r_opt, det_opt)

    wall_s = time.perf_counter() - t0
    if ctx["n_clean_geom"] < _MIN_CLEAN_FRAMES:
        return _empty_arm_result(side, mode, "insufficient_clean_geom_frames", wall_s)
    # Freeze recovery edge exclusions for all downstream cached evaluations (R11/R12 parity).
    ctx["recovery_edge"] = None
    return _summarize_arm(
        ctx, x_opt, r_opt, det_opt,
        cond_number=cond_num,
        sv_min=sv_min,
        ridge_gated=ridge_gated,
        wall_s=wall_s,
        nfev=total_nfev,
        pass_log=pass_log,
        drift_gate=drift_gate_info,
    )


# ---------------------------------------------------------------------------
# Fix D: Pure-Kinematic Bilateral Pass 2 & 3x3 Bone Fisher
# ---------------------------------------------------------------------------
def _arm_bone_grip_cols(ctx: dict[str, Any]) -> list[int]:
    im = ctx["idx_map"]
    cols = [im["l_ua"], im["w_sh"], im["d_sh"], im["k_sta"]]
    if im.get("s_z", -1) >= 0:
        cols.append(im["s_z"])
    for sc_nm in _SCURVE_NAMES:
        if im.get(sc_nm, -1) >= 0:
            cols.append(im[sc_nm])
    if im["g_start"] >= 0:
        cols.extend([im["g_start"], im["g_start"] + 1, im["g_start"] + 2])
    return cols


def _valid_si3d_obs(bw: dict[str, Any] | None) -> bool:
    """Return True only when full-3D BCLS CHEST<->UA (<40 deg) width is finite and well-conditioned."""
    if not isinstance(bw, dict):
        return False
    if not bool(bw.get("used_lt40", False)):
        return False
    w_m = bw.get("width_m")
    w_std = bw.get("width_std_m")
    if w_m is None or w_std is None:
        return False
    w_mf = float(w_m)
    w_sf = float(w_std)
    return (
        math.isfinite(w_mf)
        and math.isfinite(w_sf)
        and (0.0 < w_sf <= _SI40_MAX_STD_M)
        and (_W_SH_BOUNDS_M[0] <= w_mf <= _W_SH_BOUNDS_M[1])
    )


def _run_bilateral_pass2_and_polish(
    arms_out: dict[str, dict[str, Any]],
    *,
    max_polish_iter: int = 30,
    bilateral_width_obs: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fast block-diagonal Joint Bilateral Pass 2 + mandatory pos_scale=1.0 pose polish.

    Runs in FTS mode when both arms solve. Reuses each arm's solved ctx directly (preserving
    ridge_gated d_sh pins and ARM_CHA zero-gated drift bounds). Solves the 14-variable
    (L_bones, L_g, R_bones, R_g) block-diagonal LM with pose/drift pinned, coupling L and R
    via soft bilateral consistency priors and 3x3 Fisher excess-uncertainty anchor
    regularization (100% pure-kinematic; zero acceleration-derived bone lengths), followed
    by mandatory per-side pose polish at pos_scale = 1.0.
    """
    t0 = time.perf_counter()
    ctxs: dict[str, dict[str, Any]] = {}
    x_inits: dict[str, np.ndarray] = {}
    fishers: dict[str, dict[str, float]] = {}
    w_obs_extra: dict[str, float | None] = {}

    for s in ("L", "R"):
        arm = arms_out[s]
        ctx = arm["state_meta"]["ctx"]
        x0 = arm["state_vector"].copy()
        ctx["pos_scale"] = 1.0
        _update_arm_frozen_weights(ctx, x0)
        r0, det0 = _eval_arm_residuals_core(ctx, x0, return_details=True)
        f3 = _compute_arm_3d_bone_fisher(ctx, x0, r0, det0)
        ctxs[s] = ctx
        x_inits[s] = x0
        fishers[s] = f3
        # Zero forced eye-height w_sh anchor!
        w_obs_extra[s] = None

    si3d_active = _valid_si3d_obs(bilateral_width_obs)
    si3d_w_m: float | None = None
    si3d_sig_m: float | None = None
    if si3d_active:
        assert bilateral_width_obs is not None
        si3d_w_m = float(bilateral_width_obs["width_m"])
        # Match 0.30 s moving-block BCLS uncertainty (already includes 0.015 m floor)
        # to correlated 100 Hz optical closure rows via exact GLS factor sqrt(corr_s / dt),
        # split sqrt(2) per side so L + R sum to exact 1.0x GLS (matching PRIOR_SCURVE_IMU).
        dt_w = float(ctxs["L"].get("dt_s", 0.01))
        corr_scale_w = math.sqrt(max(_EFF_CORR_TIME_S / max(dt_w, 1e-4), 1.0))
        si3d_sig_m = max(float(bilateral_width_obs["width_std_m"]) / corr_scale_w, 0.002) * math.sqrt(2.0)
        for s in ("L", "R"):
            ctx = ctxs[s]
            iw = ctx["idx_map"]["w_sh"]
            x_inits[s][iw] = float(np.clip(si3d_w_m, ctx["lb"][iw], ctx["ub"][iw]))
            w_obs_extra[s] = float(bilateral_width_obs["width_std_m"])

    colsL = _arm_bone_grip_cols(ctxs["L"])
    colsR = _arm_bone_grip_cols(ctxs["R"])
    nL = len(colsL)
    z = np.concatenate([x_inits["L"][colsL], x_inits["R"][colsR]])
    lb_z = np.concatenate([ctxs["L"]["lb"][colsL], ctxs["R"]["lb"][colsR]])
    ub_z = np.concatenate([ctxs["L"]["ub"][colsL], ctxs["R"]["ub"][colsR]])

    # Pin pose + drift temporarily in ctxs so _compute_arm_jacobian skips them
    saved_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s, cols in (("L", colsL), ("R", colsR)):
        ctx = ctxs[s]
        saved_bounds[s] = (ctx["lb"].copy(), ctx["ub"].copy())
        col_set = set(cols)
        for j in range(ctx["n_params"]):
            if j not in col_set:
                ctx["lb"][j] = x_inits[s][j]
                ctx["ub"][j] = x_inits[s][j]

    # Precompute local indices inside z for s_z and scurve params (bilateral coupling)
    sz_locL = colsL.index(ctxs["L"]["idx_map"]["s_z"]) if ctxs["L"]["idx_map"].get("s_z", -1) >= 0 else -1
    sz_locR = colsR.index(ctxs["R"]["idx_map"]["s_z"]) if ctxs["R"]["idx_map"].get("s_z", -1) >= 0 else -1
    sc_loc_pairs = [
        (colsL.index(ctxs["L"]["idx_map"][nm]), colsR.index(ctxs["R"]["idx_map"][nm]))
        for nm in _SCURVE_NAMES
        if (
            ctxs["L"]["idx_map"].get(nm, -1) >= 0
            and ctxs["R"]["idx_map"].get(nm, -1) >= 0
            and (saved_bounds["L"][1][ctxs["L"]["idx_map"][nm]] - saved_bounds["L"][0][ctxs["L"]["idx_map"][nm]]) > 1e-9
            and (saved_bounds["R"][1][ctxs["R"]["idx_map"][nm]] - saved_bounds["R"][0][ctxs["R"]["idx_map"][nm]]) > 1e-9
        )
    ]

    # Local indices inside z: [0:l_ua, 1:w_sh, 2:d_sh, 3:k_sta, ...] for L; +nL for R
    def _extra_res_and_jac(zv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows: list[float] = []
        jrows: list[np.ndarray] = []
        uaL, wL, dL = float(zv[0]), float(zv[1]), float(zv[2])
        uaR, wR, dR = float(zv[nL + 0]), float(zv[nL + 1]), float(zv[nL + 2])
        # Soft inverse-variance full-3D BCLS CHEST<->UA width residual (NO hard pin!)
        if si3d_active and si3d_w_m is not None and si3d_sig_m is not None:
            for jw, wv in ((1, wL), (nL + 1, wR)):
                rows.append((wv - si3d_w_m) / si3d_sig_m)
                jr = np.zeros(z.size, dtype=np.float64)
                jr[jw] = 1.0 / si3d_sig_m
                jrows.append(jr)

        # Soft bilateral consistency (allows genuine L/R asymmetry without noise splits)
        rows.append((wL - wR) / _BILAT_SIG_W_SH_M)
        jr = np.zeros(z.size, dtype=np.float64)
        jr[1] = 1.0 / _BILAT_SIG_W_SH_M
        jr[nL + 1] = -1.0 / _BILAT_SIG_W_SH_M
        jrows.append(jr)

        rows.append((uaL - uaR) / _BILAT_SIG_L_UA_M)
        jr = np.zeros(z.size, dtype=np.float64)
        jr[0] = 1.0 / _BILAT_SIG_L_UA_M
        jr[nL + 0] = -1.0 / _BILAT_SIG_L_UA_M
        jrows.append(jr)

        rows.append((dL - dR) / _BILAT_SIG_D_SH_M)
        jr = np.zeros(z.size, dtype=np.float64)
        jr[2] = 1.0 / _BILAT_SIG_D_SH_M
        jr[nL + 2] = -1.0 / _BILAT_SIG_D_SH_M
        jrows.append(jr)

        if sz_locL >= 0 and sz_locR >= 0:
            rows.append((float(zv[sz_locL]) - float(zv[nL + sz_locR])) / _BILAT_SIG_S_Z_M)
            jr = np.zeros(z.size, dtype=np.float64)
            jr[sz_locL] = 1.0 / _BILAT_SIG_S_Z_M
            jr[nL + sz_locR] = -1.0 / _BILAT_SIG_S_Z_M
            jrows.append(jr)

        for iL_sc, iR_sc in sc_loc_pairs:
            rows.append((float(zv[iL_sc]) - float(zv[nL + iR_sc])) / _BILAT_SIG_SCURVE_M)
            jr = np.zeros(z.size, dtype=np.float64)
            jr[iL_sc] = 1.0 / _BILAT_SIG_SCURVE_M
            jr[nL + iR_sc] = -1.0 / _BILAT_SIG_SCURVE_M
            jrows.append(jr)

        rE = np.array(rows, dtype=np.float64)
        JE = np.vstack(jrows) if jrows else np.zeros((0, z.size), dtype=np.float64)
        return rE, JE

    def _eval_state(zv: np.ndarray):
        xL = x_inits["L"].copy()
        xL[colsL] = zv[:nL]
        xR = x_inits["R"].copy()
        xR[colsR] = zv[nL:]
        rL, dL = _eval_arm_residuals_core(ctxs["L"], xL, return_details=True)
        rR, dR = _eval_arm_residuals_core(ctxs["R"], xR, return_details=True)
        wL, cL = _irls_weights_and_cost(rL, "cauchy", 2.5, slices=dL["slices"])
        wR, cR = _irls_weights_and_cost(rR, "cauchy", 2.5, slices=dR["slices"])
        rE, JE = _extra_res_and_jac(zv)
        cE = float(0.5 * np.sum(rE * rE))
        return xL, xR, rL, dL, wL, rR, dR, wR, rE, JE, cL + cR + cE

    z = np.clip(z, lb_z, ub_z)
    xL, xR, rL, dL, wL, rR, dR, wR, rE, JE, cost = _eval_state(z)
    bilat_nfev = 1
    lam = 1e-3
    for _it in range(25):
        JL_full = _compute_arm_jacobian(ctxs["L"], xL, rL, dL["slices"])[:, colsL]
        JR_full = _compute_arm_jacobian(ctxs["R"], xR, rR, dR["slices"])[:, colsR]
        H = np.zeros((z.size, z.size), dtype=np.float64)
        g = np.zeros(z.size, dtype=np.float64)
        H[:nL, :nL] = JL_full.T @ (JL_full * wL[:, None])
        H[nL:, nL:] = JR_full.T @ (JR_full * wR[:, None])
        g[:nL] = (JL_full * wL[:, None]).T @ rL
        g[nL:] = (JR_full * wR[:, None]).T @ rR
        if JE.shape[0] > 0:
            H += JE.T @ JE
            g += JE.T @ rE

        free = ~(
            ((ub_z - lb_z) <= 1e-12)
            | ((z <= lb_z + 1e-12) & (g > 0.0))
            | ((z >= ub_z - 1e-12) & (g < 0.0))
        )
        if not np.any(free):
            break
        Hf = H[np.ix_(free, free)]
        gf = g[free]
        if float(np.max(np.abs(gf))) < 1e-3:
            break
        diag = np.maximum(np.diag(Hf), 1e-6)
        acc = False
        converged = False
        for _ in range(8):
            try:
                dz_f = -np.linalg.solve(Hf + np.diag(lam * diag + 1e-9), gf)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e8)
                continue
            dz = np.zeros_like(z)
            dz[free] = dz_f
            zn = np.clip(z + dz, lb_z, ub_z)
            st_n = _eval_state(zn)
            bilat_nfev += 1
            if st_n[-1] < cost:
                rel = (cost - st_n[-1]) / max(1.0, cost)
                z = zn
                xL, xR, rL, dL, wL, rR, dR, wR, rE, JE, cost = st_n
                lam = max(lam * 0.35, 1e-8)
                acc = True
                if rel < 1e-8:
                    converged = True
                break
            lam = min(lam * 4.0, 1e8)
        if not acc or converged:
            break

    bilat_wall_s = time.perf_counter() - t0
    out_arms: dict[str, dict[str, Any]] = {}
    for s, xb in (("L", xL), ("R", xR)):
        t_side = time.perf_counter()
        prev_arm = arms_out[s]
        ctx = ctxs[s]
        ctx["lb"][:], ctx["ub"][:] = saved_bounds[s]
        im = ctx["idx_map"]
        lb0 = ctx["lb"].copy()
        ub0 = ctx["ub"].copy()
        pin_bones = [im["l_ua"], im["w_sh"], im["d_sh"], im["k_sta"]]
        if im.get("s_z", -1) >= 0:
            pin_bones.append(im["s_z"])
        for sc_nm in _SCURVE_NAMES:
            if im.get(sc_nm, -1) >= 0:
                pin_bones.append(im[sc_nm])
        for bc in pin_bones:
            v = float(np.clip(xb[bc], lb0[bc], ub0[bc]))
            ctx["lb"][bc] = v
            ctx["ub"][bc] = v
        if ctx.get("mount_twist_source") in ("hinge_m2", "calm_hang_fallback") and ctx.get("m2_dy_rad") is not None:
            dy_lock = float(ctx["m2_dy_rad"])
            xb[im["dy"]] = dy_lock
            ctx["lb"][im["dy"]] = dy_lock
            ctx["ub"][im["dy"]] = dy_lock
        ctx["pos_scale"] = 1.0
        _update_arm_frozen_weights(ctx, xb)
        x_fin, nf_pol = _run_arm_boxed_lm(
            ctx, xb, loss="cauchy", f_scale=2.5, max_iter=max_polish_iter, ftol=1e-8, xtol=1e-8,
        )
        ctx["lb"][:] = lb0
        ctx["ub"][:] = ub0
        if ctx.get("mount_twist_source") in ("hinge_m2", "calm_hang_fallback") and ctx.get("m2_dy_rad") is not None:
            dy_lock = float(ctx["m2_dy_rad"])
            ctx["lb"][im["dy"]] = dy_lock
            ctx["ub"][im["dy"]] = dy_lock
            x_fin[im["dy"]] = dy_lock
        x_fin = np.clip(x_fin, ctx["lb"], ctx["ub"])
        _update_arm_frozen_weights(ctx, x_fin)
        r_fin, det_fin = _eval_arm_residuals_core(ctx, x_fin, return_details=True)
        f3_fin = _compute_arm_3d_bone_fisher(ctx, x_fin, r_fin, det_fin)

        pass_log = list(prev_arm.get("pass_log", []))
        pass_log.append(_pass_snapshot(ctx, xb, outer=99, stage="bilat_pass2_bones", nfev=bilat_nfev))
        d_phi_pol = abs(_wrap_rad(float(x_fin[im["phi"]]) - float(xb[im["phi"]]))) * _RAD2DEG
        d_dy_pol = abs(_wrap_rad(float(x_fin[im["dy"]]) - float(xb[im["dy"]]))) * _RAD2DEG
        pass_log.append(_pass_snapshot(
            ctx, x_fin, outer=99, stage="bilat_pose_polish", nfev=nf_pol,
            d_phi_deg=d_phi_pol, d_dy_deg=d_dy_pol,
        ))
        side_wall = float(prev_arm.get("wall_s", 0.0)) + 0.5 * bilat_wall_s + (time.perf_counter() - t_side)
        side_nfev = int(prev_arm.get("nfev", 0)) + bilat_nfev + int(nf_pol)
        out_s = _summarize_arm(
            ctx, x_fin, r_fin, det_fin,
            cond_number=f3_fin["cond_3d"],
            sv_min=f3_fin["sv_min_3d"],
            ridge_gated=bool(prev_arm.get("ridge_gated", False)),
            wall_s=side_wall,
            nfev=side_nfev,
            pass_log=pass_log,
            drift_gate=prev_arm.get("drift_gate"),
        )
        out_s["fisher_3d"] = f3_fin
        out_s["w_sh_extra_sig_m"] = w_obs_extra[s]
        out_s["shoulders_width_source"] = (
            str(bilateral_width_obs.get("source_3d", "chest_ua_3d_body35hz"))
            if (si3d_active and isinstance(bilateral_width_obs, dict))
            else "optical_only_low_obs"
        )
        out_s["shoulders_width_status"] = "OBSERVED" if si3d_active else "LOW_OBS"
        out_arms[s] = out_s

    return out_arms


def _run_single_arm_w_fisher_refine(
    arm: dict[str, Any],
    *,
    max_polish_iter: int = 30,
) -> dict[str, Any]:
    """Single-arm FTS fallback: apply 3x3 Fisher w_sh excess-uncertainty anchor if needed."""
    t0 = time.perf_counter()
    ctx = arm["state_meta"]["ctx"]
    x0 = arm["state_vector"].copy()
    ctx["pos_scale"] = 1.0
    _update_arm_frozen_weights(ctx, x0)
    r0, det0 = _eval_arm_residuals_core(ctx, x0, return_details=True)
    f3 = _compute_arm_3d_bone_fisher(ctx, x0, r0, det0)
    # Zero forced eye-height w_sh anchor in prior-free mode
    out_s = dict(arm)
    out_s["fisher_3d"] = f3
    out_s["w_sh_extra_sig_m"] = None
    return out_s

    cols = _arm_bone_grip_cols(ctx)
    z = x0[cols].copy()
    lb_z = ctx["lb"][cols].copy()
    ub_z = ctx["ub"][cols].copy()
    saved_lb = ctx["lb"].copy()
    saved_ub = ctx["ub"].copy()
    col_set = set(cols)
    for j in range(ctx["n_params"]):
        if j not in col_set:
            ctx["lb"][j] = x0[j]
            ctx["ub"][j] = x0[j]

    anc_w = float(ctx["anc_bones"]["shoulders_width"])

    def _eval_one(zv: np.ndarray):
        xv = x0.copy()
        xv[cols] = zv
        rv, dv = _eval_arm_residuals_core(ctx, xv, return_details=True)
        wv, cv = _irls_weights_and_cost(rv, "cauchy", 2.5, slices=dv["slices"])
        r_ex = (float(zv[1]) - anc_w) / sig_ex
        return xv, rv, dv, wv, r_ex, cv + 0.5 * r_ex * r_ex

    z = np.clip(z, lb_z, ub_z)
    xv, rv, dv, wv, r_ex, cost = _eval_one(z)
    nfev_ex = 1
    lam = 1e-3
    for _it in range(25):
        J_sub = _compute_arm_jacobian(ctx, xv, rv, dv["slices"])[:, cols]
        H = J_sub.T @ (J_sub * wv[:, None])
        g = (J_sub * wv[:, None]).T @ rv
        H[1, 1] += 1.0 / (sig_ex * sig_ex)
        g[1] += r_ex / sig_ex
        free = ~(
            ((ub_z - lb_z) <= 1e-12)
            | ((z <= lb_z + 1e-12) & (g > 0.0))
            | ((z >= ub_z - 1e-12) & (g < 0.0))
        )
        if not np.any(free):
            break
        Hf = H[np.ix_(free, free)]
        gf = g[free]
        if float(np.max(np.abs(gf))) < 1e-3:
            break
        diag = np.maximum(np.diag(Hf), 1e-6)
        acc = False
        converged = False
        for _ in range(8):
            try:
                dz_f = -np.linalg.solve(Hf + np.diag(lam * diag + 1e-9), gf)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e8)
                continue
            dz = np.zeros_like(z)
            dz[free] = dz_f
            zn = np.clip(z + dz, lb_z, ub_z)
            st_n = _eval_one(zn)
            nfev_ex += 1
            if st_n[-1] < cost:
                rel = (cost - st_n[-1]) / max(1.0, cost)
                z = zn
                xv, rv, dv, wv, r_ex, cost = st_n
                lam = max(lam * 0.35, 1e-8)
                acc = True
                if rel < 1e-8:
                    converged = True
                break
            lam = min(lam * 4.0, 1e8)
        if not acc or converged:
            break

    ctx["lb"][:] = saved_lb
    ctx["ub"][:] = saved_ub
    im = ctx["idx_map"]
    pin_s = [im["l_ua"], im["w_sh"], im["d_sh"], im["k_sta"]]
    if im.get("s_z", -1) >= 0:
        pin_s.append(im["s_z"])
    for sc_nm in _SCURVE_NAMES:
        if im.get(sc_nm, -1) >= 0:
            pin_s.append(im[sc_nm])
    for bc in pin_s:
        v = float(np.clip(xv[bc], saved_lb[bc], saved_ub[bc]))
        ctx["lb"][bc] = v
        ctx["ub"][bc] = v
    ctx["pos_scale"] = 1.0
    _update_arm_frozen_weights(ctx, xv)
    x_fin, nf_pol = _run_arm_boxed_lm(
        ctx, xv, loss="cauchy", f_scale=2.5, max_iter=max_polish_iter, ftol=1e-8, xtol=1e-8,
    )
    ctx["lb"][:] = saved_lb
    ctx["ub"][:] = saved_ub
    x_fin = np.clip(x_fin, ctx["lb"], ctx["ub"])
    _update_arm_frozen_weights(ctx, x_fin)
    r_fin, det_fin = _eval_arm_residuals_core(ctx, x_fin, return_details=True)
    f3_fin = _compute_arm_3d_bone_fisher(ctx, x_fin, r_fin, det_fin)

    pass_log = list(arm.get("pass_log", []))
    pass_log.append(_pass_snapshot(ctx, xv, outer=99, stage="single_w_fisher_bones", nfev=nfev_ex))
    d_phi_pol = abs(_wrap_rad(float(x_fin[im["phi"]]) - float(xv[im["phi"]]))) * _RAD2DEG
    d_dy_pol = abs(_wrap_rad(float(x_fin[im["dy"]]) - float(xv[im["dy"]]))) * _RAD2DEG
    pass_log.append(_pass_snapshot(
        ctx, x_fin, outer=99, stage="single_w_fisher_polish", nfev=nf_pol,
        d_phi_deg=d_phi_pol, d_dy_deg=d_dy_pol,
    ))
    out_s = _summarize_arm(
        ctx, x_fin, r_fin, det_fin,
        cond_number=f3_fin["cond_3d"],
        sv_min=f3_fin["sv_min_3d"],
        ridge_gated=bool(arm.get("ridge_gated", False)),
        wall_s=float(arm.get("wall_s", 0.0)) + (time.perf_counter() - t0),
        nfev=int(arm.get("nfev", 0)) + nfev_ex + int(nf_pol),
        pass_log=pass_log,
        drift_gate=arm.get("drift_gate"),
    )
    out_s["fisher_3d"] = f3_fin
    out_s["w_sh_extra_sig_m"] = sig_ex
    return out_s


# ---------------------------------------------------------------------------
# Public API: Stage R9 Solver & Residual Evaluator (for R10 / R11 / R12)
# ---------------------------------------------------------------------------
def run_r9_arms_solve(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    use_laidig_carry: bool = True,
    use_varpro_grip: bool = True,
    use_safe_pocket_sta: bool = True,
    use_shoulder_inertia: bool = True,
    use_bilateral_width_prior: bool | None = None,
    bilateral_support_all: bool = True,
    r9_drift_model: str = "linear_short",
    r9_drift_short_max_s: float = _DEFAULT_R9_DRIFT_SHORT_MAX_S,
    r9_drift_rate_prior_dpm: float = _DEFAULT_R9_DRIFT_RATE_PRIOR_DPM,
    decoupled_r9: bool = True,
    segment_mask: dict[str, np.ndarray] | None = None,
    init_state: dict[str, Any] | None = None,
    max_nfev: int = 80,
    c1a_elbow_plane_mode: str = "off",
    c1a_orth_sigma: float = 0.25,
    c1b_exclude_ctrl_glides: bool = True,
    c1b_si_mask_arm_r10: bool = False,
    c1c_calm_hang_r_stand_ua: bool = True,
    c1c_shared_yaw: bool = True,
    c1d_sig_dz_rad: float | None = None,
    c1d_sig_dx_rad: float | None = None,
) -> dict[str, Any]:
    """Run Stage R9 Left/Right arms solve (with FTS Bilateral Pass 2). Zero leakage into R8."""
    t0 = time.perf_counter()
    mode = "auto_mount" if calibrated_bones_m is not None else "fts"
    eff_bilat_w = (
        _DEFAULT_USE_BILATERAL_WIDTH_PRIOR
        if use_bilateral_width_prior is None
        else bool(use_bilateral_width_prior)
    )
    fk = compute_body_fk(pipe, r8_out)

    ctrl_fault_mask: dict[str, np.ndarray] | None = None
    ctrl_fault_info: dict[str, Any] = {}
    if c1b_exclude_ctrl_glides:
        dt_s = float(pipe["r6"]["dt_s"])
        pre_cfm = pipe.get("ctrl_fault_mask")
        pre_cfi = pipe.get("ctrl_fault_info")
        ctrl_fault_mask = {}
        for s in ("L", "R"):
            cs = f"{s}_CTRL"
            if isinstance(pre_cfm, dict) and cs in pre_cfm:
                mk = np.asarray(pre_cfm[cs], dtype=bool).copy()
                info = dict(pre_cfi[cs]) if (isinstance(pre_cfi, dict) and cs in pre_cfi and isinstance(pre_cfi[cs], dict)) else {"active": True, "n_flagged": int(np.sum(~mk))}
            else:
                mk, info = _detect_ctrl_glide_mask(pipe, cs, dt_s)
            ctrl_fault_mask[cs] = mk
            ctrl_fault_info[cs] = info

    evidence = None
    if calibrated_bones_m is None and use_shoulder_inertia:
        evidence = observe_shoulders(
            pipe,
            r8_out,
            segment_mask,
            _EFF_CORR_TIME_S,
            include_bilateral_width=eff_bilat_w,
            support_on_all_valid=bool(bilateral_support_all),
            ctrl_fault_mask=ctrl_fault_mask,
            mask_arm_r10_in_bilat=bool(c1b_si_mask_arm_r10),
        )
        pipe = dict(pipe, _shoulder_evidence=evidence)
    else:
        pipe = dict(pipe, _shoulder_evidence=None)

    arms_out: dict[str, dict[str, Any]] = {}
    for side in ("L", "R"):
        side_init = None
        if init_state is not None:
            if side in init_state and isinstance(init_state[side], dict):
                side_init = init_state[side]
            elif "arms" in init_state and isinstance(init_state["arms"], dict) and side in init_state["arms"]:
                side_init = init_state["arms"][side]
        arms_out[side] = _solve_single_arm(
            pipe, r8_out, fk, side,
            calibrated_bones_m=calibrated_bones_m,
            use_laidig_carry=use_laidig_carry,
            use_varpro_grip=use_varpro_grip,
            use_safe_pocket_sta=use_safe_pocket_sta,
            r9_drift_model=r9_drift_model,
            r9_drift_short_max_s=r9_drift_short_max_s,
            r9_drift_rate_prior_dpm=r9_drift_rate_prior_dpm,
            decoupled_r9=decoupled_r9,
            segment_mask=segment_mask,
            init_state=side_init,
            max_nfev=max_nfev,
            c1a_elbow_plane_mode=c1a_elbow_plane_mode,
            c1a_orth_sigma=c1a_orth_sigma,
            c1c_calm_hang_r_stand_ua=c1c_calm_hang_r_stand_ua,
            c1c_shared_yaw=c1c_shared_yaw,
            c1d_sig_dz_rad=c1d_sig_dz_rad,
            c1d_sig_dx_rad=c1d_sig_dx_rad,
            ctrl_fault_mask=ctrl_fault_mask,
        )

    if calibrated_bones_m is None:
        max_pol = max(12, min(30, int(max_nfev // 2)))
        bilat_w_obs = (
            evidence.get("bilateral_width")
            if (isinstance(evidence, dict) and eff_bilat_w)
            else None
        )
        if arms_out["L"]["solved"] and arms_out["R"]["solved"]:
            mut_ctx_keys = (
                "lb", "ub", "pos_scale", "w_G", "sqrt_wG", "ok_cha_G",
                "n_clean_geom", "n_clean_cha", "w_elev_G", "w_sta_G",
                "w_bend_G", "w_c1a_G", "w_carry_G", "inv_sig_carry_G",
                "g_varpro_fixed", "recovery_edge",
            )
            saved_ctxs = {
                s: {
                    k: (v.copy() if isinstance(v, np.ndarray) else v)
                    for k, v in ctx_s.items()
                    if k in mut_ctx_keys
                }
                for s in ("L", "R")
                for ctx_s in (arms_out[s].get("state_meta", {}).get("ctx"),)
                if ctx_s is not None
            }
            bilat_arms = _run_bilateral_pass2_and_polish(
                arms_out,
                max_polish_iter=max_pol,
                bilateral_width_obs=bilat_w_obs,
            )
            # A failed joint polish cannot contaminate the independent side.
            if all(bilat_arms[s]["solved"] for s in ("L", "R")):
                arms_out = bilat_arms
            else:
                for side in ("L", "R"):
                    if side in saved_ctxs:
                        arms_out[side]["state_meta"]["ctx"].update(saved_ctxs[side])
                    arms_out[side] = _run_single_arm_w_fisher_refine(
                        arms_out[side], max_polish_iter=max_pol,
                    )
        else:
            for side in ("L", "R"):
                if arms_out[side]["solved"]:
                    arms_out[side] = _run_single_arm_w_fisher_refine(
                        arms_out[side], max_polish_iter=max_pol,
                    )

    # R10 may still isolate a local failure and re-run R9. Keep its residual
    # channels, but never export a failed wrist fit as a bone or mounting.
    for side, arm in arms_out.items():
        if arm["available"] and not arm["solved"]:
            unavailable = _empty_arm_result(side, mode, arm["reason"], arm["wall_s"])
            unavailable.update(available=True, forearm_evidence=arm["forearm_evidence"],
                               residuals=arm["residuals"], arm_rms_cm=arm["arm_rms_cm"],
                               el_3d_rms_cm=arm["el_3d_rms_cm"])
            arms_out[side] = unavailable
    arms_present = [s for s in ("L", "R") if arms_out[s]["available"]]
    arms_solved = [s for s in ("L", "R") if arms_out[s]["solved"]]
    top_residuals = {
        f"ARM_{s}": arms_out[s]["residuals"]
        for s in ("L", "R")
        if arms_out[s]["solved"]
    }
    if calibrated_bones_m is not None:
        top_w_src = "calibrated_bones"
        top_w_status = "LOCKED"
    elif arms_solved:
        top_w_src = str(arms_out[arms_solved[0]].get("shoulders_width_source", "optical_only_low_obs"))
        top_w_status = str(arms_out[arms_solved[0]].get("shoulders_width_status", "LOW_OBS"))
    else:
        top_w_src = "unavailable"
        top_w_status = "UNAVAILABLE"
    return {
        "mode": mode,
        "lock_cal_bones": calibrated_bones_m is not None,
        "eye_height_m": float(r8_out.get("eye_height_m", float("nan"))),
        "shoulders_width_source": top_w_src,
        "shoulders_width_status": top_w_status,
        "options": {
            "use_laidig_carry": bool(use_laidig_carry),
            "use_varpro_grip": bool(use_varpro_grip),
            "use_safe_pocket_sta": bool(use_safe_pocket_sta),
            "use_shoulder_inertia": bool(use_shoulder_inertia),
            "use_bilateral_width_prior": bool(eff_bilat_w),
            "bilateral_support_all": bool(bilateral_support_all),
            "r9_drift_model": str(r9_drift_model),
            "r9_drift_short_max_s": float(r9_drift_short_max_s),
            "r9_drift_rate_prior_dpm": float(r9_drift_rate_prior_dpm),
            "decoupled_r9": bool(decoupled_r9),
            "c1a_elbow_plane_mode": str(c1a_elbow_plane_mode),
            "c1a_orth_sigma": float(c1a_orth_sigma),
            "c1b_exclude_ctrl_glides": bool(c1b_exclude_ctrl_glides),
            "c1b_si_mask_arm_r10": bool(c1b_si_mask_arm_r10),
            "c1c_calm_hang_r_stand_ua": bool(c1c_calm_hang_r_stand_ua),
            "c1c_shared_yaw": bool(c1c_shared_yaw),
            "c1d_sig_dz_rad": c1d_sig_dz_rad,
            "c1d_sig_dx_rad": c1d_sig_dx_rad,
        },
        "ctrl_fault_info": ctrl_fault_info,
        "shoulder_evidence": evidence,
        "arms_present": arms_present,
        "arms_solved": arms_solved,
        "arms": arms_out,
        "L": arms_out["L"],
        "R": arms_out["R"],
        "residuals": top_residuals,
        "wall_s": float(time.perf_counter() - t0),
    }


def _has_active_segment_mask(segment_mask: dict[str, np.ndarray] | None) -> bool:
    """Return True only when segment_mask actually masks at least one sample."""
    if not segment_mask:
        return False
    for arr in segment_mask.values():
        if arr is not None and not bool(np.all(np.asarray(arr, dtype=bool))):
            return True
    return False


def build_r9_eval_ctx(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    side: str,
    state_dict: dict[str, Any],
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    use_laidig_carry: bool = True,
    use_varpro_grip: bool = True,
    use_safe_pocket_sta: bool = True,
    r9_drift_model: str = "linear_short",
    r9_drift_short_max_s: float = _DEFAULT_R9_DRIFT_SHORT_MAX_S,
    r9_drift_rate_prior_dpm: float = _DEFAULT_R9_DRIFT_RATE_PRIOR_DPM,
    segment_mask: dict[str, np.ndarray] | None = None,
    fk: dict[str, Any] | None = None,
) -> dict[str, Any] | str:
    """Build a reusable R9 evaluation context matching evaluate_r9_residuals."""
    if fk is None:
        fk = compute_body_fk(pipe, r8_out)
    cal_b = calibrated_bones_m
    sm = state_dict.get("state_meta", {})
    if cal_b is None and state_dict.get("mode") == "auto_mount":
        cal_b = sm.get("anc_bones")
        if cal_b is None and "ctx" in sm:
            cal_b = sm["ctx"].get("anc_bones")
    eff_mask = segment_mask if _has_active_segment_mask(segment_mask) else None
    if cal_b is None:
        if "shoulder_evidence" in sm:
            ev_re = sm["shoulder_evidence"]
        else:
            ev_re = observe_shoulders(
                pipe, r8_out, eff_mask, _EFF_CORR_TIME_S, include_bilateral_width=False
            )
        pipe = dict(pipe, _shoulder_evidence=ev_re)
    else:
        pipe = dict(pipe, _shoulder_evidence=None)
    ctx = _build_arm_context(
        pipe, r8_out, fk, side,
        calibrated_bones_m=cal_b,
        use_laidig_carry=sm.get("use_laidig_carry", use_laidig_carry),
        use_varpro_grip=sm.get("use_varpro_grip", use_varpro_grip),
        use_safe_pocket_sta=sm.get("use_safe_pocket_sta", use_safe_pocket_sta),
        r9_drift_model=sm.get("r9_drift_model", r9_drift_model),
        r9_drift_short_max_s=sm.get("r9_drift_short_max_s", r9_drift_short_max_s),
        r9_drift_rate_prior_dpm=sm.get("r9_drift_rate_prior_dpm", r9_drift_rate_prior_dpm),
        segment_mask=eff_mask,
        init_state=state_dict,
        gate_shoulders_distance=bool(state_dict.get("ridge_gated", False)),
    )
    if not isinstance(ctx, str):
        if ctx["eff_drift_mode"] == "spline_t0":
            prev_li = sm.get("seg_low_info")
            prev_fr = sm.get("seg_info_frac")
            if prev_li is None and "ctx" in sm:
                prev_li = sm["ctx"].get("seg_low_info")
                prev_fr = sm["ctx"].get("seg_info_frac")
            if isinstance(prev_li, np.ndarray) and prev_li.shape == ctx["seg_low_info"].shape:
                ctx["seg_low_info"] = prev_li.copy()
                if isinstance(prev_fr, np.ndarray):
                    ctx["seg_info_frac"] = prev_fr.copy()
        # Preserve zero-gated drift bounds from solved state_meta for exact R11/R12 parity
        prev_lb = sm.get("lb")
        prev_ub = sm.get("ub")
        if (
            isinstance(prev_lb, np.ndarray)
            and isinstance(prev_ub, np.ndarray)
            and prev_lb.shape == ctx["lb"].shape
            and prev_ub.shape == ctx["ub"].shape
        ):
            im = ctx["idx_map"]
            for c in range(im["drift_start"], im["drift_end"]):
                if abs(float(prev_ub[c] - prev_lb[c])) <= 1e-12 and abs(float(prev_lb[c])) <= 1e-12:
                    ctx["lb"][c] = 0.0
                    ctx["ub"][c] = 0.0
    return ctx


def evaluate_r9_residuals(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    side: str,
    state_dict: dict[str, Any],
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    use_laidig_carry: bool = True,
    use_varpro_grip: bool = True,
    use_safe_pocket_sta: bool = True,
    r9_drift_model: str = "linear_short",
    r9_drift_short_max_s: float = _DEFAULT_R9_DRIFT_SHORT_MAX_S,
    r9_drift_rate_prior_dpm: float = _DEFAULT_R9_DRIFT_RATE_PRIOR_DPM,
    segment_mask: dict[str, np.ndarray] | None = None,
    refresh_frozen_weights: bool = True,
    state_vector: np.ndarray | None = None,
    cached_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-evaluate R9 residuals on any candidate arm state (for R10, R11, and R12)."""
    if side not in ("L", "R"):
        raise ValueError(f"Invalid arm side: {side!r} (expected 'L' or 'R')")

    eff_mask = segment_mask if _has_active_segment_mask(segment_mask) else None
    if cached_ctx is not None and eff_mask is None:
        ctx = cached_ctx
    else:
        ctx = build_r9_eval_ctx(
            pipe,
            r8_out,
            side,
            state_dict,
            calibrated_bones_m=calibrated_bones_m,
            use_laidig_carry=use_laidig_carry,
            use_varpro_grip=use_varpro_grip,
            use_safe_pocket_sta=use_safe_pocket_sta,
            r9_drift_model=r9_drift_model,
            r9_drift_short_max_s=r9_drift_short_max_s,
            r9_drift_rate_prior_dpm=r9_drift_rate_prior_dpm,
            segment_mask=eff_mask,
        )
        if isinstance(ctx, str):
            return {
                "available": False,
                "reason": ctx,
                "vector": np.zeros(0, dtype=np.float64),
                "slices": {},
                "channels": {},
                "state_vector": np.zeros(0, dtype=np.float64),
                "idx_map": {},
            }

    if state_vector is not None and len(state_vector) == ctx["n_params"]:
        x = np.asarray(state_vector, dtype=np.float64)
    elif "state_vector" in state_dict and len(state_dict["state_vector"]) == ctx["n_params"]:
        x = np.asarray(state_dict["state_vector"], dtype=np.float64)
    else:
        x = ctx["x0"].copy()

    if refresh_frozen_weights:
        _update_arm_frozen_weights(ctx, x)
    r_vec, det = _eval_arm_residuals_core(ctx, x, return_details=True)
    return {
        "available": True,
        "reason": "ok",
        "vector": r_vec,
        "slices": det["slices"],
        "channels": det["channels"],
        "state_vector": x,
        "idx_map": ctx["idx_map"],
    }
