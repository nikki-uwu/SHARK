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

from r3_filter_bank import d2_uniform_chunked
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

# FTS humeral-STA scaling nuisance bounds (matches live v2; NEVER 0.75..0.80)
_ARM_KSTA_MU = 0.955
_ARM_KSTA_SIG = 0.025
_ARM_KSTA_LB = 0.91
_ARM_KSTA_UB = 1.04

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
_ELEV_SHRUG_START_DEG = 45.0
_ELEV_SHRUG_SPAN_DEG = 45.0
_ELEV_SHRUG_ATTEN = 0.90

# 2-pass decoupled R9 defaults & dynamic ARM_CHA Fisher drift gate
_PASS1_POS_SCALE = 0.50
_DECOUPLED_MAX_OUTER = 2
_DECOUPLED_PHI_TOL_DEG = 0.10
_DECOUPLED_LUA_TOL_MM = 2.0
_DRIFT_CHA_FISHER_RATIO_MIN = 2.0
_DRIFT_CHA_DC_MIN = 1.5

# Arm tilt & drift spline prior constants (aligned with live v2 CalibMapResiduals.kt)
_SIG_DX_RAD = 0.025
_SIG_DZ_RAD = 0.025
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

# Dimensionless anthropometric ratios relative to standing eye height (r8_out["eye_height_m"])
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
        "upper_arm": _ARM_RATIOS["upper_arm"] * h_ref,
        "lower_arm": _ARM_RATIOS["lower_arm"] * h_ref,
    }
    if calibrated_bones_m is None:
        return anc, False

    key_aliases = {
        "shoulders_width": ("shouldersWidth", "shoulders_width"),
        "shoulders_distance": ("shouldersDistance", "shoulders_distance"),
        "upper_arm": ("upperArmLength", "upper_arm", "upperArm"),
        "lower_arm": ("lowerArmLength", "lower_arm", "lowerArm"),
    }
    out = dict(anc)
    for dst_k, aliases in key_aliases.items():
        for ak in aliases:
            if ak in calibrated_bones_m and np.isfinite(calibrated_bones_m[ak]) and float(calibrated_bones_m[ak]) > 0.0:
                out[dst_k] = float(calibrated_bones_m[ak])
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
        "shoulders_distance_m": None,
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
    i0 = int(r5["stand_anchor"]["i0"])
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

    # Geometry valid mask (40 Hz BW geom, R_so3) - ALL clean 100 Hz frames
    ok_geom = (
        m_geom["HEAD"]["obs_ok"]
        & m_geom["CHEST"]["obs_ok"]
        & m_geom[ua_slot]["obs_ok"]
        & m_geom[ctrl_slot]["obs_ok"]
        & np.asarray(sub_arm["valid_mask"], dtype=bool)
        & np.all(np.isfinite(geom[ctrl_slot]["pos_xyz_m"]), axis=1)
        & _seg_ok("HEAD")
        & _seg_ok("CHEST")
        & _seg_ok(ua_slot)
        & _seg_ok(ctrl_slot)
        & _seg_ok(f"ARM_{side}")
    )
    w_arm_raw = np.asarray(sub_arm["w_bal"], dtype=np.float64)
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
    R_stand_ua = _get_r_stand_single(R_ua_geom_all, m_geom[ua_slot]["obs_ok"], i0)
    R_stand_ch = np.asarray(r8_out["state_meta"]["R_stand"]["CHEST"], dtype=np.float64)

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

    # Controller geom positions (40 Hz BW)
    p_ctrl_G = np.asarray(geom[ctrl_slot]["pos_xyz_m"], dtype=np.float64)[idx_G]

    # World angular velocities from R_so3 ONLY (zero SteamVR ang_vel!)
    w_ua_all = _compute_world_omega_from_so3(R_ua_geom_all, np.asarray(geom[ua_slot]["chunk_ok"], dtype=bool), dt_s)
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
    # [phi, dy, dx, dz, (l_ua, w_sh, d_sh, k_sta if FTS), (gx, gy, gz if varpro_grip), drift_free...]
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
    else:
        im["l_ua"] = -1
        im["w_sh"] = -1
        im["d_sh"] = -1
        im["k_sta"] = -1
    if use_varpro_grip and ctrl_rot_usable:
        im["g_start"] = ptr; ptr += 3
    else:
        im["g_start"] = -1
    im["drift_start"] = ptr
    ptr += n_free_k
    im["drift_end"] = ptr
    n_params = ptr

    # Bounds
    lb = np.full(n_params, -1e6, dtype=np.float64)
    ub = np.full(n_params, +1e6, dtype=np.float64)
    lb[im["dx"]] = -0.20; ub[im["dx"]] = +0.20
    lb[im["dz"]] = -0.20; ub[im["dz"]] = +0.20
    if not lock_bones:
        lb[im["l_ua"]] = 0.16; ub[im["l_ua"]] = 0.44
        lb[im["w_sh"]] = max(0.20, 0.72 * anc_bones["shoulders_width"])
        ub[im["w_sh"]] = min(0.55, 1.28 * anc_bones["shoulders_width"])
        if gate_shoulders_distance:
            lb[im["d_sh"]] = anc_bones["shoulders_distance"] - 1e-6
            ub[im["d_sh"]] = anc_bones["shoulders_distance"] + 1e-6
        else:
            lb[im["d_sh"]] = max(0.01, 0.35 * anc_bones["shoulders_distance"])
            ub[im["d_sh"]] = min(0.18, 1.90 * anc_bones["shoulders_distance"])
        lb[im["k_sta"]] = _ARM_KSTA_LB
        ub[im["k_sta"]] = _ARM_KSTA_UB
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
        "rt_ua_G": rt_ua_G,
        "p_neck_G": p_neck_G,
        "R_ch_G": R_ch_G,
        "u_ch_x_G": u_ch_x_G,
        "u_ch_y_G": u_ch_y_G,
        "p_ctrl_G": p_ctrl_G,
        "R_ctrl_G": R_ctrl_G,
        "w_ua_G": w_ua_G,
        "w_ctrl_G": w_ctrl_G,
        "ok_omega_G": ok_omega_G,
        "ok_cha_G": ok_cha_G,
        "n_clean_geom": int(idx_G.size),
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
        "w_sta_G": np.ones(idx_G.size, dtype=np.float64),
        "w_carry_G": np.zeros(idx_G.size, dtype=np.float64),
        "inv_sig_carry_G": np.full(idx_G.size, 1.0 / _SIG_CARRY_BASE_RPS, dtype=np.float64),
        "g_varpro_fixed": np.array([0.0, 0.0, 0.35], dtype=np.float64),
    }

    # Initialize x0 (from SCoRE / 36-pt search or init_state hook for R11)
    ctx["x0"] = _initialize_arm_state(ctx, init_state)
    return ctx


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
    sign = ctx["sign"]
    p_sh = ctx["p_neck_G"] + (0.5 * sign * w_sh) * ctx["u_ch_x_G"] - d_sh * ctx["u_ch_y_G"]
    r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
    dpsi = _eval_drift(ctx, x)
    ang = phi - dpsi
    r_ua = _rot_y_mat_batch(ang, ctx["rt_ua_G"] @ r_right)
    u_ua_lag = _apply_ksta_lag_batch(r_ua, ctx["u_ch_y_G"], k_sta)
    p_el_sh = p_sh - l_ua * u_ua_lag

    # ChA elbow acceleration on arm_1_5hz (unprojected R_lin'')
    sh_vec = np.array([0.5 * sign * w_sh, -d_sh, 0.0], dtype=np.float64)
    a_sh_15 = ctx["a_neck_15"] + ctx["K_ch_w_15"] @ sh_vec
    ua_rt = r_right @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    a_el_ua_rt = ctx["Kt_ua_15"] @ ua_rt
    a_el_sh = a_sh_15 - l_ua * _rot_y_vec_batch(ang, a_el_ua_rt)
    return p_sh, p_el_sh, a_el_sh


def _update_arm_frozen_weights(ctx: dict[str, Any], x: np.ndarray) -> None:
    """Refresh bent-elbow plane, safe-pocket STA, and Laidig carry weights outside LM."""
    phi, dy, dx, dz, l_ua, w_sh, d_sh, k_sta, g = _unpack_arm_params(ctx, x)
    sign = ctx["sign"]
    p_sh = ctx["p_neck_G"] + (0.5 * sign * w_sh) * ctx["u_ch_x_G"] - d_sh * ctx["u_ch_y_G"]
    r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
    dpsi = _eval_drift(ctx, x)
    ang = phi - dpsi
    r_ua = _rot_y_mat_batch(ang, ctx["rt_ua_G"] @ r_right)
    u_ua = _apply_ksta_lag_batch(r_ua, ctx["u_ch_y_G"], k_sta)
    p_el = p_sh - l_ua * u_ua

    f_vec = ctx["p_ctrl_G"] - p_el
    f_norm = np.maximum(np.linalg.norm(f_vec, axis=1), 1e-9)
    fh = f_vec / f_norm[:, None]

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

    # True-sign clavicle-shrug elevation weight: dot(u_ua, +u_ch_y_G) = +1 when hanging
    # neutral (p_el = p_sh - l_ua * u_ua, so u_ua points +Y). Attenuates from 1.00 at
    # <= 45 deg down to 0.10 at >= 90 deg elevation. Applied ONLY to rigid-shoulder
    # terms (ARM_pos, ARM_PLANE, ARM_CARRY), NEVER to 1.5 Hz ARM_CHA.
    cos_elev_t = np.clip(np.sum(u_ua * ctx["u_ch_y_G"], axis=1), -1.0, 1.0)
    elev_deg = np.degrees(np.arccos(cos_elev_t))
    w_shrug = 1.0 - _ELEV_SHRUG_ATTEN * _smoothstep(
        (elev_deg - _ELEV_SHRUG_START_DEG) / _ELEV_SHRUG_SPAN_DEG
    )
    w_elev = np.sqrt(np.maximum(0.0, w_shrug))
    ctx["w_elev_G"] = w_elev

    ctx["w_sta_G"] = w_sta
    ctx["w_bend_G"] = np.sqrt(np.maximum(0.0, w_bell * w_sta)) * ctx["sqrt_wG"] * w_elev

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
    sign = ctx["sign"]
    ab = ctx["anc_bones"]
    l_la = float(ab["lower_arm"])

    p_sh = ctx["p_neck_G"] + (0.5 * sign * w_sh) * ctx["u_ch_x_G"] - d_sh * ctx["u_ch_y_G"]
    r_right = _rot_y_mat(ctx["psi0"] + dy - phi) @ _so3_exp_dxz(dx, dz)
    dpsi = _eval_drift(ctx, x)
    ang = phi - dpsi
    r_ua = _rot_y_mat_batch(ang, ctx["rt_ua_G"] @ r_right)
    u_ua = _apply_ksta_lag_batch(r_ua, ctx["u_ch_y_G"], k_sta)
    p_el_sh = p_sh - l_ua * u_ua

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
        sh_vec = np.array([0.5 * sign * w_sh, -d_sh, 0.0], dtype=np.float64)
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

    # 5. Priors (zero phi - phi_init prior -> exact SO(2) equivariance!)
    pr_list: list[float] = [
        _wrap_rad(dy) / 0.35,
        dx / _SIG_DX_RAD,
        dz / _SIG_DZ_RAD,
    ]
    if not ctx["lock_bones"]:
        pr_list.extend([
            (l_ua - float(ab["upper_arm"])) / 0.045,
            (w_sh - float(ab["shoulders_width"])) / 0.035,
            (d_sh - float(ab["shoulders_distance"])) / 0.025,
            (k_sta - _ARM_KSTA_MU) / _ARM_KSTA_SIG,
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
    bent_frac = float(np.mean((flex_deg >= 45.0) & (flex_deg <= 135.0)))
    bent_elbow_ok = bool(bent_frac >= 0.08 and np.sum((flex_deg >= 45.0) & (flex_deg <= 135.0)) >= 15)

    g_norm_m = float(np.linalg.norm(g)) if ctx["use_varpro_grip"] else float(math.hypot(ctx["anc_bones"]["lower_arm"] + _V2_FALLBACK_HAND_Z, _V2_FALLBACK_HAND_Y))
    g_off_axis_cm = float(math.hypot(g[0], g[1]) * 100.0) if ctx["use_varpro_grip"] else float(_V2_FALLBACK_HAND_Y * 100.0)
    u_ua_m = -l_ua * (r_right @ np.array([0.0, 1.0, 0.0], dtype=np.float64))

    return {
        "side": side,
        "ua_slot": ctx["ua_slot"],
        "ctrl_slot": ctx["ctrl_slot"],
        "available": True,
        "solved": True,
        "reason": "ok",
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
        "shoulders_distance_m": float(d_sh),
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
            pass_log.append(_pass_snapshot(
                ctx, x_cur, outer=outer, stage="pass1_dyn", nfev=nf1,
                d_phi_deg=d_phi_deg, d_dy_deg=d_dy_deg,
            ))

            if ctx["lock_bones"]:
                # AM: always polish pose at exact pos_scale = 1.0 before exiting
                if p1_pos_scale < 1.0:
                    _run_pose_polish(outer, "pass1_pose_polish")
                break

            # --- Pass 2: Rigid-Shoulder Bones & STA (pose/drift pinned) ---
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

        # Restore unpinned bounds (except ridge_gated d_sh and zero-gated drift) for R12 compatibility
        _restore_bounds()
        ctx["pos_scale"] = 1.0
        x_opt = np.clip(x_cur, ctx["lb"], ctx["ub"])
        _update_arm_frozen_weights(ctx, x_opt)
        r_opt, det_opt = _eval_arm_residuals_core(ctx, x_opt, return_details=True)
        if not np.isfinite(cond_num):
            cond_num, sv_min = _compute_arm_ridge_conditioning(ctx, x_opt, r_opt, det_opt)

    wall_s = time.perf_counter() - t0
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
    r9_drift_model: str = "linear_short",
    r9_drift_short_max_s: float = _DEFAULT_R9_DRIFT_SHORT_MAX_S,
    r9_drift_rate_prior_dpm: float = _DEFAULT_R9_DRIFT_RATE_PRIOR_DPM,
    decoupled_r9: bool = True,
    segment_mask: dict[str, np.ndarray] | None = None,
    init_state: dict[str, Any] | None = None,
    max_nfev: int = 80,
) -> dict[str, Any]:
    """Run Stage R9 decoupled Left/Right arms solve. Zero leakage back into R8."""
    t0 = time.perf_counter()
    mode = "auto_mount" if calibrated_bones_m is not None else "fts"
    fk = compute_body_fk(pipe, r8_out)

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
        )

    arms_present = [s for s in ("L", "R") if arms_out[s]["available"]]
    arms_solved = [s for s in ("L", "R") if arms_out[s]["solved"]]
    top_residuals = {
        f"ARM_{s}": arms_out[s]["residuals"]
        for s in ("L", "R")
        if arms_out[s]["solved"]
    }
    return {
        "mode": mode,
        "lock_cal_bones": calibrated_bones_m is not None,
        "eye_height_m": float(r8_out.get("eye_height_m", float("nan"))),
        "options": {
            "use_laidig_carry": bool(use_laidig_carry),
            "use_varpro_grip": bool(use_varpro_grip),
            "use_safe_pocket_sta": bool(use_safe_pocket_sta),
            "r9_drift_model": str(r9_drift_model),
            "r9_drift_short_max_s": float(r9_drift_short_max_s),
            "r9_drift_rate_prior_dpm": float(r9_drift_rate_prior_dpm),
            "decoupled_r9": bool(decoupled_r9),
        },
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
