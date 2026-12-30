"""Finalized Stage R5: Zero-Drift Legacy Calibration + Clean Movement Regimes.

Consumes the R1..R4 100 Hz contract without modifying any R1..R4 arrays.
Standard ASCII, pure NumPy/SciPy, single-file drop-in (no extra module deps).

Module constant parity between trees:
- unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py:
    _LEGACY_IN_PLACE_BEND_RELAXATION = False  (matches Git f5a1e52 bit-for-bit)
- to_delete/prototype_v3_5/r5_regimes_autoid.py:
    _LEGACY_IN_PLACE_BEND_RELAXATION = True   (matches pre-40bb00b v3.5 Fix B bit-for-bit)
All other lines are byte-identical between v3.4 and v3.5.

Auto-ID default note:
- Direct calls to run_r5_regimes_and_autoid default run_autoid=False.
- Pipeline/CLI entry points (pipeline_r1_r7.py, pipeline_r1_r12.py,
  run_calibration.py) retain the historical advisory default True.

Strict separation of contracts:
1. Legacy calibration contract (consumed by R6..R12; zero drift < 1e-12):
   stand_anchor, planted_L/R_w, walk_swing_w, quiet_stand_w, body_still_w,
   bend_exc_w, chest_sag_guard_w, non_seated_w, non_seated_L/R_w,
   planted_L/R_mode, planted_L/R_em, and legacy diagnostics keys.
2. Clean movement recognition & posture diagnostics (non-colliding keys):
   - Gemini monotonic Gaussian shank-pendulum curves (zero EM, zero bend hack):
       foot_contact_L/R_w, ankle_still_L/R_w, support_with_motion_L/R_w
   - ChatGPT RC1 local velocity-canceling support curves:
       stance_posture_w, pivot_valid_L/R, support_L/R_w, pivot_fixed_L/R_w,
       rolling_L/R_w, shank_still_L/R_w, swing_L/R_w,
       walk_motion_w, walk_motion_valid
   - Clean diagnostics:
       stand_anchor_clean (sustained-upright, torso-tilt + hand-ratio + yaw)
       non_seated_clean_w, non_seated_clean_L/R_w (bounded <= 0.35 s gap interp)
       body_still_clean_w, quiet_stand_clean_w, bend_exc_clean_w,
       chest_sag_guard_clean_w (body-axial + world-Y spin guard)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.special import expit

from r1_loader import IMU_SENSORS, compute_omega_from_R
from r2_precond import contiguous_runs

# Single-line difference between v3.4 (False = Git f5a1e52) and v3.5 (True = Fix B)
_LEGACY_IN_PLACE_BEND_RELAXATION = True

_EPS = 1e-9
_MIN_HEIGHT_SCALE_M = 0.80
_REF_DROP_HEIGHT_M = 1.60  # Shift-invariant reference stature scale for drop_frac / hand_drop_frac
_MAX_POSTURE_GAP_S = 0.35

# Gemini monotonic Gaussian shank-pendulum likelihood scales (4.2 Hz strap data)
_FC_SIGMA_A = 0.85       # m/s^2 (foot_contact: physical foot on floor)
_FC_SIGMA_W = 0.90       # rad/s
_FC_GYRO_ONLY_W = 0.85 * 0.90

_AS_SIGMA_A = 0.35       # m/s^2 (ankle_still: stationary ankle/shin pivot)
_AS_SIGMA_W = 0.30       # rad/s
_AS_GYRO_ONLY_W = 0.85 * 0.30

# ChatGPT RC1 local velocity-canceling scales (4.2 Hz strap data)
_LM_ACC_SCALE = 0.45     # m/s^2
_LM_QUIET_RATE = 0.22    # rad/s
_LM_FLEX_RATE = 0.55     # rad/s
_LM_STEP_S = 0.50        # s half-window for local velocity reference
_LM_SHORT_S = 0.20       # s short smoothing window

_LEG_TORSO_SLOTS = ("CHEST", "WAIST", "HIP", "L_TH", "R_TH", "L_SH", "R_SH")
_TORSO_SLOTS = ("CHEST", "WAIST", "HIP")


# ---------------------------------------------------------------------------
# Vectorized math & masked-window helpers
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _win_n(win_s: float, grid_hz: float) -> int:
    return max(1, int(round(float(win_s) * float(grid_hz))))


def _masked_box_mean_legacy(
    x: np.ndarray,
    mask: np.ndarray,
    win_s: float,
    grid_hz: float,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact parent_r5.py masked moving average for zero-drift legacy outputs."""
    n = len(x)
    w = _win_n(win_s, grid_hz)
    m_f = np.asarray(mask, dtype=np.float64)
    x_clean = np.where(np.asarray(mask, dtype=bool) & np.isfinite(x), x, 0.0)
    if w <= 1 or n <= 1:
        has = m_f > 0.5
        return np.where(has, x_clean, fill_value), has
    num = uniform_filter1d(x_clean, size=w, mode="nearest")
    den = uniform_filter1d(m_f, size=w, mode="nearest")
    has = den > (0.20 / max(1.0, float(w)))
    out = np.where(has, num / np.maximum(den, _EPS), fill_value)
    return out, has


def _masked_box_rms_legacy(
    x: np.ndarray,
    mask: np.ndarray,
    win_s: float,
    grid_hz: float,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    sq_m, has = _masked_box_mean_legacy(
        x * x, mask, win_s, grid_hz, fill_value=fill_value * fill_value
    )
    return np.sqrt(np.maximum(sq_m, 0.0)), has


def _masked_box_mean_clean(
    x: np.ndarray,
    mask: np.ndarray,
    win_s: float,
    grid_hz: float,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Finite-aware moving average for clean diagnostic regimes."""
    n = len(x)
    w = _win_n(win_s, grid_hz)
    mb = np.asarray(mask, dtype=bool) & np.isfinite(x)
    m_f = mb.astype(np.float64)
    x_clean = np.where(mb, x, 0.0)
    if w <= 1 or n <= 1:
        has = mb
        return np.where(has, x_clean, fill_value), has
    num = uniform_filter1d(x_clean, size=w, mode="nearest")
    den = uniform_filter1d(m_f, size=w, mode="nearest")
    has = den > (0.20 / max(1.0, float(w)))
    out = np.where(has, num / np.maximum(den, _EPS), fill_value)
    return out, has


def _masked_box_rms_clean(
    x: np.ndarray,
    mask: np.ndarray,
    win_s: float,
    grid_hz: float,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    sq_m, has = _masked_box_mean_clean(
        x * x, mask, win_s, grid_hz, fill_value=fill_value * fill_value
    )
    return np.sqrt(np.maximum(sq_m, 0.0)), has


def _compute_d1_uniform_chunked(
    x: np.ndarray,
    chunk_ok: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Centered 1st derivative on uniform grid per contiguous chunk_ok run."""
    out = np.zeros_like(x, dtype=np.float64)
    inv_2dt = 0.5 / max(dt, _EPS)
    inv_dt = 1.0 / max(dt, _EPS)
    for s, e in contiguous_runs(np.asarray(chunk_ok, dtype=bool)):
        m = e - s
        if m < 2:
            continue
        if m == 2:
            v = (x[s + 1] - x[s]) * inv_dt
            out[s] = v
            out[s + 1] = v
        else:
            out[s + 1 : e - 1] = (x[s + 2 : e] - x[s : e - 2]) * inv_2dt
            out[s] = (x[s + 1] - x[s]) * inv_dt
            out[e - 1] = (x[e - 1] - x[e - 2]) * inv_dt
    return out


def _compute_omega_world_raw(
    R_so3: np.ndarray,
    chunk_ok: np.ndarray,
    t_grid_s: np.ndarray,
) -> np.ndarray:
    """Compute unmasked world-frame 3D omega (rad/s) once per chunk_ok run."""
    n = len(t_grid_s)
    omega_w = np.zeros((n, 3), dtype=np.float64)
    ck = np.asarray(chunk_ok, dtype=bool)
    for s, e in contiguous_runs(ck):
        if (e - s) < 3:
            continue
        R_sub = R_so3[s:e]
        om_b = compute_omega_from_R(R_sub, t_grid_s[s:e], assume_valid=True)
        omega_w[s:e] = np.einsum("tij,tj->ti", R_sub, om_b)
    return omega_w


def _interp_across_gaps_bounded(
    t: np.ndarray,
    values: np.ndarray,
    valid_mask: np.ndarray,
    grid_hz: float,
    max_gap_s: float = _MAX_POSTURE_GAP_S,
) -> np.ndarray:
    """Linearly interpolate only gaps <= max_gap_s; hold nearest valid sample beyond.

    Prevents linear ramps across long dropouts or sleep gaps (e.g., lying/idle
    sleep gaps on user2_001549). Leading and trailing edges hold the nearest
    valid observation without inventing fake upright defaults.
    """
    n = len(values)
    m = np.asarray(valid_mask, dtype=bool) & np.isfinite(values)
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return np.zeros(n, dtype=np.float64)
    if idx.size == n:
        return values.astype(np.float64, copy=False)

    out = np.empty(n, dtype=np.float64)
    out[idx] = values[idx]

    # Constant hold on leading and trailing edges
    first, last = int(idx[0]), int(idx[-1])
    if first > 0:
        out[:first] = values[first]
    if last < n - 1:
        out[last + 1 :] = values[last]

    max_gap_n = max(0, int(round(float(max_gap_s) * float(grid_hz))))
    for k in range(idx.size - 1):
        a = int(idx[k])
        b = int(idx[k + 1])
        gap_n = b - a - 1
        if gap_n <= 0:
            continue
        va = float(values[a])
        vb = float(values[b])
        if gap_n <= max_gap_n:
            t_seg = t[a + 1 : b]
            ta, tb = float(t[a]), float(t[b])
            frac = (t_seg - ta) / max(tb - ta, _EPS)
            out[a + 1 : b] = va + frac * (vb - va)
        else:
            # Nearest valid observation hold (never ramp across long/sleep gaps)
            t_seg = t[a + 1 : b]
            ta, tb = float(t[a]), float(t[b])
            out[a + 1 : b] = np.where((t_seg - ta) <= (tb - t_seg), va, vb)
    return out


def _is_imu_connected(band_entry: dict[str, Any], min_samples: int = 30) -> bool:
    return int(np.sum(band_entry["observed_mask"])) >= min_samples


def _has_imu_acc(r1_r4: dict[str, Any], sensor: str) -> bool:
    st = r1_r4.get("input_stats", {}).get(sensor, {})
    return bool(st.get("has_acceleration", 1))


def _estimate_stand_local_up_legacy(
    R_so3: np.ndarray,
    obs_mask: np.ndarray,
    stand_hint_mask: np.ndarray,
) -> np.ndarray:
    m = obs_mask & stand_hint_mask
    if int(np.sum(m)) < 15:
        m = obs_mask
    if int(np.sum(m)) == 0:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.median(R_so3[m, 1, :], axis=0)
    nrm = float(np.linalg.norm(u))
    if nrm < 1e-6:
        u = np.mean(R_so3[m, 1, :], axis=0)
        nrm = float(np.linalg.norm(u))
    if nrm < 1e-6:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return u / nrm


def _estimate_stand_local_up_clean(
    R_so3: np.ndarray,
    obs_mask: np.ndarray,
    hint_masks: list[np.ndarray],
) -> np.ndarray:
    """Cascaded standing-anchored local up vector so seated tails never tilt u_stand."""
    m = np.zeros_like(obs_mask, dtype=bool)
    for hm in hint_masks:
        cand = obs_mask & hm
        if int(np.sum(cand)) >= 15:
            m = cand
            break
    if int(np.sum(m)) < 15:
        m = obs_mask
    if int(np.sum(m)) == 0:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.median(R_so3[m, 1, :], axis=0)
    nrm = float(np.linalg.norm(u))
    if nrm < 1e-6:
        u = np.mean(R_so3[m, 1, :], axis=0)
        nrm = float(np.linalg.norm(u))
    if nrm < 1e-6:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return u / nrm


def _cos_tilt_from_stand(R_so3: np.ndarray, u_stand: np.ndarray) -> np.ndarray:
    return np.clip(np.einsum("tij,j->ti", R_so3, u_stand)[:, 1], -1.0, 1.0)


def _fit_shoe_posterior_1d(
    t_stat: np.ndarray,
    valid_mask: np.ndarray,
    fallback_t0: float = 2.0,
    fallback_scale: float = 1.15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Legacy continuous [0, 1] quiet-stance posterior for calibration weights."""
    log_t = np.log(np.maximum(t_stat, 0.0) + 1e-3)
    log_t0 = math.log(fallback_t0 + 1e-3)
    phys_p = _sigmoid((log_t0 - log_t) / fallback_scale)

    idx = np.where(valid_mask & np.isfinite(log_t))[0]
    info: dict[str, Any] = {"mode": "physical_fallback", "d_prime": 0.0, "n_fit": int(idx.size)}
    if idx.size < 100:
        return np.clip(phys_p, 0.0, 1.0), info

    if idx.size > 4000:
        fit_x = log_t[idx[np.linspace(0, idx.size - 1, 4000, dtype=np.int64)]]
    else:
        fit_x = log_t[idx]

    q20, q80 = float(np.percentile(fit_x, 20)), float(np.percentile(fit_x, 80))
    if (q80 - q20) < 0.8:
        return np.clip(phys_p, 0.0, 1.0), info

    mu0, mu1 = q20, q80
    var_all = max(float(np.var(fit_x)), 0.25)
    v0, v1 = 0.5 * var_all, 0.5 * var_all
    pi0 = 0.5

    for _ in range(25):
        s0 = math.sqrt(max(v0, 0.08))
        s1 = math.sqrt(max(v1, 0.08))
        lp0 = math.log(max(pi0, 1e-6)) - math.log(s0) - 0.5 * ((fit_x - mu0) / s0) ** 2
        lp1 = math.log(max(1.0 - pi0, 1e-6)) - math.log(s1) - 0.5 * ((fit_x - mu1) / s1) ** 2
        m = np.maximum(lp0, lp1)
        e0 = np.exp(lp0 - m)
        e1 = np.exp(lp1 - m)
        r0 = e0 / (e0 + e1 + _EPS)
        n0 = float(np.sum(r0))
        n1 = float(len(fit_x) - n0)
        if n0 < 5.0 or n1 < 5.0:
            return np.clip(phys_p, 0.0, 1.0), info
        mu0 = float(np.sum(r0 * fit_x) / n0)
        mu1 = float(np.sum((1.0 - r0) * fit_x) / n1)
        v0 = max(float(np.sum(r0 * (fit_x - mu0) ** 2) / n0), 0.12)
        v1 = max(float(np.sum((1.0 - r0) * (fit_x - mu1) ** 2) / n1), 0.12)
        pi0 = n0 / float(len(fit_x))

    if mu0 > mu1:
        mu0, mu1 = mu1, mu0
        v0, v1 = v1, v0
        pi0 = 1.0 - pi0

    d_prime = (mu1 - mu0) / math.sqrt(0.5 * (v0 + v1) + _EPS)
    info.update(
        {
            "d_prime": float(d_prime),
            "mu_low": float(mu0),
            "mu_high": float(mu1),
            "sigma_low": float(math.sqrt(v0)),
            "sigma_high": float(math.sqrt(v1)),
            "pi_low": float(pi0),
        }
    )
    if d_prime < 2.0 or pi0 < 0.03 or (1.0 - pi0) < 0.03 or mu0 > math.log(8.0):
        return np.clip(phys_p, 0.0, 1.0), info

    s0 = math.sqrt(v0)
    s1 = math.sqrt(v1)
    lp0_all = math.log(max(pi0, 1e-6)) - math.log(s0) - 0.5 * ((log_t - mu0) / s0) ** 2
    lp1_all = math.log(max(1.0 - pi0, 1e-6)) - math.log(s1) - 0.5 * ((log_t - mu1) / s1) ** 2
    mx = np.maximum(lp0_all, lp1_all)
    e0_a = np.exp(lp0_all - mx)
    e1_a = np.exp(lp1_all - mx)
    gmm_p = e0_a / (e0_a + e1_a + _EPS)

    phys_floor = _sigmoid((math.log(3.0) - log_t) / 0.80)
    phys_cap = _sigmoid((math.log(16.0) - log_t) / 0.65)
    blended = np.maximum(gmm_p, phys_floor) * phys_cap
    info["mode"] = "em_2comp_blended"
    return np.clip(blended, 0.0, 1.0), info


# ---------------------------------------------------------------------------
# Section 1: HMD kinematics & single-pass IMU world angular velocities
# ---------------------------------------------------------------------------
def _compute_hmd_kinematics(r1_r4: dict[str, Any]) -> dict[str, Any]:
    """Compute both exact legacy HMD kinematics and clean diagnostic extras."""
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    dt = 1.0 / grid_hz
    head = r1_r4["copies"]["geom"]["HEAD"]
    n = len(t)

    obs = np.asarray(head["observed_mask"], dtype=bool)
    ck = np.asarray(head["chunk_ok"], dtype=bool)
    dok = np.asarray(head["deriv_observed_mask"], dtype=bool)
    pos = np.asarray(head["pos_xyz_m"], dtype=np.float64)
    R = np.asarray(head["R_so3"], dtype=np.float64)

    fin_pos = obs & np.all(np.isfinite(pos), axis=1)
    head_tilt_cos = np.clip(R[:, 1, 1], -1.0, 1.0)
    head_tilt_deg = np.degrees(np.arccos(head_tilt_cos))

    level_ok = fin_pos & (head_tilt_deg <= 18.0)
    if int(np.sum(level_ok)) >= max(20, int(0.2 * grid_hz)):
        y_high_m = float(np.percentile(pos[level_ok, 1], 95))
    elif np.any(fin_pos):
        y_high_m = float(np.percentile(pos[fin_pos, 1], 95))
    else:
        y_high_m = 0.0
    # Constant shift-invariant scale so drop_frac and hand_drop_frac do not depend on y_floor=0
    height_scale_m = _REF_DROP_HEIGHT_M

    head_y = np.where(fin_pos, pos[:, 1], np.nan)
    drop_frac = np.where(fin_pos, (y_high_m - pos[:, 1]) / height_scale_m, 0.0)

    # Exact legacy velocity smoothing (mask = fin_pos, dok & fin_pos)
    p_sm = np.empty_like(pos)
    for c in range(3):
        p_sm[:, c], _ = _masked_box_mean_legacy(pos[:, c], fin_pos, 0.15, grid_hz, fill_value=0.0)
    vel = _compute_d1_uniform_chunked(p_sm, ck & fin_pos, dt)
    v_xz_mps, _ = _masked_box_mean_legacy(
        np.hypot(vel[:, 0], vel[:, 2]), dok & fin_pos, 0.25, grid_hz, fill_value=0.0
    )
    v_y_mps, _ = _masked_box_mean_legacy(vel[:, 1], dok & fin_pos, 0.25, grid_hz, fill_value=0.0)

    # Single-pass HMD omega_w with exact legacy (dok) and clean (ck & dok & finite) masks
    omega_raw = _compute_omega_world_raw(R, ck, t)
    om_ok_leg = dok
    omega_w_leg = np.where(om_ok_leg[:, None], omega_raw, 0.0)
    hmd_omega_dps, _ = _masked_box_mean_legacy(
        np.degrees(np.linalg.norm(omega_w_leg, axis=1)), om_ok_leg, 0.25, grid_hz, fill_value=0.0
    )
    hmd_yaw_rate_dps, _ = _masked_box_mean_legacy(
        np.degrees(np.abs(omega_w_leg[:, 1])), om_ok_leg, 0.25, grid_hz, fill_value=0.0
    )

    om_ok_clean = ck & dok & np.all(np.isfinite(omega_raw), axis=1)
    omega_w_clean = np.where(om_ok_clean[:, None], omega_raw, 0.0)
    hmd_omega_clean_dps, _ = _masked_box_mean_clean(
        np.degrees(np.linalg.norm(omega_w_clean, axis=1)), om_ok_clean, 0.25, grid_hz, fill_value=0.0
    )
    hmd_yaw_rate_clean_dps, _ = _masked_box_mean_clean(
        np.degrees(np.abs(omega_w_clean[:, 1])), om_ok_clean, 0.25, grid_hz, fill_value=0.0
    )

    # OpenVR forward = -Z
    fwd = -R[:, :, 2]
    fwd_xz_norm = np.hypot(fwd[:, 0], fwd[:, 2])
    hmd_yaw_rad = np.where(fwd_xz_norm > 1e-4, np.arctan2(-fwd[:, 0], -fwd[:, 2]), 0.0)
    fwd_y_med = float(np.median(fwd[fin_pos, 1])) if np.any(fin_pos) else 0.0

    # Hand-to-head vertical distance (legacy hand_drop_frac + clean floor-shift-invariant min ratio)
    d_list: list[np.ndarray] = []
    ok_list: list[np.ndarray] = []
    hdf_list: list[np.ndarray] = []
    for ctrl in ("L_CTRL", "R_CTRL"):
        ce = r1_r4["copies"]["geom"][ctrl]
        c_obs = np.asarray(ce["observed_mask"], dtype=bool)
        c_pos = np.asarray(ce["pos_xyz_m"], dtype=np.float64)
        c_ok = fin_pos & c_obs & np.all(np.isfinite(c_pos), axis=1)
        d_m = np.where(c_ok, pos[:, 1] - c_pos[:, 1], np.nan)
        d_list.append(d_m)
        ok_list.append(c_ok)
        hdf_list.append(np.where(c_ok, (pos[:, 1] - c_pos[:, 1]) / height_scale_m, np.nan))

    ok_l, ok_r = ok_list[0], ok_list[1]
    ok_any = ok_l | ok_r
    ok_both = ok_l & ok_r
    h_sum = np.where(ok_l, hdf_list[0], 0.0) + np.where(ok_r, hdf_list[1], 0.0)
    h_cnt = ok_l.astype(np.float64) + ok_r.astype(np.float64)
    hand_drop_frac = np.where(ok_any, h_sum / np.maximum(h_cnt, 1.0), np.nan)

    d_min = np.where(
        ok_both,
        np.minimum(d_list[0], d_list[1]),
        np.where(ok_l, d_list[0], np.where(ok_r, d_list[1], np.nan)),
    )
    upright_ref = ok_any & (drop_frac <= 0.12) & (head_tilt_deg <= 25.0)
    ref_vals = np.concatenate([
        d_list[0][upright_ref & ok_l],
        d_list[1][upright_ref & ok_r],
    ])
    if ref_vals.size < 20:
        ref_vals = np.concatenate([d_list[0][ok_l], d_list[1][ok_r]])
    p95_d_hand = max(float(np.percentile(ref_vals, 95)), 0.10) if ref_vals.size >= 10 else 0.50
    hand_min_ratio = np.where(ok_any, d_min / p95_d_hand, np.nan)

    # Clean velocity using ck & fin_pos smoothing
    p_sm_c = np.empty_like(pos)
    for c in range(3):
        p_sm_c[:, c], _ = _masked_box_mean_clean(pos[:, c], ck & fin_pos, 0.15, grid_hz, fill_value=0.0)
    vel_c = _compute_d1_uniform_chunked(p_sm_c, ck & fin_pos, dt)
    v_xz_clean_mps, _ = _masked_box_mean_clean(
        np.hypot(vel_c[:, 0], vel_c[:, 2]), ck & dok & fin_pos, 0.25, grid_hz, fill_value=0.0
    )
    v_y_clean_mps, _ = _masked_box_mean_clean(vel_c[:, 1], ck & dok & fin_pos, 0.25, grid_hz, fill_value=0.0)

    return {
        "obs": fin_pos,
        "head_y_m": head_y,
        "y_high_m": y_high_m,
        "height_scale_m": height_scale_m,
        "drop_frac": drop_frac,
        "head_tilt_deg": head_tilt_deg,
        "fwd_y_med": fwd_y_med,
        "v_xz_mps": v_xz_mps,
        "v_y_mps": v_y_mps,
        "hmd_omega_dps": hmd_omega_dps,
        "hmd_yaw_rate_dps": hmd_yaw_rate_dps,
        "hmd_yaw_rad": hmd_yaw_rad,
        "hand_drop_frac": hand_drop_frac,
        "hand_min_ratio": hand_min_ratio,
        "head_omega_ok": om_ok_leg,
        "head_omega_clean_ok": om_ok_clean,
        "hmd_omega_clean_dps": hmd_omega_clean_dps,
        "hmd_yaw_rate_clean_dps": hmd_yaw_rate_clean_dps,
        "v_xz_clean_mps": v_xz_clean_mps,
        "v_y_clean_mps": v_y_clean_mps,
    }


def _compute_imu_kinematics_single_pass(
    r1_r4: dict[str, Any],
) -> tuple[
    dict[str, dict[str, Any]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute world omega_w once per connected IMU; expose legacy & clean masks."""
    t = r1_r4["t_grid_s"]
    n = len(t)
    strap = r1_r4["copies"]["strap_4_2hz"]

    imu_cache: dict[str, dict[str, Any]] = {}
    om_sq_leg = np.zeros(n, dtype=np.float64)
    om_cnt_leg = np.zeros(n, dtype=np.float64)
    om_sq_cln = np.zeros(n, dtype=np.float64)
    om_cnt_cln = np.zeros(n, dtype=np.float64)
    n_conn = 0

    for s in IMU_SENSORS:
        e = strap[s]
        if not _is_imu_connected(e):
            imu_cache[s] = {"connected": False}
            continue
        n_conn += 1
        obs = np.asarray(e["observed_mask"], dtype=bool)
        ck = np.asarray(e["chunk_ok"], dtype=bool)
        dok = np.asarray(e["deriv_observed_mask"], dtype=bool)
        R = np.asarray(e["R_so3"], dtype=np.float64)
        a = np.asarray(e["lin_acc"], dtype=np.float64)
        has_acc = _has_imu_acc(r1_r4, s)

        om_raw = _compute_omega_world_raw(R, ck, t)
        om_w_leg = np.where(dok[:, None], om_raw, 0.0)
        om_mag_leg = np.linalg.norm(om_w_leg, axis=1)
        om_sq_leg += np.where(dok, np.sum(om_w_leg * om_w_leg, axis=1), 0.0)
        om_cnt_leg += dok.astype(np.float64)

        om_ok_cln = ck & dok & np.all(np.isfinite(om_raw), axis=1)
        om_w_cln = np.where(om_ok_cln[:, None], om_raw, 0.0)
        om_sq_s_cln = np.sum(om_w_cln * om_w_cln, axis=1)
        om_mag_cln = np.sqrt(np.maximum(om_sq_s_cln, 0.0))
        om_sq_cln += np.where(om_ok_cln, om_sq_s_cln, 0.0)
        om_cnt_cln += om_ok_cln.astype(np.float64)

        a_mag_leg = np.linalg.norm(a, axis=1) if has_acc else np.zeros(n, dtype=np.float64)
        a_fin = np.all(np.isfinite(a), axis=1) if has_acc else np.zeros(n, dtype=bool)
        a_mag_cln = np.where(a_fin, np.linalg.norm(np.where(a_fin[:, None], a, 0.0), axis=1), 0.0)

        imu_cache[s] = {
            "connected": True,
            "has_acc": has_acc,
            "obs": obs,
            "ck": ck,
            "dok": dok,
            "R": R,
            "om_w_leg": om_w_leg,
            "om_mag_leg": om_mag_leg,
            "a_mag_leg": a_mag_leg,
            "om_ok_clean": om_ok_cln,
            "om_w_clean": om_w_cln,
            "om_mag_clean": om_mag_cln,
            "a_ok_clean": obs & ck & a_fin if has_acc else np.zeros(n, dtype=bool),
            "a_mag_clean": a_mag_cln,
        }

    imu_om_ok_leg = om_cnt_leg > 0.5
    imu_om_rms_leg = np.where(imu_om_ok_leg, np.degrees(np.sqrt(om_sq_leg / np.maximum(om_cnt_leg, 1.0))), 0.0)

    imu_om_ok_cln = om_cnt_cln > 0.5
    imu_om_rms_cln = np.where(imu_om_ok_cln, np.degrees(np.sqrt(om_sq_cln / np.maximum(om_cnt_cln, 1.0))), 0.0)
    imu_coverage_cln = om_cnt_cln / max(float(n_conn), 1.0)
    return imu_cache, imu_om_rms_leg, imu_om_ok_leg, imu_om_rms_cln, imu_om_ok_cln, imu_coverage_cln


# ---------------------------------------------------------------------------
# Section 2: Legacy StandAnchor (bit-exact) & Clean Sustained-Upright Anchor
# ---------------------------------------------------------------------------
def _select_stand_anchor_legacy(
    r1_r4: dict[str, Any],
    hmd: dict[str, Any],
    imu_omega_rms_dps: np.ndarray,
    imu_omega_ok: np.ndarray,
) -> dict[str, Any]:
    """Exact parent_r5.py StandAnchor for zero-drift R6..R12 parity."""
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    n = len(t)

    head_ok = hmd["obs"] & hmd["head_omega_ok"]
    both_ok = head_ok & imu_omega_ok

    body_om_035, b_has = _masked_box_mean_legacy(imu_omega_rms_dps, imu_omega_ok, 0.35, grid_hz, fill_value=99.0)
    body_om_100, _ = _masked_box_mean_legacy(imu_omega_rms_dps, imu_omega_ok, 1.00, grid_hz, fill_value=99.0)
    hmd_om_035, h_has = _masked_box_mean_legacy(hmd["hmd_omega_dps"], head_ok, 0.35, grid_hz, fill_value=99.0)
    yaw_r_035, _ = _masked_box_mean_legacy(hmd["hmd_yaw_rate_dps"], head_ok, 0.35, grid_hz, fill_value=99.0)
    yaw_r_100, _ = _masked_box_mean_legacy(hmd["hmd_yaw_rate_dps"], head_ok, 1.00, grid_hz, fill_value=99.0)
    vy_035, _ = _masked_box_mean_legacy(np.abs(hmd["v_y_mps"]), head_ok, 0.35, grid_hz, fill_value=9.0)
    vxz_035, _ = _masked_box_mean_legacy(hmd["v_xz_mps"], head_ok, 0.35, grid_hz, fill_value=9.0)
    drop_035, _ = _masked_box_mean_legacy(hmd["drop_frac"], head_ok, 0.35, grid_hz, fill_value=1.0)
    tilt_035, _ = _masked_box_mean_legacy(hmd["head_tilt_deg"], head_ok, 0.35, grid_hz, fill_value=90.0)

    hdf = hmd["hand_drop_frac"]
    hdf_ok = head_ok & np.isfinite(hdf)
    hdf_035, hdf_has = _masked_box_mean_legacy(np.where(hdf_ok, hdf, 0.0), hdf_ok, 0.35, grid_hz, fill_value=0.33)

    hand_deficit = np.maximum(0.0, 0.33 - hdf_035)
    hand_pen = np.where(hdf_has, (hand_deficit / 0.11) ** 2, 0.0)

    drop_pen = (
        (np.maximum(0.0, drop_035 - 0.045) / 0.05) ** 2
        + 0.5 * (np.maximum(0.0, -drop_035 - 0.04) / 0.06) ** 2
    )
    tilt_pen = (np.maximum(0.0, tilt_035 - 12.0) / 10.0) ** 2
    body_pen = (body_om_035 / 4.5) ** 2 + 0.35 * (body_om_100 / 6.0) ** 2
    head_pen = (hmd_om_035 / 8.0) ** 2

    yr_for_win = np.where(head_ok, hmd["hmd_yaw_rate_dps"], 0.0)
    win_6s = _win_n(6.0, grid_hz)
    yaw_r_max_6s = maximum_filter1d(yr_for_win, size=win_6s, mode="nearest") if n > 1 else yr_for_win
    yaw_r_3p0, _ = _masked_box_mean_legacy(hmd["hmd_yaw_rate_dps"], head_ok, 4.0, grid_hz, fill_value=99.0)
    yaw_pen = (
        (yaw_r_035 / 4.5) ** 2
        + 1.5 * (yaw_r_100 / 6.0) ** 2
        + 0.8 * (yaw_r_3p0 / 6.0) ** 2
        + 6.0 * _sigmoid((yaw_r_035 - 8.0) / 2.0)
        + 4.5 * _sigmoid((yaw_r_max_6s - 22.0) / 5.0)
    )
    vel_pen = (vy_035 / 0.08) ** 2 + (vxz_035 / 0.12) ** 2

    cost = drop_pen + tilt_pen + body_pen + head_pen + yaw_pen + vel_pen + 0.75 * hand_pen

    margin_n = _win_n(0.25, grid_hz)
    interior = np.ones(n, dtype=bool)
    if n > 2 * margin_n + 10:
        interior[:margin_n] = False
        interior[-margin_n:] = False

    primary_cand = (
        both_ok
        & b_has
        & h_has
        & interior
        & (drop_035 <= 0.10)
        & (tilt_035 <= 22.0)
        & (yaw_r_035 <= 10.0)
        & (body_om_035 <= 12.0)
    )
    used_fallback = False
    if np.any(primary_cand):
        cand_idx = np.where(primary_cand)[0]
        i0 = int(cand_idx[int(np.argmin(cost[cand_idx]))])
    else:
        used_fallback = True
        fb_cand = head_ok & h_has & interior
        if not np.any(fb_cand):
            fb_cand = head_ok
        if np.any(fb_cand):
            cand_idx = np.where(fb_cand)[0]
            i0 = int(cand_idx[int(np.argmin(cost[cand_idx]))])
        else:
            i0 = 0

    anchor_score_ts = np.where(both_ok, np.exp(-0.20 * np.clip(cost, 0.0, 50.0)), 0.0)

    hw = max(1, _win_n(0.175, grid_hz))
    lo, hi = max(0, i0 - hw), min(n, i0 + hw + 1)
    ym = head_ok[lo:hi]
    if np.any(ym):
        ang = hmd["hmd_yaw_rad"][lo:hi][ym]
        hmd_yaw_stand = float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))
    else:
        hmd_yaw_stand = float(hmd["hmd_yaw_rad"][i0])

    return {
        "i0": i0,
        "t0_s": float(t[i0]),
        "hmd_yaw_stand_rad": hmd_yaw_stand,
        "hmd_yaw_stand_deg": float(np.degrees(hmd_yaw_stand)),
        "y_stand_hmd_m": float(hmd["head_y_m"][i0]) if np.isfinite(hmd["head_y_m"][i0]) else hmd["y_high_m"],
        "y_high_m": float(hmd["y_high_m"]),
        "hand_drop_frac": float(hdf_035[i0]) if hdf_has[i0] else float("nan"),
        "hmd_yaw_rate_dps": float(yaw_r_035[i0]),
        "body_omega_rms_dps": float(body_om_035[i0]),
        "drop_frac": float(drop_035[i0]),
        "head_tilt_deg": float(tilt_035[i0]),
        "anchor_score": float(anchor_score_ts[i0]),
        "anchor_cost": float(cost[i0]),
        "used_fallback": used_fallback,
        "anchor_score_ts": anchor_score_ts,
        "hmd_yaw_rate_035_dps": yaw_r_035,
        "body_omega_035_dps": body_om_035,
    }


def _select_stand_anchor_clean(
    r1_r4: dict[str, Any],
    hmd: dict[str, Any],
    imu_cache: dict[str, dict[str, Any]],
    imu_om_rms_dps: np.ndarray,
    imu_om_ok: np.ndarray,
    imu_coverage: np.ndarray,
) -> dict[str, Any]:
    """Diagnostic sustained-upright anchor (does not alter legacy calibration).

    Rejects raised-arm curls (223204 @ 50.57 s), brief inter-squat breathers
    (223204 @ 21.40 s), and opening UI glances (040823 @ 0-2 s) via:
    - floor-shift-invariant min-hand ratio penalty (hands relaxed at sides),
    - ~2.5 s sustained-posture neighborhood (drop max/mean and body omega),
    - torso (CHEST/WAIST/HIP) uprightness penalty vs calm-upright median,
    - moderate 3.5 s yaw-whip gate and true 0.35 s IMU coverage.
    """
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    n = len(t)

    head_ok = hmd["obs"] & hmd["head_omega_clean_ok"]
    both_ok = head_ok & imu_om_ok

    body_om_035, b_has = _masked_box_mean_clean(imu_om_rms_dps, imu_om_ok, 0.35, grid_hz, fill_value=0.0)
    body_om_100, _ = _masked_box_mean_clean(imu_om_rms_dps, imu_om_ok, 1.00, grid_hz, fill_value=0.0)
    body_om_250, _ = _masked_box_mean_clean(imu_om_rms_dps, imu_om_ok, 2.50, grid_hz, fill_value=0.0)
    hmd_om_035, h_has = _masked_box_mean_clean(hmd["hmd_omega_clean_dps"], head_ok, 0.35, grid_hz, fill_value=0.0)
    yaw_r_035, _ = _masked_box_mean_clean(hmd["hmd_yaw_rate_clean_dps"], head_ok, 0.35, grid_hz, fill_value=0.0)
    yaw_r_100, _ = _masked_box_mean_clean(hmd["hmd_yaw_rate_clean_dps"], head_ok, 1.00, grid_hz, fill_value=0.0)
    yaw_r_250, _ = _masked_box_mean_clean(hmd["hmd_yaw_rate_clean_dps"], head_ok, 2.50, grid_hz, fill_value=0.0)
    vy_035, _ = _masked_box_mean_clean(np.abs(hmd["v_y_clean_mps"]), head_ok, 0.35, grid_hz, fill_value=0.0)
    vxz_035, _ = _masked_box_mean_clean(hmd["v_xz_clean_mps"], head_ok, 0.35, grid_hz, fill_value=0.0)
    drop_035, _ = _masked_box_mean_clean(hmd["drop_frac"], head_ok, 0.35, grid_hz, fill_value=0.0)
    drop_250, _ = _masked_box_mean_clean(hmd["drop_frac"], head_ok, 2.50, grid_hz, fill_value=0.0)
    tilt_035, _ = _masked_box_mean_clean(hmd["head_tilt_deg"], head_ok, 0.35, grid_hz, fill_value=0.0)
    cov_035, _ = _masked_box_mean_clean(imu_coverage, np.ones(n, dtype=bool), 0.35, grid_hz, fill_value=0.0)

    # Sustained 2.5 s drop maximum catches brief breathers between squats
    win_25s = _win_n(2.5, grid_hz)
    drop_for_max = np.where(head_ok, hmd["drop_frac"], 0.0)
    drop_max_250 = maximum_filter1d(drop_for_max, size=win_25s, mode="nearest") if n > 1 else drop_for_max

    # Torso uprightness penalty relative to calm-upright median (when connected)
    # Use worst (max) tilt across CHEST/WAIST/HIP so a waist bend during an
    # inter-squat breather is not diluted by upright shoulders or pelvis.
    calm_upright = (
        hmd["obs"]
        & (hmd["drop_frac"] <= 0.06)
        & (hmd["head_tilt_deg"] <= 20.0)
        & (body_om_035 <= 15.0)
    )
    calm_low_drop = hmd["obs"] & (hmd["drop_frac"] <= 0.08)
    torso_tilt_max = np.zeros(n, dtype=np.float64)
    torso_tilts_i0_src: dict[str, np.ndarray] = {}
    for s in _TORSO_SLOTS:
        c = imu_cache[s]
        if not c["connected"]:
            continue
        u_ref = _estimate_stand_local_up_clean(c["R"], c["obs"], [calm_upright, calm_low_drop])
        td = np.degrees(np.arccos(_cos_tilt_from_stand(c["R"], u_ref)))
        td_035, td_has = _masked_box_mean_clean(td, c["obs"], 0.35, grid_hz, fill_value=0.0)
        torso_tilts_i0_src[s] = td_035
        torso_tilt_max = np.maximum(torso_tilt_max, np.where(td_has, td_035, 0.0))
    torso_pen = 1.2 * (np.maximum(0.0, torso_tilt_max - 1.0) / 1.5) ** 2

    # Floor-shift-invariant min-hand ratio: ~1.0 relaxed at sides, low on curls/UI raise
    hmr = hmd["hand_min_ratio"]
    hmr_ok = head_ok & np.isfinite(hmr)
    hmr_035, hmr_has = _masked_box_mean_clean(np.where(hmr_ok, hmr, 0.0), hmr_ok, 0.35, grid_hz, fill_value=1.0)
    hand_deficit = np.maximum(0.0, 0.80 - hmr_035)
    hand_pen = np.where(hmr_has, (hand_deficit / 0.18) ** 2, 0.0)

    hdf = hmd["hand_drop_frac"]
    hdf_ok = head_ok & np.isfinite(hdf)
    hdf_035, hdf_has = _masked_box_mean_clean(np.where(hdf_ok, hdf, 0.0), hdf_ok, 0.35, grid_hz, fill_value=0.33)

    drop_pen = (
        (np.maximum(0.0, drop_035 - 0.045) / 0.05) ** 2
        + 0.5 * (np.maximum(0.0, -drop_035 - 0.04) / 0.06) ** 2
    )
    drop_sust_pen = (
        (np.maximum(0.0, drop_250 - 0.05) / 0.06) ** 2
        + 1.5 * (np.maximum(0.0, drop_max_250 - 0.08) / 0.08) ** 2
    )
    tilt_pen = (np.maximum(0.0, tilt_035 - 12.0) / 10.0) ** 2
    body_pen = (
        (body_om_035 / 4.5) ** 2
        + 0.35 * (body_om_100 / 6.0) ** 2
        + 0.8 * (body_om_250 / 8.0) ** 2
    )
    head_pen = (hmd_om_035 / 8.0) ** 2

    yr_for_win = np.where(head_ok, hmd["hmd_yaw_rate_clean_dps"], 0.0)
    win_35s = _win_n(3.5, grid_hz)
    yaw_r_max_35s = maximum_filter1d(yr_for_win, size=win_35s, mode="nearest") if n > 1 else yr_for_win
    # Bound 2.5 s head-yaw penalty so pure neck turns around a calm upright
    # body (e.g. 223204 @ 10.09 s) do not lose to an inter-squat breather.
    yaw_pen = (
        (yaw_r_035 / 4.5) ** 2
        + 0.75 * (yaw_r_100 / 6.0) ** 2
        + 2.0 * _sigmoid((yaw_r_250 - 12.0) / 4.0)
        + 6.0 * _sigmoid((yaw_r_035 - 8.0) / 2.0)
        + 2.5 * _sigmoid((yaw_r_max_35s - 22.0) / 5.0)
    )
    vel_pen = (vy_035 / 0.08) ** 2 + (vxz_035 / 0.12) ** 2
    cov_pen = 2.0 * (1.0 - np.clip(cov_035, 0.0, 1.0)) ** 2

    cost = (
        drop_pen
        + drop_sust_pen
        + tilt_pen
        + body_pen
        + head_pen
        + yaw_pen
        + vel_pen
        + 2.5 * hand_pen
        + torso_pen
        + cov_pen
    )

    margin_n = _win_n(0.25, grid_hz)
    interior = np.ones(n, dtype=bool)
    if n > 2 * margin_n + 10:
        interior[:margin_n] = False
        interior[-margin_n:] = False

    primary_cand = (
        both_ok
        & b_has
        & h_has
        & interior
        & (drop_035 <= 0.10)
        & (tilt_035 <= 22.0)
        & (yaw_r_035 <= 10.0)
        & (body_om_035 <= 12.0)
    )
    used_fallback = False
    if np.any(primary_cand):
        cand_idx = np.where(primary_cand)[0]
        i0 = int(cand_idx[int(np.argmin(cost[cand_idx]))])
    else:
        used_fallback = True
        fb_cand = head_ok & h_has & interior
        if not np.any(fb_cand):
            fb_cand = head_ok
        if np.any(fb_cand):
            cand_idx = np.where(fb_cand)[0]
            i0 = int(cand_idx[int(np.argmin(cost[cand_idx]))])
        else:
            i0 = 0

    anchor_score_ts = np.where(both_ok, np.exp(-0.20 * np.clip(cost, 0.0, 50.0)), 0.0)

    hw = max(1, _win_n(0.175, grid_hz))
    lo, hi = max(0, i0 - hw), min(n, i0 + hw + 1)
    ym = head_ok[lo:hi]
    if np.any(ym):
        ang = hmd["hmd_yaw_rad"][lo:hi][ym]
        hmd_yaw_stand = float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))
    else:
        hmd_yaw_stand = float(hmd["hmd_yaw_rad"][i0])

    return {
        "i0": i0,
        "t0_s": float(t[i0]),
        "hmd_yaw_stand_rad": hmd_yaw_stand,
        "hmd_yaw_stand_deg": float(np.degrees(hmd_yaw_stand)),
        "y_stand_hmd_m": float(hmd["head_y_m"][i0]) if np.isfinite(hmd["head_y_m"][i0]) else hmd["y_high_m"],
        "y_high_m": float(hmd["y_high_m"]),
        "hand_drop_frac": float(hdf_035[i0]) if hdf_has[i0] else float("nan"),
        "hand_min_ratio": float(hmr_035[i0]) if hmr_has[i0] else float("nan"),
        "imu_coverage": float(cov_035[i0]),
        "hmd_yaw_rate_dps": float(yaw_r_035[i0]),
        "body_omega_rms_dps": float(body_om_035[i0]),
        "body_omega_250_dps": float(body_om_250[i0]),
        "drop_frac": float(drop_035[i0]),
        "drop_max_250": float(drop_max_250[i0]),
        "head_tilt_deg": float(tilt_035[i0]),
        "torso_tilt_deg": {s: float(v[i0]) for s, v in torso_tilts_i0_src.items()},
        "anchor_score": float(anchor_score_ts[i0]),
        "anchor_cost": float(cost[i0]),
        "used_fallback": used_fallback,
        "anchor_score_ts": anchor_score_ts,
        "hmd_yaw_rate_035_dps": yaw_r_035,
        "body_omega_035_dps": body_om_035,
    }


# ---------------------------------------------------------------------------
# Section 3: ChatGPT RC1 local velocity-canceling support motion (in-file)
# ---------------------------------------------------------------------------
def _compute_stance_posture(
    r1_r4: dict[str, Any],
    prior_non_seated: np.ndarray,
    drop_frac: np.ndarray,
    chest_tilt_deg: np.ndarray,
    thigh_L_cos: np.ndarray,
    thigh_R_cos: np.ndarray,
) -> np.ndarray:
    """Bilateral chair guard for stance recognition (protects single-leg lifts)."""
    geom = r1_r4["copies"]["geom"]
    strap = r1_r4["copies"]["strap_4_2hz"]
    sensors = ("L_TH", "R_TH", "CHEST")
    if "HEAD" not in geom or any(
        k not in strap or r1_r4.get("polarity", {}).get(k, {}).get("quarantined", False)
        for k in sensors
    ):
        return prior_non_seated.copy()

    valid = np.asarray(geom["HEAD"]["observed_mask"], dtype=bool).copy()
    for k in sensors:
        valid &= np.asarray(strap[k]["observed_mask"], dtype=bool)
    valid &= (
        np.isfinite(drop_frac)
        & np.isfinite(chest_tilt_deg)
        & np.isfinite(thigh_L_cos)
        & np.isfinite(thigh_R_cos)
    )
    hz = float(r1_r4["meta"]["grid_hz"])

    def _smooth(x: np.ndarray, seconds: float) -> np.ndarray:
        width = max(1, round(seconds * hz))
        num = uniform_filter1d(np.where(valid, x, 0.0), width, mode="nearest")
        den = uniform_filter1d(valid.astype(np.float64), width, mode="nearest")
        return num / np.maximum(den, 1e-12)

    tilted = expit((0.60 - np.maximum(_smooth(thigh_L_cos, 0.30), _smooth(thigh_R_cos, 0.30))) / 0.08)
    chair = (
        expit((_smooth(drop_frac, 0.40) - 0.14) / 0.03)
        * tilted
        * expit((34.0 - _smooth(chest_tilt_deg, 0.40)) / 5.0)
    )
    return np.where(valid, np.minimum(prior_non_seated, 1.0 - 0.95 * chair), prior_non_seated)


def _compute_local_support_side(
    r1_r4: dict[str, Any],
    stance_posture_w: np.ndarray,
    side: str,
) -> dict[str, np.ndarray]:
    """Per-leg local velocity-canceling support evidence before any body geometry."""
    n = len(r1_r4["t_grid_s"])
    hz = float(r1_r4["meta"]["grid_hz"])
    slot = side + "_SH"
    data = r1_r4["copies"]["strap_4_2hz"].get(slot)
    valid = np.zeros(n, dtype=bool)
    out: dict[str, np.ndarray] = {"valid": valid}
    for key in ("quiet", "pivot", "support", "roll", "swing"):
        out[key] = np.zeros(n, dtype=np.float64)

    if (
        data is None
        or r1_r4.get("polarity", {}).get(slot, {}).get("quarantined", False)
        or not r1_r4.get("input_stats", {}).get(slot, {}).get("has_acceleration", False)
    ):
        return out

    a = np.asarray(data["lin_acc"], dtype=np.float64)
    omega = np.radians(np.asarray(data["omega_mag_dps"], dtype=np.float64))
    valid[:] = (
        np.asarray(data["observed_mask"], dtype=bool)
        & np.asarray(data["deriv_observed_mask"], dtype=bool)
        & np.isfinite(a).all(axis=1)
        & np.isfinite(omega)
    )
    velocity_scale = _LM_ACC_SCALE * _LM_STEP_S
    neighborhood = 2 * round(_LM_STEP_S * hz) + 1
    short = max(1, round(_LM_SHORT_S * hz))

    for i, j in contiguous_runs(valid):
        if j - i < short:
            valid[i:j] = False
            continue
        sl = slice(i, j)

        def _local(v: np.ndarray, width: int = short) -> np.ndarray:
            return uniform_filter1d(v, width, axis=0, mode="constant")

        count = _local(np.ones(j - i, dtype=np.float64))
        acc2 = _local(np.sum(a[sl] ** 2, axis=1)) / count / (_LM_ACC_SCALE ** 2)
        rate2 = _local(omega[sl] ** 2) / count
        quiet = 1.0 / (1.0 + np.maximum(acc2 + rate2 / (_LM_QUIET_RATE ** 2), 0.0))
        flex = np.maximum(acc2 + rate2 / (_LM_FLEX_RATE ** 2), 0.0) / 3.0

        vel = np.zeros_like(a[sl])
        vel[1:] = np.cumsum((a[i : j - 1] + a[i + 1 : j]) * (0.5 / hz), axis=0)
        w = (1.0 + flex) ** -2
        v0 = _local(vel * w[:, None], neighborhood) / np.maximum(
            _local(w, neighborhood)[:, None], 1e-12
        )
        speed2 = np.sum((vel - v0) ** 2, axis=1)
        low_speed = 1.0 / (1.0 + (speed2 / (velocity_scale ** 2)) ** 2)
        posture = np.clip(stance_posture_w[sl], 0.0, 1.0)
        support = posture * low_speed
        pivot = support / (1.0 + flex)
        out["quiet"][sl] = quiet
        out["support"][sl] = support
        out["swing"][sl] = posture * (1.0 - low_speed)
        out["pivot"][sl] = pivot
        out["roll"][sl] = (support - pivot) * (1.0 - quiet)
    return out


# ---------------------------------------------------------------------------
# Section 4A: Exact Legacy Calibration Regimes (zero-drift R6..R12 contract)
# ---------------------------------------------------------------------------
def _compute_legacy_regimes(
    r1_r4: dict[str, Any],
    hmd: dict[str, Any],
    anchor: dict[str, Any],
    imu_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Reproduce exact parent_r5.py (v3.4) or round1_snapshot (v3.5 Fix B) math."""
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    n = len(t)

    anchor_win = np.abs(t - anchor["t0_s"]) <= 1.0
    stand_hint = (
        hmd["obs"]
        & (hmd["drop_frac"] <= 0.06)
        & (hmd["head_tilt_deg"] <= 20.0)
        & (anchor["body_omega_035_dps"] <= 15.0)
    )
    if int(np.sum(stand_hint & anchor_win)) >= 25:
        stand_hint_use = stand_hint & anchor_win
    elif int(np.sum(stand_hint)) >= 25:
        stand_hint_use = stand_hint
    else:
        stand_hint_use = hmd["obs"] & (hmd["drop_frac"] <= 0.08)

    imu_data: dict[str, dict[str, Any]] = {}
    for s in _LEG_TORSO_SLOTS:
        c = imu_cache[s]
        if not c["connected"]:
            imu_data[s] = {"connected": False}
            continue
        u_stand = _estimate_stand_local_up_legacy(c["R"], c["obs"], stand_hint_use)
        cos_t = _cos_tilt_from_stand(c["R"], u_stand)
        tilt_deg = np.degrees(np.arccos(cos_t))
        imu_data[s] = {
            "connected": True,
            "has_acc": c["has_acc"],
            "obs": c["obs"],
            "dok": c["dok"],
            "om_w": c["om_w_leg"],
            "om_mag": c["om_mag_leg"],
            "a_mag": c["a_mag_leg"],
            "u_stand": u_stand,
            "cos_tilt": cos_t,
            "tilt_deg": tilt_deg,
        }

    # --- 1) Legacy non_seated_w ---
    drop_sm, _ = _masked_box_mean_legacy(hmd["drop_frac"], hmd["obs"], 0.40, grid_hz, fill_value=0.0)
    drop_long, _ = _masked_box_mean_legacy(hmd["drop_frac"], hmd["obs"], 2.00, grid_hz, fill_value=0.0)

    def _smooth_non_seated_leg(th_name: str) -> tuple[np.ndarray, np.ndarray]:
        th = imu_data[th_name]
        hp = imu_data["HIP"]
        if th["connected"]:
            th_cos = th["cos_tilt"]
            th_cos_sm, _ = _masked_box_mean_legacy(th_cos, th["obs"], 0.30, grid_hz, fill_value=1.0)
            th_gate = _sigmoid((th_cos_sm - 0.22) / 0.08)
            th_cos_long, _ = _masked_box_mean_legacy(th_cos, th["obs"], 1.50, grid_hz, fill_value=1.0)
            seated_sustained = _sigmoid((drop_long - 0.18) / 0.05) * _sigmoid((0.28 - th_cos_long) / 0.08)
            ns_th = th_gate * (1.0 - 0.92 * seated_sustained)
        else:
            th_cos = np.ones(n, dtype=np.float64)
            ns_th = _sigmoid((0.28 - drop_sm) / 0.08)

        if hp["connected"]:
            hp_cos_sm, _ = _masked_box_mean_legacy(hp["cos_tilt"], hp["obs"], 0.30, grid_hz, fill_value=1.0)
            hp_gate = _sigmoid((hp_cos_sm - 0.22) / 0.10)
            ns_th = ns_th * hp_gate
        return np.clip(ns_th, 0.0, 1.0), th_cos

    ns_L, th_L_cos = _smooth_non_seated_leg("L_TH")
    ns_R, th_R_cos = _smooth_non_seated_leg("R_TH")
    non_seated_w = 0.5 * (ns_L + ns_R)

    # --- 2) Legacy planted_L/R_w (v3.4 constant sigma_w=0.22 vs v3.5 Fix B 0.22->0.55) ---
    sigma_a = 0.45
    sigma_w = 0.22
    if _LEGACY_IN_PLACE_BEND_RELAXATION:
        v_xz_hmd = np.where(np.isfinite(hmd["v_xz_mps"]), np.abs(hmd["v_xz_mps"]), 0.0)
        drop_hmd = np.where(np.isfinite(hmd["drop_frac"]), hmd["drop_frac"], 0.0)
        in_place_bend_base = _sigmoid((0.18 - v_xz_hmd) / 0.05) * _sigmoid((drop_hmd - 0.10) / 0.04)
    else:
        in_place_bend_base = None

    def _compute_planted(sh_name: str, ns_gate: np.ndarray) -> dict[str, Any]:
        sh = imu_data[sh_name]
        if not sh["connected"]:
            z = np.zeros(n, dtype=np.float64)
            return {
                "w": z,
                "shoe": z,
                "mode": "disconnected",
                "em_info": {},
                "cos_tilt": np.ones(n, dtype=np.float64),
                "acc_mps2": z,
                "omega_rps": z,
            }
        has_acc = sh["has_acc"]
        ok_m = sh["obs"] & sh["dok"]
        if in_place_bend_base is not None:
            in_place_bend = in_place_bend_base * ns_gate
            sigma_w_eff: np.ndarray | float = sigma_w + (0.55 - sigma_w) * in_place_bend
        else:
            sigma_w_eff = sigma_w
        if has_acc:
            energy = (sh["a_mag"] / sigma_a) ** 2 + (sh["om_mag"] / sigma_w_eff) ** 2
            mode = "shoe_glrt"
            fb_t0 = 2.6
        else:
            energy = (sh["om_mag"] / sigma_w_eff) ** 2
            mode = "ared_gyro_fallback"
            fb_t0 = 3.2
        shoe_stat, shoe_has = _masked_box_mean_legacy(energy, ok_m, 0.20, grid_hz, fill_value=99.0)
        fit_mask = shoe_has & ok_m & (sh["cos_tilt"] > 0.50) & (ns_gate > 0.30)
        if int(np.sum(fit_mask)) < 100:
            fit_mask = shoe_has & ok_m
        p_still, em_info = _fit_shoe_posterior_1d(shoe_stat, fit_mask, fallback_t0=fb_t0, fallback_scale=1.15)
        sh_cos_sm, _ = _masked_box_mean_legacy(sh["cos_tilt"], sh["obs"], 0.20, grid_hz, fill_value=1.0)
        upright_sh = _sigmoid((sh_cos_sm - 0.55) / 0.08)
        w_plant = np.where(shoe_has, p_still * upright_sh * ns_gate, 0.0)
        return {
            "w": np.clip(w_plant, 0.0, 1.0),
            "shoe": np.where(shoe_has, shoe_stat, np.nan),
            "mode": mode,
            "em_info": em_info,
            "cos_tilt": sh["cos_tilt"],
            "acc_mps2": sh["a_mag"],
            "omega_rps": sh["om_mag"],
        }

    pl_L = _compute_planted("L_SH", ns_L)
    pl_R = _compute_planted("R_SH", ns_R)
    planted_L_w = pl_L["w"]
    planted_R_w = pl_R["w"]

    # --- 3) Legacy body_still_w & quiet_stand_w ---
    body_om_sm, b_ok = _masked_box_mean_legacy(
        anchor["body_omega_035_dps"],
        np.isfinite(anchor["body_omega_035_dps"]),
        0.25,
        grid_hz,
        fill_value=99.0,
    )

    acc_sq = np.zeros(n, dtype=np.float64)
    acc_cnt = np.zeros(n, dtype=np.float64)
    for s, d in imu_data.items():
        if d["connected"] and d["has_acc"]:
            ok = d["obs"]
            acc_sq += np.where(ok, d["a_mag"] ** 2, 0.0)
            acc_cnt += ok.astype(np.float64)
    has_any_acc = acc_cnt > 0.5
    body_acc_rms = np.where(has_any_acc, np.sqrt(acc_sq / np.maximum(acc_cnt, 1.0)), 0.0)
    body_acc_sm, _ = _masked_box_mean_legacy(body_acc_rms, has_any_acc, 0.25, grid_hz, fill_value=0.0)

    body_om_rad = np.radians(body_om_sm)
    body_still_w = np.where(
        b_ok,
        np.exp(-0.5 * (body_om_rad / 0.16) ** 2) * np.exp(-0.5 * (body_acc_sm / 0.45) ** 2),
        0.0,
    )
    quiet_stand_w = (
        body_still_w
        * _sigmoid((0.075 - hmd["drop_frac"]) / 0.025)
        * _sigmoid((16.0 - hmd["head_tilt_deg"]) / 6.0)
        * _sigmoid((8.0 - hmd["hmd_yaw_rate_dps"]) / 3.0)
        * non_seated_w
    )

    # --- 4) Legacy walk_swing_w ---
    v_xz_gate = _sigmoid((hmd["v_xz_mps"] - 0.16) / 0.08)
    alt_raw = np.abs(planted_L_w - planted_R_w)
    alt_sm, _ = _masked_box_mean_legacy(alt_raw, np.ones(n, dtype=bool), 0.45, grid_hz, fill_value=0.0)
    shin_om_max = np.maximum(pl_L["omega_rps"], pl_R["omega_rps"])
    shin_om_sm, _ = _masked_box_mean_legacy(shin_om_max, np.ones(n, dtype=bool), 0.30, grid_hz, fill_value=0.0)
    shin_rate_gate = _sigmoid((shin_om_sm - 0.90) / 0.35)
    upright_walk = _sigmoid((0.18 - hmd["drop_frac"]) / 0.05) * non_seated_w
    walk_alt = np.clip(alt_sm * 1.6, 0.0, 1.0) * shin_rate_gate
    walk_swing_w = upright_walk * np.clip(
        np.maximum(v_xz_gate, 0.85 * walk_alt) * (0.35 + 0.65 * shin_rate_gate), 0.0, 1.0
    )

    # --- 5) Legacy bend_exc_w ---
    ch = imu_data["CHEST"]
    hp = imu_data["HIP"]
    ch_tilt = ch["tilt_deg"] if ch["connected"] else np.zeros(n, dtype=np.float64)
    hp_tilt = hp["tilt_deg"] if hp["connected"] else np.zeros(n, dtype=np.float64)
    torso_tilt_max = np.maximum(ch_tilt, hp_tilt)
    drop_exc = _sigmoid((hmd["drop_frac"] - 0.08) / 0.035)
    tilt_exc = _sigmoid((torso_tilt_max - 22.0) / 8.0)
    bend_exc_w = np.clip(np.maximum(drop_exc, tilt_exc) * non_seated_w, 0.0, 1.0)

    # --- 6) Legacy chest_sag_guard_w ---
    if ch["connected"]:
        ch_ok = ch["obs"] & ch["dok"]
        ch_tilt_sm, _ = _masked_box_mean_legacy(ch_tilt, ch["obs"], 1.00, grid_hz, fill_value=0.0)
        ch_omy_sm, _ = _masked_box_rms_legacy(ch["om_w"][:, 1], ch_ok, 1.00, grid_hz, fill_value=0.0)
        ch_omm_sm, _ = _masked_box_rms_legacy(ch["om_mag"], ch_ok, 1.00, grid_hz, fill_value=0.0)
    else:
        ch_tilt_sm = np.zeros(n, dtype=np.float64)
        ch_omy_sm = np.zeros(n, dtype=np.float64)
        ch_omm_sm = np.zeros(n, dtype=np.float64)

    if hp["connected"]:
        hp_ok = hp["obs"] & hp["dok"]
        hp_omy_sm, _ = _masked_box_rms_legacy(hp["om_w"][:, 1], hp_ok, 1.00, grid_hz, fill_value=0.0)
        hp_omm_sm, _ = _masked_box_rms_legacy(hp["om_mag"], hp_ok, 1.00, grid_hz, fill_value=0.0)
    else:
        hp_omy_sm = np.zeros(n, dtype=np.float64)
        hp_omm_sm = np.zeros(n, dtype=np.float64)

    torso_omy_sm = np.maximum(ch_omy_sm, hp_omy_sm)
    torso_omm_sm = np.maximum(ch_omm_sm, hp_omm_sm)
    env_n = _win_n(1.40, grid_hz)
    torso_omy_env = maximum_filter1d(torso_omy_sm, size=env_n, mode="nearest") if n > 1 else torso_omy_sm
    torso_yaw_dps = np.degrees(torso_omy_env)
    torso_yaw_frac_raw = torso_omy_sm / (torso_omm_sm + 0.05)
    torso_yaw_frac = maximum_filter1d(torso_yaw_frac_raw, size=env_n, mode="nearest") if n > 1 else torso_yaw_frac_raw

    deep_bend_w = _sigmoid((ch_tilt_sm - 30.0) / 8.0)
    turn_risk = _sigmoid((torso_yaw_dps - 10.0) / 3.5) * _sigmoid((torso_yaw_frac - 0.12) / 0.05)
    chest_sag_guard_w = np.clip(1.0 - deep_bend_w * turn_risk, 0.0, 1.0)

    return {
        "planted_L_w": planted_L_w,
        "planted_R_w": planted_R_w,
        "walk_swing_w": np.clip(walk_swing_w, 0.0, 1.0),
        "quiet_stand_w": np.clip(quiet_stand_w, 0.0, 1.0),
        "body_still_w": np.clip(body_still_w, 0.0, 1.0),
        "bend_exc_w": bend_exc_w,
        "chest_sag_guard_w": chest_sag_guard_w,
        "non_seated_w": non_seated_w,
        "non_seated_L_w": ns_L,
        "non_seated_R_w": ns_R,
        "planted_L_mode": pl_L["mode"],
        "planted_R_mode": pl_R["mode"],
        "planted_L_em": pl_L["em_info"],
        "planted_R_em": pl_R["em_info"],
        "diagnostics": {
            "drop_frac": hmd["drop_frac"],
            "v_xz_mps": hmd["v_xz_mps"],
            "v_y_mps": hmd["v_y_mps"],
            "hmd_yaw_rad": hmd["hmd_yaw_rad"],
            "hmd_yaw_rate_dps": hmd["hmd_yaw_rate_dps"],
            "head_tilt_deg": hmd["head_tilt_deg"],
            "chest_tilt_deg": ch_tilt,
            "hip_tilt_deg": hp_tilt,
            "thigh_L_cos": np.where(imu_data["L_TH"]["obs"], th_L_cos, np.nan) if imu_data["L_TH"]["connected"] else th_L_cos,
            "thigh_R_cos": np.where(imu_data["R_TH"]["obs"], th_R_cos, np.nan) if imu_data["R_TH"]["connected"] else th_R_cos,
            "shin_L_cos": np.where(imu_data["L_SH"]["obs"], pl_L["cos_tilt"], np.nan) if imu_data["L_SH"]["connected"] else pl_L["cos_tilt"],
            "shin_R_cos": np.where(imu_data["R_SH"]["obs"], pl_R["cos_tilt"], np.nan) if imu_data["R_SH"]["connected"] else pl_R["cos_tilt"],
            "shoe_L": pl_L["shoe"],
            "shoe_R": pl_R["shoe"],
            "shin_L_acc_mps2": pl_L["acc_mps2"],
            "shin_R_acc_mps2": pl_R["acc_mps2"],
            "shin_L_omega_rps": pl_L["omega_rps"],
            "shin_R_omega_rps": pl_R["omega_rps"],
            "torso_yaw_dps": torso_yaw_dps,
            "torso_yaw_frac": torso_yaw_frac,
            "y_high_m": hmd["y_high_m"],
            "height_scale_m": hmd["height_scale_m"],
            "u_stand": {s: d["u_stand"] for s, d in imu_data.items() if d["connected"]},
        },
    }


# ---------------------------------------------------------------------------
# Section 4B: Clean First-Pass Movement Recognition & Diagnostic Regimes
# ---------------------------------------------------------------------------
def _compute_clean_regimes(
    r1_r4: dict[str, Any],
    hmd: dict[str, Any],
    anchor_clean: dict[str, Any],
    imu_cache: dict[str, dict[str, Any]],
    imu_om_rms_clean: np.ndarray,
    imu_om_ok_clean: np.ndarray,
) -> dict[str, Any]:
    """Isolated clean movement recognition & diagnostic posture curves."""
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    n = len(t)

    anchor_win = np.abs(t - anchor_clean["t0_s"]) <= 1.0
    bom = anchor_clean["body_omega_035_dps"]
    hint_anchor_strict = (
        hmd["obs"] & anchor_win & (hmd["drop_frac"] <= 0.06) & (hmd["head_tilt_deg"] <= 20.0) & (bom <= 15.0)
    )
    hint_global_strict = hmd["obs"] & (hmd["drop_frac"] <= 0.06) & (hmd["head_tilt_deg"] <= 20.0) & (bom <= 15.0)
    hint_calm_low = hmd["obs"] & (hmd["drop_frac"] <= 0.08) & (bom <= 20.0)
    hint_low_drop = hmd["obs"] & (hmd["drop_frac"] <= 0.08)
    hint_masks = [hint_anchor_strict, hint_global_strict, hint_calm_low, hint_low_drop]

    imu_data: dict[str, dict[str, Any]] = {}
    for s in _LEG_TORSO_SLOTS:
        c = imu_cache[s]
        if not c["connected"]:
            imu_data[s] = {"connected": False}
            continue
        u_stand = _estimate_stand_local_up_clean(c["R"], c["obs"], hint_masks)
        cos_raw = _cos_tilt_from_stand(c["R"], u_stand)
        cos_interp = _interp_across_gaps_bounded(t, cos_raw, c["obs"], grid_hz, max_gap_s=_MAX_POSTURE_GAP_S)
        tilt_deg = np.degrees(np.arccos(np.clip(cos_interp, -1.0, 1.0)))
        d = dict(c)
        d.update({
            "u_stand": u_stand,
            "cos_tilt": cos_raw,
            "cos_interp": cos_interp,
            "tilt_deg": tilt_deg,
        })
        imu_data[s] = d

    # --- 1) Clean non_seated (bounded <= 0.35 s interpolation + chair/couch/kneel/lying) ---
    drop_interp = _interp_across_gaps_bounded(
        t, hmd["drop_frac"], hmd["obs"], grid_hz, max_gap_s=_MAX_POSTURE_GAP_S
    )
    drop_sm, _ = _masked_box_mean_clean(drop_interp, np.ones(n, dtype=bool), 0.40, grid_hz, fill_value=0.0)
    drop_long, _ = _masked_box_mean_clean(drop_interp, np.ones(n, dtype=bool), 1.50, grid_hz, fill_value=0.0)

    y_high_m = float(hmd["y_high_m"])
    lying_only_clip = (y_high_m < 0.85) or (y_high_m < 0.98 and float(hmd["fwd_y_med"]) > 0.45)

    ch = imu_data["CHEST"]
    hp = imu_data["HIP"]
    ch_tilt_sm = (
        _masked_box_mean_clean(ch["tilt_deg"], np.ones(n, dtype=bool), 0.40, grid_hz, fill_value=0.0)[0]
        if ch["connected"] else np.zeros(n, dtype=np.float64)
    )
    hp_cos_sm = (
        _masked_box_mean_clean(hp["cos_interp"], np.ones(n, dtype=bool), 0.30, grid_hz, fill_value=1.0)[0]
        if hp["connected"] else np.ones(n, dtype=np.float64)
    )
    hp_gate = _sigmoid((hp_cos_sm - 0.22) / 0.10) if hp["connected"] else np.ones(n, dtype=np.float64)

    def _shin_cos_sm(sh_name: str) -> np.ndarray:
        sh = imu_data[sh_name]
        if not sh["connected"]:
            return np.ones(n, dtype=np.float64)
        return _masked_box_mean_clean(sh["cos_interp"], np.ones(n, dtype=bool), 0.25, grid_hz, fill_value=1.0)[0]

    sh_L_cos_sm = _shin_cos_sm("L_SH")
    sh_R_cos_sm = _shin_cos_sm("R_SH")

    def _smooth_non_seated_clean(th_name: str, sh_cos_sm: np.ndarray, sh_conn: bool) -> tuple[np.ndarray, np.ndarray]:
        th = imu_data[th_name]
        if th["connected"]:
            th_cos_interp = th["cos_interp"]
            th_cos_sm, _ = _masked_box_mean_clean(th_cos_interp, np.ones(n, dtype=bool), 0.30, grid_hz, fill_value=1.0)
            th_cos_long, _ = _masked_box_mean_clean(th_cos_interp, np.ones(n, dtype=bool), 1.50, grid_hz, fill_value=1.0)
            th_gate = _sigmoid((th_cos_sm - 0.22) / 0.08)
            couch_sustained = _sigmoid((drop_long - 0.14) / 0.04) * _sigmoid((0.30 - th_cos_long) / 0.07)
            if ch["connected"]:
                chair_upright = (
                    _sigmoid((drop_sm - 0.14) / 0.03)
                    * _sigmoid((0.60 - th_cos_sm) / 0.08)
                    * _sigmoid((34.0 - ch_tilt_sm) / 5.0)
                )
            else:
                chair_upright = _sigmoid((drop_sm - 0.16) / 0.03) * _sigmoid((0.45 - th_cos_sm) / 0.08)
            ns_leg = th_gate * (1.0 - 0.95 * couch_sustained) * (1.0 - 0.95 * chair_upright)
            th_cos_out = np.where(th["obs"], th["cos_tilt"], np.nan)
        else:
            ns_leg = _sigmoid((0.28 - drop_sm) / 0.08)
            th_cos_out = np.ones(n, dtype=np.float64)

        if sh_conn:
            kneel = _sigmoid((drop_sm - 0.18) / 0.04) * _sigmoid((0.45 - sh_cos_sm) / 0.08)
            ns_leg = ns_leg * (1.0 - 0.95 * kneel)

        ns_leg = ns_leg * hp_gate
        if lying_only_clip:
            ns_leg = np.zeros(n, dtype=np.float64)
        return np.clip(ns_leg, 0.0, 1.0), th_cos_out

    ns_clean_L, th_L_cos_clean = _smooth_non_seated_clean("L_TH", sh_L_cos_sm, imu_data["L_SH"]["connected"])
    ns_clean_R, th_R_cos_clean = _smooth_non_seated_clean("R_TH", sh_R_cos_sm, imu_data["R_SH"]["connected"])
    non_seated_clean_w = 0.5 * (ns_clean_L + ns_clean_R)

    # --- 2) Gemini monotonic Gaussian foot_contact vs ankle_still (zero EM, zero bend hack) ---
    def _compute_foot_and_ankle(sh_name: str, sh_cos_sm: np.ndarray, ns_side: np.ndarray) -> dict[str, Any]:
        sh = imu_data[sh_name]
        if not sh["connected"]:
            z = np.zeros(n, dtype=np.float64)
            nan_a = np.full(n, np.nan, dtype=np.float64)
            return {"fc": z, "as": z, "swm": z, "shoe_fc": nan_a, "shoe_as": nan_a, "omega_rps": z}
        has_acc = sh["has_acc"]
        ok_m = sh["om_ok_clean"] & (sh["a_ok_clean"] if has_acc else True)
        if has_acc:
            e_fc = (sh["a_mag_clean"] / _FC_SIGMA_A) ** 2 + (sh["om_mag_clean"] / _FC_SIGMA_W) ** 2
            e_as = (sh["a_mag_clean"] / _AS_SIGMA_A) ** 2 + (sh["om_mag_clean"] / _AS_SIGMA_W) ** 2
        else:
            e_fc = (sh["om_mag_clean"] / _FC_GYRO_ONLY_W) ** 2
            e_as = (sh["om_mag_clean"] / _AS_GYRO_ONLY_W) ** 2

        fc_stat, fc_has = _masked_box_mean_clean(e_fc, ok_m, 0.20, grid_hz, fill_value=0.0)
        as_stat, as_has = _masked_box_mean_clean(e_as, ok_m, 0.20, grid_hz, fill_value=0.0)
        p_fc = np.where(fc_has, np.exp(-0.5 * np.clip(fc_stat, 0.0, 200.0)), 0.0)
        p_as = np.where(as_has, np.exp(-0.5 * np.clip(as_stat, 0.0, 200.0)), 0.0)

        upright_sh = _sigmoid((sh_cos_sm - 0.55) / 0.08)
        gate = upright_sh * ns_side
        fc_w = np.clip(p_fc * gate, 0.0, 1.0)
        as_w = np.clip(p_as * gate, 0.0, 1.0)
        return {
            "fc": fc_w,
            "as": as_w,
            "swm": np.clip(fc_w - as_w, 0.0, 1.0),
            "shoe_fc": np.where(fc_has, fc_stat, np.nan),
            "shoe_as": np.where(as_has, as_stat, np.nan),
            "omega_rps": sh["om_mag_clean"],
        }

    fa_L = _compute_foot_and_ankle("L_SH", sh_L_cos_sm, ns_clean_L)
    fa_R = _compute_foot_and_ankle("R_SH", sh_R_cos_sm, ns_clean_R)

    # --- 3) ChatGPT RC1 local velocity-canceling support curves ---
    ch_tilt_clean = np.where(ch["ck"], ch["tilt_deg"], 0.0) if ch["connected"] else np.zeros(n, dtype=np.float64)
    hp_tilt_clean = np.where(hp["ck"], hp["tilt_deg"], 0.0) if hp["connected"] else np.zeros(n, dtype=np.float64)
    stance_posture_w = _compute_stance_posture(
        r1_r4, non_seated_clean_w, hmd["drop_frac"], ch_tilt_clean, th_L_cos_clean, th_R_cos_clean
    )
    loc_L = _compute_local_support_side(r1_r4, stance_posture_w, "L")
    loc_R = _compute_local_support_side(r1_r4, stance_posture_w, "R")

    # --- 4) Clean body stillness & quiet standing ---
    body_om_sm, b_ok = _masked_box_mean_clean(imu_om_rms_clean, imu_om_ok_clean, 0.30, grid_hz, fill_value=0.0)
    acc_sq = np.zeros(n, dtype=np.float64)
    acc_cnt = np.zeros(n, dtype=np.float64)
    for d in imu_data.values():
        if d["connected"] and d["has_acc"]:
            ok = d["a_ok_clean"]
            acc_sq += np.where(ok, d["a_mag_clean"] ** 2, 0.0)
            acc_cnt += ok.astype(np.float64)
    has_any_acc = acc_cnt > 0.5
    body_acc_rms = np.where(has_any_acc, np.sqrt(acc_sq / np.maximum(acc_cnt, 1.0)), 0.0)
    body_acc_sm, _ = _masked_box_mean_clean(body_acc_rms, has_any_acc, 0.30, grid_hz, fill_value=0.0)

    body_om_rad = np.radians(body_om_sm)
    body_still_clean_w = np.where(
        b_ok,
        np.exp(-0.5 * (body_om_rad / 0.16) ** 2) * np.exp(-0.5 * (body_acc_sm / 0.45) ** 2),
        0.0,
    )
    quiet_stand_clean_w = np.where(
        hmd["obs"],
        body_still_clean_w
        * _sigmoid((0.09 - hmd["drop_frac"]) / 0.015)
        * _sigmoid((20.0 - hmd["head_tilt_deg"]) / 3.5)
        * _sigmoid((10.0 - hmd["hmd_yaw_rate_clean_dps"]) / 1.8)
        * non_seated_clean_w,
        0.0,
    )

    # --- 5) Clean walk_motion_w (zero HMD-only 0.35 floor, zero EM) ---
    v_xz_gate = _sigmoid((hmd["v_xz_clean_mps"] - 0.16) / 0.08)
    alt_raw = np.abs(fa_L["fc"] - fa_R["fc"])
    alt_sm, _ = _masked_box_mean_clean(alt_raw, np.ones(n, dtype=bool), 0.45, grid_hz, fill_value=0.0)
    shin_om_max = np.maximum(fa_L["omega_rps"], fa_R["omega_rps"])
    shin_om_sm, _ = _masked_box_mean_clean(shin_om_max, np.ones(n, dtype=bool), 0.30, grid_hz, fill_value=0.0)
    shin_rate_gate = _sigmoid((shin_om_sm - 0.90) / 0.35)
    upright_walk = _sigmoid((0.18 - hmd["drop_frac"]) / 0.05) * non_seated_clean_w
    walk_alt = np.clip(alt_sm * 1.6, 0.0, 1.0) * shin_rate_gate
    walk_motion_valid = hmd["obs"] & (loc_L["valid"] | loc_R["valid"])
    walk_motion_w = np.where(
        walk_motion_valid,
        np.clip(upright_walk * np.maximum(v_xz_gate, 0.85 * walk_alt) * shin_rate_gate, 0.0, 1.0),
        0.0,
    )

    # --- 6) Clean bend_exc_clean_w ---
    torso_tilt_max = np.maximum(ch_tilt_clean, hp_tilt_clean)
    drop_exc = _sigmoid((hmd["drop_frac"] - 0.10) / 0.025)
    tilt_exc = _sigmoid((torso_tilt_max - 24.0) / 5.0)
    bend_exc_clean_w = np.where(hmd["obs"], np.clip(np.maximum(drop_exc, tilt_exc) * non_seated_clean_w, 0.0, 1.0), 0.0)

    # --- 7) Clean body-axial + world-Y chest spin guard ---
    guard_src = ch if ch["connected"] else hp
    if guard_src["connected"]:
        g_ok = guard_src["om_ok_clean"]
        axis_w = np.einsum("tij,j->ti", guard_src["R"], guard_src["u_stand"])
        axial_spin = np.maximum(
            np.abs(np.sum(guard_src["om_w_clean"] * axis_w, axis=1)),
            np.abs(guard_src["om_w_clean"][:, 1]),
        )
        ax_rms, _ = _masked_box_rms_clean(axial_spin, g_ok, 1.00, grid_hz, fill_value=0.0)
        om_rms, _ = _masked_box_rms_clean(guard_src["om_mag_clean"], g_ok, 1.00, grid_hz, fill_value=0.0)
        g_tilt_sm, _ = _masked_box_mean_clean(guard_src["tilt_deg"], guard_src["ck"], 1.00, grid_hz, fill_value=0.0)
    else:
        ax_rms = np.zeros(n, dtype=np.float64)
        om_rms = np.zeros(n, dtype=np.float64)
        g_tilt_sm = np.zeros(n, dtype=np.float64)

    env_n = _win_n(1.20, grid_hz)
    ax_env = maximum_filter1d(ax_rms, size=env_n, mode="nearest") if n > 1 else ax_rms
    axial_yaw_dps = np.degrees(ax_env)
    axial_frac_raw = ax_rms / (om_rms + 0.05)
    axial_frac = maximum_filter1d(axial_frac_raw, size=env_n, mode="nearest") if n > 1 else axial_frac_raw

    deep_bend_w = _sigmoid((g_tilt_sm - 30.0) / 8.0)
    turn_risk = _sigmoid((axial_yaw_dps - 10.0) / 3.5) * _sigmoid((axial_frac - 0.14) / 0.05)
    chest_sag_guard_clean_w = np.clip(1.0 - deep_bend_w * turn_risk, 0.0, 1.0)

    return {
        # Gemini monotonic Gaussian shank-pendulum curves
        "foot_contact_L_w": fa_L["fc"],
        "foot_contact_R_w": fa_R["fc"],
        "ankle_still_L_w": fa_L["as"],
        "ankle_still_R_w": fa_R["as"],
        "support_with_motion_L_w": fa_L["swm"],
        "support_with_motion_R_w": fa_R["swm"],
        # ChatGPT RC1 local velocity-canceling support curves
        "stance_posture_w": stance_posture_w,
        "walk_motion_w": walk_motion_w,
        "walk_motion_valid": walk_motion_valid,
        "pivot_valid_L": loc_L["valid"],
        "pivot_valid_R": loc_R["valid"],
        "support_L_w": loc_L["support"],
        "support_R_w": loc_R["support"],
        "pivot_fixed_L_w": loc_L["pivot"],
        "pivot_fixed_R_w": loc_R["pivot"],
        "rolling_L_w": loc_L["roll"],
        "rolling_R_w": loc_R["roll"],
        "shank_still_L_w": loc_L["quiet"],
        "shank_still_R_w": loc_R["quiet"],
        "swing_L_w": loc_L["swing"],
        "swing_R_w": loc_R["swing"],
        # Isolated clean diagnostic posture & regime curves
        "non_seated_clean_w": non_seated_clean_w,
        "non_seated_clean_L_w": ns_clean_L,
        "non_seated_clean_R_w": ns_clean_R,
        "body_still_clean_w": np.clip(body_still_clean_w, 0.0, 1.0),
        "quiet_stand_clean_w": np.clip(quiet_stand_clean_w, 0.0, 1.0),
        "bend_exc_clean_w": np.clip(bend_exc_clean_w, 0.0, 1.0),
        "chest_sag_guard_clean_w": chest_sag_guard_clean_w,
        "diagnostics_clean": {
            "shoe_fc_L": fa_L["shoe_fc"],
            "shoe_fc_R": fa_R["shoe_fc"],
            "shoe_still_L": fa_L["shoe_as"],
            "shoe_still_R": fa_R["shoe_as"],
            "chest_axial_yaw_dps": axial_yaw_dps,
            "chest_axial_yaw_frac": axial_frac,
            "chest_tilt_clean_deg": ch_tilt_clean,
            "hip_tilt_clean_deg": hp_tilt_clean,
            "thigh_L_cos_clean": th_L_cos_clean,
            "thigh_R_cos_clean": th_R_cos_clean,
            "lying_only_clip": bool(lying_only_clip),
            "posture_gap_max_s": _MAX_POSTURE_GAP_S,
            "u_stand_clean": {s: d["u_stand"] for s, d in imu_data.items() if d["connected"]},
            "foot_contact_L_w": fa_L["fc"],
            "foot_contact_R_w": fa_R["fc"],
            "ankle_still_L_w": fa_L["as"],
            "ankle_still_R_w": fa_R["as"],
            "support_with_motion_L_w": fa_L["swm"],
            "support_with_motion_R_w": fa_R["swm"],
            "support_L_w": loc_L["support"],
            "support_R_w": loc_R["support"],
            "pivot_fixed_L_w": loc_L["pivot"],
            "pivot_fixed_R_w": loc_R["pivot"],
            "rolling_L_w": loc_L["roll"],
            "rolling_R_w": loc_R["roll"],
            "shank_still_L_w": loc_L["quiet"],
            "shank_still_R_w": loc_R["quiet"],
        },
    }


# ---------------------------------------------------------------------------
# Public entry points (direct run_autoid=False; pipeline/CLI retains True)
# ---------------------------------------------------------------------------
def run_blind_autoid_window(
    r1_r4: dict[str, Any],
    *,
    t_win_s: tuple[float, float] | None = None,
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    """Run optional blind Auto-ID on a restricted time window."""
    from autoid_optional import run_blind_autoid_window as _impl
    return _impl(r1_r4, t_win_s=t_win_s, shuffle_seed=shuffle_seed)


def run_r5_regimes_and_autoid(
    r1_r4: dict[str, Any],
    *,
    run_autoid: bool = False,
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    """Execute finalized Stage R5 on R1..R4 without mutating any R1..R4 arrays.

    Direct calls default run_autoid=False. Pipeline/CLI callers
    (pipeline_r1_r7.py, pipeline_r1_r12.py, run_calibration.py) retain their
    historical advisory default True.
    """
    t = r1_r4["t_grid_s"]

    # 1. HMD kinematics (exact legacy + clean extras)
    hmd = _compute_hmd_kinematics(r1_r4)

    # 2. Single-pass world omega_w per connected IMU (legacy & clean masks)
    (
        imu_cache,
        imu_om_rms_leg,
        imu_om_ok_leg,
        imu_om_rms_cln,
        imu_om_ok_cln,
        imu_coverage_cln,
    ) = _compute_imu_kinematics_single_pass(r1_r4)

    # 3. Exact legacy StandAnchor (zero-drift R6..R12) & clean sustained-upright anchor
    stand_anchor = _select_stand_anchor_legacy(r1_r4, hmd, imu_om_rms_leg, imu_om_ok_leg)
    stand_anchor_clean = _select_stand_anchor_clean(
        r1_r4, hmd, imu_cache, imu_om_rms_cln, imu_om_ok_cln, imu_coverage_cln
    )

    # 4. Legacy regimes (zero-drift) & isolated clean movement recognition regimes
    legacy = _compute_legacy_regimes(r1_r4, hmd, stand_anchor, imu_cache)
    clean = _compute_clean_regimes(r1_r4, hmd, stand_anchor_clean, imu_cache, imu_om_rms_cln, imu_om_ok_cln)

    # 5. Optional decoupled blind Auto-ID (advisory only)
    auto_id = None
    if run_autoid:
        from autoid_optional import run_blind_autoid
        auto_id = run_blind_autoid(r1_r4, shuffle_seed=shuffle_seed, anchor_i0=stand_anchor["i0"])

    diagnostics = dict(legacy["diagnostics"])
    diagnostics.update(clean["diagnostics_clean"])

    regime_keys_clean = (
        "foot_contact_L_w",
        "foot_contact_R_w",
        "ankle_still_L_w",
        "ankle_still_R_w",
        "support_with_motion_L_w",
        "support_with_motion_R_w",
        "stance_posture_w",
        "support_L_w",
        "support_R_w",
        "pivot_fixed_L_w",
        "pivot_fixed_R_w",
        "rolling_L_w",
        "rolling_R_w",
        "shank_still_L_w",
        "shank_still_R_w",
        "swing_L_w",
        "swing_R_w",
        "walk_motion_w",
        "non_seated_clean_w",
        "non_seated_clean_L_w",
        "non_seated_clean_R_w",
        "body_still_clean_w",
        "quiet_stand_clean_w",
        "bend_exc_clean_w",
        "chest_sag_guard_clean_w",
    )
    regimes_bundle = {
        "planted_L_w": legacy["planted_L_w"],
        "planted_R_w": legacy["planted_R_w"],
        "walk_swing_w": legacy["walk_swing_w"],
        "quiet_stand_w": legacy["quiet_stand_w"],
        "body_still_w": legacy["body_still_w"],
        "bend_exc_w": legacy["bend_exc_w"],
        "chest_sag_guard_w": legacy["chest_sag_guard_w"],
        "non_seated_w": legacy["non_seated_w"],
        "non_seated_L_w": legacy["non_seated_L_w"],
        "non_seated_R_w": legacy["non_seated_R_w"],
        **{k: clean[k] for k in regime_keys_clean},
    }

    return {
        "recording_id": r1_r4["meta"]["recording_id"],
        "grid_hz": float(r1_r4["meta"]["grid_hz"]),
        "t_grid_s": t,
        "stand_anchor": stand_anchor,
        "stand_anchor_clean": stand_anchor_clean,
        "regimes": regimes_bundle,
        **regimes_bundle,
        "walk_motion_valid": clean["walk_motion_valid"],
        "pivot_valid_L": clean["pivot_valid_L"],
        "pivot_valid_R": clean["pivot_valid_R"],
        "planted_L_mode": legacy["planted_L_mode"],
        "planted_R_mode": legacy["planted_R_mode"],
        "planted_L_em": legacy["planted_L_em"],
        "planted_R_em": legacy["planted_R_em"],
        "diagnostics": diagnostics,
        "auto_id": auto_id,
    }
