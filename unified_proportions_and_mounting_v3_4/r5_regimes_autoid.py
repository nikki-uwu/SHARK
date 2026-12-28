"""Merged Final Stage R5: Clean Biomechanical Regimes + RC1 Local Support + Legacy Calibration Weights.

Consumes the R1..R4 100 Hz contract without modifying any R1..R4 arrays.
Standard ASCII, pure NumPy/SciPy, single-file drop-in (no extra module deps).

Key architectural properties:
- Single-pass world angular velocity omega_w over contiguous chunk_ok runs.
- Strict separation between calibration weights and physical movement recognition:
    * planted_L/R_w: legacy conservative v3.5 SHOE GLRT calibration weight
      (sigma_a = 0.45 m/s^2, sigma_w = 0.22 -> 0.55 rad/s Fix B in-place bend,
      1D 2-component EM posterior with physical sigmoid fallback) so R6..R12
      calibration solves retain zero regressions.
    * walk_swing_w: legacy v3.5 calibration walk weight preserved for R6/R8.
    * walk_motion_w / walk_motion_valid: clean zero-floor walk recognition
      requiring actual lower-leg rotation (no 0.35 HMD-only floor).
    * Gemini monotonic Gaussian shank-pendulum curves (no EM, no bend hack):
        - foot_contact_L/R_w (sigma_a = 0.85 m/s^2, sigma_w = 0.90 rad/s)
        - ankle_still_L/R_w  (sigma_a = 0.35 m/s^2, sigma_w = 0.30 rad/s)
        - support_with_motion_L/R_w = clip(foot_contact - ankle_still, 0, 1)
    * ChatGPT RC1 local velocity-canceling support curves (integrated in-file):
        - stance_posture_w (bilateral chair guard: requires both thighs tilted)
        - pivot_valid_L/R, support_L/R_w, pivot_fixed_L/R_w, rolling_L/R_w,
          shank_still_L/R_w, swing_L/R_w
- Posture-grounded non_seated_w with sleep-gap linear interpolation of cos_tilt,
  cascaded standing-anchored u_stand, and chair/couch/recline/kneeling/lying gates.
- Body-axial + world-Y chest spin guard chest_sag_guard_w (guards both axial
  twist and 90-deg horizontal sweeps while pure sagittal pitch stays near 1).
- Floor-shift-invariant, glance-safe StandAnchor with true 0.35 s IMU coverage.
- Optional decoupled Auto-ID (run_autoid defaults to False).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.special import expit

from r1_loader import IMU_SENSORS, compute_omega_from_R
from r2_precond import contiguous_runs

_EPS = 1e-9
_MIN_HEIGHT_SCALE_M = 0.80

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


# ---------------------------------------------------------------------------
# Vectorized math & masked-window helpers
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _win_n(win_s: float, grid_hz: float) -> int:
    return max(1, int(round(float(win_s) * float(grid_hz))))


def _masked_box_mean(
    x: np.ndarray,
    mask: np.ndarray,
    win_s: float,
    grid_hz: float,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized moving average over valid samples in a box window of win_s seconds."""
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


def _masked_box_rms(
    x: np.ndarray,
    mask: np.ndarray,
    win_s: float,
    grid_hz: float,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Root-mean-square over valid samples in a box window of win_s seconds."""
    sq_m, has = _masked_box_mean(x * x, mask, win_s, grid_hz, fill_value=fill_value * fill_value)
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


def _compute_omega_world_rad_s(
    R_so3: np.ndarray,
    chunk_ok: np.ndarray,
    deriv_ok: np.ndarray,
    t_grid_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame 3D omega (rad/s) once per contiguous chunk_ok run."""
    n = len(t_grid_s)
    omega_w = np.zeros((n, 3), dtype=np.float64)
    ck = np.asarray(chunk_ok, dtype=bool)
    for s, e in contiguous_runs(ck):
        if (e - s) < 3:
            continue
        R_sub = R_so3[s:e]
        om_b = compute_omega_from_R(R_sub, t_grid_s[s:e], assume_valid=True)
        omega_w[s:e] = np.einsum("tij,tj->ti", R_sub, om_b)
    ok = ck & np.asarray(deriv_ok, dtype=bool) & np.all(np.isfinite(omega_w), axis=1)
    omega_w = np.where(ok[:, None], omega_w, 0.0)
    return omega_w, ok


def _interp_across_gaps(t: np.ndarray, values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate a 1D posture signal across unobserved/sleep gaps."""
    m = np.asarray(valid_mask, dtype=bool) & np.isfinite(values)
    cnt = int(np.sum(m))
    if cnt == 0:
        return np.zeros_like(values, dtype=np.float64)
    if cnt == len(values):
        return values.astype(np.float64, copy=False)
    return np.interp(t, t[m], values[m])


def _is_imu_connected(band_entry: dict[str, Any], min_samples: int = 30) -> bool:
    return int(np.sum(band_entry["observed_mask"])) >= min_samples


def _has_imu_acc(r1_r4: dict[str, Any], sensor: str) -> bool:
    st = r1_r4.get("input_stats", {}).get(sensor, {})
    return bool(st.get("has_acceleration", 1))


def _estimate_stand_local_up(
    R_so3: np.ndarray,
    obs_mask: np.ndarray,
    hint_masks: list[np.ndarray],
) -> np.ndarray:
    """Estimate sensor-local unit vector pointing to world +Y when standing upright.

    Cascades standing-anchored masks so seated/reclined tails never tilt the reference.
    """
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
    """Legacy v3.5 continuous [0, 1] quiet-stance posterior for calibration weights.

    Fits a 2-component 1D Gaussian mixture in log(T + 1e-3) via EM with a
    separation floor (d' >= 2.0 and both component weights >= 0.03), falling
    back cleanly to a smooth physical sigmoid when unimodal.
    """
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

    # Exact legacy v3.5 floor/cap blend for conservative calibration weights
    phys_floor = _sigmoid((math.log(3.0) - log_t) / 0.80)
    phys_cap = _sigmoid((math.log(16.0) - log_t) / 0.65)
    blended = np.maximum(gmm_p, phys_floor) * phys_cap
    info["mode"] = "em_2comp_blended"
    return np.clip(blended, 0.0, 1.0), info


# ---------------------------------------------------------------------------
# Section 1: Scale-free HMD kinematics & single-pass IMU angular velocities
# ---------------------------------------------------------------------------
def _compute_hmd_kinematics(r1_r4: dict[str, Any]) -> dict[str, Any]:
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    dt = 1.0 / grid_hz
    head = r1_r4["copies"]["geom"]["HEAD"]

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
    height_scale_m = max(y_high_m, _MIN_HEIGHT_SCALE_M)

    head_y = np.where(fin_pos, pos[:, 1], np.nan)
    drop_frac = np.where(fin_pos, (y_high_m - pos[:, 1]) / height_scale_m, 0.0)

    p_sm = np.empty_like(pos)
    for c in range(3):
        p_sm[:, c], _ = _masked_box_mean(pos[:, c], ck & fin_pos, 0.15, grid_hz, fill_value=0.0)
    vel = _compute_d1_uniform_chunked(p_sm, ck & fin_pos, dt)
    v_xz_mps, _ = _masked_box_mean(np.hypot(vel[:, 0], vel[:, 2]), ck & dok & fin_pos, 0.25, grid_hz, fill_value=0.0)
    v_y_mps, _ = _masked_box_mean(vel[:, 1], ck & dok & fin_pos, 0.25, grid_hz, fill_value=0.0)

    omega_w, om_ok = _compute_omega_world_rad_s(R, ck, dok, t)
    om_mag_dps = np.degrees(np.linalg.norm(omega_w, axis=1))
    om_yaw_dps = np.degrees(np.abs(omega_w[:, 1]))
    hmd_omega_dps, _ = _masked_box_mean(om_mag_dps, om_ok, 0.25, grid_hz, fill_value=0.0)
    hmd_yaw_rate_dps, _ = _masked_box_mean(om_yaw_dps, om_ok, 0.25, grid_hz, fill_value=0.0)

    # OpenVR forward = -Z
    fwd = -R[:, :, 2]
    fwd_xz_norm = np.hypot(fwd[:, 0], fwd[:, 2])
    hmd_yaw_rad = np.where(fwd_xz_norm > 1e-4, np.arctan2(-fwd[:, 0], -fwd[:, 2]), 0.0)
    fwd_y_med = float(np.median(fwd[fin_pos, 1])) if np.any(fin_pos) else 0.0

    # Hand-to-head vertical distances (raw fraction and floor-shift-invariant min ratio)
    d_list: list[np.ndarray] = []
    ok_list: list[np.ndarray] = []
    for ctrl in ("L_CTRL", "R_CTRL"):
        ce = r1_r4["copies"]["geom"][ctrl]
        c_obs = np.asarray(ce["observed_mask"], dtype=bool)
        c_pos = np.asarray(ce["pos_xyz_m"], dtype=np.float64)
        c_ok = fin_pos & c_obs & np.all(np.isfinite(c_pos), axis=1)
        d_m = np.where(c_ok, pos[:, 1] - c_pos[:, 1], np.nan)
        d_list.append(d_m)
        ok_list.append(c_ok)

    ok_l, ok_r = ok_list[0], ok_list[1]
    ok_any = ok_l | ok_r
    ok_both = ok_l & ok_r
    d_sum = np.where(ok_l, d_list[0], 0.0) + np.where(ok_r, d_list[1], 0.0)
    d_cnt = ok_l.astype(np.float64) + ok_r.astype(np.float64)
    hand_drop_frac = np.where(ok_any, (d_sum / np.maximum(d_cnt, 1.0)) / height_scale_m, np.nan)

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

    return {
        "obs": fin_pos,
        "head_y_m": head_y,
        "y_high_m": y_high_m,
        "height_scale_m": height_scale_m,
        "drop_frac": drop_frac,
        "head_tilt_deg": head_tilt_deg,
        "fwd_y": fwd[:, 1],
        "fwd_y_med": fwd_y_med,
        "v_xz_mps": v_xz_mps,
        "v_y_mps": v_y_mps,
        "hmd_omega_dps": hmd_omega_dps,
        "hmd_yaw_rate_dps": hmd_yaw_rate_dps,
        "hmd_yaw_rad": hmd_yaw_rad,
        "hand_drop_frac": hand_drop_frac,
        "hand_min_ratio": hand_min_ratio,
        "p95_d_hand_m": p95_d_hand,
        "head_omega_w": omega_w,
        "head_omega_ok": om_ok,
    }


def _compute_imu_kinematics_single_pass(
    r1_r4: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Compute world omega_w once per connected IMU on contiguous chunk_ok runs."""
    t = r1_r4["t_grid_s"]
    n = len(t)
    strap = r1_r4["copies"]["strap_4_2hz"]

    imu_cache: dict[str, dict[str, Any]] = {}
    om_sq = np.zeros(n, dtype=np.float64)
    om_cnt = np.zeros(n, dtype=np.float64)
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
        om_w, om_ok = _compute_omega_world_rad_s(R, ck, dok, t)
        om_sq_s = np.sum(om_w * om_w, axis=1)
        om_mag = np.sqrt(np.maximum(om_sq_s, 0.0))
        a_fin = np.all(np.isfinite(a), axis=1) if has_acc else np.zeros(n, dtype=bool)
        a_mag = np.where(a_fin, np.linalg.norm(np.where(a_fin[:, None], a, 0.0), axis=1), 0.0)

        om_sq += np.where(om_ok, om_sq_s, 0.0)
        om_cnt += om_ok.astype(np.float64)

        imu_cache[s] = {
            "connected": True,
            "has_acc": has_acc,
            "obs": obs,
            "ck": ck,
            "dok": dok,
            "om_ok": om_ok,
            "a_ok": obs & ck & a_fin if has_acc else np.zeros(n, dtype=bool),
            "R": R,
            "om_w": om_w,
            "om_mag": om_mag,
            "a_mag": a_mag,
        }

    imu_om_ok = om_cnt > 0.5
    imu_om_rms_dps = np.where(imu_om_ok, np.degrees(np.sqrt(om_sq / np.maximum(om_cnt, 1.0))), 0.0)
    imu_coverage = om_cnt / max(float(n_conn), 1.0)
    return imu_cache, imu_om_rms_dps, imu_om_ok, imu_coverage


# ---------------------------------------------------------------------------
# Section 2: Glance-safe, floor-shift-invariant StandAnchor
# ---------------------------------------------------------------------------
def _select_stand_anchor(
    r1_r4: dict[str, Any],
    hmd: dict[str, Any],
    imu_om_rms_dps: np.ndarray,
    imu_om_ok: np.ndarray,
    imu_coverage: np.ndarray,
) -> dict[str, Any]:
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    n = len(t)

    head_ok = hmd["obs"] & hmd["head_omega_ok"]
    both_ok = head_ok & imu_om_ok

    body_om_035, b_has = _masked_box_mean(imu_om_rms_dps, imu_om_ok, 0.35, grid_hz, fill_value=0.0)
    body_om_100, _ = _masked_box_mean(imu_om_rms_dps, imu_om_ok, 1.00, grid_hz, fill_value=0.0)
    hmd_om_035, h_has = _masked_box_mean(hmd["hmd_omega_dps"], head_ok, 0.35, grid_hz, fill_value=0.0)
    yaw_r_035, _ = _masked_box_mean(hmd["hmd_yaw_rate_dps"], head_ok, 0.35, grid_hz, fill_value=0.0)
    yaw_r_100, _ = _masked_box_mean(hmd["hmd_yaw_rate_dps"], head_ok, 1.00, grid_hz, fill_value=0.0)
    yaw_r_250, _ = _masked_box_mean(hmd["hmd_yaw_rate_dps"], head_ok, 2.50, grid_hz, fill_value=0.0)
    vy_035, _ = _masked_box_mean(np.abs(hmd["v_y_mps"]), head_ok, 0.35, grid_hz, fill_value=0.0)
    vxz_035, _ = _masked_box_mean(hmd["v_xz_mps"], head_ok, 0.35, grid_hz, fill_value=0.0)
    drop_035, _ = _masked_box_mean(hmd["drop_frac"], head_ok, 0.35, grid_hz, fill_value=0.0)
    tilt_035, _ = _masked_box_mean(hmd["head_tilt_deg"], head_ok, 0.35, grid_hz, fill_value=0.0)
    # Use all-ones mask so total-IMU dropouts report true 0.35 s coverage
    cov_035, _ = _masked_box_mean(imu_coverage, np.ones(n, dtype=bool), 0.35, grid_hz, fill_value=0.0)

    # Floor-shift-invariant min-hand ratio: ~1.0 relaxed at sides, low during arm curls/UI raise
    hmr = hmd["hand_min_ratio"]
    hmr_ok = head_ok & np.isfinite(hmr)
    hmr_035, hmr_has = _masked_box_mean(np.where(hmr_ok, hmr, 0.0), hmr_ok, 0.35, grid_hz, fill_value=1.0)
    hand_deficit = np.maximum(0.0, 0.80 - hmr_035)
    hand_pen = np.where(hmr_has, (hand_deficit / 0.18) ** 2, 0.0)

    hdf = hmd["hand_drop_frac"]
    hdf_ok = head_ok & np.isfinite(hdf)
    hdf_035, hdf_has = _masked_box_mean(np.where(hdf_ok, hdf, 0.0), hdf_ok, 0.35, grid_hz, fill_value=0.33)

    drop_pen = (
        (np.maximum(0.0, drop_035 - 0.045) / 0.05) ** 2
        + 0.5 * (np.maximum(0.0, -drop_035 - 0.04) / 0.06) ** 2
    )
    tilt_pen = (np.maximum(0.0, tilt_035 - 12.0) / 10.0) ** 2
    body_pen = (body_om_035 / 4.5) ** 2 + 0.35 * (body_om_100 / 6.0) ** 2
    head_pen = (hmd_om_035 / 8.0) ** 2

    # 3.5 s yaw-whip neighborhood window (skips 040823 UI glance without hitting 223204 arm curls)
    yr_for_win = np.where(head_ok, hmd["hmd_yaw_rate_dps"], 0.0)
    win_35s = _win_n(3.5, grid_hz)
    yaw_r_max_35s = maximum_filter1d(yr_for_win, size=win_35s, mode="nearest") if n > 1 else yr_for_win
    yaw_pen = (
        (yaw_r_035 / 4.5) ** 2
        + 1.5 * (yaw_r_100 / 6.0) ** 2
        + 0.8 * (yaw_r_250 / 6.0) ** 2
        + 6.0 * _sigmoid((yaw_r_035 - 8.0) / 2.0)
        + 4.5 * _sigmoid((yaw_r_max_35s - 22.0) / 5.0)
    )
    vel_pen = (vy_035 / 0.08) ** 2 + (vxz_035 / 0.12) ** 2
    cov_pen = 2.0 * (1.0 - np.clip(cov_035, 0.0, 1.0)) ** 2

    cost = drop_pen + tilt_pen + body_pen + head_pen + yaw_pen + vel_pen + 1.2 * hand_pen + cov_pen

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
        "drop_frac": float(drop_035[i0]),
        "head_tilt_deg": float(tilt_035[i0]),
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
    """Bilateral chair guard for stance recognition (protects single-leg lifts).

    Requires lowered head, upright chest, and BOTH thighs tilted toward
    horizontal so a single raised knee does not falsely trigger seated mode.
    """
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
    chair = expit((_smooth(drop_frac, 0.40) - 0.14) / 0.03) * tilted * expit((34.0 - _smooth(chest_tilt_deg, 0.40)) / 5.0)
    return np.where(valid, np.minimum(prior_non_seated, 1.0 - 0.95 * chair), prior_non_seated)


def _compute_local_support_side(
    r1_r4: dict[str, Any],
    stance_posture_w: np.ndarray,
    side: str,
) -> dict[str, np.ndarray]:
    """Per-leg local velocity-canceling support evidence before any body geometry.

    Integrates linear acceleration only within contiguous valid runs and cancels
    the unknown initial velocity against a low-motion-weighted +/-0.5 s reference.
    """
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
# Section 4: Posture-grounded regimes, Gemini curves, RC1 curves & legacy weights
# ---------------------------------------------------------------------------
def _compute_motion_regimes(
    r1_r4: dict[str, Any],
    hmd: dict[str, Any],
    anchor: dict[str, Any],
    imu_cache: dict[str, dict[str, Any]],
    imu_om_rms_dps: np.ndarray,
    imu_om_ok: np.ndarray,
) -> dict[str, Any]:
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    n = len(t)

    # Cascaded standing-anchored hints (prevents seated tails from tilting u_stand)
    anchor_win = np.abs(t - anchor["t0_s"]) <= 1.0
    bom = anchor["body_omega_035_dps"]
    hint_anchor_strict = hmd["obs"] & anchor_win & (hmd["drop_frac"] <= 0.06) & (hmd["head_tilt_deg"] <= 20.0) & (bom <= 15.0)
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
        u_stand = _estimate_stand_local_up(c["R"], c["obs"], hint_masks)
        cos_raw = _cos_tilt_from_stand(c["R"], u_stand)
        cos_interp = _interp_across_gaps(t, cos_raw, c["obs"])
        tilt_deg = np.degrees(np.arccos(np.clip(cos_interp, -1.0, 1.0)))
        d = dict(c)
        d.update({
            "u_stand": u_stand,
            "cos_tilt": cos_raw,
            "cos_interp": cos_interp,
            "tilt_deg": tilt_deg,
        })
        imu_data[s] = d

    # --- 1) Posture-grounded non_seated_w (chair, couch, recline, kneel, lying-only) ---
    drop_interp = _interp_across_gaps(t, hmd["drop_frac"], hmd["obs"])
    drop_sm, _ = _masked_box_mean(drop_interp, np.ones(n, dtype=bool), 0.40, grid_hz, fill_value=0.0)
    drop_long, _ = _masked_box_mean(drop_interp, np.ones(n, dtype=bool), 1.50, grid_hz, fill_value=0.0)

    y_high_m = float(hmd["y_high_m"])
    lying_only_clip = (y_high_m < 0.85) or (y_high_m < 0.98 and float(hmd["fwd_y_med"]) > 0.45)

    ch = imu_data["CHEST"]
    hp = imu_data["HIP"]
    ch_tilt_sm = (
        _masked_box_mean(ch["tilt_deg"], np.ones(n, dtype=bool), 0.40, grid_hz, fill_value=0.0)[0]
        if ch["connected"] else np.zeros(n, dtype=np.float64)
    )
    hp_cos_sm = (
        _masked_box_mean(hp["cos_interp"], np.ones(n, dtype=bool), 0.30, grid_hz, fill_value=1.0)[0]
        if hp["connected"] else np.ones(n, dtype=np.float64)
    )
    hp_gate = _sigmoid((hp_cos_sm - 0.22) / 0.10) if hp["connected"] else np.ones(n, dtype=np.float64)

    def _shin_cos_sm(sh_name: str) -> np.ndarray:
        sh = imu_data[sh_name]
        if not sh["connected"]:
            return np.ones(n, dtype=np.float64)
        return _masked_box_mean(sh["cos_interp"], np.ones(n, dtype=bool), 0.25, grid_hz, fill_value=1.0)[0]

    sh_L_cos_sm = _shin_cos_sm("L_SH")
    sh_R_cos_sm = _shin_cos_sm("R_SH")

    def _smooth_non_seated_leg(th_name: str, sh_cos_sm: np.ndarray, sh_conn: bool) -> tuple[np.ndarray, np.ndarray]:
        th = imu_data[th_name]
        if th["connected"]:
            th_cos_interp = th["cos_interp"]
            th_cos_sm, _ = _masked_box_mean(th_cos_interp, np.ones(n, dtype=bool), 0.30, grid_hz, fill_value=1.0)
            th_cos_long, _ = _masked_box_mean(th_cos_interp, np.ones(n, dtype=bool), 1.50, grid_hz, fill_value=1.0)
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

    ns_L, th_L_cos = _smooth_non_seated_leg("L_TH", sh_L_cos_sm, imu_data["L_SH"]["connected"])
    ns_R, th_R_cos = _smooth_non_seated_leg("R_TH", sh_R_cos_sm, imu_data["R_SH"]["connected"])
    non_seated_w = 0.5 * (ns_L + ns_R)

    # --- 2A) LEGACY conservative planted_L/R_w calibration weight (for R6/R8 parity) ---
    # Exact v3.5 SHOE GLRT (sigma_a=0.45, sigma_w=0.22 -> 0.55 Fix B) + 1D EM posterior.
    # Kept strictly separate from physical movement recognition curves below.
    leg_sigma_a = 0.45
    leg_sigma_w = 0.22
    v_xz_hmd = np.where(np.isfinite(hmd["v_xz_mps"]), np.abs(hmd["v_xz_mps"]), 0.0)
    drop_hmd = np.where(np.isfinite(hmd["drop_frac"]), hmd["drop_frac"], 0.0)
    in_place_bend_base = _sigmoid((0.18 - v_xz_hmd) / 0.05) * _sigmoid((drop_hmd - 0.10) / 0.04)

    def _compute_legacy_planted(sh_name: str, ns_gate: np.ndarray) -> dict[str, Any]:
        sh = imu_data[sh_name]
        if not sh["connected"]:
            z = np.zeros(n, dtype=np.float64)
            return {
                "w": z,
                "shoe": z,
                "mode": "disconnected",
                "em_info": {},
                "cos_out": np.ones(n, dtype=np.float64),
                "acc_mps2": z,
                "omega_rps": z,
            }
        has_acc = sh["has_acc"]
        ok_m = sh["obs"] & sh["dok"]
        in_place_bend = in_place_bend_base * ns_gate
        sigma_w_eff = leg_sigma_w + (0.55 - leg_sigma_w) * in_place_bend
        if has_acc:
            energy = (sh["a_mag"] / leg_sigma_a) ** 2 + (sh["om_mag"] / sigma_w_eff) ** 2
            mode = "shoe_glrt"
            fb_t0 = 2.6
        else:
            energy = (sh["om_mag"] / sigma_w_eff) ** 2
            mode = "ared_gyro_fallback"
            fb_t0 = 3.2
        shoe_stat, shoe_has = _masked_box_mean(energy, ok_m, 0.20, grid_hz, fill_value=99.0)
        fit_mask = shoe_has & ok_m & (sh["cos_tilt"] > 0.50) & (ns_gate > 0.30)
        if int(np.sum(fit_mask)) < 100:
            fit_mask = shoe_has & ok_m
        p_still, em_info = _fit_shoe_posterior_1d(shoe_stat, fit_mask, fallback_t0=fb_t0, fallback_scale=1.15)
        sh_cos_sm, _ = _masked_box_mean(sh["cos_tilt"], sh["obs"], 0.20, grid_hz, fill_value=1.0)
        upright_sh = _sigmoid((sh_cos_sm - 0.55) / 0.08)
        w_plant = np.where(shoe_has, p_still * upright_sh * ns_gate, 0.0)
        return {
            "w": np.clip(w_plant, 0.0, 1.0),
            "shoe": np.where(shoe_has, shoe_stat, np.nan),
            "mode": mode,
            "em_info": em_info,
            "cos_out": np.where(sh["obs"], sh["cos_tilt"], np.nan),
            "acc_mps2": sh["a_mag"],
            "omega_rps": sh["om_mag"],
        }

    pl_L = _compute_legacy_planted("L_SH", ns_L)
    pl_R = _compute_legacy_planted("R_SH", ns_R)
    planted_L_w = pl_L["w"]
    planted_R_w = pl_R["w"]

    # --- 2B) Gemini monotonic Gaussian foot_contact vs ankle_still (zero EM) ---
    # Per-side ns_L/R protects standing single-leg lift (standing side stays ~1.0).
    def _compute_foot_and_ankle(sh_name: str, sh_cos_sm: np.ndarray, ns_side: np.ndarray) -> dict[str, Any]:
        sh = imu_data[sh_name]
        if not sh["connected"]:
            z = np.zeros(n, dtype=np.float64)
            nan_a = np.full(n, np.nan, dtype=np.float64)
            return {"fc": z, "as": z, "swm": z, "shoe_fc": nan_a, "shoe_as": nan_a}
        has_acc = sh["has_acc"]
        ok_m = sh["om_ok"] & (sh["a_ok"] if has_acc else True)
        if has_acc:
            e_fc = (sh["a_mag"] / _FC_SIGMA_A) ** 2 + (sh["om_mag"] / _FC_SIGMA_W) ** 2
            e_as = (sh["a_mag"] / _AS_SIGMA_A) ** 2 + (sh["om_mag"] / _AS_SIGMA_W) ** 2
        else:
            e_fc = (sh["om_mag"] / _FC_GYRO_ONLY_W) ** 2
            e_as = (sh["om_mag"] / _AS_GYRO_ONLY_W) ** 2

        fc_stat, fc_has = _masked_box_mean(e_fc, ok_m, 0.20, grid_hz, fill_value=0.0)
        as_stat, as_has = _masked_box_mean(e_as, ok_m, 0.20, grid_hz, fill_value=0.0)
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
        }

    fa_L = _compute_foot_and_ankle("L_SH", sh_L_cos_sm, ns_L)
    fa_R = _compute_foot_and_ankle("R_SH", sh_R_cos_sm, ns_R)
    foot_contact_L_w = fa_L["fc"]
    foot_contact_R_w = fa_R["fc"]
    ankle_still_L_w = fa_L["as"]
    ankle_still_R_w = fa_R["as"]
    support_with_motion_L_w = fa_L["swm"]
    support_with_motion_R_w = fa_R["swm"]

    # --- 2C) ChatGPT RC1 local velocity-canceling support curves ---
    ch_tilt_raw = np.where(ch["ck"], ch["tilt_deg"], 0.0) if ch["connected"] else np.zeros(n, dtype=np.float64)
    hp_tilt_raw = np.where(hp["ck"], hp["tilt_deg"], 0.0) if hp["connected"] else np.zeros(n, dtype=np.float64)
    stance_posture_w = _compute_stance_posture(
        r1_r4, non_seated_w, hmd["drop_frac"], ch_tilt_raw, th_L_cos, th_R_cos
    )
    loc_L = _compute_local_support_side(r1_r4, stance_posture_w, "L")
    loc_R = _compute_local_support_side(r1_r4, stance_posture_w, "R")

    # --- 3) Body stillness & quiet standing (single 0.30 s pass, full 0..1 range) ---
    body_om_sm, b_ok = _masked_box_mean(imu_om_rms_dps, imu_om_ok, 0.30, grid_hz, fill_value=0.0)
    acc_sq = np.zeros(n, dtype=np.float64)
    acc_cnt = np.zeros(n, dtype=np.float64)
    for d in imu_data.values():
        if d["connected"] and d["has_acc"]:
            ok = d["a_ok"]
            acc_sq += np.where(ok, d["a_mag"] ** 2, 0.0)
            acc_cnt += ok.astype(np.float64)
    has_any_acc = acc_cnt > 0.5
    body_acc_rms = np.where(has_any_acc, np.sqrt(acc_sq / np.maximum(acc_cnt, 1.0)), 0.0)
    body_acc_sm, _ = _masked_box_mean(body_acc_rms, has_any_acc, 0.30, grid_hz, fill_value=0.0)

    body_om_rad = np.radians(body_om_sm)
    body_still_w = np.where(
        b_ok,
        np.exp(-0.5 * (body_om_rad / 0.16) ** 2) * np.exp(-0.5 * (body_acc_sm / 0.45) ** 2),
        0.0,
    )
    quiet_stand_w = np.where(
        hmd["obs"],
        body_still_w
        * _sigmoid((0.09 - hmd["drop_frac"]) / 0.015)
        * _sigmoid((20.0 - hmd["head_tilt_deg"]) / 3.5)
        * _sigmoid((10.0 - hmd["hmd_yaw_rate_dps"]) / 1.8)
        * non_seated_w,
        0.0,
    )

    # --- 4) Walk / swing mobility ---
    # Keep legacy walk_swing_w for R6/R8 parity; publish walk_motion_w (zero HMD-only floor).
    v_xz_gate = _sigmoid((hmd["v_xz_mps"] - 0.16) / 0.08)
    alt_raw_leg = np.abs(planted_L_w - planted_R_w)
    alt_sm_leg, _ = _masked_box_mean(alt_raw_leg, np.ones(n, dtype=bool), 0.45, grid_hz, fill_value=0.0)
    shin_om_max = np.maximum(pl_L["omega_rps"], pl_R["omega_rps"])
    shin_om_sm_leg, _ = _masked_box_mean(shin_om_max, np.ones(n, dtype=bool), 0.30, grid_hz, fill_value=0.0)
    shin_rate_gate_leg = _sigmoid((shin_om_sm_leg - 0.90) / 0.35)
    upright_walk_leg = _sigmoid((0.18 - hmd["drop_frac"]) / 0.05) * non_seated_w
    walk_alt_leg = np.clip(alt_sm_leg * 1.6, 0.0, 1.0) * shin_rate_gate_leg
    walk_swing_w = upright_walk_leg * np.clip(
        np.maximum(v_xz_gate, 0.85 * walk_alt_leg) * (0.35 + 0.65 * shin_rate_gate_leg),
        0.0,
        1.0,
    )

    walk_motion_valid = hmd["obs"] & (loc_L["valid"] | loc_R["valid"])
    walk_motion_raw = upright_walk_leg * np.maximum(v_xz_gate, 0.85 * walk_alt_leg) * shin_rate_gate_leg
    walk_motion_w = np.where(walk_motion_valid, np.clip(walk_motion_raw, 0.0, 1.0), 0.0)

    # --- 5) Forward-bend / squat excitation (chunk_ok-masked, clean zero baseline) ---
    torso_tilt_max = np.maximum(ch_tilt_raw, hp_tilt_raw)
    drop_exc = _sigmoid((hmd["drop_frac"] - 0.10) / 0.025)
    tilt_exc = _sigmoid((torso_tilt_max - 24.0) / 5.0)
    bend_exc_w = np.where(hmd["obs"], np.clip(np.maximum(drop_exc, tilt_exc) * non_seated_w, 0.0, 1.0), 0.0)

    # --- 6) Body-axial + world-Y chest spin guard ---
    # Guards both axial twist and 90-deg horizontal sweeps while pure sagittal pitch stays near 1.
    guard_src = ch if ch["connected"] else hp
    if guard_src["connected"]:
        g_ok = guard_src["om_ok"]
        axis_w = np.einsum("tij,j->ti", guard_src["R"], guard_src["u_stand"])
        axial_spin = np.maximum(
            np.abs(np.sum(guard_src["om_w"] * axis_w, axis=1)),
            np.abs(guard_src["om_w"][:, 1]),
        )
        ax_rms, _ = _masked_box_rms(axial_spin, g_ok, 1.00, grid_hz, fill_value=0.0)
        om_rms, _ = _masked_box_rms(guard_src["om_mag"], g_ok, 1.00, grid_hz, fill_value=0.0)
        g_tilt_sm, _ = _masked_box_mean(guard_src["tilt_deg"], guard_src["ck"], 1.00, grid_hz, fill_value=0.0)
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
    chest_sag_guard_w = np.clip(1.0 - deep_bend_w * turn_risk, 0.0, 1.0)

    return {
        # Legacy calibration contract
        "planted_L_w": planted_L_w,
        "planted_R_w": planted_R_w,
        "walk_swing_w": np.clip(walk_swing_w, 0.0, 1.0),
        "quiet_stand_w": np.clip(quiet_stand_w, 0.0, 1.0),
        "body_still_w": np.clip(body_still_w, 0.0, 1.0),
        "bend_exc_w": np.clip(bend_exc_w, 0.0, 1.0),
        "chest_sag_guard_w": chest_sag_guard_w,
        "non_seated_w": non_seated_w,
        "non_seated_L_w": ns_L,
        "non_seated_R_w": ns_R,
        # Gemini physical shank-pendulum curves
        "foot_contact_L_w": foot_contact_L_w,
        "foot_contact_R_w": foot_contact_R_w,
        "ankle_still_L_w": ankle_still_L_w,
        "ankle_still_R_w": ankle_still_R_w,
        "support_with_motion_L_w": support_with_motion_L_w,
        "support_with_motion_R_w": support_with_motion_R_w,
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
        # Modes & EM metadata (legacy calibration contract)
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
            "chest_tilt_deg": ch_tilt_raw,
            "hip_tilt_deg": hp_tilt_raw,
            "thigh_L_cos": th_L_cos,
            "thigh_R_cos": th_R_cos,
            "shin_L_cos": pl_L["cos_out"],
            "shin_R_cos": pl_R["cos_out"],
            "shoe_L": pl_L["shoe"],
            "shoe_R": pl_R["shoe"],
            "shoe_fc_L": fa_L["shoe_fc"],
            "shoe_fc_R": fa_R["shoe_fc"],
            "shoe_still_L": fa_L["shoe_as"],
            "shoe_still_R": fa_R["shoe_as"],
            "shin_L_acc_mps2": pl_L["acc_mps2"],
            "shin_R_acc_mps2": pl_R["acc_mps2"],
            "shin_L_omega_rps": pl_L["omega_rps"],
            "shin_R_omega_rps": pl_R["omega_rps"],
            "torso_yaw_dps": axial_yaw_dps,
            "torso_yaw_frac": axial_frac,
            "chest_axial_yaw_dps": axial_yaw_dps,
            "chest_axial_yaw_frac": axial_frac,
            "lying_only_clip": bool(lying_only_clip),
            "y_high_m": hmd["y_high_m"],
            "height_scale_m": hmd["height_scale_m"],
            "u_stand": {s: d["u_stand"] for s, d in imu_data.items() if d["connected"]},
            "foot_contact_L_w": foot_contact_L_w,
            "foot_contact_R_w": foot_contact_R_w,
            "ankle_still_L_w": ankle_still_L_w,
            "ankle_still_R_w": ankle_still_R_w,
            "support_with_motion_L_w": support_with_motion_L_w,
            "support_with_motion_R_w": support_with_motion_R_w,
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
# Public entry points (100% drop-in compatible with prototype_v3_5 & v3_4)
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
    """Execute merged Stage R5 on an R1..R4 dict without mutating any R1..R4 arrays."""
    t = r1_r4["t_grid_s"]

    # 1. HMD scale-free kinematics & floor-shift-invariant hand metrics
    hmd = _compute_hmd_kinematics(r1_r4)

    # 2. Single-pass world omega_w on contiguous chunk_ok runs
    imu_cache, imu_om_rms_dps, imu_om_ok, imu_coverage = _compute_imu_kinematics_single_pass(r1_r4)

    # 3. Glance-safe StandAnchor (with true 0.35 s IMU coverage)
    stand_anchor = _select_stand_anchor(r1_r4, hmd, imu_om_rms_dps, imu_om_ok, imu_coverage)

    # 4. Posture-grounded regimes, Gemini curves, RC1 local curves & legacy calibration weights
    regimes = _compute_motion_regimes(r1_r4, hmd, stand_anchor, imu_cache, imu_om_rms_dps, imu_om_ok)

    # 5. Optional decoupled blind Auto-ID (off by default)
    auto_id = None
    if run_autoid:
        from autoid_optional import run_blind_autoid
        auto_id = run_blind_autoid(r1_r4, shuffle_seed=shuffle_seed, anchor_i0=stand_anchor["i0"])

    regime_keys = (
        "planted_L_w",
        "planted_R_w",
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
        "walk_swing_w",
        "walk_motion_w",
        "quiet_stand_w",
        "body_still_w",
        "bend_exc_w",
        "chest_sag_guard_w",
        "non_seated_w",
        "non_seated_L_w",
        "non_seated_R_w",
    )
    regimes_bundle = {k: regimes[k] for k in regime_keys}

    return {
        "recording_id": r1_r4["meta"]["recording_id"],
        "grid_hz": float(r1_r4["meta"]["grid_hz"]),
        "t_grid_s": t,
        "stand_anchor": stand_anchor,
        "regimes": regimes_bundle,
        **regimes_bundle,
        "walk_motion_valid": regimes["walk_motion_valid"],
        "pivot_valid_L": regimes["pivot_valid_L"],
        "pivot_valid_R": regimes["pivot_valid_R"],
        "planted_L_mode": regimes["planted_L_mode"],
        "planted_R_mode": regimes["planted_R_mode"],
        "planted_L_em": regimes["planted_L_em"],
        "planted_R_em": regimes["planted_R_em"],
        "diagnostics": regimes["diagnostics"],
        "auto_id": auto_id,
    }
