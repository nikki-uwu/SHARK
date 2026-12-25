"""Prototype v3.1 Stage R5: Scale-Free Continuous Motion Regimes & Blind Auto-ID.

Inputs consume the R1..R4 100 Hz contract without modifying any R1..R4 arrays:
- copies["geom"]        : 40 Hz BW R_so3, pos_xyz_m, masks (geometry & HMD kinematics)
- copies["body_3_5hz"]  : unprojected R_lin for d2/dt2, R_so3, lin_acc, masks (Auto-ID)
- copies["strap_4_2hz"] : R_so3, lin_acc, masks (SHOE/ARED regimes & turning-reach guard)
- polarity[imu]         : R4 quarantined/flipped status
- input_stats[s]        : has_acceleration and validity metadata

All durations are specified in seconds and converted via grid_hz. Vertical drops are
dimensionless fractions of y_high_m. Zero hardcoded user height (1.62 m) or absolute
meter cutoffs (0.55 m / 0.24 m). Pure NumPy/SciPy (no sklearn, no GPL/AGPL code).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from r1_loader import IMU_SENSORS, OPTICAL_SENSORS, compute_omega_from_R
from r2_precond import contiguous_runs
from r3_filter_bank import d2_uniform_chunked

# ---------------------------------------------------------------------------
# Constants (strictly physical units: seconds, radians, degrees, ratios)
# ---------------------------------------------------------------------------
_EPS = 1e-9
_MIN_HEIGHT_SCALE_M = 0.80

# Auto-ID VarPro parameters (matches R4 physics, scale-free)
_AUTOID_N_YAW = 12
_AUTOID_RIDGE = 0.05
_AUTOID_U_CAP_M = 0.55
_AUTOID_EXC_MPS2 = 0.35
_AUTOID_MIN_EXC = 30
_AUTOID_MAX_EXC = 220
_AUTOID_FALLBACK_TOP = 120
_AUTOID_LR_MIN_M = 0.06
_AUTOID_LR_SNR_THRESH = 15.0

_COARSE_YAWS = np.linspace(-np.pi, np.pi, _AUTOID_N_YAW, endpoint=False)
_COARSE_RY = Rotation.from_euler("y", _COARSE_YAWS[:, None]).as_matrix()

# Canonical tree edges with optical endpoints (dynamic 6T skips missing WAIST/UA)
_FULL_IMU_TREE_EDGES = [
    ("CHEST", "WAIST"),
    ("WAIST", "HIP"),
    ("HIP", "L_TH"),
    ("HIP", "R_TH"),
    ("L_TH", "L_SH"),
    ("R_TH", "R_SH"),
    ("CHEST", "L_UA"),
    ("CHEST", "R_UA"),
]
_OPT_TREE_EDGES = [
    ("HEAD", "CHEST"),
    ("L_CTRL", "L_UA"),
    ("R_CTRL", "R_UA"),
]


# ---------------------------------------------------------------------------
# Vectorized math & masked-window helpers
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _wrap_rad(a: np.ndarray | float) -> np.ndarray | float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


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
    m_f = np.asarray(mask, dtype=np.float64)
    x_clean = np.where(np.asarray(mask, dtype=bool) & np.isfinite(x), x, 0.0)
    if w <= 1 or n <= 1:
        has = m_f > 0.5
        out = np.where(has, x_clean, fill_value)
        return out, has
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


def _compute_omega_world_rad_s(
    R_so3: np.ndarray,
    chunk_ok: np.ndarray,
    deriv_ok: np.ndarray,
    t_grid_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame 3D omega (rad/s) per contiguous chunk_ok run via R1 helper."""
    n = len(t_grid_s)
    omega_w = np.zeros((n, 3), dtype=np.float64)
    for s, e in contiguous_runs(np.asarray(chunk_ok, dtype=bool)):
        if (e - s) < 3:
            continue
        R_sub = R_so3[s:e]
        om_b = compute_omega_from_R(R_sub, t_grid_s[s:e], assume_valid=True)
        omega_w[s:e] = np.einsum("tij,tj->ti", R_sub, om_b)
    ok = np.asarray(deriv_ok, dtype=bool)
    omega_w = np.where(ok[:, None], omega_w, 0.0)
    return omega_w, ok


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


def _estimate_stand_local_up(
    R_so3: np.ndarray,
    obs_mask: np.ndarray,
    stand_hint_mask: np.ndarray,
) -> np.ndarray:
    """Estimate sensor-local unit vector that points to world +Y when standing upright.

    Works identically for upright, inverted (e.g. user2 thighs), or sideways-mounted IMUs.
    """
    m = obs_mask & stand_hint_mask
    if int(np.sum(m)) < 15:
        m = obs_mask
    if int(np.sum(m)) == 0:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    # Row 1 of R_so3 is R_so3.T @ e_y_world (world-up expressed in sensor-local frame)
    u = np.median(R_so3[m, 1, :], axis=0)
    nrm = float(np.linalg.norm(u))
    if nrm < 1e-6:
        u = np.mean(R_so3[m, 1, :], axis=0)
        nrm = float(np.linalg.norm(u))
    if nrm < 1e-6:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return u / nrm


def _cos_tilt_from_stand(R_so3: np.ndarray, u_stand: np.ndarray) -> np.ndarray:
    """Cosine of tilt relative to standing upright posture (+1 upright, 0 horizontal, -1 inverted)."""
    world_axis_y = np.einsum("tij,j->ti", R_so3, u_stand)[:, 1]
    return np.clip(world_axis_y, -1.0, 1.0)


def _is_imu_connected(band_entry: dict[str, Any], min_samples: int = 30) -> bool:
    return int(np.sum(band_entry["observed_mask"])) >= min_samples


def _has_imu_acc(r1_r4: dict[str, Any], sensor: str) -> bool:
    st = r1_r4.get("input_stats", {}).get(sensor, {})
    return bool(st.get("has_acceleration", 1))


# ---------------------------------------------------------------------------
# Section 1: Scale-free dimensionless height & HMD kinematics
# ---------------------------------------------------------------------------
def _compute_hmd_kinematics(r1_r4: dict[str, Any]) -> dict[str, Any]:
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
    height_scale_m = max(y_high_m, _MIN_HEIGHT_SCALE_M)

    head_y = np.where(fin_pos, pos[:, 1], np.nan)
    drop_frac = np.where(fin_pos, (y_high_m - pos[:, 1]) / height_scale_m, 0.0)

    # Smooth position slightly before differentiating to suppress 100 Hz optical jitter
    p_sm = np.empty_like(pos)
    for c in range(3):
        p_sm[:, c], _ = _masked_box_mean(pos[:, c], fin_pos, 0.15, grid_hz, fill_value=0.0)
    vel = _compute_d1_uniform_chunked(p_sm, ck & fin_pos, dt)
    v_xz_raw = np.hypot(vel[:, 0], vel[:, 2])
    v_y_raw = vel[:, 1]
    v_xz_mps, _ = _masked_box_mean(v_xz_raw, dok & fin_pos, 0.25, grid_hz, fill_value=0.0)
    v_y_mps, _ = _masked_box_mean(v_y_raw, dok & fin_pos, 0.25, grid_hz, fill_value=0.0)

    omega_w, om_ok = _compute_omega_world_rad_s(R, ck, dok, t)
    om_mag_dps = np.degrees(np.linalg.norm(omega_w, axis=1))
    om_yaw_dps = np.degrees(np.abs(omega_w[:, 1]))
    hmd_omega_dps, _ = _masked_box_mean(om_mag_dps, om_ok, 0.25, grid_hz, fill_value=0.0)
    hmd_yaw_rate_dps, _ = _masked_box_mean(om_yaw_dps, om_ok, 0.25, grid_hz, fill_value=0.0)

    # Horizontal forward heading (OpenVR forward = -Z), pole-free at 90 deg roll
    fwd = -R[:, :, 2]
    fwd_xz_norm = np.hypot(fwd[:, 0], fwd[:, 2])
    hmd_yaw_rad = np.where(
        fwd_xz_norm > 1e-4,
        np.arctan2(-fwd[:, 0], -fwd[:, 2]),
        0.0,
    )

    # Dimensionless hand drop fraction relative to level HEAD
    hand_drop_list: list[np.ndarray] = []
    hand_ok_list: list[np.ndarray] = []
    for ctrl in ("L_CTRL", "R_CTRL"):
        ce = r1_r4["copies"]["geom"][ctrl]
        c_obs = np.asarray(ce["observed_mask"], dtype=bool)
        c_pos = np.asarray(ce["pos_xyz_m"], dtype=np.float64)
        c_ok = fin_pos & c_obs & np.all(np.isfinite(c_pos), axis=1)
        hdf = np.where(c_ok, (pos[:, 1] - c_pos[:, 1]) / height_scale_m, np.nan)
        hand_drop_list.append(hdf)
        hand_ok_list.append(c_ok)
    if hand_drop_list:
        h_ok_any = hand_ok_list[0] | hand_ok_list[1]
        h_sum = np.where(hand_ok_list[0], hand_drop_list[0], 0.0) + np.where(
            hand_ok_list[1], hand_drop_list[1], 0.0
        )
        h_cnt = hand_ok_list[0].astype(np.float64) + hand_ok_list[1].astype(np.float64)
        hand_drop_frac = np.where(h_ok_any, h_sum / np.maximum(h_cnt, 1.0), np.nan)
    else:
        hand_drop_frac = np.full(n, np.nan, dtype=np.float64)

    return {
        "obs": fin_pos,
        "head_y_m": head_y,
        "y_high_m": y_high_m,
        "height_scale_m": height_scale_m,
        "drop_frac": drop_frac,
        "head_tilt_deg": head_tilt_deg,
        "v_xz_mps": v_xz_mps,
        "v_y_mps": v_y_mps,
        "hmd_omega_dps": hmd_omega_dps,
        "hmd_yaw_rate_dps": hmd_yaw_rate_dps,
        "hmd_yaw_rad": hmd_yaw_rad,
        "hand_drop_frac": hand_drop_frac,
        "head_omega_w": omega_w,
        "head_omega_ok": om_ok,
    }


# ---------------------------------------------------------------------------
# Section 2: Glance-safe StandAnchor (dimensionless hand_drop_frac + yaw gate)
# ---------------------------------------------------------------------------
def _select_stand_anchor(
    r1_r4: dict[str, Any],
    hmd: dict[str, Any],
    imu_omega_rms_dps: np.ndarray,
    imu_omega_ok: np.ndarray,
) -> dict[str, Any]:
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    n = len(t)

    # Smooth 0.35 s core window & 1.0 s calm confirmation window (seconds-based)
    head_ok = hmd["obs"] & hmd["head_omega_ok"]
    both_ok = head_ok & imu_omega_ok

    body_om_035, b_has = _masked_box_mean(imu_omega_rms_dps, imu_omega_ok, 0.35, grid_hz, fill_value=99.0)
    body_om_100, _ = _masked_box_mean(imu_omega_rms_dps, imu_omega_ok, 1.00, grid_hz, fill_value=99.0)
    hmd_om_035, h_has = _masked_box_mean(hmd["hmd_omega_dps"], head_ok, 0.35, grid_hz, fill_value=99.0)
    yaw_r_035, _ = _masked_box_mean(hmd["hmd_yaw_rate_dps"], head_ok, 0.35, grid_hz, fill_value=99.0)
    yaw_r_100, _ = _masked_box_mean(hmd["hmd_yaw_rate_dps"], head_ok, 1.00, grid_hz, fill_value=99.0)
    vy_035, _ = _masked_box_mean(np.abs(hmd["v_y_mps"]), head_ok, 0.35, grid_hz, fill_value=9.0)
    vxz_035, _ = _masked_box_mean(hmd["v_xz_mps"], head_ok, 0.35, grid_hz, fill_value=9.0)
    drop_035, _ = _masked_box_mean(hmd["drop_frac"], head_ok, 0.35, grid_hz, fill_value=1.0)
    tilt_035, _ = _masked_box_mean(hmd["head_tilt_deg"], head_ok, 0.35, grid_hz, fill_value=90.0)

    hdf = hmd["hand_drop_frac"]
    hdf_ok = head_ok & np.isfinite(hdf)
    hdf_035, hdf_has = _masked_box_mean(np.where(hdf_ok, hdf, 0.0), hdf_ok, 0.35, grid_hz, fill_value=0.33)

    # Dimensionless relaxed-arm hand drop threshold: 0.33 * y_high_m (~0.54 m @ 1.65 m, ~0.49 m @ 1.49 m)
    hand_deficit = np.maximum(0.0, 0.33 - hdf_035)
    hand_pen = np.where(hdf_has, (hand_deficit / 0.11) ** 2, 0.0)

    # Continuous two-evidence calm + glance-safe penalty (lower cost = better anchor)
    drop_pen = (np.maximum(0.0, drop_035 - 0.045) / 0.05) ** 2 + 0.5 * (np.maximum(0.0, -drop_035 - 0.04) / 0.06) ** 2
    tilt_pen = (np.maximum(0.0, tilt_035 - 12.0) / 10.0) ** 2
    body_pen = (body_om_035 / 4.5) ** 2 + 0.35 * (body_om_100 / 6.0) ** 2
    head_pen = (hmd_om_035 / 8.0) ** 2
    # Strong continuous yaw-rate + neighborhood gaze-stability gate to reject opening UI glances
    # (e.g., 040823 holds head off-axis at -28..-31 deg during [0, 2.7] s then whips back 60 dps).
    yr_for_win = np.where(head_ok, hmd["hmd_yaw_rate_dps"], 0.0)
    win_6s = _win_n(6.0, grid_hz)
    yaw_r_max_6s = maximum_filter1d(yr_for_win, size=win_6s, mode="nearest") if n > 1 else yr_for_win
    yaw_r_3p0, _ = _masked_box_mean(hmd["hmd_yaw_rate_dps"], head_ok, 4.0, grid_hz, fill_value=99.0)
    yaw_pen = (
        (yaw_r_035 / 4.5) ** 2
        + 1.5 * (yaw_r_100 / 6.0) ** 2
        + 0.8 * (yaw_r_3p0 / 6.0) ** 2
        + 6.0 * _sigmoid((yaw_r_035 - 8.0) / 2.0)
        + 4.5 * _sigmoid((yaw_r_max_6s - 22.0) / 5.0)
    )
    vel_pen = (vy_035 / 0.08) ** 2 + (vxz_035 / 0.12) ** 2

    # Check local head-yaw excursion relative to the 1.0 s neighborhood median (catches held off-axis glance)
    cost = drop_pen + tilt_pen + body_pen + head_pen + yaw_pen + vel_pen + 0.75 * hand_pen

    # Keep interior of valid windows away from capture boundary when long enough
    margin_n = _win_n(0.25, grid_hz)
    interior = np.ones(n, dtype=bool)
    if n > 2 * margin_n + 10:
        interior[:margin_n] = False
        interior[-margin_n:] = False

    # Require calm non-glancing upright candidate in primary pass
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
        best_pos = int(np.argmin(cost[cand_idx]))
        i0 = int(cand_idx[best_pos])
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

    # Continuous anchor quality score in (0, 1] (higher = calmer, glance-free)
    anchor_score_ts = np.exp(-0.20 * np.clip(cost, 0.0, 50.0))
    anchor_score_ts = np.where(both_ok, anchor_score_ts, 0.0)

    # Circular mean of HEAD yaw over 0.35 s centered at i0
    hw = max(1, _win_n(0.175, grid_hz))
    lo = max(0, i0 - hw)
    hi = min(n, i0 + hw + 1)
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


# ---------------------------------------------------------------------------
# Section 3: Pure-NumPy 1D 2-component EM posterior for SHOE/ARED (zero sklearn)
# ---------------------------------------------------------------------------
def _fit_shoe_posterior_1d(
    t_stat: np.ndarray,
    valid_mask: np.ndarray,
    fallback_t0: float = 2.0,
    fallback_scale: float = 1.15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute continuous [0, 1] quiet-stance posterior from SHOE/ARED statistic.

    Fits a 2-component 1D Gaussian mixture in log(T + 1e-3) via EM. Enforces a
    separation floor (d' >= 2.0 and both component weights >= 0.03) so unimodal
    static or running clips never collapse; blends with a smooth physical sigmoid.
    """
    log_t = np.log(np.maximum(t_stat, 0.0) + 1e-3)
    log_t0 = math.log(fallback_t0 + 1e-3)
    phys_p = _sigmoid((log_t0 - log_t) / fallback_scale)

    idx = np.where(valid_mask & np.isfinite(log_t))[0]
    info: dict[str, Any] = {"mode": "physical_fallback", "d_prime": 0.0, "n_fit": int(idx.size)}
    if idx.size < 100:
        return np.clip(phys_p, 0.0, 1.0), info

    # Subsample deterministically to <= 4000 points for fast EM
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

    # Combine EM posterior with physical floor/cap:
    # - Floor prevents a long dead-quiet stand (a ~ 0.03) from making minor squat tremor look like swing.
    # - Cap prevents very high acceleration (T > 16) from ever being called planted.
    phys_floor = _sigmoid((math.log(3.0) - log_t) / 0.80)
    phys_cap = _sigmoid((math.log(16.0) - log_t) / 0.65)
    blended = np.maximum(gmm_p, phys_floor) * phys_cap
    info["mode"] = "em_2comp_blended"
    return np.clip(blended, 0.0, 1.0), info


def _compute_motion_regimes(
    r1_r4: dict[str, Any],
    hmd: dict[str, Any],
    anchor: dict[str, Any],
) -> dict[str, Any]:
    t = r1_r4["t_grid_s"]
    grid_hz = float(r1_r4["meta"]["grid_hz"])
    n = len(t)
    strap = r1_r4["copies"]["strap_4_2hz"]

    # Build a reliable standing hint mask around StandAnchor and level low-drop calm frames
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

    # Compute omega_w, lin_acc norm, and standing-relative uprightness for connected leg/torso IMUs
    imu_data: dict[str, dict[str, Any]] = {}
    for s in ("CHEST", "WAIST", "HIP", "L_TH", "R_TH", "L_SH", "R_SH"):
        e = strap[s]
        conn = _is_imu_connected(e)
        if not conn:
            imu_data[s] = {"connected": False}
            continue
        obs = np.asarray(e["observed_mask"], dtype=bool)
        ck = np.asarray(e["chunk_ok"], dtype=bool)
        dok = np.asarray(e["deriv_observed_mask"], dtype=bool)
        R = np.asarray(e["R_so3"], dtype=np.float64)
        a = np.asarray(e["lin_acc"], dtype=np.float64)
        has_acc = _has_imu_acc(r1_r4, s)
        om_w, om_ok = _compute_omega_world_rad_s(R, ck, dok, t)
        om_mag = np.linalg.norm(om_w, axis=1)
        a_mag = np.linalg.norm(a, axis=1) if has_acc else np.zeros(n, dtype=np.float64)
        u_stand = _estimate_stand_local_up(R, obs, stand_hint_use)
        cos_t = _cos_tilt_from_stand(R, u_stand)
        tilt_deg = np.degrees(np.arccos(cos_t))
        imu_data[s] = {
            "connected": True,
            "has_acc": has_acc,
            "obs": obs,
            "dok": dok,
            "om_w": om_w,
            "om_mag": om_mag,
            "a_mag": a_mag,
            "u_stand": u_stand,
            "cos_tilt": cos_t,
            "tilt_deg": tilt_deg,
        }

    # --- 1) Non-seated relative height / thigh-hip posture gate ---
    # Key physical distinction:
    # - Chair sitting (user1 060210-03, user2 235908): thighs approach horizontal
    #   (cos_tilt ~ 0.0..0.25) or tilted past horizontal (< 0), often with sustained drop_frac.
    # - Grounded ski/deep squats (062741, 005400): thighs remain moderately sloped
    #   (cos_tilt ~ 0.54..0.65 on 062741!) and HIP stays upright-ish (~0.57..0.95).
    drop_sm, _ = _masked_box_mean(hmd["drop_frac"], hmd["obs"], 0.40, grid_hz, fill_value=0.0)
    drop_long, _ = _masked_box_mean(hmd["drop_frac"], hmd["obs"], 2.00, grid_hz, fill_value=0.0)

    def _smooth_non_seated_leg(th_name: str) -> tuple[np.ndarray, np.ndarray]:
        th = imu_data[th_name]
        hp = imu_data["HIP"]
        if th["connected"]:
            th_cos = th["cos_tilt"]
            th_cos_sm, _ = _masked_box_mean(th_cos, th["obs"], 0.30, grid_hz, fill_value=1.0)
            # Smooth thigh uprightness gate: > 0.90 at cos >= 0.40, < 0.15 at cos <= 0.08
            th_gate = _sigmoid((th_cos_sm - 0.22) / 0.08)
            # Sustained seated-drop damper: if head dropped > 18% AND thigh horizontal (cos < 0.28)
            th_cos_long, _ = _masked_box_mean(th_cos, th["obs"], 1.50, grid_hz, fill_value=1.0)
            seated_sustained = _sigmoid((drop_long - 0.18) / 0.05) * _sigmoid((0.28 - th_cos_long) / 0.08)
            ns_th = th_gate * (1.0 - 0.92 * seated_sustained)
        else:
            th_cos = np.ones(n, dtype=np.float64)
            # Fallback using only dimensionless drop_frac if thigh missing
            ns_th = _sigmoid((0.28 - drop_sm) / 0.08)

        if hp["connected"]:
            hp_cos_sm, _ = _masked_box_mean(hp["cos_tilt"], hp["obs"], 0.30, grid_hz, fill_value=1.0)
            # Reject reclining / lying flat (user2 235908: HIP cos_tilt drops to ~0.0!)
            hp_gate = _sigmoid((hp_cos_sm - 0.22) / 0.10)
            ns_th = ns_th * hp_gate
        return np.clip(ns_th, 0.0, 1.0), th_cos

    ns_L, th_L_cos = _smooth_non_seated_leg("L_TH")
    ns_R, th_R_cos = _smooth_non_seated_leg("R_TH")
    non_seated_w = 0.5 * (ns_L + ns_R)

    # --- 2) Planted foot SHOE GLRT (0.20 s window, gyro-only ARED fallback) ---
    # Nominal noise scales for 4.2 Hz filtered strap data: sigma_a = 0.45 m/s^2, sigma_w = 0.22 rad/s
    sigma_a = 0.45
    sigma_w = 0.22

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
        if has_acc:
            energy = (sh["a_mag"] / sigma_a) ** 2 + (sh["om_mag"] / sigma_w) ** 2
            mode = "shoe_glrt"
            fb_t0 = 2.6
        else:
            energy = (sh["om_mag"] / sigma_w) ** 2
            mode = "ared_gyro_fallback"
            fb_t0 = 3.2
        shoe_stat, shoe_has = _masked_box_mean(energy, ok_m, 0.20, grid_hz, fill_value=99.0)
        # Fit adaptive posterior on non-seated valid upright frames when enough exist
        fit_mask = shoe_has & ok_m & (sh["cos_tilt"] > 0.50) & (ns_gate > 0.30)
        if int(np.sum(fit_mask)) < 100:
            fit_mask = shoe_has & ok_m
        p_still, em_info = _fit_shoe_posterior_1d(shoe_stat, fit_mask, fallback_t0=fb_t0, fallback_scale=1.15)
        # Shin uprightness relative to standing posture (works for inverted/sideways IMUs too!)
        sh_cos_sm, _ = _masked_box_mean(sh["cos_tilt"], sh["obs"], 0.20, grid_hz, fill_value=1.0)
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

    # --- 3) Body stillness & quiet standing (continuous, zero binary cliffs) ---
    body_om_sm, b_ok = _masked_box_mean(
        anchor["body_omega_035_dps"],
        np.isfinite(anchor["body_omega_035_dps"]),
        0.25,
        grid_hz,
        fill_value=99.0,
    )
    # Body accel RMS across connected accel-enabled IMUs
    acc_sq = np.zeros(n, dtype=np.float64)
    acc_cnt = np.zeros(n, dtype=np.float64)
    for s, d in imu_data.items():
        if d["connected"] and d["has_acc"]:
            ok = d["obs"]
            acc_sq += np.where(ok, d["a_mag"] ** 2, 0.0)
            acc_cnt += ok.astype(np.float64)
    has_any_acc = acc_cnt > 0.5
    body_acc_rms = np.where(has_any_acc, np.sqrt(acc_sq / np.maximum(acc_cnt, 1.0)), 0.0)
    body_acc_sm, _ = _masked_box_mean(body_acc_rms, has_any_acc, 0.25, grid_hz, fill_value=0.0)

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

    # --- 4) Continuous walk / swing mobility weight ---
    v_xz_gate = _sigmoid((hmd["v_xz_mps"] - 0.16) / 0.08)
    alt_raw = np.abs(planted_L_w - planted_R_w)
    alt_sm, _ = _masked_box_mean(alt_raw, np.ones(n, dtype=bool), 0.45, grid_hz, fill_value=0.0)
    shin_om_max = np.maximum(pl_L["omega_rps"], pl_R["omega_rps"])
    shin_om_sm, _ = _masked_box_mean(shin_om_max, np.ones(n, dtype=bool), 0.30, grid_hz, fill_value=0.0)
    shin_rate_gate = _sigmoid((shin_om_sm - 0.90) / 0.35)
    # Dimensionless upright locomotion gate (no 0.24 m constant!)
    upright_walk = _sigmoid((0.18 - hmd["drop_frac"]) / 0.05) * non_seated_w
    walk_alt = np.clip(alt_sm * 1.6, 0.0, 1.0) * shin_rate_gate
    walk_swing_w = upright_walk * np.clip(np.maximum(v_xz_gate, 0.85 * walk_alt) * (0.35 + 0.65 * shin_rate_gate), 0.0, 1.0)

    # --- 5) Continuous forward-bend / squat depth excitation weight ---
    ch = imu_data["CHEST"]
    hp = imu_data["HIP"]
    ch_tilt = ch["tilt_deg"] if ch["connected"] else np.zeros(n, dtype=np.float64)
    hp_tilt = hp["tilt_deg"] if hp["connected"] else np.zeros(n, dtype=np.float64)
    torso_tilt_max = np.maximum(ch_tilt, hp_tilt)
    drop_exc = _sigmoid((hmd["drop_frac"] - 0.08) / 0.035)
    tilt_exc = _sigmoid((torso_tilt_max - 22.0) / 8.0)
    bend_exc_w = np.clip(np.maximum(drop_exc, tilt_exc) * non_seated_w, 0.0, 1.0)

    # --- 6) Continuous turning-reach guard (chest_sag_guard_w, 1.0 s window) ---
    # Normal symmetric bends (062741, 011126, 005400, 072519 [4.5, 9.0] s) have torso |omega_y| < 3 dps.
    # Diagonal turning reaches (072519 [15.10, 17.40] s) combine deep torso bend (45..68 deg)
    # with strong torso/hip yaw turning (12..84 dps) over a 1.0 s neighborhood.
    if ch["connected"]:
        ch_ok = ch["obs"] & ch["dok"]
        ch_tilt_sm, _ = _masked_box_mean(ch_tilt, ch["obs"], 1.00, grid_hz, fill_value=0.0)
        ch_omy_sm, _ = _masked_box_rms(ch["om_w"][:, 1], ch_ok, 1.00, grid_hz, fill_value=0.0)
        ch_omm_sm, _ = _masked_box_rms(ch["om_mag"], ch_ok, 1.00, grid_hz, fill_value=0.0)
    else:
        ch_tilt_sm = np.zeros(n, dtype=np.float64)
        ch_omy_sm = np.zeros(n, dtype=np.float64)
        ch_omm_sm = np.zeros(n, dtype=np.float64)

    if hp["connected"]:
        hp_ok = hp["obs"] & hp["dok"]
        hp_omy_sm, _ = _masked_box_rms(hp["om_w"][:, 1], hp_ok, 1.00, grid_hz, fill_value=0.0)
        hp_omm_sm, _ = _masked_box_rms(hp["om_mag"], hp_ok, 1.00, grid_hz, fill_value=0.0)
    else:
        hp_omy_sm = np.zeros(n, dtype=np.float64)
        hp_omm_sm = np.zeros(n, dtype=np.float64)

    torso_omy_sm = np.maximum(ch_omy_sm, hp_omy_sm)
    torso_omm_sm = np.maximum(ch_omm_sm, hp_omm_sm)
    # Local 1.4 s envelope keeps guard pinned through brief yaw zero-crossings at peak diagonal reach
    # (072519 ~15.7 s) while symmetric bends (< 3 dps throughout) remain untouched (> 0.90).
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
# Section 4: Single-filtered, R4-aware Blind Auto-ID (scale-free)
# ---------------------------------------------------------------------------
def _eval_identity_on_yaws(
    ac: np.ndarray,
    kc: np.ndarray,
    ar: np.ndarray,
    kr: np.ndarray,
    yaws: np.ndarray,
    Ry: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form vectorized 6x6 ridge-LS residual E(yaw) and lever arms u=(u_c, u_r)."""
    m = ar.shape[0]
    n_y = len(yaws)
    if Ry is None:
        Ry = Rotation.from_euler("y", np.asarray(yaws, dtype=np.float64)[:, None]).as_matrix()
    Ry_9 = Ry.reshape(n_y, 9)

    kc_2d = kc.reshape(m * 3, 3)
    kr_2d = kr.reshape(m * 3, 3)
    ktk_c = kc_2d.T @ kc_2d
    ktk_r = kr_2d.T @ kr_2d

    kc_m9 = kc.reshape(m, 9)
    kr_m9 = kr.reshape(m, 9)
    S_kr_99 = (kc_m9.T @ kr_m9).reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
    ktkr_y = (Ry_9 @ S_kr_99).reshape(n_y, 3, 3)

    r_diag = _AUTOID_RIDGE * float(m)
    eye3 = np.eye(3, dtype=np.float64)
    H = np.zeros((n_y, 6, 6), dtype=np.float64)
    H[:, :3, :3] = ktk_c[None] + r_diag * eye3[None]
    H[:, 3:, 3:] = ktk_r[None] + r_diag * eye3[None]
    H[:, :3, 3:] = -ktkr_y
    H[:, 3:, :3] = -np.swapaxes(ktkr_y, 1, 2)

    S_kc_ar_93 = (kc_m9.T @ ar).reshape(3, 3, 3).transpose(0, 2, 1).reshape(9, 3)
    vc_r = Ry_9 @ S_kc_ar_93
    vc_c = kc_2d.T @ ac.reshape(m * 3)
    vr_r = kr_2d.T @ ar.reshape(m * 3)
    # (ac.T @ kr_m9) has indices (i, k, b) already; do NOT swap i and k!
    S_ac_kr_93 = (ac.T @ kr_m9).reshape(9, 3)
    vr_c = Ry_9 @ S_ac_kr_93

    g = np.empty((n_y, 6), dtype=np.float64)
    g[:, :3] = vc_r - vc_c[None, :]
    g[:, 3:] = vr_c - vr_r[None, :]

    u = np.linalg.solve(H, g[:, :, None])[:, :, 0]

    sum_ar2 = float(np.sum(ar * ar))
    sum_ac2 = float(np.sum(ac * ac))
    dot_ar_ac = (ac.T @ ar).reshape(9) @ Ry_9.T
    b2 = sum_ar2 + sum_ac2 - 2.0 * dot_ar_ac
    ug = np.sum(u * g, axis=-1)
    u_reg = np.sum(u * u, axis=-1) * r_diag
    E = np.maximum(0.0, b2 - ug - u_reg)
    return E, u


def _score_joint_pair(
    ac_all: np.ndarray,
    kc_all: np.ndarray,
    ok_c: np.ndarray,
    ar_all: np.ndarray,
    kr_all: np.ndarray,
    ok_r: np.ndarray,
) -> dict[str, Any] | None:
    """Pairwise S^1 VarPro joint-acceleration fit on single-filtered body_3_5hz."""
    ok = ok_c & ok_r
    idx_all = np.where(ok)[0]
    if idx_all.size < _AUTOID_MIN_EXC:
        return None
    exc = np.maximum(np.linalg.norm(ar_all[idx_all], axis=1), np.linalg.norm(ac_all[idx_all], axis=1))
    sel = idx_all[exc > _AUTOID_EXC_MPS2]
    if sel.size < _AUTOID_MIN_EXC:
        sel = idx_all[np.argsort(exc)[-min(_AUTOID_FALLBACK_TOP, idx_all.size):]]
    elif sel.size > _AUTOID_MAX_EXC:
        sel = sel[np.linspace(0, sel.size - 1, _AUTOID_MAX_EXC, dtype=np.int64)]

    ar = ar_all[sel]
    ac = ac_all[sel]
    ss_tot = float(np.sum(ar * ar) + np.sum(ac * ac)) * 0.5
    if ss_tot < 1e-6:
        return None
    kr = kr_all[sel]
    kc = kc_all[sel]

    E_c, _ = _eval_identity_on_yaws(ac, kc, ar, kr, _COARSE_YAWS, Ry=_COARSE_RY)
    j0 = int(np.argmin(E_c))
    y0 = float(_COARSE_YAWS[j0])

    fine = y0 + np.radians(np.linspace(-18.0, 18.0, 19))
    E_f, u_f = _eval_identity_on_yaws(ac, kc, ar, kr, fine)
    jf = int(np.argmin(E_f))
    psi = float(_wrap_rad(fine[jf]))
    u_c = u_f[jf, :3].copy()
    u_r = u_f[jf, 3:].copy()
    nc, nr = float(np.linalg.norm(u_c)), float(np.linalg.norm(u_r))
    if nc > _AUTOID_U_CAP_M or nr > _AUTOID_U_CAP_M:
        u_c *= min(1.0, _AUTOID_U_CAP_M / max(nc, _EPS))
        u_r *= min(1.0, _AUTOID_U_CAP_M / max(nr, _EPS))
        Ry = Rotation.from_euler("y", psi).as_matrix()
        pc = ac + np.einsum("tij,j->ti", kc, u_c)
        pr = np.einsum("ij,tj->ti", Ry, ar + np.einsum("tij,j->ti", kr, u_r))
        e_best = float(np.sum((pc - pr) ** 2))
    else:
        e_best = float(E_f[jf])

    # Symmetric normalized residual: 0 = exact rigid joint, ~1 = unrelated
    r2 = float(1.0 - e_best / max(2.0 * ss_tot, _EPS))
    return {
        "r2": r2,
        "err_norm": float(e_best / max(2.0 * ss_tot, _EPS)),
        "psi_r_to_c": psi,
        "u_c": u_c,
        "u_r": u_r,
        "n_pts": int(sel.size),
    }


def _active_tree_edges(active_imu_slots: list[str], opt_present: list[str]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Build canonical tree edges dynamically for 9T or 6T (bridging CHEST-HIP if WAIST absent)."""
    s_set = set(active_imu_slots)
    imu_edges: list[tuple[str, str]] = []
    if "CHEST" in s_set and "WAIST" in s_set and "HIP" in s_set:
        imu_edges.extend([("CHEST", "WAIST"), ("WAIST", "HIP")])
    elif "CHEST" in s_set and "HIP" in s_set:
        imu_edges.append(("CHEST", "HIP"))
    for a, b in _FULL_IMU_TREE_EDGES:
        if (a, b) in (("CHEST", "WAIST"), ("WAIST", "HIP")):
            continue
        if a in s_set and b in s_set:
            imu_edges.append((a, b))
    o_set = set(opt_present)
    opt_edges = [(o, im) for o, im in _OPT_TREE_EDGES if o in o_set and im in s_set]
    return imu_edges, opt_edges


def _estimate_lr_width_irls(
    ref_slot: str,
    left_slot: str,
    right_slot: str,
    pair_fit: dict[tuple[str, str], dict[str, Any]],
    acc_map: dict[str, np.ndarray],
    K_map: dict[str, np.ndarray],
    ok_map: dict[str, np.ndarray],
    e_right_ref_local: np.ndarray,
) -> dict[str, Any]:
    """Scale-free 1-parameter IRLS lateral width check separating left vs right legs.

    Uses exact VarPro joint-acceleration in ref's world-gauge frame:
        a_socket_R(t) - a_socket_L(t) = w * (R_ref''(t) @ e_right_ref_local)
    where e_right_ref_local = R_ref_stand.T @ Ry(psi_HEAD_to_ref) @ e_right_room_stand
    is orientation- and mounting-invariant (handles arbitrary room yaw, sideways, or Rz180 mounts),
    and w > 0 iff right_slot is truly on the wearer's right side.
    """
    pf_L = pair_fit.get((ref_slot, left_slot))
    pf_R = pair_fit.get((ref_slot, right_slot))
    if pf_L is None or pf_R is None:
        return {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": 0}

    ok = ok_map[ref_slot] & ok_map[left_slot] & ok_map[right_slot]
    idx = np.where(ok)[0]
    if idx.size < 10:
        return {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": 0}

    K_ref = K_map[ref_slot][idx]
    power = np.sum(K_ref * K_ref, axis=(1, 2))
    sel_local = power > 0.25
    if int(np.sum(sel_local)) < 10:
        return {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": int(np.sum(sel_local))}

    sel = idx[sel_local]
    Ks = K_ref[sel_local]
    # g[t, j] = (R_ref''(t) @ e_right_ref_local)[j]
    g = np.einsum("tij,j->ti", Ks, e_right_ref_local)

    def _joint_in_ref(limb: str, pf: dict[str, Any]) -> np.ndarray:
        u = pf["u_c"]
        psi = pf["psi_r_to_c"]  # Ry(psi) maps ref -> limb, so Ry(-psi) maps limb -> ref
        v = acc_map[limb][sel] + np.einsum("tij,j->ti", K_map[limb][sel], u)
        cp, sp = math.cos(psi), math.sin(psi)
        # Ry(-psi) = [[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]]
        out = np.empty_like(v)
        out[:, 0] = cp * v[:, 0] - sp * v[:, 2]
        out[:, 1] = v[:, 1]
        out[:, 2] = sp * v[:, 0] + cp * v[:, 2]
        return out

    y = _joint_in_ref(right_slot, pf_R) - _joint_in_ref(left_slot, pf_L)
    m = len(sel)
    w_obs = np.ones(m, dtype=np.float64)
    w_est = 0.0
    power_tot = float(np.sum(g * g))
    res_1d = np.zeros(m, dtype=np.float64)
    for it in range(5):
        num = float(np.sum(w_obs * np.sum(g * y, axis=1)))
        den = float(np.sum(w_obs * np.sum(g * g, axis=1))) + 1e-6
        w_est = num / den
        diff = y - w_est * g
        dist = np.linalg.norm(diff, axis=1)
        if it < 4:
            w_obs = 1.0 / np.maximum(0.5, dist)
        else:
            gn = np.sum(g * g, axis=1)
            proj = np.sum(g * diff, axis=1)
            res_1d = np.where(gn > 1e-12, np.abs(proj) / np.sqrt(np.maximum(gn, 1e-12)), dist)

    scale = max(0.30, 1.4826 * float(np.median(res_1d)))
    snr = abs(w_est) * math.sqrt(max(power_tot, 0.0)) / scale
    obs = (abs(w_est) >= _AUTOID_LR_MIN_M) and (snr >= _AUTOID_LR_SNR_THRESH)
    return {
        "observable": bool(obs),
        "width_m": float(w_est),
        "snr": float(snr),
        "n_turn": int(m),
    }


def _find_swap_cycles(perm_a: dict[str, str], perm_b: dict[str, str]) -> list[list[str]]:
    """DFS cycle decomposition comparing two slot->tracker assignments."""
    inv_b = {v: k for k, v in perm_b.items()}
    diff_nodes = [s for s in perm_a if perm_a[s] != perm_b[s]]
    seen: set[str] = set()
    cycles: list[list[str]] = []
    for start in diff_nodes:
        if start in seen:
            continue
        cyc: list[str] = []
        cur = start
        while cur not in seen:
            seen.add(cur)
            cyc.append(cur)
            cur = inv_b[perm_a[cur]]
        if len(cyc) >= 2:
            cycles.append(cyc)
    return cycles


def _estimate_head_to_ref_psi(
    ref_slot: str,
    slot_to_tid: dict[str, str],
    pair_fit: dict[tuple[str, str], dict[str, Any]],
) -> float:
    """Compute yaw angle psi such that Ry(psi) maps HEAD room-frame vectors into ref's world-gauge frame."""
    if "CHEST" not in slot_to_tid:
        return 0.0
    t_ch = slot_to_tid["CHEST"]
    pf_hc = pair_fit.get(("HEAD", t_ch))
    if pf_hc is None:
        return 0.0
    psi_h_c = pf_hc["psi_r_to_c"]
    if ref_slot == "CHEST":
        return psi_h_c
    if ref_slot == "HIP":
        if "WAIST" in slot_to_tid:
            pf_cw = pair_fit.get((t_ch, slot_to_tid["WAIST"]))
            pf_wh = pair_fit.get((slot_to_tid["WAIST"], slot_to_tid["HIP"]))
            if pf_cw is not None and pf_wh is not None:
                return psi_h_c + pf_cw["psi_r_to_c"] + pf_wh["psi_r_to_c"]
        pf_ch = pair_fit.get((t_ch, slot_to_tid["HIP"]))
        if pf_ch is not None:
            return psi_h_c + pf_ch["psi_r_to_c"]
    return psi_h_c


def _compute_ref_right_local(
    body: dict[str, dict[str, Any]],
    ref_tid: str,
    psi_head_to_ref: float,
    anchor_i0: int | None,
    win_mask: np.ndarray,
    grid_hz: float,
) -> np.ndarray:
    """Compute physical wearer-right unit vector in ref sensor's local frame (mounting-invariant).

    At standing anchor i0 (or calm window fallback), takes HEAD's horizontal right vector
    e_right_room, rotates by Ry(psi_head_to_ref) into ref's world-gauge frame, then pulls
    back through R_ref_stand.T into ref's sensor-local frame.
    """
    ok_both = (
        np.asarray(body["HEAD"]["observed_mask"], dtype=bool)
        & np.asarray(body[ref_tid]["observed_mask"], dtype=bool)
        & win_mask
    )
    if not np.any(ok_both):
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)

    n = len(ok_both)
    if anchor_i0 is not None and 0 <= anchor_i0 < n:
        hw = max(5, _win_n(0.35, grid_hz))
        lo = max(0, anchor_i0 - hw)
        hi = min(n, anchor_i0 + hw + 1)
        m = np.zeros(n, dtype=bool)
        m[lo:hi] = True
        m &= ok_both
        if int(np.sum(m)) >= 10:
            ok_use = m
        else:
            ok_use = ok_both
    else:
        ok_use = ok_both

    # HEAD forward is -Z; horizontal right in room frame = (fwd_xz) x (0, 1, 0)
    Rh = body["HEAD"]["R_so3"][ok_use]
    fwd = -Rh[:, :, 2]
    fwd_xz = np.column_stack([fwd[:, 0], np.zeros(len(fwd)), fwd[:, 2]])
    fn = np.linalg.norm(fwd_xz, axis=1, keepdims=True)
    ok_f = fn[:, 0] > 1e-4
    if not np.any(ok_f):
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    fwd_m = np.median(fwd_xz[ok_f] / fn[ok_f], axis=0)
    e_right_room = np.cross(fwd_m, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    e_right_room[1] = 0.0
    ern = float(np.linalg.norm(e_right_room))
    if ern < 1e-6:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_right_room /= ern

    # Rotate room-frame right vector into ref's world-gauge frame via Ry(psi_head_to_ref)
    cp, sp = math.cos(psi_head_to_ref), math.sin(psi_head_to_ref)
    e_right_ref_world = np.array(
        [cp * e_right_room[0] + sp * e_right_room[2], 0.0, -sp * e_right_room[0] + cp * e_right_room[2]],
        dtype=np.float64,
    )

    # Pull back into ref sensor's local frame via R_ref_stand.T (median over calm standing window)
    R_ref = body[ref_tid]["R_so3"][ok_use][ok_f]
    v_loc = np.einsum("tji,j->ti", R_ref, e_right_ref_world)
    v_med = np.median(v_loc, axis=0)
    vn = float(np.linalg.norm(v_med))
    if vn < 1e-6:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v_med / vn


def _run_blind_autoid(
    r1_r4: dict[str, Any],
    *,
    shuffle_seed: int | None = None,
    t_win_s: tuple[float, float] | None = None,
    anchor_i0: int | None = None,
) -> dict[str, Any]:
    """Single-filtered, R4-aware blind IMU-to-segment Auto-ID on body_3_5hz."""
    t = r1_r4["t_grid_s"]
    body = r1_r4["copies"]["body_3_5hz"]
    pol = r1_r4.get("polarity", {})

    win_mask = np.ones(len(t), dtype=bool)
    if t_win_s is not None:
        win_mask = (t >= float(t_win_s[0])) & (t <= float(t_win_s[1]))

    active_imu_slots: list[str] = []
    pinned_slots: dict[str, str] = {}
    movable_slots: list[str] = []

    for s in IMU_SENSORS:
        ok_n = int(np.sum(np.asarray(body[s]["deriv_observed_mask"], dtype=bool) & win_mask))
        if ok_n < _AUTOID_MIN_EXC:
            pinned_slots[s] = "disconnected"
            continue
        active_imu_slots.append(s)
        if not _has_imu_acc(r1_r4, s):
            pinned_slots[s] = "no_acceleration"
        elif bool(pol.get(s, {}).get("quarantined", False)):
            pinned_slots[s] = "r4_quarantined"
        else:
            movable_slots.append(s)

    opt_present: list[str] = []
    for o in OPTICAL_SENSORS:
        ok_n = int(np.sum(np.asarray(body[o]["deriv_observed_mask"], dtype=bool) & win_mask))
        if ok_n >= _AUTOID_MIN_EXC:
            opt_present.append(o)

    if len(movable_slots) < 2:
        return {
            "identified": False,
            "reason": "insufficient_movable_imus",
            "active_slots": active_imu_slots,
            "pinned_slots": pinned_slots,
            "opt_present": opt_present,
            "lr_observable": False,
            "lr_snr": 0.0,
            "lr_width_m": 0.0,
            "knee_cross_ambig": False,
            "swap_cycles": [],
            "perm_slot_to_tracker": {s: s for s in active_imu_slots},
            "margin": 0.0,
        }

    # Build shuffled tracker input list (tracker_id -> actual slot name is only kept as ground truth for caller check)
    rng = np.random.default_rng(shuffle_seed)
    tracker_slots = list(movable_slots)
    if shuffle_seed is not None:
        rng.shuffle(tracker_slots)

    # Precompute R_lin'' and lin_acc strictly once from single-filtered body_3_5hz
    acc_map: dict[str, np.ndarray] = {}
    K_map: dict[str, np.ndarray] = {}
    ok_map: dict[str, np.ndarray] = {}
    for s in opt_present + active_imu_slots:
        e = body[s]
        ok = np.asarray(e["deriv_observed_mask"], dtype=bool) & win_mask
        K_raw = d2_uniform_chunked(np.asarray(e["R_lin"], dtype=np.float64), np.asarray(e["chunk_ok"], dtype=bool))
        acc_map[s] = np.where(ok[:, None], np.asarray(e["lin_acc"], dtype=np.float64), 0.0)
        K_map[s] = np.where(ok[:, None, None], K_raw, 0.0)
        ok_map[s] = ok

    # Compute pairwise VarPro joint-acceleration fits for all movable IMUs and optical sensors
    pair_fit: dict[tuple[str, str], dict[str, Any]] = {}
    all_nodes = opt_present + tracker_slots
    for i_idx in range(len(all_nodes)):
        na = all_nodes[i_idx]
        if na in pinned_slots and pinned_slots[na] in ("disconnected", "no_acceleration", "r4_quarantined"):
            continue
        for j_idx in range(i_idx + 1, len(all_nodes)):
            nb = all_nodes[j_idx]
            if na in opt_present and nb in opt_present:
                continue
            sc = _score_joint_pair(acc_map[nb], K_map[nb], ok_map[nb], acc_map[na], K_map[na], ok_map[na])
            if sc is not None:
                pair_fit[(na, nb)] = sc
                # Store reverse direction for fast lookup (note psi flips sign, lever arms swap)
                pair_fit[(nb, na)] = {
                    "r2": sc["r2"],
                    "err_norm": sc["err_norm"],
                    "psi_r_to_c": -sc["psi_r_to_c"],
                    "u_c": sc["u_r"],
                    "u_r": sc["u_c"],
                    "n_pts": sc["n_pts"],
                }

    # Build canonical tree restricted to active IMUs; pinned slots stay fixed to themselves
    imu_edges, opt_edges = _active_tree_edges(active_imu_slots, opt_present)

    # Error lookup: returns normalized joint residual in [0, 1.5]
    def _edge_err(a: str, b: str) -> float:
        pf = pair_fit.get((a, b))
        return 1.25 if pf is None else float(min(1.5, pf["err_norm"]))

    # Fast exact beam search over movable canonical slots (handles N <= 9 in ~2 ms)
    # Order slots starting from optical-attached anchors for aggressive pruning
    slot_order: list[str] = []
    for pref in ("CHEST", "L_UA", "R_UA", "WAIST", "HIP", "L_TH", "R_TH", "L_SH", "R_SH"):
        if pref in movable_slots:
            slot_order.append(pref)
    for s in movable_slots:
        if s not in slot_order:
            slot_order.append(s)

    # Pre-filter edges touching only movable or optical/pinned-non-movable anchors
    movable_set = set(movable_slots)
    movable_opt_edges = [(o, im) for o, im in opt_edges if im in movable_set]
    movable_imu_edges = [(a, b) for a, b in imu_edges if a in movable_set and b in movable_set]

    def _movable_tree_cost(assign: dict[str, str]) -> float:
        return float(
            sum(_edge_err(o, assign[im]) for o, im in movable_opt_edges if im in assign)
            + sum(_edge_err(assign[a], assign[b]) for a, b in movable_imu_edges if a in assign and b in assign)
        )

    fixed_opt_edges: dict[str, list[str]] = {s: [] for s in movable_slots}
    for o, im in movable_opt_edges:
        fixed_opt_edges[im].append(o)

    adj_movable: dict[str, list[str]] = {s: [] for s in movable_slots}
    for a, b in movable_imu_edges:
        adj_movable[a].append(b)
        adj_movable[b].append(a)

    # Initial Hungarian matrix using node optical-edge cost + mean neighbor compatibility
    m_sz = len(movable_slots)
    hung_cost = np.zeros((m_sz, m_sz), dtype=np.float64)
    for i, slot in enumerate(movable_slots):
        deg_s = len(adj_movable[slot])
        for j, tid in enumerate(tracker_slots):
            c = 0.0
            for o in fixed_opt_edges[slot]:
                c += _edge_err(o, tid)
            # Soft degree affinity: average of best deg_s pairwise fits to other trackers
            if deg_s > 0:
                errs = sorted([_edge_err(tid, other) for other in tracker_slots if other != tid])
                c += 0.35 * float(np.sum(errs[:deg_s]))
            hung_cost[i, j] = c
    row_ind, col_ind = linear_sum_assignment(hung_cost)
    hung_perm = {movable_slots[r]: tracker_slots[c] for r, c in zip(row_ind, col_ind)}

    # Beam search collecting top-K distinct assignments globally across the kinematic tree
    beam_width = 64 if m_sz >= 7 else 120
    beam: list[tuple[float, dict[str, str], frozenset[str]]] = [(0.0, {}, frozenset())]
    for slot in slot_order:
        next_beam: list[tuple[float, dict[str, str], frozenset[str]]] = []
        placed_neighbors = [nb for nb in adj_movable[slot] if nb in (slot_order[: slot_order.index(slot)])]
        opt_nbs = fixed_opt_edges[slot]
        for cur_cost, assign, used in beam:
            for tid in tracker_slots:
                if tid in used:
                    continue
                inc = 0.0
                for o in opt_nbs:
                    inc += _edge_err(o, tid)
                for nb in placed_neighbors:
                    inc += _edge_err(assign[nb], tid)
                new_assign = dict(assign)
                new_assign[slot] = tid
                next_beam.append((cur_cost + inc, new_assign, used | {tid}))
        next_beam.sort(key=lambda x: x[0])
        beam = next_beam[:beam_width]

    # Add pinned slots back into complete maps
    candidates: list[tuple[float, dict[str, str]]] = []
    for c_val, assign, _ in beam:
        full = dict(assign)
        for ps in pinned_slots:
            if ps in active_imu_slots:
                full[ps] = ps
        candidates.append((float(c_val), full))

    # Also ensure Hungarian solution is evaluated if not in beam
    h_full = dict(hung_perm)
    for ps in pinned_slots:
        if ps in active_imu_slots:
            h_full[ps] = ps
    h_cost_exact = _movable_tree_cost(h_full)
    if all(h_full != c[1] for c in candidates):
        candidates.append((float(h_cost_exact), h_full))

    # Also explicitly generate mirror / knee-cross variants around the best tree solution
    # so L/R width check and knee_cross_ambig are always directly scored!
    candidates.sort(key=lambda x: x[0])
    best_tree_assign = dict(candidates[0][1])
    for swap_pairs in (
        [("L_TH", "R_TH"), ("L_SH", "R_SH")],
        [("L_TH", "R_TH")],
        [("L_SH", "R_SH")],
        [("L_TH", "R_SH")],
        [("R_TH", "L_SH")],
        [("L_TH", "R_SH"), ("R_TH", "L_SH")],
    ):
        if all(a in movable_slots and b in movable_slots for a, b in swap_pairs):
            sw = dict(best_tree_assign)
            for a, b in swap_pairs:
                sw[a], sw[b] = sw[b], sw[a]
            sc_sw = _movable_tree_cost(sw)
            if all(sw != c[1] for c in candidates):
                candidates.append((float(sc_sw), sw))

    # Evaluate L/R lateral width cue on best tree assignment (and mirror legs if w < 0)
    lr_th = {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": 0}
    lr_sh = {"observable": False, "width_m": 0.0, "snr": 0.0, "n_turn": 0}
    grid_hz = float(r1_r4["meta"]["grid_hz"])

    ref_slot = "HIP" if ("HIP" in best_tree_assign and "HIP" not in pinned_slots) else (
        "CHEST" if "CHEST" in best_tree_assign else ""
    )
    if ref_slot and "HEAD" in opt_present:
        ref_tid = best_tree_assign[ref_slot]
        psi_h_to_ref = _estimate_head_to_ref_psi(ref_slot, best_tree_assign, pair_fit)
        e_right_loc = _compute_ref_right_local(body, ref_tid, psi_h_to_ref, anchor_i0, win_mask, grid_hz)
        if "L_TH" in best_tree_assign and "R_TH" in best_tree_assign:
            lr_th = _estimate_lr_width_irls(
                ref_tid,
                best_tree_assign["L_TH"],
                best_tree_assign["R_TH"],
                pair_fit,
                acc_map,
                K_map,
                ok_map,
                e_right_loc,
            )
        if "L_SH" in best_tree_assign and "R_SH" in best_tree_assign:
            lr_sh = _estimate_lr_width_irls(
                ref_tid,
                best_tree_assign["L_SH"],
                best_tree_assign["R_SH"],
                pair_fit,
                acc_map,
                K_map,
                ok_map,
                e_right_loc,
            )

    # Pick strongest leg L/R evidence (prefer TH, supplement with SH)
    lr_primary = lr_th if lr_th["snr"] >= lr_sh["snr"] else lr_sh
    lr_observable = bool(lr_th["observable"] or lr_sh["observable"])
    lr_snr = float(max(lr_th["snr"], lr_sh["snr"]))
    lr_width_m = float(lr_primary["width_m"])

    # Score candidates adding a calibrated L/R orientation penalty when observable
    def _lr_penalty(assign: dict[str, str]) -> float:
        if not lr_observable:
            return 0.0
        pen = 0.0
        if "L_TH" in assign and "R_TH" in assign and lr_th["observable"]:
            same_dir = (
                assign["L_TH"] == best_tree_assign["L_TH"] and assign["R_TH"] == best_tree_assign["R_TH"]
            )
            swapped_dir = (
                assign["L_TH"] == best_tree_assign["R_TH"] and assign["R_TH"] == best_tree_assign["L_TH"]
            )
            if lr_th["width_m"] < 0 and same_dir:
                pen += 0.35
            elif lr_th["width_m"] > 0 and swapped_dir:
                pen += 0.35
        if "L_SH" in assign and "R_SH" in assign and lr_sh["observable"]:
            same_dir = (
                assign["L_SH"] == best_tree_assign["L_SH"] and assign["R_SH"] == best_tree_assign["R_SH"]
            )
            swapped_dir = (
                assign["L_SH"] == best_tree_assign["R_SH"] and assign["R_SH"] == best_tree_assign["L_SH"]
            )
            if lr_sh["width_m"] < 0 and same_dir:
                pen += 0.25
            elif lr_sh["width_m"] > 0 and swapped_dir:
                pen += 0.25
        return pen

    scored = sorted([(c_val + _lr_penalty(assign), c_val, assign) for c_val, assign in candidates], key=lambda x: x[0])
    best_total, best_tree_cost, best_assign = scored[0]

    # Second distinct assignment and margin
    second_total = scored[1][0] if len(scored) > 1 else best_total
    margin = float(second_total - best_total)

    # Swap cycles among near-tie candidates (within margin <= 0.12 of best)
    near_cycles: list[list[str]] = []
    knee_cross_ambig = False
    for tot, _, assign in scored[1:12]:
        if (tot - best_total) <= 0.12:
            cycs = _find_swap_cycles(best_assign, assign)
            for cyc in cycs:
                if cyc not in near_cycles:
                    near_cycles.append(cyc)
                cset = set(cyc)
                if ("L_TH" in cset and "R_SH" in cset) or ("R_TH" in cset and "L_SH" in cset):
                    knee_cross_ambig = True
    # Also report knee_cross_ambig if low turning SNR (< 15) and legs present
    if not lr_observable and all(s in best_assign for s in ("L_TH", "R_TH", "L_SH", "R_SH")):
        # Check cross-swap tree cost gap directly
        sw_k = dict(best_assign)
        sw_k["L_TH"], sw_k["R_SH"] = sw_k["R_SH"], sw_k["L_TH"]
        c_k = _movable_tree_cost(sw_k)
        if (c_k - best_tree_cost) < 0.15:
            knee_cross_ambig = True

    # Pairwise R^2 matrix over sorted canonical movable slots (for diagnostic visualization)
    n_act = len(movable_slots)
    r2_mat = np.eye(n_act, dtype=np.float64)
    for i in range(n_act):
        for j in range(i + 1, n_act):
            pf = pair_fit.get((movable_slots[i], movable_slots[j]))
            val = float(pf["r2"]) if pf is not None else 0.0
            r2_mat[i, j] = val
            r2_mat[j, i] = val

    # Check if best assignment recovers the input tracker labels (only informative when unshuffled,
    # or verifier checks best_assign[slot] == slot when tracker_slots are original slot names)
    n_exact = sum(1 for s in active_imu_slots if best_assign.get(s) == s)

    return {
        "identified": bool(margin >= 0.01 or len(movable_slots) <= 2),
        "active_slots": active_imu_slots,
        "movable_slots": movable_slots,
        "pinned_slots": pinned_slots,
        "opt_present": opt_present,
        "imu_edges": imu_edges,
        "opt_edges": opt_edges,
        "shuffle_seed": shuffle_seed,
        "perm_slot_to_tracker": best_assign,
        "n_exact_match": int(n_exact),
        "n_active": int(len(active_imu_slots)),
        "exact_accuracy": float(n_exact / max(1, len(active_imu_slots))),
        "best_cost": float(best_total),
        "best_tree_cost": float(best_tree_cost),
        "second_cost": float(second_total),
        "margin": margin,
        "swap_cycles": near_cycles,
        "knee_cross_ambig": bool(knee_cross_ambig),
        "lr_observable": lr_observable,
        "lr_snr": lr_snr,
        "lr_width_m": lr_width_m,
        "lr_th": lr_th,
        "lr_sh": lr_sh,
        "hungarian_perm": hung_perm,
        "r2_matrix": r2_mat,
        "r2_matrix_slots": list(movable_slots),
        "cost_matrix_hungarian": hung_cost,
        "cost_matrix_rows": list(movable_slots),
        "cost_matrix_cols": list(tracker_slots),
    }


def run_blind_autoid_window(
    r1_r4: dict[str, Any],
    *,
    t_win_s: tuple[float, float] | None = None,
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    """Public helper to run blind Auto-ID on a restricted time window (e.g., sagittal-only slice)."""
    return _run_blind_autoid(r1_r4, shuffle_seed=shuffle_seed, t_win_s=t_win_s)


# ---------------------------------------------------------------------------
# Public R5 entry point
# ---------------------------------------------------------------------------
def run_r5_regimes_and_autoid(
    r1_r4: dict[str, Any],
    *,
    run_autoid: bool = True,
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    """Execute Stage R5 on an R1..R4 dict without mutating any R1..R4 arrays."""
    t = r1_r4["t_grid_s"]
    n = len(t)
    strap = r1_r4["copies"]["strap_4_2hz"]

    # 1. HMD scale-free height & kinematics (from geom 40 Hz BW 100 Hz)
    hmd = _compute_hmd_kinematics(r1_r4)

    # 2. Orientation-invariant RMS angular rate across all connected IMUs for StandAnchor
    om_sq = np.zeros(n, dtype=np.float64)
    om_cnt = np.zeros(n, dtype=np.float64)
    for s in IMU_SENSORS:
        e = strap[s]
        if not _is_imu_connected(e):
            continue
        om_w, ok = _compute_omega_world_rad_s(
            np.asarray(e["R_so3"], dtype=np.float64),
            np.asarray(e["chunk_ok"], dtype=bool),
            np.asarray(e["deriv_observed_mask"], dtype=bool),
            t,
        )
        om_sq += np.where(ok, np.sum(om_w * om_w, axis=1), 0.0)
        om_cnt += ok.astype(np.float64)
    imu_om_ok = om_cnt > 0.5
    imu_om_rms_dps = np.where(imu_om_ok, np.degrees(np.sqrt(om_sq / np.maximum(om_cnt, 1.0))), 0.0)

    # 3. Glance-safe StandAnchor
    stand_anchor = _select_stand_anchor(r1_r4, hmd, imu_om_rms_dps, imu_om_ok)

    # 4. Continuous [0, 1] motion regimes
    regimes = _compute_motion_regimes(r1_r4, hmd, stand_anchor)

    # 5. Single-filtered, R4-aware Blind Auto-ID
    auto_id = _run_blind_autoid(
        r1_r4, shuffle_seed=shuffle_seed, anchor_i0=stand_anchor["i0"]
    ) if run_autoid else None

    return {
        "recording_id": r1_r4["meta"]["recording_id"],
        "grid_hz": float(r1_r4["meta"]["grid_hz"]),
        "t_grid_s": t,
        "stand_anchor": stand_anchor,
        "planted_L_w": regimes["planted_L_w"],
        "planted_R_w": regimes["planted_R_w"],
        "walk_swing_w": regimes["walk_swing_w"],
        "quiet_stand_w": regimes["quiet_stand_w"],
        "body_still_w": regimes["body_still_w"],
        "bend_exc_w": regimes["bend_exc_w"],
        "chest_sag_guard_w": regimes["chest_sag_guard_w"],
        "non_seated_w": regimes["non_seated_w"],
        "planted_L_mode": regimes["planted_L_mode"],
        "planted_R_mode": regimes["planted_R_mode"],
        "planted_L_em": regimes["planted_L_em"],
        "planted_R_em": regimes["planted_R_em"],
        "diagnostics": regimes["diagnostics"],
        "auto_id": auto_id,
    }
