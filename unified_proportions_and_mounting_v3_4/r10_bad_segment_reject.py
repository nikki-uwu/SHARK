"""Prototype v3.1 Stage R10: Whole-Body Bad-Segment Rejection & Strap-Slip Detector.

Consumes R1..R7, R8, and optional R9 outputs additively without mutating any upstream
arrays. Fixes all four verified live-v2 (CalibV5Physics.kt) weaknesses:
1. Motion-aware episode-aligned bout segmentation (4..10 bouts, min ~2.5 s) using R5
   quiet/transition signals (body_still_w, quiet_stand_w, walk_swing_w, drop_frac),
   eliminating live v2's blind equal-time cuts and nBouts=2 short-capture lockout.
2. Per-channel unit-variance whitened residual scoring (reads raw_whitened BEFORE
   sqrt(w_bal); zero L/R averaging!), normalized per channel by robust baseline
   median/MAD with time-gap-aware Bartlett lag-2 ACF d_eff and exact scipy chi2 +
   Wilson-Hilferty z-score.
3. Vectorized two-sided CUSUM and split-point GLR mid-session strap-slip detector:
   - Physics-based SVF mounting-yaw error estimator attributed strictly to the
     specific offending sensor by same-sign incident-edge consensus (e.g. R_TH from
     HIP_R_TH + R_TH_R_SH together without blaming HIP or touching L_TH).
   - Per-channel residual-magnitude CUSUM/GLR on 0.5 s blocks to catch persistent
     step glitches on single-edge channels (e.g. ARM_R, ARM_L, R6_KNEE, R2_LEG).
4. Scale-free deep-bend protection using dimensionless R5 drop_frac (0.40 / 0.25 / 0.09
   of y_stand_hmd_m, or chest tilt >= 65 deg), strict channel-isolated masking
   (so R_TH masks LEG_R/KNEE_R/SVF_*R_TH* WITHOUT triggering r8's global ok_lower_base
   loop on LEG_L!), kinematic corroboration for lower-body drops, and at most ONE
   re-solve of only the affected stage(s) preserving calibrated_bones_m.

Pure NumPy/SciPy (MIT/BSD-3-Clause primitives only; no GPL/AGPL code).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import chi2

from r8_body_legs_solve import _rot_y_mat, _rot_y_vec_batch, _so3_exp_dxz, run_r8_body_legs_solve
from r9_arms_solve import run_r9_arms_solve

_EPS = 1e-12
_RAD2DEG = 180.0 / math.pi

# Significance and robustness constants (aligned with CalibV5Physics.kt semantics)
_Z_ALPHA_999 = 3.090232306167813
_LOWER_UNCORR_T_MIN = 6.25
_LOWER_UNCORR_Z_MIN = 5.0

# Scale-free deep-bend thresholds (dimensionless fraction of y_stand_hmd_m)
_DEEP_DROP_FRAC = 0.40
_PROTECT_DROP_FRAC = 0.25
_UPRIGHT_DROP_FRAC = 0.09
_DEEP_TILT_DEG = 65.0

# Physics-based SVF strap-slip consensus thresholds (verified on real captures)
_SLIP_MIN_A2_MPS4 = 0.25
_SLIP_MAX_A2_W_MPS4 = 25.0
_SLIP_CLIP_DEG = 60.0
_SLIP_MIN_STEP_DEG = 5.0
_SLIP_MIN_MEAN_STEP_DEG = 7.0
_SLIP_MIN_WEIGHT_FRAC = 0.10
_SLIP_MIN_EDGE_GLR = 1.5
_SLIP_MIN_SIDE_S = 4.0

# Yaw-invariant gravity-in-PCB (g_pcb) upright pitch/roll strap-slip thresholds
_GPCB_BLOCK_S = 0.50
_GPCB_MIN_STEP_DEG = 7.5
_GPCB_MAX_WITHIN_MED_DEG = 2.5
_GPCB_MIN_SNR = 4.0
_GPCB_MIN_ISOLATION_DEG = 4.5
_GPCB_MIN_STAND_BLOCKS_SIDE = 2
_GPCB_CALM_P95_DEG = 2.2
_GPCB_STAND_MED_TILT_DEG = 18.0
_GPCB_BODY_SLOTS = ("HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH")
_GPCB_CONTRA_MAP: dict[str, str] = {
    "L_TH": "R_TH",
    "R_TH": "L_TH",
    "L_SH": "R_SH",
    "R_SH": "L_SH",
}

# Magnitude CUSUM/GLR step-detector defaults (0.5 s blocks remove 100 Hz ACF)
_MAG_BLOCK_S = 0.50
_MAG_MIN_BLOCKS_SIDE = 6  # >= 3.0 s persistent span on each side
_MAG_MIN_STEP_RATIO = 2.5
_MAG_MIN_GLR_SNR = 3.5

# Channel classification sets
_FLOOR_SENSITIVE_CHANNELS = frozenset({"HEAD", "R1_HEAD", "R2_LEG_L", "R2_LEG_R", "R3_FLOOR_L", "R3_FLOOR_R", "R3_FLOOR_AVG"})
_NON_FLOOR_KIN_PREFIXES = ("R6_KNEE_", "SVF_")
_BODY_SLIP_CANDIDATES = ("HIP", "WAIST", "L_TH", "R_TH", "CHEST")

# Incident channels per attributed leg/thigh/shin sensor (avoids setting raw sensor key
# in r8 segment_mask, which would otherwise mask BOTH legs via ok_lower_base!)
_SENSOR_MASK_KEYS: dict[str, tuple[str, ...]] = {
    "R_TH": ("SVF_HIP_R_TH", "SVF_R_TH_R_SH", "LEG_R", "KNEE_R"),
    "L_TH": ("SVF_HIP_L_TH", "SVF_L_TH_L_SH", "LEG_L", "KNEE_L"),
    "R_SH": ("SVF_R_TH_R_SH", "LEG_R", "KNEE_R"),
    "L_SH": ("SVF_L_TH_L_SH", "LEG_L", "KNEE_L"),
    "HIP": ("SVF_CHEST_HIP", "SVF_WAIST_HIP", "SVF_HIP_L_TH", "SVF_HIP_R_TH"),
    "WAIST": ("SVF_CHEST_WAIST", "SVF_WAIST_HIP"),
    "CHEST": ("SVF_HEAD_CHEST", "SVF_CHEST_WAIST", "SVF_CHEST_HIP"),
}


# ---------------------------------------------------------------------------
# Helpers: Wilson-Hilferty chi2, Bartlett lag-2 ACF, two-sided CUSUM & GLR
# ---------------------------------------------------------------------------
def _wilson_hilferty_chi2_norm(d_eff: float, z_alpha: float = _Z_ALPHA_999) -> float:
    d = max(1.0, float(d_eff))
    a = 2.0 / (9.0 * d)
    t = max(0.0, 1.0 - a + z_alpha * math.sqrt(a))
    return t * t * t


def _chi2_crit_norm(d_eff: float, p: float = 0.999) -> float:
    d = max(1.0, float(d_eff))
    try:
        val = float(chi2.ppf(p, df=d)) / d
        if math.isfinite(val) and val > 0.0:
            return val
    except (ValueError, TypeError, FloatingPointError):
        pass
    return _wilson_hilferty_chi2_norm(d)


def _robust_med_mad(x: np.ndarray) -> tuple[float, float]:
    if x.size == 0:
        return 0.0, 0.0
    med = float(np.median(x))
    mad = 1.4826 * float(np.median(np.abs(x - med)))
    return med, mad


def _vectorized_two_sided_cusum(
    z: np.ndarray,
    k: float,
    h: float,
) -> tuple[float, int, int]:
    """Run vectorized-friendly two-sided Page CUSUM on standardized 1D series z.

    Returns (max_stat, idx_alarm, direction) where direction is +1 (upward shift),
    -1 (downward shift), or 0 (no alarm). Finds the estimated change-point start
    by backtracking to the last zero crossing before the peak.
    """
    n = z.size
    if n < 4:
        return 0.0, 0, 0
    # Compute cumulative sums of (z - k) and (-z - k); reset at running minimum!
    # Exact Page CUSUM identity: S_t = C_t - min_{j <= t} C_j with C_0 = 0.
    cp = np.empty(n + 1, dtype=np.float64)
    cn = np.empty(n + 1, dtype=np.float64)
    cp[0] = 0.0
    cn[0] = 0.0
    np.cumsum(z - k, out=cp[1:])
    np.cumsum(-z - k, out=cn[1:])
    mp = np.minimum.accumulate(cp)
    mn = np.minimum.accumulate(cn)
    sp = cp[1:] - mp[:-1]
    sn = cn[1:] - mn[:-1]
    max_p = float(np.max(sp))
    max_n = float(np.max(sn))
    if max_p >= max_n:
        if max_p < h:
            return max_p, 0, 0
        pk = int(np.argmax(sp))
        # Change-point start is the argmin index of cp up to pk
        cp_idx = int(np.argmin(cp[:pk + 1]))
        return max_p, cp_idx, +1
    else:
        if max_n < h:
            return max_n, 0, 0
        pk = int(np.argmax(sn))
        cn_idx = int(np.argmin(cn[:pk + 1]))
        return max_n, cn_idx, -1


def _build_motion_aware_bouts(
    t_grid: np.ndarray,
    r5: dict[str, Any],
    *,
    n_bouts_min: int,
    n_bouts_max: int,
    min_bout_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Place bout boundaries inside R5 low-motion transitions (4..10 bouts, >= min_bout_s).

    Returns (bout_edges_s (K+1,), interior_boundaries_s (K-1,)).
    """
    t0 = float(t_grid[0])
    t1 = float(t_grid[-1])
    dur = max(0.0, t1 - t0)
    n = t_grid.size
    if dur <= max(1.0, 2.0 * min_bout_s) or n < 20:
        return np.array([t0, t1], dtype=np.float64), np.zeros(0, dtype=np.float64)

    dt = float(np.median(np.diff(t_grid))) if n > 1 else 0.01
    max_by_len = max(2, int(dur // max(min_bout_s, 0.5)))
    # Choose ~7-8 s nominal bouts on long captures, while ensuring >= n_bouts_min on 25-35 s clips
    nom_bouts = max(int(n_bouts_min), int(round(dur / 10.0)))
    k_bouts = int(np.clip(min(nom_bouts, max_by_len), 2, int(n_bouts_max)))
    if k_bouts < 2:
        return np.array([t0, t1], dtype=np.float64), np.zeros(0, dtype=np.float64)

    # Low-motion transition affinity from R5 continuous regimes
    still = np.clip(np.asarray(r5.get("body_still_w", np.ones(n)), dtype=np.float64), 0.0, 1.0)
    quiet = np.clip(np.asarray(r5.get("quiet_stand_w", np.zeros(n)), dtype=np.float64), 0.0, 1.0)
    swing = np.clip(np.asarray(r5.get("walk_swing_w", np.zeros(n)), dtype=np.float64), 0.0, 1.0)
    drop_f = np.asarray(r5.get("diagnostics", {}).get("drop_frac", np.zeros(n)), dtype=np.float64)
    drop_f = np.where(np.isfinite(drop_f), np.clip(drop_f, 0.0, 1.5), 0.0)
    d_drop = np.abs(np.gradient(drop_f, max(dt, 1e-4)))

    raw_aff = (
        0.45 * still
        + 0.35 * quiet
        + 0.20 * (1.0 - swing)
        - 0.30 * np.clip(drop_f / max(_DEEP_DROP_FRAC, 0.1), 0.0, 1.5)
        - 0.25 * np.clip(d_drop, 0.0, 2.0)
    )
    sigma_samp = max(1.0, 0.35 / max(dt, 1e-4))
    aff = gaussian_filter1d(raw_aff, sigma=sigma_samp, mode="nearest")

    nominal_span = dur / k_bouts
    slack = 0.35 * nominal_span
    boundaries = np.empty(k_bouts - 1, dtype=np.float64)
    prev_t = t0
    for j in range(1, k_bouts):
        t_ideal = t0 + j * nominal_span
        t_lo = max(prev_t + min_bout_s, t_ideal - slack)
        t_hi = min(t1 - (k_bouts - j) * min_bout_s, t_ideal + slack)
        if t_hi <= t_lo + 1e-6:
            boundaries[j - 1] = float(np.clip(t_ideal, prev_t + 0.5 * min_bout_s, t1 - 0.5 * min_bout_s))
        else:
            i_lo = int(np.searchsorted(t_grid, t_lo, side="left"))
            i_hi = int(np.searchsorted(t_grid, t_hi, side="right"))
            i_hi = max(i_lo + 1, min(i_hi, n))
            i_best = i_lo + int(np.argmax(aff[i_lo:i_hi]))
            boundaries[j - 1] = float(t_grid[i_best])
        prev_t = boundaries[j - 1]

    edges = np.concatenate(([t0], boundaries, [t1]))
    return edges, boundaries


def _assign_bouts(t_s: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    if boundaries.size == 0 or t_s.size == 0:
        return np.zeros(t_s.size, dtype=np.int64)
    return np.searchsorted(boundaries, t_s, side="right").astype(np.int64)


def _compute_bout_deep_stats(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    boundaries: np.ndarray,
    n_bouts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dimensionless max drop_frac and max chest tilt (deg) per bout."""
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    b_ids = _assign_bouts(t_grid, boundaries)
    drop_f = np.asarray(pipe["r5"]["diagnostics"].get("drop_frac", np.zeros(len(t_grid))), dtype=np.float64)
    drop_f = np.where(np.isfinite(drop_f), np.clip(drop_f, -0.5, 2.0), 0.0)

    tilt_deg = np.zeros(len(t_grid), dtype=np.float64)
    geom = pipe["copies"]["geom"]
    if "CHEST" in geom and "CHEST" in r8_out.get("state_meta", {}).get("R_stand", {}):
        R_ch = np.asarray(geom["CHEST"]["R_so3"], dtype=np.float64)
        R_st = np.asarray(r8_out["state_meta"]["R_stand"]["CHEST"], dtype=np.float64)
        if (
            "CHEST" in r8_out.get("phi_rad", {})
            and "CHEST" in r8_out.get("dy_rad", {})
            and "CHEST" in r8_out.get("dxz_rad", {})
            and "psi_body0_rad" in r8_out
        ):
            psi0 = float(r8_out["psi_body0_rad"])
            phi_ch = float(r8_out["phi_rad"]["CHEST"])
            dy_ch = float(r8_out["dy_rad"]["CHEST"])
            dx_ch, dz_ch = [float(v) for v in r8_out["dxz_rad"]["CHEST"]]
            r_right_ch = _rot_y_mat(psi0 + dy_ch - phi_ch) @ _so3_exp_dxz(dx_ch, dz_ch)
            u_seg_y_raw = R_st.T @ r_right_ch[:, 1]
        else:
            u_seg_y_raw = R_st[:, 1]
        cy = np.clip(R_ch[:, 1, :] @ u_seg_y_raw, -1.0, 1.0)
        tilt_deg = np.degrees(np.arccos(cy))

    max_drop = np.zeros(n_bouts, dtype=np.float64)
    max_tilt = np.zeros(n_bouts, dtype=np.float64)
    for b in range(n_bouts):
        sel = b_ids == b
        if np.any(sel):
            max_drop[b] = float(np.max(drop_f[sel]))
            max_tilt[b] = float(np.max(tilt_deg[sel]))
    deep_prot = (max_drop >= _DEEP_DROP_FRAC) | (max_tilt >= _DEEP_TILT_DEG)
    return max_drop, max_tilt, deep_prot


# ---------------------------------------------------------------------------
# Per-channel unit-variance whitened bout scoring (Bartlett lag-2 ACF + chi2)
# ---------------------------------------------------------------------------
def _channel_flags(ch_name: str) -> dict[str, Any]:
    is_arm = ch_name.startswith("ARM_")
    arm_side = None
    if is_arm:
        parts = ch_name.split("_")
        if len(parts) >= 2 and parts[1] in ("L", "R"):
            arm_side = parts[1]
    is_floor_sens = ch_name in _FLOOR_SENSITIVE_CHANNELS
    is_non_floor_kin = ch_name.startswith(_NON_FLOOR_KIN_PREFIXES)
    # Channel-specific absolute RMS floor prevents low-scale clean dynamic channels
    # (SVF ~ 0.13, R6 ~ 0.35, ARM_CHA ~ 0.15) from false-firing on normal movement bursts.
    if ch_name.startswith("SVF_") or ch_name.endswith("_CHA"):
        abs_floor = 0.75
        mad_rel_floor = 0.35
    elif ch_name.startswith("R6_KNEE_") or ch_name.endswith("_CARRY"):
        abs_floor = 1.20
        mad_rel_floor = 0.30
    else:
        abs_floor = 1.80
        mad_rel_floor = 0.25
    # Determine side for lower-body corroboration isolation
    side = None
    if ch_name.endswith("_L") or "_L_" in ch_name or "L_TH" in ch_name or "L_SH" in ch_name:
        side = "L"
    elif ch_name.endswith("_R") or "_R_" in ch_name or "R_TH" in ch_name or "R_SH" in ch_name:
        side = "R"
    # Mask key used in r8 / r9 segment_mask (strictly channel-isolated!)
    if ch_name == "R1_HEAD":
        mask_key = "HEAD"
    elif ch_name in ("R2_LEG_L", "R3_FLOOR_L"):
        mask_key = "LEG_L"
    elif ch_name in ("R2_LEG_R", "R3_FLOOR_R"):
        mask_key = "LEG_R"
    elif ch_name in ("R6_KNEE_L", "R6_KNEE_R"):
        mask_key = f"KNEE_{side}"
    elif ch_name.startswith("SVF_"):
        mask_key = ch_name
    elif is_arm and arm_side is not None:
        mask_key = f"ARM_{arm_side}"
    else:
        mask_key = ch_name
    return {
        "is_arm": is_arm,
        "arm_side": arm_side,
        "is_floor_sensitive": is_floor_sens,
        "is_non_floor_kinematic": is_non_floor_kin,
        "abs_floor": abs_floor,
        "mad_rel_floor": mad_rel_floor,
        "side": side,
        "mask_key": mask_key,
    }


def _score_channel_bouts(
    ch_name: str,
    ch_data: dict[str, Any],
    boundaries: np.ndarray,
    n_bouts: int,
) -> dict[str, Any]:
    """Score one channel's raw_whitened residuals independently across bouts."""
    rw_raw = np.asarray(ch_data["raw_whitened"], dtype=np.float64)
    wb = np.asarray(ch_data["w_bal"], dtype=np.float64)
    ts = np.asarray(ch_data["t_s"], dtype=np.float64)
    rw = rw_raw[:, None] if rw_raw.ndim == 1 else rw_raw
    dim = rw.shape[1]
    flags = _channel_flags(ch_name)

    finite_row = np.all(np.isfinite(rw), axis=1) & np.isfinite(wb) & np.isfinite(ts)
    mag2 = np.sum(rw * rw, axis=1) / max(dim, 1)
    act_global = finite_row & (wb > 1e-12) & (mag2 > 1e-24)

    bout_ids = _assign_bouts(ts, boundaries)
    rms = np.zeros(n_bouts, dtype=np.float64)
    g_ac = np.ones(n_bouts, dtype=np.float64)
    d_eff = np.zeros(n_bouts, dtype=np.float64)
    n_act = np.zeros(n_bouts, dtype=np.int64)
    has_data = np.zeros(n_bouts, dtype=bool)
    wh_crit = np.zeros(n_bouts, dtype=np.float64)
    chi2_crit = np.zeros(n_bouts, dtype=np.float64)

    for b in range(n_bouts):
        sel = np.where(act_global & (bout_ids == b))[0]
        if sel.size < 5:
            continue
        t_b = ts[sel]
        if t_b.size > 1 and np.any(t_b[1:] < t_b[:-1]):
            order = np.argsort(t_b)
            sel = sel[order]
            t_b = t_b[order]
        r_b = rw[sel]
        mean_sq = float(np.mean(r_b * r_b))
        if not math.isfinite(mean_sq) or mean_sq <= 1e-24:
            continue
        n_vals = int(r_b.size)
        dts = np.diff(t_b)
        pos_dts = dts[(dts > 1e-6) & np.isfinite(dts)]
        dt_cap = 2.5 * float(np.median(pos_dts)) if pos_dts.size > 0 else 0.0
        r1 = 0.0
        r2 = 0.0
        if dt_cap > 0.0 and t_b.size >= 3:
            ok1 = (dts > 0.0) & (dts <= dt_cap)
            if np.any(ok1):
                c1 = float(np.mean(r_b[1:][ok1] * r_b[:-1][ok1]))
                r1 = float(np.clip(c1 / mean_sq, 0.0, 0.99))
            ok2 = ok1[1:] & ok1[:-1]
            if np.any(ok2):
                c2 = float(np.mean(r_b[2:][ok2] * r_b[:-2][ok2]))
                r2 = float(np.clip(c2 / mean_sq, 0.0, 0.99))
        g_b = max(1.0, 1.0 + 2.0 * ((2.0 / 3.0) * r1 + (1.0 / 3.0) * r2))
        d_b = max(1.0, n_vals / g_b)
        has_data[b] = True
        n_act[b] = n_vals
        rms[b] = math.sqrt(mean_sq)
        g_ac[b] = g_b
        d_eff[b] = d_b
        wh_crit[b] = _wilson_hilferty_chi2_norm(d_b)
        chi2_crit[b] = _chi2_crit_norm(d_b, p=0.999)

    valid_rms = rms[has_data]
    med_rms, mad_rms = _robust_med_mad(valid_rms)
    # Per-channel robust baseline scale eliminates raw-sigma mismatch (e.g. R3 vs SVF)
    s_base = max(med_rms, 0.15)
    t_stat = np.where(has_data, (rms / s_base) ** 2, 0.0)
    mad_denom = max(mad_rms, flags["mad_rel_floor"] * s_base, 0.15)
    z_score = np.where(has_data, (rms - med_rms) / mad_denom, 0.0)

    return {
        "channel": ch_name,
        **flags,
        "has_data": has_data,
        "n_act": n_act,
        "rms": rms,
        "med_rms": med_rms,
        "mad_rms": mad_rms,
        "s_base": s_base,
        "g_ac": g_ac,
        "d_eff": d_eff,
        "t_stat": t_stat,
        "wh_crit_norm": wh_crit,
        "chi2_crit_norm": chi2_crit,
        "z_score": z_score,
        "bout_ids": bout_ids,
    }


def _select_bout_rejections(
    scores: list[dict[str, Any]],
    n_bouts: int,
    max_drop: np.ndarray,
    deep_prot: np.ndarray,
    *,
    z_score_min: float,
    z_deep_override: float,
) -> dict[str, Any]:
    """Apply scale-free deep-bend protection, clean-bout guards & kinematic corroboration."""
    n_g = len(scores)
    rejected = np.zeros((n_g, n_bouts), dtype=bool)
    cand_fail = np.zeros((n_g, n_bouts), dtype=bool)

    # Catastrophic non-floor kinematic failure per (side_or_body, bout) can override deep protection
    cat_nf_global = np.zeros(n_bouts, dtype=bool)
    cat_nf_side = {"L": np.zeros(n_bouts, dtype=bool), "R": np.zeros(n_bouts, dtype=bool)}
    nf_fail_side = {"L": np.zeros(n_bouts, dtype=bool), "R": np.zeros(n_bouts, dtype=bool)}
    nf_fail_any = np.zeros(n_bouts, dtype=bool)

    for g, sc in enumerate(scores):
        if not sc["is_non_floor_kinematic"] or sc["is_arm"]:
            continue
        for b in range(n_bouts):
            if not sc["has_data"][b]:
                continue
            if sc["z_score"][b] > z_deep_override and sc["t_stat"][b] > 3.0 * sc["chi2_crit_norm"][b] and sc["rms"][b] > sc["abs_floor"]:
                cat_nf_global[b] = True
                if sc["side"] in ("L", "R"):
                    cat_nf_side[sc["side"]][b] = True

    for g, sc in enumerate(scores):
        for b in range(n_bouts):
            if not sc["has_data"][b]:
                continue
            std_trig = (
                sc["t_stat"][b] > sc["chi2_crit_norm"][b]
                and sc["z_score"][b] > z_score_min
                and sc["rms"][b] > sc["abs_floor"]
            )
            ext_trig = (
                sc["rms"][b] > 4.0 * max(sc["med_rms"], 0.25)
                and sc["rms"][b] > 1.5 * sc["abs_floor"]
                and sc["t_stat"][b] > 2.5 * sc["chi2_crit_norm"][b]
            )
            if not (std_trig or ext_trig):
                continue
            if deep_prot[b] and sc["is_floor_sensitive"]:
                side = sc["side"]
                override_ok = cat_nf_side[side][b] if side in ("L", "R") else cat_nf_global[b]
                if not override_ok:
                    continue
            cand_fail[g, b] = True
            if sc["is_non_floor_kinematic"] and not sc["is_arm"]:
                nf_fail_any[b] = True
                if sc["side"] in ("L", "R"):
                    nf_fail_side[sc["side"]][b] = True

    clean_count = np.array([int(np.sum(sc["has_data"])) for sc in scores], dtype=np.int64)
    cands: list[tuple[float, int, int]] = []
    for g, sc in enumerate(scores):
        for b in range(n_bouts):
            if not cand_fail[g, b]:
                continue
            corr_bonus = 10.0 if (not sc["is_arm"] and nf_fail_any[b]) else 0.0
            prio = float(sc["z_score"][b] + sc["t_stat"][b] / max(sc["chi2_crit_norm"][b], 1e-6) + corr_bonus)
            cands.append((prio, g, b))
    cands.sort(key=lambda item: item[0], reverse=True)

    rejected_bouts: list[dict[str, Any]] = []
    r8_rej = False
    r9_rej = False
    for _prio, g, b in cands:
        sc = scores[g]
        # Guard 1: never leave fewer than 2 clean bouts for this channel
        if clean_count[g] <= 2:
            continue
        # Guard 2: for floor-sensitive channels, preserve >= 1 deep bout (drop_frac >= 0.25)
        if sc["is_floor_sensitive"] and max_drop[b] >= _PROTECT_DROP_FRAC:
            other_deep = any(
                ob != b and sc["has_data"][ob] and not rejected[g, ob] and max_drop[ob] >= _PROTECT_DROP_FRAC
                for ob in range(n_bouts)
            )
            if not other_deep:
                continue
        # Guard 3: lower-body floor-sensitive channels require kinematic corroboration
        # (same-side R6_KNEE or incident SVF channel also flagged on this bout) so
        # single-channel floor/chair/foot-lift transients never trigger false drops.
        if sc["channel"].startswith("R2_LEG_") or sc["channel"].startswith("R3_FLOOR_"):
            side = sc["side"]
            kin_corr = bool(nf_fail_side[side][b]) if side in ("L", "R") else bool(nf_fail_any[b])
            if not kin_corr:
                continue
            if max_drop[b] < _UPRIGHT_DROP_FRAC:
                other_up = sum(
                    1 for ob in range(n_bouts)
                    if ob != b and sc["has_data"][ob] and not rejected[g, ob] and max_drop[ob] < _UPRIGHT_DROP_FRAC
                )
                if other_up < 2:
                    continue
        rejected[g, b] = True
        clean_count[g] -= 1
        if sc["is_arm"]:
            r9_rej = True
        else:
            r8_rej = True
        rejected_bouts.append({
            "channel": sc["channel"],
            "mask_key": sc["mask_key"],
            "bout_idx": int(b),
            "rms": float(sc["rms"][b]),
            "med_rms": float(sc["med_rms"]),
            "t_stat": float(sc["t_stat"][b]),
            "chi2_crit_norm": float(sc["chi2_crit_norm"][b]),
            "z_score": float(sc["z_score"][b]),
            "d_eff": float(sc["d_eff"][b]),
            "g_ac": float(sc["g_ac"][b]),
            "deep_override": bool(deep_prot[b]),
        })

    return {
        "rejected": rejected,
        "rejected_bouts": rejected_bouts,
        "r8_rejected": r8_rej,
        "r9_rejected": r9_rej,
    }


# ---------------------------------------------------------------------------
# Mid-session strap-slip CUSUM / split-point GLR detectors
# ---------------------------------------------------------------------------
def _extract_edge_yaw_series(
    r8_out: dict[str, Any],
    edge_p: str,
    edge_c: str,
    target_sensor: str,
    *,
    cusum_k: float,
    cusum_h: float,
) -> dict[str, Any] | None:
    """Extract instantaneous signed mounting-yaw error dphi_s(t) on one SVF edge.

    For residual e = ap_w - ac_w, a yaw slip dphi_s on sensor s shifts its dynamic
    horizontal acceleration by dphi_s * (y_hat x a_s). Projecting e onto the tangent
    vector gives signed dphi_s(t) across dynamic frames.
    """
    ch_name = f"SVF_{edge_p}_{edge_c}"
    channels = r8_out.get("residuals", {}).get("channels", {})
    meta = r8_out.get("state_meta", {})
    ctx = meta.get("ctx")
    if ch_name not in channels or ctx is None or target_sensor not in ctx.get("slot_idx", {}):
        return None
    if (edge_p, edge_c) not in ctx["idx_map"]["u_slices"]:
        return None

    ch = channels[ch_name]
    rw = np.asarray(ch["raw_whitened"], dtype=np.float64) * float(ch["sigma"])
    wb = np.asarray(ch["w_bal"], dtype=np.float64)
    ts = np.asarray(ch["t_s"], dtype=np.float64)
    x = np.asarray(r8_out["state_vector"], dtype=np.float64)
    im = ctx["idx_map"]

    i_s = ctx["slot_idx"][target_sensor]
    us, ue = im["u_slices"][(edge_p, edge_c)]
    u_b = x[us:us + 3] if edge_p == target_sensor else (x[us:ue] if edge_p == "HEAD" else x[us + 3:ue])
    psi0 = float(x[im["psi0"]])
    phi = float(x[im["phi_start"] + i_s])
    dy = float(x[im["dy_start"] + i_s])
    dx = float(x[im["dxz_start"] + 2 * i_s])
    dz = float(x[im["dxz_start"] + 2 * i_s + 1])
    rr = _rot_y_mat(psi0 + dy - phi) @ _so3_exp_dxz(dx, dz)
    n_fk = int(ctx["n_free_k"])
    if n_fk > 0:
        b0 = im["drift_start"] + i_s * n_fk
        dpsi = ctx["b_S"] @ x[b0:b0 + n_fk]
    else:
        dpsi = np.zeros(ts.size, dtype=np.float64)
    ang = phi - dpsi
    a_rt = ctx["a_S"][target_sensor] + ctx["kt_S"][target_sensor] @ (rr @ u_b)
    a_w = _rot_y_vec_batch(ang, a_rt)

    sgn = +1.0 if edge_p == target_sensor else -1.0
    tan = np.column_stack([a_w[:, 2], np.zeros(ts.size, dtype=np.float64), -a_w[:, 0]])
    a2 = tan[:, 0] * tan[:, 0] + tan[:, 2] * tan[:, 2]
    act = (wb > 1e-12) & (a2 > _SLIP_MIN_A2_MPS4) & np.all(np.isfinite(rw), axis=1) & np.isfinite(a2)
    if int(np.sum(act)) < 50:
        return None

    a2_act = a2[act]
    w_d = np.minimum(a2_act, _SLIP_MAX_A2_W_MPS4)
    t_d = ts[act]
    # Add back only the NON-LINEAR component of the sensor's drift spline (+dpsi_nl),
    # removing linear constant-rate gyro drift so smooth ~0.06 deg/s drift (e.g.
    # user2_235908 HIP -9.7 deg / 160 s) never triggers a false step while a sudden
    # mid-session strap slip absorbed into drift (ang = phi - dpsi) is reconstructed.
    dpsi_act = dpsi[act]
    if t_d.size >= 4 and (float(t_d[-1]) - float(t_d[0])) > 1e-3:
        tc_lin = t_d - float(np.mean(t_d))
        denom_lin = float(np.dot(tc_lin, tc_lin))
        slope_lin = float(np.dot(tc_lin, dpsi_act - float(np.mean(dpsi_act)))) / max(denom_lin, 1e-12)
        # Clamp removed slope to physical gyro drift ceiling (0.07 deg/s) so a genuine
        # rapid mid-session strap slip absorbed into drift (e.g. 12 deg / 100 s) is NOT
        # erased, while smooth BNO085 drift (<= 0.06 deg/s) cancels cleanly.
        max_slope = 0.07 * (math.pi / 180.0)
        slope_lin = float(np.clip(slope_lin, -max_slope, max_slope))
        dpsi_nl = dpsi_act - (float(np.mean(dpsi_act)) + slope_lin * tc_lin)
    else:
        dpsi_nl = np.zeros_like(dpsi_act)
    dphi_raw = np.degrees(sgn * np.sum(rw[act] * tan[act], axis=1) / a2_act) + np.degrees(dpsi_nl)
    dphi_deg = np.clip(dphi_raw, -_SLIP_CLIP_DEG, _SLIP_CLIP_DEG)
    tot_w = float(np.sum(w_d))
    if tot_w <= 1e-9:
        return None

    # Block-level two-sided CUSUM (0.5 s weighted blocks remove 100 Hz ACF)
    t_start = float(t_d[0])
    n_blk = max(4, int(math.ceil((float(t_d[-1]) - t_start) / _MAG_BLOCK_S)))
    b_idx = np.clip(((t_d - t_start) / _MAG_BLOCK_S).astype(np.int64), 0, n_blk - 1)
    bw = np.bincount(b_idx, weights=w_d, minlength=n_blk)
    bwx = np.bincount(b_idx, weights=w_d * dphi_deg, minlength=n_blk)
    good_b = bw > 0.5
    cusum_stat = 0.0
    if int(np.sum(good_b)) >= 4:
        b_vals = bwx[good_b] / bw[good_b]
        med_b, mad_b = _robust_med_mad(b_vals)
        z_b = (b_vals - med_b) / max(mad_b, 3.0)
        cusum_stat, _ci, _cdir = _vectorized_two_sided_cusum(z_b, k=cusum_k, h=cusum_h)

    cw = np.concatenate(([0.0], np.cumsum(w_d)))
    cwx = np.concatenate(([0.0], np.cumsum(w_d * dphi_deg)))
    cwx2 = np.concatenate(([0.0], np.cumsum(w_d * dphi_deg * dphi_deg)))
    return {
        "edge": ch_name,
        "sensor": target_sensor,
        "t_d": t_d,
        "cw": cw,
        "cwx": cwx,
        "cwx2": cwx2,
        "tot_w": tot_w,
        "cusum_stat": float(cusum_stat),
        "n_dyn": int(np.sum(act)),
    }


def _detect_svf_strap_slips(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    *,
    cusum_k: float,
    cusum_h: float,
) -> list[dict[str, Any]]:
    """Detect mid-session physical strap slips via common-time incident-edge consensus.

    A physical slip on sensor s occurs at one timestamp t_slip, shifting ALL incident
    SVF edges in the SAME sign at that exact t_slip (e.g. R_TH shifts both HIP_R_TH
    and R_TH_R_SH together at t_slip, leaving CHEST_HIP and L_TH_L_SH unaffected).
    """
    svf_edges = list(r8_out.get("svf_edges", []))
    if not svf_edges:
        return []
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    t_start = float(t_grid[0])
    t_end = float(t_grid[-1])
    if (t_end - t_start) <= 2.0 * _SLIP_MIN_SIDE_S + 2.0:
        return []

    t_cands = np.linspace(t_start + _SLIP_MIN_SIDE_S, t_end - _SLIP_MIN_SIDE_S, 200)
    candidates: list[dict[str, Any]] = []
    for s in _BODY_SLIP_CANDIDATES:
        inc_edges = [(ep, ec) for (ep, ec) in svf_edges if s in (ep, ec) and ep != "HEAD"]
        if len(inc_edges) < 2:
            continue
        series_list = []
        for ep, ec in inc_edges:
            se = _extract_edge_yaw_series(r8_out, ep, ec, s, cusum_k=cusum_k, cusum_h=cusum_h)
            if se is None:
                series_list = []
                break
            series_list.append(se)
        # Require ALL non-HEAD incident edges present & evaluated (prevents blaming HIP
        # when CHEST_HIP is flat/unexcited!)
        if len(series_list) < len(inc_edges):
            continue

        # Vectorized evaluation of every incident edge at the EXACT common timestamps t_cands
        n_e = len(series_list)
        diffs = np.empty((n_e, t_cands.size), dtype=np.float64)
        glrs = np.empty((n_e, t_cands.size), dtype=np.float64)
        valid_mask = np.ones(t_cands.size, dtype=bool)
        for ei, se in enumerate(series_list):
            ks = np.searchsorted(se["t_d"], t_cands, side="left")
            w1 = se["cw"][ks]
            w2 = se["tot_w"] - w1
            ok_e = (w1 >= _SLIP_MIN_WEIGHT_FRAC * se["tot_w"]) & (w2 >= _SLIP_MIN_WEIGHT_FRAC * se["tot_w"])
            valid_mask &= ok_e
            w1_s = np.maximum(w1, 1e-9)
            w2_s = np.maximum(w2, 1e-9)
            mu1 = se["cwx"][ks] / w1_s
            mu2 = (se["cwx"][-1] - se["cwx"][ks]) / w2_s
            d = mu2 - mu1
            diffs[ei] = d
            var_s = np.maximum(
                ((se["cwx2"][ks] - se["cwx"][ks] ** 2 / w1_s)
                 + ((se["cwx2"][-1] - se["cwx2"][ks]) - (se["cwx"][-1] - se["cwx"][ks]) ** 2 / w2_s)) / se["tot_w"],
                1.0,
            )
            glrs[ei] = (w1 * w2 / se["tot_w"]) * (d * d) / (var_s * 100.0)

        same_pos = np.all(diffs > 0.0, axis=0)
        same_neg = np.all(diffs < 0.0, axis=0)
        ok_t = valid_mask & (same_pos | same_neg)
        if not np.any(ok_t):
            continue
        min_abs = np.where(ok_t, np.min(np.abs(diffs), axis=0), 0.0)
        min_glr_arr = np.where(ok_t, np.min(glrs, axis=0), 0.0)
        sum_glr_arr = np.where(ok_t, np.sum(glrs, axis=0), 0.0)
        step_ok = ok_t & (min_abs >= _SLIP_MIN_STEP_DEG)
        if not np.any(step_ok):
            continue
        score_arr = np.where(step_ok, min_glr_arr + 0.05 * sum_glr_arr, -1.0)
        j_best = int(np.argmax(score_arr))
        min_step = float(min_abs[j_best])
        w_arr = np.array([se["tot_w"] for se in series_list], dtype=np.float64)
        mean_step = float(np.sum(diffs[:, j_best] * w_arr) / np.sum(w_arr))
        min_glr = float(min_glr_arr[j_best])
        max_glr = float(np.max(glrs[:, j_best]))
        max_cusum = float(max(se["cusum_stat"] for se in series_list))
        if (
            min_step < _SLIP_MIN_STEP_DEG
            or abs(mean_step) < _SLIP_MIN_MEAN_STEP_DEG
            or min_glr < _SLIP_MIN_EDGE_GLR
            or max_cusum < cusum_h
        ):
            continue

        t_slip = float(t_cands[j_best])
        pre_dur = t_slip - t_start
        post_dur = t_end - t_slip
        mask_side = "pre" if pre_dur < post_dur else "post"

        candidates.append({
            "kind": "svf_strap_slip",
            "sensor": s,
            "t_s": t_slip,
            "t_slip_s": t_slip,
            "t_edges_s": [round(t_slip, 2)] * n_e,
            "step_deg": mean_step,
            "min_edge_step_deg": min_step,
            "direction": "pos" if mean_step >= 0.0 else "neg",
            "min_glr": min_glr,
            "glr_score": max_glr,
            "cusum_stat": max_cusum,
            "mask_side": mask_side,
            "mask_keys": list(_SENSOR_MASK_KEYS.get(s, ())),
            "edges": [se["edge"] for se in series_list],
            "edge_details": [
                {
                    "edge": se["edge"],
                    "step_deg": float(diffs[ei, j_best]),
                    "glr_score": float(glrs[ei, j_best]),
                    "cusum_stat": float(se["cusum_stat"]),
                    "n_dyn": int(se["n_dyn"]),
                }
                for ei, se in enumerate(series_list)
            ],
        })

    if not candidates:
        return []
    candidates.sort(
        key=lambda c: (c["min_glr"], c["glr_score"], c["min_edge_step_deg"]),
        reverse=True,
    )
    accepted: list[dict[str, Any]] = []
    used_edges: set[str] = set()
    for c in candidates:
        if any(ed in used_edges for ed in c["edges"]):
            continue
        accepted.append(c)
        used_edges.update(c["edges"])
    return accepted


def _detect_gpcb_strap_slips(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    *,
    min_step_deg: float = _GPCB_MIN_STEP_DEG,
    max_within_med_deg: float = _GPCB_MAX_WITHIN_MED_DEG,
    min_snr: float = _GPCB_MIN_SNR,
    min_isolation_deg: float = _GPCB_MIN_ISOLATION_DEG,
    min_stand_blocks_side: int = _GPCB_MIN_STAND_BLOCKS_SIDE,
) -> list[dict[str, Any]]:
    """Detect mid-session pitch/roll physical strap slips via yaw-invariant g_pcb(t).

    Evaluates g_pcb(t) = R_so3[:, 1, :] across calm upright 0.5 s stand blocks so deep
    squats, bends, sitting, and lying never fire. Requires simultaneous isolation against
    both the median of other body IMUs and the contralateral limb IMU, and masks the side
    opposite R5 stand_anchor t0_s using per-side channel keys (never raw sensor keys!).
    """
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n = t_grid.size
    geom = pipe.get("copies", {}).get("geom", {})
    r5 = pipe.get("r5", {})
    active_imus = [
        s for s in r8_out.get("active_imus", [])
        if s in _GPCB_BODY_SLOTS and s in geom and "R_so3" in geom[s]
    ]
    if n < 100 or len(active_imus) < 4:
        return []

    t_start = float(t_grid[0])
    t_end = float(t_grid[-1])
    dur = max(0.0, t_end - t_start)
    t0_stand = float(r5.get("stand_anchor", {}).get("t0_s", 0.5 * (t_start + t_end)))

    still = np.asarray(r5.get("body_still_w", np.zeros(n)), dtype=np.float64)
    non_seat = np.asarray(r5.get("non_seated_w", np.ones(n)), dtype=np.float64)
    drop_f = np.asarray(r5.get("diagnostics", {}).get("drop_frac", np.zeros(n)), dtype=np.float64)
    drop_f = np.where(np.isfinite(drop_f), drop_f, 1.0)

    R_stand = r8_out.get("state_meta", {}).get("R_stand", {})
    g_map: dict[str, np.ndarray] = {}
    up_ok = np.ones(n, dtype=bool)
    tilts_vs_stand: list[np.ndarray] = []
    for s in active_imus:
        R_s = np.asarray(geom[s]["R_so3"], dtype=np.float64)
        fin = np.all(np.isfinite(R_s), axis=(1, 2))
        g_s = R_s[:, 1, :]
        g_map[s] = g_s
        up_ok &= fin
        if s in R_stand:
            g0 = np.asarray(R_stand[s], dtype=np.float64)[1, :]
            g0n = float(np.linalg.norm(g0))
            if g0n > 0.5:
                c_ang = np.clip(g_s @ (g0 / g0n), -1.0, 1.0)
                tilts_vs_stand.append(np.degrees(np.arccos(c_ang)))

    if tilts_vs_stand:
        med_tilt = np.median(np.vstack(tilts_vs_stand), axis=0)
        up_ok &= (med_tilt < _GPCB_STAND_MED_TILT_DEG)

    stand_frame = (
        up_ok
        & (still >= 0.55)
        & (non_seat >= 0.80)
        & (np.abs(drop_f) <= 0.07)
    )

    dt_med = float(np.median(np.diff(t_grid))) if n > 1 else 0.01
    min_blk_frames = max(5, int(round(0.25 / max(dt_med, 1e-4))))
    n_blk = int(math.floor(dur / _GPCB_BLOCK_S))
    if n_blk < 2 * min_stand_blocks_side:
        return []

    b_t0: list[float] = []
    b_t1: list[float] = []
    b_g: dict[str, list[np.ndarray]] = {s: [] for s in active_imus}
    for bi in range(n_blk):
        ts0 = t_start + bi * _GPCB_BLOCK_S
        ts1 = ts0 + _GPCB_BLOCK_S
        m = (t_grid >= ts0) & (t_grid < ts1) & stand_frame
        if int(np.sum(m)) < min_blk_frames:
            continue
        calm = True
        gs_cur: dict[str, np.ndarray] = {}
        for s in active_imus:
            g_seg = g_map[s][m]
            gm = np.mean(g_seg, axis=0)
            gn = float(np.linalg.norm(gm))
            if not math.isfinite(gn) or gn < 0.99:
                calm = False
                break
            gm = gm / gn
            angs = np.degrees(np.arccos(np.clip(g_seg @ gm, -1.0, 1.0)))
            if float(np.percentile(angs, 95)) > _GPCB_CALM_P95_DEG:
                calm = False
                break
            gs_cur[s] = gm
        if calm:
            b_t0.append(ts0)
            b_t1.append(ts1)
            for s in active_imus:
                b_g[s].append(gs_cur[s])

    W = len(b_t0)
    if W < 2 * min_stand_blocks_side:
        return []

    bt0 = np.asarray(b_t0, dtype=np.float64)
    bt1 = np.asarray(b_t1, dtype=np.float64)
    g_arrs = {s: np.asarray(b_g[s], dtype=np.float64) for s in active_imus}

    accepted: list[dict[str, Any]] = []
    min_keep_s = max(10.0, 0.20 * dur)

    for s in active_imus:
        G = g_arrs[s]
        best_step = 0.0
        best_k = 0
        best_wmed = 99.0
        best_snr = 0.0
        for k in range(min_stand_blocks_side, W - min_stand_blocks_side + 1):
            g1 = np.mean(G[:k], axis=0)
            g1 /= max(float(np.linalg.norm(g1)), 1e-12)
            g2 = np.mean(G[k:], axis=0)
            g2 /= max(float(np.linalg.norm(g2)), 1e-12)
            step = math.degrees(math.acos(float(np.clip(float(np.dot(g1, g2)), -1.0, 1.0))))
            if step > best_step:
                sp1 = float(np.median(np.degrees(np.arccos(np.clip(G[:k] @ g1, -1.0, 1.0)))))
                sp2 = float(np.median(np.degrees(np.arccos(np.clip(G[k:] @ g2, -1.0, 1.0)))))
                wmed = max(sp1, sp2)
                best_step = step
                best_k = k
                best_wmed = wmed
                best_snr = step / max(wmed, 0.5)

        if best_k <= 0 or best_step < min_step_deg or best_wmed > max_within_med_deg or best_snr < min_snr:
            continue

        # Simultaneous isolation at exact split best_k against other body IMUs and contralateral limb
        other_steps: list[float] = []
        contra_step = 0.0
        contra_s = _GPCB_CONTRA_MAP.get(s)
        for so in active_imus:
            if so == s:
                continue
            Go = g_arrs[so]
            go1 = np.mean(Go[:best_k], axis=0)
            go1 /= max(float(np.linalg.norm(go1)), 1e-12)
            go2 = np.mean(Go[best_k:], axis=0)
            go2 /= max(float(np.linalg.norm(go2)), 1e-12)
            st_o = math.degrees(math.acos(float(np.clip(float(np.dot(go1, go2)), -1.0, 1.0))))
            other_steps.append(st_o)
            if contra_s == so:
                contra_step = st_o

        med_other = float(np.median(other_steps)) if other_steps else 0.0
        if contra_s is None or contra_s not in g_arrs:
            contra_step = med_other

        iso_other = best_step - med_other
        iso_contra = best_step - contra_step
        if iso_other < min_isolation_deg or iso_contra < min_isolation_deg:
            continue

        t_pre_end = float(bt1[best_k - 1])
        t_post_start = float(bt0[best_k])
        t_mid = 0.5 * (t_pre_end + t_post_start)
        if t0_stand >= t_mid:
            mask_side = "pre"
            t_cut = t_post_start
            if (t_end - t_cut) < min_keep_s:
                t_cut = t_mid
        else:
            mask_side = "post"
            t_cut = t_pre_end
            if (t_cut - t_start) < min_keep_s:
                t_cut = t_mid

        accepted.append({
            "kind": "gpcb_strap_slip",
            "sensor": s,
            "t_s": float(t_cut),
            "t_slip_s": float(t_cut),
            "t_gap_s": [round(t_pre_end, 2), round(t_post_start, 2)],
            "step_deg": float(best_step),
            "within_med_deg": float(best_wmed),
            "snr": float(best_snr),
            "iso_other_deg": float(iso_other),
            "iso_contra_deg": float(iso_contra),
            "n_stand_blocks": int(W),
            "mask_side": mask_side,
            "mask_keys": list(_SENSOR_MASK_KEYS.get(s, ())),
        })

    accepted.sort(key=lambda c: (c["step_deg"], c["snr"]), reverse=True)
    return accepted


def _detect_channel_magnitude_steps(
    ch_name: str,
    ch_data: dict[str, Any],
    *,
    cusum_k: float,
    cusum_h: float,
) -> dict[str, Any] | None:
    """Detect persistent step glitches on a single channel via 0.5 s block CUSUM + GLR.

    Catches localized single-channel faults (e.g. 15 deg controller glitch or frozen
    stream on ARM_R/ARM_L, or single-edge step faults) without touching clean channels.
    """
    flags = _channel_flags(ch_name)
    # Skip floor-sensitive channels here because deep squats naturally produce step-like
    # vertical R3 changes that are already governed by scale-free deep-bend protection.
    if flags["is_floor_sensitive"]:
        return None
    rw_raw = np.asarray(ch_data["raw_whitened"], dtype=np.float64)
    wb = np.asarray(ch_data["w_bal"], dtype=np.float64)
    ts = np.asarray(ch_data["t_s"], dtype=np.float64)
    rw = rw_raw[:, None] if rw_raw.ndim == 1 else rw_raw
    finite = np.all(np.isfinite(rw), axis=1) & np.isfinite(wb) & np.isfinite(ts)
    act = finite & (wb > 1e-12)
    if int(np.sum(act)) < 200:
        return None
    mag = np.sqrt(np.mean(rw[act] * rw[act], axis=1))
    t_a = ts[act]
    t0 = float(t_a[0])
    t1 = float(t_a[-1])
    if (t1 - t0) < 12.0:
        return None

    n_blk = max(8, int(math.ceil((t1 - t0) / _MAG_BLOCK_S)))
    b_idx = np.clip(((t_a - t0) / _MAG_BLOCK_S).astype(np.int64), 0, n_blk - 1)
    cnt = np.bincount(b_idx, minlength=n_blk)
    s_m = np.bincount(b_idx, weights=mag, minlength=n_blk)
    good = cnt >= 5
    if int(np.sum(good)) < 2 * _MAG_MIN_BLOCKS_SIDE + 2:
        return None
    b_t = t0 + (np.where(good)[0] + 0.5) * _MAG_BLOCK_S
    b_v = s_m[good] / cnt[good]
    n = b_v.size

    med, mad = _robust_med_mad(b_v)
    # Use lower quartile as clean pre-shift baseline when a large step contaminates half the clip
    q25 = float(np.percentile(b_v, 25))
    sig_base = max(mad, 0.25 * max(med, 0.20), 0.15)
    z_cusum = (b_v - med) / sig_base
    cusum_stat, _ci, cdir = _vectorized_two_sided_cusum(z_cusum, k=cusum_k, h=cusum_h)
    if cusum_stat < cusum_h or cdir == 0:
        return None

    # Check BOTH single split-point step (pre/post) AND contiguous burst window (GLR)
    m0 = _MAG_MIN_BLOCKS_SIDE
    cs = np.concatenate(([0.0], np.cumsum(b_v)))
    ks = np.arange(m0, n - m0)
    mu1 = cs[ks] / ks
    mu2 = (cs[n] - cs[ks]) / (n - ks)
    diff = mu2 - mu1
    j_best = int(np.argmax(np.abs(diff)))
    k_best = int(ks[j_best])
    lo_mu = min(float(mu1[j_best]), float(mu2[j_best]))
    hi_mu = max(float(mu1[j_best]), float(mu2[j_best]))
    ratio = hi_mu / max(lo_mu, 0.15)
    # Pooled within-segment MAD/std
    s1 = float(np.std(b_v[:k_best]))
    s2 = float(np.std(b_v[k_best:]))
    sp = max(math.sqrt(0.5 * (s1 * s1 + s2 * s2)), 0.15)
    snr = abs(float(diff[j_best])) / sp

    if ratio >= _MAG_MIN_STEP_RATIO and snr >= _MAG_MIN_GLR_SNR and hi_mu > flags["abs_floor"]:
        t_slip = float(b_t[k_best])
        mask_side = "post" if mu2[j_best] > mu1[j_best] else "pre"
        return {
            "kind": "channel_mag_step",
            "channel": ch_name,
            "mask_key": flags["mask_key"],
            "is_arm": flags["is_arm"],
            "t_slip_s": t_slip,
            "t_end_s": float(t1) if mask_side == "post" else t_slip,
            "t_start_s": t_slip if mask_side == "post" else float(t0),
            "mu_low": lo_mu,
            "mu_high": hi_mu,
            "step_ratio": float(ratio),
            "glr_snr": float(snr),
            "cusum_stat": float(cusum_stat),
            "mask_side": mask_side,
        }

    # Check contiguous high-residual burst (e.g. 10 s injected glitch inside a clean session!)
    high_thr = max(flags["abs_floor"], _MAG_MIN_STEP_RATIO * max(med, q25, 0.25))
    hi = b_v > high_thr
    if int(np.sum(hi)) >= _MAG_MIN_BLOCKS_SIDE and int(np.sum(~hi)) >= _MAG_MIN_BLOCKS_SIDE:
        pad = np.concatenate(([False], hi, [False]))
        starts = np.where(pad[1:] & ~pad[:-1])[0]
        ends = np.where(~pad[1:] & pad[:-1])[0]
        lengths = ends - starts
        b_idx_max = int(np.argmax(lengths))
        st_i = int(starts[b_idx_max])
        en_i = int(ends[b_idx_max])
        if (en_i - st_i) >= _MAG_MIN_BLOCKS_SIDE:
            burst_mu = float(np.mean(b_v[st_i:en_i]))
            bg_mask = np.ones(n, dtype=bool)
            bg_mask[st_i:en_i] = False
            bg_mu = float(np.mean(b_v[bg_mask]))
            bg_sd = max(float(np.std(b_v[bg_mask])), 0.15)
            b_ratio = burst_mu / max(bg_mu, 0.15)
            b_snr = (burst_mu - bg_mu) / bg_sd
            if b_ratio >= _MAG_MIN_STEP_RATIO and b_snr >= _MAG_MIN_GLR_SNR:
                return {
                    "kind": "channel_mag_burst",
                    "channel": ch_name,
                    "mask_key": flags["mask_key"],
                    "is_arm": flags["is_arm"],
                    "t_slip_s": float(b_t[st_i]),
                    "t_start_s": float(b_t[st_i]) - 0.5 * _MAG_BLOCK_S,
                    "t_end_s": float(b_t[en_i - 1]) + 0.5 * _MAG_BLOCK_S,
                    "mu_low": bg_mu,
                    "mu_high": burst_mu,
                    "step_ratio": float(b_ratio),
                    "glr_snr": float(b_snr),
                    "cusum_stat": float(cusum_stat),
                    "mask_side": "window",
                }
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_r10_bad_segment_reject(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    r9_out: dict[str, Any] | None = None,
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    do_resolve: bool = True,
    z_score_min: float = 3.5,
    z_deep_override: float = 6.0,
    cusum_h: float = 6.0,
    cusum_k: float = 0.5,
    n_bouts_min: int = 4,
    n_bouts_max: int = 10,
    min_bout_s: float = 2.5,
) -> dict[str, Any]:
    """Run Stage R10 whole-body bad-segment rejection and mid-session slip detection."""
    t0_wall = time.perf_counter()
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n_grid = t_grid.size

    # 1. Motion-aware episode-aligned bout segmentation
    bout_edges_s, boundaries_s = _build_motion_aware_bouts(
        t_grid,
        pipe["r5"],
        n_bouts_min=n_bouts_min,
        n_bouts_max=n_bouts_max,
        min_bout_s=min_bout_s,
    )
    n_bouts = max(1, int(bout_edges_s.size - 1))
    max_drop, max_tilt_deg, deep_prot = _compute_bout_deep_stats(pipe, r8_out, boundaries_s, n_bouts)

    # 2. Gather unit-variance whitened channel dicts from R8 and optional R9 (NO L/R averaging!)
    all_channels: dict[str, dict[str, Any]] = {}
    for ch_name, ch_data in r8_out.get("residuals", {}).get("channels", {}).items():
        if ch_data.get("is_data", True):
            all_channels[ch_name] = ch_data
    if r9_out is not None:
        for side in ("L", "R"):
            arm_d = r9_out.get(side, {})
            if arm_d.get("solved", False):
                for ch_name, ch_data in arm_d.get("residuals", {}).get("channels", {}).items():
                    if ch_data.get("is_data", True):
                        all_channels[ch_name] = ch_data

    # 3. Independent per-channel Bartlett lag-2 ACF + chi2 + robust MAD bout scoring
    scores = [
        _score_channel_bouts(ch_name, ch_data, boundaries_s, n_bouts)
        for ch_name, ch_data in all_channels.items()
    ]
    decision = _select_bout_rejections(
        scores,
        n_bouts,
        max_drop,
        deep_prot,
        z_score_min=z_score_min,
        z_deep_override=z_deep_override,
    )

    # 4. Mid-session strap-slip CUSUM / GLR + yaw-invariant g_pcb tilt-slip detectors
    svf_slips = _detect_svf_strap_slips(pipe, r8_out, cusum_k=cusum_k, cusum_h=cusum_h)
    gpcb_slips = _detect_gpcb_strap_slips(pipe, r8_out)
    # Deduplicate by sensor (prefer g_pcb when same sensor caught by both, since g_pcb
    # anchors mask_side strictly opposite R5 stand_anchor t0_s)
    gpcb_sensors = {sl["sensor"] for sl in gpcb_slips}
    active_slips = list(gpcb_slips) + [sl for sl in svf_slips if sl["sensor"] not in gpcb_sensors]
    mag_steps: list[dict[str, Any]] = []
    for ch_name, ch_data in all_channels.items():
        st = _detect_channel_magnitude_steps(ch_name, ch_data, cusum_k=cusum_k, cusum_h=cusum_h)
        if st is not None:
            mag_steps.append(st)
    cusum_slips = active_slips + mag_steps

    # 5. Build channel-isolated segment_mask over n_grid (True=keep, False=mask)
    segment_mask: dict[str, np.ndarray] = {}

    def _mask_key(key: str, bad_bool: np.ndarray) -> None:
        if not np.any(bad_bool):
            return
        if key not in segment_mask:
            segment_mask[key] = np.ones(n_grid, dtype=bool)
        segment_mask[key] &= ~bad_bool

    r8_mask_triggered = decision["r8_rejected"]
    r9_mask_triggered = decision["r9_rejected"]
    grid_bouts = _assign_bouts(t_grid, boundaries_s)

    for g, sc in enumerate(scores):
        for b in range(n_bouts):
            if decision["rejected"][g, b]:
                _mask_key(sc["mask_key"], grid_bouts == b)

    for sl in active_slips:
        bad = (t_grid >= sl["t_slip_s"]) if sl["mask_side"] == "post" else (t_grid < sl["t_slip_s"])
        for mk in sl["mask_keys"]:
            _mask_key(mk, bad)
        r8_mask_triggered = True

    for st in mag_steps:
        if st["mask_side"] == "window":
            bad = (t_grid >= st["t_start_s"]) & (t_grid <= st["t_end_s"])
        elif st["mask_side"] == "post":
            bad = t_grid >= st["t_slip_s"]
        else:
            bad = t_grid < st["t_slip_s"]
        _mask_key(st["mask_key"], bad)
        if st["is_arm"]:
            r9_mask_triggered = True
        else:
            r8_mask_triggered = True

    # 6. Summary statistics (max_z across all scored channel-bout pairs)
    max_z = 0.0
    max_z_channel = ""
    for sc in scores:
        if np.any(sc["has_data"]):
            idx_m = int(np.argmax(sc["z_score"]))
            zv = float(sc["z_score"][idx_m])
            if zv > max_z:
                max_z = zv
                max_z_channel = sc["channel"]

    # 7. At most ONE re-solve of ONLY the affected stage(s), preserving calibrated_bones_m
    resolved_r8 = False
    resolved_r9 = False
    r8_final = r8_out
    r9_final = r9_out
    if do_resolve and (r8_mask_triggered or r9_mask_triggered):
        eff_cal_bones = calibrated_bones_m
        if eff_cal_bones is None and r8_out.get("lock_cal_bones", False):
            eff_cal_bones = r8_out.get("bones_m")
        if r8_mask_triggered:
            r8_opts = dict(r8_out.get("options", {}))
            r8_final = run_r8_body_legs_solve(
                pipe,
                calibrated_bones_m=eff_cal_bones,
                segment_mask=segment_mask,
                **r8_opts,
            )
            resolved_r8 = True
        if r9_out is not None and (r9_mask_triggered or resolved_r8):
            r9_opts = dict(r9_out.get("options", {}))
            r9_final = run_r9_arms_solve(
                pipe,
                r8_final,
                calibrated_bones_m=eff_cal_bones,
                segment_mask=segment_mask,
                **r9_opts,
            )
            resolved_r9 = True

    def _collect_rms(r8_d: dict[str, Any], r9_d: dict[str, Any] | None) -> dict[str, float]:
        out = {
            k: float(v)
            for k, v in r8_d.get("residual_summary", {}).get("raw_rms_by_channel", {}).items()
        }
        if r9_d is not None:
            for side in ("L", "R"):
                ad = r9_d.get(side, {})
                if ad.get("solved", False):
                    out[f"ARM_{side}_cm"] = float(ad.get("arm_rms_cm", float("nan")))
        return out

    wall_s = float(time.perf_counter() - t0_wall)
    return {
        "n_bouts": n_bouts,
        "bout_edges_s": bout_edges_s,
        "boundaries_s": boundaries_s,
        "max_drop_frac_per_bout": max_drop,
        "max_chest_tilt_deg_per_bout": max_tilt_deg,
        "deep_protected_bouts": deep_prot,
        "channel_scores": {sc["channel"]: sc for sc in scores},
        "rejected_bouts": decision["rejected_bouts"],
        "cusum_slips": cusum_slips,
        "svf_slips": svf_slips,
        "gpcb_slips": gpcb_slips,
        "mag_steps": mag_steps,
        "segment_mask": segment_mask,
        "max_z": float(max_z),
        "max_z_channel": max_z_channel,
        "r8_mask_triggered": bool(r8_mask_triggered),
        "r9_mask_triggered": bool(r9_mask_triggered),
        "resolved_r8": bool(resolved_r8),
        "resolved_r9": bool(resolved_r9),
        "r8_out": r8_final,
        "r9_out": r9_final,
        "before_rms": _collect_rms(r8_out, r9_out),
        "after_rms": _collect_rms(r8_final, r9_final),
        "options": {
            "do_resolve": bool(do_resolve),
            "z_score_min": float(z_score_min),
            "z_deep_override": float(z_deep_override),
            "cusum_h": float(cusum_h),
            "cusum_k": float(cusum_k),
            "n_bouts_min": int(n_bouts_min),
            "n_bouts_max": int(n_bouts_max),
            "min_bout_s": float(min_bout_s),
        },
        "wall_s": wall_s,
    }
