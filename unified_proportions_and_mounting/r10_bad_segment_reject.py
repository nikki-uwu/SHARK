"""Prototype v3.5 Stage R10: Whole-Body Bad-Segment Rejection & Fault Containment.

Implements Pillar 4 (Pelvis Motion & Fault Containment) on top of R1..R9:
1. Per-equation mask isolation (R1_HEAD, R2_LEG_L/R, R3_FLOOR_L/R, KNEE_L/R, SVF_*,
   ARM_L/R) and uniform weight-aware Bartlett lag-2 ACF + Kish n_eff bout scoring on
   BOTH R1_HEAD and R3_FLOOR_L/R (zero Kish scaling inside R8).
2. Ceiling-guarded _shared_hip_motion for correlated high-motion walking bouts without
   allowing synthetic HIP faults to pass unchecked.
3. Full-body _detect_body_gpcb_bursts across all 7 body IMUs (with adjacent torso-chain
   neighbor checks so genuine torso leans never look isolated), bounded torso-burst
   kinematic masking, and universal R10-aware StandLock REFERENCE_<slot> emission.
4. Localized arm mag_steps pre-masking BEFORE arm bout scoring (recovering clean arm
   rows around optical controller bursts while keeping glitches masked).
5. Hardened multi-scale vertical HMD warp detector (corr_ch_sole_tau, T=2.0 s + T=6.0 s
   + persistent bilateral sole-step check, global diagnostic-only tau in [-120, +120] ms
   with clamp-saturation fail-safe), masking ONLY R3_FLOOR_L/R, R1_HEAD, SVF_HEAD_CHEST.
6. Physical-meter (>= 0.029 m) HEAD_CORR invariance with 0.5 s bilateral R2_LEG block
   refinement (+-0.5 s pad) for smooth horizontal HMD drift (5e).
7. Strict end-of-capture slip validity contract (5b): re-anchor to post-slip segment
   when >= 8 s clean motion + calm upright stand exist, else mark
   attachment_stale_at_end[s] = True and emit slip_warnings so R12 forces
   local_s2s_obs[s] = False.

Pure ASCII. Pure NumPy/SciPy (MIT/BSD-3-Clause primitives only).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import chi2

from r8_body_legs_solve import (
    _compute_r_right,
    _eval_drift,
    _rot_y_mat,
    _rot_y_vec_batch,
    _so3_exp_dxz,
    compute_body_fk,
    run_r8_body_legs_solve,
)
from r9_arms_solve import run_r9_arms_solve

_EPS = 1e-12
_RAD2DEG = 180.0 / math.pi

_Z_ALPHA_999 = 3.090232306167813
_LOWER_UNCORR_T_MIN = 6.25
_LOWER_UNCORR_Z_MIN = 5.0

_DEEP_DROP_FRAC = 0.40
_PROTECT_DROP_FRAC = 0.25
_UPRIGHT_DROP_FRAC = 0.09
_DEEP_TILT_DEG = 65.0

_SLIP_MIN_A2_MPS4 = 0.25
_SLIP_MAX_A2_W_MPS4 = 25.0
_SLIP_CLIP_DEG = 60.0
_SLIP_MIN_STEP_DEG = 5.0
_SLIP_MIN_MEAN_STEP_DEG = 7.0
_SLIP_MIN_WEIGHT_FRAC = 0.10
_SLIP_MIN_EDGE_GLR = 1.5
_SLIP_MIN_SIDE_S = 4.0

_GPCB_BLOCK_S = 0.50
_GPCB_MIN_STEP_DEG = 7.5
_GPCB_MAX_WITHIN_MED_DEG = 2.5
_GPCB_MIN_SNR = 4.0
_GPCB_MIN_ISOLATION_DEG = 4.5
_GPCB_MIN_STAND_BLOCKS_SIDE = 2
_GPCB_CALM_P95_DEG = 2.2
_GPCB_STAND_MED_TILT_DEG = 18.0
_GPCB_BODY_SLOTS = ("HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH")
_GPCB_TORSO_SLOTS = ("HIP", "WAIST", "CHEST")
_GPCB_LEG_SLOTS = ("L_TH", "R_TH", "L_SH", "R_SH")
_GPCB_CONTRA_MAP: dict[str, str] = {
    "L_TH": "R_TH",
    "R_TH": "L_TH",
    "L_SH": "R_SH",
    "R_SH": "L_SH",
}
_GPCB_PARENT_MAP: dict[str, str] = {
    "L_TH": "HIP",
    "R_TH": "HIP",
    "L_SH": "L_TH",
    "R_SH": "R_TH",
}
_GPCB_ADJ_MAP: dict[str, tuple[str, ...]] = {
    "L_TH": ("R_TH", "HIP"),
    "R_TH": ("L_TH", "HIP"),
    "L_SH": ("R_SH", "L_TH"),
    "R_SH": ("L_SH", "R_TH"),
    "CHEST": ("WAIST", "HIP"),
    "WAIST": ("CHEST", "HIP"),
    "HIP": ("WAIST", "CHEST"),
}
_GPCB_BURST_BLOCK_S = 0.50
_GPCB_BURST_MIN_ISO_BLOCK_DEG = 8.0
_GPCB_BURST_MIN_MAX_ISO_DEG = 10.0
_GPCB_BURST_MIN_BLOCKS = 4
_GPCB_BURST_MAX_GAP_S = 2.5
_GPCB_BURST_MAX_FRAC = 0.45
_GPCB_BURST_PAD_CAP_S = 4.0

_MAG_BLOCK_S = 0.50
_MAG_MIN_BLOCKS_SIDE = 6
_MAG_MIN_STEP_RATIO = 2.5
_MAG_MIN_GLR_SNR = 3.5

# Shared hip-motion ceiling guards (Item 3)
_SHARED_HIP_MAX_RMS = 1.25
_SHARED_HIP_MAX_RATIO = 4.0
_SHARED_HIP_NEIGHBOR_Z_MAX = 2.0
_SHARED_HIP_TORSO_RMS_MIN = 0.30
_SHARED_HIP_TORSO_RATIO_MAX = 2.5

# Vertical HMD warp (5d) multi-scale thresholds (Item 6)
_VWARP_TAU_BOUND_S = 0.120
_VWARP_TAU_SAT_FAILSAFE_S = 0.115
_VWARP_SHORT_T_S = 2.0
_VWARP_SHORT_MIN_CM = 2.50
_VWARP_LONG_T_S = 6.0
_VWARP_LONG_MIN_CM = 2.80
_VWARP_MIN_Z_ECH = 5.0
_VWARP_MIN_Z_SOLE = 4.0
_VWARP_STEP_MIN_CM = 6.0
_VWARP_STEP_MAX_WMED_CM = 2.0
_VWARP_STEP_MIN_SNR = 5.0
_VWARP_PAD_S = 0.50
_VWARP_MASK_KEYS = ("R3_FLOOR_L", "R3_FLOOR_R", "R1_HEAD", "SVF_HEAD_CHEST")

# Physical-cm HEAD_CORR (5e) thresholds (Item 7)
_HEAD_CORR_MIN_R2_RMS_M = 0.029
_HEAD_CORR_MIN_R2_Z = 3.5
_HEAD_CORR_MIN_R2_RATIO = 2.5
_HEAD_CORR_REFINE_BLOCK_S = 0.50
_HEAD_CORR_REFINE_PAD_S = 0.50
_HEAD_CORR_REFINE_RATIO = 2.5
_HEAD_CORR_REFINE_FLOOR_M = 0.020

# Post-slip end-of-capture validity contract (Item 8)
_POST_SLIP_END_MARGIN_S = 2.0
_POST_SLIP_MIN_CLEAN_S = 8.0
_POST_SLIP_MIN_DYN_S = 2.0
_POST_SLIP_MIN_STAND_S = 0.40

_FLOOR_SENSITIVE_CHANNELS = frozenset({
    "HEAD", "R1_HEAD", "R2_LEG_L", "R2_LEG_R", "R3_FLOOR_L", "R3_FLOOR_R", "R3_FLOOR_AVG",
})
_NON_FLOOR_KIN_PREFIXES = ("R6_KNEE_", "SVF_")
_BODY_SLIP_CANDIDATES = ("HIP", "WAIST", "L_TH", "R_TH", "CHEST")
_TORSO_BURST_KIN_KEYS = ("R1_HEAD", "R2_LEG_L", "R2_LEG_R", "R3_FLOOR_L", "R3_FLOOR_R")

_SENSOR_MASK_KEYS: dict[str, tuple[str, ...]] = {
    "R_TH": ("SVF_HIP_R_TH", "SVF_R_TH_R_SH", "LEG_R", "KNEE_R"),
    "L_TH": ("SVF_HIP_L_TH", "SVF_L_TH_L_SH", "LEG_L", "KNEE_L"),
    "R_SH": ("SVF_R_TH_R_SH", "LEG_R", "KNEE_R"),
    "L_SH": ("SVF_L_TH_L_SH", "LEG_L", "KNEE_L"),
    "HIP": ("SVF_CHEST_HIP", "SVF_WAIST_HIP", "SVF_HIP_L_TH", "SVF_HIP_R_TH"),
    "WAIST": ("SVF_CHEST_WAIST", "SVF_WAIST_HIP"),
    "CHEST": ("SVF_HEAD_CHEST", "SVF_CHEST_WAIST", "SVF_CHEST_HIP"),
}


def _resolve_universal_ref_bad(
    slot: str,
    all_channels: dict[str, Any],
    segment_mask: dict[str, np.ndarray],
    i0: int,
    n_grid: int,
) -> np.ndarray | None:
    """Resolve active topology/channel mask keys for universal REFERENCE_<slot> fallback.

    Filters SVF_* keys to channels present in all_channels (6T vs 7T aware),
    treats LEG_{side} as masked if LEG_{side} is masked OR both R2_LEG_{side} and
    R3_FLOOR_{side} are masked at i0, and requires a non-empty resolved active key set.
    """
    raw_keys = tuple(_SENSOR_MASK_KEYS.get(slot, ()))
    if not raw_keys or not (0 <= i0 < n_grid):
        return None
    bad_parts: list[np.ndarray] = []
    n_active = 0
    for mk in raw_keys:
        if mk.startswith("SVF_"):
            if mk not in all_channels:
                continue
            n_active += 1
            if (mk not in segment_mask) or bool(segment_mask[mk][i0]):
                return None
            bad_parts.append(~segment_mask[mk])
        elif mk in ("LEG_L", "LEG_R"):
            side = mk[-1]
            r2_k = f"R2_LEG_{side}"
            r3_k = f"R3_FLOOR_{side}"
            if not (
                (mk in segment_mask)
                or (r2_k in all_channels)
                or (r3_k in all_channels)
                or (r2_k in segment_mask)
                or (r3_k in segment_mask)
            ):
                continue
            n_active += 1
            direct_bad = (mk in segment_mask) and (not bool(segment_mask[mk][i0]))
            scoped_bad = (
                (r2_k in segment_mask)
                and (not bool(segment_mask[r2_k][i0]))
                and (r3_k in segment_mask)
                and (not bool(segment_mask[r3_k][i0]))
            )
            if not (direct_bad or scoped_bad):
                return None
            if direct_bad:
                bad_parts.append(~segment_mask[mk])
            if scoped_bad:
                bad_parts.append((~segment_mask[r2_k]) | (~segment_mask[r3_k]))
        elif mk in ("KNEE_L", "KNEE_R"):
            side = mk[-1]
            ch_k = f"R6_KNEE_{side}"
            if (ch_k not in all_channels) and (mk not in segment_mask):
                continue
            n_active += 1
            if (mk not in segment_mask) or bool(segment_mask[mk][i0]):
                return None
            bad_parts.append(~segment_mask[mk])
        else:
            if (mk not in all_channels) and (mk not in segment_mask):
                continue
            n_active += 1
            if (mk not in segment_mask) or bool(segment_mask[mk][i0]):
                return None
            bad_parts.append(~segment_mask[mk])
    if n_active == 0 or not bad_parts:
        return None
    bad_u = np.zeros(n_grid, dtype=bool)
    for bp in bad_parts:
        bad_u |= bp
    return bad_u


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
    """Run vectorized two-sided Page CUSUM on standardized 1D series z."""
    n = z.size
    if n < 4:
        return 0.0, 0, 0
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
    """Place bout boundaries inside R5 low-motion transitions (4..10 bouts, >= min_bout_s)."""
    t0 = float(t_grid[0])
    t1 = float(t_grid[-1])
    dur = max(0.0, t1 - t0)
    n = t_grid.size
    if dur <= max(1.0, 2.0 * min_bout_s) or n < 20:
        return np.array([t0, t1], dtype=np.float64), np.zeros(0, dtype=np.float64)

    dt = float(np.median(np.diff(t_grid))) if n > 1 else 0.01
    max_by_len = max(2, int(dur // max(min_bout_s, 0.5)))
    nom_bouts = max(int(n_bouts_min), int(round(dur / 10.0)))
    k_bouts = int(np.clip(min(nom_bouts, max_by_len), 2, int(n_bouts_max)))
    if k_bouts < 2:
        return np.array([t0, t1], dtype=np.float64), np.zeros(0, dtype=np.float64)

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


def _channel_flags(ch_name: str) -> dict[str, Any]:
    is_arm = ch_name.startswith("ARM_")
    arm_side = None
    if is_arm:
        parts = ch_name.split("_")
        if len(parts) >= 2 and parts[1] in ("L", "R"):
            arm_side = parts[1]
    is_floor_sens = ch_name in _FLOOR_SENSITIVE_CHANNELS
    is_non_floor_kin = ch_name.startswith(_NON_FLOOR_KIN_PREFIXES)
    if ch_name.startswith("SVF_") or ch_name.endswith("_CHA"):
        abs_floor = 0.75
        mad_rel_floor = 0.35
    elif ch_name.startswith("R6_KNEE_") or ch_name.endswith("_CARRY"):
        abs_floor = 1.20
        mad_rel_floor = 0.30
    else:
        abs_floor = 1.80
        mad_rel_floor = 0.25
    side = None
    if ch_name.endswith("_L") or "_L_" in ch_name or "L_TH" in ch_name or "L_SH" in ch_name:
        side = "L"
    elif ch_name.endswith("_R") or "_R_" in ch_name or "R_TH" in ch_name or "R_SH" in ch_name:
        side = "R"
    if ch_name in ("R1_HEAD", "R2_LEG_L", "R2_LEG_R", "R3_FLOOR_L", "R3_FLOOR_R"):
        mask_key = ch_name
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


def _extract_r2_phys_m(ch_data: dict[str, Any], rw: np.ndarray) -> np.ndarray:
    """Recover physical horizontal R2_LEG residual in meters (raw_whitened * sigma)."""
    sig = ch_data.get("sigma")
    if sig is None:
        return rw * 0.028
    sig_arr = np.asarray(sig, dtype=np.float64)
    if sig_arr.ndim == 0:
        return rw * float(sig_arr)
    if sig_arr.ndim == 1 and sig_arr.shape[0] == rw.shape[0]:
        return rw * sig_arr[:, None]
    return rw * sig_arr


def _normalize_svf_rw_by_drive(
    ch_name: str,
    ch_data: dict[str, Any],
    rw: np.ndarray,
) -> np.ndarray:
    """Normalize SVF residual by quadrature noise + joint-accel motion energy.

    Prevents healthy high-energy walking bouts from falsely tripping quiet-dominated
    MAD/chi2 or 0.5 s burst detectors while preserving sensitivity to real slips,
    offset jumps, and flips on both quiet and dynamic bouts.
    """
    if not ch_name.startswith("SVF_") or "drive_mps2" not in ch_data:
        return rw
    drv = np.asarray(ch_data["drive_mps2"], dtype=np.float64)
    if drv.shape != (rw.shape[0],):
        return rw
    sig_raw = ch_data.get("sigma")
    if sig_raw is None:
        return rw
    sig_arr = np.asarray(sig_raw, dtype=np.float64)
    dim_sqrt = math.sqrt(float(max(1, rw.shape[1])))
    sig_3d = np.maximum(sig_arr * dim_sqrt, 1e-6)
    if sig_3d.ndim == 1 and sig_3d.shape[0] == rw.shape[0]:
        rel = np.where(np.isfinite(drv), drv / sig_3d, 0.0)
    else:
        rel = np.where(np.isfinite(drv), drv / float(np.median(sig_3d)), 0.0)
    denom = np.sqrt(1.0 + rel * rel)
    return rw / denom[:, None]


def _score_channel_bouts(
    ch_name: str,
    ch_data: dict[str, Any],
    boundaries: np.ndarray,
    n_bouts: int,
) -> dict[str, Any]:
    """Score one channel's raw_whitened residuals independently across bouts.

    Applies uniform weight-aware mean_sq + weighted lag-1/lag-2 ACF + Kish n_eff
    to BOTH R1_HEAD and R3_FLOOR_L/R (Item 1). For R2_LEG_L/R, also records
    physical-meter bout RMS and MAD z-scores strictly invariant to base_r2 (Item 7).
    For SVF_* channels with joint-accel drive_mps2 metadata, normalizes by
    quadrature noise + motion energy so healthy walking bouts are not rejected.
    """
    rw_raw = np.asarray(ch_data["raw_whitened"], dtype=np.float64)
    wb = np.asarray(ch_data["w_bal"], dtype=np.float64)
    ts = np.asarray(ch_data["t_s"], dtype=np.float64)
    rw_unnorm = rw_raw[:, None] if rw_raw.ndim == 1 else rw_raw
    rw = _normalize_svf_rw_by_drive(ch_name, ch_data, rw_unnorm)
    dim = rw.shape[1]
    flags = _channel_flags(ch_name)

    finite_row = np.all(np.isfinite(rw), axis=1) & np.isfinite(wb) & np.isfinite(ts)
    mag2 = np.sum(rw * rw, axis=1) / max(dim, 1)
    act_global = finite_row & (wb > 1e-12) & (mag2 > 1e-24)

    is_r2 = ch_name in ("R2_LEG_L", "R2_LEG_R")
    phys_r2 = _extract_r2_phys_m(ch_data, rw) if is_r2 else None

    bout_ids = _assign_bouts(ts, boundaries)
    rms = np.zeros(n_bouts, dtype=np.float64)
    rms_phys_m = np.zeros(n_bouts, dtype=np.float64)
    g_ac = np.ones(n_bouts, dtype=np.float64)
    d_eff = np.zeros(n_bouts, dtype=np.float64)
    n_act = np.zeros(n_bouts, dtype=np.int64)
    has_data = np.zeros(n_bouts, dtype=bool)
    wh_crit = np.zeros(n_bouts, dtype=np.float64)
    chi2_crit = np.zeros(n_bouts, dtype=np.float64)

    is_weighted_ch = ch_name in ("R1_HEAD", "R3_FLOOR_L", "R3_FLOOR_R")
    total_wb_w = float(np.sum(wb[act_global])) if is_weighted_ch else 0.0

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
        w_b = None
        if is_weighted_ch:
            w_b = wb[sel]
            w_sum = float(np.sum(w_b))
            if w_sum <= 1e-18 or (total_wb_w > 1e-18 and w_sum < 0.01 * total_wb_w):
                continue
            row_msq = np.mean(r_b * r_b, axis=1)
            mean_sq = float(np.sum(w_b * row_msq) / w_sum)
            w_sq_sum = float(np.sum(w_b * w_b))
            n_rows_eff = (w_sum * w_sum) / max(w_sq_sum, 1e-18)
            n_vals_eff = n_rows_eff * float(dim)
        else:
            mean_sq = float(np.mean(r_b * r_b))
            n_vals_eff = float(r_b.size)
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
                if is_weighted_ch and w_b is not None:
                    wp1 = np.sqrt(np.maximum(w_b[1:][ok1] * w_b[:-1][ok1], 0.0))
                    wp1_s = float(np.sum(wp1))
                    if wp1_s > 1e-18:
                        p1 = np.mean(r_b[1:][ok1] * r_b[:-1][ok1], axis=1)
                        c1 = float(np.sum(wp1 * p1) / wp1_s)
                        r1 = float(np.clip(c1 / mean_sq, 0.0, 0.99))
                else:
                    c1 = float(np.mean(r_b[1:][ok1] * r_b[:-1][ok1]))
                    r1 = float(np.clip(c1 / mean_sq, 0.0, 0.99))
            ok2 = ok1[1:] & ok1[:-1]
            if np.any(ok2):
                if is_weighted_ch and w_b is not None:
                    wp2 = np.sqrt(np.maximum(w_b[2:][ok2] * w_b[:-2][ok2], 0.0))
                    wp2_s = float(np.sum(wp2))
                    if wp2_s > 1e-18:
                        p2 = np.mean(r_b[2:][ok2] * r_b[:-2][ok2], axis=1)
                        c2 = float(np.sum(wp2 * p2) / wp2_s)
                        r2 = float(np.clip(c2 / mean_sq, 0.0, 0.99))
                else:
                    c2 = float(np.mean(r_b[2:][ok2] * r_b[:-2][ok2]))
                    r2 = float(np.clip(c2 / mean_sq, 0.0, 0.99))
        g_b = max(1.0, 1.0 + 2.0 * ((2.0 / 3.0) * r1 + (1.0 / 3.0) * r2))
        d_b = max(1.0, n_vals_eff / g_b)
        has_data[b] = True
        n_act[b] = n_vals
        rms[b] = math.sqrt(mean_sq)
        if phys_r2 is not None:
            pr_b = phys_r2[sel]
            rms_phys_m[b] = math.sqrt(max(0.0, float(np.mean(pr_b * pr_b))))
        g_ac[b] = g_b
        d_eff[b] = d_b
        wh_crit[b] = _wilson_hilferty_chi2_norm(d_b)
        chi2_crit[b] = _chi2_crit_norm(d_b, p=0.999)

    valid_rms = rms[has_data]
    med_rms, mad_rms = _robust_med_mad(valid_rms)
    s_base = max(med_rms, 0.15)
    t_stat = np.where(has_data, (rms / s_base) ** 2, 0.0)
    mad_denom = max(mad_rms, flags["mad_rel_floor"] * s_base, 0.15)
    z_score = np.where(has_data, (rms - med_rms) / mad_denom, 0.0)

    if is_r2:
        med_phys_m, mad_phys_m = _robust_med_mad(rms_phys_m[has_data])
        s_base_m = max(med_phys_m, 0.005)
        mad_denom_m = max(mad_phys_m, 0.25 * s_base_m, 0.004)
        z_phys_m = np.where(has_data, (rms_phys_m - med_phys_m) / mad_denom_m, 0.0)
    else:
        med_phys_m = 0.0
        mad_phys_m = 0.0
        z_phys_m = np.zeros(n_bouts, dtype=np.float64)

    return {
        "channel": ch_name,
        **flags,
        "has_data": has_data,
        "n_act": n_act,
        "rms": rms,
        "med_rms": med_rms,
        "mad_rms": mad_rms,
        "s_base": s_base,
        "rms_phys_m": rms_phys_m,
        "med_rms_phys_m": med_phys_m,
        "mad_rms_phys_m": mad_phys_m,
        "z_phys_m": z_phys_m,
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
    leg_slip_bout: np.ndarray | None = None,
) -> dict[str, Any]:
    """Apply scale-free deep-bend protection, clean-bout guards & kinematic corroboration."""
    n_g = len(scores)
    rejected = np.zeros((n_g, n_bouts), dtype=bool)
    cand_fail = np.zeros((n_g, n_bouts), dtype=bool)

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
            if (
                sc["z_score"][b] > z_deep_override
                and sc["t_stat"][b] > 3.0 * sc["chi2_crit_norm"][b]
                and sc["rms"][b] > sc["abs_floor"]
            ):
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
        if clean_count[g] <= 2:
            continue
        if sc["is_floor_sensitive"] and max_drop[b] >= _PROTECT_DROP_FRAC:
            other_deep = any(
                ob != b and sc["has_data"][ob] and not rejected[g, ob] and max_drop[ob] >= _PROTECT_DROP_FRAC
                for ob in range(n_bouts)
            )
            if not other_deep:
                continue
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

    # Cross-chain corroboration for global "HEAD" promotion (physical meters for 5e)
    sc_by_name = {sc["channel"]: sc for sc in scores}
    sc_idx_by_name = {sc["channel"]: g for g, sc in enumerate(scores)}
    head_promoted = np.zeros(n_bouts, dtype=bool)
    head_corr_bilateral = np.zeros(n_bouts, dtype=bool)
    ls_bout = np.asarray(leg_slip_bout, dtype=bool) if leg_slip_bout is not None else np.zeros(n_bouts, dtype=bool)
    svf_hc = sc_by_name.get("SVF_HEAD_CHEST")
    r2_l = sc_by_name.get("R2_LEG_L")
    r2_r = sc_by_name.get("R2_LEG_R")
    arm_l = sc_by_name.get("ARM_L")
    arm_r = sc_by_name.get("ARM_R")
    g_r1 = sc_idx_by_name.get("R1_HEAD", -1)

    for b in range(n_bouts):
        corr_kind: str | None = None
        corr_z = 0.0
        corr_rms = 0.0
        corr_rms_m = 0.0
        if (
            g_r1 >= 0
            and rejected[g_r1, b]
            and svf_hc is not None
            and svf_hc["has_data"][b]
            and float(svf_hc["z_score"][b]) > 3.0
            and float(svf_hc["rms"][b]) > 0.75
        ):
            corr_kind = "svf_head_chest"
            corr_z = float(scores[g_r1]["z_score"][b])
            corr_rms = float(scores[g_r1]["rms"][b])
        if (
            corr_kind is None
            and not bool(ls_bout[b])
            and r2_l is not None
            and r2_r is not None
            and r2_l["has_data"][b]
            and r2_r["has_data"][b]
        ):
            min_r2_rms_m = min(float(r2_l["rms_phys_m"][b]), float(r2_r["rms_phys_m"][b]))
            min_r2_z_m = min(float(r2_l["z_phys_m"][b]), float(r2_r["z_phys_m"][b]))
            min_r2_ratio_m = min(
                float(r2_l["rms_phys_m"][b]) / max(float(r2_l["med_rms_phys_m"]), 1e-6),
                float(r2_r["rms_phys_m"][b]) / max(float(r2_r["med_rms_phys_m"]), 1e-6),
            )
            arm_zs = [
                float(asc["z_score"][b])
                for asc in (arm_l, arm_r)
                if asc is not None and asc["has_data"][b]
            ]
            arm_ok = (len(arm_zs) == 0) or (max(arm_zs) >= 1.0)
            if (
                min_r2_z_m >= _HEAD_CORR_MIN_R2_Z
                and min_r2_rms_m >= _HEAD_CORR_MIN_R2_RMS_M
                and min_r2_ratio_m >= _HEAD_CORR_MIN_R2_RATIO
                and arm_ok
            ):
                corr_kind = "bilateral_r2_leg"
                corr_z = min_r2_z_m
                corr_rms = min(float(r2_l["rms"][b]), float(r2_r["rms"][b]))
                corr_rms_m = min_r2_rms_m

        if corr_kind is None:
            continue
        if (n_bouts - int(np.sum(head_promoted))) <= 2:
            continue
        if max_drop[b] >= _PROTECT_DROP_FRAC:
            other_deep = any(
                ob != b and not head_promoted[ob] and max_drop[ob] >= _PROTECT_DROP_FRAC
                for ob in range(n_bouts)
            )
            if not other_deep:
                continue

        head_promoted[b] = True
        if corr_kind == "bilateral_r2_leg":
            head_corr_bilateral[b] = True
        r8_rej = True
        r9_rej = True
        if corr_kind == "svf_head_chest":
            for rb in rejected_bouts:
                if rb["channel"] == "R1_HEAD" and rb["bout_idx"] == int(b):
                    rb["mask_key"] = "HEAD"
                    rb["head_corroborated"] = corr_kind
                    break
        else:
            rejected_bouts.append({
                "channel": "HEAD_CORR",
                "mask_key": "HEAD",
                "bout_idx": int(b),
                "rms": float(corr_rms),
                "rms_phys_m": float(corr_rms_m),
                "med_rms": float(min(r2_l["med_rms"], r2_r["med_rms"])),
                "med_rms_phys_m": float(min(r2_l["med_rms_phys_m"], r2_r["med_rms_phys_m"])),
                "t_stat": float(min(r2_l["t_stat"][b], r2_r["t_stat"][b])),
                "chi2_crit_norm": float(max(r2_l["chi2_crit_norm"][b], r2_r["chi2_crit_norm"][b])),
                "z_score": float(corr_z),
                "d_eff": float(min(r2_l["d_eff"][b], r2_r["d_eff"][b])),
                "g_ac": float(max(r2_l["g_ac"][b], r2_r["g_ac"][b])),
                "deep_override": bool(deep_prot[b]),
                "head_corroborated": corr_kind,
            })

    return {
        "rejected": rejected,
        "rejected_bouts": rejected_bouts,
        "head_promoted": head_promoted,
        "head_corr_bilateral": head_corr_bilateral,
        "r8_rejected": r8_rej,
        "r9_rejected": r9_rej,
    }


def _guard_kinematic_mask_bouts(
    bad: np.ndarray,
    grid_bouts: np.ndarray,
    n_bouts: int,
    max_drop: np.ndarray,
    *,
    existing_bad: np.ndarray | None = None,
) -> np.ndarray:
    """Ensure masking `bad` leaves >= 2 clean bouts and >= 1 deep bout (>= 25% rows clean)."""
    if not np.any(bad) or n_bouts <= 2:
        return np.zeros_like(bad, dtype=bool)
    tot_bad = bad if existing_bad is None else (bad | existing_bad)

    def _bout_clean_flags(mask_bad: np.ndarray) -> np.ndarray:
        ok = np.zeros(n_bouts, dtype=bool)
        for b in range(n_bouts):
            sel = grid_bouts == b
            n_sel = int(np.sum(sel))
            if n_sel > 0 and int(np.sum(sel & ~mask_bad)) >= max(5, int(0.25 * n_sel)):
                ok[b] = True
        return ok

    out_bad = bad.copy()
    ex_bad = np.zeros_like(bad, dtype=bool) if existing_bad is None else np.asarray(existing_bad, dtype=bool)
    has_any_deep = bool(np.any(max_drop >= _PROTECT_DROP_FRAC))
    ok_b = _bout_clean_flags(tot_bad)

    while has_any_deep and not np.any(ok_b & (max_drop >= _PROTECT_DROP_FRAC)):
        deep_bs = [
            int(bi)
            for bi in np.flatnonzero(max_drop >= _PROTECT_DROP_FRAC)
            if np.any(out_bad & (grid_bouts == bi))
        ]
        if not deep_bs:
            break
        best_b = int(
            min(
                deep_bs,
                key=lambda bi: (
                    int(np.sum(ex_bad & (grid_bouts == bi))),
                    int(np.sum(out_bad & (grid_bouts == bi))),
                ),
            )
        )
        out_bad &= (grid_bouts != best_b)
        tot_bad = out_bad if existing_bad is None else (out_bad | ex_bad)
        ok_b = _bout_clean_flags(tot_bad)

    while int(np.sum(ok_b)) < 2:
        masked_bs = [b for b in range(n_bouts) if (not ok_b[b]) and np.any(out_bad & (grid_bouts == b))]
        if not masked_bs:
            return np.zeros_like(bad, dtype=bool)
        best_b = int(min(masked_bs, key=lambda bi: int(np.sum(out_bad & (grid_bouts == bi)))))
        out_bad &= (grid_bouts != best_b)
        tot_bad = out_bad if existing_bad is None else (out_bad | existing_bad)
        ok_b = _bout_clean_flags(tot_bad)

    return out_bad


def _refine_head_corr_mask(
    all_channels: dict[str, dict[str, Any]],
    scores: list[dict[str, Any]],
    head_corr_bouts: np.ndarray,
    bout_edges_s: np.ndarray,
    t_grid: np.ndarray,
    grid_bouts: np.ndarray,
    max_drop: np.ndarray,
    *,
    existing_bad: np.ndarray | None = None,
) -> np.ndarray:
    """Refine bilateral HEAD_CORR mask from coarse bouts to 0.5 s blocks (+-0.5 s pad)."""
    n_grid = t_grid.size
    n_bouts = int(head_corr_bouts.size)
    bad = np.zeros(n_grid, dtype=bool)
    if not np.any(head_corr_bouts):
        return bad

    sc_map = {sc["channel"]: sc for sc in scores}
    ch_l = all_channels.get("R2_LEG_L")
    ch_r = all_channels.get("R2_LEG_R")
    sc_l = sc_map.get("R2_LEG_L")
    sc_r = sc_map.get("R2_LEG_R")
    if ch_l is None or ch_r is None or sc_l is None or sc_r is None:
        for b in np.flatnonzero(head_corr_bouts):
            bad |= (grid_bouts == b)
        return _guard_kinematic_mask_bouts(
            bad, grid_bouts, n_bouts, max_drop, existing_bad=existing_bad
        )

    t0_raw = float(t_grid[0])
    t1 = float(t_grid[-1])
    blk_s = _HEAD_CORR_REFINE_BLOCK_S
    t0 = math.floor(t0_raw / blk_s) * blk_s
    n_blk = max(1, int(math.ceil((t1 - t0) / blk_s)))

    def _block_rms_m(ch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        rw_raw = np.asarray(ch["raw_whitened"], dtype=np.float64)
        rw = rw_raw[:, None] if rw_raw.ndim == 1 else rw_raw
        phys = _extract_r2_phys_m(ch, rw)
        wb = np.asarray(ch["w_bal"], dtype=np.float64)
        ts = np.asarray(ch["t_s"], dtype=np.float64)
        ok = np.all(np.isfinite(phys), axis=1) & np.isfinite(wb) & np.isfinite(ts) & (wb > 1e-12)
        bi = np.clip(((ts[ok] - t0) / blk_s).astype(np.int64), 0, n_blk - 1)
        sq = np.mean(phys[ok] * phys[ok], axis=1)
        cnt = np.bincount(bi, minlength=n_blk)
        ssq = np.bincount(bi, weights=sq, minlength=n_blk)
        has = cnt >= 5
        rms_b = np.where(has, np.sqrt(ssq / np.maximum(cnt, 1)), 0.0)
        return rms_b, has

    rms_l, has_l = _block_rms_m(ch_l)
    rms_r, has_r = _block_rms_m(ch_r)
    thr_l = max(_HEAD_CORR_REFINE_FLOOR_M, _HEAD_CORR_REFINE_RATIO * max(float(sc_l["med_rms_phys_m"]), 0.005))
    thr_r = max(_HEAD_CORR_REFINE_FLOOR_M, _HEAD_CORR_REFINE_RATIO * max(float(sc_r["med_rms_phys_m"]), 0.005))

    hi = has_l & has_r & (rms_l > thr_l) & (rms_r > thr_r)
    if n_blk >= 3:
        hi[1:-1] |= (hi[:-2] & hi[2:])

    trig_spans = [(float(bout_edges_s[b]), float(bout_edges_s[b + 1])) for b in np.flatnonzero(head_corr_bouts)]
    pad_hi = np.concatenate(([False], hi, [False]))
    starts = np.where(pad_hi[1:] & ~pad_hi[:-1])[0]
    ends = np.where(~pad_hi[1:] & pad_hi[:-1])[0]

    any_refined = False
    for st_i, en_i in zip(starts, ends):
        rt0 = t0 + float(st_i) * blk_s
        rt1 = min(t1, t0 + float(en_i) * blk_s)
        overlaps = any((rt1 >= b0 - 2.0) and (rt0 <= b1 + 2.0) for b0, b1 in trig_spans)
        if overlaps:
            bad |= (t_grid >= rt0 - _HEAD_CORR_REFINE_PAD_S) & (t_grid <= rt1 + _HEAD_CORR_REFINE_PAD_S)
            any_refined = True

    if not any_refined:
        for b in np.flatnonzero(head_corr_bouts):
            bad |= (grid_bouts == b)

    return _guard_kinematic_mask_bouts(
        bad, grid_bouts, n_bouts, max_drop, existing_bad=existing_bad
    )


def _extract_edge_yaw_series(
    r8_out: dict[str, Any],
    edge_p: str,
    edge_c: str,
    target_sensor: str,
    *,
    cusum_k: float,
    cusum_h: float,
) -> dict[str, Any] | None:
    """Extract instantaneous signed mounting-yaw error dphi_s(t) on one SVF edge."""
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
    dpsi_act = dpsi[act]
    if t_d.size >= 4 and (float(t_d[-1]) - float(t_d[0])) > 1e-3:
        tc_lin = t_d - float(np.mean(t_d))
        denom_lin = float(np.dot(tc_lin, tc_lin))
        slope_lin = float(np.dot(tc_lin, dpsi_act - float(np.mean(dpsi_act)))) / max(denom_lin, 1e-12)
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

    t_start = math.floor(float(t_d[0]) / _MAG_BLOCK_S) * _MAG_BLOCK_S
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
    """Detect mid-session physical strap slips via common-time incident-edge consensus."""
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
        if len(series_list) < len(inc_edges):
            continue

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
    """Detect mid-session pitch/roll physical strap slips via yaw-invariant g_pcb(t)."""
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
    t_origin = math.floor(t_start / _GPCB_BLOCK_S) * _GPCB_BLOCK_S
    n_blk = int(math.floor((t_end - t_origin) / _GPCB_BLOCK_S))
    if n_blk < 2 * min_stand_blocks_side:
        return []

    b_t0: list[float] = []
    b_t1: list[float] = []
    b_g: dict[str, list[np.ndarray]] = {s: [] for s in active_imus}
    for bi in range(n_blk):
        ts0 = t_origin + bi * _GPCB_BLOCK_S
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


def _detect_body_gpcb_bursts(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    *,
    exclude_sensors: set[str] | None = None,
    min_iso_block_deg: float = _GPCB_BURST_MIN_ISO_BLOCK_DEG,
    min_max_iso_deg: float = _GPCB_BURST_MIN_MAX_ISO_DEG,
    min_blocks: int = _GPCB_BURST_MIN_BLOCKS,
) -> list[dict[str, Any]]:
    """Detect transient orientation corruption bursts across ALL 7 body IMUs via g_pcb(t)."""
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n = t_grid.size
    geom = pipe.get("copies", {}).get("geom", {})
    r5 = pipe.get("r5", {})
    mg = pipe.get("r6", {}).get("band_masks", {}).get("masks", {}).get("geom", {})
    excl = exclude_sensors or set()
    active_imus = [
        s for s in r8_out.get("active_imus", [])
        if s in _GPCB_BODY_SLOTS and s in geom and "R_so3" in geom[s] and s in mg
    ]
    scan_slots = [s for s in _GPCB_BODY_SLOTS if s in active_imus and s not in excl]
    if n < 100 or len(active_imus) < 4 or not scan_slots:
        return []

    dt_med = float(np.median(np.diff(t_grid))) if n > 1 else 0.01
    blk_n = max(10, int(round(_GPCB_BURST_BLOCK_S / max(dt_med, 1e-4))))
    n_blk = n // blk_n
    if n_blk < 6:
        return []

    ns = np.asarray(r5.get("non_seated_w", np.ones(n)), dtype=np.float64)
    pl_l = np.asarray(r5.get("planted_L_w", np.zeros(n)), dtype=np.float64)
    pl_r = np.asarray(r5.get("planted_R_w", np.zeros(n)), dtype=np.float64)
    drop_f = np.asarray(r5.get("diagnostics", {}).get("drop_frac", np.zeros(n)), dtype=np.float64)
    drop_f = np.where(np.isfinite(drop_f), drop_f, 1.0)
    up_dbl = (np.abs(drop_f) < 0.03) & (ns > 0.70) & (pl_l > 0.50) & (pl_r > 0.50)

    t_b0 = np.array([float(t_grid[b * blk_n]) for b in range(n_blk)], dtype=np.float64)
    t_b1 = np.array([float(t_grid[min(n - 1, (b + 1) * blk_n - 1)]) for b in range(n_blk)], dtype=np.float64)

    slot_dev: dict[str, np.ndarray] = {}
    slot_ok: dict[str, np.ndarray] = {}
    for s in active_imus:
        g_loc = np.asarray(geom[s]["R_so3"], dtype=np.float64)[:, 1, :]
        ok_s = np.asarray(mg[s]["obs_ok"], dtype=bool) & np.all(np.isfinite(g_loc), axis=1) & up_dbl
        g_blk = np.full((n_blk, 3), np.nan, dtype=np.float64)
        ok_b = np.zeros(n_blk, dtype=bool)
        for b in range(n_blk):
            sl = slice(b * blk_n, (b + 1) * blk_n)
            m = ok_s[sl]
            if int(np.sum(m)) >= blk_n // 2:
                gm = np.mean(g_loc[sl][m], axis=0)
                gn = float(np.linalg.norm(gm))
                if math.isfinite(gn) and gn > 0.90:
                    gm = gm / gn
                    angs = np.degrees(np.arccos(np.clip(g_loc[sl][m] @ gm, -1.0, 1.0)))
                    if float(np.percentile(angs, 90)) < 3.5:
                        g_blk[b] = gm
                        ok_b[b] = True
        if int(np.sum(ok_b)) < 6:
            slot_dev[s] = np.full(n_blk, np.nan, dtype=np.float64)
            slot_ok[s] = ok_b
            continue
        g_med = np.median(g_blk[ok_b], axis=0)
        g_med /= max(float(np.linalg.norm(g_med)), 1e-12)
        dev = np.full(n_blk, np.nan, dtype=np.float64)
        dev[ok_b] = np.degrees(np.arccos(np.clip(g_blk[ok_b] @ g_med, -1.0, 1.0)))
        slot_dev[s] = dev
        slot_ok[s] = ok_b

    bursts: list[dict[str, Any]] = []
    for s in scan_slots:
        ok = slot_ok[s]
        if int(np.sum(ok)) < 6:
            continue
        peers = [p for p in active_imus if p != s]
        adj_slots = _GPCB_ADJ_MAP.get(s, ())
        iso = np.full(n_blk, np.nan, dtype=np.float64)
        for b in range(n_blk):
            if not ok[b]:
                continue
            p_vals = [float(slot_dev[p][b]) for p in peers if slot_ok[p][b]]
            if not p_vals:
                continue
            ref_vals = [float(np.median(p_vals))]
            for nb in adj_slots:
                if nb in slot_ok and slot_ok[nb][b]:
                    ref_vals.append(float(slot_dev[nb][b]))
            iso[b] = float(slot_dev[s][b]) - max(ref_vals)

        valid_b = np.where(np.isfinite(iso))[0]
        if valid_b.size < 6:
            continue
        hi_v = iso[valid_b] >= min_iso_block_deg
        k = 0
        nv = int(valid_b.size)
        while k < nv:
            if not hi_v[k]:
                k += 1
                continue
            run = [int(valid_b[k])]
            k2 = k + 1
            while k2 < nv and hi_v[k2] and (t_b0[int(valid_b[k2])] - t_b1[run[-1]]) <= _GPCB_BURST_MAX_GAP_S:
                run.append(int(valid_b[k2]))
                k2 += 1
            k = k2
            if len(run) < min_blocks or len(run) > _GPCB_BURST_MAX_FRAC * nv:
                continue
            run_iso = iso[run]
            max_iso = float(np.max(run_iso))
            med_iso = float(np.median(run_iso))
            if max_iso < min_max_iso_deg:
                continue
            run_set = set(run)
            bg_idx = [int(b_i) for b_i in valid_b if int(b_i) not in run_set]
            if len(bg_idx) < 4:
                continue
            bg_med = float(np.median(slot_dev[s][bg_idx]))
            if bg_med > _GPCB_MAX_WITHIN_MED_DEG or (med_iso / max(bg_med, 1.0)) < 6.0:
                continue
            b_first = run[0]
            b_last = run[-1]
            t_s0 = float(t_b0[b_first])
            for bp in range(b_first - 1, -1, -1):
                if np.isfinite(iso[bp]) and iso[bp] < 5.0:
                    t_s0 = max(float(t_b0[b_first]) - _GPCB_BURST_PAD_CAP_S, float(t_b1[bp]))
                    break
            t_s1 = float(t_b1[b_last])
            for bn in range(b_last + 1, n_blk):
                if np.isfinite(iso[bn]) and iso[bn] < 5.0:
                    t_s1 = min(float(t_b1[b_last]) + _GPCB_BURST_PAD_CAP_S, float(t_b0[bn]))
                    break
            kind_s = "gpcb_torso_burst" if s in _GPCB_TORSO_SLOTS else "gpcb_leg_burst"
            bursts.append({
                "kind": kind_s,
                "sensor": s,
                "t_s": float(t_s0),
                "t_slip_s": float(t_s0),
                "t_start_s": float(t_s0),
                "t_end_s": float(t_s1),
                "max_iso_deg": float(max_iso),
                "med_iso_deg": float(med_iso),
                "n_blocks": int(len(run)),
                "mask_side": "window",
                "mask_keys": list(_SENSOR_MASK_KEYS.get(s, ())),
            })

    return bursts


_detect_leg_gpcb_bursts = _detect_body_gpcb_bursts


def _detect_channel_magnitude_steps(
    ch_name: str,
    ch_data: dict[str, Any],
    *,
    cusum_k: float,
    cusum_h: float,
) -> dict[str, Any] | None:
    """Detect persistent step/burst glitches on a single non-floor channel via 0.5 s CUSUM+GLR."""
    flags = _channel_flags(ch_name)
    if flags["is_floor_sensitive"]:
        return None
    rw_raw = np.asarray(ch_data["raw_whitened"], dtype=np.float64)
    wb = np.asarray(ch_data["w_bal"], dtype=np.float64)
    ts = np.asarray(ch_data["t_s"], dtype=np.float64)
    rw_unnorm = rw_raw[:, None] if rw_raw.ndim == 1 else rw_raw
    rw = _normalize_svf_rw_by_drive(ch_name, ch_data, rw_unnorm)
    finite = np.all(np.isfinite(rw), axis=1) & np.isfinite(wb) & np.isfinite(ts)
    act = finite & (wb > 1e-12)
    if int(np.sum(act)) < 200:
        return None
    mag = np.sqrt(np.mean(rw[act] * rw[act], axis=1))
    t_a = ts[act]
    t0_raw = float(t_a[0])
    t1 = float(t_a[-1])
    if (t1 - t0_raw) < 12.0:
        return None
    t0 = math.floor(t0_raw / _MAG_BLOCK_S) * _MAG_BLOCK_S

    n_blk = max(8, int(math.ceil((t1 - t0) / _MAG_BLOCK_S)))
    b_idx = np.clip(((t_a - t0) / _MAG_BLOCK_S).astype(np.int64), 0, n_blk - 1)
    cnt = np.bincount(b_idx, minlength=n_blk)
    s_m = np.bincount(b_idx, weights=mag, minlength=n_blk)
    good = cnt >= 5
    if int(np.sum(good)) < 2 * _MAG_MIN_BLOCKS_SIDE + 2:
        return None
    good_bins = np.where(good)[0]
    b_t = t0 + (good_bins + 0.5) * _MAG_BLOCK_S
    b_v = s_m[good] / cnt[good]
    n = b_v.size

    med, mad = _robust_med_mad(b_v)
    q25 = float(np.percentile(b_v, 25))
    sig_base = max(mad, 0.25 * max(med, 0.20), 0.15)
    z_cusum = (b_v - med) / sig_base
    cusum_stat, _ci, cdir = _vectorized_two_sided_cusum(z_cusum, k=cusum_k, h=cusum_h)
    if cusum_stat < cusum_h or cdir == 0:
        return None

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

    high_thr = max(flags["abs_floor"], _MAG_MIN_STEP_RATIO * max(med, q25, 0.25))
    hi = b_v > high_thr
    if int(np.sum(hi)) >= _MAG_MIN_BLOCKS_SIDE and int(np.sum(~hi)) >= _MAG_MIN_BLOCKS_SIDE:
        # Count consecutive high bins using the true fixed 0.50 s clock-bin index
        # so empty gaps never get bridged into a single burst.
        hi_idx = np.flatnonzero(hi)
        hi_bins = good_bins[hi_idx]
        brk = np.where(np.diff(hi_bins) != 1)[0] + 1
        runs = np.split(hi_idx, brk)
        best_run = max(runs, key=lambda r: r.size)
        st_i = int(best_run[0])
        en_i = int(best_run[-1]) + 1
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


def _tri_double_integral_y(
    a: np.ndarray,
    ok: np.ndarray,
    half_n: int,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = a.size
    w_len = 2 * half_n + 1
    valid = np.zeros(n, dtype=bool)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < w_len or half_n < 1:
        return out, valid
    m = np.arange(-half_n, half_n + 1, dtype=np.float64)
    ker = 0.5 * (half_n - np.abs(m)) * (dt * dt)
    ok_f = ok & np.isfinite(a)
    cs = np.concatenate(([0], np.cumsum(ok_f.astype(np.int64))))
    full_ok = (cs[w_len:] - cs[:-w_len]) == w_len
    valid[half_n:n - half_n] = full_ok
    conv = np.convolve(np.where(ok_f, a, 0.0), ker, mode="valid")
    out[half_n:n - half_n] = np.where(full_ok, conv, np.nan)
    return out, valid


def _delta_T(f: np.ndarray, half_n: int) -> np.ndarray:
    out = np.full(f.shape, np.nan, dtype=np.float64)
    if f.shape[0] >= 2 * half_n + 1 and half_n >= 1:
        out[half_n:-half_n] = f[half_n:-half_n] - 0.5 * (f[:-2 * half_n] + f[2 * half_n:])
    return out


def _same_sign_min(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    same = np.isfinite(a) & np.isfinite(b) & ((a * b) > 0.0)
    out = np.zeros_like(a, dtype=np.float64)
    out[same] = np.sign(a[same]) * np.minimum(np.abs(a[same]), np.abs(b[same]))
    return out


def _detect_vertical_hmd_warps(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Detect smooth vertical HMD optical warps (5d) across T=2.0 s, T=6.0 s, and floor steps."""
    diag: dict[str, Any] = {
        "evaluated": False,
        "tau_ms": 0.0,
        "tau_saturated": False,
        "max_corr_2s_cm": 0.0,
        "max_corr_6s_cm": 0.0,
        "max_sole_step_cm": 0.0,
    }
    t = np.asarray(pipe.get("t_grid_s", np.zeros(0)), dtype=np.float64)
    n = t.size
    geom = pipe.get("copies", {}).get("geom", {})
    b35 = pipe.get("copies", {}).get("body_3_5hz", {})
    a15 = pipe.get("copies", {}).get("arm_1_5hz", {})
    r5 = pipe.get("r5", {})
    if n < 250 or "HEAD" not in geom or "CHEST" not in geom or "CHEST" not in b35 or "HEAD" not in a15:
        return [], diag

    dt = float(np.median(np.diff(t)))
    if not (0.002 <= dt <= 0.05):
        return [], diag

    bones = r8_out.get("bones_m", {})
    if "neckLength" not in bones or "headShift" not in bones:
        return [], diag
    try:
        fk = compute_body_fk(pipe, r8_out)
    except Exception:
        return [], diag
    joints = fk.get("joints_m", {})
    if "sole_L" not in joints or "sole_R" not in joints:
        return [], diag

    u_head = np.array([0.0, -float(bones["neckLength"]), float(bones["headShift"])], dtype=np.float64)
    p_h_y = np.asarray(geom["HEAD"]["pos_xyz_m"][:, 1], dtype=np.float64)
    p_h_y_sm = np.asarray(a15["HEAD"]["pos_xyz_m"][:, 1], dtype=np.float64)
    v_h_y = np.gradient(p_h_y_sm, dt)
    R_h_y = np.asarray(geom["HEAD"]["R_so3"][:, 1, :], dtype=np.float64)
    R_c_y = np.asarray(geom["CHEST"]["R_so3"][:, 1, :], dtype=np.float64)
    a_c_y = np.asarray(b35["CHEST"]["lin_acc"][:, 1], dtype=np.float64)
    ok_h = (
        np.asarray(geom["HEAD"]["observed_mask"], dtype=bool)
        & np.isfinite(p_h_y)
        & np.isfinite(v_h_y)
        & np.all(np.isfinite(R_h_y), axis=1)
    )
    ok_c = (
        ok_h
        & np.asarray(geom["CHEST"]["observed_mask"], dtype=bool)
        & np.asarray(b35["CHEST"]["deriv_observed_mask"], dtype=bool)
        & np.isfinite(a_c_y)
        & np.all(np.isfinite(R_c_y), axis=1)
    )

    h2 = int(round(0.5 * _VWARP_SHORT_T_S / dt))
    I2, val2 = _tri_double_integral_y(a_c_y, ok_c, h2, dt)
    p_nk_h_y = p_h_y + R_h_y @ u_head
    d_ph2 = _delta_T(p_nk_h_y, h2)
    d_vh2 = _delta_T(v_h_y, h2)
    d_Rc2 = np.column_stack([_delta_T(R_c_y[:, k], h2) for k in range(3)])
    mf = val2 & np.isfinite(d_ph2) & np.isfinite(d_vh2) & np.all(np.isfinite(d_Rc2), axis=1)
    if int(np.sum(mf)) < 100:
        return [], diag

    X = np.column_stack([d_Rc2[mf], -d_vh2[mf], np.ones(int(np.sum(mf)), dtype=np.float64)])
    y_vec = (d_ph2 + I2)[mf]
    w = np.ones(y_vec.size, dtype=np.float64)
    ridge = np.diag([1e-3, 1e-3, 1e-3, 1e-2, 1e-6])
    th = np.zeros(5, dtype=np.float64)
    for _ in range(15):
        A = (X * w[:, None]).T @ X + ridge
        b_rhs = (X * w[:, None]).T @ y_vec
        try:
            th = np.linalg.solve(A, b_rhs)
        except np.linalg.LinAlgError:
            return [], diag
        th[3] = float(np.clip(th[3], -_VWARP_TAU_BOUND_S, _VWARP_TAU_BOUND_S))
        res_y = y_vec - X @ th
        w = 1.0 / (1.0 + (res_y / 0.012) ** 2)

    u_c = th[:3].copy()
    tau_s = float(th[3])
    if float(np.linalg.norm(u_c)) > 0.35:
        u_c *= 0.35 / float(np.linalg.norm(u_c))

    diag["evaluated"] = True
    diag["tau_ms"] = round(tau_s * 1000.0, 2)

    if abs(tau_s) >= _VWARP_TAU_SAT_FAILSAFE_S:
        diag["tau_saturated"] = True
        return [], diag

    # Exact shifted evaluation eliminates 0.5*tau^2*a Taylor truncation at large tau.
    # Require both bracketing knots of t_sh to be valid for ok_h and p_nk_h_y (zero 0.0 m fill).
    t_sh = np.clip(t + tau_s, t[0], t[-1])
    fin_nk_h = np.isfinite(p_nk_h_y)
    ok_sh = (
        (np.interp(t_sh, t, ok_h.astype(np.float64)) >= 1.0 - 1e-9)
        & (np.interp(t_sh, t, fin_nk_h.astype(np.float64)) >= 1.0 - 1e-9)
    )
    p_h_y_sh = np.full(n, np.nan, dtype=np.float64)
    p_nk_h_sh = np.full(n, np.nan, dtype=np.float64)
    if np.any(ok_h) and np.any(ok_sh):
        idx_h_ok = np.flatnonzero(ok_h)
        p_h_y_sh[ok_sh] = np.interp(t_sh[ok_sh], t[idx_h_ok], p_h_y[idx_h_ok])
    fin_nk_valid = ok_h & fin_nk_h
    if np.any(fin_nk_valid) and np.any(ok_sh):
        idx_nk_ok = np.flatnonzero(fin_nk_valid)
        p_nk_h_sh[ok_sh] = np.interp(t_sh[ok_sh], t[idx_nk_ok], p_nk_h_y[idx_nk_ok])
    dp_h_tau = np.where(ok_sh & ok_h, p_h_y_sh - p_h_y, np.nan)

    pl_L = np.asarray(r5.get("planted_L_w", np.zeros(n)), dtype=np.float64)
    pl_R = np.asarray(r5.get("planted_R_w", np.zeros(n)), dtype=np.float64)
    ns = np.asarray(r5.get("non_seated_w", np.ones(n)), dtype=np.float64)
    pl_L_ok = (pl_L > 0.5) & (ns > 0.5)
    pl_R_ok = (pl_R > 0.5) & (ns > 0.5)

    p_sole_L = np.asarray(joints["sole_L"][:, 1], dtype=np.float64) + dp_h_tau
    p_sole_R = np.asarray(joints["sole_R"][:, 1], dtype=np.float64) + dp_h_tau

    warps: list[dict[str, Any]] = []

    def _scan_scale(T_s: float, min_cm: float, tag: str) -> float:
        H = int(round(0.5 * T_s / dt))
        if n < 2 * H + 10:
            return 0.0
        Ic, valc = _tri_double_integral_y(a_c_y, ok_c, H, dt)
        ech_raw = _delta_T(p_nk_h_sh, H) - _delta_T(R_c_y @ u_c, H) + Ic
        ok_sh_win = np.zeros(n, dtype=bool)
        ok_sh_win[H:-H] = ok_sh[H:-H] & ok_sh[:-2 * H] & ok_sh[2 * H:]
        m_v = valc & ok_sh_win & np.isfinite(ech_raw)
        if int(np.sum(m_v)) < 50:
            return 0.0
        med_e = float(np.median(ech_raw[m_v]))
        ech_cm = np.where(m_v, (ech_raw - med_e) * 100.0, np.nan)
        mad_ech = 1.4826 * float(np.median(np.abs(ech_cm[m_v])))

        d_sL = _delta_T(p_sole_L, H) * 100.0
        d_sR = _delta_T(p_sole_R, H) * 100.0
        ok_sL = np.zeros(n, dtype=bool)
        ok_sR = np.zeros(n, dtype=bool)
        ok_sL[H:-H] = (
            pl_L_ok[H:-H] & pl_L_ok[:-2 * H] & pl_L_ok[2 * H:]
            & ok_sh_win[H:-H]
            & np.isfinite(d_sL[H:-H])
        )
        ok_sR[H:-H] = (
            pl_R_ok[H:-H] & pl_R_ok[:-2 * H] & pl_R_ok[2 * H:]
            & ok_sh_win[H:-H]
            & np.isfinite(d_sR[H:-H])
        )
        esole = np.full(n, np.nan, dtype=np.float64)
        both = ok_sL & ok_sR
        esole[both] = 0.5 * (d_sL[both] + d_sR[both])
        esole[ok_sL & ~ok_sR] = d_sL[ok_sL & ~ok_sR]
        esole[ok_sR & ~ok_sL] = d_sR[ok_sR & ~ok_sL]

        fin_s = np.isfinite(esole)
        if int(np.sum(fin_s)) < 20:
            return 0.0
        mad_sole = 1.4826 * float(np.median(np.abs(esole[fin_s])))

        cc = _same_sign_min(ech_cm, esole)
        abs_cc = np.abs(cc)
        max_v = float(np.max(abs_cc))
        z_ech = abs_cc / max(mad_ech, 0.25)
        z_sole = abs_cc / max(mad_sole, 0.25)

        trig = (abs_cc >= min_cm) & (z_ech >= _VWARP_MIN_Z_ECH) & (z_sole >= _VWARP_MIN_Z_SOLE)
        if not np.any(trig):
            return max_v

        gap_n = max(1, int(round(1.0 / dt)))
        idx_tr = np.flatnonzero(trig)
        splits = np.where(np.diff(idx_tr) > gap_n)[0] + 1
        groups = np.split(idx_tr, splits)
        for grp in groups:
            if grp.size == 0:
                continue
            pk_i = int(grp[int(np.argmax(abs_cc[grp]))])
            pk_val = float(cc[pk_i])
            half_thr = max(1.5, 0.5 * abs(pk_val))
            i0_w = int(grp[0])
            while i0_w > 0 and abs_cc[i0_w - 1] >= half_thr and (cc[i0_w - 1] * pk_val) > 0.0:
                i0_w -= 1
            i1_w = int(grp[-1])
            while i1_w < n - 1 and abs_cc[i1_w + 1] >= half_thr and (cc[i1_w + 1] * pk_val) > 0.0:
                i1_w += 1
            t_s0 = max(float(t[0]), float(t[i0_w]) - _VWARP_PAD_S)
            t_s1 = min(float(t[-1]), float(t[i1_w]) + _VWARP_PAD_S)
            warps.append({
                "kind": f"vertical_hmd_warp_{tag}",
                "scale_s": float(T_s),
                "peak_cm": round(pk_val, 3),
                "peak_t_s": round(float(t[pk_i]), 2),
                "z_ech": round(float(z_ech[pk_i]), 2),
                "z_sole": round(float(z_sole[pk_i]), 2),
                "tau_ms": round(tau_s * 1000.0, 2),
                "t_start_s": float(t_s0),
                "t_end_s": float(t_s1),
                "mask_side": "window",
                "mask_keys": list(_VWARP_MASK_KEYS),
            })
        return max_v

    diag["max_corr_2s_cm"] = round(_scan_scale(_VWARP_SHORT_T_S, _VWARP_SHORT_MIN_CM, "2s"), 3)
    diag["max_corr_6s_cm"] = round(_scan_scale(_VWARP_LONG_T_S, _VWARP_LONG_MIN_CM, "6s"), 3)

    drop_f = np.asarray(r5.get("diagnostics", {}).get("drop_frac", np.zeros(n)), dtype=np.float64)
    up_ok = (
        (np.abs(drop_f) < 0.08)
        & (ns > 0.70)
        & (pl_L > 0.50)
        & (pl_R > 0.50)
        & ok_sh
        & np.isfinite(p_sole_L)
        & np.isfinite(p_sole_R)
    )
    blk_n = max(10, int(round(0.50 / dt)))
    nb = n // blk_n
    b_t0: list[float] = []
    b_t1: list[float] = []
    b_sL: list[float] = []
    b_sR: list[float] = []
    for bi in range(nb):
        sl = slice(bi * blk_n, (bi + 1) * blk_n)
        m = up_ok[sl]
        if int(np.sum(m)) >= blk_n // 2:
            b_t0.append(float(t[bi * blk_n]))
            b_t1.append(float(t[min(n - 1, (bi + 1) * blk_n - 1)]))
            b_sL.append(float(np.median(p_sole_L[sl][m])) * 100.0)
            b_sR.append(float(np.median(p_sole_R[sl][m])) * 100.0)
    W = len(b_t0)
    min_side = 3
    if W >= 2 * min_side + 2:
        aL = np.asarray(b_sL, dtype=np.float64)
        aR = np.asarray(b_sR, dtype=np.float64)
        bt0 = np.asarray(b_t0, dtype=np.float64)
        bt1 = np.asarray(b_t1, dtype=np.float64)
        best_step = 0.0
        best_k = -1
        best_wmed = 99.0
        best_snr = 0.0
        best_signed = 0.0
        for k in range(min_side, W - min_side + 1):
            m1L, m2L = float(np.median(aL[:k])), float(np.median(aL[k:]))
            m1R, m2R = float(np.median(aR[:k])), float(np.median(aR[k:]))
            dL = m2L - m1L
            dR = m2R - m1R
            if dL * dR <= 0.0:
                continue
            step = min(abs(dL), abs(dR))
            if step > best_step:
                sp = max(
                    float(np.median(np.abs(aL[:k] - m1L))),
                    float(np.median(np.abs(aL[k:] - m2L))),
                    float(np.median(np.abs(aR[:k] - m1R))),
                    float(np.median(np.abs(aR[k:] - m2R))),
                ) * 1.4826
                snr = step / max(sp, 0.5)
                best_step = step
                best_k = k
                best_wmed = sp
                best_snr = snr
                best_signed = math.copysign(step, dL)
        diag["max_sole_step_cm"] = round(best_step, 3)
        if (
            best_k > 0
            and best_step >= _VWARP_STEP_MIN_CM
            and best_wmed <= _VWARP_STEP_MAX_WMED_CM
            and best_snr >= _VWARP_STEP_MIN_SNR
        ):
            t0_stand = float(r5.get("stand_anchor", {}).get("t0_s", 0.5 * (t[0] + t[-1])))
            t_mid = 0.5 * (float(bt1[best_k - 1]) + float(bt0[best_k]))
            m1_avg = 0.5 * (float(np.median(aL[:best_k])) + float(np.median(aR[:best_k])))
            m2_avg = 0.5 * (float(np.median(aL[best_k:])) + float(np.median(aR[best_k:])))
            a_avg = 0.5 * (aL + aR)
            band = max(1.5, 0.15 * best_step)
            k_lo = best_k - 1
            while k_lo > 0 and abs(a_avg[k_lo] - m1_avg) > band:
                k_lo -= 1
            k_hi = best_k
            while k_hi < W - 1 and abs(a_avg[k_hi] - m2_avg) > band:
                k_hi += 1
            if t0_stand >= t_mid:
                t_s0 = float(t[0])
                t_s1 = min(float(t[-1]), float(bt0[k_hi]) + _VWARP_PAD_S)
                mside = "pre"
            else:
                t_s0 = max(float(t[0]), float(bt1[k_lo]) - _VWARP_PAD_S)
                t_s1 = float(t[-1])
                mside = "post"
            warps.append({
                "kind": "vertical_hmd_warp_step",
                "scale_s": 0.0,
                "peak_cm": round(best_signed, 3),
                "peak_t_s": round(t_mid, 2),
                "within_med_cm": round(best_wmed, 3),
                "snr": round(best_snr, 2),
                "tau_ms": round(tau_s * 1000.0, 2),
                "t_start_s": float(t_s0),
                "t_end_s": float(t_s1),
                "mask_side": "window",
                "step_side": mside,
                "mask_keys": list(_VWARP_MASK_KEYS),
            })

    return warps, diag


def _hip_socket_agrees(
    r8_out: dict[str, Any],
    in_bout: np.ndarray,
    side: str,
    torso: str,
    paired: bool,
    grid_s: np.ndarray,
) -> np.ndarray | None:
    """Return only simultaneous rows supported by torso, peer and knee."""
    ctx = r8_out.get("state_meta", {}).get("ctx")
    if ctx is None:
        return None
    thigh = f"{side}_TH"
    other = "R" if side == "L" else "L"
    channels = r8_out["residuals"]["channels"]
    name = f"SVF_HIP_{thigh}"
    adjacent = (f"SVF_HIP_{other}_TH", torso, f"SVF_{thigh}_{side}_SH")
    edge = channels[name]

    # R8 SVF edges share idx_S. R12 independently visits the complete grid.
    # Require the actual simultaneous support, including spacing. Short islands
    # below a magnitude-detector block cannot by themselves clear a walk.
    idx = ctx["idx_S"]
    target = in_bout[idx] & np.isfinite(edge["w_bal"]) & (edge["w_bal"] > _EPS)
    rows = target.copy()
    for key in adjacent:
        ch = channels[key]
        rows &= np.isfinite(ch["w_bal"]) & (ch["w_bal"] > _EPS)
    common = np.zeros_like(in_bout)
    common[idx[rows]] = True
    ends = np.flatnonzero(np.diff(np.r_[False, common, False])).reshape(-1, 2)
    for lo, hi in ends:
        if grid_s[hi - 1] - grid_s[lo] + (grid_s[1] - grid_s[0]) < _MAG_BLOCK_S - _EPS:
            common[lo:hi] = False
    rows = common[idx]
    if 2 * np.count_nonzero(rows) <= np.count_nonzero(in_bout):
        return None

    def energy(a: np.ndarray) -> float:
        return float(np.sum(a * a))

    e, opposite, n, k = (
        channels[key]["raw_whitened"][rows] * channels[key]["sigma"]
        for key in (name, *adjacent)
    )
    if not all(np.all(np.isfinite(a)) for a in (e, opposite, n, k)):
        return None
    err = energy(e)
    if not 2.0 * err > energy(edge["raw_whitened"][target] * edge["sigma"]):
        return None

    # The R8 hip lever is already transported by unprojected R_lin'' and
    # R_stand.T in kt_S. Recover the other socket from e = a_hip - a_thigh.
    x = r8_out["state_vector"]
    im = ctx["idx_map"]
    i = ctx["slot_idx"]["HIP"]
    us, _ = im["u_slices"][("HIP", thigh)]
    u = _compute_r_right(ctx, x)["HIP"] @ x[us:us + 3]
    yaw = x[im["phi_start"] + i] - _eval_drift(ctx, i, ctx["b_S"][rows], x)
    p = _rot_y_vec_batch(yaw, ctx["a_S"]["HIP"][rows] + ctx["kt_S"]["HIP"][rows] @ u)
    c = p - e

    # Most of each path's varying signal must agree. A local sensor error
    # enters consecutive parent-minus-child edges with opposite signs.
    # At the knee, test all directions: high swing power on another axis
    # can hide an isolated thigh fault in the sum of squared errors.
    bypass = e + k
    if (
        2.0 * err < energy(p - p.mean(axis=0))
        and 2.0 * err < energy(c - c.mean(axis=0))
        and np.linalg.eigvalsh(bypass.T @ bypass - e.T @ e)[0] > 0.0
        and (paired or (err <= energy(e + n) and energy(opposite) <= energy(opposite + n)))
    ):
        return common
    return None


def _shared_hip_motion(
    pipe: dict[str, Any],
    scores: list[dict[str, Any]],
    decision: dict[str, Any],
    events: list[Any],
    grid_bouts: np.ndarray,
    r8_out: dict[str, Any] | None = None,
    segment_mask: dict[str, np.ndarray] | None = None,
) -> None:
    """Check all hip recoveries independently, including paired rejections."""
    sides = ("SVF_HIP_L_TH", "SVF_HIP_R_TH")
    pos = {s["channel"]: i for i, s in enumerate(scores)}
    if not all(name in pos for name in sides):
        return
    rejected = decision["rejected"]
    candidates = rejected[pos[sides[0]]] | rejected[pos[sides[1]]]
    if not candidates.any():
        return
    neighbors = ("SVF_CHEST_HIP", "SVF_WAIST_HIP", "SVF_L_TH_L_SH", "SVF_R_TH_R_SH")
    if segment_mask is None:
        segment_mask = {}
    t_grid_ev = pipe.get("t_grid_s")
    blocked = np.zeros_like(grid_bouts, dtype=bool)
    relevant_keys = set(sides + neighbors)
    for event in events:
        if isinstance(event, str):
            if event in relevant_keys:
                return
            continue
        keys = event.get("mask_keys", (event.get("mask_key"),))
        relevant = set(keys).intersection(relevant_keys)
        if not relevant:
            continue
        # A persistent shift changes the attachment represented by the fit.
        if event.get("mask_side") != "window":
            return
        # A local magnitude change can move its own detected endpoints.
        # Do not let a good average excuse a potentially mixed bout.
        if t_grid_ev is None:
            return
        blocked |= _step_mask(event, t_grid_ev)
    hip = pipe["copies"]["body_3_5hz"]["HIP"]
    valid = np.asarray(pipe["r6"]["band_masks"]["masks"]["body_3_5hz"]["HIP"]["deriv_ok"], dtype=bool)
    a2 = np.sum(np.asarray(hip["lin_acc"], dtype=np.float64) ** 2, axis=1)
    valid = valid & np.isfinite(a2)

    sc_l = scores[pos[sides[0]]]
    sc_r = scores[pos[sides[1]]]

    for b in np.flatnonzero(candidates):
        in_bout = grid_bouts == b
        if np.any(blocked & in_bout):
            continue
        inside = valid & in_bout
        outside = valid & (grid_bouts != b)
        if not inside.any() or not outside.any() or a2[inside].mean() <= a2[outside].mean():
            continue

        paired = rejected[pos[sides[0]], b] and rejected[pos[sides[1]], b]
        if max(float(sc_l["rms"][b]), float(sc_r["rms"][b])) > _SHARED_HIP_MAX_RMS:
            continue

        def _suspect(name: str, is_torso_hip: bool = False) -> bool:
            if name not in pos:
                return False
            idx_n = pos[name]
            if rejected[idx_n, b]:
                return True
            sc_n = scores[idx_n]
            has_d = sc_n.get("has_data")
            if has_d is not None and not bool(has_d[b]):
                return False
            zs = sc_n.get("z_score")
            if zs is not None and float(zs[b]) >= _SHARED_HIP_NEIGHBOR_Z_MAX:
                return True
            if is_torso_hip and "rms" in sc_n and "med_rms" in sc_n:
                rn = float(sc_n["rms"][b])
                mn = float(sc_n["med_rms"])
                if rn >= _SHARED_HIP_TORSO_RMS_MIN and (rn / max(mn, 0.08)) > _SHARED_HIP_TORSO_RATIO_MAX:
                    return True
            return False

        torso = "SVF_WAIST_HIP" if "SVF_WAIST_HIP" in pos else "SVF_CHEST_HIP"
        if torso not in pos or _suspect(torso, is_torso_hip=True) or not scores[pos[torso]]["has_data"][b]:
            continue
        for side, name in zip(("L", "R"), sides):
            knee = f"SVF_{side}_TH_{side}_SH"
            if not rejected[pos[name], b] or knee not in pos:
                continue
            if rejected[pos[knee], b] or not scores[pos[knee]]["has_data"][b]:
                continue
            if paired:
                # A quiet shared hip error can cancel with either torso residual.
                # Apply the paired bounds per thigh and always test its own knee.
                sc = scores[pos[name]]
                ratio = float(sc["rms"][b]) / max(float(sc["med_rms"]), 0.15)
                if ratio > _SHARED_HIP_MAX_RATIO or _suspect(knee):
                    continue
            if r8_out is None or t_grid_ev is None:
                continue
            support = _hip_socket_agrees(r8_out, in_bout, side, torso, paired, t_grid_ev)
            if support is None:
                continue
            rejected[pos[name], b] = False
            missing = in_bout & ~support
            if np.any(missing):
                if name not in segment_mask:
                    segment_mask[name] = np.ones_like(in_bout)
                segment_mask[name][missing] = False

    decision["rejected_bouts"] = [
        row for row in decision["rejected_bouts"]
        if (row["channel"] not in pos) or rejected[pos[row["channel"]], row["bout_idx"]]
    ]
    decision["r8_rejected"] = bool(segment_mask) or any(
        rejected[i].any() for i, sc in enumerate(scores) if not sc["is_arm"]
    ) or bool(np.any(decision.get("head_promoted", False)))


def _resolve_end_of_capture_slips(
    pipe: dict[str, Any],
    active_slips: list[dict[str, Any]],
    t_grid: np.ndarray,
) -> tuple[dict[str, bool], list[dict[str, Any]]]:
    """Enforce end-of-capture attachment validity contract on persistent post-slips."""
    stale_map: dict[str, bool] = {}
    warnings: list[dict[str, Any]] = []
    if not active_slips or t_grid.size < 2:
        return stale_map, warnings

    dt_eff = float(np.median(np.diff(t_grid)))
    t_end = float(t_grid[-1])
    r5 = pipe.get("r5", {})
    mg = pipe.get("r6", {}).get("band_masks", {}).get("masks", {}).get("geom", {})
    still = np.asarray(r5.get("body_still_w", np.zeros(t_grid.size)), dtype=np.float64)
    non_seat = np.asarray(r5.get("non_seated_w", np.ones(t_grid.size)), dtype=np.float64)
    drop_f = np.asarray(r5.get("diagnostics", {}).get("drop_frac", np.zeros(t_grid.size)), dtype=np.float64)
    drop_f = np.where(np.isfinite(drop_f), drop_f, 1.0)
    score_ts = r5.get("stand_anchor", {}).get("anchor_score_ts")
    score_arr = (
        np.asarray(score_ts, dtype=np.float64)
        if score_ts is not None and len(score_ts) == t_grid.size
        else np.ones(t_grid.size, dtype=np.float64)
    )

    for sl in active_slips:
        if sl.get("mask_side") != "post":
            continue
        t_slip = float(sl["t_slip_s"])
        if t_slip >= (t_end - _POST_SLIP_END_MARGIN_S):
            continue
        s = str(sl["sensor"])
        t_gap = sl.get("t_gap_s")
        t_post_start = float(t_gap[1]) if (isinstance(t_gap, (list, tuple)) and len(t_gap) == 2) else t_slip
        obs_ok = (
            np.asarray(mg[s]["obs_ok"], dtype=bool)
            if s in mg and "obs_ok" in mg[s]
            else np.ones(t_grid.size, dtype=bool)
        )
        post_mask = (t_grid >= t_post_start) & obs_ok
        post_clean_s = float(np.sum(post_mask)) * dt_eff
        post_dyn_s = float(np.sum(post_mask & (still < 0.70))) * dt_eff
        post_stand_mask = (
            post_mask
            & (still >= 0.55)
            & (non_seat >= 0.80)
            & (np.abs(drop_f) <= 0.07)
            & (score_arr > 0.20)
        )
        post_stand_s = float(np.sum(post_stand_mask)) * dt_eff
        post_has_stand = bool(post_stand_s >= _POST_SLIP_MIN_STAND_S)

        if (
            post_clean_s >= _POST_SLIP_MIN_CLEAN_S
            and post_dyn_s >= _POST_SLIP_MIN_DYN_S
            and post_has_stand
        ):
            sl["orig_mask_side"] = "post"
            sl["orig_t_slip_s"] = t_slip
            sl["mask_side"] = "pre"
            sl["t_slip_s"] = float(t_post_start)
            sl["t_s"] = float(t_post_start)
            sl["reanchored_post_slip"] = True
            sl["post_clean_s"] = round(post_clean_s, 2)
            sl["post_dyn_s"] = round(post_dyn_s, 2)
            sl["post_stand_s"] = round(post_stand_s, 2)
            stale_map[s] = False
        else:
            sl["reanchored_post_slip"] = False
            sl["post_clean_s"] = round(post_clean_s, 2)
            sl["post_dyn_s"] = round(post_dyn_s, 2)
            sl["post_stand_s"] = round(post_stand_s, 2)
            stale_map[s] = True
            warnings.append({
                "sensor": s,
                "kind": str(sl.get("kind", "strap_slip")),
                "t_slip_s": round(t_slip, 2),
                "post_clean_s": round(post_clean_s, 2),
                "post_dyn_s": round(post_dyn_s, 2),
                "post_has_calm_stand": post_has_stand,
                "attachment_stale_at_end": True,
                "message": (
                    f"Tracker {s} shifted at t={t_slip:.1f}s with insufficient post-slip "
                    f"clean motion/stand ({post_clean_s:.1f}s clean, {post_dyn_s:.1f}s dynamic, "
                    f"stand={post_has_stand}); pre-slip mount is stale at end of capture "
                    f"and will not be certified."
                ),
            })

    return stale_map, warnings


def _step_mask(st: dict[str, Any], times: np.ndarray) -> np.ndarray:
    if st["mask_side"] == "window":
        return (times >= st["t_start_s"]) & (times <= st["t_end_s"])
    if st["mask_side"] == "post":
        return times >= st["t_slip_s"]
    return times < st["t_slip_s"]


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
    """Run Stage R10 whole-body bad-segment rejection, slip & warp containment."""
    t0_wall = time.perf_counter()
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n_grid = t_grid.size

    bout_edges_s, boundaries_s = _build_motion_aware_bouts(
        t_grid,
        pipe["r5"],
        n_bouts_min=n_bouts_min,
        n_bouts_max=n_bouts_max,
        min_bout_s=min_bout_s,
    )
    n_bouts = max(1, int(bout_edges_s.size - 1))
    max_drop, max_tilt_deg, deep_prot = _compute_bout_deep_stats(pipe, r8_out, boundaries_s, n_bouts)

    all_channels: dict[str, dict[str, Any]] = {}
    for ch_name, ch_data in r8_out.get("residuals", {}).get("channels", {}).items():
        if ch_data.get("is_data", True):
            all_channels[ch_name] = ch_data
    if r9_out is not None:
        for side in ("L", "R"):
            arm_d = r9_out.get(side, {})
            # Provisional residuals can expose a local bad bout even when
            # the full-clip wrist failed and no arm dimensions were exported.
            if arm_d.get("available", arm_d.get("solved", False)):
                for ch_name, ch_data in arm_d.get("residuals", {}).get("channels", {}).items():
                    if ch_data.get("is_data", True):
                        all_channels[ch_name] = ch_data

    svf_slips = _detect_svf_strap_slips(pipe, r8_out, cusum_k=cusum_k, cusum_h=cusum_h)
    gpcb_slips = _detect_gpcb_strap_slips(pipe, r8_out)
    gpcb_sensors = {sl["sensor"] for sl in gpcb_slips}
    active_slips = list(gpcb_slips) + [sl for sl in svf_slips if sl["sensor"] not in gpcb_sensors]
    attachment_stale_at_end, slip_warnings = _resolve_end_of_capture_slips(pipe, active_slips, t_grid)

    gpcb_bursts = _detect_body_gpcb_bursts(
        pipe, r8_out, exclude_sensors={sl["sensor"] for sl in active_slips}
    )
    mag_steps: list[dict[str, Any]] = []
    for ch_name, ch_data in all_channels.items():
        st = _detect_channel_magnitude_steps(ch_name, ch_data, cusum_k=cusum_k, cusum_h=cusum_h)
        if st is not None:
            mag_steps.append(st)

    vertical_hmd_warps, vwarp_diag = _detect_vertical_hmd_warps(pipe, r8_out)
    cusum_slips = active_slips + gpcb_bursts + mag_steps + vertical_hmd_warps

    grid_bouts = _assign_bouts(t_grid, boundaries_s)
    leg_slip_bout = np.zeros(n_bouts, dtype=bool)
    for sl in active_slips + gpcb_bursts:
        if sl.get("sensor") not in _GPCB_BODY_SLOTS:
            continue
        bad_sl = _step_mask(sl, t_grid)
        for b in range(n_bouts):
            if np.any(bad_sl & (grid_bouts == b)):
                leg_slip_bout[b] = True

    scores: list[dict[str, Any]] = []
    for ch_name, ch_data in all_channels.items():
        flags = _channel_flags(ch_name)
        ch_for_score = ch_data
        if flags["is_arm"] and mag_steps:
            for st in mag_steps:
                if st["mask_key"] == flags["mask_key"]:
                    bad_arm = _step_mask(st, np.asarray(ch_for_score["t_s"], dtype=np.float64))
                    ch_for_score = dict(
                        ch_for_score,
                        w_bal=np.where(bad_arm, 0.0, np.asarray(ch_for_score["w_bal"], dtype=np.float64)),
                    )
        scores.append(_score_channel_bouts(ch_name, ch_for_score, boundaries_s, n_bouts))

    decision = _select_bout_rejections(
        scores,
        n_bouts,
        max_drop,
        deep_prot,
        z_score_min=z_score_min,
        z_deep_override=z_deep_override,
        leg_slip_bout=leg_slip_bout,
    )

    evidence = active_slips + gpcb_bursts + mag_steps
    segment_mask: dict[str, np.ndarray] = {}
    _shared_hip_motion(pipe, scores, decision, evidence, grid_bouts, r8_out, segment_mask)

    def _mask_key(key: str, bad_bool: np.ndarray) -> None:
        if not np.any(bad_bool):
            return
        if key not in segment_mask:
            segment_mask[key] = np.ones(n_grid, dtype=bool)
        segment_mask[key] &= ~bad_bool

    r8_mask_triggered = decision["r8_rejected"]
    r9_mask_triggered = decision["r9_rejected"]
    head_promoted = decision["head_promoted"]
    head_corr_bilateral = decision["head_corr_bilateral"]

    for g, sc in enumerate(scores):
        for b in range(n_bouts):
            if decision["rejected"][g, b]:
                if sc["channel"] == "R1_HEAD" and head_promoted[b] and not head_corr_bilateral[b]:
                    _mask_key("HEAD", grid_bouts == b)
                else:
                    _mask_key(sc["mask_key"], grid_bouts == b)

    for b in range(n_bouts):
        if head_promoted[b] and not head_corr_bilateral[b]:
            _mask_key("HEAD", grid_bouts == b)

    if np.any(head_corr_bilateral):
        cur_head_bad = ~segment_mask["HEAD"] if "HEAD" in segment_mask else None
        bad_hc = _refine_head_corr_mask(
            all_channels,
            scores,
            head_corr_bilateral,
            bout_edges_s,
            t_grid,
            grid_bouts,
            max_drop,
            existing_bad=cur_head_bad,
        )
        _mask_key("HEAD", bad_hc)
        if np.any(bad_hc):
            r8_mask_triggered = True
            r9_mask_triggered = True

    for sl in active_slips:
        bad = _step_mask(sl, t_grid)
        for mk in sl["mask_keys"]:
            _mask_key(mk, bad)
        if sl.get("sensor") in _GPCB_BODY_SLOTS:
            _mask_key("REFERENCE_" + sl["sensor"], bad)
        r8_mask_triggered = True

    for br in gpcb_bursts:
        bad = _step_mask(br, t_grid)
        for mk in br["mask_keys"]:
            _mask_key(mk, bad)
        s_br = br.get("sensor")
        if s_br in _GPCB_BODY_SLOTS:
            _mask_key("REFERENCE_" + s_br, bad)
        if s_br in _GPCB_TORSO_SLOTS and br.get("mask_side") == "window":
            for kin_mk in _TORSO_BURST_KIN_KEYS:
                cur_bad = ~segment_mask[kin_mk] if kin_mk in segment_mask else None
                guarded = _guard_kinematic_mask_bouts(
                    bad, grid_bouts, n_bouts, max_drop, existing_bad=cur_bad
                )
                _mask_key(kin_mk, guarded)
        r8_mask_triggered = True

    for st in mag_steps:
        bad = _step_mask(st, t_grid)
        _mask_key(st["mask_key"], bad)
        if st["is_arm"]:
            r9_mask_triggered = True
        else:
            r8_mask_triggered = True

    for vw in vertical_hmd_warps:
        bad_vw = _step_mask(vw, t_grid)
        for mk in vw["mask_keys"]:
            cur_bad = ~segment_mask[mk] if mk in segment_mask else None
            guarded = _guard_kinematic_mask_bouts(
                bad_vw, grid_bouts, n_bouts, max_drop, existing_bad=cur_bad
            )
            _mask_key(mk, guarded)
        if np.any(bad_vw):
            r8_mask_triggered = True

    # Test the reference used by the solve. Slip survivor selection stays independent.
    i0 = int(r8_out.get("r_stand_meta", {}).get("i0", pipe.get("r5", {}).get("stand_anchor", {}).get("i0", 0)))
    if 0 <= i0 < n_grid:
        for s in _GPCB_BODY_SLOTS:
            ref_key = "REFERENCE_" + s
            if ref_key in segment_mask:
                continue
            bad_u = _resolve_universal_ref_bad(s, all_channels, segment_mask, i0, n_grid)
            if bad_u is not None:
                _mask_key(ref_key, bad_u)

    max_z = 0.0
    max_z_channel = ""
    for sc in scores:
        if np.any(sc["has_data"]):
            idx_m = int(np.argmax(sc["z_score"]))
            zv = float(sc["z_score"][idx_m])
            if zv > max_z:
                max_z = zv
                max_z_channel = sc["channel"]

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
        "gpcb_bursts": gpcb_bursts,
        "mag_steps": mag_steps,
        "vertical_hmd_warps": vertical_hmd_warps,
        "vertical_hmd_warp_diag": vwarp_diag,
        "attachment_stale_at_end": attachment_stale_at_end,
        "slip_warnings": slip_warnings,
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
