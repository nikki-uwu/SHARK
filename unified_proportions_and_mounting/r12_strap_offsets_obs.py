"""Prototype v3.1 Stage R12: Final Band-2 Strap Offsets & Dual Observability Export.

Consumes R1..R7, R8, optional R9, and optional R11 outputs additively without mutating
any upstream arrays. Strictly eliminates Live v2 L12 (ZERO alphaFl VR-floor pull, ZERO
silent height/bone rescaling, ZERO 1.62 m nominal prior; tau = 0 locked).

Two clean physical jobs:
1. Band-2 strap_4_2hz final 3D strap lever polish over ALL clean R6 strap frames
   (zero 180-ball FPS cap) with quiet-window BCLS EIV debiasing (R5 quiet_stand_w > 0.8,
   >= 2.0 s total; eigenvalue floor 0.35 applied only when lam_min(G_raw) > 2*lam_max(B)),
   3-pass 6x6 Cauchy IRLS (c=2.5), dispersion-calibrated 3.5-sigma Rao verification against
   optional prior_straps_m, femur+tibia sum reporting, and continuous C^0 Option B shin
   visual preview (display-only, 0.000000 m cliff).
2. Decoupled H_data vs H_prior Schur-complement Fisher Information & TSVD export:
   - Pure data Gauss-Newton FIM H_data (is_data=True residuals ONLY; zero priors, zero
     psi_body0 tie, zero PHI_LAPLACE_PRIOR_FLOOR) with Bartlett lag-2 Newey-West
     autocorrelation inflation g_ac in [1.0, 12.0].
   - Strictly separate local_s2s_obs[slot] (body AND arms symmetrically in both FTS & AM,
     closing v2's armsSolved AM bypass, honoring R11 z2_ambiguous flags) vs
     global_room_yaw_obs (dynamic-only H_G_data + R7 excitation + [-1, +1..+1] nullspace
     non-cancellation check).
   - TSVD action rule: when global_room_yaw_obs is False, export verified local S2S mounts
     while holding global room yaw at hmd_yaw_stand_rad (global_heading_status =
     "PROVISIONAL_HOLD") instead of letting short prefixes jump -19/+21 deg as green.

Clean-room commercial-safe math (MIT/BSD-3-Clause NumPy/SciPy primitives only; zero
GPL/AGPL/LGPL code reuse).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from calibration_bones import merged_bones
from leg_mount_p8_adapter import P8_TAU_EFF_S, eval_p8_dynamic_pair
from r3_filter_bank import d2_uniform_chunked
from r8_body_legs_solve import (
    _build_anat_u_prior,
    _compute_r_right,
    _eval_drift as _eval_r8_drift,
    _eval_residuals_core as _eval_r8_residuals_core,
    _has_active_segment_mask,
    _rot_y_mat,
    _rot_y_mat_batch,
    _smoothstep,
    _so3_exp_dxz,
    _wrap_rad,
    bartlett_lag2_inflation as _bartlett_lag2_inflation,
    evaluate_r8_residuals,
)
from r9_arms_solve import (
    _compute_arm_jacobian,
    _eval_arm_residuals_core,
    _update_arm_frozen_weights,
)

_EPS = 1e-12
_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0

_EFF_CORR_TIME_S = 0.30
_MIN_W_BAL_REL = 1e-3
_DEFAULT_STRAP_SIGMA_MPS2 = 0.70

# BCLS constants (r5 quiet_stand_w is a continuous product peaking ~0.72-0.76)
_BCLS_QUIET_W_MIN = 0.50
_BCLS_QUIET_K_FROB_MAX = 0.80
_BCLS_MIN_QUIET_DT_S = 2.0
_BCLS_RAW_FLOOR_FRAC = 0.35

# Rao prior diagonal precision: (0.07 m, 0.20 m, 0.09 m) per node (matches CalibMapExport.kt)
_RAO_SIGMA_VEC = np.array([0.07, 0.20, 0.09, 0.07, 0.20, 0.09], dtype=np.float64)
_RAO_LAMBDA_PRIOR_DIAG = 1.0 / (_RAO_SIGMA_VEC ** 2)

# Operational 35 deg reference scale for local mounting gamma (matches live v2)
_REF_MOUNT_SIGMA_RAD = 35.0 * _DEG2RAD

# Candidate IMU-IMU strap edges (canonical parent -> child order)
_BODY_STRAP_EDGES: tuple[tuple[str, str], ...] = (
    ("CHEST", "WAIST"),
    ("WAIST", "HIP"),
    ("CHEST", "HIP"),
    ("HIP", "L_TH"),
    ("HIP", "R_TH"),
    ("L_TH", "L_SH"),
    ("R_TH", "R_SH"),
)
_ARM_STRAP_EDGES: tuple[tuple[str, str], ...] = (
    ("CHEST", "L_UA"),
    ("CHEST", "R_UA"),
)


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------
def _wrap_deg(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _norm_r6_weights(raw_w: np.ndarray, valid_mask: np.ndarray, dt_s: float) -> np.ndarray:
    """Normalize R6 pose-balanced weights identically to R8/R9 (all clean 100 Hz frames)."""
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


def _shallow_clone_r8_ctx(ctx: dict[str, Any]) -> dict[str, Any]:
    """Shallow-clone an R8 ctx copying mutable frozen-weight arrays so upstream ctx is untouched."""
    cloned = dict(ctx)
    for k in (
        "ch_rot_scale_S",
        "ch_sqrt_rot_scale_S",
        "p_c7_H",
        "p_hip_ank_H",
        "r3_roll_scale_L",
        "sw_kn_L",
        "sw_kn_R",
        "inv_sig_r6_tw_L",
        "inv_sig_r6_tw_R",
        "inv_sig_r6_z_L",
        "inv_sig_r6_z_R",
    ):
        v = cloned.get(k)
        if isinstance(v, np.ndarray):
            cloned[k] = v.copy()
    return cloned


def _clamp_radial_3(v: np.ndarray, max_rad: float) -> np.ndarray:
    rad = math.hypot(float(v[0]), float(v[2]))
    if rad > max_rad and rad > 1e-12:
        sc = max_rad / rad
        v[0] *= sc
        v[2] *= sc
    return v


def _project_strap_edge(edge: tuple[str, str], u6: np.ndarray, bones: dict[str, float]) -> np.ndarray:
    """Physical radial/axial projection matching CalibMapExport.projectStrapEdgeWarmStart.

    Zero u_c.x lateral bias for shins.
    """
    p, c = edge
    out = np.asarray(u6, dtype=np.float64).copy()
    up = out[:3]
    uc = out[3:]
    l_hp = max(0.02, float(bones.get("hipLength", 0.04)))
    l_wa = max(0.05, float(bones.get("waistLength", 0.20)))
    l_ch = max(0.10, float(bones.get("upperChestLength", 0.18)) + float(bones.get("chestLength", 0.18)))
    l_th = max(0.10, float(bones.get("upperLegLength", 0.41)))
    l_sn = max(0.10, float(bones.get("lowerLegLength", 0.49)))
    l_ua = max(0.10, float(bones.get("upperArmLength", bones.get("upper_arm", 0.27))))

    if (p, c) in (("HIP", "L_TH"), ("HIP", "R_TH")):
        max_rp, max_rc = 0.295, 0.13
    elif (p, c) in (("L_TH", "L_SH"), ("R_TH", "R_SH")):
        max_rp, max_rc = 0.13, 0.11
    elif (p, c) in (("CHEST", "WAIST"), ("CHEST", "HIP")):
        max_rp, max_rc = 0.22, 0.14
    elif (p, c) in (("CHEST", "L_UA"), ("CHEST", "R_UA")):
        max_rp, max_rc = 0.30, 0.16
    else:
        max_rp, max_rc = 0.13, 0.13

    _clamp_radial_3(up, max_rp)
    _clamp_radial_3(uc, max_rc)

    if (p, c) == ("WAIST", "HIP"):
        up[1] = float(np.clip(up[1], -0.95 * l_wa, 0.02))
        uc[1] = float(np.clip(uc[1], -0.02, l_hp))
    elif (p, c) == ("CHEST", "WAIST"):
        up[1] = float(np.clip(up[1], -0.95 * l_ch, -0.10 * l_ch))
        uc[1] = float(np.clip(uc[1], -0.02, 0.95 * l_wa))
    elif (p, c) == ("CHEST", "HIP"):
        up[1] = float(np.clip(up[1], -min(0.42, 0.95 * (l_wa + l_ch)), -0.10 * l_ch))
        uc[1] = float(np.clip(uc[1], -0.02, min(0.42, 0.95 * (l_hp + l_wa))))
    elif (p, c) in (("HIP", "L_TH"), ("HIP", "R_TH")):
        up[1] = float(np.clip(up[1], -0.18, 0.10))
        uc[1] = float(np.clip(uc[1], 0.10 * l_th, 0.95 * l_th))
    elif (p, c) in (("L_TH", "L_SH"), ("R_TH", "R_SH")):
        up[1] = float(np.clip(up[1], -0.95 * l_th, -0.10 * l_th))
        uc[1] = float(np.clip(uc[1], 0.10 * l_sn, 0.95 * l_sn))
    elif (p, c) in (("CHEST", "L_UA"), ("CHEST", "R_UA")):
        up[1] = float(np.clip(up[1], -0.05, 0.95 * l_ch))
        uc[1] = float(np.clip(uc[1], 0.10 * l_ua, 0.95 * l_ua))

    for v in (up, uc):
        n = float(np.linalg.norm(v))
        if n > 0.44:
            v *= 0.44 / n
    return np.concatenate([up, uc])


def _shin_option_b_visual_preview(u_sh: np.ndarray) -> np.ndarray:
    """Continuous C^0 Option B shin visual preview (display-only, 0.000000 m cliff).

    Smoothly attenuates lateral display component near zero without any sign-flip switch
    while preserving total radial norm.
    """
    u = np.asarray(u_sh, dtype=np.float64).copy()
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    rad = math.hypot(ux, uz)
    if rad < 1e-9:
        return u
    w_lat = float(_smoothstep(np.array([(abs(ux) - 0.015) / 0.055]))[0])
    ux_v = ux * w_lat
    uz_mag = math.sqrt(max(0.0, rad * rad - ux_v * ux_v))
    uz_v = math.copysign(uz_mag, uz) if abs(uz) > 1e-6 else -uz_mag
    return np.array([ux_v, uy, uz_v], dtype=np.float64)


def _extract_z2_ambiguous_map(r11_out: dict[str, Any] | None) -> dict[str, bool]:
    """Read R11 ambiguity flags defensively across flexible key conventions."""
    if not r11_out:
        return {}
    if "z2_ambiguous" in r11_out and isinstance(r11_out["z2_ambiguous"], dict):
        return {str(k): bool(v) for k, v in r11_out["z2_ambiguous"].items()}
    if "ambiguous_slots" in r11_out:
        return {str(s): True for s in r11_out["ambiguous_slots"]}
    return {}


# ---------------------------------------------------------------------------
# Part 1: Band-2 strap_4_2hz polish + Quiet-window BCLS + Rao verification
# ---------------------------------------------------------------------------
def _get_slot_world_transform(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    r9_out: dict[str, Any] | None,
    slot: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (r_right (3,3), ang_t (N,), R_stand (3,3)) for any solved body or arm IMU."""
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n = len(t_grid)
    psi0 = float(r8_out["psi_body0_rad"])

    if slot in r8_out.get("phi_rad", {}):
        phi = float(r8_out["phi_rad"][slot])
        dy = float(r8_out["dy_rad"][slot])
        dx, dz = [float(v) for v in r8_out["dxz_rad"][slot]]
        r_right = _rot_y_mat(psi0 + dy - phi) @ _so3_exp_dxz(dx, dz)
        kt = np.asarray(r8_out["drift_knots_t_s"], dtype=np.float64)
        dr = np.asarray(r8_out["drift_rad"][slot], dtype=np.float64)
        dpsi = np.interp(t_grid, kt, dr) if kt.size > 0 and dr.size == kt.size else np.zeros(n)
        R_stand = np.asarray(r8_out["state_meta"]["R_stand"][slot], dtype=np.float64)
        return r_right, phi - dpsi, R_stand

    if r9_out is not None:
        side = "L" if slot == "L_UA" else ("R" if slot == "R_UA" else None)
        if side is not None and r9_out.get(side, {}).get("solved", False):
            a = r9_out[side]
            phi = float(a["phi_rad"])
            dy = float(a["dy_rad"])
            dx, dz = [float(v) for v in a["dxz_rad"]]
            r_right = _rot_y_mat(psi0 + dy - phi) @ _so3_exp_dxz(dx, dz)
            kt = np.asarray(a["drift_knots_t_s"], dtype=np.float64)
            dr = np.asarray(a["drift_rad"], dtype=np.float64)
            dpsi = np.interp(t_grid, kt, dr) if kt.size > 0 and dr.size == kt.size else np.zeros(n)
            R_stand = np.asarray(a["state_meta"]["R_stand_ua"], dtype=np.float64)
            return r_right, phi - dpsi, R_stand

    return None


def _compute_bcls_noise_cov(
    K_raw: np.ndarray,
    r_right: np.ndarray,
    R_stand: np.ndarray,
    quiet_mask: np.ndarray,
    dt_s: float,
) -> tuple[np.ndarray, float, bool]:
    """Estimate per-sensor 3x3 regressor noise covariance Sigma_K from quiet windows."""
    n_q = int(np.sum(quiet_mask))
    if n_q == 0:
        return np.zeros((3, 3), dtype=np.float64), 0.0, False
    Kq = K_raw[quiet_mask]
    frob = np.sqrt(np.sum(Kq * Kq, axis=(1, 2)))
    good = np.isfinite(frob) & (frob < _BCLS_QUIET_K_FROB_MAX)
    n_good = int(np.sum(good))
    quiet_dt = float(n_good) * dt_s
    if quiet_dt < _BCLS_MIN_QUIET_DT_S or n_good < 10:
        return np.zeros((3, 3), dtype=np.float64), quiet_dt, False
    K_body = np.einsum("tij,kj,kl->til", Kq[good], R_stand, r_right)
    # Sigma_K = mean(K_body^T @ K_body) = (sum_t dt * K^T K) / quiet_dt
    sig_k = np.einsum("tij,tik->jk", K_body, K_body) / float(n_good)
    sig_k = 0.5 * (sig_k + sig_k.T)
    return sig_k, quiet_dt, True


def _run_band2_strap_polish(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    r9_out: dict[str, Any] | None,
    *,
    prior_straps_m: dict[str, dict[str, np.ndarray]] | None,
    calibrated_bones_m: dict[str, float] | None,
    segment_mask: dict[str, np.ndarray] | None,
    rao_z_thresh: float,
) -> dict[str, Any]:
    r5 = pipe["r5"]
    r6 = pipe["r6"]
    pol = pipe.get("polarity", {})
    strap_b = pipe["copies"]["strap_4_2hz"]
    m_strap = r6["band_masks"]["masks"]["strap_4_2hz"]
    t_grid = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    n_grid = len(t_grid)
    dt_s = float(r6["dt_s"])

    sub_strap = r6["subsystems"]["strap"]
    w_strap_raw = np.asarray(sub_strap["w_bal"], dtype=np.float64) if sub_strap["available"] else np.zeros(n_grid)
    quiet_stand_w = np.asarray(r5["quiet_stand_w"], dtype=np.float64)
    quiet_base = quiet_stand_w > _BCLS_QUIET_W_MIN

    bones = merged_bones(r8_out, r9_out or {}, calibrated_bones_m)

    def _seg_ok(key: str) -> np.ndarray:
        if segment_mask is None:
            return np.ones(n_grid, dtype=bool)
        if key in segment_mask:
            arr = np.asarray(segment_mask[key], dtype=bool)
            if arr.shape == (n_grid,):
                return arr
        return np.ones(n_grid, dtype=bool)

    has_waist = "WAIST" in r8_out.get("phi_rad", {}) and not bool(pol.get("WAIST", {}).get("quarantined", False))
    cand_edges: list[tuple[str, str]] = []
    for p, c in _BODY_STRAP_EDGES:
        if (p, c) == ("CHEST", "HIP") and has_waist:
            continue
        cand_edges.append((p, c))
    if r9_out is not None:
        cand_edges.extend(_ARM_STRAP_EDGES)

    # Precompute unprojected strap_4_2hz K_raw, world transforms, and quiet-window BCLS Sigma_K
    slot_cache: dict[str, dict[str, Any]] = {}
    all_slots = sorted({s for e in cand_edges for s in e})
    for s in all_slots:
        if s not in strap_b:
            continue
        # Gate strictly on NOT quarantined (NEVER block on polarity flipped=True!)
        if bool(pol.get(s, {}).get("quarantined", False)):
            continue
        has_acc = bool(pipe.get("input_stats", {}).get(s, {}).get("has_acceleration", 1))
        if not has_acc:
            continue
        tr = _get_slot_world_transform(pipe, r8_out, r9_out, s)
        if tr is None:
            continue
        r_right, ang_t, R_stand = tr
        R_lin = np.asarray(strap_b[s]["R_lin"], dtype=np.float64)
        cok = np.asarray(strap_b[s]["chunk_ok"], dtype=bool)
        K_raw = d2_uniform_chunked(R_lin, cok, dt=dt_s)
        a_raw = np.asarray(strap_b[s]["lin_acc"], dtype=np.float64)
        dok = np.asarray(m_strap[s]["deriv_ok"], dtype=bool) & np.all(np.isfinite(a_raw), axis=1) & np.all(np.isfinite(K_raw), axis=(1, 2))
        q_mask = quiet_base & dok & _seg_ok(s)
        sig_k, q_dt, q_ok = _compute_bcls_noise_cov(K_raw, r_right, R_stand, q_mask, dt_s)
        slot_cache[s] = {
            "r_right": r_right,
            "ang_t": ang_t,
            "R_stand": R_stand,
            "K_raw": K_raw,
            "a_raw": a_raw,
            "dok": dok,
            "sig_k": sig_k,
            "quiet_dt_s": q_dt,
            "quiet_ok": q_ok,
        }

    edges_out: dict[str, dict[str, Any]] = {}
    bcls_applied_edges: list[str] = []
    shin_visual_preview: dict[str, np.ndarray] = {}

    lb_locks = r8_out.get("lower_body_locks") or {}
    locked_lb_edges = {
        (str(e[0]), str(e[1])) for e in (lb_locks.get("locked_edges") or [])
    }

    for p, c in cand_edges:
        ename = f"{p}_{c}"
        # Pass locked lower-body offsets straight through verbatim (0.000 mm diff!)
        if (p, c) in locked_lb_edges and (p, c) in (r8_out.get("u_edges_m") or {}):
            u_p_lk, u_c_lk = r8_out["u_edges_m"][(p, c)]
            u_p = np.asarray(u_p_lk, dtype=np.float64).copy()
            u_c = np.asarray(u_c_lk, dtype=np.float64).copy()
            if c in ("L_SH", "R_SH"):
                shin_visual_preview[c] = _shin_option_b_visual_preview(u_c)
            edges_out[ename] = {
                "edge": (p, c),
                "u_p_m": u_p,
                "u_c_m": u_c,
                "n_samples": 0,
                "strap_gamma": 1.0,
                "min_comp_gamma": 1.0,
                "gamma_6": np.ones(6, dtype=np.float64),
                "bcls_applied": False,
                "bcls_status": "skipped_locked_lower_body",
                "bcls_cond": float("nan"),
                "quiet_dt_p_s": 0.0,
                "quiet_dt_c_s": 0.0,
                "infl_edge": 1.0,
                "rao_z": float("nan"),
                "status": "LOCKED_LOWER_BODY",
            }
            continue
        if p not in slot_cache or c not in slot_cache:
            continue
        sp = slot_cache[p]
        sc = slot_cache[c]
        ok = sp["dok"] & sc["dok"] & _seg_ok(p) & _seg_ok(c) & _seg_ok(f"SVF_{p}_{c}")
        w_full = _norm_r6_weights(w_strap_raw, ok, dt_s)
        idx = np.where(w_full > 0.0)[0]
        if idx.size < 20:
            continue

        # World-frame unprojected strap_4_2hz regressors & accelerations (ALL clean frames!)
        ap_w = _rot_y_mat_batch(sp["ang_t"][idx], sp["a_raw"][idx, :, None])[:, :, 0]
        ac_w = _rot_y_mat_batch(sc["ang_t"][idx], sc["a_raw"][idx, :, None])[:, :, 0]
        Kp_b = np.einsum("tij,kj,kl->til", sp["K_raw"][idx], sp["R_stand"], sp["r_right"])
        Kc_b = np.einsum("tij,kj,kl->til", sc["K_raw"][idx], sc["R_stand"], sc["r_right"])
        Kp_w = _rot_y_mat_batch(sp["ang_t"][idx], Kp_b)
        Kc_w = _rot_y_mat_batch(sc["ang_t"][idx], Kc_b)

        A = np.concatenate([Kp_w, -Kc_w], axis=2)  # (M, 3, 6)
        y = ac_w - ap_w  # (M, 3)
        w_base = np.sqrt(w_full[idx]) / _DEFAULT_STRAP_SIGMA_MPS2  # (M,)
        M = idx.size

        # Initial prior vector (provided prior_straps_m or anatomical cold prior)
        anat_p, anat_c = _build_anat_u_prior((p, c), bones)
        u_anat6 = np.concatenate([anat_p, anat_c])
        has_user_prior = prior_straps_m is not None and ename in prior_straps_m
        if has_user_prior:
            pr_d = prior_straps_m[ename]
            u_pr6 = np.concatenate([
                np.asarray(pr_d["u_p"], dtype=np.float64),
                np.asarray(pr_d["u_c"], dtype=np.float64),
            ])
        else:
            u_pr6 = u_anat6.copy()

        # Start from R8 solved u_edges if available, else anatomical/user prior
        u_cur = r8_out.get("u_edges_m", {}).get((p, c))
        if u_cur is not None:
            u = np.concatenate([np.asarray(u_cur[0], dtype=np.float64), np.asarray(u_cur[1], dtype=np.float64)])
        else:
            u = u_pr6.copy()

        A2 = A.reshape(M * 3, 6)
        y2 = y.reshape(M * 3)
        wb_rep = np.repeat(w_base, 3)
        bcls_both_quiet = bool(sp["quiet_ok"] and sc["quiet_ok"])

        # 3-pass 6x6 IRLS (pass 0: Huber k=2.0, passes 1..2: Cauchy c=2.5) with BCLS debiasing
        bcls_applied = False
        bcls_cond = float("nan")
        bcls_status = "ok" if bcls_both_quiet else "skipped_insufficient_quiet"
        G_eff = np.zeros((6, 6), dtype=np.float64)
        b_raw = np.zeros(6, dtype=np.float64)
        r_weighted = np.zeros(M * 3, dtype=np.float64)
        w_tot = np.zeros(M * 3, dtype=np.float64)

        for it in range(3):
            res0 = wb_rep * (A2 @ u - y2)
            if it == 0:
                ar = np.abs(res0)
                w_e = np.where(ar <= 2.0, 1.0, np.sqrt(2.0 / np.maximum(ar, 1e-12)))
            else:
                uc_r = res0 / 2.5
                w_e = 1.0 / np.sqrt(1.0 + uc_r * uc_r)
            w_tot = wb_rep * w_e
            r_weighted = res0 * w_e
            Aw = A2 * w_tot[:, None]
            yw = y2 * w_tot
            G_raw = Aw.T @ Aw
            G_raw = 0.5 * (G_raw + G_raw.T)
            b_raw = Aw.T @ yw

            if bcls_both_quiet:
                w_dt = float(np.sum(w_tot * w_tot)) / 3.0
                B = np.zeros((6, 6), dtype=np.float64)
                B[:3, :3] = w_dt * sp["sig_k"]
                B[3:, 3:] = w_dt * sc["sig_k"]
                B = 0.5 * (B + B.T)
                e_raw = eigh(G_raw, eigvals_only=True)
                e_bias = eigh(B, eigvals_only=True)
                lam_min_raw = float(e_raw[0])
                lam_max_bias = float(e_bias[-1])
                if lam_min_raw > 2.0 * max(lam_max_bias, 0.0):
                    e_diff, V = eigh(G_raw - B)
                    raw_diag = np.maximum(0.0, np.sum(V * (G_raw @ V), axis=0))
                    e_eff = np.maximum(e_diff, _BCLS_RAW_FLOOR_FRAC * raw_diag)
                    G_eff = (V * e_eff[None, :]) @ V.T
                    G_eff = 0.5 * (G_eff + G_eff.T)
                    bcls_applied = True
                    bcls_status = "applied"
                else:
                    G_eff = G_raw.copy()
                    bcls_status = "skipped_bias_margin"
            else:
                G_eff = G_raw.copy()

            e_eff_vals = eigh(G_eff, eigvals_only=True)
            bcls_cond = float(max(e_eff_vals[-1], 0.0) / max(float(e_eff_vals[0]), 1e-12))

            H_sys = G_eff + np.diag(_RAO_LAMBDA_PRIOR_DIAG)
            rhs = b_raw + _RAO_LAMBDA_PRIOR_DIAG * u_pr6
            try:
                cf = cho_factor(H_sys, lower=True, check_finite=False)
                u_next = cho_solve(cf, rhs, check_finite=False)
                if np.all(np.isfinite(u_next)):
                    u = _project_strap_edge((p, c), u_next, bones)
            except np.linalg.LinAlgError:
                break

        # Final dispersion-calibrated Rao observability & verification
        # (use decimated Bartlett lag-2 ACF matching corr_n so correlation is never double-counted)
        corr_n = max(1, int(round(_EFF_CORR_TIME_S / max(dt_s, 1e-6))))
        if M >= 4 * corr_n:
            r_dec = r_weighted.reshape(M, 3)[::corr_n].ravel()
            infl_edge = _bartlett_lag2_inflation(r_dec, M // corr_n + (1 if M % corr_n else 0))
        else:
            infl_edge = _bartlett_lag2_inflation(r_weighted, M)
        H_post = G_eff + np.diag(_RAO_LAMBDA_PRIOR_DIAG)
        var0 = 1.0 / _RAO_LAMBDA_PRIOR_DIAG
        try:
            cf_p = cho_factor(H_post, lower=True, check_finite=False)
            cov_naive = cho_solve(cf_p, np.eye(6), check_finite=False)
            # Dispersion-inflated sandwich variance: cov_naive @ (infl * G_eff + Lambda_p) @ cov_naive
            cov_disp = cov_naive @ (infl_edge * G_eff + np.diag(_RAO_LAMBDA_PRIOR_DIAG)) @ cov_naive
            var_post = np.maximum(np.diag(cov_naive), np.diag(cov_disp))
            gamma_6 = np.clip(1.0 - np.minimum(var_post, var0) / var0, 0.0, 1.0)
        except np.linalg.LinAlgError:
            gamma_6 = np.zeros(6, dtype=np.float64)

        strap_gamma = float(np.mean(gamma_6))
        min_comp_gamma = float(np.min(gamma_6))

        # 3.5-sigma Rao test against prior_straps_m (when provided)
        rao_z = float("nan")
        if has_user_prior:
            du = u - u_pr6
            q_rao = float(du @ (G_eff / max(infl_edge, 1.0)) @ du)
            rao_z = math.sqrt(max(0.0, q_rao) / 6.0)

        if strap_gamma >= 0.45 and min_comp_gamma >= 0.25:
            status = "CONVERGED_SOLVE"
        elif has_user_prior and np.isfinite(rao_z) and rao_z <= rao_z_thresh and strap_gamma >= 0.15:
            status = "VERIFIED_PRIOR"
        elif has_user_prior and np.isfinite(rao_z) and rao_z > rao_z_thresh:
            status = "PRIOR_MISMATCH_SHIFTED"
        elif has_user_prior:
            status = "REUSED_UNVERIFIED"
        else:
            status = "COLD_UNOBSERVED"

        if bcls_applied:
            bcls_applied_edges.append(ename)

        u_p = u[:3].copy()
        u_c = u[3:].copy()
        if c in ("L_SH", "R_SH"):
            shin_visual_preview[c] = _shin_option_b_visual_preview(u_c)

        edges_out[ename] = {
            "edge": (p, c),
            "u_p_m": u_p,
            "u_c_m": u_c,
            "n_samples": int(M),
            "strap_gamma": strap_gamma,
            "min_comp_gamma": min_comp_gamma,
            "gamma_6": gamma_6,
            "bcls_applied": bcls_applied,
            "bcls_status": bcls_status,
            "bcls_cond": bcls_cond,
            "quiet_dt_p_s": float(sp["quiet_dt_s"]),
            "quiet_dt_c_s": float(sc["quiet_dt_s"]),
            "infl_edge": infl_edge,
            "rao_z": rao_z,
            "status": status,
        }

    # Femur + tibia length consistency summary (cm)
    l_ti_cm = float(r8_out.get("l_ti_m", float("nan"))) * 100.0
    l_th_cm = float(bones.get("upperLegLength", float("nan"))) * 100.0
    femur_tibia_sum_cm: dict[str, float] = {}
    for side, th, sh in (("L", "L_TH", "L_SH"), ("R", "R_TH", "R_SH")):
        e_ht = edges_out.get(f"HIP_{th}")
        e_ts = edges_out.get(f"{th}_{sh}")
        if e_ht is not None and e_ts is not None:
            fem_span_cm = float(abs(e_ht["u_c_m"][1] - e_ts["u_p_m"][1]) * 100.0)
            femur_tibia_sum_cm[side] = fem_span_cm + (l_ti_cm if np.isfinite(l_ti_cm) else 0.0)
        elif np.isfinite(l_th_cm) and np.isfinite(l_ti_cm):
            femur_tibia_sum_cm[side] = l_th_cm + l_ti_cm

    return {
        "edges": edges_out,
        "bcls_applied_edges": bcls_applied_edges,
        "bcls_quiet_dt_s": {s: float(v["quiet_dt_s"]) for s, v in slot_cache.items()},
        "quiet_stand_w_max": float(np.max(quiet_stand_w)) if quiet_stand_w.size else 0.0,
        "femur_tibia_sum_cm": femur_tibia_sum_cm,
        "shin_visual_preview_m": shin_visual_preview,
    }


# ---------------------------------------------------------------------------
# Part 2: Decoupled H_data vs H_prior Schur-Complement Dual Observability
# ---------------------------------------------------------------------------
def _compute_r8_data_and_prior_hessians(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    segment_mask: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    """Compute exact pure-data H_data, dynamic-only H_data_dyn, and H_prior separately.

    ZERO priors enter H_data or H_data_dyn! Each data channel is inflated by its
    Bartlett lag-2 Newey-West autocorrelation factor g_ac in [1.0, 12.0].
    """
    sm = r8_out["state_meta"]
    opt = r8_out.get("options", {}) or {}
    decoupled = bool(opt.get("decoupled_r8", True))
    sched = str(opt.get("schedule_mode", "decoupled_v32"))
    use_svf_unif = bool(decoupled and sched == "decoupled_v32")
    use_p8_legs = bool(use_svf_unif and str(opt.get("p2a_leg_mode", "p8_3d")) == "p8_3d")

    cached_ctx = sm.get("ctx") if not _has_active_segment_mask(segment_mask) else None
    if cached_ctx is not None:
        ctx = _shallow_clone_r8_ctx(cached_ctx)
    else:
        # Reconstruct ctx from state_meta preserving ALL r8_opts and equality pins
        from r8_body_legs_solve import _apply_r8_pins, _build_problem_context
        cal_b = r8_out["bones_m"] if r8_out.get("lock_cal_bones", False) else None
        ctx = _build_problem_context(
            pipe,
            calibrated_bones_m=cal_b,
            knee_hinge_mode=opt.get("knee_hinge_mode", "olsson_sym"),
            use_chest_sag_guard=opt.get("use_chest_sag_guard", True),
            use_bilateral_dy_coh=opt.get("use_bilateral_dy_coh", True),
            use_coupled_foot_shift=opt.get("use_coupled_foot_shift", True),
            allow_coronal_bow=opt.get("allow_coronal_bow", False),
            r1_head_coupled=opt.get("r1_head_coupled", False),
            r1_curved_bones=bool(opt.get("r1_curved_bones", False)),
            vp_b4_with_dxdz=opt.get("vp_b4_with_dxdz", True),
            fix_r3_partial_ds=opt.get("fix_r3_partial_ds", True),
            iso_cauchy_svf=opt.get("iso_cauchy_svf", True),
            r8_drift_model=opt.get("r8_drift_model", "linear_short"),
            r8_drift_short_max_s=opt.get("r8_drift_short_max_s", 150.0),
            r8_drift_rate_prior_dpm=opt.get("r8_drift_rate_prior_dpm", 1.5),
            r5_hc_sigma_mps2=opt.get("r5_hc_sigma_mps2", 0.25),
            r5_int_sigma_mps2=opt.get("r5_int_sigma_mps2", 0.25),
            r2_global_yaw_mode=opt.get("r2_global_yaw_mode", "coupled"),
            r6_mode=opt.get("r6_mode", "default"),
            optical_tau_s=opt.get("optical_tau_s", 0.0),
            schedule_mode=opt.get("schedule_mode", "decoupled_v32"),
            use_ch_rot_scale=opt.get("use_ch_rot_scale", True),
            p1_iso_u_ridge_m=opt.get("p1_iso_u_ridge_m", 0.25),
            p2a_lock_torso_tilt=opt.get("p2a_lock_torso_tilt", True),
            p2a_torso_hinge_mode=opt.get("p2a_torso_hinge_mode", "pt_sag_plus_whinge"),
            p2a_leg_mode=opt.get("p2a_leg_mode", "p8_3d"),
            p2b_r1_head_coupled=opt.get("p2b_r1_head_coupled", False),
            gtol=opt.get("gtol", 1e-7),
            p1_min_hc_yaw_info=opt.get("p1_min_hc_yaw_info", 5.0),
            segment_mask=segment_mask,
            init_state=r8_out,
        )
        pin_fl0 = False  # Guardian y = 0 is strictly read-only; never pin y_floor = 0
        _apply_r8_pins(
            ctx,
            fix_fts_foot_shift_m=opt.get("fix_fts_foot_shift_m", 0.0),
            pin_init_fl0=pin_fl0,
        )
        if (not ctx["lock_cal_bones"]) and str(opt.get("schedule_mode", "decoupled_v32")) == "decoupled_v32":
            w_used = r8_out.get("bones_m", {}).get("hipsWidth")
            if w_used is not None and math.isfinite(float(w_used)):
                whp_col = int(ctx["idx_map"]["bones_start"]) + 5
                ctx["lb"][whp_col] = float(w_used)
                ctx["ub"][whp_col] = float(w_used)
                ctx["x0"][whp_col] = float(w_used)

    if use_svf_unif and "w_S_unif" in ctx and "sqrt_wS_unif" in ctx:
        ctx["w_S_bal"] = ctx["w_S_unif"]
        ctx["sqrt_wS"] = ctx["sqrt_wS_unif"]
    if use_p8_legs:
        ctx["block_scales"] = {"*": 1.0, "R6_KNEE_*": 0.0}

    ev = evaluate_r8_residuals(
        pipe,
        r8_out,
        segment_mask=None,
        refresh_frozen_weights=True,
        cached_ctx=ctx,
    )

    x = np.asarray(ev["state_vector"], dtype=np.float64)
    r0 = np.asarray(ev["vector"], dtype=np.float64)
    slices = ev["slices"]
    channels = ev["channels"]
    n_p = ctx["n_params"]
    im = ctx["idx_map"]

    # Classify slices into static-data, dynamic-data (SVF + R6_KNEE), and prior
    # Because R8 already divides w_bal by corr_n = round(0.30 / dt_s), evaluate Bartlett
    # lag-2 ACF on the corr_n-decimated raw_whitened stream (g_ac_decim) so correlation is
    # never double-counted. Also record g_ac_100hz for diagnostics.
    dt_s = float(ctx.get("dt_s", pipe["r6"]["dt_s"]))
    corr_n = max(1, int(round(_EFF_CORR_TIME_S / max(dt_s, 1e-6))))
    g_ac_by_channel: dict[str, float] = {}
    g_ac_100hz_by_channel: dict[str, float] = {}
    g_ac_decim_by_channel: dict[str, float] = {}
    w_data_all = np.zeros(r0.size, dtype=np.float64)
    w_data_dyn = np.zeros(r0.size, dtype=np.float64)
    w_prior = np.zeros(r0.size, dtype=np.float64)
    w_drift_prior = np.zeros(r0.size, dtype=np.float64)
    for nm, (rs, re) in slices.items():
        if nm in channels and channels[nm].get("is_data", False):
            rw = np.asarray(channels[nm]["raw_whitened"], dtype=np.float64)
            n_t = rw.shape[0]
            g_100 = _bartlett_lag2_inflation(rw.ravel(), n_t)
            rw_d = rw[::corr_n]
            g_dec = _bartlett_lag2_inflation(rw_d.ravel(), rw_d.shape[0])
            g_ac_100hz_by_channel[nm] = g_100
            g_ac_decim_by_channel[nm] = g_dec
            g_ac_by_channel[nm] = g_dec
            inv_g = 1.0 / g_dec
            w_data_all[rs:re] = inv_g
            if nm.startswith("SVF_") or nm.startswith("R6_KNEE_"):
                w_data_dyn[rs:re] = inv_g
        else:
            w_prior[rs:re] = 1.0
            if nm == "PRIOR_DRIFT":
                w_drift_prior[rs:re] = 1.0

    # Exact hybrid Jacobian over R8 params using r8's own _accumulate_block_normal_eqs
    # (fast block-sparse J^T W J without ever allocating a giant dense matrix!)
    from r8_body_legs_solve import _accumulate_block_normal_eqs

    H_data = np.zeros((n_p, n_p), dtype=np.float64)
    g_tmp = np.zeros(n_p, dtype=np.float64)
    _accumulate_block_normal_eqs(ctx, x, r0, w_data_all, slices, H_data, g_tmp)
    H_data = 0.5 * (H_data + H_data.T)

    H_data_dyn = np.zeros((n_p, n_p), dtype=np.float64)
    g_tmp.fill(0.0)
    _accumulate_block_normal_eqs(ctx, x, r0, w_data_dyn, slices, H_data_dyn, g_tmp)
    H_data_dyn = 0.5 * (H_data_dyn + H_data_dyn.T)

    # Inject exact 6x6 P8 dynamic Fisher information (scaled to _EFF_CORR_TIME_S = 0.30 s)
    p8_obs_dyn_by_side: dict[str, float] = {}
    if use_p8_legs:
        scale_tau = float(P8_TAU_EFF_S / _EFF_CORR_TIME_S)
        for sk in ("left", "right"):
            pr = eval_p8_dynamic_pair(ctx, x, sk, fast_cache=None, compute_hessian=True)
            if pr.get("available", False):
                obs_dyn = float(np.clip(float(pr["obs_dyn"]), 0.0, 1.0))
                p8_obs_dyn_by_side[sk] = obs_dyn
                if obs_dyn > 1e-6 and "H_emb" in pr:
                    # Match P8 shrink_mult = 1 + (0.25 / obs_dyn)^2: obs_dyn is a 1-sigma
                    # observability amplitude in [0, 1], so effective Fisher info scales as
                    # obs_dyn^2 (1.0 identically on fully observed captures, smoothly -> 0
                    # on under-excited captures).
                    obs_scale = obs_dyn * obs_dyn
                    H_p8 = (scale_tau * obs_scale) * np.asarray(pr["H_emb"], dtype=np.float64)
                    H_data = H_data + H_p8
                    H_data_dyn = H_data_dyn + H_p8
        H_data = 0.5 * (H_data + H_data.T)
        H_data_dyn = 0.5 * (H_data_dyn + H_data_dyn.T)

    H_prior = np.zeros((n_p, n_p), dtype=np.float64)
    g_tmp.fill(0.0)
    _accumulate_block_normal_eqs(ctx, x, r0, w_prior, slices, H_prior, g_tmp)
    H_prior = 0.5 * (H_prior + H_prior.T)

    H_drift_prior = np.zeros((n_p, n_p), dtype=np.float64)
    if np.any(w_drift_prior > 0.0):
        g_tmp.fill(0.0)
        _accumulate_block_normal_eqs(ctx, x, r0, w_drift_prior, slices, H_drift_prior, g_tmp)
        H_drift_prior = 0.5 * (H_drift_prior + H_drift_prior.T)

    return {
        "H_data": H_data,
        "H_data_dyn": H_data_dyn,
        "H_prior": H_prior,
        "H_drift_prior": H_drift_prior,
        "idx_map": im,
        "n_params": n_p,
        "active_imus": list(ctx["active_imus"]),
        "g_ac_by_channel": g_ac_by_channel,
        "g_ac_100hz_by_channel": g_ac_100hz_by_channel,
        "g_ac_decim_by_channel": g_ac_decim_by_channel,
        "corr_n": int(corr_n),
        "n_eff_lower": float(np.sum(ctx["w_L_bal"])),
        "n_eff_svf": float(np.sum(ctx["w_S_bal"])),
        "svf_unif_used": bool(use_svf_unif),
        "p8_leg_fim_used": bool(use_p8_legs),
        "p8_obs_dyn_by_side": p8_obs_dyn_by_side,
        "ctx": ctx,
    }


def _schur_query_variance(
    H: np.ndarray,
    q: np.ndarray,
    *,
    pinned_mask: np.ndarray | None = None,
    ridge: float = 1e-8,
    diag_tol: float = 1e-10,
) -> tuple[float, bool]:
    """Compute exact q^T H^{+} q via active-subspace Cholesky (eigh fallback).

    Excludes identically-zero inactive columns and lb == ub pinned columns
    (e.g. y_floor, foot_shift) and flags singularity strictly on genuine solve
    failure or unexcited free query directions.
    """
    n = H.shape[0]
    if n == 0:
        return float("inf"), True
    Hs = 0.5 * (H + H.T)
    pin = (
        np.asarray(pinned_mask, dtype=bool)
        if (pinned_mask is not None and len(pinned_mask) == n)
        else np.zeros(n, dtype=bool)
    )
    diag_h = np.diag(Hs)
    act = np.where(np.isfinite(diag_h) & (diag_h > diag_tol) & (~pin))[0]
    if act.size == 0:
        return float("inf"), True
    # Free unexcited query components are invalid; pinned query components carry zero variance
    inact_free_mask = np.ones(n, dtype=bool)
    inact_free_mask[act] = False
    inact_free_mask &= ~pin
    if np.any(np.abs(q[inact_free_mask]) > 1e-12):
        return float("inf"), True
    Ha = Hs[np.ix_(act, act)]
    qa = q[act]
    if not (np.all(np.isfinite(Ha)) and np.all(np.isfinite(qa))):
        return float("inf"), True
    # Jacobi diagonal preconditioning for numerically stable Cholesky / eigh
    d = 1.0 / np.sqrt(np.maximum(np.diag(Ha), 1e-30))
    Hn = (Ha * d[:, None]) * d[None, :]
    Hn = 0.5 * (Hn + Hn.T)
    qn = qa * d
    try:
        cf = cho_factor(Hn + ridge * np.eye(act.size), lower=True, check_finite=False)
        sol_n = cho_solve(cf, qn, check_finite=False)
        sol = d * sol_n
        v = float(qa @ sol)
        if np.isfinite(v) and v >= 0.0:
            return v, False
    except np.linalg.LinAlgError:
        pass
    vals, vecs = eigh(Hn)
    tol = max(1e-8, 1e-10 * float(np.max(np.abs(vals))))
    inv_vals = np.where(vals > tol, 1.0 / np.maximum(vals, tol), 0.0)
    proj = vecs.T @ qn
    v = float(np.sum((proj * proj) * inv_vals))
    return v, (not np.isfinite(v) or v <= 0.0)


def _schur_scalar_info(
    H: np.ndarray,
    a_idx: int,
    *,
    pinned_mask: np.ndarray | None = None,
    ridge: float = 1e-8,
    diag_tol: float = 1e-10,
) -> tuple[float, bool]:
    """Exact scalar Schur complement H_aa - H_ab H_bb^{-1} H_ba on active free nuisances."""
    n = H.shape[0]
    if n == 0 or a_idx < 0 or a_idx >= n:
        return 0.0, True
    pin = (
        np.asarray(pinned_mask, dtype=bool)
        if (pinned_mask is not None and len(pinned_mask) == n)
        else np.zeros(n, dtype=bool)
    )
    if pin[a_idx]:
        return float("inf"), False
    H_aa = float(H[a_idx, a_idx])
    if H_aa <= diag_tol or not np.isfinite(H_aa):
        return 0.0, True
    if n <= 1:
        return H_aa, False
    diag_h = np.diag(H)
    b_idx = np.array(
        [
            j for j in range(n)
            if j != a_idx and (not pin[j]) and np.isfinite(diag_h[j]) and diag_h[j] > diag_tol
        ],
        dtype=np.int64,
    )
    if b_idx.size == 0:
        return H_aa, False
    H_ab = H[a_idx, b_idx]
    H_bb = 0.5 * (H[np.ix_(b_idx, b_idx)] + H[np.ix_(b_idx, b_idx)].T)
    if not (np.all(np.isfinite(H_bb)) and np.all(np.isfinite(H_ab))):
        return 0.0, True
    # Jacobi diagonal preconditioning for numerically stable Schur complement
    d = 1.0 / np.sqrt(np.maximum(np.diag(H_bb), 1e-30))
    Hn = (H_bb * d[:, None]) * d[None, :]
    Hn = 0.5 * (Hn + Hn.T)
    gn = H_ab * d
    singular = False
    try:
        cf = cho_factor(Hn + ridge * np.eye(b_idx.size), lower=True, check_finite=False)
        zn = cho_solve(cf, gn, check_finite=False)
        info = H_aa - float(gn @ zn)
    except np.linalg.LinAlgError:
        singular = True
        vals, vecs = eigh(Hn)
        tol = max(1e-8, 1e-10 * float(np.max(np.abs(vals))))
        inv_v = np.where(vals > tol, 1.0 / np.maximum(vals, tol), 0.0)
        p = vecs.T @ gn
        info = H_aa - float(np.sum((p * p) * inv_v))
    if not np.isfinite(info) or info < 0.0:
        info = 0.0
        singular = True
    return float(info), singular


def _compute_arm_local_obs(
    r9_out: dict[str, Any] | None,
    z2_ambig: dict[str, bool],
    *,
    sigma_local_thresh_deg: float,
    gamma_local_min: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, bool], dict[str, float]]:
    """Compute pure-data local S2S observability for L_UA/R_UA and R9->CHEST yaw Fisher."""
    sig_out: dict[str, float] = {}
    gam_out: dict[str, float] = {}
    obs_out: dict[str, bool] = {}
    ch_info_by_side: dict[str, float] = {}
    if r9_out is None:
        return sig_out, gam_out, obs_out, ch_info_by_side

    var_ref = _REF_MOUNT_SIGMA_RAD ** 2
    eps_da = 1e-5
    R_dy_p = _rot_y_mat(-eps_da)
    R_dy_m = _rot_y_mat(+eps_da)

    for side in ("L", "R"):
        a = r9_out.get(side, {})
        if not a.get("available", False) or not a.get("solved", False):
            continue
        slot = a["ua_slot"]
        sm = a.get("state_meta", {})
        ctx = sm.get("ctx")
        if ctx is None:
            continue
        x = np.asarray(a["state_vector"], dtype=np.float64)
        _update_arm_frozen_weights(ctx, x)
        r0, det0 = _eval_arm_residuals_core(ctx, x, return_details=True)
        J = _compute_arm_jacobian(ctx, x, r0, det0["slices"])
        corr_n = max(1, int(round(_EFF_CORR_TIME_S / max(float(ctx["dt_s"]), 1e-6))))
        w_data = np.zeros(r0.size, dtype=np.float64)
        for nm, (rs, re) in det0["slices"].items():
            if nm.startswith("PRIOR_"):
                continue
            ch_m = det0["channels"].get(nm)
            if ch_m is not None and "raw_whitened" in ch_m:
                rw = np.asarray(ch_m["raw_whitened"], dtype=np.float64)
                rw_d = rw[::corr_n]
                g_ac = _bartlett_lag2_inflation(rw_d.ravel(), rw_d.shape[0])
            else:
                g_ac = _bartlett_lag2_inflation(r0[rs:re], ctx["mG"])
            w_data[rs:re] = 1.0 / g_ac
        H_arm = J.T @ (J * w_data[:, None])
        H_arm = 0.5 * (H_arm + H_arm.T)

        phi_idx = ctx["idx_map"]["phi"]
        arm_pin = (np.asarray(ctx["ub"], dtype=np.float64) - np.asarray(ctx["lb"], dtype=np.float64)) <= 1e-12
        info_phi, _ = _schur_scalar_info(H_arm, phi_idx, pinned_mask=arm_pin, ridge=1e-7)
        if info_phi > 1e-12:
            var_phi = 1.0 / info_phi
            sig_rad = math.sqrt(var_phi)
            sig_deg = sig_rad * _RAD2DEG
            gamma = float(np.clip(1.0 - min(var_phi, var_ref) / var_ref, 0.0, 1.0))
        else:
            sig_deg = 999.0
            gamma = 0.0
        n_clean_geom = int(a.get("n_clean_geom", 0))
        amb = bool(z2_ambig.get(slot, False))
        ok = bool(
            (sig_deg <= sigma_local_thresh_deg)
            and (gamma >= gamma_local_min)
            and (not amb)
            and (n_clean_geom >= 12)
        )
        sig_out[slot] = float(sig_deg)
        gam_out[slot] = float(gamma)
        obs_out[slot] = ok

        # Real physical R9 shoulder-axis CHEST yaw Fisher (pure data, zero prior leakage):
        # perturb alphaMount_CHEST via local chest-Y rotation on R_ch_G and K_ch_w_15,
        # then Schur-marginalize all free arm nuisances (phi, dy, dx, dz, bones, g, drift).
        if n_clean_geom >= 12 and ("R_ch_G" in ctx) and ("K_ch_w_15" in ctx):
            R_ch_orig = ctx["R_ch_G"]
            K_ch_orig = ctx["K_ch_w_15"]

            def _eval_ch_pert(R_dy: np.ndarray) -> np.ndarray:
                ctx_p = dict(ctx)
                R_ch_p = np.einsum("tij,jk->tik", R_ch_orig, R_dy)
                ctx_p["R_ch_G"] = R_ch_p
                ctx_p["u_ch_x_G"] = R_ch_p[:, :, 0]
                ctx_p["K_ch_w_15"] = np.einsum("tij,jk->tik", K_ch_orig, R_dy)
                return _eval_arm_residuals_core(ctx_p, x, return_details=False)

            j_ch = (_eval_ch_pert(R_dy_p) - _eval_ch_pert(R_dy_m)) / (2.0 * eps_da)
            J_aug = np.column_stack([j_ch, J])
            H_aug = J_aug.T @ (J_aug * w_data[:, None])
            H_aug = 0.5 * (H_aug + H_aug.T)
            aug_pin = np.concatenate([[False], arm_pin])
            info_ch_s, _ = _schur_scalar_info(H_aug, 0, pinned_mask=aug_pin, ridge=1e-7)
            if np.isfinite(info_ch_s) and info_ch_s > 0.0:
                ch_info_by_side[side] = float(info_ch_s)

    return sig_out, gam_out, obs_out, ch_info_by_side



_HIP_SOCKET_SYM_SIGMA_M = 0.015
_HIP_SOCKET_MAX_Z_SIGMA_M = 0.080
_HIP_SOCKET_MIN_DIAG_INFO = 100.0


def _compute_hip_socket_local_yaw_info(
    fim: dict[str, Any],
    r8_out: dict[str, Any],
    *,
    sigma_hip_sym_m: float = _HIP_SOCKET_SYM_SIGMA_M,
) -> tuple[float, dict[str, Any]]:
    """Conditional pinned bilateral hip-socket yaw Fisher info for HIP local_s2s_obs.

    Evaluates v_dz of q_dz = u_HIP_RTH.z - u_HIP_LTH.z on H_data_dyn + H_drift_prior
    with (phi, dy, dxz, psi0) pinned at solved values (exact lower-body counterpart
    to R9 -> R12 for CHEST). Requires both ( HIP, L_TH) and (HIP, R_TH) edges
    present and independently data-excited. Contributes strictly to HIP local variance
    (zero bleed into H_data_dyn or sigma_global_deg).
    """
    im = fim["idx_map"]
    active_imus = fim["active_imus"]
    n_p = int(fim["n_params"])
    u_slices = im.get("u_slices", {})
    hw_m = float(r8_out.get("bones_m", {}).get("hipsWidth", 0.0))
    base_diag: dict[str, Any] = {
        "available": False,
        "hip_socket_assumption": "anatomical_pelvis_symmetry",
        "sigma_hip_sym_m": float(sigma_hip_sym_m),
        "hips_width_m": hw_m,
        "sig_z_L_m": None,
        "sig_z_R_m": None,
        "diag_z_L": None,
        "diag_z_R": None,
        "sig_dz_m": None,
        "sigma_sock_deg": None,
        "hip_socket_yaw_info": 0.0,
        "excited_L": False,
        "excited_R": False,
        "reason": "missing_edges",
    }
    if (
        "HIP" not in active_imus
        or ("HIP", "L_TH") not in u_slices
        or ("HIP", "R_TH") not in u_slices
    ):
        return 0.0, base_diag
    if not np.isfinite(hw_m) or hw_m <= 0.05:
        base_diag["reason"] = "invalid_hips_width"
        return 0.0, base_diag

    fim_ctx = fim["ctx"]
    H_dyn_phys = fim["H_data_dyn"] + fim["H_drift_prior"]
    pinned_base = (
        np.asarray(fim_ctx["ub"], dtype=np.float64)
        - np.asarray(fim_ctx["lb"], dtype=np.float64)
    ) <= 1e-12
    # Note: hip_socket_yaw_info is conditional on (phi, dy, dxz, psi0) pinned,
    # evaluating pure bilateral hip-socket Z asymmetry information for HIP local_s2s_obs.
    p_phi = pinned_base.copy()
    for ii in range(len(active_imus)):
        p_phi[im["phi_start"] + ii] = True
        p_phi[im["dy_start"] + ii] = True
        p_phi[im["dxz_start"] + 2 * ii : im["dxz_start"] + 2 * ii + 2] = True
    p_phi[int(im["psi0"])] = True

    ul_s = int(u_slices[("HIP", "L_TH")][0])
    ur_s = int(u_slices[("HIP", "R_TH")][0])
    if bool(p_phi[ul_s + 2]) or bool(p_phi[ur_s + 2]):
        base_diag["reason"] = "pinned_socket_z"
        return 0.0, base_diag
    diag_z_L = float(fim["H_data_dyn"][ul_s + 2, ul_s + 2])
    diag_z_R = float(fim["H_data_dyn"][ur_s + 2, ur_s + 2])
    base_diag["diag_z_L"] = diag_z_L
    base_diag["diag_z_R"] = diag_z_R

    q_l = np.zeros(n_p, dtype=np.float64)
    q_l[ul_s + 2] = 1.0
    q_r = np.zeros(n_p, dtype=np.float64)
    q_r[ur_s + 2] = 1.0
    v_z_L, sing_L = _schur_query_variance(H_dyn_phys, q_l, pinned_mask=p_phi, ridge=1e-7)
    v_z_R, sing_R = _schur_query_variance(H_dyn_phys, q_r, pinned_mask=p_phi, ridge=1e-7)

    sig_z_L = math.sqrt(max(0.0, float(v_z_L))) if (not sing_L and np.isfinite(v_z_L)) else float("inf")
    sig_z_R = math.sqrt(max(0.0, float(v_z_R))) if (not sing_R and np.isfinite(v_z_R)) else float("inf")
    base_diag["sig_z_L_m"] = float(sig_z_L) if np.isfinite(sig_z_L) else None
    base_diag["sig_z_R_m"] = float(sig_z_R) if np.isfinite(sig_z_R) else None

    excited_L = bool(
        (not sing_L)
        and np.isfinite(sig_z_L)
        and (sig_z_L <= _HIP_SOCKET_MAX_Z_SIGMA_M)
        and (diag_z_L >= _HIP_SOCKET_MIN_DIAG_INFO)
    )
    excited_R = bool(
        (not sing_R)
        and np.isfinite(sig_z_R)
        and (sig_z_R <= _HIP_SOCKET_MAX_Z_SIGMA_M)
        and (diag_z_R >= _HIP_SOCKET_MIN_DIAG_INFO)
    )
    base_diag["excited_L"] = excited_L
    base_diag["excited_R"] = excited_R
    if not (excited_L and excited_R):
        base_diag["reason"] = "under_excited_socket"
        return 0.0, base_diag

    q_dz = np.zeros(n_p, dtype=np.float64)
    q_dz[ur_s + 2] = 1.0
    q_dz[ul_s + 2] = -1.0
    v_dz, sing_dz = _schur_query_variance(H_dyn_phys, q_dz, pinned_mask=p_phi, ridge=1e-7)
    if sing_dz or (not np.isfinite(v_dz)) or v_dz < 0.0:
        base_diag["reason"] = "singular"
        return 0.0, base_diag

    denom = float(v_dz) + float(sigma_hip_sym_m) ** 2
    info_hip_sock = (hw_m * hw_m) / max(denom, 1e-12)
    base_diag.update({
        "available": True,
        "sig_dz_m": float(math.sqrt(max(0.0, float(v_dz)))),
        "sigma_sock_deg": float(math.degrees(math.sqrt(denom) / hw_m)),
        "hip_socket_yaw_info": float(info_hip_sock),
        "reason": "ok",
    })
    return float(info_hip_sock), base_diag


# ---------------------------------------------------------------------------
# Public API: Stage R12
# ---------------------------------------------------------------------------
def run_r12_strap_offsets_obs(
    pipe: dict[str, Any],
    r8_out: dict[str, Any],
    r9_out: dict[str, Any] | None = None,
    r11_out: dict[str, Any] | None = None,
    *,
    prior_straps_m: dict[str, dict[str, np.ndarray]] | None = None,
    calibrated_bones_m: dict[str, float] | None = None,
    segment_mask: dict[str, np.ndarray] | None = None,
    attachment_stale_at_end: dict[str, bool] | None = None,
    slip_warnings: list[Any] | None = None,
    sigma_local_thresh_deg: float = 18.0,
    sigma_global_thresh_deg: float = 9.0,
    gamma_local_min: float = 0.35,
    rao_z_thresh: float = 3.5,
) -> dict[str, Any]:
    """Run Stage R12: Band-2 strap polish (BCLS + Rao) & decoupled Dual Observability export."""
    t0 = time.perf_counter()

    # 1. Band-2 strap_4_2hz polish + quiet-window BCLS + Rao verification
    strap_res = _run_band2_strap_polish(
        pipe,
        r8_out,
        r9_out,
        prior_straps_m=prior_straps_m,
        calibrated_bones_m=calibrated_bones_m,
        segment_mask=segment_mask,
        rao_z_thresh=rao_z_thresh,
    )

    # 2. Decoupled H_data / H_data_dyn / H_prior Schur-complement observability
    fim = _compute_r8_data_and_prior_hessians(pipe, r8_out, segment_mask)
    H_data = fim["H_data"]
    H_data_dyn = fim["H_data_dyn"]
    H_prior = fim["H_prior"]
    H_drift_prior = fim["H_drift_prior"]
    # Physical gyro drift-rate smoothness ONLY (zero psi0/phi/dy/dxz/u/bones priors!)
    # prevents unconstrained +/-60 deg knot jumps from blowing up observability variance
    # on unexcited sub-windows while preserving zero heading/mount prior leakage.
    H_data_phys = H_data + H_drift_prior
    H_dyn_phys = H_data_dyn + H_drift_prior
    im = fim["idx_map"]
    active_imus = fim["active_imus"]
    n_p = fim["n_params"]
    psi_idx = int(im["psi0"])
    z2_ambig = _extract_z2_ambiguous_map(r11_out)

    fim_ctx = fim["ctx"]
    pinned_r8 = (np.asarray(fim_ctx["ub"], dtype=np.float64) - np.asarray(fim_ctx["lb"], dtype=np.float64)) <= 1e-12

    # Local S2S observability per body IMU: exact gauge-invariant mount contrast
    # alphaMount = phi_i - psi0 - dy_i (orthogonal to [-1 (psi0), +1..+1 (dy_i)] nullspace!)
    # Evaluated on H_data + drift smoothness ONLY (zero psi0/phi/dy priors).
    var_ref = _REF_MOUNT_SIGMA_RAD ** 2
    stale_map: dict[str, bool] = {
        str(k): bool(v) for k, v in (attachment_stale_at_end or {}).items()
    }
    local_sigma_deg: dict[str, float] = {}
    local_gamma: dict[str, float] = {}
    local_s2s_obs: dict[str, bool] = {}
    nuisance_singular = False

    # Symmetric pure-data observability for arms + R9 shoulder-axis CHEST yaw Fisher
    arm_sig, arm_gam, arm_obs, r9_ch_info_by_side = _compute_arm_local_obs(
        r9_out, z2_ambig,
        sigma_local_thresh_deg=sigma_local_thresh_deg,
        gamma_local_min=gamma_local_min,
    )
    r9_ch_info_total = float(sum(r9_ch_info_by_side.values()))

    # Conditional pinned bilateral hip-socket yaw Fisher for HIP local_s2s_obs ONLY
    # (zero bleed into H_data_dyn or sigma_global_deg).
    hip_sock_info, hip_sock_diag = _compute_hip_socket_local_yaw_info(fim, r8_out)

    for i, s in enumerate(active_imus):
        q_L = np.zeros(n_p, dtype=np.float64)
        q_L[im["phi_start"] + i] = 1.0
        q_L[psi_idx] = -1.0
        q_L[im["dy_start"] + i] = -1.0
        var_L, is_sing = _schur_query_variance(H_data_phys, q_L, pinned_mask=pinned_r8, ridge=1e-7)
        if s == "CHEST" and r9_ch_info_total > 1e-12:
            info_r8 = (1.0 / var_L) if (np.isfinite(var_L) and var_L > 1e-18) else 0.0
            var_L = 1.0 / (info_r8 + r9_ch_info_total)
            is_sing = False
        elif s == "HIP" and hip_sock_info > 1e-12:
            info_r8 = (1.0 / var_L) if (np.isfinite(var_L) and var_L > 1e-18) else 0.0
            var_L = 1.0 / (info_r8 + hip_sock_info)
            is_sing = False
        if is_sing:
            nuisance_singular = True
        sig_deg = math.sqrt(max(0.0, var_L)) * _RAD2DEG if np.isfinite(var_L) else 999.0
        gamma = float(np.clip(1.0 - min(var_L, var_ref) / var_ref, 0.0, 1.0)) if np.isfinite(var_L) else 0.0
        amb = bool(z2_ambig.get(s, False))
        local_sigma_deg[s] = float(sig_deg)
        local_gamma[s] = float(gamma)
        local_s2s_obs[s] = bool(
            (sig_deg <= sigma_local_thresh_deg)
            and (gamma >= gamma_local_min)
            and (not amb)
            and (not stale_map.get(s, False))
            and (fim["n_eff_lower"] > 0.0)
        )

    local_sigma_deg.update(arm_sig)
    local_gamma.update(arm_gam)
    for arm_s, arm_ok in arm_obs.items():
        local_s2s_obs[arm_s] = bool(arm_ok and (not stale_map.get(arm_s, False)))

    # Global body-to-room yaw observability from DYNAMIC-ONLY H_data_dyn (+ drift physics)
    # (SVF_HEAD_CHEST + IMU SVFs + P8 dynamic leg FIM or R6_KNEE; zero static R1/R2/R3,
    # zero psi0/phi/dy priors!). Freeze both static local mount blocks (dy | dxz) so
    # unconstrained leg pitch/common-roll tilts cannot leak into dynamic psi0.
    dy_cols = {im["dy_start"] + i for i in range(len(active_imus))}
    dxz_cols = {im["dxz_start"] + k for k in range(2 * len(active_imus))}
    mount_cols = dy_cols | dxz_cols
    keep_nody = np.array([j for j in range(n_p) if j not in mount_cols], dtype=np.int64)
    pin_nody = pinned_r8[keep_nody]
    pos_psi_nody = int(np.where(keep_nody == psi_idx)[0][0])
    info_G_dyn, sing_G = _schur_scalar_info(
        H_dyn_phys[np.ix_(keep_nody, keep_nody)], pos_psi_nody, pinned_mask=pin_nody, ridge=1e-8
    )
    info_G_dyn_unreg, _ = _schur_scalar_info(
        H_data_dyn[np.ix_(keep_nody, keep_nody)], pos_psi_nody, pinned_mask=pin_nody, ridge=1e-8
    )
    info_G_all, _ = _schur_scalar_info(
        H_data_phys[np.ix_(keep_nody, keep_nody)], pos_psi_nody, pinned_mask=pin_nody, ridge=1e-8
    )
    sigma_global_deg = (
        math.sqrt(1.0 / info_G_dyn) * _RAD2DEG if info_G_dyn > 1e-12 else 999.0
    )
    sigma_global_raw_unreg_deg = (
        math.sqrt(1.0 / info_G_dyn_unreg) * _RAD2DEG if info_G_dyn_unreg > 1e-12 else 999.0
    )
    sigma_global_all_data_deg = (
        math.sqrt(1.0 / info_G_all) * _RAD2DEG if info_G_all > 1e-12 else 999.0
    )

    # Explicit nullspace non-cancellation check on [-1 (psi0), +1..+1 (dy_i)]
    # (shifting psi0 -> psi0 - d and dy_i -> dy_i + d leaves psi0 + dy_i invariant!)
    v_null = np.zeros(n_p, dtype=np.float64)
    v_null[psi_idx] = -1.0
    for i in range(len(active_imus)):
        v_null[im["dy_start"] + i] = +1.0
    vn_norm = float(np.linalg.norm(v_null))
    if vn_norm > 0.0:
        v_null /= vn_norm
    null_curv_dyn = float(v_null @ (H_data_dyn @ v_null))
    diag_dyn_mean = float(np.mean(np.maximum(np.diag(H_data_dyn), 0.0))) if n_p > 0 else 0.0
    nullspace_ratio = float(null_curv_dyn / max(diag_dyn_mean, 1e-9))

    # R7 horizontal travel / turn excitation gate (handle both dict and bool forms!)
    r7_gobs_raw = pipe.get("r7", {}).get("global_room_yaw_obs", False)
    if isinstance(r7_gobs_raw, dict):
        r7_global_obs = bool(r7_gobs_raw.get("observable", False))
        r7_global_reasons = list(r7_gobs_raw.get("reasons", []))
    else:
        r7_global_obs = bool(r7_gobs_raw)
        r7_global_reasons = []
    r7_yaw_info = pipe.get("r7", {}).get("yaw_stats", {})

    # Separate reporting: AM - Anchor room yaw vs AM - MC local mount azimuth
    # Local mount contrast matches q_L = phi - psi0 - dy identically!
    anchor_source = r8_out.get("r_stand_meta", {}).get("anchor_source", "stand_anchor")
    yaw_stand = pipe["r5"].get(anchor_source) or pipe["r5"]["stand_anchor"]
    hmd_yaw_stand_rad = float(yaw_stand["hmd_yaw_stand_rad"])
    psi_body0_rad = float(r8_out["psi_body0_rad"])
    am_minus_anchor_deg = _wrap_deg((psi_body0_rad - hmd_yaw_stand_rad) * _RAD2DEG)
    am_minus_mc_local_deg = {
        s: _wrap_deg((float(r8_out["phi_rad"][s]) - psi_body0_rad - float(r8_out["dy_rad"][s])) * _RAD2DEG)
        for s in active_imus
    }
    if r9_out is not None:
        for side in ("L", "R"):
            if r9_out.get(side, {}).get("solved", False):
                us = r9_out[side]["ua_slot"]
                am_minus_mc_local_deg[us] = _wrap_deg(
                    (float(r9_out[side]["phi_rad"]) - psi_body0_rad - float(r9_out[side]["dy_rad"])) * _RAD2DEG
                )

    # Combined global observability decision (strict: dynamic FIM + R7 excitation + R8 HC yaw obs!)
    r8_hc_yaw_obs = bool(r8_out.get("hc_yaw_obs", True))
    global_room_yaw_obs = bool(
        r7_global_obs
        and r8_hc_yaw_obs
        and (sigma_global_deg <= sigma_global_thresh_deg)
        and np.isfinite(sigma_global_deg)
        and (not sing_G)
    )

    # TSVD Action Rule: hold global room yaw cleanly when global_room_yaw_obs is False
    # and re-reference exported phi_rad by d_psi_hold so r_right & local contrasts stay exact.
    if global_room_yaw_obs:
        global_heading_status = "OBSERVED"
        psi_body0_export_rad = psi_body0_rad
    else:
        global_heading_status = "PROVISIONAL_HOLD"
        psi_body0_export_rad = hmd_yaw_stand_rad
    d_psi_hold = float(_wrap_rad(psi_body0_export_rad - psi_body0_rad))

    # Export verified local S2S mounts (strictly ZERO alphaFl / bone rescaling!)
    local_mounts_verified: dict[str, dict[str, Any]] = {}
    for s in active_imus:
        local_mounts_verified[s] = {
            "phi_rad": float(_wrap_rad(float(r8_out["phi_rad"][s]) + d_psi_hold)),
            "phi_solved_rad": float(r8_out["phi_rad"][s]),
            "phi_local_rel_body_deg": am_minus_mc_local_deg[s],
            "dy_rad": float(r8_out["dy_rad"][s]),
            "dxz_rad": np.asarray(r8_out["dxz_rad"][s], dtype=np.float64).copy(),
            "sigma_local_deg": local_sigma_deg[s],
            "gamma_local": local_gamma[s],
            "local_s2s_obs": local_s2s_obs[s],
            "z2_ambiguous": bool(z2_ambig.get(s, False)),
            "attachment_stale_at_end": bool(stale_map.get(s, False)),
        }
    if r9_out is not None:
        for side in ("L", "R"):
            a = r9_out.get(side, {})
            if a.get("solved", False):
                s = a["ua_slot"]
                local_mounts_verified[s] = {
                    "phi_rad": float(_wrap_rad(float(a["phi_rad"]) + d_psi_hold)),
                    "phi_solved_rad": float(a["phi_rad"]),
                    "phi_local_rel_body_deg": am_minus_mc_local_deg[s],
                    "dy_rad": float(a["dy_rad"]),
                    "dxz_rad": np.asarray(a["dxz_rad"], dtype=np.float64).copy(),
                    "sigma_local_deg": local_sigma_deg.get(s, 999.0),
                    "gamma_local": local_gamma.get(s, 0.0),
                    "local_s2s_obs": local_s2s_obs.get(s, False),
                    "z2_ambiguous": bool(z2_ambig.get(s, False)),
                    "attachment_stale_at_end": bool(stale_map.get(s, False)),
                }

    tau_opt = abs(float(r8_out.get("options", {}).get("optical_tau_s", 0.0)))
    tau_max = abs(float(pipe.get("max_abs_optical_tau_s", 0.0)))
    openvr_tau = pipe.get("openvr_pose_lead_tau")
    if isinstance(openvr_tau, dict):
        tmap = openvr_tau.get("tau_s_by_slot")
        if isinstance(tmap, dict):
            tau_max = max(tau_max, max((abs(float(v)) for v in tmap.values()), default=0.0))
    tau_any = max(tau_opt, tau_max)
    wall_s = float(time.perf_counter() - t0)
    return {
        "mode": r8_out.get("mode", "fts"),
        "lock_cal_bones": bool(r8_out.get("lock_cal_bones", False)),
        "zero_alpha_fl": True,
        "zero_162_prior": True,
        "tau_locked_zero": bool(tau_any < 1e-12),
        # Band-2 strap polish & Rao verification
        "strap_polish": strap_res,
        "straps": strap_res["edges"],
        "bcls_applied_edges": strap_res["bcls_applied_edges"],
        "femur_tibia_sum_cm": strap_res["femur_tibia_sum_cm"],
        "shin_visual_preview_m": strap_res["shin_visual_preview_m"],
        # Dual Observability & TSVD Export
        "local_s2s_obs": local_s2s_obs,
        "attachment_stale_at_end": dict(stale_map),
        "slip_warnings": list(slip_warnings or []),
        "local_sigma_deg": local_sigma_deg,
        "local_gamma": local_gamma,
        "local_obs_count": int(sum(1 for v in local_s2s_obs.values() if v)),
        "local_total_count": int(len(local_s2s_obs)),
        "global_room_yaw_obs": global_room_yaw_obs,
        "global_heading_status": global_heading_status,
        "sigma_global_deg": float(sigma_global_deg),
        "sigma_global_raw_unreg_deg": float(sigma_global_raw_unreg_deg),
        "sigma_global_all_data_deg": float(sigma_global_all_data_deg),
        "h_g_dyn_schur": float(info_G_dyn),
        "h_g_all_data_schur": float(info_G_all),
        "r7_global_room_yaw_obs": r7_global_obs,
        "r8_hc_yaw_obs": r8_hc_yaw_obs,
        "r8_hc_yaw_info": float(r8_out.get("hc_yaw_info", float("nan"))),
        "r7_global_reasons": r7_global_reasons,
        "r7_yaw_travel_stats": r7_yaw_info,
        "nullspace_ratio": float(nullspace_ratio),
        "null_curv_dyn": float(null_curv_dyn),
        "nuisance_singular": bool(nuisance_singular or sing_G),
        "am_minus_anchor_deg": float(am_minus_anchor_deg),
        "am_minus_mc_local_deg": am_minus_mc_local_deg,
        "hmd_yaw_stand_rad": float(hmd_yaw_stand_rad),
        "psi_body0_solved_rad": float(psi_body0_rad),
        "psi_body0_export_rad": float(psi_body0_export_rad),
        "psi_body0_export_deg": float(_wrap_deg(psi_body0_export_rad * _RAD2DEG)),
        "local_mounts_verified": local_mounts_verified,
        "bones_m_export": merged_bones(r8_out, r9_out or {}, calibrated_bones_m),
        "eye_height_m_export": float(r8_out["eye_height_m"]),
        "y_floor_m_export": float(r8_out["y_floor_m"]),
        "raw_y_floor_m": float(r8_out.get("raw_y_floor_m", r8_out["y_floor_m"])),
        "free_eye_height_m": r8_out.get("free_eye_height_m"),
        "floor_enforced_zero": bool(r8_out.get("floor_enforced_zero", False)),
        "floor_status": str(r8_out.get("floor_status", "FREE_FLOOR_DISABLED")),
        "floor_height_warning": bool(r8_out.get("floor_height_warning", False)),
        "suggested_floor_offset_m": (
            float(r8_out["suggested_floor_offset_m"])
            if r8_out.get("suggested_floor_offset_m") is not None
            else None
        ),
        "floor_warning_message": str(r8_out.get("floor_warning_message", "")),
        "floor_sensitivity": r8_out.get("floor_sensitivity"),
        "deep_25p_sole_y_cm": r8_out.get("deep_25p_sole_y_cm", None),
        "fim_diagnostics": {
            "g_ac_by_channel": fim["g_ac_by_channel"],
            "g_ac_100hz_by_channel": fim["g_ac_100hz_by_channel"],
            "g_ac_decim_by_channel": fim["g_ac_decim_by_channel"],
            "corr_n": fim["corr_n"],
            "n_eff_lower": fim["n_eff_lower"],
            "n_eff_svf": fim["n_eff_svf"],
            "svf_unif_used": fim["svf_unif_used"],
            "p8_leg_fim_used": fim["p8_leg_fim_used"],
            "r9_chest_yaw_info_by_side": r9_ch_info_by_side,
            "r9_chest_yaw_info_total": r9_ch_info_total,
            "hip_socket_yaw_info": float(hip_sock_info),
            "hip_socket_assumption": "anatomical_pelvis_symmetry",
            "hip_socket_diagnostics": hip_sock_diag,
            "p8_obs_dyn_by_side": fim["p8_obs_dyn_by_side"],
            "h_data_trace": float(np.trace(H_data)),
            "h_data_dyn_trace": float(np.trace(H_data_dyn)),
            "h_prior_trace": float(np.trace(H_prior)),
        },
        "thresholds": {
            "sigma_local_thresh_deg": float(sigma_local_thresh_deg),
            "sigma_global_thresh_deg": float(sigma_global_thresh_deg),
            "gamma_local_min": float(gamma_local_min),
            "rao_z_thresh": float(rao_z_thresh),
        },
        "wall_s": wall_s,
    }
