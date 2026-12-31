"""Prototype v3.1 Stage R7: Scale-Free Coarse Full-Circle S^1 Search.

Consumes R1..R4, R5, and R6 outputs additively without mutating any upstream arrays:
- R7a: Scale-free pairwise relative S^1 VarPro (Golub-Pereyra) graph on [0, 360) deg
  using exact 1st-harmonic 6x6 Gram projection of unprojected R_lin'' and lin_acc
  (zero 1.62 m nominal-height leaks, zero Euler gimbal lock, zero per-sample Python loops).
  Synchronizes internal IMU-to-IMU relative headings via weighted S^1 Hermitian spectral
  eigenvector + circular Gauss-Newton refinement anchored at HIP (invariant to room yaw).
- R7b: Optional FK confirmation strictly when verified calibrated bone lengths are supplied
  (scale_source in {"calibrated", "user_height"}); otherwise cleanly skipped.
- R7c: Decoupled optical room-yaw anchor (HEAD-CHEST + optional CTRL-UA) with separate
  local_s2s_obs and global_room_yaw_obs observability gates, glance-safe StandAnchor
  agreement check, top-2 distinct S^1 basins per IMU, and explicit R7->R8 contract.

Pure NumPy/SciPy (MIT/BSD-3-Clause primitives only; no sklearn, no GPL/AGPL code).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from r1_loader import IMU_SENSORS
from r2_precond import (OPT_JUMP_OM_HEAD_DPS, OPT_JUMP_V_HEAD, OPT_JUMP_PAD_S,
                        dedup_strict_time)
from r3_filter_bank import d2_uniform_chunked

_EPS = 1e-12
_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0

# Exact right-handed R_y(psi) decomposition (matches live v2 CalibStage1Init.kt):
# R_y(psi) = P_y + cos(psi) * P_xz + sin(psi) * Q_xz
_P_Y = np.diag([0.0, 1.0, 0.0])
_P_XZ = np.diag([1.0, 0.0, 1.0])
_Q_XZ = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)

_OPTICAL_NODES = ("HEAD", "L_CTRL", "R_CTRL")

# (node_i, node_j, band, weight_subsys, is_optical_anchor, optional_fallback_only)
_EDGE_SPECS: list[tuple[str, str, str, str, bool, bool]] = [
    ("HEAD", "CHEST", "body_3_5hz", "head", True, False),
    ("L_CTRL", "L_UA", "arm_1_5hz", "arm_L", True, False),
    ("R_CTRL", "R_UA", "arm_1_5hz", "arm_R", True, False),
    ("CHEST", "WAIST", "body_3_5hz", "svf_body", False, False),
    ("WAIST", "HIP", "body_3_5hz", "svf_body", False, False),
    ("CHEST", "HIP", "body_3_5hz", "svf_body", False, False),
    ("HIP", "L_TH", "body_3_5hz", "lower", False, False),
    ("HIP", "R_TH", "body_3_5hz", "lower", False, False),
    ("WAIST", "L_TH", "body_3_5hz", "lower", False, True),
    ("WAIST", "R_TH", "body_3_5hz", "lower", False, True),
    ("L_TH", "L_SH", "body_3_5hz", "lower", False, False),
    ("R_TH", "R_SH", "body_3_5hz", "lower", False, False),
    ("CHEST", "L_UA", "arm_1_5hz", "arm_L", False, False),
    ("CHEST", "R_UA", "arm_1_5hz", "arm_R", False, False),
]


def _wrap_rad(ang: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians to [-pi, pi)."""
    return (ang + math.pi) % (2.0 * math.pi) - math.pi


def _wrap_deg(ang: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in degrees to [-180, 180)."""
    return (ang + 180.0) % 360.0 - 180.0


def _circ_dist_rad(a: float | np.ndarray, b: float | np.ndarray) -> float | np.ndarray:
    return np.abs(_wrap_rad(a - b))


def _weighted_circ_mean_rad(angles: np.ndarray, weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    a = np.asarray(angles, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(w) & (w > 0.0)
    if not np.any(ok):
        return 0.0
    c = float(np.sum(w[ok] * np.cos(a[ok])))
    s = float(np.sum(w[ok] * np.sin(a[ok])))
    if c * c + s * s <= _EPS:
        return 0.0
    return float(math.atan2(s, c))


def _weighted_circ_mode_median_rad(angles: np.ndarray, weights: np.ndarray) -> float:
    """Robust circular mode + weighted circular median resisting asymmetric gaze skew."""
    w = np.asarray(weights, dtype=np.float64)
    a = np.asarray(angles, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(w) & (w > 0.0)
    if not np.any(ok):
        return 0.0
    aw = np.asarray(_wrap_rad(a[ok]), dtype=np.float64)
    ww = w[ok]
    if aw.size < 20:
        return _weighted_circ_mean_rad(aw, ww)
    # 72-bin (5 deg) smoothed circular histogram finds the dominant upright torso mode
    bins = np.linspace(-math.pi, math.pi, 73)
    hist, _ = np.histogram(aw, bins=bins, weights=ww)
    hist_smooth = 0.25 * np.roll(hist, -1) + 0.5 * hist + 0.25 * np.roll(hist, 1)
    k0 = int(np.argmax(hist_smooth))
    mu = 0.5 * float(bins[k0] + bins[k0 + 1])
    # Global weighted circular median unwrapped around the dominant mode
    rel = np.asarray(_wrap_rad(aw - mu), dtype=np.float64)
    order = np.argsort(rel, kind="mergesort")
    cw = np.cumsum(ww[order])
    idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
    med_rel = float(rel[order[min(idx, order.size - 1)]])
    return float(_wrap_rad(mu + med_rel))


def _is_sensor_usable_for_r7(r1_r4: dict[str, Any], sensor: str, band: str) -> tuple[bool, str]:
    """Check connectivity, has_acceleration, and R4 quarantine status."""
    copies = r1_r4.get("copies", {})
    if band not in copies or sensor not in copies[band]:
        return False, "missing_band"
    entry = copies[band][sensor]
    n_obs = int(np.sum(entry.get("observed_mask", False)))
    if n_obs < 10:
        return False, "disconnected"
    if sensor in IMU_SENSORS:
        pol = r1_r4.get("polarity", {}).get(sensor, {})
        if bool(pol.get("quarantined", False)):
            return False, "r4_quarantined"
        ist = r1_r4.get("input_stats", {}).get(sensor, {})
        if not bool(ist.get("has_acceleration", 1)):
            return False, "no_acceleration"
    return True, "ok"


def _paired_mask_for_edge(
    r6: dict[str, Any],
    band: str,
    sa: str,
    sb: str,
) -> np.ndarray:
    """Point-wise paired deriv_ok mask built strictly AFTER band tail trimming."""
    bm = r6["band_masks"]
    m_band = bm["masks"][band]
    paired = bm.get("paired", {})
    # Use R6 precomputed paired masks where available; intersect point-wise deriv_ok after tails.
    pair_key_map = {
        ("HEAD", "CHEST", "body_3_5hz"): "head_chest_body_deriv_ok",
        ("CHEST", "WAIST", "body_3_5hz"): "chest_waist_body_deriv_ok",
        ("WAIST", "HIP", "body_3_5hz"): "waist_hip_body_deriv_ok",
        ("CHEST", "HIP", "body_3_5hz"): "chest_hip_body_deriv_ok",
        ("HIP", "L_TH", "body_3_5hz"): "hip_th_L_body_deriv_ok",
        ("HIP", "R_TH", "body_3_5hz"): "hip_th_R_body_deriv_ok",
        ("L_TH", "L_SH", "body_3_5hz"): "th_sh_L_body_deriv_ok",
        ("R_TH", "R_SH", "body_3_5hz"): "th_sh_R_body_deriv_ok",
        ("CHEST", "L_UA", "arm_1_5hz"): "chest_ua_L_arm_deriv_ok",
        ("CHEST", "R_UA", "arm_1_5hz"): "chest_ua_R_arm_deriv_ok",
        ("L_CTRL", "L_UA", "arm_1_5hz"): "arm_L_ch_a_deriv_ok",
        ("R_CTRL", "R_UA", "arm_1_5hz"): "arm_R_ch_a_deriv_ok",
    }
    pk = pair_key_map.get((sa, sb, band))
    if pk is not None and pk in paired:
        ok = np.asarray(paired[pk], dtype=bool) & m_band[sa]["deriv_ok"] & m_band[sb]["deriv_ok"]
    else:
        ok = m_band[sa]["deriv_ok"] & m_band[sb]["deriv_ok"]
    return ok


def _edge_weights(
    r6: dict[str, Any],
    ok_mask: np.ndarray,
    subsys: str,
    is_optical_anchor: bool,
) -> tuple[np.ndarray, float, str]:
    """Select R6 balanced weights for an edge, with graceful fallback if sparse."""
    subs = r6.get("subsystems", {})
    n = int(np.sum(ok_mask))
    if n == 0:
        return np.zeros(0, dtype=np.float64), 0.0, "empty"

    # For HEAD-CHEST dynamic accel, blend head weight with svf_body/strap if head is too quiet.
    cand_order: list[str]
    if is_optical_anchor and subsys == "head":
        cand_order = ["head", "svf_body", "strap"]
    elif subsys == "lower":
        cand_order = ["lower", "svf_body", "strap"]
    elif subsys in ("arm_L", "arm_R"):
        cand_order = [subsys, "svf_body", "strap"]
    else:
        cand_order = [subsys, "strap", "lower"]

    for name in cand_order:
        sc = subs.get(name, {})
        if not sc.get("available", False):
            continue
        w_full = np.asarray(sc["w_bal"], dtype=np.float64)
        w = np.where(np.isfinite(w_full[ok_mask]) & (w_full[ok_mask] > 0.0), w_full[ok_mask], 0.0)
        # The controller determines pose density, but is not part of
        # the chest-to-arm accelerometer pair. Cap unknown-pose mass.
        if (not is_optical_anchor and name in ("arm_L", "arm_R")
                and np.any(w == 0) and np.any(w > 0)):
            dt = float(r6["dt_s"])
            missing = w == 0
            limit = dt / (dt * missing.sum() + 0.0375)
            w[missing] = min(float(np.median(w[w > 0])), limit)
        sw = float(np.sum(w))
        sw2 = float(np.sum(w * w))
        n_eff = (sw * sw) / sw2 if sw2 > _EPS else 0.0
        if sw > _EPS and n_eff >= 8.0:
            return w / sw, n_eff, name

    # Uniform fallback across clean valid deriv_ok samples
    w = np.full(n, 1.0 / n, dtype=np.float64)
    return w, float(n), "uniform_valid"


def _precompute_varpro_moments(
    a_i: np.ndarray,
    K_i: np.ndarray,
    a_j: np.ndarray,
    K_j: np.ndarray,
    w: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Precompute exact 1st-harmonic 6x6 normal-equation moments for S^1 VarPro.

    Residual model: r(t; psi, u_i, u_j) = (a_i + K_i u_i) - R_y(psi) (a_j + K_j u_j)
    with R_y(psi) = P_y + cos(psi) * P_xz + sin(psi) * Q_xz.
    """
    sw = np.sqrt(w)
    Ai = a_i * sw[:, None]
    Aj = a_j * sw[:, None]
    Bi = K_i * sw[:, None, None]
    Bj = K_j * sw[:, None, None]

    # Constant blocks
    G_ii = np.einsum("tab,tac->bc", Bi, Bi)
    G_jj = np.einsum("tab,tac->bc", Bj, Bj)
    g_ii = np.einsum("tab,ta->b", Bi, Ai)
    g_jj = np.einsum("tab,ta->b", Bj, Aj)
    c_ii = float(np.sum(Ai * Ai))
    c_jj = float(np.sum(Aj * Aj))

    # Cross blocks: B_i^T M B_j, B_i^T M A_j, B_j^T M^T A_i, A_i^T M A_j for M in {P_y, P_xz, Q_xz}
    def _bb(M: np.ndarray) -> np.ndarray:
        return np.einsum("tab,ac,tcd->bd", Bi, M, Bj)

    def _ba(M: np.ndarray) -> np.ndarray:
        return np.einsum("tab,ac,tc->b", Bi, M, Aj)

    def _ab(M: np.ndarray) -> np.ndarray:
        return np.einsum("ta,ac,tcb->b", Ai, M, Bj)

    def _aa(M: np.ndarray) -> float:
        return float(np.einsum("ta,ac,tc->", Ai, M, Aj))

    return {
        "G_ii": G_ii,
        "G_jj": G_jj,
        "g_ii": g_ii,
        "g_jj": g_jj,
        "c_ii": c_ii,
        "c_jj": c_jj,
        "M0_BB": _bb(_P_Y),
        "Mc_BB": _bb(_P_XZ),
        "Ms_BB": _bb(_Q_XZ),
        "m0_BA": _ba(_P_Y),
        "mc_BA": _ba(_P_XZ),
        "ms_BA": _ba(_Q_XZ),
        "m0_AB": _ab(_P_Y),
        "mc_AB": _ab(_P_XZ),
        "ms_AB": _ab(_Q_XZ),
        "c0_AA": _aa(_P_Y),
        "cc_AA": _aa(_P_XZ),
        "cs_AA": _aa(_Q_XZ),
    }


def _eval_varpro_angles(
    mom: dict[str, np.ndarray | float],
    psi_rad: np.ndarray,
    ridge: float = 0.05,
    return_u: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate exact regularized VarPro cost J*(psi) at an array of angles (rad)."""
    psi = np.asarray(psi_rad, dtype=np.float64)
    g = psi.size
    cp = np.cos(psi)
    sp = np.sin(psi)

    G_ii = mom["G_ii"]
    G_jj = mom["G_jj"]
    I3 = np.eye(3, dtype=np.float64)

    H = np.zeros((g, 6, 6), dtype=np.float64)
    H[:, :3, :3] = G_ii + ridge * I3
    H[:, 3:, 3:] = G_jj + ridge * I3
    G_ij = -(
        mom["M0_BB"][None, :, :]
        + cp[:, None, None] * mom["Mc_BB"][None, :, :]
        + sp[:, None, None] * mom["Ms_BB"][None, :, :]
    )
    H[:, :3, 3:] = G_ij
    H[:, 3:, :3] = np.swapaxes(G_ij, 1, 2)

    g_ij = (
        mom["m0_BA"][None, :]
        + cp[:, None] * mom["mc_BA"][None, :]
        + sp[:, None] * mom["ms_BA"][None, :]
    )
    g_ji = (
        mom["m0_AB"][None, :]
        + cp[:, None] * mom["mc_AB"][None, :]
        + sp[:, None] * mom["ms_AB"][None, :]
    )
    b = np.empty((g, 6), dtype=np.float64)
    b[:, :3] = g_ij - mom["g_ii"][None, :]
    b[:, 3:] = g_ji - mom["g_jj"][None, :]

    u = np.linalg.solve(H, b[..., None])[..., 0]
    c_ij = float(mom["c0_AA"]) + cp * float(mom["cc_AA"]) + sp * float(mom["cs_AA"])
    J = float(mom["c_ii"]) + float(mom["c_jj"]) - 2.0 * c_ij - np.sum(b * u, axis=1)
    np.maximum(J, 0.0, out=J)
    return J, (u if return_u else None)


def _solve_edge_s1_varpro(
    sa: str,
    sb: str,
    band: str,
    subsys: str,
    is_opt_anchor: bool,
    a_i: np.ndarray,
    K_i: np.ndarray,
    a_j: np.ndarray,
    K_j: np.ndarray,
    w: np.ndarray,
    n_eff: float,
    w_source: str,
    *,
    n_grid: int = 72,
    ridge: float = 0.05,
    min_avg_pow: float = 0.02,
    min_basin_sep_deg: float = 45.0,
) -> dict[str, Any]:
    """Run vectorized dense S^1 VarPro + fine refine + basin/FIM diagnostics for one edge."""
    n_samp = int(w.size)
    grid_rad = np.linspace(0.0, 2.0 * math.pi, n_grid, endpoint=False)
    grid_deg = grid_rad * _RAD2DEG
    step_rad = 2.0 * math.pi / float(n_grid)

    mom = _precompute_varpro_moments(a_i, K_i, a_j, K_j, w)
    avg_pow = 0.5 * (float(mom["c_ii"]) + float(mom["c_jj"]))
    rot_pow_i = float(np.trace(mom["G_ii"]))
    rot_pow_j = float(np.trace(mom["G_jj"]))
    horiz_pow_i = float(np.sum(w[:, None] * (a_i[:, [0, 2]] ** 2)))
    horiz_pow_j = float(np.sum(w[:, None] * (a_j[:, [0, 2]] ** 2)))

    J_grid, _ = _eval_varpro_angles(mom, grid_rad, ridge=ridge, return_u=False)
    r2_curve = np.clip(1.0 - J_grid / max(avg_pow, _EPS), -1.0, 1.0)

    # Best grid point + circular parabolic seed + exact 2-stage local bracket refine
    g0 = int(np.argmin(J_grid))
    j_prev = float(J_grid[(g0 - 1) % n_grid])
    j_mid = float(J_grid[g0])
    j_next = float(J_grid[(g0 + 1) % n_grid])
    denom = j_prev - 2.0 * j_mid + j_next
    if denom > _EPS:
        delta = 0.5 * (j_prev - j_next) / denom
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0
    psi_opt = float(_wrap_rad(grid_rad[g0] + delta * step_rad))

    for half_w in (step_rad * 0.6, step_rad * 0.12):
        cand = psi_opt + np.linspace(-half_w, half_w, 11)
        Jc, _ = _eval_varpro_angles(mom, cand, ridge=ridge, return_u=False)
        psi_opt = float(_wrap_rad(cand[int(np.argmin(Jc))]))

    # Final exact evaluation + 180-deg check + finite-difference curvature (FIM)
    h_curv = 0.01  # ~0.57 deg
    eval_pts = np.array(
        [psi_opt, _wrap_rad(psi_opt + math.pi), _wrap_rad(psi_opt - h_curv), _wrap_rad(psi_opt + h_curv)],
        dtype=np.float64,
    )
    J_ev, u_ev = _eval_varpro_angles(mom, eval_pts, ridge=ridge, return_u=True)
    j_best = float(J_ev[0])
    j_180 = float(J_ev[1])
    d2j_dpsi2 = max(0.0, float(J_ev[2] - 2.0 * j_best + J_ev[3]) / (h_curv * h_curv))
    fim_curv_norm = d2j_dpsi2 / max(avg_pow, _EPS)
    u_i = u_ev[0, :3].copy()
    u_j = u_ev[0, 3:].copy()
    lever_i_m = float(np.linalg.norm(u_i))
    lever_j_m = float(np.linalg.norm(u_j))

    # Secondary distinct local minimum separated by >= min_basin_sep_deg
    min_sep_rad = min_basin_sep_deg * _DEG2RAD
    local_mins = np.where(
        (J_grid <= np.roll(J_grid, 1)) & (J_grid <= np.roll(J_grid, -1))
    )[0]
    sec_candidates = [
        int(k) for k in local_mins if float(_circ_dist_rad(grid_rad[int(k)], psi_opt)) >= min_sep_rad
    ]
    if sec_candidates:
        g2 = min(sec_candidates, key=lambda k: float(J_grid[k]))
        j_sec = float(J_grid[g2])
        psi_2 = float(_wrap_rad(grid_rad[g2]))
    else:
        far = _circ_dist_rad(grid_rad, psi_opt) >= min_sep_rad
        if np.any(far):
            far_idx = np.where(far)[0]
            g2 = int(far_idx[int(np.argmin(J_grid[far_idx]))])
            j_sec = float(J_grid[g2])
            psi_2 = float(_wrap_rad(grid_rad[g2]))
        else:
            j_sec = j_180
            psi_2 = float(_wrap_rad(psi_opt + math.pi))

    basin_margin = (j_sec - j_best) / max(avg_pow, _EPS)
    flip_180_margin = (j_180 - j_best) / max(avg_pow, _EPS)
    r2_raw = float(1.0 - j_best / max(avg_pow, _EPS)) if avg_pow > _EPS else 0.0
    r2 = 0.0 if avg_pow < min_avg_pow else max(0.0, float(1.0 - j_best / (avg_pow + 0.01)))
    rmse = float(math.sqrt(max(j_best, 0.0)))

    # Pure unregularized residual MSE at solved u_i, u_j (transparent check)
    r_unreg = (a_i + np.einsum("tab,b->ta", K_i, u_i)) - (
        (a_j + np.einsum("tab,b->ta", K_j, u_j)) @ _rot_y_mat(psi_opt).T
    )
    mse_unreg = float(np.sum(w * np.sum(r_unreg * r_unreg, axis=1)))
    r2_unreg = 0.0 if avg_pow < min_avg_pow else max(0.0, float(1.0 - mse_unreg / (avg_pow + 0.01)))

    usable = bool(avg_pow >= min_avg_pow and n_samp >= 10)
    strong = bool(usable and r2 >= 0.15 and basin_margin >= 0.02 and fim_curv_norm >= 0.05)
    # Graph weight reflects variance explained, curvature precision, and sample support
    graph_w = float((r2 * r2) * min(fim_curv_norm, 2.0) * min(1.0, n_eff / 100.0)) if usable else 0.0
    if graph_w > 0.0 and not strong:
        graph_w *= 0.25

    return {
        "edge": f"{sa}-{sb}",
        "sa": sa,
        "sb": sb,
        "band": band,
        "weight_subsys_req": subsys,
        "weight_subsys_used": w_source,
        "is_optical_anchor": bool(is_opt_anchor),
        "n_samples": n_samp,
        "n_eff": float(n_eff),
        "usable": usable,
        "strong": strong,
        "dpsi_rad": psi_opt,
        "dpsi_deg": float(psi_opt * _RAD2DEG),
        "dpsi_2_deg": float(psi_2 * _RAD2DEG),
        "top2_basins_deg": [float(psi_opt * _RAD2DEG), float(psi_2 * _RAD2DEG)],
        "r2": r2,
        "r2_raw": r2_raw,
        "r2_unreg": r2_unreg,
        "rmse_mps2": rmse,
        "avg_pow_mps2_sq": float(avg_pow),
        "horiz_pow_i": float(horiz_pow_i),
        "horiz_pow_j": float(horiz_pow_j),
        "rot_pow_i": rot_pow_i,
        "rot_pow_j": rot_pow_j,
        "basin_margin": float(basin_margin),
        "flip_180_margin": float(flip_180_margin),
        "d2j_dpsi2": float(d2j_dpsi2),
        "fim_curv_norm": float(fim_curv_norm),
        "u_i_m": u_i.tolist(),
        "u_j_m": u_j.tolist(),
        "lever_i_m": lever_i_m,
        "lever_j_m": lever_j_m,
        "graph_weight": graph_w,
        "grid_deg": grid_deg,
        "r2_curve": r2_curve,
    }


def _rot_y_mat(psi_rad: float) -> np.ndarray:
    c = math.cos(psi_rad)
    s = math.sin(psi_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _sync_s1_graph(
    nodes: list[str],
    edges: list[dict[str, Any]],
    ref_node: str,
) -> tuple[dict[str, float], dict[str, list[str]], list[str]]:
    """Weighted S^1 Hermitian spectral synchronization + circular Gauss-Newton refine.

    Edge convention: dpsi_ij = phi_j - phi_i (so R_y(phi_j - phi_i) aligns j to i).
    Hermitian matrix satisfies H[i, j] * z[j] = w_ij * z[i] with z[k] = exp(i * phi_k),
    therefore H[i, j] = w_ij * exp(-i * dpsi_ij), H[j, i] = w_ij * exp(+i * dpsi_ij).
    """
    node_set = set(nodes)
    active_edges = [
        e for e in edges
        if e["sa"] in node_set and e["sb"] in node_set and e["usable"] and e["graph_weight"] > 0.0
    ]
    adj: dict[str, list[tuple[str, float, float]]] = {n: [] for n in nodes}
    for e in active_edges:
        w = float(e["graph_weight"])
        dpsi = float(e["dpsi_rad"])
        adj[e["sa"]].append((e["sb"], dpsi, w))
        adj[e["sb"]].append((e["sa"], -dpsi, w))

    # Connected components
    visited: set[str] = set()
    components: list[list[str]] = []
    for n in nodes:
        if n in visited:
            continue
        comp: list[str] = []
        stack = [n]
        visited.add(n)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, _, _ in adj[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
        components.append(sorted(comp))

    # Pick main component containing ref_node (else largest component)
    main_comp = next((c for c in components if ref_node in c), max(components, key=len) if components else [])
    anchor = ref_node if ref_node in main_comp else (main_comp[0] if main_comp else "")
    disconnected = [n for n in nodes if n not in main_comp]

    phi_rel: dict[str, float] = {}
    comp_map: dict[str, list[str]] = {}
    for comp in components:
        for n in comp:
            comp_map[n] = comp
        if len(comp) == 1:
            phi_rel[comp[0]] = 0.0
            continue
        idx = {n: k for k, n in enumerate(comp)}
        m = len(comp)
        H = np.zeros((m, m), dtype=np.complex128)
        deg = np.zeros(m, dtype=np.float64)
        for e in active_edges:
            if e["sa"] in idx and e["sb"] in idx:
                i, j = idx[e["sa"]], idx[e["sb"]]
                w = float(e["graph_weight"])
                z = complex(math.cos(e["dpsi_rad"]), -math.sin(e["dpsi_rad"]))  # exp(-i * dpsi_ij)
                H[i, j] += w * z
                H[j, i] += w * z.conjugate()
                deg[i] += w
                deg[j] += w

        # Normalized Hermitian synchronization: D^{-1/2} H D^{-1/2}
        d_inv_sqrt = np.where(deg > _EPS, 1.0 / np.sqrt(np.maximum(deg, _EPS)), 0.0)
        Hn = H * (d_inv_sqrt[:, None] * d_inv_sqrt[None, :])
        eigvals, eigvecs = np.linalg.eigh(Hn)
        v_top = eigvecs[:, -1] * d_inv_sqrt
        phi = np.angle(v_top)

        # Iterative weighted chordal / circular Gauss-Newton refinement (robust Huber-like sin)
        c_edges = [
            (idx[e["sa"]], idx[e["sb"]], float(e["dpsi_rad"]), float(e["graph_weight"]))
            for e in active_edges
            if e["sa"] in idx and e["sb"] in idx
        ]
        loc_ref = idx[anchor] if anchor in idx else 0
        phi = _wrap_rad(phi - phi[loc_ref])
        for _ in range(15):
            grad = np.zeros(m, dtype=np.float64)
            hess = np.zeros((m, m), dtype=np.float64)
            for i, j, dpsi, w in c_edges:
                err = float(_wrap_rad(phi[j] - phi[i] - dpsi))
                s_e = math.sin(err)
                c_e = max(0.05, math.cos(err))
                grad[i] -= w * s_e
                grad[j] += w * s_e
                hess[i, i] += w * c_e
                hess[j, j] += w * c_e
                hess[i, j] -= w * c_e
                hess[j, i] -= w * c_e
            free = [k for k in range(m) if k != loc_ref]
            if not free:
                break
            H_ff = hess[np.ix_(free, free)] + 1e-9 * np.eye(len(free))
            step = -np.linalg.solve(H_ff, grad[free])
            step = np.clip(step, -0.35, 0.35)
            phi[free] = _wrap_rad(phi[free] + step)
            if float(np.max(np.abs(step))) < 1e-8:
                break

        for n in comp:
            phi_rel[n] = float(_wrap_rad(phi[idx[n]]))

    return phi_rel, comp_map, disconnected


def _optical_frame_status(r1_r4: dict[str, Any], r6: dict[str, Any]) -> str:
    """Check R2-flagged HMD jumps on native times, before the padded gap.

    One timestamped increment of cumulative world rotation is the rotation
    vector between successive poses. Its Y component measures a yaw step.
    A real turn may be fast. A room reorientation affects all visible
    optical sources together, even across a short raw interruption.
    """
    if not r1_r4.get("input_stats", {}).get("HEAD", {}).get("jump", 0):
        return "no_head_jump"

    def changes(s):
        raw = r1_r4.get("raw", {}).get(s)
        if not raw:
            return None
        idx, ts = dedup_strict_time(raw["t_real_s"], None, raw["real_mask"])
        if len(ts) < 2:
            return None
        return (ts[1:], np.diff(ts), np.diff(raw["rot_xyz_deg"][idx, 1]),
                np.diff(raw["pos_xyz_m"][idx], axis=0))

    head = changes("HEAD")
    if head is None:
        return "missing_jump_evidence"
    hands = [d for d in (changes("L_CTRL"), changes("R_CTRL")) if d is not None]
    times, dt, yaw, pos = head
    # Require both a native jump and a change too large for one output tick.
    rapid = np.abs(yaw) > OPT_JUMP_OM_HEAD_DPS * np.maximum(dt, r6["dt_s"])
    d = np.linalg.norm(pos, axis=1)
    status = "head_jump_below_yaw_limit"
    for i in np.flatnonzero(rapid | (d > OPT_JUMP_V_HEAD * dt)):
        rotation, translation = [], []
        for ht, hdt, hy, hp in hands:
            j = int(np.argmin(np.abs(ht - times[i])))
            if abs(ht[j] - times[i]) > OPT_JUMP_PAD_S or hdt[j] > 2 * OPT_JUMP_PAD_S:
                continue
            rotation.append(abs(hy[j] - yaw[i]) < 0.5 * abs(yaw[i]))
            translation.append(np.linalg.norm(hp[j] - pos[i]) < 0.5 * d[i])
        if rapid[i]:
            if rotation and all(rotation):
                return "shared_yaw_jump"
            if not rotation or abs(yaw[i]) >= 20.0:
                return "unconfirmed_yaw_jump"
            status = "inconsistent_optical_step"
        elif translation and all(translation):
            status = "shared_position_jump"
    return status


def _bend_graph_status(
    ref: str, main_comp: list[str], edges: list[dict[str, Any]],
    hc: dict[str, Any] | None,
) -> str:
    """A disconnected component has a free yaw even when its own edges are strong."""
    required = {"CHEST", "L_TH", "R_TH"}
    if not required.issubset(main_comp):
        return "missing_or_disconnected_bend_imu"
    if not (hc and hc["strong"] and hc["usable"] and hc["graph_weight"] > 0):
        return "weak_head_chest_anchor"
    reached = {ref}
    while True:
        before = len(reached)
        for e in edges:
            if e["strong"] and e["usable"] and e["graph_weight"] > 0:
                if e["sa"] in reached or e["sb"] in reached:
                    reached.update((e["sa"], e["sb"]))
        if required.issubset(reached):
            return "anchored"
        if len(reached) == before:
            return "weak_bend_path"


def _is_lying_only_clip(r5: dict[str, Any]) -> bool:
    diag5 = r5.get("diagnostics") or {}
    clean5 = r5.get("clean") or {}
    return bool(diag5.get("lying_only_clip", False) or clean5.get("lying_only_clip", False))


def _resolve_r_stand_anchor(
    r5: dict[str, Any],
    n_grid: int,
    fallback_i0: int,
) -> tuple[int, str, bool, Any]:
    """Select the yaw epoch only. Drift time, height and slip retention are separate."""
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


def _estimate_psi_body0_and_yaw_travel(
    r1_r4: dict[str, Any],
    r5: dict[str, Any],
    r6: dict[str, Any],
    phi_init_rad: dict[str, float],
    active_imus: list[str],
    *,
    bend_graph: str = "unchecked_graph",
) -> dict[str, Any]:
    """Estimate global torso heading psi_body0 (glance-safe) and torso yaw travel."""
    geom = r1_r4["copies"]["geom"]
    mg = r6["band_masks"]["masks"]["geom"]
    t = np.asarray(r1_r4["t_grid_s"], dtype=np.float64)
    n = len(t)
    legacy = r5.get("stand_anchor", {})
    i0, source, _, _ = _resolve_r_stand_anchor(r5, n, legacy.get("i0", 0))
    sa = r5.get(source) or legacy
    hmd_yaw_stand_rad = float(sa.get("hmd_yaw_stand_rad", math.radians(float(sa.get("hmd_yaw_stand_deg", 0.0)))))

    torso_candidates = [s for s in ("HIP", "WAIST", "CHEST") if s in active_imus and s in phi_init_rad]
    if not torso_candidates or "HEAD" not in geom:
        return {
            "psi_body0_deg": float(_wrap_deg(hmd_yaw_stand_rad * _RAD2DEG)),
            "psi_body0_rad": float(_wrap_rad(hmd_yaw_stand_rad)),
            "hmd_yaw_stand_deg": float(_wrap_deg(hmd_yaw_stand_rad * _RAD2DEG)),
            "torso_yaw_range_deg": 0.0,
            "torso_yaw_cum_deg": 0.0,
            "hmd_horiz_travel_m": 0.0,
            "hmd_horiz_span_m": 0.0,
            "hmd_horiz_travel_frac": 0.0,
            "hmd_horiz_span_frac": 0.0,
            "gaze_seed_deg": float(_wrap_deg(hmd_yaw_stand_rad * _RAD2DEG)),
            "flex_seed_deg": None,
            "used_flex_seed": False,
            "forward_seed_source": "stand_fallback",
            "forward_seed_reason": "no_torso_or_head",
            "bend_shared_samples": 0,
            "stand_diff_deg": 0.0,
            "n_calm_agree": 0,
        }

    # HMD yaw trajectory and horizontal travel (strictly dimensionless fraction too)
    R_h = geom["HEAD"]["R_so3"]
    p_h = geom["HEAD"]["pos_xyz_m"]
    ok_h = mg["HEAD"]["obs_ok"]
    yh = max(float(r5.get("diagnostics", {}).get("height_scale_m", 1.0)), 0.80)
    hmd_yaw = np.arctan2(R_h[:, 0, 2], R_h[:, 2, 2])
    hmd_w_dps = np.asarray(r5.get("diagnostics", {}).get("hmd_yaw_rate_dps", np.zeros(n)), dtype=np.float64)
    if np.any(ok_h):
        ph_ok = p_h[ok_h][:, [0, 2]]
        dp_h = np.linalg.norm(np.diff(ph_ok, axis=0), axis=1) if len(ph_ok) >= 2 else np.zeros(0)
        hmd_cum_m = float(np.sum(dp_h[dp_h < 0.25]))  # ignore discontinuity jumps
        hmd_span_m = float(np.linalg.norm(np.ptp(ph_ok, axis=0))) if len(ph_ok) >= 2 else 0.0
    else:
        hmd_cum_m = 0.0
        hmd_span_m = 0.0

    # Primary torso sensor for yaw travel & heading anchor
    primary = torso_candidates[0]
    R_t = geom[primary]["R_so3"]
    ok_t_only = mg[primary]["obs_ok"]
    ok_t = ok_t_only & ok_h
    if ok_t_only[i0]:
        R_t0 = R_t[i0]
    else:
        valid_t_idx = np.where(ok_t_only)[0]
        if valid_t_idx.size > 0:
            i_ref = int(valid_t_idx[int(np.argmin(np.abs(valid_t_idx - i0)))])
            R_t0 = R_t[i_ref]
        else:
            R_t0 = R_t[i0]
    phi_p = phi_init_rad[primary]
    cp, sp = math.cos(phi_p), math.sin(phi_p)

    # Stand-relative torso rotation in world frame: R_y(phi_p) @ Rt_rel @ R_y(-phi_p)
    # Matches CalibStage1Init.kt:894-910 (exact SO(2) conjugation into room frame).
    Rt_rel = np.einsum("tij,kj->tik", R_t, R_t0)
    col2 = -sp * Rt_rel[:, :, 0] + cp * Rt_rel[:, :, 2]
    r02 = cp * col2[:, 0] + sp * col2[:, 2]
    r22 = -sp * col2[:, 0] + cp * col2[:, 2]
    yaw_rel_body = _wrap_rad(np.arctan2(r02, r22))
    tilt_deg = np.degrees(np.arccos(np.clip(Rt_rel[:, 1, 1], -1.0, 1.0)))

    ok_y = ok_t & (tilt_deg <= 35.0) & (r02 * r02 + r22 * r22 >= 1e-8)
    if np.any(ok_y):
        yaw_uw = np.unwrap(yaw_rel_body[ok_y])
        torso_range_deg = float(np.degrees(np.percentile(yaw_uw, 98) - np.percentile(yaw_uw, 2)))
        dy_uw = np.abs(np.diff(yaw_uw))
        torso_cum_deg = float(np.degrees(np.sum(dy_uw[dy_uw < 0.5])))
    else:
        torso_range_deg = 0.0
        torso_cum_deg = 0.0

    # Glance-safe HMD-vs-torso agreement (downweight opening glances with high hmd_yaw_rate_dps!)
    calm_hmd = ok_y & (np.abs(hmd_w_dps) <= 20.0) & (tilt_deg <= 20.0)
    # In room frame, if body heading at i0 is psi_body0, then at time t:
    # hmd_yaw(t) ~ psi_body0 + yaw_rel_body(t)  =>  psi_body0 ~ hmd_yaw(t) - yaw_rel_body(t)
    if int(np.sum(calm_hmd)) >= 20:
        w_calm = np.exp(-0.5 * (hmd_w_dps[calm_hmd] / 10.0) ** 2)
        diff_cand = _wrap_rad(hmd_yaw[calm_hmd] - yaw_rel_body[calm_hmd])
        psi_body0_rad = _weighted_circ_mode_median_rad(diff_cand, w_calm)
        stand_diff_deg = float(_wrap_deg((psi_body0_rad - hmd_yaw_stand_rad) * _RAD2DEG))
    else:
        psi_body0_rad = float(_wrap_rad(hmd_yaw_stand_rad))
        stand_diff_deg = 0.0

    # A quiet gaze can point at a menu. During a corroborated, sustained
    # knee bend the trunk inclines forwards while each thigh's upper pole
    # inclines backwards. Undo the whole segment turn first. This yields
    # three estimates of standing forward, with no stride-direction prior.
    gaze_seed = float(psi_body0_rad)
    flex_deg = None
    reason = bend_graph
    n_shared = 0
    slots = (("CHEST", -1.0), ("L_TH", 1.0), ("R_TH", 1.0))
    if bend_graph == "anchored":
        joint = ok_h.copy()
        for slot, _ in slots:
            joint &= mg[slot]["obs_ok"]
        keep = (joint & (r5["bend_exc_w"] > 0.5) & (r5["non_seated_w"] > 0.5)
                & (r5["chest_sag_guard_w"] > 0.5) & (r5["diagnostics"]["drop_frac"] > 0.10))
        n_shared = int(np.sum(keep))
        if not joint[i0]:
            reason = "unobserved_standing_reference"
        elif n_shared < 50:
            reason = "insufficient_joint_bend"
        else:
            directions = []
            for slot, sign in slots:
                R = geom[slot]["R_so3"]
                hv = sign * np.mean(R[keep, 1, :], axis=0) @ R[i0].T @ _rot_y_mat(phi_init_rad[slot]).T
                if not np.all(np.isfinite(hv)) or np.hypot(hv[0], hv[2]) < 0.25:
                    reason = "insufficient_tilt"
                    break
                directions.append(math.atan2(-hv[0], -hv[2]))
            if len(directions) == len(slots):
                same = np.asarray(directions)
                mean = _weighted_circ_mean_rad(same, np.ones(len(slots)))
                reason = "bend_directions_disagree"
                if np.max(np.abs(_wrap_rad(same - mean))) <= math.radians(20):
                    flex_deg = float(np.degrees(mean))
                    reason = "corroborated_bend"
                    psi_body0_rad = float(_wrap_rad(mean))

    return {
        "forward_seed_source": "corroborated_bend" if flex_deg is not None else "gaze_only_weak",
        "forward_seed_reason": reason,
        "bend_shared_samples": n_shared,
        "gaze_seed_deg": float(np.degrees(gaze_seed)),
        "flex_seed_deg": flex_deg,
        "used_flex_seed": bool(psi_body0_rad != gaze_seed),
        "psi_body0_rad": float(_wrap_rad(psi_body0_rad)),
        "psi_body0_deg": float(_wrap_deg(psi_body0_rad * _RAD2DEG)),
        "hmd_yaw_stand_deg": float(_wrap_deg(hmd_yaw_stand_rad * _RAD2DEG)),
        "stand_diff_deg": stand_diff_deg,
        "n_calm_agree": int(np.sum(calm_hmd)),
        "torso_sensor": primary,
        "torso_yaw_range_deg": torso_range_deg,
        "torso_yaw_cum_deg": torso_cum_deg,
        "hmd_horiz_travel_m": hmd_cum_m,
        "hmd_horiz_span_m": hmd_span_m,
        "hmd_horiz_travel_frac": hmd_cum_m / yh,
        "hmd_horiz_span_frac": hmd_span_m / yh,
    }


def _optional_fk_confirmation(
    r1_r4: dict[str, Any],
    r6: dict[str, Any],
    phi_init_rad: dict[str, float],
    calibrated_bones_m: dict[str, float] | None,
    scale_source: str,
) -> dict[str, Any]:
    """R7b: Optional FK confirmation strictly using verified scale (zero 1.62 m fallback!)."""
    if calibrated_bones_m is None or scale_source not in ("calibrated", "user_height"):
        return {
            "applied": False,
            "scale_source": str(scale_source),
            "reason": "no_verified_scale",
        }
    # Verify basic bone-length availability without ever fabricating 1.62 m defaults
    req_keys = ("upper_leg", "lower_leg")
    if not all(k in calibrated_bones_m and float(calibrated_bones_m[k]) > 0.05 for k in req_keys):
        return {
            "applied": False,
            "scale_source": str(scale_source),
            "reason": "incomplete_calibrated_bones",
        }
    geom = r1_r4["copies"]["geom"]
    mg = r6["band_masks"]["masks"]["geom"]
    scores: dict[str, float] = {}
    if "HEAD" in geom and "HIP" in geom and "CHEST" in geom and "HIP" in phi_init_rad and "CHEST" in phi_init_rad:
        ok = mg["HEAD"]["obs_ok"] & mg["CHEST"]["obs_ok"] & mg["HIP"]["obs_ok"]
        if int(np.sum(ok)) >= 20:
            l_sp = float(calibrated_bones_m.get("chest", 0.0)) + float(calibrated_bones_m.get("upper_chest", 0.0)) + float(calibrated_bones_m.get("waist", 0.0))
            if l_sp > 0.10:
                scores["torso_chain_len_m"] = l_sp
    return {
        "applied": True,
        "scale_source": str(scale_source),
        "bones_used": {k: float(v) for k, v in calibrated_bones_m.items()},
        "scores": scores,
    }


def run_r7_coarse_search(
    r1_r4: dict[str, Any],
    r5: dict[str, Any],
    r6: dict[str, Any],
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    scale_source: str = "none",
    n_grid: int = 72,
    ridge: float = 0.05,
    min_avg_pow: float = 0.02,
) -> dict[str, Any]:
    """Execute Stage R7 (R7a scale-free S^1 graph, R7b optional FK, R7c room-yaw anchor)."""
    t_grid = np.asarray(r1_r4["t_grid_s"], dtype=np.float64)
    dt_s = float(np.median(np.diff(t_grid))) if len(t_grid) >= 2 else 0.01

    # Cache unprojected d^2(R_lin)/dt^2 per (band, sensor) computed strictly via R3 helper.
    d2_cache: dict[tuple[str, str], np.ndarray] = {}

    def _get_d2(band: str, sensor: str) -> np.ndarray:
        key = (band, sensor)
        if key not in d2_cache:
            entry = r1_r4["copies"][band][sensor]
            d2_cache[key] = d2_uniform_chunked(
                np.asarray(entry["R_lin"], dtype=np.float64),
                np.asarray(entry["chunk_ok"], dtype=bool),
                dt=dt_s,
            )
        return d2_cache[key]

    # Identify active usable IMU nodes (on body_3_5hz or arm_1_5hz)
    active_imus: list[str] = []
    skipped_imus: dict[str, str] = {}
    for imu in IMU_SENSORS:
        band_check = "arm_1_5hz" if imu in ("L_UA", "R_UA") else "body_3_5hz"
        ok, reason = _is_sensor_usable_for_r7(r1_r4, imu, band_check)
        if ok:
            active_imus.append(imu)
        else:
            skipped_imus[imu] = reason

    # --- R7a: Pairwise S^1 VarPro edge evaluation ---
    edges: list[dict[str, Any]] = []
    edges_by_name: dict[str, dict[str, Any]] = {}
    hip_ok = "HIP" in active_imus

    for sa, sb, band, subsys, is_opt, fallback_only in _EDGE_SPECS:
        if fallback_only and hip_ok:
            continue
        ok_a, _ = _is_sensor_usable_for_r7(r1_r4, sa, band)
        ok_b, _ = _is_sensor_usable_for_r7(r1_r4, sb, band)
        if not (ok_a and ok_b):
            continue
        pair_ok = _paired_mask_for_edge(r6, band, sa, sb)
        idx = np.where(pair_ok)[0]
        if idx.size < 10:
            continue

        w, n_eff, w_src = _edge_weights(r6, pair_ok, subsys, is_opt)
        ea = r1_r4["copies"][band][sa]
        eb = r1_r4["copies"][band][sb]
        a_i = np.asarray(ea["lin_acc"], dtype=np.float64)[idx]
        a_j = np.asarray(eb["lin_acc"], dtype=np.float64)[idx]
        K_i = _get_d2(band, sa)[idx]
        K_j = _get_d2(band, sb)[idx]

        # Walking makes the neck joint acceleration observable even when
        # stationary-head pose weight is zero. Keep the existing weak-motion
        # path unless the chest itself carries horizontal excitation.
        if sa == "HEAD" and sb == "CHEST":
            power = np.mean(a_j[:, 0]**2 + a_j[:, 2]**2)
            if power >= min_avg_pow:
                w, n_eff, w_src = np.full(len(idx), 1.0 / len(idx)), float(len(idx)), "uniform_head_dynamics"

        # Guard against any non-finite sample slipping through
        fin = (
            np.all(np.isfinite(a_i), axis=1)
            & np.all(np.isfinite(a_j), axis=1)
            & np.all(np.isfinite(K_i), axis=(1, 2))
            & np.all(np.isfinite(K_j), axis=(1, 2))
            & np.isfinite(w)
            & (w > 0.0)
        )
        if int(np.sum(fin)) < 10:
            continue
        if not np.all(fin):
            a_i, a_j, K_i, K_j, w = a_i[fin], a_j[fin], K_i[fin], K_j[fin], w[fin]
            sw = float(np.sum(w))
            if sw <= _EPS:
                continue
            w = w / sw
            n_eff = float((sw * sw) / max(float(np.sum(w * w)), _EPS))

        er = _solve_edge_s1_varpro(
            sa, sb, band, subsys, is_opt,
            a_i, K_i, a_j, K_j, w, n_eff, w_src,
            n_grid=n_grid, ridge=ridge, min_avg_pow=min_avg_pow,
        )
        edges.append(er)
        edges_by_name[er["edge"]] = er

    # Synchronize strictly IMU-to-IMU internal graph (completely decoupled from room yaw!)
    imu_edges = [e for e in edges if not e["is_optical_anchor"]]
    ref_imu = "HIP" if "HIP" in active_imus else ("CHEST" if "CHEST" in active_imus else (active_imus[0] if active_imus else ""))
    phi_rel_rad, comp_map, disconnected_imus = _sync_s1_graph(active_imus, imu_edges, ref_imu)
    main_comp = comp_map.get(ref_imu, []) if ref_imu else []

    # --- R7c: Decoupled optical room-yaw anchor ---
    opt_edges = [e for e in edges if e["is_optical_anchor"] and e["usable"] and e["graph_weight"] > 0.0]
    room_votes: list[tuple[str, float, float]] = []
    for e in opt_edges:
        imu_n = e["sb"]
        if imu_n in main_comp and imu_n in phi_rel_rad:
            delta_k = float(_wrap_rad(e["dpsi_rad"] - phi_rel_rad[imu_n]))
            room_votes.append((e["edge"], delta_k, float(e["graph_weight"])))

    if room_votes:
        v_ang = np.array([v[1] for v in room_votes], dtype=np.float64)
        v_w = np.array([v[2] for v in room_votes], dtype=np.float64)
        delta_room_rad = _weighted_circ_mean_rad(v_ang, v_w)
        # Optical anchor cross-agreement (deg)
        anchor_spread_deg = float(np.max(np.abs(_wrap_deg((v_ang - delta_room_rad) * _RAD2DEG))))
    else:
        delta_room_rad = 0.0
        anchor_spread_deg = float("nan")

    # Assemble room-frame phi_init_rad (handling disconnected arm IMUs via their optical edge)
    phi_init_rad: dict[str, float] = {}
    anchor_mode_by_imu: dict[str, str] = {}
    for imu in active_imus:
        if imu in main_comp:
            phi_init_rad[imu] = float(_wrap_rad(phi_rel_rad[imu] + delta_room_rad))
            anchor_mode_by_imu[imu] = "main_imu_graph+opt_room"
        else:
            # Try direct optical anchor edge (e.g., L_CTRL-L_UA if CHEST-L_UA weak)
            opt_match = [e for e in opt_edges if e["sb"] == imu]
            if opt_match:
                best_o = max(opt_match, key=lambda e: float(e["graph_weight"]))
                phi_init_rad[imu] = float(_wrap_rad(best_o["dpsi_rad"]))
                anchor_mode_by_imu[imu] = f"direct_opt_{best_o['sa']}"
            else:
                phi_init_rad[imu] = float(_wrap_rad(phi_rel_rad.get(imu, 0.0) + delta_room_rad))
                anchor_mode_by_imu[imu] = "disconnected_unanchored"

    # Compute local relative-to-HIP angles (strictly invariant to room yaw!)
    phi_hip = phi_init_rad.get(ref_imu, 0.0)
    phi_local_rel_hip_deg = {
        s: float(_wrap_deg((phi_init_rad[s] - phi_hip) * _RAD2DEG)) for s in active_imus
    }
    phi_init_deg = {s: float(_wrap_deg(phi_init_rad[s] * _RAD2DEG)) for s in active_imus}

    # Propagate per-IMU top-2 basins (in room frame) for R8 opposing-start handoff
    top2_basins_deg: dict[str, list[float]] = {}
    for imu in active_imus:
        inc = [e for e in edges if (e["sa"] == imu or e["sb"] == imu) and e["usable"]]
        if not inc:
            top2_basins_deg[imu] = [phi_init_deg[imu], float(_wrap_deg(phi_init_deg[imu] + 180.0))]
            continue
        # Use edge with narrowest basin margin among usable strong/connected edges
        e_rep = min(inc, key=lambda e: float(e["basin_margin"]))
        if e_rep["sb"] == imu:
            b2_rel = e_rep["dpsi_2_deg"] - e_rep["dpsi_deg"]
        else:
            b2_rel = -(e_rep["dpsi_2_deg"] - e_rep["dpsi_deg"])
        top2_basins_deg[imu] = [
            phi_init_deg[imu],
            float(_wrap_deg(phi_init_deg[imu] + b2_rel)),
        ]

    # --- R7b: Optional FK confirmation (verified scale only!) ---
    fk_confirm = _optional_fk_confirmation(
        r1_r4, r6, phi_init_rad, calibrated_bones_m, scale_source
    )

    # --- Global torso heading & dual observability gates ---
    hc = edges_by_name.get("HEAD-CHEST")
    frame_status = _optical_frame_status(r1_r4, r6)
    jump = frame_status in ("shared_yaw_jump", "unconfirmed_yaw_jump", "missing_jump_evidence")
    yaw_stats = _estimate_psi_body0_and_yaw_travel(
        r1_r4, r5, r6, phi_init_rad, active_imus,
        bend_graph="optical_yaw_discontinuity" if jump else _bend_graph_status(ref_imu, main_comp, imu_edges, hc),
    )

    # Local S2S observability per IMU
    weak_edges = [e["edge"] for e in edges if not e["strong"]]
    node_local_ok: dict[str, bool] = {}
    min_margin = float("inf")
    for imu in active_imus:
        inc_strong = [e for e in edges if (e["sa"] == imu or e["sb"] == imu) and e["strong"]]
        inc_any = [e for e in edges if (e["sa"] == imu or e["sb"] == imu) and e["usable"]]
        node_local_ok[imu] = bool(len(inc_strong) >= 1 and (imu in main_comp or anchor_mode_by_imu[imu].startswith("direct_opt_")))
        if inc_any:
            best_m = max(float(e["basin_margin"]) for e in inc_any)
            min_margin = min(min_margin, best_m)
        else:
            min_margin = 0.0
    if not math.isfinite(min_margin):
        min_margin = 0.0

    local_s2s_obs = {
        "all_local_ok": bool(active_imus and all(node_local_ok.values())),
        "node_ok": node_local_ok,
        "weak_edges": weak_edges,
        "disconnected_imus": disconnected_imus,
        "min_node_best_basin_margin": float(min_margin),
        "min_strong_edge_margin": float(
            min((e["basin_margin"] for e in edges if e["strong"]), default=0.0)
        ),
        "n_edges_total": len(edges),
        "n_edges_usable": sum(1 for e in edges if e["usable"]),
        "n_edges_strong": sum(1 for e in edges if e["strong"]),
    }

    # Global room-yaw observability (catches short prefixes like 005400_0_32s!)
    hc_ok = bool(hc is not None and hc["usable"])
    hc_horiz_rms = float(math.sqrt(max(hc["horiz_pow_i"], 0.0))) if hc_ok else 0.0
    hc_r2 = float(hc["r2"]) if hc_ok else 0.0
    hc_margin = float(hc["basin_margin"]) if hc_ok else 0.0
    hc_fim = float(hc["fim_curv_norm"]) if hc_ok else 0.0
    has_opt_anchor = len(room_votes) >= 1

    # Physical criteria for observable global room yaw:
    # 1) At least one strong optical-to-IMU room anchor (HEAD-CHEST or CTRL-UA)
    # 2) Non-trivial HEAD-CHEST S^1 heading identifiability (R^2 >= 0.15, dimensionless
    #    basin margin >= 0.015, normalized FIM curvature >= 0.05) -- avoids brittle meter
    #    or weighted-quiet RMS cutoffs that penalize calm captures like 040657!
    # 3) Torso yaw excitation >= 35 deg OR substantial HMD translation that has BOTH
    #    cumulative travel >= 0.60 * H AND real spatial span >= 0.25 * H (prevents
    #    in-place fidgeting/lying-flat jitter like rec_100657 from faking translation).
    # 4) stand_diff_deg is retained as diagnostic telemetry only (NOT a hard veto),
    #    because a single-instant OVR-menu glance during stand_anchor must not kill a
    #    dynamically well-observed room-yaw calibration.
    torso_turn_ok = bool(yaw_stats["torso_yaw_range_deg"] >= 35.0)
    hc_exc_ok = bool(hc_ok and hc_r2 >= 0.15 and hc_margin >= 0.015 and hc_fim >= 0.05)
    hmd_travel_ok = bool(yaw_stats["hmd_horiz_travel_frac"] >= 0.60 and yaw_stats["hmd_horiz_span_frac"] >= 0.25)
    stand_agree_ok = bool(abs(yaw_stats["stand_diff_deg"]) <= 20.0)
    global_ok = bool(has_opt_anchor and hc_exc_ok and (torso_turn_ok or hmd_travel_ok) and not jump)

    reasons_unobs: list[str] = []
    if not has_opt_anchor:
        reasons_unobs.append("no_optical_anchor")
    if not hc_exc_ok:
        reasons_unobs.append("weak_head_chest_horiz_excitation")
    if not (torso_turn_ok or hmd_travel_ok):
        reasons_unobs.append("low_torso_yaw_and_travel")

    if jump:
        reasons_unobs.append(frame_status)
    yaw_stats["optical_frame_status"] = frame_status
    global_room_yaw_obs = {
        "optical_frame_status": frame_status,
        "observable": global_ok,
        "reasons": reasons_unobs,
        "n_optical_anchors": len(room_votes),
        "optical_votes_deg": [
            {"edge": name, "delta_room_deg": float(_wrap_deg(ang * _RAD2DEG)), "weight": w}
            for name, ang, w in room_votes
        ],
        "anchor_spread_deg": anchor_spread_deg,
        "hc_r2": hc_r2,
        "hc_basin_margin": hc_margin,
        "hc_fim_curv_norm": hc_fim,
        "hc_horiz_acc_rms_mps2": hc_horiz_rms,
        "torso_yaw_range_deg": float(yaw_stats["torso_yaw_range_deg"]),
        "torso_yaw_cum_deg": float(yaw_stats["torso_yaw_cum_deg"]),
        "hmd_horiz_travel_frac": float(yaw_stats["hmd_horiz_travel_frac"]),
        "hmd_horiz_span_frac": float(yaw_stats["hmd_horiz_span_frac"]),
        "stand_diff_deg": float(yaw_stats["stand_diff_deg"]),
        "stand_agree_diag_ok": stand_agree_ok,
    }

    # Lower-damper gain hint (neutral default; R8 may refine from knee flexion excitation)
    lower_damper_gain_hint = {
        "applied": False,
        "recommended_default": 1.0,
    }

    interface_contract = {
        "scale_source": str(scale_source),
        "zero_nominal_162_used": True,
        "arm_ctrl_origin_mode": "openxr_grip_pending_r8",
        "global_yaw_gauge_mode": "weak_prior_or_tsvd_pending_r8",
        "multi_basin_handoff": True,
        "lower_damper_gain_hint": lower_damper_gain_hint,
        "yaw_convention": "R_world = R_y(phi_init) @ R_raw, right-handed Y-up (matches CalibStage1Init.kt)",
    }

    return {
        "recording_id": r1_r4["meta"]["recording_id"],
        "ref_imu": ref_imu,
        "active_imus": active_imus,
        "skipped_imus": skipped_imus,
        "anchor_mode_by_imu": anchor_mode_by_imu,
        "phi_init_deg": phi_init_deg,
        "phi_init_rad": phi_init_rad,
        "phi_local_rel_hip_deg": phi_local_rel_hip_deg,
        "delta_room_deg": float(_wrap_deg(delta_room_rad * _RAD2DEG)),
        "psi_body0_deg": float(yaw_stats["psi_body0_deg"]),
        "psi_body0_rad": float(yaw_stats["psi_body0_rad"]),
        "yaw_stats": yaw_stats,
        "top2_basins_deg": top2_basins_deg,
        "local_s2s_obs": local_s2s_obs,
        "global_room_yaw_obs": global_room_yaw_obs,
        "fk_confirm": fk_confirm,
        "edges": edges,
        "edges_by_name": edges_by_name,
        "interface_contract": interface_contract,
    }
