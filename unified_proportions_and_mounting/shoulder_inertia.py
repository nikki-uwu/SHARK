"""Fail-closed full-3D Block-25 BCLS inertial arm, shoulder-width, and upper-arm cues for FTS.

Honors SHARK's Two-Band Law:
1. Per-arm UA <-> CTRL elbow grip & yaw on arm_1_5hz (wrist compliance lives here; runs
   independently per available arm so single-arm dropout never disables the healthy arm;
   PRIOR_YAW comes strictly from UA <-> CTRL alone and never mixes CHEST <-> UA yaw).
    2. Optional bilateral CHEST <-> UA shoulder width on body_3_5hz (NO wrist between chest and
       upper arm; ALL 3 axes X, Y, Z active on every frame; strict elev < 40 deg mask) using
       continuous physical weighting that smoothly tapers:
         - roll-dominant standing torso bends (where the shoulder girdle lags the sternum IMU),
           suppressing BOTH mid-roll angular velocity wz AND sinusoidal roll-reversal peaks
           where wz = 0 while angular acceleration alpha_z is maximal:
           w_nrd_om = (wx^2 + wy^2 + eps_w^2) / (wx^2 + wy^2 + wz^2 + eps_w^2)   [deg/s]
           w_nrd_al = (ax^2 + ay^2 + eps_a^2) / (ax^2 + ay^2 + az^2 + eps_a^2)   [deg/s^2]
           w_nrd    = min(w_nrd_om, w_nrd_al),  eps_a = (2 * pi * f_mid) * eps_w
         - fast-yaw symmetric radial compliance / flare (proportional to wy^2 along chest_x),
           solved linearly inside the joint 13x13 full-3D BCLS system with zero cutoff:
             Y_L(a_L + K_L u_L) = a_ch + K_ch v_L + c_cf * (+wy^2 * chest_x)
             Y_R(a_R + K_R u_R) = a_ch + K_ch v_R + c_cf * (-wy^2 * chest_x)
       Zero dropped axes, zero binary regime thresholds, zero OLS fallback.
3. Optional pure IMU-IMU upper-arm length l_ua = ||u_ua_sh - u_ua_el|| (zero optical data,
   zero shoulder-width coupling, zero S-curve coupling) computed per arm when both
   CHEST <-> UA and UA <-> CTRL pass strict BCLS SNR gates on body_3_5hz (falling back to
   arm_1_5hz UA <-> CTRL lever only if body_3_5hz UA <-> CTRL fails SNR).

All estimators enforce a strict fail-closed quiet-window BCLS SNR gate on BOTH
G_uu and G_vv (ev_g[0] > 2.5 * max(ev_n[-1], 1e-12) AND eigmin(G_sub) > 0.25 * ev_g[0],
with ZERO 1.0x..2.5x dead zone and ZERO OLS fallback).

Pure ASCII. All distances in meters, all angles in radians.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize_scalar

from r3_filter_bank import _BAND_SOS, _BAND_SPECS, _apply_sos_chunked, d2_uniform_chunked

_G_NORM_MIN_M = 0.18
_G_NORM_MAX_M = 0.50
_WIDTH_MIN_M = 0.20
_WIDTH_MAX_M = 0.52
_L_UA_MIN_M = 0.18
_L_UA_MAX_M = 0.42
_BCLS_SNR_MIN = 2.5
_BCLS_EIG_FLOOR_FRAC = 0.25
_BCLS_G6_FLOOR_FRAC = 0.10
_DEFAULT_LOW_ELEV_DEG = 40.0
_ROLL_EPS_DPS2 = 1.0
_ROLL_MID_HZ = 1.5
_ROLL_ALPHA_EPS_DPS2 = ((2.0 * math.pi * _ROLL_MID_HZ) ** 2) * _ROLL_EPS_DPS2
_CF_GBB_MIN = 1e-3
_SCURVE_NAMES = ("c_up_abd", "c_in_abd", "c_bk_abd", "c_up_flx")
_SCURVE_OBS_MIN_N60 = 25
_SCURVE_OBS_MIN_E_ACC = 0.08


def _wrap_rad_scalar(a: float) -> float:
    return float(((a + math.pi) % (2.0 * math.pi)) - math.pi)


def _compute_world_omega_from_so3_local(
    R_so3: np.ndarray,
    chunk_ok: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Compute world-frame angular velocity (rad/s) from SO(3) central differences."""
    n = len(R_so3)
    out = np.zeros((n, 3), dtype=np.float64)
    if n < 3 or dt <= 1e-6:
        return out
    ok = np.asarray(chunk_ok, dtype=bool) & np.all(np.isfinite(R_so3), axis=(1, 2))
    mid = ok[:-2] & ok[1:-1] & ok[2:]
    if not np.any(mid):
        return out
    R_p = R_so3[2:][mid]
    R_m = R_so3[:-2][mid]
    R_rel = np.einsum("tij,tkj->tik", R_p, R_m)
    scale = 0.5 / (2.0 * dt)
    wx = (R_rel[:, 2, 1] - R_rel[:, 1, 2]) * scale
    wy = (R_rel[:, 0, 2] - R_rel[:, 2, 0]) * scale
    wz = (R_rel[:, 1, 0] - R_rel[:, 0, 1]) * scale
    idx = np.flatnonzero(mid) + 1
    out[idx, 0] = wx
    out[idx, 1] = wy
    out[idx, 2] = wz
    return out


def _compute_world_alpha_from_omega_local(
    w_world: np.ndarray,
    chunk_ok: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Compute world-frame angular acceleration (rad/s^2) via central differences."""
    n = len(w_world)
    out = np.zeros((n, 3), dtype=np.float64)
    if n < 3 or dt <= 1e-6:
        return out
    ok = np.asarray(chunk_ok, dtype=bool) & np.all(np.isfinite(w_world), axis=1)
    mid = ok[:-2] & ok[1:-1] & ok[2:]
    if not np.any(mid):
        return out
    idx = np.flatnonzero(mid) + 1
    out[idx] = (w_world[idx + 1] - w_world[idx - 1]) / (2.0 * dt)
    return out


def _estimate_quiet_sigma_k(
    K: np.ndarray,
    a: np.ndarray,
    valid: np.ndarray,
    R_geom: np.ndarray | None = None,
    dt: float = 0.01,
) -> np.ndarray | None:
    """Estimate per-sample 3x3 quiet-window angular-curvature noise covariance Sigma_K.

    Ranks quiet stretches via 0.50 s windowed translational RMS + exact SO(3) rotation
    spread sqrt(max(0, 3 - ||R_bar||_F^2) / 2) from R_geom (strictly independent of
    ||K||_F and direct sigma_K noise, while rejecting standing twists and zero-accel
    swing inflection points).
    """
    ok = (
        np.asarray(valid, dtype=bool)
        & np.all(np.isfinite(a), axis=1)
        & np.all(np.isfinite(K), axis=(1, 2))
    )
    idx = np.flatnonzero(ok)
    if idx.size < 80:
        return None
    n = len(a)
    dt_eff = float(dt) if (math.isfinite(float(dt)) and float(dt) > 1e-4) else 0.01
    w_n = max(5, int(round(0.50 / dt_eff)))
    a_clean = np.where(ok[:, None], np.where(np.isfinite(a), a, 0.0), 0.0)
    a2 = np.sum(a_clean * a_clean, axis=1)
    cnt = uniform_filter1d(ok.astype(np.float64), size=w_n, mode="nearest")
    rms_a = np.sqrt(
        np.maximum(0.0, uniform_filter1d(a2, size=w_n, mode="nearest") / np.maximum(cnt, 1e-6))
    )
    if R_geom is not None and len(R_geom) == n:
        r_ok = ok & np.all(np.isfinite(R_geom), axis=(1, 2))
        R_clean = np.where(
            r_ok[:, None, None],
            np.where(np.isfinite(R_geom), R_geom, 0.0),
            0.0,
        ).reshape(n, 9)
        cnt_r = uniform_filter1d(r_ok.astype(np.float64), size=w_n, mode="nearest")
        R_bar = uniform_filter1d(R_clean, size=w_n, axis=0, mode="nearest") / np.maximum(cnt_r[:, None], 1e-6)
        rot_rad = np.sqrt(np.maximum(0.0, 3.0 - np.sum(R_bar * R_bar, axis=1)) * 0.5)
        score_all = rms_a + 2.0 * rot_rad
        win_full = (cnt >= 0.5) & (cnt_r >= 0.5)
    else:
        score_all = rms_a
        win_full = cnt >= 0.5
    cand_full = idx[win_full[idx]]
    cand = cand_full if cand_full.size >= max(50, int(0.10 * idx.size)) else idx
    score = score_all[cand]
    q_idx = cand[score <= np.percentile(score, 15.0)]
    if q_idx.size < 30:
        return None
    Kq = K[q_idx]
    S = np.einsum("tij,tik->jk", Kq, Kq) / float(q_idx.size)
    S = 0.5 * (S + S.T)
    if not np.all(np.isfinite(S)):
        return None
    return S


def _solve_shared_uv_blockyaw_bcls(
    K_a: np.ndarray,
    a_a: np.ndarray,
    K_b: np.ndarray,
    a_b: np.ndarray,
    t: np.ndarray,
    dt: float,
    Sig_a: np.ndarray | None,
    Sig_b: np.ndarray | None,
    *,
    block_s: float = 25.0,
    corr_s: float = 0.30,
    weights: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Solve Y(yaw_b) @ (a_a + K_a u) = a_b + K_b v in full 3D with shared (u, v) and fail-closed BCLS.

    When `weights` is provided, rows are weighted by sqrt(weights[t]) across all 3 axes (X, Y, Z)
    and the noise Gram scales with n_eff = sum(weights).
    - Global 4-deg + bounded scalar profile initializes yaw_0 and (u, v).
    - When duration > 1.4 * block_s, partitions frames into ~block_s blocks and alternates
      per-block closed-form yaw_b with ONE global BCLS solve for shared (u, v).
    - Strict fail-closed BCLS SNR gate on BOTH G_uu and G_vv:
        ev_g[0] > 2.5 * max(ev_n[-1], 1e-12) AND eigmin(G_sub) > 0.25 * ev_g[0]
      Zero OLS fallback on failure.
    """
    if Sig_a is None or Sig_b is None:
        return None
    n = len(a_a)
    if n < 30 or (n * dt) < 7.0 * corr_s:
        return None
    if weights is None:
        w = np.ones(n, dtype=np.float64)
        sw = w
        n_eff = float(n)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,) or not np.all(np.isfinite(w)):
            return None
        w = np.maximum(w, 0.0)
        n_eff = float(np.sum(w))
        if n_eff < 30.0 or (n_eff * dt) < 3.0 * corr_s:
            return None
        sw = np.sqrt(w)

    K_aw = K_a * sw[:, None, None]
    a_aw = a_a * sw[:, None]
    K_bw = K_b * sw[:, None, None]
    a_bw = a_b * sw[:, None]

    # Step 1: Global single-yaw OLS profile to initialize yaw0 and (u, v)
    pa = np.concatenate((K_aw, a_aw[:, :, None]), axis=2)
    pb = np.concatenate((K_bw, a_bw[:, :, None]), axis=2)
    fa = pa.reshape(-1, 4)
    fb = pb.reshape(-1, 4)
    aa = fa.T @ fa
    bb = fb.T @ fb
    co = pa[:, 0].T @ pb[:, 0] + pa[:, 2].T @ pb[:, 2]
    si = pa[:, 2].T @ pb[:, 0] - pa[:, 0].T @ pb[:, 2]
    ve = pa[:, 1].T @ pb[:, 1]

    def _profile(yaw: Any):
        ang = np.atleast_1d(yaw)[:, None, None]
        cr = ve + np.cos(ang) * co + np.sin(ang) * si
        g = np.empty((len(ang), 6, 6), dtype=np.float64)
        g[:, :3, :3] = aa[:3, :3]
        g[:, 3:, 3:] = bb[:3, :3]
        g[:, :3, 3:] = -cr[:, :3, :3]
        g[:, 3:, :3] = g[:, :3, 3:].transpose(0, 2, 1)
        rhs = np.column_stack((cr[:, :3, 3] - aa[:3, 3], cr[:, 3, :3] - bb[:3, 3]))
        x = np.linalg.solve(g, rhs[..., None])[..., 0]
        loss = aa[3, 3] + bb[3, 3] - 2.0 * cr[:, 3, 3] - np.sum(x * rhs, axis=1)
        return loss, x

    grid = np.deg2rad(np.arange(-180.0, 180.0, 4.0))
    radius = float(grid[1] - grid[0])
    try:
        loss_g, _ = _profile(grid)
        if not np.all(np.isfinite(loss_g)):
            return None
        c0 = float(grid[int(np.argmin(loss_g))])
        opt = minimize_scalar(
            lambda ph: float(_profile(ph)[0][0]),
            bounds=(c0 - radius, c0 + radius),
            method="bounded",
            options={"xatol": 1e-9},
        )
        if not opt.success or not math.isfinite(float(opt.x)):
            return None
        yaw0 = _wrap_rad_scalar(float(opt.x))
        _, x0 = _profile(yaw0)
        if not np.all(np.isfinite(x0)):
            return None
    except np.linalg.LinAlgError:
        return None

    u = x0[0, :3].copy()
    v = x0[0, 3:].copy()

    # Step 2: Block partitioning (strictly deterministic, mirror-invariant)
    dur = float(t[-1] - t[0])
    if block_s > 0.0 and dur > 1.4 * block_s:
        n_blk = max(2, int(round(dur / block_s)))
        edges = np.linspace(float(t[0]), float(t[-1]) + 1e-6, n_blk + 1)
        blk_masks = [(t >= edges[i]) & (t < edges[i + 1]) for i in range(n_blk)]
    else:
        blk_masks = [np.ones(n, dtype=bool)]
    yaws_b = np.full(len(blk_masks), yaw0, dtype=np.float64)
    blk_weights = np.zeros(len(blk_masks), dtype=np.float64)

    # Precompute invariant self-Gram blocks (Y(yaw_t)^T Y(yaw_t) == I)
    G_aa_ols = np.einsum("tij,tik->jk", K_aw, K_aw)
    G_aa_ols = 0.5 * (G_aa_ols + G_aa_ols.T)
    G_bb_ols = np.einsum("tij,tik->jk", K_bw, K_bw)
    G_bb_ols = 0.5 * (G_bb_ols + G_bb_ols.T)

    # Strict fail-closed BCLS SNR check on BOTH G_aa and G_bb (zero OLS fallback!)
    NS_a = n_eff * Sig_a
    NS_b = n_eff * Sig_b
    ev_ga = np.linalg.eigvalsh(G_aa_ols)
    ev_na = np.linalg.eigvalsh(NS_a)
    ev_gb = np.linalg.eigvalsh(G_bb_ols)
    ev_nb = np.linalg.eigvalsh(NS_b)
    if not (
        np.all(np.isfinite(ev_ga))
        and np.all(np.isfinite(ev_na))
        and np.all(np.isfinite(ev_gb))
        and np.all(np.isfinite(ev_nb))
    ):
        return None
    denom_a = max(float(ev_na[-1]), 1e-12)
    denom_b = max(float(ev_nb[-1]), 1e-12)
    snr_a = float(ev_ga[0]) / denom_a
    snr_b = float(ev_gb[0]) / denom_b
    if float(ev_ga[0]) <= _BCLS_SNR_MIN * denom_a:
        return None
    if float(ev_gb[0]) <= _BCLS_SNR_MIN * denom_b:
        return None
    G_aa_sub = 0.5 * ((G_aa_ols - NS_a) + (G_aa_ols - NS_a).T)
    G_bb_sub = 0.5 * ((G_bb_ols - NS_b) + (G_bb_ols - NS_b).T)
    ev_sub_a = np.linalg.eigvalsh(G_aa_sub)
    ev_sub_b = np.linalg.eigvalsh(G_bb_sub)
    if float(ev_sub_a[0]) <= _BCLS_EIG_FLOOR_FRAC * float(ev_ga[0]):
        return None
    if float(ev_sub_b[0]) <= _BCLS_EIG_FLOOR_FRAC * float(ev_gb[0]):
        return None

    def _solve_uv_given_yaw(yaw_t: np.ndarray):
        c = np.cos(yaw_t)
        s = np.sin(yaw_t)
        Ya_a = a_aw.copy()
        Ya_a[:, 0] = c * a_aw[:, 0] + s * a_aw[:, 2]
        Ya_a[:, 2] = -s * a_aw[:, 0] + c * a_aw[:, 2]
        YK_a = K_aw.copy()
        YK_a[:, 0, :] = c[:, None] * K_aw[:, 0, :] + s[:, None] * K_aw[:, 2, :]
        YK_a[:, 2, :] = -s[:, None] * K_aw[:, 0, :] + c[:, None] * K_aw[:, 2, :]

        G_ab = -np.einsum("tij,tik->jk", YK_a, K_bw)
        rhs = np.concatenate([
            np.einsum("tij,ti->j", YK_a, a_bw - Ya_a),
            np.einsum("tij,ti->j", K_bw, Ya_a - a_bw),
        ])
        G6 = np.block([[G_aa_sub, G_ab], [G_ab.T, G_bb_sub]])
        G6 = 0.5 * (G6 + G6.T)
        G6_ols = np.block([[G_aa_ols, G_ab], [G_ab.T, G_bb_ols]])
        G6_ols = 0.5 * (G6_ols + G6_ols.T)
        ev6 = np.linalg.eigvalsh(G6)
        ev6_ols = np.linalg.eigvalsh(G6_ols)
        if not (np.all(np.isfinite(ev6)) and np.all(np.isfinite(ev6_ols))):
            return None
        if float(ev6[0]) <= 1e-6 or float(ev6[0]) <= _BCLS_G6_FLOOR_FRAC * max(float(ev6_ols[0]), 1e-9):
            return None
        try:
            x = np.linalg.solve(G6, rhs)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(x)):
            return None
        return x[:3], x[3:], YK_a, Ya_a

    # Step 3: Alternating coordinate updates (4 passes multi-block, 2 passes single-block)
    yaw_t = np.full(n, yaw0, dtype=np.float64)
    YK_a = None
    Ya_a = None
    if len(blk_masks) > 1:
        for _it in range(4):
            pA = a_aw + np.einsum("tij,j->ti", K_aw, u)
            pB = a_bw + np.einsum("tij,j->ti", K_bw, v)
            for bi, bm in enumerate(blk_masks):
                if int(np.sum(bm)) < 20:
                    continue
                C_sum = float(np.sum(pA[bm, 0] * pB[bm, 0] + pA[bm, 2] * pB[bm, 2]))
                S_sum = float(np.sum(pA[bm, 2] * pB[bm, 0] - pA[bm, 0] * pB[bm, 2]))
                w_bi = math.hypot(C_sum, S_sum)
                if w_bi > 1e-3:
                    yaws_b[bi] = math.atan2(S_sum, C_sum)
                    blk_weights[bi] = w_bi
            for bi, bm in enumerate(blk_masks):
                yaw_t[bm] = yaws_b[bi]
            sol = _solve_uv_given_yaw(yaw_t)
            if sol is None:
                return None
            u, v, YK_a, Ya_a = sol
    else:
        for _it in range(2):
            sol = _solve_uv_given_yaw(yaw_t)
            if sol is None:
                return None
            u, v, YK_a, Ya_a = sol
            pA = a_aw + np.einsum("tij,j->ti", K_aw, u)
            pB = a_bw + np.einsum("tij,j->ti", K_bw, v)
            C_sum = float(np.sum(pA[:, 0] * pB[:, 0] + pA[:, 2] * pB[:, 2]))
            S_sum = float(np.sum(pA[:, 2] * pB[:, 0] - pA[:, 0] * pB[:, 2]))
            w_all = math.hypot(C_sum, S_sum)
            if w_all > 1e-3:
                yaws_b[0] = math.atan2(S_sum, C_sum)
                blk_weights[0] = w_all
                yaw_t[:] = yaws_b[0]
        sol = _solve_uv_given_yaw(yaw_t)
        if sol is None:
            return None
        u, v, YK_a, Ya_a = sol

    # Step 4: Global pooled yaw and weighted block yaw spread (self-inflates under real drift)
    pA_fin = a_aw + np.einsum("tij,j->ti", K_aw, u)
    pB_fin = a_bw + np.einsum("tij,j->ti", K_bw, v)
    C_all = float(np.sum(pA_fin[:, 0] * pB_fin[:, 0] + pA_fin[:, 2] * pB_fin[:, 2]))
    S_all = float(np.sum(pA_fin[:, 2] * pB_fin[:, 0] - pA_fin[:, 0] * pB_fin[:, 2]))
    yaw_global = math.atan2(S_all, C_all) if math.hypot(C_all, S_all) > 1e-3 else yaw0
    if len(blk_masks) > 1 and float(np.sum(blk_weights)) > 1e-6:
        d_b = ((yaws_b - yaw_global + math.pi) % (2.0 * math.pi)) - math.pi
        drift_spread_rad = math.sqrt(float(np.sum(blk_weights * d_b * d_b) / np.sum(blk_weights)))
    else:
        drift_spread_rad = 0.0

    # Step 5: Moving-block 7x7 score covariance (retaining phase-correlated residual structure)
    pred = Ya_a + np.einsum("tij,j->ti", YK_a, u)
    err = pred - a_bw - np.einsum("tij,j->ti", K_bw, v)
    dy = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), pred)
    J = np.concatenate((YK_a, -K_bw, dy[:, :, None]), axis=2)
    flat_J = J.reshape(-1, 7)
    gram7 = flat_J.T @ flat_J
    if not np.all(np.isfinite(gram7)) or np.linalg.matrix_rank(gram7) < 7:
        return None
    try:
        inv7 = np.linalg.inv(gram7)
    except np.linalg.LinAlgError:
        return None
    score = np.einsum("tij,ti->tj", J, err)
    integ = np.vstack((np.zeros((1, 7), dtype=np.float64), np.cumsum(score, axis=0)))
    size = max(10, int(round(5.0 * corr_s / dt)))
    ix = np.arange(len(integ))
    resp = (integ[np.minimum(ix + size // 2, n)] - integ[np.maximum(ix - size // 2, 0)]) @ inv7
    mean_err2 = float(np.sum(err * err)) / max(3.0 * n_eff, 1e-9)
    cov = resp.T @ resp / float(size) + inv7 * (mean_err2 * corr_s / dt)
    if not np.all(np.isfinite(cov)):
        return None
    return {
        "u": u,
        "v": v,
        "cov": cov,
        "yaw_global": _wrap_rad_scalar(yaw_global),
        "yaws_b": yaws_b.copy(),
        "yaw_t": yaw_t.copy(),
        "drift_spread_rad": float(drift_spread_rad),
        "snr_a": float(snr_a),
        "snr_b": float(snr_b),
        "rms": float(math.sqrt(mean_err2)),
        "n_eff": float(n_eff),
    }


def _rot_ka_batch(K: np.ndarray, a: np.ndarray, yaw_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate (K, a) about world +Y by per-frame yaw_t (matching _solve_shared_uv_blockyaw_bcls)."""
    c = np.cos(yaw_t)
    s = np.sin(yaw_t)
    Ya = a.copy()
    Ya[:, 0] = c * a[:, 0] + s * a[:, 2]
    Ya[:, 2] = -s * a[:, 0] + c * a[:, 2]
    YK = K.copy()
    YK[:, 0, :] = c[:, None] * K[:, 0, :] + s[:, None] * K[:, 2, :]
    YK[:, 2, :] = -s[:, None] * K[:, 0, :] + c[:, None] * K[:, 2, :]
    return YK, Ya


def _solve_bilat_cf_bcls_13(
    s_ch: dict[str, Any],
    s_L: dict[str, Any],
    s_R: dict[str, Any],
    mask_L: np.ndarray,
    mask_R: np.ndarray,
    weights: np.ndarray,
    wy_rps: np.ndarray,
    chest_x: np.ndarray,
    fit_L: dict[str, Any],
    fit_R: dict[str, Any],
    lateral: np.ndarray,
    dt: float,
    corr_s: float,
) -> dict[str, Any] | None:
    """Joint mirror-invariant 13x13 full-3D BCLS solve with symmetric radial wy^2 term.

    Unknowns: [u_L(3), v_L(3), u_R(3), v_R(3), c_cf(1)].
    Side L: Y_L(a_L + K_L u_L) = a_ch + K_ch v_L + c_cf * (+wy_ch^2 * chest_x)
    Side R: Y_R(a_R + K_R u_R) = a_ch + K_ch v_R + c_cf * (-wy_ch^2 * chest_x)
    All 3 axes (X, Y, Z) stay active on every frame. Returns None (fail-closed to 12x12
    BCLS result) when yaw excitation is negligible or the BCLS-subtracted Gram loses PSD.
    """
    n_all = len(weights)
    w_L = np.maximum(np.asarray(weights[mask_L], dtype=np.float64), 0.0)
    w_R = np.maximum(np.asarray(weights[mask_R], dtype=np.float64), 0.0)
    n_eff_L = float(np.sum(w_L))
    n_eff_R = float(np.sum(w_R))
    if n_eff_L < 30.0 or n_eff_R < 30.0:
        return None
    sw_L = np.sqrt(w_L)
    sw_R = np.sqrt(w_R)

    wy2_L = wy_rps[mask_L] ** 2
    wy2_R = wy_rps[mask_R] ** 2
    b_L = (+wy2_L)[:, None] * chest_x[mask_L] * sw_L[:, None]
    b_R = (-wy2_R)[:, None] * chest_x[mask_R] * sw_R[:, None]
    g_bb = float(np.sum(b_L * b_L) + np.sum(b_R * b_R))
    if not math.isfinite(g_bb) or g_bb <= _CF_GBB_MIN:
        return None

    YKL, YaL = _rot_ka_batch(s_L["K"][mask_L], s_L["a"][mask_L], fit_L["yaw_t"])
    YKR, YaR = _rot_ka_batch(s_R["K"][mask_R], s_R["a"][mask_R], fit_R["yaw_t"])
    Kcw_L = s_ch["K"][mask_L] * sw_L[:, None, None]
    Kcw_R = s_ch["K"][mask_R] * sw_R[:, None, None]
    acw_L = s_ch["a"][mask_L] * sw_L[:, None]
    acw_R = s_ch["a"][mask_R] * sw_R[:, None]
    YKLw = YKL * sw_L[:, None, None]
    YKRw = YKR * sw_R[:, None, None]
    YaLw = YaL * sw_L[:, None]
    YaRw = YaR * sw_R[:, None]

    G = np.zeros((13, 13), dtype=np.float64)
    G_ols = np.zeros((13, 13), dtype=np.float64)
    rhs = np.zeros(13, dtype=np.float64)
    Sig_ch = np.asarray(s_ch["Sig"], dtype=np.float64)
    side_specs = (
        (0, YKLw, YaLw, Kcw_L, acw_L, b_L, n_eff_L, np.asarray(s_L["Sig"], dtype=np.float64)),
        (6, YKRw, YaRw, Kcw_R, acw_R, b_R, n_eff_R, np.asarray(s_R["Sig"], dtype=np.float64)),
    )
    for off, YKw, Yaw, Kcw, acw, bw, n_eff, Sig_u in side_specs:
        Guu_o = np.einsum("tij,tik->jk", YKw, YKw)
        Guu_o = 0.5 * (Guu_o + Guu_o.T)
        Gvv_o = np.einsum("tij,tik->jk", Kcw, Kcw)
        Gvv_o = 0.5 * (Gvv_o + Gvv_o.T)
        Guv = -np.einsum("tij,tik->jk", YKw, Kcw)
        Gub = -np.einsum("tij,ti->j", YKw, bw)
        Gvb = np.einsum("tij,ti->j", Kcw, bw)
        Guu_s = 0.5 * ((Guu_o - n_eff * Sig_u) + (Guu_o - n_eff * Sig_u).T)
        Gvv_s = 0.5 * ((Gvv_o - n_eff * Sig_ch) + (Gvv_o - n_eff * Sig_ch).T)
        for GM, Guu, Gvv in ((G, Guu_s, Gvv_s), (G_ols, Guu_o, Gvv_o)):
            GM[off:off + 3, off:off + 3] = Guu
            GM[off + 3:off + 6, off + 3:off + 6] = Gvv
            GM[off:off + 3, off + 3:off + 6] = Guv
            GM[off + 3:off + 6, off:off + 3] = Guv.T
            GM[off:off + 3, 12] = Gub
            GM[12, off:off + 3] = Gub
            GM[off + 3:off + 6, 12] = Gvb
            GM[12, off + 3:off + 6] = Gvb
        d = acw - Yaw
        rhs[off:off + 3] = np.einsum("tij,ti->j", YKw, d)
        rhs[off + 3:off + 6] = -np.einsum("tij,ti->j", Kcw, d)
        rhs[12] += -float(np.sum(bw * d))
    G[12, 12] = g_bb
    G_ols[12, 12] = g_bb
    G = 0.5 * (G + G.T)
    G_ols = 0.5 * (G_ols + G_ols.T)

    ev = np.linalg.eigvalsh(G)
    ev_ols = np.linalg.eigvalsh(G_ols)
    if not (np.all(np.isfinite(ev)) and np.all(np.isfinite(ev_ols))):
        return None
    if float(ev[0]) <= 1e-6 or float(ev[0]) <= _BCLS_G6_FLOOR_FRAC * max(float(ev_ols[0]), 1e-9):
        return None
    try:
        x = np.linalg.solve(G, rhs)
        invG = np.linalg.inv(G)
    except np.linalg.LinAlgError:
        return None
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(invG))):
        return None

    # Scaled conditioning diagnostic
    dd = np.sqrt(np.maximum(np.abs(np.diag(G)), 1e-18))
    cond_s = float(np.linalg.cond(G / np.outer(dd, dd)))

    # Moving-block 13x13 score covariance on union timeline (honest w_sh-c_cf & L-R correlation!)
    err_L = YaLw + np.einsum("tij,j->ti", YKLw, x[:3]) - acw_L - np.einsum("tij,j->ti", Kcw_L, x[3:6]) - b_L * x[12]
    err_R = YaRw + np.einsum("tij,j->ti", YKRw, x[6:9]) - acw_R - np.einsum("tij,j->ti", Kcw_R, x[9:12]) - b_R * x[12]
    score_all = np.zeros((n_all, 13), dtype=np.float64)
    score_all[mask_L, 0:3] += np.einsum("tij,ti->tj", YKLw, err_L)
    score_all[mask_L, 3:6] += -np.einsum("tij,ti->tj", Kcw_L, err_L)
    score_all[mask_L, 12] += -np.sum(b_L * err_L, axis=1)
    score_all[mask_R, 6:9] += np.einsum("tij,ti->tj", YKRw, err_R)
    score_all[mask_R, 9:12] += -np.einsum("tij,ti->tj", Kcw_R, err_R)
    score_all[mask_R, 12] += -np.sum(b_R * err_R, axis=1)

    union_m = mask_L | mask_R
    score_u = score_all[union_m]
    nu = len(score_u)
    if nu < 30:
        return None
    integ = np.vstack((np.zeros((1, 13), dtype=np.float64), np.cumsum(score_u, axis=0)))
    size = max(10, int(round(5.0 * corr_s / max(dt, 1e-4))))
    ix = np.arange(nu)
    resp = (integ[np.minimum(ix + size // 2, nu)] - integ[np.maximum(ix - size // 2, 0)]) @ invG
    mean_err2 = float(np.sum(err_L * err_L) + np.sum(err_R * err_R)) / max(3.0 * (n_eff_L + n_eff_R), 1e-9)
    cov13 = resp.T @ resp / float(size) + invG * (mean_err2 * corr_s / max(dt, 1e-4))
    if not np.all(np.isfinite(cov13)):
        return None

    dw = np.zeros(13, dtype=np.float64)
    dw[3:6] = -lateral
    dw[9:12] = lateral
    var_w = float(dw @ cov13 @ dw)
    var_c = float(cov13[12, 12])
    if not (math.isfinite(var_w) and var_w > 1e-12):
        return None
    corr_wc = float(dw @ cov13[:, 12]) / math.sqrt(max(var_w * max(var_c, 1e-30), 1e-30))
    return {
        "u_L": x[0:3].copy(),
        "v_L": x[3:6].copy(),
        "u_R": x[6:9].copy(),
        "v_R": x[9:12].copy(),
        "c_cf_m": float(x[12]),
        "c_cf_std_m": float(math.sqrt(max(var_c, 0.0))),
        "var_w_m2": float(var_w),
        "cov_u_L": cov13[0:3, 0:3].copy(),
        "cov_u_R": cov13[6:9, 6:9].copy(),
        "corr_w_ccf": float(corr_wc),
        "cond_scaled": float(cond_s),
        "rms": float(math.sqrt(mean_err2)),
    }


def _rot_y_vec_batch_local(ang: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Rotate (N, 3) vectors about world +Y by per-frame ang (matching _rot_ka_batch)."""
    c = np.cos(ang)
    s = np.sin(ang)
    out = arr.copy()
    out[:, 0] = c * arr[:, 0] + s * arr[:, 2]
    out[:, 2] = -s * arr[:, 0] + c * arr[:, 2]
    return out


def _solve_bilat_scurve_bcls_17(
    band_used: str,
    t: np.ndarray,
    dt: float,
    corr_s: float,
    s_ch: dict[str, Any],
    ua_streams: dict[str, dict[str, Any]],
    R_ch_g: np.ndarray,
    R_ua_gs: dict[str, np.ndarray],
    ua_stand_idxs: dict[str, int],
    ch_obs_ok: np.ndarray,
    ua_obs_oks: dict[str, np.ndarray],
    lateral: np.ndarray,
    up_ch_local: np.ndarray,
    fwd_ch_local: np.ndarray,
    chest_x_lin: np.ndarray,
    w_cont: np.ndarray,
    wy_rps_ch: np.ndarray,
    masks_lt40: dict[str, np.ndarray],
    fit_L: dict[str, Any],
    fit_R: dict[str, Any],
) -> dict[str, Any] | None:
    """Matched-filter full-3D body_3_5hz bilateral BCLS S-curve solver (smooth 1 - cos(elev_ch)).

    Jointly solves [u_L(3), v_L(3), u_R(3), v_R(3), (c_cf(1) if yaw excited), active S-curve(k)]
    using the exact r3_filter_bank (8-pole zpSVF4) operator applied identically to BOTH measured
    acceleration and the kinematic S-curve displacement basis on the full 100 Hz contiguous
    timeline. All 3 axes (X, Y, Z) stay active on every valid frame (zero elev < 40 deg cutoff).
    Symmetric radial flare term (+/- wy_ch^2 * chest_x) is included when yaw is excited.

    Observability gates (per-basis, requiring both arms excited):
      n_60 >= 25 frames at elev_ch >= 60 deg AND accel energy >= 0.08 (m/s^2)^2 * s.
    Fail-closed BCLS noise-subtracted Gram PSD check with ZERO OLS fallback: returns None
    if noise subtraction loses PSD so callers fall back cleanly to 13x13 / 12x12 BCLS.
    """
    if band_used not in _BAND_SOS or band_used not in _BAND_SPECS:
        return None
    n = len(t)
    fc_hz = float(_BAND_SPECS[band_used][1])
    sos = _BAND_SOS[band_used]
    ch_cok = np.asarray(s_ch["chunk_ok"], dtype=bool)
    ch_x_g = R_ch_g @ lateral
    ch_y_g = R_ch_g @ up_ch_local
    ch_z_g = R_ch_g @ fwd_ch_local

    side_info: dict[str, dict[str, Any]] = {}
    for side, sgn, fit_s in (("L", -1.0, fit_L), ("R", +1.0, fit_R)):
        s_ua = ua_streams[side]
        R_ua_g = R_ua_gs[side]
        ua_cok = np.asarray(s_ua["chunk_ok"], dtype=bool)
        if s_ch["Sig"] is None or s_ua["Sig"] is None:
            return None
        v_all = s_ch["v"] & s_ua["v"] & ch_obs_ok & ua_obs_oks[side]
        if int(np.sum(v_all)) * dt < 7.0 * corr_s:
            return None

        # Interpolate unwrapped low-elev block yaw smoothly onto full 100 Hz timeline
        m_lt = masks_lt40[side]
        t_lt = t[m_lt]
        yaw_lt_uw = np.unwrap(fit_s["yaw_t"])
        if t_lt.size < 2 or yaw_lt_uw.size != t_lt.size:
            return None
        yaw_full = np.interp(t, t_lt, yaw_lt_uw)

        # Rotate UA shaft into CHEST world frame for smooth 1 - cos(elev_ch) basis
        u_ua_loc = R_ua_g[ua_stand_idxs[side], 1, :].copy()
        up_ua_w = R_ua_g @ u_ua_loc
        u_ua_al = _rot_y_vec_batch_local(yaw_full, up_ua_w)
        d_dn = -u_ua_al
        d_lat = sgn * np.sum(d_dn * ch_x_g, axis=1)
        d_up = np.sum(d_dn * ch_y_g, axis=1)
        d_bk = np.sum(d_dn * ch_z_g, axis=1)
        elev_ch_rad = np.arccos(np.clip(-d_up, -1.0, 1.0))
        elev_ch_deg = np.degrees(elev_ch_rad)

        # Smooth from 0 deg (zero 30-90 deg cutoff); clip [0, 2] matches r9_arms_solve above 90 deg
        s_el = np.clip(1.0 - np.cos(elev_ch_rad), 0.0, 2.0)
        h2 = np.maximum(d_lat * d_lat + d_bk * d_bk, 1e-6)
        f_abd = np.where(d_lat > 0.0, (d_lat * d_lat) / h2, 0.0)
        f_flx = np.where(d_bk < 0.0, (d_bk * d_bk) / h2, 0.0)

        # Full 100 Hz contiguous mask for matched linear filtering (no interior holes)
        cok_pair = (
            ch_cok
            & ua_cok
            & np.all(np.isfinite(ch_x_g), axis=1)
            & np.all(np.isfinite(ch_y_g), axis=1)
            & np.all(np.isfinite(ch_z_g), axis=1)
            & np.all(np.isfinite(u_ua_al), axis=1)
        )
        B_up_abd = (s_el * f_abd)[:, None] * ch_y_g
        B_in_abd = (-sgn * s_el * f_abd)[:, None] * ch_x_g
        B_bk_abd = (s_el * f_abd)[:, None] * ch_z_g
        B_up_flx = (s_el * f_flx)[:, None] * ch_y_g
        B_pack = np.concatenate([B_up_abd, B_in_abd, B_bk_abd, B_up_flx], axis=1)
        B_pack = np.where(cok_pair[:, None], np.where(np.isfinite(B_pack), B_pack, 0.0), 0.0)
        BF_pack = d2_uniform_chunked(_apply_sos_chunked(B_pack, cok_pair, sos, fc_hz), cok_pair, dt=dt)
        FB = BF_pack.reshape(n, 4, 3)

        # Physical excitation gates (frames >= 60 deg and matched-filter accel energy)
        a_e_up_a = float(np.sum(FB[v_all, 0, :] ** 2)) * dt
        a_e_up_f = float(np.sum(FB[v_all, 3, :] ** 2)) * dt
        n_abd_60 = int(np.sum(v_all & (elev_ch_deg >= 60.0) & (f_abd >= 0.5)))
        n_flx_60 = int(np.sum(v_all & (elev_ch_deg >= 60.0) & (f_flx >= 0.5)))

        YK_ua, Ya_ua = _rot_ka_batch(s_ua["K"][v_all], s_ua["a"][v_all], yaw_full[v_all])
        # Match _solve_bilat_cf_bcls_13 sign: +wy^2 * chest_x for L, -wy^2 * chest_x for R
        b_cf = (-sgn * (wy_rps_ch[v_all] ** 2))[:, None] * chest_x_lin[v_all]

        side_info[side] = {
            "v_all": v_all,
            "w": w_cont[v_all],
            "YK_ua": YK_ua,
            "Ya_ua": Ya_ua,
            "K_ch": s_ch["K"][v_all],
            "a_ch": s_ch["a"][v_all],
            "FB": FB[v_all],
            "b_cf": b_cf,
            "Sig_ua": np.asarray(s_ua["Sig"], dtype=np.float64),
            "Sig_ch": np.asarray(s_ch["Sig"], dtype=np.float64),
            "elev_ch_deg": elev_ch_deg[v_all],
            "a_e_up_a": a_e_up_a,
            "a_e_up_f": a_e_up_f,
            "n_abd_60": n_abd_60,
            "n_flx_60": n_flx_60,
        }

    # Check symmetric radial flare excitation on all valid frames
    g_bb = float(
        sum(
            np.sum(side_info[s]["b_cf"] * side_info[s]["b_cf"] * side_info[s]["w"][:, None])
            for s in ("L", "R")
        )
    )
    use_cf = bool(math.isfinite(g_bb) and g_bb > _CF_GBB_MIN)

    abd_active = all(
        (side_info[s]["n_abd_60"] >= _SCURVE_OBS_MIN_N60)
        and (side_info[s]["a_e_up_a"] >= _SCURVE_OBS_MIN_E_ACC)
        for s in ("L", "R")
    )
    flx_active = all(
        (side_info[s]["n_flx_60"] >= _SCURVE_OBS_MIN_N60)
        and (side_info[s]["a_e_up_f"] >= _SCURVE_OBS_MIN_E_ACC)
        for s in ("L", "R")
    )
    sc_active_idx: list[int] = []
    if abd_active:
        sc_active_idx.extend([0, 1, 2])
    if flx_active:
        sc_active_idx.append(3)
    n_sc = len(sc_active_idx)
    n_cf = 1 if use_cf else 0
    sys_dim = 12 + n_cf + n_sc

    # When both abd and flx are unexcited, return clean inactive record so caller uses 13x13 / 12x12 fallback
    if n_sc == 0:
        return {
            "band": band_used,
            "mode": "one_minus_cos",
            "abd_active": False,
            "flx_active": False,
            "active_map": {nm: False for nm in _SCURVE_NAMES},
            "sc_active_idx": [],
            "used_cf": bool(use_cf),
            "system_dim": int(12 + n_cf),
            "ols_fallback": False,
            "fallback_13": True,
            "c_hat_m": {nm: 0.0 for nm in _SCURVE_NAMES},
            "c_std_m": {nm: float("nan") for nm in _SCURVE_NAMES},
            "cov_sc": np.full((4, 4), float("nan"), dtype=np.float64),
            "cov_w_sc": np.full((5, 5), float("nan"), dtype=np.float64),
            "w_sh_m": None,
            "w_sh_std_m": None,
            "raw_w_sh_std_m": None,
            "c_cf_cm": None,
            "c_cf_std_cm": None,
            "corr_w_ccf": None,
            "cond_scaled": None,
            "rms_rig_all_mps2": None,
            "rms_rig_hi_mps2": None,
            "rms_sc_all_mps2": None,
            "rms_sc_hi_mps2": None,
            "a_e_up_a": [round(side_info["L"]["a_e_up_a"], 3), round(side_info["R"]["a_e_up_a"], 3)],
            "a_e_up_f": [round(side_info["L"]["a_e_up_f"], 3), round(side_info["R"]["a_e_up_f"], 3)],
            "n_abd_60": [int(side_info["L"]["n_abd_60"]), int(side_info["R"]["n_abd_60"])],
            "n_flx_60": [int(side_info["L"]["n_flx_60"]), int(side_info["R"]["n_flx_60"])],
            "corr_s": float(corr_s),
            "dt_s": float(dt),
            "source_3d": f"fallback_{12 + n_cf}_{band_used}",
        }

    def _solve_system(use_sc_idx: list[int]) -> dict[str, Any] | None:
        ke = n_cf + len(use_sc_idx)
        m_u = 12 + ke
        G = np.zeros((m_u, m_u), dtype=np.float64)
        G_ols = np.zeros((m_u, m_u), dtype=np.float64)
        rhs = np.zeros(m_u, dtype=np.float64)
        n_eff_tot = 0.0
        cache_s: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for side, off in (("L", 0), ("R", 6)):
            si_d = side_info[side]
            w = si_d["w"]
            sw = np.sqrt(w)
            n_eff = float(np.sum(w))
            if n_eff < 30.0:
                return None
            n_eff_tot += n_eff
            YKw = si_d["YK_ua"] * sw[:, None, None]
            Yaw = si_d["Ya_ua"] * sw[:, None]
            Kcw = si_d["K_ch"] * sw[:, None, None]
            acw = si_d["a_ch"] * sw[:, None]
            cols_e: list[np.ndarray] = []
            if use_cf:
                cols_e.append(si_d["b_cf"])
            for idx_sc in use_sc_idx:
                cols_e.append(si_d["FB"][:, idx_sc, :])
            Ew = np.stack(cols_e, axis=2) * sw[:, None, None] if cols_e else np.zeros((len(w), 3, 0), dtype=np.float64)

            Guu_o = np.einsum("tij,tik->jk", YKw, YKw)
            Guu_o = 0.5 * (Guu_o + Guu_o.T)
            Gvv_o = np.einsum("tij,tik->jk", Kcw, Kcw)
            Gvv_o = 0.5 * (Gvv_o + Gvv_o.T)
            NS_ua = n_eff * si_d["Sig_ua"]
            NS_ch = n_eff * si_d["Sig_ch"]
            ev_ga = np.linalg.eigvalsh(Guu_o)
            ev_na = np.linalg.eigvalsh(NS_ua)
            ev_gb = np.linalg.eigvalsh(Gvv_o)
            ev_nb = np.linalg.eigvalsh(NS_ch)
            if not (
                np.all(np.isfinite(ev_ga))
                and np.all(np.isfinite(ev_na))
                and np.all(np.isfinite(ev_gb))
                and np.all(np.isfinite(ev_nb))
            ):
                return None
            if float(ev_ga[0]) <= _BCLS_SNR_MIN * max(float(ev_na[-1]), 1e-12):
                return None
            if float(ev_gb[0]) <= _BCLS_SNR_MIN * max(float(ev_nb[-1]), 1e-12):
                return None
            Guv = -np.einsum("tij,tik->jk", YKw, Kcw)
            Guu_s = 0.5 * ((Guu_o - NS_ua) + (Guu_o - NS_ua).T)
            Gvv_s = 0.5 * ((Gvv_o - NS_ch) + (Gvv_o - NS_ch).T)
            ev_sa = np.linalg.eigvalsh(Guu_s)
            ev_sb = np.linalg.eigvalsh(Gvv_s)
            if float(ev_sa[0]) <= _BCLS_EIG_FLOOR_FRAC * float(ev_ga[0]):
                return None
            if float(ev_sb[0]) <= _BCLS_EIG_FLOOR_FRAC * float(ev_gb[0]):
                return None
            for GM, Guu, Gvv in ((G, Guu_s, Gvv_s), (G_ols, Guu_o, Gvv_o)):
                GM[off:off + 3, off:off + 3] = Guu
                GM[off + 3:off + 6, off + 3:off + 6] = Gvv
                GM[off:off + 3, off + 3:off + 6] = Guv
                GM[off + 3:off + 6, off:off + 3] = Guv.T
            if ke > 0:
                Gue = -np.einsum("tij,tik->jk", YKw, Ew)
                Gve = np.einsum("tij,tik->jk", Kcw, Ew)
                Gee = np.einsum("tij,tik->jk", Ew, Ew)
                for GM in (G, G_ols):
                    GM[off:off + 3, 12:12 + ke] = Gue
                    GM[12:12 + ke, off:off + 3] = Gue.T
                    GM[off + 3:off + 6, 12:12 + ke] = Gve
                    GM[12:12 + ke, off + 3:off + 6] = Gve.T
                    GM[12:12 + ke, 12:12 + ke] += Gee

            d = acw - Yaw
            rhs[off:off + 3] = np.einsum("tij,ti->j", YKw, d)
            rhs[off + 3:off + 6] = -np.einsum("tij,ti->j", Kcw, d)
            if ke > 0:
                rhs[12:12 + ke] += -np.einsum("tij,ti->j", Ew, d)
            cache_s[side] = (YKw, Yaw, Kcw, acw, Ew)

        G = 0.5 * (G + G.T)
        G_ols = 0.5 * (G_ols + G_ols.T)
        ev = np.linalg.eigvalsh(G)
        ev_ols = np.linalg.eigvalsh(G_ols)
        if not (np.all(np.isfinite(ev)) and np.all(np.isfinite(ev_ols))):
            return None
        # Strict fail-closed BCLS PSD check matching _solve_bilat_cf_bcls_13 (ZERO OLS fallback)
        if float(ev[0]) <= 1e-6 or float(ev[0]) <= _BCLS_G6_FLOOR_FRAC * max(float(ev_ols[0]), 1e-9):
            return None
        try:
            x = np.linalg.solve(G, rhs)
            invG = np.linalg.inv(G)
        except np.linalg.LinAlgError:
            return None
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(invG))):
            return None

        dd = np.sqrt(np.maximum(np.abs(np.diag(G)), 1e-18))
        cond_s = float(np.linalg.cond(G / np.outer(dd, dd)))

        score_all = np.zeros((n, m_u), dtype=np.float64)
        err2_tot = 0.0
        err_hi_tot = 0.0
        n_hi_tot = 0.0
        for side, off in (("L", 0), ("R", 6)):
            si_d = side_info[side]
            YKw, Yaw, Kcw, acw, Ew = cache_s[side]
            err = (
                Yaw
                + np.einsum("tij,j->ti", YKw, x[off:off + 3])
                - acw
                - np.einsum("tij,j->ti", Kcw, x[off + 3:off + 6])
            )
            if ke > 0:
                err = err - np.einsum("tij,j->ti", Ew, x[12:12 + ke])
            err2_tot += float(np.sum(err * err))
            hi = si_d["elev_ch_deg"] >= 45.0
            if np.any(hi):
                err_hi_tot += float(np.sum(err[hi] * err[hi]))
                n_hi_tot += float(np.sum(si_d["w"][hi]))
            m_mask = si_d["v_all"]
            score_all[m_mask, off:off + 3] += np.einsum("tij,ti->tj", YKw, err)
            score_all[m_mask, off + 3:off + 6] += -np.einsum("tij,ti->tj", Kcw, err)
            if ke > 0:
                score_all[m_mask, 12:12 + ke] += -np.einsum("tij,ti->tj", Ew, err)

        union_m = side_info["L"]["v_all"] | side_info["R"]["v_all"]
        score_u = score_all[union_m]
        nu = len(score_u)
        if nu < 30:
            return None
        integ = np.vstack((np.zeros((1, m_u), dtype=np.float64), np.cumsum(score_u, axis=0)))
        size = max(10, int(round(5.0 * corr_s / max(dt, 1e-4))))
        ix = np.arange(nu)
        resp = (integ[np.minimum(ix + size // 2, nu)] - integ[np.maximum(ix - size // 2, 0)]) @ invG
        mean_err2 = err2_tot / max(3.0 * n_eff_tot, 1e-9)
        cov = resp.T @ resp / float(size) + invG * (mean_err2 * corr_s / max(dt, 1e-4))
        if not np.all(np.isfinite(cov)):
            return None
        rms_hi = math.sqrt(err_hi_tot / max(3.0 * n_hi_tot, 1e-9)) if n_hi_tot > 10.0 else float("nan")
        return {
            "x": x,
            "cov": cov,
            "rms_mps2": math.sqrt(mean_err2),
            "rms_hi_mps2": rms_hi,
            "cond_scaled": cond_s,
            "ev_ratio": float(ev[0] / max(float(ev_ols[0]), 1e-9)),
        }

    sol_rig = _solve_system([])
    sol_sc = _solve_system(sc_active_idx)
    if sol_sc is None:
        # Strict fail-closed: ZERO OLS fallback! Caller uses 13x13 / 12x12 BCLS.
        return None

    x = sol_sc["x"]
    cov = sol_sc["cov"]
    dw = np.zeros(x.size, dtype=np.float64)
    dw[3:6] = -lateral
    dw[9:12] = lateral
    w_sh_m = float(dw @ x)
    var_w = float(dw @ cov @ dw)
    raw_w_std_m = float(math.sqrt(max(var_w, 0.0)))

    sc_off = 12 + n_cf
    c_hat = {nm: 0.0 for nm in _SCURVE_NAMES}
    c_std = {nm: float("nan") for nm in _SCURVE_NAMES}
    cov_sc_full = np.full((4, 4), float("nan"), dtype=np.float64)
    cov_w_sc = np.full((5, 5), float("nan"), dtype=np.float64)
    cov_w_sc[0, 0] = var_w
    active_map = {nm: False for nm in _SCURVE_NAMES}
    for pos, idx_sc in enumerate(sc_active_idx):
        nm = _SCURVE_NAMES[idx_sc]
        c_hat[nm] = float(x[sc_off + pos])
        c_std[nm] = float(math.sqrt(max(float(cov[sc_off + pos, sc_off + pos]), 0.0)))
        active_map[nm] = True
        wc = float(dw @ cov[:, sc_off + pos])
        cov_w_sc[0, 1 + idx_sc] = wc
        cov_w_sc[1 + idx_sc, 0] = wc
    for p1, i1 in enumerate(sc_active_idx):
        for p2, i2 in enumerate(sc_active_idx):
            cv = float(cov[sc_off + p1, sc_off + p2])
            cov_sc_full[i1, i2] = cv
            cov_w_sc[1 + i1, 1 + i2] = cv

    c_cf_cm = None
    c_cf_std_cm = None
    corr_w_ccf = None
    if use_cf:
        var_c = float(cov[12, 12])
        c_cf_cm = round(float(x[12]) * 100.0, 3)
        c_cf_std_cm = round(float(math.sqrt(max(var_c, 0.0))) * 100.0, 3)
        corr_w_ccf = round(
            float(dw @ cov[:, 12]) / math.sqrt(max(max(var_w, 0.0) * max(var_c, 1e-30), 1e-30)),
            3,
        )

    return {
        "band": band_used,
        "mode": "one_minus_cos",
        "abd_active": bool(abd_active),
        "flx_active": bool(flx_active),
        "active_map": active_map,
        "sc_active_idx": list(sc_active_idx),
        "used_cf": bool(use_cf),
        "system_dim": int(sys_dim),
        "ols_fallback": False,
        "fallback_13": False,
        "c_hat_m": c_hat,
        "c_std_m": c_std,
        "cov_sc": cov_sc_full,
        "cov_w_sc": cov_w_sc,
        "w_sh_m": float(w_sh_m),
        "w_sh_std_m": float(raw_w_std_m),
        "raw_w_sh_std_m": float(raw_w_std_m),
        "c_cf_cm": c_cf_cm,
        "c_cf_std_cm": c_cf_std_cm,
        "corr_w_ccf": corr_w_ccf,
        "cond_scaled": round(float(sol_sc["cond_scaled"]), 2),
        "ev_ratio": round(float(sol_sc["ev_ratio"]), 4),
        "rms_rig_all_mps2": round(float(sol_rig["rms_mps2"]), 4) if sol_rig else None,
        "rms_rig_hi_mps2": (
            round(float(sol_rig["rms_hi_mps2"]), 4)
            if (sol_rig and math.isfinite(sol_rig["rms_hi_mps2"]))
            else None
        ),
        "rms_sc_all_mps2": round(float(sol_sc["rms_mps2"]), 4),
        "rms_sc_hi_mps2": (
            round(float(sol_sc["rms_hi_mps2"]), 4)
            if math.isfinite(sol_sc["rms_hi_mps2"])
            else None
        ),
        "a_e_up_a": [round(side_info["L"]["a_e_up_a"], 3), round(side_info["R"]["a_e_up_a"], 3)],
        "a_e_up_f": [round(side_info["L"]["a_e_up_f"], 3), round(side_info["R"]["a_e_up_f"], 3)],
        "n_abd_60": [int(side_info["L"]["n_abd_60"]), int(side_info["R"]["n_abd_60"])],
        "n_flx_60": [int(side_info["L"]["n_flx_60"]), int(side_info["R"]["n_flx_60"])],
        "corr_s": float(corr_s),
        "dt_s": float(dt),
        "source_3d": f"chest_ua_scurve_{sys_dim}_{band_used}",
    }


def observe(
    pipe: dict[str, Any],
    body: dict[str, Any],
    segment_mask: dict[str, np.ndarray] | None,
    correlation_s: float = 0.30,
    *,
    include_bilateral_width: bool = False,
    block_s: float = 25.0,
    low_elev_deg: float = _DEFAULT_LOW_ELEV_DEG,
    support_on_all_valid: bool = True,
    sigma_floor_m: float = 0.015,
    sigma_K_extra: float = 0.0,
    seed: int = 0,
    ctrl_fault_mask: dict[str, np.ndarray] | None = None,
    mask_arm_r10_in_bilat: bool = False,
) -> dict[str, Any] | None:
    """Compute fail-closed inertial elbow, shoulder-width, and upper-arm-length cues.

    Returns dict with keys:
      - "L": per-arm arm_1_5hz UA <-> CTRL dict or None (grip, grip_std, phi, yaw_std, ...)
      - "R": per-arm arm_1_5hz UA <-> CTRL dict or None
      - "bilateral_width": full-3D body_3_5hz CHEST <-> UA width dict or None
      - "l_ua_obs": dict mapping "L"/"R" -> pure IMU-IMU upper-arm length dict (or absent)
    Returns None if no cue passes strict fail-closed gates.
    """
    copies = pipe["copies"]
    arm = copies["arm_1_5hz"]
    body_b = copies.get("body_3_5hz") or arm
    geom = copies["geom"]
    masks_all = pipe["r6"]["band_masks"]["masks"]
    bands_arm = masks_all["arm_1_5hz"]
    bands_body = masks_all.get("body_3_5hz") or bands_arm
    dt = float(pipe["r6"]["dt_s"])
    t = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    pol = pipe.get("polarity", {})
    inp_stats = pipe.get("input_stats", {})
    rng = np.random.default_rng(int(seed) + 1337) if sigma_K_extra > 0.0 else None

    def _imu_usable(key: str, band_d: dict[str, Any]) -> bool:
        if key not in band_d or key not in geom:
            return False
        if bool(pol.get(key, {}).get("quarantined", False)):
            return False
        if not bool(inp_stats.get(key, {}).get("has_acceleration", 1)):
            return False
        return True

    stream_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _get_stream(band_name: str, key: str) -> dict[str, Any]:
        ck = (band_name, key)
        if ck in stream_cache:
            return stream_cache[ck]
        band_d = arm if band_name == "arm_1_5hz" else body_b
        band_m = bands_arm if band_name == "arm_1_5hz" else bands_body
        data = band_d[key]
        R_lin = np.asarray(data["R_lin"], dtype=np.float64)
        cok = np.asarray(data["chunk_ok"], dtype=bool)
        K = d2_uniform_chunked(R_lin, cok, dt=dt)
        a_use = np.asarray(data["lin_acc"], dtype=np.float64)
        if rng is not None and sigma_K_extra > 0.0:
            K = K + rng.normal(0.0, float(sigma_K_extra), size=K.shape)
        valid = np.asarray(band_m[key]["deriv_ok"], dtype=bool).copy()
        if segment_mask is not None and key in segment_mask:
            sm_k = np.asarray(segment_mask[key], dtype=bool)
            if sm_k.shape == valid.shape:
                valid &= sm_k
        vk = valid & np.all(np.isfinite(a_use), axis=1) & np.all(np.isfinite(K), axis=(1, 2))
        R_g = np.asarray(geom[key]["R_so3"], dtype=np.float64) if key in geom else None
        Sig = _estimate_quiet_sigma_k(K, a_use, vk, R_geom=R_g, dt=dt)
        entry = {"K": K, "a": a_use, "v": vk, "Sig": Sig, "R_lin": R_lin, "chunk_ok": cok}
        stream_cache[ck] = entry
        return entry

    result: dict[str, Any] = {
        "L": None,
        "R": None,
        "bilateral_width": None,
        "scurve_obs": None,
        "l_ua_obs": {},
    }

    # 1. Per-arm UA <-> CTRL elbow grip & yaw on arm_1_5hz (100% independent per side!)
    for side in ("L", "R"):
        ua_slot = f"{side}_UA"
        ctrl_slot = f"{side}_CTRL"
        if not _imu_usable(ua_slot, arm) or ctrl_slot not in arm:
            continue
        s_ua = _get_stream("arm_1_5hz", ua_slot)
        s_ct = _get_stream("arm_1_5hz", ctrl_slot)
        keep = s_ua["v"] & s_ct["v"]
        if segment_mask is not None and f"ARM_{side}" in segment_mask:
            sm_a = np.asarray(segment_mask[f"ARM_{side}"], dtype=bool)
            if sm_a.shape == keep.shape:
                keep &= sm_a
        if ctrl_fault_mask is not None and ctrl_slot in ctrl_fault_mask:
            cf_m = np.asarray(ctrl_fault_mask[ctrl_slot], dtype=bool)
            if cf_m.shape == keep.shape:
                keep &= cf_m
        if int(np.sum(keep)) * dt < 7.0 * correlation_s:
            continue
        fit_el = _solve_shared_uv_blockyaw_bcls(
            s_ua["K"][keep], s_ua["a"][keep],
            s_ct["K"][keep], s_ct["a"][keep],
            t[keep], dt,
            s_ua["Sig"], s_ct["Sig"],
            block_s=block_s, corr_s=correlation_s,
        )
        if fit_el is None:
            continue
        grip = fit_el["v"]
        g_norm = float(np.linalg.norm(grip))
        grip_var = float(np.trace(fit_el["cov"][3:6, 3:6]))
        yaw_var = float(fit_el["cov"][6, 6])
        if (
            (_G_NORM_MIN_M <= g_norm <= _G_NORM_MAX_M)
            and math.isfinite(grip_var)
            and grip_var > 1e-12
            and math.isfinite(yaw_var)
            and yaw_var > 1e-12
        ):
            grip_std = math.sqrt(grip_var)
            yaw_std = math.hypot(math.sqrt(yaw_var), float(fit_el["drift_spread_rad"]))
            if math.isfinite(grip_std) and grip_std > 1e-6 and math.isfinite(yaw_std) and yaw_std > 1e-6:
                result[side] = {
                    "grip": grip.copy(),
                    "grip_std": float(grip_std),
                    "phi": float(fit_el["yaw_global"]),
                    "yaw_std": float(yaw_std),
                    "u_ua": fit_el["u"].copy(),
                    "cov_u": fit_el["cov"][:3, :3].copy(),
                    "snr_u": float(fit_el["snr_a"]),
                    "snr_v": float(fit_el["snr_b"]),
                    "rms": float(fit_el["rms"]),
                    "drift_spread_deg": round(float(np.degrees(fit_el["drift_spread_rad"])), 3),
                    "yaws_b_deg": [round(float(np.degrees(y)), 2) for y in fit_el["yaws_b"]],
                }

    # 2. Optional bilateral CHEST <-> UA shoulder width on body_3_5hz (ALL 3 axes X, Y, Z)
    # Continuous weighting smoothly tapers standing roll-dominant torso bends and fast-yaw
    # centrifugal arm flare without dropping any axis or applying binary motion thresholds.
    sh_fits_35: dict[str, dict[str, Any]] = {}
    if (
        include_bilateral_width
        and "CHEST" in body.get("phi_rad", {})
        and _imu_usable("CHEST", body_b)
        and _imu_usable("L_UA", body_b)
        and _imu_usable("R_UA", body_b)
    ):
        band_used = "body_3_5hz" if "body_3_5hz" in copies else "arm_1_5hz"
        s_ch = _get_stream(band_used, "CHEST")
        psi = (
            float(body["psi_body0_rad"])
            + float(body["dy_rad"]["CHEST"])
            - float(body["phi_rad"]["CHEST"])
        )
        R_stand_ch = np.asarray(body["state_meta"]["R_stand"]["CHEST"], dtype=np.float64)
        lateral = np.array([math.cos(psi), 0.0, -math.sin(psi)], dtype=np.float64) @ R_stand_ch
        up_ch_local = np.array([0.0, 1.0, 0.0], dtype=np.float64) @ R_stand_ch
        fwd_ch_local = np.cross(lateral, up_ch_local)
        fwd_ch_local /= max(float(np.linalg.norm(fwd_ch_local)), 1e-12)

        R_ch_lin = s_ch["R_lin"]
        chest_x = R_ch_lin @ lateral
        chest_y = R_ch_lin @ up_ch_local
        chest_z = R_ch_lin @ fwd_ch_local
        w_ch_w = _compute_world_omega_from_so3_local(R_ch_lin, s_ch["chunk_ok"], dt)
        a_ch_w = _compute_world_alpha_from_omega_local(w_ch_w, s_ch["chunk_ok"], dt)
        r2d = 180.0 / math.pi
        wx_dps = np.sum(w_ch_w * chest_x, axis=1) * r2d
        wy_dps = np.sum(w_ch_w * chest_y, axis=1) * r2d
        wz_dps = np.sum(w_ch_w * chest_z, axis=1) * r2d
        ax_dps2 = np.sum(a_ch_w * chest_x, axis=1) * r2d
        ay_dps2 = np.sum(a_ch_w * chest_y, axis=1) * r2d
        az_dps2 = np.sum(a_ch_w * chest_z, axis=1) * r2d
        wx2 = wx_dps * wx_dps
        wy2 = wy_dps * wy_dps
        wz2 = wz_dps * wz_dps
        ax2 = ax_dps2 * ax_dps2
        ay2 = ay_dps2 * ay_dps2
        az2 = az_dps2 * az_dps2
        w_nrd_om = (wx2 + wy2 + _ROLL_EPS_DPS2) / (wx2 + wy2 + wz2 + _ROLL_EPS_DPS2)
        w_nrd_al = (ax2 + ay2 + _ROLL_ALPHA_EPS_DPS2) / (ax2 + ay2 + az2 + _ROLL_ALPHA_EPS_DPS2)
        w_nrd = np.minimum(w_nrd_om, w_nrd_al)
        w_cont = np.where(np.isfinite(w_nrd), np.clip(w_nrd, 0.0, 1.0), 0.0)
        wy_rps_ch = np.sum(w_ch_w * chest_y, axis=1)

        i0 = int(pipe["r5"]["stand_anchor"]["i0"])
        ch_obs_ok = np.asarray(masks_all["geom"]["CHEST"]["obs_ok"], dtype=bool)
        elev_lim = float(low_elev_deg) if float(low_elev_deg) > 0.0 else _DEFAULT_LOW_ELEV_DEG

        pts: dict[str, float] = {}
        vars_v: dict[str, float] = {}
        supports: dict[str, float] = {}
        snrs: dict[str, tuple[float, float]] = {}
        yaws_info: dict[str, list[float]] = {}
        n_frames: dict[str, int] = {"L": 0, "R": 0}
        n_effs: dict[str, float] = {"L": 0.0, "R": 0.0}
        masks_lt40: dict[str, np.ndarray] = {}
        ua_streams: dict[str, dict[str, Any]] = {}
        R_ua_gs: dict[str, np.ndarray] = {}
        ua_stand_idxs: dict[str, int] = {}
        ua_obs_oks: dict[str, np.ndarray] = {}
        all_ok = True

        for side in ("L", "R"):
            ua_slot = f"{side}_UA"
            s_ua = _get_stream(band_used, ua_slot)
            v = s_ch["v"] & s_ua["v"]
            if mask_arm_r10_in_bilat and segment_mask is not None and f"ARM_{side}" in segment_mask:
                sm_a = np.asarray(segment_mask[f"ARM_{side}"], dtype=bool)
                if sm_a.shape == v.shape:
                    v &= sm_a
            stand_ok = np.asarray(masks_all["geom"][ua_slot]["obs_ok"], dtype=bool)
            seen = np.flatnonzero(stand_ok)
            if seen.size == 0:
                all_ok = False
                continue
            stand_idx = int(seen[int(np.argmin(np.abs(seen - i0)))])
            R_ua_g = np.asarray(geom[ua_slot]["R_so3"], dtype=np.float64)
            up_all = R_ua_g @ R_ua_g[stand_idx, 1, :]
            elev_deg = np.degrees(np.arccos(np.clip(up_all[:, 1], -1.0, 1.0)))
            v_lt40 = v & np.isfinite(elev_deg) & (elev_deg < elev_lim) & ch_obs_ok & stand_ok
            n_frames[side] = int(np.sum(v_lt40))
            if n_frames[side] * dt < 7.0 * correlation_s:
                all_ok = False
                continue

            # Chest-yaw support fraction (|omega_ch_y| > 0.05 rad/s)
            if support_on_all_valid:
                sup_mask = v & ch_obs_ok & stand_ok
                tot_v = int(np.sum(sup_mask))
                if tot_v > 0:
                    w_ch_g = _compute_world_omega_from_so3_local(
                        np.asarray(geom["CHEST"]["R_so3"], dtype=np.float64),
                        np.asarray(geom["CHEST"]["chunk_ok"], dtype=bool),
                        dt,
                    )
                    ax_lat = np.sum(w_ch_g * (np.asarray(geom["CHEST"]["R_so3"], dtype=np.float64) @ up_ch_local), axis=1)
                    num = float(np.sum(np.abs(ax_lat[v_lt40]) > 0.05))
                    den = max(float(np.sum(np.abs(ax_lat[sup_mask]) > 0.05)), 1.0)
                    supports[side] = float(np.clip(num / den, 0.05, 1.0))
                else:
                    supports[side] = 0.0
            else:
                supports[side] = 1.0

            fit_s = _solve_shared_uv_blockyaw_bcls(
                s_ua["K"][v_lt40], s_ua["a"][v_lt40],
                s_ch["K"][v_lt40], s_ch["a"][v_lt40],
                t[v_lt40], dt,
                s_ua["Sig"], s_ch["Sig"],
                block_s=block_s, corr_s=correlation_s,
                weights=w_cont[v_lt40],
            )
            if fit_s is None:
                all_ok = False
                continue
            sh_fits_35[side] = fit_s
            masks_lt40[side] = v_lt40
            ua_streams[side] = s_ua
            R_ua_gs[side] = R_ua_g
            ua_stand_idxs[side] = stand_idx
            ua_obs_oks[side] = stand_ok
            pts[side] = float(lateral @ fit_s["v"])
            vars_v[side] = float(lateral @ fit_s["cov"][3:6, 3:6] @ lateral)
            snrs[side] = (float(fit_s["snr_a"]), float(fit_s["snr_b"]))
            yaws_info[side] = [round(float(np.degrees(y)), 2) for y in fit_s["yaws_b"]]
            n_effs[side] = float(fit_s["n_eff"])

        if all_ok and "L" in pts and "R" in pts:
            # Joint mirror-invariant 13x13 full-3D BCLS adding symmetric c_cf * wy^2 * chest_x
            # (eliminates fast-yaw radial compliance / flare bias with zero cutoff and zero dropped axes).
            cf13 = _solve_bilat_cf_bcls_13(
                s_ch, ua_streams["L"], ua_streams["R"],
                masks_lt40["L"], masks_lt40["R"],
                w_cont, wy_rps_ch, chest_x,
                sh_fits_35["L"], sh_fits_35["R"],
                lateral, dt, correlation_s,
            )
            if cf13 is not None:
                v_L_use = cf13["v_L"]
                v_R_use = cf13["v_R"]
                v_sum = cf13["var_w_m2"]
                sh_fits_35["L"]["u"] = cf13["u_L"]
                sh_fits_35["L"]["v"] = cf13["v_L"]
                sh_fits_35["L"]["cov"][:3, :3] = cf13["cov_u_L"]
                sh_fits_35["R"]["u"] = cf13["u_R"]
                sh_fits_35["R"]["v"] = cf13["v_R"]
                sh_fits_35["R"]["cov"][:3, :3] = cf13["cov_u_R"]
            else:
                v_L_use = sh_fits_35["L"]["v"]
                v_R_use = sh_fits_35["R"]["v"]
                v_sum = vars_v["L"] + vars_v["R"]
            dv = v_R_use - v_L_use
            w_m = float(lateral @ dv)
            dv_norm_m = float(np.linalg.norm(dv))
            sup_min = min(supports["L"], supports["R"])
            if (
                sup_min > 0.0
                and (_WIDTH_MIN_M <= w_m <= _WIDTH_MAX_M)
                and math.isfinite(v_sum)
                and v_sum > 1e-12
            ):
                raw_std_m = math.sqrt(v_sum)
                # Honest propagated uncertainty + systematic floor (soft weighting in R9!)
                w_std_m = float(math.hypot(raw_std_m / sup_min, float(sigma_floor_m)))
                # 5-deg chest yaw sensitivity diagnostic
                c5 = math.cos(math.radians(5.0))
                s5 = math.sin(math.radians(5.0))
                dv_z = float(fwd_ch_local @ dv)
                yaw5_cm = abs((c5 * w_m + s5 * dv_z) - w_m) * 100.0
                result["bilateral_width"] = {
                    "width_m": float(w_m),
                    "width_std_m": float(w_std_m),
                    "raw_std_m": float(raw_std_m),
                    "dv_norm_m": float(dv_norm_m),
                    "yaw_5deg_delta_cm": round(float(yaw5_cm), 3),
                    "support": float(sup_min),
                    "support_L": float(supports["L"]),
                    "support_R": float(supports["R"]),
                    "snr_L": snrs["L"],
                    "snr_R": snrs["R"],
                    "yaws_b_deg": yaws_info,
                    "n_frames_lt40": [int(n_frames["L"]), int(n_frames["R"])],
                    "n_eff_lt40": [round(float(n_effs["L"]), 1), round(float(n_effs["R"]), 1)],
                    "used_lt40": True,
                    "sig_w_ch_ua_m": float(w_std_m),
                    "source_3d": f"chest_ua_3d_{band_used}",
                    "band": band_used,
                    "v_L_m": v_L_use.tolist(),
                    "v_R_m": v_R_use.tolist(),
                    "c_cf_cm": round(float(cf13["c_cf_m"]) * 100.0, 3) if cf13 is not None else 0.0,
                    "c_cf_std_cm": round(float(cf13["c_cf_std_m"]) * 100.0, 3) if cf13 is not None else 0.0,
                    "corr_w_ccf": round(float(cf13["corr_w_ccf"]), 3) if cf13 is not None else 0.0,
                    "cond_13_scaled": round(float(cf13["cond_scaled"]), 2) if cf13 is not None else 0.0,
                    "cf_joint_13": bool(cf13 is not None),
                }

            # Matched-filter full-3D body_3_5hz bilateral S-curve BCLS (smooth 1 - cos(elev_ch),
            # all valid elevations active, zero OLS fallback). Leaves sh_fits_35 / bilateral_width /
            # l_ua_obs strictly on the low-elev 13x13 / 12x12 BCLS baseline.
            R_ch_g = np.asarray(geom["CHEST"]["R_so3"], dtype=np.float64)
            sc_obs = _solve_bilat_scurve_bcls_17(
                band_used,
                t,
                dt,
                correlation_s,
                s_ch,
                ua_streams,
                R_ch_g,
                R_ua_gs,
                ua_stand_idxs,
                ch_obs_ok,
                ua_obs_oks,
                lateral,
                up_ch_local,
                fwd_ch_local,
                chest_x,
                w_cont,
                wy_rps_ch,
                masks_lt40,
                sh_fits_35["L"],
                sh_fits_35["R"],
            )
            result["scurve_obs"] = sc_obs

    # 3. Pure IMU-IMU upper-arm length l_ua = ||u_ua_sh - u_ua_el|| (zero optical, zero w_sh!)
    if sh_fits_35:
        band_used = "body_3_5hz" if "body_3_5hz" in copies else "arm_1_5hz"
        i0 = int(pipe["r5"]["stand_anchor"]["i0"])
        for side in ("L", "R"):
            if side not in sh_fits_35:
                continue
            ua_slot = f"{side}_UA"
            ctrl_slot = f"{side}_CTRL"
            u_el = None
            cov_el = None
            el_band = None
            el_snr = None
            if _imu_usable(ua_slot, body_b) and ctrl_slot in body_b:
                s_ua_35 = _get_stream(band_used, ua_slot)
                s_ct_35 = _get_stream(band_used, ctrl_slot)
                keep_35 = s_ua_35["v"] & s_ct_35["v"]
                if segment_mask is not None and f"ARM_{side}" in segment_mask:
                    sm_a = np.asarray(segment_mask[f"ARM_{side}"], dtype=bool)
                    if sm_a.shape == keep_35.shape:
                        keep_35 &= sm_a
                if ctrl_fault_mask is not None and ctrl_slot in ctrl_fault_mask:
                    cf_m = np.asarray(ctrl_fault_mask[ctrl_slot], dtype=bool)
                    if cf_m.shape == keep_35.shape:
                        keep_35 &= cf_m
                if int(np.sum(keep_35)) * dt >= 7.0 * correlation_s:
                    fit_el_35 = _solve_shared_uv_blockyaw_bcls(
                        s_ua_35["K"][keep_35], s_ua_35["a"][keep_35],
                        s_ct_35["K"][keep_35], s_ct_35["a"][keep_35],
                        t[keep_35], dt,
                        s_ua_35["Sig"], s_ct_35["Sig"],
                        block_s=block_s, corr_s=correlation_s,
                    )
                    if fit_el_35 is not None:
                        u_el = fit_el_35["u"]
                        cov_el = fit_el_35["cov"][:3, :3]
                        el_band = band_used
                        el_snr = (float(fit_el_35["snr_a"]), float(fit_el_35["snr_b"]))
            if u_el is None and isinstance(result.get(side), dict):
                u_el = result[side].get("u_ua")
                cov_el = result[side].get("cov_u")
                el_band = "arm_1_5hz"
                el_snr = (float(result[side]["snr_u"]), float(result[side]["snr_v"]))
            if u_el is None or cov_el is None:
                continue

            u_sh = np.asarray(sh_fits_35[side]["u"], dtype=np.float64)
            cov_sh = np.asarray(sh_fits_35[side]["cov"][:3, :3], dtype=np.float64)
            l_vec = u_sh - np.asarray(u_el, dtype=np.float64)
            l_m = float(np.linalg.norm(l_vec))
            if not (math.isfinite(l_m) and _L_UA_MIN_M <= l_m <= _L_UA_MAX_M):
                continue
            dhat = l_vec / max(l_m, 1e-9)
            l_var = float(dhat @ (cov_sh + np.asarray(cov_el, dtype=np.float64)) @ dhat)
            if not (math.isfinite(l_var) and l_var >= 0.0):
                continue
            l_std_m = float(math.hypot(math.sqrt(l_var), float(sigma_floor_m)))
            stand_ok = np.asarray(masks_all["geom"][ua_slot]["obs_ok"], dtype=bool)
            seen = np.flatnonzero(stand_ok)
            l_axial_m = float("nan")
            if seen.size > 0:
                sidx = int(seen[int(np.argmin(np.abs(seen - i0)))])
                y_local = np.asarray(geom[ua_slot]["R_so3"][sidx, 1, :], dtype=np.float64)
                l_axial_m = float(np.dot(l_vec, y_local))
            result["l_ua_obs"][side] = {
                "l_ua_m": float(l_m),
                "l_ua_std_m": float(l_std_m),
                "l_ua_raw_std_m": float(math.sqrt(l_var)),
                "l_axial_m": float(l_axial_m),
                "sh_band": band_used,
                "el_band": el_band,
                "el_snr": el_snr,
            }

    if (
        result["L"] is None
        and result["R"] is None
        and result["bilateral_width"] is None
        and result["scurve_obs"] is None
        and not result["l_ua_obs"]
    ):
        return None
    return result
