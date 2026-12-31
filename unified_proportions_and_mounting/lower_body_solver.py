"""Locked Stage 0-5 Decoupled Lower-Body Solver (isolated v4.1 prototype).

Pure ASCII with plain hyphens -. Always uses ankle terminology.
Standalone module importing only r3_filter_bank.
Fixed untouchable knees come from knee_solver.py (10 Hz paired ball-joint).
Full 3D XYZ everywhere (zero dropped axes).
Zero priors, zero clamps, zero magic body scalers, zero subject tailoring.

Frame convention (right-handed Y-up RUB, +X right, +Y up, -Z forward):
  Ry(psi) = [[cos(psi), 0, sin(psi)], [0, 1, 0], [-sin(psi), 0, cos(psi)]]
  M_s = B_s.T maps board-frame vectors -> anatomical/body-frame vectors:
    v_anat = M_s @ v_board,   v_board = M_s.T @ v_anat = B_s @ v_anat
  World-Y yaw alignment from sensor s raw frame into reference r raw frame:
    R_s_in_r(t) = Ry(dphi_s) @ R_s_raw(t)
    a_s_in_r(t) = Ry(dphi_s) @ a_s_raw(t)
  Rigid-body joint equation:
    p_joint = p_s + R_s @ u_s_board
    v_joint = v_s + R_s' @ u_s_board
    a_joint = a_s + R_s'' @ u_s_board
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from r3_filter_bank import _apply_sos_chunked, _build_band_sos, d2_uniform_chunked

SLOTS_5 = ("HIP", "L_TH", "R_TH", "L_SH", "R_SH")
MIN_RUN_SAMPLES = 20
DEFAULT_VEL_CHUNK_S = 1.5

# Linear-algebra observability thresholds (rank/conditioning/excitation only)
OBS_MAX_COND = 1.0e4
OBS_MIN_SV_NORM = 1.0e-5
OBS_MIN_DRIVE_MPS = 1.0e-3
OBS_MIN_DRIVE_MPS2 = 1.0e-3
OBS_MIN_BEND_SV12 = 1.5

BAND_SPECS: dict[str, tuple[str, float]] = {
    "10hz": ("svf4", 10.0),
    "strap_4_2hz": ("butter2x2", 4.2),
    "body_3_5hz": ("svf4", 3.5),
}


# ---------------------------------------------------------------------------
# Self-contained rotation & angle helpers (matching R8 / viewer conventions)
# ---------------------------------------------------------------------------

def ry(psi: float) -> np.ndarray:
    c, s = float(np.cos(psi)), float(np.sin(psi))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def ry_batch(psi: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Apply Ry(psi[t]) to vector/matrix array v[t, ...] where axis 1 is XYZ."""
    c = np.cos(psi)
    s = np.sin(psi)
    out = np.empty_like(v)
    if v.ndim == 2:
        out[:, 0] = c * v[:, 0] + s * v[:, 2]
        out[:, 1] = v[:, 1]
        out[:, 2] = -s * v[:, 0] + c * v[:, 2]
    elif v.ndim == 3:
        out[:, 0, :] = c[:, None] * v[:, 0, :] + s[:, None] * v[:, 2, :]
        out[:, 1, :] = v[:, 1, :]
        out[:, 2, :] = -s[:, None] * v[:, 0, :] + c[:, None] * v[:, 2, :]
    else:
        raise ValueError(f"Unexpected ndim={v.ndim}")
    return out


def wrap_rad(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def wrap_deg(a: float) -> float:
    return float((a + 180.0) % 360.0 - 180.0)


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    fv = float(v)
    return fv if np.isfinite(fv) else None


def _seg_ok(segment_mask: dict[str, np.ndarray] | None, key: str, n: int) -> np.ndarray:
    if not segment_mask or key not in segment_mask:
        return np.ones(n, dtype=bool)
    arr = np.asarray(segment_mask[key], dtype=bool)
    if arr.shape != (n,):
        return np.ones(n, dtype=bool)
    return arr


# ---------------------------------------------------------------------------
# Differentiation, segmentation, and detrending helpers
# ---------------------------------------------------------------------------

def d1_uniform_chunked(arr: np.ndarray, chunk_ok: np.ndarray, dt: float) -> np.ndarray:
    """Central first difference inside contiguous chunk_ok runs."""
    out = np.full_like(arr, np.nan, dtype=np.float64)
    n = len(arr)
    if n < 3:
        return out
    ok = np.asarray(chunk_ok, dtype=bool)
    mid = ok[1:-1] & ok[:-2] & ok[2:]
    out[1:-1][mid] = (arr[2:][mid] - arr[:-2][mid]) / (2.0 * dt)
    return out


def d2_uniform_strict(arr: np.ndarray, chunk_ok: np.ndarray, dt: float) -> np.ndarray:
    """4th-order central second difference strictly inside contiguous chunk_ok runs."""
    out = np.full_like(arr, np.nan, dtype=np.float64)
    n = len(arr)
    if n < 5:
        return out
    ok = np.asarray(chunk_ok, dtype=bool)
    mid = ok[2:-2] & ok[1:-3] & ok[:-4] & ok[3:-1] & ok[4:]
    inv_12dt2 = 1.0 / (12.0 * dt * dt)
    out[2:-2][mid] = (
        -arr[4:][mid]
        + 16.0 * arr[3:-1][mid]
        - 30.0 * arr[2:-2][mid]
        + 16.0 * arr[1:-3][mid]
        - arr[:-4][mid]
    ) * inv_12dt2
    return out


def omega_world_cd(R_w: np.ndarray, ok: np.ndarray, dt: float) -> np.ndarray:
    """Central-difference world-frame angular velocity from SO(3) matrices."""
    n = len(R_w)
    w = np.full((n, 3), np.nan, dtype=np.float64)
    if n < 3:
        return w
    ok_b = np.asarray(ok, dtype=bool) & np.all(np.isfinite(R_w), axis=(1, 2))
    idx = np.flatnonzero(ok_b[1:-1] & ok_b[:-2] & ok_b[2:]) + 1
    if len(idx) > 0:
        dR = np.einsum("tij,tkj->tik", R_w[idx + 1], R_w[idx - 1])
        w[idx] = Rotation.from_matrix(dR).as_rotvec() / (2.0 * dt)
    return w


def contiguous_runs(mask: np.ndarray, min_len: int = 1, merge_gap: int = 0) -> list[tuple[int, int]]:
    """Return [start, end) contiguous True runs with optional gap merging."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    runs: list[list[int]] = [[int(idx[0]), int(idx[0]) + 1]]
    for k in idx[1:]:
        kk = int(k)
        if kk <= runs[-1][1] + merge_gap:
            runs[-1][1] = kk + 1
        else:
            runs.append([kk, kk + 1])
    return [(a, b) for a, b in runs if (b - a) >= min_len]


def detrend_segment(arr: np.ndarray, dt: float, mode: str = "lin") -> np.ndarray:
    """Detrend segment along axis 0: 'c0' (mean) or 'lin' (c0 + c1*t)."""
    n = arr.shape[0]
    flat = arr.reshape(n, -1)
    if mode == "c0":
        out = flat - np.mean(flat, axis=0, keepdims=True)
    elif mode == "lin":
        t = np.arange(n, dtype=np.float64) * dt
        t = t - float(np.mean(t))
        A = np.column_stack((np.ones(n, dtype=np.float64), t))
        coef, _, _, _ = np.linalg.lstsq(A, flat, rcond=None)
        out = flat - A @ coef
    else:
        raise ValueError(f"Unknown detrend mode: {mode}")
    return out.reshape(arr.shape)


def mad_scale(r_norm: np.ndarray) -> float:
    m = float(np.median(r_norm))
    return max(1.4826 * m, 1e-12)


def _build_chunk_slices(
    mask: np.ndarray,
    dt: float,
    chunk_s: float | None = DEFAULT_VEL_CHUNK_S,
    min_len: int = MIN_RUN_SAMPLES,
) -> list[tuple[int, int]]:
    if chunk_s is None:
        return contiguous_runs(mask, min_len=min_len, merge_gap=0)
    ch_len = max(min_len, int(round(chunk_s / dt)))
    min_tail = max(min_len, ch_len // 2)
    out: list[tuple[int, int]] = []
    for a0, b0 in contiguous_runs(mask, min_len=min_tail, merge_gap=0):
        pos = a0
        while pos < b0:
            rem = b0 - pos
            if rem < min_tail:
                break
            end = pos + ch_len if rem >= ch_len + min_tail else b0
            out.append((pos, end))
            pos = end
    return out


def _integrate_and_detrend(
    R1: np.ndarray,
    a: np.ndarray,
    slices: list[tuple[int, int]],
    dt: float,
    detrend_mode: str = "lin",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    R1_l, V_l, idx_l, seg_l = [], [], [], []
    for seg_i, (s, e) in enumerate(slices):
        v_raw = cumulative_trapezoid(a[s:e], dx=dt, axis=0, initial=0.0)
        R1_l.append(detrend_segment(R1[s:e], dt, detrend_mode))
        V_l.append(detrend_segment(v_raw, dt, detrend_mode))
        idx_l.append(np.arange(s, e, dtype=np.int64))
        seg_l.append(np.full(e - s, seg_i, dtype=np.int64))
    return (
        np.concatenate(R1_l, axis=0),
        np.concatenate(V_l, axis=0),
        np.concatenate(idx_l, axis=0),
        np.concatenate(seg_l, axis=0),
    )


# ---------------------------------------------------------------------------
# Filter bank & robust 3D linear / ball-joint solvers
# ---------------------------------------------------------------------------

def filter_sensor_stream(
    R_raw: np.ndarray,
    a_raw: np.ndarray,
    chunk_ok: np.ndarray,
    ok_mask: np.ndarray,
    dt: float,
    band: str,
    *,
    R_so3: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Filter one sensor's unprojected R_lin and lin_acc identically via r3_filter_bank."""
    ck = np.asarray(chunk_ok, dtype=bool)
    ok_b = np.asarray(ok_mask, dtype=bool)
    kind, fc_hz = BAND_SPECS[band]
    sos = _build_band_sos(kind, fc_hz, 1.0 / dt)
    x = np.column_stack(
        (np.asarray(R_raw, dtype=np.float64).reshape(-1, 9), np.asarray(a_raw, dtype=np.float64))
    )
    f = _apply_sos_chunked(x, ck, sos, fc_hz)
    R_lin = f[:, :9].reshape(-1, 3, 3)
    a = f[:, 9:12]
    R1 = d1_uniform_chunked(R_lin, ck, dt)
    R2 = d2_uniform_strict(R_lin, ck, dt)
    R_rot = R_lin if R_so3 is None else np.asarray(R_so3, dtype=np.float64)
    ok = (
        ok_b
        & np.all(np.isfinite(R_lin), axis=(1, 2))
        & np.all(np.isfinite(R1), axis=(1, 2))
        & np.all(np.isfinite(R2), axis=(1, 2))
        & np.all(np.isfinite(a), axis=1)
    )
    return {"R_lin": R_lin, "R_so3": R_rot, "R1": R1, "R2": R2, "a": a, "ok": ok, "chunk_ok": ck}


def extract_band_from_pipe(pipe: dict[str, Any], slot: str, band: str) -> dict[str, np.ndarray]:
    """Extract a single slot's band-filtered signals cleanly from a pipe dict."""
    dt = float(pipe["r6"]["dt_s"])
    g = pipe["copies"]["geom"][slot]
    ck = np.asarray(g["chunk_ok"], dtype=bool)
    obs_m = np.asarray(g["observed_mask"], dtype=bool)
    if band == "10hz":
        out_10 = filter_sensor_stream(
            np.asarray(g["R_lin"], dtype=np.float64),
            np.asarray(g["lin_acc"], dtype=np.float64),
            ck,
            obs_m & np.asarray(g["deriv_observed_mask"], bool),
            dt,
            "10hz",
            R_so3=np.asarray(g["R_so3"], dtype=np.float64),
        )
        out_10["observed_mask"] = obs_m
        return out_10
    d = pipe["copies"][band][slot]
    R_lin = np.asarray(d["R_lin"], dtype=np.float64)
    a = np.asarray(d["lin_acc"], dtype=np.float64)
    R_so3 = np.asarray(g["R_so3"], dtype=np.float64)
    ok_raw = np.asarray(pipe["r6"]["band_masks"]["masks"][band][slot]["deriv_ok"], bool)
    R1 = d1_uniform_chunked(R_lin, ck, dt)
    R2 = d2_uniform_strict(R_lin, ck, dt)
    ok = (
        ok_raw
        & np.all(np.isfinite(R_lin), axis=(1, 2))
        & np.all(np.isfinite(R1), axis=(1, 2))
        & np.all(np.isfinite(R2), axis=(1, 2))
        & np.all(np.isfinite(a), axis=1)
    )
    return {
        "R_lin": R_lin,
        "R_so3": R_so3,
        "R1": R1,
        "R2": R2,
        "a": a,
        "ok": ok,
        "chunk_ok": ck,
        "observed_mask": obs_m,
    }


def compute_alignment_metrics(meas_y: np.ndarray, fit_y: np.ndarray) -> dict[str, Any]:
    """Compute full 3D XYZ point-cloud alignment stats (target: slope=1, R^2=1, r=1, rms=0)."""
    n = int(len(meas_y))
    if n < 5 or meas_y.shape != fit_y.shape:
        return {"available": False, "n": n}
    res = meas_y - fit_y
    rms_res = float(np.sqrt(np.mean(np.sum(res * res, axis=1))))
    rms_obs = float(np.sqrt(np.mean(np.sum(meas_y * meas_y, axis=1))))
    rms_fit = float(np.sqrt(np.mean(np.sum(fit_y * fit_y, axis=1))))
    yc = meas_y - np.mean(meas_y, axis=0, keepdims=True)
    fc = fit_y - np.mean(fit_y, axis=0, keepdims=True)
    ss_tot = float(np.sum(yc * yc))
    ss_fit = float(np.sum(fc * fc))
    ss_res = float(np.sum(res * res))
    r2_tot = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-30 else None
    corr_3d = (
        float(np.sum(yc * fc) / np.sqrt(ss_tot * ss_fit))
        if (ss_tot > 1e-30 and ss_fit > 1e-30)
        else None
    )
    ff = float(np.sum(fit_y * fit_y))
    slope_3d = float(np.sum(meas_y * fit_y) / ff) if ff > 1e-30 else None
    return {
        "available": True,
        "n": n,
        "rms_obs": rms_obs,
        "rms_fit": rms_fit,
        "rms_res": rms_res,
        "r2_total": r2_tot,
        "corr_3d": corr_3d,
        "slope_3d": slope_3d,
    }


def solve_linear_3d_ols(A_t: np.ndarray, b_t: np.ndarray) -> dict[str, Any]:
    """Solve A_t[t, 3, d] @ x = b_t[t, 3] in full 3D XYZ via OLS."""
    n, _, d = A_t.shape
    A = A_t.reshape(-1, d)
    b = b_t.ravel()
    x, _, rank, sv = np.linalg.lstsq(A, b, rcond=None)
    fit = np.einsum("tij,j->ti", A_t, x)
    res = b_t - fit
    rn = np.linalg.norm(res, axis=1)
    cond = float(sv[0] / sv[-1]) if (len(sv) > 0 and sv[-1] > 1e-15) else float("inf")
    return {
        "x": x,
        "fit": fit,
        "rms": float(np.sqrt(np.mean(rn * rn))),
        "median": float(np.median(rn)),
        "p95": float(np.percentile(rn, 95)),
        "rank": int(rank),
        "sv_norm": [float(v / np.sqrt(n)) for v in sv],
        "cond": cond,
        "alignment": compute_alignment_metrics(b_t, fit),
    }


def solve_linear_3d_cauchy(
    A_t: np.ndarray,
    b_t: np.ndarray,
    max_iter: int = 50,
    tol: float = 1e-12,
    *,
    scale_mode: str = "mad",
    fixed_scale: float | None = None,
) -> dict[str, Any]:
    """Solve A_t[t, 3, d] @ x = b_t[t, 3] in full 3D XYZ via scale-invariant Cauchy IRLS."""
    n, _, d = A_t.shape
    ols = solve_linear_3d_ols(A_t, b_t)
    x = ols["x"].copy()

    drive_norm = np.linalg.norm(A_t.reshape(n, -1), axis=1)
    q75 = float(np.quantile(drive_norm, 0.75))
    active_m = drive_norm >= q75
    n_active_q75 = int(np.sum(active_m))
    rn0 = np.linalg.norm(np.einsum("tij,j->ti", A_t, x) - b_t, axis=1)
    if n_active_q75 >= 20:
        active_q75_scale = max(1.4826 * float(np.median(rn0[active_m])), 1e-9)
    else:
        active_q75_scale = max(1.4826 * float(np.median(rn0)), 1e-9)

    if fixed_scale is not None:
        s = max(float(fixed_scale), 1e-9)
        fix_s = True
    elif scale_mode == "active_q75_mad":
        s = active_q75_scale
        fix_s = True
    elif scale_mode == "mad":
        s = 1.0
        fix_s = False
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    for _ in range(max_iter):
        r = np.einsum("tij,j->ti", A_t, x) - b_t
        rn = np.linalg.norm(r, axis=1)
        if not fix_s:
            s = mad_scale(rn)
        w = 1.0 / (1.0 + (rn / s) ** 2)
        sw = np.sqrt(w)
        Aw = (A_t * sw[:, None, None]).reshape(-1, d)
        bw = (b_t * sw[:, None]).ravel()
        x_new, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None)
        if np.linalg.norm(x_new - x) < tol * max(1.0, float(np.linalg.norm(x))):
            x = x_new
            break
        x = x_new
    fit = np.einsum("tij,j->ti", A_t, x)
    res = b_t - fit
    rn = np.linalg.norm(res, axis=1)
    return {
        "x": x,
        "fit": fit,
        "f_scale": float(s),
        "scale_mode": scale_mode,
        "active_q75_scale": float(active_q75_scale),
        "n_active_q75": n_active_q75,
        "rms": float(np.sqrt(np.mean(rn * rn))),
        "median": float(np.median(rn)),
        "p95": float(np.percentile(rn, 95)),
        "rank": ols["rank"],
        "cond": ols["cond"],
        "sv_norm": ols["sv_norm"],
        "inlier_frac": float(np.mean(rn <= 3.0 * s)),
        "gt_3scale_pct": float(100.0 * np.mean(rn > 3.0 * s)),
        "alignment": compute_alignment_metrics(b_t, fit),
    }


def solve_ball_joint_3d(
    a_p: np.ndarray,
    K_p: np.ndarray,
    a_c: np.ndarray,
    K_c: np.ndarray,
    *,
    dphi_init: float = 0.0,
    loss: str = "cauchy",
    n_seed: int = 24,
) -> dict[str, Any]:
    """Mount-independent 3D ball-joint solver with global dphi seed over [-pi, pi).

    Solves:
      a_p + K_p @ u_p = Ry(dphi) @ (a_c + K_c @ u_c)
    ZERO symmetry assumptions on u_p or u_c, ZERO priors, ZERO clamps.
    """
    n = int(len(a_p))
    if n < MIN_RUN_SAMPLES:
        return {"available": False, "n": n, "reason": "insufficient_samples"}

    def _lin_ls(psi: float) -> tuple[np.ndarray, float, int, np.ndarray]:
        R = ry(psi)
        A = np.concatenate((K_p, -np.einsum("ij,tjk->tik", R, K_c)), axis=2).reshape(-1, 6)
        b = (a_c @ R.T - a_p).ravel()
        u, _, rank, sv = np.linalg.lstsq(A, b, rcond=None)
        e = A @ u - b
        return u, float(np.dot(e, e)), int(rank), sv

    cands = list(np.linspace(-np.pi, np.pi, n_seed, endpoint=False)) + [float(dphi_init)]
    best = (float("inf"), float(dphi_init), np.zeros(6, dtype=np.float64), 0, np.ones(6))
    for psi in cands:
        u_c, ss, rk_c, sv_c = _lin_ls(float(psi))
        if np.isfinite(ss) and np.all(np.isfinite(u_c)) and ss < best[0]:
            best = (ss, float(psi), u_c, rk_c, sv_c)

    if not np.isfinite(best[0]):
        return {"available": False, "n": n, "reason": "singular_seed"}

    def _res7(p: np.ndarray) -> np.ndarray:
        R = ry(float(p[6]))
        return ((a_p + K_p @ p[:3]) - ((a_c + K_c @ p[3:6]) @ R.T)).ravel()

    p0 = np.r_[best[2], best[1]]
    if loss == "linear":
        sol = least_squares(_res7, p0, method="lm", xtol=1e-13, ftol=1e-13, gtol=1e-13)
        f_scale = None
    elif loss == "cauchy":
        r0 = _res7(p0).reshape(-1, 3)
        f_scale = mad_scale(np.linalg.norm(r0, axis=1))
        sol = least_squares(
            _res7, p0, loss="cauchy", f_scale=f_scale, xtol=1e-13, ftol=1e-13, gtol=1e-13
        )
        r1 = _res7(sol.x).reshape(-1, 3)
        f_scale_2 = mad_scale(np.linalg.norm(r1, axis=1))
        if f_scale_2 < 0.5 * f_scale and f_scale_2 > 1e-13:
            f_scale = f_scale_2
            sol = least_squares(
                _res7, sol.x, loss="cauchy", f_scale=f_scale, xtol=1e-13, ftol=1e-13, gtol=1e-13
            )
    else:
        raise ValueError(f"Unknown loss: {loss}")

    if not np.all(np.isfinite(sol.x)):
        return {"available": False, "n": n, "reason": "nonfinite_solution"}

    u_p = sol.x[:3].copy()
    u_c = sol.x[3:6].copy()
    dphi = wrap_rad(float(sol.x[6]))
    _, _, rank, sv = _lin_ls(dphi)

    R = ry(dphi)
    meas_y = (a_c + np.einsum("tij,j->ti", K_c, u_c)) @ R.T - a_p
    fit_y = np.einsum("tij,j->ti", K_p, u_p)
    res = meas_y - fit_y
    rn = np.linalg.norm(res, axis=1)
    cond = float(sv[0] / sv[-1]) if (len(sv) > 0 and sv[-1] > 1e-15) else float("inf")
    return {
        "available": True,
        "loss": loss,
        "n": n,
        "rank": rank,
        "u_p": u_p,
        "u_c": u_c,
        "dphi_rad": dphi,
        "dphi_deg": float(np.degrees(dphi)),
        "f_scale": _safe_float(f_scale),
        "rms": float(np.sqrt(np.mean(rn * rn))),
        "median": float(np.median(rn)),
        "p95": float(np.percentile(rn, 95)),
        "cond": cond,
        "sv_norm": [float(v / np.sqrt(n)) for v in sv],
        "alignment": compute_alignment_metrics(meas_y, fit_y),
    }


# ---------------------------------------------------------------------------
# Auto regime detection (uniform across all upright clips)
# ---------------------------------------------------------------------------

def detect_regimes(pipe: dict[str, Any], dt: float) -> dict[str, Any]:
    """Detect Stand, Bend1, Bend_all, Walk, Planted_bend L/R, Dynamic, Turn, Straight."""
    r5 = pipe["r5"]
    t = np.asarray(pipe["t_grid_s"], dtype=np.float64)
    g = pipe["copies"]["geom"]
    n = len(t)
    if "HIP" not in g:
        z = np.zeros(n, dtype=bool)
        return {
            "stand_m": z, "bend1_m": z, "bend_all_m": z, "bend_clean_m": z,
            "walk_m": z, "dynamic_m": z, "turn_m": z, "straight_m": z,
            "turn_thr_dps": 0.0, "planted_bend_L": z, "planted_bend_R": z,
        }

    R_hip = np.asarray(g["HIP"]["R_so3"], dtype=np.float64)
    ok_hip = np.asarray(g["HIP"]["observed_mask"], bool) & np.all(np.isfinite(R_hip), axis=(1, 2))

    sa_clean = r5.get("stand_anchor_clean") or r5.get("stand_anchor") or {"i0": 0}
    qs_all = (np.asarray(r5.get("quiet_stand_clean_w", r5.get("quiet_stand_w", np.zeros(n)))) > 0.5) & ok_hip
    i0 = int(np.clip(int(sa_clean.get("i0", 0)), 0, max(0, n - 1)))
    stand_runs = contiguous_runs(qs_all, min_len=20, merge_gap=5)
    stand_m = np.zeros(n, dtype=bool)
    picked_sr = next(((a0, b0) for a0, b0 in stand_runs if a0 <= i0 < b0), None)
    if picked_sr is not None:
        stand_m[picked_sr[0] : picked_sr[1]] = True
    elif np.sum(qs_all) >= 20:
        stand_m = qs_all.copy()
    else:
        lo, hi = max(0, i0 - 50), min(n, i0 + 50)
        stand_m[lo:hi] = ok_hip[lo:hi]

    walk_m = (np.asarray(r5["walk_swing_w"]) > 0.5) | (np.asarray(r5["walk_motion_w"]) > 0.5)
    bend_all_m = (np.asarray(r5["bend_exc_w"]) > 0.5) & (~walk_m)
    bend_clean_m = (np.asarray(r5["bend_exc_clean_w"]) > 0.5) & (~walk_m)
    bend_runs = contiguous_runs(bend_clean_m, min_len=150, merge_gap=50)
    if not bend_runs:
        bend_runs = contiguous_runs(bend_clean_m, min_len=50, merge_gap=50)

    w_hip = omega_world_cd(R_hip, ok_hip, dt)
    ms_h = stand_m & ok_hip
    R_h0 = Rotation.from_matrix(R_hip[ms_h]).mean().as_matrix() if int(np.sum(ms_h)) >= 1 else np.eye(3)

    ep_info = []
    for ei, (a0, b0) in enumerate(bend_runs):
        em = np.zeros(n, dtype=bool)
        em[a0:b0] = True
        q = em & ok_hip & np.all(np.isfinite(w_hip), axis=1)
        if int(np.sum(q)) < 20:
            continue
        W = w_hip[q]
        wn = np.linalg.norm(W, axis=1)
        W_hi = W[wn >= float(np.median(wn))]
        if len(W_hi) < 3:
            continue
        _, sv, _ = np.linalg.svd(W_hi, full_matrices=False)
        sv12 = float(sv[0] / max(sv[1], 1e-12)) if len(sv) >= 2 else float("inf")
        idx_e = np.flatnonzero(em & ok_hip)
        yaws = np.array(
            [
                wrap_deg(float(Rotation.from_matrix(R_hip[i] @ R_h0.T).as_euler("YXZ", degrees=True)[0]))
                for i in idx_e
            ]
        )
        tilts = np.array(
            [float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_hip[i] @ R_h0.T).as_rotvec()))) for i in idx_e]
        )
        yaw_p2p = float(np.max(yaws) - np.min(yaws))
        ep_info.append(
            {
                "ep_idx": ei,
                "sv12": sv12,
                "yaw_p2p_deg": yaw_p2p,
                "peak_tilt_deg": float(np.max(tilts)),
                "is_turning_bend": bool(yaw_p2p > 30.0),
                "run": (a0, b0),
            }
        )

    clean_bends = [e for e in ep_info if e["peak_tilt_deg"] >= 15.0 and not e["is_turning_bend"]]
    if clean_bends:
        picked = clean_bends[0]
    else:
        big_bends = [e for e in ep_info if e["peak_tilt_deg"] >= 15.0]
        picked = max(big_bends, key=lambda e: e["sv12"]) if big_bends else (ep_info[0] if ep_info else None)
    bend1_m = np.zeros(n, dtype=bool)
    if picked is not None:
        bend1_m[picked["run"][0] : picked["run"][1]] = True

    dynamic_m = ~(np.asarray(r5.get("quiet_stand_clean_w", r5.get("quiet_stand_w", np.zeros(n)))) > 0.5)

    wy_abs = np.where(np.isfinite(w_hip[:, 1]), np.abs(np.degrees(w_hip[:, 1])), 0.0)
    win_1s = max(11, int(round(1.0 / dt)) | 1)
    ker = np.ones(win_1s, dtype=np.float64) / win_1s
    wy_sm = np.convolve(wy_abs, ker, mode="same")
    ref_m = (walk_m & ok_hip) if int(np.sum(walk_m & ok_hip)) > 30 else (dynamic_m & ok_hip)
    turn_thr_dps = float(np.median(wy_sm[ref_m])) if np.any(ref_m) else 0.0
    turn_m = dynamic_m & (wy_sm >= turn_thr_dps)
    straight_m = dynamic_m & (wy_sm < turn_thr_dps)

    bend_exc = np.asarray(r5["bend_exc_w"]) > 0.5
    planted_bend_L = (np.asarray(r5["planted_L_w"]) > 0.5) & bend_exc
    planted_bend_R = (np.asarray(r5["planted_R_w"]) > 0.5) & bend_exc

    return {
        "stand_m": stand_m,
        "bend1_m": bend1_m,
        "bend_all_m": bend_all_m,
        "bend_clean_m": bend_clean_m,
        "walk_m": walk_m,
        "dynamic_m": dynamic_m,
        "turn_m": turn_m,
        "straight_m": straight_m,
        "turn_thr_dps": turn_thr_dps,
        "planted_bend_L": planted_bend_L,
        "planted_bend_R": planted_bend_R,
    }


# ---------------------------------------------------------------------------
# Knee bend-plane normal & mounting construction
# ---------------------------------------------------------------------------

def _compute_knee_bend_plane_normal(
    R_th_so3: np.ndarray,
    R_an_so3: np.ndarray,
    dphi_knee_rad: float,
    ok_pair: np.ndarray,
    bend_m: np.ndarray,
    stand_m: np.ndarray,
    dt: float,
) -> dict[str, Any]:
    """Extract twist-free knee flexion +X axis (pointing right) in thigh board frame."""
    R_an_al = ry_batch(np.full(len(R_an_so3), dphi_knee_rad, dtype=np.float64), R_an_so3)
    w_th = omega_world_cd(R_th_so3, ok_pair & bend_m, dt)
    w_an = omega_world_cd(R_an_al, ok_pair & bend_m, dt)
    w_rel = w_th - w_an
    qk = bend_m & ok_pair & np.all(np.isfinite(w_rel), axis=1)
    if int(np.sum(qk)) < MIN_RUN_SAMPLES:
        return {"available": False, "n": int(np.sum(qk)), "reason": "insufficient_bend_frames"}
    ms = stand_m & ok_pair
    if int(np.sum(ms)) < 5:
        return {"available": False, "n": int(np.sum(qk)), "reason": "insufficient_stand_frames"}

    w_b = np.einsum("tji,tj->ti", R_th_so3[qk], w_rel[qk])
    wn = np.linalg.norm(w_b, axis=1)
    W_hi = w_b[wn >= float(np.median(wn))]
    if len(W_hi) < 3:
        return {"available": False, "n": int(np.sum(qk)), "reason": "insufficient_hi_omega"}
    _, sv, Vt = np.linalg.svd(W_hi, full_matrices=False)
    sv12 = float(sv[0] / max(sv[1], 1e-12)) if len(sv) >= 2 else float("inf")
    ax_b = Vt[0].copy()

    R_th0 = Rotation.from_matrix(R_th_so3[ms]).mean().as_matrix()
    R_an0 = Rotation.from_matrix(R_an_al[ms]).mean().as_matrix()
    idx_k = np.flatnonzero(qk)
    rv_b_all = np.empty((idx_k.size, 3), dtype=np.float64)
    for k_i, i_f in enumerate(idx_k):
        R_rel_f = (R_th_so3[i_f] @ R_th0.T) @ (R_an0 @ R_an_al[i_f].T)
        rv_b_all[k_i] = R_th_so3[i_f].T @ Rotation.from_matrix(R_rel_f).as_rotvec()
    # Orient ax_b by pure knee-flexion projection (rejects pure yaw turns like end-of-clip spins).
    proj = rv_b_all @ ax_b
    rv_norm = np.linalg.norm(rv_b_all, axis=1)
    purity = np.abs(proj) / np.maximum(rv_norm, 1e-12)
    pure_m = (np.abs(proj) >= np.radians(10.0)) & (purity >= 0.70)
    if np.any(pure_m):
        sign_vote = float(np.sum(proj[pure_m]))
        x_bend_b = -ax_b if sign_vote < 0.0 else ax_b
    else:
        # Fallback: pick frame with largest projected flexion (never raw total angle norm).
        i_sel = int(np.argmax(np.abs(proj)))
        x_bend_b = -ax_b if float(proj[i_sel]) < 0.0 else ax_b
    x_bend_b = x_bend_b / max(float(np.linalg.norm(x_bend_b)), 1e-15)

    x_stand_w = R_th0 @ x_bend_b
    x_stand_hz = np.array([x_stand_w[0], 0.0, x_stand_w[2]], dtype=np.float64)
    n_hz = float(np.linalg.norm(x_stand_hz))
    if not np.isfinite(n_hz) or n_hz < 1e-6:
        return {"available": False, "n": int(np.sum(qk)), "reason": "vertical_bend_axis"}
    x_stand_hz /= n_hz
    phi_knee_stand = wrap_rad(float(np.arctan2(x_stand_hz[2], x_stand_hz[0])))

    return {
        "available": True,
        "n": int(np.sum(qk)),
        "sv": [float(v) for v in sv],
        "sv12": sv12,
        "x_bend_board": x_bend_b,
        "x_stand_w": x_stand_w,
        "phi_knee_stand_rad": phi_knee_stand,
        "phi_knee_stand_deg": float(np.degrees(phi_knee_stand)),
        "R_th0": R_th0,
        "R_an0": R_an0,
    }


def _build_mounting_from_stand_and_xbend(
    R_0: np.ndarray, x_bend_board: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x_w = R_0 @ x_bend_board
    x_hz = np.array([x_w[0], 0.0, x_w[2]], dtype=np.float64)
    x_hz /= max(float(np.linalg.norm(x_hz)), 1e-15)
    phi = wrap_rad(float(np.arctan2(x_hz[2], x_hz[0])))
    B = R_0.T @ ry(-phi)
    M = B.T
    return M, B


# ---------------------------------------------------------------------------
# Stage 0: Locked Knees (from knee_solver.py)
# ---------------------------------------------------------------------------

def solve_stage0_knees(
    streams: dict[str, dict[str, np.ndarray]],
    regimes: dict[str, np.ndarray],
    dt: float,
    *,
    locked_knees: dict[str, dict[str, Any]],
    locked_M: dict[str, np.ndarray] | None = None,
    eval_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Wrap fixed untouchable knee_solver.py offsets and extract bend-plane normals."""
    n_tot = len(regimes["stand_m"])
    stand_m = np.asarray(regimes["stand_m"], dtype=bool)
    bend_m = np.asarray(regimes["bend_all_m"], dtype=bool)
    if eval_mask is None:
        eval_mask = np.ones(n_tot, dtype=bool)

    out: dict[str, Any] = {
        "stage": 0,
        "band": "10hz",
        "source": "knee_solver_locked",
        "sides": {},
    }
    for side, th_slot, an_slot in (("L", "L_TH", "L_SH"), ("R", "R_TH", "R_SH")):
        lk = locked_knees.get(side)
        if not lk or not lk.get("available", False) or th_slot not in streams or an_slot not in streams:
            out["sides"][side] = {"available": False, "reason": "knee_solver_unavailable"}
            continue
        st = streams[th_slot]
        sa = streams[an_slot]
        u_th_b = np.asarray(lk["u_th_board"], dtype=np.float64).copy()
        u_an_b = np.asarray(lk["u_an_board"], dtype=np.float64).copy()
        dphi_k = wrap_rad(float(lk["dphi_rad"]))
        if not (np.all(np.isfinite(u_th_b)) and np.all(np.isfinite(u_an_b)) and np.isfinite(dphi_k)):
            out["sides"][side] = {"available": False, "reason": "nonfinite_knee_offset"}
            continue

        ok_so3 = (
            np.all(np.isfinite(st["R_so3"]), axis=(1, 2))
            & np.all(np.isfinite(sa["R_so3"]), axis=(1, 2))
        )
        if "observed_mask" in st:
            ok_so3 = ok_so3 & np.asarray(st["observed_mask"], dtype=bool)
        if "observed_mask" in sa:
            ok_so3 = ok_so3 & np.asarray(sa["observed_mask"], dtype=bool)
        bp = _compute_knee_bend_plane_normal(
            st["R_so3"], sa["R_so3"], dphi_k, ok_so3, bend_m, stand_m, dt
        )
        if not bp["available"]:
            bp = _compute_knee_bend_plane_normal(
                st["R_so3"], sa["R_so3"], dphi_k, ok_so3, eval_mask, stand_m, dt
            )

        if locked_M is not None and th_slot in locked_M and an_slot in locked_M:
            M_th = np.asarray(locked_M[th_slot], dtype=np.float64).copy()
            M_an = np.asarray(locked_M[an_slot], dtype=np.float64).copy()
            mount_src = "p8_locked_M"
            # Source x_bend directly from p8's mounted thigh anatomical +X axis (right-hand rule oriented).
            x_from_p8 = M_th[0, :].copy()
            n_xp8 = float(np.linalg.norm(x_from_p8))
            if np.isfinite(n_xp8) and n_xp8 > 1e-6:
                x_from_p8 /= n_xp8
                R_th0_use = bp["R_th0"] if bp.get("available") else Rotation.from_matrix(st["R_so3"][stand_m & ok_so3]).mean().as_matrix()
                R_an0_use = bp["R_an0"] if bp.get("available") else Rotation.from_matrix(sa["R_so3"][stand_m & ok_so3]).mean().as_matrix()
                x_w_p8 = R_th0_use @ x_from_p8
                x_hz_p8 = np.array([x_w_p8[0], 0.0, x_w_p8[2]], dtype=np.float64)
                n_hz_p8 = float(np.linalg.norm(x_hz_p8))
                if np.isfinite(n_hz_p8) and n_hz_p8 > 1e-6:
                    x_hz_p8 /= n_hz_p8
                    phi_p8 = wrap_rad(float(np.arctan2(x_hz_p8[2], x_hz_p8[0])))
                    bp = {
                        "available": True,
                        "n": int(bp.get("n", 0)),
                        "sv": bp.get("sv"),
                        "sv12": bp.get("sv12"),
                        "x_bend_board": x_from_p8,
                        "x_stand_w": x_w_p8,
                        "phi_knee_stand_rad": phi_p8,
                        "phi_knee_stand_deg": float(np.degrees(phi_p8)),
                        "R_th0": R_th0_use,
                        "R_an0": R_an0_use,
                    }
        elif bp["available"]:
            M_th, _ = _build_mounting_from_stand_and_xbend(bp["R_th0"], bp["x_bend_board"])
            x_bend_an_b = bp["R_an0"].T @ (ry(-dphi_k) @ (bp["R_th0"] @ bp["x_bend_board"]))
            x_bend_an_b /= max(float(np.linalg.norm(x_bend_an_b)), 1e-15)
            M_an, _ = _build_mounting_from_stand_and_xbend(bp["R_an0"], x_bend_an_b)
            mount_src = "knee_bend_plane"
        else:
            M_th = np.eye(3, dtype=np.float64)
            M_an = np.eye(3, dtype=np.float64)
            mount_src = "identity_fallback"

        ok_pair = st["ok"] & sa["ok"] & eval_mask
        idx = np.flatnonzero(ok_pair)
        if len(idx) >= MIN_RUN_SAMPLES:
            R_k = ry(dphi_k)
            meas_y = (sa["a"][idx] + np.einsum("tij,j->ti", sa["R2"][idx], u_an_b)) @ R_k.T - st["a"][idx]
            fit_y = np.einsum("tij,j->ti", st["R2"][idx], u_th_b)
            rn = np.linalg.norm(meas_y - fit_y, axis=1)
            bj_rms = float(np.sqrt(np.mean(rn * rn)))
            bj_med = float(np.median(rn))
            bj_align = compute_alignment_metrics(meas_y, fit_y)
        else:
            bj_rms = None
            bj_med = None
            bj_align = {"available": False, "n": int(len(idx))}

        out["sides"][side] = {
            "available": True,
            "mount_source": mount_src,
            "bend_plane_available": bool(bp["available"]),
            "bend_plane_reason": None if bp["available"] else bp.get("reason"),
            "u_th_knee_board": u_th_b,
            "u_an_knee_board": u_an_b,
            "u_th_knee_anat": M_th @ u_th_b,
            "u_an_knee_anat": M_an @ u_an_b,
            "dphi_knee_rad": dphi_k,
            "dphi_knee_deg": float(np.degrees(dphi_k)),
            "M_th": M_th,
            "M_an": M_an,
            "B_th": M_th.T,
            "B_an": M_an.T,
            "x_bend_board": bp["x_bend_board"] if bp["available"] else None,
            "x_bend_stand_w": bp["x_stand_w"] if bp["available"] else None,
            "phi_knee_stand_rad": bp["phi_knee_stand_rad"] if bp["available"] else None,
            "phi_knee_stand_deg": bp["phi_knee_stand_deg"] if bp["available"] else None,
            "R_th0": bp["R_th0"] if bp["available"] else None,
            "R_an0": bp["R_an0"] if bp["available"] else None,
            "bend_sv12": bp["sv12"] if bp["available"] else None,
            "ball_joint_n": int(len(idx)),
            "ball_joint_rms_mps2": bj_rms,
            "ball_joint_median_mps2": bj_med,
            "ball_joint_alignment": bj_align,
        }
    return out


# ---------------------------------------------------------------------------
# Stage 1: Lower-Leg Rotating Link (lowerLegRotatingLength)
# ---------------------------------------------------------------------------

def solve_stage1_lower_leg(
    streams: dict[str, dict[str, np.ndarray]],
    stage0: dict[str, Any],
    regimes: dict[str, np.ndarray],
    dt: float,
    *,
    band: str = "strap_4_2hz",
    detrend_mode: str = "lin",
    chunk_s: float | None = None,
    segment_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Stage 1: Velocity-integrated planted ankle pivot -> lowerLegRotatingLength.

    Equation per contiguous R5_planted_bend segment (c0 + c1*t detrend, full 3D XYZ):
      V_an(t) + R_an'(t) @ u_an_pivot = c0 + c1 * t
    """
    n_tot = len(regimes["stand_m"])
    out: dict[str, Any] = {
        "stage": 1,
        "band": band,
        "detrend_mode": detrend_mode,
        "sides": {},
    }
    lens_ols, lens_cau = [], []
    for side, an_slot in (("L", "L_SH"), ("R", "R_SH")):
        s0 = stage0["sides"].get(side, {})
        if not s0.get("available") or an_slot not in streams:
            out["sides"][side] = {"available": False, "n": 0, "reason": "stage0_unavailable"}
            continue
        sa = streams[an_slot]
        u_an_knee = s0["u_an_knee_board"]
        M_an = s0["M_an"]
        mask = np.asarray(regimes[f"planted_bend_{side}"], dtype=bool) & sa["ok"] & _seg_ok(segment_mask, an_slot, n_tot)
        slices = _build_chunk_slices(mask, dt, chunk_s=chunk_s, min_len=MIN_RUN_SAMPLES)
        if not slices:
            out["sides"][side] = {"available": False, "n": 0, "reason": "no_planted_bend_segments"}
            continue
        R1d, Vd, _, _ = _integrate_and_detrend(sa["R1"], sa["a"], slices, dt, detrend_mode=detrend_mode)
        sol_ols = solve_linear_3d_ols(-R1d, Vd)
        if sol_ols["rank"] < 3 or not np.isfinite(sol_ols["cond"]) or sol_ols["cond"] > OBS_MAX_COND:
            out["sides"][side] = {
                "available": False,
                "n": int(len(Vd)),
                "rank": sol_ols["rank"],
                "cond": _safe_float(sol_ols["cond"]),
                "reason": "ill_conditioned",
            }
            continue
        rms_fit = float(sol_ols["alignment"].get("rms_fit") or 0.0)
        if rms_fit < OBS_MIN_DRIVE_MPS:
            out["sides"][side] = {
                "available": False,
                "n": int(len(Vd)),
                "rms_fit": rms_fit,
                "reason": "low_drive",
            }
            continue
        sol_cau = solve_linear_3d_cauchy(-R1d, Vd)
        u_piv = sol_ols["x"]
        u_piv_cau = sol_cau["x"]
        v_ll_b = u_an_knee - u_piv
        v_ll_anat = M_an @ v_ll_b
        len_ols = float(np.linalg.norm(v_ll_b))
        len_cau = float(np.linalg.norm(u_an_knee - u_piv_cau))
        if not (np.isfinite(len_ols) and len_ols > 0.0):
            out["sides"][side] = {"available": False, "n": int(len(Vd)), "reason": "nonfinite_length"}
            continue
        lens_ols.append(len_ols)
        lens_cau.append(len_cau)

        n_s = len(Vd)
        res = Vd - sol_ols["fit"]
        s2 = float(np.sum(res * res)) / max(1, 3 * n_s - 3)
        A = (-R1d).reshape(-1, 3)
        try:
            cov = s2 * np.linalg.inv(A.T @ A)
            g = -v_ll_b / max(len_ols, 1e-12)
            sigma_len = float(np.sqrt(max(0.0, float(g @ cov @ g))))
        except np.linalg.LinAlgError:
            sigma_len = None

        out["sides"][side] = {
            "available": True,
            "n": int(n_s),
            "n_segments": int(len(slices)),
            "dur_s": float(n_s * dt),
            "u_an_pivot_board": u_piv,
            "u_an_pivot_anat": M_an @ u_piv,
            "u_an_pivot_cauchy_board": u_piv_cau,
            "v_lower_leg_board": v_ll_b,
            "v_lower_leg_anat": v_ll_anat,
            "lower_leg_rotating_length_m": len_ols,
            "lower_leg_rotating_length_cauchy_m": len_cau,
            "lower_leg_axial_y_m": float(v_ll_anat[1]),
            "sigma_length_m": sigma_len,
            "rank": sol_ols["rank"],
            "cond": sol_ols["cond"],
            "sv_norm": sol_ols["sv_norm"],
            "rms_mps": sol_ols["rms"],
            "rms_cauchy_mps": sol_cau["rms"],
            "median_cauchy_mps": sol_cau["median"],
            "alignment": sol_ols["alignment"],
        }
    out["lower_leg_rotating_length_mean_m"] = float(np.mean(lens_ols)) if lens_ols else None
    out["lower_leg_rotating_length_cauchy_mean_m"] = float(np.mean(lens_cau)) if lens_cau else None
    return out


# ---------------------------------------------------------------------------
# Stage 2: Thigh-to-Hip Sockets, Thigh Length & Hip-Thigh Relative Yaws
# ---------------------------------------------------------------------------

def solve_stage2_hip_sockets(
    streams: dict[str, dict[str, np.ndarray]],
    stage0: dict[str, Any],
    eval_mask: np.ndarray,
    *,
    band: str = "strap_4_2hz",
    stage1: dict[str, Any] | None = None,
    dphi_init: dict[str, float] | None = None,
    segment_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Stage 2: Mount-independent 3D ball-joint accel per hip (HIP <-> L_TH, HIP <-> R_TH)."""
    if "HIP" not in streams:
        return {"stage": 2, "band": band, "sides": {}, "upper_leg_length_mean_m": None, "full_rotating_leg_mean_m": None}
    sh = streams["HIP"]
    n_tot = len(eval_mask)
    hip_seg = _seg_ok(segment_mask, "HIP", n_tot)
    out: dict[str, Any] = {"stage": 2, "band": band, "sides": {}}
    thigh_lens, thigh_lens_ols = [], []
    for side, th_slot in (("L", "L_TH"), ("R", "R_TH")):
        s0 = stage0["sides"].get(side, {})
        if not s0.get("available") or th_slot not in streams:
            out["sides"][side] = {"available": False, "n": 0, "reason": "stage0_unavailable"}
            continue
        st = streams[th_slot]
        u_th_knee = s0["u_th_knee_board"]
        M_th = s0["M_th"]
        edge_seg = _seg_ok(segment_mask, th_slot, n_tot) & _seg_ok(segment_mask, f"SVF_HIP_{th_slot}", n_tot) & hip_seg
        q = np.asarray(eval_mask, dtype=bool) & sh["ok"] & st["ok"] & edge_seg
        idx = np.flatnonzero(q)
        if len(idx) < MIN_RUN_SAMPLES:
            out["sides"][side] = {"available": False, "n": int(len(idx)), "reason": "insufficient_samples"}
            continue
        init_psi = 0.0 if dphi_init is None else float(dphi_init.get(side, 0.0))
        sol_cau = solve_ball_joint_3d(
            sh["a"][idx], sh["R2"][idx], st["a"][idx], st["R2"][idx], dphi_init=init_psi, loss="cauchy"
        )
        if not sol_cau["available"]:
            out["sides"][side] = {"available": False, "n": int(len(idx)), "reason": sol_cau.get("reason")}
            continue
        rms_fit = float(sol_cau["alignment"].get("rms_fit") or 0.0)
        if (
            sol_cau["rank"] < 6
            or not np.isfinite(sol_cau["cond"])
            or sol_cau["cond"] > OBS_MAX_COND
            or rms_fit < OBS_MIN_DRIVE_MPS2
        ):
            out["sides"][side] = {
                "available": False,
                "n": sol_cau["n"],
                "rank": sol_cau["rank"],
                "cond": _safe_float(sol_cau["cond"]),
                "rms_fit": rms_fit,
                "reason": "ill_conditioned_or_low_drive",
            }
            continue
        sol_ols = solve_ball_joint_3d(
            sh["a"][idx], sh["R2"][idx], st["a"][idx], st["R2"][idx], dphi_init=sol_cau["dphi_rad"], loss="linear"
        )
        u_hip_s = sol_cau["u_p"]
        u_th_hip = sol_cau["u_c"]
        dphi_s = sol_cau["dphi_rad"]
        v_thigh_b = u_th_hip - u_th_knee
        v_thigh_anat = M_th @ v_thigh_b
        upper_len = float(np.linalg.norm(v_thigh_b))
        upper_len_ols = float(np.linalg.norm(sol_ols["u_c"] - u_th_knee)) if sol_ols["available"] else float("nan")
        if not (np.isfinite(upper_len) and upper_len > 0.0):
            out["sides"][side] = {"available": False, "n": sol_cau["n"], "reason": "nonfinite_length"}
            continue
        thigh_lens.append(upper_len)
        if np.isfinite(upper_len_ols):
            thigh_lens_ols.append(upper_len_ols)

        out["sides"][side] = {
            "available": True,
            "n": sol_cau["n"],
            "dphi_rad": dphi_s,
            "dphi_deg": float(np.degrees(dphi_s)),
            "dphi_ols_rad": sol_ols["dphi_rad"] if sol_ols["available"] else None,
            "u_hip_board": u_hip_s,
            "u_hip_ols_board": sol_ols["u_p"] if sol_ols["available"] else None,
            "u_th_hip_board": u_th_hip,
            "u_th_hip_ols_board": sol_ols["u_c"] if sol_ols["available"] else None,
            "v_thigh_board": v_thigh_b,
            "v_thigh_anat": v_thigh_anat,
            "upper_leg_length_m": upper_len,
            "upper_leg_length_ols_m": upper_len_ols if np.isfinite(upper_len_ols) else None,
            "thigh_axial_y_m": float(v_thigh_anat[1]),
            "rank": sol_cau["rank"],
            "cond": sol_cau["cond"],
            "sv_norm": sol_cau["sv_norm"],
            "rms_mps2": sol_cau["rms"],
            "median_mps2": sol_cau["median"],
            "rms_ols_mps2": sol_ols["rms"] if sol_ols["available"] else None,
            "alignment": sol_cau["alignment"],
        }

    mean_ul = float(np.mean(thigh_lens)) if thigh_lens else None
    out["upper_leg_length_mean_m"] = mean_ul
    out["upper_leg_length_ols_mean_m"] = float(np.mean(thigh_lens_ols)) if thigh_lens_ols else None
    if stage1 is not None and stage1.get("lower_leg_rotating_length_mean_m") is not None and mean_ul is not None:
        out["full_rotating_leg_mean_m"] = float(stage1["lower_leg_rotating_length_mean_m"] + mean_ul)
    else:
        out["full_rotating_leg_mean_m"] = None
    return out


# ---------------------------------------------------------------------------
# Stage 3: Hip Tracker Mounting (M_hip: Pitch, Roll, Yaw via Cue B)
# ---------------------------------------------------------------------------

def solve_stage3_hip_mounting(
    R_hip_so3: np.ndarray,
    ok_hip: np.ndarray,
    stage0: dict[str, Any],
    stage2: dict[str, Any],
    regimes: dict[str, np.ndarray],
    dt: float,
) -> dict[str, Any]:
    """Stage 3: Full 3D HIP tracker mounting M_hip (board -> pelvis anatomical frame)."""
    stand_m = np.asarray(regimes["stand_m"], dtype=bool)
    ok_h = np.asarray(ok_hip, dtype=bool) & np.all(np.isfinite(R_hip_so3), axis=(1, 2))
    ms = stand_m & ok_h
    if int(np.sum(ms)) < 5:
        return {"available": False, "stage": 3, "n_legs_used": 0, "reason": "insufficient_stand_frames"}

    R_h0 = Rotation.from_matrix(R_hip_so3[ms]).mean().as_matrix()
    g_up_b = R_h0.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    stand_pitch_deg = float(np.degrees(np.arctan2(g_up_b[2], g_up_b[1])))
    stand_roll_deg = float(np.degrees(np.arctan2(-g_up_b[0], g_up_b[1])))

    x_hz_in_hip: dict[str, np.ndarray] = {}
    phi_in_hip: dict[str, float] = {}
    for side in ("L", "R"):
        s0 = stage0["sides"].get(side, {})
        s2 = stage2["sides"].get(side, {})
        if not (s0.get("available") and s2.get("available") and s0.get("x_bend_stand_w") is not None):
            continue
        x_w = ry(s2["dphi_rad"]) @ np.asarray(s0["x_bend_stand_w"], dtype=np.float64)
        xh = np.array([x_w[0], 0.0, x_w[2]], dtype=np.float64)
        nh = float(np.linalg.norm(xh))
        if not np.isfinite(nh) or nh < 1e-6:
            continue
        xh /= nh
        x_hz_in_hip[side] = xh
        phi_in_hip[side] = wrap_rad(float(np.arctan2(xh[2], xh[0])))

    if len(x_hz_in_hip) == 2:
        hL = x_hz_in_hip["L"].copy()
        hR = x_hz_in_hip["R"].copy()
        if float(np.dot(hL, hR)) < 0.0:
            hR = -hR
            x_hz_in_hip["R"] = hR
            phi_in_hip["R"] = wrap_rad(float(np.arctan2(hR[2], hR[0])))
        e_right_b = hL + hR
        n_er = float(np.linalg.norm(e_right_b))
        e_right_b = (e_right_b / n_er) if n_er > 1e-12 else hL
    elif len(x_hz_in_hip) == 1:
        only_s = next(iter(x_hz_in_hip))
        e_right_b = x_hz_in_hip[only_s].copy()
    else:
        return {"available": False, "stage": 3, "n_legs_used": 0, "reason": "no_knee_bend_normals"}

    phi_hip_b = wrap_rad(float(np.arctan2(e_right_b[2], e_right_b[0])))

    # Cue A diagnostic & 180-deg sign cross-check: forward-bend pelvis pitch axis SVD.
    # In RUB (+X right, +Y up, +Z back), bending forward rotates +Y -> -Z (negative around +X).
    bend_m = np.asarray(regimes.get("bend1_m", regimes["bend_all_m"]), dtype=bool)
    if int(np.sum(bend_m & ok_h)) < MIN_RUN_SAMPLES:
        bend_m = np.asarray(regimes["bend_all_m"], dtype=bool)
    cue_a: dict[str, Any] = {"available": False}
    flipped_by_cue_a = False
    if int(np.sum(bend_m & ok_h)) >= MIN_RUN_SAMPLES:
        w_hip = omega_world_cd(R_hip_so3, ok_h & bend_m, dt)
        qb = bend_m & ok_h & np.all(np.isfinite(w_hip), axis=1)
        if int(np.sum(qb)) >= MIN_RUN_SAMPLES:
            W = w_hip[qb]
            wn = np.linalg.norm(W, axis=1)
            W_hi = W[wn >= float(np.median(wn))]
            if len(W_hi) >= 3:
                _, sv, Vt = np.linalg.svd(W_hi, full_matrices=False)
                e_bend = Vt[0].copy()
                e_xz = np.array([e_bend[0], 0.0, e_bend[2]], dtype=np.float64)
                ne = float(np.linalg.norm(e_xz))
                if ne > 1e-6:
                    e_xz /= ne
                    idx_b = np.flatnonzero(qb)
                    rv_h_all = np.array(
                        [Rotation.from_matrix(R_hip_so3[i] @ R_h0.T).as_rotvec() for i in idx_b]
                    )
                    proj_h = rv_h_all @ e_xz
                    rn_h = np.linalg.norm(rv_h_all, axis=1)
                    pure_h = (np.abs(proj_h) >= np.radians(8.0)) & (np.abs(proj_h) / np.maximum(rn_h, 1e-12) >= 0.60)
                    if np.any(pure_h):
                        e_right_a = -e_xz if float(np.sum(proj_h[pure_h])) > 0.0 else e_xz
                    else:
                        i_pk = int(np.argmax(np.abs(proj_h)))
                        e_right_a = -e_xz if float(proj_h[i_pk]) > 0.0 else e_xz
                    phi_a = wrap_rad(float(np.arctan2(e_right_a[2], e_right_a[0])))
                    sv12_a = float(sv[0] / max(sv[1], 1e-12)) if len(sv) >= 2 else float("inf")
                    diff_ab = float(wrap_deg(np.degrees(phi_a - phi_hip_b)))
                    if sv12_a >= 2.0 and abs(diff_ab) > 90.0:
                        e_right_b = -e_right_b
                        phi_hip_b = wrap_rad(phi_hip_b + np.pi)
                        for sk in list(phi_in_hip.keys()):
                            phi_in_hip[sk] = wrap_rad(phi_in_hip[sk] + np.pi)
                        diff_ab = float(wrap_deg(np.degrees(phi_a - phi_hip_b)))
                        flipped_by_cue_a = True
                    cue_a = {
                        "available": True,
                        "n": int(np.sum(qb)),
                        "sv12": sv12_a,
                        "phi_hip_rad": phi_a,
                        "phi_hip_deg": float(np.degrees(phi_a)),
                        "cue_a_minus_b_deg": diff_ab,
                        "flipped_by_cue_a": flipped_by_cue_a,
                    }

    B_hip = R_h0.T @ ry(-phi_hip_b)
    M_hip = B_hip.T
    x_hip_board = B_hip[:, 0].copy()
    x_hip_upr = R_h0 @ x_hip_board

    toe_out_deg: dict[str, float | None] = {"L": None, "R": None}
    if "L" in phi_in_hip:
        toe_out_deg["L"] = float(-wrap_deg(np.degrees(phi_in_hip["L"] - phi_hip_b)))
    if "R" in phi_in_hip:
        toe_out_deg["R"] = float(wrap_deg(np.degrees(phi_in_hip["R"] - phi_hip_b)))

    return {
        "available": True,
        "stage": 3,
        "n_legs_used": int(len(x_hz_in_hip)),
        "n_stand": int(np.sum(ms)),
        "R_h0": R_h0,
        "stand_pitch_deg": stand_pitch_deg,
        "stand_roll_deg": stand_roll_deg,
        "phi_hip_rad": phi_hip_b,
        "phi_hip_deg": float(np.degrees(phi_hip_b)),
        "M_hip": M_hip,
        "B_hip": B_hip,
        "x_hip_board": x_hip_board,
        "x_hip_upr": x_hip_upr,
        "toe_out_deg": toe_out_deg,
        "flipped_by_cue_a": flipped_by_cue_a,
        "flipped_by_w_sign": False,
        "leg_yaw_spread_deg": (
            float(wrap_deg(np.degrees(phi_in_hip["R"] - phi_in_hip["L"])))
            if len(phi_in_hip) == 2
            else None
        ),
        "cue_a": cue_a,
    }


# ---------------------------------------------------------------------------
# Shared Stage 4 & Stage 5 vel-integrated orthogonal arrays
# ---------------------------------------------------------------------------

def _build_hip_ortho_vi_arrays(
    streams: dict[str, dict[str, np.ndarray]],
    stage2: dict[str, Any],
    stage3: dict[str, Any],
    eval_mask: np.ndarray,
    dt: float,
    *,
    chunk_s: float | None = DEFAULT_VEL_CHUNK_S,
    detrend_mode: str = "lin",
    segment_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    if not (
        stage2["sides"].get("L", {}).get("available")
        and stage2["sides"].get("R", {}).get("available")
        and stage3.get("available")
        and all(k in streams for k in ("HIP", "L_TH", "R_TH"))
    ):
        return {"available": False, "n": 0, "n_segments": 0}
    sh = streams["HIP"]
    sL = streams["L_TH"]
    sR = streams["R_TH"]
    n_tot = len(eval_mask)
    seg_m = (
        _seg_ok(segment_mask, "HIP", n_tot)
        & _seg_ok(segment_mask, "L_TH", n_tot)
        & _seg_ok(segment_mask, "R_TH", n_tot)
        & _seg_ok(segment_mask, "SVF_HIP_L_TH", n_tot)
        & _seg_ok(segment_mask, "SVF_HIP_R_TH", n_tot)
    )
    dphi_L = float(stage2["sides"]["L"]["dphi_rad"])
    dphi_R = float(stage2["sides"]["R"]["dphi_rad"])
    u_L = np.asarray(stage2["sides"]["L"]["u_th_hip_board"], dtype=np.float64)
    u_R = np.asarray(stage2["sides"]["R"]["u_th_hip_board"], dtype=np.float64)
    phi_hip = float(stage3["phi_hip_rad"])
    B_hip = np.asarray(stage3["B_hip"], dtype=np.float64)

    R_ph = ry(phi_hip)
    ok = np.asarray(eval_mask, dtype=bool) & sh["ok"] & sL["ok"] & sR["ok"] & seg_m
    slices = _build_chunk_slices(ok, dt, chunk_s=chunk_s, min_len=MIN_RUN_SAMPLES)
    if not slices:
        return {"available": False, "n": 0, "n_segments": 0}

    Vh_d, Ih_d, idx, seg_id = _integrate_and_detrend(sh["R1"], sh["a"], slices, dt, detrend_mode)
    VL_d, IL_d, _, _ = _integrate_and_detrend(sL["R1"], sL["a"], slices, dt, detrend_mode)
    VR_d, IR_d, _, _ = _integrate_and_detrend(sR["R1"], sR["a"], slices, dt, detrend_mode)

    R_ph_L = R_ph @ ry(dphi_L)
    R_ph_R = R_ph @ ry(dphi_R)
    V_h_pelv = np.einsum("ij,tjk,kl->til", R_ph, Vh_d, B_hip)
    I_h_pelv = Ih_d @ R_ph.T
    v_L_pelv = (IL_d + np.einsum("tij,j->ti", VL_d, u_L)) @ R_ph_L.T
    v_R_pelv = (IR_d + np.einsum("tij,j->ti", VR_d, u_R)) @ R_ph_R.T

    y_diff = v_R_pelv - v_L_pelv
    y_sum = 0.5 * (v_R_pelv + v_L_pelv) - I_h_pelv

    return {
        "available": True,
        "n": int(len(idx)),
        "n_segments": int(len(slices)),
        "idx": idx,
        "seg_id": seg_id,
        "V_h_pelv": V_h_pelv,
        "I_h_pelv": I_h_pelv,
        "v_L_pelv": v_L_pelv,
        "v_R_pelv": v_R_pelv,
        "y_diff": y_diff,
        "y_sum": y_sum,
    }


# ---------------------------------------------------------------------------
# Stage 4: Pelvis Width (hipsWidth) via Orthogonal Difference Eq
# ---------------------------------------------------------------------------

def solve_stage4_hips_width(
    streams_primary: dict[str, dict[str, np.ndarray]],
    stage2: dict[str, Any],
    stage3: dict[str, Any],
    regimes: dict[str, np.ndarray],
    dt: float,
    *,
    primary_band: str = "strap_4_2hz",
    chunk_s: float | None = DEFAULT_VEL_CHUNK_S,
    detrend_mode: str = "lin",
    scale_mode: str = "active_q75_mad",
    segment_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Stage 4: Pelvis width (hipsWidth) via Orthogonal Difference Eq."""
    dyn_m = np.asarray(regimes["dynamic_m"], dtype=bool)
    walk_m = np.asarray(regimes.get("walk_m", np.zeros_like(dyn_m)), dtype=bool)

    arr_prim = _build_hip_ortho_vi_arrays(
        streams_primary, stage2, stage3, dyn_m, dt,
        chunk_s=chunk_s, detrend_mode=detrend_mode, segment_mask=segment_mask,
    )
    if not arr_prim["available"]:
        return {
            "stage": 4, "available": False, "primary_band": primary_band,
            "reason": "no_ortho_arrays", "hips_width_m": None, "_cache_arr_primary": arr_prim,
        }

    drive_x = arr_prim["V_h_pelv"][:, :, 0]
    y_diff = arr_prim["y_diff"]
    sol_ols = solve_linear_3d_ols(drive_x[:, :, None], y_diff)
    rms_fit_ols = float(sol_ols["alignment"].get("rms_fit") or 0.0)
    if sol_ols["rank"] < 1 or not np.isfinite(sol_ols["cond"]) or sol_ols["cond"] > OBS_MAX_COND or rms_fit_ols < OBS_MIN_DRIVE_MPS:
        return {
            "stage": 4, "available": False, "primary_band": primary_band,
            "reason": "ill_conditioned_or_low_drive",
            "n": arr_prim["n"], "cond": _safe_float(sol_ols["cond"]), "rms_fit": rms_fit_ols,
            "hips_width_m": None, "_cache_arr_primary": arr_prim,
        }
    sol_cau = solve_linear_3d_cauchy(drive_x[:, :, None], y_diff, scale_mode=scale_mode)
    w_m = float(sol_cau["x"][0])
    if not (np.isfinite(w_m) and w_m > 0.0):
        return {
            "stage": 4, "available": False, "primary_band": primary_band,
            "reason": "nonpositive_or_nonfinite_width",
            "n": arr_prim["n"], "hips_width_m": None, "_cache_arr_primary": arr_prim,
        }

    sol_3d = solve_linear_3d_cauchy(arr_prim["V_h_pelv"], y_diff, scale_mode=scale_mode)
    d_lr = sol_3d["x"]
    rn_cau = np.linalg.norm(y_diff - sol_cau["fit"], axis=1)
    m_walk_rows = walk_m[arr_prim["idx"]]
    walk_gt_3scale_pct = (
        float(100.0 * np.mean(rn_cau[m_walk_rows] > 3.0 * sol_cau["f_scale"]))
        if int(np.sum(m_walk_rows)) > 0
        else None
    )
    prim = {
        "available": True,
        "n": arr_prim["n"],
        "n_segments": arr_prim["n_segments"],
        "scale_mode": scale_mode,
        "active_q75_scale": sol_cau["active_q75_scale"],
        "n_active_q75": sol_cau["n_active_q75"],
        "walk_gt_3scale_pct": walk_gt_3scale_pct,
        "all_gt_3scale_pct": sol_cau["gt_3scale_pct"],
        "hips_width_m": w_m,
        "hips_width_cm": float(100.0 * w_m),
        "hips_width_ols_m": float(sol_ols["x"][0]),
        "hips_width_ols_cm": float(100.0 * sol_ols["x"][0]),
        "d_lr_3d_pelv_m": d_lr,
        "d_lr_3d_norm_m": float(np.linalg.norm(d_lr)),
        "rms_mps": sol_cau["rms"],
        "median_mps": sol_cau["median"],
        "rms_ols_mps": sol_ols["rms"],
        "f_scale": sol_cau["f_scale"],
        "cond": sol_ols["cond"],
        "sv_norm": sol_ols["sv_norm"],
        "alignment": sol_cau["alignment"],
    }
    return {
        "stage": 4,
        "available": True,
        "primary_band": primary_band,
        "scale_mode": scale_mode,
        "primary": prim,
        "hips_width_m": w_m,
        "hips_width_cm": float(100.0 * w_m),
        "hips_width_ols_m": float(sol_ols["x"][0]),
        "_cache_arr_primary": arr_prim,
    }


# ---------------------------------------------------------------------------
# Stage 5: Full 3D Hip Tracker Offset (u_mid) via Orthogonal Sum Eq
# ---------------------------------------------------------------------------

def solve_stage5_u_mid(
    streams_primary: dict[str, dict[str, np.ndarray]],
    stage2: dict[str, Any],
    stage3: dict[str, Any],
    regimes: dict[str, np.ndarray],
    dt: float,
    *,
    primary_band: str = "strap_4_2hz",
    chunk_s: float | None = DEFAULT_VEL_CHUNK_S,
    detrend_mode: str = "lin",
    cached_arr: dict[str, Any] | None = None,
    segment_mask: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Stage 5: Full 3D hip tracker offset u_mid via Orthogonal Sum Eq (zero hipsWidth)."""
    if not stage3.get("available"):
        return {"stage": 5, "available": False, "primary_band": primary_band, "reason": "stage3_unavailable"}
    B_hip = np.asarray(stage3["B_hip"], dtype=np.float64)
    dyn_m = np.asarray(regimes["dynamic_m"], dtype=bool)
    arr_prim = (
        cached_arr
        if (cached_arr is not None and cached_arr.get("available"))
        else _build_hip_ortho_vi_arrays(
            streams_primary, stage2, stage3, dyn_m, dt,
            chunk_s=chunk_s, detrend_mode=detrend_mode, segment_mask=segment_mask,
        )
    )
    if not arr_prim["available"]:
        return {"stage": 5, "available": False, "primary_band": primary_band, "reason": "no_ortho_arrays"}

    V_h = arr_prim["V_h_pelv"]
    y_sum = arr_prim["y_sum"]
    sol_ols = solve_linear_3d_ols(V_h, y_sum)
    rms_fit_ols = float(sol_ols["alignment"].get("rms_fit") or 0.0)
    if sol_ols["rank"] < 3 or not np.isfinite(sol_ols["cond"]) or sol_ols["cond"] > OBS_MAX_COND or rms_fit_ols < OBS_MIN_DRIVE_MPS:
        return {
            "stage": 5, "available": False, "primary_band": primary_band,
            "reason": "ill_conditioned_or_low_drive",
            "n": arr_prim["n"], "rank": sol_ols["rank"], "cond": _safe_float(sol_ols["cond"]), "rms_fit": rms_fit_ols,
        }
    sol_cau = solve_linear_3d_cauchy(V_h, y_sum)
    u_pelv = sol_cau["x"]
    if not np.all(np.isfinite(u_pelv)):
        return {"stage": 5, "available": False, "primary_band": primary_band, "reason": "nonfinite_u_mid"}
    u_board = B_hip @ u_pelv
    prim = {
        "available": True,
        "n": arr_prim["n"],
        "n_segments": arr_prim["n_segments"],
        "u_mid_pelv_m": u_pelv,
        "u_mid_board_m": u_board,
        "u_mid_ols_pelv_m": sol_ols["x"],
        "u_mid_ols_board_m": B_hip @ sol_ols["x"],
        "u_mid_norm_m": float(np.linalg.norm(u_pelv)),
        "rms_mps": sol_cau["rms"],
        "median_mps": sol_cau["median"],
        "rms_ols_mps": sol_ols["rms"],
        "f_scale": sol_cau["f_scale"],
        "rank": sol_ols["rank"],
        "cond": sol_ols["cond"],
        "sv_norm": sol_ols["sv_norm"],
        "alignment": sol_cau["alignment"],
    }
    return {
        "stage": 5,
        "available": True,
        "primary_band": primary_band,
        "primary": prim,
        "u_mid_pelv_m": u_pelv,
        "u_mid_board_m": u_board,
        "u_mid_ols_pelv_m": sol_ols["x"],
    }


# ---------------------------------------------------------------------------
# Public R8 integration entrypoint
# ---------------------------------------------------------------------------

def run_lower_body_stages_1_to_5(
    pipe: dict[str, Any],
    locked_knees: dict[str, dict[str, Any]],
    *,
    segment_mask: dict[str, np.ndarray] | None = None,
    vel_chunk_s: float | None = DEFAULT_VEL_CHUNK_S,
    stage4_scale_mode: str = "active_q75_mad",
    p8_M_by_slot: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run Stages 0 (wrap locked knee_solver) through 5 on a live R1-R7 pipe dict.

    Degrades gracefully without failing when Auto-Mount or short clips lack
    planted bends, walking, or sufficient linear-algebra conditioning.
    """
    dt = float(pipe["r6"]["dt_s"])
    n_tot = len(pipe["t_grid_s"])
    g = pipe.get("copies", {}).get("geom", {})
    b42 = pipe.get("copies", {}).get("strap_4_2hz", {})
    present_5 = [s for s in SLOTS_5 if s in g and s in b42]
    if not all(s in present_5 for s in ("L_TH", "R_TH", "L_SH", "R_SH")):
        return {
            "available": False,
            "reason": "missing_lower_body_slots",
            "obs": {
                "stage0_L": False, "stage0_R": False, "stage0_both": False,
                "stage1_L": False, "stage1_R": False, "stage1_any": False,
                "stage2_L": False, "stage2_R": False, "stage2_both": False,
                "stage3": False, "stage4": False, "stage5": False,
                "lower_body_mount_locked": False,
                "hips_width_locked": False,
                "upper_leg_locked": False,
                "lower_leg_locked": False,
            },
            "obs_reasons": {"global": "missing_lower_body_slots"},
            "locked_params": {},
        }

    regimes = detect_regimes(pipe, dt)
    streams_10 = {s: extract_band_from_pipe(pipe, s, "10hz") for s in present_5}
    streams_42 = {s: extract_band_from_pipe(pipe, s, "strap_4_2hz") for s in present_5}

    # Build Stage 0 using p8 mountings when supplied (never overwrite M_th/M_an with stand+xbend!)
    eval_0 = np.ones(n_tot, dtype=bool)
    s0 = solve_stage0_knees(
        streams_10, regimes, dt,
        locked_knees=locked_knees,
        locked_M=p8_M_by_slot,
        eval_mask=eval_0,
    )
    s1 = solve_stage1_lower_leg(
        streams_42, s0, regimes, dt,
        band="strap_4_2hz",
        detrend_mode="lin",
        chunk_s=None,
        segment_mask=segment_mask,
    )
    w_mask = np.asarray(regimes["walk_m"], dtype=bool)
    s2 = solve_stage2_hip_sockets(
        streams_42, s0, w_mask,
        band="strap_4_2hz",
        stage1=s1,
        segment_mask=segment_mask,
    )
    # Stage 3 only when HIP is present and both legs have Stage 0 bend planes + Stage 2 dphi
    if "HIP" in streams_42:
        s3 = solve_stage3_hip_mounting(
            streams_42["HIP"]["R_so3"],
            streams_42["HIP"]["ok"],
            s0, s2, regimes, dt,
        )
    else:
        s3 = {"available": False, "stage": 3, "n_legs_used": 0, "reason": "missing_hip_slot"}

    s4 = solve_stage4_hips_width(
        streams_42, s2, s3, regimes, dt,
        primary_band="strap_4_2hz",
        chunk_s=vel_chunk_s,
        detrend_mode="lin",
        scale_mode=stage4_scale_mode,
        segment_mask=segment_mask,
    )
    # Positive socket-ordering guard: (s_R - s_L) . x_hip > 0 <=> w_m > 0.
    # If x_hip was flipped 180 deg (e.g. weak/absent Cue A), flip M_hip by pi around Y and re-solve Stage 4/5.
    if (not s4.get("available")) and s4.get("reason") == "nonpositive_or_nonfinite_width" and s3.get("available"):
        arr_chk = s4.get("_cache_arr_primary")
        if arr_chk is not None and arr_chk.get("available"):
            sol_chk = solve_linear_3d_ols(arr_chk["V_h_pelv"][:, :, 0:1], arr_chk["y_diff"])
            w_ols_chk = float(sol_chk["x"][0]) if sol_chk["rank"] >= 1 else float("nan")
            if np.isfinite(w_ols_chk) and w_ols_chk < 0.0:
                s3 = dict(s3)
                phi_new = wrap_rad(float(s3["phi_hip_rad"]) + np.pi)
                R_h0_s3 = np.asarray(s3["R_h0"], dtype=np.float64)
                B_new = R_h0_s3.T @ ry(-phi_new)
                s3["phi_hip_rad"] = phi_new
                s3["phi_hip_deg"] = float(np.degrees(phi_new))
                s3["B_hip"] = B_new
                s3["M_hip"] = B_new.T
                s3["x_hip_board"] = B_new[:, 0].copy()
                s3["x_hip_upr"] = R_h0_s3 @ B_new[:, 0]
                s3["flipped_by_w_sign"] = True
                s4 = solve_stage4_hips_width(
                    streams_42, s2, s3, regimes, dt,
                    primary_band="strap_4_2hz",
                    chunk_s=vel_chunk_s,
                    detrend_mode="lin",
                    scale_mode=stage4_scale_mode,
                    segment_mask=segment_mask,
                )
    s5 = solve_stage5_u_mid(
        streams_42, s2, s3, regimes, dt,
        primary_band="strap_4_2hz",
        chunk_s=vel_chunk_s,
        detrend_mode="lin",
        cached_arr=s4.pop("_cache_arr_primary", None),
        segment_mask=segment_mask,
    )

    s0L = s0["sides"].get("L", {})
    s0R = s0["sides"].get("R", {})
    s1L = s1["sides"].get("L", {})
    s1R = s1["sides"].get("R", {})
    s2L = s2["sides"].get("L", {})
    s2R = s2["sides"].get("R", {})

    bp_ok_L = bool(s0L.get("available") and s0L.get("bend_plane_available") and (s0L.get("bend_sv12") or 0.0) >= OBS_MIN_BEND_SV12)
    bp_ok_R = bool(s0R.get("available") and s0R.get("bend_plane_available") and (s0R.get("bend_sv12") or 0.0) >= OBS_MIN_BEND_SV12)
    obs = {
        "stage0_L": bool(s0L.get("available")),
        "stage0_R": bool(s0R.get("available")),
        "stage0_both": bool(s0L.get("available") and s0R.get("available")),
        "stage0_bp_L": bp_ok_L,
        "stage0_bp_R": bp_ok_R,
        "stage1_L": bool(s1L.get("available")),
        "stage1_R": bool(s1R.get("available")),
        "stage1_any": bool(s1L.get("available") or s1R.get("available")),
        "stage2_L": bool(s2L.get("available")),
        "stage2_R": bool(s2R.get("available")),
        "stage2_both": bool(s2L.get("available") and s2R.get("available")),
        "stage3": bool(s3.get("available") and int(s3.get("n_legs_used", 0)) >= 2 and bp_ok_L and bp_ok_R),
        "stage4": bool(s4.get("available")),
        "stage5": bool(s5.get("available")),
    }
    obs["lower_body_mount_locked"] = bool(
        obs["stage0_both"] and obs["stage2_both"] and obs["stage3"] and obs["stage4"] and obs["stage5"]
    )
    obs["hips_width_locked"] = bool(obs["stage4"])
    obs["upper_leg_locked"] = bool(obs["stage2_both"])
    obs["lower_leg_locked"] = bool(obs["stage1_any"])

    obs_reasons = {
        "stage0_L": None if obs["stage0_L"] else s0L.get("reason"),
        "stage0_R": None if obs["stage0_R"] else s0R.get("reason"),
        "stage0_bp_L": None if bp_ok_L else (s0L.get("bend_plane_reason") or "low_bend_sv12"),
        "stage0_bp_R": None if bp_ok_R else (s0R.get("bend_plane_reason") or "low_bend_sv12"),
        "stage1_L": None if obs["stage1_L"] else s1L.get("reason"),
        "stage1_R": None if obs["stage1_R"] else s1R.get("reason"),
        "stage2_L": None if obs["stage2_L"] else s2L.get("reason"),
        "stage2_R": None if obs["stage2_R"] else s2R.get("reason"),
        "stage3": None if obs["stage3"] else (s3.get("reason") or "requires_bilateral_bend_planes"),
        "stage4": None if obs["stage4"] else s4.get("reason"),
        "stage5": None if obs["stage5"] else s5.get("reason"),
    }

    locked_params: dict[str, Any] = {}
    if obs["lower_body_mount_locked"]:
        w_hip = float(s4["hips_width_m"])
        u_mid_pelv = np.asarray(s5["u_mid_pelv_m"], dtype=np.float64).copy()
        u_mid_board = np.asarray(s5["u_mid_board_m"], dtype=np.float64).copy()
        M_hip = np.asarray(s3["M_hip"], dtype=np.float64).copy()
        B_hip = np.asarray(s3["B_hip"], dtype=np.float64).copy()
        x_hip_b = np.asarray(s3["x_hip_board"], dtype=np.float64).copy()
        u_hip_L_pelv = u_mid_pelv - np.array([0.5 * w_hip, 0.0, 0.0], dtype=np.float64)
        u_hip_R_pelv = u_mid_pelv + np.array([0.5 * w_hip, 0.0, 0.0], dtype=np.float64)
        u_hip_L_board = u_mid_board - 0.5 * w_hip * x_hip_b
        u_hip_R_board = u_mid_board + 0.5 * w_hip * x_hip_b
        dphi_L = float(s2L["dphi_rad"])
        dphi_R = float(s2R["dphi_rad"])
        dphi_kL = float(s0L["dphi_knee_rad"])
        dphi_kR = float(s0R["dphi_knee_rad"])

        M_by_slot = {
            "HIP": M_hip,
            "L_TH": np.asarray(s0L["M_th"], dtype=np.float64).copy(),
            "R_TH": np.asarray(s0R["M_th"], dtype=np.float64).copy(),
            "L_SH": np.asarray(s0L["M_an"], dtype=np.float64).copy(),
            "R_SH": np.asarray(s0R["M_an"], dtype=np.float64).copy(),
        }
        B_by_slot = {s: M.T.copy() for s, M in M_by_slot.items()}
        dphi_rel_rad = {
            "HIP": 0.0,
            "L_TH": dphi_L,
            "R_TH": dphi_R,
            "L_SH": wrap_rad(dphi_L + dphi_kL),
            "R_SH": wrap_rad(dphi_R + dphi_kR),
        }
        u_edges_board = {
            ("HIP", "L_TH"): (u_hip_L_board, np.asarray(s2L["u_th_hip_board"], dtype=np.float64).copy()),
            ("HIP", "R_TH"): (u_hip_R_board, np.asarray(s2R["u_th_hip_board"], dtype=np.float64).copy()),
            ("L_TH", "L_SH"): (
                np.asarray(s0L["u_th_knee_board"], dtype=np.float64).copy(),
                np.asarray(s0L["u_an_knee_board"], dtype=np.float64).copy(),
            ),
            ("R_TH", "R_SH"): (
                np.asarray(s0R["u_th_knee_board"], dtype=np.float64).copy(),
                np.asarray(s0R["u_an_knee_board"], dtype=np.float64).copy(),
            ),
        }
        u_edges_anat = {
            ("HIP", "L_TH"): (u_hip_L_pelv, M_by_slot["L_TH"] @ u_edges_board[("HIP", "L_TH")][1]),
            ("HIP", "R_TH"): (u_hip_R_pelv, M_by_slot["R_TH"] @ u_edges_board[("HIP", "R_TH")][1]),
            ("L_TH", "L_SH"): (
                M_by_slot["L_TH"] @ u_edges_board[("L_TH", "L_SH")][0],
                M_by_slot["L_SH"] @ u_edges_board[("L_TH", "L_SH")][1],
            ),
            ("R_TH", "R_SH"): (
                M_by_slot["R_TH"] @ u_edges_board[("R_TH", "R_SH")][0],
                M_by_slot["R_SH"] @ u_edges_board[("R_TH", "R_SH")][1],
            ),
        }
        locked_params = {
            "dphi_rel_rad": dphi_rel_rad,
            "M_by_slot": M_by_slot,
            "B_by_slot": B_by_slot,
            "u_edges_board": u_edges_board,
            "u_edges_anat": u_edges_anat,
            "u_mid_pelv_m": u_mid_pelv,
            "u_mid_board_m": u_mid_board,
            "hips_width_m": w_hip,
            "upper_leg_m": float(s2["upper_leg_length_mean_m"]),
            "upper_leg_L_m": float(s2L["upper_leg_length_m"]),
            "upper_leg_R_m": float(s2R["upper_leg_length_m"]),
            "lower_leg_rot_m": _safe_float(s1.get("lower_leg_rotating_length_mean_m")),
            "lower_leg_rot_L_m": _safe_float(s1L.get("lower_leg_rotating_length_m")) if s1L.get("available") else None,
            "lower_leg_rot_R_m": _safe_float(s1R.get("lower_leg_rotating_length_m")) if s1R.get("available") else None,
            "phi_hip_stand_rad": float(s3["phi_hip_rad"]),
        }
    else:
        locked_params = {
            "hips_width_m": _safe_float(s4.get("hips_width_m")) if obs["stage4"] else None,
            "upper_leg_m": _safe_float(s2.get("upper_leg_length_mean_m")) if obs["stage2_both"] else None,
            "lower_leg_rot_m": _safe_float(s1.get("lower_leg_rotating_length_mean_m")) if obs["stage1_any"] else None,
        }

    return {
        "available": True,
        "obs": obs,
        "obs_reasons": obs_reasons,
        "locked_params": locked_params,
        "stage0": s0,
        "stage1": s1,
        "stage2": s2,
        "stage3": s3,
        "stage4": s4,
        "stage5": s5,
        "turn_thr_dps": float(regimes["turn_thr_dps"]),
    }
