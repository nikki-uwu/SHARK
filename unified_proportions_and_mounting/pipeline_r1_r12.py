"""SHARK v4.0 R1-R12 End-to-End Pipeline Orchestrator.

Additive orchestrator over pipeline_r1_r7.py without modifying pipeline_r1_r4.py,
pipeline_r1_r7.py, viewer/, or any r1..r12 module.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from pipeline_r1_r4 import SENSORS, list_curated_recordings, run_pipeline_r1_r4
from pipeline_r1_r7 import run_pipeline_r1_r7
from r10_bad_segment_reject import run_r10_bad_segment_reject
from r11_flip_check import run_r11_flip_check
from r12_strap_offsets_obs import run_r12_strap_offsets_obs
from r5_regimes_autoid import run_r5_regimes_and_autoid
from r6_pose_balance import run_r6_pose_balance
from calibration_bones import merged_bones
from floor_sensitivity import check_floor_movements
from r7_coarse_search import run_r7_coarse_search
from r8_body_legs_solve import run_r8_body_legs_solve
from r9_arms_solve import run_r9_arms_solve

__all__ = [
    "run_pipeline_r1_r12",
    "run_pipeline_r1_r7",
    "run_pipeline_r1_r4",
    "load_canonical_bones_m",
    "load_meta_bones_m",
    "list_curated_recordings",
    "SENSORS",
]

_BASE_DIR = Path(__file__).resolve().parent
_ETALON_PATH = _BASE_DIR.parent / "etalon" / "user_proportions.json"
if not _ETALON_PATH.exists():
    for _par in _BASE_DIR.parents:
        _cand = _par / "etalon" / "user_proportions.json"
        if _cand.exists():
            _ETALON_PATH = _cand
            break


def load_canonical_bones_m(user_name: str = "nikki") -> dict[str, float]:
    """Load canonical boneOffsets (read-only) from etalon/user_proportions.json."""
    data = json.loads(_ETALON_PATH.read_text(encoding="utf-8"))
    users = data.get("users", {})
    if user_name not in users:
        raise KeyError(f"Unknown user {user_name!r} in {_ETALON_PATH} (available: {sorted(users)})")
    bo = users[user_name]["boneOffsets"]
    return {
        k: float(v)
        for k, v in bo.items()
        if isinstance(v, (int, float)) and math.isfinite(float(v))
    }


def load_meta_bones_m(slimebin_path: str | Path) -> dict[str, float] | None:
    """Load companion .meta.json boneOffsets (preserving footShift), or None if absent."""
    p = Path(slimebin_path).with_suffix(".meta.json")
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    bo = data.get("boneOffsets")
    if not isinstance(bo, dict):
        return None
    out = {
        k: float(v)
        for k, v in bo.items()
        if isinstance(v, (int, float)) and math.isfinite(float(v))
    }
    return out if out else None


def _nan_safe_spline_interp(t_grid: np.ndarray, y: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    fin = np.isfinite(y)
    out = np.full(t_q.shape, np.nan, dtype=np.float64)
    if int(np.sum(fin)) < 4:
        if int(np.sum(fin)) >= 2:
            out[:] = np.interp(t_q, t_grid[fin], y[fin])
        return out
    cs = CubicSpline(t_grid[fin], y[fin], bc_type="natural", extrapolate=True)
    vals = cs(t_q)
    # Propagate NaNs on samples whose nearest source sample is NaN
    idx_n = np.clip(np.round(np.interp(t_q, t_grid, np.arange(t_grid.size))).astype(np.int64), 0, t_grid.size - 1)
    vals[~fin[idx_n]] = np.nan
    return vals


def _nan_safe_slerp_mat3(t_grid: np.ndarray, R_arr: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    """Vectorized SO(3) Slerp shift with finite+det>0.5, monotonic dedup, clamp, and NaN guards."""
    from scipy.spatial.transform import Rotation, Slerp

    n = t_grid.size
    out = np.full(R_arr.shape, np.nan, dtype=np.float64)
    fin_m = np.all(np.isfinite(R_arr), axis=(1, 2)) & np.isfinite(t_grid)
    if np.any(fin_m):
        dets = np.linalg.det(R_arr[fin_m])
        ok_det = np.isfinite(dets) & (dets > 0.5)
        if not np.all(ok_det):
            fin_idx = np.flatnonzero(fin_m)
            fin_m[fin_idx[~ok_det]] = False
    n_fin = int(np.sum(fin_m))
    if n_fin == 0:
        return out
    if n_fin == 1:
        idx_only = int(np.flatnonzero(fin_m)[0])
        idx_n = np.clip(np.round(np.interp(t_q, t_grid, np.arange(n))).astype(np.int64), 0, n - 1)
        out[fin_m[idx_n]] = R_arr[idx_only]
        return out

    t_v = np.asarray(t_grid[fin_m], dtype=np.float64)
    R_v = np.asarray(R_arr[fin_m], dtype=np.float64)
    # Enforce strictly increasing timestamps (Slerp requires strict monotonicity)
    if np.any(np.diff(t_v) <= 0.0):
        order = np.argsort(t_v, kind="mergesort")
        t_v = t_v[order]
        R_v = R_v[order]
        keep = np.concatenate(([True], np.diff(t_v) > 1e-12))
        t_v = t_v[keep]
        R_v = R_v[keep]
        if t_v.size < 2:
            idx_n = np.clip(np.round(np.interp(t_q, t_grid, np.arange(n))).astype(np.int64), 0, n - 1)
            out[fin_m[idx_n]] = R_v[0]
            return out

    # Vectorized Slerp on clamped query timestamps [t_v[0], t_v[-1]]
    t_qc = np.clip(t_q, t_v[0], t_v[-1])
    rot_v = Rotation.from_matrix(R_v)
    res = Slerp(t_v, rot_v)(t_qc).as_matrix()

    # Propagate NaNs on samples whose nearest source sample is NaN (matches _nan_safe_spline_interp)
    idx_n = np.clip(np.round(np.interp(t_q, t_grid, np.arange(n))).astype(np.int64), 0, n - 1)
    res[~fin_m[idx_n]] = np.nan
    return res


def _rot_y_vec_batch_local(ang: float, v: np.ndarray) -> np.ndarray:
    c = math.cos(ang)
    s = math.sin(ang)
    out = np.empty_like(v, dtype=np.float64)
    out[:, 0] = c * v[:, 0] + s * v[:, 2]
    out[:, 1] = v[:, 1]
    out[:, 2] = -s * v[:, 0] + c * v[:, 2]
    return out


def _rot_y_mat_local(ang: float) -> np.ndarray:
    c = math.cos(ang)
    s = math.sin(ang)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _pearson_flat(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(aa) & np.isfinite(bb)
    if int(np.count_nonzero(ok)) < 20:
        return 0.0
    xa = aa[ok] - float(np.mean(aa[ok]))
    xb = bb[ok] - float(np.mean(bb[ok]))
    da = float(np.linalg.norm(xa))
    db = float(np.linalg.norm(xb))
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return float(np.dot(xa, xb) / (da * db))


def _eval_run_splines(
    t_grid: np.ndarray,
    y_mat: np.ndarray,
    t_q: np.ndarray,
    run_splines: list[tuple[float, float, CubicSpline]],
) -> np.ndarray:
    out = np.full((t_q.size, y_mat.shape[1]), np.nan, dtype=np.float64)
    for t0_r, t1_r, sp in run_splines:
        m = (t_q >= t0_r) & (t_q <= t1_r)
        if np.any(m):
            out[m] = sp(t_q[m])
    return out


def _build_run_splines(
    t_grid: np.ndarray,
    y_mat: np.ndarray,
    valid_mask: np.ndarray,
) -> list[tuple[float, float, CubicSpline]]:
    idx = np.flatnonzero(valid_mask & np.all(np.isfinite(y_mat), axis=1))
    if idx.size < 4:
        return []
    splits = np.where(np.diff(idx) > 1)[0] + 1
    out: list[tuple[float, float, CubicSpline]] = []
    for run in np.split(idx, splits):
        if run.size < 4:
            continue
        sp = CubicSpline(t_grid[run], y_mat[run], axis=0, bc_type="natural", extrapolate=False)
        out.append((float(t_grid[run[0]]), float(t_grid[run[-1]]), sp))
    return out


def _estimate_head_chest_pose_lead_tau(
    pipe: dict[str, Any],
    *,
    max_lag_ms: int = 80,
    step_ms: int = 2,
    min_samples: int = 200,
    min_duration_s: float = 2.0,
    min_ch_acc_std: float = 0.15,
    min_corr: float = 0.45,
    min_drop_frac: float = 0.03,
    max_lever_m: float = 0.45,
    ridge: float = 1e-6,
) -> dict[str, Any]:
    """Velocity-free HEAD pose-derived accel vs CHEST IMU accel timing estimator.

    Uses R3 body_3_5hz HEAD (a_hmd, K_hmd) and CHEST (a_ch, K_ch) with zero
    OpenVR velocity streams. Fits free (u_hd, u_ch) by linear LS at each lag
    in [-max_lag_ms, +max_lag_ms] step step_ms:
      a_hmd(t + tau) + K_hmd(t + tau) @ u_hd - (a_ch_w(t) + K_ch_w(t) @ u_ch) = 0
    Any constant CHEST mounting rotation R_stand @ r_right is absorbed into
    the free vector u_ch without changing ||u_ch||.
    Sign convention: tau_s < 0 means HMD leads IMU (sample HMD at t + tau_s).
    """
    from scipy.ndimage import binary_erosion
    from r3_filter_bank import d2_uniform_chunked

    meta = pipe.get("meta", {})
    fmt = str(meta.get("format", ""))
    out: dict[str, Any] = {
        "format": fmt,
        "method": "head_chest_free_ls_lever",
        "available": False,
        "tau_s_by_slot": {"HEAD": 0.0, "L_CTRL": 0.0, "R_CTRL": 0.0},
        "details": {},
    }

    def _reject(reason: str, **extra: Any) -> dict[str, Any]:
        det: dict[str, Any] = {"used": False, "reason": reason}
        det.update(extra)
        out["details"]["HEAD"] = det
        return out

    t_grid = np.asarray(pipe.get("t_grid_s", np.zeros(0)), dtype=np.float64)
    n_grid = int(t_grid.size)
    if n_grid < min_samples:
        return _reject("too_few_samples", n_grid=n_grid)
    dt_s = float(pipe.get("dt_s", float(np.median(np.diff(t_grid)))))
    if not (math.isfinite(dt_s) and 0.001 <= dt_s <= 0.025):
        return _reject("unsupported_rate", dt_s=round(dt_s, 6))
    dur_s = float(t_grid[-1] - t_grid[0])
    if dur_s < min_duration_s:
        return _reject("too_short", duration_s=round(dur_s, 3))

    body_b = (pipe.get("copies") or {}).get("body_3_5hz") or {}
    if "HEAD" not in body_b or "CHEST" not in body_b:
        return _reject("missing_head_or_chest")
    m_body = (((pipe.get("r6") or {}).get("band_masks") or {}).get("masks") or {}).get("body_3_5hz") or {}
    if "HEAD" not in m_body or "CHEST" not in m_body:
        return _reject("missing_band_masks")

    a_hmd_raw = np.asarray(body_b["HEAD"]["lin_acc"], dtype=np.float64)
    R_lin_hmd = np.asarray(body_b["HEAD"]["R_lin"], dtype=np.float64)
    chunk_hmd = np.asarray(body_b["HEAD"]["chunk_ok"], dtype=bool)
    K_hmd_raw = d2_uniform_chunked(R_lin_hmd, chunk_hmd, dt=dt_s)

    a_ch_raw = np.asarray(body_b["CHEST"]["lin_acc"], dtype=np.float64)
    R_lin_ch = np.asarray(body_b["CHEST"]["R_lin"], dtype=np.float64)
    chunk_ch = np.asarray(body_b["CHEST"]["chunk_ok"], dtype=bool)
    K_ch_raw = d2_uniform_chunked(R_lin_ch, chunk_ch, dt=dt_s)

    out["available"] = True

    head_dok = (
        np.asarray(m_body["HEAD"]["deriv_ok"], dtype=bool)
        & np.all(np.isfinite(a_hmd_raw), axis=1)
        & np.all(np.isfinite(K_hmd_raw), axis=(1, 2))
    )
    ch_dok = (
        np.asarray(m_body["CHEST"]["deriv_ok"], dtype=bool)
        & np.all(np.isfinite(a_ch_raw), axis=1)
        & np.all(np.isfinite(K_ch_raw), axis=(1, 2))
    )

    # Exclude controller-near-HMD frames (< 0.25 m) to avoid hand-tracking interference
    geom = (pipe.get("copies") or {}).get("geom") or {}
    hand_near = np.zeros(n_grid, dtype=bool)
    if "HEAD" in geom:
        p_hd = np.asarray(geom["HEAD"].get("pos_xyz_m", np.zeros((0, 3))), dtype=np.float64)
        if p_hd.shape == (n_grid, 3):
            hd_fin = np.all(np.isfinite(p_hd), axis=1)
            for h_slot in ("L_CTRL", "R_CTRL"):
                if h_slot not in geom:
                    continue
                ph = np.asarray(geom[h_slot].get("pos_xyz_m", np.zeros((0, 3))), dtype=np.float64)
                if ph.shape != (n_grid, 3):
                    continue
                hm = geom[h_slot].get("observed_mask")
                hobs = np.asarray(hm, dtype=bool) if hm is not None and len(hm) == n_grid else np.ones(n_grid, dtype=bool)
                okp = hd_fin & hobs & np.all(np.isfinite(ph), axis=1)
                if np.any(okp):
                    d = np.linalg.norm(ph[okp] - p_hd[okp], axis=1)
                    hand_near[np.flatnonzero(okp)[d < 0.25]] = True

    margin = int(math.ceil((float(max_lag_ms) + 5.0) * 1e-3 / dt_s)) + 2
    head_safe = binary_erosion(head_dok, structure=np.ones(2 * margin + 1, dtype=bool), border_value=0)
    idx_all = np.flatnonzero(head_safe & ch_dok & (~hand_near))
    if idx_all.size < min_samples:
        return _reject("too_few_valid_pairs", n_valid=int(idx_all.size))

    # Subsample evenly only if extremely long to keep runtime bounded while retaining full dynamics
    if idx_all.size > 15000:
        idx_eval = idx_all[::max(1, idx_all.size // 15000)]
    else:
        idx_eval = idx_all

    r7 = pipe.get("r7") or {}
    phi_ch = float((r7.get("phi_init_rad") or {}).get("CHEST", 0.0))
    if not math.isfinite(phi_ch):
        phi_ch = 0.0
    ry_ch = _rot_y_mat_local(phi_ch)
    a_ch_w = _rot_y_vec_batch_local(phi_ch, a_ch_raw[idx_eval])
    K_ch_w = np.einsum("ij,tjk->tik", ry_ch, K_ch_raw[idx_eval])

    ch_centered = a_ch_w - np.mean(a_ch_w, axis=0, keepdims=True)
    ch_acc_std = float(np.sqrt(np.mean(np.sum(ch_centered * ch_centered, axis=1))))
    if not math.isfinite(ch_acc_std) or ch_acc_std < min_ch_acc_std:
        return _reject(
            "low_accel_excitation",
            n_valid=int(idx_all.size),
            ch_acc_std_mps2=round(ch_acc_std, 4),
        )

    # Precompute run-wise natural CubicSplines for HEAD a and flattened K (zero cross-gap bleed)
    hmd_feat = np.hstack([a_hmd_raw, K_hmd_raw.reshape(n_grid, 9)])
    spl_runs = _build_run_splines(t_grid, hmd_feat, head_dok)
    if not spl_runs:
        return _reject("no_valid_head_runs", n_valid=int(idx_all.size))

    t_eval = t_grid[idx_eval]
    lags_ms = np.arange(-int(max_lag_ms), int(max_lag_ms) + 1, int(step_ms), dtype=np.int64)
    n_e = int(idx_eval.size)
    K_ch_flat = K_ch_w.reshape(3 * n_e, 3)
    A = np.empty((3 * n_e, 6), dtype=np.float64)
    A[:, 3:6] = -K_ch_flat
    eye6 = float(ridge) * np.eye(6, dtype=np.float64)

    rms_curve: list[float] = []
    sol_list: list[tuple[np.ndarray, np.ndarray]] = []
    ry_list: list[float] = []
    rxz_list: list[float] = []

    for lag_ms in lags_ms:
        t_q = t_eval + float(lag_ms) * 1e-3
        hq = _eval_run_splines(t_grid, hmd_feat, t_q, spl_runs)
        if not np.all(np.isfinite(hq)):
            rms_curve.append(float("inf"))
            sol_list.append((np.zeros(3), np.zeros(3)))
            ry_list.append(0.0)
            rxz_list.append(0.0)
            continue
        a_h = hq[:, 0:3]
        K_h = hq[:, 3:12].reshape(n_e, 3, 3)
        A[:, 0:3] = K_h.reshape(3 * n_e, 3)
        b = (a_ch_w - a_h).reshape(3 * n_e)
        H = A.T @ A + eye6
        try:
            sol = np.linalg.solve(H, A.T @ b)
        except np.linalg.LinAlgError:
            rms_curve.append(float("inf"))
            sol_list.append((np.zeros(3), np.zeros(3)))
            ry_list.append(0.0)
            rxz_list.append(0.0)
            continue
        u_hd = sol[0:3]
        u_ch = sol[3:6]
        a_h_comp = a_h + K_h @ u_hd
        a_c_comp = a_ch_w + K_ch_w @ u_ch
        res = a_h_comp - a_c_comp
        rms = float(np.sqrt(np.mean(np.sum(res * res, axis=1))))
        rms_curve.append(rms)
        sol_list.append((u_hd, u_ch))
        ry_list.append(_pearson_flat(a_h_comp[:, 1], a_c_comp[:, 1]))
        rxz_list.append(_pearson_flat(a_h_comp[:, [0, 2]], a_c_comp[:, [0, 2]]))

    arr = np.asarray(rms_curve, dtype=np.float64)
    i0_matches = np.where(lags_ms == 0)[0]
    if i0_matches.size == 0 or not np.all(np.isfinite(arr)):
        return _reject("invalid_lag_curve", n_valid=int(idx_all.size))
    i0 = int(i0_matches[0])
    i_best = int(np.argmin(arr))
    best_ms = int(lags_ms[i_best])
    rms_0 = float(arr[i0])
    rms_best = float(arr[i_best])
    drop_frac = (rms_0 - rms_best) / max(rms_0, 1e-9)
    u_hd_b, u_ch_b = sol_list[i_best]
    u_hd_norm = float(np.linalg.norm(u_hd_b))
    u_ch_norm = float(np.linalg.norm(u_ch_b))
    r_y_best = float(ry_list[i_best])
    r_xz_best = float(rxz_list[i_best])

    common = {
        "n_valid": int(idx_all.size),
        "n_eval": n_e,
        "best_ms": best_ms,
        "rms_0_mps2": round(rms_0, 4),
        "rms_best_mps2": round(rms_best, 4),
        "drop_frac": round(drop_frac, 4),
        "ch_acc_std_mps2": round(ch_acc_std, 4),
        "r_y_best": round(r_y_best, 3),
        "r_xz_best": round(r_xz_best, 3),
        "u_hd_norm_m": round(u_hd_norm, 4),
        "u_ch_norm_m": round(u_ch_norm, 4),
        "u_hd_m": [round(float(v), 4) for v in u_hd_b],
        "u_ch_m": [round(float(v), 4) for v in u_ch_b],
    }

    if not (-int(max_lag_ms) < best_ms < int(max_lag_ms)):
        return _reject("boundary_minimum", **common)
    if not (math.isfinite(u_hd_norm) and math.isfinite(u_ch_norm) and u_hd_norm <= max_lever_m and u_ch_norm <= max_lever_m):
        return _reject("lever_out_of_bounds", **common)
    if r_y_best < min_corr or r_xz_best < min_corr:
        return _reject("low_correlation", **common)
    if drop_frac < min_drop_frac:
        return _reject("no_significant_lead", **common)

    tau_s = float(best_ms) * 1e-3
    out["tau_s_by_slot"]["HEAD"] = tau_s
    out["details"]["HEAD"] = {
        "used": True,
        "reason": "ok",
        "tau_s": tau_s,
        **common,
    }
    return out


def _shift_optical_tau_in_pipe(r1_r4: dict[str, Any], tau_s: float | dict[str, float]) -> dict[str, Any]:
    """Optical timestamp shift (tau < 0 => optical leads IMU). Supports scalar or per-slot dict.

    Uses exact vectorized SO(3) Slerp for proper rotation fields (R_so3, R_raw, R_world, rot_mat)
    while strictly preserving unprojected component spline interpolation for R_lin.
    """
    if isinstance(tau_s, dict):
        if all(abs(float(v)) < 1e-12 for v in tau_s.values()):
            return r1_r4
        tau_map = {k: float(tau_s.get(k, 0.0)) for k in ("HEAD", "L_CTRL", "R_CTRL")}
    else:
        if abs(float(tau_s)) < 1e-12:
            return r1_r4
        tau_map = {k: float(tau_s) for k in ("HEAD", "L_CTRL", "R_CTRL")}
    out = copy.deepcopy(r1_r4)
    t_grid = np.asarray(out["t_grid_s"], dtype=np.float64)
    opt_slots = ("HEAD", "L_CTRL", "R_CTRL")
    for bdict in out.get("copies", {}).values():
        if not isinstance(bdict, dict):
            continue
        for k in opt_slots:
            tk = tau_map.get(k, 0.0)
            if abs(tk) < 1e-12:
                continue
            v = bdict.get(k)
            if not isinstance(v, dict):
                continue
            t_q = np.clip(t_grid + tk, t_grid[0], t_grid[-1])
            oob = (t_grid + tk < t_grid[0] - 1e-9) | (t_grid + tk > t_grid[-1] + 1e-9)
            for fld, arr in list(v.items()):
                if not isinstance(arr, np.ndarray) or arr.shape[0] != t_grid.size:
                    continue
                if np.issubdtype(arr.dtype, np.bool_):
                    idx = np.clip(np.round(np.interp(t_q, t_grid, np.arange(t_grid.size))).astype(np.int64), 0, t_grid.size - 1)
                    shifted_b = arr[idx].copy()
                    if fld in ("chunk_ok", "observed_mask", "deriv_observed_mask") and np.any(oob):
                        shifted_b[oob] = False
                    v[fld] = shifted_b
                elif np.issubdtype(arr.dtype, np.floating):
                    if arr.ndim == 1:
                        v[fld] = _nan_safe_spline_interp(t_grid, arr, t_q)
                    elif arr.ndim == 2:
                        res = np.empty_like(arr, dtype=np.float64)
                        for j in range(arr.shape[1]):
                            res[:, j] = _nan_safe_spline_interp(t_grid, arr[:, j], t_q)
                        v[fld] = res
                    elif arr.ndim == 3:
                        if fld in ("R_so3", "R_raw", "R_world", "rot_mat"):
                            v[fld] = _nan_safe_slerp_mat3(t_grid, arr, t_q)
                        else:
                            res = np.empty_like(arr, dtype=np.float64)
                            for j in range(arr.shape[1]):
                                for l in range(arr.shape[2]):
                                    res[:, j, l] = _nan_safe_spline_interp(t_grid, arr[:, j, l], t_q)
                            v[fld] = res
    # Keep R4 boolean C1b controller glide mask aligned on optical shift (nearest neighbor)
    cfm_in = out.get("ctrl_fault_mask")
    if isinstance(cfm_in, dict):
        cfm_new: dict[str, np.ndarray] = {}
        for k, mk in cfm_in.items():
            tk = tau_map.get(k, 0.0)
            arr_m = np.asarray(mk, dtype=bool)
            if abs(tk) < 1e-12 or arr_m.shape[0] != t_grid.size:
                cfm_new[k] = arr_m.copy()
                continue
            t_q = np.clip(t_grid + tk, t_grid[0], t_grid[-1])
            oob = (t_grid + tk < t_grid[0] - 1e-9) | (t_grid + tk > t_grid[-1] - 1e-9)
            idx_n = np.clip(np.rint(np.interp(t_q, t_grid, np.arange(t_grid.size, dtype=np.float64))).astype(np.int64), 0, t_grid.size - 1)
            mk_s = arr_m[idx_n].copy()
            mk_s[oob] = False
            cfm_new[k] = mk_s
        out["ctrl_fault_mask"] = cfm_new
    return out


def run_pipeline_r1_r12(
    slimebin_path: str,
    *,
    calibrated_bones_m: dict[str, float] | None = None,
    prior_straps_m: dict[str, dict[str, Any]] | None = None,
    scale_source: str = "none",
    run_autoid: bool = True,
    shuffle_seed: int | None = None,
    run_r10: bool = True,
    run_r11: bool = True,
    run_r12: bool = True,
    # Base Layer (verified math & export fixes; R1_HEAD decoupled by default)
    r1_head_coupled: bool = False,
    vp_b4_with_dxdz: bool = True,
    fix_r3_partial_ds: bool = True,
    iso_cauchy_svf: bool = True,
    # Drift-spline physical reform
    r8_drift_model: str = "linear_short",
    r8_drift_short_max_s: float = 150.0,
    r8_drift_rate_prior_dpm: float = 1.5,
    r9_drift_model: str = "linear_short",
    r9_drift_short_max_s: float = 150.0,
    r9_drift_rate_prior_dpm: float = 1.5,
    # Global-yaw architecture defaults (BASE_NO_R1_R9Z)
    r5_hc_sigma_mps2: float = 0.25,
    r5_int_sigma_mps2: float = 0.25,
    r2_global_yaw_mode: str = "coupled",
    r6_mode: str = "default",
    # Opt-in pure OpenVR pose-vs-vel optical lead tau estimator (legacy full-pipe shift)
    use_openvr_pose_lead_tau: bool = False,
    # Explicit HEAD-only optical lead mode for R8 ("off", "head_svf", "head_r8").
    # Leaves L_CTRL/R_CTRL and R1..R7 untouched unless use_openvr_pose_lead_tau=True
    # or optical_tau_s != 0.0.
    head_optical_lead_mode: str = "head_r8",
    # Diagnostic-only manual optical time-shift knob (strictly 0.0 by default)
    optical_tau_s: float = 0.0,
    r8_kwargs: dict[str, Any] | None = None,
    r9_kwargs: dict[str, Any] | None = None,
    r10_kwargs: dict[str, Any] | None = None,
    r11_kwargs: dict[str, Any] | None = None,
    r12_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run R1..R7 -> R8 -> R9 -> [R10] -> [R11] -> [R12] additively.

    Leaves R1..R7 keys and arrays unmutated. Attaches r8, r9, r10, r11, r12,
    r8_final, r9_final, timings_s, and summary.
    """
    t0 = time.perf_counter()

    if head_optical_lead_mode not in ("off", "head_svf", "head_r8"):
        raise ValueError(f"Unknown head_optical_lead_mode: {head_optical_lead_mode!r}")

    # Stages R1..R7 (tau = 0 default; velocity-free HEAD-CHEST pose lead estimator in head_r8/head_svf)
    openvr_tau_info: dict[str, Any] | None = None
    openvr_pipe_shifted = False
    controllers_tau_shifted = False
    eff_optical_tau_s = float(optical_tau_s)
    max_abs_optical_tau_s = abs(eff_optical_tau_s)
    if (not use_openvr_pose_lead_tau) and abs(eff_optical_tau_s) < 1e-12:
        out = run_pipeline_r1_r7(
            str(slimebin_path),
            calibrated_bones_m=calibrated_bones_m,
            scale_source=scale_source,
            run_autoid=run_autoid,
            shuffle_seed=shuffle_seed,
        )
        if head_optical_lead_mode != "off":
            openvr_tau_info = _estimate_head_chest_pose_lead_tau(out)
        t_r1_r7 = dict(out.get("r5_r7_timings_s", {}))
    else:
        openvr_pipe_shifted = True
        ta = time.perf_counter()
        out = run_pipeline_r1_r4(str(slimebin_path))
        if use_openvr_pose_lead_tau:
            # Estimate velocity-free HEAD-CHEST lead from unshifted R5..R7, then shift HEAD only.
            r5_tmp = run_r5_regimes_and_autoid(out, run_autoid=run_autoid, shuffle_seed=shuffle_seed)
            r6_tmp = run_r6_pose_balance(out, r5_tmp)
            r7_tmp = run_r7_coarse_search(out, r5_tmp, r6_tmp, calibrated_bones_m=calibrated_bones_m, scale_source=scale_source)
            tmp_pipe = dict(out)
            tmp_pipe["r5"] = r5_tmp
            tmp_pipe["r6"] = r6_tmp
            tmp_pipe["r7"] = r7_tmp
            openvr_tau_info = _estimate_head_chest_pose_lead_tau(tmp_pipe)
            tau_map = openvr_tau_info["tau_s_by_slot"]
            eff_optical_tau_s = float(tau_map.get("HEAD", 0.0))
            max_abs_optical_tau_s = max(
                (abs(float(v)) for v in tau_map.values()),
                default=0.0,
            )
            controllers_tau_shifted = False
            out = _shift_optical_tau_in_pipe(out, tau_map)
        else:
            controllers_tau_shifted = bool(abs(eff_optical_tau_s) >= 1e-12)
            out = _shift_optical_tau_in_pipe(out, eff_optical_tau_s)
        t_r1_r4 = time.perf_counter() - ta
        ta = time.perf_counter()
        r5 = run_r5_regimes_and_autoid(out, run_autoid=run_autoid, shuffle_seed=shuffle_seed)
        t_r5 = time.perf_counter() - ta
        ta = time.perf_counter()
        r6 = run_r6_pose_balance(out, r5)
        t_r6 = time.perf_counter() - ta
        ta = time.perf_counter()
        r7 = run_r7_coarse_search(out, r5, r6, calibrated_bones_m=calibrated_bones_m, scale_source=scale_source)
        t_r7 = time.perf_counter() - ta
        out["r5"] = r5
        out["r6"] = r6
        out["r7"] = r7
        t_r1_r7 = {"r1_r4": t_r1_r4, "r5": t_r5, "r6": t_r6, "r7": t_r7}
        out["r5_r7_timings_s"] = dict(t_r1_r7, total=t_r1_r4 + t_r5 + t_r6 + t_r7)
    out["openvr_pose_lead_tau"] = openvr_tau_info
    out["openvr_pipe_shifted"] = bool(openvr_pipe_shifted)
    out["head_optical_lead_mode"] = str(head_optical_lead_mode)
    out["controllers_tau_shifted"] = bool(controllers_tau_shifted)
    out["max_abs_optical_tau_s"] = float(max_abs_optical_tau_s)

    eff_r8_kw: dict[str, Any] = {
        "r1_head_coupled": r1_head_coupled,
        "vp_b4_with_dxdz": vp_b4_with_dxdz,
        "fix_r3_partial_ds": fix_r3_partial_ds,
        "iso_cauchy_svf": iso_cauchy_svf,
        "r8_drift_model": r8_drift_model,
        "r8_drift_short_max_s": r8_drift_short_max_s,
        "r8_drift_rate_prior_dpm": r8_drift_rate_prior_dpm,
        "r5_hc_sigma_mps2": r5_hc_sigma_mps2,
        "r5_int_sigma_mps2": r5_int_sigma_mps2,
        "r2_global_yaw_mode": r2_global_yaw_mode,
        "r6_mode": r6_mode,
        "optical_tau_s": eff_optical_tau_s,
        "head_optical_lead_mode": head_optical_lead_mode,
    }
    if r8_kwargs:
        eff_r8_kw.update(r8_kwargs)

    eff_r9_kw: dict[str, Any] = {
        "r9_drift_model": r9_drift_model,
        "r9_drift_short_max_s": r9_drift_short_max_s,
        "r9_drift_rate_prior_dpm": r9_drift_rate_prior_dpm,
    }
    if r9_kwargs:
        eff_r9_kw.update(r9_kwargs)

    # Stage R8: Body + Legs joint solve
    ts = time.perf_counter()
    r8 = run_r8_body_legs_solve(
        out,
        calibrated_bones_m=calibrated_bones_m,
        **eff_r8_kw,
    )
    out["r8_head_tau_mode"] = str(r8.get("r8_head_tau_mode", head_optical_lead_mode))
    out["r8_hc_tau_s"] = float(r8.get("r8_hc_tau_s", 0.0))
    out["r8_r1_tau_s"] = float(r8.get("r8_r1_tau_s", 0.0))
    t_r8 = time.perf_counter() - ts

    # Stage R9: Decoupled Left/Right Arms solve
    ts = time.perf_counter()
    r9 = run_r9_arms_solve(
        out,
        r8,
        calibrated_bones_m=calibrated_bones_m,
        **eff_r9_kw,
    )
    t_r9 = time.perf_counter() - ts

    r8_cur: dict[str, Any] = r8
    r9_cur: dict[str, Any] = r9
    seg_mask = None

    # Stage R10: Bad-segment / slip rejection
    r10: dict[str, Any] | None = None
    t_r10 = 0.0
    if run_r10:
        ts = time.perf_counter()
        r10 = run_r10_bad_segment_reject(
            out,
            r8,
            r9,
            calibrated_bones_m=calibrated_bones_m,
            **(r10_kwargs or {}),
        )
        t_r10 = time.perf_counter() - ts
        r8_cur = r10["r8_out"]
        r9_cur = r10["r9_out"]
        seg_mask = r10["segment_mask"]

    # Stage R11: 180-deg flip check & escape
    r11: dict[str, Any] | None = None
    t_r11 = 0.0
    if run_r11:
        ts = time.perf_counter()
        r11 = run_r11_flip_check(
            out,
            r8_cur,
            r9_cur,
            calibrated_bones_m=calibrated_bones_m,
            segment_mask=seg_mask,
            **(r11_kwargs or {}),
        )
        t_r11 = time.perf_counter() - ts
        r8_cur = r11["r8_out"]
        r9_cur = r11["r9_out"]

    # Conditional 3-part physical floor-uncertainty guard (FTS only)
    r8_cur = check_floor_movements(out, r8_cur, r10)

    # Stage R12: Strap offsets polish & dual observability / TSVD export
    r12: dict[str, Any] | None = None
    t_r12 = 0.0
    attachment_stale = r10.get("attachment_stale_at_end") if r10 is not None else None
    slip_warnings_r10 = r10.get("slip_warnings") if r10 is not None else None
    if run_r12:
        ts = time.perf_counter()
        r12_kw_eff = dict(r12_kwargs or {})
        if attachment_stale is not None and "attachment_stale_at_end" not in r12_kw_eff:
            r12_kw_eff["attachment_stale_at_end"] = attachment_stale
        if slip_warnings_r10 is not None and "slip_warnings" not in r12_kw_eff:
            r12_kw_eff["slip_warnings"] = slip_warnings_r10
        r12 = run_r12_strap_offsets_obs(
            out,
            r8_cur,
            r9_cur,
            r11,
            prior_straps_m=prior_straps_m,
            calibrated_bones_m=calibrated_bones_m,
            segment_mask=seg_mask,
            **r12_kw_eff,
        )
        t_r12 = time.perf_counter() - ts

    total_s = time.perf_counter() - t0
    timings_s = {
        "r1_r4": float(t_r1_r7.get("r1_r4", 0.0)),
        "r5": float(t_r1_r7.get("r5", 0.0)),
        "r6": float(t_r1_r7.get("r6", 0.0)),
        "r7": float(t_r1_r7.get("r7", 0.0)),
        "r8": float(t_r8),
        "r9": float(t_r9),
        "r10": float(t_r10),
        "r11": float(t_r11),
        "r12": float(t_r12),
        "total": float(total_s),
    }

    r10_slips = r10.get("cusum_slips", []) if r10 is not None else []
    r10_rejected = r10.get("rejected_bouts", []) if r10 is not None else []
    r10_slip_warnings = list(r10.get("slip_warnings", [])) if r10 is not None else []
    r10_stale = dict(r10.get("attachment_stale_at_end", {})) if r10 is not None else {}

    summary = {
        "mode": r8_cur.get("mode", "auto_mount" if calibrated_bones_m is not None else "fts"),
        "eye_height_m": float(r8_cur.get("eye_height_m", float("nan"))),
        "y_floor_m": float(r8_cur.get("y_floor_m", float("nan"))),
        "psi_body0_deg": float(r8_cur.get("psi_body0_deg", float("nan"))),
        "psi_body0_export_deg": (
            float(r12.get("psi_body0_export_deg", float("nan")))
            if r12 is not None
            else float(r8_cur.get("psi_body0_deg", float("nan")))
        ),
        "global_heading_status": (
            r12.get("global_heading_status", "skipped")
            if r12 is not None
            else "skipped"
        ),
        "local_obs_count": int(r12.get("local_obs_count", 0)) if r12 is not None else 0,
        "arms_solved": list(r9_cur.get("arms_solved", [])),
        "n_escapes": int(r11.get("n_escapes", 0)) if r11 is not None else 0,
        "local_hc_tau_s": float(r8_cur.get("r8_hc_tau_s", 0.0)),
        "lying_only_clip": bool(r8_cur.get("r_stand_meta", {}).get("lying_only_clip", False)),
        "mount_usable": not bool(r8_cur.get("r_stand_meta", {}).get("lying_only_clip", False)),
        "floor_status": str(r8_cur.get("floor_status", "FREE_FLOOR_DISABLED")),
        "floor_height_warning": bool(r8_cur.get("floor_height_warning", False)),
        "r10_slips": r10_slips,
        "r10_rejected": r10_rejected,
        "slip_warnings": r10_slip_warnings,
        "attachment_stale_at_end": r10_stale,
        "z2_ambiguous_slots": list(r11.get("z2_ambiguous_slots", [])) if r11 is not None else [],
        "wall_s": float(total_s),
    }

    out["accel_bias"] = dict(out.get("accel_bias", {}))
    out["r8"] = r8
    out["r9"] = r9
    out["r10"] = r10
    out["r11"] = r11
    out["r12"] = r12
    out["r8_final"] = r8_cur
    out["r9_final"] = r9_cur
    out["bones_m"] = merged_bones(r8_cur, r9_cur, calibrated_bones_m)
    out["timings_s"] = timings_s
    out["summary"] = summary
    return out
