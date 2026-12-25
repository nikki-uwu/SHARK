"""Prototype v3.1 R1-R12 End-to-End Pipeline Orchestrator.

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


def _estimate_openvr_pose_lead_tau(
    r1_r4: dict[str, Any],
    *,
    max_lag_ms: int = 60,
    min_samples: int = 200,
) -> dict[str, Any]:
    """Pure OpenVR pose-vs-vel optical lead estimator (ZERO IMU dependency!).

    Compares OpenVR pos/rot finite differences against native_lin_vel (fitting
    the controller/HMD lever offset d_local so internal velocity-origin offsets
    never bias lag). Returns per-slot tau_s (tau_s < 0 means optical leads IMU,
    so sampling pos/rot at t + tau_s removes the forward prediction lead).
    Automatically falls back to 0.0 on SLIMEHR1 or when native vel is missing/unreliable.
    """
    from scipy.spatial.transform import Rotation, Slerp
    from r1_loader import load_slimebin_raw

    meta = r1_r4.get("meta", {})
    fmt = str(meta.get("format", ""))
    bin_path = meta.get("path", "")
    out: dict[str, Any] = {
        "format": fmt,
        "available": fmt == "SLIMEHR2",
        "tau_s_by_slot": {"HEAD": 0.0, "L_CTRL": 0.0, "R_CTRL": 0.0},
        "details": {},
    }
    if fmt != "SLIMEHR2" or not bin_path:
        return out
    raw = load_slimebin_raw(bin_path)
    streams = raw.get("streams", {})
    t_rec = np.asarray(raw.get("t_record_s", np.zeros(0)), dtype=np.float64)
    if t_rec.size < min_samples:
        return out

    dt_med = float(np.median(np.diff(t_rec))) if t_rec.size >= 2 else 0.005
    if not (0.001 <= dt_med <= 0.025):
        return out

    for slot in ("HEAD", "L_CTRL", "R_CTRL"):
        st = streams.get(slot)
        if not isinstance(st, dict) or ("lin_vel_mps" not in st) or ("ang_vel_rps" not in st):
            out["details"][slot] = {"used": False, "reason": "no_native_vel"}
            continue
        pos = np.asarray(st["pos_xyz_m"], dtype=np.float64)
        quat = np.asarray(st["quat_xyzw"], dtype=np.float64)
        lv = np.asarray(st["lin_vel_mps"], dtype=np.float64)
        age = np.asarray(st.get("age_ms", np.zeros(t_rec.size)), dtype=np.float64)
        ok_raw = (
            np.asarray(st.get("connected", np.ones(t_rec.size, dtype=bool)), dtype=bool)
            & np.asarray(st.get("openvr_active", np.ones(t_rec.size, dtype=bool)), dtype=bool)
            & np.all(np.isfinite(pos), axis=1)
            & np.all(np.isfinite(quat), axis=1)
            & np.all(np.isfinite(lv), axis=1)
            & (np.linalg.norm(quat, axis=1) > 0.5)
        )
        if int(np.sum(ok_raw)) < min_samples or float(np.max(np.linalg.norm(lv[ok_raw], axis=1))) < 0.05:
            out["details"][slot] = {"used": False, "reason": "missing_or_static_vel"}
            continue
        idx_ok = np.where(ok_raw)[0]
        p_o, q_o, lv_o, t_o = pos[idx_ok], quat[idx_ok], lv[idx_ok], t_rec[idx_ok]
        age_o = age[idx_ok]
        # Strip duplicate updates (keep unique pose updates)
        chg = np.any(p_o[1:] != p_o[:-1], axis=1) | np.any(q_o[1:] != q_o[:-1], axis=1)
        iu = np.concatenate(([0], np.nonzero(chg)[0] + 1))
        if iu.size < max(80, min_samples // 2):
            out["details"][slot] = {"used": False, "reason": "too_few_unique_updates"}
            continue
        t_u = t_o[iu]
        has_age = bool(np.any(np.isfinite(age_o[iu]) & (age_o[iu] > 0.0)))
        t_r = (t_u - np.where(np.isfinite(age_o[iu]) & (age_o[iu] > -0.5), age_o[iu], 0.0) * 1e-3) if has_age else t_u
        order = np.argsort(t_r, kind="mergesort")
        iu, t_r = iu[order], t_r[order]
        keep = np.concatenate(([True], np.diff(t_r) > 1e-4))
        iu, t_r = iu[keep], t_r[keep]
        if iu.size < 80 or (t_r[-1] - t_r[0]) < 2.0:
            out["details"][slot] = {"used": False, "reason": "too_short"}
            continue

        # Resample to uniform 200 Hz grid (dt = 0.005 s) for clean finite diffs
        dt2 = 0.005
        t2 = np.arange(t_r[0] + 0.05, t_r[-1] - 0.05, dt2)
        if t2.size < min_samples:
            out["details"][slot] = {"used": False, "reason": "grid_too_short"}
            continue
        p_u = p_o[iu]
        q_u = q_o[iu] / np.linalg.norm(q_o[iu], axis=1, keepdims=True)
        lv_u = lv_o[iu]
        p2 = np.column_stack([np.interp(t2, t_r, p_u[:, k]) for k in range(3)])
        lv2 = np.column_stack([np.interp(t2, t_r, lv_u[:, k]) for k in range(3)])
        r2 = Slerp(t_r, Rotation.from_quat(q_u))(np.clip(t2, t_r[0], t_r[-1])).as_matrix()

        dp2 = np.empty_like(p2)
        dp2[1:-1] = (p2[2:] - p2[:-2]) / (2.0 * dt2)
        dp2[0] = (p2[1] - p2[0]) / dt2
        dp2[-1] = (p2[-1] - p2[-2]) / dt2

        dR = np.empty_like(r2)
        dR[1:-1] = (r2[2:] - r2[:-2]) / (2.0 * dt2)
        dR[0] = (r2[1] - r2[0]) / dt2
        dR[-1] = (r2[-1] - r2[-2]) / dt2
        W = np.einsum("nij,nkj->nik", dR, r2)
        dw2 = np.column_stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]])

        # Mask > 0.15 s optical dropout gaps prior to finite differencing (Checklist L2.10)
        gap_ok = np.ones(t2.size, dtype=bool)
        gap_idx = np.nonzero(np.diff(t_r) > 0.15)[0]
        if gap_idx.size > 0:
            pad_s = 2.0 * dt2
            for gi in gap_idx:
                gap_ok &= (t2 < (t_r[gi] - pad_s)) | (t2 > (t_r[gi + 1] + pad_s))

        # Active motion mask (exclude quiet noise floor and > 0.15 s dropout gaps)
        vmag = np.linalg.norm(lv2, axis=1)
        wmag = np.linalg.norm(dw2, axis=1)
        ma = gap_ok & ((vmag > 0.12) | (wmag > 0.35))
        if int(np.sum(ma)) < 150:
            out["details"][slot] = {"used": False, "reason": "low_motion_excitation"}
            continue

        # Search lag k in [-max_lag_ms, +max_lag_ms] on the 5 ms uniform grid (dt2 = 0.005 s)
        def _eval_shift_ms(s_ms: int) -> tuple[float, np.ndarray]:
            k = int(round(s_ms / (dt2 * 1000.0)))
            if k >= 0:
                dp_s, lv_s, r_s, dw_s = dp2[:len(t2) - k], lv2[k:], r2[:len(t2) - k], dw2[:len(t2) - k]
                mm = ma[:len(t2) - k] & gap_ok[k:]
            else:
                kk = -k
                dp_s, lv_s, r_s, dw_s = dp2[kk:], lv2[:len(t2) - kk], r2[kk:], dw2[kk:]
                mm = ma[kk:] & gap_ok[:len(t2) - kk]
            if int(np.sum(mm)) < 100:
                return float("inf"), np.zeros(3)
            # Subsample evenly to keep O(N) fast (< 50 ms)
            sel = np.where(mm)[0]
            if sel.size > 4000:
                sel = sel[::max(1, sel.size // 4000)]
            wb = np.einsum("nji,nj->ni", r_s[sel], dw_s[sel])
            rb = np.einsum("nji,nj->ni", r_s[sel], dp_s[sel] - lv_s[sel])
            # Fit d_local in R^3 minimizing ||rb - wb x d_local||^2
            n_s = wb.shape[0]
            A = np.zeros((3 * n_s, 3), dtype=np.float64)
            wx, wy, wz = wb[:, 0], wb[:, 1], wb[:, 2]
            A[0::3, 1] = -wz; A[0::3, 2] = wy
            A[1::3, 0] = wz;  A[1::3, 2] = -wx
            A[2::3, 0] = -wy; A[2::3, 1] = wx
            b = rb.reshape(3 * n_s)
            H = A.T @ A + 1e-4 * np.eye(3)
            dr = np.linalg.solve(H, A.T @ b)
            res = rb - (A @ dr).reshape(n_s, 3)
            rms = float(np.sqrt(np.mean(np.sum(res * res, axis=1))))
            return rms, dr

        rms_0, _ = _eval_shift_ms(0)
        best_ms = 0
        best_rms = rms_0
        best_dr = np.zeros(3)
        for s_ms in range(-int(max_lag_ms), int(max_lag_ms) + 1, 5):
            rms, dr = _eval_shift_ms(s_ms)
            if rms < best_rms:
                best_rms, best_ms, best_dr = rms, s_ms, dr
        # Accept only when lag improves RMSE cleanly (>= 5% improvement) and lever arm is sane (<= 15 cm).
        impr = (rms_0 - best_rms) / max(rms_0, 1e-9)
        d_norm = float(np.linalg.norm(best_dr))
        if impr >= 0.05 and d_norm <= 0.15 and np.isfinite(best_rms):
            tau_s = -float(best_ms) * 1e-3
            out["tau_s_by_slot"][slot] = tau_s
            out["details"][slot] = {
                "used": True,
                "lead_ms": int(best_ms),
                "tau_s": float(tau_s),
                "rms_0_mps": round(rms_0, 4),
                "rms_best_mps": round(best_rms, 4),
                "impr_frac": round(impr, 4),
                "d_local_mm": [round(float(v * 1000.0), 2) for v in best_dr],
                "d_local_cm_norm": round(d_norm * 100.0, 2),
            }
        else:
            out["details"][slot] = {
                "used": False,
                "reason": "no_significant_lead",
                "best_ms": int(best_ms),
                "rms_0_mps": round(rms_0, 4),
                "rms_best_mps": round(best_rms, 4),
                "impr_frac": round(impr, 4),
                "d_local_cm_norm": round(d_norm * 100.0, 2),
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
            for fld, arr in list(v.items()):
                if not isinstance(arr, np.ndarray) or arr.shape[0] != t_grid.size:
                    continue
                if np.issubdtype(arr.dtype, np.bool_):
                    idx = np.clip(np.round(np.interp(t_q, t_grid, np.arange(t_grid.size))).astype(np.int64), 0, t_grid.size - 1)
                    v[fld] = arr[idx]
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
    # Opt-in pure OpenVR pose-vs-vel optical lead tau estimator (tau = 0 default!)
    use_openvr_pose_lead_tau: bool = False,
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

    # Stages R1..R7 (tau = 0 default; opt-in OpenVR pose-vs-vel lead or manual diagnostic tau)
    openvr_tau_info: dict[str, Any] | None = None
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
        t_r1_r7 = dict(out.get("r5_r7_timings_s", {}))
    else:
        ta = time.perf_counter()
        out = run_pipeline_r1_r4(str(slimebin_path))
        if use_openvr_pose_lead_tau:
            openvr_tau_info = _estimate_openvr_pose_lead_tau(out)
            tau_map = openvr_tau_info["tau_s_by_slot"]
            eff_optical_tau_s = float(tau_map.get("HEAD", 0.0))
            max_abs_optical_tau_s = max(
                (abs(float(v)) for v in tau_map.values()),
                default=0.0,
            )
            out = _shift_optical_tau_in_pipe(out, tau_map)
        else:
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

    # Stage R12: Strap offsets polish & dual observability / TSVD export
    r12: dict[str, Any] | None = None
    t_r12 = 0.0
    if run_r12:
        ts = time.perf_counter()
        r12 = run_r12_strap_offsets_obs(
            out,
            r8_cur,
            r9_cur,
            r11,
            prior_straps_m=prior_straps_m,
            calibrated_bones_m=calibrated_bones_m,
            segment_mask=seg_mask,
            **(r12_kwargs or {}),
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
        "r10_slips": r10_slips,
        "r10_rejected": r10_rejected,
        "z2_ambiguous_slots": list(r11.get("z2_ambiguous_slots", [])) if r11 is not None else [],
        "wall_s": float(total_s),
    }

    out["r8"] = r8
    out["r9"] = r9
    out["r10"] = r10
    out["r11"] = r11
    out["r12"] = r12
    out["r8_final"] = r8_cur
    out["r9_final"] = r9_cur
    out["timings_s"] = timings_s
    out["summary"] = summary
    return out
