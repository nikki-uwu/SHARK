"""Prototype v3.1 R1-R4 Pipeline orchestrator exporting the shared data contract."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from r1_loader import (
    IMU_SENSORS,
    SENSORS,
    list_curated_recordings,
    load_slimebin_raw,
    rot_to_cum_rotvec_deg,
)
from r2_precond import GRID_HZ, MAX_BRIDGE_S, dedup_strict_time, precondition_streams
from r3_filter_bank import BANDS, build_band_copy
from r4_polarity import verify_and_fix_polarity

__all__ = ["run_pipeline_r1_r4", "list_curated_recordings", "SENSORS"]

ACCEL_BIAS_DA_THRESH_MPS2 = 0.12
ACCEL_BIAS_OMEGA_THRESH_DPS = 5.0
ACCEL_BIAS_MIN_INLIERS_Y = 150
ACCEL_BIAS_MAX_ABS_Y_MPS2 = 0.50


def _raw_omega_and_opt_acc(
    t_s: np.ndarray,
    q: np.ndarray,
    pos: np.ndarray | None,
    plot_mask: np.ndarray,
    dedup: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute raw arrival-time omega (dps) and optional optical |d2p/dt2| preserving rejected spikes."""
    n = len(t_s)
    omega_dps = np.full(n, np.nan, dtype=np.float64)
    acc_mag = np.full(n, np.nan, dtype=np.float64)
    u_q, t_uq = dedup_strict_time(t_s, q, plot_mask, dedup=dedup)
    real_mask = np.zeros(n, dtype=bool)
    real_mask[u_q] = True

    if u_q.size >= 3:
        rot = Rotation.from_quat(q[u_q])
        dt = np.diff(t_uq)
        ok_c = (dt[:-1] <= MAX_BRIDGE_S) & (dt[1:] <= MAX_BRIDGE_S)
        d_t = np.maximum(t_uq[2:] - t_uq[:-2], 1e-6)
        om_c = np.degrees((rot[:-2].inv() * rot[2:]).magnitude()) / d_t
        om_seg = np.full(u_q.size, np.nan, dtype=np.float64)
        om_seg[1:-1] = np.where(ok_c, om_c, np.nan)
        omega_dps[u_q] = om_seg

    if pos is not None:
        u_p, t_up = dedup_strict_time(t_s, pos, plot_mask, dedup=dedup)
        real_mask[u_p] = True
        if u_p.size >= 3:
            pu = pos[u_p]
            dt = np.diff(t_up)
            ok_c = (dt[:-1] <= MAX_BRIDGE_S) & (dt[1:] <= MAX_BRIDGE_S)
            h1 = np.maximum(dt[:-1], 1e-4)[:, None]
            h2 = np.maximum(dt[1:], 1e-4)[:, None]
            a_vec = 2.0 * ((pu[2:] - pu[1:-1]) / h2 - (pu[1:-1] - pu[:-2]) / h1) / (h1 + h2)
            a_seg = np.full(u_p.size, np.nan, dtype=np.float64)
            a_seg[1:-1] = np.where(ok_c, np.linalg.norm(a_vec, axis=1), np.nan)
            acc_mag[u_p] = a_seg

    return omega_dps, acc_mag, real_mask


def _build_raw_rot_refs(
    loaded: dict[str, Any],
    raw_valid_masks: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Compute pole-free cumulative raw rotvec on connected finite samples and reference offsets."""
    pause = loaded["pause_tracking"]
    rot_vecs: dict[str, np.ndarray] = {}
    rot_refs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s in SENSORS:
        st = loaded["streams"][s]
        q = st["quat_xyzw"]
        t_s = st["t_sample_s"]
        plot_ok = (
            st["connected"]
            & ~pause
            & np.isfinite(t_s)
            & np.all(np.isfinite(q), axis=1)
            & (np.linalg.norm(q, axis=1) > 1e-12)
        )
        rv = rot_to_cum_rotvec_deg(q, valid_mask=plot_ok)
        rot_vecs[s] = rv
        vm = raw_valid_masks[s]
        good = np.where(vm & np.all(np.isfinite(rv), axis=1) & np.isfinite(t_s))[0]
        if good.size > 0:
            rot_refs[s] = (t_s[good], rv[good])
    return rot_vecs, rot_refs


def _build_raw_outputs(
    loaded: dict[str, Any],
    raw_valid_masks: dict[str, np.ndarray],
    raw_artifact_bad: dict[str, np.ndarray],
    rot_vecs: dict[str, np.ndarray],
    corrected_raw_acc: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    """Build viewer-facing raw[sensor] at t_sample_s preserving genuine faults without poll dashes."""
    pause = loaded["pause_tracking"]
    raw_out: dict[str, dict[str, Any]] = {}

    for s in SENSORS:
        st = loaded["streams"][s]
        vm = raw_valid_masks[s]
        ab = raw_artifact_bad[s]
        t_s = st["t_sample_s"]
        q = st["quat_xyzw"]
        base_conn = (
            st["connected"]
            & ~pause
            & np.isfinite(t_s)
            & np.all(np.isfinite(q), axis=1)
            & (np.linalg.norm(q, axis=1) > 1e-12)
        )

        if st["is_optical"]:
            p = st["pos_xyz_m"]
            plot_mask = base_conn & np.all(np.isfinite(p), axis=1)
            is_v2 = ("ang_vel_rps" in st) and ("lin_vel_mps" in st)
            if is_v2:
                vel_ok = np.all(np.isfinite(st["ang_vel_rps"]), axis=1) & np.all(np.isfinite(st["lin_vel_mps"]), axis=1)
                upd_mask = plot_mask & st["updated"] & vel_ok
                om_dps, acc_mag, real_mask = _raw_omega_and_opt_acc(t_s, q, p, upd_mask, dedup=False)
            else:
                om_dps, acc_mag, real_mask = _raw_omega_and_opt_acc(t_s, q, p, plot_mask, dedup=True)
            # Keep genuine rejected optical faults (jumps/freezes) without benign repeated polls.
            display_mask = real_mask | (plot_mask & ab)

            pos_out = p.copy()
            pos_out[~plot_mask] = np.nan
            raw_out[s] = {
                "rot_xyz_deg": rot_vecs[s],
                "omega_mag_dps": om_dps,
                "acc_mag_mps2": acc_mag,
                "valid_mask": vm,
                "pos_xyz_m": pos_out,
                "real_mask": display_mask,
                "t_real_s": np.where(display_mask, t_s, np.nan),
            }
        else:
            has_acc = bool(st.get("has_acceleration", True))
            a = corrected_raw_acc.get(s, st["lin_acc"])
            om_dps, _, real_mask = _raw_omega_and_opt_acc(t_s, q, None, base_conn, dedup=True)
            if has_acc:
                acc_ok = st["connected"] & ~pause & np.isfinite(t_s) & np.all(np.isfinite(a), axis=1)
                acc_mag = np.where(acc_ok, np.linalg.norm(a, axis=1), np.nan)
                # Keep genuine rejected IMU impacts/clips inside red discarded spans.
                display_mask = real_mask | (acc_ok & ab)
            else:
                acc_mag = np.full(len(t_s), np.nan, dtype=np.float64)
                display_mask = real_mask | (base_conn & ab)

            raw_out[s] = {
                "rot_xyz_deg": rot_vecs[s],
                "omega_mag_dps": om_dps,
                "acc_mag_mps2": acc_mag,
                "valid_mask": vm,
                "real_mask": display_mask,
                "t_real_s": np.where(display_mask, t_s, np.nan),
            }

    return raw_out


def _estimate_and_apply_vertical_accel_bias(
    precond: dict[str, Any],
    polarity: dict[str, dict[str, Any]],
    *,
    da_thresh: float = ACCEL_BIAS_DA_THRESH_MPS2,
    omega_thresh: float = ACCEL_BIAS_OMEGA_THRESH_DPS,
    min_inliers_y: int = ACCEL_BIAS_MIN_INLIERS_Y,
    max_abs_y: float = ACCEL_BIAS_MAX_ABS_Y_MPS2,
) -> dict[str, dict[str, Any]]:
    """Estimate 100 Hz pose-free accel bias via differential gate + 1.5*IQR fence and subtract vertical Y only.

    Runs strictly on polarity-corrected 100 Hz preconditioned streams (never mutates raw R1 Native).
    Adjacent-tick difference da[t] = ||a[t] - a[t-1]||_2 cancels any constant DC bias regardless of size.
    Only vertical [0.0, applied_y, 0.0] is subtracted from precond["grid_data"][slot]["lin_acc"];
    X and Z horizontal components are never subtracted.
    """
    t_grid = np.asarray(precond["t_grid_s"], dtype=np.float64)
    grid_data = precond["grid_data"]
    imu_slots = list(IMU_SENSORS) + [
        s for s, gd in grid_data.items() if (s not in IMU_SENSORS) and not gd.get("is_optical", False)
    ]

    accel_bias: dict[str, dict[str, Any]] = {}
    for s in imu_slots:
        info: dict[str, Any] = {
            "xyz": [0.0, 0.0, 0.0],
            "applied_y": 0.0,
            "n_quiet": 0,
            "n_inliers_y": 0,
            "q1_y": 0.0,
            "q3_y": 0.0,
            "iqr_y": 0.0,
            "lo_y": 0.0,
            "hi_y": 0.0,
            "da_thresh": float(da_thresh),
            "omega_thresh": float(omega_thresh),
            "reason": "missing_data",
        }
        gd = grid_data.get(s)
        if gd is None or bool(gd.get("is_optical", False)) or not bool(gd.get("has_acceleration", True)):
            accel_bias[s] = info
            continue
        if bool(polarity.get(s, {}).get("quarantined", False)):
            info["reason"] = "r4_quarantined"
            accel_bias[s] = info
            continue

        a = np.asarray(gd["lin_acc"], dtype=np.float64)
        R = np.asarray(gd["R_so3"], dtype=np.float64)
        obs_ok = np.asarray(gd["observed_mask"], dtype=bool)
        deriv_ok = np.asarray(gd["deriv_observed_mask"], dtype=bool)
        n = int(a.shape[0])
        if n < 2 or int(t_grid.shape[0]) != n:
            accel_bias[s] = info
            continue

        tick_ok = (
            obs_ok
            & deriv_ok
            & np.all(np.isfinite(a), axis=1)
            & np.all(np.isfinite(R), axis=(1, 2))
        )
        dt = np.diff(t_grid)
        pok = tick_ok[1:] & tick_ok[:-1] & np.isfinite(dt) & (dt > 1e-6)
        idx = np.flatnonzero(pok)
        if idx.size == 0:
            accel_bias[s] = info
            continue

        da_v = np.linalg.norm(a[idx + 1] - a[idx], axis=1)
        R_rel = np.einsum("nji,njk->nik", R[idx], R[idx + 1])
        v0 = R_rel[:, 2, 1] - R_rel[:, 1, 2]
        v1 = R_rel[:, 0, 2] - R_rel[:, 2, 0]
        v2 = R_rel[:, 1, 0] - R_rel[:, 0, 1]
        two_sin = np.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
        two_cos = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2] - 1.0
        omega_v = np.degrees(np.arctan2(two_sin, two_cos)) / dt[idx]

        quiet_sub = (da_v <= da_thresh) & (omega_v <= omega_thresh)
        quiet_idx = idx[quiet_sub] + 1
        n_quiet = int(quiet_idx.size)
        info["n_quiet"] = n_quiet
        if n_quiet < min_inliers_y:
            info["reason"] = "few_quiet"
            accel_bias[s] = info
            continue

        aq = a[quiet_idx]
        xyz = [0.0, 0.0, 0.0]
        n_inliers_y = 0
        q1_y = 0.0
        q3_y = 0.0
        iqr_y = 0.0
        lo_y = 0.0
        hi_y = 0.0
        for ax in range(3):
            vals = aq[:, ax]
            q1 = float(np.percentile(vals, 25.0))
            q3 = float(np.percentile(vals, 75.0))
            iqr = q3 - q1
            lo = q1 - 1.5 * iqr
            hi = q3 + 1.5 * iqr
            inl = (vals >= lo) & (vals <= hi)
            n_inl = int(np.sum(inl))
            mean_v = float(np.mean(vals[inl])) if n_inl > 0 else float(np.median(vals))
            xyz[ax] = mean_v
            if ax == 1:
                n_inliers_y = n_inl
                q1_y = q1
                q3_y = q3
                iqr_y = iqr
                lo_y = lo
                hi_y = hi

        info["xyz"] = xyz
        info["n_inliers_y"] = n_inliers_y
        info["q1_y"] = q1_y
        info["q3_y"] = q3_y
        info["iqr_y"] = iqr_y
        info["lo_y"] = lo_y
        info["hi_y"] = hi_y

        if n_inliers_y < min_inliers_y:
            info["reason"] = "few_inliers_y"
            accel_bias[s] = info
            continue

        b_y = xyz[1]
        if (not np.isfinite(b_y)) or abs(b_y) > max_abs_y:
            info["reason"] = "abs_y_exceeds_limit"
            accel_bias[s] = info
            continue

        info["applied_y"] = float(b_y)
        info["reason"] = "ok"
        accel_bias[s] = info

        a_pre = a.copy()
        cok = np.asarray(gd["chunk_ok"], dtype=bool)
        apply_mask = cok & np.isfinite(a_pre[:, 1])
        a_pre[apply_mask, 1] -= float(b_y)
        gd["lin_acc"] = a_pre

    return accel_bias




def _detect_ctrl_glide_mask_r4(
    t_grid: np.ndarray,
    geom_ctrl: dict[str, Any],
    raw_stream: dict[str, Any],
    dt_s: float,
    *,
    dv_thresh_mps: float = 0.35,
    ratio_thresh: float = 1.5,
    min_disp_m: float = 0.06,
    reacq_window_s: float = 2.0,
    pad_s: float = 0.35,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Precompute controller 3DoF/glide-back tracking loss as a boolean hygiene mask.

    Runs inside R4 while raw loaded streams are in memory so downstream stages
    never carry raw lin_vel_mps and never reopen .slimebin files.
    Native lin_vel_mps NEVER enters solver kinematics.
    Returns (keep_bool, info_dict) where True = clean, False = fault.
    """
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    n = len(t_grid)
    keep = np.ones(n, dtype=bool)
    lv_raw = raw_stream.get("lin_vel_mps")
    ts_raw = raw_stream.get("t_sample_s")
    upd = raw_stream.get("updated")
    if lv_raw is None or ts_raw is None:
        return keep, {"active": False, "reason": "no_lin_vel", "n_flagged": 0}
    lv_raw = np.asarray(lv_raw, dtype=np.float64)
    ts_raw = np.asarray(ts_raw, dtype=np.float64)
    upd = np.ones(len(ts_raw), dtype=bool) if upd is None else np.asarray(upd, dtype=bool)
    upd = upd & np.isfinite(ts_raw) & np.all(np.isfinite(lv_raw), axis=1)
    if int(np.sum(upd)) < 20:
        return keep, {"active": False, "reason": "insufficient_lv", "n_flagged": 0}
    t_u = ts_raw[upd]
    lv_u = lv_raw[upd]
    order = np.argsort(t_u)
    t_u = t_u[order]
    lv_u = lv_u[order]
    uniq = np.concatenate(([True], np.diff(t_u) > 1e-6))
    t_u = t_u[uniq]
    lv_u = lv_u[uniq]
    lv_g = np.column_stack([np.interp(t_grid, t_u, lv_u[:, j]) for j in range(3)])
    win = max(5, int(round(0.11 / max(dt_s, 1e-4))))
    lv_sm = uniform_filter1d(lv_g, size=win, axis=0, mode="nearest")

    pg = np.asarray(geom_ctrl["pos_xyz_m"], dtype=np.float64)
    ck = np.asarray(geom_ctrl["chunk_ok"], dtype=bool) & np.all(np.isfinite(pg), axis=1)
    half = max(2, int(round(0.05 / max(dt_s, 1e-4))))
    dp = np.zeros_like(pg)
    valid_dp = np.zeros(n, dtype=bool)
    if n > 2 * half:
        dp[half:-half] = (pg[2 * half:] - pg[:-2 * half]) / (2.0 * half * dt_s)
        valid_dp[half:-half] = ck[2 * half:] & ck[:-2 * half] & ck[half:-half]

    dv = np.linalg.norm(dp - lv_sm, axis=1)
    dp_n = np.linalg.norm(dp, axis=1)
    lv_n = np.linalg.norm(lv_sm, axis=1)
    raw_bad = valid_dp & (dv > dv_thresh_mps) & (dp_n > (ratio_thresh * lv_n + 0.15))

    in_reacq = np.zeros(n, dtype=bool)
    if reacq_window_s > 0.0 and n > 1:
        pad_ck = np.concatenate(([True], ck))
        reacq_idx = np.where(~pad_ck[:-1] & pad_ck[1:])[0]
        for r_i in reacq_idx:
            t_r = float(t_grid[r_i])
            if t_r > 0.5:
                in_reacq |= (t_grid >= t_r) & (t_grid <= t_r + reacq_window_s)
    raw_reacq_bad = valid_dp & in_reacq & (dv > dv_thresh_mps)

    def _filter_disp(mask_in: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=bool)
        i = 0
        while i < n:
            if mask_in[i]:
                j = i + 1
                while j < n and mask_in[j]:
                    j += 1
                if float(np.sum(dv[i:j]) * dt_s) >= float(min_disp_m):
                    out[i:j] = True
                i = j
            else:
                i += 1
        return out

    run_ok = _filter_disp(raw_bad) | _filter_disp(raw_reacq_bad)
    if np.any(run_ok):
        pad_n = max(1, int(round(pad_s / max(dt_s, 1e-4))))
        bad = maximum_filter1d(run_ok, size=2 * pad_n + 1, mode="constant", cval=0)
        keep = ~bad
        idx_bad = np.flatnonzero(bad)
        spans = []
        s0 = int(idx_bad[0])
        prev = s0
        for ii in idx_bad[1:]:
            if int(ii) > prev + 1:
                spans.append([round(float(t_grid[s0]), 2), round(float(t_grid[prev]), 2)])
                s0 = int(ii)
            prev = int(ii)
        spans.append([round(float(t_grid[s0]), 2), round(float(t_grid[prev]), 2)])
        return keep, {
            "active": True,
            "n_raw_bad": int(np.sum(raw_bad)),
            "n_reacq_bad": int(np.sum(raw_reacq_bad)),
            "n_flagged": int(np.sum(bad)),
            "spans_s": spans,
        }
    return keep, {
        "active": True,
        "n_raw_bad": int(np.sum(raw_bad)),
        "n_reacq_bad": int(np.sum(raw_reacq_bad)),
        "n_flagged": 0,
        "spans_s": [],
    }


def run_pipeline_r1_r4(slimebin_path: str) -> dict[str, Any]:
    """Execute R1 -> R2A/R2B (100 Hz) -> body_3_5hz -> R4 polarity -> 100 Hz Y-bias comp -> R3 bands."""
    loaded = load_slimebin_raw(slimebin_path)
    precond = precondition_streams(loaded)
    rot_vecs, raw_rot_refs = _build_raw_rot_refs(loaded, precond["raw_valid_masks"])

    # 1. Build body_3_5hz first for pose-free discrete polarity check.
    body_band = build_band_copy(precond, "body_3_5hz", raw_rot_refs)

    # 2. Detect O_24/-O_24 polarity; apply confirmed proper flips to raw lin_acc + re-precond + re-filter body_3_5hz.
    polarity, corrected_raw_acc = verify_and_fix_polarity(loaded, precond, body_band, raw_rot_refs)

    # 3. Estimate vertical (+Y) accel DC bias per active IMU on polarity-corrected 100 Hz precond stream
    #    and subtract strictly [0.0, applied_y, 0.0] before final R3 filtering (raw R1 Native stays untouched).
    accel_bias = _estimate_and_apply_vertical_accel_bias(precond, polarity)

    # 4. Build all uniform 100 Hz filter bands (including body_3_5hz) on polarity- and bias-compensated streams.
    copies: dict[str, dict[str, dict[str, Any]]] = {}
    for band in BANDS:
        copies[band] = build_band_copy(precond, band, raw_rot_refs)

    # 5. Build viewer-facing raw outputs preserving genuine faults at t_sample_s without poll dashes.
    raw_out = _build_raw_outputs(
        loaded,
        precond["raw_valid_masks"],
        precond["raw_artifact_bad"],
        rot_vecs,
        corrected_raw_acc,
    )

    # 6. Precompute boolean-only C1b controller glide hygiene flags while loaded is in memory.
    #    Raw lin_vel_mps is NOT carried past R4.
    ctrl_fault_mask: dict[str, np.ndarray] = {}
    ctrl_fault_info: dict[str, dict[str, Any]] = {}
    t_grid_r4 = precond["t_grid_s"]
    dt_r4 = float(np.median(np.diff(t_grid_r4))) if len(t_grid_r4) > 1 else (1.0 / GRID_HZ)
    geom_r4 = copies.get("geom", {})
    for cs in ("L_CTRL", "R_CTRL"):
        st = loaded.get("streams", {}).get(cs)
        gc = geom_r4.get(cs)
        if isinstance(st, dict) and isinstance(gc, dict):
            mk, info = _detect_ctrl_glide_mask_r4(t_grid_r4, gc, st, dt_r4)
        else:
            mk = np.ones(len(t_grid_r4), dtype=bool)
            info = {"active": False, "reason": "missing_stream_or_geom", "n_flagged": 0}
        ctrl_fault_mask[cs] = mk
        ctrl_fault_info[cs] = info

    return {
        "ctrl_fault_mask": ctrl_fault_mask,
        "ctrl_fault_info": ctrl_fault_info,
        "meta": {
            "recording_id": loaded["recording_id"],
            "path": loaded["path"],
            "format": loaded.get("format", "SLIMEHR1"),
            "format_version": loaded.get("format_version", 1),
            "duration_s": loaded["duration_s"],
            "native_hz_median": loaded["native_hz_median"],
            "grid_hz": GRID_HZ,
            "n_raw": loaded["n_raw"],
            "n_grid": int(len(precond["t_grid_s"])),
        },
        "t_raw_s": loaded["t_record_s"],
        "t_grid_s": precond["t_grid_s"],
        "sensors": list(SENSORS),
        "raw": raw_out,
        "copies": copies,
        "polarity": polarity,
        "accel_bias": accel_bias,
        "input_stats": precond["dropped_counts"],
    }
