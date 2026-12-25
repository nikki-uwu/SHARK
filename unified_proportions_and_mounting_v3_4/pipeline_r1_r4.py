"""Prototype v3.1 R1-R4 Pipeline orchestrator exporting the shared data contract."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from r1_loader import (
    SENSORS,
    list_curated_recordings,
    load_slimebin_raw,
    rot_to_cum_rotvec_deg,
)
from r2_precond import GRID_HZ, MAX_BRIDGE_S, dedup_strict_time, precondition_streams
from r3_filter_bank import BANDS, build_band_copy
from r4_polarity import verify_and_fix_polarity

__all__ = ["run_pipeline_r1_r4", "list_curated_recordings", "SENSORS"]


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


def run_pipeline_r1_r4(slimebin_path: str) -> dict[str, Any]:
    """Execute R1 -> R2A/R2B (100 Hz) -> body_3_5hz -> R4 (raw flip + re-precond/re-filter) -> R3 bands."""
    loaded = load_slimebin_raw(slimebin_path)
    precond = precondition_streams(loaded)
    rot_vecs, raw_rot_refs = _build_raw_rot_refs(loaded, precond["raw_valid_masks"])

    # 1. Build body_3_5hz first for pose-free discrete polarity check.
    body_band = build_band_copy(precond, "body_3_5hz", raw_rot_refs)

    # 2. Detect O_24/-O_24 polarity; apply confirmed proper flips to raw lin_acc + re-precond + re-filter body_3_5hz.
    polarity, corrected_raw_acc = verify_and_fix_polarity(loaded, precond, body_band, raw_rot_refs)

    # 3. Build remaining uniform 100 Hz filter bands on polarity-corrected preconditioned streams.
    copies: dict[str, dict[str, dict[str, Any]]] = {}
    for band in BANDS:
        copies[band] = body_band if band == "body_3_5hz" else build_band_copy(precond, band, raw_rot_refs)

    # 4. Build viewer-facing raw outputs preserving genuine faults at t_sample_s without poll dashes.
    raw_out = _build_raw_outputs(
        loaded,
        precond["raw_valid_masks"],
        precond["raw_artifact_bad"],
        rot_vecs,
        corrected_raw_acc,
    )

    return {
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
        "input_stats": precond["dropped_counts"],
    }
