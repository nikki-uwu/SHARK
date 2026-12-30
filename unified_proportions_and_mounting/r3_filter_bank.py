"""R3: Pure uniform 100 Hz four-copy zero-phase filter bank via SciPy sosfiltfilt.

Bands (all on R2's synchronized 100 Hz grid, zero 2:1 decimation, zero OpenVR velocities):
- geom       : R2's 40 Hz BW 100 Hz preconditioned output directly (eliminates Nyquist folding;
               optical geom computes centered 40 Hz BW d2p/dt2 for full-band visual inspection).
- body_3_5hz : 3.5 Hz zpSVF4 (2x critically damped 2nd-order sosfiltfilt = 8-pole, 0.50 s tail).
- arm_1_5hz  : 1.5 Hz zpSVF4 (2x critically damped 2nd-order sosfiltfilt = 8-pole, 1.10 s tail).
- strap_4_2hz: 4.2 Hz 2x Butter2 (2x 2nd-order Butterworth sosfiltfilt = 8-pole, 0.50 s tail).

Each filtered band applies the exact same linear SOS operator at 100 Hz to unprojected 3x3 R_lin
and Euclidean vectors (pos or lin_acc) per contiguous chunk, preserves unprojected R_lin for
downstream d2/dt2 rigid-body kinematics, projects R_so3 onto SO(3) only for pure rotations/omega,
and derives optical lin_acc strictly from centered d2/dt2 of filtered pos.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal as ssig
from scipy.spatial.transform import Rotation

from r1_loader import SENSORS, compute_omega_from_R, rot_to_cum_rotvec_deg
from r2_precond import (
    DT_GRID,
    GRID_HZ,
    compute_deriv_observed_mask,
    contiguous_runs,
    project_so3_mat_and_rot,
)

BANDS = ["geom", "body_3_5hz", "arm_1_5hz", "strap_4_2hz"]

# (kind, fc_hz, edge_tail_s)
_BAND_SPECS: dict[str, tuple[str | None, float, float]] = {
    "geom": (None, 0.0, 0.0),
    "body_3_5hz": ("svf4", 3.5, 0.50),
    "arm_1_5hz": ("svf4", 1.5, 1.10),
    "strap_4_2hz": ("butter2x2", 4.2, 0.50),
}


def _build_band_sos(kind: str, fc_hz: float, fs_hz: float = GRID_HZ) -> np.ndarray:
    """Build 2nd-order SOS at 100 Hz for 2-pass cascaded sosfiltfilt (8-pole zero-phase)."""
    if kind == "butter2x2":
        return ssig.butter(2, fc_hz, btype="low", fs=fs_hz, output="sos")
    wc_pre = 2.0 * fs_hz * math.tan(math.pi * fc_hz / fs_hz)
    z, p, k = ssig.bilinear_zpk([], [-wc_pre, -wc_pre], wc_pre * wc_pre, fs=fs_hz)
    return ssig.zpk2sos(z, p, k)


_BAND_SOS: dict[str, np.ndarray] = {
    band: _build_band_sos(kind, fc_hz, GRID_HZ)
    for band, (kind, fc_hz, _) in _BAND_SPECS.items()
    if kind is not None
}


def _apply_sos_chunked(x_100: np.ndarray, chunk_ok: np.ndarray, sos: np.ndarray, fc_hz: float) -> np.ndarray:
    """Apply 2 cascaded zero-phase sosfiltfilt passes (8-pole) per contiguous 100 Hz chunk."""
    out = x_100.copy()
    want_pad = max(12, int(round(3.0 / (2.0 * math.pi * fc_hz) * GRID_HZ)))
    for s, e in contiguous_runs(chunk_ok):
        m = e - s
        if m < 12:
            continue
        padlen = min(m - 1, want_pad)
        y = ssig.sosfiltfilt(sos, x_100[s:e], axis=0, padtype="odd", padlen=padlen)
        out[s:e] = ssig.sosfiltfilt(sos, y, axis=0, padtype="odd", padlen=padlen)
    return out


def d2_uniform_chunked(x_100: np.ndarray, chunk_ok: np.ndarray, dt: float = DT_GRID) -> np.ndarray:
    """Centered 2nd derivative on uniform 100 Hz arrays (N, 3) or (N, 3, 3) per contiguous chunk."""
    out = np.zeros_like(x_100, dtype=np.float64)
    inv_dt2 = 1.0 / (dt * dt)
    for s, e in contiguous_runs(chunk_ok):
        if (e - s) < 3:
            continue
        xs = x_100[s:e]
        out[s + 1:e - 1] = (xs[2:] - 2.0 * xs[1:-1] + xs[:-2]) * inv_dt2
        out[s] = out[s + 1]
        out[e - 1] = out[e - 2]
    return out


def filter_single_sensor_band(
    gd: dict[str, Any],
    t_grid: np.ndarray,
    band: str,
    raw_ref: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Build one uniform 100 Hz filter-bank band for a single sensor stream."""
    kind, fc_hz, tail_s = _BAND_SPECS[band]
    tail_n = int(round(tail_s * GRID_HZ))
    n_out = len(t_grid)
    is_opt = bool(gd["is_optical"])
    has_imu_acc = bool(gd.get("has_acceleration", True))
    cok = np.asarray(gd["chunk_ok"], dtype=bool)
    cok_runs = contiguous_runs(cok)

    discarded = np.asarray(gd["discarded_mask"], dtype=bool).copy()
    bridged = np.asarray(gd["bridged_mask"], dtype=bool).copy()

    R_in_lin = gd["R_lin"]
    p_out: np.ndarray | None = None
    a_out = np.zeros((n_out, 3), dtype=np.float64)
    omega_dps = np.full(n_out, np.nan, dtype=np.float64)
    has_opt_acc = True
    rot_ok_sub: Rotation | None = None

    def _compute_omega_from_rot(rot_ok: Rotation | None) -> None:
        if rot_ok is None or not cok_runs:
            return
        pos = 0
        for s, e in cok_runs:
            m = e - s
            if m >= 3:
                omega_dps[s:e] = np.degrees(
                    np.linalg.norm(compute_omega_from_R(rot_ok[pos:pos + m], t_grid[s:e]), axis=1)
                )
            pos += m

    if kind is None:
        # Directly use R2's 40 Hz BW 100 Hz preconditioned output.
        R_lin = R_in_lin.copy()
        R_so3 = gd["R_so3"].copy()
        if cok_runs:
            rot_ok_sub = Rotation.from_matrix(R_so3[cok], assume_valid=True)
            _compute_omega_from_rot(rot_ok_sub)
        if is_opt:
            p_out = gd["pos"].copy()
            a_out = d2_uniform_chunked(p_out, cok)
        elif has_imu_acc:
            a_out = gd["lin_acc"].copy()
        min_len = 3
    else:
        sos = _BAND_SOS[band]
        if is_opt:
            packed = np.concatenate([R_in_lin.reshape(n_out, 9), gd["pos"]], axis=1)
            pf = _apply_sos_chunked(packed, cok, sos, fc_hz)
            R_lin = pf[:, :9].reshape(n_out, 3, 3)
            p_out = pf[:, 9:12]
            a_out = d2_uniform_chunked(p_out, cok)
        else:
            if has_imu_acc:
                packed = np.concatenate([R_in_lin.reshape(n_out, 9), gd["lin_acc"]], axis=1)
                pf = _apply_sos_chunked(packed, cok, sos, fc_hz)
                R_lin = pf[:, :9].reshape(n_out, 3, 3)
                a_out = pf[:, 9:12]
            else:
                pf = _apply_sos_chunked(R_in_lin.reshape(n_out, 9), cok, sos, fc_hz)
                R_lin = pf.reshape(n_out, 3, 3)
                a_out = np.zeros((n_out, 3), dtype=np.float64)

        R_so3 = np.broadcast_to(np.eye(3, dtype=np.float64), (n_out, 3, 3)).copy()
        if cok_runs:
            R_ok, rot_ok_sub = project_so3_mat_and_rot(R_lin[cok])
            R_so3[cok] = R_ok
            _compute_omega_from_rot(rot_ok_sub)
        min_len = max(12, 2 * tail_n + 4)

    for s, e in cok_runs:
        if (e - s) <= min_len:
            discarded[s:e] = True
            bridged[s:e] = False
        elif tail_n > 0:
            discarded[s:min(e, s + tail_n)] = True
            discarded[max(s, e - tail_n):e] = True
            bridged[s:min(e, s + tail_n)] = False
            bridged[max(s, e - tail_n):e] = False

    bridged &= ~discarded
    observed = ~(discarded | bridged)
    deriv_obs = compute_deriv_observed_mask(observed, bridged, discarded, pad_samples=1)

    omega_dps = np.where(deriv_obs, omega_dps, np.nan)
    if is_opt:
        if has_opt_acc:
            acc_mag = np.where(deriv_obs, np.linalg.norm(a_out, axis=1), np.nan)
            a_out = np.where(deriv_obs[:, None], a_out, 0.0)
        else:
            acc_mag = np.full(n_out, np.nan, dtype=np.float64)
            a_out = np.zeros((n_out, 3), dtype=np.float64)
    elif has_imu_acc:
        acc_mag = np.where(~discarded, np.linalg.norm(a_out, axis=1), np.nan)
    else:
        acc_mag = np.full(n_out, np.nan, dtype=np.float64)

    rot_deg = np.full((n_out, 3), np.nan, dtype=np.float64)
    if rot_ok_sub is not None:
        rot_deg[cok] = rot_to_cum_rotvec_deg(rot_ok_sub, valid_mask=~discarded[cok])
    if raw_ref is not None and n_out > 0:
        t_ref, rv_ref = raw_ref
        good = np.where(observed & np.all(np.isfinite(rot_deg), axis=1))[0]
        if good.size > 0 and t_ref.size > 0:
            k0 = int(good[0])
            j = int(np.clip(np.searchsorted(t_ref, t_grid[k0], side="left"), 0, len(t_ref) - 1))
            if np.all(np.isfinite(rv_ref[j])):
                rot_deg = rot_deg + (rv_ref[j] - rot_deg[k0])[None, :]

    entry: dict[str, Any] = {
        "rot_xyz_deg": rot_deg,
        "omega_mag_dps": omega_dps,
        "acc_mag_mps2": acc_mag,
        "chunk_ok": cok.copy(),
        "observed_mask": observed,
        "bridged_mask": bridged,
        "discarded_mask": discarded,
        "deriv_observed_mask": deriv_obs,
        "R_so3": R_so3,
        "R_raw": R_so3,
        "R_lin": R_lin,
        "lin_acc": a_out,
    }
    if is_opt and p_out is not None:
        entry["pos_xyz_m"] = p_out
    return entry


def build_band_copy(
    precond: dict[str, Any],
    band: str,
    raw_rot_refs: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, dict[str, Any]]:
    """Build one uniform 100 Hz filter-bank band across all 12 sensors."""
    t_grid = precond["t_grid_s"]
    grid_data = precond["grid_data"]
    return {
        s: filter_single_sensor_band(grid_data[s], t_grid, band, raw_ref=raw_rot_refs.get(s))
        for s in SENSORS
    }
