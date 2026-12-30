"""Isolated R6 candidate: Pose-Space Balancing & Band-Specific Tail Masks.

Consumes R1..R4 and R5 outputs additively without modifying any R1..R4 arrays:
- Programmatically verifies each band's exact 2-pass 8-pole zero-phase SOS impulse-response
  tail radius (1% and 0.1%) at the actual grid dt (rate-invariant across 40/72/100/200 Hz).
- Builds per-sensor filt_ok (strictly from bridged-inclusive chunk_ok), obs_ok, and deriv_ok
  (with isolated 1-sample islands stripped, matching live v2 fillDerivObservedMask).
- Builds paired cross-sensor masks needed by R7 point-wise AFTER band tail trimming so a
  1-tick controller blip never wipes +/-1.10 s (2.2 s) of arm acceleration.
- Balances ALL clean unaveraged frames across all 6 subsystems (lower, head, arm_L, arm_R,
  svf_body, strap) via unified rate-invariant cKDTree dt-weighted tempered inverse-KDE
  (zero greedy fpsWhiteBalls dropping, zero 2400-frame striding, zero +1.5 raw-frame bug,
  zero 1.62 m / 0.55 m / 0.24 m meter cutoffs).
- All pose-cloud features are low-D (D <= 7), antipodal-safe (SO(3) matrices only, never
  raw quaternions), dimensionless, and strictly invariant under BOTH global room yaw AND
  independent per-IMU boot yaws R_y(delta_k).

Pure NumPy/SciPy (MIT/BSD-3-Clause primitives only; no sklearn, no GPL/AGPL code).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal as ssig
from scipy.spatial import cKDTree

from r2_precond import HALF_WIN_S, contiguous_runs
from r3_filter_bank import BANDS, _BAND_SPECS, _build_band_sos

_EPS = 1e-12
_DEFAULT_MIN_RUN_S = 0.30
_DEFAULT_RHO_FLOOR_S = 0.0375  # Physical time-mass equivalent of 1.5 frames at 40 Hz
_MIN_HEIGHT_SCALE_M = 0.80
_VOXEL_PHASE = 0.371293847  # Irrational phase so exact zeros sit away from bin walls

# Per-subsystem physical bandwidths (dimensionless / radians) and optional time-mass floors (s)
_SUBSYSTEM_SPECS: dict[str, dict[str, Any]] = {
    "lower": {"h": 0.14, "rho_floor_s": _DEFAULT_RHO_FLOOR_S},
    "head": {"h": 0.14, "rho_floor_s": _DEFAULT_RHO_FLOOR_S},
    "arm_L": {"h": 0.14, "rho_floor_s": _DEFAULT_RHO_FLOOR_S},
    "arm_R": {"h": 0.14, "rho_floor_s": _DEFAULT_RHO_FLOOR_S},
    "svf_body": {"h": 0.16, "rho_floor_s": _DEFAULT_RHO_FLOOR_S},
    "strap": {"h": 0.18, "rho_floor_s": _DEFAULT_RHO_FLOOR_S},
}


# ---------------------------------------------------------------------------
# Section 1: Programmatic SOS tail verification & band/paired mask builder
# ---------------------------------------------------------------------------
def compute_sos_tail_radii_s(
    band: str,
    fs_hz: float,
    *,
    thresholds: tuple[float, ...] = (0.01, 0.001),
) -> dict[str, float]:
    """Compute one-sided impulse-response tail radii (s) for R3's exact 2-pass SOS filter."""
    kind, fc_hz, spec_tail_s = _BAND_SPECS[band]
    out: dict[str, float] = {"spec_tail_s": float(spec_tail_s)}
    if kind is None:
        for thr in thresholds:
            out[f"{thr:g}"] = 0.0
        return out

    sos = _build_band_sos(kind, fc_hz, fs_hz)
    half = max(64, int(round(4.0 * fs_hz)))
    delta = np.zeros(2 * half + 1, dtype=np.float64)
    delta[half] = 1.0
    # Match R3's exact 2 cascaded zero-phase sosfiltfilt passes (8-pole)
    h = ssig.sosfiltfilt(sos, delta)
    h = ssig.sosfiltfilt(sos, h)
    peak = float(np.max(np.abs(h)))
    if peak <= _EPS:
        for thr in thresholds:
            out[f"{thr:g}"] = float(spec_tail_s)
        return out

    right = np.abs(h[half:]) / peak
    for thr in thresholds:
        hits = np.where(right >= thr)[0]
        radius_s = float(hits[-1]) / float(fs_hz) if hits.size > 0 else 0.0
        out[f"{thr:g}"] = radius_s
    return out


def strip_isolated_islands(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Clear isolated 1-sample True islands in a 1D boolean mask (vectorized)."""
    m = np.asarray(mask, dtype=bool).copy()
    n = m.size
    if n == 0:
        return m, 0
    if n == 1:
        cnt = int(m[0])
        m[0] = False
        return m, cnt
    has_left = np.zeros(n, dtype=bool)
    has_right = np.zeros(n, dtype=bool)
    has_left[1:] = m[:-1]
    has_right[:-1] = m[1:]
    islands = m & ~has_left & ~has_right
    cnt = int(np.sum(islands))
    if cnt > 0:
        m[islands] = False
    return m, cnt


def compute_deriv_ok_mask(
    filt_ok: np.ndarray,
    bridged: np.ndarray,
    *,
    pad_samples: int = 1,
) -> tuple[np.ndarray, int]:
    """Exclude bridged interiors, ~filt_ok, +/-pad_samples neighbors, and 1-sample islands."""
    fok = np.asarray(filt_ok, dtype=bool)
    non_obs = (~fok) | np.asarray(bridged, dtype=bool)
    n = non_obs.size
    if n == 0:
        return np.zeros(0, dtype=bool), 0
    blocked = non_obs.copy()
    for k in range(1, max(0, pad_samples) + 1):
        blocked[k:] |= non_obs[:-k]
        blocked[:-k] |= non_obs[k:]
    return strip_isolated_islands(fok & ~blocked)


def _finite_entry_mask(entry: dict[str, Any]) -> np.ndarray:
    """Point-wise finiteness check for safety if a caller injects NaNs inside chunk_ok."""
    n = len(entry["chunk_ok"])
    ok = np.ones(n, dtype=bool)
    if "R_so3" in entry:
        ok &= np.all(np.isfinite(entry["R_so3"]), axis=(1, 2))
    if "pos_xyz_m" in entry:
        ok &= np.all(np.isfinite(entry["pos_xyz_m"]), axis=1)
    if "lin_acc" in entry:
        ok &= np.all(np.isfinite(entry["lin_acc"]), axis=1)
    return ok


def build_band_masks(
    r1_r4: dict[str, Any],
    *,
    min_run_s: float = _DEFAULT_MIN_RUN_S,
    deriv_pad_samples: int = 1,
) -> dict[str, Any]:
    """Build rate-invariant band masks and R7-ready paired cross-sensor masks."""
    t_grid = np.asarray(r1_r4["t_grid_s"], dtype=np.float64)
    n = len(t_grid)
    if n >= 2:
        dt_s = float(np.median(np.diff(t_grid)))
        fs_hz = 1.0 / max(dt_s, 1e-6)
    else:
        fs_hz = float(r1_r4["meta"]["grid_hz"])
        dt_s = 1.0 / max(fs_hz, 1e-6)

    sensors = list(r1_r4["sensors"])
    copies = r1_r4["copies"]

    tail_info: dict[str, dict[str, float]] = {}
    masks: dict[str, dict[str, dict[str, Any]]] = {}
    total_islands_stripped = 0
    islands_by_band: dict[str, int] = {}

    for band in BANDS:
        if band not in copies:
            continue
        t_rad = compute_sos_tail_radii_s(band, fs_hz, thresholds=(0.01, 0.001))
        tail_1 = t_rad["0.01"]
        tail_01 = t_rad["0.001"]
        spec_t = t_rad["spec_tail_s"]
        # Use max(spec_tail_s, 1% SOS tail) so masks never fall short of 1% impulse response
        tail_s = max(spec_t, tail_1) if band != "geom" else 0.0
        tail_n = int(round(tail_s * fs_hz)) if tail_s > 0.0 else 0
        if tail_n > 0:
            min_len_n = max(int(round(min_run_s * fs_hz)), 2 * tail_n + max(2, int(round(0.04 * fs_hz))))
        else:
            min_len_n = max(3, int(round(0.03 * fs_hz)))

        tail_info[band] = {
            "tail_1pct_s": tail_1,
            "tail_01pct_s": tail_01,
            "spec_tail_s": spec_t,
            "tail_s": tail_s,
            "tail_n": float(tail_n),
            "min_len_n": float(min_len_n),
            "fs_hz": fs_hz,
        }
        masks[band] = {}
        band_islands = 0

        for s in sensors:
            entry = copies[band][s]
            # STRICTLY derive filt_ok from bridged-inclusive chunk_ok (never point-wise obs!)
            cok = np.asarray(entry["chunk_ok"], dtype=bool)
            bridged = np.asarray(entry["bridged_mask"], dtype=bool)
            filt_ok = np.zeros(n, dtype=bool)
            for a, b in contiguous_runs(cok):
                if (b - a) <= min_len_n:
                    continue
                lo = a + tail_n
                hi = b - tail_n
                if hi > lo:
                    filt_ok[lo:hi] = True

            # Point-wise observation checks happen strictly AFTER tail trimming.
            obs_fin = _finite_entry_mask(entry)
            orig_obs = np.asarray(entry["observed_mask"], dtype=bool)
            # Treat injected NaN or bridged samples as non-observed without trimming filt_ok.
            obs_ok = filt_ok & ~bridged & obs_fin
            # Also honor explicit observed_mask=False inside chunk_ok if it wasn't just R3's tail
            # (i.e. synthetic hole injection that only flipped observed_mask).
            r3_tail = np.zeros(n, dtype=bool)
            spec_tail_n = int(round(spec_t * fs_hz)) if spec_t > 0.0 else 0
            for a, b in contiguous_runs(cok):
                if spec_tail_n > 0:
                    r3_tail[a : min(b, a + spec_tail_n)] = True
                    r3_tail[max(a, b - spec_tail_n) : b] = True
            extra_drop = cok & ~orig_obs & ~bridged & ~r3_tail
            obs_ok &= ~extra_drop

            deriv_ok, n_isl = compute_deriv_ok_mask(
                filt_ok, bridged | ~obs_fin | extra_drop, pad_samples=deriv_pad_samples
            )
            band_islands += n_isl
            total_islands_stripped += n_isl

            masks[band][s] = {
                "filt_ok": filt_ok,
                "obs_ok": obs_ok,
                "deriv_ok": deriv_ok,
                "islands_stripped": n_isl,
            }
        islands_by_band[band] = band_islands

    # Paired cross-sensor masks for R7 (always combined point-wise AFTER tail trimming!)
    def _has(band: str, s: str) -> bool:
        return band in masks and s in masks[band] and int(np.sum(masks[band][s]["obs_ok"])) > 0

    def _pair(band: str, s_a: str, s_b: str, *, require_a_obs: bool = True, require_b_obs: bool = True) -> dict[str, np.ndarray]:
        if not (_has(band, s_a) and _has(band, s_b)):
            z = np.zeros(n, dtype=bool)
            return {"ok": z, "deriv_ok": z}
        ma = masks[band][s_a]
        mb = masks[band][s_b]
        ok = ma["filt_ok"] & mb["filt_ok"]
        if require_a_obs:
            ok = ok & ma["obs_ok"]
        if require_b_obs:
            ok = ok & mb["obs_ok"]
        dok = ma["filt_ok"] & mb["filt_ok"]
        if require_a_obs:
            dok = dok & ma["deriv_ok"]
        if require_b_obs:
            dok = dok & mb["deriv_ok"]
        return {"ok": ok, "deriv_ok": dok}

    paired: dict[str, np.ndarray] = {}
    for key, band, sa, sb, ra, rb in (
        ("head_chest_body", "body_3_5hz", "HEAD", "CHEST", True, True),
        ("chest_waist_body", "body_3_5hz", "CHEST", "WAIST", True, True),
        ("waist_hip_body", "body_3_5hz", "WAIST", "HIP", True, True),
        ("chest_hip_body", "body_3_5hz", "CHEST", "HIP", True, True),
        ("hip_th_L_body", "body_3_5hz", "HIP", "L_TH", True, True),
        ("hip_th_R_body", "body_3_5hz", "HIP", "R_TH", True, True),
        ("th_sh_L_body", "body_3_5hz", "L_TH", "L_SH", True, True),
        ("th_sh_R_body", "body_3_5hz", "R_TH", "R_SH", True, True),
        ("chest_ua_L_arm", "arm_1_5hz", "CHEST", "L_UA", True, True),
        ("chest_ua_R_arm", "arm_1_5hz", "CHEST", "R_UA", True, True),
        # Arm acceleration uses both upper-arm and controller second derivatives.
        ("arm_L_ch_a", "arm_1_5hz", "L_UA", "L_CTRL", True, True),
        ("arm_R_ch_a", "arm_1_5hz", "R_UA", "R_CTRL", True, True),
    ):
        res = _pair(band, sa, sb, require_a_obs=ra, require_b_obs=rb)
        paired[f"{key}_ok"] = res["ok"]
        paired[f"{key}_deriv_ok"] = res["deriv_ok"]

    return {
        "dt_s": dt_s,
        "fs_hz": fs_hz,
        "min_run_s": float(min_run_s),
        "tail_info": tail_info,
        "masks": masks,
        "paired": paired,
        "islands_stripped_by_band": islands_by_band,
        "islands_stripped_total": int(total_islands_stripped),
    }


# ---------------------------------------------------------------------------
# Section 2: Unified rate-invariant cKDTree dt-weighted tempered inverse-KDE
# ---------------------------------------------------------------------------
def _exact_chunked_gaussian_rho(
    z: np.ndarray,
    mass_s: np.ndarray,
    cutoff_sq: float,
    chunk_rows: int = 512,
) -> np.ndarray:
    """Exact truncated Gaussian time-mass density in O(N) memory via BLAS chunks."""
    n = z.shape[0]
    rho = np.zeros(n, dtype=np.float64)
    z_norm2 = np.sum(z * z, axis=1)
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        zb = z[r0:r1]
        d2 = z_norm2[r0:r1, None] + z_norm2[None, :] - 2.0 * (zb @ z.T)
        np.maximum(d2, 0.0, out=d2)
        k = np.where(d2 <= cutoff_sq, np.exp(-0.5 * d2), 0.0)
        rho[r0:r1] = k @ mass_s
    return rho


def _voxel_ckdtree_gaussian_rho(
    z: np.ndarray,
    mass_s: np.ndarray,
    cutoff: float,
    bin_scale: float,
    max_voxels: int,
) -> np.ndarray:
    """Weighted voxel-aggregated cKDTree truncated Gaussian time-mass density.

    Collapses arbitrarily many repeated/static frames into mass-weighted centroids while
    preserving physical time mass (seconds) and running fast even on 45k+ frame captures.
    """
    n, d = z.shape
    bs = float(bin_scale)
    q_int = np.floor(z / bs + _VOXEL_PHASE).astype(np.int64)
    _, inv = np.unique(q_int, axis=0, return_inverse=True)
    n_vox = int(inv.max()) + 1

    # Gently widen bin_scale only if voxel count would exceed memory guard
    while n_vox > max_voxels and bs < 0.45:
        bs *= 1.35
        q_int = np.floor(z / bs + _VOXEL_PHASE).astype(np.int64)
        _, inv = np.unique(q_int, axis=0, return_inverse=True)
        n_vox = int(inv.max()) + 1

    m_vox = np.bincount(inv, weights=mass_s, minlength=n_vox).astype(np.float64)
    c_vox = np.zeros((n_vox, d), dtype=np.float64)
    for j in range(d):
        c_vox[:, j] = np.bincount(inv, weights=mass_s * z[:, j], minlength=n_vox)
    c_vox /= np.maximum(m_vox[:, None], _EPS)

    if n_vox == 1:
        return np.full(n, float(m_vox[0]), dtype=np.float64)

    tree = cKDTree(c_vox)
    sdm = tree.sparse_distance_matrix(tree, max_distance=cutoff, output_type="coo_matrix")
    # Self-entries have distance 0 (always included in sparse_distance_matrix, ensure present)
    w_ij = np.exp(-0.5 * (sdm.data * sdm.data))
    rho_vox = np.zeros(n_vox, dtype=np.float64)
    np.add.at(rho_vox, sdm.row, m_vox[sdm.col] * w_ij)
    # Guard against SciPy skipping zero-distance diagonal entries in some edge cases
    diag_missing = rho_vox < m_vox
    if np.any(diag_missing):
        rho_vox = np.maximum(rho_vox, m_vox)
    return rho_vox[inv]


def denseweight_ckdtree(
    features: np.ndarray,
    s_w: np.ndarray,
    dt_s: np.ndarray | float,
    *,
    h: float,
    alpha: float = 1.0,
    rho_floor_s: float = _DEFAULT_RHO_FLOOR_S,
    cutoff_sigma: float = 3.5,
    bin_scale: float = 0.08,
    max_exact_n: int = 3600,
    max_voxels: int = 5000,
) -> dict[str, Any]:
    """Rate-invariant dt-weighted tempered inverse-KDE over ALL clean frames.

    Computes physical time-mass density rho_s[i] = sum_j s_w[j] * dt[j] * K(d_ij / h) (s),
    then w_bal[i] = s_w[i] * dt[i] / (rho_s[i] + rho_floor_s)**alpha.
    Zero greedy frame dropping, zero 2400-frame striding, zero raw-frame-count bias.
    """
    feats = np.asarray(features, dtype=np.float64)
    if feats.ndim == 1:
        feats = feats[:, None]
    n = feats.shape[0]
    sw = np.asarray(s_w, dtype=np.float64)
    if np.ndim(dt_s) == 0:
        dt_arr = np.full(n, float(dt_s), dtype=np.float64)
        dt_scalar = float(dt_s)
    else:
        dt_arr = np.asarray(dt_s, dtype=np.float64)
        dt_scalar = float(np.median(dt_arr)) if n > 0 else 0.01

    w_bal = np.zeros(n, dtype=np.float64)
    rho_s = np.zeros(n, dtype=np.float64)

    valid = (
        np.isfinite(sw)
        & (sw > 1e-6)
        & np.isfinite(dt_arr)
        & (dt_arr > 0.0)
        & np.all(np.isfinite(feats), axis=1)
    )
    idx = np.where(valid)[0]
    n_valid = int(idx.size)
    if n_valid == 0:
        return {
            "valid_mask": valid,
            "w_bal": w_bal,
            "rho_s": rho_s,
            "n_valid": 0,
            "sum_w_s": 0.0,
            "n_eff": 0.0,
            "n_eff_frac": 0.0,
            "n_eff_time_s": 0.0,
            "mode": "empty",
            "dt_s": dt_scalar,
            "h": float(h),
            "alpha": float(alpha),
            "rho_floor_s": float(rho_floor_s),
        }

    h_safe = max(float(h), 1e-6)
    alpha_c = float(np.clip(alpha, 1e-3, 1.0))
    rf = max(float(rho_floor_s), 1e-6)
    z = feats[idx] / h_safe
    mass_s = sw[idx] * dt_arr[idx]
    cutoff = float(cutoff_sigma)

    # Check if exact path fits cleanly; otherwise use voxel-weighted cKDTree (zero O(N^2) blowup)
    if n_valid <= max_exact_n:
        rho_act = _exact_chunked_gaussian_rho(z, mass_s, cutoff * cutoff)
        mode = "exact_chunked"
    else:
        rho_act = _voxel_ckdtree_gaussian_rho(z, mass_s, cutoff, bin_scale, max_voxels)
        mode = "voxel_ckdtree"

    w_act = mass_s / np.power(rho_act + rf, alpha_c)
    rho_s[idx] = rho_act
    w_bal[idx] = w_act

    sum_w = float(np.sum(w_act))
    sum_w2 = float(np.sum(w_act * w_act))
    n_eff = (sum_w * sum_w) / sum_w2 if sum_w2 > _EPS else 0.0
    n_eff_time_s = n_eff * float(np.median(dt_arr[idx]))

    return {
        "valid_mask": valid,
        "w_bal": w_bal,
        "rho_s": rho_s,
        "n_valid": n_valid,
        "sum_w_s": sum_w,
        "n_eff": float(n_eff),
        "n_eff_frac": float(n_eff / max(n_valid, 1)),
        "n_eff_time_s": float(n_eff_time_s),
        "mode": mode,
        "dt_s": dt_scalar,
        "h": h_safe,
        "alpha": alpha_c,
        "rho_floor_s": rf,
    }


# ---------------------------------------------------------------------------
# Section 3: Exact boot-yaw-invariant, antipodal-safe pose-cloud builders (D <= 7)
# ---------------------------------------------------------------------------
def _has_sensor_data(band_entry: dict[str, Any], mask_entry: dict[str, Any], min_samples: int = 10) -> bool:
    return int(np.sum(mask_entry["obs_ok"])) >= min_samples and "R_so3" in band_entry


def _build_lower_cloud(
    r1_r4: dict[str, Any],
    r5: dict[str, Any],
    bm: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Lower-body cloud (D=6): [drop_frac/0.25, R_hip_up(3), th_L_tilt_rad, th_R_tilt_rad]."""
    geom = r1_r4["copies"]["geom"]
    mg = bm["masks"]["geom"]
    d5 = r5["diagnostics"]
    n = len(r1_r4["t_grid_s"])

    # Core torso: prefer HIP, fall back to CHEST if HIP absent
    torso = "HIP" if _has_sensor_data(geom["HIP"], mg["HIP"]) else (
        "CHEST" if _has_sensor_data(geom["CHEST"], mg["CHEST"]) else None
    )
    if torso is None:
        return None
    ok = mg[torso]["obs_ok"].copy()
    if _has_sensor_data(geom["HEAD"], mg["HEAD"]):
        ok &= mg["HEAD"]["obs_ok"]
    has_leg_l = _has_sensor_data(geom["L_TH"], mg["L_TH"]) and _has_sensor_data(geom["L_SH"], mg["L_SH"])
    has_leg_r = _has_sensor_data(geom["R_TH"], mg["R_TH"]) and _has_sensor_data(geom["R_SH"], mg["R_SH"])
    if has_leg_l or has_leg_r:
        ok_leg_l = (mg["L_TH"]["obs_ok"] & mg["L_SH"]["obs_ok"]) if has_leg_l else np.zeros(n, dtype=bool)
        ok_leg_r = (mg["R_TH"]["obs_ok"] & mg["R_SH"]["obs_ok"]) if has_leg_r else np.zeros(n, dtype=bool)
        ok &= (ok_leg_l | ok_leg_r)
    else:
        ok_leg_l = np.ones(n, dtype=bool)
        ok_leg_r = np.ones(n, dtype=bool)
        for leg in ("L_TH", "R_TH", "L_SH", "R_SH"):
            if _has_sensor_data(geom[leg], mg[leg]):
                ok &= mg[leg]["obs_ok"]

    # R_s[1, :] == R_s.T @ e_y_world is exact boot-yaw-invariant and antipodal-safe.
    R_torso_up = geom[torso]["R_so3"][:, 1, :]
    drop_f = np.asarray(d5["drop_frac"], dtype=np.float64) / 0.25
    th_l_cos = np.asarray(d5["thigh_L_cos"], dtype=np.float64)
    th_r_cos = np.asarray(d5["thigh_R_cos"], dtype=np.float64)
    th_l = np.arccos(np.clip(np.where(np.isfinite(th_l_cos), th_l_cos, 1.0), -1.0, 1.0))
    th_r = np.arccos(np.clip(np.where(np.isfinite(th_r_cos), th_r_cos, 1.0), -1.0, 1.0))

    feats = np.column_stack([drop_f, R_torso_up[:, 0], R_torso_up[:, 1], R_torso_up[:, 2], th_l, th_r])

    pl_max = np.maximum(
        np.where(ok_leg_l, r5["planted_L_w"], 0.0),
        np.where(ok_leg_r, r5["planted_R_w"], 0.0),
    )
    s_raw = np.maximum.reduce([pl_max, 0.35 * r5["walk_swing_w"], 0.25 * r5["bend_exc_w"]])
    s_w = np.where(ok, np.clip(s_raw, 0.0, 1.0), 0.0)
    meta = {
        "dim": 6,
        "torso_sensor": torso,
        "features": ["drop_frac", "torso_up_x", "torso_up_y", "torso_up_z", "th_L_tilt_rad", "th_R_tilt_rad"],
    }
    return feats, s_w, meta


def _build_head_cloud(
    r1_r4: dict[str, Any],
    r5: dict[str, Any],
    bm: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Head-neck cloud: gravity-aligned HEAD/CHEST local-up + drop_frac (boot-yaw-invariant)."""
    geom = r1_r4["copies"]["geom"]
    mg = bm["masks"]["geom"]
    if not _has_sensor_data(geom["HEAD"], mg["HEAD"]):
        return None
    d5 = r5["diagnostics"]
    drop_f = np.asarray(d5["drop_frac"], dtype=np.float64) * 1.5
    h_up = geom["HEAD"]["R_so3"][:, 1, :]

    if _has_sensor_data(geom["CHEST"], mg["CHEST"]):
        ok = mg["HEAD"]["obs_ok"] & mg["CHEST"]["obs_ok"]
        c_up = geom["CHEST"]["R_so3"][:, 1, :]
        feats = np.column_stack([
            h_up[:, 0], h_up[:, 1], h_up[:, 2],
            c_up[:, 0], c_up[:, 1], c_up[:, 2],
            drop_f,
        ])
        fnames = [
            "head_up_x", "head_up_y", "head_up_z",
            "chest_up_x", "chest_up_y", "chest_up_z",
            "drop_frac",
        ]
        dim = 7
    else:
        ok = mg["HEAD"]["obs_ok"].copy()
        feats = np.column_stack([h_up[:, 0], h_up[:, 1], h_up[:, 2], drop_f])
        fnames = ["head_up_x", "head_up_y", "head_up_z", "drop_frac"]
        dim = 4

    s_w = np.where(ok, np.clip(np.asarray(r5["body_still_w"], dtype=np.float64), 0.0, 1.0), 0.0)
    return feats, s_w, {"dim": dim, "features": fnames}


def _build_arm_cloud(
    r1_r4: dict[str, Any],
    r5: dict[str, Any],
    bm: dict[str, Any],
    side: str,
    ua_slot: str,
    ctrl_slot: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Arm cloud (D=5): [d_hc_norm*2.5, dy_hc_norm*2.0, UA local-up(3)].

    Geometry comes strictly from 40 Hz BW geom (zero 1.5 Hz arc shortening). Uses
    per-sensor gravity-aligned local-up R_UA[1, :] for exact invariance to arbitrary
    independent per-IMU boot yaws prior to R7. Geometry needs only measured poses.
    The separate 1.5 Hz pair mask stays strict for acceleration comparisons.
    """
    geom = r1_r4["copies"]["geom"]
    mg = bm["masks"]["geom"]
    if not (
        _has_sensor_data(geom["HEAD"], mg["HEAD"])
        and _has_sensor_data(geom[ua_slot], mg[ua_slot])
        and _has_sensor_data(geom[ctrl_slot], mg[ctrl_slot])
    ):
        return None

    ok = mg["HEAD"]["obs_ok"] & mg[ua_slot]["obs_ok"] & mg[ctrl_slot]["obs_ok"]
    # A reacquisition can be in a different optical frame. Keep the clean
    # side of a loss and normal file boundaries. A bridge does not break
    # support. Only reconnects on this arm invoke the R2 FIR horizon.
    radius = int(np.ceil(HALF_WIN_S / bm["dt_s"])) + 2
    for slot in (ua_slot, ctrl_slot):
        connected = geom[slot]["chunk_ok"]
        for first, last in contiguous_runs(connected):
            if first <= 1:
                continue  # native stream may start one tick after the file
            if last < len(connected) - 1 and last-first < round(2 * HALF_WIN_S * bm["fs_hz"]):
                ok[first:last] = False  # no full FIR window between hard losses
            else:
                ok[first:min(first + radius, last)] = False

    if int(np.sum(ok)) < 10:
        return None

    yh = max(float(r5["diagnostics"].get("height_scale_m", 1.0)), _MIN_HEIGHT_SCALE_M)
    p_hd = geom["HEAD"]["pos_xyz_m"]
    p_ct = geom[ctrl_slot]["pos_xyz_m"]
    diff = p_ct - p_hd
    d_hc_norm = np.linalg.norm(diff, axis=1) / yh
    dy_hc_norm = diff[:, 1] / yh
    ua_up = geom[ua_slot]["R_so3"][:, 1, :]

    feats = np.column_stack([
        d_hc_norm * 2.5,
        dy_hc_norm * 2.0,
        ua_up[:, 0],
        ua_up[:, 1],
        ua_up[:, 2],
    ])
    s_w = ok.astype(np.float64)
    meta = {
        "dim": 5,
        "ua_sensor": ua_slot,
        "ctrl_sensor": ctrl_slot,
        "features": ["d_hc_norm", "dy_hc_norm", "ua_up_x", "ua_up_y", "ua_up_z"],
        "d_hc_norm": d_hc_norm,
    }
    return feats, s_w, meta


def _build_svf_body_cloud(
    r1_r4: dict[str, Any],
    r5: dict[str, Any],
    bm: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """SVF body cloud (D=6): [drop_frac/0.25, torso_up(3), v_xz/0.60, walk_swing_w*0.6]."""
    geom = r1_r4["copies"]["geom"]
    mb = bm["masks"]["body_3_5hz"]
    d5 = r5["diagnostics"]

    torso = "HIP" if _has_sensor_data(geom["HIP"], mb["HIP"]) else (
        "CHEST" if _has_sensor_data(geom["CHEST"], mb["CHEST"]) else None
    )
    if torso is None:
        return None
    ok = mb[torso]["obs_ok"].copy()
    if _has_sensor_data(geom["CHEST"], mb["CHEST"]):
        ok &= mb["CHEST"]["obs_ok"]
    if _has_sensor_data(geom["HEAD"], bm["masks"]["geom"]["HEAD"]):
        ok &= bm["masks"]["geom"]["HEAD"]["obs_ok"]

    torso_up = geom[torso]["R_so3"][:, 1, :]
    drop_f = np.asarray(d5["drop_frac"], dtype=np.float64) / 0.25
    v_xz = np.asarray(d5["v_xz_mps"], dtype=np.float64) / 0.60
    walk_w = np.asarray(r5["walk_swing_w"], dtype=np.float64) * 0.60
    feats = np.column_stack([drop_f, torso_up[:, 0], torso_up[:, 1], torso_up[:, 2], v_xz, walk_w])

    dyn = np.maximum.reduce([
        np.asarray(r5["bend_exc_w"], dtype=np.float64),
        np.asarray(r5["walk_swing_w"], dtype=np.float64),
        0.5 * (1.0 - np.asarray(r5["body_still_w"], dtype=np.float64)),
    ])
    ns = np.clip(np.asarray(r5["non_seated_w"], dtype=np.float64), 0.05, 1.0)
    s_w = np.where(ok, np.clip(0.35 + 0.65 * dyn, 0.0, 1.0) * ns, 0.0)
    meta = {"dim": 6, "torso_sensor": torso, "features": ["drop_frac", "torso_up_x", "torso_up_y", "torso_up_z", "v_xz", "walk_swing_w"]}
    return feats, s_w, meta


def _build_strap_cloud(
    r1_r4: dict[str, Any],
    r5: dict[str, Any],
    bm: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Strap dynamic excitation cloud (D=5): [log1p(a_rms), log1p(om_rms), torso_up(3)]."""
    strap = r1_r4["copies"]["strap_4_2hz"]
    ms = bm["masks"]["strap_4_2hz"]
    geom = r1_r4["copies"]["geom"]
    n = len(r1_r4["t_grid_s"])

    torso = "HIP" if _has_sensor_data(strap["HIP"], ms["HIP"]) else (
        "CHEST" if _has_sensor_data(strap["CHEST"], ms["CHEST"]) else None
    )
    if torso is None:
        return None
    ok = ms[torso]["obs_ok"].copy()

    # Exact SO(2)-invariant scalar excitation norms across connected strap IMUs
    acc_sq = np.zeros(n, dtype=np.float64)
    acc_cnt = np.zeros(n, dtype=np.float64)
    om_sq = np.zeros(n, dtype=np.float64)
    om_cnt = np.zeros(n, dtype=np.float64)
    for s in ("CHEST", "HIP", "L_TH", "R_TH", "L_SH", "R_SH"):
        if not _has_sensor_data(strap[s], ms[s]):
            continue
        m_s = ms[s]["obs_ok"]
        has_acc = bool(r1_r4.get("input_stats", {}).get(s, {}).get("has_acceleration", 1))
        if has_acc:
            a_n = np.sum(strap[s]["lin_acc"] ** 2, axis=1)
            acc_sq += np.where(m_s & np.isfinite(a_n), a_n, 0.0)
            acc_cnt += (m_s & np.isfinite(a_n)).astype(np.float64)
        om_d = strap[s]["omega_mag_dps"]
        om_r = np.radians(np.where(np.isfinite(om_d), om_d, 0.0))
        m_om = ms[s]["deriv_ok"] & np.isfinite(om_d)
        om_sq += np.where(m_om, om_r * om_r, 0.0)
        om_cnt += m_om.astype(np.float64)

    a_rms = np.where(acc_cnt > 0.5, np.sqrt(acc_sq / np.maximum(acc_cnt, 1.0)), 0.0)
    om_rms = np.where(om_cnt > 0.5, np.sqrt(om_sq / np.maximum(om_cnt, 1.0)), 0.0)
    torso_up = geom[torso]["R_so3"][:, 1, :]
    feats = np.column_stack([np.log1p(a_rms), np.log1p(om_rms), torso_up[:, 0], torso_up[:, 1], torso_up[:, 2]])

    # Continuously suppress body_still frames so idle stands cannot drown strap motion
    still = np.clip(np.asarray(r5["body_still_w"], dtype=np.float64), 0.0, 1.0)
    s_w = np.where(ok, np.clip(1.0 - 0.90 * still, 0.05, 1.0), 0.0)
    meta = {"dim": 5, "torso_sensor": torso, "features": ["log1p_a_rms", "log1p_om_rms", "torso_up_x", "torso_up_y", "torso_up_z"]}
    return feats, s_w, meta


# ---------------------------------------------------------------------------
# Section 4: Public R6 entry point
# ---------------------------------------------------------------------------
def _preserve_other_pairs(
    name: str, result: dict[str, Any], bm: dict[str, Any], r1_r4: dict[str, Any]
) -> None:
    """A missing density feature cannot veto an independently observed joint.

    Use a typical weight from this recording where the shared pose descriptor
    is absent. Neither missing sensor values nor synthetic poses enter the KDE.
    R7, R8 and R12 still independently check both ends of each actual edge.
    """
    if name not in ("svf_body", "strap", "lower"):
        return
    band = "strap_4_2hz" if name == "strap" else "body_3_5hz"
    masks = bm["masks"][band]
    edges = [("HIP", "L_TH"), ("HIP", "R_TH"), ("L_TH", "L_SH"), ("R_TH", "R_SH")]
    if name != "lower":
        if np.any(masks["WAIST"]["deriv_ok"]):
            edges.extend([("CHEST", "WAIST"), ("WAIST", "HIP")])
        else:
            edges.append(("CHEST", "HIP"))
        if name == "svf_body":
            edges.append(("HEAD", "CHEST"))
        else:
            edges.extend([("CHEST", "L_UA"), ("CHEST", "R_UA")])

    def usable(slot: str) -> bool:
        return (not r1_r4.get("polarity", {}).get(slot, {}).get("quarantined", False)
                and bool(r1_r4.get("input_stats", {}).get(slot, {}).get("has_acceleration", True)))

    valid = result["valid_mask"]
    extra = np.zeros_like(valid)
    for left, right in edges:
        if usable(left) and usable(right):
            extra |= masks[left]["deriv_ok"] & masks[right]["deriv_ok"]
    extra &= ~valid
    if name == "lower":
        # R7 can match a knee without a measured headset or pelvis.
        # Neither invent lower-body poses nor override R5's activity score.
        geom = bm["masks"]["geom"]
        extra &= ~(geom["HEAD"]["obs_ok"] & geom["HIP"]["obs_ok"])
    result["pair_only_mask"] = extra
    if not extra.any():
        return
    w = result["w_bal"]
    # All unclassified samples share at most one inverse-density unit and
    # receive at most the median weight of a classified sample. No fake
    # observation or pose is added to the main density calculation.
    dt = bm["dt_s"]
    mass = float(extra.sum()) * dt
    unit = dt / (mass + _DEFAULT_RHO_FLOOR_S)
    if np.any(valid):
        unit = min(unit, float(np.median(w[valid])))
    w[extra] = unit
    result["rho_s"][extra] = mass
    result["s_w"][extra] = 1.0
    result["available"] = True
    result["dt_s"] = dt
    valid[extra] = True
    total = float(w.sum())
    eff = total * total / max(float(w @ w), _EPS)
    result.update(n_valid=int(valid.sum()), sum_w_s=total, n_eff=eff,
                  n_eff_frac=eff / int(valid.sum()), n_eff_time_s=eff * result["dt_s"])


def run_r6_pose_balance(
    r1_r4: dict[str, Any],
    r5: dict[str, Any],
    *,
    alpha: float = 1.0,
    rho_floor_s: float | None = None,
) -> dict[str, Any]:
    """Execute Stage R6 without mutating R1..R4 or R5 inputs."""
    bm = build_band_masks(r1_r4)
    dt_s = float(bm["dt_s"])
    t_grid = np.asarray(r1_r4["t_grid_s"], dtype=np.float64)

    builders = {
        "lower": lambda: _build_lower_cloud(r1_r4, r5, bm),
        "head": lambda: _build_head_cloud(r1_r4, r5, bm),
        "arm_L": lambda: _build_arm_cloud(r1_r4, r5, bm, "L", "L_UA", "L_CTRL"),
        "arm_R": lambda: _build_arm_cloud(r1_r4, r5, bm, "R", "R_UA", "R_CTRL"),
        "svf_body": lambda: _build_svf_body_cloud(r1_r4, r5, bm),
        "strap": lambda: _build_strap_cloud(r1_r4, r5, bm),
    }

    subsystems: dict[str, dict[str, Any]] = {}
    for name, fn in builders.items():
        built = fn()
        spec = _SUBSYSTEM_SPECS[name]
        rf = float(spec["rho_floor_s"]) if rho_floor_s is None else float(rho_floor_s)
        if built is None:
            subsystems[name] = {
                "available": False,
                "n_valid": 0,
                "sum_w_s": 0.0,
                "n_eff": 0.0,
                "n_eff_frac": 0.0,
                "n_eff_time_s": 0.0,
                "w_bal": np.zeros(len(t_grid), dtype=np.float64),
                "rho_s": np.zeros(len(t_grid), dtype=np.float64),
                "valid_mask": np.zeros(len(t_grid), dtype=bool),
                "s_w": np.zeros(len(t_grid), dtype=np.float64),
                "meta": {},
            }
            _preserve_other_pairs(name, subsystems[name], bm, r1_r4)
            continue
        feats, s_w, meta = built
        res = denseweight_ckdtree(
            feats,
            s_w,
            dt_s,
            h=float(spec["h"]),
            alpha=float(alpha),
            rho_floor_s=rf,
        )
        res["available"] = res["n_valid"] > 0
        res["s_w"] = s_w
        res["meta"] = meta
        _preserve_other_pairs(name, res, bm, r1_r4)
        subsystems[name] = res

    return {
        "recording_id": r1_r4["meta"]["recording_id"],
        "t_grid_s": t_grid,
        "dt_s": dt_s,
        "fs_hz": float(bm["fs_hz"]),
        "alpha": float(alpha),
        "rho_floor_s": _DEFAULT_RHO_FLOOR_S if rho_floor_s is None else float(rho_floor_s),
        "band_masks": bm,
        "subsystems": subsystems,
    }
