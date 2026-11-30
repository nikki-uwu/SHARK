"""Unified Full-Skeleton Offline Pose Reference Reconstructor (Library + CLI).

Promotes and unifies all verified non-causal full-rate (160-200 Hz) components into one
clean, self-contained permanent Python library and CLI with zero `to_delete/` imports:
  1. Calibrated proportions + closest-valid / batch mounting (`pcbLocalRot`) + 2-pass
     forward-backward drift-aligned `u_hat` and world-accel alignment.
  2. Automatic segment splitting across `reset_counter` transitions AND detected physical
     strap shifts (never mixing before/after a physical strap move).
  3. Non-causal forward-backward 9x9 circular `S^1` yaw drift smoother with honest
     dead-zone observability (`UNOBSERVABLE` sitting/lying/kneeling vs `OBSERVED` green).
  4. Offline forward-backward 4-step DCS + 0.75 s `V2`/`D2_B2` sphere disagreement,
     twist-free `e_geom`, `66/51/87/130/165 deg` Swing-Twist cones, `[5, 14] Hz` `zp_svf4`
     wobble band, and banded SO(3) MAP smoother.
  5. Polished 3D Constant-Arc-Length Spine Curve (`M2c`) and exact 18-bone rigid FK
     asserting `0.000000 mm` bone-length stretch on every single frame.
  6. Versioned `.npz` reference cache keyed by `ref_algo_hash` (SHA-256 of source files)
     plus input file signature so stale references are never served.

Dependencies: Python stdlib + numpy + scipy + tools/read_highrate_rec.py + tools/forensic_reconstruct.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from read_highrate_rec import IMU_NAMES, NATIVE_NAMES, OUT_JOINT_NAMES, load_slimebin  # noqa: E402
from forensic_reconstruct import (  # noqa: E402
    DEFAULT_CHEST_HEAD_U,
    DEFAULT_SPINE_OFFSETS,
    DEG2RAD,
    EDGES,
    NOMINAL_EDGE_U,
    RAD2DEG,
    SHORT_NAMES,
    WIDE_RESET_PRIOR_SIGMA_DEG,
    _assimilate_info_linear,
    _normalize_vec,
    _smoothstep_np,
    _so3_interp_batch,
    _vec_from_to_rot,
    _woodbury_info_predict,
    central_d2_nonuniform,
    classify_posture,
    compute_seg_psi,
    compute_smooth_spine_metrics,
    geodesic_deg,
    project_so3,
    q_to_mat,
    reconstruct_span,
    relative_rpy_deg,
    rot_y_mat,
    solve_strap_u,
    vertical_yaw_rad,
    wrap_deg,
    wrap_rad,
    zp_filtfilt_exact,
    zp_svf4,
)

REF_ALGO_VERSION = "ref_v3"
DEFAULT_CACHE_DIR = PROJ_ROOT / "to_delete" / "ref_cache"

# Full 18-bone/tracker output schema (zero SteamVR)
BONE_NAMES: list[str] = [
    "HEAD",
    "NECK",
    "UPPER_CHEST",
    "CHEST",
    "WAIST",
    "HIP",
    "L_THIGH",
    "R_THIGH",
    "L_SHIN",
    "R_SHIN",
    "L_FOOT",
    "R_FOOT",
    "L_UPPER_ARM",
    "R_UPPER_ARM",
    "L_LOWER_ARM",
    "R_LOWER_ARM",
    "L_KNEE",
    "R_KNEE",
]

# Map each of the 18 output bones to its primary driving IMU slot (-1 = HMD root)
BONE_TO_IMU: list[int] = [
    -1,  # HEAD
    2,   # NECK (driven by HMD + CHEST spine)
    2,   # UPPER_CHEST
    2,   # CHEST
    1,   # WAIST
    0,   # HIP
    3,   # L_THIGH
    4,   # R_THIGH
    5,   # L_SHIN
    6,   # R_SHIN
    5,   # L_FOOT
    6,   # R_FOOT
    7,   # L_UPPER_ARM
    8,   # R_UPPER_ARM
    7,   # L_LOWER_ARM
    8,   # R_LOWER_ARM
    3,   # L_KNEE (computed knee: L_THIGH + 85% L_SHIN yaw/roll if extendedKnee)
    4,   # R_KNEE
]

DEFAULT_FULL_OFFSETS: dict[str, float] = {
    "headShift": 0.14266,
    "neckLength": 0.07949,
    "upperChestLength": 0.19991,
    "chestLength": 0.19991,
    "chestOffset": 0.0,
    "waistLength": 0.18464,
    "hipLength": 0.041122817,
    "hipOffset": 0.0,
    "hipsWidth": 0.26,
    "upperLegLength": 0.41781,
    "lowerLegLength": 0.50828,
    "footLength": 0.05,
    "footShift": -0.05,
    "skeletonOffset": 0.0,
    "shouldersDistance": 0.10,
    "shouldersWidth": 0.35,
    "upperArmLength": 0.31701,
    "lowerArmLength": 0.29422,
    "handDistanceY": 0.035,
    "handDistanceZ": 0.13,
    "elbowOffset": 0.0,
}

# 13-edge sphere disagreement graph (E0..E8 + multi-hop + HMD anchors)
SPHERE_EDGES: list[tuple[int, int, str]] = [
    (0, 1, "HIP->WAIST"),
    (1, 2, "WAIST->CHEST"),
    (0, 3, "HIP->L_TH"),
    (0, 4, "HIP->R_TH"),
    (3, 5, "L_TH->L_SH"),
    (4, 6, "R_TH->R_SH"),
    (2, 7, "CH->L_UA"),
    (2, 8, "CH->R_UA"),
    (0, 2, "HIP->CHEST"),
    (-1, 2, "HMD->CHEST"),
    (-1, 1, "HMD->WAIST"),
    (0, 5, "HIP->L_SH"),
    (0, 6, "HIP->R_SH"),
]

# Human_max + 10 deg Swing-Twist joint-ROM cones (deg)
CONE_LIMITS: dict[tuple[int, int], dict[str, float]] = {
    (0, 1): {"cone_max": 66.0, "flex_min": -32.0, "flex_max": 66.0, "lat_max": 28.0, "twist_max": 24.0},
    (1, 2): {"cone_max": 51.0, "flex_min": -47.0, "flex_max": 50.0, "lat_max": 45.0, "twist_max": 44.0},
    (0, 2): {"cone_max": 87.0, "flex_min": -55.0, "flex_max": 87.0, "lat_max": 64.0, "twist_max": 51.0},
    (0, 3): {"cone_max": 130.0, "flex_min": -37.0, "flex_max": 130.0, "lat_max": 90.0, "twist_max": 55.0},
    (0, 4): {"cone_max": 130.0, "flex_min": -37.0, "flex_max": 130.0, "lat_max": 90.0, "twist_max": 55.0},
    (3, 5): {"cone_max": 165.0, "flex_min": -15.0, "flex_max": 165.0, "lat_max": 35.0, "twist_max": 70.0},
    (4, 6): {"cone_max": 165.0, "flex_min": -15.0, "flex_max": 165.0, "lat_max": 35.0, "twist_max": 70.0},
}

DEFAULT_DCS_PARAMS: dict[str, float] = {
    "d_0": 0.105,          # 10.5 cm clean gait deadzone for 0.75 s D2_B2 contradiction
    "d_s": 0.055,          # 5.5 cm sphere scale
    "a_0": 1.10,           # 1.10 m/s^2 zpSVF4 acceleration residual deadzone
    "a_s": 0.55,           # 0.55 m/s^2 accel scale
    "bp_0": 2.20,          # 2.20 m/s^2 isolated [5, 14] Hz wobble band deadzone
    "bp_s": 1.20,          # 1.20 m/s^2 wobble scale
    "bp_ratio": 2.60,      # Require node [5, 14] Hz >= 2.6x body median (rejects clean dancing)
    "cone_0": 1.0,         # 1.0 deg cone strain deadzone above 66/51/87/130/165
    "cone_s": 8.0,         # 8.0 deg cone scale
    "thor_0": 35.0,        # 35.0 deg th_thor deadzone
    "thor_s": 10.0,        # 10.0 deg th_thor scale
    "phi": 1.0,            # DCS Phi threshold
    "tau_pos": 0.25,       # Landed sphere position re-anchor time constant (s)
    "s_mem_cap": 12.0,     # Shock-hold memory seed cap
    "tau_mem_o": 3.5,      # Offline hold decay constant (s)
    "w_body_scale": 1.00,  # Offline MAP R_body prior scale
}


def compute_ref_algo_hash() -> str:
    """Compute SHA-256 of REF_ALGO_VERSION + permanent reference pipeline source files for cache versioning."""
    h = hashlib.sha256()
    h.update(REF_ALGO_VERSION.encode("ascii"))
    h.update(b"\0")
    for fname in ("offline_pose_reconstructor.py", "forensic_reconstruct.py", "read_highrate_rec.py"):
        fpath = TOOLS_DIR / fname
        if fpath.is_file():
            h.update(fname.encode("ascii"))
            h.update(b"\0")
            h.update(fpath.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Vectorized SO(3), Gap Interpolation & Batch Mounting Helpers
# ---------------------------------------------------------------------------

def so3_log_vec(R: np.ndarray) -> np.ndarray:
    """Vectorized SO(3) logarithm (..., 3, 3) -> rotation vector (..., 3) in radians."""
    tr = np.clip(0.5 * (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0), -1.0, 1.0)
    th = np.arccos(tr)
    skew = np.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], axis=-1)
    sin_th = np.sin(th)
    scale = np.where(th > 1e-4, th / np.maximum(2.0 * sin_th, 1e-9), 0.5)
    out = skew * scale[..., None]
    near_pi = th > (math.pi - 1e-2)
    if np.any(near_pi):
        for idx in np.argwhere(near_pi):
            M = R[tuple(idx)]
            vals, vecs = np.linalg.eigh(0.5 * (M + M.T))
            ax = vecs[:, int(np.argmax(vals))]
            if float(np.dot(ax, skew[tuple(idx)])) < 0.0:
                ax = -ax
            out[tuple(idx)] = ax * th[tuple(idx)]
    return out


def so3_exp_mat(v: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues exponential map (..., 3) -> SO(3) (..., 3, 3)."""
    th = np.linalg.norm(v, axis=-1)
    ax = v / np.maximum(th[..., None], 1e-12)
    kx, ky, kz = ax[..., 0], ax[..., 1], ax[..., 2]
    z = np.zeros_like(kx)
    K = np.stack([
        np.stack([z, -kz, ky], axis=-1),
        np.stack([kz, z, -kx], axis=-1),
        np.stack([-ky, kx, z], axis=-1),
    ], axis=-2)
    I = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape).copy()
    st = np.where(th > 1e-5, np.sin(th), th)[..., None, None]
    ct = np.where(th > 1e-5, 1.0 - np.cos(th), 0.5 * th * th)[..., None, None]
    return project_so3(I + st * K + ct * (K @ K))


def slerp_so3_batch(R0: np.ndarray, R1: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """Exact geodesic SO(3) SLERP from R0 to R1 by scalar or broadcastable alpha."""
    R_rel = np.einsum("...ji,...jk->...ik", R0, R1)
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    th = np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
    w = np.stack([
        R_rel[..., 2, 1] - R_rel[..., 1, 2],
        R_rel[..., 0, 2] - R_rel[..., 2, 0],
        R_rel[..., 1, 0] - R_rel[..., 0, 1],
    ], axis=-1)
    scale = np.where(th > 1e-4, 1.0 / np.maximum(2.0 * np.sin(th), 1e-9), 0.5)
    axis = w * scale[..., None]
    ax_n = np.linalg.norm(axis, axis=-1, keepdims=True)
    u = np.where(ax_n > 1e-9, axis / np.maximum(ax_n, 1e-12), 0.0)
    a_th = np.asarray(alpha, dtype=np.float64) * th
    K = np.zeros_like(R0)
    K[..., 0, 1] = -u[..., 2]
    K[..., 0, 2] = u[..., 1]
    K[..., 1, 0] = u[..., 2]
    K[..., 1, 2] = -u[..., 0]
    K[..., 2, 0] = -u[..., 1]
    K[..., 2, 1] = u[..., 0]
    I = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    R_delta = I + np.sin(a_th)[..., None, None] * K + (1.0 - np.cos(a_th))[..., None, None] * (K @ K)
    return R0 @ R_delta


def solve_tridiagonal_block3(diag_h: np.ndarray, off_lam: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve symmetric positive-definite tridiagonal system (diag_h I + L_lam) X = rhs across (N, 3)."""
    n = len(diag_h)
    ab = np.zeros((2, n), dtype=np.float64)
    ab[0, 1:] = -off_lam[:-1]
    ab[1, :] = diag_h
    ab[1, 1:] += off_lam[:-1]
    ab[1, :-1] += off_lam[:-1]
    return linalg.solveh_banded(ab, rhs, lower=False)


def slerp_so3_gaps(t: np.ndarray, R: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate across non-fresh SO(3) samples via elementwise interp + SVD SO(3) projection."""
    if np.all(valid):
        return R.copy()
    idx_v = np.where(valid)[0]
    if len(idx_v) < 2:
        return R.copy()
    out = R.copy()
    M_flat = R[idx_v].reshape(len(idx_v), 9)
    M_interp = np.column_stack([np.interp(t, t[idx_v], M_flat[:, j]) for j in range(9)]).reshape(len(t), 3, 3)
    bad = ~valid
    out[bad] = project_so3(M_interp[bad])
    return out


def interpolate_stale_vec(t: np.ndarray, V: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate across non-fresh 3D vectors using CubicSpline with edge clamping."""
    if np.all(valid):
        return V.copy()
    idx_v = np.where(valid)[0]
    if len(idx_v) < 2:
        return V.copy()
    out = V.copy()
    try:
        if len(idx_v) >= 4:
            cs = CubicSpline(t[idx_v], V[idx_v], axis=0, bc_type="natural", extrapolate=False)
            bad = ~valid
            vals = np.where(np.isfinite(cs(t[bad])), cs(t[bad]), 0.0)
            edge_l = t[bad] < t[idx_v[0]]
            edge_r = t[bad] > t[idx_v[-1]]
            if np.any(edge_l):
                vals[edge_l] = V[idx_v[0]]
            if np.any(edge_r):
                vals[edge_r] = V[idx_v[-1]]
            out[bad] = vals
            return out
    except Exception:
        pass
    for j in range(V.shape[1]):
        out[:, j] = np.interp(t, t[idx_v], V[idx_v, j])
    return out


def solve_world_heading_fix_psi(R_raw: np.ndarray, R_adj: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Solve psi and local mounting L minimizing sum_t || R_adj(t) - Ry(psi) @ R_raw(t) @ L ||_F^2."""
    P_y = np.diag([0.0, 1.0, 0.0])
    P_c = np.diag([1.0, 0.0, 1.0])
    P_s = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    M_y = np.einsum("tji,jk,tkl->il", R_raw, P_y, R_adj)
    M_c = np.einsum("tji,jk,tkl->il", R_raw, P_c, R_adj)
    M_s = np.einsum("tji,jk,tkl->il", R_raw, P_s, R_adj)

    best_sc, best_psi = -1e18, 0.0
    for psi in np.linspace(-math.pi, math.pi, 360, endpoint=False):
        M = M_y + math.cos(psi) * M_c + math.sin(psi) * M_s
        U, S, Vt = np.linalg.svd(M)
        det = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
        sc = float(S[0] + S[1] + det * S[2])
        if sc > best_sc:
            best_sc, best_psi = sc, float(psi)
    for psi in np.linspace(best_psi - 0.025, best_psi + 0.025, 101):
        M = M_y + math.cos(psi) * M_c + math.sin(psi) * M_s
        U, S, Vt = np.linalg.svd(M)
        det = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
        sc = float(S[0] + S[1] + det * S[2])
        if sc > best_sc:
            best_sc, best_psi = sc, float(psi)

    M = M_y + math.cos(best_psi) * M_c + math.sin(best_psi) * M_s
    U, _, Vt = np.linalg.svd(M)
    if np.linalg.det(U @ Vt) < 0.0:
        U[:, -1] *= -1.0
    L = U @ Vt
    R_pred = np.einsum("ij,tjk,kl->til", rot_y_mat(best_psi), R_raw, L)
    err_deg = float(np.sqrt(np.mean(geodesic_deg(R_pred, R_adj) ** 2)))
    return best_psi, err_deg, L


def extract_mount_and_psi(rr: np.ndarray, ra: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-IMU (psi_rad[9], L_mount[9,3,3], rmse_deg[9]) from raw & adj rotations."""
    st = max(1, len(rr) // 1600)
    psi = np.zeros(9, dtype=np.float64)
    L_mount = np.zeros((9, 3, 3), dtype=np.float64)
    err = np.zeros(9, dtype=np.float64)
    for k in range(9):
        psi[k], err[k], L_mount[k] = solve_world_heading_fix_psi(rr[::st, k], ra[::st, k])
    return psi, L_mount, err


def _hmd_yaw_rad_array(r_hmd: np.ndarray) -> np.ndarray:
    """Exact IkMath.hmdYawRad: forward = -col2, fallback to up-axis if looking straight up/down."""
    fx, fz = -r_hmd[:, 0, 2], -r_hmd[:, 2, 2]
    hn = np.hypot(fx, fz)
    ux, uz = r_hmd[:, 0, 1], r_hmd[:, 2, 1]
    yaw_fwd = np.arctan2(-fx, -fz)
    yaw_fb = np.arctan2(-ux, -uz)
    return wrap_rad(np.where(hn >= 0.25, yaw_fwd, yaw_fb))


def _svd2x2_principal(sxx: float, sxz: float, szz: float) -> tuple[float, float, float]:
    mat = np.array([[sxx, sxz], [sxz, szz]], dtype=np.float64)
    vals, vecs = np.linalg.eigh(mat)
    l1, l2 = float(vals[1]), float(vals[0])
    ux, uz = float(vecs[0, 1]), float(vecs[1, 1])
    plan = math.sqrt(max(l1, 0.0) / max(l2, 1e-12)) if l1 > 1e-12 else 0.0
    return ux, uz, plan


def solve_batch_mount_offline(
    t: np.ndarray,
    ph: np.ndarray,
    r_hmd: np.ndarray,
    r_raw: np.ndarray,
    conn_mask: np.ndarray,
    global_stand_hmd_y: float = 0.0,
) -> dict[str, Any]:
    """Offline SmartStand + planar squat/arm-circle mounting solver (mirrors ContinuousMountingCalibrator)."""
    n = len(t)
    if n < 20:
        return {
            "psi": np.zeros(9), "L_mount": np.broadcast_to(np.eye(3), (9, 3, 3)).copy(),
            "conf": np.zeros(9, dtype=bool), "peaks": np.zeros(9), "plans": np.zeros(9),
        }

    # Subsample to ~50 Hz for fast batch stand + planar squat solve
    step = max(1, int(round(0.02 / max(float(np.median(np.diff(t))), 1e-4))))
    idx_s = np.arange(0, n, step)
    ts = t[idx_s]
    phs = ph[idx_s]
    rhs = r_hmd[idx_s]
    rrs = r_raw[idx_s]
    conns = conn_mask[idx_s]
    ns = len(ts)

    t0 = float(ts[0])
    dur = float(ts[-1] - t0)
    settle = 1.0 if dur >= 15.0 else 0.0
    i_settle = int(np.searchsorted(ts, t0 + settle))
    if i_settle >= ns - 10:
        i_settle = 0
    dt_med = float(np.clip(np.median(np.diff(ts)), 0.005, 0.20))
    win_len = int(np.clip(round(1.0 / dt_med), 8, max(8, ns - i_settle)))
    hmd_p90 = float(np.percentile(phs[i_settle:, 1], 90))

    dts = np.maximum(1e-3, np.diff(ts, prepend=ts[0] - dt_med))
    om_max = geodesic_deg(rhs, np.concatenate([rhs[0:1], rhs[:-1]], axis=0)) / dts
    for k in range(9):
        if np.any(conns[:, k]):
            om_k = geodesic_deg(rrs[:, k], np.concatenate([rrs[0:1, k], rrs[:-1, k]], axis=0)) / dts
            om_max = np.maximum(om_max, om_k)
    om_max[0] = om_max[1] if ns > 1 else 0.0

    best_s = i_settle
    best_score = 1e18
    for s0 in range(i_settle, max(i_settle + 1, ns - win_len + 1)):
        if float(np.min(phs[s0:s0 + win_len, 1])) < hmd_p90 - 0.10:
            continue
        sl = om_max[s0:s0 + win_len]
        mean_om = float(np.mean(sl))
        peak_om = float(np.max(sl))
        score = mean_om + 0.1 * peak_om + 0.002 * (float(ts[s0]) - t0)
        if mean_om < 12.0 and score < best_score:
            best_score = score
            best_s = s0

    if (best_score >= 1e18) or (global_stand_hmd_y > 0.80 and hmd_p90 < global_stand_hmd_y - 0.25):
        return {
            "psi": np.zeros(9), "L_mount": np.broadcast_to(np.eye(3), (9, 3, 3)).copy(),
            "conf": np.zeros(9, dtype=bool), "peaks": np.zeros(9), "plans": np.zeros(9),
        }

    hy_full = _hmd_yaw_rad_array(rhs)
    hy_stand = math.atan2(
        float(np.sum(np.sin(hy_full[best_s:best_s + win_len]))),
        float(np.sum(np.cos(hy_full[best_s:best_s + win_len]))),
    )
    y_stand = float(np.mean(phs[best_s:best_s + win_len, 1]))
    r_stand = np.array([project_so3(np.sum(rrs[best_s:best_s + win_len, k], axis=0)) for k in range(9)])

    sl_e = slice(i_settle, ns)
    te = ts[sl_e]
    phe = phs[sl_e]
    hye = hy_full[sl_e]
    rre = rrs[sl_e]
    ne = len(te)
    pad = max(2, int(round(0.20 / dt_med)))

    dt2 = np.maximum(1e-3, te[2:] - te[:-2])
    spd = np.zeros(ne, dtype=np.float64)
    if ne >= 3:
        spd[1:-1] = np.hypot(phe[2:, 0] - phe[:-2, 0], phe[2:, 2] - phe[:-2, 2]) / dt2
        spd[0], spd[-1] = spd[1], spd[-2]

    dhy = hye - hy_stand
    c_h, s_h = np.cos(-dhy), np.sin(-dhy)
    vx = np.zeros((9, ne), dtype=np.float64)
    vz = np.zeros((9, ne), dtype=np.float64)
    tilt = np.zeros((9, ne), dtype=np.float64)
    for k in range(9):
        v = np.einsum("tij,j->ti", rre[:, k], r_stand[k, 1, :])
        tilt[k] = np.degrees(np.arccos(np.clip(v[:, 1], -1.0, 1.0)))
        vx[k] = c_h * v[:, 0] + s_h * v[:, 2]
        vz[k] = -s_h * v[:, 0] + c_h * v[:, 2]

    th_tilt = 0.5 * (tilt[3] + tilt[4])
    non_walk = ~((spd > 0.35) & (phe[:, 1] >= 0.85 * y_stand) & (th_tilt < 25.0))
    ep_thresh = max(10.0, 0.50 * float(np.max(th_tilt[non_walk])) if np.any(non_walk) else 10.0)
    squat_mask = np.zeros(ne, dtype=bool)
    i0 = 0
    while i0 < ne:
        if non_walk[i0] and th_tilt[i0] >= 5.0:
            sa = i0
            pk = 0.0
            while i0 < ne and non_walk[i0] and th_tilt[i0] >= 5.0:
                pk = max(pk, float(th_tilt[i0]))
                i0 += 1
            if pk >= ep_thresh:
                squat_mask[max(0, sa - pad):min(ne, i0 + pad)] = True
        else:
            i0 += 1
    deep_thresh = 0.70 * max(float(np.max(th_tilt[squat_mask])) if np.any(squat_mask) else 1.0, 1.0)
    deep_mask = squat_mask & (th_tilt >= deep_thresh)

    def _solve_k(k: int, mask: np.ndarray, dmask: np.ndarray) -> tuple[bool, float, float, float]:
        if not np.any(mask):
            return False, 0.0, 0.0, 0.0
        pk = float(np.max(tilt[k, mask]))
        sign_r = np.array([float(np.mean(vx[k, dmask])), float(np.mean(vz[k, dmask]))]) if np.any(dmask) else np.zeros(2)
        act = mask & (tilt[k] >= 3.0)
        if int(np.sum(act)) < 3:
            act = mask
        ax, az = vx[k, act], vz[k, act]
        sxx, sxz, szz = float(np.sum(ax * ax)), float(np.sum(ax * az)), float(np.sum(az * az))
        ux, uz, plan = _svd2x2_principal(sxx, sxz, szz)
        if sign_r[0] * ux + sign_r[1] * uz < 0.0:
            ux, uz = -ux, -uz
        for _ in range(5):
            perp = np.abs(ax * (-uz) + az * ux)
            sc = max(float(np.median(perp)) * 1.4826, 0.015)
            wt = np.minimum(1.0, (1.345 * sc) / np.maximum(perp, 1e-6))
            ux, uz, _ = _svd2x2_principal(
                float(np.sum(wt * ax * ax)), float(np.sum(wt * ax * az)), float(np.sum(wt * az * az))
            )
            if sign_r[0] * ux + sign_r[1] * uz < 0.0:
                ux, uz = -ux, -uz
        yaw = math.atan2(ux, uz)
        if k not in (3, 4):
            yaw -= math.pi
        phi_k = float(wrap_rad(-yaw))
        rms_t = math.sqrt(max(0.0, (sxx + szz) / max(1, len(ax))))
        ok = (
            (pk >= 15.0)
            and (plan >= 3.0)
            and bool(np.any(dmask))
            and (math.hypot(sign_r[0], sign_r[1]) >= max(0.08, 0.25 * rms_t))
        )
        return ok, phi_k, pk, plan

    phi = np.zeros(9, dtype=np.float64)
    conf = np.zeros(9, dtype=bool)
    peaks = np.zeros(9, dtype=np.float64)
    plans = np.zeros(9, dtype=np.float64)
    for k in range(9):
        ok, phk, pk, pl = _solve_k(k, squat_mask, deep_mask)
        if not ok and k in (0, 1, 2, 5, 6, 7, 8):
            best_sc_b = -1.0
            i0 = 0
            while i0 < ne:
                if non_walk[i0] and tilt[k, i0] >= 5.0:
                    sa = i0
                    epk = 0.0
                    while i0 < ne and non_walk[i0] and tilt[k, i0] >= 5.0:
                        epk = max(epk, float(tilt[k, i0]))
                        i0 += 1
                    eb = i0
                    if epk >= 15.0 and eb - sa >= 5:
                        bm = np.zeros(ne, dtype=bool)
                        bm[max(0, sa - pad):min(ne, eb + pad)] = True
                        dm = bm & (tilt[k] >= 0.70 * epk)
                        okb, phb, pkb, plb = _solve_k(k, bm, dm)
                        if okb and plb * pkb > best_sc_b:
                            best_sc_b = plb * pkb
                            ok, phk, pk, pl = okb, phb, pkb, plb
                else:
                    i0 += 1
        conf[k], phi[k], peaks[k], plans[k] = ok, phk, pk, pl

    psi_out = np.zeros(9, dtype=np.float64)
    L_out = np.zeros((9, 3, 3), dtype=np.float64)
    for k in range(9):
        if conf[k]:
            L_out[k] = r_stand[k].T @ rot_y_mat(-phi[k])
            psi_out[k] = float(wrap_rad(hy_stand + phi[k]))
        else:
            L_out[k] = r_stand[k].T
            psi_out[k] = float(wrap_rad(hy_stand))

    return {
        "psi": psi_out,
        "L_mount": L_out,
        "conf": conf,
        "peaks": peaks,
        "plans": plans,
        "hy_stand_rad": hy_stand,
    }


# ---------------------------------------------------------------------------
# Proportions Sanity & Session Loader (`load_calibrated_session`)
# ---------------------------------------------------------------------------

def _resolve_bone_offsets(
    meta: dict[str, Any] | None,
    ph: np.ndarray,
    use_meta_bo_strict: bool = False,
) -> tuple[dict[str, float], str]:
    """Load calibrated boneOffsets from meta.json, falling back cleanly if missing/railed."""
    bo = dict(DEFAULT_FULL_OFFSETS)
    if not isinstance(meta, dict) or not isinstance(meta.get("boneOffsets"), dict):
        stand_h = float(np.percentile(ph[:, 1], 92))
        if stand_h > 1.0:
            scale = stand_h / 1.635
            for k in ("neckLength", "upperChestLength", "chestLength", "waistLength", "hipLength",
                      "upperLegLength", "lowerLegLength", "upperArmLength", "lowerArmLength"):
                bo[k] *= scale
        return bo, "hmd_height_scaled_default"

    bm = meta["boneOffsets"]
    for k in list(bo.keys()):
        v = bm.get(k)
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            if k in ("chestOffset", "hipOffset", "footShift", "skeletonOffset", "elbowOffset") or float(v) > 1e-4:
                bo[k] = float(v)

    if use_meta_bo_strict:
        return bo, "meta"

    # Check for uncalibrated / railed AutoBone artifacts (e.g. 034031 or un-finished 095645)
    is_railed = (
        bo["lowerLegLength"] < 0.44
        or bo["upperLegLength"] > 0.52
        or bo["hipsWidth"] < 0.18
        or (not bool(meta.get("finished", True)) and abs(bo["lowerLegLength"] - 0.50) < 1e-4)
    )
    if is_railed:
        stand_h = float(np.percentile(ph[:, 1], 92))
        ref_bo = dict(DEFAULT_FULL_OFFSETS)
        if stand_h > 1.0:
            scale = stand_h / 1.635
            for k in ("neckLength", "upperChestLength", "chestLength", "waistLength", "hipLength",
                      "upperLegLength", "lowerLegLength", "upperArmLength", "lowerArmLength"):
                ref_bo[k] *= scale
        return ref_bo, "meta_railed_fallback_hmd"
    return bo, "meta"


def load_calibrated_session(
    slimebin_path: str | Path,
    use_meta_bo_strict: bool = False,
) -> dict[str, Any]:
    """Load `.slimebin`, calibrate proportions & per-rc mounting (`pcbLocalRot`, `psi`), and interpolate stale samples."""
    bin_path = Path(slimebin_path)
    d = load_slimebin(bin_path)
    n = int(d["n_frames"])
    if n < 30:
        raise ValueError(f"Insufficient frames ({n}) in {bin_path}")

    t_abs = d["t_s"].astype(np.float64)
    t = t_abs - t_abs[0]
    dt_med = float(np.median(np.diff(t[:min(400, n)]))) if n >= 2 else 0.00625
    dt = np.diff(t, prepend=t[0] - dt_med)
    dt = np.clip(dt, 1e-4, 0.25)
    fs_hz = 1.0 / max(float(np.median(dt)), 1e-4)

    rc = d["reset_counter"].astype(np.int32)
    conn = d["imu_connected"].astype(bool)
    age_ms = d["imu_age_ms"].astype(np.float64)
    fresh_raw = conn & (age_ms >= -0.5) & (age_ms <= 50.0)
    slot_present = np.sum(conn, axis=0) > 0
    mode_6t = bool(not slot_present[1])

    ph_raw = d["native_pos"][:, 0].astype(np.float64)
    rh_raw = q_to_mat(d["native_rot"][:, 0])
    r_raw = q_to_mat(d["imu_raw_rot"])
    r_adj = q_to_mat(d["imu_adj_rot"])
    a_raw = d["imu_lin_acc"].astype(np.float64)

    # Global discontinuity / HMD-freeze / pause / stale-HMD detection
    dp_hmd = np.linalg.norm(np.diff(ph_raw, axis=0, prepend=ph_raw[0:1]), axis=-1)
    dq_hmd = geodesic_deg(rh_raw, np.concatenate([rh_raw[0:1], rh_raw[:-1]], axis=0))
    frozen_step = (dp_hmd < 1e-7) & (dq_hmd < 1e-7)
    hmd_frozen = np.zeros(n, dtype=bool)
    if n >= 3:
        f3 = frozen_step[:-2] & frozen_step[1:-1] & frozen_step[2:]
        hmd_frozen[:-2] |= f3
        hmd_frozen[1:-1] |= f3
        hmd_frozen[2:] |= f3
    pause_trk = d["pause_tracking"].astype(bool)
    nat_conn0 = d["native_connected"][:, 0].astype(bool)
    nat_age0 = d["native_age_ms"][:, 0].astype(np.float64)
    hmd_stale = pause_trk | (~nat_conn0) | (nat_age0 < -0.5) | (nat_age0 > 50.0)
    hmd_jump = (dp_hmd > 0.25) | (dq_hmd > 30.0)
    gap_jump = np.zeros(n, dtype=bool)
    gap_jump[1:] = np.diff(t) > 0.15
    rc_jump = np.zeros(n, dtype=bool)
    rc_jump[1:] = rc[1:] != rc[:-1]

    discont = gap_jump | rc_jump | hmd_jump
    bad_global = hmd_frozen | hmd_stale
    pad_fr = max(1, int(round(0.35 * fs_hz)))
    for b_idx in np.where(discont)[0]:
        bad_global[max(0, b_idx - pad_fr):min(n, b_idx + pad_fr + 1)] = True

    # Clean HMD across frozen/stale segments for continuous FK derivatives
    hmd_ok = (~hmd_frozen) & (~hmd_stale)
    ph = interpolate_stale_vec(t, ph_raw, hmd_ok) if not np.all(hmd_ok) else ph_raw.copy()
    rh = slerp_so3_gaps(t, rh_raw, hmd_ok) if not np.all(hmd_ok) else rh_raw.copy()
    global_stand_hmd_y = float(np.percentile(ph[hmd_ok, 1], 95)) if np.any(hmd_ok) else float(np.percentile(ph[:, 1], 95))

    bo, prop_src = _resolve_bone_offsets(d.get("meta"), ph, use_meta_bo_strict=use_meta_bo_strict)
    resets_by_rc = {int(r["resetCounter"]): r for r in d.get("resets", []) if "resetCounter" in r}

    # Build contiguous rc segments
    rc_breaks = np.where(rc_jump)[0]
    rc_starts = np.concatenate(([0], rc_breaks))
    rc_ends = np.concatenate((rc_breaks, [n]))

    # Inspect mounting validity per rc segment
    seg_meta: list[dict[str, Any]] = []
    explicit_mount_segs: list[int] = []
    native_prior_segs: list[int] = []
    n_req_nontrivial = max(3, int(np.sum(slot_present)) - 2)
    for seg_i, (s0, s1) in enumerate(zip(rc_starts, rc_ends)):
        rcv = int(rc[s0])
        rst = resets_by_rc.get(rcv)
        rst_type = str(rst.get("type", "")).lower() if rst else ("start" if seg_i == 0 else "yaw")
        st = max(1, (s1 - s0) // 1600)
        sel = np.arange(s0, s1, st)
        rr_s = r_raw[sel]
        ra_s = r_adj[sel]
        dy_raw_adj = np.max(np.abs(ra_s[:, :, 1, 1] - rr_s[:, :, 1, 1]), axis=0)
        n_nontrivial_mount = int(np.sum(dy_raw_adj[slot_present] > 0.015))
        psi_s, L_s, err_s = extract_mount_and_psi(rr_s, ra_s)
        up_s = (
            (ra_s[:, 0, 1, 1] > 0.94)
            & (ra_s[:, 2, 1, 1] > 0.94)
            & (ra_s[:, 3, 1, 1] > 0.90)
            & (ra_s[:, 4, 1, 1] > 0.90)
        )
        up_cnt = int(up_s.sum())
        active_err_max = float(np.max(err_s[slot_present])) if np.any(slot_present) else 0.0
        is_explicit_mount = (rst_type in ("mounting", "full")) and (up_cnt >= 15) and (active_err_max < 3.0)
        is_native_prior = (n_nontrivial_mount >= n_req_nontrivial) and (up_cnt >= 15) and (active_err_max < 3.0)
        if is_explicit_mount:
            explicit_mount_segs.append(seg_i)
        if is_native_prior:
            native_prior_segs.append(seg_i)
        seg_meta.append({
            "seg_idx": seg_i,
            "s0": int(s0),
            "s1": int(s1),
            "rc": rcv,
            "reset_type": rst_type,
            "t_mid": float(np.median(t[s0:s1])),
            "psi_native": psi_s,
            "L_native": L_s,
            "fit_err_deg": err_s,
            "active_err_max": active_err_max,
            "up_count": up_cnt,
            "n_nontrivial_mount": n_nontrivial_mount,
            "is_explicit_mount": is_explicit_mount,
            "is_native_prior": is_native_prior,
        })

    def _xfer_mount_from(sm_cur: dict[str, Any], ref_sm: dict[str, Any]) -> None:
        s0_c, s1_c = sm_cur["s0"], sm_cur["s1"]
        L_ref = ref_sm["L_native"]
        psi_xfer = np.zeros(9, dtype=np.float64)
        st = max(1, (s1_c - s0_c) // 1600)
        sel = np.arange(s0_c, s1_c, st)
        for k in range(9):
            if slot_present[k]:
                r_mid = r_raw[sel, k] @ L_ref[k]
                if sm_cur["n_nontrivial_mount"] >= 3:
                    psi_xfer[k], _, _ = solve_world_heading_fix_psi(r_mid, r_adj[sel, k])
                else:
                    hy = _hmd_yaw_rad_array(rh[sel])
                    ky = vertical_yaw_rad(r_mid)
                    psi_xfer[k] = float(wrap_rad(np.median(wrap_rad(hy - ky))))
        sm_cur["L_mount"] = L_ref.copy()
        sm_cur["psi"] = psi_xfer
        sm_cur["mount_conf"] = slot_present.copy()
        sm_cur["mount_src"] = f"xfer_rc{ref_sm['rc']}"

    # Assign clean mounting (L_mount / pcbLocalRot) and psi per rc segment
    for seg_i, sm in enumerate(seg_meta):
        s0, s1 = sm["s0"], sm["s1"]
        if sm["is_explicit_mount"]:
            sm["L_mount"] = sm["L_native"]
            sm["psi"] = sm["psi_native"]
            sm["mount_conf"] = slot_present.copy()
            sm["mount_src"] = f"explicit_{sm['reset_type']}_rc{sm['rc']}"
        elif explicit_mount_segs:
            best_j = min(explicit_mount_segs, key=lambda j: abs(seg_meta[j]["t_mid"] - sm["t_mid"]))
            if sm["rc"] > seg_meta[best_j]["rc"] and sm["up_count"] >= 15 and sm["active_err_max"] < 3.0:
                sm["L_mount"] = sm["L_native"]
                sm["psi"] = sm["psi_native"]
                sm["mount_conf"] = slot_present.copy()
                sm["mount_src"] = f"post_mount_rc{sm['rc']}"
            else:
                _xfer_mount_from(sm, seg_meta[best_j])
        else:
            if sm["is_native_prior"] or (
                (not native_prior_segs)
                and (sm["n_nontrivial_mount"] >= n_req_nontrivial)
                and (sm["active_err_max"] < 3.0)
            ):
                sm["L_mount"] = sm["L_native"]
                sm["psi"] = sm["psi_native"]
                sm["mount_conf"] = slot_present.copy()
                sm["mount_src"] = f"native_prior_rc{sm['rc']}"
            elif native_prior_segs and sm["up_count"] < 15:
                best_j = min(native_prior_segs, key=lambda j: abs(seg_meta[j]["t_mid"] - sm["t_mid"]))
                _xfer_mount_from(sm, seg_meta[best_j])
            else:
                mnt = solve_batch_mount_offline(
                    t[s0:s1], ph[s0:s1], rh[s0:s1], r_raw[s0:s1], conn[s0:s1],
                    global_stand_hmd_y=global_stand_hmd_y,
                )
                sm["L_mount"] = mnt["L_mount"]
                sm["psi"] = mnt["psi"]
                sm["mount_conf"] = mnt["conf"] & slot_present
                sm["mount_src"] = f"batch_mount({int(np.sum(sm['mount_conf']))}/{int(np.sum(slot_present))})"

    # Build clean gap-interpolated R_meas_0, a_w_0, per-frame L_mount_arr, psi_arr
    R_meas_0 = np.zeros_like(r_raw)
    a_w_0 = np.zeros_like(a_raw)
    L_mount_arr = np.zeros((n, 9, 3, 3), dtype=np.float64)
    psi_arr = np.zeros((n, 9), dtype=np.float64)
    mount_conf_arr = np.zeros((n, 9), dtype=bool)

    for sm in seg_meta:
        s0, s1 = sm["s0"], sm["s1"]
        ts = t[s0:s1]
        rr_seg = r_raw[s0:s1].copy()
        la_seg = a_raw[s0:s1].copy()
        fr_seg = fresh_raw[s0:s1]

        for k in range(9):
            if not slot_present[k]:
                continue
            if not np.all(fr_seg[:, k]):
                rr_seg[:, k] = slerp_so3_gaps(ts, rr_seg[:, k], fr_seg[:, k])
                la_seg[:, k] = interpolate_stale_vec(ts, la_seg[:, k], fr_seg[:, k])

        psi_k = sm["psi"]
        L_k = sm["L_mount"]
        R_meas_0[s0:s1] = np.einsum("kij,nkjm,kml->nkil", rot_y_mat(psi_k), rr_seg, L_k)
        a_w_0[s0:s1] = np.einsum("kij,nkj->nki", rot_y_mat(psi_k), la_seg)
        L_mount_arr[s0:s1] = L_k[None, :, :, :]
        psi_arr[s0:s1] = psi_k[None, :]
        mount_conf_arr[s0:s1] = sm["mount_conf"][None, :]

    # For reduced topologies (6T/7T), mirror HIP into absent WAIST inside 9x9 graph and copy clean chest/eye for arms
    if mode_6t:
        R_meas_0[:, 1] = R_meas_0[:, 0]
        a_w_0[:, 1] = a_w_0[:, 0]
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            R_meas_0[:, k_arm] = R_meas_0[:, 2]
            a_w_0[:, k_arm] = a_w_0[:, 2]

    return {
        "raw": d,
        "path": str(bin_path),
        "rec_id": bin_path.name,
        "n": n,
        "t": t,
        "t_abs": t_abs,
        "dt": dt,
        "fs_hz": fs_hz,
        "fs_scale": fs_hz / 25.0,
        "rc": rc,
        "rc_jump": rc_jump,
        "gap_jump": gap_jump,
        "bad_global": bad_global,
        "hmd_frozen": hmd_frozen,
        "fresh_raw": fresh_raw,
        "slot_present": slot_present,
        "mode_6t": mode_6t,
        "bo": bo,
        "proportions_source": prop_src,
        "ph": ph,
        "rh": rh,
        "r_raw": r_raw,
        "r_adj": r_adj,
        "R_meas_0": R_meas_0,
        "a_w_0": a_w_0,
        "L_mount": L_mount_arr,
        "psi": psi_arr,
        "mount_conf": mount_conf_arr,
        "global_stand_hmd_y": global_stand_hmd_y,
        "rc_segments": seg_meta,
    }


# ---------------------------------------------------------------------------
# Sub-Span Preparation & Physical Strap-Shift Splitting
# ---------------------------------------------------------------------------

def _build_prep_slice(
    sess: dict[str, Any],
    s0: int,
    s1: int,
    R_slice: np.ndarray | None = None,
    a_slice: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build a prepared span dict compatible with `forensic_reconstruct.reconstruct_span`."""
    t_abs = sess["t_abs"][s0:s1]
    t = t_abs - t_abs[0]
    n = len(t)
    dt = sess["dt"][s0:s1].copy()
    ph = sess["ph"][s0:s1]
    rh = sess["rh"][s0:s1]
    R_use = sess["R_meas_0"][s0:s1] if R_slice is None else R_slice
    a_use = sess["a_w_0"][s0:s1] if a_slice is None else a_slice

    slot_present = sess["slot_present"]
    fresh = sess["fresh_raw"][s0:s1].copy()
    for k in range(9):
        if not slot_present[k]:
            fresh[:, k] = True  # Absent 6T/7T slots bridged so core body valid_tracker mask works
    bad_global = sess["bad_global"][s0:s1]
    valid_tracker = fresh & (~bad_global[:, None])

    bo = sess["bo"]
    p_nk = ph + bo["headShift"] * rh[:, :, 2] - bo["neckLength"] * rh[:, :, 1]
    stack_42 = np.concatenate([a_use.reshape(n, 27), R_use.reshape(n, 81), p_nk], axis=-1)
    filt_42 = zp_svf4(stack_42, t, fc_hz=4.2, gap_reset_s=0.15)
    a_f = filt_42[:, :27].reshape(n, 9, 3)
    r_f = filt_42[:, 27:108].reshape(n, 9, 3, 3)
    pnk_f = filt_42[:, 108:111]
    k_f = central_d2_nonuniform(r_f, t, gap_reset_s=0.15)
    ah_f = central_d2_nonuniform(pnk_f, t, gap_reset_s=0.15)

    tau40 = 1.0 / (2.0 * math.pi * 4.0)
    z_but = 0.7071067811865476
    rot_stack = np.concatenate([R_use.reshape(n, 81), rh.reshape(n, 9)], axis=-1)
    rot_f = zp_filtfilt_exact(rot_stack, t, tau40, zeta=z_but, gap_reset_s=0.15)
    r_zp4 = project_so3(rot_f[:, :81].reshape(n, 9, 3, 3))
    r_hmd_zp4 = project_so3(rot_f[:, 81:90].reshape(n, 3, 3))

    tau09 = 1.0 / (2.0 * math.pi * 0.90)
    tau025 = 1.0 / (2.0 * math.pi * 0.25)
    com_in = np.concatenate([pnk_f, a_use[:, 2], R_use[:, 2].reshape(n, 9)], axis=-1)
    lp09 = zp_filtfilt_exact(com_in, t, tau09, zeta=z_but, gap_reset_s=0.15)
    lp025 = zp_filtfilt_exact(com_in, t, tau025, zeta=z_but, gap_reset_s=0.15)
    bp_com = lp09 - lp025
    ah_com = central_d2_nonuniform(bp_com[:, 0:3], t, gap_reset_s=0.15)
    a_com_ch = bp_com[:, 3:6]
    k_com_ch = central_d2_nonuniform(bp_com[:, 6:15].reshape(n, 3, 3), t, gap_reset_s=0.15)

    dq_hmd = geodesic_deg(rh, np.concatenate([rh[0:1], rh[:-1]], axis=0))
    w_hmd = dq_hmd / dt
    w_hmd_f = zp_filtfilt_exact(w_hmd[:, None], t, 1.0 / (2.0 * math.pi * 3.0), zeta=z_but)[:, 0]

    return {
        "path": sess["path"],
        "rec_id": sess["rec_id"],
        "resets_meta": sess["raw"]["resets"],
        "reset_steps": [],
        "bone_offsets": bo,
        "mode_6t": sess["mode_6t"],
        "rc": sess["rc"][s0:s1],
        "rc_vals": [int(sess["rc"][s0])],
        "n": n,
        "t": t,
        "t_abs": t_abs,
        "dt": dt,
        "fs_hz": sess["fs_hz"],
        "fs_scale": sess["fs_scale"],
        "ph": ph,
        "r_adj": R_use,
        "r_hmd": rh,
        "r_zp4": r_zp4,
        "r_hmd_zp4": r_hmd_zp4,
        "a_w": a_use,
        "a_f": a_f,
        "r_f": r_f,
        "k_f": k_f,
        "ah_f": ah_f,
        "ah_com": ah_com,
        "a_com_ch": a_com_ch,
        "k_com_ch": k_com_ch,
        "w_hmd": w_hmd_f,
        "age_ms": sess["raw"]["imu_age_ms"][s0:s1].astype(np.float64),
        "fresh": fresh,
        "bad_global": bad_global,
        "valid_tracker": valid_tracker,
    }


def _detect_strap_shift_splits(
    prep: dict[str, Any],
    rec: dict[str, Any],
    slot_present: np.ndarray,
    mode_6t: bool,
    min_du_cm: float = 4.4,
    min_eig: float = 10.0,
    min_seg_s: float = 30.0,
    min_up_s: float = 18.0,
    min_drop_pct: float = 6.5,
) -> list[dict[str, Any]]:
    """Detect persistent physical strap shifts using guarded Ridge lever-arm splits & excited MSE drop."""
    t = prep["t"]
    n = prep["n"]
    dur = float(t[-1])
    if dur < 2.0 * min_seg_s:
        return []

    post = rec["posture"]
    all_valid = np.all(prep["valid_tracker"], axis=-1)
    upright_active = post["is_upright_obs"] & all_valid
    up_idx = np.where(upright_active)[0]
    if len(up_idx) < 400:
        return []

    # Rotate kinematics by smoothed yaw correction so yaw drift does not fake u_hat shifts
    th_unw = np.unwrap(rec["theta_smooth_deg"] * DEG2RAD, axis=0)
    th_full = wrap_rad(np.column_stack([np.interp(t, rec["t_g"], th_unw[:, k]) for k in range(9)]))
    R_al = rot_y_mat(th_full[up_idx])
    a_up = np.einsum("nkij,nkj->nki", R_al, prep["a_f"][up_idx])
    k_up = np.einsum("nkij,nkjl->nkil", R_al, prep["k_f"][up_idx])
    ah_up = prep["ah_f"][up_idx]
    t_up = t[up_idx]
    dt_up = prep["dt"][up_idx]
    pref_up_dt = np.concatenate(([0.0], np.cumsum(dt_up)))
    if float(pref_up_dt[-1]) < 2.0 * min_up_s:
        return []

    # Exclude 2-joint virtual chord HIP->CHEST (E8) in 9T so spine flexion changes do not masquerade as strap shifts
    core_edges = [2, 3, 4, 5, 8] if mode_6t else [0, 1, 2, 3, 4, 5]
    if not mode_6t:
        if slot_present[7]:
            core_edges.append(6)
        if slot_present[8]:
            core_edges.append(7)

    lam = 5.0
    I6 = lam * np.eye(6, dtype=np.float64)
    I3 = lam * np.eye(3, dtype=np.float64)
    u_full = rec["u_full"]
    m_up = len(up_idx)

    # Precompute O(1) prefix normal equations AND excited-frame MSE components centered on u_full[e]
    pref_G: dict[int, np.ndarray] = {}
    pref_rhs: dict[int, np.ndarray] = {}
    pref_kG: dict[int, np.ndarray] = {}
    pref_krhs: dict[int, np.ndarray] = {}
    pref_ky2: dict[int, np.ndarray] = {}

    for e in core_edges:
        _, p, c, _ = EDGES[e]
        A = np.concatenate([k_up[:, p], -k_up[:, c]], axis=-1)
        y = a_up[:, c] - a_up[:, p]
        res = y - np.einsum("mij,j->mi", A, u_full[e])
        r_sq = np.sum(res * res, axis=-1)
        d_sc = 0.25 + 0.25 * np.sqrt(np.sum(y * y, axis=-1))
        cw = dt_up / (1.0 + (r_sq / (d_sc * d_sc)) ** 2)
        k_ex = np.sqrt(np.sum(k_up[:, p] ** 2, axis=(-2, -1)) + np.sum(k_up[:, c] ** 2, axis=(-2, -1))) > 2.5
        wk = cw * k_ex

        AA = np.einsum("mri,mrj->mij", A, A)
        Ay = np.einsum("mri,mr->mi", A, y)
        yy = np.sum(y * y, axis=-1)

        pref_G[e] = np.concatenate([np.zeros((1, 6, 6)), np.cumsum(cw[:, None, None] * AA, axis=0)], axis=0)
        pref_rhs[e] = np.concatenate([np.zeros((1, 6)), np.cumsum(cw[:, None] * Ay, axis=0)], axis=0)
        pref_kG[e] = np.concatenate([np.zeros((1, 6, 6)), np.cumsum(wk[:, None, None] * AA, axis=0)], axis=0)
        pref_krhs[e] = np.concatenate([np.zeros((1, 6)), np.cumsum(wk[:, None] * Ay, axis=0)], axis=0)
        pref_ky2[e] = np.concatenate([np.zeros(1), np.cumsum(wk * yy)], axis=0)

    # Also evaluate 3-DOF CHEST -> HMD lever arm shifts cleanly
    A3 = k_up[:, 2]
    y3 = ah_up - a_up[:, 2]
    u_ch = DEFAULT_CHEST_HEAD_U.copy()
    for _ in range(4):
        r3 = y3 - np.einsum("mij,j->mi", A3, u_ch)
        d3 = 0.25 + 0.25 * np.sqrt(np.sum(y3 * y3, axis=-1))
        cw3 = dt_up / (1.0 + (np.sum(r3 * r3, axis=-1) / (d3 * d3)) ** 2)
        G3_all = np.einsum("m,mri,mrj->ij", cw3, A3, A3) + 20.0 * np.eye(3)
        rhs3_all = np.einsum("m,mri,mr->i", cw3, A3, y3) + 20.0 * DEFAULT_CHEST_HEAD_U
        u_ch = np.linalg.solve(G3_all, rhs3_all)

    r3_f = y3 - np.einsum("mij,j->mi", A3, u_ch)
    d3_f = 0.25 + 0.25 * np.sqrt(np.sum(y3 * y3, axis=-1))
    cw3_f = dt_up / (1.0 + (np.sum(r3_f * r3_f, axis=-1) / (d3_f * d3_f)) ** 2)
    wk3 = cw3_f * (np.sqrt(np.sum(A3 ** 2, axis=(-2, -1))) > 2.0)
    AA3 = np.einsum("mri,mrj->mij", A3, A3)
    Ay3 = np.einsum("mri,mr->mi", A3, y3)
    yy3 = np.sum(y3 * y3, axis=-1)
    p3_G = np.concatenate([np.zeros((1, 3, 3)), np.cumsum(cw3_f[:, None, None] * AA3, axis=0)], axis=0)
    p3_r = np.concatenate([np.zeros((1, 3)), np.cumsum(cw3_f[:, None] * Ay3, axis=0)], axis=0)
    p3_kG = np.concatenate([np.zeros((1, 3, 3)), np.cumsum(wk3[:, None, None] * AA3, axis=0)], axis=0)
    p3_kr = np.concatenate([np.zeros((1, 3)), np.cumsum(wk3[:, None] * Ay3, axis=0)], axis=0)
    p3_ky2 = np.concatenate([np.zeros(1), np.cumsum(wk3 * yy3)], axis=0)

    # Scan candidate split times every 4 s inside [min_seg_s .. dur - min_seg_s] with bilateral upright excitation
    cand_times = np.arange(min_seg_s, dur - min_seg_s + 1e-6, 4.0)
    raw_cands: list[dict[str, Any]] = []
    for tc in cand_times:
        split_m = int(np.searchsorted(t_up, tc, side="left"))
        if split_m < 150 or (m_up - split_m) < 150:
            continue
        up_L = float(pref_up_dt[split_m])
        up_R = float(pref_up_dt[-1] - up_L)
        if up_L < min_up_s or up_R < min_up_s:
            continue

        for e in core_edges:
            G_L = pref_G[e][split_m]
            G_R = pref_G[e][-1] - G_L
            eig_L = float(np.linalg.eigvalsh(G_L)[0])
            eig_R = float(np.linalg.eigvalsh(G_R)[0])
            if min(eig_L, eig_R) < min_eig:
                continue
            uf = u_full[e]
            rhs_L = pref_rhs[e][split_m]
            rhs_R = pref_rhs[e][-1] - rhs_L
            u_L = np.linalg.solve(G_L + I6, rhs_L + lam * uf)
            u_R = np.linalg.solve(G_R + I6, rhs_R + lam * uf)
            if e in (6, 7):
                # Child-only u_hat diff for arms: u[:3] on CHEST reflects shoulder shrugs (102938 rc=5)
                du_cm = float(np.linalg.norm(u_R[3:] - u_L[3:]) * 100.0)
                e_min_du_cm = max(min_du_cm, 5.0)
            else:
                du_cm = float(max(np.linalg.norm(u_R[:3] - u_L[:3]), np.linalg.norm(u_R[3:] - u_L[3:])) * 100.0)
                e_min_du_cm = min_du_cm
            if du_cm < e_min_du_cm:
                continue
            mse0 = float(pref_ky2[e][-1] - 2.0 * (uf @ pref_krhs[e][-1]) + uf @ (pref_kG[e][-1] @ uf))
            if mse0 <= 1e-9:
                continue
            kG_L = pref_kG[e][split_m]
            kG_R = pref_kG[e][-1] - kG_L
            kr_L = pref_krhs[e][split_m]
            kr_R = pref_krhs[e][-1] - kr_L
            mse1 = float(
                pref_ky2[e][-1]
                - 2.0 * (u_L @ kr_L) + u_L @ (kG_L @ u_L)
                - 2.0 * (u_R @ kr_R) + u_R @ (kG_R @ u_R)
            )
            drop_pct = 100.0 * (1.0 - math.sqrt(max(0.0, mse1) / mse0))
            if drop_pct >= min_drop_pct:
                raw_cands.append({
                    "t_s": float(tc),
                    "du_cm": du_cm,
                    "drop_pct": drop_pct,
                    "rank": du_cm * drop_pct,
                    "edge": e,
                    "kind": "u_hat_shift",
                })

        # Check CH->HMD 3-DOF shift as backup if strongly observed
        G3_L = p3_G[split_m]
        G3_R = p3_G[-1] - G3_L
        if min(float(np.linalg.eigvalsh(G3_L)[0]), float(np.linalg.eigvalsh(G3_R)[0])) >= 8.0:
            u3_L = np.linalg.solve(G3_L + I3, p3_r[split_m] + lam * u_ch)
            u3_R = np.linalg.solve(G3_R + I3, (p3_r[-1] - p3_r[split_m]) + lam * u_ch)
            du3 = float(np.linalg.norm(u3_R - u3_L) * 100.0)
            mse0_3 = float(p3_ky2[-1] - 2.0 * (u_ch @ p3_kr[-1]) + u_ch @ (p3_kG[-1] @ u_ch))
            if du3 >= 6.0 and mse0_3 > 1e-9:
                kG3_L = p3_kG[split_m]
                kG3_R = p3_kG[-1] - kG3_L
                kr3_L = p3_kr[split_m]
                kr3_R = p3_kr[-1] - kr3_L
                mse1_3 = float(
                    p3_ky2[-1]
                    - 2.0 * (u3_L @ kr3_L) + u3_L @ (kG3_L @ u3_L)
                    - 2.0 * (u3_R @ kr3_R) + u3_R @ (kG3_R @ u3_R)
                )
                dr3 = 100.0 * (1.0 - math.sqrt(max(0.0, mse1_3) / mse0_3))
                if dr3 >= min_drop_pct:
                    raw_cands.append({
                        "t_s": float(tc),
                        "du_cm": du3,
                        "drop_pct": dr3,
                        "rank": du3 * dr3,
                        "edge": 9,
                        "kind": "u_hat_shift",
                    })

    # Require persistent local support (>= 2 passing grid cuts within +-8.5 s on the same edge)
    best_splits: list[dict[str, Any]] = [
        rc for rc in raw_cands
        if sum(1 for o in raw_cands if o["edge"] == rc["edge"] and abs(o["t_s"] - rc["t_s"]) <= 8.5) >= 2
    ]

    # Isolated large yaw_slip events on core body/leg straps only (never arms), with bilateral active windows
    core_slip_slots = {0, 2, 3, 4, 5, 6} if mode_6t else set(range(7))
    t_g = rec["t_g"]
    win_active = rec["win_active"]
    slip_list = rec.get("slip_events", [])
    for slp in slip_list:
        k_idx = int(slp["tracker_idx"])
        if k_idx not in core_slip_slots or not slot_present[k_idx]:
            continue
        tc = float(slp["t_s"])
        val = abs(float(slp["delta_fb_deg"]))
        z_val = float(slp["z_fb"])
        if not (min_seg_s <= tc <= dur - min_seg_s and val >= 12.0 and z_val >= 3.0):
            continue
        sm = int(np.searchsorted(t_up, tc, side="left"))
        up_L = float(pref_up_dt[sm])
        up_R = float(pref_up_dt[-1] - up_L)
        if up_L < min_up_s or up_R < min_up_s:
            continue
        n_act_L = int(np.sum(win_active & (t_g >= tc - 30.0) & (t_g < tc)))
        n_act_R = int(np.sum(win_active & (t_g > tc) & (t_g <= tc + 30.0)))
        if n_act_L < 8 or n_act_R < 8:
            continue
        co_nodes = {
            int(o["tracker_idx"])
            for o in slip_list
            if int(o["tracker_idx"]) in core_slip_slots
            and abs(float(o["t_s"]) - tc) <= 8.0
            and abs(float(o["delta_fb_deg"])) >= 6.5
        }
        if len(co_nodes) > 2:
            continue
        best_splits.append({
            "t_s": tc,
            "du_cm": val,
            "drop_pct": 10.0,
            "rank": val * 10.0,
            "edge": k_idx,
            "kind": "yaw_slip",
        })

    if not best_splits:
        return []

    # Merge nearby split candidates (within 60 s) keeping highest-evidence split and snapping onto local physical push peak
    best_splits.sort(key=lambda x: -x["rank"])
    chosen: list[dict[str, Any]] = []
    r_node_max = np.max(rec["r_node_corr"], axis=-1)
    for sp in best_splits:
        if any(abs(sp["t_s"] - c["t_s"]) < 60.0 for c in chosen):
            continue
        tc = sp["t_s"]
        win_m = (t >= tc - 10.0) & (t <= tc + 45.0)
        if np.any(win_m):
            r_sm = zp_filtfilt_exact(r_node_max[win_m][:, None], t[win_m], 0.5, 1.0)[:, 0]
            pk_idx = int(np.argmax(r_sm))
            t_pk = float(t[win_m][pk_idx])
            sm_pk = int(np.searchsorted(t_up, t_pk, side="left"))
            up_L_pk = float(pref_up_dt[sm_pk])
            up_R_pk = float(pref_up_dt[-1] - up_L_pk)
            if min_seg_s <= t_pk <= dur - min_seg_s and up_L_pk >= min_up_s and up_R_pk >= min_up_s:
                tc = t_pk
        idx_split = int(np.searchsorted(t, tc, side="left"))
        chosen.append({
            "t_s": float(t[idx_split]),
            "frame_local": idx_split,
            "kind": sp["kind"],
            "score": round(float(sp["du_cm"]), 2),
        })

    chosen.sort(key=lambda x: x["frame_local"])
    return chosen


# ---------------------------------------------------------------------------
# 4-Step DCS + 0.75 s D2_B2 Sphere Disagreement + [5, 14] Hz Wobble + Banded MAP
# ---------------------------------------------------------------------------

def _build_sphere_edge_matrix() -> np.ndarray:
    B = np.zeros((len(SPHERE_EDGES), 9), dtype=np.float64)
    for ei, (p, c, _) in enumerate(SPHERE_EDGES):
        if p >= 0:
            B[ei, p] = 1.0
        B[ei, c] = 1.0
    B[8, 1] = 1.0
    B[10, 2] = 1.0
    B[11, 3] = 1.0
    B[12, 4] = 1.0
    return B


def _solve_star_node_acc_fault(edge_res: np.ndarray, reg_lam: float = 0.35, n_irls: int = 12) -> np.ndarray:
    """Symmetric non-negative IRLS L1 star-graph node attribution across all 9 IMUs."""
    n_t = edge_res.shape[0]
    B = np.zeros((10, 9), dtype=np.float64)
    for e_i, (_, p, c, _) in enumerate(EDGES):
        B[e_i, p] = 1.0
        B[e_i, c] = 1.0
    B[9, 2] = 1.0

    s = np.zeros((n_t, 9), dtype=np.float64)
    eps = 0.08
    eye9 = 0.15 * np.eye(9, dtype=np.float64)[None, :, :]
    for _ in range(n_irls):
        pred = s @ B.T
        w = 1.0 / np.maximum(np.abs(edge_res - pred), eps)
        BtWB = np.einsum("ek,ne,el->nkl", B, w, B) + eye9
        rhs = np.einsum("ek,ne,ne->nk", B, w, edge_res) - reg_lam
        s = np.maximum(0.0, np.linalg.solve(BtWB, rhs[..., None])[..., 0])
    return s


def _solve_node_sphere_disagreement(d_edge: np.ndarray, reg_lam: float = 0.012, n_irls: int = 8) -> np.ndarray:
    """Non-negative L1 star-graph attribution of 13 edge sphere contradictions (m) -> 9 nodes (m)."""
    n_t = d_edge.shape[0]
    B = _build_sphere_edge_matrix()
    edge_w = np.ones(len(SPHERE_EDGES), dtype=np.float64)
    edge_w[6] = 0.35
    edge_w[7] = 0.35
    edge_w[8] = 0.70
    edge_w[10] = 0.85
    edge_w[11] = 0.85
    edge_w[12] = 0.85
    Bw = B * edge_w[:, None]
    rw = d_edge * edge_w[None, :]

    s = np.zeros((n_t, 9), dtype=np.float64)
    eps = 0.015
    eye9 = 0.05 * np.eye(9, dtype=np.float64)[None, :, :]
    for _ in range(n_irls):
        pred = s @ Bw.T
        w = 1.0 / np.maximum(np.abs(rw - pred), eps)
        BtWB = np.einsum("ek,ne,el->nkl", Bw, w, Bw) + eye9
        rhs = np.einsum("ek,ne,ne->nk", Bw, w, rw) - reg_lam
        s = np.maximum(0.0, np.linalg.solve(BtWB, rhs[..., None])[..., 0])
    return s


def _run_b2_vqf_observer(v_anchor: np.ndarray, t_rel: np.ndarray, tau_acc: float = 4.2, gap_reset_s: float = 0.15) -> np.ndarray:
    """2nd-order Butterworth VQF tilt-error observer: g_err = -H_bw2(s) * a_anchor_xz."""
    n = len(t_rel)
    w0 = math.sqrt(2.0) / tau_acc
    w02 = w0 * w0
    c_damp = math.sqrt(2.0) * w0
    v_xz = v_anchor[..., [0, 2]]
    y = v_xz[0].copy()
    z = np.zeros_like(y)
    g_err = np.zeros_like(v_anchor, dtype=np.float64)
    dt_arr = np.diff(t_rel)
    rst_l = ((dt_arr > gap_reset_s) | (dt_arr <= 0.0)).tolist()
    dt_l = np.clip(dt_arr, 1e-6, gap_reset_s).tolist()
    for i in range(n - 1):
        if rst_l[i]:
            y = v_xz[i + 1].copy()
            z.fill(0.0)
            continue
        dt_i = dt_l[i]
        vm = 0.5 * (v_xz[i] + v_xz[i + 1])
        ky1 = z
        kz1 = w02 * (v_xz[i] - y) - c_damp * z
        y_m = y + 0.5 * dt_i * ky1
        z_m = z + 0.5 * dt_i * kz1
        ky2 = z_m
        kz2 = w02 * (vm - y_m) - c_damp * z_m
        y = y + dt_i * ky2
        z = z + dt_i * kz2
        g_err[i + 1, ..., 0] = -z[..., 0]
        g_err[i + 1, ..., 2] = -z[..., 1]
    return g_err


def _integrate_leaky_vel_stream(
    a_corr: np.ndarray,
    v_anchor: np.ndarray,
    t_rel: np.ndarray,
    tau_leak: float = 0.5,
    gap_reset_s: float = 0.15,
    p0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous leaky-velocity sphere integration: dv/dt = a_corr - (v - v_anchor)/tau_leak."""
    n = len(t_rel)
    p = np.zeros_like(a_corr, dtype=np.float64)
    v = np.zeros_like(a_corr, dtype=np.float64)
    v[0] = v_anchor[0]
    if p0 is not None:
        p[0] = p0[0]
    dt_arr = np.diff(t_rel)
    rst_l = ((dt_arr > gap_reset_s) | (dt_arr <= 0.0)).tolist()
    dt_c = np.clip(dt_arr, 1e-6, gap_reset_s)
    alpha_l = np.exp(-dt_c / tau_leak).tolist()
    gain_l = ((1.0 - np.exp(-dt_c / tau_leak)) * tau_leak).tolist()
    dt_l = dt_c.tolist()
    vt_mids = 0.5 * (v_anchor[:-1] + v_anchor[1:])
    a_mids = 0.5 * (a_corr[:-1] + a_corr[1:])
    for i in range(n - 1):
        if rst_l[i]:
            v[i + 1] = v_anchor[i + 1]
            p[i + 1] = p0[i + 1] if p0 is not None else p[i]
            continue
        v[i + 1] = vt_mids[i] + alpha_l[i] * (v[i] - vt_mids[i]) + a_mids[i] * gain_l[i]
        p[i + 1] = p[i] + 0.5 * (v[i] + v[i + 1]) * dt_l[i]
    return p, v


def _ema_smooth_bwd_fwd(x: np.ndarray, t_rel: np.ndarray, tau: float) -> np.ndarray:
    """Zero-phase forward-backward variable-dt EMA."""
    n = len(t_rel)
    out = x.copy()
    dt_f = np.clip(np.diff(t_rel, prepend=t_rel[0] - 0.006), 1e-4, 0.15)
    af = (1.0 - np.exp(-dt_f / tau)).tolist()
    cur = out[0].copy()
    for i in range(1, n):
        cur = cur + af[i] * (out[i] - cur)
        out[i] = cur
    dt_b = np.clip(np.diff(t_rel, append=t_rel[-1] + 0.006), 1e-4, 0.15)
    ab = (1.0 - np.exp(-dt_b / tau)).tolist()
    cur = out[-1].copy()
    for i in range(n - 2, -1, -1):
        cur = cur + ab[i] * (out[i] - cur)
        out[i] = cur
    return out


def _tracker_local_offsets_arr(bo: dict[str, float], u_arr: np.ndarray) -> np.ndarray:
    """Compute per-frame local IMU offsets (N, 9, 3) relative to each bone's proximal head joint."""
    n = u_arr.shape[0]
    l_ch = bo["chestLength"]
    l_hi = bo["hipLength"]
    wh = 0.5 * bo["hipsWidth"]
    offs = np.zeros((n, 9, 3), dtype=np.float64)
    # 0 HIP relative to j_hip_h
    offs[:, 0, 0] = 0.5 * ((-wh - u_arr[:, 2, 0]) + (wh - u_arr[:, 3, 0]))
    offs[:, 0, 1] = 0.5 * ((-l_hi - u_arr[:, 2, 1]) + (-l_hi - u_arr[:, 3, 1]))
    offs[:, 0, 2] = 0.5 * (-u_arr[:, 2, 2] - u_arr[:, 3, 2])
    # 1 WAIST relative to j_wai_h
    offs[:, 1] = -u_arr[:, 1, :3]
    # 2 CHEST relative to j_ch_h
    offs[:, 2, 0] = -u_arr[:, 1, 3]
    offs[:, 2, 1] = -l_ch - u_arr[:, 1, 4]
    offs[:, 2, 2] = -u_arr[:, 1, 5]
    # 3..8 L/R TH, SH, UA relative to j_lhip, j_rhip, j_lk, j_rk, j_lsh, j_rsh
    offs[:, 3] = -u_arr[:, 2, 3:]
    offs[:, 4] = -u_arr[:, 3, 3:]
    offs[:, 5] = -u_arr[:, 4, 3:]
    offs[:, 6] = -u_arr[:, 5, 3:]
    offs[:, 7] = -u_arr[:, 6, 3:]
    offs[:, 8] = -u_arr[:, 7, 3:]
    return offs


def _extended_knee_yaw_roll(R_th: np.ndarray, R_sh: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    """Exact SlimeVR extendedKneeYawRoll: blends shin yaw+roll onto thigh while preserving knee pitch."""
    if alpha <= 1e-6:
        return R_th.copy()
    R_rel = np.einsum("fji,fjk->fik", R_th, R_sh)
    # Remove local X-axis knee hinge pitch: decompose R_rel and zero out X rotation component
    # Using exact quaternion algebra in SO(3): q_rel -> q_c = (w, -x, 0, 0) / norm -> q_ext = q_th * q_rel * q_c
    tr = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
    # Robust trace-safe mat->quat (w, x, y, z)
    n = len(R_rel)
    q = np.zeros((n, 4), dtype=np.float64)
    m00, m11, m22 = R_rel[:, 0, 0], R_rel[:, 1, 1], R_rel[:, 2, 2]
    c0 = tr > 0.0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = (~c0) & (~c1) & (~c2)
    if np.any(c0):
        s = np.sqrt(np.maximum(1e-12, tr[c0] + 1.0)) * 2.0
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (R_rel[c0, 2, 1] - R_rel[c0, 1, 2]) / s
        q[c0, 2] = (R_rel[c0, 0, 2] - R_rel[c0, 2, 0]) / s
        q[c0, 3] = (R_rel[c0, 1, 0] - R_rel[c0, 0, 1]) / s
    if np.any(c1):
        s = np.sqrt(np.maximum(1e-12, 1.0 + m00[c1] - m11[c1] - m22[c1])) * 2.0
        q[c1, 0] = (R_rel[c1, 2, 1] - R_rel[c1, 1, 2]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (R_rel[c1, 0, 1] + R_rel[c1, 1, 0]) / s
        q[c1, 3] = (R_rel[c1, 0, 2] + R_rel[c1, 2, 0]) / s
    if np.any(c2):
        s = np.sqrt(np.maximum(1e-12, 1.0 + m11[c2] - m00[c2] - m22[c2])) * 2.0
        q[c2, 0] = (R_rel[c2, 0, 2] - R_rel[c2, 2, 0]) / s
        q[c2, 1] = (R_rel[c2, 0, 1] + R_rel[c2, 1, 0]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (R_rel[c2, 1, 2] + R_rel[c2, 2, 1]) / s
    if np.any(c3):
        s = np.sqrt(np.maximum(1e-12, 1.0 + m22[c3] - m00[c3] - m11[c3])) * 2.0
        q[c3, 0] = (R_rel[c3, 1, 0] - R_rel[c3, 0, 1]) / s
        q[c3, 1] = (R_rel[c3, 0, 2] + R_rel[c3, 2, 0]) / s
        q[c3, 2] = (R_rel[c3, 1, 2] + R_rel[c3, 2, 1]) / s
        q[c3, 3] = 0.25 * s

    # q_c = (w, -x, 0, 0) / norm; q_out = q * q_c (unnormalized, then normalized -> exact ktmath!)
    qc_w = q[:, 0]
    qc_x = -q[:, 1]
    # (qw + qx i + qy j + qz k) * (cw + cx i)
    ow = qc_w * q[:, 0] - qc_x * q[:, 1]
    ox = qc_w * q[:, 1] + qc_x * q[:, 0]
    oy = qc_w * q[:, 2] + qc_x * q[:, 3]
    oz = qc_w * q[:, 3] - qc_x * q[:, 2]
    q_xyzw = np.stack([ox, oy, oz, ow], axis=-1)
    R_ext = R_th @ q_to_mat(q_xyzw)
    return slerp_so3_batch(R_th, R_ext, alpha)


def build_full_skeleton_fk(
    ph: np.ndarray,
    rh: np.ndarray,
    R_imu: np.ndarray,
    bo: dict[str, float],
    u_arr: np.ndarray,
    r_spine: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    extended_knee_alpha: float = 0.85,
) -> dict[str, Any]:
    """Exact 18-bone zero-stretch rigid FK skeleton + 9 physical IMU positions."""
    n = len(ph)
    l_head = bo["headShift"]
    l_neck = bo["neckLength"]
    l_uch = bo["upperChestLength"]
    l_ch = bo["chestLength"]
    l_wa = bo["waistLength"]
    l_hi = bo["hipLength"]
    wh = 0.5 * bo["hipsWidth"]
    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    l_ua = bo["upperArmLength"]
    l_la = bo["lowerArmLength"]
    l_ul = bo["upperLegLength"]
    l_ll = bo["lowerLegLength"]
    f_sh = bo.get("footShift", -0.05)
    l_foot = bo["footLength"]

    if r_spine is None:
        r_nk = rh
        r_uc = R_imu[:, 2]
        r_ch = R_imu[:, 2]
        r_wa = R_imu[:, 1]
    else:
        r_nk, r_uc, r_ch, r_wa = r_spine

    j_head = ph
    j_c7 = j_head + np.einsum("fij,j->fi", rh, [0.0, 0.0, l_head])
    j_uch_h = j_c7 + np.einsum("fij,j->fi", r_nk, [0.0, -l_neck, 0.0])
    j_ch_h = j_uch_h + np.einsum("fij,j->fi", r_uc, [0.0, -l_uch, 0.0])
    j_wai_h = j_ch_h + np.einsum("fij,j->fi", r_ch, [0.0, -l_ch, 0.0])
    j_hip_h = j_wai_h + np.einsum("fij,j->fi", r_wa, [0.0, -l_wa, 0.0])
    j_hip_t = j_hip_h + np.einsum("fij,j->fi", R_imu[:, 0], [0.0, -l_hi, 0.0])

    j_lhip = j_hip_t + np.einsum("fij,j->fi", R_imu[:, 0], [-wh, 0.0, 0.0])
    j_rhip = j_hip_t + np.einsum("fij,j->fi", R_imu[:, 0], [+wh, 0.0, 0.0])
    j_lk = j_lhip + np.einsum("fij,j->fi", R_imu[:, 3], [0.0, -l_ul, 0.0])
    j_rk = j_rhip + np.einsum("fij,j->fi", R_imu[:, 4], [0.0, -l_ul, 0.0])
    j_la = j_lk + np.einsum("fij,j->fi", R_imu[:, 5], [0.0, -l_ll, -f_sh])
    j_ra = j_rk + np.einsum("fij,j->fi", R_imu[:, 6], [0.0, -l_ll, -f_sh])
    j_lf = j_la + np.einsum("fij,j->fi", R_imu[:, 5], [0.0, 0.0, -l_foot])
    j_rf = j_ra + np.einsum("fij,j->fi", R_imu[:, 6], [0.0, 0.0, -l_foot])

    j_lsh = j_uch_h + np.einsum("fij,j->fi", r_uc, [-ws, -sd, 0.0])
    j_rsh = j_uch_h + np.einsum("fij,j->fi", r_uc, [+ws, -sd, 0.0])
    j_lel = j_lsh + np.einsum("fij,j->fi", R_imu[:, 7], [0.0, -l_ua, 0.0])
    j_rel = j_rsh + np.einsum("fij,j->fi", R_imu[:, 8], [0.0, -l_ua, 0.0])
    j_lwr = j_lel + np.einsum("fij,j->fi", R_imu[:, 7], [0.0, -l_la, 0.0])
    j_rwr = j_rel + np.einsum("fij,j->fi", R_imu[:, 8], [0.0, -l_la, 0.0])

    r_lknee = _extended_knee_yaw_roll(R_imu[:, 3], R_imu[:, 5], alpha=extended_knee_alpha)
    r_rknee = _extended_knee_yaw_roll(R_imu[:, 4], R_imu[:, 6], alpha=extended_knee_alpha)

    ll_eff = math.hypot(l_ll, f_sh)
    bone_specs = [
        (j_head, j_c7, rh, l_head),
        (j_c7, j_uch_h, r_nk, l_neck),
        (j_uch_h, j_ch_h, r_uc, l_uch),
        (j_ch_h, j_wai_h, r_ch, l_ch),
        (j_wai_h, j_hip_h, r_wa, l_wa),
        (j_hip_h, j_hip_t, R_imu[:, 0], l_hi),
        (j_lhip, j_lk, R_imu[:, 3], l_ul),
        (j_rhip, j_rk, R_imu[:, 4], l_ul),
        (j_lk, j_la, R_imu[:, 5], ll_eff),
        (j_rk, j_ra, R_imu[:, 6], ll_eff),
        (j_la, j_lf, R_imu[:, 5], l_foot),
        (j_ra, j_rf, R_imu[:, 6], l_foot),
        (j_lsh, j_lel, R_imu[:, 7], l_ua),
        (j_rsh, j_rel, R_imu[:, 8], l_ua),
        (j_lel, j_lwr, R_imu[:, 7], l_la),
        (j_rel, j_rwr, R_imu[:, 8], l_la),
        (j_lk, j_lk, r_lknee, 0.0),
        (j_rk, j_rk, r_rknee, 0.0),
    ]

    head_pos = np.stack([b[0] for b in bone_specs], axis=1)
    tail_pos = np.stack([b[1] for b in bone_specs], axis=1)
    bone_rot = np.stack([b[2] for b in bone_specs], axis=1)
    expected_lens = np.array([b[3] for b in bone_specs], dtype=np.float64)

    max_err_mm = 0.0
    for b_i, (p0, p1, _, exp_l) in enumerate(bone_specs):
        lens = np.linalg.norm(p1 - p0, axis=-1)
        err_mm = float(np.max(np.abs(lens - exp_l)) * 1000.0)
        if err_mm > max_err_mm:
            max_err_mm = err_mm
    # Also verify cross-segment hip-width and shoulder-offset rigidity
    for p0, p1, exp_l in (
        (j_hip_t, j_lhip, wh),
        (j_hip_t, j_rhip, wh),
        (j_uch_h, j_lsh, math.hypot(ws, sd)),
        (j_uch_h, j_rsh, math.hypot(ws, sd)),
    ):
        err_mm = float(np.max(np.abs(np.linalg.norm(p1 - p0, axis=-1) - exp_l)) * 1000.0)
        if err_mm > max_err_mm:
            max_err_mm = err_mm

    local_offs = _tracker_local_offsets_arr(bo, u_arr)
    bone_heads_imu = [j_hip_h, j_wai_h, j_ch_h, j_lhip, j_rhip, j_lk, j_rk, j_lsh, j_rsh]
    p_imu = np.zeros((n, 9, 3), dtype=np.float64)
    for k in range(9):
        p_imu[:, k] = bone_heads_imu[k] + np.einsum("fij,fj->fi", R_imu[:, k], local_offs[:, k])

    return {
        "head_pos": head_pos,
        "tail_pos": tail_pos,
        "bone_rot": bone_rot,
        "expected_lens": expected_lens,
        "p_imu": p_imu,
        "p_c7": j_uch_h,  # Bottom of neck / C7-T1 shoulder anchor
        "max_stretch_mm": max_err_mm,
    }


def _compute_dcs_accel_and_wobble(
    aw: np.ndarray,
    R_meas: np.ndarray,
    p_c7: np.ndarray,
    t_filt: np.ndarray,
    u_arr: np.ndarray,
    bo: dict[str, float],
    fresh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 10-edge zpSVF4 4.2 Hz accel residuals, 9-node r_acc, and [5, 14] Hz wobble band r_acc_bp."""
    n = len(t_filt)
    a_f = zp_svf4(aw.reshape(n, 27), t_filt, fc_hz=4.2).reshape(n, 9, 3)
    r_f = zp_svf4(R_meas.reshape(n, 81), t_filt, fc_hz=4.2).reshape(n, 9, 3, 3)
    k_f = central_d2_nonuniform(r_f, t_filt)
    pnk_f = zp_svf4(p_c7, t_filt, fc_hz=4.2)
    a_c7 = central_d2_nonuniform(pnk_f, t_filt)

    edge_res = np.zeros((n, 10), dtype=np.float64)
    for ei, (_, p, c, _) in enumerate(EDGES):
        aj_p = a_f[:, p] + np.einsum("fij,fj->fi", k_f[:, p], u_arr[:, ei, :3])
        aj_c = a_f[:, c] + np.einsum("fij,fj->fi", k_f[:, c], u_arr[:, ei, 3:])
        scale_t = 1.75 if ei in (6, 7) else (1.20 if ei in (4, 5) else 1.0)
        ok = fresh[:, p] & fresh[:, c]
        edge_res[:, ei] = np.where(ok, np.linalg.norm(aj_c - aj_p, axis=-1) / scale_t, 0.0)

    u_ch_top = np.stack([
        -u_arr[:, 1, 3],
        bo["upperChestLength"] + bo["chestLength"] - u_arr[:, 1, 4],
        -u_arr[:, 1, 5],
    ], axis=-1)
    aj_ch_top = a_f[:, 2] + np.einsum("fij,fj->fi", k_f[:, 2], u_ch_top)
    edge_res[:, 9] = np.where(fresh[:, 2], np.linalg.norm(aj_ch_top - a_c7, axis=-1), 0.0)
    r_acc = _solve_star_node_acc_fault(edge_res, reg_lam=0.35, n_irls=12)

    # [5, 14] Hz zero-phase wobble bandpass star-graph attribution
    a_14 = zp_svf4(aw.reshape(n, 27), t_filt, fc_hz=14.0).reshape(n, 9, 3)
    r_14 = zp_svf4(R_meas.reshape(n, 81), t_filt, fc_hz=14.0).reshape(n, 9, 3, 3)
    k_14 = central_d2_nonuniform(r_14, t_filt)
    a_5 = zp_svf4(aw.reshape(n, 27), t_filt, fc_hz=5.0).reshape(n, 9, 3)
    r_5 = zp_svf4(R_meas.reshape(n, 81), t_filt, fc_hz=5.0).reshape(n, 9, 3, 3)
    k_5 = central_d2_nonuniform(r_5, t_filt)

    edge_bp = np.zeros((n, 10), dtype=np.float64)
    for ei, (_, p, c, _) in enumerate(EDGES):
        aj_p_bp = (a_14[:, p] - a_5[:, p]) + np.einsum("fij,fj->fi", k_14[:, p] - k_5[:, p], u_arr[:, ei, :3])
        aj_c_bp = (a_14[:, c] - a_5[:, c]) + np.einsum("fij,fj->fi", k_14[:, c] - k_5[:, c], u_arr[:, ei, 3:])
        scale_t = 1.75 if ei in (6, 7) else (1.20 if ei in (4, 5) else 1.0)
        ok = fresh[:, p] & fresh[:, c]
        edge_bp[:, ei] = np.where(ok, np.linalg.norm(aj_c_bp - aj_p_bp, axis=-1) / scale_t, 0.0)
    r_acc_bp = _solve_star_node_acc_fault(edge_bp, reg_lam=0.35, n_irls=12)

    return edge_res, r_acc, r_acc_bp


def _compute_geometry_and_cone_strain(rh: np.ndarray, R_meas: np.ndarray, bo: dict[str, float]) -> dict[str, np.ndarray]:
    """Compute anatomical spine curvature metrics & twist-free 66/51/87/130/165 cone strain."""
    n = len(rh)
    u_hd = rh[:, :, 1]
    u_ch = R_meas[:, 2, :, 1]
    u_wa = R_meas[:, 1, :, 1]
    u_hp = R_meas[:, 0, :, 1]

    def _ang(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))

    L0, L1, L2, L3, L4 = bo["neckLength"], bo["upperChestLength"], bo["chestLength"], bo["waistLength"], bo["hipLength"]
    th_cerv = _ang(u_hd, u_ch)
    th_thor = _ang(u_ch, u_wa)
    th_lumb = _ang(u_wa, u_hp)
    e_bend = (
        np.radians(th_cerv) ** 2 / max(L0 + L1, 1e-4)
        + np.radians(th_thor) ** 2 / max(L2 + 0.5 * L3, 1e-4)
        + np.radians(th_lumb) ** 2 / max(0.5 * L3 + 0.5 * L4, 1e-4)
    )
    a_ch = (L0 + L1) / max(L0 + L1 + L2 + 0.5 * L3, 1e-4)
    res_ch = _ang(u_ch, _normalize_vec((1.0 - a_ch) * u_hd + a_ch * u_wa))
    a_wa = (L2 + 0.5 * L3) / max(L2 + L3 + 0.5 * L4, 1e-4)
    res_wa = _ang(u_wa, _normalize_vec((1.0 - a_wa) * u_ch + a_wa * u_hp))

    v_cone = {}
    for (p, c), lim in CONE_LIMITS.items():
        cos_rel = np.sum(R_meas[:, p, :, 1] * R_meas[:, c, :, 1], axis=-1)
        sw_deg = np.degrees(np.arccos(np.clip(cos_rel, -1.0, 1.0)))
        v_cone[(p, c)] = np.maximum(0.0, sw_deg - lim["cone_max"])

    cone_node = np.zeros((n, 9), dtype=np.float64)
    cone_node[:, 0] = np.maximum(
        np.minimum(v_cone[(0, 1)], v_cone[(0, 2)]),
        np.minimum(v_cone[(0, 3)], v_cone[(0, 4)]),
    )
    cone_node[:, 1] = np.minimum(v_cone[(0, 1)], v_cone[(1, 2)])
    # Twist-free Y-swing chest-vs-HMD ceiling (115 deg passes deep forward crouches cleanly)
    v_ch_hmd = np.maximum(0.0, th_cerv - 115.0)
    cone_node[:, 2] = np.minimum(np.minimum(v_cone[(1, 2)], v_cone[(0, 2)]), v_ch_hmd)
    cone_node[:, 3] = np.maximum(np.minimum(v_cone[(0, 3)], v_cone[(3, 5)]), 0.5 * v_cone[(0, 3)])
    cone_node[:, 4] = np.maximum(np.minimum(v_cone[(0, 4)], v_cone[(4, 6)]), 0.5 * v_cone[(0, 4)])
    cone_node[:, 5] = 0.75 * v_cone[(3, 5)]
    cone_node[:, 6] = 0.75 * v_cone[(4, 6)]

    return {
        "th_cerv": th_cerv,
        "th_thor": th_thor,
        "th_lumb": th_lumb,
        "E_bend": e_bend,
        "res_CH": res_ch,
        "res_WA": res_wa,
        "cone_node": cone_node,
    }


def _compute_d2_sphere_edge_disagreement(
    t: np.ndarray,
    p_free_fwd: np.ndarray,
    p_fk_raw: np.ndarray,
    p_c7: np.ndarray,
    fresh: np.ndarray,
    seg_id: np.ndarray,
    w_s: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-causal 0.75 s divided second-difference sphere contradiction (cancels v_0 identically)."""
    n = len(t)
    fk_10 = np.concatenate([p_fk_raw, p_c7[:, None, :]], axis=1)
    sph_10 = np.concatenate([p_free_fwd, p_c7[:, None, :]], axis=1)
    f_10 = np.concatenate([fresh, np.ones((n, 1), dtype=bool)], axis=1)
    dt_step = np.diff(t, prepend=t[0] - 0.006)
    gap_cs = np.cumsum((dt_step > 0.15) | (dt_step <= 0.0))
    h2 = (0.5 * w_s) ** 2

    ip = np.clip(np.searchsorted(t, t - 0.5 * w_s, side="left"), 0, n - 1)
    inext = np.clip(np.searchsorted(t, t + 0.5 * w_s, side="left"), 0, n - 1)
    dt1 = t[inext] - t
    dt2 = t - t[ip]
    v_ok = (dt1 >= 0.20) & (dt2 >= 0.20) & (dt1 <= 0.65) & (dt2 <= 0.65)
    v_ok &= (seg_id[ip] == seg_id) & (seg_id == seg_id[inext]) & (gap_cs[ip] == gap_cs[inext])
    dt1_s = np.maximum(dt1, 1e-4)[:, None, None]
    dt2_s = np.maximum(dt2, 1e-4)[:, None, None]
    sc = (2.0 * h2 / np.maximum(dt1 + dt2, 1e-4))[:, None, None]
    d2_s = sc * ((sph_10[inext] - sph_10) / dt1_s - (sph_10 - sph_10[ip]) / dt2_s)
    d2_f = sc * ((fk_10[inext] - fk_10) / dt1_s - (fk_10 - fk_10[ip]) / dt2_s)

    d_edge = np.zeros((n, len(SPHERE_EDGES)), dtype=np.float64)
    ic_arr = np.arange(n)
    for ei, (p, c, _) in enumerate(SPHERE_EDGES):
        pi = 9 if p < 0 else p
        diff = np.linalg.norm((d2_s[:, c] - d2_s[:, pi]) - (d2_f[:, c] - d2_f[:, pi]), axis=-1)
        f_pair = f_10[ip, c] & f_10[ic_arr, c] & f_10[inext, c] & f_10[ip, pi] & f_10[ic_arr, pi] & f_10[inext, pi]
        d_edge[:, ei] = np.where(v_ok & f_pair, diff, 0.0)
    d_edge[:, 6] = np.maximum(0.0, d_edge[:, 6] - 0.05)
    d_edge[:, 7] = np.maximum(0.0, d_edge[:, 7] - 0.05)
    d_node = _solve_node_sphere_disagreement(d_edge, reg_lam=0.012, n_irls=8)
    return d_edge, d_node


def _compute_chain_weights(w: np.ndarray) -> np.ndarray:
    wc = w.copy()
    wc[:, 2] = w[:, 2]
    wc[:, 1] = w[:, 1] * wc[:, 2]
    wc[:, 0] = w[:, 0] * wc[:, 1]
    wc[:, 3] = w[:, 3] * wc[:, 0]
    wc[:, 4] = w[:, 4] * wc[:, 0]
    wc[:, 5] = w[:, 5] * wc[:, 3]
    wc[:, 6] = w[:, 6] * wc[:, 4]
    wc[:, 7] = w[:, 7] * wc[:, 2]
    wc[:, 8] = w[:, 8] * wc[:, 2]
    return wc


def _upstream_hold_weights(d_e: np.ndarray, a_e: np.ndarray, t_rel: np.ndarray, params: dict[str, float]) -> np.ndarray:
    zd = np.maximum(0.0, d_e - params["d_0"]) / params["d_s"]
    za = np.maximum(0.0, a_e - params["a_0"]) / params["a_s"]
    s_inst = zd ** 2 + za ** 2
    n = len(t_rel)
    dt_f = np.clip(np.diff(t_rel, prepend=t_rel[0] - 0.006), 1e-4, 0.15)
    dec_f = np.exp(-dt_f / 2.5)
    m_f = np.zeros(n, dtype=np.float64)
    cur = 0.0
    for i in range(n):
        cur = max(float(s_inst[i]), cur * float(dec_f[i]))
        m_f[i] = cur
    dt_b = np.clip(np.diff(t_rel, append=t_rel[-1] + 0.006), 1e-4, 0.15)
    dec_b = np.exp(-dt_b / 2.5)
    m_b = np.zeros(n, dtype=np.float64)
    cur = 0.0
    for i in range(n - 1, -1, -1):
        cur = max(float(s_inst[i]), cur * float(dec_b[i]))
        m_b[i] = cur
    s_eff = np.maximum(s_inst, 0.90 * np.minimum(m_f, m_b))
    return np.clip(1.0 / (1.0 + s_eff / params["phi"]) ** 2, 0.01, 1.0)


def _compute_v_clean_parent_dag_offline(
    ph: np.ndarray,
    rh: np.ndarray,
    R_meas: np.ndarray,
    aw: np.ndarray,
    p_fk_raw: np.ndarray,
    p_c7: np.ndarray,
    edge_res: np.ndarray,
    fresh: np.ndarray,
    seg_id: np.ndarray,
    t: np.ndarray,
    t_rel: np.ndarray,
    bo: dict[str, float],
    params: dict[str, float],
) -> np.ndarray:
    """Offline clean-parent DAG velocity v_anchor (N, 9, 3) with exact zero self-feedback."""
    n = len(ph)
    tau8 = 1.0 / (2.0 * math.pi * 8.0)
    z_but = 0.7071067811865476
    p_h8 = zp_filtfilt_exact(ph, t_rel, tau8, z_but)
    v_hmd = np.gradient(p_h8, t_rel, axis=0)
    v_hmd9 = np.broadcast_to(v_hmd[:, None, :], (n, 9, 3)).copy()
    g_h = _run_b2_vqf_observer(v_hmd9, t_rel, tau_acc=4.2)
    a_h = np.where(fresh[:, :, None], aw - g_h, 0.0)
    p_free_h, _ = _integrate_leaky_vel_stream(a_h, v_hmd9, t_rel, tau_leak=1e6, p0=p_fk_raw)
    d_edge_h, _ = _compute_d2_sphere_edge_disagreement(t, p_free_h, p_fk_raw, p_c7, fresh, seg_id, w_s=0.75)

    w_ch_up = _upstream_hold_weights(d_edge_h[:, 9], edge_res[:, 9], t_rel, params)
    w_wa_up = _upstream_hold_weights(np.minimum(d_edge_h[:, 1], d_edge_h[:, 10]), edge_res[:, 1], t_rel, params)
    w_hp_up = _upstream_hold_weights(np.minimum(d_edge_h[:, 0], d_edge_h[:, 8]), np.minimum(edge_res[:, 0], edge_res[:, 8]), t_rel, params)
    w_lth_up = _upstream_hold_weights(d_edge_h[:, 2], edge_res[:, 2], t_rel, params)
    w_rth_up = _upstream_hold_weights(d_edge_h[:, 3], edge_res[:, 3], t_rel, params)

    p_t12_m = p_c7 - (bo["upperChestLength"] + bo["chestLength"]) * R_meas[:, 2, :, 1]
    p_l5_m = p_t12_m - bo["waistLength"] * R_meas[:, 1, :, 1]
    p_hp_t_m = p_l5_m - bo["hipLength"] * R_meas[:, 0, :, 1]
    hw = 0.5 * bo["hipsWidth"]
    p_lhip_m = p_hp_t_m - hw * R_meas[:, 0, :, 0]
    p_rhip_m = p_hp_t_m + hw * R_meas[:, 0, :, 0]
    p_lk_m = p_lhip_m - bo["upperLegLength"] * R_meas[:, 3, :, 1]
    p_rk_m = p_rhip_m - bo["upperLegLength"] * R_meas[:, 4, :, 1]
    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    p_lsh_m = p_c7 + np.einsum("fij,j->fi", R_meas[:, 2], [-ws, -sd, 0.0])
    p_rsh_m = p_c7 + np.einsum("fij,j->fi", R_meas[:, 2], [+ws, -sd, 0.0])

    p_raw_joints = np.stack([p_l5_m, p_t12_m, p_c7, p_lhip_m, p_rhip_m, p_lk_m, p_rk_m, p_lsh_m, p_rsh_m], axis=1)
    p_sm = zp_filtfilt_exact(p_raw_joints.reshape(n, 27), t_rel, tau8, zeta=z_but).reshape(n, 9, 3)
    v_raw_j = np.gradient(p_sm, t_rel, axis=0)

    v_c7 = v_raw_j[:, 2]
    v_t12 = w_ch_up[:, None] * v_raw_j[:, 1] + (1.0 - w_ch_up)[:, None] * v_c7
    v_l5 = w_wa_up[:, None] * v_raw_j[:, 0] + (1.0 - w_wa_up)[:, None] * v_t12
    wc_hp = w_hp_up * w_wa_up * w_ch_up
    v_lhip = wc_hp[:, None] * v_raw_j[:, 3] + (1.0 - wc_hp)[:, None] * v_l5
    v_rhip = wc_hp[:, None] * v_raw_j[:, 4] + (1.0 - wc_hp)[:, None] * v_l5
    wc_lth = w_lth_up * wc_hp
    wc_rth = w_rth_up * wc_hp
    v_lk = wc_lth[:, None] * v_raw_j[:, 5] + (1.0 - wc_lth)[:, None] * v_lhip
    v_rk = wc_rth[:, None] * v_raw_j[:, 6] + (1.0 - wc_rth)[:, None] * v_rhip
    v_lsh = w_ch_up[:, None] * v_raw_j[:, 7] + (1.0 - w_ch_up)[:, None] * v_c7
    v_rsh = w_ch_up[:, None] * v_raw_j[:, 8] + (1.0 - w_ch_up)[:, None] * v_c7
    return np.stack([v_l5, v_t12, v_c7, v_lhip, v_rhip, v_lk, v_rk, v_lsh, v_rsh], axis=1)


def _compute_unified_score_and_weights(
    d_node: np.ndarray,
    r_acc: np.ndarray,
    r_acc_bp: np.ndarray,
    geom: dict[str, np.ndarray],
    params: dict[str, float],
    t_rel: np.ndarray,
    p_sph_disp_norm: np.ndarray | None = None,
    omega_deg_s: np.ndarray | None = None,
    ang_meas_vs_body_deg: np.ndarray | None = None,
    use_hold_memory: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unified S_eff(t) and continuous DCS trust weights w_i(t) in [0.01, 1.0]."""
    n = len(t_rel)
    z_d = np.maximum(0.0, d_node - params["d_0"]) / params["d_s"]
    z_a = np.maximum(0.0, r_acc - params["a_0"]) / params["a_s"]
    z_cone = np.maximum(0.0, geom["cone_node"] - params["cone_0"]) / params["cone_s"]

    # Isolated [5, 14] Hz wobble band (only engages when node is >= 2.6x body median)
    body_bp_med = np.median(r_acc_bp[:, :7], axis=-1, keepdims=True)
    body_bp_sm = _ema_smooth_bwd_fwd(body_bp_med, t_rel, tau=0.08)
    iso_ok = r_acc_bp >= (params["bp_ratio"] * np.maximum(body_bp_sm, 0.25))
    bp_excess = np.where(iso_ok, np.maximum(0.0, r_acc_bp - 1.6 * body_bp_sm - params["bp_0"]), 0.0)
    z_bp = bp_excess / params["bp_s"]

    thor_ex = np.maximum(0.0, geom["th_thor"] - params["thor_0"]) / params["thor_s"]
    thor_hard = np.maximum(0.0, geom["th_thor"] - 50.0) / params["thor_s"]
    dyn_torso = np.minimum(np.maximum(z_d[:, 2] + z_a[:, 2], z_d[:, 1] + z_a[:, 1]), 1.0)
    thor_eff = thor_hard + dyn_torso * np.maximum(0.0, thor_ex - thor_hard)
    z_sp = np.zeros((n, 9), dtype=np.float64)
    rc_w = np.clip(geom["res_CH"] / np.maximum(geom["res_CH"] + geom["res_WA"], 1e-3), 0.0, 1.0)
    z_sp[:, 2] = thor_eff * rc_w * 0.65
    z_sp[:, 1] = thor_eff * (1.0 - rc_w) * 0.65

    S_inst = z_d ** 2 + z_a ** 2 + z_bp ** 2 + z_cone ** 2 + z_sp ** 2
    Phi = params["phi"]

    if not use_hold_memory:
        S_eff = S_inst
    else:
        trans_clean = np.zeros((n, 9), dtype=np.float64)
        rot_clean = np.zeros((n, 9), dtype=np.float64)
        if p_sph_disp_norm is not None:
            trans_clean = np.clip((p_sph_disp_norm - 0.08) / 0.14, 0.0, 1.0) * np.exp(-((d_node / params["d_0"]) ** 2))
        if omega_deg_s is not None:
            rot_clean = (
                np.clip((omega_deg_s - 18.0) / 30.0, 0.0, 1.0)
                * np.exp(-((d_node / (0.75 * params["d_0"])) ** 2))
                * np.exp(-((r_acc / (0.85 * params["a_0"])) ** 2))
            )
        mot_agree = _ema_smooth_bwd_fwd(np.maximum(trans_clean, rot_clean), t_rel, tau=0.22)
        if ang_meas_vs_body_deg is not None:
            S_inst_no_d2 = z_a ** 2 + z_bp ** 2 + z_cone ** 2 + z_sp ** 2
            pose_raw = (
                np.exp(-((ang_meas_vs_body_deg / 11.0) ** 2))
                * np.exp(-((S_inst_no_d2 / 0.35) ** 2))
                * np.exp(-((d_node / (1.2 * params["d_0"])) ** 2))
            )
            pose_agree = _ema_smooth_bwd_fwd(pose_raw, t_rel, tau=0.35)
        else:
            pose_agree = np.zeros((n, 9), dtype=np.float64)
        clear_rate = np.clip(np.maximum(mot_agree, pose_agree), 0.0, 1.0)
        s_cap = float(params.get("s_mem_cap", 12.0))
        tau_o = float(params.get("tau_mem_o", 3.5))
        S_mem_in = np.minimum(S_inst, s_cap)
        dt_f = np.clip(np.diff(t_rel, prepend=t_rel[0] - 0.006), 1e-4, 0.15)
        inv_tau = (1.0 / tau_o) + (clear_rate ** 2) / 0.08
        dec_f = np.exp(-dt_f[:, None] * inv_tau)
        m_fwd = np.zeros((n, 9), dtype=np.float64)
        cur = np.zeros(9, dtype=np.float64)
        for i in range(n):
            cur = np.maximum(S_mem_in[i], cur * dec_f[i])
            m_fwd[i] = cur
        dt_b = np.clip(np.diff(t_rel, append=t_rel[-1] + 0.006), 1e-4, 0.15)
        dec_b = np.exp(-dt_b[:, None] * inv_tau)
        m_bwd = np.zeros((n, 9), dtype=np.float64)
        cur.fill(0.0)
        for i in range(n - 1, -1, -1):
            cur = np.maximum(S_mem_in[i], cur * dec_b[i])
            m_bwd[i] = cur
        S_eff = np.maximum(S_inst, 0.90 * np.minimum(m_fwd, m_bwd))

    w_raw = 1.0 / (1.0 + S_eff / Phi) ** 2
    return S_eff, np.clip(w_raw, 0.01, 1.0)


def _landed_sphere_fwd(
    v_sph: np.ndarray,
    p_fk_raw: np.ndarray,
    w: np.ndarray,
    t: np.ndarray,
    seg_id: np.ndarray,
    tau_pos: float,
) -> np.ndarray:
    n = len(t)
    p_landed = np.zeros_like(p_fk_raw)
    p_landed[0] = p_fk_raw[0]
    dt_arr = np.diff(t)
    rst_l = ((dt_arr > 0.15) | (dt_arr <= 0.0) | (seg_id[1:] != seg_id[:-1])).tolist()
    dt_c = np.clip(dt_arr, 1e-6, 0.15)
    v_mids = 0.5 * (v_sph[:-1] + v_sph[1:]) * dt_c[:, None, None]
    alphas = 1.0 - np.exp(-dt_c[:, None] * ((w[1:] ** 3) / tau_pos))
    for i in range(n - 1):
        if rst_l[i]:
            p_landed[i + 1] = p_fk_raw[i + 1]
        else:
            p_pred = p_landed[i] + v_mids[i]
            p_landed[i + 1] = p_pred + alphas[i, :, None] * (p_fk_raw[i + 1] - p_pred)
    return p_landed


def _compute_neutral_couplings_per_span(R_clean: np.ndarray, s0: int, s1: int) -> dict[tuple[int, int], np.ndarray]:
    """Learn neutral calm upright inter-bone couplings rel_0[i, j] = R_i^T @ R_j inside [s0, s1)."""
    st = max(1, (s1 - s0) // 4000)
    rs = R_clean[s0:s1:st]
    up = (
        (rs[:, 0, 1, 1] > 0.94)
        & (rs[:, 2, 1, 1] > 0.94)
        & (rs[:, 3, 1, 1] > 0.90)
        & (rs[:, 4, 1, 1] > 0.90)
    )
    if int(up.sum()) < 20:
        up = (rs[:, 0, 1, 1] > 0.85) & (rs[:, 2, 1, 1] > 0.85)
    if int(up.sum()) < 10:
        up = np.ones(len(rs), dtype=bool)
    rel_0: dict[tuple[int, int], np.ndarray] = {}
    for i in range(9):
        for j in range(9):
            if i != j:
                rel_0[(i, j)] = project_so3(np.einsum("nji,njk->nik", rs[up, i], rs[up, j]).mean(axis=0))
    return rel_0


def _solve_r_body_batch_per_span(
    R_meas: np.ndarray,
    rh: np.ndarray,
    ph: np.ndarray,
    p_landed: np.ndarray,
    w: np.ndarray,
    bo: dict[str, float],
    local_offs: np.ndarray,
    rel_0: dict[tuple[int, int], np.ndarray],
) -> np.ndarray:
    """Vectorized body-consistent SO(3) fallback R_body (N, 9, 3, 3) on a span."""
    R_body = R_meas.copy()
    w_hp, w_wa, w_ch = w[:, 0], w[:, 1], w[:, 2]
    u_hd = rh[:, :, 1]
    u_hp = R_meas[:, 0, :, 1]
    u_wa = R_meas[:, 1, :, 1]

    # CHEST (2)
    denom_ch_low = w_wa + w_hp
    alpha_ch_low = np.where(denom_ch_low > 0.05, w_wa / np.maximum(denom_ch_low, 1e-4), 0.5)
    R_ch_from_wa = R_meas[:, 1] @ rel_0[(1, 2)]
    R_ch_from_hp = R_meas[:, 0] @ rel_0[(0, 2)]
    R_ch_yaw_ref = slerp_so3_batch(R_ch_from_hp, R_ch_from_wa, alpha_ch_low)
    u_low_ch = _normalize_vec((1.0 - alpha_ch_low)[:, None] * u_hp + alpha_ch_low[:, None] * u_wa)

    L0, L1, L2, L3 = bo["neckLength"], bo["upperChestLength"], bo["chestLength"], bo["waistLength"]
    alpha_ch = (L0 + L1) / max(L0 + L1 + L2 + 0.5 * L3, 1e-4)
    w_low_clean = np.clip(np.maximum(w_wa, w_hp), 0.0, 1.0)
    w_hd_eff = np.clip(1.0 - alpha_ch * (1.0 + 0.45 * w_low_clean), 0.22, 1.0 - alpha_ch)
    stand_torso = _smoothstep_np((u_low_ch[:, 1] - 0.35) / 0.30)
    w_hd_eff = w_hd_eff * stand_torso
    u_ch_b = _normalize_vec(w_hd_eff[:, None] * u_hd + (1.0 - w_hd_eff)[:, None] * u_low_ch)
    R_body[:, 2] = _vec_from_to_rot(R_ch_yaw_ref[:, :, 1], u_ch_b) @ R_ch_yaw_ref

    # WAIST (1)
    R_wa_from_ch = R_meas[:, 2] @ rel_0[(2, 1)]
    R_wa_from_hp = R_meas[:, 0] @ rel_0[(0, 1)]
    denom_wa = w_ch + w_hp
    alpha_wa = np.where(denom_wa > 0.05, w_hp / np.maximum(denom_wa, 1e-4), 0.5)
    R_body[:, 1] = slerp_so3_batch(R_wa_from_ch, R_wa_from_hp, alpha_wa)

    # HIP (0)
    R_hp_from_wa = R_meas[:, 1] @ rel_0[(1, 0)]
    R_hp_from_ch = R_meas[:, 2] @ rel_0[(2, 0)]
    denom_hp = w_wa + w_ch
    alpha_hp = np.where(denom_hp > 0.05, w_ch / np.maximum(denom_hp, 1e-4), 0.5)
    R_body[:, 0] = slerp_so3_batch(R_hp_from_wa, R_hp_from_ch, alpha_hp)

    R_est_0 = slerp_so3_batch(R_body[:, 0], R_meas[:, 0], w_hp)
    R_est_1 = slerp_so3_batch(R_body[:, 1], R_meas[:, 1], w_wa)
    R_est_2 = slerp_so3_batch(R_body[:, 2], R_meas[:, 2], w_ch)

    p_c7 = ph + np.einsum("fij,j->fi", rh, [0.0, 0.0, bo["headShift"]]) - rh[:, :, 1] * bo["neckLength"]
    p_wai_h = p_c7 - (bo["upperChestLength"] + bo["chestLength"]) * R_est_2[:, :, 1]
    p_hip_h = p_wai_h - bo["waistLength"] * R_est_1[:, :, 1]
    p_hip_t = p_hip_h - bo["hipLength"] * R_est_0[:, :, 1]
    hw = 0.5 * bo["hipsWidth"]
    p_lhip = p_hip_t - hw * R_est_0[:, :, 0]
    p_rhip = p_hip_t + hw * R_est_0[:, :, 0]

    L1_leg, L2_leg = bo["upperLegLength"], bo["lowerLegLength"]
    f_sh = bo.get("footShift", -0.05)

    for th_i, sh_i, p_hip_j in ((3, 5, p_lhip), (4, 6, p_rhip)):
        w_th, w_sh = w[:, th_i], w[:, sh_i]
        R_th_m, R_sh_m = R_meas[:, th_i], R_meas[:, sh_i]
        R_sh_ref = np.where((w_sh >= 0.35)[:, None, None], R_sh_m, R_est_0)
        vec_sh_to_ank = np.array([0.0, -L2_leg, -f_sh], dtype=np.float64)[None, :] - local_offs[:, sh_i]
        p_ank_sph = p_landed[:, sh_i] + np.einsum("fij,fj->fi", R_sh_ref, vec_sh_to_ank)

        d_vec = p_ank_sph - p_hip_j
        d_norm = np.linalg.norm(d_vec, axis=-1)
        d_clamped = np.clip(d_norm, abs(L1_leg - L2_leg) + 0.02, L1_leg + L2_leg - 1e-4)
        d_hat = d_vec / np.maximum(d_norm[:, None], 1e-12)
        cos_a = np.clip((L1_leg * L1_leg + d_clamped * d_clamped - L2_leg * L2_leg) / (2.0 * L1_leg * d_clamped), -1.0, 1.0)
        sin_a = np.sqrt(np.maximum(0.0, 1.0 - cos_a * cos_a))

        p_knee_from_sh = p_ank_sph + L2_leg * R_sh_m[:, :, 1] + f_sh * R_sh_m[:, :, 2]
        hint_sh = p_knee_from_sh - p_hip_j
        hint_sh_perp = hint_sh - np.sum(hint_sh * d_hat, axis=-1, keepdims=True) * d_hat
        hint_norm = np.linalg.norm(hint_sh_perp, axis=-1)
        fwd_hip = -R_est_0[:, :, 2]
        fwd_hip_perp = _normalize_vec(fwd_hip - np.sum(fwd_hip * d_hat, axis=-1, keepdims=True) * d_hat)

        use_sh_hint = (w_sh > 0.35) & (hint_norm > 0.03)
        f_perp = np.where(use_sh_hint[:, None], hint_sh_perp / np.maximum(hint_norm[:, None], 1e-12), fwd_hip_perp)
        bad_knee = np.sum(f_perp * fwd_hip_perp, axis=-1) < -0.2
        f_perp = np.where(bad_knee[:, None], fwd_hip_perp, f_perp)

        p_knee_ik = p_hip_j + L1_leg * (cos_a[:, None] * d_hat + sin_a[:, None] * f_perp)
        u_th_ik = _normalize_vec(p_hip_j - p_knee_ik)
        R_th_yaw_ref = slerp_so3_batch(R_est_0, R_sh_m, w_sh / np.maximum(w_sh + 0.3, 1e-4))
        R_body[:, th_i] = _vec_from_to_rot(R_th_yaw_ref[:, :, 1], u_th_ik) @ R_th_yaw_ref

        R_est_th = slerp_so3_batch(R_body[:, th_i], R_th_m, w_th)
        p_knee_clean = p_hip_j - L1_leg * R_est_th[:, :, 1]
        vec_ank_to_knee = p_knee_clean - p_ank_sph
        v_norm = np.linalg.norm(vec_ank_to_knee, axis=-1)
        u_sh_ik = np.where((v_norm < 0.10)[:, None], R_est_th[:, :, 1], vec_ank_to_knee / np.maximum(v_norm[:, None], 1e-12))
        R_body[:, sh_i] = _vec_from_to_rot(R_est_th[:, :, 1], u_sh_ik) @ R_est_th

    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    p_lsh = p_c7 + np.einsum("fij,j->fi", R_est_2, [-ws, -sd, 0.0])
    p_rsh = p_c7 + np.einsum("fij,j->fi", R_est_2, [+ws, -sd, 0.0])
    for ua_i, p_sh_j in ((7, p_lsh), (8, p_rsh)):
        vec_down = p_landed[:, ua_i] - p_sh_j
        vd_n = np.linalg.norm(vec_down, axis=-1)
        u_ua_ik = np.where((vd_n > 0.04)[:, None], -vec_down / np.maximum(vd_n[:, None], 1e-12), R_est_2[:, :, 1])
        R_body[:, ua_i] = _vec_from_to_rot(R_est_2[:, :, 1], u_ua_ik) @ R_est_2

    return R_body


# ---------------------------------------------------------------------------
# Non-Causal Offline Continuous Mounting Estimator (Drift-Invariant Cue A + Cue B)
# ---------------------------------------------------------------------------

_MOUNT_NEIGHBORS: dict[int, tuple[int, ...]] = {
    0: (1, 3, 4),
    1: (0, 2),
    2: (1,),
    3: (0, 5),
    4: (0, 6),
    5: (3,),
    6: (4,),
}

_MOUNT_TORSO_NEIGHBORS: dict[int, tuple[int, ...]] = {
    0: (1,),
    1: (0, 2),
    2: (1,),
}

_MOUNT_LEG_ZONES: tuple[tuple[int, int], ...] = (
    (3, 5),  # Zone 2: L_TH <-> L_SH
    (4, 6),  # Zone 3: R_TH <-> R_SH
)


def _dilate_mask(hit: np.ndarray, half_fr: int) -> np.ndarray:
    """Temporally dilate a boolean 1D mask by +-half_fr samples."""
    out = hit.copy()
    if half_fr > 0 and np.any(hit):
        for sh in range(-half_fr, half_fr + 1):
            if sh > 0:
                out[sh:] |= hit[:-sh]
            elif sh < 0:
                out[:sh] |= hit[-sh:]
    return out


def _ramp_deadband_rad(m_raw: float, db_deg: float, width_deg: float = 4.0) -> float:
    """Zero inside |m| <= db_deg; smooth linear ramp to full m_raw above db_deg + width_deg."""
    if db_deg <= 0.0:
        return m_raw
    adeg = abs(math.degrees(m_raw))
    if adeg <= db_deg:
        return 0.0
    if adeg >= db_deg + width_deg:
        return m_raw
    s = (adeg - db_deg) / width_deg
    return math.copysign(math.radians(adeg * s), m_raw)


def _svd2x2_mount_axis(sxx: float, sxz: float, szz: float) -> tuple[float, float, float, float]:
    """Analytic 2x2 symmetric principal eigenvector returning (vx, vz, planarity, lambda1)."""
    tr = sxx + szz
    det = sxx * szz - sxz * sxz
    disc = math.sqrt(max(0.0, 0.25 * tr * tr - det))
    l1 = 0.5 * tr + disc
    l2 = max(1e-12, 0.5 * tr - disc)
    if abs(sxz) > 1e-12 or abs(sxx - l1) > 1e-12:
        vx, vz = sxz, l1 - sxx
        nrm = math.hypot(vx, vz)
        if nrm > 1e-12:
            vx, vz = vx / nrm, vz / nrm
        else:
            vx, vz = 1.0, 0.0
    else:
        vx, vz = 1.0, 0.0
    plan = math.sqrt(max(l1, 0.0) / l2) if l1 > 1e-12 else 0.0
    return vx, vz, plan, l1


def _cauchy_pool_mount_rad(
    th_rad: np.ndarray,
    sig_rad: np.ndarray,
    scale_deg: float = 6.0,
) -> tuple[float, float, float]:
    """Circular Cauchy-IRLS estimator on bounded angle observations; returns (mu_rad, mad_deg, cauchy_cost)."""
    m = len(th_rad)
    if m == 0:
        return 0.0, 0.0, 0.0
    w0 = 1.0 / (np.maximum(sig_rad, math.radians(1.5)) ** 2)
    mu = math.atan2(float(np.sum(w0 * np.sin(th_rad))), float(np.sum(w0 * np.cos(th_rad))))
    sc = math.radians(scale_deg)
    for _ in range(12):
        res = np.arctan2(np.sin(th_rad - mu), np.cos(th_rad - mu))
        wc = w0 / (1.0 + (res / sc) ** 2)
        den = float(np.sum(wc))
        if den <= 1e-12:
            break
        mu = float(wrap_rad(mu + float(np.sum(wc * res)) / den))
    res_f = np.arctan2(np.sin(th_rad - mu), np.cos(th_rad - mu))
    res_abs_deg = np.abs(np.degrees(res_f))
    mad_deg = float(np.median(res_abs_deg))
    cost = float(np.sum(w0 * (sc * sc) * np.log1p((res_f / sc) ** 2)))
    return mu, mad_deg, cost


def _fit_piecewise_mount_track(
    t_sub: np.ndarray,
    t_obs: np.ndarray,
    m_obs_rad: np.ndarray,
    sig_obs_rad: np.ndarray,
    obs_win_dt: float,
    db_deg: float,
    min_ev_s: float,
    max_clamp_deg: float,
    detect_twist: bool,
) -> tuple[np.ndarray, float | None, float]:
    """Pool clean mounting observations into a flat constant or pre/post twist step trajectory."""
    n_sub = len(t_sub)
    n_obs = len(t_obs)
    ev_tot = n_obs * obs_win_dt
    if n_obs < 3 or ev_tot < min_ev_s:
        return np.zeros(n_sub, dtype=np.float64), None, 0.0

    max_m_rad = math.radians(max_clamp_deg)
    mu_all, mad_all, cost_all = _cauchy_pool_mount_rad(m_obs_rad, sig_obs_rad)

    best_split: tuple[int, float, float, float, float] | None = None
    if detect_twist and ev_tot >= 6.0 and cost_all > 1e-9:
        min_side_s = 3.0
        min_side_n = max(15, int(round(min_side_s / max(obs_win_dt, 1e-3))))
        best_cost_sum = cost_all

        def _eval_split(p_cand: int) -> None:
            nonlocal best_cost_sum, best_split
            if (t_obs[p_cand - 1] - t_obs[0]) < min_side_s or (t_obs[-1] - t_obs[p_cand]) < min_side_s:
                return
            mu_l, mad_l, cost_l = _cauchy_pool_mount_rad(m_obs_rad[:p_cand], sig_obs_rad[:p_cand])
            mu_r, mad_r, cost_r = _cauchy_pool_mount_rad(m_obs_rad[p_cand:], sig_obs_rad[p_cand:])
            diff_raw_deg = abs(math.degrees(float(wrap_rad(mu_r - mu_l))))
            if diff_raw_deg < 9.0 or max(mad_l, mad_r) > 4.0:
                return
            c_sum = cost_l + cost_r
            drop = (cost_all - c_sum) / max(cost_all, 1e-9)
            if drop >= 0.55 and c_sum < best_cost_sum:
                m_l_db = max(-max_m_rad, min(max_m_rad, _ramp_deadband_rad(mu_l, db_deg, 4.0)))
                m_r_db = max(-max_m_rad, min(max_m_rad, _ramp_deadband_rad(mu_r, db_deg, 4.0)))
                if abs(math.degrees(float(wrap_rad(m_r_db - m_l_db)))) >= 6.0:
                    best_cost_sum = c_sum
                    best_split = (p_cand, m_l_db, m_r_db, diff_raw_deg, drop)

        lo_p = min_side_n
        hi_p = n_obs - min_side_n
        step_p = max(1, (hi_p - lo_p + 1) // 60)
        for p in range(lo_p, hi_p + 1, step_p):
            _eval_split(p)
        if best_split is not None and step_p > 1:
            p0_c = best_split[0]
            for p in range(max(lo_p, p0_c - step_p), min(hi_p, p0_c + step_p) + 1):
                _eval_split(p)

    if best_split is None:
        m_db = max(-max_m_rad, min(max_m_rad, _ramp_deadband_rad(mu_all, db_deg, 4.0)))
        return np.full(n_sub, math.degrees(m_db), dtype=np.float64), None, 0.0

    p_idx, m_l_db, m_r_db, diff_raw_deg, _ = best_split
    t_mid = 0.5 * (float(t_obs[p_idx - 1]) + float(t_obs[p_idx]))
    # Smooth 0.5 s cosine taper across the inter-observation transition to prevent velocity impulses
    half_w = 0.25
    u = np.clip((t_sub - (t_mid - half_w)) / (2.0 * half_w), 0.0, 1.0)
    alpha = 0.5 - 0.5 * np.cos(math.pi * u)
    m_deg = math.degrees(m_l_db) + alpha * (math.degrees(m_r_db) - math.degrees(m_l_db))
    return m_deg, t_mid, diff_raw_deg


def _estimate_span_offline_mounting(
    ts_full: np.ndarray,
    ph_full: np.ndarray,
    rh_full: np.ndarray,
    R_full: np.ndarray,
    aw_full: np.ndarray,
    fresh_full: np.ndarray,
    nat_ok_full: np.ndarray,
    pause_full: np.ndarray,
    bad_full: np.ndarray,
    dead_post_full: np.ndarray,
    obs_yaw_full: np.ndarray,
    sig_yaw_full: np.ndarray,
    slot_present: np.ndarray,
    mode_6t: bool,
    stand_hmd_fallback: float,
    detect_twist: bool,
    y_floor_m: float | None = None,
    expected_body_height_m: float = 1.60,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Non-causal coupled Cue A (bends) + Cue C (walk torso) + Cue B (indoor walk legs) mounting estimator."""
    n_sub = len(ts_full)
    m_out = np.zeros((n_sub, 7), dtype=np.float64)
    obs_out = np.zeros((n_sub, 7), dtype=np.float64)
    if n_sub < 20:
        return m_out, obs_out, []

    t_rel = ts_full - ts_full[0]
    dt_med = float(np.median(np.diff(t_rel))) if n_sub >= 2 else 0.00625
    z_but = 0.7071067811865476

    # Zero-phase HMD position & CHEST 4.2 Hz SVF4 world accel at native rate before 50 Hz decimation
    ph_sm_full = zp_filtfilt_exact(ph_full, t_rel, 1.0 / (2.0 * math.pi * 3.0), zeta=z_but, gap_reset_s=0.15)
    a_ch_f_full = zp_svf4(aw_full[:, 2], t_rel, fc_hz=4.2, gap_reset_s=0.15)
    ac_ch_xz_env = _ema_smooth_bwd_fwd(np.hypot(a_ch_f_full[:, 0], a_ch_f_full[:, 2])[:, None], t_rel, tau=0.35)[:, 0]

    stride = max(1, int(round(0.02 / max(dt_med, 1e-4))))
    idx_50 = np.arange(0, n_sub, stride)
    ns = len(idx_50)
    if ns < 15:
        return m_out, obs_out, []

    ts = t_rel[idx_50]
    dts = np.clip(np.diff(ts, prepend=ts[0] - 0.02), 1e-3, 0.25)
    ph_d = ph_sm_full[idx_50]
    rh_d = rh_full[idx_50]
    ri = R_full[idx_50, :7]
    a_ch_d = a_ch_f_full[idx_50]
    ac_ch_xz = ac_ch_xz_env[idx_50]
    ac_ch_y = np.abs(a_ch_d[:, 1])
    ac_ch_mag = np.linalg.norm(a_ch_d, axis=-1)

    gap_step = np.diff(ts, prepend=ts[0] - 0.02) > 0.12
    gap_cs = np.cumsum(gap_step)
    is_gap_50 = gap_step.copy()
    if np.any(gap_step):
        for gi in np.where(gap_step)[0]:
            m_g = np.abs(ts - ts[gi]) <= 0.40
            is_gap_50 |= m_g

    hy = _hmd_yaw_rad_array(rh_d)
    oy = vertical_yaw_rad(ri)

    hmd_ok = (~bad_full[idx_50]) & (~pause_full[idx_50]) & nat_ok_full[idx_50] & (~is_gap_50)
    tk_ok = np.zeros((ns, 7), dtype=bool)
    for k in range(7):
        if mode_6t and k == 1:
            continue
        if slot_present[k]:
            tk_ok[:, k] = fresh_full[idx_50, k] & (~bad_full[idx_50]) & (~is_gap_50)
    if mode_6t:
        tk_ok[:, 1] = tk_ok[:, 0]

    # Angular velocity in body & world frame + zero-phase poke/impact detection
    dR_all = np.einsum("tkji,tkjl->tkil", ri[:-1], ri[1:])
    om_loc = np.zeros((ns, 7, 3), dtype=np.float64)
    om_loc[1:, :, 0] = 0.5 * (dR_all[:, :, 2, 1] - dR_all[:, :, 1, 2]) / dts[1:, None]
    om_loc[1:, :, 1] = 0.5 * (dR_all[:, :, 0, 2] - dR_all[:, :, 2, 0]) / dts[1:, None]
    om_loc[1:, :, 2] = 0.5 * (dR_all[:, :, 1, 0] - dR_all[:, :, 0, 1]) / dts[1:, None]
    om_loc[is_gap_50] = 0.0
    om_w = np.zeros((ns, 7, 3), dtype=np.float64)
    om_w[1:] = np.einsum("tkij,tkj->tki", ri[:-1], om_loc[1:])
    om_mag_deg = np.degrees(np.linalg.norm(om_loc, axis=-1))

    # Pure world-frame bone swing cross(u, du/dt) with zero axial om_y twist contamination
    u_axis_w = ri[:, :, :, 1]
    du_axis_w = np.zeros_like(u_axis_w)
    du_axis_w[1:] = (u_axis_w[1:] - u_axis_w[:-1]) / dts[1:, None, None]
    om_swing_w = np.cross(u_axis_w, du_axis_w)
    om_swing_w[is_gap_50] = 0.0

    oy_yaw_50 = obs_yaw_full[idx_50, :7]
    sig_yaw_50 = sig_yaw_full[idx_50, :7]

    om_sm = _ema_smooth_bwd_fwd(om_loc.reshape(ns, 21), ts, tau=0.12).reshape(ns, 7, 3)
    om_hf_deg = np.degrees(np.linalg.norm(om_loc - om_sm, axis=-1))

    edge_diff_deg = np.zeros((ns, 7), dtype=np.float64)
    torso_ed_deg = np.zeros((ns, 3), dtype=np.float64)
    for k in range(7):
        nbrs = [nb for nb in _MOUNT_NEIGHBORS[k] if (not mode_6t or nb != 1) and slot_present[nb]]
        if not nbrs and mode_6t and k == 1:
            nbrs = [0, 2]
        if nbrs:
            diffs = [np.degrees(np.linalg.norm(om_w[:, k] - om_w[:, nb], axis=-1)) for nb in nbrs]
            edge_diff_deg[:, k] = np.min(np.stack(diffs, axis=0), axis=0)
        if k < 3:
            t_nbrs = [nb for nb in _MOUNT_TORSO_NEIGHBORS[k] if (not mode_6t or nb != 1) and slot_present[nb]]
            if not t_nbrs and mode_6t:
                t_nbrs = [2] if k == 0 else ([0] if k == 2 else [0, 2])
            if t_nbrs:
                t_diffs = [np.degrees(np.linalg.norm(om_w[:, k] - om_w[:, nb], axis=-1)) for nb in t_nbrs]
                torso_ed_deg[:, k] = np.min(np.stack(t_diffs, axis=0), axis=0)

    poked = np.zeros((ns, 7), dtype=bool)
    poked_a = np.zeros((ns, 3), dtype=bool)
    poked_c = np.zeros((ns, 3), dtype=bool)
    half_poke_fr = max(1, int(round(0.45 / max(float(np.median(dts)), 1e-3))))
    half_poke_c_fr = max(1, int(round(0.35 / max(float(np.median(dts)), 1e-3))))
    for k in range(3):
        hit_a = (~tk_ok[:, k]) | (om_mag_deg[:, k] > 175.0) | (torso_ed_deg[:, k] > 75.0) | (om_hf_deg[:, k] > 50.0)
        hit_c = (~tk_ok[:, k]) | (om_mag_deg[:, k] > 260.0) | (torso_ed_deg[:, k] > 125.0) | (om_hf_deg[:, k] > 115.0)
        poked_a[:, k] = _dilate_mask(hit_a, half_poke_fr)
        poked_c[:, k] = _dilate_mask(hit_c, half_poke_c_fr)
    for k in range(3, 7):
        hit_l = (~tk_ok[:, k]) | (om_mag_deg[:, k] > 520.0) | (edge_diff_deg[:, k] > 550.0) | (om_hf_deg[:, k] > 350.0)
        poked[:, k] = _dilate_mask(hit_l, half_poke_fr)

    # Centered zero-phase HMD velocity & turn rate over +-0.20 s
    h_lag = max(1, int(round(0.20 / max(float(np.median(dts)), 1e-3))))
    i0_v = np.maximum(0, np.arange(ns) - h_lag)
    i1_v = np.minimum(ns - 1, np.arange(ns) + h_lag)
    dt_v = ts[i1_v] - ts[i0_v]
    v_valid = (dt_v >= 0.15) & (gap_cs[i1_v] == gap_cs[i0_v])
    dt_vs = np.maximum(dt_v, 1e-3)
    vx = np.where(v_valid, (ph_d[i1_v, 0] - ph_d[i0_v, 0]) / dt_vs, 0.0)
    vy_h = np.where(v_valid, (ph_d[i1_v, 1] - ph_d[i0_v, 1]) / dt_vs, 0.0)
    vz = np.where(v_valid, (ph_d[i1_v, 2] - ph_d[i0_v, 2]) / dt_vs, 0.0)
    spd = np.hypot(vx, vz)
    wdir = np.arctan2(-vx, -vz)
    w_hy_deg = np.where(v_valid, np.degrees(wrap_rad(hy[i1_v] - hy[i0_v])) / dt_vs, 999.0)
    w_hp_deg = np.where(v_valid, np.degrees(wrap_rad(oy[i1_v, 0] - oy[i0_v, 0])) / dt_vs, 999.0)

    # Own-yaw-removed up vector
    c_oy, s_oy = np.cos(-oy), np.sin(-oy)
    ux_w, uz_w = ri[:, :, 0, 1], ri[:, :, 2, 1]
    v_own_x = c_oy * ux_w + s_oy * uz_w
    v_own_z = -s_oy * ux_w + c_oy * uz_w

    dead_post_50 = dead_post_full[idx_50].copy()
    # Pad only sustained sitting/lying/kneeling blocks (>= 6 s) to suppress chair/bed entry/exit without eating squat bottoms
    if np.any(dead_post_50):
        half_dead_fr = max(1, int(round(1.50 / max(float(np.median(dts)), 1e-3))))
        min_sust_fr = max(1, int(round(6.0 / max(float(np.median(dts)), 1e-3))))
        sust_mask = np.zeros(ns, dtype=bool)
        i_d = 0
        while i_d < ns:
            if not dead_post_50[i_d]:
                i_d += 1
                continue
            j_d = i_d
            while j_d < ns and dead_post_50[j_d]:
                j_d += 1
            if (j_d - i_d) >= min_sust_fr:
                sust_mask[i_d:j_d] = True
            i_d = j_d
        if np.any(sust_mask):
            dead_post_50 |= _dilate_mask(sust_mask, half_dead_fr)
    r_y = ri[:, :, 1, 1]
    has_y_floor = (y_floor_m is not None) and math.isfinite(float(y_floor_m))
    min_stand_y = (float(y_floor_m) + 0.80) if has_y_floor else 0.80
    hmd_pos_nz = np.sum(ph_d * ph_d, axis=1) > 1e-6
    strict_up = (
        hmd_ok
        & (~dead_post_50)
        & np.all(tk_ok, axis=1)
        & (np.min(r_y, axis=1) > 0.86)
        & (np.max(om_mag_deg, axis=1) < 60.0)
        & hmd_pos_nz
        & (ph_d[:, 1] > min_stand_y)
    )
    if int(np.sum(strict_up)) >= 15:
        y_stand_ref = float(np.median(ph_d[strict_up, 1]))
        has_stand = True
    elif math.isfinite(float(stand_hmd_fallback)) and float(stand_hmd_fallback) > min_stand_y:
        y_stand_ref = float(stand_hmd_fallback)
        has_stand = True
    else:
        y_stand_ref = 0.0
        has_stand = False
    if has_stand:
        if has_y_floor and (y_stand_ref - float(y_floor_m)) >= 1.00:
            body_h = min(2.20, max(1.00, y_stand_ref - float(y_floor_m)))
        else:
            body_h = min(2.20, max(1.00, float(expected_body_height_m)))
        h_ratio = 1.0 - (y_stand_ref - ph_d[:, 1]) / body_h
    else:
        h_ratio = np.zeros(ns, dtype=np.float64)

    # Nearest upright distance (forward + backward) within 5.0 s
    dist_up_s = np.full(ns, 1e9, dtype=np.float64)
    if np.any(strict_up):
        last_t = -1e9
        fwd_d = np.full(ns, 1e9, dtype=np.float64)
        for i in range(ns):
            if strict_up[i]:
                last_t = float(ts[i])
            fwd_d[i] = float(ts[i]) - last_t
        next_t = 1e9
        bwd_d = np.full(ns, 1e9, dtype=np.float64)
        for i in range(ns - 1, -1, -1):
            if strict_up[i]:
                next_t = float(ts[i])
            bwd_d[i] = next_t - float(ts[i])
        dist_up_s = np.minimum(fwd_d, bwd_d)
    near_upright = (dist_up_s <= 5.0) if np.any(strict_up) else np.full(ns, has_stand, dtype=bool)

    # Frame-level Cue A torso eligibility (full-torso bends: HIP >= 25, WAIST >= 25, CHEST >= 20, <= 12 deg)
    cos_25 = math.cos(math.radians(25.0))
    cos_wa = math.cos(math.radians(25.0))
    cos_ch = math.cos(math.radians(20.0))
    cos_82 = math.cos(math.radians(82.0))

    wh_abs = np.abs(w_hy_deg)
    whp_abs = np.abs(w_hp_deg)
    sh_up = tk_ok[:, 5] & tk_ok[:, 6] & (r_y[:, 5] > 0.84) & (r_y[:, 6] > 0.84)
    th_not_seat = tk_ok[:, 3] & tk_ok[:, 4] & (r_y[:, 3] > 0.45) & (r_y[:, 4] > 0.45)
    az_ch = np.arctan2(-ux_w[:, 2], -uz_w[:, 2])
    az_hp = np.arctan2(-ux_w[:, 0], -uz_w[:, 0])
    ch_hp_ok = np.abs(np.degrees(wrap_rad(az_ch - az_hp))) <= 12.0
    ch_hmd_ok = np.abs(np.degrees(wrap_rad(az_ch - hy))) <= 12.0

    torso_ok = (
        hmd_ok
        & has_stand
        & near_upright
        & (~dead_post_50)
        & sh_up
        & th_not_seat
        & (wh_abs <= 35.0)
        & (whp_abs <= 40.0)
        & (h_ratio >= 0.52)
        & (h_ratio <= 0.87)
        & tk_ok[:, 0]
        & tk_ok[:, 2]
        & (r_y[:, 0] < cos_25)
        & (r_y[:, 1] < cos_wa)
        & (r_y[:, 2] < cos_ch)
        & ch_hp_ok
        & ch_hmd_ok
    )

    a_valid = np.zeros((ns, 3), dtype=bool)
    a_sin = np.zeros((ns, 3), dtype=np.float64)
    for k, th_c, lim_az in ((0, cos_25, 12.0), (1, cos_wa, 22.0), (2, cos_ch, 12.0)):
        if mode_6t and k == 1:
            continue
        az_k = np.arctan2(-ux_w[:, k], -uz_w[:, k])
        a_valid[:, k] = (
            torso_ok
            & tk_ok[:, k]
            & (~poked_a[:, k])
            & (om_mag_deg[:, k] <= 150.0)
            & (torso_ed_deg[:, k] <= 55.0)
            & (r_y[:, k] > cos_82)
            & (r_y[:, k] < th_c)
            & (np.abs(np.degrees(wrap_rad(az_k - hy))) <= lim_az)
        )
        a_sin[:, k] = np.sqrt(np.maximum(1e-4, 1.0 - r_y[:, k] ** 2))

    # Frame-level Cue C (drift-separated indoor walk torso) & Cue B (normal indoor walk legs >= 0.48 m/s)
    dw_hy = np.abs(np.degrees(wrap_rad(wdir - hy)))
    svf_band = (ac_ch_xz >= 0.12) & (ac_ch_xz <= 1.35) & (ac_ch_y <= 2.8) & (ac_ch_mag <= 3.5)
    base_walk_ok = (
        hmd_ok
        & has_stand
        & (~dead_post_50)
        & (h_ratio >= 0.80)
        & (vy_h >= -0.15)
        & (np.abs(vy_h) <= 0.25)
        & svf_band
        & tk_ok[:, 0]
        & tk_ok[:, 2]
        & (r_y[:, 0] >= 0.80)
        & (r_y[:, 2] >= 0.78)
        & (spd >= 0.48)
        & (wh_abs <= 26.0)
        & (whp_abs <= 34.0)
    )
    walk_c_ok = base_walk_ok & ((dw_hy <= 16.0) | (dw_hy >= 164.0))
    walk_b_ok = base_walk_ok & (dw_hy <= 16.0)

    def _calc_bout_dur(step_mask: np.ndarray) -> np.ndarray:
        out = np.zeros(ns, dtype=np.float64)
        soft = step_mask | (hmd_ok & (~dead_post_50) & (~is_gap_50) & (wh_abs <= 26.0) & (spd >= 0.38))
        ir = 0
        while ir < ns:
            if not step_mask[ir]:
                ir += 1
                continue
            jr = ir
            ga = 0.0
            lt = ir
            while jr < ns and soft[jr] and ga <= 0.25:
                if step_mask[jr]:
                    lt = jr
                    ga = 0.0
                else:
                    ga += float(dts[jr])
                jr += 1
            out[ir:lt + 1] = float(ts[lt] - ts[ir])
            ir = max(jr, lt + 1)
        return out

    walk_bout_c = _calc_bout_dur(walk_c_ok)
    b_valid = np.zeros((ns, 7), dtype=bool)
    walk_bout_zone = np.zeros((ns, 2), dtype=np.float64)
    for z_idx, (th_k, sh_k) in enumerate(_MOUNT_LEG_ZONES):
        th_step = walk_b_ok & tk_ok[:, th_k] & (~poked[:, th_k]) & (r_y[:, th_k] >= 0.58)
        sh_step = th_step & tk_ok[:, sh_k] & (~poked[:, sh_k]) & (r_y[:, sh_k] >= 0.65)
        b_valid[:, th_k] = th_step
        b_valid[:, sh_k] = sh_step
        walk_bout_zone[:, z_idx] = _calc_bout_dur(th_step)

    # Evaluate centered sliding windows every 0.20 s (no causal lag!)
    obs_win_step = 0.20
    tick_centers = np.arange(0.0, float(ts[-1]) + 1e-6, obs_win_step)
    obs_t_a: list[list[float]] = [[] for _ in range(3)]
    obs_m_a: list[list[float]] = [[] for _ in range(3)]
    obs_s_a: list[list[float]] = [[] for _ in range(3)]
    obs_t_c: list[list[float]] = [[] for _ in range(3)]
    obs_m_c: list[list[float]] = [[] for _ in range(3)]
    obs_s_c: list[list[float]] = [[] for _ in range(3)]
    obs_t_b: list[list[float]] = [[] for _ in range(7)]
    obs_m_b: list[list[float]] = [[] for _ in range(7)]
    obs_s_b: list[list[float]] = [[] for _ in range(7)]
    obs_mask_a = np.zeros((ns, 3), dtype=np.float64)
    obs_mask_c = np.zeros((ns, 3), dtype=np.float64)
    obs_mask_b = np.zeros((ns, 7), dtype=np.float64)

    c_h, s_h = np.cos(-hy), np.sin(-hy)
    n_b_min = max(14, int(round(0.70 / max(float(np.median(dts)), 1e-3))))
    dt_upd_half = 0.12

    for tc in tick_centers:
        c_idx = int(np.clip(np.searchsorted(ts, tc, side="left"), 0, ns - 1))
        mark_sl = (ts >= tc - dt_upd_half) & (ts <= tc + dt_upd_half)

        # Zone 1A: Cue A Torso forward bends centered 2.5 s window ([tc - 1.25, tc + 1.25])
        a0 = int(np.searchsorted(ts, tc - 1.25, side="left"))
        a1 = int(np.searchsorted(ts, tc + 1.25, side="right"))
        if a1 - a0 >= 4:
            for k in (0, 1, 2):
                if mode_6t and k == 1:
                    continue
                if not a_valid[c_idx, k]:
                    continue
                va = a_valid[a0:a1, k]
                if int(np.sum(va)) < 4:
                    continue
                ax = v_own_x[a0:a1, k][va]
                az = v_own_z[a0:a1, k][va]
                vx_a, vz_a, plan_a, _ = _svd2x2_mount_axis(
                    float(np.sum(ax * ax)), float(np.sum(ax * az)), float(np.sum(az * az))
                )
                mx_a, mz_a = float(np.mean(ax)), float(np.mean(az))
                if mx_a * vx_a + mz_a * vz_a < 0.0:
                    vx_a, vz_a = -vx_a, -vz_a
                if plan_a < 2.5 or math.hypot(mx_a, mz_a) < 0.20:
                    continue
                m_a = math.atan2(vx_a, -vz_a)
                if abs(m_a) > math.radians(40.0):
                    continue
                mean_sin = float(np.mean(a_sin[a0:a1, k][va]))
                base_sig = 2.0 if mean_sin >= 0.5 else 3.0
                sig_a = math.radians(base_sig) / max(0.40, mean_sin)
                obs_t_a[k].append(float(tc))
                obs_m_a[k].append(m_a)
                obs_s_a[k].append(sig_a)
                snr_a = min(1.0, max(0.50, 0.50 + 0.50 * min(1.0, (plan_a - 2.5) / 5.0) * min(1.0, mean_sin / 0.45)))
                obs_mask_a[mark_sl & a_valid[:, k], k] = np.maximum(obs_mask_a[mark_sl & a_valid[:, k], k], snr_a)

        # Zone 1C (walking torso) & Zones 2/3 (Cue B indoor walking legs) centered 3.0 s window
        b0 = int(np.searchsorted(ts, tc - 1.50, side="left"))
        b1 = int(np.searchsorted(ts, tc + 1.50, side="right"))
        if b1 - b0 >= n_b_min:
            # Cue C: Drift-separated walking torso anchored to coupled bilateral thigh swing axis
            if (
                walk_c_ok[c_idx]
                and walk_bout_c[c_idx] >= 0.80
                and slot_present[3]
                and slot_present[4]
                and (~poked[c_idx, 3])
                and (~poked[c_idx, 4])
            ):
                wc = (
                    walk_c_ok[b0:b1]
                    & np.all(tk_ok[b0:b1, :5], axis=1)
                    & (~poked[b0:b1, 3])
                    & (~poked[b0:b1, 4])
                    & (oy_yaw_50[b0:b1, 3] >= 0.75)
                    & (oy_yaw_50[b0:b1, 4] >= 0.75)
                    & (sig_yaw_50[b0:b1, 3] <= 6.0)
                    & (sig_yaw_50[b0:b1, 4] <= 6.0)
                )
                if int(np.sum(wc)) >= n_b_min:
                    th_sw: list[float] = []
                    th_pvs: list[float] = []
                    for tk in (3, 4):
                        uy = ri[b0:b1, tk, :, 1][wc]
                        uxh = c_h[b0:b1][wc] * uy[:, 0] + s_h[b0:b1][wc] * uy[:, 2]
                        uzh = -s_h[b0:b1][wc] * uy[:, 0] + c_h[b0:b1][wc] * uy[:, 2]
                        dx = uxh - float(np.mean(uxh))
                        dz = uzh - float(np.mean(uzh))
                        vx_p, vz_p, pv, l1_th_u = _svd2x2_mount_axis(
                            float(np.sum(dx * dx)), float(np.sum(dx * dz)), float(np.sum(dz * dz))
                        )
                        if vz_p > 0.0:
                            vx_p, vz_p = -vx_p, -vz_p
                        if pv >= 2.2 and l1_th_u >= 0.05:
                            ang_sw = math.atan2(-vx_p, -vz_p)
                            if abs(math.degrees(ang_sw)) <= 22.0:
                                th_sw.append(ang_sw)
                                th_pvs.append(pv)
                    if len(th_sw) == 2 and abs(math.degrees(float(wrap_rad(th_sw[0] - th_sw[1])))) <= 12.0:
                        th_bias = 0.5 * (th_sw[0] + th_sw[1])
                        min_pv = min(th_pvs)
                        for k in (0, 1, 2):
                            if mode_6t and k == 1:
                                continue
                            if (not tk_ok[c_idx, k]) or poked_c[c_idx, k] or (oy_yaw_50[c_idx, k] < 0.75) or (sig_yaw_50[c_idx, k] > 6.0):
                                continue
                            wk = wc & (~poked_c[b0:b1, k]) & (oy_yaw_50[b0:b1, k] >= 0.75) & (sig_yaw_50[b0:b1, k] <= 6.0)
                            if int(np.sum(wk)) < n_b_min:
                                continue
                            mc = float(wrap_rad(float(np.median(wrap_rad(oy[b0:b1, k][wk] - hy[b0:b1][wk]))) - th_bias))
                            if abs(mc) > math.radians(40.0):
                                continue
                            obs_t_c[k].append(float(tc))
                            obs_m_c[k].append(mc)
                            obs_s_c[k].append(math.radians(4.5))
                            snr_c = min(1.0, max(0.50, 0.50 + 0.50 * min(1.0, (min_pv - 2.2) / 3.0)))
                            wc_k_full = walk_c_ok & (~poked_c[:, k]) & (oy_yaw_50[:, k] >= 0.75) & (sig_yaw_50[:, k] <= 6.0)
                            obs_mask_c[mark_sl & wc_k_full, k] = np.maximum(obs_mask_c[mark_sl & wc_k_full, k], snr_c)

            # Cue B: Normal indoor forward walking legs
            for z_idx, (th_k, sh_k) in enumerate(_MOUNT_LEG_ZONES):
                if walk_bout_zone[c_idx, z_idx] < 0.80:
                    continue
                vb_th = b_valid[b0:b1, th_k]
                if int(np.sum(vb_th)) < n_b_min:
                    continue
                seq = np.where(vb_th, om_loc[b0:b1, th_k, 0], 0.0)
                seq_nz = seq[np.abs(seq) >= 0.35]
                reversals = int(np.sum(np.diff(np.sign(seq_nz)) != 0)) if len(seq_nz) >= 3 else 0
                if reversals < 1:
                    continue

                zone_world_ang: dict[int, float] = {}
                zone_obs: dict[int, tuple[float, float, float]] = {}
                for k in (th_k, sh_k):
                    if not b_valid[c_idx, k]:
                        continue
                    vm = b_valid[b0:b1, k]
                    if int(np.sum(vm)) < n_b_min:
                        continue
                    om_k = om_loc[b0:b1, k][vm]
                    sxx = float(np.mean(om_k[:, 0] ** 2))
                    sxz = float(np.mean(om_k[:, 0] * om_k[:, 2]))
                    szz = float(np.mean(om_k[:, 2] ** 2))
                    wy2 = float(np.mean(om_k[:, 1] ** 2))
                    vx_p, vz_p, plan_om, l1_om = _svd2x2_mount_axis(sxx, sxz, szz)
                    if vx_p < 0.0:
                        vx_p, vz_p = -vx_p, -vz_p
                    l1_sqrt = math.sqrt(max(0.0, l1_om))
                    min_l1 = 0.95 if k == th_k else 1.25
                    wy_rat = math.sqrt(max(0.0, wy2)) / max(1e-6, l1_sqrt)
                    max_wy = 1.35 if k == th_k else 0.55
                    if plan_om < math.sqrt(4.5) or l1_sqrt < min_l1 or wy_rat > max_wy:
                        continue
                    ang_om = math.atan2(vz_p, vx_p)

                    vxo = v_own_x[b0:b1, k][vm]
                    vzo = v_own_z[b0:b1, k][vm]
                    dx = vxo - float(np.mean(vxo))
                    dz = vzo - float(np.mean(vzo))
                    ux, uz, plan_v, _ = _svd2x2_mount_axis(
                        float(np.sum(dx * dx)), float(np.sum(dx * dz)), float(np.sum(dz * dz))
                    )
                    c_om, s_om = math.sin(ang_om), -math.cos(ang_om)
                    if ux * c_om + uz * s_om < 0.0:
                        ux, uz = -ux, -uz
                    if plan_v < 2.2:
                        continue
                    ang_vown = math.atan2(ux, -uz)
                    if abs(math.degrees(float(wrap_rad(ang_vown - ang_om)))) > 12.0:
                        continue

                    m_raw_leg = float(wrap_rad(0.70 * ang_om + 0.30 * ang_vown))
                    if abs(m_raw_leg) > math.radians(40.0):
                        continue

                    omsw_k = om_swing_w[b0:b1, k][vm]
                    wvx, wvz, _, _ = _svd2x2_mount_axis(
                        float(np.mean(omsw_k[:, 0] ** 2)),
                        float(np.mean(omsw_k[:, 0] * omsw_k[:, 2])),
                        float(np.mean(omsw_k[:, 2] ** 2)),
                    )
                    rx, rz = math.cos(float(wdir[c_idx])), -math.sin(float(wdir[c_idx]))
                    if wvx * rx + wvz * rz < 0.0:
                        wvx, wvz = -wvx, -wvz
                    zone_world_ang[k] = math.atan2(wvz, wvx)

                    sig_b = math.radians(3.8) * math.sqrt(6.0 / min(plan_om * plan_om, 25.0))
                    snr_b = min(
                        1.0,
                        max(
                            0.50,
                            0.50 + 0.50 * min(1.0, (plan_om - math.sqrt(4.5)) / 3.0) * min(1.0, (plan_v - 2.2) / 3.0),
                        ),
                    )
                    zone_obs[k] = (m_raw_leg, sig_b, snr_b)

                if sh_k in zone_obs:
                    if (th_k not in zone_world_ang) or (
                        abs(math.degrees(float(wrap_rad(zone_world_ang[sh_k] - zone_world_ang[th_k])))) > 14.0
                    ):
                        zone_obs.pop(sh_k, None)

                for k, (m_b, sig_b, snr_b) in zone_obs.items():
                    obs_t_b[k].append(float(tc))
                    obs_m_b[k].append(m_b)
                    obs_s_b[k].append(sig_b)
                    obs_mask_b[mark_sl & b_valid[:, k], k] = np.maximum(
                        obs_mask_b[mark_sl & b_valid[:, k], k], snr_b
                    )

    # Pool clean windows per tracker with Cauchy IRLS & check mid-span twist splits
    mount_shifts: list[dict[str, Any]] = []
    split_times_k: dict[int, float | None] = {}
    frame_map = np.clip((np.arange(n_sub) + stride // 2) // stride, 0, ns - 1)
    obs_t_used: list[list[float]] = [[] for _ in range(7)]
    obs_mask_50_used = np.zeros((ns, 7), dtype=np.float64)

    for k in range(7):
        if (not slot_present[k]) or (mode_6t and k == 1):
            continue
        if k < 3:
            ok_a = (len(obs_t_a[k]) >= 3) and ((len(obs_t_a[k]) * obs_win_step) >= 0.60)
            ok_c = (len(obs_t_c[k]) >= 10) and ((len(obs_t_c[k]) * obs_win_step) >= 2.00)
            if not (ok_a or ok_c):
                continue
            pts_k: list[tuple[float, float, float]] = []
            if ok_a:
                pts_k.extend(zip(obs_t_a[k], obs_m_a[k], obs_s_a[k]))
                obs_mask_50_used[:, k] = np.maximum(obs_mask_50_used[:, k], obs_mask_a[:, k])
            if ok_c:
                pts_k.extend(zip(obs_t_c[k], obs_m_c[k], obs_s_c[k]))
                obs_mask_50_used[:, k] = np.maximum(obs_mask_50_used[:, k], obs_mask_c[:, k])
            pts_k.sort(key=lambda x: x[0])
            t_obs_k = np.asarray([p[0] for p in pts_k], dtype=np.float64)
            m_obs_k = np.asarray([p[1] for p in pts_k], dtype=np.float64)
            s_obs_k = np.asarray([p[2] for p in pts_k], dtype=np.float64)
            db_use = 0.0
            min_ev = 0.60 if ok_a else 2.00
        else:
            if (len(obs_t_b[k]) < 10) or ((len(obs_t_b[k]) * obs_win_step) < 2.00):
                continue
            t_obs_k = np.asarray(obs_t_b[k], dtype=np.float64)
            m_obs_k = np.asarray(obs_m_b[k], dtype=np.float64)
            s_obs_k = np.asarray(obs_s_b[k], dtype=np.float64)
            obs_mask_50_used[:, k] = obs_mask_b[:, k]
            db_use = 5.5 if k in (3, 4) else 10.0
            min_ev = 2.00

        obs_t_used[k] = t_obs_k.tolist()
        m_deg_k, t_split_rel, jump_deg = _fit_piecewise_mount_track(
            t_rel,
            t_obs_k,
            m_obs_k,
            s_obs_k,
            obs_win_step,
            db_deg=db_use,
            min_ev_s=min_ev,
            max_clamp_deg=30.0,
            detect_twist=detect_twist,
        )
        split_times_k[k] = t_split_rel
        m_out[:, k] = m_deg_k
        obs_k_full = obs_mask_50_used[frame_map, k]
        obs_k_full *= (fresh_full[:, k] & (~bad_full) & (~pause_full) & (~dead_post_full)).astype(np.float64)
        if t_split_rel is not None:
            in_tw = np.abs(t_rel - t_split_rel) <= 4.0
            obs_k_full[in_tw] *= 0.25
            mount_shifts.append({
                "tracker_idx": k,
                "tracker_name": SHORT_NAMES[k],
                "t_rel_s": float(t_split_rel),
                "jump_deg": round(float(jump_deg), 2),
            })
        obs_out[:, k] = np.clip(obs_k_full, 0.0, 1.0)

    # Physical knee-flexion roll & calm stance-vs-walk invariants for leg trackers (k=3..6)
    up_stand_50 = (
        hmd_ok
        & (~dead_post_50)
        & np.all(tk_ok, axis=1)
        & (np.min(r_y, axis=1) > 0.94)
        & (np.max(om_mag_deg, axis=1) < 40.0)
    )
    for th_k, sh_k in _MOUNT_LEG_ZONES:
        if not (slot_present[th_k] and slot_present[sh_k]):
            continue
        # Validate thigh mounting against flexed-knee valgus/varus roll
        if np.any(np.abs(m_out[:, th_k]) > 5.5) and len(obs_t_used[th_k]) > 0:
            t_spl = split_times_k.get(th_k)
            bounds = [(0.0, t_spl), (t_spl, float(t_rel[-1]) + 1e-3)] if t_spl is not None else [(0.0, float(t_rel[-1]) + 1e-3)]
            rb_50, pb_50, _ = relative_rpy_deg(ri[:, th_k], ri[:, sh_k])
            for p_lo, p_hi in bounds:
                p_mask_full = (t_rel >= p_lo) & (t_rel < p_hi)
                if not np.any(np.abs(m_out[p_mask_full, th_k]) > 5.5):
                    continue
                t_obs_arr = np.asarray(obs_t_used[th_k], dtype=np.float64)
                in_p = t_obs_arr[(t_obs_arr >= p_lo) & (t_obs_arr < p_hi)]
                if len(in_p) == 0:
                    continue
                t_w_lo = max(p_lo, float(in_p[0]) - 45.0)
                t_w_hi = min(p_hi, float(in_p[-1]) + 45.0)
                fl_50 = (ts >= t_w_lo) & (ts < t_w_hi) & (np.abs(pb_50) > 22.0) & (~dead_post_50) & tk_ok[:, th_k] & tk_ok[:, sh_k]
                if int(np.sum(fl_50)) >= 15:
                    r_bef = float(np.median(np.abs(rb_50[fl_50])))
                    m_p_50 = m_out[idx_50, th_k]
                    ri_th_fix = np.einsum("fij,fjk->fik", ri[fl_50, th_k], rot_y_mat(-np.radians(m_p_50[fl_50])))
                    ra_50, _, _ = relative_rpy_deg(ri_th_fix, ri[fl_50, sh_k])
                    r_aft = float(np.median(np.abs(ra_50)))
                    if r_aft > r_bef + 2.0:
                        m_out[p_mask_full, th_k] = 0.0
                        obs_out[p_mask_full, th_k] = 0.0

        # Validate shin mounting against calm standing vs brisk walking knee yaw (rejects dynamic duck-foot)
        if np.any(np.abs(m_out[:, sh_k]) > 5.0) and len(obs_t_used[sh_k]) > 0:
            t_spl = split_times_k.get(sh_k)
            bounds = [(0.0, t_spl), (t_spl, float(t_rel[-1]) + 1e-3)] if t_spl is not None else [(0.0, float(t_rel[-1]) + 1e-3)]
            ky_50 = np.degrees(wrap_rad(oy[:, sh_k] - oy[:, th_k]))
            for p_lo, p_hi in bounds:
                p_mask_full = (t_rel >= p_lo) & (t_rel < p_hi)
                if not np.any(np.abs(m_out[p_mask_full, sh_k]) > 5.0):
                    continue
                in_p_50 = (ts >= p_lo) & (ts < p_hi)
                st_p = up_stand_50 & in_p_50
                wk_p = in_p_50 & (obs_mask_50_used[:, sh_k] >= 0.50)
                if int(np.sum(st_p)) >= 10 and int(np.sum(wk_p)) >= 8:
                    k_st = float(np.median(ky_50[st_p]))
                    k_wk = float(np.median(ky_50[wk_p]))
                    if abs(math.degrees(float(wrap_rad(math.radians(k_wk - k_st))))) > 6.5:
                        m_out[p_mask_full, sh_k] = 0.0
                        obs_out[p_mask_full, sh_k] = 0.0

    return m_out, obs_out, mount_shifts


def _eval_arm_hand_metrics(
    v_sh_hand: np.ndarray,
    p_sh: np.ndarray,
    p_hf: np.ndarray,
    R_ua: np.ndarray,
    l_ua: float,
    l_la: float,
    d_nom: float,
    phi_rad: float,
    min_bent_samples: int,
) -> tuple[float, int, float, float, int, float, float, float]:
    """Evaluate coupled world+local arm sphere and bent-elbow metrics for yaw offset `phi_rad`."""
    cp, sp = math.cos(phi_rad), math.sin(phi_rad)
    Rp = np.einsum("ij,fjk->fik", rot_y_mat(phi_rad), R_ua)
    v = p_hf - (p_sh - l_ua * Rp[:, :, 1])
    dist = np.linalg.norm(v, axis=-1)
    keep = dist > 1e-6
    if not np.any(keep):
        return float("inf"), 0, 0.0, 9.99, 0, 0.0, 0.0, math.pi
    dist_k = dist[keep]
    v_k = v[keep]
    Rp_k = Rp[keep]

    r_sph = dist_k - d_nom
    abs_r = np.abs(r_sph)
    sph_cauchy = (r_sph * r_sph) / (r_sph * r_sph + 0.045 * 0.045)
    ext_rms = float(np.sqrt(np.mean(np.minimum(0.20, abs_r) ** 2)))
    sph_inliers = int(np.sum(abs_r <= 0.09))
    all_med_dist = float(np.median(dist_k))

    cos_fl = np.clip(np.sum((v_k / dist_k[:, None]) * (-Rp_k[:, :, 1]), axis=-1), -1.0, 1.0)
    flex_rad = np.arccos(cos_fl)
    flex_deg = np.degrees(flex_rad)
    # Transform v_k into coupled frame (Rp_k @ R_y(-phi_rad)) = R_y(+phi_rad) @ Rp_k^T @ v_k
    v_rp = np.einsum("fji,fj->fi", Rp_k, v_k)
    vlx = cp * v_rp[:, 0] + sp * v_rp[:, 2]
    vlz = -sp * v_rp[:, 0] + cp * v_rp[:, 2]
    horiz = np.hypot(vlx, vlz)

    fl_band = (flex_deg >= 70.0) & (flex_deg <= 130.0) & (horiz >= 0.16)
    in_b = fl_band & (abs_r <= 0.09)
    bent_cnt = int(np.sum(in_b))
    bent_med_dist = 0.0
    bent_score = float("inf")
    m_hat = 0.0
    med_abs_r = math.pi
    min_vd, max_vd = l_la - 0.06, l_la + 0.18
    if bent_cnt >= min_bent_samples:
        bent_med_dist = float(np.median(dist_k[in_b]))
        if min_vd <= bent_med_dist <= max_vd:
            m_obs = np.arctan2(vlx[in_b], -vlz[in_b])
            s2 = np.sin(flex_rad[in_b]) ** 2
            w_rob = s2 / (1.0 + (m_obs / math.radians(15.0)) ** 2)
            w_sum = float(np.sum(w_rob))
            l_align = float(np.sum(w_rob * (1.0 - np.cos(m_obs))) / w_sum) if w_sum > 1e-6 else 1.0
            inlier_frac = float(bent_cnt) / max(1, int(np.sum(fl_band)))
            bent_score = (
                0.5 * float(np.mean(sph_cauchy))
                + 0.5 * float(np.mean(sph_cauchy[in_b]))
                + 2.0 * l_align
                + 0.3 * (1.0 - inlier_frac)
            )
            m_hat = math.atan2(float(np.sum(s2 * np.sin(m_obs))), float(np.sum(s2 * np.cos(m_obs))))
            for _ in range(4):
                res_m = np.abs(wrap_rad(m_obs - m_hat))
                med_abs_r = float(np.median(res_m))
                sc_m = max(math.radians(6.0), 2.0 * 1.4826 * med_abs_r)
                wt_m = s2 / (1.0 + (res_m / sc_m) ** 2)
                m_hat = math.atan2(float(np.sum(wt_m * np.sin(m_obs))), float(np.sum(wt_m * np.cos(m_obs))))
            med_abs_r = float(np.median(np.abs(wrap_rad(m_obs - m_hat))))

    return bent_score, bent_cnt, bent_med_dist, ext_rms, sph_inliers, all_med_dist, m_hat, med_abs_r


def _estimate_arm_mount_epoch(
    t_sub: np.ndarray,
    ph_sub: np.ndarray,
    rh_sub: np.ndarray,
    R_sub: np.ndarray,
    nat_conn_sub: np.ndarray,
    nat_pos_sub: np.ndarray,
    fresh_sub: np.ndarray,
    bad_sub: np.ndarray,
    pause_sub: np.ndarray,
    dead_post_sub: np.ndarray,
    obs_yaw_sub: np.ndarray,
    slot_present: np.ndarray,
    bo: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve arm sphere-contrast world yaw / mounting offsets and observability when hands/controllers are active."""
    n_sub = len(t_sub)
    m_arm_deg = np.zeros((n_sub, 2), dtype=np.float64)
    obs_arm = np.zeros((n_sub, 2), dtype=np.float64)
    psi_arm_rad = np.zeros(2, dtype=np.float64)
    if n_sub < 50 or not np.any(slot_present[7:9]) or not np.any(nat_conn_sub[:, 1:3]):
        return m_arm_deg, obs_arm, psi_arm_rad

    tau4 = 1.0 / (2.0 * math.pi * 4.0)
    z_but = 0.7071067811865476
    ph4 = zp_filtfilt_exact(ph_sub, t_sub, tau4, z_but, gap_reset_s=0.15)
    rh4 = project_so3(zp_filtfilt_exact(rh_sub.reshape(n_sub, 9), t_sub, tau4, z_but, gap_reset_s=0.15).reshape(n_sub, 3, 3))
    R_ch4 = project_so3(zp_filtfilt_exact(R_sub[:, 2].reshape(n_sub, 9), t_sub, tau4, z_but, gap_reset_s=0.15).reshape(n_sub, 3, 3))
    p_nk = ph4 + bo["headShift"] * rh4[:, :, 2] - bo["neckLength"] * rh4[:, :, 1]

    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    l_ua = bo["upperArmLength"]
    l_la = bo["lowerArmLength"]
    max_neck_reach = max(1.45, ws + sd + l_ua + l_la + 0.40)

    for arm_i, arm_k, nc_i, sgn in ((0, 7, 1, -1.0), (1, 8, 2, +1.0)):
        if not slot_present[arm_k] or not np.any(nat_conn_sub[:, nc_i]):
            continue
        hand_pos = nat_pos_sub[:, nc_i].astype(np.float64)
        fin_h = np.all(np.isfinite(hand_pos), axis=-1)
        d_neck = np.linalg.norm(hand_pos - p_nk, axis=-1)
        ok_h = (
            nat_conn_sub[:, nc_i].astype(bool)
            & (~bad_sub)
            & (~pause_sub)
            & (~dead_post_sub)
            & fresh_sub[:, arm_k]
            & fresh_sub[:, 2]
            & fin_h
            & (np.linalg.norm(hand_pos, axis=-1) > 1e-4)
            & (d_neck <= max_neck_reach)
        )
        if int(np.sum(ok_h)) < 35:
            continue

        idx_h = np.where(ok_h)[0]
        t_h = t_sub[idx_h]
        p_hf = zp_filtfilt_exact(hand_pos[idx_h], t_h, tau4, z_but, gap_reset_s=0.15)
        p_sh = p_nk[idx_h] + np.einsum("fij,j->fi", R_ch4[idx_h], [sgn * ws, -sd, 0.0])
        R_ua = project_so3(zp_filtfilt_exact(R_sub[idx_h, arm_k].reshape(-1, 9), t_h, tau4, z_but, gap_reset_s=0.15).reshape(-1, 3, 3))

        arm_tilt = np.degrees(np.arccos(np.clip(R_ua[:, 1, 1], -1.0, 1.0)))
        tilt_p92 = float(np.percentile(arm_tilt, 92))
        hp_std = float(np.sqrt(np.mean(np.sum((p_hf - np.mean(p_hf, axis=0)) ** 2, axis=-1))))
        h_rel = p_hf - p_sh
        rel_std = float(np.sqrt(np.mean(np.sum((h_rel - np.mean(h_rel, axis=0)) ** 2, axis=-1))))
        if tilt_p92 < 14.0 or hp_std < 0.05 or rel_std < 0.05:
            continue

        stride = max(1, len(idx_h) // 1200)
        sl_s = slice(None, None, stride)
        p_sh_s, p_hf_s, R_ua_s = p_sh[sl_s], p_hf[sl_s], R_ua[sl_s]
        min_b_s = max(8, (50 + stride - 1) // stride)

        d_ctrl = l_la + 0.11
        st_l = _eval_arm_hand_metrics(h_rel[sl_s], p_sh_s, p_hf_s, R_ua_s, l_ua, l_la, l_la, 0.0, min_b_s)
        st_c = _eval_arm_hand_metrics(h_rel[sl_s], p_sh_s, p_hf_s, R_ua_s, l_ua, l_la, d_ctrl, 0.0, min_b_s)
        if st_c[3] <= 0.075 and st_c[3] < st_l[3] - 0.005:
            d_cands = (d_ctrl,)
        else:
            d_cands = (l_la, d_ctrl)

        min_vd, max_vd = l_la - 0.06, l_la + 0.18
        best_ext_rms = float("inf")
        best_ext_phi = 0.0
        best_d_nom = d_cands[0]
        worst_ext_rms = 0.0
        p50_ext_rms = 0.0
        ext0_for_best = float("inf")

        best_bent_sc = float("inf")
        best_bent_phi = 0.0
        best_bent_d = d_cands[0]
        bent0_for_best = float("inf")

        phis_grid = np.radians(np.arange(-180.0, 180.0, 4.0))
        for d_nom in d_cands:
            d_ext_list: list[float] = []
            d_best_ext = float("inf")
            d_best_phi = 0.0
            d_best_bent = float("inf")
            d_best_bphi = 0.0
            for ph_r in phis_grid:
                bsc, _, _, erms, _, _, _, _ = _eval_arm_hand_metrics(
                    h_rel[sl_s], p_sh_s, p_hf_s, R_ua_s, l_ua, l_la, d_nom, float(ph_r), min_b_s
                )
                d_ext_list.append(erms)
                if erms < d_best_ext:
                    d_best_ext = erms
                    d_best_phi = float(ph_r)
                if math.isfinite(bsc) and bsc < d_best_bent:
                    d_best_bent = bsc
                    d_best_bphi = float(ph_r)
            st_chk = _eval_arm_hand_metrics(h_rel, p_sh, p_hf, R_ua, l_ua, l_la, d_nom, d_best_phi, 50)
            st_0 = _eval_arm_hand_metrics(h_rel, p_sh, p_hf, R_ua, l_ua, l_la, d_nom, 0.0, 50)
            if (d_best_ext < best_ext_rms) and (min_vd <= st_chk[5] <= max_vd):
                best_ext_rms = st_chk[3]
                best_ext_phi = d_best_phi
                best_d_nom = d_nom
                worst_ext_rms = float(max(d_ext_list))
                p50_ext_rms = float(np.median(d_ext_list))
                ext0_for_best = st_0[3]
            if math.isfinite(d_best_bent) and d_best_bent < best_bent_sc:
                best_bent_sc = d_best_bent
                best_bent_phi = d_best_bphi
                best_bent_d = d_nom
                bent0_for_best = st_0[0]

        if not math.isfinite(best_ext_rms):
            continue

        # Fine 0.5 deg refinement around best_ext_phi
        for d_deg in np.arange(-4.0, 4.01, 0.5):
            cand = float(wrap_rad(best_ext_phi + math.radians(float(d_deg))))
            st_f = _eval_arm_hand_metrics(h_rel, p_sh, p_hf, R_ua, l_ua, l_la, best_d_nom, cand, 50)
            if st_f[3] < best_ext_rms and (min_vd <= st_f[5] <= max_vd):
                best_ext_rms = st_f[3]
                best_ext_phi = cand

        st_fin = _eval_arm_hand_metrics(h_rel, p_sh, p_hf, R_ua, l_ua, l_la, best_d_nom, best_ext_phi, 50)
        ext_contrast = worst_ext_rms - st_fin[3]
        p50_contrast = p50_ext_rms - st_fin[3]
        sphere_obs_ok = (
            (st_fin[4] >= 35)
            and (2 * st_fin[4] >= len(idx_h))
            and (min_vd <= st_fin[5] <= max_vd)
            and (st_fin[3] <= 0.065)
            and (ext_contrast >= 0.025)
            and (p50_contrast >= 0.012)
        )
        if not sphere_obs_ok:
            continue

        # Mark arm mounting observability [0.55..1.0] on actively elevated / bent frames
        use_phi_for_obs = best_ext_phi if (ext0_for_best - st_fin[3]) >= 0.008 else 0.0
        R_obs_ref = np.einsum("ij,fjk->fik", rot_y_mat(use_phi_for_obs), R_ua) if use_phi_for_obs != 0.0 else R_ua
        v_obs = p_hf - (p_sh - l_ua * R_obs_ref[:, :, 1])
        d_obs = np.linalg.norm(v_obs, axis=-1)
        fl_obs = np.degrees(np.arccos(np.clip(np.sum((v_obs / np.maximum(d_obs[:, None], 1e-6)) * (-R_obs_ref[:, :, 1]), axis=-1), -1.0, 1.0)))
        vl_obs = np.einsum("fji,fj->fi", R_obs_ref, v_obs)
        hz_obs = np.hypot(vl_obs[:, 0], vl_obs[:, 2])
        act_arm = (arm_tilt >= 14.0) | ((fl_obs >= 60.0) & (fl_obs <= 130.0) & (hz_obs >= 0.16) & (np.abs(d_obs - best_d_nom) <= 0.09))
        snr_arm = min(1.0, 0.55 + 0.45 * min(1.0, (ext_contrast - 0.025) / 0.05))
        obs_arm[idx_h[act_arm], arm_i] = snr_arm

        # Apply yaw/mounting solve ONLY when sphere-contrast improves >= 0.8 cm over 0 (never breaks clean resting holds)
        if (ext0_for_best - st_fin[3]) >= 0.008 and abs(math.degrees(best_ext_phi)) >= 6.0:
            has_svf_yaw = bool(np.any(obs_yaw_sub[:, arm_k] >= 0.50))
            if not has_svf_yaw:
                # Unrecovered world yaw drift (e.g., 103616 reset_type='start' cal_edge_locked=False)
                psi_arm_rad[arm_i] = best_ext_phi
                R_world_corr = np.einsum("ij,fjk->fik", rot_y_mat(best_ext_phi), R_ua)
                st_post = _eval_arm_hand_metrics(h_rel, p_sh, p_hf, R_world_corr, l_ua, l_la, best_d_nom, 0.0, 50)
                if (
                    st_post[1] >= 50
                    and (min_vd <= st_post[2] <= max_vd)
                    and st_post[0] <= 0.45
                    and st_post[7] <= math.radians(25.0)
                    and abs(math.degrees(st_post[6])) > 15.0
                ):
                    m_res = _ramp_deadband_rad(st_post[6], 15.0, 5.0)
                    m_res = max(-math.radians(45.0), min(math.radians(45.0), m_res))
                    m_arm_deg[:, arm_i] = math.degrees(m_res)
            elif (
                math.isfinite(best_bent_sc)
                and (best_bent_d == best_d_nom)
                and (bent0_for_best - best_bent_sc) >= 0.12
                and best_bent_sc <= 0.48
                and abs(math.degrees(float(wrap_rad(best_bent_phi - best_ext_phi)))) <= 20.0
            ):
                phi_c = max(-math.radians(90.0), min(math.radians(90.0), best_ext_phi))
                psi_arm_rad[arm_i] = phi_c
                m_arm_deg[:, arm_i] = math.degrees(phi_c)

    return m_arm_deg, obs_arm, psi_arm_rad


def _estimate_offline_mounting(
    sess: dict[str, Any],
    sub_spans: list[dict[str, Any]],
    R_aligned: np.ndarray,
    aw_aligned: np.ndarray,
    post_is_sit: np.ndarray,
    post_is_kneel: np.ndarray,
    post_is_lie: np.ndarray,
    obs_yaw_full: np.ndarray,
    sig_yaw_full: np.ndarray,
    stand_hmd_y: float,
    detect_strap_shifts: bool = True,
    yaw_drift_deg: np.ndarray | None = None,
    u_hat_arr: np.ndarray | None = None,
    post_is_upright: np.ndarray | None = None,
    y_floor_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Solve non-causal clean-window mounting angles & observability masks across mounting epochs."""
    n = int(sess["n"])
    t = sess["t"]
    ph = sess["ph"]
    rh = sess["rh"]
    fresh_raw = sess["fresh_raw"]
    bad_global = sess["bad_global"]
    slot_present = sess["slot_present"]
    mode_6t = bool(sess["mode_6t"])

    nat_ok_all = sess["raw"]["native_connected"][:, 0].astype(bool)
    nat_age = sess["raw"]["native_age_ms"][:, 0].astype(np.float64)
    nat_ok_all &= (nat_age >= -0.5) & (nat_age <= 50.0)
    pause_all = sess["raw"]["pause_tracking"].astype(bool)
    dead_post_all = post_is_sit | post_is_kneel | post_is_lie

    # Pool across yaw-reset segments; start a new epoch only on mounting/full reset or strap shift
    epochs: list[dict[str, int]] = []
    for sp in sub_spans:
        s0, s1 = int(sp["s0"]), int(sp["s1"])
        new_ep = (
            (not epochs)
            or (s0 != epochs[-1]["s1"])
            or (sp["reset_type"] in ("mounting", "full"))
            or (sp["split_kind"] == "post_strap_shift")
        )
        if new_ep:
            epochs.append({"s0": s0, "s1": s1, "rc": int(sp["rc"])})
        else:
            epochs[-1]["s1"] = s1

    m_ref_deg = np.zeros((n, 9), dtype=np.float64)
    obs_mount_clean = np.zeros((n, 9), dtype=np.float64)
    shift_events: list[dict[str, Any]] = []
    nat_conn_all = sess["raw"]["native_connected"]
    nat_pos_all = sess["raw"]["native_pos"]

    bo = sess["bo"]
    exp_body_h = float(np.clip(
        bo["upperLegLength"] + bo["lowerLegLength"] + bo["hipLength"] + bo["waistLength"]
        + bo["chestLength"] + bo["upperChestLength"] + bo["neckLength"] + 0.02,
        1.10,
        2.20,
    ))

    for ep in epochs:
        s0, s1 = ep["s0"], ep["s1"]
        m_sub, obs_sub, sp_shifts = _estimate_span_offline_mounting(
            t[s0:s1],
            ph[s0:s1],
            rh[s0:s1],
            R_aligned[s0:s1],
            aw_aligned[s0:s1],
            fresh_raw[s0:s1],
            nat_ok_all[s0:s1],
            pause_all[s0:s1],
            bad_global[s0:s1],
            dead_post_all[s0:s1],
            obs_yaw_full[s0:s1],
            sig_yaw_full[s0:s1],
            slot_present,
            mode_6t,
            stand_hmd_y,
            detect_twist=detect_strap_shifts,
            y_floor_m=y_floor_m,
            expected_body_height_m=exp_body_h,
        )
        m_ref_deg[s0:s1, :7] = m_sub
        obs_mount_clean[s0:s1, :7] = obs_sub

        m_arm_sub, obs_arm_sub, psi_arm_rad = _estimate_arm_mount_epoch(
            t[s0:s1] - t[s0],
            ph[s0:s1],
            rh[s0:s1],
            R_aligned[s0:s1],
            nat_conn_all[s0:s1],
            nat_pos_all[s0:s1],
            fresh_raw[s0:s1],
            bad_global[s0:s1],
            pause_all[s0:s1],
            dead_post_all[s0:s1],
            obs_yaw_full[s0:s1],
            slot_present,
            sess["bo"],
        )
        m_ref_deg[s0:s1, 7:9] = m_arm_sub
        obs_mount_clean[s0:s1, 7:9] = obs_arm_sub

        for arm_i, arm_k, e_arm in ((0, 7, 6), (1, 8, 7)):
            psi_a = float(psi_arm_rad[arm_i])
            if abs(psi_a) < 1e-6:
                continue
            Ra_y = rot_y_mat(psi_a)
            R_aligned[s0:s1, arm_k] = np.einsum("ij,fjk->fik", Ra_y, R_aligned[s0:s1, arm_k])
            aw_aligned[s0:s1, arm_k] = np.einsum("ij,fj->fi", Ra_y, aw_aligned[s0:s1, arm_k])
            if yaw_drift_deg is not None:
                yaw_drift_deg[s0:s1, arm_k] = wrap_deg(yaw_drift_deg[s0:s1, arm_k] + math.degrees(psi_a))
            if u_hat_arr is not None and abs(math.degrees(psi_a)) >= 8.0:
                for sp in sub_spans:
                    sp0, sp1 = max(s0, int(sp["s0"])), min(s1, int(sp["s1"]))
                    if sp1 - sp0 < 50:
                        continue
                    up_sp = (~dead_post_all[sp0:sp1]) if post_is_upright is None else post_is_upright[sp0:sp1]
                    m_sp = up_sp & (~bad_global[sp0:sp1]) & fresh_raw[sp0:sp1, 2] & fresh_raw[sp0:sp1, arm_k]
                    if int(np.sum(m_sp)) < 25:
                        continue
                    t_sp = t[sp0:sp1] - t[sp0]
                    st_sp = np.concatenate([
                        aw_aligned[sp0:sp1, 2], aw_aligned[sp0:sp1, arm_k],
                        R_aligned[sp0:sp1, 2].reshape(-1, 9), R_aligned[sp0:sp1, arm_k].reshape(-1, 9),
                    ], axis=-1)
                    f_sp = zp_svf4(st_sp, t_sp, fc_hz=4.2, gap_reset_s=0.15)
                    a2_f, aa_f = f_sp[:, 0:3], f_sp[:, 3:6]
                    k2_f = central_d2_nonuniform(f_sp[:, 6:15].reshape(-1, 3, 3), t_sp, gap_reset_s=0.15)
                    ka_f = central_d2_nonuniform(f_sp[:, 15:24].reshape(-1, 3, 3), t_sp, gap_reset_s=0.15)
                    A_e = np.concatenate([k2_f[m_sp], -ka_f[m_sp]], axis=-1)
                    y_e = aa_f[m_sp] - a2_f[m_sp]
                    dt_e = sess["dt"][sp0:sp1][m_sp]
                    u_pr = np.concatenate(NOMINAL_EDGE_U[e_arm])
                    u_e = u_pr.copy()
                    lam_e = 20.0
                    I6_e = lam_e * np.eye(6)
                    for _ in range(4):
                        res_e = y_e - np.einsum("mij,j->mi", A_e, u_e)
                        d_sc = 0.25 + 0.25 * np.sqrt(np.sum(y_e * y_e, axis=-1))
                        cw_e = dt_e / (1.0 + (np.sum(res_e * res_e, axis=-1) / (d_sc * d_sc)) ** 2)
                        G_e = np.einsum("m,mri,mrj->ij", cw_e, A_e, A_e) + I6_e
                        rhs_e = np.einsum("m,mri,mr->i", cw_e, A_e, y_e) + lam_e * u_pr
                        u_e = np.linalg.solve(G_e, rhs_e)
                    u_hat_arr[sp0:sp1, e_arm] = u_e[None, :]

        for sh in sp_shifts:
            t_ev = float(t[s0] + sh["t_rel_s"])
            idx_ev = int(np.searchsorted(t, t_ev, side="left"))
            rc_ev = int(sess["rc"][min(n - 1, max(0, idx_ev))])
            shift_events.append({
                "t_s": t_ev,
                "rc": rc_ev,
                "kind": f"mount_twist_{sh['tracker_name']}",
                "score": sh["jump_deg"],
            })

    if mode_6t:
        obs_mount_clean[:, 1] = 0.0
        m_ref_deg[:, 1] = 0.0

    return m_ref_deg, obs_mount_clean, shift_events


# ---------------------------------------------------------------------------
# Reference v3 Fix A: Unified Continuous Circular S^1 Yaw-Reset Smoother
# ---------------------------------------------------------------------------

_I_RESET_PRIOR = np.diag(1.0 / ((WIDE_RESET_PRIOR_SIGMA_DEG * DEG2RAD) ** 2))
_I_WEAK_START = np.eye(9, dtype=np.float64) / ((120.0 * DEG2RAD) ** 2)
_I_SIGMA_REG = np.eye(9, dtype=np.float64) / ((90.0 * DEG2RAD) ** 2)

_YAW_CONT_SIGMA_DEG = 0.25
_YAW_CONT_CAUCHY_SCALE_DEG = 3.0
_YAW_CONT_SLIP_SIGMA_DEG = 35.0
_YAW_CONT_P_SLIP = 0.04
_YAW_Q_ACT_VAR = (0.70 * DEG2RAD) ** 2
_YAW_Q_DEAD_VAR = (1.50 * DEG2RAD) ** 2


def _marginal_info_and_var(L: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Schur-complement marginal information (rad^-2) and variance (rad^2)."""
    P = np.linalg.inv(L + eps * np.eye(9, dtype=np.float64))
    var = np.maximum(1e-12, np.diag(P))
    info = np.maximum(0.0, (1.0 / var) - eps)
    return info, var


def _compute_robust_continuity_Q(
    mu_pre_rad: np.ndarray,
    L_pre: np.ndarray,
    mu_post_rad: np.ndarray,
    L_post: np.ndarray,
    delta_hw_rad: np.ndarray,
    dt_gap_s: float,
    step_active: bool,
    l_mount_diff_deg: np.ndarray | None = None,
) -> np.ndarray:
    """Compute diagonal Cauchy + Bayesian-mixture continuity covariance across a pure yaw reset."""
    qv = _YAW_Q_ACT_VAR if step_active else _YAW_Q_DEAD_VAR
    dt_clamped = min(300.0, max(0.0, float(dt_gap_s)))
    q_in_var = (_YAW_CONT_SIGMA_DEG * DEG2RAD) ** 2 + qv * dt_clamped
    c_rad = _YAW_CONT_CAUCHY_SCALE_DEG * DEG2RAD
    slip_var = (_YAW_CONT_SLIP_SIGMA_DEG * DEG2RAD) ** 2

    I_pre, v_pre = _marginal_info_and_var(L_pre)
    I_post, v_post = _marginal_info_and_var(L_post)

    pred_post = wrap_rad(mu_pre_rad - delta_hw_rad)
    e_rad = wrap_rad(pred_post - mu_post_rad)
    both_obs = (I_pre >= 10.0) & (I_post >= 10.0)
    q_diag = np.full(9, q_in_var, dtype=np.float64)

    for k in range(9):
        if l_mount_diff_deg is not None and float(l_mount_diff_deg[k]) >= 5.0:
            q_diag[k] = slip_var
            continue
        if not both_obs[k]:
            continue
        ek = float(e_rad[k])
        v_comb = float(v_pre[k] + v_post[k] + q_in_var)
        z_k = abs(ek) / math.sqrt(max(v_comb, 1e-12))

        u = ek / c_rad
        wc = 1.0 / (1.0 + u * u)
        log_odds_slip = (
            math.log(_YAW_CONT_P_SLIP / (1.0 - _YAW_CONT_P_SLIP))
            + 0.5 * math.log(v_comb / (v_comb + slip_var))
            + 0.5 * (ek * ek) * (1.0 / v_comb - 1.0 / (v_comb + slip_var))
        )
        log_odds_slip = max(-50.0, min(50.0, log_odds_slip))
        pin = 1.0 / (1.0 + math.exp(log_odds_slip))

        w_eff = (wc * wc) if z_k > 2.2 else wc
        I_rob = pin * (w_eff / q_in_var) + (1.0 - pin) * (1.0 / slip_var)
        q_diag[k] = 1.0 / max(I_rob, 1.0 / slip_var)

    return np.diag(q_diag)


def _fuse_fb_smooth_chain(
    mu_fwd: np.ndarray,
    L_fwd: np.ndarray,
    mu_bwd_pred: np.ndarray,
    L_bwd_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse forward posterior and backward predictive wrapped Gaussians on S^1."""
    M = len(mu_fwd)
    th_sm = np.zeros((M, 9), dtype=np.float64)
    sig_sm = np.zeros((M, 9), dtype=np.float64)
    I9_eps = 1e-4 * np.eye(9, dtype=np.float64)
    for m in range(M):
        Ls = L_fwd[m] + L_bwd_pred[m]
        L_inv = np.linalg.inv(Ls + I9_eps)
        if float(np.trace(L_fwd[m])) >= float(np.trace(L_bwd_pred[m])):
            base = mu_fwd[m]
            rhs = L_bwd_pred[m] @ wrap_rad(mu_bwd_pred[m] - base)
        else:
            base = mu_bwd_pred[m]
            rhs = L_fwd[m] @ wrap_rad(mu_fwd[m] - base)
        th_sm[m] = wrap_rad(base + L_inv @ rhs)
        P_m = np.linalg.inv(Ls + _I_SIGMA_REG)
        sig_sm[m] = np.sqrt(np.maximum(0.0, np.diag(P_m))) * RAD2DEG
    return th_sm, sig_sm


def _group_yaw_reset_chains(sub_spans: list[dict[str, Any]]) -> list[list[int]]:
    """Group contiguous sub-spans across pure yaw resets; hard-split on full/mounting/strap_shift."""
    chains: list[list[int]] = []
    for i, sp in enumerate(sub_spans):
        is_yaw_cont = (
            bool(chains)
            and (sp["reset_type"] == "yaw")
            and (sp["split_kind"] != "post_strap_shift")
            and (int(sp["s0"]) == int(sub_spans[chains[-1][-1]]["s1"]))
        )
        if is_yaw_cont:
            chains[-1].append(i)
        else:
            chains.append([i])
    return chains


def _recompute_obs_state_from_sigma(rec_s: dict[str, Any]) -> np.ndarray:
    """Rebuild discrete OBSERVED / BRIDGED / UNOBSERVABLE labels from updated sigma_smooth_deg."""
    t_g = rec_s["t_g"]
    M = len(t_g)
    obs_local = rec_s["obs_local"]
    sig_sm = rec_s["sigma_smooth_deg"]
    sit_g = rec_s["sit_frac_g"]
    lie_g = rec_s["lie_frac_g"]
    kneel_g = rec_s["kneel_frac_g"]
    obs_state = np.full((M, 9), "UNOBSERVABLE", dtype=object)
    for k in range(9):
        obs_idx = np.where(obs_local[:, k])[0]
        if len(obs_idx) == 0:
            continue
        for m in range(M):
            if obs_local[m, k]:
                obs_state[m, k] = "OBSERVED"
            else:
                d_sec = float(np.min(np.abs(t_g[obs_idx] - t_g[m])))
                if d_sec <= 10.0 and sig_sm[m, k] <= 6.0 and sit_g[m] < 0.45 and lie_g[m] < 0.25 and kneel_g[m] < 0.45:
                    obs_state[m, k] = "BRIDGED"
                else:
                    obs_state[m, k] = "UNOBSERVABLE"
    return obs_state


def _smooth_yaw_reset_chain(
    chain_spans: list[dict[str, Any]],
    sess: dict[str, Any],
) -> None:
    """Run Variant B continuous circular S^1 FB smoothing across pure yaw resets in-place."""
    S = len(chain_spans)
    if S < 2:
        return

    t_glob = sess["t"]
    psi_arr = sess["psi"]
    L_arr = sess["L_mount"]

    seg_data: list[dict[str, Any]] = []
    for sp in chain_spans:
        rec = sp["rec"]
        s0 = int(sp["s0"])
        seg_data.append({
            "t_g": rec["t_g"],
            "t_glob_g": float(t_glob[s0]) + rec["t_g"],
            "theta_loc": rec["theta_loc_rad"],
            "L_loc": rec["L_loc"],
            "win_act": rec["win_active"],
            "Q_adapt": rec["Q_adapt"],
        })

    delta_hw_list: list[np.ndarray] = []
    l_diff_list: list[np.ndarray] = []
    for r in range(S - 1):
        b_pre = int(chain_spans[r]["s1"]) - 1
        b_post = int(chain_spans[r + 1]["s0"])
        delta_hw_list.append(wrap_rad(psi_arr[b_post] - psi_arr[b_pre]))
        l_diff_list.append(np.array(
            [float(geodesic_deg(L_arr[b_pre, k], L_arr[b_post, k])) for k in range(9)],
            dtype=np.float64,
        ))

    first_is_reset = (
        chain_spans[0]["reset_type"] in ("mounting", "full")
        and chain_spans[0]["split_kind"] != "post_strap_shift"
    )
    L_first_prior = _I_RESET_PRIOR if first_is_reset else _I_WEAK_START

    def _run_unified_fb(Q_robs: list[np.ndarray], use_reset_prior: bool):
        mu_f_all: list[np.ndarray] = []
        L_f_all: list[np.ndarray] = []
        L_rst_use = _I_RESET_PRIOR if use_reset_prior else np.zeros((9, 9), dtype=np.float64)
        L_s0_use = L_first_prior if use_reset_prior else np.zeros((9, 9), dtype=np.float64)

        for s in range(S):
            so = seg_data[s]
            M = len(so["t_g"])
            Qa = so["Q_adapt"]
            mu_f = np.zeros((M, 9), dtype=np.float64)
            L_f = np.zeros((M, 9, 9), dtype=np.float64)

            if s == 0:
                cur_mu = np.zeros(9, dtype=np.float64)
                cur_L = L_s0_use.copy()
            else:
                r = s - 1
                mu_pre = wrap_rad(mu_f_all[s - 1][-1] - delta_hw_list[r])
                L_pre = _woodbury_info_predict(L_f_all[s - 1][-1], Q_robs[r])
                cur_mu, cur_L = _assimilate_info_linear(mu_pre, L_pre, np.zeros(9, dtype=np.float64), L_rst_use)

            for m in range(M):
                if m > 0:
                    cur_L = _woodbury_info_predict(cur_L, Qa[m - 1])
                if so["win_act"][m]:
                    cur_mu, cur_L = _assimilate_info_linear(cur_mu, cur_L, so["theta_loc"][m], so["L_loc"][m])
                mu_f[m] = cur_mu
                L_f[m] = cur_L

            mu_f_all.append(mu_f)
            L_f_all.append(L_f)

        mu_b_all: list[np.ndarray] = [np.empty(0)] * S
        L_b_all: list[np.ndarray] = [np.empty(0)] * S
        mu_bp_all: list[np.ndarray] = [np.empty(0)] * S
        L_bp_all: list[np.ndarray] = [np.empty(0)] * S
        post_pure_at_reset: list[tuple[np.ndarray, np.ndarray]] = [(np.empty(0), np.empty(0))] * (S - 1)

        for s in range(S - 1, -1, -1):
            so = seg_data[s]
            M = len(so["t_g"])
            Qa = so["Q_adapt"]
            mu_b = np.zeros((M, 9), dtype=np.float64)
            L_b = np.zeros((M, 9, 9), dtype=np.float64)
            mu_bp = np.zeros((M, 9), dtype=np.float64)
            L_bp = np.zeros((M, 9, 9), dtype=np.float64)

            if s == S - 1:
                cur_mu = np.zeros(9, dtype=np.float64)
                cur_L = np.zeros((9, 9), dtype=np.float64)
            else:
                r = s
                nxt_mu_wp, nxt_L_wp = _assimilate_info_linear(
                    mu_b_all[s + 1][0], L_b_all[s + 1][0], np.zeros(9, dtype=np.float64), L_rst_use
                )
                cur_mu = wrap_rad(nxt_mu_wp + delta_hw_list[r])
                cur_L = _woodbury_info_predict(nxt_L_wp, Q_robs[r])

            for m in range(M - 1, -1, -1):
                if m < M - 1:
                    cur_L = _woodbury_info_predict(cur_L, Qa[m])
                mu_bp[m] = cur_mu
                L_bp[m] = cur_L
                if so["win_act"][m]:
                    cur_mu, cur_L = _assimilate_info_linear(cur_mu, cur_L, so["theta_loc"][m], so["L_loc"][m])
                mu_b[m] = cur_mu
                L_b[m] = cur_L

            mu_b_all[s] = mu_b
            L_b_all[s] = L_b
            mu_bp_all[s] = mu_bp
            L_bp_all[s] = L_bp
            if s > 0:
                post_pure_at_reset[s - 1] = (mu_b[0].copy(), L_b[0].copy())

        return mu_f_all, L_f_all, mu_bp_all, L_bp_all, post_pure_at_reset

    # Initial Q_rob from disjoint independent pure-kinematic segment ends
    Q_init_zero = [np.eye(9, dtype=np.float64) * ((_YAW_CONT_SLIP_SIGMA_DEG * DEG2RAD) ** 2) for _ in range(S - 1)]
    mu_fk0, L_fk0, _, _, post_kin0 = _run_unified_fb(Q_init_zero, use_reset_prior=False)
    Q_rob_1: list[np.ndarray] = []
    for r in range(S - 1):
        dt_gap = float(seg_data[r + 1]["t_glob_g"][0] - seg_data[r]["t_glob_g"][-1])
        act_b = bool(seg_data[r]["win_act"][-1] or seg_data[r + 1]["win_act"][0])
        Q_rob_1.append(_compute_robust_continuity_Q(
            mu_fk0[r][-1], L_fk0[r][-1],
            post_kin0[r][0], post_kin0[r][1],
            delta_hw_list[r], dt_gap, act_b, l_diff_list[r],
        ))

    # Pass 2 chained pure-kinematic Q_rob refinement across multi-reset sessions
    mu_fk1, L_fk1, _, _, post_kin1 = _run_unified_fb(Q_rob_1, use_reset_prior=False)
    Q_rob_2: list[np.ndarray] = []
    for r in range(S - 1):
        dt_gap = float(seg_data[r + 1]["t_glob_g"][0] - seg_data[r]["t_glob_g"][-1])
        act_b = bool(seg_data[r]["win_act"][-1] or seg_data[r + 1]["win_act"][0])
        Q_rob_2.append(_compute_robust_continuity_Q(
            mu_fk1[r][-1], L_fk1[r][-1],
            post_kin1[r][0], post_kin1[r][1],
            delta_hw_list[r], dt_gap, act_b, l_diff_list[r],
        ))

    mu_f_all, L_f_all, mu_bp_all, L_bp_all, _ = _run_unified_fb(Q_rob_2, use_reset_prior=True)
    for s, sp in enumerate(chain_spans):
        th_sm, sig_sm = _fuse_fb_smooth_chain(mu_f_all[s], L_f_all[s], mu_bp_all[s], L_bp_all[s])
        sp["rec"]["theta_smooth_deg"] = wrap_deg(th_sm * RAD2DEG)
        sp["rec"]["sigma_smooth_deg"] = sig_sm
        sp["rec"]["obs_state"] = _recompute_obs_state_from_sigma(sp["rec"])


# ---------------------------------------------------------------------------
# Reference v3 Fix B: Per-Reset-Span 6-DOF VR Controller Arm Yaw Closure
# ---------------------------------------------------------------------------

def _eval_arm_sphere_grid(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    l_ua: float,
    d_nom: float,
    phis_grid: np.ndarray,
    cos_g: np.ndarray,
    sin_g: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Vectorized forearm-sphere closure evaluation over world-yaw angles `phis_grid`."""
    dist_g = np.sqrt(
        np.maximum(1e-12, C[:, None] - (2.0 * l_ua) * (A[:, None] * cos_g[None, :] + B[:, None] * sin_g[None, :]))
    )
    abs_r_g = np.abs(dist_g - d_nom)
    rms_g = np.sqrt(np.mean(np.minimum(0.20, abs_r_g) ** 2, axis=0))
    gi = int(np.argmin(rms_g))
    coarse_phi = float(phis_grid[gi])
    worst_rms = float(np.max(rms_g))
    p50_rms = float(np.median(rms_g))

    # Fine 0.5 deg refinement around coarse_phi
    fine_phis = wrap_rad(coarse_phi + np.radians(np.arange(-4.0, 4.01, 0.5)))
    cf, sf = np.cos(fine_phis), np.sin(fine_phis)
    dist_f = np.sqrt(
        np.maximum(1e-12, C[:, None] - (2.0 * l_ua) * (A[:, None] * cf[None, :] + B[:, None] * sf[None, :]))
    )
    abs_r_f = np.abs(dist_f - d_nom)
    rms_f = np.sqrt(np.mean(np.minimum(0.20, abs_r_f) ** 2, axis=0))
    fi = int(np.argmin(rms_f))
    best_phi = float(fine_phis[fi])
    best_rms = float(rms_f[fi])
    inlier_frac = float(np.mean(abs_r_f[:, fi] <= 0.09))
    med_dist = float(np.median(dist_f[:, fi]))

    # Unimodality check against symmetric mirror ambiguity (>= 35 deg away)
    far_mask = np.abs(wrap_deg(np.degrees(phis_grid - best_phi))) >= 35.0
    far_gap = float(np.min(rms_g[far_mask]) - best_rms) if np.any(far_mask) else 0.0

    # Local curvature at +-10 deg for physically grounded uncertainty sigma
    pm_phis = np.array([wrap_rad(best_phi - math.radians(10.0)), wrap_rad(best_phi + math.radians(10.0))])
    cp_m, sp_m = np.cos(pm_phis), np.sin(pm_phis)
    dist_pm = np.sqrt(
        np.maximum(1e-12, C[:, None] - (2.0 * l_ua) * (A[:, None] * cp_m[None, :] + B[:, None] * sp_m[None, :]))
    )
    rms_pm = np.sqrt(np.mean(np.minimum(0.20, np.abs(dist_pm - d_nom)) ** 2, axis=0))
    d_curv = max(0.002, 0.5 * float(rms_pm[0] + rms_pm[1]) - best_rms)

    return best_phi, best_rms, worst_rms - best_rms, p50_rms - best_rms, inlier_frac, med_dist, far_gap, d_curv


def _smooth_1d_arm_chain(
    seg_obs_list: list[dict[str, Any]],
    delta_hw_list: list[float],
    l_diff_list: list[float],
    first_is_reset: bool,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run exact 1D circular S^1 continuous robust FB smoother for one upper-arm across a yaw-reset chain."""
    S = len(seg_obs_list)
    L_rst = 1.0 / ((float(WIDE_RESET_PRIOR_SIGMA_DEG[7]) * DEG2RAD) ** 2)
    L_weak = 1.0 / ((120.0 * DEG2RAD) ** 2)
    L_s0 = L_rst if first_is_reset else L_weak
    L_sig_reg = 1.0 / ((90.0 * DEG2RAD) ** 2)
    c_rad = _YAW_CONT_CAUCHY_SCALE_DEG * DEG2RAD
    slip_var = (_YAW_CONT_SLIP_SIGMA_DEG * DEG2RAD) ** 2

    def _s1_assimilate(mu_a: float, la: float, mu_b: float, lb: float) -> tuple[float, float]:
        lp = la + lb
        if lb < 1e-12:
            return mu_a, lp
        if la >= lb:
            return float(wrap_rad(mu_a + (lb / max(lp, 1e-12)) * float(wrap_rad(mu_b - mu_a)))), lp
        return float(wrap_rad(mu_b + (la / max(lp, 1e-12)) * float(wrap_rad(mu_a - mu_b)))), lp

    def _s1_pred(la: float, qv: float) -> float:
        if la < 1e-12:
            return 0.0
        return la / (1.0 + qv * la)

    def _q_rob_1d(mu_pre: float, l_pre: float, mu_post: float, l_post: float, dhw: float, dt_g: float, act: bool, ld: float) -> float:
        if ld >= 5.0:
            return slip_var
        qv = _YAW_Q_ACT_VAR if act else _YAW_Q_DEAD_VAR
        q_in = (_YAW_CONT_SIGMA_DEG * DEG2RAD) ** 2 + qv * min(300.0, max(0.0, dt_g))
        if l_pre < 10.0 or l_post < 10.0:
            return q_in
        ek = float(wrap_rad(float(wrap_rad(mu_pre - dhw)) - mu_post))
        v_comb = (1.0 / l_pre) + (1.0 / l_post) + q_in
        z_k = abs(ek) / math.sqrt(max(v_comb, 1e-12))
        u = ek / c_rad
        wc = 1.0 / (1.0 + u * u)
        log_odds = (
            math.log(_YAW_CONT_P_SLIP / (1.0 - _YAW_CONT_P_SLIP))
            + 0.5 * math.log(v_comb / (v_comb + slip_var))
            + 0.5 * (ek * ek) * (1.0 / v_comb - 1.0 / (v_comb + slip_var))
        )
        pin = 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, log_odds))))
        w_eff = (wc * wc) if z_k > 2.2 else wc
        I_rob = pin * (w_eff / q_in) + (1.0 - pin) * (1.0 / slip_var)
        return 1.0 / max(I_rob, 1.0 / slip_var)

    def _run_fb_1d(L_obs_use: list[np.ndarray], q_robs: list[float], use_prior: bool):
        mf_all, lf_all = [], []
        lr_u = L_rst if use_prior else 0.0
        ls0_u = L_s0 if use_prior else 0.0
        for s in range(S):
            so = seg_obs_list[s]
            t_g = so["t_g"]
            th_o = so["th_obs"]
            l_o = L_obs_use[s]
            M = len(t_g)
            mf = np.zeros(M, dtype=np.float64)
            lf = np.zeros(M, dtype=np.float64)
            if s == 0:
                cm, cl = 0.0, ls0_u
            else:
                r = s - 1
                m_pre = float(wrap_rad(mf_all[s - 1][-1] - delta_hw_list[r]))
                l_pre = _s1_pred(lf_all[s - 1][-1], q_robs[r])
                cm, cl = _s1_assimilate(m_pre, l_pre, 0.0, lr_u)
            for m in range(M):
                if m > 0:
                    dt_m = float(t_g[m] - t_g[m - 1])
                    qv = _YAW_Q_ACT_VAR if (l_o[m - 1] > 0.0 or l_o[m] > 0.0) else _YAW_Q_DEAD_VAR
                    cl = _s1_pred(cl, qv * dt_m)
                if l_o[m] > 0.0:
                    cm, cl = _s1_assimilate(cm, cl, float(th_o[m]), float(l_o[m]))
                mf[m] = cm
                lf[m] = cl
            mf_all.append(mf)
            lf_all.append(lf)

        mb_all: list[np.ndarray] = [np.empty(0)] * S
        lb_all: list[np.ndarray] = [np.empty(0)] * S
        mbp_all: list[np.ndarray] = [np.empty(0)] * S
        lbp_all: list[np.ndarray] = [np.empty(0)] * S
        for s in range(S - 1, -1, -1):
            so = seg_obs_list[s]
            t_g = so["t_g"]
            th_o = so["th_obs"]
            l_o = L_obs_use[s]
            M = len(t_g)
            mb = np.zeros(M, dtype=np.float64)
            lb = np.zeros(M, dtype=np.float64)
            mbp = np.zeros(M, dtype=np.float64)
            lbp = np.zeros(M, dtype=np.float64)
            if s == S - 1:
                cm, cl = 0.0, 0.0
            else:
                r = s
                nm, nl = _s1_assimilate(float(mb_all[s + 1][0]), float(lb_all[s + 1][0]), 0.0, lr_u)
                cm = float(wrap_rad(nm + delta_hw_list[r]))
                cl = _s1_pred(nl, q_robs[r])
            for m in range(M - 1, -1, -1):
                if m < M - 1:
                    dt_m = float(t_g[m + 1] - t_g[m])
                    qv = _YAW_Q_ACT_VAR if (l_o[m] > 0.0 or l_o[m + 1] > 0.0) else _YAW_Q_DEAD_VAR
                    cl = _s1_pred(cl, qv * dt_m)
                mbp[m] = cm
                lbp[m] = cl
                if l_o[m] > 0.0:
                    cm, cl = _s1_assimilate(cm, cl, float(th_o[m]), float(l_o[m]))
                mb[m] = cm
                lb[m] = cl
            mb_all[s] = mb
            lb_all[s] = lb
            mbp_all[s] = mbp
            lbp_all[s] = lbp
        return mf_all, lf_all, mb_all, lb_all, mbp_all, lbp_all

    def _fuse_1d(mf_all, lf_all, mbp_all, lbp_all):
        out_th, out_sig = [], []
        for s in range(S):
            M = len(mf_all[s])
            th_s = np.zeros(M, dtype=np.float64)
            sig_s = np.zeros(M, dtype=np.float64)
            for m in range(M):
                cm, cl = _s1_assimilate(float(mf_all[s][m]), float(lf_all[s][m]), float(mbp_all[s][m]), float(lbp_all[s][m]))
                th_s[m] = cm
                sig_s[m] = (1.0 / math.sqrt(max(cl + L_sig_reg, 1e-12))) * RAD2DEG
            out_th.append(th_s)
            out_sig.append(sig_s)
        return out_th, out_sig

    L_raw = [so["L_obs"].copy() for so in seg_obs_list]
    q_robs = [slip_var for _ in range(S - 1)]
    if S >= 2:
        mf0, lf0, mb0, lb0, _, _ = _run_fb_1d(L_raw, q_robs, use_prior=False)
        q_robs = [
            _q_rob_1d(
                float(mf0[r][-1]), float(lf0[r][-1]),
                float(mb0[r + 1][0]), float(lb0[r + 1][0]),
                delta_hw_list[r],
                float(seg_obs_list[r + 1]["t_glob_g"][0] - seg_obs_list[r]["t_glob_g"][-1]),
                bool(L_raw[r][-1] > 0.0 or L_raw[r + 1][0] > 0.0),
                l_diff_list[r],
            )
            for r in range(S - 1)
        ]

    # Pass 1 smooth + Cauchy IRLS outlier damping against momentary controller tracking glitches
    mf1, lf1, _, _, mbp1, lbp1 = _run_fb_1d(L_raw, q_robs, use_prior=True)
    th1_list, _ = _fuse_1d(mf1, lf1, mbp1, lbp1)
    L_rob = []
    for s in range(S):
        res_s = wrap_rad(seg_obs_list[s]["th_obs"] - th1_list[s])
        wc_s = 1.0 / (1.0 + (res_s / (15.0 * DEG2RAD)) ** 2)
        L_rob.append(L_raw[s] * wc_s)

    if S >= 2:
        mfk, lfk, mbk, lbk, _, _ = _run_fb_1d(L_rob, q_robs, use_prior=False)
        q_robs = [
            _q_rob_1d(
                float(mfk[r][-1]), float(lfk[r][-1]),
                float(mbk[r + 1][0]), float(lbk[r + 1][0]),
                delta_hw_list[r],
                float(seg_obs_list[r + 1]["t_glob_g"][0] - seg_obs_list[r]["t_glob_g"][-1]),
                bool(L_rob[r][-1] > 0.0 or L_rob[r + 1][0] > 0.0),
                l_diff_list[r],
            )
            for r in range(S - 1)
        ]

    mf2, lf2, _, _, mbp2, lbp2 = _run_fb_1d(L_rob, q_robs, use_prior=True)
    th2_list, sig2_list = _fuse_1d(mf2, lf2, mbp2, lbp2)
    return [(th2_list[s], sig2_list[s], seg_obs_list[s]["obs_local"]) for s in range(S)]


def _solve_arm_controller_yaw_chains(
    sess: dict[str, Any],
    sub_spans: list[dict[str, Any]],
    chains: list[list[int]],
    R_aligned: np.ndarray,
    aw_aligned: np.ndarray,
    yaw_drift_deg: np.ndarray,
    sigma_yaw_deg: np.ndarray,
    obs_yaw: np.ndarray,
    u_hat_arr: np.ndarray,
    post_is_upright: np.ndarray,
    post_is_sit: np.ndarray,
    post_is_kneel: np.ndarray,
    post_is_lie: np.ndarray,
) -> None:
    """Fix B: Solve per-reset-span 6-DOF VR controller arm closure (including rc=0) with existing guards."""
    slot_present = sess["slot_present"]
    nat_conn_all = sess["raw"]["native_connected"]
    nat_pos_all = sess["raw"]["native_pos"]
    if not np.any(slot_present[7:9]) or not np.any(nat_conn_all[:, 1:3]):
        return

    t_all = sess["t"]
    dt_all = sess["dt"]
    ph_all = sess["ph"]
    rh_all = sess["rh"]
    fresh_raw = sess["fresh_raw"]
    bad_global = sess["bad_global"]
    pause_all = sess["raw"]["pause_tracking"].astype(bool)
    dead_post_all = post_is_sit | post_is_kneel | post_is_lie
    bo = sess["bo"]

    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    l_ua = bo["upperArmLength"]
    l_la = bo["lowerArmLength"]
    d_ctrl = l_la + 0.11
    min_vd, max_vd = l_la - 0.06, l_la + 0.18
    max_neck_reach = max(1.45, ws + sd + l_ua + l_la + 0.40)

    tau4 = 1.0 / (2.0 * math.pi * 4.0)
    z_but = 0.7071067811865476
    phis_grid = np.radians(np.arange(-180.0, 180.0, 4.0))
    cos_g = np.cos(phis_grid)
    sin_g = np.sin(phis_grid)
    win_s = 12.0
    half_w = 0.5 * win_s
    step_eval_s = 2.0
    overlap_div = win_s / step_eval_s

    for arm_i, arm_k, nc_i, sgn, e_arm in ((0, 7, 1, -1.0, 6), (1, 8, 2, +1.0, 7)):
        if not slot_present[arm_k] or not np.any(nat_conn_all[:, nc_i]):
            continue

        for chain_idxs in chains:
            chain_sps = [sub_spans[idx] for idx in chain_idxs]
            S = len(chain_sps)
            seg_obs_list: list[dict[str, Any]] = []
            any_obs_in_chain = False

            for sp in chain_sps:
                s0, s1 = int(sp["s0"]), int(sp["s1"])
                t_g = sp["rec"]["t_g"]
                M = len(t_g)
                th_obs = np.zeros(M, dtype=np.float64)
                L_obs = np.zeros(M, dtype=np.float64)
                obs_loc = np.zeros(M, dtype=bool)
                n_sub = s1 - s0
                t_sub = t_all[s0:s1] - t_all[s0]

                if n_sub >= 50 and np.any(nat_conn_all[s0:s1, nc_i]):
                    ph4 = zp_filtfilt_exact(ph_all[s0:s1], t_sub, tau4, z_but, gap_reset_s=0.15)
                    rh4 = project_so3(
                        zp_filtfilt_exact(rh_all[s0:s1].reshape(n_sub, 9), t_sub, tau4, z_but, gap_reset_s=0.15).reshape(n_sub, 3, 3)
                    )
                    R_ch4 = project_so3(
                        zp_filtfilt_exact(R_aligned[s0:s1, 2].reshape(n_sub, 9), t_sub, tau4, z_but, gap_reset_s=0.15).reshape(n_sub, 3, 3)
                    )
                    p_nk = ph4 + bo["headShift"] * rh4[:, :, 2] - bo["neckLength"] * rh4[:, :, 1]

                    hand_pos = nat_pos_all[s0:s1, nc_i].astype(np.float64)
                    fin_h = np.all(np.isfinite(hand_pos), axis=-1)
                    d_neck = np.linalg.norm(hand_pos - p_nk, axis=-1)
                    ok_h = (
                        nat_conn_all[s0:s1, nc_i].astype(bool)
                        & (~bad_global[s0:s1])
                        & (~pause_all[s0:s1])
                        & (~dead_post_all[s0:s1])
                        & fresh_raw[s0:s1, arm_k]
                        & fresh_raw[s0:s1, 2]
                        & fin_h
                        & (np.linalg.norm(hand_pos, axis=-1) > 1e-4)
                        & (d_neck <= max_neck_reach)
                    )
                    idx_h = np.where(ok_h)[0]
                    if len(idx_h) >= 35:
                        t_h = t_sub[idx_h]
                        p_hf = zp_filtfilt_exact(hand_pos[idx_h], t_h, tau4, z_but, gap_reset_s=0.15)
                        p_sh = p_nk[idx_h] + np.einsum("fij,j->fi", R_ch4[idx_h], [sgn * ws, -sd, 0.0])
                        R_ua = project_so3(
                            zp_filtfilt_exact(
                                sess["R_meas_0"][s0:s1, arm_k][idx_h].reshape(-1, 9), t_h, tau4, z_but, gap_reset_s=0.15
                            ).reshape(-1, 3, 3)
                        )
                        arm_tilt = np.degrees(np.arccos(np.clip(R_ua[:, 1, 1], -1.0, 1.0)))
                        tilt_p92 = float(np.percentile(arm_tilt, 92))
                        hp_std = float(np.sqrt(np.mean(np.sum((p_hf - np.mean(p_hf, axis=0)) ** 2, axis=-1))))
                        h_rel = p_hf - p_sh
                        rel_std = float(np.sqrt(np.mean(np.sum((h_rel - np.mean(h_rel, axis=0)) ** 2, axis=-1))))

                        if tilt_p92 >= 14.0 and hp_std >= 0.05 and rel_std >= 0.05:
                            u_arm = -R_ua[:, :, 1]
                            A_all = h_rel[:, 0] * u_arm[:, 0] + h_rel[:, 2] * u_arm[:, 2]
                            B_all = h_rel[:, 0] * u_arm[:, 2] - h_rel[:, 2] * u_arm[:, 0]
                            C_all = np.sum(h_rel * h_rel, axis=-1) + (l_ua * l_ua) - (2.0 * l_ua) * (h_rel[:, 1] * u_arm[:, 1])

                            # Select forearm vs controller grip length d_nom once per span (matching _estimate_arm_mount_epoch phi=0 guard)
                            stride_s = max(1, len(idx_h) // 1200)
                            sl_s = slice(None, None, stride_s)
                            dist_0 = np.sqrt(np.maximum(1e-12, C_all[sl_s] - (2.0 * l_ua) * A_all[sl_s]))
                            rms_l0 = float(np.sqrt(np.mean(np.minimum(0.20, np.abs(dist_0 - l_la)) ** 2)))
                            rms_c0 = float(np.sqrt(np.mean(np.minimum(0.20, np.abs(dist_0 - d_ctrl)) ** 2)))
                            ev_c = _eval_arm_sphere_grid(A_all[sl_s], B_all[sl_s], C_all[sl_s], l_ua, d_ctrl, phis_grid, cos_g, sin_g)
                            if rms_c0 <= 0.075 and rms_c0 < rms_l0 - 0.005:
                                d_nom = d_ctrl
                                ev_span = ev_c
                            else:
                                ev_l = _eval_arm_sphere_grid(A_all[sl_s], B_all[sl_s], C_all[sl_s], l_ua, l_la, phis_grid, cos_g, sin_g)
                                c_ok = (min_vd <= ev_c[5] <= max_vd)
                                l_ok = (min_vd <= ev_l[5] <= max_vd)
                                if c_ok and ((not l_ok) or (ev_c[1] <= ev_l[1] + 0.008)):
                                    d_nom = d_ctrl
                                    ev_span = ev_c
                                else:
                                    d_nom = l_la
                                    ev_span = ev_l

                            # Per-window sliding sphere-closure observations (step ~ 2.0 s on t_g)
                            step_m = max(1, int(round(step_eval_s / max(float(t_g[1] - t_g[0]) if M > 1 else 0.5, 0.1))))
                            n_win_pass = 0
                            for m in range(0, M, step_m):
                                tc = float(t_g[m])
                                w0 = int(np.searchsorted(t_h, tc - half_w, side="left"))
                                w1 = int(np.searchsorted(t_h, tc + half_w, side="right"))
                                if w1 - w0 < 25:
                                    continue
                                if float(t_h[w1 - 1] - t_h[w0]) < 1.50:
                                    continue
                                if float(np.percentile(arm_tilt[w0:w1], 85)) < 14.0:
                                    continue
                                p_hw = p_hf[w0:w1]
                                h_rw = h_rel[w0:w1]
                                if float(np.sqrt(np.mean(np.sum((p_hw - np.mean(p_hw, axis=0)) ** 2, axis=-1)))) < 0.04:
                                    continue
                                if float(np.sqrt(np.mean(np.sum((h_rw - np.mean(h_rw, axis=0)) ** 2, axis=-1)))) < 0.04:
                                    continue

                                st_w = max(1, (w1 - w0) // 90)
                                sl_w = slice(w0, w1, st_w)
                                phi_w, rms_w, c_ext, c_p50, inl_w, med_w, far_gap, d_curv = _eval_arm_sphere_grid(
                                    A_all[sl_w], B_all[sl_w], C_all[sl_w], l_ua, d_nom, phis_grid, cos_g, sin_g
                                )
                                if (
                                    rms_w <= 0.065
                                    and inl_w >= 0.55
                                    and (min_vd <= med_w <= max_vd)
                                    and c_ext >= 0.025
                                    and c_p50 >= 0.012
                                    and far_gap >= 0.006
                                ):
                                    sig_w_deg = float(np.clip(3.0 * math.sqrt(max(rms_w, 0.015) / d_curv), 4.0, 15.0))
                                    var_w = ((sig_w_deg * DEG2RAD) ** 2) * overlap_div
                                    th_obs[m] = phi_w
                                    L_obs[m] = 1.0 / var_w
                                    obs_loc[m] = True
                                    n_win_pass += 1

                            # Fallback to span-level sphere closure if slow motion only closes across the full span
                            if n_win_pass == 0 and float(t_h[-1] - t_h[0]) >= 3.0:
                                phi_sp, rms_sp, c_ext_sp, c_p50_sp, inl_sp, med_sp, far_gap_sp, d_curv_sp = ev_span
                                if (
                                    int(round(inl_sp * len(idx_h))) >= 35
                                    and inl_sp >= 0.50
                                    and (min_vd <= med_sp <= max_vd)
                                    and rms_sp <= 0.065
                                    and c_ext_sp >= 0.025
                                    and c_p50_sp >= 0.012
                                    and far_gap_sp >= 0.006
                                ):
                                    act_t = t_h[arm_tilt >= 14.0]
                                    if len(act_t) >= 10:
                                        m_act = np.unique(np.clip(np.searchsorted(t_g, act_t, side="left"), 0, M - 1))
                                        sig_sp_deg = float(np.clip(3.5 * math.sqrt(max(rms_sp, 0.015) / d_curv_sp), 5.0, 15.0))
                                        # Split span-level info across active grid indices so total span precision matches sig_sp_deg
                                        l_per_m = (1.0 / ((sig_sp_deg * DEG2RAD) ** 2)) / max(1, len(m_act))
                                        th_obs[m_act] = phi_sp
                                        L_obs[m_act] = l_per_m
                                        obs_loc[m_act] = True
                                        n_win_pass = len(m_act)

                            if n_win_pass > 0:
                                any_obs_in_chain = True

                seg_obs_list.append({
                    "t_g": t_g,
                    "t_glob_g": float(t_all[s0]) + t_g,
                    "th_obs": th_obs,
                    "L_obs": L_obs,
                    "obs_local": obs_loc,
                })

            if not any_obs_in_chain:
                continue

            delta_hw_arm: list[float] = []
            l_diff_arm: list[float] = []
            for r in range(S - 1):
                b_pre = int(chain_sps[r]["s1"]) - 1
                b_post = int(chain_sps[r + 1]["s0"])
                delta_hw_arm.append(float(wrap_rad(sess["psi"][b_post, arm_k] - sess["psi"][b_pre, arm_k])))
                l_diff_arm.append(float(geodesic_deg(sess["L_mount"][b_pre, arm_k], sess["L_mount"][b_post, arm_k])))

            first_is_reset = (
                chain_sps[0]["reset_type"] in ("mounting", "full")
                and chain_sps[0]["split_kind"] != "post_strap_shift"
            )
            sm_list = _smooth_1d_arm_chain(seg_obs_list, delta_hw_arm, l_diff_arm, first_is_reset)

            for s, sp in enumerate(chain_sps):
                s0, s1 = int(sp["s0"]), int(sp["s1"])
                t_g = sp["rec"]["t_g"]
                ts = sp["prep"]["t"]
                th_sm, sig_sm, obs_loc = sm_list[s]
                th_unw = np.unwrap(th_sm)
                th_full = wrap_rad(np.interp(ts, t_g, th_unw))
                sig_full = np.interp(ts, t_g, sig_sm)

                yaw_drift_deg[s0:s1, arm_k] = wrap_deg(th_full * RAD2DEG)
                sigma_yaw_deg[s0:s1, arm_k] = sig_full
                Ra_y = rot_y_mat(th_full)
                R_aligned[s0:s1, arm_k] = np.einsum("fij,fjk->fik", Ra_y, sess["R_meas_0"][s0:s1, arm_k])
                aw_aligned[s0:s1, arm_k] = np.einsum("fij,fj->fi", Ra_y, sess["a_w_0"][s0:s1, arm_k])

                # Map observed / bridged controller arm windows to continuous obs_yaw [0, 1]
                obs_idx = np.where(obs_loc)[0]
                if len(obs_idx) > 0:
                    M_g = len(t_g)
                    sit_g = sp["rec"]["sit_frac_g"]
                    lie_g = sp["rec"]["lie_frac_g"]
                    kneel_g = sp["rec"]["kneel_frac_g"]
                    is_obs_g = np.zeros(M_g, dtype=bool)
                    is_br_g = np.zeros(M_g, dtype=bool)
                    for m in range(M_g):
                        d_sec = float(np.min(np.abs(t_g[obs_idx] - t_g[m])))
                        if obs_loc[m] or (d_sec <= half_w and sig_sm[m] <= 8.0 and sit_g[m] < 0.45 and lie_g[m] < 0.25 and kneel_g[m] < 0.45):
                            is_obs_g[m] = True
                        elif d_sec <= 15.0 and sig_sm[m] <= 9.0 and sit_g[m] < 0.45 and lie_g[m] < 0.25 and kneel_g[m] < 0.45:
                            is_br_g[m] = True
                    m_g = np.clip(np.searchsorted(t_g, ts, side="left"), 0, M_g - 1)
                    m_prev = np.maximum(0, m_g - 1)
                    m_near = np.where(np.abs(ts - t_g[m_prev]) < np.abs(ts - t_g[m_g]), m_prev, m_g)
                    snr_obs = np.clip(1.0 - (sig_full / 14.0) ** 2, 0.55, 1.0)
                    snr_br = np.clip(0.80 * (1.0 - sig_full / 12.0), 0.30, 0.78)
                    oy = np.where(is_obs_g[m_near], snr_obs, np.where(is_br_g[m_near], snr_br, 0.0))
                    oy *= fresh_raw[s0:s1, arm_k].astype(np.float64) * (~bad_global[s0:s1]).astype(np.float64)
                    oy = np.where(dead_post_all[s0:s1], 0.0, oy)
                    obs_yaw[s0:s1, arm_k] = oy

                # Re-solve drift-aligned CH->UA lever arm u_hat on aligned arm frames
                if s1 - s0 >= 50:
                    m_sp = post_is_upright[s0:s1] & (~bad_global[s0:s1]) & fresh_raw[s0:s1, 2] & fresh_raw[s0:s1, arm_k]
                    if int(np.sum(m_sp)) >= 25:
                        t_sp = t_all[s0:s1] - t_all[s0]
                        st_sp = np.concatenate([
                            aw_aligned[s0:s1, 2], aw_aligned[s0:s1, arm_k],
                            R_aligned[s0:s1, 2].reshape(-1, 9), R_aligned[s0:s1, arm_k].reshape(-1, 9),
                        ], axis=-1)
                        f_sp = zp_svf4(st_sp, t_sp, fc_hz=4.2, gap_reset_s=0.15)
                        a2_f, aa_f = f_sp[:, 0:3], f_sp[:, 3:6]
                        k2_f = central_d2_nonuniform(f_sp[:, 6:15].reshape(-1, 3, 3), t_sp, gap_reset_s=0.15)
                        ka_f = central_d2_nonuniform(f_sp[:, 15:24].reshape(-1, 3, 3), t_sp, gap_reset_s=0.15)
                        A_e = np.concatenate([k2_f[m_sp], -ka_f[m_sp]], axis=-1)
                        y_e = aa_f[m_sp] - a2_f[m_sp]
                        dt_e = dt_all[s0:s1][m_sp]
                        u_pr = np.concatenate(NOMINAL_EDGE_U[e_arm])
                        u_e = u_pr.copy()
                        lam_e = 20.0
                        I6_e = lam_e * np.eye(6, dtype=np.float64)
                        for _ in range(4):
                            res_e = y_e - np.einsum("mij,j->mi", A_e, u_e)
                            d_sc = 0.25 + 0.25 * np.sqrt(np.sum(y_e * y_e, axis=-1))
                            cw_e = dt_e / (1.0 + (np.sum(res_e * res_e, axis=-1) / (d_sc * d_sc)) ** 2)
                            G_e = np.einsum("m,mri,mrj->ij", cw_e, A_e, A_e) + I6_e
                            rhs_e = np.einsum("m,mri,mr->i", cw_e, A_e, y_e) + lam_e * u_pr
                            u_e = np.linalg.solve(G_e, rhs_e)
                        u_hat_arr[s0:s1, e_arm] = u_e[None, :]


# ---------------------------------------------------------------------------
# Full-Recording Unified Reconstructor (`reconstruct_reference`)
# ---------------------------------------------------------------------------

def reconstruct_reference(
    session_or_path: dict[str, Any] | str | Path,
    params: dict[str, float] | None = None,
    detect_strap_shifts: bool = True,
    use_meta_bo_strict: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Build the complete, self-consistent full-skeleton offline reference at native 160-200 Hz."""
    t_wall0 = time.perf_counter()
    sess = (
        session_or_path
        if isinstance(session_or_path, dict) and "R_meas_0" in session_or_path
        else load_calibrated_session(session_or_path, use_meta_bo_strict=use_meta_bo_strict)
    )
    p_use = dict(DEFAULT_DCS_PARAMS)
    if params is not None:
        p_use.update(params)

    n = int(sess["n"])
    t = sess["t"]
    t_abs = sess["t_abs"]
    dt = sess["dt"]
    ph = sess["ph"]
    rh = sess["rh"]
    bo = sess["bo"]
    slot_present = sess["slot_present"]
    mode_6t = sess["mode_6t"]
    fresh_raw = sess["fresh_raw"]
    bad_global = sess["bad_global"]

    # -----------------------------------------------------------------------
    # Pass 1 & Pass 2: Segment-wise 9x9 S^1 Yaw Smoother + Automatic Strap Splits
    # -----------------------------------------------------------------------
    sub_spans: list[dict[str, Any]] = []
    strap_shift_events: list[dict[str, Any]] = []
    all_slip_events: list[dict[str, Any]] = []
    all_bump_events: list[dict[str, Any]] = []

    for rcm in sess["rc_segments"]:
        s0, s1 = rcm["s0"], rcm["s1"]
        is_reset_anchor = rcm["reset_type"] in ("mounting", "full", "yaw")
        start_sig_rc = WIDE_RESET_PRIOR_SIGMA_DEG if is_reset_anchor else 120.0
        prep_rc = _build_prep_slice(sess, s0, s1)
        rec_rc = reconstruct_span(
            prep_rc,
            anchor_start=is_reset_anchor,
            use_cal_debias=False,
            start_prior_sigma_deg=start_sig_rc,
        )
        splits = (
            _detect_strap_shift_splits(prep_rc, rec_rc, slot_present, mode_6t)
            if detect_strap_shifts
            else []
        )

        if not splits:
            sub_spans.append({
                "s0": s0,
                "s1": s1,
                "rc": rcm["rc"],
                "reset_type": rcm["reset_type"],
                "mount_src": rcm["mount_src"],
                "split_kind": "rc_only",
                "prep": prep_rc,
                "rec": rec_rc,
            })
        else:
            cuts = [0] + [sp["frame_local"] for sp in splits] + [s1 - s0]
            for sp in splits:
                strap_shift_events.append({
                    "t_s": float(t[s0 + sp["frame_local"]]),
                    "rc": int(rcm["rc"]),
                    "kind": sp["kind"],
                    "score": sp["score"],
                })
            for j in range(len(cuts) - 1):
                a_loc, b_loc = cuts[j], cuts[j + 1]
                a_glob, b_glob = s0 + a_loc, s0 + b_loc
                if b_glob - a_glob < 30:
                    continue
                is_first_sub = (j == 0) and is_reset_anchor
                start_sig_sub = WIDE_RESET_PRIOR_SIGMA_DEG if is_first_sub else 120.0
                prep_sub = _build_prep_slice(sess, a_glob, b_glob)
                rec_sub = reconstruct_span(
                    prep_sub,
                    anchor_start=is_first_sub,
                    use_cal_debias=False,
                    start_prior_sigma_deg=start_sig_sub,
                )
                sub_spans.append({
                    "s0": a_glob,
                    "s1": b_glob,
                    "rc": rcm["rc"],
                    "reset_type": rcm["reset_type"] if j == 0 else "strap_shift",
                    "mount_src": rcm["mount_src"],
                    "split_kind": "rc_start" if j == 0 else "post_strap_shift",
                    "prep": prep_sub,
                    "rec": rec_sub,
                })

    # Fix A: Smooth contiguous pure-yaw-reset chains with wide per-part priors & robust Delta_hw continuity
    yaw_reset_chains = _group_yaw_reset_chains(sub_spans)
    for chain_idxs in yaw_reset_chains:
        if len(chain_idxs) >= 2:
            _smooth_yaw_reset_chain([sub_spans[idx] for idx in chain_idxs], sess)

    # Stitch sub-span yaw-corrected fields, u_hat(t), seg_id(t), and continuous obs_yaw / obs_strap
    R_aligned = np.zeros((n, 9, 3, 3), dtype=np.float64)
    aw_aligned = np.zeros((n, 9, 3), dtype=np.float64)
    u_hat_arr = np.zeros((n, 9, 6), dtype=np.float64)
    u_ch_arr = np.zeros((n, 3), dtype=np.float64)
    yaw_drift_deg = np.zeros((n, 9), dtype=np.float64)
    sigma_yaw_deg = np.full((n, 9), 45.0, dtype=np.float64)
    obs_yaw = np.zeros((n, 9), dtype=np.float64)
    obs_strap = np.zeros((n, 9), dtype=np.float64)
    seg_id = np.zeros(n, dtype=np.int32)
    segment_boundaries: list[dict[str, Any]] = []

    post_is_upright = np.zeros(n, dtype=bool)
    post_is_sit = np.zeros(n, dtype=bool)
    post_is_kneel = np.zeros(n, dtype=bool)
    post_is_lie = np.zeros(n, dtype=bool)
    global_stand_hmd_y = float(sess.get("global_stand_hmd_y", np.percentile(ph[:, 1], 95)))
    stand_hmd_y = global_stand_hmd_y

    for sub_i, sp in enumerate(sub_spans):
        s0, s1 = sp["s0"], sp["s1"]
        prep_s, rec_s = sp["prep"], sp["rec"]
        ts = prep_s["t"]
        t_g = rec_s["t_g"]
        seg_id[s0:s1] = sub_i

        # Interpolate smoothed yaw correction & uncertainty onto native frames
        th_unw = np.unwrap(rec_s["theta_smooth_deg"] * DEG2RAD, axis=0)
        th_full = wrap_rad(np.column_stack([np.interp(ts, t_g, th_unw[:, k]) for k in range(9)]))
        sig_full = np.column_stack([np.interp(ts, t_g, rec_s["sigma_smooth_deg"][:, k]) for k in range(9)])
        yaw_drift_deg[s0:s1] = wrap_deg(th_full * RAD2DEG)
        sigma_yaw_deg[s0:s1] = sig_full

        # Apply yaw correction to both R_meas and world acceleration consistently
        R_al = rot_y_mat(th_full)
        R_aligned[s0:s1] = np.einsum("nkij,nkjl->nkil", R_al, sess["R_meas_0"][s0:s1])
        aw_aligned[s0:s1] = np.einsum("nkij,nkj->nki", R_al, sess["a_w_0"][s0:s1])

        # Store piecewise u_hat per sub-span (never mixing before/after strap moves)
        for e in range(9):
            u_hat_arr[s0:s1, e] = rec_s["u_full"][e][None, :]
        # Derive chest->head vector consistent with u_hat[1] and proportions
        u_ch_arr[s0:s1] = np.array([
            -rec_s["u_full"][1][3],
            bo["upperChestLength"] + bo["chestLength"] - rec_s["u_full"][1][4],
            -rec_s["u_full"][1][5],
        ])[None, :]

        # Posture & propped-lying reclassification (floor-offset invariant drop = stand_y - ph_y)
        pst = rec_s["posture"]
        r_zp = prep_s["r_zp4"]
        hp_y = r_zp[:, 0, 1, 1]
        ch_y = r_zp[:, 2, 1, 1]
        tl_y = r_zp[:, 3, 1, 1]
        tr_y = r_zp[:, 4, 1, 1]
        sh_max = np.maximum(r_zp[:, 5, 1, 1], r_zp[:, 6, 1, 1])
        ref_sy = float(pst["stand_hmd_y"][0]) if np.any(pst["is_upright_obs"]) else global_stand_hmd_y
        drop_m = ref_sy - prep_s["ph"][:, 1]
        hmd_rel_g = prep_s["ph"][:, 1] / max(ref_sy, 0.8)
        propped_lie = (
            ((ch_y < 0.45) & (hmd_rel_g < 0.70))
            | ((drop_m >= 0.85) & (hp_y < 0.45) & ((tl_y < 0.50) | (tr_y < 0.50) | (sh_max < 0.55) | (ch_y < 0.88)))
        )
        lie_s = pst["is_lying"] | propped_lie
        sit_s = pst["is_sit_chair"] & (~lie_s)
        kneel_s = pst["is_kneel"] & (~lie_s)
        up_s = pst["is_upright_obs"] & (~lie_s)

        post_is_upright[s0:s1] = up_s
        post_is_sit[s0:s1] = sit_s
        post_is_kneel[s0:s1] = kneel_s
        post_is_lie[s0:s1] = lie_s
        if np.any(up_s):
            stand_hmd_y = float(pst["stand_hmd_y"][0])

        obs_st = rec_s["obs_state"]
        cal_arm_ok = rec_s["cal_edge_locked"][6:8]
        # Map discrete OBSERVED / BRIDGED / UNOBSERVABLE + sigma_yaw_deg into continuous [0, 1] SNR
        m_g = np.clip(np.searchsorted(t_g, ts, side="left"), 0, len(t_g) - 1)
        m_g_prev = np.maximum(0, m_g - 1)
        use_prev = (np.abs(ts - t_g[m_g_prev]) < np.abs(ts - t_g[m_g]))
        m_near = np.where(use_prev, m_g_prev, m_g)

        dead_post = sit_s | kneel_s | lie_s
        for k in range(9):
            if not slot_present[k]:
                continue
            if k in (7, 8) and not cal_arm_ok[k - 7]:
                continue
            st_k = obs_st[m_near, k]
            is_obs = st_k == "OBSERVED"
            is_br = st_k == "BRIDGED"
            snr_obs = np.clip(1.0 - (sig_full[:, k] / 12.0) ** 2, 0.55, 1.0)
            snr_br = np.clip(0.80 * (1.0 - sig_full[:, k] / 10.0), 0.30, 0.78)
            oy = np.where(is_obs, snr_obs, np.where(is_br, snr_br, 0.0))
            oy *= fresh_raw[s0:s1, k].astype(np.float64) * (~bad_global[s0:s1]).astype(np.float64)
            # Flag motionless sit/lie/kneel dead zones strictly 0.0
            oy = np.where(dead_post, 0.0, oy)
            obs_yaw[s0:s1, k] = oy

        # Strap observability SNR: edge minEig confidence * dynamic excitation * freshness * global gate
        adj_edges = {k: [e for e, p_e, c_e, _ in EDGES if (p_e == k or c_e == k) and (not mode_6t or e not in (0, 1, 6, 7)) and (mode_6t or e != 8)] for k in range(9)}
        u_eigs = rec_s["u_eigs"]
        k_norm = np.sqrt(np.sum(prep_s["k_f"] ** 2, axis=(-2, -1)))
        k_exc = _smoothstep_np((k_norm - 1.5) / 4.5)
        for k in range(9):
            if not slot_present[k] or not adj_edges[k]:
                continue
            eig_k = max(u_eigs[e] for e in adj_edges[k])
            q_u = min(1.0, eig_k / 40.0)
            obs_strap[s0:s1, k] = q_u * k_exc[:, k] * fresh_raw[s0:s1, k].astype(np.float64) * (~bad_global[s0:s1]).astype(np.float64)

        for ev in rec_s.get("slip_events", []):
            ev_copy = dict(ev)
            ev_copy["t_global_s"] = float(t[s0] + ev["t_s"])
            all_slip_events.append(ev_copy)
        for ev in rec_s.get("bump_events", []):
            ev_copy = dict(ev)
            ev_copy["t_global_s"] = float(t[s0] + ev["t_s"])
            all_bump_events.append(ev_copy)

        segment_boundaries.append({
            "sub_idx": sub_i,
            "s0": int(s0),
            "s1": int(s1),
            "t0_s": float(t[s0]),
            "t1_s": float(t[s1 - 1]),
            "rc": int(sp["rc"]),
            "reset_type": sp["reset_type"],
            "split_kind": sp["split_kind"],
            "mount_src": sp["mount_src"],
            "u_min_eig": {EDGES[e][3]: round(float(rec_s["u_eigs"][e]), 2) for e in range(9)},
        })

    # Fix B: Per-reset-span 6-DOF VR controller arm yaw closure (including rc=0)
    _solve_arm_controller_yaw_chains(
        sess,
        sub_spans,
        yaw_reset_chains,
        R_aligned,
        aw_aligned,
        yaw_drift_deg,
        sigma_yaw_deg,
        obs_yaw,
        u_hat_arr,
        post_is_upright,
        post_is_sit,
        post_is_kneel,
        post_is_lie,
    )

    # Re-mirror 6T WAIST after yaw alignment and keep absent arms synced cleanly to CHEST
    if mode_6t:
        R_aligned[:, 1] = R_aligned[:, 0]
        aw_aligned[:, 1] = aw_aligned[:, 0]
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            R_aligned[:, k_arm] = R_aligned[:, 2]
            aw_aligned[:, k_arm] = aw_aligned[:, 2]

    # Pre-mounting floor reference from upright standing/walking foot y for floor-invariant h_ratio
    up_foot_pre = post_is_upright & (~bad_global) & fresh_raw[:, 5] & fresh_raw[:, 6]
    y_floor_pre: float | None = None
    if int(np.sum(up_foot_pre)) >= 30:
        idx_uf = np.where(up_foot_pre)[0]
        if len(idx_uf) > 6000:
            idx_uf = idx_uf[::max(1, len(idx_uf) // 6000)]
        fk_pre = build_full_skeleton_fk(
            ph[idx_uf], rh[idx_uf], R_aligned[idx_uf], bo, u_hat_arr[idx_uf], r_spine=None
        )
        y_floor_pre = float(
            np.percentile(np.minimum(fk_pre["tail_pos"][:, 10, 1], fk_pre["tail_pos"][:, 11, 1]), 5)
        )

    # Non-causal clean-window mounting estimation + exact SO(3) & u_hat frame rotation (0.000 mm stretch)
    m_ref_deg, obs_mount_clean, mount_shift_events = _estimate_offline_mounting(
        sess,
        sub_spans,
        R_aligned,
        aw_aligned,
        post_is_sit,
        post_is_kneel,
        post_is_lie,
        obs_yaw,
        sigma_yaw_deg,
        stand_hmd_y,
        detect_strap_shifts=detect_strap_shifts,
        yaw_drift_deg=yaw_drift_deg,
        u_hat_arr=u_hat_arr,
        post_is_upright=post_is_upright,
        y_floor_m=y_floor_pre,
    )
    if mount_shift_events:
        strap_shift_events.extend(mount_shift_events)
        strap_shift_events.sort(key=lambda ev: ev["t_s"])

    m_apply_rad = np.radians(m_ref_deg)
    if mode_6t:
        m_apply_rad[:, 1] = m_apply_rad[:, 0]
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            m_apply_rad[:, k_arm] = m_apply_rad[:, 2]

    for k in range(9):
        if np.any(m_apply_rad[:, k] != 0.0):
            R_aligned[:, k] = np.einsum("fij,fjk->fik", R_aligned[:, k], rot_y_mat(-m_apply_rad[:, k]))
    for ei, (_, p_e, c_e, _) in enumerate(EDGES):
        if np.any(m_apply_rad[:, p_e] != 0.0):
            u_hat_arr[:, ei, :3] = np.einsum("fij,fj->fi", rot_y_mat(m_apply_rad[:, p_e]), u_hat_arr[:, ei, :3])
        if np.any(m_apply_rad[:, c_e] != 0.0):
            u_hat_arr[:, ei, 3:] = np.einsum("fij,fj->fi", rot_y_mat(m_apply_rad[:, c_e]), u_hat_arr[:, ei, 3:])
    if np.any(m_apply_rad[:, 2] != 0.0):
        u_ch_arr = np.einsum("fij,fj->fi", rot_y_mat(m_apply_rad[:, 2]), u_ch_arr)
    if mode_6t:
        R_aligned[:, 1] = R_aligned[:, 0]
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            R_aligned[:, k_arm] = R_aligned[:, 2]

    # -----------------------------------------------------------------------
    # Pass 3: Offline 4-Step DCS + 0.75 s V2/D2_B2 Sphere + [5, 14] Hz Wobble + Banded SO(3) MAP
    # -----------------------------------------------------------------------
    t_filt = t.copy()
    for seg_k in range(1, len(sub_spans)):
        s_cut = sub_spans[seg_k]["s0"]
        t_filt[s_cut:] += 1.0

    tau4 = 1.0 / (2.0 * math.pi * 4.0)
    z_but = 0.7071067811865476
    ph4 = zp_filtfilt_exact(ph, t_filt, tau4, z_but)
    rh4 = project_so3(zp_filtfilt_exact(rh.reshape(n, 9), t_filt, tau4, z_but).reshape(n, 3, 3))

    fresh_eff = fresh_raw.copy()
    for k in range(9):
        if not slot_present[k]:
            fresh_eff[:, k] = True

    fk_raw = build_full_skeleton_fk(ph, rh, R_aligned, bo, u_hat_arr, r_spine=None)
    assert fk_raw["max_stretch_mm"] < 1e-4, f"Raw FK bone stretch {fk_raw['max_stretch_mm']:.6f} mm"
    p_fk_raw = fk_raw["p_imu"]
    p_c7 = fk_raw["p_c7"]

    edge_res, r_acc, r_acc_bp = _compute_dcs_accel_and_wobble(
        aw_aligned, R_aligned, p_c7, t_filt, u_hat_arr, bo, fresh_eff
    )
    geom = _compute_geometry_and_cone_strain(rh4, R_aligned, bo)

    v_anchor = _compute_v_clean_parent_dag_offline(
        ph, rh, R_aligned, aw_aligned, p_fk_raw, p_c7, edge_res, fresh_eff, seg_id, t, t_filt, bo, p_use
    )
    g_err = _run_b2_vqf_observer(v_anchor, t_filt, tau_acc=4.2)
    a_corr = np.where(fresh_eff[:, :, None], aw_aligned - g_err, 0.0)

    p_sph_fwd, v_sph_fwd = _integrate_leaky_vel_stream(a_corr, v_anchor, t_filt, tau_leak=0.5, p0=p_fk_raw)
    t_rev = -t_filt[::-1]
    p_sph_bwd_r, u_sph_bwd_r = _integrate_leaky_vel_stream(
        a_corr[::-1], -v_anchor[::-1], t_rev, tau_leak=0.5, p0=p_fk_raw[::-1]
    )
    p_sph_bwd = p_sph_bwd_r[::-1]
    p_sphere = 0.5 * (p_sph_fwd + p_sph_bwd)

    p_free, _ = _integrate_leaky_vel_stream(a_corr, v_anchor, t_filt, tau_leak=1e6, p0=p_fk_raw)
    d_edge, d_node = _compute_d2_sphere_edge_disagreement(
        t, p_free, p_fk_raw, p_c7, fresh_eff, seg_id, w_s=0.75
    )

    ip = np.clip(np.searchsorted(t, t - 0.375, side="left"), 0, n - 1)
    inext = np.clip(np.searchsorted(t, t + 0.375, side="left"), 0, n - 1)
    p_sph_disp_norm = 0.5 * np.linalg.norm(
        (p_sph_fwd[inext] - p_sph_fwd[ip]) + (p_sph_bwd[inext] - p_sph_bwd[ip]), axis=-1
    )
    dt_o = np.maximum(np.diff(t, prepend=t[0] - 0.006), 1e-3)[:, None]
    omega_inst = np.zeros((n, 9), dtype=np.float64)
    omega_inst[1:] = geodesic_deg(R_aligned[1:], R_aligned[:-1]) / dt_o[1:]
    omega_deg_s = _ema_smooth_bwd_fwd(omega_inst, t_filt, tau=0.12)

    _, w_inst = _compute_unified_score_and_weights(
        d_node, r_acc, r_acc_bp, geom, p_use, t_filt, use_hold_memory=False
    )
    w_inst_chain = _compute_chain_weights(w_inst)
    p_lf_pre = _landed_sphere_fwd(v_sph_fwd, p_fk_raw, w_inst_chain, t, seg_id, p_use["tau_pos"])
    p_lb_pre = _landed_sphere_fwd(u_sph_bwd_r, p_fk_raw[::-1], w_inst_chain[::-1], t[::-1] * -1.0, seg_id[::-1], p_use["tau_pos"])[::-1]
    p_landed_pre = 0.5 * (p_lf_pre + p_lb_pre)

    local_offs = _tracker_local_offsets_arr(bo, u_hat_arr)
    R_body_pre = np.zeros_like(R_aligned)
    for sp in sub_spans:
        s0, s1 = sp["s0"], sp["s1"]
        rel_0 = _compute_neutral_couplings_per_span(R_aligned, s0, s1)
        R_body_pre[s0:s1] = _solve_r_body_batch_per_span(
            R_aligned[s0:s1], rh4[s0:s1], ph4[s0:s1], p_landed_pre[s0:s1], w_inst[s0:s1], bo, local_offs[s0:s1], rel_0
        )
    ang_body_deg = geodesic_deg(R_aligned, R_body_pre)

    S_val, w_dcs = _compute_unified_score_and_weights(
        d_node, r_acc, r_acc_bp, geom, p_use, t_filt,
        p_sph_disp_norm=p_sph_disp_norm,
        omega_deg_s=omega_deg_s,
        ang_meas_vs_body_deg=ang_body_deg,
        use_hold_memory=True,
    )

    w_chain = _compute_chain_weights(w_dcs)
    v_anc_sh = v_anchor.copy()
    v_anc_sh[:, 5] = v_anchor[:, 3]
    v_anc_sh[:, 6] = v_anchor[:, 4]
    _, v_sph_sh_fwd = _integrate_leaky_vel_stream(a_corr, v_anc_sh, t_filt, tau_leak=0.5, p0=p_fk_raw)
    _, u_sph_sh_bwd_r = _integrate_leaky_vel_stream(a_corr[::-1], -v_anc_sh[::-1], t_rev, tau_leak=0.5, p0=p_fk_raw[::-1])
    v_sph_lnd = v_sph_fwd.copy()
    v_sph_lnd[:, 5] = (w_dcs[:, 3] ** 2)[:, None] * v_sph_fwd[:, 5] + (1.0 - w_dcs[:, 3] ** 2)[:, None] * v_sph_sh_fwd[:, 5]
    v_sph_lnd[:, 6] = (w_dcs[:, 4] ** 2)[:, None] * v_sph_fwd[:, 6] + (1.0 - w_dcs[:, 4] ** 2)[:, None] * v_sph_sh_fwd[:, 6]
    u_sph_lnd_r = u_sph_bwd_r.copy()
    w3r = (w_dcs[::-1, 3] ** 2)[:, None]
    w4r = (w_dcs[::-1, 4] ** 2)[:, None]
    u_sph_lnd_r[:, 5] = w3r * u_sph_bwd_r[:, 5] + (1.0 - w3r) * u_sph_sh_bwd_r[:, 5]
    u_sph_lnd_r[:, 6] = w4r * u_sph_bwd_r[:, 6] + (1.0 - w4r) * u_sph_sh_bwd_r[:, 6]

    p_lf = _landed_sphere_fwd(v_sph_lnd, p_fk_raw, w_chain, t, seg_id, p_use["tau_pos"])
    p_lb = _landed_sphere_fwd(u_sph_lnd_r, p_fk_raw[::-1], w_chain[::-1], t[::-1] * -1.0, seg_id[::-1], p_use["tau_pos"])[::-1]
    p_landed = 0.5 * (p_lf + p_lb)

    R_hp_2hz = project_so3(
        zp_filtfilt_exact(R_aligned[:, 0].reshape(n, 9), t_filt, 1.0 / (2.0 * math.pi * 2.0), z_but).reshape(n, 3, 3)
    )
    hp_no_disp = _smoothstep_np((p_use["d_0"] - d_node[:, 0]) / 0.025)

    def _guard_flexed_hip_r_body(rb: np.ndarray) -> None:
        hp_flex = geodesic_deg(rb[:, 0], R_aligned[:, 0])
        use_lp = hp_no_disp * _smoothstep_np((hp_flex - 20.0) / 10.0)
        rb[:, 0] = slerp_so3_batch(rb[:, 0], R_hp_2hz, use_lp)

    R_body = np.zeros_like(R_aligned)
    for sp in sub_spans:
        s0, s1 = sp["s0"], sp["s1"]
        rel_0 = _compute_neutral_couplings_per_span(R_aligned, s0, s1)
        R_body[s0:s1] = _solve_r_body_batch_per_span(
            R_aligned[s0:s1], rh4[s0:s1], ph4[s0:s1], p_landed[s0:s1], w_dcs[s0:s1], bo, local_offs[s0:s1], rel_0
        )
    _guard_flexed_hip_r_body(R_body)

    R_opt = slerp_so3_batch(R_body, R_aligned, w_dcs)

    # Adaptive Banded Forward-Backward SO(3) MAP smoother (zero distortion when healthy)
    dt_med = float(np.median(dt))
    w_body = float(p_use.get("w_body_scale", 1.00)) * (1.0 - w_dcs)
    gap_mask = np.zeros(n, dtype=bool)
    gap_mask[:-1] = (np.diff(t) > 0.15) | (seg_id[1:] != seg_id[:-1])

    for _it in range(6):
        for k in range(9):
            w_pair = np.minimum(w_dcs[:-1, k], w_dcs[1:, k])
            tau_edge = 0.040 * np.clip((0.92 - w_pair) / 0.72, 0.0, 1.0)
            lam_k = np.zeros(n, dtype=np.float64)
            lam_k[:-1] = (tau_edge / max(dt_med, 1e-4)) ** 2
            lam_k[gap_mask] = 0.0

            rhs_k = w_dcs[:, k:k + 1] * so3_log_vec(np.einsum("fji,fjk->fik", R_opt[:, k], R_aligned[:, k]))
            rhs_k += w_body[:, k:k + 1] * so3_log_vec(np.einsum("fji,fjk->fik", R_opt[:, k], R_body[:, k]))
            diag_h = w_dcs[:, k] + w_body[:, k]

            if np.any(lam_k > 1e-6):
                v_prev = np.zeros((n, 3), dtype=np.float64)
                v_next = np.zeros((n, 3), dtype=np.float64)
                v_prev[1:] = so3_log_vec(np.einsum("fji,fjk->fik", R_opt[1:, k], R_opt[:-1, k]))
                v_next[:-1] = so3_log_vec(np.einsum("fji,fjk->fik", R_opt[:-1, k], R_opt[1:, k]))
                rhs_k[1:] += lam_k[:-1, None] * v_prev[1:]
                rhs_k[:-1] += lam_k[:-1, None] * v_next[:-1]
                step_k = solve_tridiagonal_block3(diag_h, lam_k, rhs_k)
            else:
                step_k = rhs_k / np.maximum(diag_h[:, None], 1e-6)
            R_opt[:, k] = R_opt[:, k] @ so3_exp_mat(0.80 * step_k)

    # -----------------------------------------------------------------------
    # Pass 4: Polished M2c 3D Constant-Arc-Length Spine Curve + Full 18-Bone Rigid FK
    # -----------------------------------------------------------------------
    R_nk = np.zeros((n, 3, 3), dtype=np.float64)
    R_uc = np.zeros((n, 3, 3), dtype=np.float64)
    R_ch = np.zeros((n, 3, 3), dtype=np.float64)
    R_wa = np.zeros((n, 3, 3), dtype=np.float64)
    spine_w_sm = np.zeros(n, dtype=np.float64)
    spine_floor_gain = np.ones(n, dtype=np.float64)
    spine_E_bend = np.zeros(n, dtype=np.float64)
    spine_d_nk = np.zeros(n, dtype=np.float64)
    spine_d_uc = np.zeros(n, dtype=np.float64)
    spine_d_ch = np.zeros(n, dtype=np.float64)
    spine_d_wa = np.zeros(n, dtype=np.float64)

    for sp in sub_spans:
        s0, s1 = sp["s0"], sp["s1"]
        m2c = compute_smooth_spine_metrics(
            rh[s0:s1], R_opt[s0:s1], ph=ph[s0:s1], t_s=t[s0:s1] - t[s0], bo=bo, mode_6t=mode_6t
        )
        R_nk[s0:s1] = m2c["R_nk"]
        R_uc[s0:s1] = m2c["R_uc"]
        R_ch[s0:s1] = m2c["R_ch"]
        R_wa[s0:s1] = m2c["R_wa"]
        spine_w_sm[s0:s1] = m2c["w_sm"]
        spine_floor_gain[s0:s1] = m2c["floor_gain"]
        spine_E_bend[s0:s1] = m2c["E_bend"]
        spine_d_nk[s0:s1] = m2c["d_nk_deg"]
        spine_d_uc[s0:s1] = m2c["d_uc_deg"]
        spine_d_ch[s0:s1] = m2c["d_ch_deg"]
        spine_d_wa[s0:s1] = m2c["d_wa_deg"]

    # Match SlimeVR extendedKnee toggle if recorded in meta.json
    meta = sess["raw"].get("meta") or {}
    ext_knee_on = bool(meta.get("config", {}).get("toggles", {}).get("extendedKnee", True))
    ext_alpha = 0.85 if ext_knee_on else 0.0

    fk_ref = build_full_skeleton_fk(
        ph, rh, R_opt, bo, u_hat_arr,
        r_spine=(R_nk, R_uc, R_ch, R_wa),
        extended_knee_alpha=ext_alpha,
    )
    max_stretch_mm = float(fk_ref["max_stretch_mm"])
    assert max_stretch_mm < 1e-4, f"Reference FK bone stretch {max_stretch_mm:.6f} mm violated 0.000 mm invariant!"

    bone_head_pos = fk_ref["head_pos"]
    bone_tail_pos = fk_ref["tail_pos"]
    bone_rot = fk_ref["bone_rot"]

    # Smooth full-rate velocities, accelerations & angular velocities across contiguous sub-spans
    tau8 = 1.0 / (2.0 * math.pi * 8.0)
    pos_sm = zp_filtfilt_exact(bone_tail_pos.reshape(n, 54), t_filt, tau8, z_but).reshape(n, 18, 3)
    bone_vel = np.zeros_like(bone_tail_pos)
    bone_acc = np.zeros_like(bone_tail_pos)
    bone_ang_vel_deg_s = np.zeros_like(bone_tail_pos)

    rot_sm = project_so3(zp_filtfilt_exact(bone_rot.reshape(n, 162), t_filt, tau8, z_but).reshape(n, 18, 3, 3))
    dt_c = np.maximum(np.diff(t_filt, prepend=t_filt[0] - dt_med), 1e-4)
    gap_v = (dt_c > 0.15) | np.concatenate(([False], seg_id[1:] != seg_id[:-1]))

    for b_i in range(18):
        for s_k in range(len(sub_spans)):
            s0, s1 = sub_spans[s_k]["s0"], sub_spans[s_k]["s1"]
            if s1 - s0 >= 3:
                bone_vel[s0:s1, b_i] = np.gradient(pos_sm[s0:s1, b_i], t[s0:s1], axis=0)
                bone_acc[s0:s1, b_i] = central_d2_nonuniform(pos_sm[s0:s1, b_i], t[s0:s1])
                if s1 - s0 >= 3:
                    dR = np.einsum("fij,fkj->fik", rot_sm[s0 + 2:s1, b_i], rot_sm[s0:s1 - 2, b_i])
                    dt2 = np.maximum(t[s0 + 2:s1] - t[s0:s1 - 2], 1e-4)[:, None]
                    bone_ang_vel_deg_s[s0 + 1:s1 - 1, b_i] = (so3_log_vec(dR) * RAD2DEG) / dt2
                    bone_ang_vel_deg_s[s0, b_i] = bone_ang_vel_deg_s[s0 + 1, b_i]
                    bone_ang_vel_deg_s[s1 - 1, b_i] = bone_ang_vel_deg_s[s1 - 2, b_i]
    bone_vel[gap_v] = 0.0
    bone_acc[gap_v] = 0.0
    bone_ang_vel_deg_s[gap_v] = 0.0

    # Continuous green/red observability SNR mask (obs_mount & obs_pose alongside obs_yaw & obs_strap)
    mount_base_conf = np.zeros((n, 9), dtype=np.float64)
    obs_pose = np.zeros((n, 9), dtype=np.float64)
    in_shift_zone = np.zeros(n, dtype=bool)
    for ev in strap_shift_events:
        in_shift_zone |= (np.abs(t - ev["t_s"]) <= 4.0)

    for sp in sub_spans:
        s0, s1 = sp["s0"], sp["s1"]
        mc_seg = sess["mount_conf"][s0:s1].astype(np.float64)
        msrc = sp["mount_src"]
        base_m = 1.0 if ("explicit" in msrc or "post_mount" in msrc or "native_prior" in msrc) else 0.90
        mount_base_conf[s0:s1] = np.where(mc_seg > 0.5, base_m, 0.15)
    mount_base_conf *= fresh_raw.astype(np.float64) * (~bad_global[:, None]).astype(np.float64)
    mount_base_conf[in_shift_zone] *= 0.25

    obs_mount = obs_mount_clean.copy()
    obs_mount[in_shift_zone] *= 0.25
    obs_strap *= np.clip((w_dcs - 0.25) / 0.50, 0.0, 1.0)

    for k in range(9):
        if not slot_present[k]:
            continue
        # Pose observability stays 0 on stale/frozen/paused frames, and strictly < 0.50 in yaw-unobserved holds
        fresh_k = fresh_raw[:, k].astype(np.float64)
        ok_glob = (~bad_global).astype(np.float64)
        pose_k = ok_glob * fresh_k * np.clip(0.30 + 0.70 * mount_base_conf[:, k], 0.0, 1.0)
        unobs_or_dead = post_is_sit | post_is_kneel | post_is_lie | (obs_yaw[:, k] <= 0.0)
        pose_k *= np.where(unobs_or_dead, 0.30, 1.0)
        obs_pose[:, k] = np.clip(pose_k, 0.0, 1.0)
    if mode_6t:
        obs_yaw[:, 1] = 0.0
        obs_mount[:, 1] = 0.0
        obs_strap[:, 1] = 0.0
        obs_pose[:, 1] = 0.0

    L_mount_ref = np.einsum("nkij,nkjl->nkil", sess["L_mount"], rot_y_mat(-m_apply_rad))

    # Floor reference from upright standing/walking foot y
    up_foot = post_is_upright & (~bad_global) & fresh_raw[:, 5] & fresh_raw[:, 6]
    if np.sum(up_foot) >= 30:
        y_floor_m = float(np.percentile(np.minimum(bone_tail_pos[up_foot, 10, 1], bone_tail_pos[up_foot, 11, 1]), 5))
    else:
        y_floor_m = float(np.percentile(np.minimum(bone_tail_pos[:, 10, 1], bone_tail_pos[:, 11, 1]), 5))

    elapsed_s = time.perf_counter() - t_wall0
    if verbose:
        print(
            f"[OfflineRef] {sess['rec_id']} ({n:,d}f, {t[-1]:.1f}s @ {sess['fs_hz']:.1f}Hz, "
            f"{'6T' if mode_6t else '9T'}): {len(sub_spans)} sub-spans ({len(strap_shift_events)} strap shifts) | "
            f"maxStretch={max_stretch_mm:.6f} mm | {elapsed_s:.2f} s"
        )

    return {
        "ref_algo_version": REF_ALGO_VERSION,
        "ref_algo_hash": compute_ref_algo_hash(),
        "slimebin_path": sess["path"],
        "rec_id": sess["rec_id"],
        "n_frames": n,
        "dur_s": float(t[-1]),
        "fs_hz": float(sess["fs_hz"]),
        "mode_6t": bool(mode_6t),
        "slot_present": slot_present,
        "bo": bo,
        "proportions_source": sess["proportions_source"],
        "extended_knee_alpha": float(ext_alpha),
        "y_floor_m": y_floor_m,
        "stand_hmd_y": stand_hmd_y,
        "max_bone_stretch_mm": max_stretch_mm,
        "elapsed_s": float(elapsed_s),
        "segment_boundaries": segment_boundaries,
        "strap_shift_events": strap_shift_events,
        "slip_events": all_slip_events,
        "bump_events": all_bump_events,
        # Time & raw telemetry
        "t_s": t,
        "t_abs": t_abs,
        "dt": dt,
        "rc": sess["rc"],
        "seg_id": seg_id,
        "flags": sess["raw"]["flags"],
        "fresh": fresh_raw,
        "bad_global": bad_global,
        "native_pos": sess["raw"]["native_pos"],
        "native_rot": sess["raw"]["native_rot"],
        "native_connected": sess["raw"]["native_connected"],
        "imu_raw_rot": sess["raw"]["imu_raw_rot"],
        "imu_adj_rot": sess["raw"]["imu_adj_rot"],
        "imu_lin_acc": sess["raw"]["imu_lin_acc"],
        "imu_connected": sess["raw"]["imu_connected"],
        "imu_age_ms": sess["raw"]["imu_age_ms"],
        "pre_pos": sess["raw"]["pre_pos"],
        "post_pos": sess["raw"]["post_pos"],
        "pip_deltas": sess["raw"]["pip_deltas"],
        # Piecewise calibration & IMU outputs
        "pcb_local_rot": sess["L_mount"],
        "L_mount_ref": L_mount_ref,
        "mount_conf": mount_base_conf,
        "psi_seg_rad": sess["psi"],
        "m_ref_deg": m_ref_deg,
        "u_hat": u_hat_arr,
        "u_ch_vec": u_ch_arr,
        "yaw_drift_deg": yaw_drift_deg,
        "sigma_yaw_deg": sigma_yaw_deg,
        "R_meas_aligned": R_aligned,
        "R_body": R_body,
        "R_imu_ref": R_opt,
        "p_imu_ref": fk_ref["p_imu"],
        "p_sphere": p_sphere,
        "p_sphere_landed": p_landed,
        "dcs_w": w_dcs,
        "dcs_S": S_val,
        "d_node_m": d_node,
        "r_acc": r_acc,
        "r_acc_bp": r_acc_bp,
        "cone_strain_deg": geom["cone_node"],
        # Spine M2c
        "spine_w_sm": spine_w_sm,
        "spine_floor_gain": spine_floor_gain,
        "spine_E_bend": spine_E_bend,
        "spine_d_nk_deg": spine_d_nk,
        "spine_d_uc_deg": spine_d_uc,
        "spine_d_ch_deg": spine_d_ch,
        "spine_d_wa_deg": spine_d_wa,
        # Full 18-bone body skeleton
        "bone_names": list(BONE_NAMES),
        "bone_head_pos": bone_head_pos,
        "bone_tail_pos": bone_tail_pos,
        "bone_rot": bone_rot,
        "bone_vel": bone_vel,
        "bone_acc": bone_acc,
        "bone_ang_vel_deg_s": bone_ang_vel_deg_s,
        "bone_expected_lens": fk_ref["expected_lens"],
        # Continuous green-coded observability SNR mask [0, 1]
        "obs_yaw": obs_yaw,
        "obs_mount": obs_mount,
        "obs_strap": obs_strap,
        "obs_pose": obs_pose,
        "is_upright_obs": post_is_upright,
        "is_sit_chair": post_is_sit,
        "is_kneel": post_is_kneel,
        "is_lying": post_is_lie,
    }


# ---------------------------------------------------------------------------
# Versioned Cache (`load_or_build_reference`)
# ---------------------------------------------------------------------------

_JSON_META_KEYS = (
    "ref_algo_version",
    "ref_algo_hash",
    "slimebin_path",
    "rec_id",
    "n_frames",
    "dur_s",
    "fs_hz",
    "mode_6t",
    "bo",
    "proportions_source",
    "extended_knee_alpha",
    "y_floor_m",
    "stand_hmd_y",
    "max_bone_stretch_mm",
    "elapsed_s",
    "segment_boundaries",
    "strap_shift_events",
    "slip_events",
    "bump_events",
    "bone_names",
)

_ARRAY_KEYS = (
    "slot_present",
    "t_s",
    "t_abs",
    "dt",
    "rc",
    "seg_id",
    "flags",
    "fresh",
    "bad_global",
    "native_pos",
    "native_rot",
    "native_connected",
    "imu_raw_rot",
    "imu_adj_rot",
    "imu_lin_acc",
    "imu_connected",
    "imu_age_ms",
    "pre_pos",
    "post_pos",
    "pip_deltas",
    "pcb_local_rot",
    "L_mount_ref",
    "mount_conf",
    "psi_seg_rad",
    "m_ref_deg",
    "u_hat",
    "u_ch_vec",
    "yaw_drift_deg",
    "sigma_yaw_deg",
    "R_meas_aligned",
    "R_body",
    "R_imu_ref",
    "p_imu_ref",
    "p_sphere",
    "p_sphere_landed",
    "dcs_w",
    "dcs_S",
    "d_node_m",
    "r_acc",
    "r_acc_bp",
    "cone_strain_deg",
    "spine_w_sm",
    "spine_floor_gain",
    "spine_E_bend",
    "spine_d_nk_deg",
    "spine_d_uc_deg",
    "spine_d_ch_deg",
    "spine_d_wa_deg",
    "bone_head_pos",
    "bone_tail_pos",
    "bone_rot",
    "bone_vel",
    "bone_acc",
    "bone_ang_vel_deg_s",
    "bone_expected_lens",
    "obs_yaw",
    "obs_mount",
    "obs_strap",
    "obs_pose",
    "is_upright_obs",
    "is_sit_chair",
    "is_kneel",
    "is_lying",
)


def _input_signature(bin_path: Path) -> dict[str, Any]:
    st = bin_path.stat()
    meta_path = bin_path.with_suffix(".meta.json")
    rst_path = bin_path.with_name(bin_path.stem + "_resets.jsonl")
    return {
        "bin_size": int(st.st_size),
        "bin_mtime_ns": int(st.st_mtime_ns),
        "meta_mtime_ns": int(meta_path.stat().st_mtime_ns) if meta_path.is_file() else -1,
        "resets_mtime_ns": int(rst_path.stat().st_mtime_ns) if rst_path.is_file() else -1,
    }


_FLOAT64_CACHE_KEYS = frozenset({
    "t_s",
    "t_abs",
    "dt",
    "bone_head_pos",
    "bone_tail_pos",
    "bone_expected_lens",
})


def _save_reference_npz(cache_file: Path, ref: dict[str, Any], bin_path: Path, strict_bo: bool) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    meta_blob = {k: ref[k] for k in _JSON_META_KEYS}
    meta_blob["input_sig"] = _input_signature(bin_path)
    meta_blob["use_meta_bo_strict"] = bool(strict_bo)

    payload: dict[str, Any] = {
        "__meta_json__": np.array(json.dumps(meta_blob)),
        "__ref_algo_hash__": np.array(ref["ref_algo_hash"]),
    }
    for k in _ARRAY_KEYS:
        arr = np.asarray(ref[k])
        if arr.dtype == np.float64 and k not in _FLOAT64_CACHE_KEYS:
            payload[k] = arr.astype(np.float32)
        else:
            payload[k] = arr

    tmp_path = cache_file.with_suffix(f".tmp_{os.getpid()}.npz")
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, cache_file)


def _try_load_reference_npz(cache_file: Path, bin_path: Path, expected_hash: str, strict_bo: bool) -> dict[str, Any] | None:
    if not cache_file.is_file():
        return None
    try:
        with np.load(cache_file, allow_pickle=False) as z:
            stored_hash = str(z["__ref_algo_hash__"].item())
            if stored_hash != expected_hash:
                return None
            meta_blob = json.loads(str(z["__meta_json__"].item()))
            if bool(meta_blob.get("use_meta_bo_strict", False)) != bool(strict_bo):
                return None
            if meta_blob.get("input_sig") != _input_signature(bin_path):
                return None
            ref: dict[str, Any] = {k: meta_blob[k] for k in _JSON_META_KEYS}
            for k in _ARRAY_KEYS:
                ref[k] = z[k]
            assert float(ref["max_bone_stretch_mm"]) < 1e-4
            return ref
    except Exception:
        return None


def load_or_build_reference(
    slimebin_path: str | Path,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
    use_meta_bo_strict: bool = False,
    detect_strap_shifts: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Load cached `.npz` reference if `ref_algo_hash` & input signature match; otherwise rebuild and cache."""
    bin_path = Path(slimebin_path).resolve()
    c_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    cache_file = c_dir / f"{bin_path.stem}.ref.npz"
    cur_hash = compute_ref_algo_hash()

    if not force_rebuild:
        cached = _try_load_reference_npz(cache_file, bin_path, cur_hash, use_meta_bo_strict)
        if cached is not None:
            if verbose:
                print(
                    f"[OfflineRef] Cache HIT ({cache_file.name}, hash={cur_hash[:12]}, "
                    f"maxStretch={cached['max_bone_stretch_mm']:.6f} mm)"
                )
            return cached

    ref = reconstruct_reference(
        bin_path,
        detect_strap_shifts=detect_strap_shifts,
        use_meta_bo_strict=use_meta_bo_strict,
        verbose=verbose,
    )
    _save_reference_npz(cache_file, ref, bin_path, use_meta_bo_strict)
    if verbose:
        sz_mb = cache_file.stat().st_size / (1024.0 * 1024.0)
        print(f"[OfflineRef] Saved cache: {cache_file} ({sz_mb:.1f} MB, hash={cur_hash[:12]})")
    return ref


def format_reference_summary(ref: dict[str, Any]) -> str:
    """Format a compact diagnostic summary of the reconstructed full-skeleton reference."""
    lines = [
        f"=== Unified Full-Skeleton Offline Reference: {ref['rec_id']} ===",
        f"Frames={ref['n_frames']:,d} | dur={ref['dur_s']:.2f} s | fs={ref['fs_hz']:.1f} Hz | "
        f"layout={'6T' if ref['mode_6t'] else '9T'} | props={ref['proportions_source']}",
        f"ref_algo_version={ref.get('ref_algo_version', REF_ALGO_VERSION)} | "
        f"ref_algo_hash={ref['ref_algo_hash'][:16]} | max_bone_stretch={ref['max_bone_stretch_mm']:.6f} mm | "
        f"y_floor={ref['y_floor_m']:.3f} m | stand_hmd_y={ref['stand_hmd_y']:.3f} m",
        f"Sub-spans ({len(ref['segment_boundaries'])}), strap_shifts={len(ref['strap_shift_events'])}, "
        f"yaw_slips={len(ref['slip_events'])}, bumps={len(ref['bump_events'])}:",
    ]
    for sb in ref["segment_boundaries"]:
        lines.append(
            f"  [sub {sb['sub_idx']}] rc={sb['rc']} ({sb['split_kind']:16s}) "
            f"[{sb['t0_s']:7.2f}..{sb['t1_s']:7.2f} s] mount={sb['mount_src']}"
        )
    if ref["strap_shift_events"]:
        lines.append("Detected physical strap shifts: " + ", ".join(
            f"{ev['t_s']:.2f}s ({ev['kind']}={ev['score']})" for ev in ref["strap_shift_events"]
        ))
    lines.append("Per-IMU Reference Observability (SNR >= 0.50 %) & DCS / Yaw Summary:")
    for k, nm in enumerate(SHORT_NAMES):
        if not ref["slot_present"][k]:
            lines.append(f"  {nm:6s}: ABSENT")
            continue
        oy_pct = 100.0 * float(np.mean(ref["obs_yaw"][:, k] >= 0.50))
        om_pct = 100.0 * float(np.mean(ref["obs_mount"][:, k] >= 0.50))
        os_pct = 100.0 * float(np.mean(ref["obs_strap"][:, k] >= 0.50))
        op_pct = 100.0 * float(np.mean(ref["obs_pose"][:, k] >= 0.50))
        min_w = float(np.min(ref["dcs_w"][:, k]))
        w_trig = 100.0 * float(np.mean(ref["dcs_w"][:, k] < 0.85))
        yw_med = float(np.median(ref["yaw_drift_deg"][:, k]))
        yw_max = float(np.max(np.abs(ref["yaw_drift_deg"][:, k])))
        m_str = ""
        if "m_ref_deg" in ref:
            mr = np.asarray(ref["m_ref_deg"][:, k], dtype=np.float64)
            m_str = f" | mnt={float(np.median(mr)):+5.1f} ([{float(np.min(mr)):+.1f}..{float(np.max(mr)):+.1f}])"
        lines.append(
            f"  {nm:6s}: obsYaw={oy_pct:5.1f}% obsMnt={om_pct:5.1f}% obsStr={os_pct:5.1f}% obsPose={op_pct:5.1f}% | "
            f"dcsMinW={min_w:.3f} (<0.85={w_trig:4.2f}%) | yawMed={yw_med:+6.1f} max|y|={yw_max:5.1f} deg{m_str}"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Full-Skeleton Offline Pose Reference Reconstructor")
    ap.add_argument("slimebin", help="Path to .slimebin recording")
    ap.add_argument("--cache-dir", type=Path, default=None, help=f"Cache dir (default: {DEFAULT_CACHE_DIR})")
    ap.add_argument("--force", action="store_true", help="Force rebuild even if ref_algo_hash matches")
    ap.add_argument("--no-cache", action="store_true", help="Run reconstruction without reading/writing cache")
    ap.add_argument("--no-strap-split", action="store_true", help="Disable mid-segment physical strap-shift splitting")
    ap.add_argument("--strict-meta-bo", action="store_true", help="Force exact meta.json boneOffsets without railed fallback")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    if args.no_cache:
        ref = reconstruct_reference(
            args.slimebin,
            detect_strap_shifts=not args.no_strap_split,
            use_meta_bo_strict=args.strict_meta_bo,
            verbose=True,
        )
    else:
        ref = load_or_build_reference(
            args.slimebin,
            cache_dir=args.cache_dir,
            force_rebuild=args.force,
            use_meta_bo_strict=args.strict_meta_bo,
            detect_strap_shifts=not args.no_strap_split,
            verbose=True,
        )

    print()
    print(format_reference_summary(ref))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        out = {k: ref[k] for k in _JSON_META_KEYS}
        args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
        print(f"Wrote JSON summary: {args.json_out}")


if __name__ == "__main__":
    main()
