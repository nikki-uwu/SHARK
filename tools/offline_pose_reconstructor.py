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
import tempfile
import hashlib
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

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
    _detect_relative_slip_events,
    _normalize_vec,
    _slip_ref_node,
    _smoothstep_np,
    _so3_interp_batch,
    _solve_spatial_fg,
    _vec_from_to_rot,
    _woodbury_info_predict,
    apply_accel_polarity_corrections,
    central_d2_nonuniform,
    classify_posture,
    compute_seg_psi,
    compute_smooth_spine_metrics,
    detect_accel_polarity_faults,
    geodesic_deg,
    huber_2d_yaw_align,
    project_so3,
    q_to_mat,
    relative_rpy_deg,
    rot_y_mat,
    solve_strap_u,
    vertical_yaw_rad,
    wrap_deg,
    wrap_rad,
    zp_filtfilt_exact,
    zp_svf4,
)

from offline_attachment import (
    NAMES as ATT_NAMES,
    normalize_attachment_events,
    resolve_attachment_events,
    recover_attachments,
)
from offline_leg_mount_3d import fit_leg_observation_chart, solve_leg_mounting_3d

REF_ALGO_VERSION = "ref_v5"
from arm_hmm_v4_4 import solve_arm_controller_yaw_chains_v44  # noqa: E402
DEFAULT_CACHE_DIR = PROJ_ROOT / "processing_cache" / "ref_cache"
USER_PROPORTIONS_PATH = PROJ_ROOT / "etalon" / "user_proportions.json"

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


_REF_HASH_SOURCE_FILES: tuple[str, ...] = (
    "offline_pose_reconstructor.py",
    "arm_hmm_v4_4.py",
    "forensic_reconstruct.py",
    "read_highrate_rec.py",
    "offline_attachment.py",
    "offline_knee_attachment.py",
    "offline_leg_mount_3d.py",
)


def _normalize_source_bytes(raw: bytes) -> bytes:
    """Normalize CRLF and stray CR line endings to LF for cross-platform hash parity."""
    if b"\r" not in raw:
        return raw
    return raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _source_hash(tools_dir: Path | None = None) -> str:
    """Compute LF-normalized SHA-256 of REF_ALGO_VERSION + permanent reference pipeline source files."""
    base_dir = TOOLS_DIR if tools_dir is None else Path(tools_dir)
    h = hashlib.sha256()
    h.update(REF_ALGO_VERSION.encode("ascii"))
    h.update(b"\0")
    for fname in _REF_HASH_SOURCE_FILES:
        fpath = base_dir / fname
        if fpath.is_file():
            raw = _normalize_source_bytes(fpath.read_bytes())
            h.update(fname.encode("ascii"))
            h.update(b"\0")
            h.update(raw)
            h.update(b"\0")
    upath = base_dir.parent / "etalon" / "user_proportions.json"
    if upath.is_file():
        raw = _normalize_source_bytes(upath.read_bytes())
        h.update(b"etalon/user_proportions.json\0")
        h.update(raw)
        h.update(b"\0")
    return h.hexdigest()


# Keep a running viewer bound to the code it actually imported.
_LOADED_REF_HASH = _source_hash()


def compute_ref_algo_hash() -> str:
    return _LOADED_REF_HASH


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
    """Interpolate across non-fresh 3D vectors using PchipInterpolator with edge clamping."""
    if np.all(valid):
        return V.copy()
    idx_v = np.where(valid)[0]
    if len(idx_v) < 2:
        return V.copy()
    out = V.copy()
    try:
        if len(idx_v) >= 4:
            cs = PchipInterpolator(t[idx_v], V[idx_v], axis=0, extrapolate=False)
            bad = ~valid
            cs_bad = cs(t[bad])
            vals = np.where(np.isfinite(cs_bad), cs_bad, 0.0)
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


def solve_world_heading_fix_psi(
    R_raw: np.ndarray,
    R_adj: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray]:
    """Solve psi and local mounting L minimizing sum_t || R_adj(t) - Ry(psi) @ R_raw(t) @ L ||_F^2."""
    fin = np.all(np.isfinite(R_raw), axis=(-2, -1)) & np.all(np.isfinite(R_adj), axis=(-2, -1))
    if valid_mask is not None:
        fin = fin & np.asarray(valid_mask, dtype=bool)
    if int(np.sum(fin)) < 3:
        return 0.0, 0.0, np.eye(3, dtype=np.float64)
    R_raw = R_raw[fin]
    R_adj = R_adj[fin]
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


def extract_mount_and_psi(
    rr: np.ndarray,
    ra: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-IMU (psi_rad[9], L_mount[9,3,3], rmse_deg[9]) from raw & adj rotations."""
    st = max(1, len(rr) // 1600)
    psi = np.zeros(9, dtype=np.float64)
    L_mount = np.zeros((9, 3, 3), dtype=np.float64)
    err = np.zeros(9, dtype=np.float64)
    for k in range(9):
        vm = valid_mask[::st, k] if valid_mask is not None else None
        psi[k], err[k], L_mount[k] = solve_world_heading_fix_psi(rr[::st, k], ra[::st, k], valid_mask=vm)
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


def _median3_scalar(a: float, b: float, c: float) -> float:
    return max(min(a, b), min(max(a, b), c))


def _weighted_circular_median(angles: np.ndarray, weights: np.ndarray) -> float:
    """Weighted L1 circular median matching ContinuousMountingCalibrator.weightedCircularMedian."""
    m = len(angles)
    if m <= 0:
        return 0.0
    if m == 1:
        return float(wrap_rad(angles[0]))
    if m == 2:
        if abs(float(weights[0]) - float(weights[1])) <= 1e-6 * (float(weights[0]) + float(weights[1])):
            return float(wrap_rad(angles[0] + 0.5 * wrap_rad(angles[1] - angles[0])))
        return float(wrap_rad(angles[0] if weights[0] > weights[1] else angles[1]))
    diff = np.abs(wrap_rad(angles[None, :] - angles[:, None]))
    costs = diff @ weights
    return float(wrap_rad(angles[int(np.argmin(costs))]))


def _compute_stand_body_world_yaw_rad(
    t_arr: np.ndarray,
    dt_med: float,
    hy_arr: np.ndarray,
    hy_stand: float,
    phe: np.ndarray,
    spd: np.ndarray,
    y_stand: float,
    expected_body_h: float,
    max_torso_tilt: np.ndarray,
    torso_conn_mask: np.ndarray,
    cum_torso_wy: np.ndarray,
    exact_torso_wy: np.ndarray,
    stand_ref_idx: int,
    first_real_squat_idx: int,
    last_real_squat_idx: int,
    has_explicit_stand_window: bool = False,
) -> float:
    """Stand-canonicalized world forward yaw matching ContinuousMountingCalibrator.kt:269-474.

    Supports both the batch SmartStand path (`has_explicit_stand_window=True`) and Phase 36
    two-evidence StandLock protection against post-squat UI glances (`has_explicit_stand_window=False`).
    """
    n = len(t_arr)
    if n < 3:
        return float(wrap_rad(hy_stand))
    gap_reset_s = 0.15
    total_dur = float(t_arr[-1] - t_arr[0])
    trim_margin = 2.2 if total_dur >= 4.0 else min(1.5, 0.35 * total_dur)
    trim_cut = float(t_arr[-1]) - trim_margin

    valid_up = np.zeros(n, dtype=bool)
    body_yaw = np.zeros(n, dtype=np.float64)
    y_min_up = y_stand - 0.10 * expected_body_h
    for i in range(n):
        tm = int(torso_conn_mask[i])
        if tm == 0 or max_torso_tilt[i] > 8.0 or phe[i, 1] < y_min_up:
            continue
        vals: list[float] = []
        for k in range(3):
            if (tm & (1 << k)) == 0:
                continue
            ref_cum = float(cum_torso_wy[k, i] - cum_torso_wy[k, stand_ref_idx])
            yk = float(exact_torso_wy[k, i])
            yk += round((ref_cum - yk) / (2.0 * math.pi)) * 2.0 * math.pi
            vals.append(yk)
        if len(vals) == 1:
            body_yaw[i] = vals[0]
        elif len(vals) == 2:
            body_yaw[i] = 0.5 * (vals[0] + vals[1])
        else:
            body_yaw[i] = _median3_scalar(vals[0], vals[1], vals[2])
        valid_up[i] = True

    diff_yaw = np.zeros(n, dtype=np.float64)
    frame_dt = np.zeros(n, dtype=np.float64)
    pre_end = first_real_squat_idx if first_real_squat_idx > 0 else 0
    post_start = last_real_squat_idx + 1 if last_real_squat_idx >= 0 else n

    all_idx: list[int] = []
    pre_idx: list[int] = []
    post_idx: list[int] = []
    post_walk_idx: list[int] = []
    all_dur = 0.0
    pre_dur = 0.0
    post_dur = 0.0
    post_walk_dur = 0.0

    for i in range(n):
        if (not valid_up[i]) or float(t_arr[i]) >= trim_cut:
            continue
        hmd_wy_ok = True
        if 0 < i < n - 1:
            dt_l = float(t_arr[i] - t_arr[i - 1])
            dt_r = float(t_arr[i + 1] - t_arr[i])
            if dt_l > gap_reset_s or dt_r > gap_reset_s or (dt_l + dt_r) <= 1e-3:
                hmd_wy_ok = False
            else:
                h_wy = abs(float(wrap_deg((hy_arr[i + 1] - hy_arr[i - 1]) * RAD2DEG))) / (dt_l + dt_r)
                if h_wy > 12.0:
                    hmd_wy_ok = False
        elif i == 0:
            dt_r = float(t_arr[1] - t_arr[0])
            if dt_r > gap_reset_s or dt_r <= 1e-3 or abs(float(wrap_deg((hy_arr[1] - hy_arr[0]) * RAD2DEG))) / dt_r > 12.0:
                hmd_wy_ok = False
        if not hmd_wy_ok:
            continue

        if 0 < i < n - 1 and valid_up[i - 1] and valid_up[i + 1]:
            dt_b = float(t_arr[i + 1] - t_arr[i - 1])
            if dt_b > 1e-3:
                b_wy = abs(float(wrap_deg((body_yaw[i + 1] - body_yaw[i - 1]) * RAD2DEG))) / dt_b
                if b_wy > 15.0:
                    continue

        dti = float(np.clip(t_arr[i + 1] - t_arr[i], 0.004, 0.20)) if i + 1 < n else float(dt_med)
        diff_yaw[i] = float(wrap_rad(hy_arr[i] - body_yaw[i]))
        frame_dt[i] = dti
        all_idx.append(i)
        all_dur += dti
        if i < pre_end:
            pre_idx.append(i)
            pre_dur += dti
        if i >= post_start:
            post_idx.append(i)
            post_dur += dti
            if spd[i] > 0.18:
                post_walk_idx.append(i)
                post_walk_dur += dti

    max_bins = 240

    def _binned_median(indices: list[int]) -> float:
        raw_cnt = len(indices)
        if raw_cnt == 0:
            return float(wrap_rad(hy_stand))
        step_b = max(1, (raw_cnt + max_bins - 1) // max_bins)
        ang_b: list[float] = []
        w_b: list[float] = []
        s = 0
        while s < raw_cnt and len(ang_b) < max_bins:
            e = min(raw_cnt, s + step_b)
            w_sum = sum(float(frame_dt[indices[p]]) for p in range(s, e))
            rep = indices[(s + e) // 2]
            ang_b.append(float(diff_yaw[rep]))
            w_b.append(w_sum)
            s = e
        return _weighted_circular_median(np.asarray(ang_b, dtype=np.float64), np.asarray(w_b, dtype=np.float64))

    def _inlier_dur(indices: list[int], med: float, tol_deg: float) -> float:
        if not indices:
            return 0.0
        idx_a = np.asarray(indices, dtype=np.int64)
        err = np.abs(wrap_deg((diff_yaw[idx_a] - med) * RAD2DEG))
        return float(np.sum(frame_dt[idx_a][err <= tol_deg]))

    if has_explicit_stand_window:
        if post_dur >= 3.0 and len(post_idx) >= 5:
            med_post = _binned_median(post_idx)
            inl_dur = _inlier_dur(post_idx, med_post, 8.0)
            if inl_dur >= 3.0 and inl_dur >= 0.65 * post_dur:
                return med_post
        if all_dur >= 0.4 and len(all_idx) > 0:
            return _binned_median(all_idx)
        return float(wrap_rad(hy_stand))

    # Phase 36 two-evidence StandLock protection against post-squat UI glances
    if pre_dur >= 1.5 and len(pre_idx) >= 5 and post_dur >= 2.0 and len(post_idx) >= 5:
        med_pre = _binned_median(pre_idx)
        pre_inl = _inlier_dur(pre_idx, med_pre, 5.0)
        med_post = _binned_median(post_idx)
        post_inl = _inlier_dur(post_idx, med_post, 5.0)
        if (
            pre_inl >= 0.65 * pre_dur
            and post_inl >= 0.65 * post_dur
            and abs(float(wrap_deg((med_pre - med_post) * RAD2DEG))) <= 4.0
            and abs(float(wrap_deg((med_pre - hy_stand) * RAD2DEG))) > 3.5
            and abs(float(wrap_deg((med_post - hy_stand) * RAD2DEG))) > 3.5
        ):
            if post_dur >= 3.0:
                return med_post
            return _binned_median(all_idx)

    if post_walk_dur >= 3.0 and len(post_walk_idx) >= 5:
        med_walk = _binned_median(post_walk_idx)
        walk_inl = _inlier_dur(post_walk_idx, med_walk, 6.0)
        if (
            walk_inl >= 3.0
            and walk_inl >= 0.65 * post_walk_dur
            and abs(float(wrap_deg((med_walk - hy_stand) * RAD2DEG))) > 4.0
        ):
            return med_walk

    return float(wrap_rad(hy_stand))


def solve_batch_mount_offline(
    t: np.ndarray,
    ph: np.ndarray,
    r_hmd: np.ndarray,
    r_raw: np.ndarray,
    conn_mask: np.ndarray,
    global_stand_hmd_y: float = 0.0,
    expected_body_h: float = 1.60,
    has_explicit_stand_window: bool | None = None,
) -> dict[str, Any]:
    """Offline SmartStand + torso-IMU yaw-tracked planar squat/arm mounting solver.

    Mirrors ContinuousMountingCalibrator.kt (torso-IMU yaw tracking immune to HMD neck glances,
    Phase 36 two-evidence StandLock anchor canonicalization, floor-invariant height gating,
    and guarded per-bout thigh fallback).
    """
    n = len(t)
    if n < 20:
        return {
            "psi": np.zeros(9), "L_mount": np.broadcast_to(np.eye(3), (9, 3, 3)).copy(),
            "conf": np.zeros(9, dtype=bool), "peaks": np.zeros(9), "plans": np.zeros(9),
            "hy_stand_rad": 0.0, "world_yaw_stand_rad": 0.0,
        }

    exp_h = float(np.clip(expected_body_h, 1.20, 2.10)) if math.isfinite(float(expected_body_h)) else 1.60

    # Subsample to ~50 Hz for fast batch stand + planar squat solve
    step = max(1, int(round(0.02 / max(float(np.median(np.diff(t))), 1e-4))))
    idx_s = np.arange(0, n, step)
    ts = t[idx_s]
    phs = ph[idx_s]
    rhs = r_hmd[idx_s]
    rrs = r_raw[idx_s]
    conns = conn_mask[idx_s]
    ns = len(ts)
    if ns < 3:
        return {
            "psi": np.zeros(9), "L_mount": np.broadcast_to(np.eye(3), (9, 3, 3)).copy(),
            "conf": np.zeros(9, dtype=bool), "peaks": np.zeros(9), "plans": np.zeros(9),
            "hy_stand_rad": 0.0, "world_yaw_stand_rad": 0.0,
        }

    t0 = float(ts[0])
    dur = float(ts[-1] - t0)
    settle = 1.0 if dur >= 15.0 else 0.0
    i_settle = int(np.searchsorted(ts, t0 + settle))
    if i_settle >= ns - 10:
        i_settle = 0
    dt_med = float(np.clip(np.median(np.diff(ts)), 0.005, 0.20))
    fs_s = 1.0 / max(dt_med, 1e-4)
    win_len = int(np.clip(round(1.0 / dt_med), 8, max(8, ns - i_settle)))
    hmd_p90 = float(np.percentile(phs[i_settle:, 1], 90))

    # Core body trackers 0..6 govern upright quietness; separate HMD omega so head glances never starve SmartStand
    dts = np.maximum(1e-3, np.diff(ts, prepend=ts[0] - dt_med))
    om_hmd = geodesic_deg(rhs, np.concatenate([rhs[0:1], rhs[:-1]], axis=0)) / dts
    core_k_end = 7 if any(bool(np.any(conns[:, k])) for k in range(7)) else 9
    om_body = np.zeros(ns, dtype=np.float64)
    for k in range(core_k_end):
        if np.any(conns[:, k]):
            om_k = geodesic_deg(rrs[:, k], np.concatenate([rrs[0:1, k], rrs[:-1, k]], axis=0)) / dts
            om_body = np.maximum(om_body, om_k)
    om_all = np.maximum(om_body, om_hmd)
    if ns > 1:
        om_body[0] = om_body[1]
        om_all[0] = om_all[1]

    best_s = i_settle
    best_score = 1e18
    stand_hmd_quiet = True
    n_win_end = max(i_settle + 1, ns - win_len + 1)
    for s0 in range(i_settle, n_win_end):
        if float(np.min(phs[s0:s0 + win_len, 1])) < hmd_p90 - 0.10:
            continue
        sl = om_all[s0:s0 + win_len]
        mean_om = float(np.mean(sl))
        peak_om = float(np.max(sl))
        score = mean_om + 0.1 * peak_om + 0.002 * (float(ts[s0]) - t0)
        if mean_om < 12.0 and score < best_score:
            best_score = score
            best_s = s0

    # Fallback if HMD glanced continuously during quiet standing: lock on quiet body trackers 0..6
    if best_score >= 1e18:
        stand_hmd_quiet = False
        for max_mean_om in (12.0, 25.0):
            for s0 in range(i_settle, n_win_end):
                if float(np.min(phs[s0:s0 + win_len, 1])) < hmd_p90 - 0.10:
                    continue
                sl = om_body[s0:s0 + win_len]
                mean_om = float(np.mean(sl))
                peak_om = float(np.max(sl))
                score = mean_om + 0.1 * peak_om + 0.002 * (float(ts[s0]) - t0)
                if mean_om < max_mean_om and score < best_score:
                    best_score = score
                    best_s = s0
            if best_score < 1e18:
                break

    if (best_score >= 1e18) or (global_stand_hmd_y > 0.80 and hmd_p90 < global_stand_hmd_y - 0.25):
        return {
            "psi": np.zeros(9), "L_mount": np.broadcast_to(np.eye(3), (9, 3, 3)).copy(),
            "conf": np.zeros(9, dtype=bool), "peaks": np.zeros(9), "plans": np.zeros(9),
            "hy_stand_rad": 0.0, "world_yaw_stand_rad": 0.0,
        }

    hy_full = _hmd_yaw_rad_array(rhs)
    hy_stand = math.atan2(
        float(np.sum(np.sin(hy_full[best_s:best_s + win_len]))),
        float(np.sum(np.cos(hy_full[best_s:best_s + win_len]))),
    )
    y_stand = float(np.mean(phs[best_s:best_s + win_len, 1]))
    r_stand = np.zeros((9, 3, 3), dtype=np.float64)
    for k in range(9):
        cn_w = conns[best_s:best_s + win_len, k]
        if np.any(cn_w):
            r_stand[k] = project_so3(np.sum(rrs[best_s:best_s + win_len, k][cn_w], axis=0))
        else:
            r_stand[k] = project_so3(np.sum(rrs[best_s:best_s + win_len, k], axis=0))

    sl_e = slice(i_settle, ns)
    te = ts[sl_e]
    phe = phs[sl_e]
    hye = hy_full[sl_e]
    rre = rrs[sl_e]
    conne = conns[sl_e]
    ne = len(te)
    pad = max(2, int(round(0.20 / dt_med)))
    stand_start_rel = max(0, best_s - i_settle)
    stand_end_rel = min(ne, stand_start_rel + win_len)

    dt2 = np.maximum(1e-3, te[2:] - te[:-2])
    spd = np.zeros(ne, dtype=np.float64)
    if ne >= 3:
        spd[1:-1] = np.hypot(phe[2:, 0] - phe[:-2, 0], phe[2:, 2] - phe[:-2, 2]) / dt2
        spd[0], spd[-1] = spd[1], spd[-2]

    # Compute raw tilt vectors v_k(t) = R_raw_k(t) @ r_stand_k[1, :] and torso-IMU yaw trajectory
    vx_raw = np.zeros((9, ne), dtype=np.float64)
    vz_raw = np.zeros((9, ne), dtype=np.float64)
    tilt = np.zeros((9, ne), dtype=np.float64)
    for k in range(9):
        v = np.einsum("tij,j->ti", rre[:, k], r_stand[k, 1, :])
        tilt[k] = np.degrees(np.arccos(np.clip(v[:, 1], -1.0, 1.0)))
        vx_raw[k] = v[:, 0]
        vz_raw[k] = v[:, 2]

    cum_torso_wy = np.zeros((3, ne), dtype=np.float64)
    exact_torso_wy = np.zeros((3, ne), dtype=np.float64)
    torso_conn_mask = np.zeros(ne, dtype=np.int32)
    max_torso_tilt = np.zeros(ne, dtype=np.float64)

    for k in range(3):
        cn_k = conne[:, k]
        if not np.any(cn_k):
            continue
        torso_conn_mask |= np.where(cn_k, 1 << k, 0)
        max_torso_tilt = np.where(cn_k, np.maximum(max_torso_tilt, tilt[k]), max_torso_tilt)

        # Exact vertical yaw of R_curr @ r_stand[k]^T (guarded >= 1e-12)
        E = np.einsum("tij,kj->tik", rre[:, k], r_stand[k])
        es = E[:, 0, 2] - E[:, 2, 0]
        ec = E[:, 0, 0] + E[:, 2, 2]
        exact_torso_wy[k] = np.where((es * es + ec * ec) >= 1e-12, np.arctan2(es, ec), 0.0)

        # Incremental world-Y yaw across dt <= 0.15 s gaps
        prev_mat = None
        prev_t = -1e18
        cum_val = 0.0
        for i in range(ne):
            if cn_k[i]:
                ti = float(te[i])
                if prev_mat is not None and (ti - prev_t) <= 0.15:
                    dR = rre[i, k] @ prev_mat.T
                    ds = float(dR[0, 2] - dR[2, 0])
                    dc = float(dR[0, 0] + dR[2, 2])
                    if ds * ds + dc * dc >= 1e-12:
                        cum_val += math.atan2(ds, dc)
                prev_mat = rre[i, k]
                prev_t = ti
            cum_torso_wy[k, i] = cum_val

    # Anchor stand_ref_idx inside SmartStand window at minimum max_torso_tilt
    stand_ref_idx = stand_start_rel
    best_stand_tilt = float("inf")
    for i in range(stand_start_rel, stand_end_rel):
        if torso_conn_mask[i] != 0 and max_torso_tilt[i] < best_stand_tilt:
            best_stand_tilt = float(max_torso_tilt[i])
            stand_ref_idx = i

    # Unwrap torso yaw on upright frames (max_torso_tilt <= 4.5 deg, 0.25 s pre-bend lag)
    torso_yaw_rad = np.zeros(ne, dtype=np.float64)
    raw_upright_yaw = np.zeros(ne, dtype=np.float64)
    is_upright_frame = np.zeros(ne, dtype=bool)
    pre_bend_lag = max(1, int(round(0.25 * fs_s)))
    y_min_anc = y_stand - 0.05 * exp_h
    last_anchor_yaw = 0.0
    upright_run = 0
    for i in range(ne):
        tm = int(torso_conn_mask[i])
        if tm != 0 and max_torso_tilt[i] <= 4.5 and phe[i, 1] >= y_min_anc:
            vals: list[float] = []
            for k in range(3):
                if (tm & (1 << k)) == 0:
                    continue
                ref_cum = float(cum_torso_wy[k, i] - cum_torso_wy[k, stand_ref_idx])
                yk = float(exact_torso_wy[k, i])
                yk += round((ref_cum - yk) / (2.0 * math.pi)) * 2.0 * math.pi
                vals.append(yk)
            if len(vals) == 1:
                y_now = vals[0]
            elif len(vals) == 2:
                y_now = 0.5 * (vals[0] + vals[1])
            else:
                y_now = _median3_scalar(vals[0], vals[1], vals[2])
            raw_upright_yaw[i] = y_now
            is_upright_frame[i] = True
            upright_run += 1
            if upright_run > pre_bend_lag and is_upright_frame[i - pre_bend_lag]:
                last_anchor_yaw = float(raw_upright_yaw[i - pre_bend_lag])
        else:
            upright_run = 0
        torso_yaw_rad[i] = last_anchor_yaw

    # Rotate horizontal tilt vectors by -torso_yaw_rad (immune to HMD neck glances)
    c_t, s_t = np.cos(-torso_yaw_rad), np.sin(-torso_yaw_rad)
    vx = np.zeros((9, ne), dtype=np.float64)
    vz = np.zeros((9, ne), dtype=np.float64)
    for k in range(9):
        vx[k] = c_t * vx_raw[k] + s_t * vz_raw[k]
        vz[k] = -s_t * vx_raw[k] + c_t * vz_raw[k]

    # Floor-invariant thigh tilt & non-walk / squat detection
    has_lth = conne[:, 3]
    has_rth = conne[:, 4]
    max_conn_tilt = np.zeros(ne, dtype=np.float64)
    for k in range(9):
        max_conn_tilt = np.where(conne[:, k], np.maximum(max_conn_tilt, tilt[k]), max_conn_tilt)
    th_tilt = np.where(
        has_lth & has_rth,
        0.5 * (tilt[3] + tilt[4]),
        np.where(has_lth, tilt[3], np.where(has_rth, tilt[4], max_conn_tilt)),
    )
    non_walk = ~((spd > 0.35) & (phe[:, 1] >= y_stand - 0.15 * exp_h) & (th_tilt < 25.0))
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

    first_real_squat_idx = -1
    last_real_squat_idx = -1
    if int(np.sum(squat_mask)) >= 15:
        real_sq = np.where(squat_mask & ((th_tilt >= 12.0) | (max_torso_tilt >= 12.0)))[0]
        if len(real_sq) > 0:
            first_real_squat_idx = int(real_sq[0])
            last_real_squat_idx = int(real_sq[-1])
    else:
        squat_mask[:] = True

    use_explicit_stand = (not stand_hmd_quiet) if has_explicit_stand_window is None else bool(has_explicit_stand_window)
    world_yaw_stand_rad = _compute_stand_body_world_yaw_rad(
        t_arr=te,
        dt_med=dt_med,
        hy_arr=hye,
        hy_stand=hy_stand,
        phe=phe,
        spd=spd,
        y_stand=y_stand,
        expected_body_h=exp_h,
        max_torso_tilt=max_torso_tilt,
        torso_conn_mask=torso_conn_mask,
        cum_torso_wy=cum_torso_wy,
        exact_torso_wy=exact_torso_wy,
        stand_ref_idx=stand_ref_idx,
        first_real_squat_idx=first_real_squat_idx,
        last_real_squat_idx=last_real_squat_idx,
        has_explicit_stand_window=use_explicit_stand,
    )

    deep_thresh = 0.70 * max(float(np.max(th_tilt[squat_mask])) if np.any(squat_mask) else 1.0, 1.0)
    deep_mask = squat_mask & (th_tilt >= deep_thresh)
    if int(np.sum(deep_mask)) < 3:
        deep_mask = squat_mask.copy()

    def _solve_k(k: int, mask: np.ndarray, dmask: np.ndarray) -> tuple[bool, float, float, float]:
        mk = mask & conne[:, k]
        if int(np.sum(mk)) < 2:
            return False, 0.0, 0.0, 0.0
        dmk = dmask & conne[:, k]
        pk = float(np.max(tilt[k, mk]))
        sign_r = np.array([float(np.mean(vx[k, dmk])), float(np.mean(vz[k, dmk]))]) if np.any(dmk) else np.zeros(2)
        act = mk & (tilt[k] >= 3.0)
        if int(np.sum(act)) < 3:
            act = mk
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
            and bool(np.any(dmk))
            and (math.hypot(sign_r[0], sign_r[1]) >= max(0.08, 0.25 * rms_t))
        )
        return ok, phi_k, pk, plan

    phi = np.zeros(9, dtype=np.float64)
    conf = np.zeros(9, dtype=bool)
    peaks = np.zeros(9, dtype=np.float64)
    plans = np.zeros(9, dtype=np.float64)
    min_thigh_bout_samples = max(5, int(round(0.8 * fs_s)))
    for k in range(9):
        if not np.any(conne[:, k]):
            continue
        ok, phk, pk, pl = _solve_k(k, squat_mask, deep_mask)
        if not ok:
            is_thigh = k in (3, 4)
            other_th = 4 if k == 3 else 3
            has_other_th = bool(np.any(conne[:, other_th])) if is_thigh else False
            best_sc_b = -1.0
            i0 = 0
            while i0 < ne:
                if non_walk[i0] and conne[i0, k] and tilt[k, i0] >= 5.0:
                    sa = i0
                    epk = 0.0
                    while i0 < ne and non_walk[i0] and conne[i0, k] and tilt[k, i0] >= 5.0:
                        epk = max(epk, float(tilt[k, i0]))
                        i0 += 1
                    eb = i0
                    if epk >= 15.0 and eb - sa >= 5:
                        pad_l = max(0, sa - pad)
                        pad_r = min(ne, eb + pad)
                        if is_thigh:
                            if epk < 28.0 or epk > 92.0 or (eb - sa) < min_thigh_bout_samples:
                                continue
                            if (not np.any(squat_mask[pad_l:pad_r])) or (
                                y_stand - float(np.min(phe[pad_l:pad_r, 1])) < 0.18 * exp_h
                            ):
                                continue
                            if has_other_th and float(np.max(tilt[other_th, pad_l:pad_r])) < 25.0:
                                continue
                            hy_sl = hye[pad_l:pad_r]
                            hy_mean = math.atan2(float(np.sum(np.sin(hy_sl))), float(np.sum(np.cos(hy_sl))))
                            max_yaw_dev = float(np.max(np.abs(wrap_deg((hy_sl - hy_mean) * RAD2DEG))))
                            if max_yaw_dev > 28.0:
                                continue
                        bm = np.zeros(ne, dtype=bool)
                        bm[pad_l:pad_r] = True
                        dm = bm & (tilt[k] >= 0.70 * epk)
                        okb, phb, pkb, plb = _solve_k(k, bm, dm)
                        if okb and (not is_thigh or plb >= 12.0) and plb * pkb > best_sc_b:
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
            psi_out[k] = float(wrap_rad(world_yaw_stand_rad + phi[k]))
        else:
            L_out[k] = r_stand[k].T
            psi_out[k] = float(wrap_rad(world_yaw_stand_rad))

    return {
        "psi": psi_out,
        "L_mount": L_out,
        "conf": conf,
        "peaks": peaks,
        "plans": plans,
        "hy_stand_rad": hy_stand,
        "world_yaw_stand_rad": world_yaw_stand_rad,
    }


# ---------------------------------------------------------------------------
# Proportions Sanity & Session Loader (`load_calibrated_session`)
# ---------------------------------------------------------------------------

def _load_canonical_user_proportions(path: Path | None = None) -> dict[str, dict[str, float]]:
    """Load canonical per-user boneOffsets from etalon/user_proportions.json if present."""
    p = USER_PROPORTIONS_PATH if path is None else Path(path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    users = data.get("users")
    if not isinstance(users, dict):
        return {}
    out: dict[str, dict[str, float]] = {}
    for uid, entry in users.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("boneOffsets"), dict):
            continue
        bo = dict(DEFAULT_FULL_OFFSETS)
        bm = entry["boneOffsets"]
        for k in list(bo.keys()):
            v = bm.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                bo[k] = float(v)
        out[str(uid).strip().lower()] = bo
    return out


def _identify_recording_user(
    bin_path: str | Path | None,
    meta: dict[str, Any] | None,
    known_users: dict[str, dict[str, float]],
) -> str | None:
    """Identify canonical user ID from meta.userId or repo-relative/local path; None for unknown/synthetic."""
    if not known_users:
        return None
    if isinstance(meta, dict):
        uid = meta.get("userId")
        if isinstance(uid, str):
            uid_l = uid.strip().lower()
            if uid_l in known_users:
                return uid_l
    if bin_path is None:
        return None

    raw_s = str(bin_path).replace("\\", "/")
    p = Path(bin_path)
    stem = p.stem.lower()

    # Inspect ONLY repo-relative directory segments (when inside PROJ_ROOT) or the
    # immediate local parent directory (when outside PROJ_ROOT), never OS ancestor
    # or home directories such as /home/nikki/, C:/Users/nikki/, or /home/user1/.
    dir_segs: list[str] = []
    has_win_drive = len(raw_s) >= 2 and raw_s[1] == ":" and raw_s[0].isalpha()
    is_abs_any = p.is_absolute() or raw_s.startswith("/") or has_win_drive

    rel_parts: tuple[str, ...] | None = None
    if is_abs_any:
        if p.is_absolute():
            try:
                rel = p.resolve().relative_to(PROJ_ROOT.resolve())
                rel_parts = rel.parent.parts
            except Exception:
                rel_parts = None
    else:
        rel_parts = p.parent.parts

    if rel_parts is not None:
        dir_segs = [seg.lower() for seg in rel_parts if seg and seg not in (".", "..", "/", "\\")]
    else:
        segs_all = [seg.lower() for seg in raw_s.split("/") if seg]
        if len(segs_all) >= 2:
            parent_seg = segs_all[-2]
            grandparent_seg = segs_all[-3] if len(segs_all) >= 3 else ""
            if grandparent_seg not in ("home", "users") and not (len(parent_seg) == 2 and parent_seg[1] == ":"):
                dir_segs = [parent_seg]

    def _matches_uid(seg: str, uid: str) -> bool:
        return seg == uid or seg.startswith(uid + "_") or seg.startswith(uid + "-")

    for uid in ("user1", "user2"):
        if uid in known_users and (any(_matches_uid(seg, uid) for seg in dir_segs) or stem.startswith(uid + "_")):
            return uid

    if "nikki" in known_users and (
        "sessions_highrate" in dir_segs
        or any(_matches_uid(seg, "nikki") for seg in dir_segs)
        or stem.startswith("nikki_")
    ):
        return "nikki"
    return None


def _resolve_bone_offsets(
    meta: dict[str, Any] | None,
    ph: np.ndarray,
    use_meta_bo_strict: bool = False,
    bin_path: str | Path | None = None,
) -> tuple[dict[str, float], str]:
    """Load canonical per-user or calibrated boneOffsets, falling back cleanly if missing/railed."""
    if not use_meta_bo_strict:
        known = _load_canonical_user_proportions()
        uid = _identify_recording_user(bin_path, meta, known)
        if uid is not None:
            return dict(known[uid]), f"canonical_user:{uid}"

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
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            if k in ("chestOffset", "hipOffset", "footShift", "skeletonOffset", "elbowOffset") or float(v) > 1e-4:
                bo[k] = float(v)

    if use_meta_bo_strict:
        return bo, "meta"

    # Check for uncalibrated / railed AutoBone artifacts (e.g. 034031 or un-finished 095645)
    is_railed = (
        bo["lowerLegLength"] < 0.25
        or bo["upperLegLength"] < 0.20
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


def _check_segment_flexion_polarity(
    ra_s: np.ndarray,
    cn_s: np.ndarray,
    ph_s: np.ndarray,
    rh_s: np.ndarray,
    slot_present: np.ndarray,
    global_stand_hmd_y: float,
) -> list[int]:
    """Check anatomical flexion polarity on a candidate r_adj segment to catch ~180 deg inverted mounts.

    Returns sorted list of flagged slot indices (empty list when segment passes sanity checks).
    """
    n_s = len(ra_s)
    if n_s < 15:
        return []

    flagged: list[int] = []

    # 1. Thigh flexion polarity (k in 3, 4): during non-lying squats/sits, knee moves forward (-Z),
    # so the thigh +Y vector (knee -> hip) tilts backward (+Z in own-yaw-removed frame).
    non_lie = np.ones(n_s, dtype=bool)
    if slot_present[2]:
        non_lie &= (~cn_s[:, 2]) | (ra_s[:, 2, 1, 1] > 0.25)
    if slot_present[0]:
        non_lie &= (~cn_s[:, 0]) | (ra_s[:, 0, 1, 1] > 0.25)
    if slot_present[5]:
        non_lie &= (~cn_s[:, 5]) | (ra_s[:, 5, 1, 1] > 0.50)
    if slot_present[6]:
        non_lie &= (~cn_s[:, 6]) | (ra_s[:, 6, 1, 1] > 0.50)

    for k in (3, 4):
        if not slot_present[k]:
            continue
        m = non_lie & cn_s[:, k] & (ra_s[:, k, 1, 1] < 0.906) & (ra_s[:, k, 1, 1] > 0.05)
        if int(np.sum(m)) < 15:
            continue
        oy = vertical_yaw_rad(ra_s[m, k])
        ux = ra_s[m, k, 0, 1]
        uz = ra_s[m, k, 2, 1]
        c_o, s_o = np.cos(-oy), np.sin(-oy)
        v_own_x = c_o * ux + s_o * uz
        v_own_z = -s_o * ux + c_o * uz
        med_vx = float(np.median(v_own_x))
        med_vz = float(np.median(v_own_z))
        ang_deg = abs(math.degrees(math.atan2(med_vx, med_vz)))
        if med_vz < -0.25 or ang_deg > 120.0:
            flagged.append(k)

    # 2. Torso forward-bend polarity (k in 0, 1, 2): when bending forward upright (HMD drop >= 0.15 m,
    # legs upright, bone forward aligned with HMD forward), torso +Y tilts forward (-Z -> v_own_z < 0).
    hmd_drop = float(global_stand_hmd_y) - ph_s[:, 1]
    sh_up = np.ones(n_s, dtype=bool)
    if slot_present[5]:
        sh_up &= cn_s[:, 5] & (ra_s[:, 5, 1, 1] > 0.78)
    if slot_present[6]:
        sh_up &= cn_s[:, 6] & (ra_s[:, 6, 1, 1] > 0.78)
    th_up = np.ones(n_s, dtype=bool)
    if slot_present[3]:
        th_up &= cn_s[:, 3] & (ra_s[:, 3, 1, 1] > 0.50)
    if slot_present[4]:
        th_up &= cn_s[:, 4] & (ra_s[:, 4, 1, 1] > 0.50)
    hmd_fx, hmd_fz = -rh_s[:, 0, 2], -rh_s[:, 2, 2]
    hn = np.maximum(np.hypot(hmd_fx, hmd_fz), 1e-6)
    hmd_fx, hmd_fz = hmd_fx / hn, hmd_fz / hn

    for k in (0, 1, 2):
        if not slot_present[k]:
            continue
        m = (
            (hmd_drop >= 0.15)
            & sh_up
            & th_up
            & cn_s[:, k]
            & (ra_s[:, k, 1, 1] < 0.906)
            & (ra_s[:, k, 1, 1] > 0.05)
        )
        if int(np.sum(m)) < 15:
            continue
        bfx, bfz = -ra_s[m, k, 0, 2], -ra_s[m, k, 2, 2]
        bn = np.maximum(np.hypot(bfx, bfz), 1e-6)
        dot_hb = hmd_fx[m] * (bfx / bn) + hmd_fz[m] * (bfz / bn)
        m2 = dot_hb > 0.5
        if int(np.sum(m2)) < 15:
            continue
        ra_m2 = ra_s[m, k][m2]
        oy = vertical_yaw_rad(ra_m2)
        ux = ra_m2[:, 0, 1]
        uz = ra_m2[:, 2, 1]
        c_o, s_o = np.cos(-oy), np.sin(-oy)
        v_own_z = -s_o * ux + c_o * uz
        if float(np.median(v_own_z)) > 0.30:
            flagged.append(k)

    flagged.sort()
    return flagged


def _align_unit_vec_so3(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimum-angle SO(3) rotation matrix mapping unit vector v_from -> v_to."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / na
    b = b / nb
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        ax = np.cross(a, ref)
        ax /= max(float(np.linalg.norm(ax)), 1e-12)
        return 2.0 * np.outer(ax, ax) - np.eye(3, dtype=np.float64)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s))


def _robust_median_unit_vec(vecs: list[np.ndarray]) -> np.ndarray:
    """L1 geometric median (Weiszfeld) on S^2 after deduplicating nearly-identical directions (< 0.05 deg)."""
    uniq: list[np.ndarray] = []
    for v in vecs:
        nrm = float(np.linalg.norm(v))
        if nrm < 1e-12:
            continue
        u = np.asarray(v, dtype=np.float64) / nrm
        if not any(float(np.dot(u, prev)) > 0.9999996 for prev in uniq):
            uniq.append(u)
    if not uniq:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if len(uniq) == 1:
        return uniq[0]
    arr = np.stack(uniq, axis=0)
    mu = np.mean(arr, axis=0)
    mn = float(np.linalg.norm(mu))
    mu = (mu / mn) if mn > 1e-12 else arr[0].copy()
    if len(uniq) == 2:
        return mu
    for _ in range(12):
        d = np.linalg.norm(arr - mu[None, :], axis=1)
        w = 1.0 / np.maximum(d, 1e-4)
        mu_new = np.sum(w[:, None] * arr, axis=0)
        mn = float(np.linalg.norm(mu_new))
        if mn < 1e-12:
            break
        mu_new /= mn
        if float(np.linalg.norm(mu_new - mu)) < 1e-9:
            mu = mu_new
            break
        mu = mu_new
    return mu


def _detect_physical_imu_breaks(
    t: np.ndarray,
    r_raw: np.ndarray,
    conn: np.ndarray,
    slot_present: np.ndarray,
) -> dict[int, list[float]]:
    """Detect per-tracker sustained physical IMU disconnects (> 1.0 s) with orientation jump (> 15 deg)."""
    out: dict[int, list[float]] = {}
    for k in range(9):
        if not slot_present[k]:
            continue
        ok_idx = np.flatnonzero(conn[:, k])
        if len(ok_idx) < 2:
            continue
        dt_k = np.diff(t[ok_idx])
        gap_mask = (dt_k > 1.0) & (np.diff(ok_idx) > 1)
        if not np.any(gap_mask):
            continue
        for gi in np.flatnonzero(gap_mask):
            i_pre = int(ok_idx[gi])
            i_post = int(ok_idx[gi + 1])
            ang_deg = float(geodesic_deg(r_raw[i_pre, k], r_raw[i_post, k]))
            if ang_deg > 15.0:
                out.setdefault(k, []).append(0.5 * (float(t[i_pre]) + float(t[i_post])))
    return out


def _validated_imu_streams(d, t, conn, fresh, verbose=False):
    """Reject grossly malformed IMU packets before normalization and filtering."""
    raw, adj = d["imu_raw_rot"], d["imu_adj_rot"]
    acc = d["imu_lin_acc"].astype(np.float64)
    # Unit quaternions are a wire invariant. Allow 10% scale error (well
    # beyond quantization) to reject gross corruption only. A unit quaternion
    # cannot certify the accompanying acceleration. Retain the raw telemetry.
    norm = np.linalg.norm(raw.astype(np.float64, copy=False), axis=-1)
    invalid = conn & (~np.isfinite(norm) | (np.abs(norm - 1.0) > 0.1))
    if not invalid.any():
        return q_to_mat(raw), q_to_mat(adj), acc, conn, fresh

    conn = conn & ~invalid
    fresh = fresh & ~invalid
    raw, adj = raw.copy(), adj.copy()
    raw[invalid] = adj[invalid] = (0, 0, 0, 1)
    r_raw, r_adj = q_to_mat(raw), q_to_mat(adj)
    for k in np.flatnonzero(np.any(invalid, axis=0)):
        ok, bad = fresh[:, k], invalid[:, k]
        if ok.sum() < 2:
            raise ValueError(f"Too few valid observations for corrupt IMU slot {k}")
        # Keep the original stale samples outside the corrupt run. The normal
        # stale-data pass after calibration still handles the full timeline.
        r_raw[bad, k] = slerp_so3_gaps(t, r_raw[:, k], ok)[bad]
        r_adj[bad, k] = slerp_so3_gaps(t, r_adj[:, k], ok)[bad]
        acc[bad, k] = interpolate_stale_vec(t, acc[:, k], ok)[bad]
    if verbose:
        print(f"[OfflineRef] Excluded {invalid.sum()} corrupt IMU records")
    return r_raw, r_adj, acc, conn, fresh


def load_calibrated_session(
    slimebin_path: str | Path,
    use_meta_bo_strict: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Load `.slimebin`, run Stage 0 O_24 accel-polarity auto-fix, calibrate proportions & per-rc mounting."""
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
    r_raw, r_adj, a_raw, conn, fresh_raw = _validated_imu_streams(d, t, conn, fresh_raw, verbose)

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

    # Software resets (rc_jump) preserve continuous raw IMU kinematics; mask only real gaps/HMD jumps
    discont = gap_jump | hmd_jump
    bad_global = hmd_frozen | hmd_stale
    pad_fr = max(1, int(round(0.35 * fs_hz)))
    for b_idx in np.where(discont)[0]:
        bad_global[max(0, b_idx - pad_fr):min(n, b_idx + pad_fr + 1)] = True

    # Clean HMD across frozen/stale segments for continuous FK derivatives
    hmd_ok = (~hmd_frozen) & (~hmd_stale)
    ph = interpolate_stale_vec(t, ph_raw, hmd_ok) if not np.all(hmd_ok) else ph_raw.copy()
    rh = slerp_so3_gaps(t, rh_raw, hmd_ok) if not np.all(hmd_ok) else rh_raw.copy()
    global_stand_hmd_y = float(np.percentile(ph[hmd_ok, 1], 95)) if np.any(hmd_ok) else float(np.percentile(ph[:, 1], 95))

    bo, prop_src = _resolve_bone_offsets(
        d.get("meta"), ph, use_meta_bo_strict=use_meta_bo_strict, bin_path=bin_path
    )
    expected_body_h = float(np.clip(
        bo["upperLegLength"] + bo["lowerLegLength"] + bo["hipLength"] + bo["waistLength"]
        + bo["chestLength"] + bo["upperChestLength"] + bo["neckLength"] + 0.02,
        1.20,
        2.10,
    ))

    # Stage 0: O_24 sensor-frame accel polarity/axis fault auto-detection & iterative sparse peeling
    accel_polarity_faults = detect_accel_polarity_faults(
        t, ph, rh, r_raw, a_raw, rc, fresh_raw, bad_global, slot_present, bo=bo
    )
    if accel_polarity_faults:
        a_raw = apply_accel_polarity_corrections(a_raw, r_raw, accel_polarity_faults)
        if verbose:
            flt_str = ", ".join(
                f"{nm}={info['op']}(votes={info['n_votes']},ratio={info['mean_ratio']:.3f},"
                f"r2={info['mean_r2_raw']:.2f}->{info['mean_r2_fixed']:.2f})"
                for nm, info in accel_polarity_faults.items()
            )
            print(f"[OfflineRef] Stage 0 O_24 accel-polarity fix ({bin_path.name}): {flt_str}")

    resets_by_rc = {int(r["resetCounter"]): r for r in d.get("resets", []) if "resetCounter" in r}

    # Build contiguous rc segments
    rc_breaks = np.where(rc_jump)[0]
    rc_starts = np.concatenate(([0], rc_breaks))
    rc_ends = np.concatenate((rc_breaks, [n]))

    # Inspect mounting validity per rc segment (including anatomical flexion-polarity sanity check)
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
        cn_s = conn[sel]
        dy_diff = np.where(cn_s, np.abs(ra_s[:, :, 1, 1] - rr_s[:, :, 1, 1]), np.nan)
        dy_raw_adj = np.array(
            [float(np.nanmax(dy_diff[:, k])) if np.any(np.isfinite(dy_diff[:, k])) else 0.0 for k in range(9)],
            dtype=np.float64,
        )
        n_nontrivial_mount = int(np.sum(dy_raw_adj[slot_present] > 0.015))
        psi_s, L_s, err_s = extract_mount_and_psi(rr_s, ra_s, valid_mask=cn_s)
        up_s = (
            (ra_s[:, 0, 1, 1] > 0.94)
            & (ra_s[:, 2, 1, 1] > 0.94)
            & (ra_s[:, 3, 1, 1] > 0.90)
            & (ra_s[:, 4, 1, 1] > 0.90)
        )
        up_cnt = int(up_s.sum())
        active_err_max = float(np.max(err_s[slot_present])) if np.any(slot_present) else 0.0
        bad_mount_slots = _check_segment_flexion_polarity(
            ra_s, cn_s, ph[sel], rh[sel], slot_present, global_stand_hmd_y
        )
        is_explicit_mount = (
            (not bad_mount_slots)
            and (rst_type in ("mounting", "full"))
            and (up_cnt >= 15)
            and (active_err_max < 3.0)
        )
        is_native_prior = (
            (not bad_mount_slots)
            and (n_nontrivial_mount >= n_req_nontrivial)
            and (up_cnt >= 15)
            and (active_err_max < 3.0)
        )
        if is_explicit_mount:
            explicit_mount_segs.append(seg_i)
        if is_native_prior:
            native_prior_segs.append(seg_i)
        seg_meta.append({
            "seg_idx": seg_i,
            "reset_source": str(rst.get("source","")) if rst else "",
            "geometry_reset": bool(rst and "proportion" in str(rst.get("source","")).lower()),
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
            "bad_mount_slots": bad_mount_slots,
            "is_explicit_mount": is_explicit_mount,
            "is_native_prior": is_native_prior,
        })

    def _xfer_mount_from(sm_cur: dict[str, Any], ref_sm: dict[str, Any]) -> None:
        s0_c, s1_c = sm_cur["s0"], sm_cur["s1"]
        L_ref = ref_sm["L_native"]
        psi_xfer = np.zeros(9, dtype=np.float64)
        st = max(1, (s1_c - s0_c) // 1600)
        sel = np.arange(s0_c, s1_c, st)
        bad_set = set(sm_cur.get("bad_mount_slots", ()))
        for k in range(9):
            if slot_present[k]:
                v_k = (
                    conn[sel, k]
                    & np.all(np.isfinite(r_raw[sel, k]), axis=(-2, -1))
                    & np.all(np.isfinite(r_adj[sel, k]), axis=(-2, -1))
                )
                if sm_cur["n_nontrivial_mount"] >= 3:
                    if int(np.sum(v_k)) >= 3:
                        r_mid = r_raw[sel[v_k], k] @ L_ref[k]
                        psi_fit, _, L_extra = solve_world_heading_fix_psi(r_mid, r_adj[sel[v_k], k])
                        if k in bad_set:
                            # Compensate ~180 deg mount flip absorbed into right-side L_extra so standing yaw & a_w_0 align
                            psi_xfer[k] = float(wrap_rad(psi_fit + float(vertical_yaw_rad(L_extra))))
                        else:
                            psi_xfer[k] = psi_fit
                    else:
                        psi_xfer[k] = 0.0
                else:
                    v_k_raw = (
                        conn[sel, k]
                        & np.all(np.isfinite(r_raw[sel, k]), axis=(-2, -1))
                        & np.all(np.isfinite(rh[sel]), axis=(-2, -1))
                    )
                    if np.any(v_k_raw):
                        r_mid = r_raw[sel[v_k_raw], k] @ L_ref[k]
                        hy = _hmd_yaw_rad_array(rh[sel[v_k_raw]])
                        ky = vertical_yaw_rad(r_mid)
                        psi_xfer[k] = float(wrap_rad(np.median(wrap_rad(hy - ky))))
                    else:
                        psi_xfer[k] = 0.0
        sm_cur["L_mount"] = L_ref.copy()
        sm_cur["psi"] = psi_xfer
        sm_cur["mount_conf"] = slot_present.copy()
        sm_cur["mount_src"] = f"xfer_rc{ref_sm['rc']}"

    # Assign clean mounting (L_mount / pcbLocalRot) and psi per rc segment
    for seg_i, sm in enumerate(seg_meta):
        s0, s1 = sm["s0"], sm["s1"]
        bad_slots = sm["bad_mount_slots"]
        if sm["is_explicit_mount"]:
            sm["L_mount"] = sm["L_native"]
            sm["psi"] = sm["psi_native"]
            sm["mount_conf"] = slot_present.copy()
            sm["mount_src"] = f"explicit_{sm['reset_type']}_rc{sm['rc']}"
        elif explicit_mount_segs:
            earlier_js = [j for j in explicit_mount_segs if seg_meta[j]["rc"] < sm["rc"]]
            if earlier_js:
                best_j = max(earlier_js, key=lambda j: seg_meta[j]["rc"])
            else:
                best_j = min(explicit_mount_segs, key=lambda j: seg_meta[j]["rc"])
            if (
                (not bad_slots)
                and sm["rc"] > seg_meta[best_j]["rc"]
                and sm["up_count"] >= 15
                and sm["active_err_max"] < 3.0
            ):
                sm["L_mount"] = sm["L_native"]
                sm["psi"] = sm["psi_native"]
                sm["mount_conf"] = slot_present.copy()
                sm["mount_src"] = f"post_mount_rc{sm['rc']}"
            else:
                _xfer_mount_from(sm, seg_meta[best_j])
        else:
            if sm["is_native_prior"] or (
                (not native_prior_segs)
                and (not bad_slots)
                and (sm["n_nontrivial_mount"] >= n_req_nontrivial)
                and (sm["active_err_max"] < 3.0)
            ):
                sm["L_mount"] = sm["L_native"]
                sm["psi"] = sm["psi_native"]
                sm["mount_conf"] = slot_present.copy()
                sm["mount_src"] = f"native_prior_rc{sm['rc']}"
            elif native_prior_segs and (sm["up_count"] < 15 or bool(bad_slots)):
                best_j = min(native_prior_segs, key=lambda j: abs(seg_meta[j]["t_mid"] - sm["t_mid"]))
                _xfer_mount_from(sm, seg_meta[best_j])
            else:
                mnt = solve_batch_mount_offline(
                    t[s0:s1], ph[s0:s1], rh[s0:s1], r_raw[s0:s1], conn[s0:s1],
                    global_stand_hmd_y=global_stand_hmd_y,
                    expected_body_h=expected_body_h,
                )
                L_use = mnt["L_mount"].copy()
                psi_use = mnt["psi"].copy()
                conf_use = mnt["conf"] & slot_present
                if bad_slots and sm["n_nontrivial_mount"] >= n_req_nontrivial:
                    bad_set = set(bad_slots)
                    st_chk = max(1, (s1 - s0) // 1600)
                    for k in range(9):
                        if not slot_present[k]:
                            continue
                        if float(sm["fit_err_deg"][k]) < 3.0:
                            if k not in bad_set:
                                # Preserve valid upright native mounting on unflagged slots so
                                # non-squat dance/VR bouts cannot overwrite healthy shins/torso.
                                if (not conf_use[k]) or (
                                    sm["up_count"] >= 15
                                    and float(np.percentile(r_adj[s0:s1:st_chk, k, 1, 1], 90)) > 0.70
                                ):
                                    L_use[k] = sm["L_native"][k]
                                    psi_use[k] = float(sm["psi_native"][k])
                                    conf_use[k] = True
                            elif not conf_use[k]:
                                # Guaranteed 180 deg correction for confirmed-flipped slot when batch mount unconfident
                                L_use[k] = sm["L_native"][k] @ rot_y_mat(math.pi)
                                psi_use[k] = float(wrap_rad(sm["psi_native"][k] + math.pi))
                                conf_use[k] = True
                sm["L_mount"] = L_use
                sm["psi"] = psi_use
                sm["mount_conf"] = conf_use
                src_tag = "batch_mount_flipfix" if bad_slots else "batch_mount"
                sm["mount_src"] = f"{src_tag}({int(np.sum(conf_use))}/{int(np.sum(slot_present))})"

    # Build per-rc live-gauge arrays for export bookkeeping & frame_aligned checks
    L_live_arr = np.zeros((n, 9, 3, 3), dtype=np.float64)
    psi_live_arr = np.zeros((n, 9), dtype=np.float64)
    mount_conf_arr = np.zeros((n, 9), dtype=bool)
    for sm in seg_meta:
        s0, s1 = sm["s0"], sm["s1"]
        L_live_arr[s0:s1] = sm["L_mount"][None, :, :, :]
        psi_live_arr[s0:s1] = sm["psi"][None, :]
        mount_conf_arr[s0:s1] = sm["mount_conf"][None, :]

    # Select ONE gravity-upright continuous physical base gauge (psi_base, L_base) across
    # all software resets (never straight-stick accel tilt fit; excludes unmounted/inverted pre-mounts).
    if explicit_mount_segs:
        base_pool = [seg_meta[j] for j in explicit_mount_segs]
    elif native_prior_segs:
        base_pool = [seg_meta[j] for j in native_prior_segs]
    else:
        best_nconf = max(int(np.sum(s["mount_conf"])) for s in seg_meta)
        base_pool = [s for s in seg_meta if int(np.sum(s["mount_conf"])) == best_nconf]
    anchor_sm = max(base_pool, key=lambda s: (int(np.sum(s["mount_conf"])), int(s["up_count"]), s["s1"] - s["s0"]))
    anchor_mount_src = str(anchor_sm["mount_src"])

    L_base = np.broadcast_to(np.eye(3, dtype=np.float64), (9, 3, 3)).copy()
    psi_base = np.zeros(9, dtype=np.float64)
    base_mount_conf = np.zeros(9, dtype=bool)
    for k in range(9):
        if not slot_present[k]:
            continue
        L_anc = anchor_sm["L_mount"][k]
        psi_base[k] = float(anchor_sm["psi"][k])
        base_mount_conf[k] = bool(anchor_sm["mount_conf"][k])
        u_cands = [sm["L_mount"][k, :, 1] for sm in base_pool if bool(sm["mount_conf"][k])]
        if len(u_cands) >= 2:
            u_med = _robust_median_unit_vec(u_cands)
            R_align = _align_unit_vec_so3(L_anc[:, 1], u_med)
            L_base[k] = project_so3(R_align @ L_anc)
        else:
            L_base[k] = L_anc.copy()

    # Gap-interpolate raw IMU streams once continuously across [0, n) (zero software-reset breaks)
    rr_clean = r_raw.copy()
    la_clean = a_raw.copy()
    for k in range(9):
        if not slot_present[k]:
            continue
        if not np.all(fresh_raw[:, k]):
            rr_clean[:, k] = slerp_so3_gaps(t, rr_clean[:, k], fresh_raw[:, k])
            la_clean[:, k] = interpolate_stale_vec(t, la_clean[:, k], fresh_raw[:, k])

    R_meas_0 = np.einsum("kij,nkjm,kml->nkil", rot_y_mat(psi_base), rr_clean, L_base)
    a_w_0 = np.einsum("kij,nkj->nki", rot_y_mat(psi_base), la_clean)
    L_mount_arr = np.broadcast_to(L_base[None, :, :, :], (n, 9, 3, 3)).copy()
    psi_arr = np.broadcast_to(psi_base[None, :], (n, 9)).copy()
    phys_imu_breaks_by_k = _detect_physical_imu_breaks(t, r_raw, conn, slot_present)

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
        "L_live": L_live_arr,
        "psi_live": psi_live_arr,
        "anchor_mount_src": anchor_mount_src,
        "base_mount_conf": base_mount_conf,
        "phys_imu_breaks_by_k": phys_imu_breaks_by_k,
        "mount_conf": mount_conf_arr,
        "global_stand_hmd_y": global_stand_hmd_y,
        "rc_segments": seg_meta,
        "accel_polarity_faults": accel_polarity_faults,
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
    include_com: bool = True,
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
    stack_42 = np.concatenate([a_use.reshape(n, 27), R_use.reshape(n, 81), p_nk, ph], axis=-1)
    filt_42 = zp_svf4(stack_42, t, fc_hz=4.2, gap_reset_s=0.15)
    a_f = filt_42[:, :27].reshape(n, 9, 3)
    r_f = filt_42[:, 27:108].reshape(n, 9, 3, 3)
    pnk_f = filt_42[:, 108:111]
    ph_f = filt_42[:, 111:114]
    k_f = central_d2_nonuniform(r_f, t, gap_reset_s=0.15)
    ah_f = central_d2_nonuniform(pnk_f, t, gap_reset_s=0.15)
    ah_hmd_f = central_d2_nonuniform(ph_f, t, gap_reset_s=0.15)

    tau40 = 1.0 / (2.0 * math.pi * 4.0)
    z_but = 0.7071067811865476
    rot_stack = np.concatenate([R_use.reshape(n, 81), rh.reshape(n, 9)], axis=-1)
    rot_f = zp_filtfilt_exact(rot_stack, t, tau40, zeta=z_but, gap_reset_s=0.15)
    r_zp4 = project_so3(rot_f[:, :81].reshape(n, 9, 3, 3))
    r_hmd_zp4 = project_so3(rot_f[:, 81:90].reshape(n, 3, 3))

    if include_com:
        tau09 = 1.0 / (2.0 * math.pi * 0.90)
        tau025 = 1.0 / (2.0 * math.pi * 0.25)
        com_in = np.concatenate([pnk_f, a_use[:, 2], R_use[:, 2].reshape(n, 9)], axis=-1)
        lp09 = zp_filtfilt_exact(com_in, t, tau09, zeta=z_but, gap_reset_s=0.15)
        lp025 = zp_filtfilt_exact(com_in, t, tau025, zeta=z_but, gap_reset_s=0.15)
        bp_com = lp09 - lp025
        ah_com = central_d2_nonuniform(bp_com[:, 0:3], t, gap_reset_s=0.15)
        a_com_ch = bp_com[:, 3:6]
        k_com_ch = central_d2_nonuniform(bp_com[:, 6:15].reshape(n, 3, 3), t, gap_reset_s=0.15)
    else:
        ah_com = None
        a_com_ch = None
        k_com_ch = None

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
        "ah_hmd_f": ah_hmd_f,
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

    # From the shared waist/chest joint up to the optical neck anchor.
    u_ch_top = u_arr[:, 1, 3:].copy()
    u_ch_top[:, 1] += bo["upperChestLength"] + bo["chestLength"]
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
    if half_fr <= 0 or not np.any(hit):
        return hit.copy()
    cs = np.concatenate(([0], np.cumsum(hit.astype(np.int32))))
    n = len(hit)
    idx = np.arange(n)
    lo = np.maximum(0, idx - half_fr)
    hi = np.minimum(n, idx + half_fr + 1)
    return (cs[hi] - cs[lo]) > 0


def _moving_mean(arr: np.ndarray, half_fr: int) -> np.ndarray:
    """Centered O(N) boxcar moving mean along axis 0."""
    if half_fr <= 0:
        return arr.copy()
    n = arr.shape[0]
    cs = np.concatenate([np.zeros((1,) + arr.shape[1:], dtype=np.float64), np.cumsum(arr, axis=0)], axis=0)
    idx = np.arange(n)
    lo = np.maximum(0, idx - half_fr)
    hi = np.minimum(n, idx + half_fr + 1)
    cnt = (hi - lo).astype(np.float64)
    while cnt.ndim < arr.ndim:
        cnt = cnt[..., None]
    return (cs[hi] - cs[lo]) / np.maximum(cnt, 1.0)


def _calc_walk_bout_dur(
    step_mask: np.ndarray,
    soft_mask: np.ndarray,
    ts: np.ndarray,
    dts: np.ndarray,
    max_gap_s: float = 0.25,
) -> np.ndarray:
    """Contiguous bout duration (s) for each frame inside a walking bout."""
    ns = len(step_mask)
    out = np.zeros(ns, dtype=np.float64)
    ir = 0
    while ir < ns:
        if not step_mask[ir]:
            ir += 1
            continue
        jr = ir
        ga = 0.0
        lt = ir
        while jr < ns and (step_mask[jr] or soft_mask[jr]) and ga <= max_gap_s:
            if step_mask[jr]:
                lt = jr
                ga = 0.0
            else:
                ga += float(dts[jr])
            jr += 1
        out[ir:lt + 1] = float(ts[lt] - ts[ir])
        ir = max(jr, lt + 1)
    return out


def _robust_weighted_mean_deg(vals: np.ndarray, weights: np.ndarray, c_scale: float = 5.0) -> float:
    """Weighted median initialization + 8-step Cauchy IRLS robust mean (deg)."""
    ok = np.isfinite(vals) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(ok):
        return 0.0
    v = vals[ok]
    w = weights[ok]
    order = np.argsort(v)
    vs, ws = v[order], w[order]
    cdf = np.cumsum(ws)
    mu = float(vs[np.searchsorted(cdf, 0.5 * cdf[-1])])
    for _ in range(8):
        r = (v - mu) / c_scale
        we = w / (1.0 + r * r)
        s = float(np.sum(we))
        if s <= 1e-12:
            break
        mu = float(np.sum(we * v) / s)
    return mu


def _solve_rts_1d_segment(
    bin_t: np.ndarray,
    bin_y: np.ndarray,
    bin_w: np.ndarray,
    q_drift_deg_per_sqrt_s: float = 0.14,
    cauchy_c_deg: float = 5.0,
    prior_val: float = 0.0,
    prior_ratio: float = 0.0,
) -> np.ndarray | None:
    """1D forward-backward banded RTS smoother with 5-iteration Cauchy IRLS on a single segment."""
    m_len = len(bin_t)
    if m_len == 0:
        return None
    obs_m = np.isfinite(bin_y) & np.isfinite(bin_w) & (bin_w > 0.0)
    if not np.any(obs_m):
        return None
    if m_len == 1:
        y0 = float(bin_y[0])
        if prior_ratio > 0.0:
            y0 = (y0 + prior_ratio * prior_val) / (1.0 + prior_ratio)
        return np.array([y0], dtype=np.float64)

    mu0 = _robust_weighted_mean_deg(bin_y[obs_m], bin_w[obs_m], c_scale=cauchy_c_deg)
    if prior_ratio > 0.0:
        mu0 = (mu0 + prior_ratio * prior_val) / (1.0 + prior_ratio)
    m_cur = np.full(m_len, mu0, dtype=np.float64)
    q_var_rate = max(1e-6, q_drift_deg_per_sqrt_s ** 2)
    dt_b = np.maximum(np.diff(bin_t), 1e-3)
    edge_prec = 1.0 / (q_var_rate * dt_b)

    for _ in range(5):
        w_eff = np.zeros(m_len, dtype=np.float64)
        r = np.where(obs_m, (bin_y - m_cur) / cauchy_c_deg, 0.0)
        w_eff[obs_m] = bin_w[obs_m] / (1.0 + r[obs_m] * r[obs_m])
        w_pr = (w_eff * prior_ratio) if prior_ratio > 0.0 else 0.0
        diag = w_eff + w_pr + 1e-8
        diag[:-1] += edge_prec
        diag[1:] += edge_prec
        rhs = np.where(obs_m, w_eff * bin_y, 0.0) + w_pr * prior_val + 1e-8 * mu0
        ab = np.zeros((3, m_len), dtype=np.float64)
        ab[0, 1:] = -edge_prec
        ab[1, :] = diag
        ab[2, :-1] = -edge_prec
        m_cur = linalg.solve_banded((1, 1), ab, rhs)
    return m_cur


def _l_mount_step_yaw_deg(L_pre: np.ndarray, L_post: np.ndarray) -> float:
    """Extract tilt-invariant bone-local yaw step Delta (deg) from dL = L_pre^T @ L_post."""
    dL = L_pre.T @ L_post
    s = float(dL[0, 2] - dL[2, 0])
    c = float(dL[0, 0] + dL[2, 2])
    if (s * s + c * c) < 1e-12:
        return 0.0
    return math.degrees(math.atan2(s, c))


def _fit_rts_mount_track(
    t_rel: np.ndarray,
    ts: np.ndarray,
    dts: np.ndarray,
    Q_k: np.ndarray,
    m_k: np.ndarray,
    is_leg: bool,
    handling_windows: list[tuple[float, float]],
    l_mount_cuts: list[float],
    q_flash_min: float = 0.60,
    q_drift_deg_per_sqrt_s: float = 0.14,
    cauchy_c_deg: float = 5.0,
    max_clamp_deg: float = 30.0,
    cum_yaw_full: np.ndarray | None = None,
    cum_yaw_50: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit smooth forward-backward RTS mounting trajectory per L_mount epoch, with smooth C1
    cosine ramps across per-tracker handling windows. When cum_yaw_full/cum_yaw_50 are provided,
    smooths in the algebraically transported physical gauge (m_phys = m_obs - cum_yaw) and
    transforms observed epochs back by +cum_yaw_full.

    Returns:
      (m_deg_full[n_sub], q_acc_50[ns])
    """
    n_sub = len(t_rel)
    ns = len(ts)
    m_out_k = np.zeros(n_sub, dtype=np.float64)
    q_acc_50 = np.zeros(ns, dtype=np.float64)
    if n_sub == 0 or ns == 0:
        return m_out_k, q_acc_50
    if cum_yaw_full is not None and cum_yaw_50 is None:
        idx_map = np.clip(np.searchsorted(t_rel, ts, side="left"), 0, n_sub - 1)
        cum_yaw_50 = cum_yaw_full[idx_map]

    dur = float(t_rel[-1])
    cuts_clean = sorted(set(float(ct) for ct in l_mount_cuts if 0.0 < float(ct) < dur))
    ep_bounds = [0.0] + cuts_clean + [dur + 1e-6]
    all_wins = _merge_time_windows(handling_windows)

    for ep_i in range(len(ep_bounds) - 1):
        e_lo = ep_bounds[ep_i]
        e_hi = ep_bounds[ep_i + 1]
        is_last_ep = ep_i == (len(ep_bounds) - 2)
        ep_full = (t_rel >= e_lo) & (t_rel <= e_hi if is_last_ep else t_rel < e_hi)
        ep_50 = (ts >= e_lo) & (ts <= e_hi if is_last_ep else ts < e_hi)
        if not np.any(ep_full) or not np.any(ep_50):
            continue

        ep_wins = _merge_time_windows(
            [(max(e_lo, lo), min(e_hi, hi)) for lo, hi in all_wins if hi > e_lo and lo < e_hi]
        )
        n_iv = len(ep_wins) + 1
        iv_lo = [e_lo if j == 0 else ep_wins[j - 1][1] for j in range(n_iv)]
        iv_hi = [e_hi if j == n_iv - 1 else ep_wins[j][0] for j in range(n_iv)]

        iv_vals: list[np.ndarray | None] = [None] * n_iv
        iv_start_deg: list[float | None] = [None] * n_iv
        iv_end_deg: list[float | None] = [None] * n_iv
        iv_full_masks: list[np.ndarray] = []

        for j in range(n_iv):
            s_lo, s_hi = iv_lo[j], iv_hi[j]
            is_last_iv = is_last_ep and (j == n_iv - 1)
            f_mask = ep_full & (t_rel >= s_lo) & (t_rel <= s_hi if is_last_iv else t_rel < s_hi)
            iv_full_masks.append(f_mask)
            if s_hi <= s_lo + 1e-6:
                continue

            m50 = ep_50 & (ts >= s_lo) & (ts <= s_hi if is_last_iv else ts < s_hi)
            idx_iv = np.where(m50)[0]
            if len(idx_iv) == 0:
                continue

            ts_iv = ts[idx_iv]
            dts_iv = dts[idx_iv]
            q_iv = Q_k[idx_iv]
            if cum_yaw_50 is not None:
                m_phys_raw = m_k[idx_iv] - cum_yaw_50[idx_iv]
                ok_iv = (q_iv >= q_flash_min) & np.isfinite(m_phys_raw)
                if not np.any(ok_iv):
                    continue
                w_mu = (q_iv[ok_iv] * q_iv[ok_iv]) * dts_iv[ok_iv]
                rad_ok = np.radians(m_phys_raw[ok_iv])
                s_mu = float(np.sum(w_mu * np.sin(rad_ok)))
                c_mu = float(np.sum(w_mu * np.cos(rad_ok)))
                mu0_phys = math.degrees(math.atan2(s_mu, c_mu)) if (s_mu * s_mu + c_mu * c_mu) > 1e-18 else 0.0
                m_iv = mu0_phys + wrap_deg(m_phys_raw - mu0_phys)
                c_anchor = float(np.median(cum_yaw_50[idx_iv]))
                prior_val = float(mu0_phys + wrap_deg(-c_anchor - mu0_phys))
            else:
                m_iv = m_k[idx_iv]
                ok_iv = (q_iv >= q_flash_min) & np.isfinite(m_iv)
                if not np.any(ok_iv):
                    continue
                prior_val = 0.0

            span_len = max(1e-3, s_hi - s_lo)
            if is_leg:
                bin_step = 1.00
                n_bins = max(1, int(math.ceil(span_len / bin_step)))
                bin_t = np.minimum(s_lo + (np.arange(n_bins, dtype=np.float64) + 0.5) * bin_step, s_hi)
                bidx_all = np.clip(((ts_iv - s_lo) / bin_step).astype(np.int64), 0, n_bins - 1)
                b_ok = bidx_all[ok_iv]
                q_ok = q_iv[ok_iv]
                m_ok = m_iv[ok_iv]
                dt_ok = dts_iv[ok_iv]
                dt_sum = np.bincount(b_ok, weights=dt_ok, minlength=n_bins)
                w_f = (q_ok * q_ok) * dt_ok
                w_sum = np.bincount(b_ok, weights=w_f, minlength=n_bins)
                my_sum = np.bincount(b_ok, weights=w_f * m_ok, minlength=n_bins)
                has_b = (dt_sum >= 0.08) & (w_sum > 1e-6)
                bin_y = np.full(n_bins, np.nan, dtype=np.float64)
                bin_w = np.zeros(n_bins, dtype=np.float64)
                bin_y[has_b] = my_sum[has_b] / w_sum[has_b]
                bin_w[has_b] = (w_sum[has_b] / 0.25) / (3.0 ** 2)
            else:
                bin_step = 0.20
                n_bins = max(1, int(math.floor(span_len / bin_step)) + 1)
                bin_t = np.minimum(s_lo + np.arange(n_bins, dtype=np.float64) * bin_step, s_hi)
                bidx_all = np.clip(np.round((ts_iv - s_lo) / bin_step).astype(np.int64), 0, n_bins - 1)
                b_ok = bidx_all[ok_iv]
                q_ok = q_iv[ok_iv]
                m_ok = m_iv[ok_iv]
                dt_ok = dts_iv[ok_iv]
                w_f = (q_ok * q_ok) * dt_ok
                w_sum = np.bincount(b_ok, weights=w_f, minlength=n_bins)
                my_sum = np.bincount(b_ok, weights=w_f * m_ok, minlength=n_bins)
                has_b = w_sum > 1e-6
                bin_y = np.full(n_bins, np.nan, dtype=np.float64)
                bin_w = np.zeros(n_bins, dtype=np.float64)
                bin_y[has_b] = my_sum[has_b] / w_sum[has_b]
                bin_w[has_b] = (w_sum[has_b] / bin_step) / (3.0 ** 2)

            if not np.any(has_b):
                continue

            prior_ratio = 0.0
            if is_leg:
                e_bout = float(np.sum(np.minimum(w_sum[has_b], 0.25)))
                prior_ratio = min((0.40 / max(e_bout, 1e-3)) ** 4, 1e6)

            m_bins = _solve_rts_1d_segment(
                bin_t,
                bin_y,
                bin_w,
                q_drift_deg_per_sqrt_s=q_drift_deg_per_sqrt_s,
                cauchy_c_deg=cauchy_c_deg,
                prior_val=prior_val,
                prior_ratio=prior_ratio,
            )
            if m_bins is None:
                continue

            if cum_yaw_full is None:
                m_bins = np.clip(m_bins, -max_clamp_deg, max_clamp_deg)
            acc_local = ok_iv & has_b[bidx_all]
            q_acc_50[idx_iv[acc_local]] = q_iv[acc_local] / (1.0 + prior_ratio)

            if np.any(f_mask):
                iv_vals[j] = np.interp(t_rel[f_mask], bin_t, m_bins)
            else:
                iv_vals[j] = np.array([float(m_bins[0])], dtype=np.float64)
            iv_start_deg[j] = float(m_bins[0])
            iv_end_deg[j] = float(m_bins[-1])

        valid_ivs = [j for j in range(n_iv) if iv_vals[j] is not None]
        if not valid_ivs:
            # Unobserved L_mount epoch stays strictly 0.0 relative to its own L_mount.
            continue

        # Within the same L_mount epoch, unobserved sub-intervals inherit from nearest observed neighbor
        for j in range(n_iv):
            if iv_vals[j] is not None:
                continue
            prev_ivs = [v for v in valid_ivs if v < j]
            next_ivs = [v for v in valid_ivs if v > j]
            if prev_ivs:
                fill_deg = float(iv_end_deg[prev_ivs[-1]])
            else:
                fill_deg = float(iv_start_deg[next_ivs[0]])
            cnt = int(np.sum(iv_full_masks[j]))
            iv_vals[j] = np.full(max(1, cnt), fill_deg, dtype=np.float64)
            iv_start_deg[j] = fill_deg
            iv_end_deg[j] = fill_deg

        for j in range(n_iv):
            f_mask = iv_full_masks[j]
            if np.any(f_mask):
                m_out_k[f_mask] = iv_vals[j]

        for j, (lo_tr, hi_tr) in enumerate(ep_wins):
            v_left = float(iv_end_deg[j])
            v_right = float(iv_start_deg[j + 1])
            if hi_tr > lo_tr:
                in_tr = ep_full & (t_rel >= lo_tr) & (t_rel <= hi_tr)
                if np.any(in_tr):
                    u = np.clip((t_rel[in_tr] - lo_tr) / max(hi_tr - lo_tr, 1e-6), 0.0, 1.0)
                    alpha = 0.5 - 0.5 * np.cos(math.pi * u)
                    dv = float(wrap_deg(v_right - v_left))
                    m_out_k[in_tr] = v_left + alpha * dv

        if cum_yaw_full is not None:
            m_out_k[ep_full] = wrap_deg(m_out_k[ep_full] + cum_yaw_full[ep_full])

    return np.clip(m_out_k, -max_clamp_deg, max_clamp_deg), np.clip(q_acc_50, 0.0, 1.0)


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
    diff = sxx - szz
    disc = math.sqrt(max(0.0, diff * diff + 4.0 * sxz * sxz))
    l1 = 0.5 * (tr + disc)
    l2 = max(0.0, 0.5 * (tr - disc))
    if abs(sxz) > 1e-12:
        vx = l1 - szz
        vz = sxz
    elif sxx >= szz:
        vx, vz = 1.0, 0.0
    else:
        vx, vz = 0.0, 1.0
    nrm = math.hypot(vx, vz)
    if nrm > 1e-12:
        vx /= nrm
        vz /= nrm
    else:
        vx, vz = 1.0, 0.0
    plan = math.sqrt(l1 / max(l2, 1e-12)) if l1 > 1e-12 else 0.0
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


def _merge_time_windows(windows: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort and merge overlapping or touching [lo, hi] intervals."""
    if not windows:
        return []
    ordered = sorted((float(lo), float(hi)) for lo, hi in windows if hi > lo)
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for lo, hi in ordered[1:]:
        p_lo, p_hi = merged[-1]
        if lo <= p_hi + 1e-6:
            merged[-1] = (p_lo, max(p_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _fit_handling_aware_mount_track(
    t_rel: np.ndarray,
    t_obs_a: list[float],
    m_obs_a: list[float],
    s_obs_a: list[float],
    t_obs_c: list[float],
    m_obs_c: list[float],
    s_obs_c: list[float],
    t_obs_b: list[float],
    m_obs_b: list[float],
    s_obs_b: list[float],
    is_torso: bool,
    obs_win_step: float,
    db_deg: float,
    max_clamp_deg: float,
    detect_twist: bool,
    handling_windows: list[tuple[float, float]],
    l_mount_cuts: list[float],
) -> tuple[np.ndarray, list[float], list[tuple[float, float]], list[tuple[float, float]], bool, bool, bool]:
    """Fit per-tracker axial mounting continuously across software resets, with smooth C1 cosine
    ramps across this tracker's own physical handling intervals (never affecting other trackers).

    Returns:
      (m_deg, used_obs_t, blind_splits[(t_split, jump_deg)], seg_bounds, used_a, used_c, used_b)
    """
    n_sub = len(t_rel)
    dur = float(t_rel[-1]) if n_sub > 0 else 0.0
    m_zero = np.zeros(n_sub, dtype=np.float64)

    # Build ordered transitions: (lo, hi, is_smooth_ramp)
    smooth_wins = _merge_time_windows(handling_windows)
    trans: list[tuple[float, float, bool]] = [(lo, hi, True) for lo, hi in smooth_wins]
    for tc in sorted(set(float(v) for v in l_mount_cuts)):
        if any(lo <= tc <= hi for lo, hi in smooth_wins):
            continue
        trans.append((tc, tc, False))
    trans.sort(key=lambda item: (item[0], item[1]))

    def _collect_segment_obs(lo_t: float, hi_t: float):
        if is_torso:
            pa = [
                (t_v, m_v, s_v)
                for t_v, m_v, s_v in zip(t_obs_a, m_obs_a, s_obs_a)
                if lo_t <= t_v <= hi_t
            ]
            pc = [
                (t_v, m_v, s_v)
                for t_v, m_v, s_v in zip(t_obs_c, m_obs_c, s_obs_c)
                if lo_t <= t_v <= hi_t
            ]
            ok_a = (len(pa) >= 3) and ((len(pa) * obs_win_step) >= 0.60)
            ok_c = (len(pc) >= 10) and ((len(pc) * obs_win_step) >= 2.00)
            if not (ok_a or ok_c):
                return None, None, None, 0.0, False, False, False
            pts: list[tuple[float, float, float]] = []
            if ok_a:
                pts.extend(pa)
            if ok_c:
                pts.extend(pc)
            pts.sort(key=lambda x: x[0])
            min_ev = 0.60 if ok_a else 2.00
            return (
                np.asarray([p[0] for p in pts], dtype=np.float64),
                np.asarray([p[1] for p in pts], dtype=np.float64),
                np.asarray([p[2] for p in pts], dtype=np.float64),
                min_ev,
                ok_a,
                ok_c,
                False,
            )
        pb = [
            (t_v, m_v, s_v)
            for t_v, m_v, s_v in zip(t_obs_b, m_obs_b, s_obs_b)
            if lo_t <= t_v <= hi_t
        ]
        ok_b = (len(pb) >= 10) and ((len(pb) * obs_win_step) >= 2.00)
        if not ok_b:
            return None, None, None, 0.0, False, False, False
        return (
            np.asarray([p[0] for p in pb], dtype=np.float64),
            np.asarray([p[1] for p in pb], dtype=np.float64),
            np.asarray([p[2] for p in pb], dtype=np.float64),
            2.00,
            False,
            False,
            True,
        )

    # Fast path: no per-tracker handling windows or L_0 cuts -> single pooled fit over [0, dur]
    if not trans:
        t_obs, m_obs, s_obs, min_ev, ua, uc, ub = _collect_segment_obs(-1e9, 1e9)
        if t_obs is None:
            return m_zero, [], [], [(0.0, dur + 1e-3)], False, False, False
        m_deg, t_spl, jump_deg = _fit_piecewise_mount_track(
            t_rel,
            t_obs,
            m_obs,
            s_obs,
            obs_win_step,
            db_deg=db_deg,
            min_ev_s=min_ev,
            max_clamp_deg=max_clamp_deg,
            detect_twist=detect_twist,
        )
        splits = [(float(t_spl), float(jump_deg))] if t_spl is not None else []
        bounds = [(0.0, float(t_spl)), (float(t_spl), dur + 1e-3)] if t_spl is not None else [(0.0, dur + 1e-3)]
        return m_deg, t_obs.tolist(), splits, bounds, ua, uc, ub

    # Partition [0, dur] into stationary intervals outside handling windows / L_0 cuts
    n_seg = len(trans) + 1
    seg_lo = [(-1e9 if j == 0 else trans[j - 1][1]) for j in range(n_seg)]
    seg_hi = [(1e9 if j == n_seg - 1 else trans[j][0]) for j in range(n_seg)]
    seg_vals: list[np.ndarray | None] = [None] * n_seg
    seg_start_deg: list[float | None] = [None] * n_seg
    seg_end_deg: list[float | None] = [None] * n_seg
    seg_masks: list[np.ndarray] = []
    used_obs_t: list[float] = []
    blind_splits: list[tuple[float, float]] = []
    bounds_out: list[tuple[float, float]] = []
    any_a = False
    any_c = False
    any_b = False

    for j in range(n_seg):
        lo_t, hi_t = seg_lo[j], seg_hi[j]
        if j == 0:
            s_mask = t_rel <= hi_t
        elif j == n_seg - 1:
            s_mask = t_rel >= lo_t
        else:
            s_mask = (t_rel >= lo_t) & (t_rel <= hi_t)
        seg_masks.append(s_mask)
        t_obs, m_obs, s_obs, min_ev, ua, uc, ub = _collect_segment_obs(lo_t, hi_t)
        if t_obs is None:
            continue
        any_a |= ua
        any_c |= uc
        any_b |= ub
        used_obs_t.extend(t_obs.tolist())
        t_eval = t_rel[s_mask] if np.any(s_mask) else np.array([max(0.0, lo_t)], dtype=np.float64)
        m_seg, t_spl, jump_deg = _fit_piecewise_mount_track(
            t_eval,
            t_obs,
            m_obs,
            s_obs,
            obs_win_step,
            db_deg=db_deg,
            min_ev_s=min_ev,
            max_clamp_deg=max_clamp_deg,
            detect_twist=detect_twist,
        )
        seg_vals[j] = m_seg
        seg_start_deg[j] = float(m_seg[0])
        seg_end_deg[j] = float(m_seg[-1])
        b_lo = max(0.0, lo_t)
        b_hi = min(dur + 1e-3, hi_t)
        if t_spl is not None:
            blind_splits.append((float(t_spl), float(jump_deg)))
            bounds_out.append((b_lo, float(t_spl)))
            bounds_out.append((float(t_spl), b_hi))
        else:
            bounds_out.append((b_lo, b_hi))

    valid_js = [j for j in range(n_seg) if seg_vals[j] is not None]
    if not valid_js:
        return m_zero, [], [], [(0.0, dur + 1e-3)], False, False, False

    # Assign each stationary interval to its L_mount epoch (broken only by non-smooth L_mount cuts)
    seg_epoch = [0] * n_seg
    ep_cur = 0
    for j in range(1, n_seg):
        if not trans[j - 1][2]:
            ep_cur += 1
        seg_epoch[j] = ep_cur

    # Unobserved stationary intervals inherit only within the same L_mount epoch (never across an L_mount cut)
    for j in range(n_seg):
        if seg_vals[j] is not None:
            continue
        same_ep_js = [v for v in valid_js if seg_epoch[v] == seg_epoch[j]]
        prev_js = [v for v in same_ep_js if v < j]
        next_js = [v for v in same_ep_js if v > j]
        if prev_js:
            fill_deg = float(seg_end_deg[prev_js[-1]])
        elif next_js:
            fill_deg = float(seg_start_deg[next_js[0]])
        else:
            fill_deg = 0.0
        cnt = int(np.sum(seg_masks[j]))
        seg_vals[j] = np.full(max(1, cnt), fill_deg, dtype=np.float64)
        seg_start_deg[j] = fill_deg
        seg_end_deg[j] = fill_deg

    m_out_k = np.zeros(n_sub, dtype=np.float64)
    for j in range(n_seg):
        s_mask = seg_masks[j]
        if np.any(s_mask):
            m_out_k[s_mask] = seg_vals[j]
    for j, (lo_tr, hi_tr, is_smooth) in enumerate(trans):
        v_left = float(seg_end_deg[j])
        v_right = float(seg_start_deg[j + 1])
        if is_smooth and hi_tr > lo_tr:
            in_tr = (t_rel >= lo_tr) & (t_rel <= hi_tr)
            if np.any(in_tr):
                u = np.clip((t_rel[in_tr] - lo_tr) / max(hi_tr - lo_tr, 1e-6), 0.0, 1.0)
                alpha = 0.5 - 0.5 * np.cos(math.pi * u)
                m_out_k[in_tr] = v_left + alpha * (v_right - v_left)

    if not bounds_out:
        bounds_out = [(0.0, dur + 1e-3)]
    return m_out_k, used_obs_t, blind_splits, bounds_out, any_a, any_c, any_b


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
    handling_windows_by_k: dict[int, list[tuple[float, float]]] | None = None,
    l_mount_cuts_by_k: dict[int, list[float]] | None = None,
    cum_yaw_full: np.ndarray | None = None,
    reset_adj_cuts_by_k: dict[int, list[float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Non-causal v2 continuous Leg (valgus-free knee-hinge Q_leg * q_ab + 1.0 s bouts) +
    Torso (planted co-planar lean + sustained progression walk Q_torso) + 1D smooth RTS
    trajectory mounting estimator for slots 0..6."""
    _ = aw_full, detect_twist
    n_sub = len(ts_full)
    m_out = np.zeros((n_sub, 7), dtype=np.float64)
    obs_out = np.zeros((n_sub, 7), dtype=np.float64)
    if n_sub < 20:
        return m_out, obs_out, []

    t_rel = ts_full - ts_full[0]
    dt_med = float(np.median(np.diff(t_rel))) if n_sub >= 2 else 0.00625

    stride = max(1, int(round(0.02 / max(dt_med, 1e-4))))
    idx_50 = np.arange(0, n_sub, stride)
    ns = len(idx_50)
    if ns < 15:
        return m_out, obs_out, []

    ts = t_rel[idx_50]
    dts = np.clip(np.diff(ts, prepend=ts[0] - 0.02), 1e-3, 0.25)
    dt50_med = float(np.median(dts))
    ph_d = ph_full[idx_50].astype(np.float64)
    rh_d = rh_full[idx_50].astype(np.float64)
    ri = R_full[idx_50, :7].astype(np.float64)

    gap_step = np.diff(ts, prepend=ts[0] - dt50_med) > 0.12
    gap_cs = np.cumsum(gap_step)
    is_gap_50 = _dilate_mask(gap_step, max(1, int(round(0.25 / max(dt50_med, 1e-3)))))

    hmd_ok = (~bad_full[idx_50]) & (~pause_full[idx_50]) & nat_ok_full[idx_50] & (~is_gap_50)
    tk_ok = np.zeros((ns, 7), dtype=bool)
    for k in range(7):
        if mode_6t and k == 1:
            continue
        if slot_present[k]:
            tk_ok[:, k] = fresh_full[idx_50, k] & (~bad_full[idx_50]) & (~is_gap_50)
    if mode_6t:
        tk_ok[:, 1] = tk_ok[:, 0]

    # Per-tracker L_mount epoch IDs and derivative-adjacency guards across software resets
    epoch_id_50 = np.zeros((ns, 7), dtype=np.int32)
    cut_adj_50 = np.zeros((ns, 7), dtype=bool)
    adj_cuts = reset_adj_cuts_by_k if reset_adj_cuts_by_k is not None else l_mount_cuts_by_k
    if adj_cuts:
        for k, cuts in adj_cuts.items():
            if not (0 <= k < 7) or not cuts:
                continue
            for ct in sorted(set(float(v) for v in cuts)):
                epoch_id_50[ts >= ct, k] += 1
                ic = int(np.searchsorted(ts, ct, side="left"))
                lo_c = max(0, ic - 2)
                hi_c = min(ns, ic + 2)
                cut_adj_50[lo_c:hi_c, k] = True
        if mode_6t:
            epoch_id_50[:, 1] = epoch_id_50[:, 0]
            cut_adj_50[:, 1] = cut_adj_50[:, 0]

    # Mask per-tracker physical handling windows out of ONLY that tracker's observations
    in_handle_50 = np.zeros((ns, 7), dtype=bool)
    in_handle_full = np.zeros((n_sub, 7), dtype=bool)
    if handling_windows_by_k:
        for k, wins in handling_windows_by_k.items():
            if not (0 <= k < 7) or not wins:
                continue
            for lo_r, hi_r in wins:
                in_handle_50[:, k] |= (ts >= lo_r) & (ts <= hi_r)
                in_handle_full[:, k] |= (t_rel >= lo_r) & (t_rel <= hi_r)

    dead_post_50 = dead_post_full[idx_50].copy()
    if np.any(dead_post_50):
        min_sust_fr = max(1, int(round(6.0 / max(dt50_med, 1e-3))))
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
            dead_post_50 |= _dilate_mask(sust_mask, max(1, int(round(1.50 / max(dt50_med, 1e-3)))))

    # Floor-invariant standing HMD height & h_ratio
    has_y_floor = (y_floor_m is not None) and math.isfinite(float(y_floor_m))
    min_stand_y = (float(y_floor_m) + 0.80) if has_y_floor else 0.80
    hmd_pos_nz = np.sum(ph_d * ph_d, axis=1) > 1e-6
    if math.isfinite(float(stand_hmd_fallback)) and float(stand_hmd_fallback) > min_stand_y:
        y_stand_ref = float(stand_hmd_fallback)
        has_stand = True
    elif np.any(hmd_ok & hmd_pos_nz):
        p95 = float(np.percentile(ph_d[hmd_ok & hmd_pos_nz, 1], 95))
        y_stand_ref = p95
        has_stand = p95 > min_stand_y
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

    # Centered SO(3) log angular velocity (zero half-step lag, guarded across gaps & L_mount cuts)
    om_loc = np.zeros((ns, 7, 3), dtype=np.float64)
    om_w = np.zeros((ns, 7, 3), dtype=np.float64)
    if ns >= 3:
        dt_c = ts[2:] - ts[:-2]
        ok_c = (dt_c > 1e-3) & (dt_c < 0.25) & (~is_gap_50[1:-1])
        dR_c = np.einsum("fkji,fkjl->fkil", ri[:-2], ri[2:])
        rv_c = so3_log_vec(dR_c)
        om_mid = rv_c / np.maximum(dt_c[:, None, None], 1e-3)
        om_mid[~ok_c] = 0.0
        om_mid[cut_adj_50[1:-1]] = 0.0
        om_loc[1:-1] = om_mid
        om_w[1:-1] = np.einsum("fkij,fkj->fki", ri[1:-1], om_loc[1:-1])
    om_mag_deg = np.degrees(np.linalg.norm(om_loc, axis=-1))

    om_sm = _moving_mean(om_loc, max(1, int(round(0.12 / max(dt50_med, 1e-3)))))
    om_hf_deg = np.degrees(np.linalg.norm(om_loc - om_sm, axis=-1))
    poked_torso = np.zeros((ns, 3), dtype=bool)
    half_poke = max(1, int(round(0.35 / max(dt50_med, 1e-3))))
    for k in range(3):
        hit = (~tk_ok[:, k]) | (om_mag_deg[:, k] > 210.0) | (om_hf_deg[:, k] > 75.0) | in_handle_50[:, k] | cut_adj_50[:, k]
        poked_torso[:, k] = _dilate_mask(hit, half_poke)

    hy = _hmd_yaw_rad_array(rh_d)
    oy = vertical_yaw_rad(ri)
    r_y = ri[:, :, 1, 1]
    ux_w = ri[:, :, 0, 1]
    uz_w = ri[:, :, 2, 1]
    hmd_roll_deg = np.abs(np.degrees(np.arcsin(np.clip(rh_d[:, 1, 0], -1.0, 1.0))))

    c_oy, s_oy = np.cos(-oy), np.sin(-oy)
    v_own_x = c_oy * ux_w + s_oy * uz_w
    v_own_z = -s_oy * ux_w + c_oy * uz_w

    # Centered +-0.20 s HMD velocity & turn rates
    h_lag = max(1, int(round(0.20 / max(dt50_med, 1e-3))))
    i0_v = np.maximum(0, np.arange(ns) - h_lag)
    i1_v = np.minimum(ns - 1, np.arange(ns) + h_lag)
    dt_v = ts[i1_v] - ts[i0_v]
    v_ok = (dt_v >= 0.15) & (gap_cs[i1_v] == gap_cs[i0_v]) & hmd_ok
    dt_vs = np.maximum(dt_v, 1e-3)
    vx = np.where(v_ok, (ph_d[i1_v, 0] - ph_d[i0_v, 0]) / dt_vs, 0.0)
    vy_h = np.where(v_ok, (ph_d[i1_v, 1] - ph_d[i0_v, 1]) / dt_vs, 0.0)
    vz = np.where(v_ok, (ph_d[i1_v, 2] - ph_d[i0_v, 2]) / dt_vs, 0.0)
    hmd_spd = np.hypot(vx, vz)
    wdir = np.arctan2(-vx, -vz)
    w_hy_deg = np.where(v_ok, np.degrees(wrap_rad(hy[i1_v] - hy[i0_v])) / dt_vs, 999.0)
    w_hp_deg = np.where(v_ok, np.degrees(wrap_rad(oy[i1_v, 0] - oy[i0_v, 0])) / dt_vs, 999.0)

    # 2.0 s sliding net horizontal HMD displacement & path straightness (rejects stationary hip sway/hops)
    p_xz = ph_d[:, [0, 2]]
    seg_step_xz = np.hypot(np.diff(p_xz[:, 0], prepend=p_xz[0, 0]), np.diff(p_xz[:, 1], prepend=p_xz[0, 1]))
    seg_step_xz = np.where(is_gap_50 | (~hmd_ok), 0.0, seg_step_xz)
    cs_path = np.cumsum(seg_step_xz)
    w_prog_half = max(1, int(round(1.00 / max(dt50_med, 1e-3))))
    j0_p = np.maximum(0, np.arange(ns) - w_prog_half)
    j1_p = np.minimum(ns - 1, np.arange(ns) + w_prog_half)
    p_ok = (ts[j1_p] - ts[j0_p] >= 1.40) & (gap_cs[j1_p] == gap_cs[j0_p]) & hmd_ok
    net_disp_2s = np.where(p_ok, np.hypot(p_xz[j1_p, 0] - p_xz[j0_p, 0], p_xz[j1_p, 1] - p_xz[j0_p, 1]), 0.0)
    path_len_2s = np.where(p_ok, cs_path[j1_p] - cs_path[j0_p], 1e9)
    path_eff_2s = net_disp_2s / np.maximum(path_len_2s, 0.05)

    # Nearest upright stance (forward + backward) and continuous upright streak
    strict_up = (
        hmd_ok
        & has_stand
        & (~dead_post_50)
        & np.all(tk_ok[:, :7], axis=1)
        & (np.min(r_y[:, :7], axis=1) > 0.86)
        & (np.max(om_mag_deg[:, :7], axis=1) < 65.0)
        & (h_ratio > 0.80)
    )
    dist_up_s = np.full(ns, 1e9, dtype=np.float64)
    hy_up_ref = hy.copy()
    if np.any(strict_up):
        fwd_t = np.full(ns, -1e9, dtype=np.float64)
        fwd_hy = np.zeros(ns, dtype=np.float64)
        lt, lhy = -1e9, 0.0
        for i in range(ns):
            if strict_up[i]:
                lt, lhy = float(ts[i]), float(hy[i])
            fwd_t[i], fwd_hy[i] = lt, lhy
        bwd_t = np.full(ns, 1e9, dtype=np.float64)
        bwd_hy = np.zeros(ns, dtype=np.float64)
        nt, nhy = 1e9, 0.0
        for i in range(ns - 1, -1, -1):
            if strict_up[i]:
                nt, nhy = float(ts[i]), float(hy[i])
            bwd_t[i], bwd_hy[i] = nt, nhy
        fd = ts - fwd_t
        bd = bwd_t - ts
        use_fwd = fd <= bd
        dist_up_s = np.where(use_fwd, fd, bd)
        hy_up_ref = np.where(use_fwd, fwd_hy, bwd_hy)

    up_streak_s = np.zeros(ns, dtype=np.float64)
    acc_st = 0.0
    for i in range(ns):
        if (not dead_post_50[i]) and (not is_gap_50[i]) and (r_y[i, 0] > 0.65):
            acc_st += float(dts[i])
        else:
            acc_st = 0.0
        up_streak_s[i] = acc_st

    # -----------------------------------------------------------------------
    # 1. LEGS v2: Q_leg(t) with m-invariant |mA - mB1| valgus-free gate
    #    (zero HMD walking-speed gate, zero 5.5 / 10 deg deadbands)
    # -----------------------------------------------------------------------
    Q_leg = np.zeros((ns, 4), dtype=np.float64)
    m_leg = np.full((ns, 4), np.nan, dtype=np.float64)
    leg_pairs = ((3, 5, 0, 2), (4, 6, 1, 3))
    tw_win_half = max(1, int(round(0.10 / max(dt50_med, 1e-3))))

    for th_k, sh_k, th_c, sh_c in leg_pairs:
        if not (slot_present[th_k] and slot_present[sh_k]):
            continue
        R_th = ri[:, th_k]
        R_sh = ri[:, sh_k]
        b_th = -R_th[:, :, 1]
        b_sh = -R_sh[:, :, 1]
        cos_phi = np.clip(np.einsum("fi,fi->f", b_th, b_sh), -1.0, 1.0)
        phi_deg = np.degrees(np.arccos(cos_phi))

        b_sh_in_th = np.einsum("fji,fj->fi", R_th, b_sh)
        b_th_in_sh = np.einsum("fji,fj->fi", R_sh, b_th)
        sin_phi = np.maximum(np.sin(np.radians(phi_deg)), 0.05)
        back_ok = _smoothstep_np((b_sh_in_th[:, 2] / sin_phi - 0.50) / 0.35)

        w_rel_w = om_w[:, sh_k] - om_w[:, th_k]
        w_rel_th = np.einsum("fji,fj->fi", R_th, w_rel_w)
        w_rel_sh = np.einsum("fji,fj->fi", R_sh, w_rel_w)
        wn = np.linalg.norm(w_rel_w, axis=-1)

        wy_max = np.maximum(np.abs(w_rel_th[:, 1]), np.abs(w_rel_sh[:, 1]))
        tw_inst = wy_max / np.maximum(wn, 1e-9)
        win_tw = _moving_mean(wy_max * wn, tw_win_half) / (_moving_mean(wn * wn, tw_win_half) + 1e-9)

        valid_pair = (
            tk_ok[:, th_k]
            & tk_ok[:, sh_k]
            & tk_ok[:, 0]
            & has_stand
            & (~dead_post_50)
            & (~in_handle_50[:, th_k])
            & (~in_handle_50[:, sh_k])
            & (~cut_adj_50[:, th_k])
            & (~cut_adj_50[:, sh_k])
            & (om_mag_deg[:, th_k] < 520.0)
            & (om_mag_deg[:, sh_k] < 520.0)
        )
        q_up = (
            _smoothstep_np((up_streak_s - 0.15) / 0.35)
            * _smoothstep_np((r_y[:, 0] - 0.65) / 0.20)
            * _smoothstep_np((r_y[:, th_k] - 0.35) / 0.25)
            * _smoothstep_np((r_y[:, sh_k] - 0.35) / 0.25)
            * _smoothstep_np((h_ratio - 0.52) / 0.22)
        )
        q_phi = _smoothstep_np((phi_deg - 14.0) / 8.0) * (1.0 - _smoothstep_np((phi_deg - 46.0) / 10.0))
        w_hinge = np.minimum(
            np.hypot(w_rel_th[:, 0], w_rel_th[:, 2]),
            np.hypot(w_rel_sh[:, 0], w_rel_sh[:, 2]),
        )
        q_hinge_spd = _smoothstep_np((w_hinge - 0.50) / 0.75)
        q_twist = (1.0 - _smoothstep_np((tw_inst - 0.05) / 0.25)) * (1.0 - _smoothstep_np((win_tw - 0.32) / 0.20))

        sgn_th = np.where(w_rel_th[:, 0] >= 0.0, 1.0, -1.0)
        sgn_sh = np.where(w_rel_sh[:, 0] >= 0.0, 1.0, -1.0)
        m_th = np.degrees(np.arctan2(sgn_th * w_rel_th[:, 2], np.abs(w_rel_th[:, 0]) + 1e-12))
        m_sh = np.degrees(np.arctan2(sgn_sh * w_rel_sh[:, 2], np.abs(w_rel_sh[:, 0]) + 1e-12))

        mB1_th = np.degrees(np.arctan2(-b_sh_in_th[:, 0], np.maximum(b_sh_in_th[:, 2], 1e-6)))
        mB1_sh = np.degrees(np.arctan2(b_th_in_sh[:, 0], np.maximum(-b_th_in_sh[:, 2], 1e-6)))
        diff_ab = np.maximum(np.abs(wrap_deg(m_th - mB1_th)), np.abs(wrap_deg(m_sh - mB1_sh)))
        q_ab = 1.0 - _smoothstep_np((diff_ab - 3.0) / 9.0)

        q_pair = valid_pair.astype(np.float64) * q_up * back_ok * q_phi * q_hinge_spd * q_twist * q_ab
        Q_leg[:, th_c] = q_pair
        Q_leg[:, sh_c] = q_pair
        m_leg[:, th_c] = np.where(q_pair > 0.01, m_th, np.nan)
        m_leg[:, sh_c] = np.where(q_pair > 0.01, m_sh, np.nan)

    # -----------------------------------------------------------------------
    # 2. TORSO v2: Hardened Q_lean (planted stance + whole-torso bend + co-planarity)
    #              and Q_walk (genuine forward progression + bilateral gait reversals)
    # -----------------------------------------------------------------------
    Q_lean = np.zeros((ns, 3), dtype=np.float64)
    m_lean = np.full((ns, 3), np.nan, dtype=np.float64)
    Q_walk = np.zeros((ns, 3), dtype=np.float64)
    m_walk = np.full((ns, 3), np.nan, dtype=np.float64)

    oy_yaw_50 = obs_yaw_full[idx_50, :7]
    sig_yaw_50 = sig_yaw_full[idx_50, :7]
    om_y_abs_sm = _moving_mean(np.abs(np.degrees(om_loc[:, :3, 1])), max(1, int(round(0.20 / max(dt50_med, 1e-3)))))
    wh_abs = np.abs(w_hy_deg)
    whp_abs = np.abs(w_hp_deg)
    tilt_torso_deg = np.degrees(np.arccos(np.clip(r_y[:, :3], -1.0, 1.0)))
    th_min_y = np.minimum(r_y[:, 3], r_y[:, 4])
    sh_min_y = np.minimum(r_y[:, 5], r_y[:, 6])

    # Bilateral planted-stance factor (rejects 1-leg stance / lifted ankle)
    leg_drop_L = 0.42 * r_y[:, 3] + 0.51 * r_y[:, 5]
    leg_drop_R = 0.42 * r_y[:, 4] + 0.51 * r_y[:, 6]
    leg_asym_cm = np.abs(leg_drop_L - leg_drop_R) * 100.0
    sh_asym = np.abs(r_y[:, 5] - r_y[:, 6])
    th_asym = np.abs(r_y[:, 3] - r_y[:, 4])
    q_planted = (
        tk_ok[:, 3].astype(np.float64)
        * tk_ok[:, 4].astype(np.float64)
        * tk_ok[:, 5].astype(np.float64)
        * tk_ok[:, 6].astype(np.float64)
        * _smoothstep_np((sh_min_y - 0.80) / 0.08)
        * (1.0 - _smoothstep_np((sh_asym - 0.06) / 0.08))
        * (1.0 - _smoothstep_np((th_asym - 0.10) / 0.10))
        * (1.0 - _smoothstep_np((leg_asym_cm - 4.0) / 5.0))
    )

    # Whole-torso bend engagement (6T omits absent Waist slot)
    q_engage = (
        _smoothstep_np((tilt_torso_deg[:, 0] - 12.0) / 6.0)
        * _smoothstep_np((tilt_torso_deg[:, 2] - 18.0) / 8.0)
    )
    if not mode_6t:
        q_engage = q_engage * _smoothstep_np((tilt_torso_deg[:, 1] - 16.0) / 8.0)

    q_head_level = 1.0 - _smoothstep_np((hmd_roll_deg - 8.0) / 10.0)

    # Strict torso bend co-planarity across Hip, (Waist), Chest, and HMD
    az_torso = np.arctan2(-ux_w[:, :3], -uz_w[:, :3])
    d_az_ch_hp = np.abs(np.degrees(wrap_rad(az_torso[:, 2] - az_torso[:, 0])))
    d_az_ch_wa = np.abs(np.degrees(wrap_rad(az_torso[:, 2] - az_torso[:, 1])))
    d_hy_hp = np.abs(np.degrees(wrap_rad(hy - oy[:, 0])))
    q_coplanar = (
        (1.0 - _smoothstep_np((d_hy_hp - 6.0) / 9.0))
        * (1.0 - _smoothstep_np((d_az_ch_hp - 7.0) / 9.0))
    )
    if not mode_6t:
        q_coplanar = q_coplanar * (1.0 - _smoothstep_np((d_az_ch_wa - 7.0) / 9.0))

    q_post_base = (
        hmd_ok.astype(np.float64)
        * float(has_stand)
        * (~dead_post_50).astype(np.float64)
        * _smoothstep_np((h_ratio - 0.45) / 0.15)
        * (1.0 - _smoothstep_np((dist_up_s - 6.0) / 4.0))
        * _smoothstep_np((th_min_y - 0.30) / 0.20)
        * q_planted
        * q_engage
        * q_head_level
        * q_coplanar
    )

    q_lean_frame = np.zeros((ns, 3), dtype=np.float64)
    for k in range(3):
        if (not slot_present[k]) or (mode_6t and k == 1):
            continue
        q_depth = _smoothstep_np((tilt_torso_deg[:, k] - 13.0) / 8.0) * (
            1.0 - _smoothstep_np((tilt_torso_deg[:, k] - 65.0) / 15.0)
        )
        q_no_tw = (
            (1.0 - _smoothstep_np((om_y_abs_sm[:, k] - 15.0) / 22.0))
            * (1.0 - _smoothstep_np((wh_abs - 20.0) / 24.0))
            * (1.0 - _smoothstep_np((whp_abs - 22.0) / 26.0))
        )
        d_az_hy = np.abs(np.degrees(wrap_rad(az_torso[:, k] - hy)))
        d_az_up = np.abs(np.degrees(wrap_rad(az_torso[:, k] - hy_up_ref)))
        q_az_k = (1.0 - _smoothstep_np((d_az_hy - 8.0) / 10.0)) * (1.0 - _smoothstep_np((d_az_up - 12.0) / 14.0))
        ok_k = tk_ok[:, k] & (~poked_torso[:, k]) & (~in_handle_50[:, k]) & (~cut_adj_50[:, k])
        q_lean_frame[:, k] = ok_k.astype(np.float64) * q_post_base * q_depth * q_no_tw * q_az_k

    # Walk cue v2: genuine forward/backward walking progression + bilateral thigh swing reversals
    c_h, s_h = np.cos(-hy), np.sin(-hy)
    dw_hy = np.abs(np.degrees(wrap_rad(wdir - hy)))
    walk_dir_err = np.minimum(dw_hy, 180.0 - dw_hy)
    walk_step_strict = (
        hmd_ok
        & has_stand
        & (~dead_post_50)
        & (h_ratio >= 0.80)
        & (np.abs(vy_h) <= 0.22)
        & (r_y[:, 0] >= 0.84)
        & (r_y[:, 2] >= 0.82)
        & (hmd_spd >= 0.38)
        & (walk_dir_err <= 16.0)
        & (wh_abs <= 24.0)
        & (whp_abs <= 28.0)
    )
    walk_step_soft = (
        hmd_ok
        & has_stand
        & (~dead_post_50)
        & (h_ratio >= 0.80)
        & (hmd_spd >= 0.28)
        & (wh_abs <= 26.0)
    )
    walk_bout_s = _calc_walk_bout_dur(walk_step_strict, walk_step_soft, ts, dts, max_gap_s=0.25)

    q_walk_base = (
        hmd_ok.astype(np.float64)
        * float(has_stand)
        * (~dead_post_50).astype(np.float64)
        * _smoothstep_np((h_ratio - 0.80) / 0.08)
        * (1.0 - _smoothstep_np((np.abs(vy_h) - 0.16) / 0.10))
        * _smoothstep_np((r_y[:, 0] - 0.82) / 0.08)
        * _smoothstep_np((r_y[:, 2] - 0.80) / 0.08)
        * _smoothstep_np((hmd_spd - 0.36) / 0.16)
        * _smoothstep_np((walk_bout_s - 0.90) / 0.40)
        * _smoothstep_np((net_disp_2s - 0.65) / 0.25)
        * _smoothstep_np((path_eff_2s - 0.78) / 0.12)
        * (1.0 - _smoothstep_np((walk_dir_err - 10.0) / 10.0))
        * (1.0 - _smoothstep_np((wh_abs - 18.0) / 14.0))
        * (1.0 - _smoothstep_np((whp_abs - 22.0) / 16.0))
    )

    bin_step_torso = 0.20
    tick_centers = np.arange(0.0, float(ts[-1]) + 1e-6, bin_step_torso)
    dt_mark_half = 0.105
    has_both_thighs = bool(slot_present[3] and slot_present[4])

    for tc in tick_centers:
        c_idx = int(np.clip(np.searchsorted(ts, tc, side="left"), 0, ns - 1))
        mark_sl = (ts >= tc - dt_mark_half) & (ts <= tc + dt_mark_half)
        if not np.any(mark_sl):
            continue

        # Lean-plane centered 1.6 s window (epoch-isolated per tracker)
        a0 = int(np.searchsorted(ts, tc - 0.80, side="left"))
        a1 = int(np.searchsorted(ts, tc + 0.80, side="right"))
        if a1 - a0 >= 6:
            for k in range(3):
                if (not slot_present[k]) or (mode_6t and k == 1):
                    continue
                ep_k = epoch_id_50[c_idx, k]
                qf_sl = q_lean_frame[a0:a1, k]
                va = (qf_sl > 0.08) & (tilt_torso_deg[a0:a1, k] >= 13.0) & (epoch_id_50[a0:a1, k] == ep_k)
                if int(np.sum(va)) < 5:
                    continue
                ax = v_own_x[a0:a1, k][va]
                az = v_own_z[a0:a1, k][va]
                w_a = qf_sl[va]
                sxx = float(np.sum(w_a * ax * ax))
                sxz = float(np.sum(w_a * ax * az))
                szz = float(np.sum(w_a * az * az))
                vx_a, vz_a, plan_a, _ = _svd2x2_mount_axis(sxx, sxz, szz)
                wsum = float(np.sum(w_a))
                mx_a = float(np.sum(w_a * ax) / max(wsum, 1e-9))
                mz_a = float(np.sum(w_a * az) / max(wsum, 1e-9))
                if mx_a * vx_a + mz_a * vz_a < 0.0:
                    vx_a, vz_a = -vx_a, -vz_a
                m_a_deg = math.degrees(math.atan2(vx_a, -vz_a))
                if abs(m_a_deg) > 45.0:
                    continue
                q_aniso = float(_smoothstep_np((plan_a - 2.4) / 3.2)) * float(
                    _smoothstep_np((math.hypot(mx_a, mz_a) - 0.18) / 0.12)
                )
                if q_aniso <= 0.01:
                    continue
                mark_k = mark_sl & (epoch_id_50[:, k] == ep_k)
                q_eff_sl = q_lean_frame[mark_k, k] * q_aniso
                upd = q_eff_sl > Q_lean[mark_k, k]
                if np.any(upd):
                    idx_upd = np.where(mark_k)[0][upd]
                    Q_lean[idx_upd, k] = q_eff_sl[upd]
                    m_lean[idx_upd, k] = m_a_deg

        # Walk torso centered 2.5 s window (requires both thighs active + sagittal swing reversals)
        b0 = int(np.searchsorted(ts, tc - 1.25, side="left"))
        b1 = int(np.searchsorted(ts, tc + 1.25, side="right"))
        if has_both_thighs and (b1 - b0 >= 18):
            wc_f = (
                (q_walk_base[b0:b1] > 0.25)
                & tk_ok[b0:b1, 3]
                & tk_ok[b0:b1, 4]
                & (oy_yaw_50[b0:b1, 3] >= 0.70)
                & (oy_yaw_50[b0:b1, 4] >= 0.70)
                & (sig_yaw_50[b0:b1, 3] <= 6.5)
                & (sig_yaw_50[b0:b1, 4] <= 6.5)
            )
            if int(np.sum(wc_f)) >= 18:
                both_rev = True
                for tk in (3, 4):
                    seq = om_loc[b0:b1, tk, 0][wc_f]
                    seq_nz = seq[np.abs(seq) >= 0.35]
                    if len(seq_nz) < 3 or int(np.sum(np.diff(np.sign(seq_nz)) != 0)) < 1:
                        both_rev = False
                        break
                if both_rev:
                    th_sw: list[float] = []
                    th_pvs: list[float] = []
                    for tk in (3, 4):
                        uy = ri[b0:b1, tk, :, 1][wc_f]
                        uxh = c_h[b0:b1][wc_f] * uy[:, 0] + s_h[b0:b1][wc_f] * uy[:, 2]
                        uzh = -s_h[b0:b1][wc_f] * uy[:, 0] + c_h[b0:b1][wc_f] * uy[:, 2]
                        dx = uxh - float(np.mean(uxh))
                        dz = uzh - float(np.mean(uzh))
                        vx_p, vz_p, pv, l1_u = _svd2x2_mount_axis(
                            float(np.sum(dx * dx)), float(np.sum(dx * dz)), float(np.sum(dz * dz))
                        )
                        if vz_p > 0.0:
                            vx_p, vz_p = -vx_p, -vz_p
                        if pv >= 2.2 and l1_u >= 0.05:
                            ang_sw = math.atan2(-vx_p, -vz_p)
                            if abs(math.degrees(ang_sw)) <= 22.0:
                                th_sw.append(ang_sw)
                                th_pvs.append(pv)
                    if len(th_sw) == 2:
                        lr_diff = abs(math.degrees(float(wrap_rad(th_sw[0] - th_sw[1]))))
                        if lr_diff <= 14.0:
                            th_bias = 0.5 * (th_sw[0] + th_sw[1])
                            q_th_sync = float(_smoothstep_np((min(th_pvs) - 2.0) / 2.5)) * float(
                                1.0 - _smoothstep_np((lr_diff - 6.0) / 8.0)
                            )
                            for k in range(3):
                                if (not slot_present[k]) or (mode_6t and k == 1):
                                    continue
                                ep_k = epoch_id_50[c_idx, k]
                                wk = (
                                    wc_f
                                    & (epoch_id_50[b0:b1, k] == ep_k)
                                    & tk_ok[b0:b1, k]
                                    & (~poked_torso[b0:b1, k])
                                    & (~in_handle_50[b0:b1, k])
                                    & (oy_yaw_50[b0:b1, k] >= 0.70)
                                    & (sig_yaw_50[b0:b1, k] <= 6.5)
                                )
                                if int(np.sum(wk)) < 18:
                                    continue
                                mc_deg = math.degrees(
                                    float(wrap_rad(float(np.median(wrap_rad(oy[b0:b1, k][wk] - hy[b0:b1][wk]))) - th_bias))
                                )
                                if abs(mc_deg) > 45.0:
                                    continue
                                mark_k = mark_sl & (epoch_id_50[:, k] == ep_k)
                                q_k_sl = (
                                    q_walk_base[mark_k]
                                    * q_th_sync
                                    * (tk_ok[mark_k, k] & (~poked_torso[mark_k, k]) & (~in_handle_50[mark_k, k])).astype(np.float64)
                                    * _smoothstep_np((oy_yaw_50[mark_k, k] - 0.65) / 0.25)
                                )
                                upd = q_k_sl > Q_walk[mark_k, k]
                                if np.any(upd):
                                    idx_upd = np.where(mark_k)[0][upd]
                                    Q_walk[idx_upd, k] = q_k_sl[upd]
                                    m_walk[idx_upd, k] = mc_deg

    use_lean = Q_lean >= Q_walk
    Q_torso = np.where(use_lean, Q_lean, Q_walk)
    m_torso = np.where(use_lean, m_lean, m_walk)
    Q_all = np.concatenate([Q_torso, Q_leg], axis=1)
    m_all = np.concatenate([m_torso, m_leg], axis=1)

    # -----------------------------------------------------------------------
    # 3. Per-tracker smooth forward-backward RTS trajectories (split cleanly
    #    on handling windows & > 2 deg L_mount cuts; never crossing L_mount cuts)
    # -----------------------------------------------------------------------
    frame_map = np.clip((np.arange(n_sub) + stride // 2) // stride, 0, ns - 1)
    cum_yaw_50 = cum_yaw_full[idx_50] if cum_yaw_full is not None else None
    for k in range(7):
        if (not slot_present[k]) or (mode_6t and k == 1):
            continue
        wins_k = handling_windows_by_k.get(k, []) if handling_windows_by_k else []
        cuts_k = l_mount_cuts_by_k.get(k, []) if l_mount_cuts_by_k else []
        m_deg_k, q_acc_50_k = _fit_rts_mount_track(
            t_rel,
            ts,
            dts,
            Q_all[:, k],
            m_all[:, k],
            is_leg=(k >= 3),
            handling_windows=wins_k,
            l_mount_cuts=cuts_k,
            q_flash_min=0.60,
            q_drift_deg_per_sqrt_s=0.14,
            cauchy_c_deg=5.0,
            max_clamp_deg=30.0,
            cum_yaw_full=(cum_yaw_full[:, k] if cum_yaw_full is not None else None),
            cum_yaw_50=(cum_yaw_50[:, k] if cum_yaw_50 is not None else None),
        )
        m_out[:, k] = m_deg_k
        obs_k_full = q_acc_50_k[frame_map]
        obs_k_full *= (
            fresh_full[:, k] & (~bad_full) & (~pause_full) & (~dead_post_full) & (~in_handle_full[:, k])
        ).astype(np.float64)
        obs_out[:, k] = np.clip(obs_k_full, 0.0, 1.0)

    return m_out, obs_out, []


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
    y_floor_m: float | None = None,
    attachment_events: list[dict[str, Any]] | None = None,
    L_base: np.ndarray | None = None,
    w_dcs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Solve non-causal clean-window mounting (1D torso 0..2, full 3D SO(3) legs 3..6)
    continuously across software resets, with per-tracker smooth ramps across handling windows."""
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

    t0 = float(t[0]) if n > 0 else 0.0
    handling_windows_by_k: dict[int, list[tuple[float, float]]] = {}
    for ev in normalize_attachment_events(attachment_events):
        k = ATT_NAMES.index(ev["tracker"])
        if 0 <= k < 7:
            handling_windows_by_k.setdefault(k, []).append((float(ev["start_s"]) - t0, float(ev["end_s"]) - t0))

    # Transport L_0 software-reset yaw steps algebraically into one unified physical gauge
    # while keeping finite-difference/window isolation at any > 0.25 deg L_src reset boundary.
    L_src = sess["L_mount"] if L_base is None else L_base
    cum_yaw_full = np.zeros((n, 7), dtype=np.float64)
    reset_adj_cuts_by_k: dict[int, list[float]] = {}
    for sp in sub_spans:
        s0 = int(sp["s0"])
        if s0 <= 0 or s0 >= n:
            continue
        for k in range(7):
            if not slot_present[k] or (mode_6t and k == 1):
                continue
            L_pre = L_src[s0 - 1, k]
            L_post = L_src[s0, k]
            dy_step = _l_mount_step_yaw_deg(L_pre, L_post)
            if abs(dy_step) > 1e-9:
                cum_yaw_full[s0:, k] += dy_step
            if float(geodesic_deg(L_pre, L_post)) > 0.25:
                reset_adj_cuts_by_k.setdefault(k, []).append(float(t[s0] - t0))
    if mode_6t:
        cum_yaw_full[:, 1] = cum_yaw_full[:, 0]

    m_ref_deg = np.zeros((n, 9), dtype=np.float64)
    obs_mount_clean = np.zeros((n, 9), dtype=np.float64)
    shift_events: list[dict[str, Any]] = []

    bo = sess["bo"]
    exp_body_h = float(np.clip(
        bo["upperLegLength"] + bo["lowerLegLength"] + bo["hipLength"] + bo["waistLength"]
        + bo["chestLength"] + bo["upperChestLength"] + bo["neckLength"] + 0.02,
        1.10,
        2.20,
    ))

    m_sub, obs_sub, sp_shifts = _estimate_span_offline_mounting(
        t,
        ph,
        rh,
        R_aligned,
        aw_aligned,
        fresh_raw,
        nat_ok_all,
        pause_all,
        bad_global,
        dead_post_all,
        obs_yaw_full,
        sig_yaw_full,
        slot_present,
        mode_6t,
        stand_hmd_y,
        detect_twist=detect_strap_shifts,
        y_floor_m=y_floor_m,
        expected_body_height_m=exp_body_h,
        handling_windows_by_k=handling_windows_by_k,
        l_mount_cuts_by_k={},
        cum_yaw_full=cum_yaw_full,
        reset_adj_cuts_by_k=reset_adj_cuts_by_k,
    )
    m_ref_deg[:, :3] = m_sub[:, :3]
    obs_mount_clean[:, :3] = obs_sub[:, :3]

    # The heading, lever and confidence fits use one common observation
    # chart. Only the subsequent supported solve may assign physical motion.
    M_leg, m_leg_deg, obs_leg, _, _ = fit_leg_observation_chart(
        sess,
        R_aligned,
        dead_post_all,
        attachment_events=attachment_events,
        w_dcs=w_dcs,
        detect_strap_shifts=detect_strap_shifts,
    )
    m_ref_deg[:, 3:7] = m_leg_deg
    obs_mount_clean[:, 3:7] = obs_leg

    for sh in sp_shifts:
        t_ev = float(t0 + sh["t_rel_s"])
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

    M_mount = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 9, 3, 3)).copy()
    for k in range(3):
        if slot_present[k] and not (mode_6t and k == 1):
            M_mount[:, k] = rot_y_mat(-np.radians(m_ref_deg[:, k]))
    if mode_6t:
        M_mount[:, 1] = M_mount[:, 0]
    M_mount[:, 3:7] = M_leg[:, 3:7]

    return M_mount, m_ref_deg, obs_mount_clean, shift_events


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


def _detect_boundary_imu_breaks(
    sess: dict[str, Any],
    b_pre: int,
    b_post: int,
) -> np.ndarray:
    """Return per-tracker bool mask where physical IMU raw orientation continuity broke across b_pre -> b_post."""
    breaks = np.zeros(9, dtype=bool)
    n = int(sess["n"])
    if b_pre < 0 or b_post >= n or b_pre >= b_post:
        return breaks
    t = sess["t"]
    r_raw = sess.get("r_raw")
    raw = sess.get("raw") or {}
    imu_conn = raw.get("imu_connected")
    if r_raw is None or imu_conn is None:
        return breaks
    slot_present = sess["slot_present"]
    imu_conn_b = np.asarray(imu_conn, dtype=bool)
    lo_search = int(np.searchsorted(t, float(t[b_pre]) - 2.0, side="left"))
    hi_search = int(np.searchsorted(t, float(t[b_post]) + 2.0, side="right"))

    for k in range(9):
        if not slot_present[k]:
            continue
        pre_ok = np.flatnonzero(imu_conn_b[lo_search:b_pre + 1, k])
        post_ok = np.flatnonzero(imu_conn_b[b_post:hi_search, k])
        if len(pre_ok) == 0 or len(post_ok) == 0:
            breaks[k] = True
            continue
        i_pre = lo_search + int(pre_ok[-1])
        i_post = b_post + int(post_ok[0])
        dt_b = max(0.005, float(t[i_post] - t[i_pre]))
        # Sustained disconnect (> 1.0 s) across boundary indicates potential IMU reboot
        if dt_b > 1.0 and not bool(np.all(imu_conn_b[i_pre:i_post + 1, k])):
            breaks[k] = True
            continue
        ang_jump_deg = float(geodesic_deg(r_raw[i_pre, k], r_raw[i_post, k]))
        if ang_jump_deg > max(15.0, 1200.0 * dt_b):
            breaks[k] = True
    return breaks


def _compute_robust_continuity_Q(
    mu_pre_rad: np.ndarray,
    L_pre: np.ndarray,
    mu_post_rad: np.ndarray,
    L_post: np.ndarray,
    delta_hw_rad: np.ndarray,
    dt_gap_s: float,
    step_active: bool,
    l_mount_diff_deg: np.ndarray | None = None,
    imu_break_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute diagonal Cauchy + Bayesian-mixture continuity covariance across a software reset.

    Software resets (yaw, mounting, full, proportion) preserve physical r_raw continuity,
    so a_w_0 = Ry(psi) @ a_raw shifts by exact delta_hw regardless of L_0 changes.
    Only an actual per-tracker IMU disconnect/reboot (imu_break_mask[k]) forces slip_var;
    otherwise the Cauchy + Bayesian slip mixture evaluates kinematic continuity per tracker.
    """
    _ = l_mount_diff_deg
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
        if imu_break_mask is not None and bool(imu_break_mask[k]):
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
    """Group all contiguous software-reset spans into one continuous physical chain."""
    chains: list[list[int]] = []
    for i, sp in enumerate(sub_spans):
        is_yaw_cont = (
            bool(chains)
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
    imu_break_list: list[np.ndarray] = []
    for r in range(S - 1):
        b_pre = int(chain_spans[r]["s1"]) - 1
        b_post = int(chain_spans[r + 1]["s0"])
        delta_hw_list.append(wrap_rad(psi_arr[b_post] - psi_arr[b_pre]))
        l_diff_list.append(np.array(
            [float(geodesic_deg(L_arr[b_pre, k], L_arr[b_post, k])) for k in range(9)],
            dtype=np.float64,
        ))
        imu_break_list.append(_detect_boundary_imu_breaks(sess, b_pre, b_post))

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
                cur_mu, cur_L = _assimilate_info_linear(mu_pre, L_pre, np.zeros(9, dtype=np.float64), L_rst_use if chain_spans[s]["mount_src"].startswith("explicit_") else np.zeros_like(L_rst_use))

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
                    mu_b_all[s + 1][0], L_b_all[s + 1][0], np.zeros(9, dtype=np.float64), L_rst_use if chain_spans[s+1]["mount_src"].startswith("explicit_") else np.zeros_like(L_rst_use)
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
            imu_break_mask=imu_break_list[r],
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
            imu_break_mask=imu_break_list[r],
        ))

    mu_f_all, L_f_all, mu_bp_all, L_bp_all, _ = _run_unified_fb(Q_rob_2, use_reset_prior=True)
    for s, sp in enumerate(chain_spans):
        th_sm, sig_sm = _fuse_fb_smooth_chain(mu_f_all[s], L_f_all[s], mu_bp_all[s], L_bp_all[s])
        sp["rec"]["theta_smooth_deg"] = wrap_deg(th_sm * RAD2DEG)
        sp["rec"]["sigma_smooth_deg"] = sig_sm
        sp["rec"]["obs_state"] = _recompute_obs_state_from_sigma(sp["rec"])


# ---------------------------------------------------------------------------
# Reference v3.1 Fix B: 1D Circular Multimodal HMM Arm Yaw Smoother on S^1
# ---------------------------------------------------------------------------

_ARM_HMM_K_GRID = 360                # 1.0 deg circular grid on S^1 (sub-deg continuous mean)
_ARM_HMM_DT_BIN_S = 8.0              # non-overlapping bin matching shoulder-pose correlation time (s)
_ARM_HMM_TILT_MIN_DEG = 22.0         # min upper-arm tilt from vertical (horizontal lever guard)
_ARM_HMM_BEND_MIN_DEG = 40.0         # min triangle elbow flexion angle (reject straight-arm pin)
_ARM_HMM_D_SPAN_MIN_M = 0.08         # min d_max - d_min radial yaw modulation (m)
_ARM_HMM_D_REACH_MARGIN_M = 0.03     # max allowable reach overshoot/undershoot vs d_eff (m)
_ARM_HMM_CAUCHY_DELTA_M = 0.055      # per-frame robust Cauchy residual scale (m)
_ARM_HMM_SIGMA_GEOM_M = 0.040        # scapular protraction + shoulder FK modeling std (m)
_ARM_HMM_SIGMA_D_MARG_M = 0.035      # posture-dependent d_eff + wrist-flexion + protraction marginalization std (m)
_ARM_HMM_TAU_CORR_S = 8.0            # shoulder-posture correlation time (s) -> w_max_bin = 1.0
_ARM_HMM_Q_DEG_RT_S = 0.30           # uniform IMU yaw random walk (deg/sqrt(s))
_ARM_HMM_RST_CONT_SIG_DEG = 0.50     # reset boundary continuity std (deg)
_ARM_HMM_RST_P_SLIP = 0.005          # rare physical slip-mixture weight across yaw resets
_ARM_HMM_RST_SLIP_SIG_DEG = 45.0     # slip std (deg)
_ARM_HMM_RST_PRIOR_SIG_DEG = 35.0    # wide reset prior (deg)
_ARM_HMM_GRIP_CTRL_M = 0.095         # controller grip center offset past wrist (m)
_ARM_HMM_GRIP_CTRL_SIG_M = 0.025     # controller grip prior std (m)
_ARM_HMM_GRIP_HAND_M = 0.015         # optical hand tracking offset past wrist (m)
_ARM_HMM_GRIP_HAND_SIG_M = 0.025     # optical hand prior std (m)
_ARM_HMM_MAX_HAND_SPD_MS = 4.5       # controller teleport rejection speed threshold (m/s)
_ARM_HMM_SIG_MIN_DEG = 2.5           # posterior circular std floor (deg)
_ARM_HMM_SIG_MAX_DEG = 45.0          # posterior circular std ceiling (deg)
_ARM_HMM_PEAK_TOL_NATS = 4.0         # local peak tolerance vs bin max for branch-consistent Schur (nats)


def _logsumexp_1d(a: np.ndarray) -> float:
    """Numerically stable 1D log-sum-exp."""
    m = float(np.max(a))
    if not math.isfinite(m):
        return -math.inf
    return m + math.log(max(float(np.sum(np.exp(a - m))), 1e-300))


def _circular_convolve_log(log_p: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Exact circular convolution of normalized distribution exp(log_p) with kernel (sum=1) in log domain."""
    m = float(np.max(log_p))
    if not math.isfinite(m):
        return np.full_like(log_p, -math.log(len(log_p)))
    p = np.exp(log_p - m)
    conv = np.fft.irfft(np.fft.rfft(p) * np.fft.rfft(kernel), n=len(p))
    conv = np.maximum(conv, 1e-300)
    out = np.log(conv) + m
    return out - _logsumexp_1d(out)


def _make_wrapped_gaussian_kernel(
    K: int,
    shift_rad: float,
    sigma_rad: float,
    p_slip: float = 0.0,
    slip_sig_rad: float = 0.785,
) -> np.ndarray:
    """Wrapped Gaussian (plus optional slip-mixture) kernel on S^1 centered at shift_rad."""
    dphi = 2.0 * math.pi / K
    ang = np.arange(K, dtype=np.float64) * dphi
    d1 = wrap_rad(ang - shift_rad)
    s2 = max(sigma_rad, 0.25 * dphi) ** 2
    g = (
        np.exp(-0.5 * (d1 * d1) / s2)
        + np.exp(-0.5 * ((d1 + 2.0 * math.pi) ** 2) / s2)
        + np.exp(-0.5 * ((d1 - 2.0 * math.pi) ** 2) / s2)
    )
    g /= max(float(np.sum(g)), 1e-300)
    if p_slip > 0.0:
        ss2 = max(slip_sig_rad, dphi) ** 2
        gs = (
            np.exp(-0.5 * (d1 * d1) / ss2)
            + np.exp(-0.5 * ((d1 + 2.0 * math.pi) ** 2) / ss2)
            + np.exp(-0.5 * ((d1 - 2.0 * math.pi) ** 2) / ss2)
        )
        gs /= max(float(np.sum(gs)), 1e-300)
        g = (1.0 - p_slip) * g + p_slip * gs
        g /= max(float(np.sum(g)), 1e-300)
    return g


def _detect_ctrl_optical_glitch_mask(
    t_sub: np.ndarray,
    hand_pos: np.ndarray,
    hand_rot: np.ndarray | None,
    nat_conn: np.ndarray,
    freeze_min_s: float = 0.060,
    jump_min_m: float = 0.05,
    jump_max_mps: float = 4.5,
    jump_max_dt_s: float = 0.25,
    pad_s: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rate-invariant G1 optical freeze and G2 raw pre-filter jump detector with +-pad_s wall-clock dilation.

    Returns (frozen_mask, jump_mask, glitch_pad_mask) as bool[n] arrays.
    """
    n = len(t_sub)
    frozen_mask = np.zeros(n, dtype=bool)
    jump_mask = np.zeros(n, dtype=bool)
    if n < 2:
        return frozen_mask, jump_mask, np.zeros(n, dtype=bool)

    conn_b = np.asarray(nat_conn, dtype=bool)
    pos_f = np.asarray(hand_pos, dtype=np.float64)
    valid_c = conn_b & np.all(np.isfinite(pos_f), axis=1)

    dt = np.diff(t_sub)
    pair_ok = valid_c[:-1] & valid_c[1:] & (dt >= 0.0) & (dt <= jump_max_dt_s)
    if not np.any(pair_ok):
        return frozen_mask, jump_mask, np.zeros(n, dtype=bool)

    pos_safe = np.where(valid_c[:, None], pos_f, 0.0)
    dp_norm = np.linalg.norm(pos_safe[1:] - pos_safe[:-1], axis=1)

    # G1: Bit-identical optical freeze (antipodal-safe quaternion check when hand_rot is finite)
    same_pos_only = dp_norm < 1e-6
    if hand_rot is not None:
        rot_f = np.asarray(hand_rot, dtype=np.float64)
        if rot_f.ndim == 2 and rot_f.shape == (n, 4):
            rot_fin = np.all(np.isfinite(rot_f), axis=1)
            rot_pair_ok = rot_fin[:-1] & rot_fin[1:]
            rot_safe = np.where(rot_fin[:, None], rot_f, 0.0)
            dq_min = np.minimum(
                np.linalg.norm(rot_safe[1:] - rot_safe[:-1], axis=1),
                np.linalg.norm(rot_safe[1:] + rot_safe[:-1], axis=1),
            )
            same_with_rot = (dp_norm < 1e-7) & (dq_min < 1e-7)
            same_edge = pair_ok & np.where(rot_pair_ok, same_with_rot, same_pos_only)
        else:
            same_edge = pair_ok & same_pos_only
    else:
        same_edge = pair_ok & same_pos_only

    if np.any(same_edge):
        padded = np.empty(n + 1, dtype=bool)
        padded[0] = False
        padded[-1] = False
        padded[1:-1] = same_edge
        edges_d = np.diff(padded.astype(np.int8))
        r_starts = np.where(edges_d == 1)[0]
        r_ends = np.where(edges_d == -1)[0]
        for i0, i1 in zip(r_starts, r_ends):
            if float(t_sub[int(i1)] - t_sub[int(i0)]) >= (freeze_min_s - 1e-9):
                frozen_mask[int(i0) : int(i1) + 1] = True

    # G2: Raw pre-filter optical position jump (mark both endpoints)
    jump_thr = np.maximum(jump_min_m, jump_max_mps * dt)
    jump_edge = pair_ok & (dp_norm > jump_thr)
    if np.any(jump_edge):
        jump_mask[:-1] |= jump_edge
        jump_mask[1:] |= jump_edge

    # Wall-clock padding (+-pad_s, matching gap_reset_s so zp_filtfilt_exact resets cleanly)
    ev = frozen_mask | jump_mask
    glitch_pad_mask = ev.copy()
    if pad_s > 0.0 and np.any(ev):
        padded_ev = np.empty(n + 2, dtype=bool)
        padded_ev[0] = False
        padded_ev[-1] = False
        padded_ev[1:-1] = ev
        ev_d = np.diff(padded_ev.astype(np.int8))
        ev_starts = np.where(ev_d == 1)[0]
        ev_ends = np.where(ev_d == -1)[0] - 1
        for r0, r1 in zip(ev_starts, ev_ends):
            p0 = int(np.searchsorted(t_sub, float(t_sub[int(r0)]) - pad_s - 1e-9, side="left"))
            p1 = int(np.searchsorted(t_sub, float(t_sub[int(r1)]) + pad_s + 1e-9, side="right"))
            glitch_pad_mask[p0:p1] = True

    return frozen_mask, jump_mask, glitch_pad_mask


def _select_branch_consistent_peak_rad(
    ll_b: np.ndarray,
    phis_grid: np.ndarray,
    phi_ref_rad: float | None,
    tol_nats: float = _ARM_HMM_PEAK_TOL_NATS,
) -> float:
    """Select branch-consistent circular 1D local peak on S^1 with 3-point parabolic sub-grid refinement."""
    n_g = len(ll_b)
    if n_g == 0:
        return 0.0 if phi_ref_rad is None else float(math.atan2(math.sin(phi_ref_rad), math.cos(phi_ref_rad)))
    max_ll = float(np.max(ll_b))
    if not math.isfinite(max_ll):
        return 0.0 if phi_ref_rad is None else float(math.atan2(math.sin(phi_ref_rad), math.cos(phi_ref_rad)))

    is_peak = (ll_b >= np.roll(ll_b, 1)) & (ll_b >= np.roll(ll_b, -1)) & (ll_b >= max_ll - tol_nats)
    if phi_ref_rad is None:
        k_sel = int(np.argmax(ll_b))
    elif np.any(is_peak):
        p_idx = np.where(is_peak)[0]
        d_ang = np.abs(np.arctan2(np.sin(phis_grid[p_idx] - phi_ref_rad), np.cos(phis_grid[p_idx] - phi_ref_rad)))
        min_d = float(np.min(d_ang))
        tied = p_idx[d_ang <= min_d + 1e-12]
        k_sel = int(tied[int(np.argmax(ll_b[tied]))])
    else:
        return float(math.atan2(math.sin(phi_ref_rad), math.cos(phi_ref_rad)))

    dphi = (2.0 * math.pi) / n_g
    ym = float(ll_b[(k_sel - 1) % n_g])
    y0 = float(ll_b[k_sel])
    yp = float(ll_b[(k_sel + 1) % n_g])
    denom = ym - 2.0 * y0 + yp
    delta = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5)) if denom < -1e-12 else 0.0
    ang = float(phis_grid[k_sel]) + delta * dphi
    return float(math.atan2(math.sin(ang), math.cos(ang)))


def _prepare_arm_span_geometry(
    sess: dict[str, Any],
    sp: dict[str, Any],
    R_ch_span: np.ndarray,
    pause_all: np.ndarray,
    dead_post_all: np.ndarray,
    bo: dict[str, float],
    ws: float,
    sd: float,
    l_ua: float,
    max_neck_reach: float,
) -> dict[str, Any]:
    """Compute filtered HMD neck, post-mount CHEST shoulder frames, and per-arm raw geometry for one span."""
    s0, s1 = int(sp["s0"]), int(sp["s1"])
    n_sub = s1 - s0
    t_all = sess["t"]
    t_sub = t_all[s0:s1] - t_all[s0]
    slot_present = sess["slot_present"]
    nat_conn_all = sess["raw"]["native_connected"]
    nat_pos_all = sess["raw"]["native_pos"]
    nat_rot_all = sess["raw"].get("native_rot")
    fresh_raw = sess["fresh_raw"]
    bad_global = sess["bad_global"]

    arms: dict[int, dict[str, Any]] = {
        7: {
            "valid": False,
            "t_sub": t_sub,
            "ctrl_frozen": np.zeros(n_sub, dtype=bool),
            "ctrl_jump": np.zeros(n_sub, dtype=bool),
            "ctrl_glitch_pad": np.zeros(n_sub, dtype=bool),
            "ctrl_fin": np.all(np.isfinite(nat_pos_all[s0:s1, 1]), axis=-1),
            "nat_conn": nat_conn_all[s0:s1, 1].astype(bool),
        },
        8: {
            "valid": False,
            "t_sub": t_sub,
            "ctrl_frozen": np.zeros(n_sub, dtype=bool),
            "ctrl_jump": np.zeros(n_sub, dtype=bool),
            "ctrl_glitch_pad": np.zeros(n_sub, dtype=bool),
            "ctrl_fin": np.all(np.isfinite(nat_pos_all[s0:s1, 2]), axis=-1),
            "nat_conn": nat_conn_all[s0:s1, 2].astype(bool),
        },
    }
    has_arm_ctrl = (
        (bool(slot_present[7]) and bool(np.any(nat_conn_all[s0:s1, 1])))
        or (bool(slot_present[8]) and bool(np.any(nat_conn_all[s0:s1, 2])))
    )
    if n_sub < 50 or not has_arm_ctrl:
        return {"s0": s0, "s1": s1, "t_sub": t_sub, "arms": arms}

    tau4 = 1.0 / (2.0 * math.pi * 4.0)
    z_but = 0.7071067811865476
    ph4 = zp_filtfilt_exact(sess["ph"][s0:s1], t_sub, tau4, z_but, gap_reset_s=0.15)
    rh4 = project_so3(
        zp_filtfilt_exact(sess["rh"][s0:s1].reshape(n_sub, 9), t_sub, tau4, z_but, gap_reset_s=0.15).reshape(n_sub, 3, 3)
    )
    R_ch4 = project_so3(
        zp_filtfilt_exact(R_ch_span.reshape(n_sub, 9), t_sub, tau4, z_but, gap_reset_s=0.15).reshape(n_sub, 3, 3)
    )
    p_nk = ph4 + bo["headShift"] * rh4[:, :, 2] - bo["neckLength"] * rh4[:, :, 1]

    for arm_k, nc_i, sgn in ((7, 1, -1.0), (8, 2, +1.0)):
        if not slot_present[arm_k] or not np.any(nat_conn_all[s0:s1, nc_i]):
            continue
        nat_conn = nat_conn_all[s0:s1, nc_i].astype(bool)
        hand_pos = nat_pos_all[s0:s1, nc_i].astype(np.float64)
        hand_rot = (
            nat_rot_all[s0:s1, nc_i].astype(np.float64)
            if (nat_rot_all is not None and nat_rot_all.ndim == 3 and nat_rot_all.shape[1] > nc_i)
            else None
        )
        ctrl_frozen, ctrl_jump, ctrl_glitch_pad = _detect_ctrl_optical_glitch_mask(
            t_sub, hand_pos, hand_rot, nat_conn
        )
        fin_h = np.all(np.isfinite(hand_pos), axis=-1)
        arms[arm_k]["ctrl_frozen"] = ctrl_frozen
        arms[arm_k]["ctrl_jump"] = ctrl_jump
        arms[arm_k]["ctrl_glitch_pad"] = ctrl_glitch_pad
        arms[arm_k]["ctrl_fin"] = fin_h
        arms[arm_k]["nat_conn"] = nat_conn

        d_neck = np.linalg.norm(hand_pos - p_nk, axis=-1)
        ok_h = (
            nat_conn
            & (~ctrl_glitch_pad)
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
        if len(idx_h) < 35:
            continue

        t_h = t_sub[idx_h]
        p_hf = zp_filtfilt_exact(hand_pos[idx_h], t_h, tau4, z_but, gap_reset_s=0.15)
        p_sh = p_nk[idx_h] + np.einsum("fij,j->fi", R_ch4[idx_h], [sgn * ws, -sd, 0.0])
        R_ua = project_so3(
            zp_filtfilt_exact(
                sess["R_meas_0"][s0:s1, arm_k][idx_h].reshape(-1, 9), t_h, tau4, z_but, gap_reset_s=0.15
            ).reshape(-1, 3, 3)
        )
        u_arm = -R_ua[:, :, 1]
        tilt = np.degrees(np.arccos(np.clip(R_ua[:, 1, 1], -1.0, 1.0)))
        h_rel = p_hf - p_sh
        d_shH = np.linalg.norm(h_rel, axis=-1)

        # Reject teleporting controller spikes
        dt_h = np.maximum(np.diff(t_h, prepend=t_h[0] - 0.01), 1e-3)
        h_spd = np.linalg.norm(np.diff(p_hf, axis=0, prepend=p_hf[:1]), axis=-1) / dt_h
        ok_spd = (h_spd <= _ARM_HMM_MAX_HAND_SPD_MS)

        A = h_rel[:, 0] * u_arm[:, 0] + h_rel[:, 2] * u_arm[:, 2]
        B = h_rel[:, 0] * u_arm[:, 2] - h_rel[:, 2] * u_arm[:, 0]
        C = np.sum(h_rel * h_rel, axis=-1) + (l_ua * l_ua) - (2.0 * l_ua) * (h_rel[:, 1] * u_arm[:, 1])
        R_amp = np.hypot(A, B)
        d_min = np.sqrt(np.maximum(1e-12, C - 2.0 * l_ua * R_amp))
        d_max = np.sqrt(np.maximum(1e-12, C + 2.0 * l_ua * R_amp))

        arms[arm_k] = {
            "valid": True,
            "t_sub": t_sub,
            "idx_h": idx_h,
            "t_h": t_h,
            "tilt": tilt,
            "d_shH": d_shH,
            "ok_spd": ok_spd,
            "A": A,
            "B": B,
            "C": C,
            "d_min": d_min,
            "d_max": d_max,
            "ctrl_frozen": ctrl_frozen,
            "ctrl_jump": ctrl_jump,
            "ctrl_glitch_pad": ctrl_glitch_pad,
            "ctrl_fin": fin_h,
            "nat_conn": nat_conn,
        }

    return {"s0": s0, "s1": s1, "t_sub": t_sub, "arms": arms}


def _estimate_arm_chain_d_eff(
    chain_geoms: list[dict[str, Any]],
    l_ua: float,
    l_la: float,
) -> float:
    """Estimate one continuous physical d_eff jointly across L_UA + R_UA and all spans in a yaw-reset chain."""
    d_ref = l_la + _ARM_HMM_GRIP_CTRL_M
    d_grid = np.arange(max(0.05, l_la - 0.02), l_la + 0.145, 0.01)
    phis_c = np.radians(np.arange(-180.0, 180.0, 4.0))
    cg, sg = np.cos(phis_c), np.sin(phis_c)
    delta = _ARM_HMM_CAUCHY_DELTA_M
    inv_d2 = 1.0 / (delta * delta)

    # Fixed neutral bent-arm mask independent of candidate d_c (avoids selection bias)
    d_max_fixed = math.sqrt(
        l_ua * l_ua + d_ref * d_ref + 2.0 * l_ua * d_ref * math.cos(math.radians(_ARM_HMM_BEND_MIN_DEG))
    )
    d_min_fixed = max(0.12, abs(l_ua - l_la) + 0.06)

    subsets: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for g in chain_geoms:
        for arm_k in (7, 8):
            ad = g["arms"][arm_k]
            if not ad["valid"]:
                continue
            ok_f = (
                ad["ok_spd"]
                & (ad["tilt"] >= _ARM_HMM_TILT_MIN_DEG)
                & (ad["d_shH"] <= d_max_fixed)
                & (ad["d_shH"] >= d_min_fixed)
                & ((ad["d_max"] - ad["d_min"]) >= _ARM_HMM_D_SPAN_MIN_M)
            )
            idx = np.where(ok_f)[0]
            if len(idx) < 30:
                continue
            st = max(1, len(idx) // 300)
            idx_s = idx[::st]
            dur_eff = min(120.0, float(ad["t_h"][idx[-1]] - ad["t_h"][idx[0]]))
            subsets.append((ad["A"][idx_s], ad["B"][idx_s], ad["C"][idx_s], max(1.0, dur_eff / 10.0)))

    if not subsets:
        return d_ref

    sig_g = _ARM_HMM_SIGMA_GEOM_M
    scores = np.empty(len(d_grid), dtype=np.float64)
    for di, d_c in enumerate(d_grid):
        data_cost = 0.0
        w_sum = 0.0
        for A_s, B_s, C_s, w_s in subsets:
            dist = np.sqrt(
                np.maximum(1e-12, C_s[:, None] - (2.0 * l_ua) * (A_s[:, None] * cg[None, :] + B_s[:, None] * sg[None, :]))
            )
            r = dist - d_c
            rho = (delta * delta) * np.log1p((r * r) * inv_d2)
            e_phi = np.mean(rho, axis=0)
            data_cost += w_s * float(np.min(e_phi))
            w_sum += w_s
        mean_loss = data_cost / max(w_sum, 1e-6)
        g_off = float(d_c) - l_la
        prior_ctrl = 0.5 * ((g_off - _ARM_HMM_GRIP_CTRL_M) / _ARM_HMM_GRIP_CTRL_SIG_M) ** 2
        prior_hand = 0.5 * ((g_off - _ARM_HMM_GRIP_HAND_M) / _ARM_HMM_GRIP_HAND_SIG_M) ** 2 + 2.5
        prior_pen = min(prior_ctrl, prior_hand) * (2.0 * (sig_g * sig_g) / max(w_sum, 1.0))
        scores[di] = mean_loss + prior_pen

    bi = int(np.argmin(scores))
    d_best = float(d_grid[bi])
    if 0 < bi < len(d_grid) - 1:
        y0, y1, y2 = float(scores[bi - 1]), float(scores[bi]), float(scores[bi + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom > 1e-12:
            d_best += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) * 0.01
    return d_best


def _build_arm_bin_logliks(
    arm_data: dict[str, Any],
    l_ua: float,
    d_eff: float,
    cos_g: np.ndarray,
    sin_g: np.ndarray,
    apply_chain_schur: bool = True,
    return_schur: bool = False,
    phi_ref_bins: np.ndarray | None = None,
    skip_provisional: bool = False,
    dt_bin_s: float = _ARM_HMM_DT_BIN_S,
) -> tuple[Any, ...]:
    """Build non-overlapping dt_bin Cauchy log-likelihood matrix (M_b, K) with two-level
    branch-consistent sub-grid forearm-sphere leverage + Schur d_eff-marginalization.

    For each bin b at branch-consistent sub-grid local peak phi_eval, the exact 2x2
    Gauss-Newton Fisher matrix for (phi, d_eff) uses
    J_i = dd_i/dphi = (l_ua / d_i) * (A_i sin(phi) - B_i cos(phi)) and Cauchy IRLS
    weights w_i = 1 / (1 + (r_i / delta)^2):
      I_pp = c_b * sum(w_i * J_i^2),  I_pd = -c_b * sum(w_i * J_i),  I_dd = c_b * sum(w_i).

    Level 1 (local posture-bout Schur, +/-20 s window of consistent |dphi_map| <= 15 deg):
      P_pp, P_pd, P_dd = sum over local consistent window
      sch_loc[b] = 1 - P_pd^2 / (P_pp * P_dd)
      alpha_loc[b] = (sch_loc[b] * P_dd + tau_d) / (P_dd + tau_d)
    Diverse local windows keep alpha_loc ~ 0.7..1.0 while sustained narrow-cone bouts
    are cleanly down-weighted without dividing tau_d by total chain length.

    Level 2 (global chain/span Schur cap, strict g_cap = 1.0, zero double-shrink):
      S_pp, S_pd, S_dd = sum over chain (or span when standalone)
      alpha_chain = (sch_chain * S_dd + tau_d) / (S_dd + tau_d)
      g_scale = min(1.0, alpha_chain / mean_Ipp(alpha_loc))
      alpha[b] = alpha_loc[b] * g_scale
    Full multimodal bin log-likelihoods ll_raw remain intact for the circular HMM.
    """
    t_sub = arm_data["t_sub"]
    dur = float(t_sub[-1] - t_sub[0]) if len(t_sub) >= 2 else 0.0
    dt_bin = float(dt_bin_s)
    n_bins = max(1, int(math.ceil(max(dur, dt_bin) / dt_bin)))
    t_edges = np.linspace(0.0, max(dur, 1e-6), n_bins + 1)
    t_b = 0.5 * (t_edges[:-1] + t_edges[1:])
    K = len(cos_g)
    ll_raw = np.zeros((n_bins, K), dtype=np.float64)
    w_eff = np.zeros(n_bins, dtype=np.float64)
    n_valid_b = np.zeros(n_bins, dtype=np.int32)
    idx_valid = np.empty(0, dtype=np.int64)
    sch_eff = np.zeros(n_bins, dtype=np.float64)
    alpha_loc = np.zeros(n_bins, dtype=np.float64)
    alpha_arr = np.zeros(n_bins, dtype=np.float64)
    I_pp = np.zeros(n_bins, dtype=np.float64)
    I_pd = np.zeros(n_bins, dtype=np.float64)
    I_dd = np.zeros(n_bins, dtype=np.float64)
    phi_map_b = np.zeros(n_bins, dtype=np.float64)

    if not arm_data["valid"]:
        if return_schur:
            return t_b, ll_raw, w_eff, n_valid_b, idx_valid, {
                "sch_eff": sch_eff, "alpha_loc": alpha_loc, "alpha": alpha_arr,
                "g_scale": 1.0, "sch_glob": 0.0, "I_pp": I_pp, "I_pd": I_pd, "I_dd": I_dd,
                "w_raw": w_eff.copy(), "phi_map_b": phi_map_b,
            }
        return t_b, ll_raw, w_eff, n_valid_b, idx_valid

    t_h = arm_data["t_h"]
    bend_rad = math.radians(_ARM_HMM_BEND_MIN_DEG)
    d_max_bend = math.sqrt(l_ua * l_ua + d_eff * d_eff + 2.0 * l_ua * d_eff * math.cos(bend_rad))
    d_min_bend = max(0.10, abs(l_ua - d_eff) + 0.04)

    ok_geom = (
        arm_data["ok_spd"]
        & (arm_data["tilt"] >= _ARM_HMM_TILT_MIN_DEG)
        & (arm_data["d_shH"] <= d_max_bend)
        & (arm_data["d_shH"] >= d_min_bend)
        & ((arm_data["d_max"] - arm_data["d_min"]) >= _ARM_HMM_D_SPAN_MIN_M)
        & (arm_data["d_min"] <= d_eff + _ARM_HMM_D_REACH_MARGIN_M)
        & (arm_data["d_max"] >= d_eff - _ARM_HMM_D_REACH_MARGIN_M)
    )

    idx_g = np.where(ok_geom)[0]
    if len(idx_g) == 0:
        if return_schur:
            return t_b, ll_raw, w_eff, n_valid_b, idx_valid, {
                "sch_eff": sch_eff, "alpha_loc": alpha_loc, "alpha": alpha_arr,
                "g_scale": 1.0, "sch_glob": 0.0, "I_pp": I_pp, "I_pd": I_pd, "I_dd": I_dd,
                "w_raw": w_eff.copy(), "phi_map_b": phi_map_b,
            }
        return t_b, ll_raw, w_eff, n_valid_b, idx_valid

    idx_valid = arm_data["idx_h"][idx_g]
    t_g = t_h[idx_g]
    A_g = arm_data["A"][idx_g]
    B_g = arm_data["B"][idx_g]
    C_g = arm_data["C"][idx_g]

    delta = _ARM_HMM_CAUCHY_DELTA_M
    inv_d2 = 1.0 / (delta * delta)
    sig_g2 = _ARM_HMM_SIGMA_GEOM_M ** 2
    inv_2sig2 = 0.5 / sig_g2
    w_max_bin = dt_bin / _ARM_HMM_TAU_CORR_S
    phis_grid = np.arctan2(sin_g, cos_g)
    tau_d_loc = 1.0 / (_ARM_HMM_SIGMA_D_MARG_M ** 2)

    b_ids = np.clip(np.searchsorted(t_edges, t_g, side="right") - 1, 0, n_bins - 1)
    fs_est = max(20.0, len(t_sub) / max(dur, 1.0))
    n_full_bin = max(10.0, 0.35 * dt_bin * fs_est)

    starts = np.searchsorted(b_ids, np.arange(n_bins), side="left")
    ends = np.searchsorted(b_ids, np.arange(n_bins), side="right")
    w_raw = np.zeros(n_bins, dtype=np.float64)
    bin_geom: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * n_bins
    for b in range(n_bins):
        i0, i1 = int(starts[b]), int(ends[b])
        cnt = i1 - i0
        if cnt < 5:
            continue
        st = max(1, cnt // 60)
        sl = slice(i0, i1, st)
        A_sl = A_g[sl]
        B_sl = B_g[sl]
        C_sl = C_g[sl]
        dist = np.sqrt(
            np.maximum(1e-12, C_sl[:, None] - (2.0 * l_ua) * (A_sl[:, None] * cos_g[None, :] + B_sl[:, None] * sin_g[None, :]))
        )
        r = dist - d_eff
        rho = (delta * delta) * np.log1p((r * r) * inv_d2)
        e_b = np.mean(rho, axis=0)
        wb = w_max_bin * min(1.0, cnt / n_full_bin)
        ll_b = -wb * inv_2sig2 * e_b
        ll_b -= float(np.max(ll_b))
        ll_raw[b] = ll_b
        w_raw[b] = wb
        n_valid_b[b] = cnt
        bin_geom[b] = (A_sl, B_sl, C_sl)

    def _score_schur(
        phi_ref_arr: np.ndarray | None,
        use_global_cap: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        i_pp = np.zeros(n_bins, dtype=np.float64)
        i_pd = np.zeros(n_bins, dtype=np.float64)
        i_dd = np.zeros(n_bins, dtype=np.float64)
        p_map = np.zeros(n_bins, dtype=np.float64)
        s_eff = np.zeros(n_bins, dtype=np.float64)
        a_loc = np.zeros(n_bins, dtype=np.float64)

        for b in range(n_bins):
            bg = bin_geom[b]
            if bg is None:
                continue
            ref_b: float | None = None
            if phi_ref_arr is not None and b < len(phi_ref_arr):
                rv = float(phi_ref_arr[b])
                if math.isfinite(rv):
                    ref_b = rv
            phi_eval = _select_branch_consistent_peak_rad(ll_raw[b], phis_grid, ref_b, _ARM_HMM_PEAK_TOL_NATS)
            p_map[b] = phi_eval
            c_ev = math.cos(phi_eval)
            s_ev = math.sin(phi_eval)
            A_sl, B_sl, C_sl = bg
            d_ev = np.sqrt(np.maximum(1e-8, C_sl - (2.0 * l_ua) * (A_sl * c_ev + B_sl * s_ev)))
            r_ev = d_ev - d_eff
            w_c = 1.0 / (1.0 + (r_ev * r_ev) * inv_d2)
            J_phi = (l_ua / np.maximum(d_ev, 0.05)) * (A_sl * s_ev - B_sl * c_ev)
            c_b = w_raw[b] / (max(len(d_ev), 1) * sig_g2)
            i_pp[b] = c_b * float(np.sum(w_c * J_phi * J_phi))
            i_pd[b] = -c_b * float(np.sum(w_c * J_phi))
            i_dd[b] = c_b * float(np.sum(w_c))

        # Level 1: Local posture-bout Schur marginalization (+/-20 s consistent window, no /w_tot)
        act_m = (w_raw > 0.0) & (i_pp > 1e-12) & (i_dd > 1e-12)
        for b in range(n_bins):
            if not act_m[b]:
                continue
            dphi_deg = np.abs(wrap_deg((p_map - p_map[b]) * RAD2DEG))
            m_win = act_m & (np.abs(t_b - t_b[b]) <= 20.0) & (dphi_deg <= 15.0)
            pp_w = float(np.sum(i_pp[m_win]))
            pd_w = float(np.sum(i_pd[m_win]))
            dd_w = float(np.sum(i_dd[m_win]))
            sch_loc = float(np.clip(1.0 - (pd_w * pd_w) / max(pp_w * dd_w, 1e-18), 0.0, 1.0))
            al_loc = float(np.clip((sch_loc * dd_w + tau_d_loc) / max(dd_w + tau_d_loc, 1e-12), 0.0, 1.0))
            s_eff[b] = sch_loc
            a_loc[b] = al_loc

        # Level 2: Global span-level Schur calibration with strict g_cap = 1.0
        g_sc = 1.0
        sch_g = 0.0
        if np.any(act_m):
            S_pp = float(np.sum(i_pp[act_m]))
            S_pd = float(np.sum(i_pd[act_m]))
            S_dd = float(np.sum(i_dd[act_m]))
            sch_g = float(np.clip(1.0 - (S_pd * S_pd) / max(S_pp * S_dd, 1e-18), 0.0, 1.0))
            if use_global_cap:
                al_glob = (sch_g * S_dd + tau_d_loc) / max(S_dd + tau_d_loc, 1e-12)
                mean_al_loc = float(np.sum(a_loc[act_m] * i_pp[act_m])) / max(S_pp, 1e-12)
                g_sc = float(min(1.0, al_glob / max(mean_al_loc, 1e-6)))

        a_arr = np.minimum(1.0, a_loc * g_sc)
        return s_eff, a_loc, a_arr, g_sc, sch_g, i_pp, i_pd, i_dd, p_map

    # Standalone provisional pass protects direct callers against mirror-peak leverage inflation
    n_act = int(np.sum(w_raw > 0.0))
    if phi_ref_bins is None and not skip_provisional and n_bins >= 2 and n_act >= 2:
        _, _, al_prov, _, _, _, _, _, _ = _score_schur(None, use_global_cap=True)
        sm_prov = _run_arm_hmm_chain_1d(
            [{
                "t_b": t_b,
                "t_glob_b": t_b,
                "ll": ll_raw * al_prov[:, None],
                "w_eff": w_raw * al_prov,
                "calibration": False,
            }],
            [],
            [],
            False,
            phis_grid,
        )
        phi_ref_bins = sm_prov[0]["th_sm"]

    sch_eff, alpha_loc, alpha_arr, g_scale, sch_glob, I_pp, I_pd, I_dd, phi_map_b = _score_schur(
        phi_ref_bins, use_global_cap=apply_chain_schur
    )

    ll = ll_raw * alpha_arr[:, None]
    w_eff = w_raw * alpha_arr

    if return_schur:
        return t_b, ll, w_eff, n_valid_b, idx_valid, {
            "sch_eff": sch_eff, "alpha_loc": alpha_loc, "alpha": alpha_arr,
            "g_scale": g_scale, "sch_glob": sch_glob, "I_pp": I_pp, "I_pd": I_pd, "I_dd": I_dd,
            "w_raw": w_raw, "phi_map_b": phi_map_b,
        }
    return t_b, ll, w_eff, n_valid_b, idx_valid


def _run_arm_hmm_chain_1d(
    seg_bins: list[dict[str, Any]],
    delta_hw_list: list[float],
    l_diff_list: list[float],
    first_is_reset: bool,
    phis: np.ndarray,
    phys_breaks_by_seg: list[list[float]] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Exact log-space 1D circular Forward-Backward HMM smoother on S^1 across a yaw-reset chain."""
    S = len(seg_bins)
    K = len(phis)
    q_rad = _ARM_HMM_Q_DEG_RT_S * DEG2RAD
    sig_rst = _ARM_HMM_RST_PRIOR_SIG_DEG * DEG2RAD
    lp_rst = -0.5 * (phis / sig_rst) ** 2
    lp_rst -= _logsumexp_1d(lp_rst)
    lp_unif = np.full(K, -math.log(K), dtype=np.float64)

    # A uniform circular density has no MAP direction. Provide a neutral
    # common-frame placeholder and expose the unresolved heading explicitly.
    if not first_is_reset and not any(sb.get("calibration", True) for sb in seg_bins) and all(np.ptp(sb["ll"], axis=1).max() < 1e-10 for sb in seg_bins):
        offsets = np.r_[0.0, -np.cumsum(delta_hw_list)]
        return [
            dict(
                t_b=sb["t_b"],
                th_sm=np.full(len(sb["t_b"]), offsets[j]),
                sig_sm=np.full(len(sb["t_b"]), 180.0),
                w_eff=sb["w_eff"],
            )
            for j, sb in enumerate(seg_bins)
        ]

    # Pure physical intra-segment gyro random walk (q_arm = 0.30 deg/sqrt(s),
    # zero motion-inflated diffusion and zero intra-segment slip bloat), loosened
    # strictly on bin transitions straddling a physical arm IMU disconnect/reboot.
    k_break_unif = np.full(K, 1.0 / K, dtype=np.float64)
    within = []
    for s_idx, sb in enumerate(seg_bins):
        t_b = sb["t_b"]
        dtm = np.diff(t_b)
        if phys_breaks_by_seg is not None and s_idx < len(phys_breaks_by_seg):
            br_times = [float(tb) for tb in (phys_breaks_by_seg[s_idx] or [])]
        else:
            br_times = [float(tb) for tb in (sb.get("phys_breaks_s") or [])]
        kernels = []
        for b_idx, dtv in enumerate(dtm):
            t_lo = float(t_b[b_idx])
            t_hi = float(t_b[b_idx + 1])
            if br_times and any(t_lo <= t_br <= t_hi for t_br in br_times):
                kernels.append(k_break_unif)
            else:
                kernels.append(_make_wrapped_gaussian_kernel(K, 0.0, q_rad * math.sqrt(max(float(dtv), 0.1))))
        within.append(kernels)
    k_rst_fwd: list[np.ndarray] = []
    k_rst_bwd: list[np.ndarray] = []
    for r in range(S - 1):
        dt_gap = max(0.0, float(seg_bins[r + 1]["t_glob_b"][0] - seg_bins[r]["t_glob_b"][-1]))
        sig_c = math.hypot(_ARM_HMM_RST_CONT_SIG_DEG * DEG2RAD, q_rad * math.sqrt(min(300.0, dt_gap)))
        slip_sig_r = _ARM_HMM_RST_SLIP_SIG_DEG * DEG2RAD
        if l_diff_list[r] >= 5.0:
            kf = _make_wrapped_gaussian_kernel(K, -delta_hw_list[r], slip_sig_r)
            kb = _make_wrapped_gaussian_kernel(K, +delta_hw_list[r], slip_sig_r)
        else:
            kf = _make_wrapped_gaussian_kernel(
                K, -delta_hw_list[r], sig_c, p_slip=_ARM_HMM_RST_P_SLIP, slip_sig_rad=slip_sig_r
            )
            kb = _make_wrapped_gaussian_kernel(
                K, +delta_hw_list[r], sig_c, p_slip=_ARM_HMM_RST_P_SLIP, slip_sig_rad=slip_sig_r
            )
        k_rst_fwd.append(kf)
        k_rst_bwd.append(kb)

    log_alpha_all: list[np.ndarray] = []
    for s in range(S):
        ll = seg_bins[s]["ll"]
        M = len(ll)
        la = np.zeros((M, K), dtype=np.float64)
        for m in range(M):
            if m == 0:
                if s == 0:
                    pred = lp_rst if first_is_reset else lp_unif
                else:
                    pred = _circular_convolve_log(log_alpha_all[s - 1][-1], k_rst_fwd[s - 1])
                    if seg_bins[s].get("calibration",True):
                        pred = pred + lp_rst
                    pred -= _logsumexp_1d(pred)
            else:
                pred = _circular_convolve_log(la[m - 1], within[s][m-1])
            cur = pred + ll[m]
            la[m] = cur - _logsumexp_1d(cur)
        log_alpha_all.append(la)

    log_beta_all: list[np.ndarray] = [np.empty(0)] * S
    for s in range(S - 1, -1, -1):
        ll = seg_bins[s]["ll"]
        M = len(ll)
        lb = np.zeros((M, K), dtype=np.float64)
        if s == S - 1:
            lb[M - 1] = 0.0
        else:
            nxt = log_beta_all[s + 1][0] + seg_bins[s + 1]["ll"][0] + (lp_rst if seg_bins[s+1].get("calibration",True) else 0.)
            nxt -= _logsumexp_1d(nxt)
            lb[M - 1] = _circular_convolve_log(nxt, k_rst_bwd[s])
        for m in range(M - 2, -1, -1):
            nxt = lb[m + 1] + ll[m + 1]
            nxt -= _logsumexp_1d(nxt)
            lb[m] = _circular_convolve_log(nxt, within[s][m])
        log_beta_all[s] = lb

    results: list[dict[str, np.ndarray]] = []
    cos_p, sin_p = np.cos(phis), np.sin(phis)
    for s in range(S):
        M = len(seg_bins[s]["t_b"])
        th_sm = np.zeros(M, dtype=np.float64)
        sig_sm = np.zeros(M, dtype=np.float64)
        for m in range(M):
            lp = log_alpha_all[s][m] + log_beta_all[s][m]
            lp -= _logsumexp_1d(lp)
            p = np.exp(lp)
            cx = float(np.sum(p * cos_p))
            sx = float(np.sum(p * sin_p))
            R_len = max(1e-12, min(1.0 - 1e-12, math.hypot(cx, sx)))
            sig_circ = math.sqrt(max(0.0, -2.0 * math.log(R_len))) * RAD2DEG

            # MAP-centered local circular mean (+-30 deg) avoids averaging opposite mirror modes
            k_map = int(np.argmax(lp))
            phi_map = float(phis[k_map])
            loc_mask = np.abs(wrap_rad(phis - phi_map)) <= math.radians(30.0)
            p_loc = p[loc_mask]
            s_loc = float(np.sum(p_loc))
            if s_loc > 0.1:
                c_l = float(np.sum(p_loc * cos_p[loc_mask]))
                s_l = float(np.sum(p_loc * sin_p[loc_mask]))
                th_sm[m] = math.atan2(s_l, c_l) if math.hypot(c_l, s_l) > 1e-12 else phi_map
            else:
                th_sm[m] = math.atan2(sx, cx) if math.hypot(cx, sx) > 1e-12 else phi_map
            sig_sm[m] = min(180.0, max(_ARM_HMM_SIG_MIN_DEG, sig_circ))
        results.append({
            "t_b": seg_bins[s]["t_b"],
            "th_sm": th_sm,
            "sig_sm": sig_sm,
            "w_eff": seg_bins[s]["w_eff"],
        })
    return results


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
    obs_mount_clean: np.ndarray | None = None,
    d_eff_out: np.ndarray | None = None,
) -> np.ndarray:
    """Fix B (ref_v3_1+ / ref_v4_1): Exact 1D circular multimodal HMM arm yaw closure on S^1
    using post-mount CHEST, pure q_arm=0.30 deg/sqrt(s), and Schur d_eff marginalization."""
    solved_arm_mask = np.zeros((len(sub_spans), 2), dtype=bool)
    slot_present = sess["slot_present"]
    nat_conn_all = sess["raw"]["native_connected"]
    if obs_mount_clean is not None:
        # Honest invariant: offline reference never estimates arm mounting.
        obs_mount_clean[:, 7:9] = 0.0
    bo = sess["bo"]
    l_la = bo["lowerArmLength"]
    if d_eff_out is not None:
        d_eff_out[:] = l_la + _ARM_HMM_GRIP_CTRL_M
    if not np.any(slot_present[7:9]) or not np.any(nat_conn_all[:, 1:3]):
        return solved_arm_mask

    t_all = sess["t"]
    dt_all = sess["dt"]
    fresh_raw = sess["fresh_raw"]
    bad_global = sess["bad_global"]
    pause_all = sess["raw"]["pause_tracking"].astype(bool)
    dead_post_all = post_is_sit | post_is_kneel | post_is_lie

    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    l_ua = bo["upperArmLength"]
    max_neck_reach = max(1.45, ws + sd + l_ua + l_la + 0.40)

    phis = np.radians(np.linspace(-180.0, 180.0, _ARM_HMM_K_GRID, endpoint=False))
    cos_g = np.cos(phis)
    sin_g = np.sin(phis)

    span_geoms = [
        _prepare_arm_span_geometry(
            sess, sp, R_aligned[int(sp["s0"]):int(sp["s1"]), 2],
            pause_all, dead_post_all, bo, ws, sd, l_ua, max_neck_reach,
        )
        for sp in sub_spans
    ]

    # Software resets (yaw, mounting, full, proportion) never change forearm length or controller grip.
    grip_ids = [list(range(len(sub_spans)))] if sub_spans else []
    grip_by_span = {}
    for group in grip_ids:
        d = _estimate_arm_chain_d_eff([span_geoms[i] for i in group], l_ua, l_la)
        grip_by_span.update(dict.fromkeys(group, d))
    if d_eff_out is not None:
        for i, sp in enumerate(sub_spans):
            d_eff_out[int(sp["s0"]):int(sp["s1"]), :] = float(grip_by_span[i])
    for ch_sps in chains:
        S = len(ch_sps)
        first_is_reset = (
            sub_spans[ch_sps[0]]["reset_type"] in ("mounting", "full")
            and sub_spans[ch_sps[0]]["split_kind"] != "post_strap_shift"
        )

        for arm_i, arm_k, nc_i, e_arm in ((0, 7, 1, 6), (1, 8, 2, 7)):
            if not slot_present[arm_k] or not np.any(nat_conn_all[:, nc_i]):
                continue

            # Two-pass chain-consistent linearization with strict g_cap_ch = 1.0:
            # Pass A builds provisional bin log-likelihoods -> chain HMM -> per-span phi_prov;
            # Pass B re-evaluates Schur leverage on phi_prov so mirror roots never cancel S_pd.
            arm_breaks_glob = sorted(float(tb) for tb in (sess.get("phys_imu_breaks_by_k") or {}).get(arm_k, []))

            def _assemble_chain_bins(
                phi_ref_by_span: list[np.ndarray] | None,
            ) -> tuple[list[dict[str, Any]], list[list[float]], float]:
                raw_spans = []
                S_pp_ch = 0.0
                S_pd_ch = 0.0
                S_dd_ch = 0.0
                S_pp_loc_ch = 0.0
                for loc_i, idx_sp in enumerate(ch_sps):
                    g = span_geoms[idx_sp]
                    phi_ref_sp = phi_ref_by_span[loc_i] if phi_ref_by_span is not None else None
                    tb_0, ll_0, w_0, nvb_0, idxv_0, sch_0 = _build_arm_bin_logliks(
                        g["arms"][arm_k],
                        l_ua,
                        grip_by_span[idx_sp],
                        cos_g,
                        sin_g,
                        apply_chain_schur=False,
                        return_schur=True,
                        phi_ref_bins=phi_ref_sp,
                        skip_provisional=True,
                    )
                    act_0 = (sch_0["w_raw"] > 0.0) & (sch_0["I_pp"] > 1e-12) & (sch_0["I_dd"] > 1e-12)
                    if np.any(act_0):
                        S_pp_ch += float(np.sum(sch_0["I_pp"][act_0]))
                        S_pd_ch += float(np.sum(sch_0["I_pd"][act_0]))
                        S_dd_ch += float(np.sum(sch_0["I_dd"][act_0]))
                        S_pp_loc_ch += float(np.sum(sch_0["alpha_loc"][act_0] * sch_0["I_pp"][act_0]))
                    raw_spans.append((idx_sp, tb_0, ll_0, w_0, nvb_0, idxv_0, sch_0["alpha_loc"], sch_0["w_raw"]))

                g_scale_ch = 1.0
                if S_pp_ch > 1e-12 and S_dd_ch > 1e-12:
                    tau_d_ch = 1.0 / (_ARM_HMM_SIGMA_D_MARG_M ** 2)
                    sch_ch = float(np.clip(1.0 - (S_pd_ch * S_pd_ch) / max(S_pp_ch * S_dd_ch, 1e-18), 0.0, 1.0))
                    al_ch = (sch_ch * S_dd_ch + tau_d_ch) / max(S_dd_ch + tau_d_ch, 1e-12)
                    mean_al_loc = S_pp_loc_ch / max(S_pp_ch, 1e-12)
                    g_scale_ch = float(min(1.0, al_ch / max(mean_al_loc, 1e-6)))

                seg_bins_out: list[dict[str, Any]] = []
                breaks_out: list[list[float]] = []
                tot_w = 0.0
                for idx_sp, t_b, ll_loc, w_loc, n_vb, idx_valid, al_loc_sp, w_raw_sp in raw_spans:
                    g = span_geoms[idx_sp]
                    s0 = g["s0"]
                    s1 = g["s1"]
                    t_sp0 = float(t_all[s0])
                    t_sp1 = float(t_all[s1 - 1])
                    sp_br_rel = [tb - t_sp0 for tb in arm_breaks_glob if t_sp0 <= tb <= t_sp1]
                    breaks_out.append(sp_br_rel)
                    al_final = np.minimum(1.0, al_loc_sp * g_scale_ch)
                    rel_scale = np.where(al_loc_sp > 1e-12, al_final / np.maximum(al_loc_sp, 1e-12), 0.0)
                    ll = ll_loc * rel_scale[:, None]
                    w_eff = w_raw_sp * al_final
                    tot_w += float(np.sum(w_eff))
                    seg_bins_out.append({
                        "t_b": t_b,
                        "t_glob_b": t_sp0 + t_b,
                        "ll": ll,
                        "w_eff": w_eff,
                        "n_vb": n_vb,
                        "idx_valid": idx_valid,
                        "calibration": sub_spans[idx_sp]["mount_src"].startswith("explicit_"),
                        "phys_breaks_s": sp_br_rel,
                    })
                return seg_bins_out, breaks_out, tot_w

            seg_bins, arm_breaks_by_seg, total_w = _assemble_chain_bins(None)
            if total_w <= 0.0:
                continue

            delta_hw_arm: list[float] = []
            l_diff_arm: list[float] = []
            for r in range(S - 1):
                b_pre = int(sub_spans[ch_sps[r]]["s1"]) - 1
                b_post = int(sub_spans[ch_sps[r + 1]]["s0"])
                delta_hw_arm.append(float(wrap_rad(sess["psi"][b_post, arm_k] - sess["psi"][b_pre, arm_k])))
                imu_br = _detect_boundary_imu_breaks(sess, b_pre, b_post)
                if bool(imu_br[arm_k]):
                    l_diff_arm.append(90.0)
                else:
                    # Only a change in the arm bone +Y up-axis in PCB frame breaks u_arm = -R_ua[:, 1];
                    # axial-only L_0 changes and proportion/yaw resets preserve exact Delta_hw continuity.
                    u_pre = sess["L_mount"][b_pre, arm_k, :, 1]
                    u_post = sess["L_mount"][b_post, arm_k, :, 1]
                    up_diff_deg = math.degrees(math.acos(float(np.clip(np.dot(u_pre, u_post), -1.0, 1.0))))
                    l_diff_arm.append(up_diff_deg)

            sm_res = _run_arm_hmm_chain_1d(
                seg_bins,
                delta_hw_arm,
                l_diff_arm,
                first_is_reset,
                phis,
                phys_breaks_by_seg=arm_breaks_by_seg,
            )

            has_valid_arm_geom = any(bool(span_geoms[idx_sp]["arms"][arm_k].get("valid", False)) for idx_sp in ch_sps)
            if has_valid_arm_geom and len(seg_bins) > 0:
                phi_prov_by_span = [sm_res[loc_i]["th_sm"] for loc_i in range(S)]
                seg_bins_b, arm_breaks_by_seg_b, total_w_b = _assemble_chain_bins(phi_prov_by_span)
                if total_w_b > 0.0:
                    seg_bins = seg_bins_b
                    arm_breaks_by_seg = arm_breaks_by_seg_b
                    sm_res = _run_arm_hmm_chain_1d(
                        seg_bins,
                        delta_hw_arm,
                        l_diff_arm,
                        first_is_reset,
                        phis,
                        phys_breaks_by_seg=arm_breaks_by_seg,
                    )

            interp_groups = [[0]]
            for j in range(1, len(ch_sps)):
                change = wrap_rad(sm_res[j]["th_sm"][0] - sm_res[j - 1]["th_sm"][-1] + delta_hw_arm[j - 1])
                if abs(change) > math.radians(6) or l_diff_arm[j - 1] >= 5:
                    interp_groups.append([])
                interp_groups[-1].append(j)
            interpolants = {}
            for group in interp_groups:
                tg_raw = np.concatenate([seg_bins[j]["t_glob_b"] for j in group])
                tot_wrapped = np.concatenate([
                    sm_res[j]["th_sm"] + sess["psi"][sub_spans[ch_sps[j]]["s0"], arm_k] for j in group
                ])
                sg_raw = np.concatenate([sm_res[j]["sig_sm"] for j in group])
                valid_cuts: list[tuple[float, int]] = []
                prev_b = 0
                for tb in arm_breaks_glob:
                    if len(tg_raw) < 2 or not (tg_raw[0] < tb < tg_raw[-1]):
                        continue
                    b_cut = int(np.searchsorted(tg_raw, tb, side="right"))
                    if prev_b < b_cut < len(tg_raw):
                        valid_cuts.append((tb, b_cut))
                        prev_b = b_cut
                cut_times = [c[0] for c in valid_cuts]
                cut_bins = [0] + [c[1] for c in valid_cuts] + [len(tg_raw)]
                pieces = [
                    (
                        tg_raw[cut_bins[pi]:cut_bins[pi + 1]],
                        np.unwrap(tot_wrapped[cut_bins[pi]:cut_bins[pi + 1]]),
                        sg_raw[cut_bins[pi]:cut_bins[pi + 1]],
                    )
                    for pi in range(len(cut_bins) - 1)
                ]
                for j in group:
                    interpolants[j] = (cut_times, pieces)
            for loc_i, idx_sp in enumerate(ch_sps):
                sp = sub_spans[idx_sp]
                s0, s1 = int(sp["s0"]), int(sp["s1"])
                ts = t_all[s0:s1] - t_all[s0]
                t_b = sm_res[loc_i]["t_b"]
                cut_times, pieces = interpolants[loc_i]
                t_frm = t_all[s0:s1]
                if not cut_times:
                    tg, total, sg = pieces[0]
                    th_full = wrap_rad(np.interp(t_frm, tg, total) - sess["psi"][s0:s1, arm_k])
                    sig_full = np.interp(t_frm, tg, sg)
                else:
                    tot_interp = np.empty(s1 - s0, dtype=np.float64)
                    sig_full = np.empty(s1 - s0, dtype=np.float64)
                    p_idx = np.searchsorted(cut_times, t_frm, side="right")
                    for pi, (tg_p, tot_p, sg_p) in enumerate(pieces):
                        m_p = p_idx == pi
                        if np.any(m_p):
                            tot_interp[m_p] = np.interp(t_frm[m_p], tg_p, tot_p)
                            sig_full[m_p] = np.interp(t_frm[m_p], tg_p, sg_p)
                    th_full = wrap_rad(tot_interp - sess["psi"][s0:s1, arm_k])

                yaw_drift_deg[s0:s1, arm_k] = wrap_deg(th_full * RAD2DEG)
                sigma_yaw_deg[s0:s1, arm_k] = sig_full
                Ra_y = rot_y_mat(th_full)
                R_aligned[s0:s1, arm_k] = np.einsum("fij,fjk->fik", Ra_y, sess["R_meas_0"][s0:s1, arm_k])
                aw_aligned[s0:s1, arm_k] = np.einsum("fij,fj->fi", Ra_y, sess["a_w_0"][s0:s1, arm_k])
                solved_arm_mask[idx_sp, arm_i] = True

                # Map observed / bridged controller arm bins to continuous obs_yaw [0, 1]
                w_eff_b = sm_res[loc_i]["w_eff"]
                sig_b = sm_res[loc_i]["sig_sm"]
                obs_b = (w_eff_b > 0.0) & (sig_b <= 15.0)
                obs_idx = np.where(obs_b)[0]
                if len(obs_idx) > 0:
                    M_b = len(t_b)
                    is_obs_b = obs_b.copy()
                    is_br_b = np.zeros(M_b, dtype=bool)
                    for b in range(M_b):
                        if not is_obs_b[b]:
                            d_sec = float(np.min(np.abs(t_b[obs_idx] - t_b[b])))
                            if d_sec <= 16.0 and sig_b[b] <= 9.0:
                                is_br_b[b] = True
                    b_idx = np.clip(np.searchsorted(t_b, ts, side="left"), 0, M_b - 1)
                    b_prev = np.maximum(0, b_idx - 1)
                    b_near = np.where(np.abs(ts - t_b[b_prev]) < np.abs(ts - t_b[b_idx]), b_prev, b_idx)
                    snr_obs = np.clip(1.0 - (sig_full / 14.0) ** 2, 0.55, 1.0)
                    snr_br = np.clip(0.80 * (1.0 - sig_full / 12.0), 0.30, 0.78)
                    oy = np.where(is_obs_b[b_near], snr_obs, np.where(is_br_b[b_near], snr_br, 0.0))
                    arm_data_sp = span_geoms[idx_sp]["arms"][arm_k]
                    nat_conn_sp = arm_data_sp.get("nat_conn")
                    if nat_conn_sp is None:
                        nat_conn_sp = nat_conn_all[s0:s1, nc_i].astype(bool)
                    ok_obs_f = (
                        fresh_raw[s0:s1, arm_k].astype(bool)
                        & fresh_raw[s0:s1, 2].astype(bool)
                        & (~bad_global[s0:s1])
                        & (~pause_all[s0:s1])
                        & (~dead_post_all[s0:s1])
                        & nat_conn_sp
                    )
                    ctrl_fin_sp = arm_data_sp.get("ctrl_fin")
                    if ctrl_fin_sp is not None:
                        ok_obs_f = ok_obs_f & ctrl_fin_sp
                    ctrl_glitch_sp = arm_data_sp.get("ctrl_glitch_pad")
                    if ctrl_glitch_sp is not None:
                        ok_obs_f = ok_obs_f & (~ctrl_glitch_sp)
                    oy = np.where(ok_obs_f, oy, 0.0)
                    obs_yaw[s0:s1, arm_k] = oy
                else:
                    obs_yaw[s0:s1, arm_k] = 0.0

                # Keep arm mount observability strictly 0.0 (offline ref does not estimate arm mount)
                if obs_mount_clean is not None:
                    obs_mount_clean[s0:s1, arm_k] = 0.0

                # Re-solve drift-aligned CH->UA lever arm u_hat directly in post-mount CHEST frame
                if s1 - s0 >= 50:
                    m_sp = post_is_upright[s0:s1] & (~bad_global[s0:s1]) & fresh_raw[s0:s1, 2] & fresh_raw[s0:s1, arm_k]
                    if int(np.sum(m_sp)) >= 25:
                        st_sp = np.concatenate([
                            aw_aligned[s0:s1, 2], aw_aligned[s0:s1, arm_k],
                            R_aligned[s0:s1, 2].reshape(-1, 9), R_aligned[s0:s1, arm_k].reshape(-1, 9),
                        ], axis=-1)
                        f_sp = zp_svf4(st_sp, ts, fc_hz=4.2, gap_reset_s=0.15)
                        a2_f, aa_f = f_sp[:, 0:3], f_sp[:, 3:6]
                        k2_f = central_d2_nonuniform(f_sp[:, 6:15].reshape(-1, 3, 3), ts, gap_reset_s=0.15)
                        ka_f = central_d2_nonuniform(f_sp[:, 15:24].reshape(-1, 3, 3), ts, gap_reset_s=0.15)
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

    return solved_arm_mask


# ---------------------------------------------------------------------------
# Full-Recording Unified Reconstructor (`reconstruct_reference`)
# ---------------------------------------------------------------------------

def _sanitize_strap_splits(
    splits: list[dict[str, Any]],
    seg_len: int,
    min_span_frames: int = 30,
) -> list[dict[str, Any]]:
    """Drop internal strap-shift cuts that would create < min_span_frames slivers, merging them into neighbors."""
    if not splits or seg_len < 2 * min_span_frames:
        return []
    ordered = sorted(splits, key=lambda sp: int(sp["frame_local"]))
    kept: list[dict[str, Any]] = []
    prev_fl = 0
    for sp in ordered:
        fl = int(sp["frame_local"])
        if fl - prev_fl < min_span_frames:
            continue
        if seg_len - fl < min_span_frames:
            continue
        kept.append(sp)
        prev_fl = fl
    return kept


_INSP_BONE_NAMES: list[str] = [
    "Hip",
    "Waist",
    "Chest",
    "L_Thigh",
    "R_Thigh",
    "L_Shin",
    "R_Shin",
    "L_Arm",
    "R_Arm",
]
_INSP_EDGE_NAMES: list[str] = [
    "Neck (HMD-CH)",
    "CH-WA",
    "WA-HIP",
    "HIP-LTH",
    "HIP-RTH",
    "LTH-LSH",
    "RTH-RSH",
    "L_UA Hand Reach",
    "R_UA Hand Reach",
]
_INSP_EDGE_UNITS: list[str] = [
    "m/s^2",
    "m/s^2",
    "m/s^2",
    "m/s^2",
    "m/s^2",
    "m/s^2",
    "m/s^2",
    "cm",
    "cm",
]
_INSP_BONE_INCIDENT_EDGES: list[list[int]] = [
    [2, 3, 4],
    [1, 2],
    [0, 1],
    [3, 5],
    [4, 6],
    [5],
    [6],
    [7],
    [8],
]


def _reconstruct_span_pass2(
    prep: dict[str, Any],
    L_0_span: np.ndarray,
    L_base_p2_span: np.ndarray,
    w_dcs_p1_span: np.ndarray,
    anchor_start: bool = True,
    win_s: float = 4.0,
    step_s: float = 0.5,
    q_active_deg_sqrt_s: float = 0.70,
    q_dead_deg_sqrt_s: float = 1.50,
    min_edge_info: float = 35.0,
    start_prior_sigma_deg: np.ndarray | float | None = None,
    phys_imu_breaks_by_k: dict[int, list[float]] | None = None,
) -> dict[str, Any]:
    """Pass 2 Stage 2 9x9 circular S^1 yaw smoother fed by Pass 1's refined torso
    tilts / spun-knee twists (L_base_p2) and Stage 7 clean-frame wobble weights
    (w_dcs). Solves its own regularized `solve_strap_u` in the L_base_p2 frame
    (never overwriting u_full/u_ch_full with Stage 5's rigid bone levers) and
    never differentiates software transforms (uses K_p2 = (k_f @ L_0^T) @ L_base_p2).
    """
    t = prep["t"]
    n = int(prep["n"])
    dt = prep["dt"]
    fs_scale = float(prep["fs_scale"])
    post = classify_posture(prep)
    all_valid = np.all(prep["valid_tracker"], axis=-1)
    upright_active = post["is_upright_obs"] & all_valid

    dur = float(t[-1]) if n >= 2 else 0.0
    t_g = np.arange(0.5 * step_s, max(step_s, dur), step_s, dtype=np.float64)
    if len(t_g) == 0:
        t_g = np.array([0.5 * dur], dtype=np.float64)
    M = len(t_g)
    half_w = 0.5 * win_s
    overlap_div = max(1.0, win_s / step_s)

    # Exact physical PCB-frame angular acceleration operator K_pcb = d^2/dt^2(Ry(psi) @ r_raw)
    # mapped into Pass 2's refined L_base_p2 bone frame without differentiating L_base_p2(t).
    K_pcb = np.einsum("nkij,nklj->nkil", prep["k_f"], L_0_span)
    K_p2 = np.einsum("nkij,nkjl->nkil", K_pcb, L_base_p2_span)

    w_clean_thr = 0.65
    body_cols = (0, 2, 3, 4, 5, 6) if prep.get("mode_6t", False) else (0, 1, 2, 3, 4, 5, 6)
    mask_u = upright_active & np.all(w_dcs_p1_span[:, body_cols] >= w_clean_thr, axis=-1)
    if int(np.sum(mask_u)) < 25:
        mask_u = upright_active & (w_dcs_p1_span[:, 0] >= 0.50) & (w_dcs_p1_span[:, 2] >= 0.50)
    if int(np.sum(mask_u)) < 25:
        mask_u = upright_active

    def _compute_joint_accel(u_dict: dict[int, np.ndarray], u_ch_vec: np.ndarray):
        ap = np.zeros((n, 9, 3), dtype=np.float64)
        ac = np.zeros((n, 9, 3), dtype=np.float64)
        for e, p, c, _ in EDGES:
            u_e = u_dict[e]
            ap[:, e] = prep["a_f"][:, p] + np.einsum("nij,j->ni", K_p2[:, p], u_e[:3])
            ac[:, e] = prep["a_f"][:, c] + np.einsum("nij,j->ni", K_p2[:, c], u_e[3:])
        a_rot_ch = np.einsum("nij,j->ni", K_p2[:, 2], u_ch_vec)
        ach = prep["a_f"][:, 2] + a_rot_ch
        return ap, ac, ach, a_rot_ch

    ah_hmd_f = prep.get("ah_hmd_f")

    def _extract_window_obs(ap_arr, ac_arr, ach_arr, a_rot_ch_arr):
        d_net = np.zeros((M, 9), dtype=np.float64)
        inf_e = np.zeros((M, 9), dtype=np.float64)
        r_e = np.zeros((M, 9), dtype=np.float64)
        d_ch = np.zeros(M, dtype=np.float64)
        inf_ch = np.zeros(M, dtype=np.float64)
        r_ch = np.zeros(M, dtype=np.float64)
        ch_rot_scale = np.ones(M, dtype=np.float64)
        up_frac = np.zeros(M, dtype=np.float64)
        sit_frac = np.zeros(M, dtype=np.float64)
        kneel_frac = np.zeros(M, dtype=np.float64)
        lie_frac = np.zeros(M, dtype=np.float64)
        win_act = np.zeros(M, dtype=bool)

        for m in range(M):
            tc = t_g[m]
            i0 = int(np.searchsorted(t, tc - half_w, side="left"))
            i1 = int(np.searchsorted(t, tc + half_w, side="right"))
            if i1 - i0 < 10:
                continue
            sl_v = all_valid[i0:i1]
            if int(sl_v.sum()) < 8:
                continue
            up_sl = upright_active[i0:i1]
            up_f = float(np.mean(up_sl))
            up_frac[m] = up_f
            sit_frac[m] = float(np.mean(post["is_sit_chair"][i0:i1]))
            kneel_frac[m] = float(np.mean(post["is_kneel"][i0:i1]))
            lie_frac[m] = float(np.mean(post["is_lying"][i0:i1]))
            if up_f < 0.45:
                continue
            m_act = np.where(up_sl)[0] + i0
            if len(m_act) < 12:
                continue
            m_hip = m_act[w_dcs_p1_span[m_act, 0] >= 0.50]
            m_ref = m_hip if len(m_hip) >= 10 else m_act
            ac_rms = float(np.sqrt(np.mean(np.sum(prep["a_f"][m_ref, 0] ** 2, axis=-1))))
            if ac_rms < 0.16 or ac_rms > 2.40:
                continue
            ay_rms = float(np.sqrt(np.mean(prep["a_f"][m_ref, 0, 1] ** 2)))
            axz_rms = float(np.sqrt(np.mean(prep["a_f"][m_ref, 0, 0] ** 2 + prep["a_f"][m_ref, 0, 2] ** 2)))
            if ay_rms > 2.0 * max(axz_rms, 0.05):
                continue

            for e, p, c, _ in EDGES:
                clean_e = (w_dcs_p1_span[m_act, p] >= w_clean_thr) & (w_dcs_p1_span[m_act, c] >= w_clean_thr)
                m_e = m_act[clean_e]
                if len(m_e) < 10:
                    continue
                de, inf, r2 = huber_2d_yaw_align(
                    ap_arr[m_e, e, 0], ap_arr[m_e, e, 2],
                    ac_arr[m_e, e, 0], ac_arr[m_e, e, 2],
                    fs_scale=fs_scale,
                )
                d_net[m, e] = de
                inf_e[m, e] = inf
                r_e[m, e] = r2

            torso_r = [r_e[m, e] for e in (0, 1, 8) if inf_e[m, e] >= 20.0]
            if len(torso_r) >= 2 and min(torso_r) < 0.70:
                continue
            win_act[m] = True

            calm = (prep["w_hmd"][m_act] <= 180.0) & (w_dcs_p1_span[m_act, 2] >= w_clean_thr)
            m_ch = m_act[calm]
            if len(m_ch) >= 10:
                # Use full-band 4.2 Hz zp_svf4 HMD->CHEST without double-counting the
                # [0.25, 0.90] Hz d_com sub-band (whose 2x weighting + solo branch
                # over-trusted standing head-roll / upper-spine sway). Scale only the
                # unary HMD->CHEST anchor precision smoothly by dimensionless
                # rotational-lever dominance so cervical/thoracic flexion error during
                # rotational sway inflates unary Chest variance without dropping body edges.
                dch, ich, rch = huber_2d_yaw_align(
                    prep["ah_f"][m_ch, 0], prep["ah_f"][m_ch, 2],
                    ach_arr[m_ch, 0], ach_arr[m_ch, 2],
                    fs_scale=fs_scale,
                )
                ac_f_e = float(np.sqrt(np.mean(prep["a_f"][m_ch, 2, 0] ** 2 + prep["a_f"][m_ch, 2, 2] ** 2)))
                ku_f_e = float(np.sqrt(np.mean(a_rot_ch_arr[m_ch, 0] ** 2 + a_rot_ch_arr[m_ch, 2] ** 2)))
                rho_ch = ku_f_e / max(ac_f_e, 1e-4)
                rho_hd = 0.0
                if ah_hmd_f is not None:
                    ah_f_e = float(np.sqrt(np.mean(prep["ah_f"][m_ch, 0] ** 2 + prep["ah_f"][m_ch, 2] ** 2)))
                    hrot_e = float(np.sqrt(np.mean(
                        (prep["ah_f"][m_ch, 0] - ah_hmd_f[m_ch, 0]) ** 2
                        + (prep["ah_f"][m_ch, 2] - ah_hmd_f[m_ch, 2]) ** 2
                    )))
                    rho_hd = hrot_e / max(ah_f_e, 1e-4)
                rho_rot2 = rho_ch * rho_ch + rho_hd * rho_hd
                ch_rot_scale[m] = 1.0 / (1.0 + (rho_rot2 / 0.45) ** 2)
                d_ch[m] = dch
                inf_ch[m] = ich
                r_ch[m] = rch
        return d_net, inf_e, r_e, d_ch, inf_ch, r_ch, ch_rot_scale, up_frac, sit_frac, kneel_frac, lie_frac, win_act

    q_act_var = (q_active_deg_sqrt_s * DEG2RAD) ** 2
    q_dead_var = (q_dead_deg_sqrt_s * DEG2RAD) ** 2

    def _build_q_steps(win_act_arr: np.ndarray) -> np.ndarray:
        q_steps = np.zeros((max(1, M - 1), 9, 9), dtype=np.float64)
        if M <= 1:
            qv = q_act_var if (M == 1 and bool(win_act_arr[0])) else q_dead_var
            q_steps[0] = np.eye(9, dtype=np.float64) * (qv * step_s)
            return q_steps
        for m in range(M - 1):
            dt_m = t_g[m + 1] - t_g[m]
            qv = q_act_var if (win_act_arr[m] or win_act_arr[m + 1]) else q_dead_var
            q_steps[m] = np.eye(9, dtype=np.float64) * (qv * dt_m)
        return q_steps

    def _run_fb(
        Q_steps: np.ndarray,
        th_obs: np.ndarray,
        L_obs: np.ndarray,
        win_act_arr: np.ndarray,
    ):
        mu_f = np.zeros((M, 9), dtype=np.float64)
        L_f = np.zeros((M, 9, 9), dtype=np.float64)
        mu_fp = np.zeros((M, 9), dtype=np.float64)
        L_fp = np.zeros((M, 9, 9), dtype=np.float64)
        cur_mu = np.zeros(9, dtype=np.float64)
        if start_prior_sigma_deg is not None:
            sig_arr = np.broadcast_to(np.asarray(start_prior_sigma_deg, dtype=np.float64), (9,))
            cur_L = np.diag(1.0 / ((sig_arr * DEG2RAD) ** 2))
        else:
            cur_L = np.eye(9, dtype=np.float64) / (((1.5 if anchor_start else 120.0) * DEG2RAD) ** 2)
        for m in range(M):
            if m > 0:
                cur_L = _woodbury_info_predict(cur_L, Q_steps[m - 1])
            mu_fp[m] = cur_mu
            L_fp[m] = cur_L
            if win_act_arr[m]:
                cur_mu, cur_L = _assimilate_info_linear(cur_mu, cur_L, th_obs[m], L_obs[m])
            mu_f[m] = cur_mu
            L_f[m] = cur_L

        mu_bp = np.zeros((M, 9), dtype=np.float64)
        L_bp = np.zeros((M, 9, 9), dtype=np.float64)
        cur_mu = np.zeros(9, dtype=np.float64)
        cur_L = np.zeros((9, 9), dtype=np.float64)
        for m in range(M - 1, -1, -1):
            if m < M - 1:
                cur_L = _woodbury_info_predict(cur_L, Q_steps[m])
            mu_bp[m] = cur_mu
            L_bp[m] = cur_L
            if win_act_arr[m]:
                cur_mu, cur_L = _assimilate_info_linear(cur_mu, cur_L, th_obs[m], L_obs[m])
        return mu_f, L_f, mu_fp, L_fp, mu_bp, L_bp

    cal_edge_locked = np.zeros(9, dtype=bool)
    cal_arm_ok = np.zeros(2, dtype=bool)

    # Pass 0: Unaligned regularized u_0 on clean frames -> coarse FB yaw alignment
    u_raw_0, u_ch_0, _ = solve_strap_u(prep["a_f"], K_p2, prep["ah_f"], dt, mask_u, th_align_rad=None)
    ap0, ac0, ach0, arot0 = _compute_joint_accel(u_raw_0, u_ch_0)
    d0, ie0, re0, dch0, ich0, rch0, chsc0, _, _, _, _, wa0 = _extract_window_obs(ap0, ac0, ach0, arot0)
    th0_g = np.zeros((M, 9), dtype=np.float64)
    L0_g = np.zeros((M, 9, 9), dtype=np.float64)
    for m in range(M):
        if wa0[m]:
            th_m0, L_m0, _, _ = _solve_spatial_fg(
                d0[m], ie0[m], re0[m], dch0[m], ich0[m], rch0[m],
                overlap_div=overlap_div, cal_arm_locked=cal_arm_ok, min_edge_info=min_edge_info,
            )
            if chsc0[m] < 1.0 and L_m0[2, 2] > 0.0:
                unary_ch0 = float(np.sum(L_m0[2, :]))
                if unary_ch0 > 0.0:
                    L_m0[2, 2] -= unary_ch0 * (1.0 - chsc0[m])
            th0_g[m], L0_g[m] = th_m0, L_m0
    mu_f0, L_f0, _, _, mu_bp0, L_bp0 = _run_fb(_build_q_steps(wa0), th0_g, L0_g, wa0)
    th_pre_g, _ = _fuse_fb_smooth_chain(mu_f0, L_f0, mu_bp0, L_bp0)
    th_pre_full = wrap_rad(np.column_stack([np.interp(t, t_g, np.unwrap(th_pre_g[:, k])) for k in range(9)]))

    # Pass 1: Drift-aligned regularized solve_strap_u in L_base_p2 frame
    u_full, u_ch_full, u_eigs = solve_strap_u(
        prep["a_f"], K_p2, prep["ah_f"], dt, mask_u, th_align_rad=th_pre_full
    )
    ap_all, ac_all, ac_ch_all, arot_ch_all = _compute_joint_accel(u_full, u_ch_full)
    (
        d_net_g, inf_e_g, r_e_g, d_ch_g, inf_ch_g, r_ch_g, ch_rot_scale_g,
        up_frac_g, sit_frac_g, kneel_frac_g, lie_frac_g, win_active,
    ) = _extract_window_obs(ap_all, ac_all, ac_ch_all, arot_ch_all)

    theta_loc_g = np.zeros((M, 9), dtype=np.float64)
    L_loc_g = np.zeros((M, 9, 9), dtype=np.float64)
    obs_local_node = np.zeros((M, 9), dtype=bool)
    for m in range(M):
        if win_active[m]:
            th_m, L_m, _, nok_m = _solve_spatial_fg(
                d_net_g[m], inf_e_g[m], r_e_g[m],
                d_ch_g[m], inf_ch_g[m], r_ch_g[m],
                overlap_div=overlap_div,
                cal_arm_locked=cal_arm_ok,
                min_edge_info=min_edge_info,
            )
            if ch_rot_scale_g[m] < 1.0 and L_m[2, 2] > 0.0:
                unary_ch = float(np.sum(L_m[2, :]))
                if unary_ch > 0.0:
                    L_m[2, 2] -= unary_ch * (1.0 - ch_rot_scale_g[m])
            theta_loc_g[m] = th_m
            L_loc_g[m] = L_m
            obs_local_node[m] = nok_m

    Q_base = _build_q_steps(win_active)
    if phys_imu_breaks_by_k and M > 1:
        br_var = (45.0 * DEG2RAD) ** 2
        is_6t_p2 = bool(prep.get("mode_6t", False))
        for k_br, t_list in phys_imu_breaks_by_k.items():
            if 0 <= k_br < 9:
                for t_br in t_list:
                    idx_br = int(np.clip(np.searchsorted(t_g, t_br) - 1, 0, M - 2))
                    Q_base[idx_br, k_br, k_br] = max(Q_base[idx_br, k_br, k_br], br_var)
                    if is_6t_p2 and k_br == 0:
                        Q_base[idx_br, 1, 1] = max(Q_base[idx_br, 1, 1], br_var)
    mu_f, L_f, mu_fp, L_fp, mu_bp, L_bp = _run_fb(Q_base, theta_loc_g, L_loc_g, win_active)

    Q_adapt = Q_base.copy()
    delta_fb_deg, z_fb, slip_events = _detect_relative_slip_events(
        t_g,
        float(prep["t_abs"][0]),
        mu_fp,
        L_fp,
        mu_bp,
        L_bp,
        theta_loc_g,
        obs_local_node,
        Q_adapt,
        half_w=half_w,
        step_s=step_s,
        q_act_var=q_act_var,
        mode_6t=bool(prep.get("mode_6t", False)),
    )
    bump_events: list[dict[str, Any]] = []
    for k in range(7):
        obs_k = np.where(obs_local_node[:, k])[0]

        if len(obs_k) >= 12:
            th_k_deg = wrap_deg(theta_loc_g[:, k] * RAD2DEG)
            l_kk = L_loc_g[:, k, k]
            sig_loc_k = np.where(l_kk > 1e-6, 1.0 / np.sqrt(np.maximum(1e-6, l_kk)) * RAD2DEG, 99.0)
            for m in obs_k:
                if sig_loc_k[m] > 4.5:
                    continue
                win_bg = obs_k[(np.abs(t_g[obs_k] - t_g[m]) >= 6.5) & (np.abs(t_g[obs_k] - t_g[m]) <= 22.0) & (sig_loc_k[obs_k] <= 5.5)]
                pre_bg = win_bg[t_g[win_bg] < t_g[m]]
                post_bg = win_bg[t_g[win_bg] > t_g[m]]
                if len(pre_bg) < 5 or len(post_bg) < 5:
                    continue
                v_pre = float(np.median(th_k_deg[pre_bg]))
                v_post = float(np.median(th_k_deg[post_bg]))
                v_cur = float(th_k_deg[m])
                exc = float(wrap_deg(v_cur - 0.5 * (v_pre + v_post)))
                if abs(float(wrap_deg(v_post - v_pre))) < 3.0 and abs(exc) >= 5.5:
                    nb = obs_k[(np.abs(t_g[obs_k] - t_g[m]) <= 2.5) & (sig_loc_k[obs_k] <= 5.0)]
                    if len(nb) >= 7:
                        nb_med = float(np.median(wrap_deg(th_k_deg[nb] - 0.5 * (v_pre + v_post))))
                        if np.sign(nb_med) == np.sign(exc) and abs(nb_med) >= 5.0:
                            bump_events.append({
                                "tracker": SHORT_NAMES[k],
                                "tracker_idx": int(k),
                                "t_s": float(t_g[m]),
                                "t_abs": float(prep["t_abs"][0] + t_g[m]),
                                "excursion_deg": exc,
                                "pre_post_diff_deg": float(wrap_deg(v_post - v_pre)),
                            })

    dedup_bumps: list[dict[str, Any]] = []
    for k in range(7):
        bk = [b for b in bump_events if b["tracker_idx"] == k]
        bk.sort(key=lambda x: -abs(x["excursion_deg"]))
        kept_t: list[float] = []
        for b in bk:
            if all(abs(b["t_s"] - kt) > 8.0 for kt in kept_t):
                kept_t.append(b["t_s"])
                dedup_bumps.append(b)
    for b in dedup_bumps:
        idx_b = int(np.argmin(np.abs(t_g - b["t_s"])))
        w_b = max(1, int(round(4.0 / step_s)))
        j0 = max(0, idx_b - w_b)
        j1 = min(max(0, M - 2), idx_b + w_b)
        if M > 1 and j1 >= j0:
            Q_adapt[j0:j1 + 1, b["tracker_idx"], b["tracker_idx"]] += ((max(abs(b["excursion_deg"]), 6.0) * DEG2RAD) ** 2) / max(1, (j1 - j0 + 1))

    if slip_events or dedup_bumps:
        mu_f2, L_f2, _, _, mu_bp2, L_bp2 = _run_fb(Q_adapt, theta_loc_g, L_loc_g, win_active)
    else:
        mu_f2, L_f2, mu_bp2, L_bp2 = mu_f, L_f, mu_bp, L_bp

    theta_smooth, sigma_smooth_deg = _fuse_fb_smooth_chain(mu_f2, L_f2, mu_bp2, L_bp2)
    rec_out: dict[str, Any] = {
        "t_g": t_g,
        "theta_loc_rad": theta_loc_g,
        "L_loc": L_loc_g,
        "Q_adapt": Q_adapt,
        "theta_smooth_deg": wrap_deg(theta_smooth * RAD2DEG),
        "sigma_smooth_deg": sigma_smooth_deg,
        "obs_local": obs_local_node,
        "win_active": win_active,
        "up_frac_g": up_frac_g,
        "sit_frac_g": sit_frac_g,
        "kneel_frac_g": kneel_frac_g,
        "lie_frac_g": lie_frac_g,
        "cal_edge_locked": cal_edge_locked,
        "u_full": u_full,
        "u_ch": u_ch_full,
        "u_eigs": u_eigs,
        "slip_events": sorted(slip_events, key=lambda x: x["t_s"]),
        "bump_events": sorted(dedup_bumps, key=lambda x: x["t_s"]),
        "posture": post,
    }
    rec_out["obs_state"] = _recompute_obs_state_from_sigma(rec_out)
    return rec_out


def _build_insp_timeline(
    t: np.ndarray,
    fs_hz: float,
    rc_segments: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build clean decimated monotonic inspector timeline (~5 Hz >120s, ~10 Hz <=120s) and reset times."""
    n = len(t)
    dur_s = float(t[-1] - t[0]) if n >= 2 else 0.0
    target_hz = 5.0 if dur_s > 120.0 else 10.0
    step = max(1, int(round(max(fs_hz, 1.0) / target_hz)))
    insp_idx = np.arange(0, n, step, dtype=np.int64)
    if len(insp_idx) == 0:
        insp_idx = np.array([0], dtype=np.int64)
    elif int(insp_idx[-1]) != n - 1:
        insp_idx = np.append(insp_idx, n - 1)
    insp_t_s = t[insp_idx].astype(np.float32)
    insp_reset_t_s = np.array(
        [float(t[int(sp["s0"])]) for sp in rc_segments[1:] if 0 <= int(sp["s0"]) < n],
        dtype=np.float32,
    )
    return insp_idx, insp_t_s, insp_reset_t_s


def _compute_continuous_yaw_deg(yaw_drift_deg: np.ndarray, sess: dict[str, Any]) -> np.ndarray:
    """Unwrap world yaw drift continuously across software resets by accumulating Delta_hw."""
    n = len(yaw_drift_deg)
    slot_present = sess["slot_present"]
    mode_6t = bool(sess["mode_6t"])
    psi = sess["psi"]
    cum_delta_hw = np.zeros((n, 9), dtype=np.float64)
    acc = np.zeros(9, dtype=np.float64)
    for seg_i in range(1, len(sess["rc_segments"])):
        sp_cur = sess["rc_segments"][seg_i]
        s0, s1 = int(sp_cur["s0"]), int(sp_cur["s1"])
        if s0 <= 0 or s0 >= n:
            continue
        b_pre = s0 - 1
        imu_breaks = _detect_boundary_imu_breaks(sess, b_pre, s0)
        for k in range(9):
            if not slot_present[k]:
                continue
            if not imu_breaks[k]:
                acc[k] += float(wrap_rad(psi[s0, k] - psi[b_pre, k]))
        cum_delta_hw[s0:s1] = acc[None, :]

    out = np.full((n, 9), np.nan, dtype=np.float64)
    for k in range(9):
        if (not slot_present[k]) or (mode_6t and k == 1):
            continue
        raw_rad = np.radians(yaw_drift_deg[:, k]) + cum_delta_hw[:, k]
        out[:, k] = np.degrees(np.unwrap(raw_rad))
    return out


def _snapshot_inspector_pass(
    sess: dict[str, Any],
    insp_idx: np.ndarray,
    L_mount_ref: np.ndarray,
    pcb_to_prox: np.ndarray,
    yaw_drift_deg: np.ndarray,
    edge_res: np.ndarray,
    R_aligned: np.ndarray,
    arm_deff: np.ndarray,
    half_win_s: float = 0.4,
) -> dict[str, np.ndarray]:
    """Snapshot decimated inspector time series (pos_cm, mount_deg, yaw_deg, edge_err) for one pass."""
    t = sess["t"]
    n = int(sess["n"])
    t_len = len(insp_idx)
    slot_present = sess["slot_present"]
    mode_6t = bool(sess["mode_6t"])
    fresh_raw = sess["fresh_raw"]
    bad_global = sess["bad_global"]
    bo = sess["bo"]

    # 1. Tracker local position (X, Y, Z) in cm in each bone's local frame (proximal joint origin)
    pos_cm = np.full((t_len, 9, 3), np.nan, dtype=np.float32)
    L_ref_sub = L_mount_ref[insp_idx]
    L_0_init = sess["L_mount"][0]
    v_sub = pcb_to_prox[insp_idx]
    for k in range(9):
        if (not slot_present[k]) or (mode_6t and k == 1):
            continue
        vk = v_sub[:, k]
        fin_v = np.all(np.isfinite(vk), axis=-1)
        if np.any(fin_v):
            p_loc = -np.einsum("fji,fj->fi", L_ref_sub[fin_v, k], vk[fin_v]) * 100.0
            pos_cm[fin_v, k, :] = p_loc.astype(np.float32)

    # 2. Tracker local mounting (Twist/Yaw, Pitch, Roll) in deg relative to initial L_0 (YXZ Euler)
    mount_deg = np.full((t_len, 9, 3), np.nan, dtype=np.float32)
    R_rel_insp = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 9, 3, 3)).copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for k in range(9):
            if (not slot_present[k]) or (mode_6t and k == 1):
                continue
            R_rel = np.einsum("ji,fjk->fik", L_0_init[k], L_ref_sub[:, k])
            R_rel_insp[:, k] = R_rel
            mount_deg[:, k, :] = Rotation.from_matrix(R_rel).as_euler("YXZ", degrees=True).astype(np.float32)

    # 3. Continuous unwrapped world yaw drift in deg across pure yaw resets
    cont_yaw = _compute_continuous_yaw_deg(yaw_drift_deg, sess)
    yaw_insp = cont_yaw[insp_idx].astype(np.float32)

    # 4. Short-window RMS physical edge error per inspector edge 0..8
    edge_err = np.full((t_len, 9), np.nan, dtype=np.float32)
    lo_arr = np.searchsorted(t, t[insp_idx] - half_win_s, side="left")
    hi_arr = np.searchsorted(t, t[insp_idx] + half_win_s, side="right")

    def _window_rms(val_arr: np.ndarray, ok_mask: np.ndarray) -> np.ndarray:
        ok_f = ok_mask & np.isfinite(val_arr)
        v2 = np.where(ok_f, val_arr * val_arr, 0.0)
        pref_v2 = np.concatenate(([0.0], np.cumsum(v2, dtype=np.float64)))
        pref_c = np.concatenate(([0], np.cumsum(ok_f.astype(np.int64))))
        cnt = pref_c[hi_arr] - pref_c[lo_arr]
        sum_v2 = np.maximum(0.0, pref_v2[hi_arr] - pref_v2[lo_arr])
        with np.errstate(divide="ignore", invalid="ignore"):
            rms = np.where(cnt > 0, np.sqrt(sum_v2 / np.maximum(cnt, 1)), np.nan)
        return rms.astype(np.float32)

    # Edges 0..6 (m/s^2): unscaled physical joint-accel residuals
    accel_edge_specs = (
        (0, edge_res[:, 9], bool(slot_present[2]), fresh_raw[:, 2] & (~bad_global)),
        (1, edge_res[:, 1], (not mode_6t) and bool(slot_present[1] and slot_present[2]), fresh_raw[:, 1] & fresh_raw[:, 2] & (~bad_global)),
        (2, edge_res[:, 0], (not mode_6t) and bool(slot_present[0] and slot_present[1]), fresh_raw[:, 0] & fresh_raw[:, 1] & (~bad_global)),
        (3, edge_res[:, 2], bool(slot_present[0] and slot_present[3]), fresh_raw[:, 0] & fresh_raw[:, 3] & (~bad_global)),
        (4, edge_res[:, 3], bool(slot_present[0] and slot_present[4]), fresh_raw[:, 0] & fresh_raw[:, 4] & (~bad_global)),
        (5, edge_res[:, 4] * 1.20, bool(slot_present[3] and slot_present[5]), fresh_raw[:, 3] & fresh_raw[:, 5] & (~bad_global)),
        (6, edge_res[:, 5] * 1.20, bool(slot_present[4] and slot_present[6]), fresh_raw[:, 4] & fresh_raw[:, 6] & (~bad_global)),
    )
    for e_idx, val_e, present_e, ok_e in accel_edge_specs:
        if present_e:
            edge_err[:, e_idx] = _window_rms(val_e, ok_e)

    # Edges 7..8 (cm): optical hand-reach residual |d(phi) - d_eff| * 100
    nat_conn = sess["raw"]["native_connected"]
    nat_pos = sess["raw"]["native_pos"]
    pause_all = sess["raw"]["pause_tracking"].astype(bool)
    ws = 0.5 * bo["shouldersWidth"]
    sd = bo["shouldersDistance"]
    l_ua = bo["upperArmLength"]
    l_la = bo["lowerArmLength"]
    max_neck_reach = max(1.45, ws + sd + l_ua + l_la + 0.40)
    p_nk = sess["ph"] + bo["headShift"] * sess["rh"][:, :, 2] - bo["neckLength"] * sess["rh"][:, :, 1]
    for e_idx, arm_i, arm_k, nc_i, sgn in ((7, 0, 7, 1, -1.0), (8, 1, 8, 2, +1.0)):
        if not (slot_present[arm_k] and slot_present[2] and np.any(nat_conn[:, nc_i])):
            continue
        hand_pos = nat_pos[:, nc_i].astype(np.float64)
        fin_h = np.all(np.isfinite(hand_pos), axis=-1)
        hp_safe = np.where(fin_h[:, None], hand_pos, 0.0)
        d_neck = np.linalg.norm(hp_safe - p_nk, axis=-1)
        ok_h = (
            nat_conn[:, nc_i].astype(bool)
            & (~bad_global)
            & (~pause_all)
            & fresh_raw[:, arm_k]
            & fresh_raw[:, 2]
            & fin_h
            & (np.linalg.norm(hp_safe, axis=-1) > 1e-4)
            & (d_neck <= max_neck_reach)
        )
        if not np.any(ok_h):
            continue
        p_sh = p_nk + np.einsum("fij,j->fi", R_aligned[:, 2], [sgn * ws, -sd, 0.0])
        p_el = p_sh + l_ua * (-R_aligned[:, arm_k, :, 1])
        d_hand = np.linalg.norm(hp_safe - p_el, axis=-1)
        val_cm = np.abs(d_hand - arm_deff[:, arm_i]) * 100.0
        edge_err[:, e_idx] = _window_rms(val_cm, ok_h)

    return {
        "pos_cm": pos_cm,
        "mount_deg": mount_deg,
        "yaw_deg": yaw_insp,
        "edge_err": edge_err,
        "R_rel_insp": R_rel_insp,
    }


def _build_insp_summary_json(
    p1: dict[str, np.ndarray],
    p2: dict[str, np.ndarray],
    slot_present: np.ndarray,
    mode_6t: bool,
) -> str:
    """Build strict ASCII JSON summary matching the locked V4.1 inspector schema."""
    def _clean_float(val: float | None) -> float | None:
        if val is None or not math.isfinite(float(val)):
            return None
        return float(val)

    def _mean_p95(arr: np.ndarray) -> tuple[float | None, float | None]:
        fin = arr[np.isfinite(arr)]
        if len(fin) == 0:
            return None, None
        return _clean_float(float(np.mean(fin))), _clean_float(float(np.percentile(fin, 95)))

    edges_summary = []
    for e_idx in range(9):
        p1_m, p1_95 = _mean_p95(p1["edge_err"][:, e_idx])
        p2_m, p2_95 = _mean_p95(p2["edge_err"][:, e_idx])
        delta_m = _clean_float(p2_m - p1_m) if (p1_m is not None and p2_m is not None) else None
        edges_summary.append({
            "idx": e_idx,
            "name": _INSP_EDGE_NAMES[e_idx],
            "unit": _INSP_EDGE_UNITS[e_idx],
            "p1_mean": p1_m,
            "p1_p95": p1_95,
            "p2_mean": p2_m,
            "p2_p95": p2_95,
            "delta_mean": delta_m,
        })

    bones_summary = []
    for k in range(9):
        present = bool(slot_present[k]) and not (mode_6t and k == 1)
        inc = _INSP_BONE_INCIDENT_EDGES[k]
        p1_em, p1_e95 = _mean_p95(p1["edge_err"][:, inc]) if present else (None, None)
        p2_em, p2_e95 = _mean_p95(p2["edge_err"][:, inc]) if present else (None, None)

        max_pos_shift_cm: float | None = None
        max_mount_shift_deg: float | None = None
        yaw_rms_deg: float | None = None
        yaw_max_deg: float | None = None

        if present:
            pos_k = p2["pos_cm"][:, k, :]
            fin_p = np.all(np.isfinite(pos_k), axis=-1)
            if np.any(fin_p):
                pv = pos_k[fin_p].astype(np.float64)
                max_pos_shift_cm = _clean_float(float(np.max(np.linalg.norm(pv - pv[0:1], axis=-1))))

            R_rel_k = p2["R_rel_insp"][:, k]
            if len(R_rel_k) > 0:
                ang = geodesic_deg(R_rel_k, np.broadcast_to(R_rel_k[0:1], R_rel_k.shape))
                max_mount_shift_deg = _clean_float(float(np.max(ang)))

            y1 = p1["yaw_deg"][:, k].astype(np.float64)
            y2 = p2["yaw_deg"][:, k].astype(np.float64)
            fin_y = np.isfinite(y1) & np.isfinite(y2)
            if np.any(fin_y):
                dy = wrap_deg(y2[fin_y] - y1[fin_y])
                yaw_rms_deg = _clean_float(float(np.sqrt(np.mean(dy * dy))))
                yaw_max_deg = _clean_float(float(np.max(np.abs(dy))))

        bones_summary.append({
            "idx": k,
            "name": _INSP_BONE_NAMES[k],
            "p1_edge_mean": p1_em,
            "p2_edge_mean": p2_em,
            "p1_edge_p95": p1_e95,
            "p2_edge_p95": p2_e95,
            "edge_unit": "cm" if k in (7, 8) else "m/s^2",
            "max_pos_shift_cm": max_pos_shift_cm,
            "max_mount_shift_deg": max_mount_shift_deg,
            "p1_p2_yaw_rms_deg": yaw_rms_deg,
            "p1_p2_yaw_max_deg": yaw_max_deg,
            "present": present,
        })

    payload = {
        "version": 1,
        "ref_algo_version": REF_ALGO_VERSION,
        "bone_names": list(_INSP_BONE_NAMES),
        "edge_names": list(_INSP_EDGE_NAMES),
        "edge_units": list(_INSP_EDGE_UNITS),
        "bone_incident_edges": [list(row) for row in _INSP_BONE_INCIDENT_EDGES],
        "edges": edges_summary,
        "bones": bones_summary,
        "has_pass2": True,
    }
    return json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _bind_leg_coordinates(measured, p_fk, u_hat, bo, leg_delta):
    """Change the board basis before final landing, two-link IK and MAP.

    For provisional mount C and supported mount A, D = C.T @ A.
    (R C) D = R A. Rotate the board-to-proximal offset back by D.T so the
    same point in board coordinates is retained. The proximal joint of the
    shin then moves with the knee. Fixed anatomical lengths stay on bone Y.
    """
    for k in range(3, 7):
        D = leg_delta[:, k - 3]
        anatomical = measured[:, k] @ D
        # Edges 2..5 terminate at L_TH, R_TH, L_SH, R_SH respectively.
        proximal = u_hat[:, k - 1, 3:]
        proximal[:] = np.einsum("nji,nj->ni", D, proximal)
        if k < 5:
            distal = u_hat[:, k + 1, :3]
            distal[:] = proximal
            distal[:, 1] -= bo["upperLegLength"]
            # The board offset in world coordinates has not changed.
            # Only the knee translation shifts the shin FK anchor.
            p_fk[:, k + 2] += bo["upperLegLength"] * (measured[:, k, :, 1] - anatomical[:, :, 1])
        measured[:, k] = anatomical


def _run_stage7_dcs_core(
    ph: np.ndarray,
    rh: np.ndarray,
    R_aligned: np.ndarray,
    aw_aligned: np.ndarray,
    u_hat_arr: np.ndarray,
    bo: dict[str, float],
    fresh_eff: np.ndarray,
    seg_id: np.ndarray,
    sub_spans: list[dict[str, Any]],
    t: np.ndarray,
    t_filt: np.ndarray,
    ph4: np.ndarray,
    rh4: np.ndarray,
    p_use: dict[str, float],
    full_map: bool,
    dt: np.ndarray,
    leg_delta: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run Stage 7 DCS + 0.75 s sphere + [5, 14] Hz wobble, optionally through banded SO(3) MAP."""
    n = len(t)
    z_but = 0.7071067811865476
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
    _, d_node = _compute_d2_sphere_edge_disagreement(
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
    # Estimate the neutral torso couplings once in sensor coordinates.
    # Their upright frame selector uses both thighs. Re-selecting after
    # a leg basis change would also change the shoulder and arm prior.
    neutral = []
    R_body_pre = np.zeros_like(R_aligned)
    for sp in sub_spans:
        s0, s1 = sp["s0"], sp["s1"]
        rel_0 = _compute_neutral_couplings_per_span(R_aligned, s0, s1)
        neutral.append(rel_0)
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

    out: dict[str, Any] = {
        "edge_res": edge_res,
        "r_acc": r_acc,
        "r_acc_bp": r_acc_bp,
        "geom": geom,
        "d_node": d_node,
        "p_sphere": p_sphere,
        "S_val": S_val,
        "w_dcs": w_dcs,
    }
    if not full_map:
        return out

    if leg_delta is not None:
        # Sensor-space velocity, trust and residual diagnostics above use
        # one observation chart. The final landing and anatomical prior
        # must be solved from the supported placements, not rotated later.
        _bind_leg_coordinates(R_aligned, p_fk_raw, u_hat_arr, bo, leg_delta)
        local_offs = _tracker_local_offsets_arr(bo, u_hat_arr)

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
    for sp, rel_0 in zip(sub_spans, neutral):
        s0, s1 = sp["s0"], sp["s1"]
        R_body[s0:s1] = _solve_r_body_batch_per_span(
            R_aligned[s0:s1], rh4[s0:s1], ph4[s0:s1], p_landed[s0:s1], w_dcs[s0:s1], bo, local_offs[s0:s1], rel_0
        )
    _guard_flexed_hip_r_body(R_body)

    R_opt = slerp_so3_batch(R_body, R_aligned, w_dcs)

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

    out["p_landed"] = p_landed
    out["R_body"] = R_body
    out["R_opt"] = R_opt
    return out


def reconstruct_reference(
    session_or_path: dict[str, Any] | str | Path,
    params: dict[str, float] | None = None,
    detect_strap_shifts: bool = True,
    use_meta_bo_strict: bool = False,
    verbose: bool = True,
    attachment_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the complete, self-consistent full-skeleton offline reference at native 160-200 Hz
    using the clean 2-pass outer feedback loop (V4.1)."""
    t_wall0 = time.perf_counter()
    sess = (
        session_or_path
        if isinstance(session_or_path, dict) and "R_meas_0" in session_or_path
        else load_calibrated_session(
            session_or_path, use_meta_bo_strict=use_meta_bo_strict, verbose=verbose
        )
    )
    attachment_events = resolve_attachment_events(sess["path"], attachment_events)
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

    insp_idx, insp_t_s, insp_reset_t_s = _build_insp_timeline(t, float(sess["fs_hz"]), sess["rc_segments"])

    # -----------------------------------------------------------------------
    # Stage 1 + Pass 1 Stage 2: Segment-wise 9x9 S^1 Yaw Smoother + Automatic Strap Splits
    # -----------------------------------------------------------------------
    sub_spans: list[dict[str, Any]] = []
    base_strap_shift_events: list[dict[str, Any]] = []

    L_0_pass1 = sess["L_mount"].copy()
    if mode_6t:
        L_0_pass1[:, 1] = L_0_pass1[:, 0]
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            L_0_pass1[:, k_arm] = L_0_pass1[:, 2]

    # V4.3: Solve in ONE continuous physical gauge across [0, n) so software resets
    # (yaw, mounting, full, proportion) never inject filter breaks, blind holes, or
    # crooked-stance yaw/tilt steps. Per-tracker physical IMU disconnects/reboots are
    # loosened strictly per tracker via phys_imu_breaks_by_k.
    phys_imu_breaks_by_k = sess.get("phys_imu_breaks_by_k") or {}
    prep_full = _build_prep_slice(sess, 0, n, include_com=False)
    rec_full = _reconstruct_span_pass2(
        prep_full,
        L_0_pass1,
        L_0_pass1,
        np.ones((n, 9), dtype=np.float64),
        anchor_start=False,
        start_prior_sigma_deg=120.0,
        phys_imu_breaks_by_k=phys_imu_breaks_by_k,
    )
    anchor_mount_src = str(sess.get("anchor_mount_src", sess["rc_segments"][0]["mount_src"]))
    sub_spans.append({
        "s0": 0,
        "s1": n,
        "rc": int(sess["rc"][0]),
        "reset_type": "start",
        "mount_src": anchor_mount_src,
        "reset_source": "",
        "geometry_reset": False,
        "split_kind": "continuous",
        "prep": prep_full,
        "rec": rec_full,
    })

    # Post-loop contiguity invariant: sub_spans must partition [0, n) with zero gaps or overlaps
    if not sub_spans or int(sub_spans[0]["s0"]) != 0 or int(sub_spans[-1]["s1"]) != n:
        raise RuntimeError(f"sub_spans failed to partition [0, {n}): count={len(sub_spans)}")
    for idx_sp in range(1, len(sub_spans)):
        if int(sub_spans[idx_sp]["s0"]) != int(sub_spans[idx_sp - 1]["s1"]):
            raise RuntimeError(
                f"sub_spans gap/overlap at index {idx_sp}: "
                f"prev_end={sub_spans[idx_sp - 1]['s1']} != cur_start={sub_spans[idx_sp]['s0']}"
            )

    yaw_reset_chains = _group_yaw_reset_chains(sub_spans)
    t_filt = t.copy()

    tau4 = 1.0 / (2.0 * math.pi * 4.0)
    z_but = 0.7071067811865476
    ph4 = zp_filtfilt_exact(ph, t_filt, tau4, z_but)
    rh4 = project_so3(zp_filtfilt_exact(rh.reshape(n, 9), t_filt, tau4, z_but).reshape(n, 3, 3))

    fresh_eff = fresh_raw.copy()
    for k in range(9):
        if not slot_present[k]:
            fresh_eff[:, k] = True

    global_stand_hmd_y = float(sess.get("global_stand_hmd_y", np.percentile(ph[:, 1], 95)))

    def _stitch_stage2(spans_in: list[dict[str, Any]], R_base_in: np.ndarray) -> dict[str, Any]:
        for chain_idxs in yaw_reset_chains:
            if len(chain_idxs) >= 2:
                _smooth_yaw_reset_chain([spans_in[idx] for idx in chain_idxs], sess)

        R_al_out = np.zeros((n, 9, 3, 3), dtype=np.float64)
        aw_al_out = np.zeros((n, 9, 3), dtype=np.float64)
        u_hat_out = np.zeros((n, 9, 6), dtype=np.float64)
        u_ch_out = np.zeros((n, 3), dtype=np.float64)
        yaw_out = np.zeros((n, 9), dtype=np.float64)
        sig_out = np.full((n, 9), 45.0, dtype=np.float64)
        obs_yaw_out = np.zeros((n, 9), dtype=np.float64)
        obs_strap_out = np.zeros((n, 9), dtype=np.float64)
        seg_id_out = np.zeros(n, dtype=np.int32)
        slip_ev: list[dict[str, Any]] = []
        bump_ev: list[dict[str, Any]] = []

        p_up = np.zeros(n, dtype=bool)
        p_sit = np.zeros(n, dtype=bool)
        p_kn = np.zeros(n, dtype=bool)
        p_lie = np.zeros(n, dtype=bool)
        sh_y = global_stand_hmd_y

        # Build per-tracker continuous global interpolants in unwrapped (theta + psi) gauge
        # across software resets so yaw_drift_deg and sigma_yaw_deg have zero boundary steps.
        psi_all = sess["psi"]
        span_interp: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for chain_idxs in yaw_reset_chains:
            for k in range(9):
                groups: list[list[int]] = [[chain_idxs[0]]]
                for j in range(1, len(chain_idxs)):
                    idx_prev = chain_idxs[j - 1]
                    idx_cur = chain_idxs[j]
                    b_pre = int(spans_in[idx_prev]["s1"]) - 1
                    b_post = int(spans_in[idx_cur]["s0"])
                    imu_br = _detect_boundary_imu_breaks(sess, b_pre, b_post)
                    dhw_k = float(wrap_rad(psi_all[b_post, k] - psi_all[b_pre, k]))
                    th_pre_k = float(spans_in[idx_prev]["rec"]["theta_smooth_deg"][-1, k]) * DEG2RAD
                    th_post_k = float(spans_in[idx_cur]["rec"]["theta_smooth_deg"][0, k]) * DEG2RAD
                    chg_k = float(wrap_rad(th_post_k - th_pre_k + dhw_k))
                    if bool(imu_br[k]) or abs(chg_k) > math.radians(6.0):
                        groups.append([idx_cur])
                    else:
                        groups[-1].append(idx_cur)
                for grp in groups:
                    tg_grp = np.concatenate([
                        float(t[int(spans_in[idx]["s0"])]) + spans_in[idx]["rec"]["t_g"]
                        for idx in grp
                    ])
                    tot_grp = np.unwrap(np.concatenate([
                        spans_in[idx]["rec"]["theta_smooth_deg"][:, k] * DEG2RAD
                        + float(psi_all[int(spans_in[idx]["s0"]), k])
                        for idx in grp
                    ]))
                    sig_grp = np.concatenate([
                        spans_in[idx]["rec"]["sigma_smooth_deg"][:, k]
                        for idx in grp
                    ])
                    for idx in grp:
                        span_interp[(idx, k)] = (tg_grp, tot_grp, sig_grp)

        for sub_i, sp in enumerate(spans_in):
            s0, s1 = sp["s0"], sp["s1"]
            prep_s, rec_s = sp["prep"], sp["rec"]
            ts = prep_s["t"]
            t_g = rec_s["t_g"]
            t_glob_s = t[s0:s1]
            seg_id_out[s0:s1] = sub_i

            th_full = np.zeros((s1 - s0, 9), dtype=np.float64)
            sig_full = np.zeros((s1 - s0, 9), dtype=np.float64)
            for k in range(9):
                tg_grp, tot_grp, sig_grp = span_interp[(sub_i, k)]
                th_full[:, k] = wrap_rad(np.interp(t_glob_s, tg_grp, tot_grp) - psi_all[s0:s1, k])
                sig_full[:, k] = np.interp(t_glob_s, tg_grp, sig_grp)
            yaw_out[s0:s1] = wrap_deg(th_full * RAD2DEG)
            sig_out[s0:s1] = sig_full

            R_al = rot_y_mat(th_full)
            R_al_out[s0:s1] = np.einsum("nkij,nkjl->nkil", R_al, R_base_in[s0:s1])
            aw_al_out[s0:s1] = np.einsum("nkij,nkj->nki", R_al, sess["a_w_0"][s0:s1])

            for e in range(9):
                u_hat_out[s0:s1, e] = rec_s["u_full"][e][None, :]
            u_ch_out[s0:s1] = np.array([
                rec_s["u_full"][1][3],
                bo["upperChestLength"] + bo["chestLength"] + rec_s["u_full"][1][4],
                rec_s["u_full"][1][5],
            ])[None, :]

            pst = rec_s["posture"]
            r_zp = prep_s["r_zp4"]
            hp_y = r_zp[:, 0, 1, 1]
            ch_y = r_zp[:, 2, 1, 1]
            tl_y = r_zp[:, 3, 1, 1]
            tr_y = r_zp[:, 4, 1, 1]
            sh_max = np.maximum(r_zp[:, 5, 1, 1], r_zp[:, 6, 1, 1])
            ref_sy = float(pst["stand_hmd_y"][0]) if np.any(pst["is_upright_obs"] & (~bad_global[s0:s1])) else global_stand_hmd_y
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

            p_up[s0:s1] = up_s
            p_sit[s0:s1] = sit_s
            p_kn[s0:s1] = kneel_s
            p_lie[s0:s1] = lie_s
            if np.any(up_s & (~bad_global[s0:s1])):
                sh_y = float(pst["stand_hmd_y"][0])

            obs_st = rec_s["obs_state"]
            cal_arm_ok = rec_s["cal_edge_locked"][6:8]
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
                oy = np.where(dead_post, 0.0, oy)
                obs_yaw_out[s0:s1, k] = oy

            adj_edges = {k: [e for e, p_e, c_e, _ in EDGES if (p_e == k or c_e == k) and (not mode_6t or e not in (0, 1, 6, 7)) and (mode_6t or e != 8)] for k in range(9)}
            u_eigs = rec_s["u_eigs"]
            k_norm = np.sqrt(np.sum(prep_s["k_f"] ** 2, axis=(-2, -1)))
            k_exc = _smoothstep_np((k_norm - 1.5) / 4.5)
            for k in range(9):
                if not slot_present[k] or not adj_edges[k]:
                    continue
                eig_k = max(u_eigs[e] for e in adj_edges[k])
                q_u = min(1.0, eig_k / 40.0)
                obs_strap_out[s0:s1, k] = q_u * k_exc[:, k] * fresh_raw[s0:s1, k].astype(np.float64) * (~bad_global[s0:s1]).astype(np.float64)

            for ev in rec_s.get("slip_events", []):
                ev_copy = dict(ev)
                ev_copy["t_global_s"] = float(t[s0] + ev["t_s"])
                slip_ev.append(ev_copy)
            for ev in rec_s.get("bump_events", []):
                ev_copy = dict(ev)
                ev_copy["t_global_s"] = float(t[s0] + ev["t_s"])
                bump_ev.append(ev_copy)

        # Preserve per-rc segment_boundaries metadata so downstream live-vs-ref comparators
        # keep exact frame_aligned classification (excluding xfer_* / batch_mount pre-mount spans).
        seg_bounds: list[dict[str, Any]] = []
        u_eigs_ref = spans_in[0]["rec"]["u_eigs"]
        for rcm_i, rcm in enumerate(sess["rc_segments"]):
            rs0, rs1 = int(rcm["s0"]), int(rcm["s1"])
            seg_bounds.append({
                "sub_idx": rcm_i,
                "reset_source": rcm.get("reset_source", ""),
                "geometry_reset": bool(rcm.get("geometry_reset", False)),
                "s0": rs0,
                "s1": rs1,
                "t0_s": float(t[rs0]),
                "t1_s": float(t[rs1 - 1]),
                "rc": int(rcm["rc"]),
                "reset_type": rcm["reset_type"],
                "split_kind": "continuous",
                "mount_src": rcm["mount_src"],
                "u_min_eig": {EDGES[e][3]: round(float(u_eigs_ref[e]), 2) for e in range(9)},
            })

        if mode_6t:
            R_al_out[:, 1] = R_al_out[:, 0]
            aw_al_out[:, 1] = aw_al_out[:, 0]
        for k_arm in (7, 8):
            if not slot_present[k_arm]:
                R_al_out[:, k_arm] = R_al_out[:, 2]
                aw_al_out[:, k_arm] = aw_al_out[:, 2]
                yaw_out[:, k_arm] = 0.0

        if not np.all(np.isfinite(R_al_out)):
            raise RuntimeError("Non-finite rotation detected in stitched R_aligned")
        frob_sq = np.sum(R_al_out * R_al_out, axis=(-2, -1))
        if float(np.min(frob_sq)) < 2.90 or float(np.max(frob_sq)) > 3.10:
            raise RuntimeError(
                f"Degenerate/all-zero rotation detected in stitched R_aligned: "
                f"frob_sq in [{float(np.min(frob_sq)):.4f}, {float(np.max(frob_sq)):.4f}]"
            )
        det_min = float(np.min(np.linalg.det(R_al_out)))
        if det_min < 0.99:
            raise RuntimeError(f"Non-SO(3) determinant detected in stitched R_aligned: min_det={det_min:.4f}")

        return {
            "R_aligned": R_al_out,
            "aw_aligned": aw_al_out,
            "u_hat_arr": u_hat_out,
            "u_ch_arr": u_ch_out,
            "yaw_drift_deg": yaw_out,
            "sigma_yaw_deg": sig_out,
            "obs_yaw": obs_yaw_out,
            "obs_strap": obs_strap_out,
            "seg_id": seg_id_out,
            "segment_boundaries": seg_bounds,
            "slip_events": slip_ev,
            "bump_events": bump_ev,
            "post_is_upright": p_up,
            "post_is_sit": p_sit,
            "post_is_kneel": p_kn,
            "post_is_lie": p_lie,
            "stand_hmd_y": sh_y,
        }

    # =======================================================================
    # PASS 1: Stages 2 -> 3 -> 4 -> 5 -> 6 -> 7 (up to w_dcs) + Snapshot P1
    # =======================================================================
    st1 = _stitch_stage2(sub_spans, sess["R_meas_0"])
    R_al_1 = st1["R_aligned"]
    aw_al_1 = st1["aw_aligned"]
    u_hat_1 = st1["u_hat_arr"]
    u_ch_1 = st1["u_ch_arr"]
    yaw_1 = st1["yaw_drift_deg"]
    sig_1 = st1["sigma_yaw_deg"]
    obs_yaw_1 = st1["obs_yaw"]
    obs_strap_1 = st1["obs_strap"]
    seg_id = st1["seg_id"]

    up_foot_pre1 = st1["post_is_upright"] & (~bad_global) & fresh_raw[:, 5] & fresh_raw[:, 6]
    y_floor_pre1: float | None = None
    if int(np.sum(up_foot_pre1)) >= 30:
        idx_uf = np.where(up_foot_pre1)[0]
        if len(idx_uf) > 6000:
            idx_uf = idx_uf[::max(1, len(idx_uf) // 6000)]
        fk_pre = build_full_skeleton_fk(
            ph[idx_uf], rh[idx_uf], R_al_1[idx_uf], bo, u_hat_1[idx_uf], r_spine=None
        )
        y_floor_pre1 = float(
            np.percentile(np.minimum(fk_pre["tail_pos"][:, 10, 1], fk_pre["tail_pos"][:, 11, 1]), 5)
        )

    M_s3_1, m_ref_deg_1, obs_mount_clean_1, _ = _estimate_offline_mounting(
        sess,
        sub_spans,
        R_al_1,
        aw_al_1,
        st1["post_is_sit"],
        st1["post_is_kneel"],
        st1["post_is_lie"],
        obs_yaw_1,
        sig_1,
        st1["stand_hmd_y"],
        detect_strap_shifts=detect_strap_shifts,
        y_floor_m=y_floor_pre1,
        attachment_events=attachment_events,
    )
    m_apply_s3_1 = np.radians(m_ref_deg_1)
    if mode_6t:
        m_apply_s3_1[:, 1] = m_apply_s3_1[:, 0]
        M_s3_1[:, 1] = M_s3_1[:, 0]
    for k in range(7):
        R_al_1[:, k] = np.einsum("fij,fjk->fik", R_al_1[:, k], M_s3_1[:, k])
    for ei, (_, p_e, c_e, _) in enumerate(EDGES):
        if p_e < 7:
            u_hat_1[:, ei, :3] = np.einsum("fji,fj->fi", M_s3_1[:, p_e], u_hat_1[:, ei, :3])
        if c_e < 7:
            u_hat_1[:, ei, 3:] = np.einsum("fji,fj->fi", M_s3_1[:, c_e], u_hat_1[:, ei, 3:])
    u_ch_1 = np.einsum("fji,fj->fi", M_s3_1[:, 2], u_ch_1)
    if mode_6t:
        R_al_1[:, 1] = R_al_1[:, 0]

    arm_deff_1 = np.full((n, 2), bo["lowerArmLength"] + _ARM_HMM_GRIP_CTRL_M, dtype=np.float64)
    _solve_arm_controller_yaw_chains(
        sess,
        sub_spans,
        yaw_reset_chains,
        R_al_1,
        aw_al_1,
        yaw_1,
        sig_1,
        obs_yaw_1,
        u_hat_1,
        st1["post_is_upright"],
        st1["post_is_sit"],
        st1["post_is_kneel"],
        st1["post_is_lie"],
        obs_mount_clean=obs_mount_clean_1,
        d_eff_out=arm_deff_1,
    )

    m_apply_1 = m_apply_s3_1.copy()
    M_mount_1 = M_s3_1.copy()
    pcb_to_prox_1 = np.full((n, 9, 3), np.nan, dtype=np.float64)
    _, L_mount_ref_1 = recover_attachments(
        sess,
        sub_spans,
        yaw_1,
        sig_1,
        m_apply_1,
        R_al_1,
        aw_al_1,
        u_hat_1,
        u_ch_1,
        obs_strap_1,
        attachment_events,
        detect_changes=detect_strap_shifts,
        pcb_to_prox=pcb_to_prox_1,
        M_mount=M_mount_1,
    )

    # The observation chart already includes corroborated spins. A
    # residual detector here could revive a rejected turn across a reset,
    # tracking pause or unobserved leg.
    if mode_6t:
        R_al_1[:, 1] = R_al_1[:, 0]
        aw_al_1[:, 1] = aw_al_1[:, 0]
        L_mount_ref_1[:, 1] = L_mount_ref_1[:, 0]
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            m_apply_1[:, k_arm] = m_apply_1[:, 2]
            R_al_1[:, k_arm] = R_al_1[:, 2]
            aw_al_1[:, k_arm] = aw_al_1[:, 2]
            L_mount_ref_1[:, k_arm] = L_mount_ref_1[:, 2]

    st7_1 = _run_stage7_dcs_core(
        ph, rh, R_al_1, aw_al_1, u_hat_1, bo, fresh_eff, seg_id, sub_spans,
        t, t_filt, ph4, rh4, p_use, full_map=False, dt=dt,
    )
    w_dcs_1 = st7_1["w_dcs"]
    insp_p1 = _snapshot_inspector_pass(
        sess, insp_idx, L_mount_ref_1, pcb_to_prox_1, yaw_1, st7_1["edge_res"], R_al_1, arm_deff_1
    )

    # =======================================================================
    # PASS 2: Outer Feedback Loop
    # Feed Pass 1's provisional leg chart (L_mount_ref_1 on 3..6), torso base,
    # and Stage 7 clean-frame wobble weights (w_dcs_1) back into Pass 2 Stage 2,
    # then solve Pass 2 Stage 3 fresh from L_0 (zero prior double-counting!).
    # =======================================================================
    L_base_p2 = sess["L_mount"].copy()
    for k in range(3):
        if slot_present[k] and not (mode_6t and k == 1):
            # Strip Pass 1 Stage 3 axial mount so Pass 2 carries ONLY torso pitch/roll tilts
            L_base_p2[:, k] = L_mount_ref_1[:, k] @ rot_y_mat(m_apply_s3_1[:, k])
    for k in (3, 4, 5, 6):
        if slot_present[k]:
            # Carry the provisional chart into Pass 2 Stage 2 yaw and strap solve
            L_base_p2[:, k] = L_mount_ref_1[:, k]
    if mode_6t:
        L_base_p2[:, 1] = L_base_p2[:, 0]
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            L_base_p2[:, k_arm] = L_base_p2[:, 2]

    dL_p2 = np.einsum("fkji,fkjl->fkil", sess["L_mount"], L_base_p2)
    R_meas_p2 = np.einsum("fkij,fkjl->fkil", sess["R_meas_0"], dL_p2)
    if mode_6t:
        R_meas_p2[:, 1] = R_meas_p2[:, 0]
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            R_meas_p2[:, k_arm] = R_meas_p2[:, 2]

    L_0_sync = sess["L_mount"].copy()
    if mode_6t:
        L_0_sync[:, 1] = L_0_sync[:, 0]
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            L_0_sync[:, k_arm] = L_0_sync[:, 2]

    sub_spans_p2: list[dict[str, Any]] = []
    for sp in sub_spans:
        s0, s1 = int(sp["s0"]), int(sp["s1"])
        prep_1 = sp["prep"]
        ts = prep_1["t"]
        r_zp4_p2 = project_so3(
            zp_filtfilt_exact(
                R_meas_p2[s0:s1].reshape(s1 - s0, 81), ts, tau4, zeta=z_but, gap_reset_s=0.15
            ).reshape(s1 - s0, 9, 3, 3)
        )
        prep_p2 = dict(prep_1)
        prep_p2["r_adj"] = R_meas_p2[s0:s1]
        prep_p2["r_zp4"] = r_zp4_p2

        rec_p2 = _reconstruct_span_pass2(
            prep_p2,
            L_0_sync[s0:s1],
            L_base_p2[s0:s1],
            w_dcs_1[s0:s1],
            anchor_start=False,
            start_prior_sigma_deg=120.0,
            phys_imu_breaks_by_k=phys_imu_breaks_by_k,
        )
        sub_spans_p2.append({
            "s0": s0,
            "s1": s1,
            "rc": sp["rc"],
            "reset_type": sp["reset_type"],
            "mount_src": sp["mount_src"],
            "reset_source": sp.get("reset_source", ""),
            "geometry_reset": sp.get("geometry_reset", False),
            "split_kind": sp["split_kind"],
            "prep": prep_p2,
            "rec": rec_p2,
        })

    st2 = _stitch_stage2(sub_spans_p2, R_meas_p2)
    R_aligned = st2["R_aligned"]
    aw_aligned = st2["aw_aligned"]
    u_hat_arr = st2["u_hat_arr"]
    u_ch_arr = st2["u_ch_arr"]
    yaw_drift_deg = st2["yaw_drift_deg"]
    sigma_yaw_deg = st2["sigma_yaw_deg"]
    obs_yaw = st2["obs_yaw"]
    obs_strap = st2["obs_strap"]
    seg_id = st2["seg_id"]
    segment_boundaries = st2["segment_boundaries"]
    all_slip_events = st2["slip_events"]
    all_bump_events = st2["bump_events"]
    post_is_upright = st2["post_is_upright"]
    post_is_sit = st2["post_is_sit"]
    post_is_kneel = st2["post_is_kneel"]
    post_is_lie = st2["post_is_lie"]
    stand_hmd_y = st2["stand_hmd_y"]

    strap_shift_events: list[dict[str, Any]] = list(base_strap_shift_events)

    # Pre-mounting floor reference for Pass 2 Stage 3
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

    # Pass 2 Stage 3: Solve torso 1D mounting + full 3D SO(3) leg mounting FRESH from L_0
    # using Pass 2's improved yaw_drift_deg and Pass 1's clean w_dcs_1 wobble weights
    # (zero double-counting of Pass 1's leg mounting!).
    R_al_p2_raw = R_aligned.copy()
    R_al_p2_raw[:, 3:7] = np.einsum(
        "nkij,nkjl->nkil", rot_y_mat(np.radians(yaw_drift_deg[:, 3:7])), sess["R_meas_0"][:, 3:7]
    )
    M_s3_2, m_ref_deg, obs_mount_clean, mount_shift_events = _estimate_offline_mounting(
        sess,
        sub_spans_p2,
        R_al_p2_raw,
        aw_aligned,
        post_is_sit,
        post_is_kneel,
        post_is_lie,
        obs_yaw,
        sigma_yaw_deg,
        stand_hmd_y,
        detect_strap_shifts=detect_strap_shifts,
        y_floor_m=y_floor_pre,
        attachment_events=attachment_events,
        L_base=sess["L_mount"],
        w_dcs=w_dcs_1,
    )
    if mount_shift_events:
        strap_shift_events.extend(mount_shift_events)
        strap_shift_events.sort(key=lambda ev: ev["t_s"])

    m_apply_s3_2 = np.radians(m_ref_deg)
    if mode_6t:
        m_apply_s3_2[:, 1] = m_apply_s3_2[:, 0]
        M_s3_2[:, 1] = M_s3_2[:, 0]
    # Incremental transform from L_base_p2 -> L_0 @ M_s3_2 for transporting u_hat_arr cleanly
    dM_p2 = np.einsum("nkji,nkjl->nkil", dL_p2, M_s3_2)
    for k in range(3):
        R_aligned[:, k] = np.einsum("fij,fjk->fik", R_aligned[:, k], M_s3_2[:, k])
    for k in (3, 4, 5, 6):
        R_aligned[:, k] = np.einsum("fij,fjk->fik", R_al_p2_raw[:, k], M_s3_2[:, k])
    for ei, (_, p_e, c_e, _) in enumerate(EDGES):
        if p_e < 7:
            u_hat_arr[:, ei, :3] = np.einsum("fji,fj->fi", dM_p2[:, p_e], u_hat_arr[:, ei, :3])
        if c_e < 7:
            u_hat_arr[:, ei, 3:] = np.einsum("fji,fj->fi", dM_p2[:, c_e], u_hat_arr[:, ei, 3:])
    u_ch_arr = np.einsum("fji,fj->fi", dM_p2[:, 2], u_ch_arr)
    if mode_6t:
        R_aligned[:, 1] = R_aligned[:, 0]

    # Pass 2 Stage 4 (ref_v4_4): Guarded 1.5 Hz elbow-accel + high-G diffusion + static-pose gate
    _v44_helpers = {
        "GRIP_CTRL_M": _ARM_HMM_GRIP_CTRL_M,
        "K_GRID": _ARM_HMM_K_GRID,
        "SIGMA_D_MARG_M": _ARM_HMM_SIGMA_D_MARG_M,
        "prepare_arm_span_geometry": _prepare_arm_span_geometry,
        "estimate_arm_chain_d_eff": _estimate_arm_chain_d_eff,
        "build_arm_bin_logliks": _build_arm_bin_logliks,
        "detect_ctrl_optical_glitch_mask": _detect_ctrl_optical_glitch_mask,
        "detect_boundary_imu_breaks": _detect_boundary_imu_breaks,
        "logsumexp_1d": _logsumexp_1d,
        "circular_convolve_log": _circular_convolve_log,
        "make_wrapped_gaussian_kernel": _make_wrapped_gaussian_kernel,
    }
    arm_deff_2 = np.full((n, 2), bo["lowerArmLength"] + _ARM_HMM_GRIP_CTRL_M, dtype=np.float64)
    solve_arm_controller_yaw_chains_v44(
        sess,
        sub_spans_p2,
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
        _v44_helpers,
        obs_mount_clean=obs_mount_clean,
        d_eff_out=arm_deff_2,
    )

    # Pass 2 Stage 5: Re-solve continuous attachments and body yaw refinements
    # on original L_0 gauge with Pass 2 full 3D M_mount_2 and w_dcs_1 weights.
    m_apply_rad = m_apply_s3_2.copy()
    M_mount_2 = M_s3_2.copy()
    m_ref_deg = np.degrees(m_apply_rad)
    # Sync R_aligned[:, :7] to exact pre-Stage-5 gauge Ry(yaw_drift_deg) @ R_meas_0 @ M_mount_2
    R_yaw_body = rot_y_mat(np.radians(yaw_drift_deg[:, :7]))
    R_aligned[:, :7] = np.einsum(
        "nkij,nkjm,nkml->nkil", R_yaw_body, sess["R_meas_0"][:, :7], M_mount_2[:, :7]
    )
    if mode_6t:
        R_aligned[:, 1] = R_aligned[:, 0]

    pcb_to_prox_2 = np.full((n, 9, 3), np.nan, dtype=np.float64)
    deferred_hip_levers = []
    attachment_diagnostics, L_mount_ref = recover_attachments(
        sess,
        sub_spans_p2,
        yaw_drift_deg,
        sigma_yaw_deg,
        m_apply_rad,
        R_aligned,
        aw_aligned,
        u_hat_arr,
        u_ch_arr,
        obs_strap,
        attachment_events,
        detect_changes=detect_strap_shifts,
        frame_weights=w_dcs_1,
        pcb_to_prox=pcb_to_prox_2,
        M_mount=M_mount_2,
        deferred_hip_levers=deferred_hip_levers,
    )

    # Pass 2 Stage 6. Solve physical leg placement from the aligned L0
    # board rotations. The provisional chart is not a measurement, prior,
    # or warm start. Keep its sensor coordinates through confidence and
    # sphere inference below so anatomical tilt cannot alter arm trust.
    physical, twist, leg_obs, leg_events, _ = solve_leg_mounting_3d(
        sess, R_al_p2_raw, post_is_sit | post_is_kneel | post_is_lie,
        attachment_events=attachment_events, w_dcs=w_dcs_1, detect_strap_shifts=detect_strap_shifts,
    )
    final_legs = sess["L_mount"][:, 3:7] @ physical[:, 3:7]
    leg_delta = L_mount_ref[:, 3:7].swapaxes(-1, -2) @ final_legs
    L_mount_ref[:, 3:7] = final_legs
    m_ref_deg[:, 3:7] = twist
    obs_mount_clean[:, 3:7] = leg_obs
    del physical, final_legs
    strap_shift_events.extend(leg_events)
    # No residual second application of the same leg observation.
    attachment_diagnostics["knee_axial_events"] = []
    for event in attachment_diagnostics["inferred_events"]:
        event_time = 0.5 * (event["start_s"] + event["end_s"])
        frame = min(n - 1, int(np.searchsorted(t, event_time)))
        strap_shift_events.append(dict(
            t_s=event_time,
            rc=int(sess["rc"][frame]),
            kind="attachment_change_" + event["tracker"],
            score=event["score"],
        ))
    strap_shift_events.sort(key=lambda event: event["t_s"])
    if mode_6t:
        R_aligned[:, 1] = R_aligned[:, 0]
        aw_aligned[:, 1] = aw_aligned[:, 0]
        L_mount_ref[:, 1] = L_mount_ref[:, 0]

    # Mirror absent arms cleanly to post-mount CHEST
    for k_arm in (7, 8):
        if not slot_present[k_arm]:
            m_apply_rad[:, k_arm] = m_apply_rad[:, 2]
            R_aligned[:, k_arm] = R_aligned[:, 2]
            aw_aligned[:, k_arm] = aw_aligned[:, 2]
            L_mount_ref[:, k_arm] = L_mount_ref[:, 2]

    # -----------------------------------------------------------------------
    # Pass 2 Stage 7: Offline 4-Step DCS + 0.75 s V2/D2_B2 Sphere + [5, 14] Hz Wobble + Banded SO(3) MAP
    # -----------------------------------------------------------------------
    st7_2 = _run_stage7_dcs_core(
        ph, rh, R_aligned, aw_aligned, u_hat_arr, bo, fresh_eff, seg_id, sub_spans_p2,
        t, t_filt, ph4, rh4, p_use, full_map=True, dt=dt, leg_delta=leg_delta,
    )
    edge_res = st7_2["edge_res"]
    r_acc = st7_2["r_acc"]
    r_acc_bp = st7_2["r_acc_bp"]
    geom = st7_2["geom"]
    d_node = st7_2["d_node"]
    p_sphere = st7_2["p_sphere"]
    p_landed = st7_2["p_landed"]
    S_val = st7_2["S_val"]
    w_dcs = st7_2["w_dcs"]
    R_body = st7_2["R_body"]
    R_opt = st7_2["R_opt"]

    # Do not let an inferred HIP position change the pose or its confidence.
    # After the fit, use one consistent board location for all reported joint
    # levers and tracker positions. Edge residuals still describe the fit.
    for target, inferred in deferred_hip_levers:
        target[:] = inferred

    insp_p2 = _snapshot_inspector_pass(
        sess, insp_idx, L_mount_ref, pcb_to_prox_2, yaw_drift_deg, edge_res, R_aligned, arm_deff_2
    )
    insp_summary_json = _build_insp_summary_json(insp_p1, insp_p2, slot_present, mode_6t)
    dt_med = float(np.median(dt))

    # -----------------------------------------------------------------------
    # Stage 8: Polished M2c 3D Constant-Arc-Length Spine Curve + Full 18-Bone Rigid FK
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
        bmc = sess.get("base_mount_conf")
        mc_seg = (
            np.broadcast_to(bmc[None, :], (s1 - s0, 9)).astype(np.float64)
            if bmc is not None
            else sess["mount_conf"][s0:s1].astype(np.float64)
        )
        msrc = sp["mount_src"]
        base_m = 1.0 if ("explicit" in msrc or "post_mount" in msrc or "native_prior" in msrc) else 0.90
        mount_base_conf[s0:s1] = np.where(mc_seg > 0.5, base_m, 0.15)
    mount_base_conf *= fresh_raw.astype(np.float64) * (~bad_global[:, None]).astype(np.float64)
    mount_base_conf[in_shift_zone] *= 0.25

    obs_mount = obs_mount_clean.copy()
    obs_mount[in_shift_zone] *= 0.25
    obs_mount[:, 7:9] = 0.0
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

    # Project continuous physical-gauge (theta_phys, m_phys) algebraically onto live's per-rc
    # (psi_live, L_live) gauge for live-vs-ref KPI comparison & Viewer Equalize seeding,
    # keeping all 3D physical outputs (R_imu_ref, bone_rot, L_mount_ref, u_hat, Inspector)
    # 100% continuous across all software resets.
    psi_live_exp = sess.get("psi_live", sess["psi"])
    yaw_drift_export = np.zeros_like(yaw_drift_deg)
    m_ref_export = np.zeros_like(m_ref_deg)
    pcb_local_export = np.zeros_like(L_mount_ref)
    for k in range(9):
        if not slot_present[k]:
            yaw_drift_export[:, k] = 0.0
            m_ref_export[:, k] = 0.0
            pcb_local_export[:, k] = L_mount_ref[:, k]
            continue
        d_psi_deg = np.degrees(sess["psi"][:, k] - psi_live_exp[:, k])
        yaw_drift_export[:, k] = wrap_deg(yaw_drift_deg[:, k] + d_psi_deg)
        dy_deg = np.zeros(n, dtype=np.float64)
        for sm in sess["rc_segments"]:
            rs0, rs1 = int(sm["s0"]), int(sm["s1"])
            dy_deg[rs0:rs1] = _l_mount_step_yaw_deg(sess["L_mount"][rs0, k], sm["L_mount"][k])
        if k < 7:
            m_ref_export[:, k] = wrap_deg(m_ref_deg[:, k] + dy_deg)
        else:
            m_ref_export[:, k] = wrap_deg(dy_deg)
        pcb_local_export[:, k] = np.einsum(
            "fij,fjk->fik", L_mount_ref[:, k], rot_y_mat(np.radians(m_ref_export[:, k]))
        )
    if mode_6t:
        yaw_drift_export[:, 1] = yaw_drift_export[:, 0]
        m_ref_export[:, 1] = m_ref_export[:, 0]
        pcb_local_export[:, 1] = pcb_local_export[:, 0]

    return {
        "detect_strap_shifts": bool(detect_strap_shifts),
        "attachment_events": normalize_attachment_events(attachment_events),
        "attachment_diagnostics": attachment_diagnostics,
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
        "accel_polarity_faults": dict(sess.get("accel_polarity_faults", {})),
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
        "pcb_local_rot": pcb_local_export,
        "L_mount_ref": L_mount_ref,
        "mount_conf": mount_base_conf,
        "psi_seg_rad": psi_live_exp,
        "m_ref_deg": m_ref_export,
        "u_hat": u_hat_arr,
        "u_ch_vec": u_ch_arr,
        "yaw_drift_deg": yaw_drift_export,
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
        # V4.1 Inspector payload (Pass 1 vs Pass 2)
        "insp_t_s": insp_t_s,
        "insp_reset_t_s": insp_reset_t_s,
        "insp_p1_pos_cm": insp_p1["pos_cm"],
        "insp_p2_pos_cm": insp_p2["pos_cm"],
        "insp_p1_mount_deg": insp_p1["mount_deg"],
        "insp_p2_mount_deg": insp_p2["mount_deg"],
        "insp_p1_yaw_deg": insp_p1["yaw_deg"],
        "insp_p2_yaw_deg": insp_p2["yaw_deg"],
        "insp_p1_edge_err": insp_p1["edge_err"],
        "insp_p2_edge_err": insp_p2["edge_err"],
        "insp_summary_json": insp_summary_json,
    }


# ---------------------------------------------------------------------------
# Versioned Cache (`load_or_build_reference`)
# ---------------------------------------------------------------------------

_JSON_META_KEYS = (
    "attachment_events",
    "detect_strap_shifts",
    "attachment_diagnostics",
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
    "accel_polarity_faults",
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
    "insp_t_s",
    "insp_reset_t_s",
    "insp_p1_pos_cm",
    "insp_p2_pos_cm",
    "insp_p1_mount_deg",
    "insp_p2_mount_deg",
    "insp_p1_yaw_deg",
    "insp_p2_yaw_deg",
    "insp_p1_edge_err",
    "insp_p2_edge_err",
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
    from ref_cache_lookup import compute_input_content_sig

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    meta_blob = {k: ref[k] for k in _JSON_META_KEYS}
    meta_blob["input_sig"] = _input_signature(bin_path)
    meta_blob["input_content_sig"] = compute_input_content_sig(bin_path)
    meta_blob["use_meta_bo_strict"] = bool(strict_bo)

    payload: dict[str, Any] = {
        "__meta_json__": np.array(json.dumps(meta_blob)),
        "__ref_algo_hash__": np.array(ref["ref_algo_hash"]),
        "insp_summary_json": np.array(str(ref["insp_summary_json"])),
    }
    for k in _ARRAY_KEYS:
        arr = np.asarray(ref[k])
        if arr.dtype == np.float64 and k not in _FLOAT64_CACHE_KEYS:
            payload[k] = arr.astype(np.float32)
        else:
            payload[k] = arr

    with tempfile.NamedTemporaryFile(dir=cache_file.parent, prefix=cache_file.stem + ".", suffix=".npz",
                                     delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez(tmp_path, **payload)
        os.replace(tmp_path, cache_file)
    finally:
        tmp_path.unlink(missing_ok=True)


def _try_load_reference_npz(cache_file: Path, bin_path: Path, expected_hash: str, strict_bo: bool,
                            events=None, detect_strap_shifts=True) -> dict[str, Any] | None:
    if not cache_file.is_file():
        return None
    try:
        with np.load(cache_file, allow_pickle=False) as z:
            stored_hash = str(z["__ref_algo_hash__"].item())
            if stored_hash != expected_hash:
                return None
            meta_blob = json.loads(str(z["__meta_json__"].item()))
            if (meta_blob.get("attachment_events") != normalize_attachment_events(events)
                    or meta_blob.get("detect_strap_shifts") != bool(detect_strap_shifts)):
                return None
            if bool(meta_blob.get("use_meta_bo_strict", False)) != bool(strict_bo):
                return None
            from ref_cache_lookup import ref_meta_matches_input

            if not ref_meta_matches_input(cache_file, meta_blob, bin_path):
                return None
            ref: dict[str, Any] = {k: meta_blob[k] for k in _JSON_META_KEYS}
            for k in _ARRAY_KEYS:
                ref[k] = z[k]
            ref["insp_summary_json"] = str(z["insp_summary_json"].item())
            assert float(ref["max_bone_stretch_mm"]) < 1e-4
            return ref
    except Exception:
        return None


def reference_cache_path(slimebin_path, cache_dir=None, *, attachment_events=None,
                         detect_strap_shifts=True, use_meta_bo_strict=False):
    """Versioned independent reference store. Preserve existing baseline NPZs."""
    path = Path(slimebin_path)
    root = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    options = dict(events=resolve_attachment_events(path,attachment_events), shifts=bool(detect_strap_shifts),
                   strict=bool(use_meta_bo_strict), input=_input_signature(path))
    tag = hashlib.sha256(json.dumps(options, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]
    return root / REF_ALGO_VERSION / compute_ref_algo_hash() / tag / (path.stem + ".ref.npz")


def load_or_build_reference(
    slimebin_path: str | Path,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
    use_meta_bo_strict: bool = False,
    detect_strap_shifts: bool = True,
    verbose: bool = True,
    attachment_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the current native reference or load its matching variant."""
    bin_path = Path(slimebin_path).resolve()
    attachment_events = resolve_attachment_events(bin_path, attachment_events)
    original_signature = _input_signature(bin_path)
    cache_file = reference_cache_path(bin_path,cache_dir,attachment_events=attachment_events,
                                     detect_strap_shifts=detect_strap_shifts,use_meta_bo_strict=use_meta_bo_strict)
    cur_hash = compute_ref_algo_hash()

    if not force_rebuild:
        from ref_cache_lookup import resolve_existing_reference_cache_path

        resolved = resolve_existing_reference_cache_path(
            bin_path,
            cache_dir,
            attachment_events=attachment_events,
            detect_strap_shifts=detect_strap_shifts,
            use_meta_bo_strict=use_meta_bo_strict,
        )
        load_target = resolved if resolved is not None else cache_file
        cached = _try_load_reference_npz(load_target, bin_path, cur_hash, use_meta_bo_strict, attachment_events, detect_strap_shifts)
        if cached is not None:
            if verbose:
                print(
                    f"[OfflineRef] Cache HIT ({load_target.name}, hash={cur_hash[:12]}, "
                    f"maxStretch={cached['max_bone_stretch_mm']:.6f} mm)"
                )
            return cached

    ref = reconstruct_reference(
        bin_path,
        detect_strap_shifts=detect_strap_shifts,
        use_meta_bo_strict=use_meta_bo_strict,
        verbose=verbose,
        attachment_events=attachment_events,
    )
    if original_signature != _input_signature(bin_path):
        raise RuntimeError(f"Recording or calibration metadata changed during reconstruction: {bin_path}")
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
    if ref.get("accel_polarity_faults"):
        lines.append("Stage 0 O_24 accel-polarity fixes: " + ", ".join(
            f"{nm}={info['op']} (votes={info['n_votes']}, ratio={info['mean_ratio']:.3f}, "
            f"r2={info['mean_r2_raw']:.2f}->{info['mean_r2_fixed']:.2f})"
            for nm, info in ref["accel_polarity_faults"].items()
        ))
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
    ap.add_argument("--out", type=Path, default=None, help="Explicit output .ref.npz path (isolated; never touches ref_cache)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path")
    observations = ap.add_mutually_exclusive_group()
    observations.add_argument("--attachment-events", type=Path, help="Use this JSON list of tracker handling intervals")
    observations.add_argument("--blind", action="store_true", help="Ignore trusted recorded handling observations")
    args = ap.parse_args()
    events = [] if args.blind else None
    if args.attachment_events:
        events = json.loads(args.attachment_events.read_text(encoding="utf-8-sig"))

    if args.out is not None:
        bin_path = Path(args.slimebin).resolve()
        ref = reconstruct_reference(
            bin_path,
            detect_strap_shifts=not args.no_strap_split,
            use_meta_bo_strict=args.strict_meta_bo,
            attachment_events=events,
            verbose=True,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        _save_reference_npz(args.out, ref, bin_path, args.strict_meta_bo)
        sz_mb = args.out.stat().st_size / (1024.0 * 1024.0)
        print(f"[OfflineRef {REF_ALGO_VERSION}] Saved isolated ref: {args.out} ({sz_mb:.1f} MB)")
    elif args.no_cache:
        ref = reconstruct_reference(
            args.slimebin,
            detect_strap_shifts=not args.no_strap_split,
            use_meta_bo_strict=args.strict_meta_bo,
            attachment_events=events,
            verbose=True,
        )
    else:
        ref = load_or_build_reference(
            args.slimebin,
            cache_dir=args.cache_dir,
            force_rebuild=args.force,
            use_meta_bo_strict=args.strict_meta_bo,
            attachment_events=events,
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
