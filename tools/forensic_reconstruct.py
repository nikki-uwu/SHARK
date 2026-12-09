"""Non-Causal Full-Rate (160-200 Hz) Forward-Backward Forensic Strap & Drift X-Ray Analyzer.

Clean, self-contained physics reconstruction engine using:
  1. Variable-dt continuous-time zero-phase 4th-order SVF (zpSVF4, 0.000 ms lag)
     + zero-phase 4.0 Hz SO(3) orientation smoothing + [0.25, 0.90] Hz chest CoM bandpass.
  2. Drift-aligned 2-pass 6-DOF edge strap lever-arm solver (u_hat) across full, forward,
     and backward windows to detect physical strap migration (cm) without yaw-drift contamination.
  3. Sliding-window spatial 9x9 circular factor graph (widest-path Dijkstra spanning-tree
     init + Cauchy-IRLS on S^1, matching AutoHeadingRecovery) fused across time via exact
     forward & backward Markov-chain information filters with adaptive slip-break Q,
     bump-vs-slip separation, and strict UNOBSERVABLE dead-zone flagging.
  4. Per-edge residual r_edge(t) and sparse L1 star-graph node-fault residual r_node(t, k)
     to pinpoint single-tracker hand pokes, floor contact, and chair cushion shifts,
     alongside 3D constant-arc-length Cosserat M2c AnalyticalSmoothSpine & relative RPY.

Dependencies: NumPy + standard library + read_highrate_rec.load_slimebin only.
Strictly read-only with respect to recordings and production SlimeVR-Server source.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from read_highrate_rec import IMU_NAMES, load_slimebin  # noqa: E402

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

SHORT_NAMES = ["HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA"]

# 9 kinematic edges matching OnlineTrackerPositionEstimator.kt / AutoHeadingRecovery.kt
EDGES: list[tuple[int, int, int, str]] = [
    (0, 0, 1, "HIP->WAIST"),
    (1, 1, 2, "WAIST->CHEST"),
    (2, 0, 3, "HIP->L_TH"),
    (3, 0, 4, "HIP->R_TH"),
    (4, 3, 5, "L_TH->L_SH"),
    (5, 4, 6, "R_TH->R_SH"),
    (6, 2, 7, "CH->L_UA"),
    (7, 2, 8, "CH->R_UA"),
    (8, 0, 2, "HIP->CHEST"),
]

# Nominal anatomical offsets (parent local frame, child local frame) in meters
NOMINAL_EDGE_U: dict[int, tuple[np.ndarray, np.ndarray]] = {
    0: (np.array([0.0, +0.0205, 0.0]), np.array([0.0, -0.0923, 0.0])),
    1: (np.array([0.0, +0.0923, 0.0]), np.array([0.0, -0.1999, 0.0])),
    2: (np.array([-0.13, -0.0205, 0.0]), np.array([0.0, +0.2089, 0.0])),
    3: (np.array([+0.13, -0.0205, 0.0]), np.array([0.0, +0.2089, 0.0])),
    4: (np.array([0.0, -0.2089, 0.0]), np.array([0.0, +0.2541, 0.0])),
    5: (np.array([0.0, -0.2089, 0.0]), np.array([0.0, +0.2541, 0.0])),
    6: (np.array([-0.175, +0.10, 0.0]), np.array([0.0, +0.1585, 0.0])),
    7: (np.array([+0.175, +0.10, 0.0]), np.array([0.0, +0.1585, 0.0])),
    8: (np.array([0.0, +0.1129, 0.0]), np.array([0.0, -0.2922, 0.0])),
}

DEFAULT_HEAD_SHIFT = 0.08
DEFAULT_NECK_LENGTH = 0.145
DEFAULT_CHEST_HEAD_U = np.array([0.0, 0.30, 0.0])

DEFAULT_SPINE_OFFSETS: dict[str, float] = {
    "headShift": 0.14266,
    "neckLength": 0.07949,
    "upperChestLength": 0.19991,
    "chestLength": 0.19991,
    "waistLength": 0.18464,
    "hipLength": 0.041122817,
    "hipsWidth": 0.26,
    "upperLegLength": 0.41781,
    "lowerLegLength": 0.50828,
}


def wrap_rad(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a, dtype=np.float64) + math.pi) % (2.0 * math.pi) - math.pi


def wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def q_to_mat(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions (..., 4) to rotation matrices (..., 3, 3)."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    nrm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(nrm, 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - zw)
    out[..., 0, 2] = 2.0 * (xz + yw)
    out[..., 1, 0] = 2.0 * (xy + zw)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - xw)
    out[..., 2, 0] = 2.0 * (xz - yw)
    out[..., 2, 1] = 2.0 * (yz + xw)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def rot_y_mat(yaw_rad: np.ndarray | float) -> np.ndarray:
    """Right-handed rotation about world +Y axis."""
    c = np.cos(yaw_rad)
    s = np.sin(yaw_rad)
    out = np.zeros(np.shape(c) + (3, 3), dtype=np.float64)
    out[..., 0, 0] = c
    out[..., 0, 2] = s
    out[..., 1, 1] = 1.0
    out[..., 2, 0] = -s
    out[..., 2, 2] = c
    return out


def vertical_yaw_rad(R: np.ndarray) -> np.ndarray | float:
    """Extract vertical Y-yaw of 3x3 rotation matrix R = R_y(yaw) * R_tilt."""
    return np.arctan2(R[..., 0, 2] - R[..., 2, 0], R[..., 0, 0] + R[..., 2, 2])


def geodesic_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray | float:
    """Geodesic angle (deg) between SO(3) matrices Ra and Rb."""
    tr = np.sum(Ra * Rb, axis=(-2, -1))
    return np.degrees(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0)))


def relative_rpy_deg(R_parent: np.ndarray, R_child: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local roll (Z), pitch (X), yaw (Y) of R_rel = R_parent^T @ R_child in degrees."""
    rel = np.einsum("...ji,...jk->...ik", R_parent, R_child)
    roll = np.degrees(np.arctan2(rel[..., 0, 1], rel[..., 1, 1]))
    pitch = np.degrees(np.arctan2(-rel[..., 2, 1], rel[..., 1, 1]))
    yaw = np.degrees(np.arctan2(rel[..., 0, 2] - rel[..., 2, 0], rel[..., 0, 0] + rel[..., 2, 2]))
    return roll, pitch, yaw


def _normalize_vec(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _smoothstep_np(u: np.ndarray) -> np.ndarray:
    c = np.clip(u, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def _vec_from_to_rot(v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    """Shortest-arc SO(3) mapping unit vectors v0 -> v1 (zero twist around v0)."""
    a = _normalize_vec(v0)
    b = _normalize_vec(v1)
    c = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    k = np.cross(a, b)
    n_f = a.shape[0]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (n_f, 3, 3)).copy()
    kx = np.zeros((n_f, 3, 3), dtype=np.float64)
    kx[:, 0, 1] = -k[:, 2]
    kx[:, 0, 2] = k[:, 1]
    kx[:, 1, 0] = k[:, 2]
    kx[:, 1, 2] = -k[:, 0]
    kx[:, 2, 0] = -k[:, 1]
    kx[:, 2, 1] = k[:, 0]
    denom = np.maximum(1.0 + c, 1e-6)
    r_mat = eye + kx + (kx @ kx) / denom[:, None, None]
    anti = c < -0.9999
    if np.any(anti):
        for ii in np.where(anti)[0]:
            ax = np.array([1.0, 0.0, 0.0]) if abs(a[ii, 0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            ortho = _normalize_vec(np.cross(a[ii], ax))
            r_mat[ii] = 2.0 * np.outer(ortho, ortho) - np.eye(3)
    return r_mat


def _apply_target_tangents(R_base: np.ndarray, u_target: np.ndarray) -> np.ndarray:
    return _vec_from_to_rot(R_base[:, :, 1], u_target) @ R_base


def _so3_interp_batch(R0: np.ndarray, R1: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """Exact geodesic SO(3) SLERP between batches R0 and R1 by scalar or (T,) alpha."""
    r_rel = np.einsum("tji,tjk->tik", R0, R1)
    tr = r_rel[:, 0, 0] + r_rel[:, 1, 1] + r_rel[:, 2, 2]
    cos_th = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    th = np.arccos(cos_th)
    wx = r_rel[:, 2, 1] - r_rel[:, 1, 2]
    wy = r_rel[:, 0, 2] - r_rel[:, 2, 0]
    wz = r_rel[:, 1, 0] - r_rel[:, 0, 1]
    w = np.stack([wx, wy, wz], axis=-1)
    sin_th = np.sin(th)
    scale = np.where(th > 1e-4, 1.0 / np.maximum(2.0 * sin_th, 1e-9), 0.5)
    axis = w * scale[:, None]
    a_th = alpha * th
    ax_n = np.linalg.norm(axis, axis=-1, keepdims=True)
    u = np.where(ax_n > 1e-9, axis / np.maximum(ax_n, 1e-12), 0.0)
    k_mat = np.zeros_like(R0)
    k_mat[:, 0, 1] = -u[:, 2]
    k_mat[:, 0, 2] = u[:, 1]
    k_mat[:, 1, 0] = u[:, 2]
    k_mat[:, 1, 2] = -u[:, 0]
    k_mat[:, 2, 0] = -u[:, 1]
    k_mat[:, 2, 1] = u[:, 0]
    eye = np.eye(3, dtype=np.float64)[None, :, :]
    r_delta = eye + np.sin(a_th)[:, None, None] * k_mat + (1.0 - np.cos(a_th))[:, None, None] * (k_mat @ k_mat)
    return R0 @ r_delta


def _rotmat_to_rotvec_deg(R_delta: np.ndarray) -> np.ndarray:
    """Convert batch of (N, 3, 3) relative SO(3) matrices into 3D rotation vectors in degrees."""
    tr = R_delta[:, 0, 0] + R_delta[:, 1, 1] + R_delta[:, 2, 2]
    cos_th = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    th = np.arccos(cos_th)
    wx = R_delta[:, 2, 1] - R_delta[:, 1, 2]
    wy = R_delta[:, 0, 2] - R_delta[:, 2, 0]
    wz = R_delta[:, 1, 0] - R_delta[:, 0, 1]
    w = np.stack([wx, wy, wz], axis=-1)
    w_norm = np.linalg.norm(w, axis=-1, keepdims=True)
    scale = np.where(th[:, None] > 1e-6, (th[:, None] * RAD2DEG) / np.maximum(w_norm, 1e-12), 0.5 * RAD2DEG)
    return w * scale


def _step_floor_damper_seq(
    ph: np.ndarray,
    rh: np.ndarray,
    ra: np.ndarray,
    t_s: np.ndarray,
    fallback_stand_y: float = 0.0,
) -> np.ndarray:
    n_f = len(t_s)
    gains = np.ones(n_f, dtype=np.float64)
    stand_y = 0.0
    stand_n = 0
    gain = 1.0
    has_anchor = False
    anc_p = ph[0].copy()
    anc_r = rh[0].copy()
    anc_t = 0.0
    clk = 0.0
    spd = 0.0
    ang_spd = 0.0
    prev_t: float | None = None

    r_hp_y = ra[:, 0, 1, 1]
    r_ch_y = ra[:, 2, 1, 1]
    r_lt_y = ra[:, 3, 1, 1]
    r_rt_y = ra[:, 4, 1, 1]
    cos_kl = np.sum(ra[:, 3, :, 1] * ra[:, 5, :, 1], axis=-1)
    cos_kr = np.sum(ra[:, 4, :, 1] * ra[:, 6, :, 1], axis=-1)
    mean_ck = 0.5 * (cos_kl + cos_kr)

    for i in range(n_f):
        if prev_t is None:
            dt_i = 0.00625
        else:
            d_i = float(t_s[i] - prev_t)
            dt_i = min(max(d_i, 0.0005), 0.10) if d_i <= 0.25 else 0.005
        prev_t = float(t_s[i])
        clk += dt_i
        if not has_anchor:
            anc_p = ph[i]
            anc_r = rh[i]
            anc_t = clk
            has_anchor = True
        else:
            dta = clk - anc_t
            if dta >= 0.18:
                spd = float(np.linalg.norm(ph[i] - anc_p)) / dta
                tr = float(np.sum(anc_r * rh[i]))
                ang_spd = float(math.acos(min(1.0, max(-1.0, 0.5 * (tr - 1.0))))) / dta
                anc_p = ph[i]
                anc_r = rh[i]
                anc_t = clk

        phy = float(ph[i, 1])
        hmd_mov = (spd > 0.015) or (ang_spd > 0.04)
        if phy > 0.8 and r_ch_y[i] > 0.90 and r_hp_y[i] > 0.90 and r_lt_y[i] > 0.90 and r_rt_y[i] > 0.90 and mean_ck[i] > 0.85:
            if stand_n < 40:
                if stand_n < 5 or (hmd_mov and phy >= 0.88 * stand_y):
                    stand_y = phy if stand_n == 0 else (0.9 * stand_y + 0.1 * phy)
                    stand_n += 1
            elif hmd_mov and phy >= 0.88 * stand_y:
                ya = min(max(1.0 - math.exp(-dt_i / 4.0), 0.0005), 0.02)
                stand_y += ya * (phy - stand_y)

        ref_y = stand_y if stand_n >= 5 else fallback_stand_y
        thresh = min(max(0.33 * ref_y, 0.42), 0.60)
        deep_floor = (ref_y > 0.8) and ((ref_y - phy) > thresh) and (mean_ck[i] < 0.72)
        tgt = 0.25 if deep_floor else 1.0
        tau = 0.15 if tgt < gain else 0.55
        ga = min(max(1.0 - math.exp(-dt_i / tau), 0.005), 1.0)
        gain += ga * (tgt - gain)
        gains[i] = gain
    return gains


def _m2c_hermite_4knot(
    bo: dict[str, float],
    u_hd: np.ndarray,
    u_ch: np.ndarray,
    u_wa: np.ndarray,
    u_hp: np.ndarray,
    comp: tuple[float, float, float, float],
    s_ch_frac: float,
    s_wa_frac: float,
    neck_keep: float,
    chest_keep: float,
    pchip: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    l0 = max(float(bo["neckLength"]), 1e-4)
    l1 = max(float(bo["upperChestLength"]), 1e-4)
    l2 = max(float(bo["chestLength"]), 1e-4)
    l3 = max(float(bo["waistLength"]), 1e-4)
    l4 = max(float(bo["hipLength"]), 1e-4)
    s_br = [0.0, l0, l0 + l1, l0 + l1 + l2, l0 + l1 + l2 + l3, l0 + l1 + l2 + l3 + l4]
    c_seg = [comp[0], comp[1], comp[2], comp[3], comp[3]]
    sig_br = [0.0]
    for k in range(5):
        sig_br.append(sig_br[-1] + c_seg[k] * (s_br[k + 1] - s_br[k]))

    def _s_to_sig(s: float) -> float:
        for k in range(5):
            if s <= s_br[k + 1] or k == 4:
                return sig_br[k] + c_seg[k] * (s - s_br[k])
        return sig_br[-1]

    sig_anc = [
        _s_to_sig(0.0),
        _s_to_sig(l0 + s_ch_frac * l1),
        _s_to_sig(l0 + l1 + l2 + s_wa_frac * l3),
        _s_to_sig(l0 + l1 + l2 + l3 + 0.5 * l4),
    ]
    u_anc = [u_hd, u_ch, u_wa, u_hp]
    h_arr = [max(sig_anc[k + 1] - sig_anc[k], 1e-6) for k in range(3)]
    slopes = [(u_anc[k + 1] - u_anc[k]) / h_arr[k] for k in range(3)]
    m_tan: list[np.ndarray] = [slopes[0], slopes[0], slopes[0], slopes[-1]]
    for k in (1, 2):
        h0, h1 = h_arr[k - 1], h_arr[k]
        s0, s1 = slopes[k - 1], slopes[k]
        if pchip:
            w1 = 2.0 * h1 + h0
            w2 = h1 + 2.0 * h0
            same = (s0 * s1) > 0.0
            den = w1 * np.where(np.abs(s1) > 1e-12, s1, 1e-12) + w2 * np.where(np.abs(s0) > 1e-12, s0, 1e-12)
            harm = (w1 + w2) * s0 * s1 / np.where(np.abs(den) > 1e-12, den, 1e-12)
            m_tan[k] = np.where(same, harm, 0.0)
        else:
            m_tan[k] = (h1 * s0 + h0 * s1) / (h0 + h1)

    def _eval_u(s_val: float) -> np.ndarray:
        sg = _s_to_sig(s_val)
        idx = 0
        for k in range(3):
            if sg >= sig_anc[k]:
                idx = k
        idx = min(idx, 2)
        h = h_arr[idx]
        tau = (sg - sig_anc[idx]) / h
        t2 = tau * tau
        t3 = t2 * tau
        u = (
            (2.0 * t3 - 3.0 * t2 + 1.0) * u_anc[idx]
            + (t3 - 2.0 * t2 + tau) * h * m_tan[idx]
            + (-2.0 * t3 + 3.0 * t2) * u_anc[idx + 1]
            + (t3 - t2) * h * m_tan[idx + 1]
        )
        return _normalize_vec(u)

    def _int_bone(a: float, b: float) -> np.ndarray:
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a) / math.sqrt(3.0)
        return _normalize_vec(_eval_u(mid - half) + _eval_u(mid + half))

    u_nk = _int_bone(0.0, l0)
    u_uc = _int_bone(l0, l0 + l1)
    u_ch_b = _int_bone(l0 + l1, l0 + l1 + l2)
    u_wa_b = _int_bone(l0 + l1 + l2, l0 + l1 + l2 + l3)

    if neck_keep > 0.0:
        u_nk = _normalize_vec((1.0 - neck_keep) * u_nk + neck_keep * u_hd)
    if chest_keep > 0.0:
        u_ch_b = _normalize_vec((1.0 - chest_keep) * u_ch_b + chest_keep * u_ch)
    return u_nk, u_uc, u_ch_b, u_wa_b


def _anat_limit_excess(
    u_child: np.ndarray,
    u_ref: np.ndarray,
    th_soft_deg: float,
    th_span_deg: float,
) -> np.ndarray:
    dot = np.clip(np.sum(u_child * u_ref, axis=-1), -1.0, 1.0)
    th = np.degrees(np.arccos(dot))
    over = th > th_soft_deg
    if not np.any(over):
        return u_child
    lim = np.where(over, th_soft_deg + th_span_deg * np.tanh((th - th_soft_deg) / th_span_deg), th)
    k_perp = u_child - dot[:, None] * u_ref
    kn = np.linalg.norm(k_perp, axis=-1, keepdims=True)
    dir_p = np.where(kn > 1e-9, k_perp / np.maximum(kn, 1e-12), 0.0)
    rad = np.radians(lim)[:, None]
    out = np.cos(rad) * u_ref + np.sin(rad) * dir_p
    return np.where(over[:, None], _normalize_vec(out), u_child)


def _m2c_wc_indicator(u_hd: np.ndarray, u_ch: np.ndarray) -> np.ndarray:
    n_f = len(u_hd)
    v_hd_h = _normalize_vec(np.stack([u_hd[:, 0], np.zeros(n_f), u_hd[:, 2]], axis=-1))
    v_ch_h = _normalize_vec(np.stack([u_ch[:, 0], np.zeros(n_f), u_ch[:, 2]], axis=-1))
    same_dir = np.sum(v_hd_h * v_ch_h, axis=-1)
    c_ind = (u_ch[:, 1] - u_hd[:, 1]) * _smoothstep_np((same_dir + 0.1) / 0.5)
    return _smoothstep_np((c_ind - 0.03) / 0.12)


def compute_smooth_spine_metrics(
    R_hmd: np.ndarray,
    R_sl: np.ndarray,
    ph: np.ndarray | None = None,
    t_s: np.ndarray | None = None,
    bo: dict[str, float] | None = None,
    mode_6t: bool = False,
) -> dict[str, Any]:
    """Exact 3D M2c constant-arc-length Cosserat spine curve & curvature diagnostics."""
    n_f = len(R_hmd)
    bo_use = dict(DEFAULT_SPINE_OFFSETS)
    if bo is not None:
        for k, v in bo.items():
            bo_use[k] = float(v)
    if t_s is None:
        t_use = np.arange(n_f, dtype=np.float64) * 0.00625
    else:
        t_use = np.asarray(t_s, dtype=np.float64)

    hp, wa, ch = R_sl[:, 0], R_sl[:, 1], R_sl[:, 2]
    u_hd = R_hmd[:, :, 1]
    u_ch = ch[:, :, 1]
    u_hp = hp[:, :, 1]

    # Legacy sagittal flexion/extension diagnostics retained for compatibility
    wa_ch11 = wa[:, 1, 1] * ch[:, 1, 1] + wa[:, 2, 1] * ch[:, 2, 1] + wa[:, 0, 1] * ch[:, 0, 1]
    wa_ch21 = wa[:, 0, 2] * ch[:, 0, 1] + wa[:, 1, 2] * ch[:, 1, 1] + wa[:, 2, 2] * ch[:, 2, 1]
    flex_thor = np.degrees(np.arctan2(-wa_ch21, wa_ch11))
    hp_wa11 = hp[:, 0, 1] * wa[:, 0, 1] + hp[:, 1, 1] * wa[:, 1, 1] + hp[:, 2, 1] * wa[:, 2, 1]
    hp_wa21 = hp[:, 0, 2] * wa[:, 0, 1] + hp[:, 1, 2] * wa[:, 1, 1] + hp[:, 2, 2] * wa[:, 2, 1]
    flex_lumb = np.degrees(np.arctan2(-hp_wa21, hp_wa11))
    ch_hmd11 = ch[:, 0, 1] * R_hmd[:, 0, 1] + ch[:, 1, 1] * R_hmd[:, 1, 1] + ch[:, 2, 1] * R_hmd[:, 2, 1]
    ch_hmd21 = ch[:, 0, 2] * R_hmd[:, 0, 1] + ch[:, 1, 2] * R_hmd[:, 1, 1] + ch[:, 2, 2] * R_hmd[:, 2, 1]
    ext_cerv = np.degrees(np.arctan2(ch_hmd21, ch_hmd11))
    tot_spine = flex_thor + flex_lumb

    # M2c 3D constant-arc-length Cosserat spline
    R_nk_0 = R_hmd
    R_uc_0 = ch
    R_ch_0 = ch
    R_wa_0 = _so3_interp_batch(ch, hp, 0.30) if mode_6t else wa

    w_c = _m2c_wc_indicator(u_hd, u_ch)
    R_wa_knot = _so3_interp_batch(ch, hp, 0.06 + 0.35 * w_c) if mode_6t else wa
    u_wa = R_wa_knot[:, :, 1]

    u_nk_s, u_uc_s, u_ch_s, u_wa_s = _m2c_hermite_4knot(
        bo_use, u_hd, u_ch, u_wa, u_hp,
        comp=(1.0, 1.0, 1.3, 1.2),
        s_ch_frac=0.80,
        s_wa_frac=0.25,
        neck_keep=0.85,
        chest_keep=0.0,
        pchip=True,
    )
    u_nk_c, u_uc_c, u_ch_c, u_wa_c = _m2c_hermite_4knot(
        bo_use, u_hd, u_ch, u_wa, u_hp,
        comp=(1.0, 1.5, 0.35, 1.5),
        s_ch_frac=1.15,
        s_wa_frac=0.50,
        neck_keep=0.90,
        chest_keep=0.65,
        pchip=False,
    )

    wc3 = w_c[:, None]
    u_nk_b = _normalize_vec((1.0 - wc3) * u_nk_s + wc3 * u_nk_c)
    u_uc_b = _normalize_vec((1.0 - wc3) * u_uc_s + wc3 * u_uc_c)
    u_ch_b = _normalize_vec((1.0 - wc3) * u_ch_s + wc3 * u_ch_c)
    u_wa_b = _normalize_vec((1.0 - wc3) * u_wa_s + wc3 * u_wa_c)

    u_wa_l = _anat_limit_excess(u_wa_b, u_hp, 42.0, 16.0)
    u_ch_l = _anat_limit_excess(u_ch_b, u_wa_l, 28.0, 14.0)
    u_uc_l = _anat_limit_excess(u_uc_b, u_ch_l, 26.0, 14.0)
    u_nk_l = _anat_limit_excess(u_nk_b, u_uc_l, 52.0, 20.0)

    R_nk_c = _apply_target_tangents(R_nk_0, u_nk_l)
    R_uc_c = _apply_target_tangents(R_uc_0, u_uc_l)
    R_ch_c = _apply_target_tangents(R_ch_0, u_ch_l)
    R_wa_c = _apply_target_tangents(R_wa_knot, u_wa_l)

    tilt_ch = np.degrees(np.arccos(np.clip(u_ch[:, 1], -1.0, 1.0)))
    tilt_hd = np.degrees(np.arccos(np.clip(u_hd[:, 1], -1.0, 1.0)))
    tilt_hp = np.degrees(np.arccos(np.clip(u_hp[:, 1], -1.0, 1.0)))
    ang_ch_hp = np.degrees(np.arccos(np.clip(np.sum(u_ch * u_hp, axis=-1), -1.0, 1.0)))
    ang_hd_ch = np.degrees(np.arccos(np.clip(np.sum(u_hd * u_ch, axis=-1), -1.0, 1.0)))
    th_up = 0.5 * (R_sl[:, 3, 1, 1] + R_sl[:, 4, 1, 1])
    sh_up = 0.5 * (R_sl[:, 5, 1, 1] + R_sl[:, 6, 1, 1])

    stand_leg = _smoothstep_np((th_up - 0.65) / 0.20)
    g_not_lying = _smoothstep_np((u_hp[:, 1] - 0.35) / 0.22) * _smoothstep_np((sh_up - 0.30) / 0.35)
    chair_suppress = 1.0 - (1.0 - stand_leg) * (1.0 - _smoothstep_np((tilt_ch - 45.0) / 18.0))

    eff_tilt = tilt_ch + 0.35 * w_c * np.maximum(tilt_hd - tilt_ch, 0.0)
    g_tilt = _smoothstep_np((eff_tilt - 20.0) / 14.0)
    g_bend = _smoothstep_np(((ang_ch_hp + 0.45 * ang_hd_ch) - 18.0) / 22.0)
    g_hiprot = stand_leg * _smoothstep_np((tilt_hp - 12.0) / 16.0) * _smoothstep_np((ang_ch_hp - 12.0) / 14.0)
    g_act = g_not_lying * chair_suppress * np.maximum(g_tilt * g_bend, g_hiprot)

    if ph is not None:
        raw_d = _step_floor_damper_seq(np.asarray(ph, dtype=np.float64), R_hmd, R_sl, t_use)
    else:
        raw_d = np.ones(n_f, dtype=np.float64)

    ck = 0.5 * (
        np.sum(R_sl[:, 3, :, 1] * R_sl[:, 5, :, 1], axis=-1)
        + np.sum(R_sl[:, 4, :, 1] * R_sl[:, 6, :, 1], axis=-1)
    )
    deep_fold = _smoothstep_np((tilt_ch - 76.0) / 16.0)
    crouch_damp = 1.0 - 0.75 * _smoothstep_np((0.68 - ck) / 0.30) * (1.0 - deep_fold)
    gains = np.minimum(raw_d + (1.0 - raw_d) * deep_fold, crouch_damp)

    w_eff = g_act * gains
    w_sm = np.zeros(n_f, dtype=np.float64)
    cur = 0.0
    prev_t: float | None = None
    for i in range(n_f):
        dt_i = 0.00625 if prev_t is None else min(max(float(t_use[i] - prev_t), 0.0005), 0.1)
        prev_t = float(t_use[i])
        alpha = min(max(1.0 - math.exp(-dt_i / 0.020), 0.01), 1.0)
        cur += alpha * (w_eff[i] - cur)
        w_sm[i] = cur

    R_nk = _so3_interp_batch(R_nk_0, R_nk_c, w_sm)
    R_uc = _so3_interp_batch(R_uc_0, R_uc_c, w_sm)
    R_ch = _so3_interp_batch(R_ch_0, R_ch_c, w_sm)
    R_wa = _so3_interp_batch(R_wa_0, R_wa_c, w_sm)

    d_nk_rotvec = _rotmat_to_rotvec_deg(np.einsum("tji,tjk->tik", R_nk_0, R_nk))
    d_uc_rotvec = _rotmat_to_rotvec_deg(np.einsum("tji,tjk->tik", R_uc_0, R_uc))
    d_ch_rotvec = _rotmat_to_rotvec_deg(np.einsum("tji,tjk->tik", R_ch_0, R_ch))
    d_wa_rotvec = _rotmat_to_rotvec_deg(np.einsum("tji,tjk->tik", R_wa_0, R_wa))

    d_nk_deg = np.linalg.norm(d_nk_rotvec, axis=-1)
    d_uc_deg = np.linalg.norm(d_uc_rotvec, axis=-1)
    d_ch_deg = np.linalg.norm(d_ch_rotvec, axis=-1)
    d_wa_deg = np.linalg.norm(d_wa_rotvec, axis=-1)

    # Exact rigid FK bone-stretch audit (0.000000 mm invariant)
    max_bone_err_mm = 0.0
    if ph is not None:
        ph64 = np.asarray(ph, dtype=np.float64)
        p_nt = ph64 + bo_use["headShift"] * R_hmd[:, :, 2]
        p_c7 = p_nt - bo_use["neckLength"] * R_nk[:, :, 1]
        p_uc = p_c7 - bo_use["upperChestLength"] * R_uc[:, :, 1]
        p_t12 = p_uc - bo_use["chestLength"] * R_ch[:, :, 1]
        p_l5 = p_t12 - bo_use["waistLength"] * R_wa[:, :, 1]
        p_hp = p_l5 - bo_use["hipLength"] * hp[:, :, 1]
        max_bone_err_mm = float(
            max(
                np.max(np.abs(np.linalg.norm(p_nt - p_c7, axis=-1) - bo_use["neckLength"])),
                np.max(np.abs(np.linalg.norm(p_c7 - p_uc, axis=-1) - bo_use["upperChestLength"])),
                np.max(np.abs(np.linalg.norm(p_uc - p_t12, axis=-1) - bo_use["chestLength"])),
                np.max(np.abs(np.linalg.norm(p_t12 - p_l5, axis=-1) - bo_use["waistLength"])),
                np.max(np.abs(np.linalg.norm(p_l5 - p_hp, axis=-1) - bo_use["hipLength"])),
            )
            * 1000.0
        )

    # Discrete Cosserat bending energy & inter-tracker disagreement diagnostics
    def _ang_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))

    l0, l1, l2, l3, l4 = (
        bo_use["neckLength"],
        bo_use["upperChestLength"],
        bo_use["chestLength"],
        bo_use["waistLength"],
        bo_use["hipLength"],
    )
    u_wa_raw = wa[:, :, 1]
    th_cerv = _ang_deg(u_hd, u_ch)
    th_thor = _ang_deg(u_ch, u_wa_raw)
    th_lumb = _ang_deg(u_wa_raw, u_hp)
    e_bend = (
        np.radians(th_cerv) ** 2 / max(l0 + l1, 1e-4)
        + np.radians(th_thor) ** 2 / max(l2 + 0.5 * l3, 1e-4)
        + np.radians(th_lumb) ** 2 / max(0.5 * l3 + 0.5 * l4, 1e-4)
    )
    a_ch = (l0 + l1) / max(l0 + l1 + l2 + 0.5 * l3, 1e-4)
    res_ch = _ang_deg(u_ch, _normalize_vec((1.0 - a_ch) * u_hd + a_ch * u_wa_raw))
    a_wa = (l2 + 0.5 * l3) / max(l2 + l3 + 0.5 * l4, 1e-4)
    res_wa = _ang_deg(u_wa_raw, _normalize_vec((1.0 - a_wa) * u_ch + a_wa * u_hp))

    return {
        "flex_thor_deg": flex_thor,
        "flex_lumb_deg": flex_lumb,
        "tot_spine_deg": tot_spine,
        "ext_cerv_deg": ext_cerv,
        "d_nk_deg": d_nk_deg,
        "d_uc_deg": d_uc_deg,
        "d_ch_deg": d_ch_deg,
        "d_wa_deg": d_wa_deg,
        "d_nk_rotvec_deg": d_nk_rotvec,
        "d_uc_rotvec_deg": d_uc_rotvec,
        "d_ch_rotvec_deg": d_ch_rotvec,
        "d_wa_rotvec_deg": d_wa_rotvec,
        "w_c": w_c,
        "g_act": g_act,
        "floor_gain": gains,
        "w_sm": w_sm,
        "R_nk": R_nk,
        "R_uc": R_uc,
        "R_ch": R_ch,
        "R_wa": R_wa,
        "E_bend": e_bend,
        "th_cerv_deg": th_cerv,
        "th_thor_deg": th_thor,
        "th_lumb_deg": th_lumb,
        "res_CH_deg": res_ch,
        "res_WA_deg": res_wa,
        "max_bone_err_mm": max_bone_err_mm,
        "mode_6t": mode_6t,
    }


def _damp2_exact_forward(
    x: np.ndarray,
    t: np.ndarray,
    tau_s: float,
    zeta: float = 1.0,
    gap_reset_s: float = 0.15,
) -> np.ndarray:
    """Exact continuous-time trapezoidal ZOH state transition on variable dt."""
    n = len(t)
    x64 = np.asarray(x, dtype=np.float64)
    y_out = np.empty_like(x64)
    if n == 0:
        return y_out
    y_out[0] = x64[0]
    if tau_s <= 1e-6 or n == 1:
        y_out[:] = x64
        return y_out
    dt = np.diff(t)
    reset_mask = (dt > gap_reset_s) | (dt <= 0.0)
    dt_c = np.clip(dt, 1e-6, gap_reset_s)
    wn = 1.0 / tau_s
    wn2 = wn * wn
    sig = zeta * wn
    u_all = 0.5 * (x64[:-1] + x64[1:])
    if zeta < 0.999:
        wd = wn * np.sqrt(max(1e-8, 1.0 - zeta * zeta))
        ex = np.exp(-sig * dt_c)
        cd = np.cos(wd * dt_c)
        sd = np.sin(wd * dt_c)
        c_ee = ex * (cd + (sig / wd) * sd)
        c_ev = ex * (sd / wd)
        c_ve = ex * ((-sig * sig / wd - wd) * sd)
        c_vv = ex * (cd - (sig / wd) * sd)
    else:
        ex = np.exp(-wn * dt_c)
        c_ee = ex * (1.0 + wn * dt_c)
        c_ev = ex * dt_c
        c_ve = ex * (-wn2 * dt_c)
        c_vv = ex * (1.0 - wn * dt_c)
    c_ee_l = c_ee.tolist()
    c_ev_l = c_ev.tolist()
    c_ve_l = c_ve.tolist()
    c_vv_l = c_vv.tolist()
    rst_l = reset_mask.tolist()
    y = x64[0].copy()
    v = np.zeros_like(y)
    for k in range(n - 1):
        if rst_l[k]:
            y = x64[k + 1].copy()
            v.fill(0.0)
            y_out[k + 1] = y
            continue
        uk = u_all[k]
        e0 = y - uk
        en = c_ee_l[k] * e0 + c_ev_l[k] * v
        v = c_ve_l[k] * e0 + c_vv_l[k] * v
        y = uk + en
        y_out[k + 1] = y
    return y_out


def zp_filtfilt_exact(
    x: np.ndarray,
    t: np.ndarray,
    tau_s: float,
    zeta: float = 1.0,
    gap_reset_s: float = 0.15,
) -> np.ndarray:
    """Zero-phase forward-backward continuous filter with reflected padding per contiguous segment."""
    n = len(t)
    x64 = np.asarray(x, dtype=np.float64)
    if n < 8 or tau_s <= 1e-6:
        return x64.copy()
    shape_orig = x64.shape
    flat = x64.reshape(n, -1)
    out = np.empty_like(flat)

    dt = np.diff(t)
    breaks = np.where((dt > gap_reset_s) | (dt <= 0.0))[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))

    for s, e in zip(starts, ends):
        m = e - s
        if m < 8:
            out[s:e] = flat[s:e]
            continue
        ts = t[s:e]
        xs = flat[s:e]
        dt_med = float(np.median(np.maximum(1e-4, np.diff(ts))))
        pad = min(m - 1, max(4, int(round(3.0 * tau_s / dt_med))))
        t_pad_l = ts[0] - (ts[1:pad + 1][::-1] - ts[0])
        t_pad_r = ts[-1] + (ts[-1] - ts[-pad - 1:-1][::-1])
        x_pad_l = 2.0 * xs[0:1] - xs[1:pad + 1][::-1]
        x_pad_r = 2.0 * xs[-1:] - xs[-pad - 1:-1][::-1]
        t_ext = np.concatenate([t_pad_l, ts, t_pad_r])
        x_ext = np.concatenate([x_pad_l, xs, x_pad_r], axis=0)
        fwd = _damp2_exact_forward(x_ext, t_ext, tau_s, zeta=zeta, gap_reset_s=gap_reset_s)
        bwd = _damp2_exact_forward(fwd[::-1], -t_ext[::-1], tau_s, zeta=zeta, gap_reset_s=gap_reset_s)
        out[s:e] = bwd[::-1][pad:pad + m]

    return out.reshape(shape_orig)


def zp_svf4(x: np.ndarray, t: np.ndarray, fc_hz: float = 4.2, gap_reset_s: float = 0.15) -> np.ndarray:
    """Zero-phase 4th-order critical-damped State Variable Filter (2x Crit2 fwd-bwd)."""
    tau = 1.0 / (2.0 * math.pi * fc_hz)
    y = zp_filtfilt_exact(x, t, tau, zeta=1.0, gap_reset_s=gap_reset_s)
    return zp_filtfilt_exact(y, t, tau, zeta=1.0, gap_reset_s=gap_reset_s)


def central_d2_nonuniform(y: np.ndarray, t: np.ndarray, gap_reset_s: float = 0.15) -> np.ndarray:
    """Non-uniform 3-point central 2nd derivative respecting gap boundaries."""
    n = len(t)
    out = np.zeros_like(y, dtype=np.float64)
    if n < 3:
        return out
    dt = np.diff(t)
    breaks = np.where((dt > gap_reset_s) | (dt <= 0.0))[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))
    for st, en in zip(starts, ends):
        m = en - st
        if m < 3:
            continue
        ts = t[st:en]
        ys = y[st:en]
        s = (slice(None),) + (None,) * (ys.ndim - 1)
        h1 = np.maximum(ts[1:-1] - ts[:-2], 1e-4)[s]
        h2 = np.maximum(ts[2:] - ts[1:-1], 1e-4)[s]
        out[st + 1:en - 1] = 2.0 * ((ys[2:] - ys[1:-1]) / h2 - (ys[1:-1] - ys[:-2]) / h1) / (h1 + h2)
        out[st] = out[st + 1]
        out[en - 1] = out[en - 2]
    return out


def project_so3(M: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(M)
    R = u @ vt
    det = np.linalg.det(R)
    neg = det < 0
    if np.any(neg):
        u_fix = u.copy()
        u_fix[neg, :, -1] *= -1.0
        R = u_fix @ vt
    return R


def compute_seg_psi(r_raw: np.ndarray, r_adj: np.ndarray, t: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Recover constant yaw psi[k] mapping imu_lin_acc (world pitch/roll aligned) -> r_adj world frame."""
    idx = np.where(valid_mask)[0]
    if len(idx) < 20:
        return np.zeros(9, dtype=np.float64)
    dt_med = float(np.median(np.maximum(1e-4, np.diff(t[idx]))))
    lag = max(1, int(round(0.05 / max(dt_med, 1e-3))))
    if len(idx) <= lag + 2:
        return np.zeros(9, dtype=np.float64)
    i0 = idx[:-lag]
    i1 = idx[lag:]
    keep = (t[i1] - t[i0]) < 0.25
    i0, i1 = i0[keep], i1[keep]
    if len(i0) < 10:
        return np.zeros(9, dtype=np.float64)
    rr0, rr1 = r_raw[i0], r_raw[i1]
    ra0, ra1 = r_adj[i0], r_adj[i1]
    psi = np.zeros(9, dtype=np.float64)
    for k in range(9):
        wrx = 0.5 * (np.sum(rr1[:, k, 2] * rr0[:, k, 1], axis=-1) - np.sum(rr1[:, k, 1] * rr0[:, k, 2], axis=-1))
        wrz = 0.5 * (np.sum(rr1[:, k, 1] * rr0[:, k, 0], axis=-1) - np.sum(rr1[:, k, 0] * rr0[:, k, 1], axis=-1))
        wax = 0.5 * (np.sum(ra1[:, k, 2] * ra0[:, k, 1], axis=-1) - np.sum(ra1[:, k, 1] * ra0[:, k, 2], axis=-1))
        waz = 0.5 * (np.sum(ra1[:, k, 1] * ra0[:, k, 0], axis=-1) - np.sum(ra1[:, k, 0] * ra0[:, k, 1], axis=-1))
        cn = float(np.sum(wrx * wax + wrz * waz))
        sn = float(np.sum(wrz * wax - wrx * waz))
        if abs(cn) + abs(sn) > 1e-8:
            psi[k] = float(np.arctan2(sn, cn))
    return psi


def huber_2d_yaw_align(
    ap_x: np.ndarray,
    ap_z: np.ndarray,
    ac_x: np.ndarray,
    ac_z: np.ndarray,
    delta: float = 0.5,
    n_iter: int = 6,
    mag_thresh: float = 0.25,
    fs_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Rate-invariant Huber-IRLS 2D yaw alignment: solves R_y(th) * ac ~= ap.

    Returns (theta_rad, info_25hz_equiv, r_2d_pearson).
    """
    m2 = ap_x * ap_x + ap_z * ap_z + ac_x * ac_x + ac_z * ac_z
    act = m2 > (mag_thresh * mag_thresh)
    if int(act.sum()) < 8:
        return 0.0, 0.0, 0.0
    tx, tz = ap_x[act], ap_z[act]
    sx, sz = ac_x[act], ac_z[act]
    w = np.ones(len(tx), dtype=np.float64)
    th = 0.0
    for _ in range(n_iter):
        dot = float(np.sum(w * (tx * sx + tz * sz)))
        crs = float(np.sum(w * (sz * tx - sx * tz)))
        th = float(np.arctan2(crs, dot))
        c, s = math.cos(th), math.sin(th)
        rx = (c * sx + s * sz) - tx
        rz = (-s * sx + c * sz) - tz
        w = 1.0 / np.maximum(delta, np.hypot(rx, rz))
    c, s = math.cos(th), math.sin(th)
    rx = c * sx + s * sz
    rz = -s * sx + c * sz
    info = float(np.sum(w * (tx * rx + tz * rz))) / max(fs_scale, 1e-6)
    num = float(np.sum(tx * rx + tz * rz))
    den = math.sqrt(float(np.sum(tx * tx + tz * tz)) * float(np.sum(rx * rx + rz * rz))) + 1e-12
    return float(wrap_rad(th)), max(0.0, info), num / den


def solve_strap_u(
    a_f: np.ndarray,
    k_f: np.ndarray,
    ah_f: np.ndarray,
    dt: np.ndarray,
    mask: np.ndarray,
    th_align_rad: np.ndarray | None = None,
    lam: float = 20.0,
    n_irls: int = 4,
) -> tuple[dict[int, np.ndarray], np.ndarray, dict[int, float]]:
    """Solve 6-DOF edge strap lever arms u_hat[e] and 3-DOF u_ch using Cauchy-4 IRLS.

    If `th_align_rad` (N, 9) is provided, rotate (a_f, k_f) into aligned world coordinates
    first so large IMU heading drift (e.g. 48 deg) cannot bias lever-arm estimation.
    """
    u_out: dict[int, np.ndarray] = {}
    min_eigs: dict[int, float] = {}
    idx = np.where(mask)[0]
    if len(idx) < 25:
        for e, _, _, _ in EDGES:
            up0, uc0 = NOMINAL_EDGE_U[e]
            u_out[e] = np.concatenate([up0, uc0]).copy()
            min_eigs[e] = 0.0
        return u_out, DEFAULT_CHEST_HEAD_U.copy(), min_eigs

    if th_align_rad is not None:
        R_al = rot_y_mat(th_align_rad[idx])  # (M, 9, 3, 3)
        a_use = np.einsum("nkij,nkj->nki", R_al, a_f[idx])
        k_use = np.einsum("nkij,nkjl->nkil", R_al, k_f[idx])
    else:
        a_use = a_f[idx]
        k_use = k_f[idx]

    w_base = np.repeat(dt[idx], 3)
    for e, p, c, _ in EDGES:
        up0, uc0 = NOMINAL_EDGE_U[e]
        u_pr = np.concatenate([up0, uc0])
        A = np.concatenate([k_use[:, p], -k_use[:, c]], axis=-1)
        y = a_use[:, c] - a_use[:, p]
        Af = A.reshape(-1, 6)
        yf = y.reshape(-1)
        u = u_pr.copy()
        G = lam * np.eye(6)
        for _ in range(n_irls):
            res = y - np.einsum("mij,j->mi", A, u)
            r_sq = np.sum(res * res, axis=-1)
            d_sc = 0.25 + 0.25 * np.sqrt(np.sum(y * y, axis=-1))
            cw = 1.0 / (1.0 + (r_sq / (d_sc * d_sc)) ** 2)
            wt = w_base * np.repeat(cw, 3)
            G_data = Af.T @ (wt[:, None] * Af)
            G = G_data + lam * np.eye(6)
            rhs = Af.T @ (wt * yf) + lam * u_pr
            u = np.linalg.solve(G, rhs)
        up_norm = float(np.linalg.norm(u[:3]))
        if up_norm > 0.35:
            u[:3] *= 0.35 / up_norm
        uc_norm = float(np.linalg.norm(u[3:]))
        if uc_norm > 0.45:
            u[3:] *= 0.45 / uc_norm
        u_out[e] = u
        eigs = np.linalg.eigvalsh(G - lam * np.eye(6))
        min_eigs[e] = float(max(0.0, eigs[0]))

    u_ch_pr = DEFAULT_CHEST_HEAD_U.copy()
    lam_ch = max(lam, 120.0)
    A3 = k_use[:, 2]
    y3 = ah_f[idx] - a_use[:, 2]
    Af3 = A3.reshape(-1, 3)
    yf3 = y3.reshape(-1)
    u_ch = u_ch_pr.copy()
    for _ in range(n_irls):
        res3 = y3 - np.einsum("mij,j->mi", A3, u_ch)
        r_sq = np.sum(res3 * res3, axis=-1)
        d_sc = 0.25 + 0.25 * np.sqrt(np.sum(y3 * y3, axis=-1))
        cw = 1.0 / (1.0 + (r_sq / (d_sc * d_sc)) ** 2)
        wt3 = w_base * np.repeat(cw, 3)
        G3 = Af3.T @ (wt3[:, None] * Af3) + lam_ch * np.eye(3)
        rhs3 = Af3.T @ (wt3 * yf3) + lam_ch * u_ch_pr
        u_ch = np.linalg.solve(G3, rhs3)
    nc = float(np.linalg.norm(u_ch))
    if nc > 0.45:
        u_ch *= 0.45 / nc
    return u_out, u_ch, min_eigs


def solve_sparse_node_faults(r_edge10: np.ndarray, lam_l1: float = 0.08) -> np.ndarray:
    """Decompose 10 edge residuals (E0..E8 + CH->HMD) into non-negative 9-node fault amplitudes."""
    B = np.zeros((10, 9), dtype=np.float64)
    for e, p, c, _ in EDGES:
        B[e, p] = 1.0
        B[e, c] = 1.0
    B[9, 2] = 1.0

    BtB = B.T @ B
    max_eig = float(np.linalg.eigvalsh(BtB)[-1])
    step = 0.9 / max_eig
    lam_vec = lam_l1 * (0.6 + 0.4 * B.sum(axis=0))
    rB = r_edge10 @ B
    s = np.zeros((len(r_edge10), 9), dtype=np.float64)
    for _ in range(35):
        grad = s @ BtB - rB + lam_vec[None, :]
        s = np.maximum(0.0, s - step * grad)
    return s


def _build_o24_group() -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
    """Generate all 24 proper octahedral rotation matrices (det = +1) with canonical names."""
    mats: list[np.ndarray] = []
    names: list[str] = []
    ax_lbl = "xyz"
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            for row in range(3):
                M[row, perm[row]] = signs[row]
            if float(np.linalg.det(M)) > 0.5:
                mats.append(M)
                if np.allclose(M, np.eye(3)):
                    nm = "I"
                elif np.allclose(M, np.diag([-1.0, -1.0, 1.0])):
                    nm = "Rz180"
                elif np.allclose(M, np.diag([1.0, -1.0, -1.0])):
                    nm = "Rx180"
                elif np.allclose(M, np.diag([-1.0, 1.0, -1.0])):
                    nm = "Ry180"
                else:
                    parts = [
                        ("+" if signs[row] > 0.0 else "-") + ax_lbl[perm[row]]
                        for row in range(3)
                    ]
                    nm = "O(" + ",".join(parts) + ")"
                names.append(nm)
    i_idx = names.index("I")
    if i_idx != 0:
        mats[0], mats[i_idx] = mats[i_idx], mats[0]
        names[0], names[i_idx] = names[i_idx], names[0]
    arr = np.asarray(mats, dtype=np.float64)
    by_name = {nm: arr[idx] for idx, nm in enumerate(names)}
    return arr, names, by_name


O24_MATS, O24_NAMES, O24_MAT_BY_NAME = _build_o24_group()
_O24_RZ180_IDX = O24_NAMES.index("Rz180")


def _fit_o24_pair_windows(
    a_r_w: list[np.ndarray],
    k_r_w: list[np.ndarray | None],
    a_k_cand_w: list[np.ndarray],
    k_k_w: list[np.ndarray],
    is_hmd: bool,
    dt_w: list[np.ndarray],
) -> tuple[int, float, float, float]:
    """Fit top O_24 candidates across windows with independent per-window psi_w and 6-DoF lever arms."""
    n_win = len(a_r_w)
    e0_tot = np.zeros(24, dtype=np.float64)
    psi0_init = np.zeros((24, n_win), dtype=np.float64)
    var_tot = 0.0

    for w in range(n_win):
        ar = a_r_w[w]       # (Tw, 3)
        ak = a_k_cand_w[w]  # (24, Tw, 3)
        wt = dt_w[w]        # (Tw,)
        ar_sq = float(np.sum(wt[:, None] * (ar * ar)))
        var_tot += ar_sq
        ak_sq = np.sum(wt[None, :, None] * (ak * ak), axis=(1, 2))
        yy = np.sum(wt[None, :] * (ar[None, :, 1] * ak[:, :, 1]), axis=1)
        C = np.sum(wt[None, :] * (ar[None, :, 0] * ak[:, :, 0] + ar[None, :, 2] * ak[:, :, 2]), axis=1)
        S = np.sum(wt[None, :] * (ar[None, :, 0] * ak[:, :, 2] - ar[None, :, 2] * ak[:, :, 0]), axis=1)
        psi0_init[:, w] = np.arctan2(S, C)
        e0_tot += np.maximum(0.0, ar_sq + ak_sq - 2.0 * yy - 2.0 * np.hypot(C, S))

    if var_tot < 1e-6:
        return 0, 1.0, 0.0, 0.0

    top = [int(x) for x in np.argsort(e0_tot)[:8]]
    for must in (0, _O24_RZ180_IDX):
        if must not in top:
            top.append(must)

    mse_o = np.full(24, np.inf, dtype=np.float64)
    lam = 15.0
    I3 = lam * np.eye(3, dtype=np.float64)
    I6 = lam * np.eye(6, dtype=np.float64)

    for oi in top:
        tot_err = 0.0
        for w in range(n_win):
            ar = a_r_w[w]
            ak = a_k_cand_w[w][oi]
            kk = k_k_w[w]
            wt = dt_w[w]
            wt3 = np.repeat(wt, 3)
            psi = float(psi0_init[oi, w])
            if is_hmd:
                u_k = np.zeros(3, dtype=np.float64)
                for _ in range(3):
                    Ry = rot_y_mat(psi)
                    A = np.einsum("ij,tjl->til", Ry, kk)
                    y = ar - (ak @ Ry.T)
                    Af = A.reshape(-1, 3)
                    yf = y.reshape(-1)
                    G = Af.T @ (wt3[:, None] * Af) + I3
                    rhs = Af.T @ (wt3 * yf)
                    u_k = np.linalg.solve(G, rhs)
                    un = float(np.linalg.norm(u_k))
                    if un > 0.45:
                        u_k *= 0.45 / un
                    pk = ak + np.einsum("tij,j->ti", kk, u_k)
                    C = float(np.sum(wt * (ar[:, 0] * pk[:, 0] + ar[:, 2] * pk[:, 2])))
                    S = float(np.sum(wt * (ar[:, 0] * pk[:, 2] - ar[:, 2] * pk[:, 0])))
                    psi = math.atan2(S, C)
                Ry = rot_y_mat(psi)
                pk = ak + np.einsum("tij,j->ti", kk, u_k)
                res = ar - (pk @ Ry.T)
                tot_err += float(np.sum(wt[:, None] * (res * res)))
            else:
                kr = k_r_w[w]
                assert kr is not None
                u6 = np.zeros(6, dtype=np.float64)
                for _ in range(3):
                    Ry = rot_y_mat(psi)
                    A_k = -np.einsum("ij,tjl->til", Ry, kk)
                    A = np.concatenate([kr, A_k], axis=-1)
                    y = (ak @ Ry.T) - ar
                    Af = A.reshape(-1, 6)
                    yf = y.reshape(-1)
                    G = Af.T @ (wt3[:, None] * Af) + I6
                    rhs = Af.T @ (wt3 * yf)
                    u6 = np.linalg.solve(G, rhs)
                    n1 = float(np.linalg.norm(u6[:3]))
                    if n1 > 0.45:
                        u6[:3] *= 0.45 / n1
                    n2 = float(np.linalg.norm(u6[3:]))
                    if n2 > 0.45:
                        u6[3:] *= 0.45 / n2
                    pr = ar + np.einsum("tij,j->ti", kr, u6[:3])
                    pk = ak + np.einsum("tij,j->ti", kk, u6[3:])
                    C = float(np.sum(wt * (pr[:, 0] * pk[:, 0] + pr[:, 2] * pk[:, 2])))
                    S = float(np.sum(wt * (pr[:, 0] * pk[:, 2] - pr[:, 2] * pk[:, 0])))
                    psi = math.atan2(S, C)
                Ry = rot_y_mat(psi)
                pr = ar + np.einsum("tij,j->ti", kr, u6[:3])
                pk = ak + np.einsum("tij,j->ti", kk, u6[3:])
                res = pr - (pk @ Ry.T)
                tot_err += float(np.sum(wt[:, None] * (res * res)))
        mse_o[oi] = tot_err

    e_I = float(mse_o[0])
    if e_I <= 1e-9 or not math.isfinite(e_I):
        return 0, 1.0, 0.0, 0.0
    best_oi = int(np.argmin(mse_o))
    e_best = float(mse_o[best_oi])
    # Upright degeneracy tie-break (R_y(pi) @ Rx180 == Rz180): prefer real extension fault Rz180 on <= 5% near-tie
    if best_oi != 0 and float(mse_o[_O24_RZ180_IDX]) <= 1.05 * e_best:
        best_oi = _O24_RZ180_IDX
        e_best = float(mse_o[best_oi])
    ratio = e_best / e_I
    r2_b = 1.0 - e_best / var_tot
    r2_I = 1.0 - e_I / var_tot
    return best_oi, ratio, r2_b, r2_I


def _fill_invalid_hold(
    arr: np.ndarray,
    valid_mask: np.ndarray,
    fallback: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Replace invalid samples (~valid_mask) via hold-last-valid (backfilling leading gaps), or fallback."""
    if bool(np.all(valid_mask)):
        return arr
    n_s = arr.shape[0]
    out = np.empty_like(arr, dtype=np.float64)
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        out[:] = fallback
        return out
    idx_fwd = np.maximum.accumulate(np.where(valid_mask, np.arange(n_s), -1))
    idx_fill = np.where(idx_fwd >= 0, idx_fwd, valid_idx[0])
    out[:] = arr[idx_fill]
    return out


def detect_accel_polarity_faults(
    t: np.ndarray,
    ph: np.ndarray,
    rh: np.ndarray,
    r_raw: np.ndarray,
    a_raw: np.ndarray,
    rc: np.ndarray,
    fresh_raw: np.ndarray,
    bad_global: np.ndarray,
    slot_present: np.ndarray,
    bo: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Stage 0 O_24 accel-polarity auto-detector using multi-window 6-DoF fitting & iterative sparse peeling.

    Detects sensor-frame proper octahedral axis/polarity faults (e.g. protocol < 22 extension Rz180)
    directly from raw world-aligned (R_raw, a_raw) and HMD trajectories before yaw/mounting calibration.
    Returns a JSON-serializable dict keyed by tracker short name (empty dict `{}` when all trackers are I).
    """
    n = len(t)
    active_slots = [k for k in range(9) if bool(slot_present[k])]
    if len(active_slots) < 2 or n < 60:
        return {}

    dt_med = float(np.median(np.diff(t[:min(400, n)]))) if n >= 2 else 0.00625
    stride = max(1, int(round(0.025 / max(dt_med, 1e-4))))
    idx40 = np.arange(0, n, stride)
    t40 = t[idx40]
    n40 = len(t40)
    if n40 < 40:
        return {}

    rc40 = rc[idx40]
    bg40 = bad_global[idx40]
    fr40 = fresh_raw[idx40]
    ph40 = ph[idx40]
    rh40 = rh[idx40]
    rr40 = r_raw[idx40]
    ar40 = a_raw[idx40]
    dt40_med = float(np.clip(np.median(np.diff(t40)), 0.005, 0.15)) if n40 >= 2 else 0.025
    dt40 = np.clip(np.diff(t40, prepend=t40[0] - dt40_med), 1e-3, 0.15)

    head_shift = float(bo["headShift"]) if isinstance(bo, dict) and "headShift" in bo else DEFAULT_HEAD_SHIFT
    neck_len = float(bo["neckLength"]) if isinstance(bo, dict) and "neckLength" in bo else DEFAULT_NECK_LENGTH
    eye3 = np.eye(3, dtype=np.float64)

    # Sanitize non-finite / stale / bad_global samples before zp_svf4 (bit-exact on clean finite/fresh data)
    p_ok = (~bg40) & np.all(np.isfinite(ph40), axis=1) & np.all(np.isfinite(rh40), axis=(1, 2))
    ph40_c = _fill_invalid_hold(ph40, p_ok, 0.0)
    rh40_c = _fill_invalid_hold(rh40, p_ok, eye3)
    p_nk40_clean = ph40_c + head_shift * rh40_c[:, :, 2] - neck_len * rh40_c[:, :, 1]
    p_ok = p_ok & np.all(np.isfinite(p_nk40_clean), axis=1)
    p_nk40_clean = _fill_invalid_hold(p_nk40_clean, p_ok, 0.0)
    a_ok_map: dict[int, np.ndarray] = {}
    ar_ok_map: dict[int, np.ndarray] = {}
    ar_scan_cols: list[np.ndarray] = []
    n_trk_ok = np.zeros(n40, dtype=np.int32)
    for k in active_slots:
        a_ok_k = (~bg40) & fr40[:, k] & np.all(np.isfinite(ar40[:, k]), axis=1)
        r_ok_k = (~bg40) & fr40[:, k] & np.all(np.isfinite(rr40[:, k]), axis=(1, 2))
        ar_ok_k = a_ok_k & r_ok_k
        a_ok_map[k] = a_ok_k
        ar_ok_map[k] = ar_ok_k
        ar_scan_cols.append(_fill_invalid_hold(ar40[:, k], a_ok_k, 0.0))
        n_trk_ok += ar_ok_k.astype(np.int32)

    # Fast excitation scan at 40 Hz across HMD + active trackers (only 3 cols/channel)
    scan_cols = [p_nk40_clean] + ar_scan_cols
    scan_f = zp_svf4(np.concatenate(scan_cols, axis=-1), t40, fc_hz=4.2, gap_reset_s=0.15)
    a_hmd40 = central_d2_nonuniform(scan_f[:, 0:3], t40, gap_reset_s=0.15)
    exc_hmd = np.linalg.norm(a_hmd40, axis=-1)
    exc_list = [np.where(p_ok & np.isfinite(exc_hmd), exc_hmd, np.nan)]
    for j_act, k in enumerate(active_slots):
        exc_k = np.linalg.norm(scan_f[:, 3 + 3 * j_act:6 + 3 * j_act], axis=-1)
        exc_list.append(np.where(a_ok_map[k] & np.isfinite(exc_k), exc_k, np.nan))
    exc_stack = np.stack(exc_list, axis=0)
    has_exc = np.any(np.isfinite(exc_stack), axis=0)
    exc_med = np.zeros(n40, dtype=np.float64)
    if np.any(has_exc):
        exc_med[has_exc] = np.nanmedian(exc_stack[:, has_exc], axis=0)
    exc_med = np.where(np.isfinite(exc_med), exc_med, 0.0)
    n_ch_ok = p_ok.astype(np.int32) + n_trk_ok
    valid_frame = (~bg40) & (n_trk_ok >= 1) & (n_ch_ok >= 2) & np.isfinite(exc_med)

    # Partition into ~28 s single-rc candidate windows
    rc_brks = np.where(rc40[1:] != rc40[:-1])[0] + 1
    rc_s = np.concatenate(([0], rc_brks))
    rc_e = np.concatenate((rc_brks, [n40]))

    cand_wins: list[tuple[int, int, int, int, float, float]] = []
    win_dur = 28.0
    for rs, re in zip(rc_s, rc_e):
        rs_i, re_i = int(rs), int(re)
        seg_dur = float(t40[re_i - 1] - t40[rs_i])
        n_subw = max(1, int(round(seg_dur / win_dur)))
        edges = np.linspace(rs_i, re_i, n_subw + 1, dtype=int)
        for wi in range(n_subw):
            w0, w1 = int(edges[wi]), int(edges[wi + 1])
            if w1 - w0 < 40:
                continue
            ok_w = valid_frame[w0:w1] & (exc_med[w0:w1] > 0.35) & (exc_med[w0:w1] < 3.0)
            n_ok = int(np.sum(ok_w))
            if n_ok < 30:
                continue
            score_w = float(np.median(np.clip(exc_med[w0:w1][ok_w], 0.0, 3.0))) * math.sqrt(min(n_ok, 400))
            cand_wins.append((w0, w1, rs_i, re_i, float(t40[(w0 + w1) // 2]), score_w))

    if not cand_wins:
        for rs, re in zip(rc_s, rc_e):
            rs_i, re_i = int(rs), int(re)
            if re_i - rs_i >= 40:
                ok_w = valid_frame[rs_i:re_i] & (exc_med[rs_i:re_i] > 0.20) & (exc_med[rs_i:re_i] < 3.5)
                n_ok = int(np.sum(ok_w))
                if n_ok >= 20:
                    cand_wins.append((rs_i, re_i, rs_i, re_i, float(t40[(rs_i + re_i) // 2]), float(n_ok)))

    if not cand_wins:
        return {}

    if len(cand_wins) <= 5:
        sel_wins = cand_wins
    else:
        t_min, t_max = cand_wins[0][4], cand_wins[-1][4]
        min_gap = max(25.0, (t_max - t_min) / 6.0)
        by_score = sorted(cand_wins, key=lambda x: (-x[5], x[0]))
        sel_wins = []
        for cw in by_score:
            if all(abs(cw[4] - sw[4]) >= min_gap for sw in sel_wins):
                sel_wins.append(cw)
                if len(sel_wins) >= 5:
                    break
        if len(sel_wins) < 3:
            for cw in by_score:
                if cw not in sel_wins:
                    sel_wins.append(cw)
                    if len(sel_wins) >= 3:
                        break
        sel_wins.sort(key=lambda x: x[0])

    # Filter 27-basis B_k + R_raw ONLY on padded selected windows (exact zp_svf4 linearity, ~6-8x faster)
    pad40 = max(12, int(round(2.0 / max(dt40_med, 1e-3))))
    win_data: list[dict[str, Any]] = []
    for w0, w1, rs_i, re_i, _, _ in sel_wins:
        ok_w = valid_frame[w0:w1] & (exc_med[w0:w1] > 0.30) & (exc_med[w0:w1] < 3.5)
        ii_rel = np.where(ok_w)[0]
        if len(ii_rel) < 20:
            ok_w = valid_frame[w0:w1] & (exc_med[w0:w1] > 0.20) & (exc_med[w0:w1] < 3.5)
            ii_rel = np.where(ok_w)[0]
        if len(ii_rel) < 20:
            continue
        if len(ii_rel) > 250:
            st = max(1, len(ii_rel) // 250)
            ii_rel = ii_rel[::st]
        p0 = max(rs_i, w0 - pad40)
        p1 = min(re_i, w1 + pad40)
        t_p = t40[p0:p1]
        loc = ii_rel + (w0 - p0)
        ii_glob = ii_rel + w0

        B_w: dict[int, np.ndarray] = {}
        K_w: dict[int, np.ndarray] = {}
        a_w: dict[int, np.ndarray] = {}
        trk_ok_w = np.zeros((len(ii_glob), 9), dtype=bool)
        for k in active_slots:
            ar_ok_p = ar_ok_map[k][p0:p1]
            rr_p = _fill_invalid_hold(rr40[p0:p1, k], ar_ok_p, eye3)
            ar_p = _fill_invalid_hold(ar40[p0:p1, k], ar_ok_p, 0.0)
            a_chip = np.einsum("tji,tj->ti", rr_p, ar_p)
            B_p = rr_p[:, :, :, None] * a_chip[:, None, None, :]
            stk = np.concatenate([B_p.reshape(len(t_p), 27), rr_p.reshape(len(t_p), 9)], axis=-1)
            flt = zp_svf4(stk, t_p, fc_hz=4.2, gap_reset_s=0.15)
            B_loc = flt[loc, :27].reshape(len(loc), 3, 3, 3)
            R_fp = flt[:, 27:36].reshape(len(t_p), 3, 3)
            K_loc = central_d2_nonuniform(R_fp, t_p, gap_reset_s=0.15)[loc]
            a_loc = B_loc[:, :, 0, 0] + B_loc[:, :, 1, 1] + B_loc[:, :, 2, 2]
            B_w[k] = B_loc
            K_w[k] = K_loc
            a_w[k] = a_loc
            trk_ok_w[:, k] = (
                ar_ok_map[k][ii_glob]
                & np.all(np.isfinite(a_loc), axis=-1)
                & np.all(np.isfinite(B_loc), axis=(1, 2, 3))
                & np.all(np.isfinite(K_loc), axis=(1, 2))
            )

        a_hmd_w = a_hmd40[ii_glob]
        p_ok_w = p_ok[ii_glob] & np.all(np.isfinite(a_hmd_w), axis=-1)
        win_data.append({
            "a_hmd": a_hmd_w,
            "p_ok": p_ok_w,
            "dt": dt40[ii_glob],
            "fr": fr40[ii_glob],
            "trk_ok": trk_ok_w,
            "B": B_w,
            "K": K_w,
            "a": a_w,
        })

    if not win_data:
        return {}

    # Iterative sparse peeling: peel at most one highest-vote tracker per round
    faults: dict[str, dict[str, Any]] = {}
    peeled_slots: set[int] = set()
    max_rounds = max(1, len(active_slots) // 2)

    for _ in range(max_rounds):
        votes_by_k: dict[int, tuple[int, list[tuple[str, float, float, float]]]] = {}
        for k in active_slots:
            if k in peeled_slots:
                continue
            cand_k_w = [np.einsum("opq,tipq->oti", O24_MATS, wd["B"][k]) for wd in win_data]
            voter_hits: dict[int, list[tuple[str, float, float, float]]] = {}
            refs = [-1] + [r for r in active_slots if r != k]
            for r in refs:
                a_r_u: list[np.ndarray] = []
                k_r_u: list[np.ndarray | None] = []
                a_k_u: list[np.ndarray] = []
                k_k_u: list[np.ndarray] = []
                dt_u: list[np.ndarray] = []
                for wi, wd in enumerate(win_data):
                    m_k = wd["trk_ok"][:, k]
                    m_r = wd["p_ok"] if r == -1 else wd["trk_ok"][:, r]
                    ar_ref = wd["a_hmd"] if r == -1 else wd["a"][r]
                    m = (
                        m_k
                        & m_r
                        & np.isfinite(wd["dt"])
                        & np.all(np.isfinite(ar_ref), axis=-1)
                        & np.all(np.isfinite(wd["a"][k]), axis=-1)
                        & np.all(np.isfinite(wd["B"][k]), axis=(1, 2, 3))
                        & np.all(np.isfinite(wd["K"][k]), axis=(1, 2))
                    )
                    if r != -1:
                        m = m & np.all(np.isfinite(wd["K"][r]), axis=(1, 2))
                    m = m & (np.linalg.norm(ar_ref, axis=-1) < 3.5) & (np.linalg.norm(wd["a"][k], axis=-1) < 3.5)
                    if int(np.sum(m)) < 15:
                        continue
                    a_r_u.append(ar_ref[m])
                    k_r_u.append(None if r == -1 else wd["K"][r][m])
                    a_k_u.append(cand_k_w[wi][:, m, :])
                    k_k_u.append(wd["K"][k][m])
                    dt_u.append(wd["dt"][m])
                if not a_r_u:
                    continue
                oi, ratio, r2_b, r2_I = _fit_o24_pair_windows(a_r_u, k_r_u, a_k_u, k_k_u, r == -1, dt_u)
                if oi != 0 and ratio < 0.55 and r2_b > 0.25 and (r2_b - r2_I) > 0.20:
                    r_nm = "HMD" if r == -1 else SHORT_NAMES[r]
                    voter_hits.setdefault(oi, []).append((r_nm, ratio, r2_b, r2_I))

            if voter_hits:
                best_oi = max(
                    voter_hits.keys(),
                    key=lambda o: (len(voter_hits[o]), -float(np.mean([v[1] for v in voter_hits[o]])), -o),
                )
                hits = voter_hits[best_oi]
                if len(hits) >= 2:
                    votes_by_k[k] = (best_oi, hits)

        if not votes_by_k:
            break

        k_peel = max(
            votes_by_k.keys(),
            key=lambda k: (len(votes_by_k[k][1]), -float(np.mean([v[1] for v in votes_by_k[k][1]])), -k),
        )
        oi_star, hits = votes_by_k[k_peel]
        M_star = O24_MATS[oi_star]
        peeled_slots.add(k_peel)
        faults[SHORT_NAMES[k_peel]] = {
            "slot": int(k_peel),
            "op": O24_NAMES[oi_star],
            "n_votes": int(len(hits)),
            "mean_ratio": round(float(np.mean([v[1] for v in hits])), 4),
            "mean_r2_fixed": round(float(np.mean([v[2] for v in hits])), 4),
            "mean_r2_raw": round(float(np.mean([v[3] for v in hits])), 4),
            "voters": [v[0] for v in hits],
        }
        for wd in win_data:
            wd["a"][k_peel] = np.einsum("pq,tipq->ti", M_star, wd["B"][k_peel])
            wd["B"][k_peel] = np.einsum("tipr,qr->tipq", wd["B"][k_peel], M_star)

    return faults


def apply_accel_polarity_corrections(
    a_raw: np.ndarray,
    r_raw: np.ndarray,
    faults: dict[str, dict[str, Any]],
) -> np.ndarray:
    """Apply detected O_24 sensor-frame corrections to full-rate world-aligned linear acceleration.

    Returns a_raw untouched (zero FLOPs) when `faults` is empty.
    """
    if not faults:
        return a_raw
    out = a_raw.copy()
    for info in faults.values():
        k = int(info["slot"])
        op = str(info["op"])
        M_star = O24_MAT_BY_NAME.get(op)
        if M_star is None or op == "I":
            continue
        a_chip = np.einsum("nji,nj->ni", r_raw[:, k], out[:, k])
        out[:, k] = np.einsum("nij,jk,nk->ni", r_raw[:, k], M_star, a_chip)
    return out


def prepare_recording_data(
    slimebin_path: str | Path,
    t0: float | None = None,
    t1: float | None = None,
    synthetic_fn: Any = None,
) -> dict[str, Any]:
    """Load .slimebin slice, enforce constant-rc alignment, compute zpSVF4 and zp4 fields."""
    d = load_slimebin(slimebin_path)
    t_all = d["t_s"]
    mask_t = np.ones(len(t_all), dtype=bool)
    if t0 is not None:
        mask_t &= t_all >= float(t0)
    if t1 is not None:
        mask_t &= t_all <= float(t1)
    idx = np.where(mask_t)[0]
    if len(idx) < 30:
        raise ValueError(f"Insufficient frames ({len(idx)}) in [{t0}, {t1}] of {slimebin_path}")

    t_abs = t_all[idx].astype(np.float64)
    t = t_abs - t_abs[0]
    n = len(t)
    rc = d["reset_counter"][idx].copy()
    age_ms = d["imu_age_ms"][idx].astype(np.float64)
    conn = d["imu_connected"][idx].astype(bool)
    r_raw = q_to_mat(d["imu_raw_rot"][idx])
    r_adj = q_to_mat(d["imu_adj_rot"][idx])
    a_raw = d["imu_lin_acc"][idx].astype(np.float64)
    ph = d["native_pos"][idx, 0].astype(np.float64)
    rh_q = d["native_rot"][idx, 0].astype(np.float64)
    r_hmd = q_to_mat(rh_q)

    dt = np.diff(t, prepend=t[0] - float(np.median(np.diff(t[:min(200, n)]))))
    dt = np.clip(dt, 1e-4, 0.25)
    dt_med = float(np.median(dt))
    fs_hz = 1.0 / dt_med

    dp_hmd = np.linalg.norm(np.diff(ph, axis=0, prepend=ph[0:1]), axis=-1)
    dq_hmd = geodesic_deg(r_hmd, np.concatenate([r_hmd[0:1], r_hmd[:-1]], axis=0))
    frozen_step = (dp_hmd < 1e-7) & (dq_hmd < 1e-7)
    hmd_frozen = np.zeros(n, dtype=bool)
    if n >= 3:
        f3 = frozen_step[:-2] & frozen_step[1:-1] & frozen_step[2:]
        hmd_frozen[:-2] |= f3
        hmd_frozen[1:-1] |= f3
        hmd_frozen[2:] |= f3
    hmd_jump = (dp_hmd > 0.25) | (dq_hmd > 30.0)
    gap_jump = np.zeros(n, dtype=bool)
    gap_jump[1:] = np.diff(t) > 0.15
    rc_jump = np.zeros(n, dtype=bool)
    rc_jump[1:] = rc[1:] != rc[:-1]

    discont = gap_jump | rc_jump | hmd_jump
    bad_global = hmd_frozen.copy()
    pad_fr = max(1, int(round(0.35 * fs_hz)))
    for b_idx in np.where(discont)[0]:
        bad_global[max(0, b_idx - pad_fr):min(n, b_idx + pad_fr + 1)] = True

    fresh = conn & (age_ms <= 50.0)
    valid_tracker = fresh & (~bad_global[:, None])
    slot_present = np.sum(conn, axis=0) > 0

    bone_offsets = dict(DEFAULT_SPINE_OFFSETS)
    meta = d.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("boneOffsets"), dict):
        bo_meta = meta["boneOffsets"]
        for k in list(bone_offsets.keys()):
            val = bo_meta.get(k)
            if isinstance(val, (int, float)) and val > 1e-4:
                bone_offsets[k] = float(val)

    accel_polarity_faults = detect_accel_polarity_faults(
        t, ph, r_hmd, r_raw, a_raw, rc, fresh, bad_global, slot_present, bo=bone_offsets
    )
    if accel_polarity_faults:
        a_raw = apply_accel_polarity_corrections(a_raw, r_raw, accel_polarity_faults)

    a_w = np.zeros_like(a_raw)
    rc_vals = []
    segs = np.where(rc_jump)[0]
    s_starts = np.concatenate(([0], segs))
    s_ends = np.concatenate((segs, [n]))
    reset_steps: list[dict[str, Any]] = []
    for k_seg, (s0, s1) in enumerate(zip(s_starts, s_ends)):
        seg_valid = (~bad_global[s0:s1]) & np.all(fresh[s0:s1], axis=-1)
        if np.sum(seg_valid) < 20:
            seg_valid = np.ones(s1 - s0, dtype=bool)
        psi_seg = compute_seg_psi(r_raw[s0:s1], r_adj[s0:s1], t[s0:s1], seg_valid)
        a_w[s0:s1] = np.einsum("kij,nkj->nki", rot_y_mat(psi_seg), a_raw[s0:s1])
        rc_vals.append(int(rc[s0]))
        if k_seg > 0:
            i_pre = max(0, s0 - 1)
            tf_deg = np.zeros(9, dtype=np.float64)
            for k in range(9):
                dR = r_adj[s0, k] @ r_adj[i_pre, k].T
                tf_deg[k] = float(wrap_deg(np.degrees(vertical_yaw_rad(dR))))
            reset_steps.append({
                "frame": int(s0),
                "t_s": float(t[s0]),
                "t_abs": float(t_abs[s0]),
                "rc_old": int(rc[i_pre]),
                "rc_new": int(rc[s0]),
                "true_fix_deg": tf_deg,
            })

    if synthetic_fn is not None:
        a_w, r_adj = synthetic_fn(t=t, t_abs=t_abs, a_w=a_w.copy(), r_adj=r_adj.copy())

    t_filt = t.copy()
    for s0 in s_starts[1:]:
        t_filt[s0:] += 1.0

    p_nk = ph + DEFAULT_HEAD_SHIFT * r_hmd[:, :, 2] - DEFAULT_NECK_LENGTH * r_hmd[:, :, 1]
    stack_42 = np.concatenate([a_w.reshape(n, 27), r_adj.reshape(n, 81), p_nk], axis=-1)
    filt_42 = zp_svf4(stack_42, t_filt, fc_hz=4.2, gap_reset_s=0.15)
    a_f = filt_42[:, :27].reshape(n, 9, 3)
    r_f = filt_42[:, 27:108].reshape(n, 9, 3, 3)
    pnk_f = filt_42[:, 108:111]
    k_f = central_d2_nonuniform(r_f, t_filt, gap_reset_s=0.15)
    ah_f = central_d2_nonuniform(pnk_f, t_filt, gap_reset_s=0.15)

    tau40 = 1.0 / (2.0 * math.pi * 4.0)
    z_but = 0.7071067811865476
    rot_stack = np.concatenate([r_adj.reshape(n, 81), r_hmd.reshape(n, 9)], axis=-1)
    rot_f = zp_filtfilt_exact(rot_stack, t_filt, tau40, zeta=z_but, gap_reset_s=0.15)
    r_zp4 = project_so3(rot_f[:, :81].reshape(n, 9, 3, 3))
    r_hmd_zp4 = project_so3(rot_f[:, 81:90].reshape(n, 3, 3))

    tau09 = 1.0 / (2.0 * math.pi * 0.90)
    tau025 = 1.0 / (2.0 * math.pi * 0.25)
    com_in = np.concatenate([pnk_f, a_w[:, 2], r_adj[:, 2].reshape(n, 9)], axis=-1)
    lp09 = zp_filtfilt_exact(com_in, t_filt, tau09, zeta=z_but, gap_reset_s=0.15)
    lp025 = zp_filtfilt_exact(com_in, t_filt, tau025, zeta=z_but, gap_reset_s=0.15)
    bp_com = lp09 - lp025
    ah_com = central_d2_nonuniform(bp_com[:, 0:3], t_filt, gap_reset_s=0.15)
    a_com_ch = bp_com[:, 3:6]
    k_com_ch = central_d2_nonuniform(bp_com[:, 6:15].reshape(n, 3, 3), t_filt, gap_reset_s=0.15)

    w_hmd = dq_hmd / dt
    w_hmd_f = zp_filtfilt_exact(w_hmd[:, None], t_filt, 1.0 / (2.0 * math.pi * 3.0), zeta=z_but)[:, 0]

    mode_6t = bool(np.sum(conn[:, 1]) == 0)

    return {
        "path": str(slimebin_path),
        "rec_id": Path(slimebin_path).name,
        "resets_meta": d["resets"],
        "reset_steps": reset_steps,
        "bone_offsets": bone_offsets,
        "accel_polarity_faults": accel_polarity_faults,
        "mode_6t": mode_6t,
        "rc": rc,
        "rc_vals": rc_vals,
        "n": n,
        "t": t,
        "t_abs": t_abs,
        "dt": dt,
        "fs_hz": fs_hz,
        "fs_scale": fs_hz / 25.0,
        "ph": ph,
        "r_adj": r_adj,
        "r_hmd": r_hmd,
        "r_zp4": r_zp4,
        "r_hmd_zp4": r_hmd_zp4,
        "a_w": a_w,
        "a_f": a_f,
        "r_f": r_f,
        "k_f": k_f,
        "ah_f": ah_f,
        "ah_com": ah_com,
        "a_com_ch": a_com_ch,
        "k_com_ch": k_com_ch,
        "w_hmd": w_hmd_f,
        "age_ms": age_ms,
        "fresh": fresh,
        "bad_global": bad_global,
        "valid_tracker": valid_tracker,
    }


def classify_posture(prep: dict[str, Any]) -> dict[str, np.ndarray]:
    """Frame-by-frame posture & physical contact/observability masks."""
    r = prep["r_zp4"]
    ph = prep["ph"]
    n = prep["n"]

    chest_y = r[:, 2, 1, 1]
    waist_y = r[:, 1, 1, 1]
    th_l_y = r[:, 3, 1, 1]
    th_r_y = r[:, 4, 1, 1]
    sh_l_y = r[:, 5, 1, 1]
    sh_r_y = r[:, 6, 1, 1]

    ok_g = ~np.asarray(prep.get("bad_global", np.zeros(n, dtype=bool)), dtype=bool)
    upright_leg = ok_g & (chest_y > 0.72) & (th_l_y > 0.70) & (th_r_y > 0.70) & (sh_l_y > 0.70) & (sh_r_y > 0.70)
    if np.sum(upright_leg) >= 20:
        stand_y = float(np.percentile(ph[upright_leg, 1], 80))
    elif np.any(ok_g):
        stand_y = float(np.percentile(ph[ok_g, 1], 95))
    else:
        stand_y = float(np.percentile(ph[:, 1], 95))
    hmd_rel = ph[:, 1] / max(stand_y, 0.8)

    is_lying = (chest_y < 0.45) & (hmd_rel < 0.70)
    is_kneel = (~is_lying) & ((sh_l_y < 0.35) & (sh_r_y < 0.35) & ((th_l_y > 0.50) | (th_r_y > 0.50)))
    is_sit_chair = (~is_lying) & (~is_kneel) & (th_l_y < 0.40) & (th_r_y < 0.40) & (hmd_rel < 0.88)
    is_upright_obs = (~is_lying) & (~is_kneel) & (~is_sit_chair) & (chest_y > 0.60) & (waist_y > 0.60) & (hmd_rel > 0.75)

    torso_ac = np.linalg.norm(prep["a_f"][:, 2], axis=-1)
    leg_ac = 0.5 * (np.linalg.norm(prep["a_f"][:, 5], axis=-1) + np.linalg.norm(prep["a_f"][:, 6], axis=-1))

    return {
        "stand_hmd_y": np.full(n, stand_y),
        "hmd_rel": hmd_rel,
        "is_upright_obs": is_upright_obs,
        "is_sit_chair": is_sit_chair,
        "is_kneel": is_kneel,
        "is_lying": is_lying,
        "torso_ac": torso_ac,
        "leg_ac": leg_ac,
    }


def _solve_spatial_fg(
    d_net: np.ndarray,
    inf_e: np.ndarray,
    r_e: np.ndarray,
    d_ch_net: float,
    inf_ch: float,
    r_ch: float,
    overlap_div: float,
    cal_arm_locked: np.ndarray | bool,
    min_edge_info: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Spatial 9x9 Circular Factor Graph solve on S^1 rooted at CHEST(2) via Widest-Path Dijkstra + Cauchy IRLS.

    Matches buildFactorGraphSvf4Result initialization so arbitrarily large heading jumps (-47.7 deg, +30 deg)
    are solved globally inside each window without prior collapse.
    Uncalibrated arm edges (E6, E7) are gated off from room-yaw propagation (calOkE) so non-rigid
    shoulder swing bias (-19/+22 deg) never hallucinates false UA yaw drift.
    Returns (theta_loc_rad, Lambda_loc_9x9, edge_used_bool_9, node_ok_bool_9).
    """
    arm_ok_pair = (bool(cal_arm_locked[0]), bool(cal_arm_locked[1])) if np.ndim(cal_arm_locked) == 1 else (bool(cal_arm_locked), bool(cal_arm_locked))
    edge_ok = np.zeros(9, dtype=bool)
    w_edge = np.zeros(9, dtype=np.float64)
    for e, p, c, _ in EDGES:
        if e == 6 and not arm_ok_pair[0]:
            continue
        if e == 7 and not arm_ok_pair[1]:
            continue
        if inf_e[e] >= min_edge_info and r_e[e] >= 0.70:
            edge_ok[e] = True
            q_r = max(0.10, (min(0.999, r_e[e]) - 0.50) / 0.50)
            var_e = ((1.2 * DEG2RAD) ** 2 + (300.0 / max(inf_e[e], 1.0)) * ((2.0 * DEG2RAD) ** 2)) / (q_r * q_r)
            var_e *= max(1.0, overlap_div)
            w_edge[e] = 1.0 / var_e

    ch_ok = (inf_ch >= 0.5 * min_edge_info) and (r_ch >= 0.72)
    w_ch = 0.0
    if ch_ok:
        q_ch = max(0.15, (min(0.999, r_ch) - 0.50) / 0.50)
        var_ch = ((1.5 * DEG2RAD) ** 2 + (180.0 / max(inf_ch, 1.0)) * ((2.2 * DEG2RAD) ** 2)) / (q_ch * q_ch)
        var_ch *= max(1.0, overlap_div)
        w_ch = 1.0 / var_ch

    theta = np.zeros(9, dtype=np.float64)
    node_ok = np.zeros(9, dtype=bool)
    Lambda = np.zeros((9, 9), dtype=np.float64)
    if not ch_ok:
        return theta, Lambda, edge_ok, node_ok

    # 1. Widest-path Dijkstra spanning-tree init from CHEST(2)
    best_bot = np.zeros(9, dtype=np.float64)
    visited = np.zeros(9, dtype=bool)
    node_ok[2] = True
    theta[2] = d_ch_net
    best_bot[2] = inf_ch

    for _ in range(9):
        u_best = -1
        v_best = 0.0
        for k in range(9):
            if not visited[k] and best_bot[k] > v_best:
                v_best = best_bot[k]
                u_best = k
        if u_best < 0:
            break
        visited[u_best] = True
        for e, p, c, _ in EDGES:
            if not edge_ok[e]:
                continue
            cand = min(v_best, inf_e[e])
            if u_best == p and not visited[c] and cand > best_bot[c]:
                best_bot[c] = cand
                theta[c] = float(wrap_rad(theta[p] + d_net[e]))
                node_ok[c] = True
            elif u_best == c and not visited[p] and cand > best_bot[p]:
                best_bot[p] = cand
                theta[p] = float(wrap_rad(theta[c] - d_net[e]))
                node_ok[p] = True

    # 2. 8 iterations Cauchy-IRLS Circular Gauss-Newton on connected subgraph
    delta_c = 7.0 * DEG2RAD
    H = np.zeros((9, 9), dtype=np.float64)
    rhs = np.zeros(9, dtype=np.float64)
    for _ in range(8):
        H.fill(0.0)
        rhs.fill(0.0)
        for k in range(9):
            if not node_ok[k]:
                H[k, k] = 1.0
        # Unary CHEST room anchor
        res_ch = float(wrap_rad(theta[2] - d_ch_net))
        wc = w_ch / (1.0 + (res_ch / (10.0 * DEG2RAD)) ** 2)
        H[2, 2] += wc
        rhs[2] -= wc * res_ch
        # Pairwise edges
        for e, p, c, _ in EDGES:
            if not edge_ok[e] or not (node_ok[p] and node_ok[c]):
                continue
            res = float(wrap_rad(theta[c] - theta[p] - d_net[e]))
            rw = w_edge[e] / (1.0 + (res / delta_c) ** 2)
            H[c, c] += rw
            H[p, p] += rw
            H[p, c] -= rw
            H[c, p] -= rw
            rhs[c] -= rw * res
            rhs[p] += rw * res

        dx = np.linalg.solve(H + 1e-9 * np.eye(9), rhs)
        dx = np.clip(dx, -0.35, 0.35)
        for k in range(9):
            if node_ok[k]:
                theta[k] = float(wrap_rad(theta[k] + dx[k]))
        if float(np.max(np.abs(dx))) < 1e-6:
            break

    # Final local precision matrix Lambda (zero rows/cols for unobserved nodes)
    Lambda.fill(0.0)
    Lambda[2, 2] += w_ch / (1.0 + (float(wrap_rad(theta[2] - d_ch_net)) / (10.0 * DEG2RAD)) ** 2)
    for e, p, c, _ in EDGES:
        if not edge_ok[e] or not (node_ok[p] and node_ok[c]):
            continue
        res = float(wrap_rad(theta[c] - theta[p] - d_net[e]))
        rw = w_edge[e] / (1.0 + (res / delta_c) ** 2)
        Lambda[c, c] += rw
        Lambda[p, p] += rw
        Lambda[p, c] -= rw
        Lambda[c, p] -= rw

    return theta, Lambda, edge_ok, node_ok


def _woodbury_info_predict(Lambda_post: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Propagate information matrix cleanly across Markov step without singularity."""
    if float(np.max(np.abs(Lambda_post))) < 1e-12:
        return np.zeros((9, 9), dtype=np.float64)
    I9 = np.eye(9, dtype=np.float64)
    L_pred = Lambda_post @ np.linalg.inv(I9 + Q @ Lambda_post)
    return 0.5 * (L_pred + L_pred.T)


def _assimilate_info_linear(
    mu_pred: np.ndarray,
    L_pred: np.ndarray,
    theta_loc: np.ndarray,
    L_loc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact wrapped Gaussian information fusion of (mu_pred, L_pred) and spatial graph (theta_loc, L_loc)."""
    L_post = L_pred + L_loc
    if float(np.max(np.abs(L_loc))) < 1e-12:
        return mu_pred.copy(), L_post
    # Expand residual in tangent space of strongest side to avoid 180-deg midpoint ambiguity
    if float(np.trace(L_pred)) >= float(np.trace(L_loc)):
        base = mu_pred
        delta = L_loc @ wrap_rad(theta_loc - base)
    else:
        base = theta_loc
        delta = L_pred @ wrap_rad(mu_pred - base)
    L_inv = np.linalg.inv(L_post + 1e-9 * np.eye(9))
    mu_post = wrap_rad(base + L_inv @ delta)
    return mu_post, 0.5 * (L_post + L_post.T)


WIDE_RESET_PRIOR_SIGMA_DEG = np.array(
    [6.0, 6.0, 6.0, 15.0, 15.0, 15.0, 15.0, 20.0, 20.0],
    dtype=np.float64,
)


def _slip_ref_node(k: int, mode_6t: bool) -> int:
    """Return anatomical reference parent/neighbor node for relative slip checking."""
    if k == 0:
        return 2 if mode_6t else 1
    if k == 1:
        return 2
    if k == 2:
        return 0 if mode_6t else 1
    if k in (3, 4):
        return 0
    if k == 5:
        return 3
    if k == 6:
        return 4
    return 2


def _detect_relative_slip_events(
    t_g: np.ndarray,
    t_abs_0: float,
    mu_fp: np.ndarray,
    L_fp: np.ndarray,
    mu_bp: np.ndarray,
    L_bp: np.ndarray,
    theta_loc_g: np.ndarray,
    obs_local_node: np.ndarray,
    Q_adapt: np.ndarray,
    half_w: float,
    step_s: float,
    q_act_var: float,
    mode_6t: bool,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Relative-to-parent disjoint past-vs-future slip detector with wrap-safe body-median blame attribution."""
    M = len(t_g)
    k_sep = max(1, int(round(half_w / step_s)))
    delta_fb_deg = np.zeros((M, 9), dtype=np.float64)
    z_fb = np.zeros((M, 9), dtype=np.float64)
    blame_ok = np.zeros((M, 9), dtype=bool)
    eye9 = 1e-4 * np.eye(9, dtype=np.float64)

    for m in range(M):
        ml = max(0, m - k_sep)
        mr = min(M - 1, m + k_sep)
        dt_span = max(0.0, float(t_g[mr] - t_g[ml]))
        P_f = np.linalg.inv(L_fp[ml] + eye9)
        P_b = np.linalg.inv(L_bp[mr] + eye9)

        ok_node = np.zeros(7, dtype=bool)
        da_all = np.zeros(7, dtype=np.float64)
        for j in range(7):
            if mode_6t and j == 1:
                continue
            if L_fp[ml, j, j] > 35.0 and L_bp[mr, j, j] > 35.0:
                ok_node[j] = True
                da_all[j] = float(wrap_deg(float(mu_bp[mr, j] - mu_fp[ml, j]) * RAD2DEG))

        for k in range(7):
            if mode_6t and k == 1:
                continue
            p = _slip_ref_node(k, mode_6t)
            if not (ok_node[k] and ok_node[p]):
                continue
            da_k = da_all[k]
            da_p = da_all[p]
            diff_rel = float(wrap_deg(da_k - da_p))
            vf_rel = max(0.0, float(P_f[k, k] + P_f[p, p] - 2.0 * P_f[k, p]))
            vb_rel = max(0.0, float(P_b[k, k] + P_b[p, p] - 2.0 * P_b[k, p]))
            sig_rel = math.sqrt(max(0.0, vf_rel + vb_rel + 2.0 * q_act_var * dt_span)) * RAD2DEG
            z_rel = abs(diff_rel) / max(2.0, sig_rel)
            delta_fb_deg[m, k] = diff_rel
            z_fb[m, k] = z_rel
            if z_rel >= 2.15 and abs(diff_rel) >= 4.5:
                core_diffs = [float(wrap_deg(da_all[j] - da_p)) for j in range(7) if ok_node[j]]
                if len(core_diffs) >= 3:
                    d_med_rel_p = float(np.median(core_diffs))
                    db_p = float(wrap_deg(-d_med_rel_p))
                    db_k = float(wrap_deg(diff_rel - d_med_rel_p))
                else:
                    db_p = da_p
                    db_k = da_k
                if (db_k * diff_rel > 0.0) and (abs(db_k) >= abs(db_p)):
                    blame_ok[m, k] = True

    slip_events: list[dict[str, Any]] = []
    sep = max(1, int(round(12.0 / step_s)))
    w_rad = max(1, int(round(2.5 / step_s)))
    for k in range(7):
        if mode_6t and k == 1:
            continue
        p = _slip_ref_node(k, mode_6t)
        score = z_fb[:, k]
        cand = np.where(blame_ok[:, k])[0]
        if len(cand) == 0:
            continue
        used = np.zeros(M, dtype=bool)
        order = cand[np.argsort(-(np.abs(delta_fb_deg[cand, k]) * score[cand]))]
        obs_kp = np.where(obs_local_node[:, k] & obs_local_node[:, p])[0]
        rel_loc_deg = wrap_deg((theta_loc_g[:, k] - theta_loc_g[:, p]) * RAD2DEG)
        for idx_p in order:
            if used[idx_p]:
                continue
            used[max(0, idx_p - sep):min(M, idx_p + sep + 1)] = True
            tc = float(t_g[idx_p])
            m_pre = obs_kp[(t_g[obs_kp] >= tc - 14.0) & (t_g[obs_kp] <= tc - 3.0)]
            m_pst = obs_kp[(t_g[obs_kp] >= tc + 3.0) & (t_g[obs_kp] <= tc + 14.0)]
            if len(m_pre) >= 3 and len(m_pst) >= 3:
                step_persist_rel = abs(float(wrap_deg(float(np.median(rel_loc_deg[m_pst])) - float(np.median(rel_loc_deg[m_pre])))))
                if step_persist_rel < 3.5:
                    continue
            diff_val = float(delta_fb_deg[idx_p, k])
            slip_events.append({
                "tracker": SHORT_NAMES[k],
                "tracker_idx": int(k),
                "t_s": tc,
                "t_abs": float(t_abs_0 + tc),
                "delta_fb_deg": diff_val,
                "z_fb": float(z_fb[idx_p, k]),
            })
            j0 = max(0, idx_p - w_rad)
            j1 = min(max(0, M - 2), idx_p + w_rad)
            if M > 1 and j1 >= j0:
                jump_var = (max(abs(diff_val), 8.0) * DEG2RAD) ** 2
                Q_adapt[j0:j1 + 1, k, k] += jump_var / max(1, (j1 - j0 + 1))

    return delta_fb_deg, z_fb, slip_events


def reconstruct_span(
    prep: dict[str, Any],
    anchor_start: bool = True,
    anchor_end_deg: np.ndarray | None = None,
    cal_window: tuple[float, float] | None = None,
    use_cal_debias: bool = True,
    win_s: float = 4.0,
    step_s: float = 0.5,
    q_active_deg_sqrt_s: float = 0.70,
    q_dead_deg_sqrt_s: float = 1.50,
    min_edge_info: float = 35.0,
    start_prior_sigma_deg: np.ndarray | float | None = None,
) -> dict[str, Any]:
    """Run full non-causal 2-pass Forward-Backward reconstruction + residuals on a prepared span."""
    t = prep["t"]
    n = prep["n"]
    dt = prep["dt"]
    fs_scale = prep["fs_scale"]
    post = classify_posture(prep)
    all_valid = np.all(prep["valid_tracker"], axis=-1)
    upright_active = post["is_upright_obs"] & all_valid

    dur = float(t[-1])
    t_g = np.arange(0.5 * step_s, max(step_s, dur), step_s, dtype=np.float64)
    if len(t_g) == 0:
        t_g = np.array([0.5 * dur], dtype=np.float64)
    M = len(t_g)
    half_w = 0.5 * win_s
    overlap_div = max(1.0, win_s / step_s)

    def _compute_joint_accel(u_dict: dict[int, np.ndarray], u_ch_vec: np.ndarray):
        ap = np.zeros((n, 9, 3), dtype=np.float64)
        ac = np.zeros((n, 9, 3), dtype=np.float64)
        for e, p, c, _ in EDGES:
            u = u_dict[e]
            ap[:, e] = prep["a_f"][:, p] + np.einsum("nij,j->ni", prep["k_f"][:, p], u[:3])
            ac[:, e] = prep["a_f"][:, c] + np.einsum("nij,j->ni", prep["k_f"][:, c], u[3:])
        ach = prep["a_f"][:, 2] + np.einsum("nij,j->ni", prep["k_f"][:, 2], u_ch_vec)
        ach_c = prep["a_com_ch"] + np.einsum("nij,j->ni", prep["k_com_ch"], u_ch_vec)
        return ap, ac, ach, ach_c

    def _extract_window_obs(ap_arr, ac_arr, ach_arr, ach_com_arr, cal_edge_yaw, cal_edge_locked, cal_ch_yaw, cal_ch_locked):
        d_net = np.zeros((M, 9), dtype=np.float64)
        inf_e = np.zeros((M, 9), dtype=np.float64)
        r_e = np.zeros((M, 9), dtype=np.float64)
        d_ch = np.zeros(M, dtype=np.float64)
        inf_ch = np.zeros(M, dtype=np.float64)
        r_ch = np.zeros(M, dtype=np.float64)
        up_frac = np.zeros(M, dtype=np.float64)
        sit_frac = np.zeros(M, dtype=np.float64)
        kneel_frac = np.zeros(M, dtype=np.float64)
        lie_frac = np.zeros(M, dtype=np.float64)
        ac_rms_arr = np.zeros(M, dtype=np.float64)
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
            ac_rms = float(np.sqrt(np.mean(np.sum(prep["a_f"][m_act, 0] ** 2, axis=-1))))
            ac_rms_arr[m] = ac_rms
            if ac_rms < 0.16 or ac_rms > 2.40:
                continue
            # Anti-pogo / jumping bounce gate: reject pure vertical bouncing where |ay| >> |axz|
            ay_rms = float(np.sqrt(np.mean(prep["a_f"][m_act, 0, 1] ** 2)))
            axz_rms = float(np.sqrt(np.mean(prep["a_f"][m_act, 0, 0] ** 2 + prep["a_f"][m_act, 0, 2] ** 2)))
            if ay_rms > 2.0 * max(axz_rms, 0.05):
                continue

            for e in range(9):
                de, inf, r2 = huber_2d_yaw_align(
                    ap_arr[m_act, e, 0], ap_arr[m_act, e, 2],
                    ac_arr[m_act, e, 0], ac_arr[m_act, e, 2],
                    fs_scale=fs_scale,
                )
                d_net[m, e] = float(wrap_rad(de - cal_edge_yaw[e])) if cal_edge_locked[e] else de
                inf_e[m, e] = inf
                r_e[m, e] = r2

            # Require coherent torso kinematics (min torso correlation r >= 0.70 on active E0/E1/E8)
            torso_r = [r_e[m, e] for e in (0, 1, 8) if inf_e[m, e] >= 20.0]
            if len(torso_r) >= 2 and min(torso_r) < 0.70:
                continue
            win_act[m] = True

            calm = prep["w_hmd"][m_act] <= 180.0
            m_ch = m_act[calm]
            if len(m_ch) >= 10:
                dch, ich, rch = huber_2d_yaw_align(
                    prep["ah_f"][m_ch, 0], prep["ah_f"][m_ch, 2],
                    ach_arr[m_ch, 0], ach_arr[m_ch, 2],
                    fs_scale=fs_scale,
                )
                dcom, icom, rcom = huber_2d_yaw_align(
                    prep["ah_com"][m_ch, 0], prep["ah_com"][m_ch, 2],
                    ach_com_arr[m_ch, 0], ach_com_arr[m_ch, 2],
                    delta=0.15, mag_thresh=0.10, fs_scale=fs_scale,
                )
                eff_d, eff_i, eff_r = dch, ich, rch
                if icom >= 15.0 and rcom >= 0.90:
                    wl = 2.0 * icom
                    if ich >= 0.5 * min_edge_info:
                        diff_deg = abs(float(wrap_deg((dcom - dch) * RAD2DEG)))
                        if diff_deg <= 12.0:
                            eff_d = float(wrap_rad(dch + (wl / (ich + wl)) * wrap_rad(dcom - dch)))
                            eff_i = ich + wl
                    elif rcom >= 0.94 and icom >= 25.0:
                        eff_d, eff_i, eff_r = dcom, wl, rcom
                d_ch[m] = float(wrap_rad(eff_d - cal_ch_yaw)) if cal_ch_locked else eff_d
                inf_ch[m] = eff_i
                r_ch[m] = eff_r
        return d_net, inf_e, r_e, d_ch, inf_ch, r_ch, up_frac, sit_frac, kneel_frac, lie_frac, ac_rms_arr, win_act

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

    def _run_fb_passes(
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

        mu_b = np.zeros((M, 9), dtype=np.float64)
        L_b = np.zeros((M, 9, 9), dtype=np.float64)
        mu_bp = np.zeros((M, 9), dtype=np.float64)
        L_bp = np.zeros((M, 9, 9), dtype=np.float64)

        if anchor_end_deg is not None:
            cur_mu = wrap_rad(np.asarray(anchor_end_deg, dtype=np.float64) * DEG2RAD)
            cur_L = np.eye(9, dtype=np.float64) / ((1.5 * DEG2RAD) ** 2)
        else:
            cur_mu = np.zeros(9, dtype=np.float64)
            cur_L = np.zeros((9, 9), dtype=np.float64)

        for m in range(M - 1, -1, -1):
            if m < M - 1:
                cur_L = _woodbury_info_predict(cur_L, Q_steps[m])
            mu_bp[m] = cur_mu
            L_bp[m] = cur_L
            if win_act_arr[m]:
                cur_mu, cur_L = _assimilate_info_linear(cur_mu, cur_L, th_obs[m], L_obs[m])
            mu_b[m] = cur_mu
            L_b[m] = cur_L

        return mu_f, L_f, mu_fp, L_fp, mu_b, L_b, mu_bp, L_bp

    def _fuse_fb_smooth(
        mu_fwd: np.ndarray,
        L_fwd: np.ndarray,
        mu_bwd_pred: np.ndarray,
        L_bwd_pred: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        th_sm = np.zeros((M, 9), dtype=np.float64)
        sig_sm = np.zeros((M, 9), dtype=np.float64)
        for m in range(M):
            Ls = L_fwd[m] + L_bwd_pred[m]
            L_inv = np.linalg.inv(Ls + 1e-4 * np.eye(9))
            if float(np.trace(L_fwd[m])) >= float(np.trace(L_bwd_pred[m])):
                base = mu_fwd[m]
                rhs = L_bwd_pred[m] @ wrap_rad(mu_bwd_pred[m] - base)
            else:
                base = mu_bwd_pred[m]
                rhs = L_fwd[m] @ wrap_rad(mu_fwd[m] - base)
            th_sm[m] = wrap_rad(base + L_inv @ rhs)
            P_m = np.linalg.inv(Ls + (1.0 / ((90.0 * DEG2RAD) ** 2)) * np.eye(9))
            sig_sm[m] = np.sqrt(np.maximum(0.0, np.diag(P_m))) * RAD2DEG
        return th_sm, sig_sm

    # Pass 0: Use empirical u_0 (not Z=0 nominal offsets) + FB Markov smoothing so isolated Z=0 inversions cannot scramble u_hat
    u_raw_0, u_ch_0, _ = solve_strap_u(prep["a_f"], prep["k_f"], prep["ah_f"], dt, upright_active, th_align_rad=None)
    ap0, ac0, ach0, ach0_c = _compute_joint_accel(u_raw_0, u_ch_0)
    z_yaw = np.zeros(9)
    z_lk = np.zeros(9, dtype=bool)
    d0, ie0, re0, dch0, ich0, rch0, _, _, _, _, _, wa0 = _extract_window_obs(ap0, ac0, ach0, ach0_c, z_yaw, z_lk, 0.0, False)
    th0_g = np.zeros((M, 9), dtype=np.float64)
    L0_g = np.zeros((M, 9, 9), dtype=np.float64)
    for m in range(M):
        if wa0[m]:
            th0_g[m], L0_g[m], _, _ = _solve_spatial_fg(d0[m], ie0[m], re0[m], dch0[m], ich0[m], rch0[m], overlap_div, False, min_edge_info)
    mu_f0, L_f0, _, _, _, _, mu_bp0, L_bp0 = _run_fb_passes(_build_q_steps(wa0), th0_g, L0_g, wa0)
    th_pre_g, _ = _fuse_fb_smooth(mu_f0, L_f0, mu_bp0, L_bp0)
    th_pre_full = wrap_rad(np.column_stack([np.interp(t, t_g, np.unwrap(th_pre_g[:, k])) for k in range(9)]))

    # 1. Solve aligned 6-DOF u_hat (full, forward half, backward half)
    u_full, u_ch_full, u_eigs = solve_strap_u(prep["a_f"], prep["k_f"], prep["ah_f"], dt, upright_active, th_align_rad=th_pre_full)
    up_idx = np.where(upright_active)[0]
    u_fwd = u_full
    u_bwd = u_full
    strap_shift_cm = np.zeros(9, dtype=np.float64)
    if len(up_idx) >= 200:
        half = len(up_idx) // 2
        m_fwd = np.zeros(n, dtype=bool); m_fwd[up_idx[:half]] = True
        m_bwd = np.zeros(n, dtype=bool); m_bwd[up_idx[half:]] = True
        u_fwd, _, _ = solve_strap_u(prep["a_f"], prep["k_f"], prep["ah_f"], dt, m_fwd, th_align_rad=th_pre_full)
        u_bwd, _, _ = solve_strap_u(prep["a_f"], prep["k_f"], prep["ah_f"], dt, m_bwd, th_align_rad=th_pre_full)
        for e in range(9):
            strap_shift_cm[e] = float(np.linalg.norm(u_bwd[e] - u_fwd[e]) * 100.0)

    ap_all, ac_all, ac_ch_all, ac_ch_com = _compute_joint_accel(u_full, u_ch_full)

    # 2. Strict quality-gated baseline calEdgeYaw (prevent weak crouch/arm-circle lock leakage)
    cal_edge_yaw = np.zeros(9, dtype=np.float64)
    cal_edge_info = np.zeros(9, dtype=np.float64)
    cal_edge_locked = np.zeros(9, dtype=bool)
    cal_ch_yaw = 0.0
    cal_ch_locked = False
    should_cal = use_cal_debias and (anchor_start or cal_window is not None)
    if should_cal:
        if cal_window is not None:
            m_cal = upright_active & (t >= cal_window[0]) & (t <= cal_window[1])
        else:
            m_cal = upright_active & (t <= min(60.0, max(20.0, 0.45 * dur)))
        # Match AutoHeadingRecovery cal gate: >= 10s upright walk & ac_rms in [0.20, 2.0]
        if int(m_cal.sum()) >= max(80, int(round(10.0 * prep["fs_hz"] / 2.5))):
            cal_ac = float(np.sqrt(np.mean(np.sum(prep["a_f"][m_cal, 0] ** 2, axis=-1))))
            if 0.20 <= cal_ac <= 2.20:
                min_cal_inf = max(120.0, min(180.0, 12.0 * float(np.sum(m_cal) / max(1.0, prep["fs_hz"]))))
                for e in range(9):
                    de, inf, r2 = huber_2d_yaw_align(
                        ap_all[m_cal, e, 0], ap_all[m_cal, e, 2],
                        ac_all[m_cal, e, 0], ac_all[m_cal, e, 2],
                        fs_scale=fs_scale,
                    )
                    if inf >= min_cal_inf and r2 >= 0.80:
                        cal_edge_yaw[e] = de
                        cal_edge_info[e] = inf
                        cal_edge_locked[e] = True
                m_cal_ch = m_cal & (prep["w_hmd"] <= 180.0)
                if int(m_cal_ch.sum()) >= 50:
                    _, ich, rch = huber_2d_yaw_align(
                        prep["ah_f"][m_cal_ch, 0], prep["ah_f"][m_cal_ch, 2],
                        ac_ch_all[m_cal_ch, 0], ac_ch_all[m_cal_ch, 2],
                        fs_scale=fs_scale,
                    )
                    if ich >= 0.5 * min_cal_inf and rch >= 0.78:
                        cal_ch_yaw = 0.0
                        cal_ch_locked = True

    cal_arm_ok = cal_edge_locked[6:8]

    # 3. Extract sliding-window observations & solve Spatial 9x9 Circular Factor Graph at each m
    d_net_g, inf_e_g, r_e_g, d_ch_g, inf_ch_g, r_ch_g, up_frac_g, sit_frac_g, kneel_frac_g, lie_frac_g, ac_rms_g, win_active = _extract_window_obs(
        ap_all, ac_all, ac_ch_all, ac_ch_com, cal_edge_yaw, cal_edge_locked, cal_ch_yaw, cal_ch_locked
    )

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
            theta_loc_g[m] = th_m
            L_loc_g[m] = L_m
            obs_local_node[m] = nok_m

    # 4. Forward & Backward Markov-Chain Information Filters on (theta_loc_g, L_loc_g)
    Q_base = _build_q_steps(win_active)
    mu_f, L_f, mu_fp, L_fp, mu_b, L_b, mu_bp, L_bp = _run_fb_passes(Q_base, theta_loc_g, L_loc_g, win_active)

    # Relative-to-parent disjoint past-vs-future slip test with body-median blame attribution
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
    for k in range(9):
        if k in (7, 8) and not cal_arm_ok[k - 7]:
            continue
        obs_k = np.where(obs_local_node[:, k])[0]

        if len(obs_k) >= 12:
            th_k_deg = wrap_deg(theta_loc_g[:, k] * RAD2DEG)
            # Require coherent high-precision quality across the plateau (mean r >= 0.85, sigma_loc <= 4.5 deg)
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
                    # Require sustained >= 3.0s plateau (7+ windows in +-2.5s) where median excursion >= 5.0 deg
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

    # Deduplicate bump_events to peak per episode
    dedup_bumps: list[dict[str, Any]] = []
    for k in range(9):
        bk = [b for b in bump_events if b["tracker_idx"] == k]
        bk.sort(key=lambda x: -abs(x["excursion_deg"]))
        kept_t: list[float] = []
        for b in bk:
            if all(abs(b["t_s"] - kt) > 8.0 for kt in kept_t):
                kept_t.append(b["t_s"])
                dedup_bumps.append(b)
    # Relax Q inside detected bump windows so RTS smoother captures the temporary excursion too
    for b in dedup_bumps:
        idx_b = int(np.argmin(np.abs(t_g - b["t_s"])))
        w_b = max(1, int(round(4.0 / step_s)))
        j0 = max(0, idx_b - w_b)
        j1 = min(max(0, M - 2), idx_b + w_b)
        if j1 >= j0:
            Q_adapt[j0:j1 + 1, b["tracker_idx"], b["tracker_idx"]] += ((max(abs(b["excursion_deg"]), 6.0) * DEG2RAD) ** 2) / max(1, (j1 - j0 + 1))

    if slip_events or dedup_bumps:
        mu_f2, L_f2, _, _, _, _, mu_bp2, L_bp2 = _run_fb_passes(Q_adapt, theta_loc_g, L_loc_g, win_active)
    else:
        mu_f2, L_f2, mu_bp2, L_bp2 = mu_f, L_f, mu_bp, L_bp

    # Smooth MAP fusion: product of forward posterior(0..m) and backward predictive(m+1..M-1)
    theta_smooth, sigma_smooth_deg = _fuse_fb_smooth(mu_f2, L_f2, mu_bp2, L_bp2)

    # Honest Observability Classification
    obs_state = np.full((M, 9), "UNOBSERVABLE", dtype=object)
    for k in range(9):
        obs_idx = np.where(obs_local_node[:, k])[0]
        if len(obs_idx) == 0:
            continue
        for m in range(M):
            if obs_local_node[m, k]:
                obs_state[m, k] = "OBSERVED"
            else:
                d_sec = float(np.min(np.abs(t_g[obs_idx] - t_g[m])))
                if d_sec <= 10.0 and sigma_smooth_deg[m, k] <= 6.0 and sit_frac_g[m] < 0.45 and lie_frac_g[m] < 0.25 and kneel_frac_g[m] < 0.45:
                    obs_state[m, k] = "BRIDGED"
                else:
                    obs_state[m, k] = "UNOBSERVABLE"

    # 5. Interpolate theta_smooth to full rate & compute drift-corrected r_edge & r_node
    th_unw = np.unwrap(theta_smooth, axis=0)
    th_full = wrap_rad(np.column_stack([np.interp(t, t_g, th_unw[:, k]) for k in range(9)]))

    r_edge_raw = np.zeros((n, 10), dtype=np.float64)
    r_edge_corr = np.zeros((n, 10), dtype=np.float64)
    for e, p, c, _ in EDGES:
        r_edge_raw[:, e] = np.linalg.norm(ap_all[:, e] - ac_all[:, e], axis=-1)
        ap_c = np.einsum("nij,nj->ni", rot_y_mat(th_full[:, p]), ap_all[:, e])
        ac_c = np.einsum("nij,nj->ni", rot_y_mat(th_full[:, c]), ac_all[:, e])
        if cal_edge_locked[e]:
            ac_c = np.einsum("ij,nj->ni", rot_y_mat(-cal_edge_yaw[e]), ac_c)
        r_edge_corr[:, e] = np.linalg.norm(ap_c - ac_c, axis=-1)

    r_edge_raw[:, 9] = np.linalg.norm(prep["ah_f"] - ac_ch_all, axis=-1)
    ac_ch_c = np.einsum("nij,nj->ni", rot_y_mat(th_full[:, 2]), ac_ch_all)
    r_edge_corr[:, 9] = np.linalg.norm(prep["ah_f"] - ac_ch_c, axis=-1)

    r_node_raw = solve_sparse_node_faults(r_edge_raw)
    r_node_corr = solve_sparse_node_faults(r_edge_corr)

    spine = compute_smooth_spine_metrics(
        prep["r_hmd_zp4"],
        prep["r_zp4"],
        ph=prep["ph"],
        t_s=prep["t"],
        bo=prep.get("bone_offsets"),
        mode_6t=bool(prep.get("mode_6t", False)),
    )
    wc_roll, wc_pitch, wc_yaw = relative_rpy_deg(prep["r_zp4"][:, 1], prep["r_zp4"][:, 2])
    hw_roll, hw_pitch, hw_yaw = relative_rpy_deg(prep["r_zp4"][:, 0], prep["r_zp4"][:, 1])
    hc_roll, hc_pitch, hc_yaw = relative_rpy_deg(prep["r_zp4"][:, 0], prep["r_zp4"][:, 2])

    return {
        "t_g": t_g,
        "t_abs_g": prep["t_abs"][0] + t_g,
        "theta_loc_deg": wrap_deg(theta_loc_g * RAD2DEG),
        "theta_loc_rad": theta_loc_g,
        "L_loc": L_loc_g,
        "Q_adapt": Q_adapt,
        "cal_arm_ok": cal_arm_ok,
        "theta_fwd_deg": wrap_deg(mu_f2 * RAD2DEG),
        "theta_bwd_deg": wrap_deg(mu_b * RAD2DEG),
        "theta_fwd_pred_deg": wrap_deg(mu_fp * RAD2DEG),
        "theta_bwd_pred_deg": wrap_deg(mu_bp * RAD2DEG),
        "theta_smooth_deg": wrap_deg(theta_smooth * RAD2DEG),
        "sigma_smooth_deg": sigma_smooth_deg,
        "delta_fb_deg": delta_fb_deg,
        "z_fb": z_fb,
        "slip_events": sorted(slip_events, key=lambda x: x["t_s"]),
        "bump_events": sorted(dedup_bumps, key=lambda x: x["t_s"]),
        "obs_local": obs_local_node,
        "obs_state": obs_state,
        "win_active": win_active,
        "up_frac_g": up_frac_g,
        "sit_frac_g": sit_frac_g,
        "kneel_frac_g": kneel_frac_g,
        "lie_frac_g": lie_frac_g,
        "ac_rms_g": ac_rms_g,
        "d_net_deg_g": d_net_g * RAD2DEG,
        "inf_e_g": inf_e_g,
        "r_e_g": r_e_g,
        "d_ch_deg_g": d_ch_g * RAD2DEG,
        "inf_ch_g": inf_ch_g,
        "cal_edge_yaw_deg": cal_edge_yaw * RAD2DEG,
        "cal_edge_locked": cal_edge_locked,
        "u_full": u_full,
        "u_fwd": u_fwd,
        "u_bwd": u_bwd,
        "u_eigs": u_eigs,
        "strap_shift_cm": strap_shift_cm,
        "r_edge_raw": r_edge_raw,
        "r_edge_corr": r_edge_corr,
        "r_node_raw": r_node_raw,
        "r_node_corr": r_node_corr,
        "spine": spine,
        "rel_wc_rpy": (wc_roll, wc_pitch, wc_yaw),
        "rel_hw_rpy": (hw_roll, hw_pitch, hw_yaw),
        "rel_hc_rpy": (hc_roll, hc_pitch, hc_yaw),
        "posture": post,
    }


def summarize_reconstruction(prep: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """Build compact summary statistics suitable for JSON reports & console inspection."""
    obs_state = rec["obs_state"]
    M = len(rec["t_g"])
    obs_pct = [float(100.0 * np.mean(obs_state[:, k] != "UNOBSERVABLE")) for k in range(9)]
    th_s = rec["theta_smooth_deg"]
    sig = rec["sigma_smooth_deg"]

    end_est = np.zeros(9, dtype=np.float64)
    end_sig = np.zeros(9, dtype=np.float64)
    end_valid = np.zeros(9, dtype=bool)
    for k in range(9):
        ok = np.where(obs_state[:, k] != "UNOBSERVABLE")[0]
        if len(ok) > 0:
            i_last = ok[-1]
            ok_tail = ok[rec["t_g"][ok] >= rec["t_g"][i_last] - 3.0]
            ang = th_s[ok_tail, k] * DEG2RAD
            end_est[k] = float(wrap_deg(np.degrees(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))))
            end_sig[k] = float(np.mean(sig[ok_tail, k]))
            end_valid[k] = True

    sp = rec["spine"]
    act_mask = sp["w_sm"] > 0.05
    c_lean_pct = float(100.0 * np.mean(sp["w_c"][act_mask] > 0.5)) if np.any(act_mask) else 0.0
    max_fb = np.max(np.abs(rec["delta_fb_deg"]), axis=0)
    max_zfb = np.max(rec["z_fb"], axis=0)
    p99_rnode = np.percentile(rec["r_node_corr"], 99, axis=0)
    return {
        "rec_id": prep["rec_id"],
        "t0_abs": float(prep["t_abs"][0]),
        "t1_abs": float(prep["t_abs"][-1]),
        "dur_s": float(prep["t"][-1]),
        "fs_hz": float(prep["fs_hz"]),
        "n_grid": int(M),
        "obs_pct_per_tracker": {SHORT_NAMES[k]: round(obs_pct[k], 1) for k in range(9)},
        "end_est_deg": {SHORT_NAMES[k]: round(float(end_est[k]), 2) if end_valid[k] else None for k in range(9)},
        "end_sigma_deg": {SHORT_NAMES[k]: round(float(end_sig[k]), 2) for k in range(9)},
        "max_fb_disc_deg": {SHORT_NAMES[k]: round(float(max_fb[k]), 2) for k in range(9)},
        "max_z_fb": {SHORT_NAMES[k]: round(float(max_zfb[k]), 2) for k in range(9)},
        "strap_shift_cm": {EDGES[e][3]: round(float(rec["strap_shift_cm"][e]), 2) for e in range(9)},
        "p99_rnode_mps2": {SHORT_NAMES[k]: round(float(p99_rnode[k]), 3) for k in range(9)},
        "spine_m2c": {
            "model": "M2c_3D_Cosserat",
            "mode_6t": bool(sp.get("mode_6t", False)),
            "max_bone_stretch_mm": round(float(sp["max_bone_err_mm"]), 6),
            "active_frac_pct": round(float(100.0 * np.mean(act_mask)), 1),
            "c_lean_frac_pct": round(c_lean_pct, 1),
            "min_floor_gain": round(float(np.min(sp["floor_gain"])), 3),
            "p95_ebend_rad2_m": round(float(np.percentile(sp["E_bend"], 95)), 3),
            "max_delta_deg": {
                "neck": round(float(np.max(sp["d_nk_deg"])), 2),
                "upperChest": round(float(np.max(sp["d_uc_deg"])), 2),
                "chest": round(float(np.max(sp["d_ch_deg"])), 2),
                "waist": round(float(np.max(sp["d_wa_deg"])), 2),
            },
        },
        "n_slip_events": len(rec["slip_events"]),
        "slip_events": rec["slip_events"],
        "n_bump_events": len(rec["bump_events"]),
        "bump_events": rec["bump_events"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-Causal Forward-Backward Forensic Strap & Drift X-Ray Analyzer")
    ap.add_argument("slimebin", help="Path to .slimebin recording")
    ap.add_argument("--t0", type=float, default=None, help="Start timestamp (s)")
    ap.add_argument("--t1", type=float, default=None, help="End timestamp (s)")
    ap.add_argument("--no-anchor-start", action="store_true", help="Do not assume theta(0)=0")
    ap.add_argument("--no-cal-debias", action="store_true", help="Disable baseline calEdgeYaw debiasing")
    ap.add_argument("--json-out", type=str, default=None, help="Optional path to save summary JSON")
    args = ap.parse_args()

    prep = prepare_recording_data(args.slimebin, t0=args.t0, t1=args.t1)
    rec = reconstruct_span(
        prep,
        anchor_start=not args.no_anchor_start,
        use_cal_debias=not args.no_cal_debias,
    )
    summary = summarize_reconstruction(prep, rec)
    print(json.dumps(summary, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
