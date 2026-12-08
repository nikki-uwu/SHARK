"""Permanent 120 Hz CMU MoCap Software-in-the-Loop (SIL) Regression Gate.

Promotes the curated glitch-free 27-clip 120 Hz CMU MoCap SIL verification suite
into a permanent, self-contained CLI gate using only permanent repository
assets (`data/cmu_mocap/` and `tools/sim_physical_imu.py`).

Evaluates any candidate orientation filter across paired 120 Hz regimes:
  - Regime A      : Pure rigid ideal trackers (exact SO(3) + rigid transport, t=0)
  - Regime A_warm : Pure rigid ideal with warmup mute extended to t >= 0.90 s
  - Regime A_rc   : Pure rigid ideal with mid-motion reset_counter toggle (0 -> 1)
  - Regime B      : Realistic hardware (0.08 m/s^2 noise, 0.5-1.2 deg VQF tilt leak,
                    5-8 ms pairwise packet skew + 4% 1-tick ZOH, 2 cm strap mismatch)
  - Regime B_warm : Realistic hardware evaluated after t >= 0.90 s warmup mute
  - Regime B_rc   : Realistic hardware with mid-motion reset_counter toggle (0 -> 1)
  - Regime C      : Paired hardware + 6-10 Hz soft-tissue wobble ODE
  - Regime C_warm : Paired hardware + wobble evaluated after t >= 0.90 s warmup mute

Pure ASCII. Keeps RSS well below 4 GB via per-clip streaming + gc.collect().
"""
from __future__ import annotations

import os

# Keep BLAS/SciPy/Torch single-threaded per worker process so ProcessPoolExecutor scales cleanly.
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import gc
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation as Rot

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
DEFAULT_CMU_DATA_DIR = PROJ_ROOT / "data" / "cmu_mocap" / "data"
DEFAULT_CMU_INDEX_TXT = PROJ_ROOT / "data" / "cmu_mocap" / "cmu-mocap-index-text.txt"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from sim_physical_imu import (  # noqa: E402
    CMU_TO_METERS,
    HardwareCorruptionConfig,
    SENSOR_OFFSETS_BODY,
    _align_quat_hemisphere,
    _diff2_central,
    compute_body_omega_and_alpha_highrate,
    corrupt_imu_stream,
    extract_cmu_segments,
    mesh_accel_transport,
    parse_bvh_raw,
)

SHORT_NAMES: tuple[str, ...] = (
    "HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA"
)

EDGES: tuple[tuple[int, int, int, str], ...] = (
    (0, 0, 1, "HIP->WAIST"),
    (1, 1, 2, "WAIST->CHEST"),
    (2, 0, 3, "HIP->L_TH"),
    (3, 0, 4, "HIP->R_TH"),
    (4, 3, 5, "L_TH->L_SH"),
    (5, 4, 6, "R_TH->R_SH"),
    (6, 2, 7, "CH->L_UA"),
    (7, 2, 8, "CH->R_UA"),
    (8, 0, 2, "HIP->CHEST"),
)

# Max single-frame BVH angular step threshold (30.0 rad/s = 1718.87 deg/s -> 1719.0 deg/s).
MAX_CLEAN_STEP_DPS = 1719.0

# Curated 27 glitch-free (<= 30 rad/s) 120 Hz CMU MoCap clips.
# Tuple format: (category, relative_bvh_path, deterministic_seed_idx, description)
CLEAN_27_MANIFEST: tuple[tuple[str, str, int, str], ...] = (
    # 1. Fast Dances (2)
    ("dance", "060/60_12.bvh", 3, "salsa dance"),
    ("dance", "085/85_10.bvh", 4, "EndofBreakDance"),
    # 2. Martial Arts / Fast Kicks / Punches (5)
    ("martial", "135/135_04.bvh", 10, "Front Kick"),
    ("martial", "144/144_05.bvh", 12, "Front_Kicking"),
    ("martial", "144/144_13.bvh", 13, "Left_Punch_Sequence001"),
    ("martial", "144/144_20.bvh", 14, "Punch_Sequence"),
    ("martial", "143/143_24.bvh", 17, "Kicking"),
    # 3. Jumps / Sprints / Turns (7)
    ("jump_sprint", "118/118_01.bvh", 18, "Jump"),
    ("jump_sprint", "118/118_05.bvh", 19, "Jump"),
    ("jump_sprint", "118/118_10.bvh", 20, "Jump"),
    ("jump_sprint", "102/102_26.bvh", 22, "DefensiveMoveZigZag"),
    ("jump_sprint", "104/104_13.bvh", 23, "StumbleWalk"),
    ("jump_sprint", "139/139_12.bvh", 24, "Run in Circles"),
    ("jump_sprint", "143/143_04.bvh", 25, "Run Figure 8"),
    # 4. Falls / Acrobatics (4)
    ("fall_acro", "085/85_07.bvh", 29, "KickFlipStumble"),
    ("fall_acro", "085/85_15.bvh", 30, "90TwistsFall"),
    ("fall_acro", "090/90_18.bvh", 36, "RugPullFall"),
    ("fall_acro", "127/127_23.bvh", 37, "Run Dive Over Roll Run"),
    # 5. Walks / Sits / Baseline Controls (9)
    ("walk_sit", "007/07_01.bvh", 38, "walk"),
    ("walk_sit", "007/07_06.bvh", 39, "walk"),
    ("walk_sit", "008/08_02.bvh", 40, "walk"),
    ("walk_sit", "104/104_02.bvh", 41, "neutral Male walk, exact footfalls"),
    ("walk_sit", "142/142_01.bvh", 42, "Childish"),
    ("walk_sit", "013/13_01.bvh", 43, "sit on high stool, stand up"),
    ("walk_sit", "013/13_04.bvh", 44, "sit on stepstool, chin in hand"),
    ("walk_sit", "013/13_29.bvh", 45, "jumping jacks, side twists, bend over, squats"),
    ("walk_sit", "143/143_18.bvh", 46, "Sit Down And Get Up"),
)

# 8 flagship glitch-free athletic clips from CLEAN_27_MANIFEST for fast --quick check (< 15 s):
#   127_23 (Run Dive Over Roll Run), 139_12 (Run in Circles), 104_13 (StumbleWalk),
#   143_24 (Kicking), 85_10 (EndofBreakDance), 60_12 (salsa dance),
#   135_04 (Front Kick), 85_07 (KickFlipStumble).
QUICK_STEMS: tuple[str, ...] = (
    "127_23",
    "139_12",
    "104_13",
    "143_24",
    "85_10",
    "60_12",
    "135_04",
    "85_07",
)

REGIME_KEYS: tuple[str, ...] = (
    "A", "A_warm", "A_rc", "B", "B_warm", "B_rc", "C", "C_warm"
)

# Regression gate thresholds per regime (apply uniformly to --quick and --full).
GATE_LIMITS: dict[str, dict[str, float]] = {
    "A": {
        "min_exact_pct": 98.5,
        "max_gt1p5_pct": 0.30,
        "max_rmse_deg": 0.15,
        "max_worst_deg": 7.0,
        "max_lag_ms": 1.0,
        "max_tail_deg": 2.0,
        "max_stretch_mm": 1e-4,
    },
    "A_warm": {
        "min_exact_pct": 98.5,
        "max_gt1p5_pct": 0.30,
        "max_rmse_deg": 0.15,
        "max_worst_deg": 7.0,
        "max_lag_ms": 1.0,
        "max_tail_deg": 2.0,
        "max_stretch_mm": 1e-4,
    },
    "A_rc": {
        "min_exact_pct": 98.5,
        "max_gt1p5_pct": 0.30,
        "max_rmse_deg": 0.15,
        "max_worst_deg": 7.0,
        "max_lag_ms": 1.0,
        "max_tail_deg": 2.0,
        "max_rc_deg": 3.5,
        "max_stretch_mm": 1e-4,
    },
    "B": {
        "min_exact_pct": 97.5,
        "max_gt1p5_pct": 0.50,
        "max_rmse_deg": 0.25,
        "max_worst_deg": 12.0,
        "max_lag_ms": 1.0,
        "max_tail_deg": 2.0,
        "max_stretch_mm": 1e-4,
    },
    "B_warm": {
        "min_exact_pct": 97.5,
        "max_gt1p5_pct": 0.50,
        "max_rmse_deg": 0.25,
        "max_worst_deg": 12.0,
        "max_lag_ms": 1.0,
        "max_tail_deg": 2.0,
        "max_stretch_mm": 1e-4,
    },
    "B_rc": {
        "min_exact_pct": 97.5,
        "max_gt1p5_pct": 0.50,
        "max_rmse_deg": 0.25,
        "max_worst_deg": 12.0,
        "max_lag_ms": 1.0,
        "max_tail_deg": 2.0,
        "max_rc_deg": 8.0,
        "max_stretch_mm": 1e-4,
    },
    "C": {
        "min_exact_pct": 97.0,
        "max_gt1p5_pct": 0.75,
        "max_rmse_deg": 0.35,
        "max_worst_deg": 15.0,
        "max_lag_ms": 1.0,
        "max_tail_deg": 2.0,
        "max_stretch_mm": 1e-4,
    },
    "C_warm": {
        "min_exact_pct": 97.0,
        "max_gt1p5_pct": 0.75,
        "max_rmse_deg": 0.35,
        "max_worst_deg": 15.0,
        "max_lag_ms": 1.0,
        "max_tail_deg": 2.0,
        "max_stretch_mm": 1e-4,
    },
}


# ---------------------------------------------------------------------------
# Self-Contained SO(3) Math & Strict Zero-Stretch FK Verification
# ---------------------------------------------------------------------------

def project_so3(M: np.ndarray) -> np.ndarray:
    """Project arbitrary (..., 3, 3) matrices onto nearest proper SO(3) rotations."""
    u, _, vt = np.linalg.svd(M)
    r_mat = u @ vt
    det = np.linalg.det(r_mat)
    neg = det < 0.0
    if np.any(neg):
        u_fix = u.copy()
        u_fix[neg, :, -1] *= -1.0
        r_mat = u_fix @ vt
    return r_mat


def geodesic_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Geodesic angle (deg) between SO(3) matrices Ra and Rb."""
    tr = np.sum(Ra * Rb, axis=(-2, -1))
    return np.degrees(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0)))


def so3_log_vec(R_mat: np.ndarray) -> np.ndarray:
    """Vectorized SO(3) logarithm (..., 3, 3) -> rotation vector (..., 3) in radians."""
    tr = np.clip(0.5 * (R_mat[..., 0, 0] + R_mat[..., 1, 1] + R_mat[..., 2, 2] - 1.0), -1.0, 1.0)
    th = np.arccos(tr)
    skew = np.stack([
        R_mat[..., 2, 1] - R_mat[..., 1, 2],
        R_mat[..., 0, 2] - R_mat[..., 2, 0],
        R_mat[..., 1, 0] - R_mat[..., 0, 1],
    ], axis=-1)
    sin_th = np.sin(th)
    scale = np.where(th > 1e-4, th / np.maximum(2.0 * sin_th, 1e-9), 0.5)
    out = skew * scale[..., None]
    near_pi = th > (np.pi - 1e-2)
    if np.any(near_pi):
        for idx in np.argwhere(near_pi):
            m_i = R_mat[tuple(idx)]
            vals, vecs = np.linalg.eigh(0.5 * (m_i + m_i.T))
            ax = vecs[:, int(np.argmax(vals))]
            if float(np.dot(ax, skew[tuple(idx)])) < 0.0:
                ax = -ax
            out[tuple(idx)] = ax * th[tuple(idx)]
    return out


def check_so3_orthogonality(R_mat: np.ndarray) -> tuple[float, float]:
    """Return (max_ortho_err, max_det_err) over arbitrary (..., 3, 3) rotation tensor."""
    rf = R_mat.reshape(-1, 3, 3)
    rtr = np.einsum("fji,fjk->fik", rf, rf)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3, dtype=np.float64)[None, :, :])))
    dets = np.linalg.det(rf)
    det_err = float(np.max(np.abs(dets - 1.0)))
    return ortho_err, det_err


def tracker_local_offsets(bo: dict[str, float], u_dict: dict[int, np.ndarray]) -> list[np.ndarray]:
    """Return physical IMU local offsets relative to each segment's proximal head joint."""
    l_ch = bo["chestLength"]
    l_hi = bo["hipLength"]
    wh = 0.5 * bo["hipsWidth"]
    u1, u2, u3 = u_dict[1], u_dict[2], u_dict[3]
    u4, u5, u6, u7 = u_dict[4], u_dict[5], u_dict[6], u_dict[7]
    hip_loc = 0.5 * (
        np.array([-wh - u2[0], -l_hi - u2[1], -u2[2]])
        + np.array([+wh - u3[0], -l_hi - u3[1], -u3[2]])
    )
    return [
        hip_loc,
        -u1[:3],
        np.array([-u1[3], -l_ch - u1[4], -u1[5]]),
        -u2[3:],
        -u3[3:],
        -u4[3:],
        -u5[3:],
        -u6[3:],
        -u7[3:],
    ]


def compute_strict_fk_stretch_mm(
    ph: np.ndarray,
    rh: np.ndarray,
    r_bone: np.ndarray,
    bo: dict[str, float],
) -> float:
    """Verify exact 20-bone rigid FK skeleton lengths and return max stretch in mm."""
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
    l_foot = bo["footLength"]

    j_head = ph
    j_c7 = j_head + np.einsum("fij,j->fi", rh, [0.0, 0.0, l_head])
    j_uch_h = j_c7 + np.einsum("fij,j->fi", rh, [0.0, -l_neck, 0.0])
    j_ch_h = j_uch_h + np.einsum("fij,j->fi", r_bone[:, 2], [0.0, -l_uch, 0.0])
    j_wai_h = j_ch_h + np.einsum("fij,j->fi", r_bone[:, 2], [0.0, -l_ch, 0.0])
    j_hip_h = j_wai_h + np.einsum("fij,j->fi", r_bone[:, 1], [0.0, -l_wa, 0.0])
    j_hip_t = j_hip_h + np.einsum("fij,j->fi", r_bone[:, 0], [0.0, -l_hi, 0.0])

    j_lhip = j_hip_t + np.einsum("fij,j->fi", r_bone[:, 0], [-wh, 0.0, 0.0])
    j_rhip = j_hip_t + np.einsum("fij,j->fi", r_bone[:, 0], [+wh, 0.0, 0.0])
    j_lk = j_lhip + np.einsum("fij,j->fi", r_bone[:, 3], [0.0, -l_ul, 0.0])
    j_rk = j_rhip + np.einsum("fij,j->fi", r_bone[:, 4], [0.0, -l_ul, 0.0])
    j_la = j_lk + np.einsum("fij,j->fi", r_bone[:, 5], [0.0, -l_ll, 0.0])
    j_ra = j_rk + np.einsum("fij,j->fi", r_bone[:, 6], [0.0, -l_ll, 0.0])
    j_lf = j_la + np.einsum("fij,j->fi", r_bone[:, 5], [0.0, 0.0, -l_foot])
    j_rf = j_ra + np.einsum("fij,j->fi", r_bone[:, 6], [0.0, 0.0, -l_foot])

    j_lsh = j_uch_h + np.einsum("fij,j->fi", r_bone[:, 2], [-ws, -sd, 0.0])
    j_rsh = j_uch_h + np.einsum("fij,j->fi", r_bone[:, 2], [+ws, -sd, 0.0])
    j_lel = j_lsh + np.einsum("fij,j->fi", r_bone[:, 7], [0.0, -l_ua, 0.0])
    j_rel = j_rsh + np.einsum("fij,j->fi", r_bone[:, 8], [0.0, -l_ua, 0.0])
    j_lwr = j_lel + np.einsum("fij,j->fi", r_bone[:, 7], [0.0, -l_la, 0.0])
    j_rwr = j_rel + np.einsum("fij,j->fi", r_bone[:, 8], [0.0, -l_la, 0.0])

    bones = (
        (j_head, j_c7, l_head),
        (j_c7, j_uch_h, l_neck),
        (j_uch_h, j_ch_h, l_uch),
        (j_ch_h, j_wai_h, l_ch),
        (j_wai_h, j_hip_h, l_wa),
        (j_hip_h, j_hip_t, l_hi),
        (j_hip_t, j_lhip, wh),
        (j_hip_t, j_rhip, wh),
        (j_lhip, j_lk, l_ul),
        (j_rhip, j_rk, l_ul),
        (j_lk, j_la, l_ll),
        (j_rk, j_ra, l_ll),
        (j_la, j_lf, l_foot),
        (j_ra, j_rf, l_foot),
        (j_uch_h, j_lsh, float(np.hypot(ws, sd))),
        (j_uch_h, j_rsh, float(np.hypot(ws, sd))),
        (j_lsh, j_lel, l_ua),
        (j_rsh, j_rel, l_ua),
        (j_lel, j_lwr, l_la),
        (j_rel, j_rwr, l_la),
    )
    max_err_mm = 0.0
    for p0, p1, exp_len in bones:
        lens = np.linalg.norm(p1 - p0, axis=-1)
        max_err_mm = max(max_err_mm, float(np.max(np.abs(lens - exp_len)) * 1000.0))
    return max_err_mm


def subsample_lag_ms(t: np.ndarray, R_est: np.ndarray, R_ref: np.ndarray) -> float:
    """Sub-sample parabolic cross-correlation lag (ms) between omega_est and omega_ref."""
    ang = geodesic_deg(R_est, R_ref)
    if float(np.max(ang)) < 0.05:
        return 0.0
    dt = np.maximum(np.diff(t), 1e-4)
    dt_med = float(np.median(dt))
    om_e = geodesic_deg(R_est[1:], R_est[:-1]) / dt[:, None]
    om_m = geodesic_deg(R_ref[1:], R_ref[:-1]) / dt[:, None]
    s_e = om_e[:, :7].mean(axis=1)
    s_m = om_m[:, :7].mean(axis=1)
    s_e = s_e - np.mean(s_e)
    s_m = s_m - np.mean(s_m)
    if float(np.std(s_e)) < 1e-6 or float(np.std(s_m)) < 1e-6:
        return 0.0
    shifts = list(range(-8, 9))
    ccs = []
    for sh in shifts:
        if sh < 0:
            cc = float(np.dot(s_e[:sh], s_m[-sh:])) / max(len(s_e) + sh, 1)
        elif sh > 0:
            cc = float(np.dot(s_e[sh:], s_m[:-sh])) / max(len(s_e) - sh, 1)
        else:
            cc = float(np.dot(s_e, s_m)) / max(len(s_e), 1)
        ccs.append(cc)
    ib = int(np.argmax(ccs))
    sh_best = float(shifts[ib])
    if 0 < ib < len(ccs) - 1:
        y0, y1, y2 = ccs[ib - 1], ccs[ib], ccs[ib + 1]
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den))
            sh_best += delta
    return float(sh_best * dt_med * 1000.0)


def clone_window(win: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy a filter input window dict safely."""
    out: dict[str, Any] = {}
    for k, v in win.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif isinstance(v, dict):
            sub: dict[Any, Any] = {}
            for sk, sv in v.items():
                sub[sk] = sv.copy() if isinstance(sv, np.ndarray) else sv
            out[k] = sub
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# 120 Hz CMU BVH Clip Conditioning & Hardware Simulation
# ---------------------------------------------------------------------------

def load_cmu_descriptions(index_path: Path) -> dict[str, str]:
    """Load optional human-readable CMU clip descriptions from cmu-mocap-index-text.txt."""
    desc: dict[str, str] = {}
    if index_path.is_file():
        for ln in index_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.strip().split("\t", 1)
            if len(parts) == 2 and "_" in parts[0]:
                desc[parts[0].strip()] = parts[1].strip()
    return desc


def _smooth_rotations_quat(R_arr: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Apply zero-phase LPF smoothly to hemisphere-aligned unit quaternions."""
    n_nodes = R_arr.shape[1]
    out = np.empty_like(R_arr, dtype=np.float64)
    for k in range(n_nodes):
        qk = _align_quat_hemisphere(Rot.from_matrix(R_arr[:, k]).as_quat())
        qf = sosfiltfilt(sos, qk, axis=0)
        qf /= np.maximum(np.linalg.norm(qf, axis=-1, keepdims=True), 1e-12)
        out[:, k] = project_so3(Rot.from_quat(qf).as_matrix())
    return out


def prepare_clean_120hz_clip(bvh_path: Path, lp_bvh_hz: float = 16.0) -> dict[str, Any]:
    """Load 120 Hz CMU BVH, assert <= 30 rad/s clean steps, condition kinematics."""
    if not bvh_path.is_file():
        raise FileNotFoundError(f"CMU BVH clip not found: {bvh_path}")

    joints, arr, ft = parse_bvh_raw(bvh_path)
    seg = extract_cmu_segments(joints, arr, ft, drop_frame0=True)
    dt = float(seg["dt"])
    fs_hz = 1.0 / dt

    trim = 15
    sl = slice(trim, -trim)
    raw_R_trim = seg["seg_R"][sl]
    dR_raw = np.einsum("tnji,tnjk->tnik", raw_R_trim[:-1], raw_R_trim[1:])
    tr_raw = np.clip((np.trace(dR_raw, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    w_raw_step_dps = np.degrees(np.arccos(tr_raw)) / dt
    raw_max_idx = np.unravel_index(np.argmax(w_raw_step_dps), w_raw_step_dps.shape)
    raw_max_step_dps = float(w_raw_step_dps[raw_max_idx])
    raw_max_step_node = SHORT_NAMES[int(raw_max_idx[1])]
    n_glitch_1719 = int(np.sum(np.max(w_raw_step_dps, axis=1) > MAX_CLEAN_STEP_DPS))
    if n_glitch_1719 > 0:
        raise ValueError(
            f"Clip {bvh_path.name} failed <=30 rad/s hygiene check: "
            f"{n_glitch_1719} glitch frames (max {raw_max_step_dps:.1f} deg/s on {raw_max_step_node})"
        )

    sos = butter(4, lp_bvh_hz, btype="low", fs=fs_hz, output="sos")
    seg_p = sosfiltfilt(sos, seg["seg_p"], axis=0)
    nat_p = sosfiltfilt(sos, seg["nat_p"], axis=0)
    seg_R = _smooth_rotations_quat(seg["seg_R"], sos)
    nat_R = _smooth_rotations_quat(seg["nat_R"], sos)

    a_joint_w = _diff2_central(seg_p, dt)
    a_joint_b = np.einsum("tnji,tnj->tni", seg_R, a_joint_w)
    w_body, alpha_body = compute_body_omega_and_alpha_highrate(seg_R, dt, lp_cutoff_hz=None)

    seg_p = seg_p[sl]
    nat_p = nat_p[sl]
    seg_R = seg_R[sl]
    nat_R = nat_R[sl]
    a_joint_b = a_joint_b[sl]
    w_body = w_body[sl]
    alpha_body = alpha_body[sl]

    n = len(seg_R)
    t = np.arange(n, dtype=np.float64) * dt
    q_seg = Rot.from_matrix(seg_R.reshape(-1, 3, 3)).as_quat().reshape(n, 9, 4).astype(np.float32)
    q_nat = Rot.from_matrix(nat_R.reshape(-1, 3, 3)).as_quat().reshape(n, 3, 4).astype(np.float32)
    v_nat = np.concatenate([nat_p.astype(np.float32), q_nat], axis=-1)

    jmap = {j["name"]: j for j in joints}
    l_ch = float(np.linalg.norm(jmap["Neck1"]["offset"] * CMU_TO_METERS))
    l_nk = float(np.linalg.norm(jmap["Head"]["offset"] * CMU_TO_METERS))
    bo = {
        "headShift": 0.0,
        "neckLength": l_nk,
        "upperChestLength": 0.5 * l_ch,
        "chestLength": 0.5 * l_ch,
        "waistLength": float(np.linalg.norm(jmap["Spine"]["offset"] * CMU_TO_METERS)),
        "hipLength": 0.05,
        "hipsWidth": 0.26,
        "shouldersWidth": 0.35,
        "shouldersDistance": 0.05,
        "upperLegLength": float(seg["bone_len"][3]),
        "lowerLegLength": float(seg["bone_len"][5]),
        "upperArmLength": float(seg["bone_len"][7]),
        "lowerArmLength": 0.20,
        "footLength": 0.10,
    }

    p_sens_nom = seg_p + np.einsum("tnij,nj->tni", seg_R, SENSOR_OFFSETS_BODY)
    u_exact: dict[int, np.ndarray] = {}
    for ei, p, c, _ in EDGES:
        jp = np.einsum("fji,fj->fi", seg_R[:, p], seg_p[:, c] - p_sens_nom[:, p])
        jc = np.einsum("fji,fj->fi", seg_R[:, c], seg_p[:, c] - p_sens_nom[:, c])
        u_exact[ei] = np.concatenate([np.median(jp, axis=0), np.median(jc, axis=0)])

    _, aw_clean_64 = mesh_accel_transport(seg_R, a_joint_b, w_body, alpha_body, SENSOR_OFFSETS_BODY)

    kin = {
        "R": seg_R,
        "q": q_seg,
        "v": v_nat,
        "v_acc": np.zeros((n, 3, 3), dtype=np.float32),
        "a_joint_body": a_joint_b,
        "w_body": w_body,
        "alpha_body": alpha_body,
        "acc_valid": np.ones(n, dtype=bool),
        "t": t,
        "dt": dt,
        "fs_hz": fs_hz,
        "r_nom": SENSOR_OFFSETS_BODY.copy(),
        "bone_len": seg["bone_len"],
    }
    return {
        "kin": kin,
        "seg_R": seg_R,
        "nat_p": nat_p,
        "nat_R": nat_R,
        "aw_clean_64": aw_clean_64,
        "bo": bo,
        "u_exact": u_exact,
        "dt": dt,
        "t": t,
        "n": n,
        "raw_max_step_dps": raw_max_step_dps,
    }


def sample_skew_plan(
    n: int,
    dt: float,
    rng: np.random.Generator,
    max_skew_s: float = 0.008,
    zoh_prob: float = 0.04,
) -> dict[str, Any]:
    """Pre-sample paired BLE packet skew latencies (5-8 ms) and 1-tick ZOH masks."""
    tau_nodes = rng.uniform(0.0, max_skew_s, size=9)
    tau_nodes[0] = 0.0
    tau_nodes[1] = rng.uniform(0.005, max_skew_s)
    tau_hmd = float(rng.uniform(0.0, 0.004))

    zoh_mask = np.zeros((n, 9), dtype=bool)
    for k in range(9):
        i = 2
        while i < n:
            if rng.random() < zoh_prob:
                zoh_mask[i, k] = True
                i += 2
            else:
                i += 1
    return {
        "tau_nodes": tau_nodes,
        "tau_hmd": tau_hmd,
        "zoh_mask": zoh_mask,
        "dt": dt,
    }


def apply_skew_plan(
    R_in: np.ndarray,
    aw_in: np.ndarray,
    ph_in: np.ndarray,
    rh_in: np.ndarray,
    t: np.ndarray,
    plan: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply pre-sampled 5-8 ms pairwise packet skew across trackers + occasional 1-tick ZOH."""
    n = len(t)
    dt = plan["dt"]
    tau_nodes = plan["tau_nodes"]
    tau_hmd = plan["tau_hmd"]
    zoh_mask = plan["zoh_mask"]

    R_out = np.empty_like(R_in, dtype=np.float64)
    aw_out = np.empty_like(aw_in, dtype=np.float64)
    age_ms = np.zeros((n, 9), dtype=np.float64)

    for k in range(9):
        tq = np.clip(t - tau_nodes[k], t[0], t[-1])
        qk = _align_quat_hemisphere(Rot.from_matrix(R_in[:, k]).as_quat())
        q_int = CubicSpline(t, qk, axis=0, bc_type="natural")(tq)
        q_int /= np.maximum(np.linalg.norm(q_int, axis=-1, keepdims=True), 1e-12)
        R_out[:, k] = project_so3(Rot.from_quat(q_int).as_matrix())
        aw_out[:, k] = CubicSpline(t, aw_in[:, k], axis=0, bc_type="natural")(tq)
        age_ms[:, k] = tau_nodes[k] * 1000.0

    for k in range(9):
        idxs = np.where(zoh_mask[:, k])[0]
        for i in idxs:
            R_out[i, k] = R_out[i - 1, k]
            aw_out[i, k] = aw_out[i - 1, k]
            age_ms[i, k] += dt * 1000.0

    tq_h = np.clip(t - tau_hmd, t[0], t[-1])
    ph_out = CubicSpline(t, ph_in, axis=0, bc_type="natural")(tq_h)
    qh = _align_quat_hemisphere(Rot.from_matrix(rh_in).as_quat())
    qh_int = CubicSpline(t, qh, axis=0, bc_type="natural")(tq_h)
    qh_int /= np.maximum(np.linalg.norm(qh_int, axis=-1, keepdims=True), 1e-12)
    rh_out = project_so3(Rot.from_quat(qh_int).as_matrix())

    return R_out, aw_out, ph_out, rh_out, age_ms


def _make_warm_window(
    win: dict[str, Any],
    t: np.ndarray,
    mute_until_s: float = 0.835,
) -> tuple[dict[str, Any], np.ndarray]:
    """Extend warmup mute to 0.90 s via age_ms > 20 ms without altering filter code."""
    w = clone_window(win)
    m_pre = t <= mute_until_s
    w["age_ms"][m_pre, :] = 25.0
    mw_eval = t >= (mute_until_s + 0.065)
    if not np.any(mw_eval):
        mw_eval = np.ones(len(t), dtype=bool)
    return w, mw_eval


# ---------------------------------------------------------------------------
# Pluggable Target Resolution & Invariant Verification
# ---------------------------------------------------------------------------

def run_raw_target(win: dict[str, Any]) -> dict[str, Any]:
    """Reference sanity pass-through target (R_est == R_meas_causal)."""
    return {"R_est": win["R_meas_causal"].copy()}


class _FixedUDictEstimator:
    """Adapter exposing CMU exact edge levers `u_dict` to `HighDisturbanceTrackerFilter.stepDirect`."""

    __slots__ = ("_u_map",)

    def __init__(self, u_dict: dict[int, Any] | None) -> None:
        self._u_map: dict[int, tuple[float, float, float, float, float, float]] = {}
        if isinstance(u_dict, dict):
            for k, v in u_dict.items():
                arr = np.asarray(v, dtype=np.float64).ravel()
                if arr.size >= 6:
                    self._u_map[int(k)] = (
                        float(arr[0]),
                        float(arr[1]),
                        float(arr[2]),
                        float(arr[3]),
                        float(arr[4]),
                        float(arr[5]),
                    )

    def copyEdgeUForDisturbanceFilter(self, edge_idx: int, out6: Any) -> None:
        u = self._u_map.get(int(edge_idx))
        if u is None:
            for i in range(6):
                out6[i] = 0.0
            return
        for i in range(6):
            out6[i] = u[i]

    def isEdgeGreen(self, edge_idx: int) -> bool:
        return int(edge_idx) in self._u_map


def run_shark_py_hd_target(win: dict[str, Any]) -> dict[str, Any]:
    """Run pure-Python `shark_py.shark.high_disturbance_filter.HighDisturbanceTrackerFilter` directly."""
    if str(PROJ_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJ_ROOT))
    from shark_py.shark.high_disturbance_filter import HighDisturbanceTrackerFilter
    from shark_py.slimevr.math_quat import Quaternion, Vector3

    tp = np.asarray(win["tp"], dtype=np.float64)
    n = int(len(tp))
    R_meas = np.asarray(win["R_meas_causal"], dtype=np.float64)
    if n == 0:
        return {"R_est": R_meas.copy()}

    ph = np.asarray(win["ph"], dtype=np.float64)
    rh = np.asarray(win["rh"], dtype=np.float64)
    aw = np.asarray(win["aw_causal"], dtype=np.float64)
    fresh = np.asarray(win["fresh"], dtype=bool)
    age_ms = np.asarray(win["age_ms"], dtype=np.float64)
    rc_p = np.asarray(win["rc_p"], dtype=np.int32)
    mode_6t = bool(win.get("mode_6t", False))
    bo = win["bo"]

    proportions12 = (
        float(bo.get("headShift", 0.0)),
        float(bo.get("neckLength", 0.08)),
        float(bo.get("upperChestLength", 0.20)),
        float(bo.get("chestLength", 0.20)),
        float(bo.get("waistLength", 0.18)),
        float(bo.get("hipLength", 0.05)),
        float(bo.get("hipsWidth", 0.26)),
        float(bo.get("shouldersWidth", 0.35)),
        float(bo.get("shouldersDistance", 0.05)),
        float(bo.get("upperLegLength", 0.42)),
        float(bo.get("lowerLegLength", 0.51)),
        float(bo.get("upperArmLength", 0.32)),
    )
    est = _FixedUDictEstimator(win.get("u_dict"))
    flt = HighDisturbanceTrackerFilter(enabled=True)

    qh_xyzw = Rot.from_matrix(rh).as_quat()
    qm_xyzw = Rot.from_matrix(R_meas.reshape(-1, 3, 3)).as_quat().reshape(n, 9, 4)

    q_est_xyzw = np.empty((n, 9, 4), dtype=np.float64)
    q4 = [1.0, 0.0, 0.0, 0.0]
    has_sep_waist = not mode_6t
    has_arms = not mode_6t
    dt0 = float(tp[1] - tp[0]) if n > 1 else (1.0 / 120.0)

    for i in range(n):
        dt_i = dt0 if i == 0 else float(tp[i] - tp[i - 1])
        p_hmd = Vector3(float(ph[i, 0]), float(ph[i, 1]), float(ph[i, 2]))
        q_hmd = Quaternion(
            float(qh_xyzw[i, 3]),
            float(qh_xyzw[i, 0]),
            float(qh_xyzw[i, 1]),
            float(qh_xyzw[i, 2]),
        )
        q_row = qm_xyzw[i]
        q_imu9 = [
            Quaternion(
                float(q_row[k, 3]),
                float(q_row[k, 0]),
                float(q_row[k, 1]),
                float(q_row[k, 2]),
            )
            for k in range(9)
        ]
        flt.stepDirect(
            dtS=dt_i,
            pHmd=p_hmd,
            qHmd=q_hmd,
            qImu9=q_imu9,
            aWorld9x3=aw[i],
            fresh9=fresh[i],
            hmdFresh=True,
            hasSeparateWaistFlag=has_sep_waist,
            hasLeftArmFlag=has_arms,
            hasRightArmFlag=has_arms,
            trackerPositionEstimator=est,
            proportions12=proportions12,
            ageMs9=age_ms[i],
            resetCounter=int(rc_p[i]),
        )
        for k in range(9):
            flt.copyEffectiveSlotQuatWxyz(k, q4)
            q_est_xyzw[i, k, 0] = q4[1]
            q_est_xyzw[i, k, 1] = q4[2]
            q_est_xyzw[i, k, 2] = q4[3]
            q_est_xyzw[i, k, 3] = q4[0]

    R_est = Rot.from_quat(q_est_xyzw.reshape(-1, 4)).as_matrix().reshape(n, 9, 3, 3)
    return {"R_est": R_est}


def load_python_module_target(spec: str) -> tuple[str, Callable[[dict[str, Any]], Any]]:
    """Dynamically load `<path.py>:<func_name>` target without static workspace coupling."""
    if ":" not in spec:
        raise ValueError(f"Expected '<path.py>:<func_name>' target spec, got {spec!r}")
    mod_str, func_name = spec.rsplit(":", 1)
    raw_path = Path(mod_str)
    if raw_path.is_absolute():
        mod_path = raw_path
    else:
        cwd_cand = (Path.cwd() / raw_path).resolve()
        proj_cand = (PROJ_ROOT / raw_path).resolve()
        mod_path = cwd_cand if cwd_cand.is_file() else proj_cand
    if not mod_path.is_file():
        raise FileNotFoundError(f"Python target module not found: {mod_path}")

    mod_dir = str(mod_path.parent)
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)

    mod_name = f"_cmu_sil_target_{mod_path.stem}"
    spec_obj = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec_obj is None or spec_obj.loader is None:
        raise ImportError(f"Unable to construct import spec for {mod_path}")
    module = importlib.util.module_from_spec(spec_obj)
    sys.modules[mod_name] = module
    spec_obj.loader.exec_module(module)

    if not hasattr(module, func_name):
        raise AttributeError(f"Function {func_name!r} not found in {mod_path}")
    fn = getattr(module, func_name)
    if not callable(fn):
        raise TypeError(f"Target attribute {func_name!r} in {mod_path} is not callable")
    return f"{mod_path.name}:{func_name}", fn


def invoke_target_checked(
    target_fn: Callable[[dict[str, Any]], Any],
    win: dict[str, Any],
) -> dict[str, Any]:
    """Invoke target filter on a cloned window and verify finite SO(3) + zero stretch."""
    w_in = clone_window(win)
    raw_out = target_fn(w_in)
    if isinstance(raw_out, dict):
        if "R_est" not in raw_out:
            raise KeyError("Target dict output must contain 'R_est'")
        R_est = np.asarray(raw_out["R_est"], dtype=np.float64)
    else:
        R_est = np.asarray(raw_out, dtype=np.float64)

    R_meas = win["R_meas_causal"]
    if R_est.shape != R_meas.shape:
        raise ValueError(f"R_est shape mismatch: {R_est.shape} vs expected {R_meas.shape}")
    if not np.all(np.isfinite(R_est)):
        raise ValueError("Non-finite (NaN/Inf) entries in R_est")

    ortho_err, det_err = check_so3_orthogonality(R_est)
    stretch_mm = compute_strict_fk_stretch_mm(win["ph"], win["rh"], R_est, win["bo"])
    return {
        "t": win["tp"],
        "R_est": R_est,
        "R_meas": R_meas,
        "ortho_err": ortho_err,
        "det_err": det_err,
        "max_stretch_mm": stretch_mm,
    }


# ---------------------------------------------------------------------------
# Metrics Evaluation & Gate Checking
# ---------------------------------------------------------------------------

def eval_regime_metrics(
    res: dict[str, Any],
    R_bone_true: np.ndarray,
    dt: float,
    mw: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact metrics vs R_meas and vs ground-truth rigid bone R_bone_true."""
    t = res["t"]
    R_est = res["R_est"]
    R_meas = res["R_meas"]
    if mw is None:
        mw = np.ones(len(t), dtype=bool)

    ang_meas = geodesic_deg(R_est[mw], R_meas[mw])
    ang_true = geodesic_deg(R_est[mw], R_bone_true[mw])
    raw_true = geodesic_deg(R_meas[mw], R_bone_true[mw])

    fs_hz = 1.0 / dt
    phi_raw_b = np.degrees(so3_log_vec(np.einsum("tnji,tnjk->tnik", R_bone_true[mw], R_meas[mw])))
    phi_est_b = np.degrees(so3_log_vec(np.einsum("tnji,tnjk->tnik", R_bone_true[mw], R_est[mw])))
    if len(phi_raw_b) > 30:
        sos_lp = butter(4, 3.0, btype="low", fs=fs_hz, output="sos")
        hp_raw = phi_raw_b - sosfiltfilt(sos_lp, phi_raw_b, axis=0)
        hp_est = phi_est_b - sosfiltfilt(sos_lp, phi_est_b, axis=0)
        hp_raw_rms = float(np.sqrt(np.mean(np.sum(hp_raw ** 2, axis=-1))))
        hp_est_rms = float(np.sqrt(np.mean(np.sum(hp_est ** 2, axis=-1))))
        wob_atten_pct = (1.0 - hp_est_rms / hp_raw_rms) * 100.0 if hp_raw_rms >= 0.05 else 0.0
    else:
        wob_atten_pct = 0.0

    n_tail = max(1, min(len(ang_meas), int(round(0.5 / dt))))
    tail_meas_max = float(np.max(ang_meas[-n_tail:]))
    per_node_max_meas = np.max(ang_meas, axis=0)
    worst_node = SHORT_NAMES[int(np.argmax(per_node_max_meas))]

    return {
        "n_frames": int(mw.sum()),
        "dur_s": float(mw.sum() * dt),
        "exact_passthrough_pct": float(np.mean(ang_meas < 1e-4) * 100.0),
        "pct_meas_gt_0p5": float(np.mean(ang_meas > 0.5) * 100.0),
        "pct_meas_gt_1p5": float(np.mean(ang_meas > 1.5) * 100.0),
        "rmse_vs_meas_deg": float(np.sqrt(np.mean(ang_meas ** 2))),
        "max_vs_meas_deg": float(np.max(ang_meas)),
        "lag_vs_meas_ms": subsample_lag_ms(t[mw], R_est[mw], R_meas[mw]),
        "raw_rmse_vs_true_deg": float(np.sqrt(np.mean(raw_true ** 2))),
        "est_rmse_vs_true_deg": float(np.sqrt(np.mean(ang_true ** 2))),
        "lag_vs_true_ms": subsample_lag_ms(t[mw], R_est[mw], R_bone_true[mw]),
        "wobble_hp3_atten_pct": wob_atten_pct,
        "tail_meas_max_deg": tail_meas_max,
        "worst_node": worst_node,
        "ortho_err": float(res["ortho_err"]),
        "det_err": float(res["det_err"]),
        "max_stretch_mm": float(res["max_stretch_mm"]),
    }


def _eval_rc_toggle(
    target_fn: Callable[[dict[str, Any]], Any],
    win_base: dict[str, Any],
    R_bone_true: np.ndarray,
    dt: float,
    t_rc: float,
) -> dict[str, Any]:
    """Toggle reset_counter 0 -> 1 mid-motion and score excursion/spike."""
    w = clone_window(win_base)
    tp = w["tp"]
    w["rc_p"] = np.where(tp >= t_rc, 1, 0).astype(np.int32)
    res = invoke_target_checked(target_fn, w)
    m_all = eval_regime_metrics(res, R_bone_true, dt)
    m_post = (tp >= t_rc) & (tp <= t_rc + 1.5)
    ang_post = geodesic_deg(res["R_est"][m_post], res["R_meas"][m_post]) if np.any(m_post) else np.zeros((1, 9))
    m_all["rc_time_s"] = float(t_rc)
    m_all["post_rc_1p5s_max_deg"] = float(np.max(ang_post))
    m_all["post_rc_1p5s_pct_gt1p5"] = float(np.mean(ang_post > 1.5) * 100.0)
    return m_all


def aggregate_regime(records: list[dict[str, Any]], reg_key: str) -> dict[str, Any]:
    """Aggregate per-clip metrics into a single regime summary dict."""
    tot_f = sum(r[reg_key]["n_frames"] for r in records)
    d: dict[str, Any] = {
        "n_clips": len(records),
        "total_dur_s": sum(r[reg_key]["dur_s"] for r in records),
        "exact_passthrough_pct": sum(r[reg_key]["exact_passthrough_pct"] * r[reg_key]["n_frames"] for r in records) / max(tot_f, 1),
        "agg_pct_meas_gt_0p5": sum(r[reg_key]["pct_meas_gt_0p5"] * r[reg_key]["n_frames"] for r in records) / max(tot_f, 1),
        "agg_pct_meas_gt_1p5": sum(r[reg_key]["pct_meas_gt_1p5"] * r[reg_key]["n_frames"] for r in records) / max(tot_f, 1),
        "mean_rmse_vs_meas_deg": float(np.mean([r[reg_key]["rmse_vs_meas_deg"] for r in records])),
        "median_max_vs_meas_deg": float(np.median([r[reg_key]["max_vs_meas_deg"] for r in records])),
        "worst_max_vs_meas_deg": float(np.max([r[reg_key]["max_vs_meas_deg"] for r in records])),
        "mean_raw_rmse_vs_true_deg": float(np.mean([r[reg_key]["raw_rmse_vs_true_deg"] for r in records])),
        "mean_est_rmse_vs_true_deg": float(np.mean([r[reg_key]["est_rmse_vs_true_deg"] for r in records])),
        "mean_lag_vs_meas_ms": float(np.mean([r[reg_key]["lag_vs_meas_ms"] for r in records])),
        "max_abs_lag_vs_meas_ms": float(np.max([abs(r[reg_key]["lag_vs_meas_ms"]) for r in records])),
        "mean_wobble_hp3_atten_pct": float(np.mean([r[reg_key]["wobble_hp3_atten_pct"] for r in records])),
        "worst_tail_meas_deg": float(np.max([r[reg_key]["tail_meas_max_deg"] for r in records])),
        "max_ortho_err": float(np.max([r[reg_key]["ortho_err"] for r in records])),
        "max_det_err": float(np.max([r[reg_key]["det_err"] for r in records])),
        "max_stretch_mm": float(np.max([r[reg_key]["max_stretch_mm"] for r in records])),
        "n_clips_gt1p5_meas": int(sum(1 for r in records if r[reg_key]["max_vs_meas_deg"] > 1.5)),
    }
    if "post_rc_1p5s_max_deg" in records[0][reg_key]:
        d["worst_post_rc_1p5s_deg"] = float(np.max([r[reg_key]["post_rc_1p5s_max_deg"] for r in records]))
        d["n_rc_gt1p5"] = int(sum(1 for r in records if r[reg_key]["post_rc_1p5s_max_deg"] > 1.5))
    return d


def evaluate_gate(
    summary: dict[str, dict[str, Any]],
    is_raw: bool,
) -> tuple[dict[str, tuple[bool, list[str]]], bool]:
    """Check each regime against quantitative SIL gate criteria."""
    per_regime: dict[str, tuple[bool, list[str]]] = {}
    all_ok = True
    for rk in REGIME_KEYS:
        m = summary[rk]
        lim = GATE_LIMITS[rk]
        reasons: list[str] = []

        if m["max_ortho_err"] >= 1e-4 or m["max_det_err"] >= 1e-4:
            reasons.append(f"SO3 err ortho={m['max_ortho_err']:.2e} det={m['max_det_err']:.2e} >= 1e-4")
        if m["max_stretch_mm"] >= lim["max_stretch_mm"]:
            reasons.append(f"stretch {m['max_stretch_mm']:.6f} mm >= {lim['max_stretch_mm']:.1e}")

        if is_raw:
            if m["exact_passthrough_pct"] < 99.9999:
                reasons.append(f"raw exact={m['exact_passthrough_pct']:.4f}% != 100.00%")
            if m["worst_max_vs_meas_deg"] > 1e-4:
                reasons.append(f"raw worst={m['worst_max_vs_meas_deg']:.4f} deg > 0")
        else:
            if m["exact_passthrough_pct"] < lim["min_exact_pct"]:
                reasons.append(f"exact={m['exact_passthrough_pct']:.2f}% < {lim['min_exact_pct']:.1f}%")
            if m["agg_pct_meas_gt_1p5"] > lim["max_gt1p5_pct"]:
                reasons.append(f">1.5d={m['agg_pct_meas_gt_1p5']:.3f}% > {lim['max_gt1p5_pct']:.2f}%")
            if m["mean_rmse_vs_meas_deg"] > lim["max_rmse_deg"]:
                reasons.append(f"rmse={m['mean_rmse_vs_meas_deg']:.3f}d > {lim['max_rmse_deg']:.2f}d")
            if m["worst_max_vs_meas_deg"] > lim["max_worst_deg"]:
                reasons.append(f"worst={m['worst_max_vs_meas_deg']:.2f}d > {lim['max_worst_deg']:.1f}d")
            if m["max_abs_lag_vs_meas_ms"] > lim["max_lag_ms"]:
                reasons.append(f"maxLag={m['max_abs_lag_vs_meas_ms']:.3f}ms > {lim['max_lag_ms']:.1f}ms")
            if m["worst_tail_meas_deg"] > lim["max_tail_deg"]:
                reasons.append(f"tail={m['worst_tail_meas_deg']:.2f}d > {lim['max_tail_deg']:.1f}d")
            if "max_rc_deg" in lim and m.get("worst_post_rc_1p5s_deg", 0.0) > lim["max_rc_deg"]:
                reasons.append(f"rcMax={m['worst_post_rc_1p5s_deg']:.2f}d > {lim['max_rc_deg']:.1f}d")

        ok = len(reasons) == 0
        per_regime[rk] = (ok, reasons)
        if not ok:
            all_ok = False
    return per_regime, all_ok


def format_summary_table(
    summary: dict[str, dict[str, Any]],
    gate_res: dict[str, tuple[bool, list[str]]],
) -> str:
    """Format an aligned ASCII PASS/FAIL summary table across all regimes."""
    headers = [
        "Regime",
        "Exact%",
        ">1.5d%",
        "RMSE(d)",
        "Worst(d)",
        "LagMax(ms)",
        "ResetMax(d)",
        "Stretch(mm)",
        "Gate",
    ]
    rows: list[list[str]] = []
    for rk in REGIME_KEYS:
        m = summary[rk]
        rc_str = f"{m['worst_post_rc_1p5s_deg']:.2f}" if "worst_post_rc_1p5s_deg" in m else "-"
        ok, _ = gate_res[rk]
        rows.append([
            rk,
            f"{m['exact_passthrough_pct']:.2f}%",
            f"{m['agg_pct_meas_gt_1p5']:.3f}%",
            f"{m['mean_rmse_vs_meas_deg']:.3f}",
            f"{m['worst_max_vs_meas_deg']:.2f}",
            f"{m['max_abs_lag_vs_meas_ms']:.3f}",
            rc_str,
            f"{m['max_stretch_mm']:.3f}",
            "PASS" if ok else "FAIL",
        ])

    widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))

    left_cols = {0, 8}

    def _fmt(vals: list[str]) -> str:
        return " | ".join(
            v.ljust(widths[i]) if i in left_cols else v.rjust(widths[i])
            for i, v in enumerate(vals)
        )

    sep = "-+-".join("-" * w for w in widths)
    out = [_fmt(headers), sep]
    out.extend(_fmt(r) for r in rows)
    return "\n".join(out)


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return -1.0


RESERVE_RAM_GB = 10.0
RESERVE_RAM_MAX_SPEED_GB = 8.0
RESERVE_VRAM_GB = 6.0
ESTIMATED_RAM_PER_WORKER_GB = 1.0


class _MemoryStatusEx(ctypes.Structure):
    """Win32 MEMORYSTATUSEX structure for GlobalMemoryStatusEx."""

    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def get_memory_gb() -> tuple[float | None, float | None]:
    """Return (free_gb, total_gb) physical RAM using pure stdlib."""
    if os.name == "nt":
        try:
            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024.0 ** 3
                return float(stat.ullAvailPhys) / gb, float(stat.ullTotalPhys) / gb
        except Exception:
            return None, None
        return None, None

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                vals[parts[0].rstrip(":")] = int(parts[1])
        avail_kb = vals.get("MemAvailable")
        if avail_kb is None and "MemFree" in vals:
            avail_kb = (
                vals.get("MemFree", 0)
                + vals.get("Buffers", 0)
                + vals.get("Cached", 0)
            )
        total_kb = vals.get("MemTotal")
        if avail_kb is not None and total_kb is not None:
            kb_per_gb = 1024.0 ** 2
            return float(avail_kb) / kb_per_gb, float(total_kb) / kb_per_gb
    return None, None


def _probe_free_vram_gb() -> float | None:
    """Return free GPU VRAM (GB) via nvidia-smi if available and numeric."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        best_mib: float | None = None
        for line in proc.stdout.splitlines():
            try:
                val = float(line.strip().split(",")[0])
            except ValueError:
                continue
            if best_mib is None or val > best_mib:
                best_mib = val
        return None if best_mib is None else best_mib / 1024.0
    except Exception:
        return None


def compute_safe_worker_cap(
    requested: int | None = None,
    n_tasks: int = 1,
    max_speed: bool = False,
) -> tuple[int, str]:
    """Resolve worker count via CPU + RAM + VRAM scaling; RAM/VRAM caps apply in all modes.

    Safe default (max_speed=False):
      - CPU: max(1, cpus - 4) on Windows SMT, >= 2 cores free on Linux/Spark (no taskset double-subtract).
      - RAM: capped to keep >= 10.0 GB physical RAM free.
      - VRAM: capped when < 6.0 GB GPU VRAM remains free on Windows.
    Max-speed (max_speed=True):
      - CPU: leaves >= 1 physical core free (max(1, cpus - 2) on Windows SMT, >= 2 on Linux/Spark).
      - RAM: still capped to keep >= 8.0 GB physical RAM free.
      - VRAM: still capped when < 6.0 GB GPU VRAM remains free on Windows.
    """
    n_tasks_eff = max(1, int(n_tasks))
    logical_cpus = os.cpu_count() or 1
    effective_cpus = logical_cpus
    if os.name != "nt" and hasattr(os, "sched_getaffinity"):
        try:
            aff = os.sched_getaffinity(0)
            if aff:
                effective_cpus = len(aff)
        except Exception:
            pass

    if os.name == "nt":
        cpu_cap = max(1, effective_cpus - 2) if max_speed else max(1, effective_cpus - 4)
    else:
        already_reserved = max(0, logical_cpus - effective_cpus)
        need_reserve = max(0, 2 - already_reserved)
        cpu_cap = max(1, effective_cpus - need_reserve)

    free_gb, total_gb = get_memory_gb()
    ram_text = f"free_ram={free_gb:.1f}/{total_gb:.1f} GB" if free_gb is not None else "free_ram=unknown"
    free_vram_gb = _probe_free_vram_gb() if os.name == "nt" else None
    vram_text = f", free_vram={free_vram_gb:.1f} GB" if free_vram_gb is not None else ""
    eff_reserve_ram = max(8.0, RESERVE_RAM_MAX_SPEED_GB) if max_speed else max(10.0, RESERVE_RAM_GB)

    if requested is not None:
        workers = max(1, min(int(requested), cpu_cap, n_tasks_eff))
        mode_tag = f"override(requested={int(requested)})"
    else:
        workers = min(cpu_cap, n_tasks_eff)
        mode_tag = "max-speed" if max_speed else "safe"

    ram_note = ""
    if free_gb is not None:
        usable_ram_gb = max(0.0, float(free_gb) - eff_reserve_ram)
        ram_cap = max(1, int(usable_ram_gb // ESTIMATED_RAM_PER_WORKER_GB))
        workers = max(1, min(workers, ram_cap))
        ram_note = f", reserve={eff_reserve_ram:.1f}GB, ram_cap={ram_cap}"

    vram_note = ""
    if free_vram_gb is not None and free_vram_gb < RESERVE_VRAM_GB:
        workers = 1
        vram_note = f", vram_cap=1(<{RESERVE_VRAM_GB:.1f}GB)"

    workers = max(1, min(workers, n_tasks_eff))
    note = f"mode={mode_tag}, cpu_cap={cpu_cap}/{effective_cpus}, {ram_text}{ram_note}{vram_text}{vram_note}"
    return workers, note


# ---------------------------------------------------------------------------
# Main Runner & CLI
# ---------------------------------------------------------------------------

def select_manifest(
    quick: bool,
    full: bool,
    clip_filters: list[str] | None,
) -> tuple[list[tuple[str, str, int, str]], str]:
    """Select the subset of CLEAN_27_MANIFEST to evaluate."""
    if clip_filters:
        selected: list[tuple[str, str, int, str]] = []
        for pat in clip_filters:
            matches = [
                c for c in CLEAN_27_MANIFEST
                if pat == Path(c[1]).stem or pat in c[1]
            ]
            if not matches:
                raise ValueError(f"Clip selector {pat!r} matched nothing in CLEAN_27_MANIFEST")
            for m in matches:
                if m not in selected:
                    selected.append(m)
        return selected, "custom"

    if full:
        return list(CLEAN_27_MANIFEST), "full"

    # Default or --quick: 8 flagship glitch-free athletic clips
    by_stem = {Path(c[1]).stem: c for c in CLEAN_27_MANIFEST}
    return [by_stem[s] for s in QUICK_STEMS], "quick"


def _sil_worker_init() -> None:
    """Enforce single-threaded BLAS/OpenMP/Torch inside every CMU SIL worker."""
    for _k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[_k] = "1"


def parse_target_spec(target_tokens: list[str]) -> tuple[bool, str, Callable[[dict[str, Any]], Any]]:
    """Parse `--target raw`, `--target shark_py`, or `--target python-module <path.py:func_name>`."""
    if len(target_tokens) == 1:
        tok = target_tokens[0]
        if tok == "raw":
            return True, "raw", run_raw_target
        if tok in ("shark_py", "python"):
            return False, "shark_py:HighDisturbanceTrackerFilter", run_shark_py_hd_target
        if tok.startswith("python-module=") or tok.startswith("python-module:"):
            spec = tok.split("=", 1)[1] if "=" in tok else tok.split(":", 1)[1]
            label, fn = load_python_module_target(spec)
            return False, label, fn
        raise ValueError(
            f"Invalid --target {target_tokens!r}. Use '--target raw', '--target shark_py', or '--target python-module <path.py:func_name>'."
        )
    if len(target_tokens) == 2 and target_tokens[0] == "python-module":
        label, fn = load_python_module_target(target_tokens[1])
        return False, label, fn
    raise ValueError(
        f"Invalid --target {target_tokens!r}. Use '--target raw', '--target shark_py', or '--target python-module <path.py:func_name>'."
    )


_WORKER_TARGET_CACHE: dict[tuple[str, ...], Callable[[dict[str, Any]], Any]] = {}


def _resolve_worker_target(target_tokens: list[str]) -> Callable[[dict[str, Any]], Any]:
    key = tuple(target_tokens)
    fn = _WORKER_TARGET_CACHE.get(key)
    if fn is None:
        _, _, fn = parse_target_spec(target_tokens)
        _WORKER_TARGET_CACHE[key] = fn
    return fn


def _evaluate_single_clip(
    pos_idx: int,
    cat: str,
    rel: str,
    seed_idx: int,
    desc: str,
    cmu_data_dir_str: str,
    target_tokens: list[str],
    target_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[int, dict[str, Any], float]:
    """Evaluate all 8 SIL regimes on one 120 Hz CMU clip."""
    fn = target_fn if target_fn is not None else _resolve_worker_target(target_tokens)
    bvh_path = Path(cmu_data_dir_str) / rel
    prep = prepare_clean_120hz_clip(bvh_path, lp_bvh_hz=16.0)
    kin = prep["kin"]
    n = prep["n"]
    t = prep["t"]
    dt = prep["dt"]
    t_rc = float(min(1.20, 0.50 * t[-1]))

    # Regime A + A_warm + A_rc
    win_a = {
        "tag": rel,
        "t0": 0.0,
        "t1": float(t[-1]),
        "tp": t,
        "t_rel": t.copy(),
        "mw": np.ones(n, dtype=bool),
        "rc_p": np.zeros(n, dtype=np.int32),
        "rc_mid": 0,
        "fresh": np.ones((n, 9), dtype=bool),
        "age_ms": np.zeros((n, 9), dtype=np.float64),
        "ph": prep["nat_p"][:, 0],
        "rh": prep["nat_R"][:, 0],
        "R_meas_causal": prep["seg_R"],
        "R_meas_clean": prep["seg_R"],
        "aw_causal": prep["aw_clean_64"],
        "aw_clean": prep["aw_clean_64"],
        "bo": prep["bo"],
        "u_dict": prep["u_exact"],
        "mode_6t": False,
    }
    m_a = eval_regime_metrics(invoke_target_checked(fn, win_a), prep["seg_R"], dt)
    win_aw, mw_w = _make_warm_window(win_a, t)
    m_aw = eval_regime_metrics(invoke_target_checked(fn, win_aw), prep["seg_R"], dt, mw=mw_w)
    m_a_rc = _eval_rc_toggle(fn, win_a, prep["seg_R"], dt, t_rc)

    # Shared paired hardware realization for Regimes B and C
    rng_hw = np.random.default_rng(1000 + seed_idx)
    dyn_tilt_b = float(rng_hw.uniform(0.5, 1.2))
    delta_r_dir = rng_hw.normal(0.0, 1.0, size=(9, 3))
    delta_r_dir /= np.maximum(np.linalg.norm(delta_r_dir, axis=-1, keepdims=True), 1e-12)
    r_true_bc = SENSOR_OFFSETS_BODY + 0.020 * delta_r_dir
    skew_plan = sample_skew_plan(n, dt, rng_hw, max_skew_s=0.008, zoh_prob=0.04)

    # Regime B + B_warm + B_rc
    cfg_b = HardwareCorruptionConfig(
        name="regime_B",
        axial_shift_m=0.0,
        radial_shift_m=0.0,
        random_azimuth=False,
        azimuth_jitter_deg=0.0,
        mount_tilt_deg=0.0,
        dyn_tilt_deg=dyn_tilt_b,
        dyn_tilt_tau_s=1.0,
        wobble_enabled=False,
        acc_noise_std=0.08,
        gyro_noise_std=0.0,
    )
    sim_b = corrupt_imu_stream(
        kin,
        cfg=cfg_b,
        rng=np.random.default_rng(2000 + seed_idx),
        drift_mode="zero",
        r_true_override=r_true_bc,
    )
    Rb_s, awb_s, phb_s, rhb_s, ageb_s = apply_skew_plan(
        project_so3(sim_b["R"].astype(np.float64)),
        sim_b["a_world"].astype(np.float64),
        prep["nat_p"][:, 0],
        prep["nat_R"][:, 0],
        t,
        skew_plan,
    )
    win_b = {
        "tag": rel,
        "t0": 0.0,
        "t1": float(t[-1]),
        "tp": t,
        "t_rel": t.copy(),
        "mw": np.ones(n, dtype=bool),
        "rc_p": np.zeros(n, dtype=np.int32),
        "rc_mid": 0,
        "fresh": np.ones((n, 9), dtype=bool),
        "age_ms": ageb_s,
        "ph": phb_s,
        "rh": rhb_s,
        "R_meas_causal": Rb_s,
        "R_meas_clean": Rb_s,
        "aw_causal": awb_s,
        "aw_clean": awb_s,
        "bo": prep["bo"],
        "u_dict": prep["u_exact"],
        "mode_6t": False,
    }
    m_b = eval_regime_metrics(invoke_target_checked(fn, win_b), prep["seg_R"], dt)
    win_bw, _ = _make_warm_window(win_b, t)
    m_bw = eval_regime_metrics(invoke_target_checked(fn, win_bw), prep["seg_R"], dt, mw=mw_w)
    m_b_rc = _eval_rc_toggle(fn, win_b, prep["seg_R"], dt, t_rc)

    # Regime C + C_warm (paired hardware + 6-10 Hz soft-tissue wobble ODE)
    cfg_c = HardwareCorruptionConfig(
        name="regime_C",
        axial_shift_m=0.0,
        radial_shift_m=0.0,
        random_azimuth=False,
        azimuth_jitter_deg=0.0,
        mount_tilt_deg=0.0,
        dyn_tilt_deg=dyn_tilt_b,
        dyn_tilt_tau_s=1.0,
        wobble_enabled=True,
        wobble_freq_hz=(6.0, 10.0),
        wobble_zeta=(0.08, 0.20),
        wobble_accel_gain=0.08,
        wobble_rot_gain=0.50,
        wobble_rot_clip_deg=2.5,
        acc_noise_std=0.08,
        gyro_noise_std=0.0,
    )
    sim_c = corrupt_imu_stream(
        kin,
        cfg=cfg_c,
        rng=np.random.default_rng(3000 + seed_idx),
        drift_mode="zero",
        r_true_override=r_true_bc,
    )
    Rc_s, awc_s, phc_s, rhc_s, agec_s = apply_skew_plan(
        project_so3(sim_c["R"].astype(np.float64)),
        sim_c["a_world"].astype(np.float64),
        prep["nat_p"][:, 0],
        prep["nat_R"][:, 0],
        t,
        skew_plan,
    )
    win_c = {
        "tag": rel,
        "t0": 0.0,
        "t1": float(t[-1]),
        "tp": t,
        "t_rel": t.copy(),
        "mw": np.ones(n, dtype=bool),
        "rc_p": np.zeros(n, dtype=np.int32),
        "rc_mid": 0,
        "fresh": np.ones((n, 9), dtype=bool),
        "age_ms": agec_s,
        "ph": phc_s,
        "rh": rhc_s,
        "R_meas_causal": Rc_s,
        "R_meas_clean": Rc_s,
        "aw_causal": awc_s,
        "aw_clean": awc_s,
        "bo": prep["bo"],
        "u_dict": prep["u_exact"],
        "mode_6t": False,
    }
    m_c = eval_regime_metrics(invoke_target_checked(fn, win_c), prep["seg_R"], dt)
    win_cw, _ = _make_warm_window(win_c, t)
    m_cw = eval_regime_metrics(invoke_target_checked(fn, win_cw), prep["seg_R"], dt, mw=mw_w)

    rec = {
        "cat": cat,
        "rel": rel,
        "seed_idx": seed_idx,
        "desc": desc,
        "dur_s": float(n * dt),
        "raw_max_step_dps": prep["raw_max_step_dps"],
        "A": m_a,
        "A_warm": m_aw,
        "A_rc": m_a_rc,
        "B": m_b,
        "B_warm": m_bw,
        "B_rc": m_b_rc,
        "C": m_c,
        "C_warm": m_cw,
    }
    rss_mb = _rss_mb()
    del prep, kin, sim_b, sim_c, win_a, win_aw, win_b, win_bw, win_c, win_cw
    gc.collect()
    return pos_idx, rec, rss_mb


def _evaluate_clip_worker(task: tuple[int, str, str, int, str, str, list[str]]) -> tuple[int, dict[str, Any], float]:
    return _evaluate_single_clip(*task)


def _format_clip_progress(pos_idx: int, n_total: int, rec: dict[str, Any]) -> str:
    m_a = rec["A"]
    m_a_rc = rec["A_rc"]
    m_b = rec["B"]
    m_b_rc = rec["B_rc"]
    m_c = rec["C"]
    return (
        f"[{pos_idx:2d}/{n_total:2d}] {rec['rel']:14s} ({rec['cat']:11s},{rec['dur_s']:4.1f}s) | "
        f"A={m_a['max_vs_meas_deg']:5.2f}d(ex={m_a['exact_passthrough_pct']:5.1f}%,rc={m_a_rc['post_rc_1p5s_max_deg']:4.2f}d) | "
        f"B={m_b['max_vs_meas_deg']:5.2f}d(ex={m_b['exact_passthrough_pct']:5.1f}%,rc={m_b_rc['post_rc_1p5s_max_deg']:4.2f}d) | "
        f"C={m_c['max_vs_meas_deg']:5.2f}d(ex={m_c['exact_passthrough_pct']:5.1f}%,lagM={m_c['lag_vs_meas_ms']:+.2f}ms)"
    )


def run_sil_check(
    target_tokens: list[str] | None,
    quick: bool = False,
    full: bool = False,
    clip_filters: list[str] | None = None,
    cmu_data_dir: Path = DEFAULT_CMU_DATA_DIR,
    json_out: Path | None = None,
    quiet: bool = False,
    workers: int | None = None,
    max_speed: bool = False,
    engine: str = "java",
) -> int:
    """Execute the 120 Hz CMU MoCap SIL gate and return process exit code (0=PASS, 1=FAIL)."""
    eff_engine = str(engine or "java").lower()
    if eff_engine not in ("java", "python"):
        raise ValueError(f"Unsupported --engine {engine!r} (expected 'java' or 'python')")
    if target_tokens is None:
        eff_tokens = ["shark_py"] if eff_engine == "python" else ["raw"]
    else:
        eff_tokens = list(target_tokens)
    is_raw, target_label, target_fn = parse_target_spec(eff_tokens)
    manifest, mode_name = select_manifest(quick=quick, full=full, clip_filters=clip_filters)
    descs = load_cmu_descriptions(DEFAULT_CMU_INDEX_TXT)

    t0_all = time.perf_counter()
    n_total = len(manifest)
    n_workers, worker_note = compute_safe_worker_cap(
        requested=workers,
        n_tasks=n_total,
        max_speed=bool(max_speed),
    )

    if not quiet:
        print(
            f"=== 120 Hz CMU MoCap SIL Gate | engine={eff_engine} | target={target_label} | mode={mode_name} ({n_total} clips) | "
            f"workers={n_workers} ({worker_note}) ===",
            flush=True,
        )

    clip_tasks = [
        (
            pos_idx,
            cat,
            rel,
            seed_idx,
            descs.get(Path(rel).stem, fallback_desc),
            str(cmu_data_dir),
            list(eff_tokens),
        )
        for pos_idx, (cat, rel, seed_idx, fallback_desc) in enumerate(manifest, start=1)
    ]

    records_by_idx: dict[int, dict[str, Any]] = {}
    rss_samples: list[float] = []

    try:
        if n_workers <= 1:
            for task in clip_tasks:
                pos_idx, rec, w_rss = _evaluate_single_clip(*task, target_fn=target_fn)
                records_by_idx[pos_idx] = rec
                rss_samples.append(w_rss)
                if not quiet:
                    print(_format_clip_progress(pos_idx, n_total, rec), flush=True)
        else:
            def _bvh_size(task_item: tuple[int, str, str, int, str, str, list[str]]) -> int:
                try:
                    return (cmu_data_dir / task_item[2]).stat().st_size
                except OSError:
                    return 0

            ordered_tasks = sorted(clip_tasks, key=_bvh_size, reverse=True)
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_sil_worker_init,
                max_tasks_per_child=1,
            ) as pool:
                futs = [pool.submit(_evaluate_clip_worker, t) for t in ordered_tasks]
                for fut in as_completed(futs):
                    pos_idx, rec, w_rss = fut.result()
                    records_by_idx[pos_idx] = rec
                    rss_samples.append(w_rss)
                    if not quiet:
                        print(_format_clip_progress(pos_idx, n_total, rec), flush=True)
    finally:
        gc.collect()

    records = [records_by_idx[i] for i in range(1, n_total + 1)]
    wall_s = float(time.perf_counter() - t0_all)
    rss_mb = max([_rss_mb()] + rss_samples)
    summary = {rk: aggregate_regime(records, rk) for rk in REGIME_KEYS}
    gate_res, all_ok = evaluate_gate(summary, is_raw=is_raw)

    print(
        f"\n--- 120 Hz CMU SIL Summary | engine={eff_engine} | target={target_label} | mode={mode_name} "
        f"| clips={n_total} ({summary['A']['total_dur_s']:.1f}s) | workers={n_workers} | wall={wall_s:.2f}s | RSS={rss_mb:.1f} MB ---"
    )
    print(format_summary_table(summary, gate_res))

    if not all_ok:
        print("\nGATE FAILURES:")
        for rk in REGIME_KEYS:
            ok, reasons = gate_res[rk]
            if not ok:
                print(f"  - {rk}: {'; '.join(reasons)}")

    verdict = "PASS" if all_ok else "FAIL"
    print(f"\nOVERALL SIL GATE: {verdict}", flush=True)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "engine": eff_engine,
            "target": target_label,
            "is_raw": is_raw,
            "mode": mode_name,
            "workers": n_workers,
            "verdict": verdict,
            "wall_s": wall_s,
            "rss_mb": rss_mb,
            "summary": summary,
            "gate": {
                rk: {"passed": ok, "reasons": reasons}
                for rk, (ok, reasons) in gate_res.items()
            },
            "clips": records,
        }
        json_out.write_text(json.dumps(payload, indent=2), encoding="ascii")
        print(f"Saved JSON report -> {json_out}")

    return 0 if all_ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Permanent 120 Hz CMU MoCap Software-in-the-Loop (SIL) Regression Gate."
    )
    parser.add_argument(
        "--engine",
        default="java",
        choices=("java", "python"),
        help=(
            "Execution engine: 'java' (default, legacy --target behavior) or "
            "'python' (runs directly against shark_py HighDisturbanceTrackerFilter when --target is omitted)."
        ),
    )
    parser.add_argument(
        "--target",
        nargs="+",
        default=None,
        help="Target to evaluate: 'raw', 'shark_py', or 'python-module <path.py:func_name>' (default: raw for java, shark_py for python).",
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--quick",
        action="store_true",
        help="Run the 8 flagship glitch-free athletic clips (< 15 s check; default mode).",
    )
    mode_grp.add_argument(
        "--full",
        action="store_true",
        help="Run all 27 curated glitch-free 120 Hz CMU clips.",
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        default=None,
        help="Optional specific clip stems or path substrings from the 27-clip manifest.",
    )
    parser.add_argument(
        "--cmu-dir",
        type=Path,
        default=DEFAULT_CMU_DATA_DIR,
        help=f"Path to CMU BVH data directory (default: {DEFAULT_CMU_DATA_DIR}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Explicit worker ceiling (still bounded by CPU/RAM/VRAM guardrails: "
            ">= 1 physical core free on Windows / >= 2 on Linux/Spark, >= 10.0 GB RAM free default / >= 8.0 GB --max-speed, >= 6.0 GB VRAM free)."
        ),
    )
    parser.add_argument(
        "--max-speed",
        action="store_true",
        help=(
            "Use higher Windows CPU cap (effective_cpus-2, >= 1 physical core free; >= 2 cores free on Linux/Spark) "
            "while still enforcing >= 8.0 GB RAM free and >= 6.0 GB VRAM free."
        ),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON results.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-clip progress lines and print only the summary table.",
    )
    args = parser.parse_args()

    if args.workers is not None and args.workers < 1:
        print(f"[ERROR] --workers must be >= 1, got {args.workers}", file=sys.stderr)
        sys.exit(2)

    rc = run_sil_check(
        target_tokens=args.target,
        quick=args.quick,
        full=args.full,
        clip_filters=args.clips,
        cmu_data_dir=args.cmu_dir,
        json_out=args.json_out,
        quiet=args.quiet,
        workers=args.workers,
        max_speed=bool(args.max_speed),
        engine=args.engine,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
