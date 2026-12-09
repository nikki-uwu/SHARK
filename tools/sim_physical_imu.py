"""Exact rigid-body physical IMU simulator, BVH forward kinematics, 25 Hz and native
high-rate (e.g. 120 Hz) virtual SlimeVR tracker generator, and nonlinear yaw drift model.

Coordinate conventions (matching SlimeVR BVH and physical recordings):
  - World frame: right-handed Y-up (+Y = up, gravity = [0, -9.80665, 0] m/s^2).
  - Body segment frame in upright standing neutral pose:
      +X = right, +Y = up (proximal), -Z = forward (anterior), +Z = back (posterior).
  - Quaternions: SciPy xyzw unit quaternions representing world-from-body rotation R_i(t).

Supports BOTH:
  - Native high-rate kinematics & virtual IMU simulation (e.g. 120 Hz CMU MoCap BVH with
    optional unfiltered finite differences or custom LP cutoff for Kalman / dance testing).
  - 25 Hz bandlimited kinematics (8 Hz zero-phase 4th-order Butterworth LP, dt = 0.04 s)
    compatible with extra_mocap_25hz_kin.npz and tools/train_auto_heading_cmu_only.py.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation as R

# Lazy PyTorch binding: never import torch eagerly on CPU-only callers/tests.
torch = None
F = None
_HAS_TORCH = False


def _ensure_torch() -> bool:
    global torch, F, _HAS_TORCH
    if _HAS_TORCH and torch is not None:
        return True
    if "torch" not in sys.modules:
        return False
    try:
        import torch as _torch
        import torch.nn.functional as _F
        torch = _torch
        F = _F
        _HAS_TORCH = True
        return True
    except ImportError:
        return False

ROLES = [
    "HIP",
    "WAIST",
    "CHEST",
    "LEFT_UPPER_LEG",
    "RIGHT_UPPER_LEG",
    "LEFT_LOWER_LEG",
    "RIGHT_LOWER_LEG",
    "LEFT_UPPER_ARM",
    "RIGHT_UPPER_ARM",
]

NATIVE_ROLES = [
    "HEAD_TRACKER",
    "LEFT_HAND_TRACKER",
    "RIGHT_HAND_TRACKER",
]

EDGES = [
    (0, 1),  # HIP -> WAIST
    (1, 2),  # WAIST -> CHEST
    (0, 3),  # HIP -> LEFT_UPPER_LEG
    (0, 4),  # HIP -> RIGHT_UPPER_LEG
    (3, 5),  # LEFT_UPPER_LEG -> LEFT_LOWER_LEG
    (4, 6),  # RIGHT_UPPER_LEG -> RIGHT_LOWER_LEG
    (2, 7),  # CHEST -> LEFT_UPPER_ARM
    (2, 8),  # CHEST -> RIGHT_UPPER_ARM
]

GRAVITY_WORLD = np.array([0.0, -9.80665, 0.0], dtype=np.float64)

# Exact nominal physical sensor placements in segment body frame (meters):
#   +X = right, +Y = up, -Z = forward, +Z = back
SENSOR_OFFSETS_BODY = np.array([
    [ 0.000, -0.040, +0.110],  # 0: HIP (back slightly below iliac crest)
    [ 0.000,  0.000, +0.100],  # 1: WAIST (back)
    [ 0.000, +0.050, -0.110],  # 2: CHEST (front mid-sternum)
    [ 0.000, -0.280, -0.070],  # 3: LEFT_UPPER_LEG (front slightly above knee)
    [ 0.000, -0.280, -0.070],  # 4: RIGHT_UPPER_LEG (front slightly above knee)
    [-0.045, -0.320, -0.045],  # 5: LEFT_LOWER_LEG (lateral-anterior ~45 deg)
    [+0.045, -0.320, -0.045],  # 6: RIGHT_LOWER_LEG (lateral-anterior ~45 deg)
    [-0.050, -0.140,  0.000],  # 7: LEFT_UPPER_ARM (outer mid-arm)
    [+0.050, -0.140,  0.000],  # 8: RIGHT_UPPER_ARM (outer mid-arm)
], dtype=np.float64)

# ---------------------------------------------------------------------------
# CMU MoCap BVH (una-dinosauria / Bruce Hahne cmuconvert-mb2, 120 Hz)
# ---------------------------------------------------------------------------

CMU_TO_METERS = (1.0 / 0.45) * 0.0254  # ~0.0564444 m per CMU BVH unit
C_CMU_TORSO = np.diag([-1.0, 1.0, -1.0])
C_CMU_LARM_BASE = np.array([
    [ 0.0, -1.0,  0.0],
    [-1.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0],
], dtype=np.float64)
C_CMU_RARM_BASE = np.array([
    [ 0.0,  1.0,  0.0],
    [ 1.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0],
], dtype=np.float64)
C_CMU_LARM = C_CMU_LARM_BASE @ R.from_euler("y", +25.0, degrees=True).as_matrix()
C_CMU_RARM = C_CMU_RARM_BASE @ R.from_euler("y", -25.0, degrees=True).as_matrix()

CMU_BONE_PAIRS = [
    ("LeftUpLeg", "RightUpLeg"),   # 0: HIP pelvic width
    ("Spine", "Spine1"),           # 1: WAIST
    ("Spine1", "Neck1"),           # 2: CHEST
    ("LeftUpLeg", "LeftLeg"),      # 3: L_THIGH
    ("RightUpLeg", "RightLeg"),    # 4: R_THIGH
    ("LeftLeg", "LeftFoot"),       # 5: L_SHIN
    ("RightLeg", "RightFoot"),     # 6: R_SHIN
    ("LeftArm", "LeftForeArm"),    # 7: L_ARM
    ("RightArm", "RightForeArm"),  # 8: R_ARM
]

CMU_NEEDED_JOINTS = [
    "Hips", "Spine", "Spine1", "Neck1", "Head",
    "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot",
    "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
]

SLIMEVR_BONE_PAIRS = [
    ("LEFT_UPPER_LEG", "RIGHT_UPPER_LEG"),
    ("WAIST", "CHEST"),
    ("CHEST", "NECK"),
    ("LEFT_UPPER_LEG", "LEFT_LOWER_LEG"),
    ("RIGHT_UPPER_LEG", "RIGHT_LOWER_LEG"),
    ("LEFT_LOWER_LEG", "LEFT_FOOT"),
    ("RIGHT_LOWER_LEG", "RIGHT_FOOT"),
    ("LEFT_UPPER_ARM", "LEFT_ELBOW_TRACKER"),
    ("RIGHT_UPPER_ARM", "RIGHT_ELBOW_TRACKER"),
]

SLIMEVR_NEEDED_JOINTS = (
    ROLES
    + NATIVE_ROLES
    + ["HEAD", "LEFT_HAND", "RIGHT_HAND", "NECK", "LEFT_FOOT", "RIGHT_FOOT",
       "LEFT_ELBOW_TRACKER", "RIGHT_ELBOW_TRACKER"]
)


def cmu_leg_align_from_child_offset(off: np.ndarray) -> np.ndarray:
    """Align -Y_slime along CMU leg bone vector (removes ~20 deg A-frame leg splay)."""
    nrm = float(np.linalg.norm(off))
    if nrm < 1e-8:
        return C_CMU_TORSO.copy()
    y = -np.asarray(off, dtype=np.float64) / nrm
    z0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    z = z0 - np.dot(z0, y) * y
    z_nrm = float(np.linalg.norm(z))
    if z_nrm < 1e-8:
        return C_CMU_TORSO.copy()
    z = z / z_nrm
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=-1)


_cmu_leg_align_from_child_offset = cmu_leg_align_from_child_offset


# ---------------------------------------------------------------------------
# Math / Rotation / Resampling Helpers
# ---------------------------------------------------------------------------

def wrap_deg(x: np.ndarray | float) -> np.ndarray:
    """Wrap angle(s) in degrees to [-180, 180)."""
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternion array (..., 4) to rotation matrices (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    return R.from_quat(q.reshape(-1, 4)).as_matrix().reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (..., 3, 3) to float32 xyzw unit quaternions (..., 4)."""
    m = np.asarray(m, dtype=np.float64)
    return R.from_matrix(m.reshape(-1, 3, 3)).as_quat().reshape(m.shape[:-2] + (4,)).astype(np.float32)


def rot_y_matrices_deg(ang_deg: np.ndarray) -> np.ndarray:
    """Build world-+Y rotation matrices (..., 3, 3) from angles in degrees."""
    ang = np.deg2rad(np.asarray(ang_deg, dtype=np.float64))
    c = np.cos(ang)
    s = np.sin(ang)
    out = np.zeros(ang.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = c
    out[..., 0, 2] = s
    out[..., 1, 1] = 1.0
    out[..., 2, 0] = -s
    out[..., 2, 2] = c
    return out


# ---------------------------------------------------------------------------
# Generic BVH Parser & Forward Kinematics
# ---------------------------------------------------------------------------

def parse_bvh_lines(lines: list[str]) -> tuple[list[dict[str, Any]], np.ndarray, float]:
    """Parse BVH hierarchy + motion lines into (joints, motion_array (T, C), frame_time)."""
    joints: list[dict[str, Any]] = []
    stack: list[int] = []
    chan_cursor = 0
    frame_time = 0.01
    motion_idx = None

    for idx, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            name = s.split()[1]
            parent = stack[-1] if stack else -1
            joints.append({
                "name": name,
                "parent": parent,
                "offset": np.zeros(3, dtype=np.float64),
                "channels": [],
                "ch_start": chan_cursor,
            })
            stack.append(len(joints) - 1)
        elif s.startswith("End Site"):
            stack.append(-999)
        elif s.startswith("OFFSET "):
            if stack and stack[-1] >= 0:
                joints[stack[-1]]["offset"] = np.array(
                    [float(x) for x in s.split()[1:4]], dtype=np.float64
                )
        elif s.startswith("CHANNELS "):
            parts = s.split()
            nch = int(parts[1])
            joints[stack[-1]]["channels"] = parts[2:2 + nch]
            joints[stack[-1]]["ch_start"] = chan_cursor
            chan_cursor += nch
        elif s == "}":
            if stack:
                stack.pop()
        elif s.startswith("Frame Time:"):
            frame_time = float(s.split(":")[1].strip())
            motion_idx = idx + 1
            break

    if motion_idx is None or chan_cursor == 0:
        return joints, np.zeros((0, 0), dtype=np.float64), frame_time

    body = "".join(lines[motion_idx:])
    arr = np.fromstring(body, sep=" ", dtype=np.float64)
    T = arr.size // chan_cursor
    if T == 0:
        return joints, np.zeros((0, chan_cursor), dtype=np.float64), frame_time
    arr = arr[:T * chan_cursor].reshape(T, chan_cursor)
    return joints, arr, frame_time


def parse_bvh_raw(path: str | Path) -> tuple[list[dict[str, Any]], np.ndarray, float]:
    """Read a .bvh file and return (joints, motion_array (T, C), frame_time)."""
    with Path(path).open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    return parse_bvh_lines(lines)


def parse_bvh_text(text: str) -> tuple[list[dict[str, Any]], np.ndarray, float]:
    """Parse BVH ASCII text directly without touching disk."""
    return parse_bvh_lines(text.splitlines(keepends=True))


_parse_bvh_raw = parse_bvh_raw


def run_fk(
    joints: list[dict[str, Any]],
    arr: np.ndarray,
    needed_names: list[str],
    pos_scale: float = 1.0,
) -> tuple[dict[str, int], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Evaluate exact BVH forward kinematics only for ancestors of `needed_names`."""
    T = len(arr)
    n2i = {j["name"]: i for i, j in enumerate(joints)}
    needed: set[int] = set()
    for nm in needed_names:
        if nm in n2i:
            cur = n2i[nm]
            while cur >= 0:
                needed.add(cur)
                cur = joints[cur]["parent"]

    wR: dict[int, np.ndarray] = {}
    wp: dict[int, np.ndarray] = {}
    for jid in sorted(needed):
        j = joints[jid]
        par = j["parent"]
        chs = j["channels"]
        c0 = j["ch_start"]
        has_pos = (len(chs) == 6)
        if par < 0:
            pos = (arr[:, c0:c0 + 3] * pos_scale) if has_pos else np.zeros((T, 3), dtype=np.float64)
        else:
            if has_pos:
                loc_p = arr[:, c0:c0 + 3] * pos_scale
                pos = wp[par] + np.einsum("nij,nj->ni", wR[par], loc_p)
            else:
                pos = wp[par] + np.einsum("nij,j->ni", wR[par], j["offset"] * pos_scale)

        rot_c0 = c0 + 3 if has_pos else c0
        rot_chs = chs[3:] if has_pos else chs
        if len(rot_chs) == 3:
            order = "".join(c[0].upper() for c in rot_chs)
            loc_R = R.from_euler(order, arr[:, rot_c0:rot_c0 + 3], degrees=True).as_matrix()
        else:
            loc_R = np.broadcast_to(np.eye(3, dtype=np.float64), (T, 3, 3)).copy()

        wR[jid] = loc_R if par < 0 else (wR[par] @ loc_R)
        wp[jid] = pos
    return n2i, wR, wp


_run_fk = run_fk


def compute_bone_lengths(
    wp: dict[int, np.ndarray],
    n2i: dict[str, int],
    pairs: list[tuple[str, str]],
) -> np.ndarray:
    """Compute median physical segment lengths (meters) for 9 roles from FK positions."""
    lens = np.zeros(len(pairs), dtype=np.float32)
    for k, (a, b) in enumerate(pairs):
        if a in n2i and b in n2i:
            d = np.linalg.norm(wp[n2i[b]] - wp[n2i[a]], axis=-1)
            lens[k] = float(np.median(d))
    return lens


_compute_bone_lengths = compute_bone_lengths


def extract_cmu_segments(
    joints: list[dict[str, Any]],
    arr: np.ndarray,
    ft: float,
    drop_frame0: bool = True,
) -> dict[str, Any]:
    """Convert parsed CMU MoCap BVH into SlimeVR Y-up 9-segment + 3-native pose streams."""
    if drop_frame0:
        if len(arr) < 2:
            raise ValueError("CMU BVH clip too short to drop synthetic frame-0 T-pose.")
        arr = arr[1:]

    dt = 1.0 / 120.0 if abs(ft - 1.0 / 120.0) < 1e-4 else float(ft)
    n2i, wR, wp = run_fk(joints, arr, CMU_NEEDED_JOINTS, pos_scale=CMU_TO_METERS)
    missing = [nm for nm in CMU_NEEDED_JOINTS if nm not in n2i]
    if missing:
        raise ValueError(f"CMU BVH missing required joints: {missing}")

    C_LTH = cmu_leg_align_from_child_offset(joints[n2i["LeftLeg"]]["offset"])
    C_RTH = cmu_leg_align_from_child_offset(joints[n2i["RightLeg"]]["offset"])
    C_LSH = cmu_leg_align_from_child_offset(joints[n2i["LeftFoot"]]["offset"])
    C_RSH = cmu_leg_align_from_child_offset(joints[n2i["RightFoot"]]["offset"])

    role_map = [
        ("Hips", C_CMU_TORSO),
        ("Spine", C_CMU_TORSO),
        ("Spine1", C_CMU_TORSO),
        ("LeftUpLeg", C_LTH),
        ("RightUpLeg", C_RTH),
        ("LeftLeg", C_LSH),
        ("RightLeg", C_RSH),
        ("LeftArm", C_CMU_LARM),
        ("RightArm", C_CMU_RARM),
    ]
    nat_map = [
        ("Head", C_CMU_TORSO),
        ("LeftHand", C_CMU_LARM),
        ("RightHand", C_CMU_RARM),
    ]
    seg_R = np.stack([wR[n2i[nm]] @ C for nm, C in role_map], axis=1)
    seg_p = np.stack([wp[n2i[nm]] for nm, _ in role_map], axis=1)
    nat_R = np.stack([wR[n2i[nm]] @ C for nm, C in nat_map], axis=1)
    nat_p = np.stack([wp[n2i[nm]] for nm, _ in nat_map], axis=1)
    bone_len = compute_bone_lengths(wp, n2i, CMU_BONE_PAIRS)

    return {
        "seg_p": seg_p,
        "seg_R": seg_R,
        "nat_p": nat_p,
        "nat_R": nat_R,
        "bone_len": bone_len,
        "dt": dt,
        "fs_hz": 1.0 / dt,
    }


def extract_slimevr_segments(
    joints: list[dict[str, Any]],
    arr: np.ndarray,
    ft: float,
) -> dict[str, Any]:
    """Convert parsed SlimeVR-native BVH into 9-segment + 3-native pose streams."""
    dt = float(ft)
    n2i, wR, wp = run_fk(joints, arr, SLIMEVR_NEEDED_JOINTS, pos_scale=1.0)
    seg_R = np.stack([wR[n2i[nm]] for nm in ROLES], axis=1)
    seg_p = np.stack([wp[n2i[nm]] for nm in ROLES], axis=1)
    nat_ids = [n2i.get(nm, n2i[fb]) for nm, fb in zip(NATIVE_ROLES, ["HEAD", "LEFT_HAND", "RIGHT_HAND"])]
    nat_R = np.stack([wR[jid] for jid in nat_ids], axis=1)
    nat_p = np.stack([wp[jid] for jid in nat_ids], axis=1)
    bone_len = compute_bone_lengths(wp, n2i, SLIMEVR_BONE_PAIRS)
    return {
        "seg_p": seg_p,
        "seg_R": seg_R,
        "nat_p": nat_p,
        "nat_R": nat_R,
        "bone_len": bone_len,
        "dt": dt,
        "fs_hz": 1.0 / dt,
    }


# ---------------------------------------------------------------------------
# Continuous Span Detection, Differentiation, LP Filtering, Resampling
# ---------------------------------------------------------------------------

def _find_continuous_spans(p_root: np.ndarray, dt: float, jump_thresh_m: float | None = None):
    """Split timeline into continuous [start, end) spans whenever root position jumps."""
    T = len(p_root)
    if T <= 1:
        return [(0, T)], np.zeros(T, dtype=bool)
    if jump_thresh_m is None:
        jump_thresh_m = max(0.10, 12.0 * dt)
    dp = np.linalg.norm(np.diff(p_root, axis=0), axis=-1)
    breaks = np.where(dp > jump_thresh_m)[0] + 1
    edges = [0] + breaks.tolist() + [T]
    spans = [(edges[k], edges[k + 1]) for k in range(len(edges) - 1)]
    jump_mask = np.zeros(T, dtype=bool)
    pad = max(2, int(round(0.35 / dt)))
    for b in breaks:
        lo = max(0, b - pad)
        hi = min(T, b + pad + 1)
        jump_mask[lo:hi] = True
    return spans, jump_mask


def _safe_sosfiltfilt(x: np.ndarray, sos: np.ndarray | None, lp_order: int = 4) -> np.ndarray:
    """Apply zero-phase Butterworth LP if span length permits."""
    if sos is None:
        return x
    min_len = 3 * (2 * lp_order + 1) + 1
    if len(x) <= min_len:
        return x
    return sosfiltfilt(sos, x, axis=0)


def _diff1_central(x: np.ndarray, dt: float) -> np.ndarray:
    """2nd-order central 1st time derivative with 2nd-order one-sided endpoints."""
    n = len(x)
    out = np.zeros_like(x, dtype=np.float64)
    if n < 2:
        return out
    if n == 2:
        d = (x[1] - x[0]) / dt
        out[0] = d
        out[1] = d
        return out
    out[1:-1] = (x[2:] - x[:-2]) / (2.0 * dt)
    out[0] = (-3.0 * x[0] + 4.0 * x[1] - x[2]) / (2.0 * dt)
    out[-1] = (3.0 * x[-1] - 4.0 * x[-2] + x[-3]) / (2.0 * dt)
    return out


def _diff2_central(x: np.ndarray, dt: float) -> np.ndarray:
    """4th-order central 2nd time derivative on interior, 2nd-order near endpoints."""
    n = len(x)
    out = np.zeros_like(x, dtype=np.float64)
    if n < 3:
        return out
    inv_dt2 = 1.0 / (dt * dt)
    if n >= 5:
        out[2:-2] = (
            -x[4:] + 16.0 * x[3:-1] - 30.0 * x[2:-2] + 16.0 * x[1:-3] - x[:-4]
        ) * (inv_dt2 / 12.0)
        out[1] = (x[2] - 2.0 * x[1] + x[0]) * inv_dt2
        out[-2] = (x[-1] - 2.0 * x[-2] + x[-3]) * inv_dt2
    else:
        out[1:-1] = (x[2:] - 2.0 * x[1:-1] + x[:-2]) * inv_dt2
    if n >= 4:
        out[0] = (2.0 * x[0] - 5.0 * x[1] + 4.0 * x[2] - x[3]) * inv_dt2
        out[-1] = (2.0 * x[-1] - 5.0 * x[-2] + 4.0 * x[-3] - x[-4]) * inv_dt2
    else:
        out[0] = out[1]
        out[-1] = out[-2]
    return out


def _diff2_and_lowpass_spans(
    pos: np.ndarray,
    dt: float,
    spans: list[tuple[int, int]],
    lp_cutoff_hz: float | None = 2.0,
    lp_order: int = 4,
) -> np.ndarray:
    """Compute 2nd time derivative d^2(pos)/dt^2 per continuous span with optional zero-phase LP."""
    out = np.zeros_like(pos, dtype=np.float64)
    fs = 1.0 / dt
    sos = None
    if lp_cutoff_hz is not None and lp_cutoff_hz < 0.49 * fs:
        sos = butter(lp_order, lp_cutoff_hz, btype="low", fs=fs, output="sos")

    for s, e in spans:
        seg = pos[s:e]
        if (e - s) < 3:
            continue
        a = _diff2_central(seg, dt)
        a = _safe_sosfiltfilt(a, sos, lp_order=lp_order)
        out[s:e] = a
    return out


def compute_body_omega_and_alpha_highrate(
    seg_R: np.ndarray,
    dt: float,
    spans: list[tuple[int, int]] | None = None,
    lp_cutoff_hz: float | None = 2.0,
    lp_order: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4th-order body-frame angular velocity w_body (rad/s) and angular acceleration
    alpha_body (rad/s^2) from SO(3) half-step log map rv[k] = log(R[k]^T R[k+1]) / dt.
    """
    T, N = seg_R.shape[:2]
    if spans is None:
        spans = [(0, T)]
    omega = np.zeros((T, N, 3), dtype=np.float64)
    alpha = np.zeros((T, N, 3), dtype=np.float64)
    fs = 1.0 / dt
    sos = None
    if lp_cutoff_hz is not None and lp_cutoff_hz < 0.49 * fs:
        sos = butter(lp_order, lp_cutoff_hz, btype="low", fs=fs, output="sos")

    for s, e in spans:
        n = e - s
        if n < 2:
            continue
        Rm = seg_R[s:e]
        dR = np.einsum("tnji,tnjk->tnik", Rm[:-1], Rm[1:])
        rv = R.from_matrix(dR.reshape(-1, 3, 3)).as_rotvec().reshape(n - 1, N, 3) / dt
        rv_f = _safe_sosfiltfilt(rv, sos, lp_order=lp_order)

        w = np.empty((n, N, 3), dtype=np.float64)
        al = np.zeros((n, N, 3), dtype=np.float64)
        if n >= 5:
            w[2:-2] = (-rv_f[:-3] + 9.0 * rv_f[1:-2] + 9.0 * rv_f[2:-1] - rv_f[3:]) / 16.0
            w[1] = 0.5 * (rv_f[0] + rv_f[1])
            w[-2] = 0.5 * (rv_f[-2] + rv_f[-1])
            w[0] = 1.5 * rv_f[0] - 0.5 * rv_f[1]
            w[-1] = 1.5 * rv_f[-1] - 0.5 * rv_f[-2]
            al[2:-2] = (rv_f[:-3] - 27.0 * rv_f[1:-2] + 27.0 * rv_f[2:-1] - rv_f[3:]) / (24.0 * dt)
            al[1] = (rv_f[1] - rv_f[0]) / dt
            al[-2] = (rv_f[-1] - rv_f[-2]) / dt
            al[0] = al[1]
            al[-1] = al[-2]
        elif n >= 3:
            w[0] = rv_f[0]
            w[-1] = rv_f[-1]
            w[1:-1] = 0.5 * (rv_f[:-1] + rv_f[1:])
            al[1:-1] = (rv_f[1:] - rv_f[:-1]) / dt
            al[0] = al[1]
            al[-1] = al[-2]
        else:
            w[:] = rv_f[0]
        omega[s:e] = w
        alpha[s:e] = al
    return omega, alpha


def compute_body_omega_highrate(
    seg_R: np.ndarray,
    dt: float,
    spans: list[tuple[int, int]] | None = None,
    lp_cutoff_hz: float | None = 2.0,
    lp_order: int = 4,
) -> np.ndarray:
    """Compute body-frame angular velocity omega_body (rad/s) from R(t)."""
    omega, _ = compute_body_omega_and_alpha_highrate(
        seg_R, dt, spans=spans, lp_cutoff_hz=lp_cutoff_hz, lp_order=lp_order
    )
    return omega


def compute_sensor_kinematics(
    seg_p: np.ndarray,
    seg_R: np.ndarray,
    dt: float,
    offsets_body: np.ndarray | None = None,
    lp_cutoff_hz: float | None = 2.0,
    lp_order: int = 4,
    jump_thresh_m: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute physical sensor positions, gravity-subtracted linear accelerations,
    and body angular velocities directly at offsets_body at sample interval dt.
    """
    if offsets_body is None:
        offsets_body = SENSOR_OFFSETS_BODY
    seg_p = np.asarray(seg_p, dtype=np.float64)
    seg_R = np.asarray(seg_R, dtype=np.float64)
    offsets_body = np.asarray(offsets_body, dtype=np.float64)

    p_sensor = seg_p + np.einsum("tnij,nj->tni", seg_R, offsets_body)
    spans, jump_mask = _find_continuous_spans(seg_p[:, 0, :], dt, jump_thresh_m=jump_thresh_m)

    a_world = _diff2_and_lowpass_spans(p_sensor, dt, spans, lp_cutoff_hz=lp_cutoff_hz, lp_order=lp_order)
    w_body = compute_body_omega_highrate(seg_R, dt, spans, lp_cutoff_hz=lp_cutoff_hz, lp_order=lp_order)

    if np.any(jump_mask):
        a_world[jump_mask] = 0.0
        w_body[jump_mask] = 0.0

    a_body = np.einsum("tnji,tnj->tni", seg_R, a_world)
    return {
        "p_sensor": p_sensor,
        "a_world": a_world,
        "a_body": a_body,
        "w_body": w_body,
        "acc_valid": ~jump_mask,
        "spans": spans,
    }


def compute_native_accelerations(
    nat_p: np.ndarray,
    dt: float,
    spans: list[tuple[int, int]],
    acc_valid: np.ndarray,
    lp_cutoff_hz: float | None = 2.0,
    lp_order: int = 4,
) -> np.ndarray:
    """Compute gravity-subtracted world linear acceleration for native 6-DoF devices (T, 3, 3)."""
    nat_p = np.asarray(nat_p, dtype=np.float64)
    a_nat = _diff2_and_lowpass_spans(nat_p, dt, spans, lp_cutoff_hz=lp_cutoff_hz, lp_order=lp_order)
    if acc_valid is not None and not np.all(acc_valid):
        a_nat[~acc_valid] = 0.0
    return a_nat


def _align_quat_hemisphere(q: np.ndarray) -> np.ndarray:
    """Ensure consecutive unit quaternions along axis 0 stay in the same hemisphere (dot >= 0)."""
    q = q.copy()
    if len(q) <= 1:
        return q
    dots = np.sum(q[:-1] * q[1:], axis=-1)
    flips = np.cumsum(dots < 0.0, axis=0) % 2
    q[1:][flips == 1] *= -1.0
    return q


def _resample_quats_cubic(q_in: np.ndarray, t_in: np.ndarray, t_out: np.ndarray) -> np.ndarray:
    """C^2 smooth hemisphere-aligned cubic spline resampling of unit quaternions (T, N, 4)."""
    q_al = _align_quat_hemisphere(q_in)
    cs = CubicSpline(t_in, q_al, axis=0, bc_type="natural")
    q_out = cs(t_out)
    nrm = np.linalg.norm(q_out, axis=-1, keepdims=True)
    return q_out / np.maximum(nrm, 1e-12)


def compute_joint_kinematics(
    seg_p: np.ndarray,
    seg_R: np.ndarray,
    nat_p: np.ndarray,
    nat_R: np.ndarray,
    dt_in: float,
    target_fs: float | None = None,
    lp_cutoff_hz: float | None = 8.0,
    lp_order: int = 4,
    jump_thresh_m: float | None = None,
) -> dict[str, Any]:
    """Compute proximal-joint kinematics (q, v, v_acc, a_joint_body, w_body, alpha_body,
    acc_valid, t) at `target_fs` Hz (or native `1.0 / dt_in` Hz when `target_fs=None`).

    Supports arbitrary native input sample rates (e.g. 30, 50, 60, 100, 120 Hz):
      - `target_fs=None`: stays at exact native rate (120 Hz -> 120 Hz, zero resampling).
      - Exact integer decimation when fs_in is an integer multiple of target_fs (e.g. 100 -> 25 Hz).
      - C^2 natural cubic spline resampling + hemisphere-aligned unit quaternions otherwise
        (e.g. 120 -> 25 Hz or 30 -> 25 Hz).
    """
    seg_p = np.asarray(seg_p, dtype=np.float64)
    seg_R = np.asarray(seg_R, dtype=np.float64)
    nat_p = np.asarray(nat_p, dtype=np.float64)
    nat_R = np.asarray(nat_R, dtype=np.float64)
    T_in = len(seg_p)
    if target_fs is None:
        target_fs = 1.0 / dt_in

    spans, jump_mask = _find_continuous_spans(seg_p[:, 0, :], dt_in, jump_thresh_m=jump_thresh_m)

    a_joint_world = _diff2_and_lowpass_spans(seg_p, dt_in, spans, lp_cutoff_hz=lp_cutoff_hz, lp_order=lp_order)
    v_acc = _diff2_and_lowpass_spans(nat_p, dt_in, spans, lp_cutoff_hz=lp_cutoff_hz, lp_order=lp_order)
    w_body, alpha_body = compute_body_omega_and_alpha_highrate(
        seg_R, dt_in, spans, lp_cutoff_hz=lp_cutoff_hz, lp_order=lp_order
    )

    if np.any(jump_mask):
        a_joint_world[jump_mask] = 0.0
        v_acc[jump_mask] = 0.0
        w_body[jump_mask] = 0.0
        alpha_body[jump_mask] = 0.0

    a_joint_body = np.einsum("tnji,tnj->tni", seg_R, a_joint_world)

    n_imu = seg_R.shape[1]
    n_nat = nat_R.shape[1]
    seg_q_in = R.from_matrix(seg_R.reshape(-1, 3, 3)).as_quat().reshape(T_in, n_imu, 4)
    nat_q_in = R.from_matrix(nat_R.reshape(-1, 3, 3)).as_quat().reshape(T_in, n_nat, 4)

    dt_out = 1.0 / float(target_fs)
    ratio = dt_out / dt_in
    int_step = int(round(ratio))
    is_exact_int = abs(ratio - int_step) < 1e-4 and int_step >= 1

    if is_exact_int:
        sl = slice(None, None, int_step)
        q_out = seg_q_in[sl]
        nat_p_out = nat_p[sl]
        nat_q_out = nat_q_in[sl]
        v_acc_out = v_acc[sl]
        a_jb_out = a_joint_body[sl]
        w_b_out = w_body[sl]
        al_b_out = alpha_body[sl]
        valid_out = ~jump_mask[sl]
        t_out = np.arange(len(q_out), dtype=np.float64) * dt_out
    else:
        dur = (T_in - 1) * dt_in
        T_out = int(np.floor(dur / dt_out + 1e-9)) + 1
        t_in = np.arange(T_in, dtype=np.float64) * dt_in
        t_out = np.arange(T_out, dtype=np.float64) * dt_out
        if T_in < 4:
            idx = np.clip(np.round(t_out / dt_in).astype(int), 0, T_in - 1)
            q_out = seg_q_in[idx]
            nat_p_out = nat_p[idx]
            nat_q_out = nat_q_in[idx]
            v_acc_out = v_acc[idx]
            a_jb_out = a_joint_body[idx]
            w_b_out = w_body[idx]
            al_b_out = alpha_body[idx]
            valid_out = ~jump_mask[idx]
        else:
            q_out = _resample_quats_cubic(seg_q_in, t_in, t_out)
            nat_q_out = _resample_quats_cubic(nat_q_in, t_in, t_out)
            nat_p_out = CubicSpline(t_in, nat_p, axis=0, bc_type="natural")(t_out)
            v_acc_out = CubicSpline(t_in, v_acc, axis=0, bc_type="natural")(t_out)
            a_jb_out = CubicSpline(t_in, a_joint_body, axis=0, bc_type="natural")(t_out)
            w_b_out = CubicSpline(t_in, w_body, axis=0, bc_type="natural")(t_out)
            al_b_out = CubicSpline(t_in, alpha_body, axis=0, bc_type="natural")(t_out)
            jm_f = np.interp(t_out, t_in, jump_mask.astype(np.float64))
            valid_out = jm_f < 1e-6

    v_out = np.concatenate([nat_p_out, nat_q_out], axis=-1)

    # Guard against optical-mocap marker-swap / gimbal-flip spikes exceeding human limits
    w_mag = np.linalg.norm(w_b_out, axis=-1).max(axis=-1)
    al_mag = np.linalg.norm(al_b_out, axis=-1).max(axis=-1)
    aj_mag = np.linalg.norm(a_jb_out, axis=-1).max(axis=-1)
    spike = (w_mag > 30.0) | (al_mag > 350.0) | (aj_mag > 100.0)
    if np.any(spike):
        pad_s = max(1, int(round(0.20 * float(target_fs))))
        k_dil = np.ones(2 * pad_s + 1, dtype=np.int32)
        spike_dil = np.convolve(spike.astype(np.int32), k_dil, mode="same") > 0
        valid_out = valid_out & (~spike_dil)

    if not np.all(valid_out):
        a_jb_out[~valid_out] = 0.0
        w_b_out[~valid_out] = 0.0
        al_b_out[~valid_out] = 0.0
        v_acc_out[~valid_out] = 0.0

    return {
        "q": q_out.astype(np.float32),
        "v": v_out.astype(np.float32),
        "v_acc": v_acc_out.astype(np.float32),
        "a_joint_body": a_jb_out.astype(np.float32),
        "w_body": w_b_out.astype(np.float32),
        "alpha_body": al_b_out.astype(np.float32),
        "acc_valid": valid_out.astype(bool),
        "t": t_out,
        "fs_hz": float(target_fs),
        "dt": float(dt_out),
        "spans": spans,
    }


def compute_joint_kinematics_25hz(
    seg_p: np.ndarray,
    seg_R: np.ndarray,
    nat_p: np.ndarray,
    nat_R: np.ndarray,
    dt_in: float,
    target_fs: float = 25.0,
    lp_cutoff_hz: float | None = 8.0,
    lp_order: int = 4,
    jump_thresh_m: float | None = None,
) -> dict[str, Any]:
    """25 Hz kinematics entry point (Phase 3 default: target_fs=25 Hz, lp_cutoff_hz=8 Hz)."""
    return compute_joint_kinematics(
        seg_p=seg_p,
        seg_R=seg_R,
        nat_p=nat_p,
        nat_R=nat_R,
        dt_in=dt_in,
        target_fs=target_fs,
        lp_cutoff_hz=lp_cutoff_hz,
        lp_order=lp_order,
        jump_thresh_m=jump_thresh_m,
    )


def load_bvh_kinematics(
    bvh_path: str | Path,
    target_fs: float | None = None,
    lp_cutoff_hz: float | None = None,
    skeleton: str = "auto",
    drop_frame0: bool = True,
) -> dict[str, Any]:
    """Load a BVH file (CMU 120 Hz or SlimeVR) into clean proximal-joint kinematics.

    Defaults:
      - If `target_fs=None`: stays at native frame rate (e.g. 120 Hz) with `lp_cutoff_hz=None`
        (unless explicitly passed).
      - If `target_fs` is specified (e.g. 25.0) and `lp_cutoff_hz is None`: defaults to
        `8.0 Hz` when `target_fs <= 30.0`, else `None`.
    """
    joints, arr, ft = parse_bvh_raw(bvh_path)
    jnames = {j["name"] for j in joints}
    skel = skeleton.lower()
    if skel == "auto":
        if "LeftUpLeg" in jnames and "Spine1" in jnames:
            skel = "cmu"
        elif "LEFT_UPPER_LEG" in jnames and "WAIST" in jnames:
            skel = "slimevr"
        else:
            raise ValueError(f"Unable to auto-detect skeleton type in {bvh_path}")

    if skel == "cmu":
        seg = extract_cmu_segments(joints, arr, ft, drop_frame0=drop_frame0)
    elif skel == "slimevr":
        seg = extract_slimevr_segments(joints, arr, ft)
    else:
        raise ValueError(f"Unsupported skeleton={skeleton!r} (expected 'auto', 'cmu', or 'slimevr')")

    if target_fs is not None and lp_cutoff_hz is None and float(target_fs) <= 30.0:
        lp_cutoff_hz = 8.0

    kin = compute_joint_kinematics(
        seg["seg_p"],
        seg["seg_R"],
        seg["nat_p"],
        seg["nat_R"],
        dt_in=seg["dt"],
        target_fs=target_fs,
        lp_cutoff_hz=lp_cutoff_hz,
    )
    kin["R"] = quat_to_mat(kin["q"])
    kin["bone_len"] = seg["bone_len"]
    kin["r_nom"] = SENSOR_OFFSETS_BODY.copy()
    kin["skeleton"] = skel
    kin["native_fs_hz"] = seg["fs_hz"]
    kin["name"] = Path(bvh_path).name
    return kin


# ---------------------------------------------------------------------------
# Rigid-Body Transport + Fast GPU/NumPy Simulator
# ---------------------------------------------------------------------------

def _is_torch(x: Any) -> bool:
    return _ensure_torch() and isinstance(x, torch.Tensor)


def rigid_body_sensor_accel(
    a_joint_body: np.ndarray,
    w_body: np.ndarray,
    alpha_body: np.ndarray,
    r_offset_body: np.ndarray,
) -> np.ndarray:
    """NumPy exact rigid-body linear acceleration transport in sensor/segment body frame."""
    a_jb = np.asarray(a_joint_body, dtype=np.float64)
    wb = np.asarray(w_body, dtype=np.float64)
    alb = np.asarray(alpha_body, dtype=np.float64)
    r = np.broadcast_to(np.asarray(r_offset_body, dtype=np.float64), a_jb.shape)
    return a_jb + np.cross(alb, r) + np.cross(wb, np.cross(wb, r))


def mesh_accel_transport(
    R_bone,
    a_joint_body,
    w_body,
    alpha_body,
    r_offset_body,
):
    """Exact rigid-body linear acceleration transport to any 3D mesh offset r_offset_body:
        a_sensor_body  = a_joint_body + cross(alpha_body, r) + cross(w_body, cross(w_body, r))
        a_sensor_world = R_bone @ a_sensor_body

    Supports NumPy arrays and PyTorch CPU/CUDA tensors.
    """
    if _is_torch(a_joint_body):
        r = r_offset_body
        if not isinstance(r, torch.Tensor):
            r = torch.as_tensor(r, dtype=a_joint_body.dtype, device=a_joint_body.device)
        r = torch.broadcast_to(r, a_joint_body.shape)
        a_sensor_body = (
            a_joint_body
            + torch.linalg.cross(alpha_body, r, dim=-1)
            + torch.linalg.cross(w_body, torch.linalg.cross(w_body, r, dim=-1), dim=-1)
        )
        if R_bone is None:
            return a_sensor_body
        a_sensor_world = torch.einsum("...ij,...j->...i", R_bone, a_sensor_body)
        return a_sensor_body, a_sensor_world

    a_sensor_body = rigid_body_sensor_accel(a_joint_body, w_body, alpha_body, r_offset_body)
    if R_bone is None:
        return a_sensor_body
    Rb = np.asarray(R_bone, dtype=np.float64)
    a_sensor_world = np.einsum("...ij,...j->...i", Rb, a_sensor_body)
    return a_sensor_body, a_sensor_world


def _build_wobble_kernel(
    dt: float = 0.04,
    freq_hz: float = 7.0,
    zeta: float = 0.45,
    k_len: int = 15,
) -> np.ndarray:
    """Zero-DC causal damped mass-spring-damper impulse kernel for soft-tissue/strap wobble."""
    tau = np.arange(k_len, dtype=np.float64) * dt
    wn = 2.0 * np.pi * freq_hz
    wd = wn * np.sqrt(max(1.0 - zeta * zeta, 1e-4))
    h = np.exp(-zeta * wn * tau) * np.sin(wd * tau)
    h = h - np.mean(h)
    denom = np.sum(np.abs(h))
    if denom > 1e-12:
        h = h / denom
    return h


def _rotvec_to_mat_torch(rv):
    """Exact Rodrigues rotation formula in PyTorch: (..., 3) -> (..., 3, 3)."""
    theta = torch.linalg.norm(rv, dim=-1, keepdim=True)
    small = theta < 1e-6
    safe_t = torch.where(small, torch.ones_like(theta), theta)
    k = rv / safe_t
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=-1),
        torch.stack([kz, z, -kx], dim=-1),
        torch.stack([-ky, kx, z], dim=-1),
    ], dim=-2)
    I = torch.eye(3, dtype=rv.dtype, device=rv.device).expand_as(K)
    s = torch.where(small, theta, torch.sin(theta))[..., None]
    c = torch.where(small, 0.5 * theta * theta, 1.0 - torch.cos(theta))[..., None]
    return I + s * K + c * (K @ K)


def simulate_mesh_imu(
    R_bone,
    a_joint_body,
    w_body,
    alpha_body,
    r_offset_body,
    dt: float = 0.04,
    wobble_gain: float = 0.08,
    wobble_freq_hz: float = 7.0,
    wobble_zeta: float = 0.45,
    mount_tilt_std_deg: float = 2.0,
    dyn_tilt_std_deg: float = 0.45,
    acc_noise_std: float = 0.06,
    drift_deg=None,
    rng: np.random.Generator | None = None,
):
    """Fast GPU/NumPy on-the-fly realistic IMU simulator with 3D offset transport,
    causal conv1d damped wobble, mounting tilt jitter, VQF dynamic tilt gravity leak,
    white noise, and optional yaw drift.
    """
    is_pt = _is_torch(a_joint_body)
    if is_pt:
        unbatched = (a_joint_body.ndim == 3)
        if unbatched:
            R_bone = R_bone.unsqueeze(0)
            a_joint_body = a_joint_body.unsqueeze(0)
            w_body = w_body.unsqueeze(0)
            alpha_body = alpha_body.unsqueeze(0)
            if isinstance(r_offset_body, torch.Tensor) and r_offset_body.ndim == 2:
                r_offset_body = r_offset_body.unsqueeze(0).unsqueeze(0)
            elif isinstance(r_offset_body, torch.Tensor) and r_offset_body.ndim == 3:
                r_offset_body = r_offset_body.unsqueeze(0)
            if drift_deg is not None and drift_deg.ndim == 2:
                drift_deg = drift_deg.unsqueeze(0)

        B, T, N, _ = a_joint_body.shape
        dev, dtype = a_joint_body.device, a_joint_body.dtype

        a_rigid_body, _ = mesh_accel_transport(R_bone, a_joint_body, w_body, alpha_body, r_offset_body)
        a_body = a_rigid_body

        if wobble_gain > 0.0 and T >= 4:
            k_len_w = max(15, int(round(0.6 / dt)))
            kern_np = _build_wobble_kernel(dt=dt, freq_hz=wobble_freq_hz, zeta=wobble_zeta, k_len=k_len_w)
            da = torch.zeros_like(a_body)
            da[:, 1:] = a_body[:, 1:] - a_body[:, :-1]
            da_c = da.permute(0, 2, 3, 1).reshape(B * N * 3, 1, T)
            k_t = torch.as_tensor(kern_np[::-1].copy(), dtype=dtype, device=dev).view(1, 1, -1)
            pad = k_t.shape[-1] - 1
            wob = F.conv1d(F.pad(da_c, (pad, 0)), k_t).reshape(B, N, 3, T).permute(0, 3, 1, 2)
            a_body = a_body + wobble_gain * wob

        if mount_tilt_std_deg > 0.0:
            rv_m = torch.zeros((B, 1, N, 3), dtype=dtype, device=dev)
            sig_m = float(np.deg2rad(mount_tilt_std_deg))
            rv_m[..., 0] = torch.randn((B, 1, N), dtype=dtype, device=dev) * sig_m
            rv_m[..., 2] = torch.randn((B, 1, N), dtype=dtype, device=dev) * sig_m
            E_m = _rotvec_to_mat_torch(rv_m)
            R_tilted = torch.einsum("btnij,bunjk->btnik", R_bone, E_m)
            a_body = torch.einsum("bunji,btnj->btni", E_m, a_body)
        else:
            R_tilted = R_bone

        if dyn_tilt_std_deg > 0.0:
            sig_d = float(np.deg2rad(dyn_tilt_std_deg))
            k_len_d = max(5, int(round(2.0 / dt)))
            tau_arr = np.arange(k_len_d, dtype=np.float64) * dt
            ek = np.exp(-tau_arr / 0.6)
            ek = ek / np.sqrt(np.sum(ek * ek))
            ek_t = torch.as_tensor(ek[::-1].copy(), dtype=dtype, device=dev).view(1, 1, -1)
            raw = torch.randn((B * N * 2, 1, T), dtype=dtype, device=dev) * sig_d
            sm = F.conv1d(F.pad(raw, (k_len_d - 1, 0)), ek_t).reshape(B, N, 2, T).permute(0, 3, 1, 2)
            rv_d = torch.zeros((B, T, N, 3), dtype=dtype, device=dev)
            rv_d[..., 0] = sm[..., 0]
            rv_d[..., 2] = sm[..., 1]
            E_d = _rotvec_to_mat_torch(rv_d)
            g_w = torch.as_tensor(GRAVITY_WORLD, dtype=dtype, device=dev)
            g_leak = torch.einsum("btnji,j->btni", E_d, g_w) - g_w
            a_body = a_body + torch.einsum("btnji,btnj->btni", R_tilted, g_leak)
            R_tilted = torch.einsum("btnij,btnjk->btnik", E_d, R_tilted)

        if acc_noise_std > 0.0:
            a_body = a_body + torch.randn_like(a_body) * float(acc_noise_std)

        if drift_deg is not None:
            ang = torch.deg2rad(drift_deg.to(device=dev, dtype=dtype))
            c = torch.cos(ang)
            s = torch.sin(ang)
            z = torch.zeros_like(c)
            o = torch.ones_like(c)
            Y_d = torch.stack([
                torch.stack([c, z, s], dim=-1),
                torch.stack([z, o, z], dim=-1),
                torch.stack([-s, z, c], dim=-1),
            ], dim=-2)
            R_meas = torch.einsum("btnij,btnjk->btnik", Y_d, R_tilted)
        else:
            R_meas = R_tilted

        a_world_meas = torch.einsum("btnij,btnj->btni", R_meas, a_body)
        if unbatched:
            return {
                "R_meas": R_meas[0],
                "a_world_meas": a_world_meas[0],
                "a_body_meas": a_body[0],
                "a_rigid_body": a_rigid_body[0],
            }
        return {
            "R_meas": R_meas,
            "a_world_meas": a_world_meas,
            "a_body_meas": a_body,
            "a_rigid_body": a_rigid_body,
        }

    # --- NumPy path ---
    if rng is None:
        rng = np.random.default_rng()

    R_bone = np.asarray(R_bone, dtype=np.float64)
    a_rigid_body, _ = mesh_accel_transport(R_bone, a_joint_body, w_body, alpha_body, r_offset_body)
    a_body = a_rigid_body.copy()
    T, N = a_body.shape[:2]

    if wobble_gain > 0.0 and T >= 4:
        k_len_w = max(15, int(round(0.6 / dt)))
        kern = _build_wobble_kernel(dt=dt, freq_hz=wobble_freq_hz, zeta=wobble_zeta, k_len=k_len_w)
        da = np.zeros_like(a_body)
        da[1:] = a_body[1:] - a_body[:-1]
        wob = np.zeros_like(a_body)
        for n_i in range(N):
            for c_i in range(3):
                wob[:, n_i, c_i] = np.convolve(da[:, n_i, c_i], kern, mode="full")[:T]
        a_body = a_body + wobble_gain * wob

    if mount_tilt_std_deg > 0.0:
        rv_m = np.zeros((N, 3), dtype=np.float64)
        rv_m[:, 0] = rng.normal(0.0, np.deg2rad(mount_tilt_std_deg), size=N)
        rv_m[:, 2] = rng.normal(0.0, np.deg2rad(mount_tilt_std_deg), size=N)
        E_m = R.from_rotvec(rv_m).as_matrix()
        R_tilted = np.einsum("tnij,njk->tnik", R_bone, E_m)
        a_body = np.einsum("nji,tnj->tni", E_m, a_body)
    else:
        R_tilted = R_bone

    if dyn_tilt_std_deg > 0.0:
        alpha = 1.0 - np.exp(-dt / 0.6)
        raw_t = rng.normal(0.0, np.deg2rad(dyn_tilt_std_deg), size=(T, N, 2))
        dyn_t = np.zeros_like(raw_t)
        dyn_t[0] = raw_t[0]
        s_scale = np.sqrt(max(1.0 - (1.0 - alpha) ** 2, 1e-12))
        for k in range(1, T):
            dyn_t[k] = (1.0 - alpha) * dyn_t[k - 1] + s_scale * raw_t[k]
        rv_d = np.zeros((T, N, 3), dtype=np.float64)
        rv_d[:, :, 0] = dyn_t[:, :, 0]
        rv_d[:, :, 2] = dyn_t[:, :, 1]
        E_d = R.from_rotvec(rv_d.reshape(-1, 3)).as_matrix().reshape(T, N, 3, 3)
        g_leak = np.einsum("tnji,j->tni", E_d, GRAVITY_WORLD) - GRAVITY_WORLD[None, None, :]
        a_body = a_body + np.einsum("tnji,tnj->tni", R_tilted, g_leak)
        R_tilted = np.einsum("tnij,tnjk->tnik", E_d, R_tilted)

    if acc_noise_std > 0.0:
        a_body = a_body + rng.normal(0.0, acc_noise_std, size=a_body.shape)

    if drift_deg is not None:
        Y_d = rot_y_matrices_deg(drift_deg)
        R_meas = np.einsum("tnij,tnjk->tnik", Y_d, R_tilted)
    else:
        R_meas = R_tilted

    a_world_meas = np.einsum("tnij,tnj->tni", R_meas, a_body)
    return {
        "R_meas": R_meas,
        "a_world_meas": a_world_meas,
        "a_body_meas": a_body,
        "a_rigid_body": a_rigid_body,
    }


# ---------------------------------------------------------------------------
# Hardware Corruption Config & High-Fidelity ODE Wobble + Drift Pipeline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareCorruptionConfig:
    name: str = "tight_2deg"
    axial_shift_m: float = 0.06       # +-6 cm along bone +Y
    radial_shift_m: float = 0.03      # +-3 cm radial limb cylinder offset
    random_azimuth: bool = True       # full [-180, +180] deg around limb skin
    azimuth_jitter_deg: float = 180.0
    mount_tilt_deg: float = 2.0       # +-2 deg normal reset, +-10 deg stress
    mount_tilt_mode: str = "uniform"  # "uniform" or "gaussian"
    dyn_tilt_deg: float = 0.5         # VQF gravity-tilt leak (0.5 tight / 1.2 harsh)
    dyn_tilt_tau_s: float = 1.0
    wobble_enabled: bool = True
    wobble_freq_hz: tuple[float, float] = (6.0, 10.0)
    wobble_zeta: tuple[float, float] = (0.08, 0.20)
    wobble_accel_gain: float = 0.08
    wobble_rot_gain: float = 0.50
    wobble_rot_clip_deg: float = 2.5
    acc_noise_std: float = 0.08
    gyro_noise_std: float = 0.0


CORRUPTION_PRESETS: dict[str, HardwareCorruptionConfig] = {
    "tight_2deg": HardwareCorruptionConfig(
        name="tight_2deg",
        mount_tilt_deg=2.0,
        dyn_tilt_deg=0.5,
        wobble_enabled=True,
        acc_noise_std=0.08,
    ),
    "harsh_2deg": HardwareCorruptionConfig(
        name="harsh_2deg",
        mount_tilt_deg=2.0,
        dyn_tilt_deg=1.2,
        wobble_enabled=True,
        acc_noise_std=0.08,
    ),
    "large_mount_10deg": HardwareCorruptionConfig(
        name="large_mount_10deg",
        mount_tilt_deg=10.0,
        dyn_tilt_deg=0.5,
        wobble_enabled=True,
        acc_noise_std=0.08,
    ),
    "harsh_large_mount_10deg": HardwareCorruptionConfig(
        name="harsh_large_mount_10deg",
        mount_tilt_deg=10.0,
        dyn_tilt_deg=1.2,
        wobble_enabled=True,
        acc_noise_std=0.08,
    ),
    "clean_oracle": HardwareCorruptionConfig(
        name="clean_oracle",
        axial_shift_m=0.0,
        radial_shift_m=0.0,
        random_azimuth=False,
        azimuth_jitter_deg=0.0,
        mount_tilt_deg=0.0,
        dyn_tilt_deg=0.0,
        wobble_enabled=False,
        acc_noise_std=0.0,
        gyro_noise_std=0.0,
    ),
}


def sample_daily_strap_offsets(
    rng: np.random.Generator,
    cfg: HardwareCorruptionConfig,
    r_nom: np.ndarray = SENSOR_OFFSETS_BODY,
) -> np.ndarray:
    """Sample daily 3D cylindrical strap placement offsets r_true (9, 3) in meters."""
    r_nom = np.asarray(r_nom, dtype=np.float64).reshape(9, 3)
    if (
        cfg.axial_shift_m == 0.0
        and cfg.radial_shift_m == 0.0
        and not cfg.random_azimuth
        and cfg.azimuth_jitter_deg == 0.0
    ):
        return r_nom.copy()

    rho_nom = np.hypot(r_nom[:, 0], r_nom[:, 2])
    theta_nom = np.arctan2(r_nom[:, 2], r_nom[:, 0])
    y_nom = r_nom[:, 1]

    dy = rng.uniform(-cfg.axial_shift_m, cfg.axial_shift_m, size=9)
    drho = rng.uniform(-cfg.radial_shift_m, cfg.radial_shift_m, size=9)
    rho = np.clip(rho_nom + drho, 0.025, 0.165)

    if cfg.random_azimuth:
        theta = rng.uniform(-np.pi, np.pi, size=9)
    else:
        dth = np.deg2rad(rng.uniform(-cfg.azimuth_jitter_deg, cfg.azimuth_jitter_deg, size=9))
        theta = theta_nom + dth

    r_true = np.zeros((9, 3), dtype=np.float64)
    r_true[:, 0] = rho * np.cos(theta)
    r_true[:, 1] = y_nom + dy
    r_true[:, 2] = rho * np.sin(theta)
    return r_true


def sample_mount_tilt(
    rng: np.random.Generator,
    cfg: HardwareCorruptionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample fixed daily body-frame mounting roll/pitch error E_mount (9, 3, 3)."""
    if cfg.mount_tilt_deg <= 0.0:
        return (
            np.broadcast_to(np.eye(3, dtype=np.float64), (9, 3, 3)).copy(),
            np.zeros((9, 2), dtype=np.float64),
        )
    if cfg.mount_tilt_mode == "uniform":
        tilt_deg = rng.uniform(-cfg.mount_tilt_deg, cfg.mount_tilt_deg, size=(9, 2))
    else:
        tilt_deg = np.clip(
            rng.normal(0.0, cfg.mount_tilt_deg, size=(9, 2)),
            -2.5 * cfg.mount_tilt_deg,
            2.5 * cfg.mount_tilt_deg,
        )
    rv = np.zeros((9, 3), dtype=np.float64)
    rv[:, 0] = np.deg2rad(tilt_deg[:, 0])
    rv[:, 2] = np.deg2rad(tilt_deg[:, 1])
    return R.from_rotvec(rv).as_matrix(), tilt_deg


def simulate_soft_tissue_wobble(
    a_body_true: np.ndarray,
    alpha_body: np.ndarray,
    r_true: np.ndarray,
    dt: float,
    rng: np.random.Generator,
    cfg: HardwareCorruptionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytical ZOH 2nd-order mass-spring-damper ODE for 6-10 Hz soft-tissue wobble:
        x'' + 2 * zeta * wn * x' + wn^2 * x = f(t)
        f(t) = -gain * (a_body_true(t) + 0.5 * (alpha_body(t) x r_true))
    Unconditionally stable at both 25 Hz and 120+ Hz, strictly 0 at rest.
    """
    T, N = a_body_true.shape[:2]
    if not cfg.wobble_enabled or T < 2:
        return (
            np.zeros_like(a_body_true, dtype=np.float64),
            np.zeros_like(a_body_true, dtype=np.float64),
            np.zeros((N, 2), dtype=np.float64),
        )

    f_n = rng.uniform(cfg.wobble_freq_hz[0], cfg.wobble_freq_hz[1], size=N)
    zeta = rng.uniform(cfg.wobble_zeta[0], cfg.wobble_zeta[1], size=N)
    wn = 2.0 * np.pi * f_n
    wd = wn * np.sqrt(np.maximum(1.0 - zeta * zeta, 1e-4))
    decay = np.exp(-zeta * wn * dt)[:, None]
    c = np.cos(wd * dt)[:, None]
    s = np.sin(wd * dt)[:, None]
    wd_col = wd[:, None]
    zwn_col = (zeta * wn)[:, None]
    wn2_col = (wn * wn)[:, None]

    tang = np.cross(alpha_body, r_true[None, :, :])
    drive = -cfg.wobble_accel_gain * (a_body_true + 0.5 * tang)

    x = np.zeros((N, 3), dtype=np.float64)
    v = np.zeros((N, 3), dtype=np.float64)
    x_hist = np.zeros((T, N, 3), dtype=np.float64)
    a_wobble = np.zeros((T, N, 3), dtype=np.float64)

    for k in range(T):
        fk = drive[k]
        a_wobble[k] = fk - 2.0 * zwn_col * v - wn2_col * x
        x_hist[k] = x
        eq = fk / wn2_col
        y = x - eq
        y_next = decay * (c * y + ((zwn_col * y + v) / wd_col) * s)
        v_next = decay * (c * v - ((wn2_col * y + zwn_col * v) / wd_col) * s)
        x = y_next + eq
        v = v_next

    rho = np.maximum(np.hypot(r_true[:, 0], r_true[:, 2]), 0.04)[None, :, None]
    r_unit = r_true / np.maximum(np.linalg.norm(r_true, axis=-1, keepdims=True), 1e-3)
    rv_wobble = cfg.wobble_rot_gain * np.cross(r_unit[None, :, :], x_hist) / rho
    clip_rad = np.deg2rad(cfg.wobble_rot_clip_deg)
    rv_norm = np.linalg.norm(rv_wobble, axis=-1, keepdims=True)
    scale = np.minimum(1.0, clip_rad / np.maximum(rv_norm, 1e-9))
    rv_wobble = rv_wobble * scale

    return a_wobble, rv_wobble, np.stack([f_n, zeta], axis=-1)


def generate_nonlinear_drift(
    omega_body: np.ndarray,
    t: np.ndarray,
    rng: np.random.Generator | None = None,
    mode: str = "mixed",
    rate_deg_per_min: tuple[float, float] = (0.5, 2.0),
    init_offset_deg: np.ndarray | None = None,
) -> np.ndarray:
    """Generate smooth C^1 nonlinear motion-induced yaw drift (T, N) in degrees."""
    omega_body = np.asarray(omega_body, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    T, N = omega_body.shape[:2]

    if rng is None:
        rng = np.random.default_rng()

    drift = np.zeros((T, N), dtype=np.float64)
    if mode == "zero" or T <= 1:
        if init_offset_deg is not None:
            drift += np.asarray(init_offset_deg, dtype=np.float64)[None, :]
        return drift

    dt_arr = np.diff(t)
    dt_med = float(np.median(dt_arr))
    dur_min = max((t[-1] - t[0]) / 60.0, 1e-3)

    speed = np.linalg.norm(omega_body, axis=-1)
    alpha_b = 1.0 - np.exp(-dt_med / 1.5)
    burst = np.zeros_like(speed)
    burst[0] = speed[0]
    for k in range(1, T):
        burst[k] = (1.0 - alpha_b) * burst[k - 1] + alpha_b * speed[k]
    motion_drive = burst / (1.0 + burst / 3.0)
    m_scale = np.maximum(np.mean(motion_drive, axis=0, keepdims=True), 0.15)
    motion_norm = motion_drive / m_scale

    phi = np.exp(-dt_med / 45.0)
    sig_ou = np.sqrt(max(1.0 - phi * phi, 1e-12))
    ou = np.zeros((T, N), dtype=np.float64)
    ou[0] = rng.normal(0.0, 1.0, size=N)
    eps = rng.normal(0.0, 1.0, size=(T - 1, N))
    for k in range(1, T):
        ou[k] = phi * ou[k - 1] + sig_ou * eps[k - 1]

    lo_rate, hi_rate = float(rate_deg_per_min[0]), float(rate_deg_per_min[1])
    for i in range(N):
        m_i = ("monotonic" if rng.random() < 0.6 else "wander") if mode == "mixed" else mode
        target_rate = rng.uniform(lo_rate, hi_rate)
        sign = 1.0 if rng.random() < 0.5 else -1.0

        if m_i == "monotonic":
            mod = 0.70 * motion_norm[:, i] + 0.30 * (1.0 + 0.25 * np.tanh(ou[:, i]))
            mod = np.maximum(mod, 0.05)
            rate_dps = sign * (target_rate / 60.0) * (mod / np.mean(mod))
        elif m_i == "wander":
            w_act = 0.40 + 0.60 * motion_norm[:, i]
            raw_rate = ou[:, i] * w_act
            raw_int = np.zeros(T, dtype=np.float64)
            raw_int[1:] = np.cumsum(0.5 * (raw_rate[:-1] + raw_rate[1:]) * dt_arr)
            span_deg = max(float(np.ptp(raw_int)), 1e-6)
            rate_dps = raw_rate * ((target_rate * dur_min) / span_deg)
        else:
            raise ValueError(f"Unknown drift mode: {mode}")

        d_i = np.zeros(T, dtype=np.float64)
        d_i[1:] = np.cumsum(0.5 * (rate_dps[:-1] + rate_dps[1:]) * dt_arr)
        drift[:, i] = d_i

    if init_offset_deg is not None:
        drift += np.asarray(init_offset_deg, dtype=np.float64)[None, :]
    return drift


def generate_nonmonotonic_motion_drift(
    omega_body: np.ndarray,
    t: np.ndarray,
    rng: np.random.Generator,
    target_excursion_deg: tuple[float, float] = (8.0, 20.0),
    init_offset_deg: np.ndarray | None = None,
) -> np.ndarray:
    """Generate C^1-smooth non-monotonic motion-coupled yaw drift normalized to target_excursion_deg."""
    omega_body = np.asarray(omega_body, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    T, N = omega_body.shape[:2]
    drift = np.zeros((T, N), dtype=np.float64)
    if T <= 1:
        if init_offset_deg is not None:
            drift += np.asarray(init_offset_deg, dtype=np.float64)[None, :]
        return drift

    dt_arr = np.diff(t)
    dt_med = float(np.median(dt_arr))
    dur = max(float(t[-1] - t[0]), 1.0)

    speed = np.linalg.norm(omega_body, axis=-1)
    alpha_b = 1.0 - np.exp(-dt_med / 1.5)
    burst = np.zeros_like(speed)
    burst[0] = speed[0]
    for k in range(1, T):
        burst[k] = (1.0 - alpha_b) * burst[k - 1] + alpha_b * speed[k]
    motion_drive = burst / (1.0 + burst / 3.0)
    m_scale = np.maximum(np.mean(motion_drive, axis=0, keepdims=True), 0.15)
    motion_norm = motion_drive / m_scale

    phi = np.exp(-dt_med / 60.0)
    sig = np.sqrt(max(1.0 - phi * phi, 1e-12))
    ou = np.zeros((T, N), dtype=np.float64)
    ou[0] = rng.normal(0.0, 1.0, size=N)
    eps = rng.normal(0.0, 1.0, size=(T - 1, N))
    for k in range(1, T):
        ou[k] = phi * ou[k - 1] + sig * eps[k - 1]

    lo_ex, hi_ex = float(target_excursion_deg[0]), float(target_excursion_deg[1])
    tau_rel = (t - t[0]) / dur

    for i in range(N):
        target_ex = rng.uniform(lo_ex, hi_ex)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        phase = rng.uniform(0.0, 2.0 * np.pi)
        n_cycles = rng.uniform(0.65, 1.35)
        bias_wave = 0.45 * sign + 0.85 * np.sin(2.0 * np.pi * n_cycles * tau_rel + phase) + 0.55 * ou[:, i]
        w_act = 0.15 + 0.85 * motion_norm[:, i]
        raw_rate = bias_wave * w_act
        raw_int = np.zeros(T, dtype=np.float64)
        raw_int[1:] = np.cumsum(0.5 * (raw_rate[:-1] + raw_rate[1:]) * dt_arr)
        peak = max(float(np.max(np.abs(raw_int))), 1e-6)
        drift[:, i] = raw_int * (target_ex / peak)

    if init_offset_deg is not None:
        drift += np.asarray(init_offset_deg, dtype=np.float64)[None, :]
    return drift


def simulate_imu_stream(
    seg_R: np.ndarray,
    a_body_clean: np.ndarray,
    omega_body: np.ndarray,
    t: np.ndarray,
    rng: np.random.Generator | None = None,
    mount_tilt_std_deg: float = 2.0,
    dyn_tilt_std_deg: float = 0.35,
    acc_noise_std: float = 0.04,
    drift_mode: str = "mixed",
    drift_rate_deg_per_min: tuple[float, float] = (0.5, 2.0),
    init_offset_deg: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Fixed-offset IMU stream simulator (mount tilt + VQF tilt leak + white noise + yaw drift)."""
    if rng is None:
        rng = np.random.default_rng()

    seg_R = np.asarray(seg_R, dtype=np.float64)
    a_body_clean = np.asarray(a_body_clean, dtype=np.float64)
    T, N = seg_R.shape[:2]

    if mount_tilt_std_deg > 0.0:
        tilt_deg = rng.normal(0.0, mount_tilt_std_deg, size=(N, 2))
        rv_mount = np.zeros((N, 3), dtype=np.float64)
        rv_mount[:, 0] = np.deg2rad(tilt_deg[:, 0])
        rv_mount[:, 2] = np.deg2rad(tilt_deg[:, 1])
        E_mount = R.from_rotvec(rv_mount).as_matrix()
    else:
        tilt_deg = np.zeros((N, 2), dtype=np.float64)
        E_mount = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()

    R_tilted = np.einsum("tnij,njk->tnik", seg_R, E_mount)
    a_body_meas = np.einsum("nji,tnj->tni", E_mount, a_body_clean)

    if dyn_tilt_std_deg > 0.0:
        dt_med = float(np.median(np.diff(t))) if T > 1 else 0.2
        alpha = 1.0 - np.exp(-dt_med / 1.0)
        raw_t = rng.normal(0.0, np.deg2rad(dyn_tilt_std_deg), size=(T, N, 2))
        dyn_t = np.zeros_like(raw_t)
        dyn_t[0] = raw_t[0]
        s_scale = np.sqrt(max(1.0 - (1.0 - alpha) ** 2, 1e-12))
        for k in range(1, T):
            dyn_t[k] = (1.0 - alpha) * dyn_t[k - 1] + s_scale * raw_t[k]
        rv_dyn = np.zeros((T, N, 3), dtype=np.float64)
        rv_dyn[:, :, 0] = dyn_t[:, :, 0]
        rv_dyn[:, :, 2] = dyn_t[:, :, 1]
        E_dyn = R.from_rotvec(rv_dyn.reshape(-1, 3)).as_matrix().reshape(T, N, 3, 3)
        g_leak_world = np.einsum("tnji,j->tni", E_dyn, GRAVITY_WORLD) - GRAVITY_WORLD[None, None, :]
        a_body_meas = a_body_meas + np.einsum("tnji,tnj->tni", R_tilted, g_leak_world)
        R_tilted = np.einsum("tnij,tnjk->tnik", E_dyn, R_tilted)

    if acc_noise_std > 0.0:
        a_body_meas = a_body_meas + rng.normal(0.0, acc_noise_std, size=a_body_meas.shape)

    drift_deg = generate_nonlinear_drift(
        omega_body, t, rng=rng, mode=drift_mode,
        rate_deg_per_min=drift_rate_deg_per_min,
        init_offset_deg=init_offset_deg,
    )
    Y_drift = rot_y_matrices_deg(drift_deg)
    R_meas = np.einsum("tnij,tnjk->tnik", Y_drift, R_tilted)
    a_world_meas = np.einsum("tnij,tnj->tni", R_meas, a_body_meas)
    q_meas = mat_to_quat(R_meas)

    return {
        "q_meas": q_meas,
        "a_world_meas": a_world_meas.astype(np.float32),
        "a_body_meas": a_body_meas.astype(np.float32),
        "drift_deg": drift_deg.astype(np.float32),
        "mount_tilt_deg": tilt_deg.astype(np.float32),
    }


def corrupt_imu_stream(
    clip: dict[str, Any],
    cfg: HardwareCorruptionConfig | str = "tight_2deg",
    rng: np.random.Generator | None = None,
    drift_mode: str = "constant",
    init_offset_deg: np.ndarray | None = None,
    target_excursion_deg: tuple[float, float] = (8.0, 20.0),
    r_true_override: np.ndarray | None = None,
    mount_override: tuple[np.ndarray, np.ndarray] | None = None,
    sl: slice | None = None,
) -> dict[str, Any]:
    """Full realistic virtual-IMU pipeline (works at BOTH native 120 Hz and 25 Hz):
      1. Daily 3D cylindrical strap placement r_true (+-6 cm axial, +-3 cm radial, random azimuth).
      2. Rigid-body transport: a_body_true = a_joint_body + alpha x r_true + w x (w x r_true).
      3. Lightly damped 6-10 Hz soft-tissue strap wobble (ZOH ODE + <=2.5 deg surface rock).
      4. Fixed body-frame mounting tilt E_mount (+-2 deg normal, +-10 deg stress).
      5. Correlated VQF dynamic gravity-tilt leak E_dyn(t) (OU tau=1.0 s).
      6. White accelerometer (and optional gyro) noise.
      7. World-+Y yaw drift (zero / constant / mixed / nonmonotonic_8_20).
    """
    if isinstance(cfg, str):
        cfg = CORRUPTION_PRESETS[cfg]
    if rng is None:
        rng = np.random.default_rng()
    if sl is None:
        sl = slice(None)

    if "R" in clip:
        seg_R = np.asarray(clip["R"][sl], dtype=np.float64)
    else:
        seg_R = quat_to_mat(clip["q"][sl])

    a_joint_body = np.asarray(clip["a_joint_body"][sl], dtype=np.float64)
    w_body = np.asarray(clip["w_body"][sl], dtype=np.float64)
    alpha_body = np.asarray(clip["alpha_body"][sl], dtype=np.float64)
    v_nat = np.asarray(clip["v"][sl], dtype=np.float32)
    v_acc = np.asarray(clip["v_acc"][sl], dtype=np.float32)
    acc_valid = np.asarray(clip["acc_valid"][sl], dtype=bool)
    t = np.asarray(clip["t"][sl], dtype=np.float64)
    t = t - t[0] if len(t) > 0 else t
    dt = float(clip.get("dt", np.median(np.diff(t)) if len(t) > 1 else 0.04))
    fs_hz = float(clip.get("fs_hz", 1.0 / dt))
    r_nom = np.asarray(clip.get("r_nom", SENSOR_OFFSETS_BODY), dtype=np.float64)
    T, N = seg_R.shape[:2]

    if r_true_override is not None:
        r_true = np.asarray(r_true_override, dtype=np.float64).reshape(9, 3)
    else:
        r_true = sample_daily_strap_offsets(rng, cfg, r_nom=r_nom)

    a_body_true = rigid_body_sensor_accel(a_joint_body, w_body, alpha_body, r_true)

    a_wobble, rv_wobble, wobble_meta = simulate_soft_tissue_wobble(
        a_body_true, alpha_body, r_true, dt, rng, cfg
    )
    if cfg.wobble_enabled and T >= 2:
        E_wob = R.from_rotvec(rv_wobble.reshape(-1, 3)).as_matrix().reshape(T, N, 3, 3)
        R_wob = np.einsum("tnij,tnjk->tnik", seg_R, E_wob)
        a_body_wob = np.einsum("tnji,tnj->tni", E_wob, a_body_true + a_wobble)
    else:
        R_wob = seg_R.copy()
        a_body_wob = a_body_true.copy()

    if mount_override is not None:
        E_mount, mount_tilt_deg = mount_override
    else:
        E_mount, mount_tilt_deg = sample_mount_tilt(rng, cfg)
    R_tilted = np.einsum("tnij,njk->tnik", R_wob, E_mount)
    a_body_meas = np.einsum("nji,tnj->tni", E_mount, a_body_wob)
    w_body_meas = np.einsum("nji,tnj->tni", E_mount, w_body)

    if cfg.dyn_tilt_deg > 0.0 and T >= 1:
        dt_med = float(np.median(np.diff(t))) if T > 1 else dt
        alpha_d = 1.0 - np.exp(-dt_med / cfg.dyn_tilt_tau_s)
        raw_t = rng.normal(0.0, np.deg2rad(cfg.dyn_tilt_deg), size=(T, N, 2))
        dyn_t = np.zeros_like(raw_t)
        dyn_t[0] = raw_t[0]
        s_scale = np.sqrt(max(1.0 - (1.0 - alpha_d) ** 2, 1e-12))
        for k in range(1, T):
            dyn_t[k] = (1.0 - alpha_d) * dyn_t[k - 1] + s_scale * raw_t[k]
        rv_dyn = np.zeros((T, N, 3), dtype=np.float64)
        rv_dyn[:, :, 0] = dyn_t[:, :, 0]
        rv_dyn[:, :, 2] = dyn_t[:, :, 1]
        E_dyn = R.from_rotvec(rv_dyn.reshape(-1, 3)).as_matrix().reshape(T, N, 3, 3)
        g_leak_world = np.einsum("tnji,j->tni", E_dyn, GRAVITY_WORLD) - GRAVITY_WORLD[None, None, :]
        a_body_meas = a_body_meas + np.einsum("tnji,tnj->tni", R_tilted, g_leak_world)
        R_tilted = np.einsum("tnij,tnjk->tnik", E_dyn, R_tilted)

    if cfg.acc_noise_std > 0.0:
        a_body_meas = a_body_meas + rng.normal(0.0, cfg.acc_noise_std, size=a_body_meas.shape)
    if cfg.gyro_noise_std > 0.0:
        w_body_meas = w_body_meas + rng.normal(0.0, cfg.gyro_noise_std, size=w_body_meas.shape)

    if drift_mode == "zero":
        drift_deg = np.zeros((T, N), dtype=np.float64)
    elif drift_mode == "constant":
        if init_offset_deg is None:
            drift_deg = np.zeros((T, N), dtype=np.float64)
        else:
            drift_deg = np.broadcast_to(
                np.asarray(init_offset_deg, dtype=np.float64)[None, :], (T, N)
            ).copy()
    elif drift_mode == "nonmonotonic_8_20":
        drift_deg = generate_nonmonotonic_motion_drift(
            w_body, t, rng=rng,
            target_excursion_deg=target_excursion_deg,
            init_offset_deg=init_offset_deg,
        )
    elif drift_mode in ("mixed", "monotonic", "wander"):
        drift_deg = generate_nonlinear_drift(
            w_body, t, rng=rng, mode=drift_mode,
            init_offset_deg=init_offset_deg,
        )
    else:
        raise ValueError(f"Unknown drift_mode: {drift_mode}")

    Y_drift = rot_y_matrices_deg(drift_deg)
    R_meas = np.einsum("tnij,tnjk->tnik", Y_drift, R_tilted)
    a_world_meas = np.einsum("tnij,tnj->tni", R_meas, a_body_meas)
    q_meas = mat_to_quat(R_meas)

    if not np.all(acc_valid):
        a_body_meas[~acc_valid] = 0.0
        a_world_meas[~acc_valid] = 0.0
        v_acc = v_acc.copy()
        v_acc[~acc_valid] = 0.0

    r_true_sensor = np.einsum("nji,nj->ni", E_mount, r_true)

    out = {
        "q": q_meas,
        "R": R_meas.astype(np.float32),
        "v": v_nat,
        "a_body": a_body_meas.astype(np.float32),
        "a_world": a_world_meas.astype(np.float32),
        "w_body": w_body_meas.astype(np.float32),
        "v_acc": v_acc.astype(np.float32),
        "acc_valid": acc_valid,
        "t": t,
        "fs_hz": fs_hz,
        "dt": dt,
        "r_nom": r_nom.astype(np.float64),
        "_gt": {
            "drift_deg": drift_deg.astype(np.float64),
            "r_true": r_true,
            "r_true_sensor": r_true_sensor,
            "E_mount": E_mount,
            "mount_tilt_deg": mount_tilt_deg,
            "wobble_meta": wobble_meta,
            "wobble_rms_mps2": float(np.sqrt(np.mean(a_wobble ** 2))) if T > 0 else 0.0,
        },
    }
    if "bone_len" in clip:
        out["bone_len"] = clip["bone_len"]
    return out


corrupt_25hz_stream = corrupt_imu_stream


def simulate_bvh_imu(
    bvh_path: str | Path,
    preset: str | HardwareCorruptionConfig = "tight_2deg",
    target_fs: float | None = None,
    lp_cutoff_hz: float | None = None,
    skeleton: str = "auto",
    drop_frame0: bool = True,
    drift_mode: str = "zero",
    init_offset_deg: np.ndarray | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """One-call BVH -> realistic virtual SlimeVR IMU simulator (native high-rate or 25 Hz)."""
    kin = load_bvh_kinematics(
        bvh_path=bvh_path,
        target_fs=target_fs,
        lp_cutoff_hz=lp_cutoff_hz,
        skeleton=skeleton,
        drop_frame0=drop_frame0,
    )
    rng = np.random.default_rng(seed)
    return corrupt_imu_stream(
        kin,
        cfg=preset,
        rng=rng,
        drift_mode=drift_mode,
        init_offset_deg=init_offset_deg,
    )


def load_5hz_view(npz_path: str | Path, splits: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Zero-duplication 5 Hz orientation-only view via ::5 stride slice of *_25hz_kin.npz."""
    with np.load(npz_path, allow_pickle=False) as z:
        starts = z["clip_starts"]
        ends = z["clip_ends"]
        clip_splits = z["clip_splits"]
        clip_names = z["clip_names"]
        q_all = z["q"]
        v_all = z["v"]
        t_all = z["t"]

    qs, vs, ts = [], [], []
    new_starts, new_ends, kept_names, kept_splits = [], [], [], []
    cur = 0
    for i in range(len(starts)):
        sp = str(clip_splits[i])
        if splits is not None and sp not in splits:
            continue
        s, e = int(starts[i]), int(ends[i])
        qi = q_all[s:e:5]
        vi = v_all[s:e:5]
        ti = t_all[s:e:5]
        n = len(qi)
        if n == 0:
            continue
        qs.append(qi)
        vs.append(vi)
        ts.append(ti)
        new_starts.append(cur)
        new_ends.append(cur + n)
        kept_names.append(str(clip_names[i]))
        kept_splits.append(sp)
        cur += n

    return {
        "q": np.concatenate(qs, axis=0) if qs else np.zeros((0, 9, 4), dtype=np.float32),
        "v": np.concatenate(vs, axis=0) if vs else np.zeros((0, 3, 7), dtype=np.float32),
        "t": np.concatenate(ts, axis=0) if ts else np.zeros((0,), dtype=np.float64),
        "clip_starts": np.array(new_starts, dtype=np.int64),
        "clip_ends": np.array(new_ends, dtype=np.int64),
        "clip_names": np.array(kept_names),
        "clip_splits": np.array(kept_splits),
        "fs_hz": np.float64(5.0),
    }


# ---------------------------------------------------------------------------
# Verification Self-Test (200 Hz Analytical, 120 Hz Native, 25 Hz LP, ZOH Wobble)
# ---------------------------------------------------------------------------

def _make_synthetic_cmu_bvh_text(n_frames_motion: int = 240, fs_hz: float = 120.0) -> str:
    """Create a valid minimal 31-joint CMU-schema BVH ASCII text with synthetic frame-0 T-pose."""
    lines = [
        "HIERARCHY",
        "ROOT Hips",
        "{",
        "  OFFSET 0.00 0.00 0.00",
        "  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation",
        "  JOINT LeftUpLeg",
        "  {",
        "    OFFSET 2.0 0.0 0.0",
        "    CHANNELS 3 Zrotation Xrotation Yrotation",
        "    JOINT LeftLeg",
        "    {",
        "      OFFSET 2.5 -7.5 0.0",
        "      CHANNELS 3 Zrotation Xrotation Yrotation",
        "      JOINT LeftFoot",
        "      {",
        "        OFFSET 0.0 -7.2 0.0",
        "        CHANNELS 3 Zrotation Xrotation Yrotation",
        "        End Site",
        "        {",
        "          OFFSET 0.0 -1.0 2.0",
        "        }",
        "      }",
        "    }",
        "  }",
        "  JOINT RightUpLeg",
        "  {",
        "    OFFSET -2.0 0.0 0.0",
        "    CHANNELS 3 Zrotation Xrotation Yrotation",
        "    JOINT RightLeg",
        "    {",
        "      OFFSET -2.5 -7.5 0.0",
        "      CHANNELS 3 Zrotation Xrotation Yrotation",
        "      JOINT RightFoot",
        "      {",
        "        OFFSET 0.0 -7.2 0.0",
        "        CHANNELS 3 Zrotation Xrotation Yrotation",
        "        End Site",
        "        {",
        "          OFFSET 0.0 -1.0 2.0",
        "        }",
        "      }",
        "    }",
        "  }",
        "  JOINT Spine",
        "  {",
        "    OFFSET 0.0 3.0 0.0",
        "    CHANNELS 3 Zrotation Xrotation Yrotation",
        "    JOINT Spine1",
        "    {",
        "      OFFSET 0.0 3.5 0.0",
        "      CHANNELS 3 Zrotation Xrotation Yrotation",
        "      JOINT Neck1",
        "      {",
        "        OFFSET 0.0 2.5 0.0",
        "        CHANNELS 3 Zrotation Xrotation Yrotation",
        "        JOINT Head",
        "        {",
        "          OFFSET 0.0 2.0 0.0",
        "          CHANNELS 3 Zrotation Xrotation Yrotation",
        "          End Site",
        "          {",
        "            OFFSET 0.0 1.5 0.0",
        "          }",
        "        }",
        "      }",
        "      JOINT LeftArm",
        "      {",
        "        OFFSET 3.0 2.0 0.0",
        "        CHANNELS 3 Zrotation Xrotation Yrotation",
        "        JOINT LeftForeArm",
        "        {",
        "          OFFSET 5.0 0.0 0.0",
        "          CHANNELS 3 Zrotation Xrotation Yrotation",
        "          JOINT LeftHand",
        "          {",
        "            OFFSET 4.5 0.0 0.0",
        "            CHANNELS 3 Zrotation Xrotation Yrotation",
        "            End Site",
        "            {",
        "              OFFSET 1.0 0.0 0.0",
        "            }",
        "          }",
        "        }",
        "      }",
        "      JOINT RightArm",
        "      {",
        "        OFFSET -3.0 2.0 0.0",
        "        CHANNELS 3 Zrotation Xrotation Yrotation",
        "        JOINT RightForeArm",
        "        {",
        "          OFFSET -5.0 0.0 0.0",
        "          CHANNELS 3 Zrotation Xrotation Yrotation",
        "          JOINT RightHand",
        "          {",
        "            OFFSET -4.5 0.0 0.0",
        "            CHANNELS 3 Zrotation Xrotation Yrotation",
        "            End Site",
        "            {",
        "              OFFSET -1.0 0.0 0.0",
        "            }",
        "          }",
        "        }",
        "      }",
        "    }",
        "  }",
        "}",
        "MOTION",
        f"Frames: {n_frames_motion + 1}",
        f"Frame Time: {1.0 / fs_hz:.7f}",
    ]
    n_rot_joints = 16
    # Frame 0: deliberately huge synthetic T-pose jump at root Y=0
    lines.append("0.0 0.0 0.0 " + " ".join(["0.0"] * (3 + 3 * n_rot_joints)))
    dt = 1.0 / fs_hz
    for k in range(n_frames_motion):
        tk = k * dt
        px = 6.0 * np.sin(2.0 * np.pi * 0.5 * tk)
        py = 17.5 + 1.0 * np.cos(2.0 * np.pi * 1.0 * tk)
        pz = 8.0 * np.sin(2.0 * np.pi * 0.3 * tk)
        hy = 25.0 * np.sin(2.0 * np.pi * 0.4 * tk)
        knee = 25.0 * (0.5 - 0.5 * np.cos(2.0 * np.pi * 1.2 * tk))
        arm = 30.0 * np.sin(2.0 * np.pi * 1.1 * tk)
        vals = [px, py, pz, 0.0, hy, 0.0]
        # 16 child joints (Z X Y Euler): knee bend is +X on LeftLeg/RightLeg
        for j_idx in range(n_rot_joints):
            if j_idx == 1:  # LeftLeg
                vals.extend([0.0, knee, 0.0])
            elif j_idx == 4:  # RightLeg
                vals.extend([0.0, knee, 0.0])
            elif j_idx == 10:  # LeftArm
                vals.extend([arm, 0.0, 0.0])
            elif j_idx == 13:  # RightArm
                vals.extend([-arm, 0.0, 0.0])
            else:
                vals.extend([0.0, 0.0, 0.0])
        lines.append(" ".join(f"{v:.5f}" for v in vals))
    return "\n".join(lines) + "\n"


def run_self_test() -> None:
    """Verify 200 Hz analytical transport, 120 Hz native FK + ODE corruption,
    120 -> 25 Hz resampling, 30 -> 25 Hz / 100 -> 25 Hz parity, and still-frame zero wobble.
    """
    rng = np.random.default_rng(7)
    r_rand = rng.uniform(-0.35, 0.35, size=(9, 3))

    # 1. Exact 200 Hz unfiltered rigid-body transport identity
    dt_hi = 1.0 / 200.0
    t_hi = np.arange(2000, dtype=np.float64) * dt_hi
    p_j = np.stack([
        0.30 * np.sin(2.0 * t_hi),
        0.90 + 0.10 * np.cos(3.0 * t_hi),
        0.20 * np.sin(1.5 * t_hi),
    ], axis=-1)
    eul = np.stack([
        0.50 * np.sin(2.2 * t_hi),
        0.70 * np.cos(1.7 * t_hi),
        0.35 * np.sin(2.6 * t_hi),
    ], axis=-1)
    R_hi = R.from_euler("YXZ", eul, degrees=False).as_matrix()
    seg_p = np.broadcast_to(p_j[:, None, :], (len(t_hi), 9, 3)).copy()
    seg_R = np.broadcast_to(R_hi[:, None, :, :], (len(t_hi), 9, 3, 3)).copy()
    p_sh = seg_p + np.einsum("tnij,nj->tni", seg_R, r_rand)
    a_dir_b = np.einsum("tnji,tnj->tni", seg_R, _diff2_central(p_sh, dt_hi))
    a_jb = np.einsum("tnji,tnj->tni", seg_R, _diff2_central(seg_p, dt_hi))
    wb, alb = compute_body_omega_and_alpha_highrate(seg_R, dt_hi, lp_cutoff_hz=None)
    a_tr_b, _ = mesh_accel_transport(seg_R, a_jb, wb, alb, r_rand)
    err_exact = float(np.max(np.abs(a_tr_b[10:-10] - a_dir_b[10:-10])))
    print(f"[SELF-TEST exact 200 Hz] max|transport - direct| = {err_exact:.6e} m/s^2")
    assert err_exact < 1e-3, f"Exact rigid-body error >= 1e-3: {err_exact}"

    # 2. 120 Hz -> 25 Hz, 100 Hz -> 25 Hz, 30 Hz -> 25 Hz, AND 120 Hz native pass-through
    for fs_in, target_fs, lp_hz in [
        (120.0, None, None),
        (120.0, 25.0, 8.0),
        (100.0, 25.0, 8.0),
        (30.0, 25.0, 8.0),
    ]:
        dt = 1.0 / fs_in
        T = int(20.0 * fs_in)
        t = np.arange(T, dtype=np.float64) * dt
        p_j = np.stack([
            0.35 * np.sin(2.0 * np.pi * 0.6 * t),
            0.95 + 0.12 * np.cos(2.0 * np.pi * 0.9 * t),
            0.25 * np.sin(2.0 * np.pi * 0.45 * t),
        ], axis=-1)
        eul = np.stack([
            0.55 * np.sin(2.0 * np.pi * 0.7 * t),
            0.80 * np.cos(2.0 * np.pi * 0.5 * t),
            0.40 * np.sin(2.0 * np.pi * 0.85 * t + 0.4),
        ], axis=-1)
        Rm = R.from_euler("YXZ", eul, degrees=False).as_matrix()
        sp = np.broadcast_to(p_j[:, None, :], (T, 9, 3)).copy()
        sR = np.broadcast_to(Rm[:, None, :, :], (T, 9, 3, 3)).copy()
        np_ = np.broadcast_to(p_j[:, None, :], (T, 3, 3)).copy()
        nR = np.broadcast_to(Rm[:, None, :, :], (T, 3, 3, 3)).copy()

        kin = compute_joint_kinematics(sp, sR, np_, nR, dt_in=dt, target_fs=target_fs, lp_cutoff_hz=lp_hz)
        Rk = quat_to_mat(kin["q"])
        a_tr_b, _ = mesh_accel_transport(Rk, kin["a_joint_body"], kin["w_body"], kin["alpha_body"], r_rand)

        p_shifted = sp + np.einsum("tnij,nj->tni", sR, r_rand)
        a_dir_w = _diff2_central(p_shifted, dt)
        if lp_hz is not None and lp_hz < 0.49 * fs_in:
            sos_ref = butter(4, lp_hz, btype="low", fs=fs_in, output="sos")
            a_dir_w = sosfiltfilt(sos_ref, a_dir_w, axis=0)
        a_dir_b = np.einsum("tnji,tnj->tni", sR, a_dir_w)
        a_ref = CubicSpline(t, a_dir_b, axis=0)(kin["t"]) if target_fs is not None else a_dir_b
        pad = 20 if target_fs is None else 40
        err_b = float(np.max(np.abs(a_tr_b[pad:-pad] - a_ref[pad:-pad])))
        print(f"[SELF-TEST {fs_in:5.1f} Hz -> {kin['fs_hz']:5.1f} Hz (lp={lp_hz})] max_err_body={err_b:.6e} m/s^2")
        assert err_b < 5e-2

    # 3. Synthetic 120 Hz CMU BVH test (both native 120 Hz and 25 Hz + ZOH wobble + daily strap)
    cmu_text = _make_synthetic_cmu_bvh_text(n_frames_motion=360, fs_hz=120.0)
    joints, arr, ft = parse_bvh_text(cmu_text)
    assert len(arr) == 361 and abs(ft - 1.0 / 120.0) < 1e-6
    seg = extract_cmu_segments(joints, arr, ft, drop_frame0=True)
    assert len(seg["seg_p"]) == 360
    assert 0.20 < float(seg["bone_len"][3]) < 0.70

    kin120 = compute_joint_kinematics(
        seg["seg_p"], seg["seg_R"], seg["nat_p"], seg["nat_R"],
        dt_in=seg["dt"], target_fs=None, lp_cutoff_hz=None,
    )
    kin120["R"] = quat_to_mat(kin120["q"])
    kin25 = compute_joint_kinematics_25hz(
        seg["seg_p"], seg["seg_R"], seg["nat_p"], seg["nat_R"],
        dt_in=seg["dt"], target_fs=25.0, lp_cutoff_hz=8.0,
    )
    kin25["R"] = quat_to_mat(kin25["q"])
    assert abs(kin120["fs_hz"] - 120.0) < 1e-6 and len(kin120["q"]) == 360
    assert abs(kin25["fs_hz"] - 25.0) < 1e-6 and len(kin25["q"]) == 75

    sim120 = corrupt_imu_stream(kin120, cfg="tight_2deg", rng=np.random.default_rng(11), drift_mode="nonmonotonic_8_20")
    sim25 = corrupt_imu_stream(kin25, cfg="harsh_2deg", rng=np.random.default_rng(12), drift_mode="constant", init_offset_deg=np.full(9, 15.0))
    assert sim120["q"].shape == (360, 9, 4) and sim120["a_body"].shape == (360, 9, 3)
    assert sim25["q"].shape == (75, 9, 4) and sim25["_gt"]["wobble_rms_mps2"] > 0.0

    # Zero-still check for analytical ZOH wobble
    z_a = np.zeros((100, 9, 3), dtype=np.float64)
    a_wob_still, rv_wob_still, _ = simulate_soft_tissue_wobble(
        z_a, z_a, SENSOR_OFFSETS_BODY, 0.04, np.random.default_rng(1), CORRUPTION_PRESETS["tight_2deg"]
    )
    assert float(np.max(np.abs(a_wob_still))) == 0.0 and float(np.max(np.abs(rv_wob_still))) == 0.0

    # 4. PyTorch parity check if torch is available
    global torch, F, _HAS_TORCH
    try:
        import torch as _torch_main
        import torch.nn.functional as _F_main
        torch, F, _HAS_TORCH = _torch_main, _F_main, True
    except ImportError:
        pass
    if _HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        R_t = torch.as_tensor(kin25["R"], dtype=torch.float32, device=dev)
        aj_t = torch.as_tensor(kin25["a_joint_body"], dtype=torch.float32, device=dev)
        w_t = torch.as_tensor(kin25["w_body"], dtype=torch.float32, device=dev)
        al_t = torch.as_tensor(kin25["alpha_body"], dtype=torch.float32, device=dev)
        r_t = torch.as_tensor(r_rand, dtype=torch.float32, device=dev)
        ab_pt, _ = mesh_accel_transport(R_t, aj_t, w_t, al_t, r_t)
        ab_np, _ = mesh_accel_transport(kin25["R"], kin25["a_joint_body"], kin25["w_body"], kin25["alpha_body"], r_rand)
        pt_diff = float(np.max(np.abs(ab_pt.cpu().numpy() - ab_np)))
        print(f"[SELF-TEST PyTorch ({dev})] max|torch - numpy| = {pt_diff:.6e} m/s^2")
        assert pt_diff < 1e-5
        sim_t = simulate_mesh_imu(R_t, aj_t, w_t, al_t, r_t, dt=0.04)
        assert sim_t["a_world_meas"].shape == aj_t.shape

    print("[SELF-TEST] ALL CHECKS PASSED (120 Hz native + 25 Hz + 200 Hz analytical + ZOH wobble).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Virtual SlimeVR IMU simulator from BVH motion.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in verification tests.")
    ap.add_argument("--bvh", type=Path, default=None, help="Optional BVH path to inspect/simulate.")
    ap.add_argument("--target-fs", type=float, default=None, help="Target sample rate Hz (default: native).")
    ap.add_argument("--lp-hz", type=float, default=None, help="Optional Butterworth LP cutoff Hz.")
    ap.add_argument("--preset", type=str, default="tight_2deg", choices=sorted(CORRUPTION_PRESETS.keys()))
    args = ap.parse_args()

    if args.bvh is not None:
        out = simulate_bvh_imu(
            args.bvh,
            preset=args.preset,
            target_fs=args.target_fs,
            lp_cutoff_hz=args.lp_hz,
        )
        print(
            f"Simulated {args.bvh.name}: frames={len(out['q'])}, fs={out['fs_hz']:.1f}Hz, "
            f"rms_a_world={np.sqrt(np.mean(np.sum(out['a_world']**2, -1), 0)).round(2)}"
        )
    else:
        run_self_test()
