"""Render a 2x4 MoCap Showcase GIF & Preview PNG from standard CMU BVH files.

Pure ASCII, self-contained, zero dependencies on `to_delete/`.
Compatible with standard CMU Graphics Lab BVH files (`HIERARCHY` + `MOTION`,
arbitrary native fps resampled via exact SLERP / linear interpolation to 20 fps).

Visual style:
  - Dark-slate navy palette (`#081e30`) with clean 25 cm floor grid only (no walls/axes)
  - 45 deg 3/4 viewpoint, tight per-panel framing without head or foot clipping
  - Single 1-line header: `MotionCap - <Official Dataset Name>`
  - 2 rows x 4 columns (8 clips x 5.0 s @ 20 fps = 100 frames, smooth loop)
  - Clean per-box title only: `<clip name> (<t0>..t1 s)`
  - Full articulated bones (including arms and hands) + subtle translucent anatomical
    body silhouette (`alpha ~ 0.16`)
  - All 9 rectangular SlimeVR tracker boxes (`HIP`, `WAIST`, `CHEST`, `L/R_THIGH`,
    `L/R_SHIN`, `L/R_UPPER_ARM`) at realistic skin-surface offsets with filled top
    sticker plates colored by tracker identity + single-row bottom color key.

Usage:
  python tools/render_mocap_grid_gif.py --self-test
  python tools/render_mocap_grid_gif.py --input-dir <BVH_DIR> --out-gif <OUT.gif>
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Paths & Palette Constants
# ---------------------------------------------------------------------------
TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
DEFAULT_SELFTEST_PNG = (
    PROJ_ROOT / "to_delete" / "exp_kalman_multibody_filter" / "mocap_grid_selftest.png"
)

BG_HEX = "#081e30"
GRID_HEX = "#16324c"
DIVIDER_HEX = "#132c43"
TITLE_HEX = "#e2eef8"
SUBTITLE_HEX = "#a7c7e2"
STANCE_HEX = "#38bdf8"
SKIN_RGBA = (147 / 255.0, 197 / 255.0, 253 / 255.0, 0.16)
SKIN_EDGE_RGBA = (186 / 255.0, 230 / 255.0, 253 / 255.0, 0.24)
TETHER_HEX = "#5c89a6"

BONE_COLORS = {
    "HEAD": "#ffd700",
    "NECK": "#c0c0c0",
    "UPPER_CHEST": "#7fff00",
    "CHEST": "#800080",
    "WAIST": "#ef4444",
    "HIP": "#ffa500",
    "LEFT_HIP": "#f4a4b8",
    "RIGHT_HIP": "#f4a4b8",
    "LEFT_UPPER_LEG": "#7fff00",
    "RIGHT_UPPER_LEG": "#7fff00",
    "LEFT_LOWER_LEG": "#14b8a6",
    "RIGHT_LOWER_LEG": "#14b8a6",
    "LEFT_FOOT": "#ffd700",
    "RIGHT_FOOT": "#ffd700",
    "LEFT_SHOULDER": "#22d3ee",
    "RIGHT_SHOULDER": "#22d3ee",
    "LEFT_UPPER_ARM": "#cd5c5c",
    "RIGHT_UPPER_ARM": "#cd5c5c",
    "LEFT_LOWER_ARM": "#ef4444",
    "RIGHT_LOWER_ARM": "#ef4444",
    "LEFT_HAND": "#fb923c",
    "RIGHT_HAND": "#fb923c",
}

TRACKER_NAMES = [
    "HIP",
    "WAIST",
    "CHEST",
    "L_THIGH",
    "R_THIGH",
    "L_SHIN",
    "R_SHIN",
    "L_UPPER_ARM",
    "R_UPPER_ARM",
]

TRACKER_COLORS = [
    "#1d7ed6",  # 0 HIP         - Vivid Blue
    "#d95319",  # 1 WAIST       - Vivid Orange
    "#edb120",  # 2 CHEST       - Vivid Gold
    "#9b4dca",  # 3 L_THIGH     - Vivid Purple
    "#77ac30",  # 4 R_THIGH     - Lime Green
    "#4dbeee",  # 5 L_SHIN      - Sky Cyan
    "#e02848",  # 6 R_SHIN      - Crimson Red
    "#ff55e0",  # 7 L_UPPER_ARM - Vivid Magenta
    "#22ee88",  # 8 R_UPPER_ARM - Bright Mint
]

# Physical 3D SlimeVR tracker box dimensions (scaled ~1.25x for 2x4 readability)
_BX, _BY, _BZ = 0.026, 0.037, 0.0115
BOX_VERTS = np.array([
    [-_BX, -_BY, -_BZ],
    [+_BX, -_BY, -_BZ],
    [+_BX, +_BY, -_BZ],
    [-_BX, +_BY, -_BZ],
    [-_BX, -_BY, +_BZ],
    [+_BX, -_BY, +_BZ],
    [+_BX, +_BY, +_BZ],
    [-_BX, +_BY, +_BZ],
], dtype=np.float64)
BOX_FACES = [
    (0, 3, 2, 1),  # -Z skin side
    (4, 5, 6, 7),  # +Z outward top sticker face
    (0, 1, 5, 4),  # -Y bottom
    (3, 7, 6, 2),  # +Y top
    (0, 4, 7, 3),  # -X left
    (1, 2, 6, 5),  # +X right
]
BOX_NORMALS = np.array([
    [0.0, 0.0, -1.0],
    [0.0, 0.0, +1.0],
    [0.0, -1.0, 0.0],
    [0.0, +1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [+1.0, 0.0, 0.0],
], dtype=np.float64)
_FX, _FY, _FZ = 0.0195, 0.0285, 0.0121
STICKER_PLATE_POSZ = np.array([
    [-_FX, -_FY, +_FZ],
    [+_FX, -_FY, +_FZ],
    [+_FX, +_FY, +_FZ],
    [-_FX, +_FY, +_FZ],
], dtype=np.float64)
BOX_BODY_BASE = np.array([0x14, 0x2d, 0x3e], dtype=np.float64) / 255.0

# Real learned Nikki strap offsets (SlimeVR bone-local edge u_p, u_c in meters)
# Read-only fallback matching %APPDATA%/dev.slimevr.SlimeVR/ik_heading_config.yml
# (L_SH / R_SH child endpoints use front-outer ankle placement: -Z=front, L=-X outer, R=+X outer).
NIKKI_DEFAULT_SAVED_STRAP_OFFSETS: dict[str, list[float]] = {
    "HIP->WAIST": [-0.008571528791477965, 0.026807178086042275, -0.02375954263430756, -0.01825111791673625, -0.048007256703875296, -0.02068226356082011],
    "WAIST->CHEST": [0.006425252274553449, 0.11568025604067714, -0.07313266341302271, 0.005651923449489969, -0.15272455645519165, 0.11062847455704823],
    "HIP->L_TH": [-0.12785473633342717, -0.09355765392996122, -0.1462722216974047, -0.033975590414724206, 0.3223189818459245, 0.041677971382167334],
    "HIP->R_TH": [0.10016159072132493, -0.07087725096073609, -0.12880685875178263, 0.02007385110938693, 0.3109630971242605, 0.05408073464531541],
    "L_TH->L_SH": [0.021770239206533475, -0.061887422204017634, 0.04769147024843565, 0.038, 0.3396204607205666, 0.044],
    "R_TH->R_SH": [0.027812912016645517, -0.09966079836136775, 0.0809415132780599, -0.038, 0.3538722896186257, 0.044],
    "CH->L_UA": [-0.19053834922242743, 0.06954816719591762, 0.1348912065175461, 0.050882633166764724, 0.1634479444788393, -0.04186839172111707],
    "CH->R_UA": [0.16397987744047485, 0.08105712825752774, 0.08178952015518992, -0.0628329826416987, 0.13756183494490984, -0.023274969223926557],
}

NIKKI_DEFAULT_PROPORTIONS: dict[str, float] = {
    "hipLength": 0.041122817,
    "waistLength": 0.27145377,
    "chestLength": 0.15998197,
    "upperChestLength": 0.15998197,
    "hipsWidth": 0.26928765,
    "shouldersWidth": 0.35,
    "upperLegLength": 0.4125828,
    "lowerLegLength": 0.5366389,
    "upperArmLength": 0.32161933,
}

DEFAULT_CMU_SHOWCASE_CLIPS: list[dict[str, Any]] = [
    {"name": "Walk Figure Eight", "rel_path": "091/91_01.bvh", "t0": 2.0, "clip_sec": 5.0},
    {"name": "Run in Circles", "rel_path": "139/139_12.bvh", "t0": 1.2, "clip_sec": 5.0},
    {"name": "Salsa Dance", "rel_path": "060/60_01.bvh", "t0": 2.0, "clip_sec": 5.0},
    {"name": "Breakdance FancyFootWork", "rel_path": "085/85_04.bvh", "t0": 11.8, "clip_sec": 5.0},
    {"name": "Karate Mawashigeri", "rel_path": "135/135_07.bvh", "t0": 1.3, "clip_sec": 5.0},
    {"name": "Sit Down And Get Up", "rel_path": "143/143_18.bvh", "t0": 1.2, "clip_sec": 5.0},
    {"name": "Basketball Pivoting", "rel_path": "102/102_29.bvh", "t0": 0.8, "clip_sec": 5.0},
    {"name": "Cartwheel", "rel_path": "090/90_02.bvh", "t0": 1.2, "clip_sec": 5.0},
]


# ---------------------------------------------------------------------------
# Math & Quaternion SLERP Helpers
# ---------------------------------------------------------------------------
def hex_to_rgb01(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float64) / 255.0


def rot_x_batch(rad: np.ndarray) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([
        np.stack([o, z, z], axis=-1),
        np.stack([z, c, -s], axis=-1),
        np.stack([z, s, c], axis=-1),
    ], axis=-2)


def rot_y_batch(rad: np.ndarray) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([
        np.stack([c, z, s], axis=-1),
        np.stack([z, o, z], axis=-1),
        np.stack([-s, z, c], axis=-1),
    ], axis=-2)


def rot_z_batch(rad: np.ndarray) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([
        np.stack([c, -s, z], axis=-1),
        np.stack([s, c, z], axis=-1),
        np.stack([z, z, o], axis=-1),
    ], axis=-2)


def rot_y_mat(psi: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def normalize_vec(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        return v / n
    if fallback is not None:
        return fallback.copy()
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def mat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    q = np.empty(R.shape[:-2] + (4,), dtype=np.float64)
    m0 = tr > 0.0
    m1 = (~m0) & (R[..., 0, 0] >= R[..., 1, 1]) & (R[..., 0, 0] >= R[..., 2, 2])
    m2 = (~m0) & (~m1) & (R[..., 1, 1] >= R[..., 2, 2])
    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m0):
        s = np.sqrt(np.maximum(1.0 + tr[m0], 1e-12)) * 2.0
        q[m0, 3] = 0.25 * s
        q[m0, 0] = (R[m0, 2, 1] - R[m0, 1, 2]) / s
        q[m0, 1] = (R[m0, 0, 2] - R[m0, 2, 0]) / s
        q[m0, 2] = (R[m0, 1, 0] - R[m0, 0, 1]) / s
    if np.any(m1):
        s = np.sqrt(np.maximum(1.0 + R[m1, 0, 0] - R[m1, 1, 1] - R[m1, 2, 2], 1e-12)) * 2.0
        q[m1, 3] = (R[m1, 2, 1] - R[m1, 1, 2]) / s
        q[m1, 0] = 0.25 * s
        q[m1, 1] = (R[m1, 0, 1] + R[m1, 1, 0]) / s
        q[m1, 2] = (R[m1, 0, 2] + R[m1, 2, 0]) / s
    if np.any(m2):
        s = np.sqrt(np.maximum(1.0 + R[m2, 1, 1] - R[m2, 0, 0] - R[m2, 2, 2], 1e-12)) * 2.0
        q[m2, 3] = (R[m2, 0, 2] - R[m2, 2, 0]) / s
        q[m2, 0] = (R[m2, 0, 1] + R[m2, 1, 0]) / s
        q[m2, 1] = 0.25 * s
        q[m2, 2] = (R[m2, 1, 2] + R[m2, 2, 1]) / s
    if np.any(m3):
        s = np.sqrt(np.maximum(1.0 + R[m3, 2, 2] - R[m3, 0, 0] - R[m3, 1, 1], 1e-12)) * 2.0
        q[m3, 3] = (R[m3, 1, 0] - R[m3, 0, 1]) / s
        q[m3, 0] = (R[m3, 0, 2] + R[m3, 2, 0]) / s
        q[m3, 1] = (R[m3, 1, 2] + R[m3, 2, 1]) / s
        q[m3, 2] = 0.25 * s
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    return q


def quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    n = np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    qn = q / n
    x, y, z, w = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[..., 0, 1] = 2.0 * (x * y - z * w)
    R[..., 0, 2] = 2.0 * (x * z + y * w)
    R[..., 1, 0] = 2.0 * (x * y + z * w)
    R[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[..., 1, 2] = 2.0 * (y * z - x * w)
    R[..., 2, 0] = 2.0 * (x * z - y * w)
    R[..., 2, 1] = 2.0 * (y * z + x * w)
    R[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def slerp_mat_interp(t_src: np.ndarray, R_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Exact spherical SLERP interpolation of rotation matrices `(N, ..., 3, 3)`."""
    if len(t_src) == 1:
        return np.broadcast_to(R_src[0:1], (len(t_dst),) + R_src.shape[1:]).copy()
    Q_src = mat_to_quat_xyzw(R_src)
    idx = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 2)
    t0, t1 = t_src[idx], t_src[idx + 1]
    a = np.clip((t_dst - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    while a.ndim < Q_src.ndim:
        a = a[..., None]

    q0, q1 = Q_src[idx], Q_src[idx + 1]
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    # Exact SLERP with safe NLERP fallback for tiny angles (< ~0.5 deg)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    small = sin_theta < 1e-3
    w0_slerp = np.sin((1.0 - a) * theta) / np.maximum(sin_theta, 1e-9)
    w1_slerp = np.sin(a * theta) / np.maximum(sin_theta, 1e-9)
    w0 = np.where(small, 1.0 - a, w0_slerp)
    w1 = np.where(small, a, w1_slerp)
    q = w0 * q0 + w1 * q1
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    return quat_xyzw_to_mat(q)


def vec_interp(t_src: np.ndarray, V_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    if len(t_src) == 1:
        return np.broadcast_to(V_src[0:1], (len(t_dst),) + V_src.shape[1:]).copy()
    idx = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 2)
    t0, t1 = t_src[idx], t_src[idx + 1]
    a = np.clip((t_dst - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    while a.ndim < V_src.ndim:
        a = a[..., None]
    return (1.0 - a) * V_src[idx] + a * V_src[idx + 1]


# ---------------------------------------------------------------------------
# Standard BVH Parser & Windowed Forward Kinematics
# ---------------------------------------------------------------------------
@dataclass
class BVHJoint:
    idx: int
    name: str
    parent: int
    offset: np.ndarray
    channels: list[str] = field(default_factory=list)
    ch_start: int = 0
    children: list[int] = field(default_factory=list)
    is_end_site: bool = False


@dataclass
class BVHMeta:
    joints: list[BVHJoint]
    n_channels: int
    n_frames: int
    frame_time: float
    motion_line_idx: int  # 0-based line index of first motion sample (for fast sliced load)


def _strip_ns(name: str) -> str:
    s = name.split(":")[-1].strip().lower()
    return re.sub(r"[^a-z0-9_]", "", s)


def parse_bvh_header_lines(lines: list[str]) -> BVHMeta:
    joints: list[BVHJoint] = []
    stack: list[int] = []
    ch_cursor = 0
    i = 0
    n_lines = len(lines)
    in_hierarchy = False

    while i < n_lines:
        ln = lines[i].strip()
        i += 1
        if not ln:
            continue
        toks = ln.split()
        kw = toks[0].upper()

        if kw == "HIERARCHY":
            in_hierarchy = True
            continue
        if kw == "MOTION":
            break
        if not in_hierarchy:
            continue

        if kw in ("ROOT", "JOINT"):
            j_name = " ".join(toks[1:]) if len(toks) > 1 else f"Joint_{len(joints)}"
            parent_idx = stack[-1] if stack else -1
            j_idx = len(joints)
            j = BVHJoint(
                idx=j_idx,
                name=j_name,
                parent=parent_idx,
                offset=np.zeros(3, dtype=np.float64),
                ch_start=ch_cursor,
            )
            joints.append(j)
            if parent_idx >= 0:
                joints[parent_idx].children.append(j_idx)
            stack.append(j_idx)
        elif kw == "END" and len(toks) >= 2 and toks[1].upper() == "SITE":
            parent_idx = stack[-1]
            j_idx = len(joints)
            j = BVHJoint(
                idx=j_idx,
                name=f"{joints[parent_idx].name}_End",
                parent=parent_idx,
                offset=np.zeros(3, dtype=np.float64),
                ch_start=ch_cursor,
                is_end_site=True,
            )
            joints.append(j)
            joints[parent_idx].children.append(j_idx)
            stack.append(j_idx)
        elif kw == "OFFSET":
            if stack:
                joints[stack[-1]].offset = np.array(
                    [float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64
                )
        elif kw == "CHANNELS":
            if stack:
                nc = int(toks[1])
                ch_list = toks[2 : 2 + nc]
                joints[stack[-1]].channels = ch_list
                joints[stack[-1]].ch_start = ch_cursor
                ch_cursor += nc
        elif kw == "}":
            if stack:
                stack.pop()

    n_frames = 0
    frame_time = 1.0 / 120.0
    while i < n_lines:
        ln = lines[i].strip()
        if not ln:
            i += 1
            continue
        low = ln.lower()
        if low.startswith("frames:"):
            n_frames = int(ln.split(":")[1].strip())
            i += 1
        elif low.startswith("frame time:"):
            frame_time = float(ln.split(":")[1].strip())
            i += 1
            break
        else:
            break

    # Skip blank lines right before motion frame 0
    while i < n_lines and not lines[i].strip():
        i += 1

    return BVHMeta(
        joints=joints,
        n_channels=ch_cursor,
        n_frames=n_frames,
        frame_time=max(frame_time, 1e-5),
        motion_line_idx=i,
    )


def probe_bvh_duration(path: Path) -> tuple[int, float, float]:
    """Quickly read `Frames` and `Frame Time` from the first ~250 lines without loading motion data."""
    n_frames = 0
    frame_time = 1.0 / 120.0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, raw in enumerate(f):
            low = raw.strip().lower()
            if low.startswith("frames:"):
                n_frames = int(raw.split(":")[1].strip())
            elif low.startswith("frame time:"):
                frame_time = float(raw.split(":")[1].strip())
                break
            if idx > 400:
                break
    return n_frames, frame_time, max(0, n_frames - 1) * frame_time


def load_bvh_window(
    bvh_text_or_path: Path | str,
    t0: float,
    clip_sec: float,
    n_out_frames: int,
    is_text: bool = False,
) -> dict[str, Any]:
    """Parse BVH header + needed slice `[t0, t0 + clip_sec]`, SLERP-resample to `n_out_frames`, run FK."""
    if is_text:
        lines = str(bvh_text_or_path).splitlines()
    else:
        lines = Path(bvh_text_or_path).read_text(encoding="utf-8", errors="ignore").splitlines()

    meta = parse_bvh_header_lines(lines)
    motion_lines = [ln for ln in lines[meta.motion_line_idx :] if ln.strip()]
    total_avail = len(motion_lines)
    if meta.n_frames > 0:
        total_avail = min(total_avail, meta.n_frames)
    if total_avail <= 0:
        raise ValueError("BVH contains zero motion frames.")

    ft = meta.frame_time
    max_t = (total_avail - 1) * ft
    t_start = max(0.0, min(t0, max(0.0, max_t - clip_sec)))
    t_end = min(max_t, t_start + clip_sec)

    i0 = max(0, int(math.floor(t_start / ft)) - 1)
    i1 = min(total_avail - 1, int(math.ceil(t_end / ft)) + 1)
    if i1 <= i0:
        i1 = min(total_avail - 1, i0 + 1)

    slice_rows = []
    for idx in range(i0, i1 + 1):
        vals = [float(x) for x in motion_lines[idx].split()]
        if len(vals) >= meta.n_channels:
            slice_rows.append(vals[: meta.n_channels])
    data = np.asarray(slice_rows, dtype=np.float64)
    t_src = np.arange(i0, i0 + len(data), dtype=np.float64) * ft

    # Determine metric scale from rest-pose offsets
    n_joints = len(meta.joints)
    rest_pos = np.zeros((n_joints, 3), dtype=np.float64)
    for j in meta.joints:
        rest_pos[j.idx] = (rest_pos[j.parent] if j.parent >= 0 else 0.0) + j.offset
    rest_h = float(np.max(rest_pos[:, 1]) - np.min(rest_pos[:, 1]))
    if rest_h < 1e-4:
        rest_h = 1.70

    jnames_lower = {_strip_ns(j.name) for j in meta.joints}
    is_cmu_skel = any(k in jnames_lower for k in ("lhipjoint", "rhipjoint", "lowerback", "neck1"))
    if 1.1 <= rest_h <= 2.4:
        unit_scale = 1.0
    elif is_cmu_skel and 15.0 <= rest_h <= 45.0:
        unit_scale = (1.0 / 0.45) * 0.0254  # Standard CMU ASF/BVH unit (~2.222 in)
    elif 11.0 <= rest_h <= 20.5:
        unit_scale = 0.1
    elif 20.5 < rest_h <= 45.0:
        unit_scale = (1.0 / 0.45) * 0.0254  # Standard CMU ASF/BVH unit (~2.222 in)
    elif 110.0 <= rest_h <= 240.0:
        unit_scale = 0.01
    elif 1100.0 <= rest_h <= 2400.0:
        unit_scale = 0.001
    else:
        unit_scale = 1.70 / rest_h

    offsets_m = np.stack([j.offset for j in meta.joints], axis=0) * unit_scale
    rest_pos_m = rest_pos * unit_scale
    char_height_m = float(np.max(rest_pos_m[:, 1]) - np.min(rest_pos_m[:, 1]))

    # Extract per-joint local rotations & translations on source slice, then SLERP to 20 fps!
    M = len(data)
    R_local_src = np.broadcast_to(np.eye(3, dtype=np.float64), (M, n_joints, 3, 3)).copy()
    T_local_src = np.broadcast_to(offsets_m[None, :, :], (M, n_joints, 3)).copy()

    for j in meta.joints:
        if not j.channels:
            continue
        c0 = j.ch_start
        R_j = np.broadcast_to(np.eye(3, dtype=np.float64), (M, 3, 3)).copy()
        for k_ch, ch_name in enumerate(j.channels):
            col = data[:, c0 + k_ch]
            cname = ch_name.lower()
            if cname == "xposition":
                T_local_src[:, j.idx, 0] += col * unit_scale
            elif cname == "yposition":
                T_local_src[:, j.idx, 1] += col * unit_scale
            elif cname == "zposition":
                T_local_src[:, j.idx, 2] += col * unit_scale
            elif cname == "xrotation":
                R_j = R_j @ rot_x_batch(np.deg2rad(col))
            elif cname == "yrotation":
                R_j = R_j @ rot_y_batch(np.deg2rad(col))
            elif cname == "zrotation":
                R_j = R_j @ rot_z_batch(np.deg2rad(col))
        R_local_src[:, j.idx] = R_j

    # Wait: if root has X/Y/Zposition, standard BVH replaces or adds to offset (usually offset is 0,0,0)
    # Resample smoothly to n_out_frames over [t_start, t_start + clip_sec]
    t_dst = np.linspace(t_start, t_start + clip_sec, n_out_frames, endpoint=False)
    t_dst_clamped = np.clip(t_dst, t_src[0], t_src[-1])
    R_local = slerp_mat_interp(t_src, R_local_src, t_dst_clamped)
    T_local = vec_interp(t_src, T_local_src, t_dst_clamped)

    # Exact zero-stretch Forward Kinematics
    R_world = np.empty((n_out_frames, n_joints, 3, 3), dtype=np.float64)
    P_world = np.empty((n_out_frames, n_joints, 3), dtype=np.float64)
    for j in meta.joints:
        if j.parent < 0:
            R_world[:, j.idx] = R_local[:, j.idx]
            P_world[:, j.idx] = T_local[:, j.idx]
        else:
            p = j.parent
            P_world[:, j.idx] = P_world[:, p] + np.einsum("fij,fj->fi", R_world[:, p], T_local[:, j.idx])
            R_world[:, j.idx] = R_world[:, p] @ R_local[:, j.idx]

    return {
        "joints": meta.joints,
        "rest_pos_m": rest_pos_m,
        "offsets_m": offsets_m,
        "char_height_m": char_height_m,
        "R_world": R_world,
        "P_world": P_world,
        "t_start": t_start,
        "t_end": t_start + clip_sec,
        "native_fps": 1.0 / ft,
    }


# ---------------------------------------------------------------------------
# Semantic Joint Mapping, Anatomical Capsules & 9 SlimeVR Trackers
# ---------------------------------------------------------------------------
def _find_joint_by_aliases(joints: list[BVHJoint], aliases: list[str]) -> int | None:
    norm_map = {_strip_ns(j.name): j.idx for j in joints if not j.is_end_site}
    for al in aliases:
        if al in norm_map:
            return norm_map[al]
    for al in aliases:
        for k, idx in norm_map.items():
            if al in k:
                return idx
    return None


def _non_zero_child(joints: list[BVHJoint], offsets_m: np.ndarray, j_idx: int, prefer_names: tuple[str, ...] = ()) -> int | None:
    """Return the main child (walking past 0-length helper nodes) for a bone segment."""
    cur = j_idx
    for _ in range(4):
        ch = joints[cur].children
        if not ch:
            return None
        chosen = ch[0]
        if len(ch) > 1 and prefer_names:
            for c_idx in ch:
                nm = _strip_ns(joints[c_idx].name)
                if any(p in nm for p in prefer_names):
                    chosen = c_idx
                    break
        if float(np.linalg.norm(offsets_m[chosen])) > 1e-4:
            return chosen
        cur = chosen
    return None


def _classify_bone(parent_name: str, child_name: str, side_hint: str) -> str:
    pn = _strip_ns(parent_name)
    cn = _strip_ns(child_name)
    text = f"{pn}_{cn}"
    if "head" in pn or ("head" in cn and "end" in cn):
        return "HEAD"
    if "neck" in pn or ("neck" in cn and "head" in cn):
        return "NECK"
    if any(k in text for k in ("finger", "thumb", "hand")) and "forearm" not in pn and "radius" not in pn:
        return f"{side_hint}_HAND" if side_hint else "LEFT_HAND"
    if any(k in pn for k in ("forearm", "lowerarm", "radius")):
        return f"{side_hint}_LOWER_ARM" if side_hint else "LEFT_LOWER_ARM"
    if any(k in pn for k in ("arm", "upperarm", "humerus")) and "forearm" not in pn:
        return f"{side_hint}_UPPER_ARM" if side_hint else "LEFT_UPPER_ARM"
    if any(k in pn for k in ("shoulder", "clavicle")) or any(k in cn for k in ("shoulder", "clavicle")):
        return f"{side_hint}_SHOULDER" if side_hint else "LEFT_SHOULDER"
    if any(k in pn for k in ("foot", "toe", "ankle")):
        return f"{side_hint}_FOOT" if side_hint else "LEFT_FOOT"
    if any(k in pn for k in ("tibia", "shin", "lowerleg")) or (pn in ("leftleg", "rightleg", "lleg", "rleg")):
        return f"{side_hint}_LOWER_LEG" if side_hint else "LEFT_LOWER_LEG"
    if any(k in pn for k in ("upleg", "thigh", "femur", "upperleg")):
        return f"{side_hint}_UPPER_LEG" if side_hint else "LEFT_UPPER_LEG"
    if "hipjoint" in pn or "hipjoint" in cn or ("hip" in pn and ("upleg" in cn or "femur" in cn or "thigh" in cn)):
        return f"{side_hint}_HIP" if side_hint else "LEFT_HIP"
    if any(k in pn for k in ("spine1", "spine2", "upperchest", "thorax")):
        return "UPPER_CHEST"
    if any(k in pn for k in ("spine", "chest", "upperback")):
        return "CHEST"
    if any(k in pn for k in ("lowerback", "waist")):
        return "WAIST"
    if "hip" in pn or "pelvis" in pn or "root" in pn:
        return "HIP"
    return "CHEST"


def _side_from_name_or_x(name: str, x_rest: float) -> str:
    nm = _strip_ns(name)
    if nm.startswith("left") or nm.startswith("l_") or nm.startswith("l") and any(
        nm.startswith(p) for p in ("lhip", "lfemur", "ltibia", "lfoot", "ltoe", "lclav", "lhum", "lrad", "lhand", "lthumb", "lfing", "larm", "lleg")
    ):
        return "LEFT"
    if nm.startswith("right") or nm.startswith("r_") or nm.startswith("r") and any(
        nm.startswith(p) for p in ("rhip", "rfemur", "rtibia", "rfoot", "rtoe", "rclav", "rhum", "rrad", "rhand", "rthumb", "rfing", "rarm", "rleg")
    ):
        return "RIGHT"
    return "LEFT" if x_rest >= 0.0 else "RIGHT"


def _parse_simple_ik_yaml(text: str) -> dict[str, list[float]]:
    """Minimal pure-ASCII fallback parser for savedStrapOffsets in ik_heading_config.yml."""
    offsets: dict[str, list[float]] = {}
    in_offsets = False
    cur_key: str | None = None
    for raw in text.splitlines():
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        s = raw.strip()
        if indent == 0:
            in_offsets = s.startswith("savedStrapOffsets:")
            cur_key = None
            continue
        if not in_offsets:
            continue
        if indent == 2 and s.endswith(":"):
            cur_key = s[:-1].strip().strip('"').strip("'")
            offsets[cur_key] = []
        elif cur_key is not None and s.startswith("- "):
            try:
                offsets[cur_key].append(float(s[2:].strip()))
            except ValueError:
                pass
    return offsets


def load_nikki_strap_profile(ik_config_path: Path | None = None) -> dict[str, Any]:
    """Read Nikki's learned savedStrapOffsets (read-only) and return proportional mounting spec.

    Converts SlimeVR edge vectors (u_p, u_c in +X=right, +Y=up, +Z=back, -Z=front)
    using the exact convention of `IkHeadingManager.kt` (`buildTrackerVisuals`) and
    `render_walk_1s_slowmo_2x3.py`:
      - HIP:   0.5 * ([-wh - u2[0], -l_hi - u2[1], -u2[2]] + [+wh - u3[0], -l_hi - u3[1], -u3[2]])
      - WAIST: -u1[:3]
      - CHEST: -u1[3:] (height relative to WAIST->CHEST joint)
      - L/R_THIGH, L/R_SHIN, L/R_UPPER_ARM: -u_e[3:]
    """
    cfg_path: Path | None = ik_config_path
    if cfg_path is None:
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            cand = Path(appdata) / "dev.slimevr.SlimeVR" / "ik_heading_config.yml"
            if cand.is_file():
                cfg_path = cand
    elif not cfg_path.is_file():
        raise FileNotFoundError(f"IK config not found: {cfg_path}")

    u_map = {k: list(v) for k, v in NIKKI_DEFAULT_SAVED_STRAP_OFFSETS.items()}
    props = dict(NIKKI_DEFAULT_PROPORTIONS)

    if cfg_path is not None and cfg_path.is_file():
        raw_txt = cfg_path.read_text(encoding="utf-8", errors="ignore")
        parsed_offsets: dict[str, Any] = {}
        try:
            import yaml  # type: ignore

            doc = yaml.safe_load(raw_txt) or {}
            if isinstance(doc, dict) and isinstance(doc.get("savedStrapOffsets"), dict):
                parsed_offsets = doc["savedStrapOffsets"]
        except Exception:
            parsed_offsets = _parse_simple_ik_yaml(raw_txt)

        for k, vals in parsed_offsets.items():
            if isinstance(vals, (list, tuple)) and len(vals) == 6:
                u_map[str(k)] = [float(x) for x in vals]

        vr_path = cfg_path.parent / "vrconfig.yml"
        if vr_path.is_file():
            try:
                import yaml  # type: ignore

                vr_doc = yaml.safe_load(vr_path.read_text(encoding="utf-8", errors="ignore")) or {}
                sk_offs = ((vr_doc.get("skeleton") or {}).get("offsets")) or {}
                for k in list(props.keys()):
                    if k in sk_offs:
                        props[k] = float(sk_offs[k])
            except Exception:
                pass

    l_hi = max(0.02, float(props["hipLength"]))
    l_wa = max(0.08, float(props["waistLength"]))
    l_ch = max(0.08, float(props["chestLength"]))
    l_uch = max(0.08, float(props["upperChestLength"]))
    l_ch_tot = l_ch + l_uch
    wh = 0.5 * max(0.10, float(props["hipsWidth"]))
    l_ul = max(0.15, float(props["upperLegLength"]))
    l_ll_raw = max(0.15, float(props["lowerLegLength"]))
    # SlimeVR lowerLegLength includes ankle-to-floor (~11.5 cm) when HMD height = sum(spine+legs);
    # BVH LowerLeg ends at the ankle joint, so convert to anatomical knee-to-ankle tibia reference.
    l_tibia_ref = (l_ll_raw - 0.115) if l_ll_raw > 0.47 else l_ll_raw
    l_ua = max(0.15, float(props["upperArmLength"]))

    u1 = np.asarray(u_map["WAIST->CHEST"], dtype=np.float64)
    u2 = np.asarray(u_map["HIP->L_TH"], dtype=np.float64)
    u3 = np.asarray(u_map["HIP->R_TH"], dtype=np.float64)
    u4 = np.asarray(u_map["L_TH->L_SH"], dtype=np.float64)
    u5 = np.asarray(u_map["R_TH->R_SH"], dtype=np.float64)
    u6 = np.asarray(u_map["CH->L_UA"], dtype=np.float64)
    u7 = np.asarray(u_map["CH->R_UA"], dtype=np.float64)

    hip_loc = 0.5 * (
        np.array([-wh - u2[0], -l_hi - u2[1], -u2[2]], dtype=np.float64)
        + np.array([+wh - u3[0], -l_hi - u3[1], -u3[2]], dtype=np.float64)
    )
    waist_loc = -u1[:3]
    chest_loc = -u1[3:]  # relative to WAIST->CHEST joint: +Y is upward along sternum
    lth_loc = -u2[3:]
    rth_loc = -u3[3:]
    lsh_loc = -u4[3:]
    rsh_loc = -u5[3:]
    # Enforce physical front-outer ankle placement (-Z=front, L=-X outer, R=+X outer),
    # preserving the exact learned axial height y along the tibia.
    if lsh_loc[0] >= -0.015 or lsh_loc[2] >= -0.015:
        lsh_loc = np.array([-0.038, float(lsh_loc[1]), -0.044], dtype=np.float64)
    if rsh_loc[0] <= 0.015 or rsh_loc[2] >= -0.015:
        rsh_loc = np.array([+0.038, float(rsh_loc[1]), -0.044], dtype=np.float64)
    lua_loc = -u6[3:]
    rua_loc = -u7[3:]

    return {
        "source": str(cfg_path) if cfg_path is not None else "embedded_nikki_defaults",
        "hip_loc": hip_loc,
        "waist_loc": waist_loc,
        "chest_loc": chest_loc,
        "lth_loc": lth_loc,
        "rth_loc": rth_loc,
        "lsh_loc": lsh_loc,
        "rsh_loc": rsh_loc,
        "lua_loc": lua_loc,
        "rua_loc": rua_loc,
        "hip_frac": 0.08,
        "waist_frac": float(np.clip(1.0 - (-waist_loc[1] / l_wa), 0.15, 0.85)),
        "chest_frac": float(np.clip(chest_loc[1] / l_ch_tot + 0.17, 0.30, 0.85)),
        "lth_frac": float(np.clip(-lth_loc[1] / l_ul, 0.15, 0.90)),
        "rth_frac": float(np.clip(-rth_loc[1] / l_ul, 0.15, 0.90)),
        "lsh_frac": float(np.clip(-lsh_loc[1] / l_tibia_ref, 0.15, 0.92)),
        "rsh_frac": float(np.clip(-rsh_loc[1] / l_tibia_ref, 0.15, 0.92)),
        "lua_frac": float(np.clip(-lua_loc[1] / l_ua, 0.15, 0.85)),
        "rua_frac": float(np.clip(-rua_loc[1] / l_ua, 0.15, 0.85)),
    }


def build_mocap_scene(
    bvh_data: dict[str, Any],
    clip_label: str,
    azim_deg: float,
    elev_deg: float,
    follow_root: bool = True,
    strap_profile: str = "nikki",
    nikki_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert parsed BVH FK data into aligned 3D bones, torso/limb capsules, and 9 SlimeVR trackers."""
    joints: list[BVHJoint] = bvh_data["joints"]
    rest_m: np.ndarray = bvh_data["rest_pos_m"]
    offsets_m: np.ndarray = bvh_data["offsets_m"]
    R_w: np.ndarray = bvh_data["R_world"].copy()
    P_w: np.ndarray = bvh_data["P_world"].copy()
    n_frames = P_w.shape[0]
    h_char = max(1.0, float(bvh_data["char_height_m"]))
    s_anat = float(np.clip(h_char / 1.72, 0.72, 1.30))

    # Identify key anatomical joints cleanly
    j_hips = _find_joint_by_aliases(joints, ["hips", "pelvis", "root"]) or 0
    j_lowback = _find_joint_by_aliases(joints, ["lowerback", "waist"])
    j_spine = _find_joint_by_aliases(joints, ["spine", "upperback"])
    j_chest = _find_joint_by_aliases(joints, ["spine1", "spine2", "chest", "thorax", "upperchest"])
    j_neck = _find_joint_by_aliases(joints, ["neck", "lowerneck"])
    j_head = _find_joint_by_aliases(joints, ["head"])

    j_l_upleg = _find_joint_by_aliases(joints, ["leftupleg", "lfemur", "leftthigh", "leftupperleg"])
    j_r_upleg = _find_joint_by_aliases(joints, ["rightupleg", "rfemur", "rightthigh", "rightupperleg"])
    j_l_leg = _find_joint_by_aliases(joints, ["leftleg", "ltibia", "leftshin", "leftlowerleg"])
    j_r_leg = _find_joint_by_aliases(joints, ["rightleg", "rtibia", "rightshin", "rightlowerleg"])
    j_l_foot = _find_joint_by_aliases(joints, ["leftfoot", "lfoot", "leftankle"])
    j_r_foot = _find_joint_by_aliases(joints, ["rightfoot", "rfoot", "rightankle"])
    j_l_toe = _find_joint_by_aliases(joints, ["lefttoebase", "ltoe", "lefttoe"])
    j_r_toe = _find_joint_by_aliases(joints, ["righttoebase", "rtoe", "righttoe"])

    j_l_arm = _find_joint_by_aliases(joints, ["leftarm", "lhumerus", "leftupperarm"])
    j_r_arm = _find_joint_by_aliases(joints, ["rightarm", "rhumerus", "rightupperarm"])
    j_l_fore = _find_joint_by_aliases(joints, ["leftforearm", "lradius", "leftlowerarm"])
    j_r_fore = _find_joint_by_aliases(joints, ["rightforearm", "rradius", "rightlowerarm"])
    j_l_hand = _find_joint_by_aliases(joints, ["lefthand", "lhand", "lwrist"])
    j_r_hand = _find_joint_by_aliases(joints, ["righthand", "rhand", "rwrist"])

    # Determine rest-pose body axes (left, up, forward) geometrically
    if j_l_upleg is not None and j_r_upleg is not None:
        v_lr = rest_m[j_l_upleg] - rest_m[j_r_upleg]
    elif j_l_arm is not None and j_r_arm is not None:
        v_lr = rest_m[j_l_arm] - rest_m[j_r_arm]
    else:
        v_lr = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_left = normalize_vec(np.array([v_lr[0], 0.0, v_lr[2]], dtype=np.float64), np.array([1.0, 0.0, 0.0]))
    e_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_fwd = normalize_vec(np.cross(e_left, e_up), np.array([0.0, 0.0, 1.0]))

    # Rotate whole 5s scene around +Y so mean body forward faces +azim_deg (45 deg 3/4 view toward camera +Z)
    mean_fwd_w = np.mean(R_w[:, j_hips] @ e_fwd, axis=0)
    fwd_xz = np.array([mean_fwd_w[0], 0.0, mean_fwd_w[2]], dtype=np.float64)
    if float(np.linalg.norm(fwd_xz)) < 1e-4:
        fwd_xz = e_fwd.copy()
    else:
        fwd_xz /= float(np.linalg.norm(fwd_xz))
    cur_yaw = math.atan2(float(fwd_xz[0]), float(fwd_xz[2]))
    R_align = rot_y_mat(math.radians(azim_deg) - cur_yaw)
    P_w = P_w @ R_align.T
    R_w = R_align @ R_w

    # Build articulated bone edges (parent -> child) for every non-zero segment in BVH
    bones: list[tuple[str, np.ndarray, np.ndarray]] = []
    limb_capsules: list[tuple[int, int, float, float]] = []
    for j in joints:
        if j.parent < 0:
            continue
        seg_len = float(np.linalg.norm(offsets_m[j.idx]))
        if seg_len < 1e-4:
            continue
        p_j = joints[j.parent]
        side_hint = _side_from_name_or_x(j.name if "hipjoint" not in _strip_ns(p_j.name) else j.name, float(rest_m[j.idx, 0]))
        if _strip_ns(p_j.name) in ("hips", "pelvis", "root", "spine", "spine1", "spine2", "chest", "thorax", "lowerback", "upperback", "neck", "neck1", "head"):
            if not any(k in _strip_ns(j.name) for k in ("left", "right", "hip", "femur", "clav", "shoulder", "arm", "humer")):
                side_hint = ""
        btype = _classify_bone(p_j.name, j.name, side_hint)
        bones.append((btype, P_w[:, j.parent], P_w[:, j.idx]))

        # Assign subtle anatomical limb capsule radii (skip torso segments handled by continuous torso hull)
        if btype in ("LEFT_UPPER_LEG", "RIGHT_UPPER_LEG"):
            limb_capsules.append((j.parent, j.idx, 0.072 * s_anat, 0.052 * s_anat))
        elif btype in ("LEFT_LOWER_LEG", "RIGHT_LOWER_LEG"):
            limb_capsules.append((j.parent, j.idx, 0.049 * s_anat, 0.034 * s_anat))
        elif btype in ("LEFT_FOOT", "RIGHT_FOOT"):
            limb_capsules.append((j.parent, j.idx, 0.034 * s_anat, 0.025 * s_anat))
        elif btype in ("LEFT_UPPER_ARM", "RIGHT_UPPER_ARM"):
            limb_capsules.append((j.parent, j.idx, 0.046 * s_anat, 0.037 * s_anat))
        elif btype in ("LEFT_LOWER_ARM", "RIGHT_LOWER_ARM"):
            limb_capsules.append((j.parent, j.idx, 0.037 * s_anat, 0.027 * s_anat))
        elif btype in ("LEFT_HAND", "RIGHT_HAND") and seg_len > 0.02:
            limb_capsules.append((j.parent, j.idx, 0.025 * s_anat, 0.017 * s_anat))
        elif btype == "NECK":
            limb_capsules.append((j.parent, j.idx, 0.048 * s_anat, 0.046 * s_anat))

    # Continuous torso hull stations (pelvis -> waist -> chest -> shoulders)
    j_chest_eff = j_chest if j_chest is not None else (j_spine if j_spine is not None else j_hips)
    j_waist_eff = j_lowback if j_lowback is not None else (j_spine if j_spine is not None else j_hips)
    if j_neck is not None and float(np.linalg.norm(rest_m[j_neck] - rest_m[j_chest_eff])) >= 0.02:
        j_top_torso = j_neck
    else:
        j_top_torso = j_chest_eff
    sh_span = float(np.linalg.norm(rest_m[j_l_arm] - rest_m[j_r_arm])) if (j_l_arm is not None and j_r_arm is not None) else 0.36 * s_anat
    hip_span = float(np.linalg.norm(rest_m[j_l_upleg] - rest_m[j_r_upleg])) if (j_l_upleg is not None and j_r_upleg is not None) else 0.20 * s_anat
    if j_l_arm is not None and j_r_arm is not None:
        sh_mid_y = 0.5 * float(rest_m[j_l_arm, 1] + rest_m[j_r_arm, 1])
        top_dy = max(-0.025 * s_anat, sh_mid_y - float(rest_m[j_top_torso, 1]) - 0.012 * s_anat)
    else:
        top_dy = -0.025 * s_anat
    torso_stations = [
        (j_hips, -0.045 * s_anat, max(0.140 * s_anat, 0.58 * hip_span), 0.095 * s_anat),
        (j_hips, 0.010 * s_anat, max(0.148 * s_anat, 0.62 * hip_span), 0.100 * s_anat),
        (j_waist_eff, 0.0, 0.125 * s_anat, 0.088 * s_anat),
        (j_chest_eff, 0.0, 0.155 * s_anat, 0.105 * s_anat),
        (j_top_torso, top_dy, max(0.168 * s_anat, 0.48 * sh_span), 0.090 * s_anat),
    ]

    # Head ellipsoid center & radius
    head_c = None
    if j_head is not None:
        h_ch = _non_zero_child(joints, offsets_m, j_head)
        if h_ch is not None:
            head_c = 0.5 * (P_w[:, j_head] + P_w[:, h_ch])
            head_r = max(0.085 * s_anat, 0.55 * float(np.linalg.norm(offsets_m[h_ch])))
        else:
            head_c = P_w[:, j_head] + (R_w[:, j_head] @ e_up) * (0.095 * s_anat)
            head_r = 0.095 * s_anat
    else:
        head_r = 0.095 * s_anat

    # Build 9 rigidly attached SlimeVR trackers at physical skin-surface offsets
    def _resolve_bvh_segment(joint_idx: int | None, prefer_child: tuple[str, ...]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        ji = j_hips if joint_idx is None else joint_idx
        ch = _non_zero_child(joints, offsets_m, ji, prefer_child)
        if ch is not None:
            return ji, P_w[:, ji], P_w[:, ch], normalize_vec(offsets_m[ch], -e_up)
        p0 = P_w[:, ji]
        p1 = p0 + (R_w[:, ji] @ e_up) * (0.12 * s_anat)
        return ji, p0, p1, e_up.copy()

    def _slime_basis_for_limb(
        b_local: np.ndarray,
        arm_pronation_deg: float = 0.0,
        limb_yaw_deg: float = 0.0,
    ) -> np.ndarray:
        """Return 3x3 C_slime (cols = +X right, +Y up, +Z back in BVH joint local frame)."""
        y_s = normalize_vec(-b_local, e_up)
        z0 = -e_fwd
        z_perp = z0 - float(np.dot(z0, y_s)) * y_s
        if float(np.linalg.norm(z_perp)) < 1e-4:
            z_perp = e_up - float(np.dot(e_up, y_s)) * y_s
        z_s = normalize_vec(z_perp, -e_fwd)
        x_s = normalize_vec(np.cross(y_s, z_s), -e_left)
        C_s = np.column_stack([x_s, y_s, z_s])
        if abs(arm_pronation_deg) > 1e-3 and abs(float(np.dot(b_local, e_left))) > 0.7:
            C_s = C_s @ rot_y_mat(math.radians(arm_pronation_deg))
        if abs(limb_yaw_deg) > 1e-3:
            C_s = C_s @ rot_y_mat(math.radians(limb_yaw_deg))
        return C_s

    def _compute_shin_foot_yaw_deg(
        j_leg: int | None,
        prefer_foot: tuple[str, ...],
        j_foot: int | None,
        j_toe: int | None,
    ) -> float:
        """Align shin SlimeVR -Z forward axis with the clip's neutral (toe - ankle) direction."""
        if j_leg is None or j_foot is None:
            return 0.0
        toe_idx = j_toe if j_toe is not None else _non_zero_child(joints, offsets_m, j_foot)
        if toe_idx is None:
            return 0.0
        _, _, _, b_local = _resolve_bvh_segment(j_leg, prefer_foot)
        C_s = _slime_basis_for_limb(b_local)
        y_s = C_s[:, 1]
        yaws: list[float] = []
        for f in range(n_frames):
            v_toe = P_w[f, toe_idx] - P_w[f, j_foot]
            if float(np.linalg.norm(v_toe)) < 1e-4:
                continue
            toe_l = R_w[f, j_leg].T @ normalize_vec(v_toe)
            if abs(float(np.dot(toe_l, y_s))) > 0.55:
                continue
            toe_sl = C_s.T @ toe_l
            if -float(toe_sl[2]) < 0.10:
                continue
            yaws.append(math.atan2(-float(toe_sl[0]), -float(toe_sl[2])))
        if not yaws:
            return 0.0
        return float(np.clip(math.degrees(float(np.median(yaws))), -35.0, 35.0))

    C_torso_slime = np.column_stack([-e_left, e_up, -e_fwd])  # +X=right, +Y=up, +Z=back

    def _torso_ellipse_r(nx_slime: float, nz_slime: float, a_lat: float, b_ap: float) -> float:
        den = math.hypot(nx_slime / max(a_lat, 1e-4), nz_slime / max(b_ap, 1e-4))
        return 1.0 / max(den, 1e-4)

    def resolve_tracker_spec(
        joint_idx: int | None,
        prefer_child: tuple[str, ...],
        frac: float,
        out_dir_fn: Any,
        skin_r: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ji, p0, p1, b_local = _resolve_bvh_segment(joint_idx, prefer_child)
        anc = (1.0 - frac) * p0 + frac * p1
        out_loc = normalize_vec(out_dir_fn(b_local))
        out_loc = normalize_vec(out_loc - float(np.dot(out_loc, b_local)) * b_local, out_loc)
        up_loc = normalize_vec(-b_local - float(np.dot(-b_local, out_loc)) * out_loc, e_up)
        x_loc = normalize_vec(np.cross(up_loc, out_loc))
        R_tr_loc = np.column_stack([x_loc, up_loc, out_loc])  # det == +1, +Z outward

        R_tr_w = R_w[:, ji] @ R_tr_loc
        pos = anc + (R_w[:, ji] @ out_loc) * (skin_r + _BZ)
        return anc, pos, R_tr_w

    def resolve_nikki_tracker_spec(
        joint_idx: int | None,
        prefer_child: tuple[str, ...],
        frac: float,
        slime_vec: np.ndarray,
        is_torso: bool,
        skin_r_fn: Any,
        arm_pronation_deg: float = 0.0,
        limb_yaw_deg: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ji, p0, p1, b_local = _resolve_bvh_segment(joint_idx, prefer_child)
        anc = (1.0 - frac) * p0 + frac * p1

        C_s = (
            C_torso_slime
            if is_torso
            else _slime_basis_for_limb(b_local, arm_pronation_deg=arm_pronation_deg, limb_yaw_deg=limb_yaw_deg)
        )
        rad_slime = np.array([float(slime_vec[0]), 0.0, float(slime_vec[2])], dtype=np.float64)
        r_nikki_scaled = float(np.hypot(rad_slime[0], rad_slime[2])) * s_anat
        dir_slime = normalize_vec(rad_slime, np.array([0.0, 0.0, 1.0], dtype=np.float64))

        out_loc = normalize_vec(C_s @ dir_slime)
        up_ref = C_s @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if not is_torso:
            out_loc = normalize_vec(out_loc - float(np.dot(out_loc, b_local)) * b_local, out_loc)
        up_loc = normalize_vec(up_ref - float(np.dot(up_ref, out_loc)) * out_loc, e_up)
        x_loc = normalize_vec(np.cross(up_loc, out_loc))
        R_tr_loc = np.column_stack([x_loc, up_loc, out_loc])  # det == +1, +Z outward

        skin_r = float(skin_r_fn(float(dir_slime[0]), float(dir_slime[2])))
        radial_dist = max(r_nikki_scaled, skin_r + _BZ)
        R_tr_w = R_w[:, ji] @ R_tr_loc
        pos = anc + (R_w[:, ji] @ out_loc) * radial_dist
        return anc, pos, R_tr_w

    # Robust spine joints for HIP / WAIST / CHEST (CHEST sits on mid-sternum, below collarbones)
    j_waist_tr = j_lowback if j_lowback is not None else j_hips
    if j_spine is not None and j_chest is not None and j_spine != j_chest:
        j_chest_tr = j_spine
        chest_prefer = ("spine1", "spine2", "upperchest", "chest", "thorax")
    else:
        j_chest_tr = j_chest if j_chest is not None else (j_spine if j_spine is not None else j_hips)
        chest_prefer = ("neck", "lowerneck", "spine2")

    if strap_profile == "nikki":
        npf = nikki_profile if nikki_profile is not None else load_nikki_strap_profile()
        waist_frac_n = npf["waist_frac"] if j_lowback is not None else min(0.85, 0.45 + 0.35 * npf["waist_frac"])
        chest_frac_n = npf["chest_frac"] if (j_spine is not None and j_chest is not None and j_spine != j_chest) else 0.25
        a_pelvis = max(0.148 * s_anat, 0.62 * hip_span)
        b_pelvis = 0.100 * s_anat
        a_waist = 0.135 * s_anat
        b_waist = 0.094 * s_anat
        a_chest = 0.145 * s_anat
        b_chest = 0.099 * s_anat
        lsh_yaw_deg = _compute_shin_foot_yaw_deg(j_l_leg, ("foot", "ankle"), j_l_foot, j_l_toe)
        rsh_yaw_deg = _compute_shin_foot_yaw_deg(j_r_leg, ("foot", "ankle"), j_r_foot, j_r_toe)
        tr_specs = [
            # 0 HIP: lower back / sacrum (+Z back ~12-14 cm behind pelvis center)
            resolve_nikki_tracker_spec(
                j_hips, ("lowerback", "spine", "waist"), npf["hip_frac"], npf["hip_loc"],
                is_torso=True, skin_r_fn=lambda nx, nz: _torso_ellipse_r(nx, nz, a_pelvis, b_pelvis),
            ),
            # 1 WAIST: lower-mid back (+Z back ~7-8 cm)
            resolve_nikki_tracker_spec(
                j_waist_tr, ("spine1", "spine", "chest", "thorax"), waist_frac_n, npf["waist_loc"],
                is_torso=True, skin_r_fn=lambda nx, nz: _torso_ellipse_r(nx, nz, a_waist, b_waist),
            ),
            # 2 CHEST: front sternum (-Z front ~10-11 cm, mid-sternum)
            resolve_nikki_tracker_spec(
                j_chest_tr, chest_prefer, chest_frac_n, npf["chest_loc"],
                is_torso=True, skin_r_fn=lambda nx, nz: _torso_ellipse_r(nx, nz, a_chest, b_chest),
            ),
            # 3 L_THIGH: front lower thigh just above knee (~75-78% down femur)
            resolve_nikki_tracker_spec(
                j_l_upleg, ("leg", "tibia", "shin"), npf["lth_frac"], npf["lth_loc"],
                is_torso=False, skin_r_fn=lambda _nx, _nz: ((1.0 - npf["lth_frac"]) * 0.072 + npf["lth_frac"] * 0.052) * s_anat,
            ),
            # 4 R_THIGH: front lower thigh just above knee (~75% down femur)
            resolve_nikki_tracker_spec(
                j_r_upleg, ("leg", "tibia", "shin"), npf["rth_frac"], npf["rth_loc"],
                is_torso=False, skin_r_fn=lambda _nx, _nz: ((1.0 - npf["rth_frac"]) * 0.072 + npf["rth_frac"] * 0.052) * s_anat,
            ),
            # 5 L_SHIN: lower shin / ankle (~81-84% down tibia, front-outer-left)
            resolve_nikki_tracker_spec(
                j_l_leg, ("foot", "ankle"), npf["lsh_frac"], npf["lsh_loc"],
                is_torso=False, skin_r_fn=lambda _nx, _nz: ((1.0 - npf["lsh_frac"]) * 0.049 + npf["lsh_frac"] * 0.034) * s_anat,
                limb_yaw_deg=lsh_yaw_deg,
            ),
            # 6 R_SHIN: lower shin / ankle (~81-84% down tibia, front-outer-right)
            resolve_nikki_tracker_spec(
                j_r_leg, ("foot", "ankle"), npf["rsh_frac"], npf["rsh_loc"],
                is_torso=False, skin_r_fn=lambda _nx, _nz: ((1.0 - npf["rsh_frac"]) * 0.049 + npf["rsh_frac"] * 0.034) * s_anat,
                limb_yaw_deg=rsh_yaw_deg,
            ),
            # 7 L_UPPER_ARM: outer/back mid-bicep (~50% down humerus)
            resolve_nikki_tracker_spec(
                j_l_arm, ("forearm", "radius", "lowerarm"), npf["lua_frac"], npf["lua_loc"],
                is_torso=False, skin_r_fn=lambda _nx, _nz: ((1.0 - npf["lua_frac"]) * 0.046 + npf["lua_frac"] * 0.037) * s_anat,
                arm_pronation_deg=+25.0,
            ),
            # 8 R_UPPER_ARM: outer/back mid-bicep (~43-50% down humerus)
            resolve_nikki_tracker_spec(
                j_r_arm, ("forearm", "radius", "lowerarm"), npf["rua_frac"], npf["rua_loc"],
                is_torso=False, skin_r_fn=lambda _nx, _nz: ((1.0 - npf["rua_frac"]) * 0.046 + npf["rua_frac"] * 0.037) * s_anat,
                arm_pronation_deg=-25.0,
            ),
        ]
    else:
        waist_frac = 0.45 if j_lowback is not None else 0.70
        chest_frac = 0.65 if (j_spine is not None and j_chest is not None and j_spine != j_chest) else 0.25
        tr_specs = [
            resolve_tracker_spec(j_hips, ("lowerback", "spine", "waist"), 0.15, lambda _: 0.80 * e_fwd - 0.60 * e_left, 0.110 * s_anat),
            resolve_tracker_spec(j_waist_tr, ("spine1", "spine", "chest", "thorax"), waist_frac, lambda _: 0.94 * e_fwd + 0.34 * e_left, 0.098 * s_anat),
            resolve_tracker_spec(j_chest_tr, chest_prefer, chest_frac, lambda _: e_fwd, 0.106 * s_anat),
            resolve_tracker_spec(j_l_upleg, ("leg", "tibia", "shin"), 0.45, lambda _: 0.90 * e_fwd + 0.44 * e_left, 0.063 * s_anat),
            resolve_tracker_spec(j_r_upleg, ("leg", "tibia", "shin"), 0.45, lambda _: 0.90 * e_fwd - 0.44 * e_left, 0.063 * s_anat),
            resolve_tracker_spec(j_l_leg, ("foot", "ankle"), 0.62, lambda _: 0.92 * e_fwd + 0.39 * e_left, 0.041 * s_anat),
            resolve_tracker_spec(j_r_leg, ("foot", "ankle"), 0.62, lambda _: 0.92 * e_fwd - 0.39 * e_left, 0.041 * s_anat),
            resolve_tracker_spec(
                j_l_arm, ("forearm", "radius", "lowerarm"), 0.50,
                lambda b_loc: 0.92 * normalize_vec(-np.cross(b_loc, e_fwd), e_left) + 0.39 * e_fwd,
                0.042 * s_anat,
            ),
            resolve_tracker_spec(
                j_r_arm, ("forearm", "radius", "lowerarm"), 0.50,
                lambda b_loc: 0.92 * normalize_vec(+np.cross(b_loc, e_fwd), -e_left) + 0.39 * e_fwd,
                0.042 * s_anat,
            ),
        ]
    t_anc = np.stack([x[0] for x in tr_specs], axis=1)
    t_pos = np.stack([x[1] for x in tr_specs], axis=1)
    t_rot = np.stack([x[2] for x in tr_specs], axis=1)

    # Floor plane from lowest foot/toe/all-joint height (5th percentile so jumps keep floor grounded)
    foot_candidates = [idx for idx in (j_l_foot, j_r_foot) if idx is not None]
    for fc in list(foot_candidates):
        for ch_idx in joints[fc].children:
            foot_candidates.append(ch_idx)
            for ch2 in joints[ch_idx].children:
                foot_candidates.append(ch2)
    if foot_candidates:
        min_foot_y = np.min(P_w[:, foot_candidates, 1], axis=1)
    else:
        min_foot_y = np.min(P_w[:, :, 1], axis=1)
    y_floor = float(np.percentile(min_foot_y, 5))

    l_ankle_pos = P_w[:, j_l_foot] if j_l_foot is not None else P_w[:, j_hips]
    r_ankle_pos = P_w[:, j_r_foot] if j_r_foot is not None else P_w[:, j_hips]

    # Root horizontal follow (lightly smoothed over +/- 2 frames to prevent high-freq grid tremor)
    hip_xz = np.stack([P_w[:, j_hips, 0], P_w[:, j_hips, 2]], axis=-1)
    if follow_root:
        k_sm = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
        pad_xz = np.pad(hip_xz, ((2, 2), (0, 0)), mode="edge")
        root_xz = np.column_stack([
            np.convolve(pad_xz[:, 0], k_sm, mode="valid"),
            np.convolve(pad_xz[:, 1], k_sm, mode="valid"),
        ])
    else:
        root_xz = np.broadcast_to(np.mean(hip_xz, axis=0, keepdims=True), (n_frames, 2)).copy()

    # Relative point cloud across all frames for tight zero-clipping camera bounds
    rel_P = P_w.copy()
    rel_P[:, :, 0] -= root_xz[:, None, 0]
    rel_P[:, :, 2] -= root_xz[:, None, 1]
    rel_T = t_pos.copy()
    rel_T[:, :, 0] -= root_xz[:, None, 0]
    rel_T[:, :, 2] -= root_xz[:, None, 1]

    margin_pts = []
    if head_c is not None:
        hc_rel = head_c.copy()
        hc_rel[:, 0] -= root_xz[:, 0]
        hc_rel[:, 2] -= root_xz[:, 1]
        margin_pts.append(hc_rel + np.array([0.0, head_r + 0.03, 0.0]))
    pts_rel = np.concatenate([rel_P.reshape(-1, 3), rel_T.reshape(-1, 3)] + margin_pts, axis=0)

    span_xz = max(float(np.max(np.abs(pts_rel[:, 0]))), float(np.max(np.abs(pts_rel[:, 2]))))
    grid_half = max(0.65 * s_anat, min(1.05, 0.85 * span_xz + 0.14))
    y_min_vis = min(y_floor, float(np.min(pts_rel[:, 1])))
    y_max_vis = float(np.max(pts_rel[:, 1]))
    y_mid = 0.5 * (y_min_vis + y_max_vis)

    return {
        "label": clip_label,
        "n_frames": n_frames,
        "elev_deg": elev_deg,
        "P_world": P_w,
        "R_world": R_w,
        "bones": bones,
        "limb_capsules": limb_capsules,
        "torso_stations": torso_stations,
        "head_c": head_c,
        "head_r": head_r,
        "e_left": e_left,
        "e_fwd": e_fwd,
        "e_up": e_up,
        "t_anc": t_anc,
        "t_pos": t_pos,
        "t_rot": t_rot,
        "lankle": l_ankle_pos,
        "rankle": r_ankle_pos,
        "y_floor": y_floor,
        "y_mid": y_mid,
        "grid_half": grid_half,
        "root_xz": root_xz,
        "pts_rel": pts_rel,
    }


# ---------------------------------------------------------------------------
# Perspective Projection & Smooth Capsule / Box Drawing Primitives
# ---------------------------------------------------------------------------
def make_camera(target: np.ndarray, elev_deg: float, dist: float) -> tuple[np.ndarray, np.ndarray]:
    el = math.radians(elev_deg)
    eye = target + dist * np.array([0.0, math.sin(el), math.cos(el)], dtype=np.float64)
    fwd = target - eye
    fwd /= float(np.linalg.norm(fwd))
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right /= float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    return eye, np.stack([right, up, -fwd], axis=0)


def project_pts(pts: np.ndarray, eye: np.ndarray, R_cam: np.ndarray, focal: float) -> tuple[np.ndarray, np.ndarray]:
    pc = (pts - eye) @ R_cam.T
    depth = -pc[..., 2]
    z_safe = np.maximum(depth, 0.05)
    uv = np.stack([focal * pc[..., 0] / z_safe, focal * pc[..., 1] / z_safe], axis=-1)
    return uv, depth


def compute_tight_panel_camera_and_bounds(
    scene: dict[str, Any],
    panel_aspect: float,
) -> tuple[float, tuple[float, float, float, float]]:
    """Compute fixed camera distance & tight viewport bounds reserving top 11% for label."""
    focal = 1.85
    target0 = np.array([0.0, scene["y_mid"], 0.0], dtype=np.float64)
    gh = scene["grid_half"]
    yf = scene["y_floor"]
    grid_corners = np.array([
        [-gh, yf, -gh], [+gh, yf, -gh],
        [-gh, yf, +gh], [+gh, yf, +gh],
    ], dtype=np.float64)

    dist = 3.40
    eye0, R_cam0 = make_camera(target0, scene["elev_deg"], dist)
    uv_body, _ = project_pts(scene["pts_rel"], eye0, R_cam0, focal)
    uv_grid, _ = project_pts(grid_corners, eye0, R_cam0, focal)

    umin = min(float(np.min(uv_body[:, 0])), float(np.min(uv_grid[:, 0])))
    umax = max(float(np.max(uv_body[:, 0])), float(np.max(uv_grid[:, 0])))
    vmin = min(float(np.min(uv_body[:, 1])), float(np.min(uv_grid[:, 1])))
    vmax = float(np.max(uv_body[:, 1]))

    span_v = max(vmax - vmin, 1e-3)
    span_u = max(umax - umin, 1e-3)
    # Body + grid fill ~84% of panel height, leaving clean headroom at top for clip title
    total_v = max(span_v / 0.84, (span_u * 1.07) / panel_aspect)
    total_u = total_v * panel_aspect

    u_ctr = 0.5 * (umin + umax)
    extra_v = total_v - span_v
    v_lo = vmin - 0.22 * extra_v
    v_hi = v_lo + total_v
    return dist, (u_ctr - 0.5 * total_u, u_ctr + 0.5 * total_u, v_lo, v_hi)


def _projected_capsule_poly(
    u0: float, v0: float, sr0: float,
    u1: float, v1: float, sr1: float,
) -> np.ndarray:
    """Exact 2D silhouette polygon of a projected 3D tapered capsule."""
    dx = u1 - u0
    dy = v1 - v0
    L = math.hypot(dx, dy)
    if L <= abs(sr0 - sr1) + 1e-5:
        uc, vc, rc = (u0, v0, sr0) if sr0 >= sr1 else (u1, v1, sr1)
        ang = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
        return np.column_stack([uc + rc * np.cos(ang), vc + rc * np.sin(ang)])

    theta0 = math.atan2(dy, dx)
    cos_d = max(-1.0, min(1.0, (sr0 - sr1) / L))
    delta = math.acos(cos_d)
    a1 = np.linspace(theta0 - delta, theta0 + delta, 8)
    a0 = np.linspace(theta0 + delta, theta0 + 2.0 * math.pi - delta, 8)
    x = np.concatenate([u1 + sr1 * np.cos(a1), u0 + sr0 * np.cos(a0)])
    y = np.concatenate([v1 + sr1 * np.sin(a1), v0 + sr0 * np.sin(a0)])
    return np.column_stack([x, y])


def _build_torso_hull_poly(
    scene: dict[str, Any],
    fi: int,
    eye: np.ndarray,
    R_cam: np.ndarray,
    focal: float,
) -> tuple[np.ndarray, float] | None:
    """Project continuous elliptical 3D torso silhouette (pelvis -> waist -> chest -> shoulders)."""
    P_f = scene["P_world"][fi]
    R_f = scene["R_world"][fi]
    e_left = scene["e_left"]
    e_fwd = scene["e_fwd"]
    e_up = scene["e_up"]

    pts_c = []
    w_lefts = []
    w_fwds = []
    r_as = []
    r_bs = []
    for j_idx, dy_up, a_lat, b_ap in scene["torso_stations"]:
        w_up = R_f[j_idx] @ e_up
        pts_c.append(P_f[j_idx] + w_up * dy_up)
        w_lefts.append(R_f[j_idx] @ e_left)
        w_fwds.append(R_f[j_idx] @ e_fwd)
        r_as.append(a_lat)
        r_bs.append(b_ap)

    spine_dir = normalize_vec(pts_c[-1] - pts_c[0], e_up)
    left_pts = []
    right_pts = []
    depths = []
    for p_c, wl, wf, a, b in zip(pts_c, w_lefts, w_fwds, r_as, r_bs):
        v_cam = normalize_vec(eye - p_c)
        t_sil = np.cross(spine_dir, v_cam)
        if float(np.linalg.norm(t_sil)) < 1e-4:
            t_sil = wl.copy()
        else:
            t_sil /= float(np.linalg.norm(t_sil))
        nx = float(np.dot(t_sil, wl))
        nz = float(np.dot(t_sil, wf))
        denom = max(math.hypot(a * nx, b * nz), 1e-6)
        r_off = ((a * a * nx) * wl + (b * b * nz) * wf) / denom
        left_pts.append(p_c + r_off)
        right_pts.append(p_c - r_off)
        _, dp_c = project_pts(p_c[None, :], eye, R_cam, focal)
        depths.append(float(dp_c[0]))

    # Add smooth bottom pelvis arc and top clavicle curve
    uv_l, _ = project_pts(np.asarray(left_pts), eye, R_cam, focal)
    uv_r, _ = project_pts(np.asarray(right_pts), eye, R_cam, focal)
    bot_mid = 0.5 * (uv_l[0] + uv_r[0])
    bot_dir = normalize_vec(
        np.array([uv_l[0, 1] - uv_r[0, 1], uv_r[0, 0] - uv_l[0, 0]], dtype=np.float64),
        np.array([0.0, -1.0]),
    )
    # Point bottom bulge downward in screen space (away from torso center)
    ctr_uv = 0.5 * (uv_l[-1] + uv_r[-1])
    if float(np.dot(bot_dir, bot_mid - ctr_uv)) < 0.0:
        bot_dir = -bot_dir
    bot_rad = 0.5 * float(np.linalg.norm(uv_l[0] - uv_r[0]))
    top_mid = 0.5 * (uv_l[-1] + uv_r[-1])
    top_rad = 0.5 * float(np.linalg.norm(uv_l[-1] - uv_r[-1]))

    bot_arc = []
    for ang in np.linspace(0.0, math.pi, 7)[1:-1]:
        u_pt = bot_mid + math.cos(ang) * (uv_r[0] - bot_mid) + math.sin(ang) * (0.40 * bot_rad * bot_dir)
        bot_arc.append(u_pt)
    top_arc = []
    for ang in np.linspace(0.0, math.pi, 7)[1:-1]:
        u_pt = top_mid + math.cos(ang) * (uv_l[-1] - top_mid) + math.sin(ang) * (-0.22 * top_rad * bot_dir)
        top_arc.append(u_pt)

    poly = np.vstack([uv_l, np.asarray(top_arc), uv_r[::-1], np.asarray(bot_arc)])
    return poly, float(np.mean(depths)) + 0.004


def draw_mocap_panel(
    ax: plt.Axes,
    scene: dict[str, Any],
    fi: int,
    dist: float,
    bounds: tuple[float, float, float, float],
    capsule_alpha: float,
) -> None:
    """Render one frame of one MoCap clip panel (floor grid, capsules, bones, 9 trackers)."""
    ax.clear()
    ax.set_facecolor(BG_HEX)
    ax.set_axis_off()
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal", adjustable="box")

    rx, rz = scene["root_xz"][fi]
    yf = scene["y_floor"]
    focal = 1.85
    target = np.array([rx, scene["y_mid"], rz], dtype=np.float64)
    eye, R_cam = make_camera(target, scene["elev_deg"], dist)

    # 1. Clean 25 cm world-snapped floor grid ONLY (no height walls or axes)
    gh = scene["grid_half"]
    step = 0.25
    xs = np.arange(math.floor((rx - gh) / step) * step, rx + gh + 1e-6, step)
    zs = np.arange(math.floor((rz - gh) / step) * step, rz + gh + 1e-6, step)
    gsegs = []
    for xg in xs:
        if abs(xg - rx) <= gh + 0.02:
            uv, _ = project_pts(np.array([[xg, yf, rz - gh], [xg, yf, rz + gh]]), eye, R_cam, focal)
            gsegs.append(uv)
    for zg in zs:
        if abs(zg - rz) <= gh + 0.02:
            uv, _ = project_pts(np.array([[rx - gh, yf, zg], [rx + gh, yf, zg]]), eye, R_cam, focal)
            gsegs.append(uv)
    if gsegs:
        ax.add_collection(LineCollection(gsegs, colors=GRID_HEX, linewidths=0.80, zorder=1))

    # Subtle floor stance contact rings when foot nears floor
    th_ang = np.linspace(0.0, 2.0 * math.pi, 25)
    for ank in (scene["lankle"][fi], scene["rankle"][fi]):
        if abs(ank[1] - yf) <= 0.055:
            c_pts = np.stack([
                ank[0] + 0.058 * np.cos(th_ang),
                np.full_like(th_ang, yf),
                ank[2] + 0.058 * np.sin(th_ang),
            ], axis=-1)
            uv, _ = project_pts(c_pts, eye, R_cam, focal)
            ax.plot(uv[:, 0], uv[:, 1], color=STANCE_HEX, linewidth=1.15, alpha=0.80, zorder=2)

    draw_lines: list[tuple[float, np.ndarray, Any, float]] = []
    draw_polys: list[tuple[float, np.ndarray, Any, Any, float]] = []

    skin_fc = (SKIN_RGBA[0], SKIN_RGBA[1], SKIN_RGBA[2], capsule_alpha)
    skin_ec = (SKIN_EDGE_RGBA[0], SKIN_EDGE_RGBA[1], SKIN_EDGE_RGBA[2], min(0.32, capsule_alpha * 1.5))

    # 2. Translucent anatomical body silhouette (torso hull + head + limb capsules)
    if capsule_alpha > 0.005:
        torso_res = _build_torso_hull_poly(scene, fi, eye, R_cam, focal)
        if torso_res is not None:
            t_poly, t_dp = torso_res
            draw_polys.append((t_dp, t_poly, skin_fc, skin_ec, 0.55))

        P_f = scene["P_world"][fi]
        if scene["head_c"] is not None:
            hc = scene["head_c"][fi]
            uv_h, dp_h = project_pts(hc[None, :], eye, R_cam, focal)
            dh = max(0.05, float(dp_h[0]))
            rh_uv = focal * scene["head_r"] / dh
            ang = np.linspace(0.0, 2.0 * math.pi, 22, endpoint=False)
            h_poly = np.column_stack([
                uv_h[0, 0] + rh_uv * np.cos(ang),
                uv_h[0, 1] + 1.16 * rh_uv * np.sin(ang),
            ])
            draw_polys.append((dh + 0.004, h_poly, skin_fc, skin_ec, 0.55))

        for j0, j1, r0, r1 in scene["limb_capsules"]:
            uv_c, dp_c = project_pts(np.stack([P_f[j0], P_f[j1]]), eye, R_cam, focal)
            d0, d1 = max(0.05, float(dp_c[0])), max(0.05, float(dp_c[1]))
            cap_poly = _projected_capsule_poly(
                float(uv_c[0, 0]), float(uv_c[0, 1]), focal * r0 / d0,
                float(uv_c[1, 0]), float(uv_c[1, 1]), focal * r1 / d1,
            )
            draw_polys.append((0.5 * (d0 + d1) + 0.004, cap_poly, skin_fc, skin_ec, 0.45))

    # 3. Articulated SlimeVR-colored bones (subdivided 4x for accurate limb-crossing Z-sort)
    for bname, p0_arr, p1_arr in scene["bones"]:
        p0, p1 = p0_arr[fi], p1_arr[fi]
        col = BONE_COLORS.get(bname, "#e2eef8")
        if "HAND" in bname:
            lw = 1.75
        elif "FOOT" in bname:
            lw = 2.15
        else:
            lw = 2.65
        for s in range(4):
            a0, a1 = s / 4.0, (s + 1) / 4.0
            q0 = (1.0 - a0) * p0 + a0 * p1
            q1 = (1.0 - a1) * p0 + a1 * p1
            uv, dp = project_pts(np.stack([q0, q1]), eye, R_cam, focal)
            draw_lines.append((float(np.mean(dp)), uv, col, lw))

    # 4. All 9 physical rectangular SlimeVR tracker boxes + colored top sticker plates
    ldir = np.array([0.38, 0.72, 0.58], dtype=np.float64)
    ldir /= float(np.linalg.norm(ldir))
    for k in range(9):
        id_hex = TRACKER_COLORS[k]
        id_rgb = hex_to_rgb01(id_hex)
        edge_rgb = tuple(np.clip(0.75 * id_rgb + 0.25 * np.array([0.85, 0.94, 1.0]), 0.0, 1.0))
        body_rgb = 0.32 * id_rgb + 0.68 * BOX_BODY_BASE

        anc = scene["t_anc"][fi, k]
        pos = scene["t_pos"][fi, k]
        rot = scene["t_rot"][fi, k]

        uv_t, dp_t = project_pts(np.stack([anc, pos]), eye, R_cam, focal)
        draw_lines.append((float(np.mean(dp_t)) + 0.006, uv_t, TETHER_HEX, 0.95))

        vw = pos + BOX_VERTS @ rot.T
        uv_v, dp_v = project_pts(vw, eye, R_cam, focal)
        nw = BOX_NORMALS @ rot.T
        for f_idx, f_verts in enumerate(BOX_FACES):
            f_center = np.mean(vw[list(f_verts)], axis=0)
            if float(np.dot(nw[f_idx], eye - f_center)) <= 0.0:
                continue
            shade = 0.72 + 0.28 * max(0.0, float(np.dot(nw[f_idx], ldir)))
            fc = tuple(np.clip(body_rgb * (1.18 if f_idx == 1 else 1.0) * shade, 0.0, 1.0))
            draw_polys.append((float(np.mean(dp_v[list(f_verts)])), uv_v[list(f_verts)], fc, edge_rgb, 0.90))
            if f_idx == 1:
                fp_w = pos + STICKER_PLATE_POSZ @ rot.T
                uv_fp, dp_fp = project_pts(fp_w, eye, R_cam, focal)
                draw_polys.append((float(np.mean(dp_fp)) - 0.002, uv_fp, tuple(id_rgb), "none", 0.0))

    # Painter's algorithm Z-sort + contiguous batching
    items: list[tuple[float, int, Any]] = (
        [(-d, 0, (uv, col, lw)) for d, uv, col, lw in draw_lines]
        + [(-d, 1, (uv, fc, ec, lw)) for d, uv, fc, ec, lw in draw_polys]
    )
    items.sort(key=lambda x: (x[0], x[1]))

    z_cur = 10.0
    i, n_items = 0, len(items)
    while i < n_items:
        kind = items[i][1]
        if kind == 0:
            segs, cols, lws = [], [], []
            while i < n_items and items[i][1] == 0:
                uv, col, lw = items[i][2]
                segs.append(uv)
                cols.append(col)
                lws.append(lw)
                i += 1
            ax.add_collection(
                LineCollection(segs, colors=cols, linewidths=lws, capstyle="round", joinstyle="round", zorder=z_cur)
            )
        else:
            verts, fcs, ecs, lws = [], [], [], []
            while i < n_items and items[i][1] == 1:
                uv, fc, ec, lw = items[i][2]
                verts.append(uv)
                fcs.append(fc)
                ecs.append(ec)
                lws.append(lw)
                i += 1
            ax.add_collection(PolyCollection(verts, facecolors=fcs, edgecolors=ecs, linewidths=lws, zorder=z_cur))
        z_cur += 1.0

    # Clean per-box title ONLY: `<clip name> (<t0>..t1 s)`
    ax.text(
        0.50, 0.975, scene["label"],
        transform=ax.transAxes, ha="center", va="top",
        color=TITLE_HEX, fontsize=10.6, fontweight="bold", family="sans-serif",
        zorder=1000,
    )


# ---------------------------------------------------------------------------
# Multi-Clip 2x4 Canvas Assembly & Global-Palette GIF Export
# ---------------------------------------------------------------------------
def render_grid(
    clip_specs: list[dict[str, Any]],
    dataset_name: str,
    out_gif: Path | None,
    out_png: Path | None,
    n_frames: int = 100,
    fps: int = 20,
    width_px: int = 1600,
    height_px: int = 960,
    azim_deg: float = 45.0,
    elev_deg: float = 18.0,
    capsule_alpha: float = 0.16,
    follow_root: bool = True,
    png_only: bool = False,
    strap_profile: str = "nikki",
    ik_config: Path | None = None,
) -> None:
    """Render 2x4 MoCap showcase PNG and/or looping GIF."""
    t_wall0 = time.perf_counter()
    assert len(clip_specs) == 8, f"Expected exactly 8 clips for 2x4 grid, got {len(clip_specs)}"
    nikki_profile = load_nikki_strap_profile(ik_config) if strap_profile == "nikki" else None

    scenes: list[dict[str, Any]] = []
    for sp in clip_specs:
        bvh_d = load_bvh_window(
            sp["source"],
            t0=sp["t0"],
            clip_sec=sp["clip_sec"],
            n_out_frames=n_frames,
            is_text=bool(sp.get("is_text", False)),
        )
        t0_lbl = bvh_d["t_start"]
        t1_lbl = bvh_d["t_end"]
        lbl = f"{sp['name']} ({t0_lbl:.1f}..{t1_lbl:.1f} s)"
        scenes.append(
            build_mocap_scene(
                bvh_d,
                lbl,
                azim_deg=azim_deg,
                elev_deg=elev_deg,
                follow_root=follow_root,
                strap_profile=strap_profile,
                nikki_profile=nikki_profile,
            )
        )

    dpi = 100
    fig_w, fig_h = width_px / dpi, height_px / dpi
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=BG_HEX)

    # Background overlay axes for clean 1-line header, dividers, and single-row bottom legend
    ax_ov = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, xticks=[], yticks=[], zorder=0)
    ax_ov.set_xlim(0.0, 1.0)
    ax_ov.set_ylim(0.0, 1.0)
    ax_ov.set_axis_off()

    # Single clean 1-line top header
    header_txt = f"MotionCap - {dataset_name}"
    fig.text(
        0.50, 0.968, header_txt,
        ha="center", va="center", color=TITLE_HEX, fontsize=15.5, fontweight="bold", family="sans-serif",
    )

    # Grid geometry: 2 rows x 4 columns
    left_m, right_m = 0.010, 0.990
    top_y, bot_y = 0.932, 0.062
    col_gap, row_gap = 0.008, 0.014
    cell_w = (right_m - left_m - 3.0 * col_gap) / 4.0
    cell_h = (top_y - bot_y - row_gap) / 2.0
    panel_aspect = (cell_w * fig_w) / (cell_h * fig_h)

    # Subtle divider lines (top header, bottom color key, row split, 3 column splits)
    ax_ov.plot([0.02, 0.98], [0.938, 0.938], color=DIVIDER_HEX, linewidth=1.2)
    ax_ov.plot([0.02, 0.98], [0.056, 0.056], color=DIVIDER_HEX, linewidth=1.2)
    mid_y = bot_y + cell_h + 0.5 * row_gap
    ax_ov.plot([0.02, 0.98], [mid_y, mid_y], color=DIVIDER_HEX, linewidth=1.0)
    for c in (1, 2, 3):
        x_div = left_m + c * cell_w + (c - 0.5) * col_gap
        ax_ov.plot([x_div, x_div], [bot_y + 0.005, top_y - 0.005], color=DIVIDER_HEX, linewidth=1.0)

    # Single-row 9-tracker sticker color key at the bottom
    leg_xs = np.linspace(0.050, 0.870, 9)
    ly = 0.028
    sw_w, sw_h = 0.0105, 0.0175
    for k in range(9):
        lx = float(leg_xs[k])
        col_hex = TRACKER_COLORS[k]
        # Mini rectangular SlimeVR housing + filled colored top sticker swatch
        ax_ov.add_patch(
            FancyBboxPatch(
                (lx - 0.002, ly - 0.5 * sw_h - 0.0025),
                sw_w + 0.004,
                sw_h + 0.005,
                boxstyle="round,pad=0.0005,rounding_size=0.002",
                facecolor="#142d3e",
                edgecolor="#5c89a6",
                linewidth=0.8,
                zorder=4,
            )
        )
        ax_ov.add_patch(
            Rectangle((lx, ly - 0.5 * sw_h), sw_w, sw_h, facecolor=col_hex, edgecolor="none", zorder=5)
        )
        fig.text(
            lx + sw_w + 0.0055, ly, TRACKER_NAMES[k],
            ha="left", va="center", color=SUBTITLE_HEX, fontsize=9.1, fontweight="bold", family="monospace",
        )

    axes: list[plt.Axes] = []
    cam_params: list[tuple[float, tuple[float, float, float, float]]] = []
    for idx, sc in enumerate(scenes):
        r = idx // 4
        c = idx % 4
        x0 = left_m + c * (cell_w + col_gap)
        y0 = top_y - (r + 1) * cell_h - r * row_gap
        ax = fig.add_axes([x0, y0, cell_w, cell_h], facecolor=BG_HEX)
        axes.append(ax)
        cam_params.append(compute_tight_panel_camera_and_bounds(sc, panel_aspect))

    preview_fi = min(n_frames - 1, max(0, n_frames // 2))

    if png_only:
        for ax, sc, (dist, bnds) in zip(axes, scenes, cam_params):
            draw_mocap_panel(ax, sc, preview_fi, dist, bnds, capsule_alpha)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3].copy()
        im_rgb = Image.fromarray(buf, mode="RGB")
        plt.close(fig)
        if out_png is not None:
            out_png.parent.mkdir(parents=True, exist_ok=True)
            im_rgb.save(out_png, format="PNG", optimize=True)
            print(f"Saved preview PNG: {out_png} ({im_rgb.size[0]}x{im_rgb.size[1]}, {out_png.stat().st_size / 1e3:.1f} KB)")
        return

    frames_rgb: list[Image.Image] = []
    for fi in range(n_frames):
        for ax, sc, (dist, bnds) in zip(axes, scenes, cam_params):
            draw_mocap_panel(ax, sc, fi, dist, bnds, capsule_alpha)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3].copy()
        im_rgb = Image.fromarray(buf, mode="RGB")
        frames_rgb.append(im_rgb)
        if fi == preview_fi and out_png is not None:
            out_png.parent.mkdir(parents=True, exist_ok=True)
            im_rgb.save(out_png, format="PNG", optimize=True)
        if (fi + 1) % 20 == 0 or (fi + 1) == n_frames:
            print(f"Rendered {fi + 1}/{n_frames} frames ({time.perf_counter() - t_wall0:.1f} s)", flush=True)

    plt.close(fig)

    if out_gif is not None:
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        w, h = frames_rgb[0].size
        n_sample = min(25, n_frames)
        sample_idx = np.linspace(0, n_frames - 1, n_sample, dtype=int)
        mw, mh = max(1, w // 2), max(1, h // 2)
        grid_n = max(1, math.ceil(math.sqrt(n_sample)))
        montage = Image.new("RGB", (grid_n * mw, grid_n * mh))
        for k, idx in enumerate(sample_idx):
            tile = frames_rgb[int(idx)].resize((mw, mh), Image.Resampling.NEAREST)
            montage.paste(tile, ((k % grid_n) * mw, (k // grid_n) * mh))
        global_pal = montage.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        quant_frames = [fr.quantize(palette=global_pal, dither=Image.Dither.NONE) for fr in frames_rgb]
        del frames_rgb, montage
        gc.collect()

        duration_ms = max(10, int(round(1000.0 / fps)))
        quant_frames[0].save(
            out_gif,
            save_all=True,
            append_images=quant_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
            disposal=2,
        )
        print(
            f"Saved GIF: {out_gif} ({out_gif.stat().st_size / 1e6:.2f} MB, "
            f"{w}x{h}, {n_frames} frames @ {fps} fps = {n_frames * duration_ms / 1000.0:.2f} s)"
        )
    if out_png is not None and out_png.exists():
        print(f"Saved preview PNG: {out_png} ({out_png.stat().st_size / 1e3:.1f} KB)")


# ---------------------------------------------------------------------------
# Clip Selection & Synthetic Self-Test BVH Generator
# ---------------------------------------------------------------------------
def select_random_bvh_clips(
    input_dir: Path,
    clip_sec: float,
    seed: int,
    n_clips: int = 8,
) -> list[dict[str, Any]]:
    """Scan `input_dir` recursively for BVH files >= `clip_sec` and pick 8 diverse random clips."""
    all_bvh = sorted(input_dir.rglob("*.bvh"))
    if not all_bvh:
        raise FileNotFoundError(f"No .bvh files found under {input_dir}")

    rng = random.Random(None if seed < 0 else seed)
    valid: list[tuple[Path, float]] = []
    fallback: list[tuple[Path, float]] = []
    for p in all_bvh:
        try:
            nf, ft, dur = probe_bvh_duration(p)
        except Exception:
            continue
        if nf < 10 or ft <= 0.0:
            continue
        if dur >= clip_sec:
            valid.append((p, dur))
        else:
            fallback.append((p, dur))

    pool = valid if len(valid) >= n_clips else (valid + sorted(fallback, key=lambda x: -x[1]))
    if len(pool) < n_clips:
        raise ValueError(f"Found only {len(pool)} readable BVH files under {input_dir}; need {n_clips}.")

    chosen = rng.sample(pool, n_clips)
    specs: list[dict[str, Any]] = []
    for p, dur in chosen:
        max_t0 = max(0.0, dur - clip_sec)
        t0 = round(rng.uniform(0.0, max_t0), 1) if max_t0 > 0.1 else 0.0
        specs.append({
            "name": p.stem[:20],
            "source": p,
            "t0": t0,
            "clip_sec": clip_sec,
            "is_text": False,
        })
    return specs


def _make_synthetic_cmu_bvh(motion_kind: str, fps: float = 120.0, dur_sec: float = 5.5) -> str:
    """Create a realistic CMU-format BVH string in memory with full spine, legs, arms, and hands."""
    header = """HIERARCHY
ROOT Hips
{
\tOFFSET 0.00 0.00 0.00
\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
\tJOINT LHipJoint
\t{
\t\tOFFSET 0.0 0.0 0.0
\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\tJOINT LeftUpLeg
\t\t{
\t\t\tOFFSET 1.85 -1.10 0.00
\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\tJOINT LeftLeg
\t\t\t{
\t\t\t\tOFFSET 0.25 -7.30 0.00
\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\tJOINT LeftFoot
\t\t\t\t{
\t\t\t\t\tOFFSET 0.00 -7.10 0.00
\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\tJOINT LeftToeBase
\t\t\t\t\t{
\t\t\t\t\t\tOFFSET 0.00 -0.80 2.30
\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\tEnd Site
\t\t\t\t\t\t{
\t\t\t\t\t\t\tOFFSET 0.00 0.00 1.15
\t\t\t\t\t\t}
\t\t\t\t\t}
\t\t\t\t}
\t\t\t}
\t\t}
\t}
\tJOINT RHipJoint
\t{
\t\tOFFSET 0.0 0.0 0.0
\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\tJOINT RightUpLeg
\t\t{
\t\t\tOFFSET -1.85 -1.10 0.00
\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\tJOINT RightLeg
\t\t\t{
\t\t\t\tOFFSET -0.25 -7.30 0.00
\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\tJOINT RightFoot
\t\t\t\t{
\t\t\t\t\tOFFSET 0.00 -7.10 0.00
\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\tJOINT RightToeBase
\t\t\t\t\t{
\t\t\t\t\t\tOFFSET 0.00 -0.80 2.30
\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\tEnd Site
\t\t\t\t\t\t{
\t\t\t\t\t\t\tOFFSET 0.00 0.00 1.15
\t\t\t\t\t\t}
\t\t\t\t\t}
\t\t\t\t}
\t\t\t}
\t\t}
\t}
\tJOINT LowerBack
\t{
\t\tOFFSET 0.00 1.90 0.00
\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\tJOINT Spine
\t\t{
\t\t\tOFFSET 0.00 2.15 0.00
\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\tJOINT Spine1
\t\t\t{
\t\t\t\tOFFSET 0.00 2.65 0.00
\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\tJOINT Neck
\t\t\t\t{
\t\t\t\t\tOFFSET 0.00 2.40 0.00
\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\tJOINT Head
\t\t\t\t\t{
\t\t\t\t\t\tOFFSET 0.00 1.75 0.00
\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\tEnd Site
\t\t\t\t\t\t{
\t\t\t\t\t\t\tOFFSET 0.00 3.10 0.00
\t\t\t\t\t\t}
\t\t\t\t\t}
\t\t\t\t}
\t\t\t\tJOINT LeftShoulder
\t\t\t\t{
\t\t\t\t\tOFFSET 1.10 2.00 0.00
\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\tJOINT LeftArm
\t\t\t\t\t{
\t\t\t\t\t\tOFFSET 2.30 -0.25 0.00
\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\tJOINT LeftForeArm
\t\t\t\t\t\t{
\t\t\t\t\t\t\tOFFSET 4.85 0.00 0.00
\t\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\t\tJOINT LeftHand
\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\tOFFSET 4.20 0.00 0.00
\t\t\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\t\t\tJOINT LeftHandIndex1
\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\tOFFSET 1.35 0.00 0.00
\t\t\t\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\t\t\t\tEnd Site
\t\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\t\tOFFSET 0.85 0.00 0.00
\t\t\t\t\t\t\t\t\t}
\t\t\t\t\t\t\t\t}
\t\t\t\t\t\t\t\tJOINT LThumb
\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\tOFFSET 0.65 -0.20 0.65
\t\t\t\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\t\t\t\tEnd Site
\t\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\t\tOFFSET 0.55 0.00 0.45
\t\t\t\t\t\t\t\t\t}
\t\t\t\t\t\t\t\t}
\t\t\t\t\t\t\t}
\t\t\t\t\t\t}
\t\t\t\t\t}
\t\t\t\t}
\t\t\t\tJOINT RightShoulder
\t\t\t\t{
\t\t\t\t\tOFFSET -1.10 2.00 0.00
\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\tJOINT RightArm
\t\t\t\t\t{
\t\t\t\t\t\tOFFSET -2.30 -0.25 0.00
\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\tJOINT RightForeArm
\t\t\t\t\t\t{
\t\t\t\t\t\t\tOFFSET -4.85 0.00 0.00
\t\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\t\tJOINT RightHand
\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\tOFFSET -4.20 0.00 0.00
\t\t\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\t\t\tJOINT RightHandIndex1
\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\tOFFSET -1.35 0.00 0.00
\t\t\t\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\t\t\t\tEnd Site
\t\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\t\tOFFSET -0.85 0.00 0.00
\t\t\t\t\t\t\t\t\t}
\t\t\t\t\t\t\t\t}
\t\t\t\t\t\t\t\tJOINT RThumb
\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\tOFFSET -0.65 -0.20 0.65
\t\t\t\t\t\t\t\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\t\t\t\t\t\t\t\tEnd Site
\t\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\t\tOFFSET -0.55 0.00 0.45
\t\t\t\t\t\t\t\t\t}
\t\t\t\t\t\t\t\t}
\t\t\t\t\t\t\t}
\t\t\t\t\t\t}
\t\t\t\t\t}
\t\t\t\t}
\t\t\t}
\t\t}
\t}
}"""
    # 27 joints * 3 rot + 3 root pos = 84 channels
    # Order: Hips(6), LHip(3), LUpLeg(3), LLeg(3), LFoot(3), LToe(3),
    # RHip(3), RUpLeg(3), RLeg(3), RFoot(3), RToe(3),
    # LowerBack(3), Spine(3), Spine1(3), Neck(3), Head(3),
    # LSh(3), LArm(3), LFore(3), LHand(3), LIdx(3), LThm(3),
    # RSh(3), RArm(3), RFore(3), RHand(3), RIdx(3), RThm(3) -> 28 joints = 87 channels!
    n_f = int(round(dur_sec * fps))
    ft = 1.0 / fps
    lines = [header, "MOTION", f"Frames: {n_f}", f"Frame Time: {ft:.6f}"]

    for fi in range(n_f):
        t = fi * ft
        w = 2.0 * math.pi * 0.8 * t
        row = [0.0] * 87
        # Root height in CMU units (~16.3 units above ground)
        row[1] = 16.3

        # Baseline relaxed arms down from T-pose (Zrot: Left=-78 deg, Right=+78 deg)
        l_arm_z, r_arm_z = -78.0, 78.0
        l_arm_x, r_arm_x = 0.0, 0.0
        l_fore_y, r_fore_y = 14.0, -14.0
        l_hip_x, r_hip_x = 0.0, 0.0
        l_knee_x, r_knee_x = 0.0, 0.0
        spine_x, spine_y, spine_z = 0.0, 0.0, 0.0

        if motion_kind == "walk":
            row[2] = 6.0 * t
            row[1] = 16.1 + 0.55 * abs(math.sin(w))
            l_hip_x = -26.0 * math.sin(w)
            r_hip_x = 26.0 * math.sin(w)
            l_knee_x = max(0.0, 48.0 * math.cos(w))
            r_knee_x = max(0.0, -48.0 * math.cos(w))
            l_arm_x = 24.0 * math.sin(w)
            r_arm_x = -24.0 * math.sin(w)
            l_fore_y, r_fore_y = 26.0, -26.0
        elif motion_kind == "jacks":
            p = 0.5 * (1.0 - math.cos(w * 0.9))
            row[1] = 16.3 + 1.0 * p
            l_arm_z = -78.0 + 132.0 * p
            r_arm_z = 78.0 - 132.0 * p
            row[9] = 16.0 * p
            row[24] = -16.0 * p
        elif motion_kind == "squat":
            p = 0.5 * (1.0 - math.cos(w * 0.65))
            row[1] = 16.3 - 5.2 * p
            l_hip_x = r_hip_x = -68.0 * p
            l_knee_x = r_knee_x = 112.0 * p
            spine_x = 26.0 * p
            l_arm_z, r_arm_z = -74.0, 74.0
            l_arm_x = r_arm_x = -65.0 * p
        elif motion_kind == "boxing":
            row[1] = 15.8
            l_hip_x, r_hip_x = -16.0, 12.0
            l_knee_x, r_knee_x = 24.0, 18.0
            spine_y = 22.0 * math.sin(w * 1.4)
            p_l = max(0.0, math.sin(w * 1.4))
            p_r = max(0.0, -math.sin(w * 1.4))
            l_arm_z, r_arm_z = -55.0 + 30.0 * p_l, 55.0 - 30.0 * p_r
            l_arm_x = -40.0 - 45.0 * p_l
            r_arm_x = -40.0 - 45.0 * p_r
            l_fore_y = 80.0 * (1.0 - 0.8 * p_l)
            r_fore_y = -80.0 * (1.0 - 0.8 * p_r)
        elif motion_kind == "kick":
            p = max(0.0, math.sin(w * 0.9))
            r_hip_x = -75.0 * p
            r_knee_x = 22.0 * (1.0 - p)
            l_arm_z, r_arm_z = -62.0, 62.0
            l_arm_x = -25.0 * p
            r_arm_x = 20.0 * p
            spine_x = -12.0 * p
        elif motion_kind == "reach":
            p = math.sin(w * 0.8)
            spine_z = 22.0 * p
            spine_y = 18.0 * math.cos(w * 0.8)
            l_arm_z = -20.0 + 55.0 * max(0.0, p)
            r_arm_z = 20.0 - 55.0 * max(0.0, -p)
            l_fore_y, r_fore_y = 28.0, -28.0
        elif motion_kind == "twist":
            spine_y = 35.0 * math.sin(w)
            spine_x = 25.0 * (0.5 - 0.5 * math.cos(w))
            l_arm_z, r_arm_z = -68.0, 68.0
            l_arm_x = 32.0 * math.sin(w)
            r_arm_x = -32.0 * math.sin(w)
        else:  # march & wave
            p = math.sin(w * 1.1)
            l_hip_x = -52.0 * max(0.0, p)
            l_knee_x = 78.0 * max(0.0, p)
            r_hip_x = -52.0 * max(0.0, -p)
            r_knee_x = 78.0 * max(0.0, -p)
            l_arm_z = 48.0
            l_fore_y = 40.0 + 30.0 * math.sin(w * 2.2)
            r_arm_x = -30.0 * max(0.0, p)

        # Assign channels carefully:
        # LUpLeg=9..11, LLeg=12..14; RUpLeg=24..26, RLeg=27..29
        row[10] = l_hip_x
        row[13] = l_knee_x
        row[25] = r_hip_x
        row[28] = r_knee_x
        # Spine=39..41, Spine1=42..44
        row[40] = 0.5 * spine_x
        row[41] = 0.5 * spine_y
        row[39] = 0.5 * spine_z
        row[43] = 0.5 * spine_x
        row[44] = 0.5 * spine_y
        row[42] = 0.5 * spine_z
        # LeftArm=54..56, LeftForeArm=57..59, LeftHand=60..62
        row[54] = l_arm_z
        row[55] = l_arm_x
        row[59] = l_fore_y
        # RightArm=72..74, RightForeArm=75..77, RightHand=78..80
        row[72] = r_arm_z
        row[73] = r_arm_x
        row[77] = r_fore_y

        lines.append(" ".join(f"{v:.3f}" for v in row))
    return "\n".join(lines)


def run_self_test(
    out_png: Path,
    dataset_name: str,
    also_gif: Path | None = None,
    strap_profile: str = "nikki",
    ik_config: Path | None = None,
) -> None:
    """Test BVH parsing, SLERP resampling, capsules, 9 trackers, and 2x4 rendering on synthetic BVHs."""
    demo_motions = [
        ("02_01_walk", "walk"),
        ("14_03_jacks", "jacks"),
        ("09_05_squat", "squat"),
        ("13_11_boxing", "boxing"),
        ("17_02_kick", "kick"),
        ("35_08_reach", "reach"),
        ("64_04_twist", "twist"),
        ("86_02_march", "march"),
    ]
    clip_specs = [
        {
            "name": name,
            "source": _make_synthetic_cmu_bvh(kind, fps=120.0, dur_sec=5.5),
            "t0": 0.2,
            "clip_sec": 5.0,
            "is_text": True,
        }
        for name, kind in demo_motions
    ]
    render_grid(
        clip_specs=clip_specs,
        dataset_name=dataset_name,
        out_gif=also_gif,
        out_png=out_png,
        n_frames=100,
        fps=20,
        png_only=(also_gif is None),
        strap_profile=strap_profile,
        ik_config=ik_config,
    )


def build_default_showcase_clips(cmu_data_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return the curated 8-clip CMU showcase list (with clean 91_01 Walk Figure Eight)."""
    base = cmu_data_dir or (PROJ_ROOT / "data" / "cmu_mocap" / "data")
    specs: list[dict[str, Any]] = []
    for item in DEFAULT_CMU_SHOWCASE_CLIPS:
        specs.append({
            "name": str(item["name"]),
            "source": base / str(item["rel_path"]),
            "t0": float(item["t0"]),
            "clip_sec": float(item.get("clip_sec", 5.0)),
            "is_text": False,
        })
    return specs


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Render 2x4 (8x5s @ 20fps) CMU BVH MoCap showcase GIF with SlimeVR trackers."
    )
    ap.add_argument("--input-dir", type=Path, default=None, help="Directory scanned recursively for *.bvh clips.")
    ap.add_argument("--bvh-files", type=Path, nargs="+", default=None, help="Explicit list of 8 BVH files.")
    ap.add_argument("--clips-json", type=Path, default=None, help="Optional JSON list of 8 {path,name,t0} objects.")
    ap.add_argument(
        "--default-showcase",
        action="store_true",
        help="Use curated 8-clip CMU MoCap showcase preset (including clean 91_01 Walk Figure Eight).",
    )
    ap.add_argument(
        "--strap-profile",
        type=str,
        choices=("nikki", "generic"),
        default="nikki",
        help="Tracker mounting profile: 'nikki' (real learned offsets from ik_heading_config.yml, default) or 'generic'.",
    )
    ap.add_argument(
        "--ik-config",
        type=Path,
        default=None,
        help="Optional path to ik_heading_config.yml (default: %%APPDATA%%/dev.slimevr.SlimeVR/ik_heading_config.yml).",
    )
    ap.add_argument(
        "--dataset-name",
        type=str,
        default="CMU Graphics Lab Motion Capture Database",
        help="Official dataset name for top header: `MotionCap - <dataset-name>`.",
    )
    ap.add_argument("--out-gif", type=Path, default=None, help="Output 2x4 GIF path.")
    ap.add_argument("--out-png", type=Path, default=None, help="Optional preview PNG path.")
    ap.add_argument("--clip-sec", type=float, default=5.0, help="Clip duration in seconds (default: 5.0).")
    ap.add_argument("--fps", type=int, default=20, help="Output GIF frame rate (default: 20).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (-1 for non-deterministic).")
    ap.add_argument("--width", type=int, default=1600, help="Canvas width in pixels (default: 1600).")
    ap.add_argument("--height", type=int, default=960, help="Canvas height in pixels (default: 960).")
    ap.add_argument("--azim-deg", type=float, default=45.0, help="3/4 camera azimuth angle in deg (default: 45.0).")
    ap.add_argument("--elev-deg", type=float, default=18.0, help="Camera elevation angle in deg (default: 18.0).")
    ap.add_argument("--capsule-alpha", type=float, default=0.16, help="Body silhouette alpha (default: 0.16).")
    ap.add_argument("--no-follow-root", action="store_true", help="Keep floor fixed instead of tracking hip XZ.")
    ap.add_argument("--png-only", action="store_true", help="Render only the preview PNG (fast QA).")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic in-memory CMU BVH self-test.")
    ap.add_argument("--self-test-gif", type=Path, default=None, help="Optional GIF output during --self-test.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        out_png = args.out_png or DEFAULT_SELFTEST_PNG
        run_self_test(
            out_png=out_png,
            dataset_name=args.dataset_name,
            also_gif=args.self_test_gif,
            strap_profile=args.strap_profile,
            ik_config=args.ik_config,
        )
        return

    n_frames = max(2, int(round(args.clip_sec * args.fps)))
    default_out_gif_name = "mocap_showcase_2x4.gif"
    if args.clips_json is not None:
        raw = json.loads(args.clips_json.read_text(encoding="utf-8"))
        clip_specs = [
            {
                "name": str(item.get("name", Path(item["path"]).stem[:20])),
                "source": Path(item["path"]),
                "t0": float(item.get("t0", 0.0)),
                "clip_sec": float(item.get("clip_sec", args.clip_sec)),
                "is_text": False,
            }
            for item in raw[:8]
        ]
    elif args.bvh_files is not None:
        files = list(args.bvh_files)
        if len(files) != 8:
            raise ValueError(f"--bvh-files requires 8 files (got {len(files)}).")
        rng = random.Random(None if args.seed < 0 else args.seed)
        clip_specs = []
        for p in files:
            _, _, dur = probe_bvh_duration(p)
            max_t0 = max(0.0, dur - args.clip_sec)
            t0 = round(rng.uniform(0.0, max_t0), 1) if max_t0 > 0.1 else 0.0
            clip_specs.append({"name": p.stem[:20], "source": p, "t0": t0, "clip_sec": args.clip_sec, "is_text": False})
    elif args.input_dir is not None:
        clip_specs = select_random_bvh_clips(args.input_dir, clip_sec=args.clip_sec, seed=args.seed, n_clips=8)
    elif args.default_showcase or (PROJ_ROOT / "data" / "cmu_mocap" / "data" / "091" / "91_01.bvh").is_file():
        clip_specs = build_default_showcase_clips()
        default_out_gif_name = "cmu_mocap_2x4_showcase.gif"
    else:
        raise SystemExit("Provide --self-test, --default-showcase, --input-dir, --bvh-files, or --clips-json.")

    out_gif = args.out_gif
    if out_gif is None and not args.png_only:
        out_gif = PROJ_ROOT / "results" / default_out_gif_name
    out_png = args.out_png
    if out_png is None and out_gif is not None:
        out_png = out_gif.with_name(f"{out_gif.stem}_preview.png")

    render_grid(
        clip_specs=clip_specs,
        dataset_name=args.dataset_name,
        out_gif=out_gif,
        out_png=out_png,
        n_frames=n_frames,
        fps=args.fps,
        width_px=args.width,
        height_px=args.height,
        azim_deg=args.azim_deg,
        elev_deg=args.elev_deg,
        capsule_alpha=args.capsule_alpha,
        follow_root=not args.no_follow_root,
        png_only=args.png_only,
        strap_profile=args.strap_profile,
        ik_config=args.ik_config,
    )


if __name__ == "__main__":
    main()
