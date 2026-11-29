"""Render publication-grade DSP & Hardware-Architecture Signal-Flow Diagram.

Produces:
  results/system_architecture_signal_flow.png  (3200 x 1800 px @ 200 DPI)

Features:
  - Left-to-right embedded hardware / DSP block schematic matching the verified
    Pure-Kotlin SlimeVR AutoHeading & Downstream Kinematics codebase.
  - Far-left MRI-style 2.5D stacked translucent pose-slice ribbon rendered from a
    real ~0.80 s walking stride (131 raw 163.0 Hz frames, 5 lifted glowing green
    5 Hz keyframes) from sessions_highrate/rec_2026-11-23_105837.slimebin.
  - Strictly feedforward middle tracks (5 Hz TinyOri, 161-200 Hz
    OnlineTrackerPositionEstimator -> SVF4 + CoM Accel Physics,
    HmdRecenterGuard + Safety Squelch).
  - 9x9 Circular S^1 Graph Mixer (3.5 s CCD1 worker), HOLD / Active Gate,
    0.5 / 1.5 deg/s Slow Servo, vertical ONE-WAY FIREWALL, and downstream
    avatar pipeline (incl. HighDisturbanceTrackerFilter / K9_Final) ending
    in VR Avatar Output.

Pure ASCII, zero to_delete/ imports, low RAM (< 300 MB).
Usage:
  python tools/render_system_architecture_diagram.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from read_highrate_rec import load_slimebin


DEFAULT_REC = PROJ_ROOT / "sessions_highrate" / "rec_2026-11-23_105837.slimebin"
DEFAULT_OUT = PROJ_ROOT / "results" / "system_architecture_signal_flow.png"

# Stride selection: clean straight walk with strong L/R leg swing across 5 keyframes
STRIDE_T0 = 262.30
STRIDE_DUR = 0.80
N_VISUAL_SLICES = 21  # dt = 0.04 s (every 5th slice = 0.20 s -> exact 5 Hz)

# Dark-slate technical schematic palette
BG_CANVAS = "#09111E"
PANEL_BG = "#0D1829"
PANEL_BORDER = "#1F3654"
BLOCK_BG = "#101E33"
TEXT_MAIN = "#F8FAFC"
TEXT_PURE = "#FFFFFF"
TEXT_SUB = "#E2E8F0"

GREEN_MAIN = "#22C55E"
GREEN_BRIGHT = "#4ADE80"
GREEN_HDR = "#14532D"
GREEN_FILL = "#0D2419"

CYAN_MAIN = "#06B6D4"
CYAN_BRIGHT = "#38BDF8"
CYAN_HDR = "#0C4A6E"
CYAN_FILL = "#0B2033"

AMBER_MAIN = "#F59E0B"
AMBER_BRIGHT = "#FBBF24"
AMBER_HDR = "#78350F"
AMBER_FILL = "#24190B"

INDIGO_MAIN = "#6366F1"
INDIGO_BRIGHT = "#A5B4FC"
INDIGO_HDR = "#312E81"
INDIGO_FILL = "#151936"

TEAL_MAIN = "#14B8A6"
TEAL_BRIGHT = "#2DD4BF"
TEAL_HDR = "#134E4A"
TEAL_FILL = "#0B2426"

VIOLET_MAIN = "#8B5CF6"
VIOLET_BRIGHT = "#C4B5FD"
VIOLET_HDR = "#4C1D95"

ROSE_MAIN = "#F43F5E"
ROSE_BRIGHT = "#FB7185"
ROSE_BG = "#3B0918"

TRACKER_LABELS = [
    "HIP",
    "WAIST",
    "CHEST",
    "L_TH",
    "R_TH",
    "L_SH",
    "R_SH",
    "L_UA",
    "R_UA",
]

TRACKER_COLORS = [
    "#3B82F6",  # 0 HIP
    "#F97316",  # 1 WAIST
    "#FACC15",  # 2 CHEST
    "#A855F7",  # 3 L_THIGH
    "#84CC16",  # 4 R_THIGH
    "#22D3EE",  # 5 L_SHIN
    "#F43F5E",  # 6 R_SHIN
    "#E879F9",  # 7 L_UA
    "#34D399",  # 8 R_UA
]

BONE_PALETTE = {
    "head": "#FACC15",
    "neck": "#CBD5E1",
    "upper_chest": "#84CC16",
    "chest": "#A855F7",
    "waist": "#F97316",
    "hip": "#3B82F6",
    "pelvis": "#F472B6",
    "thigh": "#A3E635",
    "shin": "#2DD4BF",
    "foot": "#FDE047",
    "shoulder": "#38BDF8",
    "uarm": "#FB7185",
    "farm": "#F87171",
}


def q_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions (..., 4) to rotation matrices (..., 3, 3)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    inv = np.where(n > 1e-8, 1.0 / np.maximum(n, 1e-8), 1.0)
    x, y, z, w = x * inv, y * inv, z * inv, w * inv
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack([
        np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1),
        np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1),
        np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1),
    ], axis=-2)


def extract_stride_fk(rec_path: Path) -> dict[str, Any]:
    """Load real walking stride from .slimebin and compute 18-bone FK + 9 tracker positions."""
    data = load_slimebin(rec_path)
    t_all = data["t_s"]
    mask = (t_all >= STRIDE_T0) & (t_all <= STRIDE_T0 + STRIDE_DUR + 0.004)
    idx = np.where(mask)[0]
    if len(idx) < 40:
        raise RuntimeError(f"Expected >= 40 frames in stride window, got {len(idx)}")

    t_stride = t_all[idx] - t_all[idx[0]]
    bo = data["meta"]["boneOffsets"]

    ph = data["native_pos"][idx, 0].astype(np.float64)
    rh = q_xyzw_to_mat(data["native_rot"][idx, 0].astype(np.float64))
    r_imu = q_xyzw_to_mat(data["imu_adj_rot"][idx].astype(np.float64))

    l_head = float(bo["headShift"])
    l_neck = float(bo["neckLength"])
    l_uch = float(bo["upperChestLength"])
    l_ch = float(bo["chestLength"])
    l_wa = float(bo["waistLength"])
    l_hi = float(bo["hipLength"])
    wh = 0.5 * float(bo["hipsWidth"])
    ws = 0.5 * float(bo["shouldersWidth"])
    sd = float(bo["shouldersDistance"])
    l_ua = float(bo["upperArmLength"])
    l_la = float(bo["lowerArmLength"])
    l_ul = float(bo["upperLegLength"])
    l_ll = float(bo["lowerLegLength"])
    f_sh = float(bo.get("footShift", -0.05))
    l_foot = float(bo["footLength"])

    j_head = ph
    j_c7 = j_head + np.einsum("fij,j->fi", rh, [0.0, 0.0, l_head])
    j_uch = j_c7 + np.einsum("fij,j->fi", rh, [0.0, -l_neck, 0.0])
    j_ch = j_uch + np.einsum("fij,j->fi", r_imu[:, 2], [0.0, -l_uch, 0.0])
    j_wa = j_ch + np.einsum("fij,j->fi", r_imu[:, 2], [0.0, -l_ch, 0.0])
    j_hi = j_wa + np.einsum("fij,j->fi", r_imu[:, 1], [0.0, -l_wa, 0.0])
    j_ht = j_hi + np.einsum("fij,j->fi", r_imu[:, 0], [0.0, -l_hi, 0.0])

    j_lhip = j_ht + np.einsum("fij,j->fi", r_imu[:, 0], [-wh, 0.0, 0.0])
    j_rhip = j_ht + np.einsum("fij,j->fi", r_imu[:, 0], [+wh, 0.0, 0.0])
    j_lk = j_lhip + np.einsum("fij,j->fi", r_imu[:, 3], [0.0, -l_ul, 0.0])
    j_rk = j_rhip + np.einsum("fij,j->fi", r_imu[:, 4], [0.0, -l_ul, 0.0])
    j_la = j_lk + np.einsum("fij,j->fi", r_imu[:, 5], [0.0, -l_ll, -f_sh])
    j_ra = j_rk + np.einsum("fij,j->fi", r_imu[:, 6], [0.0, -l_ll, -f_sh])
    j_lf = j_la + np.einsum("fij,j->fi", r_imu[:, 5], [0.0, 0.0, -l_foot])
    j_rf = j_ra + np.einsum("fij,j->fi", r_imu[:, 6], [0.0, 0.0, -l_foot])

    j_lsh = j_uch + np.einsum("fij,j->fi", r_imu[:, 2], [-ws, -sd, 0.0])
    j_rsh = j_uch + np.einsum("fij,j->fi", r_imu[:, 2], [+ws, -sd, 0.0])
    j_lel = j_lsh + np.einsum("fij,j->fi", r_imu[:, 7], [0.0, -l_ua, 0.0])
    j_rel = j_rsh + np.einsum("fij,j->fi", r_imu[:, 8], [0.0, -l_ua, 0.0])
    j_lwr = j_lel + np.einsum("fij,j->fi", r_imu[:, 7], [0.0, -l_la, 0.0])
    j_rwr = j_rel + np.einsum("fij,j->fi", r_imu[:, 8], [0.0, -l_la, 0.0])

    local_offs = np.array([
        [0.0, -0.5 * l_hi, +0.055],      # 0 HIP
        [0.0, -0.5 * l_wa, +0.060],      # 1 WAIST
        [0.0, -0.5 * l_ch, -0.100],      # 2 CHEST
        [0.0, -0.5 * l_ul, -0.055],      # 3 L_THIGH
        [0.0, -0.5 * l_ul, -0.055],      # 4 R_THIGH
        [0.0, -0.5 * l_ll, -0.035],      # 5 L_SHIN
        [0.0, -0.5 * l_ll, -0.035],      # 6 R_SHIN
        [-0.065, -0.45 * l_ua, 0.0],     # 7 L_UA
        [+0.065, -0.45 * l_ua, 0.0],     # 8 R_UA
    ], dtype=np.float64)
    bone_heads = [j_hi, j_wa, j_ch, j_lhip, j_rhip, j_lk, j_rk, j_lsh, j_rsh]
    p_imu = np.zeros((len(idx), 9, 3), dtype=np.float64)
    for k in range(9):
        p_imu[:, k] = bone_heads[k] + np.einsum("fij,j->fi", r_imu[:, k], local_offs[k])

    # Align world XZ so walking vector runs cleanly along +X, floor y = 0
    y_floor = float(min(np.min(j_lf[:, 1]), np.min(j_rf[:, 1])))
    walk_vec = j_ht[-1, [0, 2]] - j_ht[0, [0, 2]]
    yaw_align = math.atan2(float(walk_vec[1]), float(walk_vec[0]))
    cy, sy = math.cos(yaw_align), math.sin(yaw_align)
    r_align = np.array([
        [cy, 0.0, sy],
        [0.0, 1.0, 0.0],
        [-sy, 0.0, cy],
    ], dtype=np.float64)

    origin = np.array([j_ht[0, 0], y_floor, j_ht[0, 2]], dtype=np.float64)

    def xform(pts: np.ndarray) -> np.ndarray:
        return np.einsum("ij,...j->...i", r_align, pts - origin)

    bones = [
        (xform(j_head), xform(j_c7), "head"),
        (xform(j_c7), xform(j_uch), "neck"),
        (xform(j_uch), xform(j_ch), "upper_chest"),
        (xform(j_ch), xform(j_wa), "chest"),
        (xform(j_wa), xform(j_hi), "waist"),
        (xform(j_hi), xform(j_ht), "hip"),
        (xform(j_ht), xform(j_lhip), "pelvis"),
        (xform(j_ht), xform(j_rhip), "pelvis"),
        (xform(j_lhip), xform(j_lk), "thigh"),
        (xform(j_rhip), xform(j_rk), "thigh"),
        (xform(j_lk), xform(j_la), "shin"),
        (xform(j_rk), xform(j_ra), "shin"),
        (xform(j_la), xform(j_lf), "foot"),
        (xform(j_ra), xform(j_rf), "foot"),
        (xform(j_uch), xform(j_lsh), "shoulder"),
        (xform(j_uch), xform(j_rsh), "shoulder"),
        (xform(j_lsh), xform(j_lel), "uarm"),
        (xform(j_rsh), xform(j_rel), "uarm"),
        (xform(j_lel), xform(j_lwr), "farm"),
        (xform(j_rel), xform(j_rwr), "farm"),
    ]

    return {
        "t_s": t_stride,
        "n_raw": len(idx),
        "eff_hz": float((len(idx) - 1) / max(1e-6, float(t_stride[-1]))),
        "bones": bones,
        "p_imu": xform(p_imu),
        "p_hip": xform(j_ht),
        "p_head": xform(j_head),
        "p_lf": xform(j_lf),
        "p_rf": xform(j_rf),
    }


def project_pose_local(
    pt3: np.ndarray,
    hip_center: np.ndarray,
    azim_deg: float = 32.0,
    elev_deg: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project local 3D skeleton coordinates around hip XZ onto 2D screen offsets."""
    rel = pt3.copy()
    rel[..., 0] -= hip_center[0]
    rel[..., 2] -= hip_center[2]
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    rx = rel[..., 0] * math.cos(az) - rel[..., 2] * math.sin(az)
    rz = rel[..., 0] * math.sin(az) + rel[..., 2] * math.cos(az)
    ry = rel[..., 1] * math.cos(el) - rz * math.sin(el)
    return rx, ry


def draw_mri_slice_ribbon(
    ax: plt.Axes,
    stride: dict[str, Any],
    y_floor_base: float = 22.4,
) -> dict[str, Any]:
    """Render 2.5D MRI-style stacked translucent pose-slice ribbon in Stage 1."""
    t_s = stride["t_s"]
    t_targets = np.linspace(0.0, STRIDE_DUR, N_VISUAL_SLICES)
    slice_idxs = np.searchsorted(t_s, t_targets)
    slice_idxs = np.clip(slice_idxs, 0, len(t_s) - 1)
    green_set = {0, 5, 10, 15, 20}

    # Ribbon layout inside Stage 1
    x_first = 4.65
    x_last = 20.85
    xs_center = np.linspace(x_first, x_last, N_VISUAL_SLICES)
    lift_dy = 3.85

    # Oblique 2.5D slice card geometry (~32.5 deg perspective tilt)
    wx = 1.56
    wy = 0.99
    card_h = 11.2
    skel_scale = 4.55

    # Draw subtle 2.5D floor rail beneath all slices
    rail_poly = Polygon(
        [
            (x_first - wx - 0.50, y_floor_base - wy - 0.25),
            (x_last - wx + 0.50, y_floor_base - wy - 0.25),
            (x_last + wx + 0.50, y_floor_base + wy + 0.25),
            (x_first + wx - 0.50, y_floor_base + wy + 0.25),
        ],
        closed=True,
        facecolor="#0A192F",
        edgecolor="#1E3A5F",
        linewidth=1.0,
        alpha=0.92,
        zorder=2,
    )
    ax.add_patch(rail_poly)

    # Faint tick traces for ALL actual ~131 raw 163 Hz frames along the floor rail
    raw_xs = x_first + (t_s / max(1e-6, t_s[-1])) * (x_last - x_first)
    for rx in raw_xs:
        ax.plot(
            [rx - wx * 0.66, rx + wx * 0.66],
            [y_floor_base - wy * 0.66, y_floor_base + wy * 0.66],
            color=CYAN_BRIGHT,
            linewidth=0.58,
            alpha=0.18,
            zorder=3,
        )

    # Continuous 163 Hz left & right foot trajectory ribbons
    hip_all = stride["p_hip"]
    lf_all = stride["p_lf"]
    rf_all = stride["p_rf"]
    lf_loc_x = np.zeros(len(t_s))
    lf_loc_y = np.zeros(len(t_s))
    rf_loc_x = np.zeros(len(t_s))
    rf_loc_y = np.zeros(len(t_s))
    for i in range(len(t_s)):
        lx, ly = project_pose_local(lf_all[i], hip_all[i], azim_deg=32.0, elev_deg=15.0)
        rx, ry = project_pose_local(rf_all[i], hip_all[i], azim_deg=32.0, elev_deg=15.0)
        lf_loc_x[i] = raw_xs[i] + 0.08 + skel_scale * lx
        lf_loc_y[i] = y_floor_base + 0.72 + skel_scale * ly
        rf_loc_x[i] = raw_xs[i] + 0.08 + skel_scale * rx
        rf_loc_y[i] = y_floor_base + 0.72 + skel_scale * ry
    ax.plot(lf_loc_x, lf_loc_y, color="#22D3EE", linewidth=1.40, alpha=0.72, zorder=4)
    ax.plot(rf_loc_x, rf_loc_y, color="#FB7185", linewidth=1.40, alpha=0.72, zorder=4)

    green_top_anchors: list[tuple[float, float, float, float]] = []

    # Render stacked translucent slices back-to-front (painter's order)
    for k in range(N_VISUAL_SLICES):
        f_idx = int(slice_idxs[k])
        is_5hz = k in green_set
        cx = float(xs_center[k])
        cy = y_floor_base + (lift_dy if is_5hz else 0.0)

        if is_5hz:
            ghost_corners = [
                (cx - wx, y_floor_base - wy),
                (cx + wx, y_floor_base + wy),
                (cx + wx, y_floor_base + wy + card_h * 0.85),
                (cx - wx, y_floor_base - wy + card_h * 0.85),
            ]
            ax.add_patch(Polygon(
                ghost_corners,
                closed=True,
                facecolor=(34 / 255.0, 197 / 255.0, 94 / 255.0, 0.035),
                edgecolor=(74 / 255.0, 222 / 255.0, 128 / 255.0, 0.25),
                linewidth=0.8,
                linestyle=":",
                zorder=5 + k * 2,
            ))
            ax.plot(
                [cx - wx, cx - wx],
                [y_floor_base - wy + 0.2, cy - wy],
                color=GREEN_BRIGHT,
                linewidth=0.95,
                linestyle=":",
                alpha=0.58,
                zorder=5 + k * 2,
            )
            ax.plot(
                [cx + wx, cx + wx],
                [y_floor_base + wy + 0.2, cy + wy],
                color=GREEN_BRIGHT,
                linewidth=0.95,
                linestyle=":",
                alpha=0.58,
                zorder=5 + k * 2,
            )

        corners = [
            (cx - wx, cy - wy),
            (cx + wx, cy + wy),
            (cx + wx, cy + wy + card_h),
            (cx - wx, cy - wy + card_h),
        ]
        z_card = (32 + k * 2) if is_5hz else (8 + k)

        if is_5hz:
            ax.add_patch(Polygon(
                corners,
                closed=True,
                facecolor=(20 / 255.0, 83 / 255.0, 45 / 255.0, 0.26),
                edgecolor=GREEN_MAIN,
                linewidth=4.4,
                alpha=0.32,
                zorder=z_card,
            ))
            ax.add_patch(Polygon(
                corners,
                closed=True,
                facecolor=(14 / 255.0, 48 / 255.0, 32 / 255.0, 0.38),
                edgecolor=GREEN_BRIGHT,
                linewidth=2.05,
                zorder=z_card + 0.2,
            ))
        else:
            ax.add_patch(Polygon(
                corners,
                closed=True,
                facecolor=(56 / 255.0, 189 / 255.0, 248 / 255.0, 0.085),
                edgecolor=(56 / 255.0, 189 / 255.0, 248 / 255.0, 0.42),
                linewidth=0.95,
                zorder=z_card,
            ))

        hip_c = stride["p_hip"][f_idx]
        bone_alpha = 0.96 if is_5hz else 0.30
        bone_lw = 2.00 if is_5hz else 0.90

        for p0_arr, p1_arr, bkey in stride["bones"]:
            x0, y0 = project_pose_local(p0_arr[f_idx], hip_c, azim_deg=32.0, elev_deg=15.0)
            x1, y1 = project_pose_local(p1_arr[f_idx], hip_c, azim_deg=32.0, elev_deg=15.0)
            bcol = BONE_PALETTE[bkey] if is_5hz else "#38BDF8"
            lw_use = bone_lw * (1.25 if bkey == "head" and is_5hz else 1.0)
            ax.plot(
                [cx + 0.08 + skel_scale * x0, cx + 0.08 + skel_scale * x1],
                [cy + 0.72 + skel_scale * y0, cy + 0.72 + skel_scale * y1],
                color=bcol,
                linewidth=lw_use,
                solid_capstyle="round",
                alpha=bone_alpha,
                zorder=z_card + 0.5,
            )

        pts_imu = stride["p_imu"][f_idx]
        ix, iy = project_pose_local(pts_imu, hip_c, azim_deg=32.0, elev_deg=15.0)
        for ti in range(9):
            px = cx + 0.08 + skel_scale * float(ix[ti])
            py = cy + 0.72 + skel_scale * float(iy[ti])
            if is_5hz:
                ax.scatter(
                    [px],
                    [py],
                    s=23,
                    color=TRACKER_COLORS[ti],
                    edgecolors="#06121F",
                    linewidths=0.65,
                    marker="s",
                    zorder=z_card + 0.8,
                )
            else:
                ax.scatter(
                    [px],
                    [py],
                    s=4.5,
                    color=TRACKER_COLORS[ti],
                    alpha=0.40,
                    edgecolors="none",
                    zorder=z_card + 0.7,
                )

        if is_5hz:
            top_mid_x = cx
            top_highest_y = cy + wy + card_h
            green_top_anchors.append((top_mid_x, cy + card_h, top_highest_y, float(t_targets[k])))

    # Green collection rail above the 5 lifted 5 Hz keyframes -> exits Stage 1 cleanly
    rail_y = y_floor_base + lift_dy + wy + card_h + 2.50
    gx0 = green_top_anchors[0][0]
    for tx, ty_mid, ty_high, tk in green_top_anchors:
        ax.plot([tx, tx], [ty_mid, rail_y], color=GREEN_BRIGHT, linewidth=1.45, zorder=64)
        ax.scatter([tx], [rail_y], s=20, color=GREEN_BRIGHT, zorder=66)
        ax.text(
            tx + 0.22,
            ty_high + 0.22,
            f"t={tk:.1f}s",
            ha="left",
            va="bottom",
            fontsize=6.7,
            fontweight="bold",
            color=GREEN_BRIGHT,
            family="Consolas",
            zorder=66,
        )
    ax.plot([gx0, 24.0], [rail_y, rail_y], color=GREEN_BRIGHT, linewidth=2.4, zorder=64)
    ax.text(
        12.6,
        rail_y + 0.55,
        "Lifted 5 Hz Keyframes (Every 0.20 s -> 100-600 Frame Ring)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=GREEN_BRIGHT,
        zorder=66,
    )

    # Left-to-right stride time axis below the floor rail
    axis_y = y_floor_base - wy - 1.25
    ax.annotate(
        "",
        xy=(x_last + 1.0, axis_y),
        xytext=(x_first - 1.0, axis_y),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=CYAN_BRIGHT, lw=1.6),
        zorder=60,
    )
    ax.text(
        12.6,
        axis_y - 0.50,
        f"Real Stride: 0.00-0.80 s ({stride['n_raw']} raw frames @ {stride['eff_hz']:.1f} Hz, L -> R)",
        ha="center",
        va="top",
        fontsize=7.0,
        color=CYAN_BRIGHT,
        fontweight="bold",
        zorder=60,
    )

    return {
        "green_out": (24.0, rail_y),
        "floor_mid_x": 0.5 * (x_first + x_last),
    }


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[tuple[str, str, bool]],
    border_col: str,
    hdr_col: str,
    fill_col: str = BLOCK_BG,
    badge: str | None = None,
    badge_col: str = TEXT_MAIN,
    badge_bg: str | None = None,
    hdr_h: float = 2.10,
    title_size: float = 9.0,
    body_size: float = 7.4,
    pad_x: float = 0.48,
    line_ys: list[float] | None = None,
    callout_box: tuple[int, int, str, str] | None = None,
    z_base: float = 20.0,
    subtitle: str | None = None,
    subtitle_size: float = 6.55,
    badge_size: float = 6.6,
) -> dict[str, tuple[float, float]]:
    """Draw a crisp hardware-style block with colored header bar and structured lines."""
    ax.add_patch(FancyBboxPatch(
        (x - 0.12, y - 0.12),
        w + 0.24,
        h + 0.24,
        boxstyle="round,pad=0.0,rounding_size=0.65",
        facecolor="none",
        edgecolor=border_col,
        linewidth=2.8,
        alpha=0.16,
        zorder=z_base,
    ))
    ax.add_patch(FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.55",
        facecolor=fill_col,
        edgecolor=border_col,
        linewidth=1.55,
        zorder=z_base + 0.5,
    ))
    ax.add_patch(FancyBboxPatch(
        (x + 0.08, y + h - hdr_h),
        w - 0.16,
        hdr_h - 0.08,
        boxstyle="round,pad=0.0,rounding_size=0.45",
        facecolor=hdr_col,
        edgecolor="none",
        alpha=0.95,
        zorder=z_base + 1.0,
    ))
    if subtitle:
        title_y = y + h - 0.92
        sub_y = y + h - 2.32
        badge_y = sub_y
        ax.text(
            x + pad_x,
            sub_y,
            subtitle,
            ha="left",
            va="center",
            fontsize=subtitle_size,
            fontweight="normal",
            color=TEXT_MAIN,
            zorder=z_base + 1.5,
        )
    else:
        title_y = y + h - 0.5 * hdr_h
        badge_y = title_y
    ax.text(
        x + pad_x,
        title_y,
        title,
        ha="left",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=TEXT_PURE,
        zorder=z_base + 1.5,
    )
    if badge:
        ax.text(
            x + w - 0.38,
            badge_y,
            badge,
            ha="right",
            va="center",
            fontsize=badge_size,
            fontweight="bold",
            family="Consolas",
            color=badge_col,
            bbox=dict(
                boxstyle="round,pad=0.18,rounding_size=0.22",
                facecolor=badge_bg or "#07101D",
                edgecolor=border_col,
                linewidth=0.8,
            ),
            zorder=z_base + 1.6,
        )

    body_top = y + h - hdr_h - 0.45
    body_bot = y + 0.40
    n_lines = max(1, len(lines))
    if line_ys is not None:
        ys = [y + off for off in line_ys]
    elif n_lines == 1:
        ys = [0.5 * (body_top + body_bot)]
    else:
        ys = list(np.linspace(body_top - 0.32, body_bot + 0.32, n_lines))

    if callout_box is not None:
        i0, i1, c_fill, c_edge = callout_box
        cy_hi = float(ys[i0]) + 0.72
        cy_lo = float(ys[i1]) - 0.72
        ax.add_patch(FancyBboxPatch(
            (x + 0.25, cy_lo),
            w - 0.50,
            cy_hi - cy_lo,
            boxstyle="round,pad=0.0,rounding_size=0.30",
            facecolor=c_fill,
            edgecolor=c_edge,
            linewidth=0.90,
            alpha=0.92,
            zorder=z_base + 1.2,
        ))

    for ly, (txt, col, bold) in zip(ys, lines):
        ax.text(
            x + pad_x,
            float(ly),
            txt,
            ha="left",
            va="center",
            fontsize=body_size,
            fontweight="bold" if bold else "normal",
            color=col,
            zorder=z_base + 1.5,
        )

    return {
        "left": (x, y + 0.5 * h),
        "right": (x + w, y + 0.5 * h),
        "top": (x + 0.5 * w, y + h),
        "bottom": (x + 0.5 * w, y),
    }


def draw_ortho_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str,
    lw: float = 2.0,
    zorder: float = 35.0,
    ls: str = "-",
) -> None:
    """Draw clean multi-segment orthogonal signal path with a crisp arrowhead on last segment."""
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
    p_prev = pts[-2]
    p_end = pts[-1]
    ax.annotate(
        "",
        xy=p_end,
        xytext=p_prev,
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.38,head_length=0.62",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0.0,
            shrinkB=0.0,
        ),
        zorder=zorder + 0.2,
    )


def draw_pill_label(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    text_col: str,
    border_col: str,
    bg_col: str = "#091322",
    fontsize: float = 6.7,
    pad: float = 0.18,
    zorder: float = 42.0,
) -> None:
    """Draw a compact pill annotation over or beside a signal wire."""
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=text_col,
        bbox=dict(
            boxstyle=f"round,pad={pad},rounding_size=0.30",
            facecolor=bg_col,
            edgecolor=border_col,
            linewidth=0.9,
        ),
        zorder=zorder,
    )


def draw_mini_avatar(ax: plt.Axes, cx: float, cy: float, scale: float = 2.02) -> None:
    """Draw a crisp glowing miniature articulated 3D avatar icon inside VR Avatar Output."""
    joints = {
        "head": (cx + 0.05 * scale, cy + 0.85 * scale),
        "neck": (cx, cy + 0.68 * scale),
        "chest": (cx - 0.02 * scale, cy + 0.38 * scale),
        "hip": (cx, cy + 0.02 * scale),
        "lsh": (cx - 0.24 * scale, cy + 0.62 * scale),
        "rsh": (cx + 0.24 * scale, cy + 0.62 * scale),
        "lel": (cx - 0.34 * scale, cy + 0.34 * scale),
        "rel": (cx + 0.36 * scale, cy + 0.36 * scale),
        "lha": (cx - 0.26 * scale, cy + 0.08 * scale),
        "rha": (cx + 0.44 * scale, cy + 0.14 * scale),
        "lhip": (cx - 0.14 * scale, cy - 0.02 * scale),
        "rhip": (cx + 0.14 * scale, cy - 0.02 * scale),
        "lk": (cx - 0.24 * scale, cy - 0.44 * scale),
        "rk": (cx + 0.22 * scale, cy - 0.40 * scale),
        "lf": (cx - 0.30 * scale, cy - 0.88 * scale),
        "rf": (cx + 0.28 * scale, cy - 0.86 * scale),
    }
    segs = [
        ("neck", "head", "#FACC15", 2.4),
        ("chest", "neck", "#38BDF8", 2.0),
        ("hip", "chest", "#A855F7", 2.0),
        ("lsh", "rsh", "#38BDF8", 1.8),
        ("lsh", "lel", "#FB7185", 1.7),
        ("lel", "lha", "#F87171", 1.6),
        ("rsh", "rel", "#FB7185", 1.7),
        ("rel", "rha", "#F87171", 1.6),
        ("lhip", "rhip", "#F472B6", 1.8),
        ("lhip", "lk", "#A3E635", 1.8),
        ("lk", "lf", "#2DD4BF", 1.8),
        ("rhip", "rk", "#A3E635", 1.8),
        ("rk", "rf", "#2DD4BF", 1.8),
    ]
    ax.add_patch(Circle((cx, cy), 1.05 * scale, facecolor="#0B2D2A", edgecolor="#34D399", lw=1.1, alpha=0.55, zorder=28))
    for a, b, col, lw in segs:
        ax.plot(
            [joints[a][0], joints[b][0]],
            [joints[a][1], joints[b][1]],
            color=col,
            linewidth=lw,
            solid_capstyle="round",
            zorder=30,
        )
    hx, hy = joints["head"]
    ax.plot([hx - 0.14 * scale, hx + 0.18 * scale], [hy + 0.03 * scale, hy + 0.05 * scale], color="#38BDF8", lw=2.6, zorder=31)


def render_diagram(rec_path: Path = DEFAULT_REC, out_path: Path = DEFAULT_OUT) -> Path:
    """Render the complete embedded signal-flow & architecture schematic."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    stride = extract_stride_fk(rec_path)

    fig = plt.figure(figsize=(16.0, 9.0), dpi=200, facecolor=BG_CANVAS)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG_CANVAS)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 56.25)
    ax.axis("off")

    for gx in np.arange(0.0, 100.1, 2.5):
        ax.axvline(gx, color="#0F1B2E", linewidth=0.55, zorder=0)
    for gy in np.arange(0.0, 56.26, 2.5):
        ax.axhline(gy, color="#0F1B2E", linewidth=0.55, zorder=0)

    # Vertical offset for clean, roomy bottom margin after removing footer bar
    dy = -1.5

    # ------------------------------------------------------------------
    # Top Header Banner (y = 51.8 .. 55.3)
    # ------------------------------------------------------------------
    ax.text(
        1.2,
        54.05,
        "SlimeVR Zero-Feedback Auto-Heading & Downstream Kinematics Pipeline",
        ha="left",
        va="center",
        fontsize=17.2,
        fontweight="bold",
        color=TEXT_PURE,
        zorder=50,
    )
    ax.text(
        1.2,
        52.20,
        "Strictly Feedforward Multi-Rate Embedded DSP Architecture  |  161-200 Hz Real-Time Path  |  25 Hz Physics  |  5 Hz Neural Prior  |  3.5 s CCD1 Graph Solver",
        ha="left",
        va="center",
        fontsize=9.0,
        color=TEXT_SUB,
        zorder=50,
    )

    ax.text(
        98.8,
        53.45,
        "PURE KOTLIN | ZERO DLL",
        ha="right",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        family="Consolas",
        color=CYAN_BRIGHT,
        bbox=dict(boxstyle="round,pad=0.32,rounding_size=0.32", facecolor="#0C2136", edgecolor=CYAN_BRIGHT, lw=1.0),
        zorder=50,
    )

    # ------------------------------------------------------------------
    # Stage 1: Far-Left Input & MRI-Style Stacked Pose-Slice Ribbon
    # ------------------------------------------------------------------
    s1_x, s1_y, s1_w, s1_h = 1.2, 6.2 + dy, 22.8, 44.4
    ax.add_patch(FancyBboxPatch(
        (s1_x, s1_y),
        s1_w,
        s1_h,
        boxstyle="round,pad=0.0,rounding_size=0.65",
        facecolor=PANEL_BG,
        edgecolor=PANEL_BORDER,
        linewidth=1.5,
        zorder=1,
    ))
    ax.add_patch(FancyBboxPatch(
        (s1_x + 0.08, s1_y + s1_h - 2.30),
        s1_w - 0.16,
        2.22,
        boxstyle="round,pad=0.0,rounding_size=0.50",
        facecolor="#122B47",
        edgecolor="none",
        zorder=1.5,
    ))
    ax.text(
        s1_x + 0.60,
        s1_y + s1_h - 1.15,
        "1. RAW INPUT STREAM (161-200 Hz)",
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=CYAN_BRIGHT,
        zorder=2,
    )
    ax.text(
        s1_x + 0.60,
        s1_y + s1_h - 2.95,
        f"Real Walk Stride: {DEFAULT_REC.name} (t=262.30-263.10 s)",
        ha="left",
        va="center",
        fontsize=7.3,
        color=TEXT_MAIN,
        zorder=2,
    )

    mri_anchors = draw_mri_slice_ribbon(ax, stride, y_floor_base=22.4 + dy)

    # Compact 9-IMU tracker color key
    ax.add_patch(FancyBboxPatch(
        (1.90, 13.75 + dy),
        21.4,
        3.50,
        boxstyle="round,pad=0.0,rounding_size=0.35",
        facecolor="#081220",
        edgecolor="#1A2E47",
        linewidth=0.95,
        zorder=10,
    ))
    ax.text(
        2.35,
        16.60 + dy,
        "9 Physical IMUs (ICM45686) + 6-DoF HMD:",
        ha="left",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=TEXT_MAIN,
        zorder=11,
    )
    for ti, (tlbl, tcol) in enumerate(zip(TRACKER_LABELS, TRACKER_COLORS)):
        row = ti // 5
        col_i = ti % 5
        tx = 2.60 + col_i * 4.22
        ty = 15.60 + dy - row * 1.12
        ax.scatter([tx], [ty], s=24, marker="s", color=tcol, edgecolors="#050B14", linewidths=0.6, zorder=12)
        ax.text(tx + 0.42, ty, tlbl, ha="left", va="center", fontsize=6.8, fontweight="bold", color=TEXT_MAIN, family="Consolas", zorder=12)
    hx_k = 2.60 + 4 * 4.22
    hy_k = 15.60 + dy - 1 * 1.12
    ax.scatter([hx_k], [hy_k], s=24, marker="D", color="#FACC15", edgecolors="#050B14", linewidths=0.6, zorder=12)
    ax.text(hx_k + 0.42, hy_k, "HMD", ha="left", va="center", fontsize=6.8, fontweight="bold", color="#FACC15", family="Consolas", zorder=12)

    # Cyan full-rate output collector box at bottom of Stage 1
    raw_bus_box = draw_box(
        ax,
        x=1.90,
        y=6.80 + dy,
        w=21.4,
        h=6.20,
        title="161-200 Hz Raw Unfiltered Bus",
        badge="Direct Raw",
        badge_col=GREEN_BRIGHT,
        badge_bg="#0B2418",
        lines=[
            ("9 IMUs: Raw Adj. Rotations + World Linear Accel", TEXT_MAIN, True),
            ("6-DoF Head (HMD) Pose + Controller Poses", TEXT_MAIN, False),
            ("Direct raw stream -> physics & guards", TEXT_MAIN, True),
        ],
        border_col=CYAN_MAIN,
        hdr_col=CYAN_HDR,
        fill_col=CYAN_FILL,
        hdr_h=1.85,
        title_size=8.3,
        body_size=7.15,
        pad_x=0.45,
        z_base=14,
    )

    # ------------------------------------------------------------------
    # Stage 2: Middle Processing Stage (Strictly Feedforward!)
    # ------------------------------------------------------------------
    ax.text(
        41.7,
        51.1 + dy,
        "2. FEEDFORWARD PROCESSING TRACKS (STRICTLY ZERO FEEDBACK)",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=TEXT_SUB,
        zorder=20,
    )

    # Top Path (Green, 5 Hz): TinyOri Pose Shape Net
    b_tinyori = draw_box(
        ax,
        x=28.4,
        y=38.0 + dy,
        w=26.6,
        h=12.1,
        title="TinyOri Pose Shape Net",
        badge="5 Hz | 20-120s (100-600 fr)",
        badge_col=GREEN_BRIGHT,
        badge_bg="#0A2316",
        lines=[
            ("- AutoHeadingOriKotlinNet (2.64 MB, Pure Kotlin, Zero DLL)", TEXT_MAIN, True),
            ("- Pre-trained on CMU Graphics Lab MoCap (12 sensors)", TEXT_MAIN, False),
            ("- Orientations + Gyro + HMD Travel ONLY (No Accel)", TEXT_MAIN, False),
            ("- K=2 iterative counter-rotation passes + Z-firm shrinkage", TEXT_MAIN, False),
        ],
        border_col=GREEN_MAIN,
        hdr_col=GREEN_HDR,
        fill_col=GREEN_FILL,
        hdr_h=2.20,
        title_size=9.1,
        body_size=7.45,
        pad_x=0.50,
    )

    # Middle Path Left (Cyan, 161-200 Hz): OnlineTrackerPositionEstimator
    b_pos_est = draw_box(
        ax,
        x=28.4,
        y=20.9 + dy,
        w=12.5,
        h=15.0,
        title="OnlineTrackerPositionEstimator",
        subtitle="Learns 3D tracker offset on bone",
        badge="161-200 Hz",
        badge_col=CYAN_BRIGHT,
        badge_bg="#082032",
        lines=[
            ("RAW DATA ONLY - ZERO YAW FEEDBACK", TEXT_PURE, True),
            ("- 3.0 Hz SVF4 on raw IMUs & accel", TEXT_MAIN, False),
            ("- Cauchy-4 poke guard + bout yaw", TEXT_MAIN, False),
            ("- 1 Hz 6x6 Cholesky + minEig lock", TEXT_MAIN, False),
            ("- [0.25, 0.90] Hz CoM bandpass", TEXT_MAIN, False),
        ],
        border_col=CYAN_MAIN,
        hdr_col=CYAN_HDR,
        fill_col=CYAN_FILL,
        hdr_h=3.25,
        title_size=7.75,
        subtitle_size=6.45,
        badge_size=6.0,
        body_size=6.60,
        pad_x=0.38,
        line_ys=[10.05, 7.65, 5.60, 3.55, 1.50],
        callout_box=(0, 0, "#380D18", "#F43F5E"),
    )

    # Middle Path Right (Cyan, 25 Hz / 161-200 Hz): SVF4 + CoM Accel Physics
    b_svf4 = draw_box(
        ax,
        x=44.2,
        y=20.9 + dy,
        w=10.8,
        h=15.0,
        title="SVF4 + CoM Physics",
        subtitle="3D joint-pair accel solver",
        badge="25 Hz",
        badge_col=CYAN_BRIGHT,
        badge_bg="#082032",
        lines=[
            ("- 3.0 Hz SVF4 + [0.25, 0.90] Hz CoM", TEXT_MAIN, True),
            ("Compares 3D joint accel on both", TEXT_PURE, True),
            ("sides of every joint up to HMD", TEXT_PURE, True),
            ("- 30 s ring | Cal debias (first 60 s)", TEXT_MAIN, False),
            ("- Huber 2D align + r >= 0.85", TEXT_MAIN, False),
        ],
        border_col=CYAN_BRIGHT,
        hdr_col=CYAN_HDR,
        fill_col=CYAN_FILL,
        hdr_h=3.25,
        title_size=8.2,
        subtitle_size=6.45,
        badge_size=6.0,
        body_size=6.50,
        pad_x=0.38,
        line_ys=[10.35, 7.65, 6.25, 3.55, 1.45],
        callout_box=(1, 2, "#092B40", "#38BDF8"),
    )

    # Bottom Path (Amber, 161-200 Hz): HmdRecenterGuard + Safety Squelch / Gate
    b_safety = draw_box(
        ax,
        x=28.4,
        y=6.8 + dy,
        w=26.6,
        h=11.5,
        title="HmdRecenterGuard + Safety Squelch",
        badge="161-200 Hz + 25 Hz Tail",
        badge_col=AMBER_BRIGHT,
        badge_bg="#261906",
        lines=[
            ("- Playspace recenter yaw-shift reset & HMD tracking-loss freeze", TEXT_MAIN, True),
            ("- Stale Wi-Fi packet drop guard (> 50 ms packet age skipped)", TEXT_MAIN, False),
            ("- Upright posture gate: sitting / kneeling / lying / HMD-on-table", TEXT_MAIN, False),
            ("- Sideways-gaze guard (> 25 deg |HMD - Chest| blocks false pulls)", TEXT_MAIN, False),
        ],
        border_col=AMBER_MAIN,
        hdr_col=AMBER_HDR,
        fill_col=AMBER_FILL,
        hdr_h=2.15,
        title_size=9.0,
        body_size=7.35,
        pad_x=0.50,
    )

    # ------------------------------------------------------------------
    # Stage 3: Fusion & Servo Stage (x = 60.2 .. 74.2)
    # ------------------------------------------------------------------
    ax.text(
        67.2,
        51.1 + dy,
        "3. FUSION & RATE-LIMITED SERVO",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=TEXT_SUB,
        zorder=20,
    )

    b_mixer = draw_box(
        ax,
        x=60.2,
        y=30.6 + dy,
        w=14.0,
        h=19.5,
        title="9x9 S^1 Graph Mixer",
        badge="3.5 s | CCD1",
        badge_col=INDIGO_BRIGHT,
        badge_bg="#181A3D",
        lines=[
            ("- Worker: every 3.5 s (0.29 Hz)", TEXT_MAIN, True),
            ("- Off Core 0 & V-Cache (IDLE prio)", TEXT_MAIN, False),
            ("- Fuses stiff SVF4 edge + HMD links", TEXT_MAIN, False),
            ("- + soft safety-gated TinyOri priors", TEXT_MAIN, False),
            ("- 6 Cauchy IRLS steps (9x9 Cholesky)", TEXT_MAIN, False),
            ("- Outlier softening + SVF4 veto check", TEXT_MAIN, False),
        ],
        border_col=INDIGO_MAIN,
        hdr_col=INDIGO_HDR,
        fill_col=INDIGO_FILL,
        hdr_h=2.20,
        title_size=8.6,
        body_size=7.05,
        pad_x=0.42,
    )

    b_hold = draw_box(
        ax,
        x=60.2,
        y=17.4 + dy,
        w=14.0,
        h=10.4,
        title="HOLD / Active Gate",
        badge="C1 Safe",
        badge_col=AMBER_BRIGHT,
        badge_bg="#261906",
        lines=[
            ("- C1 3.2 deg deadband + 2 s fast hold", TEXT_MAIN, False),
            ("HOLD last yaw when sitting / lying /", TEXT_PURE, True),
            ("quiet - never bleeds back to 0.0 deg", TEXT_PURE, True),
        ],
        border_col=AMBER_MAIN,
        hdr_col=AMBER_HDR,
        fill_col=AMBER_FILL,
        hdr_h=2.10,
        title_size=8.7,
        body_size=7.10,
        pad_x=0.42,
        line_ys=[6.85, 3.85, 2.35],
        callout_box=(1, 2, "#362308", "#F59E0B"),
    )

    b_servo = draw_box(
        ax,
        x=60.2,
        y=6.8 + dy,
        w=14.0,
        h=8.0,
        title="Slow Servo Slew Limiter",
        badge="161-200 Hz",
        badge_col=TEAL_BRIGHT,
        badge_bg="#0A2424",
        lines=[
            ("- 0.5 deg/s normal smooth slew", TEXT_MAIN, True),
            ("- 1.5 deg/s post-sit rescue (<= 45 s)", TEXT_MAIN, True),
            ("- Lock-free @Volatile target handoff", TEXT_MAIN, False),
        ],
        border_col=TEAL_MAIN,
        hdr_col=TEAL_HDR,
        fill_col=TEAL_FILL,
        hdr_h=2.05,
        title_size=8.5,
        body_size=7.10,
        pad_x=0.42,
    )

    # ------------------------------------------------------------------
    # Vertical Hard Dashed Firewall Line (x = 76.2)
    # ------------------------------------------------------------------
    fw_x = 76.2
    ax.plot([fw_x, fw_x], [5.8 + dy, 51.2 + dy], color=ROSE_MAIN, linewidth=7.5, alpha=0.14, zorder=25)
    ax.plot(
        [fw_x, fw_x],
        [5.8 + dy, 51.2 + dy],
        color=ROSE_BRIGHT,
        linewidth=2.4,
        linestyle=(0, (6, 4)),
        zorder=26,
    )
    ax.text(
        fw_x,
        32.5 + dy,
        "ONE-WAY FIREWALL: ZERO FEEDBACK INTO RAW TRACKERS / VQF / POSITION ESTIMATOR",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.3,
        fontweight="bold",
        family="Consolas",
        color="#FFE4E6",
        bbox=dict(
            boxstyle="round,pad=0.30,rounding_size=0.35",
            facecolor=ROSE_BG,
            edgecolor=ROSE_BRIGHT,
            linewidth=1.3,
        ),
        zorder=45,
    )

    # ------------------------------------------------------------------
    # Stage 4: Far-Right Downstream Avatar Pipeline (x = 79.6 .. 98.8)
    # ------------------------------------------------------------------
    ax.text(
        89.2,
        51.1 + dy,
        "4. DOWNSTREAM AVATAR PIPELINE",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=TEXT_SUB,
        zorder=20,
    )

    b_yawfix = draw_box(
        ax,
        x=79.6,
        y=43.2 + dy,
        w=19.2,
        h=6.9,
        title="1. Apply Yaw Fix",
        badge="setRotationRaw",
        badge_col=CYAN_BRIGHT,
        lines=[
            ("bone.setRotationRaw(q_yaw * localRot)", TEXT_PURE, True),
            ("Direct bones only - raw IMUs untouched", TEXT_MAIN, False),
        ],
        border_col=CYAN_BRIGHT,
        hdr_col=CYAN_HDR,
        fill_col=CYAN_FILL,
        hdr_h=2.0,
        title_size=8.8,
        body_size=7.25,
    )

    b_guard = draw_box(
        ax,
        x=79.6,
        y=34.1 + dy,
        w=19.2,
        h=6.9,
        title="2. High-Disturbance Tracker Filter",
        badge=None,
        lines=[
            ("HighDisturbanceTrackerFilter / K9_Final", TEXT_PURE, True),
            ("Analog filter: 4-step DCS + 0.75 s sphere -> SO(3) blend", TEXT_MAIN, False),
        ],
        border_col=VIOLET_MAIN,
        hdr_col=VIOLET_HDR,
        fill_col="#17132E",
        hdr_h=2.0,
        title_size=8.1,
        body_size=6.85,
    )

    b_ext = draw_box(
        ax,
        x=79.6,
        y=25.0 + dy,
        w=19.2,
        h=6.9,
        title="3. Extended Models",
        badge=None,
        lines=[
            ("Recompute Extended Knee / Pelvis / Spine", TEXT_PURE, True),
            ("Computed cleanly from yaw-fixed bones", TEXT_MAIN, False),
        ],
        border_col=CYAN_MAIN,
        hdr_col=CYAN_HDR,
        fill_col=CYAN_FILL,
        hdr_h=2.0,
        title_size=8.8,
        body_size=7.20,
    )

    b_spine = draw_box(
        ax,
        x=79.6,
        y=15.9 + dy,
        w=19.2,
        h=6.9,
        title="4. 3D Curved Spine (M2c)",
        badge="Pure math",
        badge_col=TEAL_BRIGHT,
        lines=[
            ("AnalyticalSmoothSpine (Cosserat S^2)", TEXT_PURE, True),
            ("Closed-form C^1 spline along torso arc", TEXT_MAIN, False),
        ],
        border_col=TEAL_MAIN,
        hdr_col=TEAL_HDR,
        fill_col=TEAL_FILL,
        hdr_h=2.0,
        title_size=8.6,
        body_size=7.25,
    )

    b_avatar = draw_box(
        ax,
        x=79.6,
        y=6.8 + dy,
        w=19.2,
        h=7.0,
        title="5. VR Avatar Output",
        badge="Live Output",
        badge_col=GREEN_BRIGHT,
        badge_bg="#0A2316",
        lines=[
            ("SteamVR / VRChat", TEXT_PURE, True),
            ("Computed Trackers + Leg Tweaks", TEXT_MAIN, False),
            ("Phase-locked 161-200 Hz", TEXT_MAIN, False),
        ],
        border_col=GREEN_BRIGHT,
        hdr_col=GREEN_HDR,
        fill_col=GREEN_FILL,
        hdr_h=2.0,
        title_size=8.8,
        body_size=7.25,
    )
    draw_mini_avatar(ax, cx=95.7, cy=9.35 + dy, scale=2.02)

    # ------------------------------------------------------------------
    # Orthogonal Signal Arrows & Labels (Zero Tangled Wires!)
    # ------------------------------------------------------------------
    g_start = mri_anchors["green_out"]
    bus_x = 26.2
    draw_ortho_arrow(
        ax,
        [g_start, (bus_x, g_start[1]), (bus_x, b_tinyori["left"][1]), b_tinyori["left"]],
        color=GREEN_BRIGHT,
        lw=2.3,
    )
    draw_pill_label(
        ax,
        bus_x,
        46.9 + dy,
        "5 Hz Stream",
        GREEN_BRIGHT,
        GREEN_MAIN,
        bg_col="#091E13",
        fontsize=6.9,
    )

    draw_ortho_arrow(
        ax,
        [raw_bus_box["right"], (bus_x, raw_bus_box["right"][1]), (bus_x, b_pos_est["left"][1]), b_pos_est["left"]],
        color=CYAN_BRIGHT,
        lw=2.2,
    )
    draw_ortho_arrow(
        ax,
        [(bus_x, 19.60 + dy), (b_svf4["bottom"][0], 19.60 + dy), b_svf4["bottom"]],
        color=CYAN_BRIGHT,
        lw=1.8,
    )
    ax.scatter([bus_x], [19.60 + dy], s=24, color=CYAN_BRIGHT, zorder=38)
    draw_ortho_arrow(
        ax,
        [(bus_x, b_safety["left"][1]), b_safety["left"]],
        color=AMBER_BRIGHT,
        lw=1.9,
    )
    ax.scatter([bus_x], [b_safety["left"][1]], s=24, color=AMBER_BRIGHT, zorder=38)
    draw_pill_label(
        ax,
        bus_x,
        24.6 + dy,
        "161-200 Hz\nRaw Bus",
        CYAN_BRIGHT,
        CYAN_MAIN,
        bg_col="#081C2B",
        fontsize=6.8,
    )

    draw_ortho_arrow(ax, [b_pos_est["right"], b_svf4["left"]], color=CYAN_BRIGHT, lw=2.2)
    draw_pill_label(
        ax,
        0.5 * (b_pos_est["right"][0] + b_svf4["left"][0]),
        30.55 + dy,
        "u_hat +\n25 Hz SVF4",
        CYAN_BRIGHT,
        CYAN_MAIN,
        bg_col="#081C2B",
        fontsize=5.95,
        pad=0.13,
    )

    g2_x = 57.6
    draw_ortho_arrow(
        ax,
        [b_tinyori["right"], (60.2, b_tinyori["right"][1])],
        color=GREEN_BRIGHT,
        lw=2.2,
    )
    draw_pill_label(
        ax,
        g2_x,
        46.15 + dy,
        "Coarse Yaw\nPrior (~4-6 deg)",
        GREEN_BRIGHT,
        GREEN_MAIN,
        bg_col="#091E13",
        fontsize=6.45,
        pad=0.16,
    )

    draw_ortho_arrow(
        ax,
        [b_svf4["right"], (g2_x, b_svf4["right"][1]), (g2_x, 34.4 + dy), (60.2, 34.4 + dy)],
        color=CYAN_BRIGHT,
        lw=2.2,
    )
    draw_pill_label(
        ax,
        g2_x,
        31.15 + dy,
        "Fine Yaw Error\n+ SNR Conf.",
        CYAN_BRIGHT,
        CYAN_MAIN,
        bg_col="#081C2B",
        fontsize=6.45,
        pad=0.16,
    )

    draw_ortho_arrow(
        ax,
        [b_safety["right"], (g2_x, b_safety["right"][1]), (g2_x, b_hold["left"][1]), b_hold["left"]],
        color=AMBER_BRIGHT,
        lw=2.1,
    )
    draw_pill_label(
        ax,
        g2_x,
        16.25 + dy,
        "HOLD Gate\nControl",
        AMBER_BRIGHT,
        AMBER_MAIN,
        bg_col="#211505",
        fontsize=6.55,
        pad=0.16,
    )

    draw_ortho_arrow(ax, [b_mixer["bottom"], b_hold["top"]], color=INDIGO_BRIGHT, lw=2.1)
    draw_pill_label(ax, 67.2, 29.2 + dy, "Target Yaw (9 IMUs)", INDIGO_BRIGHT, INDIGO_MAIN, bg_col="#121633", fontsize=6.6)
    draw_ortho_arrow(ax, [b_hold["bottom"], b_servo["top"]], color=AMBER_BRIGHT, lw=2.1)
    draw_pill_label(ax, 67.2, 16.1 + dy, "Clamped Safe Target", AMBER_BRIGHT, AMBER_MAIN, bg_col="#211505", fontsize=6.6)

    riser_x = 78.0
    draw_ortho_arrow(
        ax,
        [b_servo["right"], (riser_x, b_servo["right"][1]), (riser_x, b_yawfix["left"][1]), b_yawfix["left"]],
        color=TEAL_BRIGHT,
        lw=2.3,
    )
    draw_pill_label(
        ax,
        fw_x,
        10.8 + dy,
        "q_yaw\n(1-WAY)",
        ROSE_BRIGHT,
        ROSE_BRIGHT,
        bg_col=ROSE_BG,
        fontsize=6.8,
    )

    draw_ortho_arrow(ax, [b_yawfix["bottom"], b_guard["top"]], color=CYAN_BRIGHT, lw=2.1)
    draw_ortho_arrow(ax, [b_guard["bottom"], b_ext["top"]], color=VIOLET_BRIGHT, lw=2.1)
    draw_ortho_arrow(ax, [b_ext["bottom"], b_spine["top"]], color=CYAN_BRIGHT, lw=2.1)
    draw_ortho_arrow(ax, [b_spine["bottom"], b_avatar["top"]], color=GREEN_BRIGHT, lw=2.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG_CANVAS)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    saved = render_diagram()
    print(f"Saved diagram -> {saved}")
