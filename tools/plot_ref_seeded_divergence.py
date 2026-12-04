"""Reference-Seeded Online Divergence Tool (CLI + Reusable Library).

Extracts the exact offline Reference state at any start frame `f_start` from a
`.ref.npz` file, seeds the real production SlimeVR online stack (`dist/slimevr.jar`)
via `tools/RefSeededReplayRunner.java` (zero Gradle), runs forward for `--duration`
seconds, and renders the diagnostic signed-yaw-error + usability-heatmap figure.

Usage:
    python tools/plot_ref_seeded_divergence.py <capture.slimebin> ^
        --ref <capture.ref.npz> --start <reset1|reset2|SECONDS> ^
        --duration 300 --out <output.png>

Pure ASCII.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from compare_live_vs_reference import (  # noqa: E402
    AH_STATE_NAMES,
    SLOT_NAMES,
    _unpack_live_flags,
    load_live_pose_bin,
)
from forensic_reconstruct import wrap_deg  # noqa: E402

DEFAULT_JDK_DIR = Path(r"E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2")
DEFAULT_JAR = PROJ_ROOT / "dist" / "slimevr.jar"
DEFAULT_RUNNER_JAVA = TOOLS_DIR / "RefSeededReplayRunner.java"
DEFAULT_CLASS_DIR = PROJ_ROOT / "to_delete" / "ref_seeded_classes"
DEFAULT_CACHE_DIR = PROJ_ROOT / "to_delete" / "ref_seeded_cache"

EDGE_NAMES_9 = (
    "HIP->WAIST",
    "WAIST->CHEST",
    "HIP->L_TH",
    "HIP->R_TH",
    "L_TH->L_SH",
    "R_TH->R_SH",
    "CH->L_UA",
    "CH->R_UA",
    "HIP->CHEST",
)

EDGE_SHORT_LABELS = (
    "E0 HIP-WA",
    "E1 WA-CH",
    "E2 HIP-LTH",
    "E3 HIP-RTH",
    "E4 LTH-LSH",
    "E5 RTH-RSH",
    "E6 CH-LUA",
    "E7 CH-RUA",
    "E8 HIP-CH",
)

# High-contrast, distinct colors and linestyles for the 9 trackers
TRACKER_STYLES = [
    ("#1E40AF", "-",  2.0),  # HIP   - deep royal blue
    ("#0284C7", "--", 1.8),  # WAIST - sky blue dashed
    ("#0F766E", "-",  2.0),  # CHEST - deep teal
    ("#DC2626", "-",  2.1),  # L_TH  - crimson red
    ("#EA580C", "--", 1.9),  # R_TH  - vivid orange dashed
    ("#9333EA", "-",  1.9),  # L_SH  - rich purple
    ("#DB2777", "-.", 1.9),  # R_SH  - magenta dashdot
    ("#16A34A", ":",  2.0),  # L_UA  - forest green dotted
    ("#A16207", "-.", 1.8),  # R_UA  - ochre brown dashdot
]


def fmt_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - 60 * m
    return f"{m:02d}:{s:04.1f}"


def fmt_mmss_int(sec: float) -> str:
    m = int(sec // 60)
    s = int(round(sec - 60 * m))
    if s == 60:
        m += 1
        s = 0
    return f"{m:02d}:{s:02d}"


def resolve_start_frame(ref: dict[str, Any], start_spec: str) -> tuple[int, str]:
    t_s = np.asarray(ref["t_s"], dtype=np.float64)
    rc = np.asarray(ref["rc"], dtype=np.int32)
    n = len(t_s)
    spec = start_spec.strip().lower()
    m = re.fullmatch(r"reset(\d+)", spec)
    if m:
        target_rc = int(m.group(1))
        idx = np.where(rc == target_rc)[0]
        if len(idx) == 0:
            raise ValueError(f"Reset rc={target_rc} not found in ref (available rc={np.unique(rc).tolist()})")
        f_start = int(idx[0])
        return f_start, f"Reset #{target_rc} (rc={target_rc})"
    sec = float(start_spec)
    f_start = int(np.clip(np.searchsorted(t_s, sec), 0, n - 1))
    # If a yaw reset occurs within the next 25 ms, advance onto the first post-reset frame
    # so onYawReset() does not wipe seeded state on frame 1.
    f_ahead = int(np.clip(np.searchsorted(t_s, t_s[f_start] + 0.025), f_start, n - 1))
    if rc[f_ahead] != rc[f_start]:
        idx = np.where(rc == rc[f_ahead])[0]
        if len(idx) > 0:
            f_start = int(idx[0])
    return f_start, f"t={t_s[f_start]:.3f}s (rc={int(rc[f_start])})"


def extract_ref_seed(ref: dict[str, Any], f_start: int, duration_s: float) -> dict[str, Any]:
    t_s = np.asarray(ref["t_s"], dtype=np.float64)
    rc = np.asarray(ref["rc"], dtype=np.int32)
    n = len(t_s)
    t_start = float(t_s[f_start])
    t_end_target = t_start + float(duration_s)
    f_end = int(np.clip(np.searchsorted(t_s, t_end_target), f_start + 1, n - 1))

    meta: dict[str, Any] = {}
    if "__meta_json__" in ref:
        try:
            meta = json.loads(str(ref["__meta_json__"]))
        except Exception:
            meta = {}

    yaw_drift = np.asarray(ref["yaw_drift_deg"][f_start], dtype=np.float64)
    sigma_yaw = np.asarray(ref["sigma_yaw_deg"][f_start], dtype=np.float64) if "sigma_yaw_deg" in ref else np.full(9, 1.5)
    u_hat_ref = np.asarray(ref["u_hat"][f_start], dtype=np.float64)
    u_ch_vec = np.asarray(ref["u_ch_vec"][f_start], dtype=np.float64) if "u_ch_vec" in ref else np.array([0.0, 0.45, -0.10])
    m_ref_deg = np.asarray(ref["m_ref_deg"][f_start], dtype=np.float64) if "m_ref_deg" in ref else np.zeros(9)
    psi_seg_rad = np.asarray(ref["psi_seg_rad"][f_start], dtype=np.float64) if "psi_seg_rad" in ref else np.zeros(9)
    psi_seg_rad_by_rc: dict[str, list[float]] = {}
    if "psi_seg_rad" in ref:
        psi_all = np.asarray(ref["psi_seg_rad"], dtype=np.float64)
        rc_slice = rc[f_start : f_end + 1]
        for rc_val in np.unique(rc_slice):
            rel_idx = int(np.argmax(rc_slice == rc_val))
            psi_rc = psi_all[f_start + rel_idx]
            psi_seg_rad_by_rc[str(int(rc_val))] = [
                float(x) if np.isfinite(x) else 0.0 for x in psi_rc
            ]
    is_upright = bool(ref["is_upright_obs"][f_start]) if "is_upright_obs" in ref else True
    stand_hmd_y = float(meta.get("stand_hmd_y", float(ref["native_pos"][f_start, 0, 1]) if "native_pos" in ref else 1.70))
    mode_6t = bool(meta.get("mode_6t", False))

    # Extract segment u_min_eig from ref metadata (fallback 60.0 so all active edges seed strictly GREEN >= 40.0)
    u_min_eig = [60.0] * 9
    seg_id_val = int(ref["seg_id"][f_start]) if "seg_id" in ref else -1
    for sb in meta.get("segment_boundaries", []):
        if int(sb.get("sub_idx", -2)) == seg_id_val or (int(sb.get("s0", -1)) <= f_start < int(sb.get("s1", -1))):
            um = sb.get("u_min_eig", {})
            for ei, ename in enumerate(EDGE_NAMES_9):
                val = float(um.get(ename, 60.0))
                if np.isfinite(val) and val > 0.0:
                    u_min_eig[ei] = float(np.clip(val, 45.0, 200.0))
            break

    # Check if ref stores optional drift rate
    drift_rate_dpm = [0.0] * 9
    for key in ("drift_rate_dpm", "b_pcb_dpm", "yaw_rate_dpm"):
        if key in ref:
            arr = np.asarray(ref[key], dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == 9:
                drift_rate_dpm = [float(x) for x in arr[f_start]]
            elif arr.ndim == 1 and arr.shape[0] == 9:
                drift_rate_dpm = [float(x) for x in arr]
            break

    return {
        "f_start": int(f_start),
        "f_end": int(f_end),
        "t_start_s": t_start,
        "t_end_s": float(t_s[f_end]),
        "duration_s": float(duration_s),
        "rc_start": int(rc[f_start]),
        "layout": 6 if mode_6t else 9,
        "stand_hmd_y": stand_hmd_y,
        "is_upright_start": is_upright,
        "yaw_drift_deg": [float(x) for x in yaw_drift],
        "sigma_yaw_deg": [float(x) for x in sigma_yaw],
        "u_hat_ref": [[float(c) for c in u_hat_ref[e]] for e in range(9)],
        "u_min_eig": u_min_eig,
        "u_ch_vec": [float(x) for x in u_ch_vec],
        "m_ref_deg": [float(x) for x in m_ref_deg],
        "psi_seg_rad": [float(x) for x in psi_seg_rad],
        "psi_seg_rad_by_rc": psi_seg_rad_by_rc,
        "drift_rate_dpm": drift_rate_dpm,
    }


def ensure_runner_compiled(
    runner_java: Path,
    jar_path: Path,
    class_dir: Path,
    jdk_dir: Path,
) -> tuple[Path, Path]:
    javac = jdk_dir / "bin" / "javac.exe"
    java = jdk_dir / "bin" / "java.exe"
    if not javac.is_file() or not java.is_file():
        raise FileNotFoundError(f"JDK 17 tools not found in {jdk_dir}")
    class_dir.mkdir(parents=True, exist_ok=True)
    cls_file = class_dir / "RefSeededReplayRunner.class"
    need_compile = (
        not cls_file.is_file()
        or runner_java.stat().st_mtime > cls_file.stat().st_mtime
        or jar_path.stat().st_mtime > cls_file.stat().st_mtime
    )
    if need_compile:
        cmd = [
            str(javac),
            "-encoding", "UTF-8",
            "-cp", str(jar_path),
            "-d", str(class_dir),
            str(runner_java),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"javac failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return javac, java


def run_seeded_replay(
    slimebin_path: Path,
    seed_json_path: Path,
    dump_out_path: Path,
    jar_path: Path = DEFAULT_JAR,
    runner_java: Path = DEFAULT_RUNNER_JAVA,
    class_dir: Path = DEFAULT_CLASS_DIR,
    jdk_dir: Path = DEFAULT_JDK_DIR,
) -> dict[str, Any]:
    _, java = ensure_runner_compiled(runner_java, jar_path, class_dir, jdk_dir)
    cp = f"{class_dir}{os.pathsep}{jar_path}"
    cmd = [
        str(java),
        "-Xmx512M",
        "-cp", cp,
        "RefSeededReplayRunner",
        "--slimebin", str(slimebin_path),
        "--seed-json", str(seed_json_path),
        "--dump-live-pose", str(dump_out_path),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"RefSeededReplayRunner failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    wall = time.perf_counter() - t0
    live = load_live_pose_bin(dump_out_path)
    live["replay_wall_s"] = wall
    live["runner_stdout"] = proc.stdout.strip()
    return live


def bin_matrix_for_heatmap(mat: np.ndarray, n_cols: int = 1200, mode: str = "mean") -> np.ndarray:
    """Downsample (T, R) -> (R, n_cols) cleanly for crisp imshow rendering."""
    t_len, n_rows = mat.shape
    if t_len <= n_cols:
        return mat.T
    edges = np.linspace(0, t_len, n_cols + 1, dtype=np.int64)
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    for c in range(n_cols):
        i0, i1 = int(edges[c]), max(int(edges[c]) + 1, int(edges[c + 1]))
        seg = mat[i0:i1]
        if mode == "last":
            out[:, c] = seg[-1]
        else:
            out[:, c] = np.nanmean(seg, axis=0)
    return out


def encode_ah_state_unit(ah_code: np.ndarray) -> np.ndarray:
    """Map ah_state_code to [0, 1] for jet colormap:
    0 (WARMING) -> 0.00 (dark blue)
    3 (PAUSED_POSTURE) -> 0.35 (cyan)
    2 (MONITORING) -> 0.68 (yellow-green/orange)
    1 (CORRECTING) -> 1.00 (red)
    4/other -> 0.15
    """
    out = np.full(len(ah_code), 0.15, dtype=np.float64)
    out[ah_code == 0] = 0.00
    out[ah_code == 3] = 0.35
    out[ah_code == 2] = 0.68
    out[ah_code == 1] = 1.00
    return out


def render_divergence_figure(
    ref: dict[str, Any],
    live: dict[str, Any],
    seed: dict[str, Any],
    start_label: str,
    slimebin_name: str,
    out_path: Path,
) -> dict[str, Any]:
    f_idx = live["frame_idx"]
    t_abs = live["t_s"]
    t_start = float(t_abs[0])
    t_rel = t_abs - t_start
    dur_actual = float(t_rel[-1])

    app_yaw = live["applied_yaw_deg"]
    ref_yaw = np.asarray(ref["yaw_drift_deg"][f_idx], dtype=np.float64)
    err_signed = wrap_deg(app_yaw - ref_yaw)  # Online - Reference (deg, signed!)

    # Reference usability matrices (T, 9)
    obs_yaw = np.clip(np.asarray(ref["obs_yaw"][f_idx], dtype=np.float64), 0.0, 1.0)
    obs_strap = np.clip(np.asarray(ref["obs_strap"][f_idx], dtype=np.float64), 0.0, 1.0)
    obs_mount = np.clip(np.asarray(ref["obs_mount"][f_idx], dtype=np.float64), 0.0, 1.0)
    obs_pose = np.clip(np.asarray(ref["obs_pose"][f_idx], dtype=np.float64), 0.0, 1.0)

    # Online usability / gate matrices
    flags = _unpack_live_flags(live["live_flags"])
    svf_info_norm = np.clip(live["svf_node_info"] / 180.0, 0.0, 1.0)
    edge_eig_norm = np.clip(live["edge_min_eig"] / 12.0, 0.0, 1.0)

    om_act = flags["online_mount_active"].astype(np.float64)
    online_mount_mat = np.zeros((len(f_idx), 9), dtype=np.float64)
    online_mount_mat[:, :7] = om_act[:, None]

    seated_act = flags["seated"].astype(np.float64)
    online_seated_mat = np.repeat(seated_act[:, None], 9, axis=1)

    hd_w = np.clip(live["hd_weight"], 0.0, 1.0)

    svf_band = flags["svf_band_ok"].astype(np.float64)
    ah_unit = encode_ah_state_unit(live["ah_state_code"])
    global_gate_mat = np.stack([svf_band, ah_unit], axis=1)

    # Summary stats
    t0_max_err = float(np.max(np.abs(err_signed[0])))
    end_err = err_signed[-1]
    peak_signed = np.array([
        float(err_signed[int(np.argmax(np.abs(err_signed[:, k]))), k])
        for k in range(9)
    ])
    peak_t = np.array([
        float(t_rel[int(np.argmax(np.abs(err_signed[:, k])))])
        for k in range(9)
    ])

    # Lazy-import matplotlib so headless/viewer consumers stay matplotlib-free
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    # Build figure with GridSpec:
    # Top panel ~35% height; 10 stacked jet heatmaps below with clear section break
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
    })

    fig = plt.figure(figsize=(19.5, 19.5), dpi=150, facecolor="white")
    # Row height ratios: top plot = 15.5, spacer = 1.0, 4 ref strips = 2.6 each,
    # spacer = 1.0, 5 online 9-row strips = 2.6 each, 1 online 2-row strip = 1.25
    ratios = [15.5, 1.0, 2.6, 2.6, 2.6, 2.6, 1.0, 2.6, 2.6, 2.6, 2.6, 2.6, 1.25]
    gs = gridspec.GridSpec(
        len(ratios),
        2,
        figure=fig,
        width_ratios=[1.0, 0.022],
        height_ratios=ratios,
        hspace=0.22,
        wspace=0.015,
        left=0.145,
        right=0.805,
        top=0.935,
        bottom=0.045,
    )

    # ---- Top Panel: 9 Signed Yaw Error Lines ----
    ax_top = fig.add_subplot(gs[0, 0])
    # Downsample line plot smoothly to ~25 Hz for razor-sharp rendering
    stride_line = max(1, len(t_rel) // 6000)
    sl = slice(None, None, stride_line)
    ax_top.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
    for k in range(9):
        col, ls, lw = TRACKER_STYLES[k]
        lbl = f"{SLOT_NAMES[k]:5s} end {end_err[k]:+5.1f} | pk {peak_signed[k]:+5.1f}"
        ax_top.plot(t_rel[sl], err_signed[sl, k], color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=3)

    ymin = min(-3.0, float(np.min(err_signed)) - 1.5)
    ymax_pos = max(5.0, float(np.max(err_signed)) + 1.5)
    ax_top.set_ylim(ymin, ymax_pos)
    ax_top.set_xlim(0.0, dur_actual)
    ax_top.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")
    ax_top.set_ylabel("Signed Yaw Error\nOnline - Ref (deg)", fontsize=10.5, fontweight="bold")
    ax_top.set_title(
        f"Reference-Seeded Online Divergence ({dur_actual:.1f} s) | {slimebin_name} | "
        f"Start: {start_label} @ {t_start:.3f} s ({fmt_mmss(t_start)} -> {fmt_mmss(t_abs[-1])}) | "
        f"t=0 max|err|={t0_max_err:.3f} deg",
        fontsize=11.8,
        fontweight="bold",
        pad=26,
    )
    ticks_s = np.arange(0.0, dur_actual + 1e-6, 30.0)
    ax_top.set_xticks(ticks_s)
    ax_top.tick_params(axis="x", labelbottom=False, length=3.0)
    # Dual top x-axis with elapsed s + absolute mm:ss timestamps
    ax_top_mmss = ax_top.twiny()
    ax_top_mmss.set_xlim(0.0, dur_actual)
    ax_top_mmss.set_xticks(ticks_s)
    ax_top_mmss.set_xticklabels([f"{int(x)}s ({fmt_mmss_int(t_start + x)})" for x in ticks_s], fontsize=8.3, color="#334155")
    ax_top_mmss.set_xlabel("Elapsed s (Recording Time mm:ss)", fontsize=9.0, color="#334155", labelpad=5)

    # Legend completely outside right of top panel (zero clipping)
    ax_top.legend(
        loc="center left",
        bbox_to_anchor=(1.015, 0.5),
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        prop={"family": "DejaVu Sans Mono", "size": 8.0},
        title="Tracker (Online - Ref, deg)",
        title_fontsize=8.5,
    )

    # Section banner 1
    ax_sec1 = fig.add_subplot(gs[1, 0])
    ax_sec1.axis("off")
    ax_sec1.text(
        0.0, 0.15,
        "REFERENCE USABILITY STRIPS (Offline Reference Observability, 0 = dark blue -> 1 = red)",
        fontsize=9.5, fontweight="bold", color="#1E3A8A", va="bottom",
    )

    # Section banner 2
    ax_sec2 = fig.add_subplot(gs[6, 0])
    ax_sec2.axis("off")
    ax_sec2.text(
        0.0, 0.15,
        "ONLINE USABILITY & GATE STRIPS (Production SlimeVR Stack Telemetry, 0 = dark blue -> 1 = red)",
        fontsize=9.5, fontweight="bold", color="#7C2D12", va="bottom",
    )

    heatmap_specs = [
        (2,  "1. Ref Heading\n(obs_yaw)",                 obs_yaw,           SLOT_NAMES,        "mean"),
        (3,  "2. Ref Offset\n(obs_strap)",                obs_strap,         SLOT_NAMES,        "mean"),
        (4,  "3. Ref Mounting\n(obs_mount)",              obs_mount,         SLOT_NAMES,        "mean"),
        (5,  "4. Ref Pose\n(obs_pose)",                   obs_pose,          SLOT_NAMES,        "mean"),
        (7,  "5. Online Heading\n(svf_info / 180)",       svf_info_norm,     SLOT_NAMES,        "mean"),
        (8,  "6. Online Offset\n(edge_eig / 12)",         edge_eig_norm,     EDGE_SHORT_LABELS, "mean"),
        (9,  "7. Online Mount\n(active, 0..6)",           online_mount_mat,  SLOT_NAMES,        "mean"),
        (10, "8. Online Seated\n(drift gate)",            online_seated_mat, SLOT_NAMES,        "mean"),
        (11, "9. Online Disturb\n(hd_weight)",            hd_w,              SLOT_NAMES,        "mean"),
        (12, "10. Global Gate",                           global_gate_mat,   ("svf_band_ok", "ah_state"), "last"),
    ]

    im_ref = None
    hm_axes = []
    for row_idx, title_lbl, mat, row_labels, bmode in heatmap_specs:
        ax = fig.add_subplot(gs[row_idx, 0], sharex=ax_top)
        hm_axes.append(ax)
        img = bin_matrix_for_heatmap(mat, n_cols=1200, mode=bmode)
        im = ax.imshow(
            img,
            aspect="auto",
            interpolation="nearest",
            cmap="jet",
            vmin=0.0,
            vmax=1.0,
            extent=[0.0, dur_actual, len(row_labels) - 0.5, -0.5],
        )
        if im_ref is None:
            im_ref = im
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=6.6)
        ax.tick_params(axis="y", length=2.5, pad=2.0)
        ax.set_ylabel(title_lbl, fontsize=8.0, fontweight="bold", rotation=0, ha="right", va="center", labelpad=44)
        ax.set_xlim(0.0, dur_actual)
        ax.set_xticks(ticks_s)
        if row_idx < 12:
            ax.tick_params(axis="x", labelbottom=False, length=2.0)
        else:
            ax.tick_params(axis="x", labelbottom=True, labelsize=8.8)
            ax.set_xticklabels([f"{int(x)}s\n({fmt_mmss_int(t_start + x)})" for x in ticks_s])
            ax.set_xlabel("Elapsed Time Since Seeded Start, s (Recording Time mm:ss)", fontsize=10.0, fontweight="bold", labelpad=5)
            # Annotate ah_state color code cleanly on the right of row 12
            ax.text(
                1.008, 0.25,
                "ah_state:\n0.00 WARM\n0.35 PAUSE\n0.68 MON\n1.00 CORR",
                transform=ax.transAxes,
                fontsize=7.3,
                va="center",
                ha="left",
                family="DejaVu Sans Mono",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
            )

    # Shared colorbar on the right spanning all heatmaps (rows 2..11)
    cax = fig.add_subplot(gs[2:12, 1])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_label("Normalized Usability / Gate [0 = 0 / Off, 1 = Max / Active]", fontsize=9.5, fontweight="bold")
    cb.ax.tick_params(labelsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Compute where Ref obs_yaw >= 0.5 while Online svf_node_info < 90 (half threshold) or ah_state in {0,3}
    ref_green = obs_yaw >= 0.5
    on_dark = (svf_info_norm < 0.5) | ((live["ah_state_code"] == 0) | (live["ah_state_code"] == 3))[:, None]
    blind_frac_per_slot = {
        SLOT_NAMES[k]: round(100.0 * float(np.mean(ref_green[:, k] & on_dark[:, k])), 1)
        for k in range(9)
    }
    ref_green_pct = {SLOT_NAMES[k]: round(100.0 * float(np.mean(ref_green[:, k])), 1) for k in range(9)}
    ah_counts = {AH_STATE_NAMES.get(int(c), str(c)): round(100.0 * float(np.mean(live["ah_state_code"] == c)), 1) for c in np.unique(live["ah_state_code"])}

    return {
        "n_frames": int(len(f_idx)),
        "t_start_s": t_start,
        "t_end_s": float(t_abs[-1]),
        "t0_max_abs_err_deg": t0_max_err,
        "t0_err_deg": {SLOT_NAMES[k]: round(float(err_signed[0, k]), 4) for k in range(9)},
        "peak_signed_deg": {SLOT_NAMES[k]: round(float(peak_signed[k]), 2) for k in range(9)},
        "peak_t_rel_s": {SLOT_NAMES[k]: round(float(peak_t[k]), 1) for k in range(9)},
        "end_signed_deg": {SLOT_NAMES[k]: round(float(end_err[k]), 2) for k in range(9)},
        "ref_obs_yaw_ge05_pct": ref_green_pct,
        "ref_green_online_dark_pct": blind_frac_per_slot,
        "svf_band_ok_pct": round(100.0 * float(np.mean(svf_band > 0.5)), 1),
        "online_mount_active_pct": round(100.0 * float(np.mean(om_act > 0.5)), 1),
        "seated_active_pct": round(100.0 * float(np.mean(seated_act > 0.5)), 1),
        "ah_state_pct": ah_counts,
        "min_hd_weight": round(float(np.min(hd_w)), 3),
        "min_edge_eig_t0": [round(float(x), 1) for x in live["edge_min_eig"][0]],
        "min_edge_eig_end": [round(float(x), 1) for x in live["edge_min_eig"][-1]],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Reference-Seeded Online Divergence Tool")
    ap.add_argument("slimebin", type=Path, help="Input .slimebin recording path")
    ap.add_argument("--ref", type=Path, required=True, help="Offline reference .ref.npz path")
    ap.add_argument("--start", type=str, default="reset1", help="Start point: reset1, reset2, or seconds")
    ap.add_argument("--duration", type=float, default=300.0, help="Replay duration in seconds (default: 300)")
    ap.add_argument("--out", type=Path, required=True, help="Output PNG path")
    ap.add_argument("--copy-to", type=Path, default=None, help="Optional extra PNG copy destination")
    ap.add_argument("--jar", type=Path, default=DEFAULT_JAR, help="Compiled slimevr.jar path")
    ap.add_argument("--jdk", type=Path, default=DEFAULT_JDK_DIR, help="JDK 17 directory")
    args = ap.parse_args()

    slimebin = args.slimebin.resolve()
    ref_path = args.ref.resolve()
    if not slimebin.is_file():
        raise FileNotFoundError(f"slimebin not found: {slimebin}")
    if not ref_path.is_file():
        raise FileNotFoundError(f"ref.npz not found: {ref_path}")

    ref = np.load(ref_path, allow_pickle=True)
    f_start, start_label = resolve_start_frame(ref, args.start)
    seed = extract_ref_seed(ref, f_start, args.duration)

    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{slimebin.stem}_f{f_start}_dur{int(round(args.duration))}s"
    seed_json = DEFAULT_CACHE_DIR / f"{tag}.seed.json"
    dump_bin = DEFAULT_CACHE_DIR / f"{tag}.live_pose.bin"
    seed_json.write_text(json.dumps(seed, indent=2), encoding="utf-8")

    live = run_seeded_replay(
        slimebin_path=slimebin,
        seed_json_path=seed_json,
        dump_out_path=dump_bin,
        jar_path=args.jar.resolve(),
        jdk_dir=args.jdk.resolve(),
    )

    stats = render_divergence_figure(
        ref=ref,
        live=live,
        seed=seed,
        start_label=start_label,
        slimebin_name=slimebin.name,
        out_path=args.out.resolve(),
    )
    if args.copy_to is not None:
        args.copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out.resolve(), args.copy_to.resolve())

    print("=== RUNNER STDOUT ===")
    print(live["runner_stdout"])
    print("=== DIVERGENCE SUMMARY ===")
    print(json.dumps(stats, indent=2))
    print(f"SAVED: {args.out.resolve()}")
    if args.copy_to is not None:
        print(f"COPIED: {args.copy_to.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
