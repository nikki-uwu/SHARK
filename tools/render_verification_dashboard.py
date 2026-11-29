"""Render publication-grade dark-theme SlimeVR verification dashboards.

Produces four 1800x1050 px dark-slate engineering dashboards matching the
visual style of results/system_architecture_signal_flow.png:
  1. viz_track1_seated_drift.png    - Track 1 live 232252 trace + 26-scenario suite
  2. viz_bugs_and_latency.png       - 200 Hz latency collapse + live VR catches + 234953 stall
  3. viz_track2_onboarding_shift.png - SessionShift convergence limit + Track 2 scorecard
  4. viz_corpus_spike_gate.png      - 8.37-hr (22/22) continuous live-vs-reference spike gate

Design invariants:
  - Pure ASCII (0 bytes > 127), standard numpy + matplotlib only.
  - Zero hard dependencies on temporary folders; accepts CLI JSON/CSV inputs for
    any future build/promotion and includes an embedded verified baseline fallback
    so running with zero arguments works out-of-the-box.

Usage:
  python tools/render_verification_dashboard.py --out-dir results
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
DEFAULT_OUT_DIR = PROJ_ROOT / "results"

FIG_W_IN = 15.0
FIG_H_IN = 8.75
DPI = 120  # 15.0 * 120 = 1800 px, 8.75 * 120 = 1050 px

# Unified dark-slate engineering palette (matched to system_architecture_signal_flow.png)
BG_CANVAS = "#09111E"
PANEL_BG = "#0D1829"
PANEL_BORDER = "#1F3654"
CARD_BG = "#101E33"
GRID_COL = "#1A2B45"

TEXT_MAIN = "#F8FAFC"
TEXT_SUB = "#CBD5E1"
TEXT_MUTED = "#94A3B8"
TEXT_DIM = "#64748B"

CYAN_MAIN = "#06B6D4"
CYAN_BRIGHT = "#38BDF8"
GREEN_MAIN = "#22C55E"
GREEN_BRIGHT = "#4ADE80"
GREEN_BG = "#0A2316"
TEAL_BRIGHT = "#2DD4BF"
AMBER_MAIN = "#F59E0B"
AMBER_BRIGHT = "#FBBF24"
AMBER_BG = "#24190B"
ORANGE_MAIN = "#F97316"
GOLD_MAIN = "#FACC15"
ROSE_MAIN = "#F43F5E"
ROSE_BRIGHT = "#FB7185"
ROSE_BG = "#330B18"
INDIGO_BRIGHT = "#A5B4FC"
INDIGO_BG = "#151936"
SLATE_BAR = "#64748B"


def configure_matplotlib() -> None:
    """Apply clean dark typography and spine defaults."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.facecolor": CARD_BG,
        "axes.edgecolor": PANEL_BORDER,
        "axes.linewidth": 0.9,
        "axes.labelcolor": TEXT_SUB,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "text.color": TEXT_MAIN,
        "savefig.facecolor": BG_CANVAS,
        "savefig.edgecolor": BG_CANVAS,
    })


def create_figure_shell(
    title: str,
    subtitle: str,
    badges: list[tuple[str, str, str]],
    footer_text: str,
) -> tuple[plt.Figure, plt.Axes]:
    """Create 1800x1050 figure with dark-slate backdrop, header strip, badges, and footer."""
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor=BG_CANVAS)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    # Subtle background technical grid
    for gx in np.linspace(0.02, 0.98, 25):
        bg_ax.plot([gx, gx], [0.04, 0.905], color="#0E1A2C", lw=0.5, zorder=0)
    for gy in np.linspace(0.05, 0.895, 18):
        bg_ax.plot([0.015, 0.985], [gy, gy], color="#0E1A2C", lw=0.5, zorder=0)

    # Top header text
    bg_ax.text(
        0.018,
        0.962,
        title,
        fontsize=14.0,
        fontweight="bold",
        color=TEXT_MAIN,
        va="center",
        ha="left",
        zorder=20,
    )
    bg_ax.text(
        0.018,
        0.927,
        subtitle,
        fontsize=9.1,
        color=TEXT_SUB,
        va="center",
        ha="left",
        zorder=20,
    )
    bg_ax.plot([0.018, 0.982], [0.906, 0.906], color=PANEL_BORDER, lw=1.2, zorder=15)

    # Right-aligned header pills
    cursor_x = 0.982
    for label, border_col, fill_col in reversed(badges):
        est_w = max(0.082, 0.0058 * len(label) + 0.016)
        x0 = cursor_x - est_w
        pill = FancyBboxPatch(
            (x0, 0.925),
            est_w,
            0.046,
            boxstyle="round,pad=0.003,rounding_size=0.008",
            facecolor=fill_col,
            edgecolor=border_col,
            linewidth=1.2,
            zorder=20,
        )
        bg_ax.add_patch(pill)
        bg_ax.text(
            x0 + 0.5 * est_w,
            0.948,
            label,
            fontsize=7.8,
            fontweight="bold",
            color=border_col,
            ha="center",
            va="center",
            zorder=25,
        )
        cursor_x = x0 - 0.008

    # Bottom footer
    bg_ax.text(
        0.018,
        0.018,
        footer_text,
        fontsize=7.8,
        color=TEXT_MUTED,
        va="center",
        ha="left",
        zorder=20,
    )
    return fig, bg_ax


def draw_panel_card(
    bg_ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    badge: str | None = None,
    badge_col: str = CYAN_BRIGHT,
    badge_bg: str = "#0B2033",
) -> None:
    """Draw a rounded dark panel container with a header band."""
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor=PANEL_BG,
        edgecolor=PANEL_BORDER,
        linewidth=1.25,
        zorder=2,
    )
    bg_ax.add_patch(outer)
    hdr_y = y + h - 0.040
    bg_ax.plot([x + 0.006, x + w - 0.006], [hdr_y, hdr_y], color=PANEL_BORDER, lw=0.9, zorder=3)
    bg_ax.text(
        x + 0.012,
        y + h - 0.020,
        title,
        fontsize=9.5,
        fontweight="bold",
        color=TEXT_MAIN,
        va="center",
        ha="left",
        zorder=10,
    )
    if badge:
        bw = max(0.072, 0.0052 * len(badge) + 0.012)
        bx = x + w - bw - 0.010
        by = y + h - 0.032
        p = FancyBboxPatch(
            (bx, by),
            bw,
            0.024,
            boxstyle="round,pad=0.002,rounding_size=0.005",
            facecolor=badge_bg,
            edgecolor=badge_col,
            linewidth=0.9,
            zorder=10,
        )
        bg_ax.add_patch(p)
        bg_ax.text(
            bx + 0.5 * bw,
            by + 0.012,
            badge,
            fontsize=7.3,
            fontweight="bold",
            color=badge_col,
            ha="center",
            va="center",
            zorder=12,
        )


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply clean dark grid and subtle borders to a plotting axis."""
    ax.set_facecolor(CARD_BG)
    ax.grid(True, axis=grid_axis, color=GRID_COL, linestyle="-", linewidth=0.65, alpha=0.85)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(PANEL_BORDER)
        ax.spines[sp].set_linewidth(0.95)


def save_chart(fig: plt.Figure, out_path: Path) -> Path:
    """Save figure at exact 1800x1050 px and close."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor=BG_CANVAS)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Data Loading (CLI overrides -> verified defaults fallback)
# ---------------------------------------------------------------------------

def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_232252_series(csv_path: Path | None, fallback: list[list[Any]]) -> dict[str, np.ndarray]:
    """Load 232252 time-series from CSV or embedded verified fallback."""
    if csv_path and csv_path.exists():
        raw = load_csv_rows(csv_path)
        cols = [
            "t_s", "rc", "ah_svfok", "ah_gaze", "sd_act",
            "ref_yd_hp", "ref_yd_wa", "ref_yd_ch",
            "app_hp", "app_wa", "app_ch",
            "sd_app_wa", "sd_app_ch",
            "err_hp", "err_wa", "err_ch", "twist_cw",
        ]
        arr = {c: np.array([float(r[c]) for r in raw], dtype=np.float64) for c in cols}
        return arr

    names = [
        "t_s", "rc", "ah_svfok", "ah_gaze", "sd_act",
        "ref_yd_hp", "ref_yd_wa", "ref_yd_ch",
        "app_hp", "app_wa", "app_ch",
        "sd_app_wa", "sd_app_ch",
        "err_hp", "err_wa", "err_ch", "twist_cw",
    ]
    mat = np.asarray(fallback, dtype=np.float64)
    return {name: mat[:, idx] for idx, name in enumerate(names)}


def load_234953_series(csv_path: Path | None, fallback: list[list[Any]]) -> dict[str, np.ndarray]:
    """Load 234953 [1254..1288.6 s] time-series from CSV or embedded fallback."""
    names = [
        "t_s", "rc", "ah_svfok", "ah_gaze",
        "info0", "info2", "info4", "info6",
        "ref_yd_rth", "ref_yd_rsh",
        "svf_rth", "svf_rsh",
        "tgt_rth", "tgt_rsh",
        "app_rth", "app_rsh",
        "rk_cm", "rf_cm",
    ]
    if csv_path and csv_path.exists():
        raw = [r for r in load_csv_rows(csv_path) if 1254.0 <= float(r["t_s"]) <= 1288.6]
        return {c: np.array([float(r[c]) for r in raw], dtype=np.float64) for c in names}

    mat = np.asarray(fallback, dtype=np.float64)
    return {name: mat[:, idx] for idx, name in enumerate(names)}


def load_track1_scenarios(suite4_dir: Path | None, fallback: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load 26 Track 1 scenario JSONs from dir or embedded fallback."""
    target_win_map = {r["id"]: r["target_win"] for r in fallback}
    if suite4_dir and suite4_dir.exists():
        json_files = sorted(suite4_dir.glob("*.json"))
        if len(json_files) >= 26:
            rows: list[dict[str, Any]] = []
            for p in json_files:
                if p.stem not in target_win_map:
                    continue
                j = json.loads(p.read_text(encoding="utf-8"))
                tname = target_win_map[p.stem]
                tw = next((w for w in j["windows"] if w["label"] == tname), j["windows"][0])
                ho_step = max(
                    (max(abs(v) for v in h.get("max_step_around_handoff_deg", [0.0]))
                     for h in j.get("sit_to_stand_handoffs", [])),
                    default=0.0,
                )
                rows.append({
                    "id": p.stem,
                    "scenario": j["scenario"],
                    "dur_s": round(j["duration_s"], 1),
                    "ho_step": round(ho_step, 4),
                    "stretch_mm": round(j["max_bone_stretch_mm"], 6),
                    "nans": int(j["nan_count"]),
                    "veto_sum": int(sum(j.get("final_stft_veto_count", []))),
                    "target_win": tname,
                    "inj_bl_max": round(max(abs(x) for x in tw["end_theta_inj_deg"][:7]), 2),
                    "end_bl_max": round(max(abs(x) for x in tw["end_inj_err_deg"][:7]), 2),
                    "diff_med": round(tw["median_abs_diff_err_deg"], 2),
                    "diff_p90": round(tw["p90_abs_diff_err_deg"], 2),
                    "diff_max": round(tw["max_abs_diff_err_deg"], 2),
                    "sd_med": round(tw["median_abs_seated_deg"], 2),
                    "sd_max": round(tw["max_abs_seated_deg"], 2),
                })
            if len(rows) == 26:
                return rows
    return fallback


def load_spike_gate(
    old_json: Path | None,
    new_json: Path | None,
    fallback_rows: list[dict[str, Any]],
    fallback_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load 22-recording Spike Gate comparison from JSONs or embedded fallback."""
    if old_json and new_json and old_json.exists() and new_json.exists():
        sg_old = json.loads(old_json.read_text(encoding="utf-8"))
        sg_new = json.loads(new_json.read_text(encoding="utf-8"))
        old_map = {r["rec_id"]: r for r in sg_old["recordings"]}
        rows = []
        for rn in sg_new["recordings"]:
            rid = rn["rec_id"]
            ro = old_map[rid]
            short = rid.replace("rec_2026-11-", "").replace(".slimebin", "")
            rows.append({
                "rec_id": rid,
                "short": short,
                "dur_s": round(rn["dur_s"], 1),
                "old_anom": int(ro["n_anom_windows"]),
                "new_anom": int(rn["n_anom_windows"]),
                "old_mean": round(ro["err_deg"]["mean"], 2),
                "new_mean": round(rn["err_deg"]["mean"], 2),
                "old_p95": round(ro["err_deg"]["p95"], 2),
                "new_p95": round(rn["err_deg"]["p95"], 2),
                "old_max": round(ro["err_deg"]["max"], 2),
                "new_max": round(rn["err_deg"]["max"], 2),
                "old_stretch": round(ro["live_internal_stretch_mm"], 6),
                "new_stretch": round(rn["live_internal_stretch_mm"], 6),
                "unexpl_spikes": int(rn["n_unexplained_spike_windows"]),
            })
        summary = {
            "old_total_anom": int(sg_old["summary"]["total_anom_windows"]),
            "new_total_anom": int(sg_new["summary"]["total_anom_windows"]),
            "old_max_stretch": float(sg_old["summary"]["max_live_internal_stretch_mm"]),
            "new_max_stretch": float(sg_new["summary"]["max_live_internal_stretch_mm"]),
            "total_frames": int(sg_new["summary"]["total_frames"]),
            "total_hours": float(sg_new["summary"]["total_hours"]),
            "old_wall_s": float(sg_old["summary"]["total_wall_s"]),
            "new_wall_s": float(sg_new["summary"]["total_wall_s"]),
            "stock_constraint_flips": int(sg_new["summary"]["stock_constraint_flips"]),
            "unexplained_spikes": int(sg_new["summary"]["unexplained_spikes"]),
        }
        return rows, summary
    return fallback_rows, fallback_summary


def load_module_c_curve(module_c_json: Path | None, fallback_curve: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load SessionShiftDetector N=1800 convergence-limit sweep from JSON or fallback."""
    if module_c_json and module_c_json.exists():
        mc = json.loads(module_c_json.read_text(encoding="utf-8"))
        c3_clean_caps = {"105837", "034031", "074153", "060149", "075537", "231106"}
        rows_1800 = (
            [r for r in mc["c3_rotational_twists"]["rows"] if r["cap"] in c3_clean_caps]
            + list(mc["c4_straight_walk_and_mounted_check"]["walk_twist_rows"])
        )
        out = []
        for mag in [5.0, 10.0, 15.0, 18.0, 25.0]:
            sub = [r for r in rows_1800 if r["mag_deg"] == mag]
            loc = [r for r in sub if r["mode"] == "local"]
            yr = [r for r in sub if r["mode"] == "yaw_reset"]
            stor = [r for r in loc if r["group"] == "single_torso"]
            mult = [r for r in loc if r["group"] == "multi"]
            out.append({
                "mag": mag,
                "overall_pct": round(100.0 * sum(r["shift_16"] for r in sub) / len(sub), 1),
                "overall_n": f"{sum(r['shift_16'] for r in sub)}/{len(sub)}",
                "local_pct": round(100.0 * sum(r["shift_16"] for r in loc) / len(loc), 1),
                "local_n": f"{sum(r['shift_16'] for r in loc)}/{len(loc)}",
                "yr_pct": round(100.0 * sum(r["shift_16"] for r in yr) / len(yr), 1),
                "yr_n": f"{sum(r['shift_16'] for r in yr)}/{len(yr)}",
                "single_torso_local_pct": round(100.0 * sum(r["shift_16"] for r in stor) / len(stor), 1),
                "single_torso_local_n": f"{sum(r['shift_16'] for r in stor)}/{len(stor)}",
                "multi_local_pct": round(100.0 * sum(r["shift_16"] for r in mult) / len(mult), 1),
            })
        return out
    return fallback_curve


def find_contiguous_spans(t: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Return (t0, t1) contiguous True intervals for shaded spans."""
    spans: list[tuple[float, float]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            spans.append((float(t[i]), float(t[min(j + 1, n - 1)])))
            i = j + 1
        else:
            i += 1
    return spans


# ---------------------------------------------------------------------------
# Dashboard 1: Track 1 Seated & Lying 3D PCB Drift Story
# ---------------------------------------------------------------------------

def render_viz1_track1_seated_drift(
    out_path: Path,
    ts23: dict[str, np.ndarray],
    track1_26: list[dict[str, Any]],
) -> Path:
    """Render viz_track1_seated_drift.png."""
    fig, bg_ax = create_figure_shell(
        title="Track 1: Seated & Lying 3D PCB Drift Recovery & Quiet-Stand Gap",
        subtitle=(
            "Live 20-min VRChat Capture (rec_2026-11-28_232252, Build 5b1a5f32) "
            "+ Spark 26-Scenario 3D PCB Drift-Injection Suite"
        ),
        badges=[
            ("5b1a5f32 | 26 / 26 CLEAN", GREEN_BRIGHT, GREEN_BG),
            ("C^0 HANDOFF <= 0.05 deg", TEAL_BRIGHT, "#0B2426"),
        ],
        footer_text=(
            "Sources: SIM_LIVE replay (5b1a5f32) aligned to offline ref.npz (0 NaNs) "
            "+ Spark Suite 4 (26 runs, max stretch 0.000289 mm). Note: a_031027_clean reflects real IMU crystal bias."
        ),
    )

    draw_panel_card(
        bg_ax,
        0.018,
        0.050,
        0.528,
        0.842,
        "A. Live 232252: Raw Opposing Drift vs AutoHeading + SeatedDrift",
        badge="112.7 deg Span",
        badge_col=ORANGE_MAIN,
        badge_bg=AMBER_BG,
    )
    draw_panel_card(
        bg_ax,
        0.558,
        0.050,
        0.424,
        0.842,
        "B. Spark 26-Scenario Track 1 Suite",
        badge="0 NaN | cos 0.84-0.98",
        badge_col=CYAN_BRIGHT,
        badge_bg="#0B2033",
    )

    t = ts23["t_s"]
    tot_wa = ts23["app_wa"] + ts23["sd_app_wa"]
    tot_ch = ts23["app_ch"] + ts23["sd_app_ch"]
    tot_hp = ts23["app_hp"]

    # Panel A1: Raw Opposing Gyro Drift vs Total Solver Correction
    ax1 = fig.add_axes([0.068, 0.495, 0.464, 0.340], zorder=6)
    style_axes(ax1, "both")

    seated_spans = find_contiguous_spans(t, ts23["sd_act"] > 0.5)
    for idx_s, (s0, s1) in enumerate(seated_spans):
        if s1 - s0 >= 8.0:
            ax1.axvspan(s0, s1, color="#4F46E5", alpha=0.14, lw=0, label="Seated (sd_act=1)" if idx_s == 0 else None)

    hold_gaps = [(180.0, 240.0), (440.0, 530.0), (930.0, 1040.0)]
    for idx_h, (h0, h1) in enumerate(hold_gaps):
        ax1.axvspan(h0, h1, color=AMBER_MAIN, alpha=0.12, lw=0, label="Quiet-Stand HOLD" if idx_h == 0 else None)

    # Break lines cleanly at reset 1075.74s so plot doesn't draw a false diagonal across the vertical drop
    rst_idx = int(np.searchsorted(t, 1075.74))
    for sl in (slice(0, rst_idx), slice(rst_idx, len(t))):
        ax1.plot(t[sl], ts23["ref_yd_ch"][sl], color=GOLD_MAIN, ls="--", lw=1.4, alpha=0.72,
                 label="CHEST Raw Drift (+1.24 dpm)" if sl.start == 0 else None)
        ax1.plot(t[sl], tot_ch[sl], color=GOLD_MAIN, lw=2.0,
                 label="CHEST Solver (app+sd)" if sl.start == 0 else None)
        ax1.plot(t[sl], ts23["ref_yd_wa"][sl], color=ORANGE_MAIN, ls="--", lw=1.4, alpha=0.72,
                 label="WAIST Raw Drift (-2.36 dpm)" if sl.start == 0 else None)
        ax1.plot(t[sl], tot_wa[sl], color=ORANGE_MAIN, lw=2.0,
                 label="WAIST Solver (app+sd)" if sl.start == 0 else None)
        ax1.plot(t[sl], ts23["ref_yd_hp"][sl], color=CYAN_BRIGHT, ls=":", lw=1.2, alpha=0.75,
                 label="HIP Raw (+0.18 dpm)" if sl.start == 0 else None)

    ax1.axvline(1075.74, color=ROSE_BRIGHT, ls="--", lw=1.35, zorder=8)
    ax1.axhline(0.0, color=TEXT_DIM, ls=":", lw=0.8)
    ax1.set_xlim(-15, 1215)
    ax1.set_ylim(-84, 46)
    ax1.set_ylabel("Yaw Correction / Drift (deg)", fontsize=8.5, fontweight="bold")
    ax1.tick_params(labelbottom=False)
    ax1.text(
        1060.0,
        38.5,
        "1075.7 s Yaw Reset\n112.7 deg raw span\n(WA -77.2 | CH +35.5)",
        fontsize=7.6,
        fontweight="bold",
        color=ROSE_BRIGHT,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=ROSE_BG, edgecolor=ROSE_MAIN, lw=0.9),
        zorder=15,
    )
    ax1.text(
        56.0,
        39.5,
        "t=0 starts 849 s post-reset\n(WA -35.0 | CH +12.6 deg)",
        fontsize=7.3,
        color=TEXT_SUB,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_CANVAS, edgecolor=PANEL_BORDER, lw=0.8, alpha=0.9),
    )
    leg1 = ax1.legend(
        loc="lower left",
        ncol=2,
        fontsize=6.9,
        frameon=True,
        facecolor="#09111E",
        edgecolor=PANEL_BORDER,
        framealpha=0.92,
        columnspacing=0.9,
        handlelength=1.8,
    )
    for txt in leg1.get_texts():
        txt.set_color(TEXT_SUB)

    # Panel A2: Residual Error vs Ref + SeatedDrift WAIST un-spin + HOLD gap
    ax2 = fig.add_axes([0.068, 0.105, 0.464, 0.345], zorder=6)
    style_axes(ax2, "both")
    for s0, s1 in seated_spans:
        if s1 - s0 >= 8.0:
            ax2.axvspan(s0, s1, color="#4F46E5", alpha=0.14, lw=0)
    for h0, h1 in hold_gaps:
        ax2.axvspan(h0, h1, color=AMBER_MAIN, alpha=0.12, lw=0)
    ax2.axhspan(-5.0, 5.0, color=GREEN_MAIN, alpha=0.06, lw=0)
    ax2.axhline(0.0, color=TEXT_DIM, ls=":", lw=0.9)

    for sl in (slice(0, rst_idx), slice(rst_idx, len(t))):
        ax2.plot(t[sl], ts23["err_wa"][sl], color=ORANGE_MAIN, lw=1.7,
                 label="WAIST Err vs Ref (seg0 med +6.7 deg)" if sl.start == 0 else None)
        ax2.plot(t[sl], ts23["err_ch"][sl], color=GOLD_MAIN, lw=1.7,
                 label="CHEST Err vs Ref (seg0 med -1.4 deg)" if sl.start == 0 else None)
        ax2.plot(t[sl], ts23["twist_cw"][sl], color=ROSE_BRIGHT, lw=1.35, alpha=0.85,
                 label="CH-WA Twist (seg0 med -8.0 deg)" if sl.start == 0 else None)
        ax2.plot(t[sl], ts23["sd_app_wa"][sl], color=TEAL_BRIGHT, lw=2.3,
                 label="SeatedDrift WAIST (-9.01 deg)" if sl.start == 0 else None)

    ax2.axvline(1075.74, color=ROSE_BRIGHT, ls="--", lw=1.35, zorder=8)
    ax2.set_xlim(-15, 1215)
    ax2.set_ylim(-18.5, 15.8)
    ax2.set_xlabel("Recording Time (s)", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Residual Error / Un-Spin (deg)", fontsize=8.5, fontweight="bold")

    ax2.annotate(
        "Seated WAIST un-spin: -9.01 deg\n(+2.36 dpm learned; CH=0 via dbEff)",
        xy=(640.0, -9.01),
        xytext=(690.0, -17.3),
        fontsize=7.3,
        fontweight="bold",
        color=TEAL_BRIGHT,
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=TEAL_BRIGHT, lw=1.1, connectionstyle="arc3,rad=-0.10"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#082423", edgecolor=TEAL_BRIGHT, lw=0.85),
        zorder=15,
    )
    ax2.annotate(
        "Quiet-Stand HOLD Gap (440-530 s)\nCH-WA -14.5 deg (68% seg0 non-SVF)\n-> Motivates 5x5 ESKF across postures",
        xy=(524.0, -14.0),
        xytext=(120.0, -17.5),
        fontsize=7.2,
        fontweight="bold",
        color=AMBER_BRIGHT,
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=AMBER_BRIGHT, lw=1.1, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor=AMBER_BG, edgecolor=AMBER_MAIN, lw=0.85),
        zorder=15,
    )
    ax2.text(
        1060.0,
        14.3,
        "Reset -> <0.5 deg\nHIP seg0 med 2.8 deg",
        fontsize=7.4,
        color=GREEN_BRIGHT,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=GREEN_BG, edgecolor=GREEN_MAIN, lw=0.8),
    )
    leg2 = ax2.legend(
        loc="upper left",
        ncol=2,
        fontsize=6.7,
        frameon=True,
        facecolor="#09111E",
        edgecolor=PANEL_BORDER,
        framealpha=0.92,
        columnspacing=0.8,
        handlelength=1.6,
    )
    for txt in leg2.get_texts():
        txt.set_color(TEXT_SUB)

    # Panel B1: Track 1 Benchmark Dumbbell / Error Reduction
    by_id = {r["id"]: r for r in track1_26}
    clean_no_bias = [by_id[k] for k in ("a_032604_clean", "a_065729_clean", "a_072652_clean", "a_120851_clean", "a_230708_clean")]
    clean_med_avg = float(np.mean([r["diff_med"] for r in clean_no_bias]))
    clean_max_avg = float(np.max([r["diff_max"] for r in clean_no_bias]))

    plot_rows = [
        ("a_clean (5 clean cap avg)", 0.0, clean_med_avg, float(np.max([r["end_bl_max"] for r in clean_no_bias])), clean_max_avg, "clean"),
        ("b_031027_align_sit2 (4.5dpm)", by_id["b_031027_align_sit2"]["inj_bl_max"], by_id["b_031027_align_sit2"]["diff_med"], by_id["b_031027_align_sit2"]["end_bl_max"], by_id["b_031027_align_sit2"]["diff_max"], "inj"),
        ("b_031027_multi3d (4.5dpm)", by_id["b_031027_multi3d"]["inj_bl_max"], by_id["b_031027_multi3d"]["diff_med"], by_id["b_031027_multi3d"]["end_bl_max"], by_id["b_031027_multi3d"]["diff_max"], "inj"),
        ("b_031027_diag45 (4.5dpm)", by_id["b_031027_diag45"]["inj_bl_max"], by_id["b_031027_diag45"]["diff_med"], by_id["b_031027_diag45"]["end_bl_max"], by_id["b_031027_diag45"]["diff_max"], "inj"),
        ("b_031027_align20 (2.0dpm)", by_id["b_031027_align20_65deg"]["inj_bl_max"], by_id["b_031027_align20_65deg"]["diff_med"], by_id["b_031027_align20_65deg"]["end_bl_max"], by_id["b_031027_align20_65deg"]["diff_max"], "inj"),
        ("b_065729_align_sidelie", by_id["b_065729_align_sidelie"]["inj_bl_max"], by_id["b_065729_align_sidelie"]["diff_med"], by_id["b_065729_align_sidelie"]["end_bl_max"], by_id["b_065729_align_sidelie"]["diff_max"], "inj"),
        ("b_065729_multi3d (side_lie)", by_id["b_065729_multi3d"]["inj_bl_max"], by_id["b_065729_multi3d"]["diff_med"], by_id["b_065729_multi3d"]["end_bl_max"], by_id["b_065729_multi3d"]["diff_max"], "inj"),
        ("b_065729_diag45 (side_lie)", by_id["b_065729_diag45"]["inj_bl_max"], by_id["b_065729_diag45"]["diff_med"], by_id["b_065729_diag45"]["end_bl_max"], by_id["b_065729_diag45"]["diff_max"], "inj"),
        ("b_072652_align_lie (4.5dpm)", by_id["b_072652_align_lie"]["inj_bl_max"], by_id["b_072652_align_lie"]["diff_med"], by_id["b_072652_align_lie"]["end_bl_max"], by_id["b_072652_align_lie"]["diff_max"], "inj"),
        ("b_072652_diag45 (lie)", by_id["b_072652_diag45"]["inj_bl_max"], by_id["b_072652_diag45"]["diff_med"], by_id["b_072652_diag45"]["end_bl_max"], by_id["b_072652_diag45"]["diff_max"], "inj"),
        ("b_230708_diag45 (sit_45m)", by_id["b_230708_diag45"]["inj_bl_max"], by_id["b_230708_diag45"]["diff_med"], by_id["b_230708_diag45"]["end_bl_max"], by_id["b_230708_diag45"]["diff_max"], "inj"),
        ("c_032604_walk50 (sit56)", 0.0, by_id["c_032604_walk50"]["diff_med"], by_id["c_032604_walk50"]["end_bl_max"], by_id["c_032604_walk50"]["diff_max"], "walk"),
        ("c_230708_walk50 (sit_45m)", 0.0, by_id["c_230708_walk50"]["diff_med"], by_id["c_230708_walk50"]["end_bl_max"], by_id["c_230708_walk50"]["diff_max"], "walk"),
        ("d_031027_slow_lin (30d/120s)", 0.0, by_id["d_031027_slowturn_lin"]["diff_med"], by_id["d_031027_slowturn_lin"]["end_bl_max"], by_id["d_031027_slowturn_lin"]["diff_max"], "veto"),
        ("d_072652_slow_lin (30d/120s)", 0.0, by_id["d_072652_slowturn_lin"]["diff_med"], by_id["d_072652_slowturn_lin"]["end_bl_max"], by_id["d_072652_slowturn_lin"]["diff_max"], "veto"),
        ("e_031027_diag45_edge (e1..e5)", by_id["e_031027_diag45_edge"]["inj_bl_max"], by_id["e_031027_diag45_edge"]["diff_med"], by_id["e_031027_diag45_edge"]["end_bl_max"], by_id["e_031027_diag45_edge"]["diff_max"], "inj"),
    ]

    ax_b1 = fig.add_axes([0.678, 0.285, 0.292, 0.552], zorder=6)
    style_axes(ax_b1, "x")
    y_pos = np.arange(len(plot_rows))[::-1]

    for yv, (lbl, inj, med, end_bl, dmax, kind) in zip(y_pos, plot_rows):
        if kind == "inj":
            ax_b1.plot([med, inj], [yv, yv], color=TEXT_DIM, lw=1.4, zorder=4)
            ax_b1.scatter([inj], [yv], marker="D", s=34, facecolor="none", edgecolor=AMBER_BRIGHT, lw=1.4, zorder=6,
                          label="Uncorrected Injected Drift (max)" if yv == y_pos[1] else None)
            ax_b1.scatter([end_bl], [yv], marker="o", s=30, color=CYAN_BRIGHT, zorder=7,
                          label="Compensated End Body/Leg Err" if yv == y_pos[1] else None)
            ax_b1.scatter([med], [yv], marker="*", s=58, color=GREEN_BRIGHT, zorder=8,
                          label="Window Median Err (deg)" if yv == y_pos[1] else None)
            txt = f"{inj:.0f} -> {med:.1f}d"
            ax_b1.text(inj + 4.5, yv, txt, fontsize=6.9, color=TEXT_SUB, va="center", ha="left")
        else:
            ax_b1.plot([med, dmax], [yv, yv], color=TEAL_BRIGHT, lw=1.5, zorder=5)
            ax_b1.scatter([med], [yv], marker="*", s=58, color=GREEN_BRIGHT, zorder=8)
            ax_b1.scatter([dmax], [yv], marker="|", s=52, color=AMBER_BRIGHT, lw=1.6, zorder=7,
                          label="Control / Veto Window Max" if lbl.startswith("d_031027") else None)
            tag = f"med {med:.2f} | max {dmax:.2f}d"
            ax_b1.text(max(dmax, end_bl) + 4.5, yv, tag, fontsize=6.9, color=GREEN_BRIGHT if kind != "veto" else TEAL_BRIGHT, va="center", ha="left")

    ax_b1.set_yticks(y_pos)
    ax_b1.set_yticklabels([r[0] for r in plot_rows], fontsize=7.0, color=TEXT_SUB)
    ax_b1.set_xlim(-5.0, 255.0)
    ax_b1.set_ylim(-0.7, len(plot_rows) - 0.3)
    ax_b1.set_xlabel("Yaw Drift / Residual Error (deg)", fontsize=8.2, fontweight="bold")
    leg_b = ax_b1.legend(
        loc="lower right",
        fontsize=6.5,
        frameon=True,
        facecolor="#09111E",
        edgecolor=PANEL_BORDER,
        framealpha=0.92,
    )
    for txt in leg_b.get_texts():
        txt.set_color(TEXT_SUB)

    # Panel B2: 5-Group Summary Verification Card (all 26 runs)
    b2_box = FancyBboxPatch(
        (0.570, 0.068),
        0.400,
        0.165,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor=CARD_BG,
        edgecolor=PANEL_BORDER,
        linewidth=1.0,
        zorder=5,
    )
    bg_ax.add_patch(b2_box)
    bg_ax.text(0.580, 0.214, "All 26 Scenarios (5b1a5f32): 0 NaNs | maxStep <= 0.0501 deg | Stretch <= 0.000289 mm",
               fontsize=7.6, fontweight="bold", color=CYAN_BRIGHT, va="center", ha="left", zorder=10)
    summary_lines = [
        ("a_* Clean (6/6)", "0.00-0.31 deg med (sit/lie), a_230708 0.08/2.83/4.20 deg", GREEN_BRIGHT),
        ("b_* 3D PCB (10/10)", "b_pcb cos 0.84-0.98 | b_230708 1.42/4.30/6.97 | b_031027 201->12.9", CYAN_BRIGHT),
        ("c_* Walk->Sit (3/3)", "5.0 dpm walk -> sit leakage: c_032604 0.27 med, c_230708 0.05 med", TEAL_BRIGHT),
        ("d_* Slow Turn (4/4)", "STFT veto active: turn_120 med 0.00-0.58 deg, max <= 2.75 deg", AMBER_BRIGHT),
        ("e_* VR Edge (3/3)", "10s HMD outage ok | 2x45d Recenter invariant | Pause freeze | Schur", INDIGO_BRIGHT),
    ]
    for idx_l, (k_txt, v_txt, col) in enumerate(summary_lines):
        yy = 0.187 - idx_l * 0.026
        bg_ax.text(0.580, yy, k_txt, fontsize=7.1, fontweight="bold", color=col, va="center", ha="left", zorder=10)
        bg_ax.text(0.684, yy, v_txt, fontsize=6.9, color=TEXT_SUB, va="center", ha="left", zorder=10)

    return save_chart(fig, out_path)


# ---------------------------------------------------------------------------
# Dashboard 2: Real-Time 200 Hz Outlier Drilling & Live Bug Rescues
# ---------------------------------------------------------------------------

def render_viz2_bugs_and_latency(
    out_path: Path,
    ts24: dict[str, np.ndarray],
    lat_data: list[dict[str, Any]],
    catch_data: dict[str, Any],
) -> Path:
    """Render viz_bugs_and_latency.png."""
    fig, bg_ax = create_figure_shell(
        title="Real-Time 200 Hz Pose-Loop Latency & Live VR Forensic Bug Rescues",
        subtitle=(
            "Lock-Split Contention Eliminations, Staggered blk5, 50 Hz Skips (a39a73fc -> 5b1a5f32) "
            "& Live Capture Diagnoses"
        ),
        badges=[
            ("MAX STALL 68.5 -> 0.164 ms", GREEN_BRIGHT, GREEN_BG),
            ("0 / 400 FRAME HITCHES", TEAL_BRIGHT, "#0B2426"),
        ],
        footer_text=(
            "Sources: BenchE1 / IkHotPathBench / 50k Soaks (a39a73fc -> 5b1a5f32), "
            "234953 SIM_LIVE + ref.npz (1254-1288.5 s), and live catch records (020547, 120851)."
        ),
    )

    draw_panel_card(
        bg_ax,
        0.018,
        0.050,
        0.476,
        0.842,
        "A. 200 Hz Latency & Outlier Collapse (Log Scale)",
        badge="Budget: 5,000 us",
        badge_col=ROSE_BRIGHT,
        badge_bg=ROSE_BG,
    )
    draw_panel_card(
        bg_ax,
        0.506,
        0.050,
        0.476,
        0.842,
        "B. Live VR Catches & 234953 Stall Timeline",
        badge="HIP=0 vs CHEST=2",
        badge_col=AMBER_BRIGHT,
        badge_bg=AMBER_BG,
    )

    # Panel A: Log-scale horizontal dumbbell chart
    ax_a = fig.add_axes([0.168, 0.180, 0.314, 0.652], zorder=6)
    style_axes(ax_a, "x")
    ax_a.set_xscale("log")
    ax_a.axvspan(5000.0, 550000.0, color=ROSE_MAIN, alpha=0.11, lw=0)
    ax_a.axvline(5000.0, color=ROSE_BRIGHT, ls="--", lw=1.5, zorder=8)
    ax_a.text(7200.0, 6.2, "200 Hz Budget\n5,000 us (5 ms)", fontsize=7.2, fontweight="bold",
              color=ROSE_BRIGHT, ha="left", va="center",
              bbox=dict(boxstyle="round,pad=0.22", facecolor=ROSE_BG, edgecolor=ROSE_MAIN, lw=0.8), zorder=12)

    y_idx = np.arange(len(lat_data))[::-1]
    for yv, row in zip(y_idx, lat_data):
        bef = row["before_us"]
        aft = row["after_us"]
        if bef is not None:
            ax_a.plot([aft, bef], [yv, yv], color=TEXT_DIM, lw=1.8, zorder=4)
            ax_a.scatter([bef], [yv], marker="o", s=44, color=ROSE_BRIGHT, zorder=6,
                         label="BEFORE (a39a73fc / f6d456df)" if yv == y_idx[0] else None)
            ax_a.scatter([aft], [yv], marker="o", s=48, color=GREEN_BRIGHT, zorder=7,
                         label="AFTER (5b1a5f32)" if yv == y_idx[0] else None)
            if row["label"].startswith("LiveSwap"):
                ax_a.text(aft * 0.72, yv, f"{row['tag']}", fontsize=6.8, fontweight="bold",
                          color=GREEN_BRIGHT, va="center", ha="right", zorder=12)
            elif bef >= 200.0:
                ax_a.text(aft * 0.74, yv, f"{row['tag']}", fontsize=6.6, color=TEXT_SUB,
                          va="center", ha="right", zorder=12)
            else:
                ax_a.text(bef * 1.25, yv, f"{row['tag']}", fontsize=6.8, color=TEXT_SUB,
                          va="center", ha="left", zorder=12)
        else:
            ax_a.scatter([aft], [yv], marker="D", s=42, color=CYAN_BRIGHT, zorder=7,
                         label="NEW 50k Active-Reset Soak" if "Active" in row["label"] else None)
            ax_a.text(aft * 1.25, yv, f"{row['tag']}", fontsize=6.8, color=CYAN_BRIGHT, va="center", ha="left")

    ax_a.set_yticks(y_idx)
    ax_a.set_yticklabels([r["label"] for r in lat_data], fontsize=7.3, color=TEXT_SUB)
    ax_a.set_xlim(0.012, 520000.0)
    ax_a.set_ylim(-0.7, len(lat_data) - 0.1)
    ax_a.set_xticks([0.1, 1, 10, 100, 1000, 5000, 50000])
    ax_a.set_xticklabels(["0.1us", "1us", "10us", "100us", "1ms", "5ms", "50ms"], fontsize=7.4)
    ax_a.set_xlabel("Execution Time per Tick / Event (us, log scale)", fontsize=8.3, fontweight="bold")
    leg_a = ax_a.legend(
        loc="lower right",
        bbox_to_anchor=(0.988, 0.020),
        fontsize=6.3,
        frameon=True,
        facecolor="#09111E",
        edgecolor=PANEL_BORDER,
        framealpha=0.95,
    )
    for txt in leg_a.get_texts():
        txt.set_color(TEXT_SUB)

    # Bottom Allocation & Memory Callout Card inside Panel A
    alloc_box = FancyBboxPatch(
        (0.030, 0.066),
        0.452,
        0.066,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor=CARD_BG,
        edgecolor=PANEL_BORDER,
        linewidth=1.0,
        zorder=5,
    )
    bg_ax.add_patch(alloc_box)
    bg_ax.text(
        0.040,
        0.110,
        "Walk Alloc: IkHeadingManager 4,038 -> 3,382 B/tick | preUpdatePose 2,211 -> 1,554 B (-30%)",
        fontsize=7.2,
        fontweight="bold",
        color=CYAN_BRIGHT,
        va="center",
        ha="left",
        zorder=10,
    )
    bg_ax.text(
        0.040,
        0.084,
        "50k Soak Heap: +0.01 MB (base) / +0.00 MB (active-reset) | try/finally Freed: 13.3 + 12.3 MiB",
        fontsize=7.0,
        color=TEAL_BRIGHT,
        va="center",
        ha="left",
        zorder=10,
    )

    # Panel B1: Top Live VR Forensic Catches (3 crisp cards)
    catches = catch_data["cards"]
    cw = 0.144
    gap = 0.010
    cx0 = 0.518
    cy0 = 0.655
    ch = 0.180
    for idx_c, card in enumerate(catches):
        bx = cx0 + idx_c * (cw + gap)
        box = FancyBboxPatch(
            (bx, cy0),
            cw,
            ch,
            boxstyle="round,pad=0.002,rounding_size=0.008",
            facecolor=CARD_BG,
            edgecolor=card["accent"],
            linewidth=1.15,
            zorder=6,
        )
        bg_ax.add_patch(box)
        bg_ax.text(bx + 0.007, cy0 + ch - 0.022, card["title"], fontsize=8.0, fontweight="bold",
                   color=card["accent"], va="center", ha="left", zorder=10)
        bg_ax.text(bx + 0.007, cy0 + ch - 0.045, card["sub"], fontsize=6.7, color=TEXT_MUTED,
                   va="center", ha="left", zorder=10)
        bg_ax.text(bx + 0.007, cy0 + 0.086, f"BEFORE: {card['before']}", fontsize=7.6, fontweight="bold",
                   color=ROSE_BRIGHT, va="center", ha="left", zorder=10)
        bg_ax.text(bx + 0.007, cy0 + 0.056, f"AFTER : {card['after']}", fontsize=7.8, fontweight="bold",
                   color=GREEN_BRIGHT, va="center", ha="left", zorder=10)
        bg_ax.text(bx + 0.007, cy0 + 0.022, card["note"], fontsize=6.4, color=TEXT_SUB,
                   va="center", ha="left", zorder=10)

    # Panel B2: 234953 HIP=0 vs CHEST=2 Right-Leg Stall Timeline (1254..1288.5 s)
    t24 = ts24["t_s"]
    bg_ax.text(
        0.520,
        0.625,
        "234953 Right-Leg Stall Timeline (1254 - 1288.5 s): HIP=0 Gated on CHEST=2 chInfo < 180",
        fontsize=8.6,
        fontweight="bold",
        color=TEXT_MAIN,
        va="center",
        ha="left",
        zorder=10,
    )

    ax_b2t = fig.add_axes([0.556, 0.365, 0.412, 0.238], zorder=6)
    style_axes(ax_b2t, "both")
    ax_b2t.axvspan(1266.65, 1277.16, color=ROSE_MAIN, alpha=0.14, lw=0)
    ax_b2t.axvspan(1277.16, 1285.01, color=GREEN_MAIN, alpha=0.11, lw=0)
    ax_b2t.axvline(1277.16, color=GREEN_BRIGHT, ls="--", lw=1.2, zorder=8)
    ax_b2t.axvline(1285.01, color=CYAN_BRIGHT, ls=":", lw=1.3, zorder=8)

    # Break at reset 1285.01s
    r2_idx = int(np.searchsorted(t24, 1285.01))
    for sl in (slice(0, r2_idx), slice(r2_idx, len(t24))):
        svf_m = ts24["svf_rth"][sl]
        ax_b2t.plot(t24[sl], ts24["ref_yd_rth"][sl], color=TEXT_MAIN, ls="--", lw=1.35, alpha=0.8,
                    label="R_TH True Drift (+5.5 deg)" if sl.start == 0 else None)
        ax_b2t.step(t24[sl], np.where(ts24["ah_svfok"][sl] > 0.5, svf_m, np.nan), where="post",
                    color=CYAN_BRIGHT, lw=1.4, ls=":", label="SVF4 R_TH Obs (+7.9..9.0)" if sl.start == 0 else None)
        ax_b2t.step(t24[sl], ts24["tgt_rth"][sl], where="post", color=AMBER_BRIGHT, lw=1.5,
                    label="Fused Target tgt[R_TH]" if sl.start == 0 else None)
        ax_b2t.plot(t24[sl], ts24["app_rth"][sl], color=GREEN_BRIGHT, lw=2.2,
                    label="Applied Yaw app[R_TH]" if sl.start == 0 else None)
        ax_b2t.plot(t24[sl], ts24["app_rsh"][sl], color=TEAL_BRIGHT, lw=1.7,
                    label="Applied Yaw app[R_SH]" if sl.start == 0 else None)

    ax_b2t.set_xlim(1254.0, 1288.5)
    ax_b2t.set_ylim(-0.6, 11.4)
    ax_b2t.set_ylabel("Yaw (deg)", fontsize=8.2, fontweight="bold")
    ax_b2t.tick_params(labelbottom=False)
    ax_b2t.annotate(
        "Bug #1 drags tgt down\n(+9.04 -> +1.67 deg);\napp[R_TH] stalls @ +1.97",
        xy=(1270.4, 1.96),
        xytext=(1254.7, 7.6),
        fontsize=6.9,
        fontweight="bold",
        color=AMBER_BRIGHT,
        ha="left",
        va="top",
        arrowprops=dict(arrowstyle="->", color=AMBER_BRIGHT, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", facecolor=AMBER_BG, edgecolor=AMBER_MAIN, lw=0.8),
        zorder=14,
    )
    ax_b2t.text(1277.4, 11.0, "UNSTALL @ 1277.16 s\ntgt -> +7.96 deg", fontsize=6.7, fontweight="bold",
                color=GREEN_BRIGHT, va="top", ha="left")
    leg_b2 = ax_b2t.legend(
        loc="lower left",
        ncol=2,
        fontsize=6.3,
        frameon=True,
        facecolor="#09111E",
        edgecolor=PANEL_BORDER,
        framealpha=0.92,
        columnspacing=0.8,
        handlelength=1.5,
    )
    for txt in leg_b2.get_texts():
        txt.set_color(TEXT_SUB)

    # Bottom sub-axis: Node Info (HIP vs CHEST) against MIN_EDGE_INFO = 180
    ax_b2b = fig.add_axes([0.556, 0.105, 0.412, 0.238], zorder=6)
    style_axes(ax_b2b, "both")
    ax_b2b.axvspan(1266.65, 1277.16, color=ROSE_MAIN, alpha=0.14, lw=0)
    ax_b2b.axvspan(1277.16, 1285.01, color=GREEN_MAIN, alpha=0.11, lw=0)
    ax_b2b.axhline(180.0, color=ROSE_BRIGHT, ls="--", lw=1.25, zorder=7)
    ax_b2b.axvline(1277.16, color=GREEN_BRIGHT, ls="--", lw=1.2, zorder=8)
    ax_b2b.axvline(1285.01, color=CYAN_BRIGHT, ls=":", lw=1.3, zorder=8)

    ax_b2b.step(t24, ts24["info0"], where="post", color=CYAN_BRIGHT, lw=2.0,
                label="HIP nodeInfo[0] (298..509 >= 180)")
    ax_b2b.step(t24, ts24["info2"], where="post", color=ROSE_BRIGHT, lw=2.1,
                label="CHEST chInfo[2] (128.6..178.9 < 180!)")

    # Overlay R_FOOT live post_pos diff (cm) on twin right axis
    ax_rf = ax_b2b.twinx()
    ax_rf.plot(t24, ts24["rf_cm"], color=GOLD_MAIN, lw=1.15, alpha=0.65, label="Live R_FOOT diff (cm)")
    ax_rf.set_ylim(0.0, 9.0)
    ax_rf.set_ylabel("R_FOOT Diff (cm)", fontsize=7.6, color=GOLD_MAIN)
    ax_rf.tick_params(axis="y", colors=GOLD_MAIN, labelsize=7.2)
    ax_rf.spines["top"].set_visible(False)
    ax_rf.spines["left"].set_visible(False)
    ax_rf.spines["bottom"].set_visible(False)
    ax_rf.spines["right"].set_color(GOLD_MAIN)

    ax_b2b.set_xlim(1254.0, 1288.5)
    ax_b2b.set_ylim(0.0, 580.0)
    ax_b2b.set_xlabel("Recording Time (s)", fontsize=8.3, fontweight="bold")
    ax_b2b.set_ylabel("SVF4 Edge Info", fontsize=8.2, fontweight="bold")
    ax_b2b.text(1254.8, 195.0, "MIN_EDGE_INFO = 180.0", fontsize=7.0, fontweight="bold", color=ROSE_BRIGHT, va="bottom")
    ax_b2b.text(1285.3, 545.0, "Reset #2\n1285.0 s\n0.0 cm", fontsize=6.6, fontweight="bold", color=CYAN_BRIGHT, va="top", ha="left")
    ax_b2b.annotate(
        "chInfo=208.3 >= 180\n(HIP ev=1 restored)",
        xy=(1277.16, 208.3),
        xytext=(1268.2, 435.0),
        fontsize=6.8,
        fontweight="bold",
        color=GREEN_BRIGHT,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=GREEN_BRIGHT, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.2", facecolor=GREEN_BG, edgecolor=GREEN_MAIN, lw=0.8),
        zorder=14,
    )
    leg_i = ax_b2b.legend(
        loc="upper left",
        fontsize=6.6,
        frameon=True,
        facecolor="#09111E",
        edgecolor=PANEL_BORDER,
        framealpha=0.92,
    )
    for txt in leg_i.get_texts():
        txt.set_color(TEXT_SUB)

    return save_chart(fig, out_path)


# ---------------------------------------------------------------------------
# Dashboard 3: Track 2 Convergence-Limit Shift Curve & Unified Onboarding
# ---------------------------------------------------------------------------

def render_viz3_track2_onboarding_shift(
    out_path: Path,
    mc_curve: list[dict[str, Any]],
    clean_sw9: list[tuple[str, float, float | None, str]],
    t2_scores: dict[str, Any],
) -> Path:
    """Render viz_track2_onboarding_shift.png."""
    fig, bg_ax = create_figure_shell(
        title="Track 2: SessionShiftDetector Limit & Unified Onboarding",
        subtitle=(
            "Convergence-Limit Shift Curve (@ 16.0 deg, N=1,800 Straight-Walk-9) "
            "& First-Time / Everyday Auto-Mount Verification (5b1a5f32)"
        ),
        badges=[
            ("0 / 9 CLEAN WALK FPR", GREEN_BRIGHT, GREEN_BG),
            ("26 / 26 GREEN @ APPLY", CYAN_BRIGHT, "#0B2033"),
        ],
        footer_text=(
            "Sources: Spark Suite 5 Modules A/B/C (a39a73fc -> 5b1a5f32 EXACT_PARITY: True) "
            "& UX_ONBOARDING_RECOVERABILITY_STUDY.md (79/79 blind ID, anat_cold 5.81->3.51 cm)."
        ),
    )

    draw_panel_card(
        bg_ax,
        0.018,
        0.050,
        0.514,
        0.842,
        "A. SessionShiftDetector Limit (@ 16.0 deg Boundary)",
        badge="N = 1,800 Sweep",
        badge_col=CYAN_BRIGHT,
        badge_bg="#0B2033",
    )
    draw_panel_card(
        bg_ax,
        0.544,
        0.050,
        0.438,
        0.842,
        "B. Unified First-Time & Auto-Mount Scorecard",
        badge="EXACT_PARITY",
        badge_col=GREEN_BRIGHT,
        badge_bg=GREEN_BG,
    )

    # Panel A1: Rotational Convergence-Limit Curve
    ax_a1 = fig.add_axes([0.072, 0.455, 0.442, 0.378], zorder=6)
    style_axes(ax_a1, "both")
    ax_a1.axvspan(-0.8, 16.0, color=TEAL_BRIGHT, alpha=0.07, lw=0)
    ax_a1.axvspan(16.0, 26.5, color=AMBER_MAIN, alpha=0.07, lw=0)
    ax_a1.axvline(16.0, color=AMBER_BRIGHT, ls="--", lw=1.6, zorder=7)

    mags = np.array([0.0] + [r["mag"] for r in mc_curve])
    y_tor = np.array([0.0] + [r["single_torso_local_pct"] for r in mc_curve])
    y_loc = np.array([0.0] + [r["local_pct"] for r in mc_curve])
    y_all = np.array([0.0] + [r["overall_pct"] for r in mc_curve])

    ax_a1.plot(mags, y_tor, color=GREEN_BRIGHT, marker="o", ms=6.0, lw=2.5, zorder=9,
               label="single_torso local (54/mag -> 100.0% @ +-25d)")
    ax_a1.plot(mags, y_loc, color=CYAN_BRIGHT, marker="s", ms=5.2, lw=2.1, zorder=8,
               label="local all targets (180/mag -> 77.8% @ +-25d)")
    ax_a1.plot(mags, y_all, color=INDIGO_BRIGHT, marker="^", ms=5.2, lw=1.9, ls="-.", zorder=7,
               label="Overall local+yaw_reset (360/mag -> 67.2%)")

    # Direct clean point labels
    for x, yt, yl, ya in zip(mags[1:], y_tor[1:], y_loc[1:], y_all[1:]):
        if x == 5.0:
            ax_a1.text(x + 0.5, ya + 3.5, f"{ya:.1f}%", fontsize=6.9, color=INDIGO_BRIGHT, ha="left")
        elif x == 10.0:
            ax_a1.text(x - 0.3, yl + 3.5, f"{yl:.1f}%", fontsize=6.9, color=CYAN_BRIGHT, ha="right")
            ax_a1.text(x + 0.4, yt - 5.5, f"{yt:.1f}%", fontsize=6.9, color=GREEN_BRIGHT, ha="left")
        elif x == 15.0:
            ax_a1.text(x - 0.35, yt + 3.5, f"{yt:.1f}%", fontsize=7.1, fontweight="bold", color=GREEN_BRIGHT, ha="right")
            ax_a1.text(x - 0.45, yl + 1.5, f"{yl:.1f}%", fontsize=6.9, color=CYAN_BRIGHT, ha="right")
            ax_a1.text(x + 0.45, ya - 5.2, f"{ya:.1f}%", fontsize=6.9, color=INDIGO_BRIGHT, ha="left")
        elif x == 18.0:
            ax_a1.text(x + 0.4, yt + 2.2, f"{yt:.1f}%", fontsize=7.2, fontweight="bold", color=GREEN_BRIGHT, ha="left")
            ax_a1.text(x + 0.5, yl - 5.2, f"{yl:.1f}%", fontsize=6.9, color=CYAN_BRIGHT, ha="left")
        elif x == 25.0:
            ax_a1.text(x - 0.4, yt + 3.5, "100.0%", fontsize=7.5, fontweight="bold", color=GREEN_BRIGHT, ha="right")
            ax_a1.text(x - 0.4, yl + 3.2, f"{yl:.1f}%", fontsize=7.0, color=CYAN_BRIGHT, ha="right")
            ax_a1.text(x - 0.4, ya - 6.8, f"{ya:.1f}%", fontsize=6.9, color=INDIGO_BRIGHT, ha="right")

    ax_a1.text(
        15.3,
        82.0,
        "Optimal Boundary: 16.0 deg\n(WF_MAX_HMD_WY = 15.0 deg/s)",
        fontsize=7.1,
        fontweight="bold",
        color=AMBER_BRIGHT,
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=AMBER_BG, edgecolor=AMBER_MAIN, lw=0.85),
    )
    ax_a1.text(
        0.5,
        55.0,
        "Silent Recovery Zone (<16d)\nClean Walk: 0/9 (0.0% FPR)\nCoupled Trans +-3..10cm:\n0/48 (0.0% FPR, <=0.012d)",
        fontsize=7.0,
        color=TEAL_BRIGHT,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#082423", edgecolor=TEAL_BRIGHT, lw=0.8),
    )
    ax_a1.text(
        16.6,
        24.0,
        "Study Walk-Starts >=25d:\n94.4% catch (68/72)\nvs 0/48 local recovery",
        fontsize=6.9,
        color=TEXT_SUB,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_CANVAS, edgecolor=PANEL_BORDER, lw=0.8),
    )
    ax_a1.set_xlim(-0.8, 26.5)
    ax_a1.set_ylim(-4.0, 112.0)
    ax_a1.set_xticks([0, 5, 10, 15, 18, 25])
    ax_a1.set_xticklabels(["0", "+/-5", "+/-10", "+/-15", "+/-18", "+/-25"])
    ax_a1.set_xlabel("Injected Shift Magnitude (deg)", fontsize=8.3, fontweight="bold")
    ax_a1.set_ylabel("Shift Alert Catch Rate (%)", fontsize=8.3, fontweight="bold")
    leg_a1 = ax_a1.legend(
        loc="upper left",
        fontsize=6.7,
        frameon=True,
        facecolor="#09111E",
        edgecolor=PANEL_BORDER,
        framealpha=0.92,
    )
    for txt in leg_a1.get_texts():
        txt.set_color(TEXT_SUB)

    # Panel A2: Straight-Walk-9 Clean Baseline Margin (< 16.0 deg)
    ax_a2 = fig.add_axes([0.118, 0.095, 0.396, 0.285], zorder=6)
    style_axes(ax_a2, "x")
    ax_a2.axvline(16.0, color=ROSE_BRIGHT, ls="--", lw=1.5, zorder=8)
    ax_a2.axvspan(16.0, 18.2, color=ROSE_MAIN, alpha=0.10, lw=0)

    ys9 = np.arange(len(clean_sw9))[::-1]
    vals9 = [r[1] for r in clean_sw9]
    cols9 = [AMBER_BRIGHT if v > 13.0 else CYAN_BRIGHT for v in vals9]
    ax_a2.barh(ys9, vals9, height=0.62, color=cols9, alpha=0.88, edgecolor="none", zorder=5)
    for yv, (name, val, old_v, cue) in zip(ys9, clean_sw9):
        if old_v is not None:
            ax_a2.plot([val, old_v], [yv, yv], color=TEXT_MAIN, lw=1.4, zorder=7)
            ax_a2.scatter([old_v], [yv], marker="|", s=64, color=ROSE_BRIGHT, lw=1.6, zorder=8)
            ax_a2.text(old_v + 0.25, yv, f"{val:.2f}d (was {old_v:.2f} | +1.70d)",
                       fontsize=6.7, fontweight="bold", color=AMBER_BRIGHT, va="center", ha="left")
        else:
            ax_a2.text(val + 0.25, yv, f"{val:.2f}d ({cue})", fontsize=6.8, color=TEXT_SUB, va="center", ha="left")

    ax_a2.set_yticks(ys9)
    ax_a2.set_yticklabels([r[0] for r in clean_sw9], fontsize=7.2, color=TEXT_SUB)
    ax_a2.set_xlim(0.0, 24.5)
    ax_a2.set_xlabel("Clean Straight-Walk-9 Max Shift Score (deg) vs 16.0 deg Alert Gate", fontsize=8.0, fontweight="bold")
    ax_a2.text(16.25, 1.4, "16.0 deg\nGate", fontsize=7.1, fontweight="bold", color=ROSE_BRIGHT, va="center")

    # Panel B Top: 6 Glowing KPI Cards (2 rows x 3 cols)
    kpis = t2_scores["kpis"]
    kw = 0.132
    kh = 0.122
    kx0 = 0.558
    ky_top = 0.715
    ky_bot = 0.578
    for idx_k, kpi in enumerate(kpis):
        col_i = idx_k % 3
        row_i = idx_k // 3
        bx = kx0 + col_i * (kw + 0.009)
        by = ky_top if row_i == 0 else ky_bot
        box = FancyBboxPatch(
            (bx, by),
            kw,
            kh,
            boxstyle="round,pad=0.002,rounding_size=0.008",
            facecolor=CARD_BG,
            edgecolor=kpi["color"],
            linewidth=1.1,
            zorder=6,
        )
        bg_ax.add_patch(box)
        bg_ax.text(bx + 0.007, by + kh - 0.020, kpi["title"], fontsize=7.2, fontweight="bold",
                   color=TEXT_SUB, va="center", ha="left", zorder=10)
        bg_ax.text(bx + 0.007, by + 0.064, kpi["hero"], fontsize=11.0, fontweight="bold",
                   color=kpi["color"], va="center", ha="left", zorder=10)
        bg_ax.text(bx + 0.007, by + 0.026, kpi["detail"], fontsize=6.1, color=TEXT_MUTED,
                   va="center", ha="left", zorder=10)

    # Panel B Mid: Batch Swap & LiveSwapMonitor Recall Bars
    swap_rows = t2_scores["swap_bars"]
    ax_b1 = fig.add_axes([0.648, 0.295, 0.318, 0.245], zorder=6)
    style_axes(ax_b1, "x")
    ysw = np.arange(len(swap_rows))[::-1]
    vals_all = [r["all_pct"] for r in swap_rows]
    vals_hi = [r["snr15_pct"] for r in swap_rows]
    cols_sw = [r["color"] for r in swap_rows]

    ax_b1.barh(ysw, vals_all, height=0.56, color=cols_sw, alpha=0.88, zorder=5, label="All (Batch N=108 / Live N=54)")
    for yv, row in zip(ysw, swap_rows):
        if row["snr15_pct"] is not None and row["snr15_pct"] > row["all_pct"]:
            ax_b1.scatter([row["snr15_pct"]], [yv], marker="D", s=34, color=GREEN_BRIGHT, zorder=7,
                          label="SNR >= 15 Subset" if row["label"].startswith("Batch L_TH") else None)
        pad_x = 3.2 if row["snr15_pct"] is not None else 2.0
        ax_b1.text(max(row["all_pct"], row["snr15_pct"] or 0.0) + pad_x, yv, row["note"],
                   fontsize=6.5, color=TEXT_SUB, va="center", ha="left")

    ax_b1.set_yticks(ysw)
    ax_b1.set_yticklabels([r["label"] for r in swap_rows], fontsize=7.2, color=TEXT_SUB)
    ax_b1.set_xlim(0.0, 158.0)
    ax_b1.set_xticks([0, 25, 50, 75, 100])
    ax_b1.set_xlabel("Swap Detection Rate / Clean False-Positive Rate (%)", fontsize=7.9, fontweight="bold")
    leg_sw = ax_b1.legend(loc="upper right", fontsize=6.1, frameon=True, facecolor="#09111E", edgecolor=PANEL_BORDER)
    for txt in leg_sw.get_texts():
        txt.set_color(TEXT_SUB)

    # Panel B Bottom: Cold Prior Improvement & Immediate GREEN Comparison
    ax_b2 = fig.add_axes([0.648, 0.095, 0.318, 0.140], zorder=6)
    style_axes(ax_b2, "x")
    prior_rows = [
        ("Compact leg4 (cm)", 5.67, 3.53, "-37.7%"),
        ("Compact core6 (cm)", 5.81, 3.51, "-39.6%"),
    ]
    yp = np.arange(len(prior_rows))
    h_b = 0.34
    ax_b2.barh(yp + 0.19, [r[1] for r in prior_rows], height=h_b, color=SLATE_BAR, label="nominal_50 Cold Prior")
    ax_b2.barh(yp - 0.19, [r[2] for r in prior_rows], height=h_b, color=TEAL_BRIGHT, label="anat_cold Prior (5b1a5f32)")
    for yv, (_, v_old, v_new, pct) in zip(yp, prior_rows):
        ax_b2.text(v_old + 0.12, yv + 0.19, f"{v_old:.2f} cm", fontsize=6.9, color=TEXT_SUB, va="center")
        ax_b2.text(v_new + 0.12, yv - 0.19, f"{v_new:.2f} cm ({pct})", fontsize=6.9, fontweight="bold",
                   color=TEAL_BRIGHT, va="center")
    ax_b2.set_yticks(yp)
    ax_b2.set_yticklabels([r[0] for r in prior_rows], fontsize=7.2, color=TEXT_SUB)
    ax_b2.set_xlim(0.0, 9.6)
    ax_b2.set_xlabel("Compact Q1 Strap Prior Error (cm) | WarmStart GREEN: 0/18 Cold -> 17/18 Study, 26/26 Suite 5",
                     fontsize=7.0, fontweight="bold")
    leg_p = ax_b2.legend(loc="center right", fontsize=6.1, frameon=True, facecolor="#09111E", edgecolor=PANEL_BORDER)
    for txt in leg_p.get_texts():
        txt.set_color(TEXT_SUB)

    return save_chart(fig, out_path)


# ---------------------------------------------------------------------------
# Dashboard 4: 8.37-hr (22/22) Continuous Live-vs-Reference Spike Gate
# ---------------------------------------------------------------------------

def render_viz4_corpus_spike_gate(
    out_path: Path,
    spike_rows: list[dict[str, Any]],
    spike_summary: dict[str, Any],
) -> Path:
    """Render viz_corpus_spike_gate.png."""
    old_tot = spike_summary["old_total_anom"]
    new_tot = spike_summary["new_total_anom"]
    net_delta = new_tot - old_tot
    wall_s = spike_summary["new_wall_s"]
    max_str = spike_summary["new_max_stretch"]

    fig, bg_ax = create_figure_shell(
        title="8.37-hr (22 / 22) Continuous Live-vs-Reference Spike Gate",
        subtitle=(
            f"{spike_summary['total_frames']:,} High-Rate Frames | Pre-Merge alpha/v1 (f6d456df) "
            f"vs Track 1+2 Preview (5b1a5f32) | Zero NaNs, Zero IK Flips"
        ),
        badges=[
            (f"ANOM: {old_tot:,} -> {new_tot:,} ({net_delta:+d})", GREEN_BRIGHT, GREEN_BG),
            (f"STRETCH {max_str:.6f} mm", CYAN_BRIGHT, "#0B2033"),
        ],
        footer_text=(
            "Sources: Spark 22/22 Continuous Spike Gate (ref_algo_hash 22aad7e7f5c1). "
            "Same 4 unchanged E360 windows on 2026-11-28_060149 across all builds; a39a73fc reached 5,595 (-38)."
        ),
    )

    # Top KPI Strip (5 cards)
    kpi_strip = [
        ("Corpus Coverage", f"{spike_summary['total_frames']:,} frames", f"{spike_summary['total_hours']:.2f} hr (22 / 22 clips)", CYAN_BRIGHT),
        ("Total Anomaly Windows", f"{old_tot:,} -> {new_tot:,}", f"{net_delta:+d} net vs alpha/v1 (a39a: 5,595)", GREEN_BRIGHT),
        ("Safety Invariants", "0 / 0 / 0", "0 NaNs | 0 Unexpl. Flips | 0 Lockups", TEAL_BRIGHT),
        ("Max Bone Stretch", f"{max_str:.6f} mm", f"down from {spike_summary['old_max_stretch']:.6f} mm (ref ~ 0)", INDIGO_BRIGHT),
        ("Replay Throughput", f"{wall_s:.2f} s wall", f"~{spike_summary['total_frames'] / wall_s:,.0f} fps (-8% vs a39a 214.8s)", AMBER_BRIGHT),
    ]
    kw = 0.186
    gap = 0.0085
    for i, (kt, kv, ks, kc) in enumerate(kpi_strip):
        bx = 0.018 + i * (kw + gap)
        by = 0.808
        bh = 0.082
        box = FancyBboxPatch(
            (bx, by),
            kw,
            bh,
            boxstyle="round,pad=0.002,rounding_size=0.008",
            facecolor=PANEL_BG,
            edgecolor=kc,
            linewidth=1.1,
            zorder=5,
        )
        bg_ax.add_patch(box)
        bg_ax.text(bx + 0.008, by + bh - 0.018, kt, fontsize=7.5, color=TEXT_SUB, va="center", ha="left", zorder=10)
        bg_ax.text(bx + 0.008, by + 0.039, kv, fontsize=11.0, fontweight="bold", color=kc, va="center", ha="left", zorder=10)
        bg_ax.text(bx + 0.008, by + 0.014, ks, fontsize=6.6, color=TEXT_MUTED, va="center", ha="left", zorder=10)

    draw_panel_card(
        bg_ax,
        0.018,
        0.050,
        0.562,
        0.742,
        "A. Per-Recording Anomalies: f6d456df vs 5b1a5f32 (22 Clips)",
        badge="Sorted by Baseline Anom",
        badge_col=CYAN_BRIGHT,
        badge_bg="#0B2033",
    )
    draw_panel_card(
        bg_ax,
        0.592,
        0.050,
        0.390,
        0.742,
        "B. Error Parity & Overnight Trend",
        badge="48 Stock Flips | 4 E360",
        badge_col=AMBER_BRIGHT,
        badge_bg=AMBER_BG,
    )

    ordered = sorted(spike_rows, key=lambda r: (r["old_anom"], r["new_anom"]), reverse=True)
    y22 = np.arange(len(ordered))[::-1]

    # Panel A Left: Grouped horizontal bars
    ax_bars = fig.add_axes([0.118, 0.095, 0.315, 0.642], zorder=6)
    style_axes(ax_bars, "x")
    old_a = np.array([r["old_anom"] for r in ordered], dtype=np.float64)
    new_a = np.array([r["new_anom"] for r in ordered], dtype=np.float64)

    ax_bars.barh(y22 + 0.18, old_a, height=0.33, color=SLATE_BAR, alpha=0.88, label="alpha/v1 (f6d456df)")
    ax_bars.barh(y22 - 0.18, new_a, height=0.33, color=CYAN_BRIGHT, alpha=0.92, label="Preview (5b1a5f32)")
    for yv, ro, rn in zip(y22, old_a, new_a):
        mx = max(ro, rn)
        ax_bars.text(mx + 22.0, yv, f"{int(ro)}->{int(rn)}", fontsize=6.6, color=TEXT_SUB, va="center", ha="left")

    ax_bars.set_yticks(y22)
    ax_bars.set_yticklabels([r["short"] for r in ordered], fontsize=7.0, color=TEXT_SUB)
    ax_bars.set_xlim(0.0, 1950.0)
    ax_bars.set_ylim(-0.7, len(ordered) - 0.3)
    ax_bars.set_xlabel("Anomaly Windows (count)", fontsize=8.1, fontweight="bold")
    leg_ab = ax_bars.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="#09111E", edgecolor=PANEL_BORDER)
    for txt in leg_ab.get_texts():
        txt.set_color(TEXT_SUB)

    # Panel A Right: Aligned Delta Diverging Lollipop Column
    ax_del = fig.add_axes([0.450, 0.095, 0.118, 0.642], zorder=6)
    style_axes(ax_del, "x")
    ax_del.axvline(0.0, color=TEXT_MUTED, lw=1.0, ls="-", zorder=4)
    deltas = new_a - old_a
    for yv, dlt, r in zip(y22, deltas, ordered):
        col = GREEN_BRIGHT if dlt < 0 else (AMBER_BRIGHT if dlt > 0 else TEXT_DIM)
        if dlt != 0:
            ax_del.plot([0.0, dlt], [yv, yv], color=col, lw=2.0, zorder=6)
            ax_del.scatter([dlt], [yv], color=col, s=28, zorder=7)
        else:
            ax_del.scatter([0.0], [yv], color=TEXT_DIM, s=18, zorder=6)
        short = r["short"]
        if short == "24_032604":
            lbl = "-27 (a39:-37)"
        elif short == "25_025130":
            lbl = "-19 (a39:-20)"
        elif short == "25_031027":
            lbl = "-16 (-5.4d)"
        elif short == "26_231106":
            lbl = "-6 (-14.8d)"
        elif dlt == 0:
            lbl = "0"
        else:
            lbl = f"{int(dlt):+d}"
        if dlt <= 0:
            ax_del.text(2.2 if dlt == 0 else dlt - 1.5, yv, lbl, fontsize=6.4,
                        fontweight="bold" if dlt <= -6 else "normal",
                        color=col, va="center", ha="left" if dlt == 0 else "right")
        else:
            ax_del.text(dlt + 1.5, yv, lbl, fontsize=6.4, color=col, va="center", ha="left")

    ax_del.set_yticks(y22)
    ax_del.set_yticklabels([])
    ax_del.set_xlim(-72.0, 28.0)
    ax_del.set_ylim(-0.7, len(ordered) - 0.3)
    ax_del.set_xticks([-60, -40, -20, 0, 20])
    ax_del.set_xlabel("Delta Anom", fontsize=8.1, fontweight="bold")

    # Panel B1: Parity Scatter (Mean & Max Error deg)
    ax_b1 = fig.add_axes([0.648, 0.435, 0.318, 0.305], zorder=6)
    style_axes(ax_b1, "both")
    ax_b1.set_xscale("log")
    ax_b1.set_yscale("log")
    diag = np.array([1.2, 210.0])
    ax_b1.plot(diag, diag, color=TEXT_DIM, ls="--", lw=1.1, zorder=3, label="Parity y = x")

    old_m = np.array([r["old_mean"] for r in spike_rows])
    new_m = np.array([r["new_mean"] for r in spike_rows])
    old_x = np.array([r["old_max"] for r in spike_rows])
    new_x = np.array([r["new_max"] for r in spike_rows])

    ax_b1.scatter(old_m, new_m, marker="o", s=34, color=CYAN_BRIGHT, alpha=0.88, zorder=6, label="Mean Error (deg)")
    ax_b1.scatter(old_x, new_x, marker="D", s=34, color=AMBER_BRIGHT, alpha=0.88, zorder=7, label="Max Error (deg)")

    # Highlight notable shifts clearly without collisions
    by_s = {r["short"]: r for r in spike_rows}
    r2311 = by_s["26_231106"]
    ax_b1.annotate(
        "231106 max\n41.5->26.6 (-14.8d)",
        xy=(r2311["old_max"], r2311["new_max"]),
        xytext=(48.0, 14.5),
        fontsize=6.8,
        fontweight="bold",
        color=GREEN_BRIGHT,
        arrowprops=dict(arrowstyle="->", color=GREEN_BRIGHT, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.2", facecolor=GREEN_BG, edgecolor=GREEN_MAIN, lw=0.8),
        zorder=12,
    )
    r0310 = by_s["25_031027"]
    ax_b1.annotate(
        "031027 max\n28.0->22.6",
        xy=(r0310["old_max"], r0310["new_max"]),
        xytext=(55.0, 29.0),
        fontsize=6.7,
        color=TEAL_BRIGHT,
        arrowprops=dict(arrowstyle="->", color=TEAL_BRIGHT, lw=0.9),
        zorder=12,
    )
    r1036 = by_s["28_103616"]
    ax_b1.annotate(
        "103616 anat_cold\n(2/8 green) 8.1->8.9",
        xy=(r1036["old_mean"], r1036["new_mean"]),
        xytext=(2.0, 18.0),
        fontsize=6.6,
        color=AMBER_BRIGHT,
        arrowprops=dict(arrowstyle="->", color=AMBER_BRIGHT, lw=0.9),
        zorder=12,
    )

    ax_b1.set_xlim(1.2, 220.0)
    ax_b1.set_ylim(1.2, 220.0)
    ax_b1.set_xlabel("Baseline f6d456df Error (deg, log)", fontsize=8.0, fontweight="bold")
    ax_b1.set_ylabel("5b1a5f32 Error (deg, log)", fontsize=8.0, fontweight="bold")
    leg_b1 = ax_b1.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="#09111E", edgecolor=PANEL_BORDER)
    for txt in leg_b1.get_texts():
        txt.set_color(TEXT_SUB)

    # Panel B2: Overnight Build Anomaly Progression + Invariant Summary
    ax_b2 = fig.add_axes([0.648, 0.102, 0.318, 0.252], zorder=6)
    style_axes(ax_b2, "both")
    builds = ["f6d456df\n(alpha/v1)", "ec4699bb\n(merge1)", "c622946b\n(uMinimax)", "80036722\n(Schur)", "a39a73fc\n(tweak)", "5b1a5f32\n(final)"]
    totals = [old_tot, 5776, 5634, 5602, 5595, new_tot]
    xb = np.arange(len(builds))
    ax_b2.axhspan(5550, old_tot, color=GREEN_MAIN, alpha=0.08, lw=0)
    ax_b2.axhline(old_tot, color=SLATE_BAR, ls="--", lw=1.2, label="alpha/v1 Baseline (5,633)")
    ax_b2.plot(xb, totals, color=CYAN_BRIGHT, lw=2.2, marker="o", ms=5.5, zorder=7)
    ax_b2.scatter([4, 5], [5595, new_tot], color=GREEN_BRIGHT, s=56, zorder=9)
    for xi, tot in zip(xb, totals):
        dy = 16 if tot >= old_tot else -24
        col = ROSE_BRIGHT if tot > 5700 else (GREEN_BRIGHT if tot < old_tot else TEXT_SUB)
        ax_b2.text(xi, tot + dy, f"{tot:,}", fontsize=7.0, fontweight="bold" if tot != 5634 else "normal",
                   color=col, ha="center", va="center")
    ax_b2.set_xticks(xb)
    ax_b2.set_xticklabels(builds, fontsize=6.8, color=TEXT_SUB)
    ax_b2.set_xlim(-0.4, len(builds) - 0.6)
    ax_b2.set_ylim(5540, 5865)
    ax_b2.set_ylabel("Total Anom Windows", fontsize=7.9, fontweight="bold")
    ax_b2.text(
        0.98,
        0.91,
        f"Unexpl. Spikes: {spike_summary['unexplained_spikes']} (060149 E360)\nStock Flips: {spike_summary['stock_constraint_flips']} | NaN/Lockups: 0",
        transform=ax_b2.transAxes,
        fontsize=6.4,
        color=TEAL_BRIGHT,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#082423", edgecolor=TEAL_BRIGHT, lw=0.8),
    )

    return save_chart(fig, out_path)


# ---------------------------------------------------------------------------
# Embedded Verified Baseline Data (Fallback when CLI external files omitted)
# ---------------------------------------------------------------------------

DEFAULT_LATENCY_BENCHMARKS: list[dict[str, Any]] = [
    {"label": "LiveSwap Stall (Max)", "before_us": 68528.0, "after_us": 164.0, "tag": "68.5ms -> 0.164ms (417x, 0/400 >1ms)"},
    {"label": "LiveSwap Stall (Avg)", "before_us": 14328.0, "after_us": 5.0, "tag": "14.3ms -> 5us (2866x)"},
    {"label": "AH C3 preUpdatePose (Max)", "before_us": 479.0, "after_us": 294.0, "tag": "479 -> 294us (p99: 12.7 -> 5.3us)"},
    {"label": "SeatedDrift blk5 A1 (Max)", "before_us": 342.7, "after_us": 88.2, "tag": "342.7 -> 88.2us (staggered 9-IMU)"},
    {"label": "AutoHeading B4 Seated (Max)", "before_us": 339.9, "after_us": 53.5, "tag": "339.9 -> 53.5us (6.4x)"},
    {"label": "SeatedDrift blk5 A2 (Max)", "before_us": 251.8, "after_us": 45.1, "tag": "251.8 -> 45.1us (early STFT gate)"},
    {"label": "AutoHeading B2/B3 (Max)", "before_us": 248.8, "after_us": 32.4, "tag": "248.8/241.1 -> 32.4/30.2us (8.0x)"},
    {"label": "SeatedDrift blk5 A1 (Avg)", "before_us": 235.2, "after_us": 20.7, "tag": "235.2 -> 20.7us (11.3x, 0 B/tick)"},
    {"label": "50k Active-Reset Soak (Avg)", "before_us": None, "after_us": 25.91, "tag": "25.91us avg (p99 45.2us, +0.00 MB)"},
    {"label": "50k Baseline Soak (Avg)", "before_us": 21.529, "after_us": 21.518, "tag": "21.529 -> 21.518us (0.43% budget)"},
    {"label": "OnlineMount 50Hz-Skip (Avg)", "before_us": 0.571, "after_us": 0.101, "tag": "0.571 -> 0.101us (592 -> 0.0 B)"},
    {"label": "SessionShift 50Hz-Skip (Avg)", "before_us": 0.327, "after_us": 0.080, "tag": "0.327 -> 0.080us (256 -> 0.0 B)"},
]

DEFAULT_CATCHES: dict[str, Any] = {
    "cards": [
        {
            "title": "020547 Post-Ski-Pose",
            "sub": "rec_2026-11-25_020547",
            "before": "-11.05 deg",
            "after": "-0.22 deg",
            "note": "uMinimax parity: max 22.3 -> 13.9d",
            "accent": CYAN_BRIGHT,
        },
        {
            "title": "120851 Re-Mount",
            "sub": "rec_2026-11-28_120851",
            "before": "-6.05 deg",
            "after": "-0.84 / -2.70 deg",
            "note": "rc=1 snap +42->0.42d | 11 HIP drops",
            "accent": TEAL_BRIGHT,
        },
        {
            "title": "234953 Right-Leg Stall",
            "sub": "t=1272.0s -> Reset #2",
            "before": "+4.2 cm (+1.9k)",
            "after": "0.0 / 0.0 cm",
            "note": "Zero strap slip; chInfo>=180 unstalls",
            "accent": AMBER_BRIGHT,
        },
    ]
}

DEFAULT_CLEAN_SW9: list[tuple[str, float, float | None, str]] = [
    ("075537", 14.30, 15.07, "loc_hinge"),
    ("060149", 11.94, None, "yr_hinge"),
    ("105837", 9.92, None, "yr_hinge"),
    ("031059_str1", 9.33, None, "yr_hinge"),
    ("074153", 7.44, None, "inter_tor"),
    ("120851_walk", 6.61, None, "inter_tor"),
    ("034031", 6.23, None, "yr_hinge"),
    ("231106", 6.16, None, "loc_hinge"),
    ("103616_walk", 2.98, None, "yr_hinge"),
]

DEFAULT_TRACK2_SCORES: dict[str, Any] = {
    "kpis": [
        {"title": "Blind Auto-ID", "hero": "79/79 | 84/84", "detail": "100% Study (79/79)\n84/84 tier, 83/84 role S5", "color": GREEN_BRIGHT},
        {"title": "Auto-Mount @ Apply", "hero": "26 / 26 GREEN", "detail": "8/8, 6/6, 5/5 verifying\nEXACT_PARITY on 5b1a5f32", "color": CYAN_BRIGHT},
        {"title": "LiveSwapMonitor", "hero": "45/45 | 0/9 FP", "detail": "100% swap detection\n0.0% clean FP (N=54)", "color": TEAL_BRIGHT},
        {"title": "103616 p_hand Arm", "hero": "1.33 deg", "detail": "Identical 1.33 deg error\non ctrl & noisy HT jumps", "color": INDIGO_BRIGHT},
        {"title": "anat_cold Prior", "hero": "5.81 -> 3.51 cm", "detail": "-39.6% Compact Q1 core6\n(leg4: 5.67 -> 3.53 cm)", "color": AMBER_BRIGHT},
        {"title": "Stretch & Floor", "hero": "0.000 mm", "detail": "<=0.000164 mm E2E\nyFloorM 0.0000 cm (sv3=11.5)", "color": GREEN_BRIGHT},
    ],
    "swap_bars": [
        {"label": "Clean Control (FP)", "all_pct": 0.0, "snr15_pct": None, "note": "0.0% FP (Batch 0/18, Live 0/9)", "color": GREEN_BRIGHT},
        {"label": "LiveSwap All 5 Pairs", "all_pct": 100.0, "snr15_pct": None, "note": "45/45 (100.0%, N=54)", "color": TEAL_BRIGHT},
        {"label": "Batch HIP<->CHEST", "all_pct": 100.0, "snr15_pct": None, "note": "18/18 (100.0%)", "color": CYAN_BRIGHT},
        {"label": "Batch L_TH<->R_TH", "all_pct": 94.4, "snr15_pct": 100.0, "note": "17/18 (12/12 = 100% SNR>=15)", "color": CYAN_BRIGHT},
        {"label": "Batch L_SH<->R_SH", "all_pct": 94.4, "snr15_pct": 100.0, "note": "17/18 (12/12 = 100% SNR>=15)", "color": CYAN_BRIGHT},
        {"label": "Batch WA<->CH", "all_pct": 77.8, "snr15_pct": 91.7, "note": "14/18 (11/12 = 91.7% SNR>=15)", "color": INDIGO_BRIGHT},
        {"label": "Batch L_UA<->R_UA", "all_pct": 77.8, "snr15_pct": 91.7, "note": "14/18 (11/12 = 91.7% SNR>=15)", "color": INDIGO_BRIGHT},
    ],
}

DEFAULT_BUNDLE_JSON = (
    '{"ts232252":[[0.0,0,0,0,0,-2.56,-34.93,12.62,-0.2,-30.1,11.2,0.0,0.0,2.46,6.72,-1.28,-8.0],[10.14,0,0,0,1,-2.5'
    '6,-34.95,12.48,-0.2,-30.1,11.2,0.0,0.0,2.45,5.92,-0.81,-6.73],[20.27,0,0,0,1,-2.54,-34.96,12.4,-0.2,-30.1,11.2'
    ',0.0,0.0,-0.28,4.6,-1.14,-5.74],[31.12,0,1,0,0,-2.41,-35.0,12.38,-0.2,-29.73,14.49,0.0,0.0,-0.43,4.97,2.14,-2.'
    '83],[41.17,0,1,1,0,-2.29,-35.03,12.15,-0.2,-29.79,12.25,0.0,0.0,-0.67,4.83,0.04,-4.79],[51.2,0,0,1,0,-2.13,-35'
    '.02,11.39,-0.2,-29.82,12.14,0.0,0.0,-0.71,4.9,0.77,-4.13],[61.24,0,0,1,0,-0.92,-33.9,12.74,-0.2,-30.03,11.12,0'
    '.0,0.0,-1.92,3.57,-1.59,-5.16],[66.25,0,0,1,0,-0.68,-33.64,13.13,-0.2,-30.03,11.12,0.0,0.0,-2.16,3.31,-1.99,-5'
    '.3],[76.29,0,1,1,0,-0.62,-33.47,13.6,-0.2,-32.34,10.54,0.0,0.0,-2.23,0.83,-3.03,-3.86],[86.32,0,1,1,0,-0.49,-3'
    '3.13,14.39,-0.2,-32.95,10.5,0.0,0.0,-2.35,-0.11,-3.87,-3.76],[91.34,0,0,1,0,-0.48,-33.07,14.46,-0.2,-32.95,10.'
    '5,0.0,0.0,-2.36,-0.17,-3.93,-3.76],[101.36,0,0,0,1,-0.67,-33.69,14.69,-0.08,-32.95,10.5,0.0,0.0,-2.04,0.44,-4.'
    '16,-4.61],[111.38,0,0,0,1,-0.92,-34.6,15.13,0.09,-32.95,10.5,0.0,0.0,-1.63,1.34,-4.64,-5.98],[121.41,0,0,0,1,-'
    '1.17,-35.51,15.56,0.09,-32.95,10.5,0.0,0.0,-1.37,2.26,-5.03,-7.29],[131.45,0,0,0,1,-1.26,-35.94,15.46,0.09,-32'
    '.95,10.5,0.0,0.0,-1.3,2.68,-4.97,-7.65],[141.48,0,1,0,0,-1.3,-36.25,15.46,0.09,-31.77,12.3,0.0,0.0,-1.25,4.18,'
    '-3.14,-7.31],[151.51,0,1,0,0,-1.4,-36.9,15.55,0.09,-30.72,13.7,0.0,0.0,-1.16,5.88,-1.83,-7.7],[161.54,0,0,0,0,'
    '-1.46,-37.32,15.61,0.09,-30.61,13.87,0.0,0.0,-1.1,6.41,-1.71,-8.11],[171.57,0,0,0,0,-1.55,-37.97,15.7,0.09,-30'
    '.61,13.87,0.0,0.0,-1.0,7.06,-1.79,-8.84],[181.61,0,0,0,0,-1.64,-38.62,15.78,0.09,-30.61,13.87,0.0,0.0,-0.91,7.'
    '71,-1.88,-9.59],[191.64,0,0,0,0,-1.73,-39.27,15.87,0.09,-30.61,13.87,0.0,0.0,-0.82,8.36,-1.97,-10.33],[201.67,'
    '0,0,0,0,-1.92,-39.77,15.95,0.09,-30.61,13.87,0.0,0.0,-0.61,8.99,-1.85,-10.84],[211.81,0,0,1,0,-2.13,-40.33,15.'
    '99,0.09,-30.67,13.87,-0.06,0.0,-0.42,9.19,-1.44,-10.63],[218.65,0,0,1,0,-2.52,-40.95,16.04,0.09,-30.67,13.87,-'
    '0.06,0.0,-0.03,9.93,-1.74,-11.66],[218.91,0,0,1,0,-2.54,-40.97,16.04,0.09,-30.67,13.87,-0.06,0.0,0.0,9.99,-1.7'
    '2,-11.72],[219.16,0,0,1,0,-2.55,-40.99,16.04,0.09,-30.67,13.87,-0.06,0.0,0.0,9.97,-1.75,-11.72],[229.26,0,0,0,'
    '1,-3.05,-41.76,16.14,0.09,-30.88,13.87,-0.27,0.0,0.66,10.72,-1.88,-12.6],[240.12,0,1,1,0,-2.38,-42.1,16.44,0.0'
    '6,-32.27,15.32,-0.33,0.0,-0.2,9.51,-1.1,-10.61],[250.15,0,0,0,1,-2.01,-42.39,16.48,0.0,-34.25,17.42,-0.41,0.0,'
    '-0.63,7.84,0.97,-6.87],[260.19,0,0,0,1,-2.0,-42.73,16.77,0.0,-34.59,17.42,-0.75,0.0,-0.63,7.84,0.68,-7.16],[27'
    '0.22,0,0,0,1,-2.0,-43.06,17.06,0.0,-34.93,17.42,-1.09,0.0,-0.64,7.82,0.37,-7.45],[280.25,0,0,0,1,-2.0,-43.4,17'
    '.36,0.0,-35.27,17.42,-1.43,0.0,-0.66,7.81,0.09,-7.72],[290.29,0,0,0,1,-1.99,-43.74,17.65,0.0,-35.64,17.42,-1.8'
    ',0.0,-0.66,7.76,-0.21,-7.97],[300.33,0,0,0,1,-1.98,-44.07,17.94,-0.0,-36.03,17.42,-2.19,0.0,-0.66,7.73,-0.5,-8'
    '.23],[310.37,0,0,0,1,-1.98,-44.41,18.24,-0.0,-36.43,17.42,-2.59,0.0,-0.65,7.69,-0.8,-8.49],[320.4,0,0,0,1,-1.9'
    '7,-44.74,18.53,-0.0,-36.83,17.42,-2.98,0.0,-0.67,7.62,-1.08,-8.7],[330.43,0,0,0,1,-1.97,-45.08,18.82,-0.0,-37.'
    '22,17.42,-3.38,0.0,-0.67,7.56,-1.38,-8.94],[340.46,0,0,0,1,-1.96,-45.42,19.12,-0.0,-37.61,17.42,-3.77,0.0,-0.6'
    '8,7.5,-1.67,-9.17],[350.49,0,0,0,1,-1.96,-45.75,19.41,-0.0,-38.01,17.42,-4.17,0.0,-0.68,7.45,-1.96,-9.41],[360'
    '.52,0,0,0,1,-1.95,-46.09,19.7,-0.01,-38.4,17.42,-4.56,0.0,-0.69,7.38,-2.25,-9.63],[370.56,0,0,0,1,-1.95,-46.42'
    ',20.0,-0.01,-38.79,17.42,-4.95,0.0,-0.71,7.33,-2.55,-9.88],[380.59,0,0,0,1,-2.0,-46.63,20.21,-0.02,-39.17,17.4'
    '2,-5.33,0.0,-0.24,7.16,-2.43,-9.58],[385.6,0,0,0,1,-2.11,-46.65,20.15,-0.02,-39.37,17.42,-5.52,0.0,-0.02,8.11,'
    '-2.06,-10.18],[395.63,0,1,1,0,-2.07,-46.75,20.24,-0.02,-40.81,17.55,-5.65,0.0,-0.65,5.62,-2.74,-8.36],[405.65,'
    '0,1,1,0,-1.86,-47.18,20.84,-1.59,-42.72,17.47,-5.65,0.0,-2.37,4.17,-3.35,-7.51],[415.68,0,0,1,0,-1.65,-47.63,2'
    '1.47,-1.68,-43.11,17.71,-5.65,0.0,-2.67,4.22,-3.74,-7.96],[425.71,0,0,1,0,-1.43,-48.08,22.1,-1.68,-43.11,17.71'
    ',-5.65,0.0,-2.89,4.67,-4.37,-9.04],[435.74,0,0,1,0,-1.32,-48.3,22.49,-1.68,-43.11,17.71,-5.65,0.0,-2.99,4.9,-4'
    '.76,-9.65],[445.77,0,0,1,0,-1.11,-48.76,23.45,-1.68,-43.11,17.71,-5.65,0.0,-3.21,5.35,-5.72,-11.06],[450.78,0,'
    '0,1,0,-1.0,-48.98,23.93,-1.68,-43.11,17.71,-5.65,0.0,-3.32,5.58,-6.2,-11.78],[460.82,0,0,0,0,-0.79,-49.43,24.8'
    '9,-1.68,-43.11,17.71,-5.65,0.0,-3.53,6.03,-7.15,-13.18],[470.86,0,0,1,0,-0.64,-49.74,25.49,-1.68,-43.11,17.71,'
    '-5.65,0.0,-3.68,6.33,-7.76,-14.09],[479.89,0,0,1,0,-0.53,-49.98,25.01,-1.68,-43.11,17.71,-5.65,0.0,-3.79,6.57,'
    '-7.28,-13.84],[489.92,0,0,1,0,-0.33,-50.39,24.16,-1.68,-43.11,17.71,-5.65,0.0,-4.0,6.93,-6.48,-13.42],[499.96,'
    '0,0,1,0,-0.17,-50.72,23.46,-1.68,-43.11,17.71,-5.65,0.0,-4.15,7.32,-5.73,-13.04],[509.98,0,0,1,0,-0.23,-50.99,'
    '23.57,-1.68,-43.11,17.71,-5.65,0.0,-4.03,7.7,-5.77,-13.46],[520.0,0,0,1,0,-0.36,-51.46,23.77,-1.68,-43.11,17.7'
    '1,-5.65,0.0,-3.84,8.2,-5.95,-14.14],[528.03,0,0,1,0,-0.47,-51.85,23.79,-1.68,-43.11,17.71,-5.65,0.0,-3.87,8.41'
    ',-6.08,-14.48],[538.05,0,1,1,0,-0.66,-52.53,23.39,-1.68,-45.0,22.24,-5.65,0.0,-3.65,7.23,-1.13,-8.36],[548.09,'
    '0,0,1,0,-0.87,-53.26,22.96,-1.68,-45.19,22.96,-5.65,0.0,-3.42,7.84,0.04,-7.8],[558.14,0,0,0,1,-1.04,-53.66,22.'
    '74,-1.69,-45.24,22.96,-5.7,0.0,-3.29,8.12,0.25,-7.87],[568.29,0,0,0,1,-1.13,-54.03,23.05,-1.78,-45.66,22.96,-6'
    '.11,0.0,-3.17,8.32,0.0,-8.32],[578.42,0,0,0,1,-1.21,-54.39,23.35,-1.86,-46.09,22.96,-6.54,0.0,-3.29,8.0,-0.36,'
    '-8.36],[588.56,0,0,0,1,-1.3,-54.75,23.66,-1.92,-46.49,22.96,-6.95,0.0,-3.26,7.96,-0.67,-8.62],[598.69,0,0,0,1,'
    '-1.38,-55.12,23.96,-1.96,-46.9,22.96,-7.36,0.0,-3.21,7.92,-0.97,-8.89],[608.83,0,0,0,1,-1.47,-55.48,24.27,-2.0'
    ',-47.3,22.96,-7.76,0.0,-3.16,7.89,-1.24,-9.14],[618.95,0,0,0,1,-1.55,-55.84,24.57,-2.06,-47.71,22.96,-8.16,0.0'
    ',-3.15,7.84,-1.58,-9.43],[629.09,0,0,0,1,-1.64,-56.2,24.88,-2.11,-48.11,22.96,-8.56,0.0,-3.12,7.79,-1.89,-9.67'
    '],[639.16,0,0,0,1,-1.67,-56.17,25.02,-2.12,-48.48,22.96,-8.94,0.0,-3.09,7.39,-2.03,-9.42],[641.17,0,1,1,0,-1.4'
    '6,-56.27,25.16,-2.12,-48.55,22.96,-9.01,0.0,-3.29,7.42,-2.17,-9.59],[651.2,0,1,1,0,0.11,-57.03,26.25,-2.12,-50'
    '.62,25.96,-9.01,0.0,-4.87,6.11,-0.27,-6.38],[661.24,0,1,1,0,-0.0,-57.39,26.34,-2.12,-52.42,26.5,-9.01,0.0,-4.7'
    ',4.72,0.27,-4.45],[671.26,0,1,1,0,-0.56,-57.97,26.23,-1.39,-53.47,25.73,-9.01,0.0,-3.52,4.15,-0.57,-4.72],[681'
    '.3,0,1,1,0,-1.13,-58.64,26.18,-1.14,-54.46,25.36,-9.01,0.0,-2.65,3.88,-0.79,-4.67],[691.34,0,1,1,0,-0.66,-59.5'
    '4,26.37,-0.6,-55.69,25.51,-9.01,0.0,-2.58,3.54,-0.82,-4.37],[701.37,0,0,1,0,-0.51,-59.84,26.38,-0.6,-55.53,25.'
    '69,-9.01,0.0,-2.83,4.0,-0.73,-4.74],[711.4,0,0,1,0,-0.46,-60.18,26.0,-0.6,-55.55,26.2,-9.01,0.0,-2.78,4.33,0.2'
    '2,-4.11],[721.44,0,1,1,0,-0.81,-60.48,27.35,-0.6,-55.8,27.78,-9.01,0.0,-2.42,4.43,0.48,-3.95],[731.47,0,1,1,0,'
    '-1.09,-60.99,28.02,-0.28,-59.07,26.67,-9.01,0.0,-1.83,1.62,-1.32,-2.94],[741.51,0,1,1,0,-1.2,-61.2,27.88,-0.09'
    ',-60.15,26.43,-9.01,0.0,-1.46,0.73,-1.44,-2.16],[751.53,0,1,1,0,-1.41,-61.54,27.46,0.0,-60.28,26.78,-9.01,0.0,'
    '-1.35,0.87,-0.65,-1.52],[761.56,0,1,1,0,-1.18,-62.09,27.89,0.0,-60.36,27.16,-9.01,0.0,-1.46,1.43,-0.71,-2.14],'
    '[771.59,0,1,1,0,-0.18,-61.98,27.71,0.0,-61.45,27.34,-9.01,0.0,-2.51,0.12,-0.42,-0.54],[781.61,0,1,1,0,0.18,-62'
    '.08,27.87,0.0,-61.49,27.26,-9.01,0.0,-2.82,0.29,-0.58,-0.88],[791.64,0,1,1,0,0.37,-62.25,28.43,0.0,-61.72,27.7'
    '4,-9.01,0.0,-3.01,0.24,-0.67,-0.9],[801.67,0,1,1,0,0.07,-62.66,28.97,0.0,-60.9,28.99,-9.01,0.0,-2.71,1.45,0.05'
    ',-1.41],[811.7,0,1,1,0,-0.26,-63.06,29.42,0.0,-60.93,30.74,-9.01,0.0,-2.38,1.83,1.35,-0.48],[821.73,0,1,1,0,-0'
    '.36,-63.55,29.58,0.0,-60.75,30.86,-9.01,0.0,-2.28,2.5,1.31,-1.19],[831.76,0,1,1,0,-0.22,-63.88,30.17,0.0,-61.5'
    '9,30.93,-9.01,0.0,-2.49,1.92,0.71,-1.21],[841.8,0,1,1,0,-0.02,-64.21,30.43,0.42,-61.74,31.17,-9.01,0.0,-2.3,2.'
    '13,0.63,-1.49],[851.82,0,1,1,0,0.59,-65.04,30.25,0.48,-61.98,31.12,-9.01,0.0,-2.75,2.76,0.9,-1.86],[861.85,0,1'
    ',0,0,0.6,-65.41,30.25,0.48,-61.63,31.33,-9.01,0.0,-2.78,3.53,1.1,-2.43],[871.87,0,1,1,0,0.61,-65.77,30.55,0.48'
    ',-62.02,30.58,-9.01,0.0,-2.77,3.46,0.05,-3.41],[881.9,0,1,1,0,0.89,-66.01,30.5,0.15,-64.72,29.15,-9.01,0.0,-3.'
    '29,1.02,-1.28,-2.3],[891.93,0,1,1,0,1.09,-66.21,30.39,0.0,-66.14,28.64,-9.01,0.0,-3.73,-0.22,-1.72,-1.5],[901.'
    '96,0,1,0,0,1.09,-66.68,29.92,0.0,-66.58,28.83,-9.01,0.0,-3.73,-0.2,-1.07,-0.86],[912.0,0,1,0,0,0.99,-66.76,29.'
    '33,0.0,-66.75,28.78,-9.01,0.0,-3.63,-0.29,-0.53,-0.23],[922.03,0,0,0,0,1.09,-67.48,29.6,0.0,-66.86,28.64,-9.01'
    ',0.0,-3.73,0.32,-0.94,-1.26],[932.05,0,0,0,0,1.19,-68.21,29.87,0.0,-66.86,28.64,-9.01,0.0,-3.83,1.05,-1.21,-2.'
    '26],[942.08,0,0,0,0,1.3,-68.95,30.14,0.0,-66.86,28.64,-9.01,0.0,-3.94,1.78,-1.47,-3.26],[952.11,0,0,0,0,1.4,-6'
    '9.69,30.42,0.0,-66.86,28.64,-9.01,0.0,-4.04,2.52,-1.75,-4.27],[962.13,0,0,0,0,1.5,-70.42,30.69,0.0,-66.86,28.6'
    '4,-9.01,0.0,-4.15,3.25,-2.03,-5.28],[972.16,0,0,1,0,1.58,-71.02,30.91,0.0,-66.86,28.64,-9.01,0.0,-4.22,3.85,-2'
    '.25,-6.1],[982.19,0,0,1,0,1.64,-71.17,31.1,0.0,-66.86,28.64,-9.01,0.0,-4.29,3.96,-2.48,-6.44],[992.22,0,0,1,0,'
    '1.61,-71.32,31.32,0.0,-66.86,28.64,-9.01,0.0,-4.25,4.15,-2.66,-6.81],[1002.25,0,0,0,0,1.53,-71.82,32.06,0.0,-6'
    '6.86,28.64,-9.01,0.0,-4.17,4.66,-3.4,-8.06],[1012.29,0,0,1,0,1.45,-72.37,32.88,0.0,-66.86,28.64,-9.01,0.0,-4.0'
    '9,5.21,-4.21,-9.42],[1020.31,0,0,1,0,1.42,-72.54,33.13,0.0,-66.86,28.64,-9.01,0.0,-4.06,5.38,-4.47,-9.84],[103'
    '0.34,0,0,1,0,1.43,-72.71,33.25,0.0,-66.86,28.64,-9.01,0.0,-4.07,5.55,-4.59,-10.14],[1040.37,0,1,0,0,1.51,-72.9'
    '2,33.48,0.0,-67.53,30.34,-9.01,0.0,-4.18,5.07,-3.14,-8.21],[1050.41,0,1,0,0,1.53,-73.06,33.5,0.0,-69.44,32.15,'
    '-9.01,0.0,-4.21,3.31,-1.34,-4.66],[1060.44,0,1,1,0,1.6,-73.08,33.7,0.0,-71.51,31.96,-9.01,0.0,-4.24,1.27,-1.71'
    ',-2.97],[1070.52,0,1,1,0,1.6,-73.08,33.67,0.0,-71.78,31.85,-9.01,0.0,-4.24,1.0,-1.8,-2.8],[1073.56,0,1,1,0,1.6'
    ',-73.08,33.67,0.0,-71.98,31.87,-9.01,0.0,-4.24,0.8,-1.77,-2.58],[1073.82,0,1,1,0,1.6,-73.08,33.67,0.0,-72.0,31'
    '.88,-9.01,0.0,-4.23,0.78,-1.78,-2.56],[1074.07,0,1,1,0,1.6,-73.08,33.67,0.0,-72.02,31.88,-9.01,0.0,-4.23,0.79,'
    '-1.78,-2.57],[1074.32,0,1,1,0,1.6,-73.08,33.67,0.0,-72.05,31.89,-9.01,0.0,-4.24,0.74,-1.75,-2.49],[1074.57,0,1'
    ',1,0,1.6,-73.08,33.67,0.0,-72.07,31.9,-9.01,0.0,-4.24,0.71,-1.75,-2.46],[1074.83,0,1,1,0,1.6,-73.08,33.67,0.0,'
    '-72.09,31.9,-9.01,0.0,-4.24,0.69,-1.75,-2.44],[1075.08,0,1,1,0,1.6,-73.08,33.67,0.0,-72.11,31.91,-9.01,0.0,-4.'
    '24,0.68,-12.17,-12.85],[1075.33,0,1,1,0,1.6,-73.08,33.67,0.0,-72.12,31.91,-9.01,0.0,-4.24,0.66,-11.84,-12.49],'
    '[1075.59,0,1,1,0,1.6,-73.08,33.67,0.0,-72.13,31.95,-9.01,0.0,-4.24,0.65,-11.38,-12.03],[1075.84,1,0,0,0,-0.11,'
    '0.0,-0.09,0.0,0.0,0.0,0.0,0.0,-2.53,-0.3,0.12,0.42],[1076.09,1,0,0,0,-0.12,0.0,-0.1,0.0,0.0,0.0,0.0,0.0,-2.52,'
    '-0.3,0.13,0.43],[1076.35,1,0,0,0,-0.14,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,-2.49,-0.3,0.16,0.46],[1076.6,1,0,0,0,-0.'
    '17,0.0,-0.15,0.0,0.0,0.0,0.0,0.0,-2.47,-0.3,0.18,0.48],[1076.85,1,0,0,0,-0.2,0.0,-0.17,0.0,0.0,0.0,0.0,0.0,-2.'
    '44,-0.3,0.2,0.5],[1077.11,1,0,0,0,-0.23,0.0,-0.2,0.0,0.0,0.0,0.0,0.0,-2.44,-0.38,0.2,0.57],[1077.36,1,0,0,0,-0'
    '.25,0.0,-0.22,0.0,0.0,0.0,0.0,0.0,-2.4,-0.3,0.23,0.53],[1077.61,1,0,0,0,-0.27,0.0,-0.24,0.0,0.0,0.0,0.0,0.0,-2'
    '.38,-0.33,0.21,0.55],[1087.97,1,0,0,0,-0.72,-0.08,-1.12,0.0,0.0,0.0,0.0,0.0,-1.92,-0.22,1.15,1.37],[1098.08,1,'
    '1,0,0,-1.11,-0.43,-0.96,0.0,0.0,0.0,0.0,0.0,-1.53,0.1,0.98,0.88],[1108.11,1,1,1,0,-1.36,-0.73,-0.9,0.0,0.0,0.0'
    ',0.0,0.0,-1.28,0.43,0.93,0.5],[1118.13,1,1,0,0,-0.69,-0.81,0.07,0.0,0.0,0.0,0.0,0.0,-1.94,0.52,-0.03,-0.55],[1'
    '128.17,1,1,0,0,-0.01,-0.9,-0.35,0.0,0.0,0.0,0.0,0.0,-2.63,0.6,0.38,-0.22],[1138.21,1,1,0,0,0.16,-1.27,0.21,0.0'
    ',0.0,0.0,0.0,0.0,-2.8,0.97,-0.18,-1.15],[1148.24,1,1,0,0,-0.71,-1.65,0.21,0.0,0.0,0.0,0.0,0.0,-1.93,1.35,-0.18'
    ',-1.53],[1158.27,1,1,0,0,-0.4,-2.13,0.6,0.0,0.0,0.0,0.0,0.0,-2.24,1.83,-0.58,-2.4],[1168.3,1,1,0,0,-0.76,-3.26'
    ',-0.75,0.0,0.0,0.0,0.0,0.0,-1.88,2.96,0.78,-2.18],[1178.4,1,1,0,0,-1.0,-3.89,-1.02,0.0,0.0,0.0,0.0,0.0,-1.64,3'
    '.59,1.04,-2.55],[1188.53,1,1,0,0,-1.2,-4.59,-0.6,0.0,0.0,0.0,0.0,0.0,-1.44,4.29,0.63,-3.66],[1193.6,1,1,0,0,-1'
    '.4,-4.88,-0.44,0.0,0.0,0.0,0.0,0.0,1.26,4.58,0.47,-4.11],[1203.72,1,1,0,0,-1.23,-5.19,-0.88,0.0,-0.09,0.0,0.0,'
    '0.0,2.42,4.8,0.91,-3.89],[1208.26,1,1,1,0,-1.23,-5.19,-0.88,0.0,-0.37,0.0,0.0,0.0,2.42,4.52,0.91,-3.61]],"ts23'
    '4953":[[1254.16,1,0,0,0.0,0.0,0.0,0.0,5.45,4.95,0.0,0.0,1.97,0.48,1.97,0.48,1.73,2.26],[1254.67,1,0,0,0.0,0.0,'
    '0.0,0.0,5.47,4.97,0.0,0.0,1.97,0.48,1.97,0.48,1.89,2.48],[1255.18,1,0,0,0.0,0.0,0.0,0.0,5.49,5.0,0.0,0.0,1.97,'
    '0.48,1.97,0.48,1.88,2.48],[1255.69,1,0,0,0.0,0.0,0.0,0.0,5.51,5.02,0.0,0.0,1.97,0.48,1.97,0.48,1.88,2.48],[125'
    '6.19,1,0,1,0.0,0.0,0.0,0.0,5.52,5.02,0.0,0.0,1.97,0.48,1.97,0.48,1.89,2.48],[1256.7,1,0,1,0.0,0.0,0.0,0.0,5.52'
    ',5.03,0.0,0.0,1.97,0.48,1.97,0.48,1.89,2.48],[1257.2,1,0,1,0.0,0.0,0.0,0.0,5.53,5.03,0.0,0.0,1.97,0.48,1.97,0.'
    '48,3.01,3.86],[1257.71,1,0,1,0.0,0.0,0.0,0.0,5.52,5.04,0.0,0.0,1.97,0.48,1.97,0.48,4.0,5.07],[1258.21,1,0,1,0.'
    '0,0.0,0.0,0.0,5.52,5.05,0.0,0.0,1.97,0.48,1.97,0.48,0.14,0.34],[1258.73,1,0,1,0.0,0.0,0.0,0.0,5.51,5.06,0.0,0.'
    '0,1.97,0.48,1.97,0.48,0.64,0.94],[1259.24,1,0,1,0.0,0.0,0.0,0.0,5.5,5.07,0.0,0.0,1.97,0.48,1.97,0.48,2.02,2.64'
    '],[1259.74,1,0,0,0.0,0.0,0.0,0.0,5.5,5.08,0.0,0.0,1.97,0.48,1.97,0.48,0.32,0.42],[1260.25,1,0,0,0.0,0.0,0.0,0.'
    '0,5.49,5.08,0.0,0.0,1.97,0.48,1.97,0.48,0.48,0.4],[1260.76,1,0,0,0.0,0.0,0.0,0.0,5.47,5.09,0.0,0.0,1.97,0.48,1'
    '.97,0.48,0.47,0.61],[1261.27,1,0,0,0.0,0.0,0.0,0.0,5.47,5.08,0.0,0.0,1.97,0.48,1.97,0.48,2.35,3.0],[1261.78,1,'
    '0,0,0.0,0.0,0.0,0.0,5.46,5.08,0.0,0.0,1.97,0.48,1.97,0.48,0.05,0.37],[1262.28,1,0,0,0.0,0.0,0.0,0.0,5.45,5.08,'
    '0.0,0.0,1.97,0.48,1.97,0.48,0.26,0.07],[1262.79,1,0,0,0.0,0.0,0.0,0.0,5.43,5.08,0.0,0.0,1.97,0.48,1.97,0.48,0.'
    '21,0.09],[1263.29,1,0,0,0.0,95.5,0.0,0.0,5.42,5.08,0.0,0.0,1.97,0.48,1.97,0.48,0.19,0.26],[1263.8,1,0,0,0.0,95'
    '.5,0.0,0.0,5.4,5.08,0.0,0.0,1.97,0.48,1.97,0.48,2.26,2.9],[1264.31,1,0,0,0.0,95.5,0.0,0.0,5.38,5.08,0.0,0.0,1.'
    '97,0.48,1.97,0.48,0.62,1.01],[1264.81,1,0,0,0.0,95.5,0.0,0.0,5.37,5.09,0.0,0.0,1.97,0.48,1.97,0.48,0.09,0.32],'
    '[1265.31,1,0,0,0.0,95.5,0.0,0.0,5.37,5.09,0.0,0.0,1.97,0.48,1.97,0.48,0.05,0.12],[1265.82,1,0,0,0.0,95.5,0.0,0'
    '.0,5.37,5.1,0.0,0.0,1.97,0.48,1.97,0.48,0.43,0.52],[1266.08,1,0,0,0.0,95.5,0.0,0.0,5.38,5.1,0.0,0.0,1.97,0.48,'
    '1.97,0.48,0.5,0.56],[1266.33,1,0,0,0.0,95.5,0.0,0.0,5.38,5.1,0.0,0.0,1.97,0.48,1.97,0.48,0.41,0.44],[1266.58,1'
    ',0,0,0.0,95.5,0.0,0.0,5.39,5.11,0.0,0.0,1.97,0.48,1.97,0.48,0.16,0.14],[1266.83,1,1,0,297.7,128.6,250.6,725.9,'
    '5.4,5.11,7.93,6.79,1.96,0.35,1.97,0.48,0.06,0.1],[1267.09,1,1,0,297.7,128.6,250.6,725.9,5.41,5.11,7.93,6.79,1.'
    '96,0.35,1.97,0.48,0.15,0.2],[1267.34,1,1,0,297.7,128.6,250.6,725.9,5.42,5.11,7.93,6.79,1.96,0.35,1.97,0.47,0.5'
    '5,0.68],[1267.6,1,1,0,297.7,128.6,250.6,725.9,5.43,5.11,7.93,6.79,1.96,0.35,1.97,0.47,3.05,3.78],[1267.85,1,1,'
    '0,297.7,128.6,250.6,725.9,5.44,5.11,7.93,6.79,1.96,0.35,1.97,0.47,3.33,4.11],[1268.1,1,1,0,297.7,128.6,250.6,7'
    '25.9,5.46,5.11,7.93,6.79,1.96,0.35,1.97,0.46,3.5,4.33],[1268.36,1,1,0,297.7,128.6,250.6,725.9,5.47,5.11,7.93,6'
    '.79,1.96,0.35,1.97,0.46,3.58,4.4],[1268.61,1,1,0,297.7,128.6,250.6,725.9,5.48,5.11,7.93,6.79,1.96,0.35,1.97,0.'
    '46,3.3,4.05],[1268.86,1,1,0,297.7,128.6,250.6,725.9,5.49,5.11,7.93,6.79,1.96,0.35,1.97,0.45,2.13,2.64],[1269.1'
    '2,1,1,0,297.7,128.6,250.6,725.9,5.5,5.11,7.93,6.79,1.96,0.35,1.97,0.45,1.57,1.95],[1269.37,1,1,0,297.7,128.6,2'
    '50.6,725.9,5.51,5.11,7.93,6.79,1.96,0.35,1.97,0.45,1.1,1.33],[1269.62,1,1,0,297.7,128.6,250.6,725.9,5.53,5.11,'
    '7.93,6.79,1.96,0.35,1.97,0.44,0.36,0.34],[1269.87,1,1,0,297.7,128.6,250.6,725.9,5.54,5.11,7.93,6.79,1.96,0.35,'
    '1.97,0.44,0.56,0.68],[1270.12,1,1,0,297.7,128.6,250.6,725.9,5.54,5.11,7.93,6.79,1.96,0.35,1.97,0.44,0.5,0.65],'
    '[1270.38,1,1,0,311.6,133.0,259.9,731.5,5.55,5.12,9.04,7.74,1.67,0.12,1.96,0.43,0.3,0.42],[1270.63,1,1,0,311.6,'
    '133.0,259.9,731.5,5.56,5.12,9.04,7.74,1.67,0.12,1.95,0.42,1.33,1.74],[1270.88,1,1,0,311.6,133.0,259.9,731.5,5.'
    '57,5.12,9.04,7.74,1.67,0.12,1.94,0.41,0.12,0.23],[1271.13,1,1,0,311.6,133.0,259.9,731.5,5.57,5.12,9.04,7.74,1.'
    '67,0.12,1.93,0.4,0.29,0.56],[1271.39,1,1,0,311.6,133.0,259.9,731.5,5.58,5.12,9.04,7.74,1.67,0.12,1.92,0.39,0.1'
    '6,0.27],[1271.64,1,1,0,311.6,133.0,259.9,731.5,5.59,5.12,9.04,7.74,1.67,0.12,1.92,0.39,0.39,0.27],[1271.9,1,1,'
    '0,311.6,133.0,259.9,731.5,5.6,5.12,9.04,7.74,1.67,0.12,1.91,0.38,0.59,0.74],[1272.15,1,1,0,311.6,133.0,259.9,7'
    '31.5,5.62,5.11,9.04,7.74,1.67,0.12,1.9,0.37,0.51,0.64],[1272.4,1,1,0,311.6,133.0,259.9,731.5,5.63,5.11,9.04,7.'
    '74,1.67,0.12,1.9,0.36,0.32,0.41],[1272.65,1,1,0,311.6,133.0,259.9,731.5,5.64,5.11,9.04,7.74,1.67,0.12,1.89,0.3'
    '5,0.23,0.28],[1272.9,1,1,0,311.6,133.0,259.9,731.5,5.64,5.11,9.04,7.74,1.67,0.12,1.88,0.35,0.24,0.3],[1273.16,'
    '1,1,0,311.6,133.0,259.9,731.5,5.65,5.1,9.04,7.74,1.67,0.12,1.88,0.34,0.36,0.45],[1273.41,1,1,0,311.6,133.0,259'
    '.9,731.5,5.66,5.1,9.04,7.74,1.67,0.12,1.87,0.34,0.34,0.44],[1273.67,1,1,1,409.4,178.9,342.3,909.7,5.66,5.1,7.8'
    '7,6.31,2.82,0.79,1.86,0.33,0.22,0.18],[1273.92,1,1,1,409.4,178.9,342.3,909.7,5.67,5.1,7.87,6.31,2.82,0.79,1.89'
    ',0.34,0.1,0.08],[1274.17,1,1,1,409.4,178.9,342.3,909.7,5.67,5.1,7.87,6.31,2.82,0.79,1.92,0.36,0.15,0.2],[1274.'
    '43,1,1,1,409.4,178.9,342.3,909.7,5.68,5.09,7.87,6.31,2.82,0.79,1.95,0.37,0.86,1.08],[1274.68,1,1,1,409.4,178.9'
    ',342.3,909.7,5.68,5.09,7.87,6.31,2.82,0.79,1.97,0.38,2.23,2.78],[1274.93,1,1,1,409.4,178.9,342.3,909.7,5.69,5.'
    '09,7.87,6.31,2.82,0.79,2.0,0.39,2.12,2.67],[1275.19,1,1,1,409.4,178.9,342.3,909.7,5.69,5.09,7.87,6.31,2.82,0.7'
    '9,2.02,0.41,2.09,2.64],[1275.44,1,1,1,409.4,178.9,342.3,909.7,5.69,5.08,7.87,6.31,2.82,0.79,2.05,0.42,2.09,2.6'
    '4],[1275.69,1,1,1,409.4,178.9,342.3,909.7,5.69,5.08,7.87,6.31,2.82,0.79,2.07,0.43,2.09,2.64],[1275.94,1,1,1,40'
    '9.4,178.9,342.3,909.7,5.69,5.08,7.87,6.31,2.82,0.79,2.09,0.44,2.13,2.69],[1276.19,1,1,1,409.4,178.9,342.3,909.'
    '7,5.69,5.09,7.87,6.31,2.82,0.79,2.11,0.45,2.09,2.63],[1276.45,1,1,1,409.4,178.9,342.3,909.7,5.69,5.09,7.87,6.3'
    '1,2.82,0.79,2.13,0.46,1.88,2.38],[1276.7,1,1,1,409.4,178.9,342.3,909.7,5.69,5.09,7.87,6.31,2.82,0.79,2.15,0.47'
    ',0.92,1.17],[1276.95,1,1,1,409.4,178.9,342.3,909.7,5.69,5.09,7.87,6.31,2.82,0.79,2.17,0.48,0.45,0.59],[1277.2,'
    '1,1,1,457.6,208.3,387.7,993.3,5.69,5.09,8.57,6.32,7.96,4.62,2.21,0.51,2.81,3.53],[1277.46,1,1,1,457.6,208.3,38'
    '7.7,993.3,5.69,5.09,8.57,6.32,7.96,4.62,2.34,0.63,0.19,0.23],[1277.71,1,1,1,457.6,208.3,387.7,993.3,5.69,5.09,'
    '8.57,6.32,7.96,4.62,2.47,0.75,0.16,0.13],[1277.96,1,1,1,457.6,208.3,387.7,993.3,5.69,5.09,8.57,6.32,7.96,4.62,'
    '2.59,0.87,0.14,0.07],[1278.22,1,1,1,457.6,208.3,387.7,993.3,5.69,5.09,8.57,6.32,7.96,4.62,2.72,0.98,0.54,0.63]'
    ',[1278.47,1,1,1,457.6,208.3,387.7,993.3,5.69,5.09,8.57,6.32,7.96,4.62,2.85,1.09,1.01,1.23],[1278.73,1,1,1,457.'
    '6,208.3,387.7,993.3,5.69,5.09,8.57,6.32,7.96,4.62,2.98,1.2,0.96,1.16],[1278.98,1,1,1,457.6,208.3,387.7,993.3,5'
    '.69,5.09,8.57,6.32,7.96,4.62,3.1,1.3,0.94,1.15],[1279.23,1,1,1,457.6,208.3,387.7,993.3,5.69,5.09,8.57,6.32,7.9'
    '6,4.62,3.23,1.4,0.46,0.54],[1279.48,1,1,1,457.6,208.3,387.7,993.3,5.69,5.09,8.57,6.32,7.96,4.62,3.35,1.5,1.02,'
    '1.23],[1279.73,1,1,1,457.6,208.3,387.7,993.3,5.69,5.09,8.57,6.32,7.96,4.62,3.48,1.59,1.32,1.6],[1279.99,1,1,1,'
    '457.6,208.3,387.7,993.3,5.69,5.09,8.57,6.32,7.96,4.62,3.61,1.68,1.56,1.9],[1280.24,1,1,1,457.6,208.3,387.7,993'
    '.3,5.69,5.09,8.57,6.32,7.96,4.62,3.73,1.77,1.85,2.25],[1280.5,1,1,1,457.6,208.3,387.7,993.3,5.69,5.09,8.57,6.3'
    '2,7.96,4.62,3.86,1.85,3.18,3.91],[1280.75,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,3.97,1.92'
    ',0.46,0.58],[1281.0,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.07,1.96,0.16,0.17],[1281.26,1'
    ',1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.16,2.0,0.13,0.21],[1281.51,1,1,1,475.7,213.0,408.6'
    ',1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.25,2.04,1.46,1.85],[1281.76,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7'
    ',5.58,7.2,3.31,4.34,2.08,1.04,1.3],[1282.02,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.43,2.'
    '12,0.23,0.24],[1282.27,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.51,2.15,0.12,0.14],[1282.5'
    '2,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.59,2.19,0.13,0.15],[1282.78,1,1,1,475.7,213.0,4'
    '08.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.67,2.22,0.6,0.73],[1283.03,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,'
    '7.7,5.58,7.2,3.31,4.75,2.26,0.62,0.79],[1283.29,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.8'
    '2,2.29,0.11,0.13],[1283.54,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.89,2.32,0.81,0.99],[12'
    '83.8,1,1,1,475.7,213.0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,4.96,2.35,0.31,0.35],[1284.05,1,1,1,475.7,213.'
    '0,408.6,1015.3,5.69,5.09,7.7,5.58,7.2,3.31,5.03,2.38,0.89,1.13],[1284.3,1,1,1,509.4,225.4,444.0,1093.0,5.69,5.'
    '09,7.24,4.28,6.82,1.39,5.09,2.38,1.22,1.99],[1284.55,1,1,1,509.4,225.4,444.0,1093.0,5.69,5.09,7.24,4.28,6.82,1'
    '.39,5.14,2.35,1.28,2.04],[1284.81,1,1,1,509.4,225.4,444.0,1093.0,5.69,5.09,7.24,4.28,6.82,1.39,5.19,2.32,1.27,'
    '1.86],[1285.06,2,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.08,0.08],[1285.31,2,0,0,0.0,0.0,0.0,0.0'
    ',0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.18,0.25],[1285.57,2,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.2'
    ',0.28],[1285.82,2,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.39,0.52],[1286.33,2,0,0,0.0,0.0,0.0,0.'
    '0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.09,0.09],[1286.83,2,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.'
    '1,0.1],[1287.33,2,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.14,0.21],[1287.84,2,0,0,0.0,0.0,0.0,0.'
    '0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.64,3.27],[1288.34,2,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.'
    '83,3.5],[1288.6,2,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.81,3.48]],"track1_26":[{"id":"a_031027'
    '_clean","scenario":"clean","dur_s":2977.5,"ho_step":0.05,"stretch_mm":0.000225,"nans":0,"veto_sum":1,"target_w'
    'in":"sit2","inj_bl_max":0.0,"end_bl_max":25.26,"diff_med":13.65,"diff_p90":19.1,"diff_max":25.26,"sd_med":1.18'
    ',"sd_max":10.01},{"id":"a_032604_clean","scenario":"clean","dur_s":5033.1,"ho_step":0.05,"stretch_mm":0.00019,'
    '"nans":0,"veto_sum":2,"target_win":"sit56","inj_bl_max":0.0,"end_bl_max":2.83,"diff_med":0.31,"diff_p90":5.33,'
    '"diff_max":10.82,"sd_med":0.31,"sd_max":10.82},{"id":"a_065729_clean","scenario":"clean","dur_s":2227.2,"ho_st'
    'ep":0.05,"stretch_mm":0.000203,"nans":0,"veto_sum":0,"target_win":"side_lie","inj_bl_max":0.0,"end_bl_max":7.9'
    '1,"diff_med":1.73,"diff_p90":9.65,"diff_max":16.64,"sd_med":0.04,"sd_max":5.6},{"id":"a_072652_clean","scenari'
    'o":"clean","dur_s":3730.3,"ho_step":0.05,"stretch_mm":0.00027,"nans":0,"veto_sum":0,"target_win":"lie","inj_bl'
    '_max":0.0,"end_bl_max":3.24,"diff_med":0.89,"diff_p90":2.29,"diff_max":3.24,"sd_med":0.15,"sd_max":2.04},{"id"'
    ':"a_120851_clean","scenario":"clean","dur_s":1162.3,"ho_step":0.0138,"stretch_mm":0.000162,"nans":0,"veto_sum"'
    ':5,"target_win":"lie","inj_bl_max":0.0,"end_bl_max":14.86,"diff_med":1.67,"diff_p90":11.38,"diff_max":14.86,"s'
    'd_med":0.0,"sd_max":1.67},{"id":"a_230708_clean","scenario":"clean","dur_s":6825.1,"ho_step":0.05,"stretch_mm"'
    ':0.000203,"nans":0,"veto_sum":14,"target_win":"sit_45m","inj_bl_max":0.0,"end_bl_max":4.2,"diff_med":0.08,"dif'
    'f_p90":2.83,"diff_max":4.2,"sd_med":0.08,"sd_max":4.2},{"id":"b_031027_align20_65deg","scenario":"drift20_alig'
    'n_sit2","dur_s":2977.5,"ho_step":0.05,"stretch_mm":0.000229,"nans":0,"veto_sum":7,"target_win":"sit2","inj_bl_'
    'max":89.19,"end_bl_max":20.09,"diff_med":14.21,"diff_p90":23.8,"diff_max":35.35,"sd_med":47.48,"sd_max":69.64}'
    ',{"id":"b_031027_align_sit2","scenario":"drift45_align_sit2","dur_s":2977.5,"ho_step":0.05,"stretch_mm":0.0002'
    '23,"nans":0,"veto_sum":55,"target_win":"sit2","inj_bl_max":200.68,"end_bl_max":23.55,"diff_med":12.85,"diff_p9'
    '0":35.9,"diff_max":66.53,"sd_med":128.94,"sd_max":150.12},{"id":"b_031027_diag45","scenario":"drift45_diag","d'
    'ur_s":2977.5,"ho_step":0.05,"stretch_mm":0.00022,"nans":0,"veto_sum":9,"target_win":"sit2","inj_bl_max":111.67'
    ',"end_bl_max":16.24,"diff_med":14.54,"diff_p90":26.98,"diff_max":65.22,"sd_med":48.51,"sd_max":82.73},{"id":"b'
    '_031027_multi3d","scenario":"drift45_multi3d","dur_s":2977.5,"ho_step":0.038,"stretch_mm":0.000221,"nans":0,"v'
    'eto_sum":32,"target_win":"sit2","inj_bl_max":183.26,"end_bl_max":8.92,"diff_med":4.43,"diff_p90":12.29,"diff_m'
    'ax":25.74,"sd_med":78.92,"sd_max":131.7},{"id":"b_065729_align_sidelie","scenario":"drift45_align_sidelie","du'
    'r_s":2227.2,"ho_step":0.0168,"stretch_mm":0.000201,"nans":0,"veto_sum":22,"target_win":"side_lie","inj_bl_max"'
    ':93.11,"end_bl_max":15.16,"diff_med":11.81,"diff_p90":41.61,"diff_max":46.41,"sd_med":9.57,"sd_max":34.27},{"i'
    'd":"b_065729_diag45","scenario":"drift45_diag","dur_s":2227.2,"ho_step":0.0168,"stretch_mm":0.000197,"nans":0,'
    '"veto_sum":20,"target_win":"side_lie","inj_bl_max":60.45,"end_bl_max":17.53,"diff_med":11.21,"diff_p90":33.88,'
    '"diff_max":44.87,"sd_med":9.44,"sd_max":36.17},{"id":"b_065729_multi3d","scenario":"drift45_multi3d","dur_s":2'
    '227.2,"ho_step":0.0168,"stretch_mm":0.000207,"nans":0,"veto_sum":12,"target_win":"side_lie","inj_bl_max":87.22'
    ',"end_bl_max":18.21,"diff_med":9.57,"diff_p90":19.89,"diff_max":26.57,"sd_med":6.52,"sd_max":20.13},{"id":"b_0'
    '72652_align_lie","scenario":"drift45_align_lie","dur_s":3730.3,"ho_step":0.05,"stretch_mm":0.000289,"nans":0,"'
    'veto_sum":3,"target_win":"lie","inj_bl_max":28.98,"end_bl_max":12.01,"diff_med":7.83,"diff_p90":21.59,"diff_ma'
    'x":22.64,"sd_med":14.11,"sd_max":26.33},{"id":"b_072652_diag45","scenario":"drift45_diag","dur_s":3730.3,"ho_s'
    'tep":0.0257,"stretch_mm":0.000281,"nans":0,"veto_sum":3,"target_win":"lie","inj_bl_max":35.62,"end_bl_max":13.'
    '4,"diff_med":6.45,"diff_p90":16.29,"diff_max":27.82,"sd_med":4.41,"sd_max":12.65},{"id":"b_230708_diag45","sce'
    'nario":"drift45_diag","dur_s":6825.1,"ho_step":0.05,"stretch_mm":0.00022,"nans":0,"veto_sum":31,"target_win":"'
    'sit_45m","inj_bl_max":19.22,"end_bl_max":6.97,"diff_med":1.42,"diff_p90":4.3,"diff_max":6.97,"sd_med":12.12,"s'
    'd_max":27.08},{"id":"c_032604_walk50","scenario":"walk_only_5dpm","dur_s":5033.1,"ho_step":0.05,"stretch_mm":0'
    '.000187,"nans":0,"veto_sum":2,"target_win":"sit56","inj_bl_max":0.0,"end_bl_max":0.68,"diff_med":0.27,"diff_p9'
    '0":0.65,"diff_max":0.68,"sd_med":0.68,"sd_max":11.46},{"id":"c_072652_walk50","scenario":"walk_only_5dpm","dur'
    '_s":3730.3,"ho_step":0.05,"stretch_mm":0.000283,"nans":0,"veto_sum":0,"target_win":"lie","inj_bl_max":19.83,"e'
    'nd_bl_max":17.05,"diff_med":8.09,"diff_p90":16.29,"diff_max":17.05,"sd_med":0.11,"sd_max":2.49},{"id":"c_23070'
    '8_walk50","scenario":"walk_only_5dpm","dur_s":6825.1,"ho_step":0.05,"stretch_mm":0.000203,"nans":0,"veto_sum":'
    '14,"target_win":"sit_45m","inj_bl_max":0.0,"end_bl_max":0.64,"diff_med":0.05,"diff_p90":0.37,"diff_max":0.64,"'
    'sd_med":0.08,"sd_max":3.96},{"id":"d_031027_slowturn_lin","scenario":"slow_turn_lin","dur_s":2977.5,"ho_step":'
    '0.05,"stretch_mm":0.000232,"nans":0,"veto_sum":24,"target_win":"turn_120","inj_bl_max":0.0,"end_bl_max":2.75,"'
    'diff_med":0.57,"diff_p90":1.57,"diff_max":2.75,"sd_med":0.52,"sd_max":3.71},{"id":"d_031027_slowturn_mj","scen'
    'ario":"slow_turn","dur_s":2977.5,"ho_step":0.05,"stretch_mm":0.000226,"nans":0,"veto_sum":4,"target_win":"turn'
    '_120","inj_bl_max":0.0,"end_bl_max":2.39,"diff_med":0.56,"diff_p90":1.04,"diff_max":2.39,"sd_med":0.28,"sd_max'
    '":3.35},{"id":"d_072652_slowturn_lin","scenario":"slow_turn_lie_lin","dur_s":3730.3,"ho_step":0.05,"stretch_mm'
    '":0.00027,"nans":0,"veto_sum":9,"target_win":"turn_120","inj_bl_max":0.0,"end_bl_max":0.97,"diff_med":0.0,"dif'
    'f_p90":0.88,"diff_max":0.97,"sd_med":0.03,"sd_max":2.21},{"id":"d_072652_slowturn_mj","scenario":"slow_turn_li'
    'e","dur_s":3730.3,"ho_step":0.05,"stretch_mm":0.00027,"nans":0,"veto_sum":3,"target_win":"turn_120","inj_bl_ma'
    'x":0.0,"end_bl_max":0.97,"diff_med":0.0,"diff_p90":0.51,"diff_max":0.97,"sd_med":0.0,"sd_max":2.21},{"id":"e_0'
    '31027_clean_edge","scenario":"edge_clean","dur_s":2977.5,"ho_step":0.05,"stretch_mm":0.000217,"nans":0,"veto_s'
    'um":2,"target_win":"pre_e","inj_bl_max":0.0,"end_bl_max":1.45,"diff_med":0.4,"diff_p90":1.84,"diff_max":3.38,"'
    'sd_med":0.03,"sd_max":2.01},{"id":"e_031027_diag45_edge","scenario":"edge_diag45","dur_s":2977.5,"ho_step":0.0'
    '5,"stretch_mm":0.000215,"nans":0,"veto_sum":7,"target_win":"pre_e","inj_bl_max":48.41,"end_bl_max":5.71,"diff_'
    'med":3.7,"diff_p90":8.19,"diff_max":16.85,"sd_med":1.58,"sd_max":11.36},{"id":"e_120851_diag45","scenario":"re'
    'al_dropouts_diag45","dur_s":1162.3,"ho_step":0.0161,"stretch_mm":0.000153,"nans":0,"veto_sum":8,"target_win":"'
    'lie","inj_bl_max":51.72,"end_bl_max":48.74,"diff_med":22.59,"diff_p90":51.55,"diff_max":62.82,"sd_med":2.98,"s'
    'd_max":12.74}],"spike_22":[{"rec_id":"rec_2026-11-23_095645.slimebin","short":"23_095645","dur_s":61.8,"old_an'
    'om":71,"new_anom":71,"old_mean":93.88,"new_mean":93.88,"old_p95":142.89,"new_p95":142.89,"old_max":179.97,"new'
    '_max":179.97,"old_stretch":0.000282,"new_stretch":0.000282,"unexpl_spikes":0},{"rec_id":"rec_2026-11-23_095834'
    '.slimebin","short":"23_095834","dur_s":928.0,"old_anom":132,"new_anom":129,"old_mean":6.04,"new_mean":6.02,"ol'
    'd_p95":15.54,"new_p95":15.72,"old_max":160.67,"new_max":160.67,"old_stretch":0.000316,"new_stretch":0.000323,"'
    'unexpl_spikes":0},{"rec_id":"rec_2026-11-23_102938.slimebin","short":"23_102938","dur_s":660.5,"old_anom":135,'
    '"new_anom":138,"old_mean":7.37,"new_mean":7.4,"old_p95":10.4,"new_p95":10.45,"old_max":180.0,"new_max":180.0,"'
    'old_stretch":0.000327,"new_stretch":0.000315,"unexpl_spikes":0},{"rec_id":"rec_2026-11-23_105837.slimebin","sh'
    'ort":"23_105837","dur_s":475.2,"old_anom":41,"new_anom":39,"old_mean":2.4,"new_mean":2.38,"old_p95":7.99,"new_'
    'p95":7.96,"old_max":21.16,"new_max":21.16,"old_stretch":0.000333,"new_stretch":0.000338,"unexpl_spikes":0},{"r'
    'ec_id":"rec_2026-11-23_214714.slimebin","short":"23_214714","dur_s":649.0,"old_anom":23,"new_anom":23,"old_mea'
    'n":1.5,"new_mean":1.49,"old_p95":7.15,"new_p95":7.01,"old_max":27.18,"new_max":27.18,"old_stretch":0.000299,"n'
    'ew_stretch":0.000299,"unexpl_spikes":0},{"rec_id":"rec_2026-11-23_230708.slimebin","short":"23_230708","dur_s"'
    ':6825.1,"old_anom":824,"new_anom":839,"old_mean":13.02,"new_mean":12.93,"old_p95":73.4,"new_p95":73.39,"old_ma'
    'x":179.99,"new_max":179.99,"old_stretch":0.000384,"new_stretch":0.000389,"unexpl_spikes":0},{"rec_id":"rec_202'
    '6-11-24_032604.slimebin","short":"24_032604","dur_s":5033.1,"old_anom":1589,"new_anom":1562,"old_mean":27.55,"'
    'new_mean":27.23,"old_p95":101.09,"new_p95":101.05,"old_max":180.0,"new_max":180.0,"old_stretch":0.000363,"new_'
    'stretch":0.000364,"unexpl_spikes":0},{"rec_id":"rec_2026-11-25_020547.slimebin","short":"25_020547","dur_s":99'
    '.4,"old_anom":10,"new_anom":10,"old_mean":3.54,"new_mean":3.54,"old_p95":9.09,"new_p95":9.09,"old_max":13.85,"'
    'new_max":13.85,"old_stretch":0.00032,"new_stretch":0.00032,"unexpl_spikes":0},{"rec_id":"rec_2026-11-25_025130'
    '.slimebin","short":"25_025130","dur_s":778.9,"old_anom":155,"new_anom":136,"old_mean":3.51,"new_mean":3.49,"ol'
    'd_p95":7.9,"new_p95":7.9,"old_max":33.19,"new_max":32.59,"old_stretch":0.000341,"new_stretch":0.000343,"unexpl'
    '_spikes":0},{"rec_id":"rec_2026-11-25_031027.slimebin","short":"25_031027","dur_s":2977.5,"old_anom":151,"new_'
    'anom":135,"old_mean":6.43,"new_mean":6.05,"old_p95":16.66,"new_p95":17.54,"old_max":27.97,"new_max":22.61,"old'
    '_stretch":0.000437,"new_stretch":0.000433,"unexpl_spikes":0},{"rec_id":"rec_2026-11-25_043013.slimebin","short'
    '":"25_043013","dur_s":232.6,"old_anom":0,"new_anom":0,"old_mean":2.7,"new_mean":2.69,"old_p95":5.59,"new_p95":'
    '5.59,"old_max":16.16,"new_max":16.16,"old_stretch":0.000391,"new_stretch":0.000391,"unexpl_spikes":0},{"rec_id'
    '":"rec_2026-11-25_072652.slimebin","short":"25_072652","dur_s":3730.3,"old_anom":869,"new_anom":874,"old_mean"'
    ':4.09,"new_mean":4.07,"old_p95":9.67,"new_p95":9.65,"old_max":167.7,"new_max":167.69,"old_stretch":0.00056,"ne'
    'w_stretch":0.000535,"unexpl_spikes":0},{"rec_id":"rec_2026-11-26_034031.slimebin","short":"26_034031","dur_s":'
    '215.3,"old_anom":205,"new_anom":205,"old_mean":41.05,"new_mean":41.06,"old_p95":101.91,"new_p95":101.93,"old_m'
    'ax":167.78,"new_max":167.78,"old_stretch":0.00033,"new_stretch":0.000329,"unexpl_spikes":0},{"rec_id":"rec_202'
    '6-11-26_231106.slimebin","short":"26_231106","dur_s":757.7,"old_anom":110,"new_anom":104,"old_mean":2.17,"new_'
    'mean":2.15,"old_p95":6.96,"new_p95":6.96,"old_max":41.47,"new_max":26.63,"old_stretch":0.000354,"new_stretch":'
    '0.000367,"unexpl_spikes":0},{"rec_id":"rec_2026-11-26_234658.slimebin","short":"26_234658","dur_s":243.4,"old_'
    'anom":156,"new_anom":162,"old_mean":8.45,"new_mean":8.44,"old_p95":34.13,"new_p95":34.13,"old_max":39.13,"new_'
    'max":39.13,"old_stretch":0.000307,"new_stretch":0.000325,"unexpl_spikes":0},{"rec_id":"rec_2026-11-27_003453.s'
    'limebin","short":"27_003453","dur_s":629.9,"old_anom":20,"new_anom":21,"old_mean":2.49,"new_mean":2.54,"old_p9'
    '5":7.32,"new_p95":7.14,"old_max":23.69,"new_max":23.69,"old_stretch":0.000356,"new_stretch":0.000361,"unexpl_s'
    'pikes":0},{"rec_id":"rec_2026-11-27_031059.slimebin","short":"27_031059","dur_s":982.6,"old_anom":310,"new_ano'
    'm":316,"old_mean":3.4,"new_mean":3.77,"old_p95":14.21,"new_p95":14.21,"old_max":28.78,"new_max":29.44,"old_str'
    'etch":0.000358,"new_stretch":0.000348,"unexpl_spikes":0},{"rec_id":"rec_2026-11-27_065729.slimebin","short":"2'
    '7_065729","dur_s":2227.2,"old_anom":222,"new_anom":221,"old_mean":8.26,"new_mean":8.23,"old_p95":16.95,"new_p9'
    '5":16.94,"old_max":180.0,"new_max":180.0,"old_stretch":0.000368,"new_stretch":0.000374,"unexpl_spikes":0},{"re'
    'c_id":"rec_2026-11-28_060149.slimebin","short":"28_060149","dur_s":99.2,"old_anom":95,"new_anom":100,"old_mean'
    '":6.83,"new_mean":6.83,"old_p95":18.4,"new_p95":18.4,"old_max":24.88,"new_max":24.88,"old_stretch":0.000293,"n'
    'ew_stretch":0.000293,"unexpl_spikes":4},{"rec_id":"rec_2026-11-28_075537.slimebin","short":"28_075537","dur_s"'
    ':987.0,"old_anom":42,"new_anom":40,"old_mean":2.86,"new_mean":2.83,"old_p95":9.69,"new_p95":9.61,"old_max":16.'
    '76,"new_max":16.72,"old_stretch":0.000343,"new_stretch":0.000339,"unexpl_spikes":0},{"rec_id":"rec_2026-11-28_'
    '103616.slimebin","short":"28_103616","dur_s":366.7,"old_anom":98,"new_anom":95,"old_mean":8.09,"new_mean":8.89'
    ',"old_p95":25.98,"new_p95":30.23,"old_max":38.4,"new_max":38.4,"old_stretch":0.000312,"new_stretch":0.000331,"'
    'unexpl_spikes":0},{"rec_id":"rec_2026-11-28_120851.slimebin","short":"28_120851","dur_s":1162.3,"old_anom":375'
    ',"new_anom":379,"old_mean":7.99,"new_mean":8.01,"old_p95":20.67,"new_p95":20.67,"old_max":24.5,"new_max":26.24'
    ',"old_stretch":0.000309,"new_stretch":0.000309,"unexpl_spikes":0}],"spike_summary":{"old_total_anom":5633,"new'
    '_total_anom":5599,"old_max_stretch":0.00056,"new_max_stretch":0.000535,"total_frames":4723851,"total_hours":8.'
    '3674,"old_wall_s":195.92,"new_wall_s":198.08,"stock_constraint_flips":48,"unexplained_spikes":4},"module_c_cur'
    've":[{"mag":5.0,"overall_pct":2.8,"overall_n":"10/360","local_pct":1.7,"local_n":"3/180","yr_pct":3.9,"yr_n":"'
    '7/180","single_torso_local_pct":0.0,"single_torso_local_n":"0/54","multi_local_pct":3.7},{"mag":10.0,"overall_'
    'pct":20.6,"overall_n":"74/360","local_pct":26.7,"local_n":"48/180","yr_pct":14.4,"yr_n":"26/180","single_torso'
    '_local_pct":9.3,"single_torso_local_n":"5/54","multi_local_pct":66.7},{"mag":15.0,"overall_pct":45.0,"overall_'
    'n":"162/360","local_pct":52.8,"local_n":"95/180","yr_pct":37.2,"yr_n":"67/180","single_torso_local_pct":64.8,"'
    'single_torso_local_n":"35/54","multi_local_pct":81.5},{"mag":18.0,"overall_pct":58.6,"overall_n":"211/360","lo'
    'cal_pct":67.8,"local_n":"122/180","yr_pct":49.4,"yr_n":"89/180","single_torso_local_pct":96.3,"single_torso_lo'
    'cal_n":"52/54","multi_local_pct":83.3},{"mag":25.0,"overall_pct":67.2,"overall_n":"242/360","local_pct":77.8,"'
    'local_n":"140/180","yr_pct":56.7,"yr_n":"102/180","single_torso_local_pct":100.0,"single_torso_local_n":"54/54'
    '","multi_local_pct":88.9}]}'
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 4 dark-theme SlimeVR verification dashboards.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PNGs.")
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional JSON overriding latency/catches/Track 2 summaries.")
    parser.add_argument("--trace-232252-csv", type=Path, default=None, help="Optional aligned 232252 CSV trace.")
    parser.add_argument("--trace-234953-csv", type=Path, default=None, help="Optional aligned 234953 CSV trace.")
    parser.add_argument("--suite4-dir", type=Path, default=None, help="Optional directory containing Track 1 26 scenario JSONs.")
    parser.add_argument("--module-c-json", type=Path, default=None, help="Optional Suite 5 Module C JSON.")
    parser.add_argument("--spike-baseline-json", type=Path, default=None, help="Optional baseline 22-recording Spike Gate JSON.")
    parser.add_argument("--spike-candidate-json", type=Path, default=None, help="Optional candidate 22-recording Spike Gate JSON.")
    parser.add_argument("--only", type=str, default="all", help="Comma-separated chart indices (1,2,3,4) or 'all'.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_matplotlib()

    bundle = json.loads(DEFAULT_BUNDLE_JSON)
    lat_data = DEFAULT_LATENCY_BENCHMARKS
    catches = DEFAULT_CATCHES
    clean_sw9 = DEFAULT_CLEAN_SW9
    t2_scores = DEFAULT_TRACK2_SCORES

    if args.metrics_json and args.metrics_json.exists():
        custom = json.loads(args.metrics_json.read_text(encoding="utf-8"))
        lat_data = custom.get("latency_benchmarks", lat_data)
        catches = custom.get("catches", catches)
        clean_sw9 = custom.get("clean_sw9", clean_sw9)
        t2_scores = custom.get("track2_scores", t2_scores)

    only_set = {"1", "2", "3", "4"} if args.only.strip().lower() == "all" else {
        s.strip() for s in args.only.split(",") if s.strip()
    }

    written: list[Path] = []
    if "1" in only_set:
        ts23 = load_232252_series(args.trace_232252_csv, bundle["ts232252"])
        t1_rows = load_track1_scenarios(args.suite4_dir, bundle["track1_26"])
        written.append(render_viz1_track1_seated_drift(args.out_dir / "viz_track1_seated_drift.png", ts23, t1_rows))

    if "2" in only_set:
        ts24 = load_234953_series(args.trace_234953_csv, bundle["ts234953"])
        written.append(render_viz2_bugs_and_latency(args.out_dir / "viz_bugs_and_latency.png", ts24, lat_data, catches))

    if "3" in only_set:
        mc_curve = load_module_c_curve(args.module_c_json, bundle["module_c_curve"])
        written.append(render_viz3_track2_onboarding_shift(
            args.out_dir / "viz_track2_onboarding_shift.png", mc_curve, clean_sw9, t2_scores
        ))

    if "4" in only_set:
        sg_rows, sg_sum = load_spike_gate(
            args.spike_baseline_json, args.spike_candidate_json, bundle["spike_22"], bundle["spike_summary"]
        )
        written.append(render_viz4_corpus_spike_gate(args.out_dir / "viz_corpus_spike_gate.png", sg_rows, sg_sum))

    for p in written:
        print(f"Rendered -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
