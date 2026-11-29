"""Whole-Skeleton Live-vs-Reference Z-Score Anomaly Comparator (Library + CLI).

Replays the compiled `SlimeVR-Server/dist/slimevr.jar` via `tools/EtalonReplayRunner.java`
(`--dump-live-pose`) at native rate (`stride=1`), loads or builds the self-consistent full-rate
offline Reference via `tools/offline_pose_reconstructor.py`, and computes a 6-metric Radar-SNR
scorecard across all 18 skeleton bones and computed trackers:
  1. 3D position diff (cm, med / p95 / max)
  2. Full 3D orientation diff (deg, Total + World-Y Yaw + Bone-axis Tilt/Swing)
  3. Per-joint local angle diff (deg, root-cause attribution)
  4. Bone-length stretch (mm, Live vs Ref) & floor penetration (cm)
  5. Velocity / angular-velocity / step-jump spike diff (cm/s, deg/s, cm/f, deg/f)
  6. Normalized Z-Score / Radar-NIS + persistence CUSUM gated by Reference green/red SNR mask
     -> Top-K ranked worst anomaly windows with timestamp, bone, channel, peak Z, cm/deg.

Zero `to_delete/` imports. Pure ASCII.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from forensic_reconstruct import RAD2DEG, geodesic_deg, project_so3, q_to_mat, wrap_deg, zp_filtfilt_exact  # noqa: E402
from offline_pose_reconstructor import (  # noqa: E402
    BONE_NAMES,
    load_or_build_reference,
    so3_log_vec,
)
from run_etalon_check import (  # noqa: E402
    DEFAULT_CACHE_DIR as DEFAULT_JAVA_CLASS_CACHE,
    DEFAULT_EVENTS,
    DEFAULT_JAR,
    DEFAULT_RUNNER_JAVA,
    DEFAULT_SLIMEVR_DIR,
    ensure_runner_compiled,
    find_jdk_tools,
    resolve_input_path,
)

AH_STATE_NAMES: dict[int, str] = {
    0: "WARMING",
    1: "CORRECTING",
    2: "MONITORING",
    3: "PAUSED_POSTURE",
    4: "RESET",
    -1: "OTHER",
}

BONE_IDX: dict[str, int] = {name: i for i, name in enumerate(BONE_NAMES)}

# Physical anatomical joints for metric #3: (label, child_idx, parent_idx)
JOINT_SPECS: list[tuple[str, int, int]] = [
    ("HEAD->NECK", 1, 0),
    ("NECK->UCH", 2, 1),
    ("UCH->CHEST", 3, 2),
    ("CHEST->WAIST", 4, 3),
    ("WAIST->HIP", 5, 4),
    ("HIP->L_THIGH", 6, 5),
    ("HIP->R_THIGH", 7, 5),
    ("L_THIGH->L_SHIN", 8, 6),
    ("R_THIGH->R_SHIN", 9, 7),
    ("L_SHIN->L_FOOT", 10, 8),
    ("R_SHIN->R_FOOT", 11, 9),
    ("L_THIGH->L_KNEE", 16, 6),
    ("R_THIGH->R_KNEE", 17, 7),
    ("UCH->L_UA", 12, 2),
    ("UCH->R_UA", 13, 2),
    ("L_UA->L_LA", 14, 12),
    ("R_UA->R_LA", 15, 13),
]

# Key bones printed in summary tables (subset highlighting trackers + computed + extremities)
SUMMARY_BONE_INDICES: list[int] = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17]

# Per-frame SLIMELV1 binary layout (824 bytes, little-endian)
_DUMP_DTYPE = np.dtype([
    ("t_s", "<f8"),
    ("frame_idx", "<i4"),
    ("rc", "<i4"),
    ("bones", "<f4", (18, 10)),
    ("applied_yaw_deg", "<f4", (9,)),
    ("target_yaw_deg", "<f4", (9,)),
    ("ah_state_code", "<i4"),
    ("live_flags", "<i4"),
    ("floor_gain", "<f4"),
    ("n_green", "<i4"),
])
assert _DUMP_DTYPE.itemsize == 824


def load_live_pose_dump(dump_path: str | Path) -> dict[str, Any]:
    """Read `SLIMELV1` binary pose dump written by `EtalonReplayRunner --dump-live-pose`."""
    p = Path(dump_path)
    raw = p.read_bytes()
    if len(raw) < 32:
        raise ValueError(f"Live pose dump too small: {p} ({len(raw)} B)")
    magic = raw[:8].decode("ascii", errors="replace")
    if magic != "SLIMELV1":
        raise ValueError(f"Invalid magic {magic!r} in {p} (expected SLIMELV1)")
    ver, rec_bytes, n_bones, n_imus, layout, stride = np.frombuffer(raw[8:32], dtype="<i4")
    if ver != 1 or rec_bytes != 824 or n_bones != 18 or n_imus != 9:
        raise ValueError(
            f"Unsupported SLIMELV1 header in {p}: ver={ver} rec={rec_bytes} bones={n_bones} imus={n_imus}"
        )
    arr = np.frombuffer(raw[32:], dtype=_DUMP_DTYPE)
    bones = arr["bones"].astype(np.float64)
    return {
        "n_frames": int(len(arr)),
        "layout": int(layout),
        "stride": int(stride),
        "t_s": arr["t_s"].astype(np.float64),
        "frame_idx": arr["frame_idx"].astype(np.int32),
        "rc": arr["rc"].astype(np.int32),
        "head_pos": bones[:, :, 0:3],
        "tail_pos": bones[:, :, 3:6],
        "quat_xyzw": bones[:, :, 6:10],
        "applied_yaw_deg": arr["applied_yaw_deg"].astype(np.float64),
        "target_yaw_deg": arr["target_yaw_deg"].astype(np.float64),
        "ah_state_code": arr["ah_state_code"].astype(np.int32),
        "live_flags": arr["live_flags"].astype(np.int32),
        "floor_gain": arr["floor_gain"].astype(np.float64),
        "n_green": arr["n_green"].astype(np.int32),
    }


def run_live_jar_replay(
    slimebin_path: Path,
    dump_out_path: Path,
    layout: int = 9,
    stride: int = 1,
    jar_path: Path = DEFAULT_JAR,
    runner_java: Path = DEFAULT_RUNNER_JAVA,
    class_cache_dir: Path = DEFAULT_JAVA_CLASS_CACHE,
    slimevr_dir: Path = DEFAULT_SLIMEVR_DIR,
) -> dict[str, Any]:
    """Compile EtalonReplayRunner if needed and replay `slimevr.jar` to write `SLIMELV1` dump."""
    if not jar_path.is_file():
        raise FileNotFoundError(f"Compiled jar not found: {jar_path}")
    javac_path, java_path, _ = find_jdk_tools(slimevr_dir)
    ensure_runner_compiled(runner_java, jar_path, class_cache_dir, javac_path)

    cp = f"{class_cache_dir}{os.pathsep}{jar_path}"
    cmd = [
        str(java_path),
        "-Xmx512M",
        "-cp",
        cp,
        "EtalonReplayRunner",
        "--slimebin",
        str(slimebin_path),
        "--dump-live-pose",
        str(dump_out_path),
        "--stride",
        str(stride),
        "--layout",
        str(layout),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"EtalonReplayRunner --dump-live-pose failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    if not dump_out_path.is_file():
        raise FileNotFoundError(f"Expected live pose dump missing: {dump_out_path}")
    live = load_live_pose_dump(dump_out_path)
    live["replay_wall_s"] = float(time.perf_counter() - t0)
    live["runner_stdout"] = proc.stdout.strip()
    return live


def _load_events_for_recording(events_path: Path | None, rec_id: str) -> list[dict[str, Any]]:
    if events_path is None or not events_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return []
        for cols in reader:
            if len(cols) < 6 or cols[1] != rec_id:
                continue
            out.append({
                "event_id": cols[0],
                "start_s": float(cols[2]),
                "end_s": float(cols[3]),
                "category": cols[4],
                "expected": cols[5],
            })
    return out


def compute_bone_snr_masks(ref: dict[str, Any], layout: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-bone (N, 18) continuous green/red observability SNR (`obs_yaw_b`, `obs_pose_b`, `sigma_yaw_b`)."""
    n = int(ref["n_frames"])
    obs_yaw = np.asarray(ref["obs_yaw"], dtype=np.float64)
    obs_pose = np.asarray(ref["obs_pose"], dtype=np.float64)
    sig_yaw = np.asarray(ref["sigma_yaw_deg"], dtype=np.float64)
    slot_present = np.asarray(ref["slot_present"], dtype=bool)
    bad_global = np.asarray(ref["bad_global"], dtype=bool)
    hmd_ok = (~bad_global).astype(np.float64)
    is_6t = (layout == 6) or bool(ref["mode_6t"])

    oy_b = np.zeros((n, 18), dtype=np.float64)
    op_b = np.zeros((n, 18), dtype=np.float64)
    sy_b = np.full((n, 18), 45.0, dtype=np.float64)

    # 0: HEAD
    op_b[:, 0] = hmd_ok
    oy_b[:, 0] = hmd_ok
    sy_b[:, 0] = 1.0

    # 1: NECK (head + chest spline)
    op_b[:, 1] = np.minimum(hmd_ok, obs_pose[:, 2])
    oy_b[:, 1] = np.minimum(hmd_ok, obs_yaw[:, 2])
    sy_b[:, 1] = sig_yaw[:, 2]

    # 2, 3: UPPER_CHEST, CHEST
    for bi in (2, 3):
        op_b[:, bi] = obs_pose[:, 2]
        oy_b[:, bi] = obs_yaw[:, 2]
        sy_b[:, bi] = sig_yaw[:, 2]

    # 4: WAIST (native IMU 1 in 9T; chest-hip spline in 6T)
    if is_6t or not slot_present[1]:
        op_b[:, 4] = np.minimum(obs_pose[:, 0], obs_pose[:, 2])
        oy_b[:, 4] = np.minimum(obs_yaw[:, 0], obs_yaw[:, 2])
        sy_b[:, 4] = np.maximum(sig_yaw[:, 0], sig_yaw[:, 2])
    else:
        op_b[:, 4] = obs_pose[:, 1]
        oy_b[:, 4] = obs_yaw[:, 1]
        sy_b[:, 4] = sig_yaw[:, 1]

    # 5: HIP
    op_b[:, 5] = obs_pose[:, 0]
    oy_b[:, 5] = obs_yaw[:, 0]
    sy_b[:, 5] = sig_yaw[:, 0]

    # 6..11: Legs + Feet
    leg_map = [(6, 3), (7, 4), (8, 5), (9, 6), (10, 5), (11, 6)]
    for bi, imu_k in leg_map:
        if slot_present[imu_k]:
            op_b[:, bi] = obs_pose[:, imu_k]
            oy_b[:, bi] = obs_yaw[:, imu_k]
            sy_b[:, bi] = sig_yaw[:, imu_k]

    # 12..15: Arms (active only in 9T with connected arm trackers)
    if not is_6t:
        for bi, imu_k in ((12, 7), (14, 7), (13, 8), (15, 8)):
            if slot_present[imu_k]:
                op_b[:, bi] = obs_pose[:, imu_k]
                oy_b[:, bi] = obs_yaw[:, imu_k]
                sy_b[:, bi] = sig_yaw[:, imu_k]

    # 16, 17: Computed knees (blend of thigh and shin)
    if slot_present[3] and slot_present[5]:
        op_b[:, 16] = np.minimum(obs_pose[:, 3], obs_pose[:, 5])
        oy_b[:, 16] = np.minimum(obs_yaw[:, 3], obs_yaw[:, 5])
        sy_b[:, 16] = np.maximum(sig_yaw[:, 3], sig_yaw[:, 5])
    if slot_present[4] and slot_present[6]:
        op_b[:, 17] = np.minimum(obs_pose[:, 4], obs_pose[:, 6])
        oy_b[:, 17] = np.minimum(obs_yaw[:, 4], obs_yaw[:, 6])
        sy_b[:, 17] = np.maximum(sig_yaw[:, 4], sig_yaw[:, 6])

    return oy_b, op_b, sy_b


def _extract_cusum_windows(
    t_s: np.ndarray,
    dt: np.ndarray,
    z_sig: np.ndarray,
    raw_val: np.ndarray,
    snr_sig: np.ndarray,
    rc: np.ndarray,
    bone_name: str,
    channel: str,
    unit: str,
    k_ref: float = 2.0,
    z_peak_thresh: float = 2.5,
    merge_gap_s: float = 2.5,
    min_dur_s: float = 0.08,
) -> list[dict[str, Any]]:
    """Run leaky CUSUM on normalized Z-score sequence and return ranked anomaly intervals."""
    n = len(t_s)
    if n < 3:
        return []
    z_clean = np.where((snr_sig >= 0.50) & np.isfinite(z_sig), z_sig, 0.0)
    active = z_clean >= z_peak_thresh
    if not np.any(active):
        return []

    # Leaky CUSUM tracking persistence above k_ref = 2.0 sigma
    cusum = np.zeros(n, dtype=np.float64)
    dec = np.exp(-np.clip(dt, 1e-4, 0.25) / 1.8)
    rc_jump = np.zeros(n, dtype=bool)
    rc_jump[1:] = rc[1:] != rc[:-1]
    gap = np.zeros(n, dtype=bool)
    gap[1:] = dt[1:] > 0.15
    c_val = 0.0
    for i in range(n):
        if gap[i] or rc_jump[i]:
            c_val = 0.0
        exc = max(0.0, float(z_clean[i]) - k_ref)
        c_val = max(0.0, c_val * float(dec[i]) + exc * float(dt[i]))
        cusum[i] = c_val

    # Group contiguous active indices into intervals, merging gaps <= merge_gap_s within same rc
    idx = np.where(active)[0]
    splits = np.where(
        (np.diff(t_s[idx]) > merge_gap_s) | (rc[idx[1:]] != rc[idx[:-1]])
    )[0] + 1
    groups = np.split(idx, splits)

    windows: list[dict[str, Any]] = []
    for g in groups:
        i0, i1 = int(g[0]), int(g[-1])
        dur = float(t_s[i1] - t_s[i0])
        pk_local = int(g[int(np.argmax(z_clean[g]))])
        pk_z = float(z_clean[pk_local])
        if dur < min_dur_s and (channel != "SPIKE" or pk_z < 4.5):
            continue
        sl = slice(i0, i1 + 1)
        g_mask = snr_sig[sl] >= 0.50
        mean_snr = float(np.mean(snr_sig[sl][g_mask])) if np.any(g_mask) else 0.0
        cusum_pk = float(np.max(cusum[sl]))
        rank_score = pk_z * math.sqrt(max(0.25, cusum_pk))
        windows.append({
            "t0_s": float(t_s[i0]),
            "t1_s": float(t_s[i1]),
            "dur_s": dur,
            "t_peak_s": float(t_s[pk_local]),
            "rc": int(rc[pk_local]),
            "bone": bone_name,
            "channel": channel,
            "unit": unit,
            "peak_z": pk_z,
            "mean_z": float(np.mean(z_clean[g])),
            "cusum_peak": cusum_pk,
            "rank_score": rank_score,
            "peak_val": float(raw_val[pk_local]),
            "mean_snr": mean_snr,
        })
    return windows


def _pct_stats(vals: np.ndarray, mask: np.ndarray) -> dict[str, float | None]:
    if not np.any(mask):
        return {"n": 0, "med": None, "p95": None, "max": None}
    v = vals[mask]
    return {
        "n": int(len(v)),
        "med": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
    }


def compare_live_and_reference(
    ref: dict[str, Any],
    live: dict[str, Any],
    events: list[dict[str, Any]] | None = None,
    top_k: int = 12,
) -> dict[str, Any]:
    """Compute the full 6-metric Radar-SNR Live-vs-Reference scorecard and Top-K anomaly windows."""
    n_ref = int(ref["n_frames"])
    n_live = int(live["n_frames"])
    idx = np.asarray(live["frame_idx"], dtype=np.int64)
    if np.any(idx < 0) or np.any(idx >= n_ref):
        raise ValueError(f"Frame index out of range: max_idx={int(np.max(idx))}, n_ref={n_ref}")
    n = n_live
    layout = int(live["layout"])

    t_s = np.asarray(ref["t_s"], dtype=np.float64)[idx]
    dt = np.diff(t_s, prepend=t_s[0] - float(np.median(np.diff(t_s[:min(400, n)]))) if n > 1 else 0.00625)
    dt = np.clip(dt, 1e-4, 0.25)
    rc = np.asarray(ref["rc"], dtype=np.int32)[idx]
    bad_global = np.asarray(ref["bad_global"], dtype=bool)[idx]

    ref_head = np.asarray(ref["bone_head_pos"], dtype=np.float64)[idx]
    ref_tail = np.asarray(ref["bone_tail_pos"], dtype=np.float64)[idx]
    ref_rot = np.asarray(ref["bone_rot"], dtype=np.float64)[idx]
    ref_vel = np.asarray(ref["bone_vel"], dtype=np.float64)[idx]
    ref_omega = np.asarray(ref["bone_ang_vel_deg_s"], dtype=np.float64)[idx]
    ref_lens = np.asarray(ref["bone_expected_lens"], dtype=np.float64)
    y_floor_m = float(ref["y_floor_m"])

    live_head = np.asarray(live["head_pos"], dtype=np.float64)
    live_tail = np.asarray(live["tail_pos"], dtype=np.float64)
    live_rot = q_to_mat(np.asarray(live["quat_xyzw"], dtype=np.float64))

    oy_b, op_b, sy_b = compute_bone_snr_masks(ref, layout)
    oy_b, op_b, sy_b = oy_b[idx], op_b[idx], sy_b[idx]

    # 1. 3D position diff (cm)
    pos_diff_cm = np.linalg.norm(live_tail - ref_tail, axis=-1) * 100.0

    # 2. Full 3D orientation diff: Total = World-Y Yaw (+) Orthogonal Pitch/Roll Tilt
    orient_tot_deg = geodesic_deg(live_rot, ref_rot)
    R_world_diff = np.einsum("fbij,fbkj->fbik", live_rot, ref_rot)
    yaw_diff_rad = np.arctan2(
        R_world_diff[:, :, 0, 2] - R_world_diff[:, :, 2, 0],
        R_world_diff[:, :, 0, 0] + R_world_diff[:, :, 2, 2],
    )
    yaw_diff_deg = np.abs(wrap_deg(yaw_diff_rad * RAD2DEG))

    cy, sy = np.cos(-yaw_diff_rad), np.sin(-yaw_diff_rad)
    z0 = np.zeros_like(cy)
    o1 = np.ones_like(cy)
    Ry_inv = np.stack([
        np.stack([cy, z0, sy], axis=-1),
        np.stack([z0, o1, z0], axis=-1),
        np.stack([-sy, z0, cy], axis=-1),
    ], axis=-2)
    R_tilt_err = np.einsum("fbij,fbjk->fbik", Ry_inv, R_world_diff)
    tr_t = np.clip(0.5 * (R_tilt_err[:, :, 0, 0] + R_tilt_err[:, :, 1, 1] + R_tilt_err[:, :, 2, 2] - 1.0), -1.0, 1.0)
    tilt_diff_deg = np.arccos(tr_t) * RAD2DEG

    # 3. Per-joint local angle diff (deg)
    joint_names = [sp[0] for sp in JOINT_SPECS]
    n_joints = len(JOINT_SPECS)
    local_diff_deg = np.zeros((n, n_joints), dtype=np.float64)
    joint_obs = np.zeros((n, n_joints), dtype=np.float64)
    for ji, (_, c_b, p_b) in enumerate(JOINT_SPECS):
        Rl_live = np.einsum("fji,fjk->fik", live_rot[:, p_b], live_rot[:, c_b])
        Rl_ref = np.einsum("fji,fjk->fik", ref_rot[:, p_b], ref_rot[:, c_b])
        local_diff_deg[:, ji] = geodesic_deg(Rl_live, Rl_ref)
        if c_b in (16, 17):
            joint_obs[:, ji] = np.minimum(op_b[:, c_b], oy_b[:, c_b])
        else:
            joint_obs[:, ji] = np.minimum(op_b[:, p_b], op_b[:, c_b])

    # 4. Bone-length stretch (mm) & floor penetration (cm)
    len_live = np.linalg.norm(live_tail[:, :16] - live_head[:, :16], axis=-1)
    live_stretch_mm = np.abs(len_live - ref_lens[None, :16]) * 1000.0
    len_ref = np.linalg.norm(ref_tail[:, :16] - ref_head[:, :16], axis=-1)
    ref_stretch_mm = np.abs(len_ref - ref_lens[None, :16]) * 1000.0

    # Floor penetration on ankles (8, 9) and feet (10, 11)
    min_y_live = np.min(live_tail[:, [8, 9, 10, 11], 1], axis=-1)
    min_y_ref = np.min(ref_tail[:, [8, 9, 10, 11], 1], axis=-1)
    pen_live_cm = np.maximum(0.0, (y_floor_m - min_y_live) * 100.0)
    pen_ref_cm = np.maximum(0.0, (y_floor_m - min_y_ref) * 100.0)
    up_mask = np.asarray(ref["is_upright_obs"], dtype=bool)[idx] & (~bad_global)

    # 5. Velocity, angular-velocity & step-jump spike diffs
    good_step = np.zeros(n, dtype=bool)
    good_step[1:] = (dt[1:] < 0.05) & (rc[1:] == rc[:-1]) & (~bad_global[1:]) & (~bad_global[:-1])
    # Suppress reset/re-anchor transitions +-0.35 s around rc transitions
    rc_idx = np.where(np.concatenate(([False], rc[1:] != rc[:-1])))[0]
    for r_i in rc_idx:
        t_cut = t_s[r_i]
        good_step[(t_s >= t_cut - 0.35) & (t_s <= t_cut + 0.35)] = False

    step_pos_err_cm = np.zeros((n, 18), dtype=np.float64)
    step_rot_err_deg = np.zeros((n, 18), dtype=np.float64)
    d_pos_live = live_tail[1:] - live_tail[:-1]
    d_pos_ref = ref_tail[1:] - ref_tail[:-1]
    step_pos_err_cm[1:] = np.linalg.norm(d_pos_live - d_pos_ref, axis=-1) * 100.0
    dR_live = np.einsum("fbij,fbkj->fbik", live_rot[1:], live_rot[:-1])
    dR_ref = np.einsum("fbij,fbkj->fbik", ref_rot[1:], ref_rot[:-1])
    step_rot_err_deg[1:] = geodesic_deg(dR_live, dR_ref)
    step_pos_err_cm[~good_step] = 0.0
    step_rot_err_deg[~good_step] = 0.0

    # Smoothed velocity & angular velocity on live across contiguous rc blocks
    tau8 = 1.0 / (2.0 * math.pi * 8.0)
    z_but = 0.7071067811865476
    t_filt = t_s.copy()
    for r_i in rc_idx:
        t_filt[r_i:] += 1.0
    live_pos_sm = zp_filtfilt_exact(live_tail.reshape(n, 54), t_filt, tau8, z_but).reshape(n, 18, 3)
    live_rot_sm = project_so3(zp_filtfilt_exact(live_rot.reshape(n, 162), t_filt, tau8, z_but).reshape(n, 18, 3, 3))
    live_vel = np.zeros_like(live_tail)
    live_omega = np.zeros_like(live_tail)
    seg_bounds = np.concatenate(([0], rc_idx, [n]))
    for a, b in zip(seg_bounds[:-1], seg_bounds[1:]):
        if b - a < 3:
            continue
        live_vel[a:b] = np.gradient(live_pos_sm[a:b], t_s[a:b], axis=0)
        dR2 = np.einsum("fbij,fbkj->fbik", live_rot_sm[a + 2:b], live_rot_sm[a:b - 2])
        dt2 = np.maximum(t_s[a + 2:b] - t_s[a:b - 2], 1e-4)[:, None, None]
        live_omega[a + 1:b - 1] = (so3_log_vec(dR2) * RAD2DEG) / dt2
        live_omega[a] = live_omega[a + 1]
        live_omega[b - 1] = live_omega[b - 2]

    vel_diff_cm_s = np.linalg.norm(live_vel - ref_vel, axis=-1) * 100.0
    omega_diff_deg_s = np.linalg.norm(live_omega - ref_omega, axis=-1)
    vel_diff_cm_s[~good_step] = 0.0
    omega_diff_deg_s[~good_step] = 0.0

    # Per-bone metric table
    per_bone_stats: dict[str, dict[str, Any]] = {}
    for bi, bname in enumerate(BONE_NAMES):
        mp = op_b[:, bi] >= 0.50
        my = oy_b[:, bi] >= 0.50
        ms = mp & good_step
        per_bone_stats[bname] = {
            "obs_pose_pct": round(100.0 * float(np.mean(mp)), 1),
            "obs_yaw_pct": round(100.0 * float(np.mean(my)), 1),
            "pos_cm": _pct_stats(pos_diff_cm[:, bi], mp),
            "orient_tot_deg": _pct_stats(orient_tot_deg[:, bi], mp),
            "yaw_deg": _pct_stats(yaw_diff_deg[:, bi], my),
            "tilt_deg": _pct_stats(tilt_diff_deg[:, bi], mp),
            "vel_cm_s": _pct_stats(vel_diff_cm_s[:, bi], ms),
            "omega_deg_s": _pct_stats(omega_diff_deg_s[:, bi], ms),
            "step_pos_cm": _pct_stats(step_pos_err_cm[:, bi], ms),
            "step_rot_deg": _pct_stats(step_rot_err_deg[:, bi], ms),
        }

    per_joint_stats: dict[str, dict[str, Any]] = {}
    for ji, jname in enumerate(joint_names):
        mj = joint_obs[:, ji] >= 0.50
        per_joint_stats[jname] = {
            "obs_pct": round(100.0 * float(np.mean(mj)), 1),
            **_pct_stats(local_diff_deg[:, ji], mj),
        }

    # 6. Normalized Z-Score / Radar-NIS & Persistence CUSUM Top-K Anomaly Windows
    sig_pos_b = np.full(18, 3.0, dtype=np.float64)
    sig_pos_b[[10, 11, 12, 13, 14, 15]] = 5.0
    sig_tilt_b = np.full(18, 4.0, dtype=np.float64)
    sig_tilt_b[[10, 11, 12, 13, 14, 15]] = 5.5
    sig_yaw_mat = np.hypot(3.5, sy_b)

    all_windows: list[dict[str, Any]] = []
    # Core evaluated bones (skip redundant neck/lower-arm duplicates if parent arm already captured cleanly, keep all 18 except HEAD/LOWER_ARM?)
    # Keep all 18 bones so nothing escapes detection
    for bi, bname in enumerate(BONE_NAMES):
        z_y = np.where(oy_b[:, bi] >= 0.50, (oy_b[:, bi] * yaw_diff_deg[:, bi]) / sig_yaw_mat[:, bi], 0.0)
        z_t = np.where(op_b[:, bi] >= 0.50, (op_b[:, bi] * tilt_diff_deg[:, bi]) / sig_tilt_b[bi], 0.0)
        z_p = np.where(op_b[:, bi] >= 0.50, (op_b[:, bi] * pos_diff_cm[:, bi]) / sig_pos_b[bi], 0.0)
        z_s = np.where(
            (op_b[:, bi] >= 0.50) & good_step,
            op_b[:, bi] * np.maximum(step_pos_err_cm[:, bi] / 1.8, step_rot_err_deg[:, bi] / 3.5),
            0.0,
        )
        all_windows.extend(_extract_cusum_windows(t_s, dt, z_y, yaw_diff_deg[:, bi], oy_b[:, bi], rc, bname, "YAW_DEG", "deg"))
        all_windows.extend(_extract_cusum_windows(t_s, dt, z_t, tilt_diff_deg[:, bi], op_b[:, bi], rc, bname, "TILT_DEG", "deg"))
        all_windows.extend(_extract_cusum_windows(t_s, dt, z_p, pos_diff_cm[:, bi], op_b[:, bi], rc, bname, "POS_CM", "cm"))
        all_windows.extend(_extract_cusum_windows(
            t_s, dt, z_s, step_rot_err_deg[:, bi], op_b[:, bi] * good_step, rc, bname, "SPIKE", "deg/f"
        ))

    for ji, jname in enumerate(joint_names):
        sig_loc = 6.0 if ji in (13, 14, 15, 16) else 4.5
        z_loc = np.where(joint_obs[:, ji] >= 0.50, (joint_obs[:, ji] * local_diff_deg[:, ji]) / sig_loc, 0.0)
        all_windows.extend(_extract_cusum_windows(t_s, dt, z_loc, local_diff_deg[:, ji], joint_obs[:, ji], rc, jname, "LOCAL_DEG", "deg"))

    all_windows.sort(key=lambda w: -w["rank_score"])
    # Deduplicate overlapping windows covering exact same (bone, channel) already ranked, and match events
    ranked_top: list[dict[str, Any]] = []
    ev_list = events or []
    for w in all_windows:
        overlaps = [
            ev["event_id"] for ev in ev_list
            if ev["start_s"] <= w["t1_s"] + 0.5 and ev["end_s"] >= w["t0_s"] - 0.5
        ]
        w_out = dict(w)
        w_out["events"] = overlaps[:4]
        ranked_top.append(w_out)
        if len(ranked_top) >= top_k:
            break

    # Check unmasked raw L_UA/R_UA live applied yaw & veto drops for observability transparency
    raw_arm_diag: dict[str, Any] = {}
    for k, aname in ((7, "L_UA"), (8, "R_UA")):
        if ref["slot_present"][k] and layout == 9:
            app_k = live["applied_yaw_deg"][:, k]
            tgt_k = live["target_yaw_deg"][:, k]
            raw_arm_diag[aname] = {
                "obs_yaw_pct": round(100.0 * float(np.mean(oy_b[:, 12 if k == 7 else 13] >= 0.50)), 1),
                "live_app_min_deg": round(float(np.min(app_k)), 2),
                "live_app_max_deg": round(float(np.max(app_k)), 2),
                "live_tgt_zero_drops": int(np.sum((np.abs(app_k[:-1]) > 2.0) & (np.abs(tgt_k[1:]) < 0.05))),
            }

    return {
        "rec_id": ref["rec_id"],
        "layout": layout,
        "stride": int(live["stride"]),
        "n_frames": n,
        "dur_s": float(t_s[-1] - t_s[0]),
        "ref_algo_hash": ref["ref_algo_hash"],
        "proportions_source": ref["proportions_source"],
        "replay_wall_s": live.get("replay_wall_s", 0.0),
        "stretch_and_floor": {
            "live_max_stretch_mm": float(np.max(live_stretch_mm)),
            "ref_max_stretch_mm": float(np.max(ref_stretch_mm)),
            "y_floor_m": y_floor_m,
            "live_floor_pen_upright_p95_cm": float(np.percentile(pen_live_cm[up_mask], 95)) if np.any(up_mask) else 0.0,
            "live_floor_pen_max_cm": float(np.max(pen_live_cm)),
            "ref_floor_pen_upright_p95_cm": float(np.percentile(pen_ref_cm[up_mask], 95)) if np.any(up_mask) else 0.0,
            "ref_floor_pen_max_cm": float(np.max(pen_ref_cm)),
        },
        "per_bone": per_bone_stats,
        "per_joint": per_joint_stats,
        "top_anomalies": ranked_top,
        "total_anomaly_windows": len(all_windows),
        "raw_arm_diagnostics": raw_arm_diag,
    }


def _fmt_triple(st: dict[str, float | None], fmt: str = "{:.1f}") -> str:
    if not st or st["n"] == 0 or st["med"] is None:
        return "   -  /  -  /  - "
    return f"{fmt.format(st['med']):>5s}/{fmt.format(st['p95']):>5s}/{fmt.format(st['max']):>5s}"


def format_comparison_report(res: dict[str, Any]) -> str:
    """Render concise Radar-SNR scorecard + Top-K ranked anomaly windows."""
    sf = res["stretch_and_floor"]
    lines = [
        f"=== Live-vs-Reference 6-Metric Radar Scorecard: {res['rec_id']} ({res['layout']}T, stride={res['stride']}) ===",
        f"Frames={res['n_frames']:,d} | dur={res['dur_s']:.2f}s | props={res['proportions_source']} | "
        f"ref_hash={res['ref_algo_hash'][:12]} | jar_replay={res['replay_wall_s']:.2f}s",
        f"[4] Stretch & Floor: liveMaxStretch={sf['live_max_stretch_mm']:.6f} mm | "
        f"refMaxStretch={sf['ref_max_stretch_mm']:.6f} mm | yFloor={sf['y_floor_m']:.3f}m | "
        f"floorPen(up p95/all max): live={sf['live_floor_pen_upright_p95_cm']:.1f}/{sf['live_floor_pen_max_cm']:.1f}cm, "
        f"ref={sf['ref_floor_pen_upright_p95_cm']:.1f}/{sf['ref_floor_pen_max_cm']:.1f}cm",
        "",
        "[1,2,5] Per-Bone Error Summary (med / p95 / max on Reference SNR >= 0.50):",
        "Bone         | obsP% obsY% | Pos (cm)          | Yaw (deg)         | Tilt (deg)        | Vel(cm/s) p95 | Step(deg) max",
        "-" * 119,
    ]
    for bi in SUMMARY_BONE_INDICES:
        bname = BONE_NAMES[bi]
        st = res["per_bone"][bname]
        pos_s = _fmt_triple(st["pos_cm"], "{:.1f}")
        yaw_s = _fmt_triple(st["yaw_deg"], "{:.1f}")
        tlt_s = _fmt_triple(st["tilt_deg"], "{:.1f}")
        vp95 = f"{st['vel_cm_s']['p95']:8.1f}" if st["vel_cm_s"]["p95"] is not None else "       -"
        smax = f"{st['step_rot_deg']['max']:7.2f}" if st["step_rot_deg"]["max"] is not None else "      -"
        lines.append(
            f"{bname:12s} | {st['obs_pose_pct']:5.1f} {st['obs_yaw_pct']:5.1f} | "
            f"{pos_s:17s} | {yaw_s:17s} | {tlt_s:17s} | {vp95}      | {smax}"
        )

    lines.append("")
    lines.append("[3] Top Per-Joint Local Attribution (p95 >= 5.0 deg or knee/spine core):")
    for jname, jst in res["per_joint"].items():
        if jst["n"] == 0:
            continue
        if (jst["p95"] or 0.0) >= 4.0 or "KNEE" in jname or "WAIST" in jname or "HIP->" in jname:
            lines.append(f"  {jname:16s} (obs={jst['obs_pct']:5.1f}%): med/p95/max = {_fmt_triple(jst, '{:.1f}')} deg")

    lines.append("")
    lines.append(f"[6] Top-{len(res['top_anomalies'])} Radar-NIS + CUSUM Ranked Anomaly Windows (of {res['total_anomaly_windows']} total):")
    lines.append("Rank | Window [t0..t1 s]  | Bone / Joint     | Chan      | PeakZ | CUSUM | PeakVal    | SNR  | Events")
    lines.append("-" * 112)
    for idx, w in enumerate(res["top_anomalies"], start=1):
        evs = ",".join(w["events"]) if w["events"] else "-"
        lines.append(
            f"{idx:4d} | [{w['t0_s']:6.2f}..{w['t1_s']:6.2f}] | {w['bone']:16s} | {w['channel']:9s} | "
            f"{w['peak_z']:5.1f} | {w['cusum_peak']:5.1f} | {w['peak_val']:6.2f} {w['unit']:4s}| "
            f"{w['mean_snr']:4.2f} | {evs}"
        )

    if res["raw_arm_diagnostics"]:
        arm_str = " | ".join(
            f"{nm}: obsYaw={v['obs_yaw_pct']:.1f}% liveApp=[{v['live_app_min_deg']:+.1f}..{v['live_app_max_deg']:+.1f}] "
            f"tgtZeroDrops={v['live_tgt_zero_drops']}"
            for nm, v in res["raw_arm_diagnostics"].items()
        )
        lines.append("")
        lines.append(f"[Note] Unmasked Arm Telemetry: {arm_str}")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Whole-Skeleton Live-vs-Reference Z-Score Anomaly Comparator")
    ap.add_argument("slimebin", help="Path to .slimebin recording")
    ap.add_argument("--layout", default="auto", choices=("auto", "9", "6"), help="Replay tracker layout (default: auto)")
    ap.add_argument("--stride", type=int, default=1, help="Replay frame stride (default: 1)")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Offline reference cache directory")
    ap.add_argument("--force-ref", action="store_true", help="Force offline reference rebuild")
    ap.add_argument("--live-dump", type=Path, default=None, help="Existing SLIMELV1 binary dump to skip Java replay")
    ap.add_argument("--save-dump", type=Path, default=None, help="Optional path to persist SLIMELV1 dump")
    ap.add_argument("--jar", type=Path, default=DEFAULT_JAR, help="Path to compiled slimevr.jar (default: SlimeVR-Server/dist/slimevr.jar)")
    ap.add_argument("--events", type=Path, default=DEFAULT_EVENTS, help="Optional events.csv for window annotation")
    ap.add_argument("--top-k", type=int, default=12, help="Number of worst anomaly windows to list (default: 12)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    slime_path = resolve_input_path(Path(args.slimebin))
    if not slime_path.is_file():
        raise FileNotFoundError(f"Recording not found: {slime_path}")

    ref = load_or_build_reference(
        slime_path,
        cache_dir=args.cache_dir,
        force_rebuild=args.force_ref,
        verbose=True,
    )
    layout = (6 if ref["mode_6t"] else 9) if args.layout == "auto" else int(args.layout)

    jar_path = resolve_input_path(args.jar) if args.jar != DEFAULT_JAR else DEFAULT_JAR
    if args.live_dump is not None:
        live = load_live_pose_dump(resolve_input_path(args.live_dump))
    elif args.save_dump is not None:
        args.save_dump.parent.mkdir(parents=True, exist_ok=True)
        live = run_live_jar_replay(slime_path, args.save_dump, layout=layout, stride=args.stride, jar_path=jar_path)
    else:
        tmp_parent = None
        if os.name != "nt":
            tmp_parent = PROJ_ROOT / "to_delete"
            tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="slime_live_dump_", dir=tmp_parent) as tmpdir:
            tmp_bin = Path(tmpdir) / f"{slime_path.stem}_{layout}t.slimepose"
            live = run_live_jar_replay(slime_path, tmp_bin, layout=layout, stride=args.stride, jar_path=jar_path)

    events = _load_events_for_recording(args.events, ref["rec_id"])
    res = compare_live_and_reference(ref, live, events=events, top_k=args.top_k)

    print()
    print(format_comparison_report(res))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="ascii")
        print(f"\nSaved scorecard JSON: {args.json_out}")


if __name__ == "__main__":
    main()
