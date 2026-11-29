"""Permanent Full-Corpus Continuous Live-vs-Reference Spike Gate (Library + CLI).

Pre-caches and verifies versioned `.ref.npz` 18-bone offline References via
`tools/offline_pose_reconstructor.py` (skipping matching `ref_algo_hash` entries),
then runs native-cadence (`stride=1`) continuous frame-by-frame live-vs-reference
comparison (`tools/compare_live_vs_reference.py`) plus unmasked 100%-frame invariant
checks (NaNs, bone stretch, sudden rotation flips, unexplained lockups) across all
22 curated captures (8.37 hr) or selected subsets.

Pure ASCII. Zero `to_delete/` imports except `DEFAULT_CACHE_DIR` from sibling tools.

Usage examples:
  python tools/run_ref_spike_gate.py --cache-only --workers 6
  python tools/run_ref_spike_gate.py --all --layout 9 --workers 6
  python tools/run_ref_spike_gate.py --quick --layout 9 --workers 4
"""
from __future__ import annotations

import os

# Keep BLAS/SciPy single-threaded per worker process so ProcessPoolExecutor scales cleanly.
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from compare_live_vs_reference import (  # noqa: E402
    _load_events_for_recording,
    compare_live_and_reference,
    compute_bone_snr_masks,
    load_live_pose_dump,
    run_live_jar_replay,
)
from forensic_reconstruct import RAD2DEG, geodesic_deg, q_to_mat  # noqa: E402
from offline_pose_reconstructor import (  # noqa: E402
    BONE_NAMES,
    BONE_TO_IMU,
    DEFAULT_CACHE_DIR,
    compute_ref_algo_hash,
    load_or_build_reference,
)
from run_etalon_check import (  # noqa: E402
    DEFAULT_CACHE_DIR as DEFAULT_JAVA_CLASS_CACHE,
    DEFAULT_EVENTS,
    DEFAULT_JAR,
    DEFAULT_RUNNER_JAVA,
    DEFAULT_SESSIONS_DIR,
    DEFAULT_SLIMEVR_DIR,
    QUICK_TAGS,
    bound_workers,
    ensure_runner_compiled,
    find_jdk_tools,
    get_memory_gb,
    git_info,
    resolve_input_path,
    short_rec_label,
)

# Arrays checked for zero NaN/Inf in cached or newly reconstructed Reference dicts.
_REF_FLOAT_CHECK_KEYS = (
    "t_s",
    "dt",
    "bone_head_pos",
    "bone_tail_pos",
    "bone_rot",
    "bone_vel",
    "bone_acc",
    "bone_ang_vel_deg_s",
    "bone_expected_lens",
    "p_imu_ref",
    "R_imu_ref",
    "yaw_drift_deg",
    "sigma_yaw_deg",
    "obs_yaw",
    "obs_pose",
    "dcs_w",
)

_LIVE_FLOAT_CHECK_KEYS = (
    "t_s",
    "head_pos",
    "tail_pos",
    "quat_xyzw",
    "applied_yaw_deg",
    "target_yaw_deg",
    "floor_gain",
)

# Thresholds for whole-corpus safety gate invariants.
FLIP_ROT_STEP_THRESH_DEG = 25.0
FLIP_45_THRESH_DEG = 40.0
LOCKUP_MIN_DUR_S = 0.35
LOCKUP_LIVE_STEP_MAX_DEG = 0.05
LOCKUP_REF_MOVE_MIN_DEG = 10.0
STRETCH_GATE_MM = 0.01


def discover_curated_recordings(
    sessions_dir: Path,
    events_path: Path,
    quick: bool = False,
    patterns: list[str] | None = None,
    include_uncurated: bool = False,
) -> tuple[list[Path], str]:
    """Resolve target `.slimebin` paths: curated 22 from `events.csv` (default), quick, or custom."""
    all_bins = sorted(sessions_dir.glob("rec_*.slimebin"))
    if not all_bins:
        raise FileNotFoundError(f"No rec_*.slimebin captures found in {sessions_dir}")

    if patterns:
        selected: list[Path] = []
        for pat in patterns:
            matches = [p for p in all_bins if pat in p.name]
            if not matches:
                raise FileNotFoundError(f"No capture matching '{pat}' in {sessions_dir}")
            for m in matches:
                if m not in selected:
                    selected.append(m)
        selected.sort(key=lambda p: p.name)
        return selected, "custom"

    if quick:
        selected = []
        missing = []
        for tag in QUICK_TAGS:
            matches = [p for p in all_bins if tag in p.name]
            if not matches:
                missing.append(tag)
            else:
                for m in matches:
                    if m not in selected:
                        selected.append(m)
        if missing:
            raise FileNotFoundError(f"Missing quick capture(s) {missing} in {sessions_dir}")
        selected.sort(key=lambda p: p.name)
        return selected, "quick"

    if include_uncurated:
        return all_bins, "all_disk"

    if not events_path.is_file():
        raise FileNotFoundError(f"Curated events catalog not found: {events_path}")

    curated_names: list[str] = []
    seen: set[str] = set()
    with events_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for cols in reader:
            if len(cols) >= 2 and cols[1] not in seen:
                seen.add(cols[1])
                curated_names.append(cols[1])

    selected = []
    for name in sorted(curated_names):
        cand = sessions_dir / name
        if not cand.is_file():
            raise FileNotFoundError(f"Curated capture missing from {sessions_dir}: {name}")
        selected.append(cand)
    return selected, "curated_all"


def count_nonfinite_dict(data: dict[str, Any], keys: tuple[str, ...]) -> int:
    """Count total NaN or Inf elements across specified numpy array fields."""
    bad = 0
    for k in keys:
        if k not in data:
            continue
        arr = np.asarray(data[k])
        if np.issubdtype(arr.dtype, np.floating):
            bad += int(np.sum(~np.isfinite(arr)))
    return bad


def _cache_worker(task: tuple[str, str, bool]) -> dict[str, Any]:
    """Worker to build/verify one `.ref.npz` cache file."""
    bin_str, cache_str, force_rebuild = task
    bin_path = Path(bin_str)
    cache_dir = Path(cache_str)
    cache_file = cache_dir / f"{bin_path.stem}.ref.npz"
    prev_mtime = cache_file.stat().st_mtime_ns if cache_file.is_file() else -1
    t0 = time.perf_counter()
    ref = load_or_build_reference(
        bin_path,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
        verbose=False,
    )
    after_mtime = cache_file.stat().st_mtime_ns if cache_file.is_file() else -1
    rebuilt = bool(prev_mtime < 0 or after_mtime != prev_mtime)
    nan_count = count_nonfinite_dict(ref, _REF_FLOAT_CHECK_KEYS)
    max_stretch = float(ref["max_bone_stretch_mm"])
    n_frames = int(ref["n_frames"])
    dur_s = float(ref["dur_s"])
    sz_mb = cache_file.stat().st_size / (1024.0 * 1024.0) if cache_file.is_file() else 0.0
    out = {
        "rec_id": str(ref["rec_id"]),
        "cache_file": str(cache_file),
        "ref_algo_hash": str(ref["ref_algo_hash"]),
        "n_frames": n_frames,
        "dur_s": dur_s,
        "mode_6t": bool(ref["mode_6t"]),
        "proportions_source": str(ref["proportions_source"]),
        "max_bone_stretch_mm": max_stretch,
        "nan_count": nan_count,
        "size_mb": round(sz_mb, 2),
        "rebuilt": rebuilt,
        "wall_s": round(float(time.perf_counter() - t0), 2),
    }
    del ref
    gc.collect()
    return out


def _classify_interval_cause(
    t0_s: float,
    t1_s: float,
    bone_name: str,
    channel: str,
    ref: dict[str, Any],
    live: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Inspect raw hardware/reset/posture telemetry around [t0_s, t1_s] to separate real artifacts from code glitches."""
    t_s = np.asarray(ref["t_s"], dtype=np.float64)
    rc = np.asarray(ref["rc"], dtype=np.int32)
    bad_global = np.asarray(ref["bad_global"], dtype=bool)
    fresh = np.asarray(ref["fresh"], dtype=bool)
    age_ms = np.asarray(ref["imu_age_ms"], dtype=np.float64)
    native_conn = np.asarray(ref["native_connected"], dtype=bool)
    native_pos = np.asarray(ref["native_pos"], dtype=np.float64)
    native_rot = q_to_mat(np.asarray(ref["native_rot"][:, 0], dtype=np.float64))

    w_mask = (t_s >= t0_s - 0.50) & (t_s <= t1_s + 0.50)
    if not np.any(w_mask):
        idx_c = int(np.searchsorted(t_s, 0.5 * (t0_s + t1_s)))
        idx_c = max(0, min(len(t_s) - 1, idx_c))
        w_mask = np.zeros(len(t_s), dtype=bool)
        w_mask[idx_c] = True

    # Identify driving IMU slot + kinematic ancestor slots
    imu_slots: list[int] = []
    chain_slots: list[int] = []
    if bone_name in BONE_NAMES:
        bi = BONE_NAMES.index(bone_name)
        if BONE_TO_IMU[bi] >= 0:
            imu_slots.append(BONE_TO_IMU[bi])
        if bi == 16:
            imu_slots.append(5)
        elif bi == 17:
            imu_slots.append(6)
        # Ancestor chain for inherited SPIKE / step causes
        if bi in (10, 11):
            chain_slots.extend([0, 3 if bi == 10 else 4, 5 if bi == 10 else 6])
        elif bi in (8, 9):
            chain_slots.extend([0, 3 if bi == 8 else 4])
        elif bi in (14, 15):
            chain_slots.extend([2, 7 if bi == 14 else 8])
        elif bi in (12, 13):
            chain_slots.append(2)
        elif bi in (6, 7):
            chain_slots.append(0)
        elif bi == 4:
            chain_slots.extend([0, 2])
    elif "->" in bone_name:
        parts = bone_name.split("->")
        short_map = {
            "HEAD": -1,
            "NECK": 2,
            "UCH": 2,
            "CHEST": 2,
            "WAIST": 1,
            "HIP": 0,
            "L_THIGH": 3,
            "R_THIGH": 4,
            "L_SHIN": 5,
            "R_SHIN": 6,
            "L_FOOT": 5,
            "R_FOOT": 6,
            "L_UA": 7,
            "R_UA": 8,
            "L_LA": 7,
            "R_LA": 8,
            "L_KNEE": 3,
            "R_KNEE": 4,
        }
        for p in parts:
            s_idx = short_map.get(p, -1)
            if s_idx >= 0 and s_idx not in imu_slots:
                imu_slots.append(s_idx)
    for k in imu_slots:
        if k not in chain_slots:
            chain_slots.append(k)

    # Check rc jump, strap shift, slip, HMD freeze/jump, stale IMU, hand glitch, posture
    w_idx = np.where(w_mask)[0]
    i0, i1 = max(1, int(w_idx[0])), min(len(t_s) - 1, int(w_idx[-1]))
    rc_jump = bool(np.any(rc[i0:i1 + 1] != rc[i0 - 1:i1]))
    hmd_bad_frac = float(np.mean(bad_global[w_mask]))

    dp_hmd = np.linalg.norm(native_pos[i0:i1 + 1, 0] - native_pos[i0 - 1:i1, 0], axis=-1)
    dq_hmd = geodesic_deg(native_rot[i0:i1 + 1], native_rot[i0 - 1:i1])
    max_hmd_dp_cm = float(np.max(dp_hmd) * 100.0) if dp_hmd.size else 0.0
    max_hmd_dq_deg = float(np.max(dq_hmd)) if dq_hmd.size else 0.0

    stale_max_ms = 0.0
    stale_frac = 0.0
    raw_imu_max_step_deg = 0.0
    conn_drop = False
    imu_raw_rot = ref.get("imu_raw_rot")
    imu_conn = ref.get("imu_connected")
    for k in chain_slots:
        if ref["slot_present"][k]:
            stale_max_ms = max(stale_max_ms, float(np.max(age_ms[w_mask, k])))
            stale_frac = max(stale_frac, float(np.mean(~fresh[w_mask, k])))
            if imu_conn is not None and not np.all(imu_conn[w_mask, k]):
                conn_drop = True
            if imu_raw_rot is not None and i1 >= i0:
                rk = q_to_mat(np.asarray(imu_raw_rot[i0 - 1:i1 + 1, k], dtype=np.float64))
                dq_raw = geodesic_deg(rk[1:], rk[:-1])
                if dq_raw.size:
                    raw_imu_max_step_deg = max(raw_imu_max_step_deg, float(np.max(dq_raw)))

    # Check if window sits inside an unmounted pre-reset rc=0 segment
    unmounted_rc0 = False
    t_mid = 0.5 * (t0_s + t1_s)
    for sb in ref.get("segment_boundaries", []):
        if sb["t0_s"] <= t_mid <= sb["t1_s"]:
            msrc = str(sb.get("mount_src", ""))
            if int(sb.get("rc", -1)) == 0 and (msrc.startswith("batch_mount") or msrc.startswith("xfer_")):
                unmounted_rc0 = True
            break

    # Check if live bone actually jumped vs only offline ref jumping (rot or pos) across a dcs/smooth boundary
    live_max_step_deg = 0.0
    ref_max_step_deg = 0.0
    live_max_pos_step_cm = 0.0
    ref_max_pos_step_cm = 0.0
    if bone_name in BONE_NAMES and i1 >= i0:
        bi_w = BONE_NAMES.index(bone_name)
        idx_live = np.asarray(live["frame_idx"], dtype=np.int64)
        l_mask = (idx_live >= i0 - 1) & (idx_live <= i1)
        if np.sum(l_mask) >= 2:
            lrm = q_to_mat(np.asarray(live["quat_xyzw"][l_mask, bi_w], dtype=np.float64))
            live_max_step_deg = float(np.max(geodesic_deg(lrm[1:], lrm[:-1])))
            ltm = np.asarray(live["tail_pos"][l_mask, bi_w], dtype=np.float64)
            live_max_pos_step_cm = float(np.max(np.linalg.norm(np.diff(ltm, axis=0), axis=-1)) * 100.0)
        rrm = np.asarray(ref["bone_rot"][i0 - 1:i1 + 1, bi_w], dtype=np.float64)
        if len(rrm) >= 2:
            ref_max_step_deg = float(np.max(geodesic_deg(rrm[1:], rrm[:-1])))
            rtm = np.asarray(ref["bone_tail_pos"][i0 - 1:i1 + 1, bi_w], dtype=np.float64)
            ref_max_pos_step_cm = float(np.max(np.linalg.norm(np.diff(rtm, axis=0), axis=-1)) * 100.0)

    dcs_min_w = float(np.min(ref["dcs_w"][w_mask][:, imu_slots])) if imu_slots else 1.0
    obs_pose_min = float(np.min(ref["obs_pose"][w_mask][:, imu_slots])) if imu_slots else 1.0
    obs_yaw_min = float(np.min(ref["obs_yaw"][w_mask][:, imu_slots])) if imu_slots else 1.0
    non_up_frac = float(np.mean(~np.asarray(ref["is_upright_obs"], dtype=bool)[w_mask]))

    # Hand tracking freeze/jump for lower arms
    hand_glitch = False
    if bone_name in ("L_LOWER_ARM", "R_LOWER_ARM", "L_UA->L_LA", "R_UA->R_LA"):
        nat_idx = 1 if "L_" in bone_name else 2
        if np.any(native_conn[w_mask, nat_idx]):
            dh = np.linalg.norm(native_pos[i0:i1 + 1, nat_idx] - native_pos[i0 - 1:i1, nat_idx], axis=-1)
            if dh.size and float(np.max(dh)) > 0.08:
                hand_glitch = True
            if np.sum(dh < 1e-7) > 15:
                hand_glitch = True

    strap_shift = any(
        (ev["t_s"] >= t0_s - 2.0) and (ev["t_s"] <= t1_s + 2.0)
        for ev in ref.get("strap_shift_events", [])
    )
    slip_near = any(
        (ev.get("t_s", -999.0) >= t0_s - 2.0) and (ev.get("t_s", -999.0) <= t1_s + 2.0)
        for ev in ref.get("slip_events", [])
    )

    ov_evs = [
        f"{ev['event_id']}:{ev['category']}"
        for ev in events
        if ev["start_s"] <= t1_s + 0.5 and ev["end_s"] >= t0_s - 0.5
    ]

    # Separate hard physical/input discontinuities from posture/calibration differences
    hard_reasons: list[str] = []
    soft_reasons: list[str] = []
    if rc_jump:
        hard_reasons.append("rc_reset")
    if hmd_bad_frac > 0.05 or max_hmd_dp_cm > 10.0 or max_hmd_dq_deg > 12.0:
        hard_reasons.append(f"hmd_discont(dp={max_hmd_dp_cm:.1f}cm,dq={max_hmd_dq_deg:.1f}deg)")
    if conn_drop:
        hard_reasons.append("imu_disconnect")
    if stale_max_ms > 50.0 or stale_frac > 0.01:
        hard_reasons.append(f"wifi_stale(max={stale_max_ms:.0f}ms)")
    if raw_imu_max_step_deg >= 12.0:
        hard_reasons.append(f"raw_imu_jump({raw_imu_max_step_deg:.1f}deg)")
    if hand_glitch:
        hard_reasons.append("hand_optical_glitch")
    if strap_shift:
        hard_reasons.append("strap_shift")
    if slip_near:
        hard_reasons.append("yaw_slip")
    if channel == "SPIKE" and live_max_step_deg < 10.5 and (
        (ref_max_step_deg > live_max_step_deg + 1.5 and ref_max_step_deg >= 6.0)
        or (ref_max_pos_step_cm > live_max_pos_step_cm + 2.5 and ref_max_pos_step_cm >= 4.0)
        or (live_max_step_deg <= raw_imu_max_step_deg + 0.5 and live_max_pos_step_cm < 4.5)
    ):
        hard_reasons.append(f"ref_or_imu_matched(live={live_max_step_deg:.1f}d,ref={ref_max_step_deg:.1f}d)")
    if channel == "SPIKE" and unmounted_rc0:
        hard_reasons.append("unmounted_rc0")

    if dcs_min_w < 0.85:
        soft_reasons.append(f"soft_tissue_dcs(w={dcs_min_w:.2f})")
    if non_up_frac > 0.25:
        soft_reasons.append(f"non_upright({non_up_frac*100:.0f}%)")
    if obs_yaw_min < 0.5 or obs_pose_min < 0.5:
        soft_reasons.append("low_obs_snr")
    if unmounted_rc0 and "unmounted_rc0" not in hard_reasons:
        soft_reasons.append("unmounted_rc0")

    # Note live AH state around peak
    ah_codes = np.asarray(live["ah_state_code"], dtype=np.int32)[w_mask]
    ah_paused = int(np.sum(ah_codes == 3)) > 0

    if channel == "YAW_DEG" and bone_name in BONE_NAMES:
        bi = BONE_NAMES.index(bone_name)
        imu_k = BONE_TO_IMU[bi]
        if imu_k >= 0 and np.max(np.abs(ref["yaw_drift_deg"][w_mask, imu_k])) >= 3.0:
            soft_reasons.append("gyro_drift_vs_noncausal_ref")
    if bone_name == "WAIST" and ref["mode_6t"]:
        soft_reasons.append("6T_virtual_waist_spline")
    if ah_paused:
        soft_reasons.append("ah_paused_posture")

    reasons = hard_reasons + soft_reasons
    # Strict rule: FLIP / LOCKUP / SPIKE require a real hard input/hardware/reset cause;
    # sustained YAW/TILT/POS/LOCAL drift can also reflect non-causal ref vs causal live drift/posture.
    if channel in ("FLIP", "LOCKUP", "SPIKE"):
        has_artifact_cause = bool(hard_reasons)
    else:
        has_artifact_cause = bool(reasons)

    return {
        "has_known_cause": has_artifact_cause,
        "reasons": reasons,
        "hard_reasons": hard_reasons,
        "soft_reasons": soft_reasons,
        "events": ov_evs[:4],
        "rc_jump": rc_jump,
        "unmounted_rc0": unmounted_rc0,
        "hmd_bad_frac": round(hmd_bad_frac, 3),
        "stale_max_ms": round(stale_max_ms, 1),
        "raw_imu_max_step_deg": round(raw_imu_max_step_deg, 2),
        "live_max_step_deg": round(live_max_step_deg, 2),
        "ref_max_step_deg": round(ref_max_step_deg, 2),
        "dcs_min_w": round(dcs_min_w, 3),
        "non_up_frac": round(non_up_frac, 3),
    }


def scan_whole_frame_invariants(
    ref: dict[str, Any],
    live: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Inspect 100% of frames (masked + unmasked) for NaNs, stretch, flips, lockups, and summary errors."""
    n = int(live["n_frames"])
    idx = np.asarray(live["frame_idx"], dtype=np.int64)
    layout = int(live["layout"])
    t_s = np.asarray(ref["t_s"], dtype=np.float64)[idx]
    dt = np.diff(t_s, prepend=t_s[0] - float(np.median(np.diff(t_s[:min(400, n)]))) if n > 1 else 0.00625)
    dt = np.clip(dt, 1e-4, 0.25)
    rc = np.asarray(ref["rc"], dtype=np.int32)[idx]
    bad_global = np.asarray(ref["bad_global"], dtype=bool)[idx]
    fresh = np.asarray(ref["fresh"], dtype=bool)[idx]

    ref_nan = count_nonfinite_dict(ref, _REF_FLOAT_CHECK_KEYS)
    live_nan = count_nonfinite_dict(live, _LIVE_FLOAT_CHECK_KEYS)

    live_head = np.asarray(live["head_pos"], dtype=np.float64)
    live_tail = np.asarray(live["tail_pos"], dtype=np.float64)
    live_rot = q_to_mat(np.asarray(live["quat_xyzw"], dtype=np.float64))

    ref_tail = np.asarray(ref["bone_tail_pos"], dtype=np.float64)[idx]
    ref_rot = np.asarray(ref["bone_rot"], dtype=np.float64)[idx]
    ref_omega = np.asarray(ref["bone_ang_vel_deg_s"], dtype=np.float64)[idx]

    # Internal live bone-length stability (independent of 034031 railed-offset ref fallback)
    len_live = np.linalg.norm(live_tail[:, :16] - live_head[:, :16], axis=-1)
    live_internal_stretch_mm = float(np.max(np.ptp(len_live, axis=0)) * 1000.0) if n > 0 else 0.0

    # Observable per-bone error distributions (deg & mm)
    oy_b, op_b, _ = compute_bone_snr_masks(ref, layout)
    oy_b, op_b = oy_b[idx], op_b[idx]
    obs_mask = op_b >= 0.50
    obs_y_mask = oy_b >= 0.50

    orient_tot_deg = geodesic_deg(live_rot, ref_rot)
    pos_err_mm = np.linalg.norm(live_tail - ref_tail, axis=-1) * 1000.0
    R_world_diff = np.einsum("fbij,fbkj->fbik", live_rot, ref_rot)
    yaw_diff_rad = np.arctan2(
        R_world_diff[:, :, 0, 2] - R_world_diff[:, :, 2, 0],
        R_world_diff[:, :, 0, 0] + R_world_diff[:, :, 2, 2],
    )
    cy, sy = np.cos(-yaw_diff_rad), np.sin(-yaw_diff_rad)
    z0, o1 = np.zeros_like(cy), np.ones_like(cy)
    Ry_inv = np.stack([
        np.stack([cy, z0, sy], axis=-1),
        np.stack([z0, o1, z0], axis=-1),
        np.stack([-sy, z0, cy], axis=-1),
    ], axis=-2)
    R_tilt_err = np.einsum("fbij,fbjk->fbik", Ry_inv, R_world_diff)
    tr_t = np.clip(0.5 * (R_tilt_err[:, :, 0, 0] + R_tilt_err[:, :, 1, 1] + R_tilt_err[:, :, 2, 2] - 1.0), -1.0, 1.0)
    tilt_err_deg = np.arccos(tr_t) * RAD2DEG

    # Also compute body-only mask (excluding HEAD=0) for transparent comparison
    body_mask = obs_mask.copy()
    body_mask[:, 0] = False

    def _dist_stats(vals: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        if not np.any(mask):
            return {"mean": 0.0, "p95": 0.0, "max": 0.0}
        v = vals[mask]
        return {
            "mean": float(np.mean(v)),
            "p95": float(np.percentile(v, 95)),
            "max": float(np.max(v)),
        }

    err_deg_all = _dist_stats(orient_tot_deg, obs_mask)
    err_mm_all = _dist_stats(pos_err_mm, obs_mask)
    err_deg_obs_y = _dist_stats(orient_tot_deg, obs_y_mask)
    err_mm_obs_y = _dist_stats(pos_err_mm, obs_y_mask)
    err_tilt_deg = _dist_stats(tilt_err_deg, obs_mask)
    err_deg_body = _dist_stats(orient_tot_deg, body_mask)
    err_mm_body = _dist_stats(pos_err_mm, body_mask)

    # Locate overall max observable bone error for forensic traceability
    worst_obs_info: dict[str, Any] = {}
    if np.any(obs_mask):
        masked_deg = np.where(obs_mask, orient_tot_deg, -1.0)
        f_w, b_w = np.unravel_index(int(np.argmax(masked_deg)), masked_deg.shape)
        worst_obs_info = {
            "t_s": float(t_s[f_w]),
            "bone": BONE_NAMES[int(b_w)],
            "deg": float(orient_tot_deg[f_w, b_w]),
            "mm": float(pos_err_mm[f_w, b_w]),
        }

    # 100%-frame unmasked live bone jump/flip check (excluding rc reset windows)
    rc_jump = np.zeros(n, dtype=bool)
    rc_jump[1:] = rc[1:] != rc[:-1]
    rc_pad = rc_jump.copy()
    for r_i in np.where(rc_jump)[0]:
        t_cut = t_s[r_i]
        rc_pad[(t_s >= t_cut - 0.35) & (t_s <= t_cut + 0.35)] = True

    dR_live = np.zeros((n, 18), dtype=np.float64)
    dR_ref = np.zeros((n, 18), dtype=np.float64)
    axis_step_live_deg = np.zeros((n, 18), dtype=np.float64)
    if n >= 2:
        dR_live[1:] = geodesic_deg(live_rot[1:], live_rot[:-1])
        dR_ref[1:] = geodesic_deg(ref_rot[1:], ref_rot[:-1])
        bvec = live_tail[:, :18] - live_head[:, :18]
        bnrm = np.linalg.norm(bvec, axis=-1, keepdims=True)
        bdir = bvec / np.maximum(bnrm, 1e-8)
        dots = np.clip(np.sum(bdir[1:] * bdir[:-1], axis=-1), -1.0, 1.0)
        axis_step_live_deg[1:] = np.arccos(dots) * RAD2DEG

    # Flag any single-frame LIVE rotation jump >= 25 deg outside rc reset windows
    cand_mask = (~rc_pad[:, None]) & (dR_live >= FLIP_ROT_STEP_THRESH_DEG)
    unexplained_flips: list[dict[str, Any]] = []
    stock_constraint_flips: list[dict[str, Any]] = []
    explained_flips: list[dict[str, Any]] = []
    if np.any(cand_mask):
        for bi in range(18):
            fs = np.where(cand_mask[:, bi])[0]
            if fs.size == 0:
                continue
            splits = np.where(np.diff(t_s[fs]) > 1.0)[0] + 1
            for grp in np.split(fs, splits):
                pk_f = int(grp[int(np.argmax(dR_live[grp, bi]))])
                t0_g, t1_g = float(t_s[grp[0]]), float(t_s[grp[-1]])
                ctx = _classify_interval_cause(t0_g, t1_g, BONE_NAMES[bi], "FLIP", ref, live, events)
                ax_deg = float(axis_step_live_deg[pk_f, bi])
                d_live_pk = float(dR_live[pk_f, bi])
                rec = {
                    "t_s": float(t_s[pk_f]),
                    "t0_s": t0_g,
                    "t1_s": t1_g,
                    "bone": BONE_NAMES[bi],
                    "live_step_deg": round(d_live_pk, 2),
                    "ref_step_deg": round(float(dR_ref[pk_f, bi]), 2),
                    "axis_step_deg": round(ax_deg, 2),
                    "rc": int(rc[pk_f]),
                    **ctx,
                }
                if ctx["has_known_cause"]:
                    explained_flips.append(rec)
                else:
                    # Stock SlimeVR Constraint.kt:121-128 twistSwing branch cut at 180 deg:
                    # pure twist flip around bone axis (axis_step < 3 deg) >= 35 deg on constrained bones
                    # either in unmounted rc=0 or HMD-on-table E107 (or child bone following it)
                    ev_str = "|".join(ctx["events"])
                    is_stock_constraint = (
                        d_live_pk >= 35.0
                        and (ax_deg < max(3.0, float(dR_ref[pk_f, bi]) + 1.0) or bi in (14, 15, 8, 9, 10, 11))
                        and (ctx["unmounted_rc0"] or "safety_hmd_table" in ev_str or int(rc[pk_f]) == 0)
                    )
                    if is_stock_constraint:
                        rec["reasons"].append("stock_Constraint_kt_180_twist_branch_cut")
                        stock_constraint_flips.append(rec)
                    else:
                        unexplained_flips.append(rec)

    # 100%-frame unexplained lockup scan:
    # Live bone frozen (< 0.05 deg/frame) for >= 0.35 s while BOTH ref AND driving raw sensor move >= 10 deg (>= 15 deg/s)
    unexplained_lockups: list[dict[str, Any]] = []
    explained_lockups: list[dict[str, Any]] = []
    imu_raw_rot = ref.get("imu_raw_rot")
    hmd_raw_rot = ref.get("native_rot")
    for bi in range(18):
        if bi in (14, 15):
            # Lower arms follow disconnected/hand-tracked targets cleanly; upper arm covers IMU 7/8
            continue
        imu_k = BONE_TO_IMU[bi]
        if imu_k >= 0 and not ref["slot_present"][imu_k]:
            continue
        imu_ok = fresh[:, imu_k] if imu_k >= 0 else np.ones(n, dtype=bool)
        frozen_live = (dR_live[:, bi] < LOCKUP_LIVE_STEP_MAX_DEG) & (~rc_pad)
        suspect = frozen_live & (~bad_global) & imu_ok
        if not np.any(suspect):
            continue
        idx_s = np.where(suspect)[0]
        splits = np.where((np.diff(idx_s) > 1) | (np.diff(t_s[idx_s]) > 0.05))[0] + 1
        for grp in np.split(idx_s, splits):
            i0, i1 = int(grp[0]), int(grp[-1])
            dur = float(t_s[i1] - t_s[i0])
            if dur < LOCKUP_MIN_DUR_S:
                continue
            ref_arc_deg = float(geodesic_deg(ref_rot[i1, bi:bi + 1], ref_rot[i0, bi:bi + 1])[0])
            if ref_arc_deg < LOCKUP_REF_MOVE_MIN_DEG or (ref_arc_deg / dur) < 15.0:
                continue
            # Verify raw physical sensor actually rotated (not just ref interpolating across rc/dcs)
            if imu_k >= 0 and imu_raw_rot is not None:
                q_s = q_to_mat(np.asarray(imu_raw_rot[[idx[i0], idx[i1]], imu_k], dtype=np.float64))
                sensor_arc_deg = float(geodesic_deg(q_s[1:2], q_s[0:1])[0])
            elif hmd_raw_rot is not None:
                q_s = q_to_mat(np.asarray(hmd_raw_rot[[idx[i0], idx[i1]], 0], dtype=np.float64))
                sensor_arc_deg = float(geodesic_deg(q_s[1:2], q_s[0:1])[0])
            else:
                sensor_arc_deg = ref_arc_deg
            if sensor_arc_deg < LOCKUP_REF_MOVE_MIN_DEG or (sensor_arc_deg / dur) < 15.0:
                continue
            ctx = _classify_interval_cause(float(t_s[i0]), float(t_s[i1]), BONE_NAMES[bi], "LOCKUP", ref, live, events)
            rec = {
                "t0_s": float(t_s[i0]),
                "t1_s": float(t_s[i1]),
                "dur_s": round(dur, 3),
                "bone": BONE_NAMES[bi],
                "ref_arc_deg": round(ref_arc_deg, 2),
                "sensor_arc_deg": round(sensor_arc_deg, 2),
                **ctx,
            }
            if ctx["has_known_cause"]:
                explained_lockups.append(rec)
            else:
                unexplained_lockups.append(rec)

    max_live_step_all = float(np.max(dR_live[~rc_pad])) if np.any(~rc_pad) else 0.0
    live_step_40_count = int(np.sum((~rc_pad[:, None]) & (dR_live >= FLIP_45_THRESH_DEG)))

    return {
        "ref_nan_count": ref_nan,
        "live_nan_count": live_nan,
        "live_internal_stretch_mm": round(live_internal_stretch_mm, 6),
        "err_deg_all": err_deg_all,
        "err_mm_all": err_mm_all,
        "err_deg_obs_y": err_deg_obs_y,
        "err_mm_obs_y": err_mm_obs_y,
        "err_tilt_deg": err_tilt_deg,
        "err_deg_body": err_deg_body,
        "err_mm_body": err_mm_body,
        "worst_obs_bone": worst_obs_info,
        "max_live_step_deg_no_rc": round(max_live_step_all, 2),
        "n_live_step_ge_40deg_no_rc": live_step_40_count,
        "unexplained_flips": unexplained_flips,
        "stock_constraint_flips": stock_constraint_flips,
        "explained_flips": explained_flips[:12],
        "unexplained_lockups": unexplained_lockups,
        "explained_lockups": explained_lockups[:8],
    }


def _spike_worker(task: tuple[str, str, str, str, int, int, int]) -> dict[str, Any]:
    """Worker: run live jar replay, load cached ref, compare, and return compact per-recording summary."""
    bin_str, cache_str, jar_str, events_str, layout, stride, top_k = task
    bin_path = Path(bin_str)
    cache_dir = Path(cache_str)
    jar_path = Path(jar_str)
    events_path = Path(events_str) if events_str else None

    t0 = time.perf_counter()
    ref = load_or_build_reference(bin_path, cache_dir=cache_dir, force_rebuild=False, verbose=False)

    tmp_parent = DEFAULT_CACHE_DIR.parent if os.name != "nt" else None
    if tmp_parent is not None:
        tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="slime_spike_gate_", dir=tmp_parent) as tmpdir:
        tmp_bin = Path(tmpdir) / f"{bin_path.stem}_{layout}t.slimepose"
        live = run_live_jar_replay(bin_path, tmp_bin, layout=layout, stride=stride, jar_path=jar_path)

    events = _load_events_for_recording(events_path, ref["rec_id"])
    res = compare_live_and_reference(ref, live, events=events, top_k=max(top_k, 100))
    inv = scan_whole_frame_invariants(ref, live, events=events)

    # Annotate Top-K anomaly windows with forensic cause classification
    annotated_all: list[dict[str, Any]] = []
    for w in res["top_anomalies"]:
        ctx = _classify_interval_cause(w["t0_s"], w["t1_s"], w["bone"], w["channel"], ref, live, events)
        w2 = dict(w)
        w2["forensic"] = ctx
        annotated_all.append(w2)

    annotated_top = annotated_all[:top_k]
    top1_ranked = annotated_all[0] if annotated_all else None
    spike_wins = [w for w in annotated_all if w["channel"] == "SPIKE"]
    top1_spike = spike_wins[0] if spike_wins else None
    unexplained_spikes = [w for w in spike_wins if not w["forensic"]["has_known_cause"]]

    # Parse server_version from runner stdout ("ver=...")
    server_ver = "unknown"
    for tok in str(live.get("runner_stdout", "")).split():
        if tok.startswith("ver="):
            server_ver = tok[4:]
            break

    sf = res["stretch_and_floor"]
    out = {
        "recording": bin_path.name,
        "label": short_rec_label(bin_path.name),
        "rec_id": res["rec_id"],
        "layout": layout,
        "stride": stride,
        "n_frames": int(res["n_frames"]),
        "dur_s": round(float(res["dur_s"]), 3),
        "server_version": server_ver,
        "ref_algo_hash": res["ref_algo_hash"],
        "proportions_source": res["proportions_source"],
        "replay_wall_s": round(float(res["replay_wall_s"]), 2),
        "total_wall_s": round(float(time.perf_counter() - t0), 2),
        "ref_nan_count": inv["ref_nan_count"],
        "live_nan_count": inv["live_nan_count"],
        "ref_max_stretch_mm": round(float(sf["ref_max_stretch_mm"]), 6),
        "live_vs_ref_stretch_mm": round(float(sf["live_max_stretch_mm"]), 6),
        "live_internal_stretch_mm": inv["live_internal_stretch_mm"],
        "err_deg": inv["err_deg_all"],
        "err_mm": inv["err_mm_all"],
        "err_deg_obs_y": inv["err_deg_obs_y"],
        "err_mm_obs_y": inv["err_mm_obs_y"],
        "err_tilt_deg": inv["err_tilt_deg"],
        "err_deg_body": inv["err_deg_body"],
        "err_mm_body": inv["err_mm_body"],
        "worst_obs_bone": inv["worst_obs_bone"],
        "n_anom_windows": int(res["total_anomaly_windows"]),
        "top1_ranked": top1_ranked,
        "top1_spike": top1_spike,
        "n_unexplained_spike_windows": len(unexplained_spikes),
        "unexplained_spike_windows": unexplained_spikes[:5],
        "top_anomalies": annotated_top,
        "max_live_step_deg_no_rc": inv["max_live_step_deg_no_rc"],
        "n_live_step_ge_40deg_no_rc": inv["n_live_step_ge_40deg_no_rc"],
        "unexplained_flips": inv["unexplained_flips"],
        "stock_constraint_flips": inv["stock_constraint_flips"],
        "explained_flips": inv["explained_flips"],
        "unexplained_lockups": inv["unexplained_lockups"],
        "explained_lockups": inv["explained_lockups"],
        "raw_arm_diagnostics": res["raw_arm_diagnostics"],
    }
    del ref, live, res
    gc.collect()
    return out


def format_gate_table(records: list[dict[str, Any]]) -> str:
    """Render concise 22-recording continuous spike scan summary table."""
    hdr = (
        "Recording       | Dur(s)  | Deg (mean/p95/max)  | ObsY(m/p95) | Pos mm (mean/p95/max) | "
        "Stretch(mm) | Anom | Top-1 Ranked Spike/Window"
    )
    sep = "-" * len(hdr)
    lines = [hdr, sep]
    for r in records:
        ed = r["err_deg"]
        ey = r["err_deg_obs_y"]
        em = r["err_mm"]
        deg_s = f"{ed['mean']:5.1f}/{ed['p95']:5.1f}/{ed['max']:6.1f}"
        obsy_s = f"{ey['mean']:4.1f}/{ey['p95']:5.1f}"
        mm_s = f"{em['mean']:5.1f}/{em['p95']:5.1f}/{em['max']:6.1f}"
        st_mm = r["live_internal_stretch_mm"]
        t1 = r["top1_ranked"]
        if t1 is None:
            top_s = "NONE"
        else:
            reasons = ",".join(t1["forensic"]["reasons"][:2]) if t1["forensic"]["reasons"] else "UNEXPLAINED"
            top_s = (
                f"{t1['t_peak_s']:.1f}s {t1['bone']} {t1['channel']} "
                f"dur={t1['dur_s']:.2f}s val={t1['peak_val']:.1f}{t1['unit']} [{reasons}]"
            )
        lines.append(
            f"{r['label']:15s} | {r['dur_s']:7.1f} | {deg_s:19s} | {obsy_s:11s} | {mm_s:21s} | "
            f"{st_mm:11.6f} | {r['n_anom_windows']:4d} | {top_s}"
        )
    return "\n".join(lines)


def _cap_workers_for_memory(requested: int, n_tasks: int, phase: str) -> int:
    w, _ = bound_workers(requested, n_tasks)
    free_gb, _ = get_memory_gb()
    if free_gb is not None and phase == "scan":
        # Full 1M+ frame live-vs-ref comparison spikes ~12 GB on the largest capture.
        if free_gb < 70.0:
            mem_cap = max(1, int((free_gb - 10.0) // 10.0))
            w = min(w, mem_cap)
    return max(1, min(w, n_tasks))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Permanent Full-Corpus Continuous Live-vs-Reference Spike Gate"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Run all 22 curated recordings from events.csv (default).")
    mode.add_argument("--quick", action="store_true", help="Run 4 flagship recordings.")
    ap.add_argument("--recordings", nargs="+", default=None, help="Optional recording substring filters.")
    ap.add_argument("--include-uncurated", action="store_true", help="Include non-etalon captures in sessions_highrate/.")
    ap.add_argument("--layout", type=int, default=9, choices=(9, 6), help="Tracker layout (default: 9).")
    ap.add_argument("--stride", type=int, default=1, help="Replay frame stride (default: 1).")
    ap.add_argument("--workers", type=int, default=6, help="Max parallel workers (default: 6).")
    ap.add_argument("--top-k", type=int, default=12, help="Top-K anomaly windows retained per recording.")
    ap.add_argument("--cache-only", action="store_true", help="Pre-cache and verify .ref.npz files only.")
    ap.add_argument("--force-ref", action="store_true", help="Force rebuild all selected .ref.npz caches.")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help=f"Reference cache dir (default: {DEFAULT_CACHE_DIR}).")
    ap.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR, help=f"Sessions dir (default: {DEFAULT_SESSIONS_DIR}).")
    ap.add_argument("--events", type=Path, default=DEFAULT_EVENTS, help=f"Events CSV path (default: {DEFAULT_EVENTS}).")
    ap.add_argument("--jar", type=Path, default=DEFAULT_JAR, help=f"Compiled slimevr.jar path (default: {DEFAULT_JAR}).")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional output JSON report path.")
    args = ap.parse_args(argv)

    sessions_dir = resolve_input_path(args.sessions_dir)
    events_path = resolve_input_path(args.events)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jar_path = resolve_input_path(args.jar) if args.jar != DEFAULT_JAR else DEFAULT_JAR

    rec_paths, mode_name = discover_curated_recordings(
        sessions_dir=sessions_dir,
        events_path=events_path,
        quick=args.quick,
        patterns=args.recordings,
        include_uncurated=args.include_uncurated,
    )
    # Sort largest-first for optimal parallel load balance (print chronologically at end)
    rec_paths_work = sorted(rec_paths, key=lambda p: p.stat().st_size, reverse=True)
    cur_hash = compute_ref_algo_hash()

    t_wall0 = time.perf_counter()
    n_cache_workers = _cap_workers_for_memory(args.workers, len(rec_paths_work), "cache")
    print(
        f"[RefSpikeGate] Mode={mode_name} | Recordings={len(rec_paths)} | "
        f"ref_algo_hash={cur_hash[:12]} | cache_workers={n_cache_workers}"
    )

    # Phase 1: Pre-cache & verify all .ref.npz files
    t_cache0 = time.perf_counter()
    cache_tasks = [(str(p), str(cache_dir), bool(args.force_ref)) for p in rec_paths_work]
    cache_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_cache_workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(_cache_worker, t) for t in cache_tasks]
        for fut in as_completed(futs):
            cr = fut.result()
            cache_results.append(cr)
            tag = "BUILT" if cr["rebuilt"] else "HIT"
            print(
                f"  [Cache {tag:5s}] {cr['rec_id']} ({cr['n_frames']:,d}f, {cr['dur_s']:.1f}s) | "
                f"stretch={cr['max_bone_stretch_mm']:.6f}mm | nans={cr['nan_count']} | {cr['size_mb']:.1f}MB | {cr['wall_s']:.1f}s"
            )
    cache_results.sort(key=lambda x: x["rec_id"])
    cache_wall_s = time.perf_counter() - t_cache0
    tot_ref_nans = sum(r["nan_count"] for r in cache_results)
    max_ref_stretch = max((r["max_bone_stretch_mm"] for r in cache_results), default=0.0)
    print(
        f"[RefSpikeGate] Phase 1 Cache Verified: {len(cache_results)}/{len(rec_paths)} ready in {cache_wall_s:.2f}s | "
        f"maxRefStretch={max_ref_stretch:.6f} mm | totalRefNaNs={tot_ref_nans}"
    )
    if tot_ref_nans > 0 or max_ref_stretch >= STRETCH_GATE_MM:
        print("[RefSpikeGate] FAIL: Reference cache invariant violation!", file=sys.stderr)
        return 2

    if args.cache_only:
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "generated_utc": datetime.now(timezone.utc).isoformat(),
                        "mode": f"{mode_name}_cache_only",
                        "ref_algo_hash": cur_hash,
                        "cache_wall_s": round(cache_wall_s, 3),
                        "cache_records": cache_results,
                    },
                    indent=2,
                )
                + "\n",
                encoding="ascii",
            )
        return 0

    # Phase 2: Compile EtalonReplayRunner once, then run continuous live-vs-ref spike scan
    if not jar_path.is_file():
        raise FileNotFoundError(f"Compiled slimevr.jar not found: {jar_path}")
    javac_path, _, _ = find_jdk_tools(DEFAULT_SLIMEVR_DIR)
    ensure_runner_compiled(DEFAULT_RUNNER_JAVA, jar_path, DEFAULT_JAVA_CLASS_CACHE, javac_path)

    n_scan_workers = _cap_workers_for_memory(args.workers, len(rec_paths_work), "scan")
    print(
        f"[RefSpikeGate] Phase 2 Live-vs-Reference Scan: layout={args.layout}T stride={args.stride} "
        f"workers={n_scan_workers} jar={jar_path}"
    )
    t_scan0 = time.perf_counter()
    scan_tasks = [
        (str(p), str(cache_dir), str(jar_path), str(events_path), args.layout, args.stride, args.top_k)
        for p in rec_paths_work
    ]
    scan_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_scan_workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(_spike_worker, t) for t in scan_tasks]
        for fut in as_completed(futs):
            sr = fut.result()
            scan_results.append(sr)
            ed, em = sr["err_deg"], sr["err_mm"]
            print(
                f"  [Scan DONE] {sr['label']:15s} | {sr['n_frames']:7,d}f {sr['dur_s']:7.1f}s | "
                f"deg={ed['mean']:.1f}/{ed['p95']:.1f}/{ed['max']:.1f} | "
                f"mm={em['mean']:.1f}/{em['p95']:.1f}/{em['max']:.1f} | "
                f"stretch={sr['live_internal_stretch_mm']:.6f}mm | nans={sr['live_nan_count']}+{sr['ref_nan_count']} | "
                f"anom={sr['n_anom_windows']} | unexpFlip={len(sr['unexplained_flips'])} | "
                f"unexpLock={len(sr['unexplained_lockups'])} | {sr['total_wall_s']:.1f}s"
            )
    scan_results.sort(key=lambda x: x["recording"])
    scan_wall_s = time.perf_counter() - t_scan0
    total_wall_s = time.perf_counter() - t_wall0

    tot_frames = sum(r["n_frames"] for r in scan_results)
    tot_dur_s = sum(r["dur_s"] for r in scan_results)
    tot_live_nan = sum(r["live_nan_count"] for r in scan_results)
    tot_ref_nan = sum(r["ref_nan_count"] for r in scan_results)
    max_live_stretch = max((r["live_internal_stretch_mm"] for r in scan_results), default=0.0)
    tot_unexp_flips = sum(len(r["unexplained_flips"]) for r in scan_results)
    tot_stock_constraint_flips = sum(len(r["stock_constraint_flips"]) for r in scan_results)
    tot_unexp_lockups = sum(len(r["unexplained_lockups"]) for r in scan_results)
    tot_anom = sum(r["n_anom_windows"] for r in scan_results)
    tot_unexplained_top1 = sum(
        1 for r in scan_results
        if r["top1_ranked"] is not None and not r["top1_ranked"]["forensic"]["has_known_cause"]
    )
    tot_unexplained_spikes = sum(r["n_unexplained_spike_windows"] for r in scan_results)

    gate_clean = (
        tot_live_nan == 0
        and tot_ref_nan == 0
        and max_live_stretch < STRETCH_GATE_MM
        and max_ref_stretch < STRETCH_GATE_MM
        and tot_unexp_flips == 0
        and tot_unexp_lockups == 0
        and tot_unexplained_top1 == 0
        and tot_unexplained_spikes == 0
    )
    verdict = "CLEAN" if gate_clean else "SPIKE-FOUND"

    print()
    print(format_gate_table(scan_results))
    print()
    print(
        f"[RefSpikeGate] VERDICT={verdict} | {len(scan_results)}/{len(rec_paths)} recs | "
        f"{tot_frames:,d} frames ({tot_dur_s / 3600.0:.2f} hr) | "
        f"liveNaN={tot_live_nan} refNaN={tot_ref_nan} | "
        f"maxLiveStretch={max_live_stretch:.6f}mm maxRefStretch={max_ref_stretch:.6f}mm | "
        f"ikFlips={tot_unexp_flips} stockConstraintFlips={tot_stock_constraint_flips} "
        f"unexplainedLockups={tot_unexp_lockups} "
        f"unexplainedSpikes={tot_unexplained_spikes} unexplainedTop1={tot_unexplained_top1} totalAnom={tot_anom} | "
        f"cacheWall={cache_wall_s:.2f}s scanWall={scan_wall_s:.2f}s totalWall={total_wall_s:.2f}s"
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode_name,
            "layout": args.layout,
            "stride": args.stride,
            "ref_algo_hash": cur_hash,
            "verdict": verdict,
            "slimevr_git": git_info(DEFAULT_SLIMEVR_DIR),
            "ik_repo_git": git_info(PROJ_ROOT),
            "summary": {
                "n_recordings": len(scan_results),
                "total_frames": tot_frames,
                "total_dur_s": round(tot_dur_s, 3),
                "total_hours": round(tot_dur_s / 3600.0, 4),
                "cache_wall_s": round(cache_wall_s, 3),
                "scan_wall_s": round(scan_wall_s, 3),
                "total_wall_s": round(total_wall_s, 3),
                "live_nan_count": tot_live_nan,
                "ref_nan_count": tot_ref_nan,
                "max_live_internal_stretch_mm": max_live_stretch,
                "max_ref_stretch_mm": max_ref_stretch,
                "unexplained_flips": tot_unexp_flips,
                "stock_constraint_flips": tot_stock_constraint_flips,
                "unexplained_lockups": tot_unexp_lockups,
                "unexplained_spikes": tot_unexplained_spikes,
                "unexplained_top1": tot_unexplained_top1,
                "total_anom_windows": tot_anom,
            },
            "cache_records": cache_results,
            "recordings": scan_results,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
        print(f"[RefSpikeGate] Saved JSON report -> {args.json_out}")

    return 0 if gate_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
