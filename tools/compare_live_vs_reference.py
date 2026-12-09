"""Whole-Skeleton Live-vs-Reference Z-Score Anomaly & Continuous KPI Comparator (Library + CLI).

Replays the compiled `SlimeVR-Server/dist/slimevr.jar` via `tools/EtalonReplayRunner.java`
(`--dump-live-pose`) at native rate (`stride=1`), loads or builds the self-consistent full-rate
offline Reference via `tools/offline_pose_reconstructor.py`, and computes both the 6-metric
Radar-SNR scorecard across all 18 skeleton bones and the continuous Radar/Kalman KPI suite
(`KPI-1..KPI-9` & structural `KPI-11`) supporting both `SLIMELV1` and `SLIMELV2` binary dumps
and `.ref.npz` v1/v2 observability masks.

Zero scratch-directory imports. Pure ASCII.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from continuous_curve_eval import (  # noqa: E402
    _build_exclude_mask_safe,
    _load_timeline_safe,
    build_equalize_seed_from_ref,
    diff_continuous_time_series,
    evaluate_continuous_curves,
    format_continuous_curve_summary,
)
from forensic_reconstruct import EDGES, RAD2DEG, geodesic_deg, project_so3, q_to_mat, rot_y_mat, vertical_yaw_rad, wrap_deg, wrap_rad, zp_filtfilt_exact  # noqa: E402
from offline_pose_reconstructor import (  # noqa: E402
    BONE_NAMES,
    load_or_build_reference,
    so3_log_vec,
)
from ref_cache_lookup import resolve_existing_reference_cache_path  # noqa: E402
from run_etalon_check import (  # noqa: E402
    DEFAULT_CACHE_DIR as DEFAULT_JAVA_CLASS_CACHE,
    DEFAULT_EVENTS,
    DEFAULT_JAR,
    DEFAULT_RUNNER_JAVA,
    DEFAULT_SLIMEVR_DIR,
    build_replay_jvm_flags,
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

SLOT_NAMES: tuple[str, ...] = ("HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA")
EDGE_NAMES: tuple[str, ...] = tuple(ed[3] for ed in EDGES)
# (effector_label, bone_idx, imu_slot, computed_leg_idx)
EFFECTOR_SPECS: tuple[tuple[str, int, int, int], ...] = (
    ("HIP", 5, 0, 0),
    ("L_KNEE", 6, 3, 1),
    ("R_KNEE", 7, 4, 2),
    ("L_FOOT", 10, 5, 3),
    ("R_FOOT", 11, 6, 4),
    ("L_WRIST", 14, 7, -1),
    ("R_WRIST", 15, 8, -1),
)

# Per-frame SLIMELV1 binary layout (824 bytes, little-endian)
_DUMP_DTYPE_V1 = np.dtype([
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
assert _DUMP_DTYPE_V1.itemsize == 824

# Per-frame SLIMELV2 binary layout (1288 bytes, little-endian)
_DUMP_DTYPE_V2 = np.dtype(
    _DUMP_DTYPE_V1.descr + [
        ("u_hat_live", "<f4", (8, 6)),
        ("edge_min_eig", "<f4", (9,)),
        ("online_mount_deg", "<f4", (7,)),
        ("seated_applied_deg", "<f4", (9,)),
        ("seated_est_dpm", "<f4", (9,)),
        ("hd_weight", "<f4", (9,)),
        ("svf_node_info", "<f4", (9,)),
        ("computed_leg_pos", "<f4", (5, 3)),
        ("leg_tweaks_blend", "<f4"),
    ]
)
assert _DUMP_DTYPE_V2.itemsize == 1288


def load_live_pose_bin(dump_path: str | Path, gate_mode: bool = False) -> dict[str, Any]:
    """Read `SLIMELV2` (1288 B/f) or legacy `SLIMELV1` (824 B/f) via zero-copy memmap."""
    p = Path(dump_path)
    file_sz = p.stat().st_size
    if file_sz < 32:
        raise ValueError(f"Live pose dump too small: {p} ({file_sz} B)")
    with p.open("rb") as f:
        hdr = f.read(32)
    magic = hdr[:8].decode("ascii", errors="replace")
    ver, rec_bytes, n_bones, n_imus, layout, stride = [int(x) for x in np.frombuffer(hdr[8:32], dtype="<i4")]
    if n_bones != 18 or n_imus != 9:
        raise ValueError(f"Unsupported skeleton dims in {p}: bones={n_bones} imus={n_imus}")
    if magic == "SLIMELV2":
        if ver != 2 or rec_bytes != 1288:
            raise ValueError(f"Unsupported SLIMELV2 header in {p}: ver={ver} rec={rec_bytes}")
        dtype = _DUMP_DTYPE_V2
        has_v2 = True
    elif magic == "SLIMELV1":
        if ver != 1 or rec_bytes != 824:
            raise ValueError(f"Unsupported SLIMELV1 header in {p}: ver={ver} rec={rec_bytes}")
        dtype = _DUMP_DTYPE_V1
        has_v2 = False
    else:
        raise ValueError(f"Invalid magic {magic!r} in {p} (expected SLIMELV2 or SLIMELV1)")

    payload_bytes = file_sz - 32
    if payload_bytes % rec_bytes != 0:
        raise ValueError(f"Truncated {magic} payload in {p}: {payload_bytes} B not divisible by {rec_bytes}")
    n_frames = payload_bytes // rec_bytes

    mm: np.memmap | None = None
    if n_frames > 0:
        mm = np.memmap(p, dtype=dtype, mode="r", offset=32, shape=(n_frames,))
        arr: Any = mm
    else:
        arr = np.empty(0, dtype=dtype)

    try:
        # Single-pass IEEE-754 non-finite check directly on native float32/float64 fields
        # (bit-identical to checking float64 copies; covers all 16 live float fields).
        raw_nans = 0
        nan_fields: tuple[str, ...] = ("t_s", "bones", "applied_yaw_deg", "target_yaw_deg", "floor_gain")
        if has_v2:
            nan_fields = nan_fields + (
                "u_hat_live",
                "edge_min_eig",
                "online_mount_deg",
                "seated_applied_deg",
                "seated_est_dpm",
                "hd_weight",
                "svf_node_info",
                "computed_leg_pos",
                "leg_tweaks_blend",
            )
        for fk in nan_fields:
            raw_nans += int(np.sum(~np.isfinite(arr[fk])))

        bones = arr["bones"].astype(np.float64, copy=True)
        out: dict[str, Any] = {
            "magic": magic,
            "version": int(ver),
            "has_v2": bool(has_v2),
            "n_frames": int(n_frames),
            "layout": int(layout),
            "stride": int(stride),
            "t_s": arr["t_s"].astype(np.float64, copy=True),
            "frame_idx": arr["frame_idx"].astype(np.int32, copy=True),
            "rc": arr["rc"].astype(np.int32, copy=True),
            "head_pos": bones[:, :, 0:3],
            "tail_pos": bones[:, :, 3:6],
            "quat_xyzw": bones[:, :, 6:10],
            "applied_yaw_deg": arr["applied_yaw_deg"].astype(np.float64, copy=True),
            "target_yaw_deg": arr["target_yaw_deg"].astype(np.float64, copy=True),
            "ah_state_code": arr["ah_state_code"].astype(np.int32, copy=True),
            "live_flags": arr["live_flags"].astype(np.int32, copy=True),
            "floor_gain": None if gate_mode else arr["floor_gain"].astype(np.float64, copy=True),
            "n_green": None if gate_mode else arr["n_green"].astype(np.int32, copy=True),
            "u_hat_live": arr["u_hat_live"].astype(np.float64, copy=True) if has_v2 else None,
            "edge_min_eig": arr["edge_min_eig"].astype(np.float64, copy=True) if has_v2 else None,
            "online_mount_deg": arr["online_mount_deg"].astype(np.float64, copy=True) if has_v2 else None,
            "seated_applied_deg": arr["seated_applied_deg"].astype(np.float64, copy=True) if has_v2 else None,
            "seated_est_dpm": arr["seated_est_dpm"].astype(np.float64, copy=True) if has_v2 else None,
            "hd_weight": arr["hd_weight"].astype(np.float64, copy=True) if has_v2 else None,
            "svf_node_info": None if (gate_mode or not has_v2) else arr["svf_node_info"].astype(np.float64, copy=True),
            "computed_leg_pos": arr["computed_leg_pos"].astype(np.float64, copy=True) if has_v2 else None,
            "leg_tweaks_blend": None if (gate_mode or not has_v2) else arr["leg_tweaks_blend"].astype(np.float64, copy=True),
            "status_json": None,
            "_precomputed_live_nans": int(raw_nans),
        }
    finally:
        # Release Windows file handle immediately so TemporaryDirectory unlink never hits WinError 32.
        if mm is not None:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
            del mm

    status_path = Path(str(p) + ".status.json")
    if status_path.is_file():
        try:
            out["status_json"] = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            out["status_json"] = None
    return out


def load_live_pose_dump(dump_path: str | Path, gate_mode: bool = False) -> dict[str, Any]:
    """Backward-compatible alias for `load_live_pose_bin` (reads `SLIMELV2` and `SLIMELV1`)."""
    return load_live_pose_bin(dump_path, gate_mode=gate_mode)


def _resolve_default_replay_threads(replay_threads: int | None) -> int:
    if replay_threads is not None:
        return max(1, min(3, int(replay_threads)))
    env_t = os.environ.get("SHARK_REPLAY_THREADS", "").strip()
    if env_t:
        try:
            return max(1, min(3, int(env_t)))
        except ValueError:
            pass
    return 3


def _install_sigterm_handler() -> None:
    """Install a main-thread SIGTERM handler raising SystemExit(128 + signum) for clean unwinding."""
    if not hasattr(signal, "SIGTERM"):
        return
    if threading.current_thread() is not threading.main_thread():
        return

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + int(signum))

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except (ValueError, OSError):
        pass


def _terminate_child_process(proc: subprocess.Popen[Any], grace_s: float = 3.0) -> None:
    """Terminate a child subprocess cleanly, escalating to kill after grace_s."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    except BaseException:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.0)
        except BaseException:
            pass
        raise
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except BaseException:
        pass


def run_live_jar_replay(
    slimebin_path: Path,
    dump_out_path: Path,
    layout: int = 9,
    stride: int = 1,
    jar_path: Path = DEFAULT_JAR,
    runner_java: Path = DEFAULT_RUNNER_JAVA,
    class_cache_dir: Path = DEFAULT_JAVA_CLASS_CACHE,
    slimevr_dir: Path = DEFAULT_SLIMEVR_DIR,
    replay_threads: int | None = None,
    concurrent_jvms: int = 1,
    jvm_props: list[str] | None = None,
    gate_mode: bool = False,
) -> dict[str, Any]:
    """Compile EtalonReplayRunner if needed and replay `slimevr.jar` to write `SLIMELV2`/`SLIMELV1` dump."""
    if not jar_path.is_file():
        raise FileNotFoundError(f"Compiled jar not found: {jar_path}")
    javac_path, java_path, _ = find_jdk_tools(slimevr_dir)
    ensure_runner_compiled(runner_java, jar_path, class_cache_dir, javac_path)

    t_eff = _resolve_default_replay_threads(replay_threads)
    jvm_flags = build_replay_jvm_flags(
        replay_threads=t_eff,
        concurrent_jvms=concurrent_jvms,
        heap_max_mb=1024 if t_eff > 1 else 768,
        heap_init_mb=256,
        extra_jvm_props=jvm_props,
    )
    cp = f"{class_cache_dir}{os.pathsep}{jar_path}"
    cmd = [
        str(java_path),
        *jvm_flags,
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
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        stdout, stderr = proc.communicate()
    except BaseException:
        try:
            _terminate_child_process(proc, grace_s=3.0)
        finally:
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except (OSError, ValueError):
                        pass
        raise
    if proc.returncode != 0:
        raise RuntimeError(
            f"EtalonReplayRunner --dump-live-pose failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )
    if not dump_out_path.is_file():
        raise FileNotFoundError(f"Expected live pose dump missing: {dump_out_path}")
    live = load_live_pose_bin(dump_out_path, gate_mode=gate_mode)
    live["replay_wall_s"] = float(time.perf_counter() - t0)
    live["runner_stdout"] = stdout.strip()
    live["engine"] = "java"
    return live


def run_live_python_replay(
    slimebin_path: Path,
    dump_out_path: Path,
    layout: int = 9,
    stride: int = 1,
    gate_mode: bool = False,
    bg_ref_enabled: bool = True,
    no_leg_tweaks: bool = False,
    num_threads: int | None = None,
) -> dict[str, Any]:
    """Run in-process `shark_py` Etalon replay (zero Java subprocess) and load `SLIMELV2` dump."""
    if num_threads not in (None, 1, 3):
        raise ValueError(f"Python replay supports num_threads=1 or 3, got {num_threads}")
    if str(PROJ_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJ_ROOT))
    from shark_py.io.replay_runner import EtalonReplayConfig, run_etalon_replay

    dump_out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cfg_kwargs: dict[str, Any] = {
        "slimebin_path": slimebin_path,
        "dump_live_pose_path": dump_out_path,
        "stride": int(stride),
        "layout": int(layout),
        "no_leg_tweaks": bool(no_leg_tweaks),
        "bg_ref_enabled": bool(bg_ref_enabled),
        "profile_stages": False,
    }
    if num_threads is not None:
        cfg_kwargs["num_threads"] = int(num_threads)
    cfg = EtalonReplayConfig(**cfg_kwargs)
    report = run_etalon_replay(cfg)
    wall_s = float(time.perf_counter() - t0)
    if not dump_out_path.is_file():
        raise FileNotFoundError(f"Expected python live pose dump missing: {dump_out_path}")
    live = load_live_pose_bin(dump_out_path, gate_mode=gate_mode)
    live["replay_wall_s"] = wall_s
    server_ver = str(report.get("server_version", "shark_py"))
    live["runner_stdout"] = (
        f"ETALON_OK engine=python ver={server_ver} frames={int(live['n_frames'])} wall={wall_s:.2f}s"
    )
    live["engine"] = "python"
    live["mode"] = "normal"
    return live


def run_live_python_eq0_replay(
    slimebin_path: Path,
    dump_out_path: Path,
    ref: dict[str, Any] | None = None,
    *,
    seed_data: dict[str, Any] | None = None,
    seed_json_path: Path | None = None,
    layout: int | None = None,
    t_start_s: float = 0.0,
    gate_mode: bool = False,
    bg_ref_enabled: bool = True,
    no_leg_tweaks: bool = False,
    num_threads: int | None = None,
) -> dict[str, Any]:
    """Run in-process `shark_py` Equalize (`run_ref_seeded_replay`) and load `SLIMELV2` dump."""
    if num_threads not in (None, 1, 3):
        raise ValueError(f"Python replay supports num_threads=1 or 3, got {num_threads}")
    if str(PROJ_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJ_ROOT))
    from shark_py.io.replay_runner import RefSeededReplayConfig, run_ref_seeded_replay

    eff_seed = seed_data
    if eff_seed is None and seed_json_path is None:
        if ref is None:
            raise ValueError("ref, seed_data, or seed_json_path is required for eq0 replay")
        eff_seed = build_equalize_seed_from_ref(
            ref,
            slimebin_path=slimebin_path,
            t_start_s=float(t_start_s),
            layout=layout,
        )

    dump_out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cfg_kwargs: dict[str, Any] = {
        "slimebin_path": slimebin_path,
        "dump_live_pose_path": dump_out_path,
        "seed_json_path": seed_json_path,
        "seed_data": eff_seed,
        "no_leg_tweaks": bool(no_leg_tweaks),
        "bg_ref_enabled": bool(bg_ref_enabled),
        "profile_stages": False,
    }
    if num_threads is not None:
        cfg_kwargs["num_threads"] = int(num_threads)
    cfg = RefSeededReplayConfig(**cfg_kwargs)
    report = run_ref_seeded_replay(cfg)
    wall_s = float(time.perf_counter() - t0)
    if not dump_out_path.is_file():
        raise FileNotFoundError(f"Expected python eq0 live pose dump missing: {dump_out_path}")
    live = load_live_pose_bin(dump_out_path, gate_mode=gate_mode)
    live["replay_wall_s"] = wall_s
    server_ver = str(report.get("server_version", "shark_py"))
    live["runner_stdout"] = (
        f"ETALON_OK engine=python mode=eq0 ver={server_ver} frames={int(live['n_frames'])} wall={wall_s:.2f}s"
    )
    live["engine"] = "python"
    live["mode"] = "eq0"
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


def _ref_has(ref: dict[str, Any], key: str) -> bool:
    return key in ref and ref[key] is not None


def compute_bone_snr_masks(ref: dict[str, Any], layout: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-bone (N, 18) continuous green/red observability SNR (`obs_yaw_b`, `obs_pose_b`, `sigma_yaw_b`)."""
    n = int(ref["n_frames"])
    obs_yaw = np.asarray(ref["obs_yaw"], dtype=np.float64) if _ref_has(ref, "obs_yaw") else np.zeros((n, 9), dtype=np.float64)
    obs_pose = np.asarray(ref["obs_pose"], dtype=np.float64) if _ref_has(ref, "obs_pose") else np.ones((n, 9), dtype=np.float64)
    sig_yaw = np.asarray(ref["sigma_yaw_deg"], dtype=np.float64) if _ref_has(ref, "sigma_yaw_deg") else np.full((n, 9), 45.0, dtype=np.float64)
    slot_present = np.asarray(ref["slot_present"], dtype=bool)
    bad_global = np.asarray(ref["bad_global"], dtype=bool) if _ref_has(ref, "bad_global") else np.zeros(n, dtype=bool)
    if _ref_has(ref, "pause_tracking"):
        bad_global = bad_global | np.asarray(ref["pause_tracking"], dtype=bool)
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


def build_cusum_plan(dt: np.ndarray, rc: np.ndarray, block_size: int = 256) -> dict[str, Any]:
    """Precompute shared decay blocks & reset-free segment tables once for all 89 channels."""
    n = len(dt)
    dec = np.exp(-np.clip(dt, 1e-4, 0.25) / 1.8)
    reset_mask = np.zeros(n, dtype=bool)
    if n > 1:
        reset_mask[1:] = (rc[1:] != rc[:-1]) | (dt[1:] > 0.15)
    reset_idx = np.flatnonzero(reset_mask)
    starts = np.concatenate(([0], reset_idx))
    ends = np.concatenate((reset_idx, [n]))

    segs: list[dict[str, Any]] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        m = e - s
        if m <= 0:
            continue
        n_blk = (m + block_size - 1) // block_size
        pad = n_blk * block_size - m
        d_seg = dec[s:e]
        d_pad = np.pad(d_seg, (0, pad), constant_values=1.0) if pad else d_seg
        d_2d = d_pad.reshape(n_blk, block_size)
        P = np.cumprod(d_2d, axis=1)
        inv_P = 1.0 / P
        A_list = P[:, -1].tolist()
        segs.append({
            "s": s,
            "e": e,
            "m": m,
            "n_blk": n_blk,
            "pad": pad,
            "P": P,
            "inv_P": inv_P,
            "A_list": A_list,
        })
    return {"n": n, "block_size": block_size, "segs": segs}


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
    plan: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run vectorized chunked leaky CUSUM on normalized Z-score sequence and return anomaly intervals."""
    n = len(t_s)
    if n < 3:
        return []
    z_clean = np.where((snr_sig >= 0.50) & np.isfinite(z_sig), z_sig, 0.0)
    active = z_clean >= z_peak_thresh
    if not np.any(active):
        return []

    # Group contiguous active indices into intervals, merging gaps <= merge_gap_s within same rc
    idx = np.flatnonzero(active)
    splits = np.flatnonzero(
        (np.diff(t_s[idx]) > merge_gap_s) | (rc[idx[1:]] != rc[idx[:-1]])
    ) + 1
    groups = np.split(idx, splits)

    # Filter candidate groups first so we skip CUSUM completely if no window passes duration/spike gate
    kept: list[tuple[np.ndarray, int, int, float, int, float]] = []
    for g in groups:
        i0, i1 = int(g[0]), int(g[-1])
        dur = float(t_s[i1] - t_s[i0])
        pk_local = int(g[int(np.argmax(z_clean[g]))])
        pk_z = float(z_clean[pk_local])
        if dur < min_dur_s and (channel != "SPIKE" or pk_z < 4.5):
            continue
        kept.append((g, i0, i1, dur, pk_local, pk_z))
    if not kept:
        return []

    if plan is None:
        plan = build_cusum_plan(dt, rc, block_size=256)

    # Evaluate exact vectorized leaky CUSUM only on reset-free segments containing kept windows
    max_need = max(x[2] for x in kept)
    b_all = np.maximum(0.0, z_clean - k_ref) * dt
    cusum = np.zeros(n, dtype=np.float64)
    block_size = plan["block_size"]
    kept_ranges = [(x[1], x[2]) for x in kept]

    for seg in plan["segs"]:
        s, e, m = seg["s"], seg["e"], seg["m"]
        if s > max_need:
            break
        if not any(i0 < e and i1 >= s for i0, i1 in kept_ranges):
            continue
        b_seg = b_all[s:e]
        if not np.any(b_seg > 0.0):
            continue
        n_blk = seg["n_blk"]
        pad = seg["pad"]
        b_pad = np.pad(b_seg, (0, pad)) if pad else b_seg
        b_2d = b_pad.reshape(n_blk, block_size)
        P = seg["P"]
        inv_P = seg["inv_P"]
        c_loc = P * np.cumsum(b_2d * inv_P, axis=1)
        if n_blk > 1:
            A_list = seg["A_list"]
            B_list = c_loc[:, -1].tolist()
            carries = np.empty(n_blk, dtype=np.float64)
            carry = 0.0
            carries[0] = 0.0
            for bi_k in range(n_blk - 1):
                carry = carry * A_list[bi_k] + B_list[bi_k]
                carries[bi_k + 1] = carry
            c_loc += carries[:, None] * P
        cusum[s:e] = c_loc.ravel()[:m]

    windows: list[dict[str, Any]] = []
    for g, i0, i1, dur, pk_local, pk_z in kept:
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
    m = np.asarray(mask, dtype=bool) & np.isfinite(vals)
    if not np.any(m):
        return {"n": 0, "med": None, "p95": None, "max": None}
    v = vals[m]
    return {
        "n": int(len(v)),
        "med": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
    }


def _err_stats(vals: np.ndarray, mask: np.ndarray, signed: bool = True) -> dict[str, Any]:
    """Compute (n, mean [signed if signed else mag], sigma, p95 [|e|], max [|e|])."""
    m = np.asarray(mask, dtype=bool) & np.isfinite(vals)
    n_ok = int(np.sum(m))
    if n_ok == 0:
        return {"n": 0, "mean": None, "sigma": None, "p95": None, "max": None}
    v = np.asarray(vals[m], dtype=np.float64)
    av = np.abs(v)
    mu = float(np.mean(v)) if signed else float(np.mean(av))
    sig = float(np.std(v))
    return {
        "n": n_ok,
        "mean": round(mu, 4),
        "sigma": round(sig, 4),
        "p95": round(float(np.percentile(av, 95)), 4),
        "max": round(float(np.max(av)), 4),
    }


def _lock_lat_stats(latencies_s: list[float]) -> dict[str, float | None]:
    if not latencies_s:
        return {"p50": None, "p95": None, "max": None}
    a = np.asarray(latencies_s, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"p50": None, "p95": None, "max": None}
    return {
        "p50": round(float(np.percentile(a, 50)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "max": round(float(np.max(a)), 3),
    }


def _unpack_live_flags(live_flags: np.ndarray) -> dict[str, np.ndarray]:
    u = np.asarray(live_flags, dtype=np.int64) & 0xFFFFFFFF
    return {
        "spine": (u & (1 << 0)) != 0,
        "all_green": (u & (1 << 1)) != 0,
        "locked_green": (u & (1 << 2)) != 0,
        "edge_green": np.stack([((u & (1 << (3 + e))) != 0) for e in range(9)], axis=1),
        "svf_band_ok": (u & (1 << 12)) != 0,
        "edge_slip": np.stack([((u & (1 << (13 + e))) != 0) for e in range(9)], axis=1),
        "recenter_stab": (u & (1 << 22)) != 0,
        "leg_tweaks_stand": (u & (1 << 23)) != 0,
        "hmd_lost": (u & (1 << 24)) != 0,
        "seated": (u & (1 << 25)) != 0,
        "online_mount_active": (u & (1 << 26)) != 0,
        "pose_guard": (u & (1 << 27)) != 0,
        "shift": (u & (1 << 28)) != 0,
        "swap": (u & (1 << 29)) != 0,
    }


def _find_true_bouts(
    t_s: np.ndarray,
    rc: np.ndarray,
    mask: np.ndarray,
    min_dur_s: float,
    max_gap_s: float = 0.35,
) -> list[tuple[int, int]]:
    """Return contiguous (i0, i1) inclusive index spans where `mask` holds for >= `min_dur_s`."""
    idx = np.where(np.asarray(mask, dtype=bool))[0]
    if len(idx) < 2:
        return []
    splits = np.where((np.diff(t_s[idx]) > max_gap_s) | (rc[idx[1:]] != rc[idx[:-1]]))[0] + 1
    out: list[tuple[int, int]] = []
    for g in np.split(idx, splits):
        i0, i1 = int(g[0]), int(g[-1])
        if float(t_s[i1] - t_s[i0]) >= min_dur_s:
            out.append((i0, i1))
    return out


def _first_sustained_true(t_seg: np.ndarray, ok_seg: np.ndarray, hold_s: float) -> int | None:
    """Return earliest local index where `ok_seg` remains continuously True for >= `hold_s`."""
    ok_b = np.asarray(ok_seg, dtype=bool)
    n_seg = ok_b.size
    if n_seg == 0 or not np.any(ok_b):
        return None
    padded = np.empty(n_seg + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = ok_b
    padded[-1] = False
    diff = np.diff(padded.view(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    durs = t_seg[ends] - t_seg[starts]
    hits = np.flatnonzero(durs >= hold_s)
    if hits.size == 0:
        return None
    return int(starts[int(hits[0])])


def _slice_ref_arr(arr: np.ndarray, idx: np.ndarray, is_id: bool, dtype: Any) -> np.ndarray:
    """Avoid double-copy on identity idx or float32->float64 upcast before strided indexing."""
    if is_id:
        return np.asarray(arr, dtype=dtype)
    return np.asarray(arr[idx], dtype=dtype)


def _hmd_forward_yaw_rad(rot_mat: np.ndarray) -> np.ndarray:
    """Match IkMath.hmdYawRad / offline_pose_reconstructor._hmd_yaw_rad_array."""
    fx, fz = -rot_mat[:, 0, 2], -rot_mat[:, 2, 2]
    hn = np.hypot(fx, fz)
    ux, uz = rot_mat[:, 0, 1], rot_mat[:, 2, 1]
    yaw_fwd = np.arctan2(-fx, -fz)
    yaw_fb = np.arctan2(-ux, -uz)
    return wrap_rad(np.where(hn >= 0.25, yaw_fwd, yaw_fb))


def _load_resets_jsonl(ref: dict[str, Any]) -> dict[int, dict[str, Any]]:
    candidates: list[Path] = []
    slimebin_str = ref.get("slimebin_path")
    if slimebin_str:
        bp = Path(str(slimebin_str))
        candidates.append(bp.with_name(bp.stem + "_resets.jsonl"))
    rec_id = str(ref.get("rec_id", ""))
    if rec_id:
        stem = Path(rec_id).stem
        candidates.append(PROJ_ROOT / "sessions_highrate" / f"{stem}_resets.jsonl")
    for p in candidates:
        if p.is_file():
            out: dict[int, dict[str, Any]] = {}
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                try:
                    obj = json.loads(ln_s)
                    if "resetCounter" in obj:
                        out[int(obj["resetCounter"])] = obj
                except Exception:
                    continue
            return out
    return {}


def _extract_ref_context(
    ref: dict[str, Any],
    idx: np.ndarray,
    layout: int,
    *,
    is_id: bool = False,
    t_s: np.ndarray | None = None,
    ref_rot: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract reference masks & derived context with graceful v1/v2 `.ref.npz` fallback."""
    n_ref = int(ref["n_frames"])
    n = len(idx)
    is_6t = (layout == 6) or bool(ref.get("mode_6t", False))
    slot_present = np.asarray(ref["slot_present"], dtype=bool)
    active_slot_mask = slot_present.copy()
    if is_6t:
        active_slot_mask[1] = False
        active_slot_mask[7:9] = False

    active_edge_mask = np.zeros(8, dtype=bool)
    for ei, (_, pe, ce, _) in enumerate(EDGES[:8]):
        active_edge_mask[ei] = bool(active_slot_mask[pe] and active_slot_mask[ce])

    active_bone_mask = np.ones(18, dtype=bool)
    for bi, sk in ((4, 1), (6, 3), (7, 4), (8, 5), (9, 6), (10, 5), (11, 6), (12, 7), (13, 8), (14, 7), (15, 8)):
        if bi == 4 and is_6t:
            active_bone_mask[bi] = bool(active_slot_mask[0] and active_slot_mask[2])
        else:
            active_bone_mask[bi] = bool(active_slot_mask[sk])
    active_bone_mask[16] = bool(active_slot_mask[3] and active_slot_mask[5])
    active_bone_mask[17] = bool(active_slot_mask[4] and active_slot_mask[6])
    active_joint_mask = np.array([bool(active_bone_mask[p_b] and active_bone_mask[c_b]) for _, c_b, p_b in JOINT_SPECS], dtype=bool)

    fresh = _slice_ref_arr(ref["fresh"], idx, is_id, bool) if _ref_has(ref, "fresh") else np.ones((n, 9), dtype=bool)
    imu_connected = _slice_ref_arr(ref["imu_connected"], idx, is_id, bool) if _ref_has(ref, "imu_connected") else fresh.copy()
    imu_age_ms = _slice_ref_arr(ref["imu_age_ms"], idx, is_id, np.float64) if _ref_has(ref, "imu_age_ms") else np.zeros((n, 9), dtype=np.float64)

    bad_global = _slice_ref_arr(ref["bad_global"], idx, is_id, bool) if _ref_has(ref, "bad_global") else np.zeros(n, dtype=bool)
    pause_tracking = _slice_ref_arr(ref["pause_tracking"], idx, is_id, bool) if _ref_has(ref, "pause_tracking") else np.zeros(n, dtype=bool)
    native_connected = _slice_ref_arr(ref["native_connected"], idx, is_id, bool) if _ref_has(ref, "native_connected") else np.ones((n, 3), dtype=bool)
    native_age_ms = _slice_ref_arr(ref["native_age_ms"], idx, is_id, np.float64) if _ref_has(ref, "native_age_ms") else np.zeros((n, 3), dtype=np.float64)
    hmd_stale = (~native_connected[:, 0]) | (native_age_ms[:, 0] > 50.0)
    bad_global_eff = bad_global | pause_tracking | hmd_stale

    is_upright = _slice_ref_arr(ref["is_upright_obs"], idx, is_id, bool) if _ref_has(ref, "is_upright_obs") else np.ones(n, dtype=bool)
    is_sit = _slice_ref_arr(ref["is_sit_chair"], idx, is_id, bool) if _ref_has(ref, "is_sit_chair") else np.zeros(n, dtype=bool)
    is_kneel = _slice_ref_arr(ref["is_kneel"], idx, is_id, bool) if _ref_has(ref, "is_kneel") else np.zeros(n, dtype=bool)
    propped_lying = _slice_ref_arr(ref["propped_lying_mask"], idx, is_id, bool) if _ref_has(ref, "propped_lying_mask") else np.zeros(n, dtype=bool)
    is_lying_raw = _slice_ref_arr(ref["is_lying"], idx, is_id, bool) if _ref_has(ref, "is_lying") else np.zeros(n, dtype=bool)
    is_lying = is_lying_raw | propped_lying

    obs_yaw = _slice_ref_arr(ref["obs_yaw"], idx, is_id, np.float64) if _ref_has(ref, "obs_yaw") else np.zeros((n, 9), dtype=np.float64)
    obs_mount = _slice_ref_arr(ref["obs_mount"], idx, is_id, np.float64) if _ref_has(ref, "obs_mount") else np.zeros((n, 9), dtype=np.float64)
    obs_pose = _slice_ref_arr(ref["obs_pose"], idx, is_id, np.float64) if _ref_has(ref, "obs_pose") else np.ones((n, 9), dtype=np.float64)
    obs_strap = _slice_ref_arr(ref["obs_strap"], idx, is_id, np.float64) if _ref_has(ref, "obs_strap") else (obs_pose * fresh.astype(np.float64))
    dcs_w = _slice_ref_arr(ref["dcs_w"], idx, is_id, np.float64) if _ref_has(ref, "dcs_w") else np.ones((n, 9), dtype=np.float64)
    sigma_yaw_deg = _slice_ref_arr(ref["sigma_yaw_deg"], idx, is_id, np.float64) if _ref_has(ref, "sigma_yaw_deg") else np.full((n, 9), 45.0, dtype=np.float64)
    yaw_drift_deg = _slice_ref_arr(ref["yaw_drift_deg"], idx, is_id, np.float64) if _ref_has(ref, "yaw_drift_deg") else np.zeros((n, 9), dtype=np.float64)

    has_m_ref = _ref_has(ref, "m_ref_deg")
    m_ref_deg = _slice_ref_arr(ref["m_ref_deg"], idx, is_id, np.float64) if has_m_ref else np.zeros((n, 9), dtype=np.float64)
    has_u_hat_ref = _ref_has(ref, "u_hat")
    u_hat_ref = _slice_ref_arr(ref["u_hat"], idx, is_id, np.float64) if has_u_hat_ref else None

    if _ref_has(ref, "unobservable_mask"):
        um_raw = _slice_ref_arr(ref["unobservable_mask"], idx, is_id, bool)
        if um_raw.ndim == 1:
            unobs_global = um_raw | bad_global_eff
            unobs_slot = unobs_global[:, None] | (~fresh)
        else:
            unobs_slot = um_raw | bad_global_eff[:, None] | (~fresh)
            unobs_global = (
                np.all(um_raw[:, active_slot_mask], axis=1) if np.any(active_slot_mask) else np.zeros(n, dtype=bool)
            ) | bad_global_eff
    else:
        unobs_global = is_sit | is_kneel | is_lying | bad_global_eff
        unobs_slot = unobs_global[:, None] | (~fresh) | (obs_yaw < 0.25)

    # Frame alignment check: exclude xfer_* pre-mount and batch_mount unmounted segments
    seg_bounds = ref.get("segment_boundaries") or []
    if seg_bounds:
        aligned_full = np.zeros(n_ref, dtype=bool)
        for sb in seg_bounds:
            s0 = max(0, int(sb.get("s0", 0)))
            s1 = min(n_ref, int(sb.get("s1", n_ref)))
            msrc = str(sb.get("mount_src", ""))
            if msrc.startswith(("explicit_", "post_mount_", "native_prior_")):
                aligned_full[s0:s1] = True
        frame_aligned = aligned_full if is_id else aligned_full[idx]
    else:
        frame_aligned = np.ones(n, dtype=bool)

    # Map slot-level dcs_w and fresh onto the 18 skeleton bones
    dcs_w_b = np.ones((n, 18), dtype=np.float64)
    fresh_b = np.ones((n, 18), dtype=bool)
    hmd_ok = ~bad_global_eff
    fresh_b[:, 0] = hmd_ok
    fresh_b[:, 1] = hmd_ok & fresh[:, 2]
    dcs_w_b[:, 1] = dcs_w[:, 2]
    for bi in (2, 3):
        dcs_w_b[:, bi] = dcs_w[:, 2]
        fresh_b[:, bi] = fresh[:, 2]
    if is_6t or not slot_present[1]:
        dcs_w_b[:, 4] = np.minimum(dcs_w[:, 0], dcs_w[:, 2])
        fresh_b[:, 4] = fresh[:, 0] & fresh[:, 2]
    else:
        dcs_w_b[:, 4] = dcs_w[:, 1]
        fresh_b[:, 4] = fresh[:, 1]
    dcs_w_b[:, 5] = dcs_w[:, 0]
    fresh_b[:, 5] = fresh[:, 0]
    for bi, sk in ((6, 3), (7, 4), (8, 5), (9, 6), (10, 5), (11, 6), (12, 7), (13, 8), (14, 7), (15, 8)):
        dcs_w_b[:, bi] = dcs_w[:, sk]
        fresh_b[:, bi] = fresh[:, sk]
    dcs_w_b[:, 16] = np.minimum(dcs_w[:, 3], dcs_w[:, 5])
    fresh_b[:, 16] = fresh[:, 3] & fresh[:, 5]
    dcs_w_b[:, 17] = np.minimum(dcs_w[:, 4], dcs_w[:, 6])
    fresh_b[:, 17] = fresh[:, 4] & fresh[:, 6]

    # HMD angular velocity, horizontal speed & HMD-vs-Chest gaze offset (slice column 0 before float64 cast)
    t_s_eff = t_s if t_s is not None else _slice_ref_arr(ref["t_s"], idx, is_id, np.float64)
    ref_omega_0 = (
        np.asarray(ref["bone_ang_vel_deg_s"][:, 0], dtype=np.float64)
        if is_id
        else np.asarray(ref["bone_ang_vel_deg_s"][idx, 0], dtype=np.float64)
    )
    omega_head_deg_s = np.linalg.norm(ref_omega_0, axis=-1)

    if _ref_has(ref, "native_pos"):
        ph = (
            np.asarray(ref["native_pos"][:, 0], dtype=np.float64)
            if is_id
            else np.asarray(ref["native_pos"][idx, 0], dtype=np.float64)
        )
    else:
        ph = (
            np.asarray(ref["bone_head_pos"][:, 0], dtype=np.float64)
            if is_id
            else np.asarray(ref["bone_head_pos"][idx, 0], dtype=np.float64)
        )
    dt_med = float(np.median(np.diff(t_s_eff[:min(400, n)]))) if n > 1 else 0.00625
    h_lag = max(1, int(round(0.20 / max(dt_med, 1e-3))))
    ar = np.arange(n)
    i0_v = np.maximum(0, ar - h_lag)
    i1_v = np.minimum(n - 1, ar + h_lag)
    dt_v = np.maximum(t_s_eff[i1_v] - t_s_eff[i0_v], 1e-3)
    hmd_speed_mps = np.where(~bad_global_eff, np.hypot(ph[i1_v, 0] - ph[i0_v, 0], ph[i1_v, 2] - ph[i0_v, 2]) / dt_v, 0.0)

    if _ref_has(ref, "native_rot"):
        rh_q = (
            np.asarray(ref["native_rot"][:, 0], dtype=np.float64)
            if is_id
            else np.asarray(ref["native_rot"][idx, 0], dtype=np.float64)
        )
        rh = q_to_mat(rh_q)
    elif ref_rot is not None:
        rh = ref_rot[:, 0]
    else:
        rh = (
            np.asarray(ref["bone_rot"][:, 0], dtype=np.float64)
            if is_id
            else np.asarray(ref["bone_rot"][idx, 0], dtype=np.float64)
        )
    if ref_rot is not None:
        r_ch = ref_rot[:, 3]
    else:
        r_ch = (
            np.asarray(ref["bone_rot"][:, 3], dtype=np.float64)
            if is_id
            else np.asarray(ref["bone_rot"][idx, 3], dtype=np.float64)
        )
    gaze_diff_deg = np.abs(wrap_deg((_hmd_forward_yaw_rad(rh) - _hmd_forward_yaw_rad(r_ch)) * RAD2DEG))

    return {
        "is_6t": is_6t,
        "slot_present": slot_present,
        "active_slot_mask": active_slot_mask,
        "active_edge_mask": active_edge_mask,
        "active_bone_mask": active_bone_mask,
        "active_joint_mask": active_joint_mask,
        "fresh": fresh,
        "fresh_b": fresh_b,
        "imu_connected": imu_connected,
        "imu_age_ms": imu_age_ms,
        "bad_global": bad_global,
        "bad_global_eff": bad_global_eff,
        "is_upright": is_upright,
        "is_sit": is_sit,
        "is_kneel": is_kneel,
        "propped_lying": propped_lying,
        "is_lying": is_lying,
        "obs_yaw": obs_yaw,
        "obs_mount": obs_mount,
        "obs_strap": obs_strap,
        "obs_pose": obs_pose,
        "dcs_w": dcs_w,
        "dcs_w_b": dcs_w_b,
        "sigma_yaw_deg": sigma_yaw_deg,
        "yaw_drift_deg": yaw_drift_deg,
        "has_m_ref": has_m_ref,
        "m_ref_deg": m_ref_deg,
        "has_u_hat_ref": has_u_hat_ref,
        "u_hat_ref": u_hat_ref,
        "unobs_global": unobs_global,
        "unobs_slot": unobs_slot,
        "frame_aligned": frame_aligned,
        "omega_head_deg_s": omega_head_deg_s,
        "hmd_speed_mps": hmd_speed_mps,
        "gaze_diff_deg": gaze_diff_deg,
    }


def _compute_reset_evals(
    ref: dict[str, Any],
    live: dict[str, Any],
    active_slot_mask: np.ndarray,
) -> dict[str, Any]:
    """Score hardware reset delta_psi jumps against pre-reset live applied_yaw_deg."""
    empty = {
        "n_resets_total": 0,
        "n_yaw_eval_resets": 0,
        "stats": {"n": 0, "mean": None, "sigma": None, "p95": None, "max": None},
        "events": [],
    }
    if not (_ref_has(ref, "imu_adj_rot") and _ref_has(ref, "rc")):
        return empty
    rc_full = np.asarray(ref["rc"], dtype=np.int32)
    breaks = np.where(rc_full[1:] != rc_full[:-1])[0] + 1
    if len(breaks) == 0:
        return empty

    t_full = ref["t_s"]
    fresh_full = ref["fresh"] if _ref_has(ref, "fresh") else None
    r_adj_ref = ref["imu_adj_rot"]
    r_raw_ref = ref["imu_raw_rot"] if _ref_has(ref, "imu_raw_rot") else None
    rst_map = _load_resets_jsonl(ref)

    live_idx = np.asarray(live["frame_idx"], dtype=np.int64)
    live_rc = np.asarray(live["rc"], dtype=np.int32)
    live_app = np.asarray(live["applied_yaw_deg"], dtype=np.float64)

    events_out: list[dict[str, Any]] = []
    yaw_err_samples: list[float] = []
    for b in breaks:
        rc_old = int(rc_full[b - 1])
        rc_new = int(rc_full[b])
        i0 = b - 2 if (b >= 2 and rc_full[b - 2] == rc_old) else b - 1
        i1 = b + 2 if (b + 2 < len(rc_full) and rc_full[b + 2] == rc_new) else b

        pre_live_candidates = np.where((live_idx < b) & (live_rc == rc_old))[0]
        if len(pre_live_candidates) == 0:
            continue
        li_pre = int(pre_live_candidates[-1])

        r_pre = q_to_mat(np.asarray(r_adj_ref[i0], dtype=np.float64))
        r_post = q_to_mat(np.asarray(r_adj_ref[i1], dtype=np.float64))
        dR = np.einsum("kij,klj->kil", r_post, r_pre)
        dpsi = wrap_deg(vertical_yaw_rad(dR) * RAD2DEG)
        Rt = np.einsum("kij,kjl->kil", rot_y_mat(-np.radians(dpsi)), dR)
        tr = np.clip(0.5 * (Rt[:, 0, 0] + Rt[:, 1, 1] + Rt[:, 2, 2] - 1.0), -1.0, 1.0)
        att_deg = np.degrees(np.arccos(tr))
        if r_raw_ref is not None:
            raw_step = geodesic_deg(
                q_to_mat(np.asarray(r_raw_ref[i1], dtype=np.float64)),
                q_to_mat(np.asarray(r_raw_ref[i0], dtype=np.float64)),
            )
        else:
            raw_step = np.zeros(9, dtype=np.float64)

        r_info = rst_map.get(rc_new, {})
        r_type = str(r_info.get("type", "unknown")).lower()
        r_src = str(r_info.get("source", "unknown"))

        fr_i0 = np.asarray(fresh_full[i0], dtype=bool) if fresh_full is not None else np.ones(9, dtype=bool)
        fr_i1 = np.asarray(fresh_full[i1], dtype=bool) if fresh_full is not None else np.ones(9, dtype=bool)
        valid_slots = (
            active_slot_mask
            & fr_i0
            & fr_i1
            & (att_deg < 1.0)
            & (raw_step < 3.0)
            & (r_type != "mounting")
        )
        # Prefer pure yaw resets when type is explicitly known; allow clean full resets only if <1 deg tilt
        is_yaw_eval = bool(np.any(valid_slots)) and (r_type in ("yaw", "unknown"))
        slot_errs: dict[str, float] = {}
        pre_app = live_app[li_pre]
        for k in range(9):
            if valid_slots[k]:
                err_k = float(wrap_deg(pre_app[k] - dpsi[k]))
                slot_errs[SLOT_NAMES[k]] = round(err_k, 3)
                if is_yaw_eval and np.isfinite(err_k):
                    yaw_err_samples.append(err_k)

        mae = float(np.mean([abs(v) for v in slot_errs.values()])) if slot_errs else None
        events_out.append({
            "t_s": round(float(t_full[b]), 3),
            "frame_idx": int(b),
            "rc_old": rc_old,
            "rc_new": rc_new,
            "type": r_type,
            "source": r_src,
            "is_yaw_eval": is_yaw_eval,
            "n_valid_slots": int(np.sum(valid_slots)),
            "mae_deg": round(mae, 3) if mae is not None else None,
            "delta_psi_deg": {SLOT_NAMES[k]: round(float(dpsi[k]), 2) for k in range(9) if active_slot_mask[k]},
            "slot_err_deg": slot_errs,
        })

    arr_e = np.asarray(yaw_err_samples, dtype=np.float64)
    return {
        "n_resets_total": int(len(events_out)),
        "n_yaw_eval_resets": int(sum(1 for ev in events_out if ev["is_yaw_eval"])),
        "stats": _err_stats(arr_e, np.ones(len(arr_e), dtype=bool), signed=True) if len(arr_e) else _err_stats(np.zeros(0), np.zeros(0, dtype=bool)),
        "events": events_out,
    }


def _compute_kpis(
    ref: dict[str, Any],
    live: dict[str, Any],
    idx: np.ndarray,
    layout: int,
    t_s: np.ndarray,
    dt: np.ndarray,
    rc: np.ndarray,
    live_head: np.ndarray,
    live_tail: np.ndarray,
    live_rot: np.ndarray,
    ref_head: np.ndarray,
    ref_tail: np.ndarray,
    ref_rot: np.ndarray,
    oy_b: np.ndarray,
    op_b: np.ndarray,
    local_diff_deg: np.ndarray,
    live_stretch_mm: np.ndarray,
    pen_live_cm: np.ndarray,
    y_floor_m: float,
    good_step: np.ndarray,
    step_rot_err_deg: np.ndarray,
    dR_live_step_deg: np.ndarray,
    dR_ref_step_deg: np.ndarray,
    raw_nans: int,
    *,
    is_id: bool = False,
    tilt_diff_deg: np.ndarray | None = None,
    len_live: np.ndarray | None = None,
    step_pos_err_cm: np.ndarray | None = None,
    return_ctx: bool = False,
) -> Any:
    """Compute continuous Radar/Kalman KPIs covering Pillars A, B, C, and structural D."""
    n = len(t_s)
    t_mono = bool(n <= 1 or np.all(t_s[1:] >= t_s[:-1]))
    has_v2 = bool(live.get("has_v2", False))
    flags = _unpack_live_flags(live["live_flags"])
    ctx = _extract_ref_context(ref, idx, layout, is_id=is_id, t_s=t_s, ref_rot=ref_rot)

    active_slot_mask = ctx["active_slot_mask"]
    active_edge_mask = ctx["active_edge_mask"]
    active_bone_mask = ctx["active_bone_mask"]
    active_joint_mask = ctx["active_joint_mask"]
    fresh = ctx["fresh"]
    fresh_b = ctx["fresh_b"]
    bad_global_eff = ctx["bad_global_eff"]
    is_upright = ctx["is_upright"]
    is_sit = ctx["is_sit"]
    is_kneel = ctx["is_kneel"]
    is_lying = ctx["is_lying"]
    obs_yaw = ctx["obs_yaw"]
    obs_mount = ctx["obs_mount"]
    obs_strap = ctx["obs_strap"]
    obs_pose = ctx["obs_pose"]
    dcs_w = ctx["dcs_w"]
    dcs_w_b = ctx["dcs_w_b"]
    sigma_yaw_deg = ctx["sigma_yaw_deg"]
    yaw_drift_deg = ctx["yaw_drift_deg"]
    m_ref_deg = ctx["m_ref_deg"]
    u_hat_ref = ctx["u_hat_ref"]
    unobs_slot = ctx["unobs_slot"]
    frame_aligned = ctx["frame_aligned"]

    app_yaw = np.asarray(live["applied_yaw_deg"], dtype=np.float64)
    tgt_yaw = np.asarray(live["target_yaw_deg"], dtype=np.float64)
    ah_code = np.asarray(live["ah_state_code"], dtype=np.int32)

    # ------------------------------------------------------------------
    # Pillar A: Causal Observable Accuracy (mean, sigma, p95, max)
    # ------------------------------------------------------------------
    # KPI-1: Heading Yaw Error E_yaw (deg)
    e_yaw_mat = wrap_deg(app_yaw - yaw_drift_deg)
    slot_has_yaw_truth = active_slot_mask & (np.any(obs_yaw >= 0.50, axis=0))
    m_yaw_causal = (
        frame_aligned[:, None]
        & (~bad_global_eff[:, None])
        & (~unobs_slot)
        & is_upright[:, None]
        & fresh
        & (obs_yaw >= 0.70)
        & (sigma_yaw_deg <= 6.0)
        & slot_has_yaw_truth[None, :]
    )
    m_yaw_upright = (
        frame_aligned[:, None]
        & (~bad_global_eff[:, None])
        & is_upright[:, None]
        & fresh
        & slot_has_yaw_truth[None, :]
        & (sigma_yaw_deg <= 12.0)
    )
    m_yaw_high_head = m_yaw_causal & (ctx["omega_head_deg_s"][:, None] > 120.0)

    e_yaw_per_slot = {
        SLOT_NAMES[k]: _err_stats(e_yaw_mat[:, k], m_yaw_causal[:, k], signed=True)
        for k in range(9) if active_slot_mask[k]
    }
    worst_yaw_slot = None
    worst_yaw_p95 = -1.0
    for sname, st in e_yaw_per_slot.items():
        if st["p95"] is not None and st["p95"] > worst_yaw_p95:
            worst_yaw_p95 = float(st["p95"])
            worst_yaw_slot = {"slot": sname, **st}

    reset_evals = _compute_reset_evals(ref, live, active_slot_mask)
    kpi_e_yaw = {
        "causal_walk": _err_stats(e_yaw_mat, m_yaw_causal, signed=True),
        "all_upright": _err_stats(e_yaw_mat, m_yaw_upright, signed=True),
        "high_omega_head": {
            "overall": _err_stats(e_yaw_mat, m_yaw_high_head, signed=True),
            "CHEST": _err_stats(e_yaw_mat[:, 2], m_yaw_high_head[:, 2], signed=True) if active_slot_mask[2] else _err_stats(np.zeros(0), np.zeros(0, dtype=bool)),
        },
        "worst_slot": worst_yaw_slot,
        "per_slot": e_yaw_per_slot,
        "resets": reset_evals,
    }

    # KPI-2: Hold Drift-Rate Error E_drift (dpm) on bracketed sit/lie >= 60 s
    hold_posture = (~bad_global_eff) & (is_sit | is_kneel | is_lying)
    hold_bouts = _find_true_bouts(t_s, rc, hold_posture, min_dur_s=60.0, max_gap_s=1.0)
    drift_errs_dpm: list[float] = []
    bpcb_errs_dpm: list[float] = []
    drift_bouts_info: list[dict[str, Any]] = []
    rst_by_rc = {int(ev["rc_old"]): ev for ev in reset_evals["events"] if ev["is_yaw_eval"]}
    seated_est_dpm = live["seated_est_dpm"] if has_v2 else None

    for i0, i1 in hold_bouts:
        rc_b = int(rc[i0])
        if not np.any(frame_aligned[i0:i1 + 1]):
            continue
        t_start, t_end = float(t_s[i0]), float(t_s[i1])
        dt_min = (t_end - t_start) / 60.0
        if dt_min < 1.0:
            continue
        # Search causal SVF anchors within 15s before i0 and 15s after i1 (or yaw reset at rc_b end)
        if t_mono:
            pre_lo = int(np.searchsorted(t_s, t_start - 15.0, side="left"))
            pre_hi = int(np.searchsorted(t_s, t_start + 2.0, side="right"))
            post_lo = int(np.searchsorted(t_s, t_end - 2.0, side="left"))
            post_hi = int(np.searchsorted(t_s, t_end + 15.0, side="right"))
            pre_base = (rc[pre_lo:pre_hi] == rc_b) & (~bad_global_eff[pre_lo:pre_hi])
            post_base = (rc[post_lo:post_hi] == rc_b) & (~bad_global_eff[post_lo:post_hi])
        else:
            pre_win = (t_s >= t_start - 15.0) & (t_s <= t_start + 2.0) & (rc == rc_b) & (~bad_global_eff)
            post_win = (t_s >= t_end - 2.0) & (t_s <= t_end + 15.0) & (rc == rc_b) & (~bad_global_eff)
        rst_after = rst_by_rc.get(rc_b)
        rst_matches = (rst_after is not None) and (abs(rst_after["t_s"] - t_end) <= 15.0)

        for k in range(9):
            if not slot_has_yaw_truth[k]:
                continue
            if t_mono:
                anc0 = pre_base & fresh[pre_lo:pre_hi, k] & (obs_yaw[pre_lo:pre_hi, k] >= 0.60) & (sigma_yaw_deg[pre_lo:pre_hi, k] <= 8.0)
                if not np.any(anc0):
                    if fresh[i0, k] and sigma_yaw_deg[i0, k] <= 8.0:
                        j0 = i0
                    else:
                        continue
                else:
                    j0 = pre_lo + int(np.flatnonzero(anc0)[-1])
                anc1 = post_base & fresh[post_lo:post_hi, k] & (obs_yaw[post_lo:post_hi, k] >= 0.60) & (sigma_yaw_deg[post_lo:post_hi, k] <= 8.0)
                has_anc1 = bool(np.any(anc1))
                j1_cand = (post_lo + int(np.flatnonzero(anc1)[0])) if has_anc1 else -1
            else:
                anc0 = pre_win & fresh[:, k] & (obs_yaw[:, k] >= 0.60) & (sigma_yaw_deg[:, k] <= 8.0)
                if not np.any(anc0):
                    if fresh[i0, k] and sigma_yaw_deg[i0, k] <= 8.0:
                        j0 = i0
                    else:
                        continue
                else:
                    j0 = int(np.where(anc0)[0][-1])
                anc1 = post_win & fresh[:, k] & (obs_yaw[:, k] >= 0.60) & (sigma_yaw_deg[:, k] <= 8.0)
                has_anc1 = bool(np.any(anc1))
                j1_cand = int(np.where(anc1)[0][0]) if has_anc1 else -1

            if has_anc1:
                j1 = j1_cand
                yd0, yd1 = float(yaw_drift_deg[j0, k]), float(yaw_drift_deg[j1, k])
                ap0, ap1 = float(app_yaw[j0, k]), float(app_yaw[j1, k])
                dt_anc_min = max(1.0, (float(t_s[j1]) - float(t_s[j0])) / 60.0)
                src_tag = "svf_bracket"
            elif rst_matches and SLOT_NAMES[k] in rst_after["delta_psi_deg"]:
                yd0 = float(yaw_drift_deg[j0, k])
                yd1 = float(rst_after["delta_psi_deg"][SLOT_NAMES[k]])
                ap0 = float(app_yaw[j0, k])
                ap1 = float(app_yaw[i1, k])
                dt_anc_min = max(1.0, (float(rst_after["t_s"]) - float(t_s[j0])) / 60.0)
                src_tag = "reset_bracket"
            else:
                continue

            true_dpm = float(wrap_deg(yd1 - yd0)) / dt_anc_min
            live_dpm = float(wrap_deg(ap1 - ap0)) / dt_anc_min
            e_dpm = live_dpm - true_dpm
            if math.isfinite(e_dpm):
                drift_errs_dpm.append(e_dpm)
                rec_d: dict[str, Any] = {
                    "t0_s": round(t_start, 2),
                    "t1_s": round(t_end, 2),
                    "dur_min": round(dt_min, 2),
                    "slot": SLOT_NAMES[k],
                    "anchor": src_tag,
                    "true_dpm": round(true_dpm, 3),
                    "live_dpm": round(live_dpm, 3),
                    "err_dpm": round(e_dpm, 3),
                }
                if seated_est_dpm is not None:
                    est_med = float(np.median(seated_est_dpm[i0:i1 + 1, k]))
                    if math.isfinite(est_med):
                        b_err = est_med - true_dpm
                        bpcb_errs_dpm.append(b_err)
                        rec_d["seated_est_dpm"] = round(est_med, 3)
                drift_bouts_info.append(rec_d)

    arr_d = np.asarray(drift_errs_dpm, dtype=np.float64)
    arr_b = np.asarray(bpcb_errs_dpm, dtype=np.float64)
    kpi_e_drift = {
        "n_hold_bouts": int(len(hold_bouts)),
        "slope_err_dpm": _err_stats(arr_d, np.ones(len(arr_d), dtype=bool), signed=True) if len(arr_d) else _err_stats(np.zeros(0), np.zeros(0, dtype=bool)),
        "b_pcb_err_dpm": _err_stats(arr_b, np.ones(len(arr_b), dtype=bool), signed=True) if len(arr_b) else _err_stats(np.zeros(0), np.zeros(0, dtype=bool)),
        "bouts": drift_bouts_info[:24],
    }

    # KPI-3: Mounting Offset Error E_mount (deg vs m_ref_deg)
    has_m_ref = ctx["has_m_ref"]
    if has_v2 and has_m_ref:
        om_deg = np.asarray(live["online_mount_deg"], dtype=np.float64)
        e_mount_mat = wrap_deg(om_deg - m_ref_deg[:, :7])
        m_mount_obs = (
            frame_aligned[:, None]
            & (~bad_global_eff[:, None])
            & (~unobs_slot[:, :7])
            & fresh[:, :7]
            & (obs_mount[:, :7] >= 0.50)
            & active_slot_mask[None, :7]
        )
        mount_per_slot = {
            SLOT_NAMES[k]: _err_stats(e_mount_mat[:, k], m_mount_obs[:, k], signed=True)
            for k in range(7) if active_slot_mask[k]
        }
        kpi_e_mount = {
            "available": True,
            "overall": _err_stats(e_mount_mat, m_mount_obs, signed=True),
            "per_slot": mount_per_slot,
        }
    else:
        kpi_e_mount = {
            "available": False,
            "reason": "requires_slimelv2_and_m_ref_deg",
            "overall": _err_stats(np.zeros(0), np.zeros(0, dtype=bool)),
            "per_slot": {},
        }

    # KPI-4: Strap Lever-Arm Error E_strap (cm ||u_hat_live - u_hat_ref|| in common r_adj frame)
    shift_settle = np.zeros(n, dtype=bool)
    for ev in (ref.get("strap_shift_events") or []):
        t_sh = float(ev.get("t_s", -1e9))
        shift_settle |= (np.abs(t_s - t_sh) <= 4.0)

    if has_v2 and ctx["has_u_hat_ref"] and u_hat_ref is not None:
        u_live = np.asarray(live["u_hat_live"], dtype=np.float64)
        edge_min_eig = np.asarray(live["edge_min_eig"], dtype=np.float64)
        u_ref_common = np.asarray(u_hat_ref[:, :8, :], dtype=np.float64).copy()
        if has_m_ref:
            m_rad = np.radians(m_ref_deg)
            cos_m = np.cos(-m_rad)
            sin_m = np.sin(-m_rad)
            has_nz = np.any(m_rad != 0.0, axis=0)
            for ei, (_, pe, ce, _) in enumerate(EDGES[:8]):
                if has_nz[pe]:
                    ux = u_ref_common[:, ei, 0].copy()
                    uz = u_ref_common[:, ei, 2].copy()
                    c, s = cos_m[:, pe], sin_m[:, pe]
                    u_ref_common[:, ei, 0] = c * ux + s * uz
                    u_ref_common[:, ei, 2] = -s * ux + c * uz
                if has_nz[ce]:
                    ux = u_ref_common[:, ei, 3].copy()
                    uz = u_ref_common[:, ei, 5].copy()
                    c, s = cos_m[:, ce], sin_m[:, ce]
                    u_ref_common[:, ei, 3] = c * ux + s * uz
                    u_ref_common[:, ei, 5] = -s * ux + c * uz
        du_vec = (u_live - u_ref_common) * 100.0
        du_euclid_cm = np.linalg.norm(du_vec, axis=-1)
        du_axial_cm = np.maximum(np.abs(du_vec[:, :, 1]), np.abs(du_vec[:, :, 4]))

        m_strap_obs = np.zeros((n, 8), dtype=bool)
        for ei, (_, pe, ce, _) in enumerate(EDGES[:8]):
            if not active_edge_mask[ei]:
                continue
            m_strap_obs[:, ei] = (
                frame_aligned
                & (~bad_global_eff)
                & (~shift_settle)
                & fresh[:, pe]
                & fresh[:, ce]
                & (obs_strap[:, pe] >= 0.60)
                & (obs_strap[:, ce] >= 0.60)
                & (edge_min_eig[:, ei] >= 12.0)
            )
        strap_per_edge = {
            EDGE_NAMES[ei]: {
                "euclid_cm": _err_stats(du_euclid_cm[:, ei], m_strap_obs[:, ei], signed=False),
                "axial_y_cm": _err_stats(du_axial_cm[:, ei], m_strap_obs[:, ei], signed=False),
            }
            for ei in range(8) if active_edge_mask[ei]
        }
        kpi_e_strap = {
            "available": True,
            "euclid_cm": _err_stats(du_euclid_cm, m_strap_obs, signed=False),
            "axial_y_cm": _err_stats(du_axial_cm, m_strap_obs, signed=False),
            "per_edge": strap_per_edge,
        }
    else:
        kpi_e_strap = {
            "available": False,
            "reason": "requires_slimelv2_and_u_hat_ref",
            "euclid_cm": _err_stats(np.zeros(0), np.zeros(0, dtype=bool), signed=False),
            "axial_y_cm": _err_stats(np.zeros(0), np.zeros(0, dtype=bool), signed=False),
            "per_edge": {},
        }

    # KPI-5: Full-Body IK Pose (E_local_rot 17-joint deg + E_end_xyz 7 HMD-frame cm + E_floor cm)
    m_local_rot = np.zeros((n, len(JOINT_SPECS)), dtype=bool)
    for ji, (_, c_b, p_b) in enumerate(JOINT_SPECS):
        if not active_joint_mask[ji]:
            continue
        j_op = np.minimum(op_b[:, p_b], op_b[:, c_b])
        j_oy = np.minimum(oy_b[:, p_b], oy_b[:, c_b])
        j_dcs = np.minimum(dcs_w_b[:, p_b], dcs_w_b[:, c_b])
        j_fr = fresh_b[:, p_b] & fresh_b[:, c_b]
        m_local_rot[:, ji] = (
            frame_aligned
            & (~bad_global_eff)
            & j_fr
            & (j_op >= 0.60)
            & (j_dcs >= 0.50)
            & ((j_oy >= 0.60) | is_sit)
        )
    local_per_joint = {
        JOINT_SPECS[ji][0]: _err_stats(local_diff_deg[:, ji], m_local_rot[:, ji], signed=False)
        for ji in range(len(JOINT_SPECS)) if active_joint_mask[ji]
    }

    # 7 distal HMD-centered effectors (using post-LegTweaks computed_leg_pos when SLIMELV2 initialized)
    eff_names = [sp[0] for sp in EFFECTOR_SPECS]
    eff_err_cm = np.zeros((n, len(EFFECTOR_SPECS)), dtype=np.float64)
    eff_mask = np.zeros((n, len(EFFECTOR_SPECS)), dtype=bool)
    cleg = live["computed_leg_pos"] if has_v2 else None
    live_hmd_p = live_head[:, 0, :]
    ref_hmd_p = ref_head[:, 0, :]
    for ei, (_, bi, sk, c_idx) in enumerate(EFFECTOR_SPECS):
        if not active_slot_mask[sk]:
            continue
        p_live_eff = live_tail[:, bi, :]
        if cleg is not None and c_idx >= 0:
            c_pts = cleg[:, c_idx, :]
            c_ok = np.isfinite(c_pts).all(axis=-1) & (np.linalg.norm(c_pts, axis=-1) > 1e-4)
            p_live_eff = np.where(c_ok[:, None], c_pts, p_live_eff)
        eff_err_cm[:, ei] = np.linalg.norm((p_live_eff - live_hmd_p) - (ref_tail[:, bi, :] - ref_hmd_p), axis=-1) * 100.0
        eff_mask[:, ei] = (
            frame_aligned
            & (~bad_global_eff)
            & fresh[:, sk]
            & (op_b[:, bi] >= 0.60)
            & (dcs_w_b[:, bi] >= 0.50)
            & ((oy_b[:, bi] >= 0.60) | is_sit)
        )
    eff_per_node = {
        eff_names[ei]: _err_stats(eff_err_cm[:, ei], eff_mask[:, ei], signed=False)
        for ei in range(len(EFFECTOR_SPECS)) if active_slot_mask[EFFECTOR_SPECS[ei][2]]
    }

    # E_floor (cm): min(L_FOOT_y, R_FOOT_y) - y_floor_m during upright/squat (signed; negative = penetration)
    l_ft_pos = live_tail[:, 10, :]
    r_ft_pos = live_tail[:, 11, :]
    if cleg is not None:
        cl_ok = np.isfinite(cleg[:, 3, :]).all(axis=-1) & (np.linalg.norm(cleg[:, 3, :], axis=-1) > 1e-4)
        cr_ok = np.isfinite(cleg[:, 4, :]).all(axis=-1) & (np.linalg.norm(cleg[:, 4, :], axis=-1) > 1e-4)
        l_ft_pos = np.where(cl_ok[:, None], cleg[:, 3, :], l_ft_pos)
        r_ft_pos = np.where(cr_ok[:, None], cleg[:, 4, :], r_ft_pos)
    e_floor_cm = (np.minimum(l_ft_pos[:, 1], r_ft_pos[:, 1]) - y_floor_m) * 100.0
    m_floor = (~bad_global_eff) & is_upright & fresh[:, 5] & fresh[:, 6]
    floor_pen_up = np.maximum(0.0, -e_floor_cm)
    kpi_e_pose = {
        "E_local_rot_deg": {
            "overall": _err_stats(local_diff_deg, m_local_rot, signed=False),
            "per_joint": local_per_joint,
        },
        "E_end_xyz_cm": {
            "overall": _err_stats(eff_err_cm, eff_mask, signed=False),
            "per_effector": eff_per_node,
        },
        "E_floor_cm": {
            **_err_stats(e_floor_cm, m_floor, signed=True),
            "penetration_p95_cm": round(float(np.percentile(floor_pen_up[m_floor], 95)), 4) if np.any(m_floor) else None,
            "penetration_max_cm": round(float(np.max(floor_pen_up[m_floor])), 4) if np.any(m_floor) else None,
        },
    }

    # ------------------------------------------------------------------
    # Pillar B: Causal Observability Acquisition (R_lock %, T_lock s)
    # ------------------------------------------------------------------
    # Yaw Walk Windows: contiguous W_yaw^causal >= 12.0 s with |yd_ref| >= 4 deg
    yaw_total = 0
    yaw_locked = 0
    yaw_latencies: list[float] = []
    yaw_missed: list[dict[str, Any]] = []
    for k in range(9):
        if not slot_has_yaw_truth[k]:
            continue
        w_mask = (
            frame_aligned
            & (~bad_global_eff)
            & (~unobs_slot[:, k])
            & is_upright
            & fresh[:, k]
            & (obs_yaw[:, k] >= 0.70)
            & (sigma_yaw_deg[:, k] <= 6.0)
        )
        for i0, i1 in _find_true_bouts(t_s, rc, w_mask, min_dur_s=12.0, max_gap_s=0.45):
            if float(np.max(np.abs(yaw_drift_deg[i0:i1 + 1, k]))) < 4.0 and float(np.max(np.abs(e_yaw_mat[i0:i1 + 1, k]))) < 4.0:
                continue
            yaw_total += 1
            thr = np.maximum(2.5, 0.35 * np.abs(yaw_drift_deg[i0:i1 + 1, k]))
            ok_seg = np.abs(e_yaw_mat[i0:i1 + 1, k]) <= thr
            j_lock = _first_sustained_true(t_s[i0:i1 + 1], ok_seg, hold_s=3.0)
            if j_lock is not None:
                yaw_locked += 1
                yaw_latencies.append(float(t_s[i0 + j_lock] - t_s[i0]))
            else:
                yaw_missed.append({
                    "slot": SLOT_NAMES[k],
                    "t0_s": round(float(t_s[i0]), 2),
                    "t1_s": round(float(t_s[i1]), 2),
                    "dur_s": round(float(t_s[i1] - t_s[i0]), 2),
                })

    # Strap Shift Re-Lock Windows: contiguous obs_strap >= 0.60 (>= 15.0 s) with ||du0|| >= 2.5 cm
    strap_total = 0
    strap_locked = 0
    strap_latencies: list[float] = []
    strap_missed: list[dict[str, Any]] = []
    if has_v2 and ctx["has_u_hat_ref"] and u_hat_ref is not None:
        for ei, (_, pe, ce, ename) in enumerate(EDGES[:8]):
            if not active_edge_mask[ei]:
                continue
            w_mask = (
                frame_aligned
                & (~bad_global_eff)
                & (~shift_settle)
                & fresh[:, pe]
                & fresh[:, ce]
                & (obs_strap[:, pe] >= 0.60)
                & (obs_strap[:, ce] >= 0.60)
            )
            for i0, i1 in _find_true_bouts(t_s, rc, w_mask, min_dur_s=15.0, max_gap_s=0.45):
                if float(du_euclid_cm[i0, ei]) < 2.5:
                    continue
                strap_total += 1
                ok_seg = du_euclid_cm[i0:i1 + 1, ei] <= 1.5
                j_lock = _first_sustained_true(t_s[i0:i1 + 1], ok_seg, hold_s=2.0)
                if j_lock is not None:
                    strap_locked += 1
                    strap_latencies.append(float(t_s[i0 + j_lock] - t_s[i0]))
                else:
                    strap_missed.append({
                        "edge": ename,
                        "t0_s": round(float(t_s[i0]), 2),
                        "t1_s": round(float(t_s[i1]), 2),
                        "dur_s": round(float(t_s[i1] - t_s[i0]), 2),
                    })

    # Mounting Acquisition Windows: contiguous obs_mount >= 0.50 (>= 0.65 s) with |dm0| >= 3.0 deg
    mount_total = 0
    mount_locked = 0
    mount_latencies: list[float] = []
    mount_missed: list[dict[str, Any]] = []
    if has_v2 and has_m_ref:
        om_deg = np.asarray(live["online_mount_deg"], dtype=np.float64)
        for k in range(7):
            if not active_slot_mask[k]:
                continue
            w_mask = (
                frame_aligned
                & (~bad_global_eff)
                & (~unobs_slot[:, k])
                & fresh[:, k]
                & (obs_mount[:, k] >= 0.50)
            )
            for i0, i1 in _find_true_bouts(t_s, rc, w_mask, min_dur_s=0.65, max_gap_s=0.25):
                if abs(float(wrap_deg(om_deg[i0, k] - m_ref_deg[i0, k]))) < 3.0:
                    continue
                mount_total += 1
                thr_m = np.maximum(1.5, 0.50 * np.abs(m_ref_deg[i0:i1 + 1, k]))
                ok_seg = np.abs(wrap_deg(om_deg[i0:i1 + 1, k] - m_ref_deg[i0:i1 + 1, k])) <= thr_m
                j_lock = _first_sustained_true(t_s[i0:i1 + 1], ok_seg, hold_s=0.30)
                if j_lock is not None:
                    mount_locked += 1
                    mount_latencies.append(float(t_s[i0 + j_lock] - t_s[i0]))
                else:
                    mount_missed.append({
                        "slot": SLOT_NAMES[k],
                        "t0_s": round(float(t_s[i0]), 2),
                        "t1_s": round(float(t_s[i1]), 2),
                        "dur_s": round(float(t_s[i1] - t_s[i0]), 2),
                    })

    kpi_pillar_b = {
        "yaw_walk": {
            "t_min_s": 12.0,
            "n_windows": yaw_total,
            "n_locked": yaw_locked,
            "r_lock_pct": round(100.0 * yaw_locked / yaw_total, 2) if yaw_total > 0 else None,
            "t_lock_s": _lock_lat_stats(yaw_latencies),
            "missed_windows": yaw_missed[:12],
        },
        "strap": {
            "available": bool(has_v2 and ctx["has_u_hat_ref"]),
            "t_min_s": 15.0,
            "n_windows": strap_total,
            "n_locked": strap_locked,
            "r_lock_pct": round(100.0 * strap_locked / strap_total, 2) if strap_total > 0 else None,
            "t_lock_s": _lock_lat_stats(strap_latencies),
            "missed_windows": strap_missed[:12],
        },
        "mount": {
            "available": bool(has_v2 and has_m_ref),
            "t_min_s": 0.65,
            "n_windows": mount_total,
            "n_locked": mount_locked,
            "r_lock_pct": round(100.0 * mount_locked / mount_total, 2) if mount_total > 0 else None,
            "t_lock_s": _lock_lat_stats(mount_latencies),
            "missed_windows": mount_missed[:12],
        },
    }

    # ------------------------------------------------------------------
    # Pillar C: Clutter F_pull, targetZeroBleed, Supervisory FPR, T_rec & D_dropout_freeze
    # ------------------------------------------------------------------
    # KPI-7a: targetZeroBleed in CORRECTING
    corr_mask = (ah_code == 1) & (~bad_global_eff)
    bleed_frames = 0
    bleed_events = 0
    corr_slot_frames = 0
    bleed_per_slot: dict[str, dict[str, Any]] = {}
    same_rc_step = np.zeros(n, dtype=bool)
    same_rc_step[1:] = (rc[1:] == rc[:-1]) & (ah_code[1:] == 1) & (ah_code[:-1] == 1) & (~bad_global_eff[1:])
    for k in range(9):
        if not active_slot_mask[k]:
            continue
        cm_k = corr_mask & fresh[:, k]
        n_ck = int(np.sum(cm_k))
        corr_slot_frames += n_ck
        bf_k = int(np.sum(cm_k & (np.abs(app_yaw[:, k]) > 2.0) & (np.abs(tgt_yaw[:, k]) < 0.05)))
        be_k = int(np.sum(same_rc_step[1:] & fresh[1:, k] & (np.abs(app_yaw[:-1, k]) > 2.0) & (np.abs(tgt_yaw[1:, k]) < 0.05) & (np.abs(tgt_yaw[:-1, k]) >= 0.05)))
        bleed_frames += bf_k
        bleed_events += be_k
        bleed_per_slot[SLOT_NAMES[k]] = {
            "correcting_frames": n_ck,
            "bleed_frames": bf_k,
            "bleed_events": be_k,
            "rate_pct": round(100.0 * bf_k / n_ck, 4) if n_ck > 0 else 0.0,
        }

    # KPI-7b: Unobservable False-Pull F_pull across sit/lie, quiet_stand, sideways_gaze, poke_clutter
    ah_only_yaw = wrap_deg(app_yaw - np.asarray(live["seated_applied_deg"], dtype=np.float64)) if has_v2 else app_yaw

    def _eval_yaw_pull_regime(regime_mask: np.ndarray, min_dur_s: float) -> dict[str, Any]:
        bouts = _find_true_bouts(t_s, rc, regime_mask, min_dur_s=min_dur_s, max_gap_s=0.30)
        max_dapp = 0.0
        max_dah = 0.0
        max_rate_dpm = 0.0
        for i0, i1 in bouts:
            dur_min = max(1e-3, float(t_s[i1] - t_s[i0]) / 60.0)
            for k in range(9):
                if not active_slot_mask[k]:
                    continue
                exc = float(np.max(np.abs(wrap_deg(app_yaw[i0:i1 + 1, k] - app_yaw[i0, k]))))
                exc_ah = float(np.max(np.abs(wrap_deg(ah_only_yaw[i0:i1 + 1, k] - ah_only_yaw[i0, k]))))
                if exc > max_dapp:
                    max_dapp = exc
                if exc_ah > max_dah:
                    max_dah = exc_ah
                rate = exc_ah / dur_min
                if rate > max_rate_dpm:
                    max_rate_dpm = rate
        return {
            "n_bouts": int(len(bouts)),
            "max_abs_d_app_deg": round(max_dapp, 3),
            "max_abs_d_ah_only_deg": round(max_dah, 3),
            "max_rate_dpm": round(max_rate_dpm, 3),
        }

    m_nonup_hold = (~bad_global_eff) & (is_sit | is_kneel | is_lying)
    m_quiet_stand = (~bad_global_eff) & is_upright & (~flags["svf_band_ok"]) & (np.max(np.where(active_slot_mask[None, :], obs_yaw, 0.0), axis=1) < 0.35)
    m_side_gaze = (~bad_global_eff) & is_upright & (ctx["gaze_diff_deg"] > 25.0)

    # Poke clutter strap pull (cm) when dcs_w < 0.40
    poke_max_du_cm = 0.0
    poke_bouts_count = 0
    if has_v2:
        u_live = np.asarray(live["u_hat_live"], dtype=np.float64)
        for ei, (_, pe, ce, _) in enumerate(EDGES[:8]):
            if not active_edge_mask[ei]:
                continue
            m_pk = (~bad_global_eff) & ((dcs_w[:, pe] < 0.40) | (dcs_w[:, ce] < 0.40))
            for i0, i1 in _find_true_bouts(t_s, rc, m_pk, min_dur_s=0.35, max_gap_s=0.25):
                poke_bouts_count += 1
                du_pk = float(np.max(np.linalg.norm(u_live[i0:i1 + 1, ei] - u_live[i0, ei], axis=-1)) * 100.0)
                if du_pk > poke_max_du_cm:
                    poke_max_du_cm = du_pk

    # Unobservable mount pull (deg) when obs_mount < 0.25 (e.g. off-axis leans / unobs stand)
    mount_unobs_max_dm_deg = 0.0
    if has_v2:
        om_deg = np.asarray(live["online_mount_deg"], dtype=np.float64)
        for k in range(7):
            if not active_slot_mask[k]:
                continue
            m_mu = (~bad_global_eff) & fresh[:, k] & (obs_mount[:, k] < 0.25)
            for i0, i1 in _find_true_bouts(t_s, rc, m_mu, min_dur_s=2.0, max_gap_s=0.30):
                dm_pk = float(np.max(np.abs(wrap_deg(om_deg[i0:i1 + 1, k] - om_deg[i0, k]))))
                if dm_pk > mount_unobs_max_dm_deg:
                    mount_unobs_max_dm_deg = dm_pk

    kpi_f_pull = {
        "target_zero_bleed": {
            "correcting_frames": corr_slot_frames,
            "bleed_frames": bleed_frames,
            "bleed_events": bleed_events,
            "rate_pct": round(100.0 * bleed_frames / corr_slot_frames, 4) if corr_slot_frames > 0 else 0.0,
            "per_slot": bleed_per_slot,
        },
        "non_upright_hold": _eval_yaw_pull_regime(m_nonup_hold, min_dur_s=2.0),
        "quiet_stand": _eval_yaw_pull_regime(m_quiet_stand, min_dur_s=2.0),
        "sideways_gaze": _eval_yaw_pull_regime(m_side_gaze, min_dur_s=2.0),
        "poke_strap": {
            "available": has_v2,
            "n_bouts": poke_bouts_count,
            "max_du_cm": round(poke_max_du_cm, 3) if has_v2 else None,
        },
        "unobs_mount": {
            "available": has_v2,
            "max_dm_deg": round(mount_unobs_max_dm_deg, 3) if has_v2 else None,
        },
    }

    # KPI-8: Supervisory Detector Flag Counts (slip, recenter, shift, swap)
    slip_ev_times = [float(ev["t_s"]) for ev in (ref.get("strap_shift_events") or []) if "t_s" in ev]
    slip_rising_total = 0
    slip_matched_true = 0
    slip_false_est = 0
    slip_active_frames = 0
    for e in range(9):
        if e < 8 and not active_edge_mask[e]:
            continue
        if e == 8 and (not ctx["is_6t"] or not (active_slot_mask[0] and active_slot_mask[2])):
            continue
        es = flags["edge_slip"][:, e]
        slip_active_frames += int(np.sum(es))
        ris = np.where(np.concatenate(([bool(es[0])], es[1:] & (~es[:-1]))))[0]
        slip_rising_total += int(len(ris))
        for ri in ris:
            t_r = float(t_s[ri])
            if any(abs(t_r - ts_ev) <= 15.0 for ts_ev in slip_ev_times):
                slip_matched_true += 1
            else:
                slip_false_est += 1

    rc_pad_mask = np.zeros(n, dtype=bool)
    rc_idx_live = np.where(np.concatenate(([False], rc[1:] != rc[:-1])))[0]
    for ri in rc_idx_live:
        rc_pad_mask |= (np.abs(t_s - t_s[ri]) <= 1.0)

    rec_stab = flags["recenter_stab"]
    rec_ris = np.where(np.concatenate(([bool(rec_stab[0])], rec_stab[1:] & (~rec_stab[:-1]))))[0] if n else np.zeros(0, dtype=np.int64)
    rec_false_clean = int(np.sum((~ctx["bad_global"][rec_ris]) & (~flags["hmd_lost"][rec_ris]) & (~rc_pad_mask[rec_ris]))) if len(rec_ris) else 0
    hmd_lost_fl = flags["hmd_lost"]
    hmd_lost_events = int(np.sum(np.concatenate(([bool(hmd_lost_fl[0])], hmd_lost_fl[1:] & (~hmd_lost_fl[:-1]))))) if n else 0

    sh_fl = flags["shift"]
    sw_fl = flags["swap"]
    status_j = live.get("status_json") or {}
    rec_trigs_st = status_j.get("summary", {}).get("recenter_triggers") if isinstance(status_j, dict) else None
    rec_fp_freeze = int(rec_trigs_st) if rec_trigs_st is not None else rec_false_clean
    kpi_supervisory = {
        "slip_rising_triggers": slip_rising_total,
        "slip_matched_ref_shifts": slip_matched_true,
        "slip_unmatched_triggers": slip_false_est,
        "slip_active_frames": slip_active_frames,
        "recenter_stab_events": int(len(rec_ris)),
        "recenter_stab_false_clean": rec_false_clean,
        "recenter_fp_on_freeze": rec_fp_freeze,
        "recenter_triggers_status": rec_trigs_st,
        "hmd_lost_events": hmd_lost_events,
        "shift_ever_flagged": bool(np.any(sh_fl)),
        "shift_flag_frames": int(np.sum(sh_fl)),
        "shift_rising_events": int(np.sum(np.concatenate(([bool(sh_fl[0])], sh_fl[1:] & (~sh_fl[:-1]))))) if n else 0,
        "swap_ever_flagged": bool(np.any(sw_fl)),
        "swap_flag_frames": int(np.sum(sw_fl)),
        "swap_rising_events": int(np.sum(np.concatenate(([bool(sw_fl[0])], sw_fl[1:] & (~sw_fl[:-1]))))) if n else 0,
    }

    # KPI-9: Post-Fault Lockup & Recovery Latency (T_rec s, D_dropout_freeze deg/cm)
    # (a) D_dropout_freeze during stale RF (imu_age > 50 ms or disconnected) and HMD stall
    stale_slot_frames = 0
    stale_bouts = 0
    stale_peak_pose_deg = 0.0
    stale_peak_pos_cm = 0.0
    stale_peak_yank_deg = 0.0
    stale_peak_yank_cm = 0.0
    slot_to_bone = {0: 5, 1: 4, 2: 3, 3: 6, 4: 7, 5: 8, 6: 9, 7: 12, 8: 13}
    dt_med_step = max(float(np.median(dt)), 1e-3) if dt.size else 0.00625
    yank_pad_frames = max(1, int(round(0.25 / dt_med_step)))

    for k, bi in slot_to_bone.items():
        if not active_slot_mask[k]:
            continue
        st_k = ((~ctx["imu_connected"][:, k]) | (ctx["imu_age_ms"][:, k] > 50.0)) & (~bad_global_eff)
        stale_slot_frames += int(np.sum(st_k))
        for i0, i1 in _find_true_bouts(t_s, rc, st_k, min_dur_s=0.10, max_gap_s=0.20):
            stale_bouts += 1
            if frame_aligned[i0]:
                pe_deg = float(np.max(geodesic_deg(live_rot[i0:i1 + 1, bi], ref_rot[i0:i1 + 1, bi])))
                pe_cm = float(np.max(np.linalg.norm(live_tail[i0:i1 + 1, bi] - ref_tail[i0:i1 + 1, bi], axis=-1)) * 100.0)
                stale_peak_pose_deg = max(stale_peak_pose_deg, pe_deg)
                stale_peak_pos_cm = max(stale_peak_pos_cm, pe_cm)
            # Reconnect yank within +-0.25s of i1
            i_y1 = min(n - 1, i1 + yank_pad_frames)
            yk_mask = good_step[i0:i_y1 + 1]
            if np.any(yk_mask):
                yk_deg = float(np.max(step_rot_err_deg[i0:i_y1 + 1, bi][yk_mask]))
                if step_pos_err_cm is not None:
                    yk_cm = float(np.max(step_pos_err_cm[i0:i_y1 + 1, bi][yk_mask]))
                else:
                    d_pos = np.linalg.norm((live_tail[1:, bi] - live_tail[:-1, bi]) - (ref_tail[1:, bi] - ref_tail[:-1, bi]), axis=-1) * 100.0
                    yk_cm = float(np.max(np.concatenate(([0.0], d_pos))[i0:i_y1 + 1][yk_mask]))
                stale_peak_yank_deg = max(stale_peak_yank_deg, yk_deg)
                stale_peak_yank_cm = max(stale_peak_yank_cm, yk_cm)

    hmd_stall_frames = int(np.sum(flags["hmd_lost"] | ctx["bad_global"]))
    hmd_stall_peak_step_deg = 0.0
    if np.any(flags["hmd_lost"]):
        hl = flags["hmd_lost"]
        for i0, i1 in _find_true_bouts(t_s, rc, hl, min_dur_s=0.05, max_gap_s=0.20):
            i_y1 = min(n - 1, i1 + yank_pad_frames)
            seg_d = dR_live_step_deg[i0:i_y1 + 1][:, active_bone_mask]
            if seg_d.size:
                hmd_stall_peak_step_deg = max(hmd_stall_peak_step_deg, float(np.max(seg_d)))

    # (b) T_rec: recovery latency from dcs_w < 0.35 disturbance end until hd_weight >= 0.85 (& tilt <= 2.5 deg)
    hd_w = live["hd_weight"] if has_v2 else None
    t_rec_w_list: list[float] = []
    t_rec_pose_list: list[float] = []
    n_dist_bouts = 0
    for k, bi in slot_to_bone.items():
        if not active_slot_mask[k]:
            continue
        dist_k = (dcs_w[:, k] < 0.35) & (~bad_global_eff)
        bouts_d = _find_true_bouts(t_s, rc, dist_k, min_dur_s=0.25, max_gap_s=0.20)
        if not bouts_d:
            continue
        if tilt_diff_deg is not None:
            tilt_b = tilt_diff_deg[:, bi]
        else:
            R_wd = np.einsum("fij,fkj->fik", live_rot[:, bi], ref_rot[:, bi])
            y_dr = np.arctan2(R_wd[:, 0, 2] - R_wd[:, 2, 0], R_wd[:, 0, 0] + R_wd[:, 2, 2])
            Rt_b = np.einsum("fij,fjk->fik", rot_y_mat(-y_dr), R_wd)
            tilt_b = np.degrees(np.arccos(np.clip(0.5 * (Rt_b[:, 0, 0] + Rt_b[:, 1, 1] + Rt_b[:, 2, 2] - 1.0), -1.0, 1.0)))

        for _, i1 in bouts_d:
            # Look ahead up to 20s within same rc for clean post-disturbance recovery span
            if t_mono:
                j_t_lim = int(np.searchsorted(t_s, float(t_s[i1]) + 20.0, side="right"))
                j_end = min(n, j_t_lim)
                if j_end > i1 + 1:
                    rc_chg = np.flatnonzero(rc[i1 + 1:j_end] != rc[i1])
                    if rc_chg.size:
                        j_end = i1 + 1 + int(rc_chg[0])
            else:
                j_end = i1 + 1
                while j_end < n and rc[j_end] == rc[i1] and (t_s[j_end] - t_s[i1]) <= 20.0:
                    j_end += 1
            if j_end <= i1 + 2:
                continue
            clean_post = (dcs_w[i1 + 1:j_end, k] > 0.50) & fresh[i1 + 1:j_end, k] & (~bad_global_eff[i1 + 1:j_end])
            if not np.any(clean_post):
                continue
            n_dist_bouts += 1
            j_clean0 = i1 + 1 + int(np.flatnonzero(clean_post)[0])
            t_clean0 = float(t_s[j_clean0])
            if hd_w is not None:
                ok_w = np.flatnonzero((hd_w[j_clean0:j_end, k] >= 0.85) & (~bad_global_eff[j_clean0:j_end]))
                if len(ok_w):
                    t_rec_w_list.append(float(t_s[j_clean0 + int(ok_w[0])] - t_clean0))
            if frame_aligned[j_clean0]:
                cond_p = (tilt_b[j_clean0:j_end] <= 2.5) & (obs_pose[j_clean0:j_end, k] >= 0.50) & (~bad_global_eff[j_clean0:j_end])
                if hd_w is not None:
                    cond_p &= (hd_w[j_clean0:j_end, k] >= 0.85)
                ok_p = np.flatnonzero(cond_p)
                if len(ok_p):
                    t_rec_pose_list.append(float(t_s[j_clean0 + int(ok_p[0])] - t_clean0))

    kpi_recovery = {
        "D_dropout_freeze": {
            "n_stale_bouts": stale_bouts,
            "stale_slot_frames": stale_slot_frames,
            "peak_pose_err_deg": round(stale_peak_pose_deg, 3),
            "peak_pos_err_cm": round(stale_peak_pos_cm, 3),
            "peak_yank_deg": round(stale_peak_yank_deg, 3),
            "peak_yank_cm": round(stale_peak_yank_cm, 3),
            "hmd_stall_frames": hmd_stall_frames,
            "hmd_stall_peak_step_deg": round(hmd_stall_peak_step_deg, 3),
        },
        "T_rec": {
            "n_disturbance_bouts": n_dist_bouts,
            "n_w_recovered": int(len(t_rec_w_list)),
            "t_unlock_w_s": _lock_lat_stats(t_rec_w_list),
            "n_pose_recovered": int(len(t_rec_pose_list)),
            "t_unlock_pose_s": _lock_lat_stats(t_rec_pose_list),
        },
    }

    # ------------------------------------------------------------------
    # Pillar D: Structural Invariants (KPI-11)
    # ------------------------------------------------------------------
    len_live_eff = len_live if len_live is not None else np.linalg.norm(live_tail[:, :16] - live_head[:, :16], axis=-1)
    if n > 0:
        fin_cols_eff = np.any(np.isfinite(len_live_eff), axis=0)
        if np.any(fin_cols_eff):
            live_internal_stretch_mm = float(
                np.max(
                    np.nanmax(len_live_eff[:, fin_cols_eff], axis=0)
                    - np.nanmin(len_live_eff[:, fin_cols_eff], axis=0)
                )
                * 1000.0
            )
        else:
            live_internal_stretch_mm = 0.0
    else:
        live_internal_stretch_mm = 0.0
    clean_step = good_step[:, None] & (dcs_w_b >= 0.80) & fresh_b & active_bone_mask[None, :]
    n_clean_steps = int(np.sum(clean_step))
    n_c0_live_err10 = int(np.sum(clean_step & (step_rot_err_deg >= 10.0) & (dR_live_step_deg >= 10.0)))
    n_c0_jump25 = int(np.sum(clean_step & (dR_live_step_deg >= 25.0) & (dR_ref_step_deg < 10.0)))
    c0_spike_rate_pct = round(100.0 * n_c0_live_err10 / n_clean_steps, 5) if n_clean_steps > 0 else 0.0
    dq_dt_deg_s = dR_live_step_deg / dt[:, None]

    fin_ls_kpi = live_stretch_mm[np.isfinite(live_stretch_mm)]
    kpi_pillar_d = {
        "max_stretch_mm": round(float(np.max(fin_ls_kpi)), 6) if fin_ls_kpi.size else 0.0,
        "live_internal_stretch_mm": round(live_internal_stretch_mm, 6),
        "nans": int(raw_nans),
        "c0_spike_rate": {
            "n_clean_bone_steps": n_clean_steps,
            "n_step_err_ge_10deg": n_c0_live_err10,
            "n_live_flip_ge_25deg": n_c0_jump25,
            "rate_pct": c0_spike_rate_pct,
            "max_clean_step_err_deg": round(float(np.max(step_rot_err_deg[clean_step])), 3) if n_clean_steps > 0 else 0.0,
            "max_clean_live_step_deg": round(float(np.max(dR_live_step_deg[clean_step])), 3) if n_clean_steps > 0 else 0.0,
            "max_clean_dq_dt_deg_s": round(float(np.max(dq_dt_deg_s[clean_step])), 1) if n_clean_steps > 0 else 0.0,
        },
    }

    kpis_out = {
        "meta": {
            "live_dump_version": int(live.get("version", 1)),
            "has_v2_telemetry": has_v2,
            "has_m_ref_deg": bool(has_m_ref),
            "has_unobservable_mask": bool(_ref_has(ref, "unobservable_mask")),
            "has_propped_lying_mask": bool(_ref_has(ref, "propped_lying_mask")),
            "calibrated_frame_frac": round(float(np.mean(frame_aligned)), 4) if n > 0 else 0.0,
            "unmounted_excluded_frames": int(np.sum(~frame_aligned)),
            "bad_global_frames": int(np.sum(bad_global_eff)),
        },
        "pillar_a": {
            "E_yaw": kpi_e_yaw,
            "E_drift": kpi_e_drift,
            "E_mount": kpi_e_mount,
            "E_strap": kpi_e_strap,
            "E_pose": kpi_e_pose,
        },
        "pillar_b": kpi_pillar_b,
        "pillar_c": {
            "F_pull": kpi_f_pull,
            "supervisory_fpr": kpi_supervisory,
            "recovery": kpi_recovery,
        },
        "pillar_d": kpi_pillar_d,
    }
    if return_ctx:
        return kpis_out, ctx
    return kpis_out


def _count_live_nonfinite(live: dict[str, Any]) -> int:
    bad = 0
    for key in (
        "t_s", "head_pos", "tail_pos", "quat_xyzw", "applied_yaw_deg", "target_yaw_deg", "floor_gain",
        "u_hat_live", "edge_min_eig", "online_mount_deg", "seated_applied_deg", "seated_est_dpm",
        "hd_weight", "svf_node_info", "computed_leg_pos", "leg_tweaks_blend",
    ):
        val = live.get(key)
        if val is None:
            continue
        arr = np.asarray(val)
        if np.issubdtype(arr.dtype, np.floating):
            bad += int(np.sum(~np.isfinite(arr)))
    return bad


def compare_live_and_reference(
    ref: dict[str, Any],
    live: dict[str, Any],
    events: list[dict[str, Any]] | None = None,
    top_k: int = 12,
    gate_mode: bool = False,
    return_shared: bool = False,
    mode: str | None = None,
) -> Any:
    """Compute the 6-metric Radar-SNR Live-vs-Reference scorecard and Top-K anomaly windows.

    When `gate_mode=True`, skips dead `zp_filtfilt_exact` / `project_so3` / `per_bone` / `per_joint`
    tables that `run_ref_spike_gate.py` never consumes (keeping standalone `gate_mode=False` 100% intact).
    When `return_shared=True`, returns `(res, shared)` so callers can reuse precomputed arrays.
    """
    n_ref = int(ref["n_frames"])
    n_live = int(live["n_frames"])
    idx = np.asarray(live["frame_idx"], dtype=np.int64)
    if np.any(idx < 0) or np.any(idx >= n_ref):
        raise ValueError(f"Frame index out of range: max_idx={int(np.max(idx))}, n_ref={n_ref}")
    n = n_live
    layout = int(live["layout"])
    is_id = bool(n == n_ref and (n == 0 or (idx[0] == 0 and idx[-1] == n - 1 and np.all(np.diff(idx) == 1))))

    t_s = _slice_ref_arr(ref["t_s"], idx, is_id, np.float64)
    dt = np.diff(t_s, prepend=t_s[0] - float(np.median(np.diff(t_s[:min(400, n)]))) if n > 1 else 0.00625)
    dt = np.clip(dt, 1e-4, 0.25)
    rc = _slice_ref_arr(ref["rc"], idx, is_id, np.int32)
    bad_global = _slice_ref_arr(ref["bad_global"], idx, is_id, bool) if _ref_has(ref, "bad_global") else np.zeros(n, dtype=bool)
    if _ref_has(ref, "pause_tracking"):
        bad_global = bad_global | _slice_ref_arr(ref["pause_tracking"], idx, is_id, bool)

    ref_head = _slice_ref_arr(ref["bone_head_pos"], idx, is_id, np.float64)
    ref_tail = _slice_ref_arr(ref["bone_tail_pos"], idx, is_id, np.float64)
    ref_rot = _slice_ref_arr(ref["bone_rot"], idx, is_id, np.float64)
    if not gate_mode:
        ref_vel = _slice_ref_arr(ref["bone_vel"], idx, is_id, np.float64)
        ref_omega = _slice_ref_arr(ref["bone_ang_vel_deg_s"], idx, is_id, np.float64)
    ref_lens = np.asarray(ref["bone_expected_lens"], dtype=np.float64)
    y_floor_m = float(ref["y_floor_m"])

    if "_precomputed_live_nans" in live:
        raw_nans = int(live["_precomputed_live_nans"])
    else:
        raw_nans = _count_live_nonfinite(live)
    live_head = np.asarray(live["head_pos"], dtype=np.float64)
    live_tail = np.asarray(live["tail_pos"], dtype=np.float64)
    live_rot = q_to_mat(np.asarray(live["quat_xyzw"], dtype=np.float64))

    oy_b, op_b, sy_b = compute_bone_snr_masks(ref, layout)
    if not is_id:
        oy_b, op_b, sy_b = oy_b[idx], op_b[idx], sy_b[idx]

    # 1. 3D position diff (cm)
    pos_diff_m = np.linalg.norm(live_tail - ref_tail, axis=-1)
    pos_diff_cm = pos_diff_m * 100.0

    # 2. Full 3D orientation diff: Total = World-Y Yaw (+) Orthogonal Pitch/Roll Tilt
    R_world_diff = np.matmul(live_rot, ref_rot.swapaxes(-1, -2))
    tr_o = R_world_diff[:, :, 0, 0] + R_world_diff[:, :, 1, 1] + R_world_diff[:, :, 2, 2]
    orient_tot_deg = np.degrees(np.arccos(np.clip(0.5 * (tr_o - 1.0), -1.0, 1.0)))
    yaw_diff_rad = np.arctan2(
        R_world_diff[:, :, 0, 2] - R_world_diff[:, :, 2, 0],
        R_world_diff[:, :, 0, 0] + R_world_diff[:, :, 2, 2],
    )
    yaw_diff_deg = np.abs(wrap_deg(yaw_diff_rad * RAD2DEG))

    # Scalar trace of Ry(-yaw) @ R_world_diff (bit-identical, eliminates 2x (N,18,3,3) tensors)
    cy, sy = np.cos(-yaw_diff_rad), np.sin(-yaw_diff_rad)
    t00 = cy * R_world_diff[:, :, 0, 0] + sy * R_world_diff[:, :, 2, 0]
    t11 = R_world_diff[:, :, 1, 1]
    t22 = (-sy) * R_world_diff[:, :, 0, 2] + cy * R_world_diff[:, :, 2, 2]
    tr_t = np.clip(0.5 * (t00 + t11 + t22 - 1.0), -1.0, 1.0)
    tilt_diff_deg = np.arccos(tr_t) * RAD2DEG

    # 3. Per-joint local angle diff (deg) via cyclic trace identity:
    # tr((Lp^T Lc)^T (Rp^T Rc)) = sum((Lp Rp^T) * (Lc Rc^T)) = sum(D_p * D_c)
    joint_names = [sp[0] for sp in JOINT_SPECS]
    n_joints = len(JOINT_SPECS)
    local_diff_deg = np.zeros((n, n_joints), dtype=np.float64)
    joint_obs = np.zeros((n, n_joints), dtype=np.float64)
    for ji, (_, c_b, p_b) in enumerate(JOINT_SPECS):
        tr_j = np.einsum("fij,fij->f", R_world_diff[:, p_b], R_world_diff[:, c_b])
        local_diff_deg[:, ji] = np.degrees(np.arccos(np.clip(0.5 * (tr_j - 1.0), -1.0, 1.0)))
        if c_b in (16, 17):
            joint_obs[:, ji] = np.minimum(op_b[:, c_b], oy_b[:, c_b])
        else:
            joint_obs[:, ji] = np.minimum(op_b[:, p_b], op_b[:, c_b])
    del R_world_diff

    # 4. Bone-length stretch (mm) & floor penetration (cm)
    # Measure true live bone rigidity against live's own per-bone median length so canonical_user
    # or HMD-fallback reference proportions never false-fail KPI-11 against stale .meta.json lengths.
    len_live = np.linalg.norm(live_tail[:, :16] - live_head[:, :16], axis=-1)
    live_base_lens = np.full(len_live.shape[1], np.nan, dtype=np.float64)
    if n > 0:
        fin_live_cols = np.any(np.isfinite(len_live), axis=0)
        if np.any(fin_live_cols):
            live_base_lens[fin_live_cols] = np.nanmedian(len_live[:, fin_live_cols], axis=0)
        live_stretch_mm = np.abs(len_live - live_base_lens[None, :]) * 1000.0
    else:
        live_stretch_mm = np.zeros_like(len_live)
    live_vs_ref_bo_delta_mm = np.abs(live_base_lens - ref_lens[:16]) * 1000.0 if n > 0 else np.zeros(0, dtype=np.float64)
    len_ref = np.linalg.norm(ref_tail[:, :16] - ref_head[:, :16], axis=-1)
    ref_stretch_mm = np.abs(len_ref - ref_lens[None, :16]) * 1000.0

    # Floor penetration on ankles (8, 9) and feet (10, 11)
    min_y_live = np.min(live_tail[:, [8, 9, 10, 11], 1], axis=-1)
    min_y_ref = np.min(ref_tail[:, [8, 9, 10, 11], 1], axis=-1)
    pen_live_cm = np.maximum(0.0, (y_floor_m - min_y_live) * 100.0)
    pen_ref_cm = np.maximum(0.0, (y_floor_m - min_y_ref) * 100.0)
    up_mask = _slice_ref_arr(ref["is_upright_obs"], idx, is_id, bool) & (~bad_global)

    # 5. Velocity, angular-velocity & step-jump spike diffs
    good_step = np.zeros(n, dtype=bool)
    if n > 1:
        good_step[1:] = (dt[1:] < 0.05) & (rc[1:] == rc[:-1]) & (~bad_global[1:]) & (~bad_global[:-1])
    # Suppress reset/re-anchor transitions +-0.35 s around rc transitions
    rc_idx = np.where(np.concatenate(([False], rc[1:] != rc[:-1])))[0] if n > 1 else np.zeros(0, dtype=np.int64)
    for r_i in rc_idx:
        t_cut = t_s[r_i]
        good_step[(t_s >= t_cut - 0.35) & (t_s <= t_cut + 0.35)] = False

    step_pos_err_cm = np.zeros((n, 18), dtype=np.float64)
    step_rot_err_deg = np.zeros((n, 18), dtype=np.float64)
    dR_live_step_deg = np.zeros((n, 18), dtype=np.float64)
    dR_ref_step_deg = np.zeros((n, 18), dtype=np.float64)
    if n > 1:
        d_pos_live = live_tail[1:] - live_tail[:-1]
        d_pos_ref = ref_tail[1:] - ref_tail[:-1]
        step_pos_err_cm[1:] = np.linalg.norm(d_pos_live - d_pos_ref, axis=-1) * 100.0
        # Cyclic trace + fused einsum avoids allocating 3x (N,18,3,3) temporaries
        E_mat = np.matmul(live_rot.swapaxes(-1, -2), ref_rot)
        tr_s = np.einsum("fbij,fbij->fb", E_mat[1:], E_mat[:-1])
        step_rot_err_deg[1:] = np.degrees(np.arccos(np.clip(0.5 * (tr_s - 1.0), -1.0, 1.0)))
        del E_mat
        tr_dl = np.einsum("fbij,fbij->fb", live_rot[1:], live_rot[:-1])
        tr_dr = np.einsum("fbij,fbij->fb", ref_rot[1:], ref_rot[:-1])
        dR_live_step_deg[1:] = np.degrees(np.arccos(np.clip(0.5 * (tr_dl - 1.0), -1.0, 1.0)))
        dR_ref_step_deg[1:] = np.degrees(np.arccos(np.clip(0.5 * (tr_dr - 1.0), -1.0, 1.0)))
    step_pos_err_cm[~good_step] = 0.0
    step_rot_err_deg[~good_step] = 0.0

    # Smoothed velocity & angular velocity + per-bone/per-joint tables (skipped in gate_mode)
    if gate_mode:
        per_bone_stats: dict[str, dict[str, Any]] = {}
        per_joint_stats: dict[str, dict[str, Any]] = {}
    else:
        tau8 = 1.0 / (2.0 * math.pi * 8.0)
        z_but = 0.7071067811865476
        t_filt = t_s.copy()
        for r_i in rc_idx:
            t_filt[r_i:] += 1.0
        live_pos_sm = zp_filtfilt_exact(live_tail.reshape(n, 54), t_filt, tau8, z_but).reshape(n, 18, 3) if n > 2 else live_tail.copy()
        live_rot_sm = project_so3(zp_filtfilt_exact(live_rot.reshape(n, 162), t_filt, tau8, z_but).reshape(n, 18, 3, 3)) if n > 2 else live_rot.copy()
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
        per_bone_stats = {}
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

        per_joint_stats = {}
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

    cplan = build_cusum_plan(dt, rc, block_size=256)
    all_windows: list[dict[str, Any]] = []
    for bi, bname in enumerate(BONE_NAMES):
        oy_col = oy_b[:, bi]
        op_col = op_b[:, bi]
        op_ge = op_col >= 0.50
        z_y = np.where(oy_col >= 0.50, (oy_col * yaw_diff_deg[:, bi]) / sig_yaw_mat[:, bi], 0.0)
        z_t = np.where(op_ge, (op_col * tilt_diff_deg[:, bi]) / sig_tilt_b[bi], 0.0)
        z_p = np.where(op_ge, (op_col * pos_diff_cm[:, bi]) / sig_pos_b[bi], 0.0)
        z_s = np.where(
            op_ge & good_step,
            op_col * np.maximum(step_pos_err_cm[:, bi] / 1.8, step_rot_err_deg[:, bi] / 3.5),
            0.0,
        )
        all_windows.extend(_extract_cusum_windows(t_s, dt, z_y, yaw_diff_deg[:, bi], oy_col, rc, bname, "YAW_DEG", "deg", plan=cplan))
        all_windows.extend(_extract_cusum_windows(t_s, dt, z_t, tilt_diff_deg[:, bi], op_col, rc, bname, "TILT_DEG", "deg", plan=cplan))
        all_windows.extend(_extract_cusum_windows(t_s, dt, z_p, pos_diff_cm[:, bi], op_col, rc, bname, "POS_CM", "cm", plan=cplan))
        all_windows.extend(_extract_cusum_windows(
            t_s, dt, z_s, step_rot_err_deg[:, bi], op_col * good_step, rc, bname, "SPIKE", "deg/f", plan=cplan
        ))

    for ji, jname in enumerate(joint_names):
        sig_loc = 6.0 if ji in (13, 14, 15, 16) else 4.5
        jo_col = joint_obs[:, ji]
        z_loc = np.where(jo_col >= 0.50, (jo_col * local_diff_deg[:, ji]) / sig_loc, 0.0)
        all_windows.extend(_extract_cusum_windows(t_s, dt, z_loc, local_diff_deg[:, ji], jo_col, rc, jname, "LOCAL_DEG", "deg", plan=cplan))

    all_windows.sort(key=lambda w: -w["rank_score"])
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
                "live_tgt_zero_drops": int(np.sum((np.abs(app_k[:-1]) > 2.0) & (np.abs(tgt_k[1:]) < 0.05))) if n > 1 else 0,
            }

    kpi_out = _compute_kpis(
        ref=ref,
        live=live,
        idx=idx,
        layout=layout,
        t_s=t_s,
        dt=dt,
        rc=rc,
        live_head=live_head,
        live_tail=live_tail,
        live_rot=live_rot,
        ref_head=ref_head,
        ref_tail=ref_tail,
        ref_rot=ref_rot,
        oy_b=oy_b,
        op_b=op_b,
        local_diff_deg=local_diff_deg,
        live_stretch_mm=live_stretch_mm,
        pen_live_cm=pen_live_cm,
        y_floor_m=y_floor_m,
        good_step=good_step,
        step_rot_err_deg=step_rot_err_deg,
        dR_live_step_deg=dR_live_step_deg,
        dR_ref_step_deg=dR_ref_step_deg,
        raw_nans=raw_nans,
        is_id=is_id,
        tilt_diff_deg=tilt_diff_deg,
        len_live=len_live,
        step_pos_err_cm=step_pos_err_cm,
        return_ctx=return_shared,
    )
    if return_shared:
        kpis, kpi_ctx = kpi_out
    else:
        kpis = kpi_out
        kpi_ctx = None

    up_pen_live = pen_live_cm[up_mask & np.isfinite(pen_live_cm)]
    all_pen_live = pen_live_cm[np.isfinite(pen_live_cm)]
    up_pen_ref = pen_ref_cm[up_mask & np.isfinite(pen_ref_cm)]
    all_pen_ref = pen_ref_cm[np.isfinite(pen_ref_cm)]
    fin_live_str = live_stretch_mm[np.isfinite(live_stretch_mm)]
    fin_ref_str = ref_stretch_mm[np.isfinite(ref_stretch_mm)]
    fin_bo_delta = live_vs_ref_bo_delta_mm[np.isfinite(live_vs_ref_bo_delta_mm)]

    eff_mode = str(mode if mode is not None else live.get("mode", "normal"))
    continuous_curve = evaluate_continuous_curves(
        ref=ref,
        live=live,
        recording_name=str(ref.get("rec_id", "")),
        mode=eff_mode,
        status_json=live.get("status_json"),
    )

    res = {
        "rec_id": ref["rec_id"],
        "mode": eff_mode,
        "layout": layout,
        "stride": int(live["stride"]),
        "live_dump_version": int(live.get("version", 1)),
        "engine": str(live.get("engine", "java")),
        "n_frames": n,
        "dur_s": float(t_s[-1] - t_s[0]) if n > 1 else 0.0,
        "ref_algo_hash": ref["ref_algo_hash"],
        "proportions_source": ref["proportions_source"],
        "replay_wall_s": live.get("replay_wall_s", 0.0),
        "stretch_and_floor": {
            "live_max_stretch_mm": float(np.max(fin_live_str)) if fin_live_str.size else 0.0,
            "live_internal_stretch_mm": float(kpis["pillar_d"]["live_internal_stretch_mm"]),
            "live_vs_ref_bo_delta_mm": float(np.max(fin_bo_delta)) if fin_bo_delta.size else 0.0,
            "ref_max_stretch_mm": float(np.max(fin_ref_str)) if fin_ref_str.size else 0.0,
            "y_floor_m": y_floor_m,
            "live_floor_pen_upright_p95_cm": float(np.percentile(up_pen_live, 95)) if up_pen_live.size else 0.0,
            "live_floor_pen_max_cm": float(np.max(all_pen_live)) if all_pen_live.size else 0.0,
            "ref_floor_pen_upright_p95_cm": float(np.percentile(up_pen_ref, 95)) if up_pen_ref.size else 0.0,
            "ref_floor_pen_max_cm": float(np.max(all_pen_ref)) if all_pen_ref.size else 0.0,
        },
        "per_bone": per_bone_stats,
        "per_joint": per_joint_stats,
        "top_anomalies": ranked_top,
        "total_anomaly_windows": len(all_windows),
        "raw_arm_diagnostics": raw_arm_diag,
        "continuous_curve": continuous_curve,
        "kpis": kpis,
    }
    if return_shared:
        shared = {
            "idx": idx,
            "is_id": is_id,
            "t_s": t_s,
            "dt": dt,
            "rc": rc,
            "live_head": live_head,
            "live_tail": live_tail,
            "live_rot": live_rot,
            "ref_rot": ref_rot,
            "len_live": len_live,
            "oy_b": oy_b,
            "op_b": op_b,
            "orient_tot_deg": orient_tot_deg,
            "pos_err_mm": pos_diff_m * 1000.0,
            "yaw_diff_rad": yaw_diff_rad,
            "tilt_err_deg": tilt_diff_deg,
            "dR_live_step_deg": dR_live_step_deg,
            "dR_ref_step_deg": dR_ref_step_deg,
            "raw_nans": raw_nans,
            "kpi_ctx": kpi_ctx,
        }
        return res, shared
    return res


def _fmt_triple(st: dict[str, float | None], fmt: str = "{:.1f}") -> str:
    if not st or st["n"] == 0 or st["med"] is None:
        return "   -  /  -  /  - "
    return f"{fmt.format(st['med']):>5s}/{fmt.format(st['p95']):>5s}/{fmt.format(st['max']):>5s}"


def _fmt_kpi_quad(st: dict[str, Any] | None, unit: str = "") -> str:
    if not st or st.get("n", 0) == 0 or st.get("mean") is None:
        return f"n=0 (no samples)"
    u = f" {unit}" if unit else ""
    return f"n={st['n']} mu={st['mean']:+.2f} sig={st['sigma']:.2f} p95={st['p95']:.2f} max={st['max']:.2f}{u}"


def _fmt_lock(blk: dict[str, Any]) -> str:
    nw = blk.get("n_windows", 0)
    if nw == 0 or blk.get("r_lock_pct") is None:
        return f"0/{nw} (no windows)"
    tl = blk.get("t_lock_s", {})
    if tl.get("p50") is None:
        return f"{blk['n_locked']}/{nw} ({blk['r_lock_pct']:.1f}%) T_lock=-/-/-"
    return f"{blk['n_locked']}/{nw} ({blk['r_lock_pct']:.1f}%) T_lock p50/p95/max={tl.get('p50')}/{tl.get('p95')}/{tl.get('max')}s"


def format_comparison_report(res: dict[str, Any]) -> str:
    """Render concise Radar-SNR scorecard + Top-K ranked anomaly windows + Continuous KPIs."""
    sf = res["stretch_and_floor"]
    eng = str(res.get("engine", "java"))
    replay_lbl = "py_replay" if eng == "python" else "jar_replay"
    lines = [
        f"=== Live-vs-Reference 6-Metric Radar Scorecard: {res['rec_id']} ({res['layout']}T, stride={res['stride']}, SLIMELV{res.get('live_dump_version', 1)}, engine={eng}) ===",
        f"Frames={res['n_frames']:,d} | dur={res['dur_s']:.2f}s | props={res['proportions_source']} | "
        f"ref_hash={res['ref_algo_hash'][:12]} | {replay_lbl}={res['replay_wall_s']:.2f}s",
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

    kpis = res.get("kpis")
    if kpis:
        pa, pb, pc, pd = kpis["pillar_a"], kpis["pillar_b"], kpis["pillar_c"], kpis["pillar_d"]
        km = kpis["meta"]
        lines.append("")
        lines.append(
            f"[KPI] Continuous Radar/Kalman Scorecard (calFrac={km['calibrated_frame_frac']*100:.1f}%, "
            f"v2={km['has_v2_telemetry']}, m_ref={km['has_m_ref_deg']}):"
        )
        lines.append(f"  [A] E_yaw (causalWalk):  {_fmt_kpi_quad(pa['E_yaw']['causal_walk'], 'deg')}")
        lines.append(f"      E_yaw (allUpright):  {_fmt_kpi_quad(pa['E_yaw']['all_upright'], 'deg')}")
        lines.append(f"      E_yaw (reset dPsi):  {_fmt_kpi_quad(pa['E_yaw']['resets']['stats'], 'deg')}")
        lines.append(f"      E_drift (sit/lie):   {_fmt_kpi_quad(pa['E_drift']['slope_err_dpm'], 'dpm')}")
        lines.append(f"      E_mount:             {_fmt_kpi_quad(pa['E_mount']['overall'], 'deg')}")
        lines.append(f"      E_strap (euclid):    {_fmt_kpi_quad(pa['E_strap']['euclid_cm'], 'cm')}")
        lines.append(f"      E_pose (local/xyz):  rot={_fmt_kpi_quad(pa['E_pose']['E_local_rot_deg']['overall'], 'deg')} | xyz={_fmt_kpi_quad(pa['E_pose']['E_end_xyz_cm']['overall'], 'cm')}")
        lines.append(f"      E_floor:             {_fmt_kpi_quad(pa['E_pose']['E_floor_cm'], 'cm')}")
        lines.append(f"  [B] R_lock / T_lock:     yaw={_fmt_lock(pb['yaw_walk'])} | strap={_fmt_lock(pb['strap'])} | mount={_fmt_lock(pb['mount'])}")
        zb = pc["F_pull"]["target_zero_bleed"]
        sfpr = pc["supervisory_fpr"]
        rec = pc["recovery"]
        lines.append(
            f"  [C] targetZeroBleed={zb['rate_pct']:.3f}% ({zb['bleed_events']} ev) | "
            f"F_pull(hold/qStand/gaze)={pc['F_pull']['non_upright_hold']['max_abs_d_app_deg']:.2f}/"
            f"{pc['F_pull']['quiet_stand']['max_abs_d_app_deg']:.2f}/{pc['F_pull']['sideways_gaze']['max_abs_d_app_deg']:.2f} deg | "
            f"FPR(slip/recFP/sh/sw)={sfpr['slip_unmatched_triggers']}/{sfpr['recenter_fp_on_freeze']}/"
            f"{sfpr['shift_rising_events']}/{sfpr['swap_rising_events']}"
        )
        tw = rec["T_rec"]["t_unlock_w_s"]
        tw_s = f"{tw['p95']}/{tw['max']}s" if tw.get("p95") is not None else "-/-"
        lines.append(
            f"      D_dropout(pose/cm)={rec['D_dropout_freeze']['peak_pose_err_deg']:.1f}deg/"
            f"{rec['D_dropout_freeze']['peak_pos_err_cm']:.1f}cm | T_rec(w p95/max)={tw_s}"
        )
        lines.append(
            f"  [D] maxStretch={pd['max_stretch_mm']:.6f}mm (internal={pd['live_internal_stretch_mm']:.6f}mm) | "
            f"nans={pd['nans']} | c0_spike_rate={pd['c0_spike_rate']['rate_pct']:.5f}%"
        )

    cc = res.get("continuous_curve")
    if isinstance(cc, dict):
        lines.append("")
        lines.append(format_continuous_curve_summary(cc))

    return "\n".join(lines)


def _abs_diff_stats(arr: np.ndarray) -> dict[str, float | int]:
    a = np.asarray(arr, dtype=np.float64)
    fin = a[np.isfinite(a)]
    if fin.size == 0:
        return {"n": 0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": int(fin.size),
        "mean": round(float(np.mean(fin)), 6),
        "p95": round(float(np.percentile(fin, 95)), 6),
        "max": round(float(np.max(fin)), 6),
    }


def _extract_kpi_flat_rows(res: dict[str, Any]) -> list[tuple[str, str, float | None, str]]:
    """Extract ordered (kpi_id, label, value, unit) rows covering all 11 KPIs."""
    kpis = res.get("kpis") or {}
    pa = kpis.get("pillar_a", {})
    pb = kpis.get("pillar_b", {})
    pc = kpis.get("pillar_c", {})
    pd = kpis.get("pillar_d", {})

    def _g(d: Any, *keys: str) -> float | None:
        cur = d
        for k in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        if cur is None:
            return None
        try:
            v = float(cur)
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    return [
        ("KPI-1", "E_yaw(causal) p95", _g(pa, "E_yaw", "causal_walk", "p95"), "deg"),
        ("KPI-1", "E_yaw(causal) max", _g(pa, "E_yaw", "causal_walk", "max"), "deg"),
        ("KPI-1", "E_yaw(upright) p95", _g(pa, "E_yaw", "all_upright", "p95"), "deg"),
        ("KPI-1", "E_yaw(reset dPsi) p95", _g(pa, "E_yaw", "resets", "stats", "p95"), "deg"),
        ("KPI-2", "E_drift(sit/lie) p95", _g(pa, "E_drift", "slope_err_dpm", "p95"), "dpm"),
        ("KPI-3", "E_mount p95", _g(pa, "E_mount", "overall", "p95"), "deg"),
        ("KPI-4", "E_strap(euclid) p95", _g(pa, "E_strap", "euclid_cm", "p95"), "cm"),
        ("KPI-5", "E_pose(local rot) p95", _g(pa, "E_pose", "E_local_rot_deg", "overall", "p95"), "deg"),
        ("KPI-5", "E_pose(end xyz) p95", _g(pa, "E_pose", "E_end_xyz_cm", "overall", "p95"), "cm"),
        ("KPI-5", "E_floor p95", _g(pa, "E_pose", "E_floor_cm", "p95"), "cm"),
        ("KPI-6", "R_lock(yaw_walk)", _g(pb, "yaw_walk", "r_lock_pct"), "%"),
        ("KPI-6", "T_lock(yaw_walk) p95", _g(pb, "yaw_walk", "t_lock_s", "p95"), "s"),
        ("KPI-6", "R_lock(strap)", _g(pb, "strap", "r_lock_pct"), "%"),
        ("KPI-6", "R_lock(mount)", _g(pb, "mount", "r_lock_pct"), "%"),
        ("KPI-7", "target_zero_bleed", _g(pc, "F_pull", "target_zero_bleed", "rate_pct"), "%"),
        ("KPI-7", "F_pull(hold) max", _g(pc, "F_pull", "non_upright_hold", "max_abs_d_app_deg"), "deg"),
        ("KPI-7", "F_pull(qStand) max", _g(pc, "F_pull", "quiet_stand", "max_abs_d_app_deg"), "deg"),
        ("KPI-7", "F_pull(gaze) max", _g(pc, "F_pull", "sideways_gaze", "max_abs_d_app_deg"), "deg"),
        ("KPI-8", "FPR slip unmatched", _g(pc, "supervisory_fpr", "slip_unmatched_triggers"), "cnt"),
        ("KPI-8", "FPR recenter FP", _g(pc, "supervisory_fpr", "recenter_fp_on_freeze"), "cnt"),
        ("KPI-8", "FPR shift events", _g(pc, "supervisory_fpr", "shift_rising_events"), "cnt"),
        ("KPI-8", "FPR swap events", _g(pc, "supervisory_fpr", "swap_rising_events"), "cnt"),
        ("KPI-9", "D_dropout peak pose", _g(pc, "recovery", "D_dropout_freeze", "peak_pose_err_deg"), "deg"),
        ("KPI-9", "D_dropout peak pos", _g(pc, "recovery", "D_dropout_freeze", "peak_pos_err_cm"), "cm"),
        ("KPI-9", "T_rec(w) p95", _g(pc, "recovery", "T_rec", "t_unlock_w_s", "p95"), "s"),
        ("KPI-10", "Anom windows total", float(res.get("total_anomaly_windows", 0)), "cnt"),
        ("KPI-11", "Max stretch (live dev)", _g(pd, "max_stretch_mm"), "mm"),
        ("KPI-11", "Max stretch (int)", _g(pd, "live_internal_stretch_mm"), "mm"),
        ("KPI-11", "Live NaNs", _g(pd, "nans"), "cnt"),
        ("KPI-11", "C0 spike rate", _g(pd, "c0_spike_rate", "rate_pct"), "%"),
    ]


def compare_python_vs_java(
    live_java: dict[str, Any],
    live_py: dict[str, Any],
    res_java: dict[str, Any],
    res_py: dict[str, Any],
) -> dict[str, Any]:
    """Compute frame-level telemetry diff + side-by-side 11-KPI diff between Java and Python."""
    n_java = int(live_java["n_frames"])
    n_py = int(live_py["n_frames"])
    n_cmp = min(n_java, n_py)

    yaw_app_diff = np.abs(wrap_deg(live_py["applied_yaw_deg"][:n_cmp] - live_java["applied_yaw_deg"][:n_cmp]))
    yaw_tgt_diff = np.abs(wrap_deg(live_py["target_yaw_deg"][:n_cmp] - live_java["target_yaw_deg"][:n_cmp]))
    head_pos_mm = np.linalg.norm(live_py["head_pos"][:n_cmp] - live_java["head_pos"][:n_cmp], axis=-1) * 1000.0
    tail_pos_mm = np.linalg.norm(live_py["tail_pos"][:n_cmp] - live_java["tail_pos"][:n_cmp], axis=-1) * 1000.0

    qj = live_java["quat_xyzw"][:n_cmp]
    qp = live_py["quat_xyzw"][:n_cmp]
    qj_n = qj / np.maximum(np.linalg.norm(qj, axis=-1, keepdims=True), 1e-12)
    qp_n = qp / np.maximum(np.linalg.norm(qp, axis=-1, keepdims=True), 1e-12)
    dots = np.clip(np.abs(np.sum(qj_n * qp_n, axis=-1)), 0.0, 1.0)
    quat_deg = np.degrees(2.0 * np.arccos(dots))

    frame_diff: dict[str, Any] = {
        "n_frames_java": n_java,
        "n_frames_python": n_py,
        "n_frames_compared": n_cmp,
        "applied_yaw_abs_deg": _abs_diff_stats(yaw_app_diff),
        "target_yaw_abs_deg": _abs_diff_stats(yaw_tgt_diff),
        "bone_head_pos_mm": _abs_diff_stats(head_pos_mm),
        "bone_tail_pos_mm": _abs_diff_stats(tail_pos_mm),
        "bone_quat_deg": _abs_diff_stats(quat_deg),
        "ah_state_match_pct": round(
            float(np.mean(live_py["ah_state_code"][:n_cmp] == live_java["ah_state_code"][:n_cmp]) * 100.0), 4
        ) if n_cmp > 0 else 100.0,
        "live_flags_match_pct": round(
            float(np.mean(live_py["live_flags"][:n_cmp] == live_java["live_flags"][:n_cmp]) * 100.0), 4
        ) if n_cmp > 0 else 100.0,
    }

    if live_java.get("has_v2") and live_py.get("has_v2"):
        for key, label, scale in (
            ("online_mount_deg", "online_mount_abs_deg", 1.0),
            ("seated_applied_deg", "seated_applied_abs_deg", 1.0),
            ("hd_weight", "hd_weight_abs", 1.0),
            ("u_hat_live", "u_hat_abs_mm", 1000.0),
        ):
            aj = live_java.get(key)
            ap_arr = live_py.get(key)
            if aj is not None and ap_arr is not None:
                frame_diff[label] = _abs_diff_stats(np.abs(ap_arr[:n_cmp] - aj[:n_cmp]) * scale)

    j_rows = _extract_kpi_flat_rows(res_java)
    p_rows = _extract_kpi_flat_rows(res_py)
    kpi_rows: list[dict[str, Any]] = []
    for (kid, lbl, jv, unit), (_, _, pv, _) in zip(j_rows, p_rows):
        delta = (pv - jv) if (jv is not None and pv is not None) else None
        kpi_rows.append({
            "kpi": kid,
            "metric": lbl,
            "unit": unit,
            "java": None if jv is None else round(jv, 5),
            "python": None if pv is None else round(pv, 5),
            "delta_py_minus_java": None if delta is None else round(delta, 5),
        })

    return {
        "rec_id": res_java["rec_id"],
        "layout": res_java["layout"],
        "stride": res_java["stride"],
        "java_wall_s": round(float(live_java.get("replay_wall_s", 0.0)), 3),
        "python_wall_s": round(float(live_py.get("replay_wall_s", 0.0)), 3),
        "java_server_version": (live_java.get("status_json") or {}).get("server_version", "java"),
        "python_server_version": (live_py.get("status_json") or {}).get("server_version", "shark_py"),
        "frame_diff": frame_diff,
        "kpi_diff": kpi_rows,
    }


def format_engine_diff_report(diff_obj: dict[str, Any]) -> str:
    """Render side-by-side frame-level & 11-KPI diff table between Java and Python."""
    fd = diff_obj["frame_diff"]
    lines = [
        f"=== Python (shark_py) vs Java ({diff_obj['java_server_version']}) Diff: "
        f"{diff_obj['rec_id']} ({diff_obj['layout']}T, stride={diff_obj['stride']}) ===",
        f"Frames: java={fd['n_frames_java']:,d} python={fd['n_frames_python']:,d} "
        f"compared={fd['n_frames_compared']:,d} | "
        f"wall: java={diff_obj['java_wall_s']:.2f}s python={diff_obj['python_wall_s']:.2f}s | "
        f"ah_state_match={fd['ah_state_match_pct']:.2f}% flags_match={fd['live_flags_match_pct']:.2f}%",
        "",
        "[Frame-Level Telemetry Diff (Python vs Java)]",
        "Channel                  |      Mean |       p95 |       Max | Unit",
        "-" * 67,
    ]
    chan_specs = (
        ("applied_yaw_abs_deg", "applied_yaw_deg", "deg"),
        ("target_yaw_abs_deg", "target_yaw_deg", "deg"),
        ("bone_quat_deg", "bone_quat (18 bones)", "deg"),
        ("bone_head_pos_mm", "bone_head_pos (18)", "mm"),
        ("bone_tail_pos_mm", "bone_tail_pos (18)", "mm"),
        ("online_mount_abs_deg", "online_mount_deg", "deg"),
        ("seated_applied_abs_deg", "seated_applied_deg", "deg"),
        ("hd_weight_abs", "hd_weight", "1"),
        ("u_hat_abs_mm", "u_hat_live", "mm"),
    )
    for key, lbl, unit in chan_specs:
        st = fd.get(key)
        if not isinstance(st, dict):
            continue
        lines.append(
            f"{lbl:24s} | {st['mean']:9.4f} | {st['p95']:9.4f} | {st['max']:9.4f} | {unit}"
        )

    lines.append("")
    lines.append("[11-KPI Side-by-Side Diff (Python - Java)]")
    lines.append("KPI    | Metric                   |      Java |    Python | Delta(P-J) | Unit")
    lines.append("-" * 78)

    def _fval(v: float | None) -> str:
        return "        -" if v is None else f"{v:9.4f}"

    def _fdel(v: float | None) -> str:
        return "         -" if v is None else f"{v:+10.4f}"

    for row in diff_obj["kpi_diff"]:
        lines.append(
            f"{row['kpi']:6s} | {row['metric']:24s} | {_fval(row['java'])} | "
            f"{_fval(row['python'])} | {_fdel(row['delta_py_minus_java'])} | {row['unit']}"
        )
    return "\n".join(lines)


def main() -> None:
    _install_sigterm_handler()
    ap = argparse.ArgumentParser(description="Whole-Skeleton Live-vs-Reference Z-Score Anomaly & Continuous KPI Comparator")
    ap.add_argument("slimebin", help="Path to .slimebin recording")
    ap.add_argument(
        "--engine",
        default="java",
        choices=("java", "python", "diff"),
        help="Replay engine: 'java' (default, EtalonReplayRunner), 'python' (in-process shark_py), or 'diff' (both side-by-side)",
    )
    ap.add_argument(
        "--mode",
        default="normal",
        choices=("normal", "eq0"),
        help="Replay mode: 'normal' (default) or 'eq0' (Equalize @ 0.0 s via build_equalize_seed_from_ref)",
    )
    ap.add_argument(
        "--seed-json",
        type=Path,
        default=None,
        help="Optional explicit Equalize seed JSON path (used with --mode eq0)",
    )
    ap.add_argument(
        "--diff-live-bin",
        type=Path,
        default=None,
        help="Optional baseline SLIMELV2/SLIMELV1 dump to run continuous time-series regression diff against",
    )
    ap.add_argument("--layout", default="auto", choices=("auto", "9", "6"), help="Replay tracker layout (default: auto)")
    ap.add_argument("--stride", type=int, default=1, help="Replay frame stride (default: 1)")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Offline reference cache directory")
    ap.add_argument("--force-ref", action="store_true", help="Force offline reference rebuild")
    ap.add_argument("--live-dump", "--live-bin", dest="live_dump", type=Path, default=None, help="Existing SLIMELV2/SLIMELV1 binary dump to skip replay")
    ap.add_argument("--save-dump", type=Path, default=None, help="Optional path to persist SLIMELV2/SLIMELV1 dump")
    ap.add_argument("--jar", type=Path, default=DEFAULT_JAR, help="Path to compiled slimevr.jar (default: SlimeVR-Server/dist/slimevr.jar)")
    ap.add_argument("--events", type=Path, default=DEFAULT_EVENTS, help="Optional events.csv for window annotation")
    ap.add_argument("--top-k", type=int, default=12, help="Number of worst anomaly windows to list (default: 12)")
    ap.add_argument(
        "--replay-threads",
        "--num-threads",
        dest="replay_threads",
        type=int,
        default=None,
        choices=(1, 2, 3),
        help="Replay worker threads (Java: 1, 2, or 3; Python: 1 or 3; default: 3)",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()
    if args.replay_threads == 2 and args.engine in ("python", "diff"):
        ap.error("Python replay supports --replay-threads / --num-threads 1 or 3")
    if (args.mode == "eq0" or args.seed_json is not None) and args.engine != "python" and args.live_dump is None:
        ap.error("--mode eq0 / --seed-json replay requires --engine python (or --live-dump)")

    slime_path = resolve_input_path(Path(args.slimebin))
    if not slime_path.is_file():
        raise FileNotFoundError(f"Recording not found: {slime_path}")

    if not args.force_ref:
        resolved_ref = resolve_existing_reference_cache_path(slime_path, args.cache_dir)
        if resolved_ref is None:
            raise FileNotFoundError(
                f"Matching .ref.npz cache not found for {slime_path} "
                "(fail-fast; pass --force-ref to rebuild)"
            )

    ref = load_or_build_reference(
        slime_path,
        cache_dir=args.cache_dir,
        force_rebuild=args.force_ref,
        verbose=True,
    )
    layout = (6 if ref["mode_6t"] else 9) if args.layout == "auto" else int(args.layout)
    jar_path = resolve_input_path(args.jar) if args.jar != DEFAULT_JAR else DEFAULT_JAR
    seed_json_path = resolve_input_path(args.seed_json) if args.seed_json is not None else None
    eff_mode = "eq0" if (args.mode == "eq0" or seed_json_path is not None) else "normal"

    def _resolve_tmp_parent() -> Path:
        env_tmp = os.environ.get("SLIMEVR_TMP_DIR", "").strip()
        if env_tmp:
            tp = Path(env_tmp)
        elif os.name == "nt":
            tp = PROJ_ROOT / "to_delete" / "_tmp_live_pose"
        else:
            shm_dir = Path("/dev/shm")
            est_bytes = max(128 * 1024 * 1024, int(slime_path.stat().st_size * 2))
            use_shm = False
            if shm_dir.is_dir() and os.access(shm_dir, os.W_OK):
                try:
                    use_shm = shutil.disk_usage(shm_dir).free >= max(4 * (1024 ** 3), 2 * est_bytes)
                except Exception:
                    use_shm = False
            tp = shm_dir if use_shm else (PROJ_ROOT / "to_delete" / "_tmp_live_pose")
        tp.mkdir(parents=True, exist_ok=True)
        return tp

    def _obtain_live(engine_name: str, allow_live_dump: bool, save_path: Path | None) -> dict[str, Any]:
        if allow_live_dump and args.live_dump is not None:
            loaded = load_live_pose_bin(resolve_input_path(args.live_dump))
            loaded["engine"] = engine_name
            loaded["mode"] = eff_mode
            return loaded
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            if engine_name == "python":
                if eff_mode == "eq0":
                    return run_live_python_eq0_replay(
                        slime_path,
                        save_path,
                        ref=ref,
                        seed_json_path=seed_json_path,
                        layout=layout,
                        num_threads=args.replay_threads,
                    )
                return run_live_python_replay(
                    slime_path,
                    save_path,
                    layout=layout,
                    stride=args.stride,
                    num_threads=args.replay_threads,
                )
            return run_live_jar_replay(
                slime_path,
                save_path,
                layout=layout,
                stride=args.stride,
                jar_path=jar_path,
                replay_threads=args.replay_threads,
                concurrent_jvms=1,
            )
        tmp_parent = _resolve_tmp_parent()
        with tempfile.TemporaryDirectory(prefix=f"slimevr_live_cmp_{engine_name}_", dir=tmp_parent) as tmpdir:
            tmp_bin = Path(tmpdir) / f"{slime_path.stem}_{layout}t_{engine_name}_{eff_mode}.slimepose"
            try:
                if engine_name == "python":
                    if eff_mode == "eq0":
                        return run_live_python_eq0_replay(
                            slime_path,
                            tmp_bin,
                            ref=ref,
                            seed_json_path=seed_json_path,
                            layout=layout,
                            num_threads=args.replay_threads,
                        )
                    return run_live_python_replay(
                        slime_path,
                        tmp_bin,
                        layout=layout,
                        stride=args.stride,
                        num_threads=args.replay_threads,
                    )
                return run_live_jar_replay(
                    slime_path,
                    tmp_bin,
                    layout=layout,
                    stride=args.stride,
                    jar_path=jar_path,
                    replay_threads=args.replay_threads,
                    concurrent_jvms=1,
                )
            finally:
                for leftover in (tmp_bin, Path(str(tmp_bin) + ".status.json")):
                    try:
                        if leftover.exists():
                            leftover.unlink()
                    except Exception:
                        pass

    events = _load_events_for_recording(args.events, ref["rec_id"])

    if args.engine == "diff":
        java_save = args.save_dump
        py_save = (
            args.save_dump.with_name(args.save_dump.stem + ".python" + args.save_dump.suffix)
            if args.save_dump is not None
            else None
        )
        live_java = _obtain_live("java", allow_live_dump=True, save_path=java_save)
        live_py = _obtain_live("python", allow_live_dump=False, save_path=py_save)
        res_java = compare_live_and_reference(ref, live_java, events=events, top_k=args.top_k, mode=eff_mode)
        res_py = compare_live_and_reference(ref, live_py, events=events, top_k=args.top_k, mode=eff_mode)
        diff_obj = compare_python_vs_java(live_java, live_py, res_java, res_py)

        print()
        print(format_engine_diff_report(diff_obj))

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            out_payload = {
                "engine": "diff",
                "engine_diff": diff_obj,
                "java": res_java,
                "python": res_py,
            }
            args.json_out.write_text(json.dumps(out_payload, indent=2, allow_nan=False) + "\n", encoding="ascii")
            print(f"\nSaved diff scorecard JSON: {args.json_out}")
        return

    live = _obtain_live(args.engine, allow_live_dump=True, save_path=args.save_dump)
    res = compare_live_and_reference(ref, live, events=events, top_k=args.top_k, mode=eff_mode)

    print()
    print(format_comparison_report(res))

    if args.diff_live_bin is not None:
        base_live = load_live_pose_bin(resolve_input_path(args.diff_live_bin))
        idx_c = np.asarray(live["frame_idx"], dtype=np.int64)
        idx_b = np.asarray(base_live["frame_idx"], dtype=np.int64)
        common_f, pos_c, pos_b = np.intersect1d(idx_c, idx_b, assume_unique=False, return_indices=True)
        diff_wins: list[dict[str, Any]] = []
        if common_f.size >= 2:
            t_cmp = np.asarray(ref["t_s"][common_f], dtype=np.float64)
            yd_cmp = np.asarray(ref["yaw_drift_deg"][common_f], dtype=np.float64)
            ec_mat = wrap_deg(np.asarray(live["applied_yaw_deg"][pos_c], dtype=np.float64) - yd_cmp)
            eb_mat = wrap_deg(np.asarray(base_live["applied_yaw_deg"][pos_b], dtype=np.float64) - yd_cmp)
            fresh_cmp = np.asarray(ref["fresh"][common_f], dtype=bool) if _ref_has(ref, "fresh") else np.ones((common_f.size, 9), dtype=bool)
            bad_g = np.asarray(ref["bad_global"][common_f], dtype=bool) if _ref_has(ref, "bad_global") else np.zeros(common_f.size, dtype=bool)
            if _ref_has(ref, "pause_tracking"):
                bad_g = bad_g | np.asarray(ref["pause_tracking"][common_f], dtype=bool)
            nat_conn = np.asarray(ref["native_connected"][common_f], dtype=bool) if _ref_has(ref, "native_connected") else np.ones((common_f.size, 3), dtype=bool)
            nat_age = np.asarray(ref["native_age_ms"][common_f], dtype=np.float64) if _ref_has(ref, "native_age_ms") else np.zeros((common_f.size, 3), dtype=np.float64)
            hmd_stale = (~nat_conn[:, 0]) | (nat_age[:, 0] > 50.0)
            tl = _load_timeline_safe(slime_path.name)
            artifact_exclude = _build_exclude_mask_safe(t_cmp, tl, n_slots=9)
            obs_y = np.asarray(ref["obs_yaw"][common_f], dtype=np.float64) if _ref_has(ref, "obs_yaw") else np.ones((common_f.size, 9), dtype=np.float64)
            sig_y = np.asarray(ref["sigma_yaw_deg"][common_f], dtype=np.float64) if _ref_has(ref, "sigma_yaw_deg") else np.zeros((common_f.size, 9), dtype=np.float64)
            slot_pres = np.asarray(ref["slot_present"], dtype=bool)
            is_6t_cmp = (layout == 6) or bool(ref.get("mode_6t", False))
            for k in range(9):
                if not slot_pres[k] or (is_6t_cmp and k in (1, 7, 8)):
                    continue
                sig_cap = 15.0 if k >= 7 else 12.0
                vm = (~bad_g) & (~hmd_stale) & fresh_cmp[:, k] & (~artifact_exclude[:, k]) & (obs_y[:, k] > 0.0) & (sig_y[:, k] <= sig_cap)
                diff_wins.extend(
                    diff_continuous_time_series(
                        t_cmp, ec_mat[:, k], eb_mat[:, k], vm, slot_idx=k, timeline=tl,
                    )
                )
        diff_wins.sort(key=lambda w: (-float(w["dur_s"]), -float(w["peak_delta_deg"])))
        res["live_diff_windows"] = diff_wins
        print()
        print(f"[ContinuousTimeSeriesDiff] vs {Path(args.diff_live_bin).name}: {len(diff_wins)} sustained worsening windows")
        for w in diff_wins[:20]:
            print(
                f"  ! {w['slot']:5s} [{w['t0_s']:7.1f}..{w['t1_s']:7.1f}s] dur={w['dur_s']:5.1f}s "
                f"mean_d={w['mean_delta_deg']:+5.2f}deg peak_d={w['peak_delta_deg']:+5.2f}deg "
                f"[{w['classification']}] {','.join(w['triggers'])}"
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="ascii")
        print(f"\nSaved scorecard JSON: {args.json_out}")


if __name__ == "__main__":
    main()
