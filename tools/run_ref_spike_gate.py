"""Permanent Full-Corpus Continuous Live-vs-Reference & KPI Diff Gate (Library + CLI).

Pre-caches and verifies versioned `.ref.npz` 18-bone offline References via
`tools/offline_pose_reconstructor.py` (skipping matching `ref_algo_hash` entries),
then runs native-cadence (`stride=1`) continuous frame-by-frame live-vs-reference
comparison (`tools/compare_live_vs_reference.py`) plus unmasked 100%-frame invariant
checks (NaNs, bone stretch, sudden rotation flips, lockups, causal-walk yaw misses)
across all captures in `sessions_highrate/` or selected subsets, with built-in
cross-platform CPU/RAM/VRAM guardrails and frozen-baseline KPI diff gating.

Pure ASCII. Zero scratch-directory imports.

Usage examples:
  python tools/run_ref_spike_gate.py --cache-only
  python tools/run_ref_spike_gate.py --all --layout 9
  python tools/run_ref_spike_gate.py --recordings 044516 074153 --layout 9
  python tools/run_ref_spike_gate.py --all --freeze-baseline results/baselines/eval_baseline.json
  python tools/run_ref_spike_gate.py --all --diff-baseline results/baselines/eval_baseline.json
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
import ctypes
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import shutil
import subprocess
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
    ensure_runner_compiled,
    find_jdk_tools,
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

# Thresholds for whole-corpus safety gate invariants.
FLIP_ROT_STEP_THRESH_DEG = 25.0
FLIP_45_THRESH_DEG = 40.0
LOCKUP_MIN_DUR_S = 0.35
LOCKUP_LIVE_STEP_MAX_DEG = 0.05
LOCKUP_REF_MOVE_MIN_DEG = 10.0
STRETCH_GATE_MM = 0.001

_SLOT_TO_PRIMARY_BONE: dict[int, int] = {
    0: 5,   # HIP
    1: 4,   # WAIST
    2: 3,   # CHEST
    3: 6,   # L_THIGH
    4: 7,   # R_THIGH
    5: 8,   # L_SHIN
    6: 9,   # R_SHIN
    7: 12,  # L_UPPER_ARM
    8: 13,  # R_UPPER_ARM
}
_SLOT_NAME_TO_BONE_NAME: dict[str, str] = {
    "HIP": "HIP",
    "WAIST": "WAIST",
    "CHEST": "CHEST",
    "L_TH": "L_THIGH",
    "R_TH": "R_THIGH",
    "L_SH": "L_SHIN",
    "R_SH": "R_SHIN",
    "L_UA": "L_UPPER_ARM",
    "R_UA": "R_UPPER_ARM",
}

# Cross-platform resource guardrail defaults (active whenever --max-speed is not set).
RESERVE_RAM_GB = 6.0
RESERVE_VRAM_GB = 6.0
DEFAULT_PER_WORKER_RAM_GB = {
    "cache": 5.0,
    "scan": 8.0,
}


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


def _probe_system_ram_gb() -> tuple[float | None, float | None]:
    """Return (avail_ram_gb, total_ram_gb) using Win32 ctypes or Linux /proc/meminfo."""
    if os.name == "nt":
        try:
            mem = _MemoryStatusEx()
            mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                gb = 1024.0 ** 3
                return float(mem.ullAvailPhys) / gb, float(mem.ullTotalPhys) / gb
        except Exception:
            return None, None
        return None, None

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals_kb: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                vals_kb[parts[0].rstrip(":")] = int(parts[1])
        avail_kb = vals_kb.get("MemAvailable")
        if avail_kb is None and "MemFree" in vals_kb:
            avail_kb = (
                vals_kb.get("MemFree", 0)
                + vals_kb.get("Buffers", 0)
                + vals_kb.get("Cached", 0)
            )
        total_kb = vals_kb.get("MemTotal")
        if avail_kb is not None and total_kb is not None:
            kb_per_gb = 1024.0 ** 2
            return float(avail_kb) / kb_per_gb, float(total_kb) / kb_per_gb
    return None, None


def _probe_gpu_vram_gb() -> tuple[float | None, float | None, bool]:
    """Return (avail_vram_gb, total_vram_gb, nvidia_smi_found) if nvidia-smi reports numeric VRAM."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None, None, False
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None, None, True
        best_free_mib: float | None = None
        best_total_mib: float | None = None
        for line in proc.stdout.splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) < 2:
                continue
            try:
                free_mib = float(cols[0])
                total_mib = float(cols[1])
            except ValueError:
                # Unified-memory systems (e.g. DGX Spark) may report [N/A].
                continue
            if best_free_mib is None or free_mib > best_free_mib:
                best_free_mib = free_mib
                best_total_mib = total_mib
        if best_free_mib is not None and best_total_mib is not None:
            return best_free_mib / 1024.0, best_total_mib / 1024.0, True
    except Exception:
        return None, None, True
    return None, None, True


def get_system_resources() -> dict[str, Any]:
    """Inspect host CPU count, available RAM, and GPU VRAM with zero third-party deps."""
    logical_cpus = os.cpu_count() or 1
    effective_cpus = logical_cpus
    if os.name != "nt" and hasattr(os, "sched_getaffinity"):
        try:
            aff = os.sched_getaffinity(0)
            if aff:
                effective_cpus = len(aff)
        except Exception:
            pass
    avail_ram_gb, total_ram_gb = _probe_system_ram_gb()
    avail_vram_gb, total_vram_gb, nvidia_smi_found = _probe_gpu_vram_gb()
    return {
        "os_name": os.name,
        "logical_cpus": int(logical_cpus),
        "effective_cpus": int(effective_cpus),
        "avail_ram_gb": avail_ram_gb,
        "total_ram_gb": total_ram_gb,
        "avail_vram_gb": avail_vram_gb,
        "total_vram_gb": total_vram_gb,
        "nvidia_smi_found": nvidia_smi_found,
    }


def _estimate_worker_peak_ram_gb(phase: str, bin_mb: float) -> float:
    """Estimate single-worker peak RSS (GB) from `.slimebin` size and gate phase."""
    if phase == "cache":
        return max(1.5, min(8.0, 1.0 + 0.008 * max(0.0, bin_mb)))
    return max(2.0, min(12.5, 1.2 + 0.013 * max(0.0, bin_mb)))


def compute_safe_worker_cap(
    requested: int | None = None,
    n_tasks: int = 1,
    phase: str = "scan",
    max_speed: bool = False,
    per_worker_ram_gb: float | None = None,
    per_worker_vram_gb: float = 0.0,
    bin_sizes_mb: list[float] | None = None,
    reserve_ram_gb: float = RESERVE_RAM_GB,
    reserve_vram_gb: float = RESERVE_VRAM_GB,
    resources: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Compute safe parallel worker count respecting CPU, RAM, and GPU VRAM headroom.

    When `max_speed` is False (default):
      - CPU: leaves >= 2 physical cores free (`max(1, cpus - 4)` on Windows SMT,
        `max(1, cpus - 2)` on Linux/Spark).
      - RAM: reserves >= 6.0 GB free (`usable_ram_gb = max(0.0, avail_ram_gb - 6.0)`)
        and caps workers from per-worker peak RAM estimates.
      - VRAM: if `nvidia-smi` reports numeric free VRAM, reserves >= 6.0 GB free
        (`usable_vram_gb = max(0.0, avail_vram_gb - 6.0)`) and caps to 1 worker
        when active GPU workloads leave < 6.0 GB free VRAM (or by `per_worker_vram_gb`).

    When `max_speed` is True:
      - Uses full logical cores on Windows or `max(1, cpus - 1)` on Linux/Spark,
        bypassing the 6.0 GB RAM/VRAM headroom throttle.
    """
    res = resources if resources is not None else get_system_resources()
    os_name = str(res.get("os_name", os.name))
    logical_cpus = max(1, int(res.get("logical_cpus") or 1))
    effective_cpus = max(1, int(res.get("effective_cpus") or logical_cpus))
    n_tasks_eff = max(1, int(n_tasks))

    if max_speed:
        cpu_cap = logical_cpus if os_name == "nt" else max(1, effective_cpus - 1)
    else:
        cpu_cap = max(1, effective_cpus - 4) if os_name == "nt" else max(1, effective_cpus - 2)

    target = cpu_cap if requested is None else max(1, int(requested))
    workers = min(target, cpu_cap, n_tasks_eff)

    avail_ram_gb = res.get("avail_ram_gb")
    total_ram_gb = res.get("total_ram_gb")
    avail_vram_gb = res.get("avail_vram_gb")
    total_vram_gb = res.get("total_vram_gb")

    usable_ram_gb: float | None = None
    ram_cap: int | None = None
    usable_vram_gb: float | None = None
    vram_cap: int | None = None

    default_est_gb = DEFAULT_PER_WORKER_RAM_GB.get(phase, 8.0)
    est_ram_per_worker = float(per_worker_ram_gb) if per_worker_ram_gb is not None else default_est_gb

    if not max_speed:
        if avail_ram_gb is not None:
            usable_ram_gb = max(0.0, float(avail_ram_gb) - float(reserve_ram_gb))
            if per_worker_ram_gb is None and bin_sizes_mb:
                top_sizes = sorted((float(x) for x in bin_sizes_mb), reverse=True)
                best_w = 1
                for cand_w in range(workers, 0, -1):
                    active_sizes = top_sizes[: min(cand_w, len(top_sizes))]
                    peak_sum = sum(_estimate_worker_peak_ram_gb(phase, mb) for mb in active_sizes)
                    if peak_sum <= usable_ram_gb:
                        best_w = cand_w
                        break
                ram_cap = best_w
                est_ram_per_worker = round(
                    sum(_estimate_worker_peak_ram_gb(phase, mb) for mb in top_sizes[:best_w])
                    / max(1, min(best_w, len(top_sizes))),
                    2,
                )
            else:
                ram_cap = max(1, int(usable_ram_gb // max(0.25, est_ram_per_worker)))
            workers = min(workers, ram_cap)

        if avail_vram_gb is not None:
            usable_vram_gb = max(0.0, float(avail_vram_gb) - float(reserve_vram_gb))
            if per_worker_vram_gb > 0.0:
                vram_cap = max(1, int(usable_vram_gb // float(per_worker_vram_gb)))
            elif float(avail_vram_gb) < float(reserve_vram_gb):
                # Protect interactive GPU workloads/games when < 6 GB VRAM remains free.
                vram_cap = 1
            else:
                vram_cap = cpu_cap
            workers = min(workers, vram_cap)

    workers = max(1, min(workers, n_tasks_eff))
    info = {
        "os_name": os_name,
        "logical_cpus": logical_cpus,
        "effective_cpus": effective_cpus,
        "cpu_cap": cpu_cap,
        "requested": requested,
        "max_speed": bool(max_speed),
        "avail_ram_gb": None if avail_ram_gb is None else round(float(avail_ram_gb), 2),
        "total_ram_gb": None if total_ram_gb is None else round(float(total_ram_gb), 2),
        "usable_ram_gb": None if usable_ram_gb is None else round(float(usable_ram_gb), 2),
        "est_ram_per_worker_gb": round(est_ram_per_worker, 2),
        "ram_cap": ram_cap,
        "avail_vram_gb": None if avail_vram_gb is None else round(float(avail_vram_gb), 2),
        "total_vram_gb": None if total_vram_gb is None else round(float(total_vram_gb), 2),
        "usable_vram_gb": None if usable_vram_gb is None else round(float(usable_vram_gb), 2),
        "vram_cap": vram_cap,
        "workers": workers,
    }
    return workers, info


def discover_curated_recordings(
    sessions_dir: Path,
    events_path: Path,
    quick: bool = False,
    patterns: list[str] | None = None,
    include_uncurated: bool = True,
) -> tuple[list[Path], str]:
    """Resolve target `.slimebin` paths across `sessions_highrate/` on Windows and Spark.

    - `--recordings <ids>`: accepts space- or comma-separated IDs/substrings/filenames.
    - `--quick`: resolves `QUICK_TAGS` flagship recordings.
    - `--all` (default, `include_uncurated=True`): auto-discovers all `rec_*.slimebin`
      files in `sessions_dir` (including uncurated captures such as `044516` and `074153`).
    - `--curated-only` (`include_uncurated=False`): filters to `events.csv` entries.
    """
    all_bins = sorted(sessions_dir.glob("rec_*.slimebin"), key=lambda p: p.name)
    if not all_bins:
        raise FileNotFoundError(f"No rec_*.slimebin captures found in {sessions_dir}")

    if patterns:
        tokens = [
            tok.strip()
            for raw in patterns
            for tok in str(raw).split(",")
            if tok.strip()
        ]
        selected: list[Path] = []
        for pat in tokens:
            pat_path = Path(pat)
            if pat_path.is_file() and pat_path.suffix == ".slimebin":
                matches = [pat_path]
            else:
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
        return all_bins, "all_sessions"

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
        if k not in data or data[k] is None:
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
    force_causal_yaw: bool = False,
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

    core_mask = (t_s >= t0_s) & (t_s <= t1_s)
    if not np.any(core_mask):
        idx_c = int(np.searchsorted(t_s, 0.5 * (t0_s + t1_s)))
        idx_c = max(0, min(len(t_s) - 1, idx_c))
        core_mask = np.zeros(len(t_s), dtype=bool)
        core_mask[idx_c] = True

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

    slot_present = ref.get("slot_present", [True] * 9)
    present_imu_slots = [k for k in imu_slots if 0 <= k < len(slot_present) and bool(slot_present[k])]

    is_up_arr = np.asarray(ref["is_upright_obs"], dtype=bool)
    obs_yaw_arr = np.asarray(ref["obs_yaw"], dtype=np.float64)
    obs_pose_arr = np.asarray(ref["obs_pose"], dtype=np.float64)
    sig_yaw_arr = np.asarray(ref["sigma_yaw_deg"], dtype=np.float64) if "sigma_yaw_deg" in ref else None
    dt_arr = (
        np.asarray(ref["dt"], dtype=np.float64)
        if "dt" in ref
        else np.full(len(t_s), 0.00625, dtype=np.float64)
    )

    # Genuine causal observable walk window W_yaw^causal check:
    # upright & ~bad_global & obs_yaw >= 0.70 & sigma_yaw <= 6.0 deg on the driving IMU slot(s).
    w_yaw_causal_frac = 0.0
    w_yaw_causal_dur_s = 0.0
    is_w_yaw_causal = bool(force_causal_yaw)
    if present_imu_slots:
        obs_y_core = np.min(obs_yaw_arr[core_mask][:, present_imu_slots], axis=1)
        if sig_yaw_arr is not None:
            sig_ok_core = np.max(sig_yaw_arr[core_mask][:, present_imu_slots], axis=1) <= 6.0
        else:
            sig_ok_core = np.ones(int(np.sum(core_mask)), dtype=bool)
        causal_core = is_up_arr[core_mask] & (~bad_global[core_mask]) & (obs_y_core >= 0.70) & sig_ok_core
        w_yaw_causal_frac = float(np.mean(causal_core))
        w_yaw_causal_dur_s = float(np.sum(dt_arr[core_mask][causal_core]))
        is_w_yaw_causal = bool(force_causal_yaw or w_yaw_causal_frac >= 0.50 or w_yaw_causal_dur_s >= 2.0)

    is_causal_yaw = (channel == "YAW_DEG") and is_w_yaw_causal

    # On W_yaw^causal, strictly use unpadded core_mask and own driving slot(s) (zero +-0.5s / ancestor leaks).
    eval_mask = core_mask if is_causal_yaw else w_mask
    eval_slots = present_imu_slots if is_causal_yaw else [
        k for k in chain_slots if 0 <= k < len(slot_present) and bool(slot_present[k])
    ]

    w_idx = np.where(w_mask)[0]
    i0, i1 = max(1, int(w_idx[0])), min(len(t_s) - 1, int(w_idx[-1]))
    core_idx = np.where(core_mask)[0]
    ci0, ci1 = int(core_idx[0]), int(core_idx[-1])

    if is_causal_yaw:
        if ci1 > ci0:
            rc_jump = bool(np.any(rc[ci0 + 1:ci1 + 1] != rc[ci0:ci1]))
            dp_hmd = np.linalg.norm(native_pos[ci0 + 1:ci1 + 1, 0] - native_pos[ci0:ci1, 0], axis=-1)
            dq_hmd = geodesic_deg(native_rot[ci0 + 1:ci1 + 1], native_rot[ci0:ci1])
        else:
            rc_jump = False
            dp_hmd = np.zeros(0, dtype=np.float64)
            dq_hmd = np.zeros(0, dtype=np.float64)
    else:
        rc_jump = bool(np.any(rc[i0:i1 + 1] != rc[i0 - 1:i1]))
        dp_hmd = np.linalg.norm(native_pos[i0:i1 + 1, 0] - native_pos[i0 - 1:i1, 0], axis=-1)
        dq_hmd = geodesic_deg(native_rot[i0:i1 + 1], native_rot[i0 - 1:i1])

    hmd_bad_frac = float(np.mean(bad_global[eval_mask]))
    max_hmd_dp_cm = float(np.max(dp_hmd) * 100.0) if dp_hmd.size else 0.0
    max_hmd_dq_deg = float(np.max(dq_hmd)) if dq_hmd.size else 0.0

    stale_max_ms = 0.0
    stale_frac = 0.0
    raw_imu_max_step_deg = 0.0
    conn_drop = False
    imu_raw_rot = ref.get("imu_raw_rot")
    imu_conn = ref.get("imu_connected")
    step_lo = ci0 if is_causal_yaw else max(0, i0 - 1)
    step_hi = ci1 if is_causal_yaw else i1
    for k in eval_slots:
        stale_max_ms = max(stale_max_ms, float(np.max(age_ms[eval_mask, k])))
        stale_frac = max(stale_frac, float(np.mean(~fresh[eval_mask, k])))
        if imu_conn is not None and not np.all(imu_conn[eval_mask, k]):
            conn_drop = True
        if imu_raw_rot is not None and step_hi > step_lo:
            rk = q_to_mat(np.asarray(imu_raw_rot[step_lo:step_hi + 1, k], dtype=np.float64))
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

    dcs_min_w = float(np.min(ref["dcs_w"][w_mask][:, present_imu_slots])) if present_imu_slots else 1.0
    dcs_med_core = float(np.median(ref["dcs_w"][core_mask][:, present_imu_slots])) if present_imu_slots else 1.0
    obs_pose_min = float(np.min(obs_pose_arr[w_mask][:, present_imu_slots])) if present_imu_slots else 1.0
    obs_yaw_min = float(np.min(obs_yaw_arr[w_mask][:, present_imu_slots])) if present_imu_slots else 1.0
    obs_yaw_med_core = float(np.median(obs_yaw_arr[core_mask][:, present_imu_slots])) if present_imu_slots else 1.0
    non_up_frac = float(np.mean(~is_up_arr[core_mask]))

    # Hand tracking freeze/jump for lower arms
    hand_glitch = False
    if bone_name in ("L_LOWER_ARM", "R_LOWER_ARM", "L_UA->L_LA", "R_UA->R_LA"):
        nat_idx = 1 if "L_" in bone_name else 2
        if np.any(native_conn[eval_mask, nat_idx]) and step_hi > step_lo:
            dh = np.linalg.norm(native_pos[step_lo + 1:step_hi + 1, nat_idx] - native_pos[step_lo:step_hi, nat_idx], axis=-1)
            if dh.size and float(np.max(dh)) > 0.08:
                hand_glitch = True
            if np.sum(dh < 1e-7) > 15:
                hand_glitch = True

    if is_causal_yaw:
        # On W_yaw^causal, never excuse via unslotted +-2.0 s strap_shift or cross-slot +-2.0 s slip_near.
        strap_shift = False
        slip_near = any(
            ("tracker_idx" in ev and int(ev["tracker_idx"]) in present_imu_slots)
            and (t0_s <= float(ev.get("t_global_s", ev.get("t_s", -999.0))) <= t1_s)
            and abs(float(ev.get("delta_fb_deg", 12.0))) >= 4.5
            for ev in ref.get("slip_events", [])
        )
        ov_evs = [
            f"{ev['event_id']}:{ev['category']}"
            for ev in events
            if ev["start_s"] <= t1_s and ev["end_s"] >= t0_s
        ]
    else:
        strap_shift = any(
            (ev["t_s"] >= t0_s - 2.0) and (ev["t_s"] <= t1_s + 2.0)
            for ev in ref.get("strap_shift_events", [])
        )
        slip_near = any(
            (float(ev.get("t_global_s", ev.get("t_s", -999.0))) >= t0_s - 2.0)
            and (float(ev.get("t_global_s", ev.get("t_s", -999.0))) <= t1_s + 2.0)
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
    diagnostics: list[str] = []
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

    if channel == "YAW_DEG":
        # On YAW_DEG, evaluate soft posture/SNR only from core interval (no boundary padding leaks)
        # and never excuse genuine causal observable walk windows (W_yaw^causal).
        if not is_w_yaw_causal:
            if dcs_med_core < 0.85:
                soft_reasons.append(f"soft_tissue_dcs(med={dcs_med_core:.2f})")
            if non_up_frac > 0.25:
                soft_reasons.append(f"non_upright({non_up_frac*100:.0f}%)")
            if obs_yaw_med_core < 0.50:
                soft_reasons.append("low_obs_snr")
    else:
        if dcs_min_w < 0.85:
            soft_reasons.append(f"soft_tissue_dcs(w={dcs_min_w:.2f})")
        if non_up_frac > 0.25:
            soft_reasons.append(f"non_upright({non_up_frac*100:.0f}%)")
        if obs_yaw_min < 0.5 or obs_pose_min < 0.5:
            soft_reasons.append("low_obs_snr")
    if unmounted_rc0 and "unmounted_rc0" not in hard_reasons:
        soft_reasons.append("unmounted_rc0")

    # Note live AH state around core window (stride-safe indexing via live["frame_idx"]).
    ah_codes_all = np.asarray(live["ah_state_code"], dtype=np.int32)
    l_idx = np.asarray(live["frame_idx"], dtype=np.int64)
    l_core_mask = (t_s[l_idx] >= t0_s) & (t_s[l_idx] <= t1_s)
    if not np.any(l_core_mask):
        l_core_mask = (t_s[l_idx] >= t0_s - 0.50) & (t_s[l_idx] <= t1_s + 0.50)
    ah_codes = ah_codes_all[l_core_mask] if np.any(l_core_mask) else np.asarray([], dtype=np.int32)
    ah_paused = int(np.sum(ah_codes == 3)) > 0

    # Retain gyro_drift_vs_noncausal_ref ONLY inside UNOBSERVABLE / BRIDGED-only spans
    # (never on genuine causal observable walk windows W_yaw^causal).
    if channel == "YAW_DEG" and not is_w_yaw_causal and present_imu_slots:
        if np.max(np.abs(ref["yaw_drift_deg"][core_mask][:, present_imu_slots])) >= 3.0:
            soft_reasons.append("gyro_drift_vs_noncausal_ref")
    if bone_name == "WAIST" and ref["mode_6t"]:
        soft_reasons.append("6T_virtual_waist_spline")
    if ah_paused:
        if channel == "YAW_DEG" and is_w_yaw_causal:
            diagnostics.append("ah_paused_during_causal_walk")
        else:
            soft_reasons.append("ah_paused_posture")

    reasons = hard_reasons + soft_reasons
    # Strict rule: FLIP / LOCKUP / SPIKE and causal-walk YAW_DEG require a real hard input/hardware/reset cause;
    # non-causal/unobservable YAW/TILT/POS/LOCAL spans can reflect offline lookahead vs causal posture.
    if channel in ("FLIP", "LOCKUP", "SPIKE"):
        has_artifact_cause = bool(hard_reasons)
    elif channel == "YAW_DEG" and is_w_yaw_causal:
        has_artifact_cause = bool(hard_reasons)
    else:
        has_artifact_cause = bool(reasons)

    return {
        "has_known_cause": has_artifact_cause,
        "reasons": reasons,
        "hard_reasons": hard_reasons,
        "soft_reasons": soft_reasons,
        "diagnostics": diagnostics,
        "is_w_yaw_causal": is_w_yaw_causal,
        "w_yaw_causal_frac": round(w_yaw_causal_frac, 3),
        "w_yaw_causal_dur_s": round(w_yaw_causal_dur_s, 2),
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

    def _signed_yaw_stats(yaw_deg_arr: np.ndarray, mask_2d: np.ndarray) -> dict[str, Any]:
        if not np.any(mask_2d):
            return {
                "mu": 0.0,
                "abs_mu": 0.0,
                "sigma": 0.0,
                "p95": 0.0,
                "max": 0.0,
                "worst_slot_abs_mu": 0.0,
                "worst_slot_sigma": 0.0,
                "worst_slot_p95": 0.0,
                "worst_slot_max": 0.0,
                "n_samples": 0,
            }
        v = yaw_deg_arr[mask_2d]
        mu = float(np.mean(v))
        worst_abs_mu = abs(mu)
        worst_sig = float(np.std(v))
        worst_p95 = float(np.percentile(np.abs(v), 95))
        worst_max = float(np.max(np.abs(v)))
        for bi_col in range(mask_2d.shape[1]):
            m_col = mask_2d[:, bi_col]
            if not np.any(m_col):
                continue
            vc = yaw_deg_arr[m_col, bi_col]
            worst_abs_mu = max(worst_abs_mu, abs(float(np.mean(vc))))
            worst_sig = max(worst_sig, float(np.std(vc)))
            worst_p95 = max(worst_p95, float(np.percentile(np.abs(vc), 95)))
            worst_max = max(worst_max, float(np.max(np.abs(vc))))
        return {
            "mu": round(mu, 4),
            "abs_mu": round(abs(mu), 4),
            "sigma": round(float(np.std(v)), 4),
            "p95": round(float(np.percentile(np.abs(v), 95)), 4),
            "max": round(float(np.max(np.abs(v))), 4),
            "worst_slot_abs_mu": round(worst_abs_mu, 4),
            "worst_slot_sigma": round(worst_sig, 4),
            "worst_slot_p95": round(worst_p95, 4),
            "worst_slot_max": round(worst_max, 4),
            "n_samples": int(v.size),
        }

    # Signed KPI-1 yaw residuals over W_yaw^causal and all-upright using primary bone per active IMU slot
    yaw_diff_deg = yaw_diff_rad * RAD2DEG
    n_ref = int(ref.get("n_frames", len(ref["t_s"])))
    is_6t = (layout == 6) or bool(ref.get("mode_6t", False))
    is_up_idx = np.asarray(ref["is_upright_obs"], dtype=bool)[idx]
    obs_y_slot = np.asarray(ref["obs_yaw"], dtype=np.float64)[idx]
    sig_y_slot = (
        np.asarray(ref["sigma_yaw_deg"], dtype=np.float64)[idx]
        if "sigma_yaw_deg" in ref and ref["sigma_yaw_deg"] is not None
        else np.zeros((n, 9), dtype=np.float64)
    )
    pause_tracking = (
        np.asarray(ref["pause_tracking"], dtype=bool)[idx]
        if "pause_tracking" in ref and ref["pause_tracking"] is not None
        else np.zeros(n, dtype=bool)
    )
    if (
        "native_connected" in ref
        and "native_age_ms" in ref
        and ref["native_connected"] is not None
        and ref["native_age_ms"] is not None
    ):
        nat_conn = np.asarray(ref["native_connected"], dtype=bool)[idx]
        nat_age = np.asarray(ref["native_age_ms"], dtype=np.float64)[idx]
        hmd_stale = (~nat_conn[:, 0]) | (nat_age[:, 0] > 50.0)
    else:
        hmd_stale = np.zeros(n, dtype=bool)
    bad_global_eff = bad_global | pause_tracking | hmd_stale

    seg_bounds = ref.get("segment_boundaries") or []
    if seg_bounds:
        aligned_full = np.zeros(n_ref, dtype=bool)
        for sb in seg_bounds:
            s0 = max(0, int(sb.get("s0", 0)))
            s1 = min(n_ref, int(sb.get("s1", n_ref)))
            msrc = str(sb.get("mount_src", ""))
            if msrc.startswith(("explicit_", "post_mount_", "native_prior_")):
                aligned_full[s0:s1] = True
        frame_aligned = aligned_full[idx]
    else:
        frame_aligned = np.ones(n, dtype=bool)

    if "unobservable_mask" in ref and ref["unobservable_mask"] is not None:
        um_raw = np.asarray(ref["unobservable_mask"], dtype=bool)[idx]
        if um_raw.ndim == 1:
            unobs_slot = um_raw[:, None] | bad_global_eff[:, None] | (~fresh)
        else:
            unobs_slot = um_raw | bad_global_eff[:, None] | (~fresh)
    else:
        is_sit = (
            np.asarray(ref["is_sit_chair"], dtype=bool)[idx]
            if "is_sit_chair" in ref and ref["is_sit_chair"] is not None
            else np.zeros(n, dtype=bool)
        )
        is_kneel = (
            np.asarray(ref["is_kneel"], dtype=bool)[idx]
            if "is_kneel" in ref and ref["is_kneel"] is not None
            else np.zeros(n, dtype=bool)
        )
        is_lying = (
            np.asarray(ref["is_lying"], dtype=bool)[idx]
            if "is_lying" in ref and ref["is_lying"] is not None
            else np.zeros(n, dtype=bool)
        )
        if "propped_lying_mask" in ref and ref["propped_lying_mask"] is not None:
            is_lying = is_lying | np.asarray(ref["propped_lying_mask"], dtype=bool)[idx]
        unobs_slot = (is_sit | is_kneel | is_lying | bad_global_eff)[:, None] | (~fresh) | (obs_y_slot < 0.25)

    slot_present = ref.get("slot_present", [True] * 9)
    primary_bones: list[tuple[int, int]] = []
    for k in range(9):
        if is_6t and k in (1, 7, 8):
            continue
        if k < len(slot_present) and bool(slot_present[k]):
            bi_k = _SLOT_TO_PRIMARY_BONE.get(k, -1)
            if bi_k >= 0:
                primary_bones.append((k, bi_k))

    if n > 0 and primary_bones:
        yaw_slot_mat = np.column_stack([yaw_diff_deg[:, bi_k] for _, bi_k in primary_bones])
        up_base = frame_aligned & is_up_idx & (~bad_global_eff)
        w_causal_mat = np.column_stack([
            up_base & (~unobs_slot[:, k]) & fresh[:, k] & (obs_y_slot[:, k] >= 0.70) & (sig_y_slot[:, k] <= 6.0)
            for k, _ in primary_bones
        ])
        w_upright_mat = np.column_stack([
            up_base & fresh[:, k] & (sig_y_slot[:, k] <= 12.0)
            for k, _ in primary_bones
        ])
        e_yaw_causal = _signed_yaw_stats(yaw_slot_mat, w_causal_mat)
        e_yaw_upright = _signed_yaw_stats(yaw_slot_mat, w_upright_mat)
    else:
        e_yaw_causal = _signed_yaw_stats(np.zeros((0, 0)), np.zeros((0, 0), dtype=bool))
        e_yaw_upright = _signed_yaw_stats(np.zeros((0, 0)), np.zeros((0, 0), dtype=bool))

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
                        and (ctx["unmounted_rc0"] or "safety_hmd_table" in ev_str)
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
        "e_yaw_causal": e_yaw_causal,
        "e_yaw_upright": e_yaw_upright,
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
    if events_path is not None and not events_path.is_file():
        events_path = None

    t0 = time.perf_counter()
    ref = load_or_build_reference(bin_path, cache_dir=cache_dir, force_rebuild=False, verbose=False)

    tmp_parent = DEFAULT_CACHE_DIR.parent if os.name != "nt" else None
    if tmp_parent is not None:
        tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="slime_spike_gate_", dir=tmp_parent) as tmpdir:
        tmp_bin = Path(tmpdir) / f"{bin_path.stem}_{layout}t.slimepose"
        live = run_live_jar_replay(bin_path, tmp_bin, layout=layout, stride=stride, jar_path=jar_path)

    events = _load_events_for_recording(events_path, ref["rec_id"])
    # Request all anomaly windows so YAW_DEG / SPIKE scans are never silently truncated past top_k = 100.
    res = compare_live_and_reference(ref, live, events=events, top_k=max(top_k, 100000))
    inv = scan_whole_frame_invariants(ref, live, events=events)

    # Annotate all anomaly windows with forensic cause classification, then keep top_k for display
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

    raw_kpis = res.get("kpis") if isinstance(res.get("kpis"), dict) else None
    yaw_walk = (raw_kpis or {}).get("pillar_b", {}).get("yaw_walk", {})
    missed_walk_wins = yaw_walk.get("missed_windows") or []
    unexplained_walk_misses: list[dict[str, Any]] = []
    for mw in missed_walk_wins:
        slot_s = str(mw.get("slot", ""))
        bname = _SLOT_NAME_TO_BONE_NAME.get(slot_s, slot_s)
        t0_m = float(mw.get("t0_s", 0.0))
        t1_m = float(mw.get("t1_s", 0.0))
        ctx = _classify_interval_cause(
            t0_m,
            t1_m,
            bname,
            "YAW_DEG",
            ref,
            live,
            events,
            force_causal_yaw=True,
        )
        if not ctx["has_known_cause"]:
            unexplained_walk_misses.append({
                "slot": slot_s,
                "bone": bname,
                "channel": "YAW_WALK_MISS",
                "t0_s": t0_m,
                "t1_s": t1_m,
                "dur_s": float(mw.get("dur_s", max(0.0, t1_m - t0_m))),
                "forensic": ctx,
            })

    extra_walk_misses = max(
        0,
        (int(yaw_walk.get("n_windows", 0)) - int(yaw_walk.get("n_locked", 0))) - len(missed_walk_wins),
    )

    def _overlaps_walk_miss(w: dict[str, Any]) -> bool:
        wb = str(w.get("bone", ""))
        wt0, wt1 = float(w.get("t0_s", 0.0)), float(w.get("t1_s", 0.0))
        return any(
            m["bone"] == wb and (wt0 <= m["t1_s"] and wt1 >= m["t0_s"])
            for m in unexplained_walk_misses
        )

    unexplained_cusum_causal_yaw = [
        w
        for w in annotated_all
        if w["channel"] == "YAW_DEG"
        and w["forensic"].get("is_w_yaw_causal", False)
        and not w["forensic"]["has_known_cause"]
        and not _overlaps_walk_miss(w)
    ]
    unexplained_causal_yaw = unexplained_walk_misses + unexplained_cusum_causal_yaw
    n_unexplained_causal_yaw = len(unexplained_causal_yaw) + extra_walk_misses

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
        "e_yaw_causal": inv["e_yaw_causal"],
        "e_yaw_upright": inv["e_yaw_upright"],
        "worst_obs_bone": inv["worst_obs_bone"],
        "n_anom_windows": int(res["total_anomaly_windows"]),
        "top1_ranked": top1_ranked,
        "top1_spike": top1_spike,
        "n_unexplained_spike_windows": len(unexplained_spikes),
        "unexplained_spike_windows": unexplained_spikes[:5],
        "n_unexplained_causal_yaw_windows": n_unexplained_causal_yaw,
        "unexplained_causal_yaw_windows": unexplained_causal_yaw[:5],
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
    if raw_kpis is not None:
        out["raw_kpis"] = raw_kpis
    out["kpis"] = extract_recording_kpis(out, raw_kpis)
    del ref, live, res
    gc.collect()
    return out


KPI_SPECS: dict[str, dict[str, Any]] = {
    # KPI-1: Heading Yaw Error (deg)
    "kpi1_e_yaw_causal_mu_deg": {"kpi": "KPI-1", "label": "E_yaw(causal) |mu|", "unit": "deg", "direction": "abs_lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max_abs"},
    "kpi1_e_yaw_causal_sigma_deg": {"kpi": "KPI-1", "label": "E_yaw(causal) sigma", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi1_e_yaw_causal_p95_deg": {"kpi": "KPI-1", "label": "E_yaw(causal) p95", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    "kpi1_e_yaw_causal_max_deg": {"kpi": "KPI-1", "label": "E_yaw(causal) max", "unit": "deg", "direction": "lower", "reg_tol": 3.0, "imp_tol": 0.50, "agg": "max"},
    "kpi1_e_yaw_upright_mu_deg": {"kpi": "KPI-1", "label": "E_yaw(upright) |mu|", "unit": "deg", "direction": "abs_lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max_abs"},
    "kpi1_e_yaw_upright_sigma_deg": {"kpi": "KPI-1", "label": "E_yaw(upright) sigma", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi1_e_yaw_upright_p95_deg": {"kpi": "KPI-1", "label": "E_yaw(upright) p95", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    "kpi1_e_yaw_upright_max_deg": {"kpi": "KPI-1", "label": "E_yaw(upright) max", "unit": "deg", "direction": "lower", "reg_tol": 3.0, "imp_tol": 0.50, "agg": "max"},
    "kpi1_e_yaw_high_omega_mu_deg": {"kpi": "KPI-1", "label": "E_yaw(highOmega) |mu|", "unit": "deg", "direction": "abs_lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max_abs"},
    "kpi1_e_yaw_high_omega_sigma_deg": {"kpi": "KPI-1", "label": "E_yaw(highOmega) sigma", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi1_e_yaw_high_omega_p95_deg": {"kpi": "KPI-1", "label": "E_yaw(highOmega) p95", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    "kpi1_e_yaw_high_omega_max_deg": {"kpi": "KPI-1", "label": "E_yaw(highOmega) max", "unit": "deg", "direction": "lower", "reg_tol": 3.0, "imp_tol": 0.50, "agg": "max"},
    "kpi1_e_yaw_high_omega_chest_mu_deg": {"kpi": "KPI-1", "label": "E_yaw(highOmega CH) |mu|", "unit": "deg", "direction": "abs_lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max_abs"},
    "kpi1_e_yaw_high_omega_chest_sigma_deg": {"kpi": "KPI-1", "label": "E_yaw(highOmega CH) sigma", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi1_e_yaw_high_omega_chest_p95_deg": {"kpi": "KPI-1", "label": "E_yaw(highOmega CH) p95", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    "kpi1_e_yaw_high_omega_chest_max_deg": {"kpi": "KPI-1", "label": "E_yaw(highOmega CH) max", "unit": "deg", "direction": "lower", "reg_tol": 3.0, "imp_tol": 0.50, "agg": "max"},
    "kpi1_reset_delta_psi_mu_deg": {"kpi": "KPI-1", "label": "Reset delta_psi |mu|", "unit": "deg", "direction": "abs_lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max_abs"},
    "kpi1_reset_delta_psi_sigma_deg": {"kpi": "KPI-1", "label": "Reset delta_psi sigma", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi1_reset_delta_psi_p95_deg": {"kpi": "KPI-1", "label": "Reset delta_psi p95", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi1_reset_delta_psi_max_deg": {"kpi": "KPI-1", "label": "Reset delta_psi max", "unit": "deg", "direction": "lower", "reg_tol": 2.0, "imp_tol": 0.50, "agg": "max"},
    "kpi1_obs_yaw_mean_deg": {"kpi": "KPI-1", "label": "ObsY orient mean", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "mean"},
    "kpi1_obs_yaw_p95_deg": {"kpi": "KPI-1", "label": "ObsY orient p95", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "mean"},
    "kpi1_obs_yaw_max_deg": {"kpi": "KPI-1", "label": "ObsY orient max", "unit": "deg", "direction": "lower", "reg_tol": 3.0, "imp_tol": 0.50, "agg": "max"},
    # KPI-2: Hold Drift-Rate Error (dpm)
    "kpi2_e_drift_rms_dpm": {"kpi": "KPI-2", "label": "E_drift RMS", "unit": "dpm", "direction": "lower", "reg_tol": 0.25, "imp_tol": 0.05, "agg": "max"},
    "kpi2_e_drift_mu_dpm": {"kpi": "KPI-2", "label": "E_drift |mu|", "unit": "dpm", "direction": "abs_lower", "reg_tol": 0.40, "imp_tol": 0.08, "agg": "max_abs"},
    "kpi2_e_drift_sigma_dpm": {"kpi": "KPI-2", "label": "E_drift sigma", "unit": "dpm", "direction": "lower", "reg_tol": 0.25, "imp_tol": 0.05, "agg": "max"},
    "kpi2_e_drift_p95_dpm": {"kpi": "KPI-2", "label": "E_drift p95", "unit": "dpm", "direction": "lower", "reg_tol": 0.35, "imp_tol": 0.08, "agg": "max"},
    "kpi2_e_drift_max_dpm": {"kpi": "KPI-2", "label": "E_drift max", "unit": "dpm", "direction": "lower", "reg_tol": 0.50, "imp_tol": 0.10, "agg": "max"},
    "kpi2_b_pcb_err_mu_dpm": {"kpi": "KPI-2", "label": "b_pcb err |mu|", "unit": "dpm", "direction": "abs_lower", "reg_tol": 0.40, "imp_tol": 0.08, "agg": "max_abs"},
    "kpi2_b_pcb_err_sigma_dpm": {"kpi": "KPI-2", "label": "b_pcb err sigma", "unit": "dpm", "direction": "lower", "reg_tol": 0.25, "imp_tol": 0.05, "agg": "max"},
    "kpi2_b_pcb_err_p95_dpm": {"kpi": "KPI-2", "label": "b_pcb err p95", "unit": "dpm", "direction": "lower", "reg_tol": 0.35, "imp_tol": 0.08, "agg": "max"},
    "kpi2_b_pcb_err_max_dpm": {"kpi": "KPI-2", "label": "b_pcb err max", "unit": "dpm", "direction": "lower", "reg_tol": 0.50, "imp_tol": 0.10, "agg": "max"},
    # KPI-3: Mounting Offset Error (deg)
    "kpi3_e_mount_mu_deg": {"kpi": "KPI-3", "label": "E_mount |mu|", "unit": "deg", "direction": "abs_lower", "reg_tol": 0.75, "imp_tol": 0.20, "agg": "max_abs"},
    "kpi3_e_mount_sigma_deg": {"kpi": "KPI-3", "label": "E_mount sigma", "unit": "deg", "direction": "lower", "reg_tol": 0.75, "imp_tol": 0.20, "agg": "max"},
    "kpi3_e_mount_p95_deg": {"kpi": "KPI-3", "label": "E_mount p95", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi3_e_mount_max_deg": {"kpi": "KPI-3", "label": "E_mount max", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    "kpi3_e_mount_arm_p95_deg": {"kpi": "KPI-3", "label": "E_mount(arms) p95", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    # KPI-4: Strap Lever-Arm Error (cm)
    "kpi4_e_strap_mean_cm": {"kpi": "KPI-4", "label": "E_strap ||du|| mean", "unit": "cm", "direction": "lower", "reg_tol": 0.4, "imp_tol": 0.10, "agg": "max"},
    "kpi4_e_strap_sigma_cm": {"kpi": "KPI-4", "label": "E_strap ||du|| sigma", "unit": "cm", "direction": "lower", "reg_tol": 0.4, "imp_tol": 0.10, "agg": "max"},
    "kpi4_e_strap_p95_cm": {"kpi": "KPI-4", "label": "E_strap ||du|| p95", "unit": "cm", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi4_e_strap_max_cm": {"kpi": "KPI-4", "label": "E_strap ||du|| max", "unit": "cm", "direction": "lower", "reg_tol": 0.8, "imp_tol": 0.20, "agg": "max"},
    "kpi4_e_strap_axial_mean_cm": {"kpi": "KPI-4", "label": "E_strap |du_y| mean", "unit": "cm", "direction": "lower", "reg_tol": 0.4, "imp_tol": 0.10, "agg": "max"},
    "kpi4_e_strap_axial_sigma_cm": {"kpi": "KPI-4", "label": "E_strap |du_y| sigma", "unit": "cm", "direction": "lower", "reg_tol": 0.4, "imp_tol": 0.10, "agg": "max"},
    "kpi4_e_strap_axial_p95_cm": {"kpi": "KPI-4", "label": "E_strap |du_y| p95", "unit": "cm", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi4_e_strap_axial_max_cm": {"kpi": "KPI-4", "label": "E_strap |du_y| max", "unit": "cm", "direction": "lower", "reg_tol": 0.8, "imp_tol": 0.20, "agg": "max"},
    # KPI-5: Full-Body IK Pose (deg, cm)
    "kpi5_e_local_rot_mean_deg": {"kpi": "KPI-5", "label": "E_local_rot mean", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "mean"},
    "kpi5_e_local_rot_sigma_deg": {"kpi": "KPI-5", "label": "E_local_rot sigma", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    "kpi5_e_local_rot_p95_deg": {"kpi": "KPI-5", "label": "E_local_rot p95", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    "kpi5_e_local_rot_max_deg": {"kpi": "KPI-5", "label": "E_local_rot max", "unit": "deg", "direction": "lower", "reg_tol": 2.5, "imp_tol": 0.50, "agg": "max"},
    "kpi5_e_end_xyz_mean_cm": {"kpi": "KPI-5", "label": "E_end_xyz mean", "unit": "cm", "direction": "lower", "reg_tol": 0.6, "imp_tol": 0.15, "agg": "mean"},
    "kpi5_e_end_xyz_sigma_cm": {"kpi": "KPI-5", "label": "E_end_xyz sigma", "unit": "cm", "direction": "lower", "reg_tol": 0.8, "imp_tol": 0.20, "agg": "max"},
    "kpi5_e_end_xyz_p95_cm": {"kpi": "KPI-5", "label": "E_end_xyz p95", "unit": "cm", "direction": "lower", "reg_tol": 0.8, "imp_tol": 0.20, "agg": "max"},
    "kpi5_e_end_xyz_max_cm": {"kpi": "KPI-5", "label": "E_end_xyz max", "unit": "cm", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    "kpi5_e_floor_mean_cm": {"kpi": "KPI-5", "label": "E_floor |mu|", "unit": "cm", "direction": "abs_lower", "reg_tol": 0.4, "imp_tol": 0.10, "agg": "max_abs"},
    "kpi5_e_floor_sigma_cm": {"kpi": "KPI-5", "label": "E_floor sigma", "unit": "cm", "direction": "lower", "reg_tol": 0.4, "imp_tol": 0.10, "agg": "max"},
    "kpi5_e_floor_p95_cm": {"kpi": "KPI-5", "label": "E_floor p95", "unit": "cm", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi5_e_floor_abs_cm": {"kpi": "KPI-5", "label": "|E_floor| max", "unit": "cm", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi5_e_floor_pen_p95_cm": {"kpi": "KPI-5", "label": "Floor pen p95", "unit": "cm", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi5_e_floor_pen_max_cm": {"kpi": "KPI-5", "label": "Floor pen max", "unit": "cm", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi5_pose_body_mean_deg": {"kpi": "KPI-5", "label": "Body pose mean", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "mean"},
    "kpi5_pose_body_p95_deg": {"kpi": "KPI-5", "label": "Body pose p95", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "mean"},
    "kpi5_pose_body_max_deg": {"kpi": "KPI-5", "label": "Body pose max", "unit": "deg", "direction": "lower", "reg_tol": 3.0, "imp_tol": 0.50, "agg": "max"},
    "kpi5_tilt_p95_deg": {"kpi": "KPI-5", "label": "Tilt err p95", "unit": "deg", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "mean"},
    "kpi5_pose_body_mean_cm": {"kpi": "KPI-5", "label": "Body pos mean", "unit": "cm", "direction": "lower", "reg_tol": 0.8, "imp_tol": 0.20, "agg": "mean"},
    "kpi5_pose_body_p95_cm": {"kpi": "KPI-5", "label": "Body pos p95", "unit": "cm", "direction": "lower", "reg_tol": 0.8, "imp_tol": 0.20, "agg": "mean"},
    "kpi5_pose_body_max_cm": {"kpi": "KPI-5", "label": "Body pos max", "unit": "cm", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.30, "agg": "max"},
    # KPI-6: Causal Lock Recall (%) & Latency (s)
    "kpi6_r_lock_yaw_pct": {"kpi": "KPI-6", "label": "R_lock(yaw)", "unit": "%", "direction": "higher", "reg_tol": 2.0, "imp_tol": 0.50, "agg": "mean"},
    "kpi6_t_lock_yaw_p50_s": {"kpi": "KPI-6", "label": "T_lock(yaw) p50", "unit": "s", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.20, "agg": "max"},
    "kpi6_t_lock_yaw_p95_s": {"kpi": "KPI-6", "label": "T_lock(yaw) p95", "unit": "s", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.25, "agg": "max"},
    "kpi6_t_lock_yaw_max_s": {"kpi": "KPI-6", "label": "T_lock(yaw) max", "unit": "s", "direction": "lower", "reg_tol": 2.0, "imp_tol": 0.35, "agg": "max"},
    "kpi6_r_lock_strap_pct": {"kpi": "KPI-6", "label": "R_lock(strap)", "unit": "%", "direction": "higher", "reg_tol": 2.0, "imp_tol": 0.50, "agg": "mean"},
    "kpi6_t_lock_strap_p50_s": {"kpi": "KPI-6", "label": "T_lock(strap) p50", "unit": "s", "direction": "lower", "reg_tol": 2.5, "imp_tol": 0.40, "agg": "max"},
    "kpi6_t_lock_strap_p95_s": {"kpi": "KPI-6", "label": "T_lock(strap) p95", "unit": "s", "direction": "lower", "reg_tol": 5.0, "imp_tol": 0.50, "agg": "max"},
    "kpi6_t_lock_strap_max_s": {"kpi": "KPI-6", "label": "T_lock(strap) max", "unit": "s", "direction": "lower", "reg_tol": 5.0, "imp_tol": 0.50, "agg": "max"},
    "kpi6_r_lock_mount_pct": {"kpi": "KPI-6", "label": "R_lock(mount)", "unit": "%", "direction": "higher", "reg_tol": 2.0, "imp_tol": 0.50, "agg": "mean"},
    "kpi6_t_lock_mount_p50_s": {"kpi": "KPI-6", "label": "T_lock(mount) p50", "unit": "s", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.20, "agg": "max"},
    "kpi6_t_lock_mount_p95_s": {"kpi": "KPI-6", "label": "T_lock(mount) p95", "unit": "s", "direction": "lower", "reg_tol": 1.5, "imp_tol": 0.25, "agg": "max"},
    "kpi6_t_lock_mount_max_s": {"kpi": "KPI-6", "label": "T_lock(mount) max", "unit": "s", "direction": "lower", "reg_tol": 2.0, "imp_tol": 0.35, "agg": "max"},
    # KPI-7: Unobservable False-Pull & Zero-Bleed (tight <= 0.5 deg physical tolerances)
    "kpi7_target_zero_bleed_pct": {"kpi": "KPI-7", "label": "targetZeroBleed rate", "unit": "%", "direction": "lower", "reg_tol": 0.1, "imp_tol": 0.05, "agg": "max"},
    "kpi7_target_zero_bleed_events": {"kpi": "KPI-7", "label": "targetZeroBleed events", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi7_target_zero_bleed_frames": {"kpi": "KPI-7", "label": "targetZeroBleed frames", "unit": "count", "direction": "lower", "reg_tol": 15.0, "rel_tol": 0.005, "imp_tol": 10.0, "agg": "sum"},
    "kpi7_f_pull_hold_app_deg": {"kpi": "KPI-7", "label": "F_pull(hold) app", "unit": "deg", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.10, "agg": "max"},
    "kpi7_f_pull_hold_ah_deg": {"kpi": "KPI-7", "label": "F_pull(hold) ah", "unit": "deg", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.10, "agg": "max"},
    "kpi7_f_pull_hold_rate_dpm": {"kpi": "KPI-7", "label": "F_pull(hold) rate", "unit": "dpm", "direction": "lower", "reg_tol": 0.25, "imp_tol": 0.05, "agg": "max"},
    "kpi7_f_pull_qstand_app_deg": {"kpi": "KPI-7", "label": "F_pull(qStand) app", "unit": "deg", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.10, "agg": "max"},
    "kpi7_f_pull_qstand_ah_deg": {"kpi": "KPI-7", "label": "F_pull(qStand) ah", "unit": "deg", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.10, "agg": "max"},
    "kpi7_f_pull_qstand_rate_dpm": {"kpi": "KPI-7", "label": "F_pull(qStand) rate", "unit": "dpm", "direction": "lower", "reg_tol": 0.25, "imp_tol": 0.05, "agg": "max"},
    "kpi7_f_pull_gaze_app_deg": {"kpi": "KPI-7", "label": "F_pull(gaze) app", "unit": "deg", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.10, "agg": "max"},
    "kpi7_f_pull_gaze_ah_deg": {"kpi": "KPI-7", "label": "F_pull(gaze) ah", "unit": "deg", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.10, "agg": "max"},
    "kpi7_f_pull_gaze_rate_dpm": {"kpi": "KPI-7", "label": "F_pull(gaze) rate", "unit": "dpm", "direction": "lower", "reg_tol": 0.25, "imp_tol": 0.05, "agg": "max"},
    "kpi7_unobs_drift_pull_max_deg": {"kpi": "KPI-7", "label": "Unobs drift pull max", "unit": "deg", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi7_poke_strap_pull_max_cm": {"kpi": "KPI-7", "label": "Poke strap pull max", "unit": "cm", "direction": "lower", "reg_tol": 0.3, "imp_tol": 0.10, "agg": "max"},
    "kpi7_unobs_mount_pull_max_deg": {"kpi": "KPI-7", "label": "Unobs mount pull max", "unit": "deg", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    # KPI-8: Detector False-Alarm & Recall (strict_zero on all supervisory FPs)
    "kpi8_false_alarm_count": {"kpi": "KPI-8", "label": "Detector false alarms", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi8_slip_unmatched_triggers": {"kpi": "KPI-8", "label": "Slip false triggers", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi8_slip_matched_ref_shifts": {"kpi": "KPI-8", "label": "Slip matched shifts", "unit": "count", "direction": "higher", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum"},
    "kpi8_recenter_stab_false_clean": {"kpi": "KPI-8", "label": "Recenter stab FP", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi8_recenter_fp_on_freeze": {"kpi": "KPI-8", "label": "Recenter freeze FP", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi8_recenter_triggers_status": {"kpi": "KPI-8", "label": "Recenter status FP", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi8_shift_ever_flagged": {"kpi": "KPI-8", "label": "Shift ever flagged", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "max", "strict_zero": True},
    "kpi8_shift_flag_frames": {"kpi": "KPI-8", "label": "Shift flag frames", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi8_shift_rising_events": {"kpi": "KPI-8", "label": "Shift rising FP", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi8_swap_ever_flagged": {"kpi": "KPI-8", "label": "Swap ever flagged", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "max", "strict_zero": True},
    "kpi8_swap_flag_frames": {"kpi": "KPI-8", "label": "Swap flag frames", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi8_swap_rising_events": {"kpi": "KPI-8", "label": "Swap rising FP", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi8_positive_recall_pct": {"kpi": "KPI-8", "label": "Detector recall", "unit": "%", "direction": "higher", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "mean"},
    # KPI-9: Post-Fault Lockup & Recovery Latency
    "kpi9_t_rec_w_p50_s": {"kpi": "KPI-9", "label": "T_rec(w) p50", "unit": "s", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi9_t_rec_w_p95_s": {"kpi": "KPI-9", "label": "T_rec(w) p95", "unit": "s", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi9_t_rec_w_max_s": {"kpi": "KPI-9", "label": "T_rec(w) max", "unit": "s", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi9_t_rec_pose_p50_s": {"kpi": "KPI-9", "label": "T_rec(pose) p50", "unit": "s", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi9_t_rec_pose_p95_s": {"kpi": "KPI-9", "label": "T_rec(pose) p95", "unit": "s", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi9_t_rec_pose_max_s": {"kpi": "KPI-9", "label": "T_rec(pose) max", "unit": "s", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi9_t_rec_p95_s": {"kpi": "KPI-9", "label": "T_rec p95", "unit": "s", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi9_t_rec_max_s": {"kpi": "KPI-9", "label": "T_rec max", "unit": "s", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi9_d_freeze_deg": {"kpi": "KPI-9", "label": "D_dropout_freeze deg", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi9_d_freeze_cm": {"kpi": "KPI-9", "label": "D_dropout_freeze cm", "unit": "cm", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi9_d_freeze_yank_deg": {"kpi": "KPI-9", "label": "D_dropout yank deg", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi9_d_freeze_yank_cm": {"kpi": "KPI-9", "label": "D_dropout yank cm", "unit": "cm", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi9_d_freeze_hmd_stall_step_deg": {"kpi": "KPI-9", "label": "HMD stall step max", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    # KPI-10: Calibration Accuracy & Applied Parity
    "kpi10_e_prop_p95_cm": {"kpi": "KPI-10", "label": "E_prop p95", "unit": "cm", "direction": "lower", "reg_tol": 0.3, "imp_tol": 0.10, "agg": "max"},
    "kpi10_e_floor_closure_cm": {"kpi": "KPI-10", "label": "E_floor_closure", "unit": "cm", "direction": "lower", "reg_tol": 0.3, "imp_tol": 0.10, "agg": "max"},
    "kpi10_cv_prop_pct": {"kpi": "KPI-10", "label": "CV_prop", "unit": "%", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi10_e_arm_jump_cm": {"kpi": "KPI-10", "label": "E_arm_jump", "unit": "cm", "direction": "lower", "reg_tol": 0.5, "imp_tol": 0.15, "agg": "max"},
    "kpi10_e_cont_mount_max_deg": {"kpi": "KPI-10", "label": "ContMount max", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    # KPI-11: Structural, Numerical & Continuity Invariants
    "kpi11_nan_count": {"kpi": "KPI-11", "label": "Total NaN/Inf", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi11_live_nan_count": {"kpi": "KPI-11", "label": "Live NaN/Inf", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi11_max_live_stretch_mm": {"kpi": "KPI-11", "label": "Max live stretch", "unit": "mm", "direction": "lower", "reg_tol": 0.001, "imp_tol": 0.0005, "agg": "max", "hard_max": STRETCH_GATE_MM},
    "kpi11_live_vs_ref_stretch_mm": {"kpi": "KPI-11", "label": "Live vs ref stretch", "unit": "mm", "direction": "lower", "reg_tol": 0.001, "imp_tol": 0.0005, "agg": "max"},
    "kpi11_max_ref_stretch_mm": {"kpi": "KPI-11", "label": "Max ref stretch", "unit": "mm", "direction": "lower", "reg_tol": 0.001, "imp_tol": 0.0005, "agg": "max", "hard_max": STRETCH_GATE_MM},
    "kpi11_c0_step_err_ge_10deg": {"kpi": "KPI-11", "label": "C0 step err >=10deg", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum"},
    "kpi11_c0_live_flip_ge_25deg": {"kpi": "KPI-11", "label": "C0 live flip >=25deg", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi11_c0_spike_rate_pct": {"kpi": "KPI-11", "label": "C0 spike rate", "unit": "%", "direction": "lower", "reg_tol": 0.01, "imp_tol": 0.005, "agg": "max"},
    "kpi11_c0_max_step_err_deg": {"kpi": "KPI-11", "label": "C0 max step err", "unit": "deg", "direction": "lower", "reg_tol": 1.0, "imp_tol": 0.25, "agg": "max"},
    "kpi11_c0_max_live_step_deg": {"kpi": "KPI-11", "label": "C0 max live step", "unit": "deg", "direction": "lower", "reg_tol": 2.0, "imp_tol": 0.50, "agg": "max"},
    "kpi11_c0_max_dq_dt_deg_s": {"kpi": "KPI-11", "label": "C0 max dq/dt", "unit": "deg/s", "direction": "lower", "reg_tol": 50.0, "imp_tol": 10.0, "agg": "max"},
    "kpi11_unexplained_flips": {"kpi": "KPI-11", "label": "Unexplained flips", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi11_unexplained_lockups": {"kpi": "KPI-11", "label": "Unexplained lockups", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum", "strict_zero": True},
    "kpi11_unexplained_spikes": {"kpi": "KPI-11", "label": "Unexplained spikes", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum"},
    "kpi11_unexplained_causal_yaw": {"kpi": "KPI-11", "label": "Causal walk yaw misses", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum"},
    "kpi11_unexplained_top1": {"kpi": "KPI-11", "label": "Unexplained Top-1", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum"},
    "kpi11_n_step_ge_40deg": {"kpi": "KPI-11", "label": "Live step >=40deg", "unit": "count", "direction": "lower", "reg_tol": 0.0, "imp_tol": 0.5, "agg": "sum"},
    "kpi11_max_live_step_deg": {"kpi": "KPI-11", "label": "Max live step (no rc)", "unit": "deg", "direction": "lower", "reg_tol": 2.0, "imp_tol": 0.5, "agg": "max"},
}

_RAW_KPI_ALIAS_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    # KPI-1 high_omega_head (separate overall vs CHEST cleanly so CHEST never shadows overall)
    (("high_omega_head", "overall", "mean"), "kpi1_e_yaw_high_omega_mu_deg"),
    (("high_omega_head", "overall", "mu"), "kpi1_e_yaw_high_omega_mu_deg"),
    (("high_omega_head", "overall", "sigma"), "kpi1_e_yaw_high_omega_sigma_deg"),
    (("high_omega_head", "overall", "p95"), "kpi1_e_yaw_high_omega_p95_deg"),
    (("high_omega_head", "overall", "max"), "kpi1_e_yaw_high_omega_max_deg"),
    (("high_omega_head", "chest", "mean"), "kpi1_e_yaw_high_omega_chest_mu_deg"),
    (("high_omega_head", "chest", "mu"), "kpi1_e_yaw_high_omega_chest_mu_deg"),
    (("high_omega_head", "chest", "sigma"), "kpi1_e_yaw_high_omega_chest_sigma_deg"),
    (("high_omega_head", "chest", "p95"), "kpi1_e_yaw_high_omega_chest_p95_deg"),
    (("high_omega_head", "chest", "max"), "kpi1_e_yaw_high_omega_chest_max_deg"),
    (("high_omega", "mean"), "kpi1_e_yaw_high_omega_mu_deg"),
    (("high_omega", "mu"), "kpi1_e_yaw_high_omega_mu_deg"),
    (("high_omega", "sigma"), "kpi1_e_yaw_high_omega_sigma_deg"),
    (("high_omega", "p95"), "kpi1_e_yaw_high_omega_p95_deg"),
    (("high_omega", "max"), "kpi1_e_yaw_high_omega_max_deg"),
    # KPI-1 reset delta_psi
    (("resets", "stats", "mean"), "kpi1_reset_delta_psi_mu_deg"),
    (("resets", "stats", "mu"), "kpi1_reset_delta_psi_mu_deg"),
    (("resets", "stats", "sigma"), "kpi1_reset_delta_psi_sigma_deg"),
    (("resets", "stats", "p95"), "kpi1_reset_delta_psi_p95_deg"),
    (("resets", "stats", "max"), "kpi1_reset_delta_psi_max_deg"),
    (("delta_psi", "mean"), "kpi1_reset_delta_psi_mu_deg"),
    (("delta_psi", "mu"), "kpi1_reset_delta_psi_mu_deg"),
    (("delta_psi", "sigma"), "kpi1_reset_delta_psi_sigma_deg"),
    (("delta_psi", "p95"), "kpi1_reset_delta_psi_p95_deg"),
    (("delta_psi", "max"), "kpi1_reset_delta_psi_max_deg"),
    # KPI-1 causal & upright yaw (match both "mean" from compare_live_vs_reference and "mu")
    (("kpi1", "causal", "mean"), "kpi1_e_yaw_causal_mu_deg"),
    (("kpi1", "causal", "mu"), "kpi1_e_yaw_causal_mu_deg"),
    (("kpi1", "causal", "sigma"), "kpi1_e_yaw_causal_sigma_deg"),
    (("kpi1", "causal", "p95"), "kpi1_e_yaw_causal_p95_deg"),
    (("kpi1", "causal", "max"), "kpi1_e_yaw_causal_max_deg"),
    (("e_yaw", "causal", "mean"), "kpi1_e_yaw_causal_mu_deg"),
    (("e_yaw", "causal", "mu"), "kpi1_e_yaw_causal_mu_deg"),
    (("e_yaw", "causal", "sigma"), "kpi1_e_yaw_causal_sigma_deg"),
    (("e_yaw", "causal", "p95"), "kpi1_e_yaw_causal_p95_deg"),
    (("e_yaw", "causal", "max"), "kpi1_e_yaw_causal_max_deg"),
    (("e_yaw", "upright", "mean"), "kpi1_e_yaw_upright_mu_deg"),
    (("e_yaw", "upright", "mu"), "kpi1_e_yaw_upright_mu_deg"),
    (("e_yaw", "upright", "sigma"), "kpi1_e_yaw_upright_sigma_deg"),
    (("e_yaw", "upright", "p95"), "kpi1_e_yaw_upright_p95_deg"),
    (("e_yaw", "upright", "max"), "kpi1_e_yaw_upright_max_deg"),
    # KPI-2 E_drift (separate slope_err_dpm vs b_pcb_err_dpm)
    (("e_drift", "b_pcb_err_dpm", "mean"), "kpi2_b_pcb_err_mu_dpm"),
    (("e_drift", "b_pcb_err_dpm", "mu"), "kpi2_b_pcb_err_mu_dpm"),
    (("e_drift", "b_pcb_err_dpm", "sigma"), "kpi2_b_pcb_err_sigma_dpm"),
    (("e_drift", "b_pcb_err_dpm", "p95"), "kpi2_b_pcb_err_p95_dpm"),
    (("e_drift", "b_pcb_err_dpm", "max"), "kpi2_b_pcb_err_max_dpm"),
    (("e_drift", "slope_err_dpm", "mean"), "kpi2_e_drift_mu_dpm"),
    (("e_drift", "slope_err_dpm", "mu"), "kpi2_e_drift_mu_dpm"),
    (("e_drift", "slope_err_dpm", "sigma"), "kpi2_e_drift_sigma_dpm"),
    (("e_drift", "slope_err_dpm", "p95"), "kpi2_e_drift_p95_dpm"),
    (("e_drift", "slope_err_dpm", "max"), "kpi2_e_drift_max_dpm"),
    (("e_drift", "rms"), "kpi2_e_drift_rms_dpm"),
    (("e_drift", "mu"), "kpi2_e_drift_mu_dpm"),
    # KPI-3 E_mount
    (("e_mount", "arm", "p95"), "kpi3_e_mount_arm_p95_deg"),
    (("e_mount", "arms", "p95"), "kpi3_e_mount_arm_p95_deg"),
    (("e_mount", "overall", "mean"), "kpi3_e_mount_mu_deg"),
    (("e_mount", "overall", "mu"), "kpi3_e_mount_mu_deg"),
    (("e_mount", "overall", "sigma"), "kpi3_e_mount_sigma_deg"),
    (("e_mount", "overall", "p95"), "kpi3_e_mount_p95_deg"),
    (("e_mount", "overall", "max"), "kpi3_e_mount_max_deg"),
    (("e_mount", "p95"), "kpi3_e_mount_p95_deg"),
    # KPI-4 E_strap
    (("e_strap", "axial", "mean"), "kpi4_e_strap_axial_mean_cm"),
    (("e_strap", "axial", "sigma"), "kpi4_e_strap_axial_sigma_cm"),
    (("e_strap", "axial", "p95"), "kpi4_e_strap_axial_p95_cm"),
    (("e_strap", "axial", "max"), "kpi4_e_strap_axial_max_cm"),
    (("e_strap", "du_y", "p95"), "kpi4_e_strap_axial_p95_cm"),
    (("e_strap", "euclid", "mean"), "kpi4_e_strap_mean_cm"),
    (("e_strap", "euclid", "sigma"), "kpi4_e_strap_sigma_cm"),
    (("e_strap", "euclid", "p95"), "kpi4_e_strap_p95_cm"),
    (("e_strap", "euclid", "max"), "kpi4_e_strap_max_cm"),
    (("e_strap", "p95"), "kpi4_e_strap_p95_cm"),
    # KPI-5 E_pose & E_floor
    (("e_local_rot", "overall", "mean"), "kpi5_e_local_rot_mean_deg"),
    (("e_local_rot", "overall", "sigma"), "kpi5_e_local_rot_sigma_deg"),
    (("e_local_rot", "overall", "p95"), "kpi5_e_local_rot_p95_deg"),
    (("e_local_rot", "overall", "max"), "kpi5_e_local_rot_max_deg"),
    (("e_local_rot", "sigma"), "kpi5_e_local_rot_sigma_deg"),
    (("e_local_rot", "p95"), "kpi5_e_local_rot_p95_deg"),
    (("e_end_xyz", "overall", "mean"), "kpi5_e_end_xyz_mean_cm"),
    (("e_end_xyz", "overall", "sigma"), "kpi5_e_end_xyz_sigma_cm"),
    (("e_end_xyz", "overall", "p95"), "kpi5_e_end_xyz_p95_cm"),
    (("e_end_xyz", "overall", "max"), "kpi5_e_end_xyz_max_cm"),
    (("e_end_xyz", "sigma"), "kpi5_e_end_xyz_sigma_cm"),
    (("e_end_xyz", "p95"), "kpi5_e_end_xyz_p95_cm"),
    (("floor_closure",), "kpi10_e_floor_closure_cm"),
    (("e_floor", "penetration_p95_cm"), "kpi5_e_floor_pen_p95_cm"),
    (("e_floor", "penetration_max_cm"), "kpi5_e_floor_pen_max_cm"),
    (("e_floor", "max"), "kpi5_e_floor_abs_cm"),
    (("e_floor", "p95"), "kpi5_e_floor_p95_cm"),
    (("e_floor", "sigma"), "kpi5_e_floor_sigma_cm"),
    (("e_floor", "mean"), "kpi5_e_floor_mean_cm"),
    # KPI-6 R_lock / T_lock
    (("r_lock", "yaw"), "kpi6_r_lock_yaw_pct"),
    (("t_lock", "yaw", "p50"), "kpi6_t_lock_yaw_p50_s"),
    (("t_lock", "yaw", "p95"), "kpi6_t_lock_yaw_p95_s"),
    (("t_lock", "yaw", "max"), "kpi6_t_lock_yaw_max_s"),
    (("r_lock", "strap"), "kpi6_r_lock_strap_pct"),
    (("t_lock", "strap", "p50"), "kpi6_t_lock_strap_p50_s"),
    (("t_lock", "strap", "p95"), "kpi6_t_lock_strap_p95_s"),
    (("t_lock", "strap", "max"), "kpi6_t_lock_strap_max_s"),
    (("r_lock", "mount"), "kpi6_r_lock_mount_pct"),
    (("t_lock", "mount", "p50"), "kpi6_t_lock_mount_p50_s"),
    (("t_lock", "mount", "p95"), "kpi6_t_lock_mount_p95_s"),
    (("t_lock", "mount", "max"), "kpi6_t_lock_mount_max_s"),
    # KPI-7 zero-bleed & false pulls (never match bleed_events/frames onto rate_pct)
    (("target_zero_bleed", "rate_pct"), "kpi7_target_zero_bleed_pct"),
    (("targetzerobleed", "rate_pct"), "kpi7_target_zero_bleed_pct"),
    (("target_zero_bleed", "pct"), "kpi7_target_zero_bleed_pct"),
    (("target_zero_bleed", "bleed_events"), "kpi7_target_zero_bleed_events"),
    (("target_zero_bleed", "bleed_frames"), "kpi7_target_zero_bleed_frames"),
    (("non_upright_hold", "max_abs_d_app_deg"), "kpi7_f_pull_hold_app_deg"),
    (("non_upright_hold", "max_abs_d_ah_only_deg"), "kpi7_f_pull_hold_ah_deg"),
    (("non_upright_hold", "max_rate_dpm"), "kpi7_f_pull_hold_rate_dpm"),
    (("quiet_stand", "max_abs_d_app_deg"), "kpi7_f_pull_qstand_app_deg"),
    (("quiet_stand", "max_abs_d_ah_only_deg"), "kpi7_f_pull_qstand_ah_deg"),
    (("quiet_stand", "max_rate_dpm"), "kpi7_f_pull_qstand_rate_dpm"),
    (("sideways_gaze", "max_abs_d_app_deg"), "kpi7_f_pull_gaze_app_deg"),
    (("sideways_gaze", "max_abs_d_ah_only_deg"), "kpi7_f_pull_gaze_ah_deg"),
    (("sideways_gaze", "max_rate_dpm"), "kpi7_f_pull_gaze_rate_dpm"),
    (("unobs_drift_pull",), "kpi7_unobs_drift_pull_max_deg"),
    (("poke_strap", "max_du_cm"), "kpi7_poke_strap_pull_max_cm"),
    (("poke_strap_pull",), "kpi7_poke_strap_pull_max_cm"),
    (("unobs_mount", "max_dm_deg"), "kpi7_unobs_mount_pull_max_deg"),
    (("unobs_mount_pull",), "kpi7_unobs_mount_pull_max_deg"),
    # KPI-8 supervisory false positives & recall
    (("supervisory_fpr", "slip_unmatched_triggers"), "kpi8_slip_unmatched_triggers"),
    (("supervisory_fpr", "slip_matched_ref_shifts"), "kpi8_slip_matched_ref_shifts"),
    (("supervisory_fpr", "recenter_stab_false_clean"), "kpi8_recenter_stab_false_clean"),
    (("supervisory_fpr", "recenter_fp_on_freeze"), "kpi8_recenter_fp_on_freeze"),
    (("supervisory_fpr", "recenter_triggers_status"), "kpi8_recenter_triggers_status"),
    (("supervisory_fpr", "shift_ever_flagged"), "kpi8_shift_ever_flagged"),
    (("supervisory_fpr", "shift_flag_frames"), "kpi8_shift_flag_frames"),
    (("supervisory_fpr", "shift_rising_events"), "kpi8_shift_rising_events"),
    (("supervisory_fpr", "swap_ever_flagged"), "kpi8_swap_ever_flagged"),
    (("supervisory_fpr", "swap_flag_frames"), "kpi8_swap_flag_frames"),
    (("supervisory_fpr", "swap_rising_events"), "kpi8_swap_rising_events"),
    (("false_alarm",), "kpi8_false_alarm_count"),
    (("positive_recall",), "kpi8_positive_recall_pct"),
    # KPI-9 recovery T_rec (w vs pose distinct) & D_dropout_freeze
    (("t_rec", "t_unlock_w_s", "p50"), "kpi9_t_rec_w_p50_s"),
    (("t_rec", "t_unlock_w_s", "p95"), "kpi9_t_rec_w_p95_s"),
    (("t_rec", "t_unlock_w_s", "max"), "kpi9_t_rec_w_max_s"),
    (("t_rec", "t_unlock_pose_s", "p50"), "kpi9_t_rec_pose_p50_s"),
    (("t_rec", "t_unlock_pose_s", "p95"), "kpi9_t_rec_pose_p95_s"),
    (("t_rec", "t_unlock_pose_s", "max"), "kpi9_t_rec_pose_max_s"),
    (("t_rec", "w", "p50"), "kpi9_t_rec_w_p50_s"),
    (("t_rec", "w", "p95"), "kpi9_t_rec_w_p95_s"),
    (("t_rec", "w", "max"), "kpi9_t_rec_w_max_s"),
    (("t_rec", "pose", "p50"), "kpi9_t_rec_pose_p50_s"),
    (("t_rec", "pose", "p95"), "kpi9_t_rec_pose_p95_s"),
    (("t_rec", "pose", "max"), "kpi9_t_rec_pose_max_s"),
    (("t_rec", "p95"), "kpi9_t_rec_p95_s"),
    (("t_rec", "max"), "kpi9_t_rec_max_s"),
    (("d_dropout_freeze", "peak_pose_err_deg"), "kpi9_d_freeze_deg"),
    (("d_dropout_freeze", "peak_pos_err_cm"), "kpi9_d_freeze_cm"),
    (("d_dropout_freeze", "peak_yank_deg"), "kpi9_d_freeze_yank_deg"),
    (("d_dropout_freeze", "peak_yank_cm"), "kpi9_d_freeze_yank_cm"),
    (("d_dropout_freeze", "hmd_stall_peak_step_deg"), "kpi9_d_freeze_hmd_stall_step_deg"),
    (("d_freeze", "deg"), "kpi9_d_freeze_deg"),
    (("d_freeze", "cm"), "kpi9_d_freeze_cm"),
    # KPI-10
    (("e_prop", "p95"), "kpi10_e_prop_p95_cm"),
    (("cv_prop",), "kpi10_cv_prop_pct"),
    (("arm_jump",), "kpi10_e_arm_jump_cm"),
    (("cont_mount",), "kpi10_e_cont_mount_max_deg"),
    # KPI-11
    (("pillar_d", "live_internal_stretch_mm"), "kpi11_max_live_stretch_mm"),
    (("pillar_d", "max_stretch_mm"), "kpi11_live_vs_ref_stretch_mm"),
    (("pillar_d", "nans"), "kpi11_live_nan_count"),
    (("c0_spike_rate", "n_step_err_ge_10deg"), "kpi11_c0_step_err_ge_10deg"),
    (("c0_spike_rate", "n_live_flip_ge_25deg"), "kpi11_c0_live_flip_ge_25deg"),
    (("c0_spike_rate", "rate_pct"), "kpi11_c0_spike_rate_pct"),
    (("c0_spike_rate", "max_clean_step_err_deg"), "kpi11_c0_max_step_err_deg"),
    (("c0_spike_rate", "max_clean_live_step_deg"), "kpi11_c0_max_live_step_deg"),
    (("c0_spike_rate", "max_clean_dq_dt_deg_s"), "kpi11_c0_max_dq_dt_deg_s"),
)

_ZERO_SAMPLE_STAT_LEAVES = frozenset({
    "mean",
    "mu",
    "sigma",
    "p50",
    "p95",
    "max",
    "penetration_p95_cm",
    "penetration_max_cm",
})

_NON_KPI_METADATA_LEAVES = frozenset({
    "n",
    "available",
    "t_min_s",
    "correcting_frames",
    "stale_slot_frames",
    "hmd_stall_frames",
    "hmd_lost_events",
    "slip_active_frames",
    "recenter_stab_events",
    "slip_rising_triggers",
    "n_bouts",
    "n_hold_bouts",
    "n_windows",
    "n_disturbance_bouts",
    "n_resets_total",
    "n_yaw_eval_resets",
    "n_stale_bouts",
    "n_clean_bone_steps",
    "n_locked",
    "n_w_recovered",
    "n_pose_recovered",
})


def _flatten_numeric_dict(data: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Flatten nested dicts of finite numeric leaves into `{dotted_key: float}`."""
    flat: dict[str, float] = {}
    for raw_k, raw_v in data.items():
        k_str = str(raw_k).strip()
        full_k = f"{prefix}.{k_str}" if prefix else k_str
        if isinstance(raw_v, dict):
            flat.update(_flatten_numeric_dict(raw_v, full_k))
        elif isinstance(raw_v, bool):
            flat[full_k] = 1.0 if raw_v else 0.0
        elif isinstance(raw_v, (int, float)):
            fv = float(raw_v)
            if math.isfinite(fv):
                flat[full_k] = fv
    return flat


def _match_raw_kpi_alias(flat_key: str) -> str | None:
    """Map a flattened `compare_live_vs_reference.py` KPI key to a canonical KPI key if matched."""
    norm = flat_key.lower().replace("-", "").replace(" ", "_")
    if norm in KPI_SPECS:
        return norm
    # Skip per-slot / per-joint / per-edge / per-effector sub-entries when matching top-level canonical KPIs.
    if (
        ".per_slot." in norm
        or ".slots." in norm
        or ".per_joint." in norm
        or ".joints." in norm
        or ".per_edge." in norm
        or ".per_effector." in norm
    ):
        return None
    words = {w for seg in norm.split(".") for w in seg.split("_") if w}
    if "worst" in words or ("slot" in words and "worst_slot" in norm):
        return None
    for tokens, canon_key in _RAW_KPI_ALIAS_RULES:
        matched = True
        for tok in tokens:
            if "_" in tok:
                if tok not in norm:
                    matched = False
                    break
            elif tok not in words:
                matched = False
                break
        if matched:
            return canon_key
    return None


def _infer_kpi_spec(key: str) -> dict[str, Any]:
    """Infer tight physical diff tolerances for extra/extended KPI keys."""
    if key in KPI_SPECS:
        return KPI_SPECS[key]
    low = key.lower()
    is_mean_leaf = low.endswith(".mean") or low.endswith("_mean") or "_mean_" in low
    if any(tok in low for tok in ("r_lock", "recall", "lock_rate", "pass_rate", "matched", "recovered")):
        direction = "higher"
    elif low.endswith("_mu") or low.endswith(".mu") or "_mu_" in low:
        direction = "abs_lower"
    elif is_mean_leaf and any(
        tok in low
        for tok in (
            "e_mount",
            "e_yaw",
            "e_drift",
            "e_floor",
            "delta_psi",
            "resets.stats",
            "slope_err",
            "b_pcb_err",
        )
    ):
        direction = "abs_lower"
    else:
        direction = "lower"

    kpi_id = "KPI-EXT"
    for idx_k in range(11, 0, -1):
        if f"kpi{idx_k}" in low or f"kpi-{idx_k}" in low:
            kpi_id = f"KPI-{idx_k}"
            break

    strict_zero = False
    rel_tol = 0.0
    if "bleed_frames" in low:
        unit, reg_tol, imp_tol, agg, rel_tol = "count", 15.0, 10.0, "sum", 0.005
    elif any(tok in low for tok in ("false_alarm", "false_clean", "unmatched", "fp_on_", "_fp", "fp_", "bleed_events", "shift_ever", "shift_flag", "shift_rising", "swap_ever", "swap_flag", "swap_rising")):
        unit, reg_tol, imp_tol, agg, strict_zero = "count", 0.0, 0.5, "sum", True
    elif "dpm" in low:
        unit, reg_tol, imp_tol, agg = "dpm", 0.25, 0.05, "max"
    elif "stretch" in low:
        unit, reg_tol, imp_tol, agg = "mm", 0.001, 0.0005, "max"
    elif low.endswith("_mm") or ".mm" in low:
        unit, reg_tol, imp_tol, agg = "mm", 0.5, 0.15, "max"
    elif "cm" in low:
        unit, reg_tol, imp_tol, agg = "cm", 0.5, 0.15, "max"
    elif "deg" in low or "yaw" in low or "tilt" in low or "rot" in low:
        unit = "deg"
        if "f_pull" in low or "pull" in low:
            reg_tol, imp_tol, agg = 0.5, 0.10, "max"
        elif "max" in low and ("e_yaw" in low or "obs_yaw" in low):
            reg_tol, imp_tol, agg = 3.0, 0.50, "max"
        elif "p95" in low or "max" in low:
            reg_tol, imp_tol, agg = 1.5, 0.30, "max"
        else:
            reg_tol, imp_tol, agg = 1.0, 0.25, "max"
    elif "pct" in low or "rate" in low or "bleed" in low:
        unit = "%"
        if "bleed" in low:
            reg_tol, imp_tol, agg = 0.1, 0.05, "max"
        elif "r_lock" in low or "recall" in low:
            reg_tol, imp_tol, agg = 2.0, 0.5, "mean"
        else:
            reg_tol, imp_tol, agg = 1.0, 0.25, "max"
    elif low.endswith("_s") or low.endswith("_sec") or "t_rec" in low or "t_lock" in low:
        unit, reg_tol, imp_tol, agg = "s", 0.5, 0.15, "max"
    elif "count" in low or low.startswith("n_") or ".n_" in low or "false_" in low:
        unit, reg_tol, imp_tol, agg = "count", 0.0, 0.5, "sum"
    else:
        unit, reg_tol, imp_tol, agg = "val", 0.25, 0.05, "max"

    if direction == "abs_lower" and agg == "max":
        agg = "max_abs"
    out_spec: dict[str, Any] = {
        "kpi": kpi_id,
        "label": key.removeprefix("ext."),
        "unit": unit,
        "direction": direction,
        "reg_tol": reg_tol,
        "imp_tol": imp_tol,
        "agg": agg,
    }
    if strict_zero:
        out_spec["strict_zero"] = True
    if rel_tol > 0.0:
        out_spec["rel_tol"] = rel_tol
    return out_spec


def extract_recording_kpis(
    rec_summary: dict[str, Any],
    raw_kpis: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Extract normalized continuous KPI scalars from `compare_live_vs_reference` + spike gate stats."""
    out: dict[str, float] = {}
    rk = raw_kpis if raw_kpis is not None else rec_summary.get("raw_kpis")
    if isinstance(rk, dict):
        flat_rk = _flatten_numeric_dict(rk)
        for fk, fv in sorted(flat_rk.items()):
            fk_low = fk.lower()
            if fk_low.startswith("meta."):
                continue
            leaf = fk_low.rsplit(".", 1)[-1]
            if leaf in _NON_KPI_METADATA_LEAVES:
                continue
            if "." in fk and leaf in _ZERO_SAMPLE_STAT_LEAVES:
                parent_n_key = fk.rsplit(".", 1)[0] + ".n"
                if parent_n_key in flat_rk and int(round(flat_rk[parent_n_key])) <= 0:
                    continue
            canon = _match_raw_kpi_alias(fk)
            if canon is not None and canon not in out:
                out[canon] = round(fv, 6)
            elif canon is None:
                out[f"ext.{fk}"] = round(fv, 6)

        if "kpi2_e_drift_mu_dpm" in out and "kpi2_e_drift_sigma_dpm" in out:
            out.setdefault(
                "kpi2_e_drift_rms_dpm",
                round(math.hypot(out["kpi2_e_drift_mu_dpm"], out["kpi2_e_drift_sigma_dpm"]), 4),
            )

        fp_parts = (
            "kpi8_slip_unmatched_triggers",
            "kpi8_recenter_fp_on_freeze",
            "kpi8_shift_rising_events",
            "kpi8_swap_rising_events",
        )
        if any(k in out for k in fp_parts):
            out.setdefault(
                "kpi8_false_alarm_count",
                float(sum(out.get(k, 0.0) for k in fp_parts)),
            )

    # Populate canonical KPI-1, KPI-5, KPI-11 fallbacks whenever not supplied by raw_kpis.
    ey_c = rec_summary.get("e_yaw_causal") or {}
    if ey_c.get("n_samples", 0) > 0:
        out.setdefault("kpi1_e_yaw_causal_mu_deg", round(float(ey_c.get("mu", 0.0)), 4))
        out.setdefault("kpi1_e_yaw_causal_sigma_deg", round(float(ey_c.get("worst_slot_sigma", ey_c.get("sigma", 0.0))), 4))
        out.setdefault("kpi1_e_yaw_causal_p95_deg", round(float(ey_c.get("worst_slot_p95", ey_c.get("p95", 0.0))), 4))
        out.setdefault("kpi1_e_yaw_causal_max_deg", round(float(ey_c.get("worst_slot_max", ey_c.get("max", 0.0))), 4))

    ey_u = rec_summary.get("e_yaw_upright") or {}
    if ey_u.get("n_samples", 0) > 0:
        out.setdefault("kpi1_e_yaw_upright_mu_deg", round(float(ey_u.get("mu", 0.0)), 4))
        out.setdefault("kpi1_e_yaw_upright_sigma_deg", round(float(ey_u.get("worst_slot_sigma", ey_u.get("sigma", 0.0))), 4))
        out.setdefault("kpi1_e_yaw_upright_p95_deg", round(float(ey_u.get("worst_slot_p95", ey_u.get("p95", 0.0))), 4))
        out.setdefault("kpi1_e_yaw_upright_max_deg", round(float(ey_u.get("worst_slot_max", ey_u.get("max", 0.0))), 4))

    ey_obs = rec_summary.get("err_deg_obs_y") or {}
    if ey_obs:
        out.setdefault("kpi1_obs_yaw_mean_deg", round(float(ey_obs.get("mean", 0.0)), 4))
        out.setdefault("kpi1_obs_yaw_p95_deg", round(float(ey_obs.get("p95", 0.0)), 4))
        out.setdefault("kpi1_obs_yaw_max_deg", round(float(ey_obs.get("max", 0.0)), 4))

    eb_deg = rec_summary.get("err_deg_body") or rec_summary.get("err_deg") or {}
    if eb_deg:
        out.setdefault("kpi5_pose_body_mean_deg", round(float(eb_deg.get("mean", 0.0)), 4))
        out.setdefault("kpi5_pose_body_p95_deg", round(float(eb_deg.get("p95", 0.0)), 4))
        out.setdefault("kpi5_pose_body_max_deg", round(float(eb_deg.get("max", 0.0)), 4))

    et_deg = rec_summary.get("err_tilt_deg") or {}
    if et_deg:
        out.setdefault("kpi5_tilt_p95_deg", round(float(et_deg.get("p95", 0.0)), 4))

    eb_mm = rec_summary.get("err_mm_body") or rec_summary.get("err_mm") or {}
    if eb_mm:
        out.setdefault("kpi5_pose_body_mean_cm", round(float(eb_mm.get("mean", 0.0)) / 10.0, 4))
        out.setdefault("kpi5_pose_body_p95_cm", round(float(eb_mm.get("p95", 0.0)) / 10.0, 4))
        out.setdefault("kpi5_pose_body_max_cm", round(float(eb_mm.get("max", 0.0)) / 10.0, 4))

    out.setdefault(
        "kpi11_nan_count",
        float(int(rec_summary.get("live_nan_count", 0)) + int(rec_summary.get("ref_nan_count", 0))),
    )
    out.setdefault("kpi11_max_live_stretch_mm", round(float(rec_summary.get("live_internal_stretch_mm", 0.0)), 6))
    out.setdefault("kpi11_max_ref_stretch_mm", round(float(rec_summary.get("ref_max_stretch_mm", 0.0)), 6))
    out.setdefault("kpi11_unexplained_flips", float(len(rec_summary.get("unexplained_flips", []))))
    out.setdefault("kpi11_unexplained_lockups", float(len(rec_summary.get("unexplained_lockups", []))))
    out.setdefault("kpi11_unexplained_spikes", float(rec_summary.get("n_unexplained_spike_windows", 0)))
    if "n_unexplained_causal_yaw_windows" in rec_summary:
        unexp_yaw_val = float(rec_summary["n_unexplained_causal_yaw_windows"])
    elif (
        isinstance(rk, dict)
        and isinstance(rk.get("pillar_b"), dict)
        and isinstance(rk["pillar_b"].get("yaw_walk"), dict)
    ):
        yw = rk["pillar_b"]["yaw_walk"]
        mw_list = yw.get("missed_windows") or []
        n_w = int(yw.get("n_windows", 0) or 0)
        n_l = int(yw.get("n_locked", 0) or 0)
        unexp_yaw_val = float(max(len(mw_list), max(0, n_w - n_l)))
    else:
        unexp_yaw_val = 0.0
    out.setdefault("kpi11_unexplained_causal_yaw", unexp_yaw_val)
    t1 = rec_summary.get("top1_ranked")
    top1_unexp = 1.0 if (t1 is not None and not t1.get("forensic", {}).get("has_known_cause", True)) else 0.0
    out.setdefault("kpi11_unexplained_top1", top1_unexp)
    out.setdefault("kpi11_n_step_ge_40deg", float(rec_summary.get("n_live_step_ge_40deg_no_rc", 0)))
    out.setdefault("kpi11_max_live_step_deg", round(float(rec_summary.get("max_live_step_deg_no_rc", 0.0)), 4))
    return out


def _aggregate_metric_values(vals: list[float], agg: str) -> float:
    """Aggregate per-recording values across a corpus according to metric semantics."""
    if not vals:
        return 0.0
    if agg == "sum":
        return float(sum(vals))
    if agg == "max":
        return float(max(vals))
    if agg == "max_abs":
        return float(max(vals, key=lambda v: abs(v)))
    if agg == "min":
        return float(min(vals))
    return float(sum(vals) / len(vals))


def aggregate_corpus_kpis(scan_results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate normalized per-recording KPIs across all scanned recordings."""
    per_key_vals: dict[str, list[float]] = {}
    for rec in scan_results:
        kpis = rec.get("kpis")
        if not isinstance(kpis, dict):
            kpis = extract_recording_kpis(rec, rec.get("raw_kpis"))
        for k, v in kpis.items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                per_key_vals.setdefault(k, []).append(float(v))

    agg_out: dict[str, dict[str, Any]] = {}
    for k in sorted(per_key_vals.keys()):
        spec = _infer_kpi_spec(k)
        vals = per_key_vals[k]
        agg_val = _aggregate_metric_values(vals, spec["agg"])
        agg_out[k] = {
            "kpi": spec["kpi"],
            "label": spec["label"],
            "unit": spec["unit"],
            "agg": spec["agg"],
            "n_recordings": len(vals),
            "value": round(agg_val, 6),
        }
    return agg_out


def build_baseline_payload(
    scan_results: list[dict[str, Any]],
    mode_name: str,
    layout: int,
    stride: int,
    ref_algo_hash: str,
    slimevr_git: dict[str, Any],
    ik_repo_git: dict[str, Any],
) -> dict[str, Any]:
    """Build a frozen-baseline JSON payload storing per-recording and corpus KPIs."""
    rec_map: dict[str, dict[str, Any]] = {}
    for r in scan_results:
        kpis = r.get("kpis")
        if not isinstance(kpis, dict):
            kpis = extract_recording_kpis(r, r.get("raw_kpis"))
        entry = {
            "recording": r["recording"],
            "label": r.get("label", short_rec_label(r["recording"])),
            "rec_id": r.get("rec_id", ""),
            "n_frames": int(r.get("n_frames", 0)),
            "dur_s": float(r.get("dur_s", 0.0)),
            "server_version": r.get("server_version", "unknown"),
            "kpis": kpis,
        }
        if "raw_kpis" in r:
            entry["raw_kpis"] = r["raw_kpis"]
        rec_map[r["recording"]] = entry

    return {
        "schema_version": 2,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode_name,
        "layout": layout,
        "stride": stride,
        "ref_algo_hash": ref_algo_hash,
        "slimevr_git": slimevr_git,
        "ik_repo_git": ik_repo_git,
        "n_recordings": len(scan_results),
        "corpus_kpis": aggregate_corpus_kpis(scan_results),
        "recordings": rec_map,
    }


def _extract_recordings_kpi_map(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Extract `{recording_name: {kpi_key: float}}` from either a frozen baseline or a scan report."""
    recs_obj = payload.get("recordings")
    out: dict[str, dict[str, float]] = {}
    if isinstance(recs_obj, dict):
        items = list(recs_obj.items())
    elif isinstance(recs_obj, list):
        items = [(str(r.get("recording", f"rec_{i}")), r) for i, r in enumerate(recs_obj) if isinstance(r, dict)]
    else:
        return out

    for rec_name, rec in items:
        if not isinstance(rec, dict):
            continue
        kpis = rec.get("kpis")
        if isinstance(kpis, dict) and kpis and all(isinstance(v, (int, float)) for v in kpis.values()):
            merged = {str(k): float(v) for k, v in kpis.items() if math.isfinite(float(v))}
        else:
            merged = extract_recording_kpis(rec, rec.get("raw_kpis"))
        out[str(rec_name)] = merged
    return out


def _metric_worsening(base_val: float, cand_val: float, direction: str) -> float:
    """Return signed worsening (>0 means candidate worsened, <0 means improved)."""
    if direction == "higher":
        return base_val - cand_val
    if direction == "abs_lower":
        return abs(cand_val) - abs(base_val)
    return cand_val - base_val


def diff_against_baseline(
    baseline_payload: dict[str, Any],
    candidate_payload: dict[str, Any],
) -> dict[str, Any]:
    """Diff candidate KPIs against a frozen baseline using tight physical deltas."""
    base_map = _extract_recordings_kpi_map(baseline_payload)
    cand_map = _extract_recordings_kpi_map(candidate_payload)
    common_recs = sorted(set(base_map.keys()) & set(cand_map.keys()))
    only_in_base = sorted(set(base_map.keys()) - set(cand_map.keys()))
    only_in_cand = sorted(set(cand_map.keys()) - set(base_map.keys()))

    if not common_recs:
        raise ValueError(
            "No overlapping recordings between frozen baseline and candidate "
            f"(baseline={len(base_map)}, candidate={len(cand_map)})."
        )

    base_keys = {k for r in common_recs for k in base_map[r].keys()}
    cand_keys = {k for r in common_recs for k in cand_map[r].keys()}
    common_keys = sorted(base_keys & cand_keys)
    new_in_cand_keys = sorted(cand_keys - base_keys)
    missing_in_cand_keys = sorted(base_keys - cand_keys)

    # First pass: evaluate per-recording deltas for every shared KPI metric.
    provisional_rows: list[dict[str, Any]] = []
    any_improved_overall = False
    for key in common_keys:
        spec = _infer_kpi_spec(key)
        direction = spec["direction"]
        reg_tol = float(spec["reg_tol"])
        rel_tol = float(spec.get("rel_tol", 0.0))
        imp_tol = float(spec["imp_tol"])
        strict_zero = bool(spec.get("strict_zero", False))
        hard_max = spec.get("hard_max")

        pairs: list[tuple[str, float, float]] = []
        for rec_name in common_recs:
            if key in base_map[rec_name] and key in cand_map[rec_name]:
                pairs.append((rec_name, base_map[rec_name][key], cand_map[rec_name][key]))
        if not pairs:
            continue

        base_agg = _aggregate_metric_values([b for _, b, _ in pairs], spec["agg"])
        cand_agg = _aggregate_metric_values([c for _, _, c in pairs], spec["agg"])
        if direction == "abs_lower":
            delta_display = abs(cand_agg) - abs(base_agg)
        else:
            delta_display = cand_agg - base_agg
        corp_worsening = _metric_worsening(base_agg, cand_agg, direction)

        reg_recs: list[dict[str, Any]] = []
        imp_recs: list[dict[str, Any]] = []
        worsened_tol_recs: list[dict[str, Any]] = []
        for rec_name, b_val, c_val in pairs:
            wors = _metric_worsening(b_val, c_val, direction)
            rec_reg_tol = max(reg_tol, rel_tol * abs(b_val))
            rec_imp_tol = max(imp_tol, 0.5 * rel_tol * abs(b_val))
            hard_breach = (strict_zero and c_val > max(0.0, b_val) + 1e-12) or (
                hard_max is not None and c_val >= float(hard_max)
            )
            rec_info = {
                "recording": rec_name,
                "label": short_rec_label(rec_name),
                "baseline": round(b_val, 4),
                "candidate": round(c_val, 4),
                "worsening": round(wors, 4),
            }
            if hard_breach or wors > rec_reg_tol + 1e-12:
                reg_recs.append(rec_info)
            elif wors < -rec_imp_tol - 1e-12:
                imp_recs.append(rec_info)
            elif wors > rec_imp_tol + 1e-12:
                worsened_tol_recs.append(rec_info)

        corp_reg_tol = max(reg_tol, rel_tol * abs(base_agg))
        corp_imp_tol = max(imp_tol, 0.5 * rel_tol * abs(base_agg))
        if imp_recs or corp_worsening < -corp_imp_tol - 1e-12:
            any_improved_overall = True

        corp_hard_breach = (strict_zero and cand_agg > max(0.0, base_agg) + 1e-12) or (
            hard_max is not None and cand_agg >= float(hard_max)
        )
        provisional_rows.append(
            {
                "key": key,
                "kpi": spec["kpi"],
                "label": spec["label"],
                "unit": spec["unit"],
                "direction": direction,
                "agg": spec["agg"],
                "n_recordings": len(pairs),
                "baseline": round(base_agg, 4),
                "candidate": round(cand_agg, 4),
                "delta": round(delta_display, 4),
                "worsening": round(corp_worsening, 4),
                "reg_tol": round(corp_reg_tol, 6),
                "imp_tol": corp_imp_tol,
                "corp_breach": bool(corp_hard_breach or corp_worsening > corp_reg_tol + 1e-12),
                "reg_recs": reg_recs,
                "imp_recs": imp_recs,
                "worsened_tol_recs": worsened_tol_recs,
            }
        )

    # Second pass: assign crisp 4-way status (IMPROVED, UNCHANGED, TRADE-OFF, REGRESSED).
    def _kpi_sort_key(row_dict: dict[str, Any]) -> tuple[int, str]:
        kpi_tag = str(row_dict.get("kpi", "KPI-99"))
        num_str = kpi_tag.removeprefix("KPI-")
        kpi_num = int(num_str) if num_str.isdigit() else 99
        return (kpi_num, str(row_dict.get("key", "")))

    provisional_rows.sort(key=_kpi_sort_key)
    rows: list[dict[str, Any]] = []
    counts = {"IMPROVED": 0, "UNCHANGED": 0, "TRADE-OFF": 0, "REGRESSED": 0}
    for row in provisional_rows:
        reg_recs = row["reg_recs"]
        imp_recs = row["imp_recs"]
        worsened_tol_recs = row["worsened_tol_recs"]
        corp_wors = row["worsening"]
        imp_tol = row["imp_tol"]

        if reg_recs or row["corp_breach"]:
            status = "REGRESSED"
        elif imp_recs and (worsened_tol_recs or corp_wors > imp_tol + 1e-12):
            status = "TRADE-OFF"
        elif (worsened_tol_recs or corp_wors > imp_tol + 1e-12) and any_improved_overall:
            status = "TRADE-OFF"
        elif imp_recs or corp_wors < -imp_tol - 1e-12:
            status = "IMPROVED"
        else:
            status = "UNCHANGED"

        counts[status] += 1
        provenance_parts: list[str] = []
        if reg_recs:
            worst_r = max(reg_recs, key=lambda x: x["worsening"])
            provenance_parts.append(
                f"regressed:{worst_r['label']}({worst_r['baseline']}->{worst_r['candidate']})"
            )
        if imp_recs:
            best_i = min(imp_recs, key=lambda x: x["worsening"])
            provenance_parts.append(
                f"improved:{best_i['label']}({best_i['baseline']}->{best_i['candidate']})"
            )
        if worsened_tol_recs and not reg_recs:
            worst_w = max(worsened_tol_recs, key=lambda x: x["worsening"])
            provenance_parts.append(
                f"tradeoff:{worst_w['label']}({worst_w['baseline']}->{worst_w['candidate']})"
            )
        elif status == "TRADE-OFF" and not reg_recs and corp_wors > imp_tol + 1e-12:
            provenance_parts.append(f"tradeoff:corpus({row['baseline']}->{row['candidate']})")

        rows.append(
            {
                "key": row["key"],
                "kpi": row["kpi"],
                "label": row["label"],
                "unit": row["unit"],
                "direction": row["direction"],
                "agg": row["agg"],
                "n_recordings": row["n_recordings"],
                "baseline": row["baseline"],
                "candidate": row["candidate"],
                "delta": row["delta"],
                "reg_tol": row["reg_tol"],
                "status": status,
                "provenance": ", ".join(provenance_parts) if provenance_parts else "-",
                "regressed_recordings": reg_recs[:10],
                "improved_recordings": imp_recs[:10],
                "tradeoff_recordings": worsened_tol_recs[:10],
            }
        )

    has_missing_recordings = bool(only_in_base)
    has_regression = counts["REGRESSED"] > 0 or has_missing_recordings
    if counts["REGRESSED"] > 0:
        overall_verdict = "REGRESSED"
    elif has_missing_recordings:
        overall_verdict = "INCOMPLETE"
    elif counts["TRADE-OFF"] > 0:
        overall_verdict = "TRADE-OFF"
    elif counts["IMPROVED"] > 0:
        overall_verdict = "IMPROVED"
    else:
        overall_verdict = "UNCHANGED"

    return {
        "schema_version": 2,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": overall_verdict,
        "has_regression": has_regression,
        "has_missing_recordings": has_missing_recordings,
        "n_common_recordings": len(common_recs),
        "common_recordings": common_recs,
        "only_in_baseline": only_in_base,
        "missing_baseline_recordings": only_in_base,
        "only_in_candidate": only_in_cand,
        "new_kpi_keys_in_candidate": new_in_cand_keys,
        "missing_kpi_keys_in_candidate": missing_in_cand_keys,
        "counts": counts,
        "rows": rows,
    }


def format_baseline_diff_table(diff_report: dict[str, Any]) -> str:
    """Render a crisp terminal KPI Pareto diff table against the frozen baseline."""
    hdr = (
        "KPI    | Metric                     | Unit  | Base     | Cand     | Delta     | "
        "Tol    | Status     | Provenance"
    )
    sep = "-" * len(hdr)
    lines = [
        (
            f"[BaselineDiff] Verdict={diff_report['verdict']} | "
            f"MatchedRecs={diff_report['n_common_recordings']} | "
            f"IMPROVED={diff_report['counts']['IMPROVED']} "
            f"UNCHANGED={diff_report['counts']['UNCHANGED']} "
            f"TRADE-OFF={diff_report['counts']['TRADE-OFF']} "
            f"REGRESSED={diff_report['counts']['REGRESSED']}"
        ),
        hdr,
        sep,
    ]
    for row in diff_report["rows"]:
        delta_s = f"{row['delta']:+9.3f}"
        tol_s = f"{row['reg_tol']:6.3f}"
        lines.append(
            f"{row['kpi']:6s} | {row['label'][:26]:26s} | {row['unit'][:5]:5s} | "
            f"{row['baseline']:8.3f} | {row['candidate']:8.3f} | {delta_s} | "
            f"{tol_s} | {row['status']:10s} | {row['provenance']}"
        )
    if diff_report["only_in_baseline"]:
        miss_labels = ", ".join(short_rec_label(r) for r in diff_report["only_in_baseline"][:10])
        suffix = "..." if len(diff_report["only_in_baseline"]) > 10 else ""
        lines.append(
            f"  [FAIL] Missing baseline recordings in candidate ({len(diff_report['only_in_baseline'])}): "
            f"{miss_labels}{suffix}"
        )
    if diff_report["only_in_candidate"]:
        lines.append(
            f"  [Note] New candidate recordings absent from baseline: {len(diff_report['only_in_candidate'])}"
        )
    return "\n".join(lines)


def format_gate_table(records: list[dict[str, Any]]) -> str:
    """Render concise continuous spike scan summary table."""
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


def _cap_workers_for_memory(
    requested: int | None,
    n_tasks: int,
    phase: str,
    max_speed: bool = False,
    bin_sizes_mb: list[float] | None = None,
) -> int:
    workers, _ = compute_safe_worker_cap(
        requested=requested,
        n_tasks=n_tasks,
        phase=phase,
        max_speed=max_speed,
        bin_sizes_mb=bin_sizes_mb,
    )
    return workers


def _payload_gate_clean(cand_payload: dict[str, Any]) -> bool:
    """Check whether a candidate scan report or baseline JSON satisfies `gate_clean` invariants."""
    if "verdict" in cand_payload and str(cand_payload["verdict"]) != "CLEAN":
        return False
    summary = cand_payload.get("summary")
    if isinstance(summary, dict):
        if int(summary.get("live_nan_count", 0) or 0) > 0:
            return False
        if int(summary.get("ref_nan_count", 0) or 0) > 0:
            return False
        if float(summary.get("max_live_internal_stretch_mm", 0.0) or 0.0) >= STRETCH_GATE_MM:
            return False
        if float(summary.get("max_ref_stretch_mm", 0.0) or 0.0) >= STRETCH_GATE_MM:
            return False
        for z_key in (
            "unexplained_flips",
            "unexplained_lockups",
            "unexplained_spikes",
            "unexplained_causal_yaw",
            "unexplained_top1",
        ):
            if int(summary.get(z_key, 0) or 0) > 0:
                return False

    cand_map = _extract_recordings_kpi_map(cand_payload)
    for rec_kpis in cand_map.values():
        if float(rec_kpis.get("kpi11_nan_count", 0.0)) > 0.0:
            return False
        if float(rec_kpis.get("kpi11_max_live_stretch_mm", 0.0)) >= STRETCH_GATE_MM:
            return False
        if float(rec_kpis.get("kpi11_max_ref_stretch_mm", 0.0)) >= STRETCH_GATE_MM:
            return False
        for k_zero in (
            "kpi11_unexplained_flips",
            "kpi11_unexplained_lockups",
            "kpi11_unexplained_spikes",
            "kpi11_unexplained_causal_yaw",
            "kpi11_unexplained_top1",
        ):
            if float(rec_kpis.get(k_zero, 0.0)) > 0.0:
                return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Permanent Full-Corpus Continuous Live-vs-Reference & KPI Diff Gate"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--all",
        action="store_true",
        help="Auto-discover and run all captures in sessions_highrate/ including 044516 & 074153 (default).",
    )
    mode.add_argument("--quick", action="store_true", help="Run 4 flagship recordings.")
    ap.add_argument(
        "--recordings",
        nargs="+",
        default=None,
        help="Recording IDs/substrings/paths (space- or comma-separated).",
    )
    ap.add_argument(
        "--curated-only",
        action="store_true",
        help="Restrict --all strictly to recordings listed in events.csv.",
    )
    ap.add_argument(
        "--include-uncurated",
        action="store_true",
        help="Deprecated compatibility flag (all sessions_highrate/ captures are included by default).",
    )
    ap.add_argument("--layout", type=int, default=9, choices=(9, 6), help="Tracker layout (default: 9).")
    ap.add_argument("--stride", type=int, default=1, help="Replay frame stride (default: 1).")
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Max parallel workers (default: auto cross-platform CPU/RAM/VRAM guardrail).",
    )
    ap.add_argument(
        "--max-speed",
        action="store_true",
        help="Bypass 6 GB RAM/VRAM headroom throttle and use full Windows logical cores / Linux (cpus - 1).",
    )
    ap.add_argument("--top-k", type=int, default=12, help="Top-K anomaly windows retained per recording.")
    ap.add_argument("--cache-only", action="store_true", help="Pre-cache and verify .ref.npz files only.")
    ap.add_argument("--force-ref", action="store_true", help="Force rebuild all selected .ref.npz caches.")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help=f"Reference cache dir (default: {DEFAULT_CACHE_DIR}).")
    ap.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR, help=f"Sessions dir (default: {DEFAULT_SESSIONS_DIR}).")
    ap.add_argument("--events", type=Path, default=DEFAULT_EVENTS, help=f"Events CSV path (default: {DEFAULT_EVENTS}).")
    ap.add_argument("--jar", type=Path, default=DEFAULT_JAR, help=f"Compiled slimevr.jar path (default: {DEFAULT_JAR}).")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional output JSON report path.")
    ap.add_argument("--freeze-baseline", type=Path, default=None, help="Write frozen KPI baseline JSON to this path.")
    ap.add_argument("--diff-baseline", type=Path, default=None, help="Diff candidate KPIs against frozen baseline JSON.")
    ap.add_argument("--diff-json-out", type=Path, default=None, help="Optional output path for standalone JSON diff table.")
    ap.add_argument("--candidate-json", type=Path, default=None, help="Optional pre-computed candidate report/baseline JSON for offline --diff-baseline.")
    args = ap.parse_args(argv)

    if args.candidate_json is not None and args.diff_baseline is None:
        print("[RefSpikeGate] ERROR: --candidate-json requires --diff-baseline.", file=sys.stderr)
        return 2

    # Fast offline diff path when --candidate-json and --diff-baseline are supplied without --cache-only.
    if args.candidate_json is not None and not args.cache_only:
        base_payload = json.loads(resolve_input_path(args.diff_baseline).read_text(encoding="utf-8"))
        cand_payload = json.loads(resolve_input_path(args.candidate_json).read_text(encoding="utf-8"))
        diff_report = diff_against_baseline(base_payload, cand_payload)
        cand_gate_clean = _payload_gate_clean(cand_payload)
        diff_report["candidate_gate_clean"] = cand_gate_clean
        print(format_baseline_diff_table(diff_report))
        if not cand_gate_clean:
            print("[RefSpikeGate] FAIL: Candidate JSON failed gate_clean invariants.", file=sys.stderr)
        diff_out = args.diff_json_out
        if diff_out is not None:
            diff_out.parent.mkdir(parents=True, exist_ok=True)
            diff_out.write_text(json.dumps(diff_report, indent=2) + "\n", encoding="ascii")
            print(f"[RefSpikeGate] Saved JSON diff -> {diff_out}")
        return 0 if (cand_gate_clean and not diff_report["has_regression"] and not diff_report["only_in_baseline"]) else 1

    sessions_dir = resolve_input_path(args.sessions_dir)
    events_path = resolve_input_path(args.events)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jar_path = resolve_input_path(args.jar) if args.jar != DEFAULT_JAR else DEFAULT_JAR

    include_uncurated = True if args.include_uncurated else (not args.curated_only)
    rec_paths, mode_name = discover_curated_recordings(
        sessions_dir=sessions_dir,
        events_path=events_path,
        quick=args.quick,
        patterns=args.recordings,
        include_uncurated=include_uncurated,
    )
    # Sort largest-first for optimal parallel load balance (print chronologically at end)
    rec_paths_work = sorted(rec_paths, key=lambda p: p.stat().st_size, reverse=True)
    bin_sizes_mb = [p.stat().st_size / (1024.0 * 1024.0) for p in rec_paths_work]
    cur_hash = compute_ref_algo_hash()

    t_wall0 = time.perf_counter()
    n_cache_workers, cache_res_info = compute_safe_worker_cap(
        requested=args.workers,
        n_tasks=len(rec_paths_work),
        phase="cache",
        max_speed=bool(args.max_speed),
        bin_sizes_mb=bin_sizes_mb,
    )
    ram_s = (
        f"ram={cache_res_info['avail_ram_gb']:.1f}/{cache_res_info['total_ram_gb']:.1f}GB"
        if cache_res_info["avail_ram_gb"] is not None
        else "ram=unknown"
    )
    vram_s = (
        f"vram={cache_res_info['avail_vram_gb']:.1f}/{cache_res_info['total_vram_gb']:.1f}GB"
        if cache_res_info["avail_vram_gb"] is not None
        else "vram=n/a"
    )
    print(
        f"[RefSpikeGate] Mode={mode_name} | Recordings={len(rec_paths)} | "
        f"ref_algo_hash={cur_hash[:12]} | cache_workers={n_cache_workers} "
        f"(cpu_cap={cache_res_info['cpu_cap']}/{cache_res_info['effective_cpus']}, "
        f"{ram_s}, {vram_s}, max_speed={args.max_speed})"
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
    cache_struct_ok = tot_ref_nans == 0 and max_ref_stretch < STRETCH_GATE_MM
    if not cache_struct_ok:
        print("[RefSpikeGate] FAIL: Reference cache invariant violation!", file=sys.stderr)
        if args.freeze_baseline is not None:
            print("[RefSpikeGate] ERROR: Refusing to freeze baseline due to reference cache failure.", file=sys.stderr)
        return 2

    if args.cache_only:
        diff_report_cache: dict[str, Any] | None = None
        cache_gate_clean = cache_struct_ok
        if args.freeze_baseline is not None or (args.diff_baseline is not None and args.candidate_json is None):
            rec_name_by_stem = {p.stem: p.name for p in rec_paths}
            cache_scan_results: list[dict[str, Any]] = []
            for cr in cache_results:
                c_stem = Path(cr["cache_file"]).name.removesuffix(".ref.npz")
                rec_name = rec_name_by_stem.get(c_stem, cr["rec_id"])
                cache_scan_results.append({
                    "recording": rec_name,
                    "label": short_rec_label(rec_name),
                    "rec_id": cr["rec_id"],
                    "n_frames": int(cr["n_frames"]),
                    "dur_s": float(cr["dur_s"]),
                    "server_version": "cache_only",
                    "ref_nan_count": int(cr["nan_count"]),
                    "live_nan_count": 0,
                    "ref_max_stretch_mm": round(float(cr["max_bone_stretch_mm"]), 6),
                    "live_internal_stretch_mm": 0.0,
                    "kpis": {
                        "kpi11_nan_count": float(cr["nan_count"]),
                        "kpi11_max_ref_stretch_mm": round(float(cr["max_bone_stretch_mm"]), 6),
                    },
                })
            cache_scan_results.sort(key=lambda x: x["recording"])
            cache_baseline_payload = build_baseline_payload(
                scan_results=cache_scan_results,
                mode_name=f"{mode_name}_cache_only",
                layout=args.layout,
                stride=args.stride,
                ref_algo_hash=cur_hash,
                slimevr_git=git_info(DEFAULT_SLIMEVR_DIR),
                ik_repo_git=git_info(PROJ_ROOT),
            )
            if args.freeze_baseline is not None:
                args.freeze_baseline.parent.mkdir(parents=True, exist_ok=True)
                args.freeze_baseline.write_text(
                    json.dumps(cache_baseline_payload, indent=2) + "\n",
                    encoding="ascii",
                )
                print(f"[RefSpikeGate] Froze cache-only baseline KPI snapshot -> {args.freeze_baseline}")
        else:
            cache_baseline_payload = None

        if args.diff_baseline is not None:
            base_payload = json.loads(resolve_input_path(args.diff_baseline).read_text(encoding="utf-8"))
            if args.candidate_json is not None:
                cand_payload = json.loads(resolve_input_path(args.candidate_json).read_text(encoding="utf-8"))
                cache_gate_clean = cache_struct_ok and _payload_gate_clean(cand_payload)
            else:
                cand_payload = cache_baseline_payload
            assert cand_payload is not None
            diff_report_cache = diff_against_baseline(base_payload, cand_payload)
            diff_report_cache["candidate_gate_clean"] = cache_gate_clean
            print()
            print(format_baseline_diff_table(diff_report_cache))
            if not cache_gate_clean:
                print("[RefSpikeGate] FAIL: Candidate failed gate_clean invariants.", file=sys.stderr)
            diff_out = args.diff_json_out
            if diff_out is None and args.json_out is None:
                diff_out = cache_dir.parent / "ref_spike_gate_diff.json"
            if diff_out is not None:
                diff_out.parent.mkdir(parents=True, exist_ok=True)
                diff_out.write_text(json.dumps(diff_report_cache, indent=2) + "\n", encoding="ascii")
                print(f"[RefSpikeGate] Saved JSON diff -> {diff_out}")

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            cache_out_payload: dict[str, Any] = {
                "schema_version": 2,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "mode": f"{mode_name}_cache_only",
                "ref_algo_hash": cur_hash,
                "verdict": "CLEAN" if cache_gate_clean else "SPIKE-FOUND",
                "cache_wall_s": round(cache_wall_s, 3),
                "cache_records": cache_results,
            }
            if diff_report_cache is not None:
                cache_out_payload["baseline_diff"] = diff_report_cache
            args.json_out.write_text(json.dumps(cache_out_payload, indent=2) + "\n", encoding="ascii")

        if diff_report_cache is not None:
            return (
                0
                if (
                    cache_gate_clean
                    and not diff_report_cache["has_regression"]
                    and not diff_report_cache["only_in_baseline"]
                )
                else 1
            )
        return 0 if cache_struct_ok else 1

    # Phase 2: Compile EtalonReplayRunner once, then run continuous live-vs-ref spike scan
    if not jar_path.is_file():
        raise FileNotFoundError(f"Compiled slimevr.jar not found: {jar_path}")
    javac_path, _, _ = find_jdk_tools(DEFAULT_SLIMEVR_DIR)
    ensure_runner_compiled(DEFAULT_RUNNER_JAVA, jar_path, DEFAULT_JAVA_CLASS_CACHE, javac_path)

    n_scan_workers, scan_res_info = compute_safe_worker_cap(
        requested=args.workers,
        n_tasks=len(rec_paths_work),
        phase="scan",
        max_speed=bool(args.max_speed),
        bin_sizes_mb=bin_sizes_mb,
    )
    print(
        f"[RefSpikeGate] Phase 2 Live-vs-Reference Scan: layout={args.layout}T stride={args.stride} "
        f"workers={n_scan_workers} (ram_cap={scan_res_info['ram_cap']}, "
        f"est_rss={scan_res_info['est_ram_per_worker_gb']}GB) jar={jar_path}"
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
                f"anom={sr['n_anom_windows']} | unexpYaw={sr['n_unexplained_causal_yaw_windows']} | "
                f"unexpFlip={len(sr['unexplained_flips'])} | unexpLock={len(sr['unexplained_lockups'])} | "
                f"{sr['total_wall_s']:.1f}s"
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
    tot_unexplained_causal_yaw = sum(r["n_unexplained_causal_yaw_windows"] for r in scan_results)

    struct_ok = (
        tot_live_nan == 0
        and tot_ref_nan == 0
        and max_live_stretch < STRETCH_GATE_MM
        and max_ref_stretch < STRETCH_GATE_MM
    )
    gate_clean = (
        struct_ok
        and tot_unexp_flips == 0
        and tot_unexp_lockups == 0
        and tot_unexplained_top1 == 0
        and tot_unexplained_spikes == 0
        and tot_unexplained_causal_yaw == 0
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
        f"unexplainedSpikes={tot_unexplained_spikes} unexplainedCausalYaw={tot_unexplained_causal_yaw} "
        f"unexplainedTop1={tot_unexplained_top1} totalAnom={tot_anom} | "
        f"cacheWall={cache_wall_s:.2f}s scanWall={scan_wall_s:.2f}s totalWall={total_wall_s:.2f}s"
    )

    slimevr_git = git_info(DEFAULT_SLIMEVR_DIR)
    ik_repo_git = git_info(PROJ_ROOT)
    corpus_kpis = aggregate_corpus_kpis(scan_results)

    baseline_payload = build_baseline_payload(
        scan_results=scan_results,
        mode_name=mode_name,
        layout=args.layout,
        stride=args.stride,
        ref_algo_hash=cur_hash,
        slimevr_git=slimevr_git,
        ik_repo_git=ik_repo_git,
    )

    if args.freeze_baseline is not None:
        if struct_ok:
            args.freeze_baseline.parent.mkdir(parents=True, exist_ok=True)
            args.freeze_baseline.write_text(
                json.dumps(baseline_payload, indent=2) + "\n",
                encoding="ascii",
            )
            print(f"[RefSpikeGate] Froze baseline KPI snapshot -> {args.freeze_baseline}")
        else:
            print(
                "[RefSpikeGate] ERROR: Refusing to freeze baseline due to structural NaN/stretch failure "
                f"(liveNaN={tot_live_nan}, refNaN={tot_ref_nan}, "
                f"maxLiveStretch={max_live_stretch:.6f}mm, maxRefStretch={max_ref_stretch:.6f}mm).",
                file=sys.stderr,
            )

    diff_report: dict[str, Any] | None = None
    if args.diff_baseline is not None:
        base_path = resolve_input_path(args.diff_baseline)
        base_payload = json.loads(base_path.read_text(encoding="utf-8"))
        diff_report = diff_against_baseline(base_payload, baseline_payload)
        diff_report["candidate_gate_clean"] = gate_clean
        print()
        print(format_baseline_diff_table(diff_report))
        if not gate_clean:
            print(
                f"[RefSpikeGate] FAIL: Candidate failed gate_clean invariants (verdict={verdict}).",
                file=sys.stderr,
            )
        diff_out = args.diff_json_out
        if diff_out is None and args.json_out is None:
            diff_out = cache_dir.parent / "ref_spike_gate_diff.json"
        if diff_out is not None:
            diff_out.parent.mkdir(parents=True, exist_ok=True)
            diff_out.write_text(json.dumps(diff_report, indent=2) + "\n", encoding="ascii")
            print(f"[RefSpikeGate] Saved JSON diff -> {diff_out}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": 2,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode_name,
            "layout": args.layout,
            "stride": args.stride,
            "ref_algo_hash": cur_hash,
            "verdict": verdict,
            "slimevr_git": slimevr_git,
            "ik_repo_git": ik_repo_git,
            "resource_guardrails": {
                "cache": cache_res_info,
                "scan": scan_res_info,
            },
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
                "unexplained_causal_yaw": tot_unexplained_causal_yaw,
                "unexplained_top1": tot_unexplained_top1,
                "total_anom_windows": tot_anom,
            },
            "corpus_kpis": corpus_kpis,
            "cache_records": cache_results,
            "recordings": scan_results,
        }
        if diff_report is not None:
            payload["baseline_diff"] = diff_report
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
        print(f"[RefSpikeGate] Saved JSON report -> {args.json_out}")

    if diff_report is not None:
        return (
            0
            if (
                gate_clean
                and not diff_report["has_regression"]
                and not diff_report["only_in_baseline"]
            )
            else 1
        )
    if args.freeze_baseline is not None:
        return 0 if struct_ok else 1
    return 0 if gate_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
