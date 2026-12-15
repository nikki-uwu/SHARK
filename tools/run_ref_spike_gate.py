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
  python tools/run_ref_spike_gate.py --all --layout 9 --mode both
  python tools/run_ref_spike_gate.py --recordings 044516 074153 --layout 9
  python tools/run_ref_spike_gate.py --all --mode both --freeze-baseline etalon/baseline_shark_v2.json --freeze-baseline-eq0 etalon/baseline_shark_v2_eq0.json
  python tools/run_ref_spike_gate.py --all --mode both --diff-baseline etalon/baseline_shark_v2.json --diff-baseline-eq0 etalon/baseline_shark_v2_eq0.json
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
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import ctypes
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any
import zipfile

import numpy as np
from numpy.lib import format as npfmt

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from compare_live_vs_reference import (  # noqa: E402
    DEFAULT_ETALON_CLASS_CACHE,
    DEFAULT_ETALON_RUNNER_JAVA,
    DEFAULT_REF_SEEDED_CLASS_CACHE,
    DEFAULT_REF_SEEDED_RUNNER_JAVA,
    _install_sigterm_handler,
    _load_events_for_recording,
    compare_live_and_reference,
    compute_bone_snr_masks,
    ensure_java_runner_compiled,
    run_live_jar_eq0_replay,
    run_live_jar_replay,
)
from continuous_curve_eval import (  # noqa: E402
    build_equalize_seed_from_ref,
    diff_continuous_curve_reports,
    format_continuous_diff_table,
)
from forensic_reconstruct import RAD2DEG, geodesic_deg, q_to_mat  # noqa: E402
import offline_pose_reconstructor as _opr  # noqa: E402
import ref_cache_lookup as _rcl  # noqa: E402
from offline_pose_reconstructor import (  # noqa: E402
    BONE_NAMES,
    BONE_TO_IMU,
    DEFAULT_CACHE_DIR,
    compute_ref_algo_hash,
    load_or_build_reference,
)
from run_etalon_check import (  # noqa: E402
    DEFAULT_EVENTS,
    DEFAULT_JAR,
    DEFAULT_SESSIONS_DIR,
    DEFAULT_SLIMEVR_DIR,
    LONG_CLIP_FRAME_THRESH,
    QUICK_TAGS,
    assign_homogeneous_replay_threads,
    build_spark_partitioned_plan,
    discover_linux_big_little_cpus,
    estimate_slimebin_frames,
    find_jdk_tools,
    git_info,
    resolve_input_path,
    short_rec_label,
)

DEFAULT_BASELINE_PATH = PROJ_ROOT / "etalon" / "baseline_shark_v2.json"
DEFAULT_BASELINE_EQ0_PATH = PROJ_ROOT / "etalon" / "baseline_shark_v2_eq0.json"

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

# Minimal .ref.npz keys consumed by Phase 2 gate pipeline (saves ~45-53% ref memory).
GATE_PHASE2_REF_KEYS = frozenset({
    "slot_present",
    "t_s",
    "dt",
    "rc",
    "fresh",
    "bad_global",
    "pause_tracking",
    "unobservable_mask",
    "propped_lying_mask",
    "native_pos",
    "native_rot",
    "native_connected",
    "native_age_ms",
    "imu_raw_rot",
    "imu_adj_rot",
    "imu_connected",
    "imu_age_ms",
    "L_mount_ref",
    "psi_seg_rad",
    "spine_w_sm",
    "spine_floor_gain",
    "u_ch_vec",
    "seg_id",
    "m_ref_deg",
    "u_hat",
    "yaw_drift_deg",
    "sigma_yaw_deg",
    "dcs_w",
    "bone_head_pos",
    "bone_tail_pos",
    "bone_rot",
    "bone_ang_vel_deg_s",
    "bone_expected_lens",
    "obs_yaw",
    "obs_mount",
    "obs_strap",
    "obs_pose",
    "is_upright_obs",
    "is_sit_chair",
    "is_kneel",
    "is_lying",
})

_EQ0_SEED_REF_KEYS = frozenset({
    "slot_present",
    "t_s",
    "rc",
    "yaw_drift_deg",
    "sigma_yaw_deg",
    "u_hat",
    "u_ch_vec",
    "m_ref_deg",
    "psi_seg_rad",
    "is_upright_obs",
    "native_pos",
    "seg_id",
    "spine_w_sm",
    "spine_floor_gain",
    "L_mount_ref",
    "imu_raw_rot",
    "imu_adj_rot",
    "imu_connected",
})

_SHORT_MAP_CAUSE: dict[str, int] = {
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
_BONE_NAME_TO_IDX: dict[str, int] = {b: i for i, b in enumerate(BONE_NAMES)}

# Cross-platform resource guardrail defaults (enforced in both default and --max-speed modes).
# Strictly keep >= 10.0 GB RAM free on default (>= 8.0 GB on --max-speed) and >= 6.0 GB VRAM free.
RESERVE_RAM_GB = 10.0
RESERVE_VRAM_GB = 10.0
DEFAULT_PER_WORKER_RAM_GB = {
    "cache": 5.0,
    "scan": 4.0,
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
        return max(2.0, min(16.0, 1.5 + 0.016 * max(0.0, bin_mb)))
    # Post-P4 selective mmap + load-after-Java + deduplicated invariants cuts peak commit ~52%.
    return max(1.0, min(6.5, 0.7 + 0.0062 * max(0.0, bin_mb)))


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
      - CPU: leaves >= 2 physical cores free (`max(1, effective_cpus - 4)` on Windows SMT,
        strictly `>= 2` physical cores free on Linux/Spark without double-subtracting taskset).
      - RAM: reserves >= max(10.0, reserve_ram_gb) GB free and caps workers from peak RAM estimates.
      - VRAM: if `nvidia-smi` reports numeric free VRAM, reserves >= max(6.0, reserve_vram_gb) GB free.

    When `max_speed` is True:
      - CPU: still leaves >= 1 physical core free (`max(1, effective_cpus - 2)` on Windows SMT,
        strictly `>= 2` cores free on Linux/Spark without double-subtracting taskset).
      - RAM: ALWAYS enforces >= max(8.0, reserve_ram_gb) GB free (never bypassed).
      - VRAM: ALWAYS enforces >= 6.0 GB free VRAM (never bypassed).
    """
    res = resources if resources is not None else get_system_resources()
    os_name = str(res.get("os_name", os.name))
    logical_cpus = max(1, int(res.get("logical_cpus") or 1))
    effective_cpus = max(1, int(res.get("effective_cpus") or logical_cpus))
    n_tasks_eff = max(1, int(n_tasks))

    if os_name == "nt":
        cpu_cap = max(1, effective_cpus - 2) if max_speed else max(1, effective_cpus - 4)
    else:
        # Strictly keep >= 2 physical cores free on Linux/Spark without double-subtracting taskset.
        already_reserved = max(0, logical_cpus - effective_cpus)
        need_reserve = max(0, 2 - already_reserved)
        cpu_cap = max(1, effective_cpus - need_reserve)

    eff_reserve_ram = max(8.0, float(reserve_ram_gb)) if max_speed else max(10.0, float(reserve_ram_gb))
    eff_reserve_vram = (
        6.0
        if (max_speed and float(reserve_vram_gb) == RESERVE_VRAM_GB)
        else max(6.0, float(reserve_vram_gb))
    )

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

    default_est_gb = DEFAULT_PER_WORKER_RAM_GB.get(phase, 4.0)
    est_ram_per_worker = float(per_worker_ram_gb) if per_worker_ram_gb is not None else default_est_gb

    if avail_ram_gb is not None:
        usable_ram_gb = max(0.0, float(avail_ram_gb) - eff_reserve_ram)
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
        usable_vram_gb = max(0.0, float(avail_vram_gb) - eff_reserve_vram)
        if per_worker_vram_gb > 0.0:
            vram_cap = max(1, int(usable_vram_gb // float(per_worker_vram_gb)))
        elif float(avail_vram_gb) < eff_reserve_vram:
            # Protect interactive GPU workloads/games when < eff_reserve_vram remains free.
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
        "reserve_ram_gb": round(eff_reserve_ram, 2),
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
        all_bins = sorted(sessions_dir.glob("*.slimebin"), key=lambda p: p.name)
    if not all_bins:
        raise FileNotFoundError(f"No .slimebin captures found in {sessions_dir}")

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


def _close_memmaps(data: dict[str, Any] | None) -> None:
    """Release read-only np.memmap handles immediately so persistent workers never leak FDs/VM."""
    if not data:
        return
    for val in list(data.values()):
        if isinstance(val, np.memmap):
            mm = getattr(val, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass


def _linux_malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux persistent workers."""
    if os.name == "nt":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


_IN_POOL_WORKER: bool = False


def _exit_if_pool_worker_aborted(exc: BaseException) -> None:
    """Exit pool worker after cleanup so CPython cannot dequeue EXTRA_QUEUED_CALLS on abort."""
    if _IN_POOL_WORKER and isinstance(exc, (KeyboardInterrupt, SystemExit)):
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        code = (
            int(exc.code)
            if (isinstance(exc, SystemExit) and isinstance(exc.code, int) and not isinstance(exc.code, bool))
            else 1
        )
        os._exit(code)


def _pin_worker_cpus(cpu_mask: list[int] | None = None) -> None:
    """ProcessPoolExecutor initializer enforcing 1-thread BLAS/Torch, SIGTERM unwind, and Linux CPU pin."""
    global _IN_POOL_WORKER
    _IN_POOL_WORKER = True
    for _k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[_k] = "1"
    _install_sigterm_handler()
    if os.name == "nt" or not cpu_mask or not hasattr(os, "sched_setaffinity"):
        return
    try:
        os.sched_setaffinity(0, set(int(c) for c in cpu_mask))
    except Exception:
        pass


def _candidate_live_pose_tmp_parents(cache_dir: Path) -> list[Path]:
    """Return distinct candidate parent directories where worker temp dirs may be created."""
    out: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)

    env_tmp = os.environ.get("SLIMEVR_TMP_DIR", "").strip()
    if env_tmp:
        _add(Path(env_tmp))
    if os.name == "nt":
        _add(PROJ_ROOT / "to_delete" / "_tmp_live_pose")
    else:
        _add(Path("/dev/shm"))
        _add(cache_dir.parent / "_tmp_live_pose")
    return out


def _sweep_run_tmp_dirs(run_tmp_prefix: str, cache_dir: Path) -> int:
    """Remove any orphaned temp subdirs matching ONLY this run's unique prefix."""
    if not run_tmp_prefix or not run_tmp_prefix.startswith("slime_spike_gate_"):
        return 0
    removed = 0
    for parent in _candidate_live_pose_tmp_parents(cache_dir):
        if not parent.is_dir():
            continue
        try:
            entries = list(parent.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.name.startswith(run_tmp_prefix):
                continue
            try:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, ignore_errors=True)
                    if not entry.exists():
                        removed += 1
                else:
                    entry.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                pass
    return removed


def _force_kill_worker_proc(proc: Any) -> None:
    """Force-terminate a pool worker process (and its descendant tree on Windows)."""
    pid = getattr(proc, "pid", None)
    if os.name == "nt" and pid and int(pid) != os.getpid():
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(int(pid))],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                check=False,
            )
        except Exception:
            pass
    try:
        if proc.is_alive():
            proc.kill()
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass


def _abort_executors(
    executors: list[ProcessPoolExecutor | None],
    grace_s: float = 6.0,
    is_kb_interrupt: bool = False,
) -> None:
    """Cancel pending futures and terminate active pool workers cleanly on interrupt/SIGTERM."""
    # Snapshot worker handles BEFORE shutdown(), because CPython clears ex._processes = None.
    procs: list[Any] = []
    for ex in executors:
        if ex is None:
            continue
        pmap = getattr(ex, "_processes", None)
        if isinstance(pmap, dict):
            procs.extend(pmap.values())
    for ex in executors:
        if ex is None:
            continue
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
    if not procs:
        return
    try:
        if os.name == "nt":
            if is_kb_interrupt:
                deadline = time.monotonic() + min(1.5, float(grace_s))
                for p in procs:
                    if not p.is_alive():
                        continue
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    try:
                        p.join(timeout=rem)
                    except Exception:
                        pass
            for p in procs:
                if p.is_alive():
                    _force_kill_worker_proc(p)
            for p in procs:
                if p.is_alive():
                    try:
                        p.join(timeout=1.5)
                    except Exception:
                        pass
        else:
            for p in procs:
                if p.is_alive():
                    try:
                        p.terminate()
                    except Exception:
                        pass
            deadline = time.monotonic() + float(grace_s)
            for p in procs:
                if not p.is_alive():
                    continue
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                try:
                    p.join(timeout=rem)
                except Exception:
                    pass
            for p in procs:
                if p.is_alive():
                    _force_kill_worker_proc(p)
            for p in procs:
                if p.is_alive():
                    try:
                        p.join(timeout=1.5)
                    except Exception:
                        pass
    except BaseException:
        for p in procs:
            if p.is_alive():
                _force_kill_worker_proc(p)
        for p in procs:
            if p.is_alive():
                try:
                    p.join(timeout=1.0)
                except Exception:
                    pass
        raise


def _choose_live_pose_tmp_parent(est_file_bytes: int, cache_dir: Path) -> Path:
    """Route ephemeral `.slimepose` files off C: %TEMP% on Windows and onto /dev/shm on Spark."""
    env_tmp = os.environ.get("SLIMEVR_TMP_DIR", "").strip()
    if env_tmp:
        p = Path(env_tmp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if os.name == "nt":
        p = PROJ_ROOT / "to_delete" / "_tmp_live_pose"
        p.mkdir(parents=True, exist_ok=True)
        return p
    shm_dir = Path("/dev/shm")
    if shm_dir.is_dir() and os.access(shm_dir, os.W_OK):
        try:
            free_b = shutil.disk_usage(shm_dir).free
            min_need = max(4 * (1024 ** 3), 2 * int(est_file_bytes) + 2 * (1024 ** 3))
            if free_b >= min_need:
                return shm_dir
        except Exception:
            pass
    fallback = cache_dir.parent / "_tmp_live_pose"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _read_npy_header(f: Any) -> tuple[tuple[int, ...], bool, np.dtype]:
    ver = npfmt.read_magic(f)
    if ver == (1, 0):
        return npfmt.read_array_header_1_0(f)
    return npfmt.read_array_header_2_0(f)


def _inspect_reference_header(
    bin_path: Path,
    cache_dir: Path,
    expected_hash: str,
) -> dict[str, Any] | None:
    """Fast header-only `.ref.npz` check verifying hash, input_sig/content, stretch, and archive keys."""
    bin_p = Path(bin_path).resolve()
    cache_file = _rcl.resolve_existing_reference_cache_path(bin_p, cache_dir)
    if cache_file is None or not cache_file.is_file():
        return None
    try:
        expected_sig = _opr._input_signature(bin_p)
        st = cache_file.stat()
        with zipfile.ZipFile(cache_file, "r") as zf:
            infos = {
                (zi.filename[:-4] if zi.filename.endswith(".npy") else zi.filename): zi
                for zi in zf.infolist()
            }
            if "__ref_algo_hash__" not in infos or "__meta_json__" not in infos:
                return None
            with zf.open(infos["__ref_algo_hash__"], "r") as mf:
                stored_hash = str(npfmt.read_array(mf, allow_pickle=False).item())
            if stored_hash != expected_hash:
                return None
            with zf.open(infos["__meta_json__"], "r") as mf:
                meta_blob = json.loads(str(npfmt.read_array(mf, allow_pickle=False).item()))
            if bool(meta_blob.get("use_meta_bo_strict", False)) is not False:
                return None
            if not _rcl.ref_meta_matches_input(cache_file, meta_blob, bin_p, expected_sig=expected_sig):
                return None
            max_stretch = float(meta_blob["max_bone_stretch_mm"])
            if max_stretch >= 1e-4:
                return None
            for req_k in _REF_FLOAT_CHECK_KEYS:
                if req_k not in infos:
                    return None
        return {
            "rec_id": str(meta_blob["rec_id"]),
            "cache_file": str(cache_file),
            "cache_name": cache_file.name,
            "cache_size": int(st.st_size),
            "cache_mtime_ns": int(st.st_mtime_ns),
            "ref_algo_hash": str(meta_blob["ref_algo_hash"]),
            "n_frames": int(meta_blob["n_frames"]),
            "dur_s": float(meta_blob["dur_s"]),
            "mode_6t": bool(meta_blob["mode_6t"]),
            "proportions_source": str(meta_blob["proportions_source"]),
            "max_bone_stretch_mm": max_stretch,
            "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
        }
    except Exception:
        return None


def _load_reference_selective(
    bin_path: Path,
    cache_dir: Path,
    keys: frozenset[str] | tuple[str, ...],
    use_mmap: bool = True,
) -> dict[str, Any] | None:
    """Load ONLY selected array keys + verified metadata from cached `.ref.npz` via ZIP_STORED mmap."""
    bin_p = Path(bin_path).resolve()
    cache_file = _rcl.resolve_existing_reference_cache_path(bin_p, cache_dir)
    if cache_file is None or not cache_file.is_file():
        return None
    ref: dict[str, Any] | None = None
    try:
        expected_hash = compute_ref_algo_hash()
        expected_sig = _opr._input_signature(bin_p)
        with zipfile.ZipFile(cache_file, "r") as zf:
            infos = {
                (zi.filename[:-4] if zi.filename.endswith(".npy") else zi.filename): zi
                for zi in zf.infolist()
            }
            with zf.open(infos["__ref_algo_hash__"], "r") as mf:
                stored_hash = str(npfmt.read_array(mf, allow_pickle=False).item())
            if stored_hash != expected_hash:
                return None
            with zf.open(infos["__meta_json__"], "r") as mf:
                meta_blob = json.loads(str(npfmt.read_array(mf, allow_pickle=False).item()))
            if bool(meta_blob.get("use_meta_bo_strict", False)) is not False:
                return None
            if not _rcl.ref_meta_matches_input(cache_file, meta_blob, bin_p, expected_sig=expected_sig):
                return None
            ref = {k: meta_blob[k] for k in _opr._JSON_META_KEYS}
            if use_mmap:
                with open(cache_file, "rb") as raw_f:
                    for k in keys:
                        zi = infos.get(k)
                        if zi is None:
                            continue
                        if zi.compress_type == zipfile.ZIP_STORED:
                            raw_f.seek(zi.header_offset)
                            hdr = raw_f.read(30)
                            fn_len, ex_len = struct.unpack("<HH", hdr[26:30])
                            data_off = zi.header_offset + 30 + fn_len + ex_len
                            raw_f.seek(data_off)
                            shape, fortran, dtype = _read_npy_header(raw_f)
                            arr_off = raw_f.tell()
                            ref[k] = np.memmap(
                                cache_file,
                                dtype=dtype,
                                mode="r",
                                offset=arr_off,
                                shape=shape,
                                order="F" if fortran else "C",
                            )
                        else:
                            with zf.open(zi, "r") as mf:
                                ref[k] = npfmt.read_array(mf, allow_pickle=False)
            else:
                for k in keys:
                    zi = infos.get(k)
                    if zi is None:
                        continue
                    with zf.open(zi, "r") as mf:
                        ref[k] = npfmt.read_array(mf, allow_pickle=False)
        if float(ref["max_bone_stretch_mm"]) >= 1e-4:
            _close_memmaps(ref)
            return None
        return ref
    except Exception:
        _close_memmaps(ref)
        return None
    except BaseException:
        _close_memmaps(ref)
        raise


def _cache_verify_worker_impl(task: tuple[str, str] | tuple[str, str, bool]) -> dict[str, Any]:
    """Fast selective Phase 1 verifier checking only the 16 `_REF_FLOAT_CHECK_KEYS` via mmap."""
    if len(task) == 3:
        bin_str, cache_str, force_rebuild = task
    else:
        bin_str, cache_str = task
        force_rebuild = False
    bin_path = Path(bin_str).resolve()
    cache_dir = Path(cache_str)
    cache_file = _rcl.resolve_existing_reference_cache_path(bin_path, cache_dir) or _opr.reference_cache_path(bin_path, cache_dir)
    t0 = time.perf_counter()
    ref = _load_reference_selective(bin_path, cache_dir, _REF_FLOAT_CHECK_KEYS, use_mmap=True)
    if ref is None:
        if force_rebuild:
            return _cache_worker_impl((bin_str, cache_str, True))
        raise FileNotFoundError(
            f"Matching .ref.npz cache invalid or missing in Phase 1 verify for {bin_path} "
            "(fail-fast; no rebuild allowed without --force-ref)"
        )
    try:
        nan_count = count_nonfinite_dict(ref, _REF_FLOAT_CHECK_KEYS)
        st = cache_file.stat()
        out = {
            "rec_id": str(ref["rec_id"]),
            "cache_file": str(cache_file),
            "cache_name": cache_file.name,
            "cache_size": int(st.st_size),
            "cache_mtime_ns": int(st.st_mtime_ns),
            "ref_algo_hash": str(ref["ref_algo_hash"]),
            "n_frames": int(ref["n_frames"]),
            "dur_s": float(ref["dur_s"]),
            "mode_6t": bool(ref["mode_6t"]),
            "proportions_source": str(ref["proportions_source"]),
            "max_bone_stretch_mm": float(ref["max_bone_stretch_mm"]),
            "nan_count": int(nan_count),
            "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
            "rebuilt": False,
            "wall_s": round(float(time.perf_counter() - t0), 2),
        }
    finally:
        _close_memmaps(ref)
        del ref
        gc.collect()
        _linux_malloc_trim()
    return out


def _cache_verify_worker(task: tuple[str, str]) -> dict[str, Any]:
    """Pool entry point for selective Phase 1 cache verification."""
    try:
        return _cache_verify_worker_impl(task)
    except BaseException as exc:
        _exit_if_pool_worker_aborted(exc)
        raise


def _cache_worker_impl(task: tuple[str, str, bool]) -> dict[str, Any]:
    """Worker to build/verify one `.ref.npz` cache file (cold rebuild path)."""
    bin_str, cache_str, force_rebuild = task
    bin_path = Path(bin_str).resolve()
    cache_dir = Path(cache_str)
    existing_file = None if force_rebuild else _rcl.resolve_existing_reference_cache_path(bin_path, cache_dir)
    cache_file = existing_file if existing_file is not None else _opr.reference_cache_path(bin_path, cache_dir)
    prev_mtime = cache_file.stat().st_mtime_ns if cache_file.is_file() else -1
    t0 = time.perf_counter()
    ref = load_or_build_reference(
        bin_path,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
        verbose=False,
    )
    st = cache_file.stat() if cache_file.is_file() else None
    after_mtime = st.st_mtime_ns if st is not None else -1
    rebuilt = bool(prev_mtime < 0 or after_mtime != prev_mtime)
    nan_count = count_nonfinite_dict(ref, _REF_FLOAT_CHECK_KEYS)
    max_stretch = float(ref["max_bone_stretch_mm"])
    n_frames = int(ref["n_frames"])
    dur_s = float(ref["dur_s"])
    sz_mb = (st.st_size / (1024.0 * 1024.0)) if st is not None else 0.0
    out = {
        "rec_id": str(ref["rec_id"]),
        "cache_file": str(cache_file),
        "cache_name": cache_file.name,
        "cache_size": int(st.st_size) if st is not None else 0,
        "cache_mtime_ns": int(after_mtime),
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


def _cache_worker(task: tuple[str, str, bool]) -> dict[str, Any]:
    """Pool entry point for cold Phase 1 `.ref.npz` rebuild/verification."""
    try:
        return _cache_worker_impl(task)
    except BaseException as exc:
        _exit_if_pool_worker_aborted(exc)
        raise


def build_forensic_ctx(ref: dict[str, Any], live: dict[str, Any]) -> dict[str, Any]:
    """Precompute O(N) read-only index views once per recording for O(log N + win) cause queries."""
    t_s = np.asarray(ref["t_s"], dtype=np.float64)
    n_ref = len(t_s)
    t_mono = bool(n_ref <= 1 or np.all(t_s[1:] >= t_s[:-1]))
    idx_live = np.asarray(live["frame_idx"], dtype=np.int64)
    l_mono = bool(len(idx_live) <= 1 or np.all(idx_live[1:] >= idx_live[:-1]))
    t_live = t_s[idx_live]
    tl_mono = bool(len(t_live) <= 1 or np.all(t_live[1:] >= t_live[:-1]))
    return {
        "t_s": t_s,
        "n_ref": n_ref,
        "t_mono": t_mono,
        "rc": ref["rc"],
        "bad_global": ref["bad_global"],
        "fresh": ref["fresh"],
        "age_ms": ref["imu_age_ms"],
        "native_conn": ref["native_connected"],
        "native_pos": ref["native_pos"],
        "native_rot": ref["native_rot"],
        "imu_raw_rot": ref.get("imu_raw_rot"),
        "imu_conn": ref.get("imu_connected"),
        "is_up": ref["is_upright_obs"],
        "obs_yaw": ref["obs_yaw"],
        "obs_pose": ref["obs_pose"],
        "sig_yaw": ref.get("sigma_yaw_deg"),
        "dt": ref.get("dt"),
        "dcs_w": ref["dcs_w"],
        "yaw_drift_deg": ref["yaw_drift_deg"],
        "bone_rot": ref["bone_rot"],
        "bone_tail_pos": ref["bone_tail_pos"],
        "slot_present": [bool(x) for x in ref.get("slot_present", [True] * 9)],
        "mode_6t": bool(ref["mode_6t"]),
        "segment_boundaries": ref.get("segment_boundaries", []),
        "strap_shift_events": ref.get("strap_shift_events", []),
        "slip_events": ref.get("slip_events", []),
        "idx_live": idx_live,
        "l_mono": l_mono,
        "t_live": t_live,
        "tl_mono": tl_mono,
        "ah_codes_all": np.asarray(live["ah_state_code"], dtype=np.int32),
        "live_quat": live["quat_xyzw"],
        "live_tail": live["tail_pos"],
    }


def _classify_interval_cause(
    t0_s: float,
    t1_s: float,
    bone_name: str,
    channel: str,
    ref: dict[str, Any],
    live: dict[str, Any],
    events: list[dict[str, Any]],
    force_causal_yaw: bool = False,
    *,
    fctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect raw hardware/reset/posture telemetry around [t0_s, t1_s] in O(log N + win) time."""
    ctx_f = fctx if fctx is not None else build_forensic_ctx(ref, live)
    t_s = ctx_f["t_s"]
    n_ref = ctx_f["n_ref"]

    if ctx_f["t_mono"]:
        w_lo = int(np.searchsorted(t_s, t0_s - 0.50, side="left"))
        w_hi = int(np.searchsorted(t_s, t1_s + 0.50, side="right"))
        if w_lo >= w_hi:
            idx_c = max(0, min(n_ref - 1, int(np.searchsorted(t_s, 0.5 * (t0_s + t1_s)))))
            w_lo, w_hi = idx_c, idx_c + 1
        c_lo = int(np.searchsorted(t_s, t0_s, side="left"))
        c_hi = int(np.searchsorted(t_s, t1_s, side="right"))
        if c_lo >= c_hi:
            idx_c = max(0, min(n_ref - 1, int(np.searchsorted(t_s, 0.5 * (t0_s + t1_s)))))
            c_lo, c_hi = idx_c, idx_c + 1
        w_sl: Any = slice(w_lo, w_hi)
        core_sl: Any = slice(c_lo, c_hi)
        i0 = max(1, w_lo)
        i1 = min(n_ref - 1, w_hi - 1)
        ci0 = c_lo
        ci1 = c_hi - 1
        n_core = c_hi - c_lo
    else:
        w_mask = (t_s >= t0_s - 0.50) & (t_s <= t1_s + 0.50)
        if not np.any(w_mask):
            idx_c = max(0, min(n_ref - 1, int(np.searchsorted(t_s, 0.5 * (t0_s + t1_s)))))
            w_mask = np.zeros(n_ref, dtype=bool)
            w_mask[idx_c] = True
        core_mask = (t_s >= t0_s) & (t_s <= t1_s)
        if not np.any(core_mask):
            idx_c = max(0, min(n_ref - 1, int(np.searchsorted(t_s, 0.5 * (t0_s + t1_s)))))
            core_mask = np.zeros(n_ref, dtype=bool)
            core_mask[idx_c] = True
        w_sl = w_mask
        core_sl = core_mask
        w_idx = np.where(w_mask)[0]
        i0, i1 = max(1, int(w_idx[0])), min(n_ref - 1, int(w_idx[-1]))
        core_idx = np.where(core_mask)[0]
        ci0, ci1 = int(core_idx[0]), int(core_idx[-1])
        n_core = int(core_idx.size)

    imu_slots: list[int] = []
    chain_slots: list[int] = []
    bi_bone = _BONE_NAME_TO_IDX.get(bone_name, -1)
    if bi_bone >= 0:
        if BONE_TO_IMU[bi_bone] >= 0:
            imu_slots.append(BONE_TO_IMU[bi_bone])
        if bi_bone == 16:
            imu_slots.append(5)
        elif bi_bone == 17:
            imu_slots.append(6)
        if bi_bone in (10, 11):
            chain_slots.extend([0, 3 if bi_bone == 10 else 4, 5 if bi_bone == 10 else 6])
        elif bi_bone in (8, 9):
            chain_slots.extend([0, 3 if bi_bone == 8 else 4])
        elif bi_bone in (14, 15):
            chain_slots.extend([2, 7 if bi_bone == 14 else 8])
        elif bi_bone in (12, 13):
            chain_slots.append(2)
        elif bi_bone in (6, 7):
            chain_slots.append(0)
        elif bi_bone == 4:
            chain_slots.extend([0, 2])
    elif "->" in bone_name:
        for p in bone_name.split("->"):
            s_idx = _SHORT_MAP_CAUSE.get(p, -1)
            if s_idx >= 0 and s_idx not in imu_slots:
                imu_slots.append(s_idx)
    for k in imu_slots:
        if k not in chain_slots:
            chain_slots.append(k)

    slot_present = ctx_f["slot_present"]
    present_imu_slots = [k for k in imu_slots if 0 <= k < len(slot_present) and slot_present[k]]

    is_up_core = np.asarray(ctx_f["is_up"][core_sl], dtype=bool)
    bad_global_core = np.asarray(ctx_f["bad_global"][core_sl], dtype=bool)
    obs_yaw_core_all = np.asarray(ctx_f["obs_yaw"][core_sl], dtype=np.float64)

    w_yaw_causal_frac = 0.0
    w_yaw_causal_dur_s = 0.0
    is_w_yaw_causal = bool(force_causal_yaw)
    if present_imu_slots:
        obs_y_core = np.min(obs_yaw_core_all[:, present_imu_slots], axis=1)
        if ctx_f["sig_yaw"] is not None:
            sig_core = np.asarray(ctx_f["sig_yaw"][core_sl], dtype=np.float64)[:, present_imu_slots]
            sig_ok_core = np.max(sig_core, axis=1) <= 6.0
        else:
            sig_ok_core = np.ones(n_core, dtype=bool)
        causal_core = is_up_core & (~bad_global_core) & (obs_y_core >= 0.70) & sig_ok_core
        w_yaw_causal_frac = float(np.mean(causal_core))
        if ctx_f["dt"] is not None:
            dt_core = np.asarray(ctx_f["dt"][core_sl], dtype=np.float64)
            w_yaw_causal_dur_s = float(np.sum(dt_core[causal_core]))
        else:
            w_yaw_causal_dur_s = float(np.sum(causal_core) * 0.00625)
        is_w_yaw_causal = bool(force_causal_yaw or w_yaw_causal_frac >= 0.50 or w_yaw_causal_dur_s >= 2.0)

    is_causal_yaw = (channel == "YAW_DEG") and is_w_yaw_causal
    eval_sl = core_sl if is_causal_yaw else w_sl
    eval_slots = (
        present_imu_slots
        if is_causal_yaw
        else [k for k in chain_slots if 0 <= k < len(slot_present) and slot_present[k]]
    )

    rc_arr = ctx_f["rc"]
    native_pos = ctx_f["native_pos"]
    native_rot = ctx_f["native_rot"]
    if is_causal_yaw:
        if ci1 > ci0:
            rc_s = np.asarray(rc_arr[ci0:ci1 + 1], dtype=np.int32)
            rc_jump = bool(np.any(rc_s[1:] != rc_s[:-1]))
            np_s = np.asarray(native_pos[ci0:ci1 + 1, 0], dtype=np.float64)
            dp_hmd = np.linalg.norm(np_s[1:] - np_s[:-1], axis=-1)
            nr_s = q_to_mat(np.asarray(native_rot[ci0:ci1 + 1, 0], dtype=np.float64))
            dq_hmd = geodesic_deg(nr_s[1:], nr_s[:-1])
        else:
            rc_jump = False
            dp_hmd = np.zeros(0, dtype=np.float64)
            dq_hmd = np.zeros(0, dtype=np.float64)
    else:
        if i1 >= i0:
            rc_s = np.asarray(rc_arr[i0 - 1:i1 + 1], dtype=np.int32)
            rc_jump = bool(np.any(rc_s[1:] != rc_s[:-1]))
            np_s = np.asarray(native_pos[i0 - 1:i1 + 1, 0], dtype=np.float64)
            dp_hmd = np.linalg.norm(np_s[1:] - np_s[:-1], axis=-1)
            nr_s = q_to_mat(np.asarray(native_rot[i0 - 1:i1 + 1, 0], dtype=np.float64))
            dq_hmd = geodesic_deg(nr_s[1:], nr_s[:-1])
        else:
            rc_jump = False
            dp_hmd = np.zeros(0, dtype=np.float64)
            dq_hmd = np.zeros(0, dtype=np.float64)

    bad_global_eval = bad_global_core if is_causal_yaw else np.asarray(ctx_f["bad_global"][eval_sl], dtype=bool)
    hmd_bad_frac = float(np.mean(bad_global_eval))
    max_hmd_dp_cm = float(np.max(dp_hmd) * 100.0) if dp_hmd.size else 0.0
    max_hmd_dq_deg = float(np.max(dq_hmd)) if dq_hmd.size else 0.0

    stale_max_ms = 0.0
    stale_frac = 0.0
    raw_imu_max_step_deg = 0.0
    conn_drop = False
    imu_raw_rot = ctx_f["imu_raw_rot"]
    imu_conn = ctx_f["imu_conn"]
    step_lo = ci0 if is_causal_yaw else max(0, i0 - 1)
    step_hi = ci1 if is_causal_yaw else i1
    if eval_slots:
        age_eval = np.asarray(ctx_f["age_ms"][eval_sl], dtype=np.float64)
        fresh_eval = np.asarray(ctx_f["fresh"][eval_sl], dtype=bool)
        conn_eval = np.asarray(imu_conn[eval_sl], dtype=bool) if imu_conn is not None else None
        for k in eval_slots:
            stale_max_ms = max(stale_max_ms, float(np.max(age_eval[:, k])))
            stale_frac = max(stale_frac, float(np.mean(~fresh_eval[:, k])))
            if conn_eval is not None and not np.all(conn_eval[:, k]):
                conn_drop = True
            if imu_raw_rot is not None and step_hi > step_lo:
                rk = q_to_mat(np.asarray(imu_raw_rot[step_lo:step_hi + 1, k], dtype=np.float64))
                dq_raw = geodesic_deg(rk[1:], rk[:-1])
                if dq_raw.size:
                    raw_imu_max_step_deg = max(raw_imu_max_step_deg, float(np.max(dq_raw)))

    unmounted_rc0 = False
    t_mid = 0.5 * (t0_s + t1_s)
    for sb in ctx_f["segment_boundaries"]:
        if sb["t0_s"] <= t_mid <= sb["t1_s"]:
            msrc = str(sb.get("mount_src", ""))
            if int(sb.get("rc", -1)) == 0 and (msrc.startswith("batch_mount") or msrc.startswith("xfer_")):
                unmounted_rc0 = True
            break

    live_max_step_deg = 0.0
    ref_max_step_deg = 0.0
    live_max_pos_step_cm = 0.0
    ref_max_pos_step_cm = 0.0
    if bi_bone >= 0 and i1 >= i0:
        idx_live = ctx_f["idx_live"]
        if ctx_f["l_mono"]:
            ll_lo = int(np.searchsorted(idx_live, i0 - 1, side="left"))
            ll_hi = int(np.searchsorted(idx_live, i1, side="right"))
            l_sl: Any = slice(ll_lo, ll_hi)
            n_l = ll_hi - ll_lo
        else:
            l_mask = (idx_live >= i0 - 1) & (idx_live <= i1)
            l_sl = l_mask
            n_l = int(np.sum(l_mask))
        if n_l >= 2:
            lrm = q_to_mat(np.asarray(ctx_f["live_quat"][l_sl, bi_bone], dtype=np.float64))
            live_max_step_deg = float(np.max(geodesic_deg(lrm[1:], lrm[:-1])))
            ltm = np.asarray(ctx_f["live_tail"][l_sl, bi_bone], dtype=np.float64)
            live_max_pos_step_cm = float(np.max(np.linalg.norm(np.diff(ltm, axis=0), axis=-1)) * 100.0)
        rrm = np.asarray(ctx_f["bone_rot"][i0 - 1:i1 + 1, bi_bone], dtype=np.float64)
        if len(rrm) >= 2:
            ref_max_step_deg = float(np.max(geodesic_deg(rrm[1:], rrm[:-1])))
            rtm = np.asarray(ctx_f["bone_tail_pos"][i0 - 1:i1 + 1, bi_bone], dtype=np.float64)
            ref_max_pos_step_cm = float(np.max(np.linalg.norm(np.diff(rtm, axis=0), axis=-1)) * 100.0)

    if present_imu_slots:
        dcs_min_w = float(np.min(ctx_f["dcs_w"][w_sl][:, present_imu_slots]))
        dcs_med_core = float(np.median(ctx_f["dcs_w"][core_sl][:, present_imu_slots]))
        obs_pose_min = float(np.min(np.asarray(ctx_f["obs_pose"][w_sl], dtype=np.float64)[:, present_imu_slots]))
        obs_yaw_min = float(np.min(np.asarray(ctx_f["obs_yaw"][w_sl], dtype=np.float64)[:, present_imu_slots]))
        obs_yaw_med_core = float(np.median(obs_yaw_core_all[:, present_imu_slots]))
    else:
        dcs_min_w = 1.0
        dcs_med_core = 1.0
        obs_pose_min = 1.0
        obs_yaw_min = 1.0
        obs_yaw_med_core = 1.0
    non_up_frac = float(np.mean(~is_up_core))

    hand_glitch = False
    if bone_name in ("L_LOWER_ARM", "R_LOWER_ARM", "L_UA->L_LA", "R_UA->R_LA"):
        nat_idx = 1 if "L_" in bone_name else 2
        if np.any(np.asarray(ctx_f["native_conn"][eval_sl, nat_idx], dtype=bool)) and step_hi > step_lo:
            nh_s = np.asarray(native_pos[step_lo:step_hi + 1, nat_idx], dtype=np.float64)
            dh = np.linalg.norm(nh_s[1:] - nh_s[:-1], axis=-1)
            if dh.size and float(np.max(dh)) > 0.08:
                hand_glitch = True
            if np.sum(dh < 1e-7) > 15:
                hand_glitch = True

    if is_causal_yaw:
        strap_shift = False
        slip_near = any(
            ("tracker_idx" in ev and int(ev["tracker_idx"]) in present_imu_slots)
            and (t0_s <= float(ev.get("t_global_s", ev.get("t_s", -999.0))) <= t1_s)
            and abs(float(ev.get("delta_fb_deg", 12.0))) >= 4.5
            for ev in ctx_f["slip_events"]
        )
        ov_evs = [
            f"{ev['event_id']}:{ev['category']}"
            for ev in events
            if ev["start_s"] <= t1_s and ev["end_s"] >= t0_s
        ]
    else:
        strap_shift = any(
            (ev["t_s"] >= t0_s - 2.0) and (ev["t_s"] <= t1_s + 2.0)
            for ev in ctx_f["strap_shift_events"]
        )
        slip_near = any(
            (float(ev.get("t_global_s", ev.get("t_s", -999.0))) >= t0_s - 2.0)
            and (float(ev.get("t_global_s", ev.get("t_s", -999.0))) <= t1_s + 2.0)
            for ev in ctx_f["slip_events"]
        )
        ov_evs = [
            f"{ev['event_id']}:{ev['category']}"
            for ev in events
            if ev["start_s"] <= t1_s + 0.5 and ev["end_s"] >= t0_s - 0.5
        ]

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

    ah_codes_all = ctx_f["ah_codes_all"]
    t_live = ctx_f["t_live"]
    if ctx_f["tl_mono"]:
        lc_lo = int(np.searchsorted(t_live, t0_s, side="left"))
        lc_hi = int(np.searchsorted(t_live, t1_s, side="right"))
        if lc_lo >= lc_hi:
            lc_lo = int(np.searchsorted(t_live, t0_s - 0.50, side="left"))
            lc_hi = int(np.searchsorted(t_live, t1_s + 0.50, side="right"))
        ah_paused = bool(np.any(ah_codes_all[lc_lo:lc_hi] == 3)) if lc_hi > lc_lo else False
    else:
        l_core_mask = (t_live >= t0_s) & (t_live <= t1_s)
        if not np.any(l_core_mask):
            l_core_mask = (t_live >= t0_s - 0.50) & (t_live <= t1_s + 0.50)
        ah_paused = bool(np.any(ah_codes_all[l_core_mask] == 3)) if np.any(l_core_mask) else False

    if channel == "YAW_DEG" and not is_w_yaw_causal and present_imu_slots:
        if np.max(np.abs(ctx_f["yaw_drift_deg"][core_sl][:, present_imu_slots])) >= 3.0:
            soft_reasons.append("gyro_drift_vs_noncausal_ref")
    if bone_name == "WAIST" and ctx_f["mode_6t"]:
        soft_reasons.append("6T_virtual_waist_spline")
    if ah_paused:
        if channel == "YAW_DEG" and is_w_yaw_causal:
            diagnostics.append("ah_paused_during_causal_walk")
        else:
            soft_reasons.append("ah_paused_posture")

    reasons = hard_reasons + soft_reasons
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
    *,
    shared: dict[str, Any] | None = None,
    fctx: dict[str, Any] | None = None,
    phase1_ref_nan_count: int | None = None,
) -> dict[str, Any]:
    """Inspect 100% of frames (masked + unmasked) for NaNs, stretch, flips, lockups, and summary errors."""
    n = int(live["n_frames"])
    layout = int(live["layout"])
    ctx_f = fctx if fctx is not None else build_forensic_ctx(ref, live)

    if shared is not None and shared.get("kpi_ctx") is not None:
        idx = shared["idx"]
        t_s = shared["t_s"]
        rc = shared["rc"]
        kpi_ctx = shared["kpi_ctx"]
        bad_global = kpi_ctx["bad_global"]
        fresh = kpi_ctx["fresh"]
        ref_nan = int(phase1_ref_nan_count) if phase1_ref_nan_count is not None else count_nonfinite_dict(ref, _REF_FLOAT_CHECK_KEYS)
        live_nan = int(shared["raw_nans"])
        live_head = shared["live_head"]
        live_tail = shared["live_tail"]
        live_rot = shared["live_rot"]
        ref_rot = shared["ref_rot"]
        len_live = shared["len_live"]
        oy_b = shared["oy_b"]
        op_b = shared["op_b"]
        orient_tot_deg = shared["orient_tot_deg"]
        pos_err_mm = shared["pos_err_mm"]
        yaw_diff_rad = shared["yaw_diff_rad"]
        tilt_err_deg = shared["tilt_err_deg"]
        dR_live = shared["dR_live_step_deg"]
        dR_ref = shared["dR_ref_step_deg"]
        is_6t = kpi_ctx["is_6t"]
        is_up_idx = kpi_ctx["is_upright"]
        obs_y_slot = kpi_ctx["obs_yaw"]
        sig_y_slot = kpi_ctx["sigma_yaw_deg"]
        bad_global_eff = kpi_ctx["bad_global_eff"]
        frame_aligned = kpi_ctx["frame_aligned"]
        unobs_slot = kpi_ctx["unobs_slot"]
    else:
        idx = np.asarray(live["frame_idx"], dtype=np.int64)
        t_s = np.asarray(ref["t_s"], dtype=np.float64)[idx]
        rc = np.asarray(ref["rc"], dtype=np.int32)[idx]
        bad_global = np.asarray(ref["bad_global"], dtype=bool)[idx]
        fresh = np.asarray(ref["fresh"], dtype=bool)[idx]

        ref_nan = int(phase1_ref_nan_count) if phase1_ref_nan_count is not None else count_nonfinite_dict(ref, _REF_FLOAT_CHECK_KEYS)
        live_nan = int(live["_precomputed_live_nans"]) if "_precomputed_live_nans" in live else count_nonfinite_dict(live, _LIVE_FLOAT_CHECK_KEYS)

        live_head = np.asarray(live["head_pos"], dtype=np.float64)
        live_tail = np.asarray(live["tail_pos"], dtype=np.float64)
        live_rot = q_to_mat(np.asarray(live["quat_xyzw"], dtype=np.float64))

        ref_tail = np.asarray(ref["bone_tail_pos"], dtype=np.float64)[idx]
        ref_rot = np.asarray(ref["bone_rot"], dtype=np.float64)[idx]

        len_live = np.linalg.norm(live_tail[:, :16] - live_head[:, :16], axis=-1)
        oy_b, op_b, _ = compute_bone_snr_masks(ref, layout)
        oy_b, op_b = oy_b[idx], op_b[idx]

        R_world_diff = np.matmul(live_rot, ref_rot.swapaxes(-1, -2))
        tr_o = R_world_diff[:, :, 0, 0] + R_world_diff[:, :, 1, 1] + R_world_diff[:, :, 2, 2]
        orient_tot_deg = np.degrees(np.arccos(np.clip(0.5 * (tr_o - 1.0), -1.0, 1.0)))
        pos_err_mm = np.linalg.norm(live_tail - ref_tail, axis=-1) * 1000.0
        yaw_diff_rad = np.arctan2(
            R_world_diff[:, :, 0, 2] - R_world_diff[:, :, 2, 0],
            R_world_diff[:, :, 0, 0] + R_world_diff[:, :, 2, 2],
        )
        cy, sy = np.cos(-yaw_diff_rad), np.sin(-yaw_diff_rad)
        t00 = cy * R_world_diff[:, :, 0, 0] + sy * R_world_diff[:, :, 2, 0]
        t11 = R_world_diff[:, :, 1, 1]
        t22 = (-sy) * R_world_diff[:, :, 0, 2] + cy * R_world_diff[:, :, 2, 2]
        tr_t = np.clip(0.5 * (t00 + t11 + t22 - 1.0), -1.0, 1.0)
        tilt_err_deg = np.arccos(tr_t) * RAD2DEG
        del R_world_diff

        dR_live = np.zeros((n, 18), dtype=np.float64)
        dR_ref = np.zeros((n, 18), dtype=np.float64)
        if n >= 2:
            tr_dl = np.einsum("fbij,fbij->fb", live_rot[1:], live_rot[:-1])
            tr_dr = np.einsum("fbij,fbij->fb", ref_rot[1:], ref_rot[:-1])
            dR_live[1:] = np.degrees(np.arccos(np.clip(0.5 * (tr_dl - 1.0), -1.0, 1.0)))
            dR_ref[1:] = np.degrees(np.arccos(np.clip(0.5 * (tr_dr - 1.0), -1.0, 1.0)))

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

    if n > 0:
        fin_len_cols = np.any(np.isfinite(len_live), axis=0)
        if np.any(fin_len_cols):
            live_internal_stretch_mm = float(
                np.max(np.nanmax(len_live[:, fin_len_cols], axis=0) - np.nanmin(len_live[:, fin_len_cols], axis=0))
                * 1000.0
            )
        else:
            live_internal_stretch_mm = 0.0
    else:
        live_internal_stretch_mm = 0.0
    obs_mask = op_b >= 0.50
    obs_y_mask = oy_b >= 0.50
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
        sig = float(np.std(v))
        av = np.abs(v)
        p95 = float(np.percentile(av, 95))
        mx = float(np.max(av))
        worst_abs_mu = abs(mu)
        worst_sig = sig
        worst_p95 = p95
        worst_max = mx
        for bi_col in range(mask_2d.shape[1]):
            m_col = mask_2d[:, bi_col]
            if not np.any(m_col):
                continue
            vc = yaw_deg_arr[m_col, bi_col]
            avc = np.abs(vc)
            worst_abs_mu = max(worst_abs_mu, abs(float(np.mean(vc))))
            worst_sig = max(worst_sig, float(np.std(vc)))
            worst_p95 = max(worst_p95, float(np.percentile(avc, 95)))
            worst_max = max(worst_max, float(np.max(avc)))
        return {
            "mu": round(mu, 4),
            "abs_mu": round(abs(mu), 4),
            "sigma": round(sig, 4),
            "p95": round(p95, 4),
            "max": round(mx, 4),
            "worst_slot_abs_mu": round(worst_abs_mu, 4),
            "worst_slot_sigma": round(worst_sig, 4),
            "worst_slot_p95": round(worst_p95, 4),
            "worst_slot_max": round(worst_max, 4),
            "n_samples": int(v.size),
        }

    yaw_diff_deg = yaw_diff_rad * RAD2DEG
    slot_present = ctx_f["slot_present"]
    primary_bones: list[tuple[int, int]] = []
    for k in range(9):
        if is_6t and k in (1, 7, 8):
            continue
        if k < len(slot_present) and slot_present[k]:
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

    rc_jump = np.zeros(n, dtype=bool)
    if n > 1:
        rc_jump[1:] = rc[1:] != rc[:-1]
    rc_pad = rc_jump.copy()
    t_mono_s = bool(n <= 1 or np.all(t_s[1:] >= t_s[:-1]))
    for r_i in np.flatnonzero(rc_jump):
        t_cut = t_s[r_i]
        if t_mono_s:
            lo = int(np.searchsorted(t_s, t_cut - 0.35, side="left"))
            hi = int(np.searchsorted(t_s, t_cut + 0.35, side="right"))
            rc_pad[lo:hi] = True
        else:
            rc_pad[(t_s >= t_cut - 0.35) & (t_s <= t_cut + 0.35)] = True

    # Lazy axis_step: compute ONLY at candidate flip frames (avoids full (N, 18, 3) norm + arccos)
    cand_mask = (~rc_pad[:, None]) & (dR_live >= FLIP_ROT_STEP_THRESH_DEG)
    unexplained_flips: list[dict[str, Any]] = []
    stock_constraint_flips: list[dict[str, Any]] = []
    explained_flips: list[dict[str, Any]] = []
    if np.any(cand_mask):
        for bi in range(18):
            fs = np.flatnonzero(cand_mask[:, bi])
            if fs.size == 0:
                continue
            splits = np.flatnonzero(np.diff(t_s[fs]) > 1.0) + 1
            for grp in np.split(fs, splits):
                pk_f = int(grp[int(np.argmax(dR_live[grp, bi]))])
                t0_g, t1_g = float(t_s[grp[0]]), float(t_s[grp[-1]])
                ctx = _classify_interval_cause(t0_g, t1_g, BONE_NAMES[bi], "FLIP", ref, live, events, fctx=ctx_f)
                if pk_f >= 1:
                    v1 = live_tail[pk_f, bi] - live_head[pk_f, bi]
                    v0 = live_tail[pk_f - 1, bi] - live_head[pk_f - 1, bi]
                    d1 = v1 / max(float(np.linalg.norm(v1)), 1e-8)
                    d0 = v0 / max(float(np.linalg.norm(v0)), 1e-8)
                    dot_v = max(-1.0, min(1.0, float(np.dot(d1, d0))))
                    ax_deg = float(math.acos(dot_v) * RAD2DEG)
                else:
                    ax_deg = 0.0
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

    unexplained_lockups: list[dict[str, Any]] = []
    explained_lockups: list[dict[str, Any]] = []
    imu_raw_rot = ctx_f["imu_raw_rot"]
    hmd_raw_rot = ctx_f["native_rot"]
    for bi in range(18):
        if bi in (14, 15):
            continue
        imu_k = BONE_TO_IMU[bi]
        if imu_k >= 0 and not slot_present[imu_k]:
            continue
        imu_ok = fresh[:, imu_k] if imu_k >= 0 else np.ones(n, dtype=bool)
        suspect = (dR_live[:, bi] < LOCKUP_LIVE_STEP_MAX_DEG) & (~rc_pad) & (~bad_global) & imu_ok
        if not np.any(suspect):
            continue
        idx_s = np.flatnonzero(suspect)
        splits = np.flatnonzero((np.diff(idx_s) > 1) | (np.diff(t_s[idx_s]) > 0.05)) + 1
        for grp in np.split(idx_s, splits):
            i0, i1 = int(grp[0]), int(grp[-1])
            dur = float(t_s[i1] - t_s[i0])
            if dur < LOCKUP_MIN_DUR_S:
                continue
            ref_arc_deg = float(geodesic_deg(ref_rot[i1, bi:bi + 1], ref_rot[i0, bi:bi + 1])[0])
            if ref_arc_deg < LOCKUP_REF_MOVE_MIN_DEG or (ref_arc_deg / dur) < 15.0:
                continue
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
            ctx = _classify_interval_cause(float(t_s[i0]), float(t_s[i1]), BONE_NAMES[bi], "LOCKUP", ref, live, events, fctx=ctx_f)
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


def _spike_worker_impl(task: tuple[Any, ...]) -> dict[str, Any]:
    """Worker: run live Java JAR replay (normal or eq0), selective mmap ref load, compare, and clean up."""
    _install_sigterm_handler()
    engine = "java"
    replay_mode = "normal"
    if len(task) >= 13:
        bin_str, cache_str, jar_str, events_str, layout, stride, top_k, replay_threads, concurrent_jvms, phase1_ref_nan, tmp_prefix, engine, replay_mode = task[:13]
    elif len(task) >= 12:
        bin_str, cache_str, jar_str, events_str, layout, stride, top_k, replay_threads, concurrent_jvms, phase1_ref_nan, tmp_prefix, engine = task[:12]
    elif len(task) >= 11:
        bin_str, cache_str, jar_str, events_str, layout, stride, top_k, replay_threads, concurrent_jvms, phase1_ref_nan, tmp_prefix = task[:11]
    elif len(task) >= 10:
        bin_str, cache_str, jar_str, events_str, layout, stride, top_k, replay_threads, concurrent_jvms, phase1_ref_nan = task[:10]
        tmp_prefix = f"slime_spike_gate_{os.getpid()}_"
    else:
        bin_str, cache_str, jar_str, events_str, layout, stride, top_k = task[:7]
        replay_threads = 1
        concurrent_jvms = 1
        phase1_ref_nan = None
        tmp_prefix = f"slime_spike_gate_{os.getpid()}_"
    if not tmp_prefix:
        tmp_prefix = f"slime_spike_gate_{os.getpid()}_"
    engine = str(engine or "java").strip().lower()
    if engine != "java":
        raise ValueError(f"Unsupported engine {engine!r}: only 'java' is supported in alpha/v2")
    replay_mode = str(replay_mode or "normal").lower()

    bin_path = Path(bin_str)
    cache_dir = Path(cache_str)
    jar_path = Path(jar_str)
    events_path = Path(events_str) if events_str else None
    if events_path is not None and not events_path.is_file():
        events_path = None

    t0 = time.perf_counter()
    # O1b + O2: Run live replay FIRST (zero .ref.npz held in RAM during replay) into E: or /dev/shm.
    eq0_seed: dict[str, Any] | None = None
    if replay_mode == "eq0":
        seed_ref = _load_reference_selective(bin_path, cache_dir, _EQ0_SEED_REF_KEYS, use_mmap=True)
        if seed_ref is None:
            raise FileNotFoundError(
                f"Matching .ref.npz cache missing for eq0 seed: {bin_path} (fail-fast)"
            )
        try:
            eq0_seed = build_equalize_seed_from_ref(
                seed_ref, slimebin_path=bin_path, t_start_s=0.0, layout=layout,
            )
        finally:
            _close_memmaps(seed_ref)
            del seed_ref

    est_frames = estimate_slimebin_frames(bin_path)
    est_dump_bytes = max(32 * 1024 * 1024, est_frames * 1288 + 65536)
    tmp_parent = _choose_live_pose_tmp_parent(est_dump_bytes, cache_dir)
    tmpdir = Path(tempfile.mkdtemp(prefix=str(tmp_prefix), dir=tmp_parent))
    tmp_bin = tmpdir / f"{bin_path.stem}_{layout}t_{engine}_{replay_mode}.slimepose"
    try:
        if replay_mode == "eq0":
            live = run_live_jar_eq0_replay(
                bin_path,
                tmp_bin,
                seed_data=eq0_seed,
                layout=layout,
                jar_path=jar_path,
                concurrent_jvms=int(concurrent_jvms),
                gate_mode=True,
                skip_compile=True,
            )
        else:
            live = run_live_jar_replay(
                bin_path,
                tmp_bin,
                layout=layout,
                stride=stride,
                jar_path=jar_path,
                replay_threads=int(replay_threads),
                concurrent_jvms=int(concurrent_jvms),
                gate_mode=True,
                skip_compile=True,
            )
    finally:
        for leftover in (tmp_bin, Path(str(tmp_bin) + ".status.json")):
            try:
                if leftover.exists():
                    leftover.unlink()
            except Exception:
                pass
        shutil.rmtree(tmpdir, ignore_errors=True)

    # P4: Selective 35-key mmap load of .ref.npz AFTER Java replay finishes.
    ref: dict[str, Any] | None = None
    res: dict[str, Any] | None = None
    shared: dict[str, Any] | None = None
    inv: dict[str, Any] | None = None
    fctx: dict[str, Any] | None = None
    try:
        ref = _load_reference_selective(bin_path, cache_dir, GATE_PHASE2_REF_KEYS, use_mmap=True)
        if ref is None:
            raise FileNotFoundError(
                f"Matching .ref.npz cache missing in Phase 2 for {bin_path} (fail-fast; no rebuild allowed)"
            )
        events = _load_events_for_recording(events_path, ref["rec_id"])
        # Request all anomaly windows so YAW_DEG / SPIKE scans are never silently truncated past top_k = 100.
        res, shared = compare_live_and_reference(
            ref,
            live,
            events=events,
            top_k=max(top_k, 100000),
            gate_mode=True,
            return_shared=True,
            mode=replay_mode,
        )
        fctx = build_forensic_ctx(ref, live)
        inv = scan_whole_frame_invariants(
            ref,
            live,
            events=events,
            shared=shared,
            fctx=fctx,
            phase1_ref_nan_count=phase1_ref_nan,
        )

        # Annotate all anomaly windows with forensic cause classification, then keep top_k for display
        annotated_all: list[dict[str, Any]] = []
        for w in res["top_anomalies"]:
            ctx = _classify_interval_cause(w["t0_s"], w["t1_s"], w["bone"], w["channel"], ref, live, events, fctx=fctx)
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
                fctx=fctx,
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

        # Parse server_version from runner stdout ("ver=..." or "server=...") or status sidecar
        server_ver = "unknown"
        for tok in str(live.get("runner_stdout", "")).split():
            if tok.startswith("ver="):
                server_ver = tok[4:]
                break
            if tok.startswith("server="):
                server_ver = tok[7:]
                break
        if server_ver == "unknown" and isinstance(live.get("status_json"), dict):
            sv = live["status_json"].get("server_version")
            if sv:
                server_ver = str(sv)

        sf = res["stretch_and_floor"]
        out = {
            "recording": bin_path.name,
            "label": short_rec_label(bin_path.name),
            "rec_id": res["rec_id"],
            "replay_mode": replay_mode,
            "layout": layout,
            "stride": int(res["stride"]),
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
            "continuous_curve": res.get("continuous_curve"),
        }
        if replay_mode == "eq0":
            out["eq0_seed_proportions"] = (
                "ref_canonical"
                if (isinstance(eq0_seed, dict) and bool(eq0_seed.get("bone_offsets")))
                else "meta_legacy"
            )
        if raw_kpis is not None:
            out["raw_kpis"] = raw_kpis
        out["kpis"] = extract_recording_kpis(out, raw_kpis)
        return out
    finally:
        _close_memmaps(ref)
        del ref, live, res, shared, inv, fctx
        gc.collect()
        _linux_malloc_trim()


def _spike_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    """Pool entry point for Phase 2 live-vs-reference worker."""
    try:
        return _spike_worker_impl(task)
    except BaseException as exc:
        _exit_if_pool_worker_aborted(exc)
        raise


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
    "kpi11_live_vs_ref_stretch_mm": {"kpi": "KPI-11", "label": "Live max stretch dev", "unit": "mm", "direction": "lower", "reg_tol": 0.001, "imp_tol": 0.0005, "agg": "max"},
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_shard_spec(raw: str | None) -> tuple[int, int] | None:
    if raw is None or not str(raw).strip():
        return None
    parts = str(raw).strip().split("/")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Invalid --shard spec {raw!r}; expected 1-based K/N (e.g. 1/2)")
    k, n = int(parts[0]), int(parts[1])
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"Invalid --shard spec {raw!r}; require 1 <= K <= N")
    return k, n


def _resolve_eq0_seed_proportions(scan_results: list[dict[str, Any]]) -> str | None:
    vals = {
        str(r.get("eq0_seed_proportions")).strip()
        for r in scan_results
        if isinstance(r, dict)
        and isinstance(r.get("eq0_seed_proportions"), str)
        and str(r.get("eq0_seed_proportions")).strip()
    }
    if len(vals) == 1:
        return next(iter(vals))
    if len(vals) > 1:
        return "mixed"
    return None


def _extract_eq0_seed_proportions(payload: dict[str, Any]) -> str | None:
    top = payload.get("eq0_seed_proportions")
    if isinstance(top, str) and top.strip():
        return top.strip()
    recs_obj = payload.get("recordings")
    items = (
        list(recs_obj.values())
        if isinstance(recs_obj, dict)
        else (recs_obj if isinstance(recs_obj, list) else [])
    )
    vals = {
        str(r.get("eq0_seed_proportions")).strip()
        for r in items
        if isinstance(r, dict)
        and isinstance(r.get("eq0_seed_proportions"), str)
        and str(r.get("eq0_seed_proportions")).strip()
    }
    if len(vals) == 1:
        return next(iter(vals))
    if len(vals) > 1:
        return "mixed"
    return None


def _is_eq0_payload(payload: dict[str, Any]) -> bool:
    mode_s = str(payload.get("mode") or "").strip().lower()
    if mode_s.endswith("_eq0") or mode_s in ("eq0", "equalize_0s"):
        return True
    if str(payload.get("replay_mode") or "").strip().lower() == "eq0":
        return True
    if _extract_eq0_seed_proportions(payload) is not None:
        return True
    recs_obj = payload.get("recordings")
    items = (
        list(recs_obj.values())
        if isinstance(recs_obj, dict)
        else (recs_obj if isinstance(recs_obj, list) else [])
    )
    for r in items:
        if not isinstance(r, dict):
            continue
        if str(r.get("replay_mode") or "").strip().lower() == "eq0":
            return True
        cc = r.get("continuous_curve")
        if isinstance(cc, dict) and str(cc.get("mode") or "").strip().lower() == "equalize_0s":
            return True
    return False


def _check_eq0_seed_proportions_parity(
    baseline_payload: dict[str, Any],
    candidate_payload: dict[str, Any],
) -> tuple[bool, str | None, str | None]:
    base_prop = _extract_eq0_seed_proportions(baseline_payload)
    cand_prop = _extract_eq0_seed_proportions(candidate_payload)
    if not (_is_eq0_payload(baseline_payload) or _is_eq0_payload(candidate_payload)):
        return False, base_prop, cand_prop
    if base_prop is None and cand_prop is None:
        return False, None, None
    eff_base = base_prop if base_prop is not None else "meta_legacy"
    eff_cand = cand_prop if cand_prop is not None else "meta_legacy"
    mismatch = (eff_base != eff_cand) or (eff_base == "mixed") or (eff_cand == "mixed")
    return mismatch, eff_base, eff_cand


def build_baseline_payload(
    scan_results: list[dict[str, Any]],
    mode_name: str,
    layout: int,
    stride: int,
    ref_algo_hash: str,
    slimevr_git: dict[str, Any],
    ik_repo_git: dict[str, Any],
    engine: str | None = None,
    jar_sha256: str | None = None,
    eq0_seed_proportions: str | None = None,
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
            "replay_mode": r.get("replay_mode", "normal"),
            "n_frames": int(r.get("n_frames", 0)),
            "dur_s": float(r.get("dur_s", 0.0)),
            "server_version": r.get("server_version", "unknown"),
            "kpis": kpis,
        }
        if r.get("eq0_seed_proportions") is not None:
            entry["eq0_seed_proportions"] = str(r["eq0_seed_proportions"])
        if "raw_kpis" in r:
            entry["raw_kpis"] = r["raw_kpis"]
        if "raw_arm_diagnostics" in r and r["raw_arm_diagnostics"] is not None:
            entry["raw_arm_diagnostics"] = r["raw_arm_diagnostics"]
        if "continuous_curve" in r and r["continuous_curve"] is not None:
            entry["continuous_curve"] = r["continuous_curve"]
        rec_map[r["recording"]] = entry

    eff_eq0_props = eq0_seed_proportions if eq0_seed_proportions is not None else _resolve_eq0_seed_proportions(scan_results)
    out: dict[str, Any] = {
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
    if engine is not None:
        out["engine"] = str(engine)
    if jar_sha256 is not None:
        out["jar_sha256"] = str(jar_sha256)
    if eff_eq0_props is not None:
        out["eq0_seed_proportions"] = str(eff_eq0_props)
    return out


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


def _extract_recordings_cc_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract `{recording_name: continuous_curve_dict}` from a frozen baseline or scan report."""
    recs_obj = payload.get("recordings")
    out: dict[str, dict[str, Any]] = {}
    if isinstance(recs_obj, dict):
        items = list(recs_obj.items())
    elif isinstance(recs_obj, list):
        items = [(str(r.get("recording", f"rec_{i}")), r) for i, r in enumerate(recs_obj) if isinstance(r, dict)]
    else:
        return out
    for rec_name, rec in items:
        if isinstance(rec, dict) and isinstance(rec.get("continuous_curve"), dict):
            out[str(rec_name)] = rec["continuous_curve"]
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

    # Continuous-curve diff across all common recordings that carry `continuous_curve`.
    base_cc_map = _extract_recordings_cc_map(baseline_payload)
    cand_cc_map = _extract_recordings_cc_map(candidate_payload)
    common_rec_set = set(common_recs)
    cc_missing_in_cand = sorted((set(base_cc_map.keys()) & common_rec_set) - set(cand_cc_map.keys()))
    cc_common = sorted(set(base_cc_map.keys()) & set(cand_cc_map.keys()))
    cc_counts = {"IMPROVED": 0, "UNCHANGED": 0, "TRADE_OFF": 0, "REGRESSED": 0}
    cc_flags: list[dict[str, Any]] = []
    cc_per_rec: dict[str, Any] = {}
    cc_has_regression = False
    for rec_name in cc_common:
        cc_diff = diff_continuous_curve_reports(cand_cc_map[rec_name], base_cc_map[rec_name])
        for k_st in cc_counts:
            cc_counts[k_st] += int(cc_diff["counts"].get(k_st, 0))
        if cc_diff["has_regression"]:
            cc_has_regression = True
        for fl in cc_diff["flags"]:
            fl_copy = dict(fl)
            fl_copy["recording"] = rec_name
            cc_flags.append(fl_copy)
        cc_per_rec[rec_name] = {
            "verdict": cc_diff["verdict"],
            "has_regression": cc_diff["has_regression"],
            "counts": cc_diff["counts"],
            "n_flags": len(cc_diff["flags"]),
        }
    if cc_missing_in_cand:
        cc_has_regression = True
        for rec_name in cc_missing_in_cand:
            cc_counts["REGRESSED"] += 1
            cc_flags.append({
                "recording": rec_name,
                "mode": str(base_cc_map[rec_name].get("mode") or "normal"),
                "slot": "ALL",
                "status": "REGRESSED",
                "reason": "missing_continuous_curve_in_candidate",
            })
            cc_per_rec[rec_name] = {
                "verdict": "REGRESSED",
                "has_regression": True,
                "counts": {"IMPROVED": 0, "UNCHANGED": 0, "TRADE_OFF": 0, "REGRESSED": 1},
                "n_flags": 1,
                "missing_in_candidate": True,
            }

    seed_props_mismatch, base_seed_props, cand_seed_props = _check_eq0_seed_proportions_parity(
        baseline_payload, candidate_payload,
    )
    has_missing_recordings = bool(only_in_base)
    has_regression = counts["REGRESSED"] > 0 or cc_has_regression or has_missing_recordings or seed_props_mismatch
    if counts["REGRESSED"] > 0 or cc_has_regression or seed_props_mismatch:
        overall_verdict = "REGRESSED"
    elif has_missing_recordings:
        overall_verdict = "INCOMPLETE"
    elif counts["TRADE-OFF"] > 0 or cc_counts["TRADE_OFF"] > 0:
        overall_verdict = "TRADE-OFF"
    elif counts["IMPROVED"] > 0 or cc_counts["IMPROVED"] > 0:
        overall_verdict = "IMPROVED"
    else:
        overall_verdict = "UNCHANGED"

    return {
        "schema_version": 2,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": overall_verdict,
        "has_regression": has_regression,
        "has_missing_recordings": has_missing_recordings,
        "seed_proportions_mismatch": bool(seed_props_mismatch),
        "baseline_eq0_seed_proportions": base_seed_props,
        "candidate_eq0_seed_proportions": cand_seed_props,
        "n_common_recordings": len(common_recs),
        "common_recordings": common_recs,
        "only_in_baseline": only_in_base,
        "missing_baseline_recordings": only_in_base,
        "only_in_candidate": only_in_cand,
        "new_kpi_keys_in_candidate": new_in_cand_keys,
        "missing_kpi_keys_in_candidate": missing_in_cand_keys,
        "counts": counts,
        "rows": rows,
        "continuous_curve_diff": {
            "n_recordings_compared": len(cc_common),
            "missing_in_candidate": cc_missing_in_cand,
            "counts": cc_counts,
            "has_regression": cc_has_regression,
            "flags": cc_flags,
            "per_recording": cc_per_rec,
        },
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
    if diff_report.get("seed_proportions_mismatch"):
        lines.append(
            f"  ERROR: eq0_seed_proportions mismatch "
            f"(cand={diff_report.get('candidate_eq0_seed_proportions')} vs "
            f"base={diff_report.get('baseline_eq0_seed_proportions')})"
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
    cc_diff = diff_report.get("continuous_curve_diff")
    if isinstance(cc_diff, dict) and (
        int(cc_diff.get("n_recordings_compared", 0)) > 0 or bool(cc_diff.get("missing_in_candidate"))
    ):
        cc_c = cc_diff.get("counts") or {}
        lines.append("")
        lines.append(
            f"[ContinuousCurveDiff] Recs={cc_diff['n_recordings_compared']} | "
            f"IMPROVED={cc_c.get('IMPROVED', 0)} UNCHANGED={cc_c.get('UNCHANGED', 0)} "
            f"TRADE_OFF={cc_c.get('TRADE_OFF', 0)} REGRESSED={cc_c.get('REGRESSED', 0)}"
        )
        miss_cc = cc_diff.get("missing_in_candidate") or []
        if miss_cc:
            miss_cc_lbls = ", ".join(short_rec_label(r) for r in miss_cc[:10])
            suffix = "..." if len(miss_cc) > 10 else ""
            lines.append(
                f"  [FAIL] Missing continuous_curve in candidate ({len(miss_cc)}): "
                f"{miss_cc_lbls}{suffix}"
            )
        lines.append(format_continuous_diff_table(cc_diff.get("flags") or []))
    return "\n".join(lines)


def format_corpus_excursion_summary(records: list[dict[str, Any]], replay_mode: str = "normal") -> str:
    """Render Corpus Sustained >10 deg Excursion, Dead-Flat & Arm-Starvation Summary."""
    all_clean: list[tuple[str, dict[str, Any]]] = []
    n_art = 0
    starved: list[str] = []
    dead_flats: list[str] = []
    for r in records:
        cc = r.get("continuous_curve")
        if not isinstance(cc, dict):
            continue
        lbl = str(r.get("label") or r.get("recording") or "")
        for ex in cc.get("excursions_gt10") or []:
            if ex.get("classification") == "clean":
                all_clean.append((lbl, ex))
            else:
                n_art += 1
        bg = cc.get("bg_pub_health") or {}
        for sname in bg.get("arm_starvation_slots") or []:
            starved.append(f"{lbl}:{sname}(0/{bg.get('solves_completed', 0)})")
        for sname, evs in (cc.get("post_reset_convergence") or {}).items():
            for ev in evs or []:
                if ev.get("dead_flat_plateau"):
                    dead_flats.append(f"{lbl}:{sname}@rc{ev.get('rc_new')}({ev.get('reset_t_s')}s)")

    all_clean.sort(key=lambda x: (-float(x[1].get("dur_s", 0.0)), -float(x[1].get("peak_abs_deg", 0.0))))
    n_ge5 = sum(1 for _, e in all_clean if float(e.get("dur_s", 0.0)) >= 5.0)
    n_ge10 = sum(1 for _, e in all_clean if float(e.get("dur_s", 0.0)) >= 10.0)
    lines = [
        f"=== Corpus Sustained >10 deg Excursion Summary (mode={replay_mode}, recs={len(records)}) ===",
        f"  Clean excursions (>=2s): {len(all_clean)} (>=5s: {n_ge5}, >=10s: {n_ge10}) | "
        f"Labeled/artifact excursions: {n_art} | "
        f"Dead-flat plateaus: {len(dead_flats)} | Arm starvation: {len(starved)}",
    ]
    if starved:
        lines.append("  ! ARM_STARVATION: " + ", ".join(starved[:12]))
    if dead_flats:
        lines.append("  ! DEAD_FLAT_PLATEAU: " + ", ".join(dead_flats[:12]))
    if all_clean:
        lines.append("  Top Clean >10 deg Excursions:")
        lines.append("  Recording       | Slot  | Window [t0..t1]  | Dur(s) | Tier | Peak  | Mean  | Signed | Class")
        lines.append("  " + "-" * 90)
        for lbl, ex in all_clean[:20]:
            lines.append(
                f"  {lbl:15s} | {ex['slot']:5s} | [{ex['t0_s']:6.1f}..{ex['t1_s']:6.1f}] | "
                f"{ex['dur_s']:6.1f} | {ex['tier']:4s} | {ex['peak_abs_deg']:5.1f} | "
                f"{ex['mean_abs_deg']:5.1f} | {ex['signed_mean_deg']:+6.1f} | {ex['classification']}"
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
    _install_sigterm_handler()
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
        "--captures",
        "--only",
        dest="recordings",
        nargs="+",
        default=None,
        help="Recording IDs/substrings/paths (space- or comma-separated).",
    )
    ap.add_argument(
        "--shard",
        type=str,
        default=None,
        help="Optional 1-based LPT-balanced shard spec K/N (e.g. 1/2, 2/2) for parallel multi-host runs.",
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
    ap.add_argument(
        "--engine",
        default="java",
        help="Replay engine: 'java' (default, alpha/v2 single-engine JAR; legacy Python engine is retired).",
    )
    ap.add_argument(
        "--mode",
        default="normal",
        choices=("normal", "eq0", "both"),
        help="Replay mode: 'normal' (default), 'eq0' (Equalize @ 0.0 s), or 'both' (normal + eq0).",
    )
    ap.add_argument("--layout", type=int, default=9, choices=(9, 6), help="Tracker layout (default: 9).")
    ap.add_argument("--stride", type=int, default=1, help="Replay frame stride (default: 1).")
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Max parallel workers (capped by CPU/RAM/VRAM headroom guardrails).",
    )
    ap.add_argument(
        "--max-speed",
        action="store_true",
        help="Use higher CPU cap while still keeping >= 1 physical core free (>= 2 on Linux/Spark), >= 8.0 GB RAM free, and >= 6.0 GB VRAM free.",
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
    ap.add_argument("--freeze-baseline-eq0", type=Path, default=None, help="Write frozen Eq0 KPI baseline JSON to this path.")
    _bare_baseline_sentinel = Path("__BARE_DEFAULT_BASELINE__")
    ap.add_argument(
        "--diff-baseline",
        nargs="?",
        const=_bare_baseline_sentinel,
        type=Path,
        default=None,
        help=f"Diff candidate KPIs against frozen baseline JSON (default if flag given without path: {DEFAULT_BASELINE_PATH}, or {DEFAULT_BASELINE_EQ0_PATH} under --mode eq0; under --mode both, also defaults --diff-baseline-eq0 to {DEFAULT_BASELINE_EQ0_PATH}; explicit paths e.g. etalon/baseline_shark_v1.json remain supported).",
    )
    ap.add_argument(
        "--diff-baseline-eq0",
        nargs="?",
        const=DEFAULT_BASELINE_EQ0_PATH,
        type=Path,
        default=None,
        help=f"Diff Eq0 candidate KPIs against frozen Eq0 baseline JSON (default if flag given without path: {DEFAULT_BASELINE_EQ0_PATH}; explicit paths e.g. etalon/baseline_shark_v1_eq0.json remain supported).",
    )
    ap.add_argument("--diff-json-out", type=Path, default=None, help="Optional output path for standalone JSON diff table.")
    ap.add_argument("--candidate-json", type=Path, default=None, help="Optional pre-computed candidate report/baseline JSON for offline --diff-baseline.")
    args = ap.parse_args(argv)

    bare_diff_baseline = args.diff_baseline == _bare_baseline_sentinel
    if bare_diff_baseline:
        if args.mode == "eq0":
            args.diff_baseline = DEFAULT_BASELINE_EQ0_PATH
        else:
            args.diff_baseline = DEFAULT_BASELINE_PATH
            if args.mode == "both" and args.diff_baseline_eq0 is None and args.candidate_json is None:
                args.diff_baseline_eq0 = DEFAULT_BASELINE_EQ0_PATH

    eff_engine = str(args.engine or "java").strip().lower()
    if eff_engine != "java":
        print(
            f"[RefSpikeGate] ERROR: Unsupported --engine {args.engine!r}: "
            "the legacy Python engine is retired in alpha/v2; only --engine java is supported.",
            file=sys.stderr,
        )
        return 2
    args.engine = eff_engine
    shard_spec = _parse_shard_spec(args.shard)

    if args.candidate_json is not None and args.diff_baseline is None and args.diff_baseline_eq0 is None:
        print(
            "[RefSpikeGate] ERROR: --candidate-json requires --diff-baseline and/or --diff-baseline-eq0.",
            file=sys.stderr,
        )
        return 2

    # Fast offline diff path when --candidate-json is supplied without --cache-only.
    if args.candidate_json is not None and not args.cache_only:
        cand_payload = json.loads(resolve_input_path(args.candidate_json).read_text(encoding="utf-8"))
        if bare_diff_baseline and args.mode == "both" and args.diff_baseline_eq0 is None and isinstance(cand_payload.get("eq0"), dict):
            args.diff_baseline_eq0 = DEFAULT_BASELINE_EQ0_PATH
        offline_ok = True
        both_supplied = args.diff_baseline is not None and args.diff_baseline_eq0 is not None

        if args.diff_baseline is not None:
            base_payload = json.loads(resolve_input_path(args.diff_baseline).read_text(encoding="utf-8"))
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
            if not (cand_gate_clean and not diff_report["has_regression"] and not diff_report["only_in_baseline"]):
                offline_ok = False

        if args.diff_baseline_eq0 is not None:
            base_eq0 = json.loads(resolve_input_path(args.diff_baseline_eq0).read_text(encoding="utf-8"))
            if isinstance(base_eq0.get("eq0"), dict):
                base_eq0 = base_eq0["eq0"]
            cand_eq0 = cand_payload["eq0"] if isinstance(cand_payload.get("eq0"), dict) else cand_payload
            diff_report_eq0 = diff_against_baseline(base_eq0, cand_eq0)
            cand_eq0_gate_clean = _payload_gate_clean(cand_eq0)
            diff_report_eq0["candidate_gate_clean"] = cand_eq0_gate_clean
            if both_supplied:
                print()
            print(format_baseline_diff_table(diff_report_eq0))
            if not cand_eq0_gate_clean:
                print("[RefSpikeGate/eq0] FAIL: Candidate Eq0 JSON failed gate_clean invariants.", file=sys.stderr)
            diff_out_eq0 = args.diff_json_out
            if diff_out_eq0 is not None:
                if both_supplied:
                    diff_out_eq0 = diff_out_eq0.with_name(diff_out_eq0.stem + "_eq0" + diff_out_eq0.suffix)
                diff_out_eq0.parent.mkdir(parents=True, exist_ok=True)
                diff_out_eq0.write_text(json.dumps(diff_report_eq0, indent=2) + "\n", encoding="ascii")
                print(f"[RefSpikeGate/eq0] Saved JSON diff -> {diff_out_eq0}")
            if not (
                cand_eq0_gate_clean
                and not diff_report_eq0["has_regression"]
                and not diff_report_eq0["only_in_baseline"]
            ):
                offline_ok = False

        return 0 if offline_ok else 1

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
    # Deterministic LPT-balanced sharding (sorted by size desc, then name) before work dispatch
    if shard_spec is not None:
        sh_k, sh_n = shard_spec
        ordered_for_shard = sorted(rec_paths, key=lambda p: (-p.stat().st_size, p.name))
        rec_paths = sorted(
            [p for idx, p in enumerate(ordered_for_shard) if (idx % sh_n) == (sh_k - 1)],
            key=lambda p: p.name,
        )
        if not rec_paths:
            print(f"[RefSpikeGate] ERROR: Shard {sh_k}/{sh_n} selected 0 recordings.", file=sys.stderr)
            return 2
        mode_name = f"{mode_name}_shard{sh_k}of{sh_n}"
    # Sort largest-first for optimal parallel load balance (print chronologically at end)
    rec_paths_work = sorted(rec_paths, key=lambda p: (-p.stat().st_size, p.name))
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

    # Phase 1: Pre-cache & verify all .ref.npz files (warm header/selective fast-path; cold rebuilds keep max_tasks_per_child=1)
    t_cache0 = time.perf_counter()
    stamp_path = cache_dir / ".phase1_verified.json"
    verified_stamps: dict[str, dict[str, Any]] = {}
    if stamp_path.is_file():
        try:
            raw_st = json.loads(stamp_path.read_text(encoding="utf-8"))
            if isinstance(raw_st, dict):
                verified_stamps = raw_st
        except Exception:
            verified_stamps = {}

    cache_results: list[dict[str, Any]] = []
    verify_tasks: list[tuple[str, str]] = []
    cold_tasks: list[tuple[str, str, bool]] = []
    stamps_dirty = False

    for p in rec_paths_work:
        if not args.force_ref:
            hdr_info = _inspect_reference_header(p, cache_dir, cur_hash)
            if hdr_info is not None:
                st_rec = verified_stamps.get(hdr_info["cache_name"])
                if (
                    not args.cache_only
                    and isinstance(st_rec, dict)
                    and st_rec.get("size") == hdr_info["cache_size"]
                    and st_rec.get("mtime_ns") == hdr_info["cache_mtime_ns"]
                    and st_rec.get("ref_algo_hash") == cur_hash
                    and int(st_rec.get("nan_count", -1)) == 0
                ):
                    cr = {
                        "rec_id": hdr_info["rec_id"],
                        "cache_file": hdr_info["cache_file"],
                        "ref_algo_hash": hdr_info["ref_algo_hash"],
                        "n_frames": hdr_info["n_frames"],
                        "dur_s": hdr_info["dur_s"],
                        "mode_6t": hdr_info["mode_6t"],
                        "proportions_source": hdr_info["proportions_source"],
                        "max_bone_stretch_mm": hdr_info["max_bone_stretch_mm"],
                        "nan_count": 0,
                        "size_mb": hdr_info["size_mb"],
                        "rebuilt": False,
                        "wall_s": 0.0,
                    }
                    cache_results.append(cr)
                    continue
                verify_tasks.append((str(p), str(cache_dir)))
                continue
        cold_tasks.append((str(p), str(cache_dir), bool(args.force_ref)))

    if cache_results:
        for cr in cache_results:
            print(
                f"  [Cache HIT  ] {cr['rec_id']} ({cr['n_frames']:,d}f, {cr['dur_s']:.1f}s) | "
                f"stretch={cr['max_bone_stretch_mm']:.6f}mm | nans={cr['nan_count']} | {cr['size_mb']:.1f}MB | 0.0s (hdr)"
            )

    topo = discover_linux_big_little_cpus(min_free_cores=2)
    usable_pin_cpus = (
        topo["usable_cpus"]
        if (os.name != "nt" and topo["usable_cpus"] and topo["reserved_cpus"])
        else None
    )

    if verify_tasks:
        n_ver_w = max(1, min(n_cache_workers, len(verify_tasks)))
        ex = ProcessPoolExecutor(
            max_workers=n_ver_w,
            max_tasks_per_child=1,
            initializer=_pin_worker_cpus,
            initargs=(usable_pin_cpus,),
        )
        aborted = False
        try:
            futs = [ex.submit(_cache_verify_worker, t) for t in verify_tasks]
            for fut in as_completed(futs):
                cr = fut.result()
                if cr.get("nan_count", 1) == 0 and cr.get("cache_name"):
                    verified_stamps[cr["cache_name"]] = {
                        "size": int(cr["cache_size"]),
                        "mtime_ns": int(cr["cache_mtime_ns"]),
                        "ref_algo_hash": str(cr["ref_algo_hash"]),
                        "nan_count": 0,
                    }
                    stamps_dirty = True
                cr_clean = {k: v for k, v in cr.items() if k not in ("cache_name", "cache_size", "cache_mtime_ns")}
                cache_results.append(cr_clean)
                tag = "BUILT" if cr_clean["rebuilt"] else "HIT"
                print(
                    f"  [Cache {tag:5s}] {cr_clean['rec_id']} ({cr_clean['n_frames']:,d}f, {cr_clean['dur_s']:.1f}s) | "
                    f"stretch={cr_clean['max_bone_stretch_mm']:.6f}mm | nans={cr_clean['nan_count']} | "
                    f"{cr_clean['size_mb']:.1f}MB | {cr_clean['wall_s']:.1f}s"
                )
        except BaseException as exc:
            aborted = True
            _abort_executors([ex], is_kb_interrupt=isinstance(exc, KeyboardInterrupt))
            raise
        finally:
            if not aborted:
                ex.shutdown(wait=True)

    if cold_tasks and not args.force_ref:
        missing_names = [Path(t[0]).name for t in cold_tasks]
        print(
            f"[RefSpikeGate] ERROR: {len(missing_names)} recording(s) missing matching .ref.npz cache "
            f"(ref_algo_hash={cur_hash[:12]}). Fail-fast: refusing to rebuild .ref.npz (pass --force-ref to rebuild):\n  "
            + "\n  ".join(missing_names),
            file=sys.stderr,
        )
        return 2

    if cold_tasks:
        n_cold_w = max(1, min(n_cache_workers, len(cold_tasks)))
        ex = ProcessPoolExecutor(
            max_workers=n_cold_w,
            max_tasks_per_child=1,
            initializer=_pin_worker_cpus,
            initargs=(usable_pin_cpus,),
        )
        aborted = False
        try:
            futs = [ex.submit(_cache_worker, t) for t in cold_tasks]
            for fut in as_completed(futs):
                cr = fut.result()
                if cr.get("nan_count", 1) == 0 and cr.get("cache_name"):
                    verified_stamps[cr["cache_name"]] = {
                        "size": int(cr["cache_size"]),
                        "mtime_ns": int(cr["cache_mtime_ns"]),
                        "ref_algo_hash": str(cr["ref_algo_hash"]),
                        "nan_count": 0,
                    }
                    stamps_dirty = True
                cr_clean = {k: v for k, v in cr.items() if k not in ("cache_name", "cache_size", "cache_mtime_ns")}
                cache_results.append(cr_clean)
                tag = "BUILT" if cr_clean["rebuilt"] else "HIT"
                print(
                    f"  [Cache {tag:5s}] {cr_clean['rec_id']} ({cr_clean['n_frames']:,d}f, {cr_clean['dur_s']:.1f}s) | "
                    f"stretch={cr_clean['max_bone_stretch_mm']:.6f}mm | nans={cr_clean['nan_count']} | "
                    f"{cr_clean['size_mb']:.1f}MB | {cr_clean['wall_s']:.1f}s"
                )
        except BaseException as exc:
            aborted = True
            _abort_executors([ex], is_kb_interrupt=isinstance(exc, KeyboardInterrupt))
            raise
        finally:
            if not aborted:
                ex.shutdown(wait=True)

    if stamps_dirty:
        try:
            tmp_st = stamp_path.with_suffix(".tmp.json")
            tmp_st.write_text(json.dumps(verified_stamps, indent=2) + "\n", encoding="ascii")
            os.replace(tmp_st, stamp_path)
        except Exception:
            pass

    phase1_ref_nan_by_stem = {
        Path(cr["cache_file"]).name.removesuffix(".ref.npz"): int(cr["nan_count"])
        for cr in cache_results
    }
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
        diff_report_cache_eq0: dict[str, Any] | None = None
        cache_gate_clean = cache_struct_ok
        cache_eq0_gate_clean = cache_struct_ok
        loaded_cand_cache: dict[str, Any] | None = None
        if args.candidate_json is not None:
            loaded_cand_cache = json.loads(resolve_input_path(args.candidate_json).read_text(encoding="utf-8"))
            if (
                bare_diff_baseline
                and args.mode == "both"
                and args.diff_baseline_eq0 is None
                and isinstance(loaded_cand_cache.get("eq0"), dict)
            ):
                args.diff_baseline_eq0 = DEFAULT_BASELINE_EQ0_PATH
        need_cache_payload = (
            args.freeze_baseline is not None
            or ((args.diff_baseline is not None or args.diff_baseline_eq0 is not None) and loaded_cand_cache is None)
        )
        if need_cache_payload:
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

        both_cache_diffs = args.diff_baseline is not None and args.diff_baseline_eq0 is not None
        if args.diff_baseline is not None:
            base_payload = json.loads(resolve_input_path(args.diff_baseline).read_text(encoding="utf-8"))
            if loaded_cand_cache is not None:
                cand_payload = loaded_cand_cache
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

        if args.diff_baseline_eq0 is not None:
            base_eq0 = json.loads(resolve_input_path(args.diff_baseline_eq0).read_text(encoding="utf-8"))
            if isinstance(base_eq0.get("eq0"), dict):
                base_eq0 = base_eq0["eq0"]
            if loaded_cand_cache is not None:
                cand_eq0 = loaded_cand_cache["eq0"] if isinstance(loaded_cand_cache.get("eq0"), dict) else loaded_cand_cache
                cache_eq0_gate_clean = cache_struct_ok and _payload_gate_clean(cand_eq0)
            else:
                cand_eq0 = cache_baseline_payload
            assert cand_eq0 is not None
            diff_report_cache_eq0 = diff_against_baseline(base_eq0, cand_eq0)
            diff_report_cache_eq0["candidate_gate_clean"] = cache_eq0_gate_clean
            print()
            print(format_baseline_diff_table(diff_report_cache_eq0))
            if not cache_eq0_gate_clean:
                print("[RefSpikeGate/eq0] FAIL: Candidate Eq0 failed gate_clean invariants.", file=sys.stderr)
            diff_out_eq0 = args.diff_json_out
            if diff_out_eq0 is not None and both_cache_diffs:
                diff_out_eq0 = diff_out_eq0.with_name(diff_out_eq0.stem + "_eq0" + diff_out_eq0.suffix)
            if diff_out_eq0 is None and args.json_out is None:
                diff_out_eq0 = cache_dir.parent / "ref_spike_gate_diff_eq0.json"
            if diff_out_eq0 is not None:
                diff_out_eq0.parent.mkdir(parents=True, exist_ok=True)
                diff_out_eq0.write_text(json.dumps(diff_report_cache_eq0, indent=2) + "\n", encoding="ascii")
                print(f"[RefSpikeGate/eq0] Saved JSON diff -> {diff_out_eq0}")

        overall_cache_clean = cache_gate_clean and cache_eq0_gate_clean
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            cache_out_payload: dict[str, Any] = {
                "schema_version": 2,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "mode": f"{mode_name}_cache_only",
                "ref_algo_hash": cur_hash,
                "verdict": "CLEAN" if overall_cache_clean else "SPIKE-FOUND",
                "cache_wall_s": round(cache_wall_s, 3),
                "cache_records": cache_results,
            }
            if diff_report_cache is not None:
                cache_out_payload["baseline_diff"] = diff_report_cache
            if diff_report_cache_eq0 is not None:
                cache_out_payload["baseline_diff_eq0"] = diff_report_cache_eq0
            args.json_out.write_text(json.dumps(cache_out_payload, indent=2) + "\n", encoding="ascii")

        if diff_report_cache is not None or diff_report_cache_eq0 is not None:
            ok_norm = (
                True
                if diff_report_cache is None
                else (
                    cache_gate_clean
                    and not diff_report_cache["has_regression"]
                    and not diff_report_cache["only_in_baseline"]
                )
            )
            ok_eq0 = (
                True
                if diff_report_cache_eq0 is None
                else (
                    cache_eq0_gate_clean
                    and not diff_report_cache_eq0["has_regression"]
                    and not diff_report_cache_eq0["only_in_baseline"]
                )
            )
            return 0 if (ok_norm and ok_eq0) else 1
        return 0 if cache_struct_ok else 1

    # Phase 2: Compile Java runners ONCE in parent before spawning workers (zero concurrent javac races)
    modes_to_run: list[str] = ["normal", "eq0"] if args.mode == "both" else [str(args.mode)]
    if not jar_path.is_file():
        raise FileNotFoundError(f"Compiled slimevr.jar not found: {jar_path}")
    jar_sha256 = _sha256_file(jar_path)
    javac_path, _, _ = find_jdk_tools(DEFAULT_SLIMEVR_DIR)
    if "normal" in modes_to_run:
        ensure_java_runner_compiled(
            DEFAULT_ETALON_RUNNER_JAVA,
            "EtalonReplayRunner",
            jar_path,
            DEFAULT_ETALON_CLASS_CACHE,
            javac_path,
        )
    if "eq0" in modes_to_run:
        ensure_java_runner_compiled(
            DEFAULT_REF_SEEDED_RUNNER_JAVA,
            "RefSeededReplayRunner",
            jar_path,
            DEFAULT_REF_SEEDED_CLASS_CACHE,
            javac_path,
        )
    n_scan_workers, scan_res_info = compute_safe_worker_cap(
        requested=args.workers,
        n_tasks=len(rec_paths_work),
        phase="scan",
        max_speed=bool(args.max_speed),
        bin_sizes_mb=bin_sizes_mb,
    )
    phase2_pin_cpus = usable_pin_cpus

    clip_items = [
        {"path": p, "est_frames": estimate_slimebin_frames(p), "layout": args.layout}
        for p in rec_paths_work
    ]

    topo_desc = ""
    if topo["asymmetric"]:
        plan = build_spark_partitioned_plan(
            clip_items,
            big_cpus=topo["big_cpus"],
            little_cpus=topo["little_cpus"],
            max_workers=n_scan_workers,
            long_frame_thresh=LONG_CLIP_FRAME_THRESH,
        )
        topo_desc = (
            f" | spark_lpt=big({plan['big_workers']}w/{len(plan['big_cpus'])}c,"
            f"{len(plan['big_items'])}clips)+lit({plan['lit_workers']}w/{len(plan['little_cpus'])}c,"
            f"{len(plan['lit_items'])}clips)[free>={topo['free_cores_total']}]"
        )
    else:
        plan = None

    engine_src_desc = f"engine=java jar={jar_path}"

    slimevr_git = git_info(DEFAULT_SLIMEVR_DIR)
    ik_repo_git = git_info(PROJ_ROOT)

    def _run_phase2_for_mode(replay_mode: str) -> dict[str, Any]:
        print(
            f"[RefSpikeGate] Phase 2 Live-vs-Reference Scan (mode={replay_mode}): layout={args.layout}T stride={args.stride} "
            f"workers={n_scan_workers} (ram_cap={scan_res_info['ram_cap']}, "
            f"est_rss={scan_res_info['est_ram_per_worker_gb']}GB, reserve={scan_res_info['reserve_ram_gb']}GB){topo_desc} {engine_src_desc}"
        )
        t_scan0 = time.perf_counter()
        scan_results: list[dict[str, Any]] = []

        def _print_scan_done(sr: dict[str, Any]) -> None:
            ed, em = sr["err_deg"], sr["err_mm"]
            print(
                f"  [Scan DONE/{replay_mode}] {sr['label']:15s} | {sr['n_frames']:7,d}f {sr['dur_s']:7.1f}s | "
                f"deg={ed['mean']:.1f}/{ed['p95']:.1f}/{ed['max']:.1f} | "
                f"mm={em['mean']:.1f}/{em['p95']:.1f}/{em['max']:.1f} | "
                f"stretch={sr['live_internal_stretch_mm']:.6f}mm | nans={sr['live_nan_count']}+{sr['ref_nan_count']} | "
                f"anom={sr['n_anom_windows']} | unexpYaw={sr['n_unexplained_causal_yaw_windows']} | "
                f"unexpFlip={len(sr['unexplained_flips'])} | unexpLock={len(sr['unexplained_lockups'])} | "
                f"{sr['total_wall_s']:.1f}s"
            )

        run_tmp_prefix = f"slime_spike_gate_{replay_mode}_{os.getpid()}_{secrets.token_hex(4)}_"

        def _atexit_sweep() -> None:
            _sweep_run_tmp_dirs(run_tmp_prefix, cache_dir)

        atexit.register(_atexit_sweep)
        try:
            if plan is not None:
                total_conc = max(1, plan["big_workers"] + plan["lit_workers"])
                big_ex: ProcessPoolExecutor | None = None
                lit_ex: ProcessPoolExecutor | None = None
                aborted = False
                try:
                    if plan["big_items"]:
                        big_ex = ProcessPoolExecutor(
                            max_workers=max(1, plan["big_workers"]),
                            initializer=_pin_worker_cpus,
                            initargs=(plan["big_cpus"],),
                        )
                    if plan["lit_items"]:
                        lit_ex = ProcessPoolExecutor(
                            max_workers=max(1, plan["lit_workers"]),
                            initializer=_pin_worker_cpus,
                            initargs=(plan["little_cpus"],),
                        )
                    all_futs: list[Any] = []
                    if big_ex is not None:
                        for it in plan["big_items"]:
                            p = it["path"]
                            task = (
                                str(p), str(cache_dir), str(jar_path), str(events_path),
                                args.layout, args.stride, args.top_k,
                                int(it["replay_threads"]), total_conc,
                                phase1_ref_nan_by_stem.get(p.stem, 0),
                                run_tmp_prefix,
                                args.engine,
                                replay_mode,
                            )
                            all_futs.append(big_ex.submit(_spike_worker, task))
                    if lit_ex is not None:
                        for it in plan["lit_items"]:
                            p = it["path"]
                            task = (
                                str(p), str(cache_dir), str(jar_path), str(events_path),
                                args.layout, args.stride, args.top_k,
                                int(it["replay_threads"]), total_conc,
                                phase1_ref_nan_by_stem.get(p.stem, 0),
                                run_tmp_prefix,
                                args.engine,
                                replay_mode,
                            )
                            all_futs.append(lit_ex.submit(_spike_worker, task))
                    for fut in as_completed(all_futs):
                        sr = fut.result()
                        scan_results.append(sr)
                        _print_scan_done(sr)
                except BaseException as exc:
                    aborted = True
                    _abort_executors([big_ex, lit_ex], is_kb_interrupt=isinstance(exc, KeyboardInterrupt))
                    raise
                finally:
                    if not aborted:
                        if big_ex is not None:
                            big_ex.shutdown(wait=True)
                        if lit_ex is not None:
                            lit_ex.shutdown(wait=True)
            else:
                thread_list = assign_homogeneous_replay_threads(
                    clip_items,
                    workers=n_scan_workers,
                    cpu_cap=int(scan_res_info["cpu_cap"]),
                    long_frame_thresh=LONG_CLIP_FRAME_THRESH,
                    top_k_long=7,
                )
                scan_tasks = [
                    (
                        str(it["path"]), str(cache_dir), str(jar_path), str(events_path),
                        args.layout, args.stride, args.top_k,
                        int(t_req), n_scan_workers,
                        phase1_ref_nan_by_stem.get(it["path"].stem, 0),
                        run_tmp_prefix,
                        args.engine,
                        replay_mode,
                    )
                    for it, t_req in zip(clip_items, thread_list)
                ]
                pool_kwargs: dict[str, Any] = {
                    "max_workers": n_scan_workers,
                    "initializer": _pin_worker_cpus,
                    "initargs": (phase2_pin_cpus,),
                }
                ex = ProcessPoolExecutor(**pool_kwargs)
                aborted = False
                try:
                    futs = [ex.submit(_spike_worker, t) for t in scan_tasks]
                    for fut in as_completed(futs):
                        sr = fut.result()
                        scan_results.append(sr)
                        _print_scan_done(sr)
                except BaseException as exc:
                    aborted = True
                    _abort_executors([ex], is_kb_interrupt=isinstance(exc, KeyboardInterrupt))
                    raise
                finally:
                    if not aborted:
                        ex.shutdown(wait=True)
        finally:
            _sweep_run_tmp_dirs(run_tmp_prefix, cache_dir)
            atexit.unregister(_atexit_sweep)
            gc.collect()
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
        print(format_corpus_excursion_summary(scan_results, replay_mode=replay_mode))
        print()
        print(
            f"[RefSpikeGate/{replay_mode}] VERDICT={verdict} | {len(scan_results)}/{len(rec_paths)} recs | "
            f"{tot_frames:,d} frames ({tot_dur_s / 3600.0:.2f} hr) | "
            f"liveNaN={tot_live_nan} refNaN={tot_ref_nan} | "
            f"maxLiveStretch={max_live_stretch:.6f}mm maxRefStretch={max_ref_stretch:.6f}mm | "
            f"ikFlips={tot_unexp_flips} stockConstraintFlips={tot_stock_constraint_flips} "
            f"unexplainedLockups={tot_unexp_lockups} "
            f"unexplainedSpikes={tot_unexplained_spikes} unexplainedCausalYaw={tot_unexplained_causal_yaw} "
            f"unexplainedTop1={tot_unexplained_top1} totalAnom={tot_anom} | "
            f"cacheWall={cache_wall_s:.2f}s scanWall={scan_wall_s:.2f}s totalWall={total_wall_s:.2f}s"
        )

        corpus_kpis = aggregate_corpus_kpis(scan_results)
        eff_mode_tag = mode_name if replay_mode == "normal" else f"{mode_name}_{replay_mode}"
        baseline_payload = build_baseline_payload(
            scan_results=scan_results,
            mode_name=eff_mode_tag,
            layout=args.layout,
            stride=args.stride,
            ref_algo_hash=cur_hash,
            slimevr_git=slimevr_git,
            ik_repo_git=ik_repo_git,
            engine=args.engine,
            jar_sha256=jar_sha256,
        )

        freeze_target = (
            args.freeze_baseline
            if replay_mode == "normal"
            else (args.freeze_baseline_eq0 if args.freeze_baseline_eq0 is not None else (args.freeze_baseline if args.mode == "eq0" else None))
        )
        if freeze_target is not None:
            if struct_ok:
                freeze_target.parent.mkdir(parents=True, exist_ok=True)
                freeze_target.write_text(
                    json.dumps(baseline_payload, indent=2) + "\n",
                    encoding="ascii",
                )
                print(f"[RefSpikeGate/{replay_mode}] Froze baseline KPI snapshot -> {freeze_target}")
            else:
                print(
                    f"[RefSpikeGate/{replay_mode}] ERROR: Refusing to freeze baseline due to structural NaN/stretch failure "
                    f"(liveNaN={tot_live_nan}, refNaN={tot_ref_nan}, "
                    f"maxLiveStretch={max_live_stretch:.6f}mm, maxRefStretch={max_ref_stretch:.6f}mm).",
                    file=sys.stderr,
                )

        diff_target = (
            args.diff_baseline
            if replay_mode == "normal"
            else (args.diff_baseline_eq0 if args.diff_baseline_eq0 is not None else (args.diff_baseline if args.mode == "eq0" else None))
        )
        diff_report: dict[str, Any] | None = None
        if diff_target is not None:
            base_path = resolve_input_path(diff_target)
            base_payload = json.loads(base_path.read_text(encoding="utf-8"))
            if replay_mode == "eq0" and isinstance(base_payload.get("eq0"), dict):
                base_payload = base_payload["eq0"]
            diff_report = diff_against_baseline(base_payload, baseline_payload)
            diff_report["candidate_gate_clean"] = gate_clean
            print()
            print(format_baseline_diff_table(diff_report))
            if not gate_clean:
                print(
                    f"[RefSpikeGate/{replay_mode}] FAIL: Candidate failed gate_clean invariants (verdict={verdict}).",
                    file=sys.stderr,
                )
            diff_out = args.diff_json_out
            if diff_out is not None and replay_mode == "eq0" and args.mode == "both":
                diff_out = diff_out.with_name(diff_out.stem + "_eq0" + diff_out.suffix)
            if diff_out is None and args.json_out is None:
                diff_out = cache_dir.parent / (
                    "ref_spike_gate_diff.json" if replay_mode == "normal" else "ref_spike_gate_diff_eq0.json"
                )
            if diff_out is not None:
                diff_out.parent.mkdir(parents=True, exist_ok=True)
                diff_out.write_text(json.dumps(diff_report, indent=2) + "\n", encoding="ascii")
                print(f"[RefSpikeGate/{replay_mode}] Saved JSON diff -> {diff_out}")

        summary_dict = {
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
        }
        return {
            "replay_mode": replay_mode,
            "mode_tag": eff_mode_tag,
            "eq0_seed_proportions": baseline_payload.get("eq0_seed_proportions"),
            "verdict": verdict,
            "struct_ok": struct_ok,
            "gate_clean": gate_clean,
            "summary": summary_dict,
            "corpus_kpis": corpus_kpis,
            "scan_results": scan_results,
            "diff_report": diff_report,
            "freeze_target": freeze_target,
        }

    mode_runs: dict[str, dict[str, Any]] = {}
    for rm in modes_to_run:
        mode_runs[rm] = _run_phase2_for_mode(rm)

    primary_rm = "normal" if "normal" in mode_runs else modes_to_run[0]
    prim = mode_runs[primary_rm]

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": 2,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "engine": args.engine,
            "replay_mode": args.mode,
            "mode": prim["mode_tag"],
            "layout": args.layout,
            "stride": args.stride,
            "ref_algo_hash": cur_hash,
            "verdict": prim["verdict"],
            "slimevr_git": slimevr_git,
            "ik_repo_git": ik_repo_git,
            "resource_guardrails": {
                "cache": cache_res_info,
                "scan": scan_res_info,
            },
            "summary": prim["summary"],
            "corpus_kpis": prim["corpus_kpis"],
            "cache_records": cache_results,
            "recordings": prim["scan_results"],
        }
        if jar_sha256 is not None:
            payload["jar_sha256"] = jar_sha256
        if prim.get("eq0_seed_proportions") is not None:
            payload["eq0_seed_proportions"] = prim["eq0_seed_proportions"]
        if prim["diff_report"] is not None:
            payload["baseline_diff"] = prim["diff_report"]
        if "eq0" in mode_runs and primary_rm != "eq0":
            eq = mode_runs["eq0"]
            eq_obj: dict[str, Any] = {
                "mode": eq["mode_tag"],
                "verdict": eq["verdict"],
                "summary": eq["summary"],
                "corpus_kpis": eq["corpus_kpis"],
                "recordings": eq["scan_results"],
                "baseline_diff": eq["diff_report"],
            }
            if eq.get("eq0_seed_proportions") is not None:
                eq_obj["eq0_seed_proportions"] = eq["eq0_seed_proportions"]
            payload["eq0"] = eq_obj
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
        print(f"[RefSpikeGate] Saved JSON report -> {args.json_out}")

    overall_ok = True
    for rm, mr in mode_runs.items():
        dr = mr["diff_report"]
        if dr is not None:
            ok_m = bool(mr["gate_clean"] and not dr["has_regression"] and not dr["only_in_baseline"])
        elif mr["freeze_target"] is not None:
            ok_m = bool(mr["struct_ok"])
        else:
            ok_m = bool(mr["gate_clean"])
        overall_ok = overall_ok and ok_m
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
