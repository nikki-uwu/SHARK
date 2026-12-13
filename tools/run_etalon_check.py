"""Self-contained Etalon replay runner, table reporter, baseline freezer, and comparator.

Runs headless native-cadence (stride=1) replay across SlimeVR `.slimebin` captures
using `tools/EtalonReplayRunner.java` against `SlimeVR-Server/dist/slimevr.jar` and
`etalon/events.csv`. Pure Python standard library, zero `to_delete/` dependencies.

Usage examples:
  python tools/run_etalon_check.py --quick
  python tools/run_etalon_check.py --full --layout both --write-baseline etalon/baseline_f322ccf0.json
  python tools/run_etalon_check.py --quick --layout 9 --compare etalon/baseline_f322ccf0.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl


TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
DEFAULT_SLIMEVR_DIR = PROJ_ROOT.parent / "SlimeVR-Server"
_SIBLING_JAR = DEFAULT_SLIMEVR_DIR / "dist" / "slimevr.jar"
_LOCAL_JAR = PROJ_ROOT / "dist" / "slimevr.jar"
DEFAULT_JAR = _SIBLING_JAR if _SIBLING_JAR.is_file() else _LOCAL_JAR
DEFAULT_EVENTS = PROJ_ROOT / "etalon" / "events.csv"
DEFAULT_SESSIONS_DIR = PROJ_ROOT / "sessions_highrate"
DEFAULT_RUNNER_JAVA = TOOLS_DIR / "EtalonReplayRunner.java"
DEFAULT_CACHE_DIR = (
    Path(tempfile.gettempdir()) / "slimevr_etalon_classes"
    if os.name == "nt"
    else PROJ_ROOT / "to_delete" / "slimevr_etalon_classes"
)

QUICK_TAGS = ("105837", "020547", "025130", "031027")

# Keep >= 10.0 GB RAM free on default (>= 8.0 GB on --max-speed) and >= 6.0 GB VRAM free.
RESERVE_RAM_GB = 10.0
RESERVE_RAM_MAX_SPEED_GB = 8.0
RESERVE_VRAM_GB = 6.0
MIN_FREE_RAM_GB = RESERVE_RAM_GB
ESTIMATED_RAM_PER_WORKER_GB = 1.0
LONG_CLIP_FRAME_THRESH = 300_000
SLIMEBIN_HEADER_BYTES = 32
SLIMEBIN_FRAME_BYTES = 776
_ARM64_BIG_PART_NUMS = frozenset({0xD85, 0xD82, 0xD4E, 0xD48, 0xD44})

SAFETY_EXCURSION_CATEGORIES = {
    "safety_sit",
    "safety_lie",
    "safety_kneel",
    "safety_crouch_hold",
    "safety_hmd_table",
    "safety_quiet_stand",
    "safety_wifi_dropout",
    "safety_hmd_freeze",
    "safety_hand_poke",
    "recovery_head_turns",
    "kinematics_seated_knee",
}

HOLD_ONSET_CATEGORIES = {
    "safety_sit",
    "safety_lie",
    "safety_kneel",
    "safety_crouch_hold",
    "safety_hmd_table",
    "kinematics_seated_knee",
}


class _MemoryStatusEx(ctypes.Structure):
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


def get_memory_gb() -> tuple[float | None, float | None]:
    """Return (free_gb, total_gb) physical RAM using pure stdlib."""
    if os.name == "nt":
        try:
            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024.0 ** 3
                return stat.ullAvailPhys / gb, stat.ullTotalPhys / gb
        except Exception:
            return None, None
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            vals: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    vals[parts[0].rstrip(":")] = int(parts[1])
            avail_kb = vals.get("MemAvailable")
            if avail_kb is None and "MemFree" in vals:
                avail_kb = (
                    vals.get("MemFree", 0)
                    + vals.get("Buffers", 0)
                    + vals.get("Cached", 0)
                )
            total_kb = vals.get("MemTotal")
            if avail_kb is not None and total_kb is not None:
                return avail_kb / (1024.0 ** 2), total_kb / (1024.0 ** 2)
    return None, None


def estimate_slimebin_frames(bin_path_or_bytes: Path | int) -> int:
    """Estimate frame count from a SLIMEHR1 `.slimebin` file size (32 B header + 776 B/frame)."""
    if isinstance(bin_path_or_bytes, Path):
        sz = bin_path_or_bytes.stat().st_size
    else:
        sz = int(bin_path_or_bytes)
    return max(0, (int(sz) - SLIMEBIN_HEADER_BYTES) // SLIMEBIN_FRAME_BYTES)


def build_replay_jvm_flags(
    replay_threads: int = 1,
    concurrent_jvms: int = 1,
    heap_max_mb: int = 1024,
    heap_init_mb: int = 256,
    extra_jvm_props: list[str] | None = None,
) -> list[str]:
    """Build tuned JVM flags for EtalonReplayRunner (ParallelGC, thread caps, -Dreplay.threads)."""
    t_eff = max(1, min(3, int(replay_threads)))
    init_mb = max(64, min(int(heap_init_mb), int(heap_max_mb)))
    flags = [
        "-XX:+UseParallelGC",
        f"-Xms{init_mb}m",
        f"-Xmx{int(heap_max_mb)}m",
    ]
    if int(concurrent_jvms) >= 4:
        flags.extend(["-XX:CICompilerCount=2", "-XX:ParallelGCThreads=2"])
    flags.append(f"-Dreplay.threads={t_eff}")
    for raw_prop in (extra_jvm_props or []):
        prop = str(raw_prop).strip()
        if not prop:
            continue
        if prop.startswith("-D"):
            flags.append(prop)
        else:
            flags.append(f"-D{prop}")
    return flags


def discover_linux_big_little_cpus(
    sysfs_root: Path | None = None,
    allowed_cpus: list[int] | None = None,
    logical_cpus: int | None = None,
    os_name: str | None = None,
    min_free_cores: int = 2,
) -> dict[str, Any]:
    """Discover Linux big/little CPU topology via sysfs while keeping >= min_free_cores free.

    Priority order:
      1. /sys/devices/system/cpu/cpu{c}/cpu_capacity
      2. /sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq
      3. /sys/devices/system/cpu/cpu{c}/regs/identification/midr_el1 (ARM64 PartNum)
    Falls back cleanly on homogeneous Linux CPUs and on Windows.
    """
    eff_os = os.name if os_name is None else str(os_name)
    if eff_os == "nt":
        n_log = int(logical_cpus or (os.cpu_count() or 1))
        return {
            "asymmetric": False,
            "source": "windows",
            "logical_cpus": n_log,
            "allowed_cpus": [],
            "big_cpus": [],
            "little_cpus": [],
            "reserved_cpus": [],
            "usable_cpus": [],
            "free_cores_total": 0,
        }

    if allowed_cpus is None:
        if not hasattr(os, "sched_getaffinity"):
            n_log = int(logical_cpus or (os.cpu_count() or 1))
            return {
                "asymmetric": False,
                "source": "no_affinity",
                "logical_cpus": n_log,
                "allowed_cpus": [],
                "big_cpus": [],
                "little_cpus": [],
                "reserved_cpus": [],
                "usable_cpus": [],
                "free_cores_total": 0,
            }
        try:
            allowed = sorted(os.sched_getaffinity(0))
        except Exception:
            allowed = list(range(os.cpu_count() or 1))
    else:
        allowed = sorted({int(c) for c in allowed_cpus})

    n_log = int(logical_cpus if logical_cpus is not None else max(os.cpu_count() or 1, len(allowed)))
    if not allowed:
        return {
            "asymmetric": False,
            "source": "empty",
            "logical_cpus": n_log,
            "allowed_cpus": [],
            "big_cpus": [],
            "little_cpus": [],
            "reserved_cpus": [],
            "usable_cpus": [],
            "free_cores_total": n_log,
        }

    base_sysfs = Path("/sys/devices/system/cpu") if sysfs_root is None else Path(sysfs_root)

    def _read_int(path: Path, base: int = 10) -> int | None:
        try:
            return int(path.read_text(encoding="ascii").strip(), base)
        except Exception:
            return None

    scores: dict[int, int] = {}
    source = "homogeneous"

    def _has_asymmetry(sc: dict[int, int]) -> bool:
        if len(sc) < 2:
            return False
        vals = sc.values()
        min_s = min(vals)
        max_s = max(vals)
        return min_s > 0 and max_s >= 1.10 * min_s

    # Priority 1: Linux EAS cpu_capacity (e.g. GB10 X925 997/1017/1024 vs A725 718/731)
    for c in allowed:
        val = _read_int(base_sysfs / f"cpu{c}" / "cpu_capacity", 10)
        if val is not None:
            scores[c] = val
    if _has_asymmetry(scores):
        source = "cpu_capacity"
    else:
        # Priority 2: cpufreq cpuinfo_max_freq (e.g. 3900000 X925 vs 2808000 A725)
        scores.clear()
        for c in allowed:
            val = _read_int(base_sysfs / f"cpu{c}" / "cpufreq" / "cpuinfo_max_freq", 10)
            if val is not None:
                scores[c] = val
        if _has_asymmetry(scores):
            source = "cpuinfo_max_freq"
        else:
            # Priority 3: ARM64 MIDR_EL1 PartNum ((midr >> 4) & 0xFFF): 0xD85=X925, 0xD87=A725
            scores.clear()
            for c in allowed:
                midr = _read_int(
                    base_sysfs / f"cpu{c}" / "regs" / "identification" / "midr_el1",
                    16,
                )
                if midr is not None:
                    part = (midr >> 4) & 0xFFF
                    scores[c] = 2 if part in _ARM64_BIG_PART_NUMS else 1
            if _has_asymmetry(scores):
                source = "midr_el1"

    already_reserved = max(0, n_log - len(allowed))
    need_reserve = max(0, int(min_free_cores) - already_reserved)
    # Always keep at least 1 usable core on tiny test containers
    need_reserve = min(need_reserve, max(0, len(allowed) - 1))

    if _has_asymmetry(scores):
        vals = scores.values()
        min_score = min(vals)
        max_score = max(vals)
        mid_score = 0.5 * (min_score + max_score)
        big_raw = [c for c in allowed if scores.get(c, min_score) >= mid_score]
        lit_raw = [c for c in allowed if scores.get(c, min_score) < mid_score]

        # Reserve cores from little cluster first (preferring cores 0 and 10 on Spark GB10).
        reserved: list[int] = []
        lit_rem = list(lit_raw)
        for pref in (0, 10):
            if len(reserved) < need_reserve and pref in lit_rem:
                lit_rem.remove(pref)
                reserved.append(pref)
        while len(reserved) < need_reserve and lit_rem:
            reserved.append(lit_rem.pop(0))
        big_rem = list(big_raw)
        while len(reserved) < need_reserve and len(big_rem) > 1:
            reserved.append(big_rem.pop(0))

        reserved.sort()
        usable = sorted(big_rem + lit_rem)
        return {
            "asymmetric": bool(big_rem and lit_rem),
            "source": source,
            "logical_cpus": n_log,
            "allowed_cpus": allowed,
            "big_cpus": sorted(big_rem),
            "little_cpus": sorted(lit_rem),
            "reserved_cpus": reserved,
            "usable_cpus": usable,
            "free_cores_total": already_reserved + len(reserved),
        }

    reserved = allowed[:need_reserve]
    usable = allowed[need_reserve:]
    return {
        "asymmetric": False,
        "source": "homogeneous",
        "logical_cpus": n_log,
        "allowed_cpus": allowed,
        "big_cpus": usable,
        "little_cpus": [],
        "reserved_cpus": reserved,
        "usable_cpus": usable,
        "free_cores_total": already_reserved + len(reserved),
    }


def build_spark_partitioned_plan(
    items_lpt: list[dict[str, Any]],
    big_cpus: list[int],
    little_cpus: list[int],
    max_workers: int | None = None,
    long_frame_thresh: int = LONG_CLIP_FRAME_THRESH,
) -> dict[str, Any]:
    """Partition LPT-ordered jobs across Spark big (X925) and little (A725) clusters.

    Guarantees:
      - Top long clips NEVER land on little (A725) cores.
      - Big cluster owns top-K clips sized to the big throughput share (~B / (B + 0.51*L)),
        with thread tokens (3T/2T/1T) bounded strictly by len(big_cpus).
      - Little cluster runs remaining shorter clips LPT (largest-first within its partition) at 1T.
      - Respects optional max_workers cap (prioritizing big cluster first).
    """
    n_items = len(items_lpt)
    n_big = max(1, len(big_cpus))
    n_lit = len(little_cpus)
    if n_items == 0:
        return {
            "big_items": [],
            "lit_items": [],
            "big_workers": 0,
            "lit_workers": 0,
            "big_cpus": list(big_cpus),
            "little_cpus": list(little_cpus),
            "big_token_used": 0,
        }

    # Decide big_k partition split
    if n_lit == 0 or n_items <= max(1, n_big - 2) or (max_workers is not None and max_workers <= max(1, n_big - 2)):
        big_k = n_items
    else:
        tot_frames = sum(max(1, int(it.get("est_frames", 1))) for it in items_lpt)
        big_share = n_big / (n_big + 0.51 * n_lit)
        acc = 0
        big_k = 0
        for idx, it in enumerate(items_lpt):
            f_i = max(1, int(it.get("est_frames", 1)))
            if big_k == 0 or (big_k < n_items - 1 and (acc + f_i) / tot_frames <= big_share + 0.02):
                acc += f_i
                big_k += 1
            else:
                break
        # Never leave big_k so large that A725 gets starved when plenty of clips exist
        if n_items >= n_big + n_lit:
            big_k = min(big_k, max(1, n_items - n_lit))

    big_raw = items_lpt[:big_k]
    lit_raw = items_lpt[big_k:]

    # Assign replay_threads for big_raw within n_big core token budget
    big_items: list[dict[str, Any]] = []
    eff_tokens: list[int] = []
    for idx, it in enumerate(big_raw):
        est_f = int(it.get("est_frames", 0))
        lay = int(it.get("layout", 9))
        # In EtalonReplayRunner, 6T auto-guards J2b and uses at most 2 active threads
        eff_max_t = 2 if lay == 6 else 3
        if idx == 0 and n_big >= 3 and (est_f >= long_frame_thresh or len(big_raw) <= 3):
            req_t = 3 if lay != 6 else 2
        elif idx in (1, 2) and est_f >= long_frame_thresh:
            if len(big_raw) <= 3 and n_big >= 9:
                req_t = min(eff_max_t, 3)
            elif n_big >= 8:
                req_t = min(eff_max_t, 2)
            else:
                req_t = 1
        elif len(big_raw) <= 3 and n_big >= 6 and est_f >= 100_000:
            req_t = min(eff_max_t, 2)
        else:
            req_t = 1
        req_t = max(1, min(req_t, n_big))
        entry = dict(it)
        entry["replay_threads"] = req_t
        entry["cluster"] = "big"
        big_items.append(entry)
        eff_tokens.append(min(req_t, eff_max_t))

    # Max concurrent big workers so initial wave token sum stays <= n_big (no X925 oversubscription)
    tok_sum = 0
    big_workers = 0
    for tk in eff_tokens:
        if big_workers == 0 or (tok_sum + tk) <= n_big:
            tok_sum += tk
            big_workers += 1
        else:
            break
    big_workers = max(1, min(big_workers, len(big_items)))

    lit_items: list[dict[str, Any]] = []
    for it in lit_raw:
        entry = dict(it)
        entry["replay_threads"] = 1
        entry["cluster"] = "little"
        lit_items.append(entry)
    lit_workers = min(len(lit_items), n_lit) if lit_items else 0

    # Enforce optional max_workers cap (always prefer big_cpus first)
    if max_workers is not None:
        mw = max(1, int(max_workers))
        if mw <= big_workers:
            # Move all items onto big cluster when worker-capped <= big_workers
            for it in lit_items:
                it["cluster"] = "big"
                big_items.append(it)
            lit_items = []
            lit_workers = 0
            big_workers = min(mw, len(big_items))
        elif big_workers + lit_workers > mw:
            lit_workers = max(0, mw - big_workers)
            if lit_workers == 0 and lit_items:
                for it in lit_items:
                    it["cluster"] = "big"
                    big_items.append(it)
                lit_items = []

    return {
        "big_items": big_items,
        "lit_items": lit_items,
        "big_workers": big_workers,
        "lit_workers": lit_workers,
        "big_cpus": list(big_cpus),
        "little_cpus": list(little_cpus),
        "big_token_used": tok_sum,
    }


def assign_homogeneous_replay_threads(
    items_lpt: list[dict[str, Any]],
    workers: int,
    cpu_cap: int,
    long_frame_thresh: int = LONG_CLIP_FRAME_THRESH,
    top_k_long: int = 0,
) -> list[int]:
    """Assign per-clip -Dreplay.threads (3 or 1) on Windows or homogeneous Linux."""
    n = len(items_lpt)
    if n == 0:
        return []
    w_eff = max(1, min(int(workers), n))
    extra_budget = max(0, int(cpu_cap) - w_eff)
    if w_eff == 1 and int(cpu_cap) >= 3:
        extra_budget = max(extra_budget, 2)

    threads: list[int] = []
    for idx, it in enumerate(items_lpt):
        est_f = int(it.get("est_frames", 0))
        is_long = (
            est_f >= long_frame_thresh
            or (top_k_long > 0 and idx < top_k_long and n >= top_k_long)
            or (top_k_long > 0 and n <= 3)
        )
        if is_long and (extra_budget >= 2 or (idx == 0 and int(cpu_cap) >= 3)):
            threads.append(3)
            extra_budget = max(0, extra_budget - 2)
        elif is_long and extra_budget >= 1:
            threads.append(2)
            extra_budget = max(0, extra_budget - 1)
        else:
            threads.append(1)
    return threads


def resolve_input_path(raw: Path) -> Path:
    """Resolve an input path against cwd first, then project root."""
    if raw.is_absolute():
        return raw
    cwd_cand = (Path.cwd() / raw).resolve()
    if cwd_cand.exists():
        return cwd_cand
    proj_cand = (PROJ_ROOT / raw).resolve()
    if proj_cand.exists():
        return proj_cand
    return cwd_cand


def resolve_output_path(raw: Path) -> Path:
    """Resolve an output path against cwd."""
    if raw.is_absolute():
        return raw
    return (Path.cwd() / raw).resolve()


def _jdk_bins_in_home(jdk_home: Path) -> tuple[Path, Path] | None:
    suffix = ".exe" if os.name == "nt" else ""
    javac = jdk_home / "bin" / f"javac{suffix}"
    java = jdk_home / "bin" / f"java{suffix}"
    if javac.is_file() and java.is_file():
        return javac, java
    return None


def find_jdk_tools(slimevr_dir: Path) -> tuple[Path, Path, str]:
    """Locate javac/java in .tooling/jdk(17), JAVA_HOME, or PATH."""
    for tooling_jdk in (
        slimevr_dir / ".tooling" / "jdk",
        PROJ_ROOT / ".tooling" / "jdk17",
        PROJ_ROOT / ".tooling" / "jdk",
    ):
        if tooling_jdk.is_dir():
            direct = _jdk_bins_in_home(tooling_jdk)
            if direct is not None:
                return direct[0], direct[1], f"tooling:{tooling_jdk}"
            for child in sorted(tooling_jdk.iterdir(), reverse=True):
                if child.is_dir():
                    found = _jdk_bins_in_home(child)
                    if found is not None:
                        return found[0], found[1], f"tooling:{child}"

    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        found = _jdk_bins_in_home(Path(java_home))
        if found is not None:
            return found[0], found[1], f"JAVA_HOME:{java_home}"

    javac_w = shutil.which("javac")
    java_w = shutil.which("java")
    if javac_w and java_w:
        return Path(javac_w), Path(java_w), f"PATH:{Path(javac_w).parent.parent}"

    if os.name == "nt":
        for base_str in (
            r"C:\Program Files\Eclipse Adoptium",
            r"C:\Program Files\Java",
            r"C:\Program Files\Microsoft",
        ):
            base = Path(base_str)
            if base.is_dir():
                for child in sorted(base.iterdir(), reverse=True):
                    if child.is_dir():
                        found = _jdk_bins_in_home(child)
                        if found is not None:
                            return found[0], found[1], f"system:{child}"

    raise FileNotFoundError(
        "Could not find JDK javac/java in SlimeVR-Server/.tooling/jdk, JAVA_HOME, or PATH."
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_JAVA_COMPILE_LOCK = threading.Lock()


@contextmanager
def _java_compile_file_lock(lock_path: Path, timeout_s: float = 120.0) -> Iterator[None]:
    """Acquire a cross-process exclusive lock on lock_path (msvcrt on Windows, fcntl on POSIX)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    locked = False
    try:
        if os.name == "nt":
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\0")
                fh.flush()
            deadline = time.monotonic() + timeout_s
            while True:
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for Java compile lock: {lock_path}")
                    time.sleep(0.05)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            locked = True
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def ensure_java_runner_compiled(
    runner_java: Path,
    main_class: str,
    jar_path: Path,
    class_cache_dir: Path,
    javac_path: Path,
) -> bool:
    """Thread-safe, cross-process locked, atomic compile of a Java replay runner."""
    class_cache_dir.mkdir(parents=True, exist_ok=True)
    cls_path = class_cache_dir / f"{main_class}.class"
    stamp_path = class_cache_dir / f".build_stamp_{main_class}.json"
    lock_path = class_cache_dir / f".compile_lock_{main_class}.lock"

    with _JAVA_COMPILE_LOCK, _java_compile_file_lock(lock_path):
        src_stat = runner_java.stat()
        jar_stat = jar_path.stat()
        resolved_src = str(runner_java.resolve())
        resolved_jar = str(jar_path.resolve())

        need_compile = False
        if not cls_path.is_file():
            need_compile = True
        else:
            cls_mtime_ns = cls_path.stat().st_mtime_ns
            if src_stat.st_mtime_ns > cls_mtime_ns or jar_stat.st_mtime_ns > cls_mtime_ns:
                need_compile = True
            elif stamp_path.is_file():
                try:
                    stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
                    if (
                        stamp.get("jar_path") != resolved_jar
                        or stamp.get("src_path") != resolved_src
                        or stamp.get("src_mtime_ns") != src_stat.st_mtime_ns
                        or stamp.get("src_size") != src_stat.st_size
                        or stamp.get("jar_mtime_ns") != jar_stat.st_mtime_ns
                        or stamp.get("jar_size") != jar_stat.st_size
                    ):
                        need_compile = True
                except Exception:
                    need_compile = True
            else:
                need_compile = True

        if not need_compile:
            return False

        for old_cls in class_cache_dir.glob(f"{main_class}*.class"):
            try:
                old_cls.unlink()
            except OSError:
                pass

        cmd = [
            str(javac_path),
            "-encoding",
            "UTF-8",
            "-cp",
            str(jar_path),
            "-d",
            str(class_cache_dir),
            str(runner_java),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{main_class} javac failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )

        stamp_data = {
            "main_class": main_class,
            "src_path": resolved_src,
            "jar_path": resolved_jar,
            "src_mtime_ns": src_stat.st_mtime_ns,
            "src_size": src_stat.st_size,
            "jar_mtime_ns": jar_stat.st_mtime_ns,
            "jar_size": jar_stat.st_size,
            "compiled_utc": datetime.now(timezone.utc).isoformat(),
        }
        tmp_stamp = stamp_path.with_suffix(f".tmp_{os.getpid()}_{threading.get_ident()}.json")
        try:
            tmp_stamp.write_text(json.dumps(stamp_data, indent=2) + "\n", encoding="ascii")
            os.replace(tmp_stamp, stamp_path)
        finally:
            if tmp_stamp.exists():
                try:
                    tmp_stamp.unlink()
                except OSError:
                    pass
        return True


def ensure_runner_compiled(
    runner_java: Path,
    jar_path: Path,
    cache_dir: Path,
    javac_path: Path,
) -> bool:
    """Compile EtalonReplayRunner.java on demand when source or jar is newer."""
    return ensure_java_runner_compiled(
        runner_java,
        "EtalonReplayRunner",
        jar_path,
        cache_dir,
        javac_path,
    )


def git_info(repo_dir: Path) -> dict[str, Any]:
    """Query git commit and dirty state if repo_dir is a git repository."""
    if not (repo_dir / ".git").exists():
        return {"present": False}
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        short = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        status = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--short"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        dirty_lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
        return {
            "present": True,
            "commit": head.stdout.strip() if head.returncode == 0 else None,
            "short": short.stdout.strip() if short.returncode == 0 else None,
            "dirty": len(dirty_lines) > 0,
            "dirty_count": len(dirty_lines),
        }
    except Exception:
        return {"present": True, "error": "git_query_failed"}


def discover_recordings(
    sessions_dir: Path,
    quick: bool,
    full: bool,
    patterns: list[str] | None,
) -> tuple[list[Path], str]:
    """Discover target .slimebin recordings based on --quick / --full / --recordings."""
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

    if full:
        return all_bins, "full"

    # Default (or --quick): 4 flagship sessions
    selected = []
    missing: list[str] = []
    for tag in QUICK_TAGS:
        matches = [p for p in all_bins if tag in p.name]
        if not matches:
            missing.append(tag)
        else:
            for m in matches:
                if m not in selected:
                    selected.append(m)
    if missing:
        raise FileNotFoundError(
            f"Missing quick flagship capture(s) {missing} in {sessions_dir}"
        )
    selected.sort(key=lambda p: p.name)
    return selected, "quick"


def _probe_free_vram_gb() -> float | None:
    """Return free GPU VRAM (GB) via nvidia-smi if available and numeric."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        best_mib: float | None = None
        for line in proc.stdout.splitlines():
            try:
                val = float(line.strip().split(",")[0])
            except ValueError:
                continue
            if best_mib is None or val > best_mib:
                best_mib = val
        return None if best_mib is None else best_mib / 1024.0
    except Exception:
        return None


def bound_workers(
    requested: int | None,
    n_tasks: int,
    max_speed: bool = False,
) -> tuple[int, str]:
    """Resolve worker count via CPU + RAM + VRAM scaling; explicit requested still obeys OS caps.

    Safe default (max_speed=False):
      - CPU: max(1, cpus - 4) on Windows; on Linux/Spark strictly leaves >= 2 physical cores free.
      - RAM: capped to keep >= 10.0 GB physical RAM free.
      - VRAM: capped when < 6.0 GB GPU VRAM remains free on Windows.
    Max-speed (max_speed=True):
      - CPU: still leaves >= 1 physical core free (max(1, cpus - 2) on Windows SMT; >= 2 on Linux/Spark).
      - RAM: still capped to keep >= 8.0 GB physical RAM free.
      - VRAM: still capped when < 6.0 GB GPU VRAM remains free on Windows.
    """
    n_tasks_eff = max(1, int(n_tasks))
    logical_cpus = os.cpu_count() or 1
    effective_cpus = logical_cpus
    linux_usable_cpus = max(1, logical_cpus - 2)
    if os.name != "nt":
        topo = discover_linux_big_little_cpus(min_free_cores=2)
        if topo["allowed_cpus"]:
            effective_cpus = len(topo["allowed_cpus"])
        if topo["usable_cpus"]:
            linux_usable_cpus = len(topo["usable_cpus"])

    free_gb, total_gb = get_memory_gb()
    ram_text = f"free_ram={free_gb:.1f}/{total_gb:.1f} GB" if free_gb is not None else "free_ram=unknown"
    free_vram_gb = _probe_free_vram_gb() if os.name == "nt" else None
    vram_text = f", free_vram={free_vram_gb:.1f} GB" if free_vram_gb is not None else ""

    if os.name == "nt":
        cpu_cap = max(1, effective_cpus - 2) if max_speed else max(1, effective_cpus - 4)
    else:
        cpu_cap = linux_usable_cpus

    eff_reserve_ram = max(8.0, RESERVE_RAM_MAX_SPEED_GB) if max_speed else max(10.0, RESERVE_RAM_GB)

    if requested is not None:
        workers = max(1, min(int(requested), cpu_cap, n_tasks_eff))
        mode_tag = f"override(requested={int(requested)})"
    else:
        workers = min(cpu_cap, n_tasks_eff)
        mode_tag = "max-speed" if max_speed else "safe"

    ram_note = ""
    if free_gb is not None:
        usable_ram_gb = max(0.0, float(free_gb) - eff_reserve_ram)
        ram_cap = max(1, int(usable_ram_gb // ESTIMATED_RAM_PER_WORKER_GB))
        workers = max(1, min(workers, ram_cap))
        ram_note = f", reserve={eff_reserve_ram:.1f}GB, ram_cap={ram_cap}"

    vram_note = ""
    if free_vram_gb is not None and free_vram_gb < RESERVE_VRAM_GB:
        workers = 1
        vram_note = f", vram_cap=1(<{RESERVE_VRAM_GB:.1f}GB)"

    workers = max(1, min(workers, n_tasks_eff))
    note = f"mode={mode_tag}, cpu_cap={cpu_cap}/{effective_cpus}, {ram_text}{ram_note}{vram_text}{vram_note}"
    return workers, note


class _ProcessRegistry:
    """Tracks live child Popen handles so Ctrl-C / abort leaves zero stray java processes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen[str]] = set()

    def add(self, proc: subprocess.Popen[str]) -> None:
        with self._lock:
            self._procs.add(proc)

    def remove(self, proc: subprocess.Popen[str]) -> None:
        with self._lock:
            self._procs.discard(proc)

    def terminate_all(self) -> None:
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        for p in procs:
            try:
                if p.poll() is None:
                    p.wait(timeout=3)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass


def run_single_replay(
    rec_path: Path,
    layout: int,
    stride: int,
    events_path: Path,
    jar_path: Path,
    cache_dir: Path,
    java_path: Path,
    out_dir: Path,
    registry: _ProcessRegistry,
    replay_threads: int = 1,
    concurrent_jvms: int = 1,
    jvm_props: list[str] | None = None,
    cpu_mask: list[int] | None = None,
) -> dict[str, Any]:
    """Execute one EtalonReplayRunner invocation and return parsed JSON report."""
    out_json = out_dir / f"{rec_path.stem}_{layout}t.json"
    cp = f"{cache_dir}{os.pathsep}{jar_path}"
    jvm_flags = build_replay_jvm_flags(
        replay_threads=replay_threads,
        concurrent_jvms=concurrent_jvms,
        heap_max_mb=1024 if replay_threads > 1 else 512,
        heap_init_mb=256,
        extra_jvm_props=jvm_props,
    )
    cmd = [
        str(java_path),
        *jvm_flags,
        "-cp",
        cp,
        "EtalonReplayRunner",
        "--slimebin",
        str(rec_path),
        "--events",
        str(events_path),
        "--out",
        str(out_json),
        "--stride",
        str(stride),
        "--layout",
        str(layout),
    ]
    if os.name != "nt" and cpu_mask:
        taskset_bin = shutil.which("taskset")
        if taskset_bin:
            mask_str = ",".join(str(int(c)) for c in cpu_mask)
            cmd = [taskset_bin, "-c", mask_str, *cmd]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    registry.add(proc)
    try:
        stdout, stderr = proc.communicate()
    finally:
        registry.remove(proc)

    if proc.returncode != 0:
        raise RuntimeError(
            f"EtalonReplayRunner failed for {rec_path.name} ({layout}T) rc={proc.returncode}:\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )
    if not out_json.is_file():
        raise FileNotFoundError(f"Expected runner JSON not written: {out_json}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def short_rec_label(rec_name: str) -> str:
    stem = rec_name[:-9] if rec_name.endswith(".slimebin") else rec_name
    return stem[4:] if stem.startswith("rec_") else stem


def format_strap_cell(report: dict[str, Any]) -> str:
    strap = report.get("strap_self_id", {})
    ng = strap.get("n_green", 0)
    ae = strap.get("active_edges", 0)
    locked = strap.get("locked_green", False)
    tag = "L" if locked else "-"
    return f"{ng}/{ae} ({tag})"


def format_table(runs: list[dict[str, Any]]) -> str:
    headers = [
        "Recording",
        "Layout",
        "PASS/WARN/FAIL",
        "Anom",
        "Strap",
        "Stretch",
        "Slips",
        "Recenters",
    ]
    rows: list[list[str]] = []
    for r in runs:
        s = r.get("summary", {})
        strap = r.get("strap_self_id", {})
        pwf = f"{s.get('n_pass', 0)}/{s.get('n_warn', 0)}/{s.get('n_fail', 0)} ({s.get('n_events', 0)})"
        stretch = f"{s.get('max_bone_stretch_mm', 0.0):.5f} mm"
        rows.append([
            short_rec_label(r["recording"]),
            f"{r['layout']}T",
            pwf,
            str(s.get("n_anomalies", 0)),
            format_strap_cell(r),
            stretch,
            str(strap.get("n_slip_events", 0)),
            str(s.get("recenter_triggers", 0)),
        ])

    widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))

    right_align = {3, 6, 7}

    def _fmt_row(vals: list[str]) -> str:
        cells = []
        for i, v in enumerate(vals):
            cells.append(v.rjust(widths[i]) if i in right_align else v.ljust(widths[i]))
        return " | ".join(cells)

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    for row in rows:
        lines.append(_fmt_row(row))
    return "\n".join(lines)


def compute_aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    anom_types: Counter[str] = Counter()
    by_layout: dict[str, dict[str, Any]] = {}
    tot_pass = tot_warn = tot_fail = tot_events = tot_anom = 0
    tot_slips = tot_rec = tot_nan = 0
    max_stretch = 0.0
    recordings_seen: set[str] = set()

    for r in runs:
        recordings_seen.add(r["recording"])
        lay_key = f"{r['layout']}T"
        s = r.get("summary", {})
        strap = r.get("strap_self_id", {})
        anoms = r.get("anomalies", [])

        n_ev = int(s.get("n_events", 0))
        n_p = int(s.get("n_pass", 0))
        n_w = int(s.get("n_warn", 0))
        n_f = int(s.get("n_fail", 0))
        n_a = int(s.get("n_anomalies", len(anoms)))
        n_sl = int(strap.get("n_slip_events", 0))
        n_rc = int(s.get("recenter_triggers", 0))
        n_na = int(s.get("nan_count", 0))
        st_mm = float(s.get("max_bone_stretch_mm", 0.0))

        tot_events += n_ev
        tot_pass += n_p
        tot_warn += n_w
        tot_fail += n_f
        tot_anom += n_a
        tot_slips += n_sl
        tot_rec += n_rc
        tot_nan += n_na
        max_stretch = max(max_stretch, st_mm)

        if lay_key not in by_layout:
            by_layout[lay_key] = {
                "n_recordings": 0,
                "n_events": 0,
                "n_pass": 0,
                "n_warn": 0,
                "n_fail": 0,
                "n_anomalies": 0,
                "anomalies_by_type": {},
                "n_slips": 0,
                "n_recenters": 0,
                "nan_count": 0,
                "max_bone_stretch_mm": 0.0,
            }
        bl = by_layout[lay_key]
        bl["n_recordings"] += 1
        bl["n_events"] += n_ev
        bl["n_pass"] += n_p
        bl["n_warn"] += n_w
        bl["n_fail"] += n_f
        bl["n_anomalies"] += n_a
        bl["n_slips"] += n_sl
        bl["n_recenters"] += n_rc
        bl["nan_count"] += n_na
        bl["max_bone_stretch_mm"] = round(max(bl["max_bone_stretch_mm"], st_mm), 6)

        lay_anom_cnt: Counter[str] = Counter(bl["anomalies_by_type"])
        for a in anoms:
            atype = str(a.get("type", "UNKNOWN"))
            anom_types[atype] += 1
            lay_anom_cnt[atype] += 1
        bl["anomalies_by_type"] = dict(sorted(lay_anom_cnt.items()))

    return {
        "n_runs": len(runs),
        "n_recordings": len(recordings_seen),
        "n_events": tot_events,
        "n_pass": tot_pass,
        "n_warn": tot_warn,
        "n_fail": tot_fail,
        "n_anomalies": tot_anom,
        "anomalies_by_type": dict(sorted(anom_types.items())),
        "n_slips": tot_slips,
        "n_recenters": tot_rec,
        "nan_count": tot_nan,
        "max_bone_stretch_mm": round(max_stretch, 6),
        "by_layout": by_layout,
    }


def build_consolidated_payload(
    runs: list[dict[str, Any]],
    mode: str,
    layouts: list[int],
    stride: int,
    jar_path: Path,
    events_path: Path,
    runner_java: Path,
    slimevr_dir: Path,
    wall_elapsed_s: float,
) -> dict[str, Any]:
    server_git = git_info(slimevr_dir)
    ik_git = git_info(PROJ_ROOT)
    jar_versions = sorted({str(r.get("server_version", "unknown")) for r in runs})
    agg = compute_aggregate(runs)
    return {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "layouts": layouts,
        "stride": stride,
        "wall_elapsed_s": round(wall_elapsed_s, 3),
        "server_version": jar_versions[0] if len(jar_versions) == 1 else jar_versions,
        "slimevr_git": server_git,
        "ik_repo_git": ik_git,
        "artifacts": {
            "jar_path": str(jar_path.resolve()),
            "jar_size_bytes": jar_path.stat().st_size,
            "jar_sha256": sha256_file(jar_path),
            "events_path": str(events_path.resolve()),
            "events_sha256": sha256_file(events_path),
            "runner_path": str(runner_java.resolve()),
            "runner_sha256": sha256_file(runner_java),
        },
        "aggregate": agg,
        "runs": runs,
    }


def compare_against_baseline(
    runs: list[dict[str, Any]],
    baseline_data: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    """Compare current runs vs frozen baseline.

    Returns (regressions, improvements, infos).
    Regressions trigger non-zero exit:
      - NEW FAIL event status (not FAIL in baseline)
      - NEW anomaly (higher count for any (type, slot) pair)
      - > 0.5 deg regression on error/excursion metrics or reset app_mae_active_deg
      - New NaN or bone stretch >= 0.01 mm
      - Missing baseline comparison entry for a current run
    """
    regressions: list[str] = []
    improvements: list[str] = []
    infos: list[str] = []

    base_runs_raw = baseline_data.get("runs")
    if base_runs_raw is None and "recording" in baseline_data:
        base_runs_raw = [baseline_data]
    if not isinstance(base_runs_raw, list):
        raise ValueError("Invalid baseline JSON: missing 'runs' list")

    base_map: dict[tuple[str, int], dict[str, Any]] = {
        (str(r["recording"]), int(r["layout"])): r for r in base_runs_raw
    }

    for cur in runs:
        rec = str(cur["recording"])
        lay = int(cur["layout"])
        tag = f"{short_rec_label(rec)} [{lay}T]"
        base = base_map.get((rec, lay))
        if base is None:
            regressions.append(f"{tag}: missing from baseline")
            continue

        # 1. NaN / bone stretch safety regressions
        cur_sum = cur.get("summary", {})
        base_sum = base.get("summary", {})
        if int(cur_sum.get("nan_count", 0)) > int(base_sum.get("nan_count", 0)):
            regressions.append(
                f"{tag}: NEW NaN count {base_sum.get('nan_count', 0)} -> {cur_sum.get('nan_count', 0)}"
            )
        if (
            float(cur_sum.get("max_bone_stretch_mm", 0.0)) >= 0.01
            and float(base_sum.get("max_bone_stretch_mm", 0.0)) < 0.01
        ):
            regressions.append(
                f"{tag}: NEW bone stretch >= 0.01 mm ({cur_sum.get('max_bone_stretch_mm')} mm)"
            )

        # 2. Event comparisons (NEW FAIL, improvements, > 0.5 deg regressions)
        base_events = {str(e["event_id"]): e for e in base.get("events", [])}
        for ce in cur.get("events", []):
            eid = str(ce["event_id"])
            cat = str(ce.get("category", ""))
            be = base_events.get(eid)
            if be is None:
                infos.append(f"{tag} {eid} ({cat}): new event not in baseline (status={ce.get('status')})")
                if ce.get("status") == "FAIL":
                    regressions.append(f"{tag} {eid} ({cat}): NEW FAIL (new event)")
                continue

            cs = str(ce.get("status", ""))
            bs = str(be.get("status", ""))
            if cs == "FAIL" and bs != "FAIL":
                regressions.append(
                    f"{tag} {eid} ({cat}): NEW FAIL ({bs} -> FAIL) | {ce.get('detail', '')}"
                )
            elif bs == "FAIL" and cs != "FAIL":
                improvements.append(f"{tag} {eid} ({cat}): {bs} -> {cs}")
            elif bs == "WARN" and cs == "PASS":
                improvements.append(f"{tag} {eid} ({cat}): WARN -> PASS")
            elif bs == "PASS" and cs == "WARN":
                infos.append(f"{tag} {eid} ({cat}): PASS -> WARN | {ce.get('detail', '')}")

            # > 0.5 deg error / unwanted excursion checks
            c_end = ce.get("endErrorWrappedDeg")
            b_end = be.get("endErrorWrappedDeg")
            if c_end is not None and b_end is not None:
                d_end = float(c_end) - float(b_end)
                if d_end > 0.5:
                    regressions.append(
                        f"{tag} {eid} ({cat}): endErrorWrappedDeg regressed +{d_end:.2f} deg "
                        f"({float(b_end):.2f} -> {float(c_end):.2f})"
                    )
                elif d_end < -0.5:
                    improvements.append(
                        f"{tag} {eid} ({cat}): endErrorWrappedDeg improved {d_end:.2f} deg "
                        f"({float(b_end):.2f} -> {float(c_end):.2f})"
                    )

            if cat in SAFETY_EXCURSION_CATEGORIES or eid == "E171":
                c_pull = ce.get("maxPullDeg")
                b_pull = be.get("maxPullDeg")
                if c_pull is not None and b_pull is not None:
                    d_pull = float(c_pull) - float(b_pull)
                    if d_pull > 0.5:
                        regressions.append(
                            f"{tag} {eid} ({cat}): maxPullDeg regressed +{d_pull:.3f} deg "
                            f"({float(b_pull):.3f} -> {float(c_pull):.3f})"
                        )

            if cat in HOLD_ONSET_CATEGORIES:
                c_on = ce.get("onsetToHoldExcursionDeg")
                b_on = be.get("onsetToHoldExcursionDeg")
                if c_on is not None and b_on is not None:
                    d_on = float(c_on) - float(b_on)
                    if d_on > 0.5:
                        regressions.append(
                            f"{tag} {eid} ({cat}): onsetToHoldExcursionDeg regressed +{d_on:.3f} deg "
                            f"({float(b_on):.3f} -> {float(c_on):.3f})"
                        )

        # 3. Reset MAE checks (> 0.5 deg)
        base_resets = {
            (int(x["rc_old"]), int(x["rc_new"])): x for x in base.get("resets", [])
        }
        for cr in cur.get("resets", []):
            key = (int(cr["rc_old"]), int(cr["rc_new"]))
            br = base_resets.get(key)
            if br is None:
                continue
            cm = cr.get("app_mae_active_deg")
            bm = br.get("app_mae_active_deg")
            if cm is not None and bm is not None:
                dm = float(cm) - float(bm)
                if dm > 0.5:
                    regressions.append(
                        f"{tag} reset rc={key[0]}->{key[1]}: app_mae_active_deg regressed +{dm:.2f} deg "
                        f"({float(bm):.2f} -> {float(cm):.2f})"
                    )

        # 4. Anomaly comparisons (NEW anomaly or increased count per (type, slot))
        cur_anoms = cur.get("anomalies", [])
        base_anoms = base.get("anomalies", [])
        cur_cnt: Counter[tuple[str, str]] = Counter(
            (str(a.get("type", "")), str(a.get("slot", ""))) for a in cur_anoms
        )
        base_cnt: Counter[tuple[str, str]] = Counter(
            (str(a.get("type", "")), str(a.get("slot", ""))) for a in base_anoms
        )
        for key, cnt in sorted(cur_cnt.items()):
            bcnt = base_cnt.get(key, 0)
            if cnt > bcnt:
                sample = next(
                    (a for a in cur_anoms if a.get("type") == key[0] and a.get("slot") == key[1]),
                    {},
                )
                regressions.append(
                    f"{tag}: NEW anomaly {key[0]} [{key[1]}] count {bcnt} -> {cnt} "
                    f"(e.g. t={sample.get('t_start_s')}..{sample.get('t_end_s')}s: {sample.get('detail', '')})"
                )
        for key, bcnt in sorted(base_cnt.items()):
            cnt = cur_cnt.get(key, 0)
            if cnt < bcnt:
                improvements.append(
                    f"{tag}: anomaly {key[0]} [{key[1]}] reduced {bcnt} -> {cnt}"
                )

    return regressions, improvements, infos


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run headless Etalon replay verification and compare against frozen baselines."
    )
    parser.add_argument(
        "--jar",
        type=Path,
        default=DEFAULT_JAR,
        help=f"Path to slimevr.jar (default: {DEFAULT_JAR})",
    )
    parser.add_argument(
        "--events",
        type=Path,
        default=DEFAULT_EVENTS,
        help=f"Path to events.csv (default: {DEFAULT_EVENTS})",
    )
    parser.add_argument(
        "--sessions-dir",
        type=Path,
        default=DEFAULT_SESSIONS_DIR,
        help=f"Directory containing rec_*.slimebin captures (default: {DEFAULT_SESSIONS_DIR})",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--quick",
        action="store_true",
        help="Run the 4 flagship sessions: 105837, 020547, 025130, 031027 (default when neither --quick nor --full is given).",
    )
    mode_group.add_argument(
        "--full",
        "--all",
        dest="full",
        action="store_true",
        help="Run all sessions in sessions_highrate/.",
    )
    parser.add_argument(
        "--recordings",
        nargs="+",
        default=None,
        help="Optional capture substrings/filenames to run instead of --quick/--full.",
    )
    parser.add_argument(
        "--layout",
        choices=("9", "6", "both"),
        default="both",
        help="Tracker layout(s) to replay: 9, 6, or both (default: both).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Replay stride passed to EtalonReplayRunner (default: 1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Explicit worker ceiling (still bounded by CPU/RAM/VRAM guardrails: "
            ">= 1 physical core free on Windows / >= 2 on Linux/Spark, >= 10.0 GB RAM free default / >= 8.0 GB --max-speed, >= 6.0 GB VRAM free)."
        ),
    )
    parser.add_argument(
        "--max-speed",
        action="store_true",
        help=(
            "Use higher Windows CPU cap (effective_cpus-2, >= 1 physical core free; >= 2 cores free on Linux/Spark) "
            "while still enforcing >= 8.0 GB RAM free and >= 6.0 GB VRAM free."
        ),
    )
    parser.add_argument(
        "--jvm-prop",
        action="append",
        default=None,
        help="Repeatable extra JVM system property passed as -D<prop> to EtalonReplayRunner (e.g. probe.bgRef=false).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Directory for compiled EtalonReplayRunner .class cache (default: {DEFAULT_CACHE_DIR}).",
    )
    parser.add_argument(
        "--write-baseline",
        type=Path,
        default=None,
        help="Write consolidated baseline JSON (metadata, aggregate summary, per-run/per-event scores).",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Compare current run against frozen baseline JSON; exits non-zero on regression.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_wall0 = time.perf_counter()

    jar_path = resolve_input_path(args.jar)
    events_path = resolve_input_path(args.events)
    sessions_dir = resolve_input_path(args.sessions_dir)
    runner_java = DEFAULT_RUNNER_JAVA.resolve()
    slimevr_dir = DEFAULT_SLIMEVR_DIR.resolve()
    cache_dir = resolve_output_path(args.cache_dir)

    if not jar_path.is_file():
        print(f"[ERROR] slimevr.jar not found: {jar_path}", file=sys.stderr)
        return 2
    if not events_path.is_file():
        print(f"[ERROR] events.csv not found: {events_path}", file=sys.stderr)
        return 2
    if not sessions_dir.is_dir():
        print(f"[ERROR] sessions_highrate dir not found: {sessions_dir}", file=sys.stderr)
        return 2
    if not runner_java.is_file():
        print(f"[ERROR] EtalonReplayRunner.java not found: {runner_java}", file=sys.stderr)
        return 2
    if args.stride < 1:
        print(f"[ERROR] --stride must be >= 1, got {args.stride}", file=sys.stderr)
        return 2
    if args.workers is not None and args.workers < 1:
        print(f"[ERROR] --workers must be >= 1, got {args.workers}", file=sys.stderr)
        return 2

    compare_path: Path | None = None
    baseline_data: dict[str, Any] | None = None
    if args.compare is not None:
        compare_path = resolve_input_path(args.compare)
        if not compare_path.is_file():
            print(f"[ERROR] Baseline JSON not found: {compare_path}", file=sys.stderr)
            return 2
        baseline_data = json.loads(compare_path.read_text(encoding="utf-8"))

    javac_path, java_path, jdk_desc = find_jdk_tools(slimevr_dir)
    recompiled = ensure_runner_compiled(runner_java, jar_path, cache_dir, javac_path)

    recordings, mode_name = discover_recordings(
        sessions_dir, quick=args.quick, full=args.full, patterns=args.recordings
    )
    layouts = [9, 6] if args.layout == "both" else [int(args.layout)]

    # Schedule largest captures first (LPT) across worker threads for minimal wall time
    jobs: list[tuple[Path, int, int, int]] = []
    for rec in recordings:
        sz = rec.stat().st_size
        est_f = estimate_slimebin_frames(sz)
        for lay in layouts:
            jobs.append((rec, lay, sz, est_f))
    jobs.sort(key=lambda x: (-x[2], x[0].name, -x[1]))

    workers, ram_note = bound_workers(
        args.workers,
        len(jobs),
        max_speed=bool(args.max_speed),
    )
    topo = discover_linux_big_little_cpus(min_free_cores=2)
    extra_jvm_props = list(args.jvm_prop or [])
    compile_note = "recompiled" if recompiled else "cached"
    topo_note = ""
    if topo["asymmetric"]:
        topo_note = (
            f" | topology=big({len(topo['big_cpus'])})+little({len(topo['little_cpus'])}) "
            f"[free>={topo['free_cores_total']}, src={topo['source']}]"
        )
    print(
        f"[EtalonCheck] mode={mode_name} | captures={len(recordings)} | layouts={layouts} | "
        f"stride={args.stride} | workers={workers} ({ram_note}){topo_note} | runner={compile_note} ({jdk_desc})"
    )
    print(f"[EtalonCheck] jar={jar_path} | events={events_path}")

    registry = _ProcessRegistry()
    results_map: dict[tuple[str, int], dict[str, Any]] = {}

    tmp_parent = PROJ_ROOT / "to_delete" / "_tmp_etalon_out"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="slimevr_etalon_out_", dir=tmp_parent) as tmp_dir_str:
        tmp_out_dir = Path(tmp_dir_str)
        try:
            job_dicts = [
                {"rec": rec, "layout": lay, "size": sz, "est_frames": est_f}
                for rec, lay, sz, est_f in jobs
            ]
            if topo["asymmetric"]:
                plan = build_spark_partitioned_plan(
                    job_dicts,
                    big_cpus=topo["big_cpus"],
                    little_cpus=topo["little_cpus"],
                    max_workers=workers,
                    long_frame_thresh=LONG_CLIP_FRAME_THRESH,
                )
                total_conc = max(1, plan["big_workers"] + plan["lit_workers"])
                big_pool = ThreadPoolExecutor(max_workers=max(1, plan["big_workers"])) if plan["big_items"] else None
                lit_pool = ThreadPoolExecutor(max_workers=max(1, plan["lit_workers"])) if plan["lit_items"] else None
                try:
                    fut_map: dict[Any, tuple[Path, int]] = {}
                    if big_pool is not None:
                        for it in plan["big_items"]:
                            fut = big_pool.submit(
                                run_single_replay,
                                it["rec"],
                                it["layout"],
                                args.stride,
                                events_path,
                                jar_path,
                                cache_dir,
                                java_path,
                                tmp_out_dir,
                                registry,
                                it["replay_threads"],
                                total_conc,
                                extra_jvm_props,
                                plan["big_cpus"],
                            )
                            fut_map[fut] = (it["rec"], it["layout"])
                    if lit_pool is not None:
                        for it in plan["lit_items"]:
                            fut = lit_pool.submit(
                                run_single_replay,
                                it["rec"],
                                it["layout"],
                                args.stride,
                                events_path,
                                jar_path,
                                cache_dir,
                                java_path,
                                tmp_out_dir,
                                registry,
                                it["replay_threads"],
                                total_conc,
                                extra_jvm_props,
                                plan["little_cpus"],
                            )
                            fut_map[fut] = (it["rec"], it["layout"])
                    for fut in as_completed(fut_map):
                        rec, lay = fut_map[fut]
                        results_map[(rec.name, lay)] = fut.result()
                finally:
                    if big_pool is not None:
                        big_pool.shutdown(wait=True)
                    if lit_pool is not None:
                        lit_pool.shutdown(wait=True)
            else:
                logical_cpus = os.cpu_count() or 1
                if os.name == "nt":
                    cpu_cap = max(1, logical_cpus - 2) if args.max_speed else max(1, logical_cpus - 4)
                    cpu_mask: list[int] | None = None
                else:
                    usable = topo["usable_cpus"]
                    cpu_cap = len(usable) if usable else max(1, logical_cpus - 2)
                    cpu_mask = usable if (usable and topo["reserved_cpus"]) else None
                thread_list = assign_homogeneous_replay_threads(
                    job_dicts,
                    workers=workers,
                    cpu_cap=cpu_cap,
                    long_frame_thresh=LONG_CLIP_FRAME_THRESH,
                    top_k_long=0,
                )
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_map = {
                        pool.submit(
                            run_single_replay,
                            it["rec"],
                            it["layout"],
                            args.stride,
                            events_path,
                            jar_path,
                            cache_dir,
                            java_path,
                            tmp_out_dir,
                            registry,
                            t_req,
                            workers,
                            extra_jvm_props,
                            cpu_mask,
                        ): (it["rec"], it["layout"])
                        for it, t_req in zip(job_dicts, thread_list)
                    }
                    for fut in as_completed(fut_map):
                        rec, lay = fut_map[fut]
                        rep = fut.result()
                        results_map[(rec.name, lay)] = rep
        except KeyboardInterrupt:
            registry.terminate_all()
            print("\n[EtalonCheck] Interrupted; terminated active JVM workers.", file=sys.stderr)
            return 130
        except Exception as exc:
            registry.terminate_all()
            print(f"\n[ERROR] Replay failed: {exc}", file=sys.stderr)
            return 1

    # Restore canonical ordering: chronological recording, 9T then 6T
    ordered_runs: list[dict[str, Any]] = []
    for rec in recordings:
        for lay in layouts:
            ordered_runs.append(results_map[(rec.name, lay)])

    wall_s = time.perf_counter() - t_wall0
    agg = compute_aggregate(ordered_runs)

    print()
    print(format_table(ordered_runs))
    print()
    for lay_key in [f"{lay}T" for lay in layouts]:
        bl = agg["by_layout"].get(lay_key)
        if bl is not None:
            print(
                f"Layout {lay_key}: {bl['n_recordings']} captures | "
                f"PASS={bl['n_pass']} WARN={bl['n_warn']} FAIL={bl['n_fail']} (total {bl['n_events']}) | "
                f"anomalies={bl['n_anomalies']} {bl['anomalies_by_type']} | "
                f"slips={bl['n_slips']} recenters={bl['n_recenters']} "
                f"maxStretch={bl['max_bone_stretch_mm']:.5f} mm nans={bl['nan_count']}"
            )
    print(
        f"Total   : {agg['n_runs']} runs ({agg['n_recordings']} captures) in {wall_s:.2f} s | "
        f"PASS={agg['n_pass']} WARN={agg['n_warn']} FAIL={agg['n_fail']} (total {agg['n_events']}) | "
        f"anomalies={agg['n_anomalies']} {agg['anomalies_by_type']}"
    )

    if args.write_baseline is not None:
        out_path = resolve_output_path(args.write_baseline)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = build_consolidated_payload(
            runs=ordered_runs,
            mode=mode_name,
            layouts=layouts,
            stride=args.stride,
            jar_path=jar_path,
            events_path=events_path,
            runner_java=runner_java,
            slimevr_dir=slimevr_dir,
            wall_elapsed_s=wall_s,
        )
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[EtalonCheck] Wrote baseline JSON: {out_path}")

    if baseline_data is not None:
        regressions, improvements, infos = compare_against_baseline(ordered_runs, baseline_data)
        print()
        print(f"[Compare] Against {compare_path}:")
        if improvements:
            print(f"  Improvements ({len(improvements)}):")
            for line in improvements:
                print(f"    + {line}")
        if infos:
            print(f"  Notes ({len(infos)}):")
            for line in infos:
                print(f"    * {line}")
        if regressions:
            print(f"  REGRESSIONS ({len(regressions)}):")
            for line in regressions:
                print(f"    ! {line}")
            print("[Compare] FAIL: regressions detected.")
            return 1
        print("  Regressions (0): PASS (no new FAILs, no new anomalies, no > 0.5 deg regressions).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
