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
from typing import Any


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

RESERVE_RAM_GB = 6.0
MIN_FREE_RAM_GB = RESERVE_RAM_GB
ESTIMATED_RAM_PER_WORKER_GB = 1.0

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


def ensure_runner_compiled(
    runner_java: Path,
    jar_path: Path,
    cache_dir: Path,
    javac_path: Path,
) -> bool:
    """Compile EtalonReplayRunner.java on demand when source or jar is newer."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cls_path = cache_dir / "EtalonReplayRunner.class"
    stamp_path = cache_dir / ".build_stamp.json"

    src_stat = runner_java.stat()
    jar_stat = jar_path.stat()
    resolved_jar = str(jar_path.resolve())
    resolved_src = str(runner_java.resolve())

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
                    or stamp.get("jar_mtime_ns") != jar_stat.st_mtime_ns
                ):
                    need_compile = True
            except Exception:
                need_compile = True
        else:
            need_compile = True

    if not need_compile:
        return False

    for old_cls in cache_dir.glob("EtalonReplayRunner*.class"):
        old_cls.unlink()

    cmd = [
        str(javac_path),
        "-encoding",
        "UTF-8",
        "-cp",
        str(jar_path),
        "-d",
        str(cache_dir),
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
            f"javac failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )

    stamp_data = {
        "src_path": resolved_src,
        "jar_path": resolved_jar,
        "src_mtime_ns": src_stat.st_mtime_ns,
        "jar_mtime_ns": jar_stat.st_mtime_ns,
        "compiled_utc": datetime.now(timezone.utc).isoformat(),
    }
    stamp_path.write_text(json.dumps(stamp_data, indent=2), encoding="utf-8")
    return True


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


def bound_workers(
    requested: int | None,
    n_tasks: int,
    max_speed: bool = False,
) -> tuple[int, str]:
    """Resolve worker count via CPU + RAM scaling; explicit requested always overrides.

    Safe default (max_speed=False):
      - CPU: max(1, cpus - 4) on Windows, max(1, cpus - 2) on Linux/Spark.
      - RAM: capped to keep >= 6.0 GB physical RAM free.
    Max-speed (max_speed=True):
      - CPU: all logical cores on Windows, max(1, cpus - 1) on Linux/Spark.
      - RAM: no 6.0 GB throttle.
    """
    n_tasks_eff = max(1, int(n_tasks))
    logical_cpus = os.cpu_count() or 1
    effective_cpus = logical_cpus
    if os.name != "nt" and hasattr(os, "sched_getaffinity"):
        try:
            aff = os.sched_getaffinity(0)
            if aff:
                effective_cpus = len(aff)
        except Exception:
            pass

    free_gb, total_gb = get_memory_gb()
    ram_text = f"free_ram={free_gb:.1f}/{total_gb:.1f} GB" if free_gb is not None else "free_ram=unknown"

    if requested is not None:
        workers = max(1, min(int(requested), n_tasks_eff))
        return workers, f"mode=override(requested={int(requested)}), {ram_text}"

    if max_speed:
        cpu_cap = logical_cpus if os.name == "nt" else max(1, effective_cpus - 1)
        workers = max(1, min(cpu_cap, n_tasks_eff))
        return workers, f"mode=max-speed, cpu_cap={cpu_cap}/{effective_cpus}, {ram_text}"

    cpu_cap = max(1, effective_cpus - 4) if os.name == "nt" else max(1, effective_cpus - 2)
    workers = min(cpu_cap, n_tasks_eff)
    if free_gb is not None:
        usable_ram_gb = max(0.0, float(free_gb) - RESERVE_RAM_GB)
        ram_cap = max(1, int(usable_ram_gb // ESTIMATED_RAM_PER_WORKER_GB))
        workers = max(1, min(workers, ram_cap))
        note = f"mode=safe, cpu_cap={cpu_cap}/{effective_cpus}, {ram_text}, ram_cap={ram_cap}"
    else:
        note = f"mode=safe, cpu_cap={cpu_cap}/{effective_cpus}, {ram_text}"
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
) -> dict[str, Any]:
    """Execute one EtalonReplayRunner invocation and return parsed JSON report."""
    out_json = out_dir / f"{rec_path.stem}_{layout}t.json"
    cp = f"{cache_dir}{os.pathsep}{jar_path}"
    cmd = [
        str(java_path),
        "-Xmx512M",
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
        action="store_true",
        help="Run all 12 sessions in sessions_highrate/.",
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
            "Explicit worker override (default: dynamic CPU/RAM guardrail: "
            "max(1, cpus-4) on Windows or max(1, cpus-2) on Linux, capped to keep >= 6.0 GB RAM free)."
        ),
    )
    parser.add_argument(
        "--max-speed",
        action="store_true",
        help=(
            "Bypass the 6.0 GB RAM reserve and use all logical cores on Windows "
            "or max(1, cpus-1) on Linux/Spark."
        ),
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
    jobs: list[tuple[Path, int, int]] = []
    for rec in recordings:
        sz = rec.stat().st_size
        for lay in layouts:
            jobs.append((rec, lay, sz))
    jobs.sort(key=lambda x: (-x[2], x[0].name, -x[1]))

    workers, ram_note = bound_workers(
        args.workers,
        len(jobs),
        max_speed=bool(args.max_speed),
    )
    compile_note = "recompiled" if recompiled else "cached"
    print(
        f"[EtalonCheck] mode={mode_name} | captures={len(recordings)} | layouts={layouts} | "
        f"stride={args.stride} | workers={workers} ({ram_note}) | runner={compile_note} ({jdk_desc})"
    )
    print(f"[EtalonCheck] jar={jar_path} | events={events_path}")

    registry = _ProcessRegistry()
    results_map: dict[tuple[str, int], dict[str, Any]] = {}

    tmp_parent: Path | None = None
    if os.name != "nt":
        tmp_parent = PROJ_ROOT / "to_delete"
        tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="slimevr_etalon_out_", dir=tmp_parent) as tmp_dir_str:
        tmp_out_dir = Path(tmp_dir_str)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {
                    pool.submit(
                        run_single_replay,
                        rec,
                        lay,
                        args.stride,
                        events_path,
                        jar_path,
                        cache_dir,
                        java_path,
                        tmp_out_dir,
                        registry,
                    ): (rec, lay)
                    for rec, lay, _ in jobs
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
