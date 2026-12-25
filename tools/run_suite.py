#!/usr/bin/env python3
"""Standard SHARK test suite runner for Windows and DGX Spark (stdlib + optional psutil)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import fnmatch
import importlib.util
import os
import platform
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Iterator

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None

THREAD_CAPS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "TORCH_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
DEFAULT_SPARK_DIR = "/home/nikki/Inverse Kinematic Heading Recovery"
SPARK_TASKSET_CPUS = "1-9,11-19"  # 18 cores (reserves cores 0 and 10 for :8002 + OS)
SPARK_TASKSET_CORE_COUNT = 18
SPARK_SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
]
PYTEST_WORKER_GB = 4.0
MIN_FREE_RAM_GB = 5.0
MIN_FREE_VRAM_GB = 3.0
WIN_PYTEST_CEILING = 8
ARM_PYTEST_CEILING = 10
SPIKE_GATE_ARGS = [
    "tools/run_ref_spike_gate.py", "--all", "--layout", "9",
    "--engine", "java", "--mode", "both", "--max-speed",
    "--diff-baseline", "etalon/baseline_shark_v2.json",
    "--diff-baseline-eq0", "etalon/baseline_shark_v2_eq0.json",
]
_PRINT_LOCK = threading.Lock()


def log(msg: str, *, err: bool = False) -> None:
    with _PRINT_LOCK:
        print(msg, file=sys.stderr if err else sys.stdout, flush=True)


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "tools").is_dir() and (p / "etalon").is_dir():
            return p
    return here.parents[1]


def free_ram_gb() -> float:
    if os.name == "nt":
        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = _MemStatus(dwLength=ctypes.sizeof(_MemStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.ullAvailPhys / (1024.0 ** 3)
        return 0.0
    try:
        mem_kb = {
            parts[0][:-1]: int(parts[1])
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
            if len(parts := line.split()) >= 2 and parts[0].endswith(":")
        }
        return mem_kb.get("MemAvailable", mem_kb.get("MemFree", 0)) / (1024.0 ** 2)
    except OSError:
        return 0.0


def _probe_free_vram_gb() -> float | None:
    """Use the host RAM budget alone if the GPU reports no separate VRAM."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    values = [int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()]
    return max(values) / 1024.0 if values else None


def compute_workers(
    free_cores: int,
    worker_gb: float = PYTEST_WORKER_GB,
    min_free_ram_gb: float = MIN_FREE_RAM_GB,
) -> tuple[int, dict[str, object]]:
    logical = os.cpu_count() or 2
    effective = logical
    if os.name != "nt" and hasattr(os, "sched_getaffinity"):
        try:
            aff = os.sched_getaffinity(0)
            if aff:
                effective = len(aff)
        except OSError:
            pass
    arch = platform.machine().lower() or "unknown"
    is_arm = ("arm" in arch) or ("aarch64" in arch)
    req_free = max(1, int(free_cores))
    avail_gb = free_ram_gb()
    vram_gb = _probe_free_vram_gb()
    usable_gb = max(0.0, avail_gb - max(MIN_FREE_RAM_GB, min_free_ram_gb))
    ram_cap = int(usable_gb // worker_gb)

    if is_arm and os.name != "nt":
        phys = logical
        already_reserved = max(0, logical - effective)
        effective_spark_cores = effective
        # Account for wrap_arm_taskset (1-9,11-19 = 18 cores) without double-subtracting.
        if logical == 20 and effective > SPARK_TASKSET_CORE_COUNT and shutil.which("taskset"):
            effective_spark_cores = SPARK_TASKSET_CORE_COUNT
            already_reserved = max(already_reserved, logical - effective_spark_cores)
        need_extra_free = max(0, req_free - already_reserved)
        core_cap = max(1, effective_spark_cores - need_extra_free)
        ceiling = ARM_PYTEST_CEILING
    else:
        phys = logical if is_arm else max(1, logical // 2)
        eff_phys = effective if is_arm else max(1, effective // 2)
        already_reserved = max(0, phys - eff_phys)
        need_extra_free = max(0, req_free - already_reserved)
        core_cap = max(1, eff_phys - need_extra_free)
        ceiling = WIN_PYTEST_CEILING

    workers = min(ceiling, core_cap, ram_cap)
    if vram_gb is not None and vram_gb < MIN_FREE_VRAM_GB:
        workers = 0
    return workers, {
        "arch": arch,
        "is_arm": is_arm,
        "logical": logical,
        "effective": effective,
        "phys": phys,
        "already_reserved": already_reserved,
        "ceiling": ceiling,
        "ram_cap": ram_cap,
        "free_ram_gb": round(avail_gb, 2),
        "worker_gb": worker_gb,
        "min_free_ram_gb": max(MIN_FREE_RAM_GB, min_free_ram_gb),
        "free_vram_gb": vram_gb,
    }


def _wait_for_pytest_workers(free_cores: int) -> int:
    """Recheck locally at dispatch, after any Spark lock or prior test pass."""
    while True:
        workers, _ = compute_workers(free_cores)
        if workers > 0:
            return workers
        time.sleep(5)


def resolve_python(repo_root: Path) -> str:
    if override := os.environ.get("SHARK_PYTHON", "").strip():
        return override
    if os.name == "nt":
        conda_py = Path.home() / "anaconda3" / "python.exe"
        return str(conda_py) if conda_py.is_file() else sys.executable
    venv_py = repo_root / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.is_file() else sys.executable


def _has_xdist(py: str) -> bool:
    try:
        if Path(py).resolve() == Path(sys.executable).resolve():
            return importlib.util.find_spec("xdist") is not None
    except OSError:
        pass
    proc = subprocess.run(
        [py, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('xdist') else 1)"],
        capture_output=True,
    )
    return proc.returncode == 0


def resolve_gradle(repo_root: Path) -> tuple[Path, Path, Path, Path]:
    server_dir = repo_root.parent / "SlimeVR-Server"
    jdk_dir = server_dir / ".tooling" / "jdk" / "jdk-17.0.21.1+2"
    gradlew = server_dir / ("gradlew.bat" if os.name == "nt" else "gradlew")
    return server_dir, jdk_dir, gradlew, repo_root / "tools" / "gradle_parallel_tests.init.gradle.kts"


def _discover_gradle_tests(test_root: Path) -> list[tuple[str, str]]:
    """Return list of (class_stem, dotted_fqcn) under a Gradle subproject's src/test tree."""
    out: list[tuple[str, str]] = []
    if not test_root.is_dir():
        return out
    for lang_dir in ("java", "kotlin"):
        base = test_root / lang_dir
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix in (".kt", ".java"):
                rel = p.relative_to(base).with_suffix("")
                out.append((p.stem, ".".join(rel.parts)))
    return out


def _matches_any_test(flt: str, entries: list[tuple[str, str]]) -> bool:
    for stem, fqcn in entries:
        if fnmatch.fnmatchcase(stem, flt) or fnmatch.fnmatchcase(fqcn, flt):
            return True
    if "." in flt:
        head = flt.rsplit(".", 1)[0]
        for stem, fqcn in entries:
            if fnmatch.fnmatchcase(stem, head) or fnmatch.fnmatchcase(fqcn, head):
                return True
    return False


def route_gradle_test_filters(server_dir: Path, gtests: list[str]) -> tuple[list[str], list[str]]:
    """Split --gradle-test filters into (:server:core:test, :server:desktop:test) buckets."""
    core_tests = _discover_gradle_tests(server_dir / "server" / "core" / "src" / "test")
    desktop_tests = _discover_gradle_tests(server_dir / "server" / "desktop" / "src" / "test")
    core_filters: list[str] = []
    desktop_filters: list[str] = []
    for flt in gtests:
        in_desktop = _matches_any_test(flt, desktop_tests)
        in_core = _matches_any_test(flt, core_tests)
        if in_desktop and not in_core:
            desktop_filters.append(flt)
        elif in_desktop and in_core:
            core_filters.append(flt)
            desktop_filters.append(flt)
        else:
            core_filters.append(flt)
    return core_filters, desktop_filters


def build_env(java_home: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(THREAD_CAPS)
    if java_home is not None and java_home.is_dir():
        env["JAVA_HOME"] = str(java_home)
    return env


def run_step(
    label: str, cmd: list[str], *, cwd: Path, env: dict[str, str],
    dry_run: bool, allow_exit_codes: tuple[int, ...] = (0,),
) -> int:
    printable = subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd)
    log(f"[step] {label}\n  cwd: {cwd}\n  cmd: {printable}")
    if dry_run:
        return 0
    rc = subprocess.call(cmd, cwd=str(cwd), env=env)
    if rc not in allow_exit_codes:
        log(f"[FAIL] {label} exited with code {rc}", err=True)
    elif rc != 0:
        log(f"[note] {label} exited with allowed code {rc}")
    return rc


def wrap_arm_taskset(cmd: list[str], is_arm: bool) -> list[str]:
    if os.name != "nt" and is_arm and shutil.which("taskset"):
        return ["taskset", "-c", SPARK_TASKSET_CPUS, *cmd]
    return cmd


class _PeakRssTracker:
    """Background 0.5 s process-tree RSS monitor (uses psutil when available)."""

    def __init__(self, enabled: bool) -> None:
        self._enabled = bool(enabled and psutil is not None)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.peak_bytes: int = 0

    def _sample(self) -> None:
        assert psutil is not None
        try:
            root = psutil.Process(os.getpid())
            total = int(root.memory_info().rss)
            for child in root.children(recursive=True):
                try:
                    total += int(child.memory_info().rss)
                except Exception:
                    pass
            with self._lock:
                if total > self.peak_bytes:
                    self.peak_bytes = total
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(0.5)

    def start(self) -> None:
        if not self._enabled:
            return
        self._sample()
        self._thread = threading.Thread(target=self._loop, name="run_suite_rss", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._enabled:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                return
        self._sample()

    def format_gb(self) -> str:
        with self._lock:
            peak = self.peak_bytes
        if not self._enabled or peak <= 0:
            return "n/a"
        return f"{peak / (1024.0 ** 3):.2f}GB"


@contextmanager
def _local_linux_flock(repo_root: Path, wait_lock: bool, dry_run: bool) -> Iterator[int]:
    """Acquire exclusive flock on to_delete/.spark_suite.lock for direct Linux/Spark runs."""
    if os.name == "nt":
        yield 0
        return
    if dry_run:
        lock_path = repo_root / "to_delete" / ".spark_suite.lock"
        log(f"[flock] dry-run: would acquire {'blocking' if wait_lock else 'non-blocking'} flock on {lock_path}")
        yield 0
        return
    if os.environ.get("SHARK_SUITE_LOCK_HELD") == "1":
        yield 0
        return
    import fcntl

    lock_dir = repo_root / "to_delete"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".spark_suite.lock"
    fh = lock_path.open("a+", encoding="ascii")
    flags = fcntl.LOCK_EX if wait_lock else (fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        try:
            fcntl.flock(fh.fileno(), flags)
        except BlockingIOError:
            log("[spark] Spark busy: lock held (re-run with --wait to queue)", err=True)
            yield 75
            return
        yield 0
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            fh.close()
        except OSError:
            pass


def _check_tools_pure_ascii(repo_root: Path, dry_run: bool) -> int:
    log("[step] Python pure-ASCII hygiene check (tools/ + pyproject.toml)")
    if dry_run:
        return 0
    targets = [p for p in sorted((repo_root / "tools").rglob("*.py")) if "__pycache__" not in p.parts]
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        targets.append(pyproject)
    hits: list[str] = []
    for p in targets:
        raw = p.read_bytes()
        if any(b > 127 for b in raw):
            rel = p.relative_to(repo_root).as_posix()
            for ln_no, ln_bytes in enumerate(raw.splitlines(), 1):
                if any(b > 127 for b in ln_bytes):
                    hits.append(f"{rel}:{ln_no}")
                    if len(hits) >= 20:
                        break
    if hits:
        log(f"[FAIL] Pure-ASCII check found non-ASCII bytes ({len(hits)}+ lines): {', '.join(hits[:10])}", err=True)
        return 1
    log(f"  Pure-ASCII: PASS ({len(targets)} files, 0 bytes > 127)")
    return 0


def run_local_python(args: argparse.Namespace, repo_root: Path, workers: int, is_arm: bool) -> int:
    py, env, targets = resolve_python(repo_root), build_env(), list(args.py_target or [])
    has_xdist = _has_xdist(py)
    serial_xdist = ["-n", "0"] if has_xdist else []

    py_files = [t.split("::", 1)[0] for t in targets if t.split("::", 1)[0].endswith(".py")]
    compile_cmd = [py, "-m", "py_compile", *py_files] if py_files else [py, "-m", "compileall", "-q", "tools"]
    rc = run_step("Python syntax compile (tools/)", compile_cmd, cwd=repo_root, env=env, dry_run=args.dry_run)
    if rc != 0:
        return rc

    if not args.dry_run:
        workers = _wait_for_pytest_workers(args.free_cores)
    if args.tier == "fast":
        pytest_cmd = (
            [py, "-m", "pytest", *serial_xdist, "--durations=10", *targets]
            if targets
            else [py, "-m", "pytest", *serial_xdist, "--durations=10", "-m", "not slow and not tier2"]
        )
        rc_fast = run_step(
            "Python fast pytest (single-process)",
            wrap_arm_taskset(pytest_cmd, is_arm),
            cwd=repo_root,
            env=env,
            dry_run=args.dry_run,
        )
        if rc_fast != 0:
            return rc_fast
        return 0 if targets else _check_tools_pure_ascii(repo_root, args.dry_run)

    allow_tgt = (0, 5) if targets else (0,)
    single_file_target = (len(targets) == 1) and not (repo_root / targets[0].split("::", 1)[0]).is_dir()
    if single_file_target or not has_xdist or workers <= 1:
        if not has_xdist and not single_file_target and workers > 1:
            log("[note] pytest-xdist not installed; running Python Pass 1 serially.")
        p1 = [py, "-m", "pytest", *serial_xdist, "--durations=10", "-m", "not tier2", *targets]
        p1_label = "Python Pass 1 (serial, non-tier2)"
    else:
        p1 = [py, "-m", "pytest", "-n", str(workers), "--dist", "loadgroup", "--durations=10", "-m", "not tier2", *targets]
        p1_label = "Python Pass 1 (parallel loadgroup, non-tier2)"
    rc1 = run_step(p1_label, wrap_arm_taskset(p1, is_arm), cwd=repo_root, env=env, dry_run=args.dry_run, allow_exit_codes=allow_tgt)
    if rc1 not in allow_tgt:
        return rc1

    if not args.dry_run:
        _wait_for_pytest_workers(args.free_cores)
    p2 = [py, "-m", "pytest", *serial_xdist, "--durations=10", "-m", "tier2", *targets]
    rc2 = run_step("Python Pass 2 (serial tier2)", wrap_arm_taskset(p2, is_arm), cwd=repo_root, env=env, dry_run=args.dry_run, allow_exit_codes=(0, 5))
    if rc2 not in (0, 5):
        return rc2
    if targets and not args.dry_run and rc1 == 5 and rc2 == 5:
        log("[FAIL] No pytest items collected across Pass 1 and Pass 2 for --py-target.", err=True)
        return 5
    if not targets:
        return _check_tools_pure_ascii(repo_root, args.dry_run)
    return 0


def _append_targeted_gradle_tasks(cmd: list[str], server_dir: Path, gtests: list[str]) -> None:
    core_filters, desktop_filters = route_gradle_test_filters(server_dir, gtests)
    if core_filters:
        cmd.append(":server:core:test")
        for fqcn in core_filters:
            cmd.extend(["--tests", fqcn])
    if desktop_filters:
        cmd.append(":server:desktop:test")
        for fqcn in desktop_filters:
            cmd.extend(["--tests", fqcn])


def run_local_gradle(args: argparse.Namespace, repo_root: Path) -> int:
    server_dir, jdk_dir, gradlew, init_script = resolve_gradle(repo_root)
    env, gtests = build_env(java_home=jdk_dir), list(args.gradle_test or [])
    if args.tier == "fast":
        if not gtests:
            return 0
        cmd = [str(gradlew), "--init-script", str(init_script)]
        _append_targeted_gradle_tasks(cmd, server_dir, gtests)
        cmd.append("-PexcludeSoak")
        return run_step("Gradle targeted fast test", cmd, cwd=server_dir, env=env, dry_run=args.dry_run)
    if args.tier == "full":
        cmd = [str(gradlew), "--init-script", str(init_script)]
        if gtests:
            _append_targeted_gradle_tasks(cmd, server_dir, gtests)
        else:
            cmd.extend([":server:core:test", ":server:desktop:test"])
        cmd.append("-PexcludeSoak")
        rc = run_step("Gradle Pass 1 (parallel -PexcludeSoak)", cmd, cwd=server_dir, env=env, dry_run=args.dry_run)
        if rc != 0 or not args.with_soak:
            return rc
        soak = [str(gradlew), ":server:core:test", "--rerun", "--tests", "*PerformanceAndLeakSoakTest", "--no-daemon"]
        return run_step("Gradle Tier 2 standalone soak", soak, cwd=server_dir, env=env, dry_run=args.dry_run)
    t3 = [str(gradlew), "--init-script", str(init_script), "spotlessCheck", ":server:core:test", ":server:desktop:test", ":server:desktop:shadowJar", "-PexcludeSoak", "--rerun-tasks", "--no-daemon"]
    rc = run_step("Gradle Tier 3 clean release gate", t3, cwd=server_dir, env=env, dry_run=args.dry_run)
    if rc != 0:
        return rc
    soak = [str(gradlew), ":server:core:test", "--rerun", "--tests", "*PerformanceAndLeakSoakTest", "--no-daemon"]
    return run_step("Gradle Tier 2 standalone soak (release)", soak, cwd=server_dir, env=env, dry_run=args.dry_run)


def build_spark_remote_script(remote_dir: str, inner_cmds: list[str], wait_lock: bool) -> str:
    q_dir = shlex.quote(remote_dir)
    lock_path = f"{remote_dir}/to_delete/.spark_suite.lock"
    q_lock = shlex.quote(lock_path)
    flock_flag = "" if wait_lock else "-E 75 -n "
    exports = " ".join(f"{k}={v}" for k, v in THREAD_CAPS.items())
    body = "set -e; export SHARK_SUITE_LOCK_HELD=1; " + " && ".join(inner_cmds)
    return (
        f"set -e; mkdir -p {q_dir}/to_delete; cd {q_dir}; "
        f"export {exports}; "
        f"read load1 _ < /proc/loadavg; echo \"[spark] 1-min loadavg=$load1 lock={lock_path}\"; "
        f"flock {flock_flag}{q_lock} taskset -c {SPARK_TASKSET_CPUS} bash -c {shlex.quote(body)} "
        f"|| {{ rc=$?; if [ $rc -eq 75 ]; then echo '[spark] Spark busy: lock held (re-run with --wait to queue)' >&2; fi; exit $rc; }}"
    )


def run_spark_ssh(args: argparse.Namespace, repo_root: Path, run_py_suite: bool, run_spike_gate: bool) -> int:
    spark_host = os.environ.get("SPARK_HOST", "").strip()
    remote_dir = os.environ.get("SPARK_REMOTE_DIR", "").strip() or DEFAULT_SPARK_DIR
    if not spark_host:
        if not args.dry_run:
            log("[FAIL] SPARK_HOST environment variable is not set.", err=True)
            return 2
        spark_host = "${SPARK_HOST}"
    rem_py = shlex.quote(f"{remote_dir}/.venv/bin/python")
    inner_cmds: list[str] = []
    if run_py_suite:
        py_tier = "full" if args.tier == "release" else args.tier
        sub = [f"{rem_py} tools/run_suite.py --tier {shlex.quote(py_tier)} --host spark --python-only --free-cores {int(args.free_cores)}"]
        sub.extend(f"--py-target {shlex.quote(t)}" for t in (args.py_target or []))
        inner_cmds.append(" ".join(sub))
    if run_spike_gate:
        inner_cmds.append(f"{rem_py} " + " ".join(shlex.quote(a) for a in SPIKE_GATE_ARGS))
    parts = ([f"tier={args.tier} python"] if run_py_suite else []) + (["42/42 continuous spike gate"] if run_spike_gate else [])
    script = build_spark_remote_script(remote_dir, inner_cmds, wait_lock=args.wait)
    return run_step(
        f"Spark SSH ({' + '.join(parts)})",
        ["ssh", *SPARK_SSH_OPTS, spark_host, script],
        cwd=repo_root,
        env=build_env(),
        dry_run=args.dry_run,
    )


def run_both_parallel(args: argparse.Namespace, repo_root: Path, workers: int, is_arm: bool) -> int:
    """Coordinate concurrent Windows + Spark lanes without running spike gate outside release."""
    if args.tier == "fast":
        log("[FAIL] --host both is not supported with --tier fast; use --host win or --host spark.", err=True)
        return 2
    if args.gradle_only:
        log("[note] --gradle-only set; running Gradle on Windows only (skipping Spark Python jobs).")
        return run_local_gradle(args, repo_root)

    results = {"win": 0, "spark": 0}
    if args.tier == "release":
        def _win_lane() -> None:
            try:
                rc = run_local_python(args, repo_root, workers, is_arm)
                if rc != 0:
                    results["win"] = rc
                    return
                if not args.python_only:
                    results["win"] = run_local_gradle(args, repo_root)
            except Exception as exc:
                log(f"[FAIL] Windows lane raised unexpected exception: {exc}", err=True)
                results["win"] = 1

        def _spark_lane() -> None:
            try:
                if args.python_only:
                    results["spark"] = run_spark_ssh(args, repo_root, run_py_suite=True, run_spike_gate=False)
                else:
                    results["spark"] = run_spark_ssh(args, repo_root, run_py_suite=False, run_spike_gate=True)
            except Exception as exc:
                log(f"[FAIL] Spark lane raised unexpected exception: {exc}", err=True)
                results["spark"] = 1

        if args.python_only:
            log("[parallel] Running Windows Python release lane concurrently with Spark Python --tier full")
        else:
            log("[parallel] Running Windows release lane concurrently with Spark 42/42 continuous spike gate")
    else:
        # --tier full --host both: overlap Windows Gradle + Spark Python --tier full (never spike gate).
        def _win_lane() -> None:
            try:
                if args.python_only:
                    results["win"] = run_local_python(args, repo_root, workers, is_arm)
                else:
                    results["win"] = run_local_gradle(args, repo_root)
            except Exception as exc:
                log(f"[FAIL] Windows lane raised unexpected exception: {exc}", err=True)
                results["win"] = 1

        def _spark_lane() -> None:
            try:
                results["spark"] = run_spark_ssh(args, repo_root, run_py_suite=True, run_spike_gate=False)
            except Exception as exc:
                log(f"[FAIL] Spark lane raised unexpected exception: {exc}", err=True)
                results["spark"] = 1

        win_desc = "Windows Python" if args.python_only else "Windows Gradle"
        log(f"[parallel] Running {win_desc} concurrently with Spark Python --tier full")

    if args.dry_run:
        _win_lane()
        _spark_lane()
    else:
        t_win, t_spark = threading.Thread(target=_win_lane), threading.Thread(target=_spark_lane)
        t_win.start()
        t_spark.start()
        t_win.join()
        t_spark.join()
    log(f"[parallel] Done: win_rc={results['win']} spark_rc={results['spark']}")
    return results["win"] if results["win"] != 0 else results["spark"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SHARK standard test runner (Windows + DGX Spark).")
    ap.add_argument("--tier", choices=("fast", "full", "release"), default="fast")
    ap.add_argument("--host", choices=("auto", "win", "spark", "both"), default="auto")
    ap.add_argument("--py-target", action="append", default=[], help="Targeted pytest file or nodeid (repeatable).")
    ap.add_argument("--gradle-test", action="append", default=[], help="Targeted Gradle test FQCN (repeatable).")
    ap.add_argument("--python-only", action="store_true", help="Run only Python checks.")
    ap.add_argument("--gradle-only", action="store_true", help="Run only Gradle checks.")
    ap.add_argument("--with-soak", action="store_true", help="Include standalone Tier 2 Gradle soak on --tier full.")
    ap.add_argument("--free-cores", type=int, default=1, help="Physical cores to keep free (default: 1).")
    ap.add_argument("--wait", action="store_true", help="Block on Spark flock instead of fail-fast flock -n.")
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands, env, workers, and routing only.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    if args.python_only and args.gradle_only:
        log("[FAIL] Cannot combine --python-only and --gradle-only.", err=True)
        return 2
    repo_root, on_win = find_repo_root(), (os.name == "nt")
    spark_set = bool(os.environ.get("SPARK_HOST", "").strip())
    eff_host = (
        ("both" if (args.tier == "release" and spark_set and not args.gradle_only and not args.python_only) else "win")
        if (args.host == "auto" and on_win)
        else ("spark" if args.host == "auto" else args.host)
    )
    workers, hw = compute_workers(args.free_cores, worker_gb=PYTEST_WORKER_GB)
    server_dir, jdk_dir, _, _ = resolve_gradle(repo_root)
    log(f"[plan] tier={args.tier} host={args.host} -> effective={eff_host} repo={repo_root}")
    log(
        f"[hw]   arch={hw['arch']} logical={hw['logical']} effective={hw['effective']} phys={hw['phys']} "
        f"free_ram_gb={hw['free_ram_gb']} free_cores={args.free_cores} "
        f"-> pytest_workers={workers} (cap {hw['ceiling']}, {PYTEST_WORKER_GB:.1f} GB/w, floor {MIN_FREE_RAM_GB:.1f} GB)"
    )
    log("[env]  " + " ".join(f"{k}={v}" for k, v in THREAD_CAPS.items()))
    if on_win:
        log(f"[java] JAVA_HOME={jdk_dir} (server={server_dir})")

    tracker = _PeakRssTracker(enabled=not args.dry_run)
    tracker.start()
    rc = 0
    try:
        if on_win:
            if eff_host == "win":
                if not args.gradle_only:
                    rc = run_local_python(args, repo_root, workers, bool(hw["is_arm"]))
                if rc == 0 and not args.python_only:
                    rc = run_local_gradle(args, repo_root)
            elif eff_host == "both":
                rc = run_both_parallel(args, repo_root, workers, bool(hw["is_arm"]))
            else:
                if args.gradle_only:
                    log("[FAIL] Gradle tests run on Windows only (not Spark).", err=True)
                    rc = 2
                else:
                    if not args.python_only:
                        log("[note] Gradle runs on Windows only; skipping Gradle on --host spark.")
                    rc = run_spark_ssh(
                        args,
                        repo_root,
                        run_py_suite=True,
                        run_spike_gate=(args.tier == "release" and not args.python_only),
                    )
        else:
            if eff_host != "spark":
                log(f"[FAIL] On Linux/Spark, --host must be 'spark' or 'auto' (got {args.host!r}).", err=True)
                rc = 2
            elif args.gradle_only:
                log("[FAIL] Gradle tests run on Windows only.", err=True)
                rc = 2
            else:
                with _local_linux_flock(repo_root, wait_lock=args.wait, dry_run=args.dry_run) as lock_rc:
                    if lock_rc != 0:
                        rc = lock_rc
                    else:
                        rc = run_local_python(args, repo_root, workers, bool(hw["is_arm"]))
                        if rc == 0 and args.tier == "release" and not args.python_only:
                            py = resolve_python(repo_root)
                            rc = run_step(
                                "Spark local 42/42 continuous spike gate",
                                wrap_arm_taskset([py, *SPIKE_GATE_ARGS], bool(hw["is_arm"])),
                                cwd=repo_root,
                                env=build_env(),
                                dry_run=args.dry_run,
                            )
    finally:
        tracker.stop()
        wall_s = time.perf_counter() - t0
        log(f"[run_suite] SUMMARY tier={args.tier} host={eff_host} wall={wall_s:.2f}s peak_rss={tracker.format_gb()} rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
