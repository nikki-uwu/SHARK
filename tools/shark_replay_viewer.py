"""SHARK Interactive Replay & Divergence Viewer - Local Backend Server.

Serves the zero-dependency HTML/Canvas2D/WebGL viewer on 127.0.0.1, loads
cached offline Reference (.ref.npz) and full production SLIMELV2 replays,
packs compact Float32 binary bundles for fast browser transfer, executes
Reference-Seeded Equalization via RefSeededReplayRunner without altering the
Reference, manages tracked background jobs (offline_pose_reconstructor.py,
EtalonReplayRunner), persists per-recording timestamp annotations, and enforces
clean process-tree teardown on tab close, Quit App, or Ctrl+C.

Pure ASCII. Python stdlib + numpy only (reuses existing tools/ loaders).
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import io
import json
import math
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

if os.name == "nt":
    import msvcrt
else:
    import fcntl

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from compare_live_vs_reference import (  # noqa: E402
    _DUMP_DTYPE_V1,
    _DUMP_DTYPE_V2,
    AH_STATE_NAMES,
    JOINT_SPECS,
    SLOT_NAMES,
    _unpack_live_flags,
    load_live_pose_bin,
)
from forensic_reconstruct import q_to_mat, rot_y_mat, wrap_deg  # noqa: E402
from offline_attachment import trusted_attachment_events  # noqa: E402
from offline_pose_reconstructor import (  # noqa: E402
    BONE_NAMES, BONE_TO_IMU, REF_ALGO_VERSION, _input_signature, compute_ref_algo_hash,
    reference_cache_path, solve_world_heading_fix_psi,
)
from ref_cache_lookup import (  # noqa: E402
    find_guided_ref_cache_files,
    ref_meta_matches_input,
    resolve_existing_reference_cache_path,
)
from read_highrate_rec import HEADER_BYTES as SLIMEBIN_REC_HEADER_BYTES, REC_DTYPE as SLIMEBIN_REC_DTYPE  # noqa: E402
from plot_ref_seeded_divergence import (  # noqa: E402
    EDGE_NAMES_9,
    EDGE_SHORT_LABELS,
    TRACKER_STYLES,
    extract_ref_seed,
    resolve_start_frame,
)
from run_etalon_check import build_replay_jvm_flags  # noqa: E402

# Project directories (read-only caches + viewer_cache write root)
SESSIONS_DIR = PROJ_ROOT / "sessions_highrate"
USERS_SESSIONS_DIR = PROJ_ROOT / "sessions_users"
REF_CACHE_DIR = PROJ_ROOT / "processing_cache" / "ref_cache"

RECORDING_SOURCES: tuple[dict[str, Any], ...] = (
    {
        "id": "etalon",
        "label": "Etalon",
        "short_label": "Etalon",
        "dir": SESSIONS_DIR,
        "rel_dir": "sessions_highrate",
        "legacy_unprefixed": True,
    },
    {
        "id": "user1",
        "label": "user1",
        "short_label": "user1",
        "dir": USERS_SESSIONS_DIR / "user1",
        "rel_dir": "sessions_users/user1",
        "legacy_unprefixed": False,
    },
    {
        "id": "user2",
        "label": "user2",
        "short_label": "user2",
        "dir": USERS_SESSIONS_DIR / "user2",
        "rel_dir": "sessions_users/user2",
        "legacy_unprefixed": False,
    },
    {
        "id": "nikki_2h_staged",
        "label": "Nikki 2h Staged",
        "short_label": "Nikki 2h",
        "dir": USERS_SESSIONS_DIR / "nikki_2h_staged",
        "rel_dir": "sessions_users/nikki_2h_staged",
        "legacy_unprefixed": False,
    },
)
RECORDING_SOURCE_MAP: dict[str, dict[str, Any]] = {s["id"]: s for s in RECORDING_SOURCES}

VIEWER_CACHE_DIR = PROJ_ROOT / "processing_cache" / "viewer_cache"
ETALON_CLASSES_DIR = VIEWER_CACHE_DIR / "etalon_classes"
LOCAL_REF_SEEDED_CLASSES_DIR = VIEWER_CACHE_DIR / "ref_seeded_classes"
BUNDLES_CACHE_DIR = VIEWER_CACHE_DIR / "bundles"
EQUALIZE_CACHE_DIR = VIEWER_CACHE_DIR / "equalize"
ANNOTATIONS_PATH = VIEWER_CACHE_DIR / "annotations.json"
RECORDING_TAGS_PATH = VIEWER_CACHE_DIR / "recording_tags.json"
NUMBA_WARM_STAMP_PATH = VIEWER_CACHE_DIR / ".numba_warm_mtime_ns.txt"
NUMBA_COMPILE_LOCK_PATH = VIEWER_CACHE_DIR / ".numba_compile.lock"

DEFAULT_TAG_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "proportions_good",
        "label": "Prop Good",
        "group": "calib",
        "description": "Verified successful PhysicsProportionsV2 or First-Time Setup solve.",
    },
    {
        "id": "proportions_failed",
        "label": "Prop Failed",
        "group": "calib",
        "description": "Failed, aborted, negatively controlled, or overshot proportions calibration.",
    },
    {
        "id": "mounting_cal",
        "label": "Mounting",
        "group": "calib",
        "description": "Dedicated auto-mounting, ski-squat mounting reset, or FTS mounting window.",
    },
    {
        "id": "floor_mismatch",
        "label": "Floor Issue",
        "group": "issue",
        "description": "Significant Guardian/playspace floor height offset or false floor-mismatch trigger.",
    },
    {
        "id": "tracker_swap",
        "label": "Swap/Glitch",
        "group": "issue",
        "description": "Tracker role swap, inverted/misplaced strap, HMD freeze/teleport, severe RF drop, or ref slip/bump.",
    },
    {
        "id": "feet_issue",
        "label": "Feet",
        "group": "issue",
        "description": "Foot-sticking, seated knee/foot skating, live physical foot-tracker twist, or below-floor feet.",
    },
    {
        "id": "accel_inversion",
        "label": "Accel Inv",
        "group": "issue",
        "description": "Firmware accel-vs-gyro frame inversion (e.g. R_z(180 deg) HIP misalignment).",
    },
    {
        "id": "high_quality_walk",
        "label": "HQ Walk",
        "group": "motion",
        "description": "Sustained upright room walking suitable for heading and strap observability.",
    },
    {
        "id": "stairs",
        "label": "Stairs",
        "group": "motion",
        "description": "Real multi-level stair descent and ascent with large vertical HMD displacement.",
    },
    {
        "id": "lying",
        "label": "Lying",
        "group": "motion",
        "description": "Floor, bed, or couch reclining/lying posture (PAUSED_POSTURE HOLD regime).",
    },
    {
        "id": "kneeling",
        "label": "Kneeling",
        "group": "motion",
        "description": "Two-knee or half-kneeling floor posture with horizontal shins.",
    },
    {
        "id": "sitting",
        "label": "Sitting",
        "group": "motion",
        "description": "Upright, slouched, or crossed-leg chair/bed-edge sitting posture.",
    },
)

MOUNTING_SLOT_NAMES_7: tuple[str, ...] = ("HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH")

VENDOR_DIR = TOOLS_DIR / "vendor"
AVATAR_DIR = VIEWER_CACHE_DIR / "avatar"
AVATAR_GLB_PATH = AVATAR_DIR / "nikki_momoko.glb"
AVATAR_INFO_PATH = AVATAR_DIR / "glb_info.json"

DEFAULT_JDK_DIR = Path(r"E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2")
DEFAULT_SLIMEVR_DIR = PROJ_ROOT.parent / "SlimeVR-Server"
_SIBLING_JAR = DEFAULT_SLIMEVR_DIR / "dist" / "slimevr.jar"
_LOCAL_JAR = PROJ_ROOT / "dist" / "slimevr.jar"
DEFAULT_JAR = _SIBLING_JAR if _SIBLING_JAR.is_file() else _LOCAL_JAR
ETALON_RUNNER_JAVA = TOOLS_DIR / "EtalonReplayRunner.java"
REF_SEEDED_RUNNER_JAVA = TOOLS_DIR / "RefSeededReplayRunner.java"
OFFLINE_REF_SCRIPT = TOOLS_DIR / "offline_pose_reconstructor.py"
VIEWER_HTML_PATH = TOOLS_DIR / "shark_replay_viewer.html"
SHARK_PY_DIR = PROJ_ROOT / "shark_py"
SHARK_PY_REPLAY_RUNNER = SHARK_PY_DIR / "io" / "replay_runner.py"
VALID_ENGINES: tuple[str, ...] = ("python", "java")
_DEFAULT_ENGINE: str = "python"

SLIMEBIN_MAGIC = b"SLIMEHR1"
SLIMEBIN_HEADER_BYTES = 32
SLIMEBIN_RECORD_BYTES = 776
BUNDLE_SCHEMA_VERSION = 8
EQUALIZE_SCHEMA_VERSION = 2
DEFAULT_MAX_HZ = 30.0

SAFE_REC_RE = re.compile(r"^[A-Za-z0-9_\-\.]+$")

# ---------------------------------------------------------------------------
# Process-Tree Tracking & Clean Shutdown Coordinator
# ---------------------------------------------------------------------------
_PROC_LOCK = threading.Lock()
_ACTIVE_PROCS: dict[int, subprocess.Popen[Any]] = {}

_STATE_LOCK = threading.Lock()
_SHUTDOWN_STARTED = False
_AUTO_EXIT_ENABLED = True
_SERVER_START_TS = time.monotonic()
_CLIENT_EVER_CONNECTED = False
_LAST_HEARTBEAT_TS = 0.0
_PENDING_SHUTDOWN_DEADLINE: float | None = None
_ACTIVE_HTTP_REQUESTS = 0
_HEARTBEAT_TIMEOUT_S = 180.0
_SEND_CHUNK_BYTES = 4 * 1024 * 1024
_HTTP_SERVER_REF: ThreadingHTTPServer | None = None

_WIN_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_WIN_NEW_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def kill_proc_tree(pid: int) -> None:
    """Force-terminate a subprocess and its entire child process tree."""
    with _PROC_LOCK:
        proc = _ACTIVE_PROCS.pop(pid, None)
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_WIN_NO_WINDOW,
                timeout=5,
                check=False,
            )
        except Exception:
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
    else:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def kill_all_children() -> None:
    with _PROC_LOCK:
        pids = list(_ACTIVE_PROCS.keys())
    for pid in pids:
        kill_proc_tree(pid)


def spawn_tracked(
    cmd: list[str],
    cwd: Path | None = None,
    stdout: Any = subprocess.PIPE,
    stderr: Any = subprocess.PIPE,
) -> subprocess.Popen[Any]:
    kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd is not None else str(PROJ_ROOT),
        "stdout": stdout,
        "stderr": stderr,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        kwargs["creationflags"] = _WIN_NEW_GROUP | _WIN_NO_WINDOW
    proc = subprocess.Popen(cmd, **kwargs)
    with _PROC_LOCK:
        _ACTIVE_PROCS[proc.pid] = proc
    return proc


def run_tracked_cmd(cmd: list[str], cwd: Path | None = None, timeout_s: float | None = None) -> tuple[int, str, str]:
    proc = spawn_tracked(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = int(proc.returncode or 0)
        return rc, out or "", err or ""
    except subprocess.TimeoutExpired:
        kill_proc_tree(proc.pid)
        raise TimeoutError(f"Subprocess timed out after {timeout_s}s: {' '.join(cmd[:4])}")
    finally:
        with _PROC_LOCK:
            _ACTIVE_PROCS.pop(proc.pid, None)


def _perform_clean_exit(reason: str, delay_s: float = 0.0) -> None:
    global _SHUTDOWN_STARTED
    with _STATE_LOCK:
        if _SHUTDOWN_STARTED:
            return
        _SHUTDOWN_STARTED = True
    if delay_s > 0.0:
        time.sleep(delay_s)
    print(f"[SHARK Viewer] Shutting down ({reason})...", flush=True)
    kill_all_children()
    srv = _HTTP_SERVER_REF
    if srv is not None:
        try:
            srv.shutdown()
        except Exception:
            pass
        try:
            srv.server_close()
        except Exception:
            pass
    print("[SHARK Viewer] Clean exit complete.", flush=True)
    os._exit(0)


def _touch_client_heartbeat() -> None:
    global _CLIENT_EVER_CONNECTED, _LAST_HEARTBEAT_TS, _PENDING_SHUTDOWN_DEADLINE
    with _STATE_LOCK:
        _CLIENT_EVER_CONNECTED = True
        _LAST_HEARTBEAT_TS = time.monotonic()
        _PENDING_SHUTDOWN_DEADLINE = None


def _begin_http_request(touch_hb: bool = True) -> None:
    global _ACTIVE_HTTP_REQUESTS, _CLIENT_EVER_CONNECTED, _LAST_HEARTBEAT_TS, _PENDING_SHUTDOWN_DEADLINE
    with _STATE_LOCK:
        _ACTIVE_HTTP_REQUESTS += 1
        if touch_hb:
            _CLIENT_EVER_CONNECTED = True
            _LAST_HEARTBEAT_TS = time.monotonic()
            _PENDING_SHUTDOWN_DEADLINE = None


def _end_http_request(touch_hb: bool = True) -> None:
    global _ACTIVE_HTTP_REQUESTS, _LAST_HEARTBEAT_TS
    with _STATE_LOCK:
        _ACTIVE_HTTP_REQUESTS = max(0, _ACTIVE_HTTP_REQUESTS - 1)
        if touch_hb and _CLIENT_EVER_CONNECTED:
            _LAST_HEARTBEAT_TS = time.monotonic()


def _schedule_tab_close_shutdown(grace_s: float = 4.0) -> None:
    global _PENDING_SHUTDOWN_DEADLINE
    with _STATE_LOCK:
        if not _AUTO_EXIT_ENABLED:
            return
        _PENDING_SHUTDOWN_DEADLINE = time.monotonic() + grace_s


def _has_running_bg_jobs() -> bool:
    with _JOBS_LOCK:
        return any(j.get("status") == "running" for j in _JOBS.values())


def _watchdog_loop() -> None:
    global _LAST_HEARTBEAT_TS
    while True:
        time.sleep(0.25)
        now = time.monotonic()
        with _STATE_LOCK:
            if _SHUTDOWN_STARTED:
                return
            if not _AUTO_EXIT_ENABLED:
                continue
            deadline = _PENDING_SHUTDOWN_DEADLINE
            ever = _CLIENT_EVER_CONNECTED
            last_hb = _LAST_HEARTBEAT_TS
            start_ts = _SERVER_START_TS
            active_reqs = _ACTIVE_HTTP_REQUESTS

        if deadline is not None and now >= deadline:
            _perform_clean_exit("last browser tab closed")
            return
        if active_reqs > 0 or _has_running_bg_jobs():
            if ever:
                with _STATE_LOCK:
                    if now > _LAST_HEARTBEAT_TS:
                        _LAST_HEARTBEAT_TS = now
            continue
        if ever and (now - last_hb) > _HEARTBEAT_TIMEOUT_S:
            _perform_clean_exit("browser heartbeat timeout")
            return
        if (not ever) and (now - start_ts) > 60.0:
            _perform_clean_exit("no browser connected within 60s")
            return


# ---------------------------------------------------------------------------
# Live Activity Tracker & Cold Numba Compile Guard
# ---------------------------------------------------------------------------
_ACTIVITY_LOCK = threading.Lock()
_ACTIVE_OPS: dict[str, dict[str, Any]] = {}
_NUMBA_COMPILING_COUNT = 0
_NUMBA_COMPILE_THREAD_LOCK = threading.Lock()


def _rec_stem(rec: str) -> str:
    return rec.split("/", 1)[-1] if "/" in rec else rec


def _begin_activity_op(kind: str, rec: str, engine: str, phase: str, **extra: Any) -> str:
    op_id = uuid.uuid4().hex[:10]
    now_mono = time.monotonic()
    op: dict[str, Any] = {
        "id": op_id,
        "kind": kind,
        "rec": rec,
        "stem": _rec_stem(rec),
        "engine": engine,
        "phase": phase,
        "started_at": round(time.time(), 3),
        "started_ts": now_mono,
    }
    op.update(extra)
    with _ACTIVITY_LOCK:
        _ACTIVE_OPS[op_id] = op
    return op_id


def _update_activity_op(op_id: str, phase: str | None = None, **extra: Any) -> None:
    with _ACTIVITY_LOCK:
        op = _ACTIVE_OPS.get(op_id)
        if op is None:
            return
        if phase is not None:
            op["phase"] = phase
        if extra:
            op.update(extra)


def _end_activity_op(op_id: str) -> None:
    with _ACTIVITY_LOCK:
        _ACTIVE_OPS.pop(op_id, None)


def _try_acquire_os_lock(lock_path: Path) -> int | None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        if os.name == "nt":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return None
    try:
        info = f"pid={os.getpid()} ts={int(time.time())}\n".ljust(48).encode("ascii")
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, info)
        os.lseek(fd, 0, os.SEEK_SET)
    except OSError:
        pass
    return fd


def _release_os_lock(fd: int | None) -> None:
    if fd is None:
        return
    try:
        if os.name == "nt":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


class _NumbaCompileGuard:
    """Serialize cold-cache Numba JIT compilation across threads and processes.

    When the Numba cache is already warm, exits immediately with no locks held
    so parallel background jobs run without serialization.
    """

    def __init__(
        self,
        on_waiting: Any = None,
        on_compiling: Any = None,
        on_warm: Any = None,
        cancel_check: Any = None,
    ) -> None:
        self._on_waiting = on_waiting
        self._on_compiling = on_compiling
        self._on_warm = on_warm
        self._cancel_check = cancel_check
        self._thread_locked = False
        self._os_lock_fd: int | None = None
        self.compiling = False
        self.cancelled = False

    def _is_cancelled(self) -> bool:
        return bool(self._cancel_check is not None and self._cancel_check())

    def __enter__(self) -> "_NumbaCompileGuard":
        global _NUMBA_COMPILING_COUNT
        if not _is_numba_cache_cold(force_refresh=True):
            if self._on_warm is not None:
                self._on_warm()
            return self

        notified_wait = False
        while not _NUMBA_COMPILE_THREAD_LOCK.acquire(timeout=0.25):
            if self._is_cancelled():
                self.cancelled = True
                return self
            if not notified_wait:
                notified_wait = True
                if self._on_waiting is not None:
                    self._on_waiting()
        self._thread_locked = True

        if not _is_numba_cache_cold(force_refresh=True):
            _NUMBA_COMPILE_THREAD_LOCK.release()
            self._thread_locked = False
            if self._on_warm is not None:
                self._on_warm()
            return self

        while True:
            if self._is_cancelled():
                self.cancelled = True
                _NUMBA_COMPILE_THREAD_LOCK.release()
                self._thread_locked = False
                return self
            fd = _try_acquire_os_lock(NUMBA_COMPILE_LOCK_PATH)
            if fd is not None:
                self._os_lock_fd = fd
                break
            if not notified_wait:
                notified_wait = True
                if self._on_waiting is not None:
                    self._on_waiting()
            time.sleep(0.25)

        if not _is_numba_cache_cold(force_refresh=True):
            _release_os_lock(self._os_lock_fd)
            self._os_lock_fd = None
            _NUMBA_COMPILE_THREAD_LOCK.release()
            self._thread_locked = False
            if self._on_warm is not None:
                self._on_warm()
            return self

        self.compiling = True
        with _ACTIVITY_LOCK:
            _NUMBA_COMPILING_COUNT += 1
        if self._on_compiling is not None:
            self._on_compiling()
        return self

    def mark_warm(self) -> None:
        if self.compiling:
            _mark_numba_warm()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        global _NUMBA_COMPILING_COUNT
        if self.compiling:
            self.compiling = False
            with _ACTIVITY_LOCK:
                _NUMBA_COMPILING_COUNT = max(0, _NUMBA_COMPILING_COUNT - 1)
        if self._os_lock_fd is not None:
            _release_os_lock(self._os_lock_fd)
            self._os_lock_fd = None
        if self._thread_locked:
            _NUMBA_COMPILE_THREAD_LOCK.release()
            self._thread_locked = False


def _get_activity_snapshot() -> dict[str, Any]:
    now_mono = time.monotonic()
    ops_out: list[dict[str, Any]] = []
    with _ACTIVITY_LOCK:
        compiling_count = _NUMBA_COMPILING_COUNT
        ops_list = sorted(_ACTIVE_OPS.values(), key=lambda o: float(o.get("started_ts", 0.0)))
        for op in ops_list:
            item = {k: v for k, v in op.items() if k != "started_ts"}
            item["elapsed_s"] = round(max(0.0, now_mono - float(op["started_ts"])), 2)
            ops_out.append(item)

    bg_out: list[dict[str, Any]] = []
    with _JOBS_LOCK:
        running = [j for j in _JOBS.values() if j.get("status") == "running"]
        running.sort(key=lambda j: float(j.get("started_ts", 0.0)))
        for job in running:
            bg_out.append(
                {
                    "id": job["id"],
                    "kind": job["kind"],
                    "rec": job["rec"],
                    "stem": job.get("stem") or _rec_stem(str(job["rec"])),
                    "status": job["status"],
                    "phase": job.get("phase") or job.get("progress_line") or "",
                    "progress_line": job.get("progress_line") or "",
                    "started_at": job.get("started_at"),
                    "elapsed_s": round(max(0.0, now_mono - float(job["started_ts"])), 2),
                }
            )

    numba_cold = _is_numba_cache_cold()
    return {
        "ok": True,
        "numba_cold": bool(numba_cold),
        "numba_compiling": bool(compiling_count > 0),
        "operations": ops_out,
        "bg_jobs": bg_out,
        "active_count": len(ops_out) + len(bg_out),
    }


# ---------------------------------------------------------------------------
# Background Job Manager (Ref Reconstruction / Full Live Replay)
# ---------------------------------------------------------------------------
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _find_running_bg_job(kind: str, rec: str) -> str | None:
    with _JOBS_LOCK:
        for job_id, job in _JOBS.items():
            if job.get("kind") == kind and job.get("rec") == rec and job.get("status") == "running":
                return job_id
    return None


def _default_bg_phase(kind: str) -> str:
    if kind == "full_replay_py":
        return "Preparing Python replay..."
    if kind == "full_replay":
        return "Running Java replay..."
    if kind.startswith("offline_ref") or kind.startswith("resimulate_ref"):
        return "Building offline Reference..."
    return f"Running {kind}..."


def _start_bg_job(kind: str, rec: str, cmd: list[str] | Any, on_success: Any = None) -> str:
    """Start (or reuse existing running) tracked background job for (kind, rec)."""
    job_id = uuid.uuid4().hex[:10]
    stem = _rec_stem(rec)
    init_phase = _default_bg_phase(kind)
    job: dict[str, Any] = {
        "id": job_id,
        "kind": kind,
        "rec": rec,
        "stem": stem,
        "status": "running",
        "phase": init_phase,
        "started_at": round(time.time(), 3),
        "started_ts": time.monotonic(),
        "ended_ts": None,
        "pid": None,
        "progress_line": f"Starting {kind} for {rec}...",
        "log_tail": [],
        "error": None,
    }
    with _JOBS_LOCK:
        for existing_id, existing in _JOBS.items():
            if (
                existing.get("kind") == kind
                and existing.get("rec") == rec
                and existing.get("status") == "running"
            ):
                return existing_id
        _JOBS[job_id] = job

    def _set_job_phase(phase: str, progress: str | None = None) -> None:
        with _JOBS_LOCK:
            if job["status"] != "running":
                return
            job["phase"] = phase
            if progress is not None:
                job["progress_line"] = progress

    def _is_job_cancelled() -> bool:
        with _JOBS_LOCK:
            return job["status"] == "cancelled"

    def _run_job_proc(guard: _NumbaCompileGuard | None) -> None:
        if _is_job_cancelled():
            with _JOBS_LOCK:
                if job["ended_ts"] is None:
                    job["ended_ts"] = time.monotonic()
            return
        resolved_cmd = cmd() if callable(cmd) else cmd
        proc = spawn_tracked(resolved_cmd, cwd=PROJ_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        with _JOBS_LOCK:
            job["pid"] = proc.pid
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            with _JOBS_LOCK:
                job["progress_line"] = line[:180]
                if kind == "full_replay_py" and (
                    line.startswith("ETALON_OK") or line.startswith("REF_SEEDED_OK")
                ):
                    job["phase"] = "Finalizing Python replay..."
                tail = job["log_tail"]
                tail.append(line[:240])
                if len(tail) > 40:
                    del tail[:-40]
        rc = proc.wait()
        with _PROC_LOCK:
            _ACTIVE_PROCS.pop(proc.pid, None)
        with _JOBS_LOCK:
            if job["status"] == "cancelled":
                job["ended_ts"] = time.monotonic()
                return
        if rc != 0:
            with _JOBS_LOCK:
                job["status"] = "error"
                job["phase"] = f"Failed (code {rc})"
                job["error"] = f"{kind} exited with code {rc}"
                job["ended_ts"] = time.monotonic()
            return
        if guard is not None:
            guard.mark_warm()
        if on_success is not None:
            on_success()
        with _JOBS_LOCK:
            job["status"] = "done"
            job["phase"] = "Done"
            job["progress_line"] = f"Completed {kind} for {rec}."
            job["ended_ts"] = time.monotonic()

    def _worker() -> None:
        try:
            if kind == "full_replay_py":
                with _NumbaCompileGuard(
                    on_waiting=lambda: _set_job_phase(
                        "Waiting for Numba compilation...",
                        "Waiting for another process to finish Numba compilation...",
                    ),
                    on_compiling=lambda: _set_job_phase(
                        "Compiling Python Numba kernels (one-time after code update)...",
                        "Compiling Python Numba kernels (first run after code update, ~1-2 min one-time)...",
                    ),
                    on_warm=lambda: _set_job_phase(
                        "Running Python replay...",
                        f"Running Python replay for {stem}...",
                    ),
                    cancel_check=_is_job_cancelled,
                ) as guard:
                    if guard.cancelled:
                        with _JOBS_LOCK:
                            if job["ended_ts"] is None:
                                job["ended_ts"] = time.monotonic()
                        return
                    _run_job_proc(guard)
            else:
                _run_job_proc(None)
        except Exception as exc:
            with _JOBS_LOCK:
                if job["status"] != "cancelled":
                    job["status"] = "error"
                    job["phase"] = "Error"
                    job["error"] = str(exc)
                job["ended_ts"] = time.monotonic()
        finally:
            if _CLIENT_EVER_CONNECTED:
                _touch_client_heartbeat()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return job_id


def _get_job_snapshot(job_id: str) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        end_ts = job["ended_ts"] if job["ended_ts"] is not None else time.monotonic()
        return {
            "id": job["id"],
            "kind": job["kind"],
            "rec": job["rec"],
            "stem": job.get("stem") or _rec_stem(str(job["rec"])),
            "status": job["status"],
            "phase": job.get("phase") or "",
            "elapsed_s": round(float(end_ts - job["started_ts"]), 2),
            "progress_line": job["progress_line"],
            "log_tail": list(job["log_tail"][-15:]),
            "error": job["error"],
        }


def _cancel_job(job_id: str) -> bool:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return False
        pid = job.get("pid")
        if job["status"] == "running":
            job["status"] = "cancelled"
            job["progress_line"] = "Cancelled by user."
            job["ended_ts"] = time.monotonic()
    if pid is not None:
        kill_proc_tree(int(pid))
    return True


# ---------------------------------------------------------------------------
# Annotations Store (processing_cache/viewer_cache/annotations.json)
# ---------------------------------------------------------------------------
_ANN_LOCK = threading.Lock()


def _load_annotations_unlocked() -> list[dict[str, Any]]:
    if not ANNOTATIONS_PATH.is_file():
        return []
    try:
        data = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_annotations_unlocked(items: list[dict[str, Any]]) -> None:
    ANNOTATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = ANNOTATIONS_PATH.with_suffix(f".tmp_{os.getpid()}.json")
    tmp.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, ANNOTATIONS_PATH)


def list_annotations(rec: str | None = None) -> list[dict[str, Any]]:
    with _ANN_LOCK:
        items = _load_annotations_unlocked()
    if rec:
        try:
            _, _, norm_rec, _ = _parse_rec_id(rec)
        except ValueError:
            norm_rec = rec
        items = [x for x in items if x.get("rec") == norm_rec]
    items.sort(key=lambda x: (float(x.get("t_s", 0.0)), str(x.get("created_at", ""))))
    return items


def add_annotation(rec: str, t_s: float, text: str, t_end: float | None = None) -> dict[str, Any]:
    item = {
        "id": uuid.uuid4().hex[:10],
        "rec": rec,
        "t_s": round(float(t_s), 3),
        "t_end": round(float(t_end), 3) if t_end is not None else None,
        "text": text.strip(),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with _ANN_LOCK:
        items = _load_annotations_unlocked()
        items.append(item)
        _save_annotations_unlocked(items)
    return item


def delete_annotation(ann_id: str) -> bool:
    with _ANN_LOCK:
        items = _load_annotations_unlocked()
        new_items = [x for x in items if x.get("id") != ann_id]
        if len(new_items) == len(items):
            return False
        _save_annotations_unlocked(new_items)
    return True


# ---------------------------------------------------------------------------
# Recording Scanner, Multi-Source Resolver & Ref Cache Lookup
# ---------------------------------------------------------------------------
_REF_META_LOCK = threading.Lock()
_REF_META_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any] | None] = OrderedDict()
_REF_META_CACHE_MAX = 512


def _parse_rec_id(rec: str) -> tuple[str, str, str, str]:
    """Parse canonical recording ID into (source_id, stem, norm_rec, cache_key).

    Etalon recordings keep 100% backward-compatible unprefixed IDs (`<stem>`)
    and flat cache keys (`<stem>`). Non-Etalon recordings use `<source_id>/<stem>`
    as canonical ID and `<source_id>__<stem>` as URL/filename-safe cache key.
    """
    raw = str(rec or "").strip()
    if not raw or "\\" in raw or ".." in raw:
        raise ValueError(f"Invalid recording name: {rec!r}")
    if "/" in raw:
        parts = raw.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid recording name: {rec!r}")
        src_id, stem = parts[0].strip(), parts[1].strip()
        if src_id not in RECORDING_SOURCE_MAP:
            raise ValueError(f"Unknown recording source: {src_id!r}")
    else:
        src_id = "etalon"
        stem = raw
    if not stem or stem.startswith(".") or not SAFE_REC_RE.fullmatch(stem):
        raise ValueError(f"Invalid recording stem: {rec!r}")
    src = RECORDING_SOURCE_MAP[src_id]
    if src["legacy_unprefixed"]:
        return src_id, stem, stem, stem
    return src_id, stem, f"{src_id}/{stem}", f"{src_id}__{stem}"


def _resolve_recording(rec: str) -> dict[str, Any]:
    src_id, stem, norm_rec, cache_key = _parse_rec_id(rec)
    src = RECORDING_SOURCE_MAP[src_id]
    src_dir: Path = src["dir"]
    p = src_dir / f"{stem}.slimebin"
    if not p.is_file():
        raise FileNotFoundError(f"Recording not found: {p}")
    try:
        if p.resolve().parent != src_dir.resolve():
            raise ValueError(f"Invalid recording path: {rec!r}")
    except OSError as exc:
        raise FileNotFoundError(f"Recording not accessible: {p}") from exc
    return {
        "source": src_id,
        "source_label": src["label"],
        "source_short": src["short_label"],
        "source_dir": src_dir,
        "stem": stem,
        "rec": norm_rec,
        "cache_key": cache_key,
        "slimebin_path": p,
    }


def _validate_rec_stem(rec: str) -> Path:
    return _resolve_recording(rec)["slimebin_path"]


def _read_ref_meta_fast(ref_path: Path) -> dict[str, Any] | None:
    """Fast memoized read of __meta_json__.npy from a .ref.npz ZIP archive (<1 ms)."""
    try:
        st = ref_path.stat()
    except OSError:
        return None
    key = (str(ref_path), st.st_mtime_ns, st.st_size)
    with _REF_META_LOCK:
        if key in _REF_META_CACHE:
            _REF_META_CACHE.move_to_end(key)
            return _REF_META_CACHE[key]
    meta_obj: dict[str, Any] | None = None
    try:
        with zipfile.ZipFile(ref_path, "r") as zf:
            raw_npy = zf.read("__meta_json__.npy")
        arr = np.lib.format.read_array(io.BytesIO(raw_npy), allow_pickle=False)
        parsed = json.loads(str(arr.item()))
        if isinstance(parsed, dict):
            meta_obj = parsed
    except Exception:
        meta_obj = None
    with _REF_META_LOCK:
        _REF_META_CACHE[key] = meta_obj
        _REF_META_CACHE.move_to_end(key)
        while len(_REF_META_CACHE) > _REF_META_CACHE_MAX:
            _REF_META_CACHE.popitem(last=False)
    return meta_obj


_REF_INSP_REQUIRED_KEYS: tuple[str, ...] = (
    "insp_t_s",
    "insp_reset_t_s",
    "insp_p1_pos_cm",
    "insp_p2_pos_cm",
    "insp_p1_mount_deg",
    "insp_p2_mount_deg",
    "insp_p1_yaw_deg",
    "insp_p2_yaw_deg",
    "insp_p1_edge_err",
    "insp_p2_edge_err",
    "insp_summary_json",
)
_REF_INSP_MISSING_MSG = (
    "This .ref.npz does not contain Reference Inspector Pass 1/Pass 2 data "
    "(requires ref_v4_1). Click Build/Rebuild Ref to generate it."
)
_REF_INSP_SUMMARY_LOCK = threading.Lock()
_REF_INSP_SUMMARY_CACHE: OrderedDict[tuple[str, int, int], tuple[bool, dict[str, Any] | None]] = OrderedDict()
_REF_INSP_SUMMARY_CACHE_MAX = 256


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively replace NaN/Inf and numpy scalars so json.dumps(..., allow_nan=False) always succeeds."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json_obj(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return str(obj)


def _arr_1d_to_json(arr: np.ndarray, decimals: int = 3) -> list[float | None]:
    """Convert a 1D numeric array to JSON-safe floats rounded to `decimals` (None for NaN/Inf)."""
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return []
    finite = np.isfinite(a)
    if bool(np.all(finite)):
        return np.round(a, decimals).tolist()
    rounded = np.round(np.where(finite, a, 0.0), decimals).tolist()
    return [v if ok else None for v, ok in zip(rounded, finite.tolist())]


def _read_ref_inspector_summary_fast(ref_path: Path | None) -> tuple[bool, dict[str, Any] | None]:
    """Fast memoized ZIP header + insp_summary_json.npy check (<1 ms)."""
    if ref_path is None:
        return False, None
    try:
        st = ref_path.stat()
    except OSError:
        return False, None
    key = (str(ref_path), st.st_mtime_ns, st.st_size)
    with _REF_INSP_SUMMARY_LOCK:
        if key in _REF_INSP_SUMMARY_CACHE:
            _REF_INSP_SUMMARY_CACHE.move_to_end(key)
            return _REF_INSP_SUMMARY_CACHE[key]

    avail = False
    summary_obj: dict[str, Any] | None = None
    try:
        with zipfile.ZipFile(ref_path, "r") as zf:
            names = set(zf.namelist())
            if all(f"{k}.npy" in names for k in _REF_INSP_REQUIRED_KEYS):
                raw_npy = zf.read("insp_summary_json.npy")
                arr = np.lib.format.read_array(io.BytesIO(raw_npy), allow_pickle=False)
                parsed = json.loads(str(arr.item()))
                if isinstance(parsed, dict):
                    summary_obj = _sanitize_json_obj(parsed)
                    avail = True
    except Exception:
        avail = False
        summary_obj = None

    result = (avail, summary_obj)
    with _REF_INSP_SUMMARY_LOCK:
        _REF_INSP_SUMMARY_CACHE[key] = result
        _REF_INSP_SUMMARY_CACHE.move_to_end(key)
        while len(_REF_INSP_SUMMARY_CACHE) > _REF_INSP_SUMMARY_CACHE_MAX:
            _REF_INSP_SUMMARY_CACHE.popitem(last=False)
    return result


def _extract_ref_inspector_payload(ref_path: Path | None) -> dict[str, Any]:
    """Extract JSON-safe Reference Inspector Pass 1 / Pass 2 time series and summary from a .ref.npz."""
    if ref_path is None or not ref_path.is_file():
        return {
            "available": False,
            "ref_algo_version": "none",
            "ref_path": str(ref_path) if ref_path is not None else None,
            "message": _REF_INSP_MISSING_MSG,
        }

    meta = _read_ref_meta_fast(ref_path) or {}
    fallback_algo = str(meta.get("ref_algo_version", "legacy"))
    try:
        with np.load(ref_path, allow_pickle=False) as z:
            files = set(z.files)
            if not all(k in files for k in _REF_INSP_REQUIRED_KEYS):
                return {
                    "available": False,
                    "ref_algo_version": fallback_algo,
                    "ref_path": str(ref_path),
                    "message": _REF_INSP_MISSING_MSG,
                }

            raw_summary = json.loads(str(z["insp_summary_json"].item()))
            if not isinstance(raw_summary, dict):
                raise ValueError("insp_summary_json is not a JSON object")
            summary = _sanitize_json_obj(raw_summary)
            ref_algo_ver = str(summary.get("ref_algo_version") or fallback_algo)

            t_s = np.asarray(z["insp_t_s"], dtype=np.float64).reshape(-1)
            reset_t_s = np.asarray(z["insp_reset_t_s"], dtype=np.float64).reshape(-1)
            n_t = int(t_s.shape[0])

            def _extract_pass(prefix: str) -> dict[str, Any]:
                pos = np.asarray(z[f"insp_{prefix}_pos_cm"], dtype=np.float64)
                mnt = np.asarray(z[f"insp_{prefix}_mount_deg"], dtype=np.float64)
                yaw = np.asarray(z[f"insp_{prefix}_yaw_deg"], dtype=np.float64)
                err = np.asarray(z[f"insp_{prefix}_edge_err"], dtype=np.float64)
                if pos.shape != (n_t, 9, 3) or mnt.shape != (n_t, 9, 3):
                    raise ValueError(f"Unexpected 3D inspector shape for {prefix}: pos={pos.shape}, mount={mnt.shape}")
                if yaw.shape != (n_t, 9) or err.shape != (n_t, 9):
                    raise ValueError(f"Unexpected 2D inspector shape for {prefix}: yaw={yaw.shape}, err={err.shape}")
                pos_t = np.transpose(pos, (1, 2, 0))
                mnt_t = np.transpose(mnt, (1, 2, 0))
                yaw_t = np.transpose(yaw, (1, 0))
                err_t = np.transpose(err, (1, 0))
                return {
                    "pos_cm": [[_arr_1d_to_json(pos_t[b, c], 3) for c in range(3)] for b in range(9)],
                    "mount_deg": [[_arr_1d_to_json(mnt_t[b, c], 3) for c in range(3)] for b in range(9)],
                    "yaw_deg": [_arr_1d_to_json(yaw_t[b], 3) for b in range(9)],
                    "edge_err": [_arr_1d_to_json(err_t[b], 3) for b in range(9)],
                }

            return {
                "available": True,
                "ref_algo_version": ref_algo_ver,
                "ref_path": str(ref_path),
                "t_s": _arr_1d_to_json(t_s, 3),
                "reset_t_s": _arr_1d_to_json(reset_t_s, 3),
                "summary": summary,
                "p1": _extract_pass("p1"),
                "p2": _extract_pass("p2"),
            }
    except Exception:
        return {
            "available": False,
            "ref_algo_version": fallback_algo,
            "ref_path": str(ref_path),
            "message": _REF_INSP_MISSING_MSG,
        }


def _attach_ref_inspector_manifest(manifest: dict[str, Any], ref_path: Path | None) -> tuple[bool, dict[str, Any] | None]:
    avail, summary = _read_ref_inspector_summary_fast(ref_path)
    manifest["ref_inspector_available"] = bool(avail)
    manifest["ref_inspector_summary"] = summary
    return avail, summary


def _get_session_ref_inspector(entry: dict[str, Any]) -> dict[str, Any]:
    ref_path = entry.get("ref_path")
    sig: tuple[str, int, int] | None = None
    if isinstance(ref_path, Path):
        try:
            st = ref_path.stat()
            sig = (str(ref_path), st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
    cached = entry.get("ref_inspector_cache")
    if cached is not None and entry.get("ref_inspector_cache_sig") == sig:
        return cached
    payload = _extract_ref_inspector_payload(ref_path if isinstance(ref_path, Path) else None)
    entry["ref_inspector_cache"] = payload
    entry["ref_inspector_cache_sig"] = sig
    return payload


def _ref_matches_slimebin(ref_path: Path, slimebin_path: Path, stem: str) -> bool:
    """Verify a shared flat ref_cache/<stem>.ref.npz belongs to slimebin_path."""
    try:
        bin_size = int(slimebin_path.stat().st_size)
    except OSError:
        return False
    meta = _read_ref_meta_fast(ref_path)
    if isinstance(meta, dict):
        sig = meta.get("input_sig")
        if isinstance(sig, dict) and sig.get("bin_size") is not None:
            try:
                return int(sig["bin_size"]) == bin_size
            except (TypeError, ValueError):
                return False
        # Fallback if legacy ref lacks input_sig: check bin_path or reject Etalon collision
        bp = meta.get("bin_path")
        if isinstance(bp, str) and bp.strip():
            try:
                if Path(bp).resolve() == slimebin_path.resolve():
                    return True
            except OSError:
                pass
    return not (SESSIONS_DIR / f"{stem}.slimebin").is_file()


def _guided_ref_paths(src_id: str, slimebin_path: Path) -> dict[str, Path]:
    """Discover current caches built with handling labels for this exact input."""
    root = _ref_build_cache_dir(src_id)
    return find_guided_ref_cache_files(
        slimebin_path,
        root,
        REF_ALGO_VERSION,
        compute_ref_algo_hash(),
    )


def _find_ref_path(src_id: str, stem: str, slimebin_path: Path, variant: str = "") -> Path | None:
    """Prefer a current reference matching the recording and selected handling evidence.

    - Etalon:
      1) processing_cache/ref_cache/<REF_ALGO_VERSION>/<hash>/<tag>/<stem>.ref.npz (exact or cross-machine content match)
      2) processing_cache/ref_cache/<stem>.ref.npz
      3) <source_dir>/<stem>.ref.npz
    - Non-Etalon (user1, user2, nikki_2h_staged):
      1) processing_cache/ref_cache/<source_id>/<REF_ALGO_VERSION>/<hash>/<tag>/<stem>.ref.npz
      2) processing_cache/ref_cache/<source_id>/<stem>.ref.npz
      3) processing_cache/ref_cache/<source_id>__<stem>.ref.npz
      4) processing_cache/ref_cache/<stem>.ref.npz (verified by input_sig.bin_size)
      5) <source_dir>/<stem>.ref.npz
    """
    if variant and variant != "blind":
        guided = _guided_ref_paths(src_id, slimebin_path).get(variant)
        if guided is None:
            raise ValueError(f"Unknown label-informed reference for {stem}")
        return guided

    events = [] if variant == "blind" else trusted_attachment_events(slimebin_path)
    build_root = _ref_build_cache_dir(src_id)
    current = resolve_existing_reference_cache_path(
        slimebin_path,
        build_root,
        attachment_events=events,
        allow_flat_fallback=not bool(events),
    )
    if current is not None:
        return current
    if events or variant == "blind":
        # A requested evidence set needs its own build; an archive is not an equivalent substitute.
        return None

    def archived(path: Path) -> bool:
        if not path.is_file():
            return False
        # A manually moved supervised cache must never become the default reference.
        return not (_read_ref_meta_fast(path) or {}).get("attachment_events")

    if src_id == "etalon":
        cands = (
            REF_CACHE_DIR / f"{stem}.ref.npz",
            slimebin_path.parent / f"{stem}.ref.npz",
        )
        for cand in cands:
            if archived(cand):
                return cand
        return None

    direct_cands = (
        REF_CACHE_DIR / src_id / f"{stem}.ref.npz",
        REF_CACHE_DIR / f"{src_id}__{stem}.ref.npz",
    )
    for cand in direct_cands:
        if archived(cand):
            return cand

    flat_cand = REF_CACHE_DIR / f"{stem}.ref.npz"
    if archived(flat_cand) and _ref_matches_slimebin(flat_cand, slimebin_path, stem):
        return flat_cand

    side_cand = slimebin_path.parent / f"{stem}.ref.npz"
    if archived(side_cand):
        return side_cand
    return None


def _reference_origin(path: Path | None, src_id: str, slimebin_path: Path) -> dict[str, Any]:
    if path is None:
        return {}
    meta = _read_ref_meta_fast(path) or {}
    events = meta.get("attachment_events") or []
    cur_hash = compute_ref_algo_hash()
    exact_cur = reference_cache_path(slimebin_path, _ref_build_cache_dir(src_id), attachment_events=events)
    current = (
        path == exact_cur
        or (
            meta.get("ref_algo_hash") == cur_hash
            and path.parent.parent == exact_cur.parent.parent
            and ref_meta_matches_input(path, meta, slimebin_path)
        )
    )
    origin = "archived"
    if current:
        origin = "handling labels" if events else "current blind"
    return {
        "ref_variant": path.parent.name if current and events else "",
        "ref_attachment_events": events,
        "ref_algo_version": meta.get("ref_algo_version", "legacy"),
        "ref_algo_hash": meta.get("ref_algo_hash"),
        "ref_origin": origin,
    }


def _ref_build_cache_dir(src_id: str) -> Path:
    if src_id == "etalon":
        return REF_CACHE_DIR
    return REF_CACHE_DIR / src_id


def _normalize_engine(engine: str | None = None) -> str:
    val = str(engine if engine is not None else _DEFAULT_ENGINE).strip().lower()
    if val in VALID_ENGINES:
        return val
    return _DEFAULT_ENGINE


def _min_etalon_mtime_ns() -> int:
    mtimes: list[int] = []
    if DEFAULT_JAR.is_file():
        mtimes.append(DEFAULT_JAR.stat().st_mtime_ns)
    if ETALON_RUNNER_JAVA.is_file():
        mtimes.append(ETALON_RUNNER_JAVA.stat().st_mtime_ns)
    return max(mtimes) if mtimes else 0


_NON_REPLAY_PY_FILENAMES: frozenset[str] = frozenset({
    "__init__.py",
    "__main__.py",
    "cli.py",
    "numba_build.py",
    "numba_cache.py",
    "calib_eval.py",
    "ik_capture_buffer.py",
})
_NON_REPLAY_PY_PREFIXES: tuple[str, ...] = ("calib_",)

# Modules that only run when shark_enabled=True and never affect Stock (shark_enabled=False) replays.
_SHARK_ONLY_PY_FILENAMES: frozenset[str] = frozenset({
    "analytical_smooth_spine.py",
    "arm_acquisition.py",
    "auto_heading_recovery.py",
    "bg_reference_estimator.py",
    "blind_tracker_auto_id.py",
    "cooperative_pacer.py",
    "front_end_signal_bus.py",
    "high_disturbance_filter.py",
    "live_swap_monitor.py",
    "online_mounting.py",
    "online_tracker_position.py",
    "otpe.py",
    "posture_and_standing.py",
    "seated_lying_drift.py",
    "session_shift_detector.py",
    "tracker_accel_polarity.py",
})
_SHARK_ONLY_PY_PREFIXES: tuple[str, ...] = ()


def _iter_python_replay_files(
    shark_py_dir: Path | None = None,
    *,
    stock_only: bool = False,
) -> list[Path]:
    root = SHARK_PY_DIR if shark_py_dir is None else Path(shark_py_dir)
    if not root.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(root.rglob("*.py")):
        try:
            rel_parts = p.relative_to(root).parts
        except ValueError:
            rel_parts = p.parts
        if "__pycache__" in rel_parts or "tests" in rel_parts:
            continue
        name = p.name
        if name in _NON_REPLAY_PY_FILENAMES or name.startswith(_NON_REPLAY_PY_PREFIXES):
            continue
        if stock_only and (name in _SHARK_ONLY_PY_FILENAMES or name.startswith(_SHARK_ONLY_PY_PREFIXES)):
            continue
        out.append(p)
    return out


def _min_python_replay_mtime_ns(
    shark_py_dir: Path | None = None,
    *,
    stock_only: bool = False,
) -> int:
    best = 0
    for p in _iter_python_replay_files(shark_py_dir, stock_only=stock_only):
        try:
            mt = p.stat().st_mtime_ns
            if mt > best:
                best = mt
        except OSError:
            continue
    return best


def _min_python_stock_replay_mtime_ns(shark_py_dir: Path | None = None) -> int:
    """Return max mtime_ns across shark_py files that can affect Stock (shark_enabled=False) replays."""
    return _min_python_replay_mtime_ns(shark_py_dir, stock_only=True)


_NUMBA_COLD_CACHE_LOCK = threading.Lock()
_NUMBA_COLD_CACHE_TS = 0.0
_NUMBA_COLD_CACHE_VAL = False
_NUMBA_COLD_CACHE_TTL_S = 2.0


def _has_any_numba_nbi() -> bool:
    if not SHARK_PY_DIR.is_dir():
        return False
    for p in SHARK_PY_DIR.rglob("*.nbi"):
        try:
            rel_parts = p.relative_to(SHARK_PY_DIR).parts
        except ValueError:
            rel_parts = p.parts
        if "__pycache__" in rel_parts and "tests" not in rel_parts:
            return True
    return False


def _newest_numba_nbi_mtime_ns() -> int:
    if not SHARK_PY_DIR.is_dir():
        return 0
    best = 0
    for p in SHARK_PY_DIR.rglob("*.nbi"):
        try:
            rel_parts = p.relative_to(SHARK_PY_DIR).parts
        except ValueError:
            rel_parts = p.parts
        if "__pycache__" not in rel_parts or "tests" in rel_parts:
            continue
        try:
            mt = p.stat().st_mtime_ns
            if mt > best:
                best = mt
        except OSError:
            continue
    return best


def _is_numba_cache_cold(force_refresh: bool = False) -> bool:
    """Return True if shark_py Numba JIT cache is missing or stale for active transitive hashes."""
    global _NUMBA_COLD_CACHE_TS, _NUMBA_COLD_CACHE_VAL
    now = time.monotonic()
    if not force_refresh:
        with _NUMBA_COLD_CACHE_LOCK:
            if _NUMBA_COLD_CACHE_TS > 0.0 and (now - _NUMBA_COLD_CACHE_TS) < _NUMBA_COLD_CACHE_TTL_S:
                return _NUMBA_COLD_CACHE_VAL

    if not SHARK_PY_DIR.is_dir():
        cold = False
    else:
        used_transitive = False
        try:
            proj_s = str(PROJ_ROOT)
            if proj_s not in sys.path:
                sys.path.insert(0, proj_s)
            from shark_py.numba_cache import is_replay_cache_warm

            cold = not is_replay_cache_warm(SHARK_PY_DIR, force_refresh=force_refresh)
            used_transitive = True
        except Exception:
            used_transitive = False

        if not used_transitive:
            py_mt = _min_python_replay_mtime_ns()
            if py_mt <= 0:
                cold = False
            else:
                stamp_ok = False
                if NUMBA_WARM_STAMP_PATH.is_file():
                    try:
                        stamp_ns = int(NUMBA_WARM_STAMP_PATH.read_text(encoding="ascii").strip())
                        if stamp_ns >= py_mt and _has_any_numba_nbi():
                            stamp_ok = True
                    except (OSError, ValueError):
                        stamp_ok = False
                if stamp_ok:
                    cold = False
                else:
                    newest_nbi = _newest_numba_nbi_mtime_ns()
                    cold = not (newest_nbi > 0 and newest_nbi >= py_mt)

    with _NUMBA_COLD_CACHE_LOCK:
        _NUMBA_COLD_CACHE_TS = time.monotonic()
        _NUMBA_COLD_CACHE_VAL = cold
    return cold


def _mark_numba_warm(py_mt_ns: int | None = None) -> None:
    """Refresh viewer TTL cache after a successful Python replay or equalize."""
    global _NUMBA_COLD_CACHE_TS, _NUMBA_COLD_CACHE_VAL
    _ = py_mt_ns
    with _NUMBA_COLD_CACHE_LOCK:
        _NUMBA_COLD_CACHE_TS = time.monotonic()
        _NUMBA_COLD_CACHE_VAL = False


def _live_pose_dump_path(cache_key: str, engine: str | None = None) -> Path:
    eng = _normalize_engine(engine)
    if eng == "python":
        return VIEWER_CACHE_DIR / f"{cache_key}.py.full.live_pose.bin"
    return VIEWER_CACHE_DIR / f"{cache_key}.full.live_pose.bin"


def _stock_full_dump_path(cache_key: str, no_leg_tweaks: bool = False) -> Path:
    lt_tag = ".nolt" if no_leg_tweaks else ""
    return VIEWER_CACHE_DIR / f"{cache_key}.py.stock{lt_tag}.full.live_pose.bin"


def _find_stock_full_pose_path(cache_key: str, no_leg_tweaks: bool = False) -> Path | None:
    if not SHARK_PY_REPLAY_RUNNER.is_file():
        return None
    min_mtime_ns = _min_python_stock_replay_mtime_ns()
    cand = _stock_full_dump_path(cache_key, no_leg_tweaks=no_leg_tweaks)
    status_path = Path(str(cand) + ".status.json")
    if not cand.is_file() or not status_path.is_file():
        return None
    try:
        c_st = cand.stat()
        s_st = status_path.stat()
    except OSError:
        return None
    if c_st.st_size <= 32 or c_st.st_mtime_ns < min_mtime_ns or s_st.st_mtime_ns < min_mtime_ns:
        return None
    st_obj = _read_status_json(cand)
    if not isinstance(st_obj, dict) or st_obj.get("shark_enabled") is not False:
        return None
    return cand


def _read_status_json(live_path: Path) -> dict[str, Any] | None:
    status_path = Path(str(live_path) + ".status.json")
    if not status_path.is_file():
        return None
    try:
        obj = json.loads(status_path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_status_fields(status_json: dict[str, Any] | None) -> tuple[str | None, bool, dict[str, Any] | None]:
    if not isinstance(status_json, dict):
        return None, False, None
    server_ver = status_json.get("server_version")
    bg_obj = status_json.get("background_reference")
    if isinstance(bg_obj, dict):
        bg_en = bool(bg_obj.get("enabled", False))
        return (str(server_ver) if server_ver is not None else None), bg_en, bg_obj
    return (str(server_ver) if server_ver is not None else None), False, None


def _find_live_pose_path(rec_or_key: str, engine: str | None = None) -> Path | None:
    """Return cached full live replay ONLY if freshly built on current engine artifacts."""
    eng = _normalize_engine(engine)
    if eng == "python":
        if not SHARK_PY_REPLAY_RUNNER.is_file():
            return None
        min_mtime_ns = _min_python_replay_mtime_ns()
    else:
        if not DEFAULT_JAR.is_file() or not ETALON_RUNNER_JAVA.is_file():
            return None
        min_mtime_ns = _min_etalon_mtime_ns()
    if "/" in rec_or_key:
        try:
            _, _, _, cache_key = _parse_rec_id(rec_or_key)
        except ValueError:
            return None
    else:
        cache_key = rec_or_key
    cand = _live_pose_dump_path(cache_key, engine=eng)
    status_path = Path(str(cand) + ".status.json")
    if not cand.is_file() or not status_path.is_file():
        return None
    try:
        c_st = cand.stat()
        s_st = status_path.stat()
    except OSError:
        return None
    if c_st.st_size <= 32:
        return None
    if c_st.st_mtime_ns < min_mtime_ns or s_st.st_mtime_ns < min_mtime_ns:
        return None
    return cand


def _read_companion_meta_json(slimebin_path: Path) -> dict[str, Any] | None:
    meta_path = slimebin_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        return None
    try:
        obj = json.loads(meta_path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _imu_slot_active_in_meta(entry: Any) -> bool:
    """Return True if an imuTrackers entry is active (supports legacy and SHARK-HRR-v1 .meta.json)."""
    if not isinstance(entry, dict):
        return False
    conn = entry.get("connected")
    if isinstance(conn, bool):
        return conn
    tid = entry.get("trackerId")
    if isinstance(tid, str) and tid.strip():
        return True
    name = entry.get("name")
    return isinstance(name, str) and bool(name.strip())


def _detect_topology(slimebin_path: Path, meta_obj: dict[str, Any] | None) -> tuple[list[bool], str, int, bool]:
    """Detect active IMU slots [9], topology label (6T/7T/9T), EtalonReplayRunner layout (6|9), and mode_6t."""
    slot_present: list[bool] | None = None
    if isinstance(meta_obj, dict):
        imu_list = meta_obj.get("imuTrackers")
        if isinstance(imu_list, list) and len(imu_list) == 9:
            cand = [_imu_slot_active_in_meta(e) for e in imu_list]
            if any(cand):
                slot_present = cand

    if slot_present is None:
        # Fallback: sample up to 16 evenly spaced frames from .slimebin flags (bits 15..23)
        try:
            size = slimebin_path.stat().st_size
            n_frames = max(0, (size - SLIMEBIN_HEADER_BYTES) // SLIMEBIN_RECORD_BYTES)
            if n_frames > 0:
                acc = 0
                n_samp = min(16, n_frames)
                with slimebin_path.open("rb") as f:
                    for i in range(n_samp):
                        fi = int(round(i * (n_frames - 1) / max(1, n_samp - 1))) if n_samp > 1 else 0
                        f.seek(SLIMEBIN_HEADER_BYTES + fi * SLIMEBIN_RECORD_BYTES + 16)
                        raw_u = f.read(4)
                        if len(raw_u) == 4:
                            acc |= struct.unpack("<I", raw_u)[0]
                cand = [bool((acc >> (15 + k)) & 1) for k in range(9)]
                if any(cand):
                    slot_present = cand
        except OSError:
            pass

    if slot_present is None:
        slot_present = [True] * 9

    n_imu = sum(1 for x in slot_present if x)
    has_waist = bool(slot_present[1])
    has_arms = bool(slot_present[7] or slot_present[8])
    mode_6t = (not has_waist) and (not has_arms) and (n_imu <= 6)
    replay_layout = 6 if mode_6t else 9
    topology = f"{n_imu}T"
    return slot_present, topology, replay_layout, mode_6t


def _collect_label_strings(obj: Any, out: list[str], limit: int = 8) -> None:
    """Extract compact unique activity/movement label strings from lists or dicts."""
    if len(out) >= limit or obj is None:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if s and s not in out:
            out.append(s)
        return
    if isinstance(obj, list):
        for item in obj:
            if len(out) >= limit:
                break
            if isinstance(item, str):
                _collect_label_strings(item, out, limit)
            elif isinstance(item, dict):
                for key in ("label", "activity", "movement", "name", "tag", "category", "title"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        _collect_label_strings(val, out, limit)
                        break
    elif isinstance(obj, dict):
        for key in ("movement_labels", "movements", "labels", "tags", "segments", "events", "timeline"):
            if key in obj:
                _collect_label_strings(obj[key], out, limit)


def _load_dir_slice_manifest(source_dir: Path) -> dict[str, dict[str, Any]]:
    """Load optional directory-level slice manifest/labels map keyed by recording stem."""
    out: dict[str, dict[str, Any]] = {}
    if not source_dir.is_dir():
        return out
    for fname in ("slices_manifest.json", "slice_manifest.json", "manifest.json", "labels.json", "timeline.json"):
        p = source_dir / fname
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        entries: list[Any] = []
        if isinstance(data, list):
            entries = data
        elif isinstance(data, dict):
            for list_key in ("slices", "recordings", "items", "entries"):
                if isinstance(data.get(list_key), list):
                    entries = data[list_key]
                    break
            if not entries:
                for k, v in data.items():
                    if isinstance(v, dict):
                        stem_k = Path(str(k)).stem
                        out.setdefault(stem_k, {}).update(v)
        for item in entries:
            if not isinstance(item, dict):
                continue
            for id_key in ("stem", "rec", "slice_stem", "filename", "file", "slimebin", "name"):
                raw_id = item.get(id_key)
                if isinstance(raw_id, str) and raw_id.strip():
                    stem_k = Path(raw_id.strip()).stem
                    out.setdefault(stem_k, {}).update(item)
                    break
    return out


def _extract_slice_metadata(
    slimebin_path: Path,
    meta_obj: dict[str, Any] | None,
    dir_manifest: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Extract optional compact slice/label/timeline metadata if present (never raises)."""
    stem = slimebin_path.stem
    sources: list[dict[str, Any]] = []
    if isinstance(meta_obj, dict):
        sources.append(meta_obj)
        for nested_k in ("slice", "slice_meta", "sliceInfo", "slicer"):
            sub = meta_obj.get(nested_k)
            if isinstance(sub, dict):
                sources.append(sub)
    if dir_manifest and isinstance(dir_manifest.get(stem), dict):
        sources.append(dir_manifest[stem])

    sibling_files = (
        slimebin_path.with_name(f"{stem}_labels.json"),
        slimebin_path.with_name(f"{stem}.labels.json"),
        slimebin_path.with_name(f"{stem}_timeline.json"),
        slimebin_path.with_name(f"{stem}.timeline.json"),
        slimebin_path.with_name(f"{stem}_movements.json"),
        slimebin_path.with_name(f"{stem}_slice.json"),
    )
    sibling_payloads: list[Any] = []
    for sp in sibling_files:
        if not sp.is_file():
            continue
        try:
            obj = json.loads(sp.read_text(encoding="utf-8", errors="replace"))
            sibling_payloads.append(obj)
            if isinstance(obj, dict):
                sources.append(obj)
        except Exception:
            continue

    slice_index: int | None = None
    slice_count: int | None = None
    label: str | None = None
    reference_seed: str | None = None
    parent_rec: str | None = None
    parent_t0_s: float | None = None
    parent_t1_s: float | None = None
    movement_labels: list[str] = []

    for src in sources:
        if slice_index is None:
            for k in ("slice_index", "sliceIndex", "slice_idx", "index"):
                val = src.get(k)
                if isinstance(val, int) and not isinstance(val, bool):
                    slice_index = val
                    break
        if slice_count is None:
            for k in ("slice_count", "sliceCount", "total_slices", "num_slices"):
                val = src.get(k)
                if isinstance(val, int) and not isinstance(val, bool):
                    slice_count = val
                    break
        if label is None:
            for k in ("slice_label", "label", "title", "summary", "description"):
                val = src.get(k)
                if isinstance(val, str) and val.strip():
                    label = val.strip()[:80]
                    break
        if reference_seed is None:
            for k in ("reference_seed", "ref_seed", "seed", "seed_mode"):
                val = src.get(k)
                if isinstance(val, str) and val.strip():
                    reference_seed = val.strip()[:48]
                    break
        if parent_rec is None:
            for k in ("parent_rec", "source_rec", "master_rec", "parent_file"):
                val = src.get(k)
                if isinstance(val, str) and val.strip():
                    parent_rec = Path(val.strip()).stem
                    break
        if parent_t0_s is None:
            for k in ("parent_start_s", "source_start_s", "start_s", "t_start_s"):
                val = src.get(k)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    parent_t0_s = round(float(val), 2)
                    break
        if parent_t1_s is None:
            for k in ("parent_end_s", "source_end_s", "end_s", "t_end_s"):
                val = src.get(k)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    parent_t1_s = round(float(val), 2)
                    break
        _collect_label_strings(src, movement_labels, limit=6)

    for sp_obj in sibling_payloads:
        _collect_label_strings(sp_obj, movement_labels, limit=6)

    if (
        slice_index is None
        and slice_count is None
        and label is None
        and reference_seed is None
        and parent_rec is None
        and not movement_labels
    ):
        return None

    return {
        "slice_index": slice_index,
        "slice_count": slice_count,
        "label": label,
        "reference_seed": reference_seed,
        "parent_rec": parent_rec,
        "parent_t0_s": parent_t0_s,
        "parent_t1_s": parent_t1_s,
        "movement_labels": movement_labels,
    }


def _parse_resets_jsonl(slimebin_path: Path, t0_ns: int) -> list[dict[str, Any]]:
    resets_path = slimebin_path.with_name(slimebin_path.stem + "_resets.jsonl")
    out: list[dict[str, Any]] = []
    if not resets_path.is_file():
        return out
    try:
        for line in resets_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            nano = int(obj.get("nanoTime", t0_ns))
            t_s = max(0.0, (nano - t0_ns) * 1e-9) if t0_ns > 0 else 0.0
            out.append({
                "t_s": round(t_s, 3),
                "rc": int(obj.get("resetCounter", len(out) + 1)),
                "type": str(obj.get("type", "yaw")),
                "source": str(obj.get("source", "")),
            })
    except Exception:
        pass
    return out


_RECORDING_TAGS_LOCK = threading.Lock()
_RECORDING_TAGS_CACHE: dict[str, Any] = {
    "mtime_ns": None,
    "size": None,
    "data": None,
}


def _default_recording_tags_index() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "tag_catalog": [dict(x) for x in DEFAULT_TAG_CATALOG],
        "recordings": {},
    }


def _load_recording_tags_index() -> dict[str, Any]:
    """Load processing_cache/viewer_cache/recording_tags.json with mtime/size caching and graceful empty fallback."""
    with _RECORDING_TAGS_LOCK:
        if not RECORDING_TAGS_PATH.is_file():
            _RECORDING_TAGS_CACHE["mtime_ns"] = None
            _RECORDING_TAGS_CACHE["size"] = None
            _RECORDING_TAGS_CACHE["data"] = None
            return _default_recording_tags_index()
        try:
            st = RECORDING_TAGS_PATH.stat()
            if (
                _RECORDING_TAGS_CACHE["data"] is not None
                and _RECORDING_TAGS_CACHE["mtime_ns"] == st.st_mtime_ns
                and _RECORDING_TAGS_CACHE["size"] == st.st_size
            ):
                return _RECORDING_TAGS_CACHE["data"]
            raw = json.loads(RECORDING_TAGS_PATH.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(raw, dict):
                return _default_recording_tags_index()
            raw_cat = raw.get("tag_catalog")
            if isinstance(raw_cat, list) and len(raw_cat) > 0:
                tag_catalog = [dict(c) for c in raw_cat if isinstance(c, dict) and str(c.get("id", "")).strip()]
            else:
                tag_catalog = [dict(x) for x in DEFAULT_TAG_CATALOG]
            if not tag_catalog:
                tag_catalog = [dict(x) for x in DEFAULT_TAG_CATALOG]
            raw_recs = raw.get("recordings")
            recs_map = raw_recs if isinstance(raw_recs, dict) else {}
            parsed = {
                "schema_version": int(raw.get("schema_version", 1)),
                "generated_at_utc": raw.get("generated_at_utc"),
                "tag_catalog": tag_catalog,
                "recordings": recs_map,
            }
            _RECORDING_TAGS_CACHE["mtime_ns"] = st.st_mtime_ns
            _RECORDING_TAGS_CACHE["size"] = st.st_size
            _RECORDING_TAGS_CACHE["data"] = parsed
            return parsed
        except Exception:
            if _RECORDING_TAGS_CACHE["data"] is not None:
                return _RECORDING_TAGS_CACHE["data"]
            return _default_recording_tags_index()


def _extract_calibration_fallback_from_meta(
    meta_obj: dict[str, Any] | None,
    topology: str,
    slot_present: list[bool],
) -> dict[str, Any]:
    """Build fallback calibration_summary (bone_lengths_cm, mounting_offsets_deg, imu_model) from .meta.json."""
    bone_lengths_cm: dict[str, float] = {}
    mounting_offsets_deg: dict[str, float] = {}
    imu_model = ""
    strap_offsets_note = ""

    if isinstance(meta_obj, dict):
        bo = meta_obj.get("boneOffsets")
        if isinstance(bo, dict):
            def _cm(key: str) -> float | None:
                v = bo.get(key)
                if isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0:
                    return round(float(v) * 100.0, 2)
                return None

            head = _cm("headShift")
            neck = _cm("neckLength")
            uc = bo.get("upperChestLength")
            ch = bo.get("chestLength")
            chest_m = 0.0
            has_chest = False
            if isinstance(uc, (int, float)) and math.isfinite(float(uc)) and float(uc) > 0.0:
                chest_m += float(uc)
                has_chest = True
            if isinstance(ch, (int, float)) and math.isfinite(float(ch)) and float(ch) > 0.0:
                chest_m += float(ch)
                has_chest = True
            chest = round(chest_m * 100.0, 2) if has_chest else None
            waist = _cm("waistLength")
            hip = _cm("hipLength")
            upper_leg = _cm("upperLegLength")
            lower_leg = _cm("lowerLegLength")
            upper_arm = _cm("upperArmLength")
            lower_arm = _cm("lowerArmLength")

            if head is not None:
                bone_lengths_cm["head"] = head
            if neck is not None:
                bone_lengths_cm["neck"] = neck
            if chest is not None and waist is not None:
                bone_lengths_cm["torso"] = round(chest + waist, 2)
            elif chest is not None:
                bone_lengths_cm["torso"] = chest
            if chest is not None:
                bone_lengths_cm["chest"] = chest
            if waist is not None:
                bone_lengths_cm["waist"] = waist
            if hip is not None:
                bone_lengths_cm["hip"] = hip
            if upper_leg is not None:
                bone_lengths_cm["upperLeg"] = upper_leg
            if lower_leg is not None:
                bone_lengths_cm["lowerLeg"] = lower_leg
            if upper_arm is not None:
                bone_lengths_cm["upperArm"] = upper_arm
            if lower_arm is not None:
                bone_lengths_cm["lowerArm"] = lower_arm

            hmd_parts = [x for x in (neck, chest, waist, hip, upper_leg, lower_leg) if x is not None]
            if len(hmd_parts) >= 4:
                bone_lengths_cm["total_hmd_m"] = round(sum(hmd_parts) / 100.0, 4)

        raw_mount = meta_obj.get("savedMountingOffsetsDeg")
        ik_cfg = meta_obj.get("ikHeadingConfig")
        if raw_mount is None and isinstance(ik_cfg, dict):
            raw_mount = ik_cfg.get("savedMountingOffsetsDeg")
        if isinstance(raw_mount, list):
            for idx, name in enumerate(MOUNTING_SLOT_NAMES_7):
                if idx >= len(raw_mount):
                    break
                if idx < len(slot_present) and not slot_present[idx]:
                    continue
                val = raw_mount[idx]
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    mounting_offsets_deg[name] = round(float(val), 2)
        elif isinstance(raw_mount, dict):
            for name in MOUNTING_SLOT_NAMES_7:
                val = raw_mount.get(name)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    mounting_offsets_deg[name] = round(float(val), 2)

        imu_list = meta_obj.get("imuTrackers")
        if isinstance(imu_list, list):
            counts: dict[str, int] = {}
            for item in imu_list:
                if not isinstance(item, dict):
                    continue
                conn = item.get("connected")
                if isinstance(conn, bool) and not conn:
                    continue
                raw_t = item.get("imuType")
                t_str = raw_t.strip() if isinstance(raw_t, str) else ""
                if not t_str:
                    continue
                norm_t = "ICM-45686" if t_str.upper() == "ICM45686" else t_str
                counts[norm_t] = counts.get(norm_t, 0) + 1
            if counts:
                imu_model = max(counts.items(), key=lambda kv: kv[1])[0]

        if isinstance(ik_cfg, dict) and isinstance(ik_cfg.get("savedStrapOffsets"), dict) and len(ik_cfg["savedStrapOffsets"]) > 0:
            strap_offsets_note = f"Pre-saved strap offsets ({len(ik_cfg['savedStrapOffsets'])} edges) in .meta.json."

    return {
        "topology": topology,
        "imu_model": imu_model,
        "proportions_status": "none",
        "proportions_note": "",
        "mounting_note": "",
        "floor_offset_cm": None,
        "floor_mismatch": False,
        "floor_note": "",
        "bone_lengths_cm": bone_lengths_cm,
        "mounting_offsets_deg": mounting_offsets_deg,
        "strap_offsets_note": strap_offsets_note,
        "caveats": [],
    }


def _resolve_recording_tag_enrichment(
    norm_rec: str,
    meta_obj: dict[str, Any] | None,
    topology: str,
    slot_present: list[bool],
    tag_index: dict[str, Any] | None = None,
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """Return (tags, tag_segments, calibration_summary) from recording_tags.json merged with .meta.json fallback."""
    idx = tag_index if isinstance(tag_index, dict) else _load_recording_tags_index()
    recs_map = idx.get("recordings") if isinstance(idx.get("recordings"), dict) else {}
    entry = recs_map.get(norm_rec)
    fb_cal = _extract_calibration_fallback_from_meta(meta_obj, topology, slot_present)

    if not isinstance(entry, dict):
        return [], [], fb_cal

    raw_tags = entry.get("tags")
    tags = [str(t).strip() for t in raw_tags if isinstance(t, str) and t.strip()] if isinstance(raw_tags, list) else []

    raw_segs = entry.get("segments")
    tag_segments = [dict(s) for s in raw_segs if isinstance(s, dict)] if isinstance(raw_segs, list) else []

    raw_cal = entry.get("calibration_summary")
    if isinstance(raw_cal, dict):
        cal = dict(fb_cal)
        for k, v in raw_cal.items():
            if k in ("bone_lengths_cm", "mounting_offsets_deg"):
                if isinstance(v, dict) and len(v) > 0:
                    cal[k] = dict(v)
            elif k == "caveats":
                cal[k] = [str(x) for x in v if isinstance(x, str) and x.strip()] if isinstance(v, list) else []
            elif k in ("topology", "imu_model"):
                if isinstance(v, str) and v.strip():
                    cal[k] = v.strip()
            else:
                cal[k] = v
    else:
        cal = fb_cal

    return tags, tag_segments, cal


def _build_tag_catalog_and_counts(
    recs: list[dict[str, Any]],
    sources_meta: list[dict[str, Any]],
    tag_index: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute top-level tag_catalog and live tag_counts (overall and per source)."""
    idx = tag_index if isinstance(tag_index, dict) else _load_recording_tags_index()
    raw_cat = idx.get("tag_catalog")
    if isinstance(raw_cat, list) and len(raw_cat) > 0:
        tag_catalog = [dict(c) for c in raw_cat if isinstance(c, dict) and str(c.get("id", "")).strip()]
    else:
        tag_catalog = [dict(x) for x in DEFAULT_TAG_CATALOG]

    cat_ids = [str(c["id"]) for c in tag_catalog]
    all_counts: dict[str, int] = {tid: 0 for tid in cat_ids}
    by_source: dict[str, dict[str, int]] = {
        str(s["id"]): {tid: 0 for tid in cat_ids}
        for s in sources_meta
    }

    for r in recs:
        src_id = str(r.get("source", "etalon"))
        if src_id not in by_source:
            by_source[src_id] = {tid: 0 for tid in cat_ids}
        rec_tags = r.get("tags") or []
        seen: set[str] = set()
        for tid in rec_tags:
            if not isinstance(tid, str) or not tid or tid in seen:
                continue
            seen.add(tid)
            all_counts[tid] = all_counts.get(tid, 0) + 1
            by_source[src_id][tid] = by_source[src_id].get(tid, 0) + 1

    tag_counts = {
        "all": all_counts,
        "by_source": by_source,
    }
    return tag_catalog, tag_counts


def _quick_scan_slimebin(
    slimebin_path: Path,
    source_info: dict[str, Any],
    dir_manifest: dict[str, dict[str, Any]] | None = None,
    tag_index: dict[str, Any] | None = None,
    engine: str | None = None,
) -> dict[str, Any]:
    eng = _normalize_engine(engine)
    src_id = str(source_info["id"])
    stem = slimebin_path.stem
    norm_rec = stem if source_info["legacy_unprefixed"] else f"{src_id}/{stem}"
    cache_key = stem if source_info["legacy_unprefixed"] else f"{src_id}__{stem}"
    size = slimebin_path.stat().st_size
    n_frames = max(0, (size - SLIMEBIN_HEADER_BYTES) // SLIMEBIN_RECORD_BYTES)
    t0_ns = 0
    t1_ns = 0
    duration_s = 0.0
    hz = 0.0
    if size >= SLIMEBIN_HEADER_BYTES + SLIMEBIN_RECORD_BYTES:
        with slimebin_path.open("rb") as f:
            hdr = f.read(SLIMEBIN_HEADER_BYTES)
            if hdr[:8] == SLIMEBIN_MAGIC:
                t0_ns = struct.unpack("<q", f.read(8))[0]
                if n_frames > 1:
                    f.seek(SLIMEBIN_HEADER_BYTES + (n_frames - 1) * SLIMEBIN_RECORD_BYTES)
                    t1_ns = struct.unpack("<q", f.read(8))[0]
                    duration_s = max(0.0, (t1_ns - t0_ns) * 1e-9)
                    if duration_s > 0.0:
                        hz = (n_frames - 1) / duration_s
    resets = _parse_resets_jsonl(slimebin_path, t0_ns)
    meta_obj = _read_companion_meta_json(slimebin_path)
    slot_present, topology, replay_layout, mode_6t = _detect_topology(slimebin_path, meta_obj)
    slice_meta = _extract_slice_metadata(slimebin_path, meta_obj, dir_manifest=dir_manifest)
    tags, tag_segments, cal_summary = _resolve_recording_tag_enrichment(
        norm_rec,
        meta_obj,
        topology,
        slot_present,
        tag_index=tag_index,
    )
    ref_path = _find_ref_path(src_id, stem, slimebin_path)
    preferred_events = trusted_attachment_events(slimebin_path)
    preferred_id = reference_cache_path(slimebin_path, _ref_build_cache_dir(src_id), attachment_events=preferred_events).parent.name if preferred_events else ""
    live_path = _find_live_pose_path(cache_key, engine=eng)
    ref_rel: str | None = None
    if ref_path is not None:
        try:
            ref_rel = str(ref_path.relative_to(PROJ_ROOT)).replace("\\", "/")
        except ValueError:
            ref_rel = str(ref_path)
    return {
        "rec": norm_rec,
        "stem": stem,
        "source": src_id,
        "source_label": source_info["label"],
        "cache_key": cache_key,
        "n_frames": int(n_frames),
        "duration_s": round(duration_s, 2),
        "hz": round(hz, 1),
        "size_mb": round(size / (1024.0 * 1024.0), 1),
        "n_resets": len(resets),
        "resets": resets,
        "has_ref": ref_path is not None,
        "ref_source": ref_rel,
        **_reference_origin(ref_path, src_id, slimebin_path),
        "preferred_events": preferred_events,
        "preferred_ref_variant": preferred_id,
        "guided_refs": [
            {"id": key, "events": (_read_ref_meta_fast(path) or {})["attachment_events"]}
            for key, path in _guided_ref_paths(src_id, slimebin_path).items()
        ],
        "has_live": live_path is not None,
        "live_source": str(live_path.name) if live_path is not None else None,
        "topology": topology,
        "n_imu": int(sum(1 for x in slot_present if x)),
        "slot_present": slot_present,
        "mode_6t": bool(mode_6t),
        "replay_layout": int(replay_layout),
        "slice_meta": slice_meta,
        "tags": tags,
        "tag_segments": tag_segments,
        "calibration_summary": cal_summary,
    }


def list_recordings_grouped(engine: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eng = _normalize_engine(engine)
    tag_index = _load_recording_tags_index()
    all_recs: list[dict[str, Any]] = []
    sources_meta: list[dict[str, Any]] = []
    for src in RECORDING_SOURCES:
        src_dir: Path = src["dir"]
        exists = src_dir.is_dir()
        group_recs: list[dict[str, Any]] = []
        if exists:
            dir_manifest = _load_dir_slice_manifest(src_dir)
            files = [p for p in src_dir.glob("*.slimebin") if p.is_file() and SAFE_REC_RE.fullmatch(p.stem)]
            for p in files:
                try:
                    group_recs.append(
                        _quick_scan_slimebin(
                            p, src, dir_manifest=dir_manifest, tag_index=tag_index, engine=eng
                        )
                    )
                except OSError:
                    continue
            if src["id"] == "nikki_2h_staged":
                group_recs.sort(
                    key=lambda r: (
                        0 if (isinstance(r.get("slice_meta"), dict) and r["slice_meta"].get("slice_index") is not None) else 1,
                        int(r["slice_meta"]["slice_index"]) if (isinstance(r.get("slice_meta"), dict) and r["slice_meta"].get("slice_index") is not None) else 0,
                        str(r.get("stem", "")),
                    )
                )
            else:
                group_recs.sort(key=lambda r: str(r.get("stem", "")), reverse=True)
        sources_meta.append({
            "id": src["id"],
            "label": src["label"],
            "short_label": src["short_label"],
            "rel_dir": src["rel_dir"],
            "exists": exists,
            "count": len(group_recs),
            "ref_count": sum(1 for r in group_recs if r.get("has_ref")),
            "live_count": sum(1 for r in group_recs if r.get("has_live")),
        })
        all_recs.extend(group_recs)
    return all_recs, sources_meta


def list_recordings() -> list[dict[str, Any]]:
    recs, _ = list_recordings_grouped()
    return recs


# ---------------------------------------------------------------------------
# Java Runner Compilation (EtalonReplayRunner & RefSeededReplayRunner)
# ---------------------------------------------------------------------------
_JAVA_COMPILE_LOCK = threading.Lock()


def _jdk_bins() -> tuple[Path, Path]:
    javac = DEFAULT_JDK_DIR / "bin" / "javac.exe"
    java = DEFAULT_JDK_DIR / "bin" / "java.exe"
    if not javac.is_file() or not java.is_file():
        raise FileNotFoundError(f"JDK 17 tools not found at {DEFAULT_JDK_DIR}")
    if not DEFAULT_JAR.is_file():
        raise FileNotFoundError(f"Compiled slimevr.jar not found at {DEFAULT_JAR}")
    return javac, java


def _ensure_java_runner_compiled(
    runner_java: Path,
    main_class: str,
    classes_dir: Path,
) -> tuple[Path, Path]:
    javac, java = _jdk_bins()
    if not runner_java.is_file():
        raise FileNotFoundError(f"Java runner source not found: {runner_java}")
    with _JAVA_COMPILE_LOCK:
        classes_dir.mkdir(parents=True, exist_ok=True)
        cls_file = classes_dir / f"{main_class}.class"
        stamp_file = classes_dir / ".build_stamp.json"
        src_st = runner_java.stat()
        jar_st = DEFAULT_JAR.stat()
        resolved_src = str(runner_java.resolve())
        resolved_jar = str(DEFAULT_JAR.resolve())

        need = False
        if not cls_file.is_file():
            need = True
        else:
            cls_mtime_ns = cls_file.stat().st_mtime_ns
            if src_st.st_mtime_ns > cls_mtime_ns or jar_st.st_mtime_ns > cls_mtime_ns:
                need = True
            elif stamp_file.is_file():
                try:
                    stamp = json.loads(stamp_file.read_text(encoding="utf-8"))
                    if (
                        stamp.get("src_path") != resolved_src
                        or stamp.get("jar_path") != resolved_jar
                        or stamp.get("src_mtime_ns") != src_st.st_mtime_ns
                        or stamp.get("src_size") != src_st.st_size
                        or stamp.get("jar_mtime_ns") != jar_st.st_mtime_ns
                        or stamp.get("jar_size") != jar_st.st_size
                    ):
                        need = True
                except Exception:
                    need = True
            else:
                need = True

        if need:
            for old_cls in classes_dir.glob(f"{main_class}*.class"):
                try:
                    old_cls.unlink()
                except OSError:
                    pass
            cmd = [
                str(javac),
                "-encoding", "UTF-8",
                "-cp", str(DEFAULT_JAR),
                "-d", str(classes_dir),
                str(runner_java),
            ]
            rc, out, err = run_tracked_cmd(cmd, cwd=PROJ_ROOT, timeout_s=120.0)
            if rc != 0:
                raise RuntimeError(f"{main_class} javac failed:\n{out}\n{err}")
            stamp_payload = {
                "src_path": resolved_src,
                "jar_path": resolved_jar,
                "src_mtime_ns": src_st.st_mtime_ns,
                "src_size": src_st.st_size,
                "jar_mtime_ns": jar_st.st_mtime_ns,
                "jar_size": jar_st.st_size,
            }
            tmp_stamp = stamp_file.with_suffix(f".tmp_{os.getpid()}.json")
            tmp_stamp.write_text(json.dumps(stamp_payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_stamp, stamp_file)
    return classes_dir, java


def ensure_etalon_compiled() -> tuple[Path, Path]:
    return _ensure_java_runner_compiled(ETALON_RUNNER_JAVA, "EtalonReplayRunner", ETALON_CLASSES_DIR)


def ensure_ref_seeded_compiled() -> tuple[Path, Path]:
    return _ensure_java_runner_compiled(REF_SEEDED_RUNNER_JAVA, "RefSeededReplayRunner", LOCAL_REF_SEEDED_CLASSES_DIR)


def _resolve_etalon_replay_threads() -> int:
    env_t = os.environ.get("SHARK_REPLAY_THREADS", "").strip()
    if env_t:
        try:
            return max(1, min(3, int(env_t)))
        except ValueError:
            pass
    return 3


def _build_etalon_cmd(slimebin_path: Path, dump_out_path: Path, layout: int = 9) -> list[str]:
    cls_dir, java = ensure_etalon_compiled()
    cp = f"{cls_dir}{os.pathsep}{DEFAULT_JAR}"
    t_eff = _resolve_etalon_replay_threads()
    jvm_flags = build_replay_jvm_flags(
        replay_threads=t_eff,
        concurrent_jvms=1,
        heap_max_mb=1024 if t_eff > 1 else 768,
        heap_init_mb=256,
    )
    return [
        str(java),
        *jvm_flags,
        "-cp", cp,
        "EtalonReplayRunner",
        "--slimebin", str(slimebin_path),
        "--dump-live-pose", str(dump_out_path),
        "--stride", "1",
        "--layout", str(layout),
    ]


def _build_python_etalon_cmd(slimebin_path: Path, dump_out_path: Path, layout: int = 9) -> list[str]:
    return [
        sys.executable,
        "-m",
        "shark_py.io.replay_runner",
        "--slimebin", str(slimebin_path),
        "--dump-live-pose", str(dump_out_path),
        "--stride", "1",
        "--layout", str(layout),
        "--no-profile",
    ]


_SEAM_LOAD_LOCK = threading.Lock()
_SEAMS_LOADED_IN_PROC = False


def _ensure_python_seams_loaded_in_proc() -> None:
    """Serialize one-time in-process @cfunc deserialization so concurrent replays never race."""
    global _SEAMS_LOADED_IN_PROC
    if _SEAMS_LOADED_IN_PROC:
        return
    with _SEAM_LOAD_LOCK:
        if _SEAMS_LOADED_IN_PROC:
            return
        if str(PROJ_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJ_ROOT))
        from shark_py.shark import (
            auto_heading_recovery as _ahr_mod,
            bg_reference_estimator as _bg_mod,
            high_disturbance_filter as _k9_mod,
            online_mounting as _om_mod,
            otpe as _otpe_mod,
            seated_lying_drift as _sd_mod,
        )
        _otpe_mod.get_otpe_cfunc_addr()
        _sd_mod.get_sd_cfunc_addr()
        _ahr_mod.get_ahr_cfunc_addr()
        _k9_mod.get_k9_cfunc_addr()
        _om_mod.get_om_cfunc_addr()
        _bg_mod.get_bg_ingest_cfunc_addr()
        _SEAMS_LOADED_IN_PROC = True


def _run_python_etalon_inprocess(
    slimebin_path: Path,
    dump_out_path: Path,
    layout: int = 9,
    *,
    shark_enabled: bool = True,
    no_leg_tweaks: bool = False,
) -> dict[str, Any]:
    if str(PROJ_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJ_ROOT))
    _ensure_python_seams_loaded_in_proc()
    from shark_py.io.replay_runner import EtalonReplayConfig, run_etalon_replay

    dump_out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = EtalonReplayConfig(
        slimebin_path=slimebin_path,
        dump_live_pose_path=dump_out_path,
        stride=1,
        layout=int(layout),
        no_leg_tweaks=bool(no_leg_tweaks),
        profile_stages=False,
        shark_enabled=bool(shark_enabled),
    )
    return run_etalon_replay(cfg)


def _run_python_equalize_inprocess(
    slimebin_path: Path,
    seed: dict[str, Any],
    dump_bin: Path,
    dump_status: Path,
    *,
    shark_enabled: bool = True,
    no_leg_tweaks: bool = False,
) -> dict[str, Any]:
    if str(PROJ_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJ_ROOT))
    _ensure_python_seams_loaded_in_proc()
    from shark_py.io.replay_runner import RefSeededReplayConfig, run_ref_seeded_replay

    dump_bin.parent.mkdir(parents=True, exist_ok=True)
    cfg = RefSeededReplayConfig(
        slimebin_path=slimebin_path,
        dump_live_pose_path=dump_bin,
        seed_data=seed,
        dump_status_json_path=dump_status,
        no_leg_tweaks=bool(no_leg_tweaks),
        profile_stages=False,
        shark_enabled=bool(shark_enabled),
    )
    return run_ref_seeded_replay(cfg)


# ---------------------------------------------------------------------------
# Direct Subsampled Memmap Reader for SLIMELV2 / SLIMELV1 Viewer Loads
# ---------------------------------------------------------------------------
_STOCK_LIVE_FIELDS: tuple[str, ...] = ("applied_yaw_deg", "bones")
_ONLINE_SUB_LIVE_FIELDS: tuple[str, ...] = (
    "applied_yaw_deg",
    "live_flags",
    "ah_state_code",
    "bones",
    "svf_node_info",
    "edge_min_eig",
    "hd_weight",
    "u_hat_live",
)
_ALL_LIVE_BIN_FIELDS: tuple[str, ...] = (
    "t_s",
    "frame_idx",
    "rc",
    "bones",
    "applied_yaw_deg",
    "target_yaw_deg",
    "ah_state_code",
    "live_flags",
    "floor_gain",
    "n_green",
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
_LIVE_BIN_INT_FIELDS: frozenset[str] = frozenset({"frame_idx", "rc", "ah_state_code", "live_flags", "n_green"})
_LIVE_BIN_V2_ONLY_FIELDS: frozenset[str] = frozenset({
    "u_hat_live",
    "edge_min_eig",
    "online_mount_deg",
    "seated_applied_deg",
    "seated_est_dpm",
    "hd_weight",
    "svf_node_info",
    "computed_leg_pos",
    "leg_tweaks_blend",
})


def _close_memmap_safely(mm: np.memmap | None) -> None:
    if mm is None:
        return
    mmap_obj = getattr(mm, "_mmap", None)
    if mmap_obj is not None:
        try:
            mmap_obj.close()
        except Exception:
            pass


def _parse_live_pose_bin_header(dump_path: str | Path) -> tuple[Path, str, int, bool, int, int, int, np.dtype]:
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
    return p, magic, int(ver), bool(has_v2), int(n_frames), int(layout), int(stride), dtype


def _read_live_pose_bin_timebase(dump_path: str | Path) -> dict[str, Any]:
    """Read header, t_s, frame_idx, row-0 applied_yaw_deg, and status_json without loading full bones."""
    p, magic, ver, has_v2, n_frames, layout, stride, dtype = _parse_live_pose_bin_header(dump_path)
    mm: np.memmap | None = None
    try:
        if n_frames > 0:
            mm = np.memmap(p, dtype=dtype, mode="r", offset=32, shape=(n_frames,))
            t_s = mm["t_s"].astype(np.float64, copy=True)
            frame_idx = mm["frame_idx"].astype(np.int32, copy=True)
            rc = mm["rc"].astype(np.int32, copy=True)
            applied_yaw_deg_0 = mm["applied_yaw_deg"][0].astype(np.float64, copy=True)
        else:
            t_s = np.empty(0, dtype=np.float64)
            frame_idx = np.empty(0, dtype=np.int32)
            rc = np.empty(0, dtype=np.int32)
            applied_yaw_deg_0 = None
    finally:
        _close_memmap_safely(mm)
        del mm

    return {
        "magic": magic,
        "version": ver,
        "has_v2": has_v2,
        "n_frames": n_frames,
        "layout": layout,
        "stride": stride,
        "t_s": t_s,
        "frame_idx": frame_idx,
        "rc": rc,
        "applied_yaw_deg_0": applied_yaw_deg_0,
        "status_json": _read_status_json(p),
    }


def _extract_fields_from_live_rows(
    rows: np.ndarray,
    *,
    has_v2: bool,
    fields: Sequence[str] | None,
) -> dict[str, Any]:
    wanted = set(_ALL_LIVE_BIN_FIELDS if fields is None else fields)
    out: dict[str, Any] = {}
    if "bones" in wanted:
        bones = rows["bones"].astype(np.float64, copy=True)
        out["head_pos"] = bones[:, :, 0:3]
        out["tail_pos"] = bones[:, :, 3:6]
        out["quat_xyzw"] = bones[:, :, 6:10]
    for fk in _ALL_LIVE_BIN_FIELDS:
        if fk == "bones" or fk not in wanted:
            continue
        if fk in _LIVE_BIN_V2_ONLY_FIELDS and not has_v2:
            out[fk] = None
            continue
        target_dtype = np.int32 if fk in _LIVE_BIN_INT_FIELDS else np.float64
        out[fk] = rows[fk].astype(target_dtype, copy=True)
    return out


def load_live_pose_bin_subsampled(
    dump_path: str | Path,
    indices: np.ndarray | Sequence[int],
    *,
    fields: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read ONLY the requested frame indices directly via np.memmap (bit-exact to load_live_pose_bin[k][idx])."""
    p, magic, ver, has_v2, n_frames, layout, stride, dtype = _parse_live_pose_bin_header(dump_path)
    idx = np.asarray(indices, dtype=np.int64)
    mm: np.memmap | None = None
    try:
        if n_frames > 0 and len(idx) > 0:
            mm = np.memmap(p, dtype=dtype, mode="r", offset=32, shape=(n_frames,))
            rows = np.array(mm[idx], copy=True)
        else:
            rows = np.empty(0, dtype=dtype)
        extracted = _extract_fields_from_live_rows(rows, has_v2=has_v2, fields=fields)
    finally:
        _close_memmap_safely(mm)
        del mm

    out: dict[str, Any] = {
        "magic": magic,
        "version": ver,
        "has_v2": has_v2,
        "n_frames": n_frames,
        "n_selected": int(len(idx)),
        "layout": layout,
        "stride": stride,
        "status_json": _read_status_json(p),
    }
    out.update(extracted)
    return out


def _compute_learning_gate_grid_indices(n_live: int, t0: float, t1: float) -> np.ndarray:
    if n_live <= 0:
        return np.empty(0, dtype=np.int64)
    dur_s = float(t1 - t0) if n_live > 1 else 0.0
    hz_src = (n_live - 1) / dur_s if dur_s > 1e-3 else 160.0
    grid_step = max(1, int(round(hz_src / 50.0)))
    grid_live = np.arange(0, n_live, grid_step, dtype=np.int64)
    if grid_live[-1] != n_live - 1:
        grid_live = np.append(grid_live, n_live - 1)
    return grid_live


def _load_live_pose_bin_for_viewer_online(
    dump_path: str | Path,
    live_idx: np.ndarray,
    *,
    t_s_full: np.ndarray,
    slimebin_path: Path | None = None,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    """Single-open memmap loader for Viewer SHARK bundles: 30 Hz bones/u_hat + light 50 Hz gate columns."""
    p, magic, ver, has_v2, n_frames, layout, stride, dtype = _parse_live_pose_bin_header(dump_path)
    idx = np.asarray(live_idx, dtype=np.int64)
    has_slimebin = bool(
        slimebin_path is not None
        and slimebin_path.is_file()
        and (slimebin_path.stat().st_size - SLIMEBIN_REC_HEADER_BYTES) >= SLIMEBIN_REC_DTYPE.itemsize
    )
    grid_live = _compute_learning_gate_grid_indices(
        n_frames,
        float(t_s_full[0]) if n_frames > 0 else 0.0,
        float(t_s_full[-1]) if n_frames > 0 else 0.0,
    )
    mm: np.memmap | None = None
    try:
        if n_frames > 0:
            mm = np.memmap(p, dtype=dtype, mode="r", offset=32, shape=(n_frames,))
            rows_sub = np.array(mm[idx], copy=True) if len(idx) > 0 else np.empty(0, dtype=dtype)
            sub_extracted = _extract_fields_from_live_rows(
                rows_sub,
                has_v2=has_v2,
                fields=_ONLINE_SUB_LIVE_FIELDS,
            )
            del rows_sub

            # Extract light 50 Hz gate fields directly without copying unused bones/u_hat_live
            # (only include bones on the rare fallback where .slimebin is absent).
            grid_dict: dict[str, Any] = {
                "t_s": mm["t_s"][grid_live].astype(np.float64, copy=True),
                "frame_idx": mm["frame_idx"][grid_live].astype(np.int32, copy=True),
                "rc": mm["rc"][grid_live].astype(np.int32, copy=True),
                "live_flags": mm["live_flags"][grid_live].astype(np.int32, copy=True),
                "ah_state_code": mm["ah_state_code"][grid_live].astype(np.int32, copy=True),
                "applied_yaw_deg": mm["applied_yaw_deg"][grid_live].astype(np.float64, copy=True),
                "hd_weight": mm["hd_weight"][grid_live].astype(np.float64, copy=True) if has_v2 else None,
                "svf_node_info": mm["svf_node_info"][grid_live].astype(np.float64, copy=True) if has_v2 else None,
                "edge_min_eig": mm["edge_min_eig"][grid_live].astype(np.float64, copy=True) if has_v2 else None,
                "online_mount_deg": mm["online_mount_deg"][grid_live].astype(np.float64, copy=True) if has_v2 else None,
            }
            if not has_slimebin:
                g_bones = mm["bones"][grid_live].astype(np.float64, copy=True)
                grid_dict["head_pos"] = g_bones[:, :, 0:3]
                grid_dict["quat_xyzw"] = g_bones[:, :, 6:10]
        else:
            empty_rows = np.empty(0, dtype=dtype)
            sub_extracted = _extract_fields_from_live_rows(
                empty_rows,
                has_v2=has_v2,
                fields=_ONLINE_SUB_LIVE_FIELDS,
            )
            grid_dict = {}
    finally:
        _close_memmap_safely(mm)
        del mm

    live_sub: dict[str, Any] = {
        "magic": magic,
        "version": ver,
        "has_v2": has_v2,
        "n_frames": n_frames,
        "n_selected": int(len(idx)),
        "layout": layout,
        "stride": stride,
        "status_json": _read_status_json(p),
    }
    live_sub.update(sub_extracted)
    return live_sub, grid_live, grid_dict


# ---------------------------------------------------------------------------
# Binary Bundle Builder, Knee Metrics & Session Cache
# ---------------------------------------------------------------------------
_BONE_PARENT_MAP: dict[int, int] = {child: parent for _, child, parent in JOINT_SPECS}
BONES_META: list[dict[str, Any]] = [
    {
        "idx": i,
        "name": BONE_NAMES[i],
        "parent": _BONE_PARENT_MAP.get(i, -1),
        "imu_slot": int(BONE_TO_IMU[i]),
    }
    for i in range(len(BONE_NAMES))
]

BINARY_ARRAY_ORDER: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("t_s", ()),
    ("signed_err_deg", (9,)),
    ("ref_obs_yaw", (9,)),
    ("ref_obs_strap", (9,)),
    ("ref_obs_mount", (9,)),
    ("ref_obs_pose", (9,)),
    ("on_heading_learn", (9,)),
    ("on_offset_learn", (9,)),
    ("on_mount_learn", (9,)),
    ("on_svf_info", (9,)),
    ("on_edge_eig", (9,)),
    ("on_mount_gate", (9,)),
    ("on_seated_gate", (9,)),
    ("on_hd_weight", (9,)),
    ("on_global_gate", (2,)),
    ("ref_bones", (18, 6)),
    ("on_bones", (18, 6)),
    ("ref_quats", (18, 4)),
    ("on_quats", (18, 4)),
    ("hands", (2, 8)),
    ("pcb_quats", (9, 4)),
    ("ref_imu_pos", (9, 3)),
    ("on_imu_pos", (9, 3)),
    ("knee_metrics", (3,)),
)

STOCK_BINARY_ARRAY_ORDER: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("stock_signed_err_deg", (9,)),
    ("stock_bones", (18, 6)),
    ("stock_quats", (18, 4)),
    ("stock_imu_pos", (9, 3)),
    ("stock_knee_metrics", (3,)),
)

TAU_BINARY_ARRAY_ORDER: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("tau_signed_err_deg", (9,)),
)


def _compute_knee_metrics(ref_bones: np.ndarray, on_bones: np.ndarray) -> np.ndarray:
    """Compute (N, 3) float32: [L_KNEE 3D err cm, L_KNEE lateral err cm, L_TH elev deg]."""
    n = ref_bones.shape[0]
    ref_lk = ref_bones[:, 16, 0:3].astype(np.float64)
    on_lk = on_bones[:, 16, 0:3].astype(np.float64)
    diff = on_lk - ref_lk
    err_3d_cm = 100.0 * np.linalg.norm(diff, axis=1)

    # Body right-left horizontal axis from shoulder heads (L_UA=12 -> R_UA=13), fallback HEAD
    sh_vec = ref_bones[:, 13, 0:3].astype(np.float64) - ref_bones[:, 12, 0:3].astype(np.float64)
    rx = sh_vec[:, 0]
    rz = sh_vec[:, 2]
    rnorm = np.hypot(rx, rz)
    # Fallback where shoulder span is degenerate: use HEAD bone (tail - head) rotated 90 deg in XZ
    hd_vec = ref_bones[:, 0, 3:6].astype(np.float64) - ref_bones[:, 0, 0:3].astype(np.float64)
    fx, fz = hd_vec[:, 0], hd_vec[:, 2]
    fnorm = np.hypot(fx, fz)
    use_sh = rnorm > 1e-3
    ux = np.where(use_sh, rx / np.maximum(rnorm, 1e-6), np.where(fnorm > 1e-3, -fz / np.maximum(fnorm, 1e-6), 1.0))
    uz = np.where(use_sh, rz / np.maximum(rnorm, 1e-6), np.where(fnorm > 1e-3, fx / np.maximum(fnorm, 1e-6), 0.0))
    lat_cm = 100.0 * np.abs(diff[:, 0] * ux + diff[:, 2] * uz)

    # L_THIGH elevation angle from straight-down vertical (0 deg = standing straight, 90 deg = horizontal seated)
    th_vec = ref_bones[:, 6, 3:6].astype(np.float64) - ref_bones[:, 6, 0:3].astype(np.float64)
    th_len = np.maximum(np.linalg.norm(th_vec, axis=1), 1e-6)
    cos_down = np.clip(-th_vec[:, 1] / th_len, -1.0, 1.0)
    th_elev_deg = np.degrees(np.arccos(cos_down))

    out = np.empty((n, 3), dtype=np.float32)
    out[:, 0] = err_3d_cm.astype(np.float32)
    out[:, 1] = lat_cm.astype(np.float32)
    out[:, 2] = th_elev_deg.astype(np.float32)
    return out


_EDGE_PAIRS_9: tuple[tuple[int, int], ...] = (
    (0, 1),  # E0 HIP->WAIST
    (1, 2),  # E1 WAIST->CHEST
    (0, 3),  # E2 HIP->L_TH
    (0, 4),  # E3 HIP->R_TH
    (3, 5),  # E4 L_TH->L_SH
    (4, 6),  # E5 R_TH->R_SH
    (2, 7),  # E6 CH->L_UA
    (2, 8),  # E7 CH->R_UA
    (0, 2),  # E8 HIP->CHEST
)


def _boxcar_mean(x: np.ndarray, win: int) -> np.ndarray:
    """Fast O(N) centered boxcar moving average along axis 0."""
    n = x.shape[0]
    if win <= 1 or n == 0:
        return x.astype(np.float64, copy=False)
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    if x.ndim == 1:
        xp = np.pad(x.astype(np.float64, copy=False), (pad_l, pad_r), mode="edge")
        cs = np.empty(len(xp) + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(xp, out=cs[1:])
        return (cs[win:] - cs[:-win]) / float(win)
    xp = np.pad(x.astype(np.float64, copy=False), ((pad_l, pad_r), (0, 0)), mode="edge")
    cs = np.zeros((xp.shape[0] + 1, xp.shape[1]), dtype=np.float64)
    np.cumsum(xp, axis=0, out=cs[1:])
    return (cs[win:] - cs[:-win]) / float(win)


def _boxcar_max_bool(mask: np.ndarray, win: int) -> np.ndarray:
    """Fast O(N) centered dilation of boolean/float mask along axis 0."""
    if win <= 1 or mask.shape[0] == 0:
        return mask.astype(bool, copy=False)
    return _boxcar_mean(mask.astype(np.float64), win) > (0.5 / float(win))


def _wrap_rad_np(a: np.ndarray) -> np.ndarray:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _compute_online_learning_gates(
    live: dict[str, Any],
    live_idx: np.ndarray,
    slimebin_path: Path | None,
    stand_hmd_y: float = 1.60,
    mode_6t: bool = False,
    *,
    grid_live_data: tuple[np.ndarray, dict[str, Any]] | None = None,
    orig_live_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the 3 live Online Learning-Gate strips (0..1, float32) at `live_idx`:
      - on_heading_learn: (N_sub, 9) gated heading learning quality
      - on_offset_learn:  (N_sub, 9) live strap-offset posture gate + active info flow (E0..E8)
      - on_mount_learn:   (N_sub, 9) live mounting admission/trigger gate (0..6, arms 7..8 = 0)
    """
    n_sub = len(live_idx)
    n_live = int(live["n_frames"])
    if n_sub == 0 or n_live == 0:
        z = np.zeros((n_sub, 9), dtype=np.float32)
        return z, z.copy(), z.copy()

    has_v2 = bool(live.get("has_v2", False))
    flags_sub = _unpack_live_flags(live["live_flags"][live_idx])
    ah_code_sub = live["ah_state_code"][live_idx]
    if has_v2 and live.get("svf_node_info") is not None:
        svf_raw_sub = np.clip(live["svf_node_info"][live_idx] / 180.0, 0.0, 1.0)
    else:
        svf_raw_sub = np.zeros((n_sub, 9), dtype=np.float64)
    if has_v2 and live.get("hd_weight") is not None:
        hd_w_sub = np.clip(live["hd_weight"][live_idx], 0.0, 1.0)
    else:
        hd_w_sub = np.ones((n_sub, 9), dtype=np.float64)

    # 1. On Heading Learn: 0 whenever svf_band_ok == 0 or ah_state not active (CORRECTING=1 / MONITORING=2)
    ah_active_sub = (ah_code_sub == 1) | (ah_code_sub == 2)
    head_allowed_sub = flags_sub["svf_band_ok"] & ah_active_sub
    on_heading_learn = np.where(head_allowed_sub[:, None], svf_raw_sub * hd_w_sub, 0.0).astype(np.float32)

    # Build ~50 Hz uniform-ish grid across the full `live` span for faithful causal gates
    if grid_live_data is not None:
        grid_live, grid_src = grid_live_data
        m = len(grid_live)
        t_g = grid_src["t_s"].astype(np.float64, copy=False)
        live_f_g = grid_src["frame_idx"]
        rc_g = grid_src["rc"]
        flags_g = _unpack_live_flags(grid_src["live_flags"])
        ah_code_g = grid_src["ah_state_code"]
        app_yaw_g = grid_src["applied_yaw_deg"]
        if has_v2 and grid_src.get("hd_weight") is not None:
            hd_w_g = np.clip(grid_src["hd_weight"], 0.0, 1.0)
        else:
            hd_w_g = np.ones((m, 9), dtype=np.float64)
        if has_v2 and grid_src.get("svf_node_info") is not None:
            svf_info_g = grid_src["svf_node_info"]
        else:
            svf_info_g = np.zeros((m, 9), dtype=np.float64)
    else:
        grid_src = None
        live_t = live["t_s"]
        live_f = live["frame_idx"]
        grid_live = _compute_learning_gate_grid_indices(
            n_live,
            float(live_t[0]),
            float(live_t[-1]),
        )
        m = len(grid_live)
        t_g = live_t[grid_live].astype(np.float64)
        live_f_g = live_f[grid_live]
        rc_g = live["rc"][grid_live]
        flags_g = _unpack_live_flags(live["live_flags"][grid_live])
        ah_code_g = live["ah_state_code"][grid_live]
        app_yaw_g = live["applied_yaw_deg"][grid_live]
        if has_v2 and live.get("hd_weight") is not None:
            hd_w_g = np.clip(live["hd_weight"][grid_live], 0.0, 1.0)
        else:
            hd_w_g = np.ones((m, 9), dtype=np.float64)
        if has_v2 and live.get("svf_node_info") is not None:
            svf_info_g = live["svf_node_info"][grid_live]
        else:
            svf_info_g = np.zeros((m, 9), dtype=np.float64)

    dt_g = np.diff(t_g, prepend=t_g[0] - 0.02)
    dt_g = np.clip(dt_g, 1e-3, 0.25)
    dt_med = float(np.median(dt_g)) if m > 1 else 0.02
    fs_g = 1.0 / max(dt_med, 1e-3)
    rc_jump = np.zeros(m, dtype=bool)
    if m > 1:
        rc_jump[1:] = rc_g[1:] != rc_g[:-1]

    # Load pre-heading kinematics from .slimebin via memmap (fallback to live bone quats if unavailable)
    use_slimebin = False
    if slimebin_path is not None and slimebin_path.is_file():
        sz = slimebin_path.stat().st_size
        n_sb = max(0, (sz - SLIMEBIN_REC_HEADER_BYTES) // SLIMEBIN_REC_DTYPE.itemsize)
        if n_sb > 0:
            sb_idx = np.clip(live_f_g, 0, n_sb - 1)
            mm = np.memmap(
                slimebin_path,
                dtype=SLIMEBIN_REC_DTYPE,
                mode="r",
                offset=SLIMEBIN_REC_HEADER_BYTES,
                shape=(n_sb,),
            )
            try:
                ph = np.array(mm["native"]["pos"][sb_idx, 0], dtype=np.float64)
                hr = np.array(mm["native"]["rot"][sb_idx, 0], dtype=np.float64)
                h_age = np.array(mm["native"]["age_ms"][sb_idx, 0], dtype=np.float64)
                ir = np.array(mm["imu"]["adj_rot"][sb_idx], dtype=np.float64)
                ia = np.array(mm["imu"]["lin_acc"][sb_idx], dtype=np.float64)
                i_age = np.array(mm["imu"]["age_ms"][sb_idx], dtype=np.float64)
            finally:
                _close_memmap_safely(mm)
                del mm
            use_slimebin = True

    if not use_slimebin:
        # Fallback directly from SLIMELV2 skeleton bones
        bone_slots = [5, 4, 3, 6, 7, 8, 9, 12, 13]
        if grid_src is not None:
            ph = grid_src["head_pos"][:, 0, :].astype(np.float64)
            hr = grid_src["quat_xyzw"][:, 0, :].astype(np.float64)
            ir = grid_src["quat_xyzw"][:, bone_slots, :].astype(np.float64)
        else:
            ph = live["head_pos"][grid_live, 0, :].astype(np.float64)
            hr = live["quat_xyzw"][grid_live, 0, :].astype(np.float64)
            ir = live["quat_xyzw"][grid_live][:, bone_slots, :].astype(np.float64)
        h_age = np.zeros(m, dtype=np.float64)
        ia = np.zeros((m, 9, 3), dtype=np.float64)
        i_age = np.zeros((m, 9), dtype=np.float64)

    # Rotation matrices for HMD and 9 IMUs
    R_h = q_to_mat(hr)              # (M, 3, 3)
    R_i = q_to_mat(ir)              # (M, 9, 3, 3)
    ry = R_i[:, :, 1, 1]            # (M, 9) local-Y world verticality
    ux_w = R_i[:, :, 0, 1]
    uz_w = R_i[:, :, 2, 1]
    oy = np.arctan2(R_i[:, :, 0, 2] - R_i[:, :, 2, 0], R_i[:, :, 0, 0] + R_i[:, :, 2, 2])

    # HMD yaw matching OnlineMountingEstimator.hmdYawRadFromMat3
    fx_h = -R_h[:, 0, 2]
    fz_h = -R_h[:, 2, 2]
    hn_h = np.hypot(fx_h, fz_h)
    yf_h = np.arctan2(-fx_h, -fz_h)
    yb_h = np.where(-R_h[:, 1, 2] > 0.0, np.arctan2(R_h[:, 0, 1], R_h[:, 2, 1]), np.arctan2(-R_h[:, 0, 1], -R_h[:, 2, 1]))
    hy = _wrap_rad_np(np.where(hn_h >= 0.25, yf_h, yb_h))

    # Local & world angular velocities (rad/s) for all 9 IMUs from consecutive R_i
    om_loc = np.zeros((m, 9, 3), dtype=np.float64)
    if m > 1:
        dR = np.einsum("mkji,mkjl->mkil", R_i[:-1], R_i[1:])
        inv_dt = (1.0 / dt_g[1:])[:, None]
        om_loc[1:, :, 0] = 0.5 * (dR[:, :, 2, 1] - dR[:, :, 1, 2]) * inv_dt
        om_loc[1:, :, 1] = 0.5 * (dR[:, :, 0, 2] - dR[:, :, 2, 0]) * inv_dt
        om_loc[1:, :, 2] = 0.5 * (dR[:, :, 1, 0] - dR[:, :, 0, 1]) * inv_dt
        om_loc[rc_jump] = 0.0
    om_mag_deg = np.linalg.norm(om_loc, axis=2) * (180.0 / math.pi)

    # Lowpass smooth omega (~0.18 s) and angular accel alpha for ||K||_F = sqrt(2*||alpha||^2 + 2*||omega||^4)
    w_om = max(1, int(round(0.18 * fs_g)))
    om_sm = np.empty_like(om_loc)
    for ax in range(3):
        om_sm[:, :, ax] = _boxcar_mean(om_loc[:, :, ax], w_om)
    alpha_sm = np.zeros_like(om_sm)
    if m > 1:
        alpha_raw = np.diff(om_sm, axis=0, prepend=om_sm[:1]) / dt_g[:, None, None]
        alpha_raw[rc_jump] = 0.0
        for ax in range(3):
            alpha_sm[:, :, ax] = _boxcar_mean(alpha_raw[:, :, ax], max(1, int(round(0.12 * fs_g))))
    om_sq = np.sum(om_sm * om_sm, axis=2)
    al_sq = np.sum(alpha_sm * alpha_sm, axis=2)
    k_frob = np.sqrt(np.maximum(0.0, 2.0 * al_sq + 2.0 * om_sq * om_sq))  # (M, 9) exact ||[a]_x + [w]_x^2||_F

    # HMD 0.20 s motion check (OnlineTrackerPositionEstimator.kt:2406-2423)
    lag20 = max(1, int(round(0.20 * fs_g)))
    hmd_spd20 = np.zeros(m, dtype=np.float64)
    hmd_rot20 = np.zeros(m, dtype=np.float64)
    if m > lag20:
        dt20 = np.maximum(1e-3, t_g[lag20:] - t_g[:-lag20])
        hmd_spd20[lag20:] = np.linalg.norm(ph[lag20:] - ph[:-lag20], axis=1) / dt20
        tr20 = np.einsum("mij,mij->m", R_h[:-lag20], R_h[lag20:])
        ang20 = np.degrees(np.arccos(np.clip(0.5 * (tr20 - 1.0), -1.0, 1.0)))
        hmd_rot20[lag20:] = ang20 / dt20
    hmd_pos_ok = np.all(np.isfinite(ph), axis=1) & (np.sum(ph * ph, axis=1) > 1e-6)
    hmd_live = (
        hmd_pos_ok
        & (h_age <= 50.0)
        & ((hmd_rot20 > 0.8) | (hmd_spd20 > 0.015))
        & (~flags_g["hmd_lost"])
        & (~flags_g["recenter_stab"])
    )

    # Protected standing height reference y_stand_ref (OnlineTrackerPositionEstimator.kt:2429-2475)
    expected_eye_h = float(stand_hmd_y) if (math.isfinite(stand_hmd_y) and stand_hmd_y >= 0.8) else 1.60
    very_upright = (
        (ry[:, 0] > 0.92) & (ry[:, 2] > 0.92)
        & (ry[:, 3] > 0.92) & (ry[:, 4] > 0.92)
        & (ry[:, 5] > 0.85) & (ry[:, 6] > 0.85)
    )
    y_stand_ref = np.full(m, expected_eye_h, dtype=np.float64)
    y_ref = expected_eye_h
    y_ref_n = 0
    ph_y_list = ph[:, 1].tolist()
    vu_list = (very_upright & hmd_live).tolist()
    dt_list = dt_g.tolist()
    for i in range(m):
        py = ph_y_list[i]
        if vu_list[i] and math.isfinite(py) and py > 0.25:
            if y_ref_n < 50:
                y_ref = py if y_ref_n == 0 else (0.9 * y_ref + 0.1 * py)
                y_ref_n += 1
            elif py >= y_ref - 0.12 * expected_eye_h:
                a_y = min(0.05, max(0.0, 1.0 - math.exp(-dt_list[i] / 15.0)))
                y_ref += a_y * (py - y_ref)
        y_stand_ref[i] = y_ref if y_ref_n >= 5 else expected_eye_h

    # --- 2. On Offset Learn (E0..E8) ---
    height_ok = ph[:, 1] >= (y_stand_ref - 0.16 * expected_eye_h)
    min_upper_up = np.minimum(np.minimum(ry[:, 0], ry[:, 2]), np.minimum(ry[:, 3], ry[:, 4]))
    max_shin_up = np.maximum(ry[:, 5], ry[:, 6])
    posture_ok_off = hmd_live & height_ok & (min_upper_up >= 0.65) & (max_shin_up >= 0.45)

    # Live d(edge_min_eig)/dt from SLIMELV2 (smoothed ~1.5 s)
    eig_src = grid_src.get("edge_min_eig") if grid_src is not None else live.get("edge_min_eig")
    if has_v2 and eig_src is not None:
        eig_g = eig_src.astype(np.float64, copy=False) if grid_src is not None else eig_src[grid_live].astype(np.float64)
        deig = np.maximum(0.0, np.diff(eig_g, axis=0, prepend=eig_g[:1]))
        deig[rc_jump] = 0.0
        w_eig = max(1, int(round(1.5 * fs_g)))
        eig_rate = _boxcar_mean(deig / dt_g[:, None], w_eig)
    else:
        eig_rate = np.zeros((m, 9), dtype=np.float64)

    w_kin = max(1, int(round(0.45 * fs_g)))
    edge_slip_g = flags_g["edge_slip"]
    on_offset_g = np.zeros((m, 9), dtype=np.float64)
    for e_idx, (p_slot, c_slot) in enumerate(_EDGE_PAIRS_9):
        if mode_6t and e_idx in (0, 1):
            continue
        kp = k_frob[:, p_slot]
        kc = k_frob[:, c_slot]
        k_max = np.maximum(kp, kc)
        k_min = np.minimum(kp, kc)
        if e_idx in (0, 1, 8):
            # Torso edge admission (OnlineTrackerPositionEstimator.kt:2533-2536)
            u_ramp = np.clip((k_max - 1.2) / (2.8 - 1.2), 0.0, 1.0)
            kin_raw = np.where((k_min >= 0.85) & (k_max >= 1.2), u_ramp * u_ramp, 0.0)
            eig_drive = np.clip(eig_rate[:, e_idx] / 0.55, 0.0, 1.0)
        else:
            # Limb edge admission (OnlineTrackerPositionEstimator.kt:2538-2542)
            leg_c_ok = (kc >= 4.0) if e_idx in (2, 3, 4, 5) else True
            kin_raw = np.where((k_max >= 4.0) & leg_c_ok, np.clip((k_max - 4.0) / 14.0, 0.0, 1.0), 0.0)
            eig_drive = np.clip(eig_rate[:, e_idx] / 2.5, 0.0, 1.0)
        kin_sm = _boxcar_mean(kin_raw, w_kin)
        hd_edge = np.minimum(hd_w_g[:, p_slot], hd_w_g[:, c_slot])
        gate_open = posture_ok_off & (hd_edge >= 0.25) & (~edge_slip_g[:, e_idx])
        flow = np.clip(np.maximum(eig_drive, 0.80 * kin_sm), 0.0, 1.0)
        val_e = np.where(gate_open, 0.35 * hd_edge + 0.65 * flow, 0.0)
        # Preserve real live Hessian increments if posture_ok was right on a boundary
        live_inc = (eig_drive > 0.05) & (hd_edge >= 0.25) & (~edge_slip_g[:, e_idx])
        val_e = np.where(live_inc, np.maximum(val_e, 0.35 + 0.65 * eig_drive), val_e)
        on_offset_g[:, e_idx] = np.clip(val_e, 0.0, 1.0)

    # --- 3. On Mount Learn (slots 0..6, arms 7..8 = 0) ---
    # Matching OnlineMountingEstimator.kt Zones 1A (Torso Bend), 1B (Torso Walk), 2&3 (Leg Walk)
    ph_sm = np.empty_like(ph)
    w_ph = max(1, int(round(0.12 * fs_g)))
    for ax in range(3):
        ph_sm[:, ax] = _boxcar_mean(ph[:, ax], w_ph)
    lag40 = max(1, int(round(0.40 * fs_g)))
    vx = np.zeros(m, dtype=np.float64)
    vy_h = np.zeros(m, dtype=np.float64)
    vz = np.zeros(m, dtype=np.float64)
    w_hy_deg = np.zeros(m, dtype=np.float64)
    w_hp_deg = np.zeros(m, dtype=np.float64)
    if m > lag40:
        dt40 = np.maximum(1e-3, t_g[lag40:] - t_g[:-lag40])
        vx[lag40:] = (ph_sm[lag40:, 0] - ph_sm[:-lag40, 0]) / dt40
        vy_h[lag40:] = (ph_sm[lag40:, 1] - ph_sm[:-lag40, 1]) / dt40
        vz[lag40:] = (ph_sm[lag40:, 2] - ph_sm[:-lag40, 2]) / dt40
        w_hy_deg[lag40:] = np.degrees(_wrap_rad_np(hy[lag40:] - hy[:-lag40])) / dt40
        w_hp_deg[lag40:] = np.degrees(_wrap_rad_np(oy[lag40:, 0] - oy[:-lag40, 0])) / dt40
    spd = np.hypot(vx, vz)
    wdir = np.arctan2(-vx, -vz)
    wh_abs = np.abs(w_hy_deg)
    whp_abs = np.abs(w_hp_deg)
    h_ratio = 1.0 - (y_stand_ref - ph[:, 1]) / expected_eye_h

    # Recently upright (within 5.0 s of min_ry_all > 0.86 & max_om_all < 60)
    core_slots = [0, 2, 3, 4, 5, 6] if mode_6t else [0, 1, 2, 3, 4, 5, 6]
    min_ry_core = np.min(ry[:, core_slots], axis=1)
    max_om_core = np.max(om_mag_deg[:, core_slots], axis=1)
    upright_tick = hmd_pos_ok & (min_ry_core > 0.86) & (max_om_core < 60.0) & (ph[:, 1] >= y_stand_ref - 0.18 * expected_eye_h)
    recently_upright = np.zeros(m, dtype=bool)
    last_up_t = -1e9
    t_g_list = t_g.tolist()
    up_list = upright_tick.tolist()
    for i in range(m):
        if up_list[i]:
            last_up_t = t_g_list[i]
        recently_upright[i] = (t_g_list[i] - last_up_t) <= 5.0

    # Reset cooldown (0.8 s after rc jump)
    rc_cool = np.zeros(m, dtype=bool)
    cool_rem = 0.0
    rcj_list = rc_jump.tolist()
    for i in range(m):
        if rcj_list[i]:
            cool_rem = 0.8
        elif cool_rem > 0.0:
            cool_rem = max(0.0, cool_rem - dt_list[i])
        rc_cool[i] = cool_rem > 0.0

    tk_ok = (i_age[:, :7] >= -0.5) & (i_age[:, :7] <= 50.0) & (hd_w_g[:, :7] >= 0.45)
    ah_paused = (ah_code_g == 3) | (ah_code_g == 0) | (ah_code_g == 4)
    hmd_ok_m = hmd_pos_ok & (h_age <= 50.0) & (~flags_g["hmd_lost"]) & (~rc_cool)

    on_mount_g = np.zeros((m, 9), dtype=np.float64)

    # Zone 1A: Strict Torso Forward Bend (slots 0, 1, 2)
    cos_hip_bend = math.cos(math.radians(28.0))
    cos_wa_bend = math.cos(math.radians(25.0))
    cos_ch_bend = math.cos(math.radians(25.0))
    cos_82 = math.cos(math.radians(82.0))
    sh_upright = (ry[:, 5] > 0.84) & (ry[:, 6] > 0.84)
    th_not_seated = (ry[:, 3] > 0.45) & (ry[:, 4] > 0.45)
    torso_ok_1a = (
        hmd_ok_m
        & recently_upright
        & sh_upright
        & th_not_seated
        & (wh_abs <= 30.0)
        & (whp_abs <= 35.0)
        & (h_ratio >= 0.52)
        & (h_ratio <= 0.87)
        & tk_ok[:, 0]
        & tk_ok[:, 2]
    )
    strict_bent = (
        (ry[:, 0] < cos_hip_bend)
        & (True if mode_6t else (tk_ok[:, 1] & (ry[:, 1] < cos_wa_bend)))
        & (ry[:, 2] < cos_ch_bend)
    )
    z1a_open = torso_ok_1a & strict_bent
    az_ch = _wrap_rad_np(np.arctan2(-ux_w[:, 2], -uz_w[:, 2]) + np.radians(app_yaw_g[:, 2]))
    az_hp = _wrap_rad_np(np.arctan2(-ux_w[:, 0], -uz_w[:, 0]) + np.radians(app_yaw_g[:, 0]))
    az_pair_ok = (
        (np.abs(np.degrees(_wrap_rad_np(az_ch - az_hp))) <= 12.0)
        & (np.abs(np.degrees(_wrap_rad_np(az_ch - hy))) <= 12.0)
        & (np.abs(np.degrees(_wrap_rad_np(az_hp - hy))) <= 12.0)
    )
    for k, cos_th, az_lim in ((0, cos_hip_bend, 12.0), (1, cos_wa_bend, 20.0), (2, cos_ch_bend, 12.0)):
        if mode_6t and k == 1:
            continue
        az_k = _wrap_rad_np(np.arctan2(-ux_w[:, k], -uz_w[:, k]) + np.radians(app_yaw_g[:, k]))
        slot_admit = (
            z1a_open
            & az_pair_ok
            & tk_ok[:, k]
            & (om_mag_deg[:, k] <= 150.0)
            & (ry[:, k] > cos_82)
            & (ry[:, k] < cos_th)
            & (np.abs(np.degrees(_wrap_rad_np(az_k - hy))) <= az_lim)
        )
        on_mount_g[:, k] = np.maximum(on_mount_g[:, k], np.where(slot_admit, 0.95, np.where(z1a_open & tk_ok[:, k], 0.50, 0.0)))

    # Zone 1B: Coupled Continuous Walking Torso Alignment (slots 0, 1, 2)
    dw_fwd = np.abs(np.degrees(_wrap_rad_np(wdir - hy)))
    dw_bwd = np.abs(np.degrees(_wrap_rad_np(wdir - (hy + math.pi))))
    dw_walk_min = np.minimum(dw_fwd, dw_bwd)
    walk_torso_base = (
        hmd_ok_m
        & (~ah_paused)
        & (h_ratio >= 0.82)
        & (vy_h >= -0.15)
        & (vy_h <= 0.20)
        & (spd >= 0.30)
        & (dw_walk_min <= 18.0)
        & (wh_abs <= 30.0)
        & (whp_abs <= 30.0)
        & tk_ok[:, 0]
        & tk_ok[:, 2]
        & (ry[:, 0] >= 0.86)
        & (ry[:, 2] >= 0.86)
        & (True if mode_6t else (tk_ok[:, 1] & (ry[:, 1] >= 0.86)))
    )
    tw_streak = np.zeros(m, dtype=np.float64)
    wtb_list = walk_torso_base.tolist()
    s_tw = 0.0
    for i in range(m):
        if wtb_list[i]:
            s_tw += dt_list[i]
        elif s_tw > 0.0:
            s_tw = max(0.0, s_tw - 2.0 * dt_list[i])
        tw_streak[i] = s_tw

    svf_band_g = flags_g["svf_band_ok"]
    for k in (0, 1, 2):
        if mode_6t and k == 1:
            continue
        min_info = 20.0 if k == 2 else 40.0
        svf_ok_k = svf_band_g & (svf_info_g[:, k] >= min_info)
        z1b_open = walk_torso_base & svf_ok_k & tk_ok[:, k]
        z1b_admit = z1b_open & (tw_streak >= 0.45)
        on_mount_g[:, k] = np.maximum(on_mount_g[:, k], np.where(z1b_admit, 0.90, np.where(z1b_open, 0.50, 0.0)))

    # Zones 2 & 3: Decoupled Normal Indoor Walk Leg Pairs (slots 3,5 left; 4,6 right)
    if use_slimebin:
        ch_acc = ia[:, 2, :]
        w_ac = max(1, int(round(0.10 * fs_g)))
        ch_acc_f = np.stack([_boxcar_mean(ch_acc[:, ax], w_ac) for ax in range(3)], axis=1)
        ac_xz_ema = _boxcar_mean(np.hypot(ch_acc_f[:, 0], ch_acc_f[:, 2]), max(1, int(round(0.50 * fs_g))))
        ac_y_abs = np.abs(ch_acc_f[:, 1])
        ac_mag = np.linalg.norm(ch_acc_f, axis=1)
        svf_band_ch = (ac_xz_ema >= 0.12) & (ac_xz_ema <= 1.35) & (ac_y_abs <= 2.8) & (ac_mag <= 3.5)
    else:
        svf_band_ch = np.ones(m, dtype=bool)

    shared_walk_ok = (
        hmd_ok_m
        & (~ah_paused)
        & (h_ratio >= 0.80)
        & (vy_h >= -0.12)
        & (vy_h <= 0.20)
        & svf_band_ch
        & tk_ok[:, 0]
        & tk_ok[:, 2]
        & (ry[:, 0] >= 0.82)
        & (ry[:, 2] >= 0.80)
        & (spd >= 0.48)
        & (dw_fwd <= 16.0)
        & (wh_abs <= 24.0)
        & (whp_abs <= 28.0)
    )
    near_walk = (wh_abs <= 26.0) & (dw_fwd <= 18.0) & (spd >= 0.36)
    w_leg_rms = max(1, int(round(0.80 * fs_g)))
    for th_k, sh_k in ((3, 5), (4, 6)):
        th_ok_step = shared_walk_ok & tk_ok[:, th_k] & (ry[:, th_k] >= 0.58)
        streak_leg = np.zeros(m, dtype=np.float64)
        tok_list = th_ok_step.tolist()
        nw_list = near_walk.tolist()
        s_leg = 0.0
        for i in range(m):
            if tok_list[i]:
                s_leg += dt_list[i]
            elif nw_list[i] and s_leg > 0.0:
                s_leg = max(0.0, s_leg - 2.0 * dt_list[i])
            else:
                s_leg = 0.0
            streak_leg[i] = s_leg

        for k, min_l1, is_shin in ((th_k, 1.00, False), (sh_k, 1.35, True)):
            leg_clean = th_ok_step & tk_ok[:, k] & (ry[:, k] >= 0.65 if is_shin else True)
            om_xz_rms = np.sqrt(np.maximum(0.0, _boxcar_mean(om_loc[:, k, 0] ** 2 + om_loc[:, k, 2] ** 2, w_leg_rms)))
            leg_admit = leg_clean & (streak_leg >= 0.58) & (om_xz_rms >= min_l1)
            on_mount_g[:, k] = np.maximum(on_mount_g[:, k], np.where(leg_admit, 0.90, np.where(leg_clean, 0.50, 0.0)))

    # Overlay actual live online_mount_deg update pulses at 1.0 (bright red) so every real mHat change is unmistakable
    om_src = grid_src.get("online_mount_deg") if grid_src is not None else live.get("online_mount_deg")
    if has_v2 and om_src is not None:
        om_g = om_src.astype(np.float64, copy=False) if grid_src is not None else om_src[grid_live].astype(np.float64)
        dom = np.abs(np.diff(om_g, axis=0, prepend=om_g[:1]))
        dom[rc_jump] = 0.0
        w_pulse = max(1, int(round(1.0 * fs_g)))
        for k in range(7):
            if np.any(dom[:, k] > 1e-4):
                pulse = _boxcar_max_bool(dom[:, k] > 1e-4, w_pulse)
                on_mount_g[:, k] = np.where(pulse, 1.0, on_mount_g[:, k])

    # Arms 7..8 are strictly untouched by OnlineMountingEstimator
    on_mount_g[:, 7:9] = 0.0

    # Map ~50 Hz grid onto requested `live_idx` using local bin max so brief triggers stay crisp at 10 Hz
    search_idx = live_idx if orig_live_idx is None else orig_live_idx
    g_pos = np.searchsorted(grid_live, search_idx, side="left")
    g_pos = np.clip(g_pos, 0, m - 1)
    if n_sub > 1:
        half_bin = max(1, int(round(0.5 * float(np.median(np.diff(g_pos))))))
    else:
        half_bin = 1
    if half_bin <= 1:
        on_offset_learn = on_offset_g[g_pos].astype(np.float32)
        on_mount_learn = on_mount_g[g_pos].astype(np.float32)
    else:
        # Fast strided/windowed pooling via pad + sliding max over small half_bin (~2..3 samples)
        on_offset_learn = np.empty((n_sub, 9), dtype=np.float32)
        on_mount_learn = np.empty((n_sub, 9), dtype=np.float32)
        lo = np.maximum(0, g_pos - half_bin)
        hi = np.minimum(m - 1, g_pos + half_bin)
        # Vectorized max over offsets -half_bin .. +half_bin (typically 5 offsets at 10 Hz!)
        off_acc = on_offset_g[g_pos].copy()
        mnt_acc = on_mount_g[g_pos].copy()
        for d in range(-half_bin, half_bin + 1):
            if d == 0:
                continue
            ii = np.clip(g_pos + d, lo, hi)
            np.maximum(off_acc, on_offset_g[ii], out=off_acc)
            np.maximum(mnt_acc, on_mount_g[ii], out=mnt_acc)
        on_offset_learn[:] = off_acc.astype(np.float32)
        on_mount_learn[:] = mnt_acc.astype(np.float32)

    return on_heading_learn, on_offset_learn, on_mount_learn


_SLOT_TO_BONE_9: tuple[int, ...] = (5, 4, 3, 6, 7, 8, 9, 12, 13)


def _mat3_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Vectorized singularity-free SO(3) (..., 3, 3) -> unit quaternion (..., 4) [x, y, z, w]."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape[:-2]
    M = R.reshape(-1, 3, 3)
    n = M.shape[0]
    q = np.empty((n, 4), dtype=np.float64)
    m00, m11, m22 = M[:, 0, 0], M[:, 1, 1], M[:, 2, 2]
    tr = m00 + m11 + m22

    c0 = tr > 0.0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = (~c0) & (~c1) & (~c2)

    if np.any(c0):
        s = np.sqrt(np.maximum(1e-12, tr[c0] + 1.0)) * 2.0
        q[c0, 3] = 0.25 * s
        q[c0, 0] = (M[c0, 2, 1] - M[c0, 1, 2]) / s
        q[c0, 1] = (M[c0, 0, 2] - M[c0, 2, 0]) / s
        q[c0, 2] = (M[c0, 1, 0] - M[c0, 0, 1]) / s
    if np.any(c1):
        s = np.sqrt(np.maximum(1e-12, 1.0 + m00[c1] - m11[c1] - m22[c1])) * 2.0
        q[c1, 3] = (M[c1, 2, 1] - M[c1, 1, 2]) / s
        q[c1, 0] = 0.25 * s
        q[c1, 1] = (M[c1, 0, 1] + M[c1, 1, 0]) / s
        q[c1, 2] = (M[c1, 0, 2] + M[c1, 2, 0]) / s
    if np.any(c2):
        s = np.sqrt(np.maximum(1e-12, 1.0 + m11[c2] - m00[c2] - m22[c2])) * 2.0
        q[c2, 3] = (M[c2, 0, 2] - M[c2, 2, 0]) / s
        q[c2, 0] = (M[c2, 0, 1] + M[c2, 1, 0]) / s
        q[c2, 1] = 0.25 * s
        q[c2, 2] = (M[c2, 1, 2] + M[c2, 2, 1]) / s
    if np.any(c3):
        s = np.sqrt(np.maximum(1e-12, 1.0 + m22[c3] - m00[c3] - m11[c3])) * 2.0
        q[c3, 3] = (M[c3, 1, 0] - M[c3, 0, 1]) / s
        q[c3, 0] = (M[c3, 0, 2] + M[c3, 2, 0]) / s
        q[c3, 1] = (M[c3, 1, 2] + M[c3, 2, 1]) / s
        q[c3, 2] = 0.25 * s

    nrm = np.linalg.norm(q, axis=-1, keepdims=True)
    bad = (~np.isfinite(nrm[:, 0])) | (nrm[:, 0] < 1e-8)
    q = np.where(bad[:, None], np.array([0.0, 0.0, 0.0, 1.0]), q / np.maximum(nrm, 1e-12))
    return q.reshape(shape + (4,)).astype(np.float32)


def _recorded_pcb_quats(path: Path, frame_indices: np.ndarray) -> np.ndarray:
    """Raw PCB attitude in room coordinates. Zero means no usable recorded orientation."""
    out = np.zeros((len(frame_indices), 9, 4), dtype=np.float32)
    count = (path.stat().st_size - SLIMEBIN_REC_HEADER_BYTES) // SLIMEBIN_REC_DTYPE.itemsize
    if count <= 0 or len(frame_indices) == 0:
        return out
    rec = np.memmap(path, SLIMEBIN_REC_DTYPE, mode="r", offset=SLIMEBIN_REC_HEADER_BYTES, shape=(count,))
    rc = rec["reset_counter"]
    bounds = np.r_[0, np.flatnonzero(rc[1:] != rc[:-1]) + 1, count]
    for start, end in zip(bounds[:-1], bounds[1:]):
        lo, hi = np.searchsorted(frame_indices, (start, end))
        if hi <= lo:
            continue
        ii = frame_indices[lo:hi]
        # SLIMEHR1 stores raw and adjusted quaternions, but not getWorldHeadingFix().
        # Fit its room yaw per reset epoch, allowing the separate local mount to vary by tracker.
        sample = np.linspace(start, end - 1, min(512, end - start), dtype=np.int64)
        raw, adj = rec["imu"]["raw_rot"][sample], rec["imu"]["adj_rot"][sample]
        raw_at = rec["imu"]["raw_rot"][ii]
        for k in range(9):
            bit = 1 << (15 + k)
            ok = ((rec["flags"][sample] & bit) != 0)
            for quat in (raw[:, k], adj[:, k]):
                ok &= np.isfinite(quat).all(axis=1) & (np.linalg.norm(quat, axis=1) > 0.5)
            if np.count_nonzero(ok) < 2:
                continue
            r = q_to_mat(raw[ok, k])
            # Pure room-yaw motion leaves gravity constant in the raw housing; the two yaw factors are then ambiguous.
            if np.max(np.ptp(r[:, 1, :], axis=0)) < 1e-4:
                continue
            yaw, residual, _ = solve_world_heading_fix_psi(r, q_to_mat(adj[ok, k]))
            if not np.isfinite(residual) or residual >= 3.0:  # Same usable mount-fit bound as the reference reader.
                continue
            q = raw_at[:, k]
            valid = ((rec["flags"][ii] & bit) != 0) & np.isfinite(q).all(axis=1) & (np.linalg.norm(q, axis=1) > 0.5)
            out[lo:hi, k][valid] = _mat3_to_quat_xyzw(rot_y_mat(yaw) @ q_to_mat(q[valid]))
    return out


def _tracker_puck_positions(
    bones: np.ndarray, quats: np.ndarray, pcb: np.ndarray, u_hat: np.ndarray | None, green: np.ndarray | None,
) -> np.ndarray:
    """SlimeVR preview geometry. Edge estimates locate the strap along the bone; PCB +Z gives the skin side."""
    h = bones[:, _SLOT_TO_BONE_9, :3]
    t = bones[:, _SLOT_TO_BONE_9, 3:6]
    length = np.linalg.norm(h - t, axis=-1)
    up = (h - t) / np.maximum(length[..., None], 1e-9)
    # Pose dumps remove the shin's footShift rotation offset. Its exported X axis is
    # unchanged by that local X rotation, and the endpoints give the actual bone Y.
    bone_rot = q_to_mat(quats[:, _SLOT_TO_BONE_9])
    right = bone_rot[..., 0]
    back = np.cross(right, up)
    # Legacy reference bundles can lack bone quaternions. Keep their nominal radial axes perpendicular.
    bad = np.linalg.norm(back, axis=-1) < 1e-6
    back[bad] = np.cross(up[bad], bone_rot[..., 2][bad])
    back /= np.maximum(np.linalg.norm(back, axis=-1, keepdims=True), 1e-9)
    right = np.cross(up, back)
    pcb_normal = q_to_mat(pcb)[..., 2]
    nx = np.sum(pcb_normal * right, axis=-1)
    nz = np.sum(pcb_normal * back, axis=-1)
    size = np.hypot(nx, nz)
    nominal_z = np.array([1., 1., -1., -1., -1., -1., -1., 1., 1.])
    nx = np.divide(nx, size, out=np.zeros_like(nx), where=size > 1e-4)
    nz = np.divide(nz, size, out=np.broadcast_to(nominal_z, nz.shape).copy(), where=size > 1e-4)
    # From IkHeadingManager.buildTrackerVisuals / makeVisual. Units are metres.
    r_min = np.array([.035, .040, .060, .035, .035, .025, .025, .035, .035])
    r_default = np.array([.055, .060, .100, .055, .055, .035, .035, .065, .065])
    r_max = np.array([.090, .110, .150, .095, .095, .065, .065, .095, .095])
    nominal_y = -length * np.array([.5, .5, .5, .5, .5, .5, .5, .45, .45])
    # Lower-leg configured length is measured along segment Y before footShift.
    nominal_y[:, 5:7] = .5 * np.sum((t - h)[:, 5:7] * bone_rot[:, 5:7, :, 1], axis=-1)
    y = nominal_y
    radius = r_default
    if u_hat is not None:
        valid = np.all(np.isfinite(u_hat), axis=-1) & np.any(u_hat != 0, axis=-1)
        if green is not None:
            valid &= green[:, :u_hat.shape[1]]
        # Edges 2 and 3 share the pelvis. Use each qualified side once, falling back to edge 0.
        half_width = .5 * np.linalg.norm(h[:, 3] - h[:, 4], axis=-1)
        sides = valid[:, 2:4]
        hip = -u_hat[:, 2:4, :3].copy()
        hip[:, 0, 0] -= half_width
        hip[:, 1, 0] += half_width
        hip[:, :, 1] -= length[:, :1]
        hip_mean = np.sum(np.where(sides[..., None], hip, 0.), axis=1) / np.maximum(sides.sum(axis=1, keepdims=True), 1)
        offsets = np.concatenate([np.where(sides.any(axis=1)[:, None], hip_mean, -u_hat[:, 0, :3])[:, None],
                                  -u_hat[:, 1:2, :3], -u_hat[:, 1:8, 3:6]], axis=1)
        offsets[:, 2, 1] -= length[:, 2]
        learned = valid[:, [0, 1, 1, 2, 3, 4, 5, 6, 7]].copy()
        learned[:, 0] |= sides.any(axis=1)
        y = np.where(learned, offsets[..., 1], nominal_y)
        projection = nx * offsets[..., 0] + nz * offsets[..., 2]
        radius = np.where(learned & (projection > 0.), np.clip(projection, r_min, r_max), r_default)
    return (h + up * y[..., None] + (right * nx[..., None] + back * nz[..., None]) * radius[..., None]).astype(np.float32)


def _extract_online_arrays_at_indices(
    live: dict[str, Any],
    ref_yaw_at_samples: np.ndarray,
    ref_bones_at_samples: np.ndarray,
    live_idx: np.ndarray,
    slimebin_path: Path | None = None,
    stand_hmd_y: float = 1.60,
    mode_6t: bool = False,
    *,
    pcb_quats: np.ndarray,
    seeded_straps: bool = False,
    grid_live_data: tuple[np.ndarray, dict[str, Any]] | None = None,
    orig_live_idx: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    n = len(live_idx)
    app_yaw = live["applied_yaw_deg"][live_idx]
    signed_err = wrap_deg(app_yaw - ref_yaw_at_samples).astype(np.float32)

    flags = _unpack_live_flags(live["live_flags"][live_idx])
    has_v2 = bool(live.get("has_v2", False))

    on_heading_learn, on_offset_learn, on_mount_learn = _compute_online_learning_gates(
        live,
        live_idx,
        slimebin_path=slimebin_path,
        stand_hmd_y=stand_hmd_y,
        mode_6t=mode_6t,
        grid_live_data=grid_live_data,
        orig_live_idx=orig_live_idx,
    )

    if has_v2 and live.get("svf_node_info") is not None:
        on_svf = np.clip(live["svf_node_info"][live_idx] / 180.0, 0.0, 1.0).astype(np.float32)
    else:
        on_svf = np.zeros((n, 9), dtype=np.float32)

    if has_v2 and live.get("edge_min_eig") is not None:
        on_eig = np.clip(live["edge_min_eig"][live_idx] / 12.0, 0.0, 1.0).astype(np.float32)
    else:
        on_eig = np.zeros((n, 9), dtype=np.float32)

    om_act = flags["online_mount_active"].astype(np.float32)
    on_mount = np.zeros((n, 9), dtype=np.float32)
    on_mount[:, :7] = om_act[:, None]

    seated_act = flags["seated"].astype(np.float32)
    on_seated = np.repeat(seated_act[:, None], 9, axis=1).astype(np.float32)

    if has_v2 and live.get("hd_weight") is not None:
        on_hd = np.clip(1.0 - live["hd_weight"][live_idx], 0.0, 1.0).astype(np.float32)
    else:
        on_hd = np.zeros((n, 9), dtype=np.float32)

    svf_band = flags["svf_band_ok"].astype(np.float32)
    ah_code = live["ah_state_code"][live_idx].astype(np.float32)
    on_global = np.stack([svf_band, ah_code], axis=1).astype(np.float32)

    on_bones = np.concatenate(
        [live["head_pos"][live_idx], live["tail_pos"][live_idx]],
        axis=2,
    ).astype(np.float32)

    on_quats = live["quat_xyzw"][live_idx].astype(np.float32)
    q_nrm = np.linalg.norm(on_quats, axis=-1, keepdims=True)
    bad_q = (~np.isfinite(q_nrm[..., 0])) | (q_nrm[..., 0] < 1e-6)
    on_quats = np.where(bad_q[..., None], np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), on_quats / np.maximum(q_nrm, 1e-6))

    u_hat = live.get("u_hat_live")
    on_imu_pos = _tracker_puck_positions(
        on_bones, on_quats, pcb_quats, u_hat[live_idx] if u_hat is not None else None,
        None if seeded_straps else flags["edge_green"],
    )

    knee_metrics = _compute_knee_metrics(ref_bones_at_samples, on_bones)

    return {
        "signed_err_deg": signed_err,
        "on_heading_learn": on_heading_learn,
        "on_offset_learn": on_offset_learn,
        "on_mount_learn": on_mount_learn,
        "on_svf_info": on_svf,
        "on_edge_eig": on_eig,
        "on_mount_gate": on_mount,
        "on_seated_gate": on_seated,
        "on_hd_weight": on_hd,
        "on_global_gate": on_global,
        "on_bones": on_bones,
        "on_quats": on_quats,
        "on_imu_pos": on_imu_pos,
        "knee_metrics": knee_metrics,
    }


def _pack_binary_bundle(
    arrays: dict[str, np.ndarray],
    order: tuple[tuple[str, tuple[int, ...]], ...] = BINARY_ARRAY_ORDER,
) -> tuple[bytes, dict[str, Any]]:
    chunks: list[bytes] = []
    manifest: dict[str, Any] = {}
    offset = 0
    for name, _ in order:
        arr = np.ascontiguousarray(arrays[name], dtype="<f4")
        raw = arr.tobytes()
        manifest[name] = {
            "offset": offset,
            "byte_length": len(raw),
            "count": int(arr.size),
            "shape": [int(d) for d in arr.shape],
            "dtype": "float32",
        }
        chunks.append(raw)
        offset += len(raw)
    blob = b"".join(chunks)
    return blob, manifest


def _extract_resets_from_ref(ref_rc: np.ndarray, ref_t_s: np.ndarray, slimebin_path: Path) -> list[dict[str, Any]]:
    # Map resetCounter -> type from companion _resets.jsonl if present
    type_map: dict[int, str] = {}
    resets_path = slimebin_path.with_name(slimebin_path.stem + "_resets.jsonl")
    if resets_path.is_file():
        try:
            for line in resets_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if "resetCounter" in obj:
                    type_map[int(obj["resetCounter"])] = str(obj.get("type", "yaw"))
        except Exception:
            pass

    out: list[dict[str, Any]] = []
    if len(ref_rc) > 1:
        jumps = np.where(ref_rc[1:] != ref_rc[:-1])[0] + 1
        for f in jumps:
            fi = int(f)
            rc_val = int(ref_rc[fi])
            out.append({
                "t_s": round(float(ref_t_s[fi]), 3),
                "frame": fi,
                "rc": rc_val,
                "type": type_map.get(rc_val, "yaw"),
            })
    return out


def _bundle_cache_key(
    cache_key: str,
    max_hz: float,
    ref_path: Path,
    live_path: Path,
    engine: str | None = None,
) -> Path:
    eng = _normalize_engine(engine)
    r_st = ref_path.stat()
    l_st = live_path.stat()
    ref_hash = (_read_ref_meta_fast(ref_path) or {}).get("ref_algo_hash")
    # Keep historical flat-cache bundle keys. Versioned caches also identify their options and solver.
    ref_identity = f"{ref_hash}:{ref_path.parent.name}:" if ref_path.parent.parent.name == ref_hash else ""
    if eng == "python":
        py_mt = _min_python_replay_mtime_ns()
        sig = (
            f"v{BUNDLE_SCHEMA_VERSION}:engine=python:{cache_key}:{max_hz:.2f}:"
            f"{ref_identity}{r_st.st_size}:{r_st.st_mtime_ns}:"
            f"{l_st.st_size}:{l_st.st_mtime_ns}:"
            f"py:{py_mt}"
        )
        h = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
        BUNDLES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return BUNDLES_CACHE_DIR / f"{cache_key}_py_{int(round(max_hz))}hz_{h}.npz"

    j_st = DEFAULT_JAR.stat()
    e_st = ETALON_RUNNER_JAVA.stat()
    sig = (
        f"v{BUNDLE_SCHEMA_VERSION}:{cache_key}:{max_hz:.2f}:"
        f"{ref_identity}{r_st.st_size}:{r_st.st_mtime_ns}:"
        f"{l_st.st_size}:{l_st.st_mtime_ns}:"
        f"{j_st.st_size}:{j_st.st_mtime_ns}:"
        f"{e_st.st_size}:{e_st.st_mtime_ns}"
    )
    h = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
    BUNDLES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return BUNDLES_CACHE_DIR / f"{cache_key}_{int(round(max_hz))}hz_{h}.npz"


def _bundle_cache_key_live_only(
    cache_key: str,
    max_hz: float,
    slimebin_path: Path,
    live_path: Path,
    engine: str | None = None,
) -> Path:
    eng = _normalize_engine(engine)
    b_st = slimebin_path.stat()
    l_st = live_path.stat()
    if eng == "python":
        py_mt = _min_python_replay_mtime_ns()
        sig = (
            f"v{BUNDLE_SCHEMA_VERSION}:engine=python:noref:{cache_key}:{max_hz:.2f}:"
            f"{b_st.st_size}:{b_st.st_mtime_ns}:"
            f"{l_st.st_size}:{l_st.st_mtime_ns}:"
            f"py:{py_mt}"
        )
        h = hashlib.sha256(sig.encode("ascii")).hexdigest()[:12]
        BUNDLES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return BUNDLES_CACHE_DIR / f"{cache_key}_py_noref_{int(round(max_hz))}hz_{h}.npz"

    j_st = DEFAULT_JAR.stat()
    e_st = ETALON_RUNNER_JAVA.stat()
    sig = (
        f"v{BUNDLE_SCHEMA_VERSION}:noref:{cache_key}:{max_hz:.2f}:"
        f"{b_st.st_size}:{b_st.st_mtime_ns}:"
        f"{l_st.st_size}:{l_st.st_mtime_ns}:"
        f"{j_st.st_size}:{j_st.st_mtime_ns}:"
        f"{e_st.st_size}:{e_st.st_mtime_ns}"
    )
    h = hashlib.sha256(sig.encode("ascii")).hexdigest()[:12]
    BUNDLES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return BUNDLES_CACHE_DIR / f"{cache_key}_noref_{int(round(max_hz))}hz_{h}.npz"


def _invalidate_bundles_for_rec(rec: str) -> None:
    try:
        _, _, norm_rec, cache_key = _parse_rec_id(rec)
    except ValueError:
        norm_rec = rec
        cache_key = rec.replace("/", "__")
    if BUNDLES_CACHE_DIR.is_dir():
        for p in BUNDLES_CACHE_DIR.glob(f"{cache_key}_*.npz"):
            try:
                p.unlink()
            except Exception:
                pass
    with _SESSIONS_LOCK:
        drop_keys = [k for k, v in _SESSIONS.items() if v.get("rec") in (rec, norm_rec)]
        for k in drop_keys:
            _SESSIONS.pop(k, None)
    with _TAU_SESSIONS_LOCK:
        drop_tau = [k for k, v in _TAU_SESSIONS.items() if v.get("rec") in (rec, norm_rec)]
        for k in drop_tau:
            _TAU_SESSIONS.pop(k, None)


def _extract_hands_from_slimebin(slimebin_path: Path, frame_indices: np.ndarray) -> np.ndarray:
    """Extract (N, 2, 8) float32 VR controller poses [px,py,pz,qx,qy,qz,qw,valid] directly from .slimebin."""
    n = int(len(frame_indices))
    hands = np.zeros((n, 2, 8), dtype=np.float32)
    hands[:, :, 6] = 1.0
    if n == 0:
        return hands
    try:
        size = slimebin_path.stat().st_size
        n_rec = max(0, (size - SLIMEBIN_REC_HEADER_BYTES) // SLIMEBIN_REC_DTYPE.itemsize)
    except OSError:
        return hands
    if n_rec <= 0:
        return hands
    mm = None
    try:
        mm = np.memmap(
            slimebin_path,
            dtype=SLIMEBIN_REC_DTYPE,
            mode="r",
            offset=SLIMEBIN_REC_HEADER_BYTES,
            shape=(n_rec,),
        )
        f_idx = np.clip(np.asarray(frame_indices, dtype=np.int64), 0, n_rec - 1)
        h_pos = np.asarray(mm["native"]["pos"][f_idx, 1:3, :], dtype=np.float32)
        h_rot = np.asarray(mm["native"]["rot"][f_idx, 1:3, :], dtype=np.float32)
        f_bits = np.asarray(mm["flags"][f_idx], dtype=np.uint32)
        p_ok = np.all(np.isfinite(h_pos), axis=-1) & (np.linalg.norm(h_pos, axis=-1) > 1e-4)
        q_nrm = np.linalg.norm(h_rot, axis=-1, keepdims=True)
        q_ok = np.all(np.isfinite(h_rot), axis=-1) & (q_nrm[..., 0] > 1e-4)
        h_rot_u = np.where(
            q_ok[..., None],
            h_rot / np.maximum(q_nrm, 1e-6),
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        )
        c_ok = np.stack([((f_bits >> 13) & 1) != 0, ((f_bits >> 14) & 1) != 0], axis=1)
        valid_h = p_ok & q_ok & c_ok
        hands[:, :, 0:3] = np.where(valid_h[..., None], h_pos, 0.0)
        hands[:, :, 3:7] = h_rot_u
        hands[:, :, 7] = valid_h.astype(np.float32)
    except Exception:
        pass
    finally:
        if mm is not None:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
            del mm
    return hands


def _augment_bundle_meta(
    meta: dict[str, Any],
    info: dict[str, Any],
    *,
    has_ref: bool,
    ref_path: Path | None,
    slot_present: list[bool],
    topology: str,
    slice_meta: dict[str, Any] | None,
    meta_obj: dict[str, Any] | None = None,
    engine: str | None = None,
) -> dict[str, Any]:
    out = dict(meta)
    out["engine"] = _normalize_engine(engine)
    out["rec"] = info["rec"]
    out["stem"] = info["stem"]
    out["source"] = info["source"]
    out["source_label"] = info["source_label"]
    out["has_ref"] = bool(has_ref)
    if ref_path is not None:
        out.update(_reference_origin(ref_path, info["source"], info["slimebin_path"]))
        try:
            out["ref_source"] = str(ref_path.relative_to(PROJ_ROOT)).replace("\\", "/")
        except ValueError:
            out["ref_source"] = str(ref_path)
    else:
        out["ref_source"] = None
    out["topology"] = topology
    out["slot_present"] = list(slot_present)
    out["slice_meta"] = slice_meta
    if meta_obj is None and isinstance(info.get("slimebin_path"), Path):
        meta_obj = _read_companion_meta_json(info["slimebin_path"])
    tags, tag_segments, cal_summary = _resolve_recording_tag_enrichment(
        info["rec"],
        meta_obj,
        topology,
        slot_present,
    )
    out["tags"] = tags
    out["tag_segments"] = tag_segments
    out["calibration_summary"] = cal_summary
    if not has_ref:
        out["mode"] = "live_only"
    return out


_SESSIONS_LOCK = threading.Lock()
_SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_CACHED_SESSIONS = 6

_STOCK_SESSIONS_LOCK = threading.Lock()
_STOCK_SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_CACHED_STOCK_SESSIONS = 8

_TAU_SESSIONS_LOCK = threading.Lock()
_TAU_SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_CACHED_TAU_SESSIONS = 24

_BUNDLE_BUILD_LOCKS_GUARD = threading.Lock()
_BUNDLE_BUILD_LOCKS: dict[str, threading.Lock] = {}


def _put_stock_session(stock_key: str, entry: dict[str, Any]) -> None:
    with _STOCK_SESSIONS_LOCK:
        _STOCK_SESSIONS[stock_key] = entry
        _STOCK_SESSIONS.move_to_end(stock_key)
        while len(_STOCK_SESSIONS) > _MAX_CACHED_STOCK_SESSIONS:
            _STOCK_SESSIONS.popitem(last=False)


def _get_stock_session(stock_key: str) -> dict[str, Any] | None:
    with _STOCK_SESSIONS_LOCK:
        entry = _STOCK_SESSIONS.get(stock_key)
        if entry is not None:
            _STOCK_SESSIONS.move_to_end(stock_key)
        return entry


def _put_tau_session(tau_key: str, entry: dict[str, Any]) -> None:
    with _TAU_SESSIONS_LOCK:
        _TAU_SESSIONS[tau_key] = entry
        _TAU_SESSIONS.move_to_end(tau_key)
        while len(_TAU_SESSIONS) > _MAX_CACHED_TAU_SESSIONS:
            _TAU_SESSIONS.popitem(last=False)


def _get_tau_session(tau_key: str) -> dict[str, Any] | None:
    with _TAU_SESSIONS_LOCK:
        entry = _TAU_SESSIONS.get(tau_key)
        if entry is not None:
            _TAU_SESSIONS.move_to_end(tau_key)
        return entry


def _get_bundle_lock(session_key: str) -> threading.Lock:
    with _BUNDLE_BUILD_LOCKS_GUARD:
        lk = _BUNDLE_BUILD_LOCKS.get(session_key)
        if lk is None:
            lk = threading.Lock()
            _BUNDLE_BUILD_LOCKS[session_key] = lk
        return lk


def _put_session(session_key: str, entry: dict[str, Any]) -> None:
    with _SESSIONS_LOCK:
        _SESSIONS[session_key] = entry
        _SESSIONS.move_to_end(session_key)
        while len(_SESSIONS) > _MAX_CACHED_SESSIONS:
            _SESSIONS.popitem(last=False)


def _get_session(session_key: str) -> dict[str, Any] | None:
    with _SESSIONS_LOCK:
        entry = _SESSIONS.get(session_key)
        if entry is not None:
            _SESSIONS.move_to_end(session_key)
        return entry


def _build_or_load_original_bundle(
    rec: str, max_hz: float, engine: str | None = None, ref_variant: str = "",
) -> dict[str, Any]:
    eng = _normalize_engine(engine)
    info = _resolve_recording(rec)
    norm_rec = info["rec"]
    cache_key = info["cache_key"]
    slimebin_path: Path = info["slimebin_path"]
    ref_path = _find_ref_path(info["source"], info["stem"], slimebin_path, ref_variant)
    live_path = _find_live_pose_path(cache_key, engine=eng)
    if live_path is None:
        raise FileNotFoundError(f"Missing live pose dump ({eng}) for {norm_rec}")

    eng_pfx = "py_" if eng == "python" else ""
    # Fast in-memory session hit before disk I/O or lock contention
    if ref_path is not None:
        cache_file = _bundle_cache_key(cache_key, max_hz, ref_path, live_path, engine=eng)
        session_key = f"orig_{eng_pfx}{cache_key}_{int(round(max_hz))}hz_{cache_file.stem[-12:]}"
    else:
        cache_file = _bundle_cache_key_live_only(cache_key, max_hz, slimebin_path, live_path, engine=eng)
        session_key = f"live_{eng_pfx}{cache_key}_{int(round(max_hz))}hz_{cache_file.stem[-12:]}"

    cached_entry = _get_session(session_key)
    if cached_entry is not None:
        return cached_entry

    with _get_bundle_lock(session_key):
        cached_entry = _get_session(session_key)
        if cached_entry is not None:
            return cached_entry
        return _build_or_load_original_bundle_locked(
            info=info,
            norm_rec=norm_rec,
            cache_key=cache_key,
            slimebin_path=slimebin_path,
            ref_path=ref_path,
            live_path=live_path,
            max_hz=max_hz,
            cache_file=cache_file,
            session_key=session_key,
            engine=eng,
        )


def _build_or_load_original_bundle_locked(
    *,
    info: dict[str, Any],
    norm_rec: str,
    cache_key: str,
    slimebin_path: Path,
    ref_path: Path | None,
    live_path: Path,
    max_hz: float,
    cache_file: Path,
    session_key: str,
    engine: str | None = None,
) -> dict[str, Any]:
    eng = _normalize_engine(engine)
    meta_obj = _read_companion_meta_json(slimebin_path)
    slot_present, topology, _, detected_mode_6t = _detect_topology(slimebin_path, meta_obj)
    dir_manifest = _load_dir_slice_manifest(info["source_dir"])
    slice_meta = _extract_slice_metadata(slimebin_path, meta_obj, dir_manifest=dir_manifest)

    # Branch A: Full Reference + Live comparison bundle
    if ref_path is not None:
        if cache_file.is_file():
            try:
                with np.load(cache_file, allow_pickle=False) as z:
                    meta_cached = json.loads(str(z["__meta_json__"].item()))
                    arrays = {name: np.array(z[name], copy=True) for name, _ in BINARY_ARRAY_ORDER}
                    ref_f_idx = np.array(z["ref_f_idx"], copy=True)
                    ref_yaw_sub = np.array(z["ref_yaw_sub"], copy=True)
                meta = _augment_bundle_meta(
                    meta_cached,
                    info,
                    has_ref=True,
                    ref_path=ref_path,
                    slot_present=slot_present,
                    topology=topology,
                    slice_meta=slice_meta,
                    engine=eng,
                )
                blob, manifest = _pack_binary_bundle(arrays)
                _attach_ref_inspector_manifest(manifest, ref_path)
                entry = {
                    "session_key": session_key,
                    "rec": norm_rec,
                    "max_hz": float(max_hz),
                    "mode": "original",
                    "meta": meta,
                    "arrays": arrays,
                    "ref_f_idx": ref_f_idx,
                    "ref_yaw_sub": ref_yaw_sub,
                    "ref_path": ref_path,
                    "ref_inspector_cache": None,
                    "ref_inspector_cache_sig": None,
                    "blob": blob,
                    "manifest": manifest,
                    "eq_info": None,
                }
                _put_session(session_key, entry)
                return entry
            except Exception:
                pass

        # Build fresh downsampled bundle from ref.npz + live_pose.bin
        with np.load(ref_path, allow_pickle=False) as ref_z:
            ref_meta = json.loads(str(ref_z["__meta_json__"].item()))
            ref_t_s = np.asarray(ref_z["t_s"], dtype=np.float64)
            ref_rc = np.asarray(ref_z["rc"], dtype=np.int32)
            ref_yaw_all = np.asarray(ref_z["yaw_drift_deg"], dtype=np.float64)
            ref_obs_yaw_all = np.asarray(ref_z["obs_yaw"], dtype=np.float32)
            ref_obs_strap_all = np.asarray(ref_z["obs_strap"], dtype=np.float32)
            ref_obs_mount_all = np.asarray(ref_z["obs_mount"], dtype=np.float32)
            ref_obs_pose_all = np.asarray(ref_z["obs_pose"], dtype=np.float32)
            ref_bhead_all = np.asarray(ref_z["bone_head_pos"], dtype=np.float32)
            ref_btail_all = np.asarray(ref_z["bone_tail_pos"], dtype=np.float32)
            ref_brot_all = np.asarray(ref_z["bone_rot"], dtype=np.float32) if "bone_rot" in ref_z.files else None
            ref_nat_pos_all = np.asarray(ref_z["native_pos"], dtype=np.float32) if "native_pos" in ref_z.files else None
            ref_nat_rot_all = np.asarray(ref_z["native_rot"], dtype=np.float32) if "native_rot" in ref_z.files else None
            ref_nat_conn_all = np.asarray(ref_z["native_connected"], dtype=bool) if "native_connected" in ref_z.files else None
            ref_u_hat = np.asarray(ref_z["u_hat"], dtype=np.float32) if "u_hat" in ref_z.files else None

        live_tb = _read_live_pose_bin_timebase(live_path)
        n_live = int(live_tb["n_frames"])
        live_t = live_tb["t_s"]
        live_f = live_tb["frame_idx"]
        dur_s = float(live_t[-1] - live_t[0]) if n_live > 1 else 0.0
        hz_src = (n_live - 1) / dur_s if dur_s > 0.0 else float(ref_meta.get("fs_hz", 160.0))

        max_hz_clamped = float(np.clip(max_hz, 2.0, 60.0))
        stride = max(1, int(round(hz_src / max_hz_clamped)))
        idx_sub = np.arange(0, n_live, stride, dtype=np.int64)
        if len(idx_sub) == 0 or idx_sub[-1] != n_live - 1:
            idx_sub = np.append(idx_sub, n_live - 1)

        ref_f_idx = np.clip(live_f[idx_sub], 0, len(ref_t_s) - 1).astype(np.int32)
        t_sub = live_t[idx_sub].astype(np.float32)
        ref_yaw_sub = ref_yaw_all[ref_f_idx]

        ref_bones = np.concatenate(
            [ref_bhead_all[ref_f_idx], ref_btail_all[ref_f_idx]],
            axis=2,
        ).astype(np.float32)

        if ref_brot_all is not None:
            ref_quats = _mat3_to_quat_xyzw(ref_brot_all[ref_f_idx])
        else:
            ref_quats = np.zeros((len(ref_f_idx), 18, 4), dtype=np.float32)
            ref_quats[:, :, 3] = 1.0

        # Pack Left/Right VR controller poses [px, py, pz, qx, qy, qz, qw, valid]
        hands = np.zeros((len(ref_f_idx), 2, 8), dtype=np.float32)
        hands[:, :, 6] = 1.0
        if ref_nat_pos_all is not None and ref_nat_rot_all is not None and ref_nat_pos_all.shape[1] >= 3:
            h_pos = ref_nat_pos_all[ref_f_idx, 1:3, :]
            h_rot = ref_nat_rot_all[ref_f_idx, 1:3, :]
            p_ok = np.all(np.isfinite(h_pos), axis=-1) & (np.linalg.norm(h_pos, axis=-1) > 1e-4)
            q_nrm = np.linalg.norm(h_rot, axis=-1, keepdims=True)
            q_ok = np.all(np.isfinite(h_rot), axis=-1) & (q_nrm[..., 0] > 1e-4)
            h_rot_u = np.where(q_ok[..., None], h_rot / np.maximum(q_nrm, 1e-6), np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
            if ref_nat_conn_all is not None and ref_nat_conn_all.shape[1] >= 3:
                c_ok = ref_nat_conn_all[ref_f_idx, 1:3]
            else:
                c_ok = np.ones_like(p_ok, dtype=bool)
            valid_h = p_ok & q_ok & c_ok
            hands[:, :, 0:3] = np.where(valid_h[..., None], h_pos, 0.0)
            hands[:, :, 3:7] = h_rot_u
            hands[:, :, 7] = valid_h.astype(np.float32)

        pcb_quats = _recorded_pcb_quats(slimebin_path, live_f[idx_sub])
        ref_imu_pos = _tracker_puck_positions(
            ref_bones, ref_quats, pcb_quats, ref_u_hat[ref_f_idx] if ref_u_hat is not None else None, None,
        )

        mode_6t = bool(ref_meta.get("mode_6t", detected_mode_6t))
        live_sub, grid_live, grid_dict = _load_live_pose_bin_for_viewer_online(
            live_path,
            idx_sub,
            t_s_full=live_t,
            slimebin_path=slimebin_path,
        )
        on_dict = _extract_online_arrays_at_indices(
            live_sub,
            ref_yaw_sub,
            ref_bones,
            np.arange(len(idx_sub), dtype=np.int64),
            slimebin_path=slimebin_path,
            stand_hmd_y=float(ref_meta.get("stand_hmd_y", 1.70)),
            mode_6t=mode_6t,
            pcb_quats=pcb_quats,
            grid_live_data=(grid_live, grid_dict),
            orig_live_idx=idx_sub,
        )

        arrays: dict[str, np.ndarray] = {
            "t_s": t_sub,
            "ref_obs_yaw": np.clip(ref_obs_yaw_all[ref_f_idx], 0.0, 1.0).astype(np.float32),
            "ref_obs_strap": np.clip(ref_obs_strap_all[ref_f_idx], 0.0, 1.0).astype(np.float32),
            "ref_obs_mount": np.clip(ref_obs_mount_all[ref_f_idx], 0.0, 1.0).astype(np.float32),
            "ref_obs_pose": np.clip(ref_obs_pose_all[ref_f_idx], 0.0, 1.0).astype(np.float32),
            "ref_bones": ref_bones,
            "ref_quats": ref_quats,
            "hands": hands,
            "ref_imu_pos": ref_imu_pos,
            "pcb_quats": pcb_quats,
        }
        arrays.update(on_dict)

        hz_view = (len(idx_sub) - 1) / dur_s if dur_s > 0.0 else hz_src
        resets = _extract_resets_from_ref(ref_rc, ref_t_s, slimebin_path)
        status_json = live_tb.get("status_json") or _read_status_json(live_path)
        server_ver, bg_ref_enabled, bg_ref_obj = _extract_status_fields(status_json)
        meta = _augment_bundle_meta(
            {
                "rec": norm_rec,
                "duration_s": round(float(live_t[-1]), 3) if n_live > 0 else 0.0,
                "hz_src": round(float(hz_src), 2),
                "hz_view": round(float(hz_view), 2),
                "n_samples": int(len(idx_sub)),
                "y_floor_m": float(ref_meta.get("y_floor_m", 0.0)),
                "stand_hmd_y": float(ref_meta.get("stand_hmd_y", 1.70)),
                "mode_6t": mode_6t,
                "resets": resets,
                "trackers": list(SLOT_NAMES),
                "tracker_styles": [{"color": c, "ls": ls, "lw": lw} for c, ls, lw in TRACKER_STYLES],
                "edges": list(EDGE_SHORT_LABELS),
                "edge_names": list(EDGE_NAMES_9),
                "bones": BONES_META,
                "ah_states": {str(k): v for k, v in AH_STATE_NAMES.items()},
                "mode": "original",
                "server_version": server_ver,
                "bg_ref_enabled": bool(bg_ref_enabled),
                "background_reference": bg_ref_obj,
                "live_source": live_path.name,
            },
            info,
            has_ref=True,
            ref_path=ref_path,
            slot_present=slot_present,
            topology=topology,
            slice_meta=slice_meta,
            engine=eng,
        )

        # Save bundle cache atomically
        tmp_npz = cache_file.with_suffix(
            f".tmp_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}.npz"
        )
        try:
            save_payload: dict[str, Any] = {
                "__meta_json__": np.array(json.dumps(meta)),
                "ref_f_idx": ref_f_idx,
                "ref_yaw_sub": ref_yaw_sub.astype(np.float32),
            }
            for name, _ in BINARY_ARRAY_ORDER:
                save_payload[name] = arrays[name]
            np.savez(tmp_npz, **save_payload)
            os.replace(tmp_npz, cache_file)
        except Exception:
            try:
                if tmp_npz.is_file():
                    tmp_npz.unlink()
            except OSError:
                pass

        blob, manifest = _pack_binary_bundle(arrays)
        _attach_ref_inspector_manifest(manifest, ref_path)
        entry = {
            "session_key": session_key,
            "rec": norm_rec,
            "max_hz": float(max_hz),
            "mode": "original",
            "meta": meta,
            "arrays": arrays,
            "ref_f_idx": ref_f_idx,
            "ref_yaw_sub": ref_yaw_sub,
            "ref_path": ref_path,
            "ref_inspector_cache": None,
            "ref_inspector_cache_sig": None,
            "blob": blob,
            "manifest": manifest,
            "eq_info": None,
        }
        _put_session(session_key, entry)
        return entry

    # Branch B: Live-Only mode (no cached .ref.npz yet - never HTTP 500!)
    if cache_file.is_file():
        try:
            with np.load(cache_file, allow_pickle=False) as z:
                meta_cached = json.loads(str(z["__meta_json__"].item()))
                arrays = {name: np.array(z[name], copy=True) for name, _ in BINARY_ARRAY_ORDER}
                ref_f_idx = np.array(z["ref_f_idx"], copy=True)
                ref_yaw_sub = np.array(z["ref_yaw_sub"], copy=True)
            meta = _augment_bundle_meta(
                meta_cached,
                info,
                has_ref=False,
                ref_path=None,
                slot_present=slot_present,
                topology=topology,
                slice_meta=slice_meta,
                engine=eng,
            )
            blob, manifest = _pack_binary_bundle(arrays)
            _attach_ref_inspector_manifest(manifest, None)
            entry = {
                "session_key": session_key,
                "rec": norm_rec,
                "max_hz": float(max_hz),
                "mode": "live_only",
                "meta": meta,
                "arrays": arrays,
                "ref_f_idx": ref_f_idx,
                "ref_yaw_sub": ref_yaw_sub,
                "ref_path": None,
                "ref_inspector_cache": None,
                "ref_inspector_cache_sig": None,
                "blob": blob,
                "manifest": manifest,
                "eq_info": None,
            }
            _put_session(session_key, entry)
            return entry
        except Exception:
            pass

    live_tb = _read_live_pose_bin_timebase(live_path)
    n_live = int(live_tb["n_frames"])
    if n_live <= 0:
        raise ValueError(f"Live pose dump contains 0 frames for {norm_rec}")
    live_t = live_tb["t_s"]
    live_f = live_tb["frame_idx"]
    dur_s = float(live_t[-1] - live_t[0]) if n_live > 1 else 0.0
    hz_src = (n_live - 1) / dur_s if dur_s > 0.0 else 160.0

    max_hz_clamped = float(np.clip(max_hz, 2.0, 60.0))
    stride = max(1, int(round(hz_src / max_hz_clamped)))
    idx_sub = np.arange(0, n_live, stride, dtype=np.int64)
    if len(idx_sub) == 0 or idx_sub[-1] != n_live - 1:
        idx_sub = np.append(idx_sub, n_live - 1)

    n_sub = int(len(idx_sub))
    ref_f_idx = live_f[idx_sub].astype(np.int32)
    t_sub = live_t[idx_sub].astype(np.float32)
    ref_yaw_sub = np.zeros((n_sub, 9), dtype=np.float64)

    live_sub, grid_live, grid_dict = _load_live_pose_bin_for_viewer_online(
        live_path,
        idx_sub,
        t_s_full=live_t,
        slimebin_path=slimebin_path,
    )
    on_bones_tmp = np.concatenate(
        [live_sub["head_pos"], live_sub["tail_pos"]],
        axis=2,
    ).astype(np.float32)
    head_y = on_bones_tmp[:, 0, 1].astype(np.float64)
    head_y_ok = head_y[np.isfinite(head_y) & (head_y > 0.4) & (head_y < 2.6)]
    if len(head_y_ok) >= 5:
        stand_hmd_y = float(np.clip(np.percentile(head_y_ok, 95), 1.0, 2.2))
    else:
        stand_hmd_y = 1.65

    hands = _extract_hands_from_slimebin(slimebin_path, ref_f_idx)
    pcb_quats = _recorded_pcb_quats(slimebin_path, ref_f_idx)
    mode_6t = bool(detected_mode_6t) or (int(live_tb.get("layout", 9)) == 6)

    on_dict = _extract_online_arrays_at_indices(
        live_sub,
        ref_yaw_sub,
        on_bones_tmp,
        np.arange(n_sub, dtype=np.int64),
        slimebin_path=slimebin_path,
        stand_hmd_y=stand_hmd_y,
        mode_6t=mode_6t,
        pcb_quats=pcb_quats,
        grid_live_data=(grid_live, grid_dict),
        orig_live_idx=idx_sub,
    )
    # Zero comparative knee errors (cols 0..1) while keeping real L_Thigh elevation (col 2)
    km = on_dict["knee_metrics"]
    if km.shape[1] >= 2:
        km[:, 0:2] = 0.0

    zeros_obs = np.zeros((n_sub, 9), dtype=np.float32)
    arrays = {
        "t_s": t_sub,
        "ref_obs_yaw": zeros_obs,
        "ref_obs_strap": zeros_obs.copy(),
        "ref_obs_mount": zeros_obs.copy(),
        "ref_obs_pose": zeros_obs.copy(),
        "ref_bones": on_dict["on_bones"].copy(),
        "ref_quats": on_dict["on_quats"].copy(),
        "hands": hands,
        "ref_imu_pos": on_dict["on_imu_pos"].copy(),
        "pcb_quats": pcb_quats,
    }
    arrays.update(on_dict)

    hz_view = (n_sub - 1) / dur_s if dur_s > 0.0 else hz_src
    resets = _extract_resets_from_ref(live_tb["rc"], live_t, slimebin_path)
    status_json = live_tb.get("status_json") or _read_status_json(live_path)
    server_ver, bg_ref_enabled, bg_ref_obj = _extract_status_fields(status_json)
    meta = _augment_bundle_meta(
        {
            "rec": norm_rec,
            "duration_s": round(float(live_t[-1]), 3),
            "hz_src": round(float(hz_src), 2),
            "hz_view": round(float(hz_view), 2),
            "n_samples": n_sub,
            "y_floor_m": 0.0,
            "stand_hmd_y": round(stand_hmd_y, 3),
            "mode_6t": mode_6t,
            "resets": resets,
            "trackers": list(SLOT_NAMES),
            "tracker_styles": [{"color": c, "ls": ls, "lw": lw} for c, ls, lw in TRACKER_STYLES],
            "edges": list(EDGE_SHORT_LABELS),
            "edge_names": list(EDGE_NAMES_9),
            "bones": BONES_META,
            "ah_states": {str(k): v for k, v in AH_STATE_NAMES.items()},
            "mode": "live_only",
            "server_version": server_ver,
            "bg_ref_enabled": bool(bg_ref_enabled),
            "background_reference": bg_ref_obj,
            "live_source": live_path.name,
        },
        info,
        has_ref=False,
        ref_path=None,
        slot_present=slot_present,
        topology=topology,
        slice_meta=slice_meta,
        engine=eng,
    )

    tmp_npz = cache_file.with_suffix(
        f".tmp_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}.npz"
    )
    try:
        save_payload = {
            "__meta_json__": np.array(json.dumps(meta)),
            "ref_f_idx": ref_f_idx,
            "ref_yaw_sub": ref_yaw_sub.astype(np.float32),
        }
        for name, _ in BINARY_ARRAY_ORDER:
            save_payload[name] = arrays[name]
        np.savez(tmp_npz, **save_payload)
        os.replace(tmp_npz, cache_file)
    except Exception:
        try:
            if tmp_npz.is_file():
                tmp_npz.unlink()
        except OSError:
            pass

    blob, manifest = _pack_binary_bundle(arrays)
    _attach_ref_inspector_manifest(manifest, None)
    entry = {
        "session_key": session_key,
        "rec": norm_rec,
        "max_hz": float(max_hz),
        "mode": "live_only",
        "meta": meta,
        "arrays": arrays,
        "ref_f_idx": ref_f_idx,
        "ref_yaw_sub": ref_yaw_sub,
        "ref_path": None,
        "ref_inspector_cache": None,
        "ref_inspector_cache_sig": None,
        "blob": blob,
        "manifest": manifest,
        "eq_info": None,
    }
    _put_session(session_key, entry)
    return entry


def _quat_xyzw_to_rotmat_3x3(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q[0] / n, q[1] / n, q[2] / n, q[3] / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def _rotmat_to_quat_xyzw_list(R: np.ndarray) -> list[float]:
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(n) or n <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    inv = 1.0 / n
    if w < 0.0:
        inv = -inv
    return [float(x * inv), float(y * inv), float(z * inv), float(w * inv)]


def _rot_y_3x3(rad: float) -> np.ndarray:
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _augment_seed_with_ref_mount_and_spine(
    seed: dict[str, Any],
    ref_dict: dict[str, Any],
    f_start: int,
) -> None:
    # 1. AnalyticalSmoothSpine steady-state EMA init: pre-step state before f_start is f_start - 1
    #    (at f_start == 0, the true pre-step state is cold: wSm=0.0, floorTransitionGain=1.0).
    if f_start > 0:
        if "spine_w_sm" in ref_dict:
            v = float(ref_dict["spine_w_sm"][f_start - 1])
            if math.isfinite(v):
                seed["spine_w_sm"] = float(np.clip(v, 0.0, 1.0))
        if "spine_floor_gain" in ref_dict:
            v = float(ref_dict["spine_floor_gain"][f_start - 1])
            if math.isfinite(v):
                seed["spine_floor_gain"] = float(np.clip(v, 0.25, 1.0))

    # 2. Exact R_meas_0 = Ry(psi_seg) * R_raw * L_mount reconstruction for xfer_rc* / batch_mount segments
    req = ("L_mount_ref", "psi_seg_rad", "m_ref_deg", "imu_raw_rot", "imu_adj_rot")
    if not all(k in ref_dict for k in req):
        return

    mode_6t = int(seed.get("layout", 9)) == 6
    if "slot_present" in ref_dict:
        slot_present = np.asarray(ref_dict["slot_present"], dtype=bool)
    else:
        slot_present = np.ones(9, dtype=bool)
        if mode_6t:
            slot_present[[1, 7, 8]] = False

    psi0 = np.asarray(ref_dict["psi_seg_rad"][f_start], dtype=np.float64)
    L_ref0 = np.asarray(ref_dict["L_mount_ref"][f_start], dtype=np.float64)
    m_apply = np.radians(np.asarray(ref_dict["m_ref_deg"][f_start], dtype=np.float64))
    if mode_6t:
        m_apply[1] = m_apply[0]
    for ka in (7, 8):
        if not slot_present[ka]:
            m_apply[ka] = m_apply[2]

    raw_f0 = ref_dict["imu_raw_rot"][f_start]
    adj_f0 = ref_dict["imu_adj_rot"][f_start]
    conn_f0 = (
        np.asarray(ref_dict["imu_connected"][f_start], dtype=bool)
        if "imu_connected" in ref_dict
        else np.ones(9, dtype=bool)
    )

    L_sess = np.zeros((9, 3, 3), dtype=np.float64)
    max_diff_deg = 0.0
    for k in range(9):
        if not slot_present[k]:
            L_sess[k] = np.eye(3, dtype=np.float64)
            continue
        # offline_pose_reconstructor.py:4808: L_mount_ref = sess["L_mount"] @ rot_y(-m_apply)
        L_k = L_ref0[k] @ _rot_y_3x3(float(m_apply[k]))
        if not np.all(np.isfinite(L_k)):
            L_sess[k] = np.eye(3, dtype=np.float64)
            continue
        # Project cleanly onto SO(3) via SVD
        u_svd, _, vt_svd = np.linalg.svd(L_k)
        L_k = u_svd @ vt_svd
        if np.linalg.det(L_k) < 0.0:
            u_svd[:, -1] *= -1.0
            L_k = u_svd @ vt_svd
        L_sess[k] = L_k

        if conn_f0[k]:
            R_raw = _quat_xyzw_to_rotmat_3x3(raw_f0[k]) if raw_f0.ndim == 2 else np.asarray(raw_f0[k], dtype=np.float64)
            R_adj = _quat_xyzw_to_rotmat_3x3(adj_f0[k]) if adj_f0.ndim == 2 else np.asarray(adj_f0[k], dtype=np.float64)
            R_m0 = _rot_y_3x3(float(psi0[k])) @ R_raw @ L_k
            tr = float(np.trace(R_adj.T @ R_m0))
            ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
            if ang_deg > max_diff_deg:
                max_diff_deg = ang_deg

    seed["raw_mount_diff_deg"] = round(float(max_diff_deg), 4)
    if max_diff_deg > 0.05:
        q_left = []
        q_right = []
        for k in range(9):
            if slot_present[k]:
                ha = 0.5 * float(psi0[k])
                ql = [0.0, math.sin(ha), 0.0, math.cos(ha)]
                if ql[3] < 0.0:
                    ql = [-c for c in ql]
                q_left.append(ql)
                q_right.append(_rotmat_to_quat_xyzw_list(L_sess[k]))
            else:
                q_left.append([0.0, 0.0, 0.0, 1.0])
                q_right.append([0.0, 0.0, 0.0, 1.0])
        seed["use_raw_mount_override"] = True
        seed["raw_mount_override_rc"] = int(seed.get("rc_start", 0))
        seed["raw_mount_left_xyzw"] = q_left
        seed["raw_mount_right_xyzw"] = q_right
    else:
        seed["use_raw_mount_override"] = False


_REF_SEED_REQUIRED_KEYS: tuple[str, ...] = (
    "__meta_json__",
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
    "drift_rate_dpm",
    "b_pcb_dpm",
    "yaw_rate_dpm",
    "spine_w_sm",
    "spine_floor_gain",
    "L_mount_ref",
    "imu_raw_rot",
    "imu_adj_rot",
    "slot_present",
    "imu_connected",
)
_REF_SEED_CACHE_MAX = 4
_REF_SEED_CACHE_LOCK = threading.Lock()
_REF_SEED_CACHE: "OrderedDict[tuple[str, int, int, float, float], dict[str, Any]]" = OrderedDict()
_REF_SEED_LOAD_LOCKS_GUARD = threading.Lock()
_REF_SEED_LOAD_LOCKS: dict[tuple[str, int, int, float, float], threading.Lock] = {}


def _get_ref_seed_load_lock(key: tuple[str, int, int, float, float]) -> threading.Lock:
    with _REF_SEED_LOAD_LOCKS_GUARD:
        lk = _REF_SEED_LOAD_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _REF_SEED_LOAD_LOCKS[key] = lk
        return lk


def _clear_ref_seed_cache() -> None:
    with _REF_SEED_CACHE_LOCK:
        _REF_SEED_CACHE.clear()


def _load_or_extract_ref_seed(
    ref_path: Path,
    t_start: float,
    duration_s: float,
) -> dict[str, Any]:
    """Thread-safe singleflight loader + small LRU cache for Equalize/Stock Ref seed extraction.

    Loads only the required seed keys from `.ref.npz` (skipping ~1.8 GB of bone arrays)
    and shares the extracted immutable seed JSON + read-only `ref_yaw_all` across concurrent
    `/api/equalize` and `/api/stock_overlay` requests so `.ref.npz` is read once.
    """
    rf_resolved = ref_path.resolve()
    rf_st = rf_resolved.stat()
    cache_key = (
        str(rf_resolved),
        int(rf_st.st_size),
        int(rf_st.st_mtime_ns),
        round(float(t_start), 6),
        round(float(duration_s), 6),
    )
    with _REF_SEED_CACHE_LOCK:
        cached = _REF_SEED_CACHE.get(cache_key)
        if cached is not None:
            _REF_SEED_CACHE.move_to_end(cache_key)
            return {
                **cached,
                "seed": json.loads(cached["seed_json_text"]),
                "cache_hit": True,
            }

    with _get_ref_seed_load_lock(cache_key):
        with _REF_SEED_CACHE_LOCK:
            cached = _REF_SEED_CACHE.get(cache_key)
            if cached is not None:
                _REF_SEED_CACHE.move_to_end(cache_key)
                return {
                    **cached,
                    "seed": json.loads(cached["seed_json_text"]),
                    "cache_hit": True,
                }

        with np.load(rf_resolved, allow_pickle=False) as ref_z:
            avail = set(ref_z.files)
            ref_dict: dict[str, Any] = {
                k: ref_z[k] for k in _REF_SEED_REQUIRED_KEYS if k in avail
            }
            if "__meta_json__" in ref_dict:
                ref_dict["__meta_json__"] = str(ref_dict["__meta_json__"].item())
            rec_end = float(ref_dict["t_s"][-1])
            clamped_t_start = float(np.clip(t_start, 0.0, max(0.0, rec_end - 0.5)))
            clamped_dur = float(np.clip(duration_s, 1.0, max(1.0, rec_end - clamped_t_start)))
            f_start, start_label = resolve_start_frame(ref_dict, f"{clamped_t_start:.6f}")
            seed = extract_ref_seed(ref_dict, f_start, clamped_dur)
            _augment_seed_with_ref_mount_and_spine(seed, ref_dict, f_start)
            ref_yaw_all = np.array(ref_dict["yaw_drift_deg"], dtype=np.float64, copy=True)
            ref_yaw_all.setflags(write=False)

        seed_json_text = json.dumps(seed, indent=2, sort_keys=True)
        seed_hash = hashlib.sha256(seed_json_text.encode("utf-8")).hexdigest()[:12]
        entry = {
            "seed_json_text": seed_json_text,
            "seed_hash": seed_hash,
            "ref_yaw_all": ref_yaw_all,
            "rec_end": rec_end,
            "clamped_t_start": clamped_t_start,
            "clamped_dur": clamped_dur,
            "f_start": int(f_start),
            "start_label": start_label,
            "rf_size": int(rf_st.st_size),
            "rf_mtime_ns": int(rf_st.st_mtime_ns),
        }
        with _REF_SEED_CACHE_LOCK:
            _REF_SEED_CACHE[cache_key] = entry
            _REF_SEED_CACHE.move_to_end(cache_key)
            while len(_REF_SEED_CACHE) > _REF_SEED_CACHE_MAX:
                _REF_SEED_CACHE.popitem(last=False)

        return {
            **entry,
            "seed": json.loads(seed_json_text),
            "cache_hit": False,
        }


def run_equalize_for_recording(
    rec: str,
    t_start: float,
    duration_s: float,
    max_hz: float = DEFAULT_MAX_HZ,
    engine: str | None = None,
    ref_variant: str = "",
) -> dict[str, Any]:
    eng = _normalize_engine(engine)
    info = _resolve_recording(rec)
    norm_rec = info["rec"]
    cache_key = info["cache_key"]
    slimebin_path: Path = info["slimebin_path"]
    ref_path = _find_ref_path(info["source"], info["stem"], slimebin_path, ref_variant)
    if ref_path is None or not ref_path.is_file():
        raise ValueError(
            f"Equalize requires a cached Offline Reference (.ref.npz) for {norm_rec}. Click 'Build Ref' first."
        )

    # Ensure we have the original base bundle to clone (Reference stays 100% untouched!)
    op_id = _begin_activity_op(
        "equalize",
        norm_rec,
        eng,
        "Loading base bundle...",
        t_start_s=round(float(t_start), 2),
        t_end_s=round(float(t_start + duration_s), 2),
        duration_s=round(float(duration_s), 2),
        full_clip=False,
    )
    try:
        return _run_equalize_for_recording_tracked(
            op_id=op_id,
            eng=eng,
            info=info,
            norm_rec=norm_rec,
            cache_key=cache_key,
            slimebin_path=slimebin_path,
            ref_path=ref_path,
            t_start=t_start,
            duration_s=duration_s,
            max_hz=max_hz,
            ref_variant=ref_variant,
        )
    finally:
        _end_activity_op(op_id)


def _run_equalize_for_recording_tracked(
    op_id: str,
    eng: str,
    info: dict[str, Any],
    norm_rec: str,
    cache_key: str,
    slimebin_path: Path,
    ref_path: Path,
    t_start: float,
    duration_s: float,
    max_hz: float,
    ref_variant: str,
) -> dict[str, Any]:
    base_entry = _build_or_load_original_bundle(norm_rec, max_hz, engine=eng, ref_variant=ref_variant)

    _update_activity_op(op_id, "Extracting Ref seed...")
    seed_bundle = _load_or_extract_ref_seed(ref_path, t_start, duration_s)
    rec_end = float(seed_bundle["rec_end"])
    clamped_t_start = float(seed_bundle["clamped_t_start"])
    clamped_dur = float(seed_bundle["clamped_dur"])
    eq_t_end_est = clamped_t_start + clamped_dur
    full_clip = (rec_end > 0.0) and ((clamped_dur / rec_end) >= 0.95)
    _update_activity_op(
        op_id,
        "Extracting Ref seed...",
        t_start_s=round(clamped_t_start, 2),
        t_end_s=round(eq_t_end_est, 2),
        duration_s=round(clamped_dur, 2),
        rec_duration_s=round(rec_end, 2),
        full_clip=bool(full_clip),
    )
    f_start = int(seed_bundle["f_start"])
    start_label = str(seed_bundle["start_label"])
    seed = seed_bundle["seed"]
    ref_yaw_all = seed_bundle["ref_yaw_all"]
    seed_json_text = str(seed_bundle["seed_json_text"])
    seed_hash = str(seed_bundle["seed_hash"])
    rf_size = int(seed_bundle["rf_size"])
    rf_mtime_ns = int(seed_bundle["rf_mtime_ns"])

    EQUALIZE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if eng == "python":
        py_mt = _min_python_replay_mtime_ns()
        min_eq_mtime_ns = max(py_mt, rf_mtime_ns)
        eq_sig = (
            f"v{BUNDLE_SCHEMA_VERSION}:eqv{EQUALIZE_SCHEMA_VERSION}:engine=python:{cache_key}:"
            f"{f_start}:{int(round(clamped_dur))}:py:{py_mt}:"
            f"{rf_size}:{rf_mtime_ns}:{seed_hash}"
        )
        eq_hash = hashlib.sha256(eq_sig.encode("ascii")).hexdigest()[:10]
        tag = f"{cache_key}_py_f{f_start}_dur{int(round(clamped_dur))}s_{eq_hash}"
    else:
        j_st = DEFAULT_JAR.stat()
        rs_st = REF_SEEDED_RUNNER_JAVA.stat()
        min_eq_mtime_ns = max(j_st.st_mtime_ns, rs_st.st_mtime_ns, rf_mtime_ns)
        eq_sig = (
            f"v{BUNDLE_SCHEMA_VERSION}:eqv{EQUALIZE_SCHEMA_VERSION}:{cache_key}:{f_start}:{int(round(clamped_dur))}:"
            f"{j_st.st_size}:{j_st.st_mtime_ns}:"
            f"{rs_st.st_size}:{rs_st.st_mtime_ns}:"
            f"{rf_size}:{rf_mtime_ns}:"
            f"{seed_hash}"
        )
        eq_hash = hashlib.sha256(eq_sig.encode("ascii")).hexdigest()[:10]
        tag = f"{cache_key}_f{f_start}_dur{int(round(clamped_dur))}s_{eq_hash}"
    seed_json = EQUALIZE_CACHE_DIR / f"{tag}.seed.json"
    dump_bin = EQUALIZE_CACHE_DIR / f"{tag}.live_pose.bin"
    dump_status = Path(str(dump_bin) + ".status.json")

    can_reuse = False
    if dump_bin.is_file() and dump_status.is_file():
        try:
            db_st = dump_bin.stat()
            ds_st = dump_status.stat()
            if (
                db_st.st_size > 32
                and db_st.st_mtime_ns >= min_eq_mtime_ns
                and ds_st.st_mtime_ns >= min_eq_mtime_ns
            ):
                cached_status = _read_status_json(dump_bin)
                _, cached_bg_en, _ = _extract_status_fields(cached_status)
                if cached_bg_en:
                    can_reuse = True
        except OSError:
            can_reuse = False

    wall_s = 0.0
    if not can_reuse:
        seed_json.write_text(seed_json_text, encoding="utf-8")
        if dump_status.is_file():
            try:
                dump_status.unlink()
            except OSError:
                pass
        if eng == "python":
            t0 = time.perf_counter()
            with _NumbaCompileGuard(
                on_waiting=lambda: _update_activity_op(op_id, "Waiting for Numba compilation..."),
                on_compiling=lambda: _update_activity_op(
                    op_id,
                    "Compiling Python Numba kernels (one-time after code update)...",
                ),
                on_warm=lambda: _update_activity_op(op_id, "Running Python Equalize replay..."),
            ) as guard:
                _run_python_equalize_inprocess(slimebin_path, seed, dump_bin, dump_status)
                guard.mark_warm()
            wall_s = time.perf_counter() - t0
        else:
            _update_activity_op(op_id, "Running Java Equalize replay...")
            cls_dir, java = ensure_ref_seeded_compiled()
            cp = f"{cls_dir}{os.pathsep}{DEFAULT_JAR}"
            cmd = [
                str(java),
                "-XX:+UseParallelGC",
                "-Xms256m",
                "-Xmx512m",
                "-cp", cp,
                "RefSeededReplayRunner",
                "--slimebin", str(slimebin_path),
                "--seed-json", str(seed_json),
                "--dump-live-pose", str(dump_bin),
            ]
            t0 = time.perf_counter()
            rc, out, err = run_tracked_cmd(cmd, cwd=PROJ_ROOT, timeout_s=180.0)
            wall_s = time.perf_counter() - t0
            if rc != 0:
                raise RuntimeError(f"RefSeededReplayRunner failed (rc={rc}):\n{out}\n{err}")
    else:
        _update_activity_op(op_id, "Loading cached Equalize replay...")

    _update_activity_op(op_id, "Building display bundle...")
    eq_tb = _read_live_pose_bin_timebase(dump_bin)
    eq_f = eq_tb["frame_idx"]
    eq_t = eq_tb["t_s"]
    if len(eq_f) == 0:
        raise RuntimeError("RefSeededReplayRunner produced 0 frames")

    eq_status_json = eq_tb.get("status_json") or _read_status_json(dump_bin)
    eq_server_ver, eq_bg_ref_enabled, eq_bg_ref_obj = _extract_status_fields(eq_status_json)

    t0_err = wrap_deg(eq_tb["applied_yaw_deg_0"] - ref_yaw_all[int(eq_f[0])])
    max_init_err_deg = float(np.max(np.abs(t0_err)))

    # Clone original arrays and patch ONLY online arrays over [eq_t_start .. eq_t_end]
    patched: dict[str, np.ndarray] = {k: np.array(v, copy=True) for k, v in base_entry["arrays"].items()}
    ref_yaw_eq = np.array(base_entry["ref_yaw_sub"], copy=True)
    t_sub = patched["t_s"].astype(np.float64)
    eq_t0 = float(eq_t[0])
    eq_t1 = float(eq_t[-1])

    mask = (t_sub >= eq_t0 - 1e-4) & (t_sub <= eq_t1 + 1e-4)
    patch_indices = np.where(mask)[0]
    if len(patch_indices) > 0:
        # Map each viewer sample timestamp to nearest frame in eq_live
        pos = np.searchsorted(eq_t, t_sub[patch_indices], side="left")
        pos = np.clip(pos, 0, len(eq_t) - 1)
        prev_pos = np.maximum(pos - 1, 0)
        choose_prev = np.abs(eq_t[prev_pos] - t_sub[patch_indices]) < np.abs(eq_t[pos] - t_sub[patch_indices])
        eq_idx = np.where(choose_prev, prev_pos, pos)

        # Ensure first patched point reflects exact seeded start if within half a sample step
        step_est = float(np.median(np.diff(t_sub))) if len(t_sub) > 1 else (1.0 / DEFAULT_MAX_HZ)
        if abs(t_sub[patch_indices[0]] - eq_t0) <= 0.6 * step_est:
            eq_idx[0] = 0

        ref_yaw_patch = ref_yaw_all[np.clip(eq_f[eq_idx], 0, len(ref_yaw_all) - 1)]
        ref_yaw_eq[patch_indices] = ref_yaw_patch.astype(ref_yaw_eq.dtype, copy=False)
        ref_bones_patch = patched["ref_bones"][patch_indices]
        eq_sub, eq_grid_live, eq_grid_dict = _load_live_pose_bin_for_viewer_online(
            dump_bin,
            eq_idx,
            t_s_full=eq_t,
            slimebin_path=slimebin_path,
        )
        on_patch = _extract_online_arrays_at_indices(
            eq_sub,
            ref_yaw_patch,
            ref_bones_patch,
            np.arange(len(eq_idx), dtype=np.int64),
            slimebin_path=slimebin_path,
            stand_hmd_y=float(base_entry["meta"].get("stand_hmd_y", 1.70)),
            mode_6t=bool(base_entry["meta"].get("mode_6t", False)),
            pcb_quats=patched["pcb_quats"][patch_indices],
            seeded_straps=True,
            grid_live_data=(eq_grid_live, eq_grid_dict),
            orig_live_idx=eq_idx,
        )
        for k, arr in on_patch.items():
            patched[k][patch_indices] = arr

    blob, manifest = _pack_binary_bundle(patched)
    slot_present = list(base_entry["meta"].get("slot_present") or [True] * 9)
    eq_shark_summary = _compute_drift_summary(patched["signed_err_deg"], slot_present, patch_indices)
    eq_info = {
        "f_start": int(f_start),
        "f_end": int(seed["f_end"]),
        "t_start_s": round(eq_t0, 3),
        "t_end_s": round(eq_t1, 3),
        "duration_s": round(float(eq_t1 - eq_t0), 3),
        "start_label": start_label,
        "max_init_err_deg": round(max_init_err_deg, 5),
        "raw_mount_override": bool(seed.get("use_raw_mount_override", False)),
        "raw_mount_diff_deg": float(seed.get("raw_mount_diff_deg", 0.0)),
        "replay_wall_s": round(wall_s, 3),
        "cached_reuse": bool(can_reuse),
        "n_eq_frames": int(len(eq_f)),
        "patched_samples": int(len(patch_indices)),
        "server_version": eq_server_ver,
        "engine": eng,
        "bg_ref_enabled": bool(eq_bg_ref_enabled),
        "background_reference": eq_bg_ref_obj,
    }
    meta = dict(base_entry["meta"])
    meta["mode"] = "equalized"
    meta["engine"] = eng
    meta["eq_info"] = eq_info
    meta["server_version"] = eq_server_ver
    meta["bg_ref_enabled"] = bool(eq_bg_ref_enabled)
    meta["background_reference"] = eq_bg_ref_obj

    eng_pfx = "py_" if eng == "python" else ""
    session_key = f"eq_{eng_pfx}{cache_key}_{f_start}_{int(round(clamped_dur))}_{uuid.uuid4().hex[:6]}"
    _attach_ref_inspector_manifest(manifest, ref_path)
    entry = {
        "session_key": session_key,
        "rec": norm_rec,
        "max_hz": float(max_hz),
        "mode": "equalized",
        "meta": meta,
        "arrays": patched,
        "ref_f_idx": base_entry["ref_f_idx"],
        "ref_yaw_sub": ref_yaw_eq,
        "ref_path": ref_path,
        "ref_inspector_cache": base_entry.get("ref_inspector_cache"),
        "ref_inspector_cache_sig": base_entry.get("ref_inspector_cache_sig"),
        "blob": blob,
        "manifest": manifest,
        "eq_info": eq_info,
        "shark_summary": eq_shark_summary,
    }
    _put_session(session_key, entry)
    return entry


def _nearest_live_indices(live_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(live_t, target_t, side="left")
    pos = np.clip(pos, 0, max(0, len(live_t) - 1))
    prev_pos = np.maximum(pos - 1, 0)
    choose_prev = np.abs(live_t[prev_pos] - target_t) < np.abs(live_t[pos] - target_t)
    return np.where(choose_prev, prev_pos, pos)


def _extract_stock_arrays_at_indices(
    live: dict[str, Any],
    ref_yaw_at_samples: np.ndarray | None,
    ref_bones_at_samples: np.ndarray | None,
    live_idx: np.ndarray,
    pcb_quats: np.ndarray,
) -> dict[str, np.ndarray]:
    n = len(live_idx)
    app_yaw = live["applied_yaw_deg"][live_idx]
    if ref_yaw_at_samples is not None:
        signed_err = wrap_deg(app_yaw - ref_yaw_at_samples).astype(np.float32)
    else:
        signed_err = app_yaw.astype(np.float32)

    stock_bones = np.concatenate(
        [live["head_pos"][live_idx], live["tail_pos"][live_idx]],
        axis=2,
    ).astype(np.float32)

    stock_quats = live["quat_xyzw"][live_idx].astype(np.float32)
    q_nrm = np.linalg.norm(stock_quats, axis=-1, keepdims=True)
    bad_q = (~np.isfinite(q_nrm[..., 0])) | (q_nrm[..., 0] < 1e-6)
    stock_quats = np.where(
        bad_q[..., None],
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        stock_quats / np.maximum(q_nrm, 1e-6),
    )

    stock_imu_pos = _tracker_puck_positions(stock_bones, stock_quats, pcb_quats, None, None)

    if ref_bones_at_samples is not None:
        stock_knee_metrics = _compute_knee_metrics(ref_bones_at_samples, stock_bones)
    else:
        stock_knee_metrics = np.zeros((n, 3), dtype=np.float32)

    return {
        "stock_signed_err_deg": signed_err,
        "stock_bones": stock_bones,
        "stock_quats": stock_quats,
        "stock_imu_pos": stock_imu_pos,
        "stock_knee_metrics": stock_knee_metrics,
    }


def _compute_drift_summary(
    err_deg: np.ndarray,
    slot_present: list[bool],
    idx_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    sub = err_deg[idx_mask] if (idx_mask is not None and len(idx_mask) > 0) else err_deg
    if sub.size == 0:
        return {"overall": {"mean_abs_deg": 0.0, "p95_abs_deg": 0.0, "max_abs_deg": 0.0}, "per_tracker": []}
    abs_err = np.abs(sub.astype(np.float64))
    per_tracker: list[dict[str, Any]] = []
    active_cols: list[int] = []
    for k in range(9):
        present = bool(slot_present[k]) if k < len(slot_present) else True
        col = abs_err[:, k]
        col = col[np.isfinite(col)]
        if present and col.size > 0:
            if k < 7:
                active_cols.append(k)
            per_tracker.append({
                "slot": k,
                "name": SLOT_NAMES[k],
                "present": True,
                "mean_abs_deg": round(float(np.mean(col)), 3),
                "p95_abs_deg": round(float(np.percentile(col, 95)), 3),
                "max_abs_deg": round(float(np.max(col)), 3),
            })
        else:
            per_tracker.append({
                "slot": k,
                "name": SLOT_NAMES[k],
                "present": False,
                "mean_abs_deg": None,
                "p95_abs_deg": None,
                "max_abs_deg": None,
            })
    if active_cols:
        ov = abs_err[:, active_cols].ravel()
        ov = ov[np.isfinite(ov)]
    else:
        ov = abs_err.ravel()
        ov = ov[np.isfinite(ov)]
    overall = {
        "mean_abs_deg": round(float(np.mean(ov)), 3) if ov.size > 0 else 0.0,
        "p95_abs_deg": round(float(np.percentile(ov, 95)), 3) if ov.size > 0 else 0.0,
        "max_abs_deg": round(float(np.max(ov)), 3) if ov.size > 0 else 0.0,
    }
    return {"overall": overall, "per_tracker": per_tracker}


def run_stock_overlay_for_recording(
    rec: str,
    mode: str = "original",
    t_start: float = 0.0,
    duration_s: float = 300.0,
    max_hz: float = DEFAULT_MAX_HZ,
    ref_variant: str = "",
    no_leg_tweaks: bool = False,
    engine: str | None = None,
    session_key: str | None = None,
) -> dict[str, Any]:
    """Compute or reuse cached Stock (SHARK OFF) overlay aligned to the active viewer grid."""
    eng = _normalize_engine(engine)
    norm_mode = "equalized" if str(mode).strip().lower() == "equalized" else "original"
    info = _resolve_recording(rec)
    norm_rec = info["rec"]
    cache_key = info["cache_key"]
    slimebin_path: Path = info["slimebin_path"]
    ref_path = _find_ref_path(info["source"], info["stem"], slimebin_path, ref_variant)

    op_id = _begin_activity_op(
        "stock_overlay",
        norm_rec,
        "python",
        "Computing Stock (SHARK OFF)...",
        mode=norm_mode,
        no_leg_tweaks=bool(no_leg_tweaks),
    )
    try:
        base_entry = _get_session(session_key) if session_key else None
        if base_entry is None or base_entry.get("rec") != norm_rec or base_entry.get("mode") == "equalized":
            base_entry = _build_or_load_original_bundle(norm_rec, max_hz, engine=eng, ref_variant=ref_variant)

        base_arrays = base_entry["arrays"]
        base_meta = base_entry["meta"]
        t_sub = base_arrays["t_s"].astype(np.float64)
        n_sub = int(len(t_sub))
        has_ref = bool(base_meta.get("has_ref", ref_path is not None)) and (ref_path is not None) and ref_path.is_file()
        ref_yaw_sub = base_entry.get("ref_yaw_sub") if has_ref else None
        ref_bones_sub = base_arrays.get("ref_bones") if has_ref else None
        pcb_quats = base_arrays["pcb_quats"]
        slot_present = list(base_meta.get("slot_present") or [True] * 9)
        mode_6t = bool(base_meta.get("mode_6t", False))
        layout = 6 if mode_6t else 9

        wall_s = 0.0
        cached_reuse = False
        eq_meta: dict[str, Any] | None = None
        summary_mask: np.ndarray | None = None

        if norm_mode == "equalized":
            if not has_ref or ref_path is None:
                raise ValueError(f"Equalized Stock requires a cached Offline Reference for {norm_rec}.")

            _update_activity_op(op_id, "Extracting Ref seed for Stock...")
            seed_bundle = _load_or_extract_ref_seed(ref_path, t_start, duration_s)
            clamped_dur = float(seed_bundle["clamped_dur"])
            f_start = int(seed_bundle["f_start"])
            start_label = str(seed_bundle["start_label"])
            seed = seed_bundle["seed"]
            ref_yaw_all = seed_bundle["ref_yaw_all"]
            seed_hash = str(seed_bundle["seed_hash"])
            rf_size = int(seed_bundle["rf_size"])
            rf_mtime_ns = int(seed_bundle["rf_mtime_ns"])

            EQUALIZE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            py_mt = _min_python_stock_replay_mtime_ns()
            min_eq_mtime_ns = max(py_mt, rf_mtime_ns)
            lt_tag = "_nolt" if no_leg_tweaks else ""
            eq_sig = (
                f"v{BUNDLE_SCHEMA_VERSION}:eqv{EQUALIZE_SCHEMA_VERSION}:stock:nolt={int(bool(no_leg_tweaks))}:"
                f"{cache_key}:{f_start}:{int(round(clamped_dur))}:py:{py_mt}:"
                f"{rf_size}:{rf_mtime_ns}:{seed_hash}"
            )
            eq_hash = hashlib.sha256(eq_sig.encode("ascii")).hexdigest()[:10]
            tag = f"{cache_key}_py_stock{lt_tag}_f{f_start}_dur{int(round(clamped_dur))}s_{eq_hash}"
            dump_bin = EQUALIZE_CACHE_DIR / f"{tag}.live_pose.bin"
            dump_status = Path(str(dump_bin) + ".status.json")

            can_reuse = False
            if dump_bin.is_file() and dump_status.is_file():
                try:
                    db_st = dump_bin.stat()
                    ds_st = dump_status.stat()
                    if (
                        db_st.st_size > 32
                        and db_st.st_mtime_ns >= min_eq_mtime_ns
                        and ds_st.st_mtime_ns >= min_eq_mtime_ns
                    ):
                        st_obj = _read_status_json(dump_bin)
                        if isinstance(st_obj, dict) and st_obj.get("shark_enabled") is False:
                            can_reuse = True
                except OSError:
                    can_reuse = False

            if not can_reuse:
                if dump_status.is_file():
                    try:
                        dump_status.unlink()
                    except OSError:
                        pass
                t0 = time.perf_counter()
                with _NumbaCompileGuard(
                    on_waiting=lambda: _update_activity_op(op_id, "Waiting for Numba compilation..."),
                    on_compiling=lambda: _update_activity_op(
                        op_id,
                        "Compiling Python Numba kernels (one-time after code update)...",
                    ),
                    on_warm=lambda: _update_activity_op(op_id, "Computing Stock (SHARK OFF) Equalize..."),
                ) as guard:
                    _run_python_equalize_inprocess(
                        slimebin_path, seed, dump_bin, dump_status,
                        shark_enabled=False, no_leg_tweaks=bool(no_leg_tweaks),
                    )
                    guard.mark_warm()
                wall_s = time.perf_counter() - t0
            else:
                cached_reuse = True
                _update_activity_op(op_id, "Loading cached Stock (SHARK OFF)...")

            eq_tb = _read_live_pose_bin_timebase(dump_bin)
            eq_f = eq_tb["frame_idx"]
            eq_t = eq_tb["t_s"]
            if len(eq_f) == 0:
                raise RuntimeError("Stock Equalize replay produced 0 frames")

            t0_err = wrap_deg(eq_tb["applied_yaw_deg_0"] - ref_yaw_all[int(eq_f[0])])
            max_init_err_deg = float(np.max(np.abs(t0_err)))

            # Initialize baseline outside [eq_t0..eq_t1]: use cached full Stock if present, else exact raw drift + on_bones
            cached_full = _find_stock_full_pose_path(cache_key, no_leg_tweaks=bool(no_leg_tweaks))
            if cached_full is not None:
                full_tb = _read_live_pose_bin_timebase(cached_full)
                full_idx = _nearest_live_indices(full_tb["t_s"], t_sub)
                full_sub = load_live_pose_bin_subsampled(
                    cached_full, full_idx, fields=_STOCK_LIVE_FIELDS,
                )
                stock_arrays = _extract_stock_arrays_at_indices(
                    full_sub, ref_yaw_sub, ref_bones_sub, np.arange(len(full_idx), dtype=np.int64), pcb_quats,
                )
            else:
                raw_err = wrap_deg(-ref_yaw_sub).astype(np.float32) if ref_yaw_sub is not None else np.zeros((n_sub, 9), dtype=np.float32)
                stock_arrays = {
                    "stock_signed_err_deg": raw_err,
                    "stock_bones": np.array(base_arrays["on_bones"], copy=True),
                    "stock_quats": np.array(base_arrays["on_quats"], copy=True),
                    "stock_imu_pos": np.array(base_arrays["on_imu_pos"], copy=True),
                    "stock_knee_metrics": np.array(base_arrays["knee_metrics"], copy=True),
                }

            eq_t0 = float(eq_t[0])
            eq_t1 = float(eq_t[-1])
            mask = (t_sub >= eq_t0 - 1e-4) & (t_sub <= eq_t1 + 1e-4)
            patch_indices = np.where(mask)[0]
            summary_mask = patch_indices
            if len(patch_indices) > 0:
                eq_idx = _nearest_live_indices(eq_t, t_sub[patch_indices])
                step_est = float(np.median(np.diff(t_sub))) if len(t_sub) > 1 else (1.0 / DEFAULT_MAX_HZ)
                if abs(t_sub[patch_indices[0]] - eq_t0) <= 0.6 * step_est:
                    eq_idx[0] = 0
                ref_yaw_patch = ref_yaw_all[np.clip(eq_f[eq_idx], 0, len(ref_yaw_all) - 1)]
                ref_bones_patch = ref_bones_sub[patch_indices] if ref_bones_sub is not None else None
                eq_sub = load_live_pose_bin_subsampled(
                    dump_bin, eq_idx, fields=_STOCK_LIVE_FIELDS,
                )
                st_patch = _extract_stock_arrays_at_indices(
                    eq_sub, ref_yaw_patch, ref_bones_patch, np.arange(len(eq_idx), dtype=np.int64), pcb_quats[patch_indices],
                )
                for k, arr in st_patch.items():
                    stock_arrays[k][patch_indices] = arr

            eq_meta = {
                "f_start": int(f_start),
                "f_end": int(seed["f_end"]),
                "t_start_s": round(eq_t0, 3),
                "t_end_s": round(eq_t1, 3),
                "duration_s": round(float(eq_t1 - eq_t0), 3),
                "start_label": start_label,
                "max_init_err_deg": round(max_init_err_deg, 5),
                "patched_samples": int(len(patch_indices)),
            }
        else:
            stock_path = _find_stock_full_pose_path(cache_key, no_leg_tweaks=bool(no_leg_tweaks))
            if stock_path is None:
                VIEWER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                stock_path = _stock_full_dump_path(cache_key, no_leg_tweaks=bool(no_leg_tweaks))
                stale_status = Path(str(stock_path) + ".status.json")
                if stale_status.is_file():
                    try:
                        stale_status.unlink()
                    except OSError:
                        pass
                t0 = time.perf_counter()
                with _NumbaCompileGuard(
                    on_waiting=lambda: _update_activity_op(op_id, "Waiting for Numba compilation..."),
                    on_compiling=lambda: _update_activity_op(
                        op_id,
                        "Compiling Python Numba kernels (one-time after code update)...",
                    ),
                    on_warm=lambda: _update_activity_op(op_id, "Computing Stock (SHARK OFF)..."),
                ) as guard:
                    _run_python_etalon_inprocess(
                        slimebin_path, stock_path, layout=layout,
                        shark_enabled=False, no_leg_tweaks=bool(no_leg_tweaks),
                    )
                    guard.mark_warm()
                wall_s = time.perf_counter() - t0
            else:
                cached_reuse = True
                _update_activity_op(op_id, "Loading cached Stock (SHARK OFF)...")

            stock_tb = _read_live_pose_bin_timebase(stock_path)
            if int(stock_tb["n_frames"]) == 0:
                raise RuntimeError("Stock full replay produced 0 frames")
            st_idx = _nearest_live_indices(stock_tb["t_s"], t_sub)
            stock_sub = load_live_pose_bin_subsampled(
                stock_path, st_idx, fields=_STOCK_LIVE_FIELDS,
            )
            stock_arrays = _extract_stock_arrays_at_indices(
                stock_sub, ref_yaw_sub, ref_bones_sub, np.arange(len(st_idx), dtype=np.int64), pcb_quats,
            )

        blob, manifest = _pack_binary_bundle(stock_arrays, order=STOCK_BINARY_ARRAY_ORDER)
        stock_summary = _compute_drift_summary(stock_arrays["stock_signed_err_deg"], slot_present, summary_mask)
        shark_summary = _compute_drift_summary(base_arrays["signed_err_deg"], slot_present, summary_mask)

        stock_key = f"stock_{cache_key}_{norm_mode}_{uuid.uuid4().hex[:8]}"
        entry = {
            "stock_key": stock_key,
            "rec": norm_rec,
            "mode": norm_mode,
            "no_leg_tweaks": bool(no_leg_tweaks),
            "n_samples": n_sub,
            "blob": blob,
            "manifest": manifest,
            "summary": stock_summary,
            "shark_summary": shark_summary,
            "eq_info": eq_meta,
            "replay_wall_s": round(wall_s, 3),
            "cached_reuse": bool(cached_reuse),
        }
        _put_stock_session(stock_key, entry)
        return entry
    finally:
        _end_activity_op(op_id)


def _get_session_tau_inputs(entry: dict[str, Any]) -> dict[str, Any]:
    """Extract and cache (t_s, applied_yaw_deg, ref_yaw_deg, snap_mask, summary_mask) in RAM per session."""
    cached = entry.get("tau_inputs_cache")
    if isinstance(cached, dict):
        return cached

    arrays = entry["arrays"]
    meta = entry["meta"]
    t_s = np.asarray(arrays["t_s"], dtype=np.float64)
    n = int(len(t_s))
    signed_err = np.asarray(arrays["signed_err_deg"], dtype=np.float64)
    ref_yaw_raw = entry.get("ref_yaw_sub")
    if ref_yaw_raw is not None and len(ref_yaw_raw) == n:
        ref_yaw = np.asarray(ref_yaw_raw, dtype=np.float64)
    else:
        ref_yaw = np.zeros((n, 9), dtype=np.float64)
    # applied_yaw_deg = wrap(ref_yaw + signed_err) is exact mod 360 for original, equalized, and live_only sessions
    applied_yaw = wrap_deg(ref_yaw + signed_err)

    snap_mask = np.zeros(n, dtype=bool)
    if n > 0:
        snap_mask[0] = True
    if n > 1:
        dt = np.diff(t_s)
        snap_mask[1:] |= (dt > 1.0)
        resets = meta.get("resets") or []
        if resets:
            ref_f_idx = entry.get("ref_f_idx")
            r_frames = sorted(int(r["frame"]) for r in resets if isinstance(r, dict) and "frame" in r)
            if r_frames and ref_f_idx is not None and len(ref_f_idx) == n:
                rc_step = np.searchsorted(
                    np.asarray(r_frames, dtype=np.int64),
                    np.asarray(ref_f_idx, dtype=np.int64),
                    side="right",
                )
                snap_mask[1:] |= (rc_step[1:] != rc_step[:-1])
            else:
                r_times = sorted(float(r["t_s"]) for r in resets if isinstance(r, dict) and "t_s" in r)
                if r_times:
                    rc_step = np.searchsorted(np.asarray(r_times, dtype=np.float64), t_s, side="right")
                    snap_mask[1:] |= (rc_step[1:] != rc_step[:-1])

    summary_mask: np.ndarray | None = None
    eq_info = entry.get("eq_info") or meta.get("eq_info")
    if entry.get("mode") == "equalized" and isinstance(eq_info, dict):
        eq_t0 = float(eq_info.get("t_start_s", 0.0))
        eq_t1 = float(eq_info.get("t_end_s", 0.0))
        eq_idx = np.where((t_s >= eq_t0 - 1e-4) & (t_s <= eq_t1 + 1e-4))[0]
        if len(eq_idx) > 0:
            snap_mask[int(eq_idx[0])] = True
            if int(eq_idx[-1]) + 1 < n:
                snap_mask[int(eq_idx[-1]) + 1] = True
            summary_mask = eq_idx

    slot_present = list(meta.get("slot_present") or [True] * 9)
    shark_summary = _compute_tau_summary(signed_err, t_s, snap_mask, slot_present, summary_mask)

    payload = {
        "t_s": t_s,
        "applied_yaw": applied_yaw,
        "ref_yaw": ref_yaw,
        "snap_mask": snap_mask,
        "summary_mask": summary_mask,
        "slot_present": slot_present,
        "shark_summary": shark_summary,
    }
    entry["tau_inputs_cache"] = payload
    return payload


def _apply_causal_circular_ema(
    t_s: np.ndarray,
    applied_yaw: np.ndarray,
    snap_mask: np.ndarray,
    tau_s: float,
) -> np.ndarray:
    """Exact Step 3 causal, circular, reset-safe first-order EMA on (N, 9) yaw angles (deg).

    At i == 0, snap_mask[i], or dt > 1.0 s: snap out = wrap_deg(applied[i]).
    Otherwise: alpha = 1 - exp(-dt / tau_s),
               out = wrap_deg(out + alpha * wrap_deg(applied[i] - out)).
    """
    n, c_dim = applied_yaw.shape
    if n == 0:
        return np.empty((0, c_dim), dtype=np.float64)

    is_snap = np.asarray(snap_mask, dtype=bool).copy()
    is_snap[0] = True
    if n > 1:
        dt_all = np.diff(t_s)
        is_snap[1:] |= (dt_all > 1.0)

    seg_starts = np.where(is_snap)[0]
    seg_ends = np.append(seg_starts[1:], n)
    out = np.empty((n, c_dim), dtype=np.float64)
    # Keep exp(dt_block / tau_s) <= exp(10) ~ 22026 for full float64 precision
    max_block_dt = min(10.0 * float(tau_s), 1e6)

    for s0, s1 in zip(seg_starts, seg_ends):
        m = int(s1 - s0)
        seg_app = applied_yaw[s0:s1]
        if m == 1:
            out[s0] = ((seg_app[0] + 180.0) % 360.0) - 180.0
            continue

        seg_t = t_s[s0:s1]
        seg_dt = np.maximum(np.diff(seg_t), 0.0)
        finite_cols = np.all(np.isfinite(seg_app), axis=0)

        # Fast exact vectorized path on unwrapped angle (verified per column below)
        safe_app = np.where(np.isfinite(seg_app), seg_app, 0.0)
        d_step = ((np.diff(safe_app, axis=0) + 180.0) % 360.0) - 180.0
        u = np.empty_like(safe_app)
        u[0] = ((safe_app[0] + 180.0) % 360.0) - 180.0
        u[1:] = u[0] + np.cumsum(d_step, axis=0)

        y = np.empty_like(u)
        y[0] = u[0]
        cum_dt = np.empty(m, dtype=np.float64)
        cum_dt[0] = 0.0
        cum_dt[1:] = np.cumsum(seg_dt)

        b0 = 0
        while b0 < m - 1:
            t_lim = cum_dt[b0] + max_block_dt
            b1 = int(np.searchsorted(cum_dt, t_lim, side="right")) - 1
            if b1 <= b0:
                b1 = b0 + 1
            if b1 > m - 1:
                b1 = m - 1
            rel_t = cum_dt[b0 : b1 + 1] - cum_dt[b0]
            exp_t = np.exp(rel_t / float(tau_s))
            d_exp = np.diff(exp_t)
            weighted = y[b0] + np.cumsum(d_exp[:, None] * u[b0 + 1 : b1 + 1], axis=0)
            y[b0 + 1 : b1 + 1] = weighted / exp_t[1:, None]
            b0 = b1

        # Exact circular recurrence equals linear unwrapped recurrence iff |u[k] - y[k-1]| < 180 for all k >= 1
        diff_prev = u[1:] - y[:-1]
        bad_cols = (~finite_cols) | np.any((diff_prev >= 179.999) | (diff_prev <= -179.999), axis=0)
        if np.any(bad_cols):
            al = (1.0 - np.exp(-seg_dt / float(tau_s))).tolist()
            for col_idx in np.where(bad_cols)[0]:
                col = seg_app[:, col_idx].tolist()
                res = [0.0] * m
                cur = col[0]
                if math.isfinite(cur):
                    cur = ((cur + 180.0) % 360.0) - 180.0
                res[0] = cur
                for i in range(1, m):
                    v = col[i]
                    if not math.isfinite(v):
                        res[i] = cur
                        continue
                    if not math.isfinite(cur):
                        cur = ((v + 180.0) % 360.0) - 180.0
                        res[i] = cur
                        continue
                    d = v - cur
                    if d >= 180.0 or d < -180.0:
                        d = (d + 180.0) % 360.0 - 180.0
                    cur += al[i - 1] * d
                    if cur >= 180.0 or cur < -180.0:
                        cur = (cur + 180.0) % 360.0 - 180.0
                    res[i] = cur
                y[:, col_idx] = res

        out[s0:s1] = np.where(np.isfinite(y), ((y + 180.0) % 360.0) - 180.0, y)
    return out


def _compute_tau_summary(
    err_deg: np.ndarray,
    t_s: np.ndarray,
    snap_mask: np.ndarray,
    slot_present: list[bool],
    idx_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute drift summary (mean/p95/max abs deg) plus reset-safe wander_deg_per_min."""
    summary = _compute_drift_summary(err_deg, slot_present, idx_mask)
    if idx_mask is not None and len(idx_mask) > 0:
        sub_err = np.asarray(err_deg[idx_mask], dtype=np.float64)
        sub_t = np.asarray(t_s[idx_mask], dtype=np.float64)
        sub_snap = np.asarray(snap_mask[idx_mask], dtype=bool)
    else:
        sub_err = np.asarray(err_deg, dtype=np.float64)
        sub_t = np.asarray(t_s, dtype=np.float64)
        sub_snap = np.asarray(snap_mask, dtype=bool)

    per_wander: list[float | None] = [None] * 9
    active_wanders: list[float] = []
    if len(sub_t) > 1:
        dt = np.diff(sub_t)
        valid_step = (~sub_snap[1:]) & (dt > 0.0) & (dt <= 1.0)
        total_min = float(np.sum(dt[valid_step])) / 60.0
        if total_min > 1e-6 and np.any(valid_step):
            d_err = np.abs(wrap_deg(sub_err[1:] - sub_err[:-1]))
            d_valid = d_err[valid_step]
            for k in range(9):
                present = bool(slot_present[k]) if k < len(slot_present) else True
                if not present:
                    continue
                col = d_valid[:, k]
                fin = col[np.isfinite(col)]
                if fin.size > 0:
                    w_val = float(np.sum(fin)) / total_min
                    per_wander[k] = round(w_val, 3)
                    if k < 7:
                        active_wanders.append(w_val)
        else:
            for k in range(9):
                present = bool(slot_present[k]) if k < len(slot_present) else True
                if present:
                    per_wander[k] = 0.0
                    if k < 7:
                        active_wanders.append(0.0)
    else:
        for k in range(9):
            present = bool(slot_present[k]) if k < len(slot_present) else True
            if present:
                per_wander[k] = 0.0
                if k < 7:
                    active_wanders.append(0.0)

    for item in summary.get("per_tracker", []):
        k = int(item.get("slot", -1))
        if 0 <= k < 9:
            item["wander_deg_per_min"] = per_wander[k]
    if active_wanders:
        ov_wander = float(np.mean(active_wanders))
    else:
        vals = [w for w in per_wander if w is not None]
        ov_wander = float(np.mean(vals)) if vals else 0.0
    summary["overall"]["wander_deg_per_min"] = round(ov_wander, 3)
    return summary


def run_tau_preview_for_session(session_key: str, tau_s: float) -> dict[str, Any]:
    """Compute (or hit RAM cache for) Step 3 causal circular EMA preview for an active session."""
    entry = _get_session(session_key)
    if entry is None:
        raise KeyError(f"Unknown session_key: {session_key}")
    if not math.isfinite(tau_s) or tau_s <= 0.0 or tau_s > 3600.0:
        raise ValueError(f"Invalid tau_s: {tau_s} (expected 0 < tau_s <= 3600)")

    tau_norm = round(float(tau_s), 3)
    tau_key = f"tau_{session_key}_{tau_norm:.3f}"
    cached = _get_tau_session(tau_key)
    if cached is not None:
        return {**cached, "cached": True, "compute_ms": 0.0}

    t0 = time.perf_counter()
    inp = _get_session_tau_inputs(entry)
    t_s = inp["t_s"]
    applied_yaw = inp["applied_yaw"]
    ref_yaw = inp["ref_yaw"]
    snap_mask = inp["snap_mask"]
    summary_mask = inp["summary_mask"]
    slot_present = inp["slot_present"]
    shark_summary = inp["shark_summary"]

    ema_yaw = _apply_causal_circular_ema(t_s, applied_yaw, snap_mask, tau_norm)
    tau_signed_err = wrap_deg(ema_yaw - ref_yaw).astype(np.float32)
    tau_summary = _compute_tau_summary(tau_signed_err, t_s, snap_mask, slot_present, summary_mask)

    blob, manifest = _pack_binary_bundle(
        {"tau_signed_err_deg": tau_signed_err},
        order=TAU_BINARY_ARRAY_ORDER,
    )
    compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    tau_entry = {
        "tau_key": tau_key,
        "session_key": session_key,
        "rec": entry.get("rec", ""),
        "mode": entry.get("mode", "original"),
        "tau_s": tau_norm,
        "n_samples": int(len(t_s)),
        "blob": blob,
        "manifest": manifest,
        "shark_summary": shark_summary,
        "tau_summary": tau_summary,
        "compute_ms": compute_ms,
        "cached": False,
    }
    _put_tau_session(tau_key, tau_entry)
    return tau_entry


# ---------------------------------------------------------------------------
# Vendor Static Assets & Optional Local Avatar Helpers (Zero to_delete/ Hard Deps)
# ---------------------------------------------------------------------------
_VENDOR_MIME_MAP: dict[str, str] = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".wasm": "application/wasm",
    ".txt": "text/plain; charset=utf-8",
    "": "text/plain; charset=utf-8",
}


def _resolve_vendor_file(subpath: str) -> Path | None:
    if not subpath or "\x00" in subpath or "\\" in subpath or subpath.startswith("/"):
        return None
    parts = [p for p in subpath.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return None
    try:
        vendor_root = VENDOR_DIR.resolve(strict=True)
        candidate = (vendor_root.joinpath(*parts)).resolve(strict=True)
        candidate.relative_to(vendor_root)
    except Exception:
        return None
    if not candidate.is_file():
        return None
    return candidate


def _get_avatar_info() -> dict[str, Any]:
    eye_h = 1.19295
    head_h = 1.13574
    min_y = -0.00028
    if AVATAR_INFO_PATH.is_file():
        try:
            info = json.loads(AVATAR_INFO_PATH.read_text(encoding="utf-8"))
            sh = info.get("standing_height_m", {}) if isinstance(info, dict) else {}
            if isinstance(sh, dict):
                if sh.get("feet_to_eye") is not None:
                    eye_h = float(sh["feet_to_eye"])
                if sh.get("feet_to_head_bone") is not None:
                    head_h = float(sh["feet_to_head_bone"])
                if sh.get("min_y") is not None:
                    min_y = float(sh["min_y"])
        except Exception:
            pass

    if not AVATAR_GLB_PATH.is_file():
        return {
            "available": False,
            "filename": AVATAR_GLB_PATH.name,
            "size_bytes": 0,
            "eye_height_m": round(eye_h, 5),
            "head_bone_height_m": round(head_h, 5),
            "min_y_m": round(min_y, 5),
            "url": None,
        }

    size_bytes = int(AVATAR_GLB_PATH.stat().st_size)
    return {
        "available": True,
        "filename": AVATAR_GLB_PATH.name,
        "size_bytes": size_bytes,
        "eye_height_m": round(eye_h, 5),
        "head_bone_height_m": round(head_h, 5),
        "min_y_m": round(min_y, 5),
        "url": "/api/avatar.glb",
    }


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------
class ViewerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    _headers_sent: bool = False

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console clean (quiet heartbeat polling)
        if args and isinstance(args[0], str) and "/api/heartbeat" in args[0]:
            return
        return

    def _drain_request_body(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = 0
        if length > 0:
            try:
                self.rfile.read(length)
            except OSError:
                self.close_connection = True

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        cache_control: str = "no-store",
    ) -> None:
        self._headers_sent = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            view = memoryview(body)
            total = len(view)
            off = 0
            while off < total:
                end = min(total, off + _SEND_CHUNK_BYTES)
                self.wfile.write(view[off:end])
                off = end
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            self.close_connection = True

    def _send_json(self, status: int, obj: Any) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def do_GET(self) -> None:
        self._headers_sent = False
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        touch_hb = path not in ("/api/health", "/api/activity", "/favicon.ico")
        _begin_http_request(touch_hb=touch_hb)

        try:
            if path in ("/", "/index.html"):
                if not VIEWER_HTML_PATH.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "shark_replay_viewer.html not found"})
                    return
                html = VIEWER_HTML_PATH.read_bytes()
                self._send_bytes(HTTPStatus.OK, html, "text/html; charset=utf-8")
                return

            if path == "/favicon.ico":
                self._headers_sent = True
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return

            if path.startswith("/vendor/"):
                subpath = urllib.parse.unquote(path[len("/vendor/"):])
                fpath = _resolve_vendor_file(subpath)
                if fpath is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Vendor asset not found: {subpath}"})
                    return
                ctype = _VENDOR_MIME_MAP.get(fpath.suffix.lower(), "application/octet-stream")
                self._send_bytes(HTTPStatus.OK, fpath.read_bytes(), ctype, cache_control="public, max-age=3600")
                return

            if path == "/api/avatar_info":
                self._send_json(HTTPStatus.OK, _get_avatar_info())
                return

            if path == "/api/avatar.glb":
                if not AVATAR_GLB_PATH.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Avatar GLB not available"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    AVATAR_GLB_PATH.read_bytes(),
                    "model/gltf-binary",
                    cache_control="max-age=60",
                )
                return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "pid": os.getpid()})
                return

            if path == "/api/activity":
                self._send_json(HTTPStatus.OK, _get_activity_snapshot())
                return

            if path == "/api/recordings":
                req_engine = _normalize_engine(qs.get("engine", [None])[0])
                tag_index = _load_recording_tags_index()
                all_recs, all_sources = list_recordings_grouped(engine=req_engine)
                tag_catalog, tag_counts = _build_tag_catalog_and_counts(
                    all_recs,
                    all_sources,
                    tag_index=tag_index,
                )

                raw_sources = qs.get("source", [])
                req_sources = {
                    tok.strip()
                    for val in raw_sources
                    for tok in str(val).split(",")
                    if tok.strip() and tok.strip().lower() != "all"
                }
                raw_tags = qs.get("tag", [])
                req_tags = [
                    tok.strip()
                    for val in raw_tags
                    for tok in str(val).split(",")
                    if tok.strip() and tok.strip().lower() != "all"
                ]
                tag_mode = str(qs.get("tag_mode", ["all"])[0]).strip().lower()
                if tag_mode not in ("any", "all"):
                    tag_mode = "all"

                recs = all_recs
                if req_sources:
                    recs = [r for r in recs if str(r.get("source", "")) in req_sources]
                if req_tags:
                    if tag_mode == "any":
                        recs = [
                            r for r in recs
                            if any(t in (r.get("tags") or ()) for t in req_tags)
                        ]
                    else:
                        recs = [
                            r for r in recs
                            if all(t in (r.get("tags") or ()) for t in req_tags)
                        ]

                is_filtered = bool(req_sources or req_tags)
                if is_filtered:
                    sources_out = []
                    for s in all_sources:
                        sid = s["id"]
                        s_recs = [r for r in recs if r.get("source") == sid]
                        item = dict(s)
                        item["total_count"] = s["count"]
                        item["count"] = len(s_recs)
                        item["ref_count"] = sum(1 for r in s_recs if r.get("has_ref"))
                        item["live_count"] = sum(1 for r in s_recs if r.get("has_live"))
                        sources_out.append(item)
                else:
                    sources_out = all_sources

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "recordings": recs,
                        "count": len(recs),
                        "total_count": len(all_recs),
                        "engine": req_engine,
                        "default_engine": _DEFAULT_ENGINE,
                        "available_engines": list(VALID_ENGINES),
                        "sources": sources_out,
                        "tag_catalog": tag_catalog,
                        "tag_counts": tag_counts,
                        "filters": {
                            "source": sorted(req_sources),
                            "tag": req_tags,
                            "tag_mode": tag_mode,
                        },
                        "ref_cache_rules": {
                            "first_choice": "Current reference matching the input, using verified handling observations when available",
                            "fallback": "Archived references in the following source-specific order",
                            "etalon_lookup": [
                                "processing_cache/ref_cache/<stem>.ref.npz",
                                "sessions_highrate/<stem>.ref.npz",
                            ],
                            "non_etalon_lookup": [
                                "processing_cache/ref_cache/<source_id>/<stem>.ref.npz",
                                "processing_cache/ref_cache/<source_id>__<stem>.ref.npz",
                                "processing_cache/ref_cache/<stem>.ref.npz (verified by input_sig.bin_size)",
                                "sessions_users/<source_id>/<stem>.ref.npz",
                            ],
                            "non_etalon_build_dir": "processing_cache/ref_cache/<source_id>/",
                        },
                    },
                )
                return

            if path.startswith("/api/data/"):
                session_key = urllib.parse.unquote(path[len("/api/data/"):])
                entry = _get_session(session_key)
                if entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown session_key: {session_key}"})
                    return
                self._send_bytes(HTTPStatus.OK, entry["blob"], "application/octet-stream")
                return

            if path.startswith("/api/stock_data/"):
                stock_key = urllib.parse.unquote(path[len("/api/stock_data/"):])
                entry = _get_stock_session(stock_key)
                if entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown stock_key: {stock_key}"})
                    return
                self._send_bytes(HTTPStatus.OK, entry["blob"], "application/octet-stream")
                return

            if path.startswith("/api/tau_data/"):
                tau_key = urllib.parse.unquote(path[len("/api/tau_data/"):])
                entry = _get_tau_session(tau_key)
                if entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown tau_key: {tau_key}"})
                    return
                self._send_bytes(HTTPStatus.OK, entry["blob"], "application/octet-stream")
                return

            if path.startswith("/api/ref_inspector/"):
                session_key = urllib.parse.unquote(path[len("/api/ref_inspector/"):])
                entry = _get_session(session_key)
                if entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown session_key: {session_key}"})
                    return
                payload = _get_session_ref_inspector(entry)
                body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
                self._send_bytes(HTTPStatus.OK, body, "application/json; charset=utf-8")
                return

            if path.startswith("/api/job/"):
                job_id = urllib.parse.unquote(path[len("/api/job/"):])
                snap = _get_job_snapshot(job_id)
                if snap is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown job_id: {job_id}"})
                    return
                self._send_json(HTTPStatus.OK, snap)
                return

            if path == "/api/annotations":
                rec = qs.get("rec", [None])[0]
                items = list_annotations(rec)
                self._send_json(HTTPStatus.OK, {"annotations": items})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception as exc:
            if not self._headers_sent:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            else:
                self.close_connection = True
        finally:
            _end_http_request(touch_hb=touch_hb)

    def do_POST(self) -> None:
        self._headers_sent = False
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        touch_hb = path != "/api/shutdown"
        _begin_http_request(touch_hb=touch_hb)

        try:
            if path == "/api/heartbeat":
                self._drain_request_body()
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/api/shutdown":
                body = self._read_json_body()
                imm = qs.get("immediate", ["0"])[0] in ("1", "true", "yes") or bool(body.get("immediate", False))
                if imm:
                    self._send_json(HTTPStatus.OK, {"ok": True, "mode": "immediate"})
                    threading.Thread(target=_perform_clean_exit, args=("immediate API shutdown", 0.08), daemon=True).start()
                else:
                    _schedule_tab_close_shutdown(grace_s=4.0)
                    self._send_json(HTTPStatus.OK, {"ok": True, "mode": "grace_4s"})
                return

            if path == "/api/load":
                body = self._read_json_body()
                rec = str(body.get("rec", "")).strip()
                max_hz = float(body.get("max_hz", DEFAULT_MAX_HZ))
                auto_ref = bool(body.get("auto_ref", False))
                async_live = bool(body.get("async_live", False))
                allow_live_only = bool(body.get("allow_live_only", True))
                engine = _normalize_engine(body.get("engine"))

                info = _resolve_recording(rec)
                norm_rec = info["rec"]
                src_id = info["source"]
                stem = info["stem"]
                cache_key = info["cache_key"]
                slimebin_path: Path = info["slimebin_path"]

                variant = str(body.get("ref_variant", ""))
                ref_path = _find_ref_path(src_id, stem, slimebin_path, variant)
                if ref_path is None:
                    if auto_ref:
                        ref_build_dir = _ref_build_cache_dir(src_id)
                        ref_build_dir.mkdir(parents=True, exist_ok=True)
                        cmd = [
                            sys.executable,
                            str(OFFLINE_REF_SCRIPT),
                            str(slimebin_path),
                            "--cache-dir", str(ref_build_dir),
                        ]
                        if variant == "blind":
                            cmd.append("--blind")
                        job_id = _start_bg_job(
                            "offline_ref_blind" if variant == "blind" else "offline_ref",
                            norm_rec,
                            cmd,
                            on_success=lambda r=norm_rec: _invalidate_bundles_for_rec(r),
                        )
                        self._send_json(HTTPStatus.ACCEPTED, {"status": "building_ref", "rec": norm_rec, "job_id": job_id})
                        return
                    if not allow_live_only:
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "status": "missing_ref",
                                "rec": norm_rec,
                                "message": f"Offline reference not cached for {norm_rec}. Click Build Ref to generate it.",
                            },
                        )
                        return

                live_job_kind = "full_replay_py" if engine == "python" else "full_replay"
                running_live_job = _find_running_bg_job(live_job_kind, norm_rec) if async_live else None
                if running_live_job is not None:
                    self._send_json(
                        HTTPStatus.ACCEPTED,
                        {"status": "building_live", "rec": norm_rec, "engine": engine, "job_id": running_live_job},
                    )
                    return

                live_path = _find_live_pose_path(cache_key, engine=engine)
                if live_path is None:
                    VIEWER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    out_dump = _live_pose_dump_path(cache_key, engine=engine)
                    # Detect 6T/9T layout from ref metadata if cached, else from .meta.json / .slimebin flags
                    layout = 9
                    if ref_path is not None:
                        rm = _read_ref_meta_fast(ref_path)
                        if isinstance(rm, dict) and rm.get("mode_6t", False):
                            layout = 6
                    else:
                        meta_obj = _read_companion_meta_json(slimebin_path)
                        _, _, layout, _ = _detect_topology(slimebin_path, meta_obj)

                    if engine == "python":
                        if not SHARK_PY_REPLAY_RUNNER.is_file():
                            self._send_json(
                                HTTPStatus.OK,
                                {
                                    "status": "missing_ref",
                                    "rec": norm_rec,
                                    "message": f"shark_py replay runner not available for {norm_rec}.",
                                },
                            )
                            return

                        def _prepare_py_cmd() -> list[str]:
                            stale_status = Path(str(out_dump) + ".status.json")
                            if stale_status.is_file():
                                try:
                                    stale_status.unlink()
                                except OSError:
                                    pass
                            return _build_python_etalon_cmd(slimebin_path, out_dump, layout=layout)

                        if async_live:
                            job_id = _start_bg_job(
                                live_job_kind,
                                norm_rec,
                                _prepare_py_cmd,
                                on_success=lambda r=norm_rec: _invalidate_bundles_for_rec(r),
                            )
                            self._send_json(
                                HTTPStatus.ACCEPTED,
                                {"status": "building_live", "rec": norm_rec, "engine": engine, "job_id": job_id},
                            )
                            return
                        stale_status = Path(str(out_dump) + ".status.json")
                        if stale_status.is_file():
                            try:
                                stale_status.unlink()
                            except OSError:
                                pass
                        load_op_id = _begin_activity_op("load", norm_rec, engine, "Preparing Python replay...")
                        try:
                            with _NumbaCompileGuard(
                                on_waiting=lambda: _update_activity_op(
                                    load_op_id, "Waiting for Numba compilation..."
                                ),
                                on_compiling=lambda: _update_activity_op(
                                    load_op_id,
                                    "Compiling Python Numba kernels (one-time after code update)...",
                                ),
                                on_warm=lambda: _update_activity_op(
                                    load_op_id, "Running Python replay..."
                                ),
                            ) as guard:
                                _run_python_etalon_inprocess(slimebin_path, out_dump, layout=layout)
                                guard.mark_warm()
                        finally:
                            _end_activity_op(load_op_id)
                    else:
                        java_ok = (
                            DEFAULT_JAR.is_file()
                            and ETALON_RUNNER_JAVA.is_file()
                            and (DEFAULT_JDK_DIR / "bin" / "java.exe").is_file()
                        )
                        if not java_ok:
                            self._send_json(
                                HTTPStatus.OK,
                                {
                                    "status": "missing_ref",
                                    "rec": norm_rec,
                                    "message": (
                                        f"No cached live replay or JDK/slimevr.jar available to build replay for {norm_rec}."
                                    ),
                                },
                            )
                            return

                        def _prepare_etalon_cmd() -> list[str]:
                            stale_status = Path(str(out_dump) + ".status.json")
                            if stale_status.is_file():
                                try:
                                    stale_status.unlink()
                                except OSError:
                                    pass
                            return _build_etalon_cmd(slimebin_path, out_dump, layout=layout)

                        if async_live:
                            job_id = _start_bg_job(
                                live_job_kind,
                                norm_rec,
                                _prepare_etalon_cmd,
                                on_success=lambda r=norm_rec: _invalidate_bundles_for_rec(r),
                            )
                            self._send_json(
                                HTTPStatus.ACCEPTED,
                                {"status": "building_live", "rec": norm_rec, "engine": engine, "job_id": job_id},
                            )
                            return
                        cmd = _prepare_etalon_cmd()
                        rc, out, err = run_tracked_cmd(cmd, cwd=PROJ_ROOT, timeout_s=300.0)
                        if rc != 0:
                            raise RuntimeError(f"EtalonReplayRunner failed (rc={rc}):\n{out}\n{err}")

                bundle_op_id = _begin_activity_op("load", norm_rec, engine, "Building display bundle...")
                try:
                    entry = _build_or_load_original_bundle(norm_rec, max_hz, engine=engine, ref_variant=variant)
                finally:
                    _end_activity_op(bundle_op_id)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ready",
                        "engine": engine,
                        "session_key": entry["session_key"],
                        "data_url": f"/api/data/{entry['session_key']}",
                        "total_bytes": len(entry["blob"]),
                        "manifest": entry["manifest"],
                        "meta": entry["meta"],
                    },
                )
                return

            if path == "/api/equalize":
                body = self._read_json_body()
                rec = str(body.get("rec", "")).strip()
                t_start = float(body.get("t_start", 0.0))
                duration_s = float(body.get("duration_s", 300.0))
                max_hz = float(body.get("max_hz", DEFAULT_MAX_HZ))
                engine = _normalize_engine(body.get("engine"))
                entry = run_equalize_for_recording(
                    rec, t_start, duration_s, max_hz=max_hz, engine=engine,
                    ref_variant=str(body.get("ref_variant", "")),
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ready",
                        "engine": engine,
                        "session_key": entry["session_key"],
                        "data_url": f"/api/data/{entry['session_key']}",
                        "total_bytes": len(entry["blob"]),
                        "manifest": entry["manifest"],
                        "meta": entry["meta"],
                        "eq_info": entry["eq_info"],
                        "shark_summary": entry.get("shark_summary"),
                        "max_init_err_deg": entry["eq_info"]["max_init_err_deg"],
                    },
                )
                return

            if path == "/api/stock_overlay":
                body = self._read_json_body()
                rec = str(body.get("rec", "")).strip()
                mode = str(body.get("mode", "original")).strip().lower()
                t_start = float(body.get("t_start", 0.0))
                duration_s = float(body.get("duration_s", 300.0))
                max_hz = float(body.get("max_hz", DEFAULT_MAX_HZ))
                ref_variant = str(body.get("ref_variant", ""))
                no_leg_tweaks = bool(body.get("no_leg_tweaks", False))
                engine = _normalize_engine(body.get("engine"))
                session_key = str(body.get("session_key", "")).strip() or None
                entry = run_stock_overlay_for_recording(
                    rec=rec,
                    mode=mode,
                    t_start=t_start,
                    duration_s=duration_s,
                    max_hz=max_hz,
                    ref_variant=ref_variant,
                    no_leg_tweaks=no_leg_tweaks,
                    engine=engine,
                    session_key=session_key,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ready",
                        "stock_key": entry["stock_key"],
                        "rec": entry["rec"],
                        "mode": entry["mode"],
                        "no_leg_tweaks": entry["no_leg_tweaks"],
                        "n_samples": entry["n_samples"],
                        "data_url": f"/api/stock_data/{entry['stock_key']}",
                        "total_bytes": len(entry["blob"]),
                        "manifest": entry["manifest"],
                        "summary": entry["summary"],
                        "shark_summary": entry["shark_summary"],
                        "eq_info": entry["eq_info"],
                        "replay_wall_s": entry["replay_wall_s"],
                        "cached_reuse": entry["cached_reuse"],
                    },
                )
                return

            if path == "/api/tau_preview":
                body = self._read_json_body()
                session_key = str(body.get("session_key", "")).strip()
                if not session_key:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing session_key"})
                    return
                try:
                    tau_s = float(body.get("tau_s", 0.0))
                except (TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid tau_s"})
                    return
                try:
                    entry = run_tau_preview_for_session(session_key, tau_s)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ready",
                        "tau_key": entry["tau_key"],
                        "session_key": entry["session_key"],
                        "rec": entry["rec"],
                        "mode": entry["mode"],
                        "tau_s": entry["tau_s"],
                        "n_samples": entry["n_samples"],
                        "data_url": f"/api/tau_data/{urllib.parse.quote(entry['tau_key'], safe='')}",
                        "total_bytes": len(entry["blob"]),
                        "manifest": entry["manifest"],
                        "shark_summary": entry["shark_summary"],
                        "tau_summary": entry["tau_summary"],
                        "compute_ms": entry["compute_ms"],
                        "cached": entry["cached"],
                    },
                )
                return

            if path == "/api/resimulate_ref":
                body = self._read_json_body()
                rec = str(body.get("rec", "")).strip()
                force = bool(body.get("force", True))
                info = _resolve_recording(rec)
                norm_rec = info["rec"]
                slimebin_path = info["slimebin_path"]
                ref_build_dir = _ref_build_cache_dir(info["source"])
                ref_build_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    sys.executable,
                    str(OFFLINE_REF_SCRIPT),
                    str(slimebin_path),
                    "--cache-dir", str(ref_build_dir),
                ]
                variant = str(body.get("ref_variant", ""))
                if variant == "blind":
                    cmd.append("--blind")
                elif variant:
                    guided = _find_ref_path(info["source"], info["stem"], slimebin_path, variant)
                    events = _read_ref_meta_fast(guided)["attachment_events"]
                    # Derive the CLI input from the selected archive, even for imported references.
                    ev_path = guided.with_suffix(".handling.json")
                    tmp = ev_path.with_name(f"{ev_path.name}.{uuid.uuid4().hex}.tmp")
                    try:
                        tmp.write_text(json.dumps(events, indent=2), encoding="utf-8")
                        tmp.replace(ev_path)
                    finally:
                        tmp.unlink(missing_ok=True)
                    cmd.extend(["--attachment-events", str(ev_path)])
                if force:
                    cmd.append("--force")
                job_id = _start_bg_job(
                    f"resimulate_ref_{variant}" if variant else "resimulate_ref",
                    norm_rec,
                    cmd,
                    on_success=lambda r=norm_rec: _invalidate_bundles_for_rec(r),
                )
                self._send_json(HTTPStatus.ACCEPTED, {"status": "running", "rec": norm_rec, "job_id": job_id})
                return

            if path.startswith("/api/job/") and path.endswith("/cancel"):
                self._drain_request_body()
                job_id = urllib.parse.unquote(path[len("/api/job/"):-len("/cancel")])
                ok = _cancel_job(job_id)
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND, {"ok": ok, "job_id": job_id})
                return

            if path == "/api/annotations":
                body = self._read_json_body()
                rec = str(body.get("rec", "")).strip()
                try:
                    _, _, norm_rec, _ = _parse_rec_id(rec)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid rec"})
                    return
                text = str(body.get("text", "")).strip()
                if not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Comment text required"})
                    return
                t_s = float(body.get("t_s", 0.0))
                t_end_raw = body.get("t_end")
                t_end = float(t_end_raw) if t_end_raw is not None else None
                item = add_annotation(norm_rec, t_s, text, t_end)
                self._send_json(HTTPStatus.CREATED, {"ok": True, "annotation": item})
                return

            self._drain_request_body()
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except FileNotFoundError as exc:
            if not self._headers_sent:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            else:
                self.close_connection = True
        except ValueError as exc:
            if not self._headers_sent:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            else:
                self.close_connection = True
        except Exception as exc:
            if not self._headers_sent:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            else:
                self.close_connection = True
        finally:
            _end_http_request(touch_hb=touch_hb)

    def do_DELETE(self) -> None:
        self._headers_sent = False
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        _begin_http_request(touch_hb=True)
        try:
            ann_id = None
            if path.startswith("/api/annotations/"):
                ann_id = urllib.parse.unquote(path[len("/api/annotations/"):])
            elif path == "/api/annotations":
                ann_id = qs.get("id", [None])[0]
            if ann_id:
                ok = delete_annotation(ann_id)
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND, {"ok": ok, "deleted": ann_id})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception as exc:
            if not self._headers_sent:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            else:
                self.close_connection = True
        finally:
            _end_http_request(touch_hb=True)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc_type, _, _ = sys.exc_info()
        if exc_type is not None and issubclass(
            exc_type, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
        ):
            return
        super().handle_error(request, client_address)


def _bind_server(start_port: int, max_tries: int = 50) -> tuple[ReusableThreadingHTTPServer, int]:
    for port in range(start_port, start_port + max_tries):
        try:
            srv = ReusableThreadingHTTPServer(("127.0.0.1", port), ViewerHandler)
            return srv, port
        except OSError:
            continue
    raise OSError(f"No free port found in range {start_port}..{start_port + max_tries - 1}")


def main() -> int:
    global _AUTO_EXIT_ENABLED, _HTTP_SERVER_REF, _SERVER_START_TS, _DEFAULT_ENGINE

    ap = argparse.ArgumentParser(description="SHARK Interactive Replay & Divergence Viewer Server")
    ap.add_argument("--port", type=int, default=8765, help="Starting port on 127.0.0.1 (default: 8765)")
    ap.add_argument(
        "--engine",
        default="python",
        choices=VALID_ENGINES,
        help="Default replay & equalize engine: 'python' (shark_py, default) or 'java' (SlimeVR-Server)",
    )
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    ap.add_argument("--no-auto-exit", action="store_true", help="Disable tab-close / idle auto-exit")
    args = ap.parse_args()

    _DEFAULT_ENGINE = _normalize_engine(args.engine)
    VIEWER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _AUTO_EXIT_ENABLED = not args.no_auto_exit
    _SERVER_START_TS = time.monotonic()

    atexit.register(kill_all_children)

    def _sig_handler(signum: int, _frame: Any) -> None:
        _perform_clean_exit(f"signal {signum}")

    signal.signal(signal.SIGINT, _sig_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig_handler)

    srv, bound_port = _bind_server(args.port)
    _HTTP_SERVER_REF = srv
    url = f"http://127.0.0.1:{bound_port}/"
    print(
        f"[SHARK Viewer] Serving at {url} (PID={os.getpid()}, engine={_DEFAULT_ENGINE}, auto_exit={_AUTO_EXIT_ENABLED})",
        flush=True,
    )

    wd = threading.Thread(target=_watchdog_loop, daemon=True)
    wd.start()

    if not args.no_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        _perform_clean_exit("KeyboardInterrupt")
    finally:
        kill_all_children()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
