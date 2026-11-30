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
from collections import OrderedDict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from compare_live_vs_reference import (  # noqa: E402
    AH_STATE_NAMES,
    JOINT_SPECS,
    SLOT_NAMES,
    _unpack_live_flags,
    load_live_pose_bin,
)
from forensic_reconstruct import wrap_deg  # noqa: E402
from offline_pose_reconstructor import BONE_NAMES, BONE_TO_IMU  # noqa: E402
from plot_ref_seeded_divergence import (  # noqa: E402
    EDGE_NAMES_9,
    EDGE_SHORT_LABELS,
    TRACKER_STYLES,
    extract_ref_seed,
    resolve_start_frame,
)

# Project directories (read-only caches + viewer_cache write root)
SESSIONS_DIR = PROJ_ROOT / "sessions_highrate"
REF_CACHE_DIR = PROJ_ROOT / "to_delete" / "ref_cache"
INTAKE_REPLAY_DIR = PROJ_ROOT / "to_delete" / "intake_023041" / "replay_out"
EXISTING_REF_SEEDED_CLASSES_DIR = PROJ_ROOT / "to_delete" / "ref_seeded_classes"

VIEWER_CACHE_DIR = PROJ_ROOT / "to_delete" / "viewer_cache"
ETALON_CLASSES_DIR = VIEWER_CACHE_DIR / "etalon_classes"
LOCAL_REF_SEEDED_CLASSES_DIR = VIEWER_CACHE_DIR / "ref_seeded_classes"
BUNDLES_CACHE_DIR = VIEWER_CACHE_DIR / "bundles"
EQUALIZE_CACHE_DIR = VIEWER_CACHE_DIR / "equalize"
ANNOTATIONS_PATH = VIEWER_CACHE_DIR / "annotations.json"

DEFAULT_JDK_DIR = Path(r"E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2")
DEFAULT_JAR = PROJ_ROOT / "dist" / "slimevr.jar"
ETALON_RUNNER_JAVA = TOOLS_DIR / "EtalonReplayRunner.java"
REF_SEEDED_RUNNER_JAVA = TOOLS_DIR / "RefSeededReplayRunner.java"
OFFLINE_REF_SCRIPT = TOOLS_DIR / "offline_pose_reconstructor.py"
VIEWER_HTML_PATH = TOOLS_DIR / "shark_replay_viewer.html"

SLIMEBIN_MAGIC = b"SLIMEHR1"
SLIMEBIN_HEADER_BYTES = 32
SLIMEBIN_RECORD_BYTES = 776
BUNDLE_SCHEMA_VERSION = 2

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


def _schedule_tab_close_shutdown(grace_s: float = 4.0) -> None:
    global _PENDING_SHUTDOWN_DEADLINE
    with _STATE_LOCK:
        if not _AUTO_EXIT_ENABLED:
            return
        _PENDING_SHUTDOWN_DEADLINE = time.monotonic() + grace_s


def _watchdog_loop() -> None:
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

        if deadline is not None and now >= deadline:
            _perform_clean_exit("last browser tab closed")
            return
        if ever and (now - last_hb) > 15.0:
            _perform_clean_exit("browser heartbeat timeout")
            return
        if (not ever) and (now - start_ts) > 60.0:
            _perform_clean_exit("no browser connected within 60s")
            return


# ---------------------------------------------------------------------------
# Background Job Manager (Ref Reconstruction / Full Live Replay)
# ---------------------------------------------------------------------------
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _start_bg_job(kind: str, rec: str, cmd: list[str], on_success: Any = None) -> str:
    job_id = uuid.uuid4().hex[:10]
    job: dict[str, Any] = {
        "id": job_id,
        "kind": kind,
        "rec": rec,
        "status": "running",
        "started_ts": time.monotonic(),
        "ended_ts": None,
        "pid": None,
        "progress_line": f"Starting {kind} for {rec}...",
        "log_tail": [],
        "error": None,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    def _worker() -> None:
        try:
            proc = spawn_tracked(cmd, cwd=PROJ_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            with _JOBS_LOCK:
                job["pid"] = proc.pid
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                with _JOBS_LOCK:
                    job["progress_line"] = line[:180]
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
                    job["error"] = f"{kind} exited with code {rc}"
                    job["ended_ts"] = time.monotonic()
                return
            if on_success is not None:
                on_success()
            with _JOBS_LOCK:
                job["status"] = "done"
                job["progress_line"] = f"Completed {kind} for {rec}."
                job["ended_ts"] = time.monotonic()
        except Exception as exc:
            with _JOBS_LOCK:
                if job["status"] != "cancelled":
                    job["status"] = "error"
                    job["error"] = str(exc)
                job["ended_ts"] = time.monotonic()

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
            "status": job["status"],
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
# Annotations Store (to_delete/viewer_cache/annotations.json)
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
        items = [x for x in items if x.get("rec") == rec]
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
# Recording Scanner & Cache Lookup
# ---------------------------------------------------------------------------
def _validate_rec_stem(rec: str) -> Path:
    if not rec or not SAFE_REC_RE.fullmatch(rec):
        raise ValueError(f"Invalid recording name: {rec!r}")
    p = SESSIONS_DIR / f"{rec}.slimebin"
    if not p.is_file():
        raise FileNotFoundError(f"Recording not found: {p}")
    return p


def _find_live_pose_path(rec: str) -> Path | None:
    candidates = [
        VIEWER_CACHE_DIR / f"{rec}.full.live_pose.bin",
        INTAKE_REPLAY_DIR / f"{rec}.live_pose.bin",
    ]
    for c in candidates:
        if c.is_file() and c.stat().st_size > 32:
            return c
    return None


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


def _quick_scan_slimebin(slimebin_path: Path) -> dict[str, Any]:
    stem = slimebin_path.stem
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
    ref_path = REF_CACHE_DIR / f"{stem}.ref.npz"
    live_path = _find_live_pose_path(stem)
    return {
        "rec": stem,
        "n_frames": int(n_frames),
        "duration_s": round(duration_s, 2),
        "hz": round(hz, 1),
        "size_mb": round(size / (1024.0 * 1024.0), 1),
        "n_resets": len(resets),
        "resets": resets,
        "has_ref": ref_path.is_file(),
        "has_live": live_path is not None,
        "live_source": str(live_path.name) if live_path is not None else None,
    }


def list_recordings() -> list[dict[str, Any]]:
    if not SESSIONS_DIR.is_dir():
        return []
    files = sorted(SESSIONS_DIR.glob("*.slimebin"), key=lambda p: p.name, reverse=True)
    return [_quick_scan_slimebin(p) for p in files]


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


def ensure_etalon_compiled() -> tuple[Path, Path]:
    javac, java = _jdk_bins()
    with _JAVA_COMPILE_LOCK:
        ETALON_CLASSES_DIR.mkdir(parents=True, exist_ok=True)
        cls_file = ETALON_CLASSES_DIR / "EtalonReplayRunner.class"
        need = (
            not cls_file.is_file()
            or ETALON_RUNNER_JAVA.stat().st_mtime > cls_file.stat().st_mtime
            or DEFAULT_JAR.stat().st_mtime > cls_file.stat().st_mtime
        )
        if need:
            cmd = [
                str(javac),
                "-encoding", "UTF-8",
                "-cp", str(DEFAULT_JAR),
                "-d", str(ETALON_CLASSES_DIR),
                str(ETALON_RUNNER_JAVA),
            ]
            rc, out, err = run_tracked_cmd(cmd, cwd=PROJ_ROOT, timeout_s=120.0)
            if rc != 0:
                raise RuntimeError(f"EtalonReplayRunner javac failed:\n{out}\n{err}")
    return ETALON_CLASSES_DIR, java


def ensure_ref_seeded_compiled() -> tuple[Path, Path]:
    javac, java = _jdk_bins()
    with _JAVA_COMPILE_LOCK:
        # Reuse existing pre-compiled class in to_delete/ref_seeded_classes if fresh
        existing_cls = EXISTING_REF_SEEDED_CLASSES_DIR / "RefSeededReplayRunner.class"
        if (
            existing_cls.is_file()
            and existing_cls.stat().st_mtime >= REF_SEEDED_RUNNER_JAVA.stat().st_mtime
            and existing_cls.stat().st_mtime >= DEFAULT_JAR.stat().st_mtime
        ):
            return EXISTING_REF_SEEDED_CLASSES_DIR, java

        LOCAL_REF_SEEDED_CLASSES_DIR.mkdir(parents=True, exist_ok=True)
        local_cls = LOCAL_REF_SEEDED_CLASSES_DIR / "RefSeededReplayRunner.class"
        need = (
            not local_cls.is_file()
            or REF_SEEDED_RUNNER_JAVA.stat().st_mtime > local_cls.stat().st_mtime
            or DEFAULT_JAR.stat().st_mtime > local_cls.stat().st_mtime
        )
        if need:
            cmd = [
                str(javac),
                "-encoding", "UTF-8",
                "-cp", str(DEFAULT_JAR),
                "-d", str(LOCAL_REF_SEEDED_CLASSES_DIR),
                str(REF_SEEDED_RUNNER_JAVA),
            ]
            rc, out, err = run_tracked_cmd(cmd, cwd=PROJ_ROOT, timeout_s=120.0)
            if rc != 0:
                raise RuntimeError(f"RefSeededReplayRunner javac failed:\n{out}\n{err}")
    return LOCAL_REF_SEEDED_CLASSES_DIR, java


def _build_etalon_cmd(slimebin_path: Path, dump_out_path: Path, layout: int = 9) -> list[str]:
    cls_dir, java = ensure_etalon_compiled()
    cp = f"{cls_dir}{os.pathsep}{DEFAULT_JAR}"
    return [
        str(java),
        "-Xmx512M",
        "-cp", cp,
        "EtalonReplayRunner",
        "--slimebin", str(slimebin_path),
        "--dump-live-pose", str(dump_out_path),
        "--stride", "1",
        "--layout", str(layout),
    ]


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
    ("on_svf_info", (9,)),
    ("on_edge_eig", (9,)),
    ("on_mount_gate", (9,)),
    ("on_seated_gate", (9,)),
    ("on_hd_weight", (9,)),
    ("on_global_gate", (2,)),
    ("ref_bones", (18, 6)),
    ("on_bones", (18, 6)),
    ("knee_metrics", (3,)),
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


def _extract_online_arrays_at_indices(
    live: dict[str, Any],
    ref_yaw_at_samples: np.ndarray,
    ref_bones_at_samples: np.ndarray,
    live_idx: np.ndarray,
) -> dict[str, np.ndarray]:
    n = len(live_idx)
    app_yaw = live["applied_yaw_deg"][live_idx]
    signed_err = wrap_deg(app_yaw - ref_yaw_at_samples).astype(np.float32)

    flags = _unpack_live_flags(live["live_flags"][live_idx])
    has_v2 = bool(live.get("has_v2", False))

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
        on_hd = np.clip(live["hd_weight"][live_idx], 0.0, 1.0).astype(np.float32)
    else:
        on_hd = np.ones((n, 9), dtype=np.float32)

    svf_band = flags["svf_band_ok"].astype(np.float32)
    ah_code = live["ah_state_code"][live_idx].astype(np.float32)
    on_global = np.stack([svf_band, ah_code], axis=1).astype(np.float32)

    on_bones = np.concatenate(
        [live["head_pos"][live_idx], live["tail_pos"][live_idx]],
        axis=2,
    ).astype(np.float32)

    knee_metrics = _compute_knee_metrics(ref_bones_at_samples, on_bones)

    return {
        "signed_err_deg": signed_err,
        "on_svf_info": on_svf,
        "on_edge_eig": on_eig,
        "on_mount_gate": on_mount,
        "on_seated_gate": on_seated,
        "on_hd_weight": on_hd,
        "on_global_gate": on_global,
        "on_bones": on_bones,
        "knee_metrics": knee_metrics,
    }


def _pack_binary_bundle(arrays: dict[str, np.ndarray]) -> tuple[bytes, dict[str, Any]]:
    chunks: list[bytes] = []
    manifest: dict[str, Any] = {}
    offset = 0
    for name, _ in BINARY_ARRAY_ORDER:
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


def _bundle_cache_key(rec: str, max_hz: float, ref_path: Path, live_path: Path) -> Path:
    r_st = ref_path.stat()
    l_st = live_path.stat()
    sig = f"v{BUNDLE_SCHEMA_VERSION}:{rec}:{max_hz:.2f}:{r_st.st_size}:{r_st.st_mtime_ns}:{l_st.st_size}:{l_st.st_mtime_ns}"
    h = hashlib.sha256(sig.encode("ascii")).hexdigest()[:12]
    BUNDLES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return BUNDLES_CACHE_DIR / f"{rec}_{int(round(max_hz))}hz_{h}.npz"


def _invalidate_bundles_for_rec(rec: str) -> None:
    if BUNDLES_CACHE_DIR.is_dir():
        for p in BUNDLES_CACHE_DIR.glob(f"{rec}_*.npz"):
            try:
                p.unlink()
            except Exception:
                pass
    with _SESSIONS_LOCK:
        drop_keys = [k for k, v in _SESSIONS.items() if v.get("rec") == rec]
        for k in drop_keys:
            _SESSIONS.pop(k, None)


_SESSIONS_LOCK = threading.Lock()
_SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_CACHED_SESSIONS = 6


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


def _build_or_load_original_bundle(rec: str, max_hz: float) -> dict[str, Any]:
    slimebin_path = _validate_rec_stem(rec)
    ref_path = REF_CACHE_DIR / f"{rec}.ref.npz"
    if not ref_path.is_file():
        raise FileNotFoundError(f"Missing ref cache: {ref_path}")
    live_path = _find_live_pose_path(rec)
    if live_path is None:
        raise FileNotFoundError(f"Missing live pose dump for {rec}")

    cache_file = _bundle_cache_key(rec, max_hz, ref_path, live_path)
    if cache_file.is_file():
        try:
            with np.load(cache_file, allow_pickle=False) as z:
                meta = json.loads(str(z["__meta_json__"].item()))
                arrays = {name: np.array(z[name], copy=True) for name, _ in BINARY_ARRAY_ORDER}
                ref_f_idx = np.array(z["ref_f_idx"], copy=True)
                ref_yaw_sub = np.array(z["ref_yaw_sub"], copy=True)
            blob, manifest = _pack_binary_bundle(arrays)
            session_key = f"orig_{rec}_{int(round(max_hz))}hz_{cache_file.stem[-12:]}"
            entry = {
                "session_key": session_key,
                "rec": rec,
                "max_hz": float(max_hz),
                "mode": "original",
                "meta": meta,
                "arrays": arrays,
                "ref_f_idx": ref_f_idx,
                "ref_yaw_sub": ref_yaw_sub,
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

    live = load_live_pose_bin(live_path)
    n_live = int(live["n_frames"])
    live_t = live["t_s"]
    live_f = live["frame_idx"]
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

    on_dict = _extract_online_arrays_at_indices(live, ref_yaw_sub, ref_bones, idx_sub)

    arrays: dict[str, np.ndarray] = {
        "t_s": t_sub,
        "ref_obs_yaw": np.clip(ref_obs_yaw_all[ref_f_idx], 0.0, 1.0).astype(np.float32),
        "ref_obs_strap": np.clip(ref_obs_strap_all[ref_f_idx], 0.0, 1.0).astype(np.float32),
        "ref_obs_mount": np.clip(ref_obs_mount_all[ref_f_idx], 0.0, 1.0).astype(np.float32),
        "ref_obs_pose": np.clip(ref_obs_pose_all[ref_f_idx], 0.0, 1.0).astype(np.float32),
        "ref_bones": ref_bones,
    }
    arrays.update(on_dict)

    hz_view = (len(idx_sub) - 1) / dur_s if dur_s > 0.0 else hz_src
    resets = _extract_resets_from_ref(ref_rc, ref_t_s, slimebin_path)
    meta: dict[str, Any] = {
        "rec": rec,
        "duration_s": round(float(live_t[-1]), 3),
        "hz_src": round(float(hz_src), 2),
        "hz_view": round(float(hz_view), 2),
        "n_samples": int(len(idx_sub)),
        "y_floor_m": float(ref_meta.get("y_floor_m", 0.0)),
        "stand_hmd_y": float(ref_meta.get("stand_hmd_y", 1.70)),
        "mode_6t": bool(ref_meta.get("mode_6t", False)),
        "resets": resets,
        "trackers": list(SLOT_NAMES),
        "tracker_styles": [{"color": c, "ls": ls, "lw": lw} for c, ls, lw in TRACKER_STYLES],
        "edges": list(EDGE_SHORT_LABELS),
        "edge_names": list(EDGE_NAMES_9),
        "bones": BONES_META,
        "ah_states": {str(k): v for k, v in AH_STATE_NAMES.items()},
        "mode": "original",
    }

    # Save bundle cache atomically
    try:
        save_payload: dict[str, Any] = {
            "__meta_json__": np.array(json.dumps(meta)),
            "ref_f_idx": ref_f_idx,
            "ref_yaw_sub": ref_yaw_sub.astype(np.float32),
        }
        for name, _ in BINARY_ARRAY_ORDER:
            save_payload[name] = arrays[name]
        tmp_npz = cache_file.with_suffix(f".tmp_{os.getpid()}.npz")
        np.savez(tmp_npz, **save_payload)
        os.replace(tmp_npz, cache_file)
    except Exception:
        pass

    blob, manifest = _pack_binary_bundle(arrays)
    session_key = f"orig_{rec}_{int(round(max_hz))}hz_{cache_file.stem[-12:]}"
    entry = {
        "session_key": session_key,
        "rec": rec,
        "max_hz": float(max_hz),
        "mode": "original",
        "meta": meta,
        "arrays": arrays,
        "ref_f_idx": ref_f_idx,
        "ref_yaw_sub": ref_yaw_sub,
        "blob": blob,
        "manifest": manifest,
        "eq_info": None,
    }
    _put_session(session_key, entry)
    return entry


def run_equalize_for_recording(
    rec: str,
    t_start: float,
    duration_s: float,
    max_hz: float = 10.0,
) -> dict[str, Any]:
    slimebin_path = _validate_rec_stem(rec)
    ref_path = REF_CACHE_DIR / f"{rec}.ref.npz"
    if not ref_path.is_file():
        raise FileNotFoundError(f"Offline reference .ref.npz missing for {rec}")

    # Ensure we have the original base bundle to clone (Reference stays 100% untouched!)
    base_entry = _build_or_load_original_bundle(rec, max_hz)

    with np.load(ref_path, allow_pickle=False) as ref_z:
        ref_dict = {k: ref_z[k] for k in ref_z.files}
        # Decode scalar string arrays so extract_ref_seed works cleanly
        if "__meta_json__" in ref_dict:
            ref_dict["__meta_json__"] = str(ref_dict["__meta_json__"].item())
        rec_end = float(ref_dict["t_s"][-1])
        clamped_t_start = float(np.clip(t_start, 0.0, max(0.0, rec_end - 0.5)))
        clamped_dur = float(np.clip(duration_s, 1.0, max(1.0, rec_end - clamped_t_start)))

        f_start, start_label = resolve_start_frame(ref_dict, f"{clamped_t_start:.6f}")
        seed = extract_ref_seed(ref_dict, f_start, clamped_dur)
        ref_yaw_all = np.asarray(ref_dict["yaw_drift_deg"], dtype=np.float64)

    EQUALIZE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{rec}_f{f_start}_dur{int(round(clamped_dur))}s"
    seed_json = EQUALIZE_CACHE_DIR / f"{tag}.seed.json"
    dump_bin = EQUALIZE_CACHE_DIR / f"{tag}.live_pose.bin"
    seed_json.write_text(json.dumps(seed, indent=2), encoding="utf-8")

    cls_dir, java = ensure_ref_seeded_compiled()
    cp = f"{cls_dir}{os.pathsep}{DEFAULT_JAR}"
    cmd = [
        str(java),
        "-Xmx512M",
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

    eq_live = load_live_pose_bin(dump_bin)
    eq_f = eq_live["frame_idx"]
    eq_t = eq_live["t_s"]
    if len(eq_f) == 0:
        raise RuntimeError("RefSeededReplayRunner produced 0 frames")

    t0_err = wrap_deg(eq_live["applied_yaw_deg"][0] - ref_yaw_all[int(eq_f[0])])
    max_init_err_deg = float(np.max(np.abs(t0_err)))

    # Clone original arrays and patch ONLY online arrays over [eq_t_start .. eq_t_end]
    patched: dict[str, np.ndarray] = {k: np.array(v, copy=True) for k, v in base_entry["arrays"].items()}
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
        step_est = float(np.median(np.diff(t_sub))) if len(t_sub) > 1 else 0.1
        if abs(t_sub[patch_indices[0]] - eq_t0) <= 0.6 * step_est:
            eq_idx[0] = 0

        ref_yaw_patch = ref_yaw_all[np.clip(eq_f[eq_idx], 0, len(ref_yaw_all) - 1)]
        ref_bones_patch = patched["ref_bones"][patch_indices]
        on_patch = _extract_online_arrays_at_indices(eq_live, ref_yaw_patch, ref_bones_patch, eq_idx)
        for k, arr in on_patch.items():
            patched[k][patch_indices] = arr

    blob, manifest = _pack_binary_bundle(patched)
    eq_info = {
        "f_start": int(f_start),
        "f_end": int(seed["f_end"]),
        "t_start_s": round(eq_t0, 3),
        "t_end_s": round(eq_t1, 3),
        "duration_s": round(float(eq_t1 - eq_t0), 3),
        "start_label": start_label,
        "max_init_err_deg": round(max_init_err_deg, 5),
        "replay_wall_s": round(wall_s, 3),
        "n_eq_frames": int(len(eq_f)),
        "patched_samples": int(len(patch_indices)),
    }
    meta = dict(base_entry["meta"])
    meta["mode"] = "equalized"
    meta["eq_info"] = eq_info

    session_key = f"eq_{rec}_{f_start}_{int(round(clamped_dur))}_{uuid.uuid4().hex[:6]}"
    entry = {
        "session_key": session_key,
        "rec": rec,
        "max_hz": float(max_hz),
        "mode": "equalized",
        "meta": meta,
        "arrays": patched,
        "ref_f_idx": base_entry["ref_f_idx"],
        "ref_yaw_sub": base_entry["ref_yaw_sub"],
        "blob": blob,
        "manifest": manifest,
        "eq_info": eq_info,
    }
    _put_session(session_key, entry)
    return entry


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------
class ViewerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console clean (quiet heartbeat polling)
        if args and isinstance(args[0], str) and "/api/heartbeat" in args[0]:
            return
        return

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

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
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                _touch_client_heartbeat()
                if not VIEWER_HTML_PATH.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "shark_replay_viewer.html not found"})
                    return
                html = VIEWER_HTML_PATH.read_bytes()
                self._send_bytes(HTTPStatus.OK, html, "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "pid": os.getpid()})
                return

            if path == "/api/recordings":
                recs = list_recordings()
                self._send_json(HTTPStatus.OK, {"recordings": recs, "count": len(recs)})
                return

            if path.startswith("/api/data/"):
                session_key = urllib.parse.unquote(path[len("/api/data/"):])
                entry = _get_session(session_key)
                if entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown session_key: {session_key}"})
                    return
                self._send_bytes(HTTPStatus.OK, entry["blob"], "application/octet-stream")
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
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path == "/api/heartbeat":
                _touch_client_heartbeat()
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
                max_hz = float(body.get("max_hz", 10.0))
                auto_ref = bool(body.get("auto_ref", False))
                async_live = bool(body.get("async_live", False))

                slimebin_path = _validate_rec_stem(rec)
                ref_path = REF_CACHE_DIR / f"{rec}.ref.npz"
                if not ref_path.is_file():
                    if auto_ref:
                        cmd = [
                            sys.executable,
                            str(OFFLINE_REF_SCRIPT),
                            str(slimebin_path),
                            "--cache-dir", str(REF_CACHE_DIR),
                        ]
                        job_id = _start_bg_job(
                            "offline_ref",
                            rec,
                            cmd,
                            on_success=lambda r=rec: _invalidate_bundles_for_rec(r),
                        )
                        self._send_json(HTTPStatus.ACCEPTED, {"status": "building_ref", "rec": rec, "job_id": job_id})
                        return
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "missing_ref",
                            "rec": rec,
                            "message": f"Offline reference not cached for {rec}. Click Resimulate Ref to build it.",
                        },
                    )
                    return

                live_path = _find_live_pose_path(rec)
                if live_path is None:
                    VIEWER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    out_dump = VIEWER_CACHE_DIR / f"{rec}.full.live_pose.bin"
                    # Detect 6T/9T layout from ref metadata
                    layout = 9
                    try:
                        with np.load(ref_path, allow_pickle=False) as z:
                            rm = json.loads(str(z["__meta_json__"].item()))
                            if rm.get("mode_6t", False):
                                layout = 6
                    except Exception:
                        pass
                    cmd = _build_etalon_cmd(slimebin_path, out_dump, layout=layout)
                    if async_live:
                        job_id = _start_bg_job(
                            "full_replay",
                            rec,
                            cmd,
                            on_success=lambda r=rec: _invalidate_bundles_for_rec(r),
                        )
                        self._send_json(HTTPStatus.ACCEPTED, {"status": "building_live", "rec": rec, "job_id": job_id})
                        return
                    rc, out, err = run_tracked_cmd(cmd, cwd=PROJ_ROOT, timeout_s=300.0)
                    if rc != 0:
                        raise RuntimeError(f"EtalonReplayRunner failed (rc={rc}):\n{out}\n{err}")

                entry = _build_or_load_original_bundle(rec, max_hz)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ready",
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
                max_hz = float(body.get("max_hz", 10.0))
                entry = run_equalize_for_recording(rec, t_start, duration_s, max_hz=max_hz)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ready",
                        "session_key": entry["session_key"],
                        "data_url": f"/api/data/{entry['session_key']}",
                        "total_bytes": len(entry["blob"]),
                        "manifest": entry["manifest"],
                        "meta": entry["meta"],
                        "eq_info": entry["eq_info"],
                        "max_init_err_deg": entry["eq_info"]["max_init_err_deg"],
                    },
                )
                return

            if path == "/api/resimulate_ref":
                body = self._read_json_body()
                rec = str(body.get("rec", "")).strip()
                force = bool(body.get("force", True))
                slimebin_path = _validate_rec_stem(rec)
                cmd = [
                    sys.executable,
                    str(OFFLINE_REF_SCRIPT),
                    str(slimebin_path),
                    "--cache-dir", str(REF_CACHE_DIR),
                ]
                if force:
                    cmd.append("--force")
                job_id = _start_bg_job(
                    "resimulate_ref",
                    rec,
                    cmd,
                    on_success=lambda r=rec: _invalidate_bundles_for_rec(r),
                )
                self._send_json(HTTPStatus.ACCEPTED, {"status": "running", "rec": rec, "job_id": job_id})
                return

            if path.startswith("/api/job/") and path.endswith("/cancel"):
                job_id = urllib.parse.unquote(path[len("/api/job/"):-len("/cancel")])
                ok = _cancel_job(job_id)
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND, {"ok": ok, "job_id": job_id})
                return

            if path == "/api/annotations":
                body = self._read_json_body()
                rec = str(body.get("rec", "")).strip()
                if not rec or not SAFE_REC_RE.fullmatch(rec):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid rec"})
                    return
                text = str(body.get("text", "")).strip()
                if not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Comment text required"})
                    return
                t_s = float(body.get("t_s", 0.0))
                t_end_raw = body.get("t_end")
                t_end = float(t_end_raw) if t_end_raw is not None else None
                item = add_annotation(rec, t_s, text, t_end)
                self._send_json(HTTPStatus.CREATED, {"ok": True, "annotation": item})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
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
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _bind_server(start_port: int, max_tries: int = 50) -> tuple[ReusableThreadingHTTPServer, int]:
    for port in range(start_port, start_port + max_tries):
        try:
            srv = ReusableThreadingHTTPServer(("127.0.0.1", port), ViewerHandler)
            return srv, port
        except OSError:
            continue
    raise OSError(f"No free port found in range {start_port}..{start_port + max_tries - 1}")


def main() -> int:
    global _AUTO_EXIT_ENABLED, _HTTP_SERVER_REF, _SERVER_START_TS

    ap = argparse.ArgumentParser(description="SHARK Interactive Replay & Divergence Viewer Server")
    ap.add_argument("--port", type=int, default=8765, help="Starting port on 127.0.0.1 (default: 8765)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    ap.add_argument("--no-auto-exit", action="store_true", help="Disable tab-close / idle auto-exit")
    args = ap.parse_args()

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
    print(f"[SHARK Viewer] Serving at {url} (PID={os.getpid()}, auto_exit={_AUTO_EXIT_ENABLED})", flush=True)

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
