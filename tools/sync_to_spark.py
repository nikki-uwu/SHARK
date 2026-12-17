"""Symmetric Windows-to-DGX-Spark Sync, AI Control & Telemetry Utility.

Maintains Windows (`Inverse Kinematic Heading Recovery/` + `SlimeVR-Server/dist/slimevr.jar`)
as the single source of truth and mirrors cleanly into `/home/nikki/Inverse Kinematic Heading Recovery/`
on DGX Spark (configured via `SPARK_HOST` env var or `--host`) with zero system-wide scatter.

Strict Spark safety invariants:
  - NEVER stops, restarts, or probes the `speech-to-text` container (port 8002).
  - `--stop-ai` stops ONLY LLM/DSH systemd units (`qwen38-*`, `opencode-web`).
  - Zero files placed outside `/home/nikki/Inverse Kinematic Heading Recovery/`.
  - Pure Python stdlib + pure ASCII + zero `to_delete/` imports.

Usage examples:
  C:\\Users\\manok\\anaconda3\\python.exe tools\\sync_to_spark.py --status
  C:\\Users\\manok\\anaconda3\\python.exe tools\\sync_to_spark.py --code-only
  C:\\Users\\manok\\anaconda3\\python.exe tools\\sync_to_spark.py --full
  C:\\Users\\manok\\anaconda3\\python.exe tools\\sync_to_spark.py --stop-ai --status
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import tarfile
import threading
import time
from typing import Any
import zipfile


TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
SLIMEVR_DIR = PROJ_ROOT.parent / "SlimeVR-Server"
DEFAULT_JAR = SLIMEVR_DIR / "dist" / "slimevr.jar"

DEFAULT_HOST = os.environ.get("SPARK_HOST", "").strip()
DEFAULT_REMOTE_DIR = os.environ.get(
    "SPARK_REMOTE_DIR", "/home/nikki/Inverse Kinematic Heading Recovery"
).strip()
DEFAULT_CPU_MASK = "1-9,11-19"

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=yes",
    "-o", "UpdateHostKeys=no",
    "-o", "ConnectTimeout=8",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
]

LLM_SYSTEMD_UNITS = (
    "qwen38-spark-ursu-proxy.service",
    "qwen38-spark-ursu.service",
    "qwen38-spark-velo-proxy.service",
    "qwen38-spark-velo.service",
    "qwen38-flash.service",
    "qwen38-keepalive.service",
    "qwen38-sglang.service",
    "qwen38-image.service",
    "opencode-web.service",
)

INCOMPRESSIBLE_SUFFIXES = (
    ".jar",
    ".zip",
    ".gz",
    ".bz2",
    ".xz",
    ".zst",
    ".lz4",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".mp4",
    ".mkv",
)
COMPRESS_MIN_BYTES = 256 * 1024
FRAME_CHUNK_BYTES = 1 << 20


_REMOTE_WORKER_SCRIPT = r"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import zipfile

ROOT = Path(sys.argv[1])
ROOT.mkdir(parents=True, exist_ok=True)
ROOT_RESOLVED = ROOT.resolve()
STDIN = sys.stdin.buffer
STDOUT = sys.stdout.buffer
STATE_PATH = ROOT / ".sync_state.json"

ALLOWED_LLM_UNITS = frozenset((
    "qwen38-spark-ursu-proxy.service",
    "qwen38-spark-ursu.service",
    "qwen38-spark-velo-proxy.service",
    "qwen38-spark-velo.service",
    "qwen38-flash.service",
    "qwen38-keepalive.service",
    "qwen38-sglang.service",
    "qwen38-image.service",
    "opencode-web.service",
))


def send_resp(obj):
    STDOUT.write((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))
    STDOUT.flush()


def load_state():
    if STATE_PATH.is_file():
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_state(state):
    tmp = ROOT / f".sync_state.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def safe_rel_target(rel):
    if not isinstance(rel, str) or not rel or "\\" in rel:
        raise ValueError(f"Invalid relative path: {rel!r}")
    p = PurePosixPath(rel)
    if p.is_absolute():
        raise ValueError(f"Absolute path rejected: {rel!r}")
    parts = [pt for pt in p.parts if pt not in ("", ".")]
    if not parts or any(pt == ".." or ":" in pt for pt in parts):
        raise ValueError(f"Unsafe path rejected: {rel!r}")
    target = (ROOT_RESOLVED.joinpath(*parts)).resolve()
    if not target.is_relative_to(ROOT_RESOLVED):
        raise ValueError(f"Path escapes root: {rel!r}")
    return target


class ChunkedFrameReader:
    def __init__(self, stream):
        self._s = stream
        self._rem = 0
        self._eof = False
        self._buf = bytearray()

    def _read_exact(self, n):
        out = bytearray()
        while len(out) < n:
            b = self._s.read(n - len(out))
            if not b:
                raise EOFError("Unexpected EOF in chunked tar stream")
            out.extend(b)
        return bytes(out)

    def read(self, size=-1):
        if size == 0:
            return b""
        if size is None or size < 0:
            parts = []
            while True:
                b = self.read(1 << 16)
                if not b:
                    break
                parts.append(b)
            return b"".join(parts)
        while not self._eof and len(self._buf) < size:
            if self._rem == 0:
                hdr = self._read_exact(4)
                n = struct.unpack(">I", hdr)[0]
                if n == 0:
                    self._eof = True
                    break
                self._rem = n
            want = min(self._rem, max(size - len(self._buf), 1 << 16))
            chunk = self._read_exact(want)
            self._buf.extend(chunk)
            self._rem -= len(chunk)
        if not self._buf:
            return b""
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out

    def drain(self):
        while not self._eof:
            if self._rem > 0:
                self._read_exact(self._rem)
                self._rem = 0
            else:
                hdr = self._read_exact(4)
                n = struct.unpack(">I", hdr)[0]
                if n == 0:
                    self._eof = True
                else:
                    self._rem = n


def run_cmd_capture(argv):
    try:
        proc = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except Exception as exc:
        return -1, "", str(exc)


def handle_inventory(req):
    paths = req.get("paths", [])
    hash_set = set(req.get("hash_paths", []))
    state = load_state()
    out = {}
    for rel in paths:
        try:
            p = safe_rel_target(rel)
        except ValueError:
            continue
        if not p.is_file():
            continue
        st = p.stat()
        rec = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
        if rel in hash_set:
            h = hashlib.sha256()
            with p.open("rb") as f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        break
                    h.update(b)
            rec["sha256"] = h.hexdigest()
        out[rel] = rec
    return {"ok": True, "files": out, "state": state}


def handle_recv_tar(req):
    codec = req.get("codec", "raw")
    if codec not in ("raw", "gz"):
        raise ValueError(f"Unsupported codec: {codec!r}")
    mode = "r|gz" if codec == "gz" else "r|"
    reader = ChunkedFrameReader(STDIN)
    extracted = 0
    err = None
    try:
        with tarfile.open(fileobj=reader, mode=mode) as tar:
            for member in tar:
                if member.isdir():
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise ValueError(f"Non-regular tar member rejected: {member.name!r}")
                target = safe_rel_target(member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                src_f = tar.extractfile(member)
                if src_f is None:
                    raise ValueError(f"Could not read tar member: {member.name!r}")
                tmp_path = target.parent / f".{target.name}.sync_tmp.{os.getpid()}"
                try:
                    with src_f, tmp_path.open("wb") as out_f:
                        while True:
                            chunk = src_f.read(1 << 20)
                            if not chunk:
                                break
                            out_f.write(chunk)
                    if os.name != "nt" and member.mode:
                        try:
                            os.chmod(tmp_path, member.mode & 0o777)
                        except OSError:
                            pass
                    os.replace(tmp_path, target)
                except Exception:
                    try:
                        if tmp_path.exists():
                            tmp_path.unlink()
                    except OSError:
                        pass
                    raise
                extracted += 1
    except Exception as exc:
        err = exc
    finally:
        reader.drain()

    if err is not None:
        raise err

    sent_items = req.get("sent", [])
    if sent_items:
        st = load_state()
        for item in sent_items:
            rel = item["rel"]
            p = safe_rel_target(rel)
            if not p.is_file():
                raise RuntimeError(f"Expected extracted file missing: {rel}")
            ps = p.stat()
            if int(ps.st_size) != int(item["size"]):
                raise RuntimeError(
                    f"Extracted size mismatch for {rel}: got {ps.st_size}, expected {item['size']}"
                )
            st[rel] = {
                "size": int(ps.st_size),
                "local_mtime_ns": int(item["local_mtime_ns"]),
                "remote_mtime_ns": int(ps.st_mtime_ns),
            }
        save_state(st)
    return {"ok": True, "extracted": extracted}


def handle_update_state(req):
    entries = req.get("entries", [])
    if entries:
        st = load_state()
        for item in entries:
            rel = item["rel"]
            p = safe_rel_target(rel)
            if not p.is_file():
                continue
            ps = p.stat()
            if int(ps.st_size) != int(item["size"]):
                continue
            st[rel] = {
                "size": int(ps.st_size),
                "local_mtime_ns": int(item["local_mtime_ns"]),
                "remote_mtime_ns": int(ps.st_mtime_ns),
            }
        save_state(st)
    return {"ok": True, "updated": len(entries)}


def handle_stop_ai(req):
    units = req.get("units", [])
    lines = []
    stopped = 0
    for u in units:
        if u not in ALLOWED_LLM_UNITS:
            raise ValueError(f"Refusing to stop non-allowlisted unit: {u!r}")
        rc, _, _ = run_cmd_capture(["systemctl", "is-active", "--quiet", u])
        if rc == 0:
            lines.append(f"Stopping LLM/DSH unit: {u}")
            rc_stop, out_s, err_s = run_cmd_capture(["sudo", "-n", "/usr/bin/systemctl", "stop", u])
            if rc_stop != 0:
                raise RuntimeError(f"Failed stopping {u} (rc={rc_stop}): {out_s} {err_s}".strip())
            stopped += 1
    lines.append(f"Stopped {stopped} active LLM/DSH unit(s).")
    lines.append("Speech-to-text container check (NEVER touched):")
    rc_dk, out_dk, _ = run_cmd_capture([
        "docker", "ps",
        "--filter", "name=^/speech-to-text$",
        "--format", "  {{.Names}} | {{.Status}} | {{.Ports}}",
    ])
    if rc_dk == 0 and out_dk.strip():
        lines.append(out_dk.rstrip())
    else:
        lines.append("  (docker check unavailable or container not listed)")
    return {"ok": True, "stopped": stopped, "output": "\n".join(lines)}


def _fmt_gib(n_bytes):
    return f"{n_bytes / (1024 ** 3):.2f} GiB"


def handle_status(req):
    host_label = req.get("host_label", socket.gethostname())
    cpu_mask = req.get("cpu_mask", "1-9,11-19")
    units = [u for u in req.get("units", []) if u in ALLOWED_LLM_UNITS]
    lines = [
        f"=== DGX Spark Telemetry ({host_label}) ===",
        f"Host       : {socket.gethostname()} ({platform.machine()}, kernel {platform.release()})",
        f"CPU Cores  : {os.cpu_count() or 0} total (recommended compute mask: taskset -c {cpu_mask}, max 18 workers)",
    ]

    rc_free, out_free, _ = run_cmd_capture(["free", "-h"])
    mem_line = None
    if rc_free == 0:
        for ln in out_free.splitlines():
            if ln.startswith("Mem:"):
                parts = ln.split()
                if len(parts) >= 7:
                    mem_line = f"Memory     : {parts[6]} available / {parts[1]} total ({parts[2]} used)"
                break
    if mem_line is None:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            kv = {}
            for ln in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    toks = v.strip().split()
                    if toks and toks[0].isdigit():
                        kv[k.strip()] = int(toks[0]) * 1024
            tot = kv.get("MemTotal", 0)
            avail = kv.get("MemAvailable", 0)
            if tot > 0:
                mem_line = (
                    f"Memory     : {_fmt_gib(avail)} available / {_fmt_gib(tot)} total "
                    f"({_fmt_gib(max(0, tot - avail))} used)"
                )
    if mem_line is None:
        mem_line = "Memory     : unavailable"
    lines.append(mem_line)

    try:
        du = shutil.disk_usage(ROOT if ROOT.exists() else Path("/"))
        pct = (100.0 * du.used / du.total) if du.total > 0 else 0.0
        lines.append(
            f"Disk       : {_fmt_gib(du.free)} free / {_fmt_gib(du.total)} total ({pct:.1f}% used)"
        )
    except OSError:
        lines.append("Disk       : unavailable")

    rc_gpu, out_gpu, _ = run_cmd_capture([
        "nvidia-smi",
        "--query-gpu=name,driver_version,temperature.gpu,utilization.gpu,memory.free,memory.total",
        "--format=csv,noheader",
    ])
    if rc_gpu == 0 and out_gpu.strip():
        g0 = [x.strip() for x in out_gpu.strip().splitlines()[0].split(",")]
        if len(g0) >= 6:
            mem_sfx = ""
            if "N/A" not in g0[4] and "N/A" not in g0[5]:
                mem_sfx = f", mem {g0[4]} free / {g0[5]}"
            lines.append(
                f"GPU        : {g0[0]} (driver {g0[1]}, temp {g0[2]}C, util {g0[3]}{mem_sfx})"
            )
        else:
            lines.append(f"GPU        : {out_gpu.strip().splitlines()[0]}")
    else:
        lines.append("GPU        : unavailable")

    venv_py = ROOT / ".venv" / "bin" / "python"
    if venv_py.is_file():
        probe_code = "\n".join((
            "import importlib.metadata as m, platform",
            "parts = ['python=' + platform.python_version()]",
            "for pkg in ('numpy', 'scipy'):",
            "    try:",
            "        parts.append(pkg + '=' + m.version(pkg))",
            "    except Exception:",
            "        pass",
            "print(' '.join(parts))",
        ))
        rc_py, out_py, _ = run_cmd_capture([str(venv_py), "-c", probe_code])
        if rc_py == 0 and out_py.strip():
            lines.append(f"Python Venv: {out_py.strip()} ({ROOT / '.venv'})")
        else:
            lines.append(f"Python Venv: present at {ROOT / '.venv'}")
    else:
        lines.append(f"Python Venv: NOT FOUND at {ROOT / '.venv'}")

    jdk_java = ROOT / ".tooling" / "jdk17" / "bin" / "java"
    if jdk_java.is_file():
        rc_j, out_j, err_j = run_cmd_capture([str(jdk_java), "-version"])
        first = ((err_j or out_j).strip().splitlines() or ["unknown"])[0]
        lines.append(f"PortableJDK: {first} ({ROOT / '.tooling' / 'jdk17'})")
    else:
        lines.append(f"PortableJDK: NOT FOUND at {ROOT / '.tooling' / 'jdk17'}")

    jar_path = ROOT / "dist" / "slimevr.jar"
    if jar_path.is_file():
        has_shark = False
        try:
            with zipfile.ZipFile(jar_path, "r") as zf:
                zf.getinfo("dev/slimevr/tracking/processor/ik/BackgroundReferenceEstimator.class")
                has_shark = True
        except Exception:
            has_shark = False
        w_note = (
            "SHARK IK classes OK"
            if has_shark
            else "MISSING SHARK IK classes"
        )
        lines.append(
            f"SlimeVR JAR: {jar_path.stat().st_size / (1024 ** 2):.2f} MB ({w_note}, {jar_path})"
        )
    else:
        lines.append(f"SlimeVR JAR: NOT FOUND at {jar_path}")

    rc_s2t, out_s2t, _ = run_cmd_capture([
        "docker", "ps",
        "--filter", "name=^/speech-to-text$",
        "--format", "{{.Names}} | {{.Status}} | {{.Ports}}",
    ])
    lines.append(f"Speech2Text: {out_s2t.strip() if rc_s2t == 0 and out_s2t.strip() else 'unavailable'}")

    active_ai = []
    for u in units:
        rc_u, _, _ = run_cmd_capture(["systemctl", "is-active", "--quiet", u])
        if rc_u == 0:
            active_ai.append(u)
    lines.append(
        "Active AI  : " + (" ".join(active_ai) if active_ai else "none (all LLM/DSH units stopped)")
    )

    if ROOT.is_dir():
        lines.append(f"Workspace  : {ROOT}")
        entries = sorted(p for p in ROOT.iterdir() if not p.name.startswith("."))
        if entries:
            rc_du, out_du, _ = run_cmd_capture(["du", "-sh", *(str(p) for p in entries)])
            if rc_du == 0 and out_du.strip():
                for ln in out_du.strip().splitlines():
                    lines.append("  " + ln)

    return {"ok": True, "output": "\n".join(lines)}


def main_loop():
    while True:
        raw_line = STDIN.readline()
        if not raw_line:
            break
        try:
            req = json.loads(raw_line.decode("utf-8"))
        except Exception as exc:
            send_resp({"ok": False, "error": f"Invalid JSON request: {exc}"})
            break
        op = req.get("op")
        try:
            if op == "hello":
                send_resp({"ok": True, "root": str(ROOT_RESOLVED)})
            elif op == "inventory":
                send_resp(handle_inventory(req))
            elif op == "recv_tar":
                send_resp(handle_recv_tar(req))
            elif op == "update_state":
                send_resp(handle_update_state(req))
            elif op == "stop_ai":
                send_resp(handle_stop_ai(req))
            elif op == "status":
                send_resp(handle_status(req))
            elif op == "quit":
                send_resp({"ok": True})
                break
            else:
                send_resp({"ok": False, "error": f"Unknown op: {op!r}"})
        except Exception as exc:
            send_resp({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            if op == "recv_tar":
                break


main_loop()
"""


class _ChunkedFrameWriter:
    """Streaming length-prefixed binary frame writer for persistent SSH tar transfers."""

    def __init__(self, stream: Any) -> None:
        self._s = stream
        self.wire_bytes = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        if not data:
            return 0
        mv = memoryview(data)
        total = len(mv)
        off = 0
        while off < total:
            part = mv[off : off + FRAME_CHUNK_BYTES]
            self._s.write(struct.pack(">I", len(part)))
            self._s.write(part)
            self.wire_bytes += len(part)
            off += len(part)
        return total

    def flush(self) -> None:
        self._s.flush()

    def finish(self) -> None:
        self._s.write(b"\x00\x00\x00\x00")
        self._s.flush()


class _PersistentSparkSession:
    """Single bidirectional SSH Python worker session (Windows OpenSSH 9.5p2 safe).

    Replaces multiple sequential `ssh` handshakes with one persistent `Popen`
    running `_REMOTE_WORKER_SCRIPT`, supporting JSON request/response ops and
    streaming length-prefixed tar transfers (`raw` or `gzip -1`).
    """

    def __init__(
        self,
        host: str,
        remote_dir: str,
        cmd_override: list[str] | None = None,
    ) -> None:
        self.host = host
        self.remote_dir = remote_dir
        self._cmd_override = list(cmd_override) if cmd_override is not None else None
        self._proc: subprocess.Popen[bytes] | None = None
        self._broken = False
        self._stderr_chunks: list[bytes] = []
        self._stderr_bytes = 0
        self._stderr_thread: threading.Thread | None = None

    def _build_cmd(self) -> list[str]:
        if self._cmd_override is not None:
            return list(self._cmd_override)
        b64 = base64.b64encode(_REMOTE_WORKER_SCRIPT.encode("ascii")).decode("ascii")
        # Single-quoted bootstrap + pure base64 argv[2] avoids Win32 CreateProcess quote issues.
        remote_cmd = (
            "python3 -u -c 'import base64,sys;exec(base64.b64decode(sys.argv[2]))' "
            f"{shlex.quote(self.remote_dir)} {b64}"
        )
        return ["ssh", *SSH_OPTS, self.host, remote_cmd]

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                if self._stderr_bytes < 65536:
                    keep = chunk[: 65536 - self._stderr_bytes]
                    self._stderr_chunks.append(keep)
                    self._stderr_bytes += len(keep)
        except Exception:
            pass

    def _stderr_text(self) -> str:
        return b"".join(self._stderr_chunks).decode("utf-8", errors="replace").strip()

    def open(self) -> _PersistentSparkSession:
        if self._proc is not None:
            return self
        cmd = self._build_cmd()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self._proc.stderr is not None
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(self._proc.stderr,),
            daemon=True,
        )
        self._stderr_thread.start()
        try:
            resp = self.request({"op": "hello"})
            if not resp.get("ok"):
                raise RuntimeError(f"Persistent worker hello failed: {resp}")
        except Exception:
            self.close()
            raise
        return self

    def __enter__(self) -> _PersistentSparkSession:
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _read_resp(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            self._broken = True
            rc = self._proc.poll()
            if rc is None:
                try:
                    rc = self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    rc = None
            err = self._stderr_text()
            raise RuntimeError(
                f"Persistent Spark worker closed unexpectedly (rc={rc})"
                + (f":\n{err}" if err else "")
            )
        return json.loads(line.decode("utf-8"))

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Persistent Spark session is not open.")
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self._proc.stdin.write(raw)
            self._proc.stdin.flush()
        except OSError:
            self._broken = True
            raise
        resp = self._read_resp()
        if not resp.get("ok"):
            err = resp.get("error", "unknown remote error")
            stderr_txt = self._stderr_text()
            raise RuntimeError(
                f"Remote op {payload.get('op')!r} failed: {err}"
                + (f"\nstderr: {stderr_txt}" if stderr_txt else "")
            )
        return resp

    def send_tar_batch(
        self,
        rels: list[str],
        local_items: dict[str, dict[str, Any]],
        codec: str,
    ) -> tuple[int, dict[str, Any]]:
        """Stream a tar batch (`raw` or `gz` level 1) and atomically update remote state."""
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Persistent Spark session is not open.")
        if codec not in ("raw", "gz"):
            raise ValueError(f"Unsupported codec: {codec!r}")
        header = {
            "op": "recv_tar",
            "codec": codec,
            "sent": [
                {
                    "rel": rel,
                    "size": local_items[rel]["size"],
                    "local_mtime_ns": local_items[rel]["mtime_ns"],
                }
                for rel in rels
            ],
        }
        try:
            self._proc.stdin.write(
                (json.dumps(header, separators=(",", ":")) + "\n").encode("utf-8")
            )
        except OSError:
            self._broken = True
            raise
        writer = _ChunkedFrameWriter(self._proc.stdin)
        try:
            if codec == "gz":
                with gzip.GzipFile(fileobj=writer, mode="wb", compresslevel=1) as gz_out:
                    with tarfile.open(fileobj=gz_out, mode="w|", dereference=True) as tar:
                        for rel in rels:
                            lp = local_items[rel]["local_path"]
                            tar.add(lp, arcname=rel, recursive=False)
            else:
                with tarfile.open(fileobj=writer, mode="w|", dereference=True) as tar:
                    for rel in rels:
                        lp = local_items[rel]["local_path"]
                        tar.add(lp, arcname=rel, recursive=False)
        except Exception:
            self._broken = True
            try:
                writer.finish()
            except OSError:
                pass
            raise
        try:
            writer.finish()
        except OSError:
            self._broken = True
            raise
        resp = self._read_resp()
        if not resp.get("ok"):
            self._broken = True
            err = resp.get("error", "unknown tar error")
            stderr_txt = self._stderr_text()
            raise RuntimeError(
                f"Remote tar transfer ({codec}) failed: {err}"
                + (f"\nstderr: {stderr_txt}" if stderr_txt else "")
            )
        return writer.wire_bytes, resp

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if not self._broken and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(b'{"op":"quit"}\n')
                    proc.stdin.flush()
                except OSError:
                    pass
                try:
                    if proc.stdout is not None:
                        proc.stdout.readline()
                except OSError:
                    pass
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)
                self._stderr_thread = None
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass


def _ssh(host: str, remote_cmd: str, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["ssh", *SSH_OPTS, host, remote_cmd], **kwargs)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_SKIP_DIR_PARTS = frozenset(("__pycache__", ".pytest_cache", "to_delete"))
_SKIP_SUFFIXES = (".pyc", ".pyo")


def _should_skip_rel(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        if part in _SKIP_DIR_PARTS or part.endswith(_SKIP_SUFFIXES):
            return True
    return False


def _is_incompressible(rel: str) -> bool:
    return rel.lower().endswith(INCOMPRESSIBLE_SUFFIXES)


def _plan_transfer_batches(
    to_send: list[str],
    local_items: dict[str, dict[str, Any]],
) -> list[tuple[str, list[str]]]:
    """Partition changed files into (codec, rels) batches.

    Compressible non-.jar payloads > 256 KB stream with gzip level 1; `.jar`
    and already-compressed files always stream raw to avoid wasted CPU.
    """
    if not to_send:
        return []
    comp_rels = [r for r in to_send if not _is_incompressible(r)]
    raw_rels = [r for r in to_send if _is_incompressible(r)]
    comp_bytes = sum(local_items[r]["size"] for r in comp_rels)
    if comp_rels and comp_bytes > COMPRESS_MIN_BYTES:
        batches: list[tuple[str, list[str]]] = [("gz", comp_rels)]
        if raw_rels:
            batches.append(("raw", raw_rels))
        return batches
    return [("raw", list(to_send))]


def collect_local_manifest(include_full: bool, *, skip_jar: bool = False) -> dict[str, dict[str, Any]]:
    """Collect relative posix target -> local metadata for selected sync scope."""
    items: dict[str, dict[str, Any]] = {}

    def add_tree(
        src_root: Path,
        dst_prefix: str,
        allowed_suffixes: tuple[str, ...] | None = None,
        always_hash: bool = False,
    ) -> None:
        if not src_root.is_dir():
            raise FileNotFoundError(f"Missing source directory: {src_root}")
        for p in sorted(src_root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_root)
            if _should_skip_rel(rel.parts):
                continue
            if allowed_suffixes is not None and not any(
                p.name.endswith(sfx) for sfx in allowed_suffixes
            ):
                continue
            dst_rel = f"{dst_prefix}/{rel.as_posix()}"
            st = p.stat()
            items[dst_rel] = {
                "local_path": p,
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
                "always_hash": always_hash,
            }

    # (size, mtime_ns) fast-path by default; pass --verify-hashes for full SHA-256 check.
    add_tree(TOOLS_DIR, "tools", always_hash=False)
    add_tree(PROJ_ROOT / "etalon", "etalon", always_hash=False)
    pyproject_path = PROJ_ROOT / "pyproject.toml"
    if pyproject_path.is_file():
        pp_st = pyproject_path.stat()
        items["pyproject.toml"] = {
            "local_path": pyproject_path,
            "size": int(pp_st.st_size),
            "mtime_ns": int(pp_st.st_mtime_ns),
            "always_hash": False,
        }

    if skip_jar:
        print("[sync] Skipping slimevr.jar (--skip-jar)")
    else:
        if not DEFAULT_JAR.is_file():
            raise FileNotFoundError(f"Missing SlimeVR jar: {DEFAULT_JAR}")
        try:
            with zipfile.ZipFile(DEFAULT_JAR, "r") as zf:
                zf.getinfo("dev/slimevr/tracking/processor/ik/BackgroundReferenceEstimator.class")
        except (OSError, KeyError, zipfile.BadZipFile) as exc:
            raise FileNotFoundError(
                f"SlimeVR jar is missing SHARK IK classes (BackgroundReferenceEstimator.class): {DEFAULT_JAR}"
            ) from exc
        jar_st = DEFAULT_JAR.stat()
        items["dist/slimevr.jar"] = {
            "local_path": DEFAULT_JAR,
            "size": int(jar_st.st_size),
            "mtime_ns": int(jar_st.st_mtime_ns),
            "always_hash": False,
        }

    if include_full:
        add_tree(
            PROJ_ROOT / "sessions_highrate",
            "sessions_highrate",
            allowed_suffixes=(".slimebin", ".meta.json", "_resets.jsonl"),
            always_hash=False,
        )
        add_tree(PROJ_ROOT / "data" / "cmu_mocap", "data/cmu_mocap", always_hash=False)

    return items


def query_remote_inventory(
    host: str,
    remote_dir: str,
    rel_paths: list[str],
    always_hash_paths: set[str],
    *,
    session: _PersistentSparkSession | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Query Spark for existing file stats, cached state, and optional SHA-256 hashes."""
    if session is not None:
        resp = session.request({
            "op": "inventory",
            "paths": rel_paths,
            "hash_paths": sorted(always_hash_paths),
        })
        return resp["files"], resp["state"]

    with _PersistentSparkSession(host, remote_dir) as own_session:
        resp = own_session.request({
            "op": "inventory",
            "paths": rel_paths,
            "hash_paths": sorted(always_hash_paths),
        })
        return resp["files"], resp["state"]


def sync_to_spark(
    host: str,
    remote_dir: str,
    include_full: bool,
    verify_hashes: bool,
    dry_run: bool,
    *,
    session: _PersistentSparkSession | None = None,
    local_items: dict[str, dict[str, Any]] | None = None,
    skip_jar: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mode_label = "full" if include_full else "code-only"
    if local_items is not None:
        items = dict(local_items)
        if skip_jar:
            print("[sync] Skipping slimevr.jar (--skip-jar)")
            items.pop("dist/slimevr.jar", None)
    else:
        items = collect_local_manifest(include_full=include_full, skip_jar=skip_jar)
    always_hash_set = {k for k, v in items.items() if v.get("always_hash") or verify_hashes}

    own_session: _PersistentSparkSession | None = None
    active_session = session
    if active_session is None:
        own_session = _PersistentSparkSession(host, remote_dir).open()
        active_session = own_session

    try:
        remote_files, remote_state = query_remote_inventory(
            host,
            remote_dir,
            list(items.keys()),
            always_hash_set,
            session=active_session,
        )

        to_send: list[str] = []
        verified_state_refresh: list[dict[str, Any]] = []

        for rel, meta in items.items():
            rinfo = remote_files.get(rel)
            if rinfo is None:
                to_send.append(rel)
                continue
            if rinfo["size"] != meta["size"]:
                to_send.append(rel)
                continue
            if rel in always_hash_set:
                lhash = _sha256_file(meta["local_path"])
                meta["sha256"] = lhash
                if rinfo.get("sha256") != lhash:
                    to_send.append(rel)
                else:
                    cached = remote_state.get(rel)
                    if (
                        cached is None
                        or cached.get("size") != meta["size"]
                        or cached.get("local_mtime_ns") != meta["mtime_ns"]
                        or cached.get("remote_mtime_ns") != rinfo["mtime_ns"]
                    ):
                        verified_state_refresh.append({
                            "rel": rel,
                            "size": meta["size"],
                            "local_mtime_ns": meta["mtime_ns"],
                        })
            else:
                cached = remote_state.get(rel)
                if (
                    cached is None
                    or cached.get("size") != meta["size"]
                    or cached.get("local_mtime_ns") != meta["mtime_ns"]
                    or cached.get("remote_mtime_ns") != rinfo["mtime_ns"]
                ):
                    to_send.append(rel)

        send_bytes = sum(items[r]["size"] for r in to_send)
        total_bytes = sum(v["size"] for v in items.values())
        print(
            f"[SyncSpark:{mode_label}] scanned={len(items)} files ({total_bytes / (1024 ** 2):.2f} MB) | "
            f"changed/new={len(to_send)} files ({send_bytes / (1024 ** 2):.2f} MB)"
        )

        if dry_run:
            for rel in to_send[:25]:
                print(f"  [dry-run] {rel} ({items[rel]['size']} B)")
            if len(to_send) > 25:
                print(f"  ... and {len(to_send) - 25} more file(s)")
            return {
                "mode": mode_label,
                "scanned": len(items),
                "changed": len(to_send),
                "sent": 0,
                "sent_bytes": 0,
                "wire_bytes": 0,
                "dry_run": True,
            }

        wire_bytes_total = 0
        batch_summary: list[dict[str, Any]] = []
        if to_send:
            t_tx0 = time.perf_counter()
            batches = _plan_transfer_batches(to_send, items)
            for codec, batch_rels in batches:
                w_bytes, _ = active_session.send_tar_batch(batch_rels, items, codec=codec)
                wire_bytes_total += w_bytes
                batch_summary.append({
                    "codec": codec,
                    "files": len(batch_rels),
                    "raw_bytes": sum(items[r]["size"] for r in batch_rels),
                    "wire_bytes": w_bytes,
                })
            dt_tx = max(time.perf_counter() - t_tx0, 1e-6)
            mb_raw = send_bytes / (1024 ** 2)
            mb_wire = wire_bytes_total / (1024 ** 2)
            codecs_used = "+".join(b["codec"] for b in batch_summary)
            print(
                f"[SyncSpark:{mode_label}] transferred {mb_raw:.2f} MB raw "
                f"({mb_wire:.2f} MB wire, {codecs_used}) in {dt_tx:.2f}s ({mb_raw / dt_tx:.2f} MB/s)"
            )
        else:
            print(f"[SyncSpark:{mode_label}] already up to date (0 bytes transferred).")

        if verified_state_refresh:
            active_session.request({"op": "update_state", "entries": verified_state_refresh})

        elapsed = time.perf_counter() - t0
        print(f"[SyncSpark:{mode_label}] done in {elapsed:.2f}s -> {host}:{remote_dir}")
        return {
            "mode": mode_label,
            "scanned": len(items),
            "sent": len(to_send),
            "sent_bytes": send_bytes,
            "wire_bytes": wire_bytes_total,
            "batches": batch_summary,
            "elapsed_s": elapsed,
        }
    finally:
        if own_session is not None:
            own_session.close()


def stop_spark_ai(
    host: str,
    *,
    remote_dir: str = DEFAULT_REMOTE_DIR,
    session: _PersistentSparkSession | None = None,
) -> None:
    """Stop ONLY Spark LLM/DSH systemd units while verifying speech-to-text remains healthy."""
    own_session: _PersistentSparkSession | None = None
    active_session = session
    if active_session is None:
        own_session = _PersistentSparkSession(host, remote_dir).open()
        active_session = own_session
    try:
        resp = active_session.request({
            "op": "stop_ai",
            "units": list(LLM_SYSTEMD_UNITS),
        })
        print(resp.get("output", "").strip())
    finally:
        if own_session is not None:
            own_session.close()


def print_spark_status(
    host: str,
    remote_dir: str,
    *,
    session: _PersistentSparkSession | None = None,
) -> None:
    """Query and print Spark CPU, RAM, GPU, disk, speech-to-text health, and synced workspace sizes."""
    own_session: _PersistentSparkSession | None = None
    active_session = session
    if active_session is None:
        own_session = _PersistentSparkSession(host, remote_dir).open()
        active_session = own_session
    try:
        resp = active_session.request({
            "op": "status",
            "host_label": host,
            "cpu_mask": DEFAULT_CPU_MASK,
            "units": list(LLM_SYSTEMD_UNITS),
        })
        print(resp.get("output", "").strip())
    finally:
        if own_session is not None:
            own_session.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Sync SlimeVR IK workspace from Windows to DGX Spark and manage Spark compute safety."
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--code-only",
        action="store_true",
        help="Fast incremental sync of tools/, etalon/, pyproject.toml, and SlimeVR-Server/dist/slimevr.jar.",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Full sync including sessions_highrate/ (.slimebin/.meta.json/_resets.jsonl) and data/cmu_mocap/.",
    )
    ap.add_argument(
        "--stop-ai",
        action="store_true",
        help="Stop ONLY Spark LLM/DSH systemd units (never touches speech-to-text container / port 8002).",
    )
    ap.add_argument(
        "--status",
        action="store_true",
        help="Report Spark RAM, GPU, disk, CPU, active AI units, and speech-to-text health.",
    )
    ap.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Force SHA-256 verification on all files (bypassing size+mtime fast-path).",
    )
    ap.add_argument(
        "--skip-jar",
        action="store_true",
        help="Skip syncing SlimeVR-Server/dist/slimevr.jar (preserve remote JAR).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Show files that would be transferred without sending anything.",
    )
    ap.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="SSH target (default: SPARK_HOST environment variable)",
    )
    ap.add_argument(
        "--remote-dir",
        default=DEFAULT_REMOTE_DIR,
        help=f"Spark project directory (default: {DEFAULT_REMOTE_DIR})",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.host:
        raise SystemExit(
            "ERROR: Spark SSH target not set. Set the SPARK_HOST environment variable "
            "(e.g. user@host) or pass --host."
        )
    did_action = False

    # Reuse ONE persistent bidirectional SSH session across all requested actions.
    with _PersistentSparkSession(args.host, args.remote_dir) as session:
        if args.stop_ai:
            stop_spark_ai(args.host, remote_dir=args.remote_dir, session=session)
            did_action = True

        if args.full or args.code_only:
            sync_to_spark(
                host=args.host,
                remote_dir=args.remote_dir,
                include_full=args.full,
                verify_hashes=args.verify_hashes,
                dry_run=args.dry_run,
                session=session,
                skip_jar=args.skip_jar,
            )
            did_action = True

        if args.status or not did_action:
            print_spark_status(args.host, args.remote_dir, session=session)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
