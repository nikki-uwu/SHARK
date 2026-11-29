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
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import tarfile
import time
from typing import Any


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


def _should_skip_rel(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        if part == "__pycache__" or part.endswith(".pyc"):
            return True
    return False


def collect_local_manifest(include_full: bool) -> dict[str, dict[str, Any]]:
    """Collect relative posix target -> local metadata for selected sync scope."""
    items: dict[str, dict[str, Any]] = {}

    def add_tree(src_root: Path, dst_prefix: str, allowed_suffixes: tuple[str, ...] | None = None,
                 always_hash: bool = False) -> None:
        if not src_root.is_dir():
            raise FileNotFoundError(f"Missing source directory: {src_root}")
        for p in sorted(src_root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_root)
            if _should_skip_rel(rel.parts):
                continue
            if allowed_suffixes is not None and not any(p.name.endswith(sfx) for sfx in allowed_suffixes):
                continue
            dst_rel = f"{dst_prefix}/{rel.as_posix()}"
            st = p.stat()
            items[dst_rel] = {
                "local_path": p,
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
                "always_hash": always_hash,
            }

    add_tree(TOOLS_DIR, "tools", always_hash=True)
    add_tree(PROJ_ROOT / "etalon", "etalon", always_hash=True)

    if not DEFAULT_JAR.is_file():
        raise FileNotFoundError(f"Missing SlimeVR jar: {DEFAULT_JAR}")
    jar_st = DEFAULT_JAR.stat()
    items["dist/slimevr.jar"] = {
        "local_path": DEFAULT_JAR,
        "size": int(jar_st.st_size),
        "mtime_ns": int(jar_st.st_mtime_ns),
        "always_hash": True,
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


def query_remote_inventory(host: str, remote_dir: str, rel_paths: list[str],
                           always_hash_paths: set[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Query Spark for existing file stats, cached hashes, and exact hashes for code files."""
    req = json.dumps({"paths": rel_paths, "hash_paths": sorted(always_hash_paths)}).encode("utf-8")
    py_script = (
        "import hashlib, json, os, sys\n"
        "from pathlib import Path\n"
        "root = Path(sys.argv[1])\n"
        "root.mkdir(parents=True, exist_ok=True)\n"
        "req = json.loads(sys.stdin.buffer.read().decode('utf-8'))\n"
        "state_path = root / '.sync_state.json'\n"
        "state = {}\n"
        "if state_path.is_file():\n"
        "    try:\n"
        "        state = json.loads(state_path.read_text(encoding='utf-8'))\n"
        "    except Exception:\n"
        "        state = {}\n"
        "hash_set = set(req['hash_paths'])\n"
        "out = {}\n"
        "for rel in req['paths']:\n"
        "    p = root / rel\n"
        "    if not p.is_file():\n"
        "        continue\n"
        "    st = p.stat()\n"
        "    rec = {'size': int(st.st_size), 'mtime_ns': int(st.st_mtime_ns)}\n"
        "    if rel in hash_set:\n"
        "        h = hashlib.sha256()\n"
        "        with p.open('rb') as f:\n"
        "            while True:\n"
        "                b = f.read(1 << 20)\n"
        "                if not b:\n"
        "                    break\n"
        "                h.update(b)\n"
        "        rec['sha256'] = h.hexdigest()\n"
        "    out[rel] = rec\n"
        "print(json.dumps({'files': out, 'state': state}))\n"
    )
    cmd = f"python3 -c {shlex.quote(py_script)} {shlex.quote(remote_dir)}"
    proc = _ssh(host, cmd, input=req, capture_output=True, check=True)
    data = json.loads(proc.stdout.decode("utf-8"))
    return data["files"], data["state"]


def sync_to_spark(host: str, remote_dir: str, include_full: bool, verify_hashes: bool,
                  dry_run: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    mode_label = "full" if include_full else "code-only"
    local_items = collect_local_manifest(include_full=include_full)
    always_hash_set = {k for k, v in local_items.items() if v["always_hash"] or verify_hashes}

    remote_files, remote_state = query_remote_inventory(
        host, remote_dir, list(local_items.keys()), always_hash_set
    )

    to_send: list[str] = []
    unchanged_state: dict[str, dict[str, Any]] = dict(remote_state)

    for rel, meta in local_items.items():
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
                to_send.append(rel)

    send_bytes = sum(local_items[r]["size"] for r in to_send)
    total_bytes = sum(v["size"] for v in local_items.values())
    print(
        f"[SyncSpark:{mode_label}] scanned={len(local_items)} files ({total_bytes / (1024 ** 2):.2f} MB) | "
        f"changed/new={len(to_send)} files ({send_bytes / (1024 ** 2):.2f} MB)"
    )

    if dry_run:
        for rel in to_send[:25]:
            print(f"  [dry-run] {rel} ({local_items[rel]['size']} B)")
        if len(to_send) > 25:
            print(f"  ... and {len(to_send) - 25} more file(s)")
        return {"mode": mode_label, "scanned": len(local_items), "sent": 0, "dry_run": True}

    if to_send:
        t_tx0 = time.perf_counter()
        cmd = f"mkdir -p {shlex.quote(remote_dir)} && tar -xf - -C {shlex.quote(remote_dir)}"
        with subprocess.Popen(["ssh", *SSH_OPTS, host, cmd], stdin=subprocess.PIPE) as proc:
            assert proc.stdin is not None
            with tarfile.open(fileobj=proc.stdin, mode="w|", dereference=True) as tar:
                for rel in to_send:
                    lp = local_items[rel]["local_path"]
                    tar.add(lp, arcname=rel, recursive=False)
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"tar stream over SSH failed with rc={rc}")
        dt_tx = max(time.perf_counter() - t_tx0, 1e-6)
        mb_tx = send_bytes / (1024 ** 2)
        print(f"[SyncSpark:{mode_label}] transferred {mb_tx:.2f} MB in {dt_tx:.2f}s ({mb_tx / dt_tx:.2f} MB/s)")

        # Record updated remote stat + local mtime in .sync_state.json for fast subsequent syncs
        update_req = json.dumps({
            "sent": [
                {"rel": rel, "size": local_items[rel]["size"], "local_mtime_ns": local_items[rel]["mtime_ns"]}
                for rel in to_send
            ]
        }).encode("utf-8")
        py_update = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "root = Path(sys.argv[1])\n"
            "req = json.loads(sys.stdin.buffer.read().decode('utf-8'))\n"
            "sp = root / '.sync_state.json'\n"
            "st = json.loads(sp.read_text(encoding='utf-8')) if sp.is_file() else {}\n"
            "for item in req['sent']:\n"
            "    p = root / item['rel']\n"
            "    if p.is_file():\n"
            "        ps = p.stat()\n"
            "        st[item['rel']] = {'size': int(ps.st_size), 'local_mtime_ns': item['local_mtime_ns'], 'remote_mtime_ns': int(ps.st_mtime_ns)}\n"
            "sp.write_text(json.dumps(st, indent=2) + '\\n', encoding='utf-8')\n"
        )
        _ssh(host, f"python3 -c {shlex.quote(py_update)} {shlex.quote(remote_dir)}", input=update_req, check=True)
    else:
        print(f"[SyncSpark:{mode_label}] already up to date (0 bytes transferred).")

    elapsed = time.perf_counter() - t0
    print(f"[SyncSpark:{mode_label}] done in {elapsed:.2f}s -> {host}:{remote_dir}")
    return {"mode": mode_label, "scanned": len(local_items), "sent": len(to_send), "sent_bytes": send_bytes, "elapsed_s": elapsed}


def stop_spark_ai(host: str) -> None:
    """Stop ONLY Spark LLM/DSH systemd units while verifying speech-to-text remains healthy."""
    units_str = " ".join(shlex.quote(u) for u in LLM_SYSTEMD_UNITS)
    script = f"""set -euo pipefail
stopped=0
for u in {units_str}; do
  if systemctl is-active --quiet "$u"; then
    echo "Stopping LLM/DSH unit: $u"
    sudo -n /usr/bin/systemctl stop "$u"
    stopped=$((stopped+1))
  fi
done
echo "Stopped $stopped active LLM/DSH unit(s)."
echo "Speech-to-text container check (NEVER touched):"
docker ps --filter "name=^/speech-to-text$" --format "  {{{{.Names}}}} | {{{{.Status}}}} | {{{{.Ports}}}}"
"""
    proc = _ssh(host, script, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"--stop-ai failed rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout.strip())


def print_spark_status(host: str, remote_dir: str) -> None:
    """Query and print Spark CPU, RAM, GPU, disk, speech-to-text health, and synced workspace sizes."""
    units_str = " ".join(shlex.quote(u) for u in LLM_SYSTEMD_UNITS)
    rdir = shlex.quote(remote_dir)
    script = f"""set -euo pipefail
echo "=== DGX Spark Telemetry ({host}) ==="
echo "Host       : $(hostname) ($(uname -m), kernel $(uname -r))"
echo "CPU Cores  : $(nproc) total (recommended compute mask: taskset -c {DEFAULT_CPU_MASK}, max 18 workers)"
free -h | awk '/^Mem:/ {{print "Memory     : " $7 " available / " $2 " total (" $3 " used)"}}'
df -h {rdir} 2>/dev/null | awk 'NR==2 {{print "Disk       : " $4 " free / " $2 " total (" $5 " used)"}}' || df -h / | awk 'NR==2 {{print "Disk       : " $4 " free / " $2 " total (" $5 " used)"}}'
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,utilization.gpu --format=csv,noheader | awk -F', ' '{{print "GPU        : " $1 " (driver " $2 ", temp " $3 "C, util " $4 ")"}}'
if [[ -x {rdir}/.venv/bin/python ]]; then
  {rdir}/.venv/bin/python -c "import numpy, scipy, torch; free_b, tot_b = torch.cuda.mem_get_info(0); print(f'CUDA Pool  : {{free_b/(1024**3):.2f}} / {{tot_b/(1024**3):.2f}} GiB free | torch={{torch.__version__}} numpy={{numpy.__version__}} scipy={{scipy.__version__}}')"
else
  echo "Python Venv: NOT FOUND at {remote_dir}/.venv"
fi
if [[ -x {rdir}/.tooling/jdk17/bin/java ]]; then
  jv=$({rdir}/.tooling/jdk17/bin/java -version 2>&1 | head -n 1)
  echo "PortableJDK: $jv ({remote_dir}/.tooling/jdk17)"
else
  echo "PortableJDK: NOT FOUND at {remote_dir}/.tooling/jdk17"
fi
echo "Speech2Text: $(docker ps --filter 'name=^/speech-to-text$' --format '{{{{.Names}}}} | {{{{.Status}}}} | {{{{.Ports}}}}')"
active_ai=""
for u in {units_str}; do
  if systemctl is-active --quiet "$u"; then
    active_ai="$active_ai $u"
  fi
done
echo "Active AI  : ${{active_ai:-none (all LLM/DSH units stopped)}}"
if [[ -d {rdir} ]]; then
  echo "Workspace  : {remote_dir}"
  du -sh {rdir}/* 2>/dev/null | sed 's/^/  /' || true
fi
"""
    proc = _ssh(host, script, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"--status failed rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Sync SlimeVR IK workspace from Windows to DGX Spark and manage Spark compute safety."
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--code-only",
        action="store_true",
        help="Fast incremental sync of tools/, etalon/, and SlimeVR-Server/dist/slimevr.jar.",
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
        help="Report Spark RAM, GPU VRAM, disk, CPU, active AI units, and speech-to-text health.",
    )
    ap.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Force SHA-256 verification on all files (even large data files).",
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

    if args.stop_ai:
        stop_spark_ai(args.host)
        did_action = True

    if args.full or args.code_only:
        sync_to_spark(
            host=args.host,
            remote_dir=args.remote_dir,
            include_full=args.full,
            verify_hashes=args.verify_hashes,
            dry_run=args.dry_run,
        )
        did_action = True

    if args.status or not did_action:
        print_spark_status(args.host, args.remote_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
