"""
Standalone Tier 2 live GUI performance & leak regression gate for SlimeVR Electron.

Invariant tested:
  With fastDataFeed=true, homeLayout="table", skeletonPreview=true, and active
  100 Hz synthetic UDP tracker traffic, the built SlimeVR-Server/gui bundle
  stays within strict CPU, GPU, JS-duty, listener-drift, CSS-animation, and 3D
  rAF liveness bounds across all three operating states:
    1. Minimized (document.hidden == True): feeds & 3D rAF stopped, near-0% CPU/GPU.
    2. Visible-Unfocused (VR overlay / 2nd monitor, hidden == False, hasFocus == False):
       3D preview rAF stays alive (~15 FPS) while CPU/GPU stay very low.
    3. Visible-Focused (hidden == False, hasFocus == True): smooth 60 FPS 3D +
       decoupled ~30 Hz table with 0 persistent animate-pulse CSS storms.

Tier & Headroom:
  - Tier 2 standalone timing/RSS check (run on a quiet desktop with TCP ports
    21110/21111 free; never run inside parallel Tier 1 pytest pools).
  - Headroom budget: 1 Electron tree + 1 Java server (< 1 GB RAM, <= 2 CPU cores),
    leaving >= 1 physical core, >= 8 GB RAM, and >= 6 GB VRAM free.
  - Strict isolation: packs gui/out with portable.mjs into a self-cleaning temp
    folder inside to_delete/gui_perf_gate_tmp/, never reads or writes %APPDATA%,
    and terminates every spawned process in finally.
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
from ctypes import wintypes
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import aiohttp
import psutil

SHARK_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SERVER_DIR = SHARK_ROOT.parent / "SlimeVR-Server"
DEFAULT_STOCK_DIR = Path(r"C:\Program Files (x86)\SlimeVR Server")
DEFAULT_TMP_ROOT = SHARK_ROOT / "to_delete" / "gui_perf_gate_tmp"

# Calibrated non-flaky pass thresholds (post-115d49ccc vs pre-fix 71-127% CPU)
THRESHOLDS = {
    "minimized": {
        "renderer_cpu_max": 8.0,
        "gpu_cpu_max": 1.0,
        "script_duty_max": 2.0,
        "listeners_drift_max": 50,
        "animate_expected": False,
        "max_active_anims": 0,
    },
    "unfocused": {
        "renderer_cpu_max": 15.0,
        "gpu_cpu_max": 8.0,
        "script_duty_max": 4.0,
        "listeners_drift_max": 50,
        "animate_expected": True,
        "max_active_anims": 0,
    },
    "focused": {
        "renderer_cpu_max": 35.0,
        "gpu_cpu_max": 15.0,
        "script_duty_max": 15.0,
        "listeners_drift_max": 50,
        "animate_expected": True,
        "max_active_anims": 0,
    },
}


def ports_busy(cdp_port: Optional[int] = None, check_udp_6969: bool = False) -> List[str]:
    busy: List[str] = []
    tcp_ports = [21110, 21111]
    if cdp_port is not None:
        tcp_ports.append(cdp_port)
    for port in tcp_ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                busy.append(f"TCP:{port}")
    if check_udp_6969:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.bind(("0.0.0.0", 6969))
            except OSError:
                busy.append("UDP:6969")
    return busy


def resolve_server_jar(server_dir: Path, override: Optional[str]) -> Path:
    if override:
        p = Path(override)
        if not p.exists():
            raise FileNotFoundError(f"Server JAR not found: {p}")
        return p
    for cand in (
        server_dir / "dist" / "slimevr.jar",
        server_dir / "server" / "desktop" / "build" / "libs" / "slimevr.jar",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not find slimevr.jar under {server_dir / 'dist'} or server/desktop/build/libs"
    )


def stage_isolated_runtime(
    server_dir: Path, stock_dir: Path, jar_path: Path, stage_dir: Path
) -> Path:
    """Copy stock Electron binary read-only and pack fresh gui/out + portable.mjs."""
    sys.path.insert(0, str(SHARK_ROOT / "tools"))
    import build_portable_zip as bpz  # type: ignore

    gui_out = server_dir / "gui" / "out" / "renderer" / "index.html"
    if not gui_out.exists():
        raise FileNotFoundError(
            f"Built GUI missing ({gui_out}). Run 'pnpm run build' in SlimeVR-Server/gui first."
        )
    if not (stock_dir / "slimevr.exe").exists():
        raise FileNotFoundError(f"Stock Electron runtime not found in {stock_dir}")
    if not (stock_dir / "jre" / "bin" / "java.exe").exists():
        raise FileNotFoundError(f"Stock JRE not found in {stock_dir / 'jre'}")

    rt_dir = stage_dir / ".runtime"
    res_dir = rt_dir / "resources"
    loc_dir = rt_dir / "locales"
    res_dir.mkdir(parents=True, exist_ok=True)
    loc_dir.mkdir(parents=True, exist_ok=True)

    patterns = (
        "slimevr.exe",
        "*.dll",
        "*.pak",
        "*.dat",
        "*.bin",
        "vk_swiftshader_icd.json",
        "SlimeVR-Bindings-Provider.exe",
    )
    for pat in patterns:
        for src in stock_dir.glob(pat):
            if src.is_file():
                dst = rt_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
    for src in (stock_dir / "locales").glob("*.pak"):
        dst = loc_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)

    shutil.copy2(jar_path, stage_dir / "slimevr.jar")
    bpz.build_asar_bundle(server_dir, res_dir)
    return stage_dir


def prepare_state_profile(
    tmp_root: Path, state_name: str, sim_trackers: int
) -> Path:
    data_root = tmp_root / f"data_{state_name}"
    if data_root.exists():
        shutil.rmtree(data_root, ignore_errors=True)
    slime_dir = data_root / "dev.slimevr.SlimeVR"
    (slime_dir / "electron").mkdir(parents=True, exist_ok=True)

    gui_cfg = {
        "lang": "en",
        "debug": True,
        "doneOnboarding": True,
        "watchNewDevices": True,
        "feedbackSound": False,
        "connectedTrackersWarning": False,
        "theme": "slime",
        "useTray": False,
        "discordPresence": False,
        "errorTracking": False,
        "devSettings": {
            "highContrast": True,
            "preciseRotation": True,
            "fastDataFeed": True,
            "filterSlimesAndHMD": False,
            "sortByName": True,
            "rawSlimeRotation": False,
            "moreInfo": True,
        },
        "homeLayout": "table",
        "skeletonPreview": True,
        "decorations": False,
    }
    (slime_dir / "gui-settings.dat").write_text(
        json.dumps({"config.json": json.dumps(gui_cfg)}),
        encoding="utf-8",
    )
    known_lines = "".join(
        f'  - "AA:BB:CC:DD:02:{i & 0xFF:02X}"\n' for i in range(sim_trackers)
    )
    vr_yml = (
        '---\nfilters:\n  type: "none"\n  amount: 0.0\n'
        + (f"knownDevices:\n{known_lines}" if known_lines else "")
        + 'modelVersion: "15"\n'
    )
    (slime_dir / "vrconfig.yml").write_text(vr_yml, encoding="utf-8")
    return data_root


def classify_proc(p: psutil.Process) -> str:
    try:
        name = p.name().lower()
        cmd = " ".join(p.cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return "exited"
    if "java" in name:
        return "java-server"
    if "slimevr.exe" in name:
        if "--type=renderer" in cmd:
            return "renderer"
        if "--type=gpu-process" in cmd:
            return "gpu-process"
        if "--type=utility" in cmd:
            return "utility"
        return "browser-main"
    return name


def collect_isolated_procs(root_pid: int, tmp_root: Path) -> Dict[int, psutil.Process]:
    found: Dict[int, psutil.Process] = {}
    my_pid = os.getpid()
    try:
        root = psutil.Process(root_pid)
        found[root.pid] = root
        for ch in root.children(recursive=True):
            found[ch.pid] = ch
    except psutil.NoSuchProcess:
        pass
    needle = str(tmp_root).lower()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pid = p.info["pid"]
            if pid in found or pid == my_pid:
                continue
            pname = (p.info["name"] or "").lower()
            if not ("slimevr" in pname or "java" in pname):
                continue
            cmd = " ".join(p.info["cmdline"] or []).lower()
            if needle in cmd:
                found[pid] = p
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def kill_isolated_procs(root_pid: Optional[int], tmp_root: Path) -> None:
    procs = (
        collect_isolated_procs(root_pid, tmp_root)
        if root_pid is not None
        else {}
    )
    my_pid = os.getpid()
    needle = str(tmp_root).lower()
    for p in psutil.process_iter(["pid", "name", "cmdline", "exe"]):
        try:
            pid = p.info["pid"]
            if pid in procs or pid == my_pid:
                continue
            pname = (p.info["name"] or "").lower()
            if not ("slimevr" in pname or "java" in pname):
                continue
            cmd = " ".join(p.info["cmdline"] or []).lower()
            exe = (p.info.get("exe") or "").lower()
            if needle in cmd or needle in exe:
                procs[pid] = p
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    for p in list(procs.values()):
        try:
            p.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _, alive = psutil.wait_procs(list(procs.values()), timeout=5)
    for p in alive:
        try:
            p.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    psutil.wait_procs(alive, timeout=3)


def apply_window_state_win32(root_pid: int, mode: str) -> List[int]:
    """Minimize or leave visible+unfocused (SW_MINIMIZE -> SW_SHOWNOACTIVATE)."""
    if sys.platform != "win32" or mode == "focused":
        return []
    user32 = ctypes.windll.user32
    SW_MINIMIZE = 6
    SW_SHOWNOACTIVATE = 4
    pids = {root_pid}
    try:
        for ch in psutil.Process(root_pid).children(recursive=True):
            pids.add(ch.pid)
    except Exception:
        pass
    hwnds: List[int] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value in pids:
                hwnds.append(hwnd)
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    for h in hwnds:
        user32.ShowWindow(h, SW_MINIMIZE)
    if mode == "unfocused":
        time.sleep(0.4)
        for h in hwnds:
            user32.ShowWindow(h, SW_SHOWNOACTIVATE)
    return hwnds


class UdpTrackerSim:
    """Sends lightweight synthetic 100 Hz SlimeVR UDP packets to localhost:6969."""

    def __init__(self, num_trackers: int = 10, hz: float = 100.0):
        self.num_trackers = num_trackers
        self.hz = hz
        self._stop = False
        self._task: Optional[asyncio.Task] = None
        self._sockets: List[socket.socket] = []

    async def start(self):
        if self.num_trackers <= 0:
            return
        self._stop = False
        for _ in range(self.num_trackers):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind(("127.0.0.1", 0))
            s.setblocking(False)
            self._sockets.append(s)
        self._task = asyncio.create_task(self._loop())

    async def stop(self):
        self._stop = True
        if self._task:
            try:
                await self._task
            except Exception:
                pass
        for s in self._sockets:
            try:
                s.close()
            except Exception:
                pass
        self._sockets.clear()

    def _handshake(self, idx: int, pkt_id: int) -> bytes:
        fw = b"gate-sim-1.0"
        mac = bytes([0xAA, 0xBB, 0xCC, 0xDD, 0x02, idx & 0xFF])
        return (
            struct.pack(">iqiiiiiii", 3, pkt_id, 1, 1, 1, 0, 0, 0, 22)
            + struct.pack(">B", len(fw))
            + fw
            + mac
        )

    def _sensor_info(self, idx: int, pkt_id: int) -> bytes:
        positions = (3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15)
        pos_id = positions[idx] if idx < len(positions) else 0
        return struct.pack(">iqBBBHBBB", 15, pkt_id, 0, 1, 1, 0, 1, pos_id, 0)

    def _rot(self, idx: int, pkt_id: int, t: float) -> bytes:
        ang = 0.25 * math.sin(t * 1.4 + idx * 0.5)
        return struct.pack(
            ">iqBBffffB", 17, pkt_id, 0, 1, math.sin(ang * 0.5), 0.0, 0.0, math.cos(ang * 0.5), 0
        )

    async def _loop(self):
        dest = ("127.0.0.1", 6969)
        pkt_ids = [0] * self.num_trackers
        for i, s in enumerate(self._sockets):
            try:
                s.sendto(self._handshake(i, pkt_ids[i]), dest)
                pkt_ids[i] += 1
            except Exception:
                pass
        await asyncio.sleep(0.25)
        for i, s in enumerate(self._sockets):
            try:
                s.sendto(self._sensor_info(i, pkt_ids[i]), dest)
                pkt_ids[i] += 1
                s.sendto(struct.pack(">iqff", 12, pkt_ids[i], 3.92, 78.0), dest)
                pkt_ids[i] += 1
            except Exception:
                pass

        t0 = time.monotonic()
        dt = 1.0 / self.hz
        step = 0
        while not self._stop:
            t = time.monotonic() - t0
            for i, s in enumerate(self._sockets):
                try:
                    s.sendto(self._rot(i, pkt_ids[i], t), dest)
                    pkt_ids[i] += 1
                    if step % 5 == 0:
                        s.sendto(struct.pack(">iqfffB", 4, pkt_ids[i], 0.0, 9.81, 0.0, 0), dest)
                        pkt_ids[i] += 1
                    if step % 200 == 0:
                        s.sendto(struct.pack(">iq", 0, pkt_ids[i]), dest)
                        pkt_ids[i] += 1
                except Exception:
                    pass
            step += 1
            await asyncio.sleep(dt)


class CdpClient:
    def __init__(self, ws: aiohttp.ClientWebSocketResponse):
        self.ws = ws
        self._id = 0
        self._pending: Dict[int, asyncio.Future] = {}
        self._reader_task = asyncio.create_task(self._reader())

    async def _reader(self):
        try:
            async for msg in self.ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    cid = data.get("id")
                    if cid in self._pending:
                        fut = self._pending.pop(cid)
                        if not fut.done():
                            if "error" in data:
                                fut.set_exception(RuntimeError(str(data["error"])))
                            else:
                                fut.set_result(data.get("result", {}))
        except Exception:
            pass

    async def call(self, method: str, params: Optional[dict] = None, timeout: float = 30.0) -> dict:
        self._id += 1
        cid = self._id
        fut = asyncio.get_event_loop().create_future()
        self._pending[cid] = fut
        await self.ws.send_json({"id": cid, "method": method, "params": params or {}})
        return await asyncio.wait_for(fut, timeout=timeout)

    async def close(self):
        self._reader_task.cancel()
        await self.ws.close()


def profile_has_animate_activity(profile: dict) -> Tuple[bool, float]:
    nodes = {n["id"]: n for n in profile.get("nodes", [])}
    samples = profile.get("samples", [])
    deltas = profile.get("timeDeltas", [])
    parent = {}
    for nid, n in nodes.items():
        for ch in n.get("children", []):
            parent[ch] = nid

    animate_us = 0
    for sid, dt in zip(samples, deltas):
        cur: Optional[int] = sid
        while cur is not None:
            fn = nodes[cur]["callFrame"].get("functionName") or ""
            if fn == "animate" or fn == "WebGLRenderer.render":
                animate_us += dt
                break
            cur = parent.get(cur)
    return animate_us > 0, round(animate_us / 1000.0, 2)


async def run_state(
    stage_dir: Path,
    stock_dir: Path,
    tmp_root: Path,
    state_name: str,
    duration_s: float,
    cdp_port: int,
    sim_trackers: int,
) -> dict:
    busy = ports_busy(cdp_port=cdp_port, check_udp_6969=True)
    if busy:
        raise RuntimeError(f"Ports already busy before {state_name}: {busy}")

    data_root = prepare_state_profile(tmp_root, state_name, sim_trackers)
    electron_dir = data_root / "dev.slimevr.SlimeVR" / "electron"
    slime_exe = stage_dir / ".runtime" / "slimevr.exe"

    env = os.environ.copy()
    env.pop("_JAVA_OPTIONS", None)
    env.pop("JAVA_TOOL_OPTIONS", None)
    env["JAVA_HOME"] = str(stock_dir / "jre")
    env["SLIMEVR_PORTABLE_APPDATA"] = str(data_root)
    env["APPDATA"] = str(data_root)
    env["SLIMEVR_RECORDER_DIR"] = str(data_root / "recordings")
    env["PATH"] = f"{stage_dir / '.runtime'};{env.get('PATH', '')}"

    cmd = [
        str(slime_exe),
        "_",
        f"--user-data-dir={electron_dir}",
        "--path",
        str(stage_dir),
        f"--remote-debugging-port={cdp_port}",
    ]

    proc: Optional[subprocess.Popen] = None
    sim = UdpTrackerSim(num_trackers=sim_trackers, hz=100.0)
    cdp: Optional[CdpClient] = None
    session: Optional[aiohttp.ClientSession] = None

    dom_expr = """(() => {
        const anims = (document.getAnimations ? document.getAnimations() : []).filter(
            a => a.playState === 'running'
        );
        const text = document.body ? (document.body.innerText || '') : '';
        const udpMatches = text.match(/udp:\\/\\/127\\.0\\.0\\.1/g);
        return JSON.stringify({
            hidden: document.hidden,
            hasFocus: document.hasFocus(),
            activeAnims: anims.length,
            canvasCount: document.querySelectorAll('canvas').length,
            udpRows: udpMatches ? udpMatches.length : 0
        });
    })()"""

    try:
        proc = subprocess.Popen(
            cmd, cwd=str(stage_dir), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        session = aiohttp.ClientSession()
        ws_url = None
        for _ in range(60):
            try:
                async with session.get(
                    f"http://127.0.0.1:{cdp_port}/json",
                    timeout=aiohttp.ClientTimeout(total=2),
                ) as resp:
                    for t in await resp.json():
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
            except Exception:
                pass
            await asyncio.sleep(0.5)
        if not ws_url:
            raise RuntimeError(f"CDP target did not appear on port {cdp_port}")

        ws = await session.ws_connect(ws_url, max_msg_size=64 * 1024 * 1024)
        cdp = CdpClient(ws)
        await cdp.call("Runtime.enable")
        await cdp.call("Performance.enable")
        await cdp.call("Profiler.enable")

        for _ in range(50):
            if "TCP:21110" in ports_busy():
                break
            await asyncio.sleep(0.5)
        await asyncio.sleep(3.5)

        if sim_trackers > 0:
            await sim.start()
            await asyncio.sleep(3.0)

        hwnds = apply_window_state_win32(proc.pid, state_name)
        if state_name in ("minimized", "unfocused") and not hwnds:
            raise RuntimeError(f"EnumWindows found 0 visible Electron windows for state={state_name}")
        await asyncio.sleep(2.0)

        dom_eval = await cdp.call(
            "Runtime.evaluate", {"expression": dom_expr, "returnByValue": True}
        )
        dom = json.loads(dom_eval.get("result", {}).get("value", "{}"))

        raf_eval = await cdp.call(
            "Runtime.evaluate",
            {
                "expression": """new Promise(resolve => {
                    let n = 0;
                    let stop = false;
                    const step = () => {
                        if (stop) return;
                        n++;
                        requestAnimationFrame(step);
                    };
                    requestAnimationFrame(step);
                    setTimeout(() => { stop = true; resolve(n); }, 600);
                })""",
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
        raf_ticks_600ms = int(raf_eval.get("result", {}).get("value", 0))

        tracked = collect_isolated_procs(proc.pid, tmp_root)
        for p in tracked.values():
            try:
                p.cpu_percent(interval=None)
            except Exception:
                pass

        await cdp.call("Profiler.setSamplingInterval", {"interval": 1000})
        await cdp.call("Profiler.start")

        samples = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_s:
            now = time.monotonic() - t0
            for pid, p in collect_isolated_procs(proc.pid, tmp_root).items():
                if pid not in tracked:
                    tracked[pid] = p
                    try:
                        p.cpu_percent(interval=None)
                    except Exception:
                        pass
            roles: Dict[str, float] = {}
            rss_rend = 0.0
            for pid, p in list(tracked.items()):
                try:
                    role = classify_proc(p)
                    roles[role] = roles.get(role, 0.0) + p.cpu_percent(interval=None)
                    if role == "renderer":
                        rss_rend = p.memory_info().rss / (1024 * 1024)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    tracked.pop(pid, None)
            perf = await cdp.call("Performance.getMetrics")
            m = {x["name"]: x["value"] for x in perf.get("metrics", [])}
            samples.append(
                {
                    "t": now,
                    "renderer_cpu": roles.get("renderer", 0.0),
                    "gpu_cpu": roles.get("gpu-process", 0.0),
                    "java_cpu": roles.get("java-server", 0.0),
                    "rss_mb": rss_rend,
                    "listeners": int(m.get("JSEventListeners", 0)),
                    "nodes": int(m.get("Nodes", 0)),
                    "script_s": float(m.get("ScriptDuration", 0.0)),
                }
            )
            await asyncio.sleep(2.0)

        dom_end_eval = await cdp.call(
            "Runtime.evaluate", {"expression": dom_expr, "returnByValue": True}
        )
        dom_end = json.loads(dom_end_eval.get("result", {}).get("value", "{}"))
        prof_res = await cdp.call("Profiler.stop", timeout=60.0)
        animate_in_prof, animate_ms = profile_has_animate_activity(prof_res.get("profile", {}))

        steady = samples[1:] if len(samples) > 3 else samples
        dt = max(steady[-1]["t"] - steady[0]["t"], 1e-6)
        rend_cpu = round(sum(s["renderer_cpu"] for s in steady) / len(steady), 2)
        gpu_cpu = round(sum(s["gpu_cpu"] for s in steady) / len(steady), 2)
        java_cpu = round(sum(s["java_cpu"] for s in steady) / len(steady), 2)
        script_duty = round(100.0 * (steady[-1]["script_s"] - steady[0]["script_s"]) / dt, 2)
        listeners_drift = steady[-1]["listeners"] - steady[0]["listeners"]

        return {
            "state": state_name,
            "sim_trackers": sim_trackers,
            "hidden": bool(dom.get("hidden")),
            "hidden_end": bool(dom_end.get("hidden")),
            "hasFocus": bool(dom.get("hasFocus")),
            "hasFocus_end": bool(dom_end.get("hasFocus")),
            "active_anims": max(int(dom.get("activeAnims", 0)), int(dom_end.get("activeAnims", 0))),
            "canvas_count": min(int(dom.get("canvasCount", 0)), int(dom_end.get("canvasCount", 0))),
            "udp_rows": max(int(dom.get("udpRows", 0)), int(dom_end.get("udpRows", 0))),
            "renderer_cpu": rend_cpu,
            "gpu_cpu": gpu_cpu,
            "java_cpu": java_cpu,
            "script_duty": script_duty,
            "listeners_start": steady[0]["listeners"],
            "listeners_end": steady[-1]["listeners"],
            "listeners_drift": listeners_drift,
            "nodes_end": steady[-1]["nodes"],
            "rss_end_mb": round(steady[-1]["rss_mb"], 1),
            "animate_ms": animate_ms,
            "raf_ticks_600ms": raf_ticks_600ms,
            "animate_alive": animate_in_prof,
        }
    finally:
        await sim.stop()
        if cdp:
            try:
                await cdp.close()
            except Exception:
                pass
        if session:
            try:
                await session.close()
            except Exception:
                pass
        kill_isolated_procs(proc.pid if proc is not None else None, tmp_root)
        if proc is not None:
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        for _ in range(20):
            if not ports_busy(cdp_port=cdp_port, check_udp_6969=True):
                break
            await asyncio.sleep(0.25)


def evaluate_state(res: dict) -> List[str]:
    th = THRESHOLDS[res["state"]]
    fails: List[str] = []
    if res["state"] == "minimized" and not (res["hidden"] and res["hidden_end"]):
        fails.append(f"expected document.hidden == True start/end, got {res['hidden']}/{res['hidden_end']}")
    if res["state"] == "unfocused" and (
        res["hidden"] or res["hidden_end"] or res["hasFocus"] or res["hasFocus_end"]
    ):
        fails.append(
            f"expected hidden=False & hasFocus=False start/end, got "
            f"({res['hidden']},{res['hasFocus']})->({res['hidden_end']},{res['hasFocus_end']})"
        )
    if res["state"] == "focused" and (
        res["hidden"] or res["hidden_end"] or not res["hasFocus"] or not res["hasFocus_end"]
    ):
        fails.append(
            f"expected hidden=False & hasFocus=True start/end, got "
            f"({res['hidden']},{res['hasFocus']})->({res['hidden_end']},{res['hasFocus_end']})"
        )
    if res["sim_trackers"] > 0 and res["udp_rows"] < res["sim_trackers"]:
        fails.append(
            f"expected >= {res['sim_trackers']} connected UDP rows in TrackersTable, got {res['udp_rows']}"
        )
    if res["canvas_count"] < 1:
        fails.append(f"expected >= 1 3D preview canvas, got {res['canvas_count']}")
    if res["renderer_cpu"] > th["renderer_cpu_max"]:
        fails.append(f"renderer_cpu {res['renderer_cpu']}% > {th['renderer_cpu_max']}%")
    if res["gpu_cpu"] > th["gpu_cpu_max"]:
        fails.append(f"gpu_cpu {res['gpu_cpu']}% > {th['gpu_cpu_max']}%")
    if res["script_duty"] > th["script_duty_max"]:
        fails.append(f"script_duty {res['script_duty']}% > {th['script_duty_max']}%")
    if res["listeners_drift"] > th["listeners_drift_max"]:
        fails.append(f"listeners_drift +{res['listeners_drift']} > +{th['listeners_drift_max']}")
    if res["active_anims"] > th["max_active_anims"]:
        fails.append(f"active_anims {res['active_anims']} > {th['max_active_anims']}")
    if th["animate_expected"] and not res["animate_alive"]:
        fails.append(f"expected 3D animate/WebGL render active in V8 profile, got {res['animate_ms']} ms")
    if not th["animate_expected"] and res["animate_ms"] > 0.0:
        fails.append(f"expected 3D animate stopped when minimized, got {res['animate_ms']} ms")
    return fails


async def main_async(args) -> int:
    busy = ports_busy(cdp_port=args.cdp_port, check_udp_6969=True)
    if busy:
        print(f"[FAIL] SlimeVR/CDP ports busy before gate start: {busy}")
        return 2

    tmp_root = Path(args.tmp_dir)
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    stage_dir = tmp_root / "runtime"
    stage_dir.mkdir(parents=True, exist_ok=True)

    jar_path = resolve_server_jar(Path(args.server_dir), args.jar)
    print(f"[gui-perf-gate] Staging isolated runtime from {args.server_dir} + {jar_path.name} ...")

    results = []
    all_fails: Dict[str, List[str]] = {}
    try:
        stage_isolated_runtime(Path(args.server_dir), Path(args.stock_dir), jar_path, stage_dir)
        for state in ("minimized", "unfocused", "focused"):
            print(f"[gui-perf-gate] Running state={state} ({args.duration:.0f}s, sim={args.sim_trackers}) ...", flush=True)
            res = await run_state(
                stage_dir=stage_dir,
                stock_dir=Path(args.stock_dir),
                tmp_root=tmp_root,
                state_name=state,
                duration_s=args.duration,
                cdp_port=args.cdp_port,
                sim_trackers=args.sim_trackers,
            )
            results.append(res)
            all_fails[state] = evaluate_state(res)
            await asyncio.sleep(1.5)
    finally:
        kill_isolated_procs(None, tmp_root)
        if not args.keep_tmp:
            shutil.rmtree(tmp_root, ignore_errors=True)

    print("\n=== GUI PERFORMANCE GATE SUMMARY ===")
    hdr = (
        f"{'State':<11} {'Rows':>4} {'Rend%':>6} {'GPU%':>5} "
        f"{'Script%':>7} {'ListD':>6} {'Anim':>4} {'3D-rAF':>10} {'RSS(MB)':>8} {'Status'}"
    )
    print(hdr)
    print("-" * len(hdr))
    overall_ok = True
    for r in results:
        fails = all_fails[r["state"]]
        status = "PASS" if not fails else "FAIL"
        if fails:
            overall_ok = False
        raf_lbl = f"{r['animate_ms']:.1f}ms/{r['raf_ticks_600ms']}"
        print(
            f"{r['state']:<11} {r['udp_rows']:>4d} "
            f"{r['renderer_cpu']:>6.2f} {r['gpu_cpu']:>5.2f} {r['script_duty']:>7.2f} "
            f"{r['listeners_drift']:>+6d} {r['active_anims']:>4d} {raf_lbl:>10} "
            f"{r['rss_end_mb']:>8.1f} {status}"
        )
        for msg in fails:
            print(f"  [FAIL:{r['state']}] {msg}")

    stray = ports_busy(cdp_port=args.cdp_port, check_udp_6969=True)
    if stray:
        print(f"[FAIL] Ports still busy after teardown: {stray}")
        overall_ok = False

    print(f"\nRESULT: {'PASS' if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier 2 standalone live GUI CPU/RAM/rAF regression gate.")
    ap.add_argument("--server-dir", default=str(DEFAULT_SERVER_DIR))
    ap.add_argument("--stock-dir", default=str(DEFAULT_STOCK_DIR))
    ap.add_argument("--jar", default=None)
    ap.add_argument("--tmp-dir", default=str(DEFAULT_TMP_ROOT))
    ap.add_argument("--duration", type=float, default=18.0)
    ap.add_argument("--sim-trackers", type=int, default=10)
    ap.add_argument("--cdp-port", type=int, default=9222)
    ap.add_argument("--keep-tmp", action="store_true")
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
