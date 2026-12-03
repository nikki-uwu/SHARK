"""Unified CLI for the canonical SHARK Python package (``python -m shark_py``).

Subcommands:
- ``replay``: full-stack deterministic Etalon replay (``run_etalon_replay``).
- ``equalize``: reference-seeded window replay (``run_ref_seeded_replay``).
- ``calib-eval``: full SHARK calibration suite (19 real + 15 synth + arm +
  120851 mount + 044516 setup) via ``ProcessPoolExecutor(max_tasks_per_child=1)``.
- ``cmu-sil``: 27/27 120 Hz CMU MoCap SIL regression check.
- ``spike-gate``: multi-clip ``ProcessPoolExecutor(max_tasks_per_child=1)``
  batch runner or ``tools/run_ref_spike_gate.py --engine python``.
- ``verify-clean``: instant package hygiene, zero-torch, and clean start /
  shutdown verification (ASCII, zero scratch tokens, 0 lingering threads,
  0 child/zombie processes, RSS report).
"""
from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)

# Constructed dynamically so this module never contains the literal token.
_FORBIDDEN_SCRATCH_TOKEN: str = "to_" + "delete"


def pin_single_thread_env() -> dict[str, str]:
    """Pin BLAS/OpenMP/Torch thread pools to 1 before heavy numeric work."""
    for key in _THREAD_ENV_KEYS:
        os.environ[key] = "1"
    return {key: os.environ[key] for key in _THREAD_ENV_KEYS}


def _package_root() -> Path:
    return Path(__file__).resolve().parent


def _project_root() -> Path:
    return _package_root().parent


def _parse_trace_window(raw: str) -> tuple[float, float]:
    parts = raw.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid --trace-window (expected t0:t1): {raw}")
    try:
        t0 = float(parts[0].strip())
        t1 = float(parts[1].strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid --trace-window floats: {raw}") from exc
    if (not math.isfinite(t0)) or (not math.isfinite(t1)) or t0 > t1:
        raise argparse.ArgumentTypeError(
            f"Invalid --trace-window bounds (expected finite t0 <= t1): {raw}"
        )
    return (t0, t1)


def _get_psutil_process_stats() -> dict[str, Any]:
    """Return RSS (MB) and child/zombie process counts via psutil when available."""
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        rss_mb = float(proc.memory_info().rss) / (1024.0 * 1024.0)
        children = proc.children(recursive=True)
        child_pids: list[int] = []
        zombie_pids: list[int] = []
        for ch in children:
            try:
                child_pids.append(int(ch.pid))
                if ch.status() == psutil.STATUS_ZOMBIE:
                    zombie_pids.append(int(ch.pid))
            except Exception:
                continue
        return {
            "psutil_available": True,
            "rss_mb": round(rss_mb, 2),
            "child_processes": len(child_pids),
            "zombie_processes": len(zombie_pids),
            "child_pids": child_pids,
        }
    except ImportError:
        return {
            "psutil_available": False,
            "rss_mb": None,
            "child_processes": 0,
            "zombie_processes": 0,
            "child_pids": [],
        }


def _non_main_alive_threads() -> list[str]:
    main_t = threading.main_thread()
    names: list[str] = []
    for t in threading.enumerate():
        if t is main_t:
            continue
        if t.is_alive():
            names.append(t.name)
    return names


def _load_tool_module(tool_path: Path, mod_name: str) -> Any:
    if not tool_path.is_file():
        raise FileNotFoundError(f"Required tool script not found: {tool_path}")
    tools_dir = str(tool_path.parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    spec = importlib.util.spec_from_file_location(mod_name, str(tool_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec for {tool_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_replay(args: argparse.Namespace) -> int:
    from .io.replay_runner import EtalonReplayConfig, StageProfile, run_etalon_replay

    prof = StageProfile(enabled=bool(args.profile))
    cfg = EtalonReplayConfig(
        slimebin_path=args.slimebin,
        events_path=args.events,
        out_json_path=args.out,
        dump_live_pose_path=args.dump_live_pose,
        dump_status_json_path=args.dump_status_json,
        trace_window=args.trace_window,
        trace_hz=float(args.trace_hz),
        trace_out_path=args.trace_out,
        no_leg_tweaks=bool(args.no_leg_tweaks),
        warm_start=bool(args.warm_start),
        stride=int(args.stride),
        layout=int(args.layout),
        max_frames=args.max_frames,
        end_time_s=args.end_time_s,
        bg_ref_enabled=not bool(args.no_bg_ref),
        bg_ref_lag_s=float(args.bg_ref_lag_s),
        bg_ref_latency_s=float(args.bg_ref_latency_s),
        profile_stages=bool(args.profile),
    )
    res = run_etalon_replay(cfg, profile=prof)
    sm = res["summary"]
    bg = res["background_reference"]
    print(
        f"ETALON_OK recording={res['recording']} frames={res['n_frames_replayed']} "
        f"layout={res['layout']}T stride={res['stride']} "
        f"n_green={sm['final_n_green']}/{sm['final_active_edges']} "
        f"nans={sm['nan_count']} max_stretch_mm={sm['max_bone_stretch_mm']:.6f} "
        f"bg_solves={bg.get('solves_completed', 0)} "
        f"fps={res['fps']:.1f} wall={res['elapsed_s']:.2f}s",
        flush=True,
    )
    if prof.enabled:
        print(prof.format_report(), flush=True)
    return 0


def _cmd_equalize(args: argparse.Namespace) -> int:
    from .io.replay_runner import RefSeededReplayConfig, StageProfile, run_ref_seeded_replay

    prof = StageProfile(enabled=bool(args.profile))
    cfg = RefSeededReplayConfig(
        slimebin_path=args.slimebin,
        seed_json_path=args.seed_json,
        dump_live_pose_path=args.dump_live_pose,
        dump_status_json_path=args.dump_status_json,
        no_leg_tweaks=bool(args.no_leg_tweaks),
        bg_ref_enabled=not bool(args.no_bg_ref),
        bg_ref_lag_s=float(args.bg_ref_lag_s),
        bg_ref_latency_s=float(args.bg_ref_latency_s),
        max_frames=args.max_frames,
        profile_stages=bool(args.profile),
    )
    res = run_ref_seeded_replay(cfg, profile=prof)
    bg = res["background_reference"]
    print(
        f"REF_SEEDED_OK frames={res['n_frames_replayed']} "
        f"range=[{res['f_start']}..{res['f_end']}] layout={res['layout']}T "
        f"t0_max_err={res['t0_max_err_deg']:.4f} deg "
        f"psi_updates={res['psi_updates_midclip']} "
        f"strap_locked={res['strap_locked']} n_green={res['n_green']} "
        f"bg_ref={bg['enabled']} bg_solves={bg.get('solves_completed', 0)} "
        f"server={res['server_version']} wall={res['wall_s']:.2f}s",
        flush=True,
    )
    if prof.enabled:
        print(prof.format_report(), flush=True)
    return 0


def _cmd_calib_eval(args: argparse.Namespace) -> int:
    from .io.calib_eval import run_calib_eval

    sessions_dir = args.sessions_dir or args.sessions_dir_pos or os.environ.get("SHARK_SESSIONS_DIR", "")
    if not sessions_dir:
        raise ValueError(
            "calib-eval requires a sessions directory via positional argument, "
            "--sessions-dir, or SHARK_SESSIONS_DIR."
        )

    report = run_calib_eval(
        sessions_dir,
        workers=args.workers,
        parallel=not bool(args.no_parallel),
        rss_check=bool(args.rss_check),
    )

    payload = json.dumps(
        report,
        indent=args.indent,
        separators=(",", ":") if args.indent is None else (",", ": "),
        allow_nan=False,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="ascii")
        t_info = report["timing_s"]
        print(
            f"CALIB_EVAL_OK real={report['n_real_slices_ok']}/{report['n_real_slices_total']} "
            f"(FA={report['real_false_accepts']} FR={report['real_false_rejects']}) "
            f"synth={report['n_synth_pass']}/{report['n_synth_statures']} "
            f"cv_max={report['cv_prop_max_pct']}% "
            f"total={t_info['total_s']}s workers={t_info['workers']} "
            f"zombies={t_info['zombie_children']} -> {out_path}",
            flush=True,
        )
    else:
        print(payload, flush=True)
    return 0


def _cmd_cmu_sil(args: argparse.Namespace) -> int:
    tool_path = _project_root() / "tools" / "run_cmu_sil_check.py"
    # Use the real module stem so Windows 'spawn' ProcessPoolExecutor workers
    # can re-import the worker function from tools_dir on sys.path.
    mod = _load_tool_module(tool_path, tool_path.stem)

    # Default to full 27/27 120 Hz suite unless --quick or --clips is explicitly given.
    use_quick = bool(args.quick)
    use_full = bool(args.full) or (not use_quick and not args.clips)

    cmu_dir = Path(args.cmu_dir) if args.cmu_dir is not None else mod.DEFAULT_CMU_DATA_DIR
    json_out = Path(args.json_out) if args.json_out is not None else None
    rc = mod.run_sil_check(
        target_tokens=list(args.target) if args.target else None,
        quick=use_quick,
        full=use_full,
        clip_filters=list(args.clips) if args.clips else None,
        cmu_data_dir=cmu_dir,
        json_out=json_out,
        quiet=bool(args.quiet),
        workers=args.workers,
        max_speed=bool(args.max_speed),
        engine=args.engine,
    )
    return int(rc)


def _tool_supports_flag(script_path: Path, flag: str) -> bool:
    if not script_path.is_file():
        return False
    try:
        text = script_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return f'"{flag}"' in text or f"'{flag}'" in text


def _cmd_spike_gate(args: argparse.Namespace, extra_args: list[str]) -> int:
    from .io.replay_runner import EtalonReplayConfig, run_batch_replays

    if args.slimebins or args.batch:
        paths: list[Path] = []
        if args.slimebins:
            for item in args.slimebins:
                p = Path(item)
                if p.is_dir():
                    paths.extend(sorted(p.glob("*.slimebin")))
                else:
                    paths.append(p)
        else:
            sess_dir = Path(args.sessions_dir)
            if not sess_dir.is_dir():
                raise FileNotFoundError(f"Sessions directory not found: {sess_dir}")
            paths.extend(sorted(sess_dir.glob("*.slimebin")))
        if not paths:
            raise ValueError("No .slimebin recordings found for spike-gate batch replay.")

        configs = [
            EtalonReplayConfig(
                slimebin_path=str(p),
                events_path=str(args.events) if args.events else None,
                layout=int(args.layout),
                stride=int(args.stride),
                no_leg_tweaks=bool(args.no_leg_tweaks),
                bg_ref_enabled=not bool(args.no_bg_ref),
                max_frames=args.max_frames,
                profile_stages=False,
            )
            for p in paths
        ]
        results = run_batch_replays(configs, max_workers=args.workers)
        n_ok = 0
        for r in results:
            sm = r["summary"]
            ok = int(sm["nan_count"]) == 0
            if ok:
                n_ok += 1
            print(
                f"  {r['recording']}: frames={r['n_frames_replayed']} "
                f"n_green={sm['final_n_green']}/{sm['final_active_edges']} "
                f"nans={sm['nan_count']} stretch_mm={sm['max_bone_stretch_mm']:.6f} "
                f"fps={r['fps']:.1f}",
                flush=True,
            )
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
            print(f"Saved spike-gate batch JSON -> {out_path}", flush=True)
        print(f"SPIKE_GATE_BATCH_OK passed={n_ok}/{len(results)}", flush=True)
        return 0 if n_ok == len(results) else 1

    gate_script = _project_root() / "tools" / "run_ref_spike_gate.py"
    supports_engine = _tool_supports_flag(gate_script, "--engine")

    if gate_script.is_file() and (supports_engine or args.engine != "python"):
        cmd = [sys.executable, str(gate_script)]
        if supports_engine:
            cmd.extend(["--engine", args.engine])
        if args.all:
            cmd.append("--all")
        if args.quick:
            cmd.append("--quick")
        if args.recordings:
            cmd.append("--recordings")
            cmd.extend(args.recordings)
        cmd.extend(["--layout", str(args.layout), "--stride", str(args.stride)])
        if args.workers is not None:
            cmd.extend(["--workers", str(args.workers)])
        if args.max_speed:
            cmd.append("--max-speed")
        if args.sessions_dir:
            cmd.extend(["--sessions-dir", str(args.sessions_dir)])
        if args.events:
            cmd.extend(["--events", str(args.events)])
        if args.json_out:
            cmd.extend(["--json-out", str(args.json_out)])
        cmd.extend(extra_args)

        env = os.environ.copy()
        for key in _THREAD_ENV_KEYS:
            env[key] = "1"
        proc = subprocess.run(cmd, env=env, check=False)
        return int(proc.returncode)

    # Fallback when tools/run_ref_spike_gate.py does not yet expose --engine python:
    # run all discovered recordings through the multi-clip ProcessPoolExecutor batch runner.
    sess_dir = Path(args.sessions_dir)
    if not sess_dir.is_dir():
        raise FileNotFoundError(f"Sessions directory not found: {sess_dir}")
    all_bins = sorted(sess_dir.glob("*.slimebin"))
    if args.recordings:
        pats = [tok.strip() for raw in args.recordings for tok in raw.split(",") if tok.strip()]
        selected = [p for p in all_bins if any(pat in p.name for pat in pats)]
    elif args.quick:
        selected = all_bins[:4]
    else:
        selected = all_bins
    if not selected:
        raise ValueError(f"No .slimebin recordings matched in {sess_dir}")

    configs = [
        EtalonReplayConfig(
            slimebin_path=str(p),
            events_path=str(args.events) if args.events else None,
            layout=int(args.layout),
            stride=int(args.stride),
            no_leg_tweaks=bool(args.no_leg_tweaks),
            bg_ref_enabled=not bool(args.no_bg_ref),
            max_frames=args.max_frames,
            profile_stages=False,
        )
        for p in selected
    ]
    results = run_batch_replays(configs, max_workers=args.workers)
    n_ok = sum(1 for r in results if int(r["summary"]["nan_count"]) == 0)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
    print(f"SPIKE_GATE_PYTHON_BATCH passed={n_ok}/{len(results)}", flush=True)
    return 0 if n_ok == len(results) else 1


def verify_clean(*, run_lifecycle: bool = True) -> dict[str, Any]:
    """Run instant package hygiene, zero-torch, and clean lifecycle self-checks."""
    t0 = time.perf_counter()
    pkg_root = _package_root()

    py_files: list[Path] = []
    ascii_violations: list[dict[str, Any]] = []
    scratch_violations: list[str] = []

    for p in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        py_files.append(p)
        raw = p.read_bytes()
        bad_offsets = [idx for idx, b in enumerate(raw) if b > 127]
        if bad_offsets:
            ascii_violations.append(
                {
                    "file": str(p.relative_to(pkg_root)),
                    "count": len(bad_offsets),
                    "first_byte_offset": bad_offsets[0],
                }
            )
        text = raw.decode("utf-8", errors="replace")
        if _FORBIDDEN_SCRATCH_TOKEN in text.lower():
            scratch_violations.append(str(p.relative_to(pkg_root)))

    # Ensure full package import does not import torch.
    importlib.import_module("shark_py")
    importlib.import_module("shark_py.slimevr")
    importlib.import_module("shark_py.shark")
    importlib.import_module("shark_py.io")
    torch_loaded = "torch" in sys.modules

    lifecycle_ok = True
    lifecycle_error: str | None = None
    if run_lifecycle:
        mgr = None
        replay_mgr = None
        skel = None
        try:
            from .io.replay_runner import ReplayIkHeadingManager
            from .shark.ik_heading_manager import IkHeadingManager
            from .slimevr.human_skeleton import HumanPoseManager, HumanSkeleton

            hpm = HumanPoseManager()
            skel = HumanSkeleton(hpm)
            nonexistent_cfg = pkg_root / "__verify_clean_nonexistent_config__.yml"
            mgr = IkHeadingManager(
                skel,
                configPath=nonexistent_cfg,
                startBackgroundWorker=False,
            )
            _ = mgr.forceRefreshSnapshot()
            skel_replay = HumanSkeleton(HumanPoseManager())
            replay_mgr = ReplayIkHeadingManager(skel_replay)
            _ = replay_mgr.latestSnapshot
        except Exception as exc:  # pragma: no cover - surfaced in report
            lifecycle_ok = False
            lifecycle_error = f"{type(exc).__name__}: {exc}"
        finally:
            if mgr is not None:
                try:
                    mgr.shutdown()
                except Exception:
                    lifecycle_ok = False
            if replay_mgr is not None:
                try:
                    replay_mgr.shutdown()
                except Exception:
                    lifecycle_ok = False
            mgr = None
            replay_mgr = None
            skel = None
            gc.collect()

    gc.collect()
    lingering_threads = _non_main_alive_threads()
    proc_stats = _get_psutil_process_stats()
    thread_env = {key: os.environ.get(key) for key in _THREAD_ENV_KEYS}

    checks = {
        "pure_ascii": len(ascii_violations) == 0,
        "zero_scratch_tokens": len(scratch_violations) == 0,
        "torch_not_imported": not torch_loaded,
        "lifecycle_clean": lifecycle_ok,
        "zero_lingering_threads": len(lingering_threads) == 0,
        "zero_child_processes": proc_stats["child_processes"] == 0,
        "zero_zombie_processes": proc_stats["zombie_processes"] == 0,
    }
    passed = all(checks.values())

    return {
        "passed": passed,
        "files_checked": len(py_files),
        "checks": checks,
        "ascii_violations": ascii_violations,
        "scratch_violations": scratch_violations,
        "torch_in_sys_modules": torch_loaded,
        "lifecycle_error": lifecycle_error,
        "lingering_threads": lingering_threads,
        "process": proc_stats,
        "thread_env": thread_env,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def _cmd_verify_clean(args: argparse.Namespace) -> int:
    report = verify_clean(run_lifecycle=not bool(args.skip_lifecycle))
    if args.json:
        print(json.dumps(report, indent=2), flush=True)
    else:
        proc = report["process"]
        rss_str = f"{proc['rss_mb']:.2f} MB" if proc["rss_mb"] is not None else "n/a"
        verdict = "PASS" if report["passed"] else "FAIL"
        print(
            f"VERIFY_CLEAN {verdict} | files={report['files_checked']} "
            f"| ascii_bad={len(report['ascii_violations'])} "
            f"| scratch_bad={len(report['scratch_violations'])} "
            f"| torch_loaded={report['torch_in_sys_modules']} "
            f"| lingering_threads={len(report['lingering_threads'])} "
            f"| children={proc['child_processes']} zombies={proc['zombie_processes']} "
            f"| rss={rss_str} | elapsed={report['elapsed_s']:.3f}s",
            flush=True,
        )
        if not report["passed"]:
            for name, ok in report["checks"].items():
                if not ok:
                    print(f"  FAIL check: {name}", flush=True)
            if report["ascii_violations"]:
                print(f"  ascii_violations: {report['ascii_violations']}", flush=True)
            if report["scratch_violations"]:
                print(f"  scratch_violations: {report['scratch_violations']}", flush=True)
            if report["lingering_threads"]:
                print(f"  lingering_threads: {report['lingering_threads']}", flush=True)
            if report["lifecycle_error"]:
                print(f"  lifecycle_error: {report['lifecycle_error']}", flush=True)
    return 0 if report["passed"] else 1


# ---------------------------------------------------------------------------
# Argument parser & main entrypoint
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    from .shark.bg_reference_estimator import BackgroundReferenceEstimator

    default_bg_lag = float(BackgroundReferenceEstimator.LAG_NOMINAL_S)
    default_bg_lat = float(BackgroundReferenceEstimator.DEFAULT_REPLAY_LATENCY_S)
    proj_root = _project_root()

    parser = argparse.ArgumentParser(
        prog="python -m shark_py",
        description="SHARK canonical Python reference CLI (replay, equalize, calib-eval, cmu-sil, spike-gate, verify-clean).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. replay
    p_rep = sub.add_parser(
        "replay",
        help="Run full-stack deterministic Etalon replay (replay_runner.run_etalon_replay).",
    )
    p_rep.add_argument("--slimebin", required=True, help="Path to SLIMEHR1 .slimebin file.")
    p_rep.add_argument("--events", default=None, help="Optional etalon events CSV path.")
    p_rep.add_argument("--out", default=None, help="Optional output JSON report path.")
    p_rep.add_argument("--dump-live-pose", default=None, help="Output path for SLIMELV2 pose dump.")
    p_rep.add_argument("--dump-status-json", default=None, help="Optional path for .status.json sidecar.")
    p_rep.add_argument(
        "--trace-window",
        type=_parse_trace_window,
        default=None,
        help="Emit 63-column ASCII trace CSV over t0:t1 seconds.",
    )
    p_rep.add_argument("--trace-hz", type=float, default=10.0, help="Trace CSV cadence in Hz (default 10.0).")
    p_rep.add_argument("--trace-out", default=None, help="Explicit output path for --trace-window CSV.")
    p_rep.add_argument("--no-leg-tweaks", action="store_true", help="Disable LegTweaks post-processing.")
    p_rep.add_argument("--warm-start", action="store_true", help="Load OTPE nominal edge priors as warm start.")
    p_rep.add_argument("--stride", type=int, default=1, help="Frame stride >= 1 (default 1).")
    p_rep.add_argument("--layout", type=int, choices=(6, 9), default=9, help="Tracker layout: 6 or 9 (default 9).")
    p_rep.add_argument("--max-frames", type=int, default=None, help="Optional cap on replayed frames.")
    p_rep.add_argument("--end-time-s", type=float, default=None, help="Optional end timestamp in seconds.")
    p_rep.add_argument("--no-bg-ref", action="store_true", help="Disable BackgroundReferenceEstimator.")
    p_rep.add_argument(
        "--bg-ref-lag-s",
        type=float,
        default=default_bg_lag,
        help=f"BackgroundReferenceEstimator nominal lag in seconds (default {default_bg_lag}).",
    )
    p_rep.add_argument(
        "--bg-ref-latency-s",
        type=float,
        default=default_bg_lat,
        help=f"BackgroundReferenceEstimator replay publish latency in seconds (default {default_bg_lat}).",
    )
    p_rep.add_argument("--profile", action="store_true", help="Enable and print StageProfile timing report.")

    # 2. equalize
    p_eq = sub.add_parser(
        "equalize",
        help="Run reference-seeded Equalize window replay (replay_runner.run_ref_seeded_replay).",
    )
    p_eq.add_argument("--slimebin", required=True, help="Path to SLIMEHR1 .slimebin file.")
    p_eq.add_argument("--seed-json", required=True, help="Path to Equalize seed JSON.")
    p_eq.add_argument("--dump-live-pose", required=True, help="Output path for SLIMELV2 pose dump.")
    p_eq.add_argument("--dump-status-json", default=None, help="Optional path for .status.json sidecar.")
    p_eq.add_argument("--no-leg-tweaks", action="store_true", help="Disable LegTweaks post-processing.")
    p_eq.add_argument("--no-bg-ref", action="store_true", help="Disable BackgroundReferenceEstimator.")
    p_eq.add_argument(
        "--bg-ref-lag-s",
        type=float,
        default=default_bg_lag,
        help=f"BackgroundReferenceEstimator nominal lag in seconds (default {default_bg_lag}).",
    )
    p_eq.add_argument(
        "--bg-ref-latency-s",
        type=float,
        default=default_bg_lat,
        help=f"BackgroundReferenceEstimator replay publish latency in seconds (default {default_bg_lat}).",
    )
    p_eq.add_argument("--max-frames", type=int, default=None, help="Optional cap on replayed frames.")
    p_eq.add_argument("--profile", action="store_true", help="Enable and print StageProfile timing report.")

    # 3. calib-eval
    p_cal = sub.add_parser(
        "calib-eval",
        help="Run full SHARK calibration suite (EtalonReplayRunner --calib-eval Python mirror).",
    )
    p_cal.add_argument(
        "sessions_dir_pos",
        nargs="?",
        default=None,
        help="Directory containing rec_*.slimebin recordings (or pass --sessions-dir).",
    )
    p_cal.add_argument(
        "--sessions-dir",
        default=None,
        help="Directory containing rec_*.slimebin recordings (overrides positional / SHARK_SESSIONS_DIR).",
    )
    p_cal.add_argument("--out", default="", help="Optional output JSON report path.")
    p_cal.add_argument("--workers", type=int, default=None, help="Max ProcessPoolExecutor workers.")
    p_cal.add_argument("--no-parallel", action="store_true", help="Run sequentially in-process.")
    p_cal.add_argument("--rss-check", action="store_true", help="Run isolated 45 MB ballast RSS check.")
    p_cal.add_argument("--indent", type=int, default=None, help="Optional JSON indentation (default compact).")

    # 4. cmu-sil
    p_sil = sub.add_parser(
        "cmu-sil",
        help="Run the 27/27 120 Hz CMU MoCap SIL regression check.",
    )
    p_sil.add_argument(
        "--engine",
        choices=("python", "java"),
        default="python",
        help="Execution engine: 'python' (default, evaluates 'shark_py') or 'java' (evaluates 'raw' unless --target is set).",
    )
    p_sil.add_argument(
        "--target",
        nargs="+",
        default=None,
        help="Target to evaluate: 'shark_py', 'raw', or 'python-module <path.py:func_name>' (default: 'shark_py' for --engine python).",
    )
    sil_mode = p_sil.add_mutually_exclusive_group()
    sil_mode.add_argument("--quick", action="store_true", help="Run the 8 flagship clips.")
    sil_mode.add_argument("--full", action="store_true", help="Run all 27 curated 120 Hz clips (default).")
    p_sil.add_argument("--clips", nargs="+", default=None, help="Specific clip stems or substrings.")
    p_sil.add_argument(
        "--cmu-dir",
        default=str(proj_root / "data" / "cmu_mocap" / "data"),
        help="Path to CMU BVH data directory.",
    )
    p_sil.add_argument("--workers", type=int, default=None, help="Max worker processes.")
    p_sil.add_argument("--max-speed", action="store_true", help="Use max CPU workers without RAM reserve cap.")
    p_sil.add_argument("--json-out", default=None, help="Optional JSON report path.")
    p_sil.add_argument("--quiet", action="store_true", help="Suppress per-clip progress lines.")

    # 5. spike-gate
    p_sg = sub.add_parser(
        "spike-gate",
        help="Run multi-clip ProcessPoolExecutor batch replay or tools/run_ref_spike_gate.py --engine python.",
    )
    p_sg.add_argument(
        "--engine",
        choices=("python", "java", "both"),
        default="python",
        help="Replay engine when dispatching to run_ref_spike_gate.py (default: python).",
    )
    p_sg.add_argument(
        "--slimebins",
        nargs="+",
        default=None,
        help="Explicit .slimebin files or directory to run directly via run_batch_replays.",
    )
    p_sg.add_argument(
        "--batch",
        action="store_true",
        help="Force direct multi-clip run_batch_replays on --sessions-dir.",
    )
    sg_mode = p_sg.add_mutually_exclusive_group()
    sg_mode.add_argument("--all", action="store_true", help="Run all recordings in sessions dir.")
    sg_mode.add_argument("--quick", action="store_true", help="Run flagship quick subset.")
    p_sg.add_argument("--recordings", nargs="+", default=None, help="Recording IDs/substrings.")
    p_sg.add_argument("--layout", type=int, choices=(6, 9), default=9, help="Tracker layout (default 9).")
    p_sg.add_argument("--stride", type=int, default=1, help="Replay frame stride (default 1).")
    p_sg.add_argument("--workers", type=int, default=None, help="Max parallel worker processes.")
    p_sg.add_argument("--max-speed", action="store_true", help="Forward --max-speed to spike gate.")
    p_sg.add_argument("--no-leg-tweaks", action="store_true", help="Disable LegTweaks in batch mode.")
    p_sg.add_argument("--no-bg-ref", action="store_true", help="Disable BgRef in batch mode.")
    p_sg.add_argument("--max-frames", type=int, default=None, help="Optional frame cap in batch mode.")
    p_sg.add_argument(
        "--sessions-dir",
        default=str(proj_root / "sessions_highrate"),
        help="Directory containing .slimebin recordings.",
    )
    p_sg.add_argument(
        "--events",
        default=str(proj_root / "etalon" / "events.csv"),
        help="Events CSV path.",
    )
    p_sg.add_argument("--json-out", default=None, help="Optional output JSON report path.")

    # 6. verify-clean
    p_vc = sub.add_parser(
        "verify-clean",
        help="Verify pure ASCII, zero scratch tokens, zero torch import, and clean start/shutdown.",
    )
    p_vc.add_argument("--json", action="store_true", help="Emit full verification report as JSON.")
    p_vc.add_argument(
        "--skip-lifecycle",
        action="store_true",
        help="Skip IkHeadingManager start/shutdown cycle check.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI entrypoint with single-thread BLAS pinning and try/finally cleanup."""
    pin_single_thread_env()
    parser = build_cli_parser()

    arg_list = list(sys.argv[1:] if argv is None else argv)
    extra_args: list[str] = []
    if arg_list and arg_list[0] == "spike-gate":
        ns, extra_args = parser.parse_known_args(arg_list)
    else:
        ns = parser.parse_args(arg_list)

    try:
        if ns.command == "replay":
            return _cmd_replay(ns)
        if ns.command == "equalize":
            return _cmd_equalize(ns)
        if ns.command == "calib-eval":
            return _cmd_calib_eval(ns)
        if ns.command == "cmu-sil":
            return _cmd_cmu_sil(ns)
        if ns.command == "spike-gate":
            return _cmd_spike_gate(ns, extra_args)
        if ns.command == "verify-clean":
            return _cmd_verify_clean(ns)
        parser.error(f"Unknown command: {ns.command}")
        return 2
    finally:
        gc.collect()


__all__ = [
    "build_cli_parser",
    "main",
    "pin_single_thread_env",
    "verify_clean",
]


if __name__ == "__main__":
    raise SystemExit(main())
