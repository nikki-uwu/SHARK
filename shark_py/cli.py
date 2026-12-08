"""Unified CLI for SHARK Python (``python -m shark_py``)."""
from __future__ import annotations

import argparse, gc, importlib, importlib.util, json, math, os, subprocess, sys, threading, time
from pathlib import Path
from typing import Any, Sequence

_THREAD_ENV_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
_FORBIDDEN_SCRATCH_TOKEN = "to_" + "delete"
_DEFAULT_BG_LAG_S, _DEFAULT_BG_LATENCY_S = 15.0, 0.5


def pin_single_thread_env() -> dict[str, str]:
    for k in _THREAD_ENV_KEYS:
        os.environ[k] = "1"
    return {k: os.environ[k] for k in _THREAD_ENV_KEYS}


def _package_root() -> Path: return Path(__file__).resolve().parent
def _project_root() -> Path: return _package_root().parent


def _parse_trace_window(raw: str) -> tuple[float, float]:
    parts = raw.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid --trace-window (expected t0:t1): {raw}")
    try:
        t0, t1 = float(parts[0].strip()), float(parts[1].strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid --trace-window floats: {raw}") from exc
    if not (math.isfinite(t0) and math.isfinite(t1) and t0 <= t1):
        raise argparse.ArgumentTypeError(f"Invalid --trace-window bounds: {raw}")
    return (t0, t1)


def _get_psutil_process_stats() -> dict[str, Any]:
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        rss_mb = round(float(proc.memory_info().rss) / 1048576.0, 2)
        child_pids, zombie_pids = [], []
        for ch in proc.children(recursive=True):
            try:
                child_pids.append(int(ch.pid))
                if ch.status() == psutil.STATUS_ZOMBIE:
                    zombie_pids.append(int(ch.pid))
            except Exception:
                continue
        return {"psutil_available": True, "rss_mb": rss_mb, "child_processes": len(child_pids), "zombie_processes": len(zombie_pids), "child_pids": child_pids}
    except ImportError:
        return {"psutil_available": False, "rss_mb": None, "child_processes": 0, "zombie_processes": 0, "child_pids": []}


def _load_tool_module(tool_path: Path, mod_name: str) -> Any:
    if not tool_path.is_file():
        raise FileNotFoundError(f"Required tool script not found: {tool_path}")
    tdir = str(tool_path.parent)
    if tdir not in sys.path:
        sys.path.insert(0, tdir)
    spec = importlib.util.spec_from_file_location(mod_name, str(tool_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec for {tool_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cmd_replay(args: argparse.Namespace) -> int:
    from .io.replay_runner import EtalonReplayConfig, StageProfile, run_etalon_replay

    prof = StageProfile(enabled=bool(args.profile))
    cfg = EtalonReplayConfig(
        slimebin_path=args.slimebin, events_path=args.events, out_json_path=args.out,
        dump_live_pose_path=args.dump_live_pose, dump_status_json_path=args.dump_status_json,
        trace_window=args.trace_window, trace_hz=float(args.trace_hz), trace_out_path=args.trace_out,
        no_leg_tweaks=bool(args.no_leg_tweaks), warm_start=bool(args.warm_start), stride=int(args.stride),
        layout=int(args.layout), max_frames=args.max_frames, end_time_s=args.end_time_s,
        bg_ref_enabled=not bool(args.no_bg_ref), bg_ref_lag_s=float(args.bg_ref_lag_s),
        bg_ref_latency_s=float(args.bg_ref_latency_s), profile_stages=bool(args.profile),
        pose_disagreement_guard=bool(args.pose_disagreement_guard),
    )
    res = run_etalon_replay(cfg, profile=prof)
    sm, bg = res["summary"], res["background_reference"]
    print(f"ETALON_OK recording={res['recording']} frames={res['n_frames_replayed']} layout={res['layout']}T stride={res['stride']} n_green={sm['final_n_green']}/{sm['final_active_edges']} nans={sm['nan_count']} max_stretch_mm={sm['max_bone_stretch_mm']:.6f} bg_solves={bg.get('solves_completed', 0)} fps={res['fps']:.1f} wall={res['elapsed_s']:.2f}s", flush=True)
    if prof.enabled:
        print(prof.format_report(), flush=True)
    return 0


def _cmd_equalize(args: argparse.Namespace) -> int:
    from .io.replay_runner import RefSeededReplayConfig, StageProfile, run_ref_seeded_replay

    prof = StageProfile(enabled=bool(args.profile))
    cfg = RefSeededReplayConfig(
        slimebin_path=args.slimebin, seed_json_path=args.seed_json, dump_live_pose_path=args.dump_live_pose,
        dump_status_json_path=args.dump_status_json, no_leg_tweaks=bool(args.no_leg_tweaks),
        bg_ref_enabled=not bool(args.no_bg_ref), bg_ref_lag_s=float(args.bg_ref_lag_s),
        bg_ref_latency_s=float(args.bg_ref_latency_s), max_frames=args.max_frames, profile_stages=bool(args.profile),
    )
    res = run_ref_seeded_replay(cfg, profile=prof)
    bg = res["background_reference"]
    print(f"REF_SEEDED_OK frames={res['n_frames_replayed']} range=[{res['f_start']}..{res['f_end']}] layout={res['layout']}T t0_max_err={res['t0_max_err_deg']:.4f} deg psi_updates={res['psi_updates_midclip']} strap_locked={res['strap_locked']} n_green={res['n_green']} bg_ref={bg['enabled']} bg_solves={bg.get('solves_completed', 0)} server={res['server_version']} wall={res['wall_s']:.2f}s", flush=True)
    if prof.enabled:
        print(prof.format_report(), flush=True)
    return 0


def _cmd_calib_eval(args: argparse.Namespace) -> int:
    from .io.calib_eval import _resolve_sessions_dir, run_calib_eval

    sdir_raw = args.sessions_dir or args.sessions_dir_pos or os.environ.get("SHARK_SESSIONS_DIR", "")
    sdir = _resolve_sessions_dir(sdir_raw)
    if sdir is None:
        raise ValueError("calib-eval requires sessions dir via positional arg, --sessions-dir, or SHARK_SESSIONS_DIR.")
    rep = run_calib_eval(sdir, workers=args.workers, parallel=not bool(args.no_parallel), rss_check=bool(args.rss_check))
    payload = json.dumps(rep, indent=args.indent, separators=(",", ":") if args.indent is None else (",", ": "), allow_nan=False)
    if args.out:
        out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(payload, encoding="ascii")
        ti = rep["timing_s"]
        print(f"CALIB_EVAL_OK real={rep['n_real_slices_ok']}/{rep['n_real_slices_total']} (FA={rep['real_false_accepts']} FR={rep['real_false_rejects']}) synth={rep['n_synth_pass']}/{rep['n_synth_statures']} mount_arms={rep['n_continuous_mount_arms_pass']}/{rep['n_continuous_mount_arms_total']} cv_max={rep['cv_prop_max_pct']}% total={ti['total_s']}s workers={ti['workers']} zombies={ti['zombie_children']} -> {out_p}", flush=True)
    else:
        print(payload, flush=True)
    return 0


def _cmd_cmu_sil(args: argparse.Namespace) -> int:
    tool_path = _project_root() / "tools" / "run_cmu_sil_check.py"
    mod = _load_tool_module(tool_path, tool_path.stem)
    use_quick = bool(args.quick)
    use_full = bool(args.full) or (not use_quick and not args.clips)
    cmu_dir = Path(args.cmu_dir) if args.cmu_dir is not None else mod.DEFAULT_CMU_DATA_DIR
    return int(mod.run_sil_check(
        target_tokens=list(args.target) if args.target else None, quick=use_quick, full=use_full,
        clip_filters=list(args.clips) if args.clips else None, cmu_data_dir=cmu_dir,
        json_out=Path(args.json_out) if args.json_out is not None else None, quiet=bool(args.quiet),
        workers=args.workers, max_speed=bool(args.max_speed), engine=args.engine,
    ))


def _run_spike_batch(paths: list[Path], args: argparse.Namespace, tag: str) -> int:
    from .io.replay_runner import EtalonReplayConfig, run_batch_replays

    cfgs = [EtalonReplayConfig(slimebin_path=str(p), events_path=str(args.events) if args.events else None, layout=int(args.layout), stride=int(args.stride), no_leg_tweaks=bool(args.no_leg_tweaks), bg_ref_enabled=not bool(args.no_bg_ref), max_frames=args.max_frames, profile_stages=False) for p in paths]
    results = run_batch_replays(cfgs, max_workers=args.workers)
    n_ok = sum(1 for r in results if int(r["summary"]["nan_count"]) == 0)
    if args.json_out:
        out_p = Path(args.json_out); out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
    print(f"{tag} passed={n_ok}/{len(results)}", flush=True)
    return 0 if n_ok == len(results) else 1


def _cmd_spike_gate(args: argparse.Namespace, extra_args: list[str]) -> int:
    if args.slimebins or args.batch:
        paths: list[Path] = []
        if args.slimebins:
            for item in args.slimebins:
                p = Path(item); paths.extend(sorted(p.glob("*.slimebin")) if p.is_dir() else [p])
        else:
            sdir = Path(args.sessions_dir)
            if not sdir.is_dir():
                raise FileNotFoundError(f"Sessions directory not found: {sdir}")
            paths.extend(sorted(sdir.glob("*.slimebin")))
        if not paths:
            raise ValueError("No .slimebin recordings found for spike-gate batch replay.")
        return _run_spike_batch(paths, args, "SPIKE_GATE_BATCH_OK")

    gate_script = _project_root() / "tools" / "run_ref_spike_gate.py"
    txt = gate_script.read_text(encoding="utf-8", errors="replace") if gate_script.is_file() else ""
    supports_engine = '"--engine"' in txt or "'--engine'" in txt
    if gate_script.is_file() and (supports_engine or args.engine != "python"):
        cmd = [sys.executable, str(gate_script)] + (["--engine", args.engine] if supports_engine else [])
        cmd += [f for f, v in (("--all", args.all), ("--quick", args.quick), ("--max-speed", args.max_speed)) if v]
        if args.recordings:
            cmd += ["--recordings", *args.recordings]
        cmd += ["--layout", str(args.layout), "--stride", str(args.stride)]
        for f, v in (("--workers", args.workers), ("--sessions-dir", args.sessions_dir), ("--events", args.events), ("--json-out", args.json_out)):
            if v is not None:
                cmd += [f, str(v)]
        return int(subprocess.run(cmd + extra_args, env={**os.environ, **{k: "1" for k in _THREAD_ENV_KEYS}}, check=False).returncode)

    sdir = Path(args.sessions_dir)
    if not sdir.is_dir():
        raise FileNotFoundError(f"Sessions directory not found: {sdir}")
    all_bins = sorted(sdir.glob("*.slimebin"))
    if args.recordings:
        pats = [tok.strip() for raw in args.recordings for tok in raw.split(",") if tok.strip()]
        selected = [p for p in all_bins if any(pat in p.name for pat in pats)]
    else:
        selected = all_bins[:4] if args.quick else all_bins
    if not selected:
        raise ValueError(f"No .slimebin recordings matched in {sdir}")
    return _run_spike_batch(selected, args, "SPIKE_GATE_PYTHON_BATCH")


def verify_clean(*, run_lifecycle: bool = True) -> dict[str, Any]:
    t0, pkg_root = time.perf_counter(), _package_root()
    py_files, ascii_bad, scratch_bad = [], [], []
    for p in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        py_files.append(p)
        raw = p.read_bytes()
        bad = [idx for idx, b in enumerate(raw) if b > 127]
        if bad:
            ascii_bad.append({"file": str(p.relative_to(pkg_root)), "count": len(bad), "first_byte_offset": bad[0]})
        if _FORBIDDEN_SCRATCH_TOKEN in raw.decode("utf-8", errors="replace").lower():
            scratch_bad.append(str(p.relative_to(pkg_root)))

    imports_ok, import_error = True, None
    try:
        for m in ("shark_py", "shark_py.cli", "shark_py.slimevr", "shark_py.shark", "shark_py.io", "shark_py.io.calib_eval", "shark_py.slimevr.math_quat", "shark_py.slimevr.bone", "shark_py.slimevr.tracker", "shark_py.slimevr.human_skeleton", "shark_py.slimevr.stay_aligned", "shark_py.slimevr.leg_tweaks", "shark_py.shark.ik_math", "shark_py.shark.ik_capture_buffer"):
            importlib.import_module(m)
    except Exception as exc:
        imports_ok, import_error = False, f"{type(exc).__name__}: {exc}"
    torch_loaded = "torch" in sys.modules

    lifecycle_ok, lifecycle_error = True, None
    if run_lifecycle and imports_ok:
        try:
            from .slimevr.human_skeleton import HumanSkeleton

            skel = HumanSkeleton(); skel.update_pose(1_000_000_000); del skel
        except Exception as exc:
            lifecycle_ok, lifecycle_error = False, f"{type(exc).__name__}: {exc}"

    gc.collect()
    main_t = threading.main_thread()
    lingering = [t.name for t in threading.enumerate() if t is not main_t and t.is_alive()]
    proc_stats = _get_psutil_process_stats()
    checks = {"pure_ascii": not ascii_bad, "zero_scratch_tokens": not scratch_bad, "imports_clean": imports_ok, "torch_not_imported": not torch_loaded, "lifecycle_clean": lifecycle_ok, "zero_lingering_threads": not lingering, "zero_child_processes": proc_stats["child_processes"] == 0, "zero_zombie_processes": proc_stats["zombie_processes"] == 0}
    return {"passed": all(checks.values()), "files_checked": len(py_files), "checks": checks, "ascii_violations": ascii_bad, "scratch_violations": scratch_bad, "import_error": import_error, "torch_in_sys_modules": torch_loaded, "lifecycle_error": lifecycle_error, "lingering_threads": lingering, "process": proc_stats, "thread_env": {k: os.environ.get(k) for k in _THREAD_ENV_KEYS}, "elapsed_s": round(time.perf_counter() - t0, 4)}


def _cmd_build(args: argparse.Namespace) -> int:
    from .numba_build import run_build

    rep = run_build(
        targets=str(args.targets),
        with_calib=bool(args.with_calib),
        workers=args.workers,
        free_cores=int(args.free_cores),
        opt=args.opt,
        prune_gb=args.prune_gb,
        check_only=bool(args.check_only),
        verbose=not bool(args.json),
    )
    if args.json:
        print(json.dumps(rep, indent=2), flush=True)
    return 0 if rep.get("ok", False) else 1


def _cmd_verify_clean(args: argparse.Namespace) -> int:
    rep = verify_clean(run_lifecycle=not bool(args.skip_lifecycle))
    if args.json:
        print(json.dumps(rep, indent=2), flush=True)
    else:
        proc = rep["process"]
        rss = f"{proc['rss_mb']:.2f} MB" if proc["rss_mb"] is not None else "n/a"
        print(f"VERIFY_CLEAN {'PASS' if rep['passed'] else 'FAIL'} | files={rep['files_checked']} | ascii_bad={len(rep['ascii_violations'])} | scratch_bad={len(rep['scratch_violations'])} | torch_loaded={rep['torch_in_sys_modules']} | lingering_threads={len(rep['lingering_threads'])} | children={proc['child_processes']} zombies={proc['zombie_processes']} | rss={rss} | elapsed={rep['elapsed_s']:.3f}s", flush=True)
        if not rep["passed"]:
            for name, ok in rep["checks"].items():
                if not ok:
                    print(f"  FAIL check: {name}", flush=True)
            for k in ("ascii_violations", "scratch_violations", "import_error", "lifecycle_error", "lingering_threads"):
                if rep[k]:
                    print(f"  {k}: {rep[k]}", flush=True)
    return 0 if rep["passed"] else 1


def _add_specs(p: argparse.ArgumentParser, specs: Sequence[tuple[str, dict[str, Any]]]) -> None:
    for flag, kw in specs:
        p.add_argument(flag, **kw)


def build_cli_parser() -> argparse.ArgumentParser:
    proj = _project_root()
    p = argparse.ArgumentParser(prog="python -m shark_py", description="SHARK canonical Python reference CLI.")
    sub = p.add_subparsers(dest="command", required=True)
    common_rep = (
        ("--slimebin", {"required": True, "help": "Path to SLIMEHR1 .slimebin file."}),
        ("--dump-status-json", {"default": None, "help": "Optional .status.json sidecar path."}),
        ("--no-leg-tweaks", {"action": "store_true", "help": "Disable LegTweaks."}),
        ("--no-bg-ref", {"action": "store_true", "help": "Disable BackgroundReferenceEstimator."}),
        ("--bg-ref-lag-s", {"type": float, "default": _DEFAULT_BG_LAG_S, "help": "BgRef nominal lag (s)."}),
        ("--bg-ref-latency-s", {"type": float, "default": _DEFAULT_BG_LATENCY_S, "help": "BgRef publish latency (s)."}),
        ("--max-frames", {"type": int, "default": None, "help": "Optional frame cap."}),
        ("--profile", {"action": "store_true", "help": "Print StageProfile timing report."}),
    )
    _add_specs(sub.add_parser("replay", help="Run full-stack deterministic Etalon replay."), common_rep + (
        ("--events", {"default": None}), ("--out", {"default": None}), ("--dump-live-pose", {"default": None}),
        ("--trace-window", {"type": _parse_trace_window, "default": None}), ("--trace-hz", {"type": float, "default": 10.0}),
        ("--trace-out", {"default": None}), ("--warm-start", {"action": "store_true"}),
        ("--stride", {"type": int, "default": 1}), ("--layout", {"type": int, "choices": (6, 9), "default": 9}),
        ("--end-time-s", {"type": float, "default": None}),
        ("--pose-disagreement-guard", {"action": "store_true", "help": "Enable K9 HighDisturbanceTrackerFilter."}),
    ))
    _add_specs(sub.add_parser("equalize", help="Run reference-seeded Equalize window replay."), common_rep + (
        ("--seed-json", {"required": True}), ("--dump-live-pose", {"required": True}),
    ))
    _add_specs(sub.add_parser("calib-eval", help="Run full SHARK calibration suite (19 real + 15 synth + mount + ftsetup)."), (
        ("sessions_dir_pos", {"nargs": "?", "default": None}), ("--sessions-dir", {"default": None}), ("--out", {"default": ""}),
        ("--workers", {"type": int, "default": None}), ("--no-parallel", {"action": "store_true"}),
        ("--rss-check", {"action": "store_true"}), ("--indent", {"type": int, "default": None}),
    ))
    p_sil = sub.add_parser("cmu-sil", help="Run 27/27 120 Hz CMU MoCap SIL regression check.")
    sil_m = p_sil.add_mutually_exclusive_group()
    sil_m.add_argument("--quick", action="store_true"); sil_m.add_argument("--full", action="store_true")
    _add_specs(p_sil, (
        ("--engine", {"choices": ("python", "java"), "default": "python"}), ("--target", {"nargs": "+", "default": None}),
        ("--clips", {"nargs": "+", "default": None}), ("--cmu-dir", {"default": str(proj / "data" / "cmu_mocap" / "data")}),
        ("--workers", {"type": int, "default": None}), ("--max-speed", {"action": "store_true"}),
        ("--json-out", {"default": None}), ("--quiet", {"action": "store_true"}),
    ))
    p_sg = sub.add_parser("spike-gate", help="Run multi-clip batch replay or run_ref_spike_gate.py.")
    sg_m = p_sg.add_mutually_exclusive_group()
    sg_m.add_argument("--all", action="store_true"); sg_m.add_argument("--quick", action="store_true")
    _add_specs(p_sg, (
        ("--engine", {"choices": ("python", "java", "both"), "default": "python"}), ("--slimebins", {"nargs": "+", "default": None}),
        ("--batch", {"action": "store_true"}), ("--recordings", {"nargs": "+", "default": None}),
        ("--layout", {"type": int, "choices": (6, 9), "default": 9}), ("--stride", {"type": int, "default": 1}),
        ("--workers", {"type": int, "default": None}), ("--max-speed", {"action": "store_true"}),
        ("--no-leg-tweaks", {"action": "store_true"}), ("--no-bg-ref", {"action": "store_true"}),
        ("--max-frames", {"type": int, "default": None}), ("--sessions-dir", {"default": str(proj / "sessions_highrate")}),
        ("--events", {"default": str(proj / "etalon" / "events.csv")}), ("--json-out", {"default": None}),
    ))
    _add_specs(sub.add_parser("build", help="Pre-compile Numba disk cache in 2 phases (leaf warmup + parallel seams/kernels)."), (
        ("--targets", {"default": "all", "help": "Target preset (all, replay, bgref, calib) or comma-separated worker names."}),
        ("--with-calib", {"action": "store_true", "help": "Include calib_map (box_lm_step) target."}),
        ("--workers", {"type": int, "default": None, "help": "Max Phase-2 parallel workers."}),
        ("--free-cores", {"type": int, "default": 1, "help": "Physical CPU cores kept free (default: 1)."}),
        ("--opt", {"choices": ("0", "1", "2", "3"), "default": None, "help": "Override NUMBA_OPT for this build."}),
        ("--prune-gb", {"type": float, "default": None, "help": "Optional LRU cache cap in GiB after build."}),
        ("--check-only", {"action": "store_true", "help": "Check replay cache warmth without compiling."}),
        ("--json", {"action": "store_true", "help": "Emit JSON build report."}),
    ))
    _add_specs(sub.add_parser("verify-clean", help="Verify ASCII, zero scratch tokens, zero torch, clean lifecycle."), (
        ("--json", {"action": "store_true"}), ("--skip-lifecycle", {"action": "store_true"}),
    ))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    pin_single_thread_env()
    parser = build_cli_parser()
    arg_list = list(sys.argv[1:] if argv is None else argv)
    ns, extra = parser.parse_known_args(arg_list) if (arg_list and arg_list[0] == "spike-gate") else (parser.parse_args(arg_list), [])
    handlers = {"build": _cmd_build, "replay": _cmd_replay, "equalize": _cmd_equalize, "calib-eval": _cmd_calib_eval, "cmu-sil": _cmd_cmu_sil, "verify-clean": _cmd_verify_clean}
    try:
        if ns.command == "spike-gate":
            return _cmd_spike_gate(ns, extra)
        if ns.command in handlers:
            return handlers[ns.command](ns)
        parser.error(f"Unknown command: {ns.command}")
        return 2
    finally:
        gc.collect()


__all__ = ["build_cli_parser", "main", "pin_single_thread_env", "verify_clean"]
if __name__ == "__main__":
    raise SystemExit(main())
