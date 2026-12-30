"""Standalone CLI runner for SHARK Unified Proportions & Mounting v4.0 (R1-R12).

Runs the offline unified calibration pipeline on a SLIMEHR1 or SLIMEHR2 .slimebin
capture in either:
  - fts: First-Time Setup (solves proportions + mounting + strap offsets)
  - am : Auto-Mount (fixes bone lengths and solves mounting + strap offsets)

By default, writes zero files to disk unless --out-json is explicitly provided.
Pure ASCII.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np  # noqa: E402

from pipeline_r1_r12 import (  # noqa: E402
    load_canonical_bones_m,
    load_meta_bones_m,
    run_pipeline_r1_r12,
)


def _extract_finite_bones(raw_map: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in raw_map.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            if math.isfinite(fv):
                out[str(k)] = fv
    return out


def _load_props_json(props_path: Path, user_name: str) -> dict[str, float]:
    data = json.loads(props_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {props_path}")

    # Format 1: {"users": {<user>: {"boneOffsets": {...}}}}
    users = data.get("users")
    if isinstance(users, dict):
        if user_name not in users:
            raise KeyError(
                f"User {user_name!r} not found in {props_path} (available: {sorted(users)})"
            )
        entry = users[user_name]
        if isinstance(entry, dict) and isinstance(entry.get("boneOffsets"), dict):
            bones = _extract_finite_bones(entry["boneOffsets"])
            if bones:
                return bones
        raise ValueError(f"No valid boneOffsets for user {user_name!r} in {props_path}")

    # Format 2: {"boneOffsets": {...}}
    bo = data.get("boneOffsets")
    if isinstance(bo, dict):
        bones = _extract_finite_bones(bo)
        if bones:
            return bones
        raise ValueError(f"Empty or non-numeric boneOffsets in {props_path}")

    # Format 3: flat {bone_name: meters}
    bones = _extract_finite_bones(data)
    if bones:
        return bones
    raise ValueError(f"Could not extract numeric bone offsets from {props_path}")


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return str(obj)


def _fmt_float(val: Any, fmt: str = ".3f", suffix: str = "") -> str:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(fv):
        return "n/a"
    return f"{fv:{fmt}}{suffix}"


def _build_export_payload(
    slimebin_path: Path,
    mode: str,
    bone_source: str,
    scale_source: str,
    use_tau: bool,
    out: dict[str, Any],
) -> dict[str, Any]:
    r8_f = out.get("r8_final") or {}
    r9_f = out.get("r9_final") or {}
    r10 = out.get("r10") or {}
    r11 = out.get("r11") or {}
    r12 = out.get("r12") or {}
    meta = out.get("meta") or {}

    mounts_export: dict[str, Any] = {}
    lmv = r12.get("local_mounts_verified") if isinstance(r12, dict) else None
    if isinstance(lmv, dict):
        for slot, m in lmv.items():
            dxz = m.get("dxz_rad", [0.0, 0.0])
            mounts_export[slot] = {
                "phi_deg": math.degrees(float(m.get("phi_rad", float("nan")))),
                "phi_solved_deg": math.degrees(float(m.get("phi_solved_rad", float("nan")))),
                "dy_deg": math.degrees(float(m.get("dy_rad", float("nan")))),
                "dx_deg": math.degrees(float(dxz[0])) if len(dxz) >= 2 else 0.0,
                "dz_deg": math.degrees(float(dxz[1])) if len(dxz) >= 2 else 0.0,
                "sigma_local_deg": float(m.get("sigma_local_deg", float("nan"))),
                "gamma_local": float(m.get("gamma_local", float("nan"))),
                "local_s2s_obs": bool(m.get("local_s2s_obs", False)),
                "z2_ambiguous": bool(m.get("z2_ambiguous", False)),
                "attachment_stale_at_end": bool(m.get("attachment_stale_at_end", False)),
            }

    return _to_json_safe(
        {
            "capture": str(slimebin_path),
            "format": meta.get("format", "unknown"),
            "duration_s": meta.get("duration_s"),
            "cli_mode": mode,
            "bone_source": bone_source,
            "scale_source": scale_source,
            "use_openvr_pose_lead_tau": bool(use_tau),
            "openvr_pose_lead_tau": out.get("openvr_pose_lead_tau"),
            "summary": out.get("summary", {}),
            "timings_s": out.get("timings_s", {}),
            "bones_m": out.get("bones_m") or r8_f.get("bones_m", {}),
            "floor": {
                "y_floor_m": r8_f.get("y_floor_m"),
                "raw_y_floor_m": r8_f.get("raw_y_floor_m", r8_f.get("y_floor_m")),
                "floor_status": r8_f.get("floor_status"),
                "floor_height_warning": r8_f.get("floor_height_warning"),
                "suggested_floor_offset_m": r8_f.get("suggested_floor_offset_m"),
                "floor_warning_message": r8_f.get("floor_warning_message", ""),
                "floor_sensitivity": r8_f.get("floor_sensitivity"),
            },
            "observability": {
                "global_heading_status": r12.get("global_heading_status"),
                "global_room_yaw_obs": r12.get("global_room_yaw_obs"),
                "sigma_global_deg": r12.get("sigma_global_deg"),
                "local_obs_count": r12.get("local_obs_count"),
                "local_total_count": r12.get("local_total_count"),
                "am_minus_anchor_deg": r12.get("am_minus_anchor_deg"),
            },
            "mounts": mounts_export,
            "straps": r12.get("straps", {}),
            "arms_solved": r9_f.get("arms_solved", []),
            "r10": {
                "cusum_slips": r10.get("cusum_slips", []),
                "svf_slips": r10.get("svf_slips", []),
                "gpcb_slips": r10.get("gpcb_slips", []),
                "rejected_bouts": r10.get("rejected_bouts", []),
                "slip_warnings": r10.get("slip_warnings", []),
                "attachment_stale_at_end": r10.get("attachment_stale_at_end", {}),
            },
            "r11": {
                "n_escapes": r11.get("n_escapes", 0),
                "z2_ambiguous_slots": r11.get("z2_ambiguous_slots", []),
            },
        }
    )


def _print_summary(
    slimebin_path: Path,
    cli_mode: str,
    bone_source: str,
    use_tau: bool,
    out: dict[str, Any],
) -> None:
    summ = out.get("summary") or {}
    meta = out.get("meta") or {}
    r8_f = out.get("r8_final") or {}
    r12 = out.get("r12") or {}
    timings = out.get("timings_s") or {}

    print("=== SHARK Unified Proportions & Mounting v4.0 ===")
    print(f"Capture               : {slimebin_path}")
    print(
        f"Format / Duration     : {meta.get('format', 'unknown')} / "
        f"{_fmt_float(meta.get('duration_s'), '.2f', ' s')}"
    )
    print(f"Mode                  : {cli_mode} (solver={summ.get('mode', cli_mode)})")
    print(f"Bone Source           : {bone_source}")
    print(f"Global optical shift  : {'ON' if use_tau else 'OFF'}")
    print(f"Local HEAD-CHEST lead : {1e3 * summ.get('local_hc_tau_s', 0.0):+.1f} ms")
    if summ.get("lying_only_clip", False):
        print("No standing reference. Local confidence does not verify a standing mount.")
    if use_tau and isinstance(out.get("openvr_pose_lead_tau"), dict):
        tinfo = out["openvr_pose_lead_tau"]
        print(
            f"  tau available       : {tinfo.get('available')} | "
            f"tau_s_by_slot={tinfo.get('tau_s_by_slot')}"
        )

    print("")
    print("--- Calibration Summary ---")
    print(f"eye_height_m          : {_fmt_float(summ.get('eye_height_m'), '.4f', ' m')}")
    print(
        f"y_floor_m             : {_fmt_float(summ.get('y_floor_m'), '.4f', ' m')} "
        f"(raw={_fmt_float(r8_f.get('raw_y_floor_m', summ.get('y_floor_m')), '.4f', ' m')}, "
        f"status={r8_f.get('floor_status', 'n/a')})"
    )
    print(f"psi_body0_deg         : {_fmt_float(summ.get('psi_body0_deg'), '+.3f', ' deg')}")
    print(f"psi_body0_export_deg  : {_fmt_float(summ.get('psi_body0_export_deg'), '+.3f', ' deg')}")
    print(
        f"global_heading_status : {summ.get('global_heading_status', 'n/a')} "
        f"(sigma_global={_fmt_float(r12.get('sigma_global_deg'), '.3f', ' deg')})"
    )
    print(
        f"local_obs_count       : {summ.get('local_obs_count', 0)} / "
        f"{r12.get('local_total_count', 0)}"
    )
    print(f"arms_solved           : {summ.get('arms_solved', [])}")
    print(f"n_escapes             : {summ.get('n_escapes', 0)}")
    slips = summ.get("r10_slips", [])
    rejected = summ.get("r10_rejected", [])
    print(f"r10_slips             : {len(slips)}")
    print(f"r10_rejected          : {len(rejected)}")
    print(f"z2_ambiguous_slots    : {summ.get('z2_ambiguous_slots', [])}")

    lmv = r12.get("local_mounts_verified") if isinstance(r12, dict) else None
    if isinstance(lmv, dict) and lmv:
        print("")
        print("--- Per-Slot Mounting Angles (deg) ---")
        print(
            f"{'Slot':8s} {'phi_deg':>10s} {'dy_deg':>10s} {'dx_deg':>9s} "
            f"{'dz_deg':>9s} {'sig_deg':>9s} {'obs':>5s} {'z2':>4s}"
        )
        for slot, m in lmv.items():
            phi_d = math.degrees(float(m.get("phi_rad", float("nan"))))
            dy_d = math.degrees(float(m.get("dy_rad", float("nan"))))
            dxz = m.get("dxz_rad", [0.0, 0.0])
            dx_d = math.degrees(float(dxz[0])) if len(dxz) >= 2 else 0.0
            dz_d = math.degrees(float(dxz[1])) if len(dxz) >= 2 else 0.0
            sig_d = float(m.get("sigma_local_deg", float("nan")))
            obs_s = "YES" if m.get("local_s2s_obs", False) else "NO"
            z2_s = "AMB" if m.get("z2_ambiguous", False) else "-"
            print(
                f"{slot:8s} {phi_d:+10.3f} {dy_d:+10.3f} {dx_d:+9.3f} "
                f"{dz_d:+9.3f} {sig_d:9.3f} {obs_s:>5s} {z2_s:>4s}"
            )

    if cli_mode == "fts":
        bones = out.get("bones_m") or r8_f.get("bones_m") or {}
        if isinstance(bones, dict) and bones:
            print("")
            print("--- Solved Bone Lengths (FTS, m) ---")
            for bk in sorted(bones.keys()):
                print(f"  {bk:22s}: {_fmt_float(bones[bk], '.4f', ' m')}")

    if timings:
        print("")
        print("--- Stage Wall Timings (s) ---")
        stage_keys = ("r1_r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "total")
        parts = [
            f"{k}={_fmt_float(timings.get(k), '.2f')}s"
            for k in stage_keys
            if k in timings
        ]
        print("  " + " | ".join(parts))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SHARK Unified Proportions & Mounting v4.0 (R1-R12) on a .slimebin capture."
    )
    parser.add_argument(
        "slimebin",
        help="Path to a SLIMEHR1 or SLIMEHR2 .slimebin capture.",
    )
    parser.add_argument(
        "--mode",
        choices=("fts", "am"),
        default="fts",
        help="Calibration mode: 'fts' (First-Time Setup, default) or 'am' (Auto-Mount with fixed bones).",
    )
    parser.add_argument(
        "--props-json",
        default=None,
        help="Optional JSON bone offsets for --mode am (flat dict, boneOffsets dict, or users dict).",
    )
    parser.add_argument(
        "--user",
        default="nikki",
        help="Canonical user profile name in etalon/user_proportions.json (default: nikki).",
    )
    parser.add_argument(
        "--canonical",
        action="store_true",
        help="In --mode am, force canonical bones from etalon/user_proportions.json for --user.",
    )
    parser.add_argument(
        "--tau",
        action="store_true",
        help="Enable opt-in OpenVR pose-lead tau estimation on SLIMEHR2 captures (default: off).",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional output JSON path. Omitted by default so zero files are written to disk.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    slimebin_path = Path(args.slimebin).resolve()
    if not slimebin_path.is_file():
        print(f"ERROR: capture file not found: {slimebin_path}", file=sys.stderr)
        return 2

    calibrated_bones_m: dict[str, float] | None = None
    scale_source = "none"
    bone_source = "solved (FTS)"

    if args.mode == "am":
        if args.props_json:
            props_path = Path(args.props_json).resolve()
            if not props_path.is_file():
                print(f"ERROR: --props-json file not found: {props_path}", file=sys.stderr)
                return 2
            calibrated_bones_m = _load_props_json(props_path, args.user)
            scale_source = "props_json"
            bone_source = f"props-json ({props_path})"
        elif args.canonical:
            calibrated_bones_m = load_canonical_bones_m(args.user)
            scale_source = "canon"
            bone_source = f"canonical etalon ({args.user})"
        else:
            meta_bones = load_meta_bones_m(slimebin_path)
            if meta_bones is not None:
                calibrated_bones_m = meta_bones
                scale_source = "meta"
                bone_source = f"companion .meta.json ({slimebin_path.with_suffix('.meta.json').name})"
            else:
                calibrated_bones_m = load_canonical_bones_m(args.user)
                scale_source = "canon"
                bone_source = f"canonical etalon fallback ({args.user}; no companion .meta.json boneOffsets)"

    out = run_pipeline_r1_r12(
        str(slimebin_path),
        calibrated_bones_m=calibrated_bones_m,
        scale_source=scale_source,
        use_openvr_pose_lead_tau=bool(args.tau),
    )

    _print_summary(slimebin_path, args.mode, bone_source, bool(args.tau), out)

    if args.out_json:
        out_path = Path(args.out_json).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _build_export_payload(
            slimebin_path=slimebin_path,
            mode=args.mode,
            bone_source=bone_source,
            scale_source=scale_source,
            use_tau=bool(args.tau),
            out=out,
        )
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote JSON report: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
