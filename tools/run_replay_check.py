"""Self-contained offline inspection & headless JUnit replay runner for SlimeVR `.slimebin` captures.

Runs streaming float32 diagnostics (using < 60 MB RAM even on multi-hour captures):
  1. Summary stats: frame count, duration, effective Hz, dt percentiles/gaps, drops, config metadata.
  2. Device arrival rates & packet age telemetry (including stale > 50 ms Wi-Fi stall counts).
  3. Reset timeline: companion `_resets.jsonl` events + in-stream `reset_counter` transitions.
  4. Posture breakdown: upright, sitting_chair, kneeling, reclining, lying_down, other.
  5. HMD glitch check: bit-exact freezes (>= 0.25 s), step/velocity jumps, 80 ms smoothed accel > 45 m/s^2.
  6. Optional headless SlimeVR-Server Kotlin JUnit replay verification via Gradle (`--junit` / `--junit-full`).

Usage examples:
  python tools/run_replay_check.py sessions_highrate/rec_2026-11-23_105837.slimebin
  python tools/run_replay_check.py --latest
  python tools/run_replay_check.py --all
  python tools/run_replay_check.py sessions_highrate/rec_2026-11-23_105837.slimebin --junit
  python tools/run_replay_check.py --junit-only
  python tools/run_replay_check.py --junit-only --junit-full
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
DEFAULT_SESSIONS_DIR = PROJ_ROOT / "sessions_highrate"
DEFAULT_SLIMEVR_DIR = PROJ_ROOT.parent / "SlimeVR-Server"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from read_highrate_rec import (  # noqa: E402
    HEADER_BYTES,
    IMU_NAMES,
    NATIVE_NAMES,
    parse_slimebin_header,
)

CORE_REPLAY_SUITES = [
    "*AnalyticalSmoothSpineTest*",
    "*BackgroundReferenceEstimatorTest*",
    "*Brick1FoundationTest*",
    "*Brick2CleanRoomTest*",
    "*Brick3OmeTest*",
    "*Brick3SeatedDriftTest*",
    "*Brick4OtpeTest*",
    "*ContinuousMountingCalibratorTest*",
    "*HeadingAcquisitionTest*",
    "*HeadingActuatorTest*",
    "*HeadingEvidenceTest*",
    "*HighRateRecorderTest*",
    "*HmdRecenterGuardTest*",
    "*OnlineMountingEstimatorTest*",
    "*SeatedLyingDriftEstimatorTest*",
    "*Session10HardeningTest*",
    "*UnifiedReplayTest*",
]


def _quat_y_up_component(q_xyzw: np.ndarray) -> np.ndarray:
    """Return R[1, 1] (world-up alignment of local +Y axis) for xyzw quaternions."""
    nrm = np.sqrt(np.sum(q_xyzw * q_xyzw, axis=-1, keepdims=True))
    qn = q_xyzw / np.maximum(nrm, 1e-8)
    x = qn[..., 0]
    z = qn[..., 2]
    return 1.0 - 2.0 * (x * x + z * z)


def _classify_posture_chunk(r11: np.ndarray, hy: np.ndarray, y_stand: float) -> dict[str, int]:
    """Mutually exclusive posture counts matching AutoHeading & Session 11 definitions."""
    r_hip = r11[:, 0]
    r_ch = r11[:, 2]
    r_th = np.minimum(r11[:, 3], r11[:, 4])
    r_sh = np.maximum(r11[:, 5], r11[:, 6])

    upright = (
        (hy >= 0.78 * y_stand)
        & (r_ch >= 0.78)
        & (r_hip >= 0.78)
        & (r_th >= 0.65)
        & (r_sh >= 0.45)
    )
    sitting = (~upright) & (r_th < 0.65) & (r_hip >= 0.50) & (r_ch >= 0.55) & (r_sh >= 0.45)
    kneeling = (~upright) & (~sitting) & (r_sh < 0.45) & (r_th >= 0.45) & (r_ch >= 0.50)
    lying = (~upright) & (~sitting) & (~kneeling) & (r_ch < 0.45) & (r_hip < 0.25)
    reclining = (~upright) & (~sitting) & (~kneeling) & (~lying) & (r_hip < 0.50) & (r_ch >= 0.35)
    other = ~(upright | sitting | kneeling | reclining | lying)
    return {
        "upright": int(np.sum(upright)),
        "sitting_chair": int(np.sum(sitting)),
        "kneeling": int(np.sum(kneeling)),
        "reclining": int(np.sum(reclining)),
        "lying_down": int(np.sum(lying)),
        "other": int(np.sum(other)),
    }


def analyze_slimebin(bin_path: Path, chunk_records: int = 65536) -> dict[str, Any]:
    """Stream-analyze any `.slimebin` recording and return structured diagnostics."""
    t_wall0 = time.perf_counter()
    if not bin_path.exists():
        raise FileNotFoundError(f"Recording not found: {bin_path}")

    fsize = bin_path.stat().st_size
    if fsize < HEADER_BYTES:
        raise ValueError(f"File too short ({fsize} bytes): {bin_path}")

    meta_path = bin_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None

    resets_path = bin_path.with_name(bin_path.stem + "_resets.jsonl")
    resets_jsonl: list[dict[str, Any]] = []
    if resets_path.exists():
        for ln in resets_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                resets_jsonl.append(json.loads(ln))

    with bin_path.open("rb") as f:
        hdr = f.read(HEADER_BYTES)
        try:
            hdr_info = parse_slimebin_header(hdr)
        except ValueError as exc:
            raise ValueError(f"{exc} in {bin_path}") from exc
        rec_bytes = int(hdr_info["record_bytes"])
        rec_dtype = hdr_info["dtype"]
        is_v2 = int(hdr_info["version"]) >= 2
        payload_bytes = fsize - HEADER_BYTES
        n_frames = payload_bytes // rec_bytes
        trailing_bytes = payload_bytes % rec_bytes
        if n_frames == 0:
            raise ValueError(f"Recording contains 0 records: {bin_path}")

        # Pass 1: timing, drops, device ages, reset transitions, HMD anomalies, y_stand samples
        t0_nano: int | None = None
        t_last_s = 0.0
        prev_nano: int | None = None
        prev_rc: int | None = None
        prev_hp: np.ndarray | None = None
        prev_hq: np.ndarray | None = None
        prev_t: float | None = None

        dt_ms_chunks: list[np.ndarray] = []
        non_mono_nano = 0
        seq_errors = 0
        dropped_max = 0
        pause_frames = 0
        rigid_pip_frames = 0
        optical_openvr_frames = np.zeros(3, dtype=np.int64)

        update_hits = np.zeros(12, dtype=np.int64)
        age_gt50_hits = np.zeros(12, dtype=np.int64)
        age_max = np.full(12, -1.0, dtype=np.float64)
        age_samples: list[list[np.ndarray]] = [[] for _ in range(12)]

        rc_transitions: list[dict[str, Any]] = []
        upright_hy_samples: list[np.ndarray] = []
        all_hy_samples: list[np.ndarray] = []

        # HMD freeze & glitch tracking
        hmd_freezes: list[dict[str, Any]] = []
        hmd_jumps: list[dict[str, Any]] = []
        frz_start_s: float | None = None
        hmd_max_v_ms = 0.0
        hmd_max_dp_cm = 0.0
        hmd_max_dq_deg = 0.0

        # Rolling HMD velocity buffer for 80 ms smoothed accel (a_80)
        hmd_max_a80 = 0.0
        hmd_a80_hits = 0
        tail_t: np.ndarray | None = None
        tail_hp: np.ndarray | None = None

        for c0 in range(0, n_frames, chunk_records):
            cnt = min(chunk_records, n_frames - c0)
            raw = f.read(cnt * rec_bytes)
            arr = np.frombuffer(raw, dtype=rec_dtype)

            nt = arr["nano_time"].astype(np.int64)
            if t0_nano is None:
                t0_nano = int(nt[0])
            ts = (nt - t0_nano).astype(np.float64) * 1e-9
            t_last_s = float(ts[-1])

            if prev_nano is not None:
                dt0 = int(nt[0]) - prev_nano
                if dt0 <= 0:
                    non_mono_nano += 1
                dt_ms_chunks.append(np.array([dt0 * 1e-6], dtype=np.float32))
            dts = np.diff(nt)
            non_mono_nano += int(np.sum(dts <= 0))
            if dts.size > 0:
                dt_ms_chunks.append((dts * 1e-6).astype(np.float32))
            prev_nano = int(nt[-1])

            exp_seq = np.arange(c0, c0 + cnt, dtype=np.int32)
            seq_errors += int(np.sum(arr["seq_num"] != exp_seq))
            dropped_max = max(dropped_max, int(np.max(arr["dropped_frames"])))

            fl = arr["flags"]
            rigid_pip_frames += int(np.sum((fl >> 24) & 1))
            pause_frames += int(np.sum((fl >> 25) & 1))
            for k_opt in range(3):
                optical_openvr_frames[k_opt] += int(np.sum((fl >> (26 + k_opt)) & 1))

            nat_age = arr["native"]["age_ms"]
            imu_age = arr["imu"]["age_ms"]
            all_age = np.concatenate([nat_age, imu_age], axis=1)
            for slot in range(12):
                update_hits[slot] += int(np.sum((fl >> slot) & 1))
                col = all_age[:, slot]
                val = col[col >= 0.0]
                if val.size > 0:
                    age_max[slot] = max(age_max[slot], float(np.max(val)))
                    age_gt50_hits[slot] += int(np.sum(val > 50.0))
                    # Stride downsample for compact percentiles (~5k samples per slot max)
                    stride = max(1, n_frames // 5000)
                    age_samples[slot].append(val[::stride].astype(np.float32))

            rc = arr["reset_counter"]
            if prev_rc is not None and int(rc[0]) != prev_rc:
                rc_transitions.append({
                    "frame_idx": c0,
                    "t_s": round(float(ts[0]), 3),
                    "rc_old": prev_rc,
                    "rc_new": int(rc[0]),
                })
            chg = np.where(rc[1:] != rc[:-1])[0] + 1
            for idx in chg:
                rc_transitions.append({
                    "frame_idx": c0 + int(idx),
                    "t_s": round(float(ts[idx]), 3),
                    "rc_old": int(rc[idx - 1]),
                    "rc_new": int(rc[idx]),
                })
            prev_rc = int(rc[-1])

            # HMD glitch checks
            hp = arr["native"]["pos"][:, 0].astype(np.float64)
            hq = arr["native"]["rot"][:, 0].astype(np.float64)
            hq /= np.maximum(np.linalg.norm(hq, axis=-1, keepdims=True), 1e-8)

            if prev_hp is not None:
                hp_e = np.vstack([prev_hp[None], hp])
                hq_e = np.vstack([prev_hq[None], hq])
                ts_e = np.concatenate([[prev_t], ts])
            else:
                hp_e, hq_e, ts_e = hp, hq, ts

            dt_e = np.diff(ts_e)
            dp_e = np.linalg.norm(np.diff(hp_e, axis=0), axis=1)
            dots_e = np.clip(np.abs(np.sum(hq_e[1:] * hq_e[:-1], axis=1)), 0.0, 1.0)
            dq_e = 2.0 * np.degrees(np.arccos(dots_e))
            v_e = np.where(dt_e > 1e-4, dp_e / np.maximum(dt_e, 1e-4), 0.0)

            if dp_e.size > 0:
                hmd_max_dp_cm = max(hmd_max_dp_cm, float(np.max(dp_e)) * 100.0)
                hmd_max_v_ms = max(hmd_max_v_ms, float(np.max(v_e)))
                hmd_max_dq_deg = max(hmd_max_dq_deg, float(np.max(dq_e)))

                bad_j = np.where((dp_e > 0.15) | ((dt_e > 0.002) & (v_e > 4.5)) | (dq_e > 15.0))[0]
                for ji in bad_j:
                    if len(hmd_jumps) < 25:
                        hmd_jumps.append({
                            "t_s": round(float(ts_e[ji + 1]), 3),
                            "dt_ms": round(float(dt_e[ji] * 1000.0), 2),
                            "dp_cm": round(float(dp_e[ji] * 100.0), 2),
                            "v_ms": round(float(v_e[ji]), 2),
                            "dq_deg": round(float(dq_e[ji]), 2),
                        })

                frz = (dp_e < 1e-6) & (dq_e < 1e-4)
                if np.any(frz) or frz_start_s is not None:
                    for kf in range(len(frz)):
                        if frz[kf]:
                            if frz_start_s is None:
                                frz_start_s = float(ts_e[kf])
                        else:
                            if frz_start_s is not None:
                                dur_f = float(ts_e[kf]) - frz_start_s
                                if dur_f >= 0.25:
                                    hmd_freezes.append({
                                        "t_start_s": round(frz_start_s, 3),
                                        "t_end_s": round(float(ts_e[kf]), 3),
                                        "dur_s": round(dur_f, 3),
                                        "end_dp_cm": round(float(dp_e[kf] * 100.0), 2),
                                        "end_dq_deg": round(float(dq_e[kf]), 2),
                                    })
                                frz_start_s = None

            # 80 ms smoothed HMD acceleration via central second difference across ~80 ms horizon
            hp_a = hp if tail_hp is None else np.vstack([tail_hp, hp])
            ts_a = ts if tail_t is None else np.concatenate([tail_t, ts])
            if len(ts_a) >= 20:
                dt_med = float(np.median(np.diff(ts_a))) if len(ts_a) > 1 else 0.006
                k80 = max(2, int(round(0.080 / max(dt_med, 0.002))))
                if len(ts_a) > 2 * k80:
                    dt_win = ts_a[2 * k80:] - ts_a[:-2 * k80]
                    # Second difference over +/-k80 frames (~160 ms span -> effective ~80 ms smoothing)
                    d2p = hp_a[2 * k80:] - 2.0 * hp_a[k80:-k80] + hp_a[:-2 * k80]
                    half_dt = np.maximum(0.5 * dt_win, 0.020)
                    a80 = np.linalg.norm(d2p, axis=-1) / (half_dt * half_dt)
                    hmd_max_a80 = max(hmd_max_a80, float(np.max(a80)))
                    hmd_a80_hits += int(np.sum(a80 > 45.0))
                keep_tail = min(len(ts_a), 2 * k80 + 2)
                tail_t = ts_a[-keep_tail:].copy()
                tail_hp = hp_a[-keep_tail:].copy()
            else:
                tail_t = ts_a.copy()
                tail_hp = hp_a.copy()

            prev_hp = hp[-1].copy()
            prev_hq = hq[-1].copy()
            prev_t = float(ts[-1])

            # Standing height calibration sample for posture classification
            r11 = _quat_y_up_component(arr["imu"]["adj_rot"].astype(np.float64))
            hy = hp[:, 1]
            up_strict = (
                (r11[:, 2] >= 0.90)
                & (r11[:, 0] >= 0.90)
                & (np.minimum(r11[:, 3], r11[:, 4]) >= 0.90)
                & (np.maximum(r11[:, 5], r11[:, 6]) >= 0.85)
                & (hy > 1.30)
            )
            if np.any(up_strict):
                upright_hy_samples.append(hy[up_strict][::10])
            all_hy_samples.append(hy[::25])

        if frz_start_s is not None and (t_last_s - frz_start_s) >= 0.25:
            hmd_freezes.append({
                "t_start_s": round(frz_start_s, 3),
                "t_end_s": round(t_last_s, 3),
                "dur_s": round(t_last_s - frz_start_s, 3),
                "end_dp_cm": 0.0,
                "end_dq_deg": 0.0,
            })

        if upright_hy_samples:
            y_stand_m = float(np.median(np.concatenate(upright_hy_samples)))
            y_stand_source = "upright_median"
        else:
            y_stand_m = float(np.percentile(np.concatenate(all_hy_samples), 90))
            y_stand_source = "hmd_p90_fallback"

        # Pass 2: posture breakdown using finalized y_stand_m
        f.seek(HEADER_BYTES)
        posture_counts = {
            "upright": 0,
            "sitting_chair": 0,
            "kneeling": 0,
            "reclining": 0,
            "lying_down": 0,
            "other": 0,
        }
        for c0 in range(0, n_frames, chunk_records):
            cnt = min(chunk_records, n_frames - c0)
            arr = np.frombuffer(f.read(cnt * rec_bytes), dtype=rec_dtype)
            r11 = _quat_y_up_component(arr["imu"]["adj_rot"].astype(np.float64))
            hy = arr["native"]["pos"][:, 0, 1].astype(np.float64)
            c_dict = _classify_posture_chunk(r11, hy, y_stand_m)
            for k, v in c_dict.items():
                posture_counts[k] += v

    dts_all = np.concatenate(dt_ms_chunks) if dt_ms_chunks else np.zeros(1, dtype=np.float32)
    dur_s = t_last_s
    eff_hz = (n_frames - 1) / dur_s if dur_s > 1e-6 else 0.0

    devices: list[dict[str, Any]] = []
    all_names = NATIVE_NAMES + IMU_NAMES
    for slot, name in enumerate(all_names):
        hits = int(update_hits[slot])
        hz = hits / dur_s if dur_s > 1e-6 else 0.0
        if age_samples[slot]:
            samp = np.concatenate(age_samples[slot])
            p50_age = round(float(np.percentile(samp, 50)), 2)
            p95_age = round(float(np.percentile(samp, 95)), 2)
        else:
            p50_age = -1.0
            p95_age = -1.0
        devices.append({
            "slot": slot,
            "name": name,
            "updates": hits,
            "hz": round(hz, 2),
            "age_p50_ms": p50_age,
            "age_p95_ms": p95_age,
            "age_max_ms": round(float(age_max[slot]), 2) if age_max[slot] >= 0.0 else -1.0,
            "stale_gt50ms_frames": int(age_gt50_hits[slot]),
        })

    posture_pct = {
        k: round(100.0 * float(v) / float(n_frames), 2) for k, v in posture_counts.items()
    }

    cfg = meta.get("config", {}) if meta else {}
    toggles = cfg.get("toggles", {}) if cfg else {}
    elapsed_s = time.perf_counter() - t_wall0

    return {
        "file": str(bin_path),
        "name": bin_path.name,
        "format": str(hdr_info["format"]),
        "version": int(hdr_info["version"]),
        "record_bytes": rec_bytes,
        "size_mb": round(fsize / (1024.0 * 1024.0), 2),
        "trailing_bytes": int(trailing_bytes),
        "n_frames": int(n_frames),
        "duration_s": round(dur_s, 3),
        "duration_min": round(dur_s / 60.0, 2),
        "eff_hz": round(eff_hz, 2),
        "dt_ms": {
            "p50": round(float(np.percentile(dts_all, 50)), 2),
            "p95": round(float(np.percentile(dts_all, 95)), 2),
            "p99": round(float(np.percentile(dts_all, 99)), 2),
            "max": round(float(np.max(dts_all)), 2),
            "gaps_gt15ms": int(np.sum(dts_all > 15.0)),
            "gaps_gt50ms": int(np.sum(dts_all > 50.0)),
        },
        "non_monotonic_timestamps": int(non_mono_nano),
        "seq_errors": int(seq_errors),
        "dropped_frames": int(dropped_max),
        "rigid_pip_active_pct": round(100.0 * rigid_pip_frames / n_frames, 2),
        "pause_tracking_pct": round(100.0 * pause_frames / n_frames, 2),
        "optical_openvr_active_pct": (
            {NATIVE_NAMES[i]: round(100.0 * float(optical_openvr_frames[i]) / n_frames, 2) for i in range(3)}
            if is_v2
            else None
        ),
        "meta": {
            "present": meta is not None,
            "server_version": meta.get("serverVersion") if meta else None,
            "filter_type": cfg.get("filterType") if meta else None,
            "filter_amount": cfg.get("filterAmount") if meta else None,
            "floor_clip": toggles.get("floorClip") if meta else None,
            "skating_correction": toggles.get("skatingCorrection") if meta else None,
        },
        "resets": {
            "jsonl_count": len(resets_jsonl),
            "binary_transitions": len(rc_transitions),
            "jsonl_events": resets_jsonl,
            "transitions": rc_transitions,
        },
        "y_stand_m": round(y_stand_m, 4),
        "y_stand_source": y_stand_source,
        "posture_pct": posture_pct,
        "posture_frames": posture_counts,
        "hmd_glitches": {
            "freezes_ge_0p25s": len(hmd_freezes),
            "freeze_events": hmd_freezes,
            "step_jumps_count": len(hmd_jumps),
            "step_jump_events": hmd_jumps,
            "max_dp_cm": round(hmd_max_dp_cm, 2),
            "max_v_ms": round(hmd_max_v_ms, 2),
            "max_dq_deg": round(hmd_max_dq_deg, 2),
            "max_a80_ms2": round(hmd_max_a80, 2),
            "a80_gt45_frames": int(hmd_a80_hits),
        },
        "devices": devices,
        "analysis_time_s": round(elapsed_s, 3),
    }


def format_report(rep: dict[str, Any]) -> str:
    """Format a human-readable summary report for console display."""
    dt = rep["dt_ms"]
    m = rep["meta"]
    rst = rep["resets"]
    pos = rep["posture_pct"]
    hmd = rep["hmd_glitches"]

    fmt_tag = f" [{rep['format']} v{rep['version']}, {rep['record_bytes']}B]" if "format" in rep else ""
    lines = [
        f"==============================================================================",
        f"SlimeVR Replay Check: {rep['name']} ({rep['size_mb']:.2f} MB){fmt_tag}",
        f"==============================================================================",
        (
            f"Frames     : {rep['n_frames']:,d} | dur={rep['duration_s']:.2f}s ({rep['duration_min']:.2f}m) "
            f"| eff_hz={rep['eff_hz']:.2f} Hz | analyzed in {rep['analysis_time_s']:.2f}s"
        ),
        (
            f"Integrity  : dropped={rep['dropped_frames']} | seq_err={rep['seq_errors']} "
            f"| non_mono={rep['non_mono_nano'] if 'non_mono_nano' in rep else rep['non_monotonic_timestamps']} "
            f"| trailing_bytes={rep['trailing_bytes']}"
        ),
        (
            f"Frame dt   : p50={dt['p50']:.2f}ms | p95={dt['p95']:.2f}ms | p99={dt['p99']:.2f}ms "
            f"| max={dt['max']:.2f}ms | gaps(>15ms)={dt['gaps_gt15ms']} | gaps(>50ms)={dt['gaps_gt50ms']}"
        ),
    ]
    if m["present"]:
        lines.append(
            f"Config     : server={m['server_version']} | filter={m['filter_type']}({m['filter_amount']}) "
            f"| floorClip={m['floor_clip']} | skating={m['skating_correction']} "
            f"| pause={rep['pause_tracking_pct']:.2f}% | pipFlag={rep['rigid_pip_active_pct']:.1f}%"
        )
    lines.append(
        f"Resets     : jsonl={rst['jsonl_count']} | binary_rc_transitions={rst['binary_transitions']}"
    )
    if rst["transitions"]:
        for idx, tr in enumerate(rst["transitions"][:10]):
            ev_meta = rst["jsonl_events"][idx] if idx < len(rst["jsonl_events"]) else {}
            ev_type = ev_meta.get("type", "?")
            ev_src = ev_meta.get("source", "?")
            lines.append(
                f"  - t={tr['t_s']:7.2f}s : rc {tr['rc_old']}->{tr['rc_new']} (type={ev_type}, src={ev_src})"
            )
        if len(rst["transitions"]) > 10:
            lines.append(f"  ... ({len(rst['transitions']) - 10} more transitions)")

    lines.append(
        f"Posture    : y_stand={rep['y_stand_m']:.3f}m ({rep['y_stand_source']}) | "
        f"upright={pos['upright']:.1f}% | sit={pos['sitting_chair']:.1f}% | "
        f"kneel={pos['kneeling']:.1f}% | recline={pos['reclining']:.1f}% | "
        f"lie={pos['lying_down']:.1f}% | other={pos['other']:.1f}%"
    )
    lines.append(
        f"HMD Glitch : freezes(>=0.25s)={hmd['freezes_ge_0p25s']} | step_jumps={hmd['step_jumps_count']} "
        f"| a80(>45m/s^2)={hmd['a80_gt45_frames']} (max={hmd['max_a80_ms2']:.1f} m/s^2) "
        f"| max_v={hmd['max_v_ms']:.2f} m/s | max_dq={hmd['max_dq_deg']:.2f} deg"
    )
    for frz in hmd["freeze_events"][:5]:
        lines.append(
            f"  * HMD freeze {frz['t_start_s']:.2f}..{frz['t_end_s']:.2f}s ({frz['dur_s']:.2f}s) "
            f"-> end jump dp={frz['end_dp_cm']:.2f}cm, dq={frz['end_dq_deg']:.2f}deg"
        )
    if len(hmd["freeze_events"]) > 5:
        lines.append(f"  ... ({len(hmd['freeze_events']) - 5} more freeze intervals)")

    lines.append("Device arrival & packet age:")
    for d in rep["devices"]:
        if d["updates"] == 0 and d["age_max_ms"] < 0:
            lines.append(f"  [{d['slot']:2d}] {d['name']:16s}: disconnected (0 updates)")
        else:
            lines.append(
                f"  [{d['slot']:2d}] {d['name']:16s}: {d['hz']:6.2f} Hz | "
                f"age p50={d['age_p50_ms']:5.2f} p95={d['age_p95_ms']:5.2f} max={d['age_max_ms']:6.2f}ms "
                f"| stale(>50ms)={d['stale_gt50ms_frames']}"
            )
    return "\n".join(lines)


def _summarize_junit_xml(xml_dir: Path) -> tuple[int, int, int, int]:
    """Sum (tests, failures, errors, skipped) across Gradle JUnit XML reports."""
    tot_t = tot_f = tot_e = tot_s = 0
    if not xml_dir.exists():
        return 0, 0, 0, 0
    for xml_file in sorted(xml_dir.glob("TEST-*.xml")):
        root = ET.parse(xml_file).getroot()
        tot_t += int(root.attrib.get("tests", 0))
        tot_f += int(root.attrib.get("failures", 0))
        tot_e += int(root.attrib.get("errors", 0))
        tot_s += int(root.attrib.get("skipped", 0))
    return tot_t, tot_f, tot_e, tot_s


def _resolve_java_home(explicit_java_home: Path | None = None) -> Path | None:
    """Resolve a JDK 17+ installation directory for Gradle when JAVA_HOME is unset."""
    if explicit_java_home is not None:
        return explicit_java_home
    env_jh = os.environ.get("JAVA_HOME")
    if env_jh and Path(env_jh).exists():
        return Path(env_jh)
    javac_path = shutil.which("javac")
    if javac_path:
        return Path(javac_path).resolve().parent.parent

    candidates: list[Path] = []
    for base in [
        Path(r"C:\Program Files\Eclipse Adoptium"),
        Path(r"C:\Program Files\Java"),
        Path(r"C:\Program Files\Microsoft"),
    ]:
        if base.exists():
            for child in sorted(base.iterdir(), reverse=True):
                if (child / "bin" / "javac.exe").exists():
                    candidates.append(child)
    unity_root = Path(r"C:\Program Files\Unity\Hub\Editor")
    if unity_root.exists():
        for ed in sorted(unity_root.iterdir(), reverse=True):
            jdk = ed / "Editor" / "Data" / "PlaybackEngines" / "AndroidPlayer" / "OpenJDK"
            if (jdk / "bin" / "javac.exe").exists():
                candidates.append(jdk)
    return candidates[0] if candidates else None


def run_slimevr_junit(
    slimevr_dir: Path,
    full_suite: bool = False,
    java_home: Path | None = None,
    with_soak: bool = False,
) -> int:
    """Invoke SlimeVR-Server headless Kotlin JUnit tests via Gradle wrapper."""
    gradlew = slimevr_dir / ("gradlew.bat" if os.name == "nt" else "gradlew")
    if not gradlew.exists():
        print(f"[ERROR] Gradle wrapper not found: {gradlew}")
        return 2

    env = os.environ.copy()
    resolved_jh = _resolve_java_home(java_home)
    if resolved_jh is not None:
        env["JAVA_HOME"] = str(resolved_jh)
        env["PATH"] = f"{resolved_jh / 'bin'}{os.pathsep}{env.get('PATH', '')}"

    init_script = TOOLS_DIR / "gradle_parallel_tests.init.gradle.kts"
    if full_suite:
        cmd = [str(gradlew)]
        if init_script.is_file():
            cmd.extend(["--init-script", str(init_script)])
        cmd.extend([":server:core:test", ":server:desktop:test", "-PexcludeSoak", "--rerun-tasks"])
        label = "Full :server:core:test + :server:desktop:test (-PexcludeSoak)"
    else:
        cmd = [str(gradlew), ":server:core:test"]
        for pat in CORE_REPLAY_SUITES:
            cmd.extend(["--tests", pat])
        cmd.append("--rerun-tasks")
        label = f"Headless IK/Replay JUnit ({len(CORE_REPLAY_SUITES)} suites)"

    print(f"\n=== Running {label} in {slimevr_dir} ===")
    if resolved_jh is not None:
        print(f"JAVA_HOME: {resolved_jh}")
    print("Command:", " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(slimevr_dir), env=env)
    dt = time.perf_counter() - t0

    core_xml = slimevr_dir / "server" / "core" / "build" / "test-results" / "test"
    ct, cf, ce, cs = _summarize_junit_xml(core_xml)
    print(f"JUnit exit={proc.returncode} in {dt:.1f}s | :server:core XML summary: {ct} tests, {cf} fail, {ce} err, {cs} skip")
    if full_suite:
        desk_xml = slimevr_dir / "server" / "desktop" / "build" / "test-results" / "test"
        dt_n, df, de, ds = _summarize_junit_xml(desk_xml)
        print(f"  :server:desktop XML summary: {dt_n} tests, {df} fail, {de} err, {ds} skip")

    if proc.returncode != 0 or not with_soak:
        return proc.returncode

    soak_cmd = [
        str(gradlew),
        ":server:core:test",
        "--rerun",
        "--tests",
        "*PerformanceAndLeakSoakTest*",
        "--no-daemon",
    ]
    print(f"\n=== Running Tier 2 standalone PerformanceAndLeakSoakTest in {slimevr_dir} ===")
    print("Command:", " ".join(soak_cmd))
    t_soak0 = time.perf_counter()
    soak_proc = subprocess.run(soak_cmd, cwd=str(slimevr_dir), env=env)
    dt_soak = time.perf_counter() - t_soak0
    st, sf, se, ss = _summarize_junit_xml(core_xml)
    print(
        f"Tier 2 soak exit={soak_proc.returncode} in {dt_soak:.1f}s | "
        f":server:core XML summary: {st} tests, {sf} fail, {se} err, {ss} skip"
    )
    return soak_proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect `.slimebin` captures and optionally run SlimeVR headless Kotlin JUnit replay suites."
    )
    parser.add_argument(
        "slimebin",
        nargs="?",
        type=Path,
        help="Path to a `.slimebin` recording (or use --latest / --all / --junit-only).",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Analyze the newest `rec_*.slimebin` in sessions_highrate/.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Analyze all `rec_*.slimebin` files in sessions_highrate/.",
    )
    parser.add_argument(
        "--sessions-dir",
        type=Path,
        default=DEFAULT_SESSIONS_DIR,
        help=f"Directory searched by --latest / --all (default: {DEFAULT_SESSIONS_DIR}).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON diagnostics.",
    )
    parser.add_argument(
        "--junit",
        action="store_true",
        help="Also run SlimeVR-Server headless IK/replay Kotlin JUnit suites after checking recordings.",
    )
    parser.add_argument(
        "--junit-only",
        action="store_true",
        help="Skip `.slimebin` inspection and run only the SlimeVR-Server headless JUnit suites.",
    )
    parser.add_argument(
        "--junit-full",
        action="store_true",
        help="When running JUnit (--junit or --junit-only), run full :server:core:test + :server:desktop:test (-PexcludeSoak unless --with-soak).",
    )
    parser.add_argument(
        "--with-soak",
        action="store_true",
        help="Run Tier 2 PerformanceAndLeakSoakTest standalone (--no-daemon) after the main JUnit pass.",
    )
    parser.add_argument(
        "--slimevr-dir",
        type=Path,
        default=DEFAULT_SLIMEVR_DIR,
        help=f"Path to SlimeVR-Server repository (default: {DEFAULT_SLIMEVR_DIR}).",
    )
    parser.add_argument(
        "--java-home",
        type=Path,
        default=None,
        help="Optional JDK 17+ path for Gradle (auto-detected if JAVA_HOME is unset).",
    )
    args = parser.parse_args()

    targets: list[Path] = []
    if not args.junit_only:
        if args.all:
            targets = sorted(args.sessions_dir.glob("rec_*.slimebin"))
            if not targets:
                parser.error(f"No rec_*.slimebin files found in {args.sessions_dir}")
        elif args.latest:
            cands = sorted(args.sessions_dir.glob("rec_*.slimebin"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not cands:
                parser.error(f"No rec_*.slimebin files found in {args.sessions_dir}")
            targets = [cands[0]]
        elif args.slimebin is not None:
            targets = [args.slimebin]
        else:
            parser.print_help()
            sys.exit(2)

    reports: list[dict[str, Any]] = []
    for tpath in targets:
        rep = analyze_slimebin(tpath)
        reports.append(rep)
        print(format_report(rep))

    if args.json_out is not None and reports:
        payload: Any = reports[0] if len(reports) == 1 else reports
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON diagnostics to {args.json_out}")

    if args.junit or args.junit_only:
        rc = run_slimevr_junit(
            args.slimevr_dir,
            full_suite=args.junit_full,
            java_home=args.java_home,
            with_soak=args.with_soak,
        )
        sys.exit(rc)


if __name__ == "__main__":
    main()
