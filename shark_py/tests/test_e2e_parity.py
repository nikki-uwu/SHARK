"""Progressive End-to-End (E2E) Parity Ladder (Rungs 1-5), Synthetic E2E,
Lifecycle/RSS/Zero-Zombie, and Hygiene tests for ``shark_py``.

Validates the full headless deterministic SHARK replay stack
(``shark_py.io.replay_runner.run_etalon_replay``) against compiled Kotlin
``SlimeVR-Server @ 0b6adc1a4`` ``SLIMELV2`` (1288 B/frame) and 63-column
``trace_5s.csv`` goldens across progressively longer windows, plus the 27-clip
120 Hz CMU MoCap SIL regression gate:

- Always-on offline tests (no external assets required):
  1. Synthetic 9T and 6T full-stack E2E replay (including mid-session yaw reset,
     ``SLIMELV2`` dump, 63-column trace CSV, ``.status.json`` sidecar,
     ``StageProfile`` breakdown, Kotlin default ``high_disturbance.enabled=False``,
     and ``0.000000 mm`` bone stretch).
  2. Clean start / clean shutdown 5-cycle lifecycle: bit-for-bit deterministic
     ``SLIMELV2`` output across cycles, bounded steady-state RSS growth, zero
     lingering background threads, zero zombie child processes, and lazy-torch
     zero-import invariant.
  3. Pure ASCII and zero forbidden scratch-path hygiene check.

- Env-var gated Kotlin ``0b6adc1a4`` golden parity ladder (set
  ``SHARK_PY_GOLDEN_DIR`` and ``SHARK_PY_RECORDINGS_DIR``):
  - **Rung 1 (5 s)** (runs by default when golden/recording dirs are set):
    - ``023041`` (803 frames) and ``065729`` (797 frames) full pipeline vs
      ``*_slice_5s.npz`` across all ``SLIMELV2`` fields and ``0.000000 mm`` bone
      stretch.
    - ``023041`` ``trace_window=(0.0, 5.0), trace_hz=200.0`` vs
      ``rec_2026-11-30_023041_trace_5s.csv`` (exact 63-col header, 803 rows).
  - **Rung 2 (5 min)** (set ``SHARK_PY_E2E_RUNG=2`` or higher):
    - ``023041`` (48,089 frames) and ``065729`` (48,258 frames) full online loop
      vs first N frames of ``*_live_9t.bin``, plus ``StageProfile`` verification.
  - **Rung 3 (10 min)** (set ``SHARK_PY_E2E_RUNG=3`` or higher):
    - ``023041`` (96,150 frames) and ``065729`` (96,626 frames) vs first N
      frames of ``*_live_9t.bin``.
  - **Rung 4 (Full captures)** (set ``SHARK_PY_E2E_RUNG=4`` or higher):
    - ``023041`` (430,327 frames) and ``065729`` (358,373 frames) full captures
      vs full ``*_live_9t.bin`` goldens across every ``SLIMELV2`` field.
  - **Rung 5 (27-clip 120 Hz CMU MoCap SIL)** (set ``SHARK_PY_E2E_RUNG=5`` or
    higher):
    - Full 27-clip ``tools/run_cmu_sil_check.py --full --engine python`` gate
      across all 8 regimes (A/B/C + warm + rc-toggle) and ``0.000000 mm``
      stretch.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import threading
from typing import Any

# Enforce single-threaded BLAS for deterministic, low-overhead parity execution.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import psutil
import pytest

import shark_py
from shark_py.io.replay_runner import (
    TRACE_CSV_HEADER,
    EtalonReplayConfig,
    StageProfile,
    run_etalon_replay,
)
from shark_py.io.slimebin_feeder import (
    SLIMELV2_HEADER_BYTES,
    SLIMELV2_REC_DTYPE,
    read_slimelv2,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_golden_and_recordings_dirs() -> tuple[pathlib.Path, pathlib.Path]:
    g_raw = os.environ.get("SHARK_PY_GOLDEN_DIR", "").strip()
    r_raw = os.environ.get("SHARK_PY_RECORDINGS_DIR", "").strip()
    if not g_raw or not r_raw:
        pytest.skip(
            "Set SHARK_PY_GOLDEN_DIR and SHARK_PY_RECORDINGS_DIR to run E2E golden parity tests"
        )
    g_dir = pathlib.Path(g_raw)
    r_dir = pathlib.Path(r_raw)
    if not g_dir.is_dir() or not r_dir.is_dir():
        pytest.skip("Golden or recordings directory does not exist")
    return g_dir, r_dir


def _require_e2e_rung(min_rung: int) -> None:
    raw = os.environ.get("SHARK_PY_E2E_RUNG", "1").strip()
    try:
        cur = int(raw)
    except ValueError:
        cur = 1
    if cur < min_rung:
        pytest.skip(
            f"Set SHARK_PY_E2E_RUNG>={min_rung} to run Rung {min_rung} long-horizon E2E parity"
        )


def _read_slimelv2_prefix(path: pathlib.Path, n_frames: int) -> np.ndarray:
    """Read the first ``n_frames`` SLIMELV2 records and release the memmap immediately."""
    mm = np.memmap(
        path,
        dtype=SLIMELV2_REC_DTYPE,
        mode="r",
        offset=SLIMELV2_HEADER_BYTES,
        shape=(n_frames,),
    )
    try:
        arr = np.array(mm, copy=True)
    finally:
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
        del mm
    return arr


def _q_ang_deg_batch_xyzw(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    a = np.asarray(qa, dtype=np.float64)
    b = np.asarray(qb, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    sgn = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    d = np.linalg.norm(a - sgn * b, axis=-1)
    return np.degrees(4.0 * np.arcsin(np.clip(0.5 * d, 0.0, 1.0)))


def _write_synthetic_slimebin(
    path: pathlib.Path,
    *,
    n_frames: int = 320,
    dt_s: float = 0.00625,
    reset_at_frame: int | None = 160,
) -> None:
    """Write a deterministic synthetic 9-IMU SLIMEHR1 recording with optional reset."""
    hdr = struct.pack("<8sIIIIII", b"SLIMEHR1", 1, 776, 3, 9, 7, 0)
    rec_buf = bytearray(776 * n_frames)
    t0_ns = 1_000_000_000_000
    flags = (1 << 12) | sum(1 << (15 + j) for j in range(9))
    for i in range(n_frames):
        base = i * 776
        now_ns = t0_ns + int(round(i * dt_s * 1e9))
        rc = 1 if (reset_at_frame is not None and i >= reset_at_frame) else 0
        struct.pack_into("<qqii", rec_buf, base, now_ns, int(i * dt_s * 1000.0), flags, rc)
        hy = 1.64 + 0.015 * math.sin(0.05 * i)
        hx = 0.025 * math.sin(0.03 * i)
        ang = 0.20 * math.sin(0.04 * i)
        struct.pack_into(
            "<ffffffff",
            rec_buf,
            base + 24,
            hx,
            hy,
            0.0,
            0.0,
            math.sin(0.5 * ang),
            0.0,
            math.cos(0.5 * ang),
            2.0,
        )
        for j in range(9):
            o = base + 120 + j * 48
            ja = ang + 0.04 * math.sin(0.02 * i + j)
            sy = math.sin(0.5 * ja)
            cy = math.cos(0.5 * ja)
            struct.pack_into(
                "<ffffffffffff",
                rec_buf,
                o,
                0.0,
                sy,
                0.0,
                cy,
                0.0,
                sy,
                0.0,
                cy,
                0.02 * math.cos(0.1 * i),
                0.0,
                0.02 * math.sin(0.1 * i),
                2.0,
            )
    path.write_bytes(hdr + bytes(rec_buf))

    if reset_at_frame is not None and 0 < reset_at_frame < n_frames:
        t_reset_ns = t0_ns + int(round(reset_at_frame * dt_s * 1e9))
        resets_path = path.with_suffix(".resets.csv")
        resets_path.write_text(
            "nano_time,reset_counter,type,source\n"
            f"{t_reset_ns},1,yaw,SyntheticTest\n",
            encoding="ascii",
        )


def _compare_slimelv2_arrays(
    py_rec: np.ndarray,
    ref_map: dict[str, np.ndarray],
    *,
    pos_tol_mm: float,
    quat_tol_deg: float,
    leg_tol_mm: float,
    yaw_tol_deg: float,
    u_hat_tol: float,
    eig_tol: float,
    seated_dpm_tol: float,
    svf_info_tol: float,
) -> dict[str, float]:
    """Compare every SLIMELV2 field between Python output and Kotlin golden."""
    assert float(np.max(np.abs(py_rec["t_s"] - ref_map["t_s"]))) < 1e-12
    assert np.array_equal(py_rec["frame_idx"], ref_map["frame_idx"])
    assert np.array_equal(py_rec["rc"], ref_map["rc"])

    pb = py_rec["bones"].astype(np.float64)
    if "bones" in ref_map:
        rb = ref_map["bones"].astype(np.float64)
        ref_head = rb[:, :, 0:3]
        ref_tail = rb[:, :, 3:6]
        ref_quat = rb[:, :, 6:10]
    else:
        ref_head = ref_map["head_pos"].astype(np.float64)
        ref_tail = ref_map["tail_pos"].astype(np.float64)
        ref_quat = ref_map["quat_xyzw"].astype(np.float64)

    head_mm = float(np.linalg.norm((pb[:, :, 0:3] - ref_head) * 1000.0, axis=-1).max())
    tail_mm = float(np.linalg.norm((pb[:, :, 3:6] - ref_tail) * 1000.0, axis=-1).max())
    quat_deg = float(_q_ang_deg_batch_xyzw(pb[:, :, 6:10], ref_quat).max())
    leg_mm = float(
        np.linalg.norm(
            (
                py_rec["computed_leg_pos"].astype(np.float64)
                - ref_map["computed_leg_pos"].astype(np.float64)
            )
            * 1000.0,
            axis=-1,
        ).max()
    )

    blend_diff = float(
        np.max(
            np.abs(
                py_rec["leg_tweaks_blend"].astype(np.float64)
                - ref_map["leg_tweaks_blend"].astype(np.float64)
            )
        )
    )
    app_yaw_diff = float(
        np.max(
            np.abs(
                py_rec["applied_yaw_deg"].astype(np.float64)
                - ref_map["applied_yaw_deg"].astype(np.float64)
            )
        )
    )
    tgt_yaw_diff = float(
        np.max(
            np.abs(
                py_rec["target_yaw_deg"].astype(np.float64)
                - ref_map["target_yaw_deg"].astype(np.float64)
            )
        )
    )
    floor_diff = float(
        np.max(
            np.abs(
                py_rec["floor_gain"].astype(np.float64)
                - ref_map["floor_gain"].astype(np.float64)
            )
        )
    )
    uhat_diff = float(
        np.max(
            np.abs(
                py_rec["u_hat_live"].astype(np.float64)
                - ref_map["u_hat_live"].astype(np.float64)
            )
        )
    )
    eig_diff = float(
        np.max(
            np.abs(
                py_rec["edge_min_eig"].astype(np.float64)
                - ref_map["edge_min_eig"].astype(np.float64)
            )
        )
    )
    mount_diff = float(
        np.max(
            np.abs(
                py_rec["online_mount_deg"].astype(np.float64)
                - ref_map["online_mount_deg"].astype(np.float64)
            )
        )
    )
    seated_app_diff = float(
        np.max(
            np.abs(
                py_rec["seated_applied_deg"].astype(np.float64)
                - ref_map["seated_applied_deg"].astype(np.float64)
            )
        )
    )
    seated_dpm_diff = float(
        np.max(
            np.abs(
                py_rec["seated_est_dpm"].astype(np.float64)
                - ref_map["seated_est_dpm"].astype(np.float64)
            )
        )
    )
    hd_diff = float(
        np.max(
            np.abs(
                py_rec["hd_weight"].astype(np.float64)
                - ref_map["hd_weight"].astype(np.float64)
            )
        )
    )
    svf_diff = float(
        np.max(
            np.abs(
                py_rec["svf_node_info"].astype(np.float64)
                - ref_map["svf_node_info"].astype(np.float64)
            )
        )
    )

    assert head_mm <= pos_tol_mm, f"head_pos max={head_mm:.6f} mm > {pos_tol_mm}"
    assert tail_mm <= pos_tol_mm, f"tail_pos max={tail_mm:.6f} mm > {pos_tol_mm}"
    assert quat_deg <= quat_tol_deg, f"quat_deg max={quat_deg:.6f} deg > {quat_tol_deg}"
    assert leg_mm <= leg_tol_mm, f"computed_leg_pos max={leg_mm:.6f} mm > {leg_tol_mm}"
    assert blend_diff <= 1e-4, f"leg_tweaks_blend max={blend_diff:.6g}"
    assert app_yaw_diff <= yaw_tol_deg, f"applied_yaw_deg max={app_yaw_diff:.6f} deg"
    assert tgt_yaw_diff <= yaw_tol_deg, f"target_yaw_deg max={tgt_yaw_diff:.6f} deg"
    assert floor_diff <= 1e-4, f"floor_gain max={floor_diff:.6g}"
    assert uhat_diff <= u_hat_tol, f"u_hat_live max={uhat_diff:.6g}"
    assert eig_diff <= eig_tol, f"edge_min_eig max={eig_diff:.6g}"
    assert mount_diff <= yaw_tol_deg, f"online_mount_deg max={mount_diff:.6g}"
    assert seated_app_diff <= yaw_tol_deg, f"seated_applied_deg max={seated_app_diff:.6g}"
    assert seated_dpm_diff <= seated_dpm_tol, f"seated_est_dpm max={seated_dpm_diff:.6g}"
    assert hd_diff <= 1e-5, f"hd_weight max={hd_diff:.6g}"
    assert svf_diff <= svf_info_tol, f"svf_node_info max={svf_diff:.6g}"

    # Discrete state & telemetry flags must match 100.000%
    assert np.array_equal(py_rec["ah_state_code"], ref_map["ah_state_code"]), (
        f"ah_state_code mismatch count={int(np.sum(py_rec['ah_state_code'] != ref_map['ah_state_code']))}"
    )
    assert np.array_equal(py_rec["live_flags"], ref_map["live_flags"]), (
        f"live_flags mismatch count={int(np.sum(py_rec['live_flags'] != ref_map['live_flags']))}"
    )
    assert np.array_equal(py_rec["n_green"], ref_map["n_green"]), (
        f"n_green mismatch count={int(np.sum(py_rec['n_green'] != ref_map['n_green']))}"
    )

    return {
        "head_pos_mm": head_mm,
        "tail_pos_mm": tail_mm,
        "quat_deg": quat_deg,
        "computed_leg_pos_mm": leg_mm,
        "applied_yaw_deg": app_yaw_diff,
        "target_yaw_deg": tgt_yaw_diff,
        "u_hat_live": uhat_diff,
        "edge_min_eig": eig_diff,
        "seated_applied_deg": seated_app_diff,
        "seated_est_dpm": seated_dpm_diff,
        "svf_node_info": svf_diff,
    }


# ---------------------------------------------------------------------------
# 1. Always-On Offline Synthetic E2E Tests (9T + 6T + Reset + Trace + Profile)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", [9, 6])
def test_offline_synthetic_e2e_replay(tmp_path: pathlib.Path, layout: int) -> None:
    sb_path = tmp_path / f"synth_{layout}t.slimebin"
    _write_synthetic_slimebin(sb_path, n_frames=240, dt_s=0.00625, reset_at_frame=120)

    out_bin = tmp_path / f"synth_{layout}t_live.bin"
    out_status = tmp_path / f"synth_{layout}t_status.json"
    out_trace = tmp_path / f"synth_{layout}t_trace.csv"
    prof = StageProfile()

    cfg = EtalonReplayConfig(
        slimebin_path=sb_path,
        dump_live_pose_path=out_bin,
        dump_status_json_path=out_status,
        trace_window=(0.0, 2.0),
        trace_hz=100.0,
        trace_out_path=out_trace,
        layout=layout,
        stride=1,
        profile_stages=True,
    )
    report = run_etalon_replay(cfg, profile=prof)

    assert report["layout"] == layout
    assert report["n_frames_replayed"] == 240
    assert report["summary"]["nan_count"] == 0
    assert float(report["summary"]["max_bone_stretch_mm"]) < 1e-4
    # Mirrors Kotlin IkHeadingConfig.poseDisagreementGuardEnabled = false default
    assert report["high_disturbance"]["enabled"] is False
    assert report["high_disturbance"]["damped_ticks"] == 0

    assert out_status.is_file()
    status_disk = json.loads(out_status.read_text(encoding="ascii"))
    assert status_disk["schema_version"] == 2
    assert status_disk["n_frames_replayed"] == 240

    dump = read_slimelv2(out_bin)
    assert dump.n_frames == 240
    assert dump.header.layout == layout
    assert dump.raw_nans == 0
    assert np.all(np.isfinite(dump.bones))
    assert np.all(np.isfinite(dump.computed_leg_pos))
    assert np.allclose(dump.hd_weight, 1.0, atol=1e-6)
    # Reset at frame 120 increments rc 0 -> 1
    assert int(dump.rc[0]) == 0
    assert int(dump.rc[120]) == 1

    # Trace CSV header must be exact 63 columns
    lines = out_trace.read_text(encoding="ascii").splitlines()
    assert lines[0] + "\n" == TRACE_CSV_HEADER
    assert len(lines[0].split(",")) == 63
    assert len(lines) > 10

    # StageProfile must record core pipeline stages
    prof_dict = prof.to_dict()
    assert prof_dict["total_wall_ms"] > 0.0
    stages = prof_dict["stages"]
    for req_stage in (
        "load_and_prescan",
        "feed_frame",
        "skeleton_bones_and_constraints",
        "otpe_step",
        "ah_ingest",
        "spine_ik",
        "computed_and_leg_tweaks",
    ):
        assert req_stage in stages
        assert stages[req_stage]["calls"] >= 1


# ---------------------------------------------------------------------------
# 2. Clean Start / Shutdown 5-Cycle Lifecycle, Determinism, RSS & Zero-Zombie
# ---------------------------------------------------------------------------


def test_e2e_lifecycle_five_cycles_determinism_rss_zero_zombie(
    tmp_path: pathlib.Path,
) -> None:
    r_raw = os.environ.get("SHARK_PY_RECORDINGS_DIR", "").strip()
    real_sb = (
        pathlib.Path(r_raw) / "rec_2026-11-30_023041.slimebin"
        if r_raw
        else pathlib.Path("")
    )
    if r_raw and real_sb.is_file():
        sb_path = real_sb
        n_frames = 320
    else:
        sb_path = tmp_path / "lifecycle_synth.slimebin"
        n_frames = 320
        _write_synthetic_slimebin(sb_path, n_frames=n_frames, dt_s=0.00625, reset_at_frame=160)

    proc = psutil.Process()
    baseline_threads = threading.active_count()
    rss_mb: list[float] = []
    cycle1_bytes: bytes | None = None
    cycle5_bytes: bytes | None = None

    for cycle in range(5):
        out_bin = tmp_path / f"cycle_{cycle}.bin"
        cfg = EtalonReplayConfig(
            slimebin_path=sb_path,
            dump_live_pose_path=out_bin,
            max_frames=n_frames,
            layout=9,
            stride=1,
            profile_stages=False,
        )
        res = run_etalon_replay(cfg)
        assert res["summary"]["nan_count"] == 0
        assert float(res["summary"]["max_bone_stretch_mm"]) < 1e-4
        raw = out_bin.read_bytes()
        if cycle == 0:
            cycle1_bytes = raw
        elif cycle == 4:
            cycle5_bytes = raw
        out_bin.unlink(missing_ok=True)
        del res, raw
        gc.collect()
        rss_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

    # Bit-for-bit identical SLIMELV2 binary output across Cycle 1 vs Cycle 5
    assert cycle1_bytes is not None and cycle5_bytes is not None
    assert cycle1_bytes == cycle5_bytes

    # Bounded steady-state RSS across cycles 2..5
    steady_growth_mb = max(rss_mb[1:]) - rss_mb[1]
    assert steady_growth_mb < 24.0, f"Unexpected RSS growth across cycles 2..5: {rss_mb}"

    # Zero leaked background threads and zero zombie child processes
    assert threading.active_count() <= baseline_threads
    assert proc.children(recursive=True) == []

    # Lazy-torch invariant: standard E2E replay must not import torch
    assert "torch" not in sys.modules


# ---------------------------------------------------------------------------
# 3. Hygiene Check (Pure ASCII, Zero Forbidden Scratch Tokens)
# ---------------------------------------------------------------------------


def test_e2e_module_hygiene_ascii_and_no_scratch_paths() -> None:
    pkg_root = pathlib.Path(shark_py.__file__).resolve().parent
    forbidden_token = "to_" + "delete"
    targets = [
        pkg_root / "tests" / "test_e2e_parity.py",
        pkg_root / "io" / "replay_runner.py",
        pkg_root / "shark" / "ik_heading_manager.py",
    ]
    for path in targets:
        assert path.is_file(), f"Missing expected module: {path}"
        raw = path.read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b > 127]
        assert not non_ascii, f"Non-ASCII bytes in {path}: offsets={non_ascii[:5]}"
        assert forbidden_token not in raw.decode("ascii").lower(), (
            f"Forbidden scratch path token found in {path}"
        )


# ---------------------------------------------------------------------------
# 4. Rung 1 (5 s) Kotlin 0b6adc1a4 Golden Parity (SLIMELV2 + trace_5s.csv)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tag,rec_stem,n_frames",
    [
        ("023041", "rec_2026-11-30_023041", 803),
        ("065729", "rec_2026-11-27_065729", 797),
    ],
)
def test_rung1_5s_slimelv2_parity(
    tmp_path: pathlib.Path,
    tag: str,
    rec_stem: str,
    n_frames: int,
) -> None:
    g_dir, r_dir = _get_golden_and_recordings_dirs()
    sb_path = r_dir / f"{rec_stem}.slimebin"
    npz_path = g_dir / f"{rec_stem}_slice_5s.npz"
    if not sb_path.is_file() or not npz_path.is_file():
        pytest.skip(f"Missing {sb_path.name} or {npz_path.name}")

    out_bin = tmp_path / f"rung1_{tag}_5s.bin"
    cfg = EtalonReplayConfig(
        slimebin_path=sb_path,
        dump_live_pose_path=out_bin,
        max_frames=n_frames,
        layout=9,
        stride=1,
        profile_stages=True,
    )
    res = run_etalon_replay(cfg)
    assert res["n_frames_replayed"] == n_frames
    assert res["summary"]["nan_count"] == 0
    assert float(res["summary"]["max_bone_stretch_mm"]) < 1e-4

    py_rec = _read_slimelv2_prefix(out_bin, n_frames)
    with np.load(npz_path) as g:
        ref_map = {k: g[k] for k in g.files}

    _compare_slimelv2_arrays(
        py_rec,
        ref_map,
        pos_tol_mm=0.01,
        quat_tol_deg=0.001,
        leg_tol_mm=0.01,
        yaw_tol_deg=0.001,
        u_hat_tol=1e-5,
        eig_tol=1e-3,
        seated_dpm_tol=1e-3,
        svf_info_tol=1e-2,
    )


def test_rung1_5s_trace_csv_parity(tmp_path: pathlib.Path) -> None:
    g_dir, r_dir = _get_golden_and_recordings_dirs()
    sb_path = r_dir / "rec_2026-11-30_023041.slimebin"
    ref_csv = g_dir / "rec_2026-11-30_023041_trace_5s.csv"
    if not sb_path.is_file() or not ref_csv.is_file():
        pytest.skip("Missing 023041 recording or trace_5s.csv golden")

    out_trace = tmp_path / "rung1_023041_trace_5s.csv"
    cfg = EtalonReplayConfig(
        slimebin_path=sb_path,
        trace_window=(0.0, 5.0),
        trace_hz=200.0,
        trace_out_path=out_trace,
        max_frames=803,
        layout=9,
        stride=1,
        profile_stages=False,
    )
    res = run_etalon_replay(cfg)
    assert res["n_frames_replayed"] == 803
    assert res["summary"]["nan_count"] == 0

    with out_trace.open("r", encoding="ascii") as fp, ref_csv.open("r", encoding="ascii") as fr:
        hp = fp.readline().strip()
        hr = fr.readline().strip()
        rp = list(csv.reader(fp))
        rr = list(csv.reader(fr))

    assert hp == hr
    cols = hp.split(",")
    assert len(cols) == 63
    assert len(rp) == 803
    assert len(rr) == 803

    ap = np.array([[float(x) for x in r] for r in rp], dtype=np.float64)
    ar = np.array([[float(x) for x in r] for r in rr], dtype=np.float64)

    # Exact integer columns
    int_col_prefixes = (
        "frame",
        "rc",
        "paused_posture",
        "sideways_gaze",
        "bg_seq",
        "k9_damped_count",
        "strap_green_",
        "disturbed_",
    )
    for ci, cname in enumerate(cols):
        if any(cname == p or cname.startswith(p) for p in int_col_prefixes):
            assert np.array_equal(ap[:, ci], ar[:, ci]), f"Integer trace col {cname} diverged"

    # Tight numeric parity across all 63 columns (<= 0.002; observed 0.001 = 1 ULP of %.3f)
    max_diff = float(np.max(np.abs(ap - ar)))
    assert max_diff <= 0.002, f"trace_5s.csv max abs diff={max_diff:.6g}"


# ---------------------------------------------------------------------------
# 5. Rung 2 (5 min) Full Online Loop Parity + StageProfile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tag,rec_stem,n_frames",
    [
        ("023041", "rec_2026-11-30_023041", 48089),
        ("065729", "rec_2026-11-27_065729", 48258),
    ],
)
def test_rung2_5min_full_online_parity(
    tmp_path: pathlib.Path,
    tag: str,
    rec_stem: str,
    n_frames: int,
) -> None:
    _require_e2e_rung(2)
    g_dir, r_dir = _get_golden_and_recordings_dirs()
    sb_path = r_dir / f"{rec_stem}.slimebin"
    gold_bin = g_dir / f"{rec_stem}_live_9t.bin"
    if not sb_path.is_file() or not gold_bin.is_file():
        pytest.skip(f"Missing {sb_path.name} or {gold_bin.name}")

    out_bin = tmp_path / f"rung2_{tag}_5min.bin"
    prof = StageProfile()
    cfg = EtalonReplayConfig(
        slimebin_path=sb_path,
        dump_live_pose_path=out_bin,
        max_frames=n_frames,
        layout=9,
        stride=1,
        profile_stages=True,
    )
    res = run_etalon_replay(cfg, profile=prof)
    assert res["n_frames_replayed"] == n_frames
    assert res["summary"]["nan_count"] == 0
    assert float(res["summary"]["max_bone_stretch_mm"]) < 1e-4

    # StageProfile must capture all active online subsystems (including BgRef & TinyOri)
    prof_stages = prof.to_dict()["stages"]
    assert prof_stages["bg_ref_solve"]["calls"] >= 1
    assert prof_stages["ah_inference"]["calls"] >= 1
    assert prof_stages["otpe_step"]["calls"] == n_frames
    assert prof_stages["skeleton_bones_and_constraints"]["calls"] == n_frames

    py_rec = _read_slimelv2_prefix(out_bin, n_frames)
    ref_rec = _read_slimelv2_prefix(gold_bin, n_frames)
    ref_map = {name: ref_rec[name] for name in ref_rec.dtype.names or ()}

    _compare_slimelv2_arrays(
        py_rec,
        ref_map,
        pos_tol_mm=0.05,
        quat_tol_deg=0.01,
        leg_tol_mm=0.05,
        yaw_tol_deg=0.01,
        u_hat_tol=1e-4,
        eig_tol=1e-2,
        seated_dpm_tol=1e-3,
        svf_info_tol=1e-2,
    )


# ---------------------------------------------------------------------------
# 6. Rung 3 (10 min) Extended Horizon Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tag,rec_stem,n_frames",
    [
        ("023041", "rec_2026-11-30_023041", 96150),
        ("065729", "rec_2026-11-27_065729", 96626),
    ],
)
def test_rung3_10min_parity(
    tmp_path: pathlib.Path,
    tag: str,
    rec_stem: str,
    n_frames: int,
) -> None:
    _require_e2e_rung(3)
    g_dir, r_dir = _get_golden_and_recordings_dirs()
    sb_path = r_dir / f"{rec_stem}.slimebin"
    gold_bin = g_dir / f"{rec_stem}_live_9t.bin"
    if not sb_path.is_file() or not gold_bin.is_file():
        pytest.skip(f"Missing {sb_path.name} or {gold_bin.name}")

    out_bin = tmp_path / f"rung3_{tag}_10min.bin"
    cfg = EtalonReplayConfig(
        slimebin_path=sb_path,
        dump_live_pose_path=out_bin,
        max_frames=n_frames,
        layout=9,
        stride=1,
        profile_stages=True,
    )
    res = run_etalon_replay(cfg)
    assert res["n_frames_replayed"] == n_frames
    assert res["summary"]["nan_count"] == 0
    assert float(res["summary"]["max_bone_stretch_mm"]) < 1e-4

    py_rec = _read_slimelv2_prefix(out_bin, n_frames)
    ref_rec = _read_slimelv2_prefix(gold_bin, n_frames)
    ref_map = {name: ref_rec[name] for name in ref_rec.dtype.names or ()}

    _compare_slimelv2_arrays(
        py_rec,
        ref_map,
        pos_tol_mm=0.05,
        quat_tol_deg=0.01,
        leg_tol_mm=0.05,
        yaw_tol_deg=0.01,
        u_hat_tol=1e-4,
        eig_tol=1e-2,
        seated_dpm_tol=1e-3,
        svf_info_tol=1e-2,
    )


# ---------------------------------------------------------------------------
# 7. Rung 4 (Full Captures) Full-Session Parity + StageProfile
# ---------------------------------------------------------------------------


def _compare_slimelv2_files_chunked(
    py_path: pathlib.Path,
    ref_path: pathlib.Path,
    n_frames: int,
    *,
    chunk_size: int = 50000,
    pos_tol_mm: float = 0.05,
    quat_tol_deg: float = 0.01,
    leg_tol_mm: float = 0.05,
    yaw_tol_deg: float = 0.01,
    u_hat_tol: float = 1e-4,
    eig_tol: float = 1e-2,
    seated_dpm_tol: float = 1e-3,
    svf_info_tol: float = 1e-2,
) -> None:
    """Compare two full-session SLIMELV2 dumps in bounded-RAM chunks."""
    mm_py = np.memmap(
        py_path,
        dtype=SLIMELV2_REC_DTYPE,
        mode="r",
        offset=SLIMELV2_HEADER_BYTES,
        shape=(n_frames,),
    )
    mm_ref = np.memmap(
        ref_path,
        dtype=SLIMELV2_REC_DTYPE,
        mode="r",
        offset=SLIMELV2_HEADER_BYTES,
        shape=(n_frames,),
    )
    try:
        names = mm_ref.dtype.names or ()
        for start in range(0, n_frames, chunk_size):
            end = min(n_frames, start + chunk_size)
            py_chunk = np.array(mm_py[start:end], copy=True)
            ref_chunk = np.array(mm_ref[start:end], copy=True)
            ref_map = {name: ref_chunk[name] for name in names}
            _compare_slimelv2_arrays(
                py_chunk,
                ref_map,
                pos_tol_mm=pos_tol_mm,
                quat_tol_deg=quat_tol_deg,
                leg_tol_mm=leg_tol_mm,
                yaw_tol_deg=yaw_tol_deg,
                u_hat_tol=u_hat_tol,
                eig_tol=eig_tol,
                seated_dpm_tol=seated_dpm_tol,
                svf_info_tol=svf_info_tol,
            )
    finally:
        if getattr(mm_py, "_mmap", None) is not None:
            mm_py._mmap.close()
        if getattr(mm_ref, "_mmap", None) is not None:
            mm_ref._mmap.close()
        del mm_py, mm_ref


@pytest.mark.parametrize(
    "tag,rec_stem,n_frames",
    [
        ("023041", "rec_2026-11-30_023041", 430327),
        ("065729", "rec_2026-11-27_065729", 358373),
    ],
)
def test_rung4_full_capture_parity(
    tmp_path: pathlib.Path,
    tag: str,
    rec_stem: str,
    n_frames: int,
) -> None:
    _require_e2e_rung(4)
    g_dir, r_dir = _get_golden_and_recordings_dirs()
    sb_path = r_dir / f"{rec_stem}.slimebin"
    gold_bin = g_dir / f"{rec_stem}_live_9t.bin"
    if not sb_path.is_file() or not gold_bin.is_file():
        pytest.skip(f"Missing {sb_path.name} or {gold_bin.name}")

    out_bin = tmp_path / f"rung4_{tag}_full.bin"
    prof = StageProfile()
    cfg = EtalonReplayConfig(
        slimebin_path=sb_path,
        dump_live_pose_path=out_bin,
        layout=9,
        stride=1,
        profile_stages=True,
    )
    res = run_etalon_replay(cfg, profile=prof)
    assert res["n_frames_replayed"] == n_frames
    assert res["summary"]["nan_count"] == 0
    assert float(res["summary"]["max_bone_stretch_mm"]) < 1e-4

    prof_stages = prof.to_dict()["stages"]
    assert prof_stages["bg_ref_solve"]["calls"] >= 1
    assert prof_stages["ah_inference"]["calls"] >= 1
    assert prof_stages["otpe_step"]["calls"] == n_frames
    assert prof_stages["skeleton_bones_and_constraints"]["calls"] == n_frames

    _compare_slimelv2_files_chunked(
        out_bin,
        gold_bin,
        n_frames,
        pos_tol_mm=0.05,
        quat_tol_deg=0.01,
        leg_tol_mm=0.05,
        yaw_tol_deg=0.01,
        u_hat_tol=1e-4,
        eig_tol=1e-2,
        seated_dpm_tol=1e-3,
        svf_info_tol=1e-2,
    )


# ---------------------------------------------------------------------------
# 8. Rung 5 (27-Clip 120 Hz CMU MoCap SIL Gate)
# ---------------------------------------------------------------------------


def test_rung5_cmu_sil_full_27_clips(tmp_path: pathlib.Path) -> None:
    _require_e2e_rung(5)
    proj_root = pathlib.Path(shark_py.__file__).resolve().parent.parent
    sil_script = proj_root / "tools" / "run_cmu_sil_check.py"
    cmu_dir = proj_root / "data" / "cmu_mocap" / "data"
    if not sil_script.is_file() or not cmu_dir.is_dir():
        pytest.skip("CMU SIL runner or data/cmu_mocap/data directory not available")

    out_json = tmp_path / "rung5_cmu_sil_py.json"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"

    proc = subprocess.run(
        [
            sys.executable,
            str(sil_script),
            "--full",
            "--engine",
            "python",
            "--json-out",
            str(out_json),
            "--quiet",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CMU SIL failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="ascii"))
    assert payload["verdict"] == "PASS"
    assert payload["engine"] == "python"
    assert len(payload["clips"]) == 27
    for rk, g_info in payload["gate"].items():
        assert g_info["passed"] is True, f"CMU SIL regime {rk} failed: {g_info}"
    for rk, reg_sum in payload["summary"].items():
        assert float(reg_sum["max_stretch_mm"]) < 1e-4, (
            f"CMU SIL regime {rk} stretch={reg_sum['max_stretch_mm']} mm"
        )


def test_pr_regression_cli_cmu_sil_parser_and_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tier 1 logic: cli.py cmu-sil defaults to engine='python' / target=None (shark_py)."""
    from shark_py import cli as cli_mod

    parser = cli_mod.build_cli_parser()
    args_default = parser.parse_args(["cmu-sil", "--quick"])
    assert args_default.engine == "python"
    assert args_default.target is None
    assert args_default.quick is True

    args_java = parser.parse_args(["cmu-sil", "--engine", "java", "--target", "raw", "--quick"])
    assert args_java.engine == "java"
    assert args_java.target == ["raw"]

    captured: dict[str, Any] = {}

    class _FakeSilMod:
        DEFAULT_CMU_DATA_DIR = pathlib.Path("fake_cmu_dir")

        @staticmethod
        def run_sil_check(**kwargs: Any) -> int:
            captured.update(kwargs)
            return 0

    def _fake_load(_p: Any, name: str) -> Any:
        captured["mod_name"] = name
        return _FakeSilMod

    monkeypatch.setattr(cli_mod, "_load_tool_module", _fake_load)
    rc = cli_mod._cmd_cmu_sil(args_default)
    assert rc == 0
    assert captured["mod_name"] == "run_cmu_sil_check"
    assert captured["engine"] == "python"
    assert captured["target_tokens"] is None
    assert captured["quick"] is True
    assert captured["full"] is False
