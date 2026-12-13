"""Tier 1 tests for Viewer shared Ref seed cache and subsampled memmap parity.

Invariant:
  1. Concurrent Equalize + Stock seed extraction loads .ref.npz at most once per
     (path, size, mtime, t_start, duration_s), returns mutation-isolated seed
     dicts and read-only ref_yaw_all, and invalidates on file change.
  2. Direct subsampled memmap reads of SLIMELV2/SLIMELV1 dumps match full
     load_live_pose_bin bit-for-bit across all Stock and Online Viewer bundle
     arrays and close OS file handles cleanly on Windows.
Tier:
  Tier 1 (parallel-safe, isolated tmp_path, zero shared mutable state).
Headroom budget:
  2 lightweight in-process threads for concurrency test, < 64 MB RAM, < 2 s.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import compare_live_vs_reference as _clvr  # noqa: E402
import shark_replay_viewer as _srv  # noqa: E402


def _write_synthetic_ref_npz(path: Path, n: int = 200, *, yaw_offset: float = 0.0) -> None:
    t_s = np.arange(n, dtype=np.float64) * 0.01
    rc = np.zeros(n, dtype=np.int32)
    yaw_drift = np.linspace(yaw_offset, yaw_offset + 5.0, n, dtype=np.float64)[:, None] + np.arange(9, dtype=np.float64)[None, :] * 0.25
    sigma_yaw = np.full((n, 9), 1.5, dtype=np.float64)
    u_hat = np.zeros((n, 9, 6), dtype=np.float64)
    u_ch_vec = np.tile(np.array([0.0, 0.42, -0.08], dtype=np.float64), (n, 1))
    m_ref_deg = np.zeros((n, 9), dtype=np.float64)
    psi_seg_rad = np.zeros((n, 9), dtype=np.float64)
    is_upright = np.ones(n, dtype=bool)
    native_pos = np.zeros((n, 3, 3), dtype=np.float32)
    native_pos[:, 0, 1] = 1.65
    seg_id = np.zeros(n, dtype=np.int32)
    # Include a dummy unused heavy array to verify selective key loading skips it.
    bone_rot = np.zeros((n, 18, 3, 3), dtype=np.float32)
    meta = json.dumps({"stand_hmd_y": 1.65, "mode_6t": False, "segment_boundaries": []})
    np.savez(
        path,
        __meta_json__=np.array(meta),
        t_s=t_s,
        rc=rc,
        yaw_drift_deg=yaw_drift,
        sigma_yaw_deg=sigma_yaw,
        u_hat=u_hat,
        u_ch_vec=u_ch_vec,
        m_ref_deg=m_ref_deg,
        psi_seg_rad=psi_seg_rad,
        is_upright_obs=is_upright,
        native_pos=native_pos,
        seg_id=seg_id,
        bone_rot=bone_rot,
    )


def test_shared_ref_seed_cache_singleflight_and_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invariant: Concurrent Equalize and Stock requests load .ref.npz once via singleflight, isolate seed mutations, and invalidate on mtime/content change.
    Tier: Tier 1 (parallel-safe, isolated tmp_path, < 0.2 s).
    Budget: 2 threads, < 32 MB RAM.
    """
    _srv._clear_ref_seed_cache()
    ref_path = tmp_path / "synthetic.ref.npz"
    _write_synthetic_ref_npz(ref_path, n=200, yaw_offset=1.0)

    load_count = 0
    load_lock = threading.Lock()
    orig_np_load = np.load

    def _counting_load(*args: object, **kwargs: object) -> object:
        nonlocal load_count
        with load_lock:
            load_count += 1
        return orig_np_load(*args, **kwargs)

    monkeypatch.setattr(_srv.np, "load", _counting_load)

    barrier = threading.Barrier(2)
    results: list[dict[str, object]] = [{}, {}]
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            results[idx] = _srv._load_or_extract_ref_seed(ref_path, 0.0, 1.5)
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=_worker, args=(0,))
    t1 = threading.Thread(target=_worker, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=10.0)
    t1.join(timeout=10.0)
    assert not errors, f"Worker error: {errors}"
    assert load_count == 1, f"Expected single np.load across concurrent callers, got {load_count}"
    assert results[0]["seed"] == results[1]["seed"]
    assert results[0]["seed_hash"] == results[1]["seed_hash"]
    assert np.array_equal(results[0]["ref_yaw_all"], results[1]["ref_yaw_all"])
    assert results[0]["ref_yaw_all"].flags.writeable is False

    # Mutating caller 0's seed dict must NOT mutate cached seed or caller 1.
    orig_yaw0 = list(results[0]["seed"]["yaw_drift_deg"])
    results[0]["seed"]["yaw_drift_deg"][0] = 999.0
    assert results[1]["seed"]["yaw_drift_deg"] == orig_yaw0
    r2 = _srv._load_or_extract_ref_seed(ref_path, 0.0, 1.5)
    assert r2["cache_hit"] is True
    assert r2["seed"]["yaw_drift_deg"] == orig_yaw0
    assert load_count == 1

    # Rewriting .ref.npz with updated content & mtime must invalidate cleanly.
    _write_synthetic_ref_npz(ref_path, n=200, yaw_offset=12.0)
    new_ns = ref_path.stat().st_mtime_ns + 2_000_000_000
    os.utime(ref_path, ns=(new_ns, new_ns))
    r3 = _srv._load_or_extract_ref_seed(ref_path, 0.0, 1.5)
    assert r3["cache_hit"] is False
    assert load_count == 2
    assert r3["seed_hash"] != r2["seed_hash"]
    _srv._clear_ref_seed_cache()


def _write_synthetic_live_pose_bin(path: Path, n_frames: int = 640, *, v2: bool = True) -> None:
    rng = np.random.default_rng(42)
    dtype = _clvr._DUMP_DTYPE_V2 if v2 else _clvr._DUMP_DTYPE_V1
    magic = b"SLIMELV2" if v2 else b"SLIMELV1"
    ver = 2 if v2 else 1
    rec_bytes = dtype.itemsize
    hdr = magic + struct.pack("<6i", ver, rec_bytes, 18, 9, 9, 1)

    rec = np.zeros(n_frames, dtype=dtype)
    rec["t_s"] = np.arange(n_frames, dtype=np.float64) * (1.0 / 160.0)
    rec["frame_idx"] = np.arange(n_frames, dtype=np.int32)
    rec["rc"] = (np.arange(n_frames, dtype=np.int32) >= (n_frames // 2)).astype(np.int32)

    bones = np.zeros((n_frames, 18, 10), dtype=np.float32)
    bones[:, :, 0:3] = rng.normal(0.0, 0.3, size=(n_frames, 18, 3)).astype(np.float32)
    bones[:, :, 1] += 1.2
    bones[:, :, 3:6] = bones[:, :, 0:3] + np.array([0.0, -0.2, 0.0], dtype=np.float32)
    q = rng.normal(0.0, 0.25, size=(n_frames, 18, 4)).astype(np.float32)
    q[:, :, 3] += 1.0
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    bones[:, :, 6:10] = q
    rec["bones"] = bones

    rec["applied_yaw_deg"] = rng.uniform(-25.0, 25.0, size=(n_frames, 9)).astype(np.float32)
    rec["target_yaw_deg"] = rng.uniform(-25.0, 25.0, size=(n_frames, 9)).astype(np.float32)
    rec["ah_state_code"] = (np.arange(n_frames, dtype=np.int32) % 4).astype(np.int32)
    rec["live_flags"] = (
        (1 << 0)  # svf_band_ok
        | (1 << 5)  # online_mount_active
        | (0xFF << 8)  # edge_green bits
    )
    rec["floor_gain"] = np.float32(0.85)
    rec["n_green"] = np.int32(8)

    if v2:
        rec["u_hat_live"] = rng.uniform(-0.1, 0.1, size=(n_frames, 8, 6)).astype(np.float32)
        rec["edge_min_eig"] = np.linspace(5.0, 80.0, n_frames, dtype=np.float32)[:, None]
        rec["online_mount_deg"] = rng.uniform(-3.0, 3.0, size=(n_frames, 7)).astype(np.float32)
        rec["seated_applied_deg"] = rng.uniform(-2.0, 2.0, size=(n_frames, 9)).astype(np.float32)
        rec["seated_est_dpm"] = rng.uniform(-1.0, 1.0, size=(n_frames, 9)).astype(np.float32)
        rec["hd_weight"] = rng.uniform(0.5, 1.0, size=(n_frames, 9)).astype(np.float32)
        rec["svf_node_info"] = rng.uniform(0.0, 250.0, size=(n_frames, 9)).astype(np.float32)
        rec["computed_leg_pos"] = rng.uniform(-0.5, 0.5, size=(n_frames, 5, 3)).astype(np.float32)
        rec["leg_tweaks_blend"] = np.float32(1.0)

    with path.open("wb") as f:
        f.write(hdr)
        f.write(rec.tobytes())


@pytest.mark.parametrize("v2", [True, False])
def test_subsampled_memmap_reader_bit_exact_parity_and_handle_close(
    tmp_path: Path,
    v2: bool,
) -> None:
    """Invariant: Direct subsampled memmap reads match full load_live_pose_bin bit-for-bit across all raw fields, Stock arrays, and Online arrays (including learning gates), and release Windows file handles immediately.
    Tier: Tier 1 (parallel-safe, isolated tmp_path, < 0.2 s).
    Budget: 1 thread, < 32 MB RAM.
    """
    bin_path = tmp_path / ("sample_v2.live_pose.bin" if v2 else "sample_v1.live_pose.bin")
    _write_synthetic_live_pose_bin(bin_path, n_frames=640, v2=v2)

    full = _clvr.load_live_pose_bin(bin_path)
    tb = _srv._read_live_pose_bin_timebase(bin_path)
    assert tb["n_frames"] == full["n_frames"]
    assert np.array_equal(tb["t_s"], full["t_s"])
    assert np.array_equal(tb["frame_idx"], full["frame_idx"])
    assert np.array_equal(tb["rc"], full["rc"])
    assert np.array_equal(tb["applied_yaw_deg_0"], full["applied_yaw_deg"][0])

    idx = np.array([0, 5, 10, 11, 127, 320, 480, 639], dtype=np.int64)
    sub_all = _srv.load_live_pose_bin_subsampled(bin_path, idx)
    for k in (
        "t_s",
        "frame_idx",
        "rc",
        "head_pos",
        "tail_pos",
        "quat_xyzw",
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
    ):
        if full[k] is None:
            assert sub_all[k] is None, f"Mismatch None for {k}"
        else:
            assert sub_all[k].dtype == full[k].dtype, f"Dtype mismatch for {k}"
            assert np.array_equal(sub_all[k], full[k][idx]), f"Value mismatch for {k}"

    # Verify Stock extraction bit-exact parity.
    ref_yaw = np.zeros((len(idx), 9), dtype=np.float64)
    ref_bones = np.concatenate([full["head_pos"][idx], full["tail_pos"][idx]], axis=2).astype(np.float32)
    pcb_quats = np.zeros((len(idx), 9, 4), dtype=np.float32)
    pcb_quats[:, :, 3] = 1.0

    stock_full = _srv._extract_stock_arrays_at_indices(full, ref_yaw, ref_bones, idx, pcb_quats)
    sub_stock = _srv.load_live_pose_bin_subsampled(bin_path, idx, fields=_srv._STOCK_LIVE_FIELDS)
    stock_fast = _srv._extract_stock_arrays_at_indices(
        sub_stock, ref_yaw, ref_bones, np.arange(len(idx), dtype=np.int64), pcb_quats,
    )
    assert set(stock_full.keys()) == set(stock_fast.keys())
    for k in stock_full:
        assert stock_full[k].dtype == stock_fast[k].dtype
        assert np.array_equal(stock_full[k], stock_fast[k]), f"Stock array mismatch for {k}"

    # Verify Online extraction (incl. 50 Hz learning gates) bit-exact parity.
    on_full = _srv._extract_online_arrays_at_indices(
        full, ref_yaw, ref_bones, idx, slimebin_path=None, stand_hmd_y=1.65, mode_6t=False, pcb_quats=pcb_quats,
    )
    live_sub, grid_live, grid_dict = _srv._load_live_pose_bin_for_viewer_online(
        bin_path, idx, t_s_full=tb["t_s"], slimebin_path=None,
    )
    on_fast = _srv._extract_online_arrays_at_indices(
        live_sub,
        ref_yaw,
        ref_bones,
        np.arange(len(idx), dtype=np.int64),
        slimebin_path=None,
        stand_hmd_y=1.65,
        mode_6t=False,
        pcb_quats=pcb_quats,
        grid_live_data=(grid_live, grid_dict),
        orig_live_idx=idx,
    )
    assert set(on_full.keys()) == set(on_fast.keys())
    for k in on_full:
        assert on_full[k].dtype == on_fast[k].dtype
        assert np.array_equal(on_full[k], on_fast[k]), f"Online array mismatch for {k}"

    # Verify Windows file handles are cleanly released (unlink succeeds immediately).
    bin_path.unlink()
    assert not bin_path.exists()
