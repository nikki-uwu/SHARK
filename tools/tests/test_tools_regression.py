"""Tier 1 regression tests for retained tools/ modules.

Invariants tested:
  1. Importing tools.sim_physical_imu keeps torch unloaded on CPU, and binds
     cleanly when a torch module is already present in sys.modules.
  2. Viewer BUNDLE_SCHEMA_VERSION == 10, runtime _extract_online_arrays_at_indices
     disturb strip (1 - hd_weight) vs raw heading_learn gating, and HTML schema.

Tier:
  Tier 1 (parallel-safe, isolated subprocesses and synthetic NumPy fixtures,
  zero shared mutable state).
Headroom budget:
  1 thread, < 64 MB RAM, < 2 s wall time.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def test_sim_physical_imu_lazy_torch_cpu_free() -> None:
    """Invariant: Importing tools.sim_physical_imu keeps torch unloaded on CPU, and binds
    cleanly when a torch module is already present in sys.modules."""
    env = os.environ.copy()
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[k] = "1"
    code_cpu = (
        "import sys, numpy as np; "
        f"sys.path.insert(0, {str(REPO)!r}); "
        "from tools import sim_physical_imu as sim; "
        "m = sim.quat_to_mat(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)); "
        "assert m.shape == (1, 3, 3); "
        "assert sim._is_torch(m) is False; "
        "assert 'torch' not in sys.modules, 'torch unexpectedly loaded on CPU import'; "
        "print('OK_NO_TORCH')"
    )
    res_cpu = subprocess.run([sys.executable, "-c", code_cpu], env=env, capture_output=True, text=True, check=True)
    assert "OK_NO_TORCH" in res_cpu.stdout

    code_dummy = "\n".join(
        [
            "import sys, types, numpy as np",
            f"sys.path.insert(0, {str(REPO)!r})",
            "dt = types.ModuleType('torch')",
            "class DummyTensor: pass",
            "dt.Tensor = DummyTensor",
            "dnn = types.ModuleType('torch.nn')",
            "df = types.ModuleType('torch.nn.functional')",
            "dnn.functional = df",
            "dt.nn = dnn",
            "sys.modules['torch'] = dt",
            "sys.modules['torch.nn'] = dnn",
            "sys.modules['torch.nn.functional'] = df",
            "from tools import sim_physical_imu as sim",
            "assert sim._ensure_torch() is True",
            "assert sim.torch is dt and sim.F is df",
            "assert sim._is_torch(DummyTensor()) is True",
            "assert sim._is_torch(np.zeros(3)) is False",
            "print('OK_DUMMY_TORCH')",
        ]
    )
    res_dummy = subprocess.run([sys.executable, "-c", code_dummy], env=env, capture_output=True, text=True, check=True)
    assert "OK_DUMMY_TORCH" in res_dummy.stdout


def test_viewer_disturb_strip_inversion_and_schema_v10() -> None:
    """Viewer BUNDLE_SCHEMA_VERSION == 10, runtime _extract_online_arrays_at_indices strip 12 & heading learn."""
    import tools.shark_replay_viewer as srv

    assert srv.BUNDLE_SCHEMA_VERSION == 10

    n = 3
    live_idx = np.arange(n, dtype=np.int64)
    # Minimal synthetic live dict with svf_band_ok (bit 12) and ah_state_code=1 (CORRECTING)
    head_pos = np.zeros((n, 18, 3), dtype=np.float32)
    tail_pos = np.zeros((n, 18, 3), dtype=np.float32)
    head_pos[:, 0, 1] = 1.65
    tail_pos[:, 0, 1] = 1.75
    head_pos[:, 12, 0] = -0.18
    head_pos[:, 13, 0] = 0.18
    quat_xyzw = np.zeros((n, 18, 4), dtype=np.float32)
    quat_xyzw[:, :, 3] = 1.0
    ref_bones = np.concatenate([head_pos, tail_pos], axis=2).astype(np.float32)
    ref_yaw = np.zeros((n, 9), dtype=np.float32)
    pcb_quats = np.zeros((n, 9, 4), dtype=np.float32)
    pcb_quats[:, :, 3] = 1.0

    hd_in = np.empty((n, 9), dtype=np.float32)
    hd_in[0, :] = 1.0
    hd_in[1, :] = 0.0
    hd_in[2, :] = 0.25

    live_with_hd = {
        "n_frames": n,
        "has_v2": True,
        "t_s": np.array([0.0, 0.02, 0.04], dtype=np.float64),
        "frame_idx": np.arange(n, dtype=np.int64),
        "rc": np.zeros(n, dtype=np.int32),
        "applied_yaw_deg": np.zeros((n, 9), dtype=np.float32),
        "live_flags": np.full(n, 1 << 12, dtype=np.uint32),
        "ah_state_code": np.ones(n, dtype=np.int32),
        "svf_node_info": np.full((n, 9), 180.0, dtype=np.float32),
        "edge_min_eig": np.zeros((n, 9), dtype=np.float32),
        "hd_weight": hd_in,
        "head_pos": head_pos,
        "tail_pos": tail_pos,
        "quat_xyzw": quat_xyzw,
    }
    res = srv._extract_online_arrays_at_indices(
        live_with_hd, ref_yaw, ref_bones, live_idx, pcb_quats=pcb_quats,
    )
    np.testing.assert_allclose(res["on_hd_weight"][0], 0.0, atol=1e-6)
    np.testing.assert_allclose(res["on_hd_weight"][1], 1.0, atol=1e-6)
    np.testing.assert_allclose(res["on_hd_weight"][2], 0.75, atol=1e-6)
    # on_heading_learn must still use raw hd_weight (not 1 - hd_weight)
    np.testing.assert_allclose(res["on_heading_learn"][0], 1.0, atol=1e-6)
    np.testing.assert_allclose(res["on_heading_learn"][1], 0.0, atol=1e-6)
    np.testing.assert_allclose(res["on_heading_learn"][2], 0.25, atol=1e-6)

    # Missing attitudes remain hidden after live and stock yaw composition.
    pcb_quats[1, 0] = 0.0
    live_with_hd["applied_yaw_deg"][:] = 45
    normal = srv._extract_online_arrays_at_indices(
        live_with_hd, ref_yaw, ref_bones, live_idx, pcb_quats=pcb_quats,
    )
    stock = srv._extract_stock_arrays_at_indices(
        live_with_hd, ref_yaw, ref_bones, live_idx, pcb_quats=pcb_quats,
    )
    for pcb in (normal["on_pcb_quats"], stock["stock_pcb_quats"]):
        np.testing.assert_allclose(np.linalg.norm(pcb[:, 0], axis=1), [1, 0, 1], atol=1e-6)

    # Fallback when hd_weight is None: on_hd_weight=0.0 (clean/K9 OFF), on_heading_learn=1.0
    live_no_hd = {**live_with_hd, "hd_weight": None}
    res_none = srv._extract_online_arrays_at_indices(
        live_no_hd, ref_yaw, ref_bones, live_idx, pcb_quats=pcb_quats,
    )
    np.testing.assert_allclose(res_none["on_hd_weight"], 0.0, atol=1e-6)
    np.testing.assert_allclose(res_none["on_heading_learn"], 1.0, atol=1e-6)

    html_text = (REPO / "tools" / "shark_replay_viewer.html").read_text(encoding="utf-8")
    assert 'id: "on_hd_weight"' in html_text
    assert 'sub: "1 - hd_w"' in html_text
    assert 'tipNote: "0=clean / K9 OFF | 1=heavy damping (1 - hd_weight)"' in html_text


def test_all_pcb_gauges_hide_corrupt_raw_attitudes(tmp_path) -> None:
    """Tier 1. Reject invalid boards before fitting room yaw or drawing any avatar.
    Parallel-safe in tmp_path. One CPU thread, < 1 MB fixture data.
    """
    import tools.shark_replay_viewer as srv

    rec = np.zeros(48, dtype=srv.SLIMEBIN_REC_DTYPE)
    rec["flags"] = (1 << 15) | (1 << 16)
    rec["reset_counter"][24:] = 1
    half = np.linspace(-0.45, 0.45, 24)
    raw = rec["imu"]["raw_rot"]
    raw[..., 0] = np.tile(np.sin(half), 2)[:, None]
    raw[..., 3] = np.tile(np.cos(half), 2)[:, None]
    rec["imu"]["adj_rot"] = raw
    # Mix norm errors and false rotations. A malformed sample entering the
    # yaw fit would also invalidate the clean boards in the same epoch.
    raw[[1, 25], 0] = [0, 1.331454, 0, 0]
    raw[2:7, 0] *= np.array([0.89, 0.91, 1.09, 1.11, np.nan])[:, None]
    path = tmp_path / "boards.slimebin"
    data = bytes(srv.SLIMEBIN_REC_HEADER_BYTES) + rec.tobytes()
    path.write_bytes(data)
    frames = np.arange(len(rec))
    yaw = np.full((len(rec), 9), 0.42)
    recorded = srv._recorded_pcb_quats(path, frames)
    seed = {"use_raw_mount_override": True, "psi_seg_rad": yaw[0], "raw_mount_override_rc": 0}
    seeded = srv._seed_pcb_quats(path, frames, seed, recorded)
    ref = srv._pcb_in_gauge(path, frames, yaw)
    valid = np.ones(len(rec), dtype=bool)
    valid[[1, 2, 5, 6, 25]] = False
    for pcb in (recorded, ref, seeded, srv._heading_pcb_quats(recorded, yaw),
                srv._heading_pcb_quats(seeded, yaw)):
        np.testing.assert_allclose(np.linalg.norm(pcb[:, 0], axis=1), valid, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(pcb[:, 1], axis=1), 1.0, atol=1e-6)
        assert not pcb[:, 2:].any()
    assert path.read_bytes() == data


def test_viewer_pcb_gauge_survives_mount_reset_and_preserves_radial_side(tmp_path) -> None:
    """Tier 1. Independent world yaw on a tilted board, reset cancellation and 6T masks.
    Parallel-safe in tmp_path. One CPU thread, < 1 MB fixture data.
    """
    import tools.shark_replay_viewer as srv

    rec = np.zeros(2, dtype=srv.SLIMEBIN_REC_DTYPE)
    rec["reset_counter"] = [3, 4]
    rec["flags"] = sum(1 << (15 + k) for k in (0, 2, 3, 4, 5, 6))
    rec["imu"]["raw_rot"][:] = [0.5, 0.0, 0.0, np.sqrt(0.75)]
    path = tmp_path / "boards.slimebin"
    path.write_bytes(bytes(srv.SLIMEBIN_REC_HEADER_BYTES) + rec.tobytes())
    frames = np.arange(2)
    psi = np.deg2rad(np.array([[50.0], [-62.0]]))
    yaw = np.deg2rad(np.array([[-25.0], [87.0]]))
    stock = srv._pcb_in_gauge(path, frames, psi)
    ref = srv._pcb_in_gauge(path, frames, psi + yaw)
    online = srv._heading_pcb_quats(stock, yaw)
    np.testing.assert_allclose(online, ref, atol=1e-6)
    np.testing.assert_allclose(ref[0], ref[1], atol=1e-6)
    assert not np.any(ref[:, [1, 7, 8]])
    expected = srv.rot_y_mat(np.radians(25)) @ srv.q_to_mat(rec["imu"]["raw_rot"][0, 0])
    np.testing.assert_allclose(srv.q_to_mat(ref[0, 0]), expected, atol=1e-6)
    seed = {"use_raw_mount_override": True, "psi_seg_rad": [np.radians(25)] * 9, "raw_mount_override_rc": 3}
    seeded = srv._seed_pcb_quats(path, frames, seed, stock)
    np.testing.assert_allclose(seeded[0], ref[0], atol=1e-6)
    np.testing.assert_array_equal(seeded[1], stock[1])

    # The sign of a real left/right outer shin remains visible after world-yaw correction.
    bones = np.zeros((2, 18, 6), np.float32)
    bones[..., 4] = -0.4
    q = np.zeros((2, 18, 4), np.float32)
    q[..., 3] = 1.0
    ang = np.zeros((2, 9))
    ang[:, 5:7] = np.deg2rad([-120.0, 120.0])
    pcb = srv._heading_pcb_quats(q[:, :9], ang)
    u = np.zeros((2, 8, 6), np.float32)
    u[:, 2:4, 2] = -0.12
    u[:, 0, 2] = -0.05
    valid = np.ones((2, 9), bool)
    valid[1, 0] = False
    pos = srv._tracker_puck_positions(bones, q, pcb, u, valid)
    np.testing.assert_allclose(pos[:, 0, 2], [0.05, 0.09], atol=1e-6)
    assert (pos[:, 5, 0] < 0).all() and (pos[:, 6, 0] > 0).all()
    assert (pos[:, 5:7, 2] < 0).all()
