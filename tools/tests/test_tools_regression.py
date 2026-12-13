"""Tier 1 regression tests for retained tools/ modules.

Invariants tested:
  1. Importing tools.sim_physical_imu keeps torch unloaded on CPU, and binds
     cleanly when a torch module is already present in sys.modules.
  2. Viewer BUNDLE_SCHEMA_VERSION == 8, runtime _extract_online_arrays_at_indices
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


def test_viewer_disturb_strip_inversion_and_schema_v8() -> None:
    """Viewer BUNDLE_SCHEMA_VERSION == 8, runtime _extract_online_arrays_at_indices strip 12 & heading learn."""
    import tools.shark_replay_viewer as srv

    assert srv.BUNDLE_SCHEMA_VERSION == 8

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
