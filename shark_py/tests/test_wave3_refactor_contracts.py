"""Wave 3 refactor contract tests: batch SO(3) bit-exactness, shared helpers, and SolveResult schema.

Verifies:
1. Bit-exact differential parity (0 ULP) between batch NumPy SO(3) helpers in
   `calib_unified_types.py` and the scalar `@njit` routines in `ik_math.py` across
   1,000,000 Haar rotations, edge angles {0, 1e-15, 1e-12, 1e-8, 1e-4, pi - 1e-9, pi},
   Shepperd diagonal-tie matrices, and non-finite / degenerate inputs (Plan Sec 2.2 & R3).
2. Quaternion order converters `xyzw_to_wxyz` / `wxyz_to_xyzw` and validation errors.
3. Shared helpers `is_live_stand_lock`, `active_tree_edges`, `compute_stance_episodes`,
   and `Stage0To2Output` identity across `calib_unified_types` and `calib_unified_s012`.
4. Full 59-field `SolveResult` schema (exact field names, count, dtypes, shapes, and
   OTPE `ALL_EDGES` keys) on a synthetic capture (Plan Sec 1.3 & R11).

Pure ASCII.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from numba import njit

pytestmark = [pytest.mark.slow, pytest.mark.xdist_group("haar_1m")]

from shark_py.shark import calib_unified_s012 as s012_mod
from shark_py.shark import calib_unified_types as t_mod
from shark_py.shark.calib_unified import solve_unified_calibration
from shark_py.shark.calib_unified_types import (
    DEFAULT_BONES13_M,
    MAX_BODY_SLOTS,
    NUM_BONES,
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_L_FOOT,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_L_UA,
    SLOT_R_FOOT,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_R_UA,
    SLOT_WAIST,
    TOTAL_EDGE_SLOTS,
    SolveConfig,
    SolveResult,
    Stage0To2Output,
    StandAnchorInput,
    active_tree_edges,
    compute_stance_episodes,
    is_live_stand_lock,
    mats_to_quats,
    quats_to_mats,
    rot_y_batch,
    so3_exp_batch,
    so3_log_batch,
    swing_twist_batch,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
from shark_py.shark.ik_math import (
    mat3_to_quat_wxyz,
    quat_to_mat3_wxyz,
    rot_y_mat3,
    so3_exp,
    so3_log,
    swing_twist_yxz,
)
from shark_py.shark.otpe import ALL_EDGES
from shark_py.tests import _wave3_fixtures as fx


# ---------------------------------------------------------------------------
# Reference loops calling ik_math scalar routines directly
# ---------------------------------------------------------------------------


@njit(nogil=True)
def _ref_quats_to_mats(q: np.ndarray) -> np.ndarray:
    n = q.shape[0]
    out = np.empty((n, 9), np.float64)
    for i in range(n):
        quat_to_mat3_wxyz(q[i, 0], q[i, 1], q[i, 2], q[i, 3], out[i], 0)
    return out.reshape(n, 3, 3)


@njit(nogil=True)
def _ref_mats_to_quats(r_flat: np.ndarray) -> np.ndarray:
    n = r_flat.shape[0]
    out = np.empty((n, 4), np.float64)
    for i in range(n):
        w, x, y, z = mat3_to_quat_wxyz(r_flat[i], 0)
        out[i, 0] = w
        out[i, 1] = x
        out[i, 2] = y
        out[i, 3] = z
    return out


@njit(nogil=True)
def _ref_rot_y(rad: np.ndarray) -> np.ndarray:
    n = rad.size
    out = np.empty((n, 9), np.float64)
    for i in range(n):
        rot_y_mat3(rad[i], out[i], 0)
    return out.reshape(n, 3, 3)


@njit(nogil=True)
def _ref_so3_exp(w: np.ndarray) -> np.ndarray:
    n = w.shape[0]
    out = np.empty((n, 9), np.float64)
    for i in range(n):
        so3_exp(w[i, 0], w[i, 1], w[i, 2], out[i], 0)
    return out.reshape(n, 3, 3)


@njit(nogil=True)
def _ref_so3_log(r_flat: np.ndarray) -> np.ndarray:
    n = r_flat.shape[0]
    out = np.empty((n, 3), np.float64)
    for i in range(n):
        so3_log(r_flat[i], 0, out[i], 0)
    return out


@njit(nogil=True)
def _ref_swing_twist(r_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = r_flat.shape[0]
    gam = np.empty(n, np.float64)
    tilt = np.empty((n, 2), np.float64)
    for i in range(n):
        gam[i] = swing_twist_yxz(r_flat[i], 0, tilt[i], 0)
    return gam, tilt


# ---------------------------------------------------------------------------
# Edge-case builders (R3: 1e6 Haar + edge angles + Shepperd diagonal ties)
# ---------------------------------------------------------------------------


def _build_edge_rotvecs() -> np.ndarray:
    angles = (0.0, 1e-15, 1e-12, 1e-8, 1e-4, 1e-5, 1e-6, math.pi - 1e-3, math.pi - 1e-9, math.pi)
    axes = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [0.3, -0.7, 0.65],
        ],
        dtype=np.float64,
    )
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    vecs = [ang * ax for ang in angles for ax in axes]
    # Non-finite / zero cases
    vecs.extend(
        [
            np.array([0.0, 0.0, 0.0]),
            np.array([float("nan"), 0.0, 0.0]),
            np.array([0.0, float("inf"), 0.0]),
            np.array([0.0, 0.0, float("-inf")]),
        ]
    )
    return np.asarray(vecs, dtype=np.float64)


def _build_shepperd_tie_mats() -> np.ndarray:
    mats = [
        np.eye(3, dtype=np.float64),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
        # 180-deg around diagonal axes (equal diagonal elements, trace = -1)
        np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
        np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        # 120-deg rotations (exact trace = 0, diagonal all 0 -> tie on m0==m4==m8==0)
        np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        # Negative-trace 180-deg around (1,1,1)/sqrt(3): diag = -1/3, -1/3, -1/3
        (2.0 / 3.0) * np.ones((3, 3), dtype=np.float64) - np.eye(3, dtype=np.float64),
        # Degenerate zero and NaN matrices
        np.zeros((3, 3), dtype=np.float64),
        np.full((3, 3), float("nan"), dtype=np.float64),
    ]
    return np.asarray(mats, dtype=np.float64)


@pytest.fixture(scope="module")
def haar_quats_1m() -> np.ndarray:
    rng = np.random.default_rng(20261206)
    q = rng.standard_normal((1_000_000, 4))
    # Include unnormalized, tiny, zero, and NaN edge quaternions
    edge_q = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [1e-14, 0.0, 0.0, 0.0],
            [2.5, -1.5, 0.5, 3.0],
            [float("nan"), 0.0, 0.0, 1.0],
            [float("inf"), 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    return np.ascontiguousarray(np.vstack([edge_q, q]), dtype=np.float64)


def _assert_bit_exact(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    nan_a = np.isnan(actual)
    nan_e = np.isnan(expected)
    assert np.array_equal(nan_a, nan_e), f"{label}: NaN mask mismatch"
    mask = ~nan_e
    if not np.array_equal(actual[mask], expected[mask]):
        diff = np.abs(actual[mask] - expected[mask])
        n_ne = int(np.count_nonzero(actual[mask] != expected[mask]))
        raise AssertionError(
            f"{label}: {n_ne}/{int(np.count_nonzero(mask))} elements differ (max_abs={float(diff.max()):.3e})"
        )


def test_quats_to_mats_bit_exact(haar_quats_1m: np.ndarray) -> None:
    got = quats_to_mats(haar_quats_1m)
    ref = _ref_quats_to_mats(haar_quats_1m)
    _assert_bit_exact(got, ref, "quats_to_mats")
    # Also verify arbitrary leading dimensions
    got_2d = quats_to_mats(haar_quats_1m[:24].reshape(4, 6, 4))
    _assert_bit_exact(got_2d.reshape(24, 3, 3), ref[:24], "quats_to_mats_nd")


def test_mats_to_quats_bit_exact(haar_quats_1m: np.ndarray) -> None:
    mats_haar = quats_to_mats(haar_quats_1m)
    edge_mats = so3_exp_batch(_build_edge_rotvecs())
    tie_mats = _build_shepperd_tie_mats()
    all_mats = np.ascontiguousarray(np.concatenate([tie_mats, edge_mats, mats_haar], axis=0))
    flat = all_mats.reshape(-1, 9)
    ref = _ref_mats_to_quats(flat)
    _assert_bit_exact(mats_to_quats(all_mats), ref, "mats_to_quats(3x3)")
    _assert_bit_exact(mats_to_quats(flat), ref, "mats_to_quats(flat9)")


def test_rot_y_batch_bit_exact() -> None:
    rng = np.random.default_rng(12345)
    edge = np.array(
        [0.0, -0.0, 1e-15, 1e-12, 1e-8, 1e-4, math.pi / 2, math.pi - 1e-9, math.pi, -math.pi],
        dtype=np.float64,
    )
    angles = np.concatenate([edge, rng.uniform(-4.0 * math.pi, 4.0 * math.pi, 1_000_000)])
    _assert_bit_exact(rot_y_batch(angles), _ref_rot_y(angles), "rot_y_batch")


def test_so3_exp_batch_bit_exact() -> None:
    rng = np.random.default_rng(54321)
    edge = _build_edge_rotvecs()
    # Random directions with angle in [0, pi]
    dirs = rng.standard_normal((1_000_000, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    angs = rng.uniform(0.0, math.pi, (1_000_000, 1))
    vecs = np.ascontiguousarray(np.vstack([edge, dirs * angs]), dtype=np.float64)
    _assert_bit_exact(so3_exp_batch(vecs), _ref_so3_exp(vecs), "so3_exp_batch")


def test_so3_log_batch_bit_exact(haar_quats_1m: np.ndarray) -> None:
    mats_haar = quats_to_mats(haar_quats_1m)
    edge_mats = so3_exp_batch(_build_edge_rotvecs())
    tie_mats = _build_shepperd_tie_mats()
    all_mats = np.ascontiguousarray(np.concatenate([tie_mats, edge_mats, mats_haar], axis=0))
    flat = all_mats.reshape(-1, 9)
    ref = _ref_so3_log(flat)
    _assert_bit_exact(so3_log_batch(all_mats), ref, "so3_log_batch(3x3)")
    _assert_bit_exact(so3_log_batch(flat), ref, "so3_log_batch(flat9)")


def test_swing_twist_batch_bit_exact(haar_quats_1m: np.ndarray) -> None:
    mats_haar = quats_to_mats(haar_quats_1m)
    edge_mats = so3_exp_batch(_build_edge_rotvecs())
    tie_mats = _build_shepperd_tie_mats()
    all_mats = np.ascontiguousarray(np.concatenate([tie_mats, edge_mats, mats_haar], axis=0))
    flat = all_mats.reshape(-1, 9)
    ref_g, ref_t = _ref_swing_twist(flat)
    got_g, got_t = swing_twist_batch(all_mats)
    _assert_bit_exact(got_g, ref_g, "swing_twist_batch.gamma(3x3)")
    _assert_bit_exact(got_t, ref_t, "swing_twist_batch.tilt(3x3)")
    got_g9, got_t9 = swing_twist_batch(flat)
    _assert_bit_exact(got_g9, ref_g, "swing_twist_batch.gamma(flat9)")
    _assert_bit_exact(got_t9, ref_t, "swing_twist_batch.tilt(flat9)")


# ---------------------------------------------------------------------------
# Quaternion order converters and shared helpers
# ---------------------------------------------------------------------------


def test_quat_order_converters_and_errors() -> None:
    q_xyzw = np.array([[0.1, 0.2, 0.3, 0.9], [-0.4, 0.5, -0.6, 0.45]], dtype=np.float32)
    q_wxyz = xyzw_to_wxyz(q_xyzw)
    assert q_wxyz.dtype == np.float64
    assert q_wxyz.shape == (2, 4)
    np.testing.assert_array_equal(q_wxyz[:, 0], q_xyzw[:, 3].astype(np.float64))
    np.testing.assert_array_equal(q_wxyz[:, 1:], q_xyzw[:, :3].astype(np.float64))
    np.testing.assert_array_equal(wxyz_to_xyzw(q_wxyz), q_xyzw.astype(np.float64))

    # 1D flat multiple-of-4 and empty
    flat = q_xyzw.ravel()
    assert np.array_equal(xyzw_to_wxyz(flat), q_wxyz.ravel())
    assert np.array_equal(wxyz_to_xyzw(q_wxyz.ravel()), flat.astype(np.float64))
    assert xyzw_to_wxyz(np.empty(0, dtype=np.float64)).shape == (0,)
    assert wxyz_to_xyzw(np.empty(0, dtype=np.float64)).shape == (0,)

    with pytest.raises(ValueError, match="1D quaternion array length must be a multiple of 4"):
        xyzw_to_wxyz(np.zeros(5))
    with pytest.raises(ValueError, match="1D quaternion array length must be a multiple of 4"):
        wxyz_to_xyzw(np.zeros(3))
    with pytest.raises(ValueError, match="Quaternion array last dimension must be 4"):
        xyzw_to_wxyz(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="Quaternion array last dimension must be 4"):
        wxyz_to_xyzw(np.zeros((2, 5)))


def test_shared_contract_helpers() -> None:
    assert s012_mod.Stage0To2Output is Stage0To2Output
    assert s012_mod.active_tree_edges is active_tree_edges
    assert s012_mod.compute_stance_episodes is compute_stance_episodes

    cfg_none = SolveConfig(fixed_bone_lengths=True, initial_bone_lengths_m=DEFAULT_BONES13_M.copy())
    assert not is_live_stand_lock(cfg_none)

    anchor_explicit = StandAnchorInput(
        has_explicit_stand_window=True,
        q_raw_stand=np.zeros((11, 4), dtype=np.float64),
        hmd_yaw_stand_rad=0.0,
        y_stand_m=1.6,
    )
    cfg_exp = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=DEFAULT_BONES13_M.copy(),
        stand_anchor=anchor_explicit,
    )
    assert not is_live_stand_lock(cfg_exp)

    anchor_live = StandAnchorInput(
        has_explicit_stand_window=False,
        q_raw_stand=np.zeros((11, 4), dtype=np.float64),
        hmd_yaw_stand_rad=0.0,
        y_stand_m=1.6,
    )
    cfg_live = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=DEFAULT_BONES13_M.copy(),
        stand_anchor=anchor_live,
    )
    assert is_live_stand_lock(cfg_live)

    # active_tree_edges canonical topology (with waist vs direct chest->hip)
    slots_full = np.array(
        [SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_UA, SLOT_R_UA, SLOT_L_FOOT, SLOT_R_FOOT],
        dtype=np.int32,
    )
    assert active_tree_edges(slots_full) == [
        (SLOT_CHEST, SLOT_WAIST),
        (SLOT_WAIST, SLOT_HIP),
        (SLOT_HIP, SLOT_L_TH),
        (SLOT_HIP, SLOT_R_TH),
        (SLOT_L_TH, SLOT_L_SH),
        (SLOT_R_TH, SLOT_R_SH),
        (SLOT_CHEST, SLOT_L_UA),
        (SLOT_CHEST, SLOT_R_UA),
        (SLOT_L_SH, SLOT_L_FOOT),
        (SLOT_R_SH, SLOT_R_FOOT),
    ]
    slots_no_waist = np.array([SLOT_HIP, SLOT_CHEST, SLOT_L_TH, SLOT_L_SH], dtype=np.int32)
    assert active_tree_edges(slots_no_waist) == [
        (SLOT_CHEST, SLOT_HIP),
        (SLOT_HIP, SLOT_L_TH),
        (SLOT_L_TH, SLOT_L_SH),
    ]

    # compute_stance_episodes
    sp = np.array([1.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float64)
    fq = np.array([0.001, 0.02, 0.001, 0.001], dtype=np.float64)
    ep, n_ep = compute_stance_episodes(fq, sp, 5)
    assert ep.dtype == np.int32
    assert n_ep == 2
    np.testing.assert_array_equal(ep, np.array([0, 0, 0, 1, 1], dtype=np.int32))


# ---------------------------------------------------------------------------
# SolveResult 59-field schema contract (Plan Sec 1.3 & R11)
# ---------------------------------------------------------------------------


def test_solve_result_schema() -> None:
    expected_fields = (
        "solved",
        "message",
        "bone_lengths_m",
        "bone_sigma_m",
        "bone_gamma",
        "eye_height_m",
        "eye_height_sigma_m",
        "eye_height_gamma",
        "estimated_full_height_m",
        "hmd_stand_y_m",
        "y_floor_m",
        "y_floor_sigma_m",
        "z_floor",
        "floor_mismatch_detected",
        "foot_slide_old_cm",
        "foot_slide_new_cm",
        "floor_branch",
        "w6t",
        "stand_locked",
        "stand_ref_idx",
        "world_yaw_stand_rad",
        "q_raw_stand_eff",
        "r_sensor_to_bone",
        "alpha_rad",
        "phi_world_rad",
        "stance_dy_rad",
        "slouch_xz_rad",
        "end_drift_rad",
        "mount_sigma_deg",
        "mount_gamma",
        "mount_confident",
        "connected",
        "peak_tilt_deg",
        "planarity",
        "mermaid_refined",
        "mermaid_delta_deg",
        "walk_fwd_samples",
        "arms_solved",
        "arm_frames",
        "arm_rms_cm",
        "arm_summary",
        "head_turn_frames",
        "squat_bend_frames",
        "strap_warm_start",
        "strap_gamma",
        "accel_polarity_o24_idx",
        "accel_polarity_quarantined_mask",
        "accel_polarity_faults",
        "predicted_slots",
        "swap_candidates",
        "swap_snr_lr",
        "swap_lr_confident",
        "swap_bayes_log_factor",
        "chi2_per_dof",
        "lm_iterations",
        "raw_floor_offset_m",
        "raw_slot_for_canonical",
        "accel_polarity_fault_mask",
        "accel_polarity_evaluated_mask",
    )
    actual_fields = tuple(f.name for f in dataclasses.fields(SolveResult))
    assert len(expected_fields) == 59
    assert actual_fields == expected_fields

    syn = fx.generate_ucst_synthetic_capture(seed=101, y_floor_m=0.0, mount_mode="haar", yaw_drift_deg=20.0)
    cap = syn.capture.to_capture_input(t_mod.CaptureInput)
    cfg = SolveConfig(
        fixed_bone_lengths=False,
        initial_bone_lengths_m=fx.UCST_DEFAULT_INIT_BONES_13.copy(),
        compute_strap_warm_start=True,
    )
    res = solve_unified_calibration(cap, cfg)
    assert isinstance(res, SolveResult)
    assert res.solved is True

    # Array shapes and dtypes
    array_specs: dict[str, tuple[tuple[int, ...], np.dtype]] = {
        "bone_lengths_m": ((NUM_BONES,), np.dtype(np.float64)),
        "bone_sigma_m": ((NUM_BONES,), np.dtype(np.float64)),
        "bone_gamma": ((NUM_BONES,), np.dtype(np.float64)),
        "q_raw_stand_eff": ((MAX_BODY_SLOTS, 4), np.dtype(np.float64)),
        "r_sensor_to_bone": ((MAX_BODY_SLOTS, 9), np.dtype(np.float64)),
        "alpha_rad": ((MAX_BODY_SLOTS,), np.dtype(np.float64)),
        "phi_world_rad": ((MAX_BODY_SLOTS,), np.dtype(np.float64)),
        "stance_dy_rad": ((MAX_BODY_SLOTS,), np.dtype(np.float64)),
        "slouch_xz_rad": ((MAX_BODY_SLOTS * 2,), np.dtype(np.float64)),
        "end_drift_rad": ((MAX_BODY_SLOTS,), np.dtype(np.float64)),
        "mount_sigma_deg": ((MAX_BODY_SLOTS,), np.dtype(np.float64)),
        "mount_gamma": ((MAX_BODY_SLOTS,), np.dtype(np.float64)),
        "mount_confident": ((MAX_BODY_SLOTS,), np.dtype(np.bool_)),
        "connected": ((MAX_BODY_SLOTS,), np.dtype(np.bool_)),
        "peak_tilt_deg": ((MAX_BODY_SLOTS,), np.dtype(np.float64)),
        "planarity": ((MAX_BODY_SLOTS,), np.dtype(np.float64)),
        "mermaid_delta_deg": ((MAX_BODY_SLOTS,), np.dtype(np.float64)),
        "strap_gamma": ((TOTAL_EDGE_SLOTS,), np.dtype(np.float64)),
        "accel_polarity_o24_idx": ((MAX_BODY_SLOTS,), np.dtype(np.int32)),
        "predicted_slots": ((cap.k_slots,), np.dtype(np.int32)),
        "raw_slot_for_canonical": ((MAX_BODY_SLOTS,), np.dtype(np.int32)),
    }
    for name, (exp_shape, exp_dtype) in array_specs.items():
        val = getattr(res, name)
        assert isinstance(val, np.ndarray), f"{name} is not ndarray: {type(val)}"
        assert val.shape == exp_shape, f"{name}: shape {val.shape} != {exp_shape}"
        assert val.dtype == exp_dtype, f"{name}: dtype {val.dtype} != {exp_dtype}"

    # Scalar & container types
    for bname in ("solved", "floor_mismatch_detected", "stand_locked", "mermaid_refined", "arms_solved", "swap_lr_confident"):
        assert isinstance(getattr(res, bname), (bool, np.bool_)), f"{bname} not bool"
    for iname in (
        "stand_ref_idx",
        "walk_fwd_samples",
        "arm_frames",
        "head_turn_frames",
        "squat_bend_frames",
        "accel_polarity_quarantined_mask",
        "lm_iterations",
    ):
        assert isinstance(getattr(res, iname), (int, np.integer)), f"{iname} not int"
    for fname in (
        "eye_height_m",
        "eye_height_sigma_m",
        "eye_height_gamma",
        "estimated_full_height_m",
        "hmd_stand_y_m",
        "y_floor_m",
        "y_floor_sigma_m",
        "z_floor",
        "foot_slide_old_cm",
        "foot_slide_new_cm",
        "w6t",
        "world_yaw_stand_rad",
        "arm_rms_cm",
        "swap_snr_lr",
        "swap_bayes_log_factor",
        "chi2_per_dof",
        "raw_floor_offset_m",
    ):
        assert isinstance(getattr(res, fname), (float, np.floating)), f"{fname} not float"
    for sname in ("message", "floor_branch", "arm_summary"):
        assert isinstance(getattr(res, sname), str), f"{sname} not str"
    assert isinstance(res.accel_polarity_faults, list)
    assert isinstance(res.swap_candidates, list)

    assert res.strap_warm_start is not None
    assert isinstance(res.strap_warm_start, dict)
    valid_edges = {e.name for e in ALL_EDGES}
    for k, v in res.strap_warm_start.items():
        assert k in valid_edges, f"unexpected strap_warm_start key {k!r}"
        assert isinstance(v, np.ndarray) and v.shape == (6,) and v.dtype == np.float64


# ---------------------------------------------------------------------------
# PR Review Regression Contracts (5 fixes: 1 P1 + 4 P2)
# ---------------------------------------------------------------------------


def test_pr_fix1_prep_ctrl_pos_edge_y_step_corr_and_short_hp() -> None:
    """P1: prep_ctrl_pos applies y_step_corr on edge frames and guards ri < n_hp on jump check."""
    from shark_py.shark.calib_unified_s012_kernels import prep_ctrl_pos

    n_u = 30
    trim = 4
    n_trim = n_u - 2 * trim
    t_raw = np.arange(n_u, dtype=np.float64) * 0.01
    t_u = t_raw.copy()
    near_idx = np.arange(n_u, dtype=np.int32)
    gap_ok = np.ones(n_u, dtype=np.bool_)
    # Large vertical step offset (+2.0 m): without subtracting y_step_corr from hmd_pos_raw,
    # edge frames (u < trim, u >= trim + n_trim) compute reach = |1.0 - 3.6| = 2.6 > 1.55 (invalid).
    y_step_corr = np.full(n_u, 2.0, dtype=np.float64)
    hh = np.ones(n_u, dtype=np.bool_)
    hp = np.zeros((n_u, 3), dtype=np.float64)
    hp[:, 0] = 0.25 + 0.002 * np.arange(n_u, dtype=np.float64)
    hp[:, 1] = 3.0  # cy = 3.0 - 2.0 = 1.0
    hp[:, 2] = -0.20
    hmd_pos_raw = np.zeros((n_u, 3), dtype=np.float64)
    hmd_pos_raw[:, 1] = 3.6  # corrected hy = 3.6 - 2.0 = 1.6 -> vertical diff = 0.6 m
    hmd_pos_trim = np.zeros((n_trim, 3), dtype=np.float64)
    hmd_pos_trim[:, 1] = 1.6

    work3_a = np.zeros((n_u, 3), dtype=np.float64)
    valid_u = np.zeros(n_u, dtype=np.bool_)
    filt_valid_u = np.zeros(n_u, dtype=np.bool_)
    coreset_valid_u = np.zeros(n_u, dtype=np.bool_)

    ok_edge = prep_ctrl_pos(
        t_raw,
        t_u,
        near_idx,
        gap_ok,
        y_step_corr,
        hh,
        hp,
        hmd_pos_raw,
        hmd_pos_trim,
        trim,
        n_trim,
        100.0,
        work3_a,
        valid_u,
        filt_valid_u,
        coreset_valid_u,
    )
    assert ok_edge == 1
    assert np.all(valid_u[:trim]), "Leading edge frames must remain valid with y_step_corr applied"
    assert np.all(valid_u[trim + n_trim :]), "Trailing edge frames must remain valid with y_step_corr applied"

    # Case B: hp shorter than hh / near_idx with dt_raw < 0.015 (exercises L341 ri < n_hp guard)
    n_short = 10
    hp_short = np.ascontiguousarray(hp[:n_short].copy(), dtype=np.float64)
    valid_u2 = np.zeros(n_u, dtype=np.bool_)
    filt_valid_u2 = np.zeros(n_u, dtype=np.bool_)
    coreset_valid_u2 = np.zeros(n_u, dtype=np.bool_)
    work3_a2 = np.zeros((n_u, 3), dtype=np.float64)

    ok_short = prep_ctrl_pos(
        t_raw,
        t_u,
        near_idx,
        gap_ok,
        y_step_corr,
        hh,
        hp_short,
        hmd_pos_raw,
        hmd_pos_trim,
        trim,
        n_trim,
        100.0,
        work3_a2,
        valid_u2,
        filt_valid_u2,
        coreset_valid_u2,
    )
    assert ok_short == 1
    assert np.all(valid_u2[:n_short])
    assert not np.any(valid_u2[n_short:])


def test_pr_fix2_select_stand_anchor_pitch_gimbal_guard() -> None:
    """P2: select_stand_anchor fallback heading uses pitch-gimbal guard (hypot(fx, fz) >= 0.25)."""
    from shark_py.shark.calib_unified_s012 import select_stand_anchor
    from shark_py.shark.calib_unified_types import PreprocessedCapture

    def _make_proc(r_hmd_3x3: np.ndarray) -> PreprocessedCapture:
        n = 25
        q_hmd = np.repeat(mats_to_quats(r_hmd_3x3.reshape(1, 3, 3)), n, axis=0)
        q_id = np.zeros((n, 4), dtype=np.float64)
        q_id[:, 0] = 1.0
        z3 = np.zeros((n, 3), dtype=np.float64)
        hmd_pos = np.zeros((n, 3), dtype=np.float64)
        hmd_pos[:, 1] = 1.65
        q_filt: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
        w_filt: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
        a_filt: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
        alpha_filt: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
        imu_ok: list[np.ndarray | None] = [None] * MAX_BODY_SLOTS
        q_filt[SLOT_HIP] = q_id.copy()
        w_filt[SLOT_HIP] = z3.copy()
        a_filt[SLOT_HIP] = z3.copy()
        alpha_filt[SLOT_HIP] = z3.copy()
        imu_ok[SLOT_HIP] = np.ones(n, dtype=np.bool_)
        return PreprocessedCapture(
            fs=50.0,
            dt=0.02,
            n=n,
            t_sec=np.arange(n, dtype=np.float64) * 0.02,
            active_slots=np.array([SLOT_HIP], dtype=np.int32),
            raw_idx_for_slot=np.full(MAX_BODY_SLOTS, -1, dtype=np.int32),
            slot_is_imu=np.ones(MAX_BODY_SLOTS, dtype=np.bool_),
            slot_has_accel=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
            hmd_pos=hmd_pos,
            hmd_vel=z3.copy(),
            hmd_acc=z3.copy(),
            hmd_quat=q_hmd,
            hmd_w=z3.copy(),
            hmd_alpha=z3.copy(),
            hmd_ok=np.ones(n, dtype=np.bool_),
            ctrl_pos=[None, None],
            ctrl_acc=[None, None],
            ctrl_valid=np.zeros((2, n), dtype=np.bool_),
            has_hand_rot_input=False,
            ctrl_rot=[None, None],
            ctrl_need_reset=[None, None],
            ctrl_rot_usable=np.zeros(2, dtype=np.bool_),
            q_filt=q_filt,
            a_filt=a_filt,
            w_filt=w_filt,
            alpha_filt=alpha_filt,
            imu_ok=imu_ok,
            tracker_pos_opt=[None] * MAX_BODY_SLOTS,
            arms_reset_modes=np.zeros(MAX_BODY_SLOTS, dtype=np.int32),
            splice_break_times=np.empty(0, dtype=np.float64),
        )

    for psi_true, pitch_rad in ((1.15, 0.5 * math.pi), (-0.85, -0.5 * math.pi), (0.65, 0.0)):
        ry = rot_y_batch(np.array([psi_true], dtype=np.float64))[0]
        rx = so3_exp_batch(np.array([[pitch_rad, 0.0, 0.0]], dtype=np.float64))[0]
        r_mat = ry @ rx
        if abs(pitch_rad) > 1.0:
            assert math.hypot(-float(r_mat[0, 2]), -float(r_mat[2, 2])) < 0.25
        anchor = select_stand_anchor(_make_proc(r_mat), stand_anchor=None)
        err = abs(math.atan2(math.sin(anchor.psi_hmd0 - psi_true), math.cos(anchor.psi_hmd0 - psi_true)))
        assert err < 1e-6, f"psi_true={psi_true}, pitch={pitch_rad}, got={anchor.psi_hmd0}"


def test_pr_fix3_map_camelcase_pacer_and_nonfinite_bone_sanitization() -> None:
    """P2: run_box_lm supports camelCase maybeYield; make_map_x0 sanitizes NaN/Inf bones."""
    from shark_py.shark.calib_proportions import ProportionsStatus
    from shark_py.shark.calib_unified_map import _slimevr_bones_to_internal, build_map_problem, make_map_x0
    from shark_py.shark.calib_unified_s012 import run_stages_0_to_2

    # 1. Non-finite entries in initial_bone_lengths_m[0..12]
    bad_bones = DEFAULT_BONES13_M.copy()
    bad_bones[0] = float("nan")
    bad_bones[2] = float("inf")
    bad_bones[6] = float("-inf")
    bad_bones[9] = float("nan")
    internal = _slimevr_bones_to_internal(bad_bones)
    assert internal.shape == (NUM_BONES,)
    assert np.all(np.isfinite(internal))
    np.testing.assert_allclose(internal, _slimevr_bones_to_internal(DEFAULT_BONES13_M), rtol=0.0, atol=0.0)

    # 2. CamelCase-only pacer (only maybeYield, no maybe_yield) in solve_unified_calibration -> run_box_lm
    class _CamelPacer:
        def __init__(self) -> None:
            self.calls = 0

        def maybeYield(self, _cost: int) -> None:
            self.calls += 1

    syn = fx.generate_ucst_synthetic_capture(seed=303, dur_sec=18.0, fs_hz=50.0, mount_mode="haar")
    cap = syn.capture.to_capture_input(t_mod.CaptureInput)
    pacer = _CamelPacer()
    cfg = SolveConfig(
        fixed_bone_lengths=False,
        initial_bone_lengths_m=bad_bones.copy(),
        pacer=pacer,
    )
    res = solve_unified_calibration(cap, cfg)
    assert res.solved is True
    assert pacer.calls > 0
    assert np.all(np.isfinite(res.bone_lengths_m))

    # 3. Direct make_map_x0 check on use_calibrated_fixed_ratios branch with NaN/Inf in pri.fixed_bones_ref
    s012 = run_stages_0_to_2(cap, cfg)
    assert s012 is not None
    ctx = build_map_problem(
        active_slots=s012.active_slots,
        slot_is_imu=s012.slot_is_imu,
        slot_has_accel=s012.slot_has_accel,
        quarantined=s012.pol.quarantined_for_solver,
        quarantined_mask=s012.post_quarantined_mask,
        dur_sec=s012.dur_sec,
        t_start_sec=s012.t_start_sec,
        t_end_sec=s012.t_end_sec,
        splice_break_times=s012.splice_break_times,
        stand=s012.stand,
        coresets=s012.coresets,
        s1_init=s012.s1_init,
        config=dataclasses.replace(cfg, prior_status=ProportionsStatus.CALIBRATED),
    )
    pri_bad = ctx.problem.priors._replace(
        use_calibrated_fixed_ratios=True,
        has_fixed_bones_ref=True,
        fixed_bones_ref=np.array(
            [float("nan"), float("inf"), float("-inf"), 0.0, 0.04, float("nan"), 0.4, 0.4, 0.05, float("inf"), 0.08, 0.3, float("nan")],
            dtype=np.float64,
        ),
    )
    ctx_bad = dataclasses.replace(ctx, problem=ctx.problem._replace(priors=pri_bad))
    x0 = make_map_x0(ctx_bad, y_floor_init=0.0)
    assert np.all(np.isfinite(x0[:13]))
    assert np.all(x0[:13] >= pri_bad.lb[:13])
    assert np.all(x0[:13] <= pri_bad.ub[:13])


def test_pr_fix4_proportions_failed_solve_and_direct_sample_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """P2: failed 2nd solve clears lastProposal; addDirectSampleV2 resets stale state; applyLastProposal preserves."""
    from shark_py.shark import calib_proportions as cp_mod
    from shark_py.shark.calib_proportions import CaptureState, PhysicsProportionsCalibrator
    from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
    from shark_py.slimevr.math_quat import Quaternion

    cal = PhysicsProportionsCalibrator()
    skel = HumanSkeleton()
    dummy_ws = {ALL_EDGES[0].name: np.zeros(6, dtype=np.float64)}
    dummy_prop = cp_mod.CalibrationProposal(
        ok=True,
        message="ok",
        hmdHeightCm=165.0,
        eyeHeightCm=165.0,
        estimatedFullHeightCm=176.0,
        footSlideOldCm=3.0,
        footSlideNewCm=1.0,
        headTurnFrames=20,
        squatBendFrames=25,
        mountingAvailable=False,
        mountingAppliedCount=0,
        mountingTotalCount=0,
        mountingSkippedParts=[],
        mountingMermaidRefined=False,
        mountingSummary="",
        armsSolved=False,
        armFrames=0,
        armSphereRmsCm=0.0,
        armSummary="",
        floorMismatchDetected=False,
        estimatedFloorOffsetCm=0.0,
        diffs=[],
        proposedMeters={SkeletonConfigOffsets.NECK: 0.09},
        solvedStrapWarmStart=dummy_ws,
    )
    cal.lastProposal = dummy_prop
    cal._lastCanonicalStrapWarmStart = dummy_ws
    cal.captureState = CaptureState.SOLVED

    # Verify applyLastProposal preserves lastProposal & _lastCanonicalStrapWarmStart (test_ppct_22 contract)
    assert cal.applyLastProposal(skel, applyMounting=False) is True
    assert cal.lastProposal is dummy_prop
    assert cal._lastCanonicalStrapWarmStart is dummy_ws
    assert cal.getLastSolvedStrapWarmStart(True) is dummy_ws

    # 1. Failed 2nd solve via _fail_solve(keep_state=False) must clear lastProposal & warm-start
    cal.captureState = CaptureState.CAPTURING
    cal._pendingMountingOutcome = object()
    fail_prop = cal.stopAndSolve(skel)
    assert fail_prop.ok is False
    assert cal.captureState == CaptureState.ERROR
    assert cal.lastProposal is None
    assert cal._pendingMountingOutcome is None
    assert cal._lastCanonicalStrapWarmStart is None

    # 2. Unexpected exception inside _solve_from_capture_input must also clear lastProposal
    cal.lastProposal = dummy_prop
    cal._lastCanonicalStrapWarmStart = dummy_ws
    cal._pendingMountingOutcome = object()
    cal.captureState = CaptureState.CAPTURING

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("synthetic solver failure")

    monkeypatch.setattr(cp_mod.UnifiedCalibrationSolver, "solve", staticmethod(_boom))
    monkeypatch.setattr(cp_mod.UnifiedCalibrationSolver, "solve_with_strap_fit", staticmethod(_boom))
    cap_in = t_mod.CaptureInput(
        n_frames=100,
        k_slots=7,
        t_sec=np.linspace(0.0, 2.0, 100, dtype=np.float64),
        hmd_pos=np.tile(np.array([0.0, 1.6, 0.0], dtype=np.float64), (100, 1)),
        hmd_rot=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (100, 1)),
        conn_mask=np.full(100, 0x7F, dtype=np.int32),
        fresh_mask=None,
        conn_per_slot=None,
        fresh_per_slot=None,
        q_raw=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (100, 7, 1)),
        a_raw=np.zeros((100, 7, 3), dtype=np.float64),
    )
    with pytest.raises(RuntimeError, match="synthetic solver failure"):
        cal._solve_from_capture_input(
            n_frames=100,
            total_dur_s=2.0,
            cap_input=cap_in,
            hpm=skel,
            y_floor_m=0.0,
            u_nom_priors=None,
            using_learned_u=False,
            live_head_turn_count=0,
            live_squat_bend_count=0,
            run_assigned_swaps=False,
            blind_unassigned_mode=False,
            slot_mapping=None,
            slot_mountable_flags=None,
        )
    assert cal.lastProposal is None
    assert cal._pendingMountingOutcome is None
    assert cal._lastCanonicalStrapWarmStart is None

    # 3. addDirectSampleV2 transitioning from non-CAPTURING state resets stale fields cleanly
    cal.captureState = CaptureState.SOLVED
    cal.lastProposal = dummy_prop
    cal.lastError = "stale error"
    cal._pendingMountingOutcome = object()
    cal._lastCanonicalStrapWarmStart = dummy_ws
    cal.liveHeadTurnFrames = 42
    cal.liveSquatBendFrames = 17
    cal.slotIsImuFlags[:] = False
    cal.slotHasAccelFlags[:] = False
    cal.slotAllowMountingFlags[:] = False
    q9 = np.zeros((9, 4), dtype=np.float64)
    q9[:, 0] = 1.0
    cal.addDirectSampleV2(0.0, 0x7F, 0.0, 1.6, 0.0, Quaternion.IDENTITY, q9)
    assert cal.captureState == CaptureState.CAPTURING
    assert cal.lastProposal is None
    assert cal.lastError is None
    assert cal._pendingMountingOutcome is None
    assert cal._lastCanonicalStrapWarmStart is None
    assert cal.liveHeadTurnFrames == 0
    assert cal.liveSquatBendFrames == 0
    assert np.all(cal.slotIsImuFlags)
    assert np.all(cal.slotHasAccelFlags)
    assert np.all(cal.slotAllowMountingFlags)
    assert cal.capBuf.count == 1


def test_pr_fix5_first_time_setup_summary_uses_filtered_eff_warm() -> None:
    """P2: apply(applySwaps=False) passes filtered eff_warm into _build_summary for ready count."""
    from shark_py.shark.calib_first_time_setup import FirstTimeSetupCalibrator, SetupState
    from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
    from shark_py.shark.calib_proportions import CalibrationProposal, PhysicsProportionsCalibrator
    from shark_py.shark.otpe import OnlineTrackerPositionEstimator, build_anat_cold_priors
    from shark_py.slimevr.human_skeleton import HumanSkeleton, OFFSET_DEFAULTS, SkeletonConfigOffsets

    skel = HumanSkeleton()
    otpe = OnlineTrackerPositionEstimator()
    ft = FirstTimeSetupCalibrator()

    # Build a full valid warm-start map using nominal anatomical cold priors for all 7 lower/torso edges
    cold = build_anat_cold_priors(
        float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.UPPER_CHEST)]),
        float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.CHEST)]),
        float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.WAIST)]),
        float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.HIP)]),
        float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.UPPER_LEG)]),
        float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.LOWER_LEG)]),
        float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.UPPER_ARM)]),
        float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.HIPS_WIDTH)]),
        float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.SHOULDERS_WIDTH)]),
    )
    raw_warm = {e.name: cold[e.index].copy() for e in ALL_EDGES if e.index < 6}
    canon_7 = np.array([SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH], dtype=np.int32)
    # Simulate L_TH <-> R_TH swap detected (predicted differs from initial)
    pred_7 = np.array([SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_R_TH, SLOT_L_TH, SLOT_L_SH, SLOT_R_SH], dtype=np.int32)
    raw_slot_map = ft._build_orig_slot_for_canonical(canon_7, pred_7)
    eff_warm = ContinuousMountingCalibrator.filterStrapWarmStartForUnswapped(raw_warm, raw_slot_map)
    assert eff_warm is not None
    assert len(eff_warm) < len(raw_warm)

    prop = CalibrationProposal(
        ok=True,
        message="Solved",
        hmdHeightCm=165.0,
        eyeHeightCm=165.0,
        estimatedFullHeightCm=176.0,
        footSlideOldCm=2.5,
        footSlideNewCm=1.0,
        headTurnFrames=25,
        squatBendFrames=30,
        mountingAvailable=True,
        mountingAppliedCount=7,
        mountingTotalCount=7,
        mountingSkippedParts=[],
        mountingMermaidRefined=False,
        mountingSummary="ok",
        armsSolved=False,
        armFrames=0,
        armSphereRmsCm=0.0,
        armSummary="",
        floorMismatchDetected=False,
        estimatedFloorOffsetCm=0.0,
        diffs=[],
        proposedMeters={SkeletonConfigOffsets.NECK: float(OFFSET_DEFAULTS[int(SkeletonConfigOffsets.NECK)])},
        solvedStrapWarmStart=raw_warm,
    )

    pcal = PhysicsProportionsCalibrator()
    pcal.lastProposal = prop
    pcal._lastRawSlotForCanonical = raw_slot_map.copy()

    # Pre-apply summary uses unfiltered raw_warm (6/6 ready)
    pre_sum = ft._build_summary(skel, prop, pred_7, [], ["swap"], 5.0, True, None)
    assert pre_sum.strapWarmStartReadyCount == len(raw_warm)

    # _build_summary with warm_override=None must report 0 (never fall back to raw_warm)
    zero_sum = ft._build_summary(skel, prop, canon_7, [], ["swap"], 5.0, True, None, warm_override=None)
    assert zero_sum.strapWarmStartReadyCount == 0

    # Set pending state and call apply(..., applySwaps=False) -> keep_assigned_unswapped=True
    ft._capture_state = SetupState.SOLVED
    ft._k_total = 7
    ft._pending_cal = pcal
    ft._pending_prop = prop
    ft._last_summary = pre_sum
    ft._pending_blind_mode = False
    ft._pending_lr_confident = True
    ft._pending_swaps = ["swap"]
    ft._pending_initial_canon_slots = canon_7.copy()
    ft._pending_predicted_slots = pred_7.copy()
    ft._pending_raw_slot_for_canonical = raw_slot_map.copy()

    ft.apply(skel, otpe, applyMounting=True, applySwaps=False)
    post_sum = ft._last_summary
    assert post_sum is not None
    assert post_sum.strapWarmStartReadyCount == len(eff_warm)
    assert post_sum.strapWarmStartReadyCount < pre_sum.strapWarmStartReadyCount

