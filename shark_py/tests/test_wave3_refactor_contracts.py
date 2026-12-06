"""Wave 3 refactor contract tests: batch SO(3) bit-exactness, shared helpers, and SolveResult schema.

Verifies:
1. Bit-exact differential parity (0 ULP) between batch NumPy SO(3) helpers in
   `calib_unified_types.py` and the scalar `@njit` routines in `ik_math.py` across
   1,000,000 Haar rotations, edge angles {0, 1e-15, 1e-12, 1e-8, 1e-4, pi - 1e-9, pi},
   Shepperd diagonal-tie matrices, and non-finite / degenerate inputs (Plan Sec 2.2 & R3).
2. Quaternion order converters `xyzw_to_wxyz` / `wxyz_to_xyzw` and validation errors.
3. Shared helpers `is_live_stand_lock`, `active_tree_edges`, `compute_stance_episodes`,
   and `Stage0To2Output` identity across `calib_unified_types` and `calib_unified_s012`.
4. Full 57-field `SolveResult` schema (exact field names, count, dtypes, shapes, and
   OTPE `ALL_EDGES` keys) on a synthetic capture (Plan Sec 1.3 & R11).

Pure ASCII.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from numba import njit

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
# SolveResult 57-field schema contract (Plan Sec 1.3 & R11)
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
    )
    actual_fields = tuple(f.name for f in dataclasses.fields(SolveResult))
    assert len(expected_fields) == 57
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
