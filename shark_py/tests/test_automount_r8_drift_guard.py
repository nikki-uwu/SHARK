"""Tier 1 regression tests for P0-1 Auto-Mount R8 arm gyro-drift runaway guard.

Invariants tested:
  1. Strictly convex Pseudo-Huber R8 rate penalty (monotonically increasing restoring gradient
     past |z| > 1, contrasted with redescending Student-t(1)) and default arm Pseudo-Huber
     settings (DEFAULT_R8_ARM_USE_PSEUDO_HUBER=True, DEFAULT_R8_PSEUDO_HUBER_D=3.0).
  2. In _eval_priors / residuals, Stage 3B upper-arm R8 drift priors ALWAYS use strictly convex
     Pseudo-Huber even when Stage 3A closed-chain body slots keep Student-t(1) (r8_use_pseudo_huber=False).
  3. On short (< 60 s) non-spliced captures, upper-arm drift splines are disabled (drift_slot_index=-1)
     and body drift knots use duration-scaled physical box bounds (never static +/-68.75 deg);
     on long (>= 60 s) or spliced captures, arm drift splines remain active with duration-scaled
     arm bounds (3 deg + 15 deg/min) so legitimate multi-minute drift (180 s @ 10 deg/min = 30 deg)
     tracks cleanly without over-clamping.
  4. ContinuousMountingCalibrator.clampEndDriftRad and applyOutcomeToSkeleton enforce the physical
     duration-scaled end_drift_rad sanity guard: short-capture (< 60 s) arm drift (-30 / +15.4 deg)
     is zeroed and never subtracted from worldYawStandRad, while long-capture (180 s) 30 deg drift
     passes through cleanly.

Tier: Tier 1 (parallel-safe logic/math unit tests, zero shared mutable state, zero pytest markers).
Headroom budget: single-threaded CPU, < 2 s runtime, < 100 MB RSS, 0 GPU VRAM.
Pure ASCII.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from shark_py.shark.calib_mounting import (
    ContinuousMountingCalibrator,
    MountingResult,
    SolveOutcome,
)
from shark_py.shark.calib_unified_map import (
    _build_box_bounds,
    build_map_problem,
    build_state_layout,
)
from shark_py.shark.calib_unified_map_kernels import (
    BIT_PRIOR,
    STAGE_ARM,
    STAGE_BODY,
    MapPriors,
    residuals,
)
from shark_py.shark.calib_unified_types import (
    DEFAULT_BONES13_M,
    DEFAULT_R8_ARM_USE_PSEUDO_HUBER,
    DEFAULT_R8_PSEUDO_HUBER_D,
    DEFAULT_R8_USE_PSEUDO_HUBER,
    DRIFT_ARM_FLOOR_DEG,
    DRIFT_ARM_MAX_RATE_DPM,
    DRIFT_BODY_FLOOR_DEG,
    DRIFT_BODY_MAX_RATE_DPM,
    DRIFT_BOUND_RAD,
    MAX_BODY_SLOTS,
    SHORT_CAPTURE_ARM_DRIFT_MIN_SEC,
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
    SolveConfig,
    SolveResult,
    Stage1AnchorResult,
    Stage1AzimuthResult,
    Stage2CoresetResult,
    build_fallback_result,
    max_physical_drift_rad,
    pseudo_huber_residual,
    student_t1_residual,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import DEG_TO_RAD, RAD_TO_DEG, Quaternion, hmd_yaw_rad, wrap_rad
from shark_py.slimevr.tracker import (
    ArmsResetModes,
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerStatus,
)

_IMU_POSITIONS_9 = (
    TrackerPosition.HIP,
    TrackerPosition.WAIST,
    TrackerPosition.CHEST,
    TrackerPosition.LEFT_UPPER_LEG,
    TrackerPosition.RIGHT_UPPER_LEG,
    TrackerPosition.LEFT_LOWER_LEG,
    TrackerPosition.RIGHT_LOWER_LEG,
    TrackerPosition.LEFT_UPPER_ARM,
    TrackerPosition.RIGHT_UPPER_ARM,
)


def _make_minimal_coresets(active_slots: np.ndarray) -> tuple[Stage1AnchorResult, Stage2CoresetResult, Stage1AzimuthResult]:
    """Construct lightweight empty-coreset inputs for fast Stage-3 layout/prior verification."""
    eye9 = np.eye(3, dtype=np.float64).ravel()
    r_raw0 = np.tile(eye9, (MAX_BODY_SLOTS, 1))
    stand = Stage1AnchorResult(
        i0=0,
        t0_sec=0.0,
        y_stand_hmd=1.60,
        y_high_p95=1.60,
        r_hmd0=eye9.copy(),
        psi_hmd0=0.0,
        r_raw0=r_raw0,
    )
    has_rt = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    has_rt[active_slots] = True
    coresets = Stage2CoresetResult(
        m_head=0,
        head_w=np.empty(0, dtype=np.float64),
        head_ep=np.empty(0, dtype=np.int32),
        p_hmd_head=np.zeros((0, 3), dtype=np.float64),
        r_hmd_head=np.zeros((0, 9), dtype=np.float64),
        head_turn_frames=0,
        m_lower=0,
        lower_idx=np.empty(0, dtype=np.int32),
        lower_t=np.empty(0, dtype=np.float64),
        lower_w=np.empty(0, dtype=np.float64),
        lower_sp_l=np.empty(0, dtype=np.float64),
        lower_sp_r=np.empty(0, dtype=np.float64),
        foot_q_l=np.empty(0, dtype=np.float64),
        foot_q_r=np.empty(0, dtype=np.float64),
        p_hmd_lower=np.zeros((0, 3), dtype=np.float64),
        r_hmd_lower=np.zeros((0, 9), dtype=np.float64),
        v_hmd_lower_xz=np.empty(0, dtype=np.float64),
        v_hmd_lower_y=np.empty(0, dtype=np.float64),
        has_rt_lower=has_rt,
        rt_lower=np.zeros((MAX_BODY_SLOTS, 0, 9), dtype=np.float64),
        has_w_lower=has_rt.copy(),
        w_lower=np.zeros((MAX_BODY_SLOTS, 0, 3), dtype=np.float64),
        has_opt_pos_lower=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
        opt_pos_lower=np.zeros((MAX_BODY_SLOTS, 0, 3), dtype=np.float64),
        squat_bend_frames=0,
        arms=[],
        total_arm_frames=0,
        m_svf=0,
        svf_t=np.empty(0, dtype=np.float64),
        svf_w=np.empty(0, dtype=np.float64),
        a_hmd_svf=np.zeros((0, 3), dtype=np.float64),
        k_hmd_svf=np.zeros((0, 9), dtype=np.float64),
        has_a_svf=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
        a_svf=np.zeros((MAX_BODY_SLOTS, 0, 3), dtype=np.float64),
        has_kt_svf=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
        kt_svf=np.zeros((MAX_BODY_SLOTS, 0, 9), dtype=np.float64),
        svf_is_walk=np.empty(0, dtype=np.bool_),
        peak_tilt_deg=np.full(MAX_BODY_SLOTS, 25.0, dtype=np.float64),
        planarity=np.full(MAX_BODY_SLOTS, 0.9, dtype=np.float64),
        tilt_sign_cancelled=np.zeros(MAX_BODY_SLOTS, dtype=np.bool_),
        walk_fwd_samples=0,
        robust_psi_body0_for_chest=None,
    )
    s1_init = Stage1AzimuthResult(
        psi_body0=0.0,
        phi_init=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        dy_init=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        lower_damper_gain=np.empty(0, dtype=np.float64),
    )
    return stand, coresets, s1_init


def _make_skeleton_9t() -> tuple[HumanSkeleton, list[Tracker]]:
    head = Tracker(
        id=0,
        name="HMD",
        position=TrackerPosition.HEAD,
        status=TrackerStatus.OK,
        has_rot=True,
        has_pos=True,
        has_acc=False,
        is_imu=False,
        is_hmd=True,
        allow_reset=False,
        allow_mounting=False,
        send_data=True,
        data_type=TrackerDataType.ROTATION,
    )
    head.set_raw_rot(1.0, 0.0, 0.0, 0.0)
    head.set_pos(0.0, 1.65, 0.0)
    imus: list[Tracker] = []
    for i, pos in enumerate(_IMU_POSITIONS_9):
        tr = Tracker(
            id=i + 1,
            name=f"TRK_{i}",
            position=pos,
            status=TrackerStatus.OK,
            has_rot=True,
            has_pos=False,
            has_acc=True,
            is_imu=True,
            is_hmd=False,
            allow_reset=True,
            allow_mounting=True,
            send_data=True,
            data_type=TrackerDataType.ROTATION,
            arms_reset_mode=ArmsResetModes.BACK,
        )
        tr.set_raw_rot(1.0, 0.0, 0.0, 0.0)
        imus.append(tr)
    skel = HumanSkeleton(trackers=[head, *imus])
    return skel, imus


def test_r8_pseudo_huber_strictly_convex_and_monotonic_vs_student_t1() -> None:
    """Verify default arm Pseudo-Huber constants and strict convexity/monotonic restoring gradient."""
    assert DEFAULT_R8_ARM_USE_PSEUDO_HUBER is True
    assert DEFAULT_R8_PSEUDO_HUBER_D == 3.0
    assert DEFAULT_R8_USE_PSEUDO_HUBER is False

    d = DEFAULT_R8_PSEUDO_HUBER_D
    zs = (0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0)
    eps = 1e-5
    prev_grad = 0.0
    for z in zs:
        r_m = float(pseudo_huber_residual(z - eps, d))
        r_0 = float(pseudo_huber_residual(z, d))
        r_p = float(pseudo_huber_residual(z + eps, d))
        l_m = 0.5 * r_m * r_m
        l_0 = 0.5 * r_0 * r_0
        l_p = 0.5 * r_p * r_p
        grad = (l_p - l_m) / (2.0 * eps)
        curv = (l_p - 2.0 * l_0 + l_m) / (eps * eps)
        expected_grad = z / math.sqrt(1.0 + (z / d) ** 2)
        assert abs(grad - expected_grad) < 1e-6
        assert grad > prev_grad, f"Pseudo-Huber gradient must increase monotonically at z={z}"
        assert curv > 0.0, f"Pseudo-Huber must be strictly convex at z={z}"
        prev_grad = grad
        # Odd symmetry
        assert abs(float(pseudo_huber_residual(-z, d)) + r_0) < 1e-12

    # Contrast with redescending Student-t(1): gradient peaks at z=1 and collapses by > 80% at z=8
    def _t1_grad(zv: float) -> float:
        rp = float(student_t1_residual(zv + eps, 1.0))
        rm = float(student_t1_residual(zv - eps, 1.0))
        return (0.5 * rp * rp - 0.5 * rm * rm) / (2.0 * eps)

    assert _t1_grad(8.0) < 0.25 * _t1_grad(1.0)
    assert prev_grad > 2.95  # approaches d=3.0 at z=20


def test_r8_arm_prior_kernel_enforces_pseudo_huber_under_default_config() -> None:
    """Verify Stage 3B arm R8 residuals use convex Pseudo-Huber even when body uses Student-t(1)."""
    active = np.array(
        (SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_UA, SLOT_R_UA),
        dtype=np.int32,
    )
    is_imu = np.ones(MAX_BODY_SLOTS, dtype=np.bool_)
    has_acc = np.ones(MAX_BODY_SLOTS, dtype=np.bool_)
    quar = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    stand, coresets, s1_init = _make_minimal_coresets(active)
    cfg = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=DEFAULT_BONES13_M.copy(),
        enable_drift_splines=True,
    )
    assert cfg.r8_use_pseudo_huber is False
    assert cfg.r8_arm_use_pseudo_huber is True
    assert cfg.r8_pseudo_huber_d == 3.0
    assert MapPriors._field_defaults["r8_arm_use_pseudo_huber"] is True

    dur_sec = 90.0  # >= 60 s so arm drift splines are enabled
    ctx = build_map_problem(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        fault_detected_mask=0,
        dur_sec=dur_sec,
        t_start_sec=0.0,
        t_end_sec=dur_sec,
        splice_break_times=np.empty(0, dtype=np.float64),
        stand=stand,
        coresets=coresets,
        s1_init=s1_init,
        config=cfg,
    )
    lay = ctx.problem.layout
    pri = ctx.problem.priors
    assert ctx.layout.enable_drift
    pos_ru = int(ctx.layout.slot_pos[SLOT_R_UA])
    pos_hi = int(ctx.layout.slot_pos[SLOT_HIP])
    dsi_ru = int(ctx.layout.drift_slot_index[pos_ru])
    dsi_hi = int(ctx.layout.drift_slot_index[pos_hi])
    assert dsi_ru >= 0 and dsi_hi >= 0

    r_out = np.zeros(lay.n_tot, dtype=np.float64)
    empty_w = np.empty(0, dtype=np.float64)
    x_base = np.zeros(lay.p_dim, dtype=np.float64)
    x_base[:13] = DEFAULT_BONES13_M
    x_base[ctx.layout.idx_w6t] = 0.70

    # Inject a pure linear drift slope (zero second derivative -> pure R8 rate residual) on R_UA
    # at z_rate = 1.0, 3.0, 8.0 and confirm exact match to pseudo_huber_residual(z_rate, 3.0).
    t_rel = ctx.layout.knot_t[pri.free_cols] - ctx.layout.knot_t[ctx.layout.fixed_knot_idx]
    sig_bias_rad = cfg.r8_sigma_bias_deg * DEG_TO_RAD
    base_ru = ctx.layout.drift_start + dsi_ru * ctx.layout.n_free_knots
    r_arm_zero = np.zeros(lay.n_tot, dtype=np.float64)
    residuals(ctx.problem, ctx.fw, x_base, empty_w, False, BIT_PRIOR, STAGE_ARM, r_arm_zero)
    base_arm_sq = float(np.sum(r_arm_zero * r_arm_zero))
    prev_cost = 0.0
    for z_rate in (1.0, 3.0, 8.0):
        x = x_base.copy()
        x[base_ru : base_ru + ctx.layout.n_free_knots] = (z_rate * sig_bias_rad) * t_rel
        residuals(ctx.problem, ctx.fw, x, empty_w, False, BIT_PRIOR, STAGE_ARM, r_out)
        # Subtract zero-drift baseline prior norm to isolate the exact R8 drift residual
        r_arm_sq = max(0.0, float(np.sum(r_out * r_out)) - base_arm_sq)
        r_arm_norm = math.sqrt(r_arm_sq)
        expected_ph = abs(float(pseudo_huber_residual(z_rate, 3.0)))
        redesc_t1 = abs(float(student_t1_residual(z_rate, 1.0)))
        assert abs(r_arm_norm - expected_ph) < 1e-6
        if z_rate >= 3.0:
            assert r_arm_norm > 1.5 * redesc_t1
        cost_now = 0.5 * r_arm_sq
        assert cost_now > prev_cost
        prev_cost = cost_now

    # Confirm Stage 3A body slot retains Student-t(1) under default r8_use_pseudo_huber=False
    base_hi = ctx.layout.drift_start + dsi_hi * ctx.layout.n_free_knots
    x_hi = x_base.copy()
    x_hi[base_hi : base_hi + ctx.layout.n_free_knots] = (8.0 * sig_bias_rad) * t_rel
    r_zero = np.zeros(lay.n_tot, dtype=np.float64)
    residuals(ctx.problem, ctx.fw, x_base, empty_w, False, BIT_PRIOR, STAGE_BODY, r_zero)
    residuals(ctx.problem, ctx.fw, x_hi, empty_w, False, BIT_PRIOR, STAGE_BODY, r_out)
    diff_sq = float(np.sum(r_out * r_out) - np.sum(r_zero * r_zero))
    expected_t1_sq = float(student_t1_residual(8.0, 1.0)) ** 2
    assert abs(diff_sq - expected_t1_sq) < 1e-6

    # Verify r8_arm_use_pseudo_huber=False cleanly switches Stage 3B arm prior to Student-t(1)
    cfg_arm_t1 = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=DEFAULT_BONES13_M.copy(),
        enable_drift_splines=True,
        r8_use_pseudo_huber=False,
        r8_arm_use_pseudo_huber=False,
    )
    ctx_t1 = build_map_problem(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        fault_detected_mask=0,
        dur_sec=dur_sec,
        t_start_sec=0.0,
        t_end_sec=dur_sec,
        splice_break_times=np.empty(0, dtype=np.float64),
        stand=stand,
        coresets=coresets,
        s1_init=s1_init,
        config=cfg_arm_t1,
    )
    assert ctx_t1.problem.priors.r8_arm_use_pseudo_huber is False
    r_arm_zero_t1 = np.zeros(ctx_t1.problem.layout.n_tot, dtype=np.float64)
    r_arm_out_t1 = np.zeros(ctx_t1.problem.layout.n_tot, dtype=np.float64)
    residuals(ctx_t1.problem, ctx_t1.fw, x_base, empty_w, False, BIT_PRIOR, STAGE_ARM, r_arm_zero_t1)
    x_ru8 = x_base.copy()
    x_ru8[base_ru : base_ru + ctx_t1.layout.n_free_knots] = (8.0 * sig_bias_rad) * t_rel
    residuals(ctx_t1.problem, ctx_t1.fw, x_ru8, empty_w, False, BIT_PRIOR, STAGE_ARM, r_arm_out_t1)
    arm_t1_sq = float(np.sum(r_arm_out_t1 * r_arm_out_t1) - np.sum(r_arm_zero_t1 * r_arm_zero_t1))
    assert abs(arm_t1_sq - expected_t1_sq) < 1e-6

    # Verify r8_use_pseudo_huber=True overrides arm to Pseudo-Huber even when r8_arm_use_pseudo_huber=False
    cfg_global_ph = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=DEFAULT_BONES13_M.copy(),
        enable_drift_splines=True,
        r8_use_pseudo_huber=True,
        r8_arm_use_pseudo_huber=False,
    )
    ctx_gph = build_map_problem(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        fault_detected_mask=0,
        dur_sec=dur_sec,
        t_start_sec=0.0,
        t_end_sec=dur_sec,
        splice_break_times=np.empty(0, dtype=np.float64),
        stand=stand,
        coresets=coresets,
        s1_init=s1_init,
        config=cfg_global_ph,
    )
    assert ctx_gph.problem.priors.r8_use_pseudo_huber is True
    assert ctx_gph.problem.priors.r8_arm_use_pseudo_huber is False
    r_gph_zero = np.zeros(ctx_gph.problem.layout.n_tot, dtype=np.float64)
    r_gph_out = np.zeros(ctx_gph.problem.layout.n_tot, dtype=np.float64)
    residuals(ctx_gph.problem, ctx_gph.fw, x_base, empty_w, False, BIT_PRIOR, STAGE_ARM, r_gph_zero)
    residuals(ctx_gph.problem, ctx_gph.fw, x_ru8, empty_w, False, BIT_PRIOR, STAGE_ARM, r_gph_out)
    gph_sq = float(np.sum(r_gph_out * r_gph_out) - np.sum(r_gph_zero * r_gph_zero))
    expected_ph8_sq = float(pseudo_huber_residual(8.0, 3.0)) ** 2
    assert abs(gph_sq - expected_ph8_sq) < 1e-6


def test_short_capture_disables_arm_drift_and_scales_bounds_by_duration() -> None:
    """Verify < 60 s captures disable arm drift splines and scale body bounds; >= 60 s keeps arms bounded."""
    active = np.array(
        (SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_UA, SLOT_R_UA),
        dtype=np.int32,
    )
    is_imu = np.ones(MAX_BODY_SLOTS, dtype=np.bool_)
    has_acc = np.ones(MAX_BODY_SLOTS, dtype=np.bool_)
    quar = np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    stand, coresets, _ = _make_minimal_coresets(active)
    cfg = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=DEFAULT_BONES13_M.copy(),
        enable_drift_splines=True,
    )

    # Case A: Short capture (52.9 s < 60 s, matching 140054)
    lay_short = build_state_layout(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        dur_sec=52.88,
        t_start_sec=0.0,
        t_end_sec=52.88,
        splice_break_times=np.empty(0, dtype=np.float64),
        stand=stand,
        coresets=coresets,
        config=cfg,
    )
    assert lay_short.enable_drift
    assert int(lay_short.drift_slot_index[lay_short.slot_pos[SLOT_L_UA]]) == -1
    assert int(lay_short.drift_slot_index[lay_short.slot_pos[SLOT_R_UA]]) == -1
    assert int(lay_short.drift_slot_index[lay_short.slot_pos[SLOT_HIP]]) >= 0
    assert lay_short.n_drift_slots == 7

    lb_s, ub_s = _build_box_bounds(lay_short, quar, 0, 0.0, 0.0, has_splice_breaks=False)
    dsi_hi = int(lay_short.drift_slot_index[lay_short.slot_pos[SLOT_HIP]])
    base_hi = lay_short.drift_start + dsi_hi * lay_short.n_free_knots
    # End knot at dt = 52.88 s -> 5 + 45 * (52.88/60) = 44.66 deg < 68.75 deg (DRIFT_BOUND_RAD)
    end_bound_deg = float(ub_s[base_hi + lay_short.n_free_knots - 1]) * RAD_TO_DEG
    exp_short_body_deg = DRIFT_BODY_FLOOR_DEG + DRIFT_BODY_MAX_RATE_DPM * (52.88 / 60.0)
    assert abs(end_bound_deg - exp_short_body_deg) < 1e-6
    assert abs(float(lb_s[base_hi + lay_short.n_free_knots - 1]) + float(ub_s[base_hi + lay_short.n_free_knots - 1])) < 1e-12
    # Earlier knots have strictly tighter bounds than later knots
    assert float(ub_s[base_hi]) < float(ub_s[base_hi + lay_short.n_free_knots - 1])

    # Case B: Long multi-minute capture (180 s >= 60 s -> arms enabled, tracks 10 deg/min = 30 deg)
    lay_long = build_state_layout(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        dur_sec=180.0,
        t_start_sec=0.0,
        t_end_sec=180.0,
        splice_break_times=np.empty(0, dtype=np.float64),
        stand=stand,
        coresets=coresets,
        config=cfg,
    )
    assert lay_long.n_drift_slots == 9
    dsi_ru = int(lay_long.drift_slot_index[lay_long.slot_pos[SLOT_R_UA]])
    assert dsi_ru >= 0
    _, ub_l = _build_box_bounds(lay_long, quar, 0, 0.0, 0.0, has_splice_breaks=False)
    base_ru = lay_long.drift_start + dsi_ru * lay_long.n_free_knots
    arm_end_deg = float(ub_l[base_ru + lay_long.n_free_knots - 1]) * RAD_TO_DEG
    exp_long_arm_deg = DRIFT_ARM_FLOOR_DEG + DRIFT_ARM_MAX_RATE_DPM * (180.0 / 60.0)
    assert abs(arm_end_deg - exp_long_arm_deg) < 1e-6
    assert arm_end_deg > 30.0  # cleanly permits 180 s @ 10 deg/min = 30 deg without over-clamping

    # Case C: Spliced capture keeps arm drift slots and full DRIFT_BOUND_RAD across reset jumps
    lay_sp = build_state_layout(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        dur_sec=40.0,
        t_start_sec=0.0,
        t_end_sec=40.0,
        splice_break_times=np.array([20.0], dtype=np.float64),
        stand=stand,
        coresets=coresets,
        config=cfg,
    )
    assert lay_sp.n_drift_slots == 9
    _, ub_sp = _build_box_bounds(lay_sp, quar, 0, 0.0, 0.0, has_splice_breaks=True, fixed_bone_lengths=True)
    assert abs(float(ub_sp[-1]) - DRIFT_BOUND_RAD) < 1e-12

    # Case D: Proportions / SysID mode (fixed_bone_lengths=False) on < 60 s (36 s, UCST:830)
    # MUST keep arm drift splines active under convex Pseudo-Huber with body-level 45 deg/min
    # ceiling (5 + 45*(36/60) = 32 deg), accommodating 20 deg true arm drift without clipping.
    cfg_sysid = SolveConfig(
        fixed_bone_lengths=False,
        initial_bone_lengths_m=DEFAULT_BONES13_M.copy(),
        enable_drift_splines=True,
    )
    stand_36, coresets_36, s1_36 = _make_minimal_coresets(active)
    ctx_sysid = build_map_problem(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        fault_detected_mask=0,
        dur_sec=36.0,
        t_start_sec=0.0,
        t_end_sec=36.0,
        splice_break_times=np.empty(0, dtype=np.float64),
        stand=stand_36,
        coresets=coresets_36,
        s1_init=s1_36,
        config=cfg_sysid,
    )
    lay_sysid = ctx_sysid.layout
    assert lay_sysid.enable_drift
    assert lay_sysid.n_drift_slots == 9
    dsi_lu_s = int(lay_sysid.drift_slot_index[lay_sysid.slot_pos[SLOT_L_UA]])
    dsi_ru_s = int(lay_sysid.drift_slot_index[lay_sysid.slot_pos[SLOT_R_UA]])
    assert dsi_lu_s >= 0 and dsi_ru_s >= 0
    assert ctx_sysid.problem.priors.r8_arm_use_pseudo_huber is True
    base_ru_s = lay_sysid.drift_start + dsi_ru_s * lay_sysid.n_free_knots
    sysid_arm_end_deg = float(ctx_sysid.problem.priors.ub[base_ru_s + lay_sysid.n_free_knots - 1]) * RAD_TO_DEG
    exp_sysid_36_deg = DRIFT_BODY_FLOOR_DEG + DRIFT_BODY_MAX_RATE_DPM * (36.0 / 60.0)
    assert abs(sysid_arm_end_deg - 32.0) < 1e-6
    assert abs(sysid_arm_end_deg - exp_sysid_36_deg) < 1e-6
    assert sysid_arm_end_deg > 20.0  # does not clip UCST:830 20 deg arm drift

    # Contrast with Auto-Mount (fixed_bone_lengths=True) at the exact same 36 s duration:
    lay_am_36 = build_state_layout(
        active_slots=active,
        slot_is_imu=is_imu,
        slot_has_accel=has_acc,
        quarantined=quar,
        dur_sec=36.0,
        t_start_sec=0.0,
        t_end_sec=36.0,
        splice_break_times=np.empty(0, dtype=np.float64),
        stand=stand_36,
        coresets=coresets_36,
        config=cfg,
    )
    assert lay_am_36.n_drift_slots == 7
    assert int(lay_am_36.drift_slot_index[lay_am_36.slot_pos[SLOT_L_UA]]) == -1
    assert int(lay_am_36.drift_slot_index[lay_am_36.slot_pos[SLOT_R_UA]]) == -1


def test_end_drift_sanity_clamp_and_apply_outcome_guard() -> None:
    """Verify ContinuousMountingCalibrator blocks -30 deg short-capture arm drift while preserving 180 s drift."""
    assert SHORT_CAPTURE_ARM_DRIFT_MIN_SEC == 60.0

    # Direct clamp helper checks
    assert ContinuousMountingCalibrator.clampEndDriftRad(-30.0 * DEG_TO_RAD, SLOT_R_UA, 52.9) == 0.0
    assert ContinuousMountingCalibrator.clampEndDriftRad(+15.4 * DEG_TO_RAD, SLOT_L_UA, 52.9) == 0.0
    assert ContinuousMountingCalibrator.clampEndDriftRad(float("nan"), SLOT_HIP, 52.9) == 0.0
    assert ContinuousMountingCalibrator.clampEndDriftRad(float("inf"), SLOT_R_UA, 180.0) == 0.0

    # Legitimate 180 s @ 10 deg/min = 30 deg drift passes through untouched for both body and arm
    d30 = 30.0 * DEG_TO_RAD
    assert abs(ContinuousMountingCalibrator.clampEndDriftRad(d30, SLOT_HIP, 180.0) - d30) < 1e-12
    assert abs(ContinuousMountingCalibrator.clampEndDriftRad(-d30, SLOT_R_UA, 180.0) + d30) < 1e-12
    # Unphysical 65 deg arm drift at 180 s clamps cleanly to max_physical_drift_rad(180, True) = 48 deg
    exp_arm_180 = max_physical_drift_rad(180.0, True)
    assert abs(ContinuousMountingCalibrator.clampEndDriftRad(65.0 * DEG_TO_RAD, SLOT_R_UA, 180.0) - exp_arm_180) < 1e-12

    # End-to-end applyOutcomeToSkeleton check: short 52.9 s capture must NOT subtract -30 deg on R_UA
    skel_short, imus_short = _make_skeleton_9t()
    fake_ed = np.zeros(9, dtype=np.float64)
    fake_ed[SLOT_L_UA] = +15.4 * DEG_TO_RAD
    fake_ed[SLOT_R_UA] = -30.0 * DEG_TO_RAD
    fake_ed[SLOT_HIP] = -2.0 * DEG_TO_RAD
    world_yaw = 0.25  # rad
    out_short = SolveOutcome(
        valid=True,
        standLocked=True,
        qRawStand=[Quaternion.IDENTITY] * 9,
        hmdYawStandRad=world_yaw,
        phiRad=np.zeros(9, dtype=np.float64),
        peakTiltDeg=np.full(9, 25.0, dtype=np.float64),
        planarity=np.full(9, 0.9, dtype=np.float64),
        confident=np.ones(9, dtype=np.bool_),
        connected=np.ones(9, dtype=np.bool_),
        mermaidRefined=False,
        mermaidDeltaDeg=np.zeros(9, dtype=np.float64),
        walkFwdSamples=10,
        result=MountingResult(9, 9, [], False, "ok"),
        endDriftRad=fake_ed.copy(),
        captureDurationSec=52.9,
    )
    applied = ContinuousMountingCalibrator.applyOutcomeToSkeleton(out_short, skel_short)
    assert applied == 9
    for arm_slot in (SLOT_L_UA, SLOT_R_UA):
        qa = imus_short[arm_slot].get_adjusted_rot()
        yaw_a = float(hmd_yaw_rad(qa[0], qa[1], qa[2], qa[3]))
        err_deg = abs(float(wrap_rad(yaw_a - world_yaw))) * RAD_TO_DEG
        assert err_deg < 0.05, f"Short-capture arm slot {arm_slot} leaked fake endDrift: err={err_deg:.2f} deg"

    # Body slot (HIP, -2 deg) on 52.9 s IS within physical bound and IS applied
    q_hi = imus_short[SLOT_HIP].get_adjusted_rot()
    yaw_hi = float(hmd_yaw_rad(q_hi[0], q_hi[1], q_hi[2], q_hi[3]))
    exp_hi = float(wrap_rad(world_yaw - (-2.0 * DEG_TO_RAD)))
    assert abs(float(wrap_rad(yaw_hi - exp_hi))) * RAD_TO_DEG < 0.05

    # Long 180 s capture with legitimate 30 deg (10 deg/min) arm drift DOES apply full 30 deg undo
    skel_long, imus_long = _make_skeleton_9t()
    ed_long = np.zeros(9, dtype=np.float64)
    ed_long[SLOT_R_UA] = -30.0 * DEG_TO_RAD
    out_long = SolveOutcome(
        valid=True,
        standLocked=True,
        qRawStand=[Quaternion.IDENTITY] * 9,
        hmdYawStandRad=world_yaw,
        phiRad=np.zeros(9, dtype=np.float64),
        peakTiltDeg=np.full(9, 25.0, dtype=np.float64),
        planarity=np.full(9, 0.9, dtype=np.float64),
        confident=np.ones(9, dtype=np.bool_),
        connected=np.ones(9, dtype=np.bool_),
        mermaidRefined=False,
        mermaidDeltaDeg=np.zeros(9, dtype=np.float64),
        walkFwdSamples=10,
        result=MountingResult(9, 9, [], False, "ok"),
        endDriftRad=ed_long,
        captureDurationSec=180.0,
    )
    ContinuousMountingCalibrator.applyOutcomeToSkeleton(out_long, skel_long)
    q_ru = imus_long[SLOT_R_UA].get_adjusted_rot()
    yaw_ru = float(hmd_yaw_rad(q_ru[0], q_ru[1], q_ru[2], q_ru[3]))
    exp_ru = float(wrap_rad(world_yaw - (-30.0 * DEG_TO_RAD)))
    assert abs(float(wrap_rad(yaw_ru - exp_ru))) * RAD_TO_DEG < 0.05


def test_spliced_capture_exempts_continuous_drift_clamp_and_preserves_solve_result_schema() -> None:
    """Verify has_splice_breaks=True bypasses < 60 s arm suppression and rate clamping while sanitizing NaN/Inf/DRIFT_BOUND_RAD."""
    # SolveResult must retain its exact 57-field schema contract
    assert len(dataclasses.fields(SolveResult)) == 57

    # Direct clampEndDriftRad checks with hasSpliceBreaks=True
    d30 = -30.0 * DEG_TO_RAD
    assert abs(ContinuousMountingCalibrator.clampEndDriftRad(d30, SLOT_R_UA, 40.0, hasSpliceBreaks=True) - d30) < 1e-12
    assert ContinuousMountingCalibrator.clampEndDriftRad(d30, SLOT_R_UA, 40.0, hasSpliceBreaks=False) == 0.0
    assert ContinuousMountingCalibrator.clampEndDriftRad(float("nan"), SLOT_R_UA, 40.0, hasSpliceBreaks=True) == 0.0
    assert ContinuousMountingCalibrator.clampEndDriftRad(float("inf"), SLOT_HIP, 40.0, hasSpliceBreaks=True) == 0.0
    assert abs(
        ContinuousMountingCalibrator.clampEndDriftRad(2.5, SLOT_R_UA, 40.0, hasSpliceBreaks=True) - DRIFT_BOUND_RAD
    ) < 1e-12
    assert abs(
        ContinuousMountingCalibrator.clampEndDriftRad(-2.5, SLOT_L_UA, 40.0, hasSpliceBreaks=True) + DRIFT_BOUND_RAD
    ) < 1e-12

    # _build_outcome_from_unified preserves spliced arm/foot drift and propagates hasSpliceBreaks=True
    cfg = SolveConfig(fixed_bone_lengths=True, initial_bone_lengths_m=DEFAULT_BONES13_M.copy())
    res = build_fallback_result(cfg, MAX_BODY_SLOTS, "ok")
    res.solved = True
    res.stand_locked = True
    res.connected[:] = True
    res.mount_confident[:] = True
    res.end_drift_rad[SLOT_R_UA] = -30.0 * DEG_TO_RAD
    res.end_drift_rad[SLOT_L_UA] = +25.0 * DEG_TO_RAD
    res.end_drift_rad[SLOT_L_FOOT] = +50.0 * DEG_TO_RAD
    res.end_drift_rad[SLOT_R_FOOT] = float("nan")

    conn = np.ones(MAX_BODY_SLOTS, dtype=np.bool_)
    out_spliced = ContinuousMountingCalibrator._build_outcome_from_unified(
        res=res,
        conn_hint=conn,
        stand_locked_override=True,
        capture_duration_sec=40.0,
        has_splice_breaks=True,
    )
    assert out_spliced.hasSpliceBreaks is True
    assert out_spliced.has_splice_breaks is True
    assert out_spliced.endDriftRad is not None
    assert abs(float(out_spliced.endDriftRad[SLOT_R_UA]) - (-30.0 * DEG_TO_RAD)) < 1e-12
    assert abs(float(out_spliced.endDriftRad[SLOT_L_UA]) - (25.0 * DEG_TO_RAD)) < 1e-12
    assert out_spliced.footOutcomes is not None
    assert abs(float(out_spliced.footOutcomes[TrackerPosition.LEFT_FOOT].endDriftRad) - (50.0 * DEG_TO_RAD)) < 1e-12
    assert float(out_spliced.footOutcomes[TrackerPosition.RIGHT_FOOT].endDriftRad) == 0.0

    # Non-spliced 40 s outcome zeroes short-capture arm drift and clamps 50 deg foot drift to 35 deg
    out_cont = ContinuousMountingCalibrator._build_outcome_from_unified(
        res=res,
        conn_hint=conn,
        stand_locked_override=True,
        capture_duration_sec=40.0,
        has_splice_breaks=False,
    )
    assert out_cont.hasSpliceBreaks is False
    assert out_cont.endDriftRad is not None
    assert float(out_cont.endDriftRad[SLOT_R_UA]) == 0.0
    assert float(out_cont.endDriftRad[SLOT_L_UA]) == 0.0
    assert out_cont.footOutcomes is not None
    exp_foot_40 = max_physical_drift_rad(40.0, False)
    assert abs(float(out_cont.footOutcomes[TrackerPosition.LEFT_FOOT].endDriftRad) - exp_foot_40) < 1e-12

    # applyOutcomeToSkeleton honors hasSpliceBreaks=True on a 40 s capture (does not zero -30 deg R_UA)
    skel_sp, imus_sp = _make_skeleton_9t()
    out_spliced.hmdYawStandRad = 0.25
    ContinuousMountingCalibrator.applyOutcomeToSkeleton(out_spliced, skel_sp)
    q_ru_sp = imus_sp[SLOT_R_UA].get_adjusted_rot()
    yaw_ru_sp = float(hmd_yaw_rad(q_ru_sp[0], q_ru_sp[1], q_ru_sp[2], q_ru_sp[3]))
    exp_ru_sp = float(wrap_rad(0.25 - (-30.0 * DEG_TO_RAD)))
    assert abs(float(wrap_rad(yaw_ru_sp - exp_ru_sp))) * RAD_TO_DEG < 0.05
